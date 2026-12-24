//! `mahjong-app-api`: the app-facing adapter over the Hong Kong mahjong engine.
//!
//! Implements the calls of hk-games `docs/engine-interface.md` (v0) as JSON
//! strings in and out, so the same boundary serves WebAssembly, native and the
//! server. [`Api`] is the pure-Rust core; the `wasm32` build adds a thin
//! `wasm-bindgen` class ([`wasm::MahjongApi`]) with the same calls.
//!
//! The shapes, keys and numbers are documented in `README.md`.

pub mod api;
pub mod discards;
pub mod reasons;
pub mod shapes;
pub mod solver;
pub mod waits;

pub use api::{Api, BOT_LEVELS};
pub use shapes::API_VERSION;

/// The Python surface (feature `python`): one class, every call a method taking
/// and returning JSON strings, exactly like the WebAssembly class. The server loads
/// `mahjong_app_api.MahjongApi`.
#[cfg(feature = "python")]
pub mod python {
    use mahjong_search::EvNet;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use std::sync::Arc;

    /// The per-move EV model, loaded once from the bytes of its `.mjnn` file.
    #[pyclass(name = "EvModel", module = "mahjong_app_api", frozen)]
    pub struct EvModel(Arc<EvNet>);

    #[pymethods]
    impl EvModel {
        #[new]
        pub fn new(bytes: &[u8]) -> PyResult<EvModel> {
            EvNet::from_bytes(bytes)
                .map(|m| EvModel(Arc::new(m)))
                .map_err(PyValueError::new_err)
        }
    }

    /// The engine as Python sees it. Methods mirror [`crate::Api`] one to one.
    #[pyclass(name = "MahjongApi", module = "mahjong_app_api")]
    pub struct MahjongApi {
        inner: crate::Api,
    }

    #[pymethods]
    impl MahjongApi {
        #[new]
        pub fn new() -> MahjongApi {
            MahjongApi {
                inner: crate::Api::new(),
            }
        }

        pub fn meta(&self) -> String {
            self.inner.meta()
        }

        /// Sets the belief model (bytes of a `.mjnn` file) that hint, review and the
        /// expert bot deal their guesses with.
        pub fn set_belief(&mut self, bytes: &[u8]) -> String {
            self.inner.set_belief(bytes)
        }

        /// Sets the policy network (bytes of a `.mjnn` file) the `selfplay` bot plays.
        pub fn set_net(&mut self, bytes: &[u8]) -> String {
            self.inner.set_net(bytes)
        }

        /// Sets the per-move EV model the `expert` bot plays by. One [`EvModel`] serves
        /// every `MahjongApi` of the process.
        pub fn set_ev(&mut self, model: &EvModel) -> String {
            self.inner.set_ev_model(Arc::clone(&model.0))
        }

        pub fn new_game(&mut self, config: &str) -> String {
            self.inner.new_game(config)
        }

        pub fn view(&self, game_id: &str, seat: usize) -> String {
            self.inner.view(game_id, seat)
        }

        pub fn legal_actions(&self, game_id: &str) -> String {
            self.inner.legal_actions(game_id)
        }

        pub fn apply(&mut self, game_id: &str, action: &str) -> String {
            self.inner.apply(game_id, action)
        }

        /// Releases the GIL while the search runs, so the server's other
        /// coroutines keep going during a bot's think time.
        pub fn bot_action(
            &self,
            py: Python<'_>,
            game_id: &str,
            level: &str,
            budget_ms: u32,
        ) -> String {
            py.detach(|| self.inner.bot_action(game_id, level, budget_ms))
        }

        pub fn hint(&self, py: Python<'_>, game_id: &str, seat: usize, budget_ms: u32) -> String {
            py.detach(|| self.inner.hint(game_id, seat, budget_ms))
        }

        pub fn hint_with_samples(
            &self,
            py: Python<'_>,
            game_id: &str,
            seat: usize,
            budget_ms: u32,
            samples: usize,
        ) -> String {
            py.detach(|| {
                self.inner
                    .hint_with_samples(game_id, seat, budget_ms, samples)
            })
        }

        pub fn review(&self, py: Python<'_>, game_id: &str, seat: usize, budget_ms: u32) -> String {
            py.detach(|| self.inner.review(game_id, seat, budget_ms))
        }

        pub fn grade(
            &self,
            py: Python<'_>,
            position: &str,
            action: &str,
            budget_ms: u32,
        ) -> String {
            py.detach(|| self.inner.grade(position, action, budget_ms))
        }

        /// `grade` from the seat's own view, without the wall or another seat's tiles.
        pub fn grade_view(
            &self,
            py: Python<'_>,
            view: &str,
            action: &str,
            budget_ms: u32,
        ) -> String {
            py.detach(|| self.inner.grade_view(view, action, budget_ms))
        }

        /// The hint whose move is the `set_net` network's (no search).
        pub fn hint_net(&self, game_id: &str, seat: usize) -> String {
            self.inner.hint_net(game_id, seat)
        }

        /// `grade` with the `set_net` network's move as the best move.
        pub fn grade_net(
            &self,
            py: Python<'_>,
            position: &str,
            action: &str,
            budget_ms: u32,
        ) -> String {
            py.detach(|| self.inner.grade_net(position, action, budget_ms))
        }

        pub fn snapshot(&self, game_id: &str) -> String {
            self.inner.snapshot(game_id)
        }

        pub fn restore(&mut self, position: &str) -> String {
            self.inner.restore(position)
        }

        /// Tiles that complete a concealed hand of 4, 7, 10 or 13 tiles (stateless).
        pub fn waits(&self, tiles_json: &str) -> String {
            crate::waits::waits(tiles_json)
        }

        /// Each discard of a hand of 5, 8, 11 or 14 tiles, best chance of winning first;
        /// `seen_json` lists tiles seen elsewhere, may be empty (stateless).
        pub fn best_discards(&self, tiles_json: &str, seen_json: &str) -> String {
            crate::discards::best_discards(tiles_json, seen_json)
        }

        pub fn drop_game(&mut self, game_id: &str) -> String {
            self.inner.drop_game(game_id)
        }

        /// Stops the running hint, review or grade (it returns what it has).
        pub fn cancel(&self) -> String {
            self.inner.cancel()
        }

        /// Number of games held.
        pub fn __len__(&self) -> usize {
            self.inner.len()
        }
    }

    impl Default for MahjongApi {
        fn default() -> Self {
            MahjongApi::new()
        }
    }

    /// The `mahjong_app_api` module: `from mahjong_app_api import MahjongApi`.
    #[pymodule]
    fn mahjong_app_api(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<MahjongApi>()?;
        m.add_class::<EvModel>()?;
        m.add("API_VERSION", crate::API_VERSION)?;
        Ok(())
    }
}

/// The WebAssembly surface: one class, every call a method taking and
/// returning JSON strings.
#[cfg(target_arch = "wasm32")]
pub mod wasm {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct MahjongApi {
        inner: crate::Api,
    }

    #[wasm_bindgen]
    impl MahjongApi {
        #[wasm_bindgen(constructor)]
        pub fn new() -> MahjongApi {
            MahjongApi {
                inner: crate::Api::new(),
            }
        }

        pub fn meta(&self) -> String {
            self.inner.meta()
        }

        /// Sets the belief model (bytes of a `.mjnn` file) that hint, review and the
        /// expert bot deal their guesses with.
        pub fn set_belief(&mut self, bytes: &[u8]) -> String {
            self.inner.set_belief(bytes)
        }

        /// Sets the policy network (bytes of a `.mjnn` file) the `selfplay` bot plays.
        pub fn set_net(&mut self, bytes: &[u8]) -> String {
            self.inner.set_net(bytes)
        }

        /// Sets the per-move EV model (bytes of a `.mjnn` file) the `expert` bot plays by.
        pub fn set_ev(&mut self, bytes: &[u8]) -> String {
            self.inner.set_ev(bytes)
        }

        pub fn new_game(&mut self, config: &str) -> String {
            self.inner.new_game(config)
        }

        pub fn view(&self, game_id: &str, seat: usize) -> String {
            self.inner.view(game_id, seat)
        }

        pub fn legal_actions(&self, game_id: &str) -> String {
            self.inner.legal_actions(game_id)
        }

        pub fn apply(&mut self, game_id: &str, action: &str) -> String {
            self.inner.apply(game_id, action)
        }

        pub fn bot_action(&self, game_id: &str, level: &str, budget_ms: u32) -> String {
            self.inner.bot_action(game_id, level, budget_ms)
        }

        pub fn hint(&self, game_id: &str, seat: usize, budget_ms: u32) -> String {
            self.inner.hint(game_id, seat, budget_ms)
        }

        pub fn hint_with_samples(
            &self,
            game_id: &str,
            seat: usize,
            budget_ms: u32,
            samples: u32,
        ) -> String {
            // `u32`, so JavaScript passes a plain number rather than a BigInt.
            self.inner
                .hint_with_samples(game_id, seat, budget_ms, samples as usize)
        }

        pub fn review(&self, game_id: &str, seat: usize, budget_ms: u32) -> String {
            self.inner.review(game_id, seat, budget_ms)
        }

        pub fn grade(&self, position: &str, action: &str, budget_ms: u32) -> String {
            self.inner.grade(position, action, budget_ms)
        }

        /// `grade` from the seat's own view, without the wall or another seat's tiles.
        pub fn grade_view(&self, view: &str, action: &str, budget_ms: u32) -> String {
            self.inner.grade_view(view, action, budget_ms)
        }

        /// The hint whose move is the `set_net` network's (no search).
        pub fn hint_net(&self, game_id: &str, seat: usize) -> String {
            self.inner.hint_net(game_id, seat)
        }

        /// `grade` with the `set_net` network's move as the best move.
        pub fn grade_net(&self, position: &str, action: &str, budget_ms: u32) -> String {
            self.inner.grade_net(position, action, budget_ms)
        }

        pub fn snapshot(&self, game_id: &str) -> String {
            self.inner.snapshot(game_id)
        }

        pub fn restore(&mut self, position: &str) -> String {
            self.inner.restore(position)
        }

        /// Tiles that complete a concealed hand of 4, 7, 10 or 13 tiles (stateless).
        pub fn waits(&self, tiles_json: &str) -> String {
            crate::waits::waits(tiles_json)
        }

        /// Each discard of a hand of 5, 8, 11 or 14 tiles, best chance of winning first;
        /// `seen_json` lists tiles seen elsewhere, may be empty (stateless).
        pub fn best_discards(&self, tiles_json: &str, seen_json: &str) -> String {
            crate::discards::best_discards(tiles_json, seen_json)
        }

        pub fn drop_game(&mut self, game_id: &str) -> String {
            self.inner.drop_game(game_id)
        }

        /// Stops the running hint, review or grade (it returns what it has).
        pub fn cancel(&self) -> String {
            self.inner.cancel()
        }
    }

    impl Default for MahjongApi {
        fn default() -> Self {
            MahjongApi::new()
        }
    }
}
