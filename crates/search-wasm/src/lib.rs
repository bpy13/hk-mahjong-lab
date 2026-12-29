//! The budget study's timer for Node WebAssembly (plan 2026-11-16 Task 39). One call,
//! [`time_setting`]: the network and belief model as bytes, a setting in
//! [`mahjong_search::budget::Setting`]'s text form, and the fixed positions'
//! `count` and `seed`; returns the JSON rows of `budget::timing_json` (one per
//! decision, warm-up rows included: the caller drops them, as the native example
//! does). [`time_rule`] times the EV rule (plan 2026-11-16 Task 61) the same way.
//! The app's engine is `crates/app-api`.
//!
//! [`review`] (plan 2026-11-16 Task 53): the app engine's review reference split
//! into parts for worker threads, each thread its own instance of this module
//! (`review_*` calls below; the pool and the hand's queue are `js/review-pool.mjs`,
//! the timing `experiments/review_phone_timing.mjs`).
//!
//! [`form`] (plan 2026-11-16 Task 106): the whole-hand form split the same way
//! (`form_*` calls; the timing `experiments/form_phone_timing.mjs`).
//!
//! Build: `wasm-pack build crates/search-wasm --target nodejs --release --out-dir <dir>`;
//! run: `node experiments/search_budget_timing.mjs <dir> <net.mjnn> <belief.mjnn|none>
//! <setting> <count> <seed>`.
use mahjong_search::budget::{time_agent, timing_json, timing_positions, Setting};
use mahjong_search::{Agent, BeliefModel, EvNet, EvRule, Mlp};
use std::sync::Arc;

pub mod form;
pub mod review;

/// Times `setting` on `count` positions from `seed`; `belief` empty means best-of-K.
/// Returns the JSON rows, or a JSON object with an `error` key.
pub fn time_setting_impl(
    net: &[u8],
    belief: &[u8],
    setting: &str,
    count: usize,
    seed: u64,
) -> String {
    let run = || -> Result<String, String> {
        let net = Arc::new(Mlp::from_bytes(net)?);
        let belief = if belief.is_empty() {
            None
        } else {
            Some(Arc::new(BeliefModel::from_mlp(Mlp::from_bytes(belief)?)?))
        };
        let setting = Setting::parse(setting)?;
        let positions = timing_positions(Arc::clone(&net), count, seed);
        let agent = setting.agent(net, belief)?;
        Ok(timing_json(&time_agent(&agent, &positions, seed)))
    };
    match run() {
        Ok(s) => s,
        Err(e) => format!("{{\"error\":{:?}}}", e),
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn time_setting(net: &[u8], belief: &[u8], setting: &str, count: usize, seed: u64) -> String {
    time_setting_impl(net, belief, setting, count, seed)
}

/// Times the EV rule (`mahjong_search::evnet`, plan 2026-11-16 Task 61) on the
/// positions [`time_setting_impl`] uses: the playing network and the EV model as
/// bytes, and the rule's margin in points. Returns the JSON rows, or a JSON object
/// with an `error` key.
pub fn time_rule_impl(net: &[u8], ev: &[u8], margin: f64, count: usize, seed: u64) -> String {
    let run = || -> Result<String, String> {
        let net = Arc::new(Mlp::from_bytes(net)?);
        let ev = Arc::new(EvNet::from_bytes(ev)?);
        let positions = timing_positions(Arc::clone(&net), count, seed);
        let agent = Agent::EvRule(EvRule::new(net, ev, margin)?);
        Ok(timing_json(&time_agent(&agent, &positions, seed)))
    };
    match run() {
        Ok(s) => s,
        Err(e) => format!("{{\"error\":{:?}}}", e),
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn time_rule(net: &[u8], ev: &[u8], margin: f64, count: usize, seed: u64) -> String {
    time_rule_impl(net, ev, margin, count, seed)
}

/// Times the network's single and batched passes (answer key study,
/// `docs/study-results/2026-12-15-answer-key.md`) on
/// `count` inputs, the batched pass at each size in `batches` (comma-separated):
/// [`mahjong_evcheck::batch::timing_json`]'s JSON, or an object with an `error` key.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn time_batch(net: &[u8], count: usize, batches: &str, reps: usize, seed: u64) -> String {
    match Mlp::from_bytes(net) {
        Ok(net) => {
            let sizes: Vec<usize> = batches.split(',').filter_map(|b| b.parse().ok()).collect();
            mahjong_evcheck::batch::timing_json(&net, count, &sizes, reps, seed)
        }
        Err(e) => format!("{{\"error\":{e:?}}}"),
    }
}

/// The `review_*` calls: one [`review::Reviewer`] an instance (a worker thread).
#[cfg(target_arch = "wasm32")]
mod bindings {
    use crate::review::{reviewed_json, spec, Decision, Reading, Reviewer};
    use mahjong_app_api::solver::reading_at;
    use std::cell::RefCell;
    use wasm_bindgen::prelude::*;

    thread_local! {
        static REVIEWER: RefCell<Option<Reviewer>> = const { RefCell::new(None) };
    }

    fn with<T>(f: impl FnOnce(&Reviewer) -> Result<T, String>) -> Result<T, JsError> {
        REVIEWER.with(|r| match r.borrow().as_ref() {
            Some(r) => f(r).map_err(|e| JsError::new(&e)),
            None => Err(JsError::new("call review_init first")),
        })
    }

    /// `app`: the network's top moves and one played move (as the app
    /// reviews); else every legal move (as Task 51's gate).
    fn decision(r: &Reviewer, position: &str, seed: u64, app: bool) -> Result<Decision, String> {
        let d = Reviewer::decision(position, seed)?;
        Ok(if app { r.as_in_the_app(d) } else { d })
    }

    /// Loads the value network and the hand reading (`.mjnn` bytes).
    #[wasm_bindgen]
    pub fn review_init(net: &[u8], belief: &[u8]) -> Result<(), JsError> {
        let r = Reviewer::new(net, belief).map_err(|e| JsError::new(&e))?;
        REVIEWER.with(|cell| *cell.borrow_mut() = Some(r));
        Ok(())
    }

    /// Loads the late reading's hand model (Task 59; `hand_model.py export` bytes).
    #[wasm_bindgen]
    pub fn review_init_hand(hand: &[u8]) -> Result<(), JsError> {
        REVIEWER.with(|cell| match cell.borrow_mut().as_mut() {
            Some(r) => r.set_hand(hand).map_err(|e| JsError::new(&e)),
            None => Err(JsError::new("call review_init first")),
        })
    }

    /// The late reading's review as JSON from every part's rows of `late`.
    #[wasm_bindgen]
    pub fn review_merge_late(
        position: &str,
        seed: u64,
        review: &str,
        late_rows: &[f64],
        app: bool,
    ) -> Result<String, JsError> {
        with(|r| {
            let d = decision(r, position, seed, app)?;
            Ok(reviewed_json(
                d.id,
                &r.merge_late(spec(review)?, &d, late_rows)?,
            ))
        })
    }

    /// `n` layouts drawn by the hand model (the caller times the call).
    #[wasm_bindgen]
    pub fn review_late_draws(position: &str, seed: u64, n: usize) -> Result<usize, JsError> {
        with(|r| r.late_draws(&Reviewer::decision(position, seed)?, n))
    }

    /// The reference's hand-model readings switched on (the late one, and the
    /// middle one of Task 60 if it has one) as JSON, `{"from", "layouts",
    /// "late_from", "middle"}`: `from` the first discard either reads,
    /// `layouts` and `late_from` the late one's, `middle` `{"from", "layouts"}`
    /// or `null`; `null` without a late reading.
    #[wasm_bindgen]
    pub fn review_late(review: &str) -> Result<String, JsError> {
        let s = spec(review).map_err(|e| JsError::new(&e))?;
        let Ok(on) = Reviewer::late_on(s) else {
            return Ok("null".into());
        };
        let late = on.late.as_ref().expect("a late reading");
        let late = reading_at(&on, late.from).expect("the late reading, on");
        let middle = on.middle.as_ref().map_or("null".into(), |m| {
            format!("{{\"from\":{},\"layouts\":{}}}", m.from, m.layouts)
        });
        let from = on
            .middle
            .as_ref()
            .map_or(late.from, |m| m.from.min(late.from));
        Ok(format!(
            "{{\"from\":{from},\"layouts\":{},\"late_from\":{},\"middle\":{middle}}}",
            late.layouts, late.from
        ))
    }

    /// The readings of the reference `review`: `["d4", "full"]` or `["full"]`.
    #[wasm_bindgen]
    pub fn review_readings(review: &str) -> Result<Vec<String>, JsError> {
        let s = spec(review).map_err(|e| JsError::new(&e))?;
        let d4 = (s.d4_layouts > 0).then(|| "d4".to_string());
        Ok(d4.into_iter().chain(["full".to_string()]).collect())
    }

    /// `{"id", "discards", "legal"}` of a position line; an error when a win
    /// is legal there or the line does not replay.
    #[wasm_bindgen]
    pub fn review_decision(position: &str, seed: u64) -> Result<String, JsError> {
        let d = Reviewer::decision(position, seed).map_err(|e| JsError::new(&e))?;
        Ok(format!(
            "{{\"id\":{},\"discards\":{},\"legal\":{}}}",
            d.id,
            d.discards,
            d.legal.len()
        ))
    }

    /// Worker `part` of `parts`' rows of `reading` (`d4`, `full` or `second`) of the
    /// reference `review` (`review`, `review-no-value`); `app` as in `decision`.
    #[wasm_bindgen]
    pub fn review_part(
        position: &str,
        seed: u64,
        review: &str,
        reading: &str,
        part: usize,
        parts: usize,
        app: bool,
    ) -> Result<Vec<f64>, JsError> {
        with(|r| {
            let d = decision(r, position, seed, app)?;
            r.part(spec(review)?, &d, Reading::parse(reading)?, part, parts)
        })
    }

    /// The review as JSON from every part's rows (concatenated).
    #[wasm_bindgen]
    pub fn review_merge(
        position: &str,
        seed: u64,
        review: &str,
        d4_rows: &[f64],
        full_rows: &[f64],
        app: bool,
    ) -> Result<String, JsError> {
        with(|r| {
            let d = decision(r, position, seed, app)?;
            Ok(reviewed_json(
                d.id,
                &r.merge(spec(review)?, &d, d4_rows, full_rows)?,
            ))
        })
    }

    /// The review with its second pass (Task 58) as JSON, from every part's
    /// rows of each reading (`second`: the rows of `review_part`'s `second`).
    #[wasm_bindgen]
    pub fn review_merge_second(
        position: &str,
        seed: u64,
        review: &str,
        d4_rows: &[f64],
        full_rows: &[f64],
        second_rows: &[f64],
        app: bool,
    ) -> Result<String, JsError> {
        with(|r| {
            let d = decision(r, position, seed, app)?;
            Ok(reviewed_json(
                d.id,
                &r.merge_second(spec(review)?, &d, d4_rows, full_rows, second_rows)?,
            ))
        })
    }

    /// `n` value reads of the position's state (the caller times the call).
    #[wasm_bindgen]
    pub fn review_value_reads(position: &str, n: usize) -> Result<f64, JsError> {
        with(|r| Ok(r.value_reads(&Reviewer::decision(position, 0)?, n)))
    }

    /// `playouts` fast-bot play-outs to the end; returns the moves chosen.
    #[wasm_bindgen]
    pub fn review_fast_choices(position: &str, playouts: usize) -> Result<usize, JsError> {
        with(|r| Ok(r.fast_choices(&Reviewer::decision(position, 0)?, playouts)))
    }
}

/// The `form_*` calls: one [`form::Former`] an instance (a worker thread).
#[cfg(target_arch = "wasm32")]
mod form_bindings {
    use crate::form::Former;
    use std::cell::RefCell;
    use wasm_bindgen::prelude::*;

    thread_local! {
        static FORMER: RefCell<Option<Former>> = const { RefCell::new(None) };
    }

    fn with<T>(f: impl FnOnce(&Former) -> Result<T, String>) -> Result<T, JsError> {
        FORMER.with(|r| match r.borrow().as_ref() {
            Some(r) => f(r).map_err(|e| JsError::new(&e)),
            None => Err(JsError::new("call form_init first")),
        })
    }

    /// Loads the networks and the form ([`Former::new`]), and drops the ones it
    /// held before.
    #[wasm_bindgen]
    pub fn form_init(
        player: &[u8],
        pair: &[u8],
        value: &[u8],
        hand_model: &[u8],
        early: &[u8],
        stretches: &str,
    ) -> Result<(), JsError> {
        FORMER.with(|cell| {
            *cell.borrow_mut() = None;
            let f = Former::new(player, pair, value, hand_model, early, stretches)
                .map_err(|e| JsError::new(&e))?;
            *cell.borrow_mut() = Some(f);
            Ok(())
        })
    }

    /// The passes of a position line's hand: stretch, number, stretch, ...
    #[wasm_bindgen]
    pub fn form_jobs(position: &str) -> Result<Vec<usize>, JsError> {
        with(|f| f.jobs(position))
    }

    /// One pass as numbers ([`Former::pass`]).
    #[wasm_bindgen]
    pub fn form_pass(position: &str, stretch: usize, number: usize) -> Result<Vec<f64>, JsError> {
        with(|f| f.pass(position, stretch, number))
    }

    /// The hand's figures as JSON from the numbers of all its passes.
    #[wasm_bindgen]
    pub fn form_figures(position: &str, passes: &[f64]) -> Result<String, JsError> {
        with(|f| f.figures(position, passes))
    }

    /// This instance's memory in bytes (it grows and never shrinks).
    #[wasm_bindgen]
    pub fn form_memory() -> f64 {
        core::arch::wasm32::memory_size::<0>() as f64 * 65536.0
    }
}
