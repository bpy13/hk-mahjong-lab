//! The budget study's timer for Node WebAssembly (plan 2026-11-16 Task 39). One call,
//! [`time_setting`]: the network and belief model as bytes, a setting in
//! [`mahjong_search::budget::Setting`]'s text form, and the fixed positions'
//! `count` and `seed`; returns the JSON rows of `budget::timing_json` (one per
//! decision, warm-up rows included: the caller drops them, as the native example
//! does). Nothing else lives here; the app's engine is `crates/app-api`.
//!
//! Build: `wasm-pack build crates/search-wasm --target nodejs --release --out-dir <dir>`;
//! run: `node experiments/search_budget_timing.mjs <dir> <net.mjnn> <belief.mjnn|none>
//! <setting> <count> <seed>`.
use mahjong_search::budget::{time_agent, timing_json, timing_positions, Setting};
use mahjong_search::{BeliefModel, Mlp};
use std::sync::Arc;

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
