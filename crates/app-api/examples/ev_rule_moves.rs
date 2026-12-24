//! The moves of the lab agent `evrule` on a fixed set of positions, as JSON: the app's and the
//! server's `expert` level must choose the same ones (hk-games checks its builds against this).
//!
//! ```text
//! cargo run --release -p mahjong-app-api --example ev_rule_moves -- <net.mjnn> <ev.mjnn> <hands>
//! ```
//!
//! Hands 1 to `hands` are dealt as the app deals them (`new_game` with that seed and
//! `min_faan` 1). At each decision with a choice the agent names its move; it is played, but
//! every eighth time on average a random legal move is, so the set also holds positions the
//! agent's own play does not reach. Output: `{"hands": [{"seed", "played", "expert"}]}`, action
//! codes by decision; `expert` is -1 where only one move is legal.

use mahjong_app_api::shapes::rules_from_json;
use mahjong_games::{Game, Policy};
use mahjong_hk::State;
use mahjong_search::Agent;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [net, ev, hands] = &args[..] else {
        panic!("usage: ev_rule_moves <net.mjnn> <ev.mjnn> <hands>");
    };
    let agent = Agent::parse(&format!("evrule:path={net},ev={ev},margin=2")).unwrap();
    let rules = rules_from_json(Some(&json!({"min_faan": "1"}))).unwrap();
    let mut out = Vec::new();
    for seed in 1..=hands.parse::<u64>().expect("a number of hands") {
        let mut state = State::new_deal(rules, &mut ChaCha8Rng::seed_from_u64(seed));
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5bd1_e995);
        let (mut played, mut expert) = (Vec::new(), Vec::new());
        while state.current_player().is_some() {
            let legal = state.legal_actions_vec();
            let pick = agent.choose(&state, &legal, &mut rng);
            let mv = if rng.gen_range(0..8u32) == 0 {
                legal[rng.gen_range(0..legal.len() as u32) as usize]
            } else {
                pick
            };
            expert.push(if legal.len() == 1 {
                -1
            } else {
                i32::from(pick.code())
            });
            played.push(mv.code());
            state.apply(mv);
        }
        out.push(json!({"seed": seed, "played": played, "expert": expert}));
    }
    println!("{}", json!({ "hands": out }));
}
