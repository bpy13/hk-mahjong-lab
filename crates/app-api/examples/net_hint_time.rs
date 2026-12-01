//! Time of the app's `hint_net` call (encode, one network forward pass, the reasons) on
//! 1,000 decisions with a choice, native (plan 2026-11-16 Task 37). The same loop runs
//! in Node on the WebAssembly build: `crates/app-api/examples/net_hint_time.mjs`.
//!
//! `cargo run --release -p mahjong-app-api --example net_hint_time -- runs/luckless48/final.mjnn`
use mahjong_app_api::Api;
use serde_json::Value;
use std::time::Instant;

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn main() {
    let path = std::env::args().nth(1).expect("path to an .mjnn file");
    let mut api = Api::new();
    let r: Value = serde_json::from_str(&api.set_net(&std::fs::read(&path).unwrap())).unwrap();
    assert!(r.get("error").is_none(), "{r}");
    let mut times = Vec::new();
    let mut seed = 0u64;
    while times.len() < 1000 {
        let g: Value = serde_json::from_str(&api.new_game(&format!(
            r#"{{"seed":{seed},"seats":4,"human_seats":[0,1,2,3]}}"#
        )))
        .unwrap();
        seed += 1;
        let id = g["game_id"].as_str().unwrap().to_string();
        loop {
            let l: Value = serde_json::from_str(&api.legal_actions(&id)).unwrap();
            let Some(seat) = l["seat"].as_u64() else {
                break;
            };
            let t = Instant::now();
            let h: Value = serde_json::from_str(&api.hint_net(&id, seat as usize)).unwrap();
            if l["actions"].as_array().unwrap().len() > 1 && times.len() < 1000 {
                times.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let a = h["moves"][0]["action"].to_string();
            let r: Value = serde_json::from_str(&api.apply(&id, &a)).unwrap();
            assert!(r.get("error").is_none(), "{r}");
        }
        api.drop_game(&id);
    }
    println!(
        "hint_net native median {:.0} us, p95 {:.0} us (1,000 decisions)",
        pct(&mut times.clone(), 0.5),
        pct(&mut times, 0.95)
    );
}
