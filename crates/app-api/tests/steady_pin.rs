//! Plan 2026-11-16 Task 57 changed the search crate (a value head apart from its
//! network, and each layout's reading marked as a value read or a result) for
//! the review only. This pins that the hint and the grade, which read the steady
//! search (`solver::ranked`), answer bit for bit as before on stored positions.
//! The hashes were recorded with the code before Task 57.

use mahjong_app_api::Api;
use serde_json::{json, Value};

fn ok(s: &str) -> Value {
    let v: Value = serde_json::from_str(s).unwrap_or_else(|e| panic!("bad JSON {e}: {s}"));
    assert!(v.get("error").is_none(), "unexpected error: {v}");
    v
}

/// FNV-1a of `text`.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

/// A call's answer without its timing.
fn untimed(mut v: Value) -> String {
    v.as_object_mut().unwrap().remove("budget_used_ms");
    v.to_string()
}

/// The stored position of `seed`: `hard` bots (rule-based, no network yet) play
/// until seat 0 has a choice of three moves or more after 12 actions.
fn stored_position(api: &mut Api, seed: u64) -> String {
    let v = ok(&api.new_game(&json!({ "seats": 4, "seed": seed, "human_seats": [0] }).to_string()));
    let id = v["game_id"].as_str().unwrap().to_string();
    for n in 0.. {
        let view = ok(&api.view(&id, 0));
        assert!(!view["over"].as_bool().unwrap(), "hand ended early");
        let legal = ok(&api.legal_actions(&id));
        if n >= 12 && view["your_turn"] == true && legal["actions"].as_array().unwrap().len() > 2 {
            break;
        }
        let action = ok(&api.bot_action(&id, "hard", 0));
        ok(&api.apply(&id, &action.to_string()));
    }
    id
}

#[test]
fn the_hint_and_the_grade_answer_as_before() {
    let mut api = Api::new();
    let ids: Vec<String> = [3u64]
        .iter()
        .map(|&s| stored_position(&mut api, s))
        .collect();
    // A network in git with a value head, so the steady search reads it after 4 discards.
    let net =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/stage-imitation.mjnn");
    ok(&api.set_net(&std::fs::read(net).expect("models/stage-imitation.mjnn is in git")));
    let mut got = Vec::new();
    for id in &ids {
        // Budget 0: no time limit, every layout played.
        let hint = ok(&api.hint(id, 0, 0));
        let pos = ok(&api.snapshot(id)).to_string();
        let legal = ok(&api.legal_actions(id));
        let last = legal["actions"].as_array().unwrap().last().unwrap().clone();
        let grade = ok(&api.grade(&pos, &last.to_string(), 0));
        got.push((fnv(&untimed(hint)), fnv(&untimed(grade))));
    }
    eprintln!("{got:?}");
    assert_eq!(got, WANT);
}

const WANT: [(u64, u64); 1] = [(11124122854490052816, 14579929163509161136)];
