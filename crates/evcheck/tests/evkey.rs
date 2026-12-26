//! `evkey cmd=carry` with its play-outs (plan 2026-11-16 Task 79): the hands
//! carried from one decision to the next, each legal move played to the end on
//! every joined layout, in a file of the key's shape; and a network that prices
//! the lines apart from the one that plays; and the option that prices the
//! kinds of a kept draw (plan Task 81); and a network in two parts that prices
//! the lines (plan Task 83). A tiny network stands in for each and the
//! populations are small, to keep the debug build quick. No figure is read
//! against a key here.

mod common;

use common::{run, tiny_value_net};
use serde_json::Value;
use std::path::Path;

const HALVES: usize = 2;
const LAYOUTS: usize = 6;

/// The positions `carry` wrote hands for in `out`, by id.
fn written(out: &Path) -> Vec<Value> {
    let mut v: Vec<Value> = std::fs::read_dir(out)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|p| {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            name.starts_with("pos-")
        })
        .map(|p| serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap())
        .filter(|v: &Value| v.get("halves").is_some())
        .collect();
    v.sort_by_key(|x| x["id"].as_u64().unwrap());
    v
}

#[test]
fn carry_plays_its_layouts_in_the_keys_shape() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let positions = root.join("tests/data/review-positions.jsonl");
    let dir = std::env::temp_dir().join(format!("evkey-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let net = dir.join("tiny.mjnn");
    std::fs::write(&net, tiny_value_net()).unwrap();
    let s = |p: &Path| p.to_string_lossy().into_owned();
    let carry = |name: &str, extra: &[String]| -> Vec<Value> {
        let out = dir.join(name);
        let mut a = vec![
            "cmd=carry".to_string(),
            format!("net={}", s(&net)),
            format!("positions={}", s(&positions)),
            format!("out={}", s(&out)),
            "n=16".into(),
            format!("halves={HALVES}"),
            format!("layouts={LAYOUTS}"),
            "marks=0".into(),
            "max_discards=20".into(),
            "seed=3".into(),
            "threads=4".into(),
        ];
        a.extend(extra.iter().cloned());
        run(env!("CARGO_BIN_EXE_evkey"), &a);
        written(&out)
    };
    let plain = carry("plain", &[]);
    let played = carry("played", &["play=1".to_string()]);
    let split = carry(
        "split",
        &["play=1".to_string(), format!("seat_net={}", s(&net))],
    );
    let priced = carry("priced", &["adapt=1".to_string()]);
    // (the search crate's test data: a small pair with random weights)
    let pair = root.join("../search/tests/data/pair-tiny-all.mjnn");
    let paired = carry(
        "paired",
        &["play=1".to_string(), format!("seat_pair={}", s(&pair))],
    );
    assert!(played.len() >= 3, "{} positions with hands", played.len());

    // (a hand's first decision has no seen choice to price: no call there)
    let mut calls = 0;
    for v in &played {
        let id = v["id"].as_u64().unwrap();
        let moves = v["legal"].as_array().unwrap().len();
        assert!(moves >= 2, "position {id}");
        assert_eq!(v["model_logp"].as_array().unwrap().len(), moves);
        assert_eq!(v["win_legal"], false);
        assert_eq!(v["marks"], false);
        assert!(v.get("seat_net").is_none());
        assert!(v.get("seat_pair").is_none());
        assert!(v.get("adapt").is_none());
        let halves = v["halves"].as_array().unwrap();
        assert_eq!(halves.len(), HALVES);
        for h in halves {
            let points = h["points"].as_array().unwrap();
            assert_eq!(points.len(), LAYOUTS, "position {id}");
            assert!(points.iter().all(|r| r.as_array().unwrap().len() == moves));
            assert_eq!(h["hands"].as_array().unwrap().len(), LAYOUTS);
            calls += h["calls"].as_u64().unwrap();
        }
        // The play changes no hand: without it the same layouts are drawn.
        if let Some(p) = plain.iter().find(|p| p["id"] == v["id"]) {
            assert!(p.get("legal").is_none());
            for (a, b) in p["halves"].as_array().unwrap().iter().zip(halves) {
                assert!(a.get("points").is_none());
                assert_eq!(a["hands"], b["hands"], "position {id}");
                assert_eq!(a["logw"], b["logw"], "position {id}");
            }
        }
    }
    assert!(calls > 0);
    // The same network named as the lines' own gives the same file, and says so.
    assert_eq!(split.len(), played.len());
    for (a, b) in split.iter().zip(&played) {
        assert_eq!(a["id"], b["id"]);
        assert_eq!(a["seat_net"], true);
        assert_eq!(a["legal"], b["legal"]);
        for (x, y) in a["halves"]
            .as_array()
            .unwrap()
            .iter()
            .zip(b["halves"].as_array().unwrap())
        {
            assert_eq!(x["hands"], y["hands"]);
            assert_eq!(x["points"], y["points"]);
        }
    }
    // A step that prices the kinds of a kept draw says so, and still writes
    // whole layouts.
    assert!(priced.len() >= 3, "{} positions with hands", priced.len());
    for v in &priced {
        assert_eq!(v["adapt"], true);
        for h in v["halves"].as_array().unwrap() {
            assert_eq!(h["hands"].as_array().unwrap().len(), LAYOUTS);
        }
    }
    // A network in two parts prices the lines and the file says so. The tiny
    // network still plays: the file keeps the key's shape, and the odds it
    // states for the position's own moves are that network's.
    assert!(paired.len() >= 3, "{} positions with hands", paired.len());
    let mut other_hands = false;
    for v in &paired {
        assert_eq!(v["seat_net"], true);
        assert_eq!(v["seat_pair"], true);
        let moves = v["legal"].as_array().unwrap().len();
        let halves = v["halves"].as_array().unwrap();
        assert_eq!(halves.len(), HALVES);
        for h in halves {
            let points = h["points"].as_array().unwrap();
            assert_eq!(points.len(), LAYOUTS);
            assert!(points.iter().all(|r| r.as_array().unwrap().len() == moves));
            assert_eq!(h["hands"].as_array().unwrap().len(), LAYOUTS);
        }
        if let Some(p) = played.iter().find(|p| p["id"] == v["id"]) {
            assert_eq!(v["legal"], p["legal"]);
            assert_eq!(v["model_logp"], p["model_logp"]);
            other_hands |= v["halves"][0]["hands"] != p["halves"][0]["hands"];
        }
    }
    assert!(
        other_hands,
        "the pair's odds chose the same hands everywhere"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
