//! `evkey cmd=carry` with its play-outs (plan 2026-11-16 Task 79): the hands
//! carried from one decision to the next, each legal move played to the end on
//! every joined layout, in a file of the key's shape; and a network that prices
//! the lines apart from the one that plays; and the option that prices the
//! kinds of a kept draw (plan Task 81); and a network in two parts that prices
//! the lines (plan Task 83), the lean way too (plan Task 91); and the hand
//! model's tables at the hand's decisions, with a late start (plan Task 93).
//! A tiny network stands in for each and the populations are small, to keep
//! the debug build quick. No figure is read against a key here.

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

#[test]
fn carry_takes_the_lean_way_and_the_hand_models_tables() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let positions = root.join("tests/data/review-positions.jsonl");
    let dir = std::env::temp_dir().join(format!("evkey-lean-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let net = dir.join("tiny.mjnn");
    std::fs::write(&net, tiny_value_net()).unwrap();
    let s = |p: &Path| p.to_string_lossy().into_owned();
    // (the search crate's test data: a small pair with random weights that
    // is split by suit and reads the raw planes only)
    let pair = root.join("../search/tests/data/pair-tiny-suit.mjnn");
    let args = |name: &str, extra: &[String]| -> Vec<String> {
        let mut a = vec![
            "cmd=carry".to_string(),
            format!("net={}", s(&net)),
            format!("seat_pair={}", s(&pair)),
            format!("positions={}", s(&positions)),
            format!("out={}", s(&dir.join(name))),
            "n=4".into(),
            "halves=1".into(),
            format!("layouts={LAYOUTS}"),
            "marks=0".into(),
            // (short hands and one half: the debug build is slow)
            "max_discards=13".into(),
            "seed=3".into(),
            "threads=4".into(),
        ];
        a.extend(extra.iter().cloned());
        a
    };
    let carry = |name: &str, extra: &[String]| -> Vec<Value> {
        run(env!("CARGO_BIN_EXE_evkey"), &args(name, extra));
        written(&dir.join(name))
    };
    // The same hands, with what each layout weighs and the calls made.
    let same = |a: &[Value], b: &[Value]| {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x["id"], y["id"]);
            let (hx, hy) = (
                x["halves"].as_array().unwrap(),
                y["halves"].as_array().unwrap(),
            );
            assert_eq!(hx.len(), hy.len());
            for (p, q) in hx.iter().zip(hy) {
                assert_eq!(p["hands"], q["hands"], "position {}", x["id"]);
                assert_eq!(p["logw"], q["logw"], "position {}", x["id"]);
                assert_eq!(p["calls"], q["calls"], "position {}", x["id"]);
            }
        }
    };

    // The lean way changes no hand: the file is the plain one. (Its first
    // level is the library's test: `the_lean_way_draws_the_same_lines`.)
    let plain = carry("plain", &[]);
    assert!(plain.len() >= 3, "{} positions with hands", plain.len());
    for v in &plain {
        assert_eq!(v["seat_pair"], true);
        assert!(v.get("table_offers").is_none() && v.get("cut_from").is_none());
        for h in v["halves"].as_array().unwrap() {
            assert_eq!(h["hands"].as_array().unwrap().len(), LAYOUTS);
            assert!(h.get("table_cuts").is_none());
        }
    }
    same(&carry("lean", &["lean=2".to_string()]), &plain);

    // The decisions `carry` steps through, and a made-up table for each: it
    // puts more copies of every kind in a hand than plain chance does.
    let cuts_file = dir.join("cuts.jsonl");
    run(
        env!("CARGO_BIN_EXE_evkey"),
        &[
            "cmd=cuts".to_string(),
            format!("positions={}", s(&positions)),
            format!("out={}", s(&cuts_file)),
        ],
    );
    let cuts: Vec<Value> = std::fs::read_to_string(&cuts_file)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let lasts = cuts.iter().filter(|c| c["last"] == true).count();
    assert_eq!(lasts, 20, "one last line for each position of the file");
    assert!(cuts.len() > 3 * lasts, "{} decisions", cuts.len());
    let chances: Vec<f64> = [0.3, 0.3, 0.2, 0.15, 0.05].repeat(3 * 34);
    let tables: Vec<String> = cuts
        .iter()
        .map(|c| {
            let id = c["id"].as_u64().unwrap() * 100_000 + c["upto"].as_u64().unwrap();
            serde_json::json!({ "id": id, "p": chances }).to_string()
        })
        .collect();
    let tables_file = dir.join("tables.jsonl");
    std::fs::write(&tables_file, tables.join("\n") + "\n").unwrap();

    // With the table at the start and at offers, and a start at the 6th
    // discard: the file says so, every decision read finds its table, and no
    // earlier decision is read. The lean way still changes no hand.
    let table = vec![
        format!("cut_tables={}", s(&tables_file)),
        "table_start=1".to_string(),
        "table_offers=1".to_string(),
        "cut_from=6".to_string(),
    ];
    let tabled = carry("tabled", &table);
    let lean: Vec<String> = table
        .iter()
        .cloned()
        .chain(["lean=2".to_string()])
        .collect();
    same(&carry("tabled-lean", &lean), &tabled);
    assert_eq!(tabled.len(), plain.len());
    let (mut other_hands, mut fewer) = (false, false);
    for (v, p) in tabled.iter().zip(&plain) {
        assert_eq!(v["id"], p["id"]);
        assert_eq!(v["table_offers"], true);
        assert_eq!(v["table_start"], true);
        assert_eq!(v["cut_from"], 6);
        let halves = v["halves"].as_array().unwrap();
        for (h, q) in halves.iter().zip(p["halves"].as_array().unwrap()) {
            assert_eq!(h["hands"].as_array().unwrap().len(), LAYOUTS);
            let read = h["cuts"].as_array().unwrap();
            assert_eq!(h["table_cuts"], read.len());
            assert_eq!(h["no_table_cuts"], 0);
            let (_, earlier) = read.split_last().unwrap();
            assert!(earlier.iter().all(|c| c["discards"].as_u64().unwrap() >= 6));
            fewer |= read.len() < q["cuts"].as_array().unwrap().len();
            other_hands |= h["hands"] != q["hands"];
        }
    }
    assert!(fewer, "no decision was stepped over");
    assert!(other_hands, "the table chose the same hands everywhere");

    // The table at the start only: the file says which of the two it took.
    let start = carry("start", &[table[0].clone(), table[1].clone()]);
    assert_eq!(start.len(), plain.len());
    for v in &start {
        assert_eq!(v["table_start"], true);
        assert_eq!(v["table_offers"], false);
        assert!(v.get("cut_from").is_none());
    }

    // An option that cannot be met is refused.
    for (extra, why) in [
        ("table_offers=1", "need cut_tables="),
        ("lean=3", "lean= is 0, 1 or 2"),
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_evkey"))
            .args(args("refused", &[extra.to_string()]))
            .output()
            .unwrap();
        assert!(!out.status.success(), "{extra}");
        let said = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(said.contains(why), "{extra}: {said}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
