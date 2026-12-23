//! The EV rule's timer (plan 2026-11-16 Task 61) on the small test model of
//! `crates/search/tests/data`: one row a position, and an error object for files
//! the rule cannot play.

use mahjong_search_wasm::time_rule_impl;
use serde_json::Value;

fn data(name: &str) -> Vec<u8> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../search/tests/data/");
    std::fs::read(format!("{dir}{name}")).unwrap()
}

#[test]
fn the_rule_is_timed_on_every_position() {
    let (net, ev) = (data("ev-tiny-net.mjnn"), data("ev-tiny.mjnn"));
    let rows: Value = serde_json::from_str(&time_rule_impl(&net, &ev, 2.0, 3, 7)).unwrap();
    let rows = rows.as_array().expect("rows");
    assert_eq!(rows.len(), 3);
    for r in rows {
        assert!(r["ms"].as_f64().unwrap() > 0.0);
        assert!(r["legal"].as_u64().unwrap() > 1);
    }
}

#[test]
fn files_the_rule_cannot_play_give_an_error() {
    let (net, ev) = (data("ev-tiny-net.mjnn"), data("ev-tiny.mjnn"));
    for text in [
        time_rule_impl(&net, &net, 2.0, 1, 7),
        time_rule_impl(&ev, &ev, 2.0, 1, 7),
        time_rule_impl(&net, &ev, -1.0, 1, 7),
    ] {
        let v: Value = serde_json::from_str(&text).unwrap();
        assert!(v["error"].is_string(), "{text}");
    }
}
