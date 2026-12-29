//! The whole-hand form split across worker threads (plan 2026-11-16 Task 106)
//! gives the routine's own figures bit for bit: a practice hand's passes as
//! the numbers a worker sends, joined in another order. The search crate's
//! tiny networks and small sizes: the test build is slow.

use mahjong_evcheck::form::{Answer, Form, Hand, Networks, PassRun};
use mahjong_evcheck::hands::PopCfg;
use mahjong_evcheck::positions::{draw_position, Position};
use mahjong_evcheck::Model;
use mahjong_hk::RuleSet;
use mahjong_search::{EvNet, HandModel, Mlp, PairNet};
use mahjong_search_wasm::form::{numbers, Former};
use serde_json::Value;
use std::sync::Arc;

fn data(name: &str) -> Vec<u8> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../search/tests/data/");
    std::fs::read(format!("{dir}{name}")).unwrap()
}

const NET: &str = "ev-tiny-net.mjnn";

fn former(stretches: &str) -> Result<Former, String> {
    Former::new(
        &data(NET),
        &data("pair-tiny-suit.mjnn"),
        &data(NET),
        &data("hand-tiny.mjhm"),
        &data("ev-tiny.mjnn"),
        stretches,
    )
}

/// The first practice hand of the tiny network with 30 to 40 discards.
fn position() -> Position {
    let player = Model::new(Arc::new(Mlp::from_bytes(&data(NET)).unwrap()));
    (0u64..)
        .filter_map(|h| draw_position(&player, 16, h, 30))
        .find(|p| (30..=40).contains(&p.discards))
        .unwrap()
}

#[test]
fn passes_joined_equal_the_routines_own_figures() {
    let mut former = former("26:1x2@2,31:2x1@2").unwrap();
    let pop = PopCfg {
        n: 4,
        replace: 1,
        retime: 1,
        last: 1,
        swap: 1,
        ..former.cfg.pass.pop
    };
    former.cfg.pass.pop = pop;
    former.cfg.pass.step = PopCfg { last: 2, ..pop };
    let p = position();
    let line = p.to_json().to_string();

    let net = |name: &str| Mlp::from_bytes(&data(name)).unwrap();
    let pair = PairNet::from_bytes(&data("pair-tiny-suit.mjnn")).unwrap();
    let mut networks = Networks::new(net(NET), pair, net(NET)).unwrap();
    let hands = HandModel::from_bytes(&data("hand-tiny.mjhm")).unwrap();
    networks.set_hand_model(hands).unwrap();
    let early = EvNet::from_bytes(&data("ev-tiny.mjnn")).unwrap();
    networks.set_early(early).unwrap();
    let hand = Hand {
        id: p.id as u64,
        rules: RuleSet::default(),
        wall: &p.wall,
        actions: &p.actions,
    };
    let form = Form::new(hand, &former.cfg, networks.nets(None), true).unwrap();
    let jobs = form.jobs();
    assert_eq!(jobs, [(0, 0), (1, 0), (1, 1)]);
    let listed: Vec<usize> = jobs.iter().flat_map(|&(s, n)| [s, n]).collect();
    assert_eq!(former.jobs(&line).unwrap(), listed);
    let runs: Vec<PassRun> = jobs.iter().map(|&(s, n)| form.pass(s, n)).collect();
    let want = form.answers(&runs);
    let figured = |s: Option<usize>| {
        let is = |(i, a): &&(usize, Answer)| {
            form.decisions[*i].stretch == s && matches!(a, Answer::Figures { .. })
        };
        want.iter().filter(is).count()
    };
    let counts = [None, Some(0), Some(1)].map(figured);
    assert!(
        counts[1] > 1 && counts[2] > 0,
        "figures by stretch: {counts:?}"
    );

    let passes: Vec<Vec<f64>> = runs.iter().rev().map(|r| numbers(r).unwrap()).collect();
    let all = passes.concat();
    assert_eq!(former.answers(&line, &all).unwrap(), want);
    let json: Value = serde_json::from_str(&former.figures(&line, &all).unwrap()).unwrap();
    assert_eq!(json["seat"], p.seat);
    assert_eq!(json["decisions"], Value::Array(form.json(&want)));

    // A worker's own pass gives the same numbers, but for the seconds.
    let mut again = former.pass(&line, 1, 1).unwrap();
    let decisions = runs[2].steps.len();
    assert_eq!(decisions, 1, "the seconds stand once in the numbers");
    again[4..6].copy_from_slice(&passes[0][4..6]);
    assert_eq!(again, passes[0]);

    // A pass that is missing, there twice or cut short is refused, and so is
    // one the hand does not have.
    let refused = |numbers: &[f64]| former.answers(&line, numbers).unwrap_err();
    assert!(refused(&passes[1..].concat()).contains("[(0, 0), (1, 0)]"));
    assert!(refused(&[&all[..], &passes[0]].concat()).contains("(1, 1), (1, 1)"));
    assert!(refused(&all[..all.len() - 1]).contains("cut short"));
    assert!(former.pass(&line, 1, 2).is_err());
}

#[test]
fn files_the_form_cannot_use_are_refused() {
    assert!(former("24:3x48@12,36:3x64@12,48:5x128").is_ok());
    assert!(former("36:3x64,24:3x48").is_err());
    let swapped = Former::new(
        &data(NET),
        &data(NET),
        &data(NET),
        &data("hand-tiny.mjhm"),
        &data("ev-tiny.mjnn"),
        "48:5x128",
    );
    assert!(swapped.is_err(), "a player in the pair's place");
}
