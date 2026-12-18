//! The review split across worker threads (plan 2026-11-16 Task 53) gives the
//! engine's own answer bit for bit: on 3 benchmark positions
//! (`crates/evcheck/tests/data/review-positions.jsonl`), both readings cut into
//! 3 parts and merged equal `solver::review_with` with the same seed, for the
//! reference with the look-ahead and the one without. A small network with a
//! value head stands in for the app's (not in git), and the layouts are fewer
//! (8 and 16) to keep the debug build quick.

use mahjong_app_api::solver::{review_second_pass, review_spec, review_with, ReviewSpec, Reviewed};
use mahjong_search::{BeliefModel, Mlp};
use mahjong_search_wasm::review::{Decision, Reading, Reviewer};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// A one-layer MJNN v2 network with a `policy` and a 4-wide `value` output whose
/// weights follow a fixed pattern (as `solver.rs`'s test network).
fn tiny_value_net() -> Vec<u8> {
    const POLICY: u32 = 134;
    let out = POLICY + 4;
    let mut b = b"MJNN".to_vec();
    let u32s = |b: &mut Vec<u8>, xs: &[u32]| xs.iter().for_each(|x| b.extend(x.to_le_bytes()));
    u32s(&mut b, &[2, 0, 2]);
    b.extend(6u32.to_le_bytes());
    b.extend(b"policy");
    u32s(&mut b, &[0, POLICY]);
    b.extend(5u32.to_le_bytes());
    b.extend(b"value");
    u32s(&mut b, &[POLICY, 4]);
    u32s(&mut b, &[1, out, 1]);
    for _ in 0..2 {
        for c in 0..out {
            let x = if c < POLICY {
                ((c * 37) % 11) as f32 * 0.4
            } else {
                [0.5f32, -0.2, 0.1, -0.4][(c - POLICY) as usize]
            };
            b.extend(x.to_le_bytes());
        }
    }
    b
}

fn key(r: &Reviewed) -> Vec<(u16, u64, u64)> {
    r.moves
        .iter()
        .map(|m| (m.action.code(), m.ev.to_bits(), m.percent.to_bits()))
        .collect()
}

#[test]
fn parts_merged_equal_the_engines_review() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let belief_bytes = std::fs::read(root.join("../../models/belief.mjnn")).unwrap();
    let net_bytes = tiny_value_net();
    let reviewer = Reviewer::new(&net_bytes, &belief_bytes).unwrap();
    let net = Arc::new(Mlp::from_bytes(&net_bytes).unwrap());
    let belief = Arc::new(BeliefModel::from_mlp(Mlp::from_bytes(&belief_bytes).unwrap()).unwrap());
    let lines =
        std::fs::read_to_string(root.join("../evcheck/tests/data/review-positions.jsonl")).unwrap();
    let decisions: Vec<Decision> = lines
        .lines()
        .filter_map(|l| Reviewer::decision(l, 1).ok())
        .take(3)
        .collect();
    assert_eq!(decisions.len(), 3);
    for name in ["review", "review-no-value"] {
        let spec = ReviewSpec {
            d4_layouts: review_spec(name).d4_layouts.min(8),
            full_layouts: 16,
            // The tiny network has no trunk for `review`'s result head.
            value_head: None,
            ..review_spec(name).clone()
        };
        for d in &decisions {
            let rows = |reading| {
                let mut rows = Vec::new();
                for part in [2, 0, 1] {
                    rows.extend(reviewer.part(&spec, d, reading, part, 3).unwrap());
                }
                rows
            };
            let d4 = if spec.d4_layouts > 0 {
                rows(Reading::D4)
            } else {
                assert!(reviewer.part(&spec, d, Reading::D4, 0, 3).is_err());
                Vec::new()
            };
            let merged = reviewer.merge(&spec, d, &d4, &rows(Reading::Full)).unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let whole = review_with(
                &spec,
                &net,
                Some(&belief),
                &d.state,
                d.seed,
                None,
                &d.legal,
                &stop,
            )
            .unwrap();
            assert!(merged.complete);
            assert_eq!(merged.moves.len(), d.legal.len(), "every legal move scored");
            assert_eq!(key(&merged), key(&whole), "{name}, position {}", d.id);
        }
    }
    // As the app reviews: the network's top three and one played move (its fourth).
    let spec = ReviewSpec {
        d4_layouts: 8,
        full_layouts: 16,
        value_head: None,
        ..review_spec("review").clone()
    };
    let line = lines
        .lines()
        .find(|l| Reviewer::decision(l, 1).is_ok())
        .unwrap();
    let d = reviewer.as_in_the_app(Reviewer::decision(line, 1).unwrap());
    assert_eq!(d.forced.len(), 1);
    let d4 = reviewer.part(&spec, &d, Reading::D4, 0, 1).unwrap();
    let full = reviewer.part(&spec, &d, Reading::Full, 0, 1).unwrap();
    let merged = reviewer.merge(&spec, &d, &d4, &full).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let whole = review_with(
        &spec,
        &net,
        Some(&belief),
        &d.state,
        d.seed,
        None,
        &d.forced,
        &stop,
    )
    .unwrap();
    assert_eq!(merged.moves.len(), 4);
    assert_eq!(key(&merged), key(&whole));
}

/// The second pass (Task 58) cut into parts and merged equals the engine's
/// `review_second_pass` of `review_with`'s answer, as the app reviews (one
/// played move, the network's fourth choice), bit for bit.
#[test]
fn second_pass_parts_merged_equal_the_engines() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let belief_bytes = std::fs::read(root.join("../../models/belief.mjnn")).unwrap();
    let net_bytes = tiny_value_net();
    let reviewer = Reviewer::new(&net_bytes, &belief_bytes).unwrap();
    let net = Arc::new(Mlp::from_bytes(&net_bytes).unwrap());
    let belief = Arc::new(BeliefModel::from_mlp(Mlp::from_bytes(&belief_bytes).unwrap()).unwrap());
    let mut spec = ReviewSpec {
        d4_layouts: 8,
        full_layouts: 16,
        value_head: None,
        ..review_spec("review").clone()
    };
    spec.second_pass.as_mut().unwrap().layouts = 6;
    let lines =
        std::fs::read_to_string(root.join("../evcheck/tests/data/review-positions.jsonl")).unwrap();
    let line = lines
        .lines()
        .find(|l| Reviewer::decision(l, 1).is_ok())
        .unwrap();
    let d = reviewer.as_in_the_app(Reviewer::decision(line, 1).unwrap());
    assert!(reviewer.needs_second(&d));
    let rows = |reading| {
        let mut rows = Vec::new();
        for part in [1, 0] {
            rows.extend(reviewer.part(&spec, &d, reading, part, 2).unwrap());
        }
        rows
    };
    let (d4, full, second) = (
        rows(Reading::D4),
        rows(Reading::Full),
        rows(Reading::Second),
    );
    let merged = reviewer
        .merge_second(&spec, &d, &d4, &full, &second)
        .unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let first = review_with(
        &spec,
        &net,
        Some(&belief),
        &d.state,
        d.seed,
        None,
        &d.forced,
        &stop,
    )
    .unwrap();
    let whole = review_second_pass(
        &spec,
        &net,
        Some(&belief),
        &d.state,
        d.seed,
        &first,
        d.forced[0],
        None,
        &stop,
    )
    .unwrap();
    assert_eq!(key(&merged), key(&whole));
    let human = d.forced[0];
    assert_ne!(
        merged.get(human).unwrap().ev.to_bits(),
        first.get(human).unwrap().ev.to_bits(),
        "the second pass rereads the human's move"
    );
}

/// The late reading (Task 59) and the middle one (Task 60) cut into parts and
/// merged equal the engine's `late_search` and `late_from`, bit for bit. The
/// app network is not in git: `models/stage-imitation.mjnn` (the same input row
/// and trunk shape) and the search crate's small hand model stand in, with 2
/// layouts in the middle and 3 late.
#[test]
fn late_parts_merged_equal_the_engines() {
    use mahjong_app_api::solver::{late_from, late_search, reading_at};
    use mahjong_search::HandModel;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let belief_bytes = std::fs::read(root.join("../../models/belief.mjnn")).unwrap();
    let net_bytes = std::fs::read(root.join("../../models/stage-imitation.mjnn")).unwrap();
    let hand_bytes = std::fs::read(root.join("../search/tests/data/hand-tiny.mjhm")).unwrap();
    let mut reviewer = Reviewer::new(&net_bytes, &belief_bytes).unwrap();
    reviewer.set_hand(&hand_bytes).unwrap();
    let net = Arc::new(Mlp::from_bytes(&net_bytes).unwrap());
    let hand = Arc::new(HandModel::from_bytes(&hand_bytes).unwrap());
    let mut spec = review_spec("review").clone();
    let middle = spec.middle.as_mut().unwrap();
    // The shipped middle reading starts at the 32nd discard; the test reads from the 24th.
    middle.from = 24;
    middle.layouts = 2;
    middle.late_layouts = Some(3);
    let lines =
        std::fs::read_to_string(root.join("../evcheck/tests/data/review-positions.jsonl")).unwrap();
    let mut on = spec.clone();
    on.late.as_mut().unwrap().on = true;
    on.middle.as_mut().unwrap().on = true;
    for (stage, layouts) in [((24..48), 2), ((48..usize::MAX), 3)] {
        let line = lines
            .lines()
            .find(|l| Reviewer::decision(l, 1).is_ok_and(|d| stage.contains(&d.discards)))
            .expect("a decision in the stage");
        let d = reviewer.as_in_the_app(Reviewer::decision(line, 1).unwrap());
        let mut rows = Vec::new();
        for part in [1, 0] {
            rows.extend(reviewer.part(&spec, &d, Reading::Late, part, 2).unwrap());
        }
        let merged = reviewer.merge_late(&spec, &d, &rows).unwrap();
        let late = reading_at(&on, d.discards).unwrap();
        assert_eq!(late.layouts, layouts, "{} discards", d.discards);
        let whole = late_search(&on, &late, &net, &hand, d.seed, None, None)
            .unwrap()
            .analyse(&d.state, &d.forced);
        assert_eq!(key(&merged), key(&late_from(&late, &whole)));
        assert_eq!(merged.d4_layouts, layouts);
        assert_eq!(
            merged.moves.len(),
            d.legal.len(),
            "every legal move is read"
        );
        assert!(reviewer.late_draws(&d, 3).unwrap() > 0);
    }
}
