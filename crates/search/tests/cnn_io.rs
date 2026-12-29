//! MJNN v3, the suit-shared CNN (plan Task 14): loading, the forward pass's
//! invariants, int8 weights and malformed files. The PyTorch side checks the
//! numbers against its own forward pass (`python/tests/test_cnn.py`).

use mahjong_games::{play_out, Game, Policy};
use mahjong_hk::{Action, RuleSet, State};
use mahjong_search::agent::DEFAULT_LEAF_DEPTH;
use mahjong_search::cnn::{skip_zeros, Asked, OUTPUT_LEN, POLICY_LEN, TARGET_LEN, UNUSED_TARGET};
use mahjong_search::features::{
    encode, encode_history, encode_passed, HISTORY_LEN, HISTORY_PLANES, HISTORY_SCALARS,
    PASSED_LEN, PASSED_PLANES, PLANES, STATE_LEN,
};
use mahjong_search::net::top_actions;
use mahjong_search::pimc::VALUE_LOG_SCALE;
use mahjong_search::{
    pimc_with_leaf, Agent, Analysis, Bot, LeafValue, Mlp, NetPolicy, PimcConfig, Rollout,
    WorldSampler,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::sync::Arc;

/// Tiny hyper-parameters: channels, blocks, kernel, honour_hidden, merge, value_hidden.
const C: usize = 6;
const BLOCKS: usize = 2;
const K: usize = 3;
const HH: usize = 10;
const M: usize = 12;
const VH: usize = 5;
const REST: usize = PLANES * 7 + 49;

fn name(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u32).to_le_bytes());
    b.extend(s.as_bytes());
}

fn tensor_list(c: usize, k: usize, passed: bool, history: bool) -> Vec<(String, Vec<usize>)> {
    let (mut rest, mut planes) = if passed {
        (REST + PASSED_PLANES * 7 + 12, PLANES + PASSED_PLANES)
    } else {
        (REST, PLANES)
    };
    if history {
        rest += HISTORY_PLANES * 7 + HISTORY_SCALARS;
        planes += HISTORY_PLANES;
    }
    let mut t: Vec<(String, Vec<usize>)> = vec![
        ("honour1.weight".into(), vec![HH, rest]),
        ("honour1.bias".into(), vec![HH]),
        ("honour2.weight".into(), vec![HH, HH]),
        ("honour2.bias".into(), vec![HH]),
        ("stem.weight".into(), vec![c, planes, k]),
        ("stem.bias".into(), vec![c]),
    ];
    for i in 0..BLOCKS {
        t.push((format!("blocks.{i}.ctx.weight"), vec![c, 2 * c + HH]));
        t.push((format!("blocks.{i}.ctx.bias"), vec![c]));
        for conv in ["conv1", "conv2"] {
            t.push((format!("blocks.{i}.{conv}.weight"), vec![c, c, k]));
            t.push((format!("blocks.{i}.{conv}.bias"), vec![c]));
        }
    }
    for (n, d) in [
        ("merge", vec![M, 2 * c + HH]),
        ("zproj", vec![c, M]),
        ("suit_policy", vec![4, c, 1]),
        ("honour_policy", vec![26, M]),
        ("flush_target", vec![6, c + M]),
        ("other_target", vec![9, M]),
        ("value1", vec![VH, M]),
        ("value2", vec![4, VH]),
    ] {
        t.push((format!("{n}.bias"), vec![d[0]]));
        t.push((format!("{n}.weight"), d));
    }
    t
}

/// A v3 file with pseudo-random weights; `int8` stores matrices as int8.
/// `edit` may change the tensor list before writing (malformed-file tests).
fn file(int8: bool, arch: &str, edit: impl Fn(&mut Vec<(String, Vec<usize>)>)) -> Vec<u8> {
    file_with(int8, arch, Passed::No, edit)
}

/// Whether a test file reads the passed block (plan 2026-11-09 Task 18), and how.
#[derive(Clone, Copy, PartialEq)]
enum Passed {
    No,
    Yes,
    /// The hyper-parameter and tensors of a passed network, but no `passed` slice.
    NoSlice,
}

fn file_with(
    int8: bool,
    arch: &str,
    passed: Passed,
    edit: impl Fn(&mut Vec<(String, Vec<usize>)>),
) -> Vec<u8> {
    file_blocks(int8, arch, passed, false, edit)
}

/// [`file_with`], and with `history` the history block of plan 2026-11-16
/// Task 3 (hyper-parameter, `history` slice after the others, wider tensors).
fn file_blocks(
    int8: bool,
    arch: &str,
    passed: Passed,
    history: bool,
    edit: impl Fn(&mut Vec<(String, Vec<usize>)>),
) -> Vec<u8> {
    file_of((C, K), int8, arch, passed, history, edit)
}

/// [`file_blocks`] with `c` channels and a kernel of `k` cells.
fn file_of(
    (c, k): (usize, usize),
    int8: bool,
    arch: &str,
    passed: Passed,
    history: bool,
    edit: impl Fn(&mut Vec<(String, Vec<usize>)>),
) -> Vec<u8> {
    let mut rng = SmallRng::seed_from_u64(5);
    let mut b = b"MJNN".to_vec();
    b.extend(3u32.to_le_bytes());
    let mut inputs = vec![("features", 0, STATE_LEN)];
    if passed == Passed::Yes {
        inputs.push(("passed", STATE_LEN, PASSED_LEN));
    }
    if history {
        let at = inputs.last().map_or(0, |s| s.1 + s.2);
        inputs.push(("history", at, HISTORY_LEN));
    }
    for slices in [
        inputs,
        vec![
            ("policy", 0, POLICY_LEN),
            ("target", POLICY_LEN, TARGET_LEN),
            ("value", POLICY_LEN + TARGET_LEN, 4),
        ],
    ] {
        b.extend((slices.len() as u32).to_le_bytes());
        for (n, off, len) in slices {
            name(&mut b, n);
            b.extend((off as u32).to_le_bytes());
            b.extend((len as u32).to_le_bytes());
        }
    }
    name(&mut b, arch);
    let mut hp = vec![
        ("channels", c),
        ("blocks", BLOCKS),
        ("kernel", k),
        ("honour_hidden", HH),
        ("merge", M),
        ("value_hidden", VH),
    ];
    if passed != Passed::No {
        hp.push(("passed", 1));
    }
    if history {
        hp.push(("history", 1));
    }
    b.extend((hp.len() as u32).to_le_bytes());
    for (n, v) in hp {
        name(&mut b, n);
        b.extend((v as u32).to_le_bytes());
    }
    let mut tensors = tensor_list(c, k, passed != Passed::No, history);
    edit(&mut tensors);
    b.extend((tensors.len() as u32).to_le_bytes());
    for (n, dims) in tensors {
        name(&mut b, &n);
        let len: usize = dims.iter().product();
        let q = int8 && dims.len() >= 2;
        b.extend((q as u32).to_le_bytes());
        b.extend((dims.len() as u32).to_le_bytes());
        for d in &dims {
            b.extend((*d as u32).to_le_bytes());
        }
        let scale = 0.3 / (len / dims[0]) as f32;
        if q {
            for _ in 0..dims[0] {
                b.extend((scale / 127.0).to_le_bytes());
            }
            for _ in 0..len {
                b.push(rng.gen_range(-127i8..=127) as u8);
            }
        } else {
            for _ in 0..len {
                b.extend((rng.gen_range(-1.0f32..1.0) * scale * 3.0).to_le_bytes());
            }
        }
    }
    b
}

fn positions(n: usize) -> Vec<Vec<f32>> {
    let mut rng = SmallRng::seed_from_u64(9);
    let bot = Bot::by_name("value").unwrap();
    let mut out = Vec::new();
    while out.len() < n {
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let stop = rng.gen_range(0..60);
        for _ in 0..stop {
            if s.is_terminal() {
                break;
            }
            let legal = s.legal_actions_vec();
            let a = bot.choose(&s, &legal, &mut rng);
            s.apply(a);
        }
        if !s.is_terminal() {
            let mut f = vec![0.0; STATE_LEN];
            encode(&s, &mut f);
            out.push(f);
        }
    }
    out
}

#[test]
fn loads_and_keeps_its_invariants() {
    let net = Mlp::from_bytes(&file(false, "suitcnn-1", |_| {})).unwrap();
    assert_eq!(net.version(), 3);
    assert_eq!(net.input_len(), STATE_LEN);
    assert_eq!(net.output_len(), OUTPUT_LEN);
    assert_eq!(net.output("policy"), Some(0..POLICY_LEN));
    assert_eq!(
        net.output("value"),
        Some(POLICY_LEN + TARGET_LEN..OUTPUT_LEN)
    );
    assert!(net.parameters() > 1000);
    for f in positions(20) {
        let y = net.forward(&f);
        assert_eq!(y.len(), OUTPUT_LEN);
        assert!(y.iter().all(|v| v.is_finite()));
        let v: f32 = y[POLICY_LEN + TARGET_LEN..].iter().sum();
        assert!(v.abs() < 1e-4, "values sum to {v}");
        // Suit-less plans (mixed, honours, orphans) have only suit digit 0.
        for kind in [0, 3, 4] {
            for s in 1..3 {
                for st in 0..3 {
                    assert_eq!(y[POLICY_LEN + kind * 9 + s * 3 + st], UNUSED_TARGET);
                }
            }
        }
    }
}

/// New index of an old tile kind when old suit `s` becomes `perm[s]`.
fn tile_map(t: usize, perm: [usize; 3]) -> usize {
    if t < 27 {
        perm[t / 9] * 9 + t % 9
    } else {
        t
    }
}

#[test]
fn swapping_suits_swaps_the_outputs() {
    let net = Mlp::from_bytes(&file(false, "suitcnn-1", |_| {})).unwrap();
    let perm = [2, 0, 1];
    for f in positions(10) {
        let mut g = f.clone();
        for p in 0..PLANES {
            for t in 0..34 {
                g[p * 34 + tile_map(t, perm)] = f[p * 34 + t];
            }
        }
        let (y, z) = (net.forward(&f), net.forward(&g));
        let close = |a: f32, b: f32| (a - b).abs() < 1e-4 * (1.0 + a.abs());
        for t in 0..34 {
            let u = tile_map(t, perm);
            for base in [0, 35, 69] {
                assert!(close(y[base + t], z[base + u]), "code {}", base + t);
            }
            if t < 27 {
                assert!(close(y[107 + t], z[107 + u]));
            }
        }
        for code in [34, 103, 104, 105, 106] {
            assert!(close(y[code], z[code]));
        }
        for kind in [1, 2] {
            for (s, &ps) in perm.iter().enumerate() {
                for st in 0..3 {
                    let old = POLICY_LEN + kind * 9 + s * 3 + st;
                    let new = POLICY_LEN + kind * 9 + ps * 3 + st;
                    assert!(close(y[old], z[new]));
                }
            }
        }
        for i in POLICY_LEN + TARGET_LEN..OUTPUT_LEN {
            assert!(close(y[i], z[i]));
        }
    }
}

#[test]
fn int8_files_load_and_play() {
    let net = Arc::new(Mlp::from_bytes(&file(true, "suitcnn-1", |_| {})).unwrap());
    assert_eq!(net.version(), 3);
    let fp32 = file(false, "suitcnn-1", |_| {});
    let int8 = file(true, "suitcnn-1", |_| {});
    // Names and scales weigh more in a tiny network; a real one shrinks ~4×.
    assert!(int8.len() * 2 < fp32.len());
    // A network agent plays whole hands with a v3 file.
    let p = NetPolicy(net);
    let mut rng = SmallRng::seed_from_u64(2);
    for _ in 0..3 {
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        play_out(&mut s, &p, &mut rng);
        assert!(s.is_terminal());
    }
}

#[test]
fn malformed_files_are_errors() {
    let bad = [
        file(false, "suitcnn-9", |_| {}),
        file(false, "suitcnn-1", |t| {
            t.retain(|(n, _)| n != "merge.weight");
        }),
        file(false, "suitcnn-1", |t| {
            t[0].1 = vec![HH, REST + 1];
        }),
        file(false, "suitcnn-1", |t| {
            t.push(("mystery.weight".into(), vec![2, 2]));
        }),
        {
            let mut b = file(false, "suitcnn-1", |_| {});
            b.push(0);
            b
        },
        {
            let mut b = file(false, "suitcnn-1", |_| {});
            b.truncate(b.len() - 3);
            b
        },
    ];
    for (i, b) in bad.iter().enumerate() {
        assert!(Mlp::from_bytes(b).is_err(), "case {i} loaded");
    }
    // The oracle critic's tensors are allowed (training only, ignored).
    let ok = file(false, "suitcnn-1", |t| {
        t.push(("oracle_value.weight".into(), vec![VH, 136]));
    });
    assert!(Mlp::from_bytes(&ok).is_ok());
}

// --- Plan 2026-11-09 Task 18: the passed block as more input planes -----------

#[test]
fn a_passed_network_reads_the_passed_block() {
    let net = Mlp::from_bytes(&file_with(false, "suitcnn-1", Passed::Yes, |_| {})).unwrap();
    assert_eq!(net.input_len(), STATE_LEN + PASSED_LEN);
    let names: Vec<&str> = net.inputs().iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["features", "passed"]);
    let mut changed = 0;
    for s in live_states(30, 8) {
        let x = net.encode_input(&s);
        let mut want = vec![0.0; PASSED_LEN];
        encode_passed(&s, &mut want);
        assert_eq!(&x[STATE_LEN..], &want[..]);
        let y = net.forward(&x);
        assert_eq!(y, net.forward_state(&s));
        let v: f32 = y[POLICY_LEN + TARGET_LEN..].iter().sum();
        assert!(v.abs() < 1e-4, "values sum to {v}");
        // Zeroing the block changes the outputs when the block is not empty.
        if want.iter().any(|&v| v != 0.0) && net.forward(&x[..STATE_LEN]) != y {
            changed += 1;
        }
    }
    assert!(changed > 0, "the passed block never changed an output");

    // Swapping suits in the features and the passed planes swaps the outputs.
    let perm = [1, 2, 0];
    for s in live_states(5, 9) {
        let x = net.encode_input(&s);
        let mut g = x.clone();
        for (base, planes) in [(0, PLANES), (STATE_LEN, PASSED_PLANES)] {
            for p in 0..planes {
                for t in 0..34 {
                    g[base + p * 34 + tile_map(t, perm)] = x[base + p * 34 + t];
                }
            }
        }
        let (y, z) = (net.forward(&x), net.forward(&g));
        let close = |a: f32, b: f32| (a - b).abs() < 1e-4 * (1.0 + a.abs());
        for t in 0..34 {
            assert!(close(y[t], z[tile_map(t, perm)]), "discard {t}");
        }
        for i in POLICY_LEN + TARGET_LEN..OUTPUT_LEN {
            assert!(close(y[i], z[i]));
        }
    }

    // A passed network without its `passed` slice, or with a 26-plane stem, is refused.
    assert!(Mlp::from_bytes(&file_with(false, "suitcnn-1", Passed::NoSlice, |_| {})).is_err());
    let narrow = file_with(false, "suitcnn-1", Passed::Yes, |t| {
        t[4].1 = vec![C, PLANES, K];
    });
    assert!(Mlp::from_bytes(&narrow).is_err());
    // int8 passed files load too.
    assert!(Mlp::from_bytes(&file_with(true, "suitcnn-1", Passed::Yes, |_| {})).is_ok());
}

/// Plan 2026-11-16 Task 3: a network with the history block (alone, or after the
/// passed block) names it, fills it from the state, and reads it; a file whose
/// slices or stem do not match is refused.
#[test]
fn a_history_network_reads_the_history_block() {
    for passed in [Passed::No, Passed::Yes] {
        let net = Mlp::from_bytes(&file_blocks(false, "suitcnn-1", passed, true, |_| {})).unwrap();
        let at = STATE_LEN + if passed == Passed::Yes { PASSED_LEN } else { 0 };
        assert_eq!(net.input_len(), at + HISTORY_LEN);
        assert_eq!(net.inputs().last().unwrap().name, "history");
        assert_eq!(net.inputs().last().unwrap().range, at..at + HISTORY_LEN);
        let mut changed = 0;
        for s in live_states(30, 10) {
            let x = net.encode_input(&s);
            let mut want = vec![0.0; HISTORY_LEN];
            encode_history(&s, &mut want);
            assert_eq!(&x[at..], &want[..]);
            let y = net.forward(&x);
            assert!(y.iter().all(|v| v.is_finite()));
            assert_eq!(y, net.forward_state(&s));
            if want.iter().any(|&v| v != 0.0) && net.forward(&x[..at]) != y {
                changed += 1;
            }
        }
        assert!(changed > 0, "the history block never changed an output");
        assert!(Mlp::from_bytes(&file_blocks(true, "suitcnn-1", passed, true, |_| {})).is_ok());
    }
    // Stem narrower than the history planes: refused.
    let narrow = file_blocks(false, "suitcnn-1", Passed::No, true, |t| {
        t[4].1 = vec![C, PLANES, K];
    });
    assert!(Mlp::from_bytes(&narrow).is_err());
    // History tensors and hyper-parameter, but no `history` slice: refused.
    let mut no_slice = file_blocks(false, "suitcnn-1", Passed::No, true, |_| {});
    let plain = file(false, "suitcnn-1", |_| {});
    // Splice: the slice table of a plain file, the rest of the history file.
    // Magic, version, count, then `features` (len, name, offset, length).
    let plain_slices = 4 + 4 + 4 + (4 + 8 + 8);
    let history_slices = plain_slices + (4 + 7 + 8);
    no_slice.splice(..history_slices, plain[..plain_slices].iter().copied());
    assert!(Mlp::from_bytes(&no_slice).is_err());
}

/// The distilled network trained before Task 18 still loads and reads features only.
#[test]
fn the_old_distilled_network_still_loads() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/cnn-distill.mjnn");
    if !std::path::Path::new(path).exists() {
        return;
    }
    let net = Mlp::load(path).unwrap();
    assert_eq!(net.input_len(), STATE_LEN);
    let f = &positions(1)[0];
    assert!(net.forward(f).iter().all(|v| v.is_finite()));
}

// --- Plan Task 16: the network's value head at the leaves of PIMC -------------

/// Live mid-hand states: `value` plays a seeded deal for a random number of steps.
fn live_states(n: usize, seed: u64) -> Vec<State> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let bot = Bot::by_name("value").unwrap();
    let mut out = Vec::new();
    while out.len() < n {
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let stop = rng.gen_range(5..40);
        for _ in 0..stop {
            if s.is_terminal() {
                break;
            }
            let legal = s.legal_actions_vec();
            let a = bot.choose(&s, &legal, &mut rng);
            s.apply(a);
        }
        if !s.is_terminal() && s.legal_actions_vec().len() > 1 {
            out.push(s);
        }
    }
    out
}

/// What must match between two searches: candidates, sample counts, means and
/// paired differences, as bits.
fn search_key(a: &Analysis) -> Vec<(String, u32, u64, u64)> {
    a.moves
        .iter()
        .map(|m| {
            (
                m.action.to_string(),
                m.n,
                m.mean.to_bits(),
                m.diff.to_bits(),
            )
        })
        .collect()
}

fn leaf_search(s: &State, net: &Arc<Mlp>, leaf: Option<&LeafValue>) -> Analysis {
    let config = PimcConfig {
        samples: 24,
        candidates: 3,
        seed: 11,
        ..PimcConfig::default()
    };
    let candidates = top_actions(net, s, 3);
    let baseline = candidates[0];
    let rollout = Rollout::for_seat(s.current_player().unwrap());
    pimc_with_leaf(
        s,
        &config,
        &WorldSampler::BestOfK,
        candidates,
        baseline,
        &rollout,
        leaf,
    )
}

#[test]
fn leaf_value_undoes_the_log_scale_for_the_searching_seat() {
    let net = Arc::new(Mlp::from_bytes(&file(false, "suitcnn-1", |_| {})).unwrap());
    let leaf = LeafValue::new(Arc::clone(&net), 6).unwrap();
    for s in live_states(10, 4) {
        let me = s.current_player().unwrap();
        let y = net.forward_state(&s);
        let v = &y[POLICY_LEN + TARGET_LEN..OUTPUT_LEN];
        for seat in 0..4 {
            let x = v[(seat + 4 - me) % 4] as f64;
            let want = x.signum() * VALUE_LOG_SCALE * x.abs().exp_m1();
            assert!((leaf.points(&s, seat) - want).abs() < 1e-9);
        }
    }
    // A network without a 4-wide value output cannot be a leaf evaluator: a
    // v1 policy network (one 134-wide output) is refused.
    let mut v1 = b"MJNN".to_vec();
    v1.extend(1u32.to_le_bytes());
    v1.extend(1u32.to_le_bytes());
    v1.extend((POLICY_LEN as u32).to_le_bytes());
    v1.extend((STATE_LEN as u32).to_le_bytes());
    v1.extend(vec![0u8; 4 * POLICY_LEN * STATE_LEN + 4 * POLICY_LEN]);
    let policy_only = Arc::new(Mlp::from_bytes(&v1).unwrap());
    assert!(LeafValue::new(policy_only, 6).is_err());
}

/// The network sees only the hand of the player to act, so a leaf must be the
/// searching seat's own turn: from any other seat's view the value is blind to
/// the searching seat's hand.
#[test]
fn every_leaf_is_the_searching_seats_own_turn() {
    let net = Arc::new(Mlp::from_bytes(&file(false, "suitcnn-1", |_| {})).unwrap());
    let leaf = LeafValue::new(Arc::clone(&net), 6).unwrap();
    let mut rng = SmallRng::seed_from_u64(21);
    let mut reached = 0;
    for s in live_states(40, 7) {
        let seat = s.current_player().unwrap();
        let rollout = Rollout::for_seat(seat);
        let mut w = s.clone();
        if leaf.run_to_leaf(&mut w, &rollout, &mut rng, seat) {
            assert_eq!(w.current_player(), Some(seat));
            reached += 1;
        } else {
            assert!(w.is_terminal());
        }
    }
    assert!(reached > 0, "no rollout reached a leaf");
}

#[test]
fn a_leaf_deeper_than_the_hand_is_a_full_rollout() {
    let net = Arc::new(Mlp::from_bytes(&file(false, "suitcnn-1", |_| {})).unwrap());
    let deep = LeafValue::new(Arc::clone(&net), 10_000).unwrap();
    let shallow = LeafValue::new(Arc::clone(&net), 2).unwrap();
    let mut differ = 0;
    for s in live_states(3, 5) {
        let full = leaf_search(&s, &net, None);
        assert_eq!(
            search_key(&leaf_search(&s, &net, Some(&deep))),
            search_key(&full)
        );
        if search_key(&leaf_search(&s, &net, Some(&shallow))) != search_key(&full) {
            differ += 1;
        }
    }
    assert!(differ > 0, "a 2-discard leaf never changed a number");
}

#[test]
fn leaf_search_on_one_thread_matches_the_default_pool() {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let net = Arc::new(Mlp::from_bytes(&file(true, "suitcnn-1", |_| {})).unwrap());
    let leaf = LeafValue::new(Arc::clone(&net), 6).unwrap();
    for s in live_states(3, 6) {
        let pool = leaf_search(&s, &net, Some(&leaf));
        let single = one.install(|| leaf_search(&s, &net, Some(&leaf)));
        assert_eq!(search_key(&single), search_key(&pool));
        assert_eq!(single.choose(2.0), pool.choose(2.0));
    }
}

#[test]
fn netpimc_takes_leaf_and_depth_and_plays() {
    let path = std::env::temp_dir().join(format!("cnn-io-leaf-{}.mjnn", std::process::id()));
    std::fs::write(&path, file(true, "suitcnn-1", |_| {})).unwrap();
    let p = path.display();
    match Agent::parse(&format!("netpimc:path={p},samples=4,leaf=value,depth=4")) {
        Ok(Agent::NetPimc { leaf: Some(l), .. }) => assert_eq!(l.depth, 4),
        other => panic!("{other:?}"),
    }
    match Agent::parse(&format!("netpimc:path={p},leaf=value")) {
        Ok(Agent::NetPimc { leaf: Some(l), .. }) => assert_eq!(l.depth, DEFAULT_LEAF_DEPTH),
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        Agent::parse(&format!("netpimc:path={p}")),
        Ok(Agent::NetPimc { leaf: None, .. })
    ));
    assert!(Agent::parse(&format!("netpimc:path={p},depth=3")).is_err());
    assert!(Agent::parse(&format!("netpimc:path={p},leaf=maybe")).is_err());
    assert!(Agent::parse(&format!("netpimc:path={p},leaf=value,depth=x")).is_err());
    // The agent plays a whole hand in every seat.
    let agent = Agent::parse(&format!("netpimc:path={p},samples=4,leaf=value,depth=2")).unwrap();
    let mut rng = SmallRng::seed_from_u64(3);
    let mut s = State::new_deal(RuleSet::default(), &mut rng);
    play_out(&mut s, &agent, &mut rng);
    assert!(s.is_terminal());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn the_exported_test_network_loads_when_present() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/cnn-test.mjnn");
    if !std::path::Path::new(path).exists() {
        return;
    }
    let net = Mlp::load(path).unwrap();
    assert_eq!(net.version(), 3);
    let f = &positions(1)[0];
    assert!(net.forward(f).iter().all(|v| v.is_finite()));
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_pass_without_the_zeros_gives_the_same_outputs() {
    // The batched pass may leave out every product by a zero
    // (`cnn::skip_zeros`). Every output must stay the single dense pass's, bit
    // for bit: on real positions and on made-up inputs (all zeros, signed zeros,
    // dense noise, tiny and large values), for any batch size, between calls to
    // networks of other sizes (a thread keeps its working memory), and for a
    // caller that asks for some of the outputs only. The layers have 4 to 32
    // outputs, so blocks of every width are used, and the honour branch reads
    // 341 and 1,209 inputs, so the sums' tails are covered too. A kernel of 5
    // looks two cells past a suit's ends, one of 1 at none.
    skip_zeros(true);
    let states = live_states(23, 4);
    let mut rng = SmallRng::seed_from_u64(77);
    let mut nets = Vec::new();
    // The last two cannot leave the zeros out: a cell's channels or its planes
    // are not whole chunks of eight. They run densely.
    for (size, int8, passed, history, ready) in [
        ((8, 3), false, Passed::Yes, false, true),
        ((32, 3), true, Passed::Yes, true, true),
        ((16, 5), false, Passed::Yes, true, true),
        ((24, 3), true, Passed::Yes, false, true),
        ((8, 1), false, Passed::Yes, false, true),
        ((6, 3), false, Passed::Yes, true, false),
        ((8, 3), false, Passed::No, false, false),
    ] {
        let bytes = file_of(size, int8, "suitcnn-1", passed, history, |_| {});
        let net = Mlp::from_bytes(&bytes).unwrap();
        assert_eq!(net.cnn().expect("a suit-shared CNN").sparse_ready(), ready);
        let mut xs: Vec<Vec<f32>> = states.iter().map(|s| net.encode_input(s)).collect();
        let n = xs[0].len();
        for kind in 0..7 {
            let x: Vec<f32> = (0..n)
                .map(|_| match (kind, rng.gen_range(0..10)) {
                    (0, _) => 0.0,
                    (1, _) => rng.gen_range(-1.0f32..1.0),
                    (2, 0) => rng.gen_range(-1.0f32..1.0),
                    (3, 0..=4) => -0.0,
                    (3, 5) => 1.0,
                    (4, 0) => f32::MIN_POSITIVE / 8.0,
                    (4, 1) => -f32::MIN_POSITIVE / 8.0,
                    (5, 0) => rng.gen_range(-1.0e3f32..1.0e3),
                    (6, 0) => 0.25,
                    (6, 1) => -0.0,
                    _ => 0.0,
                })
                .collect();
            xs.push(x);
        }
        let alone: Vec<Vec<u32>> = xs.iter().map(|x| bits(&net.forward(x))).collect();
        nets.push((net, xs, alone));
    }
    for size in [1, 2, 5, 8, 30] {
        for (at, (net, xs, alone)) in nets.iter().enumerate() {
            let cnn = net.cnn().expect("a suit-shared CNN");
            assert!(cnn.forward_batch(&[]).is_empty());
            let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            for (k, chunk) in refs.chunks(size).enumerate() {
                let whole = 0..OUTPUT_LEN;
                for (name, ys, part) in [
                    ("asked for all", cnn.forward_batch(chunk), whole.clone()),
                    ("dense", cnn.forward_tiled::<2, 4>(chunk), whole),
                    (
                        "policy",
                        cnn.forward_asked(chunk, Asked::Policy),
                        0..POLICY_LEN,
                    ),
                    (
                        "value",
                        cnn.forward_asked(chunk, Asked::Value),
                        POLICY_LEN + TARGET_LEN..OUTPUT_LEN,
                    ),
                ] {
                    assert_eq!(ys.len(), chunk.len());
                    for (j, y) in ys.iter().enumerate() {
                        let i = k * size + j;
                        assert_eq!(
                            bits(&y[part.clone()]),
                            alone[i][part.clone()],
                            "{name}, network {at}, batch of {size}, input {i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_batch_with_a_short_row_panics_and_spoils_nothing() {
    // A thread keeps its working memory between batches.
    skip_zeros(true);
    let bytes = file_of((8, K), false, "suitcnn-1", Passed::Yes, false, |_| {});
    let net = Mlp::from_bytes(&bytes).unwrap();
    let cnn = net.cnn().expect("a suit-shared CNN");
    assert!(cnn.sparse_ready());
    let xs: Vec<Vec<f32>> = live_states(3, 4)
        .iter()
        .map(|s| net.encode_input(s))
        .collect();
    let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    let cut = [refs[0], &refs[1][1..]];
    let batch = std::panic::AssertUnwindSafe(|| cnn.forward_batch(&cut));
    let why = std::panic::catch_unwind(batch).unwrap_err();
    let why = why.downcast_ref::<&str>();
    assert_eq!(why, Some(&"an input row is too short"));
    for (y, x) in cnn.forward_batch(&refs).iter().zip(&refs) {
        assert_eq!(bits(y), bits(&net.forward(x)));
    }
}

#[test]
fn a_batch_gives_each_input_the_outputs_it_gets_alone() {
    // `Mlp::forward_batch` runs several inputs through the suit-shared CNN at
    // once, its matrix products tiled so that each weight is loaded once for a
    // few inputs. Every output must be the single pass's, bit for bit, for any
    // batch size, any tile and every kind of file (int8, passed and history
    // blocks); and so must the scores of the legal moves.
    let files = [
        file(false, "suitcnn-1", |_| {}),
        file(true, "suitcnn-1", |_| {}),
        file_with(false, "suitcnn-1", Passed::Yes, |_| {}),
        file_blocks(true, "suitcnn-1", Passed::Yes, true, |_| {}),
    ];
    let states = live_states(23, 4);
    for bytes in &files {
        let net = Mlp::from_bytes(bytes).unwrap();
        let xs: Vec<Vec<f32>> = states.iter().map(|s| net.encode_input(s)).collect();
        let alone: Vec<Vec<u32>> = xs.iter().map(|x| bits(&net.forward(x))).collect();
        for size in [1, 2, 3, 5, 8, 23] {
            for (k, chunk) in xs.chunks(size).enumerate() {
                let refs: Vec<&[f32]> = chunk.iter().map(Vec::as_slice).collect();
                let together = net.forward_batch(&refs);
                assert_eq!(together.len(), chunk.len());
                for (j, y) in together.iter().enumerate() {
                    let i = k * size + j;
                    assert_eq!(bits(y), alone[i], "batch of {size}, input {i}");
                }
            }
        }
        // Other tiles than the build's own, edges included (6 channels, 23 inputs).
        let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let cnn = net.cnn().expect("a suit-shared CNN");
        for (name, ys) in [
            ("1x1", cnn.forward_tiled::<1, 1>(&refs)),
            ("1x4", cnn.forward_tiled::<1, 4>(&refs)),
            ("3x2", cnn.forward_tiled::<3, 2>(&refs)),
            ("4x4", cnn.forward_tiled::<4, 4>(&refs)),
        ] {
            for (i, y) in ys.iter().enumerate() {
                assert_eq!(bits(y), alone[i], "tile {name}, input {i}");
            }
        }
        let legal: Vec<Vec<Action>> = states.iter().map(|s| s.legal_actions_vec()).collect();
        let items: Vec<(&State, &[Action])> = states
            .iter()
            .zip(&legal)
            .map(|(s, l)| (s, l.as_slice()))
            .collect();
        for (got, (s, l)) in net.scores_batch(&items).iter().zip(&items) {
            assert_eq!(bits(got), bits(&net.scores(s, l)));
        }
    }
}

#[test]
fn a_batch_reads_short_and_long_rows_as_the_single_pass_does() {
    // `Mlp::forward_batch` reads a row of the right length as it lies, fills a
    // shorter one with zeros and stops a longer one at the input's length, as
    // the single pass does. A batch that mixes the three must give each row
    // the single pass's outputs, bit for bit.
    let net = Mlp::from_bytes(&file_with(false, "suitcnn-1", Passed::Yes, |_| {})).unwrap();
    let full: Vec<Vec<f32>> = live_states(9, 6)
        .iter()
        .map(|s| net.encode_input(s))
        .collect();
    let rows: Vec<Vec<f32>> = full
        .iter()
        .enumerate()
        .map(|(i, x)| match i % 3 {
            0 => x.clone(),
            1 => x[..x.len() - 1 - 37 * i].to_vec(),
            _ => x.iter().copied().chain([0.5, -2.0, 1.0]).collect(),
        })
        .collect();
    assert!(rows.iter().any(|x| x.len() < net.input_len()));
    assert!(rows.iter().any(|x| x.len() > net.input_len()));
    let refs: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
    let together = net.forward_batch(&refs);
    assert_eq!(together.len(), rows.len());
    for (i, (y, x)) in together.iter().zip(&rows).enumerate() {
        assert_eq!(bits(y), bits(&net.forward(x)), "row {i}");
    }
}
