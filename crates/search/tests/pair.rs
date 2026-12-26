//! The two-part weighing network's reader against PyTorch (plan 2026-11-16
//! Task 83).
//!
//! The data comes from `experiments/two_tower.py --fixture`: three small pairs
//! with random weights and made-up input rows with the scores PyTorch gives
//! them (`pair-tiny.json`). `pair-tiny-all.mjnn` reads every hand input and has
//! two hand blocks; `pair-tiny-raw.mjnn` reads the fewest and has one;
//! `pair-tiny-suit.mjnn` reads the fewest too and is split by suit, with two
//! blocks (plan Task 84). The data also lists the other seats' drawn-tile
//! marks, which no part may read, and the widest set of hand inputs, which the
//! public part may not read.

use mahjong_games::{Game, Policy};
use mahjong_hk::{RuleSet, State};
use mahjong_search::{Bot, Mlp, PairNet};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use serde_json::Value;
use std::path::PathBuf;

const KINDS: [&str; 3] = ["all", "raw", "suit"];

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn fixture() -> Value {
    let text = std::fs::read_to_string(data("pair-tiny.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn places(v: &Value) -> Vec<usize> {
    nums(v).iter().map(|&i| i as usize).collect()
}

fn load(d: &Value, kind: &str) -> PairNet {
    PairNet::load(data(d["pairs"][kind]["file"].as_str().unwrap())).unwrap()
}

/// A pair's input rows in the fixture, each with PyTorch's scores.
fn rows(d: &Value, kind: &str, len: usize) -> Vec<(Vec<f32>, Vec<f64>)> {
    d["pairs"][kind]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let mut row = vec![0.0f32; len];
            for (i, v) in places(&r["idx"]).iter().zip(nums(&r["val"])) {
                row[*i] = v as f32;
            }
            (row, nums(&r["scores"]))
        })
        .collect()
}

#[test]
fn scores_match_pytorch() {
    let d = fixture();
    for kind in KINDS {
        let net = load(&d, kind);
        assert_eq!(net.input_len(), 4881);
        let rows = rows(&d, kind, net.input_len());
        assert_eq!(rows.len(), 4);
        let (mut worst, mut spread) = (0.0f64, 0.0f64);
        for (row, want) in &rows {
            let got = net.forward(row);
            assert_eq!(got.len(), 134);
            assert_eq!(want.len(), 134);
            for (g, w) in got.iter().zip(want) {
                worst = worst.max((f64::from(*g) - w).abs());
            }
            let (lo, hi) = want
                .iter()
                .fold((f64::MAX, f64::MIN), |(lo, hi), &w| (lo.min(w), hi.max(w)));
            spread = spread.max(hi - lo);
        }
        assert!(spread > 1.0, "{kind}: the fixture's scores span {spread}");
        assert!(worst < 1e-4, "{kind}: largest gap to PyTorch {worst}");
    }
}

#[test]
fn each_part_reads_only_its_own_inputs() {
    let d = fixture();
    let marks = places(&d["marks"]);
    let hidden = places(&d["hidden"]);
    assert_eq!(marks.len(), 489);
    for kind in KINDS {
        let net = load(&d, kind);
        let own = places(&d["pairs"][kind]["hand"]);
        assert_eq!(net.hand_inputs(), own, "{kind}");
        assert!(own.iter().all(|i| hidden.contains(i)), "{kind}");
        let mut shut = vec![false; net.input_len()];
        for &i in hidden.iter().chain(&marks) {
            shut[i] = true;
        }
        let open: Vec<usize> = (0..net.input_len()).filter(|&i| !shut[i]).collect();
        assert_eq!(net.public_inputs(), open, "{kind}");
        let work = d["pairs"][kind]["work"].as_u64().unwrap() as usize;
        assert_eq!(net.hand_work(), work, "{kind}");
        assert_eq!(net.is_split(), kind == "suit", "{kind}");

        let mut rows = rows(&d, kind, net.input_len());
        let (y, _) = rows.remove(1);
        let (x, _) = rows.remove(0);
        let base = net.forward(&x);

        // How another seat threw a tile changes nothing.
        assert!(marks.iter().any(|&i| x[i] != 0.0), "the row sets marks");
        let mut blind = x.clone();
        for &i in &marks {
            blind[i] = 0.0;
        }
        assert_eq!(net.forward(&blind), base, "{kind}: a mark is read");

        // The public part reads no hand input: what it hands over for one row
        // prices another hand at the same seen choice, bit for bit.
        let handed = net.handed(&x);
        let mut hand = x.clone();
        for &i in hidden.iter().chain(&marks) {
            hand[i] = y[i];
        }
        let other = net.forward(&hand);
        assert_eq!(net.price(&hand, &handed), other, "{kind}");
        assert_ne!(other, base, "{kind}: the hand changes nothing");

        // The hand part reads nothing but its own inputs.
        let mut rest = y.clone();
        for &i in &own {
            rest[i] = x[i];
        }
        assert_eq!(net.price(&rest, &handed), base, "{kind}");

        // The public part matters too.
        assert_ne!(net.forward(&rest), base, "{kind}: the public part");
    }
}

/// The inputs of suit `s` among the places `own`: the hand part's planes are
/// whole 34-tile planes of the features block, suits first.
fn of_suit(own: &[usize], s: usize) -> Vec<usize> {
    own.iter()
        .copied()
        .filter(|&i| i % 34 >= 9 * s && i % 34 < 9 * (s + 1))
        .collect()
}

#[test]
fn a_split_pairs_work_on_a_suit_reads_that_suit_only() {
    let d = fixture();
    let net = load(&d, "suit");
    let own = places(&d["pairs"]["suit"]["hand"]);
    let sizes = &d["pairs"]["suit"];
    let suit = sizes["suit"].as_u64().unwrap() as usize;
    let join = sizes["join"].as_u64().unwrap() as usize;
    assert_eq!(net.suit_size(), Some(suit));
    assert_eq!(net.join_size(), join);
    assert_eq!(net.hand_work(), 3 * suit + join);
    // The six raw planes are whole planes of the features block.
    assert_eq!(own.len(), 6 * 34);
    assert!(own.iter().all(|&i| i < 26 * 34));

    let mut rows = rows(&d, "suit", net.input_len());
    let (y, _) = rows.remove(1);
    let (x, _) = rows.remove(0);
    let handed = net.handed(&x);
    let whole = net.price(&x, &handed);

    // The suits' work joined gives the scores, bit for bit.
    let work: [Vec<f32>; 3] = std::array::from_fn(|s| net.suit_work(&x, &handed, s));
    assert_eq!(net.join(&x, &handed, [&work[0], &work[1], &work[2]]), whole);

    for s in 0..3 {
        let mine = of_suit(&own, s);
        assert_eq!(mine.len(), 6 * 9, "suit {s}");
        let key: Vec<u32> = net.suit_key(&x, s);
        // The key holds that suit's inputs, plane by plane.
        let mut want: Vec<(usize, u32)> = mine.iter().map(|&i| (i, x[i].to_bits())).collect();
        want.sort_unstable();
        assert_eq!(
            key,
            want.iter().map(|w| w.1).collect::<Vec<_>>(),
            "suit {s}"
        );

        // Every other input changed: the same key, the same work, bit for bit.
        let mut other = y.clone();
        for &i in &mine {
            other[i] = x[i];
        }
        assert_ne!(other, x);
        assert_eq!(net.suit_key(&other, s), key, "suit {s}");
        assert_eq!(net.suit_work(&other, &handed, s), work[s], "suit {s}");
        // The other suits' work changed, and so did the scores.
        let t = (s + 1) % 3;
        assert_ne!(net.suit_work(&other, &handed, t), work[t], "suit {s}");
        assert_ne!(net.price(&other, &handed), whole, "suit {s}");

        // One input of the suit changed: another key and other work.
        let mut one = x.clone();
        one[mine[4]] = if x[mine[4]] == 0.0 { 1.0 } else { 0.0 };
        assert_ne!(net.suit_key(&one, s), key, "suit {s}");
        assert_ne!(net.suit_work(&one, &handed, s), work[s], "suit {s}");
        // A hand that differs in one suit pays for that suit and the join.
        let mut kept: [Vec<f32>; 3] = work.clone();
        kept[s] = net.suit_work(&one, &handed, s);
        assert_eq!(
            net.join(&one, &handed, [&kept[0], &kept[1], &kept[2]]),
            net.price(&one, &handed),
            "suit {s}"
        );
    }

    // Another seen choice hands over other scales: the same key, other work.
    let handed2 = net.handed(&y);
    assert_ne!(net.suit_work(&x, &handed2, 0), work[0]);
}

#[test]
#[should_panic(expected = "an unsplit pair's suits work together")]
fn an_unsplit_pair_has_no_work_on_one_suit() {
    let d = fixture();
    let net = load(&d, "raw");
    assert_eq!(net.suit_size(), None);
    let x = rows(&d, "raw", net.input_len()).remove(0).0;
    let handed = net.handed(&x);
    net.suit_work(&x, &handed, 0);
}

#[test]
fn other_files_are_refused() {
    let pair = std::fs::read(data("pair-tiny-all.mjnn")).unwrap();
    let net = std::fs::read(data("ev-tiny-net.mjnn")).unwrap();
    assert!(PairNet::from_bytes(&pair).is_ok());
    let e = Mlp::from_bytes(&pair).unwrap_err();
    assert!(e.contains("unknown MJNN v3 architecture"), "{e}");
    let e = PairNet::from_bytes(&net).unwrap_err();
    assert!(e.contains("unknown MJNN v3 architecture"), "{e}");

    let mut v2 = pair.clone();
    v2[4] = 2;
    let e = PairNet::from_bytes(&v2).unwrap_err();
    assert!(e.contains("not an MJNN version 3 file"), "{e}");

    // A file cut anywhere is an error, never a panic.
    for len in (0..pair.len()).step_by(997).chain([pair.len() - 1]) {
        assert!(PairNet::from_bytes(&pair[..len]).is_err(), "cut at {len}");
    }
    let mut long = pair.clone();
    long.push(0);
    let e = PairNet::from_bytes(&long).unwrap_err();
    assert!(e.contains("after the last tensor"), "{e}");
}

/// Where a tensor's numbers start: after its name, the number type, the count
/// of dimensions and its one dimension (4 bytes each).
fn numbers(file: &[u8], name: &[u8]) -> usize {
    let at = file
        .windows(name.len())
        .position(|w| w == name)
        .expect("the tensor");
    at + name.len() + 12
}

#[test]
fn a_wrong_mask_is_refused() {
    let pair = std::fs::read(data("pair-tiny-raw.mjnn")).unwrap();

    // The masks hold 0 and 1 only.
    let keep = numbers(&pair, b"pair.keep");
    assert_eq!(pair[keep..keep + 4], 0.0f32.to_le_bytes());
    let mut half = pair.clone();
    half[keep..keep + 4].copy_from_slice(&0.5f32.to_le_bytes());
    let e = PairNet::from_bytes(&half).unwrap_err();
    assert!(e.contains("other than 0 and 1"), "{e}");

    // Input 0 is the hand part's (the own hand's first plane): the public part
    // may not read it as well.
    let mut both = pair.clone();
    both[keep..keep + 4].copy_from_slice(&1.0f32.to_le_bytes());
    let e = PairNet::from_bytes(&both).unwrap_err();
    assert!(e.contains("input 0 is read by both parts"), "{e}");

    // A hand part that reads one more plane needs other layers.
    let reads = numbers(&pair, b"pair.reads");
    let plane = reads + 4 * 20;
    assert_eq!(pair[plane..plane + 4], 0.0f32.to_le_bytes());
    let mut more = pair.clone();
    more[plane..plane + 4].copy_from_slice(&1.0f32.to_le_bytes());
    assert!(PairNet::from_bytes(&more).is_err());
}

#[test]
fn a_state_is_scored_through_its_own_input_row() {
    let d = fixture();
    let net = load(&d, "all");
    let bot = Bot::by_name("value").unwrap();
    let mut rng = SmallRng::seed_from_u64(83);
    let mut s = State::new_deal(RuleSet::default(), &mut rng);
    let mut seen = 0;
    while !s.is_terminal() {
        let legal = s.legal_actions_vec();
        if legal.len() > 1 {
            let row = net.encode(&s);
            assert_eq!(row.len(), net.input_len());
            let all = net.forward(&row);
            let want: Vec<f32> = legal.iter().map(|a| all[a.code() as usize]).collect();
            assert_eq!(net.scores(&s, &legal), want);
            assert!(want.iter().all(|v| v.is_finite()));
            seen += 1;
        }
        let a = bot.choose(&s, &legal, &mut rng);
        s.apply(a);
    }
    assert!(seen > 20, "{seen} decisions");
}
