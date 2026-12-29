//! The sampler of the other seats' hidden tiles that the answer key is made
//! with (`mahjong_evcheck::hands`; `docs/study-results/2026-12-15-answer-key.md`).
//!
//! Like `tests/sampler.rs`, the tests run on a small random policy network
//! built in memory. The full-size checks on the real network are in the
//! study note.

use mahjong_evcheck::hands::{
    assemble, coupling, earlier_choices, fitting_pairs, join, ln_fact, resample, reweigh,
    reweigh_by, unseen_now, Base, Factors, Guide, HandDist, Kept, Line, Op, PopCfg, Seat,
};
use mahjong_evcheck::positions::{draw_position, Position};
use mahjong_evcheck::{record_walk, Model, Record};
use mahjong_hk::{RuleSet, NUM_ACTION_CODES};
use mahjong_search::features::{HISTORY_LEN, HISTORY_PLANES, STATE_LEN};
use mahjong_search::{Mlp, PairNet};
use mahjong_tiles::{Tile, TileCounts, NUM_KINDS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::sync::Arc;

thread_local! {
    /// How much [`model`]'s network reads how every discard was thrown (摸打
    /// or 入章), as the network the key is made with does: the weight of
    /// those inputs; 0 for a network that does not read them. A test sets it
    /// first (each test runs on its own thread).
    static READS: std::cell::Cell<f32> = const { std::cell::Cell::new(0.0) };
}

/// A small random policy network that also reads the whole discard history
/// (the input slice `history`), and of it mostly how each discard was thrown:
/// those inputs weigh `mark`, every other one as in [`model`].
fn model_marks(seed: u64, sharp: f32, mark: f32) -> Model {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let hidden = 16usize;
    let inp = STATE_LEN + HISTORY_LEN;
    let mut b = b"MJNN".to_vec();
    b.extend(2u32.to_le_bytes());
    let slice = |b: &mut Vec<u8>, name: &str, at: usize, len: usize| {
        b.extend((name.len() as u32).to_le_bytes());
        b.extend(name.as_bytes());
        b.extend((at as u32).to_le_bytes());
        b.extend((len as u32).to_le_bytes());
    };
    b.extend(2u32.to_le_bytes());
    slice(&mut b, "features", 0, STATE_LEN);
    slice(&mut b, "history", STATE_LEN, HISTORY_LEN);
    b.extend(1u32.to_le_bytes());
    slice(&mut b, "policy", 0, NUM_ACTION_CODES);
    b.extend(2u32.to_le_bytes());
    // The scalar that says how the discard of a slot was thrown
    // (`mahjong_search::features::encode_history`).
    let marks_at = STATE_LEN + HISTORY_PLANES * NUM_KINDS;
    let mut is_mark = vec![false; inp];
    for slot in 0..HISTORY_PLANES {
        is_mark[marks_at + 2 * slot] = true;
    }
    b.extend((hidden as u32).to_le_bytes());
    b.extend((inp as u32).to_le_bytes());
    for _ in 0..hidden {
        for &m in &is_mark {
            let scale = if m { mark } else { 0.15 };
            b.extend((rng.gen_range(-1.0f32..1.0) * scale).to_le_bytes());
        }
    }
    for _ in 0..hidden {
        b.extend(0.0f32.to_le_bytes());
    }
    b.extend((NUM_ACTION_CODES as u32).to_le_bytes());
    b.extend((hidden as u32).to_le_bytes());
    for _ in 0..NUM_ACTION_CODES * hidden {
        b.extend((rng.gen_range(-1.0f32..1.0) * sharp).to_le_bytes());
    }
    for _ in 0..NUM_ACTION_CODES {
        b.extend(0.0f32.to_le_bytes());
    }
    Model::new(Arc::new(Mlp::from_bytes(&b).expect("a v2 network")))
}

/// A small random policy network (copy of `tests/sampler.rs`'s); one that
/// reads the mark too when a test asked for it ([`READS`]).
fn model(seed: u64, sharp: f32) -> Model {
    let mark = READS.with(|r| r.get());
    if mark > 0.0 {
        return model_marks(seed, sharp, mark);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let hidden = 16usize;
    let mut b = b"MJNN".to_vec();
    b.extend(1u32.to_le_bytes());
    b.extend(2u32.to_le_bytes());
    for (out, inp, scale) in [
        (hidden, STATE_LEN, 0.15f32),
        (NUM_ACTION_CODES, hidden, sharp),
    ] {
        b.extend((out as u32).to_le_bytes());
        b.extend((inp as u32).to_le_bytes());
        for _ in 0..out * inp {
            b.extend((rng.gen_range(-1.0f32..1.0) * scale).to_le_bytes());
        }
        for _ in 0..out {
            b.extend(0.0f32.to_le_bytes());
        }
    }
    Model::new(Arc::new(Mlp::from_bytes(&b).expect("a v1 network")))
}

fn positions(m: &Model, seed: u64, n: usize, call_percent: u64) -> Vec<Position> {
    (0u64..)
        .filter_map(|h| draw_position(m, seed, h, call_percent))
        .take(n)
        .collect()
}

thread_local! {
    /// Whether [`record`] makes records that read how a discard was thrown
    /// (摸打 or 入章). A test of the key without the mark sets it to `false`
    /// first (each test runs on its own thread).
    static MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

fn record(p: &Position) -> Record {
    let rec = Record::new(RuleSet::default(), &p.wall, &p.actions).expect("a record");
    if MARKS.with(|m| m.get()) {
        rec
    } else {
        rec.without_marks()
    }
}

/// Small populations: the test build is slow.
const CFG: PopCfg = PopCfg {
    n: 40,
    replace: 6,
    retime: 3,
    ess: 0.5,
    last: 2,
    steps: 60,
    swap: 2,
};

/// Smaller still, for the tests of what a layout is and not of how often it
/// comes: those hold for a population of any size.
const QUICK: PopCfg = PopCfg {
    n: 16,
    replace: 2,
    retime: 1,
    ess: 0.5,
    last: 1,
    steps: 60,
    swap: 1,
};

/// Where each seat's dealt tiles start in the wall (`docs/rules/hk.md` §3.2).
const DEAL_START: [usize; 5] = [0, 14, 27, 40, 53];

/// The other seats, in turn order after the observer.
fn others(rec: &Record) -> [usize; 3] {
    std::array::from_fn(|r| (rec.observer + 1 + r) % 4)
}

/// One run of the whole sampler.
struct Run {
    /// Joined layouts: the wall, the log weight the sampler states for it,
    /// and the three hidden hands.
    joined: Vec<(Vec<Tile>, f64, [TileCounts; 3])>,
    /// The summed log factors of each joined layout's three lines.
    by_lines: Vec<f64>,
    /// How far the replay's weights spread from the lines' ([`reweigh`]; 0
    /// for a record that reads the mark).
    spread: f64,
    /// As many triples of hands taken with no regard to how often they lie
    /// together (any three that fit): what a join without [`coupling`] gives.
    loose: Vec<[TileCounts; 3]>,
}

/// A base layout, the three seats' populations from plain chances, and
/// `count` layouts joined from them; for a record without the mark, four
/// times as many joined and `count` drawn by their whole weight, as
/// `evkey run` does. `None` if a population died out.
fn run(rec: &Record, m: &Model, seed: u64, cfg: &PopCfg, count: usize) -> Option<Run> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let base = Base::new(rec, &mut rng).ok()?;
    let unseen = unseen_now(rec);
    let mut seats = Vec::new();
    let mut pops: Vec<Vec<Line>> = Vec::new();
    for s in others(rec) {
        let guide = Guide::from(HandDist::prior(&unseen, base.size[s])?);
        let mut seat = Seat::new(rec, m, &base, s);
        let (lines, _) = seat.population(&guide, &unseen, cfg, &mut rng)?;
        seats.push(seat);
        pops.push(lines);
    }
    let seats: [Seat; 3] = seats.try_into().ok()?;
    let pops3 = [&pops[0][..], &pops[1][..], &pops[2][..]];
    let over = if rec.marks { 1 } else { 4 };
    let (picks, _) = join(&unseen, pops3, [&[], &[], &[]], over * count, &mut rng)?;
    let (mut joined, mut by_lines, mut spread) = (Vec::new(), Vec::new(), 0.0);
    if rec.marks {
        for ix in picks {
            let lines = [&pops[0][ix[0]], &pops[1][ix[1]], &pops[2][ix[2]]];
            let wall = assemble(rec, &base, &seats, lines, &mut rng)?;
            let like = lines.iter().map(|l| l.log_like).sum();
            joined.push((wall, like, [lines[0].hand, lines[1].hand, lines[2].hand]));
            by_lines.push(like);
        }
    } else {
        let r = reweigh(&seats, pops3, &picks, count, &mut rng).ok()?;
        assert_eq!((r.candidates, r.replayed), (over * count, over * count));
        spread = r.spread;
        for ((ix, wall), w) in r.picks.iter().zip(r.walls).zip(r.logw) {
            let lines = [&pops[0][ix[0]], &pops[1][ix[1]], &pops[2][ix[2]]];
            by_lines.push(lines.iter().map(|l| l.log_like).sum());
            joined.push((wall, w, [lines[0].hand, lines[1].hand, lines[2].hand]));
        }
    }
    let mut loose = Vec::new();
    while loose.len() < count {
        let h: [TileCounts; 3] =
            std::array::from_fn(|s| pops[s][rng.gen_range(0..pops[s].len())].hand);
        if coupling(&unseen, [&h[0], &h[1], &h[2]]).is_some() {
            loose.push(h);
        }
    }
    Some(Run {
        joined,
        by_lines,
        spread,
        loose,
    })
}

/// Three seats' lines priced by `seat_m`, four times `count` layouts joined
/// from them and `count` drawn by `key_m`'s whole weight (`reweigh_by`), as
/// `evkey run seat_net=` does: each drawn layout's wall, its whole weight and
/// the sum of its lines' factors. `None` if a population died out.
fn proposed(
    rec: &Record,
    seat_m: &Model,
    key_m: &Model,
    seed: u64,
    count: usize,
) -> Option<Vec<(Vec<Tile>, f64, f64)>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let base = Base::new(rec, &mut rng).ok()?;
    let unseen = unseen_now(rec);
    let mut seats = Vec::new();
    let mut pops: Vec<Vec<Line>> = Vec::new();
    for s in others(rec) {
        let guide = Guide::from(HandDist::prior(&unseen, base.size[s])?);
        let mut seat = Seat::new(rec, seat_m, &base, s);
        let (lines, _) = seat.population(&guide, &unseen, &QUICK, &mut rng)?;
        seats.push(seat);
        pops.push(lines);
    }
    let seats: [Seat; 3] = seats.try_into().ok()?;
    let pops3 = [&pops[0][..], &pops[1][..], &pops[2][..]];
    let (picks, _) = join(&unseen, pops3, [&[], &[], &[]], 4 * count, &mut rng)?;
    let r = reweigh_by(key_m, &seats, pops3, &picks, count, &mut rng).ok()?;
    let lines = r
        .picks
        .iter()
        .map(|ix| (0..3).map(|k| pops[k][ix[k]].log_like).sum::<f64>());
    Some(
        r.walls
            .into_iter()
            .zip(r.logw)
            .zip(lines)
            .map(|((w, whole), like)| (w, whole, like))
            .collect(),
    )
}

#[test]
fn a_smaller_seat_network_only_proposes_and_the_key_network_weighs() {
    // `evkey run seat_net=`: the seats price their lines with a smaller
    // network that reads no mark, and the joined layouts are weighed again by
    // the key's own network, which reads it, with the mark or without. Each
    // layout drawn carries the key network's whole weight of its own wall,
    // bit for bit, and not the lines' sum.
    READS.with(|r| r.set(0.0));
    let seat_net = model(2, 0.8);
    READS.with(|r| r.set(6.0));
    let key_net = model(1, 0.8);
    let (mut drawn, mut differ) = (0, 0);
    for marks in [true, false] {
        MARKS.with(|m| m.set(marks));
        for p in &positions(&key_net, 11, 4, 40) {
            let rec = record(p);
            let Some(layouts) = proposed(&rec, &seat_net, &key_net, 500 + p.id as u64, 4) else {
                continue;
            };
            for (wall, whole, lines) in layouts {
                let alone = rec.log_weight(&key_net, &wall).expect("a consistent wall");
                assert_eq!(whole.to_bits(), alone.to_bits(), "position {}", p.id);
                differ += usize::from((whole - lines).abs() > 1e-6);
                drawn += 1;
            }
        }
    }
    assert!(drawn >= 16, "only {drawn} layouts drawn");
    assert!(
        differ * 2 > drawn,
        "the lines weigh as the key network does in {} of {drawn} layouts",
        drawn - differ
    );
}

/// Another record with the same public story and other hidden tiles (a free
/// walk from the real wall), if one is found.
fn same_story(rec: &Record, p: &Position, m: &Model) -> Option<Record> {
    let mut walk = record_walk(rec, m);
    walk.set_beta(0.0);
    let mut rng = ChaCha8Rng::seed_from_u64(p.id as u64);
    for _ in 0..20 {
        walk.steps(200, &mut rng);
        walk.reshuffle(&mut rng);
        if walk.wall == rec.wall {
            continue;
        }
        // (in an open window another wall may ask another seat first: that
        // would be another player's record)
        if let Ok(r2) = Record::new(RuleSet::default(), &walk.wall, &p.actions) {
            if r2.observer == rec.observer {
                return Some(r2);
            }
        }
    }
    None
}

#[test]
fn a_joined_layout_weighs_what_its_lines_say() {
    assert_eq!(joined_layouts_weighed_otherwise_by_their_lines(), 0);
}

#[test]
fn a_model_that_reads_the_mark_is_priced_by_the_lines_of_a_record_that_reads_it() {
    // The network the key is made with reads how every discard was thrown.
    // In a record that reads it too, that is the same in every layout, so the
    // seats' own factors still are the whole weight.
    READS.with(|r| r.set(6.0));
    assert_eq!(joined_layouts_weighed_otherwise_by_their_lines(), 0);
}

#[test]
fn without_the_mark_a_model_that_reads_it_is_weighed_by_the_replay() {
    // Without the mark in the record, such a model prices a seat's choice on
    // the layout's own marks, which the lines cannot know (they read the base
    // layout's). The lines' sum is then not the layout's weight, and the
    // layouts drawn must state the replay's.
    MARKS.with(|m| m.set(false));
    READS.with(|r| r.set(6.0));
    let off = joined_layouts_weighed_otherwise_by_their_lines();
    assert!(
        off >= 8,
        "only {off} layouts weigh otherwise by their lines: the test shows too little"
    );
}

#[test]
fn a_seat_that_prices_in_batches_draws_the_same_lines() {
    // `Seat::look` puts the factors through the network in batches (a stage's
    // lines together, a walk's next factors at once). The values are the same
    // bit for bit and nothing else changes, so the same seed draws the same
    // lines, with the mark or without it and a model that reads it.
    for (marks, reads) in [(true, 0.0), (false, 6.0)] {
        MARKS.with(|m| m.set(marks));
        READS.with(|r| r.set(reads));
        let m = model(1, 0.8);
        let mut compared = 0;
        for p in &positions(&m, 11, 3, 40) {
            let rec = record(p);
            let unseen = unseen_now(&rec);
            for s in others(&rec) {
                let lines = |look: usize| -> Option<Vec<Line>> {
                    let mut rng = ChaCha8Rng::seed_from_u64(500 + p.id as u64);
                    let base = Base::new(&rec, &mut rng).ok()?;
                    let guide = Guide::from(HandDist::prior(&unseen, base.size[s])?);
                    let mut seat = Seat::new(&rec, &m, &base, s);
                    seat.look = look;
                    Some(seat.population(&guide, &unseen, &QUICK, &mut rng)?.0)
                };
                let one = lines(1);
                for look in [3, 8] {
                    let got = lines(look);
                    assert_eq!(got.is_some(), one.is_some(), "look {look}");
                    let (Some(a), Some(b)) = (&one, &got) else {
                        continue;
                    };
                    assert_eq!(a.len(), b.len());
                    for (x, y) in a.iter().zip(b) {
                        assert_eq!(x.hand, y.hand, "position {}, seat {s}", p.id);
                        assert_eq!(x.draws, y.draws);
                        assert_eq!(x.deal, y.deal);
                        for (u, v) in [
                            (x.log_like, y.log_like),
                            (x.log_prop, y.log_prop),
                            (x.log_mult, y.log_mult),
                        ] {
                            assert_eq!(u.to_bits(), v.to_bits(), "position {}, seat {s}", p.id);
                        }
                    }
                    compared += 1;
                }
            }
        }
        assert!(compared >= 6, "only {compared} populations compared");
    }
}

#[test]
fn a_story_without_pricing_fills_in_what_backward_fills_in() {
    // `Seat::story` (`evkey cmd=weigh`) is `Seat::backward` without the
    // seat's factors: from the same seed it fills in the same draws, with the
    // same chance and the same orders of the dealt tiles, and prices nothing.
    MARKS.with(|m| m.set(false));
    READS.with(|r| r.set(6.0));
    let m = model(1, 0.8);
    let mut compared = 0;
    for p in &positions(&m, 13, 4, 40) {
        let rec = record(p);
        let mut rng = ChaCha8Rng::seed_from_u64(70 + p.id as u64);
        let Ok(base) = Base::new(&rec, &mut rng) else {
            continue;
        };
        for s in others(&rec) {
            let hand = *rec.state.hand(s);
            let mut seat = Seat::new(&rec, &m, &base, s);
            for k in 0..3u64 {
                let before = seat.stats.evals;
                let b = seat.story(&hand, &mut ChaCha8Rng::seed_from_u64(k));
                assert_eq!(seat.stats.evals, before, "a story asks the network nothing");
                let a = seat.backward(&hand, f64::NEG_INFINITY, &mut ChaCha8Rng::seed_from_u64(k));
                let (Some(a), Some(b)) = (a, b) else {
                    // A story the seat's choices rule out (a win passed up) is
                    // dropped by `backward` only.
                    continue;
                };
                assert_eq!(a.hand, b.hand);
                assert_eq!(a.draws, b.draws, "position {}, seat {s}", p.id);
                assert_eq!(a.deal, b.deal);
                assert_eq!(a.log_prop.to_bits(), b.log_prop.to_bits());
                assert_eq!(a.log_mult.to_bits(), b.log_mult.to_bits());
                assert_eq!(b.log_like, 0.0);
                assert!(a.log_like <= 0.0);
                compared += 1;
            }
        }
    }
    assert!(compared >= 12, "only {compared} stories compared");
}

#[test]
fn the_walls_weighed_together_weigh_what_each_weighs_alone() {
    // `Record::log_weights` puts all the walls' factors through the network
    // at once and asks a factor two walls share once: each wall's weight must
    // be the one `Record::log_weight` gives it alone, bit for bit, an
    // inconsistent wall included. Without the mark and with a model that reads
    // it, the factors of joined layouts differ from wall to wall.
    MARKS.with(|m| m.set(false));
    READS.with(|r| r.set(6.0));
    let m = model(1, 0.8);
    let ps = positions(&m, 11, 6, 40);
    let (mut walls_seen, mut shared, mut broken) = (0, 0, 0);
    for p in &ps {
        let rec = record(p);
        let Some(r) = run(&rec, &m, 300 + p.id as u64, &QUICK, 4) else {
            continue;
        };
        let mut walls: Vec<Vec<Tile>> = r.joined.iter().map(|(w, _, _)| w.clone()).collect();
        // The same wall twice, and a wall with a known tile moved.
        walls.push(walls[0].clone());
        let mut bad = walls[0].clone();
        let i = (0..bad.len())
            .find(|&i| rec.pinned[i])
            .expect("a known tile");
        let j = (0..bad.len())
            .find(|&j| !rec.pinned[j] && bad[j] != bad[i])
            .expect("a hidden tile of another kind");
        bad.swap(i, j);
        walls.push(bad);
        let together = rec.log_weights(&m, &walls);
        assert_eq!(together.logw.len(), walls.len());
        for (wall, got) in walls.iter().zip(&together.logw) {
            let alone = rec.log_weight(&m, wall);
            assert_eq!(
                got.map(f64::to_bits),
                alone.map(f64::to_bits),
                "position {}: {got:?} together, {alone:?} alone",
                p.id
            );
            broken += usize::from(alone.is_none());
        }
        assert!(together.calls <= together.single_calls);
        shared += usize::from(together.calls < together.single_calls);
        walls_seen += walls.len();
    }
    assert!(walls_seen >= 16, "only {walls_seen} walls weighed");
    assert!(shared > 0, "no factor shared");
    assert!(broken > 0, "no inconsistent wall");
}

/// The checks of a joined layout; returns how many layouts the lines weigh
/// otherwise than the replay (the weight the sampler states must be the
/// replay's in every one).
fn joined_layouts_weighed_otherwise_by_their_lines() -> usize {
    // Three lines drawn seat by seat and written into one wall: the wall keeps
    // every known tile, replays to the public story, gives each seat the hand
    // its line says, and its weight by the trusted replay is the sum of the
    // factors the three seats' samplers built on their own.
    let m = model(1, 0.8);
    let ps = positions(&m, 11, 8, 40);
    assert!(ps.iter().any(|p| p.call) && ps.iter().any(|p| !p.call));
    let (mut made, mut off) = (0, 0);
    for p in &ps {
        let rec = record(p);
        let Some(r) = run(&rec, &m, 100 + p.id as u64, &QUICK, 4) else {
            continue;
        };
        for ((wall, like, hands), lines) in r.joined.iter().zip(&r.by_lines) {
            for i in 0..wall.len() {
                if rec.pinned[i] {
                    assert_eq!(wall[i], rec.wall[i], "a known tile moved");
                }
            }
            let state = rec.state_in(wall).expect("consistent");
            assert_eq!(state.events().len(), rec.events.len());
            assert!(state
                .events()
                .iter()
                .zip(&rec.events)
                .all(|(a, b)| rec.same_event(a, b)));
            assert_eq!(state.hand(rec.observer), rec.state.hand(rec.observer));
            for (k, s) in others(&rec).into_iter().enumerate() {
                assert!(state.hand(s) == &hands[k], "position {}, seat {s}", p.id);
            }
            let direct = rec.log_weight(&m, wall).expect("positive weight");
            assert!(
                (direct - like).abs() < 1e-9,
                "position {}: {direct} by the replay, {like} stated",
                p.id
            );
            if (direct - lines).abs() > 1e-6 {
                off += 1;
            }
            made += 1;
        }
    }
    assert!(made >= 16, "only {made} layouts made");
    off
}

#[test]
fn nothing_reads_the_hidden_tiles() {
    let (compared, _) = blind_to_what_is_hidden(6);
    assert!(compared >= 3, "only {compared} positions compared");
}

#[test]
fn without_the_mark_nothing_reads_how_a_tile_was_thrown() {
    // The same for records that do not read the mark: the other wall may throw
    // other tiles straight from the draw than the real game did, and nothing
    // may come out differently for that.
    MARKS.with(|m| m.set(false));
    let (compared, other_marks) = blind_to_what_is_hidden(16);
    assert!(compared >= 3, "only {compared} positions compared");
    assert!(
        other_marks >= 2,
        "only {other_marks} walls threw other tiles from the draw: the test shows too little"
    );
}

/// Another wall with the same public story makes a record that differs only
/// in what is hidden. The base layout, the populations, the join and the
/// layouts written must come out the same from it. Returns the positions
/// compared and how many of the other walls marked a discard differently.
fn blind_to_what_is_hidden(tried: usize) -> (usize, usize) {
    let marks = MARKS.with(|m| m.get());
    let m = model(3, 1.5);
    let (mut compared, mut other_marks) = (0, 0);
    for p in positions(&m, 13, tried, 30) {
        let rec = record(&p);
        let Some(rec2) = same_story(&rec, &p, &m) else {
            continue;
        };
        let rec2 = if marks { rec2 } else { rec2.without_marks() };
        if rec2.events != rec.events {
            assert!(!marks, "another story");
            other_marks += 1;
        }
        assert_ne!(rec2.wall, rec.wall);
        assert_eq!(rec2.pinned, rec.pinned);
        let a = Base::new(&rec, &mut ChaCha8Rng::seed_from_u64(5));
        let b = Base::new(&rec2, &mut ChaCha8Rng::seed_from_u64(5));
        match (a, b) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a.wall, b.wall, "the base layout reads the real wall");
                assert_eq!(a.scripts, b.scripts);
                assert_eq!(a.deal, b.deal);
                assert_eq!(a.size, b.size);
            }
            (Err(a), Err(b)) => assert_eq!(a, b),
            _ => panic!(
                "position {}: one record has a base layout, the other none",
                p.id
            ),
        }
        match (run(&rec, &m, 6, &QUICK, 4), run(&rec2, &m, 6, &QUICK, 4)) {
            (Some(a), Some(b)) => {
                assert_eq!(a.joined.len(), b.joined.len());
                for (x, y) in a.joined.iter().zip(&b.joined) {
                    assert_eq!(x.0, y.0, "the sampler reads the real wall");
                    assert!(x.1 == y.1 && x.2 == y.2);
                }
                assert!(a.loose == b.loose);
                compared += 1;
            }
            (None, None) => {}
            _ => panic!("position {}: one record gave layouts, the other none", p.id),
        }
    }
    (compared, other_marks)
}

#[test]
#[ignore = "slow: minutes unless built for release"]
fn without_the_mark_the_layouts_follow_the_target_of_the_walk() {
    // The walk over whole walls checks every layout with the record's own
    // replay, so on a record without the mark it follows the target without
    // the mark: the sampler must state the same. Last run (2026-12-15): pairs
    // in a hand off by 1.39 spreads, shared tiles 1.00, log weight 0.17, pairs
    // dealt 1.06.
    MARKS.with(|m| m.set(false));
    the_layouts_follow_the_target_of_the_walk();
}

#[test]
fn without_the_mark_a_joined_layout_weighs_what_its_lines_say() {
    MARKS.with(|m| m.set(false));
    a_joined_layout_weighs_what_its_lines_say();
}

#[test]
fn without_the_mark_a_model_that_reads_it_learns_nothing_from_the_real_marks() {
    // Such a model is weighed on each layout's own marks; the marks of the
    // real game must still change nothing.
    MARKS.with(|m| m.set(false));
    READS.with(|r| r.set(6.0));
    let (compared, other_marks) = blind_to_what_is_hidden(16);
    assert!(compared >= 3, "only {compared} positions compared");
    assert!(
        other_marks >= 2,
        "only {other_marks} walls threw other tiles from the draw: the test shows too little"
    );
}

#[test]
#[ignore = "slow: minutes unless built for release"]
fn without_the_mark_a_model_that_reads_it_follows_the_target_of_the_walk() {
    // The long way weighs every layout of the free walk by the replay on its
    // own marks. The sampler's layouts, drawn again by that weight, must show
    // the same means. Last run (2026-12-15): the replay's weights spread 0.40
    // from the lines'; pairs in a hand off by 0.20 spreads, shared tiles 1.83,
    // log weight 0.93, pairs dealt 0.06.
    MARKS.with(|m| m.set(false));
    READS.with(|r| r.set(20.0));
    the_layouts_follow_the_target_of_the_walk();
}

#[test]
fn a_pair_of_lines_counts_as_three_seats_with_an_empty_third() {
    // Small hidden counts and 10-tile hands: some pairs fit, some do not.
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let mut unseen = TileCounts::new();
    for c in unseen.0.iter_mut() {
        *c = rng.gen_range(0..=3);
    }
    let line = |rng: &mut ChaCha8Rng| {
        let mut hand = TileCounts::new();
        while hand.total() < 10 {
            let k = rng.gen_range(0..NUM_KINDS);
            if hand.0[k] < unseen.0[k] {
                hand.0[k] += 1;
            }
        }
        Line {
            hand,
            draws: Vec::new(),
            deal: TileCounts::new(),
            log_like: 0.0,
            log_prop: 0.0,
            log_mult: 0.0,
        }
    };
    let a: Vec<Line> = (0..12).map(|_| line(&mut rng)).collect();
    let b: Vec<Line> = (0..12).map(|_| line(&mut rng)).collect();
    let wa: Vec<f64> = (0..12).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let got = fitting_pairs(&unseen, [&a, &b], [&wa, &[]]);
    // With an empty third hand the coupling adds the ways of every kind's copies.
    let all_ways: f64 = (0..NUM_KINDS).map(|k| ln_fact(unseen.0[k] as usize)).sum();
    let empty = TileCounts::new();
    let mut fit = 0;
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            let c = coupling(&unseen, [&x.hand, &y.hand, &empty]);
            let found = got.iter().find(|q| q.0 == [i, j]);
            match (c, found) {
                (None, None) => {}
                (Some(c), Some(q)) => {
                    assert!((q.1 - (wa[i] + c - all_ways)).abs() < 1e-9, "pair {i}, {j}");
                    fit += 1;
                }
                _ => {
                    panic!("pair {i}, {j}: the coupling and the pairs disagree on whether it fits")
                }
            }
        }
    }
    assert_eq!(got.len(), fit);
    assert!(fit > 0 && fit < a.len() * b.len(), "{fit} pairs fit");
}

#[test]
fn a_candidate_is_drawn_as_often_as_it_weighs() {
    // Weights 1, 2, 1, none: of 8 picks they get 2, 4, 2, 0 wherever the
    // evenly spaced picks start.
    let d = [0.0, 2f64.ln(), 0.0, f64::NEG_INFINITY];
    for u in [0.0, 0.3, 0.999] {
        let (picks, ess) = resample(&d, 8, u).expect("weights");
        let count = |i: usize| picks.iter().filter(|&&x| x == i).count();
        assert_eq!([count(0), count(1), count(2), count(3)], [2, 4, 2, 0]);
        assert!((ess - 16.0 / 6.0).abs() < 1e-9);
    }
    // A share that is not whole is rounded down or up, never further.
    let (picks, _) = resample(&[0.0, 0.0, 0.0], 4, 0.5).expect("weights");
    assert_eq!(picks.len(), 4);
    for i in 0..3 {
        let c = picks.iter().filter(|&&x| x == i).count();
        assert!(c == 1 || c == 2);
    }
    assert!(resample(&[f64::NEG_INFINITY; 3], 4, 0.5).is_none());
}

#[test]
fn without_the_mark_the_exact_sum_is_the_mean_of_the_blind_fill_ins() {
    MARKS.with(|m| m.set(false));
    the_exact_sum_is_the_mean_of_the_blind_fill_ins();
}

#[test]
fn without_the_mark_a_listed_seat_counts_each_hand_by_its_whole_weight() {
    MARKS.with(|m| m.set(false));
    a_listed_seat_counts_each_hand_by_its_whole_weight();
}

#[test]
fn the_exact_sum_is_the_mean_of_the_blind_fill_ins() {
    // The whole weight of a final hand sums every way its hidden draws can
    // have come (`Seat::exact`). `Seat::backward` draws one way blindly with a
    // known chance, so the mean of orders x factors / chance over many draws
    // is the same sum, found another way.
    let m = model(4, 1.0);
    let mut checked = 0;
    for p in positions(&m, 14, 40, 30) {
        if checked >= 8 {
            break;
        }
        if p.discards > 14 {
            // Few hidden draws: the mean settles fast.
            continue;
        }
        let rec = record(&p);
        let mut rng = ChaCha8Rng::seed_from_u64(p.id as u64);
        let Ok(base) = Base::new(&rec, &mut rng) else {
            continue;
        };
        let unseen = unseen_now(&rec);
        for s in others(&rec) {
            let guide = Guide::from(HandDist::prior(&unseen, base.size[s]).unwrap());
            let mut seat = Seat::new(&rec, &m, &base, s);
            let Some((lines, _)) = seat.population(&guide, &unseen, &CFG, &mut rng) else {
                continue;
            };
            let hand = lines[0].hand;
            let exact = seat.exact(&hand, &unseen, &mut HashMap::new());
            let rest: f64 = (0..NUM_KINDS)
                .map(|k| ln_fact((unseen.0[k] - hand.0[k]) as usize))
                .sum();
            let n = 3000;
            let mut sum = 0.0;
            for _ in 0..n {
                if let Some(l) = seat.backward(&hand, f64::NEG_INFINITY, &mut rng) {
                    sum += (l.log_mult + l.log_like - l.log_prop).exp();
                }
            }
            let blind = (sum / n as f64).ln() - rest;
            assert!(
                (exact - blind).abs() < 0.12,
                "position {}, seat {s}: {exact:.4} exactly, {blind:.4} by blind fill-ins",
                p.id
            );
            checked += 1;
        }
    }
    assert!(checked >= 8, "only {checked} seats checked");
}

#[test]
fn the_listing_count_bounds_the_exact_sum_and_its_cap_leaves_the_seat_to_sampling() {
    // `Seat::exact_size` counts, with no network call, the states the exact
    // sums of a listed seat visit (`Seat::exact`, one memo for all its hands):
    // never fewer than they do visit. Past `list_cap` states `Seat::listed`
    // lists nothing, so the key samples the seat; at the count itself it
    // lists exactly as with no cap. With the drawn-tile mark and without.
    let m = model(5, 1.0);
    for marks in [true, false] {
        MARKS.with(|c| c.set(marks));
        let mut checked = 0;
        for p in positions(&m, 15, 40, 30) {
            if checked >= 4 {
                break;
            }
            if p.discards > 14 {
                continue;
            }
            let rec = record(&p);
            let mut rng = ChaCha8Rng::seed_from_u64(p.id as u64);
            let Ok(base) = Base::new(&rec, &mut rng) else {
                continue;
            };
            let unseen = unseen_now(&rec);
            let s = others(&rec)[0];
            let guide = Guide::from(HandDist::prior(&unseen, base.size[s]).unwrap());
            let mut seat = Seat::new(&rec, &m, &base, s);
            let Some((lines, _)) = seat.population(&guide, &unseen, &QUICK, &mut rng) else {
                continue;
            };
            let mut hands: Vec<TileCounts> = Vec::new();
            for l in &lines {
                if !hands.contains(&l.hand) {
                    hands.push(l.hand);
                }
            }
            let count = seat.exact_size(&hands, usize::MAX).unwrap();
            if count == 0 {
                // No turn of the seat yet: nothing to sum.
                continue;
            }
            let mut memo = HashMap::new();
            for h in &hands {
                seat.exact(h, &unseen, &mut memo);
            }
            assert!(
                count >= memo.len(),
                "position {}: counted {count}, visited {}",
                p.id,
                memo.len()
            );
            assert_eq!(seat.exact_size(&hands, count), Some(count));
            assert_eq!(seat.exact_size(&hands, count - 1), None);
            let seed = p.id as u64 + 7;
            let free = seat.listed(
                &hands,
                &unseen,
                3,
                200,
                &mut ChaCha8Rng::seed_from_u64(seed),
            );
            seat.list_cap = count;
            let at = seat.listed(
                &hands,
                &unseen,
                3,
                200,
                &mut ChaCha8Rng::seed_from_u64(seed),
            );
            assert_eq!(seat.stats.exact_states, count);
            assert!(!seat.stats.exact_over);
            match (free, at) {
                (Some((la, wa)), Some((lb, wb))) => {
                    assert_eq!(la.len(), lb.len());
                    for i in 0..la.len() {
                        assert_eq!(la[i].hand, lb[i].hand);
                        assert_eq!(wa[i].to_bits(), wb[i].to_bits());
                    }
                }
                (None, None) => {}
                _ => panic!("position {}: the cap at the count changed the list", p.id),
            }
            seat.list_cap = count - 1;
            assert!(seat.listed(&hands, &unseen, 3, 200, &mut rng).is_none());
            assert!(seat.stats.exact_over);
            checked += 1;
        }
        assert!(checked >= 4, "only {checked} seats checked");
    }
}

#[test]
fn a_listed_seat_counts_each_hand_by_its_whole_weight() {
    // Where a seat's hands are few the key lists them and samples nothing
    // about which hand it is (`Seat::listed`). The lines of a hand must count
    // together what the hand weighs in full (`Seat::exact`), each line must be
    // a story of its hand, and a layout joined from the list and two sampled
    // seats must weigh by the trusted replay what its lines say. The list here
    // is a handful of a larger seat's hands: the rule is the same for any list.
    let m = model(5, 1.0);
    let mut checked = 0;
    for p in positions(&m, 15, 40, 30) {
        if checked >= 4 {
            break;
        }
        if p.discards > 14 {
            // Few hidden draws: the whole weight of a hand is quick to sum.
            continue;
        }
        let rec = record(&p);
        let mut rng = ChaCha8Rng::seed_from_u64(p.id as u64);
        let Ok(base) = Base::new(&rec, &mut rng) else {
            continue;
        };
        let unseen = unseen_now(&rec);
        let mut seats = Vec::new();
        let mut pops: Vec<Vec<Line>> = Vec::new();
        for s in others(&rec) {
            let guide = Guide::from(HandDist::prior(&unseen, base.size[s]).unwrap());
            let mut seat = Seat::new(&rec, &m, &base, s);
            let Some((lines, _)) = seat.population(&guide, &unseen, &QUICK, &mut rng) else {
                break;
            };
            seats.push(seat);
            pops.push(lines);
        }
        let Ok(mut seats) = <[Seat; 3]>::try_from(seats) else {
            continue;
        };
        let mut hands: Vec<TileCounts> = Vec::new();
        for l in &pops[0] {
            if !hands.contains(&l.hand) {
                hands.push(l.hand);
            }
        }
        let Some((lines, lw)) = seats[0].listed(&hands, &unseen, 3, 200, &mut rng) else {
            continue;
        };
        let mut memo = HashMap::new();
        for h in &hands {
            let whole = seats[0].exact(h, &unseen, &mut memo);
            let parts: Vec<f64> = lines
                .iter()
                .zip(&lw)
                .filter(|(l, _)| l.hand == *h)
                .map(|(_, &w)| w)
                .collect();
            if whole == f64::NEG_INFINITY {
                assert!(parts.is_empty(), "position {}: a hand that cannot be", p.id);
                continue;
            }
            assert!(!parts.is_empty() && parts.len() <= 3);
            let top = parts.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum = top + parts.iter().map(|w| (w - top).exp()).sum::<f64>().ln();
            assert!(
                (sum - whole).abs() < 1e-9,
                "position {}: the lines count {sum}, the hand weighs {whole}",
                p.id
            );
        }
        let Some((picks, _)) = join(
            &unseen,
            [&lines[..], &pops[1][..], &pops[2][..]],
            [&lw[..], &[], &[]],
            4,
            &mut rng,
        ) else {
            continue;
        };
        for ix in picks {
            let three = [&lines[ix[0]], &pops[1][ix[1]], &pops[2][ix[2]]];
            let wall = assemble(&rec, &base, &seats, three, &mut rng).expect("the tiles add up");
            let state = rec.state_in(&wall).expect("consistent");
            for (k, s) in others(&rec).into_iter().enumerate() {
                assert!(
                    state.hand(s) == &three[k].hand,
                    "position {}, seat {s}",
                    p.id
                );
            }
            let direct = rec.log_weight(&m, &wall).expect("positive weight");
            let like: f64 = three.iter().map(|l| l.log_like).sum();
            assert!(
                (direct - like).abs() < 1e-9,
                "position {}: {direct} by the replay, {like} by the lines",
                p.id
            );
        }
        checked += 1;
    }
    assert!(checked >= 4, "only {checked} positions checked");
}

/// What a layout is measured by: pairs within the three hidden hands, tiles
/// two hidden hands share, the log weight, and pairs within the dealt tiles.
fn measures(rec: &Record, m: &Model, wall: &[Tile]) -> Option<[f64; 4]> {
    let w = rec.log_weight(m, wall)?;
    let st = rec.state_in(wall)?;
    let hands: Vec<TileCounts> = others(rec).iter().map(|&s| *st.hand(s)).collect();
    let mut dealt = 0.0;
    for s in others(rec) {
        let mut c = [0.0f64; NUM_KINDS];
        for t in &wall[DEAL_START[s]..DEAL_START[s + 1]] {
            if !t.is_bonus() {
                c[t.index() as usize] += 1.0;
            }
        }
        dealt += c.iter().map(|&x| x * (x - 1.0) / 2.0).sum::<f64>();
    }
    Some([pairs(&hands), shared(&hands), w, dealt])
}

fn pairs(hands: &[TileCounts]) -> f64 {
    hands
        .iter()
        .flat_map(|h| h.0.iter())
        .map(|&c| c as f64 * (c as f64 - 1.0) / 2.0)
        .sum()
}

fn shared(hands: &[TileCounts]) -> f64 {
    let mut sum = 0.0;
    for a in 0..hands.len() {
        for b in a + 1..hands.len() {
            for k in 0..NUM_KINDS {
                sum += hands[a].0[k] as f64 * hands[b].0[k] as f64;
            }
        }
    }
    sum
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// The variance of the mean of `x`.
fn var_of_mean(x: &[f64]) -> f64 {
    let m = mean(x);
    x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() as f64 - 1.0) / x.len() as f64
}

// Slow (about 90 s built for release, many minutes otherwise): run it by name,
// `cargo test --release -p mahjong-evcheck --test hands -- --ignored`. Last run
// (2026-12-15): pairs in a hand off by 0.19 spreads, shared tiles 0.02, log
// weight 1.44, pairs dealt 0.27; loose triples 21 spreads, unweighted layouts 17.
#[test]
#[ignore = "slow: minutes unless built for release"]
fn the_layouts_follow_the_target_of_the_walk() {
    // The truth, found the long way: layouts spread evenly over everything
    // the public story allows (the free walk of `tests/sampler.rs`), each
    // counted by its weight. The sampler's layouts must show the same means
    // of four measures. Each side is run a few times apart, so the spread
    // between its runs says how far a mean may be off.
    const RUNS: usize = 4;
    let m = model(5, 0.6);
    // Sums over positions: the difference of the means and its variance, a
    // measure; the same for the loose triples' shared tiles and for the
    // unweighted layouts' log weight.
    let (mut diff, mut var) = ([0.0f64; 4], [0.0f64; 4]);
    let (mut loose_diff, mut loose_var) = (0.0f64, 0.0f64);
    let (mut flat_diff, mut flat_var) = (0.0f64, 0.0f64);
    let mut spreads: Vec<f64> = Vec::new();
    let mut used = 0;
    for hand in 0u64..400 {
        if used >= 4 {
            break;
        }
        // Early positions: later, the long way's weights are too uneven.
        let Some(p) = draw_position(&m, 16, hand, 30).filter(|p| (3..=8).contains(&p.discards))
        else {
            continue;
        };
        let rec = record(&p);
        // The long way: RUNS free walks.
        let mut rows: Vec<Vec<[f64; 4]>> = Vec::new();
        for r in 0..RUNS {
            let mut rng = ChaCha8Rng::seed_from_u64(1000 * hand + r as u64);
            let mut walk = record_walk(&rec, &m);
            walk.set_beta(0.0);
            walk.steps(400, &mut rng);
            let mut got = Vec::new();
            for _ in 0..150 {
                walk.steps(40, &mut rng);
                walk.reshuffle(&mut rng);
                if let Some(f) = measures(&rec, &m, &walk.wall) {
                    got.push(f);
                }
            }
            rows.push(got);
        }
        let all: Vec<[f64; 4]> = rows.iter().flatten().copied().collect();
        let top = all.iter().map(|f| f[2]).fold(f64::NEG_INFINITY, f64::max);
        let weighted = |rows: &[[f64; 4]], q: usize| -> f64 {
            let w: Vec<f64> = rows.iter().map(|f| (f[2] - top).exp()).collect();
            rows.iter().zip(&w).map(|(f, w)| f[q] * w).sum::<f64>() / w.iter().sum::<f64>()
        };
        let w: Vec<f64> = all.iter().map(|f| (f[2] - top).exp()).collect();
        let ess = w.iter().sum::<f64>().powi(2) / w.iter().map(|x| x * x).sum::<f64>();
        if ess < 80.0 {
            // The weights are too uneven for the long way to say much here.
            continue;
        }
        // The sampler: RUNS runs.
        let mut runs = Vec::new();
        for r in 0..RUNS {
            match run(&rec, &m, 7000 + 10 * hand + r as u64, &CFG, 40) {
                Some(x) => runs.push(x),
                None => break,
            }
        }
        if runs.len() < RUNS {
            continue;
        }
        spreads.extend(runs.iter().map(|r| r.spread));
        for q in 0..4 {
            let ours: Vec<f64> = runs
                .iter()
                .map(|r| {
                    let f: Vec<f64> = r
                        .joined
                        .iter()
                        .map(|(wall, _, _)| measures(&rec, &m, wall).expect("a layout")[q])
                        .collect();
                    mean(&f)
                })
                .collect();
            let theirs: Vec<f64> = rows.iter().map(|r| weighted(r, q)).collect();
            diff[q] += mean(&ours) - weighted(&all, q);
            var[q] += var_of_mean(&ours) + var_of_mean(&theirs);
        }
        let theirs: Vec<f64> = rows.iter().map(|r| weighted(r, 1)).collect();
        let loose: Vec<f64> = runs
            .iter()
            .map(|r| mean(&r.loose.iter().map(|h| shared(h)).collect::<Vec<f64>>()))
            .collect();
        loose_diff += mean(&loose) - weighted(&all, 1);
        loose_var += var_of_mean(&loose) + var_of_mean(&theirs);
        let flat: Vec<f64> = rows
            .iter()
            .map(|r| mean(&r.iter().map(|f| f[2]).collect::<Vec<f64>>()))
            .collect();
        let theirs: Vec<f64> = rows.iter().map(|r| weighted(r, 2)).collect();
        flat_diff += mean(&flat) - weighted(&all, 2);
        flat_var += var_of_mean(&flat) + var_of_mean(&theirs);
        used += 1;
    }
    assert_eq!(used, 4, "positions the long way could judge");
    // Where the model reads a mark the record does not, the replay must weigh
    // the joined layouts unevenly, or this shows nothing of the draw by weight.
    let spread = mean(&spreads);
    eprintln!("the replay's weights spread {spread:.3} from the lines'");
    if READS.with(|r| r.get()) > 0.0 && !MARKS.with(|m| m.get()) {
        assert!(spread > 0.1, "the model hardly reads the mark: {spread}");
    } else {
        assert!(
            spread < 1e-6,
            "the lines are not the whole weight: {spread}"
        );
    }
    let names = [
        "pairs in a hand",
        "tiles two hands share",
        "log weight",
        "pairs dealt",
    ];
    for q in 0..4 {
        let z = diff[q] / var[q].sqrt();
        eprintln!("{}: off by {z:.2} spreads", names[q]);
        assert!(
            z.abs() < 4.0,
            "{}: the sampler's mean is off by {:.3} a position, {z:.1} times its spread",
            names[q],
            diff[q] / used as f64
        );
    }
    // The check can tell: three hands joined with no regard to how often they
    // lie together share too many tiles, and layouts not counted by their
    // weight have too low a weight.
    let z = loose_diff / loose_var.sqrt();
    eprintln!("loose triples: {z:.1} spreads");
    assert!(z > 5.0, "loose triples: {z:.1}");
    let z = flat_diff / flat_var.sqrt();
    eprintln!("unweighted layouts: {z:.1} spreads");
    assert!(z < -5.0, "unweighted layouts: {z:.1}");
}

/// Every order of `tiles` (kinds, sorted) by recursion: calls `f` on each
/// distinct arrangement once.
fn arrangements(
    left: &mut [usize; 4],
    out: &mut Vec<usize>,
    total: usize,
    f: &mut dyn FnMut(&[usize]),
) {
    if out.len() == total {
        f(out);
        return;
    }
    for k in 0..4 {
        if left[k] > 0 {
            left[k] -= 1;
            out.push(k);
            arrangements(left, out, total, f);
            out.pop();
            left[k] += 1;
        }
    }
}

fn counts(kinds: &[usize]) -> TileCounts {
    let mut c = TileCounts::new();
    for &k in kinds {
        c.0[k] += 1;
    }
    c
}

fn line(hand: TileCounts) -> Line {
    Line {
        hand,
        draws: Vec::new(),
        deal: TileCounts::new(),
        log_like: 0.0,
        log_prop: 0.0,
        log_mult: 0.0,
    }
}

#[test]
fn three_hands_lie_together_as_often_as_counting_says() {
    // Eight tiles small enough to count: a a a b b c c d. Seats hold 2, 2 and
    // 1 of them and three stay behind. Every order of the eight is as likely
    // as any other, so a triple of hands is as likely as the orders that give
    // it. That count must equal each hand's own count (its orders, over the
    // ways the tiles it does not hold can lie) times `coupling`, up to one
    // constant; and `join` must take triples by `coupling`.
    let mut unseen = TileCounts::new();
    unseen.0[..4].copy_from_slice(&[3, 2, 2, 1]);
    let mut tally: HashMap<[TileCounts; 3], f64> = HashMap::new();
    let mut left = [3usize, 2, 2, 1];
    arrangements(&mut left, &mut Vec::new(), 8, &mut |a| {
        let key = [counts(&a[0..2]), counts(&a[2..4]), counts(&a[4..5])];
        *tally.entry(key).or_insert(0.0) += 1.0;
    });
    assert_eq!(tally.values().sum::<f64>(), 1680.0);
    let own = |h: &TileCounts| -> f64 {
        let mut s = ln_fact(h.total());
        for k in 0..NUM_KINDS {
            s -= ln_fact(h.0[k] as usize) + ln_fact((unseen.0[k] - h.0[k]) as usize);
        }
        s
    };
    let mut constant: Option<f64> = None;
    for (key, n) in &tally {
        let c = coupling(&unseen, [&key[0], &key[1], &key[2]]).expect("the hands fit");
        let rest = n.ln() - own(&key[0]) - own(&key[1]) - own(&key[2]) - c;
        let first = *constant.get_or_insert(rest);
        assert!((rest - first).abs() < 1e-9, "{rest} vs {first}");
    }
    // Hands that do not fit together have no coupling.
    let a = counts(&[3, 0]);
    assert!(coupling(&unseen, [&a, &a, &counts(&[1])]).is_none());

    // The join: every hand a seat can hold once, so a triple must come up as
    // often as exp(coupling) says among all triples.
    let hands_of = |size: usize| -> Vec<TileCounts> {
        let mut seen: Vec<TileCounts> = Vec::new();
        for key in tally.keys() {
            for h in key {
                if h.total() == size && !seen.contains(h) {
                    seen.push(*h);
                }
            }
        }
        seen.sort_by_key(|h| h.0);
        seen
    };
    let pops: [Vec<Line>; 3] = [
        hands_of(2).into_iter().map(line).collect(),
        hands_of(2).into_iter().map(line).collect(),
        hands_of(1).into_iter().map(line).collect(),
    ];
    let mut want: HashMap<[usize; 3], f64> = HashMap::new();
    for i in 0..pops[0].len() {
        for j in 0..pops[1].len() {
            for k in 0..pops[2].len() {
                if let Some(c) = coupling(
                    &unseen,
                    [&pops[0][i].hand, &pops[1][j].hand, &pops[2][k].hand],
                ) {
                    want.insert([i, j, k], c.exp());
                }
            }
        }
    }
    let total: f64 = want.values().sum();
    let draws = 40_000;
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let (picks, spread) = join(
        &unseen,
        [&pops[0], &pops[1], &pops[2]],
        [&[], &[], &[]],
        draws,
        &mut rng,
    )
    .expect("a join");
    let squares: f64 = want.values().map(|w| (w / total) * (w / total)).sum();
    assert!((spread - 1.0 / squares).abs() < 1e-6 * spread);
    let mut got: HashMap<[usize; 3], f64> = HashMap::new();
    for ix in picks {
        *got.entry(ix).or_insert(0.0) += 1.0;
    }
    assert!(
        got.keys().all(|ix| want.contains_key(ix)),
        "a triple that does not fit"
    );
    for (ix, w) in &want {
        let p = w / total;
        let f = got.get(ix).copied().unwrap_or(0.0) / draws as f64;
        let se = (p * (1.0 - p) / draws as f64).sqrt();
        assert!(
            (f - p).abs() < 4.5 * se,
            "{ix:?}: {f:.5} drawn, {p:.5} wanted"
        );
    }
}

/// [`join`] with every triple weighed by itself, in the same order.
fn join_one_by_one(
    unseen: &TileCounts,
    pops: [&[Line]; 3],
    weights: [&[f64]; 3],
    count: usize,
    rng: &mut ChaCha8Rng,
) -> Option<(Vec<[usize; 3]>, f64)> {
    let lf: [f64; 5] = std::array::from_fn(ln_fact);
    let r = unseen.0.map(|c| usize::from(c).min(4));
    let cap: f64 = r.iter().map(|&x| lf[x]).sum();
    let held = |s: usize, i: usize, k: usize| usize::from(pops[s][i].hand.0[k]);
    let own = |s: usize, i: usize| -> Option<f64> {
        let mut w = -cap;
        for (k, &r) in r.iter().enumerate() {
            w += lf[r.checked_sub(held(s, i, k))?];
        }
        let top = weights[s].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Some(weights[s].get(i).map_or(w, |x| w + x - top))
    };
    let weigh = |i: usize, j: usize, k3: usize| -> Option<f64> {
        let mut left = r;
        for (k, l) in left.iter_mut().enumerate() {
            *l = l.checked_sub(held(0, i, k) + held(1, j, k))?;
        }
        let mut w = own(0, i)? + own(1, j)? + cap - left.iter().map(|&x| lf[x]).sum::<f64>();
        w += own(2, k3)?;
        for (k, &l) in left.iter().enumerate() {
            w += lf[l] - lf[l.checked_sub(held(2, k3, k))?];
        }
        Some(w)
    };
    let n = pops.map(<[Line]>::len);
    let row = |i, j| (0..n[2]).map(move |k3| weigh(i, j, k3).map_or(0.0, f64::exp));
    let first: Vec<f64> = (0..n[0])
        .map(|i| (0..n[1]).flat_map(|j| row(i, j)).fold(0.0, |s, w| s + w))
        .collect();
    let all = (0..n[0]).flat_map(|i| (0..n[1]).flat_map(move |j| row(i, j)));
    let squares = all.fold(0.0, |s, w| s + w * w);
    let sum = first.iter().fold(0.0, |s, w| s + w);
    if sum <= 0.0 {
        return None;
    }
    let draw = |w: &[f64], rng: &mut ChaCha8Rng| {
        let mut x = rng.gen::<f64>() * w.iter().sum::<f64>();
        let mut last = 0;
        for (i, &wi) in w.iter().enumerate().filter(|(_, &wi)| wi > 0.0) {
            last = i;
            if x < wi {
                break;
            }
            x -= wi;
        }
        last
    };
    let picks = (0..count).map(|_| {
        let i = draw(&first, rng);
        let second: Vec<f64> = (0..n[1]).map(|j| row(i, j).sum()).collect();
        let j = draw(&second, rng);
        [i, j, draw(&row(i, j).collect::<Vec<f64>>(), rng)]
    });
    Some((picks.collect(), sum * sum / squares))
}

#[test]
fn a_join_gives_what_weighing_every_triple_by_itself_gives() {
    // `join` settles all lines of the third seat together, 64 to a word of bits.
    // The triples drawn and their effective number must stay those of the plain
    // way, bit for bit: with fewer and with more than 64 lines, with lines that
    // hold more of a kind than there is, with lines of no weight, and when
    // nothing fits.
    let mut rng = ChaCha8Rng::seed_from_u64(12);
    let (mut none, mut some, mut partly) = (0, 0, 0);
    for case in 0..48u64 {
        // Every tenth case leaves no tile at all.
        let mut unseen = TileCounts::new();
        if case % 10 != 9 {
            unseen.0.iter_mut().for_each(|c| *c = rng.gen_range(0..=4));
        }
        let size = [1, 4, 7, 10][case as usize % 4];
        let pops: [Vec<Line>; 3] = [9, 8, [5, 64, 65, 130][case as usize / 4 % 4]].map(|n| {
            let draw = |rng: &mut ChaCha8Rng| {
                let mut hand = TileCounts::new();
                while hand.total() < size {
                    let k = rng.gen_range(0..NUM_KINDS);
                    // Now and then a line holds what is not there.
                    if hand.0[k] < unseen.0[k] || hand.0[k] < 4 && rng.gen_bool(0.02) {
                        hand.0[k] += 1;
                    }
                }
                line(hand)
            };
            (0..n).map(|_| draw(&mut rng)).collect()
        });
        let weights: [Vec<f64>; 3] = std::array::from_fn(|s| match (case + s as u64) % 3 {
            0 => Vec::new(),
            _ => (0..pops[s].len())
                .map(|i| match rng.gen_range(0..8) {
                    0 if i > 0 => f64::NEG_INFINITY,
                    _ => rng.gen_range(-6.0..6.0),
                })
                .collect(),
        });
        let pops = pops.each_ref().map(Vec::as_slice);
        let weights = weights.each_ref().map(Vec::as_slice);
        let mut two = [rng.clone(), rng.clone()];
        let got = join(&unseen, pops, weights, 8, &mut two[0]);
        let want = join_one_by_one(&unseen, pops, weights, 8, &mut two[1]);
        match (got, want) {
            (None, None) => none += 1,
            (Some((got, spread)), Some((want, plain))) => {
                assert_eq!(got, want, "case {case}");
                assert_eq!(spread.to_bits(), plain.to_bits(), "case {case}");
                some += 1;
                partly += usize::from(spread > 20.0);
            }
            _ => panic!("case {case}: only one way finds a triple"),
        }
    }
    assert!(
        none > 0 && some > 20 && partly > 5,
        "{none} {some} {partly}"
    );
}

#[test]
fn a_carried_line_weighs_what_the_replay_says() {
    // Lines kept from one choice of the player to the next (`Seat::carry`)
    // must still be whole stories of their hands: a layout joined from them
    // weighs by the trusted replay what its lines say, and its hands are the
    // lines'. Every other position draws the lines again at each step and
    // moves them; the rest never do. (How much a line counts is the next
    // test's matter.)
    let m = model(6, 1.2);
    let (mut checked, mut kept_on, mut moved) = (0, 0, 0);
    for p in positions(&m, 16, 60, 30) {
        if checked >= 4 {
            break;
        }
        if p.discards < 8 || p.discards > 24 {
            // Short hands: the test build is slow.
            continue;
        }
        // An effective size of twice the lines is never there: with it every
        // step draws the lines again.
        let step = PopCfg {
            n: 8,
            last: 0,
            ess: if checked % 2 == 0 { 2.0 } else { 0.0 },
            ..QUICK
        };
        let first = PopCfg { n: 8, ..QUICK };
        let obs = record(&p).observer;
        let mut cuts = earlier_choices(RuleSet::default(), &p.wall, &p.actions, obs);
        cuts.push(p.actions.len());
        let mut rng = ChaCha8Rng::seed_from_u64(p.id as u64);
        let mut kept: [Option<(Vec<Kept>, Vec<Op>)>; 3] = [None, None, None];
        let mut factors: [Factors; 3] = Default::default();
        let mut was_unseen = TileCounts([0; NUM_KINDS]);
        let (mut on, mut again, mut done) = (0, 0, false);
        'cuts: for (c, &upto) in cuts.iter().enumerate() {
            let Ok(rec) = Record::new(RuleSet::default(), &p.wall, &p.actions[..upto]) else {
                continue;
            };
            let Ok(base) = Base::new(&rec, &mut rng) else {
                continue;
            };
            let unseen = unseen_now(&rec);
            let mut seats = Vec::new();
            let mut pops: Vec<Vec<Line>> = Vec::new();
            let mut lws: Vec<Vec<f64>> = Vec::new();
            for (r, s) in others(&rec).into_iter().enumerate() {
                let guide = Guide::from(HandDist::prior(&unseen, base.size[s]).unwrap());
                let mut seat =
                    Seat::with_factors(&rec, &m, &base, s, std::mem::take(&mut factors[r]));
                let got = kept[r].as_ref().and_then(|(k, old)| {
                    seat.carry(k, old, &was_unseen, &unseen, &guide, &step, &mut rng)
                });
                let (lines, lw) = match got {
                    Some((l, w, stats)) => {
                        if stats.resamples > 0 {
                            again += 1;
                        } else {
                            on += 1;
                        }
                        (l, w)
                    }
                    None => match seat.population(&guide, &unseen, &first, &mut rng) {
                        Some((l, _)) => {
                            let w = vec![0.0; l.len()];
                            (l, w)
                        }
                        None => break 'cuts,
                    },
                };
                kept[r] = Some((
                    lines
                        .iter()
                        .zip(&lw)
                        .map(|(l, &w)| Kept::new(l, w))
                        .collect(),
                    base.scripts[s].clone(),
                ));
                seats.push(seat);
                pops.push(lines);
                lws.push(lw);
            }
            was_unseen = unseen;
            if c + 1 < cuts.len() {
                for (r, seat) in seats.into_iter().enumerate() {
                    factors[r] = seat.into_factors();
                }
                continue;
            }
            let Ok(seats) = <[Seat; 3]>::try_from(seats) else {
                break;
            };
            let Some((picks, _)) = join(
                &unseen,
                [&pops[0], &pops[1], &pops[2]],
                [&lws[0], &lws[1], &lws[2]],
                4,
                &mut rng,
            ) else {
                break;
            };
            for ix in picks {
                let three = [&pops[0][ix[0]], &pops[1][ix[1]], &pops[2][ix[2]]];
                let wall =
                    assemble(&rec, &base, &seats, three, &mut rng).expect("the tiles add up");
                let state = rec.state_in(&wall).expect("consistent");
                for (k, s) in others(&rec).into_iter().enumerate() {
                    assert!(
                        state.hand(s) == &three[k].hand,
                        "position {}, seat {s}",
                        p.id
                    );
                }
                let direct = rec.log_weight(&m, &wall).expect("positive weight");
                let like: f64 = three.iter().map(|l| l.log_like).sum();
                assert!(
                    (direct - like).abs() < 1e-9,
                    "position {}: {direct} by the replay, {like} by the lines",
                    p.id
                );
            }
            done = true;
        }
        if done {
            checked += 1;
            kept_on += on;
            moved += again;
        }
    }
    assert!(checked >= 4, "only {checked} positions checked");
    assert!(
        kept_on >= 6 && moved >= 6,
        "only {kept_on} steps that kept the lines and {moved} that drew them again"
    );
}

#[test]
fn a_carried_step_counts_a_hand_by_its_whole_weight() {
    carried_step_counts();
}

#[test]
fn a_carried_step_counts_a_hand_without_the_mark() {
    // The same with records that do not say how a discard was thrown: every
    // draw of another seat is hidden then, and most discards are the tile
    // just drawn.
    MARKS.with(|m| m.set(false));
    carried_step_counts();
}

fn carried_step_counts() {
    // One step of `Seat::carry` with no drawing again and no moves. A hand of
    // the later choice weighs in full (`Seat::exact`) the sum, over the
    // earlier hands that lead to it, of what each weighed in full then times
    // what the step multiplies its line by. An earlier hand is carried as its
    // one listed line, which counts its whole weight (`Seat::listed`). The
    // step divides by the chance of the kind it drew; that chance is worked
    // out here a second time. Two later hands are compared with each other,
    // so a constant of the seat drops out. Seats with one hidden draw since
    // the earlier choice are checked, and seats with none.
    let m = model(7, 1.0);
    let (mut drawn, mut still) = (0, 0);
    for p in positions(&m, 17, 160, 30) {
        if drawn >= 4 && still >= 4 {
            break;
        }
        if p.discards < 5 || p.discards > 9 {
            // Few hidden draws: the whole weight of a hand is quick to sum.
            continue;
        }
        let new = record(&p);
        let obs = new.observer;
        let cuts = earlier_choices(RuleSet::default(), &p.wall, &p.actions, obs);
        let Some(old) = cuts
            .iter()
            .rev()
            .find_map(|&c| Record::new(RuleSet::default(), &p.wall, &p.actions[..c]).ok())
        else {
            continue;
        };
        let old = if MARKS.with(|m| m.get()) {
            old
        } else {
            old.without_marks()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(p.id as u64);
        let (Ok(base_old), Ok(base_new)) = (Base::new(&old, &mut rng), Base::new(&new, &mut rng))
        else {
            continue;
        };
        let (unseen_old, unseen_new) = (unseen_now(&old), unseen_now(&new));
        for s in others(&new) {
            let (was, now) = (&base_old.scripts[s], &base_new.scripts[s]);
            assert!(
                now.len() >= was.len() && now[..was.len()] == was[..],
                "position {}, seat {s}: the earlier story is not the start of the later one",
                p.id
            );
            let fresh = &now[was.len()..];
            let hidden = fresh
                .iter()
                .filter(|op| matches!(op, Op::Draw { known: None, .. }))
                .count();
            if hidden > 1 || (hidden == 1 && drawn >= 4) || (hidden == 0 && still >= 4) {
                continue;
            }
            // Two different hands of the later choice.
            let guide = Guide::from(HandDist::prior(&unseen_new, base_new.size[s]).unwrap());
            let mut seat_new = Seat::new(&new, &m, &base_new, s);
            let mut seat_old = Seat::new(&old, &m, &base_old, s);
            let Some((lines, _)) = seat_new.population(&guide, &unseen_new, &QUICK, &mut rng)
            else {
                continue;
            };
            let a = lines[0].hand;
            let Some(b) = lines.iter().map(|l| l.hand).find(|h| *h != a) else {
                continue;
            };
            // The chance that the step draws `kind` for the hidden draw of the
            // earlier hand `h`: by the copies hidden now that the seat does
            // not hold, those it gave up afterwards counted in. Where the
            // hand lacks one tile of what the seat gives up before it draws
            // again, the step draws that kind for sure; where it lacks two,
            // no kind.
            let chance = |h: &TileCounts, kind: usize| -> f64 {
                let mut hand = *h;
                let mut at = None;
                for (j, op) in fresh.iter().enumerate() {
                    match *op {
                        Op::Draw {
                            known: None, not, ..
                        } => {
                            at = Some((j, not));
                            break;
                        }
                        Op::Draw { known: Some(x), .. } => hand.add(x),
                        Op::Give(x) => {
                            if hand[x] == 0 {
                                return 0.0;
                            }
                            hand.remove(x);
                        }
                        _ => {}
                    }
                }
                let (j, not) = at.expect("a hidden draw");
                let mut open = [0i32; NUM_KINDS];
                for (k, x) in open.iter_mut().enumerate() {
                    *x = unseen_new.0[k] as i32 - hand.0[k] as i32;
                }
                for op in &fresh[j + 1..] {
                    if let Op::Give(x) = *op {
                        open[x.index() as usize] += 1;
                    }
                }
                let skip = not.map(|x| x.index() as usize);
                let copies = |k: usize| -> i32 {
                    if skip == Some(k) || hand.0[k] >= 4 {
                        0
                    } else {
                        open[k].max(0)
                    }
                };
                let mut need = [0u8; NUM_KINDS];
                for op in &fresh[j + 1..] {
                    match *op {
                        Op::Draw { .. } => break,
                        Op::Give(x) => need[x.index() as usize] += 1,
                        _ => {}
                    }
                }
                let mut lacks: Vec<usize> = Vec::new();
                for k in 0..NUM_KINDS {
                    for _ in hand.0[k]..need[k] {
                        lacks.push(k);
                    }
                }
                if lacks.len() > 1 {
                    return 0.0;
                }
                if let Some(&only) = lacks.first() {
                    return if kind == only && copies(only) > 0 {
                        1.0
                    } else {
                        0.0
                    };
                }
                let sum: i32 = (0..NUM_KINDS).map(copies).sum();
                if sum == 0 {
                    0.0
                } else {
                    copies(kind) as f64 / sum as f64
                }
            };
            let (mut memo_old, mut memo_new) = (HashMap::new(), HashMap::new());
            let mut carried = [f64::NEG_INFINITY; 2];
            let mut complete = true;
            'targets: for (t, target) in [a, b].into_iter().enumerate() {
                // The hand before the new steps, but for the hidden draw.
                let mut back = target;
                for op in fresh.iter().rev() {
                    match *op {
                        Op::Give(x) => back.add(x),
                        Op::Draw { known: Some(x), .. } => back.remove(x),
                        _ => {}
                    }
                }
                let earlier: Vec<(TileCounts, Option<usize>)> = if hidden == 0 {
                    vec![(back, None)]
                } else {
                    (0..NUM_KINDS)
                        .filter(|&k| back.0[k] > 0)
                        .map(|k| {
                            let mut h = back;
                            h.0[k] -= 1;
                            (h, Some(k))
                        })
                        .collect()
                };
                let mut terms: Vec<f64> = Vec::new();
                for (h, kind) in earlier {
                    if seat_old.exact(&h, &unseen_old, &mut memo_old) == f64::NEG_INFINITY {
                        continue;
                    }
                    let q = kind.map_or(1.0, |k| chance(&h, k));
                    if q == 0.0 {
                        continue;
                    }
                    let Some((line, lw)) = seat_old.listed(&[h], &unseen_old, 1, 400, &mut rng)
                    else {
                        complete = false;
                        break 'targets;
                    };
                    let kept = vec![Kept::new(&line[0], lw[0]); if hidden == 0 { 1 } else { 100 }];
                    let alone = PopCfg {
                        n: kept.len(),
                        replace: 0,
                        retime: 0,
                        ess: 0.0,
                        last: 0,
                        steps: 60,
                        swap: 0,
                    };
                    // A kind with one copy left is seldom drawn: more tries.
                    let mut found = None;
                    for _ in 0..if hidden == 0 { 1 } else { 40 } {
                        let Some((out, w, _)) = seat_new.carry(
                            &kept,
                            was,
                            &unseen_old,
                            &unseen_new,
                            &guide,
                            &alone,
                            &mut rng,
                        ) else {
                            continue;
                        };
                        let here: Vec<f64> = out
                            .iter()
                            .zip(&w)
                            .filter(|(l, _)| l.hand == target)
                            .map(|(_, &x)| x)
                            .collect();
                        if let Some(&x) = here.first() {
                            assert!(
                                here.iter().all(|y| (y - x).abs() < 1e-9),
                                "position {}, seat {s}: one step, two counts",
                                p.id
                            );
                            found = Some(x);
                            break;
                        }
                    }
                    if let Some(x) = found {
                        terms.push(x + q.ln());
                    }
                }
                let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                carried[t] = top + terms.iter().map(|x| (x - top).exp()).sum::<f64>().ln();
            }
            if !complete {
                continue;
            }
            let (ea, eb) = (
                seat_new.exact(&a, &unseen_new, &mut memo_new),
                seat_new.exact(&b, &unseen_new, &mut memo_new),
            );
            assert!(
                carried[0].is_finite() && carried[1].is_finite(),
                "position {}, seat {s}: no line arrived at a hand",
                p.id
            );
            assert!(
                ((carried[0] - carried[1]) - (ea - eb)).abs() < 1e-6,
                "position {}, seat {s}, {hidden} hidden: carried {:.6} and {:.6}, in full {ea:.6} and {eb:.6}",
                p.id,
                carried[0],
                carried[1]
            );
            if hidden == 0 {
                still += 1;
            } else {
                drawn += 1;
            }
        }
    }
    assert!(
        drawn >= 4 && still >= 4,
        "only {drawn} seats with a hidden draw and {still} without checked"
    );
}

#[test]
fn a_priced_draw_counts_a_line_as_a_blind_draw_does() {
    priced_draw_counts();
}

#[test]
fn a_priced_draw_counts_a_line_without_the_mark() {
    // The same with records that do not say how a discard was thrown.
    MARKS.with(|m| m.set(false));
    priced_draw_counts();
}

/// For a line that holds `h` before the steps `fresh` (the script from index
/// `first` on, with one hidden draw), the chance of each kind for that draw:
/// by the copies alone, and by the copies times the model's chance of what
/// the seat chose with the kind in hand before it drew again
/// (`Seat::adapt`). Worked out here a second time. `None`: the hand lacks a
/// tile of what the seat gives up before it draws again, so the step has no
/// kind to choose, or no kind is open.
fn kept_draw_chances(
    seat: &mut Seat,
    fresh: &[Op],
    first: usize,
    unseen: &TileCounts,
    h: &TileCounts,
) -> Option<([f64; NUM_KINDS], [f64; NUM_KINDS])> {
    let mut hand = *h;
    let mut at = None;
    for (j, op) in fresh.iter().enumerate() {
        match *op {
            Op::Draw {
                known: None, not, ..
            } => {
                at = Some((j, not));
                break;
            }
            Op::Draw { known: Some(x), .. } => hand.add(x),
            Op::Give(x) => {
                if hand[x] == 0 {
                    return None;
                }
                hand.remove(x);
            }
            _ => {}
        }
    }
    let (j, not) = at?;
    let mut need = [0u8; NUM_KINDS];
    for op in &fresh[j + 1..] {
        match *op {
            Op::Draw { .. } => break,
            Op::Give(x) => need[x.index() as usize] += 1,
            _ => {}
        }
    }
    if (0..NUM_KINDS).any(|k| need[k] > hand.0[k]) {
        return None;
    }
    // The copies open to the draw: hidden now and not in the hand, those the
    // seat gave up afterwards counted in.
    let skip = not.map(|x| x.index() as usize);
    let mut copies = [0.0f64; NUM_KINDS];
    for (k, c) in copies.iter_mut().enumerate() {
        let given = fresh[j + 1..]
            .iter()
            .filter(|op| matches!(op, Op::Give(x) if x.index() as usize == k))
            .count() as i32;
        if skip != Some(k) && hand.0[k] < 4 {
            *c = (unseen.0[k] as i32 + given - hand.0[k] as i32).max(0) as f64;
        }
    }
    let total: f64 = copies.iter().sum();
    if total == 0.0 {
        return None;
    }
    let mut price = [0.0f64; NUM_KINDS];
    for k in 0..NUM_KINDS {
        if copies[k] == 0.0 {
            continue;
        }
        let t = Tile::from_index(k as u8);
        let mut cur = hand;
        cur.add(t);
        let mut f = copies[k];
        for op in &fresh[j + 1..] {
            match *op {
                Op::Draw { .. } => break,
                Op::Turn { item, draw } => {
                    let drawn = (draw == Some(first + j)).then_some(t);
                    f *= seat.own_factor(item, &cur, drawn).exp();
                }
                Op::Give(x) => {
                    if cur[x] == 0 {
                        f = 0.0;
                        break;
                    }
                    cur.remove(x);
                }
                Op::Window { item } => f *= seat.window_factor(item, &cur).exp(),
            }
        }
        price[k] = f;
    }
    let sum: f64 = price.iter().sum();
    if sum == 0.0 {
        return None;
    }
    Some((copies.map(|c| c / total), price.map(|f| f / sum)))
}

fn priced_draw_counts() {
    // `Seat::adapt`: where a seat kept the tile it drew, the step draws the
    // kind by its copies times the model's chance of what the seat chose with
    // it in hand, and divides the line's count by the chance of the kind
    // drawn. So a line that took a kind counts, times that chance, what it
    // counts times the blind draw's chance in a step that draws by the copies
    // alone; the tests above tie that step to the whole weight of a hand.
    // Both chances are worked out here a second time. A kind the blind step
    // lets live has a price, and the priced step takes each kind as often as
    // its price says. Where no draw follows the hidden one, the price covers
    // every new choice, and no line ends after its draw.
    //
    // The step also says how many of its lines held the tile their seat threw
    // before they drew, and what share of the counts those lines have
    // (`PopStats::held`): that is counted here a second time from the lines
    // it returns.
    let m = model(7, 1.0);
    let (mut seats, mut same, mut often, mut mixed) = (0, 0, 0, 0);
    for p in (0u64..4000).filter_map(|h| draw_position(&m, 19, h, 30)) {
        if seats >= 8 && same >= 80 && often >= 4 && (mixed >= 3 || MARKS.with(|m| m.get())) {
            break;
        }
        if p.discards < 6 || p.discards > 24 {
            // Short hands: the test build is slow.
            continue;
        }
        let new = record(&p);
        let obs = new.observer;
        let cuts = earlier_choices(RuleSet::default(), &p.wall, &p.actions, obs);
        let Some(old) = cuts
            .iter()
            .rev()
            .find_map(|&c| Record::new(RuleSet::default(), &p.wall, &p.actions[..c]).ok())
        else {
            continue;
        };
        let old = if MARKS.with(|m| m.get()) {
            old
        } else {
            old.without_marks()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(p.id as u64);
        let (Ok(base_old), Ok(base_new)) = (Base::new(&old, &mut rng), Base::new(&new, &mut rng))
        else {
            continue;
        };
        let (unseen_old, unseen_new) = (unseen_now(&old), unseen_now(&new));
        for s in others(&new) {
            let (was, now) = (&base_old.scripts[s], &base_new.scripts[s]);
            if now.len() < was.len() || now[..was.len()] != was[..] {
                continue;
            }
            let fresh = &now[was.len()..];
            let hidden: Vec<usize> = (0..fresh.len())
                .filter(|&j| matches!(fresh[j], Op::Draw { known: None, .. }))
                .collect();
            if hidden.len() != 1 {
                continue;
            }
            let last = !fresh[hidden[0] + 1..]
                .iter()
                .any(|op| matches!(op, Op::Draw { .. }));
            let guide_old = Guide::from(HandDist::prior(&unseen_old, base_old.size[s]).unwrap());
            let guide = Guide::from(HandDist::prior(&unseen_new, base_new.size[s]).unwrap());
            let mut seat_old = Seat::new(&old, &m, &base_old, s);
            let Some((lines, _)) = seat_old.population(&guide_old, &unseen_old, &QUICK, &mut rng)
            else {
                continue;
            };
            let mut blind = Seat::new(&new, &m, &base_new, s);
            let mut priced = Seat::new(&new, &m, &base_new, s);
            priced.adapt = true;
            // What the seat gave up after the draw.
            let mut gave = TileCounts([0; NUM_KINDS]);
            for op in &fresh[hidden[0] + 1..] {
                if let Op::Give(x) = *op {
                    gave.add(x);
                }
            }
            if last && gave.total() > 0 {
                let all: Vec<Kept> = lines.iter().map(|l| Kept::new(l, 0.0)).collect();
                let whole = PopCfg {
                    n: all.len(),
                    replace: 0,
                    retime: 0,
                    ess: 0.0,
                    last: 0,
                    steps: 60,
                    swap: 0,
                };
                if let Some((out, w, st)) = blind.carry(
                    &all,
                    was,
                    &unseen_old,
                    &unseen_new,
                    &guide,
                    &whole,
                    &mut rng,
                ) {
                    let top = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let (mut held, mut sum, mut part) = (0, 0.0, 0.0);
                    for (l, &x) in out.iter().zip(&w) {
                        // The hand before the draw.
                        let mut h = l.hand;
                        for k in 0..NUM_KINDS {
                            h.0[k] += gave.0[k];
                        }
                        h.remove(l.draws[0].1);
                        sum += (x - top).exp();
                        if (0..NUM_KINDS).all(|k| gave.0[k] <= h.0[k]) {
                            held += 1;
                            part += (x - top).exp();
                        }
                    }
                    assert_eq!(
                        (st.thrown, st.held),
                        (out.len(), held),
                        "position {}, seat {s}: the lines that held the tile thrown",
                        p.id
                    );
                    assert!(
                        (st.held_weight - part / sum).abs() < 1e-9,
                        "position {}, seat {s}: their share {:.9}, counted {:.9}",
                        p.id,
                        st.held_weight,
                        part / sum
                    );
                    if held > 0 && held < out.len() {
                        mixed += 1;
                    }
                }
            }
            let mut hands: Vec<TileCounts> = Vec::new();
            let before = same;
            for line in &lines {
                if hands.len() >= 2 || hands.contains(&line.hand) {
                    continue;
                }
                let Some((qb, qa)) =
                    kept_draw_chances(&mut priced, fresh, was.len(), &unseen_new, &line.hand)
                else {
                    continue;
                };
                hands.push(line.hand);
                let kept = vec![Kept::new(line, 0.0); 64];
                let alone = PopCfg {
                    n: kept.len(),
                    replace: 0,
                    retime: 0,
                    ess: 0.0,
                    last: 0,
                    steps: 60,
                    swap: 0,
                };
                // How often the line took each kind in so many steps, and what
                // it counts with that kind.
                let mut tally = |seat: &mut Seat, rounds: usize| {
                    let mut times = [0usize; NUM_KINDS];
                    let mut count: [Option<f64>; NUM_KINDS] = [None; NUM_KINDS];
                    for _ in 0..rounds {
                        let Some((out, w, _)) = seat.carry(
                            &kept,
                            was,
                            &unseen_old,
                            &unseen_new,
                            &guide,
                            &alone,
                            &mut rng,
                        ) else {
                            continue;
                        };
                        for (l, &x) in out.iter().zip(&w) {
                            let k = l.draws[0].1.index() as usize;
                            times[k] += 1;
                            let y = *count[k].get_or_insert(x);
                            assert!(
                                (x - y).abs() < 1e-9,
                                "position {}, seat {s}: one step, two counts",
                                p.id
                            );
                        }
                    }
                    (times, count)
                };
                let (_, by_blind) = tally(&mut blind, 20);
                let (times, by_price) = tally(&mut priced, 40);
                let tries = 40 * kept.len();
                for k in 0..NUM_KINDS {
                    let Some(xb) = by_blind[k] else {
                        continue;
                    };
                    assert!(
                        qb[k] > 0.0 && qa[k] > 0.0,
                        "position {}, seat {s}, kind {k}: taken by the blind step, but not priced",
                        p.id
                    );
                    let Some(xa) = by_price[k] else {
                        // A kind priced low may not have come up.
                        assert!(
                            qa[k] < 0.02,
                            "position {}, seat {s}, kind {k}: priced at {:.4} and never taken",
                            p.id,
                            qa[k]
                        );
                        continue;
                    };
                    assert!(
                        ((xa + qa[k].ln()) - (xb + qb[k].ln())).abs() < 1e-9,
                        "position {}, seat {s}, kind {k}: {xa:.9} at {:.9} priced, {xb:.9} at {:.9} blind",
                        p.id,
                        qa[k],
                        qb[k]
                    );
                    same += 1;
                }
                let lived: usize = times.iter().sum();
                if last && lived > 0 {
                    assert_eq!(
                        lived, tries,
                        "position {}, seat {s}: a line ended after its priced draw",
                        p.id
                    );
                    for k in 0..NUM_KINDS {
                        let want = tries as f64 * qa[k];
                        let slack = 5.0 * (want * (1.0 - qa[k])).sqrt() + 2.0;
                        assert!(
                            (times[k] as f64 - want).abs() <= slack,
                            "position {}, seat {s}, kind {k}: taken {} times of {tries}, priced at {:.4}",
                            p.id,
                            times[k],
                            qa[k]
                        );
                    }
                    often += 1;
                }
            }
            if same > before {
                seats += 1;
            }
        }
    }
    assert!(
        seats >= 8 && same >= 80 && often >= 4,
        "only {seats} seats, {same} kinds and {often} tables of shares checked"
    );
    // With the mark a line that lacks the tile thrown from the hand ends, so
    // every line that lives held it.
    assert!(
        mixed >= 3 || MARKS.with(|m| m.get()),
        "only {mixed} steps with lines of both kinds"
    );
}

/// A copy of `m` whose odds come from the search crate's small pair that is
/// split by suit (`pair-tiny-suit.mjnn`), as `evkey seat_pair=` prices lines.
fn paired(m: &Model) -> Model {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../search/tests/data/pair-tiny-suit.mjnn");
    m.with_pair(PairNet::load(file).expect("the small pair"))
}

/// The three other seats' lines at one choice of a position's player, with
/// how much each line counts.
type SeatLines = (Vec<Line>, Vec<f64>);

/// One pass over the choices of a position's player, as `evkey cmd=carry`
/// steps through them: new lines at the first choice, carried lines at each
/// later one. Returns every seat's lines at every choice, the network calls
/// made and how many of them took a shortcut. `None` if a seat's lines died.
fn carried_pass(
    p: &Position,
    m: &Model,
    cfg: &PopCfg,
    adapt: bool,
) -> Option<(Vec<SeatLines>, usize, usize)> {
    let obs = record(p).observer;
    let mut cuts = earlier_choices(RuleSet::default(), &p.wall, &p.actions, obs);
    cuts.push(p.actions.len());
    let mut rng = ChaCha8Rng::seed_from_u64(900 + p.id as u64);
    let mut kept: [Option<(Vec<Kept>, Vec<Op>)>; 3] = [None, None, None];
    let mut factors: [Factors; 3] = Default::default();
    let mut was_unseen = TileCounts([0; NUM_KINDS]);
    let (mut out, mut evals, mut shortcuts) = (Vec::new(), 0, 0);
    for &upto in &cuts {
        let Ok(rec) = Record::new(RuleSet::default(), &p.wall, &p.actions[..upto]) else {
            continue;
        };
        let rec = if MARKS.with(|m| m.get()) {
            rec
        } else {
            rec.without_marks()
        };
        let Ok(base) = Base::new(&rec, &mut rng) else {
            continue;
        };
        let unseen = unseen_now(&rec);
        for (r, s) in others(&rec).into_iter().enumerate() {
            let guide = Guide::from(HandDist::prior(&unseen, base.size[s])?);
            let mut seat = Seat::with_factors(&rec, m, &base, s, std::mem::take(&mut factors[r]));
            seat.adapt = adapt;
            let got = kept[r].as_ref().and_then(|(k, old)| {
                seat.carry(k, old, &was_unseen, &unseen, &guide, cfg, &mut rng)
            });
            let (lines, lw) = match got {
                Some((l, w, _)) => (l, w),
                None => {
                    let (l, _) = seat.population(&guide, &unseen, cfg, &mut rng)?;
                    let w = vec![0.0; l.len()];
                    (l, w)
                }
            };
            kept[r] = Some((
                lines
                    .iter()
                    .zip(&lw)
                    .map(|(l, &w)| Kept::new(l, w))
                    .collect(),
                base.scripts[s].clone(),
            ));
            evals += seat.stats.evals;
            shortcuts += seat.stats.shortcuts;
            factors[r] = seat.into_factors();
            out.push((lines, lw));
        }
        was_unseen = unseen;
    }
    Some((out, evals, shortcuts))
}

#[test]
fn the_lean_way_draws_the_same_lines() {
    // A pair that prices the lean way (plan 2026-11-16 Task 91) gives the
    // same odds bit for bit, and a guessed hand's legal moves taken from its
    // tile counts are the state's. So the same seed draws the same lines at
    // every level, from one choice of the player to the next, with the mark
    // and without it. The last model also checks every shortcut against the
    // state it stands for (`Model::with_checked_shortcuts`).
    let m = model(6, 1.2);
    let levels = [
        paired(&m),
        paired(&m).with_lean(1),
        paired(&m).with_lean(2),
        paired(&m).with_lean(2).with_checked_shortcuts(),
    ];
    assert!(levels[1].lean() && levels[2].fast() && levels[3].checks());
    let cfg = PopCfg { n: 8, ..QUICK };
    let (mut passes, mut taken) = (0, 0);
    for marks in [false, true] {
        MARKS.with(|x| x.set(marks));
        let mut done = 0;
        // (dealt one at a time: a hand of the tiny model takes a while)
        for p in (0..60).filter_map(|h| draw_position(&m, 16, h, 30)) {
            if done >= 2 {
                break;
            }
            if p.discards < 8 || p.discards > 16 {
                // Short hands: the test build is slow.
                continue;
            }
            let adapt = done % 2 == 1;
            let Some((plain, calls, none)) = carried_pass(&p, &levels[0], &cfg, adapt) else {
                continue;
            };
            assert_eq!(none, 0, "the plain way takes no shortcut");
            for (level, lean) in levels.iter().enumerate().skip(1) {
                let (got, evals, shortcuts) =
                    carried_pass(&p, lean, &cfg, adapt).expect("the same lines live");
                assert_eq!(evals, calls, "position {}, level {level}", p.id);
                assert_eq!(shortcuts > 0, lean.fast(), "position {}", p.id);
                if level == 3 {
                    taken += shortcuts;
                }
                assert_eq!(got.len(), plain.len());
                for ((a, aw), (b, bw)) in plain.iter().zip(&got) {
                    assert_eq!(a.len(), b.len());
                    for (x, y) in a.iter().zip(b) {
                        assert_eq!(x.hand, y.hand, "position {}, level {level}", p.id);
                        assert_eq!(x.draws, y.draws);
                        assert_eq!(x.deal, y.deal);
                        for (u, v) in [
                            (x.log_like, y.log_like),
                            (x.log_prop, y.log_prop),
                            (x.log_mult, y.log_mult),
                        ] {
                            assert_eq!(u.to_bits(), v.to_bits(), "position {}", p.id);
                        }
                    }
                    let bits = |w: &[f64]| w.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(aw), bits(bw), "position {}, level {level}", p.id);
                }
            }
            done += 1;
            passes += 1;
        }
        assert!(done >= 2, "only {done} positions with marks {marks}");
    }
    assert!(
        passes >= 4 && taken > 100,
        "{passes} passes, {taken} shortcuts"
    );
}
