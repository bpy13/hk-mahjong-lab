//! The layout weight and the Metropolis walk of the range-EV check
//! (`docs/study-results/2026-12-12-ev-accuracy.md` §4).
//!
//! The tests run on a small random policy network built in memory, so they need
//! no model file. The full-size checks on the real network are the `validate`
//! runs reported in the study.

use mahjong_evcheck::playout::play_move;
use mahjong_evcheck::positions::{draw_position, hand_wall, Position};
use mahjong_evcheck::record::{Cache, Outcome};
use mahjong_evcheck::walk::{Target, Walk};
use mahjong_evcheck::{record_walk, Model, Record};
use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, Event, RuleSet, State, NUM_ACTION_CODES};
use mahjong_search::features::STATE_LEN;
use mahjong_search::Mlp;
use mahjong_tiles::Tile;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::sync::Arc;

/// A small random policy network (MJNN v1: one hidden layer). `sharp` scales
/// the output layer: larger makes the policy more peaked.
fn model(seed: u64, sharp: f32) -> Model {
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

/// Self-play positions of `m`: turn and call decisions at several stages.
fn positions(m: &Model, seed: u64, n: usize, call_percent: u64) -> Vec<Position> {
    (0u64..)
        .filter_map(|h| draw_position(m, seed, h, call_percent))
        .take(n)
        .collect()
}

fn record(p: &Position) -> Record {
    Record::new(RuleSet::default(), &p.wall, &p.actions).expect("a record")
}

#[test]
fn the_real_wall_replays_to_the_recorded_history() {
    // §4 check (a): the real wall has a finite weight and its replay reproduces
    // every public event and every hand.
    let m = model(1, 0.8);
    let ps = positions(&m, 11, 40, 40);
    assert!(ps.iter().any(|p| p.call) && ps.iter().any(|p| !p.call));
    for p in &ps {
        let rec = record(p);
        assert_eq!(rec.observer, p.seat);
        let mut pending = Vec::new();
        let (state, known) = rec
            .replay(&p.wall, &Cache::new(), &mut pending)
            .expect("the real wall is consistent");
        assert_eq!(known, 0.0, "an empty cache knows nothing");
        assert_eq!(state.events(), &rec.events[..]);
        for seat in 0..4 {
            assert_eq!(state.hand(seat), rec.state.hand(seat), "seat {seat}");
            assert_eq!(&state.melds(seat)[..], &rec.state.melds(seat)[..]);
        }
        assert_eq!(state.wall(), rec.state.wall());
        let w = rec.log_weight(&m, &p.wall).expect("positive weight");
        assert!(w.is_finite() && w <= 1e-9, "log weight {w}");
        // Every position is one of: the observer's, pinned, hidden-drawn, undrawn.
        let free = rec.hidden_drawn.len() + rec.undrawn.len();
        assert_eq!(free + rec.pinned.iter().filter(|&&x| x).count(), 144);
        assert_eq!(rec.undrawn.len(), rec.state.wall_remaining());
    }
}

#[test]
fn a_layout_that_contradicts_the_history_has_no_weight() {
    // §4 check (b).
    let m = model(2, 0.8);
    let mut tried = [0usize; 3];
    for p in positions(&m, 12, 30, 20) {
        let rec = record(&p);
        // 1. A tile the observer holds cannot be elsewhere.
        let own =
            (0..144).find(|&i| rec.owner[i] == Some(rec.observer as u8) && !p.wall[i].is_bonus());
        let other = rec
            .undrawn
            .iter()
            .copied()
            .find(|&j| !p.wall[j].is_bonus() && own.is_some_and(|i| p.wall[i] != p.wall[j]));
        if let (Some(i), Some(j)) = (own, other) {
            let mut w = p.wall.clone();
            w.swap(i, j);
            assert!(rec.log_weight(&m, &w).is_none(), "observer's tile moved");
            tried[0] += 1;
        }
        // 2. A bonus tile cannot have been drawn into a hand unseen.
        let bonus = rec.undrawn.iter().copied().find(|&j| p.wall[j].is_bonus());
        if let (Some(&i), Some(j)) = (rec.hidden_drawn.first(), bonus) {
            let mut w = p.wall.clone();
            w.swap(i, j);
            assert!(rec.log_weight(&m, &w).is_none(), "a hidden bonus tile");
            tried[1] += 1;
        }
        // 3. A seat cannot have thrown from its hand a tile it never held: take
        //    away the only copy an opponent held of a kind it later discarded.
        for e in &rec.events {
            let Event::Discard {
                seat,
                tile,
                from_hand: true,
            } = *e
            else {
                continue;
            };
            if seat as usize == rec.observer {
                continue;
            }
            let held: Vec<usize> = (0..144)
                .filter(|&i| rec.owner[i] == Some(seat) && p.wall[i] == tile)
                .collect();
            let swap = rec
                .undrawn
                .iter()
                .copied()
                .find(|&j| !p.wall[j].is_bonus() && p.wall[j] != tile);
            if let ([i], Some(j)) = (&held[..], swap) {
                if rec.pinned[*i] {
                    continue;
                }
                let mut w = p.wall.clone();
                w.swap(*i, j);
                assert!(
                    rec.log_weight(&m, &w).is_none(),
                    "discard of a tile never held"
                );
                tried[2] += 1;
                break;
            }
        }
    }
    assert!(tried.iter().all(|&n| n >= 5), "cases tried: {tried:?}");
}

/// The chance that the three other seats, playing the model from state `s`,
/// bring the observer to the recorded decision having seen exactly the recorded
/// events, when the observer repeats its own recorded actions `own[next..]`.
/// Computed the long way: every action of every other seat is tried, with its
/// probability, and a branch dies as soon as the events differ from the record.
fn chance(rec: &Record, own: &[Action], next: usize, s: &State, m: &Model) -> f64 {
    let n = s.events().len();
    if n > rec.events.len() || s.events() != &rec.events[..n] {
        return 0.0;
    }
    let Some(p) = s.current_player() else {
        return 0.0;
    };
    let legal = s.legal_actions_vec();
    if p == rec.observer {
        if next == own.len() {
            return (n == rec.events.len() && legal == rec.legal) as u8 as f64;
        }
        if !legal.contains(&own[next]) {
            return 0.0;
        }
        let mut t = s.clone();
        t.apply(own[next]);
        return chance(rec, own, next + 1, &t, m);
    }
    let lp = m.log_probs(s, &legal);
    let mut total = 0.0;
    for (&a, l) in legal.iter().zip(lp) {
        if l > f64::NEG_INFINITY {
            let mut t = s.clone();
            t.apply(a);
            total += l.exp() * chance(rec, own, next, &t, m);
        }
    }
    total
}

#[test]
fn the_weight_is_the_chance_of_the_public_history() {
    // The weight of a wall is the probability that the three other seats,
    // playing the model, produce exactly what the observer saw (hidden passes
    // and overridden declarations included). Checked against the long way
    // round on the real wall and on walls with hidden tiles moved.
    let m = model(3, 2.5);
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let (mut checked, mut moved, mut window_factors, mut calls) = (0, 0, 0, 0);
    for p in positions(&m, 77, 14, 40) {
        let rec = record(&p);
        // The observer's own actions, in order.
        let mut own = Vec::new();
        let mut t = State::from_wall(RuleSet::default(), p.wall.clone());
        for &a in &p.actions {
            if t.current_player() == Some(rec.observer) {
                own.push(a);
            }
            t.apply(a);
        }
        // The real wall, and up to two with hidden tiles exchanged (if consistent).
        let mut walls = vec![p.wall.clone()];
        for _ in 0..60 {
            if walls.len() == 3 || rec.hidden_drawn.is_empty() || rec.undrawn.is_empty() {
                break;
            }
            let i = rec.hidden_drawn[rng.gen_range(0..rec.hidden_drawn.len())];
            let j = rec.undrawn[rng.gen_range(0..rec.undrawn.len())];
            let mut w = p.wall.clone();
            w.swap(i, j);
            if w[i] != w[j] && rec.state_in(&w).is_some() {
                walls.push(w);
                moved += 1;
            }
        }
        for w in &walls {
            let start = State::from_wall(RuleSet::default(), w.clone());
            let long_way = chance(&rec, &own, 0, &start, &m);
            let weight = rec.log_weight(&m, w).map_or(0.0, f64::exp);
            assert!(
                (long_way - weight).abs() <= 1e-9 * weight.max(1e-300) + 1e-300,
                "hand {}: weight {weight:e}, the long way {long_way:e}",
                p.hand
            );
            assert!(weight > 0.0);
            checked += 1;
            let mut pending = Vec::new();
            rec.replay(w, &Cache::new(), &mut pending);
            window_factors += pending.iter().filter(|x| x.key.slot % 8 >= 4).count();
        }
        calls += p.call as usize;
    }
    assert!(
        checked >= 20 && moved >= 5,
        "{checked} walls checked, {moved} moved"
    );
    assert!(window_factors > 0, "no claim-window factor was exercised");
    assert!(calls > 0, "no call decision was checked");
}

#[test]
fn records_know_how_windows_ended() {
    // A pung or chow on record is the outcome of its window; a window nobody
    // used leaves `Nobody`.
    let m = model(4, 0.8);
    let mut claims = 0;
    for p in positions(&m, 13, 40, 30) {
        let rec = record(&p);
        let melds: usize = rec
            .events
            .iter()
            .filter(|e| matches!(e, Event::Claim { .. }))
            .count();
        let outcomes = rec
            .items
            .iter()
            .filter(|it| matches!(it.outcome, Outcome::Claim { .. }))
            .count();
        assert_eq!(melds, outcomes);
        claims += melds;
        assert_eq!(rec.items.last().is_some_and(|it| it.open), p.call);
    }
    assert!(claims > 0);
}

#[test]
fn the_cache_and_the_early_refusal_do_not_change_the_walk() {
    let m = model(5, 1.5);
    for p in positions(&m, 14, 3, 30) {
        let rec = record(&p);
        let mut early = record_walk(&rec, &m);
        let mut full = record_walk(&rec, &m);
        full.target.early = false;
        let mut r1 = ChaCha8Rng::seed_from_u64(9);
        let mut r2 = ChaCha8Rng::seed_from_u64(9);
        for round in 0..6 {
            early.steps(30, &mut r1);
            full.steps(30, &mut r2);
            if round % 2 == 1 {
                early.reshuffle(&mut r1);
                full.reshuffle(&mut r2);
            }
            assert_eq!(early.wall, full.wall, "the same walk");
            let direct = rec
                .log_weight(&m, &early.wall)
                .expect("a kept layout has weight");
            assert!(
                (early.logw - direct).abs() < 1e-9,
                "{} vs {direct}",
                early.logw
            );
            assert!((full.logw - direct).abs() < 1e-9);
        }
        assert_eq!(early.stats.accepted, full.stats.accepted);
        assert!(early.target.evals <= full.target.evals);
        assert!(early.stats.accepted > 0, "the walk moved");
        // The kept layout still replays to the observer's decision.
        let state = rec.state_in(&early.wall).unwrap();
        assert_eq!(state.hand(rec.observer), rec.state.hand(rec.observer));
        assert_eq!(state.events(), &rec.events[..]);
        // And every legal move can be played out in it.
        for &mv in &rec.legal {
            let pts = play_move(&state, rec.observer, mv, &m, 3).expect("legal");
            assert!(pts.abs() <= 768);
        }
    }
}

/// A toy target: the weight depends on the tiles in the first two positions.
struct Toy {
    a: Tile,
    c: Tile,
}

impl Toy {
    fn log_w(&self, wall: &[Tile]) -> f64 {
        let hand = &wall[..2];
        let n_a = hand.iter().filter(|&&t| t == self.a).count() as f64;
        let n_c = hand.iter().filter(|&&t| t == self.c).count() as f64;
        n_a * 3f64.ln() + n_c * 0.5f64.ln()
    }
}

impl Target for Toy {
    fn accept(&mut self, wall: &[Tile], threshold: f64) -> Option<f64> {
        let w = self.log_w(wall);
        (w >= threshold).then_some(w)
    }
    fn consistent(&mut self, _wall: &[Tile]) -> bool {
        true
    }
}

#[test]
fn the_walk_keeps_a_known_distribution() {
    // Detailed balance, checked against a target small enough to write down:
    // six tiles (a a b b c d), a "hand" of the first two positions, weight
    // 3^(a's in hand) x 0.5^(c's in hand). The share of time the walk spends on
    // each hand must equal weight x number of ways, with and without the
    // reshuffle of the rest and at a tempered exponent (re-weighted).
    let t = |i: u8| Tile::from_index(i);
    let (a, b, c, d) = (t(0), t(1), t(2), t(3));
    let start = vec![a, b, a, b, c, d];
    // Exact: unordered hands with multiplicity (ways to choose the copies) x weight.
    let hands: [([Tile; 2], f64); 9] = [
        ([a, a], 1.0 * 9.0),
        ([a, b], 4.0 * 3.0),
        ([a, c], 2.0 * 1.5),
        ([a, d], 2.0 * 3.0),
        ([b, b], 1.0),
        ([b, c], 2.0 * 0.5),
        ([b, d], 2.0),
        ([c, d], 0.5),
        ([d, d], 0.0),
    ];
    let total: f64 = hands.iter().map(|h| h.1).sum();
    for (beta, reshuffle) in [(1.0, false), (1.0, true), (0.3, true)] {
        let toy = Toy { a, c };
        let mut walk = Walk::new(
            toy,
            start.clone(),
            vec![0, 1],
            vec![0, 1, 2, 3, 4, 5],
            vec![2, 3, 4, 5],
            vec![0; 6],
        );
        walk.set_beta(beta);
        let mut rng = ChaCha8Rng::seed_from_u64(21);
        let mut time: HashMap<[Tile; 2], f64> = HashMap::new();
        let mut sum = 0.0;
        for step in 0..400_000 {
            walk.step(&mut rng);
            if reshuffle && step % 7 == 0 {
                walk.reshuffle(&mut rng);
            }
            let mut h = [walk.wall[0], walk.wall[1]];
            h.sort();
            // The importance weight of a tempered sample: w^(1 - beta).
            let iw = ((1.0 - beta) * walk.logw).exp();
            *time.entry(h).or_default() += iw;
            sum += iw;
        }
        for (h, w) in hands {
            let got = time.get(&h).copied().unwrap_or(0.0) / sum;
            let want = w / total;
            assert!(
                (got - want).abs() < 0.006,
                "beta {beta}, reshuffle {reshuffle}, hand {h:?}: {got:.4} vs {want:.4}"
            );
        }
        assert!(walk.stats.noops > 0 && walk.stats.accepted > 0);
        assert_eq!(walk.stats.steps, 400_000);
    }
}

#[test]
fn before_any_discard_every_hidden_tile_is_equally_likely_anywhere() {
    // At the dealer's first decision nobody else has acted: the posterior is
    // uniform, so a hidden playing tile sits in a given opponent's 13 tiles
    // with chance 13 / (hidden playing tiles). The walk must give that.
    let m = model(6, 1.5);
    let mut done = 0;
    for hand in 0u64..40 {
        if done == 2 {
            break;
        }
        let wall = hand_wall(31, hand);
        let s = State::from_wall(RuleSet::default(), wall.clone());
        if s.current_player() != Some(0) || s.phase_name() != "turn" {
            continue;
        }
        let rec = Record::new(RuleSet::default(), &wall, &[]).unwrap();
        let mut walk = record_walk(&rec, &m);
        let mut rng = ChaCha8Rng::seed_from_u64(hand);
        let hidden_playing = rec
            .hidden_drawn
            .iter()
            .chain(&rec.undrawn)
            .filter(|&&i| !wall[i].is_bonus())
            .count() as f64;
        // Follow the four tiles of the first hidden-drawn positions.
        let kinds: Vec<Tile> = rec.hidden_drawn.iter().take(4).map(|&i| wall[i]).collect();
        let unseen = rec.state.unseen(0);
        let samples = 800;
        let mut held = vec![0.0f64; kinds.len()];
        for _ in 0..samples {
            walk.steps(100, &mut rng);
            walk.reshuffle(&mut rng);
            let st = rec.state_in(&walk.wall).unwrap();
            for (k, &t) in kinds.iter().enumerate() {
                held[k] += st.hand(1)[t] as f64;
            }
        }
        assert_eq!(walk.target.evals, 0, "no factor: nobody has acted");
        assert_eq!(
            walk.stats.accepted, walk.stats.weighed,
            "every swap is accepted"
        );
        for (k, &t) in kinds.iter().enumerate() {
            let want = 13.0 * unseen[t] as f64 / hidden_playing;
            let got = held[k] / samples as f64;
            assert!(
                (got - want).abs() < 0.08,
                "hand {hand}, {t:?}: mean count {got:.3} vs {want:.3}"
            );
        }
        done += 1;
    }
    assert_eq!(done, 2);
}

#[test]
fn the_real_layout_ranks_like_one_of_the_walks_samples() {
    // §4 check (c) in small: on fresh self-play the real wall is a draw from
    // the posterior, so its log weight should fall anywhere among the log
    // weights of the walk's samples. The mean rank over positions is near 1/2.
    let m = model(7, 2.0);
    let ps = positions(&m, 15, 12, 20);
    let mut ranks = Vec::new();
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    for p in &ps {
        let rec = record(p);
        let truth = rec.log_weight(&m, &p.wall).unwrap();
        let mut walk = record_walk(&rec, &m);
        walk.steps(60, &mut rng);
        let mut below = 0.0;
        let n = 6;
        for _ in 0..n {
            walk.steps(30, &mut rng);
            below += if walk.logw < truth - 1e-12 {
                1.0
            } else if (walk.logw - truth).abs() <= 1e-12 {
                rng.gen::<f64>()
            } else {
                0.0
            };
        }
        ranks.push(below / n as f64);
    }
    let mean = ranks.iter().sum::<f64>() / ranks.len() as f64;
    // 12 positions and short walks (the test build is slow): the standard error of
    // the mean rank is about 0.09. The full-size check is the study's `validate` run.
    assert!((mean - 0.5).abs() < 0.3, "mean rank {mean:.3}");
}

#[test]
fn the_models_probabilities_are_its_sampling_frequencies() {
    let m = model(8, 1.5);
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    let s = State::from_wall(RuleSet::default(), hand_wall(5, 1));
    let legal = s.legal_actions_vec();
    assert!(legal.len() > 3);
    let lp = m.log_probs(&s, &legal);
    assert!((lp.iter().map(|l| l.exp()).sum::<f64>() - 1.0).abs() < 1e-9);
    let n = 3_000;
    let mut count = vec![0usize; legal.len()];
    for _ in 0..n {
        let a = m.agent().choose(&s, &legal, &mut rng);
        count[legal.iter().position(|&x| x == a).unwrap()] += 1;
    }
    for (c, l) in count.iter().zip(&lp) {
        let p = l.exp();
        let se = (p * (1.0 - p) / n as f64).sqrt();
        assert!((*c as f64 / n as f64 - p).abs() < 4.5 * se + 1e-4);
    }
    // `choose_at` is the agent's rule with the uniform number handed in.
    let mut r1 = ChaCha8Rng::seed_from_u64(4);
    let mut r2 = ChaCha8Rng::seed_from_u64(4);
    for _ in 0..200 {
        let a = m.agent().choose(&s, &legal, &mut r1);
        assert_eq!(m.choose_at(&s, &legal, r2.gen::<f64>()), a);
    }
}

#[test]
fn paired_playouts_share_their_random_numbers() {
    let m = model(10, 1.5);
    let p = positions(&m, 17, 1, 0).remove(0);
    let rec = record(&p);
    // A play-out is a function of the state, the move and the seed alone, so two
    // moves on one seed meet the same numbers seat by seat.
    for &mv in rec.legal.iter().take(3) {
        let once: Vec<i32> = (0..12)
            .map(|k| play_move(&rec.state, rec.observer, mv, &m, k).unwrap())
            .collect();
        let again: Vec<i32> = (0..12)
            .map(|k| play_move(&rec.state, rec.observer, mv, &m, k).unwrap())
            .collect();
        assert_eq!(once, again);
    }
    // An illegal first move is refused.
    assert!(play_move(&rec.state, rec.observer, Action::Win, &m, 0).is_none());
}

#[test]
fn positions_round_trip_and_follow_their_rule() {
    let m = model(9, 0.8);
    for p in positions(&m, 16, 20, 30) {
        let back = Position::from_json(&p.to_json()).unwrap();
        assert_eq!(back, p);
        let rec = record(&p);
        assert!(rec.legal.len() > 1);
        assert_eq!(rec.state.current_player(), Some(p.seat));
        let discards = rec
            .events
            .iter()
            .filter(|e| matches!(e, Event::Discard { .. }))
            .count();
        assert_eq!(discards, p.discards);
    }
    // The same seed gives the same position.
    assert_eq!(draw_position(&m, 16, 3, 30), draw_position(&m, 16, 3, 30));
}

#[test]
fn the_look_ahead_player_is_the_model_until_it_looks() {
    use mahjong_evcheck::playout::{play_move_ahead, Ahead};
    let m = model(10, 1.5);
    let p = positions(&m, 17, 1, 0).remove(0);
    let rec = record(&p);
    let none = Ahead {
        samples: 2,
        depth: None,
        looks: 0,
    };
    let two = Ahead {
        samples: 2,
        depth: None,
        looks: 2,
    };
    let mut looked = 0;
    for &mv in rec.legal.iter().take(3) {
        for k in 0..4 {
            // Without a look the play-out is the old one, point for point.
            let plain = play_move(&rec.state, rec.observer, mv, &m, k).unwrap();
            let run = play_move_ahead(&rec.state, rec.observer, mv, &m, k, &none).unwrap();
            assert_eq!((run.points, run.looks, run.changed), (plain, 0, 0));
            // With looks it is repeatable and ends in a real result.
            let a = play_move_ahead(&rec.state, rec.observer, mv, &m, k, &two).unwrap();
            let b = play_move_ahead(&rec.state, rec.observer, mv, &m, k, &two).unwrap();
            assert_eq!(a, b);
            assert!(a.looks <= 2 && a.changed <= a.looks);
            assert!(a.points.abs() <= 768);
            looked += a.looks;
        }
    }
    assert!(looked > 0, "the observer chose again in some play-out");
    // An illegal first move is refused.
    assert!(play_move_ahead(&rec.state, rec.observer, Action::Win, &m, 0, &two).is_none());
}

#[test]
fn a_plan_fixes_one_later_move_and_nothing_else() {
    use mahjong_evcheck::playout::play_move_then;
    let m = model(10, 1.5);
    let p = positions(&m, 17, 1, 0).remove(0);
    let rec = record(&p);
    let obs = rec.observer;
    let mut played = 0;
    for &mv in rec.legal.iter().take(3) {
        for k in 0..6 {
            // Without a plan the play-out is the old one, point for point.
            let plain = play_move(&rec.state, obs, mv, &m, k).unwrap();
            assert_eq!(
                play_move_then(&rec.state, obs, mv, None, &m, k),
                Some((plain, false))
            );
            // With a plan it is repeatable and ends in a real result.
            let discards = rec.legal.iter().filter(|a| matches!(a, Action::Discard(_)));
            for &then in discards.take(4) {
                let a = play_move_then(&rec.state, obs, mv, Some(then), &m, k).unwrap();
                let b = play_move_then(&rec.state, obs, mv, Some(then), &m, k).unwrap();
                assert_eq!(a, b);
                assert!(a.0.abs() <= 768);
                played += usize::from(a.1);
            }
        }
    }
    assert!(played > 0, "some plan's second move was played");
    // An illegal first move is refused.
    assert!(play_move_then(&rec.state, obs, Action::Win, None, &m, 0).is_none());
}

/// A plan of several steps: the steps the model is left to choose change
/// nothing, and the named tiles leave the hand in the plan's order.
#[test]
fn a_longer_plan_takes_its_steps_in_order() {
    use mahjong_evcheck::playout::{plan_discards, play_move_plan, play_move_then};
    let m = model(10, 1.5);
    let p = positions(&m, 17, 1, 0).remove(0);
    let rec = record(&p);
    let obs = rec.observer;
    let discards: Vec<Action> = rec
        .legal
        .iter()
        .copied()
        .filter(|a| matches!(a, Action::Discard(_)))
        .collect();
    assert!(discards.len() >= 3, "a hand with three kinds to throw");
    let (mv, x, y) = (discards[0], discards[1], discards[2]);
    let (Action::Discard(tx), Action::Discard(ty)) = (x, y) else {
        unreachable!()
    };
    let (mut both, mut left, mut waited) = (0, 0, 0);
    for k in 0..24 {
        let plain = play_move(&rec.state, obs, mv, &m, k).unwrap();
        // No step, or steps left to the model: the old play-out, point for point.
        assert_eq!(
            play_move_plan(&rec.state, obs, mv, &[], &m, k).unwrap().0,
            plain
        );
        let free = play_move_plan(&rec.state, obs, mv, &[None, None], &m, k).unwrap();
        assert_eq!(free.0, plain);
        left += free.1;
        // One named step is the two-move plan; a free step after it changes nothing.
        let one = play_move_then(&rec.state, obs, mv, Some(x), &m, k).unwrap();
        let same = play_move_plan(&rec.state, obs, mv, &[Some(x)], &m, k).unwrap();
        assert_eq!((same.0, same.1 == 1), one);
        let then_free = play_move_plan(&rec.state, obs, mv, &[Some(x), None], &m, k).unwrap();
        assert_eq!(then_free.0, one.0);
        // Two named steps: x leaves the hand before y, right after the first move.
        let plan = [Some(x), Some(y)];
        let (points, done) = play_move_plan(&rec.state, obs, mv, &plan, &m, k).unwrap();
        assert_eq!(
            play_move_plan(&rec.state, obs, mv, &plan, &m, k),
            Some((points, done))
        );
        let thrown = plan_discards(&rec.state, obs, mv, &plan, &m, k).unwrap();
        if done == 2 {
            both += 1;
            assert_eq!(thrown[1], tx, "the first step is the seat's next discard");
            let at = thrown.iter().skip(2).position(|&t| t == ty);
            assert!(at.is_some(), "the second step is thrown after the first");
        }
        // A free step first: the named tile waits for the discard after the model's own.
        let late = [None, Some(y)];
        let (_, done) = play_move_plan(&rec.state, obs, mv, &late, &m, k).unwrap();
        let thrown = plan_discards(&rec.state, obs, mv, &late, &m, k).unwrap();
        if done == 2 && thrown[1] != ty {
            waited += 1;
            assert_eq!(
                thrown[2], ty,
                "the named tile is the discard after the free one"
            );
        }
    }
    assert!(both > 0, "some plan took both its steps");
    assert!(left > 0, "some free steps were counted");
    assert!(waited > 0, "some named tile waited for the free step");
}

/// The top-choice later player: the observer's free later choices are the
/// model's top choice, the other seats' are the sampled ones on their own
/// numbers, and without it the play-out is the old one.
#[test]
fn the_top_choice_player_takes_the_models_top_move() {
    use mahjong_evcheck::keyed;
    use mahjong_evcheck::playout::{play_move_plan, play_move_plan_with, Later};
    let m = model(10, 1.5);
    let p = positions(&m, 17, 1, 0).remove(0);
    let rec = record(&p);
    let obs = rec.observer;
    // The top choice is the move the model gives the most.
    let lp = m.log_probs(&rec.state, &rec.legal);
    let most = (0..lp.len()).fold(0, |b, i| if lp[i] > lp[b] { i } else { b });
    assert_eq!(m.top_at(&rec.state, &rec.legal), rec.legal[most]);
    let mut differ = 0;
    for &mv in rec.legal.iter().take(3) {
        for k in 0..8 {
            let plain = play_move(&rec.state, obs, mv, &m, k).unwrap();
            // Sampled is the old play-out, point for point.
            assert_eq!(
                play_move_plan_with(&rec.state, obs, mv, &[], Later::Sampled, &m, k),
                play_move_plan(&rec.state, obs, mv, &[], &m, k)
            );
            // Top, played out by hand.
            let mut s = rec.state.clone();
            let mut legal = Vec::new();
            let mut first = true;
            let mut choices = [0u64; 4];
            while let Some(seat) = s.current_player() {
                s.legal_actions(&mut legal);
                let a = if first && seat == obs {
                    first = false;
                    mv
                } else if legal.len() == 1 {
                    legal[0]
                } else {
                    let bits = keyed(k, seat as u64, choices[seat], 31);
                    choices[seat] += 1;
                    if seat == obs {
                        m.top_at(&s, &legal)
                    } else {
                        m.choose_at(&s, &legal, (bits >> 11) as f64 / (1u64 << 53) as f64)
                    }
                };
                s.apply(a);
            }
            let by_hand = s.result().expect("the hand is over").deltas[obs];
            let top = play_move_plan_with(&rec.state, obs, mv, &[], Later::Top, &m, k).unwrap();
            assert_eq!(top.0, by_hand);
            differ += usize::from(top.0 != plain);
        }
    }
    assert!(
        differ > 0,
        "the top choice and the sampled one part in some play-out"
    );
}
