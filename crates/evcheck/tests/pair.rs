//! A model whose odds come from a network in two parts (plan 2026-11-16
//! Task 83): the pair prices, the network plays, and the pair's public part
//! runs once for a seen choice. A pair split by suit that reads the raw planes
//! only can price the lean way too (plan Task 91): the same odds, bit for bit,
//! from the guessed hand's tile counts.
//!
//! The files are the search crate's test data: small pairs with random
//! weights (`pair-tiny-all.mjnn`, and `pair-tiny-suit.mjnn`, which is split by
//! suit: plan Task 84) and a small network that plays (`ev-tiny-net.mjnn`).

use mahjong_evcheck::Model;
use mahjong_games::Game;
use mahjong_hk::{Action, RuleSet, State};
use mahjong_search::{Mlp, PairNet};
use mahjong_tiles::Tile;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../search/tests/data")
        .join(name)
}

fn pair() -> PairNet {
    PairNet::load(data("pair-tiny-all.mjnn")).unwrap()
}

/// The log of the softmax of `scores`, as the model takes it.
fn log_odds(scores: &[f32]) -> Vec<f64> {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let total: f64 = scores.iter().map(|&x| (x as f64 - top).exp()).sum();
    scores
        .iter()
        .map(|&x| (x as f64 - top) - total.ln())
        .collect()
}

fn needs_no_network(legal: &[Action]) -> bool {
    legal.len() == 1
        || legal
            .iter()
            .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
}

#[test]
fn the_pair_prices_and_the_network_plays() {
    let net = Arc::new(Mlp::load(data("ev-tiny-net.mjnn")).unwrap());
    let model = Model::new(net);
    let alone = pair();
    let seat = model.with_pair(pair());
    assert_eq!(model.pair_counts(), None);
    assert_eq!(seat.pair_counts(), Some((0, 0)));
    // The pair is not split by suit, so no suit's work is counted.
    assert_eq!(seat.pair_suit_runs(), None);

    let mut rng = ChaCha8Rng::seed_from_u64(83);
    let mut s = State::new_deal(RuleSet::default(), &mut rng);
    let mut asked: Vec<(State, Vec<Action>)> = Vec::new();
    while !s.is_terminal() {
        let legal = s.legal_actions_vec();
        let got = seat.log_probs(&s, &legal);
        if needs_no_network(&legal) {
            assert_eq!(got, model.log_probs(&s, &legal));
        } else {
            // The odds are the pair's own, and differ from the network's.
            assert_eq!(got, log_odds(&alone.scores(&s, &legal)));
            assert_ne!(got, model.log_probs(&s, &legal));
            // The network still plays.
            assert_eq!(seat.top_at(&s, &legal), model.top_at(&s, &legal));
            let u = rng.gen::<f64>();
            assert_eq!(
                seat.choose_at(&s, &legal, u),
                model.choose_at(&s, &legal, u)
            );
            asked.push((s.clone(), legal.clone()));
        }
        let a = model.choose_at(&s, &legal, rng.gen());
        s.apply(a);
    }
    assert!(asked.len() > 20, "{} decisions", asked.len());
    let n = asked.len() as u64;
    let (hands, publics) = seat.pair_counts().unwrap();
    assert_eq!(hands, n);
    // Every decision of one hand is another seen choice.
    assert_eq!(publics, n);

    // Asked again, in one call: the same odds, and no new run of the public part.
    let items: Vec<(&State, &[Action])> = asked.iter().map(|(s, l)| (s, &l[..])).collect();
    let (batch, went) = seat.log_probs_batch(&items);
    assert_eq!(went, (0..asked.len()).collect::<Vec<_>>());
    for ((s, legal), got) in asked.iter().zip(&batch) {
        assert_eq!(*got, log_odds(&alone.scores(s, legal)));
    }
    assert_eq!(seat.pair_counts(), Some((2 * n, n)));

    // Another hand at the same seen choice: the mover drew another tile. The
    // hand part prices it; the public part's work is found, not made again.
    let mut others = 0u64;
    for (s, _) in &asked {
        let Some(drawn) = s.last_drawn() else {
            continue;
        };
        let other = Tile::all_kinds()
            .filter(|&t| t != drawn)
            .find_map(|t| s.with_drawn(t));
        let Some(other) = other else {
            continue;
        };
        let legal = other.legal_actions_vec();
        if needs_no_network(&legal) {
            continue;
        }
        assert_eq!(
            seat.log_probs(&other, &legal),
            log_odds(&alone.scores(&other, &legal))
        );
        others += 1;
    }
    assert!(others > 10, "{others} other hands");
    assert_eq!(seat.pair_counts(), Some((2 * n + others, n)));

    // A copy of the model counts with it.
    let copy = seat.clone();
    let (s, legal) = &asked[0];
    copy.log_probs(s, legal);
    assert_eq!(seat.pair_counts(), Some((2 * n + others + 1, n)));
}

#[test]
fn a_split_pair_keeps_each_suits_work() {
    let net = Arc::new(Mlp::load(data("ev-tiny-net.mjnn")).unwrap());
    let model = Model::new(net);
    let alone = PairNet::load(data("pair-tiny-suit.mjnn")).unwrap();
    assert!(alone.is_split());
    let seat = model.with_pair(PairNet::load(data("pair-tiny-suit.mjnn")).unwrap());
    assert_eq!(model.pair_suit_runs(), None);
    assert_eq!(seat.pair_suit_runs(), Some(0));

    let mut rng = ChaCha8Rng::seed_from_u64(84);
    let mut s = State::new_deal(RuleSet::default(), &mut rng);
    let mut asked: Vec<(State, Vec<Action>)> = Vec::new();
    while !s.is_terminal() {
        let legal = s.legal_actions_vec();
        if !needs_no_network(&legal) {
            // The odds are the pair's own, bit for bit, kept work or not.
            assert_eq!(
                seat.log_probs(&s, &legal),
                log_odds(&alone.scores(&s, &legal))
            );
            asked.push((s.clone(), legal.clone()));
        }
        let a = model.choose_at(&s, &legal, rng.gen());
        s.apply(a);
    }
    assert!(asked.len() > 20, "{} decisions", asked.len());
    let n = asked.len() as u64;
    // Every decision is another seen choice, so each of its three suits is new.
    assert_eq!(seat.pair_counts(), Some((n, n)));
    assert_eq!(seat.pair_suit_runs(), Some(3 * n));

    // Asked again: the same odds. A suit is worked again only where a later
    // suit took its slot; the slots follow from the choices' numbers and the
    // suits' inputs, so the count is the same on every run (2 of 306 here).
    for (s, legal) in &asked {
        assert_eq!(seat.log_probs(s, legal), log_odds(&alone.scores(s, legal)));
    }
    assert_eq!(seat.pair_counts(), Some((2 * n, n)));
    let again = seat.pair_suit_runs().unwrap() - 3 * n;
    assert!(
        again * 20 <= 3 * n,
        "{again} suits worked again of {}",
        3 * n
    );

    // Another hand at the same seen choice: the mover drew another tile. Only
    // the suits of the two tiles differ, so at most two suits are worked.
    let before = seat.pair_suit_runs().unwrap();
    let mut others = 0u64;
    for (s, _) in &asked {
        let Some(drawn) = s.last_drawn() else {
            continue;
        };
        let other = Tile::all_kinds()
            .filter(|&t| t != drawn)
            .find_map(|t| s.with_drawn(t));
        let Some(other) = other else {
            continue;
        };
        let legal = other.legal_actions_vec();
        if needs_no_network(&legal) {
            continue;
        }
        assert_eq!(
            seat.log_probs(&other, &legal),
            log_odds(&alone.scores(&other, &legal))
        );
        others += 1;
    }
    assert!(others > 10, "{others} other hands");
    let worked = seat.pair_suit_runs().unwrap() - before;
    assert!(worked > 0 && worked <= 2 * others, "{worked} of {others}");
    assert_eq!(seat.pair_counts(), Some((2 * n + others, n)));

    // A second pricer with the same pair keeps its own work: its first hand
    // at a choice works all three suits, whatever the first pricer kept.
    let second = model.with_pair(PairNet::load(data("pair-tiny-suit.mjnn")).unwrap());
    let (s, legal) = &asked[0];
    assert_eq!(second.log_probs(s, legal), seat.log_probs(s, legal));
    assert_eq!(second.pair_suit_runs(), Some(3));
}

#[test]
fn the_lean_way_prices_a_guessed_hand_as_the_pair_does() {
    let net = Arc::new(Mlp::load(data("ev-tiny-net.mjnn")).unwrap());
    let model = Model::new(net);
    let suit = || PairNet::load(data("pair-tiny-suit.mjnn")).unwrap();
    let alone = suit();
    // The lean way is a setting of the model. It needs a pair that is split
    // by suit and whose hand part reads the raw planes only.
    let plain = model.with_pair(suit());
    assert!(!plain.lean() && !plain.fast() && !plain.checks());
    let seat = plain.with_lean(1);
    assert!(seat.lean() && !seat.fast());
    assert!(plain.with_lean(2).fast());
    assert!(plain.with_lean(2).with_checked_shortcuts().checks());
    assert!(!model.with_lean(2).lean());
    for other in ["pair-tiny-all.mjnn", "pair-tiny-raw.mjnn"] {
        let unsplit = model.with_pair(PairNet::load(data(other)).unwrap());
        assert!(!unsplit.with_lean(2).lean(), "{other}");
    }

    let mut rng = ChaCha8Rng::seed_from_u64(91);
    let mut s = State::new_deal(RuleSet::default(), &mut rng);
    let (mut asked, mut others) = (0u64, 0u64);
    while !s.is_terminal() {
        let legal = s.legal_actions_vec();
        if !needs_no_network(&legal) {
            let me = s.current_player().unwrap();
            // The caller keeps the public part's work for the seen choice.
            let public = seat.public(&s);
            let want = log_odds(&alone.scores(&s, &legal));
            assert_eq!(seat.log_probs_lean(&public, &s, &legal), want);
            let at = seat.log_probs_lean_at(&public, s.hand(me), s.last_drawn(), &legal);
            assert_eq!(at, want);
            asked += 1;
            // Other guessed hands at the same seen choice: the mover drew
            // another tile. The kept work prices each of them, with no row.
            if let Some(drawn) = s.last_drawn() {
                for t in Tile::all_kinds().filter(|&t| t != drawn) {
                    let Some(other) = s.with_drawn(t) else {
                        continue;
                    };
                    let legal = other.legal_actions_vec();
                    if needs_no_network(&legal) {
                        continue;
                    }
                    assert!(public.fits(other.hand(me)));
                    assert_eq!(
                        seat.log_probs_lean(&public, &other, &legal),
                        log_odds(&alone.scores(&other, &legal))
                    );
                    others += 1;
                }
            }
        }
        let a = model.choose_at(&s, &legal, rng.gen());
        s.apply(a);
    }
    assert!(
        asked > 20 && others > 100,
        "{asked} decisions, {others} other hands"
    );
    // The public part ran once for each seen choice, and every pricing
    // counts a guessed hand.
    assert_eq!(seat.pair_counts(), Some((2 * asked + others, asked)));
    // A level is a setting of a copy: the copies share the pricer.
    assert_eq!(plain.pair_counts(), seat.pair_counts());
}
