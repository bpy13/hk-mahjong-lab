//! A model whose odds come from a network in two parts (plan 2026-11-16
//! Task 83): the pair prices, the network plays, and the pair's public part
//! runs once for a seen choice.
//!
//! Both files are the search crate's test data: a small pair with random
//! weights (`pair-tiny-all.mjnn`) and a small network that plays
//! (`ev-tiny-net.mjnn`).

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
