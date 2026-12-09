//! One move played out in one layout.

use crate::model::Model;
use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, State};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Plays `state` to the end of the hand: `observer` plays `mv` at its first
/// decision and the model plays everything else (every seat, the observer's
/// later moves included). Returns the observer's points for the hand.
///
/// The generator is seeded from `seed` alone, so two moves played from the same
/// state with the same seed share their random numbers for as long as the hand
/// runs the same way (in an open claim window the seats asked before the
/// observer declare the same thing for every move).
///
/// `None` if `mv` is not legal at the observer's first decision.
pub fn play_move(
    state: &State,
    observer: usize,
    mv: Action,
    model: &Model,
    seed: u64,
) -> Option<i32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut s = state.clone();
    let mut legal = Vec::new();
    let mut first = true;
    while let Some(p) = s.current_player() {
        s.legal_actions(&mut legal);
        let a = if first && p == observer {
            first = false;
            if !legal.contains(&mv) {
                return None;
            }
            mv
        } else {
            model.agent().choose(&s, &legal, &mut rng)
        };
        s.apply(a);
    }
    if first {
        return None;
    }
    Some(s.result().expect("the hand is over").deltas[observer])
}
