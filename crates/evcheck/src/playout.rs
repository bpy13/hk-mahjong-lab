//! One move played out in one layout.

use crate::keyed;
use crate::model::Model;
use mahjong_games::Game;
use mahjong_hk::{Action, State};

/// A uniform number in `[0, 1)` from 64 hashed bits.
fn unit(bits: u64) -> f64 {
    (bits >> 11) as f64 / (1u64 << 53) as f64
}

/// Plays `state` to the end of the hand: `observer` plays `mv` at its first
/// decision and the model plays everything else (every seat, the observer's
/// later moves included). Returns the observer's points for the hand.
///
/// **Common random numbers.** The uniform number behind a seat's `k`-th free
/// choice of the play-out (a choice with more than one legal move and no legal
/// win) is a hash of (`seed`, seat, `k`) alone. Two moves played from the same
/// state with the same seed therefore meet the same numbers, seat by seat, and
/// the two hands run alike for as long as the moves' consequences allow: the
/// difference between their results is then far less noisy than either result.
/// Each number is uniform and they are independent of each other, so every
/// move is still drawn with the model's probability.
///
/// `None` if `mv` is not legal at the observer's first decision.
pub fn play_move(
    state: &State,
    observer: usize,
    mv: Action,
    model: &Model,
    seed: u64,
) -> Option<i32> {
    let mut s = state.clone();
    let mut legal = Vec::new();
    let mut first = true;
    let mut choices = [0u64; 4];
    while let Some(p) = s.current_player() {
        s.legal_actions(&mut legal);
        let a = if first && p == observer {
            first = false;
            if !legal.contains(&mv) {
                return None;
            }
            mv
        } else if legal.len() == 1 {
            legal[0]
        } else {
            let u = unit(keyed(seed, p as u64, choices[p], 31));
            choices[p] += 1;
            model.choose_at(&s, &legal, u)
        };
        s.apply(a);
    }
    if first {
        return None;
    }
    Some(s.result().expect("the hand is over").deltas[observer])
}
