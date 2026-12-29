//! One move played out in one layout.

use crate::keyed;
use crate::model::Model;
use mahjong_games::Game;
use mahjong_hk::{Action, Event, State};
use mahjong_search::{NetSearch, RolloutKind, SearchSettings};
use std::sync::Arc;

/// A uniform number in `[0, 1)` from 64 hashed bits.
pub(crate) fn unit(bits: u64) -> f64 {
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

/// How the observer chooses its later moves in [`play_move_ahead`].
#[derive(Clone, Debug)]
pub struct Ahead {
    /// Layouts dealt from the observer's own view for each later choice.
    pub samples: usize,
    /// `Some(d)`: each look-ahead play-out stops at the observer's first turn
    /// after `d` discards and reads the network's value head there; `None`:
    /// it runs to the end of the hand.
    pub depth: Option<usize>,
    /// How many of the observer's later choices get the look-ahead; the model
    /// makes the rest.
    pub looks: usize,
}

/// One play-out of [`play_move_ahead`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AheadRun {
    /// The observer's points for the hand.
    pub points: i32,
    /// The observer's later choices made by look-ahead.
    pub looks: u32,
    /// Those where the look-ahead's move was not the model's.
    pub changed: u32,
    /// The codes of the first four moves the look-ahead chose (`u16::MAX`: no
    /// such look).
    pub picks: [u16; 4],
}

/// [`play_move`] with a better player in the observer's seat after `mv`.
///
/// The model alone is a poor judge of a first move when its own later play
/// throws the move's worth away (it keeps a pair it should break, and the move
/// that kept the pair looks bad). Here each later choice of the observer with
/// more than one legal move, a legal win among them, is made by a one-step
/// look-ahead: every legal move is scored on `ahead.samples` layouts dealt
/// afresh from what the observer can see at that moment ([`NetSearch`], the
/// model at temperature 1 in every seat of the look-ahead's own play-outs), and
/// the best mean is played. The look-ahead never reads the play-out's hidden
/// tiles: two play-outs that look the same to the observer get the same move.
/// The other three seats play the model as in [`play_move`], on the same
/// numbers, and so does the observer once `ahead.looks` is used up.
///
/// The look-ahead's seed is a hash of (`seed`, how many looks came before), so
/// two first moves played from one state with one seed still run alike.
///
/// `None` if `mv` is not legal at the observer's first decision.
///
/// # Panics
/// Panics if `ahead.depth` is set and the model's network has no value head.
pub fn play_move_ahead(
    state: &State,
    observer: usize,
    mv: Action,
    model: &Model,
    seed: u64,
    ahead: &Ahead,
) -> Option<AheadRun> {
    let mut s = state.clone();
    let mut legal = Vec::new();
    let mut first = true;
    let mut choices = [0u64; 4];
    let (mut looks, mut changed) = (0u32, 0u32);
    let mut picks = [u16::MAX; 4];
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
            let own = model.choose_at(&s, &legal, u);
            if p == observer && (looks as usize) < ahead.looks {
                let settings = SearchSettings {
                    candidates: usize::MAX,
                    samples: ahead.samples.max(1),
                    rollout: RolloutKind::NetSampled,
                    leaf_depth: ahead.depth,
                    threads: 1,
                    seed: keyed(seed, 4, looks as u64, 97),
                    time_limit: None,
                    z: 0.0,
                    stop: None,
                    ..SearchSettings::default()
                };
                let search = NetSearch::new(Arc::clone(model.net()), settings)
                    .expect("a network the look-ahead can read");
                let best = search.score_all(&s).options[0].action;
                if let Some(slot) = picks.get_mut(looks as usize) {
                    *slot = best.code();
                }
                looks += 1;
                changed += u32::from(best != own);
                best
            } else {
                own
            }
        };
        s.apply(a);
    }
    if first {
        return None;
    }
    Some(AheadRun {
        points: s.result().expect("the hand is over").deltas[observer],
        looks,
        changed,
        picks,
    })
}

/// How the observer makes its free later choices in [`play_move_plan_with`].
/// The other seats' moves are always sampled from the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Later {
    /// Sampled from the model, as [`play_move`] does (the key's first player).
    Sampled,
    /// The model's top choice ([`Model::top_at`]): the seat never throws a tile
    /// the model itself rates below another, which sampling does now and then.
    /// Tried as the key's later player on 14 positions it moved almost nothing
    /// (answer-key study note, section 13): the habit a first move is graded by
    /// lies in what the model prefers, not in the luck of its draws.
    Top,
}

/// [`play_move`] with one more move of the observer fixed: a plan of two moves,
/// "this tile now, that tile at my next discard" ([`play_move_plan`] with a
/// plan of one step). Returns the observer's points and whether `then` was
/// played.
pub fn play_move_then(
    state: &State,
    observer: usize,
    mv: Action,
    then: Option<Action>,
    model: &Model,
    seed: u64,
) -> Option<(i32, bool)> {
    let plan: Vec<Option<Action>> = then.map(Some).into_iter().collect();
    play_move_plan(state, observer, mv, &plan, model, seed)
        .map(|(points, done)| (points, then.is_some() && done == plan.len()))
}

/// [`play_move`] with the observer's next discards fixed ahead: a plan, "this
/// tile now, then these at my next discards".
///
/// The steps are taken in order. `Some(discard)` is played at the observer's
/// first later choice where it is legal and no win is; `None` leaves the
/// observer's next discard to the model. While a planned tile waits, the
/// observer passes a pung or kong of that very tile (a seat that means to throw
/// it does not claim it first). Every other move is the model's, on the same
/// numbers as [`play_move`] (which this is when `plan` is empty), so plans
/// played from one state with one seed run alike for as long as they allow.
/// Returns the observer's points and how many steps were taken.
///
/// A first move is worth what the best plan from it is worth, not what the
/// model's own habit makes of it: two tiles that both have to go are then
/// worth the same whichever goes first. The plan must be chosen on other
/// layouts than it is valued on, or the choice flatters itself.
///
/// `None` if `mv` is not legal at the observer's first decision.
pub fn play_move_plan(
    state: &State,
    observer: usize,
    mv: Action,
    plan: &[Option<Action>],
    model: &Model,
    seed: u64,
) -> Option<(i32, usize)> {
    play_move_plan_with(state, observer, mv, plan, Later::Sampled, model, seed)
}

/// [`play_move_plan`] with the observer's free later choices made as `later`
/// says. The numbers behind the other seats' choices do not depend on it, so
/// two play-outs that differ only in `later` run alike until the observer's
/// top choice and its sampled one part.
pub fn play_move_plan_with(
    state: &State,
    observer: usize,
    mv: Action,
    plan: &[Option<Action>],
    later: Later,
    model: &Model,
    seed: u64,
) -> Option<(i32, usize)> {
    let (s, done) = run_plan(state, observer, mv, plan, later, model, seed)?;
    Some((s.result().expect("the hand is over").deltas[observer], done))
}

/// The tiles the observer threw in [`play_move_plan`]'s play-out, in order,
/// the first move included when it is a discard: what a plan made the seat do.
pub fn plan_discards(
    state: &State,
    observer: usize,
    mv: Action,
    plan: &[Option<Action>],
    model: &Model,
    seed: u64,
) -> Option<Vec<mahjong_tiles::Tile>> {
    let (s, _) = run_plan(state, observer, mv, plan, Later::Sampled, model, seed)?;
    Some(
        s.events()[state.events().len()..]
            .iter()
            .filter_map(|e| match e {
                Event::Discard { seat, tile, .. } if usize::from(*seat) == observer => Some(*tile),
                _ => None,
            })
            .collect(),
    )
}

/// The play-out of [`play_move_plan`]: the finished hand and the steps taken.
fn run_plan(
    state: &State,
    observer: usize,
    mv: Action,
    plan: &[Option<Action>],
    later: Later,
    model: &Model,
    seed: u64,
) -> Option<(State, usize)> {
    let mut s = state.clone();
    let mut legal = Vec::new();
    let mut first = true;
    let mut choices = [0u64; 4];
    let mut done = 0usize;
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
            let win = legal
                .iter()
                .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin));
            let mine = p == observer && !win;
            // A claim on a tile the plan still means to throw.
            let claims_it = match s.events().last() {
                Some(Event::Discard { tile, .. }) => {
                    plan[done..].contains(&Some(Action::Discard(*tile)))
                        && legal.contains(&Action::Pass)
                        && legal
                            .iter()
                            .any(|a| matches!(a, Action::Pung | Action::ClaimKong))
                }
                _ => false,
            };
            match plan.get(done).copied() {
                Some(Some(t)) if mine && legal.contains(&t) => {
                    done += 1;
                    t
                }
                Some(_) if mine && claims_it => Action::Pass,
                step => {
                    let a = if later == Later::Top && p == observer {
                        model.top_at(&s, &legal)
                    } else {
                        model.choose_at(&s, &legal, u)
                    };
                    if step == Some(None) && mine && matches!(a, Action::Discard(_)) {
                        done += 1;
                    }
                    a
                }
            }
        };
        s.apply(a);
    }
    if first {
        return None;
    }
    Some((s, done))
}
