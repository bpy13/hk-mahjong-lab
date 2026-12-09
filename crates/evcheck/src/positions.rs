//! Self-play hands of the model and the decisions the check is run on.
//!
//! Every seat plays the model, so at any decision the real wall is an exact
//! draw from the posterior the benchmark averages over. That only holds if the
//! decision is chosen by a rule that looks at the hand **up to that decision
//! and no further** (a stopping rule). The rule here, fixed per hand before it
//! is played: a seat, a number of discards `d` and a kind (turn or call); the
//! position is the seat's first decision of that kind with more than one legal
//! move once at least `d` discards have been made. A hand that never gets there
//! gives no position.

use crate::keyed;
use crate::model::Model;
use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, RuleSet, State};
use mahjong_tiles::Tile;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

/// The discard counts the rule cycles through.
pub const STAGE_STARTS: [usize; 16] = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60];

/// One decision of a self-play hand.
#[derive(Clone, Debug, PartialEq)]
pub struct Position {
    /// Index among the kept positions.
    pub id: usize,
    /// Index of the hand it came from.
    pub hand: u64,
    /// The seat to act (0 is the dealer).
    pub seat: usize,
    /// Discards made before the decision.
    pub discards: usize,
    /// A declaration in a claim or rob window (else a turn decision).
    pub call: bool,
    /// The real wall.
    pub wall: Vec<Tile>,
    /// Every action before the decision.
    pub actions: Vec<Action>,
}

/// The wall of hand `hand` under `seed`.
pub fn hand_wall(seed: u64, hand: u64) -> Vec<Tile> {
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(seed, hand, 1, 0));
    let mut wall = State::all_tiles(&RuleSet::default());
    wall.shuffle(&mut rng);
    wall
}

/// The rule of hand `hand`: (seat, discards from which to look, call decision).
pub fn hand_rule(seed: u64, hand: u64, call_percent: u64) -> (usize, usize, bool) {
    let seat = (hand % 4) as usize;
    let start = STAGE_STARTS[((hand / 4) % STAGE_STARTS.len() as u64) as usize];
    let call = keyed(seed, hand, 2, 0) % 100 < call_percent;
    (seat, start, call)
}

/// Plays hand `hand` with the model in every seat until the rule's decision.
/// `None` if the hand ends first.
pub fn draw_position(model: &Model, seed: u64, hand: u64, call_percent: u64) -> Option<Position> {
    let (seat, start, call) = hand_rule(seed, hand, call_percent);
    let wall = hand_wall(seed, hand);
    let mut s = State::from_wall(RuleSet::default(), wall.clone());
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(seed, hand, 3, 0));
    let mut actions = Vec::new();
    let mut legal = Vec::new();
    let mut discards = 0usize;
    while let Some(p) = s.current_player() {
        s.legal_actions(&mut legal);
        let window = matches!(s.phase_name(), "claim" | "rob");
        if p == seat && legal.len() > 1 && discards >= start && window == call {
            return Some(Position {
                id: 0,
                hand,
                seat,
                discards,
                call,
                wall,
                actions,
            });
        }
        let a = model.agent().choose(&s, &legal, &mut rng);
        if !window && matches!(a, Action::Discard(_)) {
            discards += 1;
        }
        actions.push(a);
        s.apply(a);
    }
    None
}

impl Position {
    /// One JSON object.
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "hand": self.hand,
            "seat": self.seat,
            "discards": self.discards,
            "call": self.call,
            "wall": self.wall.iter().map(|t| t.index()).collect::<Vec<u8>>(),
            "actions": self.actions.iter().map(|a| a.code()).collect::<Vec<u16>>(),
        })
    }

    /// The position of [`Position::to_json`]'s object.
    pub fn from_json(v: &Value) -> Result<Position, String> {
        let num = |k: &str| v[k].as_u64().ok_or(format!("no {k}"));
        let list = |k: &str| v[k].as_array().ok_or(format!("no {k}"));
        let wall = list("wall")?
            .iter()
            .map(|x| {
                x.as_u64()
                    .filter(|&i| i < 42)
                    .map(|i| Tile::from_index(i as u8))
            })
            .collect::<Option<Vec<Tile>>>()
            .ok_or("bad wall")?;
        let actions = list("actions")?
            .iter()
            .map(|x| x.as_u64().and_then(|c| Action::from_code(c as u16)))
            .collect::<Option<Vec<Action>>>()
            .ok_or("bad actions")?;
        Ok(Position {
            id: num("id")? as usize,
            hand: num("hand")?,
            seat: num("seat")? as usize,
            discards: num("discards")? as usize,
            call: v["call"].as_bool().ok_or("no call")?,
            wall,
            actions,
        })
    }
}
