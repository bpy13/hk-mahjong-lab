//! What one seat (the observer) has seen of a hand up to one of its decisions,
//! and the replay of any other wall against it.
//!
//! A **layout** is a whole wall: 144 tiles in order, which fixes every dealt
//! hand, every later draw and every replacement tile. The observer has seen its
//! own tiles, every public event (discards with their 摸打 / 入章 flag, melds,
//! bonus tiles, who drew when) and its own hidden declarations. [`Record::replay`]
//! plays a candidate wall through the same public story:
//!
//! * the observer repeats its own actions;
//! * every other seat must be *able* to do what it publicly did, and the events
//!   the engine writes must equal the recorded ones, one by one. A wall that
//!   cannot produce the record is **inconsistent** (weight 0);
//! * for each choice another seat had on the way, the replay notes a **factor**:
//!   the model's probability of what that seat was seen to do, from that seat's
//!   own view at the time. Where the record does not say what a seat declared
//!   (declarations in a claim window are hidden unless they take effect) the
//!   factor is the total probability of the declarations that fit the record: a
//!   pass when nobody claimed, anything but a pung or kong when the next seat's
//!   chow went through, anything at all when another seat's pung or kong did.
//!   A seat that could have won and is not on record as winning has probability
//!   0, because the model always declares a legal win.
//!
//! The weight of a layout is the product of its factors ([`crate::walk`]).

use crate::model::Model;
use mahjong_games::Game;
use mahjong_hk::{Action, Event, RuleSet, State};
use mahjong_tiles::Tile;
use std::collections::HashMap;

/// Tiles in the wall with flowers.
pub const WALL: usize = 144;
/// Where each seat's dealt tiles start in the wall (`docs/rules/hk.md` §3.2).
const DEAL_START: [usize; 5] = [0, 14, 27, 40, 53];

/// How a claim or rob window ended, as far as the table could see.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Nobody took the tile (or no window opened: the two look the same).
    Nobody,
    /// `seat` took the discard with `action` (pung, kong or chow).
    Claim { seat: u8, action: Action },
}

/// One turn action (or flower choice) of the record and the window after it.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    /// The seat that acted.
    pub seat: u8,
    /// What it did (a turn action, or the flower choice).
    pub action: Action,
    /// What the observer declared in the window after it, if it was asked.
    pub observer_declared: Option<Action>,
    /// How the window after it ended.
    pub outcome: Outcome,
    /// The record ends inside the window after this action: the observer is
    /// about to declare, and nothing of the window is public yet.
    pub open: bool,
}

/// What a factor asks of the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
    /// The probability of this action.
    Action(Action),
    /// The probability of declaring neither a pung nor a kong.
    NotMeld,
}

/// What identifies a factor: the place in the record and everything the seat
/// held in private there. The public story is the same in every consistent
/// layout, so two layouts with the same key give the same probability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// Item index x 8 + 4 for a window declaration + the seat.
    pub slot: u32,
    /// The seat's concealed tiles.
    pub hand: [u8; 34],
    /// The tile it just drew (255: none).
    pub drawn: u8,
    /// Its passed-win lock, one bit a tile kind.
    pub passed: u64,
}

/// A factor the cache does not hold yet.
#[derive(Clone)]
pub struct Pending {
    pub key: Key,
    /// The state with the seat to act.
    pub state: State,
    pub ask: Ask,
}

/// The cache of factors of one record: key to log-probability.
pub type Cache = HashMap<Key, f64>;

/// One observer's view of a hand up to a decision (see the module docs).
#[derive(Clone)]
pub struct Record {
    /// The rules of the hand.
    pub rules: RuleSet,
    /// The seat whose decision this is.
    pub observer: usize,
    /// The turn actions so far, each with its window.
    pub items: Vec<Item>,
    /// The public events so far.
    pub events: Vec<Event>,
    /// The real wall.
    pub wall: Vec<Tile>,
    /// The real state at the decision (the observer may be waiting behind
    /// other seats of an open window).
    pub state: State,
    /// The observer's legal moves at the decision.
    pub legal: Vec<Action>,
    /// Per wall position: the tile there is known to the observer (its own
    /// tiles, drawn bonus tiles, a tile thrown straight after it was drawn).
    pub pinned: Vec<bool>,
    /// Per wall position: who drew it (`None`: still in the wall).
    pub owner: Vec<Option<u8>>,
    /// Positions another seat drew whose tile the observer has not seen.
    pub hidden_drawn: Vec<usize>,
    /// Positions still in the wall.
    pub undrawn: Vec<usize>,
}

fn is_win(a: Action) -> bool {
    matches!(a, Action::Win | Action::SelfDrawnWin)
}

fn in_window(s: &State) -> bool {
    matches!(s.phase_name(), "claim" | "rob")
}

fn key_of(slot: u32, s: &State, seat: usize) -> Key {
    let mut passed = 0u64;
    for t in s.passed_win_lock(seat) {
        passed |= 1 << t.index();
    }
    Key {
        slot,
        hand: s.hand(seat).0,
        drawn: s.last_drawn().map_or(255, |t| t.index()),
        passed,
    }
}

impl Record {
    /// The record of the player to act after `actions` (every seat's, hidden
    /// declarations included) were played from `wall`.
    ///
    /// Errors if an action is illegal, the hand is over, or the player to act
    /// has no choice.
    pub fn new(rules: RuleSet, wall: &[Tile], actions: &[Action]) -> Result<Record, String> {
        if wall.len() != WALL || !rules.flowers {
            return Err("the check needs the 144-tile wall".into());
        }
        let mut s = State::from_wall(rules, wall.to_vec());
        let mut items: Vec<Item> = Vec::new();
        let mut declared: Vec<[Option<Action>; 4]> = Vec::new();
        let mut legal = Vec::new();
        for (n, &a) in actions.iter().enumerate() {
            let p = s
                .current_player()
                .ok_or(format!("the hand is over before action {n}"))?;
            s.legal_actions(&mut legal);
            if !legal.contains(&a) {
                return Err(format!("action {n} ({a}) is not legal"));
            }
            if in_window(&s) {
                declared.last_mut().ok_or("a window before any turn")?[p] = Some(a);
            } else {
                items.push(Item {
                    seat: p as u8,
                    action: a,
                    observer_declared: None,
                    outcome: Outcome::Nobody,
                    open: false,
                });
                declared.push([None; 4]);
            }
            s.apply(a);
        }
        let observer = s.current_player().ok_or("the hand is over")?;
        let legal = s.legal_actions_vec();
        if legal.len() < 2 {
            return Err("the player to act has no choice".into());
        }
        let open = in_window(&s);
        let last = items.len().wrapping_sub(1);
        for (i, (it, d)) in items.iter_mut().zip(&declared).enumerate() {
            if open && i == last {
                it.open = true;
                continue;
            }
            it.observer_declared = d[observer];
            let order = (1..4).map(|k| (it.seat as usize + k) % 4);
            let meld = order
                .clone()
                .find(|&p| matches!(d[p], Some(Action::Pung | Action::ClaimKong)))
                .or_else(|| {
                    order
                        .clone()
                        .find(|&p| matches!(d[p], Some(Action::Chow(_))))
                });
            if d.iter().any(|a| a.is_some_and(is_win)) {
                return Err("a declared win before the decision".into());
            }
            if let Some(p) = meld {
                it.outcome = Outcome::Claim {
                    seat: p as u8,
                    action: d[p].expect("found above"),
                };
            }
        }
        if open && items.is_empty() {
            return Err("an open window before any turn".into());
        }

        // Who drew which wall position, from the public draw events.
        let events = s.events().to_vec();
        let mut owner: Vec<Option<u8>> = vec![None; WALL];
        for seat in 0..4 {
            for o in &mut owner[DEAL_START[seat]..DEAL_START[seat + 1]] {
                *o = Some(seat as u8);
            }
        }
        let mut pinned = vec![false; WALL];
        let (mut front, mut back) = (DEAL_START[4], WALL);
        let mut last_pos = [None; 4];
        for e in &events {
            match *e {
                Event::Draw { seat, replacement } => {
                    let pos = if replacement {
                        back -= 1;
                        back
                    } else {
                        front += 1;
                        front - 1
                    };
                    owner[pos] = Some(seat);
                    last_pos[seat as usize] = Some(pos);
                }
                Event::Discard {
                    seat,
                    from_hand: false,
                    ..
                } => {
                    // 摸打: the tile just drawn is the one thrown, so its kind is public.
                    let pos: usize =
                        last_pos[seat as usize].ok_or("a drawn discard without a draw")?;
                    pinned[pos] = true;
                }
                _ => {}
            }
        }
        if back - front != s.wall_remaining() {
            return Err("the draw events do not add up to the wall".into());
        }
        let mut hidden_drawn = Vec::new();
        let mut undrawn = Vec::new();
        for pos in 0..WALL {
            match owner[pos] {
                None => undrawn.push(pos),
                Some(p) => {
                    if p as usize == observer || wall[pos].is_bonus() {
                        pinned[pos] = true;
                    }
                    if !pinned[pos] {
                        hidden_drawn.push(pos);
                    }
                }
            }
        }
        Ok(Record {
            rules,
            observer,
            items,
            events,
            wall: wall.to_vec(),
            state: s,
            legal,
            pinned,
            owner,
            hidden_drawn,
            undrawn,
        })
    }

    /// Whether the engine's events so far equal the record's (from `seen` on).
    fn events_match(&self, s: &State, seen: &mut usize) -> bool {
        let ev = s.events();
        if ev.len() > self.events.len() || ev[*seen..] != self.events[*seen..ev.len()] {
            return false;
        }
        *seen = ev.len();
        true
    }

    /// Replays `wall` against the record (module docs). `None`: the wall is
    /// inconsistent with what the observer saw. Otherwise the state at the
    /// decision (in an open window: before anyone has declared) and the sum of
    /// the log factors found in `cache`; the factors not in it are pushed onto
    /// `pending`. No network call is made here.
    pub fn replay(
        &self,
        wall: &[Tile],
        cache: &Cache,
        pending: &mut Vec<Pending>,
    ) -> Option<(State, f64)> {
        if wall.len() != WALL || (0..WALL).any(|i| self.pinned[i] && wall[i] != self.wall[i]) {
            return None;
        }
        let obs = self.observer;
        let mut s = State::from_wall(self.rules, wall.to_vec());
        let mut seen = 0usize;
        if !self.events_match(&s, &mut seen) {
            return None;
        }
        let mut known = 0.0f64;
        let mut legal: Vec<Action> = Vec::new();
        let mut factor = |s: &State, slot: u32, seat: usize, ask: Ask, known: &mut f64| {
            let key = key_of(slot, s, seat);
            match cache.get(&key) {
                Some(lp) => *known += lp,
                None => pending.push(Pending {
                    key,
                    state: s.clone(),
                    ask,
                }),
            }
        };
        for (i, it) in self.items.iter().enumerate() {
            let p = s.current_player()?;
            if p != it.seat as usize || in_window(&s) {
                return None;
            }
            s.legal_actions(&mut legal);
            if !legal.contains(&it.action) {
                return None;
            }
            if p != obs && legal.len() > 1 {
                if legal.iter().any(|&a| is_win(a)) {
                    // The model always declares a legal win.
                    if !is_win(it.action) {
                        return None;
                    }
                } else {
                    factor(
                        &s,
                        i as u32 * 8 + p as u32,
                        p,
                        Ask::Action(it.action),
                        &mut known,
                    );
                }
            }
            s.apply(it.action);
            if !self.events_match(&s, &mut seen) || s.is_terminal() {
                return None;
            }
            if it.open {
                if !in_window(&s) {
                    return None;
                }
                break;
            }
            while in_window(&s) {
                let p = s.current_player()?;
                s.legal_actions(&mut legal);
                let a = if p == obs {
                    let a = it.observer_declared?;
                    if !legal.contains(&a) {
                        return None;
                    }
                    a
                } else {
                    if legal.iter().any(|&a| is_win(a)) {
                        return None;
                    }
                    let slot = i as u32 * 8 + 4 + p as u32;
                    match it.outcome {
                        Outcome::Nobody => {
                            factor(&s, slot, p, Ask::Action(Action::Pass), &mut known);
                            Action::Pass
                        }
                        Outcome::Claim { seat, action } if seat as usize == p => {
                            if !legal.contains(&action) {
                                return None;
                            }
                            factor(&s, slot, p, Ask::Action(action), &mut known);
                            action
                        }
                        Outcome::Claim {
                            action: Action::Chow(_),
                            ..
                        } => {
                            if legal
                                .iter()
                                .any(|a| matches!(a, Action::Pung | Action::ClaimKong))
                            {
                                factor(&s, slot, p, Ask::NotMeld, &mut known);
                            }
                            Action::Pass
                        }
                        // Another seat's pung or kong went through: whatever this
                        // seat declared (a chow at most) stays hidden.
                        Outcome::Claim { .. } => Action::Pass,
                    }
                };
                s.apply(a);
            }
            if !self.events_match(&s, &mut seen) || s.is_terminal() {
                return None;
            }
        }
        if seen != self.events.len() {
            return None;
        }
        let open = self.items.last().is_some_and(|it| it.open);
        if !open {
            if s.current_player() != Some(obs) {
                return None;
            }
            s.legal_actions(&mut legal);
            if legal != self.legal {
                return None;
            }
        }
        if s.hand(obs) != self.state.hand(obs) {
            return None;
        }
        Some((s, known))
    }

    /// The log-probability a pending factor asks for.
    pub fn eval(model: &Model, p: &Pending) -> f64 {
        let legal = p.state.legal_actions_vec();
        let lp = model.log_probs(&p.state, &legal);
        match p.ask {
            Ask::Action(a) => legal
                .iter()
                .position(|&x| x == a)
                .map_or(f64::NEG_INFINITY, |i| lp[i]),
            Ask::NotMeld => legal
                .iter()
                .zip(&lp)
                .filter(|(a, _)| !matches!(a, Action::Pung | Action::ClaimKong))
                .map(|(_, l)| l.exp())
                .sum::<f64>()
                .ln(),
        }
    }

    /// The log weight of `wall` with no cache: `None` if it is inconsistent or
    /// has probability 0.
    pub fn log_weight(&self, model: &Model, wall: &[Tile]) -> Option<f64> {
        let mut pending = Vec::new();
        let (_, known) = self.replay(wall, &Cache::new(), &mut pending)?;
        let total: f64 = known + pending.iter().map(|p| Record::eval(model, p)).sum::<f64>();
        total.is_finite().then_some(total)
    }

    /// The state at the decision in a consistent `wall` (in an open window:
    /// before anyone has declared).
    pub fn state_in(&self, wall: &[Tile]) -> Option<State> {
        let mut pending = Vec::new();
        self.replay(wall, &Cache::new(), &mut pending).map(|x| x.0)
    }
}
