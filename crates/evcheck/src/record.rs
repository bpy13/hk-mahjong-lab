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
use rand::seq::SliceRandom;
use rand::Rng;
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
    /// How the discards so far were thrown (摸打 or 入章), hashed; 0 in a
    /// record that reads the mark, where that is the same in every layout.
    /// In a record without the mark it differs from layout to layout and a
    /// model may read it, so it is part of what identifies the factor.
    pub thrown: u64,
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

/// What [`Record::log_weights`] finds.
#[derive(Clone, Debug)]
pub struct Weights {
    /// The log weight of each wall, as [`Record::log_weight`] gives it.
    pub logw: Vec<Option<f64>>,
    /// The network calls made: one for each distinct factor the network answers.
    pub calls: usize,
    /// The network calls [`Record::log_weight`] makes on the walls one by one.
    pub single_calls: usize,
}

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
    /// Whether the record reads how each discard was thrown (摸打 or 入章):
    /// `true` from [`Record::new`], `false` after [`Record::without_marks`].
    pub marks: bool,
}

fn is_win(a: Action) -> bool {
    matches!(a, Action::Win | Action::SelfDrawnWin)
}

fn in_window(s: &State) -> bool {
    matches!(s.phase_name(), "claim" | "rob")
}

fn key_of(slot: u32, s: &State, seat: usize, marks: bool) -> Key {
    let mut passed = 0u64;
    for t in s.passed_win_lock(seat) {
        passed |= 1 << t.index();
    }
    let mut thrown = 0u64;
    if !marks {
        for e in s.events() {
            if let Event::Discard { from_hand, .. } = e {
                thrown = thrown
                    .wrapping_mul(0x0000_0100_0000_01B3)
                    .wrapping_add(1 + u64::from(*from_hand));
            }
        }
    }
    Key {
        slot,
        hand: s.hand(seat).0,
        drawn: s.last_drawn().map_or(255, |t| t.index()),
        passed,
        thrown,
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
            marks: true,
        })
    }

    /// The same record for an observer who cannot tell a tile thrown straight
    /// from the draw (摸打) from one thrown from the hand (入章). The owner ruled
    /// on 2026-11-20 that nobody is supposed to tell the two apart ("at a real
    /// table you can also deliberately put the drawn tile in your hand"), so an
    /// answer key must not read it. A tile thrown at once is then no longer
    /// known to have been the draw: its wall position is hidden like any other
    /// draw of that seat, a layout is consistent whichever tile of the kind
    /// left the hand, and [`Record::free_layout`] may put the thrown tile at any
    /// position the seat had drawn.
    pub fn without_marks(mut self) -> Record {
        self.marks = false;
        let mut hidden = Vec::new();
        for pos in 0..WALL {
            if let Some(p) = self.owner[pos] {
                self.pinned[pos] = p as usize == self.observer || self.wall[pos].is_bonus();
                if !self.pinned[pos] {
                    hidden.push(pos);
                }
            }
        }
        self.hidden_drawn = hidden;
        self
    }

    /// Whether an event of a layout's replay is the record's event: the same
    /// event, but for how a discard was thrown when the record does not read it.
    pub fn same_event(&self, a: &Event, b: &Event) -> bool {
        match (a, b) {
            (
                Event::Discard {
                    seat: s1, tile: t1, ..
                },
                Event::Discard {
                    seat: s2, tile: t2, ..
                },
            ) if !self.marks => s1 == s2 && t1 == t2,
            _ => a == b,
        }
    }

    /// Whether the engine's events so far equal the record's (from `seen` on).
    fn events_match(&self, s: &State, seen: &mut usize) -> bool {
        let ev = s.events();
        if ev.len() > self.events.len()
            || !ev[*seen..]
                .iter()
                .zip(&self.events[*seen..ev.len()])
                .all(|(a, b)| self.same_event(a, b))
        {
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
        self.replay_upto(wall, cache, pending, usize::MAX, 1.0)
    }

    /// [`Record::replay`] with the factors of the first `upto` items only (the
    /// turn of item `i` and the window after it belong to item `i`). Whether
    /// the wall is consistent is judged on the whole record all the same: the
    /// weight of a layout given the first `upto` turns ([`crate::seq`]). The
    /// cached factors of item `upto - 1` count `last_power` times (1: plainly);
    /// the pending ones are pushed as they are.
    pub fn replay_upto(
        &self,
        wall: &[Tile],
        cache: &Cache,
        pending: &mut Vec<Pending>,
        upto: usize,
        last_power: f64,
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
            let item = (slot / 8) as usize;
            if item >= upto {
                return;
            }
            let key = key_of(slot, s, seat, self.marks);
            match cache.get(&key) {
                Some(lp) if item + 1 == upto && last_power != 1.0 => *known += lp * last_power,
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
        Record::answer(p.ask, &legal, &lp)
    }

    /// What `ask` asks for, from the log-probabilities `lp` of the moves `legal`.
    fn answer(ask: Ask, legal: &[Action], lp: &[f64]) -> f64 {
        match ask {
            Ask::Action(a) => legal
                .iter()
                .position(|&x| x == a)
                .map_or(f64::NEG_INFINITY, |i| lp[i]),
            Ask::NotMeld => legal
                .iter()
                .zip(lp)
                .filter(|(a, _)| !matches!(a, Action::Pung | Action::ClaimKong))
                .map(|(_, l)| l.exp())
                .sum::<f64>()
                .ln(),
        }
    }

    /// [`Record::eval`] of several factors with batched network passes
    /// ([`Model::log_probs_batch`]): the same values, bit for bit. Also returns
    /// which factors went through the network.
    pub fn eval_batch(model: &Model, ps: &[Pending]) -> (Vec<f64>, Vec<usize>) {
        let legal: Vec<Vec<Action>> = ps.iter().map(|p| p.state.legal_actions_vec()).collect();
        let items: Vec<(&State, &[Action])> = ps
            .iter()
            .zip(&legal)
            .map(|(p, l)| (&p.state, l.as_slice()))
            .collect();
        let (lps, asked) = model.log_probs_batch(&items);
        let values = ps
            .iter()
            .zip(&legal)
            .zip(&lps)
            .map(|((p, l), lp)| Record::answer(p.ask, l, lp))
            .collect();
        (values, asked)
    }

    /// The log weight of `wall` with no cache: `None` if it is inconsistent or
    /// has probability 0.
    pub fn log_weight(&self, model: &Model, wall: &[Tile]) -> Option<f64> {
        let mut pending = Vec::new();
        let (_, known) = self.replay(wall, &Cache::new(), &mut pending)?;
        let total: f64 = known + pending.iter().map(|p| Record::eval(model, p)).sum::<f64>();
        total.is_finite().then_some(total)
    }

    /// [`Record::log_weight`] of several walls with batched network passes
    /// ([`Record::eval_batch`]): the same weights, bit for bit. A factor that
    /// walls share (the same [`Key`], so the same probability, as in a
    /// [`Cache`]) goes through the network once.
    pub fn log_weights(&self, model: &Model, walls: &[Vec<Tile>]) -> Weights {
        let empty = Cache::new();
        let mut index: HashMap<Key, usize> = HashMap::new();
        let mut unique: Vec<Pending> = Vec::new();
        let mut uses: Vec<usize> = Vec::new();
        let mut each: Vec<Option<(f64, Vec<usize>)>> = Vec::with_capacity(walls.len());
        for wall in walls {
            let mut pending = Vec::new();
            let Some((_, known)) = self.replay(wall, &empty, &mut pending) else {
                each.push(None);
                continue;
            };
            let ids = pending
                .into_iter()
                .map(|p| {
                    let i = *index.entry(p.key).or_insert_with(|| {
                        unique.push(p);
                        uses.push(0);
                        unique.len() - 1
                    });
                    uses[i] += 1;
                    i
                })
                .collect();
            each.push(Some((known, ids)));
        }
        let (values, asked) = Record::eval_batch(model, &unique);
        let logw = each
            .into_iter()
            .map(|w| {
                let (known, ids) = w?;
                let total: f64 = known + ids.iter().map(|&i| values[i]).sum::<f64>();
                total.is_finite().then_some(total)
            })
            .collect();
        Weights {
            logw,
            calls: asked.len(),
            single_calls: asked.iter().map(|&i| uses[i]).sum(),
        }
    }

    /// The state at the decision in a consistent `wall` (in an open window:
    /// before anyone has declared).
    pub fn state_in(&self, wall: &[Tile]) -> Option<State> {
        let mut pending = Vec::new();
        self.replay(wall, &Cache::new(), &mut pending).map(|x| x.0)
    }

    /// A consistent layout built from what the observer saw only: the tiles it
    /// knows stay where they are, and the other tiles are placed so that every
    /// tile another seat publicly gave up from its hand (a discard 入章, the
    /// tiles of a meld it made from its hand) sits at a position that seat had
    /// drawn before, the rest at random. `tries` attempts; `None` if none was
    /// consistent. The real hidden tiles are never read: the tiles placed are
    /// the full set less the known ones, which is the same in every layout.
    pub fn free_layout<R: Rng + ?Sized>(&self, rng: &mut R, tries: usize) -> Option<Vec<Tile>> {
        // Per wall position, the event index of the draw that took it (deal: 0).
        let mut drawn_at = vec![usize::MAX; WALL];
        for (pos, d) in drawn_at.iter_mut().enumerate().take(DEAL_START[4]) {
            *d = 0;
            debug_assert!(self.owner[pos].is_some());
        }
        // What each other seat gave up from its hand, as (event index, tile,
        // the position it had just drawn and thrown past, if any).
        let mut uses: Vec<(usize, u8, Tile, Option<usize>)> = Vec::new();
        let (mut front, mut back) = (DEAL_START[4], WALL);
        let mut last_draw: [Option<usize>; 4] = [None; 4];
        let mut fresh = [false; 4];
        let mut last_discard: Option<Tile> = None;
        for (e_ix, e) in self.events.iter().enumerate() {
            let t = e_ix + 1;
            match *e {
                Event::Draw { seat, replacement } => {
                    let pos = if replacement {
                        back -= 1;
                        back
                    } else {
                        front += 1;
                        front - 1
                    };
                    drawn_at[pos] = t;
                    last_draw[seat as usize] = Some(pos);
                    fresh[seat as usize] = true;
                }
                Event::Discard {
                    seat,
                    tile,
                    from_hand,
                } => {
                    // Without the mark a thrown tile may be the one just drawn or
                    // one held before: it only has to sit where the seat had drawn.
                    if from_hand || !self.marks {
                        let past = if self.marks && fresh[seat as usize] {
                            last_draw[seat as usize]
                        } else {
                            None
                        };
                        uses.push((t, seat, tile, past));
                    }
                    fresh[seat as usize] = false;
                    last_discard = Some(tile);
                }
                Event::Claim { seat, meld, .. } => {
                    let mut tiles = meld.tiles();
                    let claimed = last_discard.unwrap_or(meld.tile);
                    if let Some(k) = tiles.iter().position(|&x| x == claimed) {
                        tiles.remove(k);
                    }
                    for x in tiles {
                        uses.push((t, seat, x, None));
                    }
                    fresh[seat as usize] = false;
                }
                Event::ConcealedKong { seat, tile } => {
                    for _ in 0..4 {
                        uses.push((t, seat, tile, None));
                    }
                    fresh[seat as usize] = false;
                }
                Event::AddedKong { seat, tile } => {
                    uses.push((t, seat, tile, None));
                    fresh[seat as usize] = false;
                }
                _ => {}
            }
        }
        let free: Vec<usize> = (0..WALL).filter(|&i| !self.pinned[i]).collect();
        let obs = self.observer as u8;
        'attempt: for _ in 0..tries {
            let mut wall = self.wall.clone();
            let mut pool: Vec<Tile> = free.iter().map(|&i| self.wall[i]).collect();
            pool.sort_by_key(|t| t.index());
            let mut filled = [false; WALL];
            let mut not_kind: [Option<Tile>; WALL] = [None; WALL];
            for &(t, seat, tile, past) in &uses {
                if seat == obs {
                    continue;
                }
                if let Some(q) = past.filter(|&q| !self.pinned[q]) {
                    // The engine throws the drawn tile when it is the kind named.
                    if filled[q] && wall[q] == tile {
                        continue 'attempt;
                    }
                    not_kind[q] = Some(tile);
                }
                let open: Vec<usize> = free
                    .iter()
                    .copied()
                    .filter(|&q| {
                        self.owner[q] == Some(seat)
                            && drawn_at[q] < t
                            && !filled[q]
                            && not_kind[q] != Some(tile)
                    })
                    .collect();
                let Some(k) = pool.iter().position(|&x| x == tile) else {
                    continue 'attempt;
                };
                let Some(&q) = open.choose(rng) else {
                    continue 'attempt;
                };
                pool.remove(k);
                wall[q] = tile;
                filled[q] = true;
            }
            // The rest at random; no bonus tile goes to a drawn position.
            pool.shuffle(rng);
            let (bonus, plain): (Vec<Tile>, Vec<Tile>) =
                pool.into_iter().partition(|t| t.is_bonus());
            let mut plain = plain;
            let drawn: Vec<usize> = free
                .iter()
                .copied()
                .filter(|&q| !filled[q] && self.owner[q].is_some())
                .collect();
            for &q in &drawn {
                let Some(k) = plain.iter().position(|&x| Some(x) != not_kind[q]) else {
                    continue 'attempt;
                };
                wall[q] = plain.swap_remove(k);
            }
            let mut rest: Vec<Tile> = plain.into_iter().chain(bonus).collect();
            rest.shuffle(rng);
            for &q in free.iter().filter(|&&q| self.owner[q].is_none()) {
                wall[q] = rest.pop().expect("as many tiles as positions");
            }
            debug_assert!(rest.is_empty());
            let mut pending = Vec::new();
            if self
                .replay_upto(&wall, &Cache::new(), &mut pending, 0, 1.0)
                .is_some()
            {
                return Some(wall);
            }
        }
        None
    }
}
