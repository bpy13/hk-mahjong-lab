//! The other seats' hidden tiles, sampled one seat at a time from what the
//! observer saw (`docs/study-results/2026-12-15-answer-key.md`).
//!
//! The weight of a layout ([`crate::record`]) is a product of factors, and each
//! factor reads one seat's own tiles at one moment. So the weight splits by
//! seat: given the public story, what one seat held and drew can be judged
//! without knowing what the other two held. The seats are tied together only
//! by the count of each tile kind.
//!
//! For one seat this module
//!
//! * draws a **final hand** (the seat's concealed tiles now) from a stated
//!   distribution with a known chance ([`HandDist`]);
//! * fills in the seat's hidden draws **backward in time** ([`Seat::backward`]):
//!   the tile a draw brought is one of the tiles held just after it, and the
//!   hand before the draw is the hand after it without that tile. Tiles the
//!   seat gave up later (discards from the hand, the tiles of its melds) go
//!   back into the hand on the way;
//! * prices every choice of the seat on the way with the model
//!   ([`Seat::own_factor`], [`Seat::window_factor`]): the same factors
//!   [`Record::replay`] finds for a whole wall, built from a **base layout**
//!   ([`Base`]) that is made from public facts only.
//!
//! Nothing here reads a hidden tile of the real wall: [`Base::new`] starts
//! from [`Record::free_layout`], and the only real tiles used are the ones the
//! record marks as known to the observer (`Record::pinned`). A record made
//! with [`Record::without_marks`] does not say how a discard was thrown
//! (straight from the draw or from the hand); then no draw of another seat is
//! known or ruled out by the discard that followed it.
//!
//! # The population
//!
//! One fair hand a try costs too many tries late in a hand, so
//! [`Seat::population`] carries many hands at once through the seat's story,
//! newest choice first. At each choice the hands are counted by that choice's
//! factor (brought in by degrees when it is harsh), drawn again by their
//! counts, and then moved by steps that leave the target unchanged: one tile
//! exchanged, the tile of one draw changed, two kinds changing places. The
//! guide that seeded the hands is taken off again turn by turn, so at the end
//! the hands follow the seat's own target alone. A run also states the whole
//! weight it found ([`PopStats::log_z`]); its mean over runs is exact, so a
//! few runs of one seat are put together each by its weight.
//!
//! # The exact list
//!
//! Where a seat's hands are few (one concealed tile: at most 34 hands)
//! [`Seat::exact`] sums every story of every hand. [`Seat::listed`] gives the
//! whole list as lines, each hand counted by that sum, so such a seat needs
//! no sampling; and the population is checked against the list.
//!
//! # From one decision to the next
//!
//! A review needs the hands at every decision of a hand, and a population
//! made afresh at each costs too much for a phone. [`Seat::carry`] takes the
//! lines of the player's last decision ([`Kept`]) and plays them forward
//! through what the seat did since. The factors already priced are handed on
//! ([`Factors`]), so only the new choices cost a look at the model. It is an
//! experiment for the review, not part of the answer key.
//!
//! A seat that throws a tile from its hand keeps the tile it drew, and
//! nothing says which kind that was. By default the step draws it by the
//! copies still unseen; most such draws do not fit the throw, and the line
//! then counts for little. With [`Seat::adapt`] the step asks the model about
//! every kind first and draws the kind by its copies times the chance of what
//! the seat chose with it in hand. Either way the line's count is divided by
//! the chance of the kind drawn, so the counts mean the same.
//!
//! # Three seats together
//!
//! Hands drawn seat by seat ignore that the seats share the tiles.
//! [`coupling`] is how much more often three hands lie together than their
//! own weights say, [`join`] draws triples of lines by it (every triple is
//! summed, so the draw is exact for the lines given), and [`assemble`] writes
//! a triple into a whole wall. [`fitting_pairs`] lists the pairs of two seats' lines
//! that fit, for a stand-in where small populations leave no triple that fits
//! (the third seat is then drawn again from the tiles a pair leaves).
//!
//! # Without the mark
//!
//! A record made with [`Record::without_marks`] leaves open how each discard
//! was thrown. A model that reads that mark of every seat then ties the seats
//! together a second way: a seat's factor depends on the other seats' hidden
//! draws. The lines still price every factor on the base layout's marks, so
//! they are proposals, and [`reweigh`] draws the joined layouts again by their
//! whole weight on their own marks ([`Record::log_weight`]).

use crate::model::{pack8, Model, Public};
use crate::record::{Cache, Outcome, Record, WALL};
use mahjong_games::Game;
use mahjong_hk::{Action, Event, MeldKind, RuleSet, State};
use mahjong_tiles::{Tile, TileCounts, NUM_KINDS};
use rand::Rng;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::OnceLock;

/// Where each seat's dealt tiles start in the wall (`docs/rules/hk.md` §3.2).
const DEAL_START: [usize; 5] = [0, 14, 27, 40, 53];

fn is_win(a: Action) -> bool {
    matches!(a, Action::Win | Action::SelfDrawnWin)
}

fn in_window(s: &State) -> bool {
    matches!(s.phase_name(), "claim" | "rob")
}

/// One step of a seat's own story, in the order it happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// The seat drew the tile at wall position `pos`. `known`: the kind is
    /// public (the tile was thrown at once). `not`: a kind it cannot be (the
    /// seat threw that kind from its hand straight after the draw, and the
    /// engine throws the drawn tile when it is the kind named).
    Draw {
        pos: usize,
        known: Option<Tile>,
        not: Option<Tile>,
    },
    /// The seat gave up a tile from its concealed hand.
    Give(Tile),
    /// The seat's turn decision of record item `item`. `draw`: the step (index
    /// in the script) of the draw the turn began with, if it began with one.
    Turn { item: usize, draw: Option<usize> },
    /// The seat's declaration in the window after record item `item`.
    Window { item: usize },
}

/// A consistent layout made from public facts, replayed once: the states the
/// factors are built from and every seat's script.
pub struct Base {
    /// The layout ([`Record::free_layout`]).
    pub wall: Vec<Tile>,
    /// The state before each record item's action, in this layout.
    pub before: Vec<State>,
    /// Each seat's story (empty for the observer).
    pub scripts: [Vec<Op>; 4],
    /// Each seat's dealt positions whose tile the observer has not seen.
    pub deal: [Vec<usize>; 4],
    /// Each seat's number of concealed tiles at the decision.
    pub size: [usize; 4],
    /// The state at the decision, in this layout.
    pub end: State,
}

impl Base {
    /// A base layout for `rec`. The error says why none was found.
    pub fn new<R: Rng + ?Sized>(rec: &Record, rng: &mut R) -> Result<Base, String> {
        let wall = rec
            .free_layout(rng, 20_000)
            .ok_or("no layout fits the public facts in 20,000 tries")?;
        let obs = rec.observer;
        let mut s = State::from_wall(rec.rules, wall.clone());
        let mut scripts: [Vec<Op>; 4] = Default::default();
        let (mut front, mut back) = (DEAL_START[4], WALL);
        let mut seen = 0usize;
        let mut fresh = [false; 4];
        let mut last_draw: [Option<usize>; 4] = [None; 4];
        let mut last_discard: Option<Tile> = None;
        let mut before = Vec::with_capacity(rec.items.len());

        let mut absorb = |s: &State,
                          seen: &mut usize,
                          scripts: &mut [Vec<Op>; 4],
                          last_draw: &mut [Option<usize>; 4]| {
            let ev = s.events();
            for e in &ev[*seen..] {
                match *e {
                    Event::Draw { seat, replacement } => {
                        let pos = if replacement {
                            back -= 1;
                            back
                        } else {
                            front += 1;
                            front - 1
                        };
                        let seat = seat as usize;
                        fresh[seat] = true;
                        if seat == obs {
                            continue;
                        }
                        if rec.pinned[pos] {
                            if !rec.wall[pos].is_bonus() {
                                scripts[seat].push(Op::Draw {
                                    pos,
                                    known: Some(rec.wall[pos]),
                                    not: None,
                                });
                                last_draw[seat] = Some(scripts[seat].len() - 1);
                            }
                        } else {
                            scripts[seat].push(Op::Draw {
                                pos,
                                known: None,
                                not: None,
                            });
                            last_draw[seat] = Some(scripts[seat].len() - 1);
                        }
                    }
                    Event::Discard {
                        seat,
                        tile,
                        from_hand,
                    } => {
                        let seat = seat as usize;
                        if seat != obs {
                            // (the base layout's own mark; read only if the record reads it)
                            if rec.marks && from_hand && fresh[seat] {
                                if let Some(ix) = last_draw[seat] {
                                    if let Op::Draw {
                                        known: None, not, ..
                                    } = &mut scripts[seat][ix]
                                    {
                                        *not = Some(tile);
                                    }
                                }
                            }
                            scripts[seat].push(Op::Give(tile));
                        }
                        fresh[seat] = false;
                        last_discard = Some(tile);
                    }
                    Event::Claim { seat, meld, .. } => {
                        let seat = seat as usize;
                        let mut tiles = meld.tiles();
                        let claimed = last_discard.unwrap_or(meld.tile);
                        if let Some(k) = tiles.iter().position(|&x| x == claimed) {
                            tiles.remove(k);
                        }
                        if seat != obs {
                            for x in tiles {
                                scripts[seat].push(Op::Give(x));
                            }
                        }
                        fresh[seat] = false;
                    }
                    Event::ConcealedKong { seat, tile } => {
                        let seat = seat as usize;
                        if seat != obs {
                            for _ in 0..4 {
                                scripts[seat].push(Op::Give(tile));
                            }
                        }
                        fresh[seat] = false;
                    }
                    Event::AddedKong { seat, tile } => {
                        let seat = seat as usize;
                        if seat != obs {
                            scripts[seat].push(Op::Give(tile));
                        }
                        fresh[seat] = false;
                    }
                    _ => {}
                }
            }
            *seen = ev.len();
        };

        absorb(&s, &mut seen, &mut scripts, &mut last_draw);
        for (i, it) in rec.items.iter().enumerate() {
            let p = s.current_player().ok_or("the hand ended early")?;
            if p != it.seat as usize || in_window(&s) {
                return Err(format!("item {i}: the wrong seat is asked"));
            }
            if p != obs && s.phase_name() == "turn" {
                let draw = s.last_drawn().and(last_draw[p]);
                scripts[p].push(Op::Turn { item: i, draw });
            }
            before.push(s.clone());
            s.apply(it.action);
            if it.open {
                // The discard the player is asked about has left its hand.
                absorb(&s, &mut seen, &mut scripts, &mut last_draw);
                break;
            }
            for (q, script) in scripts.iter_mut().enumerate() {
                if q != p && q != obs {
                    script.push(Op::Window { item: i });
                }
            }
            while in_window(&s) {
                let q = s.current_player().ok_or("the hand ended in a window")?;
                let a = if q == obs {
                    it.observer_declared.ok_or(format!(
                        "item {i}: the player was asked with no answer on record"
                    ))?
                } else {
                    match it.outcome {
                        Outcome::Claim { seat, action } if seat as usize == q => action,
                        _ => Action::Pass,
                    }
                };
                s.apply(a);
            }
            absorb(&s, &mut seen, &mut scripts, &mut last_draw);
        }
        let mut deal: [Vec<usize>; 4] = Default::default();
        let mut size = [0usize; 4];
        for seat in 0..4 {
            if seat == obs {
                continue;
            }
            deal[seat] = (DEAL_START[seat]..DEAL_START[seat + 1])
                .filter(|&q| !rec.pinned[q])
                .collect();
            size[seat] = s.hand(seat).total();
            let (mut drawn, mut given) = (0usize, 0usize);
            for op in &scripts[seat] {
                match op {
                    Op::Draw { .. } => drawn += 1,
                    Op::Give(_) => given += 1,
                    _ => {}
                }
            }
            if deal[seat].len() + drawn != size[seat] + given {
                return Err(format!(
                    "seat {seat}: {} dealt + {drawn} drawn is not {} held + {given} given up",
                    deal[seat].len(),
                    size[seat]
                ));
            }
        }
        Ok(Base {
            wall,
            before,
            scripts,
            deal,
            size,
            end: s,
        })
    }
}

/// The log of the sum of the numbers whose logs are `x` (`-inf` for none).
fn log_sum(x: &[f64]) -> f64 {
    let top = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top == f64::NEG_INFINITY {
        return top;
    }
    top + x.iter().map(|v| (v - top).exp()).sum::<f64>().ln()
}

/// The natural log of `n!`.
pub fn ln_fact(n: usize) -> f64 {
    // The sampler asks for the first few again and again.
    static FIRST: OnceLock<[f64; 64]> = OnceLock::new();
    let sum = |n: usize| (2..=n).map(|k| (k as f64).ln()).sum();
    match FIRST.get_or_init(|| std::array::from_fn(sum)).get(n) {
        Some(&x) => x,
        None => sum(n),
    }
}

/// A distribution over hands of a fixed size: each kind's count has its own
/// weights, and the hand is drawn with chance proportional to their product,
/// given the size. Draws are exact and so is the chance of any hand.
#[derive(Clone)]
pub struct HandDist {
    t: [[f64; 5]; NUM_KINDS],
    /// The logs of `t`.
    ln_t: [[f64; 5]; NUM_KINDS],
    /// `z[k][r]`: the total weight of the ways kinds `k..` hold `r` tiles.
    z: Vec<[f64; 15]>,
    size: usize,
}

impl HandDist {
    /// The distribution with weights `t` (a count above `cap` of its kind is
    /// impossible) over hands of `size` tiles. `None` if no hand fits.
    pub fn new(t: &[[f64; 5]; NUM_KINDS], cap: &TileCounts, size: usize) -> Option<HandDist> {
        if size > 14 {
            return None;
        }
        let mut t = *t;
        for (k, row) in t.iter_mut().enumerate() {
            for (c, x) in row.iter_mut().enumerate() {
                if c > cap.0[k] as usize || !x.is_finite() || *x < 0.0 {
                    *x = 0.0;
                }
            }
        }
        let mut z = vec![[0.0f64; 15]; NUM_KINDS + 1];
        z[NUM_KINDS][0] = 1.0;
        for k in (0..NUM_KINDS).rev() {
            for r in 0..=size {
                let mut sum = 0.0;
                for c in 0..=r.min(4) {
                    sum += t[k][c] * z[k + 1][r - c];
                }
                z[k][r] = sum;
            }
        }
        let ln_t = t.map(|row| row.map(f64::ln));
        (z[0][size] > 0.0).then_some(HandDist { t, ln_t, z, size })
    }

    /// The exact prior of one seat's hand when `cap` copies of each kind are
    /// hidden: every set of `size` hidden tiles is as likely as any other.
    pub fn prior(cap: &TileCounts, size: usize) -> Option<HandDist> {
        const CHOOSE: [[f64; 5]; 5] = [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 1.0, 0.0, 0.0],
            [1.0, 3.0, 3.0, 1.0, 0.0],
            [1.0, 4.0, 6.0, 4.0, 1.0],
        ];
        let mut t = [[0.0; 5]; NUM_KINDS];
        for (k, row) in t.iter_mut().enumerate() {
            *row = CHOOSE[(cap.0[k] as usize).min(4)];
        }
        HandDist::new(&t, cap, size)
    }

    /// A hand and the log of its chance.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> (TileCounts, f64) {
        let mut h = TileCounts::new();
        let mut left = self.size;
        let mut logq = 0.0;
        for k in 0..NUM_KINDS {
            let total = self.z[k][left];
            let mut x = rng.gen::<f64>() * total;
            let mut pick = 0usize;
            let mut found = false;
            for c in 0..=left.min(4) {
                let w = self.t[k][c] * self.z[k + 1][left - c];
                if w <= 0.0 {
                    continue;
                }
                pick = c;
                found = true;
                if x < w {
                    break;
                }
                x -= w;
            }
            debug_assert!(found);
            let w = self.t[k][pick] * self.z[k + 1][left - pick];
            logq += (w / total).ln();
            h.0[k] = pick as u8;
            left -= pick;
        }
        (h, logq)
    }

    /// How much heavier the hand gets when kind `k` goes from `c` copies to
    /// one more (0 when it cannot).
    pub fn step(&self, k: usize, c: usize) -> f64 {
        if c >= 4 || self.t[k][c] <= 0.0 {
            return 0.0;
        }
        self.t[k][c + 1] / self.t[k][c]
    }

    /// The log of the chance of `h` (`-inf` if it cannot be drawn).
    pub fn log_q(&self, h: &TileCounts) -> f64 {
        if h.total() != self.size {
            return f64::NEG_INFINITY;
        }
        let mut lw = 0.0;
        for k in 0..NUM_KINDS {
            let c = h.0[k] as usize;
            if c > 4 {
                return f64::NEG_INFINITY;
            }
            lw += self.ln_t[k][c];
        }
        lw - self.z[0][self.size].ln()
    }
}

/// Where [`Seat::population`]'s first hands come from: several [`HandDist`]s
/// mixed, each with a share. Draws are exact and so is the chance of any
/// hand. The first part also proposes the tile a hand takes in an exchange,
/// so it must give every hand that can be held a chance.
#[derive(Clone)]
pub struct Guide {
    /// The log of each part's share, and the part.
    parts: Vec<(f64, HandDist)>,
}

impl Guide {
    /// `parts`: each distribution with its share (any positive numbers; they
    /// are scaled to sum to 1). `None` with no part.
    pub fn new(parts: Vec<(f64, HandDist)>) -> Option<Guide> {
        let total: f64 = parts.iter().map(|p| p.0).filter(|x| *x > 0.0).sum();
        let parts: Vec<(f64, HandDist)> = parts
            .into_iter()
            .filter(|p| p.0 > 0.0)
            .map(|(w, d)| ((w / total).ln(), d))
            .collect();
        (!parts.is_empty()).then_some(Guide { parts })
    }

    /// A hand and the log of its chance.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> (TileCounts, f64) {
        let mut x = rng.gen::<f64>();
        let mut at = self.parts.len() - 1;
        for (i, p) in self.parts.iter().enumerate() {
            let w = p.0.exp();
            if x < w {
                at = i;
                break;
            }
            x -= w;
        }
        let h = self.parts[at].1.sample(rng).0;
        (h, self.log_q(&h))
    }

    /// The log of the chance of `h`.
    pub fn log_q(&self, h: &TileCounts) -> f64 {
        let terms: Vec<f64> = self.parts.iter().map(|p| p.0 + p.1.log_q(h)).collect();
        log_sum(&terms)
    }

    /// The first part's [`HandDist::step`].
    pub fn step(&self, k: usize, c: usize) -> f64 {
        self.parts[0].1.step(k, c)
    }

    /// How many parts are mixed.
    pub fn len(&self) -> usize {
        self.parts.len()
    }

    /// Never: a guide has at least one part.
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
}

impl From<HandDist> for Guide {
    fn from(d: HandDist) -> Guide {
        Guide {
            parts: vec![(0.0, d)],
        }
    }
}

/// One seat's hidden tiles in full: its hand now and what every hidden draw
/// brought, with the terms of its weight.
#[derive(Clone, Debug)]
pub struct Line {
    /// The concealed hand at the decision.
    pub hand: TileCounts,
    /// The kind at each hidden drawn position (not the dealt ones).
    pub draws: Vec<(usize, Tile)>,
    /// The dealt tiles the observer has not seen, as counts.
    pub deal: TileCounts,
    /// The sum of the log factors of the seat's choices.
    pub log_like: f64,
    /// The log chance of the draws chosen, given the hand.
    pub log_prop: f64,
    /// The log of the number of orders the dealt tiles can lie in.
    pub log_mult: f64,
}

/// Counters of one seat's sampler.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeatStats {
    /// Network calls made (with `look` above 1, also those for factors
    /// priced ahead that no line used in the end).
    pub evals: usize,
    /// Factors answered from the cache.
    pub hits: usize,
    /// Window factors computed for which the acting seat's own hand had to
    /// change (see [`Seat::window_factor`]); like `evals`, a count of work.
    pub fallbacks: usize,
    /// Those of them in which the discard's drawn-or-from-hand mark could not
    /// be kept.
    pub unmarked: usize,
    /// A listed seat's count of the states its exact sum would visit
    /// ([`Seat::exact_size`]); 0 if it was not counted, the cap if past it.
    pub exact_states: usize,
    /// The count passed [`Seat::list_cap`]: the seat was not listed.
    pub exact_over: bool,
    /// Network calls priced without building the guessed hand's state (the
    /// shortcuts of [`Model::fast`]). They count among `evals` too.
    pub shortcuts: usize,
}

/// What [`Seat::carry`] keeps of one line from one decision of a hand to the
/// next.
#[derive(Clone, Debug)]
pub struct Kept {
    /// The concealed hand at the decision.
    pub hand: TileCounts,
    /// The kind each hidden draw brought, newest first.
    pub picks: Vec<u8>,
    /// The sum of the log factors of the seat's choices.
    pub like: f64,
    /// The log of how often the line counts.
    pub lw: f64,
}

impl Kept {
    /// Of a line of [`Seat::population`] or [`Seat::carry`] (their draws are
    /// in the order the kinds were picked: newest first) that counts
    /// `exp(lw)` times.
    pub fn new(line: &Line, lw: f64) -> Kept {
        Kept {
            hand: line.hand,
            picks: line.draws.iter().map(|d| d.1.index()).collect(),
            like: line.log_like,
            lw,
        }
    }
}

/// The factors one seat's sampler has priced. A factor reads the seat's own
/// tiles and the public story up to its choice, so the sampler of the same
/// seat at a later decision of the same hand can use them again
/// ([`Seat::with_factors`]).
#[derive(Default)]
pub struct Factors(Priced);

/// The sampler of one seat's hidden tiles (see the module docs).
pub struct Seat<'a> {
    pub rec: &'a Record,
    pub model: &'a Model,
    pub base: &'a Base,
    pub seat: usize,
    priced: Priced,
    /// The lean way's kept work of the public part, by seen choice: the item,
    /// and whether the factor is of the window after it ([`Seat::settle`]).
    pubs: HashMap<(u32, bool), Public>,
    pub stats: SeatStats,
    /// How many factors not yet cached [`Seat::eval`] puts through the
    /// network at once ([`Seat::prefetch`]); a stage of
    /// [`Seat::population`] puts those of all its lines through together.
    /// 1 (the default): one at a time. The values are the same either way,
    /// bit for bit; a larger batch costs less a call but may price factors
    /// past the point where a walk stops.
    pub look: usize,
    /// [`Seat::listed`] first counts the states [`Seat::exact`] would visit
    /// ([`Seat::exact_size`], no network call) and lists nothing past this
    /// many: the caller samples the seat then. Without the drawn-tile mark a
    /// seat down to one concealed tile can need millions, each a network call
    /// or more. `usize::MAX` (the default): no cap.
    pub list_cap: usize,
    /// Whether [`Seat::carry`] prices a hidden draw that the hand does not
    /// need for what the seat gives up next: every kind the draw may have
    /// brought is weighed by the seat's choices up to its next draw, and the
    /// kind is drawn by those weights (module docs, "From one decision to the
    /// next"). `false` (the default): such a draw takes a kind by the copies
    /// still unseen alone.
    pub adapt: bool,
}

/// The cache of priced factors.
type Priced = HashMap<Key, f64, BuildHasherDefault<KeyHasher>>;

/// What identifies a factor in the cache, packed: the item, the hand (three
/// bits a kind), and the tile drawn (63: none) or that the factor is of the
/// window after the item (64). A sampler keeps up to a million of them.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key(u64, u64);

impl Key {
    /// Of a turn factor.
    fn own(item: usize, hand: &TileCounts, drawn: Option<Tile>) -> Key {
        Key::new(item, hand, drawn.map_or(63, |t| t.index()))
    }

    /// Of a window factor.
    fn win(item: usize, hand: &TileCounts) -> Key {
        Key::new(item, hand, 64)
    }

    fn new(item: usize, hand: &TileCounts, tag: u8) -> Key {
        debug_assert!(item < 1 << 16 && hand.0.iter().all(|&c| c < 8));
        let c = &hand.0;
        let last = u64::from(c[32]) | u64::from(c[33]) << 3;
        Key(
            pack8(&c[..8]) | pack8(&c[8..16]) << 24 | (item as u64) << 48,
            pack8(&c[16..24]) | pack8(&c[24..32]) << 24 | last << 48 | u64::from(tag) << 54,
        )
    }
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0);
        state.write_u64(self.1);
    }
}

/// A cheap hasher for [`Key`]: the default one took longer than the rest of a
/// look-up.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        // The map also reads the low half, whose bits mix least.
        self.0 ^ self.0 >> 32
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, k: u64) {
        self.0 = (self.0.rotate_left(32) ^ k).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// One walk of [`Seat::eval`]: its arguments.
#[derive(Clone, Copy)]
pub struct Walk<'p> {
    pub hand: TileCounts,
    pub picks: &'p [u8],
    pub upto: usize,
    pub mid: usize,
    pub phi: f64,
    pub floor: f64,
}

/// A factor a walk will ask that the cache does not hold yet.
#[derive(Clone, Copy)]
enum Miss {
    /// The turn at an item, with the hand and the tile drawn.
    Own(usize, TileCounts, Option<Tile>),
    /// The window after an item, with the hand.
    Win(usize, TileCounts),
}

/// The kinds a seat may not throw right after claiming `claimed` into a meld
/// of `kind` that starts at `low`, as a mask (bit = tile index): the engine's
/// own rule (`mahjong_hk::state`), which it keeps to itself.
fn claim_ban(claimed: Tile, kind: MeldKind, low: Tile) -> u64 {
    let bit = |t: Tile| 1u64 << t.index();
    let mut ban = bit(claimed);
    if kind == MeldKind::Chow {
        let other_end = if claimed == low {
            low.offset(3)
        } else if Some(claimed) == low.offset(2) {
            low.offset(-1)
        } else {
            None
        };
        if let Some(t) = other_end {
            ban |= bit(t);
        }
    }
    ban
}

/// Whether a shortcut's price is the one the state gives: the same value, or
/// the same hand, drawn tile, legal moves and reading.
fn same_price(fast: &Price, slow: &Price) -> bool {
    match (fast, slow) {
        (Price::Known(a), Price::Known(b)) => a.to_bits() == b.to_bits(),
        (Price::Lean(hand, drawn, legal, read), Price::Net(st, l2, r2)) => {
            let me = st.current_player().expect("a decision");
            st.hand(me) == hand && st.last_drawn() == *drawn && legal == l2 && read == r2
        }
        _ => false,
    }
}

/// How a factor is read from the network's log-probabilities of the legal moves.
#[derive(Clone, Copy, PartialEq)]
enum Read {
    /// The log-probability of the move at this index.
    Move(usize),
    /// The log of the probability of declaring neither a pung nor a kong.
    NotMeld,
}

/// A factor's value, or the state the network must be asked about (boxed:
/// a state is large).
enum Price {
    Known(f64),
    Net(Box<State>, Vec<Action>, Read),
    /// The lean way's shortcut: no state, only the guessed hand, the tile
    /// drawn and the legal moves.
    Lean(TileCounts, Option<Tile>, Vec<Action>, Read),
}

/// The factor `read` asks for, from the log-probabilities `lp` of `legal`.
fn read_lp(read: Read, legal: &[Action], lp: &[f64]) -> f64 {
    match read {
        Read::Move(i) => lp[i],
        Read::NotMeld => legal
            .iter()
            .zip(lp)
            .filter(|(a, _)| !matches!(a, Action::Pung | Action::ClaimKong))
            .map(|(_, l)| l.exp())
            .sum::<f64>()
            .ln(),
    }
}

impl<'a> Seat<'a> {
    pub fn new(rec: &'a Record, model: &'a Model, base: &'a Base, seat: usize) -> Seat<'a> {
        Seat {
            rec,
            model,
            base,
            seat,
            priced: Priced::default(),
            pubs: HashMap::new(),
            stats: SeatStats::default(),
            look: 1,
            list_cap: usize::MAX,
            adapt: false,
        }
    }

    /// A sampler that starts with the factors an earlier sampler of the same
    /// seat priced, at an earlier decision of the same hand.
    pub fn with_factors(
        rec: &'a Record,
        model: &'a Model,
        base: &'a Base,
        seat: usize,
        factors: Factors,
    ) -> Seat<'a> {
        Seat {
            rec,
            model,
            base,
            seat,
            priced: factors.0,
            // Not handed on: a new base layout has its own marks of the
            // seat's own discards, so the public inputs are its own.
            pubs: HashMap::new(),
            stats: SeatStats::default(),
            look: 1,
            list_cap: usize::MAX,
            adapt: false,
        }
    }

    /// The factors priced so far, to hand on.
    pub fn into_factors(self) -> Factors {
        Factors(self.priced)
    }

    /// The log factor of the seat's turn decision at `item` when it holds
    /// `hand` (the drawn tile included) and drew `drawn`: the model's log
    /// chance of the recorded action; 0 when there was no choice; `-inf` when
    /// the hand cannot do what the record says or could have won.
    pub fn own_factor(&mut self, item: usize, hand: &TileCounts, drawn: Option<Tile>) -> f64 {
        let key = Key::own(item, hand, drawn);
        if let Some(&v) = self.priced.get(&key) {
            self.stats.hits += 1;
            return v;
        }
        let v = self.own_uncached(item, hand, drawn);
        self.priced.insert(key, v);
        v
    }

    fn own_uncached(&mut self, item: usize, hand: &TileCounts, drawn: Option<Tile>) -> f64 {
        let p = self.own_price(item, hand, drawn);
        self.settle(p, (item as u32, false))
    }

    /// What [`Seat::own_factor`] is, or what the network must be asked for it.
    fn own_price(&self, item: usize, hand: &TileCounts, drawn: Option<Tile>) -> Price {
        if self.model.fast() {
            if let Some(p) = self.own_price_fast(item, hand, drawn) {
                if self.model.checks() {
                    let q = self.own_price_state(item, hand, drawn);
                    assert!(
                        same_price(&p, &q),
                        "turn of item {item}: the shortcut differs"
                    );
                }
                return p;
            }
        }
        self.own_price_state(item, hand, drawn)
    }

    /// [`Seat::own_price`] without building a state, for the lean way. `None`
    /// where only the state can tell: the first guessed hand of a seen choice,
    /// a complete hand after a draw, a turn that began neither with a draw
    /// nor with the seat's own claim of a pung or chow.
    fn own_price_fast(&self, item: usize, hand: &TileCounts, drawn: Option<Tile>) -> Option<Price> {
        let public = self.pubs.get(&(item as u32, false))?;
        let st0 = &self.base.before[item];
        if st0.phase_name() != "turn" {
            return None;
        }
        let seat = st0.current_player()?;
        let base_drawn = st0.last_drawn();
        let events = st0.events();
        // The ban on the first discard after a claim; `None` after a draw.
        let ban = match events.last() {
            Some(&Event::Draw { seat: p, .. }) if p as usize == seat && base_drawn.is_some() => {
                None
            }
            Some(&Event::Claim { seat: p, meld, .. })
                if p as usize == seat && meld.kind != MeldKind::Kong && base_drawn.is_none() =>
            {
                let claimed = events[..events.len() - 1]
                    .iter()
                    .rev()
                    .find_map(|e| match *e {
                        Event::Discard { tile, .. } => Some(tile),
                        _ => None,
                    })?;
                Some(claim_ban(claimed, meld.kind, meld.tile))
            }
            _ => return None,
        };
        let no = Some(Price::Known(f64::NEG_INFINITY));
        // What `State::with_hand` asks of the hand.
        if hand.total() != st0.hand(seat).total() {
            return no;
        }
        match (base_drawn, drawn) {
            (Some(_), Some(d)) if !d.is_bonus() && hand[d] > 0 => {}
            (None, None) => {}
            _ => return no,
        }
        if !public.fits(hand) {
            return no;
        }
        let melds = st0.melds(seat);
        // After a draw a complete hand may win: the state settles that.
        if ban.is_none() && mahjong_hk::hand::is_complete(hand, melds.len()) {
            return None;
        }
        let mut legal = Vec::with_capacity(16);
        if st0.wall_remaining() > 0 {
            legal.extend(
                hand.kinds()
                    .filter(|&t| hand[t] == 4)
                    .map(Action::ConcealedKong),
            );
            for m in melds.iter() {
                if m.kind == MeldKind::Pung && hand[m.tile] > 0 {
                    legal.push(Action::AddedKong(m.tile));
                }
            }
        }
        let bit = |t: Tile| 1u64 << t.index();
        let mut ban = ban.unwrap_or(0);
        if hand.kinds().all(|t| ban & bit(t) != 0) {
            ban = 0;
        }
        legal.extend(
            hand.kinds()
                .filter(|&t| ban & bit(t) == 0)
                .map(Action::Discard),
        );
        let a = self.rec.items[item].action;
        let Some(i) = legal.iter().position(|&x| x == a) else {
            return no;
        };
        if legal.len() < 2 {
            return Some(Price::Known(0.0));
        }
        Some(Price::Lean(*hand, drawn, legal, Read::Move(i)))
    }

    /// [`Seat::own_price`] from the state the guessed hand makes.
    fn own_price_state(&self, item: usize, hand: &TileCounts, drawn: Option<Tile>) -> Price {
        let Some(st) = self.base.before[item].with_hand(*hand, drawn) else {
            return Price::Known(f64::NEG_INFINITY);
        };
        let legal = st.legal_actions_vec();
        let a = self.rec.items[item].action;
        if !legal.contains(&a) {
            return Price::Known(f64::NEG_INFINITY);
        }
        if legal.len() < 2 {
            return Price::Known(0.0);
        }
        if legal.iter().any(|&x| is_win(x)) {
            return Price::Known(if is_win(a) { 0.0 } else { f64::NEG_INFINITY });
        }
        let i = legal.iter().position(|&x| x == a).expect("checked above");
        Price::Net(Box::new(st), legal, Read::Move(i))
    }

    /// The value of a priced factor, asking the network if it must.
    /// `choice` names the seen choice: the item, and whether the factor is of
    /// the window after it. The lean way keeps the public part's work by it.
    fn settle(&mut self, p: Price, choice: (u32, bool)) -> f64 {
        match p {
            Price::Known(v) => v,
            Price::Net(st, legal, read) => {
                self.stats.evals += 1;
                let lp = if self.model.lean() {
                    let model = self.model;
                    let public = self.pubs.entry(choice).or_insert_with(|| model.public(&st));
                    model.log_probs_lean(public, &st, &legal)
                } else {
                    self.model.log_probs(&st, &legal)
                };
                read_lp(read, &legal, &lp)
            }
            Price::Lean(hand, drawn, legal, read) => {
                self.stats.evals += 1;
                self.stats.shortcuts += 1;
                let public = self.pubs.get(&choice).expect("a shortcut's seen choice");
                let lp = self.model.log_probs_lean_at(public, &hand, drawn, &legal);
                read_lp(read, &legal, &lp)
            }
        }
    }

    /// The log factor of the seat's declaration in the window after `item`
    /// when it holds `hand`: as [`Record::replay`] counts it (a pass when
    /// nobody claimed, the claim it made, no pung or kong when the next seat's
    /// chow went through, anything when another seat's pung or kong did); 0
    /// when the seat was not asked; `-inf` when it could have won or could not
    /// make the claim it made.
    pub fn window_factor(&mut self, item: usize, hand: &TileCounts) -> f64 {
        // Most windows ask the seat nothing. That takes less time to see than
        // to look up, and kept they would fill most of the cache.
        if !self.may_be_asked(item, hand) {
            return self.not_asked(item);
        }
        let key = Key::win(item, hand);
        if let Some(&v) = self.priced.get(&key) {
            self.stats.hits += 1;
            return v;
        }
        let v = self.window_uncached(item, hand);
        self.priced.insert(key, v);
        v
    }

    /// The factor of a window in which the seat has nothing to declare: fine
    /// unless the record says that it claimed there.
    fn not_asked(&self, item: usize) -> f64 {
        match self.rec.items[item].outcome {
            Outcome::Claim { seat, .. } if seat as usize == self.seat => f64::NEG_INFINITY,
            _ => 0.0,
        }
    }

    /// The state in which the seat declares in the window after `item`, with
    /// `hand`: the base state before the action, the hidden tiles dealt again
    /// so that the seat holds `hand`, the action applied and the seats asked
    /// before it passed. `None`: the seat is not asked. The seat's view of
    /// such a state does not depend on where the other hidden tiles lie.
    fn window_state(&mut self, item: usize, hand: &TileCounts) -> Option<State> {
        let it = &self.rec.items[item];
        let (r, s, obs) = (it.seat as usize, self.seat, self.rec.observer);
        let st0 = &self.base.before[item];
        let mut hands = [*st0.hand(0), *st0.hand(1), *st0.hand(2), *st0.hand(3)];
        let mut wall = st0.wall().to_vec();
        let old = hands[s];
        if old.total() != hand.total() {
            return None;
        }
        let mut outgoing: Vec<Tile> = Vec::new();
        let mut incoming: Vec<Tile> = Vec::new();
        for t in Tile::all_kinds() {
            let (now, was) = (hand[t], old[t]);
            for _ in was..now {
                incoming.push(t);
            }
            for _ in now..was {
                outgoing.push(t);
            }
        }
        // The tile the action needs stays with the acting seat.
        let mut keep = TileCounts::new();
        match it.action {
            Action::Discard(t) | Action::AddedKong(t) => keep.add(t),
            Action::ConcealedKong(t) => {
                for _ in 0..4 {
                    keep.add(t);
                }
            }
            _ => {}
        }
        let mut from_actor = false;
        for (inc, out) in incoming.into_iter().zip(outgoing) {
            if let Some(i) = wall.iter().position(|&x| x == inc) {
                wall[i] = out;
                continue;
            }
            // Never the observer's hand: its tiles are known, and a hand the
            // seat could have held needs none of them.
            let other = (0..4).find(|&p| p != s && p != r && p != obs && hands[p][inc] > 0);
            if let Some(p) = other {
                hands[p].remove(inc);
                hands[p].add(out);
            } else if r != obs && hands[r][inc] > keep[inc] {
                hands[r].remove(inc);
                hands[r].add(out);
                from_actor = true;
            } else {
                return None;
            }
        }
        hands[s] = *hand;
        // Dealt again as the acting seat sees it: its own draw stays, so the
        // discard keeps its drawn-or-from-hand mark (the network reads the
        // marks of the last discards). If the acting seat's own hand had to
        // change, it is given that hand first, with a drawn tile that leaves
        // the mark as the record has it.
        let mut st = if from_actor {
            self.stats.fallbacks += 1;
            let thrown = match it.action {
                Action::Discard(t) | Action::AddedKong(t) | Action::ConcealedKong(t) => Some(t),
                _ => None,
            };
            let drawn = st0.last_drawn().and_then(|d| {
                if thrown == Some(d) || hands[r][d] > 0 {
                    Some(d)
                } else {
                    Tile::all_kinds().find(|&x| Some(x) != thrown && hands[r][x] > 0)
                }
            });
            let marked = if st0.last_drawn().is_some() == drawn.is_some() {
                st0.with_hand(hands[r], drawn)
            } else {
                None
            };
            match marked {
                Some(a) => a.redeal(r, &hands, wall),
                None => {
                    // No such drawn tile: dealt as the observer sees it, and
                    // the mark may differ. Counted, and not met so far.
                    self.stats.unmarked += 1;
                    st0.redeal(obs, &hands, wall)
                }
            }
        } else {
            st0.redeal(r, &hands, wall)
        };
        let mut legal = Vec::new();
        st.legal_actions(&mut legal);
        if !legal.contains(&it.action) {
            return None;
        }
        st.apply(it.action);
        while in_window(&st) {
            let p = st.current_player()?;
            if p == s {
                return Some(st);
            }
            st.apply(Action::Pass);
        }
        None
    }

    /// False only when the seat, holding `hand`, has nothing to declare in
    /// the window after `item`: no pair of the tile, no chow from the seat
    /// before it, and the tile does not complete its hand. A cheap test, so
    /// that most windows need no state.
    fn may_be_asked(&self, item: usize, hand: &TileCounts) -> bool {
        let it = &self.rec.items[item];
        let (t, thrown) = match it.action {
            Action::Discard(t) => (t, true),
            Action::AddedKong(t) => (t, false),
            _ => return true,
        };
        if hand[t] >= 4 || (thrown && hand[t] >= 2) {
            return true;
        }
        if thrown && (it.seat as usize + 1) % 4 == self.seat && t.is_suited() {
            let has = |d: i8| t.offset(d).is_some_and(|x| hand[x] > 0);
            if (has(-2) && has(-1)) || (has(-1) && has(1)) || (has(1) && has(2)) {
                return true;
            }
        }
        let total = hand.total();
        if total > 13 {
            return true;
        }
        let mut with = *hand;
        with.add(t);
        mahjong_hk::hand::is_complete(&with, (13 - total) / 3)
    }

    fn window_uncached(&mut self, item: usize, hand: &TileCounts) -> f64 {
        let p = self.window_price(item, hand);
        self.settle(p, (item as u32, true))
    }

    /// What [`Seat::window_factor`] is, or what the network must be asked for it.
    fn window_price(&mut self, item: usize, hand: &TileCounts) -> Price {
        if self.model.fast() && self.may_be_asked(item, hand) {
            if let Some(p) = self.window_price_fast(item, hand) {
                if self.model.checks() {
                    let q = self.window_price_state(item, hand);
                    assert!(
                        same_price(&p, &q),
                        "window after item {item}: the shortcut differs"
                    );
                }
                return p;
            }
        }
        self.window_price_state(item, hand)
    }

    /// [`Seat::window_price`] past its cheap test without building a state,
    /// for the lean way. `None` where only the state can tell: the first
    /// guessed hand of a seen choice, a window that no discard opened, a hand
    /// the tile completes, or a hand that needs a tile of the acting seat.
    fn window_price_fast(&self, item: usize, hand: &TileCounts) -> Option<Price> {
        let public = self.pubs.get(&(item as u32, true))?;
        let it = &self.rec.items[item];
        let Action::Discard(t) = it.action else {
            return None;
        };
        let (r, s, obs) = (it.seat as usize, self.seat, self.rec.observer);
        let st0 = &self.base.before[item];
        if r == s || obs == s || st0.phase_name() != "turn" || st0.current_player() != Some(r) {
            return None;
        }
        if hand.total() > 13 || hand[t] >= 4 {
            return None;
        }
        let mine = match it.outcome {
            Outcome::Claim { seat, action } if seat as usize == s => Some(action),
            _ => None,
        };
        let not_asked = || Some(Price::Known(self.not_asked(item)));
        let old = st0.hand(s);
        if old.total() != hand.total() {
            return not_asked();
        }
        // Each tile that comes into the hand must lie in the wall or with a
        // seat that is neither the acting one nor the observer. If one does
        // not, the state settles it.
        let (actor, seen) = (st0.hand(r), st0.hand(obs));
        for k in Tile::all_kinds() {
            if hand[k] > old[k] {
                let known = i32::from(actor[k]) + if obs != r { i32::from(seen[k]) } else { 0 };
                let free = i32::from(public.pool(k)) + i32::from(k == t) - known;
                if i32::from(hand[k]) > free {
                    return None;
                }
            }
        }
        let mut with = *hand;
        with.add(t);
        let melds = st0.melds(s).len();
        if mahjong_hk::hand::is_complete(&with, melds)
            || mahjong_hk::hand::is_complete(&with, (13 - hand.total()) / 3)
        {
            return None;
        }
        // The last discard allows only a win.
        if st0.wall_remaining() == 0 {
            return not_asked();
        }
        let bit = |x: Tile| 1u64 << x.index();
        let leaves = |used: &[Tile], ban: u64| {
            let mut rest = *hand;
            for &x in used {
                rest.remove(x);
            }
            let any = rest.kinds().any(|x| ban & bit(x) == 0);
            any
        };
        let mut legal = Vec::with_capacity(6);
        let have = hand[t];
        if have >= 2 && leaves(&[t, t], claim_ban(t, MeldKind::Pung, t)) {
            legal.push(Action::Pung);
        }
        if have >= 3 {
            legal.push(Action::ClaimKong);
        }
        if s == (r + 1) % 4 && t.is_suited() {
            for start in -2i8..=0 {
                let (Some(a), Some(b), Some(c)) =
                    (t.offset(start), t.offset(start + 1), t.offset(start + 2))
                else {
                    continue;
                };
                let tiles = [a, b, c];
                if tiles.iter().all(|&x| x == t || hand[x] > 0) {
                    let used: Vec<Tile> = tiles.iter().copied().filter(|&x| x != t).collect();
                    if leaves(&used, claim_ban(t, MeldKind::Chow, a)) {
                        legal.push(Action::Chow(a));
                    }
                }
            }
        }
        if legal.is_empty() {
            return not_asked();
        }
        legal.push(Action::Pass);
        let ask = |legal: Vec<Action>, a: Action| -> Price {
            let Some(i) = legal.iter().position(|&x| x == a) else {
                return Price::Known(f64::NEG_INFINITY);
            };
            if legal.len() < 2 {
                return Price::Known(0.0);
            }
            Price::Lean(*hand, None, legal, Read::Move(i))
        };
        Some(match it.outcome {
            Outcome::Nobody => ask(legal, Action::Pass),
            Outcome::Claim { action, .. } if mine.is_some() => ask(legal, action),
            Outcome::Claim {
                action: Action::Chow(_),
                ..
            } => {
                if legal
                    .iter()
                    .any(|a| matches!(a, Action::Pung | Action::ClaimKong))
                {
                    Price::Lean(*hand, None, legal, Read::NotMeld)
                } else {
                    Price::Known(0.0)
                }
            }
            Outcome::Claim { .. } => Price::Known(0.0),
        })
    }

    /// [`Seat::window_price`] from the state the guessed hand makes.
    fn window_price_state(&mut self, item: usize, hand: &TileCounts) -> Price {
        let outcome = self.rec.items[item].outcome;
        let s = self.seat;
        let mine = match outcome {
            Outcome::Claim { seat, action } if seat as usize == s => Some(action),
            _ => None,
        };
        let not_asked = Price::Known(self.not_asked(item));
        if !self.may_be_asked(item, hand) {
            return not_asked;
        }
        let Some(st) = self.window_state(item, hand) else {
            return not_asked;
        };
        let legal = st.legal_actions_vec();
        if legal.iter().any(|&a| is_win(a)) {
            return Price::Known(f64::NEG_INFINITY);
        }
        let ask_action = |st: State, legal: Vec<Action>, a: Action| -> Price {
            let Some(i) = legal.iter().position(|&x| x == a) else {
                return Price::Known(f64::NEG_INFINITY);
            };
            if legal.len() < 2 {
                return Price::Known(0.0);
            }
            Price::Net(Box::new(st), legal, Read::Move(i))
        };
        match outcome {
            Outcome::Nobody => ask_action(st, legal, Action::Pass),
            Outcome::Claim { action, .. } if mine.is_some() => ask_action(st, legal, action),
            Outcome::Claim {
                action: Action::Chow(_),
                ..
            } => {
                if legal
                    .iter()
                    .any(|a| matches!(a, Action::Pung | Action::ClaimKong))
                {
                    Price::Net(Box::new(st), legal, Read::NotMeld)
                } else {
                    Price::Known(0.0)
                }
            }
            Outcome::Claim { .. } => Price::Known(0.0),
        }
    }

    /// Puts the factors that [`Seat::eval`] will ask on `walks` and the cache
    /// does not hold yet, at most `cap` new ones a walk, through the network
    /// at once ([`Model::log_probs_batch`]) and caches them: the values
    /// `eval` would find one by one, bit for bit. A walk is followed no
    /// further than where `eval` surely stops (the factors cached put the
    /// sums below the floor; every factor is at most 0), but `eval` may stop
    /// sooner on a factor fetched here: those fetched after it are calls made
    /// for nothing, kept in the cache all the same.
    pub fn prefetch(&mut self, walks: &[Walk<'_>], cap: usize) {
        let mut misses = Vec::new();
        let mut seen = HashSet::default();
        for w in walks {
            self.misses(w, cap, &mut misses, &mut seen);
        }
        let mut ask: Vec<(Miss, Box<State>, Vec<Action>, Read)> = Vec::new();
        for m in misses {
            let p = match m {
                Miss::Own(item, h, d) => self.own_price(item, &h, d),
                Miss::Win(item, h) => self.window_price(item, &h),
            };
            let choice = match m {
                Miss::Own(item, ..) => (item as u32, false),
                Miss::Win(item, _) => (item as u32, true),
            };
            match p {
                Price::Known(v) => self.store(m, v),
                // The lean way prices one guessed hand at a time, in the
                // order asked.
                p if self.model.lean() => {
                    let v = self.settle(p, choice);
                    self.store(m, v);
                }
                Price::Net(st, legal, read) => ask.push((m, st, legal, read)),
                Price::Lean(..) => unreachable!("a shortcut without the lean way"),
            }
        }
        if ask.is_empty() {
            return;
        }
        let items: Vec<(&State, &[Action])> = ask
            .iter()
            .map(|(_, st, legal, _)| (&**st, legal.as_slice()))
            .collect();
        let (lps, asked) = self.model.log_probs_batch(&items);
        self.stats.evals += asked.len();
        for ((m, _, legal, read), lp) in ask.iter().zip(&lps) {
            self.store(*m, read_lp(*read, legal, lp));
        }
    }

    fn store(&mut self, m: Miss, v: f64) {
        let key = match m {
            Miss::Own(item, h, d) => Key::own(item, &h, d),
            Miss::Win(item, h) => Key::win(item, &h),
        };
        self.priced.insert(key, v);
    }

    /// The factors [`Seat::eval`] will ask on `w` that the cache does not
    /// hold and `seen` does not list yet, at most `cap`, in the order `eval`
    /// asks them. The walk is `eval`'s, with no factor
    /// priced: one not cached counts as 0, the most it can be.
    fn misses(
        &self,
        w: &Walk<'_>,
        cap: usize,
        out: &mut Vec<Miss>,
        seen: &mut HashSet<Key, BuildHasherDefault<KeyHasher>>,
    ) {
        let script = &self.base.scripts[self.seat];
        let mut cur = w.hand;
        let (mut old, mut new) = (0.0f64, 0.0f64);
        let mut used = 0usize;
        let mut found = 0usize;
        let mut ix = script.len();
        let take = |used: &mut usize, not: Option<Tile>| -> Option<Tile> {
            let k = Tile::from_index(*w.picks.get(*used)?);
            *used += 1;
            (Some(k) != not).then_some(k)
        };
        while ix > w.upto && found < cap {
            ix -= 1;
            match script[ix] {
                Op::Give(t) => {
                    if cur[t] >= 4 {
                        return;
                    }
                    cur.add(t);
                }
                Op::Turn { item, draw } => {
                    let drawn = match draw {
                        Some(d) => {
                            let Op::Draw { known, not, .. } = script[d] else {
                                return;
                            };
                            let k = match known {
                                Some(k) => k,
                                None => match take(&mut used, not) {
                                    Some(k) => k,
                                    None => return,
                                },
                            };
                            if cur[k] == 0 {
                                return;
                            }
                            Some(k)
                        }
                        None => None,
                    };
                    let key = Key::own(item, &cur, drawn);
                    let f = match self.priced.get(&key) {
                        Some(&v) => v,
                        None => {
                            if seen.insert(key) {
                                out.push(Miss::Own(item, cur, drawn));
                                found += 1;
                            }
                            0.0
                        }
                    };
                    if ix >= w.mid {
                        old += f;
                    } else {
                        new += f;
                    }
                    let above = old + w.phi * new >= w.floor;
                    if !above {
                        return;
                    }
                    if let (Some(k), Some(d)) = (drawn, draw) {
                        cur.remove(k);
                        ix = d;
                    }
                }
                Op::Window { item } => {
                    let key = Key::win(item, &cur);
                    let f = if !self.may_be_asked(item, &cur) {
                        self.not_asked(item)
                    } else if let Some(&v) = self.priced.get(&key) {
                        v
                    } else {
                        if seen.insert(key) {
                            out.push(Miss::Win(item, cur));
                            found += 1;
                        }
                        0.0
                    };
                    if ix >= w.mid {
                        old += f;
                    } else {
                        new += f;
                    }
                    let above = old + w.phi * new >= w.floor;
                    if !above {
                        return;
                    }
                }
                Op::Draw { known, not, .. } => {
                    let k = match known {
                        Some(k) => k,
                        None => match take(&mut used, not) {
                            Some(k) => k,
                            None => return,
                        },
                    };
                    if cur[k] == 0 {
                        return;
                    }
                    cur.remove(k);
                }
            }
        }
    }

    /// Fills in the seat's hidden draws backward in time from the final hand
    /// `hand` and prices its choices (module docs). A draw's tile is chosen
    /// among the tiles held just after it, each tile as likely as any other
    /// (a kind the draw cannot be is left out). `None`: the hand cannot have
    /// played the record, or its log factors fell below `floor`.
    pub fn backward<R: Rng + ?Sized>(
        &mut self,
        hand: &TileCounts,
        floor: f64,
        rng: &mut R,
    ) -> Option<Line> {
        let base = self.base;
        let script = &base.scripts[self.seat];
        if hand.total() != base.size[self.seat] {
            return None;
        }
        let mut cur = *hand;
        let mut chosen: Vec<Option<Tile>> = vec![None; script.len()];
        let (mut like, mut prop) = (0.0f64, 0.0f64);
        let mut draws = Vec::new();
        for ix in (0..script.len()).rev() {
            match script[ix] {
                Op::Give(t) => {
                    if cur[t] >= 4 {
                        return None;
                    }
                    cur.add(t);
                }
                Op::Turn { item, draw } => {
                    let drawn = match draw {
                        Some(d) => {
                            debug_assert_eq!(d + 1, ix);
                            Some(Self::pick(script, d, &cur, &mut chosen, &mut prop, rng)?)
                        }
                        None => None,
                    };
                    let f = self.own_factor(item, &cur, drawn);
                    like += f;
                    if like < floor || like == f64::NEG_INFINITY {
                        return None;
                    }
                }
                Op::Window { item } => {
                    let f = self.window_factor(item, &cur);
                    like += f;
                    if like < floor || like == f64::NEG_INFINITY {
                        return None;
                    }
                }
                Op::Draw { pos, known, .. } => {
                    let k = match chosen[ix] {
                        Some(k) => k,
                        None => Self::pick(script, ix, &cur, &mut chosen, &mut prop, rng)?,
                    };
                    cur.remove(k);
                    if known.is_none() {
                        draws.push((pos, k));
                    }
                }
            }
        }
        let d = base.deal[self.seat].len();
        if cur.total() != d {
            return None;
        }
        let mut mult = ln_fact(d);
        for &c in &cur.0 {
            mult -= ln_fact(c as usize);
        }
        Some(Line {
            hand: *hand,
            draws,
            deal: cur,
            log_like: like,
            log_prop: prop,
            log_mult: mult,
        })
    }

    /// [`Seat::backward`] without the pricing: the seat's hidden draws filled
    /// in backward from `hand` in the same way, with the same chances, and
    /// `log_like` left at 0. For whole layouts made elsewhere, which the
    /// replay of the whole wall prices (`evkey cmd=weigh`). `None`: the hand
    /// cannot have played the record.
    pub fn story<R: Rng + ?Sized>(&self, hand: &TileCounts, rng: &mut R) -> Option<Line> {
        let base = self.base;
        let script = &base.scripts[self.seat];
        if hand.total() != base.size[self.seat] {
            return None;
        }
        let mut cur = *hand;
        let mut chosen: Vec<Option<Tile>> = vec![None; script.len()];
        let mut prop = 0.0f64;
        let mut draws = Vec::new();
        for ix in (0..script.len()).rev() {
            match script[ix] {
                Op::Give(t) => {
                    if cur[t] >= 4 {
                        return None;
                    }
                    cur.add(t);
                }
                Op::Turn { draw, .. } => {
                    if let Some(d) = draw {
                        debug_assert_eq!(d + 1, ix);
                        Self::pick(script, d, &cur, &mut chosen, &mut prop, rng)?;
                    }
                }
                Op::Window { .. } => {}
                Op::Draw { pos, known, .. } => {
                    let k = match chosen[ix] {
                        Some(k) => k,
                        None => Self::pick(script, ix, &cur, &mut chosen, &mut prop, rng)?,
                    };
                    cur.remove(k);
                    if known.is_none() {
                        draws.push((pos, k));
                    }
                }
            }
        }
        let d = base.deal[self.seat].len();
        if cur.total() != d {
            return None;
        }
        let mut mult = ln_fact(d);
        for &c in &cur.0 {
            mult -= ln_fact(c as usize);
        }
        Some(Line {
            hand: *hand,
            draws,
            deal: cur,
            log_like: 0.0,
            log_prop: prop,
            log_mult: mult,
        })
    }

    /// Chooses the kind of the draw at step `ix` among the tiles of `cur`.
    fn pick<R: Rng + ?Sized>(
        script: &[Op],
        ix: usize,
        cur: &TileCounts,
        chosen: &mut [Option<Tile>],
        prop: &mut f64,
        rng: &mut R,
    ) -> Option<Tile> {
        let Op::Draw { known, not, .. } = script[ix] else {
            return None;
        };
        if let Some(k) = known {
            if cur[k] == 0 {
                return None;
            }
            chosen[ix] = Some(k);
            return Some(k);
        }
        let skip = not.map_or(usize::MAX, |t| t.index() as usize);
        let total: usize = (0..NUM_KINDS)
            .filter(|&k| k != skip)
            .map(|k| cur.0[k] as usize)
            .sum();
        if total == 0 {
            return None;
        }
        let mut x = rng.gen_range(0..total);
        for k in (0..NUM_KINDS).filter(|&k| k != skip) {
            let c = cur.0[k] as usize;
            if x < c {
                *prop += (c as f64 / total as f64).ln();
                let t = Tile::from_index(k as u8);
                chosen[ix] = Some(t);
                return Some(t);
            }
            x -= c;
        }
        None
    }

    /// The seat's tiles of `line` written into `wall` (the dealt ones in a
    /// random order). The other positions are left as they are.
    pub fn write<R: Rng + ?Sized>(&self, line: &Line, wall: &mut [Tile], rng: &mut R) {
        use rand::seq::SliceRandom;
        for &(pos, k) in &line.draws {
            wall[pos] = k;
        }
        let mut tiles = line.deal.tiles();
        tiles.shuffle(rng);
        for (&pos, k) in self.base.deal[self.seat].iter().zip(tiles) {
            wall[pos] = k;
        }
    }
}

/// What [`Seat::eval`] found: the seat's story replayed backward from the
/// decision to a stop.
#[derive(Clone, Copy, Debug)]
pub struct Ev {
    /// The sum of the log factors of the choices passed.
    pub like: f64,
    /// The part of it from the choices at `mid` and after.
    pub prev: f64,
    /// The hand at the stop.
    pub cur: TileCounts,
    /// How many of the picks were used.
    pub used: usize,
}

/// Settings of [`Seat::population`].
#[derive(Clone, Copy, Debug)]
pub struct PopCfg {
    /// Hands kept in the population.
    pub n: usize,
    /// Tries to exchange one tile of the hand, a hand, after each resampling.
    pub replace: usize,
    /// Tries to change which tile one draw brought, a hand, after each
    /// resampling.
    pub retime: usize,
    /// A stage's weight comes in only as far as leaves this share of `n`
    /// effective; then the population is resampled and moved.
    pub ess: f64,
    /// Extra rounds of tries once the whole story is priced.
    pub last: usize,
    /// The most steps one stage's weight may come in by.
    pub steps: usize,
    /// Tries to let two kinds change places in the hand, a hand, after each
    /// resampling.
    pub swap: usize,
}

/// Counters of one run of [`Seat::population`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PopStats {
    /// Stops passed and resamplings made.
    pub stages: usize,
    pub resamples: usize,
    /// The smallest effective size met before a resampling.
    pub min_ess: f64,
    /// Steps a stage's weight came in by beyond the first, and stages cut
    /// short at the cap of [`PopCfg::steps`].
    pub temper: usize,
    pub forced: usize,
    /// Exchanges of a tile tried and taken; changes of a draw tried and taken.
    pub rep_tried: usize,
    pub rep_ok: usize,
    pub time_tried: usize,
    pub time_ok: usize,
    /// Exchanges of two kinds tried and taken.
    pub swap_tried: usize,
    pub swap_ok: usize,
    /// Different hands in the population at the end.
    pub distinct: usize,
    /// The log of the run's estimate of the whole weight of the seat's hands
    /// (the sum [`Seat::exact`] makes over every hand): the product of the
    /// mean weights the stages brought in. Its mean over runs is exact, so
    /// runs of one seat are put together each by this weight.
    pub log_z: f64,
    /// [`Seat::carry`] only. The lines that lived through the step in which
    /// the seat drew out of sight and then gave a tile up; those of them
    /// whose hand held that tile before the draw (the others must have drawn
    /// it); and the share of the first kind's summed counts that the second
    /// kind had after the step, before any drawing again.
    pub thrown: usize,
    pub held: usize,
    pub held_weight: f64,
}

#[derive(Clone)]
struct Member {
    hand: TileCounts,
    picks: Vec<u8>,
    /// The log factors of the stages before the one coming in, and of that one.
    prev: f64,
    add: f64,
    /// The log of the summed weights the stage's draw was picked by (0: no draw).
    ls: f64,
    /// The log of what the stage multiplies the weight by, in full.
    inc: f64,
    cur: TileCounts,
    /// The log chance of the hand under the guide.
    lq: f64,
    lw: f64,
}

impl<'a> Seat<'a> {
    /// The stops of the seat's story, latest first: the script index a stage
    /// of [`Seat::population`] ends at (a turn with the draw it began with, or
    /// a window), and whether the stage is a turn.
    pub fn stops(&self) -> Vec<(usize, bool)> {
        let script = &self.base.scripts[self.seat];
        let mut out = Vec::new();
        let mut ix = script.len();
        while ix > 0 {
            ix -= 1;
            match script[ix] {
                Op::Turn { draw, .. } => {
                    if let Some(d) = draw {
                        ix = d;
                    }
                    out.push((ix, true));
                }
                Op::Window { .. } | Op::Draw { .. } => out.push((ix, false)),
                Op::Give(_) => {}
            }
        }
        if out.last().map(|s| s.0) != Some(0) {
            out.push((0, false));
        }
        out
    }

    /// The tiles the seat gave up from hidden positions, as counts by kind:
    /// every tile given up less the draws thrown at once.
    fn given_free(&self) -> [i32; NUM_KINDS] {
        let mut g = [0i32; NUM_KINDS];
        for op in &self.base.scripts[self.seat] {
            match *op {
                Op::Give(t) => g[t.index() as usize] += 1,
                Op::Draw { known: Some(t), .. } => g[t.index() as usize] -= 1,
                _ => {}
            }
        }
        g
    }

    /// Replays the seat's story backward from the decision, where it holds
    /// `hand`, down to script index `upto`; the hidden draws met take the
    /// kinds of `picks` in turn. The log factors of the choices at script
    /// index `mid` and after are summed apart from those before it. `None`:
    /// the hand cannot have played this, the picks ran out, or the first sum
    /// and `phi` times the second fell below `floor`.
    pub fn eval(
        &mut self,
        hand: &TileCounts,
        picks: &[u8],
        upto: usize,
        mid: usize,
        phi: f64,
        floor: f64,
    ) -> Option<Ev> {
        let base = self.base;
        let script = &base.scripts[self.seat];
        let mut cur = *hand;
        let mut old = 0.0f64;
        let mut new = 0.0f64;
        let mut used = 0usize;
        let mut ix = script.len();
        let take = |used: &mut usize, not: Option<Tile>| -> Option<Tile> {
            let k = Tile::from_index(*picks.get(*used)?);
            *used += 1;
            (Some(k) != not).then_some(k)
        };
        while ix > upto {
            ix -= 1;
            match script[ix] {
                Op::Give(t) => {
                    if cur[t] >= 4 {
                        return None;
                    }
                    cur.add(t);
                }
                Op::Turn { item, draw } => {
                    let drawn = match draw {
                        Some(d) => {
                            debug_assert_eq!(d + 1, ix);
                            let Op::Draw { known, not, .. } = script[d] else {
                                return None;
                            };
                            let k = match known {
                                Some(k) => k,
                                None => take(&mut used, not)?,
                            };
                            if cur[k] == 0 {
                                return None;
                            }
                            Some(k)
                        }
                        None => None,
                    };
                    if self.look > 1 && !self.priced.contains_key(&Key::own(item, &cur, drawn)) {
                        let w = Walk {
                            hand: *hand,
                            picks,
                            upto,
                            mid,
                            phi,
                            floor,
                        };
                        self.prefetch(&[w], self.look);
                    }
                    let f = self.own_factor(item, &cur, drawn);
                    if ix >= mid {
                        old += f;
                    } else {
                        new += f;
                    }
                    let above = old + phi * new >= floor;
                    if !above {
                        return None;
                    }
                    if let (Some(k), Some(d)) = (drawn, draw) {
                        cur.remove(k);
                        ix = d;
                    }
                }
                Op::Window { item } => {
                    if self.look > 1
                        && self.may_be_asked(item, &cur)
                        && !self.priced.contains_key(&Key::win(item, &cur))
                    {
                        let w = Walk {
                            hand: *hand,
                            picks,
                            upto,
                            mid,
                            phi,
                            floor,
                        };
                        self.prefetch(&[w], self.look);
                    }
                    let f = self.window_factor(item, &cur);
                    if ix >= mid {
                        old += f;
                    } else {
                        new += f;
                    }
                    let above = old + phi * new >= floor;
                    if !above {
                        return None;
                    }
                }
                Op::Draw { known, not, .. } => {
                    let k = match known {
                        Some(k) => k,
                        None => take(&mut used, not)?,
                    };
                    if cur[k] == 0 {
                        return None;
                    }
                    cur.remove(k);
                }
            }
        }
        Some(Ev {
            like: old + new,
            prev: old,
            cur,
            used,
        })
    }

    /// The hand at the `which`-th hidden draw met going backward (the draw's
    /// tile still in it) and the kind that draw cannot be. No factor is
    /// priced.
    fn hand_at_pick(
        &self,
        hand: &TileCounts,
        picks: &[u8],
        which: usize,
    ) -> Option<(TileCounts, Option<Tile>)> {
        let script = &self.base.scripts[self.seat];
        let mut cur = *hand;
        let mut used = 0usize;
        let mut ix = script.len();
        while ix > 0 {
            ix -= 1;
            match script[ix] {
                Op::Give(t) => {
                    if cur[t] >= 4 {
                        return None;
                    }
                    cur.add(t);
                }
                Op::Turn { draw: None, .. } | Op::Window { .. } => {}
                Op::Turn { draw: Some(d), .. } => {
                    let Op::Draw { known, not, .. } = script[d] else {
                        return None;
                    };
                    let k = match known {
                        Some(k) => k,
                        None => {
                            if used == which {
                                return Some((cur, not));
                            }
                            used += 1;
                            Tile::from_index(*picks.get(used - 1)?)
                        }
                    };
                    if cur[k] == 0 {
                        return None;
                    }
                    cur.remove(k);
                    ix = d;
                }
                Op::Draw { known, not, .. } => {
                    let k = match known {
                        Some(k) => k,
                        None => {
                            if used == which {
                                return Some((cur, not));
                            }
                            used += 1;
                            Tile::from_index(*picks.get(used - 1)?)
                        }
                    };
                    if cur[k] == 0 {
                        return None;
                    }
                    cur.remove(k);
                }
            }
        }
        None
    }

    /// The log of the summed weights the newest hidden draw of `picks` was
    /// picked by: the tiles at the seat's hidden positions then, of the kinds
    /// that draw may have been. `gfree`: [`Seat::given_free`].
    fn pick_sum(&self, gfree: &[i32; NUM_KINDS], hand: &TileCounts, picks: &[u8]) -> Option<f64> {
        let j = picks.len().checked_sub(1)?;
        let (h, not) = self.hand_at_pick(hand, picks, j)?;
        let skip = not.map_or(usize::MAX, |t| t.index() as usize);
        let mut sum = 0i32;
        for k in 0..NUM_KINDS {
            let earlier = picks[..j].iter().filter(|&&p| p as usize == k).count() as i32;
            let m = gfree[k] + hand.0[k] as i32 - earlier;
            if m < 0 {
                return None;
            }
            if k != skip && h.0[k] > 0 {
                sum += m;
            }
        }
        (sum > 0).then(|| (sum as f64).ln())
    }

    /// The log of the whole weight of the final hand `hand`: every way the
    /// seat's hidden draws can have brought it about, summed (module docs,
    /// "The exact list"). It is the weight [`Seat::population`] draws hands
    /// by, up to one constant for the seat. `unseen`: the tiles hidden from
    /// the observer now. `memo` is shared between the hands of one seat.
    /// `-inf`: the hand cannot have played the record.
    pub fn exact(
        &mut self,
        hand: &TileCounts,
        unseen: &TileCounts,
        memo: &mut HashMap<(usize, [u8; NUM_KINDS]), f64>,
    ) -> f64 {
        let base = self.base;
        let script = &base.scripts[self.seat];
        if hand.total() != base.size[self.seat] {
            return f64::NEG_INFINITY;
        }
        let before = self.given_before();
        let mut out = self.exact_rec(script.len(), *hand, &before, memo);
        if out == f64::NEG_INFINITY {
            return out;
        }
        let mut total = 0usize;
        for k in 0..NUM_KINDS {
            let held = hand.0[k] as usize;
            if held > unseen.0[k] as usize {
                return f64::NEG_INFINITY;
            }
            out -= ln_fact(unseen.0[k] as usize - held);
            let m = (hand.0[k] as i32 + before[script.len()][k]).max(0) as usize;
            total += m;
            out -= ln_fact(m);
        }
        out + ln_fact(total)
    }

    /// The tiles given up from hidden positions before each script index.
    fn given_before(&self) -> Vec<[i32; NUM_KINDS]> {
        let script = &self.base.scripts[self.seat];
        let mut before = vec![[0i32; NUM_KINDS]; script.len() + 1];
        for (ix, op) in script.iter().enumerate() {
            before[ix + 1] = before[ix];
            match *op {
                Op::Give(t) => before[ix + 1][t.index() as usize] += 1,
                Op::Draw { known: Some(t), .. } => before[ix + 1][t.index() as usize] -= 1,
                _ => {}
            }
        }
        before
    }

    /// How many states [`Seat::exact`] would visit to sum the whole weight of
    /// every hand of `hands` with one memo, as [`Seat::listed`] does, counted
    /// without the network: `None` once past `cap`. No factor is priced, so
    /// none prunes: the count is an upper bound. Each state the sum visits
    /// costs a network call or more, so this tells before any call whether a
    /// list is affordable.
    pub fn exact_size(&self, hands: &[TileCounts], cap: usize) -> Option<usize> {
        let size = self.base.size[self.seat];
        let start = self.base.scripts[self.seat].len();
        let before = self.given_before();
        let mut seen = HashSet::new();
        for hand in hands {
            if hand.total() == size && !self.count_rec(start, *hand, &before, &mut seen, cap) {
                return None;
            }
        }
        Some(seen.len())
    }

    /// The states [`Seat::exact_rec`] visits below index `ix` from the hand
    /// `cur`, put in `seen` (index and hand packed in one number); `false`
    /// once there are more than `cap`.
    fn count_rec(
        &self,
        ix: usize,
        cur: TileCounts,
        before: &[[i32; NUM_KINDS]],
        seen: &mut HashSet<u128>,
        cap: usize,
    ) -> bool {
        fn less(mut c: TileCounts, t: Tile) -> TileCounts {
            c.remove(t);
            c
        }
        if ix == 0 {
            return true;
        }
        let key = cur.0.iter().fold(ix as u128, |k, &c| k * 5 + c as u128);
        if !seen.insert(key) {
            return true;
        }
        if seen.len() > cap {
            return false;
        }
        // The kinds a hidden draw may have been, as in `exact_rec`.
        let kinds = |not: Option<Tile>| -> Vec<Tile> {
            let skip = not.map_or(usize::MAX, |t| t.index() as usize);
            (0..NUM_KINDS)
                .filter(|&k| k != skip && cur.0[k] > 0 && cur.0[k] as i32 + before[ix - 1][k] > 0)
                .map(|k| Tile::from_index(k as u8))
                .collect()
        };
        let script = &self.base.scripts[self.seat];
        match script[ix - 1] {
            Op::Give(t) => {
                if cur[t] >= 4 {
                    return true;
                }
                let mut c = cur;
                c.add(t);
                self.count_rec(ix - 1, c, before, seen, cap)
            }
            Op::Window { .. } | Op::Turn { draw: None, .. } => {
                self.count_rec(ix - 1, cur, before, seen, cap)
            }
            Op::Turn { draw: Some(d), .. } => match script[d] {
                Op::Draw { known: Some(k), .. } => {
                    cur[k] == 0 || self.count_rec(d, less(cur, k), before, seen, cap)
                }
                Op::Draw {
                    known: None, not, ..
                } => kinds(not)
                    .into_iter()
                    .all(|t| self.count_rec(d, less(cur, t), before, seen, cap)),
                _ => true,
            },
            Op::Draw { known: Some(k), .. } => {
                cur[k] == 0 || self.count_rec(ix - 1, less(cur, k), before, seen, cap)
            }
            Op::Draw {
                known: None, not, ..
            } => kinds(not)
                .into_iter()
                .all(|t| self.count_rec(ix - 1, less(cur, t), before, seen, cap)),
        }
    }

    /// The log of the summed weight of the script below index `ix` from the
    /// hand `cur` held there: each hidden draw as every kind it may have
    /// been, by the share of the seat's hidden tiles then that are of the
    /// kind, times the factors of the choices.
    fn exact_rec(
        &mut self,
        ix: usize,
        cur: TileCounts,
        before: &[[i32; NUM_KINDS]],
        memo: &mut HashMap<(usize, [u8; NUM_KINDS]), f64>,
    ) -> f64 {
        const NO: f64 = f64::NEG_INFINITY;
        let base = self.base;
        let script = &base.scripts[self.seat];
        if ix == 0 {
            return if cur.total() == base.deal[self.seat].len() {
                0.0
            } else {
                NO
            };
        }
        if let Some(&v) = memo.get(&(ix, cur.0)) {
            return v;
        }
        // The kinds a hidden draw may have been, with the log of each one's
        // share of the seat's hidden tiles at that time.
        let shares = |not: Option<Tile>| -> Vec<(Tile, f64)> {
            let skip = not.map_or(usize::MAX, |t| t.index() as usize);
            let pool = |k: usize| cur.0[k] as i32 + before[ix - 1][k];
            let total: i32 = (0..NUM_KINDS).map(pool).sum();
            (0..NUM_KINDS)
                .filter(|&k| k != skip && cur.0[k] > 0 && pool(k) > 0)
                .map(|k| {
                    (
                        Tile::from_index(k as u8),
                        (pool(k) as f64 / total as f64).ln(),
                    )
                })
                .collect()
        };
        let v = match script[ix - 1] {
            Op::Give(t) => {
                if cur[t] >= 4 {
                    NO
                } else {
                    let mut c = cur;
                    c.add(t);
                    self.exact_rec(ix - 1, c, before, memo)
                }
            }
            Op::Window { item } => {
                let f = self.window_factor(item, &cur);
                if f == NO {
                    NO
                } else {
                    f + self.exact_rec(ix - 1, cur, before, memo)
                }
            }
            Op::Turn { item, draw: None } => {
                let f = self.own_factor(item, &cur, None);
                if f == NO {
                    NO
                } else {
                    f + self.exact_rec(ix - 1, cur, before, memo)
                }
            }
            Op::Turn {
                item,
                draw: Some(d),
            } => match script[d] {
                Op::Draw { known: Some(k), .. } => {
                    if cur[k] == 0 {
                        NO
                    } else {
                        let f = self.own_factor(item, &cur, Some(k));
                        let mut c = cur;
                        c.remove(k);
                        if f == NO {
                            NO
                        } else {
                            f + self.exact_rec(d, c, before, memo)
                        }
                    }
                }
                Op::Draw {
                    known: None, not, ..
                } => {
                    let mut terms = Vec::new();
                    for (t, share) in shares(not) {
                        let f = self.own_factor(item, &cur, Some(t));
                        if f == NO {
                            continue;
                        }
                        let mut c = cur;
                        c.remove(t);
                        let rest = self.exact_rec(d, c, before, memo);
                        if rest > NO {
                            terms.push(share + f + rest);
                        }
                    }
                    log_sum(&terms)
                }
                _ => NO,
            },
            Op::Draw { known: Some(k), .. } => {
                if cur[k] == 0 {
                    NO
                } else {
                    let mut c = cur;
                    c.remove(k);
                    self.exact_rec(ix - 1, c, before, memo)
                }
            }
            Op::Draw {
                known: None, not, ..
            } => {
                let mut terms = Vec::new();
                for (t, share) in shares(not) {
                    let mut c = cur;
                    c.remove(t);
                    let rest = self.exact_rec(ix - 1, c, before, memo);
                    if rest > NO {
                        terms.push(share + rest);
                    }
                }
                log_sum(&terms)
            }
        };
        memo.insert((ix, cur.0), v);
        v
    }

    /// The seat's hands listed, for a seat whose hands are few (module docs,
    /// "The exact list"). Every hand of `hands` that can have played the
    /// record is counted by its whole weight ([`Seat::exact`]): nothing is
    /// sampled about which hand it is. A hand is written as up to `fills`
    /// lines, one for each of `tries` blind fill-ins of its hidden draws that
    /// works ([`Seat::backward`]), and its weight is split among them by how
    /// much each story counts. Returns the lines and the log weight of each.
    /// `None`: no hand can have played the record, one that can found no story
    /// in `tries` fill-ins, or the sums would visit more than
    /// [`Seat::list_cap`] states (the caller samples the seat then).
    pub fn listed<R: Rng + ?Sized>(
        &mut self,
        hands: &[TileCounts],
        unseen: &TileCounts,
        fills: usize,
        tries: usize,
        rng: &mut R,
    ) -> Option<(Vec<Line>, Vec<f64>)> {
        if self.list_cap < usize::MAX {
            match self.exact_size(hands, self.list_cap) {
                Some(n) => self.stats.exact_states = n,
                None => {
                    self.stats.exact_states = self.list_cap;
                    self.stats.exact_over = true;
                    return None;
                }
            }
        }
        let mut memo = HashMap::new();
        let mut lines = Vec::new();
        let mut weights = Vec::new();
        for hand in hands {
            let whole = self.exact(hand, unseen, &mut memo);
            if whole == f64::NEG_INFINITY {
                continue;
            }
            let mut stories: Vec<(Line, f64)> = Vec::with_capacity(fills);
            for _ in 0..tries {
                if stories.len() >= fills.max(1) {
                    break;
                }
                if let Some(l) = self.backward(hand, f64::NEG_INFINITY, rng) {
                    let w = l.log_mult + l.log_like - l.log_prop;
                    stories.push((l, w));
                }
            }
            if stories.is_empty() {
                return None;
            }
            let total = log_sum(&stories.iter().map(|s| s.1).collect::<Vec<_>>());
            for (l, w) in stories {
                weights.push(whole + w - total);
                lines.push(l);
            }
        }
        (!lines.is_empty()).then_some((lines, weights))
    }

    /// One seat's hidden tiles drawn from what the play says about them, with
    /// no start to lean on (module docs, "The population"). `guide`: where the
    /// first hands come from (its pull is taken off step by step and is gone
    /// at the end). `unseen`: the tiles hidden from the observer now. Returns
    /// equally likely draws, or `None` if every hand died.
    pub fn population<R: Rng + ?Sized>(
        &mut self,
        guide: &Guide,
        unseen: &TileCounts,
        cfg: &PopCfg,
        rng: &mut R,
    ) -> Option<(Vec<Line>, PopStats)> {
        let base = self.base;
        let script = &base.scripts[self.seat];
        let stops = self.stops();
        let gfree = self.given_free();
        let turns = stops.iter().filter(|s| s.1).count().max(1);
        let n = cfg.n.max(2);
        let mut stats = PopStats {
            min_ess: n as f64,
            ..PopStats::default()
        };

        // The count of each kind at the hidden positions the seat took before
        // the stop: the hand now, what it gave up, less the draws passed.
        let pool_of = |hand: &TileCounts, picks: &[u8]| -> Option<[i32; NUM_KINDS]> {
            let mut m = gfree;
            for k in 0..NUM_KINDS {
                m[k] += hand.0[k] as i32;
            }
            for &p in picks {
                m[p as usize] -= 1;
            }
            m.iter().all(|&x| x >= 0).then_some(m)
        };
        let ln_orders = |m: &[i32; NUM_KINDS]| -> f64 {
            let total: i32 = m.iter().sum();
            ln_fact(total as usize) - m.iter().map(|&x| ln_fact(x as usize)).sum::<f64>()
        };
        // The log of the number of ways the tiles not in `hand` can lie.
        let ln_rest = |hand: &TileCounts| -> f64 {
            -(0..NUM_KINDS)
                .map(|k| ln_fact((unseen.0[k] as usize).saturating_sub(hand.0[k] as usize)))
                .sum::<f64>()
        };
        // What the guide's pull is measured against: the hand's plain weight
        // before any choice is priced.
        let plain = |hand: &TileCounts| -> f64 {
            let m = pool_of(hand, &[]).expect("a hand and what was given up");
            ln_rest(hand) + ln_orders(&m)
        };

        let mut pop: Vec<Member> = (0..n)
            .map(|_| {
                let (hand, lq) = guide.sample(rng);
                Member {
                    hand,
                    picks: Vec::new(),
                    prev: 0.0,
                    add: 0.0,
                    ls: 0.0,
                    inc: 0.0,
                    cur: hand,
                    lq,
                    lw: 0.0,
                }
            })
            .collect();
        // The effective size of the population with each weight moved on by
        // the share `d` of what the stage multiplies it by.
        fn ess_at(pop: &[Member], d: f64) -> Option<f64> {
            let mut top = f64::NEG_INFINITY;
            for m in pop.iter().filter(|m| m.lw > f64::NEG_INFINITY) {
                top = top.max(m.lw + d * m.inc);
            }
            if top == f64::NEG_INFINITY {
                return None;
            }
            let (mut s1, mut s2) = (0.0f64, 0.0f64);
            for m in pop.iter().filter(|m| m.lw > f64::NEG_INFINITY) {
                let x = (m.lw + d * m.inc - top).exp();
                s1 += x;
                s2 += x * x;
            }
            Some(s1 * s1 / s2)
        }
        let size = pop[0].hand.total() as i32;
        let given: i32 = gfree.iter().sum();
        let want = cfg.ess * n as f64;
        let mut lam = 1.0f64;
        let mut frontier = script.len();
        let mut turns_done = 0usize;
        let mut picked = 0usize;
        let mut log_z = 0.0f64;

        for (stage, &(stop, is_turn)) in stops.iter().enumerate() {
            stats.stages += 1;
            let end = stage + 1 == stops.len();
            // The hidden draw this stage begins with, if any: its script index.
            let unit = (stop..frontier)
                .rev()
                .find(|&ix| !matches!(script[ix], Op::Give(_)))
                .unwrap_or(stop);
            // (A seat that has done nothing yet has an empty script.)
            let need = match script.get(unit).copied() {
                Some(Op::Turn { draw: Some(d), .. }) => match script[d] {
                    Op::Draw {
                        known: None, not, ..
                    } => Some(not),
                    _ => None,
                },
                Some(Op::Draw {
                    known: None, not, ..
                }) => Some(not),
                _ => None,
            };
            if is_turn {
                turns_done += 1;
            }
            let lam2 = if end {
                0.0
            } else {
                (1.0 - turns_done as f64 / turns as f64).max(0.0)
            };
            let dlam = lam2 - lam;
            let mid = frontier;
            // The log of the number of tiles the stage's draw is one of.
            let ln_n = if need.is_some() {
                ((size + given - picked as i32).max(1) as f64).ln()
            } else {
                0.0
            };
            for m in pop.iter_mut().filter(|m| m.lw > f64::NEG_INFINITY) {
                m.ls = 0.0;
                if let Some(not) = need {
                    // The hand at the draw: the hand at the last stop and what
                    // the seat gave up in between.
                    let mut h = m.cur;
                    let mut ok = true;
                    for ix in (unit + 1..frontier).rev() {
                        if let Op::Give(t) = script[ix] {
                            if h[t] >= 4 {
                                ok = false;
                                break;
                            }
                            h.add(t);
                        }
                    }
                    let Some(pool) = pool_of(&m.hand, &m.picks).filter(|_| ok) else {
                        m.lw = f64::NEG_INFINITY;
                        continue;
                    };
                    let skip = not.map_or(usize::MAX, |t| t.index() as usize);
                    let weight = |k: usize| -> i32 {
                        if k != skip && h.0[k] > 0 {
                            pool[k]
                        } else {
                            0
                        }
                    };
                    let sum: i32 = (0..NUM_KINDS).map(weight).sum();
                    if sum <= 0 {
                        m.lw = f64::NEG_INFINITY;
                        continue;
                    }
                    let mut x = rng.gen_range(0..sum);
                    let mut pick = 0usize;
                    for k in 0..NUM_KINDS {
                        let w = weight(k);
                        if x < w {
                            pick = k;
                            break;
                        }
                        x -= w;
                    }
                    m.picks.push(pick as u8);
                    m.ls = (sum as f64).ln();
                }
            }
            if self.look > 1 {
                // The stage's new factors of all the lines through the network
                // at once (the draws above take nothing from the cache).
                let walks: Vec<Walk> = pop
                    .iter()
                    .filter(|m| m.lw > f64::NEG_INFINITY)
                    .map(|m| Walk {
                        hand: m.hand,
                        picks: &m.picks,
                        upto: stop,
                        mid,
                        phi: 1.0,
                        floor: -1e300,
                    })
                    .collect();
                self.prefetch(&walks, self.look);
            }
            for m in pop.iter_mut().filter(|m| m.lw > f64::NEG_INFINITY) {
                match self.eval(&m.hand, &m.picks, stop, mid, 1.0, -1e300) {
                    Some(ev) => {
                        m.prev = ev.prev;
                        m.add = ev.like - ev.prev;
                        m.cur = ev.cur;
                        m.inc = (m.ls - ln_n) + m.add + dlam * (m.lq - plain(&m.hand));
                    }
                    None => m.lw = f64::NEG_INFINITY,
                }
            }
            if need.is_some() {
                picked += 1;
            }

            // The stage's weight comes in by degrees: each step goes as far as
            // leaves the set share of the population effective, then the
            // population is drawn afresh and moved about under the weight so
            // far. `phi`: the share of the stage's weight that is in.
            let mut phi = 0.0f64;
            let mut inner = 0usize;
            loop {
                let left = 1.0 - phi;
                let full = ess_at(&pop, left)?;
                let delta = if full >= want || inner >= cfg.steps {
                    left
                } else if ess_at(&pop, 0.0).unwrap_or(0.0) < want {
                    0.0
                } else {
                    let (mut lo, mut hi) = (0.0f64, left);
                    for _ in 0..40 {
                        let x = 0.5 * (lo + hi);
                        if ess_at(&pop, x).unwrap_or(0.0) >= want {
                            lo = x;
                        } else {
                            hi = x;
                        }
                    }
                    lo
                };
                let done = delta == left;
                if done && full < want {
                    stats.forced += 1;
                }
                for m in pop.iter_mut().filter(|m| m.lw > f64::NEG_INFINITY) {
                    m.lw += delta * m.inc;
                }
                phi = if done { 1.0 } else { phi + delta };
                if done && !end && full >= want {
                    break;
                }

                let top = pop.iter().map(|m| m.lw).fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = pop.iter().map(|m| (m.lw - top).exp()).collect();
                let (s1, s2) = w.iter().fold((0.0, 0.0), |a, &x| (a.0 + x, a.1 + x * x));
                stats.min_ess = stats.min_ess.min(s1 * s1 / s2);
                stats.resamples += 1;
                // Every weight was 1 after the last resampling: the mean now
                // is what came in since.
                log_z += top + (s1 / pop.len() as f64).ln();
                // Systematic resampling.
                let step = s1 / n as f64;
                let mut at = rng.gen::<f64>() * step;
                let mut acc = 0.0;
                let mut next: Vec<Member> = Vec::with_capacity(n);
                for (m, &x) in pop.iter().zip(&w) {
                    acc += x;
                    while at < acc && next.len() < n {
                        let mut c = m.clone();
                        c.lw = 0.0;
                        next.push(c);
                        at += step;
                    }
                }
                while next.len() < n {
                    let mut c = next[next.len() - 1].clone();
                    c.lw = 0.0;
                    next.push(c);
                }
                pop = next;

                let lam_now = lam + phi * dlam;
                let rounds = if done && end { 1 + cfg.last } else { 1 };
                for _ in 0..rounds {
                    for slot in pop.iter_mut() {
                        for _ in 0..cfg.replace {
                            stats.rep_tried += 1;
                            let m = &*slot;
                            // The tile to give back, each tile of the hand alike.
                            let mut x = rng.gen_range(0..m.hand.total().max(1));
                            let mut u = 0usize;
                            for (k, &c) in m.hand.0.iter().enumerate() {
                                let c = c as usize;
                                if x < c {
                                    u = k;
                                    break;
                                }
                                x -= c;
                            }
                            if m.hand.0[u] == 0 {
                                continue;
                            }
                            let mut c = m.hand;
                            c.0[u] -= 1;
                            // The tile to take, by the guide's weights given the rest.
                            let steps: Vec<f64> = (0..NUM_KINDS)
                                .map(|k| guide.step(k, c.0[k] as usize))
                                .collect();
                            let sum: f64 = steps.iter().sum();
                            if sum.is_nan() || sum <= 0.0 {
                                continue;
                            }
                            let mut y = rng.gen::<f64>() * sum;
                            let mut v = usize::MAX;
                            for (k, &s) in steps.iter().enumerate() {
                                if s <= 0.0 {
                                    continue;
                                }
                                v = k;
                                if y < s {
                                    break;
                                }
                                y -= s;
                            }
                            if v == usize::MAX || v == u {
                                continue;
                            }
                            let mut h2 = c;
                            h2.0[v] += 1;
                            // The draw that brought the old tile may bring the new one.
                            let slots: Vec<usize> = (0..m.picks.len())
                                .filter(|&j| m.picks[j] as usize == u)
                                .collect();
                            let opt = rng.gen_range(0..=slots.len());
                            let mut picks2 = m.picks.clone();
                            if opt > 0 {
                                picks2[slots[opt - 1]] = v as u8;
                            }
                            let back = 1 + picks2.iter().filter(|&&p| p as usize == v).count();
                            let (Some(pool), Some(pool2)) =
                                (pool_of(&m.hand, &m.picks), pool_of(&h2, &picks2))
                            else {
                                continue;
                            };
                            let ls2 = if need.is_some() {
                                match self.pick_sum(&gfree, &h2, &picks2) {
                                    Some(x) => x,
                                    None => continue,
                                }
                            } else {
                                0.0
                            };
                            let lq2 = guide.log_q(&h2);
                            if lq2 == f64::NEG_INFINITY {
                                continue;
                            }
                            let rest = (ln_rest(&h2) - ln_rest(&m.hand))
                                + (ln_orders(&pool2) - ln_orders(&pool))
                                + lam_now * ((lq2 - plain(&h2)) - (m.lq - plain(&m.hand)))
                                + (phi - 1.0) * (ls2 - m.ls)
                                + ((c.0[v] as f64 + 1.0) / (c.0[u] as f64 + 1.0)).ln()
                                + steps[u].ln()
                                - steps[v].ln()
                                + ((1 + slots.len()) as f64 / back as f64).ln();
                            let floor = m.prev + phi * m.add + rng.gen::<f64>().ln() - rest;
                            if let Some(ev) = self.eval(&h2, &picks2, stop, mid, phi, floor) {
                                stats.rep_ok += 1;
                                let add = ev.like - ev.prev;
                                let inc = (ls2 - ln_n) + add + dlam * (lq2 - plain(&h2));
                                let m = &mut *slot;
                                m.hand = h2;
                                m.picks = picks2;
                                m.prev = ev.prev;
                                m.add = add;
                                m.ls = ls2;
                                m.inc = inc;
                                m.cur = ev.cur;
                                m.lq = lq2;
                            }
                        }
                        for _ in 0..cfg.retime {
                            let m = &*slot;
                            if m.picks.is_empty() {
                                break;
                            }
                            stats.time_tried += 1;
                            let j = rng.gen_range(0..m.picks.len());
                            let a = m.picks[j] as usize;
                            let Some((h, not)) = self.hand_at_pick(&m.hand, &m.picks, j) else {
                                continue;
                            };
                            let skip = not.map_or(usize::MAX, |t| t.index() as usize);
                            let kinds: Vec<usize> = (0..NUM_KINDS)
                                .filter(|&k| k != skip && k != a && h.0[k] > 0)
                                .collect();
                            if kinds.is_empty() {
                                continue;
                            }
                            let b = kinds[rng.gen_range(0..kinds.len())];
                            let mut picks2 = m.picks.clone();
                            picks2[j] = b as u8;
                            let (Some(pool), Some(pool2)) =
                                (pool_of(&m.hand, &m.picks), pool_of(&m.hand, &picks2))
                            else {
                                continue;
                            };
                            let ls2 = if need.is_some() {
                                match self.pick_sum(&gfree, &m.hand, &picks2) {
                                    Some(x) => x,
                                    None => continue,
                                }
                            } else {
                                0.0
                            };
                            let rest =
                                ln_orders(&pool2) - ln_orders(&pool) + (phi - 1.0) * (ls2 - m.ls);
                            let floor = m.prev + phi * m.add + rng.gen::<f64>().ln() - rest;
                            let hand = m.hand;
                            let lq = m.lq;
                            if let Some(ev) = self.eval(&hand, &picks2, stop, mid, phi, floor) {
                                stats.time_ok += 1;
                                let add = ev.like - ev.prev;
                                let inc = (ls2 - ln_n) + add + dlam * (lq - plain(&hand));
                                let m = &mut *slot;
                                m.picks = picks2;
                                m.prev = ev.prev;
                                m.add = add;
                                m.ls = ls2;
                                m.inc = inc;
                                m.cur = ev.cur;
                            }
                        }
                        for _ in 0..cfg.swap {
                            // Two kinds change places in the hand and in the
                            // draws: a pair or a set moves whole.
                            let m = &*slot;
                            stats.swap_tried += 1;
                            let held: Vec<usize> =
                                (0..NUM_KINDS).filter(|&k| m.hand.0[k] > 0).collect();
                            if held.is_empty() {
                                break;
                            }
                            let u = held[rng.gen_range(0..held.len())];
                            let mut v = rng.gen_range(0..NUM_KINDS - 1);
                            if v >= u {
                                v += 1;
                            }
                            let mut h2 = m.hand;
                            h2.0.swap(u, v);
                            if h2.0[u] > unseen.0[u] || h2.0[v] > unseen.0[v] {
                                continue;
                            }
                            let picks2: Vec<u8> = m
                                .picks
                                .iter()
                                .map(|&p| {
                                    if p as usize == u {
                                        v as u8
                                    } else if p as usize == v {
                                        u as u8
                                    } else {
                                        p
                                    }
                                })
                                .collect();
                            let (Some(pool), Some(pool2)) =
                                (pool_of(&m.hand, &m.picks), pool_of(&h2, &picks2))
                            else {
                                continue;
                            };
                            let ls2 = if need.is_some() {
                                match self.pick_sum(&gfree, &h2, &picks2) {
                                    Some(x) => x,
                                    None => continue,
                                }
                            } else {
                                0.0
                            };
                            let lq2 = guide.log_q(&h2);
                            if lq2 == f64::NEG_INFINITY {
                                continue;
                            }
                            let rest = (ln_rest(&h2) - ln_rest(&m.hand))
                                + (ln_orders(&pool2) - ln_orders(&pool))
                                + lam_now * ((lq2 - plain(&h2)) - (m.lq - plain(&m.hand)))
                                + (phi - 1.0) * (ls2 - m.ls);
                            let floor = m.prev + phi * m.add + rng.gen::<f64>().ln() - rest;
                            if let Some(ev) = self.eval(&h2, &picks2, stop, mid, phi, floor) {
                                stats.swap_ok += 1;
                                let add = ev.like - ev.prev;
                                let inc = (ls2 - ln_n) + add + dlam * (lq2 - plain(&h2));
                                let m = &mut *slot;
                                m.hand = h2;
                                m.picks = picks2;
                                m.prev = ev.prev;
                                m.add = add;
                                m.ls = ls2;
                                m.inc = inc;
                                m.cur = ev.cur;
                                m.lq = lq2;
                            }
                        }
                    }
                }
                if done {
                    break;
                }
                inner += 1;
                stats.temper += 1;
            }
            lam = lam2;
            frontier = stop;
        }

        // The hidden draws' wall positions in the order the picks were made.
        let mut slots: Vec<usize> = Vec::new();
        for op in script.iter().rev() {
            if let Op::Draw {
                pos, known: None, ..
            } = *op
            {
                slots.push(pos);
            }
        }
        let d = base.deal[self.seat].len();
        let mut lines = Vec::with_capacity(pop.len());
        let mut seen: std::collections::HashSet<[u8; NUM_KINDS]> = Default::default();
        for m in &pop {
            if m.cur.total() != d || m.picks.len() != slots.len() {
                return None;
            }
            seen.insert(m.hand.0);
            let mut mult = ln_fact(d);
            for &c in &m.cur.0 {
                mult -= ln_fact(c as usize);
            }
            lines.push(Line {
                hand: m.hand,
                draws: slots
                    .iter()
                    .zip(&m.picks)
                    .map(|(&pos, &k)| (pos, Tile::from_index(k)))
                    .collect(),
                deal: m.cur,
                log_like: m.prev + m.add,
                log_prop: 0.0,
                log_mult: mult,
            });
        }
        stats.distinct = seen.len();
        stats.log_z = log_z;
        Some((lines, stats))
    }

    /// The seat's lines of an earlier decision of the same hand, brought up
    /// to this one (module docs, "From one decision to the next"). Each line
    /// is played forward through what the seat did since: a hidden draw takes
    /// a kind by the copies still unseen, a tile given up leaves the hand. A
    /// draw looks ahead to the tiles the seat gives up before it draws again:
    /// where the hand is one tile short of them, the draw is that kind for
    /// sure (no other kind would let the line live), and where it is two
    /// short the line ends there. Without that a line seldom holds the tile a
    /// seat draws and throws at once, and a record that does not say how a
    /// discard was thrown would end nearly every line at each discard. With
    /// [`Seat::adapt`] a draw the hand is not short of takes its kind by the
    /// copies times the chance of the seat's choices with that kind in hand,
    /// up to its next draw. The line then counts by what the new choices and
    /// the newly seen tiles make of it. While at least the share
    /// [`PopCfg::ess`] of `cfg.n` stays
    /// effective, the lines go on with their counts. Below that they are
    /// drawn again by their counts and moved under the whole target, as the
    /// hands of [`Seat::population`] are: `replace`, `retime` and `swap` tries
    /// a line in each of `1 + last` rounds.
    ///
    /// `kept`, `old`, `was_unseen`: the lines, the seat's script and the tiles
    /// hidden from the observer at the earlier decision. `guide` only says
    /// which tile an exchange offers. Returns the lines with their log counts
    /// (all 0 after a fresh draw), or `None` if the earlier script is not the
    /// start of this one or every line died; [`PopStats::log_z`] is the log of
    /// the mean of what the step multiplied the counts by.
    #[allow(clippy::too_many_arguments)]
    pub fn carry<R: Rng + ?Sized>(
        &mut self,
        kept: &[Kept],
        old: &[Op],
        was_unseen: &TileCounts,
        unseen: &TileCounts,
        guide: &Guide,
        cfg: &PopCfg,
        rng: &mut R,
    ) -> Option<(Vec<Line>, Vec<f64>, PopStats)> {
        #[derive(Clone)]
        struct Up {
            hand: TileCounts,
            picks: Vec<u8>,
            like: f64,
            deal: TileCounts,
            lw: f64,
            /// Whether the hand held what the seat gave up after its last
            /// hidden draw of the step (`None`: no such draw).
            held: Option<bool>,
        }
        let base = self.base;
        let script = &base.scripts[self.seat];
        if kept.is_empty() || script.len() < old.len() || script[..old.len()] != *old {
            return None;
        }
        let fresh = &script[old.len()..];
        let gfree = self.given_free();
        let n = cfg.n.max(2);
        let mut stats = PopStats {
            stages: 1,
            min_ess: n as f64,
            ..PopStats::default()
        };
        let pool_of = |hand: &TileCounts, picks: &[u8]| -> Option<[i32; NUM_KINDS]> {
            let mut m = gfree;
            for k in 0..NUM_KINDS {
                m[k] += hand.0[k] as i32;
            }
            for &p in picks {
                m[p as usize] -= 1;
            }
            m.iter().all(|&x| x >= 0).then_some(m)
        };
        let ln_orders = |m: &[i32; NUM_KINDS]| -> f64 {
            let total: i32 = m.iter().sum();
            ln_fact(total as usize) - m.iter().map(|&x| ln_fact(x as usize)).sum::<f64>()
        };
        let ln_rest = |hidden: &TileCounts, hand: &TileCounts| -> f64 {
            -(0..NUM_KINDS)
                .map(|k| ln_fact((hidden.0[k] as usize).saturating_sub(hand.0[k] as usize)))
                .sum::<f64>()
        };
        let fits = |hand: &TileCounts| (0..NUM_KINDS).all(|k| hand.0[k] <= unseen.0[k]);
        // What the seat gives up from each new step on, by kind: a tile drawn
        // now may be one of those, and they are no longer among the unseen.
        let mut later = vec![[0i32; NUM_KINDS]; fresh.len() + 1];
        for j in (0..fresh.len()).rev() {
            later[j] = later[j + 1];
            if let Op::Give(t) = fresh[j] {
                later[j][t.index() as usize] += 1;
            }
        }
        // What the seat gives up after each hidden draw and before it draws
        // again, by kind: the hand must hold all of it once the draw is in.
        let mut soon: Vec<Vec<(usize, u8)>> = vec![Vec::new(); fresh.len()];
        for (j, op) in fresh.iter().enumerate() {
            if !matches!(op, Op::Draw { known: None, .. }) {
                continue;
            }
            let mut need = [0u8; NUM_KINDS];
            for op in &fresh[j + 1..] {
                match *op {
                    Op::Draw { .. } => break,
                    Op::Give(t) => need[t.index() as usize] += 1,
                    _ => {}
                }
            }
            soon[j] = (0..NUM_KINDS)
                .filter(|&kind| need[kind] > 0)
                .map(|kind| (kind, need[kind]))
                .collect();
        }

        let mut ups: Vec<Up> = Vec::with_capacity(kept.len());
        for k in kept {
            let mut h = k.hand;
            let mut newest: Vec<u8> = Vec::new();
            let mut lq = 0.0f64;
            let mut alive = true;
            let mut held = None;
            for (j, op) in fresh.iter().enumerate() {
                match *op {
                    Op::Draw { known: Some(t), .. } => {
                        if h[t] >= 4 {
                            alive = false;
                            break;
                        }
                        h.add(t);
                    }
                    Op::Draw {
                        known: None, not, ..
                    } => {
                        let skip = not.map_or(usize::MAX, |t| t.index() as usize);
                        let mut w = [0i32; NUM_KINDS];
                        for (kind, x) in w.iter_mut().enumerate() {
                            if kind != skip && h.0[kind] < 4 {
                                let open = unseen.0[kind] as i32 + later[j][kind];
                                *x = (open - h.0[kind] as i32).max(0);
                            }
                        }
                        // The tiles the hand lacks of what it gives up next.
                        let (mut short, mut forced) = (0u32, 0usize);
                        for &(kind, c) in &soon[j] {
                            if c > h.0[kind] {
                                short += (c - h.0[kind]) as u32;
                                forced = kind;
                            }
                        }
                        if short > 1 {
                            alive = false;
                            break;
                        }
                        if !soon[j].is_empty() {
                            held = Some(short == 0);
                        }
                        let pick = if short == 1 {
                            // Only this kind lets the line live: chance 1.
                            if w[forced] <= 0 {
                                alive = false;
                                break;
                            }
                            forced
                        } else if self.adapt {
                            // Every kind the draw may have brought, weighed by
                            // its copies and by what the seat chose with it in
                            // hand before it drew again. The line's count is
                            // divided by the chance of the kind drawn, as below.
                            let at = old.len() + j;
                            let mut price = [f64::NEG_INFINITY; NUM_KINDS];
                            let mut top = f64::NEG_INFINITY;
                            for (kind, &copies) in w.iter().enumerate() {
                                if copies <= 0 {
                                    continue;
                                }
                                let t = Tile::from_index(kind as u8);
                                let mut cur = h;
                                cur.add(t);
                                let mut f = (copies as f64).ln();
                                for op in &fresh[j + 1..] {
                                    match *op {
                                        Op::Draw { .. } => break,
                                        Op::Turn { item, draw } => {
                                            let drawn = (draw == Some(at)).then_some(t);
                                            f += self.own_factor(item, &cur, drawn);
                                        }
                                        Op::Give(g) => {
                                            if cur[g] == 0 {
                                                f = f64::NEG_INFINITY;
                                            } else {
                                                cur.remove(g);
                                            }
                                        }
                                        Op::Window { item } => f += self.window_factor(item, &cur),
                                    }
                                    if f == f64::NEG_INFINITY {
                                        break;
                                    }
                                }
                                price[kind] = f;
                                top = top.max(f);
                            }
                            if top == f64::NEG_INFINITY {
                                // No kind lets the line live.
                                alive = false;
                                break;
                            }
                            let share: Vec<f64> = price.iter().map(|&f| (f - top).exp()).collect();
                            let sum: f64 = share.iter().sum();
                            let mut x = rng.gen::<f64>() * sum;
                            let mut pick = usize::MAX;
                            for (kind, &s) in share.iter().enumerate() {
                                if s <= 0.0 {
                                    continue;
                                }
                                pick = kind;
                                if x < s {
                                    break;
                                }
                                x -= s;
                            }
                            lq += (share[pick] / sum).ln();
                            pick
                        } else {
                            let sum: i32 = w.iter().sum();
                            if sum <= 0 {
                                alive = false;
                                break;
                            }
                            let mut x = rng.gen_range(0..sum);
                            let mut pick = 0usize;
                            for (kind, &c) in w.iter().enumerate() {
                                if x < c {
                                    pick = kind;
                                    break;
                                }
                                x -= c;
                            }
                            lq += (w[pick] as f64 / sum as f64).ln();
                            pick
                        };
                        h.add(Tile::from_index(pick as u8));
                        newest.push(pick as u8);
                    }
                    Op::Give(t) => {
                        if h[t] == 0 {
                            alive = false;
                            break;
                        }
                        h.remove(t);
                    }
                    Op::Turn { .. } | Op::Window { .. } => {}
                }
            }
            if !alive || !fits(&h) {
                continue;
            }
            newest.reverse();
            newest.extend_from_slice(&k.picks);
            let Some(ev) = self.eval(&h, &newest, 0, script.len(), 1.0, -1e300) else {
                continue;
            };
            if ev.used != newest.len() {
                continue;
            }
            let step =
                (ln_rest(unseen, &h) - ln_rest(was_unseen, &k.hand)) + (ev.like - k.like) - lq;
            ups.push(Up {
                hand: h,
                picks: newest,
                like: ev.like,
                deal: ev.cur,
                lw: k.lw + step,
                held,
            });
        }
        if ups.is_empty() {
            return None;
        }
        // The mean of what the step multiplied the counts by (dead lines: 0).
        {
            let before: Vec<f64> = kept.iter().map(|k| k.lw).collect();
            let after: Vec<f64> = ups.iter().map(|u| u.lw).collect();
            stats.log_z = log_sum(&after) - log_sum(&before);
        }
        let top = ups.iter().map(|u| u.lw).fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = ups.iter().map(|u| (u.lw - top).exp()).collect();
        let (s1, s2) = w.iter().fold((0.0, 0.0), |a, &x| (a.0 + x, a.1 + x * x));
        let eff = s1 * s1 / s2;
        stats.min_ess = eff;
        let (mut thrown_w, mut held_w) = (0.0, 0.0);
        for (u, &x) in ups.iter().zip(&w) {
            if let Some(h) = u.held {
                stats.thrown += 1;
                thrown_w += x;
                if h {
                    stats.held += 1;
                    held_w += x;
                }
            }
        }
        if thrown_w > 0.0 {
            stats.held_weight = held_w / thrown_w;
        }

        let mut pop: Vec<Up> = ups;
        if eff < cfg.ess * n as f64 || pop.len() > n {
            stats.resamples = 1;
            // Systematic resampling.
            let step = s1 / n as f64;
            let mut at = rng.gen::<f64>() * step;
            let mut acc = 0.0;
            let mut next: Vec<Up> = Vec::with_capacity(n);
            for (m, &x) in pop.iter().zip(&w) {
                acc += x;
                while at < acc && next.len() < n {
                    let mut c = m.clone();
                    c.lw = 0.0;
                    next.push(c);
                    at += step;
                }
            }
            while next.len() < n {
                let mut c = next[next.len() - 1].clone();
                c.lw = 0.0;
                next.push(c);
            }
            pop = next;

            for _ in 0..1 + cfg.last {
                for slot in pop.iter_mut() {
                    for _ in 0..cfg.replace {
                        stats.rep_tried += 1;
                        let m = &*slot;
                        // The tile to give back, each tile of the hand alike.
                        let mut x = rng.gen_range(0..m.hand.total().max(1));
                        let mut u = 0usize;
                        for (k, &c) in m.hand.0.iter().enumerate() {
                            let c = c as usize;
                            if x < c {
                                u = k;
                                break;
                            }
                            x -= c;
                        }
                        if m.hand.0[u] == 0 {
                            continue;
                        }
                        let mut c = m.hand;
                        c.0[u] -= 1;
                        // The tile to take, by the guide's weights given the rest.
                        let steps: Vec<f64> = (0..NUM_KINDS)
                            .map(|k| guide.step(k, c.0[k] as usize))
                            .collect();
                        let sum: f64 = steps.iter().sum();
                        if sum.is_nan() || sum <= 0.0 {
                            continue;
                        }
                        let mut y = rng.gen::<f64>() * sum;
                        let mut v = usize::MAX;
                        for (k, &s) in steps.iter().enumerate() {
                            if s <= 0.0 {
                                continue;
                            }
                            v = k;
                            if y < s {
                                break;
                            }
                            y -= s;
                        }
                        if v == usize::MAX || v == u || steps[u] <= 0.0 {
                            continue;
                        }
                        let mut h2 = c;
                        h2.0[v] += 1;
                        if !fits(&h2) {
                            continue;
                        }
                        // The draw that brought the old tile may bring the new one.
                        let slots: Vec<usize> = (0..m.picks.len())
                            .filter(|&j| m.picks[j] as usize == u)
                            .collect();
                        let opt = rng.gen_range(0..=slots.len());
                        let mut picks2 = m.picks.clone();
                        if opt > 0 {
                            picks2[slots[opt - 1]] = v as u8;
                        }
                        let back = 1 + picks2.iter().filter(|&&p| p as usize == v).count();
                        let (Some(pool), Some(pool2)) =
                            (pool_of(&m.hand, &m.picks), pool_of(&h2, &picks2))
                        else {
                            continue;
                        };
                        let rest = (ln_rest(unseen, &h2) - ln_rest(unseen, &m.hand))
                            + (ln_orders(&pool2) - ln_orders(&pool))
                            + ((c.0[v] as f64 + 1.0) / (c.0[u] as f64 + 1.0)).ln()
                            + steps[u].ln()
                            - steps[v].ln()
                            + ((1 + slots.len()) as f64 / back as f64).ln();
                        let floor = m.like + rng.gen::<f64>().ln() - rest;
                        if let Some(ev) = self.eval(&h2, &picks2, 0, script.len(), 1.0, floor) {
                            stats.rep_ok += 1;
                            let m = &mut *slot;
                            m.hand = h2;
                            m.picks = picks2;
                            m.like = ev.like;
                            m.deal = ev.cur;
                        }
                    }
                    for _ in 0..cfg.retime {
                        let m = &*slot;
                        if m.picks.is_empty() {
                            break;
                        }
                        stats.time_tried += 1;
                        let j = rng.gen_range(0..m.picks.len());
                        let a = m.picks[j] as usize;
                        let Some((h, not)) = self.hand_at_pick(&m.hand, &m.picks, j) else {
                            continue;
                        };
                        let skip = not.map_or(usize::MAX, |t| t.index() as usize);
                        let kinds: Vec<usize> = (0..NUM_KINDS)
                            .filter(|&k| k != skip && k != a && h.0[k] > 0)
                            .collect();
                        if kinds.is_empty() {
                            continue;
                        }
                        let b = kinds[rng.gen_range(0..kinds.len())];
                        let mut picks2 = m.picks.clone();
                        picks2[j] = b as u8;
                        let (Some(pool), Some(pool2)) =
                            (pool_of(&m.hand, &m.picks), pool_of(&m.hand, &picks2))
                        else {
                            continue;
                        };
                        let rest = ln_orders(&pool2) - ln_orders(&pool);
                        let floor = m.like + rng.gen::<f64>().ln() - rest;
                        let hand = m.hand;
                        if let Some(ev) = self.eval(&hand, &picks2, 0, script.len(), 1.0, floor) {
                            stats.time_ok += 1;
                            let m = &mut *slot;
                            m.picks = picks2;
                            m.like = ev.like;
                            m.deal = ev.cur;
                        }
                    }
                    for _ in 0..cfg.swap {
                        // Two kinds change places in the hand and in the draws.
                        let m = &*slot;
                        stats.swap_tried += 1;
                        let held: Vec<usize> =
                            (0..NUM_KINDS).filter(|&k| m.hand.0[k] > 0).collect();
                        if held.is_empty() {
                            break;
                        }
                        let u = held[rng.gen_range(0..held.len())];
                        let mut v = rng.gen_range(0..NUM_KINDS - 1);
                        if v >= u {
                            v += 1;
                        }
                        let mut h2 = m.hand;
                        h2.0.swap(u, v);
                        if h2.0[u] > unseen.0[u] || h2.0[v] > unseen.0[v] {
                            continue;
                        }
                        let picks2: Vec<u8> = m
                            .picks
                            .iter()
                            .map(|&p| {
                                if p as usize == u {
                                    v as u8
                                } else if p as usize == v {
                                    u as u8
                                } else {
                                    p
                                }
                            })
                            .collect();
                        let (Some(pool), Some(pool2)) =
                            (pool_of(&m.hand, &m.picks), pool_of(&h2, &picks2))
                        else {
                            continue;
                        };
                        let rest = (ln_rest(unseen, &h2) - ln_rest(unseen, &m.hand))
                            + (ln_orders(&pool2) - ln_orders(&pool));
                        let floor = m.like + rng.gen::<f64>().ln() - rest;
                        if let Some(ev) = self.eval(&h2, &picks2, 0, script.len(), 1.0, floor) {
                            stats.swap_ok += 1;
                            let m = &mut *slot;
                            m.hand = h2;
                            m.picks = picks2;
                            m.like = ev.like;
                            m.deal = ev.cur;
                        }
                    }
                }
            }
        }

        // The hidden draws' wall positions in the order of the picks.
        let slots: Vec<usize> = script
            .iter()
            .rev()
            .filter_map(|op| match *op {
                Op::Draw {
                    pos, known: None, ..
                } => Some(pos),
                _ => None,
            })
            .collect();
        let d = base.deal[self.seat].len();
        let mut lines = Vec::with_capacity(pop.len());
        let mut weights = Vec::with_capacity(pop.len());
        let mut seen: std::collections::HashSet<[u8; NUM_KINDS]> = Default::default();
        for m in &pop {
            if m.deal.total() != d || m.picks.len() != slots.len() {
                return None;
            }
            seen.insert(m.hand.0);
            let mut mult = ln_fact(d);
            for &c in &m.deal.0 {
                mult -= ln_fact(c as usize);
            }
            lines.push(Line {
                hand: m.hand,
                draws: slots
                    .iter()
                    .zip(&m.picks)
                    .map(|(&pos, &k)| (pos, Tile::from_index(k)))
                    .collect(),
                deal: m.deal,
                log_like: m.like,
                log_prop: 0.0,
                log_mult: mult,
            });
            weights.push(m.lw);
        }
        stats.distinct = seen.len();
        Some((lines, weights, stats))
    }
}

/// How many of `actions` had been played at each earlier choice of `observer`
/// in the hand dealt from `wall`, oldest first: the decisions [`Seat::carry`]
/// steps through on the way to the one after all of `actions`.
pub fn earlier_choices(
    rules: RuleSet,
    wall: &[Tile],
    actions: &[Action],
    observer: usize,
) -> Vec<usize> {
    let mut s = State::from_wall(rules, wall.to_vec());
    let mut cuts = Vec::new();
    for (i, &a) in actions.iter().enumerate() {
        if s.current_player() == Some(observer) && s.legal_actions_vec().len() >= 2 {
            cuts.push(i);
        }
        s.apply(a);
    }
    cuts
}

/// The log of how much more often three hands drawn apart lie together than
/// their own weights say: for each kind, the ways the hidden copies no seat
/// holds can lie, against the three counts each seat's draw assumed. `None`:
/// the hands use more copies of a kind than are hidden.
pub fn coupling(unseen: &TileCounts, hands: [&TileCounts; 3]) -> Option<f64> {
    let mut sum = 0.0;
    for k in 0..NUM_KINDS {
        let r = unseen.0[k] as usize;
        let held: usize = hands.iter().map(|h| h.0[k] as usize).sum();
        if held > r {
            return None;
        }
        for h in hands {
            sum += ln_fact(r - h.0[k] as usize);
        }
        sum -= ln_fact(r - held);
    }
    Some(sum)
}

/// The kinds a line holds, each with its count.
type Held = Vec<(usize, usize)>;

/// One seat's lines as the last of [`join`]'s triples, by the kinds they hold:
/// what two other lines leave settles all of them together.
struct Thirds {
    /// Each line's own part of a triple's log weight.
    own: Vec<f64>,
    /// For each kind and each number of it from one to four, the lines that hold
    /// so many.
    with: Vec<[Vec<u32>; 4]>,
    /// For each kind and each number of it left, the lines that need more, as
    /// bits.
    short: Vec<[Vec<u64>; 5]>,
    /// The lines that can never lie with others, as bits.
    never: Vec<u64>,
}

impl Thirds {
    fn new(side: &[(f64, Held)]) -> Thirds {
        let words = side.len().div_ceil(64);
        let mut t = Thirds {
            own: side.iter().map(|x| x.0).collect(),
            with: vec![Default::default(); NUM_KINDS],
            short: vec![std::array::from_fn(|_| vec![0; words]); NUM_KINDS],
            never: vec![0; words],
        };
        for (i, (own, held)) in side.iter().enumerate() {
            let (word, bit) = (i / 64, 1u64 << (i % 64));
            if *own == f64::NEG_INFINITY {
                t.never[word] |= bit;
                continue;
            }
            for &(k, h) in held {
                t.with[k][h - 1].push(i as u32);
                for short in &mut t.short[k][..h] {
                    short[word] |= bit;
                }
            }
        }
        t
    }

    /// The weight of every line that fits in `left`, in the lines' order, handed
    /// to `each`. `base`: the other two lines' log weight; `lf`: the logs of the
    /// factorials; `s` and `out`: scratch space.
    fn weigh(
        &self,
        left: &[usize; NUM_KINDS],
        base: f64,
        lf: &[f64; 5],
        (s, out): &mut (Vec<f64>, Vec<u64>),
        mut each: impl FnMut(usize, f64),
    ) {
        out.clone_from(&self.never);
        for (short, &l) in self.short.iter().zip(left) {
            for (out, short) in out.iter_mut().zip(&short[l]) {
                *out |= short;
            }
        }
        s.clear();
        s.extend(self.own.iter().map(|own| base + own));
        // A line's kinds add up in their order. A kind's last copy adds nothing.
        for (with, &l) in self.with.iter().zip(left) {
            if l > 1 {
                for (h, with) in (1..=l).zip(with) {
                    let more = lf[l] - lf[l - h];
                    for &i in with {
                        s[i as usize] += more;
                    }
                }
            }
        }
        for (word, out) in out.iter().enumerate() {
            let mut fits = !out;
            while fits != 0 {
                let i = word * 64 + fits.trailing_zeros() as usize;
                fits &= fits - 1;
                let Some(s) = s.get(i) else { break };
                each(i, s.exp());
            }
        }
    }
}

/// Three seats' draws joined. Each seat's lines are draws of its own tiles,
/// line `i` of seat `s` counting `exp(weights[s][i])` times (an empty list:
/// all alike); a triple of lines (one of each seat) lies together as often as
/// [`coupling`] says. Returns `count` triples of line indices, each drawn by
/// that chance among all triples, and the effective number of triples the
/// chance is spread over. Every triple is summed, so the draw is exact for the
/// lines given. `None`: no three lines fit together.
pub fn join<R: Rng + ?Sized>(
    unseen: &TileCounts,
    pops: [&[Line]; 3],
    weights: [&[f64]; 3],
    count: usize,
    rng: &mut R,
) -> Option<(Vec<[usize; 3]>, f64)> {
    // No kind has more than four copies.
    let lf: [f64; 5] = std::array::from_fn(ln_fact);
    let r: [usize; NUM_KINDS] = std::array::from_fn(|k| (unseen.0[k] as usize).min(4));
    let cap: f64 = r.iter().map(|&x| lf[x]).sum();
    // A line's own part of the coupling less the most it can be (at most 0),
    // and the kinds it holds. With `cap` added back once, a triple's log
    // weight is at most 0, so the weights neither overflow nor vanish.
    let own = |l: &Line| -> (f64, Held) {
        let mut s = -cap;
        let mut held = Vec::new();
        for k in 0..NUM_KINDS {
            let h = l.hand.0[k] as usize;
            if h > r[k] {
                return (f64::NEG_INFINITY, held);
            }
            s += lf[r[k] - h];
            if h > 0 {
                held.push((k, h));
            }
        }
        (s, held)
    };
    let side: [Vec<(f64, Held)>; 3] = std::array::from_fn(|s| {
        // The heaviest line of a seat counts once, so no weight is above 1.
        let top = weights[s].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        pops[s]
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let (w, held) = own(l);
                match weights[s].get(i) {
                    Some(&x) => (w + x - top, held),
                    None => (w, held),
                }
            })
            .collect()
    });
    // What two lines leave of each kind, and the log of the ways it can lie.
    let pair = |i: usize, j: usize| -> Option<([usize; NUM_KINDS], f64)> {
        let (a, b) = (&side[0][i], &side[1][j]);
        if a.0 == f64::NEG_INFINITY || b.0 == f64::NEG_INFINITY {
            return None;
        }
        let mut left = r;
        for &(k, h) in a.1.iter().chain(&b.1) {
            if h > left[k] {
                return None;
            }
            left[k] -= h;
        }
        let base: f64 = a.0 + b.0 + cap - left.iter().map(|&x| lf[x]).sum::<f64>();
        Some((left, base))
    };
    let thirds = Thirds::new(&side[2]);
    let mut room = Default::default();
    let n = [pops[0].len(), pops[1].len(), pops[2].len()];
    let mut first = vec![0.0f64; n[0]];
    // Each pair's weight with every third line, for the draws below.
    let mut second = vec![0.0f64; n[0] * n[1]];
    let (mut sum, mut squares) = (0.0f64, 0.0f64);
    for (i, f) in first.iter_mut().enumerate() {
        for j in 0..n[1] {
            let Some((left, base)) = pair(i, j) else {
                continue;
            };
            let both = &mut second[i * n[1] + j];
            thirds.weigh(&left, base, &lf, &mut room, |_, w| {
                *f += w;
                squares += w * w;
                *both += w;
            });
        }
        sum += *f;
    }
    if sum.is_nan() || sum <= 0.0 {
        return None;
    }
    let draw = |w: &[f64], rng: &mut R| -> usize {
        let mut x = rng.gen::<f64>() * w.iter().sum::<f64>();
        let mut last = 0;
        for (i, &wi) in w.iter().enumerate() {
            if wi > 0.0 {
                last = i;
                if x < wi {
                    break;
                }
                x -= wi;
            }
        }
        last
    };
    let mut out = Vec::with_capacity(count);
    let mut last = vec![0.0f64; n[2]];
    for _ in 0..count {
        let i = draw(&first, rng);
        let j = draw(&second[i * n[1]..(i + 1) * n[1]], rng);
        let (left, base) = pair(i, j)?;
        last.fill(0.0);
        thirds.weigh(&left, base, &lf, &mut room, |k3, w| last[k3] = w);
        out.push([i, j, draw(&last, rng)]);
    }
    Some((out, sum * sum / squares))
}

/// Every pair of two seats' lines that fits in the hidden tiles `unseen`, with
/// the log of how often the pair lies together as [`join`] counts it with no
/// third seat: the lines' own log weights (`weights`; an empty list: all
/// alike) and the ways the copies neither line holds can lie, against those
/// each line's draw assumed. A third seat drawn from the tiles a pair leaves,
/// its run's whole weight times the ways those tiles can lie, then counts the
/// pair as the three seats' draw would.
pub fn fitting_pairs(
    unseen: &TileCounts,
    pops: [&[Line]; 2],
    weights: [&[f64]; 2],
) -> Vec<([usize; 2], f64)> {
    let r: [usize; NUM_KINDS] = std::array::from_fn(|k| (unseen.0[k] as usize).min(4));
    let mut out = Vec::new();
    for (i, a) in pops[0].iter().enumerate() {
        'second: for (j, b) in pops[1].iter().enumerate() {
            let mut lw = weights[0].get(i).copied().unwrap_or(0.0)
                + weights[1].get(j).copied().unwrap_or(0.0);
            for k in 0..NUM_KINDS {
                let (x, y) = (a.hand.0[k] as usize, b.hand.0[k] as usize);
                if x + y > r[k] {
                    continue 'second;
                }
                lw += ln_fact(r[k] - x) + ln_fact(r[k] - y) - ln_fact(r[k] - x - y);
            }
            out.push(([i, j], lw));
        }
    }
    out
}

/// One whole layout: the base layout with the three seats' lines written in
/// and the undrawn wall holding every other tile in a random order. `None` if
/// the lines use a tile more often than it exists.
pub fn assemble<R: Rng + ?Sized>(
    rec: &Record,
    base: &Base,
    seats: &[Seat; 3],
    lines: [&Line; 3],
    rng: &mut R,
) -> Option<Vec<Tile>> {
    use rand::seq::SliceRandom;
    let mut wall = base.wall.clone();
    // The tiles of the whole set by index (bonus tiles too), as the base holds them.
    let mut left: HashMap<u8, i32> = HashMap::new();
    for t in &wall {
        *left.entry(t.index()).or_insert(0) += 1;
    }
    for (seat, line) in seats.iter().zip(lines) {
        seat.write(line, &mut wall, rng);
    }
    let undrawn: std::collections::HashSet<usize> = rec.undrawn.iter().copied().collect();
    for (q, t) in wall.iter().enumerate() {
        if !undrawn.contains(&q) {
            *left.entry(t.index()).or_insert(0) -= 1;
        }
    }
    let mut rest: Vec<Tile> = Vec::with_capacity(rec.undrawn.len());
    let mut kinds: Vec<(u8, i32)> = left.into_iter().collect();
    kinds.sort_unstable();
    for (k, c) in kinds {
        if c < 0 {
            return None;
        }
        for _ in 0..c {
            rest.push(Tile::from_index(k));
        }
    }
    if rest.len() != rec.undrawn.len() {
        return None;
    }
    rest.shuffle(rng);
    for (&q, t) in rec.undrawn.iter().zip(rest) {
        wall[q] = t;
    }
    Some(wall)
}

/// `count` picks among candidates with log weights `d`, each taken as often as
/// it weighs (evenly spaced over the summed weights from the start `u` in
/// 0..1: a candidate's count is its share rounded down or up), and the
/// candidates' effective number. `None` if no candidate has any weight.
pub fn resample(d: &[f64], count: usize, u: f64) -> Option<(Vec<usize>, f64)> {
    let top = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() || count == 0 {
        return None;
    }
    let w: Vec<f64> = d.iter().map(|x| (x - top).exp()).collect();
    let sum: f64 = w.iter().sum();
    let ess = sum * sum / w.iter().map(|x| x * x).sum::<f64>();
    let step = sum / count as f64;
    let mut at = u.clamp(0.0, 1.0 - 1e-12) * step;
    let (mut out, mut acc) = (Vec::with_capacity(count), 0.0f64);
    for (i, x) in w.iter().enumerate() {
        acc += x;
        while out.len() < count && at < acc {
            out.push(i);
            at += step;
        }
    }
    // (rounding at the very end of the sum)
    let last = w.iter().rposition(|&x| x > 0.0)?;
    out.resize(count, last);
    Some((out, ess))
}

/// Joined layouts drawn again by their whole weight ([`reweigh`]).
pub struct Reweighed {
    /// The triples drawn (indices of the three seats' lines).
    pub picks: Vec<[usize; 3]>,
    /// The wall each was weighed on.
    pub walls: Vec<Vec<Tile>>,
    /// The log weight of each by the replay.
    pub logw: Vec<f64>,
    /// The candidates weighed.
    pub candidates: usize,
    /// How many of them the replay accepts.
    pub replayed: usize,
    /// The effective number of the candidates under their weights.
    pub ess: f64,
    /// The spread (standard deviation) of the log of what the replay says
    /// more or less than the lines, over the candidates that replay.
    pub spread: f64,
    /// How many different candidates were drawn.
    pub distinct: usize,
    /// The network calls of the weighing (one for each distinct factor).
    pub calls: usize,
    /// The network calls of weighing the candidates one by one.
    pub single_calls: usize,
}

/// The layouts of a record that does not read how a discard was thrown
/// ([`Record::without_marks`]) when the model reads it all the same.
///
/// Then the weight of a layout does not split by seat: a seat's factor reads
/// how every seat threw its tiles, and that differs from layout to layout. The
/// seats' lines price each factor on the base layout's marks, so they only
/// propose. Each candidate `picks` (from [`join`]) is written into a wall and
/// weighed in full by [`Record::log_weight`] on that wall's own marks, and
/// `count` of them are drawn by what the replay says more or less than the
/// lines. A layout's weight also reads the order of its dealt tiles (which
/// tile the dealer drew last), so each one drawn keeps the wall it was weighed
/// on. For a model that does not read the mark every candidate weighs alike
/// and the draw changes nothing. The error says what failed.
pub fn reweigh<R: Rng + ?Sized>(
    seats: &[Seat; 3],
    pops: [&[Line]; 3],
    picks: &[[usize; 3]],
    count: usize,
    rng: &mut R,
) -> Result<Reweighed, String> {
    reweigh_by(seats[0].model, seats, pops, picks, count, rng)
}

/// [`reweigh`] with the whole layouts weighed by `model`, which need not be
/// the network the seats price their lines with. Seats that draw with a
/// smaller network (one that reads no mark) then only propose, with the mark
/// or without, and each layout drawn carries the weight `model` gives its
/// wall (`evkey run seat_net=`).
pub fn reweigh_by<R: Rng + ?Sized>(
    model: &Model,
    seats: &[Seat; 3],
    pops: [&[Line]; 3],
    picks: &[[usize; 3]],
    count: usize,
    rng: &mut R,
) -> Result<Reweighed, String> {
    use rand::seq::SliceRandom;
    let (rec, base) = (seats[0].rec, seats[0].base);
    let mut walls = Vec::with_capacity(picks.len());
    let mut likes = Vec::with_capacity(picks.len());
    for (l, ix) in picks.iter().enumerate() {
        let lines = [&pops[0][ix[0]], &pops[1][ix[1]], &pops[2][ix[2]]];
        let wall = assemble(rec, base, seats, lines, rng)
            .ok_or(format!("candidate {l}: the tiles do not add up"))?;
        likes.push(lines.iter().map(|x| x.log_like).sum::<f64>());
        walls.push(wall);
    }
    // All candidates at once: the network's passes batched, and a factor the
    // candidates share asked once (`Record::log_weights`, the same weights).
    let weights = rec.log_weights(model, &walls);
    let mut whole = Vec::with_capacity(picks.len());
    let mut off = Vec::with_capacity(picks.len());
    for (w, like) in weights.logw.iter().zip(&likes) {
        let v = w.unwrap_or(f64::NEG_INFINITY);
        off.push(if v.is_finite() && like.is_finite() {
            v - like
        } else {
            f64::NEG_INFINITY
        });
        whole.push(v);
    }
    let (mut chosen, ess) =
        resample(&off, count, rng.gen::<f64>()).ok_or("no joined layout replays")?;
    chosen.shuffle(rng);
    let fin: Vec<f64> = off.iter().copied().filter(|x| x.is_finite()).collect();
    let mean = fin.iter().sum::<f64>() / fin.len() as f64;
    let spread = (fin.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / fin.len() as f64).sqrt();
    let distinct: std::collections::HashSet<usize> = chosen.iter().copied().collect();
    Ok(Reweighed {
        picks: chosen.iter().map(|&i| picks[i]).collect(),
        walls: chosen.iter().map(|&i| walls[i].clone()).collect(),
        logw: chosen.iter().map(|&i| whole[i]).collect(),
        candidates: off.len(),
        replayed: fin.len(),
        ess,
        spread,
        distinct: distinct.len(),
        calls: weights.calls,
        single_calls: weights.single_calls,
    })
}

/// The sum of the log factors [`Record::replay`] finds for `seat` in `wall`
/// (no cache), with the model's value of each: `None` if the wall is
/// inconsistent. The check of [`Seat`]'s own factors.
pub fn replay_seat(rec: &Record, model: &Model, wall: &[Tile], seat: usize) -> Option<f64> {
    let mut pending = Vec::new();
    rec.replay(wall, &Cache::new(), &mut pending)?;
    Some(
        pending
            .iter()
            .filter(|p| (p.key.slot % 4) as usize == seat)
            .map(|p| Record::eval(model, p))
            .sum(),
    )
}

/// The tiles hidden from the observer that no seat has given up: the other
/// hands and the undrawn wall, as counts (bonus tiles left out).
pub fn unseen_now(rec: &Record) -> TileCounts {
    rec.state.unseen(rec.observer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn a_factors_key_holds_all_that_names_it() {
        // Read back from the key's bits, so no two factors share one.
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        for _ in 0..2_000 {
            let mut hand = TileCounts::new();
            hand.0.iter_mut().for_each(|c| *c = rng.gen_range(0..=4));
            let (item, tile) = (
                rng.gen_range(0..300),
                Tile::from_index(rng.gen_range(0..34)),
            );
            for (key, tag) in [
                (Key::own(item, &hand, Some(tile)), u64::from(tile.index())),
                (Key::own(item, &hand, None), 63),
                (Key::win(item, &hand), 64),
            ] {
                let Key(a, b) = key;
                let count = |k: usize| match k {
                    0..=15 => a >> (3 * k) & 7,
                    16..=31 => b >> (3 * (k - 16)) & 7,
                    _ => b >> (48 + 3 * (k - 32)) & 7,
                };
                assert!((0..NUM_KINDS).all(|k| count(k) == u64::from(hand.0[k])));
                assert_eq!((a >> 48, b >> 54), (item as u64, tag));
            }
        }
    }
}
