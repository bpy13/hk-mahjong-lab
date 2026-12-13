//! A Metropolis walk over layouts.
//!
//! The target is the posterior of the layout given what the observer saw:
//! uniform over walls x the weight of [`crate::record`]. One **step**:
//!
//! 1. pick position `i` uniformly from the `from` list and `j` uniformly from
//!    the `to` list. Both lists are fixed for the whole walk, so the chance of
//!    proposing the pair does not depend on the layout, and swapping the same
//!    pair again undoes the move: the proposal is symmetric;
//! 2. if the swap changes nothing (same position, same tile kind, or two tiles
//!    of the same dealt hand) the step ends: it still counts as a step;
//! 3. otherwise swap, and accept with probability `min(1, (w'/w)^beta)`; an
//!    inconsistent layout has `w' = 0` and is always refused.
//!
//! **Why no-ops count as steps.** Redrawing the pair until it changes something
//! would make the proposal depend on how many pairs change something in the
//! current layout, which differs between layouts: an asymmetric proposal that
//! the plain acceptance rule does not correct. Thinning is therefore by steps,
//! never by evaluated proposals.
//!
//! **The undrawn wall.** Its order does not enter the weight, so
//! [`Walk::reshuffle`] redraws it uniformly (an exact Gibbs move).
//!
//! **Early refusal.** The uniform number `u` is drawn before the weight is
//! computed. Each factor is a log-probability, at most 0, so the factors known
//! so far bound the weight from above; once the bound falls under
//! `w + ln(u) / beta` the proposal is refused without computing the rest. The
//! decision is the same as with the full weight ([`RecordTarget::early`]).
//!
//! `beta = 1` is the plain walk. `beta < 1` is a tempered walk: its samples
//! need the importance weight `w^(1 - beta)`. `beta = 0` moves freely among the
//! consistent layouts (used to start a walk far from the real layout).

use crate::model::Model;
use crate::record::{Cache, Pending, Record};
use mahjong_tiles::Tile;
use rand::seq::SliceRandom;
use rand::Rng;

/// A log weight over walls.
pub trait Target {
    /// `Some(log w)` if `wall` is consistent, has positive weight and
    /// `log w >= threshold`; `None` otherwise. With `threshold = -inf` this is
    /// the log weight.
    fn accept(&mut self, wall: &[Tile], threshold: f64) -> Option<f64>;
    /// Whether `wall` is consistent (weight not known to be 0 by the hard
    /// constraints alone).
    fn consistent(&mut self, wall: &[Tile]) -> bool;
}

/// Counts of one walk.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Steps taken.
    pub steps: u64,
    /// Steps whose swap changed nothing.
    pub noops: u64,
    /// Steps that would have put a bonus tile into a hand (refused at once).
    pub bonus: u64,
    /// Swaps weighed (neither of the above).
    pub weighed: u64,
    /// Swaps accepted.
    pub accepted: u64,
}

/// The walk (module docs).
pub struct Walk<T: Target> {
    /// The target.
    pub target: T,
    /// The current layout.
    pub wall: Vec<Tile>,
    /// Its log weight (NaN while `beta = 0`).
    pub logw: f64,
    from: Vec<usize>,
    to: Vec<usize>,
    undrawn: Vec<usize>,
    /// Positions with the same non-zero group are one unordered dealt hand.
    group: Vec<u8>,
    beta: f64,
    /// Counts since the start.
    pub stats: Stats,
}

impl<T: Target> Walk<T> {
    /// A walk from `wall` (consistent, positive weight). `from`: the positions
    /// the first tile of a swap comes from; `to`: where the second comes from;
    /// `undrawn`: the positions [`Walk::reshuffle`] permutes; `group`: per
    /// position, 0 or the id of an unordered set.
    ///
    /// # Panics
    /// Panics if `wall` has weight 0.
    pub fn new(
        mut target: T,
        wall: Vec<Tile>,
        from: Vec<usize>,
        to: Vec<usize>,
        undrawn: Vec<usize>,
        group: Vec<u8>,
    ) -> Walk<T> {
        let logw = target
            .accept(&wall, f64::NEG_INFINITY)
            .expect("the starting layout has positive weight");
        Walk {
            target,
            wall,
            logw,
            from,
            to,
            undrawn,
            group,
            beta: 1.0,
            stats: Stats::default(),
        }
    }

    /// Sets the positions the first tile of a swap comes from. The proposal
    /// stays symmetric for any fixed list (swapping the same two positions
    /// undoes a swap), so walks may switch lists between runs of steps.
    pub fn set_from(&mut self, from: Vec<usize>) {
        self.from = from;
    }

    /// Sets the exponent of the target (module docs).
    pub fn set_beta(&mut self, beta: f64) {
        assert!((0.0..=1.0).contains(&beta));
        if self.logw.is_nan() && beta > 0.0 {
            self.logw = self
                .target
                .accept(&self.wall, f64::NEG_INFINITY)
                .unwrap_or(f64::NEG_INFINITY);
        }
        self.beta = beta;
    }

    /// One step (module docs).
    pub fn step<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        self.stats.steps += 1;
        if self.from.is_empty() || self.to.is_empty() {
            self.stats.noops += 1;
            return;
        }
        let i = self.from[rng.gen_range(0..self.from.len() as u32) as usize];
        let j = self.to[rng.gen_range(0..self.to.len() as u32) as usize];
        let same_set = self.group[i] != 0 && self.group[i] == self.group[j];
        if i == j || self.wall[i] == self.wall[j] || same_set {
            self.stats.noops += 1;
            return;
        }
        if self.wall[i].is_bonus() || self.wall[j].is_bonus() {
            self.stats.bonus += 1;
            return;
        }
        self.stats.weighed += 1;
        let u: f64 = rng.gen();
        self.wall.swap(i, j);
        let accepted = if self.beta == 0.0 {
            let ok = self.target.consistent(&self.wall);
            if ok {
                self.logw = f64::NAN;
            }
            ok
        } else if self.logw == f64::NEG_INFINITY {
            // Leaving a zero-weight start of a `beta = 0` phase: take anything
            // with positive weight.
            match self.target.accept(&self.wall, f64::NEG_INFINITY) {
                Some(w) => {
                    self.logw = w;
                    true
                }
                None => false,
            }
        } else {
            let threshold = self.logw + u.ln() / self.beta;
            match self.target.accept(&self.wall, threshold) {
                Some(w) => {
                    self.logw = w;
                    true
                }
                None => false,
            }
        };
        if accepted {
            self.stats.accepted += 1;
        } else {
            self.wall.swap(i, j);
        }
    }

    /// `n` steps.
    pub fn steps<R: Rng + ?Sized>(&mut self, n: usize, rng: &mut R) {
        for _ in 0..n {
            self.step(rng);
        }
    }

    /// Redraws the order of the undrawn wall uniformly (the weight is unchanged).
    pub fn reshuffle<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        let mut tiles: Vec<Tile> = self.undrawn.iter().map(|&p| self.wall[p]).collect();
        tiles.shuffle(rng);
        for (&p, t) in self.undrawn.iter().zip(tiles) {
            self.wall[p] = t;
        }
    }
}

/// The posterior of a [`Record`] under a [`Model`], with a cache of factors.
pub struct RecordTarget<'a> {
    pub rec: &'a Record,
    pub model: &'a Model,
    cache: Cache,
    pending: Vec<Pending>,
    /// Refuse as soon as the bound allows (module docs). `false` computes
    /// every factor first; the walk is the same either way.
    pub early: bool,
    /// Network calls made.
    pub evals: u64,
    /// Entries after which the cache is emptied.
    pub cache_cap: usize,
    /// Only the factors of the first `upto` items count ([`Record::replay_upto`];
    /// `usize::MAX`, the default: all of them).
    pub upto: usize,
    /// The factors of item `upto - 1` count this many times (default 1): the
    /// steps between two turns of [`crate::seq`].
    pub last_power: f64,
}

impl<'a> RecordTarget<'a> {
    /// The target of `rec` under `model`.
    pub fn new(rec: &'a Record, model: &'a Model) -> RecordTarget<'a> {
        RecordTarget {
            rec,
            model,
            cache: Cache::new(),
            pending: Vec::new(),
            early: true,
            evals: 0,
            cache_cap: 400_000,
            upto: usize::MAX,
            last_power: 1.0,
        }
    }

    /// Entries in the cache.
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }
}

impl Target for RecordTarget<'_> {
    fn accept(&mut self, wall: &[Tile], threshold: f64) -> Option<f64> {
        self.pending.clear();
        let (_, known) = self.rec.replay_upto(
            wall,
            &self.cache,
            &mut self.pending,
            self.upto,
            self.last_power,
        )?;
        let mut total = known;
        if self.early && total < threshold {
            return None;
        }
        if self.cache.len() + self.pending.len() > self.cache_cap {
            // Start over; the factors found in the cache are already in `total`.
            self.cache.clear();
        }
        for p in self.pending.drain(..) {
            let lp = Record::eval(self.model, &p);
            self.evals += 1;
            self.cache.insert(p.key, lp);
            if (p.key.slot / 8) as usize + 1 == self.upto && self.last_power != 1.0 {
                total += lp * self.last_power;
            } else {
                total += lp;
            }
            if self.early && total < threshold {
                return None;
            }
        }
        (total.is_finite() && total >= threshold).then_some(total)
    }

    fn consistent(&mut self, wall: &[Tile]) -> bool {
        self.pending.clear();
        self.rec
            .replay(wall, &self.cache, &mut self.pending)
            .is_some()
    }
}

/// The walk of a record: swaps between a hidden drawn position and any hidden
/// drawn or undrawn position, each dealt hand an unordered set.
pub fn record_walk<'a>(rec: &'a Record, model: &'a Model) -> Walk<RecordTarget<'a>> {
    record_walk_from(rec, RecordTarget::new(rec, model), rec.wall.clone())
}

/// [`record_walk`] from `wall` (consistent, positive weight under `target`)
/// instead of the real wall.
pub fn record_walk_from<'a>(
    rec: &'a Record,
    target: RecordTarget<'a>,
    wall: Vec<Tile>,
) -> Walk<RecordTarget<'a>> {
    let mut to = rec.hidden_drawn.clone();
    to.extend(&rec.undrawn);
    let mut group = vec![0u8; rec.wall.len()];
    for (pos, g) in group.iter_mut().enumerate().take(53) {
        // The deal: positions 0-13, 14-26, 27-39, 40-52 (seat + 1 as the id).
        *g = rec.owner[pos].map_or(0, |p| p + 1);
    }
    Walk::new(
        target,
        wall,
        rec.hidden_drawn.clone(),
        to,
        rec.undrawn.clone(),
        group,
    )
}
