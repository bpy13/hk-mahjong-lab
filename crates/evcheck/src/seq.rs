//! A sampler of the benchmark's layouts that never starts at the real layout:
//! the record's weight is switched on one turn at a time (Task 52 of
//! `docs/plans/2026-11-16-self-play-network.md`).
//!
//! The plain walk ([`crate::walk`]) starts at the real wall. From the 48th
//! discard it does not leave it, and a walk started anywhere else does not
//! find layouts as heavy (`docs/study-results/2026-12-13-review-ev.md`, §2).
//! Before any turn the weight is flat, so a free start is already a fair draw;
//! this sampler keeps it fair while the turns come in:
//!
//! 1. **Start.** `particles` layouts, each built from what the observer saw
//!    ([`Record::free_layout`]) and moved `cold` steps among the consistent
//!    layouts (stage 0: the weight of the first 0 turns, which is flat).
//! 2. **Stage `k`** (`k = 1 ..` the record's items): the target becomes the
//!    weight of the first `k` items ([`Record::replay_upto`]). The factors item
//!    `k - 1` adds are switched on in steps of power (0 to 1), each step as
//!    large as keeps `keep` of what the weights were worth (conditional
//!    effective sample size). After each step, when the weights are worth
//!    fewer than `resample` x `particles` layouts, the layouts are redrawn in
//!    proportion to their weights (systematic resampling) and the weights made
//!    equal; then each layout walks `moves` Metropolis steps under the target
//!    of that step, the first `focus` of them swapping a tile of the seat that
//!    acted in item `k - 1`. A stage whose factors are all 0 (no other seat
//!    had a choice) is skipped.
//! 3. **End.** At the last stage the target is the benchmark's own posterior.
//!    The layouts are redrawn once more by weight, each walks `thin` steps and
//!    has its undrawn wall reshuffled: the kept layouts, of equal weight.
//!
//! This is a sequential Monte Carlo sampler (Del Moral, Doucet and Jasra
//! 2006) with the data as the tempering path. The product over stages of the
//! mean weight factor estimates the chance of the record given the layout's
//! uniform prior, up to a constant shared by every run on the same record:
//! [`SeqRun::log_z`] weights independent runs of one position against each
//! other, as `ais` weights cooled walks.
//!
//! The sampler reads the record only through [`Record::free_layout`] and the
//! replay, so a different real wall with the same public story gives the same
//! layouts.

use crate::model::Model;
use crate::record::Record;
use crate::walk::{record_walk_from, RecordTarget, Stats, Target};
use mahjong_tiles::Tile;
use rand::Rng;

/// The sampler's sizes (module docs).
#[derive(Clone, Copy, Debug)]
pub struct SeqSpec {
    /// Layouts carried through the stages, and kept at the end.
    pub particles: usize,
    /// Steps among the consistent layouts from each built start.
    pub cold: usize,
    /// Metropolis steps of each layout at each stage.
    pub moves: usize,
    /// Steps of each layout after the last redraw.
    pub thin: usize,
    /// Redraw when the weights are worth under this share of the layouts.
    pub resample: f64,
    /// Each step of a turn's power keeps this share of what the weights were
    /// worth (module docs, step 2).
    pub keep: f64,
    /// Of each layout's `moves` at a stage, this many swap a tile of the seat
    /// that acted in the newest item (the rest any hidden tile).
    pub focus: usize,
}

/// What one run of the sampler gives.
#[derive(Clone, Debug)]
pub struct SeqRun {
    /// The kept layouts, one a particle, of equal weight.
    pub walls: Vec<Vec<Tile>>,
    /// Their log weights under the whole record.
    pub logw: Vec<f64>,
    /// The log of the estimated chance of the record (module docs).
    pub log_z: f64,
    /// Before the last redraw: what the weights were worth, as a share of the
    /// particles (1: all equal).
    pub ess: f64,
    /// The smallest such share after any stage's weighing.
    pub min_ess: f64,
    /// Stages with at least one non-zero factor.
    pub stages: usize,
    /// Redraws made (the last one included).
    pub resamples: usize,
    /// Distinct starts the kept layouts descend from.
    pub lineages: usize,
    /// Attempts [`Record::free_layout`] needed, over all particles.
    pub start_tries: usize,
    /// The walk's counts over all particles.
    pub stats: Stats,
    /// Network calls made.
    pub evals: u64,
    /// The median log weight of the particles under the record so far, at the
    /// start and after each of 40 evenly spaced stages (41 values).
    pub path: Vec<f64>,
}

/// Attempts to build one start.
const START_TRIES: usize = 200;

/// What normalised weights `w` are worth, as a share of their number.
fn ess_share(logw: &[f64]) -> f64 {
    let m = logw.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return 0.0;
    }
    let w: Vec<f64> = logw.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = w.iter().sum();
    let s2: f64 = w.iter().map(|x| x * x).sum();
    s * s / s2 / w.len() as f64
}

/// `log(mean(exp(x)))`.
fn log_mean_exp(x: &[f64]) -> f64 {
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return f64::NEG_INFINITY;
    }
    m + (x.iter().map(|v| (v - m).exp()).sum::<f64>() / x.len() as f64).ln()
}

/// Systematic resampling: the indices of `n` draws in proportion to
/// `exp(logw)`.
fn systematic<R: Rng + ?Sized>(logw: &[f64], rng: &mut R) -> Vec<usize> {
    let n = logw.len();
    let m = logw.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = logw.iter().map(|x| (x - m).exp()).collect();
    let total: f64 = w.iter().sum();
    let u0: f64 = rng.gen::<f64>() / n as f64;
    let mut out = Vec::with_capacity(n);
    let (mut acc, mut i) = (w[0] / total, 0usize);
    for k in 0..n {
        let u = u0 + k as f64 / n as f64;
        while u > acc && i + 1 < n {
            i += 1;
            acc += w[i] / total;
        }
        out.push(i);
    }
    out
}

/// The log weight of `wall` given the first `upto` items, the last at `power`.
fn weight(t: &mut RecordTarget, wall: &[Tile], upto: usize, power: f64) -> f64 {
    t.upto = upto;
    t.last_power = power;
    t.accept(wall, f64::NEG_INFINITY)
        .unwrap_or(f64::NEG_INFINITY)
}

/// The largest step `delta <= left` of the newest item's power after which the
/// reweighted layouts keep at least `keep` of what they were worth (the
/// conditional effective sample size of Zhou, Johansen and Aston 2016).
fn next_power(logw: &[f64], add: &[f64], left: f64, keep: f64) -> f64 {
    let m = logw.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = logw.iter().map(|x| (x - m).exp()).collect();
    let total: f64 = w.iter().sum();
    let share = |d: f64| -> f64 {
        let top = add.iter().cloned().fold(f64::NEG_INFINITY, f64::max) * d;
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for (wi, ai) in w.iter().zip(add) {
            let e = (d * ai - top).exp();
            s1 += wi / total * e;
            s2 += wi / total * e * e;
        }
        s1 * s1 / s2
    };
    if share(left) >= keep {
        return left;
    }
    let (mut lo, mut hi) = (0.0f64, left);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if share(mid) >= keep {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo.max(left * 1e-4)
}

fn median(x: &[f64]) -> f64 {
    let mut v: Vec<f64> = x.iter().copied().filter(|v| v.is_finite()).collect();
    if v.is_empty() {
        return f64::NEG_INFINITY;
    }
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    v[v.len() / 2]
}

/// One run of the sampler (module docs). `None` if no start could be built or
/// every layout lost its weight.
pub fn seq_sample<R: Rng + ?Sized>(
    rec: &Record,
    model: &Model,
    spec: &SeqSpec,
    rng: &mut R,
) -> Option<SeqRun> {
    let n = spec.particles.max(1);
    let mut start_tries = 0usize;
    let mut walls: Vec<Vec<Tile>> = Vec::with_capacity(n);
    for _ in 0..n {
        let mut found = None;
        for _ in 0..START_TRIES {
            start_tries += 1;
            if let Some(w) = rec.free_layout(rng, 1) {
                found = Some(w);
                break;
            }
        }
        walls.push(found?);
    }
    let mut target = RecordTarget::new(rec, model);
    target.upto = 0;
    let mut walk = record_walk_from(rec, target, walls[0].clone());
    // Stage 0: the weight is flat (log 0) on every consistent layout.
    let mut cur = vec![0.0f64; n];
    for w in walls.iter_mut() {
        walk.wall = std::mem::take(w);
        walk.logw = 0.0;
        walk.steps(spec.cold, rng);
        *w = std::mem::take(&mut walk.wall);
    }
    let items = rec.items.len();
    let all_from = rec.hidden_drawn.clone();
    let seat_from: Vec<Vec<usize>> = (0..4u8)
        .map(|s| {
            rec.hidden_drawn
                .iter()
                .copied()
                .filter(|&q| rec.owner[q] == Some(s))
                .collect()
        })
        .collect();
    let marks: Vec<usize> = (0..=40).map(|j| j * items / 40).collect();
    let mut path = vec![0.0f64];
    let mut lw = vec![0.0f64; n]; // log importance weights
    let mut origin: Vec<usize> = (0..n).collect();
    let (mut log_z, mut min_ess, mut stages, mut resamples) = (0.0f64, 1.0f64, 0usize, 0usize);
    // What item `k - 1` adds to each layout's log weight, and the weight before it.
    let mut base = vec![0.0f64; n];
    let mut add = vec![0.0f64; n];
    for k in 1..=items {
        for i in 0..n {
            base[i] = cur[i];
            add[i] = weight(&mut walk.target, &walls[i], k, 1.0) - base[i];
        }
        if add.iter().all(|&x| x == 0.0) {
            if let Some(j) = marks.iter().position(|&m| m == k) {
                path.resize(j + 1, median(&cur));
            }
            continue;
        }
        let mut power = 0.0f64;
        while power < 1.0 {
            let delta = next_power(&lw, &add, 1.0 - power, spec.keep);
            power = if 1.0 - power - delta < 1e-9 {
                1.0
            } else {
                power + delta
            };
            stages += 1;
            // log Z grows by the log of the weighted mean of the increments.
            let before = log_mean_exp(&lw);
            for i in 0..n {
                lw[i] += delta * add[i];
                cur[i] = base[i] + power * add[i];
            }
            let after = log_mean_exp(&lw);
            if !after.is_finite() {
                return None;
            }
            log_z += after - before;
            let share = ess_share(&lw);
            min_ess = min_ess.min(share);
            let last = k == items && power == 1.0;
            if last {
                break;
            }
            if share < spec.resample {
                let pick = systematic(&lw, rng);
                walls = pick.iter().map(|&i| walls[i].clone()).collect();
                cur = pick.iter().map(|&i| cur[i]).collect();
                origin = pick.iter().map(|&i| origin[i]).collect();
                lw.iter_mut().for_each(|x| *x = 0.0);
                resamples += 1;
            }
            let seat = rec.items[k - 1].seat as usize;
            let focus = if seat_from[seat].is_empty() {
                0
            } else {
                spec.focus.min(spec.moves)
            };
            for i in 0..n {
                walk.target.upto = k;
                walk.target.last_power = power;
                walk.wall = std::mem::take(&mut walls[i]);
                walk.logw = cur[i];
                if focus > 0 {
                    walk.set_from(seat_from[seat].clone());
                    walk.steps(focus, rng);
                    walk.set_from(all_from.clone());
                }
                walk.steps(spec.moves - focus, rng);
                walls[i] = std::mem::take(&mut walk.wall);
                cur[i] = walk.logw;
                base[i] = weight(&mut walk.target, &walls[i], k - 1, 1.0);
                add[i] = weight(&mut walk.target, &walls[i], k, 1.0) - base[i];
            }
        }
        if let Some(j) = marks.iter().position(|&m| m == k) {
            path.resize(j + 1, median(&cur));
        }
    }
    walk.target.upto = usize::MAX;
    walk.target.last_power = 1.0;
    path.resize(41, median(&cur));
    let ess = ess_share(&lw);
    let pick = systematic(&lw, rng);
    walls = pick.iter().map(|&i| walls[i].clone()).collect();
    cur = pick.iter().map(|&i| cur[i]).collect();
    origin = pick.iter().map(|&i| origin[i]).collect();
    resamples += 1;
    let mut logw = Vec::with_capacity(n);
    for w in walls.iter_mut() {
        walk.wall = std::mem::take(w);
        walk.logw = cur[logw.len()];
        walk.steps(spec.thin, rng);
        walk.reshuffle(rng);
        logw.push(walk.logw);
        *w = std::mem::take(&mut walk.wall);
    }
    let mut lineages = origin.clone();
    lineages.sort_unstable();
    lineages.dedup();
    Some(SeqRun {
        walls,
        logw,
        log_z,
        ess,
        min_ess,
        stages,
        resamples,
        lineages: lineages.len(),
        start_tries,
        stats: walk.stats,
        evals: walk.target.evals,
        path,
    })
}
