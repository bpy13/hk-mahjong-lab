//! Search on top of the network, with every option scored (plan 2026-11-16
//! Task 38; `docs/solver.md` §4, "Every option scored").
//!
//! The same search as `netpimc` ([`crate::pimc::pimc_with_leaf`]: the network's
//! top `candidates` moves, its first choice as the baseline, determinizations
//! from a [`WorldSampler`], rollouts by the `fast` bots or the network, an
//! optional value-head leaf), with three additions for grading:
//!
//! * **One settings struct**, [`SearchSettings`]: `candidates`, `samples`,
//!   `rollout` (`fast` / `net`), `leaf_depth` (`None` plays to the end),
//!   `belief` (the world sampler), `threads`, `seed`, `time_limit`, `z` and
//!   `stop` (a flag another thread sets to end the search early).
//! * **Forced-in moves.** [`NetSearch::analyse`] takes moves that are always
//!   scored, however low the network ranks them (the move a player made, when
//!   grading it).
//! * **Root-fixed scoring.** Determinization `i` is drawn from (`seed`, `i`)
//!   alone, and the rollout after move `a` in it uses a generator seeded from
//!   (`seed`, `i`, `a`'s action code), so a move's result in a sample does not
//!   depend on which other moves are scored. [`NetSearch::score_move`] therefore
//!   gives one move exactly the numbers it would get inside any other call with
//!   the same seed and sample count. Every option carries its mean, its standard
//!   error, and the paired difference (with standard error) to the best option
//!   and to the network's move; [`NetSearch::score_all`] scores every legal move.
//!
//! `netpimc` itself is unchanged (its rollouts share one generator per sample,
//! so its numbers for a move depend on the other candidates); `netsearch:` is the
//! agent spec of this module ([`crate::agent`]).
//!
//! **Threads.** `threads = 1` runs every sample on the calling thread and never
//! touches rayon (the app's WebAssembly build and callers that are themselves
//! parallel); `threads = 0` uses rayon's current pool; `threads = t > 1` a pool
//! of `t` threads built once with the search. Without a time limit the result is
//! the same bit for bit on any number of threads.
//!
//! **Parts.** Where no shared-memory threads exist (the app's WebAssembly runs
//! each worker thread as its own instance), [`NetSearch::analyse_part`] plays
//! one worker's share of the samples and [`NetSearch::merge_parts`] adds the
//! shares up: the same result bit for bit as [`NetSearch::analyse`] without a
//! time limit (plan 2026-11-16 Task 53).
//!
//! **No peeking.** The candidates come from the network, which sees only the
//! acting player's view, and determinizations are drawn from the sorted hidden
//! pool, so two positions that differ only in hidden tiles give identical output.

use crate::net::{Mlp, NetAtTemperature, NetPolicy, ValueHead};
use crate::pimc::{
    clipped_weights, mean_se, weighted_mean_se, ActionStats, Analysis, LeafValue, Rollout, Sample,
};
use crate::world::{sample_world_from, WorldSampler};
use mahjong_games::{play_out, Game, Policy};
use mahjong_hk::{Action, State};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use web_time::Instant;

/// Who plays the rollouts after a candidate move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RolloutKind {
    /// The `fast` bot for the searcher, a defending `fast` for the others
    /// ([`Rollout::for_seat`]): microseconds a move.
    #[default]
    Fast,
    /// The network in every seat: about 1.5 ms a move.
    Net,
    /// The network in every seat, each move drawn at temperature 1
    /// ([`NetAtTemperature`]; plan 2026-11-16 Task 58: the network's own play).
    NetSampled,
}

/// Every setting of the search (see the module docs).
#[derive(Clone, Debug)]
pub struct SearchSettings {
    /// How many of the network's top moves are scored (at least 1).
    pub candidates: usize,
    /// Determinizations (the most, if `time_limit` stops the search first).
    pub samples: usize,
    /// Rollout policy.
    pub rollout: RolloutKind,
    /// `Some(d)`: stop each rollout at the searcher's first turn after `d`
    /// discards and take the network's value head there ([`LeafValue`]);
    /// `None`: play to the end of the hand.
    pub leaf_depth: Option<usize>,
    /// How determinizations are drawn (best-of-K or the belief model).
    pub belief: WorldSampler,
    /// 1: the calling thread only; 0: rayon's current pool; `t`: a pool of `t`.
    pub threads: usize,
    /// Seed of every determinization and rollout.
    pub seed: u64,
    /// Stop after this long (checked between batches of samples).
    pub time_limit: Option<Duration>,
    /// Standard errors a move must beat the network's move by to be played
    /// instead of it ([`NetAnalysis::choose`]).
    pub z: f64,
    /// Set from another thread to stop the search after the batch in hand; the
    /// result then holds the samples played so far (the app's `cancel`).
    pub stop: Option<Arc<AtomicBool>>,
}

impl Default for SearchSettings {
    /// `k 3, n 64, fast, full`: the centre of Task 39's grid.
    fn default() -> Self {
        SearchSettings {
            candidates: 3,
            samples: 64,
            rollout: RolloutKind::Fast,
            leaf_depth: None,
            belief: WorldSampler::BestOfK,
            threads: 0,
            seed: 0,
            time_limit: None,
            z: 2.0,
            stop: None,
        }
    }
}

/// One scored option of a decision.
#[derive(Clone, Debug)]
pub struct OptionScore {
    pub action: Action,
    /// The network's rank of this move among the legal moves (0 = its choice).
    pub net_rank: usize,
    /// The network's probability of this move (softmax over the legal moves).
    pub prior: f64,
    /// Scored because the caller asked, not because the network ranked it.
    pub forced: bool,
    /// Samples played.
    pub n: u32,
    /// Mean points for the acting player.
    pub mean: f64,
    /// `mean`'s part from the layouts read by the value head at the leaf (each
    /// other layout counts 0), over the same total weight; with
    /// [`OptionScore::results`] it adds up to `mean` (plan 2026-11-16 Task 57).
    /// 0 without a leaf.
    pub value_reads: f64,
    /// `mean`'s part from the layouts whose hand ended (before the leaf, or
    /// played to the end), over the same total weight.
    pub results: f64,
    /// Standard error of `mean`.
    pub se: f64,
    /// Fraction of samples the acting player won (a lower bound with a leaf).
    pub win_rate: f64,
    /// Fraction of samples the acting player dealt in (a lower bound with a leaf).
    pub deal_in_rate: f64,
    /// Fraction of samples that ended in an exhaustive draw (a lower bound with a leaf).
    pub draw_rate: f64,
    /// Mean of (this move's points − the best option's points), at most 0.
    pub to_best: f64,
    /// Standard error of `to_best` (0 for the best option itself).
    pub to_best_se: f64,
    /// Mean of (this move's points − the network move's points).
    pub to_net: f64,
    /// Standard error of `to_net`.
    pub to_net_se: f64,
}

/// The search's view of one decision.
#[derive(Clone, Debug)]
pub struct NetAnalysis {
    pub seat: usize,
    /// Every scored option, best mean first.
    pub options: Vec<OptionScore>,
    /// The network's own move (always scored).
    pub network: Action,
    /// Determinizations played.
    pub samples: usize,
    pub elapsed: Duration,
}

impl NetAnalysis {
    /// The option with the best mean.
    pub fn best(&self) -> &OptionScore {
        &self.options[0]
    }

    /// The scores of `action`, if it was scored.
    pub fn get(&self, action: Action) -> Option<&OptionScore> {
        self.options.iter().find(|o| o.action == action)
    }

    /// The move to play: a legal win if scored; else the best-mean option that
    /// beats the network's move by more than `z` standard errors of the paired
    /// difference; else the network's move (as `netpimc`).
    pub fn choose(&self, z: f64) -> Action {
        if let Some(o) = self
            .options
            .iter()
            .find(|o| matches!(o.action, Action::Win | Action::SelfDrawnWin))
        {
            return o.action;
        }
        self.options
            .iter()
            .filter(|o| o.action != self.network && o.to_net > z * o.to_net_se)
            .max_by(|a, b| a.mean.total_cmp(&b.mean))
            .map_or(self.network, |o| o.action)
    }

    /// The same numbers as a [`pimc::Analysis`](Analysis) with the network's
    /// move as the baseline (what [`crate::agent::Agent::search`] returns).
    pub fn to_analysis(&self) -> Analysis {
        Analysis {
            seat: self.seat,
            moves: self
                .options
                .iter()
                .map(|o| ActionStats {
                    action: o.action,
                    n: o.n,
                    mean: o.mean,
                    ci95: 1.96 * o.se,
                    win_rate: o.win_rate,
                    deal_in_rate: o.deal_in_rate,
                    draw_rate: o.draw_rate,
                    diff: o.to_net,
                    diff_se: o.to_net_se,
                })
                .collect(),
            baseline: self.network,
            samples: self.samples,
            elapsed: self.elapsed,
        }
    }
}

/// The network, its settings and (for `threads > 1`) its thread pool.
#[derive(Clone, Debug)]
pub struct NetSearch {
    pub net: Arc<Mlp>,
    settings: SearchSettings,
    leaf: Option<LeafValue>,
    pool: Option<Arc<rayon::ThreadPool>>,
}

/// SplitMix64's finaliser: a well-mixed 64-bit hash.
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl NetSearch {
    /// A search with `net` (a policy network; with `leaf_depth`, one with a
    /// 4-wide `value` output) and `settings`.
    pub fn new(net: Arc<Mlp>, settings: SearchSettings) -> Result<NetSearch, String> {
        if net.output("policy").is_none() {
            return Err("the network has no `policy` output".into());
        }
        let leaf = match settings.leaf_depth {
            Some(d) => Some(LeafValue::new(Arc::clone(&net), d)?),
            None => None,
        };
        let pool = if settings.threads > 1 {
            Some(Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(settings.threads)
                    .build()
                    .map_err(|e| e.to_string())?,
            ))
        } else {
            None
        };
        Ok(NetSearch {
            net,
            settings,
            leaf,
            pool,
        })
    }

    /// The same search with its leaf read by `head` (on this network's trunk)
    /// instead of the network's own value head (plan 2026-11-16 Task 57). `Err`
    /// for a search without a leaf, or a head that does not fit the network.
    pub fn with_value_head(mut self, head: Arc<ValueHead>) -> Result<NetSearch, String> {
        let leaf = self
            .leaf
            .take()
            .ok_or("a value head needs a search with a leaf")?;
        self.leaf = Some(leaf.with_head(head)?);
        Ok(self)
    }

    /// The settings.
    pub fn settings(&self) -> &SearchSettings {
        &self.settings
    }

    /// Scores the network's top `candidates` moves and every move in `forced`
    /// (illegal ones are ignored) for the player to act.
    ///
    /// # Panics
    /// Panics if the hand is over.
    pub fn analyse(&self, state: &State, forced: &[Action]) -> NetAnalysis {
        let moves = self.candidates(state, forced);
        self.run(state, &moves)
    }

    /// One worker's share of [`NetSearch::analyse`]: the samples `i < samples`
    /// with `i % parts == part`, on the calling thread, with neither time limit
    /// nor stop. Returns one row a sample, flat: `[i, log weight, then for every
    /// scored move (in the order [`NetSearch::merge_parts`] expects) its points,
    /// win, deal-in, draw, value read (1 or 0)]`.
    ///
    /// # Panics
    /// Panics if the hand is over or `part >= parts`.
    pub fn analyse_part(
        &self,
        state: &State,
        forced: &[Action],
        part: usize,
        parts: usize,
    ) -> Vec<f64> {
        assert!(part < parts, "part {part} of {parts}");
        let moves = self.candidates(state, forced);
        let seat = state.current_player().expect("hand in progress");
        let mut flat = Vec::new();
        for i in (part..self.settings.samples).step_by(parts) {
            let (log_w, row) = self.sample(state, seat, &moves, i);
            flat.extend([i as f64, log_w]);
            for x in row {
                flat.extend([
                    x.points,
                    x.win.into(),
                    x.deal_in.into(),
                    x.draw.into(),
                    x.value_read.into(),
                ]);
            }
        }
        flat
    }

    /// The analysis from every part's rows of [`NetSearch::analyse_part`]
    /// (concatenated in any order; `elapsed` is 0: the caller times the parts).
    /// Errors unless the rows hold each sample `0..samples` exactly once.
    pub fn merge_parts(
        &self,
        state: &State,
        forced: &[Action],
        rows: &[f64],
    ) -> Result<NetAnalysis, String> {
        let moves = self.candidates(state, forced);
        let width = 2 + 5 * moves.len();
        if !rows.len().is_multiple_of(width) {
            return Err(format!("{} numbers is not rows of {width}", rows.len()));
        }
        let mut by_index: Vec<Option<(f64, Vec<Sample>)>> = vec![None; self.settings.samples];
        for r in rows.chunks(width) {
            let i = r[0] as usize;
            let slot = by_index
                .get_mut(i)
                .filter(|s| s.is_none())
                .ok_or(format!("sample {i} is out of range or twice"))?;
            let row = r[2..]
                .chunks(5)
                .map(|x| Sample {
                    points: x[0],
                    win: x[1] != 0.0,
                    deal_in: x[2] != 0.0,
                    draw: x[3] != 0.0,
                    value_read: x[4] != 0.0,
                })
                .collect();
            *slot = Some((r[1], row));
        }
        let (log_weights, samples): (Vec<f64>, Vec<Vec<Sample>>) = by_index
            .into_iter()
            .enumerate()
            .map(|(i, s)| s.ok_or(format!("sample {i} is missing")))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .unzip();
        let seat = state.current_player().expect("hand in progress");
        Ok(self.summarise(seat, &moves, &log_weights, &samples, Duration::ZERO))
    }

    /// The scored moves: the network's top `candidates` and every legal move of
    /// `forced`, as (action, network rank, prior, forced).
    fn candidates(&self, state: &State, forced: &[Action]) -> Vec<(Action, usize, f64, bool)> {
        let legal = state.legal_actions_vec();
        let scores = self.net.scores(state, &legal);
        let mut order: Vec<usize> = (0..legal.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let total: f64 = scores.iter().map(|&s| (s as f64 - top).exp()).sum();
        // (action, rank, prior, forced)
        let mut moves: Vec<(Action, usize, f64, bool)> = Vec::new();
        for (rank, &i) in order.iter().enumerate() {
            let prior = (scores[i] as f64 - top).exp() / total;
            let in_top = rank < self.settings.candidates.max(1);
            if in_top || forced.contains(&legal[i]) {
                moves.push((legal[i], rank, prior, !in_top));
            }
        }
        moves
    }

    /// [`NetSearch::analyse`] with one forced move, and that move's scores.
    /// Thanks to the keyed generators (module docs) the numbers are the ones
    /// the move gets in any call with the same seed and sample count.
    ///
    /// # Panics
    /// Panics if the hand is over or `action` is not legal.
    pub fn score_move(&self, state: &State, action: Action) -> (OptionScore, NetAnalysis) {
        let a = self.analyse(state, &[action]);
        let o = a.get(action).expect("a legal move").clone();
        (o, a)
    }

    /// Scores every legal move.
    ///
    /// # Panics
    /// Panics if the hand is over.
    pub fn score_all(&self, state: &State) -> NetAnalysis {
        self.analyse(state, &state.legal_actions_vec())
    }

    /// The move to play: a legal win at once, the only legal move at once, else
    /// [`NetAnalysis::choose`] of a search with this seed.
    pub fn choose_with_seed(&self, state: &State, legal: &[Action], seed: u64) -> Action {
        if let Some(&w) = legal
            .iter()
            .find(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
        {
            return w;
        }
        if legal.len() == 1 {
            return legal[0];
        }
        self.with_seed(seed)
            .analyse(state, &[])
            .choose(self.settings.z)
    }

    /// The same search with another seed (shares the network and pool).
    pub fn with_seed(&self, seed: u64) -> NetSearch {
        let mut s = self.clone();
        s.settings.seed = seed;
        s
    }

    /// One determinization's results for every move.
    fn sample(
        &self,
        state: &State,
        seat: usize,
        moves: &[(Action, usize, f64, bool)],
        i: usize,
    ) -> (f64, Vec<Sample>) {
        let seed = self.settings.seed;
        let mut rng =
            ChaCha8Rng::seed_from_u64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (world, log_w) = sample_world_from(state, seat, &self.settings.belief, &mut rng);
        let fast = Rollout::for_seat(seat);
        let net = NetPolicy(Arc::clone(&self.net));
        let sampled = NetAtTemperature {
            net: Arc::clone(&self.net),
            temperature: 1.0,
        };
        let row = moves
            .iter()
            .map(|&(a, ..)| {
                let mut rng = ChaCha8Rng::seed_from_u64(mix(seed
                    ^ mix(i as u64)
                    ^ mix(0x1_0000 + a.code() as u64)));
                let mut s = world.clone();
                s.apply(a);
                match self.settings.rollout {
                    RolloutKind::Fast => self.finish(&mut s, &fast, &mut rng, seat),
                    RolloutKind::Net => self.finish(&mut s, &net, &mut rng, seat),
                    RolloutKind::NetSampled => self.finish(&mut s, &sampled, &mut rng, seat),
                }
            })
            .collect();
        (log_w, row)
    }

    fn finish<P: Policy<State>>(
        &self,
        s: &mut State,
        policy: &P,
        rng: &mut ChaCha8Rng,
        seat: usize,
    ) -> Sample {
        match &self.leaf {
            Some(l) => l.play(s, policy, rng, seat),
            None => {
                play_out(s, policy, rng);
                Sample::of(s, seat)
            }
        }
    }

    /// Samples `from..to` on the configured threads, in sample order.
    fn batch(
        &self,
        state: &State,
        seat: usize,
        moves: &[(Action, usize, f64, bool)],
        from: usize,
        to: usize,
    ) -> Vec<(f64, Vec<Sample>)> {
        let one = |i| self.sample(state, seat, moves, i);
        match (self.settings.threads, &self.pool) {
            (1, _) => (from..to).map(one).collect(),
            (_, Some(pool)) => pool.install(|| (from..to).into_par_iter().map(one).collect()),
            _ => (from..to).into_par_iter().map(one).collect(),
        }
    }

    fn run(&self, state: &State, moves: &[(Action, usize, f64, bool)]) -> NetAnalysis {
        let start = Instant::now();
        let seat = state.current_player().expect("hand in progress");
        let threads = match (self.settings.threads, &self.pool) {
            (1, _) => 1,
            (_, Some(p)) => p.current_num_threads(),
            _ => rayon::current_num_threads(),
        };
        let step = threads.max(1) * 4;
        let mut log_weights = Vec::new();
        let mut samples: Vec<Vec<Sample>> = Vec::new();
        while samples.len() < self.settings.samples {
            let from = samples.len();
            let to = (from + step).min(self.settings.samples);
            for (lw, row) in self.batch(state, seat, moves, from, to) {
                log_weights.push(lw);
                samples.push(row);
            }
            if self
                .settings
                .time_limit
                .is_some_and(|limit| start.elapsed() >= limit)
                || self
                    .settings
                    .stop
                    .as_ref()
                    .is_some_and(|f| f.load(Ordering::Relaxed))
            {
                break;
            }
        }
        self.summarise(seat, moves, &log_weights, &samples, start.elapsed())
    }

    /// The analysis of the samples played, in sample order.
    fn summarise(
        &self,
        seat: usize,
        moves: &[(Action, usize, f64, bool)],
        log_weights: &[f64],
        samples: &[Vec<Sample>],
        elapsed: Duration,
    ) -> NetAnalysis {
        let network = moves
            .iter()
            .find(|m| m.1 == 0)
            .expect("the network's move is always scored")
            .0;
        let weights = self
            .settings
            .belief
            .weighted()
            .then(|| clipped_weights(log_weights));
        let stat = |xs: &[f64]| match &weights {
            Some(w) => weighted_mean_se(xs, w),
            None => mean_se(xs),
        };
        let rate = |c: usize, f: fn(&Sample) -> bool| match &weights {
            Some(w) => {
                let total: f64 = w.iter().sum();
                samples
                    .iter()
                    .zip(w)
                    .filter(|(s, _)| f(&s[c]))
                    .map(|(_, w)| w)
                    .sum::<f64>()
                    / total
            }
            None => {
                samples.iter().filter(|s| f(&s[c])).count() as f64 / samples.len().max(1) as f64
            }
        };
        let paired = |c: usize, base: usize| {
            let d: Vec<f64> = samples
                .iter()
                .map(|s| s[c].points - s[base].points)
                .collect();
            stat(&d)
        };
        let means: Vec<(f64, f64)> = (0..moves.len())
            .map(|c| stat(&samples.iter().map(|s| s[c].points).collect::<Vec<_>>()))
            .collect();
        // The mean's part from value reads (`true`) or results (`false`).
        let part = |c: usize, value_read: bool| {
            let xs: Vec<f64> = samples
                .iter()
                .map(|s| {
                    if s[c].value_read == value_read {
                        s[c].points
                    } else {
                        0.0
                    }
                })
                .collect();
            stat(&xs).0
        };
        let best = (0..moves.len())
            .max_by(|&a, &b| means[a].0.total_cmp(&means[b].0).then(b.cmp(&a)))
            .expect("at least one move");
        let net_c = moves.iter().position(|m| m.0 == network).expect("scored");
        let mut options: Vec<OptionScore> = moves
            .iter()
            .enumerate()
            .map(|(c, &(action, net_rank, prior, forced))| {
                let (to_best, to_best_se) = paired(c, best);
                let (to_net, to_net_se) = paired(c, net_c);
                OptionScore {
                    action,
                    net_rank,
                    prior,
                    forced,
                    n: samples.len() as u32,
                    mean: means[c].0,
                    value_reads: part(c, true),
                    results: part(c, false),
                    se: means[c].1,
                    win_rate: rate(c, |s| s.win),
                    deal_in_rate: rate(c, |s| s.deal_in),
                    draw_rate: rate(c, |s| s.draw),
                    to_best,
                    to_best_se,
                    to_net,
                    to_net_se,
                }
            })
            .collect();
        // Best mean first; ties by the network's rank, so the order is stable.
        options.sort_by(|a, b| b.mean.total_cmp(&a.mean).then(a.net_rank.cmp(&b.net_rank)));
        NetAnalysis {
            seat,
            options,
            network,
            samples: samples.len(),
            elapsed,
        }
    }
}

/// A small MJNN v2 network for tests (features in; `policy` out, and with
/// `value` a 4-wide `value` slice) with fixed pseudo-random weights.
#[cfg(test)]
pub(crate) fn test_net_bytes(value: bool) -> Vec<u8> {
    use crate::features::STATE_LEN;
    use mahjong_hk::NUM_ACTION_CODES;
    let mut b = b"MJNN".to_vec();
    b.extend(2u32.to_le_bytes());
    let slices = |b: &mut Vec<u8>, s: &[(&str, usize, usize)]| {
        b.extend((s.len() as u32).to_le_bytes());
        for &(name, off, len) in s {
            b.extend((name.len() as u32).to_le_bytes());
            b.extend(name.as_bytes());
            b.extend((off as u32).to_le_bytes());
            b.extend((len as u32).to_le_bytes());
        }
    };
    slices(&mut b, &[("features", 0, STATE_LEN)]);
    let mut outs = vec![("policy", 0, NUM_ACTION_CODES)];
    if value {
        outs.push(("value", NUM_ACTION_CODES, 4));
    }
    slices(&mut b, &outs);
    let layers = [(16usize, STATE_LEN), (NUM_ACTION_CODES + 4, 16)];
    b.extend((layers.len() as u32).to_le_bytes());
    let mut x = 12345u64;
    for (out, inp) in layers {
        b.extend((out as u32).to_le_bytes());
        b.extend((inp as u32).to_le_bytes());
        for _ in 0..out * inp + out {
            x = mix(x);
            let v = ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4;
            b.extend(v.to_le_bytes());
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::Bot;
    use mahjong_hk::RuleSet;
    use std::path::Path;

    fn tiny_net() -> Arc<Mlp> {
        Arc::new(Mlp::from_bytes(&test_net_bytes(true)).expect("tiny network"))
    }

    fn position(seed: u64, steps: usize) -> Option<State> {
        let bot = Bot::by_name("fast").unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        for _ in 0..steps {
            if s.is_terminal() {
                return None;
            }
            let legal = s.legal_actions_vec();
            let a = bot.choose(&s, &legal, &mut rng);
            s.apply(a);
        }
        // A decision with a choice to make.
        (!s.is_terminal() && s.legal_actions_vec().len() > 3).then_some(s)
    }

    fn positions(n: usize) -> Vec<State> {
        (0..200)
            .filter_map(|seed| position(seed, 12 + (seed as usize * 11) % 50))
            .take(n)
            .collect()
    }

    fn search(settings: SearchSettings) -> NetSearch {
        NetSearch::new(tiny_net(), settings).unwrap()
    }

    /// Bit-level fingerprint of an analysis.
    fn key(a: &NetAnalysis) -> Vec<(Action, u64, u64, u64, u64, u64, u64)> {
        a.options
            .iter()
            .map(|o| {
                (
                    o.action,
                    o.mean.to_bits(),
                    o.se.to_bits(),
                    o.to_best.to_bits(),
                    o.to_net_se.to_bits(),
                    o.value_reads.to_bits(),
                    o.results.to_bits(),
                )
            })
            .collect()
    }

    #[test]
    fn value_reads_and_results_add_up_to_the_mean() {
        // Task 57: the review multiplies the two parts of a leaf search's mean apart.
        // A deep leaf lets many layouts end the hand first, so both parts occur.
        let belief = Arc::new(
            crate::BeliefModel::load(
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/belief.mjnn"),
            )
            .unwrap(),
        );
        let (mut reads, mut results) = (0, 0);
        for (leaf_depth, belief) in [
            (Some(40), WorldSampler::BestOfK),
            (Some(40), WorldSampler::belief(belief, true)),
            (None, WorldSampler::BestOfK),
        ] {
            let s = search(SearchSettings {
                samples: 16,
                leaf_depth,
                belief,
                threads: 1,
                seed: 2,
                ..SearchSettings::default()
            });
            for st in positions(4) {
                for o in s.analyse(&st, &[]).options {
                    assert!(
                        (o.value_reads + o.results - o.mean).abs() < 1e-9,
                        "{} + {} != {}",
                        o.value_reads,
                        o.results,
                        o.mean
                    );
                    if leaf_depth.is_none() {
                        assert_eq!((o.value_reads, o.results), (0.0, o.mean));
                    }
                    reads += usize::from(o.value_reads != 0.0);
                    results += usize::from(o.results != 0.0);
                }
            }
        }
        assert!(reads > 0 && results > 0, "{reads} reads, {results} results");
    }

    #[test]
    fn one_candidate_plays_the_networks_move() {
        let s = search(SearchSettings {
            candidates: 1,
            samples: 8,
            threads: 1,
            ..SearchSettings::default()
        });
        let net = NetPolicy(tiny_net());
        for st in positions(6) {
            let legal = st.legal_actions_vec();
            let want = net.choose(&st, &legal, &mut ChaCha8Rng::seed_from_u64(0));
            let a = s.analyse(&st, &[]);
            assert_eq!(a.options.len(), 1);
            assert_eq!(a.network, want);
            assert_eq!(s.choose_with_seed(&st, &legal, 7), want);
        }
    }

    #[test]
    fn a_fixed_seed_gives_the_same_result_twice_and_on_1_and_4_threads() {
        for rollout in [RolloutKind::Fast, RolloutKind::Net] {
            let base = SearchSettings {
                candidates: 3,
                samples: if rollout == RolloutKind::Net { 6 } else { 24 },
                rollout,
                seed: 41,
                ..SearchSettings::default()
            };
            let one = search(SearchSettings {
                threads: 1,
                ..base.clone()
            });
            let four = search(SearchSettings {
                threads: 4,
                ..base.clone()
            });
            let pool = search(SearchSettings { threads: 0, ..base });
            for st in positions(3) {
                let a = one.analyse(&st, &[]);
                assert_eq!(key(&a), key(&one.analyse(&st, &[])));
                assert_eq!(key(&a), key(&four.analyse(&st, &[])));
                assert_eq!(key(&a), key(&pool.analyse(&st, &[])));
            }
        }
    }

    #[test]
    fn the_leaf_search_is_the_same_on_1_and_4_threads() {
        let base = SearchSettings {
            samples: 12,
            leaf_depth: Some(4),
            seed: 3,
            ..SearchSettings::default()
        };
        let one = search(SearchSettings {
            threads: 1,
            ..base.clone()
        });
        let four = search(SearchSettings { threads: 4, ..base });
        for st in positions(3) {
            let a = one.analyse(&st, &[]);
            assert!(a.options.iter().all(|o| o.mean.is_finite()));
            assert_eq!(key(&a), key(&four.analyse(&st, &[])));
        }
    }

    #[test]
    fn parts_merged_in_any_order_equal_the_whole_search() {
        // Task 53: worker threads in WebAssembly each play a share of the samples.
        for leaf_depth in [None, Some(4)] {
            let s = search(SearchSettings {
                samples: 10,
                leaf_depth,
                threads: 1,
                seed: 9,
                ..SearchSettings::default()
            });
            for st in positions(3) {
                let forced = st.legal_actions_vec();
                let forced = &forced[forced.len() - 1..];
                let whole = s.analyse(&st, forced);
                let mut rows = Vec::new();
                for part in (0..3).rev() {
                    rows.extend(s.analyse_part(&st, forced, part, 3));
                }
                let merged = s.merge_parts(&st, forced, &rows).unwrap();
                assert_eq!(key(&whole), key(&merged));
                // A missing part is an error, not a smaller sample.
                let short = s.analyse_part(&st, forced, 0, 2);
                assert!(s.merge_parts(&st, forced, &short).is_err());
            }
        }
    }

    #[test]
    fn a_forced_move_is_scored_even_when_the_network_ranks_it_last() {
        let s = search(SearchSettings {
            samples: 16,
            threads: 1,
            seed: 5,
            ..SearchSettings::default()
        });
        for st in positions(5) {
            let legal = st.legal_actions_vec();
            let scores = s.net.scores(&st, &legal);
            let last = (0..legal.len())
                .min_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .map(|i| legal[i])
                .unwrap();
            let plain = s.analyse(&st, &[]);
            assert!(plain.get(last).is_none());
            let (o, a) = s.score_move(&st, last);
            assert!(o.forced);
            assert_eq!(o.net_rank, legal.len() - 1);
            assert_eq!(o.n, 16);
            assert!(o.mean.is_finite() && o.se.is_finite() && o.to_best <= 0.0);
            assert_eq!(a.options.len(), plain.options.len() + 1);
            // Root-fixed: the forced move does not change the others' numbers,
            // and its own numbers are those of a call that scores everything.
            for p in &plain.options {
                let q = a.get(p.action).unwrap();
                assert_eq!(p.mean.to_bits(), q.mean.to_bits());
                assert_eq!(p.to_net.to_bits(), q.to_net.to_bits());
            }
            let all = s.score_all(&st);
            assert_eq!(all.options.len(), legal.len());
            assert_eq!(all.get(last).unwrap().mean.to_bits(), o.mean.to_bits());
            assert_eq!(all.get(last).unwrap().to_net.to_bits(), o.to_net.to_bits());
            // The best option's paired difference to itself is exactly 0.
            assert_eq!((all.best().to_best, all.best().to_best_se), (0.0, 0.0));
            assert!(all.options.iter().all(|o| o.to_best <= 0.0));
            let prior: f64 = all.options.iter().map(|o| o.prior).sum();
            assert!((prior - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn paired_standard_errors_shrink_as_one_over_root_n() {
        // On one fixed position, the paired standard error of every non-network
        // option at n and 4n: the ratio should be near 2 (1/sqrt(n)).
        let st = (0..400)
            .filter_map(|seed| position(seed, 30))
            .find(|s| {
                s.legal_actions_vec()
                    .iter()
                    .filter(|a| matches!(a, Action::Discard(_)))
                    .count()
                    >= 6
            })
            .expect("a discard decision");
        let at = |n: usize| {
            search(SearchSettings {
                candidates: 4,
                samples: n,
                seed: 17,
                ..SearchSettings::default()
            })
            .analyse(&st, &[])
        };
        let (small, large) = (at(200), at(800));
        let mut ratios = Vec::new();
        for o in small.options.iter().filter(|o| o.action != small.network) {
            let big = large.get(o.action).unwrap();
            if o.to_net_se > 0.0 && big.to_net_se > 0.0 {
                ratios.push(o.to_net_se / big.to_net_se);
            }
            // Means agree within their errors.
            assert!((o.mean - big.mean).abs() < 4.0 * (o.se + big.se) + 1e-9);
        }
        assert!(!ratios.is_empty(), "no option differed from the network's");
        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        eprintln!("paired SE ratio n=200 / n=800: mean {mean:.3}, per option {ratios:.3?}");
        assert!(
            (1.6..2.5).contains(&mean),
            "ratio of paired SEs n=200 / n=800 is {mean} ({ratios:?})"
        );
    }

    #[test]
    fn no_peeking_hidden_tiles_do_not_change_the_output() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/belief-order.mjnn");
        let mut samplers = vec![WorldSampler::BestOfK];
        if model.exists() {
            let m = Arc::new(crate::belief::BeliefModel::load(&model).unwrap());
            samplers.push(WorldSampler::belief(m, true));
        } else {
            eprintln!("models/belief-order.mjnn missing: belief sampler skipped");
        }
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let mut checked = 0;
        for belief in samplers {
            let s = search(SearchSettings {
                samples: 12,
                threads: 1,
                seed: 23,
                belief,
                ..SearchSettings::default()
            });
            for st in positions(4) {
                let me = st.current_player().unwrap();
                let other = st.determinize(me, &mut rng);
                assert_ne!(
                    (0..4).map(|p| *st.hand(p)).collect::<Vec<_>>(),
                    (0..4).map(|p| *other.hand(p)).collect::<Vec<_>>(),
                    "the hidden tiles moved"
                );
                assert_eq!(key(&s.score_all(&st)), key(&s.score_all(&other)));
                checked += 1;
            }
        }
        assert!(checked >= 4);
    }

    #[test]
    fn a_leaf_needs_a_value_head() {
        let settings = SearchSettings {
            leaf_depth: Some(4),
            ..SearchSettings::default()
        };
        assert!(NetSearch::new(tiny_net(), settings.clone()).is_ok());
        let no_value = Arc::new(Mlp::from_bytes(&test_net_bytes(false)).unwrap());
        assert!(NetSearch::new(Arc::clone(&no_value), settings).is_err());
        assert!(NetSearch::new(no_value, SearchSettings::default()).is_ok());
    }

    /// The hour-72 network, when this checkout has it (gitignored): candidates
    /// and the forced move behave as on the tiny network.
    #[test]
    fn the_expert_network_scores_a_forced_move() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/luckless48/final.mjnn");
        if !p.exists() {
            eprintln!("runs/luckless48/final.mjnn missing: skipped");
            return;
        }
        let net = Arc::new(Mlp::load(&p).unwrap());
        let s = NetSearch::new(
            net,
            SearchSettings {
                samples: 8,
                leaf_depth: Some(8),
                ..SearchSettings::default()
            },
        )
        .unwrap();
        let st = positions(1).remove(0);
        let legal = st.legal_actions_vec();
        let scores = s.net.scores(&st, &legal);
        let last = (0..legal.len())
            .min_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .map(|i| legal[i])
            .unwrap();
        let (o, a) = s.score_move(&st, last);
        assert!(o.forced && o.mean.is_finite());
        assert_eq!(a.options.len(), 4);
    }
}
