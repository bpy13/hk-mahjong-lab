//! Splits the gap between the hint's EV (the `steady` search) and the range-EV
//! benchmark (`evcheck run`) into its two parts: the guess of the hidden tiles
//! and the valuation of a move in one guess.
//!
//! ```text
//! evsplit net=<value net .mjnn> belief=<belief .mjnn> positions=<positions.jsonl> out=<dir>
//!         [layouts=64] [burn=3000] [thin=100] [seed=1] [from=0] [to=N] [step=1] [offset=0]
//!         [only=all|window|other] [threads=T] [full=1]
//! ```
//!
//! For every position `i` with `from <= i < to` and `(i - from) % step == offset`,
//! the network's top 3 moves (the hint's candidates) are valued in two sets of
//! `layouts` layouts of the hidden tiles:
//!
//! * `belief`: the worlds the app's steady search draws (the belief sampler with
//!   importance weights, generator keyed as `NetSearch::sample`), with each
//!   world's log weight;
//! * `posterior`: walls from one Metropolis walk over the benchmark's posterior,
//!   started at the real wall exactly as `evcheck run` does (burn, then `thin`
//!   steps and a reshuffle of the undrawn wall a layout), on a generator stream
//!   of its own (`keyed(seed, id, 0, 12)`; the benchmark's walks use stream 11).
//!
//! Each move in each layout is valued four ways, in points for the observer:
//!
//! * `fast_d4`: the steady search's own valuation: the fast rule bots
//!   (`Rollout::for_seat`) to the leaf of `LeafValue` (depth 4), read by the
//!   value head (real points if the hand ends first). The rollout generator is
//!   keyed as `NetSearch::sample` keys it, with `i` the layout index.
//! * `net_d4`: the same leaf and value head, the network at temperature 1 in
//!   every seat playing up to it, its uniform numbers keyed as
//!   `playout::play_move` keys them (seed, seat, choice count).
//! * `fast_full`: the fast bots to the end of the hand (the `fast_d4` generator).
//! * `net_full`: the benchmark's play-out, `playout::play_move`.
//!
//! **A decision inside a claim window.** `Record::state_in` gives a posterior
//! layout's state before anyone has declared, so seats ahead of the observer may
//! be asked first there. They declare as in `play_move` (the network, its keyed
//! uniform numbers), and the three valuations other than `net_full` start where
//! the observer is to act ([`to_observer`]); `net_full` is `play_move` on the
//! layout's own state, which makes the same first steps. The steady search's
//! worlds are drawn from the real state, where the observer is to act already.
//! Records carry `"tool": 2` for this rule and `"open"` for such a decision
//! (`"call"` of the position); `posterior.ahead` counts the layouts where a seat
//! declared ahead of the observer. A first version of this program (records
//! with no `"tool"`) gave the observer's move to the seat asked first: its
//! `fast_d4`, `net_d4` and `fast_full` of the posterior layouts are wrong in
//! window decisions, and right everywhere else. `only=window` runs the window
//! decisions alone, `only=other` the rest.
//!
//! Play-out seeds: `net_d4` and `net_full` of layout `l` use
//! `keyed(seed, id, s, 2000 + l)` (`s` = 0 belief, 1 posterior) for all three
//! moves (common random numbers, as `evcheck run`), so `net_d4` is `net_full`
//! stopped at the leaf. `fast_d4` and `fast_full` of layout `l` use the steady
//! search's rollout keying with `i = l` in both sources.
//!
//! `steady` is the app's own call (`ranked`, seed `keyed(seed, id, 0, 77)`, the
//! benchmark's first stated seed) and `steady_copy` the clipped-weight mean of
//! the `belief.fast_d4` rows; `steady_check`, their largest difference, is 0
//! when the copy above is the app's computation. `layouts` other than the steady
//! search's sample count (64) prices `steady` with `ranked_with` and that many
//! samples, so the check still holds.
//!
//! One file a position (`split-00012.json`); files already written are skipped,
//! so the same command resumes a stopped run. A position where a win is legal is
//! written as `{"id", "win_legal": true}` only. `full=0` skips `fast_full` and
//! `net_full`. `threads` defaults to `HKQ_THREADS`, else 1. A position that
//! panics is reported and left out, the others still run, and the program then
//! ends with exit code 3.

use mahjong_app_api::solver::{ranked, ranked_with, search_spec, SearchSpec};
use mahjong_evcheck::playout::play_move;
use mahjong_evcheck::positions::Position;
use mahjong_evcheck::{keyed, mix, record_walk, Model, Record, RecordTarget, Walk};
use mahjong_games::{play_out, Game};
use mahjong_hk::{Action, RuleSet, State};
use mahjong_search::net::top_actions;
use mahjong_search::world::sample_world_from;
use mahjong_search::{BeliefModel, LeafValue, Mlp, Rollout, WorldSampler};
use mahjong_tiles::Tile;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

// ----- command line (copied from `src/bin/evcheck.rs`, without the command word) --

struct Args(HashMap<String, String>);

impl Args {
    fn parse() -> Args {
        let mut m = HashMap::new();
        for a in std::env::args().skip(1) {
            match a.split_once('=') {
                Some((k, v)) => {
                    m.insert(k.to_string(), v.to_string());
                }
                None => fail(&format!("argument {a:?} is not key=value")),
            }
        }
        Args(m)
    }
    fn text(&self, k: &str) -> String {
        self.0
            .get(k)
            .cloned()
            .unwrap_or_else(|| fail(&format!("missing {k}=")))
    }
    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> T {
        match self.0.get(k) {
            Some(v) => v.parse().unwrap_or_else(|_| fail(&format!("bad {k}={v}"))),
            None => default,
        }
    }
    fn threads(&self) -> usize {
        let env = std::env::var("HKQ_THREADS")
            .ok()
            .and_then(|s| s.parse().ok());
        self.num("threads", env.unwrap_or(1usize)).max(1)
    }
}

fn fail(msg: &str) -> ! {
    eprintln!("evsplit: {msg}");
    std::process::exit(2);
}

// ----- helpers copied from `src/bin/evcheck.rs` -------------------------------------

fn load_net(path: &str) -> Arc<Mlp> {
    Arc::new(Mlp::load(path).unwrap_or_else(|e| fail(&format!("network {path}: {e}"))))
}

fn load_positions(path: &str) -> Vec<Position> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Value =
                serde_json::from_str(l).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
            Position::from_json(&v).unwrap_or_else(|e| fail(&format!("{path}: {e}")))
        })
        .collect()
}

/// Runs `work` on every index of `0..n` over `threads` threads.
fn parallel(n: usize, threads: usize, work: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(n.max(1)) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                work(i);
            });
        }
    });
}

fn write_atomic(path: &Path, v: &Value) {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string(v).expect("json")).expect("write");
    std::fs::rename(&tmp, path).expect("rename");
}

fn codes(actions: &[Action]) -> Vec<u16> {
    actions.iter().map(|a| a.code()).collect()
}

fn record_of(p: &Position) -> Record {
    Record::new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)))
}

/// The tiles at the positions any seat has drawn.
fn drawn_part(rec: &Record, wall: &[Tile]) -> Vec<u8> {
    (0..wall.len())
        .filter(|&i| rec.owner[i].is_some())
        .map(|i| wall[i].index())
        .collect()
}

/// The share of hidden drawn positions whose tile differs from the real wall's.
fn distance(rec: &Record, wall: &[Tile]) -> f64 {
    let n = rec.hidden_drawn.len().max(1) as f64;
    rec.hidden_drawn
        .iter()
        .filter(|&&i| wall[i] != rec.wall[i])
        .count() as f64
        / n
}

fn stats_json(w: &Walk<RecordTarget>) -> Value {
    json!({
        "steps": w.stats.steps,
        "noops": w.stats.noops,
        "bonus": w.stats.bonus,
        "weighed": w.stats.weighed,
        "accepted": w.stats.accepted,
        "evals": w.target.evals,
    })
}

// ----- copies of private items of other crates ---------------------------------------

/// A uniform number in `[0, 1)` from 64 hashed bits (copy of the private `unit`
/// of `crates/evcheck/src/playout.rs`).
fn unit(bits: u64) -> f64 {
    (bits >> 11) as f64 / (1u64 << 53) as f64
}

/// Weighted mean (copy of the mean part of the crate-private `weighted_mean_se`
/// of `crates/search/src/pimc.rs`, same order of operations; equal weights when
/// the sampler is unweighted, as `NetSearch::run` does with `mean_se`).
fn weighted_mean(xs: &[f64], w: Option<&[f64]>) -> f64 {
    match w {
        Some(w) => {
            let total: f64 = w.iter().sum();
            if xs.is_empty() || total <= 0.0 {
                return plain_mean(xs);
            }
            xs.iter().zip(w).map(|(x, w)| x * w).sum::<f64>() / total
        }
        None => plain_mean(xs),
    }
}

/// The mean of the crate-private `mean_se` of `crates/search/src/pimc.rs`.
fn plain_mean(xs: &[f64]) -> f64 {
    let n = xs.len().max(1) as f64;
    xs.iter().sum::<f64>() / n
}

/// The seed `ranked_with` hands the search (`crates/app-api/src/solver.rs`,
/// `search(.., seed ^ 0x5EED, ..)`).
fn search_seed(seed: u64) -> u64 {
    seed ^ 0x5EED
}

/// The world generator of determinization `i` (`NetSearch::sample`,
/// `crates/search/src/netsearch.rs`).
fn world_rng(seed: u64, i: usize) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// The rollout generator after move `a` in determinization `i`
/// (`NetSearch::sample`; its private `mix` is the same function as
/// `mahjong_evcheck::mix`).
fn rollout_rng(seed: u64, i: usize, a: Action) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(mix(seed ^ mix(i as u64) ^ mix(0x1_0000 + a.code() as u64)))
}

// ----- the four valuations -------------------------------------------------------------

/// What the program needs to value a move.
struct Valuer<'a> {
    model: &'a Model,
    leaf: LeafValue,
    /// The searching seat (the observer, to act).
    seat: usize,
    /// The search's seed (`search_seed` of the steady seed).
    seed: u64,
}

impl Valuer<'_> {
    /// `fast_d4` of every move in layout `i`: exactly the steady search's sample
    /// (`NetSearch::sample` with `RolloutKind::Fast` and a leaf; `LeafValue::play`
    /// is crate-private, so its two branches are spelt out).
    fn fast_d4(&self, world: &State, moves: &[Action], i: usize) -> Vec<f64> {
        assert_eq!(world.current_player(), Some(self.seat), "the observer acts");
        let fast = Rollout::for_seat(self.seat);
        moves
            .iter()
            .map(|&a| {
                let mut rng = rollout_rng(self.seed, i, a);
                let mut s = world.clone();
                s.apply(a);
                if self.leaf.run_to_leaf(&mut s, &fast, &mut rng, self.seat) {
                    self.leaf.points(&s, self.seat)
                } else {
                    s.result().expect("the hand is over").deltas[self.seat] as f64
                }
            })
            .collect()
    }

    /// `fast_full`: the fast bots to the end of the hand, same generator as `fast_d4`.
    fn fast_full(&self, world: &State, moves: &[Action], i: usize) -> Vec<f64> {
        assert_eq!(world.current_player(), Some(self.seat), "the observer acts");
        let fast = Rollout::for_seat(self.seat);
        moves
            .iter()
            .map(|&a| {
                let mut rng = rollout_rng(self.seed, i, a);
                let mut s = world.clone();
                s.apply(a);
                play_out(&mut s, &fast, &mut rng);
                s.result().expect("the hand is over").deltas[self.seat] as f64
            })
            .collect()
    }

    /// `net_d4`: [`net_to_leaf`] for every move, one seed for all. `choices`
    /// are the counts [`to_observer`] returned with `world`.
    fn net_d4(&self, world: &State, choices: [u64; 4], moves: &[Action], seed: u64) -> Vec<f64> {
        moves
            .iter()
            .map(|&a| net_to_leaf(world, choices, self.seat, a, self.model, &self.leaf, seed))
            .collect()
    }

    /// `net_full`: the benchmark's `play_move` for every move, one seed for all.
    /// `world` is the layout's own state (seats ahead of the observer in an open
    /// window declare inside `play_move`).
    fn net_full(&self, world: &State, moves: &[Action], seed: u64) -> Vec<f64> {
        moves
            .iter()
            .map(|&a| {
                play_move(world, self.seat, a, self.model, seed).expect("a legal move") as f64
            })
            .collect()
    }
}

/// The state where the observer is to act, reached from `state` as
/// `playout::play_move` reaches the observer's first decision: a forced move is
/// played, and a seat with a choice plays the model's move from `play_move`'s
/// keyed uniform numbers. With it, each seat's count of such choices so far, so
/// that a play-out can go on with the same numbers. Only a layout of an open
/// claim window asks other seats first (`Record::state_in`); everywhere else
/// this returns `state` and zero counts.
fn to_observer(state: &State, observer: usize, model: &Model, seed: u64) -> (State, [u64; 4]) {
    let mut s = state.clone();
    let mut legal = Vec::new();
    let mut choices = [0u64; 4];
    loop {
        let p = s
            .current_player()
            .expect("the hand goes on to the observer's decision");
        if p == observer {
            return (s, choices);
        }
        s.legal_actions(&mut legal);
        let a = if legal.len() == 1 {
            legal[0]
        } else {
            let u = unit(keyed(seed, p as u64, choices[p], 31));
            choices[p] += 1;
            model.choose_at(&s, &legal, u)
        };
        s.apply(a);
    }
}

/// `playout::play_move` stopped at the leaf of `LeafValue::run_to_leaf`: the
/// observer (to act in `state`) plays `mv`, then the model plays every seat with
/// `play_move`'s keyed uniform numbers until the observer is to act after at
/// least `leaf.depth` discards (the value head's points there) or the hand ends
/// (its real points). `choices` are the counts [`to_observer`] returned with
/// `state`. With the same seed it follows `play_move`'s hand move for move up
/// to the leaf.
fn net_to_leaf(
    state: &State,
    mut choices: [u64; 4],
    observer: usize,
    mv: Action,
    model: &Model,
    leaf: &LeafValue,
    seed: u64,
) -> f64 {
    assert_eq!(state.current_player(), Some(observer), "the observer acts");
    let mut s = state.clone();
    s.apply(mv);
    let mut legal = Vec::new();
    let mut discards = 0;
    while let Some(p) = s.current_player() {
        if discards >= leaf.depth && p == observer {
            return leaf.points(&s, observer);
        }
        s.legal_actions(&mut legal);
        let a = if legal.len() == 1 {
            legal[0]
        } else {
            let u = unit(keyed(seed, p as u64, choices[p], 31));
            choices[p] += 1;
            model.choose_at(&s, &legal, u)
        };
        if matches!(a, Action::Discard(_)) {
            discards += 1;
        }
        s.apply(a);
    }
    s.result().expect("the hand is over").deltas[observer] as f64
}

/// The rows of one source of layouts.
#[derive(Default)]
struct Rows {
    fast_d4: Vec<Vec<f64>>,
    net_d4: Vec<Vec<f64>>,
    fast_full: Vec<Vec<f64>>,
    net_full: Vec<Vec<f64>>,
    /// Layouts where another seat acted before the observer's decision.
    ahead: usize,
}

#[derive(Default)]
struct Seconds {
    walk: f64,
    belief: f64,
    fast_d4: f64,
    net_d4: f64,
    fast_full: f64,
    net_full: f64,
    steady: f64,
}

/// Values `moves` in every layout of one source (`source` 0 belief, 1 posterior).
fn value_layouts(
    v: &Valuer,
    layouts: &[State],
    moves: &[Action],
    cfg: &Cfg,
    id: u64,
    source: u64,
    secs: &mut Seconds,
) -> Rows {
    let mut rows = Rows::default();
    for (l, world) in layouts.iter().enumerate() {
        let net_seed = keyed(cfg.seed, id, source, 2000 + l as u64);
        let (start, choices) = to_observer(world, v.seat, v.model, net_seed);
        if world.current_player() != Some(v.seat) {
            rows.ahead += 1;
        }
        let t = Instant::now();
        rows.fast_d4.push(v.fast_d4(&start, moves, l));
        secs.fast_d4 += t.elapsed().as_secs_f64();
        let t = Instant::now();
        rows.net_d4.push(v.net_d4(&start, choices, moves, net_seed));
        secs.net_d4 += t.elapsed().as_secs_f64();
        if cfg.full {
            let t = Instant::now();
            rows.fast_full.push(v.fast_full(&start, moves, l));
            secs.fast_full += t.elapsed().as_secs_f64();
            let t = Instant::now();
            rows.net_full.push(v.net_full(world, moves, net_seed));
            secs.net_full += t.elapsed().as_secs_f64();
        }
    }
    rows
}

fn rows_into(obj: &mut serde_json::Map<String, Value>, rows: Rows, full: bool) {
    obj.insert("fast_d4".into(), json!(rows.fast_d4));
    obj.insert("net_d4".into(), json!(rows.net_d4));
    if full {
        obj.insert("fast_full".into(), json!(rows.fast_full));
        obj.insert("net_full".into(), json!(rows.net_full));
    }
}

/// The steady search's mean of each move from its per-sample rows: the
/// clipped importance weights when the sampler is weighted (`NetSearch::run`).
fn steady_copy(rows: &[Vec<f64>], logw: &[f64], weighted: bool) -> Vec<f64> {
    let w = weighted.then(|| mahjong_search::pimc::clipped_weights(logw));
    let moves = rows.first().map_or(0, |r| r.len());
    (0..moves)
        .map(|c| {
            let xs: Vec<f64> = rows.iter().map(|r| r[c]).collect();
            weighted_mean(&xs, w.as_deref())
        })
        .collect()
}

// ----- one position ---------------------------------------------------------------------

/// The version of the valuation rules a record was made with (module docs).
const TOOL: u32 = 2;

struct Cfg {
    layouts: usize,
    burn: usize,
    thin: usize,
    seed: u64,
    full: bool,
}

/// The steady spec with `samples` determinizations.
fn steady_spec(samples: usize) -> SearchSpec {
    SearchSpec {
        samples,
        ..search_spec("steady").clone()
    }
}

/// The belief worlds of the steady search with steady seed `seed_k` and their log
/// weights (`NetSearch::sample`).
fn belief_worlds(
    state: &State,
    seat: usize,
    sampler: &WorldSampler,
    seed_k: u64,
    n: usize,
) -> (Vec<State>, Vec<f64>) {
    let seed = search_seed(seed_k);
    (0..n)
        .map(|i| sample_world_from(state, seat, sampler, &mut world_rng(seed, i)))
        .unzip()
}

/// The app's own numbers for `moves`: mean and standard error of each.
fn steady_numbers(
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    state: &State,
    seed_k: u64,
    moves: &[Action],
    samples: usize,
) -> (Vec<f64>, Vec<f64>) {
    let stop = Arc::new(AtomicBool::new(false));
    let r = if samples == search_spec("steady").samples {
        ranked(net, belief, state, seed_k, None, moves, &stop)
    } else {
        let spec = steady_spec(samples);
        ranked_with(&spec, net, belief, state, seed_k, None, moves, &stop)
    };
    let find = |a: Action| r.analysis.moves.iter().find(|m| m.action == a);
    moves
        .iter()
        .map(|&a| find(a).map_or((f64::NAN, f64::NAN), |m| (m.mean, m.ci95 / 1.96)))
        .unzip()
}

/// The steady leaf of a network (`search` in `crates/app-api/src/solver.rs`).
fn steady_leaf(net: &Arc<Mlp>) -> LeafValue {
    let depth = search_spec("steady")
        .leaf_depth
        .unwrap_or_else(|| fail("the steady search has no leaf"));
    LeafValue::new(Arc::clone(net), depth)
        .unwrap_or_else(|e| fail(&format!("the network has no value head: {e}")))
}

fn split_position(p: &Position, model: &Model, belief: &Arc<BeliefModel>, cfg: &Cfg) -> Value {
    let rec = record_of(p);
    let legal = rec.legal.clone();
    if legal
        .iter()
        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
    {
        return json!({ "id": p.id, "win_legal": true });
    }
    let net = model.net();
    let obs = rec.observer;
    assert_eq!(
        rec.state.current_player(),
        Some(obs),
        "the observer is to act"
    );
    let id = p.id as u64;
    let moves = top_actions(net, &rec.state, 3);
    let seed_k = keyed(cfg.seed, id, 0, 77);
    let valuer = Valuer {
        model,
        leaf: steady_leaf(net),
        seat: obs,
        seed: search_seed(seed_k),
    };
    let mut secs = Seconds::default();

    // Source A: the steady search's worlds.
    let t = Instant::now();
    let sampler = WorldSampler::belief(Arc::clone(belief), true);
    let (worlds, belief_logw) = belief_worlds(&rec.state, obs, &sampler, seed_k, cfg.layouts);
    secs.belief = t.elapsed().as_secs_f64();
    let rows_a = value_layouts(&valuer, &worlds, &moves, cfg, id, 0, &mut secs);
    let copy = steady_copy(&rows_a.fast_d4, &belief_logw, sampler.weighted());

    // Source B: one walk over the posterior, as `evcheck run`.
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, id, 0, 12));
    let mut walk = record_walk(&rec, model);
    let t = Instant::now();
    walk.steps(cfg.burn, &mut rng);
    let mut walls = Vec::with_capacity(cfg.layouts);
    let mut post_logw = Vec::with_capacity(cfg.layouts);
    let mut dist = Vec::with_capacity(cfg.layouts);
    let mut distinct: HashSet<Vec<u8>> = HashSet::new();
    for _ in 0..cfg.layouts {
        walk.steps(cfg.thin, &mut rng);
        walk.reshuffle(&mut rng);
        walls.push(
            rec.state_in(&walk.wall)
                .expect("a kept layout is consistent"),
        );
        post_logw.push(walk.logw);
        dist.push((distance(&rec, &walk.wall) * 1000.0).round() / 1000.0);
        distinct.insert(drawn_part(&rec, &walk.wall));
    }
    secs.walk = t.elapsed().as_secs_f64();
    let rows_b = value_layouts(&valuer, &walls, &moves, cfg, id, 1, &mut secs);

    // The app's own call on the same worlds.
    let t = Instant::now();
    let (s_mean, s_se) = steady_numbers(net, Some(belief), &rec.state, seed_k, &moves, cfg.layouts);
    secs.steady = t.elapsed().as_secs_f64();
    let check = s_mean
        .iter()
        .zip(&copy)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);

    let mut a = serde_json::Map::new();
    a.insert("logw".into(), json!(belief_logw));
    rows_into(&mut a, rows_a, cfg.full);
    let mut b = serde_json::Map::new();
    b.insert("logw".into(), json!(post_logw));
    b.insert("dist".into(), json!(dist));
    b.insert("distinct".into(), json!(distinct.len()));
    b.insert("stats".into(), stats_json(&walk));
    b.insert("ahead".into(), json!(rows_b.ahead));
    rows_into(&mut b, rows_b, cfg.full);
    json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "tool": TOOL,
        "open": rec.items.last().is_some_and(|it| it.open),
        "legal": codes(&legal),
        "win_legal": false,
        "moves": codes(&moves),
        "layouts": cfg.layouts, "burn": cfg.burn, "thin": cfg.thin, "seed": cfg.seed,
        "steady_seed": seed_k,
        "belief": a,
        "posterior": b,
        "steady": { "mean": s_mean, "se": s_se },
        "steady_copy": { "mean": copy },
        "steady_check": check,
        "seconds": {
            "walk": secs.walk, "belief": secs.belief,
            "fast_d4": secs.fast_d4, "net_d4": secs.net_d4,
            "fast_full": secs.fast_full, "net_full": secs.net_full,
            "steady": secs.steady,
        },
    })
}

/// Whether `only` (all, window or other) takes a position whose decision is
/// (`call`) or is not inside a claim window.
fn wanted(only: &str, call: bool) -> bool {
    match only {
        "window" => call,
        "other" => !call,
        _ => true,
    }
}

/// The indices `i` of `0..n` with `from <= i < to` and `(i - from) % step == offset`.
fn selected(n: usize, from: usize, to: usize, step: usize, offset: usize) -> Vec<usize> {
    let step = step.max(1);
    (from..to.min(n))
        .filter(|i| (i - from) % step == offset)
        .collect()
}

fn main() {
    let args = Args::parse();
    let model = Model::new(load_net(&args.text("net")));
    let belief = Arc::new(
        BeliefModel::load(args.text("belief")).unwrap_or_else(|e| fail(&format!("belief: {e}"))),
    );
    let positions = load_positions(&args.text("positions"));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).expect("out dir");
    let cfg = Cfg {
        layouts: args.num("layouts", 64usize).max(1),
        burn: args.num("burn", 3000),
        thin: args.num("thin", 100),
        seed: args.num("seed", 1),
        full: args.num("full", 1u8) != 0,
    };
    // Fail early, not in a worker thread.
    steady_leaf(model.net());
    let from: usize = args.num("from", 0);
    let to: usize = args.num("to", positions.len());
    let step: usize = args.num("step", 1);
    let offset: usize = args.num("offset", 0);
    let only = args.0.get("only").map_or("all", |s| s.as_str());
    if !matches!(only, "all" | "window" | "other") {
        fail(&format!("bad only={only}: all, window or other"));
    }
    let picked: Vec<usize> = selected(positions.len(), from, to, step, offset)
        .into_iter()
        .filter(|&i| wanted(only, positions[i].call))
        .collect();
    let file = |p: &Position| out.join(format!("split-{:05}.json", p.id));
    let todo: Vec<&Position> = picked
        .iter()
        .map(|&i| &positions[i])
        .filter(|p| !file(p).exists())
        .collect();
    let threads = args.threads();
    eprintln!(
        "evsplit: {} of {} positions to do; {} layouts, burn {}, thin {}, full {}, {} threads",
        todo.len(),
        picked.len(),
        cfg.layouts,
        cfg.burn,
        cfg.thin,
        cfg.full,
        threads
    );
    let done = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let start = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        // One position that panics must not take its thread's other positions with it.
        let run = std::panic::AssertUnwindSafe(|| split_position(p, &model, &belief, &cfg));
        match std::panic::catch_unwind(run) {
            Ok(v) => write_atomic(&file(p), &v),
            Err(_) => {
                failed.fetch_add(1, Ordering::Relaxed);
                eprintln!("  position {} panicked (above): left out", p.id);
            }
        }
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                start.elapsed().as_secs_f64()
            );
        }
    });
    let failed = failed.into_inner();
    if failed > 0 {
        eprintln!("evsplit: {failed} positions panicked and were left out");
        std::process::exit(3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahjong_evcheck::positions::draw_position;
    use mahjong_hk::NUM_ACTION_CODES;
    use mahjong_search::features::STATE_LEN;

    /// A small MJNN v2 network with `policy` and a 4-wide `value` output (copy of
    /// the test-only `test_net_bytes(true)` of `crates/search/src/netsearch.rs`).
    fn tiny_model() -> Model {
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
        slices(
            &mut b,
            &[
                ("policy", 0, NUM_ACTION_CODES),
                ("value", NUM_ACTION_CODES, 4),
            ],
        );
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
        Model::new(Arc::new(Mlp::from_bytes(&b).expect("tiny network")))
    }

    #[test]
    fn selection_follows_from_to_step_offset() {
        assert_eq!(selected(10, 0, 10, 1, 0), (0..10).collect::<Vec<_>>());
        assert_eq!(selected(10, 2, 9, 3, 0), vec![2, 5, 8]);
        assert_eq!(selected(10, 2, 9, 3, 1), vec![3, 6]);
        assert_eq!(selected(10, 2, 9, 3, 2), vec![4, 7]);
        // `to` past the end is cut; an offset of `step` or more selects nothing.
        assert_eq!(selected(5, 3, 100, 1, 0), vec![3, 4]);
        assert!(selected(10, 0, 10, 2, 2).is_empty());
        // The shards of one range cover it once.
        let mut all: Vec<usize> = (0..4).flat_map(|o| selected(50, 7, 41, 4, o)).collect();
        all.sort();
        assert_eq!(all, (7..41).collect::<Vec<_>>());
    }

    #[test]
    fn the_weighted_mean_copy_matches_a_hand_computed_case() {
        // Weights exp(lw - max): 1, e^-1, e^-2; 3 samples, so the 95th
        // percentile cap is the largest weight and nothing is clipped.
        let rows = vec![vec![10.0, -2.0], vec![4.0, 0.0], vec![-6.0, 8.0]];
        let logw = [0.0, -1.0, -2.0];
        let w = [1.0, (-1.0f64).exp(), (-2.0f64).exp()];
        let total: f64 = w.iter().sum();
        let want0 = (10.0 * w[0] + 4.0 * w[1] - 6.0 * w[2]) / total;
        let want1 = (-2.0 * w[0] + 0.0 * w[1] + 8.0 * w[2]) / total;
        let got = steady_copy(&rows, &logw, true);
        assert!((got[0] - want0).abs() < 1e-12 && (got[1] - want1).abs() < 1e-12);
        // Unweighted: the plain mean.
        let got = steady_copy(&rows, &logw, false);
        assert!((got[0] - 8.0 / 3.0).abs() < 1e-12 && (got[1] - 2.0).abs() < 1e-12);
        // A huge weight among 40 is clipped to the 95th percentile.
        let mut lw = vec![0.0; 39];
        lw.push(50.0);
        let big: Vec<Vec<f64>> = (0..40)
            .map(|i| vec![if i == 39 { 100.0 } else { 0.0 }])
            .collect();
        assert!(steady_copy(&big, &lw, true)[0] < 5.0);
    }

    fn is_win(a: Action) -> bool {
        matches!(a, Action::Win | Action::SelfDrawnWin)
    }

    /// Self-play decisions of the tiny model with no legal win.
    fn records(model: &Model, n: usize) -> Vec<Record> {
        (0u64..)
            .filter_map(|h| draw_position(model, 5, h, 30))
            .map(|p| record_of(&p))
            .filter(|r| {
                r.legal.len() >= 3
                    && !r
                        .legal
                        .iter()
                        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
            })
            .take(n)
            .collect()
    }

    #[test]
    fn fast_d4_on_the_steady_worlds_reproduces_ranked() {
        // No belief model file in the repo: the best-of-K sampler (what `ranked`
        // uses without one) with equal weights.
        let model = tiny_model();
        let net = model.net();
        let samples = 8;
        for (k, rec) in records(&model, 4).iter().enumerate() {
            let obs = rec.observer;
            let moves = top_actions(net, &rec.state, 3);
            let seed_k = 1000 + k as u64;
            let v = Valuer {
                model: &model,
                leaf: steady_leaf(net),
                seat: obs,
                seed: search_seed(seed_k),
            };
            let (worlds, logw) =
                belief_worlds(&rec.state, obs, &WorldSampler::BestOfK, seed_k, samples);
            let rows: Vec<Vec<f64>> = worlds
                .iter()
                .enumerate()
                .map(|(i, w)| v.fast_d4(w, &moves, i))
                .collect();
            let copy = steady_copy(&rows, &logw, false);
            let (mean, se) = steady_numbers(net, None, &rec.state, seed_k, &moves, samples);
            assert!(se.iter().all(|x| x.is_finite()));
            for (a, b) in mean.iter().zip(&copy) {
                assert!((a - b).abs() <= 1e-9, "ranked {mean:?} copy {copy:?}");
            }
        }
    }

    #[test]
    fn net_to_leaf_is_play_move_cut_at_the_leaf() {
        // With a leaf too deep to reach, it plays the hand out exactly as
        // `play_move` does with the same seed.
        let model = tiny_model();
        let never = LeafValue::new(Arc::clone(model.net()), usize::MAX).unwrap();
        for rec in records(&model, 4) {
            let obs = rec.observer;
            for &mv in rec.legal.iter().take(3) {
                for seed in [3u64, 99] {
                    let full = play_move(&rec.state, obs, mv, &model, seed).unwrap() as f64;
                    let cut = net_to_leaf(&rec.state, [0; 4], obs, mv, &model, &never, seed);
                    assert_eq!(full, cut);
                }
            }
        }
    }

    #[test]
    fn a_window_layout_is_valued_from_the_observers_decision() {
        // Window decisions whose layout asks another seat before the observer:
        // `Record::state_in` stops before anyone has declared.
        let model = tiny_model();
        let net = model.net();
        let never = LeafValue::new(Arc::clone(net), usize::MAX).unwrap();
        let mut found = 0;
        for rec in (0u64..2000)
            .filter_map(|h| draw_position(&model, 5, h, 100))
            .map(|p| record_of(&p))
        {
            let obs = rec.observer;
            assert!(rec.items.last().is_some_and(|it| it.open));
            assert!(wanted("window", true) && !wanted("other", true));
            let layout = rec
                .state_in(&rec.wall)
                .expect("the real wall is consistent");
            if layout.current_player() == Some(obs) || rec.legal.iter().any(|&a| is_win(a)) {
                continue;
            }
            found += 1;
            for seed in [3u64, 99] {
                let (start, choices) = to_observer(&layout, obs, &model, seed);
                assert_eq!(start.current_player(), Some(obs));
                assert_eq!(start.legal_actions_vec(), rec.legal);
                assert!(choices.iter().sum::<u64>() >= 1 && choices[obs] == 0);
                // The same hand as the benchmark's play-out, move for move.
                for &mv in &rec.legal {
                    let full = play_move(&layout, obs, mv, &model, seed).unwrap() as f64;
                    let cut = net_to_leaf(&start, choices, obs, mv, &model, &never, seed);
                    assert_eq!(full, cut);
                }
                // The fast bots start from the same state and end the hand.
                let v = Valuer {
                    model: &model,
                    leaf: steady_leaf(net),
                    seat: obs,
                    seed,
                };
                let ends = v.fast_full(&start, &rec.legal, 0);
                let leaves = v.fast_d4(&start, &rec.legal, 0);
                assert!(ends.iter().chain(&leaves).all(|x| x.is_finite()));
            }
            if found == 3 {
                break;
            }
        }
        assert_eq!(found, 3, "window layouts with a seat ahead of the observer");
    }
}
