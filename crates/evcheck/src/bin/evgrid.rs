//! Values every legal move of a benchmark position at several look-ahead
//! depths on one set of play-outs, in the app's own guess of the hidden tiles
//! and in walks over the benchmark's range. For the review after a game: which
//! valuation and which guess of the tiles rate a move well at a cost a phone
//! can pay in the background (study of 2026-12-13).
//!
//! ```text
//! evgrid net=<value net .mjnn> belief=<belief .mjnn> positions=<positions.jsonl> out=<dir>
//!        [depths=4,8,12] [layouts=256] [net_layouts=64] [net_full=0] [top=0]
//!        [read_layouts=all] [net_belief=1] [draws=16] [tilt=0.8] [layouts_dir=<dir>]
//!        [walks=post:0:3000:100:64] [seed=1] [from=0] [to=N] [step=1] [offset=0]
//!        [only=all|window|other] [hands=0] [threads=T]
//!        [labels=0] [labels_net=0] [pack=1000] [batch=1]
//!        [play_net=<net.mjnn>] [play_own=0] [plans_file=<plans.json> plan_layouts=N]
//!        [sparse_first=0]
//! ```
//!
//! For every position `i` with `from <= i < to` and `(i - from) % step == offset`,
//! every legal move (`top=K`: the network's top `K` only) is valued in each
//! **source** of layouts of the hidden tiles:
//!
//! * `belief`: `layouts` worlds of the app's steady search (the belief sampler
//!   with importance weights, generator keyed as `NetSearch::sample`), with each
//!   world's log weight. World `l` is the same for every `layouts`, so the first
//!   64 are the steady search's own. `draws` (candidate hands a seat) and `tilt`
//!   (the weight on hands near a win) set the sampler; left out, they are the
//!   app's (`BELIEF_DRAWS`, `default_tilt`). With other values the worlds are no
//!   longer the app's, and `steady_check` is not 0. With `layouts_dir` the source
//!   keeps its name but its worlds are read from a file a position, written by
//!   another guess of the other hands (`shared/layout_file.rs`:
//!   `<dir>/pos-<id:05>.json`, the three other hands a layout, log weights if
//!   any); the undrawn wall of world `l` is drawn by the generator of the app's
//!   world `l`, and there is no `steady_check`.
//! * one source per entry `name:cold:burn:thin:layouts` of `walks`: a Metropolis
//!   walk over the benchmark's posterior, started at the real wall. `cold` steps
//!   are first made with the weight switched off (`beta = 0`: the walk moves
//!   freely among the consistent layouts and forgets the real one), then `burn`
//!   steps with it, then `thin` steps and a reshuffle of the undrawn wall a
//!   layout. `post:0:3000:100:64` is the walk of `evsplit` and, but for its
//!   generator stream, of `evcheck run`. Walk `w` (from 0) uses stream
//!   `keyed(seed, id, w, 12)`. Two more fields are optional,
//!   `name:cold:burn:thin:layouts:ramp:percent`: between the free steps and
//!   the burn-in the walk is cooled over `ramp` steps, in 40 stages whose
//!   exponent `beta` rises by a constant factor from `percent / 100` (10 when
//!   left out) towards 1. The kept layouts are all made at `beta = 1`.
//! * one source per entry `name:seq:particles:cold:moves:thin[:keep[:focus]]`:
//!   the sampler of `mahjong_evcheck::seq`, which never starts at the real wall
//!   (`keep` per cent, 80 when left out; `focus` 0). It keeps `particles`
//!   layouts, writes its log evidence as `ais` (the weight of a run among
//!   independent runs of the position), the median log weight of its layouts
//!   along the record as `ramp_logw`, and for the diagnosis only the real
//!   layout's log weight at the same points as `real_path`.
//!
//! Every source carries `hand_dist`, per layout the share of the other seats'
//! concealed tiles that the same seat does not hold in the real hand; a walk
//! also `dist`, the share of the hidden drawn wall positions whose tile differs
//! from the real wall's, and `logw`, the layout's log weight. `hands=1` adds
//! `hands` to every source: per layout and other seat (in seat order), the
//! count of each of the 34 tile kinds as a digit; `real_hands` is the same for
//! the real layout. A walk with `cold > 0` started as a free draw, so it also
//! carries `ais`, its log importance weight as a cooled chain (`chain_weight`;
//! independent chains of one position are averaged with these weights), and
//! `ramp_logw`, the log weight of the layout each change of exponent found.
//!
//! **One play-out, several readings.** A play-out after a move is read at each
//! depth `D` of `depths` and at its end. The reading at `D` is the value head's
//! points the first time the observer is to act after at least `D` discards
//! (`LeafValue::run_to_leaf`), or the real points if the hand ends first. Reading
//! the value head draws no random number, so the readings at 4, 8 and 12 of one
//! play-out are exactly what three play-outs stopped at those depths would give.
//!
//! * `fast`: the fast rule bots (`Rollout::for_seat`), generator keyed as
//!   `NetSearch::sample` keys it with `i` the layout index: `fast.d4` of the
//!   belief source is the steady search's own sample, `fast.full` the expert
//!   search's.
//! * `net`: the network at temperature 1 in every seat, its uniform numbers
//!   keyed as `playout::play_move` keys them (`keyed(seed, id, source, 2000 + l)`
//!   for all the moves of layout `l`, source 0 = belief, 1 + w = walk `w`).
//!   Valued in the first `net_layouts` layouts of a source only, and stopped at
//!   the deepest reading unless `net_full=1` (then `net.full` is the benchmark's
//!   own play-out). `net_belief=0` leaves the network's play-outs out of the
//!   belief source (a walk still gets them).
//!   With `play_net=<net.mjnn>` another network (a smaller, cheaper copy)
//!   plays every seat of these play-outs, with the same uniform numbers; the
//!   value head read at the depths is still `net`'s. With `play_own=1` the
//!   observer's own later moves stay `net`'s and only the other seats are the
//!   play network's. The record then states `play_net` (the file) and
//!   `play_own`, and the cost counts the observer's own choices apart
//!   (`own_choices`, a part of `choices`).
//!   With `plans_file=` (position id to tile kinds, as `evkey cmd=plan` reads
//!   it) and `plan_layouts=N` the first `N` layouts play every move again once
//!   a tile kind named, as "this move now, that tile at my next discard"
//!   (`playout::play_move_plan`, with the players and the uniform numbers of
//!   the plain play-out of the layout, so the two differ by the plan alone):
//!   the answer key's correction of the play-out player's next discard, at a
//!   size a phone can pay. The source then holds `plan`: `tiles`, `layouts`,
//!   one `[layout][move][plan]` table a depth (and `full`), `thrown` (whether
//!   the tile was thrown) and its own `cost`, whose `planned` counts the
//!   choices the plans made without a network call (a part of `choices`). A
//!   move whose own tile is the plan's is played only with a second copy in
//!   hand (else null). A depth the observer's next discard lies beyond reads
//!   the same state with or without a plan.
//!
//! Every record also holds `model_logp`: the network's log-probability of each
//! move valued, among every legal move (as the benchmark writes it).
//!
//! `read_layouts=N` (64 or more) reads the depths in the first `N` layouts of a
//! source only: the later layouts are played to the end and read no value head,
//! so `fast.d<D>` has `N` rows and `fast.full` all of them (a review that reads
//! 4 discards ahead on 64 layouts and plays 1,024 to the end costs no more).
//!
//! `sparse_first=1` lets a suit network's batched calls read its first layers
//! from the nonzero inputs only (`mahjong_search::cnn::sparse_first`): the same
//! figures, bit for bit, in less time.
//!
//! A decision inside a claim window is valued from where the observer is to act,
//! as in `evsplit` (its module docs): seats asked first declare as in
//! `play_move`.
//!
//! **Cost.** Each source carries, for `fast` and for `net`, the play-outs made,
//! the choices made (bot moves for `fast`, network calls for `net`) up to each
//! reading and in all, the value-head readings, and the seconds spent choosing
//! and reading. A method's cost at any size follows from these counts.
//!
//! `steady` is the app's own call on the same moves (`ranked_with`, 64 samples,
//! seed `keyed(seed, id, 0, 77)`, the benchmark's first stated seed) and
//! `steady_check` the largest difference between it and the clipped-weight mean
//! of the first 64 `fast.d<steady depth>` rows of the belief source: 0 when this
//! program's play-outs are the app's (absent when `depths` lacks that depth or
//! `layouts < 64`).
//!
//! **Labels.** `labels=N` (an even number) writes no grid: every legal move of a
//! position is read on the real hands only, the undrawn wall in `N` new orders
//! (`real_worlds`), by the fast bots' play-out at the first depth of `depths` and
//! at its end, and with `labels_net=M` in the first `M` orders by the network's
//! round as well. What a reader that never sees the hands can learn from such
//! lines is the reading the review would make with a perfect guess of the hands
//! and no limit on layouts. A line a position, the picked positions in blocks of
//! `pack`, one file a block (`labels-<index of its first position>.jsonl`; a
//! block already written is skipped): `id`, `hand`, `seat`, `discards`, `call`,
//! `moves`, `logp` (the network's log-probability of each move) and, per half of
//! the orders (even, odd) and move, the means `h` (the value head's reads; a
//! play-out that ended first counts 0), `r` (the real points of the play-outs
//! that ended before the reading; the others count 0), `e` (the fast play-outs'
//! ends), and `nh`, `nr` (as `h`, `r`, the network's round). With `net_full=1`
//! the network's round is played on to the end of the hand and `ne` is the mean
//! of its real points: for each order one draw of what the benchmark averages,
//! because the real hands of a self-play decision are a fair draw of the hands
//! its play allows. A position where a win is legal gets no line.
//!
//! One file a position (`grid-00012.json`); files already written are skipped,
//! so the same command resumes a stopped run. A position where a win is legal is
//! written as `{"id", "win_legal": true}` only. `threads` defaults to
//! `HKQ_THREADS`, else 1. A position that panics is reported and left out, the
//! others still run, and the program then ends with exit code 3.

use mahjong_app_api::solver::{ranked_with, search_spec, SearchSpec};
use mahjong_evcheck::positions::Position;
use mahjong_evcheck::seq::{seq_sample, SeqSpec};
use mahjong_evcheck::{keyed, mix, record_walk, Model, Record, RecordTarget, Target, Walk};
use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, Event, RuleSet, State};
use mahjong_search::net::top_actions;
use mahjong_search::world::{default_tilt, sample_world_from, BELIEF_DRAWS};
use mahjong_search::{BeliefModel, LeafValue, Mlp, Rollout, WorldSampler};
use mahjong_tiles::Tile;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[path = "shared/layout_file.rs"]
mod layout_file;

// ----- command line and helpers (copied from `src/bin/evsplit.rs`) ----------------------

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
    eprintln!("evgrid: {msg}");
    std::process::exit(2);
}

fn load_net(path: &str) -> Arc<Mlp> {
    Arc::new(Mlp::load(path).unwrap_or_else(|e| fail(&format!("network {path}: {e}"))))
}

/// `plans_file=`: a JSON object, position id to the tile kinds its plans may
/// name (`{"502": [6, 10, 12]}`; as `evkey cmd=plan` reads it).
fn plan_sets(path: &str) -> HashMap<usize, Vec<u16>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let Some(map) = v.as_object() else {
        fail(&format!("{path}: not a JSON object"));
    };
    map.iter()
        .map(|(id, kinds)| {
            let id: usize = id
                .parse()
                .unwrap_or_else(|_| fail(&format!("{path}: bad position id {id}")));
            let kinds = kinds
                .as_array()
                .unwrap_or_else(|| fail(&format!("{path}: position {id} needs a list")))
                .iter()
                .map(|k| {
                    k.as_u64()
                        .and_then(|k| u16::try_from(k).ok())
                        .unwrap_or_else(|| fail(&format!("{path}: bad tile kind {k}")))
                })
                .collect();
            (id, kinds)
        })
        .collect()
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

/// The share of the other seats' concealed tiles in `layout` that the same seat
/// does not hold in `real` (hands as multisets).
fn hand_distance(real: &State, layout: &State, obs: usize) -> f64 {
    let (mut off, mut all) = (0usize, 0usize);
    for seat in (0..4).filter(|&s| s != obs) {
        let (a, b) = (layout.hand(seat), real.hand(seat));
        all += a.total();
        off +=
            a.0.iter()
                .zip(&b.0)
                .map(|(&x, &y)| usize::from(x.saturating_sub(y)))
                .sum::<usize>();
    }
    off as f64 / all.max(1) as f64
}

/// The other seats' concealed hands in a layout: for each seat in order (the
/// observer left out), the count of each of the 34 tile kinds as a digit.
fn other_hands(layout: &State, obs: usize) -> Vec<String> {
    (0..4)
        .filter(|&s| s != obs)
        .map(|s| {
            let counts = layout.hand(s).0;
            counts.iter().map(|&c| char::from(b'0' + c)).collect()
        })
        .collect()
}

/// [`other_hands`] of each layout.
fn hands_json(layouts: &[State], obs: usize) -> Value {
    json!(layouts
        .iter()
        .map(|l| other_hands(l, obs))
        .collect::<Vec<_>>())
}

fn hand_distances(real: &State, layouts: &[State], obs: usize) -> Vec<f64> {
    layouts
        .iter()
        .map(|l| round3(hand_distance(real, l, obs)))
        .collect()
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

/// A uniform number in `[0, 1)` from 64 hashed bits (copy of the private `unit`
/// of `crates/evcheck/src/playout.rs`).
fn unit(bits: u64) -> f64 {
    (bits >> 11) as f64 / (1u64 << 53) as f64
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

/// The state where the observer is to act, reached from `state` as
/// `playout::play_move` reaches the observer's first decision, with each seat's
/// count of choices so far (copy of `to_observer` of `src/bin/evsplit.rs`).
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

// ----- one play-out, read at every depth -------------------------------------------------

/// Who plays the seats of the network's play-outs: `all` every seat, but the
/// observer's own moves `own` when one is given (`play_net=`, `play_own=`).
#[derive(Clone, Copy)]
struct Players<'a> {
    all: &'a Model,
    own: Option<&'a Model>,
}

impl<'a> Players<'a> {
    /// One model in every seat.
    fn one(model: &'a Model) -> Players<'a> {
        Players {
            all: model,
            own: None,
        }
    }

    /// Whether seat `p`'s moves are the observer's own model's.
    fn is_own(&self, p: usize, observer: usize) -> bool {
        self.own.is_some() && p == observer
    }

    /// The model that plays seat `p`.
    fn of(&self, p: usize, observer: usize) -> &'a Model {
        match self.own {
            Some(own) if p == observer => own,
            _ => self.all,
        }
    }
}

/// What a family of play-outs cost.
#[derive(Clone, Debug, Default)]
struct Cost {
    /// Play-outs made.
    playouts: u64,
    /// Choices made in all (bot moves for `fast`, network calls for `net`).
    choices: u64,
    /// Of `choices`, the observer's own made by another model than the other
    /// seats' (`play_own=1`).
    own_choices: u64,
    /// Of `choices`, the observer's own that a plan made (`plans_file=`): no
    /// network call was paid for them.
    planned: u64,
    /// Per depth: the choices made before its reading (or before the hand's end).
    choices_to: Vec<u64>,
    /// Value-head readings made.
    reads: u64,
    /// Per depth: the play-outs whose hand ended before the reading.
    ended: Vec<u64>,
    /// Seconds spent choosing and moving.
    play_s: f64,
    /// Seconds spent reading the value head.
    read_s: f64,
}

impl Cost {
    fn new(depths: usize) -> Cost {
        Cost {
            choices_to: vec![0; depths],
            ended: vec![0; depths],
            ..Cost::default()
        }
    }
    fn json(&self) -> Value {
        json!({
            "playouts": self.playouts, "choices": self.choices, "choices_to": self.choices_to,
            "own_choices": self.own_choices, "planned": self.planned,
            "reads": self.reads, "ended": self.ended,
            "play_s": self.play_s, "read_s": self.read_s,
        })
    }
}

/// The readings of one play-out under way.
struct Marks<'a> {
    leaf: &'a LeafValue,
    depths: &'a [usize],
    seat: usize,
    values: Vec<f64>,
    /// The last reading and the choice count it was made at: two depths met in
    /// the same state share one reading.
    last: Option<(u64, f64)>,
    read_s: f64,
}

impl<'a> Marks<'a> {
    fn new(leaf: &'a LeafValue, depths: &'a [usize], seat: usize) -> Marks<'a> {
        Marks {
            leaf,
            depths,
            seat,
            values: Vec::with_capacity(depths.len()),
            last: None,
            read_s: 0.0,
        }
    }

    fn done(&self) -> bool {
        self.values.len() == self.depths.len()
    }

    /// Whether [`Marks::read`] would ask the value head in this state: a
    /// depth is due and no reading was made at this choice count.
    fn due(&self, player: usize, discards: usize, choices: u64) -> bool {
        !self.done()
            && discards >= self.depths[self.values.len()]
            && player == self.seat
            && !matches!(self.last, Some((at, _)) if at == choices)
    }

    /// Reads every depth that `state` (with `player` to act after `discards`
    /// discards and `choices` choices) is the leaf of.
    fn read(
        &mut self,
        state: &State,
        player: usize,
        discards: usize,
        choices: u64,
        cost: &mut Cost,
    ) {
        while !self.done() && discards >= self.depths[self.values.len()] && player == self.seat {
            let v = match self.last {
                Some((at, v)) if at == choices => v,
                _ => {
                    let t = Instant::now();
                    let v = self.leaf.points(state, self.seat);
                    self.read_s += t.elapsed().as_secs_f64();
                    cost.reads += 1;
                    self.last = Some((choices, v));
                    v
                }
            };
            cost.choices_to[self.values.len()] += choices;
            self.values.push(v);
        }
    }

    /// The hand ended after `choices` choices with `points` for the seat: every
    /// depth not yet read takes the real points.
    fn end(&mut self, points: f64, choices: u64, cost: &mut Cost) {
        while !self.done() {
            cost.choices_to[self.values.len()] += choices;
            cost.ended[self.values.len()] += 1;
            self.values.push(points);
        }
    }
}

/// One play-out of a family played in step ([`fast_marks_all`],
/// [`net_marks_all`]).
struct Run<'a> {
    s: State,
    marks: Marks<'a>,
    seat_choices: [u64; 4],
    discards: usize,
    choices: u64,
    /// Still being played.
    live: bool,
    /// The fast bots' generator (unused by the network's play-outs).
    rng: Option<ChaCha8Rng>,
    /// A discard the observer means to make at its next discard and has not
    /// made yet ([`net_plans_all_by`]).
    plan: Option<Action>,
    /// The planned discard was made.
    thrown: bool,
}

/// Makes every reading the live runs are due for in their states, those of
/// the value head together ([`LeafValue::points_batch`]): each run then reads
/// its depths as [`Marks::read`] would, with the value it would have found.
/// Returns the seconds spent reading.
fn read_due(runs: &mut [Run<'_>], leaf: &LeafValue, cost: &mut Cost) -> f64 {
    let t = Instant::now();
    let due: Vec<usize> = (0..runs.len())
        .filter(|&i| {
            let r = &runs[i];
            r.live
                && r.s
                    .current_player()
                    .is_some_and(|p| r.marks.due(p, r.discards, r.choices))
        })
        .collect();
    if !due.is_empty() {
        let items: Vec<(&State, usize)> = due
            .iter()
            .map(|&i| (&runs[i].s, runs[i].marks.seat))
            .collect();
        let values = leaf.points_batch(&items);
        for (&i, v) in due.iter().zip(values) {
            let r = &mut runs[i];
            r.marks.last = Some((r.choices, v));
            cost.reads += 1;
        }
    }
    let read_s = t.elapsed().as_secs_f64();
    for r in runs.iter_mut().filter(|r| r.live) {
        if let Some(p) = r.s.current_player() {
            r.marks.read(&r.s, p, r.discards, r.choices, cost);
        }
    }
    read_s
}

/// The end of a family played in step: each run's readings (the real points
/// for the depths its hand ended before) and, with `full`, its real points.
fn finish_all(
    runs: Vec<Run<'_>>,
    observer: usize,
    full: bool,
    cost: &mut Cost,
) -> Vec<(Vec<f64>, Option<f64>)> {
    runs.into_iter()
        .map(|mut r| {
            let end = r.s.result().map(|x| x.deltas[observer] as f64);
            if let Some(points) = end {
                r.marks.end(points, r.choices, cost);
            }
            cost.playouts += 1;
            cost.choices += r.choices;
            (r.marks.values, if full { end } else { None })
        })
        .collect()
}

/// [`fast_marks`] after each of `moves`, the play-outs in step so that their
/// readings go through the value head together: the same readings, bit for
/// bit (each play-out keeps its own generator, `rngs`).
fn fast_marks_all(
    world: &State,
    moves: &[Action],
    seat: usize,
    leaf: &LeafValue,
    depths: &[usize],
    rngs: Vec<ChaCha8Rng>,
    cost: &mut Cost,
) -> Vec<(Vec<f64>, f64)> {
    assert_eq!(world.current_player(), Some(seat), "the observer acts");
    let t0 = Instant::now();
    let fast = Rollout::for_seat(seat);
    let mut runs: Vec<Run> = moves
        .iter()
        .zip(rngs)
        .map(|(&mv, rng)| {
            let mut s = world.clone();
            s.apply(mv);
            Run {
                s,
                marks: Marks::new(leaf, depths, seat),
                seat_choices: [0; 4],
                discards: 0,
                choices: 0,
                live: true,
                rng: Some(rng),
                plan: None,
                thrown: false,
            }
        })
        .collect();
    let mut legal = Vec::new();
    let mut read_s = 0.0;
    loop {
        for r in runs.iter_mut() {
            r.live = r.live && r.s.current_player().is_some();
        }
        if !runs.iter().any(|r| r.live) {
            break;
        }
        read_s += read_due(&mut runs, leaf, cost);
        for r in runs.iter_mut().filter(|r| r.live) {
            r.s.legal_actions(&mut legal);
            let a = fast.choose(&r.s, &legal, r.rng.as_mut().expect("a generator"));
            r.choices += 1;
            if matches!(a, Action::Discard(_)) {
                r.discards += 1;
            }
            r.s.apply(a);
        }
    }
    let out = finish_all(runs, seat, true, cost)
        .into_iter()
        .map(|(m, end)| (m, end.expect("the hand is over")))
        .collect();
    cost.read_s += read_s;
    cost.play_s += t0.elapsed().as_secs_f64() - read_s;
    out
}

/// [`net_marks`] after each of `moves`, the play-outs in step so that their
/// network calls (moves and readings) go through together: the same
/// readings, bit for bit (each play-out's uniform numbers are keyed by its own
/// choices, so the order across play-outs changes nothing).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn net_marks_all(
    state: &State,
    seat_choices: [u64; 4],
    observer: usize,
    moves: &[Action],
    model: &Model,
    leaf: &LeafValue,
    seed: u64,
    depths: &[usize],
    full: bool,
    cost: &mut Cost,
) -> Vec<(Vec<f64>, Option<f64>)> {
    net_marks_all_by(
        state,
        seat_choices,
        observer,
        moves,
        Players::one(model),
        leaf,
        seed,
        depths,
        full,
        cost,
    )
}

/// [`net_marks_all`] with the seats played by `players`: the value head read
/// is still `leaf`'s. Each model's moves go through its network together.
#[allow(clippy::too_many_arguments)]
fn net_marks_all_by(
    state: &State,
    seat_choices: [u64; 4],
    observer: usize,
    moves: &[Action],
    players: Players<'_>,
    leaf: &LeafValue,
    seed: u64,
    depths: &[usize],
    full: bool,
    cost: &mut Cost,
) -> Vec<(Vec<f64>, Option<f64>)> {
    let pairs: Vec<(Action, Option<Action>)> = moves.iter().map(|&mv| (mv, None)).collect();
    net_plans_all_by(
        state,
        seat_choices,
        observer,
        &pairs,
        players,
        leaf,
        seed,
        depths,
        full,
        cost,
    )
    .into_iter()
    .map(|(marks, end, _)| (marks, end))
    .collect()
}

/// A planned play-out: its readings, its end (with `full`) and whether its
/// planned tile was thrown.
type PlanRun = (Vec<f64>, Option<f64>, bool);

/// [`net_marks_all_by`] with the observer's next discard fixed ahead in the
/// play-outs that name one: `pairs` are a first move and a plan, "this move
/// now, that tile at my next discard" (`playout::play_move_plan` with a plan
/// of one step, on the same uniform numbers). The planned tile is thrown at
/// the observer's first later choice where it is legal and no win is; while
/// it waits the observer passes a pung or kong of that very tile. Every
/// other move is the players'. A play-out with no plan is the plain one, bit
/// for bit, and a planned one runs alike until the plan acts.
///
/// Each play-out: its readings, its end with `full`, and whether its planned
/// tile was thrown. A move the plan makes counts in `choices` (the states
/// stay told apart) and in `cost.planned` (no network call was paid).
#[allow(clippy::too_many_arguments)]
fn net_plans_all_by(
    state: &State,
    seat_choices: [u64; 4],
    observer: usize,
    pairs: &[(Action, Option<Action>)],
    players: Players<'_>,
    leaf: &LeafValue,
    seed: u64,
    depths: &[usize],
    full: bool,
    cost: &mut Cost,
) -> Vec<PlanRun> {
    assert_eq!(state.current_player(), Some(observer), "the observer acts");
    let t0 = Instant::now();
    let mut runs: Vec<Run> = pairs
        .iter()
        .map(|&(mv, plan)| {
            let mut s = state.clone();
            s.apply(mv);
            Run {
                s,
                marks: Marks::new(leaf, depths, observer),
                seat_choices,
                discards: 0,
                choices: 0,
                live: true,
                rng: None,
                plan,
                thrown: false,
            }
        })
        .collect();
    let mut read_s = 0.0;
    loop {
        for r in runs.iter_mut() {
            r.live = r.live && r.s.current_player().is_some();
        }
        if !runs.iter().any(|r| r.live) {
            break;
        }
        read_s += read_due(&mut runs, leaf, cost);
        // The moves: a single legal one at once, the others through the
        // network together.
        let mut asks: Vec<(usize, Vec<Action>, f64, bool)> = Vec::new();
        for (i, r) in runs.iter_mut().enumerate() {
            if !r.live {
                continue;
            }
            if r.marks.done() && !full {
                r.live = false;
                continue;
            }
            let p = r.s.current_player().expect("live");
            let legal = r.s.legal_actions_vec();
            if legal.len() == 1 {
                if matches!(legal[0], Action::Discard(_)) {
                    r.discards += 1;
                }
                r.s.apply(legal[0]);
                continue;
            }
            let u = unit(keyed(seed, p as u64, r.seat_choices[p], 31));
            r.seat_choices[p] += 1;
            r.choices += 1;
            // The plan's move, if this choice is its own.
            if let (true, Some(t)) = (p == observer, r.plan) {
                let win = legal
                    .iter()
                    .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin));
                let claims_it = matches!(
                    r.s.events().last(),
                    Some(Event::Discard { tile, .. }) if Action::Discard(*tile) == t
                ) && legal.contains(&Action::Pass)
                    && legal
                        .iter()
                        .any(|a| matches!(a, Action::Pung | Action::ClaimKong));
                let made = if win {
                    None
                } else if legal.contains(&t) {
                    r.plan = None;
                    r.thrown = true;
                    r.discards += 1;
                    Some(t)
                } else if claims_it {
                    Some(Action::Pass)
                } else {
                    None
                };
                if let Some(a) = made {
                    cost.planned += 1;
                    r.s.apply(a);
                    continue;
                }
            }
            let own = players.is_own(p, observer);
            cost.own_choices += u64::from(own);
            asks.push((i, legal, u, own));
        }
        let mut chosen: Vec<Option<Action>> = vec![None; asks.len()];
        for mine in [false, true] {
            let idx: Vec<usize> = (0..asks.len()).filter(|&k| asks[k].3 == mine).collect();
            if idx.is_empty() {
                continue;
            }
            let model = match players.own {
                Some(own) if mine => own,
                _ => players.all,
            };
            let items: Vec<(&State, &[Action], f64)> = idx
                .iter()
                .map(|&k| (&runs[asks[k].0].s, asks[k].1.as_slice(), asks[k].2))
                .collect();
            for (&k, a) in idx.iter().zip(model.choose_at_batch(&items)) {
                chosen[k] = Some(a);
            }
        }
        for ((i, _, _, _), a) in asks.iter().zip(chosen) {
            let a = a.expect("every ask answered");
            let r = &mut runs[*i];
            if matches!(a, Action::Discard(_)) {
                r.discards += 1;
            }
            r.s.apply(a);
        }
    }
    let thrown: Vec<bool> = runs.iter().map(|r| r.thrown).collect();
    let out = finish_all(runs, observer, full, cost);
    cost.read_s += read_s;
    cost.play_s += t0.elapsed().as_secs_f64() - read_s;
    out.into_iter()
        .zip(thrown)
        .map(|((marks, end), thrown)| (marks, end, thrown))
        .collect()
}

/// The fast bots' play-out after `mv`: its reading at each of `depths`
/// (increasing) and the hand's real points. The same hand, move for move, as
/// `LeafValue::run_to_leaf` and `play_out` make with this generator.
fn fast_marks(
    world: &State,
    mv: Action,
    seat: usize,
    leaf: &LeafValue,
    depths: &[usize],
    rng: &mut ChaCha8Rng,
    cost: &mut Cost,
) -> (Vec<f64>, f64) {
    assert_eq!(world.current_player(), Some(seat), "the observer acts");
    let t0 = Instant::now();
    let fast = Rollout::for_seat(seat);
    let mut marks = Marks::new(leaf, depths, seat);
    let mut s = world.clone();
    s.apply(mv);
    let mut legal = Vec::new();
    let (mut discards, mut choices) = (0usize, 0u64);
    while let Some(player) = s.current_player() {
        marks.read(&s, player, discards, choices, cost);
        s.legal_actions(&mut legal);
        let a = fast.choose(&s, &legal, rng);
        choices += 1;
        if matches!(a, Action::Discard(_)) {
            discards += 1;
        }
        s.apply(a);
    }
    let end = s.result().expect("the hand is over").deltas[seat] as f64;
    marks.end(end, choices, cost);
    cost.playouts += 1;
    cost.choices += choices;
    cost.read_s += marks.read_s;
    cost.play_s += t0.elapsed().as_secs_f64() - marks.read_s;
    (marks.values, end)
}

/// The network's play-out after `mv` (`playout::play_move`'s keyed uniform
/// numbers; `choices` as [`to_observer`] returned them with `state`): its
/// reading at each of `depths` and, with `full`, the hand's real points
/// (otherwise the play-out stops at the deepest reading).
#[allow(clippy::too_many_arguments)]
fn net_marks(
    state: &State,
    seat_choices: [u64; 4],
    observer: usize,
    mv: Action,
    model: &Model,
    leaf: &LeafValue,
    seed: u64,
    depths: &[usize],
    full: bool,
    cost: &mut Cost,
) -> (Vec<f64>, Option<f64>) {
    net_marks_by(
        state,
        seat_choices,
        observer,
        mv,
        Players::one(model),
        leaf,
        seed,
        depths,
        full,
        cost,
    )
}

/// [`net_marks`] with the seats played by `players`: the value head read is
/// still `leaf`'s.
#[allow(clippy::too_many_arguments)]
fn net_marks_by(
    state: &State,
    mut seat_choices: [u64; 4],
    observer: usize,
    mv: Action,
    players: Players<'_>,
    leaf: &LeafValue,
    seed: u64,
    depths: &[usize],
    full: bool,
    cost: &mut Cost,
) -> (Vec<f64>, Option<f64>) {
    assert_eq!(state.current_player(), Some(observer), "the observer acts");
    let t0 = Instant::now();
    let mut marks = Marks::new(leaf, depths, observer);
    let mut s = state.clone();
    s.apply(mv);
    let mut legal = Vec::new();
    let (mut discards, mut choices) = (0usize, 0u64);
    while let Some(p) = s.current_player() {
        marks.read(&s, p, discards, choices, cost);
        if marks.done() && !full {
            break;
        }
        s.legal_actions(&mut legal);
        let a = if legal.len() == 1 {
            legal[0]
        } else {
            let u = unit(keyed(seed, p as u64, seat_choices[p], 31));
            seat_choices[p] += 1;
            choices += 1;
            cost.own_choices += u64::from(players.is_own(p, observer));
            players.of(p, observer).choose_at(&s, &legal, u)
        };
        if matches!(a, Action::Discard(_)) {
            discards += 1;
        }
        s.apply(a);
    }
    let end = s.result().map(|r| r.deltas[observer] as f64);
    if let Some(points) = end {
        marks.end(points, choices, cost);
    }
    cost.playouts += 1;
    cost.choices += choices;
    cost.read_s += marks.read_s;
    cost.play_s += t0.elapsed().as_secs_f64() - marks.read_s;
    (marks.values, if full { end } else { None })
}

// ----- one source of layouts -------------------------------------------------------------

struct WalkSpec {
    name: String,
    /// `name:seq:particles:cold:moves:thin`: the sampler of
    /// `mahjong_evcheck::seq` instead of a walk from the real wall.
    seq: Option<SeqSpec>,
    cold: usize,
    burn: usize,
    thin: usize,
    layouts: usize,
    /// Steps of the cooling ramp between the free steps and the burn-in.
    ramp: usize,
    /// The exponent the ramp starts at.
    beta0: f64,
}

/// Stages of a cooling ramp.
const RAMP_STAGES: usize = 40;

/// The stages of a cooling ramp of `steps` steps from exponent `beta0`, as
/// `(steps, exponent)`: the exponent rises by a constant factor from `beta0`
/// and stays under 1 (the burn-in after the ramp runs at 1).
fn ramp_stages(steps: usize, beta0: f64) -> Vec<(usize, f64)> {
    let stages = steps.min(RAMP_STAGES);
    (0..stages)
        .map(|k| {
            let n = steps / stages + usize::from(k < steps % stages);
            (n, beta0.powf(1.0 - k as f64 / stages as f64))
        })
        .collect()
}

/// The log importance weight of a chain that started as a free draw among the
/// consistent layouts and was cooled through the exponents `betas` (from 0 to
/// 1): the sum over the changes of exponent of `(new - old) x log w` of the
/// layout the change found (`levels`, one for each change). Independent chains
/// averaged with these weights estimate the posterior mean however badly each
/// one mixes (annealed importance sampling, Neal 2001); a few chains holding
/// all the weight say the estimate is poor. `None` if a layout had weight 0.
fn chain_weight(betas: &[f64], levels: &[f64]) -> Option<f64> {
    assert_eq!(betas.len(), levels.len() + 1);
    let total: f64 = betas
        .windows(2)
        .zip(levels)
        .map(|(b, w)| (b[1] - b[0]) * w)
        .sum();
    total.is_finite().then_some(total)
}

/// Cools a walk through the stages of a ramp and leaves it at exponent 1.
/// Returns the exponents (0, each stage's, 1) and the log weight of the layout
/// each change of exponent found; the first is the layout the walk stood at.
fn cool<T: Target, R: Rng + ?Sized>(
    walk: &mut Walk<T>,
    ramp: usize,
    beta0: f64,
    rng: &mut R,
) -> (Vec<f64>, Vec<f64>) {
    let mut levels = vec![walk.logw];
    let mut betas = vec![0.0f64];
    for (n, beta) in ramp_stages(ramp, beta0) {
        betas.push(beta);
        walk.set_beta(beta);
        walk.steps(n, rng);
        levels.push(walk.logw);
    }
    walk.set_beta(1.0);
    betas.push(1.0);
    (betas, levels)
}

/// `name:cold:burn:thin:layouts[:ramp[:percent]]`, comma-separated; `none` or
/// empty for no walk.
fn parse_walks(text: &str) -> Result<Vec<WalkSpec>, String> {
    let mut out: Vec<WalkSpec> = Vec::new();
    for part in text.split(',').filter(|p| !p.is_empty() && *p != "none") {
        let f: Vec<&str> = part.split(':').collect();
        let bad = || format!("bad walk {part:?}: name:cold:burn:thin:layouts[:ramp[:percent]]");
        let n = |i: usize| -> Result<usize, String> {
            f.get(i).and_then(|x| x.parse().ok()).ok_or_else(bad)
        };
        if f.len() < 2 || f[0].is_empty() || f[0] == "belief" {
            return Err(bad());
        }
        if out.iter().any(|w| w.name == f[0]) {
            return Err(format!("walk name {:?} used twice", f[0]));
        }
        if f[1] == "seq" {
            let bad = || {
                format!("bad sampler {part:?}: name:seq:particles:cold:moves:thin[:keep[:focus]]")
            };
            let n = |i: usize| -> Result<usize, String> {
                f.get(i).and_then(|x| x.parse().ok()).ok_or_else(bad)
            };
            if !(6..=8).contains(&f.len()) {
                return Err(bad());
            }
            let keep = if f.len() >= 7 { n(6)? } else { 80 };
            let focus = if f.len() == 8 { n(7)? } else { 0 };
            if !(1..=99).contains(&keep) {
                return Err(bad());
            }
            let spec = SeqSpec {
                particles: n(2)?.max(1),
                cold: n(3)?,
                moves: n(4)?,
                thin: n(5)?,
                resample: 0.5,
                keep: keep as f64 / 100.0,
                focus,
            };
            out.push(WalkSpec {
                name: f[0].to_string(),
                seq: Some(spec),
                cold: spec.cold,
                burn: 0,
                thin: spec.thin,
                layouts: spec.particles,
                ramp: 0,
                beta0: 1.0,
            });
            continue;
        }
        if !(5..=7).contains(&f.len()) {
            return Err(bad());
        }
        let ramp = if f.len() > 5 { n(5)? } else { 0 };
        let percent = if f.len() > 6 { n(6)? } else { 10 };
        if !(1..=100).contains(&percent) {
            return Err(bad());
        }
        out.push(WalkSpec {
            name: f[0].to_string(),
            seq: None,
            cold: n(1)?,
            burn: n(2)?,
            thin: n(3)?,
            layouts: n(4)?.max(1),
            ramp,
            beta0: percent as f64 / 100.0,
        });
    }
    Ok(out)
}

/// Increasing, distinct depths from `4,8,12`.
fn parse_depths(text: &str) -> Result<Vec<usize>, String> {
    let d: Result<Vec<usize>, _> = text.split(',').map(|x| x.trim().parse::<usize>()).collect();
    match d {
        Ok(d) if !d.is_empty() && d.windows(2).all(|w| w[0] < w[1]) => Ok(d),
        _ => Err(format!(
            "bad depths={text}: increasing whole numbers, as 4,8,12"
        )),
    }
}

struct Cfg {
    depths: Vec<usize>,
    layouts: usize,
    net_layouts: usize,
    net_full: bool,
    /// The play-outs after the moves of one layout played in step, their
    /// network calls together (the same readings, bit for bit); off: one
    /// play-out after another.
    batch: bool,
    /// The depths are read in the first `read_layouts` layouts of a source only.
    read_layouts: usize,
    /// The network's play-outs in the belief source too.
    net_belief: bool,
    top: usize,
    /// Write every layout's hands.
    hands: bool,
    walks: Vec<WalkSpec>,
    seed: u64,
    /// The belief sampler's candidate hands a seat and its tilt.
    draws: usize,
    tilt: f64,
    /// The belief source's worlds come from this folder's files instead.
    layouts_dir: Option<String>,
    /// Another network that plays the seats of the network's play-outs
    /// (`play_net=`: its file and its model).
    play: Option<(String, Model)>,
    /// With a play network: the observer's own later moves stay the main
    /// network's (`play_own=1`).
    play_own: bool,
    /// The tile kinds a position's plans may name (`plans_file=`): each move
    /// is played again with each as the observer's next discard.
    plan_sets: HashMap<usize, Vec<u16>>,
    /// The planned play-outs are made in the first `plan_layouts` layouts.
    plan_layouts: usize,
}

impl Cfg {
    /// Who plays the network's play-outs when `model` is the main network.
    fn players<'a>(&'a self, model: &'a Model) -> Players<'a> {
        match &self.play {
            Some((_, play)) => Players {
                all: play,
                own: self.play_own.then_some(model),
            },
            None => Players::one(model),
        }
    }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// `rows[layout][move]` of one reading out of `all[layout][move] = (readings, end)`.
fn column(all: &[Vec<(Vec<f64>, Option<f64>)>], k: Option<usize>) -> Value {
    json!(all
        .iter()
        .map(|row| row
            .iter()
            .map(|(marks, end)| round3(match k {
                Some(k) => marks[k],
                None => end.expect("a play-out to the end"),
            }))
            .collect::<Vec<f64>>())
        .collect::<Vec<_>>())
}

/// The readings of a source: one column a depth over the first `read_n` layouts
/// (the others read no depth, `read_layouts`), and with `full` the hand's end
/// over all of them.
fn readings_json(
    all: &[Vec<(Vec<f64>, Option<f64>)>],
    depths: &[usize],
    full: bool,
    read_n: usize,
) -> Value {
    let mut obj = serde_json::Map::new();
    let read = &all[..all.len().min(read_n)];
    for (k, d) in depths.iter().enumerate() {
        obj.insert(format!("d{d}"), column(read, Some(k)));
    }
    if full {
        obj.insert("full".into(), column(all, None));
    }
    Value::Object(obj)
}

/// Values `moves` in every layout of source `source` (0 belief, 1 + w walk `w`):
/// the fields `fast`, `net`, `cost`, `ahead` and the seconds of each family.
/// Returns the fast play-outs' readings, `[layout][move][depth]`, unrounded.
#[allow(clippy::too_many_arguments)]
fn value_source(
    obj: &mut serde_json::Map<String, Value>,
    layouts: &[State],
    moves: &[Action],
    obs: usize,
    model: &Model,
    leaf: &LeafValue,
    cfg: &Cfg,
    id: u64,
    source: u64,
    seed_k: u64,
) -> Vec<Vec<Vec<f64>>> {
    let mut fast_cost = Cost::new(cfg.depths.len());
    let mut net_cost = Cost::new(cfg.depths.len());
    let mut fast = Vec::with_capacity(layouts.len());
    let mut net = Vec::new();
    let mut ahead = 0usize;
    let (mut fast_s, mut net_s) = (0.0f64, 0.0f64);
    // The planned play-outs (`plans_file=`): `[layout]` of ((move, plan), play-out).
    type Planned = ((usize, usize), PlanRun);
    let plan_tiles: Vec<Action> = cfg
        .plan_sets
        .get(&(id as usize))
        .map(|kinds| {
            kinds
                .iter()
                .filter_map(|&k| Action::from_code(k))
                .filter(|a| matches!(a, Action::Discard(_)))
                .collect()
        })
        .unwrap_or_default();
    let mut plan_cost = Cost::new(cfg.depths.len());
    let mut planned: Vec<Vec<Planned>> = Vec::new();
    let mut plan_s = 0.0f64;
    for (l, world) in layouts.iter().enumerate() {
        let net_seed = keyed(cfg.seed, id, source, 2000 + l as u64);
        let (start, choices) = to_observer(world, obs, model, net_seed);
        if world.current_player() != Some(obs) {
            ahead += 1;
        }
        let t = Instant::now();
        // Past `read_layouts` a play-out reads no depth: the value head
        // draws no random number, so its end is the same.
        let depths: &[usize] = if l < cfg.read_layouts {
            &cfg.depths
        } else {
            &[]
        };
        if cfg.batch {
            let rngs = moves
                .iter()
                .map(|&a| rollout_rng(search_seed(seed_k), l, a))
                .collect();
            fast.push(
                fast_marks_all(&start, moves, obs, leaf, depths, rngs, &mut fast_cost)
                    .into_iter()
                    .map(|(m, end)| (m, Some(end)))
                    .collect::<Vec<_>>(),
            );
        } else {
            fast.push(
                moves
                    .iter()
                    .map(|&a| {
                        let mut rng = rollout_rng(search_seed(seed_k), l, a);
                        let (m, end) =
                            fast_marks(&start, a, obs, leaf, depths, &mut rng, &mut fast_cost);
                        (m, Some(end))
                    })
                    .collect::<Vec<_>>(),
            );
        }
        fast_s += t.elapsed().as_secs_f64();
        if l < cfg.net_layouts && (source != 0 || cfg.net_belief) {
            let t = Instant::now();
            let players = cfg.players(model);
            if cfg.batch {
                net.push(net_marks_all_by(
                    &start,
                    choices,
                    obs,
                    moves,
                    players,
                    leaf,
                    net_seed,
                    &cfg.depths,
                    cfg.net_full,
                    &mut net_cost,
                ));
            } else {
                net.push(
                    moves
                        .iter()
                        .map(|&a| {
                            net_marks_by(
                                &start,
                                choices,
                                obs,
                                a,
                                players,
                                leaf,
                                net_seed,
                                &cfg.depths,
                                cfg.net_full,
                                &mut net_cost,
                            )
                        })
                        .collect::<Vec<_>>(),
                );
            }
            net_s += t.elapsed().as_secs_f64();
            if cfg.batch && l < cfg.plan_layouts && !plan_tiles.is_empty() {
                let t = Instant::now();
                // A move whose own tile is the plan's needs a second copy of it.
                let held = start.hand(obs);
                let pairs: Vec<(usize, usize)> = (0..moves.len())
                    .flat_map(|m| (0..plan_tiles.len()).map(move |k| (m, k)))
                    .filter(|&(m, k)| {
                        moves[m] != plan_tiles[k] || held.0[usize::from(plan_tiles[k].code())] >= 2
                    })
                    .collect();
                let asks: Vec<(Action, Option<Action>)> = pairs
                    .iter()
                    .map(|&(m, k)| (moves[m], Some(plan_tiles[k])))
                    .collect();
                let rows = net_plans_all_by(
                    &start,
                    choices,
                    obs,
                    &asks,
                    cfg.players(model),
                    leaf,
                    net_seed,
                    &cfg.depths,
                    cfg.net_full,
                    &mut plan_cost,
                );
                planned.push(pairs.into_iter().zip(rows).collect());
                plan_s += t.elapsed().as_secs_f64();
            }
        }
    }
    if !planned.is_empty() {
        // `[layout][move][plan]`, null where the pair was not played.
        let cells = |pick: &dyn Fn(&PlanRun) -> Value| -> Value {
            json!(planned
                .iter()
                .map(|row| {
                    let mut grid = vec![vec![Value::Null; plan_tiles.len()]; moves.len()];
                    for ((m, k), r) in row {
                        grid[*m][*k] = pick(r);
                    }
                    grid
                })
                .collect::<Vec<_>>())
        };
        let mut plan = serde_json::Map::new();
        plan.insert("tiles".into(), json!(codes(&plan_tiles)));
        plan.insert("layouts".into(), json!(planned.len()));
        for (k, d) in cfg.depths.iter().enumerate() {
            plan.insert(format!("d{d}"), cells(&|r| json!(round3(r.0[k]))));
        }
        if cfg.net_full {
            plan.insert(
                "full".into(),
                cells(&|r| json!(round3(r.1.expect("a play-out to the end")))),
            );
        }
        plan.insert("thrown".into(), cells(&|r| json!(r.2)));
        plan.insert("cost".into(), plan_cost.json());
        plan.insert("seconds".into(), json!(plan_s));
        obj.insert("plan".into(), Value::Object(plan));
    }
    obj.insert(
        "fast".into(),
        readings_json(&fast, &cfg.depths, true, cfg.read_layouts),
    );
    obj.insert(
        "net".into(),
        readings_json(&net, &cfg.depths, cfg.net_full, usize::MAX),
    );
    obj.insert(
        "cost".into(),
        json!({ "fast": fast_cost.json(), "net": net_cost.json() }),
    );
    obj.insert("ahead".into(), json!(ahead));
    obj.insert("fast_s".into(), json!(fast_s));
    obj.insert("net_s".into(), json!(net_s));
    fast.into_iter()
        .map(|row| row.into_iter().map(|(marks, _)| marks).collect())
        .collect()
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

/// The first `n` layouts of `dir` for position `id` as worlds of `state`
/// (`shared/layout_file.rs`) and their log weights. The undrawn wall of world `l`
/// is drawn by the generator of the steady search's world `l`.
fn file_worlds(
    dir: &str,
    id: u64,
    state: &State,
    seat: usize,
    seed_k: u64,
    n: usize,
) -> (Vec<State>, Vec<f64>) {
    let (layouts, logw) = layout_file::read_layouts(dir, id, n).unwrap_or_else(|e| fail(&e));
    let seed = search_seed(seed_k);
    let worlds = layouts
        .iter()
        .enumerate()
        .map(|(l, digits)| {
            layout_file::layout_world(state, seat, digits, &mut world_rng(seed, l))
                .unwrap_or_else(|e| fail(&format!("position {id}, layout {l}: {e}")))
        })
        .collect();
    (worlds, logw)
}

/// The steady spec with `samples` determinizations.
fn steady_spec(samples: usize) -> SearchSpec {
    SearchSpec {
        samples,
        ..search_spec("steady").clone()
    }
}

/// The samples the steady check compares.
const CHECK: usize = 64;

/// The app's own mean and standard error of each of `moves` (64 samples).
fn steady_numbers(
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    state: &State,
    seed_k: u64,
    moves: &[Action],
    samples: usize,
) -> (Vec<f64>, Vec<f64>) {
    let stop = Arc::new(AtomicBool::new(false));
    let spec = steady_spec(samples);
    let r = ranked_with(&spec, net, belief, state, seed_k, None, moves, &stop);
    let find = |a: Action| r.analysis.moves.iter().find(|m| m.action == a);
    moves
        .iter()
        .map(|&a| find(a).map_or((f64::NAN, f64::NAN), |m| (m.mean, m.ci95 / 1.96)))
        .unzip()
}

/// The clipped-weight mean of each move over `rows[layout][move]` (the mean of
/// `NetSearch::run`; equal weights when the sampler is unweighted).
fn clipped_mean(rows: &[Vec<f64>], logw: &[f64], weighted: bool) -> Vec<f64> {
    let w = if weighted {
        mahjong_search::pimc::clipped_weights(logw)
    } else {
        vec![1.0; rows.len()]
    };
    let total: f64 = w.iter().sum();
    let moves = rows.first().map_or(0, |r| r.len());
    (0..moves)
        .map(|c| rows.iter().zip(&w).map(|(r, w)| r[c] * w).sum::<f64>() / total)
        .collect()
}

// ----- one position ----------------------------------------------------------------------

/// The version of this program's records.
const TOOL: u32 = 3;

fn grid_position(p: &Position, model: &Model, belief: &Arc<BeliefModel>, cfg: &Cfg) -> Value {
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
    let moves = if cfg.top == 0 {
        legal.clone()
    } else {
        top_actions(net, &rec.state, cfg.top)
    };
    let seed_k = keyed(cfg.seed, id, 0, 77);
    let leaf = LeafValue::new(Arc::clone(net), cfg.depths[0])
        .unwrap_or_else(|e| fail(&format!("the network has no value head: {e}")));
    let mut out = serde_json::Map::new();
    let mut seconds = serde_json::Map::new();

    // Source 0: the steady search's worlds.
    let t = Instant::now();
    let sampler = WorldSampler::Belief {
        model: Arc::clone(belief),
        weights: true,
        draws: cfg.draws,
        tilt: cfg.tilt,
    };
    let (worlds, belief_logw) = match &cfg.layouts_dir {
        Some(dir) => file_worlds(dir, id, &rec.state, obs, seed_k, cfg.layouts),
        None => belief_worlds(&rec.state, obs, &sampler, seed_k, cfg.layouts),
    };
    seconds.insert("belief".into(), json!(t.elapsed().as_secs_f64()));
    let mut a = serde_json::Map::new();
    a.insert("logw".into(), json!(belief_logw));
    a.insert(
        "hand_dist".into(),
        json!(hand_distances(&rec.state, &worlds, obs)),
    );
    if cfg.hands {
        a.insert("hands".into(), hands_json(&worlds, obs));
    }
    let fast = value_source(
        &mut a, &worlds, &moves, obs, model, &leaf, cfg, id, 0, seed_k,
    );

    // The app's own call on the same moves, against the first 64 worlds.
    let steady_depth = search_spec("steady").leaf_depth;
    let t = Instant::now();
    let (s_mean, s_se) = steady_numbers(net, Some(belief), &rec.state, seed_k, &moves, CHECK);
    seconds.insert("steady".into(), json!(t.elapsed().as_secs_f64()));
    let at = steady_depth.and_then(|d| cfg.depths.iter().position(|&x| x == d));
    let check = match at {
        Some(k) if cfg.layouts >= CHECK && cfg.layouts_dir.is_none() => {
            let rows: Vec<Vec<f64>> = fast[..CHECK]
                .iter()
                .map(|row| row.iter().map(|marks| marks[k]).collect())
                .collect();
            let copy = clipped_mean(&rows, &belief_logw[..CHECK], sampler.weighted());
            let worst = s_mean
                .iter()
                .zip(&copy)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            json!(worst)
        }
        _ => Value::Null,
    };
    out.insert("belief".into(), Value::Object(a));

    // One source a walk.
    for (w, spec) in cfg.walks.iter().enumerate() {
        let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, id, w as u64, 12));
        if let Some(seq) = &spec.seq {
            let t = Instant::now();
            let Some(run) = seq_sample(&rec, model, seq, &mut rng) else {
                out.insert(spec.name.clone(), json!({ "failed": true }));
                continue;
            };
            let walls: Vec<State> = run
                .walls
                .iter()
                .map(|wall| rec.state_in(wall).expect("a kept layout is consistent"))
                .collect();
            let distinct: HashSet<Vec<u8>> = run
                .walls
                .iter()
                .map(|wall| drawn_part(&rec, wall))
                .collect();
            let walk_s = t.elapsed().as_secs_f64();
            let mut b = serde_json::Map::new();
            b.insert("seq".into(), json!(true));
            b.insert("particles".into(), json!(seq.particles));
            b.insert("cold".into(), json!(seq.cold));
            b.insert("moves".into(), json!(seq.moves));
            b.insert("thin".into(), json!(seq.thin));
            b.insert("keep".into(), json!(seq.keep));
            b.insert("focus".into(), json!(seq.focus));
            b.insert("layouts".into(), json!(seq.particles));
            b.insert("logw".into(), json!(run.logw));
            b.insert(
                "dist".into(),
                json!(run
                    .walls
                    .iter()
                    .map(|wall| round3(distance(&rec, wall)))
                    .collect::<Vec<_>>()),
            );
            b.insert(
                "hand_dist".into(),
                json!(hand_distances(&rec.state, &walls, obs)),
            );
            if cfg.hands {
                b.insert("hands".into(), hands_json(&walls, obs));
            }
            // The run's weight among independent runs of the position, as a
            // cooled walk's `ais`.
            b.insert("ais".into(), json!(run.log_z));
            b.insert(
                "ramp_logw".into(),
                json!(run
                    .path
                    .iter()
                    .map(|&x| round3(x.max(-1e9)))
                    .collect::<Vec<_>>()),
            );
            // For the diagnosis only (the sampler never sees it): the real
            // layout's log weight at the same 41 points of the record.
            let mut t_real = RecordTarget::new(&rec, model);
            let items = rec.items.len();
            let real_path: Vec<f64> = (0..=40)
                .map(|j| {
                    t_real.upto = j * items / 40;
                    round3(t_real.accept(&rec.wall, f64::NEG_INFINITY).unwrap_or(-1e9))
                })
                .collect();
            b.insert("real_path".into(), json!(real_path));
            b.insert("ess".into(), json!(run.ess));
            b.insert("min_ess".into(), json!(run.min_ess));
            b.insert("stages".into(), json!(run.stages));
            b.insert("resamples".into(), json!(run.resamples));
            b.insert("lineages".into(), json!(run.lineages));
            b.insert("start_tries".into(), json!(run.start_tries));
            b.insert("distinct".into(), json!(distinct.len()));
            b.insert(
                "stats".into(),
                json!({
                    "steps": run.stats.steps, "noops": run.stats.noops, "bonus": run.stats.bonus,
                    "weighed": run.stats.weighed, "accepted": run.stats.accepted, "evals": run.evals,
                }),
            );
            b.insert("walk_s".into(), json!(walk_s));
            value_source(
                &mut b,
                &walls,
                &moves,
                obs,
                model,
                &leaf,
                cfg,
                id,
                1 + w as u64,
                seed_k,
            );
            out.insert(spec.name.clone(), Value::Object(b));
            continue;
        }
        let mut walk = record_walk(&rec, model);
        let t = Instant::now();
        if spec.cold > 0 {
            walk.set_beta(0.0);
            walk.steps(spec.cold, &mut rng);
            walk.set_beta(1.0);
        }
        let cold_evals = walk.target.evals;
        let (betas, levels) = cool(&mut walk, spec.ramp, spec.beta0, &mut rng);
        let ais = chain_weight(&betas, &levels);
        let ramp_evals = walk.target.evals - cold_evals;
        walk.steps(spec.burn, &mut rng);
        let mut walls = Vec::with_capacity(spec.layouts);
        let mut logw = Vec::with_capacity(spec.layouts);
        let mut dist = Vec::with_capacity(spec.layouts);
        let mut distinct: HashSet<Vec<u8>> = HashSet::new();
        for _ in 0..spec.layouts {
            walk.steps(spec.thin, &mut rng);
            walk.reshuffle(&mut rng);
            walls.push(
                rec.state_in(&walk.wall)
                    .expect("a kept layout is consistent"),
            );
            logw.push(if walk.logw.is_finite() {
                walk.logw
            } else {
                -1e9
            });
            dist.push(round3(distance(&rec, &walk.wall)));
            distinct.insert(drawn_part(&rec, &walk.wall));
        }
        let walk_s = t.elapsed().as_secs_f64();
        let mut b = serde_json::Map::new();
        b.insert("cold".into(), json!(spec.cold));
        b.insert("burn".into(), json!(spec.burn));
        b.insert("thin".into(), json!(spec.thin));
        b.insert("layouts".into(), json!(spec.layouts));
        b.insert("logw".into(), json!(logw));
        b.insert("dist".into(), json!(dist));
        b.insert(
            "hand_dist".into(),
            json!(hand_distances(&rec.state, &walls, obs)),
        );
        if cfg.hands {
            b.insert("hands".into(), hands_json(&walls, obs));
        }
        b.insert("ramp".into(), json!(spec.ramp));
        b.insert("beta0".into(), json!(spec.beta0));
        b.insert("ramp_evals".into(), json!(ramp_evals));
        if spec.cold > 0 {
            // Only a chain from a free draw has an importance weight.
            b.insert("ais".into(), json!(ais));
            let path: Vec<f64> = levels.iter().map(|&w| round3(w.max(-1e9))).collect();
            b.insert("ramp_logw".into(), json!(path));
        }
        b.insert("distinct".into(), json!(distinct.len()));
        b.insert("stats".into(), stats_json(&walk));
        b.insert("cold_evals".into(), json!(cold_evals));
        b.insert("walk_s".into(), json!(walk_s));
        value_source(
            &mut b,
            &walls,
            &moves,
            obs,
            model,
            &leaf,
            cfg,
            id,
            1 + w as u64,
            seed_k,
        );
        out.insert(spec.name.clone(), Value::Object(b));
    }

    // The network's own log-probability of each move valued, among every legal move (the
    // benchmark's `model_logp`: the review's "liking" term).
    let logp_legal = model.log_probs(&rec.state, &legal);
    let model_logp: Vec<f64> = moves
        .iter()
        .map(|m| {
            logp_legal[legal
                .iter()
                .position(|a| a == m)
                .expect("a move valued is legal")]
        })
        .collect();

    let mut record = json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "tool": TOOL,
        "open": rec.items.last().is_some_and(|it| it.open),
        "legal": codes(&legal),
        "win_legal": false,
        "moves": codes(&moves),
        "model_logp": model_logp,
        "depths": cfg.depths,
        "layouts": cfg.layouts, "net_layouts": cfg.net_layouts, "net_full": cfg.net_full,
        "read_layouts": cfg.read_layouts.min(cfg.layouts), "net_belief": cfg.net_belief,
        "seed": cfg.seed, "steady_seed": seed_k, "draws": cfg.draws, "tilt": cfg.tilt,
        "layouts_dir": cfg.layouts_dir,
        "real_hands": other_hands(&rec.state, obs),
        "sources": out,
        "steady": { "mean": s_mean, "se": s_se },
        "steady_check": check,
        "seconds": seconds,
    });
    if let Some((file, _)) = &cfg.play {
        record["play_net"] = json!(file);
        record["play_own"] = json!(cfg.play_own);
    }
    if cfg.plan_layouts > 0 {
        record["plan_layouts"] = json!(cfg.plan_layouts);
    }
    record
}

// ----- labels: every move read on the real hands ----------------------------------------

/// The real layout of `rec` with the undrawn wall in a new order, `n` times
/// (stream `keyed(seed, id, 0, 13)`): the hands are the real ones, only the tiles
/// to come differ.
fn real_worlds(rec: &Record, seed: u64, id: u64, n: usize) -> Vec<State> {
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(seed, id, 0, 13));
    let mut wall = rec.wall.clone();
    (0..n)
        .map(|_| {
            let mut tiles: Vec<Tile> = rec.undrawn.iter().map(|&q| wall[q]).collect();
            tiles.shuffle(&mut rng);
            for (&q, t) in rec.undrawn.iter().zip(tiles) {
                wall[q] = t;
            }
            rec.state_in(&wall).expect("the real hands are consistent")
        })
        .collect()
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// One position's labels (`labels=n`, module docs): `sums[reading][half][move]`
/// for the readings h, r, e, nh, nr, ne, already divided by the half's play-outs
/// (`ne` stays 0 without `net_full`).
/// `None` where a win is legal.
fn label_sums(
    rec: &Record,
    id: u64,
    model: &Model,
    cfg: &Cfg,
    n: usize,
    net_n: usize,
) -> Option<Vec<Vec<Vec<f64>>>> {
    let legal = &rec.legal;
    if legal
        .iter()
        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
    {
        return None;
    }
    let obs = rec.observer;
    let seed_k = keyed(cfg.seed, id, 0, 77);
    let depths = &cfg.depths[..1];
    let leaf = LeafValue::new(Arc::clone(model.net()), depths[0])
        .unwrap_or_else(|e| fail(&format!("the network has no value head: {e}")));
    let mut sums = vec![vec![vec![0.0f64; legal.len()]; 2]; 6];
    let (mut fast_cost, mut net_cost) = (Cost::new(1), Cost::new(1));
    for (j, world) in real_worlds(rec, cfg.seed, id, n).iter().enumerate() {
        let net_seed = keyed(cfg.seed, id, 1, 2000 + j as u64);
        let (start, choices) = to_observer(world, obs, model, net_seed);
        for (k, &a) in legal.iter().enumerate() {
            let mut rng = rollout_rng(search_seed(seed_k), j, a);
            let before = fast_cost.ended[0];
            let (marks, end) = fast_marks(&start, a, obs, &leaf, depths, &mut rng, &mut fast_cost);
            let part = usize::from(fast_cost.ended[0] > before);
            sums[part][j % 2][k] += marks[0];
            sums[2][j % 2][k] += end;
            if j < net_n {
                let before = net_cost.ended[0];
                let (marks, end) = net_marks(
                    &start,
                    choices,
                    obs,
                    a,
                    model,
                    &leaf,
                    net_seed,
                    depths,
                    cfg.net_full,
                    &mut net_cost,
                );
                let part = 3 + usize::from(net_cost.ended[0] > before);
                sums[part][j % 2][k] += marks[0];
                sums[5][j % 2][k] += end.unwrap_or(0.0);
            }
        }
    }
    for (r, reading) in sums.iter_mut().enumerate() {
        let total = if r < 3 { n } else { net_n };
        for row in reading.iter_mut() {
            for x in row.iter_mut() {
                *x /= (total / 2).max(1) as f64;
            }
        }
    }
    Some(sums)
}

/// The line of one position (`labels=`), or `None` where a win is legal.
fn label_position(p: &Position, model: &Model, cfg: &Cfg, n: usize, net_n: usize) -> Option<Value> {
    let rec = record_of(p);
    let sums = label_sums(&rec, p.id as u64, model, cfg, n, net_n)?;
    let rows = |r: usize| -> Vec<Vec<f64>> {
        sums[r]
            .iter()
            .map(|row| row.iter().map(|&x| round2(x)).collect())
            .collect()
    };
    let logp: Vec<f64> = model
        .log_probs(&rec.state, &rec.legal)
        .into_iter()
        .map(round3)
        .collect();
    let mut v = json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "moves": codes(&rec.legal), "logp": logp, "n": n, "net_n": net_n,
        "h": rows(0), "r": rows(1), "e": rows(2),
    });
    if net_n > 0 {
        v["nh"] = json!(rows(3));
        v["nr"] = json!(rows(4));
        if cfg.net_full {
            v["ne"] = json!(rows(5));
        }
    }
    Some(v)
}

/// The `labels=` run: the picked positions in blocks of `pack`, one file a block.
#[allow(clippy::too_many_arguments)]
fn label_run(
    positions: &[Position],
    picked: &[usize],
    model: &Model,
    cfg: &Cfg,
    n: usize,
    net_n: usize,
    pack: usize,
    out: &Path,
    threads: usize,
) {
    let file = |block: &[usize]| out.join(format!("labels-{:07}.jsonl", block[0]));
    let todo: Vec<&[usize]> = picked
        .chunks(pack)
        .filter(|block| !file(block).exists())
        .collect();
    eprintln!(
        "evgrid: labels for {} blocks of up to {pack} positions; the real layout in {n} orders ({net_n} with the network's round), depth {}, {threads} threads",
        todo.len(),
        cfg.depths[0]
    );
    let done = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let start = Instant::now();
    parallel(todo.len(), threads, |i| {
        let mut text = String::new();
        for &at in todo[i] {
            let p = &positions[at];
            let run = std::panic::AssertUnwindSafe(|| label_position(p, model, cfg, n, net_n));
            match std::panic::catch_unwind(run) {
                Ok(Some(v)) => {
                    text.push_str(&serde_json::to_string(&v).expect("json"));
                    text.push('\n');
                }
                Ok(None) => {}
                Err(_) => {
                    failed.fetch_add(1, Ordering::Relaxed);
                    eprintln!("  position {} panicked (above): left out", p.id);
                }
            }
        }
        let path = file(todo[i]);
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text).expect("write");
        std::fs::rename(&tmp, &path).expect("rename");
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        eprintln!(
            "  {d}/{} blocks, {:.0} s",
            todo.len(),
            start.elapsed().as_secs_f64()
        );
    });
    let failed = failed.into_inner();
    if failed > 0 {
        eprintln!("evgrid: {failed} positions panicked and were left out");
        std::process::exit(3);
    }
}

fn main() {
    let args = Args::parse();
    if args.num("sparse_first", 0u8) != 0 {
        mahjong_search::cnn::sparse_first(true);
        eprintln!("evgrid: sparse_first=1, first layers read from the nonzero inputs");
    }
    let model = Model::new(load_net(&args.text("net")));
    let belief = Arc::new(
        BeliefModel::load(args.text("belief")).unwrap_or_else(|e| fail(&format!("belief: {e}"))),
    );
    let positions = load_positions(&args.text("positions"));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).expect("out dir");
    let walks = args
        .0
        .get("walks")
        .map_or("post:0:3000:100:64", |s| s.as_str());
    let depths = args.0.get("depths").map_or("4,8,12", |s| s.as_str());
    let cfg = Cfg {
        depths: parse_depths(depths).unwrap_or_else(|e| fail(&e)),
        layouts: args.num("layouts", 256usize).max(1),
        net_layouts: args.num("net_layouts", 64usize),
        net_full: args.num("net_full", 0u8) != 0,
        batch: args.num("batch", 1u8) != 0,
        read_layouts: args.num("read_layouts", usize::MAX),
        net_belief: args.num("net_belief", 1u8) != 0,
        top: args.num("top", 0usize),
        hands: args.num("hands", 0u8) != 0,
        walks: parse_walks(walks).unwrap_or_else(|e| fail(&e)),
        seed: args.num("seed", 1),
        draws: args.num("draws", BELIEF_DRAWS).max(1),
        tilt: args.num("tilt", default_tilt(true)),
        layouts_dir: args.0.get("layouts_dir").cloned(),
        play: args
            .0
            .get("play_net")
            .map(|p| (p.clone(), Model::new(load_net(p)))),
        play_own: args.num("play_own", 0u8) != 0,
        plan_sets: args
            .0
            .get("plans_file")
            .map(|p| plan_sets(p))
            .unwrap_or_default(),
        plan_layouts: args.num("plan_layouts", 0usize),
    };
    if cfg.play_own && cfg.play.is_none() {
        fail("play_own=1 needs play_net=");
    }
    if (cfg.plan_layouts > 0) != !cfg.plan_sets.is_empty() {
        fail("plans_file= and plan_layouts= go together");
    }
    if cfg.plan_layouts > 0 && !cfg.batch {
        fail("plans_file= needs batch=1");
    }
    if cfg.read_layouts < CHECK {
        fail(&format!(
            "bad read_layouts={}: {CHECK} or more (the steady check reads the first {CHECK})",
            cfg.read_layouts
        ));
    }
    // Fail early, not in a worker thread.
    if let Err(e) = LeafValue::new(Arc::clone(model.net()), cfg.depths[0]) {
        fail(&format!("the network has no value head: {e}"));
    }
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
    let labels: usize = args.num("labels", 0);
    if labels > 0 {
        let net_n: usize = args.num("labels_net", 0);
        if labels & 1 == 1 || net_n & 1 == 1 || net_n > labels {
            fail("bad labels= or labels_net=: even numbers, labels_net at most labels");
        }
        let pack = args.num("pack", 1000usize).max(1);
        let threads = args.threads();
        label_run(
            &positions, &picked, &model, &cfg, labels, net_n, pack, &out, threads,
        );
        return;
    }
    let file = |p: &Position| out.join(format!("grid-{:05}.json", p.id));
    let todo: Vec<&Position> = picked
        .iter()
        .map(|&i| &positions[i])
        .filter(|p| !file(p).exists())
        .collect();
    let threads = args.threads();
    eprintln!(
        "evgrid: {} of {} positions to do; depths {:?}, {} layouts ({} with the network), {} walks, {} threads",
        todo.len(),
        picked.len(),
        cfg.depths,
        cfg.layouts,
        cfg.net_layouts,
        cfg.walks.len(),
        threads
    );
    let done = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let start = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        // One position that panics must not take its thread's other positions with it.
        let run = std::panic::AssertUnwindSafe(|| grid_position(p, &model, &belief, &cfg));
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
        eprintln!("evgrid: {failed} positions panicked and were left out");
        std::process::exit(3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahjong_evcheck::playout::{play_move, play_move_plan};
    use mahjong_evcheck::positions::draw_position;
    use mahjong_games::play_out;
    use mahjong_hk::NUM_ACTION_CODES;
    use mahjong_search::features::STATE_LEN;

    /// A small MJNN v2 network with `policy` and a 4-wide `value` output (copy of
    /// `tiny_model` of `src/bin/evsplit.rs`).
    fn tiny_model() -> Model {
        tiny_model_from(12345)
    }

    /// The tiny network with its weights drawn from `start`.
    fn tiny_model_from(start: u64) -> Model {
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
        let mut x = start;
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
    fn walks_and_depths_parse() {
        let w = parse_walks("post:0:3000:100:64,cold:2000:300:10:32").unwrap();
        assert_eq!(w.len(), 2);
        assert_eq!(
            (w[0].name.as_str(), w[0].cold, w[0].burn),
            ("post", 0, 3000)
        );
        assert_eq!((w[1].thin, w[1].layouts), (10, 32));
        assert!(parse_walks("none").unwrap().is_empty());
        assert!(parse_walks("").unwrap().is_empty());
        assert!(parse_walks("post:0:3000:100").is_err());
        assert!(parse_walks("belief:0:1:1:1").is_err());
        assert!(parse_walks("a:0:1:1:1,a:0:1:1:1").is_err());
        assert_eq!((w[0].ramp, w[0].beta0), (0, 0.1));
        let r = parse_walks("a:2000:500:50:64:3000,b:2000:500:50:64:3000:2").unwrap();
        assert_eq!((r[0].ramp, r[0].beta0), (3000, 0.1));
        assert_eq!((r[1].ramp, r[1].beta0), (3000, 0.02));
        assert!(parse_walks("a:0:1:1:1:5:0").is_err());
        assert!(parse_walks("a:0:1:1:1:5:101").is_err());
        assert!(parse_walks("a:0:1:1:1:5:2:9").is_err());
        assert_eq!(parse_depths("4,8,12").unwrap(), vec![4, 8, 12]);
        assert!(parse_depths("8,4").is_err());
        assert!(parse_depths("4,4").is_err());
        assert!(parse_depths("x").is_err());
    }

    #[test]
    fn the_fast_readings_are_the_stopped_play_outs() {
        // One play-out read at 4, 8 and 12 gives what `run_to_leaf` gives at
        // each depth on a play-out of its own, and `play_out`'s end. No hand
        // has 400 discards, so the last depth is always the hand's end.
        let model = tiny_model();
        let net = model.net();
        let depths = [4usize, 8, 12, 400];
        let leaf = LeafValue::new(Arc::clone(net), 4).unwrap();
        let mut ended_early = 0;
        for (k, rec) in records(&model, 6).iter().enumerate() {
            let obs = rec.observer;
            let fast = Rollout::for_seat(obs);
            for (j, &mv) in rec.legal.iter().take(4).enumerate() {
                let seed = 77 + 13 * k as u64;
                let mut cost = Cost::new(depths.len());
                let mut rng = rollout_rng(seed, j, mv);
                let (marks, end) =
                    fast_marks(&rec.state, mv, obs, &leaf, &depths, &mut rng, &mut cost);
                for (i, &d) in depths.iter().enumerate() {
                    let one = LeafValue::new(Arc::clone(net), d).unwrap();
                    let mut s = rec.state.clone();
                    s.apply(mv);
                    let mut rng = rollout_rng(seed, j, mv);
                    let want = if one.run_to_leaf(&mut s, &fast, &mut rng, obs) {
                        one.points(&s, obs)
                    } else {
                        ended_early += 1;
                        s.result().unwrap().deltas[obs] as f64
                    };
                    assert_eq!(marks[i], want, "depth {d}");
                }
                let mut s = rec.state.clone();
                s.apply(mv);
                let mut rng = rollout_rng(seed, j, mv);
                play_out(&mut s, &fast, &mut rng);
                assert_eq!(end, s.result().unwrap().deltas[obs] as f64);
                assert_eq!(cost.playouts, 1);
                assert!(cost.choices_to.windows(2).all(|w| w[0] <= w[1]));
                assert_eq!(cost.choices_to[3], cost.choices);
                assert_eq!(cost.ended[3], 1);
                assert_eq!(marks[3], end);
                assert!(cost.reads <= 3);
            }
        }
        // Every play-out ends before the last depth at least.
        assert!(
            ended_early >= 18,
            "{ended_early} play-outs ended before a reading"
        );
    }

    #[test]
    fn the_network_readings_follow_play_move() {
        let model = tiny_model();
        let net = model.net();
        let leaf = LeafValue::new(Arc::clone(net), 4).unwrap();
        for rec in records(&model, 4) {
            let obs = rec.observer;
            for &mv in rec.legal.iter().take(3) {
                for seed in [3u64, 99] {
                    // To the end: the benchmark's own play-out.
                    let mut cost = Cost::new(3);
                    let (marks, end) = net_marks(
                        &rec.state,
                        [0; 4],
                        obs,
                        mv,
                        &model,
                        &leaf,
                        seed,
                        &[4, 8, usize::MAX],
                        true,
                        &mut cost,
                    );
                    let full = play_move(&rec.state, obs, mv, &model, seed).unwrap() as f64;
                    assert_eq!(end, Some(full));
                    // A depth never reached takes the real points.
                    assert_eq!(marks[2], full);
                    // Stopped at the deepest reading: the same readings, no end.
                    let mut cost2 = Cost::new(2);
                    let (cut, none) = net_marks(
                        &rec.state,
                        [0; 4],
                        obs,
                        mv,
                        &model,
                        &leaf,
                        seed,
                        &[4, 8],
                        false,
                        &mut cost2,
                    );
                    assert_eq!(cut, marks[..2].to_vec());
                    assert!(none.is_none());
                    assert!(cost2.choices <= cost.choices);
                    // One depth alone reads the same state.
                    let mut cost3 = Cost::new(1);
                    let (one, _) = net_marks(
                        &rec.state,
                        [0; 4],
                        obs,
                        mv,
                        &model,
                        &leaf,
                        seed,
                        &[8],
                        false,
                        &mut cost3,
                    );
                    assert_eq!(one[0], marks[1]);
                }
            }
        }
    }

    #[test]
    fn the_clipped_mean_matches_a_hand_computed_case() {
        let rows = vec![vec![10.0, -2.0], vec![4.0, 0.0], vec![-6.0, 8.0]];
        let logw = [0.0, -1.0, -2.0];
        let w = [1.0, (-1.0f64).exp(), (-2.0f64).exp()];
        let total: f64 = w.iter().sum();
        let want0 = (10.0 * w[0] + 4.0 * w[1] - 6.0 * w[2]) / total;
        let got = clipped_mean(&rows, &logw, true);
        assert!((got[0] - want0).abs() < 1e-12);
        let got = clipped_mean(&rows, &logw, false);
        assert!((got[0] - 8.0 / 3.0).abs() < 1e-12 && (got[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn the_depths_are_written_for_the_layouts_that_read_them() {
        // Three layouts of one move; the third read no depth (`read_layouts=2`).
        let all = vec![
            vec![(vec![1.0, 2.0], Some(3.0))],
            vec![(vec![4.0, 5.0], Some(6.0))],
            vec![(Vec::new(), Some(9.0))],
        ];
        let v = readings_json(&all, &[4, 8], true, 2);
        assert_eq!(v["d4"], json!([[1.0], [4.0]]));
        assert_eq!(v["d8"], json!([[2.0], [5.0]]));
        assert_eq!(v["full"], json!([[3.0], [6.0], [9.0]]));
        // Every layout read: the columns have every row.
        let v = readings_json(&all[..2], &[4, 8], false, usize::MAX);
        assert_eq!(v["d8"], json!([[2.0], [5.0]]));
        assert!(v.get("full").is_none());
    }

    #[test]
    fn the_ramp_cools_in_rising_stages() {
        assert!(ramp_stages(0, 0.1).is_empty());
        let few = ramp_stages(7, 0.1);
        assert_eq!(few.len(), 7);
        assert!(few.iter().all(|&(n, _)| n == 1));
        let s = ramp_stages(3003, 0.1);
        assert_eq!(s.len(), RAMP_STAGES);
        assert_eq!(s.iter().map(|x| x.0).sum::<usize>(), 3003);
        assert_eq!(s[0].1, 0.1);
        assert!(s.windows(2).all(|w| w[0].1 < w[1].1));
        assert!(s[RAMP_STAGES - 1].1 < 1.0 && s[RAMP_STAGES - 1].1 > 0.9);
        let ratio = s[1].1 / s[0].1;
        assert!(s
            .windows(2)
            .all(|w| (w[1].1 / w[0].1 - ratio).abs() < 1e-12));
    }

    /// Two far-apart heavy rows of three A's and three B's, the row that
    /// starts with an A the heavier: a single swap between them goes downhill.
    struct TwoPeaks;

    fn two_peaks(wall: &[Tile]) -> f64 {
        let cuts = wall.windows(2).filter(|w| w[0] != w[1]).count() as f64;
        let first = if wall[0] == Tile::from_index(0) {
            1.5
        } else {
            0.0
        };
        first - 4.0 * cuts
    }

    impl Target for TwoPeaks {
        fn accept(&mut self, wall: &[Tile], threshold: f64) -> Option<f64> {
            let w = two_peaks(wall);
            (w >= threshold).then_some(w)
        }
        fn consistent(&mut self, _wall: &[Tile]) -> bool {
            true
        }
    }

    /// Over `chains` cooled chains from free draws: the weighted and the plain
    /// share of chains that end on a row starting with an A, and the number of
    /// chains the weights are worth.
    fn two_peaks_run(chains: usize, ramp: usize, seed: u64) -> (f64, f64, f64) {
        let (a, b) = (Tile::from_index(0), Tile::from_index(1));
        let all: Vec<usize> = (0..6).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let (mut num, mut den, mut sq, mut plain) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for _ in 0..chains {
            let mut walk = Walk::new(
                TwoPeaks,
                vec![a, a, a, b, b, b],
                all.clone(),
                all.clone(),
                Vec::new(),
                vec![0; 6],
            );
            walk.set_beta(0.0);
            walk.steps(60, &mut rng);
            walk.set_beta(1.0);
            let (betas, levels) = cool(&mut walk, ramp, 0.05, &mut rng);
            let w = chain_weight(&betas, &levels).unwrap().exp();
            let f = f64::from(u8::from(walk.wall[0] == a));
            num += w * f;
            den += w;
            sq += w * w;
            plain += f;
        }
        (num / den, plain / chains as f64, den * den / sq)
    }

    #[test]
    fn a_chain_weight_sums_the_changes_of_exponent() {
        // One jump from 0 to 1: the weight of the starting layout.
        assert_eq!(chain_weight(&[0.0, 1.0], &[-7.0]), Some(-7.0));
        // 0 -> 0.25 -> 1 past layouts of log weight -40 and -8.
        let w = chain_weight(&[0.0, 0.25, 1.0], &[-40.0, -8.0]).unwrap();
        assert!((w + 16.0).abs() < 1e-12);
        // A layout of weight 0 leaves the chain no weight.
        assert_eq!(
            chain_weight(&[0.0, 0.5, 1.0], &[f64::NEG_INFINITY, -3.0]),
            None
        );
    }

    #[test]
    fn weighted_cooled_chains_recover_a_two_peaked_target() {
        let (a, b) = (Tile::from_index(0), Tile::from_index(1));
        // The exact share of the weight on rows that start with an A.
        let (mut on, mut total) = (0.0f64, 0.0f64);
        for mask in (0u32..64).filter(|m| m.count_ones() == 3) {
            let wall: Vec<Tile> = (0..6)
                .map(|i| if mask >> i & 1 == 1 { a } else { b })
                .collect();
            let w = two_peaks(&wall).exp();
            total += w;
            if wall[0] == a {
                on += w;
            }
        }
        let exact = on / total;
        assert!(exact > 0.75 && exact < 0.9, "{exact}");
        // A slow ramp: the weighted mean is right and the weights are even.
        let (weighted, _, worth) = two_peaks_run(4000, 80, 11);
        assert!(
            (weighted - exact).abs() < 0.04,
            "{weighted} against {exact}"
        );
        assert!(worth > 400.0, "{worth}");
        // A quench (one step a stage): the chains settle on either row about
        // as often, and the weights still put the mean right.
        let (weighted, plain, worth) = two_peaks_run(20000, 4, 12);
        assert!((plain - exact).abs() > 0.1, "{plain} against {exact}");
        assert!(
            (weighted - exact).abs() < 0.05,
            "{weighted} against {exact}"
        );
        assert!(worth > 400.0, "{worth}");
    }

    #[test]
    fn the_hand_distance_counts_tiles_a_seat_does_not_really_hold() {
        let model = tiny_model();
        let rec = records(&model, 1).remove(0);
        let obs = rec.observer;
        assert_eq!(hand_distance(&rec.state, &rec.state, obs), 0.0);
        // A free walk moves hidden tiles between the other seats and the wall.
        let mut walk = record_walk(&rec, &model);
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        walk.set_beta(0.0);
        walk.steps(2000, &mut rng);
        let far = rec.state_in(&walk.wall).expect("a consistent layout");
        let d = hand_distance(&rec.state, &far, obs);
        assert!(d > 0.0 && d <= 1.0, "{d}");
        // By hand: count the tiles of each other seat that the real hand lacks.
        let (mut off, mut all) = (0usize, 0usize);
        for seat in (0..4).filter(|&s| s != obs) {
            let mut real = *rec.state.hand(seat);
            for t in far.hand(seat).tiles() {
                all += 1;
                if real.0[t.index() as usize] > 0 {
                    real.remove(t);
                } else {
                    off += 1;
                }
            }
        }
        assert_eq!(d, off as f64 / all as f64);
        // The observer's own hand is the same in every layout.
        assert_eq!(far.hand(obs), rec.state.hand(obs));
        // The written hands give the same distance: a digit a tile kind.
        let (real, other) = (other_hands(&rec.state, obs), other_hands(&far, obs));
        assert_eq!((real.len(), other.len()), (3, 3));
        assert!(real.iter().chain(&other).all(|h| h.len() == 34));
        let digit = |h: &str, k: usize| usize::from(h.as_bytes()[k] - b'0');
        let off2: usize = (0..3)
            .flat_map(|s| (0..34).map(move |k| (s, k)))
            .map(|(s, k)| digit(&other[s], k).saturating_sub(digit(&real[s], k)))
            .sum();
        assert_eq!(off2, off);
    }

    /// The labels are the fast play-outs' own readings on the real hands: each half's
    /// `h + r` is the mean first-depth reading of its orders and `e` the mean end,
    /// every order keeps the real hands, and the network's round fills `nh`, `nr`
    /// for the orders it was asked for only.
    #[test]
    fn the_play_outs_in_step_read_what_they_read_one_by_one() {
        // `fast_marks_all` and `net_marks_all` play the play-outs after every
        // move of a layout in step and put their network calls through
        // together: every reading must be the one-by-one play-out's, bit for
        // bit, and so must the counts of the cost.
        let model = tiny_model();
        let rec = records(&model, 1).remove(0);
        let leaf = LeafValue::new(Arc::clone(model.net()), 4).unwrap();
        let obs = rec.observer;
        let depths = [2usize, 4, 8];
        let seed_k = keyed(9, 3, 0, 77);
        let counts = |c: &Cost| {
            (
                c.playouts,
                c.choices,
                c.choices_to.clone(),
                c.reads,
                c.ended.clone(),
            )
        };
        let bits = |r: &[(Vec<f64>, Option<f64>)]| -> Vec<(Vec<u64>, Option<u64>)> {
            r.iter()
                .map(|(m, e)| (m.iter().map(|x| x.to_bits()).collect(), e.map(f64::to_bits)))
                .collect()
        };
        let worlds = real_worlds(&rec, 9, 3, 4);
        assert_eq!(worlds.len(), 4);
        for (l, w) in worlds.iter().enumerate() {
            let (mut c1, mut c2) = (Cost::new(3), Cost::new(3));
            let one: Vec<(Vec<f64>, Option<f64>)> = rec
                .legal
                .iter()
                .map(|&a| {
                    let mut rng = rollout_rng(search_seed(seed_k), l, a);
                    let (m, e) = fast_marks(w, a, obs, &leaf, &depths, &mut rng, &mut c1);
                    (m, Some(e))
                })
                .collect();
            let rngs = rec
                .legal
                .iter()
                .map(|&a| rollout_rng(search_seed(seed_k), l, a))
                .collect();
            let all: Vec<(Vec<f64>, Option<f64>)> =
                fast_marks_all(w, &rec.legal, obs, &leaf, &depths, rngs, &mut c2)
                    .into_iter()
                    .map(|(m, e)| (m, Some(e)))
                    .collect();
            assert_eq!(bits(&one), bits(&all), "fast, layout {l}");
            assert_eq!(counts(&c1), counts(&c2), "fast, layout {l}");
            for full in [false, true] {
                let net_seed = keyed(9, 3, 0, 2000 + l as u64);
                let (start, choices) = to_observer(w, obs, &model, net_seed);
                let (mut c1, mut c2) = (Cost::new(3), Cost::new(3));
                let one: Vec<(Vec<f64>, Option<f64>)> = rec
                    .legal
                    .iter()
                    .map(|&a| {
                        net_marks(
                            &start, choices, obs, a, &model, &leaf, net_seed, &depths, full,
                            &mut c1,
                        )
                    })
                    .collect();
                let all = net_marks_all(
                    &start, choices, obs, &rec.legal, &model, &leaf, net_seed, &depths, full,
                    &mut c2,
                );
                assert_eq!(bits(&one), bits(&all), "net, layout {l}, full {full}");
                assert_eq!(counts(&c1), counts(&c2), "net, layout {l}, full {full}");
            }
        }
    }

    #[test]
    fn a_play_network_plays_the_seats_and_the_value_head_still_reads() {
        // `play_net=`: another model plays the seats of the network's
        // play-outs; with `play_own=1` the observer's own moves stay the main
        // model's. The readings come from the main model's value head.
        let model = tiny_model();
        let other = tiny_model_from(777);
        let leaf = LeafValue::new(Arc::clone(model.net()), 4).unwrap();
        let depths = [2usize, 4, 8];
        let bits = |r: &[(Vec<f64>, Option<f64>)]| -> Vec<(Vec<u64>, Option<u64>)> {
            r.iter()
                .map(|(m, e)| (m.iter().map(|x| x.to_bits()).collect(), e.map(f64::to_bits)))
                .collect()
        };
        let counts = |c: &Cost| (c.playouts, c.choices, c.own_choices, c.choices_to.clone());
        let (mut differs_all, mut differs_own, mut own_moves) = (false, false, 0u64);
        for rec in records(&model, 4) {
            let obs = rec.observer;
            for seed in [3u64, 99] {
                let run = |players: Players<'_>, full: bool| {
                    let (mut c1, mut c2) = (Cost::new(3), Cost::new(3));
                    let one: Vec<(Vec<f64>, Option<f64>)> = rec
                        .legal
                        .iter()
                        .map(|&a| {
                            net_marks_by(
                                &rec.state, [0; 4], obs, a, players, &leaf, seed, &depths, full,
                                &mut c1,
                            )
                        })
                        .collect();
                    let all = net_marks_all_by(
                        &rec.state, [0; 4], obs, &rec.legal, players, &leaf, seed, &depths, full,
                        &mut c2,
                    );
                    // In step or one by one: the same readings and counts.
                    assert_eq!(bits(&one), bits(&all));
                    assert_eq!(counts(&c1), counts(&c2));
                    (one, c1)
                };
                for full in [false, true] {
                    // One model, however it is named: the plain play-outs.
                    let (plain, c_plain) = run(Players::one(&model), full);
                    let (same, c_same) = run(
                        Players {
                            all: &model,
                            own: Some(&model),
                        },
                        full,
                    );
                    assert_eq!(bits(&plain), bits(&same));
                    assert_eq!(c_plain.own_choices, 0);
                    assert_eq!(c_plain.choices, c_same.choices);
                    assert!(c_same.own_choices <= c_same.choices);
                    own_moves += c_same.own_choices;
                    // The other model in every seat: its own play-out.
                    let (by_other, _) = run(Players::one(&other), full);
                    if full {
                        for (k, &mv) in rec.legal.iter().enumerate() {
                            let end = play_move(&rec.state, obs, mv, &other, seed).unwrap() as f64;
                            assert_eq!(by_other[k].1, Some(end));
                        }
                    }
                    // The other model in the other seats, the main one in the
                    // observer's: neither of the two plain play-outs.
                    let (mixed, _) = run(
                        Players {
                            all: &other,
                            own: Some(&model),
                        },
                        full,
                    );
                    differs_all |= bits(&by_other) != bits(&plain);
                    differs_own |= bits(&mixed) != bits(&by_other) && bits(&mixed) != bits(&plain);
                }
            }
        }
        assert!(own_moves > 0, "the observer made choices of its own");
        assert!(differs_all, "the other model plays other hands");
        assert!(
            differs_own,
            "the observer's own model changes the play-outs"
        );
    }

    #[test]
    fn a_planned_discard_follows_play_move_plan() {
        // `plans_file=`: a play-out with a plan is `play_move_plan`'s and one
        // with no plan the plain play-out, both in one family played in step.
        let model = tiny_model();
        let leaf = LeafValue::new(Arc::clone(model.net()), 4).unwrap();
        let depths = [2usize, 4, 8];
        let (mut thrown_n, mut moved, mut planned) = (0u64, false, 0u64);
        for rec in records(&model, 4) {
            let obs = rec.observer;
            let held = rec.state.hand(obs);
            let tiles: Vec<Action> = rec
                .legal
                .iter()
                .copied()
                .filter(|a| matches!(a, Action::Discard(_)))
                .collect();
            for seed in [3u64, 99] {
                let mut pairs: Vec<(Action, Option<Action>)> = Vec::new();
                for &mv in rec.legal.iter().take(3) {
                    pairs.push((mv, None));
                    for &t in &tiles {
                        // (a move's own tile again needs a second copy in hand)
                        if mv != t || held.0[usize::from(t.code())] >= 2 {
                            pairs.push((mv, Some(t)));
                        }
                    }
                }
                let mut cost = Cost::new(3);
                let all = net_plans_all_by(
                    &rec.state,
                    [0; 4],
                    obs,
                    &pairs,
                    Players::one(&model),
                    &leaf,
                    seed,
                    &depths,
                    true,
                    &mut cost,
                );
                planned += cost.planned;
                assert!(cost.planned <= cost.choices);
                let mut plain: Option<f64> = None;
                for (&(mv, plan), (marks, end, thrown)) in pairs.iter().zip(&all) {
                    match plan {
                        None => {
                            let mut c = Cost::new(3);
                            let one = net_marks(
                                &rec.state, [0; 4], obs, mv, &model, &leaf, seed, &depths, true,
                                &mut c,
                            );
                            assert_eq!((marks.clone(), *end), one);
                            assert!(!thrown);
                            plain = *end;
                        }
                        Some(t) => {
                            let (points, done) =
                                play_move_plan(&rec.state, obs, mv, &[Some(t)], &model, seed)
                                    .unwrap();
                            assert_eq!(*end, Some(f64::from(points)));
                            assert_eq!(*thrown, done == 1);
                            thrown_n += u64::from(*thrown);
                            moved |= plain != *end;
                        }
                    }
                }
            }
        }
        assert!(thrown_n > 0, "a planned tile was thrown");
        assert!(planned >= thrown_n, "the plans' moves are counted");
        assert!(moved, "a plan changes a play-out");
    }

    #[test]
    fn the_labels_are_readings_on_the_real_hands() {
        let model = tiny_model();
        let rec = records(&model, 1).remove(0);
        let cfg = Cfg {
            depths: vec![4],
            layouts: 1,
            net_layouts: 0,
            net_full: false,
            batch: true,
            read_layouts: usize::MAX,
            net_belief: false,
            top: 0,
            hands: false,
            walks: Vec::new(),
            seed: 9,
            draws: BELIEF_DRAWS,
            tilt: default_tilt(true),
            layouts_dir: None,
            play: None,
            play_own: false,
            plan_sets: HashMap::new(),
            plan_layouts: 0,
        };
        let (id, n, net_n) = (3u64, 6usize, 2usize);
        let sums = label_sums(&rec, id, &model, &cfg, n, net_n).expect("no legal win");
        let worlds = real_worlds(&rec, cfg.seed, id, n);
        assert_eq!(worlds.len(), n);
        let obs = rec.observer;
        for w in &worlds {
            assert_eq!(hand_distance(&rec.state, w, obs), 0.0);
            assert_eq!(w.current_player(), Some(obs));
        }
        let leaf = LeafValue::new(Arc::clone(model.net()), 4).unwrap();
        let seed_k = keyed(cfg.seed, id, 0, 77);
        for (k, &a) in rec.legal.iter().enumerate() {
            for half in 0..2 {
                let (mut read, mut end) = (0.0, 0.0);
                for (j, w) in worlds.iter().enumerate().filter(|(j, _)| j % 2 == half) {
                    let mut rng = rollout_rng(search_seed(seed_k), j, a);
                    let mut cost = Cost::new(1);
                    let (marks, e) = fast_marks(w, a, obs, &leaf, &[4], &mut rng, &mut cost);
                    read += marks[0];
                    end += e;
                }
                let per = (n / 2) as f64;
                assert!((sums[0][half][k] + sums[1][half][k] - read / per).abs() < 1e-9);
                assert!((sums[2][half][k] - end / per).abs() < 1e-9);
            }
            // Two orders with the network's round: one in each half.
            for (j, w) in worlds.iter().enumerate().take(net_n) {
                let net_seed = keyed(cfg.seed, id, 1, 2000 + j as u64);
                let mut cost = Cost::new(1);
                let (marks, _) = net_marks(
                    w,
                    [0; 4],
                    obs,
                    a,
                    &model,
                    &leaf,
                    net_seed,
                    &[4],
                    false,
                    &mut cost,
                );
                let got = sums[3][j % 2][k] + sums[4][j % 2][k];
                assert!((got - marks[0]).abs() < 1e-9);
            }
        }
        // Without the network's round its readings stay empty.
        let plain = label_sums(&rec, id, &model, &cfg, n, 0).unwrap();
        assert!(plain[3].iter().flatten().all(|&x| x == 0.0));
        assert_eq!(plain[0], sums[0]);
        // Played on to the end, the same round keeps its readings and `ne` is the
        // hand's real points of each order.
        assert!(sums[5].iter().flatten().all(|&x| x == 0.0));
        let full_cfg = Cfg {
            net_full: true,
            ..cfg
        };
        let full = label_sums(&rec, id, &model, &full_cfg, n, net_n).unwrap();
        assert_eq!(full[..5], sums[..5]);
        for (k, &a) in rec.legal.iter().enumerate() {
            for (j, w) in worlds.iter().enumerate().take(net_n) {
                let net_seed = keyed(full_cfg.seed, id, 1, 2000 + j as u64);
                let mut cost = Cost::new(1);
                let (_, end) = net_marks(
                    w,
                    [0; 4],
                    obs,
                    a,
                    &model,
                    &leaf,
                    net_seed,
                    &[4],
                    true,
                    &mut cost,
                );
                let points = end.expect("a play-out to the end");
                assert!((full[5][j % 2][k] - points).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn selection_and_windows() {
        assert_eq!(selected(10, 2, 9, 3, 1), vec![3, 6]);
        assert!(wanted("window", true) && !wanted("other", true) && wanted("all", false));
    }
}
