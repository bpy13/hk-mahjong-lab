//! The answer key that never reads the real hidden tiles
//! (`docs/study-results/2026-12-15-answer-key.md`): the other seats' tiles are
//! sampled one seat at a time from public facts (`mahjong_evcheck::hands`).
//!
//! ```text
//! evkey cmd=run   net=<net.mjnn> positions=<file> out=<dir> [tables=<file.jsonl>]
//!       [old=<dir>[,<dir>]] [halves=2] [layouts=128] [islands=2] [checks=4] [late_first=0]
//!       [list_max=1] [list_cap=1000000] [fills=8] [rescue=0] [rescue_n=n] [rescue_always=0]
//!       [rescue_below=0] [rescue_seat=most] [reweigh=1] [play=1]
//!       [look=8] [seat_net=<net.mjnn>] [seat_pair=<pair.mjnn>] [seat_lines=0]
//!       [guide_draws=<dir>] [guide_point=0.75] [guide_eps=0.05]
//! evkey cmd=diff  ... [halves=2] [layouts=128] [islands=1] [list_max=1] [fills=8]
//! evkey cmd=rank  ... [halves=1] [layouts=256] [islands=2] [list_max=0]
//! evkey cmd=exact ... [max_size=1] [runs=16] [weigh=1] [list_cap=1000000]
//! evkey cmd=pop   ... [runs=2] [truth=0]
//! evkey cmd=probe ... [checks=20]
//! evkey cmd=walk  net=<net.mjnn> positions=<file> out=<dir> [halves=2] [layouts=128] [burn=5000] [thin=100]
//! evkey cmd=carry net=<net.mjnn> positions=<file> out=<dir> [halves=1] [layouts=256] [checks=4]
//!       [creplace=replace] [cretime=retime] [cswap=swap] [clast=0] [cess=ess] [play=0]
//!       [seat_net=<net.mjnn>] [seat_pair=<pair.mjnn>] [adapt=0] [lean=0]
//!       [cut_tables=<file.jsonl>] [table_start=0] [table_offers=0] [cut_from=0]
//! evkey cmd=cuts  positions=<file> out=<file.jsonl>
//! evkey cmd=weigh net=<net.mjnn> positions=<file> layouts=<dir> out=<dir> [fills=4]
//!   every command: [n=128; probe 2000, pop 256] [replace=8] [retime=4] [swap=4]
//!       [ess=0.5] [last=2] [steps=60] [eps=0.2] [shape=0.4] [seed=1] [from=0] [to=N]
//!       [step=1] [offset=0] [min_discards=0] [max_discards=N] [threads=T]
//!       [marks=0 for run and weigh, 1 for the others] [over=4]
//! ```
//! `marks=0` makes every record with `Record::without_marks`: the key does not
//! read whether a discard was the tile just drawn or came from the hand, which
//! the owner ruled nobody is supposed to tell (2026-11-20). The network that
//! plays still reads that mark of every seat, so the three seats' weights no
//! longer split: `run` then joins `over` times the layouts, weighs each in full
//! by `Record::replay` on its own marks, and draws the layouts it plays by what
//! the replay says more or less than the seats' lines (`reweigh` in a half:
//! the candidates, how many replayed, their effective number, the spread of
//! the log difference and how many different candidates were drawn). `marks=1` reads the mark, as the first key files of
//! 15 December did (they state no `marks`); then the lines are exact and
//! `checks` layouts a half are compared with the replay.
//! `seat_net` (run; for `carry` see there): the seats' samplers price their lines with this
//! network in place of `net`, a smaller one that reads no mark
//! (`experiments/sampler_student.py`). Its lines only propose, so the
//! joined layouts are always drawn again by `net`'s whole weight, with the
//! mark or without (`hands::reweigh_by`; `reweigh=0` keeps the smaller
//! network's own weights, a stand-in).
//! `seat_pair` (run and carry, in place of `seat_net`): the lines are priced by
//! a network in two parts (`mahjong_search::pair`, written by
//! `experiments/two_tower.py --export`; plan 2026-11-16 Task 83). Its public
//! part runs once for a seen choice and its small hand part for every guessed
//! hand; `net` still plays every move. A file then says `"seat_pair": true`
//! (`run`: in each half), and the run's last line counts the guessed hands
//! priced and the public part's runs. For a pair split by suit (plan Task 84)
//! each thread keeps the hand part's work on single suits, and the last line
//! also counts how often a suit was worked.
//! `lean` (run and carry, with a `seat_pair` split by suit whose hand part
//! reads the raw planes only; plan Task 91): at 1 a guessed hand is priced
//! without its input row (`Model::with_lean`), and at 2 its legal moves also
//! come straight from its tile counts where that is safe. The hands are the
//! same, bit for bit; only the work is less. Another pair prices the plain way.
//! `run` makes the key. For each position and each of `halves` halves it draws
//! every other seat's hands (`islands` runs of a population of `n`, each run
//! counted by the whole weight it found), joins one hand of each seat as often
//! as the three lie together, and plays every legal move to the end on
//! `layouts` such layouts. A seat with `list_max` concealed tiles or fewer is
//! not sampled: its hands are few, so every one is listed and counted by its
//! whole weight (`Seat::listed`, `fills` stories a hand), unless that sum would
//! visit more than `list_cap` states (counted first, with no network call:
//! `Seat::exact_size`). Without the drawn-tile mark a seat down to one tile
//! can need millions; it is sampled like the others then (`listed` in a seat's
//! report: `states`, and `over` when past the cap). The real wall is
//! read for the player's own tiles and the public story only: the hidden part
//! is replaced by a layout made from public facts before any sampling.
//! `checks` layouts a half are weighed again by `Record::replay`; a position
//! that fails is written as `err-*.json`. A half holds, per layout, `points`
//! (every legal move's result), `logw` (the layout's log weight) and `hands`
//! (the three other hands as `shared/layout_file.rs` reads them, so that a
//! review's own reading can be made on the key's layouts: `evgrid` and
//! `evdanger` with `layouts_dir`). `old` names earlier key folders
//! whose files state the app's own answers (`stated`); they are copied, since
//! they are no part of the truth. Positions the scorer leaves out (a win is
//! legal, one move) are not made.
//!
//! `diff` compares every factor of such layouts with `Record::replay`.
//! `rank` and `pop truth=1` are tests for positions outside every key: they
//! read the real hands on purpose, to see where those fall among the layouts
//! (`rank` samples every seat unless told otherwise: it tests the sampling).
//! `exact` lists every hand of a seat with `max_size` concealed tiles or fewer
//! and compares the population with the list (a seat whose list would visit
//! more than `list_cap` states is only counted: `over`). It also states where the real
//! hand falls in the list (read on purpose: a fair list gives the real hand
//! its own chance, which tests the weights themselves); `weigh=0` states only
//! that, without weighing the list. `probe` measures how many tries one fair
//! hand costs without a population.
//!
//! `walk` is the old key's method made to start from the public facts: the walk
//! over whole walls of `evcheck run` (`burn` swaps, then `thin` swaps and a
//! reshuffle of the undrawn tiles before each layout), each half from its own
//! layout that reads no hidden tile of the real deal. Its files have the shape
//! of `run`'s. It is no answer key: it shows what the old method states when it
//! cannot start at the real hands.
//!
//! `carry` is an experiment for the review, not a key: the hands a phone
//! could afford. It follows the position's player through its earlier choices
//! in the same hand. At the first, each other seat gets a population of `n`;
//! at each later one the seat's lines are brought up to date (`Seat::carry`:
//! the new choices priced, and after a fresh draw `creplace`, `cretime` and
//! `cswap` tries a line in `1 + clast` rounds), with a new population only
//! where every line died. A file holds the joined `hands` at the position
//! itself, what each earlier choice cost and how its lines fared (`cuts`), and
//! the network calls of the whole hand so far (`calls`). `play=1` also plays
//! every legal move to the end on each joined layout as `run` does: the halves
//! then hold `points`, and the file `legal` and `model_logp`, a file in `run`'s
//! shape. `seat_net` names the network that prices the lines in place of `net`,
//! which then only plays; `carry` weighs no layout again, so the lines' own
//! weights stand (as `run` with `reweigh=0`). `adapt=1` prices every kind a
//! seat may have drawn and kept before the step draws one (`Seat::adapt`); the
//! file then says `"adapt": true`, and without it a file is the same bit for
//! bit. `cut_tables` names the hand model's tables at the hand's decisions
//! (plan Task 93): `experiments/hand_model.py tables` on the decisions that
//! `cuts` lists, each under `id * 100000 +` the actions played before it. With
//! `table_start=1` a seat's new lines start from the table, and with
//! `table_offers=1` a carried step's tries offer tiles by it. A decision
//! without a table keeps the plain guide, and a half counts both
//! (`table_cuts`, `no_table_cuts`). `cut_from=N` steps over the decisions with
//! fewer than N discards, so the lines start later; the position itself is
//! always read. A file states `table_offers`, `table_start` and `cut_from`
//! where they are given. With `marks=1` the lines are
//! exact, and `checks` layouts a half are compared with the replay. With
//! `marks=0` a line's factors are priced on the base layout's marks, as in
//! `run`; that goes for the seat's own marks too, which the smaller networks
//! still read. The lines are proposals then and no layout is compared.
//!
//! `cuts` lists the decisions `carry` steps through, one JSON line each: the
//! position's `id`, the player's `seat`, the actions played before the
//! decision (`upto`), its `discards`, whether the record can be cut there for
//! the same player (`ok`) and whether it is the position itself (`last`). It
//! writes no tile.
//!
//! `tables` is the guide's table file (`experiments/hand_model.py tables`); the
//! guide only seeds the hands, its pull is taken off again. One file a position
//! (`pos-00012.json`); written positions are skipped, so the same command
//! resumes.

use mahjong_evcheck::hands::{
    assemble, earlier_choices, fitting_pairs, join, ln_fact, replay_seat, resample, unseen_now,
    Base, Factors, Guide, HandDist, Kept, Line, Op, PopCfg, Seat,
};
use mahjong_evcheck::playout::{
    play_move, play_move_ahead, play_move_plan_with, Ahead, AheadRun, Later,
};
use mahjong_evcheck::positions::Position;
use mahjong_evcheck::walk::record_walk_from;
use mahjong_evcheck::{keyed, Model, Record, RecordTarget};
use mahjong_hk::{Action, Event, RuleSet, State};
use mahjong_search::{Mlp, PairNet};
use mahjong_tiles::{Tile, TileCounts, NUM_KINDS};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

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
    eprintln!("evkey: {msg}");
    std::process::exit(2);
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

/// The table file: position id to the three seats' count chances (the seat
/// after the player, across, before; 34 kinds; counts 0 to 4).
type Tables = HashMap<usize, Vec<[[f64; 5]; NUM_KINDS]>>;

fn load_tables(path: &str) -> Tables {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let mut out = Tables::new();
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(l).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
        let id = v["id"]
            .as_u64()
            .unwrap_or_else(|| fail("a table line without id")) as usize;
        let p = v["p"]
            .as_array()
            .unwrap_or_else(|| fail("a table line without p"));
        if p.len() != 3 * NUM_KINDS * 5 {
            fail("a table line of the wrong length");
        }
        let mut seats = vec![[[0.0; 5]; NUM_KINDS]; 3];
        for (i, x) in p.iter().enumerate() {
            seats[i / (NUM_KINDS * 5)][(i / 5) % NUM_KINDS][i % 5] = x.as_f64().unwrap_or(0.0);
        }
        out.insert(id, seats);
    }
    out
}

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

fn log_sum_exp(x: &[f64]) -> f64 {
    let top = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return top;
    }
    top + x.iter().map(|v| (v - top).exp()).sum::<f64>().ln()
}

/// The effective number of draws behind log weights `lw`.
fn ess(lw: &[f64]) -> f64 {
    if lw.is_empty() {
        return 0.0;
    }
    let a = log_sum_exp(lw);
    let b = log_sum_exp(&lw.iter().map(|v| 2.0 * v).collect::<Vec<_>>());
    (2.0 * a - b).exp()
}

/// The proposal of final hands: the table's distribution mixed with the prior.
struct Proposal {
    table: Option<HandDist>,
    prior: HandDist,
    eps: f64,
}

impl Proposal {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> (TileCounts, f64) {
        let Some(table) = &self.table else {
            return self.prior.sample(rng);
        };
        let h = if rng.gen::<f64>() < self.eps {
            self.prior.sample(rng).0
        } else {
            table.sample(rng).0
        };
        (h, self.log_q(&h))
    }
    fn log_q(&self, h: &TileCounts) -> f64 {
        match &self.table {
            None => self.prior.log_q(h),
            Some(t) => {
                let a = (1.0 - self.eps).ln() + t.log_q(h);
                let b = self.eps.ln() + self.prior.log_q(h);
                log_sum_exp(&[a, b])
            }
        }
    }
}

/// The base layout with `seat`'s tiles of `line` written in and the undrawn
/// wall changed so that every tile is still there once. `None` if the undrawn
/// wall of the base layout does not hold the tiles the line needs.
fn swap_in<R: Rng + ?Sized>(
    rec: &Record,
    base: &Base,
    seat: &Seat,
    line: &Line,
    rng: &mut R,
) -> Option<Vec<Tile>> {
    let mut wall = base.wall.clone();
    let mut spots: Vec<usize> = base.deal[seat.seat].clone();
    spots.extend(line.draws.iter().map(|d| d.0));
    let mut diff = [0i32; NUM_KINDS];
    for &q in &spots {
        diff[wall[q].index() as usize] -= 1;
    }
    seat.write(line, &mut wall, rng);
    for &q in &spots {
        diff[wall[q].index() as usize] += 1;
    }
    let mut lacking: Vec<Tile> = Vec::new();
    for (k, d) in diff.iter().enumerate() {
        for _ in 0..(-d).max(0) {
            lacking.push(Tile::from_index(k as u8));
        }
    }
    for (k, d) in diff.iter().enumerate() {
        for _ in 0..(*d).max(0) {
            let t = Tile::from_index(k as u8);
            let q = rec.undrawn.iter().copied().find(|&q| wall[q] == t)?;
            wall[q] = lacking.pop()?;
        }
    }
    Some(wall)
}

struct Cfg {
    n: usize,
    eps: f64,
    checks: usize,
    seed: u64,
    spread: usize,
}

fn probe_position(p: &Position, model: &Model, tables: Option<&Tables>, cfg: &Cfg) -> Value {
    let rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, 0, 5));
    let base = match Base::new(&rec, &mut rng) {
        Ok(b) => b,
        Err(e) => return json!({ "id": p.id, "discards": p.discards, "error": e }),
    };
    let obs = rec.observer;
    let unseen = unseen_now(&rec);
    let mut seats = Vec::new();
    for rel in 1..4usize {
        let s = (obs + rel) % 4;
        let size = base.size[s];
        let Some(prior) = HandDist::prior(&unseen, size) else {
            seats.push(json!({ "seat": s, "error": "no prior" }));
            continue;
        };
        let table = tables
            .and_then(|t| t.get(&p.id))
            .and_then(|t| HandDist::new(&t[rel - 1], &unseen, size));
        let prop = Proposal {
            table,
            prior,
            eps: cfg.eps,
        };
        let mut seat = Seat::new(&rec, model, &base, s);
        let t0 = Instant::now();
        let mut lws: Vec<f64> = Vec::new();
        let mut targets: Vec<f64> = Vec::new();
        let mut likes: Vec<f64> = Vec::new();
        let mut kept: Vec<Line> = Vec::new();
        let mut best_like = f64::NEG_INFINITY;
        let mut best_lw = f64::NEG_INFINITY;
        for _ in 0..cfg.n {
            let (h, logq) = prop.sample(&mut rng);
            let floor = best_like - 40.0;
            let Some(line) = seat.backward(&h, floor, &mut rng) else {
                continue;
            };
            let mut pool = 0.0;
            for k in 0..NUM_KINDS {
                pool -= ln_fact((unseen.0[k] - h.0[k]) as usize);
            }
            let target = line.log_like + line.log_mult - line.log_prop + pool;
            let lw = target - logq;
            best_like = best_like.max(line.log_like);
            if lw > best_lw - 12.0 && kept.len() < 4000 {
                kept.push(line.clone());
            }
            best_lw = best_lw.max(lw);
            lws.push(lw);
            targets.push(target);
            likes.push(line.log_like);
        }
        let seconds = t0.elapsed().as_secs_f64();
        let stats = seat.stats;
        let total = log_sum_exp(&lws);
        let e = ess(&lws);
        let max_share = lws.iter().map(|v| (v - total).exp()).fold(0.0f64, f64::max);
        // Entropy of the seat's final hand given the play, from the weights:
        // ln Z - E[ln target], Z the mean weight over all n draws.
        let entropy = if lws.is_empty() {
            f64::NAN
        } else {
            let ln_z = total - (cfg.n as f64).ln();
            let mean_t: f64 = lws
                .iter()
                .zip(&targets)
                .map(|(lw, t)| (lw - total).exp() * t)
                .sum();
            ln_z - mean_t
        };
        let mean_like: f64 = lws
            .iter()
            .zip(&likes)
            .map(|(lw, l)| (lw - total).exp() * l)
            .sum();

        // The factors against the replay's, on the first lines kept.
        let (mut ok, mut bad, mut skipped) = (0usize, 0usize, 0usize);
        let mut worst = 0.0f64;
        for line in kept.iter().take(cfg.checks) {
            match swap_in(&rec, &base, &seat, line, &mut rng) {
                None => skipped += 1,
                Some(wall) => match replay_seat(&rec, model, &wall, s) {
                    Some(v) if (v - line.log_like).abs() < 1e-6 => ok += 1,
                    Some(v) => {
                        bad += 1;
                        worst = worst.max((v - line.log_like).abs());
                    }
                    None => {
                        bad += 1;
                        worst = f64::INFINITY;
                    }
                },
            }
        }

        // How much the choice of draws moves the weight of one final hand.
        let mut order: Vec<usize> = (0..lws.len()).collect();
        order.sort_by(|&a, &b| lws[b].partial_cmp(&lws[a]).expect("finite"));
        let mut spread = Vec::new();
        let mut seen_hands: Vec<TileCounts> = Vec::new();
        for line in kept.iter() {
            if seen_hands.len() >= 4 || cfg.spread == 0 {
                break;
            }
            if seen_hands.contains(&line.hand) {
                continue;
            }
            seen_hands.push(line.hand);
            let mut v = Vec::new();
            for _ in 0..cfg.spread {
                if let Some(l) = seat.backward(&line.hand, f64::NEG_INFINITY, &mut rng) {
                    v.push(l.log_like + l.log_mult - l.log_prop);
                }
            }
            if !v.is_empty() {
                let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                spread.push(json!({ "tries": cfg.spread, "ok": v.len(), "ess": ess(&v), "lo": lo, "hi": hi }));
            }
        }
        seats.push(json!({
            "seat": s, "size": size, "steps": base.scripts[s].len(),
            "table": prop.table.is_some(),
            "n": cfg.n, "valid": lws.len(), "ess": e, "max_share": max_share,
            "entropy": entropy, "mean_like": mean_like, "best_like": best_like,
            "evals": stats.evals, "hits": stats.hits, "fallbacks": stats.fallbacks,
            "seconds": seconds,
            "check_ok": ok, "check_bad": bad, "check_skipped": skipped, "check_worst": if worst.is_finite() { json!(worst) } else { json!("none") },
            "spread": spread,
            "top_lw": order.iter().take(8).map(|&i| ((lws[i] - total) * 100.0).round() / 100.0).collect::<Vec<_>>(),
        }));
    }
    json!({
        "id": p.id, "discards": p.discards, "call": p.call,
        "hidden_drawn": rec.hidden_drawn.len(), "undrawn": rec.undrawn.len(), "marks": rec.marks,
        "seats": seats,
    })
}

fn cmd_probe(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let model = Model::new(net);
    let mut positions = load_positions(&args.text("positions"));
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (step, offset) = (args.num("step", 1usize).max(1), args.num("offset", 0usize));
    let min_discards = args.num("min_discards", 0usize);
    positions.retain(|p| {
        p.id >= from && p.id < to && p.id % step == offset % step && p.discards >= min_discards
    });
    let tables = args.0.get("tables").map(|t| load_tables(t));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let cfg = Cfg {
        n: args.num("n", 2000usize),
        eps: args.num("eps", 0.2f64),
        checks: args.num("checks", 20usize),
        seed: args.num("seed", 1u64),
        spread: args.num("spread", 24usize),
    };
    let todo: Vec<&Position> = positions
        .iter()
        .filter(|p| !out.join(format!("pos-{:05}.json", p.id)).exists())
        .collect();
    let threads = args.threads();
    eprintln!(
        "probe: {} of {} positions to do; n {}, eps {}, {} threads",
        todo.len(),
        positions.len(),
        cfg.n,
        cfg.eps,
        threads
    );
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        let v = probe_position(p, &model, tables.as_ref(), &cfg);
        write_atomic(&out.join(format!("pos-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    });
}

/// How many times the layouts `run` joins and weighs by the replay before it
/// draws the ones it plays, when the records do not read the mark (`over=`).
static OVER: AtomicUsize = AtomicUsize::new(4);

/// Whether the records read how a discard was thrown (`marks=1`).
static MARKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The record of a position as the command line asked for it (`marks=`).
fn record_new(rules: RuleSet, wall: &[Tile], actions: &[Action]) -> Result<Record, String> {
    let rec = Record::new(rules, wall, actions)?;
    Ok(if MARKS.load(Ordering::Relaxed) {
        rec
    } else {
        rec.without_marks()
    })
}

/// The share of [`guide_of`]'s shaped parts in the guide (`shape=`; 0: none).
static SHAPE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The guide of [`Seat::population`] over hands of `size` tiles. Its first
/// part: the table's chances of each kind's count, mixed kind by kind with
/// the plain chances at `eps` (the plain chances alone with no table). The
/// other parts, `shape=` of the whole between them, lean the same chances
/// toward the hands a product of kinds seldom draws: pairs and sets, one suit
/// with honours (three parts), and one of each terminal and honour. They only
/// say where the first hands come from; the population's weights take their
/// pull off again.
fn guide_of(
    table: Option<&[[f64; 5]; NUM_KINDS]>,
    unseen: &TileCounts,
    size: usize,
    eps: f64,
) -> Option<Guide> {
    let total = unseen.total().max(1) as f64;
    let p = (size as f64 / total).clamp(1e-6, 1.0 - 1e-6);
    let mut t = [[0.0f64; 5]; NUM_KINDS];
    for k in 0..NUM_KINDS {
        let r = (unseen.0[k] as usize).min(4);
        // The plain chance of holding c of the r hidden copies.
        let mut plain = [0.0f64; 5];
        let mut choose = 1.0f64;
        for (c, x) in plain.iter_mut().enumerate().take(r + 1) {
            *x = choose * p.powi(c as i32) * (1.0 - p).powi((r - c) as i32);
            choose = choose * (r - c) as f64 / (c + 1) as f64;
        }
        let sum: f64 = table.map_or(0.0, |t| t[k].iter().take(r + 1).sum());
        for c in 0..=r {
            let model = match table {
                Some(t) if sum > 0.0 => t[k][c] / sum,
                _ => plain[c],
            };
            t[k][c] = (1.0 - eps) * model + eps * plain[c];
        }
    }
    let first = HandDist::new(&t, unseen, size)?;
    let shape = f64::from_bits(SHAPE.load(Ordering::Relaxed));
    let mut parts = vec![(1.0 - shape, first)];
    if shape > 0.0 {
        let lean = |f: &dyn Fn(usize) -> [f64; 5]| -> Option<HandDist> {
            let mut t2 = t;
            for (k, row) in t2.iter_mut().enumerate() {
                let m = f(k);
                for (x, y) in row.iter_mut().zip(m) {
                    *x *= y;
                }
            }
            HandDist::new(&t2, unseen, size)
        };
        let mut shaped: Vec<(f64, Option<HandDist>)> = Vec::new();
        // Pairs and sets.
        shaped.push((3.0, lean(&|_| [1.0, 0.15, 2.5, 6.0, 1.0])));
        // One suit and honours.
        for suit in 0..3usize {
            shaped.push((
                1.0,
                lean(&|k| {
                    if k >= 27 || k / 9 == suit {
                        [1.0, 1.5, 1.5, 1.5, 1.0]
                    } else {
                        [1.0, 0.05, 0.01, 0.001, 0.0001]
                    }
                }),
            ));
        }
        // One of each terminal and honour.
        if size >= 13 {
            shaped.push((
                1.0,
                lean(&|k| {
                    if Tile::from_index(k as u8).is_terminal_or_honour() {
                        [0.3, 3.0, 1.5, 0.2, 0.05]
                    } else {
                        [1.0, 0.05, 0.01, 0.001, 0.0001]
                    }
                }),
            ));
        }
        let sum: f64 = shaped.iter().filter(|s| s.1.is_some()).map(|s| s.0).sum();
        for (w, d) in shaped {
            if let Some(d) = d {
                parts.push((shape * w / sum, d));
            }
        }
    }
    Guide::new(parts)
}

fn overlap(a: &TileCounts, b: &TileCounts) -> f64 {
    (0..NUM_KINDS).map(|k| a.0[k].min(b.0[k]) as f64).sum()
}

struct PopArgs {
    pop: PopCfg,
    eps: f64,
    runs: usize,
    seed: u64,
    truth: bool,
}

fn pop_position(p: &Position, model: &Model, tables: Option<&Tables>, cfg: &PopArgs) -> Value {
    let rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, 0, 7));
    let base = match Base::new(&rec, &mut rng) {
        Ok(b) => b,
        Err(e) => return json!({ "id": p.id, "discards": p.discards, "error": e }),
    };
    let obs = rec.observer;
    let unseen = unseen_now(&rec);
    let mut seats = Vec::new();
    for rel in 1..4usize {
        let s = (obs + rel) % 4;
        let size = base.size[s];
        let table = tables.and_then(|t| t.get(&p.id)).map(|t| &t[rel - 1]);
        let Some(guide) = guide_of(table, &unseen, size, cfg.eps) else {
            seats.push(json!({ "seat": s, "error": "no guide" }));
            continue;
        };
        let mut runs: Vec<Value> = Vec::new();
        let mut hands: Vec<Vec<TileCounts>> = Vec::new();
        for r in 0..cfg.runs {
            // A new sampler each run: nothing is shared but the base layout.
            let mut seat = Seat::new(&rec, model, &base, s);
            let mut rng =
                ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, s as u64, 100 + r as u64));
            let t0 = Instant::now();
            let got = seat.population(&guide, &unseen, &cfg.pop, &mut rng);
            let seconds = t0.elapsed().as_secs_f64();
            let st = seat.stats;
            match got {
                None => {
                    runs.push(json!({ "error": "every hand died", "seconds": seconds, "evals": st.evals }));
                    hands.push(Vec::new());
                }
                Some((lines, ps)) => {
                    let n = lines.len() as f64;
                    let mean_like = lines.iter().map(|l| l.log_like).sum::<f64>() / n;
                    let mut counts = [0.0f64; NUM_KINDS];
                    for l in &lines {
                        for k in 0..NUM_KINDS {
                            counts[k] += l.hand.0[k] as f64 / n;
                        }
                    }
                    // The factors against the trusted replay, on a few lines.
                    let (mut ok, mut bad, mut skipped, mut worst) =
                        (0usize, 0usize, 0usize, 0.0f64);
                    for l in lines.iter().step_by((lines.len() / 4).max(1)).take(4) {
                        match swap_in(&rec, &base, &seat, l, &mut rng) {
                            None => skipped += 1,
                            Some(wall) => match replay_seat(&rec, model, &wall, s) {
                                None => bad += 1,
                                Some(v) => {
                                    let d = (v - l.log_like).abs();
                                    worst = worst.max(d);
                                    if d < 1e-6 {
                                        ok += 1
                                    } else {
                                        bad += 1
                                    }
                                }
                            },
                        }
                    }
                    runs.push(json!({
                        "seconds": seconds, "evals": st.evals, "hits": st.hits,
                        "stages": ps.stages, "resamples": ps.resamples, "min_ess": ps.min_ess,
                        "temper": ps.temper, "forced": ps.forced, "log_z": ps.log_z,
                        "rep_tried": ps.rep_tried, "rep_ok": ps.rep_ok,
                        "time_tried": ps.time_tried, "time_ok": ps.time_ok,
                        "swap_tried": ps.swap_tried, "swap_ok": ps.swap_ok,
                        "distinct": ps.distinct, "mean_like": mean_like,
                        "counts": counts.to_vec(),
                        "check_ok": ok, "check_bad": bad, "check_skipped": skipped, "check_worst": worst,
                    }));
                    hands.push(lines.iter().map(|l| l.hand).collect());
                }
            }
        }
        // How alike two hands are: inside a run, and across two runs.
        let pair = |a: &[TileCounts], b: &[TileCounts], same: bool| -> f64 {
            let (mut sum, mut n) = (0.0, 0.0);
            for (i, x) in a.iter().enumerate() {
                for (j, y) in b.iter().enumerate() {
                    if same && j <= i {
                        continue;
                    }
                    sum += overlap(x, y);
                    n += 1.0;
                }
            }
            if n > 0.0 {
                sum / n
            } else {
                f64::NAN
            }
        };
        let within = hands.first().map_or(f64::NAN, |h| pair(h, h, true));
        let cross = if hands.len() > 1 {
            pair(&hands[0], &hands[1], false)
        } else {
            f64::NAN
        };
        let mut seat_json = json!({
            "seat": s, "size": size, "table": table.is_some(),
            "runs": runs, "within": within, "cross": cross,
        });
        if cfg.truth {
            // A diagnostic for positions that are not part of any answer key:
            // the real hand against the population.
            let real = *rec.state.hand(s);
            let all: Vec<TileCounts> = hands.iter().flatten().copied().collect();
            let to_real = if all.is_empty() {
                f64::NAN
            } else {
                all.iter().map(|h| overlap(h, &real)).sum::<f64>() / all.len() as f64
            };
            let real_like = replay_seat(&rec, model, &rec.wall, s);
            seat_json["real_overlap"] = json!(to_real);
            seat_json["real_like"] = json!(real_like);
            seat_json["real_found"] = json!(all.iter().filter(|h| **h == real).count());
            seat_json["real_guide"] = json!(guide.log_q(&real));
        }
        seats.push(seat_json);
    }
    json!({
        "id": p.id, "discards": p.discards, "call": p.call,
        "hidden_drawn": rec.hidden_drawn.len(), "undrawn": rec.undrawn.len(), "marks": rec.marks,
        "seats": seats,
    })
}

fn cmd_pop(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let model = Model::new(net);
    let mut positions = load_positions(&args.text("positions"));
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (step, offset) = (args.num("step", 1usize).max(1), args.num("offset", 0usize));
    let (min_discards, max_discards) = (
        args.num("min_discards", 0usize),
        args.num("max_discards", usize::MAX),
    );
    positions.retain(|p| {
        p.id >= from
            && p.id < to
            && p.id % step == offset % step
            && p.discards >= min_discards
            && p.discards <= max_discards
    });
    let tables = args.0.get("tables").map(|t| load_tables(t));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let cfg = PopArgs {
        pop: PopCfg {
            n: args.num("n", 256usize),
            replace: args.num("replace", 8usize),
            retime: args.num("retime", 4usize),
            ess: args.num("ess", 0.5f64),
            last: args.num("last", 2usize),
            steps: args.num("steps", 60usize),
            swap: args.num("swap", 4usize),
        },
        eps: args.num("eps", 0.2f64),
        runs: args.num("runs", 2usize),
        seed: args.num("seed", 1u64),
        truth: args.num("truth", 0usize) == 1,
    };
    let todo: Vec<&Position> = positions
        .iter()
        .filter(|p| !out.join(format!("pos-{:05}.json", p.id)).exists())
        .collect();
    let threads = args.threads();
    eprintln!(
        "pop: {} of {} positions to do; {:?}, eps {}, {} runs, {} threads",
        todo.len(),
        positions.len(),
        cfg.pop,
        cfg.eps,
        cfg.runs,
        threads
    );
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        let v = pop_position(p, &model, tables.as_ref(), &cfg);
        write_atomic(&out.join(format!("pos-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    });
}

// ----- run: the answer key --------------------------------------------------------

struct RunArgs {
    pop: PopCfg,
    eps: f64,
    seed: u64,
    halves: usize,
    layouts: usize,
    islands: usize,
    checks: usize,
    /// A seat with this many concealed tiles or fewer is listed, not sampled.
    list_max: usize,
    /// ... unless its exact sums would visit more states than this.
    list_cap: usize,
    /// The stories written for each hand of a listed seat.
    fills: usize,
    old: Vec<PathBuf>,
    /// Where no three lines fit together: this many pairs of two seats' lines
    /// drawn, the third seat drawn again for each ([`rescue`]); 0: none, the
    /// position fails as before. A review's stand-in, not the answer key's.
    rescue: usize,
    /// The lines of each of those runs.
    rescue_n: usize,
    /// The rescue in place of the join even where triples fit (a check).
    rescue_always: bool,
    /// The rescue also where the join's effective number of triples is under
    /// this (small populations late in a hand often join on one or two
    /// triples); 0: only where no triple fits.
    rescue_below: f64,
    /// Which seat the rescue draws again.
    rescue_seat: RescueSeat,
    /// Each seat's own lines (hand and log weight) in its report, for a
    /// check of the seats' draws against the joined layouts.
    seat_lines: bool,
    /// Without the mark: the joined layouts drawn again by the replay's whole
    /// weight ([`mahjong_evcheck::hands::reweigh`]). Off: the lines' own
    /// weights stand (a phone-sized stand-in; the key keeps it on).
    reweigh: bool,
    /// Each layout played out for every legal move. Off: hands only (for
    /// samplers whose hands other tools read).
    play: bool,
    /// How many factors a line of a seat's sampler puts through the network
    /// at once (`Seat::look`; the same hands and weights, bit for bit); 1: one
    /// at a time. 8 was the fastest of 1, 4, 8, 16 and 32 (x1.68 against 1).
    look: usize,
    /// The network the seats' samplers price their lines with (`seat_net=`),
    /// when not the key's own: then the lines only propose and the joined
    /// layouts are always drawn again by the key's network (`reweigh`).
    seat_model: Option<Model>,
    /// A hand model's draws (`guide_draws=<dir>`, files as `cmd=weigh` reads
    /// them) that the seats' guides are made from in place of the tables
    /// ([`draws_guide`]); the samplers then start from them.
    guide_draws: Option<PathBuf>,
    /// The share of such a guide on the draws themselves, each different
    /// hand a part of its own (`guide_point=`); the rest is their counts
    /// kind by kind.
    guide_point: f64,
    /// How far a draw's own part strays from its hand, kind by kind
    /// (`guide_eps=`: the share of the plain chance in each kind's counts).
    guide_eps: f64,
}

/// The seats' own pricer, if one is given: a smaller network (`seat_net=`),
/// or a network in two parts (`seat_pair=`) beside `model`, which still plays.
fn seat_model(args: &Args, model: &Model) -> Option<Model> {
    let (net, pair) = (args.0.get("seat_net"), args.0.get("seat_pair"));
    if net.is_some() && pair.is_some() {
        fail("seat_net and seat_pair both price the lines: give one of them");
    }
    if let Some(p) = pair {
        let pair = PairNet::load(p).unwrap_or_else(|e| fail(&format!("seat pair: {e}")));
        let lean = args.num("lean", 0u8);
        if lean > 2 {
            fail("lean= is 0, 1 or 2");
        }
        return Some(model.with_pair(pair).with_lean(lean));
    }
    net.map(|p| {
        let net = Mlp::load(p).unwrap_or_else(|e| fail(&format!("seat network: {e}")));
        Model::new(Arc::new(net))
    })
}

/// Whether the seats price with a network in two parts (`seat_pair=`).
fn pairs(seat: Option<&Model>) -> bool {
    seat.is_some_and(|m| m.pair_counts().is_some())
}

/// The last line of a run whose seats priced with a network in two parts.
fn pair_line(seat: Option<&Model>) {
    if let Some((hands, publics)) = seat.and_then(Model::pair_counts) {
        let suits = match seat.and_then(Model::pair_suit_runs) {
            Some(n) => format!(", {n} runs of a suit's work"),
            None => String::new(),
        };
        eprintln!("pair: {hands} guessed hands priced, {publics} runs of the public part{suits}");
    }
}

/// What an earlier answer key's file states that is no part of the truth: the
/// app's own answers on the position. `None` if no folder holds the position
/// with the same legal moves.
fn old_stated(old: &[PathBuf], id: usize, legal: &[u16]) -> Option<Value> {
    for dir in old {
        let f = dir.join(format!("pos-{id:05}.json"));
        let Ok(text) = std::fs::read_to_string(&f) else {
            continue;
        };
        let v: Value = serde_json::from_str(&text).ok()?;
        let same = v["legal"].as_array().is_some_and(|a| {
            a.len() == legal.len()
                && a.iter()
                    .zip(legal)
                    .all(|(x, &y)| x.as_u64() == Some(y as u64))
        });
        if !same {
            return None;
        }
        return Some(json!({
            "stated": v["stated"], "hint_same_as_all": v["hint_same_as_all"],
            "net_top3": v["net_top3"], "net_value": v["net_value"],
            "seconds": v["seconds"]["stated"],
        }));
    }
    None
}

/// One seat's table of the table file.
type SeatTable = [[f64; 5]; NUM_KINDS];

/// One half's hands of the three other seats, on one base layout.
struct Sampled<'a> {
    /// The samplers, in the order of play after the observer.
    seats: [Seat<'a>; 3],
    /// Each seat's lines: those of all its runs.
    pops: [Vec<Line>; 3],
    /// Each line's log weight: that of its run, or in a listed seat its share
    /// of its hand's whole weight.
    lws: [Vec<f64>; 3],
    /// Whether each seat's hands are the whole list and not draws.
    listed: [bool; 3],
    /// What to report of each seat.
    report: Vec<Value>,
}

/// The plain chance of holding each count of a kind's `r` hidden copies, for
/// a hand of `size` of the `total` hidden tiles.
fn plain_counts(r: usize, size: usize, total: usize) -> [f64; 5] {
    let p = (size as f64 / total.max(1) as f64).clamp(1e-6, 1.0 - 1e-6);
    let mut plain = [0.0f64; 5];
    let mut choose = 1.0f64;
    for (c, x) in plain.iter_mut().enumerate().take(r.min(4) + 1) {
        *x = choose * p.powi(c as i32) * (1.0 - p).powi((r - c) as i32);
        choose = choose * (r - c) as f64 / (c + 1) as f64;
    }
    plain
}

/// A seat's guide from a hand model's draws (`guide_draws=`). The first part
/// is the draws' counts kind by kind, each kind mixed with the plain chances
/// at `cfg.eps` as [`guide_of`] does a table's (the samplers' moves step by the
/// first part); `cfg.guide_point` of the whole is spread over the different
/// hands drawn, by how often each was drawn, each a part that holds that hand
/// but for the plain chance at `cfg.guide_eps` in every kind. Draws of
/// another size are left out; `None` if none is left. The draws read no
/// hidden tile (`experiments/hand_model.py` draws from public facts).
fn draws_guide(
    drawn: &[[TileCounts; 3]],
    rel: usize,
    unseen: &TileCounts,
    size: usize,
    cfg: &RunArgs,
) -> Option<Guide> {
    let total = unseen.total();
    let mut counts = [[0.0f64; 5]; NUM_KINDS];
    let mut seen: HashMap<[u8; NUM_KINDS], usize> = HashMap::new();
    let mut order: Vec<[u8; NUM_KINDS]> = Vec::new();
    for d in drawn {
        let h = &d[rel];
        if h.total() != size || (0..NUM_KINDS).any(|k| h.0[k] > unseen.0[k]) {
            continue;
        }
        for (k, row) in counts.iter_mut().enumerate() {
            row[h.0[k] as usize] += 1.0;
        }
        let n = seen.entry(h.0).or_insert(0);
        if *n == 0 {
            order.push(h.0);
        }
        *n += 1;
    }
    if order.is_empty() {
        return None;
    }
    let mix = |pick: &dyn Fn(usize, usize) -> f64, eps: f64| -> Option<HandDist> {
        let mut t = [[0.0f64; 5]; NUM_KINDS];
        for (k, row) in t.iter_mut().enumerate() {
            let r = (unseen.0[k] as usize).min(4);
            let plain = plain_counts(r, size, total);
            for (c, x) in row.iter_mut().enumerate().take(r + 1) {
                *x = (1.0 - eps) * pick(k, c) + eps * plain[c];
            }
        }
        HandDist::new(&t, unseen, size)
    };
    let n: f64 = seen.values().sum::<usize>() as f64;
    let first = mix(&|k, c| counts[k][c] / n, cfg.eps)?;
    let mut parts = vec![(1.0 - cfg.guide_point, first)];
    if cfg.guide_point > 0.0 {
        for h in &order {
            let own = |k: usize, c: usize| f64::from(u8::from(h[k] as usize == c));
            if let Some(d) = mix(&own, cfg.guide_eps) {
                parts.push((cfg.guide_point * seen[h] as f64 / n, d));
            }
        }
    }
    Guide::new(parts)
}

/// The three other seats' hands for one half: `cfg.islands` runs of each
/// seat's population on `base`. A few runs apart, each counted by the whole
/// weight it found: where a seat's hands fall into kinds far apart, one run
/// can settle on one kind, and the weights say how much each is worth. A seat
/// with `cfg.list_max` concealed tiles or fewer is listed in full instead
/// ([`Seat::listed`]).
fn sample_seats<'a>(
    id: usize,
    rec: &'a Record,
    model: &'a Model,
    base: &'a Base,
    table: Option<&[SeatTable]>,
    cfg: &'a RunArgs,
    half: usize,
) -> Result<Sampled<'a>, String> {
    let obs = rec.observer;
    let unseen = unseen_now(rec);
    let mut seats: Vec<Seat<'a>> = Vec::with_capacity(3);
    let mut pops: Vec<Vec<Line>> = Vec::with_capacity(3);
    let mut lws: Vec<Vec<f64>> = Vec::with_capacity(3);
    let mut listed: Vec<bool> = Vec::with_capacity(3);
    let mut report = Vec::with_capacity(3);
    let drawn: Option<Vec<[TileCounts; 3]>> = cfg
        .guide_draws
        .as_ref()
        .and_then(|d| load_layouts(d, id))
        .map(|l| l.iter().filter_map(|x| hands_of(x)).collect());
    for rel in 1..4usize {
        let s = (obs + rel) % 4;
        let guide = match &drawn {
            Some(d) => draws_guide(d, rel - 1, &unseen, base.size[s], cfg),
            None => guide_of(table.map(|t| &t[rel - 1]), &unseen, base.size[s], cfg.eps),
        };
        let Some(guide) = guide else {
            return Err(format!("half {half} seat {s}: no guide"));
        };
        let ts = Instant::now();
        let mut seat = Seat::new(rec, cfg.seat_model.as_ref().unwrap_or(model), base, s);
        seat.look = cfg.look;
        seat.list_cap = cfg.list_cap;
        let mut lines: Vec<Line> = Vec::new();
        let mut lw: Vec<f64> = Vec::new();
        let mut runs = Vec::with_capacity(cfg.islands);
        // Few hands (one concealed tile): every one of them, by its whole
        // weight, and no runs.
        let mut list = Value::Null;
        if base.size[s] <= cfg.list_max {
            let mut r2 =
                ChaCha8Rng::seed_from_u64(keyed(cfg.seed, id as u64, (half * 4 + s) as u64, 299));
            let hands = all_hands(&unseen, base.size[s]);
            let tries = 64 * cfg.fills.max(1);
            match seat.listed(&hands, &unseen, cfg.fills, tries, &mut r2) {
                Some((ls, ws)) => {
                    let possible: std::collections::HashSet<[u8; NUM_KINDS]> =
                        ls.iter().map(|l| l.hand.0).collect();
                    list = json!({
                        "hands": hands.len(), "possible": possible.len(), "lines": ls.len(),
                        "states": seat.stats.exact_states,
                    });
                    lines = ls;
                    lw = ws;
                }
                // A hand found no story, or the sums would visit too many
                // states: the seat is sampled like the others.
                None => {
                    list = json!({
                        "hands": hands.len(), "failed": true,
                        "states": seat.stats.exact_states, "over": seat.stats.exact_over,
                    })
                }
            }
        }
        let is_listed = !lines.is_empty();
        let islands = if is_listed { 0 } else { cfg.islands };
        for r in 0..islands {
            let mut r2 = ChaCha8Rng::seed_from_u64(keyed(
                cfg.seed,
                id as u64,
                (half * 4 + s) as u64,
                300 + r as u64,
            ));
            match seat.population(&guide, &unseen, &cfg.pop, &mut r2) {
                Some((ls, ps)) => {
                    let n = ls.len() as f64;
                    runs.push(json!({
                        "log_z": ps.log_z, "stages": ps.stages, "resamples": ps.resamples,
                        "min_ess": ps.min_ess, "temper": ps.temper, "forced": ps.forced,
                        "rep_tried": ps.rep_tried, "rep_ok": ps.rep_ok,
                        "time_tried": ps.time_tried, "time_ok": ps.time_ok,
                        "swap_tried": ps.swap_tried, "swap_ok": ps.swap_ok,
                        "distinct": ps.distinct,
                        "mean_like": ls.iter().map(|l| l.log_like).sum::<f64>() / n,
                    }));
                    lw.extend(std::iter::repeat_n(ps.log_z - n.ln(), ls.len()));
                    lines.extend(ls);
                }
                // Every hand died: the run found no weight at all.
                None => runs.push(json!({ "dead": true })),
            }
        }
        if lines.is_empty() {
            return Err(format!(
                "half {half} seat {s}: every hand died in {} runs",
                cfg.islands
            ));
        }
        report.push(json!({
            "seat": s, "size": base.size[s], "table": table.is_some(),
            "seconds": ts.elapsed().as_secs_f64(), "evals": seat.stats.evals,
            "fallbacks": seat.stats.fallbacks, "unmarked": seat.stats.unmarked,
            "runs": runs, "lines_eff": ess(&lw), "listed": list,
        }));
        if cfg.seat_lines && !is_listed {
            if let Some(r) = report.last_mut() {
                let own: Vec<Value> = lines
                    .iter()
                    .zip(&lw)
                    .map(|(l, w)| {
                        let h: String = l.hand.0.iter().map(|&c| char::from(b'0' + c)).collect();
                        json!([h, w])
                    })
                    .collect();
                r["lines"] = Value::Array(own);
            }
        }
        seats.push(seat);
        pops.push(lines);
        lws.push(lw);
        listed.push(is_listed);
    }
    let three = || "three seats".to_string();
    Ok(Sampled {
        seats: seats.try_into().map_err(|_| three())?,
        pops: pops.try_into().map_err(|_| three())?,
        lws: lws.try_into().map_err(|_| three())?,
        listed: listed.try_into().map_err(|_| three())?,
        report,
    })
}

/// The three other seats' concealed hands of one layout as 102 digits: the
/// seat after the observer, the one across and the one before; for each, the
/// count of each of the 34 tile kinds. `evgrid` and `evdanger` read such
/// layouts with `layouts_dir` (`shared/layout_file.rs`).
fn hand_digits(lines: [&Line; 3]) -> String {
    lines
        .iter()
        .flat_map(|l| l.hand.0)
        .map(|c| char::from(b'0' + c))
        .collect()
}

/// Which seat [`rescue`] draws again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RescueSeat {
    /// The seat whose lines hold the most different hands (the first rescue).
    Most,
    /// The seat whose lines hold the fewest different hands.
    Fewest,
    /// Each seat in turn, the layouts drawn evenly from the three.
    All,
}

/// The groups of one seat's rescue: (pair of the other two seats' lines, log
/// weight, first of the seat's new lines, how many).
type Groups = Vec<([usize; 2], f64, usize, usize)>;

/// What [`rescue`] made of one half.
struct Rescued {
    /// The triples drawn: line indices into the seats' populations, a seat
    /// drawn again into its new population in `pops`.
    picks: Vec<[usize; 3]>,
    /// The new population of each seat drawn again (`None`: unchanged). One
    /// seat: the lines of every pair's run, one run after another. Every seat
    /// (`rescue_seat=all`): its old lines, then those.
    pops: [Option<Vec<Line>>; 3],
    /// The effective number of pairs behind the draw (summed over the seats
    /// drawn again).
    pairs_eff: f64,
    report: Value,
}

/// A stand-in for [`join`] where no three of the seats' lines fit together
/// (small populations late in a hand), or where few do (`rescue_below`). The
/// seat whose lines hold the most different hands (`rescue_seat`: or the
/// fewest, or each seat in turn) is drawn again: `cfg.rescue` pairs of the other two seats'
/// lines are drawn by how the pair lies together ([`fitting_pairs`]), and for each a
/// run of `cfg.rescue_n` lines of the seat from the tiles that pair leaves. A
/// pair then counts by its run's whole weight times the ways those tiles can
/// lie (and by how often it was drawn), which is what the three seats' draw
/// would give it, so the draw comes right as pairs and runs grow. If that
/// seat finds no pair or no hand, the next one is tried. A review's stand-in:
/// the answer key keeps the plain join.
#[allow(clippy::too_many_arguments)]
fn rescue(
    id: usize,
    rec: &Record,
    base: &Base,
    seats: &mut [Seat<'_>; 3],
    pops: &[Vec<Line>; 3],
    lws: &[Vec<f64>; 3],
    table: Option<&[SeatTable]>,
    cfg: &RunArgs,
    half: usize,
    count: usize,
    rng: &mut ChaCha8Rng,
) -> Option<Rescued> {
    let obs = rec.observer;
    let unseen = unseen_now(rec);
    let distinct = |p: &[Line]| {
        p.iter()
            .map(|l| l.hand.0)
            .collect::<std::collections::HashSet<_>>()
            .len()
    };
    let mut order = [0usize, 1, 2];
    order.sort_by_key(|&i| std::cmp::Reverse(distinct(&pops[i])));
    if cfg.rescue_seat == RescueSeat::Fewest {
        order.reverse();
    }
    let mut tried = Vec::new();
    // Every seat drawn again: (seat, its new lines, its groups).
    let mut found: Vec<(usize, Vec<Line>, Groups)> = Vec::new();
    for &x in &order {
        let (y, z) = match x {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let all = fitting_pairs(&unseen, [&pops[y], &pops[z]], [&lws[y], &lws[z]]);
        let d: Vec<f64> = all.iter().map(|q| q.1).collect();
        let Some((drawn, _)) = resample(&d, cfg.rescue, rng.gen()) else {
            tried.push(json!({ "seat": x, "pairs": 0 }));
            continue;
        };
        // Each pair drawn, with the times it was drawn.
        let mut times: Vec<(usize, usize)> = Vec::new();
        for &q in &drawn {
            match times.iter_mut().find(|t| t.0 == q) {
                Some(t) => t.1 += 1,
                None => times.push((q, 1)),
            }
        }
        let s = (obs + x + 1) % 4;
        let pop_cfg = PopCfg {
            n: cfg.rescue_n,
            ..cfg.pop
        };
        let evals0 = seats[x].stats.evals;
        let mut lines: Vec<Line> = Vec::new();
        // (pair, log weight, first line, lines)
        let mut groups: Groups = Vec::new();
        let mut runs = Vec::new();
        for (g, &(q, m)) in times.iter().enumerate() {
            let [iy, iz] = all[q].0;
            let mut left = unseen;
            for k in 0..NUM_KINDS {
                // `fitting_pairs` keeps only pairs that fit.
                left.0[k] -= pops[y][iy].hand.0[k] + pops[z][iz].hand.0[k];
            }
            // With a hand model's draws: those of this seat that fit the pair.
            let from_draws = cfg
                .guide_draws
                .as_ref()
                .and_then(|d| load_layouts(d, id))
                .map(|l| l.iter().filter_map(|t| hands_of(t)).collect::<Vec<_>>())
                .and_then(|d| draws_guide(&d, x, &left, base.size[s], cfg));
            let Some(guide) =
                from_draws.or_else(|| guide_of(table.map(|t| &t[x]), &left, base.size[s], cfg.eps))
            else {
                runs.push(json!({ "pair": [iy, iz], "times": m, "guide": false }));
                continue;
            };
            let mut r2 = ChaCha8Rng::seed_from_u64(keyed(
                cfg.seed,
                id as u64,
                (half * 4 + s) as u64,
                700 + g as u64,
            ));
            match seats[x].population(&guide, &left, &pop_cfg, &mut r2) {
                Some((ls, ps)) => {
                    let fit: Vec<Line> = ls
                        .into_iter()
                        .filter(|l| (0..NUM_KINDS).all(|k| l.hand.0[k] <= left.0[k]))
                        .collect();
                    // The ways the tiles the pair leaves can lie.
                    let ways: f64 = (0..NUM_KINDS)
                        .map(|k| ln_fact((left.0[k] as usize).min(4)))
                        .sum();
                    let lw = (m as f64).ln() + ps.log_z + ways;
                    runs.push(json!({
                        "pair": [iy, iz], "times": m, "log_z": ps.log_z, "ways": ways,
                        "lines": fit.len(), "distinct": ps.distinct,
                    }));
                    if fit.is_empty() {
                        continue;
                    }
                    groups.push(([iy, iz], lw, lines.len(), fit.len()));
                    lines.extend(fit);
                }
                None => runs.push(json!({ "pair": [iy, iz], "times": m, "dead": true })),
            }
        }
        let evals = seats[x].stats.evals - evals0;
        tried.push(json!({
            "seat": x, "pairs": all.len(), "drawn": times.len(), "runs": runs, "evals": evals,
        }));
        if cfg.rescue_seat == RescueSeat::All {
            if !groups.is_empty() {
                found.push((x, lines, groups));
            }
            continue;
        }
        let gw: Vec<f64> = groups.iter().map(|g| g.1).collect();
        let Some((gpick, geff)) = resample(&gw, count, rng.gen()) else {
            continue;
        };
        let picks = gpick
            .iter()
            .map(|&g| {
                let (pair, _, first, n) = groups[g];
                let mut t = [0usize; 3];
                t[x] = first + rng.gen_range(0..n);
                t[y] = pair[0];
                t[z] = pair[1];
                t
            })
            .collect();
        let mut new: [Option<Vec<Line>>; 3] = [None, None, None];
        new[x] = Some(lines);
        return Some(Rescued {
            picks,
            pops: new,
            pairs_eff: geff,
            report: json!({ "seat": x, "tried": tried, "pairs_eff": geff }),
        });
    }
    // Every seat drawn again: the layouts drawn evenly from the seats whose
    // runs found hands; a seat's new lines go after its old ones, which the
    // other seats' pairs point into.
    let m = found.len();
    let mut picks = Vec::with_capacity(count);
    let mut new: [Option<Vec<Line>>; 3] = [None, None, None];
    let (mut effs, mut eff_sum) = (Vec::new(), 0.0f64);
    for (j, (x, lines, groups)) in found.into_iter().enumerate() {
        let (y, z) = match x {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let share = count / m + usize::from(j < count % m);
        let gw: Vec<f64> = groups.iter().map(|g| g.1).collect();
        let Some((gpick, geff)) = resample(&gw, share, rng.gen()) else {
            continue;
        };
        let off = pops[x].len();
        for &g in &gpick {
            let (pair, _, first, n) = groups[g];
            let mut t = [0usize; 3];
            t[x] = off + first + rng.gen_range(0..n);
            t[y] = pair[0];
            t[z] = pair[1];
            picks.push(t);
        }
        let mut grown = pops[x].clone();
        grown.extend(lines);
        new[x] = Some(grown);
        effs.push(json!({ "seat": x, "pairs_eff": geff }));
        eff_sum += geff;
    }
    if picks.is_empty() {
        return None;
    }
    Some(Rescued {
        picks,
        pops: new,
        pairs_eff: eff_sum,
        report: json!({ "seats": effs, "tried": tried, "pairs_eff": eff_sum }),
    })
}

fn run_position(p: &Position, model: &Model, tables: Option<&Tables>, cfg: &RunArgs) -> Value {
    let mut rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let obs = rec.observer;
    let legal = rec.legal.clone();
    let codes: Vec<u16> = legal.iter().map(|a| a.code()).collect();
    let win_legal = legal
        .iter()
        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin));
    if win_legal || legal.len() < 2 {
        // The scorer leaves these positions out: nothing to make.
        return json!({
            "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
            "key": "hands", "legal": codes, "win_legal": win_legal,
            "skipped": "a win is legal or there is one move: no review is scored here",
        });
    }
    let logp = model.log_probs(&rec.state, &legal);
    let net_scores = model.net().scores(&rec.state, &legal);
    let unseen = unseen_now(&rec);
    let fail_json = |why: String| json!({ "id": p.id, "discards": p.discards, "error": why });
    // From here on the record's wall holds no hidden tile of the real deal:
    // it is replaced by a layout made from the public facts alone, so nothing
    // below can read what the other seats really held.
    let mut r0 = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, 0, 7));
    match rec.free_layout(&mut r0, 20_000) {
        Some(w) => rec.wall = w,
        None => return fail_json("no layout fits the public facts".to_string()),
    }

    let table = tables.and_then(|t| t.get(&p.id)).map(Vec::as_slice);
    let mut halves = Vec::new();
    let (mut sample_s, mut play_s) = (0.0f64, 0.0f64);
    for half in 0..cfg.halves {
        let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, half as u64, 11));
        let t0 = Instant::now();
        let base = match Base::new(&rec, &mut rng) {
            Ok(b) => b,
            Err(e) => return fail_json(format!("half {half}: {e}")),
        };
        let Sampled {
            mut seats,
            mut pops,
            lws,
            report: seat_json,
            ..
        } = match sample_seats(p.id, &rec, model, &base, table, cfg, half) {
            Ok(m) => m,
            Err(e) => return fail_json(e),
        };

        // The three seats' draws joined: one line of each, taken as often as
        // the three lie together.
        let count = cfg.layouts
            * if rec.marks || !cfg.reweigh {
                1
            } else {
                OVER.load(Ordering::Relaxed)
            };
        let joined3 = if cfg.rescue_always {
            None
        } else {
            join(
                &unseen,
                [&pops[0], &pops[1], &pops[2]],
                [&lws[0], &lws[1], &lws[2]],
                count,
                &mut rng,
            )
        };
        let (picks, triples, rescued) = match joined3 {
            // A join on too few triples (`rescue_below`): the rescue in its
            // place where the rescue finds hands.
            Some((jp, jt)) if cfg.rescue > 0 && jt < cfg.rescue_below => {
                match rescue(
                    p.id, &rec, &base, &mut seats, &pops, &lws, table, cfg, half, count, &mut rng,
                ) {
                    Some(r) => {
                        for (k, np) in r.pops.into_iter().enumerate() {
                            if let Some(np) = np {
                                pops[k] = np;
                            }
                        }
                        let mut report = r.report;
                        report["join_triples"] = json!(jt);
                        (r.picks, r.pairs_eff, report)
                    }
                    None => (jp, jt, json!({ "failed": true, "join_triples": jt })),
                }
            }
            Some((picks, triples)) => (picks, triples, Value::Null),
            None if cfg.rescue > 0 => {
                let r = rescue(
                    p.id, &rec, &base, &mut seats, &pops, &lws, table, cfg, half, count, &mut rng,
                );
                let Some(r) = r else {
                    return fail_json(format!(
                        "half {half}: no three hands fit together, nor after the rescue"
                    ));
                };
                for (k, np) in r.pops.into_iter().enumerate() {
                    if let Some(np) = np {
                        pops[k] = np;
                    }
                }
                (r.picks, r.pairs_eff, r.report)
            }
            None => return fail_json(format!("half {half}: no three hands fit together")),
        };
        let joined: std::collections::HashSet<[usize; 3]> = picks.iter().copied().collect();
        // Without the mark the three seats no longer weigh apart: the network
        // that plays reads how every seat threw its tiles, and that differs from
        // layout to layout. The seats' own factors (read on the base layout's
        // marks) then only propose: each of `over` times the layouts is weighed
        // in full by the replay, and the layouts played are drawn by what the
        // replay says more or less than the lines.
        // (`hands::reweigh`; a layout drawn is played on the wall it was weighed on)
        // Seats that price with a smaller network (`seat_net`) only propose,
        // with the mark or without: their layouts are always weighed again.
        let mut replayed: Vec<f64> = Vec::new();
        let mut weighed: Vec<Vec<Tile>> = Vec::new();
        let mut reweigh = Value::Null;
        let picks = if (rec.marks && cfg.seat_model.is_none()) || !cfg.reweigh {
            picks
        } else {
            let pops3 = [&pops[0][..], &pops[1][..], &pops[2][..]];
            let r = match mahjong_evcheck::hands::reweigh_by(
                model,
                &seats,
                pops3,
                &picks,
                cfg.layouts,
                &mut rng,
            ) {
                Ok(r) => r,
                Err(e) => return fail_json(format!("half {half}: {e}")),
            };
            reweigh = json!({
                "candidates": r.candidates, "replayed": r.replayed, "ess": r.ess,
                "spread": r.spread, "distinct": r.distinct,
                "calls": r.calls, "single_calls": r.single_calls,
            });
            replayed = r.logw;
            weighed = r.walls;
            r.picks
        };
        sample_s += t0.elapsed().as_secs_f64();

        let mut points: Vec<Vec<i32>> = Vec::with_capacity(cfg.layouts);
        let mut logw: Vec<f64> = Vec::with_capacity(cfg.layouts);
        let mut hands: Vec<String> = Vec::with_capacity(cfg.layouts);
        let (mut ok, mut bad, mut worst) = (0usize, 0usize, 0.0f64);
        for (l, ix) in picks.iter().enumerate() {
            let lines = [&pops[0][ix[0]], &pops[1][ix[1]], &pops[2][ix[2]]];
            hands.push(hand_digits(lines));
            let wall = match weighed.get(l) {
                // Without the mark: the wall as it was weighed, the undrawn
                // tiles in an order of its own.
                Some(w) => {
                    let mut wall = w.clone();
                    let mut rest: Vec<Tile> = rec.undrawn.iter().map(|&q| wall[q]).collect();
                    rest.shuffle(&mut rng);
                    for (&q, t) in rec.undrawn.iter().zip(rest) {
                        wall[q] = t;
                    }
                    wall
                }
                None => match assemble(&rec, &base, &seats, lines, &mut rng) {
                    Some(w) => w,
                    None => {
                        return fail_json(format!(
                            "half {half} layout {l}: the tiles do not add up"
                        ))
                    }
                },
            };
            let like: f64 = lines.iter().map(|x| x.log_like).sum();
            // (without the mark: the layout's weight by the replay)
            let like = replayed.get(l).copied().unwrap_or(like);
            if rec.marks && l < cfg.checks {
                // The whole layout's weight by the trusted replay.
                match rec.log_weight(model, &wall) {
                    Some(v) if (v - like).abs() < 1e-6 => ok += 1,
                    Some(v) => {
                        bad += 1;
                        worst = worst.max((v - like).abs());
                    }
                    None => {
                        bad += 1;
                        worst = f64::INFINITY;
                    }
                }
            }
            let Some(state) = rec.state_in(&wall) else {
                return fail_json(format!(
                    "half {half} layout {l}: the layout does not replay"
                ));
            };
            if cfg.play {
                let t = Instant::now();
                let seed = keyed(cfg.seed, p.id as u64, half as u64, 1000 + l as u64);
                points.push(
                    legal
                        .iter()
                        .map(|&mv| play_move(&state, obs, mv, model, seed).expect("a legal move"))
                        .collect(),
                );
                play_s += t.elapsed().as_secs_f64();
            }
            logw.push(like);
        }
        if bad > 0 {
            return fail_json(format!(
                "half {half}: {bad} of {} checked layouts weigh otherwise by the replay (worst {worst})",
                ok + bad
            ));
        }
        let mut half = json!({
            "points": points, "logw": logw, "hands": hands, "seats": seat_json,
            "joined": joined.len(), "triples": triples, "checked": ok, "reweigh": reweigh, "seat_net": cfg.seat_model.is_some(),
            "rescue": rescued,
        });
        if pairs(cfg.seat_model.as_ref()) {
            half["seat_pair"] = json!(true);
        }
        halves.push(half);
    }

    let mut out = json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "key": "hands", "wall_left": rec.state.wall_remaining(),
        "legal": codes,
        "win_legal": win_legal,
        "model_logp": logp,
        "net_scores": net_scores,
        "hidden_drawn": rec.hidden_drawn.len(),
        "undrawn": rec.undrawn.len(), "marks": rec.marks,
        "halves": halves,
        "seconds": { "walk": sample_s, "play": play_s },
    });
    if let Some(o) = old_stated(&cfg.old, p.id, &codes) {
        out["stated"] = o["stated"].clone();
        out["hint_same_as_all"] = o["hint_same_as_all"].clone();
        out["net_top3"] = o["net_top3"].clone();
        out["net_value"] = o["net_value"].clone();
        out["seconds"]["stated"] = o["seconds"].clone();
    }
    out
}

fn cmd_run(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let model = Model::new(net);
    let mut positions = load_positions(&args.text("positions"));
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (step, offset) = (args.num("step", 1usize).max(1), args.num("offset", 0usize));
    let (min_discards, max_discards) = (
        args.num("min_discards", 0usize),
        args.num("max_discards", usize::MAX),
    );
    positions.retain(|p| {
        p.id >= from
            && p.id < to
            && p.id % step == offset % step
            && p.discards >= min_discards
            && p.discards <= max_discards
    });
    let tables = args.0.get("tables").map(|t| load_tables(t));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let cfg = RunArgs {
        pop: PopCfg {
            n: args.num("n", 128usize),
            replace: args.num("replace", 8usize),
            retime: args.num("retime", 4usize),
            ess: args.num("ess", 0.5f64),
            last: args.num("last", 2usize),
            steps: args.num("steps", 60usize),
            swap: args.num("swap", 4usize),
        },
        eps: args.num("eps", 0.2f64),
        seed: args.num("seed", 1u64),
        halves: args.num("halves", 2usize),
        layouts: args.num("layouts", 128usize),
        islands: args.num("islands", 2usize).max(1),
        checks: args.num("checks", 4usize),
        list_max: args.num("list_max", 1usize),
        list_cap: args.num("list_cap", 1_000_000usize),
        fills: args.num("fills", 8usize),
        old: args
            .0
            .get("old")
            .map(|s| s.split(',').map(PathBuf::from).collect())
            .unwrap_or_default(),
        rescue: args.num("rescue", 0usize),
        rescue_n: args.num("rescue_n", args.num("n", 128usize)).max(2),
        rescue_always: args.num("rescue_always", 0usize) == 1,
        rescue_below: args.num("rescue_below", 0.0f64),
        rescue_seat: match args.0.get("rescue_seat").map(String::as_str) {
            None | Some("most") => RescueSeat::Most,
            Some("fewest") => RescueSeat::Fewest,
            Some("all") => RescueSeat::All,
            Some(v) => fail(&format!("bad rescue_seat={v} (most, fewest or all)")),
        },
        reweigh: args.num("reweigh", 1usize) == 1,
        seat_lines: args.num("seat_lines", 0usize) == 1,
        play: args.num("play", 1usize) == 1,
        look: args.num("look", 8usize).max(1),
        seat_model: seat_model(args, &model),
        guide_draws: args.0.get("guide_draws").map(PathBuf::from),
        guide_point: args.num("guide_point", 0.75f64).clamp(0.0, 0.99),
        guide_eps: args.num("guide_eps", 0.05f64).clamp(1e-6, 1.0),
    };
    // Late positions first when asked: they are the cheapest to play out.
    if args.num("late_first", 0usize) == 1 {
        positions.sort_by_key(|p| std::cmp::Reverse(p.discards));
    }
    let todo: Vec<&Position> = positions
        .iter()
        .filter(|p| !out.join(format!("pos-{:05}.json", p.id)).exists())
        .collect();
    let threads = args.threads();
    eprintln!(
        "run: {} of {} positions to do; {:?}, eps {}, {} halves of {} layouts, {} threads",
        todo.len(),
        positions.len(),
        cfg.pop,
        cfg.eps,
        cfg.halves,
        cfg.layouts,
        threads
    );
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        let v = run_position(p, &model, tables.as_ref(), &cfg);
        let name = if v.get("error").is_some() {
            "err"
        } else {
            "pos"
        };
        write_atomic(&out.join(format!("{name}-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    });
    pair_line(cfg.seat_model.as_ref());
}

// ----- walk: the old key's walk, started from the public facts ---------------------

struct WalkArgs {
    seed: u64,
    halves: usize,
    layouts: usize,
    burn: usize,
    thin: usize,
}

/// The old key's method without the real deal. `evcheck run` walked whole
/// walls from the real wall: `burn` swaps, then `thin` swaps and a reshuffle
/// of the undrawn tiles before each layout. Here each half's walk starts from
/// its own layout made from the public facts ([`Record::free_layout`]); the
/// rest is the same, and every legal move is played to the end on each layout
/// as in [`run_position`]. The file has the shape of `run`'s.
fn walk_position(p: &Position, model: &Model, cfg: &WalkArgs) -> Value {
    let mut rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let obs = rec.observer;
    let legal = rec.legal.clone();
    let codes: Vec<u16> = legal.iter().map(|a| a.code()).collect();
    let win_legal = legal
        .iter()
        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin));
    if win_legal || legal.len() < 2 {
        return json!({
            "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
            "key": "walk", "legal": codes, "win_legal": win_legal,
            "skipped": "a win is legal or there is one move: no review is scored here",
        });
    }
    let logp = model.log_probs(&rec.state, &legal);
    let fail_json = |why: String| json!({ "id": p.id, "discards": p.discards, "error": why });
    // As in `run_position`: from here on the record holds no hidden tile of
    // the real deal.
    let mut r0 = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, 0, 7));
    match rec.free_layout(&mut r0, 20_000) {
        Some(w) => rec.wall = w,
        None => return fail_json("no layout fits the public facts".to_string()),
    }
    let mut halves = Vec::new();
    let (mut walk_s, mut play_s) = (0.0f64, 0.0f64);
    for half in 0..cfg.halves {
        let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, half as u64, 13));
        let t0 = Instant::now();
        // A start of its own for each half, weighed before the walk takes it
        // (the walk refuses a start of weight 0).
        let mut start = None;
        for _ in 0..50 {
            match rec.free_layout(&mut rng, 20_000) {
                Some(w) if rec.log_weight(model, &w).is_some() => {
                    start = Some(w);
                    break;
                }
                _ => {}
            }
        }
        let Some(start) = start else {
            return fail_json(format!("half {half}: no start of positive weight"));
        };
        let mut walk = record_walk_from(&rec, RecordTarget::new(&rec, model), start);
        let start_logw = walk.logw;
        walk.steps(cfg.burn, &mut rng);
        let burnt_logw = walk.logw;
        walk_s += t0.elapsed().as_secs_f64();
        let mut points: Vec<Vec<i32>> = Vec::with_capacity(cfg.layouts);
        let mut logw: Vec<f64> = Vec::with_capacity(cfg.layouts);
        let mut hands: Vec<String> = Vec::with_capacity(cfg.layouts);
        for l in 0..cfg.layouts {
            let t = Instant::now();
            walk.steps(cfg.thin, &mut rng);
            walk.reshuffle(&mut rng);
            walk_s += t.elapsed().as_secs_f64();
            let Some(state) = rec.state_in(&walk.wall) else {
                return fail_json(format!(
                    "half {half} layout {l}: the layout does not replay"
                ));
            };
            hands.push(
                (1..4)
                    .flat_map(|rel| state.hand((obs + rel) % 4).0)
                    .map(|c| char::from(b'0' + c))
                    .collect(),
            );
            let t = Instant::now();
            let seed = keyed(cfg.seed, p.id as u64, half as u64, 1000 + l as u64);
            points.push(
                legal
                    .iter()
                    .map(|&mv| play_move(&state, obs, mv, model, seed).expect("a legal move"))
                    .collect(),
            );
            play_s += t.elapsed().as_secs_f64();
            logw.push(walk.logw);
        }
        let st = walk.stats;
        halves.push(json!({
            "points": points, "logw": logw, "hands": hands,
            "start_logw": start_logw, "burnt_logw": burnt_logw,
            "steps": st.steps, "weighed": st.weighed, "accepted": st.accepted,
        }));
    }
    json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "key": "walk", "wall_left": rec.state.wall_remaining(),
        "legal": codes,
        "win_legal": win_legal,
        "model_logp": logp,
        "hidden_drawn": rec.hidden_drawn.len(),
        "undrawn": rec.undrawn.len(), "marks": rec.marks,
        "halves": halves,
        "seconds": { "walk": walk_s, "play": play_s },
    })
}

fn cmd_walk(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let model = Model::new(net);
    let mut positions = load_positions(&args.text("positions"));
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (step, offset) = (args.num("step", 1usize).max(1), args.num("offset", 0usize));
    let (min_discards, max_discards) = (
        args.num("min_discards", 0usize),
        args.num("max_discards", usize::MAX),
    );
    positions.retain(|p| {
        p.id >= from
            && p.id < to
            && p.id % step == offset % step
            && p.discards >= min_discards
            && p.discards <= max_discards
    });
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let cfg = WalkArgs {
        seed: args.num("seed", 1u64),
        halves: args.num("halves", 2usize),
        layouts: args.num("layouts", 128usize),
        burn: args.num("burn", 5000usize),
        thin: args.num("thin", 100usize),
    };
    let todo: Vec<&Position> = positions
        .iter()
        .filter(|p| !out.join(format!("pos-{:05}.json", p.id)).exists())
        .collect();
    let threads = args.threads();
    eprintln!(
        "walk: {} of {} positions to do; {} halves of {} layouts, burn {}, thin {}, {} threads",
        todo.len(),
        positions.len(),
        cfg.halves,
        cfg.layouts,
        cfg.burn,
        cfg.thin,
        threads
    );
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        let v = walk_position(p, &model, &cfg);
        let name = if v.get("error").is_some() {
            "err"
        } else {
            "pos"
        };
        write_atomic(&out.join(format!("{name}-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    });
}

// ----- exact: the list of a seat's hands where they are few ----------------------

/// Every hand of `size` tiles from the hidden tiles `unseen`.
fn all_hands(unseen: &TileCounts, size: usize) -> Vec<TileCounts> {
    fn go(
        k: usize,
        left: usize,
        unseen: &TileCounts,
        cur: &mut TileCounts,
        out: &mut Vec<TileCounts>,
    ) {
        if left == 0 {
            out.push(*cur);
            return;
        }
        if k == NUM_KINDS {
            return;
        }
        for c in 0..=(unseen.0[k] as usize).min(left) {
            cur.0[k] = c as u8;
            go(k + 1, left - c, unseen, cur, out);
        }
        cur.0[k] = 0;
    }
    let mut out = Vec::new();
    go(0, size, unseen, &mut TileCounts::default(), &mut out);
    out
}

fn exact_position(
    p: &Position,
    model: &Model,
    tables: Option<&Tables>,
    cfg: &PopArgs,
    max_size: usize,
    weigh: bool,
    list_cap: usize,
) -> Option<Value> {
    let rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, 0, 9));
    let base = Base::new(&rec, &mut rng).ok()?;
    if (1..4).all(|rel| base.size[(rec.observer + rel) % 4] > max_size) {
        return None;
    }
    let unseen = unseen_now(&rec);
    let mut seats = Vec::new();
    for rel in 1..4usize {
        let s = (rec.observer + rel) % 4;
        let size = base.size[s];
        if size > max_size {
            continue;
        }
        let t0 = Instant::now();
        let mut seat = Seat::new(&rec, model, &base, s);
        let mut memo = HashMap::new();
        let hands = all_hands(&unseen, size);
        // Where the real hand falls in the list: the one thing here that
        // reads a hidden tile, to test the weights (module docs).
        let real = hands.iter().position(|h| h == rec.state.hand(s));
        if !weigh {
            seats.push(json!({ "seat": s, "size": size, "hands": hands.len(), "real": real }));
            continue;
        }
        // A list past the cap is not summed: without the drawn-tile mark one
        // can need millions of states (`Seat::exact_size`).
        let Some(counted) = seat.exact_size(&hands, list_cap) else {
            seats.push(json!({
                "seat": s, "size": size, "hands": hands.len(), "over": true, "states": list_cap,
            }));
            continue;
        };
        let lw: Vec<f64> = hands
            .iter()
            .map(|h| seat.exact(h, &unseen, &mut memo))
            .collect();
        let exact_evals = seat.stats.evals;
        let exact_s = t0.elapsed().as_secs_f64();
        let z = log_sum_exp(&lw);
        if !z.is_finite() {
            seats.push(json!({ "seat": s, "size": size, "error": "no hand can have played this" }));
            continue;
        }
        let prob: Vec<f64> = lw.iter().map(|x| (x - z).exp()).collect();
        let index: HashMap<[u8; NUM_KINDS], usize> =
            hands.iter().enumerate().map(|(i, h)| (h.0, i)).collect();
        let table = tables.and_then(|t| t.get(&p.id)).map(|t| &t[rel - 1]);
        let Some(guide) = guide_of(table, &unseen, size, cfg.eps) else {
            continue;
        };
        let mut runs = Vec::new();
        for r in 0..cfg.runs {
            let mut seat = Seat::new(&rec, model, &base, s);
            let mut rng =
                ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, s as u64, 500 + r as u64));
            match seat.population(&guide, &unseen, &cfg.pop, &mut rng) {
                None => runs.push(json!({ "error": "every hand died" })),
                Some((lines, ps)) => {
                    let mut freq = vec![0usize; hands.len()];
                    let mut outside = 0usize;
                    for l in &lines {
                        match index.get(&l.hand.0) {
                            Some(&i) => freq[i] += 1,
                            None => outside += 1,
                        }
                    }
                    runs.push(json!({
                        "freq": freq.iter().enumerate().filter(|x| *x.1 > 0).map(|(i, &c)| json!([i, c])).collect::<Vec<_>>(),
                        "outside": outside, "n": lines.len(), "evals": seat.stats.evals,
                        "temper": ps.temper, "forced": ps.forced, "distinct": ps.distinct,
                        "log_z": ps.log_z,
                    }));
                }
            }
        }
        seats.push(json!({
            "seat": s, "size": size, "hands": hands.len(),
            "possible": prob.iter().filter(|&&x| x > 0.0).count(),
            "prob": prob.iter().enumerate().filter(|x| *x.1 > 1e-12).map(|(i, &x)| json!([i, x])).collect::<Vec<_>>(),
            "exact_evals": exact_evals, "exact_seconds": exact_s, "states": memo.len(),
            "counted": counted,
            "exact_log_z": z, "real": real,
            "runs": runs,
        }));
    }
    Some(json!({ "id": p.id, "discards": p.discards, "seats": seats }))
}

fn cmd_exact(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let model = Model::new(net);
    let mut positions = load_positions(&args.text("positions"));
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (min_discards, max_discards) = (
        args.num("min_discards", 0usize),
        args.num("max_discards", usize::MAX),
    );
    positions.retain(|p| {
        p.id >= from && p.id < to && p.discards >= min_discards && p.discards <= max_discards
    });
    let tables = args.0.get("tables").map(|t| load_tables(t));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let cfg = PopArgs {
        pop: PopCfg {
            n: args.num("n", 128usize),
            replace: args.num("replace", 8usize),
            retime: args.num("retime", 4usize),
            ess: args.num("ess", 0.5f64),
            last: args.num("last", 2usize),
            steps: args.num("steps", 60usize),
            swap: args.num("swap", 4usize),
        },
        eps: args.num("eps", 0.2f64),
        runs: args.num("runs", 8usize),
        seed: args.num("seed", 1u64),
        truth: false,
    };
    let max_size = args.num("max_size", 1usize);
    let weigh = args.num("weigh", 1usize) == 1;
    let list_cap = args.num("list_cap", 1_000_000usize);
    let threads = args.threads();
    eprintln!(
        "exact: {} positions, seats of at most {max_size} tiles, {threads} threads",
        positions.len()
    );
    let found = AtomicUsize::new(0);
    parallel(positions.len(), threads, |i| {
        let p = &positions[i];
        let f = out.join(format!("pos-{:05}.json", p.id));
        if f.exists() {
            return;
        }
        if let Some(v) = exact_position(p, &model, tables.as_ref(), &cfg, max_size, weigh, list_cap)
        {
            write_atomic(&f, &v);
            found.fetch_add(1, Ordering::Relaxed);
        }
    });
    eprintln!(
        "exact: {} positions with such a seat",
        found.load(Ordering::Relaxed)
    );
}

// ----- diff: every joined layout against the trusted replay, factor by factor ------

/// Makes the layouts of `run` without playing them out and compares each
/// factor [`Record::replay`] finds in them with the one the seat's sampler
/// builds for the same moment. Prints the factors that differ.
fn diff_position(p: &Position, model: &Model, tables: Option<&Tables>, cfg: &RunArgs) -> Value {
    use mahjong_evcheck::record::Cache;
    let rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let unseen = unseen_now(&rec);
    let (mut layouts, mut bad_layouts, mut factors, mut bad) = (0usize, 0usize, 0usize, 0usize);
    let (mut fallbacks, mut unmarked) = (0usize, 0usize);
    let mut notes: Vec<Value> = Vec::new();
    let table = tables.and_then(|t| t.get(&p.id)).map(Vec::as_slice);
    for half in 0..cfg.halves {
        let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, half as u64, 11));
        let Ok(base) = Base::new(&rec, &mut rng) else {
            continue;
        };
        let Ok(Sampled {
            mut seats,
            pops,
            lws,
            ..
        }) = sample_seats(p.id, &rec, model, &base, table, cfg, half)
        else {
            continue;
        };
        let Some((picks, _)) = join(
            &unseen,
            [&pops[0], &pops[1], &pops[2]],
            [&lws[0], &lws[1], &lws[2]],
            cfg.layouts,
            &mut rng,
        ) else {
            continue;
        };
        for (l, ix) in picks.iter().enumerate() {
            let lines = [&pops[0][ix[0]], &pops[1][ix[1]], &pops[2][ix[2]]];
            let Some(wall) = assemble(&rec, &base, &seats, lines, &mut rng) else {
                continue;
            };
            layouts += 1;
            let like: f64 = lines.iter().map(|x| x.log_like).sum();
            let mut pending = Vec::new();
            let Some((_, known)) = rec.replay(&wall, &Cache::new(), &mut pending) else {
                bad_layouts += 1;
                notes.push(
                    json!({ "half": half, "layout": l, "what": "the layout does not replay" }),
                );
                continue;
            };
            let direct: f64 = known + pending.iter().map(|q| Record::eval(model, q)).sum::<f64>();
            if (direct - like).abs() > 1e-6 || !direct.is_finite() {
                bad_layouts += 1;
            }
            for q in &pending {
                let s = (q.key.slot % 4) as usize;
                let window = q.key.slot & 4 != 0;
                let item = (q.key.slot / 8) as usize;
                let Some(k) = seats.iter().position(|x| x.seat == s) else {
                    continue;
                };
                let hand = TileCounts(q.key.hand);
                let drawn = (q.key.drawn != 255).then(|| Tile::from_index(q.key.drawn));
                let theirs = Record::eval(model, q);
                let before = seats[k].stats.fallbacks;
                let ours = if window {
                    seats[k].window_factor(item, &hand)
                } else {
                    seats[k].own_factor(item, &hand, drawn)
                };
                factors += 1;
                if (theirs - ours).abs() > 1e-9 || theirs.is_finite() != ours.is_finite() {
                    bad += 1;
                    if notes.len() < 40 {
                        let it = &rec.items[item];
                        notes.push(json!({
                            "half": half, "layout": l, "seat": s, "item": item, "of": rec.items.len(),
                            "window": window, "actor": it.seat, "action": format!("{:?}", it.action),
                            "outcome": format!("{:?}", it.outcome), "ask": format!("{:?}", q.ask),
                            "theirs": theirs, "ours": ours, "passed": q.key.passed,
                            "base_lock": base.before[item].passed_win_lock(s).len(),
                            "fallback": seats[k].stats.fallbacks > before,
                            "hand": format!("{:?}", hand), "drawn": format!("{:?}", drawn),
                            "known": known, "direct": direct, "like": like,
                        }));
                    }
                }
            }
        }
        for s in &seats {
            fallbacks += s.stats.fallbacks;
            unmarked += s.stats.unmarked;
        }
    }
    json!({
        "id": p.id, "discards": p.discards, "layouts": layouts, "bad_layouts": bad_layouts,
        "factors": factors, "bad": bad, "notes": notes,
        "fallbacks": fallbacks, "unmarked": unmarked,
    })
}

fn cmd_diff(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let model = Model::new(net);
    let mut positions = load_positions(&args.text("positions"));
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (step, offset) = (args.num("step", 1usize).max(1), args.num("offset", 0usize));
    let (min_discards, max_discards) = (
        args.num("min_discards", 0usize),
        args.num("max_discards", usize::MAX),
    );
    positions.retain(|p| {
        p.id >= from
            && p.id < to
            && p.id % step == offset % step
            && p.discards >= min_discards
            && p.discards <= max_discards
    });
    let tables = args.0.get("tables").map(|t| load_tables(t));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let cfg = RunArgs {
        pop: PopCfg {
            n: args.num("n", 128usize),
            replace: args.num("replace", 8usize),
            retime: args.num("retime", 4usize),
            ess: args.num("ess", 0.5f64),
            last: args.num("last", 2usize),
            steps: args.num("steps", 60usize),
            swap: args.num("swap", 4usize),
        },
        eps: args.num("eps", 0.2f64),
        seed: args.num("seed", 1u64),
        halves: args.num("halves", 2usize),
        layouts: args.num("layouts", 128usize),
        islands: args.num("islands", 1usize).max(1),
        checks: 0,
        list_max: args.num("list_max", 1usize),
        list_cap: args.num("list_cap", 1_000_000usize),
        fills: args.num("fills", 8usize),
        old: Vec::new(),
        rescue: 0,
        rescue_n: 2,
        rescue_always: false,
        rescue_below: 0.0,
        rescue_seat: RescueSeat::Most,
        seat_lines: false,
        guide_draws: None,
        guide_point: 0.0,
        guide_eps: 0.05,
        reweigh: true,
        play: true,
        look: args.num("look", 8usize).max(1),
        // (`seat_net` is for `run` only: these tests price with `net`.)
        seat_model: None,
    };
    let threads = args.threads();
    parallel(positions.len(), threads, |i| {
        let p = &positions[i];
        let v = diff_position(p, &model, tables.as_ref(), &cfg);
        eprintln!(
            "  position {}: {} layouts, {} differ; {} factors, {} differ",
            p.id, v["layouts"], v["bad_layouts"], v["factors"], v["bad"]
        );
        write_atomic(&out.join(format!("diff-{:05}.json", p.id)), &v);
    });
}

// ----- rank: where the real hands fall among the layouts -------------------------

/// The share of `values` below `x`, ties counted half.
fn rank_of(values: &[f64], x: f64) -> f64 {
    let below = values.iter().filter(|&&v| v < x - 1e-9).count() as f64;
    let ties = values.iter().filter(|&&v| (v - x).abs() <= 1e-9).count() as f64;
    (below + 0.5 * ties) / values.len().max(1) as f64
}

/// Numbers read off one hand: the most tiles of one suit, the kinds held
/// twice or more, the honours.
fn hand_marks(h: &TileCounts) -> [f64; 3] {
    let suit = (0..3)
        .map(|s| (0..9).map(|k| h.0[s * 9 + k] as usize).sum::<usize>())
        .max()
        .unwrap_or(0);
    let pairs = (0..NUM_KINDS).filter(|&k| h.0[k] >= 2).count();
    let honours: usize = (27..NUM_KINDS).map(|k| h.0[k] as usize).sum();
    [suit as f64, pairs as f64, honours as f64]
}

/// Where the real hands fall among the layouts `picks` (one line of each
/// seat's `pops`): for each seat and for the three together, the numbers read
/// off the real hands, the layouts' means of them, and the share of layouts
/// below the real ones.
fn rank_picks(
    pops: [&[Line]; 3],
    picks: &[[usize; 3]],
    real: &[TileCounts; 3],
    real_like: &[Option<f64>; 3],
) -> Value {
    let n = picks.len() as f64;
    let mean_of = |v: &[f64]| v.iter().sum::<f64>() / n;
    let shared =
        |h: [&TileCounts; 3]| overlap(h[0], h[1]) + overlap(h[0], h[2]) + overlap(h[1], h[2]);
    let mut seats = Vec::with_capacity(3);
    for k in 0..3 {
        let lines: Vec<&Line> = picks.iter().map(|ix| &pops[k][ix[k]]).collect();
        let mut mean = [0.0f64; NUM_KINDS];
        for l in &lines {
            for (m, &c) in mean.iter_mut().zip(&l.hand.0) {
                *m += c as f64 / n;
            }
        }
        // How near a hand is to the layouts' mean hand; one of the layouts'
        // own hands is left out of the mean it is held against.
        let near = |h: &TileCounts, own: bool| -> f64 {
            (0..NUM_KINDS)
                .map(|j| {
                    let c = h.0[j] as f64;
                    let m = if own {
                        (mean[j] * n - c) / (n - 1.0).max(1.0)
                    } else {
                        mean[j]
                    };
                    c.min(m)
                })
                .sum()
        };
        let like: Vec<f64> = lines.iter().map(|l| l.log_like).collect();
        let marks: Vec<[f64; 3]> = lines.iter().map(|l| hand_marks(&l.hand)).collect();
        let col = |i: usize| marks.iter().map(|m| m[i]).collect::<Vec<f64>>();
        let nearness: Vec<f64> = lines.iter().map(|l| near(&l.hand, true)).collect();
        let rm = hand_marks(&real[k]);
        let rn = near(&real[k], false);
        seats.push(json!({
            "found": lines.iter().filter(|l| l.hand == real[k]).count(),
            "real": {
                "like": real_like[k], "suit": rm[0], "pairs": rm[1], "honours": rm[2], "near": rn,
            },
            "mean": {
                "like": mean_of(&like), "suit": mean_of(&col(0)), "pairs": mean_of(&col(1)),
                "honours": mean_of(&col(2)), "near": mean_of(&nearness),
            },
            "rank": {
                "like": real_like[k].map(|v| rank_of(&like, v)),
                "suit": rank_of(&col(0), rm[0]), "pairs": rank_of(&col(1), rm[1]),
                "honours": rank_of(&col(2), rm[2]), "near": rank_of(&nearness, rn),
            },
        }));
    }
    let totals: Vec<f64> = picks
        .iter()
        .map(|ix| (0..3).map(|k| pops[k][ix[k]].log_like).sum())
        .collect();
    let shares: Vec<f64> = picks
        .iter()
        .map(|ix| {
            shared([
                &pops[0][ix[0]].hand,
                &pops[1][ix[1]].hand,
                &pops[2][ix[2]].hand,
            ])
        })
        .collect();
    let real_total: Option<f64> = real_like.iter().copied().sum();
    let real_shared = shared([&real[0], &real[1], &real[2]]);
    let distinct: std::collections::HashSet<[usize; 3]> = picks.iter().copied().collect();
    json!({
        "seats": seats, "distinct": distinct.len(),
        "real": { "like": real_total, "shared": real_shared },
        "mean": { "like": mean_of(&totals), "shared": mean_of(&shares) },
        "rank": {
            "like": real_total.map(|v| rank_of(&totals, v)),
            "shared": rank_of(&shares, real_shared),
        },
    })
}

/// A test of the layouts, for positions that are no part of any answer key:
/// it reads the real hands on purpose. The positions are self-play of the same
/// network, so the real hidden tiles are one fair draw of what the layouts
/// should follow, and a number read off the real hands should fall anywhere
/// among the layouts' numbers equally often. Told twice: for the layouts as
/// the key makes them (`all`), and for those of each seat's first run alone
/// (`first`: what one run a seat would give).
fn rank_position(p: &Position, model: &Model, tables: Option<&Tables>, cfg: &RunArgs) -> Value {
    let rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let obs = rec.observer;
    let unseen = unseen_now(&rec);
    let table = tables.and_then(|t| t.get(&p.id)).map(Vec::as_slice);
    let others = [(obs + 1) % 4, (obs + 2) % 4, (obs + 3) % 4];
    let real: [TileCounts; 3] = others.map(|s| *rec.state.hand(s));
    let real_like: [Option<f64>; 3] = others.map(|s| replay_seat(&rec, model, &rec.wall, s));
    let mut halves = Vec::new();
    for half in 0..cfg.halves {
        let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, half as u64, 11));
        let t0 = Instant::now();
        let base = match Base::new(&rec, &mut rng) {
            Ok(b) => b,
            Err(e) => {
                halves.push(json!({ "error": e }));
                continue;
            }
        };
        let Sampled {
            pops,
            lws,
            report,
            listed,
            ..
        } = match sample_seats(p.id, &rec, model, &base, table, cfg, half) {
            Ok(m) => m,
            Err(e) => {
                halves.push(json!({ "error": e }));
                continue;
            }
        };
        let Some((picks, triples)) = join(
            &unseen,
            [&pops[0], &pops[1], &pops[2]],
            [&lws[0], &lws[1], &lws[2]],
            cfg.layouts,
            &mut rng,
        ) else {
            halves.push(json!({ "error": "no three hands fit together" }));
            continue;
        };
        let mut all = rank_picks([&pops[0], &pops[1], &pops[2]], &picks, &real, &real_like);
        all["triples"] = json!(triples);
        // Each seat's first run alone: its lines come first and weigh alike.
        // A listed seat has no runs: its whole list, by its weights.
        let cut: [usize; 3] = [0, 1, 2].map(|k| {
            if listed[k] {
                lws[k].len()
            } else {
                lws[k].iter().take_while(|&&w| w == lws[k][0]).count()
            }
        });
        let one = [&pops[0][..cut[0]], &pops[1][..cut[1]], &pops[2][..cut[2]]];
        let alike: &[f64] = &[];
        let one_w = [0, 1, 2].map(|k| if listed[k] { &lws[k][..] } else { alike });
        let first = join(&unseen, one, one_w, cfg.layouts, &mut rng).map(|(pk, tr)| {
            let mut v = rank_picks(one, &pk, &real, &real_like);
            v["triples"] = json!(tr);
            v
        });
        halves.push(json!({
            "seats": others, "sizes": others.map(|s| base.size[s]),
            "sampler": report, "seconds": t0.elapsed().as_secs_f64(),
            "all": all, "first": first, "first_lines": cut,
        }));
    }
    json!({
        "id": p.id, "discards": p.discards, "call": p.call,
        "hidden_drawn": rec.hidden_drawn.len(), "undrawn": rec.undrawn.len(), "marks": rec.marks,
        "halves": halves,
    })
}

fn cmd_rank(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let model = Model::new(net);
    let mut positions = load_positions(&args.text("positions"));
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (step, offset) = (args.num("step", 1usize).max(1), args.num("offset", 0usize));
    let (min_discards, max_discards) = (
        args.num("min_discards", 0usize),
        args.num("max_discards", usize::MAX),
    );
    positions.retain(|p| {
        p.id >= from
            && p.id < to
            && p.id % step == offset % step
            && p.discards >= min_discards
            && p.discards <= max_discards
    });
    let tables = args.0.get("tables").map(|t| load_tables(t));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let cfg = RunArgs {
        pop: PopCfg {
            n: args.num("n", 128usize),
            replace: args.num("replace", 8usize),
            retime: args.num("retime", 4usize),
            ess: args.num("ess", 0.5f64),
            last: args.num("last", 2usize),
            steps: args.num("steps", 60usize),
            swap: args.num("swap", 4usize),
        },
        eps: args.num("eps", 0.2f64),
        seed: args.num("seed", 1u64),
        halves: args.num("halves", 1usize),
        layouts: args.num("layouts", 256usize),
        islands: args.num("islands", 2usize).max(1),
        checks: 0,
        list_max: args.num("list_max", 0usize),
        list_cap: args.num("list_cap", 1_000_000usize),
        fills: args.num("fills", 8usize),
        old: Vec::new(),
        rescue: 0,
        rescue_n: 2,
        rescue_always: false,
        rescue_below: 0.0,
        rescue_seat: RescueSeat::Most,
        seat_lines: false,
        guide_draws: None,
        guide_point: 0.0,
        guide_eps: 0.05,
        reweigh: true,
        play: true,
        look: args.num("look", 8usize).max(1),
        // (`seat_net` is for `run` only: these tests price with `net`.)
        seat_model: None,
    };
    let todo: Vec<&Position> = positions
        .iter()
        .filter(|p| !out.join(format!("pos-{:05}.json", p.id)).exists())
        .collect();
    let threads = args.threads();
    eprintln!(
        "rank: {} of {} positions to do; {:?}, eps {}, {} halves of {} layouts, {} runs a seat, {} threads",
        todo.len(),
        positions.len(),
        cfg.pop,
        cfg.eps,
        cfg.halves,
        cfg.layouts,
        cfg.islands,
        threads
    );
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        let v = rank_position(p, &model, tables.as_ref(), &cfg);
        write_atomic(&out.join(format!("pos-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    });
}

// ----- carry: a hand's lines kept from one decision to the next --------------------

struct CarryArgs {
    /// The population of a seat that has no lines yet, or lost them all.
    pop: PopCfg,
    /// The carried step: lines kept, and the tries a line after a fresh draw.
    step: PopCfg,
    eps: f64,
    seed: u64,
    halves: usize,
    layouts: usize,
    checks: usize,
    /// Whether every legal move is played to the end on each joined layout (`play=1`).
    play: bool,
    /// Whether a step prices the kinds a kept draw may have been (`adapt=1`,
    /// [`Seat::adapt`]).
    adapt: bool,
    /// The hand model's tables at the hand's decisions (`cut_tables=`, plan
    /// Task 93), by `id * 100_000 + the actions played before the decision`.
    cut_tables: Option<Tables>,
    /// Whether a carried step's tries offer tiles by the table (`table_offers=1`).
    table_offers: bool,
    /// Whether a seat's new lines start from the table (`table_start=1`).
    table_start: bool,
    /// Decisions with fewer discards are stepped over (`cut_from=`; 0: none).
    cut_from: usize,
}

/// `seat` prices the lines where one is given (`seat_net=` or `seat_pair=`); `model`
/// then only plays.
fn carry_position(p: &Position, model: &Model, seat: Option<&Model>, cfg: &CarryArgs) -> Value {
    let rules = RuleSet::default();
    let fail_json = |why: String| json!({ "id": p.id, "discards": p.discards, "error": why });
    let whole = match record_new(rules, &p.wall, &p.actions) {
        Ok(r) => r,
        Err(e) => return fail_json(format!("record: {e}")),
    };
    let obs = whole.observer;
    let pricer = seat.unwrap_or(model);
    let legal = whole.legal.clone();
    if legal
        .iter()
        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
    {
        return json!({
            "id": p.id, "discards": p.discards, "key": "carry",
            "skipped": "a win is legal: no review is scored here",
        });
    }
    if cfg.play && legal.len() < 2 {
        return json!({
            "id": p.id, "discards": p.discards, "key": "carry",
            "skipped": "there is one move: no review is scored here",
        });
    }
    let (mut sample_s, mut play_s) = (0.0f64, 0.0f64);
    // The player's earlier choices in the hand, then the position itself.
    let mut cuts = earlier_choices(rules, &p.wall, &p.actions, obs);
    cuts.push(p.actions.len());
    let mut halves = Vec::new();
    for half in 0..cfg.halves {
        let t0 = Instant::now();
        let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, half as u64, 21));
        let mut kept: [Option<(Vec<Kept>, Vec<Op>)>; 3] = [None, None, None];
        let mut factors: [Factors; 3] = Default::default();
        let mut was_unseen = TileCounts([0; NUM_KINDS]);
        let mut cut_json = Vec::new();
        let (mut calls, mut fresh_runs, mut carried_steps) = (0usize, 0usize, 0usize);
        let (mut table_cuts, mut no_table_cuts) = (0usize, 0usize);
        let mut out = None;
        for (c, &upto) in cuts.iter().enumerate() {
            let last = c + 1 == cuts.len();
            // A choice the record cannot be cut at (a win was passed, say) is
            // stepped over: the lines wait for the next one.
            let mut rec = match record_new(rules, &p.wall, &p.actions[..upto]) {
                Ok(r) if r.observer == obs => r,
                Ok(_) => continue,
                Err(e) if last => return fail_json(format!("half {half}: {e}")),
                Err(_) => continue,
            };
            // A late start steps over the earlier decisions (plan Task 93).
            if !last && cfg.cut_from > 0 {
                let d = rec
                    .events
                    .iter()
                    .filter(|e| matches!(e, Event::Discard { .. }))
                    .count();
                if d < cfg.cut_from {
                    continue;
                }
            }
            // No hidden tile of the real deal from here on, as in `run`.
            let mut r0 = ChaCha8Rng::seed_from_u64(keyed(
                cfg.seed,
                p.id as u64,
                (half * 4096 + c) as u64,
                7,
            ));
            match rec.free_layout(&mut r0, 20_000) {
                Some(w) => rec.wall = w,
                None if last => return fail_json("no layout fits the public facts".to_string()),
                None => continue,
            }
            let base = match Base::new(&rec, &mut rng) {
                Ok(b) => b,
                Err(e) if last => return fail_json(format!("half {half}: {e}")),
                Err(_) => continue,
            };
            let unseen = unseen_now(&rec);
            let discards = rec
                .events
                .iter()
                .filter(|e| matches!(e, Event::Discard { .. }))
                .count();
            let mut seats: Vec<Seat> = Vec::with_capacity(3);
            let mut pops: Vec<Vec<Line>> = Vec::with_capacity(3);
            let mut lws: Vec<Vec<f64>> = Vec::with_capacity(3);
            let mut seat_json = Vec::with_capacity(3);
            // The hand model's table at this decision (plan Task 93).
            let table = cfg
                .cut_tables
                .as_ref()
                .and_then(|t| t.get(&(p.id * 100_000 + upto)))
                .map(Vec::as_slice);
            if cfg.cut_tables.is_some() {
                if table.is_some() {
                    table_cuts += 1;
                } else {
                    no_table_cuts += 1;
                }
            }
            for rel in 1..4usize {
                let s = (obs + rel) % 4;
                let tab = table.map(|t| &t[rel - 1]);
                let Some(guide) = guide_of(
                    tab.filter(|_| cfg.table_offers),
                    &unseen,
                    base.size[s],
                    cfg.eps,
                ) else {
                    return fail_json(format!("half {half} seat {s}: no guide"));
                };
                // The guide of a seat's new lines, where it is not the tries' own.
                let first_guide = if cfg.table_start == cfg.table_offers {
                    None
                } else {
                    match guide_of(
                        tab.filter(|_| cfg.table_start),
                        &unseen,
                        base.size[s],
                        cfg.eps,
                    ) {
                        Some(g) => Some(g),
                        None => return fail_json(format!("half {half} seat {s}: no first guide")),
                    }
                };
                let first_guide = first_guide.as_ref().unwrap_or(&guide);
                let mut seat = Seat::with_factors(
                    &rec,
                    pricer,
                    &base,
                    s,
                    std::mem::take(&mut factors[rel - 1]),
                );
                seat.adapt = cfg.adapt;
                let carried = kept[rel - 1].as_ref().and_then(|(k, old)| {
                    seat.carry(k, old, &was_unseen, &unseen, &guide, &cfg.step, &mut rng)
                });
                let (lines, lw, st, how) = match carried {
                    Some((l, w, st)) => {
                        carried_steps += 1;
                        (l, w, st, "carried")
                    }
                    None => match seat.population(first_guide, &unseen, &cfg.pop, &mut rng) {
                        Some((l, st)) => {
                            fresh_runs += 1;
                            let w = vec![0.0; l.len()];
                            (l, w, st, "fresh")
                        }
                        None if last => {
                            return fail_json(format!("half {half} seat {s}: every hand died"))
                        }
                        None => (Vec::new(), Vec::new(), Default::default(), "dead"),
                    },
                };
                calls += seat.stats.evals;
                seat_json.push(json!({
                    "seat": s, "size": base.size[s], "how": how, "evals": seat.stats.evals,
                    "lines": lines.len(), "lines_eff": ess(&lw), "distinct": st.distinct,
                    "resampled": st.resamples, "ess_before": st.min_ess, "log_z": st.log_z,
                    "rep_tried": st.rep_tried, "rep_ok": st.rep_ok,
                    "time_tried": st.time_tried, "time_ok": st.time_ok,
                    "swap_tried": st.swap_tried, "swap_ok": st.swap_ok,
                    "thrown": st.thrown, "held": st.held, "held_weight": st.held_weight,
                }));
                kept[rel - 1] = (!lines.is_empty()).then(|| {
                    (
                        lines
                            .iter()
                            .zip(&lw)
                            .map(|(l, &w)| Kept::new(l, w))
                            .collect(),
                        base.scripts[s].clone(),
                    )
                });
                seats.push(seat);
                pops.push(lines);
                lws.push(lw);
            }
            was_unseen = unseen;
            cut_json.push(json!({ "actions": upto, "discards": discards, "seats": seat_json }));
            if last {
                // The three seats' lines joined, as in `run`.
                let Some((picks, triples)) = join(
                    &unseen,
                    [&pops[0], &pops[1], &pops[2]],
                    [&lws[0], &lws[1], &lws[2]],
                    cfg.layouts,
                    &mut rng,
                ) else {
                    return fail_json(format!("half {half}: no three hands fit together"));
                };
                let joined: std::collections::HashSet<[usize; 3]> = picks.iter().copied().collect();
                let Ok(three): Result<[Seat; 3], _> = seats.try_into() else {
                    return fail_json("three seats".to_string());
                };
                let mut hands: Vec<String> = Vec::with_capacity(cfg.layouts);
                let mut logw: Vec<f64> = Vec::with_capacity(cfg.layouts);
                let mut points: Vec<Vec<i32>> = Vec::new();
                let (mut ok, mut bad, mut worst) = (0usize, 0usize, 0.0f64);
                sample_s += t0.elapsed().as_secs_f64();
                for (l, ix) in picks.iter().enumerate() {
                    let lines = [&pops[0][ix[0]], &pops[1][ix[1]], &pops[2][ix[2]]];
                    hands.push(hand_digits(lines));
                    let like: f64 = lines.iter().map(|x| x.log_like).sum();
                    logw.push(like);
                    // (without the mark the lines only propose, as in `run`)
                    let check = rec.marks && l < cfg.checks;
                    if !check && !cfg.play {
                        continue;
                    }
                    let wall = assemble(&rec, &base, &three, lines, &mut rng);
                    if check {
                        // The whole layout's weight by the trusted replay.
                        match wall.as_ref().and_then(|w| rec.log_weight(pricer, w)) {
                            Some(v) if (v - like).abs() < 1e-6 => ok += 1,
                            Some(v) => {
                                bad += 1;
                                worst = worst.max((v - like).abs());
                            }
                            None => {
                                bad += 1;
                                worst = f64::INFINITY;
                            }
                        }
                    }
                    if cfg.play {
                        // Every legal move played to the end on the layout, as in `run`.
                        let Some(state) = wall.as_ref().and_then(|w| rec.state_in(w)) else {
                            return fail_json(format!(
                                "half {half} layout {l}: the layout does not replay"
                            ));
                        };
                        let t = Instant::now();
                        let seed = keyed(cfg.seed, p.id as u64, half as u64, 1000 + l as u64);
                        points.push(
                            legal
                                .iter()
                                .map(|&mv| {
                                    play_move(&state, obs, mv, model, seed).expect("a legal move")
                                })
                                .collect(),
                        );
                        play_s += t.elapsed().as_secs_f64();
                    }
                }
                if bad > 0 {
                    return fail_json(format!(
                        "half {half}: {bad} of {} checked layouts weigh otherwise by the replay (worst {worst})",
                        ok + bad
                    ));
                }
                let mut h = json!({
                    "hands": hands, "logw": logw, "joined": joined.len(), "triples": triples,
                    "checked": ok,
                });
                if cfg.play {
                    h["points"] = json!(points);
                }
                out = Some(h);
                break;
            }
            for (rel, seat) in seats.into_iter().enumerate() {
                factors[rel] = seat.into_factors();
            }
        }
        let Some(mut h) = out else {
            return fail_json(format!("half {half}: the position was not reached"));
        };
        h["cuts"] = json!(cut_json);
        h["calls"] = json!(calls);
        h["fresh_runs"] = json!(fresh_runs);
        h["carried_steps"] = json!(carried_steps);
        h["seconds"] = json!(t0.elapsed().as_secs_f64());
        if cfg.cut_tables.is_some() {
            h["table_cuts"] = json!(table_cuts);
            h["no_table_cuts"] = json!(no_table_cuts);
        }
        halves.push(h);
    }
    let mut out = json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "key": "carry", "cuts": cuts.len(), "halves": halves,
    });
    if seat.is_some() {
        out["seat_net"] = json!(true);
    }
    if pairs(seat) {
        out["seat_pair"] = json!(true);
    }
    if cfg.adapt {
        out["adapt"] = json!(true);
    }
    if cfg.cut_tables.is_some() {
        out["table_offers"] = json!(cfg.table_offers);
        out["table_start"] = json!(cfg.table_start);
    }
    if cfg.cut_from > 0 {
        out["cut_from"] = json!(cfg.cut_from);
    }
    if cfg.play {
        // What `run`'s files state beside the points, for the same scorers.
        out["legal"] = json!(legal.iter().map(|a| a.code()).collect::<Vec<u16>>());
        out["win_legal"] = json!(false);
        out["model_logp"] = json!(model.log_probs(&whole.state, &legal));
        out["wall_left"] = json!(whole.state.wall_remaining());
        out["marks"] = json!(whole.marks);
        out["seconds"] = json!({ "walk": sample_s, "play": play_s });
    }
    out
}

fn cmd_carry(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let model = Model::new(net);
    let seat = seat_model(args, &model);
    let mut positions = load_positions(&args.text("positions"));
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (step, offset) = (args.num("step", 1usize).max(1), args.num("offset", 0usize));
    let (min_discards, max_discards) = (
        args.num("min_discards", 0usize),
        args.num("max_discards", usize::MAX),
    );
    positions.retain(|p| {
        p.id >= from
            && p.id < to
            && p.id % step == offset % step
            && p.discards >= min_discards
            && p.discards <= max_discards
    });
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let pop = PopCfg {
        n: args.num("n", 128usize),
        replace: args.num("replace", 8usize),
        retime: args.num("retime", 4usize),
        ess: args.num("ess", 0.5f64),
        last: args.num("last", 2usize),
        steps: args.num("steps", 60usize),
        swap: args.num("swap", 4usize),
    };
    let cfg = CarryArgs {
        pop,
        step: PopCfg {
            n: pop.n,
            replace: args.num("creplace", pop.replace),
            retime: args.num("cretime", pop.retime),
            ess: args.num("cess", pop.ess),
            last: args.num("clast", 0usize),
            steps: pop.steps,
            swap: args.num("cswap", pop.swap),
        },
        eps: args.num("eps", 0.2f64),
        seed: args.num("seed", 1u64),
        halves: args.num("halves", 1usize),
        layouts: args.num("layouts", 256usize),
        checks: args.num("checks", 4usize),
        play: args.num("play", 0usize) == 1,
        adapt: args.num("adapt", 0usize) == 1,
        cut_tables: args.0.get("cut_tables").map(|t| load_tables(t)),
        table_offers: args.num("table_offers", 0usize) == 1,
        table_start: args.num("table_start", 0usize) == 1,
        cut_from: args.num("cut_from", 0usize),
    };
    if (cfg.table_offers || cfg.table_start) && cfg.cut_tables.is_none() {
        fail("table_offers=1 and table_start=1 need cut_tables=");
    }
    let todo: Vec<&Position> = positions
        .iter()
        .filter(|p| !out.join(format!("pos-{:05}.json", p.id)).exists())
        .collect();
    let threads = args.threads();
    eprintln!(
        "carry: {} of {} positions to do; first {:?}, step {:?}, {} halves of {} layouts, {} threads",
        todo.len(),
        positions.len(),
        cfg.pop,
        cfg.step,
        cfg.halves,
        cfg.layouts,
        threads
    );
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        let v = carry_position(p, &model, seat.as_ref(), &cfg);
        let name = if v.get("error").is_some() {
            "err"
        } else {
            "pos"
        };
        write_atomic(&out.join(format!("{name}-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    });
    pair_line(seat.as_ref());
}

/// The decisions `carry` steps through (plan Task 93), one line each:
/// the position's id, the actions played before the decision, its discards,
/// whether the record can be cut there for the same player, and whether it is
/// the position itself. No tile is written.
fn cmd_cuts(args: &Args) {
    let positions = load_positions(&args.text("positions"));
    let rules = RuleSet::default();
    let mut lines = Vec::new();
    for p in &positions {
        let Ok(whole) = record_new(rules, &p.wall, &p.actions) else {
            continue;
        };
        let obs = whole.observer;
        let mut cuts = earlier_choices(rules, &p.wall, &p.actions, obs);
        cuts.push(p.actions.len());
        for (c, &upto) in cuts.iter().enumerate() {
            let rec = record_new(rules, &p.wall, &p.actions[..upto]);
            let ok = matches!(&rec, Ok(r) if r.observer == obs);
            let discards = rec.as_ref().map_or(0, |r| {
                r.events
                    .iter()
                    .filter(|e| matches!(e, Event::Discard { .. }))
                    .count()
            });
            lines.push(
                json!({
                    "id": p.id, "seat": obs, "upto": upto, "discards": discards, "ok": ok,
                    "last": c + 1 == cuts.len(),
                })
                .to_string(),
            );
        }
    }
    let out = args.text("out");
    std::fs::write(&out, lines.join("\n") + "\n").unwrap_or_else(|e| fail(&format!("{out}: {e}")));
    eprintln!(
        "cuts: {} decisions of {} positions",
        lines.len(),
        positions.len()
    );
}

// ----- weigh: whole layouts made elsewhere, weighed by the replay -----------------

/// The layouts `layouts=<dir>` holds for a position (`pos-<id>.json` as
/// `experiments/hand_model.py sample` writes it: `layouts`, each 102 digits,
/// the three seats' counts of the 34 kinds, the seat after the player first).
fn load_layouts(dir: &Path, id: usize) -> Option<Vec<String>> {
    let text = std::fs::read_to_string(dir.join(format!("pos-{id:05}.json"))).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    Some(
        v["layouts"]
            .as_array()?
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect(),
    )
}

/// The three hands of a layout's digits; `None` unless it is 102 digits.
fn hands_of(digits: &str) -> Option<[TileCounts; 3]> {
    let b = digits.as_bytes();
    if b.len() != 3 * NUM_KINDS || !b.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some(std::array::from_fn(|s| {
        TileCounts(std::array::from_fn(|k| b[s * NUM_KINDS + k] - b'0'))
    }))
}

/// `cmd=weigh` for one position. Each layout gets `fills` stories of the
/// seats' hidden draws ([`Seat::story`]), and each story's wall is weighed in
/// full by the replay ([`Record::log_weights`]). Per layout and story it
/// writes, in logs, the orders the seats' dealt tiles can lie in, less the
/// chance of the story, plus the replay (`null`: no story fits); per layout,
/// the orders of the undrawn wall (`held`; `null`: the hands hold more of a
/// kind than is hidden). With the layout's own log chance where it was drawn
/// these make its importance weight (`mj8/weigh_key.py`). The record's wall
/// is replaced by a layout from the public facts first, as in `run`, so
/// nothing here reads a hidden tile of the real deal.
fn weigh_position(
    p: &Position,
    model: &Model,
    layouts: &[String],
    fills: usize,
    seed: u64,
) -> Value {
    let t0 = Instant::now();
    let mut rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let obs = rec.observer;
    let fail_json = |why: String| json!({ "id": p.id, "discards": p.discards, "error": why });
    let mut r0 = ChaCha8Rng::seed_from_u64(keyed(seed, p.id as u64, 0, 7));
    match rec.free_layout(&mut r0, 20_000) {
        Some(w) => rec.wall = w,
        None => return fail_json("no layout fits the public facts".to_string()),
    }
    let unseen = unseen_now(&rec);
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(seed, p.id as u64, 0, 13));
    let base = match Base::new(&rec, &mut rng) {
        Ok(b) => b,
        Err(e) => return fail_json(e),
    };
    let seats: [Seat; 3] =
        std::array::from_fn(|i| Seat::new(&rec, model, &base, (obs + 1 + i) % 4));
    let mut walls: Vec<Vec<Tile>> = Vec::new();
    let mut slots: Vec<(usize, usize, f64)> = Vec::new();
    let mut held: Vec<Option<f64>> = Vec::with_capacity(layouts.len());
    let (mut bad, mut no_story) = (0usize, 0usize);
    for (i, digits) in layouts.iter().enumerate() {
        let Some(hands) = hands_of(digits) else {
            bad += 1;
            held.push(None);
            continue;
        };
        let mut orders = 0.0f64;
        let mut fits = true;
        for k in 0..NUM_KINDS {
            let n: usize = hands.iter().map(|h| h.0[k] as usize).sum();
            let r = unseen.0[k] as usize;
            if n > r {
                fits = false;
                break;
            }
            orders -= ln_fact(r - n);
        }
        held.push(fits.then_some(orders));
        if !fits {
            continue;
        }
        for f in 0..fills {
            let lines: Option<Vec<Line>> = seats
                .iter()
                .zip(&hands)
                .map(|(seat, h)| seat.story(h, &mut rng))
                .collect();
            let wall = lines
                .as_ref()
                .and_then(|l| assemble(&rec, &base, &seats, [&l[0], &l[1], &l[2]], &mut rng));
            match (lines, wall) {
                (Some(lines), Some(wall)) => {
                    slots.push((i, f, lines.iter().map(|l| l.log_mult - l.log_prop).sum()));
                    walls.push(wall);
                }
                _ => no_story += 1,
            }
        }
    }
    let story_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let weights = rec.log_weights(model, &walls);
    let replay_s = t1.elapsed().as_secs_f64();
    let mut story: Vec<Vec<Option<f64>>> = vec![vec![None; fills]; layouts.len()];
    for (&(i, f, terms), w) in slots.iter().zip(&weights.logw) {
        story[i][f] = w.map(|v| terms + v);
    }
    json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "key": "weigh", "fills": fills, "layouts": layouts.len(),
        "story": story, "held": held, "bad_digits": bad, "no_story": no_story,
        "walls": walls.len(), "calls": weights.calls, "single_calls": weights.single_calls,
        "marks": rec.marks,
        "seconds": { "story": story_s, "replay": replay_s },
    })
}

fn cmd_weigh(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let model = Model::new(net);
    let mut positions = load_positions(&args.text("positions"));
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (min_discards, max_discards) = (
        args.num("min_discards", 0usize),
        args.num("max_discards", usize::MAX),
    );
    positions.retain(|p| {
        p.id >= from && p.id < to && p.discards >= min_discards && p.discards <= max_discards
    });
    let dir = PathBuf::from(args.text("layouts"));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let (fills, seed) = (args.num("fills", 4usize).max(1), args.num("seed", 1u64));
    let todo: Vec<&Position> = positions
        .iter()
        .filter(|p| dir.join(format!("pos-{:05}.json", p.id)).exists())
        .filter(|p| !out.join(format!("pos-{:05}.json", p.id)).exists())
        .collect();
    let threads = args.threads();
    eprintln!(
        "weigh: {} of {} positions to do; {fills} stories a layout, {threads} threads",
        todo.len(),
        positions.len()
    );
    let done = AtomicUsize::new(0);
    let t0 = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        let v = match load_layouts(&dir, p.id) {
            Some(l) => weigh_position(p, &model, &l, fills, seed),
            None => json!({ "id": p.id, "discards": p.discards, "error": "no layouts" }),
        };
        let name = if v.get("error").is_some() {
            "err"
        } else {
            "pos"
        };
        write_atomic(&out.join(format!("{name}-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                t0.elapsed().as_secs_f64()
            );
        }
    });
}

/// The stored layouts of a key file: each half's `hands` (102 digits a layout).
fn load_key_hands(dirs: &[PathBuf], id: usize) -> Option<Vec<Vec<String>>> {
    let text = dirs
        .iter()
        .find_map(|d| std::fs::read_to_string(d.join(format!("pos-{id:05}.json"))).ok())?;
    let v: Value = serde_json::from_str(&text).ok()?;
    Some(
        v["halves"]
            .as_array()?
            .iter()
            .map(|h| {
                h["hands"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default()
            })
            .collect(),
    )
}

/// `plans_file=`: a JSON object, position id to the tile kinds its plans may
/// name (`{"502": [6, 10, 12]}`).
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

/// `chain_file=`: a JSON object, position id to its moves and each move's
/// plans so far (`{"502": {"12": [[10], [null]]}}`: after move 12, the plans
/// "tile 10 next" and "the model's own next discard"). `cmd=plan` then plays
/// each of them as it is and with every tile kind as one more step.
fn chains(path: &str) -> HashMap<usize, Vec<Chain>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    let bad = |what: &str| -> ! { fail(&format!("{path}: {what}")) };
    let Some(map) = v.as_object() else {
        bad("not a JSON object");
    };
    map.iter()
        .map(|(id, moves)| {
            let id: usize = id
                .parse()
                .unwrap_or_else(|_| bad("a position id is not a number"));
            let mut list: Vec<Chain> = moves
                .as_object()
                .unwrap_or_else(|| bad("a position needs an object of moves"))
                .iter()
                .map(|(mv, plans)| {
                    let mv: u16 = mv.parse().unwrap_or_else(|_| bad("a move is not a code"));
                    let plans = plans
                        .as_array()
                        .unwrap_or_else(|| bad("a move needs a list of plans"))
                        .iter()
                        .map(|plan| {
                            plan.as_array()
                                .unwrap_or_else(|| bad("a plan is a list of steps"))
                                .iter()
                                .map(|step| match step {
                                    Value::Null => None,
                                    k => Some(
                                        k.as_u64()
                                            .and_then(|k| u16::try_from(k).ok())
                                            .filter(|&k| usize::from(k) < NUM_KINDS)
                                            .unwrap_or_else(|| {
                                                bad("a step is a tile kind or null")
                                            }),
                                    ),
                                })
                                .collect()
                        })
                        .collect();
                    (mv, plans)
                })
                .collect();
            list.sort();
            (id, list)
        })
        .collect()
}

/// The settings of `cmd=ahead`.
struct AheadArgs {
    ahead: Ahead,
    /// Only these move codes (empty: every legal move).
    moves: Vec<u16>,
    /// At most this many layouts of each half.
    per_half: usize,
    /// Layouts a part file.
    chunk: usize,
    seed: u64,
    threads: usize,
    /// `cmd=plan`: the tile kinds a position's plans may name (`plans_file=`);
    /// a position left out takes every kind its seat holds.
    plan_sets: HashMap<usize, Vec<u16>>,
    /// `cmd=plan`: the plans already chosen, to be made one step longer
    /// (`chain_file=`); a position left out plays plans of one step.
    chains: HashMap<usize, Vec<Chain>>,
    /// `cmd=plan`: how the seat makes its free later choices (`later=top`: the
    /// network's top choice instead of a sampled one).
    later: Later,
}

/// A move and the plans chosen for it so far (`None`: a discard left to the model).
type Chain = (u16, Vec<Vec<Option<u16>>>);
/// A move's plans to make longer, as steps of the engine.
type Steps = Vec<Vec<Option<Action>>>;

impl AheadArgs {
    /// What a part file must have been made with to be used again.
    fn tag(&self) -> String {
        format!(
            "samples {} depth {:?} looks {} moves {:?} per_half {} chunk {} seed {}",
            self.ahead.samples,
            self.ahead.depth,
            self.ahead.looks,
            self.moves,
            self.per_half,
            self.chunk,
            self.seed
        )
    }
}

/// `cmd=ahead` for one position: every stored layout of the key played again,
/// each move once with the key's own player ([`play_move`]) and once with the
/// observer's later moves chosen by look-ahead ([`play_move_ahead`]), on the
/// same wall and the same seed, so the two are paired.
///
/// The key keeps each layout's hands, not its wall, so a wall is built for the
/// hands as in `weigh` (a story of the seats' hidden draws, the rest of the
/// wall shuffled); the old points are therefore played again here instead of
/// read from the key. The record's wall is replaced by a layout from the public
/// facts first, as in `run`, so nothing here reads a hidden tile of the real
/// deal. Finished parts are written as they come (`part-<id>-<n>.json`) and
/// read back after a restart.
fn ahead_position(
    p: &Position,
    model: &Model,
    hands: &[Vec<String>],
    cfg: &AheadArgs,
    out: &Path,
) -> Value {
    let t0 = Instant::now();
    let mut rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let obs = rec.observer;
    let fail_json = |why: String| json!({ "id": p.id, "discards": p.discards, "error": why });
    let mut r0 = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, 0, 7));
    match rec.free_layout(&mut r0, 20_000) {
        Some(w) => rec.wall = w,
        None => return fail_json("no layout fits the public facts".to_string()),
    }
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, 0, 13));
    let base = match Base::new(&rec, &mut rng) {
        Ok(b) => b,
        Err(e) => return fail_json(e),
    };
    let seats: [Seat; 3] =
        std::array::from_fn(|i| Seat::new(&rec, model, &base, (obs + 1 + i) % 4));
    let legal = rec.legal.clone();
    let codes: Vec<u16> = legal.iter().map(|a| a.code()).collect();
    let moves: Vec<Action> = legal
        .iter()
        .copied()
        .filter(|a| cfg.moves.is_empty() || cfg.moves.contains(&a.code()))
        .collect();
    if moves.is_empty() {
        return fail_json("none of moves= is legal here".to_string());
    }
    // A wall for every stored layout, in order, from one generator.
    let mut jobs: Vec<(usize, usize, State)> = Vec::new();
    let mut skipped: Vec<[usize; 2]> = Vec::new();
    for (half, list) in hands.iter().enumerate() {
        for (l, digits) in list.iter().enumerate().take(cfg.per_half) {
            let state = hands_of(digits).and_then(|h| {
                (0..20).find_map(|_| {
                    let lines: Vec<Line> = seats
                        .iter()
                        .zip(&h)
                        .map(|(seat, hand)| seat.story(hand, &mut rng))
                        .collect::<Option<_>>()?;
                    let wall = assemble(
                        &rec,
                        &base,
                        &seats,
                        [&lines[0], &lines[1], &lines[2]],
                        &mut rng,
                    )?;
                    rec.state_in(&wall)
                })
            });
            match state {
                Some(s) => jobs.push((half, l, s)),
                None => skipped.push([half, l]),
            }
        }
    }
    let setup_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let chunks: Vec<&[(usize, usize, State)]> = jobs.chunks(cfg.chunk.max(1)).collect();
    let tag = cfg.tag();
    let part = |c: usize| out.join(format!("part-{:05}-{c:04}.json", p.id));
    parallel(chunks.len(), cfg.threads, |c| {
        if part(c).exists() {
            return;
        }
        let rows: Vec<Value> = chunks[c]
            .iter()
            .map(|(half, l, state)| {
                let seed = keyed(cfg.seed, p.id as u64, *half as u64, 1000 + *l as u64);
                let plain: Vec<i32> = moves
                    .iter()
                    .map(|&mv| play_move(state, obs, mv, model, seed).expect("a legal move"))
                    .collect();
                let runs: Vec<AheadRun> = moves
                    .iter()
                    .map(|&mv| {
                        play_move_ahead(state, obs, mv, model, seed, &cfg.ahead)
                            .expect("a legal move")
                    })
                    .collect();
                json!({
                    "half": half, "layout": l, "plain": plain,
                    "ahead": runs.iter().map(|r| r.points).collect::<Vec<_>>(),
                    "looks": runs.iter().map(|r| r.looks).collect::<Vec<_>>(),
                    "changed": runs.iter().map(|r| r.changed).collect::<Vec<_>>(),
                    "picks": runs.iter().map(|r| r.picks).collect::<Vec<_>>(),
                })
            })
            .collect();
        write_atomic(&part(c), &json!({ "id": p.id, "tag": tag, "rows": rows }));
    });
    let play_s = t1.elapsed().as_secs_f64();
    let mut halves: Vec<Value> = (0..hands.len())
        .map(|_| {
            json!({
                "layouts": [], "plain": [], "ahead": [], "looks": [], "changed": [], "picks": [],
            })
        })
        .collect();
    for c in 0..chunks.len() {
        let text = std::fs::read_to_string(part(c))
            .unwrap_or_else(|e| fail(&format!("{}: {e}", part(c).display())));
        let v: Value = serde_json::from_str(&text)
            .unwrap_or_else(|e| fail(&format!("{}: {e}", part(c).display())));
        if v["tag"].as_str() != Some(tag.as_str()) {
            fail(&format!(
                "{} was made with other settings ({}); use another out= folder",
                part(c).display(),
                v["tag"]
            ));
        }
        for row in v["rows"].as_array().into_iter().flatten() {
            let h = &mut halves[row["half"].as_u64().unwrap_or(0) as usize];
            for (to, from) in [
                ("layouts", "layout"),
                ("plain", "plain"),
                ("ahead", "ahead"),
                ("looks", "looks"),
                ("changed", "changed"),
                ("picks", "picks"),
            ] {
                h[to]
                    .as_array_mut()
                    .expect("an array")
                    .push(row[from].clone());
            }
        }
    }
    json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "key": "ahead", "legal": codes,
        "moves": moves.iter().map(|a| a.code()).collect::<Vec<_>>(),
        "samples": cfg.ahead.samples, "depth": cfg.ahead.depth, "looks": cfg.ahead.looks,
        "halves": halves, "skipped": skipped, "marks": rec.marks,
        "threads": cfg.threads,
        "seconds": { "setup": setup_s, "play": play_s },
    })
}

/// `cmd=plan` for one position: every stored layout of the key played again,
/// each first move with the key's own player and with every two-move plan
/// ([`play_move_then`]: the first move, then one named tile at the seat's next
/// discard), on the same wall and seed. The plans are every tile kind the seat
/// holds. The walls are built as in [`ahead_position`]; nothing reads a hidden
/// tile of the real deal. Parts are written as they come (`plan-<id>-<n>.json`).
///
/// With a `chain_file=` entry for the position, the plans named there are
/// played instead, each as it is and with every tile kind as one more step
/// ([`play_move_plan`]), on the same walls and seeds as the run that chose
/// them: `halves[].chain` is `[layout][move][plan][0 = as it is, 1.. = longer]`.
fn plan_position(
    p: &Position,
    model: &Model,
    hands: &[Vec<String>],
    cfg: &AheadArgs,
    out: &Path,
) -> Value {
    let t0 = Instant::now();
    let mut rec = record_new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let obs = rec.observer;
    let fail_json = |why: String| json!({ "id": p.id, "discards": p.discards, "error": why });
    let mut r0 = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, 0, 7));
    match rec.free_layout(&mut r0, 20_000) {
        Some(w) => rec.wall = w,
        None => return fail_json("no layout fits the public facts".to_string()),
    }
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, 0, 13));
    let base = match Base::new(&rec, &mut rng) {
        Ok(b) => b,
        Err(e) => return fail_json(e),
    };
    let seats: [Seat; 3] =
        std::array::from_fn(|i| Seat::new(&rec, model, &base, (obs + 1 + i) % 4));
    let legal = rec.legal.clone();
    let codes: Vec<u16> = legal.iter().map(|a| a.code()).collect();
    let moves: Vec<Action> = legal
        .iter()
        .copied()
        .filter(|a| cfg.moves.is_empty() || cfg.moves.contains(&a.code()))
        .collect();
    if moves.is_empty() {
        return fail_json("none of moves= is legal here".to_string());
    }
    // The plans: a discard of every tile kind in the seat's hand.
    // (a discard's code is its tile kind)
    let held = rec.state.hand(obs);
    let set = cfg.plan_sets.get(&p.id);
    let plans: Vec<Action> = (0..NUM_KINDS)
        .filter(|&k| held.0[k] > 0)
        .filter(|&k| set.is_none_or(|s| s.contains(&(k as u16))))
        .filter_map(|k| Action::from_code(k as u16))
        .filter(|a| matches!(a, Action::Discard(_)))
        .collect();
    let mut jobs: Vec<(usize, usize, State)> = Vec::new();
    let mut skipped: Vec<[usize; 2]> = Vec::new();
    for (half, list) in hands.iter().enumerate() {
        for (l, digits) in list.iter().enumerate().take(cfg.per_half) {
            let state = hands_of(digits).and_then(|h| {
                (0..20).find_map(|_| {
                    let lines: Vec<Line> = seats
                        .iter()
                        .zip(&h)
                        .map(|(seat, hand)| seat.story(hand, &mut rng))
                        .collect::<Option<_>>()?;
                    let wall = assemble(
                        &rec,
                        &base,
                        &seats,
                        [&lines[0], &lines[1], &lines[2]],
                        &mut rng,
                    )?;
                    rec.state_in(&wall)
                })
            });
            match state {
                Some(s) => jobs.push((half, l, s)),
                None => skipped.push([half, l]),
            }
        }
    }
    let setup_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let chunks: Vec<&[(usize, usize, State)]> = jobs.chunks(cfg.chunk.max(1)).collect();
    // The plans to make one step longer, as moves and steps of the engine.
    let step = |k: &Option<u16>| k.map(|k| Action::from_code(k).expect("a tile kind"));
    let chain: Option<Vec<(Action, Steps)>> = cfg.chains.get(&p.id).map(|c| {
        c.iter()
            .filter_map(|(mv, plans)| {
                let mv = legal.iter().copied().find(|a| a.code() == *mv)?;
                Some((
                    mv,
                    plans.iter().map(|x| x.iter().map(step).collect()).collect(),
                ))
            })
            .collect()
    });
    // (a part made for other plans must not be read back as this run's)
    let mut tag = match set {
        Some(s) => format!("plan {} plans {s:?}", cfg.tag()),
        None => format!("plan {}", cfg.tag()),
    };
    if let Some(c) = cfg.chains.get(&p.id) {
        tag.push_str(&format!(" chain {c:?}"));
    }
    if cfg.later == Later::Top {
        tag.push_str(" later top");
    }
    let part = |c: usize| out.join(format!("plan-{:05}-{c:04}.json", p.id));
    parallel(chunks.len(), cfg.threads, |c| {
        if part(c).exists() {
            return;
        }
        let rows: Vec<Value> = chunks[c]
            .iter()
            .map(|(half, l, state)| {
                let seed = keyed(cfg.seed, p.id as u64, *half as u64, 1000 + *l as u64);
                if let Some(chain) = &chain {
                    // Each plan as it is, then with every tile kind as one more step.
                    let longer: Vec<Vec<Vec<i32>>> = chain
                        .iter()
                        .map(|(mv, plans_so_far)| {
                            plans_so_far
                                .iter()
                                .map(|so_far| {
                                    let run = |plan: &[Option<Action>]| {
                                        play_move_plan_with(
                                            state, obs, *mv, plan, cfg.later, model, seed,
                                        )
                                        .expect("a legal move")
                                        .0
                                    };
                                    let mut plan = so_far.clone();
                                    let mut out = vec![run(&plan)];
                                    for &t in &plans {
                                        plan.push(Some(t));
                                        out.push(run(&plan));
                                        plan.pop();
                                    }
                                    out
                                })
                                .collect()
                        })
                        .collect();
                    return json!({ "half": half, "layout": l, "chain": longer });
                }
                // (points, and whether the plan's tile was thrown)
                let run = |mv: Action, then: Option<Action>| {
                    let plan: Vec<Option<Action>> = then.map(Some).into_iter().collect();
                    let (points, done) =
                        play_move_plan_with(state, obs, mv, &plan, cfg.later, model, seed)
                            .expect("a legal move");
                    (points, then.is_some() && done == plan.len())
                };
                let plain: Vec<i32> = moves.iter().map(|&mv| run(mv, None).0).collect();
                let then: Vec<Vec<(i32, bool)>> = moves
                    .iter()
                    .map(|&mv| plans.iter().map(|&t| run(mv, Some(t))).collect())
                    .collect();
                json!({
                    "half": half, "layout": l, "plain": plain,
                    "then": then.iter().map(|v| v.iter().map(|x| x.0).collect::<Vec<_>>()).collect::<Vec<_>>(),
                    "used": then.iter().map(|v| v.iter().map(|x| u8::from(x.1)).collect::<Vec<_>>()).collect::<Vec<_>>(),
                })
            })
            .collect();
        write_atomic(&part(c), &json!({ "id": p.id, "tag": tag, "rows": rows }));
    });
    let play_s = t1.elapsed().as_secs_f64();
    let fields: &[(&str, &str)] = if chain.is_some() {
        &[("layouts", "layout"), ("chain", "chain")]
    } else {
        &[
            ("layouts", "layout"),
            ("plain", "plain"),
            ("then", "then"),
            ("used", "used"),
        ]
    };
    let mut halves: Vec<Value> = (0..hands.len())
        .map(|_| {
            Value::Object(
                fields
                    .iter()
                    .map(|(to, _)| (to.to_string(), json!([])))
                    .collect(),
            )
        })
        .collect();
    for c in 0..chunks.len() {
        let text = std::fs::read_to_string(part(c))
            .unwrap_or_else(|e| fail(&format!("{}: {e}", part(c).display())));
        let v: Value = serde_json::from_str(&text)
            .unwrap_or_else(|e| fail(&format!("{}: {e}", part(c).display())));
        if v["tag"].as_str() != Some(tag.as_str()) {
            fail(&format!(
                "{} was made with other settings ({}); use another out= folder",
                part(c).display(),
                v["tag"]
            ));
        }
        for row in v["rows"].as_array().into_iter().flatten() {
            let h = &mut halves[row["half"].as_u64().unwrap_or(0) as usize];
            for (to, from) in fields {
                h[*to]
                    .as_array_mut()
                    .expect("an array")
                    .push(row[*from].clone());
            }
        }
    }
    json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "key": if chain.is_some() { "chain" } else { "plan" }, "legal": codes,
        "moves": moves.iter().map(|a| a.code()).collect::<Vec<_>>(),
        "plans": plans.iter().map(|a| a.code()).collect::<Vec<_>>(),
        "chain": cfg.chains.get(&p.id).map(|c| {
            c.iter()
                .filter(|(mv, _)| codes.contains(mv))
                .map(|(mv, so_far)| json!({ "move": mv, "plans": so_far }))
                .collect::<Vec<_>>()
        }),
        "halves": halves, "skipped": skipped, "marks": rec.marks,
        "later": if cfg.later == Later::Top { "top" } else { "sampled" },
        "threads": cfg.threads,
        "seconds": { "setup": setup_s, "play": play_s },
    })
}

/// `cmd=ahead`: the key's stored layouts played again with a better player in
/// the deciding seat ([`ahead_position`]). `ids=` names the positions, done in
/// that order; `key=` the key's folders (`;` between them); `samples=`,
/// `depth=` (`full`: the look-ahead plays to the end of the hand) and `looks=`
/// set the look-ahead; `moves=` and `per_half=` cut the work for a trial.
/// `cmd=plan` takes the same options (the look-ahead's are unused) and plays
/// two-move plans instead ([`plan_position`]); `plans_file=` names the tile
/// kinds each position's plans may use ([`plan_sets`]), and `chain_file=` the
/// plans to make one step longer ([`chains`]; needs its own `out=` folder).
/// `later=top` (plan only, its own `out=` folder): the seat's free later
/// choices are the network's top choice instead of a sampled one
/// ([`Later::Top`]); the other seats are sampled as before.
fn cmd_ahead(args: &Args) {
    let net =
        Arc::new(Mlp::load(args.text("net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    // (an option left out is an empty one here)
    let opt = |k: &str| args.0.get(k).cloned().unwrap_or_default();
    let depth = match opt("depth").as_str() {
        "full" => None,
        "" => Some(8),
        d => Some(
            d.parse()
                .unwrap_or_else(|_| fail(&format!("bad depth={d}"))),
        ),
    };
    let codes = |k: &str| -> Vec<u16> {
        opt(k)
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap_or_else(|_| fail(&format!("bad {k}: {s}"))))
            .collect()
    };
    let cfg = AheadArgs {
        ahead: Ahead {
            samples: args.num("samples", 8usize).max(1),
            depth,
            looks: args.num("looks", usize::MAX),
        },
        moves: codes("moves"),
        per_half: args.num("per_half", usize::MAX),
        chunk: args.num("chunk", 8usize).max(1),
        seed: args.num("seed", 1u64),
        threads: args.threads(),
        plan_sets: match opt("plans_file").as_str() {
            "" => HashMap::new(),
            path => plan_sets(path),
        },
        chains: match opt("chain_file").as_str() {
            "" => HashMap::new(),
            path => chains(path),
        },
        later: match opt("later").as_str() {
            "" | "sampled" => Later::Sampled,
            "top" => Later::Top,
            other => fail(&format!("bad later={other} (sampled or top)")),
        },
    };
    if let Some(d) = cfg.ahead.depth {
        if let Err(e) = mahjong_search::pimc::LeafValue::new(Arc::clone(&net), d) {
            fail(&format!("depth={d} needs a value head: {e}"));
        }
    }
    let model = Model::new(net);
    let positions = load_positions(&args.text("positions"));
    let dirs: Vec<PathBuf> = args
        .text("key")
        .split(';')
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .collect();
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
    let ids: Vec<usize> = codes("ids").into_iter().map(usize::from).collect();
    let plan = args.text("cmd") == "plan";
    eprintln!(
        "ahead: {} positions, {} threads; {}",
        ids.len(),
        cfg.threads,
        cfg.tag()
    );
    let t0 = Instant::now();
    for id in ids {
        let file = out.join(format!("pos-{id:05}.json"));
        if file.exists() {
            continue;
        }
        let Some(p) = positions.iter().find(|p| p.id == id) else {
            eprintln!("  position {id}: not in positions=");
            continue;
        };
        let v = match load_key_hands(&dirs, id) {
            Some(h) if plan => plan_position(p, &model, &h, &cfg, &out),
            Some(h) => ahead_position(p, &model, &h, &cfg, &out),
            None => json!({ "id": id, "error": "no key file with hands" }),
        };
        let name = if v.get("error").is_some() {
            "err"
        } else {
            "pos"
        };
        write_atomic(&out.join(format!("{name}-{id:05}.json")), &v);
        eprintln!("  position {id} done, {:.0} s", t0.elapsed().as_secs_f64());
    }
}

fn main() {
    let args = Args::parse();
    SHAPE.store(
        args.num("shape", 0.4f64).clamp(0.0, 0.95).to_bits(),
        Ordering::Relaxed,
    );
    // The key (`run`, `weigh`) does not read the mark unless told to; the other
    // commands test the seats' own factors, which hold as they are only with the mark.
    let marks = args.num(
        "marks",
        u8::from(!matches!(
            args.text("cmd").as_str(),
            "run" | "weigh" | "ahead" | "plan"
        )),
    ) != 0;
    MARKS.store(marks, Ordering::Relaxed);
    OVER.store(args.num("over", 4usize).max(1), Ordering::Relaxed);
    match args.text("cmd").as_str() {
        "cuts" => cmd_cuts(&args),
        "exact" => cmd_exact(&args),
        "probe" => cmd_probe(&args),
        "pop" => cmd_pop(&args),
        "run" => cmd_run(&args),
        "walk" => cmd_walk(&args),
        "carry" => cmd_carry(&args),
        "diff" => cmd_diff(&args),
        "rank" => cmd_rank(&args),
        "weigh" => cmd_weigh(&args),
        "ahead" | "plan" => cmd_ahead(&args),
        other => fail(&format!("unknown cmd={other}")),
    }
}
