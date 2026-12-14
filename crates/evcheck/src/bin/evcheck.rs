//! The range-EV check's command line
//! (`docs/study-results/2026-12-12-ev-accuracy.md`, "How to reproduce").
//!
//! ```text
//! evcheck positions net=<net.mjnn> out=<positions.jsonl> [n=1000] [seed=20261210] [call=20] [threads=T]
//! evcheck run       net=<net.mjnn> belief=<belief.mjnn> positions=<file> out=<dir>
//!                   [layouts=128] [halves=2] [burn=5000] [thin=100] [seeds=8] [seed=1]
//!                   [from=0] [to=N] [threads=T]
//!                   [sampler=walk|seq] [cold=2000] [moves=10] [keep=80] [focus=0]
//! evcheck validate  net=<net.mjnn> positions=<file> out=<dir> [samples=128] [burn=5000] [thin=100]
//!                   [cold=6000] [coldburn=20000] [beta=0.3] [beta2=0.7] [ev=1] [seed=1]
//!                   [from=0] [to=N] [threads=T]
//! evcheck score     net=<net.mjnn> old=<old.mjnn> belief=<belief.mjnn> positions=<file> out=<dir>
//!                   [seeds=2] [vsamples=32] [seed=1] [from=0] [to=N] [threads=T]
//! ```
//! `score` prices the same positions with the app's other searches, for the EV
//! accuracy study (`docs/study-results/2026-12-12-ev-accuracy.md`): the `expert`
//! search, and a one-round look-ahead read by the value head of `net` (the
//! distilled head) and of `old` (the network's own head); it times one plain
//! decision of each, and of the `steady` search, on one thread.
//! `run` takes its layouts from the plain walk from the real wall (`sampler=walk`,
//! the default, with `burn` and `thin`), or from the sampler that starts without
//! the real wall (`sampler=seq`, `mahjong_evcheck::seq`: `layouts` particles,
//! `cold`, `moves` and `thin` steps, `keep` per cent, `focus` of the moves on
//! the seat that acted; `burn` unused). Each half
//! is one run of the sampler; with `seq` a half also carries the run's `log_z`,
//! `ess`, `lineages` and `stages`.
//! `threads` defaults to `HKQ_THREADS`, else 1. `run` and `validate` write one
//! file a position (`pos-00012.json`) and skip the positions already written,
//! so the same command resumes a stopped run.

use mahjong_app_api::solver::{ranked, ranked_with, search_spec, SearchSpec};
use mahjong_evcheck::playout::play_move;
use mahjong_evcheck::positions::{draw_position, Position};
use mahjong_evcheck::seq::{seq_sample, SeqSpec};
use mahjong_evcheck::{keyed, record_walk, Model, Record, RecordTarget, Walk};
use mahjong_hk::{Action, RuleSet, State};
use mahjong_search::net::top_actions;
use mahjong_search::{Analysis, BeliefModel, LeafValue, Mlp};
use mahjong_tiles::Tile;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct Args(HashMap<String, String>);

impl Args {
    fn parse() -> (String, Args) {
        let mut it = std::env::args().skip(1);
        let cmd = it.next().unwrap_or_default();
        let mut m = HashMap::new();
        for a in it {
            match a.split_once('=') {
                Some((k, v)) => {
                    m.insert(k.to_string(), v.to_string());
                }
                None => fail(&format!("argument {a:?} is not key=value")),
            }
        }
        (cmd, Args(m))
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
    eprintln!("evcheck: {msg}");
    std::process::exit(2);
}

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

// ----- positions ---------------------------------------------------------------

fn cmd_positions(args: &Args) {
    let model = Model::new(load_net(&args.text("net")));
    let n: usize = args.num("n", 1000);
    let seed: u64 = args.num("seed", 20261210);
    let call: u64 = args.num("call", 20);
    let threads = args.threads();
    let out = args.text("out");
    let mut kept: Vec<Position> = Vec::new();
    let mut hands = 0u64;
    // Hands in index order, a batch at a time, so the result does not depend on
    // the number of threads.
    while kept.len() < n {
        let batch = (threads * 16).max(64);
        let slots: Vec<Mutex<Option<Position>>> = (0..batch).map(|_| Mutex::new(None)).collect();
        parallel(batch, threads, |i| {
            *slots[i].lock().unwrap() = draw_position(&model, seed, hands + i as u64, call);
        });
        for slot in slots {
            if let Some(mut p) = slot.into_inner().unwrap() {
                if kept.len() < n {
                    p.id = kept.len();
                    kept.push(p);
                }
            }
        }
        hands += batch as u64;
    }
    let last = kept.last().map_or(0, |p| p.hand);
    let mut f = std::fs::File::create(&out).expect("create");
    for p in &kept {
        writeln!(f, "{}", p.to_json()).expect("write");
    }
    let calls = kept.iter().filter(|p| p.call).count();
    eprintln!(
        "{} positions from hands 0..={last} (seed {seed}); {calls} call decisions",
        kept.len()
    );
}

// ----- shared -------------------------------------------------------------------

fn record_of(p: &Position) -> Record {
    Record::new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)))
}

/// The tiles at the positions any seat has drawn: equal for two layouts that
/// differ only in the order of the undrawn wall.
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

/// The three opponents' concealed hands (in seat order after the observer), 34
/// counts each.
fn opp_hands(state: &State, observer: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(3 * 34);
    for k in 1..4 {
        v.extend(state.hand((observer + k) % 4).0);
    }
    v
}

/// The share of the opponents' concealed tiles that differ between two layouts
/// (0: the same three hands; 1: no tile in common seat by seat).
fn hand_distance(a: &[u8], b: &[u8]) -> f64 {
    let total: u32 = a.iter().map(|&x| x as u32).sum();
    let diff: u32 = a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u32).sum();
    diff as f64 / (2 * total.max(1)) as f64
}

fn mean(x: impl Iterator<Item = f64>) -> f64 {
    let (mut n, mut t) = (0usize, 0.0);
    for v in x {
        n += 1;
        t += v;
    }
    t / n.max(1) as f64
}

/// The mixing measure of two walks from the real layout (`a`, `b`: the
/// opponents' hands of their samples; `truth`: the real ones). On self-play the
/// real layout is itself a draw from the posterior, so if the walks have
/// forgotten their start, a sample is as far from the real layout as from a
/// sample of the other walk. Walks still tied to their start are closer to the
/// real layout than to each other.
fn mix_json(truth: &[u8], a: &[Vec<u8>], b: &[Vec<u8>]) -> Value {
    let lag = |x: &[Vec<u8>], l: usize| {
        mean((0..x.len().saturating_sub(l)).map(|k| hand_distance(&x[k], &x[k + l])))
    };
    let lags: Vec<f64> = [1usize, 2, 4, 8, 16, 32]
        .iter()
        .map(|&l| (lag(a, l) + lag(b, l)) / 2.0)
        .collect();
    json!({
        "truth_a": mean(a.iter().map(|h| hand_distance(truth, h))),
        "truth_b": mean(b.iter().map(|h| hand_distance(truth, h))),
        "a_b": mean(a.iter().zip(b).map(|(x, y)| hand_distance(x, y))),
        "lag": lags,
    })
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

/// Every legal move played out in `state` with the same seed: points a move.
fn play_all(state: &State, rec: &Record, model: &Model, seed: u64) -> Vec<i32> {
    rec.legal
        .iter()
        .map(|&mv| play_move(state, rec.observer, mv, model, seed).expect("a legal move"))
        .collect()
}

// ----- run ----------------------------------------------------------------------

struct RunCfg {
    layouts: usize,
    halves: usize,
    burn: usize,
    thin: usize,
    seeds: usize,
    seed: u64,
    /// `sampler=seq`: the sampler of `mahjong_evcheck::seq` instead of the walk.
    seq: Option<SeqSpec>,
}

fn run_position(p: &Position, model: &Model, belief: &Arc<BeliefModel>, cfg: &RunCfg) -> Value {
    let rec = record_of(p);
    let net = model.net();
    let obs = rec.observer;
    let legal = rec.legal.clone();
    let logp = model.log_probs(&rec.state, &legal);
    let net_scores = net.scores(&rec.state, &legal);
    let value = LeafValue::new(Arc::clone(net), 0)
        .map(|l| l.points(&rec.state, obs))
        .ok();
    let true_logw = rec.log_weight(model, &rec.wall);

    let mut halves = Vec::new();
    let mut half_hands: Vec<Vec<Vec<u8>>> = Vec::new();
    let (mut walk_s, mut play_s) = (0.0f64, 0.0f64);
    for half in 0..cfg.halves {
        let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, half as u64, 11));
        if let Some(spec) = &cfg.seq {
            let t = Instant::now();
            let run = seq_sample(&rec, model, spec, &mut rng).unwrap_or_else(|| {
                fail(&format!("position {}: the sampler found no layout", p.id))
            });
            walk_s += t.elapsed().as_secs_f64();
            let mut points: Vec<Vec<i32>> = Vec::with_capacity(run.walls.len());
            let mut distinct: HashSet<Vec<u8>> = HashSet::new();
            let mut hands = Vec::with_capacity(run.walls.len());
            for (l, wall) in run.walls.iter().enumerate() {
                let state = rec.state_in(wall).expect("a kept layout is consistent");
                hands.push(opp_hands(&state, obs));
                let t = Instant::now();
                let seed = keyed(cfg.seed, p.id as u64, half as u64, 1000 + l as u64);
                points.push(play_all(&state, &rec, model, seed));
                play_s += t.elapsed().as_secs_f64();
                distinct.insert(drawn_part(&rec, wall));
            }
            half_hands.push(hands);
            halves.push(json!({
                "stats": {
                    "steps": run.stats.steps, "noops": run.stats.noops, "bonus": run.stats.bonus,
                    "weighed": run.stats.weighed, "accepted": run.stats.accepted, "evals": run.evals,
                },
                "distinct": distinct.len(),
                "logw": run.logw,
                "dist": run.walls.iter().map(|w| (distance(&rec, w) * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                "points": points,
                "log_z": run.log_z,
                "ess": run.ess,
                "lineages": run.lineages,
                "stages": run.stages,
            }));
            continue;
        }
        let mut walk = record_walk(&rec, model);
        let t = Instant::now();
        walk.steps(cfg.burn, &mut rng);
        walk_s += t.elapsed().as_secs_f64();
        let mut points: Vec<Vec<i32>> = Vec::with_capacity(cfg.layouts);
        let mut logw = Vec::with_capacity(cfg.layouts);
        let mut dist = Vec::with_capacity(cfg.layouts);
        let mut distinct: HashSet<Vec<u8>> = HashSet::new();
        let mut hands = Vec::with_capacity(cfg.layouts);
        for l in 0..cfg.layouts {
            let t = Instant::now();
            walk.steps(cfg.thin, &mut rng);
            walk.reshuffle(&mut rng);
            walk_s += t.elapsed().as_secs_f64();
            let state = rec
                .state_in(&walk.wall)
                .expect("a kept layout is consistent");
            hands.push(opp_hands(&state, obs));
            let t = Instant::now();
            let seed = keyed(cfg.seed, p.id as u64, half as u64, 1000 + l as u64);
            points.push(play_all(&state, &rec, model, seed));
            play_s += t.elapsed().as_secs_f64();
            logw.push(walk.logw);
            dist.push((distance(&rec, &walk.wall) * 1000.0).round() / 1000.0);
            distinct.insert(drawn_part(&rec, &walk.wall));
        }
        half_hands.push(hands);
        halves.push(json!({
            "stats": stats_json(&walk),
            "distinct": distinct.len(),
            "logw": logw,
            "dist": dist,
            "points": points,
        }));
    }

    // The stated EV: the app's own call, `mahjong_app_api::solver::ranked`.
    let t = Instant::now();
    let stop = Arc::new(AtomicBool::new(false));
    let top3 = top_actions(net, &rec.state, 3);
    let mut stated = Vec::new();
    let mut hint_same = true;
    for k in 0..cfg.seeds {
        let seed = keyed(cfg.seed, p.id as u64, k as u64, 77);
        let all = ranked(net, Some(belief), &rec.state, seed, None, &legal, &stop);
        let find = |a: Action| all.analysis.moves.iter().find(|m| m.action == a);
        let means: Vec<f64> = legal
            .iter()
            .map(|&a| find(a).map_or(f64::NAN, |m| m.mean))
            .collect();
        let ses: Vec<f64> = legal
            .iter()
            .map(|&a| find(a).map_or(f64::NAN, |m| m.ci95 / 1.96))
            .collect();
        // What the hint lists: the search with no forced-in move.
        let hint = ranked(net, Some(belief), &rec.state, seed, None, &[], &stop);
        for m in &hint.analysis.moves {
            if find(m.action).map(|x| x.mean) != Some(m.mean) {
                hint_same = false;
            }
        }
        stated.push(json!({
            "seed": seed,
            "complete": all.complete && hint.complete,
            "mean": means,
            "se": ses,
            "hint": hint.analysis.moves.iter().map(|m| json!([m.action.code(), m.mean])).collect::<Vec<_>>(),
        }));
    }
    let stated_s = t.elapsed().as_secs_f64();

    json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "wall_left": rec.state.wall_remaining(),
        "legal": codes(&legal),
        "win_legal": legal.iter().any(|a| matches!(a, Action::Win | Action::SelfDrawnWin)),
        "model_logp": logp,
        "net_scores": net_scores,
        "net_value": value,
        "net_top3": codes(&top3),
        "true_logw": true_logw,
        "hidden_drawn": rec.hidden_drawn.len(),
        "undrawn": rec.undrawn.len(),
        "halves": halves,
        "mix": if half_hands.len() >= 2 {
            mix_json(&opp_hands(&rec.state, obs), &half_hands[0], &half_hands[1])
        } else {
            Value::Null
        },
        "stated": stated,
        "hint_same_as_all": hint_same,
        "seconds": { "walk": walk_s, "play": play_s, "stated": stated_s },
    })
}

fn cmd_run(args: &Args) {
    let model = Model::new(load_net(&args.text("net")));
    let belief = Arc::new(
        BeliefModel::load(args.text("belief")).unwrap_or_else(|e| fail(&format!("belief: {e}"))),
    );
    let positions = load_positions(&args.text("positions"));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).expect("out dir");
    let cfg = RunCfg {
        layouts: args.num("layouts", 128),
        halves: args.num("halves", 2),
        burn: args.num("burn", 5000),
        thin: args.num("thin", 100),
        seeds: args.num("seeds", 8),
        seed: args.num("seed", 1),
        seq: match args.0.get("sampler").map(String::as_str) {
            None | Some("walk") => None,
            Some("seq") => Some(SeqSpec {
                particles: args.num("layouts", 128),
                cold: args.num("cold", 2000),
                moves: args.num("moves", 10),
                thin: args.num("thin", 100),
                resample: 0.5,
                keep: args.num::<f64>("keep", 80.0) / 100.0,
                focus: args.num("focus", 0),
            }),
            Some(other) => fail(&format!("sampler={other}: walk or seq")),
        },
    };
    let from: usize = args.num("from", 0);
    let to: usize = args.num("to", positions.len()).min(positions.len());
    let todo: Vec<&Position> = positions[from..to]
        .iter()
        .filter(|p| !out.join(format!("pos-{:05}.json", p.id)).exists())
        .collect();
    eprintln!(
        "run: {} of {} positions to do; {} x {} layouts, burn {}, thin {}, {} seeds, {} threads",
        todo.len(),
        to - from,
        cfg.halves,
        cfg.layouts,
        cfg.burn,
        cfg.thin,
        cfg.seeds,
        args.threads()
    );
    let done = AtomicUsize::new(0);
    let start = Instant::now();
    parallel(todo.len(), args.threads(), |i| {
        let p = todo[i];
        let v = run_position(p, &model, &belief, &cfg);
        write_atomic(&out.join(format!("pos-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(10) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                start.elapsed().as_secs_f64()
            );
        }
    });
}

// ----- score --------------------------------------------------------------------

/// The value-head look-ahead: every move's samples played to the player's next
/// decision and read there by the value head (`leaf_depth` 0).
fn lookahead_spec(samples: usize) -> SearchSpec {
    SearchSpec {
        candidates: 3,
        samples,
        rollout: "fast".into(),
        leaf_depth: Some(0),
        z: 2.0,
    }
}

/// The move a search plays on one seed: `Analysis::choose(z)` over the moves the search lists
/// (the plain decision's own candidates), not over every legal move forced in for the labels.
fn played_move(analysis: &Analysis, listed: &[Action], z: f64) -> Action {
    let mut live = analysis.clone();
    live.moves.retain(|m| listed.contains(&m.action));
    live.choose(z)
}

struct ScoreCfg {
    seeds: usize,
    seed: u64,
    lookahead: SearchSpec,
}

/// One position: per search, its mean for every legal move on `seeds` seeds (every
/// legal move forced in, as the labels' stated EV) and the seconds of one plain
/// decision (no move forced in: what the app runs).
fn score_position(
    p: &Position,
    app: &Arc<Mlp>,
    old: &Arc<Mlp>,
    belief: &Arc<BeliefModel>,
    cfg: &ScoreCfg,
) -> Value {
    let rec = record_of(p);
    let legal = rec.legal.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let searches: [(&str, &Arc<Mlp>, &SearchSpec, u64); 4] = [
        ("expert", app, search_spec("expert"), 81),
        ("look_distilled", app, &cfg.lookahead, 82),
        ("look_old", old, &cfg.lookahead, 83),
        ("steady", app, search_spec("steady"), 84),
    ];
    let mut out = serde_json::Map::new();
    for (name, net, spec, tag) in searches {
        let mut means = Vec::new();
        let mut played = Vec::new();
        let t = Instant::now();
        let seed = keyed(cfg.seed, p.id as u64, 99, tag);
        let plain = ranked_with(spec, net, Some(belief), &rec.state, seed, None, &[], &stop);
        let secs = t.elapsed().as_secs_f64();
        let listed: Vec<Action> = plain.analysis.moves.iter().map(|m| m.action).collect();
        // The steady search's numbers are the labels' own; only time it.
        let seeds = if name == "steady" { 0 } else { cfg.seeds };
        for k in 0..seeds {
            let seed = keyed(cfg.seed, p.id as u64, k as u64, tag);
            let r = ranked_with(
                spec,
                net,
                Some(belief),
                &rec.state,
                seed,
                None,
                &legal,
                &stop,
            );
            let row: Vec<f64> = legal
                .iter()
                .map(|&a| {
                    r.analysis
                        .moves
                        .iter()
                        .find(|m| m.action == a)
                        .map_or(f64::NAN, |m| m.mean)
                })
                .collect();
            means.push(row);
            played.push(played_move(&r.analysis, &listed, spec.z).code());
        }
        out.insert(
            name.into(),
            json!({
                "mean": means,
                "played": played,
                "decision_seconds": secs,
                "listed": plain.analysis.moves.iter().map(|m| m.action.code()).collect::<Vec<_>>(),
            }),
        );
    }
    let t = Instant::now();
    let value_old = LeafValue::new(Arc::clone(old), 0)
        .map(|l| l.points(&rec.state, rec.observer))
        .ok();
    let value_secs = t.elapsed().as_secs_f64();
    json!({
        "id": p.id,
        "legal": codes(&legal),
        "searches": out,
        "value_old": value_old,
        "value_seconds": value_secs,
    })
}

fn cmd_score(args: &Args) {
    let app = load_net(&args.text("net"));
    let old = load_net(&args.text("old"));
    let belief = Arc::new(
        BeliefModel::load(args.text("belief")).unwrap_or_else(|e| fail(&format!("belief: {e}"))),
    );
    let positions = load_positions(&args.text("positions"));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).expect("out dir");
    let cfg = ScoreCfg {
        seeds: args.num("seeds", 2),
        seed: args.num("seed", 1),
        lookahead: lookahead_spec(args.num("vsamples", 32)),
    };
    let from: usize = args.num("from", 0);
    let to: usize = args.num("to", positions.len()).min(positions.len());
    let todo: Vec<&Position> = positions[from..to]
        .iter()
        .filter(|p| !out.join(format!("score-{:05}.json", p.id)).exists())
        .collect();
    eprintln!(
        "score: {} of {} positions to do; {} seeds, {} threads",
        todo.len(),
        to - from,
        cfg.seeds,
        args.threads()
    );
    let done = AtomicUsize::new(0);
    let start = Instant::now();
    parallel(todo.len(), args.threads(), |i| {
        let p = todo[i];
        let v = score_position(p, &app, &old, &belief, &cfg);
        write_atomic(&out.join(format!("score-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(20) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                start.elapsed().as_secs_f64()
            );
        }
    });
}

// ----- validate -----------------------------------------------------------------

/// Sums over the samples of one walk: per opponent seat and tile kind, the
/// weighted share of samples in which the seat holds the kind, and the weighted
/// mean count; per legal move the weighted mean points.
struct Tally {
    logw: Vec<f64>,
    hold: Vec<Vec<f64>>,
    points: Vec<Vec<i32>>,
}

fn tally_json(t: &Tally, power: f64) -> Value {
    // Importance weights w^power, normalised (power 0: equal weights).
    let top = t.logw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = t.logw.iter().map(|&l| (power * (l - top)).exp()).collect();
    let sum: f64 = w.iter().sum();
    let ess = sum * sum / w.iter().map(|x| x * x).sum::<f64>();
    let cells = t.hold.first().map_or(0, |h| h.len());
    let hold: Vec<f64> = (0..cells)
        .map(|c| t.hold.iter().zip(&w).map(|(h, w)| h[c] * w).sum::<f64>() / sum)
        .collect();
    let moves = t.points.first().map_or(0, |p| p.len());
    let ev: Vec<f64> = (0..moves)
        .map(|m| {
            t.points
                .iter()
                .zip(&w)
                .map(|(p, w)| p[m] as f64 * w)
                .sum::<f64>()
                / sum
        })
        .collect();
    json!({ "ess": ess, "hold": hold, "ev": ev })
}

/// Per opponent (in seat order after the observer) and tile kind: 1 if the seat
/// holds at least one tile of the kind in its concealed hand.
fn hold_cells(state: &State, observer: usize) -> Vec<f64> {
    opp_hands(state, observer)
        .iter()
        .map(|&c| (c > 0) as u8 as f64)
        .collect()
}

struct ValCfg {
    samples: usize,
    burn: usize,
    thin: usize,
    cold: usize,
    cold_burn: usize,
    beta: f64,
    beta2: f64,
    ev: bool,
    seed: u64,
}

fn validate_position(p: &Position, model: &Model, cfg: &ValCfg) -> Value {
    let rec = record_of(p);
    let obs = rec.observer;
    let true_logw = rec
        .log_weight(model, &rec.wall)
        .expect("the real wall has weight");
    let truth = hold_cells(&rec.state, obs);
    // Which cells are open questions: kinds the observer has not seen all four of.
    let unseen = rec.state.unseen(obs);
    let open: Vec<bool> = (0..3 * 34).map(|c| unseen.0[c % 34] > 0).collect();

    // (name, exponent of the target, steps at exponent 0 first)
    let plans: [(&str, f64, usize); 7] = [
        ("plain_a", 1.0, 0),
        ("plain_b", 1.0, 0),
        ("temper_a", cfg.beta, 0),
        ("temper_b", cfg.beta, 0),
        ("mild_a", cfg.beta2, 0),
        ("mild_b", cfg.beta2, 0),
        ("cold", 1.0, cfg.cold),
    ];
    let real = opp_hands(&rec.state, obs);
    let mut kept_hands: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut out = serde_json::Map::new();
    let mut seconds = 0.0;
    for (w, &(name, beta, cold)) in plans.iter().enumerate() {
        let t0 = Instant::now();
        let mut rng = ChaCha8Rng::seed_from_u64(keyed(cfg.seed, p.id as u64, w as u64, 23));
        let mut walk = record_walk(&rec, model);
        let mut start_dist = 0.0;
        let mut start_logw = true_logw;
        if cold > 0 {
            walk.set_beta(0.0);
            walk.steps(cold, &mut rng);
            walk.set_beta(1.0);
            start_dist = distance(&rec, &walk.wall);
            start_logw = walk.logw;
        }
        walk.set_beta(beta);
        // The path of the burn-in, every `thin` steps.
        let mut burn_path = Vec::new();
        let mut left = if cold > 0 { cfg.cold_burn } else { cfg.burn };
        while left > 0 {
            let n = left.min(cfg.thin);
            walk.steps(n, &mut rng);
            left -= n;
            burn_path.push(json!([distance(&rec, &walk.wall), walk.logw]));
        }
        let mut tally = Tally {
            logw: Vec::new(),
            hold: Vec::new(),
            points: Vec::new(),
        };
        let mut dist = Vec::new();
        let mut hands = Vec::new();
        let mut distinct: HashSet<Vec<u8>> = HashSet::new();
        for l in 0..cfg.samples {
            walk.steps(cfg.thin, &mut rng);
            walk.reshuffle(&mut rng);
            let state = rec.state_in(&walk.wall).expect("consistent");
            tally.logw.push(walk.logw);
            tally.hold.push(hold_cells(&state, obs));
            hands.push(opp_hands(&state, obs));
            if cfg.ev {
                // Play-out seeds of its own for every walk, so the walks' EVs are independent.
                let seed = keyed(cfg.seed, p.id as u64, l as u64, 5000 + w as u64);
                tally.points.push(play_all(&state, &rec, model, seed));
            }
            dist.push(distance(&rec, &walk.wall));
            distinct.insert(drawn_part(&rec, &walk.wall));
        }
        let mut v = tally_json(&tally, 1.0 - beta);
        v["stats"] = stats_json(&walk);
        v["distinct"] = json!(distinct.len());
        v["logw"] = json!(tally.logw);
        v["dist_mean"] = json!(dist.iter().sum::<f64>() / dist.len().max(1) as f64);
        v["burn_path"] = json!(burn_path);
        v["start_dist"] = json!(start_dist);
        v["start_logw"] = json!(start_logw);
        v["cache"] = json!(walk.target.cache_len());
        let s = t0.elapsed().as_secs_f64();
        v["seconds"] = json!(s);
        seconds += s;
        v["truth_dist"] = json!(mean(hands.iter().map(|h| hand_distance(&real, h))));
        kept_hands.push(hands);
        out.insert(name.to_string(), v);
    }
    let mix = mix_json(&real, &kept_hands[0], &kept_hands[1]);
    // The cold walk against the two plain ones, sample to sample.
    let cold_plain = mean(
        kept_hands[6]
            .iter()
            .zip(kept_hands[0].iter().zip(&kept_hands[1]))
            .map(|(c, (a, b))| (hand_distance(c, a) + hand_distance(c, b)) / 2.0),
    );
    json!({
        "id": p.id, "seat": p.seat, "discards": p.discards, "call": p.call,
        "legal": codes(&rec.legal),
        "hidden_drawn": rec.hidden_drawn.len(),
        "undrawn": rec.undrawn.len(),
        "true_logw": true_logw,
        "truth": truth,
        "open": open,
        "mix": mix,
        "cold_to_plain": cold_plain,
        "walks": out,
        "seconds": seconds,
    })
}

fn cmd_validate(args: &Args) {
    let model = Model::new(load_net(&args.text("net")));
    let positions = load_positions(&args.text("positions"));
    let out = PathBuf::from(args.text("out"));
    std::fs::create_dir_all(&out).expect("out dir");
    let cfg = ValCfg {
        samples: args.num("samples", 128),
        burn: args.num("burn", 5000),
        thin: args.num("thin", 100),
        cold: args.num("cold", 6000),
        cold_burn: args.num("coldburn", 20000),
        beta: args.num("beta", 0.3),
        beta2: args.num("beta2", 0.7),
        ev: args.num("ev", 1u8) != 0,
        seed: args.num("seed", 1),
    };
    let from: usize = args.num("from", 0);
    let to: usize = args.num("to", positions.len()).min(positions.len());
    let todo: Vec<&Position> = positions[from..to]
        .iter()
        .filter(|p| !out.join(format!("pos-{:05}.json", p.id)).exists())
        .collect();
    eprintln!(
        "validate: {} positions to do, {} threads",
        todo.len(),
        args.threads()
    );
    let done = AtomicUsize::new(0);
    let start = Instant::now();
    parallel(todo.len(), args.threads(), |i| {
        let p = todo[i];
        let v = validate_position(p, &model, &cfg);
        write_atomic(&out.join(format!("pos-{:05}.json", p.id)), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            eprintln!(
                "  {d}/{} positions, {:.0} s",
                todo.len(),
                start.elapsed().as_secs_f64()
            );
        }
    });
}

fn main() {
    let (cmd, args) = Args::parse();
    match cmd.as_str() {
        "positions" => cmd_positions(&args),
        "run" => cmd_run(&args),
        "validate" => cmd_validate(&args),
        "score" => cmd_score(&args),
        _ => fail(
            "usage: evcheck positions|run|validate|score key=value ... (see the file's header)",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahjong_search::ActionStats;
    use std::time::Duration;

    fn stats(action: Action, mean: f64, diff: f64, diff_se: f64) -> ActionStats {
        ActionStats {
            action,
            n: 64,
            mean,
            ci95: 0.0,
            win_rate: 0.0,
            deal_in_rate: 0.0,
            draw_rate: 0.0,
            diff,
            diff_se,
        }
    }

    /// The recorded move is the one `choose` returns, not the better mean: the second move leads
    /// the network's by 1 point but within two standard errors (1 < 2 x 1), so live play keeps
    /// the network's move. A third move outside the listed two never counts.
    #[test]
    fn played_move_is_what_choose_returns() {
        let net = Action::Discard(Tile::from_index(0));
        let other = Action::Discard(Tile::from_index(1));
        let unlisted = Action::Discard(Tile::from_index(2));
        let analysis = Analysis {
            seat: 0,
            moves: vec![
                stats(unlisted, 9.0, 9.0, 0.1),
                stats(other, 1.0, 1.0, 1.0),
                stats(net, 0.0, 0.0, 0.0),
            ],
            baseline: net,
            samples: 64,
            elapsed: Duration::ZERO,
        };
        let listed = [net, other];
        assert_eq!(played_move(&analysis, &listed, 2.0), net);
        assert_eq!(played_move(&analysis, &listed, 0.5), other);
        // The two rules differ here: the better mean among the listed moves is `other`.
        assert_ne!(played_move(&analysis, &listed, 2.0), other);
    }
}
