//! The whole-hand form's program (`mahjong_evcheck::form`; plan 2026-11-16
//! Tasks 104 and 105; `docs/study-results/2026-12-23-move-ev.md`).
//!
//! ```text
//! evform cmd=hand  positions=<file> out=<dir> <networks> <form> [early=<ev.mjnn>]
//! evform cmd=read  positions=<file> out=<dir> grid=<dir> <networks> <form>
//! evform cmd=table positions=<file> out=<file.jsonl> value=<net.mjnn> hand_model=<file.mjhm>
//!   networks: player=<net.mjnn> pair=<pair.mjnn> value=<net.mjnn>
//!       [tables=<file.jsonl> | hand_model=<file.mjhm>]
//!   form: [form=24:3x48@12,36:3x64@12,48:5x128] [past=guess] [depths=] [seeds=1,2,3]
//!       [read_seed=1] [n=256] [replace=8] [retime=4] [swap=4]
//!   every command: [from=0] [to=N] [step=1] [offset=0] (by position id) [threads=T]
//! ```
//! `positions` is a file of `evpos`. `player` plays every seat of a play-out,
//! `pair` prices the guessed hands (`mahjong_search::pair`), and `value` is
//! the value read on the way. The other seats' tables are a file's
//! (`experiments/hand_model.py tables` on the hand's decisions) or the engine's
//! hand model on `value`'s input row. A file's tables are taken as they are:
//! only its maker knows whether they rest on how the other seats threw their
//! tiles.
//!
//! `form` lists the stretches: `24:3x48@12` reads the decisions from the 24th
//! discard on with 3 passes of 48 layouts and takes the gaps between the moves
//! after 12 discards; without `@12` the play-outs' ends state them. `depths`
//! reads these depths in every stretch instead (the ones named with `@` must be
//! among them). `past=guess` replays each guessed deal from its own story;
//! `past=record` keeps the real record's, as `evgrid` does, which holds how the
//! other seats really threw their tiles: a test input only. `seeds` are the
//! stretches' pass seeds (one for all, or one each), `read_seed` the
//! play-outs'.
//!
//! `hand` reads the whole hand up to the position and writes
//! `<out>/hand-<id>.json`: each of the seat's decisions with a figure for
//! every legal move, and what each pass cost. `read` reads the position's own
//! decision only and writes what the lab's scorers read: `<out>/pos-<id>.json`
//! as `evkey cmd=carry` does (a half a pass; `err-<id>.json` when a pass
//! failed) and `<grid>/grid-<id>.json` with every play-out as `evgrid` does.
//! With `past=record` the hands are `evkey cmd=carry`'s for the same seed and
//! the readings `evgrid`'s for the same layouts. `table` writes the engine's
//! table at every decision of each hand, a line each as `hand_model.py tables`
//! does. A position whose file exists is skipped. `<out>/options.json` states
//! what a folder's files were made with; a run with other options is refused.

use mahjong_evcheck::carry::{parse_tables, Tables};
use mahjong_evcheck::form::{
    parse_stretches, Form, FormCfg, Hand, Nets, Networks, PassRun, Past, TableSource, STRETCHES,
};
use mahjong_evcheck::positions::Position;
use mahjong_evcheck::readings::{readings_json, Row};
use mahjong_hk::{Action, RuleSet};
use mahjong_search::{EvNet, HandModel, Mlp, PairNet};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

// ----- command line and helpers (copied from `src/bin/evgrid.rs`) ------------------------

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
    /// Numbers between commas, if the option is given.
    fn list<T: std::str::FromStr>(&self, k: &str) -> Option<Vec<T>> {
        let v = self.0.get(k)?;
        let bad = |_| fail(&format!("bad {k}={v}"));
        Some(
            v.split(',')
                .map(|x| x.parse().unwrap_or_else(bad))
                .collect(),
        )
    }
    fn threads(&self) -> usize {
        let env = std::env::var("HKQ_THREADS")
            .ok()
            .and_then(|s| s.parse().ok());
        self.num("threads", env.unwrap_or(1usize)).max(1)
    }
}

fn fail(msg: &str) -> ! {
    eprintln!("evform: {msg}");
    std::process::exit(2);
}

/// What `read` makes of the file an option names.
fn load<T, E: std::fmt::Display>(args: &Args, k: &str, read: impl Fn(&str) -> Result<T, E>) -> T {
    let path = args.text(k);
    read(&path).unwrap_or_else(|e| fail(&format!("{k}={path}: {e}")))
}

/// The positions the command is to do, by id.
fn load_positions(args: &Args) -> Vec<Position> {
    let (from, to) = (args.num("from", 0usize), args.num("to", usize::MAX));
    let (step, offset) = (args.num("step", 1usize).max(1), args.num("offset", 0usize));
    let text = load(args, "positions", |p| std::fs::read_to_string(p));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            serde_json::from_str(l)
                .map_err(|e| e.to_string())
                .and_then(|v: Value| Position::from_json(&v))
                .unwrap_or_else(|e| fail(&format!("positions: {e}")))
        })
        .filter(|p| p.id >= from && p.id < to && p.id % step == offset % step)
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
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&tmp, serde_json::to_string(v).expect("json")).expect("write");
    std::fs::rename(&tmp, path).expect("rename");
}

fn codes(actions: &[Action]) -> Vec<u16> {
    actions.iter().map(|a| a.code()).collect()
}

// ----- the form --------------------------------------------------------------------------

/// The networks and tables the command line names.
struct Loaded {
    networks: Networks,
    tables: Option<Tables>,
}

impl Loaded {
    fn new(args: &Args) -> Loaded {
        let given = |k: &str| args.0.contains_key(k);
        if given("tables") && given("hand_model") {
            fail("tables= and hand_model= both state the tables: give one of them");
        }
        let mut networks = Networks::new(
            load(args, "player", |p| Mlp::load(p)),
            load(args, "pair", |p| PairNet::load(p)),
            load(args, "value", |p| Mlp::load(p)),
        )
        .unwrap_or_else(|e| fail(&format!("value: {e}")));
        if given("hand_model") {
            let model = load(args, "hand_model", |p| HandModel::load(p));
            networks
                .set_hand_model(model)
                .unwrap_or_else(|e| fail(&format!("hand_model: {e}")));
        }
        if given("early") {
            let ev = load(args, "early", |p| EvNet::load(p));
            networks
                .set_early(ev)
                .unwrap_or_else(|e| fail(&format!("early: {e}")));
        }
        let tables = given("tables").then(|| {
            load(args, "tables", |p| {
                parse_tables(&std::fs::read_to_string(p).map_err(|e| e.to_string())?)
            })
        });
        Loaded { networks, tables }
    }

    fn nets(&self) -> Nets<'_> {
        self.networks.nets(self.tables.as_ref())
    }
}

fn form_cfg(args: &Args) -> FormCfg {
    let text = args.0.get("form").map_or(STRETCHES, |s| s.as_str());
    let mut stretches = parse_stretches(text).unwrap_or_else(|e| fail(&e));
    if let Some(seeds) = args.list::<u64>("seeds") {
        if seeds.len() != 1 && seeds.len() != stretches.len() {
            fail("seeds= takes one seed, or one for each stretch");
        }
        for (s, &seed) in stretches.iter_mut().zip(seeds.iter().cycle()) {
            s.seed = seed;
        }
    }
    if let Some(depths) = args.list::<usize>("depths") {
        stretches
            .iter_mut()
            .for_each(|s| s.depths.clone_from(&depths));
    }
    let mut cfg = FormCfg::new(stretches);
    cfg.past = match args.0.get("past").map_or("guess", |s| s.as_str()) {
        "guess" => Past::Guess,
        "record" => Past::Record,
        other => fail(&format!("bad past={other}: guess or record")),
    };
    cfg.read_seed = args.num("read_seed", cfg.read_seed);
    let pop = &mut cfg.pass.pop;
    pop.n = args.num("n", pop.n);
    pop.replace = args.num("replace", pop.replace);
    pop.retime = args.num("retime", pop.retime);
    pop.swap = args.num("swap", pop.swap);
    cfg.pass.step = *pop;
    cfg.check().unwrap_or_else(|e| fail(&e));
    cfg
}

/// Keeps a folder to one set of options, so that its files stand for one form.
/// `held`: it holds files of the asked positions already.
fn keep_options(args: &Args, cfg: &FormCfg, out: &Path, held: bool) {
    let mut options = json!({ "form": format!("{cfg:?}") });
    for k in "cmd positions player pair value tables hand_model early".split(' ') {
        if let Some(v) = args.0.get(k) {
            options[k] = json!(v);
        }
    }
    let path = out.join("options.json");
    match std::fs::read_to_string(&path) {
        Ok(text) if serde_json::from_str(&text).ok() == Some(options.clone()) => {}
        Err(_) if !held => write_atomic(&path, &options),
        _ => fail(&format!(
            "{}: its files were made with other options",
            out.display()
        )),
    }
}

fn hand_of(p: &Position) -> Hand<'_> {
    Hand {
        id: p.id as u64,
        rules: RuleSet::default(),
        wall: &p.wall,
        actions: &p.actions,
    }
}

/// Every pass the asked decisions need, one after the other.
fn passes(form: &Form<'_>) -> Vec<PassRun> {
    form.jobs()
        .into_iter()
        .map(|(stretch, number)| form.pass(stretch, number))
        .collect()
}

// ----- hand: the whole hand, a figure for every move at every decision -------------------

fn whole_hand(p: &Position, nets: Nets<'_>, cfg: &FormCfg) -> Value {
    let t = Instant::now();
    let form = match Form::new(hand_of(p), cfg, nets, true) {
        Ok(f) => f,
        Err(e) => return json!({ "id": p.id, "discards": p.discards, "error": e }),
    };
    let runs = passes(&form);
    let decisions = form.json(&form.answers(&runs));
    let runs: Vec<Value> = runs
        .iter()
        .map(|r| {
            let costs: Vec<Value> = r
                .reads
                .iter()
                .filter_map(|(_, read)| read.as_ref().ok().map(|x| x.cost.json()))
                .collect();
            json!({
                "stretch": r.stretch, "number": r.number, "seconds": r.seconds(),
                "calls": r.pass.calls, "decisions": r.pass.cuts.len(), "play": costs,
            })
        })
        .collect();
    json!({
        "id": p.id, "hand": p.hand, "seat": form.seat, "discards": p.discards,
        "decisions": decisions, "passes": runs, "seconds": t.elapsed().as_secs_f64(),
    })
}

// ----- read: the position's own decision, in the shapes of `evkey` and `evgrid` ----------

/// The hands file and the grid file (none when a pass failed).
fn own_decision(p: &Position, nets: Nets<'_>, cfg: &FormCfg, play: &str) -> (Value, Option<Value>) {
    let failed = |why: String| {
        let v = json!({ "id": p.id, "discards": p.discards, "error": why });
        (v, None)
    };
    let form = match Form::new(hand_of(p), cfg, nets, false) {
        Ok(f) => f,
        Err(e) => return failed(e),
    };
    let d = form.decisions.last().expect("the position's own decision");
    if d.win {
        let skipped = json!({
            "id": p.id, "discards": p.discards, "key": "form",
            "skipped": "a win is legal: no review is scored here",
        });
        return (skipped, Some(json!({ "id": p.id, "win_legal": true })));
    }
    let Some(stretch) = d.stretch.map(|s| &cfg.stretches[s]) else {
        return failed("the position lies before the first stretch".into());
    };
    let tables = !matches!(nets.tables, TableSource::None);
    let mut halves = Vec::new();
    let mut rows: Vec<Row> = Vec::new();
    for run in passes(&form) {
        let mut h = run.pass.report(tables);
        h.insert("seconds".into(), json!(run.seconds()));
        let (_, read) = run.reads.into_iter().last().expect("one asked decision");
        let read = match read {
            Ok(r) => r,
            Err(e) => return failed(format!("pass {}: {e}", run.number)),
        };
        let distinct: HashSet<[usize; 3]> = read.joined.picks.iter().copied().collect();
        h.insert("hands".into(), json!(read.joined.hands));
        h.insert("logw".into(), json!(read.joined.logw));
        h.insert("joined".into(), json!(distinct.len()));
        h.insert("triples".into(), json!(read.joined.triples));
        h.insert("checked".into(), json!(0));
        h.insert("play".into(), read.cost.json());
        halves.push(Value::Object(h));
        rows.extend(read.rows);
    }
    let mut hands = json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "key": "form", "cuts": form.decisions.len(), "halves": halves, "cut_from": stretch.from,
        "seat_net": true, "seat_pair": true, "adapt": cfg.pass.adapt,
    });
    if tables {
        hands["table_offers"] = json!(cfg.pass.table_offers);
        hands["table_start"] = json!(cfg.pass.table_start);
    }
    let grid = json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "tool": "evform", "win_legal": false, "legal": codes(&d.moves), "moves": codes(&d.moves),
        "depths": stretch.depths, "layouts": rows.len(), "net_layouts": rows.len(),
        "net_full": true, "pass_seed": stretch.seed, "seed": cfg.read_seed,
        "past": if cfg.past == Past::Guess { "guess" } else { "record" }, "play_net": play,
        "sources": { "belief": { "net": readings_json(&rows, &stretch.depths, true, usize::MAX) } },
    });
    (hands, Some(grid))
}

// ----- table: the engine's tables at every decision --------------------------------------

fn table_lines(p: &Position, model: &HandModel, net: &Mlp) -> Vec<String> {
    let hand = hand_of(p);
    let (seat, decisions) = hand
        .decisions()
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    decisions
        .iter()
        .map(|(actions, state)| {
            let table = model.table(&net.encode_input(state));
            let chances: Vec<f64> = table.iter().flatten().flatten().copied().collect();
            json!({ "id": hand.table_id(*actions), "seat": seat, "p": chances }).to_string()
        })
        .collect()
}

fn main() {
    // (the same outputs in less time, bit for bit)
    mahjong_search::cnn::skip_zeros(true);
    let args = Args::parse();
    let cmd = args.text("cmd");
    let positions = load_positions(&args);
    let out = PathBuf::from(args.text("out"));
    if cmd == "table" {
        let net = load(&args, "value", |p| Mlp::load(p));
        let model = load(&args, "hand_model", |p| HandModel::load(p));
        if model.input_len() != net.input_len() {
            fail("the hand model reads another input row than value='s network");
        }
        let lines: Vec<String> = positions
            .iter()
            .flat_map(|p| table_lines(p, &model, &net))
            .collect();
        std::fs::write(&out, lines.join("\n") + "\n")
            .unwrap_or_else(|e| fail(&format!("{}: {e}", out.display())));
        eprintln!(
            "table: {} decisions of {} positions",
            lines.len(),
            positions.len()
        );
        return;
    }
    let first = match cmd.as_str() {
        "hand" => "hand",
        "read" => "pos",
        _ => fail(&format!("bad cmd={cmd}: hand, read or table")),
    };
    let loaded = Loaded::new(&args);
    let cfg = form_cfg(&args);
    let grid = (cmd == "read").then(|| PathBuf::from(args.text("grid")));
    for dir in [Some(&out), grid.as_ref()].into_iter().flatten() {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| fail(&format!("{}: {e}", dir.display())));
    }
    let play = args.text("player");
    let file = |name: &str, p: &Position| out.join(format!("{name}-{:05}.json", p.id));
    let todo: Vec<&Position> = positions
        .iter()
        .filter(|p| !file(first, p).exists())
        .collect();
    keep_options(&args, &cfg, &out, todo.len() < positions.len());
    let threads = args.threads();
    eprintln!(
        "{cmd}: {} of {} positions to do; {:?}, {:?}, {threads} threads",
        todo.len(),
        positions.len(),
        cfg.past,
        cfg.stretches,
    );
    let (done, failed) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let t0 = Instant::now();
    parallel(todo.len(), threads, |i| {
        let p = todo[i];
        let v = match &grid {
            None => whole_hand(p, loaded.nets(), &cfg),
            Some(dir) => {
                let (hands, grid) = own_decision(p, loaded.nets(), &cfg, &play);
                // (first, so that a hands file means a whole position)
                if let Some(g) = grid {
                    write_atomic(&dir.join(format!("grid-{:05}.json", p.id)), &g);
                }
                hands
            }
        };
        let name = if v.get("error").is_some() {
            failed.fetch_add(1, Ordering::Relaxed);
            "err"
        } else {
            first
        };
        write_atomic(&file(name, p), &v);
        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if d.is_multiple_of(5) || d == todo.len() {
            let s = t0.elapsed().as_secs_f64();
            eprintln!("  {d}/{} positions, {s:.0} s", todo.len());
        }
    });
    eprintln!("{cmd}: {} positions failed", failed.into_inner());
}
