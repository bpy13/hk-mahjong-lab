//! The app engine's review reference beside `steady` (plan 2026-11-16 Task 51,
//! `mahjong_app_api::solver::review`) on benchmark positions, every legal move
//! scored, as rows for the study's scorer (`review_measure.py mahjong ... --extra
//! name=<out>`).
//!
//! ```text
//! evreview net=<value net .mjnn> belief=<belief .mjnn> positions=<positions.jsonl>
//!          out=<rows.jsonl> [review=review] [d4_layouts=N] [full_layouts=N]
//!          [seed=1] [from=0] [to=N] [threads=T] [value_head=result|own]
//!          [second_pass=0] [hand=<hand model .mjhm> [late_layouts=N] [late_cap=1]
//!          [only_late=0] [middle=1 [middle_from=N] [middle_layouts=N] [middle_cap=0]]]
//! ```
//!
//! One row a position: `{"id", "moves": [{"move", "ev", "liking", "d4", "d4_value",
//! "d4_result", "full", "loss", "percent", "grade"}], "network", "best", "complete", "d4_layouts",
//! "full_layouts", "s"}`, `move` the action code and `ev` the review's EV less the
//! network's first choice's, in points; `s` is the seconds the call took on one
//! thread. The seed of position `id` is `keyed(seed, id, 0, 77)`, the one `evgrid`
//! gives the steady search, so the readings equal `evgrid`'s `fast.d4` (first
//! `d4_layouts` layouts) and `fast.full` of its `belief` source for the same
//! `seed`. A position where a win is legal is left out (the scorer leaves it out
//! too). `d4_layouts` and `full_layouts` override the reference's layouts (tests);
//! `value_head` names the head the value reads use (`own`: the network's own;
//! Task 57's `review` names `result`, which fits the app network's trunk only).
//! `second_pass=1` (Task 58) reads every move outside the first choice with the
//! reference's second pass (the network plays the look-ahead round on the same
//! first layouts, `solver::second_pass_from`), as the app would for a human who
//! played it; `s` then includes the second pass, and the row carries
//! `"second_pass": true`.
//! `hand=` (Task 59) switches the reference's late reading on with that hand
//! model (`hand_model.py export`): a decision from the late reading's `from`-th
//! discard on reads every legal move with the network's round on the hand
//! model's layouts (`solver::review_with_late`); the row then carries `"late":
//! true`. `late_layouts` and `late_cap` (1 cut at the first choice, 0 uncut)
//! override the setting's; `only_late=1` skips the decisions before `from`.
//! With `hand=` the reference's middle reading (Task 60) is switched on too, as
//! the late one: a decision from the 24th discard up to the late reading's
//! `from` is read the same way on the middle's layouts, and the late reading
//! then uses the middle's `late_layouts` (unless `late_layouts=` is given).
//! `middle_from`, `middle_layouts` and `middle_cap` override the middle's
//! setting; `middle=0` leaves it off (Task 59's review); `only_late=1` then
//! skips the decisions before the middle's `from`.
//! Rows already in `out` are kept and their positions skipped, so the same
//! command resumes a stopped run. `threads` defaults to `HKQ_THREADS`, else 1.

use mahjong_app_api::solver::{
    discards_made, reads_late, review_spec, review_with_late, second_pass_from, second_pass_search,
    ReviewSpec,
};
use mahjong_evcheck::keyed;
use mahjong_evcheck::positions::Position;
use mahjong_evcheck::Record;
use mahjong_hk::{Action, RuleSet};
use mahjong_search::{BeliefModel, HandModel, Mlp};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn fail(msg: &str) -> ! {
    eprintln!("evreview: {msg}");
    std::process::exit(2);
}

fn args() -> HashMap<String, String> {
    std::env::args()
        .skip(1)
        .map(|a| match a.split_once('=') {
            Some((k, v)) => (k.to_string(), v.to_string()),
            None => fail(&format!("argument {a:?} is not key=value")),
        })
        .collect()
}

fn num<T: std::str::FromStr>(m: &HashMap<String, String>, k: &str, default: T) -> T {
    match m.get(k) {
        Some(v) => v.parse().unwrap_or_else(|_| fail(&format!("bad {k}={v}"))),
        None => default,
    }
}

fn text<'a>(m: &'a HashMap<String, String>, k: &str) -> &'a str {
    m.get(k)
        .unwrap_or_else(|| fail(&format!("missing {k}=")))
        .as_str()
}

fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

/// The review of position `p`, or `None` when a win is legal there.
fn review_row(
    p: &Position,
    spec: &ReviewSpec,
    net: &Arc<Mlp>,
    belief: &Arc<BeliefModel>,
    hand: Option<&Arc<HandModel>>,
    seed: u64,
    second: bool,
) -> Option<Value> {
    let rec = Record::new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    if discards_made(&rec.state) != p.discards {
        fail(&format!(
            "position {}: {} discards in the log, {} in the file",
            p.id,
            discards_made(&rec.state),
            p.discards
        ));
    }
    let late = hand.is_some() && reads_late(spec, &rec.state);
    let legal: Vec<Action> = rec.legal.clone();
    if legal
        .iter()
        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
    {
        return None;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let seed_k = keyed(seed, p.id as u64, 0, 77);
    let t = Instant::now();
    let r = review_with_late(
        spec,
        net,
        Some(belief),
        hand,
        &rec.state,
        seed_k,
        None,
        &legal,
        &stop,
    )
    .unwrap_or_else(|e| fail(&e));
    let r = if second && !late {
        let round = second_pass_search(spec, net, Some(belief), seed_k, None, None)
            .unwrap_or_else(|e| fail(&e))
            .analyse(&rec.state, &legal);
        second_pass_from(spec, &r, &legal, &round)
    } else {
        r
    };
    let s = t.elapsed().as_secs_f64();
    let moves: Vec<Value> = r
        .moves
        .iter()
        .map(|m| {
            json!({
                "move": m.action.code(), "ev": m.ev, "liking": m.liking,
                "d4": m.d4, "d4_value": m.d4_value, "d4_result": m.d4_result, "full": m.full, "loss": round4(m.loss),
                "percent": round4(m.percent), "grade": m.grade,
            })
        })
        .collect();
    Some(json!({
        "id": p.id, "moves": moves, "network": r.network.code(), "best": r.best().action.code(),
        "complete": r.complete, "d4_layouts": r.d4_layouts, "full_layouts": r.full_layouts,
        "s": s, "second_pass": second && !late, "late": late,
    }))
}

fn main() {
    let a = args();
    let net =
        Arc::new(Mlp::load(text(&a, "net")).unwrap_or_else(|e| fail(&format!("network: {e}"))));
    let belief = Arc::new(
        BeliefModel::load(text(&a, "belief")).unwrap_or_else(|e| fail(&format!("belief: {e}"))),
    );
    let mut spec = review_spec(a.get("review").map_or("review", String::as_str)).clone();
    spec.d4_layouts = num(&a, "d4_layouts", spec.d4_layouts);
    spec.full_layouts = num(&a, "full_layouts", spec.full_layouts);
    match a.get("value_head").map(String::as_str) {
        None => {}
        Some("own") => spec.value_head = None,
        Some(name) => spec.value_head = Some(name.to_string()),
    }
    let hand = a.get("hand").map(|path| {
        Arc::new(HandModel::load(path).unwrap_or_else(|e| fail(&format!("hand model: {e}"))))
    });
    if hand.is_some() {
        let late = spec
            .late
            .as_mut()
            .unwrap_or_else(|| fail("this review has no late reading"));
        late.on = true;
        late.layouts = num(&a, "late_layouts", late.layouts);
        late.cap_first_choice = num(&a, "late_cap", u8::from(late.cap_first_choice)) == 1;
        let late_layouts = a.get("late_layouts").map(|_| late.layouts);
        if num(&a, "middle", 1u8) == 1 {
            let middle = spec
                .middle
                .as_mut()
                .unwrap_or_else(|| fail("this review has no middle reading"));
            middle.on = true;
            middle.from = num(&a, "middle_from", middle.from);
            middle.layouts = num(&a, "middle_layouts", middle.layouts);
            middle.cap_first_choice = num(&a, "middle_cap", u8::from(middle.cap_first_choice)) == 1;
            middle.late_layouts = late_layouts.or(middle.late_layouts);
        }
    }
    let only_late = num(&a, "only_late", 0u8) == 1;
    let from_discards = [spec.middle.as_ref(), spec.late.as_ref()]
        .into_iter()
        .flatten()
        .filter(|r| r.on)
        .map(|r| r.from)
        .min()
        .unwrap_or(0);
    let seed: u64 = num(&a, "seed", 1);
    let second = num(&a, "second_pass", 0u8) == 1;
    let path = text(&a, "positions");
    let positions: Vec<Position> = std::fs::read_to_string(path)
        .unwrap_or_else(|e| fail(&format!("{path}: {e}")))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Value =
                serde_json::from_str(l).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
            Position::from_json(&v).unwrap_or_else(|e| fail(&format!("{path}: {e}")))
        })
        .collect();
    let out = text(&a, "out");
    let done: HashSet<u64> = std::fs::read_to_string(out)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok()?["id"].as_u64())
        .collect();
    let (from, to) = (num(&a, "from", 0usize), num(&a, "to", positions.len()));
    let todo: Vec<&Position> = positions[from.min(positions.len())..to.min(positions.len())]
        .iter()
        .filter(|p| !done.contains(&(p.id as u64)))
        .filter(|p| !only_late || p.discards >= from_discards)
        .collect();
    let env = std::env::var("HKQ_THREADS")
        .ok()
        .and_then(|s| s.parse().ok());
    let threads = num(&a, "threads", env.unwrap_or(1usize)).max(1);
    let file = Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out)
            .unwrap_or_else(|e| fail(&format!("{out}: {e}"))),
    );
    eprintln!(
        "evreview: {} positions to review ({} already in {out}), {threads} threads",
        todo.len(),
        done.len()
    );
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(todo.len().max(1)) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(p) = todo.get(i) else { break };
                if let Some(row) = review_row(p, &spec, &net, &belief, hand.as_ref(), seed, second)
                {
                    let mut f = file.lock().expect("the output file");
                    writeln!(f, "{row}").expect("write a row");
                    f.flush().expect("flush");
                }
            });
        }
    });
}
