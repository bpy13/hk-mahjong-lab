//! Native timing of one search setting for the budget study (plan 2026-11-16 Task 39):
//! one thread, `count` decisions with a choice on the fixed positions of
//! `mahjong_search::budget::timing_positions` (the first `warmup` are played but not
//! reported). Prints one JSON line: the rows of `budget::timing_json`.
//!
//! `cargo run --release -p mahjong-search --example budget_time -- <net.mjnn> <belief.mjnn|none>
//!  <setting> [count=330] [warmup=30] [seed=7]`
//! where `<setting>` is `raw` or `candidates=3,samples=64,rollout=fast[,leaf=value,depth=8]`,
//! or a whole agent spec (any text with a `:`, as `evrule:path=..,ev=..,margin=2` of plan
//! Task 61), timed on the same positions.
use mahjong_search::budget::{time_agent, timing_json, timing_positions, Setting};
use mahjong_search::{Agent, BeliefModel, Mlp};
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!(
            "usage: budget_time <net.mjnn> <belief.mjnn|none> <setting> [count] [warmup] [seed]"
        );
        std::process::exit(2);
    }
    let net = Arc::new(Mlp::load(&args[0]).expect("network"));
    let belief = match args[1].as_str() {
        "none" | "" => None,
        p => Some(Arc::new(BeliefModel::load(p).expect("belief model"))),
    };
    let spec = args[2].contains(':');
    let count: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(330);
    let warmup: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(30);
    let seed: u64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(7);
    let positions = timing_positions(Arc::clone(&net), count, seed);
    if std::env::var_os("BUDGET_DEBUG").is_some() {
        debug_forward(&net, &positions);
    }
    let agent = if spec {
        Agent::parse(&args[2]).expect("agent spec")
    } else {
        let setting = Setting::parse(&args[2]).expect("setting");
        setting.agent(net, belief).expect("agent")
    };
    let rows = time_agent(&agent, &positions, seed);
    let kept = &rows[warmup.min(rows.len())..];
    let mut ms: Vec<f64> = kept.iter().map(|r| r.ms).collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| ms[((ms.len() - 1) as f64 * p).round() as usize];
    eprintln!(
        "{}: median {:.1} ms, p95 {:.1} ms, max {:.1} ms ({} decisions, legal mean {:.1})",
        args[2],
        q(0.5),
        q(0.95),
        ms[ms.len() - 1],
        ms.len(),
        kept.iter().map(|r| r.legal as f64).sum::<f64>() / kept.len().max(1) as f64
    );
    println!("{}", timing_json(kept));
}

/// `BUDGET_DEBUG=1`: the bare forward pass on the same positions, for comparison.
#[allow(dead_code)]
fn debug_forward(net: &Mlp, positions: &[mahjong_hk::State]) {
    let mut ms: Vec<f64> = positions
        .iter()
        .map(|s| {
            let t = std::time::Instant::now();
            std::hint::black_box(net.forward_state(s));
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    eprintln!(
        "forward_state alone: median {:.2} ms, p95 {:.2} ms",
        ms[ms.len() / 2],
        ms[((ms.len() - 1) as f64 * 0.95).round() as usize]
    );
}
