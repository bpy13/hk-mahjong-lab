//! One duplicate match for the budget study (plan 2026-11-16 Task 39), every hand
//! written out so the Python driver can pair a lineup with its all-network twin on
//! the same walls. Walls come from `seed` as `mahjong_search::tournament` draws them
//! (the four rotations of the agents on each wall). Writes JSON:
//! `{"deals", "seed", "agents": [specs], "hands": [{"wall", "seating": [agent index
//! per seat], "deltas": [points per seat]}]}`.
//!
//! `cargo run --release -p mahjong-search --example budget_match -- <out.json> <deals> <seed>
//!  <spec0> <spec1> <spec2> <spec3>`; threads from `RAYON_NUM_THREADS` (rayon's default
//! otherwise). Agents that search should carry `threads=1`: the match parallelises over
//! walls.
use mahjong_hk::RuleSet;
use mahjong_search::tournament::{tournament, Seatings, TournamentConfig};
use mahjong_search::Agent;
use std::fmt::Write as _;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 7 {
        eprintln!("usage: budget_match <out.json> <deals> <seed> <spec0> <spec1> <spec2> <spec3>");
        std::process::exit(2);
    }
    let out = &args[0];
    let deals: usize = args[1].parse().expect("deals");
    let seed: u64 = args[2].parse().expect("seed");
    let specs: Vec<String> = args[3..7].to_vec();
    let agents: [Agent; 4] = std::array::from_fn(|i| {
        Agent::parse(&specs[i]).unwrap_or_else(|e| panic!("agent {}: {e}", specs[i]))
    });
    let config = TournamentConfig {
        deals,
        seatings: Seatings::Rotations,
        rules: RuleSet::default(),
        seed,
        bootstrap: 0,
    };
    let start = std::time::Instant::now();
    let t = tournament(&agents, &config);
    let secs = start.elapsed().as_secs_f64();
    let mut s = String::from("{");
    let _ = write!(
        s,
        "\"deals\":{deals},\"seed\":{seed},\"seconds\":{secs:.1},\"agents\":["
    );
    for (i, spec) in specs.iter().enumerate() {
        let _ = write!(s, "{}{:?}", if i > 0 { "," } else { "" }, spec);
    }
    s.push_str("],\"hands\":[");
    for (i, h) in t.hands.iter().enumerate() {
        let d = h.result.deltas;
        let _ = write!(
            s,
            "{}{{\"wall\":{},\"seating\":[{},{},{},{}],\"deltas\":[{},{},{},{}]}}",
            if i > 0 { "," } else { "" },
            h.wall,
            h.seating[0],
            h.seating[1],
            h.seating[2],
            h.seating[3],
            d[0],
            d[1],
            d[2],
            d[3]
        );
    }
    s.push_str("]}\n");
    let tmp = format!("{out}.tmp");
    std::fs::write(&tmp, s).expect("write");
    std::fs::rename(&tmp, out).expect("rename");
    eprintln!("{deals} walls x 4 seatings in {secs:.0} s -> {out}");
}
