//! Time of one forward pass (and one input encoding) of the expert network on real
//! decisions (plan 2026-11-16 Task 37): the input is the network's whole input, with the
//! passed and history blocks, from live positions of hands played by the network itself.
//! Prints the median and 95th percentile over 1,000 decisions with a choice.
//!
//! `cargo run --release -p mahjong-search --example expert_net_time -- runs/luckless48/final.mjnn`
use mahjong_games::Game;
use mahjong_hk::{RuleSet, State};
use mahjong_search::{Mlp, NetPolicy};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use std::sync::Arc;
use std::time::Instant;

fn pct(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

fn main() {
    let path = std::env::args().nth(1).expect("path to an .mjnn file");
    let net = Arc::new(Mlp::load(&path).unwrap());
    let policy = NetPolicy(net.clone());
    let mut rng = SmallRng::seed_from_u64(37);
    let (mut enc, mut fwd) = (Vec::new(), Vec::new());
    while fwd.len() < 1000 {
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        while !s.is_terminal() && fwd.len() < 1000 {
            let legal = s.legal_actions_vec();
            if legal.len() > 1 {
                let t = Instant::now();
                let x = net.encode_input(&s);
                let e = t.elapsed();
                let t = Instant::now();
                std::hint::black_box(net.forward(&x));
                enc.push(e.as_secs_f64() * 1e6);
                fwd.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let a = mahjong_games::Policy::choose(&policy, &s, &legal, &mut rng);
            s.apply(a);
        }
    }
    println!(
        "{path}: {} parameters, input {} floats",
        net.parameters(),
        net.input_len()
    );
    println!(
        "encode  median {:.0} us, p95 {:.0} us",
        pct(&mut enc.clone(), 0.5),
        pct(&mut enc, 0.95)
    );
    println!(
        "forward median {:.0} us, p95 {:.0} us (1,000 decisions)",
        pct(&mut fwd.clone(), 0.5),
        pct(&mut fwd, 0.95)
    );
}
