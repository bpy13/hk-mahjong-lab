//! Timing of the network's batched forward pass against one input at a time
//! (answer key study, `docs/study-results/2026-12-15-answer-key.md`), shared by
//! `evbatch` (native) and the WebAssembly
//! timer in `crates/search-wasm` (Node), so both time the same inputs.

use mahjong_games::{Game, Policy};
use mahjong_hk::{RuleSet, State};
use mahjong_search::{Bot, Mlp};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use web_time::Instant;

/// The player to act's input (padded to the network's length) in `n` fast-bot
/// hands, each stopped after 0 to 89 moves; the same on every platform.
pub fn inputs(net: &Mlp, n: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let bot = Bot::by_name("fast").expect("the fast bot");
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let stop = rng.gen_range(0..90);
        for _ in 0..stop {
            if s.is_terminal() {
                break;
            }
            let legal = s.legal_actions_vec();
            let a = bot.choose(&s, &legal, &mut rng);
            s.apply(a);
        }
        if !s.is_terminal() && s.current_player().is_some() {
            let mut x = net.encode_input(&s);
            x.resize(net.input_len(), 0.0);
            out.push(x);
        }
    }
    out
}

/// How many outputs of [`Mlp::forward_batch`] (in batches of 7: uneven tiles
/// and a short last batch) differ in any bit from [`Mlp::forward`]'s, and the
/// largest gap.
pub fn differences(net: &Mlp, xs: &[&[f32]]) -> (usize, f32) {
    let (mut differ, mut worst) = (0usize, 0.0f32);
    for chunk in xs.chunks(7) {
        for (x, y) in chunk.iter().zip(net.forward_batch(chunk)) {
            for (a, b) in y.iter().zip(net.forward(x)) {
                if a.to_bits() != b.to_bits() {
                    differ += 1;
                    worst = worst.max((a - b).abs());
                }
            }
        }
    }
    (differ, worst)
}

/// Calls a second of `f` (which makes `calls` calls), best of `reps` runs.
pub fn rate(reps: usize, calls: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps.max(1) {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    calls as f64 / best
}

/// Calls a second of the single pass, then of the batched pass at each batch
/// size, on [`inputs`]; with [`differences`]. One JSON object.
pub fn timing_json(net: &Mlp, n: usize, batches: &[usize], reps: usize, seed: u64) -> String {
    let xs = inputs(net, n, seed);
    let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    let (differ, gap) = differences(net, &refs);
    let calls = refs.len();
    let single = rate(reps, calls, || {
        for x in &refs {
            std::hint::black_box(net.forward(x));
        }
    });
    let batched: Vec<serde_json::Value> = batches
        .iter()
        .map(|&b| {
            let r = rate(reps, calls, || {
                for chunk in refs.chunks(b.max(1)) {
                    std::hint::black_box(net.forward_batch(chunk));
                }
            });
            serde_json::json!({"batch": b, "calls_a_second": r, "speed_up": r / single})
        })
        .collect();
    serde_json::json!({
        "inputs": calls,
        "input_len": net.input_len(),
        "weights": net.parameters(),
        "outputs_differing": differ,
        "largest_gap": gap,
        "single_calls_a_second": single,
        "batched": batched,
    })
    .to_string()
}
