//! Times the network's batched forward pass against one input at a time, on one
//! thread, and checks that both give the same outputs bit for bit (answer key
//! study, `docs/study-results/2026-12-15-answer-key.md`; the same timing in Node
//! WebAssembly is
//! `experiments/batch_timing.mjs`).
//!
//! ```text
//! evbatch net=<.mjnn> [inputs=512] [batches=1,2,4,8,16,32,64] [reps=3] [seed=1] [tiles=0]
//! ```
//!
//! Prints calls a second for the single pass and for each batch size, as
//! [`mahjong_evcheck::batch::timing_json`]; `tiles=1` also times other tile
//! shapes of the batched pass.

use mahjong_evcheck::batch::{inputs, rate, timing_json};
use mahjong_search::cnn::SuitCnn;
use mahjong_search::Mlp;
use std::collections::HashMap;

type Tiled = fn(&SuitCnn, &[&[f32]]) -> Vec<Vec<f32>>;

fn main() {
    let args: HashMap<String, String> = std::env::args()
        .skip(1)
        .filter_map(|a| {
            a.split_once('=')
                .map(|(k, v)| (k.to_string(), v.to_string()))
        })
        .collect();
    let get = |k: &str, d: &str| args.get(k).cloned().unwrap_or_else(|| d.to_string());
    let net = Mlp::load(get("net", "")).expect("net=<.mjnn>");
    let n: usize = get("inputs", "512").parse().expect("inputs");
    let reps: usize = get("reps", "3").parse().expect("reps");
    let seed: u64 = get("seed", "1").parse().expect("seed");
    let batches: Vec<usize> = get("batches", "1,2,4,8,16,32,64")
        .split(',')
        .map(|b| b.parse().expect("batches"))
        .collect();
    println!("{}", timing_json(&net, n, &batches, reps, seed));

    if get("tiles", "0") == "1" {
        let cnn = net.cnn().expect("a suit-shared CNN");
        let xs = inputs(&net, n, seed);
        let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let base = rate(reps, refs.len(), || {
            for x in &refs {
                std::hint::black_box(cnn.forward(x));
            }
        });
        let tiles: [(&str, Tiled); 8] = [
            ("1x1", |c, x| c.forward_tiled::<1, 1>(x)),
            ("1x4", |c, x| c.forward_tiled::<1, 4>(x)),
            ("2x2", |c, x| c.forward_tiled::<2, 2>(x)),
            ("2x4", |c, x| c.forward_tiled::<2, 4>(x)),
            ("3x2", |c, x| c.forward_tiled::<3, 2>(x)),
            ("3x3", |c, x| c.forward_tiled::<3, 3>(x)),
            ("3x4", |c, x| c.forward_tiled::<3, 4>(x)),
            ("4x4", |c, x| c.forward_tiled::<4, 4>(x)),
        ];
        for (name, f) in tiles {
            let line: Vec<String> = batches
                .iter()
                .map(|&b| {
                    let r = rate(reps, refs.len(), || {
                        for chunk in refs.chunks(b) {
                            std::hint::black_box(f(cnn, chunk));
                        }
                    });
                    format!("{b}: x{:.2}", r / base)
                })
                .collect();
            println!("tile {name}: {}", line.join(", "));
        }
    }
}
