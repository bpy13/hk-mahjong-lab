//! The hand-drawing network's port against PyTorch (plan 2026-11-16 Task 59):
//! the log chance of fixed layouts, and the tile counts of many draws.
//!
//! The data comes from `experiments/hand_model.py fixture` on benchmark
//! position 53: a small model with random weights in half precision (committed),
//! its input row as PyTorch read it, the log chance PyTorch gives 12 layouts
//! (8 drawn jointly, 4 one count at a time), and the mean and spread of each of
//! the 102 counts over 10,000 PyTorch draws with 8 tries a hand.

use mahjong_search::hand_model::{HandModel, Layout, KINDS, SEATS, STEPS};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::path::{Path, PathBuf};

fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(name)
}

fn layout(digits: &str) -> Layout {
    let d: Vec<u8> = digits.bytes().map(|b| b - b'0').collect();
    assert_eq!(d.len(), STEPS);
    std::array::from_fn(|j| std::array::from_fn(|k| d[j * KINDS + k]))
}

/// Checks the model against its fixture: the largest log-chance gap, and the
/// largest gap of a count's mean in standard errors of the difference.
fn check(fixture: &Path, model: &Path) -> (f64, f64) {
    let m = HandModel::load(model).unwrap();
    let d: Value = serde_json::from_str(&std::fs::read_to_string(fixture).unwrap()).unwrap();
    let nums = |k: &str| -> Vec<f64> {
        d[k].as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let mut row = vec![0.0f32; m.input_len()];
    for (i, v) in nums("row_idx").iter().zip(nums("row_val")) {
        row[*i as usize] += v as f32;
    }
    let unseen: [u8; KINDS] = std::array::from_fn(|k| nums("unseen")[k] as u8);
    let sizes: [u8; SEATS] = std::array::from_fn(|j| nums("sizes")[j] as u8);
    let prep = m.prepare(&row);

    let mut worst_logq = 0.0f64;
    let layouts = d["layouts"].as_array().unwrap();
    for (l, want) in layouts.iter().zip(nums("logq")) {
        let got = m.log_chance(&prep, &unseen, &sizes, &layout(l.as_str().unwrap()));
        worst_logq = worst_logq.max((got - want).abs());
    }

    let n = d["draws"].as_u64().unwrap() as usize;
    let tries = d["tries"].as_u64().unwrap() as usize;
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let (mut sum, mut sq) = ([0.0f64; STEPS], [0.0f64; STEPS]);
    for _ in 0..n {
        let (l, logq) = m.draw(&prep, &unseen, &sizes, tries, &mut rng);
        assert!(logq.is_finite() && logq <= 0.0);
        for j in 0..SEATS {
            let total: u32 = l[j].iter().map(|&c| u32::from(c)).sum();
            assert_eq!(total, u32::from(sizes[j]), "seat {j}'s hand size");
        }
        for k in 0..KINDS {
            assert!(l.iter().map(|h| h[k]).sum::<u8>() <= unseen[k], "kind {k}");
            for j in 0..SEATS {
                let x = f64::from(l[j][k]);
                sum[j * KINDS + k] += x;
                sq[j * KINDS + k] += x * x;
            }
        }
    }
    let (mean_p, sd_p) = (nums("mean"), nums("sd"));
    let mut worst_z = 0.0f64;
    for s in 0..STEPS {
        let mean = sum[s] / n as f64;
        let sd = (sq[s] / n as f64 - mean * mean).max(0.0).sqrt();
        let se = ((sd * sd + sd_p[s] * sd_p[s]) / n as f64).sqrt();
        let gap = (mean - mean_p[s]).abs();
        let z = if se > 0.0 {
            gap / se
        } else if gap < 1e-9 {
            0.0
        } else {
            f64::INFINITY
        };
        worst_z = worst_z.max(z);
    }
    eprintln!(
        "{}: log chance within {worst_logq:.2e} of PyTorch's; draws' counts within {worst_z:.2} \
         standard errors (102 counts, {n} draws each side)",
        fixture.display()
    );
    (worst_logq, worst_z)
}

#[test]
fn the_rust_draw_matches_pytorch_on_a_small_model() {
    let (logq, z) = check(
        &data("tests/data/hand-tiny.json"),
        &data("tests/data/hand-tiny.mjhm"),
    );
    assert!(logq < 1e-4, "log chance off by {logq}");
    // 102 counts: the largest of 102 normal gaps passes 4.5 once in about 70,000.
    assert!(z < 4.5, "a count's mean is {z} standard errors off");
}

/// The same check on the study's model i (`hand_model.py fixture --tag i`, files
/// under `runs/`, not in git): `cargo test --release -p mahjong-search --test
/// hand_model -- --ignored`.
#[test]
#[ignore]
fn the_rust_draw_matches_pytorch_on_model_i() {
    let dir = data("../../runs/evgap/hand-real");
    for (fixture, model) in [
        ("fixture-i.json", "hand-i.mjhm"),
        ("fixture-i-half.json", "hand-i-half.mjhm"),
    ] {
        let (logq, z) = check(&dir.join(fixture), &dir.join(model));
        assert!(logq < 1e-4, "{model}: log chance off by {logq}");
        assert!(
            z < 4.5,
            "{model}: a count's mean is {z} standard errors off"
        );
    }
}
