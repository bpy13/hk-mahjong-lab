//! The review reference's two readings (plan 2026-11-16 Task 51,
//! `mahjong_app_api::solver::review`) equal `evgrid`'s, the study's reference code:
//! on 20 benchmark positions (`tests/data/review-positions.jsonl`, every 42nd of
//! the 856), source `belief`, readings `fast.d4` and `fast.full`, same seed. A
//! small network with a value head stands in for the app's (not in git) and the
//! layouts are fewer (8 and 16, not 64 and 256) to keep the debug build quick;
//! the full-size check on the app's network is in the study note.

use mahjong_search::pimc::clipped_weights;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const D4: usize = 8;
const FULL: usize = 16;

/// A one-layer MJNN v2 network with a `policy` and a 4-wide `value` output whose
/// weights follow a fixed pattern (as `solver.rs`'s test network).
fn tiny_value_net() -> Vec<u8> {
    const POLICY: u32 = 134;
    let out = POLICY + 4;
    let mut b = b"MJNN".to_vec();
    let u32s = |b: &mut Vec<u8>, xs: &[u32]| xs.iter().for_each(|x| b.extend(x.to_le_bytes()));
    u32s(&mut b, &[2, 0, 2]);
    b.extend(6u32.to_le_bytes());
    b.extend(b"policy");
    u32s(&mut b, &[0, POLICY]);
    b.extend(5u32.to_le_bytes());
    b.extend(b"value");
    u32s(&mut b, &[POLICY, 4]);
    u32s(&mut b, &[1, out, 1]);
    for _ in 0..2 {
        for c in 0..out {
            let x = if c < POLICY {
                ((c * 37) % 11) as f32 * 0.4
            } else {
                [0.5f32, -0.2, 0.1, -0.4][(c - POLICY) as usize]
            };
            b.extend(x.to_le_bytes());
        }
    }
    b
}

fn run(exe: &str, args: &[String]) {
    let out = Command::new(exe).args(args).output().expect("run");
    assert!(
        out.status.success(),
        "{exe} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The engine's clipped-weight mean of each move over `rows[layout][move]`.
fn clipped_mean(rows: &[Value], logw: &[f64]) -> Vec<f64> {
    let w = clipped_weights(logw);
    let total: f64 = w.iter().sum();
    let moves = rows[0].as_array().unwrap().len();
    (0..moves)
        .map(|c| {
            rows.iter()
                .zip(&w)
                .map(|(r, w)| r[c].as_f64().unwrap() * w)
                .sum::<f64>()
                / total
        })
        .collect()
}

#[test]
fn the_reviews_readings_equal_evgrids() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let positions = root.join("tests/data/review-positions.jsonl");
    let belief = root.join("../../models/belief.mjnn");
    let dir: PathBuf = std::env::temp_dir().join(format!("evreview-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let net = dir.join("tiny.mjnn");
    std::fs::write(&net, tiny_value_net()).unwrap();
    let grid = dir.join("grid");
    let rows = dir.join("rows.jsonl");
    let s = |p: &Path| p.to_string_lossy().into_owned();
    let common = [
        format!("net={}", s(&net)),
        format!("belief={}", s(&belief)),
        format!("positions={}", s(&positions)),
        "seed=1".into(),
        "threads=4".into(),
    ];
    let mut a = common.to_vec();
    a.extend([
        format!("out={}", s(&grid)),
        "depths=4".into(),
        format!("layouts={FULL}"),
        "net_layouts=0".into(),
        "walks=none".into(),
    ]);
    run(env!("CARGO_BIN_EXE_evgrid"), &a);
    let mut b = common.to_vec();
    b.extend([
        format!("out={}", s(&rows)),
        format!("d4_layouts={D4}"),
        format!("full_layouts={FULL}"),
        // The tiny network has no trunk for `review`'s result head.
        "value_head=own".into(),
    ]);
    run(env!("CARGO_BIN_EXE_evreview"), &b);

    let reviews: HashMap<u64, Value> = std::fs::read_to_string(&rows)
        .unwrap()
        .lines()
        .map(|l| {
            let v: Value = serde_json::from_str(l).unwrap();
            (v["id"].as_u64().unwrap(), v)
        })
        .collect();
    let mut checked = 0;
    for f in std::fs::read_dir(&grid).unwrap() {
        let g: Value =
            serde_json::from_str(&std::fs::read_to_string(f.unwrap().path()).unwrap()).unwrap();
        let id = g["id"].as_u64().unwrap();
        if g["win_legal"] == true {
            assert!(!reviews.contains_key(&id), "position {id}: a win is legal");
            continue;
        }
        let r = &reviews[&id];
        assert_eq!(r["complete"], true);
        let src = &g["sources"]["belief"];
        let logw: Vec<f64> = src["logw"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let d4_rows = src["fast"]["d4"].as_array().unwrap();
        let full_rows = src["fast"]["full"].as_array().unwrap();
        let d4 = clipped_mean(&d4_rows[..D4], &logw[..D4]);
        let full = clipped_mean(full_rows, &logw);
        let by_code: HashMap<u64, &Value> = r["moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| (m["move"].as_u64().unwrap(), m))
            .collect();
        let moves = g["moves"].as_array().unwrap();
        assert_eq!(
            by_code.len(),
            moves.len(),
            "position {id}: every legal move"
        );
        for (c, code) in moves.iter().enumerate() {
            let m = by_code[&code.as_u64().unwrap()];
            // evgrid stores each layout's points to 3 decimals.
            for (name, want) in [("d4", d4[c]), ("full", full[c])] {
                let got = m[name].as_f64().unwrap();
                assert!(
                    (got - want).abs() < 1e-3,
                    "position {id}, move {code}, {name}: review {got}, evgrid {want}"
                );
            }
        }
        checked += 1;
    }
    assert_eq!(checked, reviews.len());
    assert!(
        checked >= 15,
        "only {checked} positions without a legal win"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
