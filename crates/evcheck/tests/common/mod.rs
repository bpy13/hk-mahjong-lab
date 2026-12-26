//! What the command-line tests share: a tiny network file and a checked run.

use std::process::Command;

/// A one-layer MJNN v2 network with a `policy` and a 4-wide `value` output whose
/// weights follow a fixed pattern (as `solver.rs`'s test network).
pub fn tiny_value_net() -> Vec<u8> {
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

pub fn run(exe: &str, args: &[String]) {
    let out = Command::new(exe).args(args).output().expect("run");
    assert!(
        out.status.success(),
        "{exe} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
