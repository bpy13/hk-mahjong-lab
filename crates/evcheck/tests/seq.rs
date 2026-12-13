//! The sampler that starts without the real layout (`mahjong_evcheck::seq`,
//! Task 52 of `docs/plans/2026-11-16-self-play-network.md`).
//!
//! Like `tests/sampler.rs`, the tests run on a small random policy network
//! built in memory. The full-size gate on the real network is the study's
//! late-stage run (`docs/study-results/2026-12-12-ev-accuracy.md`).

use mahjong_evcheck::positions::{draw_position, Position};
use mahjong_evcheck::record::Cache;
use mahjong_evcheck::seq::{seq_sample, SeqSpec};
use mahjong_evcheck::walk::Target;
use mahjong_evcheck::{record_walk, Model, Record, RecordTarget};
use mahjong_hk::{RuleSet, NUM_ACTION_CODES};
use mahjong_search::features::STATE_LEN;
use mahjong_search::Mlp;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;

/// A small random policy network (copy of `tests/sampler.rs`'s).
fn model(seed: u64, sharp: f32) -> Model {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let hidden = 16usize;
    let mut b = b"MJNN".to_vec();
    b.extend(1u32.to_le_bytes());
    b.extend(2u32.to_le_bytes());
    for (out, inp, scale) in [
        (hidden, STATE_LEN, 0.15f32),
        (NUM_ACTION_CODES, hidden, sharp),
    ] {
        b.extend((out as u32).to_le_bytes());
        b.extend((inp as u32).to_le_bytes());
        for _ in 0..out * inp {
            b.extend((rng.gen_range(-1.0f32..1.0) * scale).to_le_bytes());
        }
        for _ in 0..out {
            b.extend(0.0f32.to_le_bytes());
        }
    }
    Model::new(Arc::new(Mlp::from_bytes(&b).expect("a v1 network")))
}

fn positions(m: &Model, seed: u64, n: usize, call_percent: u64) -> Vec<Position> {
    (0u64..)
        .filter_map(|h| draw_position(m, seed, h, call_percent))
        .take(n)
        .collect()
}

fn record(p: &Position) -> Record {
    Record::new(RuleSet::default(), &p.wall, &p.actions).expect("a record")
}

const SPEC: SeqSpec = SeqSpec {
    particles: 6,
    cold: 40,
    moves: 3,
    thin: 10,
    resample: 0.5,
    keep: 0.8,
    focus: 1,
};

#[test]
fn a_built_layout_agrees_with_the_record() {
    let m = model(1, 0.8);
    let ps = positions(&m, 11, 24, 40);
    assert!(ps.iter().any(|p| p.call) && ps.iter().any(|p| !p.call));
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    for p in &ps {
        let rec = record(p);
        let wall = rec.free_layout(&mut rng, 200).expect("a consistent start");
        for i in 0..wall.len() {
            if rec.pinned[i] {
                assert_eq!(wall[i], rec.wall[i], "a known tile moved");
            }
        }
        let state = rec.state_in(&wall).expect("consistent");
        assert_eq!(state.events(), &rec.events[..]);
        assert_eq!(state.hand(rec.observer), rec.state.hand(rec.observer));
    }
}

#[test]
fn the_weight_of_the_first_turns_adds_up_to_the_whole() {
    // upto = 0: no factor; upto = all items: the plain weight; and the
    // weight only grows more negative as turns are added.
    let m = model(2, 1.5);
    for p in positions(&m, 12, 6, 30) {
        let rec = record(&p);
        let whole = rec.log_weight(&m, &p.wall).expect("positive weight");
        let mut t = RecordTarget::new(&rec, &m);
        let mut last = 0.0f64;
        for k in 0..=rec.items.len() {
            t.upto = k;
            let w = t.accept(&p.wall, f64::NEG_INFINITY).expect("weight");
            if k == 0 {
                assert_eq!(w, 0.0);
            }
            assert!(w <= last + 1e-12, "item {k}: {w} after {last}");
            last = w;
        }
        assert!((last - whole).abs() < 1e-9, "{last} vs {whole}");
        let mut pending = Vec::new();
        let a = rec.replay(&p.wall, &Cache::new(), &mut pending).unwrap();
        let mut pending2 = Vec::new();
        let b = rec
            .replay_upto(&p.wall, &Cache::new(), &mut pending2, usize::MAX, 1.0)
            .unwrap();
        assert_eq!(a.1, b.1);
        assert_eq!(pending.len(), pending2.len());
    }
}

#[test]
fn the_sampler_never_reads_the_hidden_tiles() {
    // Another wall with the same public story (a free walk from the real one)
    // makes a record that differs only in the hidden tiles. The sampler must
    // give the same layouts from it.
    let m = model(3, 1.5);
    let mut compared = 0;
    for p in positions(&m, 13, 10, 30) {
        let rec = record(&p);
        let mut walk = record_walk(&rec, &m);
        walk.set_beta(0.0);
        let mut rng = ChaCha8Rng::seed_from_u64(p.id as u64);
        let mut other = None;
        for _ in 0..20 {
            walk.steps(200, &mut rng);
            walk.reshuffle(&mut rng);
            if walk.wall == rec.wall {
                continue;
            }
            if let Ok(r2) = Record::new(RuleSet::default(), &walk.wall, &p.actions) {
                other = Some(r2);
                break;
            }
        }
        let Some(rec2) = other else { continue };
        assert_ne!(rec2.wall, rec.wall);
        assert_eq!(rec2.pinned, rec.pinned);
        let a = rec.free_layout(&mut ChaCha8Rng::seed_from_u64(5), 200);
        let b = rec2.free_layout(&mut ChaCha8Rng::seed_from_u64(5), 200);
        assert_eq!(a, b, "the built start reads the real wall");
        let a = seq_sample(&rec, &m, &SPEC, &mut ChaCha8Rng::seed_from_u64(6)).unwrap();
        let b = seq_sample(&rec2, &m, &SPEC, &mut ChaCha8Rng::seed_from_u64(6)).unwrap();
        assert_eq!(a.walls, b.walls, "the sampler reads the real wall");
        assert_eq!(a.log_z, b.log_z);
        compared += 1;
    }
    assert!(compared >= 3, "only {compared} positions compared");
}

#[test]
fn the_samplers_layouts_agree_with_the_record() {
    let m = model(4, 1.5);
    let mut rng = ChaCha8Rng::seed_from_u64(8);
    for p in positions(&m, 14, 5, 40) {
        let rec = record(&p);
        let run = seq_sample(&rec, &m, &SPEC, &mut rng).expect("a run");
        assert_eq!(run.walls.len(), SPEC.particles);
        assert_eq!(run.path.len(), 41);
        assert!(run.ess > 0.0 && run.ess <= 1.0 + 1e-12);
        assert!(run.log_z.is_finite() && run.log_z <= 1e-12);
        for (wall, &lw) in run.walls.iter().zip(&run.logw) {
            let state = rec.state_in(wall).expect("consistent");
            assert_eq!(state.events(), &rec.events[..]);
            let direct = rec.log_weight(&m, wall).expect("positive weight");
            assert!((direct - lw).abs() < 1e-9, "{direct} vs {lw}");
        }
    }
}

#[test]
fn the_real_layout_ranks_like_one_of_the_samplers_layouts() {
    // The real wall is a draw from the posterior, so its log weight falls
    // anywhere among the sampler's layouts: the mean rank is near 1/2 (as the
    // plain walk's test in `tests/sampler.rs`, which starts at the real wall;
    // this sampler never sees it).
    let m = model(7, 2.0);
    let ps = positions(&m, 15, 12, 20);
    let mut ranks = Vec::new();
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    for p in &ps {
        let rec = record(p);
        let truth = rec.log_weight(&m, &p.wall).unwrap();
        let run = seq_sample(&rec, &m, &SPEC, &mut rng).expect("a run");
        let mut below = 0.0;
        for &w in &run.logw {
            below += if w < truth - 1e-12 {
                1.0
            } else if (w - truth).abs() <= 1e-12 {
                rng.gen::<f64>()
            } else {
                0.0
            };
        }
        ranks.push(below / run.logw.len() as f64);
    }
    let mean = ranks.iter().sum::<f64>() / ranks.len() as f64;
    assert!((mean - 0.5).abs() < 0.3, "mean rank {mean:.3}");
}
