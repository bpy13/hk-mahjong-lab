//! Decisions of self-play hands to fit on, several a hand (study
//! `docs/study-results/2026-12-15-review-late.md`). The hands and the play are
//! those of `evcheck positions` (`positions::hand_wall`, the model in every seat,
//! the same generator streams), but every decision with a choice is kept with a
//! chance that looks only at the hand so far, so at each kept decision the real
//! wall is still an exact draw from what the player to act cannot see.
//!
//! ```text
//! evpos net=<net.mjnn> out=<positions.jsonl> hands=<n> [first=0] [seed=2026121501]
//!       [keep=5,7,25] [threads=T]
//! ```
//! `keep`: per cent of the decisions kept before the 24th discard, from it to the
//! 47th, and from the 48th. A decision where a win is legal is never kept
//! (`evgrid` values none). One line a decision, as `Position::to_json` writes it;
//! `id` is `hand * 1000 +` the decision's place among the hand's kept ones, so
//! files of different hand ranges never share an id. `threads` defaults to
//! `HKQ_THREADS`, else 1; the file does not depend on it.

use mahjong_evcheck::positions::{hand_wall, Position};
use mahjong_evcheck::{keyed, Model};
use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, RuleSet, State};
use mahjong_search::Mlp;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Kept decisions a hand at most (the width of the hand's share of the ids).
const PER_HAND: usize = 1000;

fn fail(msg: &str) -> ! {
    eprintln!("evpos: {msg}");
    std::process::exit(2);
}

fn args() -> HashMap<String, String> {
    let mut m = HashMap::new();
    for a in std::env::args().skip(1) {
        match a.split_once('=') {
            Some((k, v)) => {
                m.insert(k.to_string(), v.to_string());
            }
            None => fail(&format!("argument {a:?} is not key=value")),
        }
    }
    m
}

fn num<T: std::str::FromStr>(m: &HashMap<String, String>, k: &str, default: T) -> T {
    match m.get(k) {
        Some(v) => v.parse().unwrap_or_else(|_| fail(&format!("bad {k}={v}"))),
        None => default,
    }
}

/// `keep=a,b,c`: per cent kept before the 24th discard, to the 47th, from the 48th.
fn parse_keep(text: &str) -> Result<[u32; 3], String> {
    let parts: Vec<u32> = text
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<u32>()
                .map_err(|_| format!("bad keep={text}"))
        })
        .collect::<Result<_, _>>()?;
    match parts[..] {
        [a, b, c] if a <= 100 && b <= 100 && c <= 100 => Ok([a, b, c]),
        _ => Err(format!("bad keep={text}: three per cents")),
    }
}

/// The stage of a decision made after `discards` discards: 0, 1 or 2.
fn stage(discards: usize) -> usize {
    match discards {
        0..=23 => 0,
        24..=47 => 1,
        _ => 2,
    }
}

/// Plays hand `hand` with the model in every seat to its end and returns the
/// decisions kept. The coin that keeps a decision has a stream of its own, so the
/// hand is played exactly as `positions::draw_position` plays it.
fn hand_positions(model: &Model, seed: u64, hand: u64, keep: [u32; 3]) -> Vec<Position> {
    let wall = hand_wall(seed, hand);
    let mut s = State::from_wall(RuleSet::default(), wall.clone());
    let mut rng = ChaCha8Rng::seed_from_u64(keyed(seed, hand, 3, 0));
    let mut coin = ChaCha8Rng::seed_from_u64(keyed(seed, hand, 4, 0));
    let mut actions = Vec::new();
    let mut legal = Vec::new();
    let mut discards = 0usize;
    let mut kept = Vec::new();
    while let Some(p) = s.current_player() {
        s.legal_actions(&mut legal);
        let window = matches!(s.phase_name(), "claim" | "rob");
        if legal.len() > 1 {
            let take = coin.gen_range(0..100u32) < keep[stage(discards)];
            let win = legal
                .iter()
                .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin));
            if take && !win && kept.len() < PER_HAND {
                kept.push(Position {
                    id: hand as usize * PER_HAND + kept.len(),
                    hand,
                    seat: p,
                    discards,
                    call: window,
                    wall: wall.clone(),
                    actions: actions.clone(),
                });
            }
        }
        let a = model.agent().choose(&s, &legal, &mut rng);
        if !window && matches!(a, Action::Discard(_)) {
            discards += 1;
        }
        actions.push(a);
        s.apply(a);
    }
    kept
}

fn main() {
    let m = args();
    let text = |k: &str| {
        m.get(k)
            .cloned()
            .unwrap_or_else(|| fail(&format!("missing {k}=")))
    };
    let net = text("net");
    let model = Model::new(Arc::new(
        Mlp::load(&net).unwrap_or_else(|e| fail(&format!("network {net}: {e}"))),
    ));
    let out = text("out");
    let hands: usize = num(&m, "hands", 1000);
    let first: u64 = num(&m, "first", 0);
    let seed: u64 = num(&m, "seed", 2_026_121_501);
    let keep =
        parse_keep(m.get("keep").map_or("5,7,25", |s| s.as_str())).unwrap_or_else(|e| fail(&e));
    let env = std::env::var("HKQ_THREADS")
        .ok()
        .and_then(|s| s.parse().ok());
    let threads: usize = num(&m, "threads", env.unwrap_or(1usize)).max(1);
    let slots: Vec<Mutex<Vec<Position>>> = (0..hands).map(|_| Mutex::new(Vec::new())).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(hands.max(1)) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= hands {
                    break;
                }
                *slots[i].lock().unwrap() = hand_positions(&model, seed, first + i as u64, keep);
            });
        }
    });
    let tmp = format!("{out}.tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp).expect("create"));
    let (mut n, mut calls, mut by_stage) = (0usize, 0usize, [0usize; 3]);
    for slot in slots {
        for p in slot.into_inner().unwrap() {
            writeln!(f, "{}", p.to_json()).expect("write");
            n += 1;
            calls += usize::from(p.call);
            by_stage[stage(p.discards)] += 1;
        }
    }
    f.flush().expect("write");
    drop(f);
    std::fs::rename(&tmp, &out).expect("rename");
    eprintln!(
        "{n} decisions of hands {first}..{} (seed {seed}, keep {keep:?}); by stage {by_stage:?}; {calls} in a claim window",
        first + hands as u64
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahjong_evcheck::mix;
    use mahjong_evcheck::positions::draw_position;
    use mahjong_evcheck::Record;
    use mahjong_hk::NUM_ACTION_CODES;
    use mahjong_search::features::STATE_LEN;

    /// A small MJNN v2 network with `policy` and a 4-wide `value` output (copy of
    /// `tiny_model` of `src/bin/evgrid.rs`).
    fn tiny_model() -> Model {
        let mut b = b"MJNN".to_vec();
        b.extend(2u32.to_le_bytes());
        let slices = |b: &mut Vec<u8>, s: &[(&str, usize, usize)]| {
            b.extend((s.len() as u32).to_le_bytes());
            for &(name, off, len) in s {
                b.extend((name.len() as u32).to_le_bytes());
                b.extend(name.as_bytes());
                b.extend((off as u32).to_le_bytes());
                b.extend((len as u32).to_le_bytes());
            }
        };
        slices(&mut b, &[("features", 0, STATE_LEN)]);
        slices(
            &mut b,
            &[
                ("policy", 0, NUM_ACTION_CODES),
                ("value", NUM_ACTION_CODES, 4),
            ],
        );
        let layers = [(16usize, STATE_LEN), (NUM_ACTION_CODES + 4, 16)];
        b.extend((layers.len() as u32).to_le_bytes());
        let mut x = 12345u64;
        for (out, inp) in layers {
            b.extend((out as u32).to_le_bytes());
            b.extend((inp as u32).to_le_bytes());
            for _ in 0..out * inp + out {
                x = mix(x);
                let v = ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.4;
                b.extend(v.to_le_bytes());
            }
        }
        Model::new(Arc::new(Mlp::from_bytes(&b).expect("tiny network")))
    }

    #[test]
    fn keep_parses() {
        assert_eq!(parse_keep("5,7,25"), Ok([5, 7, 25]));
        assert!(parse_keep("5,7").is_err());
        assert!(parse_keep("5,7,101").is_err());
        assert!(parse_keep("a,7,2").is_err());
        assert_eq!((stage(23), stage(24), stage(47), stage(48)), (0, 1, 1, 2));
    }

    /// Every kept decision replays as a record with the kept seat to act, more
    /// than one legal move and no legal win; keeping everything, the hand's
    /// decisions hold the benchmark's own position of that hand, move for move.
    #[test]
    fn the_kept_decisions_are_the_hands_own() {
        let model = tiny_model();
        let mut found = 0;
        for hand in 0..12u64 {
            let all = hand_positions(&model, 5, hand, [100, 100, 100]);
            for (k, p) in all.iter().enumerate() {
                assert_eq!(p.id, hand as usize * PER_HAND + k);
                let rec = Record::new(RuleSet::default(), &p.wall, &p.actions).expect("replays");
                assert_eq!(rec.observer, p.seat);
                assert!(rec.legal.len() > 1);
                assert!(!rec
                    .legal
                    .iter()
                    .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin)));
            }
            if let Some(b) = draw_position(&model, 5, hand, 30) {
                let rec = Record::new(RuleSet::default(), &b.wall, &b.actions).expect("replays");
                let win = rec
                    .legal
                    .iter()
                    .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin));
                let same = all
                    .iter()
                    .any(|p| p.actions == b.actions && p.seat == b.seat && p.wall == b.wall);
                assert!(same || win, "hand {hand}: the benchmark's decision is kept");
                found += usize::from(same);
            }
            // A lower rate keeps a part of the same decisions.
            let some = hand_positions(&model, 5, hand, [30, 30, 30]);
            assert!(some.len() <= all.len());
            assert!(some.iter().all(|p| all
                .iter()
                .any(|q| q.actions == p.actions && q.seat == p.seat)));
        }
        assert!(found > 0);
    }
}
