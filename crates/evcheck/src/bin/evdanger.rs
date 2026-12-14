//! How well the app's guess of the hidden tiles knows which discard deals in
//! (study of 2026-12-15, `docs/study-results/2026-12-15-review-late.md`).
//!
//! ```text
//! evdanger belief=<belief .mjnn> positions=<positions.jsonl> out=<file.jsonl>
//!          [layouts=256] [variants=base:16:0.8] [layouts_dir=<dir>] [matrix=0] [seed=1]
//!          [from=0] [to=N] [step=1] [offset=0] [threads=T]
//! ```
//!
//! For every selected position where the observer is to discard (a position
//! where a win is legal, or with no discard among its moves, is left out) and
//! every legal discard, one line of `out` holds the chance that the discard is
//! won at once by another seat, read three ways:
//!
//! * `real`: the real hands. `dealin` is 1 when some seat wins on the tile now
//!   (every seat that may win does, as in the benchmark's play-outs), `pay` the
//!   observer's points for the hand then, `win` which of the three other seats
//!   (next, across, previous) wait on it. `waiting`, `waits`, `melds` and
//!   `concealed` describe those seats' real hands.
//! * `head`: the belief model's own reading from what the observer sees
//!   (`crates/search/src/belief.rs`): `dealin` per discard and other seat (the
//!   `dealin` head, or `tenpai × waits` in a file without it), `tenpai`, the
//!   `faan` and `outcome` rows and, when the file has it, the race `state`.
//! * `var`: one entry per sampler of `variants` (`name:draws:tilt`, the belief
//!   sampler with importance weights; `base:16:0.8` is the app's own). `p` is
//!   the share of its `layouts` worlds in which the discard is won at once,
//!   under the search's clipped weights (`pu`: every world counted once), `pay`
//!   the mean of the observer's points in those worlds, `ready` per other seat
//!   the weighted share of worlds in which its hand waits on some tile, `ess`
//!   the effective number of worlds under the clipped weights. World `l` of
//!   `base` is world `l` of `evgrid`'s belief source for the same `seed`.
//!   `matrix=1` adds `logw` (every world's log weight) and `ind` (per world, a
//!   digit a discard: 1 when it is won at once), so a stored `evgrid` reading
//!   of the same worlds can be split into the hands that end at once and the
//!   rest. `layouts_dir` adds the entry `file`: the same numbers for the layouts
//!   of another guess, read from a file a position (`shared/layout_file.rs`), as
//!   `evgrid` reads them.
//!
//! Nothing here is used by the app.

use mahjong_evcheck::positions::Position;
use mahjong_evcheck::{keyed, Record};
use mahjong_games::Game;
use mahjong_hk::{Action, RuleSet, State};
use mahjong_search::pimc::clipped_weights;
use mahjong_search::world::sample_world_from;
use mahjong_search::{BeliefModel, WorldSampler};
use mahjong_tiles::{Tile, NUM_KINDS};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[path = "shared/layout_file.rs"]
mod layout_file;

struct Args(HashMap<String, String>);

impl Args {
    fn parse() -> Args {
        let mut m = HashMap::new();
        for a in std::env::args().skip(1) {
            match a.split_once('=') {
                Some((k, v)) => {
                    m.insert(k.to_string(), v.to_string());
                }
                None => fail(&format!("argument {a:?} is not key=value")),
            }
        }
        Args(m)
    }
    fn text(&self, k: &str) -> String {
        self.0
            .get(k)
            .cloned()
            .unwrap_or_else(|| fail(&format!("missing {k}=")))
    }
    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> T {
        match self.0.get(k) {
            Some(v) => v.parse().unwrap_or_else(|_| fail(&format!("bad {k}={v}"))),
            None => default,
        }
    }
    fn threads(&self) -> usize {
        let env = std::env::var("HKQ_THREADS")
            .ok()
            .and_then(|s| s.parse().ok());
        self.num("threads", env.unwrap_or(1usize)).max(1)
    }
}

fn fail(msg: &str) -> ! {
    eprintln!("evdanger: {msg}");
    std::process::exit(2);
}

fn load_positions(path: &str) -> Vec<Position> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v: Value =
                serde_json::from_str(l).unwrap_or_else(|e| fail(&format!("{path}: {e}")));
            Position::from_json(&v).unwrap_or_else(|e| fail(&format!("{path}: {e}")))
        })
        .collect()
}

/// Runs `work` on every index of `0..n` over `threads` threads.
fn parallel(n: usize, threads: usize, work: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(n.max(1)) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                work(i);
            });
        }
    });
}

/// The seed `ranked_with` hands the search and the generator of world `i`
/// (as `evgrid` keys them, so the worlds are the same).
fn world_rng(seed_k: u64, i: usize) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64((seed_k ^ 0x5EED) ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// One sampler of `variants`.
struct Variant {
    name: String,
    draws: usize,
    tilt: f64,
}

fn parse_variants(text: &str) -> Vec<Variant> {
    text.split(',')
        .filter(|s| !s.is_empty())
        .map(|entry| {
            let f: Vec<&str> = entry.split(':').collect();
            let bad = || -> ! { fail(&format!("bad variant {entry:?}: name:draws:tilt")) };
            if f.len() != 3 {
                bad();
            }
            Variant {
                name: f[0].to_string(),
                draws: f[1].parse().unwrap_or_else(|_| bad()),
                tilt: f[2].parse().unwrap_or_else(|_| bad()),
            }
        })
        .collect()
}

/// The observer's points for the hand if it discards `tile` now and every seat
/// that may win on it does, with the winners as a seat mask; `None` when nobody
/// wins on it.
fn deal_in(state: &State, obs: usize, tile: Tile) -> Option<(i32, u8)> {
    if !(0..4).any(|s| s != obs && state.wins_on(s, tile)) {
        return None;
    }
    let mut s = state.clone();
    s.apply(Action::Discard(tile));
    let mut legal = Vec::new();
    while s.in_claim() && s.current_player().is_some() {
        s.legal_actions(&mut legal);
        if legal.contains(&Action::Win) {
            s.apply(Action::Win);
        } else if legal.contains(&Action::Pass) {
            s.apply(Action::Pass);
        } else {
            break;
        }
    }
    let r = s.result()?;
    let mask = r.wins.iter().fold(0u8, |m, w| m | (1 << w.seat));
    Some((r.deltas[obs], mask))
}

/// Whether `seat`'s hand wins on some tile kind now.
fn waits_of(state: &State, seat: usize) -> Vec<u8> {
    (0..NUM_KINDS as u8)
        .filter(|&k| state.wins_on(seat, Tile::from_index(k)))
        .collect()
}

fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}

fn danger_position(
    p: &Position,
    belief: &Arc<BeliefModel>,
    variants: &[Variant],
    layouts_dir: Option<&str>,
    layouts: usize,
    matrix: bool,
    seed: u64,
) -> Option<Value> {
    let rec = Record::new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap_or_else(|e| fail(&format!("position {}: {e}", p.id)));
    let legal = rec.legal.clone();
    if legal
        .iter()
        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
    {
        return None;
    }
    let obs = rec.observer;
    if rec.state.current_player() != Some(obs) {
        return None;
    }
    let tiles: Vec<Option<Tile>> = legal
        .iter()
        .map(|a| match a {
            Action::Discard(t) => Some(*t),
            _ => None,
        })
        .collect();
    if tiles.iter().all(|t| t.is_none()) {
        return None;
    }
    let others: Vec<usize> = (1..4).map(|r| (obs + r) % 4).collect();

    // The real hands.
    let real: Vec<Option<(i32, u8)>> = tiles
        .iter()
        .map(|t| t.and_then(|t| deal_in(&rec.state, obs, t)))
        .collect();
    let real_win: Vec<Value> = tiles
        .iter()
        .map(|t| match t {
            Some(t) => json!(others
                .iter()
                .map(|&s| u8::from(rec.state.wins_on(s, *t) && !rec.state.passed_win_locked(s, *t)))
                .collect::<Vec<u8>>()),
            None => Value::Null,
        })
        .collect();
    let real_waits: Vec<Vec<u8>> = others.iter().map(|&s| waits_of(&rec.state, s)).collect();

    // The belief model's own reading.
    let out = belief.run(&rec.state);
    let seat_of = |s: usize| out.seat(s).expect("another seat");
    let head_dealin: Vec<Value> = tiles
        .iter()
        .map(|t| match t {
            Some(t) => json!(others
                .iter()
                .map(|&s| round4(seat_of(s).dealin[t.index() as usize]))
                .collect::<Vec<f64>>()),
            None => Value::Null,
        })
        .collect();
    let head_tw: Vec<Value> = tiles
        .iter()
        .map(|t| match t {
            Some(t) => json!(others
                .iter()
                .map(|&s| round4(seat_of(s).tenpai * seat_of(s).waits[t.index() as usize]))
                .collect::<Vec<f64>>()),
            None => Value::Null,
        })
        .collect();
    let rows = |f: &dyn Fn(usize) -> Vec<f64>| -> Vec<Vec<f64>> {
        others
            .iter()
            .map(|&s| f(s).into_iter().map(round4).collect())
            .collect()
    };
    let head = json!({
        "dealin": head_dealin,
        "tw": head_tw,
        "tenpai": others.iter().map(|&s| round4(seat_of(s).tenpai)).collect::<Vec<f64>>(),
        "faan": rows(&|s| seat_of(s).faan.to_vec()),
        "outcome": rows(&|s| seat_of(s).outcome.to_vec()),
        "state": if belief.has_race_heads() {
            json!(rows(&|s| seat_of(s).state.map_or(Vec::new(), |x| x.to_vec())))
        } else {
            Value::Null
        },
        "points": out.points,
    });

    // The samplers.
    let seed_k = keyed(seed, p.id as u64, 0, 77);
    let mut var = serde_json::Map::new();
    // Each sampler of `variants`, then the layouts of `layouts_dir` (`None`).
    for v in variants
        .iter()
        .map(Some)
        .chain(layouts_dir.iter().map(|_| None))
    {
        let (worlds, logw): (Vec<State>, Vec<f64>) = match (v, layouts_dir) {
            (Some(v), _) => {
                let sampler = WorldSampler::Belief {
                    model: Arc::clone(belief),
                    weights: true,
                    draws: v.draws,
                    tilt: v.tilt,
                };
                (0..layouts)
                    .map(|i| {
                        sample_world_from(&rec.state, obs, &sampler, &mut world_rng(seed_k, i))
                    })
                    .unzip()
            }
            (None, Some(dir)) => {
                let (rows, logw) = layout_file::read_layouts(dir, p.id as u64, layouts)
                    .unwrap_or_else(|e| fail(&e));
                let worlds = rows
                    .iter()
                    .enumerate()
                    .map(|(i, digits)| {
                        let mut rng = world_rng(seed_k, i);
                        layout_file::layout_world(&rec.state, obs, digits, &mut rng).unwrap_or_else(
                            |e| fail(&format!("position {}, layout {i}: {e}", p.id)),
                        )
                    })
                    .collect();
                (worlds, logw)
            }
            (None, None) => unreachable!("no folder, no entry"),
        };
        let w = clipped_weights(&logw);
        let total: f64 = w.iter().sum();
        let ess = total * total / w.iter().map(|x| x * x).sum::<f64>();
        let hits: Vec<Vec<Option<i32>>> = worlds
            .iter()
            .map(|world| {
                tiles
                    .iter()
                    .map(|t| t.and_then(|t| deal_in(world, obs, t)).map(|(pts, _)| pts))
                    .collect()
            })
            .collect();
        let per_move = |f: &dyn Fn(usize) -> Value| -> Vec<Value> {
            tiles
                .iter()
                .enumerate()
                .map(|(m, t)| if t.is_some() { f(m) } else { Value::Null })
                .collect()
        };
        let p_w = per_move(&|m| {
            let hit: f64 = hits
                .iter()
                .zip(&w)
                .filter(|(h, _)| h[m].is_some())
                .map(|(_, w)| *w)
                .sum();
            json!(round4(hit / total))
        });
        let p_u = per_move(&|m| {
            json!(round4(
                hits.iter().filter(|h| h[m].is_some()).count() as f64 / layouts as f64
            ))
        });
        let pay = per_move(&|m| {
            let (mut num, mut den) = (0.0, 0.0);
            for (h, w) in hits.iter().zip(&w) {
                if let Some(pts) = h[m] {
                    num += w * pts as f64;
                    den += w;
                }
            }
            if den > 0.0 {
                json!(round4(num / den))
            } else {
                Value::Null
            }
        });
        let ready: Vec<f64> = others
            .iter()
            .map(|&s| {
                let hit: f64 = worlds
                    .iter()
                    .zip(&w)
                    .filter(|(world, _)| !waits_of(world, s).is_empty())
                    .map(|(_, w)| *w)
                    .sum();
                round4(hit / total)
            })
            .collect();
        let mut o = serde_json::Map::new();
        if let Some(v) = v {
            o.insert("draws".into(), json!(v.draws));
            o.insert("tilt".into(), json!(v.tilt));
        }
        o.insert("p".into(), json!(p_w));
        o.insert("pu".into(), json!(p_u));
        o.insert("pay".into(), json!(pay));
        o.insert("ready".into(), json!(ready));
        o.insert("ess".into(), json!(round4(ess)));
        if matrix {
            o.insert(
                "logw".into(),
                json!(logw.iter().map(|x| round4(*x)).collect::<Vec<f64>>()),
            );
            let ind: Vec<String> = hits
                .iter()
                .map(|h| {
                    h.iter()
                        .map(|x| if x.is_some() { '1' } else { '0' })
                        .collect()
                })
                .collect();
            o.insert("ind".into(), json!(ind));
        }
        let name = v.map_or("file", |v| v.name.as_str());
        var.insert(name.to_string(), Value::Object(o));
    }

    Some(json!({
        "id": p.id, "hand": p.hand, "seat": p.seat, "discards": p.discards, "call": p.call,
        "moves": legal.iter().map(|a| a.code()).collect::<Vec<u16>>(),
        "tiles": tiles.iter().map(|t| t.map_or(-1, |t| t.index() as i32)).collect::<Vec<i32>>(),
        "layouts": layouts,
        "real": {
            "dealin": real.iter().zip(&tiles).map(|(r, t)| match t {
                Some(_) => json!(u8::from(r.is_some())),
                None => Value::Null,
            }).collect::<Vec<Value>>(),
            "pay": real.iter().map(|r| r.map_or(Value::Null, |(pts, _)| json!(pts))).collect::<Vec<Value>>(),
            "win": real_win,
            "waiting": real_waits.iter().map(|w| u8::from(!w.is_empty())).collect::<Vec<u8>>(),
            "waits": real_waits,
            "melds": others.iter().map(|&s| rec.state.melds(s).len()).collect::<Vec<usize>>(),
            "concealed": others.iter().map(|&s| rec.state.concealed_count(s)).collect::<Vec<usize>>(),
        },
        "head": head,
        "var": var,
    }))
}

fn main() {
    let args = Args::parse();
    let belief_path = args.text("belief");
    let belief = Arc::new(
        BeliefModel::load(&belief_path).unwrap_or_else(|e| fail(&format!("{belief_path}: {e}"))),
    );
    let positions = load_positions(&args.text("positions"));
    let out_path = args.text("out");
    let layouts: usize = args.num("layouts", 256usize).max(1);
    let variants = parse_variants(
        &args
            .0
            .get("variants")
            .cloned()
            .unwrap_or_else(|| "base:16:0.8".to_string()),
    );
    let layouts_dir = args.0.get("layouts_dir").cloned();
    let matrix = args.num("matrix", 0u8) != 0;
    let seed: u64 = args.num("seed", 1u64);
    let from: usize = args.num("from", 0usize);
    let to: usize = args.num("to", positions.len());
    let step: usize = args.num("step", 1usize).max(1);
    let offset: usize = args.num("offset", 0usize);
    let threads = args.threads();
    let todo: Vec<usize> = (from..to.min(positions.len()))
        .filter(|i| (i - from) % step == offset)
        .collect();
    eprintln!(
        "evdanger: {} positions, {} layouts, {} samplers, {} threads; belief heads: counts {}, dealin/claim {}, race {}",
        todo.len(),
        layouts,
        variants.len(),
        threads,
        belief.has_counts(),
        belief.has_task19_heads(),
        belief.has_race_heads()
    );
    let lines: Mutex<Vec<Option<String>>> = Mutex::new(vec![None; todo.len()]);
    let done = AtomicUsize::new(0);
    let t = Instant::now();
    parallel(todo.len(), threads, |k| {
        let v = danger_position(
            &positions[todo[k]],
            &belief,
            &variants,
            layouts_dir.as_deref(),
            layouts,
            matrix,
            seed,
        );
        if let Some(v) = v {
            lines.lock().expect("lines")[k] = Some(serde_json::to_string(&v).expect("json"));
        }
        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(200) || n == todo.len() {
            eprintln!(
                "  {n}/{} positions, {:.0} s",
                todo.len(),
                t.elapsed().as_secs_f64()
            );
        }
    });
    let lines = lines.into_inner().expect("lines");
    let tmp = format!("{out_path}.tmp");
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(&tmp).unwrap_or_else(|e| fail(&format!("{tmp}: {e}"))),
    );
    let mut kept = 0usize;
    for line in lines.iter().flatten() {
        writeln!(f, "{line}").expect("write");
        kept += 1;
    }
    f.flush().expect("flush");
    drop(f);
    std::fs::rename(&tmp, &out_path).unwrap_or_else(|e| fail(&format!("{out_path}: {e}")));
    eprintln!("evdanger: {kept} positions written to {out_path}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall without flowers that deals `hands` (dealer first, 14 tiles, then 13 each); the
    /// rest follows in index order.
    fn wall_dealing(hands: [&[u8]; 4]) -> Vec<Tile> {
        let mut left = [4usize; NUM_KINDS];
        let mut wall = Vec::new();
        for hand in hands {
            for &k in hand {
                left[k as usize] -= 1;
                wall.push(Tile::from_index(k));
            }
        }
        for (k, &n) in left.iter().enumerate() {
            wall.extend(std::iter::repeat_n(Tile::from_index(k as u8), n));
        }
        wall
    }

    #[test]
    fn variants_parse() {
        let v = parse_variants("base:16:0.8,,wide:64:1.6");
        assert_eq!(v.len(), 2);
        assert_eq!(
            (v[0].name.as_str(), v[0].draws, v[0].tilt),
            ("base", 16, 0.8)
        );
        assert_eq!(
            (v[1].name.as_str(), v[1].draws, v[1].tilt),
            ("wide", 64, 1.6)
        );
    }

    /// The seat after the dealer holds 1112345678999 of one suit and waits on all nine of its
    /// tiles; the two other seats hold loose tiles. The dealer's 5 of that suit is won at once
    /// by that seat alone and the dealer pays; its dragon is won by nobody.
    #[test]
    fn deal_in_follows_the_real_hands() {
        let dealer: &[u8] = &[4, 27, 27, 28, 28, 29, 29, 30, 30, 31, 31, 32, 32, 33];
        let ready: &[u8] = &[0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8];
        let loose: &[u8] = &[9, 10, 12, 13, 15, 16, 18, 19, 21, 22, 24, 25, 33];
        let rules = RuleSet {
            flowers: false,
            ..RuleSet::default()
        };
        let state = State::from_wall(rules, wall_dealing([dealer, ready, loose, loose]));
        assert_eq!(state.current_player(), Some(0));
        assert_eq!(waits_of(&state, 1), (0..9).collect::<Vec<u8>>());
        assert!(waits_of(&state, 2).is_empty() && waits_of(&state, 3).is_empty());
        let (pay, winners) = deal_in(&state, 0, Tile::from_index(4)).expect("won at once");
        assert!(pay < 0, "the discarder pays, got {pay}");
        assert_eq!(winners, 0b0010);
        assert_eq!(deal_in(&state, 0, Tile::from_index(33)), None);
    }
}
