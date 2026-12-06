//! The search budget study's shared pieces (plan 2026-11-16 Task 39): a setting of
//! the network search written as text, the fixed positions every setting is timed
//! on, and the timer itself. The same code runs natively
//! (`examples/budget_time.rs`) and in Node WebAssembly (`crates/search-wasm`), so
//! the two timings differ only in the machine.
//!
//! A setting is the raw network (`raw`: [`NetPolicy`], the top legal move, no
//! search) or a `netsearch` with the study's knobs, written with the agent spec's
//! option names: `candidates=3,samples=64,rollout=fast` plays to the end of the
//! hand; `leaf=value,depth=8` stops each rollout at depth 8 and reads the value
//! head. `threads` is always 1 (the phone's setting; the match driver parallelises
//! over walls instead).
//!
//! Timing positions: games the raw network plays against itself from `seed`
//! (ChaCha8, the same on every platform), one decision with a choice per game
//! drawn by reservoir sampling over that game's decisions, so claims and turns
//! appear in their natural shares.

use crate::agent::Agent;
use crate::belief::BeliefModel;
use crate::net::{Mlp, NetPolicy};
use crate::netsearch::{NetSearch, RolloutKind, SearchSettings};
use crate::world::WorldSampler;
use mahjong_games::{Game, Policy};
use mahjong_hk::{RuleSet, State};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;
use web_time::Instant;

/// One setting of the study.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Setting {
    /// The network's top legal move, no search.
    Raw,
    /// `netsearch` with these knobs (one thread, no time limit, `z` 2).
    Search {
        candidates: usize,
        samples: usize,
        rollout: RolloutKind,
        /// `None`: rollouts to the end of the hand.
        leaf_depth: Option<usize>,
    },
}

impl Setting {
    /// Parses `raw` or `candidates=3,samples=64,rollout=fast[,leaf=value,depth=8]`.
    pub fn parse(text: &str) -> Result<Setting, String> {
        if text.trim() == "raw" {
            return Ok(Setting::Raw);
        }
        let d = SearchSettings::default();
        let (mut candidates, mut samples, mut rollout) = (d.candidates, d.samples, d.rollout);
        let (mut leaf_value, mut depth) = (false, None);
        for kv in text.split(',').filter(|s| !s.trim().is_empty()) {
            let (k, v) = kv
                .split_once('=')
                .ok_or_else(|| format!("bad option {kv:?}"))?;
            let num = || {
                v.parse::<usize>()
                    .map_err(|_| format!("bad number {v:?} for {k}"))
            };
            match (k.trim(), v.trim()) {
                ("candidates" | "k", _) => candidates = num()?.max(1),
                ("samples" | "n", _) => samples = num()?.max(1),
                ("rollout", "fast") => rollout = RolloutKind::Fast,
                ("rollout", "net") => rollout = RolloutKind::Net,
                ("leaf", "value") => leaf_value = true,
                ("leaf", "full" | "rollout") => leaf_value = false,
                ("depth", _) => depth = Some(num()?),
                _ => return Err(format!("unknown setting option {k}={v}")),
            }
        }
        if depth.is_some() && !leaf_value {
            return Err("depth= needs leaf=value".to_string());
        }
        Ok(Setting::Search {
            candidates,
            samples,
            rollout,
            leaf_depth: leaf_value.then(|| depth.unwrap_or(8)),
        })
    }

    /// The agent: the raw network, or the search over `net` with determinizations
    /// from `belief` (importance weights on, the study's `weights=1`) or best-of-K
    /// without one.
    pub fn agent(&self, net: Arc<Mlp>, belief: Option<Arc<BeliefModel>>) -> Result<Agent, String> {
        match *self {
            Setting::Raw => Ok(Agent::Net(NetPolicy(net))),
            Setting::Search {
                candidates,
                samples,
                rollout,
                leaf_depth,
            } => {
                let settings = SearchSettings {
                    candidates,
                    samples,
                    rollout,
                    leaf_depth,
                    belief: match belief {
                        Some(m) => WorldSampler::belief(m, true),
                        None => WorldSampler::BestOfK,
                    },
                    threads: 1,
                    seed: 0,
                    time_limit: None,
                    z: 2.0,
                    stop: None,
                };
                Ok(Agent::NetSearch(NetSearch::new(net, settings)?))
            }
        }
    }
}

/// `count` positions with a choice (two or more legal moves), one per game the raw
/// network plays against itself from `seed`.
pub fn timing_positions(net: Arc<Mlp>, count: usize, seed: u64) -> Vec<State> {
    let policy = NetPolicy(net);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(count);
    let mut legal = Vec::new();
    while out.len() < count {
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let mut pick: Option<State> = None;
        let mut seen = 0u32;
        while let Some(_p) = s.current_player() {
            s.legal_actions(&mut legal);
            if legal.len() > 1 {
                seen += 1;
                if rng.gen_range(0..seen) == 0 {
                    pick = Some(s.clone());
                }
            }
            let a = policy.choose(&s, &legal, &mut rng);
            s.apply(a);
        }
        if let Some(p) = pick {
            out.push(p);
        }
    }
    out
}

/// One timed decision.
#[derive(Clone, Debug)]
pub struct TimedDecision {
    /// Wall-clock time of the decision in milliseconds.
    pub ms: f64,
    /// Legal moves at the position.
    pub legal: usize,
    /// The engine's phase name (`turn`, `claim`, ...).
    pub phase: &'static str,
}

/// Times `agent` on every position (the agent's own `choose`, as a match calls
/// it), with a fresh ChaCha8 generator from `seed` for each decision.
pub fn time_agent(agent: &Agent, positions: &[State], seed: u64) -> Vec<TimedDecision> {
    let mut legal = Vec::new();
    positions
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9));
            s.legal_actions(&mut legal);
            let t = Instant::now();
            let a = agent.choose(s, &legal, &mut rng);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            std::hint::black_box(a);
            TimedDecision {
                ms,
                legal: legal.len(),
                phase: s.phase_name(),
            }
        })
        .collect()
}

/// The timed decisions as JSON rows (`[{"ms":..,"legal":..,"phase":".."},..]`).
pub fn timing_json(rows: &[TimedDecision]) -> String {
    let items: Vec<String> = rows
        .iter()
        .map(|r| {
            format!(
                "{{\"ms\":{:.4},\"legal\":{},\"phase\":\"{}\"}}",
                r.ms, r.legal, r.phase
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setting_text_round_trips_the_knobs() {
        assert_eq!(Setting::parse("raw").unwrap(), Setting::Raw);
        let s = Setting::parse("candidates=5,samples=16,rollout=net,leaf=value,depth=4").unwrap();
        assert_eq!(
            s,
            Setting::Search {
                candidates: 5,
                samples: 16,
                rollout: RolloutKind::Net,
                leaf_depth: Some(4),
            }
        );
        let base = Setting::parse("").unwrap();
        assert_eq!(
            base,
            Setting::Search {
                candidates: 3,
                samples: 64,
                rollout: RolloutKind::Fast,
                leaf_depth: None,
            }
        );
        assert!(Setting::parse("depth=4").is_err());
        assert!(Setting::parse("rollout=slow").is_err());
    }

    #[test]
    fn timing_positions_are_fixed_by_the_seed_and_have_a_choice() {
        let net = Arc::new(Mlp::from_bytes(&crate::netsearch::test_net_bytes(true)).unwrap());
        let a = timing_positions(Arc::clone(&net), 5, 7);
        let b = timing_positions(net, 5, 7);
        assert_eq!(a.len(), 5);
        for (x, y) in a.iter().zip(&b) {
            assert!(x.legal_actions_vec().len() > 1);
            assert_eq!(x.legal_actions_vec(), y.legal_actions_vec());
            assert_eq!(x.phase_name(), y.phase_name());
        }
    }
}
