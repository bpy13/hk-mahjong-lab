//! Agents chosen by a spec string. Duplicate tournaments between them live in
//! [`crate::tournament`]; `duplicate` and its result types are re-exported here
//! for older callers.
//!
//! Spec strings:
//!
//! * a bot name: `random`, `efficiency`, `value`, `defensive`, `closed`, `fast`, `ev`,
//!   `race`, `chain`, `chain2`, `route` (`chain2` needs the env var `ROUTE_HELPERS`,
//!   `route` needs `ROUTE_TABLE`);
//! * `race` with options, e.g. `race:horizon=8,tie_margin=0.5,threat=0.2` and
//!   `belief=models/belief.mjnn` ([`crate::race`], `docs/race-bot.md`; without
//!   `belief=` it uses the heuristic belief);
//! * `ev` with options, e.g. `ev:horizon=8,clip=0.95,tie_margin=0.5,r_disc=2,
//!   four_meld_win=0.5,feed_clip=0.5-1.5,warn_p=0.1,fold=safest,floor=target`
//!   ([`crate::ev`],
//!   `docs/ev-bot.md` §4). Without `belief=` it uses the heuristic belief;
//!   `belief=models/belief.mjnn` reads the trained model ([`crate::belief`]);
//! * `defensive:belief=models/belief.mjnn`: `defensive` folding on expected loss
//!   from the belief model ([`crate::Danger::from_belief`]);
//! * `pimc` with options, e.g. `pimc:samples=64,candidates=4,ms=300,z=2`
//!   (see [`crate::pimc::Analysis::choose`] for `z`); `belief=models/belief.mjnn`
//!   draws determinizations from the belief model ([`crate::world::WorldSampler`]),
//!   with importance weights unless `weights=0` (`weights=1` is the default);
//!   `draws=` and `tilt=` override the candidate hands per opponent (16) and the
//!   shanten tilt of its resampling step ([`crate::world::default_tilt`]);
//!   `netpimc` takes the same options;
//!   `anchor=value|ev` picks the baseline bot the search must beat (default
//!   `value`) and `rollout=fast|ev` the bot that plays the searcher's own later
//!   moves in the rollouts (default `fast`; opponents always play the defending
//!   `fast`). The `ev` bot there reads the `belief=` model when one is given
//!   (else the heuristic belief) and runs with `floor=none`, the stronger
//!   setting in Task 10's matches (`docs/ev-bot.md` §10.2); `ev_<key>=<value>`
//!   passes any `ev:` option to it, e.g. `ev_floor=target,ev_horizon=6`
//!   ([`crate::pimc::pimc_anchored`]);
//! * `net:path=models/x.mjnn`: a trained network ([`crate::net`]); with
//!   `temperature=τ` (τ > 0) it samples each move from the softmax of the network's
//!   scores over the legal moves divided by τ, seeded by the caller's generator
//!   (plan 2026-11-16 Task 40's ladder probes; a legal win is still always declared);
//! * `netpimc:path=models/x.mjnn,samples=32,candidates=4,rollout=fast`: network-
//!   guided search. The network proposes the candidates and is the baseline that
//!   PIMC must beat; rollouts use the `fast` bot or (`rollout=net`) the network
//!   in every seat. `belief=` (and the other PIMC options) draw the
//!   determinizations as for `pimc`; `leaf=value,depth=6` stops each rollout
//!   after 6 discards and scores it with the network's value head
//!   ([`crate::pimc::LeafValue`]; needs an MJNN v3 network; `leaf=rollout`, the
//!   default, plays to the end).
//! * `netsearch:path=x.mjnn,candidates=3,samples=64,rollout=fast,leaf=value,depth=8,
//!   belief=models/belief-order.mjnn,threads=1,seed=0,ms=500,z=2`: the same search
//!   with one settings struct, forced-in moves and every option scored
//!   ([`crate::netsearch`]); `weights=`, `draws=` and `tilt=` as for `pimc`;
//!   `threads=1` never touches rayon, `threads=0` (the default) uses its pool.
//!   As an agent its search seed is drawn from the game's generator.
//! * `evrule:path=x.mjnn,ev=ev.mjnn,margin=2`: the network's first choice, unless
//!   the per-move EV model `ev=` puts another legal move `margin` points or more
//!   above it ([`crate::evnet`]; the default margin is 2).

use crate::belief::BeliefModel;
use crate::bots::{Bot, Fast, Value};
use crate::ev::{load_belief, Belief, EvBot, EvConfig, HeuristicBelief};
use crate::evnet::{EvNet, EvRule};
use crate::net::{top_actions, Mlp, NetAtTemperature, NetPolicy};
use crate::netsearch::{NetSearch, RolloutKind, SearchSettings};
use crate::pimc::{pimc, pimc_anchored, pimc_sampled, pimc_with_leaf, Analysis, PimcConfig};
use crate::pimc::{LeafValue, Rollout};
pub use crate::tournament::{duplicate, AgentResult, TournamentResult};
use crate::world::{default_tilt, WorldSampler, BELIEF_DRAWS};
use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, State};
use rand::Rng;
use std::sync::Arc;
use std::time::Duration;

/// A player: a rule-based bot, the PIMC solver, a network, or network + search.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum Agent {
    Bot(Bot),
    /// PIMC with best-of-K determinizations.
    Pimc(PimcConfig),
    /// PIMC with another world sampler (`pimc:...,belief=...`).
    PimcSampled {
        config: PimcConfig,
        sampler: WorldSampler,
    },
    /// PIMC with another baseline bot or own-rollout bot
    /// (`pimc:...,anchor=ev,rollout=ev`). Specs without `anchor=` and
    /// `rollout=` keep the two variants above, so their play is unchanged.
    PimcAnchored {
        config: PimcConfig,
        sampler: WorldSampler,
        anchor: Box<Bot>,
        /// The rollout policies; its seat is replaced by the player to act.
        rollout: Box<Rollout>,
    },
    Net(NetPolicy),
    /// `net:...,temperature=τ`: the network's scores sampled at temperature τ.
    NetSampled {
        net: NetPolicy,
        temperature: f64,
    },
    NetPimc {
        net: NetPolicy,
        config: PimcConfig,
        net_rollouts: bool,
        sampler: WorldSampler,
        /// `leaf=value`: rollouts stop at the leaf and take the value head.
        leaf: Option<LeafValue>,
    },
    /// `netsearch:...` ([`crate::netsearch`]).
    NetSearch(NetSearch),
    /// `evrule:...` ([`crate::evnet`]).
    EvRule(EvRule),
}

/// Default `depth=` for `netpimc:...,leaf=value` (plan Task 16).
pub const DEFAULT_LEAF_DEPTH: usize = 6;

/// Parses `k=v` options; `apply` handles each pair.
fn options(
    opts: &str,
    mut apply: impl FnMut(&str, &str) -> Result<(), String>,
) -> Result<(), String> {
    for kv in opts.split(',').filter(|s| !s.is_empty()) {
        let (k, v) = kv
            .split_once('=')
            .ok_or_else(|| format!("bad option {kv:?}"))?;
        apply(k, v)?;
    }
    Ok(())
}

/// PIMC options gathered from a spec; `belief=` and `weights=` may come in
/// either order, so the sampler is built at the end ([`PimcSpec::finish`]).
struct PimcSpec {
    config: PimcConfig,
    belief: Option<String>,
    weights: Option<bool>,
    draws: Option<usize>,
    tilt: Option<f64>,
}

impl PimcSpec {
    fn new(samples: usize, candidates: usize) -> PimcSpec {
        PimcSpec {
            config: PimcConfig {
                samples,
                candidates,
                ..PimcConfig::default()
            },
            belief: None,
            weights: None,
            draws: None,
            tilt: None,
        }
    }

    /// Handles one option; `Ok(false)` if `k` is not a PIMC option.
    fn option(&mut self, k: &str, v: &str) -> Result<bool, String> {
        let c = &mut self.config;
        let num = || {
            v.parse::<u64>()
                .map_err(|_| format!("bad number {v:?} for {k}"))
        };
        match k {
            "samples" => c.samples = num()? as usize,
            "candidates" => c.candidates = num()? as usize,
            "ms" => c.time_limit = Some(Duration::from_millis(num()?)),
            "seed" => c.seed = num()?,
            "z" => c.z = v.parse().map_err(|_| format!("bad number {v:?} for z"))?,
            "belief" => self.belief = Some(v.to_string()),
            "draws" => self.draws = Some((num()? as usize).max(1)),
            "tilt" => {
                self.tilt = Some(
                    v.parse()
                        .map_err(|_| format!("bad number {v:?} for tilt"))?,
                )
            }
            "weights" => {
                self.weights = Some(match v {
                    "1" => true,
                    "0" => false,
                    _ => return Err(format!("weights takes 0 or 1, not {v:?}")),
                })
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The finished config and sampler: with `belief=`, the belief sampler
    /// (importance weights on unless `weights=0`), else best-of-K.
    fn finish(self) -> Result<(PimcConfig, WorldSampler), String> {
        let sampler = match (self.belief, self.weights) {
            (Some(path), weights) => {
                if !std::path::Path::new(&path).exists() {
                    return Err(format!("belief model {path:?} not found"));
                }
                let weights = weights.unwrap_or(true);
                WorldSampler::Belief {
                    model: Arc::new(BeliefModel::load(&path)?),
                    weights,
                    draws: self.draws.unwrap_or(BELIEF_DRAWS),
                    tilt: self.tilt.unwrap_or(default_tilt(weights)),
                }
            }
            (None, weights) if weights.is_some() || self.draws.is_some() || self.tilt.is_some() => {
                return Err("weights=, draws= and tilt= need belief=...".to_string())
            }
            (None, _) => WorldSampler::BestOfK,
        };
        Ok((self.config, sampler))
    }
}

/// The `pimc` options `anchor=`, `rollout=` and `ev_<key>=` (see the module
/// docs). Kept apart from [`PimcSpec`] because `netpimc` has its own
/// `rollout=`.
struct AnchorSpec {
    anchor: Option<String>,
    rollout: Option<String>,
    ev: EvConfig,
    ev_options: bool,
}

impl AnchorSpec {
    fn new() -> AnchorSpec {
        AnchorSpec {
            anchor: None,
            rollout: None,
            // floor=none: the stronger `ev` in Task 10's matches.
            ev: EvConfig {
                pay_floor: false,
                ..EvConfig::default()
            },
            ev_options: false,
        }
    }

    /// Handles one option; `Ok(false)` if `k` is not one of these.
    fn option(&mut self, k: &str, v: &str) -> Result<bool, String> {
        match k {
            "anchor" if matches!(v, "value" | "ev") => self.anchor = Some(v.to_string()),
            "anchor" => return Err(format!("anchor is value or ev, not {v:?}")),
            "rollout" if matches!(v, "fast" | "ev") => self.rollout = Some(v.to_string()),
            "rollout" => return Err(format!("rollout is fast or ev, not {v:?}")),
            _ => match k.strip_prefix("ev_") {
                Some(key) if key != "belief" => {
                    self.ev.set(key, v)?;
                    self.ev_options = true;
                }
                _ => return Ok(false),
            },
        }
        Ok(true)
    }

    /// The anchor and rollout policies, or `None` when both are the defaults
    /// (`value`, `fast`), in which case the plain PIMC agents are used.
    fn finish(self, sampler: &WorldSampler) -> Result<Option<(Bot, Rollout)>, String> {
        let anchor_ev = self.anchor.as_deref() == Some("ev");
        let rollout_ev = self.rollout.as_deref() == Some("ev");
        if !anchor_ev && !rollout_ev {
            if self.ev_options {
                return Err("ev_ options need anchor=ev or rollout=ev".to_string());
            }
            return Ok(None);
        }
        let belief: Arc<dyn Belief> = match sampler {
            WorldSampler::Belief { model, .. } => Arc::clone(model) as Arc<dyn Belief>,
            // No agent spec draws with the hand-drawing network (Task 59).
            WorldSampler::BestOfK | WorldSampler::Hand { .. } => Arc::new(HeuristicBelief),
        };
        let ev = Bot::Ev(EvBot::new(self.ev, belief));
        let anchor = if anchor_ev {
            ev.clone()
        } else {
            Bot::Value(Value::default())
        };
        let own = if rollout_ev {
            ev
        } else {
            Bot::Fast(Fast::default())
        };
        Ok(Some((
            anchor,
            Rollout::with(0, own, Rollout::default_opponents()),
        )))
    }
}

fn load_net(path: Option<String>) -> Result<NetPolicy, String> {
    let path = path.ok_or("network agents need path=...")?;
    Ok(NetPolicy(Arc::new(Mlp::load(path)?)))
}

impl Agent {
    /// Parses a spec string (see the module docs).
    pub fn parse(spec: &str) -> Result<Agent, String> {
        let (name, opts) = spec.split_once(':').unwrap_or((spec, ""));
        match name {
            "pimc" => {
                let mut c = PimcSpec::new(64, 4);
                let mut a = AnchorSpec::new();
                options(opts, |k, v| {
                    if c.option(k, v)? || a.option(k, v)? {
                        Ok(())
                    } else {
                        Err(format!("unknown pimc option {k:?}"))
                    }
                })?;
                let (config, sampler) = c.finish()?;
                Ok(match (a.finish(&sampler)?, sampler) {
                    (Some((anchor, rollout)), sampler) => Agent::PimcAnchored {
                        config,
                        sampler,
                        anchor: Box::new(anchor),
                        rollout: Box::new(rollout),
                    },
                    (None, WorldSampler::BestOfK) => Agent::Pimc(config),
                    (None, sampler) => Agent::PimcSampled { config, sampler },
                })
            }
            "net" => {
                let mut path = None;
                let mut temperature = 0.0f64;
                options(opts, |k, v| match k {
                    "path" => {
                        path = Some(v.to_string());
                        Ok(())
                    }
                    "temperature" => {
                        temperature = v
                            .parse()
                            .ok()
                            .filter(|t: &f64| t.is_finite() && *t >= 0.0)
                            .ok_or(format!("bad temperature {v:?} (a number >= 0)"))?;
                        Ok(())
                    }
                    _ => Err(format!("unknown net option {k:?}")),
                })?;
                let net = load_net(path)?;
                Ok(if temperature > 0.0 {
                    Agent::NetSampled { net, temperature }
                } else {
                    Agent::Net(net)
                })
            }
            "netpimc" => {
                let mut c = PimcSpec::new(32, 4);
                let mut path = None;
                let mut net_rollouts = false;
                let mut leaf_value = false;
                let mut depth: Option<usize> = None;
                options(opts, |k, v| {
                    if c.option(k, v)? {
                        return Ok(());
                    }
                    match (k, v) {
                        ("path", _) => path = Some(v.to_string()),
                        ("rollout", "net") => net_rollouts = true,
                        ("rollout", "fast") => net_rollouts = false,
                        ("leaf", "value") => leaf_value = true,
                        ("leaf", "rollout") => leaf_value = false,
                        ("depth", _) => {
                            depth = Some(
                                v.parse()
                                    .map_err(|_| format!("bad number {v:?} for depth"))?,
                            )
                        }
                        _ => return Err(format!("unknown netpimc option {k}={v}")),
                    }
                    Ok(())
                })?;
                if depth.is_some() && !leaf_value {
                    return Err("depth= needs leaf=value".to_string());
                }
                let (config, sampler) = c.finish()?;
                let net = load_net(path)?;
                let leaf = if leaf_value {
                    Some(LeafValue::new(
                        Arc::clone(&net.0),
                        depth.unwrap_or(DEFAULT_LEAF_DEPTH),
                    )?)
                } else {
                    None
                };
                Ok(Agent::NetPimc {
                    net,
                    config,
                    net_rollouts,
                    sampler,
                    leaf,
                })
            }
            "netsearch" => {
                let d = SearchSettings::default();
                let mut c = PimcSpec::new(d.samples, d.candidates);
                c.config.z = d.z;
                let mut path = None;
                let mut rollout = RolloutKind::Fast;
                let mut leaf_value = false;
                let mut depth: Option<usize> = None;
                let mut threads = d.threads;
                options(opts, |k, v| {
                    if c.option(k, v)? {
                        return Ok(());
                    }
                    let num = || {
                        v.parse::<usize>()
                            .map_err(|_| format!("bad number {v:?} for {k}"))
                    };
                    match (k, v) {
                        ("path", _) => path = Some(v.to_string()),
                        ("rollout", "net") => rollout = RolloutKind::Net,
                        ("rollout", "fast") => rollout = RolloutKind::Fast,
                        ("leaf", "value") => leaf_value = true,
                        ("leaf", "rollout" | "full") => leaf_value = false,
                        ("depth", _) => depth = Some(num()?),
                        ("threads", _) => threads = num()?,
                        _ => return Err(format!("unknown netsearch option {k}={v}")),
                    }
                    Ok(())
                })?;
                if depth.is_some() && !leaf_value {
                    return Err("depth= needs leaf=value".to_string());
                }
                let (config, belief) = c.finish()?;
                let net = load_net(path)?;
                let settings = SearchSettings {
                    candidates: config.candidates,
                    samples: config.samples,
                    rollout,
                    leaf_depth: leaf_value.then(|| depth.unwrap_or(DEFAULT_LEAF_DEPTH)),
                    belief,
                    threads,
                    seed: config.seed,
                    time_limit: config.time_limit,
                    z: config.z,
                    stop: None,
                };
                Ok(Agent::NetSearch(NetSearch::new(net.0, settings)?))
            }
            "evrule" => {
                let (mut path, mut ev, mut margin) = (None, None, 2.0f64);
                options(opts, |k, v| {
                    match k {
                        "path" => path = Some(v.to_string()),
                        "ev" => ev = Some(v.to_string()),
                        "margin" => {
                            margin = v
                                .parse()
                                .map_err(|_| format!("bad margin {v:?} (a number >= 0)"))?
                        }
                        _ => return Err(format!("unknown evrule option {k:?}")),
                    }
                    Ok(())
                })?;
                let net = load_net(path)?;
                let ev = EvNet::load(ev.ok_or("the evrule agent needs ev=...")?)?;
                Ok(Agent::EvRule(EvRule::new(net.0, Arc::new(ev), margin)?))
            }
            "ev" => {
                let mut config = EvConfig::default();
                let mut belief: Option<String> = None;
                options(opts, |k, v| {
                    if k == "belief" {
                        belief = Some(v.to_string());
                        Ok(())
                    } else {
                        config.set(k, v)
                    }
                })?;
                let belief: Arc<dyn Belief> = match belief {
                    Some(path) => load_belief(&path)?,
                    None => Arc::new(HeuristicBelief),
                };
                Ok(Agent::Bot(Bot::Ev(EvBot::new(config, belief))))
            }
            "race" => {
                let mut pairs = Vec::new();
                options(opts, |k, v| {
                    pairs.push((k.to_string(), v.to_string()));
                    Ok(())
                })?;
                let pairs: Vec<(&str, &str)> = pairs
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_str()))
                    .collect();
                Ok(Agent::Bot(Bot::Race(crate::race::parse_spec(&pairs)?)))
            }
            // Plan Task 20: a three-stage bot reading its danger from a belief
            // model (`stage-fold:belief=...`, `stage-fold-learned:belief=...`,
            // `stage-ev:belief=...`; plan Task 24 `stage-safe:t=1,belief=...`).
            _ if name.starts_with("stage") && !opts.is_empty() => {
                let Some(Bot::Stage(bot)) = Bot::by_name(name) else {
                    return Err(format!("unknown agent {name:?}"));
                };
                let mut belief = None;
                let mut bot = bot;
                options(opts, |k, v| match k {
                    "belief" => {
                        belief = Some(v.to_string());
                        Ok(())
                    }
                    // Plan Task 24: `stage-safe:t=1` or `t=5`.
                    "t" if bot.safe > 0 => {
                        let t: u8 = v.parse().map_err(|_| format!("{name}: t={v:?}"))?;
                        crate::stage::safe_threshold(t)
                            .ok_or(format!("{name}: t is 1 or 5, not {v:?}"))?;
                        bot = bot.with_safe(t);
                        Ok(())
                    }
                    _ => Err(format!("unknown {name} option {k:?}")),
                })?;
                let path = belief.ok_or(format!("{name} needs belief=..."))?;
                if !std::path::Path::new(&path).exists() {
                    return Err(format!("belief model {path:?} not found"));
                }
                let model = Arc::new(BeliefModel::load(&path)?);
                Ok(Agent::Bot(Bot::Stage(bot.with_reading(Some(model)))))
            }
            "defensive" if !opts.is_empty() => {
                let mut belief = None;
                options(opts, |k, v| match k {
                    "belief" => {
                        belief = Some(v.to_string());
                        Ok(())
                    }
                    _ => Err(format!("unknown defensive option {k:?}")),
                })?;
                let belief = load_belief(&belief.ok_or("defensive takes only belief=...")?)?;
                Ok(Agent::Bot(Bot::Value(Value::defensive_with(belief))))
            }
            _ if opts.is_empty() => Bot::by_name(name)
                .map(Agent::Bot)
                .ok_or_else(|| format!("unknown agent {name:?}")),
            _ => Err(format!("{name} takes no options")),
        }
    }
}

impl Agent {
    /// For a search agent, the search's analysis of the decision in `state` and
    /// the `z` its [`Analysis::choose`] uses; `None` for bots and bare networks,
    /// and for `netpimc` when a win is legal (it declares it without searching).
    /// Draws the search seed from `rng` exactly as [`Policy::choose`] does, so
    /// `analysis.choose(z)` is the move `choose` would play (plan Task 13's
    /// labeller reads the per-candidate numbers from here).
    ///
    /// # Panics
    /// Panics if the hand is over.
    pub fn search<R: Rng + ?Sized>(
        &self,
        state: &State,
        legal: &[Action],
        rng: &mut R,
    ) -> Option<(Analysis, f64)> {
        let seeded = |c: &PimcConfig, rng: &mut R| PimcConfig {
            seed: rng.gen(),
            ..c.clone()
        };
        match self {
            Agent::Bot(_) | Agent::Net(_) | Agent::NetSampled { .. } | Agent::EvRule(_) => None,
            Agent::Pimc(c) => {
                let config = seeded(c, rng);
                Some((pimc(state, &config), config.z))
            }
            Agent::PimcSampled { config, sampler } => {
                let config = seeded(config, rng);
                Some((pimc_sampled(state, &config, sampler), config.z))
            }
            Agent::PimcAnchored {
                config,
                sampler,
                anchor,
                rollout,
            } => {
                let config = seeded(config, rng);
                let a = pimc_anchored(state, &config, sampler, anchor, rollout);
                Some((a, config.z))
            }
            Agent::NetPimc {
                net,
                config,
                net_rollouts,
                sampler,
                leaf,
            } => {
                if legal
                    .iter()
                    .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
                {
                    return None;
                }
                let config = seeded(config, rng);
                let candidates = top_actions(&net.0, state, config.candidates.max(1));
                let baseline = candidates[0];
                let leaf = leaf.as_ref();
                let a = if *net_rollouts {
                    pimc_with_leaf(state, &config, sampler, candidates, baseline, net, leaf)
                } else {
                    pimc_with_leaf(
                        state,
                        &config,
                        sampler,
                        candidates,
                        baseline,
                        &Rollout::for_seat(state.current_player().expect("to act")),
                        leaf,
                    )
                };
                Some((a, config.z))
            }
            Agent::NetSearch(s) => {
                if legal
                    .iter()
                    .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
                {
                    return None;
                }
                let a = s.with_seed(rng.gen()).analyse(state, &[]);
                Some((a.to_analysis(), s.settings().z))
            }
        }
    }
}

impl Policy<State> for Agent {
    fn choose<R: Rng + ?Sized>(&self, state: &State, legal: &[Action], rng: &mut R) -> Action {
        if legal.len() == 1 {
            return legal[0];
        }
        match self {
            Agent::Bot(b) => b.choose(state, legal, rng),
            Agent::Net(n) => n.choose(state, legal, rng),
            Agent::NetSampled { net, temperature } => NetAtTemperature {
                net: Arc::clone(&net.0),
                temperature: *temperature,
            }
            .choose(state, legal, rng),
            Agent::NetSearch(s) => s.choose_with_seed(state, legal, rng.gen()),
            Agent::EvRule(r) => r.choose(state, legal, rng),
            Agent::NetPimc { .. } => {
                if let Some(&w) = legal
                    .iter()
                    .find(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
                {
                    return w;
                }
                let (a, z) = self.search(state, legal, rng).expect("a search agent");
                a.choose(z)
            }
            _ => {
                let (a, z) = self.search(state, legal, rng).expect("a search agent");
                a.choose(z)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    #[test]
    fn net_temperature_option_parses_and_samples_legal_moves() {
        assert!(Agent::parse("net:path=no/such/file.mjnn").is_err());
        assert!(Agent::parse("net:temperature=1").is_err(), "needs path=");
        let model = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../runs/luckless48/final.mjnn"
        );
        if !std::path::Path::new(model).exists() {
            eprintln!("skipped: {model} not built in this checkout");
            return;
        }
        assert!(Agent::parse(&format!("net:path={model},temperature=-1")).is_err());
        assert!(Agent::parse(&format!("net:path={model},temperature=x")).is_err());
        assert!(matches!(
            Agent::parse(&format!("net:path={model},temperature=0")),
            Ok(Agent::Net(_))
        ));
        let hot = Agent::parse(&format!("net:path={model},temperature=2")).expect("parses");
        assert!(matches!(hot, Agent::NetSampled { temperature, .. } if temperature == 2.0));
        let cold = Agent::parse(&format!("net:path={model},temperature=0.001")).expect("parses");
        let greedy = Agent::parse(&format!("net:path={model}")).expect("parses");
        let rules = mahjong_hk::RuleSet::default();
        let mut legal = Vec::new();
        let mut differs = 0;
        for seed in 0..6u64 {
            let mut s = State::new_deal(rules, &mut SmallRng::seed_from_u64(seed));
            let mut moves = 0;
            while s.current_player().is_some() {
                s.legal_actions(&mut legal);
                // Same seed, same move; a legal move; the cold sample is the top move.
                let a = hot.choose(
                    &s,
                    &legal,
                    &mut SmallRng::seed_from_u64(seed * 1000 + moves),
                );
                let b = hot.choose(
                    &s,
                    &legal,
                    &mut SmallRng::seed_from_u64(seed * 1000 + moves),
                );
                assert_eq!(a, b);
                assert!(legal.contains(&a));
                let mut r = SmallRng::seed_from_u64(moves);
                let g = greedy.choose(&s, &legal, &mut r);
                assert_eq!(cold.choose(&s, &legal, &mut r), g);
                if a != g {
                    differs += 1;
                }
                s.apply(a);
                moves += 1;
            }
        }
        assert!(differs > 0, "temperature 2 never left the top move");
    }

    #[test]
    fn pimc_belief_options_parse_in_either_order() {
        assert!(matches!(
            Agent::parse("pimc:samples=8"),
            Ok(Agent::Pimc(PimcConfig { samples: 8, .. }))
        ));
        assert!(Agent::parse("pimc:weights=1").is_err());
        assert!(Agent::parse("pimc:belief=no/such/file.mjnn").is_err());
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/belief.mjnn");
        if !std::path::Path::new(model).exists() {
            return;
        }
        for (spec, want) in [
            (format!("pimc:weights=0,belief={model}"), false),
            (format!("pimc:belief={model}"), true),
            (format!("pimc:samples=64,belief={model},weights=1"), true),
        ] {
            match Agent::parse(&spec) {
                Ok(Agent::PimcSampled { sampler, .. }) => {
                    assert_eq!(sampler.weighted(), want, "{spec}")
                }
                other => panic!("{spec}: {other:?}"),
            }
        }
        assert!(Agent::parse(&format!("pimc:belief={model},weights=2")).is_err());
    }

    #[test]
    fn netsearch_options_fill_the_settings_struct() {
        use mahjong_hk::RuleSet;
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;
        let path = std::env::temp_dir().join(format!("netsearch-{}.mjnn", std::process::id()));
        std::fs::write(&path, crate::netsearch::test_net_bytes(true)).unwrap();
        let p = path.display();
        let spec = format!(
            "netsearch:path={p},candidates=2,samples=5,rollout=net,leaf=value,depth=7,threads=1,seed=9,ms=250,z=1.5"
        );
        match Agent::parse(&spec) {
            Ok(Agent::NetSearch(s)) => {
                let c = s.settings();
                assert_eq!((c.candidates, c.samples, c.threads, c.seed), (2, 5, 1, 9));
                assert_eq!(c.rollout, RolloutKind::Net);
                assert_eq!(c.leaf_depth, Some(7));
                assert_eq!(c.time_limit, Some(Duration::from_millis(250)));
                assert_eq!(c.z, 1.5);
                assert!(!c.belief.weighted());
            }
            other => panic!("{spec}: {other:?}"),
        }
        match Agent::parse(&format!("netsearch:path={p}")) {
            Ok(Agent::NetSearch(s)) => {
                let (c, d) = (s.settings(), SearchSettings::default());
                assert_eq!(
                    (c.candidates, c.samples, c.z),
                    (d.candidates, d.samples, d.z)
                );
                assert_eq!((c.leaf_depth, c.threads), (None, 0));
            }
            other => panic!("{other:?}"),
        }
        assert!(Agent::parse(&format!("netsearch:path={p},depth=4")).is_err());
        assert!(Agent::parse(&format!("netsearch:path={p},rollout=ev")).is_err());
        assert!(Agent::parse("netsearch:samples=4").is_err());
        // As an agent: search() and choose() agree on the move.
        let agent = Agent::parse(&format!("netsearch:path={p},samples=6,threads=1")).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let mut searched = 0;
        while !s.is_terminal() && searched < 6 {
            let legal = s.legal_actions_vec();
            let a = agent.choose(&s, &legal, &mut ChaCha8Rng::seed_from_u64(1));
            if let Some((an, z)) = agent.search(&s, &legal, &mut ChaCha8Rng::seed_from_u64(1)) {
                if legal.len() > 1 {
                    assert_eq!(an.choose(z), a);
                    searched += 1;
                }
            }
            s.apply(a);
        }
        let _ = std::fs::remove_file(&path);
        assert!(searched > 0);
    }

    #[test]
    fn pimc_anchor_and_rollout_options() {
        // The defaults keep the plain agents (and so their play).
        assert!(matches!(
            Agent::parse("pimc:samples=8,anchor=value,rollout=fast"),
            Ok(Agent::Pimc(_))
        ));
        assert!(Agent::parse("pimc:anchor=net").is_err());
        assert!(Agent::parse("pimc:rollout=net").is_err());
        assert!(Agent::parse("pimc:ev_floor=none").is_err());
        assert!(Agent::parse("pimc:anchor=ev,ev_floor=max").is_err());
        assert!(Agent::parse("pimc:anchor=ev,ev_nope=1").is_err());
        // netpimc keeps its own rollout= values.
        assert!(Agent::parse("netpimc:rollout=ev").is_err());
        let ev_of = |b: &Bot| match b {
            Bot::Ev(e) => Some(e.config.clone()),
            _ => None,
        };
        match Agent::parse("pimc:anchor=ev,samples=8") {
            Ok(Agent::PimcAnchored {
                anchor, rollout, ..
            }) => {
                let c = ev_of(&anchor).expect("ev anchor");
                assert!(!c.pay_floor, "floor=none by default");
                assert!(format!("{rollout:?}").contains("Fast"));
            }
            other => panic!("{other:?}"),
        }
        match Agent::parse("pimc:rollout=ev,ev_floor=target,ev_horizon=6") {
            Ok(Agent::PimcAnchored {
                anchor, rollout, ..
            }) => {
                assert!(matches!(*anchor, Bot::Value(_)));
                assert!(format!("{rollout:?}").contains("horizon: 6"));
                assert!(format!("{rollout:?}").contains("pay_floor: true"));
            }
            other => panic!("{other:?}"),
        }
        let model = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/belief.mjnn");
        if !std::path::Path::new(model).exists() {
            return;
        }
        let spec = format!("pimc:samples=64,candidates=4,belief={model},anchor=ev,rollout=ev");
        match Agent::parse(&spec) {
            Ok(Agent::PimcAnchored {
                sampler, anchor, ..
            }) => {
                assert!(sampler.weighted());
                assert!(format!("{anchor:?}").contains("BeliefModel"));
            }
            other => panic!("{spec}: {other:?}"),
        }
    }
}
