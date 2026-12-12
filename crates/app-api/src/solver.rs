//! Thin wrappers over the engine's PIMC solver, for hints, the expert bot, the
//! review and drill grading. Every search runs on one thread (the app runs in
//! WebAssembly, where no thread pool exists) and within a wall-clock budget.
//!
//! Grade thresholds live here too (`grade_for`), so hint, review and grade
//! agree on what a "mistake" is.
//!
//! With a network (`set_net`) the expert, hint, review and grade run the
//! network search (plan 2026-11-16 Task 46); its settings, the levels and the
//! grade lines come from `engine-settings.json`. Without one, the PIMC solver
//! below plays and grades as before.

use mahjong_games::Game;
use mahjong_hk::{Action, State};
use mahjong_search::pimc::pimc_with_sampler;
use mahjong_search::world::{default_tilt, WorldSampler, BELIEF_DRAWS};
use mahjong_search::{
    shortlist, Analysis, BeliefModel, Mlp, NetSearch, PimcConfig, Rollout, RolloutKind,
    SearchSettings,
};
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// Determinizations of a hint when the budget allows (the lab UI's default).
pub const HINT_SAMPLES: usize = 400;
/// Discards the hint shortlists (special actions are always included).
pub const HINT_CANDIDATES: usize = 6;
/// Determinizations per reviewed decision when the budget allows (as the lab UI).
pub const REVIEW_SAMPLES: usize = 300;
pub const REVIEW_CANDIDATES: usize = 8;
/// The expert bot: the lab UI's hard level (`pimc:samples=96,candidates=4`).
pub const EXPERT_SAMPLES: usize = 96;
pub const EXPERT_CANDIDATES: usize = 4;
/// How many standard errors the expert bot needs before it leaves the heuristic
/// baseline ([`Analysis::choose`]).
pub const EXPERT_Z: f64 = 2.0;

/// The teacher's settings when a belief model is set (`pimc:samples=64,candidates=4,
/// belief=models/belief.mjnn,weights=1`): the expert bot uses these.
pub const TEACHER_SAMPLES: usize = 64;
pub const TEACHER_CANDIDATES: usize = 4;

/// The teacher's world sampler: the belief model with importance weights.
pub fn teacher_sampler(model: &Arc<BeliefModel>) -> WorldSampler {
    WorldSampler::Belief {
        model: Arc::clone(model),
        weights: true,
        draws: BELIEF_DRAWS,
        tilt: default_tilt(true),
    }
}

/// The share of `budget_ms` handed to the search. PIMC checks the clock only
/// between batches of samples, so the rest covers the last batch and the study
/// extras; the contract allows `budget + 20%`.
const BUDGET_SHARE: f64 = 0.8;

/// The time limit to give PIMC for a call budget (`None` when `budget_ms == 0`).
pub fn search_budget(budget_ms: u32) -> Option<Duration> {
    (budget_ms > 0).then(|| Duration::from_millis((f64::from(budget_ms) * BUDGET_SHARE) as u64))
}

/// Runs `f` with rayon limited to one thread. Natively this is a one-thread pool
/// built once; in the browser rayon's global pool already runs on the calling
/// thread (rayon-core falls back when threads cannot be spawned).
#[cfg(not(target_arch = "wasm32"))]
pub fn single_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    use std::sync::OnceLock;
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a one-thread pool")
    });
    pool.install(f)
}

#[cfg(target_arch = "wasm32")]
pub fn single_thread<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    f()
}

/// PIMC for the player to move: the engine's shortlist (every special action,
/// the best `candidates` discards and the heuristic baseline) plus `extra`
/// (the move actually played, and in a grade against the network the network's
/// move, so they are scored on the same samples),
/// up to `samples` determinizations within `time_limit`. With `belief` the
/// determinizations come from the belief model, else from best-of-K.
pub fn analysis(
    state: &State,
    samples: usize,
    candidates: usize,
    time_limit: Option<Duration>,
    seed: u64,
    extra: &[Action],
    belief: Option<&Arc<BeliefModel>>,
) -> Analysis {
    let seat = state.current_player().expect("the hand is not over");
    let (mut list, baseline) = shortlist(state, candidates.max(1));
    for &a in extra {
        if !list.contains(&a) {
            list.push(a);
        }
    }
    let config = PimcConfig {
        samples,
        candidates,
        time_limit,
        seed,
        z: EXPERT_Z,
    };
    let sampler = belief.map_or(WorldSampler::BestOfK, teacher_sampler);
    single_thread(|| {
        pimc_with_sampler(
            state,
            &config,
            &sampler,
            list,
            baseline,
            &Rollout::for_seat(seat),
        )
    })
}

// -- the engine settings (`engine-settings.json`) ------------------------------

/// What a bot level plays (`engine-settings.json`, `levels`).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum LevelKind {
    /// A uniformly random legal move.
    Random,
    /// A rule-based engine bot by name (`Bot::by_name`).
    Bot { bot: String },
    /// The `set_net` network's move, sampled at `temperature` (0: its top move);
    /// without `set_net`, the rule-based bot `without_net` if named (else `error.no_net`).
    Net {
        temperature: f64,
        #[serde(default)]
        without_net: Option<String>,
    },
    /// A network search from `searches`; without `set_net`, the old PIMC expert.
    Search { search: String },
}

/// One network search (`engine-settings.json`, `searches`): Task 39's names
/// read `k<candidates>-n<samples>-<rollout>-<full | d<leaf_depth>>`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchSpec {
    pub candidates: usize,
    pub samples: usize,
    /// `fast` or `net`.
    pub rollout: String,
    /// `None` plays every rollout to the end of the hand.
    pub leaf_depth: Option<usize>,
    pub z: f64,
}

/// The trivial rule: a decision is `flat` when every scored move's loss against
/// the best is under `flat_loss` points, or within `flat_z` standard errors of 0.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrivialRule {
    pub flat_loss: f64,
    pub flat_z: f64,
}

/// Everything in `engine-settings.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct EngineSettings {
    pub levels: HashMap<String, LevelKind>,
    /// `expert` plays the `expert` level only (Task 46e). `steady` names the best
    /// move of hint, review and grade and gives every expected-points number the
    /// app shows (the owner, 2026-12-07: "any EV related task must use steady").
    pub searches: HashMap<String, SearchSpec>,
    /// Grade words in expected points lost, mildest first: a move losing less
    /// than a line's value gets its word.
    pub grade_lines: Vec<(String, f64)>,
    /// The word for a loss at or past the last line.
    pub worst_grade: String,
    pub trivial: TrivialRule,
}

/// The settings compiled into the engine, parsed once.
pub fn engine_settings() -> &'static EngineSettings {
    static SETTINGS: OnceLock<EngineSettings> = OnceLock::new();
    SETTINGS.get_or_init(|| {
        serde_json::from_str(include_str!("../engine-settings.json"))
            .expect("engine-settings.json parses (checked by the tests)")
    })
}

/// A named search of the settings.
pub fn search_spec(name: &str) -> &'static SearchSpec {
    engine_settings()
        .searches
        .get(name)
        .unwrap_or_else(|| panic!("engine-settings.json has no search {name:?}"))
}

/// The grade of a move that loses `loss` expected points against the best move.
/// Only the best move is `best`; another move at no loss gets the mildest word.
pub fn grade_for(is_best: bool, loss: f64) -> &'static str {
    if is_best {
        return "best";
    }
    let s = engine_settings();
    for (grade, limit) in &s.grade_lines {
        if loss < *limit {
            return grade;
        }
    }
    &s.worst_grade
}

/// `"forced"` (one legal move), `"flat"` (no scored move loses resolvably more
/// than the trivial rule's points against the best) or `None`. `losses` gives
/// each other scored move's (loss, standard error) against the best move.
pub fn trivial_kind(legal_count: usize, losses: &[(f64, f64)]) -> Option<&'static str> {
    if legal_count <= 1 {
        return Some("forced");
    }
    let rule = &engine_settings().trivial;
    losses
        .iter()
        .all(|&(loss, se)| loss < rule.flat_loss || loss <= rule.flat_z * se)
        .then_some("flat")
}

// -- the network search: expert and steady --------------------------------------

/// [`SearchSettings`] for a named search on one thread.
fn settings(
    spec: &SearchSpec,
    belief: Option<&Arc<BeliefModel>>,
    seed: u64,
    time_limit: Option<Duration>,
    stop: Option<&Arc<AtomicBool>>,
) -> SearchSettings {
    SearchSettings {
        candidates: spec.candidates,
        samples: spec.samples,
        rollout: if spec.rollout == "net" {
            RolloutKind::Net
        } else {
            RolloutKind::Fast
        },
        leaf_depth: spec.leaf_depth,
        belief: belief.map_or(WorldSampler::BestOfK, |m| {
            WorldSampler::belief(Arc::clone(m), true)
        }),
        threads: 1,
        seed,
        time_limit,
        z: spec.z,
        stop: stop.cloned(),
    }
}

/// The `expert` level's move with the network: a search `spec`, `budget`
/// capping its time.
pub fn expert_move(
    net: &Arc<Mlp>,
    spec: &SearchSpec,
    belief: Option<&Arc<BeliefModel>>,
    state: &State,
    legal: &[Action],
    seed: u64,
    time_limit: Option<Duration>,
) -> Action {
    search(net, spec, belief, seed, time_limit, None).choose_with_seed(state, legal, seed)
}

/// A network search for `spec`. A network without a value head plays every
/// rollout to the end instead of stopping at the leaf.
fn search(
    net: &Arc<Mlp>,
    spec: &SearchSpec,
    belief: Option<&Arc<BeliefModel>>,
    seed: u64,
    time_limit: Option<Duration>,
    stop: Option<&Arc<AtomicBool>>,
) -> NetSearch {
    NetSearch::new(
        Arc::clone(net),
        SearchSettings {
            leaf_depth: spec.leaf_depth.filter(|_| net.output("value").is_some()),
            ..settings(spec, belief, seed, time_limit, stop)
        },
    )
    .expect("set_net accepts policy networks only")
}

/// What hint, review and grade read with the network: the `steady` search's
/// scored moves, highest mean first. The steady search both names the best move
/// and gives every number (the owner, 2026-12-07: "any EV related task must use
/// steady"), so the best move is the one the grade lines were measured against
/// (`docs/study-results/grading-template.md` §5.3). The `expert` search plays
/// the expert level only. `extra` moves are always scored: a played move
/// outside the search's candidates is forced in, so it still gets a price.
pub struct Ranked {
    pub analysis: Analysis,
    /// The search played all its samples (not stopped by time or `cancel`).
    pub complete: bool,
}

/// Ranks the moves of the player to act (see [`Ranked`]). A search with a
/// `leaf_depth` needs a value head; without one it plays to the end of the hand.
pub fn ranked(
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    state: &State,
    seed: u64,
    time_limit: Option<Duration>,
    extra: &[Action],
    stop: &Arc<AtomicBool>,
) -> Ranked {
    ranked_with(
        search_spec("steady"),
        net,
        belief,
        state,
        seed,
        time_limit,
        extra,
        stop,
    )
}

/// [`ranked`] with another search `spec` (the EV accuracy study scores the
/// `expert` search and value-head searches the same way).
#[allow(clippy::too_many_arguments)]
pub fn ranked_with(
    spec: &SearchSpec,
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    state: &State,
    seed: u64,
    time_limit: Option<Duration>,
    extra: &[Action],
    stop: &Arc<AtomicBool>,
) -> Ranked {
    let scored =
        search(net, spec, belief, seed ^ 0x5EED, time_limit, Some(stop)).analyse(state, extra);
    let mut analysis = scored.to_analysis();
    // A stable sort: equal means keep the network's order, as the lines' labels did.
    analysis.moves.sort_by(|a, b| b.mean.total_cmp(&a.mean));
    Ranked {
        analysis,
        complete: scored.samples >= spec.samples,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grades_follow_the_thresholds() {
        assert_eq!(grade_for(true, 5.0), "best");
        assert_eq!(grade_for(false, 0.0), "great");
        // The owner, 2026-12-06, after the swap to the steady picker: option (e),
        // 0.5 / 2 / 6 / 9 points (grading-template.md §5.3). A line's own value
        // takes the next word.
        assert_eq!(grade_for(false, 0.3), "great");
        assert_eq!(grade_for(false, 0.5), "good");
        assert_eq!(grade_for(false, 1.5), "good");
        assert_eq!(grade_for(false, 2.0), "inaccuracy");
        assert_eq!(grade_for(false, 4.0), "inaccuracy");
        assert_eq!(grade_for(false, 5.9), "inaccuracy");
        assert_eq!(grade_for(false, 6.0), "mistake");
        assert_eq!(grade_for(false, 8.5), "mistake");
        assert_eq!(grade_for(false, 9.0), "blunder");
        assert_eq!(grade_for(false, 12.0), "blunder");
    }

    #[test]
    fn budget_leaves_slack() {
        assert_eq!(search_budget(0), None);
        assert_eq!(search_budget(1000), Some(Duration::from_millis(800)));
    }

    #[test]
    fn the_settings_file_names_every_level_and_search() {
        let s = engine_settings();
        for level in crate::BOT_LEVELS.iter().filter(|l| **l != "selfplay") {
            let kind = s
                .levels
                .get(*level)
                .unwrap_or_else(|| panic!("no level {level}"));
            match kind {
                LevelKind::Bot { bot } => assert!(mahjong_search::Bot::by_name(bot).is_some()),
                LevelKind::Search { search } => {
                    search_spec(search);
                }
                LevelKind::Net {
                    temperature,
                    without_net,
                } => {
                    assert!(*temperature >= 0.0);
                    if let Some(bot) = without_net {
                        assert!(mahjong_search::Bot::by_name(bot).is_some());
                    }
                }
                LevelKind::Random => {}
            }
        }
        assert_eq!(s.levels.len(), crate::BOT_LEVELS.len() - 1);
        assert_eq!(s.searches.len(), 2, "only expert and steady run");
        for name in ["expert", "steady"] {
            let spec = search_spec(name);
            assert!(spec.candidates >= 1 && spec.samples >= 1);
            assert!(matches!(spec.rollout.as_str(), "fast" | "net"));
        }
        // Task 46e: `k2-n64-fast-full` plays the expert level.
        let expert = search_spec("expert");
        assert_eq!((expert.candidates, expert.samples), (2, 64));
        assert_eq!((expert.rollout.as_str(), expert.leaf_depth), ("fast", None));
        // The owner, 2026-12-07: "any EV related task must use steady": `k3-n64-fast-d4`.
        let steady = search_spec("steady");
        assert_eq!((steady.candidates, steady.samples), (3, 64));
        assert_eq!(
            (steady.rollout.as_str(), steady.leaf_depth),
            ("fast", Some(4))
        );
        let lines: Vec<f64> = s.grade_lines.iter().map(|l| l.1).collect();
        assert!(lines.windows(2).all(|w| w[0] < w[1]) && lines[0] > 0.0);
    }

    #[test]
    fn trivial_is_forced_flat_or_none() {
        assert_eq!(trivial_kind(1, &[]), Some("forced"));
        // Every loss small, or within noise: flat.
        assert_eq!(trivial_kind(3, &[(0.1, 0.0), (1.5, 1.0)]), Some("flat"));
        // One move loses clearly: not trivial.
        assert_eq!(trivial_kind(3, &[(0.1, 0.0), (3.0, 1.0)]), None);
    }
}
