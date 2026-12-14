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
    shortlist, Analysis, BeliefModel, Mlp, NetAnalysis, NetSearch, PimcConfig, Rollout,
    RolloutKind, SearchSettings,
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

/// One review reference (`engine-settings.json`, `reviews`; plan 2026-11-16 Task 51):
/// the network's liking, a short look-ahead and play-outs to the end in one sum.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewSpec {
    /// The network's top moves scored (plus the caller's `extra` moves).
    pub candidates: usize,
    /// Who plays the play-outs: `fast` or `net`.
    pub rollout: String,
    /// Discards before the look-ahead reads the value head.
    pub leaf_depth: usize,
    /// Layouts of the look-ahead reading; 0 skips it (no value read).
    pub d4_layouts: usize,
    /// Layouts of the play-outs to the end of the hand.
    pub full_layouts: usize,
    /// Multiplier of ln(liking(m) / liking(f)).
    pub liking: f64,
    /// Multiplier of the look-ahead reading's difference.
    pub d4: f64,
    /// Multiplier of the play-outs' difference.
    pub full: f64,
    /// The multipliers when a stop comes after the look-ahead and before the
    /// play-outs to the end finish (needed when `d4_layouts > 0`).
    pub if_stopped: Option<StoppedMultipliers>,
    /// Cut each move's EV off at the network's first choice's, so no move shows
    /// above it (Task 55; review-exact.md: a reading's lead over the first choice
    /// fitted a multiplier of zero or less). Applies to the stopped answer too;
    /// `false` gives the uncut sum for studies.
    pub cap_first_choice: bool,
}

/// [`ReviewSpec::if_stopped`].
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoppedMultipliers {
    pub liking: f64,
    pub d4: f64,
}

/// Everything in `engine-settings.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct EngineSettings {
    pub levels: HashMap<String, LevelKind>,
    /// `expert` plays the `expert` level only (Task 46e). `steady` names the best
    /// move of hint, review and grade and gives every expected-points number the
    /// app shows (the owner, 2026-12-07: "any EV related task must use steady").
    pub searches: HashMap<String, SearchSpec>,
    /// References for the review beside `steady` (Task 51); nothing reads them yet.
    pub reviews: HashMap<String, ReviewSpec>,
    /// The percentage of a move losing `loss` points: `100 x exp(-loss / accuracy_scale)`.
    pub accuracy_scale: f64,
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

// -- the review reference beside steady (Task 51) ---------------------------------

/// A named review reference of the settings.
pub fn review_spec(name: &str) -> &'static ReviewSpec {
    engine_settings()
        .reviews
        .get(name)
        .unwrap_or_else(|| panic!("engine-settings.json has no review {name:?}"))
}

/// The liking's floor before its logarithm (as the study's scorer floors it).
const LIKING_FLOOR: f64 = 1e-6;

/// One move of a [`Reviewed`] decision.
#[derive(Clone, Debug)]
pub struct ReviewMove {
    pub action: Action,
    /// The network's probability of the move among the legal moves.
    pub liking: f64,
    /// The look-ahead reading's mean points (`None` when the reference has none).
    pub d4: Option<f64>,
    /// The play-outs to the end's mean points (`None` when not run to the end).
    pub full: Option<f64>,
    /// The review's EV less that of the network's first choice, in points.
    pub ev: f64,
    /// Points lost against the best-EV move (0 for it).
    pub loss: f64,
    /// `100 x exp(-loss / accuracy_scale)`; 100 for the best move.
    pub percent: f64,
    /// The grade word from the grade lines (`best` for the best move).
    pub grade: &'static str,
}

/// What a review reference says of one decision: every scored move, best EV first.
/// No error bar: the sum's parts come from different layouts.
#[derive(Clone, Debug)]
pub struct Reviewed {
    pub moves: Vec<ReviewMove>,
    /// The network's first choice (EV 0 by construction).
    pub network: Action,
    /// Layouts each reading played (0 when not run).
    pub d4_layouts: usize,
    pub full_layouts: usize,
    /// Every reading the reference names played all its layouts.
    pub complete: bool,
}

impl Reviewed {
    /// The best-EV move.
    pub fn best(&self) -> &ReviewMove {
        &self.moves[0]
    }

    /// The scores of `action`, if it was scored.
    pub fn get(&self, action: Action) -> Option<&ReviewMove> {
        self.moves.iter().find(|m| m.action == action)
    }
}

/// Reviews the decision of the player to act with the reference `name` of the
/// settings (`review` or `review-no-value`), beside [`ranked`] and used by no caller
/// yet (plan 2026-11-16 Task 51). The network's top `candidates` moves and every
/// legal move of `extra` are scored. Readings: the look-ahead is the steady
/// search's own (its layouts, its fast bots, the value head after `leaf_depth`
/// discards: the same numbers as [`ranked`] for the same seed and layouts); the
/// play-outs to the end use the same sampler and generators on `full_layouts`
/// layouts. A move's EV less the network's first choice f's is
/// `liking x ln(p(m) / p(f)) + d4 x (d4(m) - d4(f)) + full x (full(m) - full(f))`,
/// cut off at 0 (f's) when the reference sets `cap_first_choice` (Task 55).
/// `stop` (or `time_limit`) ending the play-outs to the end early leaves the
/// liking and the look-ahead with the `if_stopped` multipliers; a reference
/// without the look-ahead then uses the play-outs it has. Errors when the
/// look-ahead needs a value head the network lacks.
#[allow(clippy::too_many_arguments)]
pub fn review(
    name: &str,
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    state: &State,
    seed: u64,
    time_limit: Option<Duration>,
    extra: &[Action],
    stop: &Arc<AtomicBool>,
) -> Result<Reviewed, String> {
    review_with(
        review_spec(name),
        net,
        belief,
        state,
        seed,
        time_limit,
        extra,
        stop,
    )
}

/// [`review`] with another reference `spec` (tests and studies use fewer layouts).
#[allow(clippy::too_many_arguments)]
pub fn review_with(
    spec: &ReviewSpec,
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    state: &State,
    seed: u64,
    time_limit: Option<Duration>,
    extra: &[Action],
    stop: &Arc<AtomicBool>,
) -> Result<Reviewed, String> {
    let run = |s: &SearchSpec, limit: Option<Duration>| {
        // The seed as `ranked_with` hands it on, so the look-ahead is steady's own.
        search(net, s, belief, seed ^ 0x5EED, limit, Some(stop)).analyse(state, extra)
    };
    let d4 = if spec.d4_layouts > 0 {
        check_value_head(net)?;
        Some(run(&reading_spec(spec, true), time_limit))
    } else {
        None
    };
    let d4_done = d4.as_ref().is_none_or(|a| a.samples >= spec.d4_layouts);
    let full = (d4_done && !stop.load(std::sync::atomic::Ordering::Relaxed)).then(|| {
        let spent = d4.as_ref().map_or(Duration::ZERO, |a| a.elapsed);
        run(
            &reading_spec(spec, false),
            time_limit.map(|t| t.saturating_sub(spent)),
        )
    });
    Ok(review_from(spec, d4.as_ref(), full.as_ref()))
}

/// The search settings of one reading of `spec`: the look-ahead (`d4`) or the
/// play-outs to the end.
fn reading_spec(spec: &ReviewSpec, d4: bool) -> SearchSpec {
    SearchSpec {
        candidates: spec.candidates,
        samples: if d4 {
            spec.d4_layouts
        } else {
            spec.full_layouts
        },
        rollout: spec.rollout.clone(),
        leaf_depth: d4.then_some(spec.leaf_depth),
        z: 0.0,
    }
}

fn check_value_head(net: &Arc<Mlp>) -> Result<(), String> {
    match net.output("value") {
        Some(_) => Ok(()),
        None => Err("the review reads the value head, and the network has none".into()),
    }
}

/// The two readings of [`review_with`] as searches, for callers that split
/// their samples across worker threads ([`NetSearch::analyse_part`]; plan
/// 2026-11-16 Task 53): the look-ahead (`None` when `spec` has none) and the
/// play-outs to the end, with the seed `review_with` gives them. Analysed with
/// `extra` as the forced moves and handed to [`review_from`], they give
/// `review_with`'s answer without a time limit or stop.
pub fn review_searches(
    spec: &ReviewSpec,
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    seed: u64,
) -> Result<(Option<NetSearch>, NetSearch), String> {
    let make = |d4: bool| {
        search(
            net,
            &reading_spec(spec, d4),
            belief,
            seed ^ 0x5EED,
            None,
            None,
        )
    };
    let d4 = if spec.d4_layouts > 0 {
        check_value_head(net)?;
        Some(make(true))
    } else {
        None
    };
    Ok((d4, make(false)))
}

/// The review's sum of the readings `d4` and `full` (either may be missing or
/// cut short; see [`review_with`]).
pub fn review_from(
    spec: &ReviewSpec,
    d4: Option<&NetAnalysis>,
    full: Option<&NetAnalysis>,
) -> Reviewed {
    let d4_done = d4.is_none_or(|a| a.samples >= spec.d4_layouts);
    let full_done = full.is_some_and(|a| a.samples >= spec.full_layouts);
    // The play-outs to the end count when finished, or when they are the only reading.
    let use_full = full_done || (d4.is_none() && full.is_some());
    let (k_liking, k_d4, k_full) = if use_full {
        (spec.liking, spec.d4, spec.full)
    } else {
        let s = spec
            .if_stopped
            .as_ref()
            .expect("a review with a look-ahead names its if_stopped multipliers");
        (s.liking, s.d4, 0.0)
    };
    let base = d4.or(full).expect("a review runs at least one reading");
    let mean = |a: Option<&NetAnalysis>, m: Action| a.and_then(|a| a.get(m)).map(|o| o.mean);
    let f = base.network;
    let ln_liking = |p: f64| p.max(LIKING_FLOOR).ln();
    let liking_f = base.get(f).expect("the network's move is scored").prior;
    // Candidates in the network's order, so ties keep the network's preference.
    let mut options: Vec<_> = base.options.iter().collect();
    options.sort_by_key(|o| o.net_rank);
    let mut moves: Vec<ReviewMove> = options
        .iter()
        .map(|o| {
            let (d4_m, full_m) = (mean(d4, o.action), mean(full, o.action));
            let diff = |x: Option<f64>, y: Option<f64>| match (x, y) {
                (Some(x), Some(y)) => x - y,
                _ => 0.0,
            };
            let sum = k_liking * (ln_liking(o.prior) - ln_liking(liking_f))
                + k_d4 * diff(d4_m, mean(d4, f))
                + if use_full {
                    k_full * diff(full_m, mean(full, f))
                } else {
                    0.0
                };
            // The first choice's EV is 0 by construction; the stable sort below
            // keeps the network's order among equal EVs, so it stays the best.
            let ev = if spec.cap_first_choice {
                sum.min(0.0)
            } else {
                sum
            };
            ReviewMove {
                action: o.action,
                liking: o.prior,
                d4: d4_m,
                full: full_m.filter(|_| use_full),
                ev,
                loss: 0.0,
                percent: 100.0,
                grade: "best",
            }
        })
        .collect();
    moves.sort_by(|a, b| b.ev.total_cmp(&a.ev));
    let top = moves[0].ev;
    let scale = engine_settings().accuracy_scale;
    for (i, m) in moves.iter_mut().enumerate() {
        m.loss = if i == 0 { 0.0 } else { top - m.ev };
        m.percent = if i == 0 {
            100.0
        } else {
            100.0 * (-m.loss / scale).exp()
        };
        m.grade = grade_for(i == 0, m.loss);
    }
    Reviewed {
        moves,
        network: f,
        d4_layouts: d4.map_or(0, |a| a.samples),
        full_layouts: full.map_or(0, |a| a.samples),
        complete: d4_done && full_done,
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
    fn the_review_references_are_the_studys_fit() {
        // Task 55: the fit on 1,974 new positions against play-outs from the real
        // hands, 512 play-outs to the end, the cut on (review-exact.md, section 8).
        let r = review_spec("review");
        assert_eq!(
            (r.candidates, r.rollout.as_str(), r.leaf_depth),
            (3, "fast", 4)
        );
        assert_eq!((r.d4_layouts, r.full_layouts), (64, 512));
        assert_eq!((r.liking, r.d4, r.full), (0.107, 0.779, 0.374));
        let s = r
            .if_stopped
            .as_ref()
            .expect("a look-ahead names if_stopped");
        assert_eq!((s.liking, s.d4), (0.191, 1.356));
        let n = review_spec("review-no-value");
        assert_eq!((n.d4_layouts, n.full_layouts), (0, 1024));
        assert_eq!((n.liking, n.full), (0.107, 0.632));
        assert!(r.cap_first_choice && n.cap_first_choice);
        assert_eq!(engine_settings().accuracy_scale, 8.66);
        // The look-ahead is steady's own search.
        let steady = search_spec("steady");
        assert_eq!(
            (r.candidates, Some(r.leaf_depth), r.d4_layouts),
            (steady.candidates, steady.leaf_depth, steady.samples)
        );
    }

    /// A one-layer MJNN v2 network with a `policy` and a 4-wide `value` output whose
    /// weights and biases follow a fixed pattern, so moves differ in liking and the
    /// value head reads something other than 0.
    fn tiny_value_net() -> Arc<Mlp> {
        tiny_net(true)
    }

    /// [`tiny_value_net`], or without its `value` output.
    fn tiny_net(value: bool) -> Arc<Mlp> {
        const POLICY: u32 = 134;
        let out = POLICY + if value { 4 } else { 0 };
        let mut b = b"MJNN".to_vec();
        let u32s = |b: &mut Vec<u8>, xs: &[u32]| xs.iter().for_each(|x| b.extend(x.to_le_bytes()));
        u32s(&mut b, &[2, 0, 1 + u32::from(value)]);
        b.extend(6u32.to_le_bytes());
        b.extend(b"policy");
        u32s(&mut b, &[0, POLICY]);
        if value {
            b.extend(5u32.to_le_bytes());
            b.extend(b"value");
            u32s(&mut b, &[POLICY, 4]);
        }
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
        Arc::new(Mlp::from_bytes(&b).expect("a valid network"))
    }

    fn position(seed: u64, steps: usize) -> State {
        use mahjong_games::Policy;
        use rand::SeedableRng;
        let bot = mahjong_search::Bot::by_name("fast").unwrap();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        let mut s = State::new_deal(mahjong_hk::RuleSet::default(), &mut rng);
        for _ in 0..steps {
            let legal = s.legal_actions_vec();
            s.apply(bot.choose(&s, &legal, &mut rng));
        }
        s
    }

    /// A small reference (fewer layouts) with the study's multipliers.
    fn small(d4_layouts: usize, full_layouts: usize) -> ReviewSpec {
        ReviewSpec {
            d4_layouts,
            full_layouts,
            ..review_spec("review").clone()
        }
    }

    /// Checks every move against the sum with multipliers `k`, cut off at the
    /// first choice's EV (0) as every reference of the settings does.
    fn check_sum(r: &Reviewed, k: (f64, f64, f64)) {
        check_sum_cut(r, k, true);
    }

    fn check_sum_cut(r: &Reviewed, k: (f64, f64, f64), cap: bool) {
        let f = r.get(r.network).expect("the network's move");
        let ln = |p: f64| p.max(LIKING_FLOOR).ln();
        let best = r.best().ev;
        for m in &r.moves {
            let sum = k.0 * (ln(m.liking) - ln(f.liking))
                + k.1 * (m.d4.unwrap_or(0.0) - f.d4.unwrap_or(0.0))
                + k.2 * (m.full.unwrap_or(0.0) - f.full.unwrap_or(0.0));
            let want = if cap { sum.min(0.0) } else { sum };
            assert!(
                (m.ev - want).abs() < 1e-9,
                "{:?}: {} != {want}",
                m.action,
                m.ev
            );
            assert!(m.ev <= best);
            assert!((m.loss - (best - m.ev)).abs() < 1e-9);
            assert!((m.percent - 100.0 * (-m.loss / 8.66).exp()).abs() < 1e-9);
        }
        assert_eq!(f.ev, 0.0);
        assert_eq!((r.best().percent, r.best().grade), (100.0, "best"));
        if cap {
            assert_eq!(r.best().action, r.network, "the first choice is listed best");
        }
    }

    #[test]
    fn the_cut_shows_no_move_above_the_first_choice() {
        // Task 55: a move the uncut sum puts ahead of the network's first choice
        // shows the first choice's EV (0), loss 0 and 100 %; the first choice is
        // listed best; the uncut sum (cap off) still puts it ahead.
        let net = tiny_value_net();
        let stop = Arc::new(AtomicBool::new(false));
        let cut = small(8, 16);
        let uncut = ReviewSpec {
            cap_first_choice: false,
            ..cut.clone()
        };
        let mut ahead = 0;
        for seed in 0..12u64 {
            let s = position(seed, 9 + 3 * seed as usize);
            let legal = s.legal_actions_vec();
            let r0 = review_with(&uncut, &net, None, &s, seed, None, &legal, &stop).unwrap();
            let r1 = review_with(&cut, &net, None, &s, seed, None, &legal, &stop).unwrap();
            check_sum_cut(&r0, (0.107, 0.779, 0.374), false);
            check_sum(&r1, (0.107, 0.779, 0.374));
            for m in r0.moves.iter().filter(|m| m.ev > 0.0) {
                ahead += 1;
                let c = r1.get(m.action).unwrap();
                assert_eq!((c.ev, c.loss, c.percent), (0.0, 0.0, 100.0));
            }
            // Moves below the first choice keep their EV.
            for m in r0.moves.iter().filter(|m| m.ev <= 0.0) {
                assert_eq!(r1.get(m.action).unwrap().ev, m.ev);
            }
        }
        assert!(ahead > 0, "no position had a move the sum puts ahead");
    }

    #[test]
    fn the_review_is_the_formula_on_steadys_look_ahead() {
        let net = tiny_value_net();
        let stop = Arc::new(AtomicBool::new(false));
        let spec = small(8, 16);
        for seed in 0..3 {
            let s = position(seed, 9 + 4 * seed as usize);
            let legal = s.legal_actions_vec();
            let r = review_with(&spec, &net, None, &s, seed, None, &legal, &stop).unwrap();
            assert!(r.complete);
            assert_eq!((r.d4_layouts, r.full_layouts), (8, 16));
            assert_eq!(
                r.moves.len(),
                legal.len(),
                "every legal move as an extra move"
            );
            check_sum(&r, (0.107, 0.779, 0.374));
            // The look-ahead is the steady search's own numbers for the same seed.
            let steady = SearchSpec {
                samples: 8,
                ..search_spec("steady").clone()
            };
            let ranked = ranked_with(&steady, &net, None, &s, seed, None, &legal, &stop);
            for m in &ranked.analysis.moves {
                assert_eq!(r.get(m.action).unwrap().d4, Some(m.mean));
            }
        }
    }

    #[test]
    fn a_stop_before_the_play_outs_finish_leaves_the_liking_and_the_look_ahead() {
        let net = tiny_value_net();
        let s = position(4, 11);
        let legal = s.legal_actions_vec();
        let spec = small(8, 16);
        let run = |samples, leaf, stopped: bool| {
            let reading = SearchSpec {
                candidates: 3,
                samples,
                rollout: "fast".into(),
                leaf_depth: leaf,
                z: 0.0,
            };
            let stop = Arc::new(AtomicBool::new(stopped));
            search(&net, &reading, None, 7, None, Some(&stop)).analyse(&s, &legal)
        };
        let d4 = run(8, Some(4), false);
        // A stop set before the play-outs: one batch of 4 layouts, then the search ends.
        let full = run(16, None, true);
        assert!(full.samples < 16);
        let r = review_from(&spec, Some(&d4), Some(&full));
        assert!(!r.complete);
        assert!(r.moves.iter().all(|m| m.full.is_none() && m.d4.is_some()));
        check_sum(&r, (0.191, 1.356, 0.0));
        // Finished, the same readings give the three-part sum.
        let r = review_from(&spec, Some(&d4), Some(&run(16, None, false)));
        assert!(r.complete);
        check_sum(&r, (0.107, 0.779, 0.374));
        // A stop during the look-ahead: no play-outs to the end at all.
        let stop = Arc::new(AtomicBool::new(true));
        let r = review_with(&spec, &net, None, &s, 7, None, &legal, &stop).unwrap();
        assert!(!r.complete && r.full_layouts == 0 && r.d4_layouts < 8);
    }

    #[test]
    fn the_reference_without_a_value_read_needs_no_value_head() {
        let net = tiny_value_net();
        let s = position(5, 10);
        let legal = s.legal_actions_vec();
        let stop = Arc::new(AtomicBool::new(false));
        let spec = ReviewSpec {
            full_layouts: 16,
            ..review_spec("review-no-value").clone()
        };
        let r = review_with(&spec, &net, None, &s, 1, None, &legal, &stop).unwrap();
        assert!(r.complete && r.d4_layouts == 0 && r.full_layouts == 16);
        assert!(r.moves.iter().all(|m| m.d4.is_none() && m.full.is_some()));
        check_sum(&r, (0.107, 0.0, 0.632));
        // The look-ahead reference refuses a network without a value head.
        assert!(review("review", &tiny_net(false), None, &s, 1, None, &[], &stop).is_err());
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
