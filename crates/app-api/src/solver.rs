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
use mahjong_hk::{Action, Event, State};
use mahjong_search::pimc::pimc_with_sampler;
use mahjong_search::world::{default_tilt, WorldSampler, BELIEF_DRAWS, HAND_REDRAWS, HAND_TRIES};
use mahjong_search::{
    shortlist, Analysis, BeliefModel, HandModel, Mlp, NetAnalysis, NetSearch, PimcConfig, Rollout,
    RolloutKind, SearchSettings, ValueHead,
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
    /// A network search from `searches`; without `set_net`, the old PIMC expert. With
    /// `ev_margin` and the EV model (`set_ev`), the EV rule at that margin (points) instead.
    Search {
        search: String,
        #[serde(default)]
        ev_margin: Option<f64>,
    },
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
    /// The value head the look-ahead reads: `None` the network's own (the
    /// distilled head), or a head shipped with the engine ([`value_head`]; Task 57:
    /// `result`).
    #[serde(default)]
    pub value_head: Option<String>,
    /// Multiplier of ln(liking(m) / liking(f)).
    pub liking: f64,
    /// Multiplier of the difference of the look-ahead reading's value reads
    /// ([`OptionScore::value_reads`](mahjong_search::OptionScore::value_reads)).
    pub d4_value: f64,
    /// Multiplier of the difference of the look-ahead reading's results reached
    /// inside the round. Equal to `d4_value`, the two multiply the whole reading.
    pub d4_result: f64,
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
    /// The second pass (Task 58): `None` for a reference without one.
    #[serde(default)]
    pub second_pass: Option<SecondPass>,
    /// The late reading (Task 59): `None` for a reference without one.
    #[serde(default)]
    pub late: Option<LateReading>,
    /// The middle reading (Task 60): the late reading's way on an earlier
    /// range, from its `from`-th discard up to the late reading's `from`;
    /// `None` for a reference without one.
    #[serde(default)]
    pub middle: Option<LateReading>,
}

/// [`ReviewSpec::late`] (plan 2026-11-16 Task 59,
/// `docs/study-results/2026-12-15-answer-key.md` section 6): from the `from`-th
/// discard of the hand on, the review reads every legal move with the network's
/// look-ahead round (`leaf_depth` discards, read by the review's value head) on
/// `layouts` layouts drawn by the hand-drawing network ([`WorldSampler::Hand`]).
/// A move's EV less the first choice's is the round's value reads plus its
/// results ([`late_from`]): no liking and no play-outs to the end. Before the
/// `from`-th discard the review is the reference's as it stands.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LateReading {
    /// On in the shipped settings (Task 59, timed 2026-12-17); [`review_with_late`]
    /// reads late only when on and a hand model is given.
    pub on: bool,
    /// Discards made in the hand, all seats, from which the late reading applies.
    pub from: usize,
    /// Layouts drawn by the hand-drawing network.
    pub layouts: usize,
    /// Who plays the round: `net-t1`, the network at temperature 1 in every seat.
    pub rollout: String,
    /// Cut each move's EV off at the first choice's, as Task 55 cuts.
    pub cap_first_choice: bool,
    /// On the middle reading only (Task 60): the late reading's layouts while
    /// the middle one is on (both fit the phone's time only at fewer layouts).
    #[serde(default)]
    pub late_layouts: Option<usize>,
}

/// [`ReviewSpec::second_pass`] (plan 2026-11-16 Task 58,
/// `docs/study-results/2026-12-15-review-late.md` sections 4 and 8): after the
/// review of a decision, in the hand's spare time, the network plays the
/// look-ahead round for the human's move and the first choice, on the first
/// pass's look-ahead layouts, and the review's value head reads where the round
/// stops. For those two moves the second pass's reading takes the place of the
/// first pass's ([`review_second_pass`]); every other move keeps its figures.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SecondPass {
    /// Off by default: the app runs the second pass only when on. The functions
    /// below run it whatever this says (studies and tests).
    pub on: bool,
    /// Who plays the round: `net-t1`, the network at temperature 1 in every seat.
    pub rollout: String,
    /// Layouts of the round: the first pass's look-ahead's first layouts.
    pub layouts: usize,
    /// The multipliers of the sum, as [`ReviewSpec`]'s; `full` multiplies the
    /// first pass's play-outs to the end.
    pub liking: f64,
    pub d4_value: f64,
    pub d4_result: f64,
    pub full: f64,
    /// The multipliers when the first pass stopped before the play-outs to the end.
    pub if_stopped: StoppedMultipliers,
}

/// [`ReviewSpec::if_stopped`].
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoppedMultipliers {
    pub liking: f64,
    pub d4_value: f64,
    pub d4_result: f64,
}

/// The value heads shipped with the engine, by the name a review's `value_head`
/// gives. `result` (plan 2026-11-16 Task 57, `docs/study-results/2026-12-15-review-late.md`
/// section 8): a head of the app network's shape trained on the real results of
/// 100,000 self-play hands, on the app network's frozen trunk; written by
/// `crates/search/examples/export_value_head.rs`.
pub fn value_head(name: &str) -> Result<Arc<ValueHead>, String> {
    static RESULT: OnceLock<Arc<ValueHead>> = OnceLock::new();
    match name {
        "result" => Ok(Arc::clone(RESULT.get_or_init(|| {
            Arc::new(
                ValueHead::from_bytes(include_bytes!("../../../models/value-result.head"))
                    .expect("models/value-result.head parses (checked by the tests)"),
            )
        }))),
        other => Err(format!("no value head {other:?}")),
    }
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
        rollout: match spec.rollout.as_str() {
            "net" => RolloutKind::Net,
            "net-t1" => RolloutKind::NetSampled,
            _ => RolloutKind::Fast,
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
    /// Its parts: from value reads, and from results reached inside the round
    /// (together `d4`; Task 57).
    pub d4_value: Option<f64>,
    pub d4_result: Option<f64>,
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
/// layouts. The look-ahead's mean splits into the part from value reads `v` and
/// the part from results reached inside the round `r` (Task 57), and its value
/// reads use the reference's `value_head`. A move's EV less the network's first
/// choice f's is
///
/// `liking x ln(p(m) / p(f)) + d4_value x (v(m) - v(f)) + d4_result x (r(m) - r(f)) + full x (full(m) - full(f))`,
///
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
    let d4 = if spec.d4_layouts > 0 {
        let s = reading_search(spec, net, belief, seed, time_limit, Some(stop), true)?;
        Some(s.analyse(state, extra))
    } else {
        None
    };
    let d4_done = d4.as_ref().is_none_or(|a| a.samples >= spec.d4_layouts);
    let full = if d4_done && !stop.load(std::sync::atomic::Ordering::Relaxed) {
        let spent = d4.as_ref().map_or(Duration::ZERO, |a| a.elapsed);
        let limit = time_limit.map(|t| t.saturating_sub(spent));
        let s = reading_search(spec, net, belief, seed, limit, Some(stop), false)?;
        Some(s.analyse(state, extra))
    } else {
        None
    };
    Ok(review_from(spec, d4.as_ref(), full.as_ref()))
}

/// The search of one reading of `spec`: the look-ahead (`d4`, read by the
/// review's value head) or the play-outs to the end. The seed is handed on as
/// `ranked_with` does, so the look-ahead plays steady's own layouts. Errors
/// when the look-ahead needs a value head the network lacks or cannot read.
fn reading_search(
    spec: &ReviewSpec,
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    seed: u64,
    time_limit: Option<Duration>,
    stop: Option<&Arc<AtomicBool>>,
    d4: bool,
) -> Result<NetSearch, String> {
    let reading = SearchSpec {
        candidates: spec.candidates,
        samples: if d4 {
            spec.d4_layouts
        } else {
            spec.full_layouts
        },
        rollout: spec.rollout.clone(),
        leaf_depth: d4.then_some(spec.leaf_depth),
        z: 0.0,
    };
    if d4 && net.output("value").is_none() {
        return Err("the review reads the value head, and the network has none".into());
    }
    let s = search(net, &reading, belief, seed ^ 0x5EED, time_limit, stop);
    match (&spec.value_head, d4) {
        (Some(name), true) => s.with_value_head(value_head(name)?),
        _ => Ok(s),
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
    let d4 = if spec.d4_layouts > 0 {
        Some(reading_search(spec, net, belief, seed, None, None, true)?)
    } else {
        None
    };
    Ok((
        d4,
        reading_search(spec, net, belief, seed, None, None, false)?,
    ))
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
    let (k_liking, k_value, k_result, k_full) = if use_full {
        (spec.liking, spec.d4_value, spec.d4_result, spec.full)
    } else {
        let s = spec
            .if_stopped
            .as_ref()
            .expect("a review with a look-ahead names its if_stopped multipliers");
        (s.liking, s.d4_value, s.d4_result, 0.0)
    };
    let base = d4.or(full).expect("a review runs at least one reading");
    let mean = |a: Option<&NetAnalysis>, m: Action| a.and_then(|a| a.get(m)).map(|o| o.mean);
    let value_reads = |m: Action| d4.and_then(|a| a.get(m)).map(|o| o.value_reads);
    let results = |m: Action| d4.and_then(|a| a.get(m)).map(|o| o.results);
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
                + k_value * diff(value_reads(o.action), value_reads(f))
                + k_result * diff(results(o.action), results(f))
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
                d4_value: value_reads(o.action),
                d4_result: results(o.action),
                full: full_m.filter(|_| use_full),
                ev,
                loss: 0.0,
                percent: 100.0,
                grade: "best",
            }
        })
        .collect();
    rank(&mut moves);
    Reviewed {
        moves,
        network: f,
        d4_layouts: d4.map_or(0, |a| a.samples),
        full_layouts: full.map_or(0, |a| a.samples),
        complete: d4_done && full_done,
    }
}

/// Sorts `moves` best EV first (stable: equal EVs keep their order) and sets
/// each move's loss against the best, percentage and grade.
fn rank(moves: &mut [ReviewMove]) {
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
}

/// Discards made in the hand so far, all seats (what a benchmark position's
/// `discards` counts).
pub fn discards_made(state: &State) -> usize {
    state
        .events()
        .iter()
        .filter(|e| matches!(e, Event::Discard { .. }))
        .count()
}

/// The hand-model reading of `spec` that applies after `discards` discards:
/// the late reading (Task 59) from its `from` on, at the middle reading's
/// `late_layouts` while the middle one is on; else the middle reading (Task 60)
/// from its `from` up to the late reading's; `None` before, or when switched off.
pub fn reading_at(spec: &ReviewSpec, discards: usize) -> Option<LateReading> {
    let middle = spec.middle.as_ref().filter(|m| m.on);
    let late_from = spec.late.as_ref().map_or(usize::MAX, |l| l.from);
    if let Some(late) = spec.late.as_ref().filter(|l| l.on && discards >= l.from) {
        let mut late = late.clone();
        if let Some(n) = middle.and_then(|m| m.late_layouts) {
            late.layouts = n;
        }
        return Some(late);
    }
    middle
        .filter(|m| discards >= m.from && discards < late_from)
        .cloned()
}

/// Whether one of `spec`'s hand-model readings, switched on, reads the
/// decision of `state` ([`reading_at`]).
pub fn reads_late(spec: &ReviewSpec, state: &State) -> bool {
    reading_at(spec, discards_made(state)).is_some()
}

/// The search of a hand-model reading `late` of `spec` (the late or the middle
/// one, whether or not it is on; [`reading_at`]): every legal move, on
/// `late.layouts` layouts drawn by `hand` from `net`'s input row, the round
/// played by [`LateReading::rollout`] and read by the review's value head.
/// Errors when the network has no value head.
pub fn late_search(
    spec: &ReviewSpec,
    late: &LateReading,
    net: &Arc<Mlp>,
    hand: &Arc<HandModel>,
    seed: u64,
    time_limit: Option<Duration>,
    stop: Option<&Arc<AtomicBool>>,
) -> Result<NetSearch, String> {
    if net.output("value").is_none() {
        return Err("the review reads the value head, and the network has none".into());
    }
    if hand.input_len() != net.input_len() {
        return Err(format!(
            "the hand model reads {} inputs, the network gives {}",
            hand.input_len(),
            net.input_len()
        ));
    }
    let reading = SearchSpec {
        candidates: usize::MAX,
        samples: late.layouts,
        rollout: late.rollout.clone(),
        leaf_depth: Some(spec.leaf_depth),
        z: 0.0,
    };
    let s = NetSearch::new(
        Arc::clone(net),
        SearchSettings {
            leaf_depth: Some(spec.leaf_depth),
            belief: WorldSampler::Hand {
                model: Arc::clone(hand),
                net: Arc::clone(net),
                tries: HAND_TRIES,
                redraws: HAND_REDRAWS,
            },
            ..settings(&reading, None, seed ^ 0x1A7E, time_limit, stop)
        },
    )?;
    match &spec.value_head {
        Some(name) => s.with_value_head(value_head(name)?),
        None => Ok(s),
    }
}

/// The review of a [`late_search`] analysis: each move's EV less the first
/// choice f's is `(v(m) - v(f)) + (r(m) - r(f))`, the round's value reads and
/// results (so its mean's difference), cut at 0 when the reading `late` says so.
pub fn late_from(late: &LateReading, round: &NetAnalysis) -> Reviewed {
    let f = round.network;
    let mf = round.get(f).expect("the network's move is scored").mean;
    let mut options: Vec<_> = round.options.iter().collect();
    options.sort_by_key(|o| o.net_rank);
    let mut moves: Vec<ReviewMove> = options
        .iter()
        .map(|o| {
            let sum = o.mean - mf;
            ReviewMove {
                action: o.action,
                liking: o.prior,
                d4: Some(o.mean),
                d4_value: Some(o.value_reads),
                d4_result: Some(o.results),
                full: None,
                ev: if late.cap_first_choice {
                    sum.min(0.0)
                } else {
                    sum
                },
                loss: 0.0,
                percent: 100.0,
                grade: "best",
            }
        })
        .collect();
    rank(&mut moves);
    Reviewed {
        moves,
        network: f,
        d4_layouts: round.samples,
        full_layouts: 0,
        complete: round.samples >= late.layouts,
    }
}

/// The review of one decision with the late reading (plan 2026-11-16 Task 59)
/// and the middle one (Task 60): where one of them applies ([`reading_at`])
/// and a hand model is given, every legal move read on the hand-drawing
/// network's layouts ([`late_search`], [`late_from`]); otherwise [`review_with`]
/// as it stands, the same answer bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn review_with_late(
    spec: &ReviewSpec,
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    hand: Option<&Arc<HandModel>>,
    state: &State,
    seed: u64,
    time_limit: Option<Duration>,
    extra: &[Action],
    stop: &Arc<AtomicBool>,
) -> Result<Reviewed, String> {
    match (hand, reading_at(spec, discards_made(state))) {
        (Some(hand), Some(late)) => {
            let s = late_search(spec, &late, net, hand, seed, time_limit, Some(stop))?;
            Ok(late_from(&late, &s.analyse(state, extra)))
        }
        _ => review_with(spec, net, belief, state, seed, time_limit, extra, stop),
    }
}

/// The search of `spec`'s second pass: the network's first choice and the
/// caller's forced moves, on the first pass's look-ahead layouts (the same seed
/// as its look-ahead, so layout `i` is the same), the round played by
/// [`SecondPass::rollout`] and read by the review's value head. Errors when
/// `spec` has no second pass, or as [`review_searches`].
pub fn second_pass_search(
    spec: &ReviewSpec,
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    seed: u64,
    time_limit: Option<Duration>,
    stop: Option<&Arc<AtomicBool>>,
) -> Result<NetSearch, String> {
    let pass = spec
        .second_pass
        .as_ref()
        .ok_or("this review has no second pass")?;
    let round = ReviewSpec {
        candidates: 1,
        rollout: pass.rollout.clone(),
        d4_layouts: pass.layouts,
        ..spec.clone()
    };
    reading_search(&round, net, belief, seed, time_limit, stop, true)
}

/// The first pass's review `first` with the second pass's reading `round` (a
/// [`second_pass_search`] analysis) in place of the first pass's for each move
/// of `moves` other than the first choice. A move's EV less the first choice
/// f's is then
///
/// `liking x ln(p(m) / p(f)) + d4_value x (v(m) - v(f)) + d4_result x (r(m) - r(f)) + full x (full(m) - full(f))`
///
/// with the second pass's multipliers, `v` and `r` the round's value reads and
/// results, `full` the first pass's play-outs to the end (`if_stopped` when it
/// has none), cut at 0 as the reference cuts. Every other move keeps its EV.
/// A round that did not play all its layouts leaves `first` as it is.
///
/// # Panics
/// Panics if `spec` has no second pass.
pub fn second_pass_from(
    spec: &ReviewSpec,
    first: &Reviewed,
    moves: &[Action],
    round: &NetAnalysis,
) -> Reviewed {
    let pass = spec.second_pass.as_ref().expect("a second pass");
    let mut out = first.clone();
    if round.samples < pass.layouts {
        return out;
    }
    let f = first.network;
    let (Some(rf), Some(mf)) = (round.get(f), first.get(f)) else {
        return out;
    };
    let ln_liking = |p: f64| p.max(LIKING_FLOOR).ln();
    for m in out.moves.iter_mut() {
        let Some(rm) = round.get(m.action) else {
            continue;
        };
        if m.action == f || !moves.contains(&m.action) {
            continue;
        }
        let (k_liking, k_value, k_result, full) = match (m.full, mf.full) {
            (Some(x), Some(y)) => (
                pass.liking,
                pass.d4_value,
                pass.d4_result,
                pass.full * (x - y),
            ),
            _ => {
                let s = &pass.if_stopped;
                (s.liking, s.d4_value, s.d4_result, 0.0)
            }
        };
        let sum = k_liking * (ln_liking(m.liking) - ln_liking(mf.liking))
            + k_value * (rm.value_reads - rf.value_reads)
            + k_result * (rm.results - rf.results)
            + full;
        m.ev = if spec.cap_first_choice {
            sum.min(0.0)
        } else {
            sum
        };
    }
    rank(&mut out.moves);
    out
}

/// The second pass of one decision (plan 2026-11-16 Task 58): `first` (this
/// reference's [`review_with`] of `state` with `seed`) with the network's
/// round in place of the first pass's for the human's move `human` and the
/// first choice. Runs nothing when `human` is the first choice or the reference
/// has no second pass. `stop` (or `time_limit`) ending the round early leaves
/// `first` as it is: a decision whose second pass has not run shows the first
/// pass's figures.
#[allow(clippy::too_many_arguments)]
pub fn review_second_pass(
    spec: &ReviewSpec,
    net: &Arc<Mlp>,
    belief: Option<&Arc<BeliefModel>>,
    state: &State,
    seed: u64,
    first: &Reviewed,
    human: Action,
    time_limit: Option<Duration>,
    stop: &Arc<AtomicBool>,
) -> Result<Reviewed, String> {
    if human == first.network || spec.second_pass.is_none() {
        return Ok(first.clone());
    }
    let s = second_pass_search(spec, net, belief, seed, time_limit, Some(stop))?;
    Ok(second_pass_from(
        spec,
        first,
        &[human],
        &s.analyse(state, &[human]),
    ))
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
                LevelKind::Search { search, ev_margin } => {
                    search_spec(search);
                    // The margin that played the match (plan Task 61).
                    assert_eq!(*ev_margin, Some(2.0));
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
        // Task 55: 512 play-outs to the end, the cut on (review-exact.md, section 8).
        // Task 57: the result head, value reads and results multiplied apart, the
        // fit on the 1,974 fitting positions (review-late.md, section 8).
        let r = review_spec("review");
        assert_eq!(
            (r.candidates, r.rollout.as_str(), r.leaf_depth),
            (3, "fast", 4)
        );
        assert_eq!((r.d4_layouts, r.full_layouts), (64, 512));
        assert_eq!(r.value_head.as_deref(), Some("result"));
        assert_eq!(
            (r.liking, r.d4_value, r.d4_result, r.full),
            (0.070, 0.761, 0.618, 0.150)
        );
        let s = r
            .if_stopped
            .as_ref()
            .expect("a look-ahead names if_stopped");
        assert_eq!((s.liking, s.d4_value, s.d4_result), (0.085, 0.923, 0.725));
        // Every other search is unchanged.
        let n = review_spec("review-no-value");
        assert_eq!((n.d4_layouts, n.full_layouts), (0, 1024));
        assert_eq!(n.value_head, None);
        assert_eq!(
            (n.liking, n.d4_value, n.d4_result, n.full),
            (0.107, 0.0, 0.0, 0.632)
        );
        assert_eq!(engine_settings().reviews.len(), 2);
        // The shipped head reads 512 merged outputs, as the app network's trunk gives.
        let head = value_head("result").unwrap();
        let bytes = include_bytes!("../../../models/value-result.head");
        // "MJNN", the name `value`, 11 u32 of header, then 512 -> 256 -> 4 in f32.
        let floats = 256 * 512 + 256 + 4 * 256 + 4;
        assert_eq!(bytes.len(), 4 + 5 + 4 * (11 + floats));
        assert!(value_head("distilled").is_err());
        assert!(head.fits(&tiny_value_net()).is_err());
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

    /// A small reference (fewer layouts) with the study's multipliers. The tiny
    /// dense network has no trunk for the result head, so its value reads are the
    /// network's own (the head is tested in the search crate and below on a CNN).
    fn small(d4_layouts: usize, full_layouts: usize) -> ReviewSpec {
        ReviewSpec {
            d4_layouts,
            full_layouts,
            value_head: None,
            ..review_spec("review").clone()
        }
    }

    /// Task 57's review (commit c68dd7b) of [`tests::the_first_pass_answers_as_task_57`]'s
    /// positions: (move, EV, grade), best first.
    const TASK_57_REVIEW: [&[(u16, f64, &str)]; 3] = [
        &[(105, 0.0, "best"), (103, -2.685565499339921, "inaccuracy")],
        &[
            (26, 0.0, "best"),
            (16, 0.0, "great"),
            (9, 0.0, "great"),
            (4, 0.0, "great"),
            (0, -0.31927100443712053, "great"),
            (7, -5.032228684724099, "inaccuracy"),
            (6, -8.72801352086324, "mistake"),
            (5, -12.284567563768316, "blunder"),
            (29, -20.297763910258187, "blunder"),
            (32, -23.70298293070814, "blunder"),
        ],
        &[
            (6, 0.0, "best"),
            (12, -0.005759504465832177, "great"),
            (0, -1.2544884891853183, "good"),
            (13, -1.4933945638712443, "good"),
            (24, -1.9165846762729124, "good"),
            (20, -1.9370303645810214, "good"),
            (18, -2.314873030060121, "inaccuracy"),
            (11, -2.4040508437667816, "inaccuracy"),
            (25, -2.4050911723501986, "inaccuracy"),
            (10, -2.69987166230322, "inaccuracy"),
            (8, -2.7201756464467164, "inaccuracy"),
            (26, -3.539654448150512, "inaccuracy"),
            (31, -4.36740707429747, "inaccuracy"),
        ],
    ];

    /// `review`'s multipliers (liking, value reads, results, play-outs to the end).
    const K: (f64, f64, f64, f64) = (0.070, 0.761, 0.618, 0.150);
    /// Its multipliers when stopped before the play-outs to the end.
    const K_STOPPED: (f64, f64, f64, f64) = (0.085, 0.923, 0.725, 0.0);

    /// Checks every move against the sum with multipliers `k`, cut off at the
    /// first choice's EV (0) as every reference of the settings does.
    fn check_sum(r: &Reviewed, k: (f64, f64, f64, f64)) {
        check_sum_cut(r, k, true);
    }

    fn check_sum_cut(r: &Reviewed, k: (f64, f64, f64, f64), cap: bool) {
        let f = r.get(r.network).expect("the network's move");
        let ln = |p: f64| p.max(LIKING_FLOOR).ln();
        let best = r.best().ev;
        for m in &r.moves {
            // The two parts of the look-ahead add up to the whole reading.
            match (m.d4, m.d4_value, m.d4_result) {
                (Some(d), Some(v), Some(x)) => assert!((v + x - d).abs() < 1e-9),
                (None, None, None) => {}
                other => panic!("{other:?}"),
            }
            let part = |x: Option<f64>, y: Option<f64>| x.unwrap_or(0.0) - y.unwrap_or(0.0);
            let sum = k.0 * (ln(m.liking) - ln(f.liking))
                + k.1 * part(m.d4_value, f.d4_value)
                + k.2 * part(m.d4_result, f.d4_result)
                + k.3 * part(m.full, f.full);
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
            assert_eq!(
                r.best().action,
                r.network,
                "the first choice is listed best"
            );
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
            check_sum_cut(&r0, K, false);
            check_sum(&r1, K);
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
            check_sum(&r, K);
            // The look-ahead is the steady search's own numbers for the same seed.
            let steady = SearchSpec {
                samples: 8,
                ..search_spec("steady").clone()
            };
            let ranked = ranked_with(&steady, &net, None, &s, seed, None, &legal, &stop);
            for m in &ranked.analysis.moves {
                assert_eq!(r.get(m.action).unwrap().d4, Some(m.mean));
            }
            // Equal multipliers for the two parts give Task 55's single reading.
            let one = ReviewSpec {
                d4_value: 0.779,
                d4_result: 0.779,
                liking: 0.107,
                full: 0.374,
                ..spec.clone()
            };
            let r = review_with(&one, &net, None, &s, seed, None, &legal, &stop).unwrap();
            let f = r.get(r.network).unwrap();
            let ln = |p: f64| p.max(LIKING_FLOOR).ln();
            for m in &r.moves {
                let old = 0.107 * (ln(m.liking) - ln(f.liking))
                    + 0.779 * (m.d4.unwrap() - f.d4.unwrap())
                    + 0.374 * (m.full.unwrap() - f.full.unwrap());
                assert!((m.ev - old.min(0.0)).abs() < 1e-9, "{} != {old}", m.ev);
            }
        }
    }

    #[test]
    fn the_first_pass_answers_as_task_57() {
        // Task 58 put a second pass beside the review; the review itself (the
        // first pass) answers as Task 57's code did, on a network of the app's
        // shape read through the result head.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/stage-imitation.mjnn");
        let net = Arc::new(Mlp::load(path).expect("models/stage-imitation.mjnn is in git"));
        let stop = Arc::new(AtomicBool::new(false));
        let spec = ReviewSpec {
            d4_layouts: 8,
            full_layouts: 16,
            ..review_spec("review").clone()
        };
        for ((seed, steps), want) in [(6, 30), (4, 11), (5, 10)].into_iter().zip(TASK_57_REVIEW) {
            let s = position(seed, steps);
            let legal = s.legal_actions_vec();
            let r = review_with(&spec, &net, None, &s, 3, None, &legal, &stop).unwrap();
            let got: Vec<_> = r
                .moves
                .iter()
                .map(|m| (m.action.code(), m.ev, m.grade))
                .collect();
            assert_eq!(got.len(), want.len());
            // Bit for bit on Windows; Linux's maths differs in the last bits.
            for (g, w) in got.iter().zip(want) {
                assert!(
                    g.0 == w.0 && g.2 == w.2 && (g.1 - w.1).abs() < 1e-9,
                    "{got:?}"
                );
            }
        }
    }

    #[test]
    fn the_second_pass_rereads_the_human_move_against_the_first_choice() {
        // Task 58: the network's round, read by the review's head, takes the
        // place of the first pass's look-ahead for the human's move and the first
        // choice, with the second pass's multipliers; every other move keeps its EV.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/stage-imitation.mjnn");
        let net = Arc::new(Mlp::load(path).expect("models/stage-imitation.mjnn is in git"));
        let stop = Arc::new(AtomicBool::new(false));
        assert!(
            !review_spec("review").second_pass.as_ref().unwrap().on,
            "the second pass is off by default"
        );
        let mut spec = ReviewSpec {
            d4_layouts: 8,
            full_layouts: 16,
            ..review_spec("review").clone()
        };
        spec.second_pass.as_mut().unwrap().layouts = 6;
        let pass = spec.second_pass.clone().unwrap();
        let s = position(5, 10);
        let legal = s.legal_actions_vec();
        let bits = |r: &Reviewed| -> Vec<(u16, u64)> {
            r.moves
                .iter()
                .map(|m| (m.action.code(), m.ev.to_bits()))
                .collect()
        };
        let first = review_with(&spec, &net, None, &s, 3, None, &legal, &stop).unwrap();
        let again = |first: &Reviewed, human, stop: &Arc<AtomicBool>| {
            review_second_pass(&spec, &net, None, &s, 3, first, human, None, stop).unwrap()
        };
        // The human played the first choice: nothing to read again.
        assert_eq!(bits(&again(&first, first.network, &stop)), bits(&first));
        let ln = |p: f64| p.max(LIKING_FLOOR).ln();
        let round_of = |human| {
            second_pass_search(&spec, &net, None, 3, None, None)
                .unwrap()
                .analyse(&s, &[human])
        };
        // The human's move: the review's worst (a network on a debug build is slow,
        // so one move).
        let human = first.moves.last().unwrap().action;
        let second = again(&first, human, &stop);
        let round = round_of(human);
        assert_eq!((round.samples, round.options.len()), (6, 2));
        let (m, f) = (first.get(human).unwrap(), first.get(first.network).unwrap());
        let (rm, rf) = (round.get(human).unwrap(), round.get(first.network).unwrap());
        let want = (pass.liking * (ln(m.liking) - ln(f.liking))
            + pass.d4_value * (rm.value_reads - rf.value_reads)
            + pass.d4_result * (rm.results - rf.results)
            + pass.full * (m.full.unwrap() - f.full.unwrap()))
        .min(0.0);
        let got = second.get(human).unwrap();
        assert!((got.ev - want).abs() < 1e-9, "{} != {want}", got.ev);
        assert_ne!(
            got.ev, m.ev,
            "the round read the move as the first pass did"
        );
        for o in first.moves.iter().filter(|o| o.action != human) {
            assert_eq!(second.get(o.action).unwrap().ev, o.ev);
        }
        assert_eq!(second.best().action, first.network);
        // A stop before the round finishes leaves the first pass's figures.
        let stopped = Arc::new(AtomicBool::new(true));
        assert_eq!(bits(&again(&first, human, &stopped)), bits(&first));
        // A first pass stopped before its play-outs to the end: the stopped multipliers.
        let (d4, _) = review_searches(&spec, &net, None, 3).unwrap();
        let cut = review_from(&spec, Some(&d4.unwrap().analyse(&s, &legal)), None);
        let second = second_pass_from(&spec, &cut, &[human], &round);
        let (m, f) = (cut.get(human).unwrap(), cut.get(cut.network).unwrap());
        let (rm, rf) = (round.get(human).unwrap(), round.get(cut.network).unwrap());
        let k = &pass.if_stopped;
        let want = (k.liking * (ln(m.liking) - ln(f.liking))
            + k.d4_value * (rm.value_reads - rf.value_reads)
            + k.d4_result * (rm.results - rf.results))
            .min(0.0);
        assert!((second.get(human).unwrap().ev - want).abs() < 1e-9);
    }

    #[test]
    fn the_result_head_changes_the_value_reads_only() {
        // Task 57: on a network with the app's shape, the review's look-ahead reads
        // its value reads through the shipped result head; the layouts, the play
        // and the results reached inside the round stay the same.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/stage-imitation.mjnn");
        let net = Arc::new(Mlp::load(path).expect("models/stage-imitation.mjnn is in git"));
        let stop = Arc::new(AtomicBool::new(false));
        let own = small(8, 4);
        let result = ReviewSpec {
            value_head: Some("result".into()),
            ..own.clone()
        };
        let s = position(6, 30);
        let (a, b) = (
            review_with(&own, &net, None, &s, 3, None, &[], &stop).unwrap(),
            review_with(&result, &net, None, &s, 3, None, &[], &stop).unwrap(),
        );
        check_sum(&b, K);
        let mut differ = 0;
        for m in &a.moves {
            let n = b.get(m.action).unwrap();
            assert_eq!((m.d4_result, m.full), (n.d4_result, n.full));
            differ += usize::from(m.d4_value != n.d4_value);
        }
        assert!(
            differ > 0,
            "the result head read what the network's own head read"
        );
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
        check_sum(&r, K_STOPPED);
        // Finished, the same readings give the three-part sum.
        let r = review_from(&spec, Some(&d4), Some(&run(16, None, false)));
        assert!(r.complete);
        check_sum(&r, K);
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
        check_sum(&r, (0.107, 0.0, 0.0, 0.632));
        // The look-ahead reference refuses a network without a value head.
        assert!(review("review", &tiny_net(false), None, &s, 1, None, &[], &stop).is_err());
    }

    #[test]
    fn the_late_reading_reads_every_move_from_the_48th_discard_and_nothing_before() {
        // Task 59: with the late reading on and a hand model given, a decision
        // before the 48th discard answers as today, bit for bit; from the 48th
        // on, every legal move is read on the hand model's layouts, its EV the
        // round's mean less the first choice's, cut at 0.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let net = Arc::new(Mlp::load(dir.join("../../models/stage-imitation.mjnn")).unwrap());
        let hand = Arc::new(
            HandModel::load(dir.join("../search/tests/data/hand-tiny.mjhm"))
                .expect("the search crate's small hand model is in git"),
        );
        let stop = Arc::new(AtomicBool::new(false));
        let shipped = review_spec("review").late.clone().expect("a late reading");
        assert!(
            shipped.on,
            "the late reading ships on (Task 59, timed 2026-12-17)"
        );
        assert_eq!(shipped.from, 48);
        let mut spec = ReviewSpec {
            d4_layouts: 2,
            full_layouts: 4,
            // Task 59 alone: the shipped middle reading (Task 60) would read
            // from the 32nd discard and set the late reading's layouts.
            middle: None,
            ..review_spec("review").clone()
        };
        spec.late = Some(LateReading {
            on: true,
            layouts: 2,
            ..shipped
        });
        let bits = |r: &Reviewed| -> Vec<(u16, u64, Option<u64>, Option<u64>)> {
            r.moves
                .iter()
                .map(|m| {
                    (
                        m.action.code(),
                        m.ev.to_bits(),
                        m.d4.map(f64::to_bits),
                        m.full.map(f64::to_bits),
                    )
                })
                .collect()
        };
        // Decisions before the 48th discard, and one from it on.
        let mut early = 0;
        let mut late = None;
        'deals: for seed in 0..40u64 {
            use mahjong_games::Policy;
            use rand::SeedableRng;
            let bot = mahjong_search::Bot::by_name("fast").unwrap();
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let mut s = State::new_deal(mahjong_hk::RuleSet::default(), &mut rng);
            for step in 0.. {
                if s.is_terminal() {
                    continue 'deals;
                }
                let legal = s.legal_actions_vec();
                let a = bot.choose(&s, &legal, &mut rng);
                let at = s.clone();
                s.apply(a);
                let s = at;
                if legal.len() < 2
                    || legal
                        .iter()
                        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
                {
                    continue;
                }
                if discards_made(&s) < 48 {
                    if early < 2 && step % 37 == 20 {
                        early += 1;
                        let today =
                            review_with(&spec, &net, None, &s, 5, None, &legal, &stop).unwrap();
                        let with = review_with_late(
                            &spec,
                            &net,
                            None,
                            Some(&hand),
                            &s,
                            5,
                            None,
                            &legal,
                            &stop,
                        )
                        .unwrap();
                        assert!(!reads_late(&spec, &s));
                        assert_eq!(bits(&today), bits(&with), "{} discards", discards_made(&s));
                    }
                } else if late.is_none() {
                    late = Some(s);
                }
                if early == 2 && late.is_some() {
                    break 'deals;
                }
            }
        }
        assert_eq!(early, 2);
        let s = late.expect("a decision from the 48th discard");
        assert!(reads_late(&spec, &s));
        let legal = s.legal_actions_vec();
        let r = review_with_late(&spec, &net, None, Some(&hand), &s, 5, None, &[], &stop).unwrap();
        assert_eq!(r.moves.len(), legal.len(), "every legal move is read");
        assert!(r.complete && r.d4_layouts == 2 && r.full_layouts == 0);
        let f = r.get(r.network).unwrap().d4.unwrap();
        for m in &r.moves {
            assert!(m.full.is_none());
            assert!((m.d4_value.unwrap() + m.d4_result.unwrap() - m.d4.unwrap()).abs() < 1e-9);
            assert!((m.ev - (m.d4.unwrap() - f).min(0.0)).abs() < 1e-12);
        }
        // Without a hand model, or switched off, the review is today's.
        let today = review_with(&spec, &net, None, &s, 5, None, &[], &stop).unwrap();
        let none = review_with_late(&spec, &net, None, None, &s, 5, None, &[], &stop).unwrap();
        assert_eq!(bits(&today), bits(&none));
        let mut off = spec.clone();
        off.late.as_mut().unwrap().on = false;
        let off = review_with_late(&off, &net, None, Some(&hand), &s, 5, None, &[], &stop).unwrap();
        assert_eq!(bits(&today), bits(&off));
    }

    #[test]
    fn the_middle_reading_reads_from_the_24th_discard_and_leaves_the_rest() {
        // Task 60: with the middle reading on, a decision before the 24th
        // discard answers as today, bit for bit; from the 24th to the 47th
        // every legal move is read the late way on the middle's layouts, not cut;
        // from the 48th the late reading reads on `late_layouts`. Switched off,
        // the middle decisions answer as today and the late ones as Task 59's.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let net = Arc::new(Mlp::load(dir.join("../../models/stage-imitation.mjnn")).unwrap());
        let hand =
            Arc::new(HandModel::load(dir.join("../search/tests/data/hand-tiny.mjhm")).unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let shipped = review_spec("review")
            .middle
            .clone()
            .expect("a middle reading");
        // Shipped on from the 32nd discard: from the 24th, a hand of 23
        // decisions missed the phone's 127 s (job 2261); from the 32nd it fits
        // (job 2286). The rest of the test reads from the 24th.
        assert_eq!(
            (
                shipped.on,
                shipped.from,
                shipped.layouts,
                shipped.late_layouts
            ),
            (true, 32, 64, Some(64))
        );
        assert!(!shipped.cap_first_choice);
        // Task 59 as built: the late reading alone, here on 3 layouts.
        let mut task59 = ReviewSpec {
            d4_layouts: 2,
            full_layouts: 4,
            middle: None,
            ..review_spec("review").clone()
        };
        let late = task59.late.as_mut().unwrap();
        late.on = true;
        late.layouts = 3;
        let mut spec = task59.clone();
        spec.middle = Some(LateReading {
            on: true,
            from: 24,
            layouts: 2,
            late_layouts: Some(1),
            ..shipped
        });
        let mut off = spec.clone();
        off.middle.as_mut().unwrap().on = false;
        assert!(reading_at(&spec, 23).is_none());
        assert_eq!(
            reading_at(&spec, 24).map(|r| (r.from, r.layouts)),
            Some((24, 2))
        );
        assert_eq!(
            reading_at(&spec, 47).map(|r| (r.from, r.layouts)),
            Some((24, 2))
        );
        assert_eq!(
            reading_at(&spec, 48).map(|r| (r.from, r.layouts)),
            Some((48, 1))
        );
        assert_eq!(reading_at(&off, 47).map(|r| r.from), None);
        assert_eq!(reading_at(&off, 48).map(|r| r.layouts), Some(3));
        let bits = |r: &Reviewed| -> Vec<(u16, u64, Option<u64>, Option<u64>)> {
            r.moves
                .iter()
                .map(|m| {
                    (
                        m.action.code(),
                        m.ev.to_bits(),
                        m.d4.map(f64::to_bits),
                        m.full.map(f64::to_bits),
                    )
                })
                .collect()
        };
        // Two decisions in each stage: before the 24th, the 24th to the 47th, from the 48th.
        let mut found: [Vec<State>; 3] = Default::default();
        'deals: for seed in 0..40u64 {
            use mahjong_games::Policy;
            use rand::SeedableRng;
            let bot = mahjong_search::Bot::by_name("fast").unwrap();
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let mut s = State::new_deal(mahjong_hk::RuleSet::default(), &mut rng);
            for step in 0.. {
                if s.is_terminal() {
                    continue 'deals;
                }
                let legal = s.legal_actions_vec();
                let a = bot.choose(&s, &legal, &mut rng);
                let at = s.clone();
                s.apply(a);
                if legal.len() < 2
                    || legal
                        .iter()
                        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
                    || step % 13 != 5
                {
                    continue;
                }
                let stage = match discards_made(&at) {
                    0..=23 => 0,
                    24..=47 => 1,
                    _ => 2,
                };
                if found[stage].len() < 2 {
                    found[stage].push(at);
                }
                if found.iter().all(|f| f.len() == 2) {
                    break 'deals;
                }
            }
        }
        assert!(found.iter().all(|f| f.len() == 2), "two decisions a stage");
        let with = |spec: &ReviewSpec, s: &State| {
            review_with_late(spec, &net, None, Some(&hand), s, 5, None, &[], &stop).unwrap()
        };
        for s in &found[0] {
            let today = review_with(&spec, &net, None, s, 5, None, &[], &stop).unwrap();
            assert_eq!(
                bits(&today),
                bits(&with(&spec, s)),
                "{} discards",
                discards_made(s)
            );
        }
        for s in &found[1] {
            let today = review_with(&spec, &net, None, s, 5, None, &[], &stop).unwrap();
            assert_eq!(
                bits(&today),
                bits(&with(&off, s)),
                "middle off: today's review"
            );
            assert_eq!(
                bits(&today),
                bits(&with(&task59, s)),
                "Task 59: today's review"
            );
            let r = with(&spec, s);
            assert_eq!(
                r.moves.len(),
                s.legal_actions_vec().len(),
                "every legal move is read"
            );
            assert!(r.complete && r.d4_layouts == 2 && r.full_layouts == 0);
            let f = r.get(r.network).unwrap().d4.unwrap();
            for m in &r.moves {
                assert!((m.ev - (m.d4.unwrap() - f)).abs() < 1e-12, "not cut");
            }
        }
        for s in &found[2] {
            assert_eq!(
                bits(&with(&task59, s)),
                bits(&with(&off, s)),
                "middle off: Task 59's"
            );
            assert_eq!(with(&task59, s).d4_layouts, 3);
            assert_eq!(
                with(&spec, s).d4_layouts,
                1,
                "the late reading on late_layouts"
            );
        }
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
