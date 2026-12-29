//! Players and solvers for Hong Kong mahjong.
//!
//! * [`agent`]: agents by spec string.
//! * [`tournament`]: duplicate tournaments (4 rotations or all 24 seatings).
//! * [`belief`]: the trained belief model (MJNN v2), cached per state.
//! * [`bots`]: rule-based players (random, efficiency, value, defensive, fast).
//! * [`cnn`]: the suit-shared 1-D CNN (MJNN v3, plan Task 14).
//! * [`danger`]: a deal-in danger model fitted to simulated games ([`danger_tables`]).
//! * [`ev`]: the owner's explicit EV bot (B15, `docs/ev-bot.md`) and the [`ev::Belief`]
//!   interface for opponent models.
//! * [`evnet`]: the per-move EV model and the rule that plays by it (plan
//!   2026-11-16 Task 61).
//! * [`features`]: the observation encoding for learning.
//! * [`labels`]: search-labelled decisions for distillation (plan Task 13).
//! * [`log`]: self-play logs with hidden hands (belief-model training data).
//! * [`net`]: running trained networks.
//! * [`pair`]: a weighing network in two parts, for the answer key's sampler (plan
//!   2026-11-16 Task 83).
//! * [`passed`]: passed-tile safety and the risk-taking read (plan Tasks 14–15).
//! * [`oracle`]: `stage-oracle`, a test-only bot that reads the true hands to
//!   avoid dealing in (plan 2026-11-16 Task 23; it cheats, never a default).
//! * [`netsearch`]: the network plus search with every option scored (the expert).
//! * [`pimc`]: the Monte Carlo solver used for recommendations and study mode.
//! * [`pushfold`]: the ready hand's push-or-fold choice learned from play-outs (plan Task 12).
//! * [`race`]: the race bot (B28, `docs/race-bot.md`): equity over all four players'
//!   chances.
//! * [`risk_net`]: the risk network in place of the danger tables (plan 2026-11-16
//!   Task 15).
//! * [`reasons`]: reason keys (no text) for the `ev` bot and the network path.
//! * [`route`]: the route-first bots `chain` and `route` (the owner's design, 2026-11-15).
//! * [`stage`]: the three-stage bot `stage` (2026-11-16).
//! * [`solo`]: offense-only estimates for each discard.
//! * [`target_value`]: P(win), P(self-draw | win) and points by target plan
//!   ([`target_tables`]).
//! * [`view`]: what one seat can see.
//! * [`world`]: structured sampling of hidden tiles for search.

pub mod agent;
pub mod belief;
pub mod bots;
pub mod budget;
pub mod cnn;
pub mod danger;
pub mod danger_tables;
pub mod defence;
pub mod ev;
pub mod evnet;
pub mod exact_wait;
pub mod false_alarm;
pub mod features;
pub mod giveup;
pub mod hand_model;
pub mod labels;
pub mod log;
pub mod net;
pub mod netsearch;
pub mod oracle;
pub mod pair;
pub mod passed;
pub mod pimc;
pub mod pushfold;
pub mod pushfold_exact_tables;
pub mod pushfold_read_tables;
pub mod pushfold_tables;
pub mod race;
pub mod reasons;
pub mod risk_net;
pub mod route;
pub mod solo;
pub mod stage;
pub mod target_tables;
pub mod target_value;
pub mod tournament;
pub mod view;
pub mod world;

pub use agent::Agent;
pub use belief::{BeliefModel, BeliefOutput, OpponentBelief};
pub use bots::{Bot, Efficiency, Fast, RandomBot, Value};
pub use danger::Danger;
pub use ev::{
    Belief, Beliefs, EvBot, EvConfig, EvDecision, EvReason, EvTerms, HeuristicBelief, SeatBelief,
};
pub use evnet::{EvNet, EvRule};
pub use hand_model::HandModel;
pub use net::{Mlp, NetAtTemperature, NetPolicy, ValueHead};
pub use netsearch::{NetAnalysis, NetSearch, OptionScore, RolloutKind, SearchSettings};
pub use pair::{Handed, Lean, PairNet};
pub use pimc::{
    pimc, pimc_anchored, pimc_with, pimc_with_leaf, shortlist, shortlist_anchored, ActionStats,
    Analysis, LeafValue, PimcConfig, Rollout,
};
pub use race::{Mode, RaceBot, RaceConfig, RaceDecision, RaceTerms, WinChoice};
pub use reasons::{Reason, ReasonArgs, ReasonKey};
pub use solo::{solo, SoloStats};
pub use tournament::{
    duplicate, tournament, tournament_wall, AgentResult, Seatings, Summary, Tournament,
    TournamentConfig, TournamentResult,
};
pub use view::SeatView;
pub use world::{sample_world, WorldSampler};
