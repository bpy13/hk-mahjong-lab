//! The calls of `docs/engine-interface.md` §3, over the Hong Kong mahjong engine.
//!
//! [`Api`] holds the running hands by `game_id`. Every call takes and returns
//! JSON strings; see `README.md` for the shapes. Errors come back as
//! `{"api": 0, "error": {"code": "error.*", "detail": "..."}}`.

use crate::reasons::{pair_se, position_reasons, solver_reasons, Study};
use crate::shapes::{
    action_from_json, action_to_json, bonus_to_json, event_to_json, faan_meta, hand_to_json,
    is_declaration, legal_action, meld_to_json, result_to_json, round2, round3, rules_from_json,
    rules_to_json, tile_from_id, tile_id, tile_keys_meta, tiles_to_json, variants_meta, ActionJson,
    ApiError, ApiResult, GameConfig, PositionJson, Reason, SeatViewJson, TurnJson, ACTION_KEYS,
    API_VERSION,
};
use crate::solver::{
    analysis, engine_settings, expert_move, grade_for, ranked, search_budget, search_spec,
    trivial_kind, LevelKind, EXPERT_CANDIDATES, EXPERT_SAMPLES, EXPERT_Z, HINT_CANDIDATES,
    HINT_SAMPLES, REVIEW_CANDIDATES, REVIEW_SAMPLES, TEACHER_CANDIDATES, TEACHER_SAMPLES,
};
use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, RuleSet, SeatSpec, State, NUM_ACTION_CODES};
use mahjong_search::{
    ActionStats, Agent, Analysis, BeliefModel, Bot, EvNet, EvRule, Mlp, NetPolicy,
};
use mahjong_tiles::{Tile, TileCounts, NUM_KINDS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use web_time::Instant;

/// Bot levels (`GameMeta.bot_levels`): the five graded levels weakest first, then
/// `selfplay`, the trained network set with `set_net` (hk-games D135), then Task 48's six
/// levels between them. New levels go last: a level's place seeds its bot's random draws,
/// so moving one changes its moves (and old rated deals would replay differently).
pub const BOT_LEVELS: [&str; 12] = [
    "random", "easy", "medium", "hard", "expert", "selfplay", "easy-2", "medium-2", "medium-3",
    "medium-4", "hard-2", "hard-3",
];

/// The level that plays the network given to `set_net`. The other levels'
/// bots are in `engine-settings.json` (see `README.md`, "Bot levels").
const NET_LEVEL: &str = "selfplay";

/// The level whose settings name an `ev_margin`: it plays the EV rule once `set_ev` gave the
/// EV model.
const EXPERT_LEVEL: &str = "expert";

/// The `expert` level as it plays without the EV model, whether or not one is set: the same
/// settings and the same random numbers. Not in [`BOT_LEVELS`]: no table offers it. The server
/// checks with it a deal from a phone that had no EV model (hk-games D28).
const EXPERT_WITHOUT_EV: &str = "expert-search";

/// How many hint moves are returned.
const HINT_MOVES: usize = 3;

/// One hand: the wall it was dealt from, its current state, the actions so far
/// and the settings the app gave it.
#[derive(Clone, Debug)]
struct GameEntry {
    rules: RuleSet,
    /// The full tile set in deal order (`State::from_wall`).
    wall: Vec<Tile>,
    state: State,
    seed: u64,
    human_seats: Vec<usize>,
    history: Vec<(usize, Action)>,
}

impl GameEntry {
    fn from_wall(
        rules: RuleSet,
        wall: Vec<Tile>,
        seed: u64,
        human_seats: Vec<usize>,
    ) -> ApiResult<GameEntry> {
        let mut sorted = wall.clone();
        sorted.sort();
        if sorted != State::all_tiles(&rules) {
            return Err(ApiError::new(
                "error.bad_position",
                format!(
                    "the wall must hold exactly the {} tiles in play under these rules",
                    State::all_tiles(&rules).len()
                ),
            ));
        }
        Ok(GameEntry {
            rules,
            state: State::from_wall(rules, wall.clone()),
            wall,
            seed,
            human_seats,
            history: Vec::new(),
        })
    }

    /// Applies a legal action and records it.
    fn apply(&mut self, action: Action) {
        let player = self.state.current_player().expect("checked by the caller");
        self.state.apply(action);
        self.history.push((player, action));
    }

    /// Replays `history` from the deal (each turn is validated).
    fn replay(&mut self, history: &[TurnJson]) -> ApiResult<()> {
        for (i, turn) in history.iter().enumerate() {
            let Some(player) = self.state.current_player() else {
                return Err(ApiError::new(
                    "error.bad_position",
                    format!("history continues after the hand ended (turn {i})"),
                ));
            };
            if turn.player != player {
                return Err(ApiError::new(
                    "error.bad_position",
                    format!(
                        "turn {i}: player {} acted but player {player} was to move",
                        turn.player
                    ),
                ));
            }
            let action = legal_action(&self.state, &turn.action).map_err(|e| {
                ApiError::new("error.bad_position", format!("turn {i}: {}", e.detail))
            })?;
            self.apply(action);
        }
        Ok(())
    }

    /// The states before each decision of `seat`, with the history index of each.
    fn decisions_of(&self, seat: usize) -> Vec<(usize, State, Action)> {
        let mut s = State::from_wall(self.rules, self.wall.clone());
        let mut out = Vec::new();
        for (i, &(player, action)) in self.history.iter().enumerate() {
            if player == seat {
                out.push((i, s.clone(), action));
            }
            s.apply(action);
        }
        out
    }

    /// How many trailing history entries are declarations in a claim or rob
    /// window that is still open. They stay hidden from the other seats (§4.1.1).
    fn open_declarations(&self) -> usize {
        if self.state.claim_tile().is_none() {
            return 0;
        }
        self.history
            .iter()
            .rev()
            .take_while(|&&(_, a)| is_declaration(a))
            .count()
    }

    /// The history as `viewer` may see it: another seat's declaration in the
    /// open window is `{"player": p, "action": null}`.
    fn history_json(&self, viewer: Option<usize>) -> Vec<Value> {
        let hidden_from = self.history.len() - self.open_declarations();
        self.history
            .iter()
            .enumerate()
            .map(|(i, &(player, action))| {
                let visible = viewer.is_none_or(|v| v == player) || i < hidden_from;
                json!({
                    "player": player,
                    "action": visible.then(|| action_to_json(action)),
                })
            })
            .collect()
    }

    fn history_turns(&self) -> Vec<TurnJson> {
        self.history
            .iter()
            .map(|&(player, action)| TurnJson {
                player,
                action: action_to_json(action),
            })
            .collect()
    }

    /// A seeded generator for the decision at this point of the hand: the same
    /// position always draws the same numbers, so a restored hand continues
    /// exactly as the original would have.
    fn rng(&self, salt: u64) -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(self.decision_seed(salt))
    }

    fn decision_seed(&self, salt: u64) -> u64 {
        decision_seed(self.seed, self.history.len(), salt)
    }
}

fn decision_seed(seed: u64, actions: usize, salt: u64) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(actions as u64)
        .wrapping_mul(0xD1B5_4A32_D192_ED03)
        .wrapping_add(salt)
}

/// The engine as the app sees it: hands by id, JSON in and out.
#[derive(Default)]
pub struct Api {
    games: HashMap<String, GameEntry>,
    next_id: u64,
    /// The belief model `hint`, `review` and the expert bot deal their guesses
    /// with (`set_belief`); `None` keeps the hand-written best-of-K sampler.
    belief: Option<Arc<BeliefModel>>,
    /// The policy network the `selfplay` level plays (`set_net`); `None` until set.
    /// With it, `expert`, `hint`, `review` and `grade` run the network search.
    net: Option<NetPolicy>,
    /// The per-move EV model (`set_ev`). Only the `expert` level's own moves read it;
    /// hint, review and grade never do. `None`: the level plays its search.
    ev: Option<Arc<EvNet>>,
    /// Set by `cancel`: the running hint, review or grade stops and returns what
    /// it has. Each of those calls clears it when it starts.
    cancel: Arc<AtomicBool>,
}

impl std::fmt::Debug for Api {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Api")
            .field("games", &self.games.len())
            .field("belief", &self.belief.is_some())
            .field("net", &self.net.is_some())
            .field("ev", &self.ev.is_some())
            .finish()
    }
}

/// Serializes a successful result with `"api": 0`, or the error.
fn respond(result: ApiResult<Value>) -> String {
    let mut v = match result {
        Ok(v) => v,
        Err(e) => e.to_json(),
    };
    if let Value::Object(m) = &mut v {
        m.insert("api".into(), json!(API_VERSION));
    }
    v.to_string()
}

fn parse_json<T: serde::de::DeserializeOwned>(what: &str, text: &str) -> ApiResult<T> {
    serde_json::from_str(text).map_err(|e| ApiError::new("error.bad_json", format!("{what}: {e}")))
}

fn check_seat(seat: usize) -> ApiResult<()> {
    if seat < 4 {
        Ok(())
    } else {
        Err(ApiError::new("error.bad_seat", format!("no seat {seat}")))
    }
}

fn elapsed_ms(start: Instant) -> u64 {
    start.elapsed().as_millis() as u64
}

fn to_value<T: Serialize>(t: &T) -> Value {
    serde_json::to_value(t).expect("our shapes always serialize")
}

fn must_be_to_move(state: &State, seat: usize) -> ApiResult<()> {
    match state.current_player() {
        None => Err(ApiError::new("error.game_over", "the hand is already over")),
        Some(p) if p == seat => Ok(()),
        Some(p) => Err(ApiError::new(
            "error.not_your_turn",
            format!("seat {seat} asked but seat {p} is to move"),
        )),
    }
}

impl Api {
    pub fn new() -> Api {
        Api::default()
    }

    /// Sets the belief model (the bytes of a `.mjnn` file): from now on `hint`,
    /// `review` and the `expert` bot deal their guesses with it (the teacher's
    /// sampler), and with `set_net` `grade` too. A bad blob returns an error and
    /// leaves the earlier setting. The app may call it lazily, before the first
    /// analysis; until then the hand-written best-of-K sampler deals.
    pub fn set_belief(&mut self, bytes: &[u8]) -> String {
        respond(
            Mlp::from_bytes(bytes)
                .and_then(BeliefModel::from_mlp)
                .map_err(|e| ApiError::new("error.bad_belief", e))
                .map(|m| {
                    self.belief = Some(Arc::new(m));
                    json!({"belief": true})
                }),
        )
    }

    /// Sets the policy network (the bytes of a `.mjnn` file with a `policy` output of
    /// one value per action code) that the `selfplay` bot plays: the legal move it
    /// scores highest, a legal win always. From then on `expert`, `hint`, `review`
    /// and `grade` run the network search (`engine-settings.json`); a network with
    /// a `value` output (four wide, one per seat) also gives the steady search its
    /// leaf value. A bad blob returns an error and leaves the earlier setting.
    pub fn set_net(&mut self, bytes: &[u8]) -> String {
        respond(
            Mlp::from_bytes(bytes)
                .and_then(|m| match m.output("policy") {
                    Some(r) if r.len() == NUM_ACTION_CODES => Ok(m),
                    _ => Err("not a policy network".to_string()),
                })
                // The leaf value needs four seats; another width would panic in
                // every later hint, review and grade.
                .and_then(|m| match m.output("value") {
                    Some(r) if r.len() != 4 => Err("the value output must be 4 wide".to_string()),
                    _ => Ok(m),
                })
                .map_err(|e| ApiError::new("error.bad_net", e))
                .map(|m| {
                    self.net = Some(NetPolicy(Arc::new(m)));
                    json!({"net": true})
                }),
        )
    }

    /// Sets the per-move EV model (the bytes of its `.mjnn` file, [`EvNet`]): from now on the
    /// `expert` level plays the EV rule with `set_net`'s network (the lab agent
    /// `evrule:path=..,ev=..,margin=<ev_margin>`). Nothing else changes: hint, review, grade
    /// and the other levels never read it. A bad blob returns an error and leaves the earlier
    /// setting. A game may load it at any time, also in the middle of a hand.
    pub fn set_ev(&mut self, bytes: &[u8]) -> String {
        match EvNet::from_bytes(bytes) {
            Ok(m) => self.set_ev_model(Arc::new(m)),
            Err(e) => respond(Err(ApiError::new("error.bad_ev", e))),
        }
    }

    /// [`Api::set_ev`] with a loaded model, so many `Api`s of one process share its memory.
    pub fn set_ev_model(&mut self, model: Arc<EvNet>) -> String {
        self.ev = Some(model);
        respond(Ok(json!({"ev": true})))
    }

    /// Stops the running `hint`, `review` or `grade` after the batch of samples in
    /// hand; it returns what it has with `"complete": false`. Natively (the server)
    /// another thread calls it; in the browser a call runs to its budget, so the
    /// app gives a budget instead.
    pub fn cancel(&self) -> String {
        self.cancel.store(true, Ordering::Relaxed);
        respond(Ok(json!({"cancelled": true})))
    }

    /// Clears `cancel` at the start of a call and hands the flag on.
    fn fresh_cancel(&self) -> &Arc<AtomicBool> {
        self.cancel.store(false, Ordering::Relaxed);
        &self.cancel
    }

    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    // -- the calls ------------------------------------------------------------

    /// `GameMeta` (§4), plus the key lists the app's dictionaries need.
    pub fn meta(&self) -> String {
        respond(Ok(json!({
            "game": "mahjong",
            "seats": [4, 4],
            "variants": variants_meta(),
            "bot_levels": BOT_LEVELS,
            "has_hint": true,
            "has_review": true,
            "has_grade": true,
            "tiles": tile_keys_meta(),
            "faan": faan_meta(),
            "actions": ACTION_KEYS,
        })))
    }

    /// Deals a new hand from `GameConfig` JSON; returns `{game_id}`.
    pub fn new_game(&mut self, config: &str) -> String {
        respond(self.new_game_inner(config))
    }

    fn new_game_inner(&mut self, config: &str) -> ApiResult<Value> {
        let cfg: GameConfig = parse_json("config", config)?;
        if cfg.seats != 4 {
            return Err(ApiError::new(
                "error.bad_config",
                format!("mahjong is played by 4 seats, not {}", cfg.seats),
            ));
        }
        for &s in &cfg.human_seats {
            check_seat(s)?;
        }
        let rules = rules_from_json(cfg.variants.as_ref())?;
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let state = State::new_deal(rules, &mut rng);
        // Re-derive the wall the engine shuffled, so a snapshot can carry it.
        let mut wall = State::all_tiles(&rules);
        {
            use rand::seq::SliceRandom;
            let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
            wall.shuffle(&mut rng);
        }
        let entry = GameEntry {
            rules,
            wall,
            state,
            seed: cfg.seed,
            human_seats: cfg.human_seats,
            history: Vec::new(),
        };
        let id = self.register(entry);
        Ok(json!({ "game_id": id }))
    }

    fn register(&mut self, entry: GameEntry) -> String {
        self.next_id += 1;
        let id = format!("g{}", self.next_id);
        self.games.insert(id.clone(), entry);
        id
    }

    fn game(&self, game_id: &str) -> ApiResult<&GameEntry> {
        self.games
            .get(game_id)
            .ok_or_else(|| ApiError::new("error.unknown_game", format!("no game {game_id:?}")))
    }

    fn game_mut(&mut self, game_id: &str) -> ApiResult<&mut GameEntry> {
        self.games
            .get_mut(game_id)
            .ok_or_else(|| ApiError::new("error.unknown_game", format!("no game {game_id:?}")))
    }

    /// `SeatView`: what `seat` may see.
    pub fn view(&self, game_id: &str, seat: usize) -> String {
        respond((|| {
            check_seat(seat)?;
            Ok(seat_view(game_id, self.game(game_id)?, seat))
        })())
    }

    /// `{actions: [Action], seat, phase}` for the seat to act (empty once the hand is over).
    pub fn legal_actions(&self, game_id: &str) -> String {
        respond((|| {
            let g = self.game(game_id)?;
            let actions: Vec<ActionJson> = g
                .state
                .legal_actions_vec()
                .into_iter()
                .map(action_to_json)
                .collect();
            Ok(json!({
                "actions": actions,
                "seat": g.state.current_player(),
                "phase": g.state.phase_name(),
            }))
        })())
    }

    /// Applies an `Action` for the seat to act; returns `{events, view}` where
    /// `view` is for the seat that acted.
    pub fn apply(&mut self, game_id: &str, action: &str) -> String {
        respond(self.apply_inner(game_id, action))
    }

    fn apply_inner(&mut self, game_id: &str, action: &str) -> ApiResult<Value> {
        let a: ActionJson = parse_json("action", action)?;
        let g = self.game_mut(game_id)?;
        let seat = g
            .state
            .current_player()
            .ok_or_else(|| ApiError::new("error.game_over", "the hand is already over"))?;
        let act = legal_action(&g.state, &a)?;
        let events = apply_with_events(g, act);
        Ok(json!({ "events": events, "view": seat_view(game_id, g, seat) }))
    }

    /// The bot's move for the seat to act, at `level`, within `budget_ms`.
    /// The move is not applied; call `apply` with it.
    pub fn bot_action(&self, game_id: &str, level: &str, budget_ms: u32) -> String {
        respond(self.bot_action_inner(game_id, level, budget_ms))
    }

    fn bot_action_inner(&self, game_id: &str, level: &str, budget_ms: u32) -> ApiResult<Value> {
        let g = self.game(game_id)?;
        let legal = g.state.legal_actions_vec();
        if legal.is_empty() {
            return Err(ApiError::new("error.game_over", "the hand is already over"));
        }
        let use_ev = level != EXPERT_WITHOUT_EV;
        let level = if use_ev { level } else { EXPERT_LEVEL };
        let level_index = BOT_LEVELS.iter().position(|l| *l == level).ok_or_else(|| {
            ApiError::new(
                "error.unknown_level",
                format!("unknown bot level {level:?}"),
            )
        })? as u64;
        let start = Instant::now();
        let no_net = || {
            ApiError::new(
                "error.no_net",
                format!("the {level} level needs set_net first"),
            )
        };
        let kind = if level == NET_LEVEL {
            &LevelKind::Net {
                temperature: 0.0,
                without_net: None,
            }
        } else {
            engine_settings()
                .levels
                .get(level)
                .expect("every level has settings (tested)")
        };
        let action = if legal.len() == 1 {
            legal[0]
        } else {
            match kind {
                LevelKind::Random => {
                    // `UniformRandom` draws `gen_range(0..len)` on a usize, which rand 0.8 reads as
                    // 32 bits on wasm32 and 64 on the server: a different move per platform. A u32
                    // draw is the same everywhere, so the server can replay the phone's random bot
                    // (hk-games D28).
                    let i = g.rng(level_index).gen_range(0..legal.len() as u32);
                    legal[i as usize]
                }
                LevelKind::Bot { bot } => Bot::by_name(bot)
                    .expect("a known engine bot (tested)")
                    .choose(&g.state, &legal, &mut g.rng(level_index)),
                LevelKind::Net {
                    temperature,
                    without_net,
                } => {
                    if let Some(net) = self.net.as_ref() {
                        if *temperature > 0.0 {
                            Agent::NetSampled {
                                net: net.clone(),
                                temperature: *temperature,
                            }
                            .choose(
                                &g.state,
                                &legal,
                                &mut g.rng(level_index),
                            )
                        } else {
                            net.choose(&g.state, &legal, &mut g.rng(level_index))
                        }
                    } else {
                        // No network yet: the level's old rule-based bot, like the
                        // expert's PIMC fallback below.
                        let bot = without_net.as_deref().ok_or_else(no_net)?;
                        Bot::by_name(bot)
                            .expect("a known engine bot (tested)")
                            .choose(&g.state, &legal, &mut g.rng(level_index))
                    }
                }
                LevelKind::Search { search, ev_margin } => match &self.net {
                    Some(net) => match ev_margin
                        .filter(|_| use_ev)
                        .and_then(|margin| self.ev_rule(net, margin))
                    {
                        Some(rule) => rule.choose(&g.state, &legal, &mut g.rng(level_index)),
                        None => expert_move(
                            &net.0,
                            search_spec(search),
                            self.belief.as_ref(),
                            &g.state,
                            &legal,
                            g.decision_seed(level_index),
                            search_budget(budget_ms),
                        ),
                    },
                    // No network: the PIMC expert of before.
                    None => {
                        let (samples, candidates) = if self.belief.is_some() {
                            (TEACHER_SAMPLES, TEACHER_CANDIDATES)
                        } else {
                            (EXPERT_SAMPLES, EXPERT_CANDIDATES)
                        };
                        analysis(
                            &g.state,
                            samples,
                            candidates,
                            search_budget(budget_ms),
                            g.decision_seed(level_index),
                            &[],
                            self.belief.as_ref(),
                        )
                        .choose(EXPERT_Z)
                    }
                },
            }
        };
        let mut v = to_value(&action_to_json(action));
        v["budget_used_ms"] = json!(elapsed_ms(start));
        Ok(v)
    }

    /// The EV rule of `net` and the EV model; `None` without a model, or when the model does
    /// not read `net`'s input row.
    fn ev_rule(&self, net: &NetPolicy, margin: f64) -> Option<EvRule> {
        EvRule::new(Arc::clone(&net.0), Arc::clone(self.ev.as_ref()?), margin).ok()
    }

    /// `Hint` (§5) for `seat`, who must be the player to act.
    pub fn hint(&self, game_id: &str, seat: usize, budget_ms: u32) -> String {
        respond(self.hint_inner(game_id, seat, budget_ms, HINT_SAMPLES))
    }

    /// [`Api::hint`] with an explicit sample count (for measurements).
    pub fn hint_with_samples(
        &self,
        game_id: &str,
        seat: usize,
        budget_ms: u32,
        samples: usize,
    ) -> String {
        respond(self.hint_inner(game_id, seat, budget_ms, samples))
    }

    /// The policy network given to `set_net`, or `error.no_net`.
    fn net(&self) -> ApiResult<&NetPolicy> {
        self.net
            .as_ref()
            .ok_or_else(|| ApiError::new("error.no_net", "this call needs set_net first"))
    }

    /// `Hint` (§5) whose one move is the self-play network's (hk-games D139): no search,
    /// so `score` and `win_rate` are null and the reasons are the position's facts about
    /// that move. The study extras are the same as [`Api::hint`]'s. Needs `set_net`.
    pub fn hint_net(&self, game_id: &str, seat: usize) -> String {
        respond(self.hint_net_inner(game_id, seat))
    }

    fn hint_net_inner(&self, game_id: &str, seat: usize) -> ApiResult<Value> {
        check_seat(seat)?;
        let net = self.net()?;
        let g = self.game(game_id)?;
        must_be_to_move(&g.state, seat)?;
        let start = Instant::now();
        let legal = g.state.legal_actions_vec();
        let study = Study::of(&g.state, seat);
        let best = net.choose(&g.state, &legal, &mut g.rng(0xA1));
        let reasons = if legal.len() == 1 {
            vec![Reason::new("reason.forced")]
        } else {
            position_reasons(&g.state, &study, best, &legal)
        };
        Ok(json!({
            "seat": seat,
            "phase": g.state.phase_name(),
            "moves": [{
                "action": action_to_json(best),
                "score": Value::Null,
                "win_rate": Value::Null,
                "numbers": {},
                "reasons": reasons,
            }],
            "baseline": action_to_json(best),
            "samples": 0,
            "by": "net",
            "progress": study.progress_json(),
            "danger": study.danger_json(),
            "discards": study.discards_json(),
            "budget_used_ms": elapsed_ms(start),
        }))
    }

    fn hint_inner(
        &self,
        game_id: &str,
        seat: usize,
        budget_ms: u32,
        samples: usize,
    ) -> ApiResult<Value> {
        check_seat(seat)?;
        let g = self.game(game_id)?;
        must_be_to_move(&g.state, seat)?;
        let start = Instant::now();
        let stop = self.fresh_cancel();
        let legal = g.state.legal_actions_vec();
        let study = Study::of(&g.state, seat);
        let mut complete = true;
        let (moves, baseline, used) = if legal.len() == 1 {
            let reasons = vec![Reason::new("reason.forced")];
            let m = json!({
                "action": action_to_json(legal[0]),
                "score": Value::Null,
                "win_rate": Value::Null,
                "numbers": {},
                "reasons": reasons,
            });
            (vec![m], action_to_json(legal[0]), 0)
        } else if let Some(net) = &self.net {
            let r = ranked(
                &net.0,
                self.belief.as_ref(),
                &g.state,
                g.decision_seed(0xA1),
                search_budget(budget_ms),
                &[],
                stop,
            );
            complete = r.complete;
            let a = r.analysis;
            let moves = a
                .moves
                .iter()
                .take(HINT_MOVES)
                .map(|m| move_json(&g.state, &study, &legal, m, &a))
                .collect();
            (moves, action_to_json(a.baseline), a.samples)
        } else {
            let a = analysis(
                &g.state,
                samples,
                HINT_CANDIDATES,
                search_budget(budget_ms),
                g.decision_seed(0xA1),
                &[],
                self.belief.as_ref(),
            );
            let moves = a
                .moves
                .iter()
                .take(HINT_MOVES)
                .map(|m| move_json(&g.state, &study, &legal, m, &a))
                .collect();
            (moves, action_to_json(a.baseline), a.samples)
        };
        Ok(json!({
            "seat": seat,
            "phase": g.state.phase_name(),
            "moves": moves,
            "baseline": baseline,
            "samples": used,
            "by": if self.net.is_some() { "netsearch" } else { "pimc" },
            "complete": complete,
            "progress": study.progress_json(),
            "danger": study.danger_json(),
            "discards": study.discards_json(),
            "budget_used_ms": elapsed_ms(start),
        }))
    }

    /// `{items: [ReviewItem]}` (§5): one item per decision `seat` has made so far,
    /// forced moves included (they carry `reason.forced` and no search).
    pub fn review(&self, game_id: &str, seat: usize, budget_ms: u32) -> String {
        respond(self.review_inner(game_id, seat, budget_ms))
    }

    fn review_inner(&self, game_id: &str, seat: usize, budget_ms: u32) -> ApiResult<Value> {
        check_seat(seat)?;
        let g = self.game(game_id)?;
        let start = Instant::now();
        let stop = self.fresh_cancel();
        let deadline = search_budget(budget_ms).map(|b| start + b);
        let mut complete = true;
        let decisions = g.decisions_of(seat);
        let mut open = decisions
            .iter()
            .filter(|(_, s, _)| s.legal_actions_vec().len() > 1)
            .count() as u32;
        let mut items = Vec::with_capacity(decisions.len());
        // PIMC checks the clock only between batches, so a short budget is also
        // enforced through the sample cap, from the speed of the previous item.
        let mut ms_per_sample: Option<f64> = None;
        for (turn, state, played) in &decisions {
            if self.cancelled() {
                complete = false;
                break;
            }
            let legal = state.legal_actions_vec();
            let played_json = to_value(&action_to_json(*played));
            if legal.len() == 1 {
                items.push(json!({
                    "turn": turn,
                    "player": seat,
                    "phase": state.phase_name(),
                    "played": played_json,
                    "best": played_json,
                    "loss": 0.0,
                    "loss_se": 0.0,
                    "grade": "best",
                    "trivial": "forced",
                    "reasons": [Reason::new("reason.forced")],
                    "numbers": {},
                }));
                continue;
            }
            // Share the remaining time equally among the decisions still to review.
            let item_limit =
                deadline.map(|d| d.saturating_duration_since(Instant::now()) / open.max(1));
            open -= 1;
            let samples = match (item_limit, ms_per_sample) {
                (Some(limit), Some(per)) if per > 0.0 => {
                    ((limit.as_secs_f64() * 1000.0 / per) as usize).clamp(1, REVIEW_SAMPLES)
                }
                _ => REVIEW_SAMPLES,
            };
            let seed = g.seed.wrapping_add(*turn as u64);
            let a = match &self.net {
                Some(net) => {
                    let r = ranked(
                        &net.0,
                        self.belief.as_ref(),
                        state,
                        seed,
                        item_limit,
                        &[*played],
                        stop,
                    );
                    complete &= r.complete;
                    r.analysis
                }
                None => analysis(
                    state,
                    samples,
                    REVIEW_CANDIDATES,
                    item_limit,
                    seed,
                    &[*played],
                    self.belief.as_ref(),
                ),
            };
            if a.samples > 0 {
                ms_per_sample = Some(a.elapsed.as_secs_f64() * 1000.0 / a.samples as f64);
            }
            let study = Study::of(state, seat);
            let (mut item, best) = compare(state, &study, &legal, &a, *played, true);
            item["turn"] = json!(turn);
            item["player"] = json!(seat);
            item["phase"] = json!(state.phase_name());
            item["played"] = played_json;
            item["best"] = to_value(&action_to_json(best));
            items.push(item);
        }
        Ok(json!({
            "seat": seat,
            "items": items,
            "by": if self.net.is_some() { "netsearch" } else { "pimc" },
            "complete": complete,
            "budget_used_ms": elapsed_ms(start),
        }))
    }

    /// `Grade` (§6): how `action` compares with the solver's best move in
    /// `position`, for the player to act there.
    pub fn grade(&self, position: &str, action: &str, budget_ms: u32) -> String {
        let reference = self
            .net
            .as_ref()
            .map(|n| (&n.0, self.belief.as_ref(), self.fresh_cancel()));
        respond(entry_from_position(position).and_then(|g| {
            grade_inner(
                &g.state,
                g.decision_seed(0xA1),
                action,
                budget_ms,
                None,
                reference,
            )
        }))
    }

    /// [`Api::grade`] from the `SeatView` of the seat to act instead of the whole hidden
    /// state: for a hand still being played, where nobody may know the wall. The answer is
    /// `grade`'s for the same position and `seed`; without a `seed` the search draws other
    /// samples. The flower choice is `error.bad_position`.
    pub fn grade_view(&self, view: &str, action: &str, budget_ms: u32) -> String {
        let reference = self
            .net
            .as_ref()
            .map(|n| (&n.0, self.belief.as_ref(), self.fresh_cancel()));
        respond(state_from_view(view).and_then(|(state, seed)| {
            grade_inner(&state, seed, action, budget_ms, None, reference)
        }))
    }

    /// [`Api::grade`] against the self-play network (hk-games D139, the game review): `best`
    /// is the network's move, so `grade` is `best` exactly when `action` is that move. The
    /// loss is still the search's points between the two moves, played on the same samples,
    /// so the grade buckets mean what they mean elsewhere. Needs `set_net`.
    pub fn grade_net(&self, position: &str, action: &str, budget_ms: u32) -> String {
        respond(
            self.net()
                .and_then(|net| Ok((net, entry_from_position(position)?)))
                .and_then(|(net, g)| {
                    let seed = g.decision_seed(0xA1);
                    grade_inner(&g.state, seed, action, budget_ms, Some(net), None)
                }),
        )
    }

    /// `Position`: the whole hidden state, enough to `restore` an identical hand.
    pub fn snapshot(&self, game_id: &str) -> String {
        respond(self.game(game_id).map(|g| to_value(&position_json(g))))
    }

    /// Rebuilds a hand from a `Position`; returns `{game_id}`.
    pub fn restore(&mut self, position: &str) -> String {
        respond((|| {
            let entry = entry_from_position(position)?;
            let id = self.register(entry);
            Ok(json!({ "game_id": id }))
        })())
    }

    /// Forgets a hand. Dropping an unknown id is not an error.
    pub fn drop_game(&mut self, game_id: &str) -> String {
        self.games.remove(game_id);
        respond(Ok(json!({})))
    }

    /// Number of hands held (for tests).
    pub fn len(&self) -> usize {
        self.games.len()
    }

    pub fn is_empty(&self) -> bool {
        self.games.is_empty()
    }
}

/// The solver numbers of one candidate.
fn stats_json(m: &ActionStats, a: &Analysis) -> Value {
    json!({
        "deal_in_rate": round3(m.deal_in_rate),
        "draw_rate": round3(m.draw_rate),
        "score_ci95": round2(m.ci95),
        "samples": m.n,
        "diff": round2(m.diff),
        "diff_se": round2(m.diff_se),
        "baseline": m.action == a.baseline,
    })
}

/// One hint move with its numbers and reasons.
fn move_json(
    state: &State,
    study: &Study,
    legal: &[Action],
    m: &ActionStats,
    a: &Analysis,
) -> Value {
    let mut reasons = position_reasons(state, study, m.action, legal);
    reasons.extend(solver_reasons(m, a));
    json!({
        "action": action_to_json(m.action),
        "score": round2(m.mean),
        "win_rate": round3(m.win_rate),
        "numbers": stats_json(m, a),
        "reasons": reasons,
    })
}

/// Compares the move `played` with the solver's best move: the shared part of a
/// review item and a grade. Returns the item (without turn and player) and the
/// best action. With `at_or_above_is_best`, a played move scoring at or above the
/// best move is graded `best` too (`grade_net` keeps `best` for the network's move).
fn compare(
    state: &State,
    study: &Study,
    legal: &[Action],
    a: &Analysis,
    played: Action,
    at_or_above_is_best: bool,
) -> (Value, Action) {
    let best = &a.moves[0];
    let mine = a
        .moves
        .iter()
        .find(|m| m.action == played)
        .expect("the played move is a candidate");
    // Both moves were played on the same samples, so the paired difference is
    // the precise measure of the loss. The grade reads the loss itself: the
    // lines were derived on it, the `great` line being the search's own noise
    // (orchestrator's call, 2026-12-06); `loss_se` is reported with it.
    let raw_loss = best.diff - mine.diff;
    let loss = raw_loss.max(0.0);
    let loss_se = pair_se(mine, best);
    // A played move the search scores at or above the best move is `best` too
    // (The owner, 2026-12-05); its numbers still show both scores as they are.
    let is_best = best.action == played || (at_or_above_is_best && raw_loss <= 0.0);
    let grade = grade_for(is_best, loss);
    let losses: Vec<(f64, f64)> = a
        .moves
        .iter()
        .skip(1)
        .map(|m| (best.diff - m.diff, pair_se(m, best)))
        .collect();
    let mut reasons = position_reasons(state, study, played, legal);
    reasons.extend(solver_reasons(mine, a));
    let item = json!({
        "loss": round2(loss),
        "loss_se": round2(loss_se),
        "grade": grade,
        "trivial": trivial_kind(legal.len(), &losses),
        "reasons": reasons,
        "best_reasons": position_reasons(state, study, best.action, legal),
        "numbers": {
            "played_score": round2(mine.mean),
            "best_score": round2(best.mean),
            "played_win_rate": round3(mine.win_rate),
            "best_win_rate": round3(best.win_rate),
            "played_deal_in_rate": round3(mine.deal_in_rate),
            "best_deal_in_rate": round3(best.deal_in_rate),
            "loss_se": round2(loss_se),
            "samples": a.samples,
        },
    });
    (item, best.action)
}

/// Applies `action` and reports what happened.
fn apply_with_events(g: &mut GameEntry, action: Action) -> Vec<Value> {
    let player = g.state.current_player().expect("checked by the caller");
    let before = g.state.events().len();
    // A pass in the flower phase (rules §7.5.1) is not a window declaration.
    let flower = g.state.in_flower();
    g.apply(action);
    let mut events = Vec::new();
    if is_declaration(action) && !flower {
        // The engine logs no event for a declaration; the acting seat sees its own.
        events.push(
            json!({ "type": "event.declared", "player": player, "action": action_to_json(action) }),
        );
    }
    events.extend(g.state.events()[before..].iter().map(event_to_json));
    if let Some(r) = g.state.result() {
        events.push(json!({ "type": "event.hand_over", "result": result_to_json(r, &g.rules) }));
    }
    events
}

/// What `seat` may see of the hand.
fn seat_view(game_id: &str, g: &GameEntry, seat: usize) -> Value {
    let s = &g.state;
    let over = s.is_terminal();
    let your_turn = s.current_player() == Some(seat);
    let legal: Vec<ActionJson> = if your_turn {
        s.legal_actions_vec()
            .into_iter()
            .map(action_to_json)
            .collect()
    } else {
        Vec::new()
    };
    json!({
        "game_id": game_id,
        "seat": seat,
        "rules": rules_to_json(&g.rules),
        "seed": g.seed,
        "human_seats": g.human_seats,
        "phase": s.phase_name(),
        "current_player": s.current_player(),
        "your_turn": your_turn,
        "turn": s.turn(),
        "wall_remaining": s.wall_remaining(),
        "hand": hand_to_json(s.hand(seat)),
        "last_drawn": if your_turn { s.last_drawn().map(tile_id) } else { None },
        "passed_win_lock": tiles_to_json(&s.passed_win_lock(seat)),
        "melds": (0..4).map(|p| s.melds(p).iter().map(meld_to_json).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "bonus": (0..4).map(|p| bonus_to_json(s.bonus(p))).collect::<Vec<_>>(),
        "concealed_counts": (0..4).map(|p| s.concealed_count(p)).collect::<Vec<_>>(),
        "river": s.river_entries().into_iter().map(|r| json!({ "player": r.seat, "tile": tile_id(r.tile), "claimed": r.claimed, "from_hand": r.from_hand })).collect::<Vec<_>>(),
        "claim": s.claim_tile().map(|(t, from)| json!({ "tile": tile_id(t), "from": from })),
        "liable": (0..4).map(|p| s.liable_for(p)).collect::<Vec<_>>(),
        "legal": legal,
        "history": g.history_json(Some(seat)),
        "over": over,
        "result": s.result().map(|r| result_to_json(r, &g.rules)),
        "final_hands": over.then(|| (0..4).map(|p| hand_to_json(s.hand(p))).collect::<Vec<_>>()),
    })
}

fn position_json(g: &GameEntry) -> PositionJson {
    let s = &g.state;
    PositionJson {
        api: API_VERSION,
        game: "mahjong".into(),
        rules: Some(rules_to_json(&g.rules)),
        seed: g.seed,
        human_seats: g.human_seats.clone(),
        wall: tiles_to_json(&g.wall),
        history: g.history_turns(),
        phase: Some(s.phase_name().to_string()),
        current_player: s.current_player(),
        hands: (0..4).map(|p| hand_to_json(s.hand(p))).collect(),
        wall_remaining: Some(s.wall_remaining()),
        over: s.is_terminal(),
        result: s.result().map(|r| result_to_json(r, &g.rules)),
    }
}

fn entry_from_position(position: &str) -> ApiResult<GameEntry> {
    let p: PositionJson = parse_json("position", position)?;
    if p.game != "mahjong" {
        return Err(ApiError::new(
            "error.bad_position",
            format!("this engine plays mahjong, not {:?}", p.game),
        ));
    }
    for &s in &p.human_seats {
        check_seat(s)?;
    }
    let rules = rules_from_json(p.rules.as_ref())?;
    let wall = p
        .wall
        .iter()
        .map(|s| tile_from_id(s))
        .collect::<ApiResult<Vec<_>>>()
        .map_err(|e| ApiError::new("error.bad_position", format!("wall: {}", e.detail)))?;
    let mut entry = GameEntry::from_wall(rules, wall, p.seed, p.human_seats)?;
    entry.replay(&p.history)?;
    Ok(entry)
}

/// The state a `SeatView` describes, as its seat knows it ([`State::from_seat`]), and the
/// seed of its decision.
fn state_from_view(view: &str) -> ApiResult<(State, u64)> {
    let bad = |detail: String| ApiError::new("error.bad_position", detail);
    let v: SeatViewJson = parse_json("view", view)?;
    check_seat(v.seat)?;
    let tiles = |ids: &[String]| {
        ids.iter()
            .map(|s| tile_from_id(s))
            .collect::<ApiResult<Vec<_>>>()
    };
    let mut hand = TileCounts::new();
    for t in tiles(&v.hand)? {
        if t.is_bonus() || hand[t] == 4 {
            return Err(bad(format!("{t} cannot be in the hand")));
        }
        hand.add(t);
    }
    let mut bonus = [0u8; 4];
    for (mask, ids) in bonus.iter_mut().zip(&v.bonus) {
        for t in tiles(ids)? {
            if !t.is_bonus() {
                return Err(bad(format!("{t} is not a bonus tile")));
            }
            *mask |= 1 << (t.index() - NUM_KINDS as u8);
        }
    }
    let mut history = Vec::with_capacity(v.history.len());
    for h in &v.history {
        if let Some(a) = &h.action {
            history.push((h.player, action_from_json(a)?));
        }
    }
    let window = v
        .claim
        .as_ref()
        .map(|c| Ok((tile_from_id(&c.tile)?, c.from)))
        .transpose()?;
    let spec = SeatSpec {
        seat: v.seat,
        hand,
        last_drawn: v.last_drawn.as_deref().map(tile_from_id).transpose()?,
        passed_wins: tiles(&v.passed_win_lock)?,
        bonus,
        history,
        from_hand: v.river.iter().map(|r| r.from_hand).collect(),
        wall_remaining: v.wall_remaining,
        window,
    };
    let state = State::from_seat(rules_from_json(v.rules.as_ref())?, &spec)
        .map_err(|e| bad(e.to_string()))?;
    Ok((state, decision_seed(v.seed, v.history.len(), 0xA1)))
}

/// The network, belief model and cancel flag of the network search ([`ranked`]).
type Reference<'a> = (
    &'a Arc<Mlp>,
    Option<&'a Arc<BeliefModel>>,
    &'a Arc<AtomicBool>,
);

/// The grade of `action` in `state`, `seed` starting the search. With `net`, the
/// network's move is the best move (put first in the analysis); with `reference`, the
/// steady search's best move and numbers ([`ranked`]); else the PIMC search's own first
/// choice.
fn grade_inner(
    state: &State,
    seed: u64,
    action: &str,
    budget_ms: u32,
    net: Option<&NetPolicy>,
    reference: Option<Reference>,
) -> ApiResult<Value> {
    let a: ActionJson = parse_json("action", action)?;
    let seat = state
        .current_player()
        .ok_or_else(|| ApiError::new("error.game_over", "the position is a finished hand"))?;
    let played = legal_action(state, &a)?;
    let start = Instant::now();
    let legal = state.legal_actions_vec();
    if legal.len() == 1 {
        return Ok(json!({
            "seat": seat,
            "grade": "best",
            "loss": 0.0,
            "loss_se": 0.0,
            "trivial": "forced",
            "complete": true,
            "best": action_to_json(played),
            "reasons": [Reason::new("reason.forced")],
            "numbers": {},
            "budget_used_ms": elapsed_ms(start),
        }));
    }
    let mut complete = true;
    let net_best = net.map(|n| n.choose(state, &legal, &mut ChaCha8Rng::seed_from_u64(seed)));
    let extra: Vec<Action> = std::iter::once(played).chain(net_best).collect();
    let mut a = match reference {
        Some((net, belief, stop)) => {
            let r = ranked(
                net,
                belief,
                state,
                seed,
                search_budget(budget_ms),
                &extra,
                stop,
            );
            complete = r.complete;
            r.analysis
        }
        None => analysis(
            state,
            HINT_SAMPLES,
            HINT_CANDIDATES,
            search_budget(budget_ms),
            seed,
            &extra,
            None,
        ),
    };
    if let Some(n) = net_best {
        // The network's move becomes the one every other move is measured against.
        let i = a
            .moves
            .iter()
            .position(|m| m.action == n)
            .expect("the network's move is a candidate");
        let m = a.moves.remove(i);
        a.moves.insert(0, m);
    }
    let study = Study::of(state, seat);
    let (mut item, best) = compare(state, &study, &legal, &a, played, net.is_none());
    item["seat"] = json!(seat);
    item["best"] = to_value(&action_to_json(best));
    item["by"] = json!(if reference.is_some() {
        "netsearch"
    } else {
        "pimc"
    });
    item["complete"] = json!(complete);
    item["budget_used_ms"] = json!(elapsed_ms(start));
    Ok(item)
}
