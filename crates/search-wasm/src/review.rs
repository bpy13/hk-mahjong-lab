//! The app engine's review reference (`mahjong_app_api::solver::review`, plan
//! 2026-11-16 Task 51) split across worker threads, for timing it as a phone
//! would run it (Task 53).
//!
//! WebAssembly has no shared-memory threads here, so each worker thread is its
//! own instance of this module holding its own copy of the networks. A decision
//! is cut into parts: worker `k` of `T` plays the layouts `i` with `i % T == k`
//! of one reading ([`Reviewer::part`]), and one instance adds the parts up
//! ([`Reviewer::merge`]). The answer is `review_with`'s, bit for bit, without a
//! time limit (tested below). The queue across the hand lives in
//! `js/review-pool.mjs`.
//!
//! Positions are the benchmark's JSON lines (`runs/evcheck/positions.jsonl`:
//! the wall and every action so far). The seed of position `id` is evreview's,
//! `keyed(seed, id, 0, 77)`, so the answers equal Task 51's rows.
//!
//! **The late reading** (Task 59). With a hand model ([`Reviewer::set_hand`]) a
//! decision from the late reading's `from`-th discard on can be read the late
//! way instead ([`Reading::Late`], [`Reviewer::merge_late`]): every legal move,
//! the network's round on the hand model's layouts, switched on here whatever
//! the settings say (`solver::late_search`, `late_from`). The middle reading
//! (Task 60) is switched on with it: a decision from the middle's `from` up to
//! the late one's is read the same way on the middle's layouts
//! (`solver::reading_at`).

use mahjong_app_api::solver::{
    engine_settings, late_from, late_search, reading_at, review_from, review_searches,
    second_pass_from, second_pass_search, LateReading, ReviewSpec, Reviewed,
};
use mahjong_evcheck::keyed;
use mahjong_evcheck::positions::Position;
use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, RuleSet, State};
use mahjong_search::world::{sample_world_from, WorldSampler, HAND_REDRAWS, HAND_TRIES};
use mahjong_search::{BeliefModel, HandModel, Mlp, NetSearch, Rollout};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;

/// The networks one worker holds: the value network (policy, liking, value
/// head) and the hand reading that draws the layouts.
pub struct Reviewer {
    net: Arc<Mlp>,
    belief: Arc<BeliefModel>,
    /// The hand-drawing network of the late reading (Task 59), once set.
    hand: Option<Arc<HandModel>>,
}

/// One benchmark decision ready to review.
pub struct Decision {
    pub id: usize,
    pub discards: usize,
    pub state: State,
    pub legal: Vec<Action>,
    /// The moves scored beside the network's top choices: every legal move
    /// (Task 51's gate) or, after [`Reviewer::as_in_the_app`], one played move.
    pub forced: Vec<Action>,
    /// The review's seed for this position (evreview's).
    pub seed: u64,
}

/// Which reading of the review a part plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    /// The 4-discard look-ahead read by the value head.
    D4,
    /// Fast-bot play-outs to the end of the hand.
    Full,
    /// The second pass (Task 58): the network plays the look-ahead round for
    /// the scored moves outside the top choices and the first choice.
    Second,
    /// The late reading (Task 59): every legal move, the network's round on the
    /// hand model's layouts.
    Late,
}

impl Reading {
    /// `d4` or `full`.
    pub fn parse(s: &str) -> Result<Reading, String> {
        match s {
            "d4" => Ok(Reading::D4),
            "full" => Ok(Reading::Full),
            "second" => Ok(Reading::Second),
            "late" => Ok(Reading::Late),
            _ => Err(format!("reading {s:?} is not d4, full, second or late")),
        }
    }
}

/// The review reference `name` of the engine's settings (`review`, `review-no-value`).
pub fn spec(name: &str) -> Result<&'static ReviewSpec, String> {
    engine_settings()
        .reviews
        .get(name)
        .ok_or(format!("engine-settings.json has no review {name:?}"))
}

impl Reviewer {
    /// The value network and the hand reading, as `.mjnn` bytes.
    pub fn new(net: &[u8], belief: &[u8]) -> Result<Reviewer, String> {
        Ok(Reviewer {
            net: Arc::new(Mlp::from_bytes(net)?),
            belief: Arc::new(BeliefModel::from_mlp(Mlp::from_bytes(belief)?)?),
            hand: None,
        })
    }

    /// Loads the late reading's hand model (`hand_model.py export` bytes).
    pub fn set_hand(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.hand = Some(Arc::new(HandModel::from_bytes(bytes)?));
        Ok(())
    }

    fn hand(&self) -> Result<&Arc<HandModel>, String> {
        self.hand
            .as_ref()
            .ok_or("no hand model: call set_hand first".into())
    }

    /// `spec` with its late reading, and its middle one if it has one,
    /// switched on.
    pub fn late_on(spec: &ReviewSpec) -> Result<ReviewSpec, String> {
        let mut s = spec.clone();
        s.late.as_mut().ok_or("this review has no late reading")?.on = true;
        if let Some(m) = s.middle.as_mut() {
            m.on = true;
        }
        Ok(s)
    }

    /// The hand-model reading (late or middle) of `spec`, switched on, at `d`;
    /// before either applies, the late reading as it stands (Task 59's harness
    /// read any decision it was given the late way).
    fn late_at(spec: &ReviewSpec, d: &Decision) -> Result<(ReviewSpec, LateReading), String> {
        let spec = Self::late_on(spec)?;
        let late = match reading_at(&spec, d.discards) {
            Some(late) => late,
            None => spec.late.clone().expect("a late reading"),
        };
        Ok((spec, late))
    }

    /// The late reading's review from every part's rows of [`Reading::Late`].
    pub fn merge_late(
        &self,
        spec: &ReviewSpec,
        d: &Decision,
        rows: &[f64],
    ) -> Result<Reviewed, String> {
        let (_, late) = Self::late_at(spec, d)?;
        let round = self
            .reading(spec, d, Reading::Late)?
            .merge_parts(&d.state, &d.forced, rows)?;
        Ok(late_from(&late, &round))
    }

    /// `n` layouts drawn by the hand model for the decision (the draws of the
    /// late reading without its round); returns the tiles left in the walls, so
    /// the work is kept.
    pub fn late_draws(&self, d: &Decision, n: usize) -> Result<usize, String> {
        let sampler = WorldSampler::Hand {
            model: Arc::clone(self.hand()?),
            net: Arc::clone(&self.net),
            tries: HAND_TRIES,
            redraws: HAND_REDRAWS,
        };
        let seat = d.state.current_player().expect("a decision");
        let mut rng = ChaCha8Rng::seed_from_u64(d.seed);
        Ok((0..n)
            .map(|_| {
                sample_world_from(&d.state, seat, &sampler, &mut rng)
                    .0
                    .wall_remaining()
            })
            .sum())
    }

    /// The decision of a benchmark position line. Errors when a win is legal
    /// there (evreview and the study's scorer leave those out).
    pub fn decision(position: &str, seed: u64) -> Result<Decision, String> {
        let v: serde_json::Value = serde_json::from_str(position).map_err(|e| e.to_string())?;
        let p = Position::from_json(&v)?;
        let mut state = State::from_wall(RuleSet::default(), p.wall.clone());
        for &a in &p.actions {
            if !state.legal_actions_vec().contains(&a) {
                return Err(format!("position {}: {a} is not legal", p.id));
            }
            state.apply(a);
        }
        let legal = state.legal_actions_vec();
        if legal.len() < 2 {
            return Err(format!("position {}: no choice to make", p.id));
        }
        if legal
            .iter()
            .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
        {
            return Err(format!("position {}: a win is legal", p.id));
        }
        Ok(Decision {
            id: p.id,
            discards: p.discards,
            state,
            forced: legal.clone(),
            legal,
            seed: keyed(seed, p.id as u64, 0, 77),
        })
    }

    fn reading(
        &self,
        spec: &ReviewSpec,
        d: &Decision,
        reading: Reading,
    ) -> Result<NetSearch, String> {
        if reading == Reading::Second {
            return second_pass_search(spec, &self.net, Some(&self.belief), d.seed, None, None);
        }
        if reading == Reading::Late {
            let (spec, late) = Self::late_at(spec, d)?;
            return late_search(&spec, &late, &self.net, self.hand()?, d.seed, None, None);
        }
        let (d4, full) = review_searches(spec, &self.net, Some(&self.belief), d.seed)?;
        match reading {
            Reading::D4 => d4.ok_or("this review has no look-ahead".to_string()),
            _ => Ok(full),
        }
    }

    /// Worker `part` of `parts`' rows of one reading (`NetSearch::analyse_part`).
    pub fn part(
        &self,
        spec: &ReviewSpec,
        d: &Decision,
        reading: Reading,
        part: usize,
        parts: usize,
    ) -> Result<Vec<f64>, String> {
        if part >= parts {
            return Err(format!("part {part} of {parts}"));
        }
        if reading == Reading::Second && !self.needs_second(d) {
            return Ok(Vec::new());
        }
        Ok(self
            .reading(spec, d, reading)?
            .analyse_part(&d.state, &d.forced, part, parts))
    }

    /// The review from every part's rows of each reading (`d4` empty for a
    /// reference without the look-ahead).
    pub fn merge(
        &self,
        spec: &ReviewSpec,
        d: &Decision,
        d4_rows: &[f64],
        full_rows: &[f64],
    ) -> Result<Reviewed, String> {
        let (d4, full) = review_searches(spec, &self.net, Some(&self.belief), d.seed)?;
        let d4 = match d4 {
            Some(s) => Some(s.merge_parts(&d.state, &d.forced, d4_rows)?),
            None => None,
        };
        let full = full.merge_parts(&d.state, &d.forced, full_rows)?;
        Ok(review_from(spec, d4.as_ref(), Some(&full)))
    }

    /// Whether the decision's second pass has a move to play: a scored move
    /// beside the network's first choice (the human left it).
    pub fn needs_second(&self, d: &Decision) -> bool {
        let scores = self.net.scores(&d.state, &d.legal);
        let first = (0..d.legal.len())
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .map(|i| d.legal[i]);
        d.forced.iter().any(|&a| Some(a) != first)
    }

    /// [`Reviewer::merge`] with the second pass's rows: the human's move (every
    /// scored move outside the first choice) read from the network's round
    /// (`second_pass_from`). The first pass's review when the decision needs
    /// no second pass.
    pub fn merge_second(
        &self,
        spec: &ReviewSpec,
        d: &Decision,
        d4_rows: &[f64],
        full_rows: &[f64],
        second_rows: &[f64],
    ) -> Result<Reviewed, String> {
        let first = self.merge(spec, d, d4_rows, full_rows)?;
        if !self.needs_second(d) {
            return Ok(first);
        }
        let round = self.reading(spec, d, Reading::Second)?.merge_parts(
            &d.state,
            &d.forced,
            second_rows,
        )?;
        Ok(second_pass_from(spec, &first, &d.forced, &round))
    }

    /// The decision as the app reviews it: the network's top moves and the
    /// human's move. The benchmark does not say which move was played, so the
    /// network's fourth choice stands in (a move outside its top three, as the
    /// study priced it: four scored moves).
    pub fn as_in_the_app(&self, mut d: Decision) -> Decision {
        let scores = self.net.scores(&d.state, &d.legal);
        let mut order: Vec<usize> = (0..d.legal.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        d.forced = order.get(3).map(|&i| d.legal[i]).into_iter().collect();
        d
    }

    /// `n` value reads of the decision's state (the unit cost of the
    /// look-ahead's leaf). Returns a sum of outputs so the work is kept.
    pub fn value_reads(&self, d: &Decision, n: usize) -> f64 {
        (0..n)
            .map(|_| f64::from(self.net.forward_state(&d.state)[0]))
            .sum()
    }

    /// `playouts` fast-bot play-outs to the end from the decision (the true
    /// layout, as the cost does not depend on which); returns the moves chosen.
    pub fn fast_choices(&self, d: &Decision, playouts: usize) -> usize {
        let seat = d.state.current_player().expect("a decision");
        let rollout = Rollout::for_seat(seat);
        let mut rng = ChaCha8Rng::seed_from_u64(d.seed);
        let mut legal = Vec::new();
        let mut moves = 0;
        for _ in 0..playouts {
            let mut s = d.state.clone();
            while s.current_player().is_some() {
                s.legal_actions(&mut legal);
                let a = rollout.choose(&s, &legal, &mut rng);
                s.apply(a);
                moves += 1;
            }
        }
        moves
    }
}

/// A review as JSON: every move's EV, percentage and grade, best EV first.
pub fn reviewed_json(id: usize, r: &Reviewed) -> String {
    let moves: Vec<serde_json::Value> = r
        .moves
        .iter()
        .map(|m| {
            serde_json::json!({
                "move": m.action.code(), "ev": m.ev, "loss": m.loss,
                "percent": m.percent, "grade": m.grade,
            })
        })
        .collect();
    serde_json::json!({
        "id": id, "moves": moves, "network": r.network.code(),
        "best": r.best().action.code(), "complete": r.complete,
    })
    .to_string()
}
