//! A move's play-outs in a guessed deal and the value reads along them: the
//! network's readings of `evgrid` (study of 2026-12-13) as library code, so
//! that the tool and the whole-hand routine run the same code (plan 2026-11-16
//! Task 104).
//!
//! A play-out starts where the observer is to act ([`to_observer`]). Every
//! seat's moves are a model's, sampled at temperature 1 with uniform numbers
//! keyed by the seat's own count of choices ([`Players`]). The value head is
//! read at the observer's first decision after a given number of discards
//! ([`Marks`]), and a play-out can go on to the hand's end
//! ([`net_plans_all_by`], [`net_marks_by`]).
//!
//! Nothing here is used by the app.

use crate::playout::unit;
use crate::{keyed, Model};
use mahjong_games::Game;
use mahjong_hk::{Action, Event, State};
use mahjong_search::LeafValue;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use web_time::Instant;

/// The seed `ranked_with` hands the search (`crates/app-api/src/solver.rs`,
/// `search(.., seed ^ 0x5EED, ..)`).
pub fn search_seed(seed: u64) -> u64 {
    seed ^ 0x5EED
}

/// The world generator of determinization `i` (`NetSearch::sample`,
/// `crates/search/src/netsearch.rs`).
pub fn world_rng(seed: u64, i: usize) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// The state where the observer is to act, reached from `state` as
/// `playout::play_move` reaches the observer's first decision, with each seat's
/// count of choices so far (as `to_observer` of `src/bin/evsplit.rs`).
pub fn to_observer(state: &State, observer: usize, model: &Model, seed: u64) -> (State, [u64; 4]) {
    let mut s = state.clone();
    let mut legal = Vec::new();
    let mut choices = [0u64; 4];
    loop {
        let p = s
            .current_player()
            .expect("the hand goes on to the observer's decision");
        if p == observer {
            return (s, choices);
        }
        s.legal_actions(&mut legal);
        let a = if legal.len() == 1 {
            legal[0]
        } else {
            let u = unit(keyed(seed, p as u64, choices[p], 31));
            choices[p] += 1;
            model.choose_at(&s, &legal, u)
        };
        s.apply(a);
    }
}

// ----- one play-out, read at every depth -------------------------------------------------

/// Who plays the seats of the network's play-outs: `all` every seat, but the
/// observer's own moves `own` when one is given (`play_net=`, `play_own=`).
#[derive(Clone, Copy)]
pub struct Players<'a> {
    pub all: &'a Model,
    pub own: Option<&'a Model>,
}

impl<'a> Players<'a> {
    /// One model in every seat.
    pub fn one(model: &'a Model) -> Players<'a> {
        Players {
            all: model,
            own: None,
        }
    }

    /// Whether seat `p`'s moves are the observer's own model's.
    pub fn is_own(&self, p: usize, observer: usize) -> bool {
        self.own.is_some() && p == observer
    }

    /// The model that plays seat `p`.
    pub fn of(&self, p: usize, observer: usize) -> &'a Model {
        match self.own {
            Some(own) if p == observer => own,
            _ => self.all,
        }
    }
}

/// What a family of play-outs cost.
#[derive(Clone, Debug, Default)]
pub struct Cost {
    /// Play-outs made.
    pub playouts: u64,
    /// Choices made in all (bot moves for `fast`, network calls for `net`).
    pub choices: u64,
    /// Of `choices`, the observer's own made by another model than the other
    /// seats' (`play_own=1`).
    pub own_choices: u64,
    /// Of `choices`, the observer's own that a plan made (`plans_file=`): no
    /// network call was paid for them.
    pub planned: u64,
    /// Per depth: the choices made before its reading (or before the hand's end).
    pub choices_to: Vec<u64>,
    /// Value-head readings made.
    pub reads: u64,
    /// Per depth: the play-outs whose hand ended before the reading.
    pub ended: Vec<u64>,
    /// Seconds spent choosing and moving.
    pub play_s: f64,
    /// Seconds spent reading the value head.
    pub read_s: f64,
}

impl Cost {
    /// No play-out yet, for `depths` readings a play-out.
    pub fn new(depths: usize) -> Cost {
        Cost {
            choices_to: vec![0; depths],
            ended: vec![0; depths],
            ..Cost::default()
        }
    }
    /// The counts as the tools write them.
    pub fn json(&self) -> Value {
        json!({
            "playouts": self.playouts, "choices": self.choices, "choices_to": self.choices_to,
            "own_choices": self.own_choices, "planned": self.planned,
            "reads": self.reads, "ended": self.ended,
            "play_s": self.play_s, "read_s": self.read_s,
        })
    }
}

/// The readings of one play-out under way.
pub struct Marks<'a> {
    leaf: &'a LeafValue,
    depths: &'a [usize],
    /// The seat read for.
    pub seat: usize,
    /// The readings made so far, one a depth.
    pub values: Vec<f64>,
    /// The last reading and the choice count it was made at: two depths met in
    /// the same state share one reading.
    last: Option<(u64, f64)>,
    /// Seconds spent in single readings ([`Marks::read`]).
    pub read_s: f64,
}

impl<'a> Marks<'a> {
    /// No reading yet: `seat`'s value at each of `depths` (increasing).
    pub fn new(leaf: &'a LeafValue, depths: &'a [usize], seat: usize) -> Marks<'a> {
        Marks {
            leaf,
            depths,
            seat,
            values: Vec::with_capacity(depths.len()),
            last: None,
            read_s: 0.0,
        }
    }

    /// Whether every depth was read.
    pub fn done(&self) -> bool {
        self.values.len() == self.depths.len()
    }

    /// Whether [`Marks::read`] would ask the value head in this state: a
    /// depth is due and no reading was made at this choice count.
    pub fn due(&self, player: usize, discards: usize, choices: u64) -> bool {
        !self.done()
            && discards >= self.depths[self.values.len()]
            && player == self.seat
            && !matches!(self.last, Some((at, _)) if at == choices)
    }

    /// Reads every depth that `state` (with `player` to act after `discards`
    /// discards and `choices` choices) is the leaf of.
    pub fn read(
        &mut self,
        state: &State,
        player: usize,
        discards: usize,
        choices: u64,
        cost: &mut Cost,
    ) {
        while !self.done() && discards >= self.depths[self.values.len()] && player == self.seat {
            let v = match self.last {
                Some((at, v)) if at == choices => v,
                _ => {
                    let t = Instant::now();
                    let v = self.leaf.points(state, self.seat);
                    self.read_s += t.elapsed().as_secs_f64();
                    cost.reads += 1;
                    self.last = Some((choices, v));
                    v
                }
            };
            cost.choices_to[self.values.len()] += choices;
            self.values.push(v);
        }
    }

    /// The hand ended after `choices` choices with `points` for the seat: every
    /// depth not yet read takes the real points.
    pub fn end(&mut self, points: f64, choices: u64, cost: &mut Cost) {
        while !self.done() {
            cost.choices_to[self.values.len()] += choices;
            cost.ended[self.values.len()] += 1;
            self.values.push(points);
        }
    }
}

/// One play-out of a family played in step ([`net_plans_all_by`], and the
/// fast bots' `fast_marks_all` of `evgrid`).
pub struct Run<'a> {
    /// The play-out's state.
    pub s: State,
    pub marks: Marks<'a>,
    /// Each seat's count of choices so far: they key its uniform numbers.
    pub seat_choices: [u64; 4],
    /// Discards and choices made in the play-out.
    pub discards: usize,
    pub choices: u64,
    /// Still being played.
    pub live: bool,
    /// The fast bots' generator (unused by the network's play-outs).
    pub rng: Option<ChaCha8Rng>,
    /// A discard the observer means to make at its next discard and has not
    /// made yet ([`net_plans_all_by`]).
    pub plan: Option<Action>,
    /// The planned discard was made.
    pub thrown: bool,
}

/// Makes every reading the live runs are due for in their states, those of
/// the value head together ([`LeafValue::points_batch`]): each run then reads
/// its depths as [`Marks::read`] would, with the value it would have found.
/// Returns the seconds spent reading.
pub fn read_due(runs: &mut [Run<'_>], leaf: &LeafValue, cost: &mut Cost) -> f64 {
    let t = Instant::now();
    let due: Vec<usize> = (0..runs.len())
        .filter(|&i| {
            let r = &runs[i];
            r.live
                && r.s
                    .current_player()
                    .is_some_and(|p| r.marks.due(p, r.discards, r.choices))
        })
        .collect();
    if !due.is_empty() {
        let items: Vec<(&State, usize)> = due
            .iter()
            .map(|&i| (&runs[i].s, runs[i].marks.seat))
            .collect();
        let values = leaf.points_batch(&items);
        for (&i, v) in due.iter().zip(values) {
            let r = &mut runs[i];
            r.marks.last = Some((r.choices, v));
            cost.reads += 1;
        }
    }
    let read_s = t.elapsed().as_secs_f64();
    for r in runs.iter_mut().filter(|r| r.live) {
        if let Some(p) = r.s.current_player() {
            r.marks.read(&r.s, p, r.discards, r.choices, cost);
        }
    }
    read_s
}

/// A move's play-out: its value reads, one a depth, and the hand's end where it
/// was played to it.
pub type Reading = (Vec<f64>, Option<f64>);

/// A layout's play-outs, one for each move.
pub type Row = Vec<Reading>;

/// The end of a family played in step: each run's readings (the real points
/// for the depths its hand ended before) and, with `full`, its real points.
pub fn finish_all(runs: Vec<Run<'_>>, observer: usize, full: bool, cost: &mut Cost) -> Row {
    runs.into_iter()
        .map(|mut r| {
            let end = r.s.result().map(|x| x.deltas[observer] as f64);
            if let Some(points) = end {
                r.marks.end(points, r.choices, cost);
            }
            cost.playouts += 1;
            cost.choices += r.choices;
            (r.marks.values, if full { end } else { None })
        })
        .collect()
}

/// The network's play-outs after each of `moves`, in step so that their
/// network calls (moves and readings) go through together: the readings of
/// [`net_marks_by`] after each move, bit for bit (each play-out's uniform
/// numbers are keyed by its own choices, so the order across play-outs changes
/// nothing). The seats are played by `players`; the value head read is
/// `leaf`'s. Each model's moves go through its network together.
#[allow(clippy::too_many_arguments)]
pub fn net_marks_all_by(
    state: &State,
    seat_choices: [u64; 4],
    observer: usize,
    moves: &[Action],
    players: Players<'_>,
    leaf: &LeafValue,
    seed: u64,
    depths: &[usize],
    full: bool,
    cost: &mut Cost,
) -> Row {
    let pairs: Vec<(Action, Option<Action>)> = moves.iter().map(|&mv| (mv, None)).collect();
    net_plans_all_by(
        state,
        seat_choices,
        observer,
        &pairs,
        players,
        leaf,
        seed,
        depths,
        full,
        cost,
    )
    .into_iter()
    .map(|(marks, end, _)| (marks, end))
    .collect()
}

/// A planned play-out: its readings, its end (with `full`) and whether its
/// planned tile was thrown.
pub type PlanRun = (Vec<f64>, Option<f64>, bool);

/// [`net_marks_all_by`] with the observer's next discard fixed ahead in the
/// play-outs that name one: `pairs` are a first move and a plan, "this move
/// now, that tile at my next discard" (`playout::play_move_plan` with a plan
/// of one step, on the same uniform numbers). The planned tile is thrown at
/// the observer's first later choice where it is legal and no win is; while
/// it waits the observer passes a pung or kong of that very tile. Every
/// other move is the players'. A play-out with no plan is the plain one, bit
/// for bit, and a planned one runs alike until the plan acts.
///
/// Each play-out: its readings, its end with `full`, and whether its planned
/// tile was thrown. A move the plan makes counts in `choices` (the states
/// stay told apart) and in `cost.planned` (no network call was paid).
#[allow(clippy::too_many_arguments)]
pub fn net_plans_all_by(
    state: &State,
    seat_choices: [u64; 4],
    observer: usize,
    pairs: &[(Action, Option<Action>)],
    players: Players<'_>,
    leaf: &LeafValue,
    seed: u64,
    depths: &[usize],
    full: bool,
    cost: &mut Cost,
) -> Vec<PlanRun> {
    assert_eq!(state.current_player(), Some(observer), "the observer acts");
    let t0 = Instant::now();
    let mut runs: Vec<Run> = pairs
        .iter()
        .map(|&(mv, plan)| {
            let mut s = state.clone();
            s.apply(mv);
            Run {
                s,
                marks: Marks::new(leaf, depths, observer),
                seat_choices,
                discards: 0,
                choices: 0,
                live: true,
                rng: None,
                plan,
                thrown: false,
            }
        })
        .collect();
    let mut read_s = 0.0;
    loop {
        for r in runs.iter_mut() {
            r.live = r.live && r.s.current_player().is_some();
        }
        if !runs.iter().any(|r| r.live) {
            break;
        }
        read_s += read_due(&mut runs, leaf, cost);
        // The moves: a single legal one at once, the others through the
        // network together.
        let mut asks: Vec<(usize, Vec<Action>, f64, bool)> = Vec::new();
        for (i, r) in runs.iter_mut().enumerate() {
            if !r.live {
                continue;
            }
            if r.marks.done() && !full {
                r.live = false;
                continue;
            }
            let p = r.s.current_player().expect("live");
            let legal = r.s.legal_actions_vec();
            if legal.len() == 1 {
                if matches!(legal[0], Action::Discard(_)) {
                    r.discards += 1;
                }
                r.s.apply(legal[0]);
                continue;
            }
            let u = unit(keyed(seed, p as u64, r.seat_choices[p], 31));
            r.seat_choices[p] += 1;
            r.choices += 1;
            // The plan's move, if this choice is its own.
            if let (true, Some(t)) = (p == observer, r.plan) {
                let win = legal
                    .iter()
                    .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin));
                let claims_it = matches!(
                    r.s.events().last(),
                    Some(Event::Discard { tile, .. }) if Action::Discard(*tile) == t
                ) && legal.contains(&Action::Pass)
                    && legal
                        .iter()
                        .any(|a| matches!(a, Action::Pung | Action::ClaimKong));
                let made = if win {
                    None
                } else if legal.contains(&t) {
                    r.plan = None;
                    r.thrown = true;
                    r.discards += 1;
                    Some(t)
                } else if claims_it {
                    Some(Action::Pass)
                } else {
                    None
                };
                if let Some(a) = made {
                    cost.planned += 1;
                    r.s.apply(a);
                    continue;
                }
            }
            let own = players.is_own(p, observer);
            cost.own_choices += u64::from(own);
            asks.push((i, legal, u, own));
        }
        let mut chosen: Vec<Option<Action>> = vec![None; asks.len()];
        for mine in [false, true] {
            let idx: Vec<usize> = (0..asks.len()).filter(|&k| asks[k].3 == mine).collect();
            if idx.is_empty() {
                continue;
            }
            let model = match players.own {
                Some(own) if mine => own,
                _ => players.all,
            };
            let items: Vec<(&State, &[Action], f64)> = idx
                .iter()
                .map(|&k| (&runs[asks[k].0].s, asks[k].1.as_slice(), asks[k].2))
                .collect();
            for (&k, a) in idx.iter().zip(model.choose_at_batch(&items)) {
                chosen[k] = Some(a);
            }
        }
        for ((i, _, _, _), a) in asks.iter().zip(chosen) {
            let a = a.expect("every ask answered");
            let r = &mut runs[*i];
            if matches!(a, Action::Discard(_)) {
                r.discards += 1;
            }
            r.s.apply(a);
        }
    }
    let thrown: Vec<bool> = runs.iter().map(|r| r.thrown).collect();
    let out = finish_all(runs, observer, full, cost);
    cost.read_s += read_s;
    cost.play_s += t0.elapsed().as_secs_f64() - read_s;
    out.into_iter()
        .zip(thrown)
        .map(|((marks, end), thrown)| (marks, end, thrown))
        .collect()
}

/// The network's play-out after `mv` (`playout::play_move`'s keyed uniform
/// numbers; `seat_choices` as [`to_observer`] returned them with `state`): its
/// reading at each of `depths` and, with `full`, the hand's real points
/// (otherwise the play-out stops at the deepest reading). The seats are
/// played by `players`; the value head read is `leaf`'s.
#[allow(clippy::too_many_arguments)]
pub fn net_marks_by(
    state: &State,
    mut seat_choices: [u64; 4],
    observer: usize,
    mv: Action,
    players: Players<'_>,
    leaf: &LeafValue,
    seed: u64,
    depths: &[usize],
    full: bool,
    cost: &mut Cost,
) -> Reading {
    assert_eq!(state.current_player(), Some(observer), "the observer acts");
    let t0 = Instant::now();
    let mut marks = Marks::new(leaf, depths, observer);
    let mut s = state.clone();
    s.apply(mv);
    let mut legal = Vec::new();
    let (mut discards, mut choices) = (0usize, 0u64);
    while let Some(p) = s.current_player() {
        marks.read(&s, p, discards, choices, cost);
        if marks.done() && !full {
            break;
        }
        s.legal_actions(&mut legal);
        let a = if legal.len() == 1 {
            legal[0]
        } else {
            let u = unit(keyed(seed, p as u64, seat_choices[p], 31));
            seat_choices[p] += 1;
            choices += 1;
            cost.own_choices += u64::from(players.is_own(p, observer));
            players.of(p, observer).choose_at(&s, &legal, u)
        };
        if matches!(a, Action::Discard(_)) {
            discards += 1;
        }
        s.apply(a);
    }
    let end = s.result().map(|r| r.deltas[observer] as f64);
    if let Some(points) = end {
        marks.end(points, choices, cost);
    }
    cost.playouts += 1;
    cost.choices += choices;
    cost.read_s += marks.read_s;
    cost.play_s += t0.elapsed().as_secs_f64() - marks.read_s;
    (marks.values, if full { end } else { None })
}

/// `x` to three decimals.
pub fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// `rows[layout][move]` of one reading out of `all[layout][move] = (readings, end)`.
fn column(all: &[Row], k: Option<usize>) -> Value {
    json!(all
        .iter()
        .map(|row| row
            .iter()
            .map(|(marks, end)| round3(match k {
                Some(k) => marks[k],
                None => end.expect("a play-out to the end"),
            }))
            .collect::<Vec<f64>>())
        .collect::<Vec<_>>())
}

/// The readings of a source: one column a depth over the first `read_n` layouts
/// (the others read no depth, `read_layouts`), and with `full` the hand's end
/// over all of them.
pub fn readings_json(all: &[Row], depths: &[usize], full: bool, read_n: usize) -> Value {
    let mut obj = serde_json::Map::new();
    let read = &all[..all.len().min(read_n)];
    for (k, d) in depths.iter().enumerate() {
        obj.insert(format!("d{d}"), column(read, Some(k)));
    }
    if full {
        obj.insert("full".into(), column(all, None));
    }
    Value::Object(obj)
}
