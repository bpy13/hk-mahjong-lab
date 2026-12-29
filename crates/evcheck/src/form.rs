//! The whole-hand form as one routine: a seat's hand read up to one of its
//! decisions, with a figure for every legal move at each of them (plan
//! 2026-11-16 Task 104; study `docs/study-results/2026-12-23-move-ev.md`).
//!
//! Before its first stretch the form states the per-move model's figures. A
//! stretch has passes of its own: each starts new at the stretch's first
//! decision and is carried from one decision to the next ([`crate::carry`]).
//! At a decision a pass joins its lines into guessed deals, and every legal
//! move is played to the hand's end in each deal, with value reads on the way
//! ([`crate::readings`]). A move's figure is the mean over the deals and the
//! passes ([`figures`]).
//!
//! The routine reads the real deal only for what the seat saw. The stretches,
//! their sizes, the tables and the story a guessed deal carries ([`Past`]) are
//! settings, so another form of the family needs no new code. The random
//! numbers are keyed by the hand's number, the pass and the layout: a decision
//! asked for alone reads what it reads within the whole hand, and the passes
//! can run in any order or side by side ([`Form::jobs`]).
//!
//! Nothing here is used by the app.

use crate::carry::{At, Cut, Joined, Pass, PassCfg, SeatTable, TableAt, Tables};
use crate::hands::{assemble, PopCfg};
use crate::layouts::{layout_digits, layout_world};
use crate::readings::{
    net_marks_all_by, round3, search_seed, to_observer, world_rng, Cost, Players, Reading, Row,
};
use crate::{keyed, Model, Record};
use mahjong_games::Game;
use mahjong_hk::{Action, Event, RuleSet, State};
use mahjong_search::{EvNet, EvRule, HandModel, LeafValue, Mlp, PairNet};
use mahjong_tiles::Tile;
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::sync::{Arc, OnceLock};
use web_time::Instant;

/// Whose story of the hand a guessed deal carries. A story says how each tile
/// was thrown, just drawn or from the hand, and a network may read that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Past {
    /// The real record's, with the guessed hands put in ([`layout_world`]).
    /// It holds how the other seats really threw their tiles, which the owner
    /// ruled nobody is supposed to tell (2026-11-20).
    Record,
    /// The guess's own: the deal is replayed from its first tile, as the
    /// answer key's are.
    Guess,
}

/// A stretch of the hand and what the form does at each decision in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stretch {
    /// Its decisions have this many discards or more (up to the next
    /// stretch's).
    pub from: usize,
    pub passes: usize,
    /// The guessed deals a pass joins and plays at a decision.
    pub layouts: usize,
    /// A play-out reads the value network after each of these many discards
    /// (rising; may be empty).
    pub depths: Vec<usize>,
    /// The one of `depths` that states the gaps between the moves. `None`: the
    /// play-outs' ends state them.
    pub gaps: Option<usize>,
    /// The seed of its passes.
    pub seed: u64,
}

impl std::str::FromStr for Stretch {
    type Err = String;

    /// `24:3x48@12`: from the 24th discard on 3 passes of 48 layouts, the gaps
    /// read after 12 discards (without `@12` the ends state them).
    fn from_str(text: &str) -> Result<Stretch, String> {
        let bad = || format!("bad stretch {text:?}: FROM:PASSESxLAYOUTS[@DEPTH]");
        let num = |x: &str| x.parse::<usize>().map_err(|_| bad());
        let (from, size) = text.split_once(':').ok_or_else(bad)?;
        let (size, gaps) = match size.split_once('@') {
            Some((size, depth)) => (size, Some(num(depth)?)),
            None => (size, None),
        };
        let (passes, layouts) = size.split_once('x').ok_or_else(bad)?;
        Ok(Stretch {
            from: num(from)?,
            passes: num(passes)?,
            layouts: num(layouts)?,
            depths: gaps.into_iter().collect(),
            gaps,
            seed: 1,
        })
    }
}

/// The stretches of plan Task 103's form (and of Task 105's), as text.
pub const STRETCHES: &str = "24:3x48@12,36:3x64@12,48:5x128";

/// Stretches from text ([`STRETCHES`]): each as [`Stretch::from_str`] reads
/// it, with the seeds 1, 2, 3 in turn.
pub fn parse_stretches(text: &str) -> Result<Vec<Stretch>, String> {
    text.split(',')
        .zip(1..)
        .map(|(t, seed)| Ok(Stretch { seed, ..t.parse()? }))
        .collect()
}

/// The settings of a form.
#[derive(Clone, Debug)]
pub struct FormCfg {
    /// The stretches, by rising start. Decisions before the first are the
    /// per-move model's ([`Nets::early`]).
    pub stretches: Vec<Stretch>,
    /// The passes' settings; `cut_from` is each stretch's own start.
    pub pass: PassCfg,
    pub past: Past,
    /// The seed of the play-outs and of the undrawn tiles' order.
    pub read_seed: u64,
}

impl FormCfg {
    /// The form with these stretches: the pass settings of plan Tasks 103 and
    /// 105, and guessed deals that carry their own story.
    pub fn new(stretches: Vec<Stretch>) -> FormCfg {
        let pop = PopCfg {
            n: 256,
            replace: 8,
            retime: 4,
            ess: 0.5,
            last: 2,
            steps: 60,
            swap: 4,
        };
        FormCfg {
            stretches,
            pass: PassCfg {
                pop,
                step: pop,
                eps: 0.2,
                shape: 0.4,
                adapt: true,
                marks: false,
                table_offers: true,
                table_start: true,
                cut_from: 0,
            },
            past: Past::Guess,
            read_seed: 1,
        }
    }

    /// Whether a form can be run with these settings.
    pub fn check(&self) -> Result<(), String> {
        let starts: Vec<usize> = self.stretches.iter().map(|s| s.from).collect();
        let rising = |x: &[usize]| x.windows(2).all(|w| w[0] < w[1]);
        if !rising(&starts) {
            return Err("the stretches must start at rising discards".into());
        }
        for s in &self.stretches {
            if s.passes == 0
                || s.layouts == 0
                || !rising(&s.depths)
                || s.gaps.is_some_and(|g| !s.depths.contains(&g))
            {
                return Err(format!("a bad stretch: {s:?}"));
            }
        }
        Ok(())
    }
}

/// Where a pass's tables of the other seats' hands come from.
#[derive(Clone, Copy)]
pub enum TableSource<'a> {
    None,
    /// A tables file's ([`crate::carry::parse_tables`]).
    Stored(&'a Tables),
    /// The engine's hand model on the input row of a network with its inputs.
    Engine {
        model: &'a HandModel,
        net: &'a Mlp,
    },
}

/// The networks of a form.
#[derive(Clone, Copy)]
pub struct Nets<'a> {
    /// Prices the guessed hands.
    pub pricer: &'a Model,
    /// Plays every seat of a play-out.
    pub player: &'a Model,
    /// Read on the way ([`Stretch::depths`]).
    pub leaf: &'a LeafValue,
    pub tables: TableSource<'a>,
    /// The per-move model of the decisions before the first stretch.
    pub early: Option<&'a EvRule>,
}

/// A form's networks as their files give them; [`Networks::nets`] lends them.
pub struct Networks {
    player: Model,
    pricer: Model,
    value: Arc<Mlp>,
    leaf: LeafValue,
    hand_model: Option<HandModel>,
    early: Option<EvRule>,
}

impl Networks {
    /// `player` plays every seat of a play-out, `pair` prices the guessed hands
    /// and `value` is read on the way.
    pub fn new(player: Mlp, pair: PairNet, value: Mlp) -> Result<Networks, String> {
        let (player, value) = (Model::new(Arc::new(player)), Arc::new(value));
        Ok(Networks {
            // (the hands are the same as the plain way's, bit for bit)
            pricer: player.with_pair(pair).with_lean(2),
            player,
            // (the depth is the leaf search's own: a reading here takes none)
            leaf: LeafValue::new(Arc::clone(&value), 1)?,
            value,
            hand_model: None,
            early: None,
        })
    }

    /// Takes the tables from `model`, on the input row of the value network.
    pub fn set_hand_model(&mut self, model: HandModel) -> Result<(), String> {
        if model.input_len() != self.value.input_len() {
            return Err("the hand model reads another input row than the value network".into());
        }
        self.hand_model = Some(model);
        Ok(())
    }

    /// Takes the per-move model of the decisions before the first stretch.
    pub fn set_early(&mut self, ev: EvNet) -> Result<(), String> {
        self.early = Some(EvRule::new(Arc::clone(&self.value), Arc::new(ev), 0.0)?);
        Ok(())
    }

    /// The networks for a [`Form`]. `tables`, a file's, stand before the hand
    /// model's.
    pub fn nets<'a>(&'a self, tables: Option<&'a Tables>) -> Nets<'a> {
        Nets {
            pricer: &self.pricer,
            player: &self.player,
            leaf: &self.leaf,
            tables: match (tables, &self.hand_model) {
                (Some(t), _) => TableSource::Stored(t),
                (None, Some(model)) => TableSource::Engine {
                    model,
                    net: &self.value,
                },
                (None, None) => TableSource::None,
            },
            early: self.early.as_ref(),
        }
    }
}

/// A hand up to a decision of the seat that is to act after `actions`.
#[derive(Clone, Copy)]
pub struct Hand<'a> {
    /// The hand's number: it keys the random numbers and the stored tables.
    pub id: u64,
    pub rules: RuleSet,
    /// The real deal, read only for what the seat saw.
    pub wall: &'a [Tile],
    /// Every seat's actions so far.
    pub actions: &'a [Action],
}

impl Hand<'_> {
    /// The seat to act, and every decision it had up to here with a choice of
    /// moves, this one last: the actions played before it and the state.
    pub fn decisions(&self) -> Result<(usize, Vec<(usize, State)>), String> {
        let seat = Record::new(self.rules, self.wall, self.actions)?.observer;
        let mut s = State::from_wall(self.rules, self.wall.to_vec());
        let mut out = Vec::new();
        for upto in 0..=self.actions.len() {
            if s.current_player() == Some(seat) && s.legal_actions_vec().len() >= 2 {
                out.push((upto, s.clone()));
            }
            if let Some(&a) = self.actions.get(upto) {
                s.apply(a);
            }
        }
        Ok((seat, out))
    }

    /// The number of the tables at the decision after `actions` actions
    /// ([`Tables`]).
    pub fn table_id(&self, actions: usize) -> usize {
        self.id as usize * 100_000 + actions
    }
}

/// One decision of the seat.
pub struct Decision<'a> {
    /// The actions played before it, and the discards among them.
    pub actions: usize,
    pub discards: usize,
    /// The legal moves, which the figures are for.
    pub moves: Vec<Action>,
    /// A win is on offer: the form states no figure, as the answer key.
    pub win: bool,
    /// Whether figures are asked for here.
    pub asked: bool,
    /// The stretch it lies in (`None`: before the first).
    pub stretch: Option<usize>,
    state: State,
    /// The other seats' tables here ([`Form::table`]).
    table: OnceLock<Option<Cow<'a, [SeatTable]>>>,
}

/// What the form states at a decision.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    Figures {
        /// A figure in points for each legal move ([`Decision::moves`]).
        moves: Vec<f64>,
        /// The passes that read nothing here, and why: the figures are the
        /// others' mean.
        failed: Vec<String>,
    },
    /// A win is on offer.
    Win,
    /// Why there is no figure.
    Failed(String),
}

/// What a pass read at a decision.
pub struct Read {
    /// The guessed deals.
    pub joined: Joined,
    /// For each deal the play-out of each move.
    pub rows: Vec<Row>,
    /// What the play-outs cost.
    pub cost: Cost,
    /// The seconds the deals and their play-outs took, of the decision's.
    pub seconds: f64,
}

/// One pass over a stretch.
pub struct PassRun {
    pub stretch: usize,
    /// The pass's number in the stretch.
    pub number: usize,
    /// At each decision of the stretch that figures are asked for (its place
    /// in [`Form::decisions`]): what was read, or why nothing was.
    pub reads: Vec<(usize, Result<Read, String>)>,
    /// The pass with its counters ([`Pass::report`]).
    pub pass: Pass,
    /// The decisions it came to, in turn, and the seconds each took.
    pub steps: Vec<(usize, f64)>,
}

impl PassRun {
    pub fn seconds(&self) -> f64 {
        self.steps.iter().map(|(_, s)| s).sum()
    }
}

/// What a pass gives the answers.
pub struct Given<'r> {
    pub stretch: usize,
    /// The pass's number in the stretch.
    pub number: usize,
    /// At each decision that figures are asked for (its place in
    /// [`Form::decisions`]): its deals' play-outs, or why it has none.
    pub reads: Vec<(usize, Result<&'r [Row], &'r str>)>,
}

/// The form at work on one hand (module docs).
pub struct Form<'a> {
    hand: Hand<'a>,
    cfg: &'a FormCfg,
    nets: Nets<'a>,
    /// The seat whose hand is read.
    pub seat: usize,
    /// Its decisions, oldest first.
    pub decisions: Vec<Decision<'a>>,
}

impl<'a> Form<'a> {
    /// The form for `hand`, with figures at every decision of its seat
    /// (`every`) or at the last one only.
    pub fn new(
        hand: Hand<'a>,
        cfg: &'a FormCfg,
        nets: Nets<'a>,
        every: bool,
    ) -> Result<Form<'a>, String> {
        cfg.check()?;
        if cfg.past == Past::Guess {
            let hands = matches!(nets.tables, TableSource::Engine { model, .. } if !model.blind());
            let readers = [
                (cfg.pass.marks, "the pricing of the guessed hands"),
                (hands, "the hand model"),
                (nets.early.is_some_and(|e| !e.blind()), "the per-move model"),
            ];
            if let Some((_, reader)) = readers.iter().find(|(reads, _)| *reads) {
                return Err(format!(
                    "{reader} reads how the other seats threw their tiles"
                ));
            }
        }
        let (seat, states) = hand.decisions()?;
        let last = states.len() - 1;
        let decisions = states
            .into_iter()
            .enumerate()
            .map(|(i, (actions, state))| {
                let discards = state
                    .events()
                    .iter()
                    .filter(|e| matches!(e, Event::Discard { .. }))
                    .count();
                let moves = state.legal_actions_vec();
                Decision {
                    actions,
                    discards,
                    win: moves
                        .iter()
                        .any(|a| matches!(a, Action::Win | Action::SelfDrawnWin)),
                    moves,
                    asked: every || i == last,
                    stretch: cfg.stretches.iter().rposition(|s| s.from <= discards),
                    state,
                    table: OnceLock::new(),
                }
            })
            .collect();
        Ok(Form {
            hand,
            cfg,
            nets,
            seat,
            decisions,
        })
    }

    /// The passes the asked decisions need, as (stretch, number) for
    /// [`Form::pass`]. None depends on another.
    pub fn jobs(&self) -> Vec<(usize, usize)> {
        (0..self.cfg.stretches.len())
            .filter(|&s| self.decisions.iter().any(|d| d.read_in(s)))
            .flat_map(|s| (0..self.cfg.stretches[s].passes).map(move |n| (s, n)))
            .collect()
    }

    /// The other seats' tables at `d`: taken when a pass first comes there,
    /// then kept for the other passes.
    fn table<'d>(&self, d: &'d Decision<'a>) -> Option<&'d [SeatTable]> {
        let take = || match self.nets.tables {
            TableSource::None => None,
            TableSource::Stored(t) => t
                .get(&self.hand.table_id(d.actions))
                .map(|t| Cow::Borrowed(t.as_slice())),
            TableSource::Engine { model, net } => {
                let table = model.table(&net.encode_input(&d.state));
                Some(Cow::Owned(table.to_vec()))
            }
        };
        d.table.get_or_init(take).as_deref()
    }

    /// Runs pass `number` of a stretch over the stretch's decisions up to the
    /// last one that figures are asked for.
    pub fn pass(&self, stretch: usize, number: usize) -> PassRun {
        let s = &self.cfg.stretches[stretch];
        let cfg = PassCfg {
            cut_from: s.from,
            ..self.cfg.pass
        };
        let mut pass = Pass::new(s.seed, self.hand.id, number as u64);
        let (mut reads, mut steps) = (Vec::new(), Vec::new());
        let end = self.decisions.iter().rposition(|d| d.read_in(stretch));
        for (i, d) in self.decisions.iter().enumerate() {
            if d.stretch != Some(stretch) || Some(i) > end {
                continue;
            }
            let t = Instant::now();
            let at = At {
                rules: self.hand.rules,
                wall: self.hand.wall,
                actions: &self.hand.actions[..d.actions],
                observer: self.seat,
                index: i,
                last: false,
                table: match self.nets.tables {
                    TableSource::None => TableAt::Unused,
                    _ => self.table(d).map_or(TableAt::Missing, TableAt::At),
                },
            };
            if d.read_in(stretch) {
                let got = pass.step(&at, &cfg, self.nets.pricer, |cut, rng| {
                    self.read(s, number, d, cut, rng)
                });
                reads.push((i, got.unwrap_or_else(|stop| Err(stop.to_string()))));
            } else {
                // (a stop leaves the lines waiting for the next decision)
                let _ = pass.step(&at, &cfg, self.nets.pricer, |_, _| ());
            }
            steps.push((i, t.elapsed().as_secs_f64()));
        }
        PassRun {
            stretch,
            number,
            reads,
            pass,
            steps,
        }
    }

    /// Joins the lines of `cut` into the pass's deals and plays every move of
    /// `d` out in each. Layout, wall order and play-outs take the random
    /// numbers `evgrid` gives layout `number * layouts + j` of the position.
    fn read(
        &self,
        s: &Stretch,
        number: usize,
        d: &Decision,
        cut: &Cut<'_>,
        mut rng: ChaCha8Rng,
    ) -> Result<Read, String> {
        let t = Instant::now();
        let joined = cut
            .join(s.layouts, &mut rng)
            .ok_or("no three hands fit together")?;
        let key = |c: u64| keyed(self.cfg.read_seed, self.hand.id, 0, c);
        let mut cost = Cost::new(s.depths.len());
        let mut rows = Vec::with_capacity(s.layouts);
        for (j, (ix, digits)) in joined.picks.iter().zip(&joined.hands).enumerate() {
            let l = number * s.layouts + j;
            let mut rng = world_rng(search_seed(key(77)), l);
            let world = match self.cfg.past {
                Past::Record => layout_world(&d.state, self.seat, digits, &mut rng).ok(),
                Past::Guess => assemble(cut.rec, cut.base, &cut.seats, cut.picked(ix), &mut rng)
                    .and_then(|wall| cut.rec.state_in(&wall)),
            }
            .ok_or_else(|| format!("layout {l} is no deal of this hand"))?;
            debug_assert_eq!(&layout_digits(&world, self.seat), digits, "layout {l}");
            let seed = key(2000 + l as u64);
            // (in a claim window the seats before this one declare first)
            let (start, choices) = to_observer(&world, self.seat, self.nets.player, seed);
            rows.push(net_marks_all_by(
                &start,
                choices,
                self.seat,
                &d.moves,
                Players::one(self.nets.player),
                self.nets.leaf,
                seed,
                &s.depths,
                true,
                &mut cost,
            ));
        }
        Ok(Read {
            joined,
            rows,
            cost,
            seconds: t.elapsed().as_secs_f64(),
        })
    }

    /// What the form states at every asked decision (its place in
    /// [`Form::decisions`]). A pass that read nothing at a decision is left
    /// out there ([`Answer::Figures`]).
    ///
    /// # Panics
    /// Panics unless `runs` holds every pass of [`Form::jobs`] once.
    pub fn answers(&self, runs: &[PassRun]) -> Vec<(usize, Answer)> {
        let given = runs.iter().map(|run| Given {
            stretch: run.stretch,
            number: run.number,
            reads: run
                .reads
                .iter()
                .map(|(i, read)| match read {
                    Ok(read) => (*i, Ok(read.rows.as_slice())),
                    Err(why) => (*i, Err(why.as_str())),
                })
                .collect(),
        });
        self.answers_from(given.collect())
            .expect("every pass of the form, once")
    }

    /// [`Form::answers`] from passes that ran elsewhere, in any order: the
    /// figures are the same, bit for bit. A pass may give the mean of its
    /// deals ([`mean_row`]) in their place. An error unless they are this
    /// hand's passes, every one of them once.
    pub fn answers_from(&self, mut given: Vec<Given>) -> Result<Vec<(usize, Answer)>, String> {
        given.sort_by_key(|g| (g.stretch, g.number));
        let are: Vec<_> = given.iter().map(|g| (g.stretch, g.number)).collect();
        if are != self.jobs() {
            return Err(format!("the passes {are:?} are not {:?}", self.jobs()));
        }
        self.decisions
            .iter()
            .enumerate()
            .filter(|(_, d)| d.asked)
            .map(|(i, d)| Ok((i, self.answer(i, d, &given)?)))
            .collect()
    }

    /// The answers as JSON, an object for each decision.
    pub fn json(&self, answers: &[(usize, Answer)]) -> Vec<Value> {
        let of = |(i, answer): &(usize, Answer)| {
            let d = &self.decisions[*i];
            let moves: Vec<u16> = d.moves.iter().map(|a| a.code()).collect();
            let mut v = json!({
                "actions": d.actions, "discards": d.discards, "moves": moves, "stretch": d.stretch,
            });
            match answer {
                Answer::Figures { moves, failed } => {
                    v["figures"] = json!(moves.iter().map(|&x| round3(x)).collect::<Vec<f64>>());
                    if !failed.is_empty() {
                        v["failed"] = json!(failed);
                    }
                }
                Answer::Win => v["win_legal"] = json!(true),
                Answer::Failed(why) => v["error"] = json!(why),
            }
            v
        };
        answers.iter().map(of).collect()
    }

    fn answer(&self, i: usize, d: &Decision, given: &[Given]) -> Result<Answer, String> {
        if d.win {
            return Ok(Answer::Win);
        }
        let Some(stretch) = d.stretch else {
            let Some(early) = self.nets.early else {
                return Ok(Answer::Failed("no per-move model was given".into()));
            };
            let all = early.figures(&d.state);
            let of = |a: &Action| f64::from(all[usize::from(a.code())]);
            return Ok(Answer::Figures {
                moves: d.moves.iter().map(of).collect(),
                failed: Vec::new(),
            });
        };
        let (mut passes, mut failed) = (Vec::new(), Vec::new());
        for g in given.iter().filter(|g| g.stretch == stretch) {
            match g.reads.iter().find(|(at, _)| *at == i) {
                Some((_, Ok(rows))) if rows.first().is_some_and(|r| r.len() == d.moves.len()) => {
                    passes.push(*rows)
                }
                Some((_, Err(why))) => failed.push(format!("pass {}: {why}", g.number)),
                _ => return Err(format!("pass {} is not of this hand", g.number)),
            }
        }
        if passes.is_empty() {
            return Ok(Answer::Failed(failed.join("; ")));
        }
        let s = &self.cfg.stretches[stretch];
        let gaps = s.gaps.and_then(|g| s.depths.iter().position(|&x| x == g));
        Ok(Answer::Figures {
            moves: figures(&passes, gaps),
            failed,
        })
    }

    /// Every pass in turn, then the answers.
    pub fn run(&self) -> Vec<(usize, Answer)> {
        let runs: Vec<PassRun> = self
            .jobs()
            .into_iter()
            .map(|(stretch, number)| self.pass(stretch, number))
            .collect();
        self.answers(&runs)
    }
}

impl Decision<'_> {
    /// Whether the passes of `stretch` play deals out here.
    fn read_in(&self, stretch: usize) -> bool {
        self.asked && !self.win && self.stretch == Some(stretch)
    }
}

/// Each move's figure from its play-outs, `passes[pass][deal][move]`: the mean
/// end over a pass's deals, then over the passes. With `gaps` (a value read's
/// place among the depths) the ends state only the mean over the moves, and
/// that read's means state how the moves lie about it.
pub fn figures(passes: &[&[Row]], gaps: Option<usize>) -> Vec<f64> {
    let passes: Vec<Row> = passes.iter().map(|deals| mean_row(deals)).collect();
    let moves = mean_row(&passes);
    let end = |m: &Reading| m.1.expect("a play-out to the end");
    let ends: Vec<f64> = moves.iter().map(end).collect();
    let Some(k) = gaps else {
        return ends;
    };
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let reads: Vec<f64> = moves.iter().map(|m| m.0[k]).collect();
    let up = mean(&ends) - mean(&reads);
    reads.iter().map(|r| r + up).collect()
}

/// The mean of some deals: for each move the mean of every read and of the
/// end (`None` unless every deal was played to its end).
pub fn mean_row(deals: &[Row]) -> Row {
    let n = deals.len() as f64;
    let moves = deals.first().map_or(0, |deal| deal.len());
    let of_move = |m: usize| -> Reading {
        let read = |k: usize| deals.iter().map(|deal| deal[m].0[k]).sum::<f64>() / n;
        let ends: Option<f64> = deals.iter().map(|deal| deal[m].1).sum();
        let reads = (0..deals[0][m].0.len()).map(read).collect();
        (reads, ends.map(|sum| sum / n))
    };
    (0..moves).map(of_move).collect()
}
