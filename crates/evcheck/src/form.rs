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
    net_marks_all_by, search_seed, to_observer, world_rng, Cost, Players, Reading, Row,
};
use crate::{keyed, Model, Record};
use mahjong_games::Game;
use mahjong_hk::{Action, Event, RuleSet, State};
use mahjong_search::{EvRule, HandModel, LeafValue, Mlp};
use mahjong_tiles::Tile;
use rand_chacha::ChaCha8Rng;
use std::borrow::Cow;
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
    table: Option<Cow<'a, [SeatTable]>>,
}

/// What the form states at a decision.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    /// A figure in points for each legal move ([`Decision::moves`]).
    Figures(Vec<f64>),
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
    pub seconds: f64,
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
        if let TableSource::Engine { model, .. } = nets.tables {
            if cfg.past == Past::Guess && !model.blind() {
                return Err("the hand model reads how the other seats threw their tiles".into());
            }
        }
        let (seat, states) = hand.decisions()?;
        let last = states.len() - 1;
        let mut decisions: Vec<Decision> = states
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
                    table: None,
                }
            })
            .collect();
        // The tables serve every pass of a stretch: taken once.
        for s in 0..cfg.stretches.len() {
            let end = decisions.iter().rposition(|d| d.read_in(s));
            for d in decisions.iter_mut().take(end.map_or(0, |e| e + 1)) {
                if d.stretch == Some(s) {
                    d.table = match nets.tables {
                        TableSource::None => None,
                        TableSource::Stored(t) => t
                            .get(&hand.table_id(d.actions))
                            .map(|t| Cow::Borrowed(t.as_slice())),
                        TableSource::Engine { model, net } => {
                            let table = model.table(&net.encode_input(&d.state));
                            Some(Cow::Owned(table.to_vec()))
                        }
                    };
                }
            }
        }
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

    /// Runs pass `number` of a stretch over the stretch's decisions up to the
    /// last one that figures are asked for.
    pub fn pass(&self, stretch: usize, number: usize) -> PassRun {
        let t = Instant::now();
        let s = &self.cfg.stretches[stretch];
        let cfg = PassCfg {
            cut_from: s.from,
            ..self.cfg.pass
        };
        let mut pass = Pass::new(s.seed, self.hand.id, number as u64);
        let mut reads = Vec::new();
        let end = self.decisions.iter().rposition(|d| d.read_in(stretch));
        for (i, d) in self.decisions.iter().enumerate() {
            if d.stretch != Some(stretch) || Some(i) > end {
                continue;
            }
            let at = At {
                rules: self.hand.rules,
                wall: self.hand.wall,
                actions: &self.hand.actions[..d.actions],
                observer: self.seat,
                index: i,
                last: false,
                table: match (&self.nets.tables, &d.table) {
                    (TableSource::None, _) => TableAt::Unused,
                    (_, None) => TableAt::Missing,
                    (_, Some(t)) => TableAt::At(t),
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
        }
        PassRun {
            stretch,
            number,
            reads,
            pass,
            seconds: t.elapsed().as_secs_f64(),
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
        Ok(Read { joined, rows, cost })
    }

    /// What the form states at every asked decision (its place in
    /// [`Form::decisions`]), from the passes of [`Form::jobs`]. A pass that
    /// read nothing at a decision is left out there.
    pub fn answers(&self, runs: &[PassRun]) -> Vec<(usize, Answer)> {
        self.decisions
            .iter()
            .enumerate()
            .filter(|(_, d)| d.asked)
            .map(|(i, d)| (i, self.answer(i, d, runs)))
            .collect()
    }

    fn answer(&self, i: usize, d: &Decision, runs: &[PassRun]) -> Answer {
        if d.win {
            return Answer::Win;
        }
        let Some(stretch) = d.stretch else {
            let Some(early) = self.nets.early else {
                return Answer::Failed("no per-move model was given".into());
            };
            let all = early.figures(&d.state);
            let of = |a: &Action| f64::from(all[usize::from(a.code())]);
            return Answer::Figures(d.moves.iter().map(of).collect());
        };
        let mut passes = Vec::new();
        let mut why = "no pass was run";
        for (at, read) in runs
            .iter()
            .filter(|r| r.stretch == stretch)
            .flat_map(|r| &r.reads)
        {
            match read {
                Ok(read) if *at == i => passes.push(read.rows.as_slice()),
                Err(e) if *at == i => why = e,
                _ => {}
            }
        }
        if passes.is_empty() {
            return Answer::Failed(why.to_string());
        }
        let s = &self.cfg.stretches[stretch];
        let gaps = s.gaps.and_then(|g| s.depths.iter().position(|&x| x == g));
        Answer::Figures(figures(&passes, gaps))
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
    let mean = |x: Vec<f64>| x.iter().sum::<f64>() / x.len() as f64;
    let means = |of: &dyn Fn(&Reading) -> f64| -> Vec<f64> {
        let pass_mean = |deals: &[Row], m: usize| mean(deals.iter().map(|x| of(&x[m])).collect());
        (0..passes[0][0].len())
            .map(|m| mean(passes.iter().map(|deals| pass_mean(deals, m)).collect()))
            .collect()
    };
    let ends = means(&|x| x.1.expect("a play-out to the end"));
    let Some(k) = gaps else {
        return ends;
    };
    let reads = means(&|x| x.0[k]);
    let up = mean(ends) - mean(reads.clone());
    reads.iter().map(|r| r + up).collect()
}
