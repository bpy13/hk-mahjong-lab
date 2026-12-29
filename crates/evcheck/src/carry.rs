//! A carried pass as one object: the other seats' guessed hands kept from one
//! decision of a hand to the next (`evkey cmd=carry`; plan 2026-11-16 Tasks 80,
//! 93 and 104; study `docs/study-results/2026-12-23-move-ev.md`).
//!
//! A pass is one family of lines ([`Line`]) for each of the three other seats.
//! [`Pass::step`] takes it to a decision of the observer. A seat with lines
//! from the last decision plays them forward ([`Seat::carry`]); a seat without
//! lines draws new ones ([`Seat::population`]). At the decision the three
//! seats' lines are joined into whole layouts ([`Cut::join`]).
//!
//! A step hands the caller a copy of the pass's generator for the join. So a
//! pass that goes on to a later decision draws there what a pass run only to
//! that decision draws: one pass serves every decision of a hand, and each
//! decision's layouts are those of `evkey cmd=carry` for a position there.
//!
//! Nothing here reads a hidden tile of the real deal. The record is cut at the
//! decision and its wall is replaced by a free layout before anything is drawn
//! ([`Record::free_layout`]).

use crate::hands::{
    join, unseen_now, Base, Factors, Guide, HandDist, Kept, Line, Op, PopCfg, PopStats, Seat,
};
use crate::{keyed, Model, Record};
use mahjong_hk::{Action, Event, RuleSet};
use mahjong_tiles::{Tile, TileCounts, NUM_KINDS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Map, Value};
use std::collections::HashMap;

/// The hand model's chances for one seat: for each tile kind, of holding 0 to
/// 4 copies.
pub type SeatTable = [[f64; 5]; NUM_KINDS];

/// The hand model's tables at the decisions of hands: for a decision's number
/// (`id * 100_000 + the actions played before it`), the three other seats'
/// tables (the seat after the player, across, before).
pub type Tables = HashMap<usize, Vec<SeatTable>>;

/// The tables of a file's text: one JSON line a decision, `id` and `p` (the
/// 510 chances, seat by seat, kind by kind, counts 0 to 4).
pub fn parse_tables(text: &str) -> Result<Tables, String> {
    let mut out = Tables::new();
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(l).map_err(|e| e.to_string())?;
        let id = v["id"].as_u64().ok_or("a table line without id")? as usize;
        let p = v["p"].as_array().ok_or("a table line without p")?;
        if p.len() != 3 * NUM_KINDS * 5 {
            return Err("a table line of the wrong length".to_string());
        }
        let mut seats = vec![[[0.0; 5]; NUM_KINDS]; 3];
        for (i, x) in p.iter().enumerate() {
            seats[i / (NUM_KINDS * 5)][(i / 5) % NUM_KINDS][i % 5] = x.as_f64().unwrap_or(0.0);
        }
        out.insert(id, seats);
    }
    Ok(out)
}

/// The log of the sum of `exp(x)`.
pub fn log_sum_exp(x: &[f64]) -> f64 {
    let top = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !top.is_finite() {
        return top;
    }
    top + x.iter().map(|v| (v - top).exp()).sum::<f64>().ln()
}

/// The effective number of draws behind log weights `lw`.
pub fn ess(lw: &[f64]) -> f64 {
    if lw.is_empty() {
        return 0.0;
    }
    let a = log_sum_exp(lw);
    let b = log_sum_exp(&lw.iter().map(|v| 2.0 * v).collect::<Vec<_>>());
    (2.0 * a - b).exp()
}

/// The guide of [`Seat::population`] over hands of `size` tiles. Its first
/// part: the table's chances of each kind's count, mixed kind by kind with
/// the plain chances at `eps` (the plain chances alone with no table). The
/// other parts, `shape` of the whole between them (0: none), lean the same
/// chances toward the hands a product of kinds seldom draws: pairs and sets,
/// one suit with honours (three parts), and one of each terminal and honour.
/// They only say where the first hands come from; the population's weights
/// take their pull off again.
pub fn guide_of(
    table: Option<&SeatTable>,
    unseen: &TileCounts,
    size: usize,
    eps: f64,
    shape: f64,
) -> Option<Guide> {
    let total = unseen.total().max(1) as f64;
    let p = (size as f64 / total).clamp(1e-6, 1.0 - 1e-6);
    let mut t = [[0.0f64; 5]; NUM_KINDS];
    for k in 0..NUM_KINDS {
        let r = (unseen.0[k] as usize).min(4);
        // The plain chance of holding c of the r hidden copies.
        let mut plain = [0.0f64; 5];
        let mut choose = 1.0f64;
        for (c, x) in plain.iter_mut().enumerate().take(r + 1) {
            *x = choose * p.powi(c as i32) * (1.0 - p).powi((r - c) as i32);
            choose = choose * (r - c) as f64 / (c + 1) as f64;
        }
        let sum: f64 = table.map_or(0.0, |t| t[k].iter().take(r + 1).sum());
        for c in 0..=r {
            let model = match table {
                Some(t) if sum > 0.0 => t[k][c] / sum,
                _ => plain[c],
            };
            t[k][c] = (1.0 - eps) * model + eps * plain[c];
        }
    }
    let first = HandDist::new(&t, unseen, size)?;
    let mut parts = vec![(1.0 - shape, first)];
    if shape > 0.0 {
        let lean = |f: &dyn Fn(usize) -> [f64; 5]| -> Option<HandDist> {
            let mut t2 = t;
            for (k, row) in t2.iter_mut().enumerate() {
                let m = f(k);
                for (x, y) in row.iter_mut().zip(m) {
                    *x *= y;
                }
            }
            HandDist::new(&t2, unseen, size)
        };
        let mut shaped: Vec<(f64, Option<HandDist>)> = Vec::new();
        // Pairs and sets.
        shaped.push((3.0, lean(&|_| [1.0, 0.15, 2.5, 6.0, 1.0])));
        // One suit and honours.
        for suit in 0..3usize {
            shaped.push((
                1.0,
                lean(&|k| {
                    if k >= 27 || k / 9 == suit {
                        [1.0, 1.5, 1.5, 1.5, 1.0]
                    } else {
                        [1.0, 0.05, 0.01, 0.001, 0.0001]
                    }
                }),
            ));
        }
        // One of each terminal and honour.
        if size >= 13 {
            shaped.push((
                1.0,
                lean(&|k| {
                    if Tile::from_index(k as u8).is_terminal_or_honour() {
                        [0.3, 3.0, 1.5, 0.2, 0.05]
                    } else {
                        [1.0, 0.05, 0.01, 0.001, 0.0001]
                    }
                }),
            ));
        }
        let sum: f64 = shaped.iter().filter(|s| s.1.is_some()).map(|s| s.0).sum();
        for (w, d) in shaped {
            if let Some(d) = d {
                parts.push((shape * w / sum, d));
            }
        }
    }
    Guide::new(parts)
}

/// The three other seats' concealed hands of one layout as 102 digits: the
/// seat after the observer, the one across and the one before; for each, the
/// count of each of the 34 tile kinds. `evgrid` and `evdanger` read such
/// layouts with `layouts_dir` ([`crate::layouts`]).
pub fn hand_digits(lines: [&Line; 3]) -> String {
    lines
        .iter()
        .flat_map(|l| l.hand.0)
        .map(|c| char::from(b'0' + c))
        .collect()
}

/// Settings of a [`Pass`].
#[derive(Clone, Copy, Debug)]
pub struct PassCfg {
    /// The population of a seat that has no lines yet, or lost them all.
    pub pop: PopCfg,
    /// The carried step: lines kept, and the tries a line after a fresh draw.
    pub step: PopCfg,
    /// The share of the plain chances in a guide ([`guide_of`]).
    pub eps: f64,
    /// The share of the shaped parts in a guide ([`guide_of`]; 0: none).
    pub shape: f64,
    /// Whether a step prices the kinds a kept draw may have been
    /// ([`Seat::adapt`]).
    pub adapt: bool,
    /// Whether the records read how a discard was thrown
    /// ([`Record::without_marks`] otherwise).
    pub marks: bool,
    /// Whether a carried step's tries offer tiles by the hand model's table.
    pub table_offers: bool,
    /// Whether a seat's new lines start from the table.
    pub table_start: bool,
    /// Decisions with fewer discards are stepped over (0: none).
    pub cut_from: usize,
}

/// The hand model's table at a decision, for [`Pass::step`].
#[derive(Clone, Copy)]
pub enum TableAt<'a> {
    /// The pass reads no tables.
    Unused,
    /// The pass reads tables and there is none for this decision.
    Missing,
    /// The three other seats' tables: after the observer, across, before.
    At(&'a [SeatTable]),
}

/// A decision of the observer for [`Pass::step`]: the hand dealt from `wall`
/// after `actions`.
#[derive(Clone, Copy)]
pub struct At<'a> {
    pub rules: RuleSet,
    /// The real deal. A step reads it only for what the observer saw.
    pub wall: &'a [Tile],
    /// The actions played before the decision.
    pub actions: &'a [Action],
    pub observer: usize,
    /// The decision's number among the observer's choices of the hand
    /// ([`crate::hands::earlier_choices`]; the decision asked for comes after
    /// them). It keys the free layout.
    pub index: usize,
    /// The decision asked for: it is never stepped over for
    /// [`PassCfg::cut_from`].
    pub last: bool,
    pub table: TableAt<'a>,
}

/// Why [`Pass::step`] reached no lines to join at a decision.
#[derive(Clone, Debug, PartialEq)]
pub enum Stop {
    /// The record cannot be cut here (a win was passed, say). The lines wait
    /// for the next decision.
    Record(String),
    /// Another seat is to act here. The lines wait.
    Observer,
    /// The decision lies before the pass's start ([`PassCfg::cut_from`]).
    Early,
    /// No layout fits the public facts. The lines wait.
    Layout,
    /// No base layout was found. The lines wait.
    Base(String),
    /// This seat has no guide (`true`: none for its new lines). The pass has
    /// ended: every later step is refused.
    Guide(usize, bool),
    /// Every hand of this seat died. The other seats keep their lines, and
    /// this seat draws new ones at the next decision.
    Dead(usize),
    /// An earlier step ended the pass.
    Ended,
}

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Stop::Record(why) | Stop::Base(why) => f.write_str(why),
            Stop::Observer => f.write_str("another seat is to act"),
            Stop::Early => f.write_str("the decision lies before the pass's start"),
            Stop::Layout => f.write_str("no layout fits the public facts"),
            Stop::Guide(seat, _) => write!(f, "no guide for seat {seat}"),
            Stop::Dead(seat) => write!(f, "every hand of seat {seat} died"),
            Stop::Ended => f.write_str("an earlier step ended the pass"),
        }
    }
}

/// What one seat's sampler did at a decision.
#[derive(Clone, Copy, Debug)]
pub struct SeatReport {
    pub seat: usize,
    /// The seat's concealed tiles.
    pub size: usize,
    /// `carried`, `fresh` or `dead`.
    pub how: &'static str,
    /// The seat's network calls at this decision.
    pub evals: usize,
    /// Its lines, and the effective number of them ([`ess`]).
    pub lines: usize,
    pub lines_eff: f64,
    pub stats: PopStats,
}

/// What a pass did at one decision.
#[derive(Clone, Debug)]
pub struct CutReport {
    /// The actions played before the decision, and the discards among them.
    pub actions: usize,
    pub discards: usize,
    pub seats: Vec<SeatReport>,
}

/// A pass at a decision: the record cut there (its wall a free layout), the
/// base layout and the three other seats' lines.
pub struct Cut<'a> {
    pub rec: &'a Record,
    pub base: &'a Base,
    /// The three other seats' samplers: after the observer, across, before.
    pub seats: [Seat<'a>; 3],
    /// Each seat's lines, and each line's log count.
    pub lines: [Vec<Line>; 3],
    pub logw: [Vec<f64>; 3],
    /// The tiles hidden from the observer.
    pub unseen: TileCounts,
}

/// Layouts joined from a cut's lines ([`Cut::join`]).
#[derive(Clone, Debug)]
pub struct Joined {
    /// Each layout's line of each seat.
    pub picks: Vec<[usize; 3]>,
    /// The effective number of triples the draw was spread over.
    pub triples: f64,
    /// Each layout's hands as 102 digits ([`hand_digits`]).
    pub hands: Vec<String>,
    /// Each layout's log weight: the sum of its lines' log factors.
    pub logw: Vec<f64>,
}

impl Cut<'_> {
    /// The lines of a layout's picks.
    pub fn picked(&self, ix: &[usize; 3]) -> [&Line; 3] {
        [
            &self.lines[0][ix[0]],
            &self.lines[1][ix[1]],
            &self.lines[2][ix[2]],
        ]
    }

    /// `count` layouts, the three seats' lines joined ([`join`]). `None`: no
    /// three lines fit together.
    pub fn join<R: Rng + ?Sized>(&self, count: usize, rng: &mut R) -> Option<Joined> {
        let (picks, triples) = join(
            &self.unseen,
            [&self.lines[0], &self.lines[1], &self.lines[2]],
            [&self.logw[0], &self.logw[1], &self.logw[2]],
            count,
            rng,
        )?;
        let mut hands = Vec::with_capacity(picks.len());
        let mut logw = Vec::with_capacity(picks.len());
        for ix in &picks {
            let lines = self.picked(ix);
            hands.push(hand_digits(lines));
            logw.push(lines.iter().map(|x| x.log_like).sum());
        }
        Some(Joined {
            picks,
            triples,
            hands,
            logw,
        })
    }
}

/// One carried pass of a hand (module docs).
pub struct Pass {
    seed: u64,
    id: u64,
    half: u64,
    rng: ChaCha8Rng,
    /// Each seat's lines of the last decision reached, with its script there.
    kept: [Option<(Vec<Kept>, Vec<Op>)>; 3],
    factors: [Factors; 3],
    was_unseen: TileCounts,
    ended: bool,
    /// What the pass did at each decision it reached, oldest first.
    pub cuts: Vec<CutReport>,
    /// The seats' network calls so far.
    pub calls: usize,
    /// Seats that drew new lines, and seats that played their lines forward.
    pub fresh_runs: usize,
    pub carried_steps: usize,
    /// Decisions reached with a table, and without one though the pass reads
    /// tables.
    pub table_cuts: usize,
    pub no_table_cuts: usize,
}

impl Pass {
    /// Pass number `half` of hand `id` under `seed`: the generators of
    /// `evkey cmd=carry` for half `half` of position `id`.
    pub fn new(seed: u64, id: u64, half: u64) -> Pass {
        Pass {
            seed,
            id,
            half,
            rng: ChaCha8Rng::seed_from_u64(keyed(seed, id, half, 21)),
            kept: [None, None, None],
            factors: Default::default(),
            was_unseen: TileCounts([0; NUM_KINDS]),
            ended: false,
            cuts: Vec::new(),
            calls: 0,
            fresh_runs: 0,
            carried_steps: 0,
            table_cuts: 0,
            no_table_cuts: 0,
        }
    }

    /// Takes the pass to the decision `at`. With lines for all three seats,
    /// `then` sees the cut and a copy of the pass's generator, and its answer
    /// is handed back; the pass's own generator is not moved by what `then`
    /// draws. Otherwise the reason ([`Stop`]).
    pub fn step<T>(
        &mut self,
        at: &At<'_>,
        cfg: &PassCfg,
        pricer: &Model,
        then: impl FnOnce(&Cut<'_>, ChaCha8Rng) -> T,
    ) -> Result<T, Stop> {
        if self.ended {
            return Err(Stop::Ended);
        }
        // A choice the record cannot be cut at (a win was passed, say) is
        // stepped over: the lines wait for the next one.
        let rec = Record::new(at.rules, at.wall, at.actions).map_err(Stop::Record)?;
        let mut rec = if cfg.marks { rec } else { rec.without_marks() };
        if rec.observer != at.observer {
            return Err(Stop::Observer);
        }
        let discards = rec
            .events
            .iter()
            .filter(|e| matches!(e, Event::Discard { .. }))
            .count();
        // A late start steps over the earlier decisions (plan Task 93).
        if !at.last && cfg.cut_from > 0 && discards < cfg.cut_from {
            return Err(Stop::Early);
        }
        // No hidden tile of the real deal from here on.
        let mut r0 = ChaCha8Rng::seed_from_u64(keyed(
            self.seed,
            self.id,
            self.half * 4096 + at.index as u64,
            7,
        ));
        match rec.free_layout(&mut r0, 20_000) {
            Some(w) => rec.wall = w,
            None => return Err(Stop::Layout),
        }
        let base = Base::new(&rec, &mut self.rng).map_err(Stop::Base)?;
        let unseen = unseen_now(&rec);
        // The hand model's table at this decision (plan Task 93).
        let table = match at.table {
            TableAt::Unused => None,
            TableAt::Missing => {
                self.no_table_cuts += 1;
                None
            }
            TableAt::At(t) => {
                self.table_cuts += 1;
                Some(t)
            }
        };
        let mut seats: Vec<Seat> = Vec::with_capacity(3);
        let mut lines: Vec<Vec<Line>> = Vec::with_capacity(3);
        let mut logw: Vec<Vec<f64>> = Vec::with_capacity(3);
        let mut reports = Vec::with_capacity(3);
        let mut dead = None;
        for rel in 1..4usize {
            let s = (at.observer + rel) % 4;
            let tab = table.map(|t| &t[rel - 1]);
            let Some(guide) = guide_of(
                tab.filter(|_| cfg.table_offers),
                &unseen,
                base.size[s],
                cfg.eps,
                cfg.shape,
            ) else {
                self.ended = true;
                return Err(Stop::Guide(s, false));
            };
            // The guide of a seat's new lines, where it is not the tries' own.
            let first_guide = if cfg.table_start == cfg.table_offers {
                None
            } else {
                match guide_of(
                    tab.filter(|_| cfg.table_start),
                    &unseen,
                    base.size[s],
                    cfg.eps,
                    cfg.shape,
                ) {
                    Some(g) => Some(g),
                    None => {
                        self.ended = true;
                        return Err(Stop::Guide(s, true));
                    }
                }
            };
            let first_guide = first_guide.as_ref().unwrap_or(&guide);
            let mut seat = Seat::with_factors(
                &rec,
                pricer,
                &base,
                s,
                std::mem::take(&mut self.factors[rel - 1]),
            );
            seat.adapt = cfg.adapt;
            let carried = match &self.kept[rel - 1] {
                Some((k, old)) => seat.carry(
                    k,
                    old,
                    &self.was_unseen,
                    &unseen,
                    &guide,
                    &cfg.step,
                    &mut self.rng,
                ),
                None => None,
            };
            let (l, w, st, how) = match carried {
                Some((l, w, st)) => {
                    self.carried_steps += 1;
                    (l, w, st, "carried")
                }
                None => match seat.population(first_guide, &unseen, &cfg.pop, &mut self.rng) {
                    Some((l, st)) => {
                        self.fresh_runs += 1;
                        let w = vec![0.0; l.len()];
                        (l, w, st, "fresh")
                    }
                    None => {
                        dead.get_or_insert(s);
                        (Vec::new(), Vec::new(), PopStats::default(), "dead")
                    }
                },
            };
            self.calls += seat.stats.evals;
            reports.push(SeatReport {
                seat: s,
                size: base.size[s],
                how,
                evals: seat.stats.evals,
                lines: l.len(),
                lines_eff: ess(&w),
                stats: st,
            });
            self.kept[rel - 1] = (!l.is_empty()).then(|| {
                (
                    l.iter().zip(&w).map(|(l, &w)| Kept::new(l, w)).collect(),
                    base.scripts[s].clone(),
                )
            });
            seats.push(seat);
            lines.push(l);
            logw.push(w);
        }
        self.was_unseen = unseen;
        self.cuts.push(CutReport {
            actions: at.actions.len(),
            discards,
            seats: reports,
        });
        let Ok(seats): Result<[Seat; 3], _> = seats.try_into() else {
            unreachable!("three seats");
        };
        let Ok(lines): Result<[Vec<Line>; 3], _> = lines.try_into() else {
            unreachable!("three seats");
        };
        let Ok(logw): Result<[Vec<f64>; 3], _> = logw.try_into() else {
            unreachable!("three seats");
        };
        let cut = Cut {
            rec: &rec,
            base: &base,
            seats,
            lines,
            logw,
            unseen,
        };
        let out = match dead {
            Some(s) => Err(Stop::Dead(s)),
            None => Ok(then(&cut, self.rng.clone())),
        };
        // The factors priced here serve the same seat at the next decision.
        for (rel, seat) in cut.seats.into_iter().enumerate() {
            self.factors[rel] = seat.into_factors();
        }
        out
    }

    /// [`Pass::step`], then `count` layouts joined there ([`Cut::join`]).
    /// `Ok(None)`: no three lines fit together.
    pub fn layouts(
        &mut self,
        at: &At<'_>,
        cfg: &PassCfg,
        pricer: &Model,
        count: usize,
    ) -> Result<Option<Joined>, Stop> {
        self.step(at, cfg, pricer, |cut, mut rng| cut.join(count, &mut rng))
    }

    /// The pass's counters as the tools write them; with `tables` those of the
    /// decisions with a table and without one too.
    pub fn report(&self, tables: bool) -> Map<String, Value> {
        let cuts: Vec<Value> = self
            .cuts
            .iter()
            .map(|c| {
                let seats: Vec<Value> = c
                    .seats
                    .iter()
                    .map(|s| {
                        let st = &s.stats;
                        json!({
                            "seat": s.seat, "size": s.size, "how": s.how, "evals": s.evals,
                            "lines": s.lines, "lines_eff": s.lines_eff, "distinct": st.distinct,
                            "resampled": st.resamples, "ess_before": st.min_ess, "log_z": st.log_z,
                            "rep_tried": st.rep_tried, "rep_ok": st.rep_ok,
                            "time_tried": st.time_tried, "time_ok": st.time_ok,
                            "swap_tried": st.swap_tried, "swap_ok": st.swap_ok,
                            "thrown": st.thrown, "held": st.held, "held_weight": st.held_weight,
                        })
                    })
                    .collect();
                json!({ "actions": c.actions, "discards": c.discards, "seats": seats })
            })
            .collect();
        let mut out = Map::new();
        out.insert("cuts".into(), json!(cuts));
        out.insert("calls".into(), json!(self.calls));
        out.insert("fresh_runs".into(), json!(self.fresh_runs));
        out.insert("carried_steps".into(), json!(self.carried_steps));
        if tables {
            out.insert("table_cuts".into(), json!(self.table_cuts));
            out.insert("no_table_cuts".into(), json!(self.no_table_cuts));
        }
        out
    }
}
