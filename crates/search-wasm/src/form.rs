//! The whole-hand form (`mahjong_evcheck::form`) split across worker threads,
//! as a phone would run it (plan 2026-11-16 Task 106;
//! `docs/study-results/2026-12-23-move-ev.md`).
//!
//! As in [`crate::review`] each worker thread is its own instance of this
//! module with its own copy of the networks. A hand's work is a list of passes
//! that need nothing of each other ([`Former::jobs`]). A worker runs one pass
//! whole and gives back the mean of its deals at each decision
//! ([`Former::pass`]), and one instance joins the passes into the figures
//! ([`Former::answers`]). They are the routine's own, bit for bit
//! (`tests/form_parts.rs`). `experiments/form_phone_timing.mjs` times it.
//!
//! A hand comes as a line of `evpos` ([`mahjong_evcheck::positions`]): the
//! deal and every action up to one of a seat's decisions. Every decision that
//! seat had up to there gets its figures.

use mahjong_evcheck::form::{
    mean_row, parse_stretches, Answer, Form, FormCfg, Given, Hand, Networks, PassRun,
};
use mahjong_evcheck::positions::Position;
use mahjong_evcheck::readings::Row;
use mahjong_hk::RuleSet;
use mahjong_search::{EvNet, HandModel, Mlp, PairNet};
use serde_json::{json, Value};

/// A pass as numbers: its stretch, its number in it, and how many decisions
/// it came to. Then for each of them: the decision's place in the hand, the
/// seconds it took, the seconds of them that its deals' play-outs took, how
/// many moves follow (0 if nothing was read there), and for each move the mean
/// over the deals of every read on the way and of the end.
pub fn numbers(run: &PassRun) -> Result<Vec<f64>, String> {
    let mut out = [run.stretch, run.number, run.steps.len()]
        .map(|x| x as f64)
        .to_vec();
    for &(i, seconds) in &run.steps {
        let (played, row) = match run.reads.iter().find(|(at, _)| *at == i) {
            Some((_, Ok(read))) => (read.seconds, mean_row(&read.rows)),
            _ => (0.0, Row::new()),
        };
        out.extend([i as f64, seconds, played, row.len() as f64]);
        for (reads, end) in row {
            out.extend(reads);
            out.push(end.ok_or("a play-out did not reach the hand's end")?);
        }
    }
    Ok(out)
}

/// The networks one worker holds, and the form's settings.
pub struct Former {
    networks: Networks,
    pub cfg: FormCfg,
}

impl Former {
    /// The files' bytes: the play-out player, the pair that prices the guessed
    /// hands, the network of the value reads, the hand model (`hand_model.py
    /// export`) and the per-move model of the early decisions. `stretches` is
    /// text ([`mahjong_evcheck::form::STRETCHES`]).
    pub fn new(
        player: &[u8],
        pair: &[u8],
        value: &[u8],
        hand_model: &[u8],
        early: &[u8],
        stretches: &str,
    ) -> Result<Former, String> {
        let mut networks = Networks::new(
            Mlp::from_bytes(player)?,
            PairNet::from_bytes(pair)?,
            Mlp::from_bytes(value)?,
        )?;
        networks.set_hand_model(HandModel::from_bytes(hand_model)?)?;
        networks.set_early(EvNet::from_bytes(early)?)?;
        let cfg = FormCfg::new(parse_stretches(stretches)?);
        cfg.check()?;
        // (the same outputs in less time, bit for bit)
        mahjong_search::cnn::skip_zeros(true);
        Ok(Former { networks, cfg })
    }

    /// What `f` makes of the form on a position line's hand.
    fn on<T>(
        &self,
        position: &str,
        f: impl FnOnce(&Form) -> Result<T, String>,
    ) -> Result<T, String> {
        let line: Value = serde_json::from_str(position).map_err(|e| e.to_string())?;
        let p = Position::from_json(&line)?;
        let hand = Hand {
            id: p.id as u64,
            rules: RuleSet::default(),
            wall: &p.wall,
            actions: &p.actions,
        };
        f(&Form::new(hand, &self.cfg, self.networks.nets(None), true)?)
    }

    /// The hand's passes, two numbers each: the stretch, and the pass's number
    /// in it.
    pub fn jobs(&self, position: &str) -> Result<Vec<usize>, String> {
        self.on(position, |form| {
            Ok(form.jobs().into_iter().flat_map(|(s, n)| [s, n]).collect())
        })
    }

    /// One pass of the hand as [`numbers`].
    pub fn pass(&self, position: &str, stretch: usize, number: usize) -> Result<Vec<f64>, String> {
        self.on(position, |form| {
            if !form.jobs().contains(&(stretch, number)) {
                return Err(format!(
                    "no pass {number} of stretch {stretch} in this hand"
                ));
            }
            numbers(&form.pass(stretch, number))
        })
    }

    /// The hand's answers from the numbers of all its passes, one after the
    /// other in any order. An error if a pass is missing, there twice, cut
    /// short or another hand's.
    pub fn answers(&self, position: &str, passes: &[f64]) -> Result<Vec<(usize, Answer)>, String> {
        self.on(position, |form| self.join(form, passes))
    }

    /// [`Former::answers`] as JSON ([`Form::json`]).
    pub fn figures(&self, position: &str, passes: &[f64]) -> Result<String, String> {
        self.on(position, |form| {
            let decisions = form.json(&self.join(form, passes)?);
            Ok(json!({ "seat": form.seat, "decisions": decisions }).to_string())
        })
    }

    fn join(&self, form: &Form, mut passes: &[f64]) -> Result<Vec<(usize, Answer)>, String> {
        const SHORT: &str = "a pass was cut short";
        let mut runs: Vec<(usize, usize, Vec<(usize, Row)>)> = Vec::new();
        while !passes.is_empty() {
            let (&[stretch, number, steps], rest) = passes.split_first_chunk().ok_or(SHORT)?;
            passes = rest;
            let stretch = stretch as usize;
            let s = self.cfg.stretches.get(stretch);
            let wide = s.ok_or("a pass of another form")?.depths.len() + 1;
            let mut rows = Vec::new();
            for _ in 0..steps as usize {
                let (&[i, _, _, moves], rest) = passes.split_first_chunk().ok_or(SHORT)?;
                let long = (moves as usize).saturating_mul(wide);
                let (row, rest) = rest.split_at_checked(long).ok_or(SHORT)?;
                let reading = |x: &[f64]| (x[..wide - 1].to_vec(), Some(x[wide - 1]));
                rows.push((i as usize, row.chunks(wide).map(reading).collect()));
                passes = rest;
            }
            runs.push((stretch, number as usize, rows));
        }
        let given = runs.iter().map(|(stretch, number, rows)| Given {
            stretch: *stretch,
            number: *number,
            reads: rows
                .iter()
                .map(|(i, row)| match row.is_empty() {
                    false => (*i, Ok(std::slice::from_ref(row))),
                    true => (*i, Err("nothing was read here")),
                })
                .collect(),
        });
        form.answers_from(given.collect())
    }
}
