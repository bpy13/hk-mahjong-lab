//! The stated model of the players: the network sampled at temperature 1.
//!
//! One model plays three parts in the check: it generates the hands the positions
//! come from, it says how likely each public action of the other players was
//! ([`Model::log_probs`], the weight of a layout), and it plays every seat in the
//! play-outs ([`Model::agent`]). The rule is the one of
//! `net:path=...,temperature=1` in `mahjong_search::agent`: a legal win is always
//! declared, a single legal move is played, otherwise the move is drawn from the
//! softmax of the network's scores over the legal moves.

use mahjong_hk::{Action, State};
use mahjong_search::{Agent, Mlp, NetPolicy};
use std::sync::Arc;

/// The network at temperature 1 (see the module docs).
#[derive(Clone)]
pub struct Model {
    net: Arc<Mlp>,
    agent: Agent,
}

impl Model {
    /// The model of a policy network.
    pub fn new(net: Arc<Mlp>) -> Model {
        let agent = Agent::NetSampled {
            net: NetPolicy(Arc::clone(&net)),
            temperature: 1.0,
        };
        Model { net, agent }
    }

    /// The network.
    pub fn net(&self) -> &Arc<Mlp> {
        &self.net
    }

    /// The sampling agent (`net:...,temperature=1`), for self-play and play-outs.
    pub fn agent(&self) -> &Agent {
        &self.agent
    }

    /// The model's move for a uniform number `u` in `[0, 1)`: exactly the move
    /// the sampling agent plays when its generator hands it `u` (a legal win
    /// outright, a single legal move outright, otherwise the move whose stretch
    /// of the cumulative probabilities, in the order of `legal`, contains `u`).
    /// With the same `u`, two positions that differ a little mostly get the same
    /// move, which is what keeps paired play-outs together.
    pub fn choose_at(&self, state: &State, legal: &[Action], u: f64) -> Action {
        forced(legal).unwrap_or_else(|| pick_at(legal, &self.net.scores(state, legal), u))
    }

    /// The model's top choice: a legal win outright, a single legal move
    /// outright, otherwise the move the network scores highest (the first of
    /// equals, in the order of `legal`). It is the move [`Model::choose_at`]
    /// plays most often, with the luck of the draw taken out.
    pub fn top_at(&self, state: &State, legal: &[Action]) -> Action {
        forced(legal).unwrap_or_else(|| {
            let scores = self.net.scores(state, legal);
            let mut best = 0;
            for (i, &x) in scores.iter().enumerate() {
                if x > scores[best] {
                    best = i;
                }
            }
            legal[best]
        })
    }

    /// [`Model::choose_at`] of several positions (state, legal moves, `u`) with
    /// batched network passes ([`Mlp::scores_batch`], [`BATCH`] at a time):
    /// the same moves.
    pub fn choose_at_batch(&self, items: &[(&State, &[Action], f64)]) -> Vec<Action> {
        let mut out: Vec<Option<Action>> = items.iter().map(|&(_, l, _)| forced(l)).collect();
        let asked: Vec<usize> = (0..items.len()).filter(|&i| out[i].is_none()).collect();
        for chunk in asked.chunks(BATCH) {
            let part: Vec<(&State, &[Action])> =
                chunk.iter().map(|&i| (items[i].0, items[i].1)).collect();
            for (&i, scores) in chunk.iter().zip(self.net.scores_batch(&part)) {
                out[i] = Some(pick_at(items[i].1, &scores, items[i].2));
            }
        }
        out.into_iter()
            .map(|a| a.expect("every move chosen"))
            .collect()
    }

    /// The natural log of the model's probability of each move in `legal` (the
    /// legal moves of the player to act in `state`, in the same order): a legal
    /// win has probability 1 and every other move 0 (`-inf`); a single legal move
    /// has probability 1; otherwise the softmax of the network's scores.
    pub fn log_probs(&self, state: &State, legal: &[Action]) -> Vec<f64> {
        fixed(legal).unwrap_or_else(|| log_softmax(&self.net.scores(state, legal)))
    }

    /// [`Model::log_probs`] of several positions with batched network passes
    /// ([`Mlp::scores_batch`], [`BATCH`] positions at a time): the same values,
    /// bit for bit. Also returns which positions went through the network (a
    /// legal win or a single legal move needs none), in order.
    pub fn log_probs_batch(&self, items: &[(&State, &[Action])]) -> (Vec<Vec<f64>>, Vec<usize>) {
        let mut out: Vec<Vec<f64>> = vec![Vec::new(); items.len()];
        let mut asked = Vec::new();
        for (i, &(_, legal)) in items.iter().enumerate() {
            match fixed(legal) {
                Some(v) => out[i] = v,
                None => asked.push(i),
            }
        }
        for chunk in asked.chunks(BATCH) {
            let part: Vec<(&State, &[Action])> = chunk.iter().map(|&i| items[i]).collect();
            for (&i, scores) in chunk.iter().zip(self.net.scores_batch(&part)) {
                out[i] = log_softmax(&scores);
            }
        }
        (out, asked)
    }
}

/// How many positions [`Model::log_probs_batch`] puts through the network at
/// once: past a few dozen the batched pass gains no more.
pub const BATCH: usize = 32;

/// The log-probabilities the model gives without the network: a legal win
/// (probability 1, every other move 0) or a single legal move.
fn fixed(legal: &[Action]) -> Option<Vec<f64>> {
    if let Some(w) = legal
        .iter()
        .position(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
    {
        let mut v = vec![f64::NEG_INFINITY; legal.len()];
        v[w] = 0.0;
        return Some(v);
    }
    (legal.len() == 1).then(|| vec![0.0])
}

/// The move the model plays without the network: a legal win, or a single
/// legal move.
fn forced(legal: &[Action]) -> Option<Action> {
    if let Some(&w) = legal
        .iter()
        .find(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
    {
        return Some(w);
    }
    (legal.len() == 1).then(|| legal[0])
}

/// The move whose stretch of the cumulative softmax of `scores` (in the order
/// of `legal`) contains `u` (see [`Model::choose_at`]).
fn pick_at(legal: &[Action], scores: &[f32], u: f64) -> Action {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let weights: Vec<f64> = scores.iter().map(|&x| (x as f64 - top).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mut x = u * total;
    for (a, w) in legal.iter().zip(&weights) {
        if x < *w {
            return *a;
        }
        x -= w;
    }
    legal[legal.len() - 1]
}

/// The log of the softmax of the network's scores, in f64.
fn log_softmax(scores: &[f32]) -> Vec<f64> {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let total: f64 = scores.iter().map(|&x| (x as f64 - top).exp()).sum();
    let ln_total = total.ln();
    scores
        .iter()
        .map(|&x| (x as f64 - top) - ln_total)
        .collect()
}
