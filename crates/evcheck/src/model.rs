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

    /// The natural log of the model's probability of each move in `legal` (the
    /// legal moves of the player to act in `state`, in the same order): a legal
    /// win has probability 1 and every other move 0 (`-inf`); a single legal move
    /// has probability 1; otherwise the softmax of the network's scores.
    pub fn log_probs(&self, state: &State, legal: &[Action]) -> Vec<f64> {
        if let Some(w) = legal
            .iter()
            .position(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
        {
            let mut v = vec![f64::NEG_INFINITY; legal.len()];
            v[w] = 0.0;
            return v;
        }
        if legal.len() == 1 {
            return vec![0.0];
        }
        let scores = self.net.scores(state, legal);
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let total: f64 = scores.iter().map(|&x| (x as f64 - top).exp()).sum();
        let ln_total = total.ln();
        scores
            .iter()
            .map(|&x| (x as f64 - top) - ln_total)
            .collect()
    }
}
