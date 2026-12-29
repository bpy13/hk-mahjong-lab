//! The per-move EV model and the rule that plays by it (plan 2026-11-16 Task 61;
//! study `docs/study-results/2026-12-23-move-ev.md`).
//!
//! **Model** ([`EvNet`]): a suit-shared CNN's trunk ([`crate::cnn`]) with a move
//! head. For the player to act it gives one figure for every action code: the
//! points the hand is expected to bring that player after the move. It reads the
//! playing network's input row with the other seats' drawn-tile marks zeroed (the
//! owner's ruling, 2026-11-20); the file carries that mask, as the hand model's
//! does ([`crate::hand_model`]). Trained in PyTorch (`experiments/evmove.py`,
//! `EvNet`), written by `experiments/evmove_export.py`.
//!
//! **Head** (`experiments/move_real.py`, `MoveNet` of kind `tile`), from the
//! trunk's suit tower `y` and merged output `z`:
//!
//! 1. *Suited tiles*: `t = relu(y + zproj(z))` at every position; a convolution
//!    (kernel 3, `C` → `H` channels) with ReLU, a dense layer `H` → `H` with ReLU
//!    and a dense layer `H` → 4 at every position give the tile's discard,
//!    concealed kong, added kong and chow.
//! 2. *Honour tiles and the moves that name no tile*: three dense layers on `z`
//!    (`M` → `H` → `H` → 26, ReLU between), laid out as the policy head's.
//! 3. Every output times [`SCALE`] is a figure in points.
//!
//! **File**: MJNN version 3 with the architecture name [`ARCH`]: the trunk's own
//! input slices, one output slice `ev` (134 values), the suit-shared CNN's
//! hyper-parameters and `move_hidden` (`H`), the CNN's tensors under their own
//! names, and the head's: `moves.keep` (1 for an input the model reads, 0 for a
//! drawn-tile mark), `moves.zproj`, `moves.suit.0`, `moves.suit.2`,
//! `moves.suit.4`, `moves.rest.0`, `moves.rest.2` and `moves.rest.4` (`.weight`
//! and `.bias`, PyTorch's shapes). Any other tensor is an error: the exporter
//! leaves the training-only oracle critic out. [`crate::net::Mlp`] refuses such a
//! file.
//!
//! **Rule** ([`EvRule`], the agent `evrule:path=<net.mjnn>,ev=<ev.mjnn>,margin=2`):
//! a legal win is declared and a single legal move is played; otherwise the
//! playing network's first choice plays, unless the EV model's best legal move
//! stands `margin` points or more above the first choice's figure (the study's
//! `ev_pick`).

use crate::cnn::{Conv, Dense, SuitCnn, GLOBAL_CODES, HONOUR_POLICY, POLICY_LEN};
use crate::features::{HONOUR_KINDS, SUIT_LEN};
use crate::net::{cnn_inputs, mark_inputs, read_slices, Mlp, Slice};
use mahjong_games::Policy;
use mahjong_hk::{Action, State};
use rand::Rng;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

/// Architecture name in the file.
pub const ARCH: &str = "suitcnn-1+moves";
/// Points a unit of the head's output (`evmove.SCALE`).
pub const SCALE: f32 = 32.0;
/// Where a suited tile's four kinds of move start among the action codes:
/// discard, concealed kong, added kong, chow.
const SUITED_CODES: [usize; 4] = [0, 35, 69, 107];

/// A loaded per-move EV model.
#[derive(Debug)]
pub struct EvNet {
    body: SuitCnn,
    inputs: Vec<Slice>,
    /// 1 for an input the model reads, 0 for a drawn-tile mark.
    keep: Vec<f32>,
    zproj: Dense,
    suit1: Conv,
    suit2: Dense,
    suit3: Dense,
    rest1: Dense,
    rest2: Dense,
    rest3: Dense,
}

impl EvNet {
    /// Loads an EV model's file.
    pub fn load(path: impl AsRef<Path>) -> Result<EvNet, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parses an EV model's file (see the module docs).
    pub fn from_bytes(bytes: &[u8]) -> Result<EvNet, String> {
        let mut r = bytes;
        let mut head = [0u8; 8];
        r.read_exact(&mut head).map_err(|e| e.to_string())?;
        if &head[..4] != b"MJNN" || head[4..] != 3u32.to_le_bytes() {
            return Err("not an MJNN version 3 file".into());
        }
        let (inputs, outputs) = (read_slices(&mut r)?, read_slices(&mut r)?);
        let (body, mut t, hp) = SuitCnn::read_parts(&mut r, ARCH)?;
        if inputs != cnn_inputs(&body) {
            return Err("the input slices are not the trunk's".into());
        }
        let ev = Slice {
            name: "ev".into(),
            range: 0..POLICY_LEN,
        };
        if outputs != [ev] {
            return Err(format!(
                "an EV model has one output slice, `ev` of {POLICY_LEN} values"
            ));
        }
        let h = hp
            .get("move_hidden")
            .copied()
            .filter(|&v| v > 0)
            .ok_or("hyper-parameter move_hidden missing")?;
        let (c, m) = (body.channels(), body.merge_len());
        // A 1×1 convolution is a dense layer over channels.
        let mut point = |name: &str, out: usize, inp: usize| -> Result<Dense, String> {
            Ok(Dense {
                out,
                inp,
                w: t.take(&format!("{name}.weight"), &[out, inp, 1])?,
                b: t.take(&format!("{name}.bias"), &[out])?,
            })
        };
        let (suit2, suit3) = (point("moves.suit.2", h, h)?, point("moves.suit.4", 4, h)?);
        let net = EvNet {
            keep: t.take("moves.keep", &[body.input_len()])?,
            zproj: t.dense("moves.zproj", c, m)?,
            suit1: t.conv("moves.suit.0", h, c, 3)?,
            suit2,
            suit3,
            rest1: t.dense("moves.rest.0", h, m)?,
            rest2: t.dense("moves.rest.2", h, h)?,
            rest3: t.dense("moves.rest.4", HONOUR_POLICY, h)?,
            body,
            inputs,
        };
        if let Some(extra) = t.left() {
            return Err(format!("unexpected tensor {extra}"));
        }
        if !r.is_empty() {
            return Err(format!("{} bytes after the last tensor", r.len()));
        }
        if net.keep.iter().any(|&k| k != 0.0 && k != 1.0) {
            return Err("moves.keep holds a value other than 0 and 1".into());
        }
        Ok(net)
    }

    /// The named input slices, in file order: the playing network's row.
    pub fn inputs(&self) -> &[Slice] {
        &self.inputs
    }

    /// Length of the input row.
    pub fn input_len(&self) -> usize {
        self.keep.len()
    }

    /// The inputs the model does not read (the drawn-tile marks), in rising order.
    pub fn blind_inputs(&self) -> Vec<usize> {
        (0..self.keep.len())
            .filter(|&i| self.keep[i] == 0.0)
            .collect()
    }

    /// Whether the model reads none of the other seats' drawn-tile marks
    /// ([`mark_inputs`]).
    pub fn blind(&self) -> bool {
        let marks = mark_inputs(&self.inputs);
        marks.iter().all(|&i| self.keep[i] == 0.0)
    }

    /// The figure of every action code (134, in points) for an input row
    /// ([`Mlp::encode_input`] of the playing network).
    ///
    /// # Panics
    /// Panics unless `input` has [`Self::input_len`] numbers.
    pub fn figures(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.keep.len(), "the EV model's input row");
        let x: Vec<f32> = input.iter().zip(&self.keep).map(|(v, k)| v * k).collect();
        let (y, _, z) = self.body.trunk(&x);
        let (c, h) = (self.zproj.out, self.suit2.out);
        let mut zp = vec![0.0f32; c];
        self.zproj.apply(&z, &mut zp, false);

        let mut out = vec![0.0f32; POLICY_LEN];
        // The suited tiles: zero padding of one position on each side.
        let mut padded = vec![0.0f32; (SUIT_LEN + 2) * c];
        let mut a = vec![0.0f32; SUIT_LEN * h];
        let mut b = vec![0.0f32; h];
        let mut kinds = [0.0f32; 4];
        for (s, ys) in y.iter().enumerate() {
            for i in 0..SUIT_LEN {
                for j in 0..c {
                    padded[(1 + i) * c + j] = (ys[i * c + j] + zp[j]).max(0.0);
                }
            }
            self.suit1.apply(&padded, SUIT_LEN, &mut a);
            a.iter_mut().for_each(|v| *v = v.max(0.0));
            for i in 0..SUIT_LEN {
                self.suit2.apply(&a[i * h..(i + 1) * h], &mut b, true);
                self.suit3.apply(&b, &mut kinds, false);
                for (first, v) in SUITED_CODES.iter().zip(kinds) {
                    out[first + s * SUIT_LEN + i] = v;
                }
            }
        }
        // The honour tiles and the moves that name no tile.
        let mut r1 = vec![0.0f32; h];
        self.rest1.apply(&z, &mut r1, true);
        let mut r2 = vec![0.0f32; h];
        self.rest2.apply(&r1, &mut r2, true);
        let mut g = [0.0f32; HONOUR_POLICY];
        self.rest3.apply(&r2, &mut g, false);
        for j in 0..HONOUR_KINDS {
            out[27 + j] = g[j];
            out[62 + j] = g[HONOUR_KINDS + j];
            out[96 + j] = g[2 * HONOUR_KINDS + j];
        }
        for (i, &code) in GLOBAL_CODES.iter().enumerate() {
            out[code] = g[3 * HONOUR_KINDS + i];
        }
        out.iter_mut().for_each(|v| *v *= SCALE);
        out
    }
}

/// The EV rule: the playing network's first choice, unless the EV model's best
/// legal move leads it by the margin (see the module docs).
#[derive(Clone, Debug)]
pub struct EvRule {
    net: Arc<Mlp>,
    ev: Arc<EvNet>,
    margin: f64,
}

impl EvRule {
    /// The rule for the playing network `net`, the EV model `ev` and a lead of
    /// `margin` points.
    pub fn new(net: Arc<Mlp>, ev: Arc<EvNet>, margin: f64) -> Result<EvRule, String> {
        if net.output("policy").map(|r| r.len()) != Some(POLICY_LEN) {
            return Err("the EV rule needs a network with a policy output".into());
        }
        if net.inputs() != ev.inputs() {
            return Err("the EV model does not read the network's input row".into());
        }
        if !(margin.is_finite() && margin >= 0.0) {
            return Err(format!("bad margin {margin} (a number >= 0)"));
        }
        Ok(EvRule { net, ev, margin })
    }

    /// The lead the EV model's move needs over the first choice, in points.
    pub fn margin(&self) -> f64 {
        self.margin
    }

    /// The inputs the EV model does not read ([`EvNet::blind_inputs`]).
    pub fn blind_inputs(&self) -> Vec<usize> {
        self.ev.blind_inputs()
    }

    /// Whether the EV model is blind to the marks ([`EvNet::blind`]).
    pub fn blind(&self) -> bool {
        self.ev.blind()
    }

    /// The EV model's figure of every action code for the player to act.
    ///
    /// # Panics
    /// Panics if the hand is over.
    pub fn figures(&self, state: &State) -> Vec<f32> {
        self.ev.figures(&self.net.encode_input(state))
    }

    /// The network's first choice among `legal` (as [`crate::NetPolicy`] picks
    /// it) and the EV model's best legal move (the lowest action code among
    /// equal figures), as indices into `legal`, with the lead of the second over
    /// the first in points.
    ///
    /// # Panics
    /// Panics if `legal` is empty or the hand is over.
    pub fn read(&self, state: &State, legal: &[Action]) -> (usize, usize, f64) {
        let x = self.net.encode_input(state);
        let policy = self.net.output("policy").expect("checked in new").start;
        let out = self.net.forward(&x);
        let score = |i: usize| out[policy + legal[i].code() as usize];
        let first = (0..legal.len())
            .max_by(|&a, &b| score(a).total_cmp(&score(b)))
            .expect("non-empty");
        let q = self.ev.figures(&x);
        let figure = |i: usize| q[legal[i].code() as usize];
        let top = (0..legal.len())
            .min_by(|&a, &b| {
                figure(b)
                    .total_cmp(&figure(a))
                    .then(legal[a].code().cmp(&legal[b].code()))
            })
            .expect("non-empty");
        (first, top, figure(top) as f64 - figure(first) as f64)
    }
}

impl Policy<State> for EvRule {
    fn choose<R: Rng + ?Sized>(&self, state: &State, legal: &[Action], _rng: &mut R) -> Action {
        if let Some(&w) = legal
            .iter()
            .find(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
        {
            return w;
        }
        if legal.len() == 1 {
            return legal[0];
        }
        let (first, top, lead) = self.read(state, legal);
        legal[if lead >= self.margin { top } else { first }]
    }
}
