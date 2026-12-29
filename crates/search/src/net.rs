//! Running a trained network in Rust (Phase 3; belief model in plan Task 5).
//!
//! Networks are trained in PyTorch (`python/mahjong/rl/`, `python/mahjong/belief/`)
//! and exported as a plain multilayer perceptron: Linear layers with ReLU
//! between them, in a small binary format (`MJNN`, little-endian):
//!
//! ```text
//! b"MJNN"  u32 version
//! version 2 only:
//!   u32 n_inputs   for each: u32 name_len  name (utf-8)  u32 offset  u32 len
//!   u32 n_outputs  for each: u32 name_len  name (utf-8)  u32 offset  u32 len
//! u32 n_layers
//! for each layer: u32 out  u32 in  f32[out * in] (row-major)  f32[out]
//! ```
//!
//! **Version 1** has no names: the input is [`crate::features::encode`]'s vector
//! (zero-padded if the first layer expects more, as for a network trained with
//! oracle features) and the output has one value per action code.
//!
//! **Version 2** names its input and output slices. Input names this module can
//! fill from a [`State`]: `features` ([`crate::features::encode`]), `oracle`
//! (zeros at play time), `passed` ([`crate::features::encode_passed`]: the
//! passed-tile record and 摸打 / 入章), `discards` ([`encode_discards`]: each opponent's last
//! eight discards, one-hot), `history` ([`crate::features::encode_history`]:
//! every discard of every seat in order), `order` ([`crate::features::encode_order`]:
//! the same without the 摸打 / 入章 flag; plan 2026-11-16 Task 19) and `risk` ([`crate::risk_net::encode_risk`]:
//! per opponent each kind's relation to its exposed sets, its discards and the
//! passed-win lock; plan 2026-11-16 Task 15). Output names are the model's business (the belief
//! model's are listed in `docs/belief.md`); a `policy` slice, when present, is
//! what [`NetPolicy`] reads. A v2 network without a `policy` slice is not a
//! policy and [`Mlp::scores`] must not be called on it.
//!
//! **Version 3** is the suit-shared 1-D CNN of plan Task 14 ([`crate::cnn`]):
//! the v2 named slices (input `features`; outputs `policy`, `target`, `value`)
//! followed by the architecture, its hyper-parameters and named tensors (fp32
//! or int8). Since plan 2026-11-09 Task 18 a v3 network may also read `passed`
//! right after `features`, and since plan 2026-11-16 Task 3 `history` after those
//! (hyper-parameter `history`). [`Mlp`] runs it through the same methods, so `net:` and
//! `netpimc:` agents take v3 files unchanged.

use crate::cnn::{Asked, SuitCnn, OUTPUT_LEN};
use crate::features::{encode_for, encode_passed_for, ORACLE_LEN, PASSED_LEN, STATE_LEN};
use crate::features::{encode_history_for, encode_order_for, HISTORY_LEN, ORDER_LEN};
use crate::features::{encode_suits_for, HISTORY_DEPTH, HISTORY_PLANES, PASSED_PLANES, SUITS_LEN};
use crate::risk_net::{encode_risk, RISK_LEN};
use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, Event, State, NUM_ACTION_CODES};
use mahjong_tiles::NUM_KINDS;
use rand::Rng;
use std::io::Read;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

/// Discards per opponent in the `discards` input block (most recent first).
pub const DISCARD_HISTORY: usize = 8;
/// Length of [`encode_discards`]'s output: 3 opponents × 8 discards × 34 kinds.
pub const DISCARD_LEN: usize = 3 * DISCARD_HISTORY * NUM_KINDS;

#[derive(Debug)]
struct Layer {
    out: usize,
    inp: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

/// A named slice of the input or output vector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slice {
    pub name: String,
    pub range: Range<usize>,
}

/// Dot product with eight independent accumulators, which the compiler turns
/// into SIMD (a single running sum cannot be vectorized without reordering).
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b[..a.len()].as_chunks::<8>();
    let mut acc = [0.0f32; 8];
    for (x, y) in ca.iter().zip(cb) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum::<f32>() + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f32>()
}

/// What computes the outputs: dense layers (v1, v2) or the suit-shared CNN (v3).
#[derive(Debug)]
enum Body {
    Dense(Vec<Layer>),
    Cnn(Box<SuitCnn>),
}

/// A loaded network: a multilayer perceptron (MJNN v1, v2) or the suit-shared
/// CNN (v3, [`crate::cnn`]); both are run through the same interface.
#[derive(Debug)]
pub struct Mlp {
    version: u32,
    inputs: Vec<Slice>,
    outputs: Vec<Slice>,
    body: Body,
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32s(r: &mut impl Read, n: usize) -> std::io::Result<Vec<f32>> {
    let mut b = vec![0u8; 4 * n];
    r.read_exact(&mut b)?;
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

pub(crate) fn read_slices(r: &mut impl Read) -> Result<Vec<Slice>, String> {
    let err = |e: std::io::Error| e.to_string();
    let n = read_u32(r).map_err(err)? as usize;
    if n > 1024 {
        return Err(format!("{n} named slices: not an MJNN v2 header"));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let len = read_u32(r).map_err(err)? as usize;
        let mut name = vec![0u8; len];
        r.read_exact(&mut name).map_err(err)?;
        let name = String::from_utf8(name).map_err(|e| e.to_string())?;
        let offset = read_u32(r).map_err(err)? as usize;
        let len = read_u32(r).map_err(err)? as usize;
        out.push(Slice {
            name,
            range: offset..offset + len,
        });
    }
    Ok(out)
}

/// The input slices an MJNN v3 file names for `cnn`: `features`, then `passed`
/// and `history` as its hyper-parameters say.
pub(crate) fn cnn_inputs(cnn: &SuitCnn) -> Vec<Slice> {
    let mut want = vec![Slice {
        name: "features".into(),
        range: 0..STATE_LEN,
    }];
    if cnn.reads_passed() {
        want.push(Slice {
            name: "passed".into(),
            range: STATE_LEN..STATE_LEN + PASSED_LEN,
        });
    }
    if cnn.reads_history() {
        let at = want.last().map_or(0, |s| s.range.end);
        want.push(Slice {
            name: "history".into(),
            range: at..at + HISTORY_LEN,
        });
    }
    want
}

/// The inputs of a row with these slices that say how the *other* seats threw
/// their tiles, just drawn or from the hand, in rising order. The owner ruled
/// that nobody can tell that at a table (2026-11-20). They lie in `passed` (all
/// but the reader's own plane 9, its lock and its three flags) and in `history`.
pub fn mark_inputs(slices: &[Slice]) -> Vec<usize> {
    let mut out = Vec::new();
    for s in slices {
        let at = s.range.start;
        match s.name.as_str() {
            "passed" => {
                let planes = (0..9).chain(10..13);
                out.extend(planes.flat_map(|p| at + p * NUM_KINDS..at + (p + 1) * NUM_KINDS));
                out.extend(at + PASSED_PLANES * NUM_KINDS + 3..at + PASSED_LEN);
            }
            "history" => {
                let flags = at + HISTORY_PLANES * NUM_KINDS;
                out.extend((HISTORY_DEPTH..HISTORY_PLANES).map(|slot| flags + 2 * slot));
            }
            _ => {}
        }
    }
    out
}

/// Each opponent's last [`DISCARD_HISTORY`] discards as one-hot tiles into `out`
/// (length [`DISCARD_LEN`]): relative seat `r` (1 = next, 2 = across,
/// 3 = previous), slot `k` (0 = most recent) at
/// `((r - 1) * 8 + k) * 34 + tile`; empty slots stay zero. The same block as the
/// self-play log's `discards` field for seats 1–3.
///
/// # Panics
/// Panics if the hand is over or `out` has the wrong length.
pub fn encode_discards(state: &State, out: &mut [f32]) {
    let me = state.current_player().expect("hand in progress");
    encode_discards_for(state, me, out);
}

/// [`encode_discards`] from seat `me`'s point of view.
///
/// # Panics
/// Panics if `out` has the wrong length.
pub fn encode_discards_for(state: &State, me: usize, out: &mut [f32]) {
    assert_eq!(out.len(), DISCARD_LEN);
    out.fill(0.0);
    let mut history: [Vec<u8>; 4] = Default::default();
    for e in state.events() {
        if let Event::Discard { seat, tile, .. } = *e {
            history[(seat as usize + 4 - me) % 4].push(tile.index());
        }
    }
    for r in 1..4 {
        for (k, &t) in history[r].iter().rev().take(DISCARD_HISTORY).enumerate() {
            out[((r - 1) * DISCARD_HISTORY + k) * NUM_KINDS + t as usize] = 1.0;
        }
    }
}

impl Mlp {
    /// Loads an `MJNN` file.
    pub fn load(path: impl AsRef<Path>) -> Result<Mlp, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parses an `MJNN` buffer (version 1, 2 or 3).
    pub fn from_bytes(bytes: &[u8]) -> Result<Mlp, String> {
        let mut r = bytes;
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"MJNN" {
            return Err("not an MJNN network file".into());
        }
        let err = |e: std::io::Error| e.to_string();
        let version = read_u32(&mut r).map_err(err)?;
        let (inputs, outputs) = match version {
            1 => (
                vec![Slice {
                    name: "features".into(),
                    range: 0..STATE_LEN,
                }],
                vec![Slice {
                    name: "policy".into(),
                    range: 0..NUM_ACTION_CODES,
                }],
            ),
            2 | 3 => (read_slices(&mut r)?, read_slices(&mut r)?),
            v => return Err(format!("unsupported MJNN version {v}")),
        };
        if version == 3 {
            let cnn = SuitCnn::read(&mut r)?;
            if inputs != cnn_inputs(&cnn) {
                return Err(format!(
                    "an MJNN v3 network reads exactly `features` 0..{STATE_LEN}, then \
                     `passed` ({PASSED_LEN} values) when its passed hyper-parameter is 1, \
                     then `history` ({HISTORY_LEN} values) when its history \
                     hyper-parameter is 1"
                ));
            }
            if let Some(s) = outputs.iter().find(|s| s.range.end > OUTPUT_LEN) {
                return Err(format!(
                    "output slice {} is {:?}, beyond {OUTPUT_LEN} outputs",
                    s.name, s.range
                ));
            }
            if !r.is_empty() {
                return Err(format!("{} bytes after the last tensor", r.len()));
            }
            return Ok(Mlp {
                version,
                inputs,
                outputs,
                body: Body::Cnn(Box::new(cnn)),
            });
        }
        let n = read_u32(&mut r).map_err(err)? as usize;
        if n == 0 {
            return Err("a network needs at least one layer".into());
        }
        let mut layers = Vec::with_capacity(n);
        for _ in 0..n {
            let out = read_u32(&mut r).map_err(err)? as usize;
            let inp = read_u32(&mut r).map_err(err)? as usize;
            let w = read_f32s(&mut r, out * inp).map_err(err)?;
            let b = read_f32s(&mut r, out).map_err(err)?;
            layers.push(Layer { out, inp, w, b });
        }
        for pair in layers.windows(2) {
            if pair[0].out != pair[1].inp {
                return Err("layer sizes do not chain".into());
            }
        }
        let (first, last) = (&layers[0], &layers[n - 1]);
        if version == 1 && (first.inp < STATE_LEN || last.out != NUM_ACTION_CODES) {
            return Err(format!(
                "expected input >= {STATE_LEN} and {NUM_ACTION_CODES} outputs"
            ));
        }
        for s in &inputs {
            let want = match s.name.as_str() {
                "features" => STATE_LEN,
                "oracle" => ORACLE_LEN,
                "discards" => DISCARD_LEN,
                "passed" => PASSED_LEN,
                "history" => HISTORY_LEN,
                "order" => ORDER_LEN,
                "suits" => SUITS_LEN,
                "risk" => RISK_LEN,
                other => return Err(format!("unknown input slice {other:?}")),
            };
            if s.range.len() != want || s.range.end > first.inp {
                return Err(format!(
                    "input slice {} is {:?}, expected {want} values inside {}",
                    s.name, s.range, first.inp
                ));
            }
        }
        for s in &outputs {
            if s.range.end > last.out {
                return Err(format!(
                    "output slice {} is {:?}, beyond {} outputs",
                    s.name, s.range, last.out
                ));
            }
        }
        Ok(Mlp {
            version,
            inputs,
            outputs,
            body: Body::Dense(layers),
        })
    }

    /// The file format version (1, 2 or 3).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Length of the input vector.
    pub fn input_len(&self) -> usize {
        match &self.body {
            Body::Dense(layers) => layers[0].inp,
            Body::Cnn(c) => c.input_len(),
        }
    }

    /// Length of the output vector.
    pub fn output_len(&self) -> usize {
        match &self.body {
            Body::Dense(layers) => layers[layers.len() - 1].out,
            Body::Cnn(_) => OUTPUT_LEN,
        }
    }

    /// Learnable values used at play time.
    pub fn parameters(&self) -> usize {
        match &self.body {
            Body::Dense(layers) => layers.iter().map(|l| l.w.len() + l.b.len()).sum(),
            Body::Cnn(c) => c.parameters(),
        }
    }

    /// The named input slices, in file order.
    pub fn inputs(&self) -> &[Slice] {
        &self.inputs
    }

    /// The named output slices, in file order.
    pub fn outputs(&self) -> &[Slice] {
        &self.outputs
    }

    /// Where the output slice `name` sits in [`Mlp::forward`]'s result.
    pub fn output(&self, name: &str) -> Option<Range<usize>> {
        self.outputs
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.range.clone())
    }

    /// The input vector for `state`: every named input slice filled from public
    /// information (`features`, `discards`, `passed`, `history`, `order`, `risk`;
    /// `oracle` stays zero).
    ///
    /// # Panics
    /// Panics if the hand is over.
    pub fn encode_input(&self, state: &State) -> Vec<f32> {
        let me = state.current_player().expect("hand in progress");
        self.encode_input_for(state, me)
    }

    /// [`Mlp::encode_input`] from seat `me`'s point of view (plan 2026-11-16
    /// Task 19: a belief network read after a discard or a claim). Every slice
    /// but `risk` has an observer form; `risk` is the acting seat's.
    ///
    /// # Panics
    /// Panics if the hand is over, or if the network reads `risk` and `me` is not
    /// the player to act.
    pub fn encode_input_for(&self, state: &State, me: usize) -> Vec<f32> {
        let mut x = vec![0.0f32; self.input_len()];
        for s in &self.inputs {
            match s.name.as_str() {
                "features" => encode_for(state, me, &mut x[s.range.clone()]),
                "discards" => encode_discards_for(state, me, &mut x[s.range.clone()]),
                "passed" => encode_passed_for(state, me, &mut x[s.range.clone()]),
                "history" => encode_history_for(state, me, &mut x[s.range.clone()]),
                "order" => encode_order_for(state, me, &mut x[s.range.clone()]),
                "suits" => encode_suits_for(state, me, &mut x[s.range.clone()]),
                "risk" => {
                    assert_eq!(
                        state.current_player(),
                        Some(me),
                        "the risk block is the acting seat's"
                    );
                    encode_risk(state, &mut x[s.range.clone()])
                }
                _ => {}
            }
        }
        x
    }

    /// Whether the network names the input slice `name`.
    pub fn reads(&self, name: &str) -> bool {
        self.inputs.iter().any(|s| s.name == name)
    }

    /// One forward pass on an input vector (zero-padded to the input size).
    pub fn forward(&self, features: &[f32]) -> Vec<f32> {
        let mut x: Vec<f32> = features.to_vec();
        x.resize(self.input_len(), 0.0);
        let layers = match &self.body {
            Body::Dense(layers) => layers,
            Body::Cnn(c) => return c.forward(&x),
        };
        for (i, l) in layers.iter().enumerate() {
            let mut y: Vec<f32> = (0..l.out)
                .map(|o| l.b[o] + dot(&l.w[o * l.inp..(o + 1) * l.inp], &x))
                .collect();
            if i + 1 < layers.len() {
                for v in &mut y {
                    *v = v.max(0.0);
                }
            }
            x = y;
        }
        x
    }

    /// [`Mlp::forward`] on several inputs at once: the same outputs, bit for bit.
    /// The suit-shared CNN runs them as one batch ([`SuitCnn::forward_batch`]),
    /// which loads each weight once per few inputs instead of once per input.
    pub fn forward_batch(&self, features: &[&[f32]]) -> Vec<Vec<f32>> {
        self.forward_asked(features, Asked::All)
    }

    /// [`Mlp::forward_batch`] for a caller that reads only the outputs `asked`:
    /// the others may stand at zero.
    pub fn forward_asked(&self, features: &[&[f32]], asked: Asked) -> Vec<Vec<f32>> {
        let Body::Cnn(c) = &self.body else {
            return features.iter().map(|f| self.forward(f)).collect();
        };
        // A row is read as it lies; only a row too short is copied, and filled
        // with zeros, as `forward` fills it.
        let need = self.input_len();
        let filled: Vec<Option<Vec<f32>>> = features
            .iter()
            .map(|f| {
                (f.len() < need).then(|| {
                    let mut x = f.to_vec();
                    x.resize(need, 0.0);
                    x
                })
            })
            .collect();
        let refs: Vec<&[f32]> = features
            .iter()
            .zip(&filled)
            .map(|(f, x)| x.as_deref().unwrap_or_else(|| &f[..need]))
            .collect();
        c.forward_asked(&refs, asked)
    }

    /// The suit-shared CNN itself (`None` for a dense network), for timing its
    /// batched pass with other tiles.
    #[doc(hidden)]
    pub fn cnn(&self) -> Option<&SuitCnn> {
        match &self.body {
            Body::Cnn(c) => Some(c),
            Body::Dense(_) => None,
        }
    }

    /// The suit-shared CNN's merged output, the input of its heads (`None` for a
    /// dense network). Input as [`Mlp::forward`].
    pub fn merged(&self, features: &[f32]) -> Option<Vec<f32>> {
        match &self.body {
            Body::Cnn(c) => {
                let mut x = features.to_vec();
                x.resize(self.input_len(), 0.0);
                Some(c.merged(&x))
            }
            Body::Dense(_) => None,
        }
    }

    /// The suit-shared CNN's own value head as a [`ValueHead`] file (`None` for a
    /// dense network).
    pub fn value_head_bytes(&self) -> Option<Vec<u8>> {
        match &self.body {
            Body::Cnn(c) => Some(c.value_head_bytes()),
            Body::Dense(_) => None,
        }
    }

    /// [`Mlp::encode_input`] followed by [`Mlp::forward`].
    pub fn forward_state(&self, state: &State) -> Vec<f32> {
        self.forward(&self.encode_input(state))
    }

    /// [`Mlp::encode_input_for`] followed by [`Mlp::forward`].
    pub fn forward_state_for(&self, state: &State, me: usize) -> Vec<f32> {
        self.forward(&self.encode_input_for(state, me))
    }

    /// Network scores of each legal action in `state` (same order as `legal`),
    /// read from the `policy` output slice.
    ///
    /// # Panics
    /// Panics if the network has no `policy` slice of one value per action code.
    pub fn scores(&self, state: &State, legal: &[Action]) -> Vec<f32> {
        let policy = self
            .output("policy")
            .filter(|r| r.len() == NUM_ACTION_CODES)
            .expect("a policy network (an MJNN v1 file or a v2 `policy` slice)");
        let out = self.forward_state(state);
        legal
            .iter()
            .map(|a| out[policy.start + a.code() as usize])
            .collect()
    }

    /// [`Mlp::scores`] of several positions with one batched pass
    /// ([`Mlp::forward_batch`]): the same scores, bit for bit.
    ///
    /// # Panics
    /// As [`Mlp::scores`].
    pub fn scores_batch(&self, items: &[(&State, &[Action])]) -> Vec<Vec<f32>> {
        let policy = self
            .output("policy")
            .filter(|r| r.len() == NUM_ACTION_CODES)
            .expect("a policy network (an MJNN v1 file or a v2 `policy` slice)");
        let inputs: Vec<Vec<f32>> = items.iter().map(|(s, _)| self.encode_input(s)).collect();
        let refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
        self.forward_asked(&refs, Asked::Policy)
            .iter()
            .zip(items)
            .map(|(out, (_, legal))| {
                legal
                    .iter()
                    .map(|a| out[policy.start + a.code() as usize])
                    .collect()
            })
            .collect()
    }
}

/// Plays the legal action with the highest network score (always declaring a
/// legal win, like every other agent).
#[derive(Clone, Debug)]
pub struct NetPolicy(pub Arc<Mlp>);

impl Policy<State> for NetPolicy {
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
        let s = self.0.scores(state, legal);
        let best = (0..legal.len())
            .max_by(|&a, &b| s[a].total_cmp(&s[b]))
            .expect("non-empty");
        legal[best]
    }
}

/// Draws each move from `softmax(scores / temperature)` over the legal moves
/// (always declaring a legal win, like [`NetPolicy`]). The draw takes one `f64`
/// from the generator, so the same seed gives the same move. The `net:...,
/// temperature=τ` agent, and at temperature 1 the review's second pass (plan
/// 2026-11-16 Task 58: the network's own play, as the benchmark's truth).
#[derive(Clone, Debug)]
pub struct NetAtTemperature {
    pub net: Arc<Mlp>,
    pub temperature: f64,
}

impl Policy<State> for NetAtTemperature {
    fn choose<R: Rng + ?Sized>(&self, state: &State, legal: &[Action], rng: &mut R) -> Action {
        if let Some(&w) = legal
            .iter()
            .find(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
        {
            return w;
        }
        if legal.len() == 1 {
            return legal[0];
        }
        let scores = self.net.scores(state, legal);
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let weights: Vec<f64> = scores
            .iter()
            .map(|&x| ((x as f64 - top) / self.temperature).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        let mut u = rng.gen::<f64>() * total;
        for (a, w) in legal.iter().zip(&weights) {
            if u < *w {
                return *a;
            }
            u -= w;
        }
        legal[legal.len() - 1]
    }
}

/// A value head stored apart from its network (plan 2026-11-16 Task 57): the
/// suit-shared CNN's two value layers trained anew on the same frozen trunk, read
/// from that trunk's merged output ([`Mlp::merged`]). Its file is MJNN v2 with no
/// inputs, one output slice `value` (4 wide) and two dense layers
/// ([`Mlp::value_head_bytes`] writes one). Its outputs are four relative-seat
/// values with the mean taken off, as the network's own `value` slice.
///
/// The head is only meaningful on the trunk it was trained on; [`ValueHead::fits`]
/// checks the shapes, not the weights.
#[derive(Debug)]
pub struct ValueHead(Mlp);

impl ValueHead {
    /// Parses a head file.
    pub fn from_bytes(bytes: &[u8]) -> Result<ValueHead, String> {
        let m = Mlp::from_bytes(bytes)?;
        let two_layers = matches!(&m.body, Body::Dense(l) if l.len() == 2);
        if m.version != 2
            || !m.inputs.is_empty()
            || !two_layers
            || m.outputs.len() != 1
            || m.output("value") != Some(0..4)
            || m.output_len() != 4
        {
            return Err(
                "a value head file has no inputs, two layers and one 4-wide `value` output".into(),
            );
        }
        Ok(ValueHead(m))
    }

    /// `Ok` when `net` is a suit-shared CNN whose merged output this head reads.
    pub fn fits(&self, net: &Mlp) -> Result<(), String> {
        match &net.body {
            Body::Cnn(c) if c.merge_len() == self.0.input_len() => Ok(()),
            _ => Err(format!(
                "the value head reads a suit-shared network's {} merged outputs",
                self.0.input_len()
            )),
        }
    }

    /// The four relative-seat values of `net`'s input `features` (see [`Mlp::forward`]).
    ///
    /// # Panics
    /// Panics unless [`ValueHead::fits`] `net`.
    pub fn values(&self, net: &Mlp, features: &[f32]) -> [f32; 4] {
        let z = net.merged(features).expect("a suit-shared network");
        let v = self.0.forward(&z);
        let mean = v.iter().sum::<f32>() / 4.0;
        std::array::from_fn(|i| v[i] - mean)
    }
}

/// The `k` legal actions the network rates highest, best first.
pub fn top_actions(net: &Mlp, state: &State, k: usize) -> Vec<Action> {
    let legal = state.legal_actions_vec();
    let s = net.scores(state, &legal);
    let mut idx: Vec<usize> = (0..legal.len()).collect();
    idx.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
    idx.into_iter().take(k).map(|i| legal[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bots::Bot;
    use crate::features::encode_passed;
    use mahjong_hk::RuleSet;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    fn push_layers(b: &mut Vec<u8>, shapes: &[(usize, usize)]) {
        b.extend((shapes.len() as u32).to_le_bytes());
        for &(out, i) in shapes {
            b.extend((out as u32).to_le_bytes());
            b.extend((i as u32).to_le_bytes());
            for k in 0..out * i {
                b.extend((((k % 7) as f32 - 3.0) * 0.01).to_le_bytes());
            }
            for k in 0..out {
                b.extend((k as f32 * 0.001).to_le_bytes());
            }
        }
    }

    fn tiny(in_extra: usize) -> Vec<u8> {
        let mut b = b"MJNN".to_vec();
        b.extend(1u32.to_le_bytes());
        let inp = STATE_LEN + in_extra;
        push_layers(&mut b, &[(4, inp), (NUM_ACTION_CODES, 4)]);
        b
    }

    fn push_slices(b: &mut Vec<u8>, slices: &[(&str, usize, usize)]) {
        b.extend((slices.len() as u32).to_le_bytes());
        for &(name, offset, len) in slices {
            b.extend((name.len() as u32).to_le_bytes());
            b.extend(name.as_bytes());
            b.extend((offset as u32).to_le_bytes());
            b.extend((len as u32).to_le_bytes());
        }
    }

    /// A v2 belief-shaped network: features + discards + passed in, named slices
    /// out.
    fn tiny_v2() -> Vec<u8> {
        let mut b = b"MJNN".to_vec();
        b.extend(2u32.to_le_bytes());
        push_slices(
            &mut b,
            &[
                ("features", 0, STATE_LEN),
                ("discards", STATE_LEN, DISCARD_LEN),
                ("passed", STATE_LEN + DISCARD_LEN, PASSED_LEN),
            ],
        );
        push_slices(&mut b, &[("tenpai", 0, 3), ("counts", 3, 510)]);
        push_layers(
            &mut b,
            &[(6, STATE_LEN + DISCARD_LEN + PASSED_LEN), (513, 6)],
        );
        b
    }

    #[test]
    fn loads_and_runs() {
        let net = Mlp::from_bytes(&tiny(10)).unwrap();
        assert_eq!(net.version(), 1);
        let y = net.forward(&vec![0.5; STATE_LEN]);
        assert_eq!(y.len(), NUM_ACTION_CODES);
        assert!(y.iter().all(|v| v.is_finite()));
        assert_eq!(net.output("policy"), Some(0..NUM_ACTION_CODES));
        assert!(Mlp::from_bytes(b"nope").is_err());
    }

    #[test]
    fn v2_names_its_slices() {
        let net = Mlp::from_bytes(&tiny_v2()).unwrap();
        assert_eq!(net.version(), 2);
        assert_eq!(net.input_len(), STATE_LEN + DISCARD_LEN + PASSED_LEN);
        assert_eq!(net.output("tenpai"), Some(0..3));
        // The `passed` slice holds encode_passed's block.
        let s = (0..50).find_map(|seed| mid_hand(seed, 40)).unwrap();
        let mut want = vec![0.0; PASSED_LEN];
        encode_passed(&s, &mut want);
        assert!(want.iter().any(|&v| v > 0.0));
        assert_eq!(&net.encode_input(&s)[STATE_LEN + DISCARD_LEN..], &want[..]);
        assert_eq!(net.output("counts"), Some(3..513));
        assert_eq!(net.output("policy"), None);
        // A slice past the last layer, or an input name Rust cannot fill, is an error.
        let mut bad = b"MJNN".to_vec();
        bad.extend(2u32.to_le_bytes());
        push_slices(&mut bad, &[("features", 0, STATE_LEN)]);
        push_slices(&mut bad, &[("x", 0, 9)]);
        push_layers(&mut bad, &[(4, STATE_LEN)]);
        assert!(Mlp::from_bytes(&bad).is_err());
        let mut bad = b"MJNN".to_vec();
        bad.extend(2u32.to_le_bytes());
        push_slices(&mut bad, &[("hidden", 0, STATE_LEN)]);
        push_slices(&mut bad, &[]);
        push_layers(&mut bad, &[(4, STATE_LEN)]);
        assert!(Mlp::from_bytes(&bad).is_err());
    }

    /// Plays `steps` moves of a seeded hand with the `fast` bot; `None` if it ended.
    fn mid_hand(seed: u64, steps: usize) -> Option<State> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let bot = Bot::by_name("fast").unwrap();
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        for _ in 0..steps {
            if s.is_terminal() {
                return None;
            }
            let legal = s.legal_actions_vec();
            let a = bot.choose(&s, &legal, &mut rng);
            s.apply(a);
        }
        (!s.is_terminal()).then_some(s)
    }

    #[test]
    fn discard_block_lists_the_last_eight_per_opponent() {
        let s = (0..50)
            .find_map(|seed| mid_hand(seed, 60))
            .expect("some hand still running after 60 moves");
        let me = s.current_player().unwrap();
        let mut x = vec![0.0; DISCARD_LEN];
        encode_discards(&s, &mut x);
        let mut seen: [Vec<u8>; 4] = Default::default();
        for e in s.events() {
            if let Event::Discard { seat, tile, .. } = *e {
                seen[(seat as usize + 4 - me) % 4].push(tile.index());
            }
        }
        for r in 1..4 {
            let block = &x[(r - 1) * DISCARD_HISTORY * NUM_KINDS..r * DISCARD_HISTORY * NUM_KINDS];
            let recent: Vec<u8> = seen[r]
                .iter()
                .rev()
                .take(DISCARD_HISTORY)
                .copied()
                .collect();
            assert_eq!(block.iter().sum::<f32>() as usize, recent.len());
            for (k, &t) in recent.iter().enumerate() {
                assert_eq!(block[k * NUM_KINDS + t as usize], 1.0);
            }
        }
    }

    /// AC3's last clause: two positions that differ only in hidden tiles give
    /// identical belief outputs (the v2 input is public information only).
    #[test]
    fn hidden_tiles_do_not_change_v2_outputs() {
        let net = Mlp::from_bytes(&tiny_v2()).unwrap();
        let belief = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/belief.mjnn");
        let trained = belief.exists().then(|| Mlp::load(&belief).unwrap());
        let mut rng = SmallRng::seed_from_u64(11);
        let mut checked = 0;
        for seed in 0..40 {
            let Some(s) = mid_hand(seed, 10 + (seed as usize * 7) % 70) else {
                continue;
            };
            let other = s.determinize(s.current_player().unwrap(), &mut rng);
            assert_ne!(
                s.hand((s.current_player().unwrap() + 1) % 4).tiles().len(),
                0
            );
            assert_eq!(net.encode_input(&s), net.encode_input(&other));
            assert_eq!(net.forward_state(&s), net.forward_state(&other));
            if let Some(t) = &trained {
                let y = t.forward_state(&s);
                assert_eq!(y, t.forward_state(&other));
                assert!(y.iter().all(|v| v.is_finite()));
            }
            checked += 1;
        }
        assert!(checked >= 20);
    }

    /// Plan 2026-11-16 Task 57: a CNN's own value layers stored apart as a
    /// [`ValueHead`] read the same values, bit for bit, as the network's `value`
    /// output; the leaf reads the same points through either.
    #[test]
    fn a_value_head_apart_reads_as_the_networks_own() {
        use crate::pimc::LeafValue;
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/stage-imitation.mjnn");
        let net = Arc::new(Mlp::load(&path).expect("models/stage-imitation.mjnn is in git"));
        let head = Arc::new(ValueHead::from_bytes(&net.value_head_bytes().unwrap()).unwrap());
        let own = LeafValue::new(Arc::clone(&net), 4).unwrap();
        let apart = own.clone().with_head(Arc::clone(&head)).unwrap();
        let range = net.output("value").unwrap();
        let mut checked = 0;
        for seed in 0..12 {
            let Some(s) = mid_hand(seed, 8 + (seed as usize * 5) % 50) else {
                continue;
            };
            let x = net.encode_input(&s);
            assert_eq!(head.values(&net, &x)[..], net.forward(&x)[range.clone()]);
            for seat in 0..4 {
                assert_eq!(
                    own.points(&s, seat).to_bits(),
                    apart.points(&s, seat).to_bits()
                );
            }
            checked += 1;
        }
        assert!(checked >= 6);
        // A dense network has no merged output for a head to read; a network file
        // is not a head file.
        let dense = Mlp::from_bytes(&tiny_v2()).unwrap();
        assert!(head.fits(&dense).is_err() && dense.value_head_bytes().is_none());
        assert!(ValueHead::from_bytes(&tiny_v2()).is_err());
    }
}
