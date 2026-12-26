//! A weighing network in two parts (plan 2026-11-16 Tasks 80, 82 and 83; study
//! `docs/study-results/2026-12-23-move-ev.md`).
//!
//! The answer key's sampler asks a network how likely a seat's seen choice was
//! under every guessed hand of that seat. A network that reads a whole input row
//! pays its full size for each guessed hand. [`PairNet`] splits the work:
//!
//! * the **public part** is a suit-shared CNN's trunk ([`crate::cnn`]). It reads
//!   the input row with every input zeroed that depends on the seat's concealed
//!   tiles, so it runs once for a seen choice, whatever the guessed hand
//!   ([`PairNet::handed`]);
//! * the **hand part** is a small network of the same shape that reads only the
//!   inputs that depend on the concealed tiles. It runs for every guessed hand
//!   ([`PairNet::price`]). The public part hands it a scale and a shift for each
//!   of its layers and a change of its output layer's weights, and adds a term of
//!   its own to every action's score.
//!
//! Neither part reads how another seat threw a tile (the owner's ruling,
//! 2026-11-20): the file's mask zeroes those inputs with the hand's.
//!
//! Trained in PyTorch and written by `experiments/two_tower.py` (`TwoTower`,
//! `export`), which also documents the layers.
//!
//! **File**: MJNN version 3 with the architecture name [`ARCH`]: the trunk's own
//! input slices, one output slice `policy` (134 values), the suit-shared CNN's
//! hyper-parameters and `hand_channels`, `hand_hidden` and `hand_blocks`, the
//! CNN's tensors under their own names, and under `pair.`: `keep` (1 for an
//! input the public part reads), `reads` (1 for each of the 26 feature planes
//! and 49 feature scalars the hand part reads, then 1 if it reads the seat's own
//! passed-win lock), and the layers `stem`, `rest1`, `blocks.<i>.ctx`,
//! `blocks.<i>.conv1`, `blocks.<i>.conv2`, `merge`, `zproj`, `suit_policy`,
//! `honour_policy`, `to_y`, `to_g`, `pub_suit` and `pub_honour` (`.weight` and
//! `.bias`, PyTorch's shapes). Any other tensor is an error. [`crate::net::Mlp`]
//! refuses such a file.

use crate::cnn::{Conv, Dense, SuitCnn, GLOBAL_CODES, HONOUR_POLICY, POLICY_LEN};
use crate::features::{
    encode_for, encode_history_for, encode_passed_for, HONOUR_KINDS, PLANES, SCALARS, STATE_LEN,
    SUIT_LEN,
};
use crate::net::{cnn_inputs, dot, read_slices, Slice};
use mahjong_games::Game;
use mahjong_hk::{Action, State};
use mahjong_tiles::NUM_KINDS;
use std::io::Read;
use std::path::Path;

/// Architecture name in the file.
pub const ARCH: &str = "suitcnn-1+pair";
/// The passed block's plane that holds the seat's own passed-win lock.
const LOCK_PLANE: usize = 13;
/// Kernel of the hand part's convolutions.
const KERNEL: usize = 3;
/// Where a suited tile's four kinds of move start among the action codes:
/// discard, concealed kong, added kong, chow.
const SUITED_CODES: [usize; 4] = [0, 35, 69, 107];

/// One residual block of the hand part.
#[derive(Debug)]
struct HandBlock {
    ctx: Dense,
    conv1: Conv,
    conv2: Conv,
}

/// A loaded pair.
#[derive(Debug)]
pub struct PairNet {
    body: SuitCnn,
    inputs: Vec<Slice>,
    /// 1 for an input the public part reads.
    keep: Vec<f32>,
    /// Where each plane the hand part reads starts in the input row.
    planes: Vec<usize>,
    /// The single inputs the hand part reads after the planes' honour columns.
    scalars: Vec<usize>,
    /// Channels of the hand part.
    ch: usize,
    stem: Conv,
    rest1: Dense,
    blocks: Vec<HandBlock>,
    merge: Dense,
    zproj: Dense,
    suit_policy: Dense,
    honour_policy: Dense,
    to_y: Dense,
    to_g: Dense,
    pub_suit: Dense,
    pub_honour: Dense,
}

/// What the public part hands the hand part for one seen choice
/// ([`PairNet::handed`]).
#[derive(Debug, Clone)]
pub struct Handed {
    /// A scale and a shift for every cell after each of the hand part's layers:
    /// `[layer][suit][position][channel]`.
    scale: Vec<f32>,
    shift: Vec<f32>,
    /// The same for the honour side's first layer and for the merged output.
    h_scale: Vec<f32>,
    h_shift: Vec<f32>,
    z_scale: Vec<f32>,
    z_shift: Vec<f32>,
    /// The output layer of the suited tiles, the public change added:
    /// `[suit][position][kind][channel]`, and its bias with the public term.
    suit_w: Vec<f32>,
    suit_b: Vec<f32>,
    /// The same for the honour tiles and the moves that name no tile.
    honour_w: Vec<f32>,
    honour_b: Vec<f32>,
}

impl PairNet {
    /// Loads a pair's file.
    pub fn load(path: impl AsRef<Path>) -> Result<PairNet, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parses a pair's file (see the module docs).
    pub fn from_bytes(bytes: &[u8]) -> Result<PairNet, String> {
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
        if !body.reads_passed() {
            return Err("a pair's public part reads the passed block".into());
        }
        let policy = Slice {
            name: "policy".into(),
            range: 0..POLICY_LEN,
        };
        if outputs != [policy] {
            return Err(format!(
                "a pair has one output slice, `policy` of {POLICY_LEN} values"
            ));
        }
        let get = |k: &str| {
            hp.get(k)
                .copied()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("hyper-parameter {k} missing"))
        };
        let (ch, hh, nb) = (
            get("hand_channels")?,
            get("hand_hidden")?,
            get("hand_blocks")?,
        );
        let (c, m) = (body.channels(), body.merge_len());

        let keep = t.take("pair.keep", &[body.input_len()])?;
        let reads = t.take("pair.reads", &[PLANES + SCALARS + 1])?;
        if keep.iter().chain(&reads).any(|&k| k != 0.0 && k != 1.0) {
            return Err("pair.keep or pair.reads holds a value other than 0 and 1".into());
        }
        let mut planes: Vec<usize> = (0..PLANES)
            .filter(|&p| reads[p] == 1.0)
            .map(|p| p * NUM_KINDS)
            .collect();
        if reads[PLANES + SCALARS] == 1.0 {
            planes.push(STATE_LEN + LOCK_PLANE * NUM_KINDS);
        }
        let scalars: Vec<usize> = (0..SCALARS)
            .filter(|&s| reads[PLANES + s] == 1.0)
            .map(|s| PLANES * NUM_KINDS + s)
            .collect();
        if planes.is_empty() {
            return Err("the hand part reads no plane".into());
        }
        let both = planes
            .iter()
            .flat_map(|&at| at..at + NUM_KINDS)
            .chain(scalars.iter().copied())
            .find(|&i| keep[i] != 0.0);
        if let Some(i) = both {
            return Err(format!("input {i} is read by both parts"));
        }

        // A 1×1 convolution is a dense layer over channels.
        let mut point = |name: &str, out: usize, inp: usize| -> Result<Dense, String> {
            Ok(Dense {
                out,
                inp,
                w: t.take(&format!("{name}.weight"), &[out, inp, 1])?,
                b: t.take(&format!("{name}.bias"), &[out])?,
            })
        };
        let mods = 1 + 2 * nb;
        let suit_policy = point("pair.suit_policy", 4, ch)?;
        let to_y = point("pair.to_y", 2 * ch * mods + 4 * ch, c)?;
        let pub_suit = point("pair.pub_suit", 4, c)?;
        let np = planes.len();
        let mut blocks = Vec::with_capacity(nb);
        for i in 0..nb {
            blocks.push(HandBlock {
                ctx: t.dense(&format!("pair.blocks.{i}.ctx"), ch, 2 * ch + hh)?,
                conv1: t.conv(&format!("pair.blocks.{i}.conv1"), ch, ch, KERNEL)?,
                conv2: t.conv(&format!("pair.blocks.{i}.conv2"), ch, ch, KERNEL)?,
            });
        }
        let net = PairNet {
            stem: t.conv("pair.stem", ch, np, KERNEL)?,
            rest1: t.dense("pair.rest1", hh, np * HONOUR_KINDS + scalars.len())?,
            blocks,
            merge: t.dense("pair.merge", hh, 2 * ch + hh)?,
            zproj: t.dense("pair.zproj", ch, hh)?,
            suit_policy,
            honour_policy: t.dense("pair.honour_policy", HONOUR_POLICY, hh)?,
            to_y,
            to_g: t.dense("pair.to_g", 4 * hh + HONOUR_POLICY * hh, m)?,
            pub_suit,
            pub_honour: t.dense("pair.pub_honour", HONOUR_POLICY, m)?,
            body,
            inputs,
            keep,
            planes,
            scalars,
            ch,
        };
        if let Some(extra) = t.left() {
            return Err(format!("unexpected tensor {extra}"));
        }
        if !r.is_empty() {
            return Err(format!("{} bytes after the last tensor", r.len()));
        }
        Ok(net)
    }

    /// The named input slices, in file order.
    pub fn inputs(&self) -> &[Slice] {
        &self.inputs
    }

    /// Length of the input row.
    pub fn input_len(&self) -> usize {
        self.keep.len()
    }

    /// The inputs the public part reads, in rising order.
    pub fn public_inputs(&self) -> Vec<usize> {
        (0..self.keep.len())
            .filter(|&i| self.keep[i] == 1.0)
            .collect()
    }

    /// The inputs the hand part reads, in rising order.
    pub fn hand_inputs(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .planes
            .iter()
            .flat_map(|&at| at..at + NUM_KINDS)
            .chain(self.scalars.iter().copied())
            .collect();
        out.sort_unstable();
        out
    }

    /// Multiply-adds of the hand part for one guessed hand: its own layers, one
    /// output layer (the public change is summed in once for a seen choice) and
    /// the scales (`two_tower.TwoTower.hand_side`).
    pub fn hand_work(&self) -> usize {
        let (ch, hh, nb) = (self.ch, self.rest1.out, self.blocks.len());
        let np = self.planes.len();
        let cells = 3 * SUIT_LEN;
        np * ch * KERNEL * cells
            + self.rest1.inp * hh
            + nb * (2 * ch * ch * KERNEL * cells + (2 * ch + hh) * ch)
            + (2 * ch + hh) * hh
            + hh * ch
            + ch * 4 * cells
            + hh * HONOUR_POLICY
            + (1 + 2 * nb) * ch * cells
            + 2 * hh
    }

    /// The input row of the player to act in `state`: the trunk's slices, as
    /// [`crate::net::Mlp::encode_input`] fills them.
    ///
    /// # Panics
    /// Panics if the hand is over.
    pub fn encode(&self, state: &State) -> Vec<f32> {
        let me = state.current_player().expect("hand in progress");
        let mut x = vec![0.0f32; self.input_len()];
        for s in &self.inputs {
            let part = &mut x[s.range.clone()];
            match s.name.as_str() {
                "features" => encode_for(state, me, part),
                "passed" => encode_passed_for(state, me, part),
                "history" => encode_history_for(state, me, part),
                _ => {}
            }
        }
        x
    }

    /// What the public part hands over for the seen choice of `input`. It reads
    /// no input that depends on the seat's concealed tiles, so every guessed
    /// hand of the seat at that choice gets the same.
    ///
    /// # Panics
    /// Panics unless `input` has [`Self::input_len`] numbers.
    pub fn handed(&self, input: &[f32]) -> Handed {
        assert_eq!(input.len(), self.keep.len(), "the pair's input row");
        let x: Vec<f32> = input.iter().zip(&self.keep).map(|(v, k)| v * k).collect();
        let (y, _, z) = self.body.trunk(&x);
        let (c, ch, hh) = (self.to_y.inp, self.ch, self.rest1.out);
        let mods = 1 + 2 * self.blocks.len();
        let cells = 3 * SUIT_LEN;

        let mut scale = vec![0.0f32; mods * cells * ch];
        let mut shift = vec![0.0f32; mods * cells * ch];
        let mut suit_w = vec![0.0f32; cells * 4 * ch];
        let mut suit_b = vec![0.0f32; cells * 4];
        let mut ty = vec![0.0f32; self.to_y.out];
        let mut ps = [0.0f32; 4];
        for (s, ys) in y.iter().enumerate() {
            for i in 0..SUIT_LEN {
                let cell = s * SUIT_LEN + i;
                let yc = &ys[i * c..(i + 1) * c];
                self.to_y.apply(yc, &mut ty, false);
                for m in 0..mods {
                    let at = (m * cells + cell) * ch;
                    for j in 0..ch {
                        scale[at + j] = 1.0 + ty[2 * m * ch + j];
                        shift[at + j] = ty[(2 * m + 1) * ch + j];
                    }
                }
                self.pub_suit.apply(yc, &mut ps, false);
                for k in 0..4 {
                    let at = (cell * 4 + k) * ch;
                    for j in 0..ch {
                        suit_w[at + j] =
                            self.suit_policy.w[k * ch + j] + ty[2 * mods * ch + k * ch + j];
                    }
                    suit_b[cell * 4 + k] = self.suit_policy.b[k] + ps[k];
                }
            }
        }

        let mut tg = vec![0.0f32; self.to_g.out];
        self.to_g.apply(&z, &mut tg, false);
        let mut honour_b = vec![0.0f32; HONOUR_POLICY];
        self.pub_honour.apply(&z, &mut honour_b, false);
        for (b, own) in honour_b.iter_mut().zip(&self.honour_policy.b) {
            *b += own;
        }
        Handed {
            scale,
            shift,
            h_scale: tg[..hh].iter().map(|v| 1.0 + v).collect(),
            h_shift: tg[hh..2 * hh].to_vec(),
            z_scale: tg[2 * hh..3 * hh].iter().map(|v| 1.0 + v).collect(),
            z_shift: tg[3 * hh..4 * hh].to_vec(),
            suit_w,
            suit_b,
            honour_w: self
                .honour_policy
                .w
                .iter()
                .zip(&tg[4 * hh..])
                .map(|(w, d)| w + d)
                .collect(),
            honour_b,
        }
    }

    /// The score of every action code (134) for the guessed hand of `input`,
    /// with what the public part handed over for its seen choice.
    ///
    /// # Panics
    /// Panics unless `input` has [`Self::input_len`] numbers.
    pub fn price(&self, input: &[f32], handed: &Handed) -> Vec<f32> {
        assert_eq!(input.len(), self.keep.len(), "the pair's input row");
        let (ch, hh, np) = (self.ch, self.rest1.out, self.planes.len());
        let cells = 3 * SUIT_LEN;
        let pad = KERNEL / 2;
        // After layer `m`, suit `s`: scale and shift, then ReLU.
        let film = |m: usize, s: usize, v: &mut [f32]| {
            let at = (m * cells + s * SUIT_LEN) * ch;
            let (a, b) = (&handed.scale[at..], &handed.shift[at..]);
            for (j, x) in v.iter_mut().enumerate() {
                *x = (*x * a[j] + b[j]).max(0.0);
            }
        };

        // The honour side's first layer.
        let mut rest = Vec::with_capacity(self.rest1.inp);
        for &at in &self.planes {
            rest.extend_from_slice(&input[at + 3 * SUIT_LEN..at + NUM_KINDS]);
        }
        rest.extend(self.scalars.iter().map(|&i| input[i]));
        let mut h = vec![0.0f32; hh];
        self.rest1.apply(&rest, &mut h, false);
        for (j, v) in h.iter_mut().enumerate() {
            *v = (*v * handed.h_scale[j] + handed.h_shift[j]).max(0.0);
        }

        // Stem, per suit (shared weights).
        let padded = |inp: usize| (SUIT_LEN + KERNEL - 1) * inp;
        let mut buf = vec![0.0f32; padded(np.max(ch))];
        let mut y: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; SUIT_LEN * ch]);
        for (s, ys) in y.iter_mut().enumerate() {
            let b = &mut buf[..padded(np)];
            b.fill(0.0);
            for i in 0..SUIT_LEN {
                for (q, &at) in self.planes.iter().enumerate() {
                    b[(pad + i) * np + q] = input[at + s * SUIT_LEN + i];
                }
            }
            self.stem.apply(b, SUIT_LEN, ys);
            film(0, s, ys);
        }

        // Residual blocks with the cross-suit context.
        let mut ctx = vec![0.0f32; ch];
        let mut t1 = vec![0.0f32; SUIT_LEN * ch];
        let mut t2 = vec![0.0f32; SUIT_LEN * ch];
        for (n, blk) in self.blocks.iter().enumerate() {
            blk.ctx.apply(&pool(&y, &h, ch), &mut ctx, false);
            for (s, ys) in y.iter_mut().enumerate() {
                let b = &mut buf[..padded(ch)];
                b.fill(0.0);
                for i in 0..SUIT_LEN {
                    for j in 0..ch {
                        b[(pad + i) * ch + j] = (ys[i * ch + j] + ctx[j]).max(0.0);
                    }
                }
                blk.conv1.apply(b, SUIT_LEN, &mut t1);
                film(1 + 2 * n, s, &mut t1);
                b[pad * ch..(pad + SUIT_LEN) * ch].copy_from_slice(&t1);
                blk.conv2.apply(b, SUIT_LEN, &mut t2);
                for (v, d) in ys.iter_mut().zip(&t2) {
                    *v += d;
                }
                film(2 + 2 * n, s, ys);
            }
        }

        // Merge.
        let mut z = vec![0.0f32; hh];
        self.merge.apply(&pool(&y, &h, ch), &mut z, false);
        for (j, v) in z.iter_mut().enumerate() {
            *v = (*v * handed.z_scale[j] + handed.z_shift[j]).max(0.0);
        }

        // The suited tiles.
        let mut out = vec![0.0f32; POLICY_LEN];
        let mut zq = vec![0.0f32; ch];
        self.zproj.apply(&z, &mut zq, false);
        let mut cell = vec![0.0f32; ch];
        for (s, ys) in y.iter().enumerate() {
            for i in 0..SUIT_LEN {
                for j in 0..ch {
                    cell[j] = (ys[i * ch + j] + zq[j]).max(0.0);
                }
                let tile = s * SUIT_LEN + i;
                for (k, first) in SUITED_CODES.iter().enumerate() {
                    let at = (tile * 4 + k) * ch;
                    out[first + tile] =
                        handed.suit_b[tile * 4 + k] + dot(&handed.suit_w[at..at + ch], &cell);
                }
            }
        }
        // The honour tiles and the moves that name no tile.
        let hp: Vec<f32> = (0..HONOUR_POLICY)
            .map(|k| handed.honour_b[k] + dot(&handed.honour_w[k * hh..(k + 1) * hh], &z))
            .collect();
        for j in 0..HONOUR_KINDS {
            out[27 + j] = hp[j];
            out[62 + j] = hp[HONOUR_KINDS + j];
            out[96 + j] = hp[2 * HONOUR_KINDS + j];
        }
        for (g, &code) in GLOBAL_CODES.iter().enumerate() {
            out[code] = hp[3 * HONOUR_KINDS + g];
        }
        out
    }

    /// [`Self::handed`] followed by [`Self::price`]: the scores of one row.
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        self.price(input, &self.handed(input))
    }

    /// The scores of each legal action in `state` (same order as `legal`).
    pub fn scores(&self, state: &State, legal: &[Action]) -> Vec<f32> {
        let out = self.forward(&self.encode(state));
        legal.iter().map(|a| out[a.code() as usize]).collect()
    }
}

/// The context input `[sum over suits, max over suits, h]` of each suit's mean
/// over positions (`SuitCnn::pool`).
fn pool(y: &[Vec<f32>; 3], h: &[f32], ch: usize) -> Vec<f32> {
    let pooled: [Vec<f32>; 3] = std::array::from_fn(|s| {
        let mut p = vec![0.0f32; ch];
        for i in 0..SUIT_LEN {
            for (pc, v) in p.iter_mut().zip(&y[s][i * ch..(i + 1) * ch]) {
                *pc += v;
            }
        }
        p.iter_mut().for_each(|v| *v /= SUIT_LEN as f32);
        p
    });
    let mut ctx = Vec::with_capacity(2 * ch + h.len());
    ctx.extend((0..ch).map(|j| pooled[0][j] + pooled[1][j] + pooled[2][j]));
    ctx.extend((0..ch).map(|j| pooled[0][j].max(pooled[1][j]).max(pooled[2][j])));
    ctx.extend_from_slice(h);
    ctx
}
