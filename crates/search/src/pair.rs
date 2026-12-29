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
//! A pair may be **split by suit** (plan Task 84). Its hand part then works on
//! each suit apart: a layer reads that suit's own inputs, the public scales of
//! that suit and the suit's own summary, and the three suits are joined once at
//! the end. A suit's work then depends only on the seen choice and that suit's
//! inputs, so a caller can keep it ([`PairNet::suit_key`],
//! [`PairNet::suit_work`], [`PairNet::join`]): a guessed hand that differs from
//! an earlier one in one suit pays for that suit and the join.
//!
//! Trained in PyTorch and written by `experiments/two_tower.py` (`TwoTower`,
//! `export`), which also documents the layers.
//!
//! **File**: MJNN version 3 with the architecture name [`ARCH`]: the trunk's own
//! input slices, one output slice `policy` (134 values), the suit-shared CNN's
//! hyper-parameters and `hand_channels`, `hand_hidden` and `hand_blocks` (and
//! `hand_split` 1 for a pair split by suit, whose `blocks.<i>.ctx` read a
//! suit's own summary of `2 x hand_channels` numbers), the
//! CNN's tensors under their own names, and under `pair.`: `keep` (1 for an
//! input the public part reads), `reads` (1 for each of the 26 feature planes
//! and 49 feature scalars the hand part reads, then 1 if it reads the seat's own
//! passed-win lock), and the layers `stem`, `rest1`, `blocks.<i>.ctx`,
//! `blocks.<i>.conv1`, `blocks.<i>.conv2`, `merge`, `zproj`, `suit_policy`,
//! `honour_policy`, `to_y`, `to_g`, `pub_suit` and `pub_honour` (`.weight` and
//! `.bias`, PyTorch's shapes). Any other tensor is an error. [`crate::net::Mlp`]
//! refuses such a file.

use crate::cnn::{relu, Conv, Dense, SuitCnn, Turned, GLOBAL_CODES, HONOUR_POLICY, POLICY_LEN};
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
    /// Whether the hand part works on each suit apart (see the module docs).
    split: bool,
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
        let split = match hp.get("hand_split").copied().unwrap_or(0) {
            0 => false,
            1 => true,
            v => return Err(format!("hyper-parameter hand_split is {v}, not 0 or 1")),
        };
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
        // A split pair's block reads the suit's own summary; the other one's
        // reads all three suits' and the honour side.
        let ctx_in = if split { 2 * ch } else { 2 * ch + hh };
        let mut blocks = Vec::with_capacity(nb);
        for i in 0..nb {
            blocks.push(HandBlock {
                ctx: t.dense(&format!("pair.blocks.{i}.ctx"), ch, ctx_in)?,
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
            split,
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

    /// Whether the hand part works on each suit apart (see the module docs).
    pub fn is_split(&self) -> bool {
        self.split
    }

    /// Multiply-adds of the hand part for one guessed hand with nothing kept:
    /// its own layers, one output layer (the public change is summed in once
    /// for a seen choice) and the scales (`two_tower.TwoTower.hand_side`).
    pub fn hand_work(&self) -> usize {
        if let Some(suit) = self.suit_size() {
            return 3 * suit + self.join_size();
        }
        let (ch, hh, nb) = (self.ch, self.rest1.out, self.blocks.len());
        let np = self.planes.len();
        let cells = 3 * SUIT_LEN;
        np * ch * KERNEL * cells
            + nb * (2 * ch * ch * KERNEL * cells + (2 * ch + hh) * ch)
            + (1 + 2 * nb) * ch * cells
            + self.join_size()
    }

    /// For a pair split by suit: the multiply-adds of one suit's work
    /// ([`Self::suit_work`]), which a caller can keep.
    pub fn suit_size(&self) -> Option<usize> {
        let (ch, nb, np) = (self.ch, self.blocks.len(), self.planes.len());
        self.split.then(|| {
            np * ch * KERNEL * SUIT_LEN
                + nb * (2 * ch * ch * KERNEL * SUIT_LEN + 2 * ch * ch)
                + (1 + 2 * nb) * ch * SUIT_LEN
        })
    }

    /// The multiply-adds every guessed hand pays after the suits' work: the
    /// honour side, the merge and one output layer ([`Self::join`]).
    pub fn join_size(&self) -> usize {
        let (ch, hh) = (self.ch, self.rest1.out);
        self.rest1.inp * hh
            + (2 * ch + hh) * hh
            + hh * ch
            + ch * 4 * 3 * SUIT_LEN
            + hh * HONOUR_POLICY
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
        let h = self.honours(input, handed);
        let y: [Vec<f32>; 3] = if self.split {
            std::array::from_fn(|s| self.suit_alone(input, handed, s))
        } else {
            self.suits_together(input, handed, &h)
        };
        self.finish(handed, &h, [&y[0], &y[1], &y[2]])
    }

    /// For a pair split by suit: the bits of the inputs the hand part reads of
    /// suit `s` (0 to 2), plane by plane. With the seen choice and `s` they
    /// name that suit's work ([`Self::suit_work`]).
    ///
    /// # Panics
    /// Panics unless `input` has [`Self::input_len`] numbers and `s` is a suit.
    pub fn suit_key(&self, input: &[f32], s: usize) -> Vec<u32> {
        let mut key = Vec::with_capacity(self.planes.len() * SUIT_LEN);
        self.suit_key_into(input, s, &mut key);
        key
    }

    /// [`Self::suit_key`] written into `key` (emptied first), so a caller that
    /// asks one key after another allocates nothing.
    ///
    /// # Panics
    /// As [`Self::suit_key`].
    pub fn suit_key_into(&self, input: &[f32], s: usize, key: &mut Vec<u32>) {
        assert_eq!(input.len(), self.keep.len(), "the pair's input row");
        assert!(s < 3, "suit {s}");
        key.clear();
        for &at in &self.planes {
            let from = at + s * SUIT_LEN;
            key.extend(input[from..from + SUIT_LEN].iter().map(|v| v.to_bits()));
        }
    }

    /// For a pair split by suit: the hand part's work on suit `s` of the
    /// guessed hand of `input`, before the suits are joined. It reads only
    /// the inputs of [`Self::suit_key`] and what the public part handed over,
    /// so two guessed hands with the same key at one seen choice share it.
    ///
    /// # Panics
    /// Panics if the pair is not split by suit, unless `input` has
    /// [`Self::input_len`] numbers, or unless `s` is a suit.
    pub fn suit_work(&self, input: &[f32], handed: &Handed, s: usize) -> Vec<f32> {
        assert!(self.split, "an unsplit pair's suits work together");
        assert_eq!(input.len(), self.keep.len(), "the pair's input row");
        assert!(s < 3, "suit {s}");
        self.suit_alone(input, handed, s)
    }

    /// For a pair split by suit: the scores of [`Self::price`] from the three
    /// suits' work `y` ([`Self::suit_work`], in suit order), bit for bit.
    ///
    /// # Panics
    /// Panics if the pair is not split by suit, unless `input` has
    /// [`Self::input_len`] numbers, or unless each part of `y` is a suit's work.
    pub fn join(&self, input: &[f32], handed: &Handed, y: [&[f32]; 3]) -> Vec<f32> {
        assert!(self.split, "an unsplit pair's suits work together");
        assert_eq!(input.len(), self.keep.len(), "the pair's input row");
        for ys in y {
            assert_eq!(ys.len(), SUIT_LEN * self.ch, "a suit's work");
        }
        let h = self.honours(input, handed);
        self.finish(handed, &h, y)
    }

    /// For a pair split by suit: how many numbers one suit's work has
    /// ([`Self::suit_work`]).
    pub fn suit_len(&self) -> usize {
        SUIT_LEN * self.ch
    }

    /// The scratch space of [`Self::suit_work_into`] and [`Self::join_codes`].
    pub fn lean(&self) -> Lean {
        let (ch, hh) = (self.ch, self.rest1.out);
        Lean {
            w: self.work(),
            stem: self.stem.turned(),
            blocks: self
                .blocks
                .iter()
                .map(|b| [b.ctx.turned(), b.conv1.turned(), b.conv2.turned()])
                .collect(),
            rest1: self.rest1.turned(),
            merge: self.merge.turned(),
            zproj: self.zproj.turned(),
            pool: vec![0.0f32; 2 * ch + hh],
            rest: vec![0.0f32; self.rest1.inp],
            h: vec![0.0f32; hh],
            z: vec![0.0f32; hh],
            zq: vec![0.0f32; ch],
            cell: vec![0.0f32; ch],
        }
    }

    /// [`Self::suit_work`] written into `ys` ([`Self::suit_len`] numbers), bit
    /// for bit. The layers' weights are turned and nothing is allocated, so it
    /// is the way to price one guessed hand after another.
    ///
    /// # Panics
    /// As [`Self::suit_work`], and unless `ys` has [`Self::suit_len`] numbers
    /// and `lean` is this pair's ([`Self::lean`]).
    pub fn suit_work_into(
        &self,
        input: &[f32],
        handed: &Handed,
        s: usize,
        lean: &mut Lean,
        ys: &mut [f32],
    ) {
        assert!(self.split, "an unsplit pair's suits work together");
        assert_eq!(input.len(), self.keep.len(), "the pair's input row");
        assert!(s < 3, "suit {s}");
        assert_eq!(ys.len(), SUIT_LEN * self.ch, "a suit's work");
        let ch = self.ch;
        self.stem_suit(input, handed, s, Some(&lean.stem), &mut lean.w, ys);
        for (n, turned) in lean.blocks.iter().enumerate() {
            own_pool_into(ys, ch, &mut lean.pool[..2 * ch]);
            turned[0].apply(&lean.pool[..2 * ch], 0, &mut lean.w.ctx);
            let convs = Some([&turned[1], &turned[2]]);
            self.block_suit(n, handed, s, convs, &mut lean.w, ys);
        }
    }

    /// For a pair split by suit: the scores [`Self::join`] gives the action
    /// codes `codes`, in their order and bit for bit, written into `out`
    /// (emptied first). Only those scores are worked out, the layers' weights
    /// are turned, and nothing is allocated once `out` has room.
    ///
    /// # Panics
    /// As [`Self::join`]; also if a code is not an action code or `lean` is
    /// not this pair's ([`Self::lean`]).
    pub fn join_codes(
        &self,
        input: &[f32],
        handed: &Handed,
        y: [&[f32]; 3],
        codes: impl IntoIterator<Item = usize>,
        lean: &mut Lean,
        out: &mut Vec<f32>,
    ) {
        assert!(self.split, "an unsplit pair's suits work together");
        assert_eq!(input.len(), self.keep.len(), "the pair's input row");
        for ys in y {
            assert_eq!(ys.len(), SUIT_LEN * self.ch, "a suit's work");
        }
        let (ch, hh) = (self.ch, self.rest1.out);
        // The honour side's first layer, as `honours` works it.
        let mut n = 0;
        for &at in &self.planes {
            let part = &input[at + 3 * SUIT_LEN..at + NUM_KINDS];
            lean.rest[n..n + part.len()].copy_from_slice(part);
            n += part.len();
        }
        let more = self.scalars.len();
        assert_eq!(n + more, self.rest1.inp, "the honour side's inputs");
        for (v, &i) in lean.rest[n..].iter_mut().zip(&self.scalars) {
            *v = input[i];
        }
        lean.rest1.apply(&lean.rest, 0, &mut lean.h);
        film(&mut lean.h, &handed.h_scale, &handed.h_shift);
        // The merge, as `finish` works it.
        pool_into(y, &lean.h, ch, &mut lean.pool);
        lean.merge.apply(&lean.pool, 0, &mut lean.z);
        film(&mut lean.z, &handed.z_scale, &handed.z_shift);
        lean.zproj.apply(&lean.z, 0, &mut lean.zq);
        out.clear();
        for code in codes {
            out.push(match source(code) {
                Source::Suited(tile, k) => {
                    let (ys, i) = (y[tile / SUIT_LEN], tile % SUIT_LEN);
                    let cell = lean.cell.iter_mut().zip(&ys[i * ch..(i + 1) * ch]);
                    for ((o, y), z) in cell.zip(&lean.zq) {
                        *o = relu(y + z);
                    }
                    let at = (tile * 4 + k) * ch;
                    handed.suit_b[tile * 4 + k] + dot(&handed.suit_w[at..at + ch], &lean.cell)
                }
                Source::Honour(k) => {
                    handed.honour_b[k] + dot(&handed.honour_w[k * hh..(k + 1) * hh], &lean.z)
                }
            });
        }
    }

    /// The honour side's first layer for the guessed hand of `input`.
    fn honours(&self, input: &[f32], handed: &Handed) -> Vec<f32> {
        let mut rest = Vec::with_capacity(self.rest1.inp);
        for &at in &self.planes {
            rest.extend_from_slice(&input[at + 3 * SUIT_LEN..at + NUM_KINDS]);
        }
        rest.extend(self.scalars.iter().map(|&i| input[i]));
        let mut h = vec![0.0f32; self.rest1.out];
        self.rest1.apply(&rest, &mut h, false);
        film(&mut h, &handed.h_scale, &handed.h_shift);
        h
    }

    /// After layer `m` of suit `s`: the public scale and shift, then ReLU.
    fn film(&self, handed: &Handed, m: usize, s: usize, v: &mut [f32]) {
        let at = (m * 3 * SUIT_LEN + s * SUIT_LEN) * self.ch;
        film(v, &handed.scale[at..], &handed.shift[at..]);
    }

    /// The stem on suit `s` (shared weights; `turned`: the layer with its
    /// weights turned, the same numbers), scaled: into `ys`.
    fn stem_suit(
        &self,
        input: &[f32],
        handed: &Handed,
        s: usize,
        turned: Option<&Turned>,
        w: &mut Work,
        ys: &mut [f32],
    ) {
        let np = self.planes.len();
        let pad = KERNEL / 2;
        let b = &mut w.buf[..(SUIT_LEN + KERNEL - 1) * np];
        b.fill(0.0);
        for i in 0..SUIT_LEN {
            for (q, &at) in self.planes.iter().enumerate() {
                b[(pad + i) * np + q] = input[at + s * SUIT_LEN + i];
            }
        }
        slide(&self.stem, turned, b, np, ys);
        self.film(handed, 0, s, ys);
    }

    /// Residual block `n` on suit `s`, in place in `ys`; `w.ctx` holds the
    /// block's context, already through its context layer. `turned`: the two
    /// convolutions with their weights turned, the same numbers.
    fn block_suit(
        &self,
        n: usize,
        handed: &Handed,
        s: usize,
        turned: Option<[&Turned; 2]>,
        w: &mut Work,
        ys: &mut [f32],
    ) {
        let (ch, pad) = (self.ch, KERNEL / 2);
        let blk = &self.blocks[n];
        let b = &mut w.buf[..(SUIT_LEN + KERNEL - 1) * ch];
        b.fill(0.0);
        for (to, from) in b[pad * ch..].chunks_exact_mut(ch).zip(ys.chunks_exact(ch)) {
            for ((o, y), c) in to.iter_mut().zip(from).zip(&w.ctx) {
                *o = relu(y + c);
            }
        }
        slide(&blk.conv1, turned.map(|t| t[0]), b, ch, &mut w.t1);
        self.film(handed, 1 + 2 * n, s, &mut w.t1);
        b[pad * ch..(pad + SUIT_LEN) * ch].copy_from_slice(&w.t1);
        slide(&blk.conv2, turned.map(|t| t[1]), b, ch, &mut w.t2);
        for (v, d) in ys.iter_mut().zip(&w.t2) {
            *v += d;
        }
        self.film(handed, 2 + 2 * n, s, ys);
    }

    /// The scratch space of the hand part's layers.
    fn work(&self) -> Work {
        let (ch, np) = (self.ch, self.planes.len());
        Work {
            buf: vec![0.0f32; (SUIT_LEN + KERNEL - 1) * np.max(ch)],
            ctx: vec![0.0f32; ch],
            t1: vec![0.0f32; SUIT_LEN * ch],
            t2: vec![0.0f32; SUIT_LEN * ch],
        }
    }

    /// An unsplit pair's stem and blocks: every block's context reads all
    /// three suits and the honour side `h`.
    fn suits_together(&self, input: &[f32], handed: &Handed, h: &[f32]) -> [Vec<f32>; 3] {
        let ch = self.ch;
        let mut w = self.work();
        let mut y: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; SUIT_LEN * ch]);
        for (s, ys) in y.iter_mut().enumerate() {
            self.stem_suit(input, handed, s, None, &mut w, ys);
        }
        for (n, blk) in self.blocks.iter().enumerate() {
            let all = pool([&y[0], &y[1], &y[2]], h, ch);
            blk.ctx.apply(&all, &mut w.ctx, false);
            for (s, ys) in y.iter_mut().enumerate() {
                self.block_suit(n, handed, s, None, &mut w, ys);
            }
        }
        y
    }

    /// A split pair's stem and blocks on suit `s`: every block's context is
    /// the suit's own summary.
    fn suit_alone(&self, input: &[f32], handed: &Handed, s: usize) -> Vec<f32> {
        let ch = self.ch;
        let mut w = self.work();
        let mut ys = vec![0.0f32; SUIT_LEN * ch];
        self.stem_suit(input, handed, s, None, &mut w, &mut ys);
        for (n, blk) in self.blocks.iter().enumerate() {
            blk.ctx.apply(&own_pool(&ys, ch), &mut w.ctx, false);
            self.block_suit(n, handed, s, None, &mut w, &mut ys);
        }
        ys
    }

    /// The scores from the suits' work `y` and the honour side `h`: the merge
    /// and the output layer.
    fn finish(&self, handed: &Handed, h: &[f32], y: [&[f32]; 3]) -> Vec<f32> {
        let (ch, hh) = (self.ch, self.rest1.out);
        let mut z = vec![0.0f32; hh];
        self.merge.apply(&pool(y, h, ch), &mut z, false);
        film(&mut z, &handed.z_scale, &handed.z_shift);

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

/// Scratch space of the hand part's layers ([`PairNet::work`]).
struct Work {
    /// A layer's padded input.
    buf: Vec<f32>,
    /// A block's context, through its context layer.
    ctx: Vec<f32>,
    t1: Vec<f32>,
    t2: Vec<f32>,
}

/// The hand part's layers with their weights turned, and scratch space for
/// pricing one guessed hand after another without allocating
/// ([`PairNet::lean`]).
pub struct Lean {
    w: Work,
    stem: Turned,
    /// Each block's context layer and its two convolutions.
    blocks: Vec<[Turned; 3]>,
    rest1: Turned,
    merge: Turned,
    zproj: Turned,
    /// A context layer's input: a suit's own summary, or the merge's.
    pool: Vec<f32>,
    /// The honour side's inputs, its first layer, the merged layer, its
    /// projection and one tile's cell.
    rest: Vec<f32>,
    h: Vec<f32>,
    z: Vec<f32>,
    zq: Vec<f32>,
    cell: Vec<f32>,
}

/// Where [`PairNet::finish`] takes an action code's score from.
enum Source {
    /// A suited tile (0 to 26) and its kind of move (the index in
    /// [`SUITED_CODES`]).
    Suited(usize, usize),
    /// A row of the honour layer.
    Honour(usize),
}

/// The source of action code `code`.
///
/// # Panics
/// Panics if `code` is not an action code.
fn source(code: usize) -> Source {
    for (k, &first) in SUITED_CODES.iter().enumerate() {
        if (first..first + 3 * SUIT_LEN).contains(&code) {
            return Source::Suited(code - first, k);
        }
    }
    for (k, &first) in SUITED_CODES[..3].iter().enumerate() {
        let from = first + 3 * SUIT_LEN;
        if (from..from + HONOUR_KINDS).contains(&code) {
            return Source::Honour(k * HONOUR_KINDS + code - from);
        }
    }
    let g = GLOBAL_CODES
        .iter()
        .position(|&c| c == code)
        .unwrap_or_else(|| panic!("no action code {code}"));
    Source::Honour(3 * HONOUR_KINDS + g)
}

/// The public scale `a` and shift `b` on a layer's outputs `v`, then the ReLU.
fn film(v: &mut [f32], a: &[f32], b: &[f32]) {
    for ((x, a), b) in v.iter_mut().zip(a).zip(b) {
        *x = relu(*x * a + b);
    }
}

/// The convolution `conv` over a suit's nine tiles (`padded`: `inp` numbers a
/// place, with the zeros at both ends), from its turned weights where given:
/// the same numbers.
fn slide(conv: &Conv, turned: Option<&Turned>, padded: &[f32], inp: usize, y: &mut [f32]) {
    let Some(turned) = turned else {
        return conv.apply(padded, SUIT_LEN, y);
    };
    let out = y.len() / SUIT_LEN;
    for (i, y) in y.chunks_exact_mut(out).enumerate() {
        turned.apply(&padded[i * inp..(i + KERNEL) * inp], 0, y);
    }
}

/// The larger of two numbers, as a comparison (see [`relu`]).
#[inline(always)]
fn larger(a: f32, b: f32) -> f32 {
    if b > a {
        b
    } else {
        a
    }
}

/// [`pool`] written into `ctx` (`2 * ch + h.len()` numbers), bit for bit.
fn pool_into(y: [&[f32]; 3], h: &[f32], ch: usize, ctx: &mut [f32]) {
    let (sum, rest) = ctx.split_at_mut(ch);
    let (top, tail) = rest.split_at_mut(ch);
    // Each suit's means over its tiles, eight channels at a time.
    let mut j = 0;
    while j < ch {
        let n = (ch - j).min(8);
        let p: [[f32; 8]; 3] = std::array::from_fn(|s| {
            let mut v = [0.0f32; 8];
            for ys in y[s].chunks_exact(ch) {
                for (v, y) in v.iter_mut().zip(&ys[j..j + n]) {
                    *v += y;
                }
            }
            v.map(|v| v / SUIT_LEN as f32)
        });
        for k in 0..n {
            sum[j + k] = p[0][k] + p[1][k] + p[2][k];
            top[j + k] = larger(larger(p[0][k], p[1][k]), p[2][k]);
        }
        j += n;
    }
    tail.copy_from_slice(h);
}

/// The context input `[sum over suits, max over suits, h]` of each suit's mean
/// over positions (`SuitCnn::pool`).
fn pool(y: [&[f32]; 3], h: &[f32], ch: usize) -> Vec<f32> {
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

/// A suit's own summary: each channel's mean over the suit's nine tiles, then
/// each channel's largest value (`two_tower._own_pool`).
fn own_pool(ys: &[f32], ch: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 2 * ch];
    own_pool_into(ys, ch, &mut out);
    out
}

/// [`own_pool`] written into `out` (`2 * ch` numbers).
fn own_pool_into(ys: &[f32], ch: usize, out: &mut [f32]) {
    let (mean, top) = out.split_at_mut(ch);
    mean.fill(0.0);
    top.fill(f32::NEG_INFINITY);
    for ys in ys.chunks_exact(ch) {
        for ((m, t), &v) in mean.iter_mut().zip(top.iter_mut()).zip(ys) {
            *m += v;
            *t = larger(*t, v);
        }
    }
    mean.iter_mut().for_each(|v| *v /= SUIT_LEN as f32);
}
