//! The hand-drawing network (plan 2026-11-16 Task 59; trained by
//! `experiments/hand_model.py`, study `docs/study-results/2026-12-15-answer-key.md`
//! section 6): a joint guess of the three other hands, read from the network
//! input row of the player to act.
//!
//! The model fills the hands one count at a time: the seat after the player,
//! the one across, the one before; within a hand the 34 tile kinds in order.
//! Each count is drawn given the counts already drawn, and a count the hidden
//! tiles or the hand's size rule out is never drawn, so every draw is a whole
//! layout the position allows and its chance under the model is known exactly.
//! A `ready` model first draws how far from ready each hand is (0 ready, 1, 2,
//! 3 or more tiles away) and fills the hand knowing that; `tries` fills a hand
//! again, up to that many times in all, while it does not come out as far from
//! ready as was drawn. A `blind` model reads none of the other seats'
//! drawn-tile marks (the owner's ruling, 2026-11-20): its file carries the mask.
//!
//! This is a port of `HandNet`'s `encode`, `heads`, `step_logits`,
//! `class_logits`, `step_features`, `scan_hands`, `allowed` and `draw_layouts`
//! (one layout at a time). The file is written by `hand_model.py export`
//! (format in [`HandModel::from_bytes`]); a test pins the log chance of fixed
//! layouts to PyTorch's and the draws' tile counts to PyTorch's draws
//! (`crates/search/tests/hand_model.rs`).

use crate::net::dot;
use mahjong_analysis::shanten;
use mahjong_tiles::{Tile, TileCounts};
use rand::Rng;
use std::io::Read;
use std::sync::{Arc, Mutex};

/// Tile kinds a hand is filled over.
pub const KINDS: usize = 34;
/// The other seats, in the order they are filled (after the player, across, before).
pub const SEATS: usize = 3;
/// Counts drawn for a layout.
pub const STEPS: usize = SEATS * KINDS;
/// A count is 0 to 4.
const VALUES: usize = 5;
/// How far from ready: 0 ready, 1, 2, and 3 for three tiles or more.
const CLASSES: usize = 4;
/// Width of a step's features (`step_features` without the scan).
const FEATS: usize = 4 * KINDS + 4 * VALUES + 3 * VALUES + 3 + SEATS + SEATS + KINDS;
/// Width of the scan's reading as one-hot features.
const SCAN: usize = 3 * VALUES + 4 + 6;

/// The three other hands of a layout, in fill order, as counts a kind.
pub type Layout = [[u8; KINDS]; SEATS];
/// The one-at-a-time guess: for each other hand, in fill order, and each tile
/// kind the chance that the hand holds 0 to 4 of it ([`HandModel::table`]).
pub type Table = [[[f64; VALUES]; KINDS]; SEATS];

/// A dense layer, weights row-major (`out` rows of `inp`).
#[derive(Debug)]
struct Dense {
    out: usize,
    inp: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Dense {
    fn apply(&self, x: &[f32], y: &mut [f32]) {
        for (o, yo) in y.iter_mut().enumerate().take(self.out) {
            *yo = self.b[o] + dot(&self.w[o * self.inp..(o + 1) * self.inp], x);
        }
    }

    /// Row `o`'s weights on inputs `range`.
    fn row(&self, o: usize, from: usize, to: usize) -> &[f32] {
        &self.w[o * self.inp + from..o * self.inp + to]
    }

    /// The weights of inputs `from..` laid out input by input (`(inp - from) x out`),
    /// for adding up the columns of a sparse input.
    fn columns_from(&self, from: usize) -> Vec<f32> {
        let mut t = vec![0.0; (self.inp - from) * self.out];
        for o in 0..self.out {
            for j in from..self.inp {
                t[(j - from) * self.out + o] = self.w[o * self.inp + j];
            }
        }
        t
    }
}

/// The hand-drawing network (see the module docs).
#[derive(Debug)]
pub struct HandModel {
    inputs: usize,
    width: usize,
    ctx: usize,
    glob_width: usize,
    scan: bool,
    ready: bool,
    /// 1 for an input the model reads, 0 for a drawn-tile mark (`blind`).
    keep: Option<Vec<f32>>,
    bias: Vec<f32>,
    /// One row of `width` an input.
    bag: Vec<f32>,
    mid: Dense,
    pos: Dense,
    glob: Dense,
    marg: Dense,
    dec0: Dense,
    /// `dec0`'s weights on the step features (and the class), input by input.
    dec0_feats: Vec<f32>,
    dec2: Dense,
    dec4: Dense,
    cls0: Option<Dense>,
    cls0_feats: Vec<f32>,
    cls2: Option<Dense>,
    /// The last input row read and what it gives (the sampler asks once a layout).
    cache: Mutex<Option<(Vec<f32>, Arc<Prepared>)>>,
}

/// What a position's input row gives every step: the one-at-a-time logits and
/// the first decoder layer's part that does not change within the position.
#[derive(Debug)]
pub struct Prepared {
    /// `STEPS x 5`.
    marg: Vec<f32>,
    /// `STEPS x dec`: `dec0`'s bias plus its weights on the step's context and
    /// the whole-position context.
    dec_base: Vec<f32>,
    /// `SEATS x dec`: the same for the class layer at each hand's first step.
    cls_base: Vec<f32>,
}

fn read_u32(r: &mut &[u8]) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

/// An IEEE half-precision number as `f32`.
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    let bits = match (exp, frac) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: frac x 2^-24.
            let v = frac as f32 * f32::from_bits(0x3380_0000);
            return if sign != 0 { -v } else { v };
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, _) => sign | 0x7fc0_0000,
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(bits)
}

/// A tensor of `n` numbers: a `u32` count, then the numbers (`f32` or `f16`).
fn read_tensor(r: &mut &[u8], n: usize, half: bool, name: &str) -> Result<Vec<f32>, String> {
    let len = read_u32(r)? as usize;
    if len != n {
        return Err(format!("tensor {name}: {len} numbers, expected {n}"));
    }
    let size = if half { 2 } else { 4 };
    if r.len() < n * size {
        return Err(format!("tensor {name}: the file ends early"));
    }
    let (bytes, rest) = r.split_at(n * size);
    *r = rest;
    Ok(if half {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect()
    } else {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    })
}

fn dense(r: &mut &[u8], out: usize, inp: usize, half: bool, name: &str) -> Result<Dense, String> {
    Ok(Dense {
        out,
        inp,
        w: read_tensor(r, out * inp, half, &format!("{name}.weight"))?,
        b: read_tensor(r, out, half, &format!("{name}.bias"))?,
    })
}

/// One-hot index of `x` clamped to `0..n`.
fn hot(x: i32, n: usize) -> usize {
    x.clamp(0, n as i32 - 1) as usize
}

/// Sets shown by a hand that holds `tiles` concealed tiles (`hand_ready.melds_of`).
fn melds_of(tiles: usize) -> usize {
    if tiles % 3 == 1 {
        (13 - tiles.min(13)) / 3
    } else {
        (14 - tiles.min(14)) / 3
    }
}

/// How far from ready a hand is: 0 ready, 1, 2, or 3 for three tiles or more
/// (`hand_ready.classes`).
pub fn ready_class(hand: &[u8; KINDS]) -> usize {
    let mut c = TileCounts::new();
    for (k, &n) in hand.iter().enumerate() {
        for _ in 0..n {
            c.add(Tile::from_index(k as u8));
        }
    }
    shanten(&c, melds_of(c.total())).clamp(0, 3) as usize
}

/// `scan_hands` read kind by kind: what the kinds below `k` of one hand make
/// (tiles of the kind two below and of the kind below still free for a run,
/// sets, pairs, loose tiles). Call [`Scan::read`] at `k`, then [`Scan::take`]
/// its count, for `k = 0, 1, ...`.
#[derive(Clone, Copy, Default)]
struct Scan {
    x: i32,
    y: i32,
    sets: i32,
    pairs: i32,
    dead: i32,
}

impl Scan {
    fn read(&mut self, k: usize) -> [i32; 5] {
        if k == 9 || k == 18 || k == 27 {
            // What the suit below left over fits nothing more.
            for t in [self.x, self.y] {
                let two = i32::from(t >= 2);
                self.pairs += two;
                self.dead += t - 2 * two;
            }
            self.x = 0;
            self.y = 0;
        }
        [self.x, self.y, self.sets, self.pairs, self.dead]
    }

    fn take(&mut self, k: usize, count: u8) {
        let mut c = i32::from(count);
        if k < 27 {
            let run = self.x.min(self.y).min(c);
            self.x -= run;
            self.y -= run;
            c -= run;
            let three = i32::from(c >= 3);
            let two = i32::from(self.x >= 2);
            self.sets += run + three;
            self.pairs += two;
            self.dead += self.x - 2 * two;
            self.x = self.y;
            self.y = c - 3 * three;
        } else {
            let three = i32::from(c >= 3);
            let rest = c - 3 * three;
            self.sets += three;
            self.pairs += i32::from(rest == 2);
            self.dead += i32::from(rest == 1);
        }
    }
}

/// The features of step (`seat`, `kind`) as (index, value) pairs into `out`,
/// and the smallest and largest count allowed (`step_features`, `allowed`).
/// `hands` holds the counts drawn so far: kinds below `kind` of `seat`, and the
/// earlier seats whole.
fn step_features(
    hands: &Layout,
    unseen: &[u8; KINDS],
    sizes: &[u8; SEATS],
    seat: usize,
    kind: usize,
    scan: Option<[i32; 5]>,
    out: &mut Vec<(usize, f32)>,
) -> (i32, i32) {
    out.clear();
    let own = |t: usize| {
        if t < kind {
            i32::from(hands[seat][t])
        } else {
            0
        }
    };
    let first = |t: usize| if seat >= 1 { i32::from(hands[0][t]) } else { 0 };
    let second = |t: usize| if seat >= 2 { i32::from(hands[1][t]) } else { 0 };
    let mut rem = [0i32; KINDS];
    let mut running = 0;
    for (t, r) in rem.iter_mut().enumerate() {
        *r = i32::from(unseen[t]) - first(t) - second(t) - own(t);
        running += own(t);
    }
    let cap_after: i32 = rem[kind + 1..].iter().sum();
    for t in 0..KINDS {
        for (block, x) in [own(t), first(t), second(t), rem[t]]
            .into_iter()
            .enumerate()
        {
            if x != 0 {
                out.push((block * KINDS + t, x as f32 / 4.0));
            }
        }
    }
    small_features(
        hands, sizes, seat, kind, rem[kind], running, cap_after, scan, out,
    )
}

/// The features of step (`seat`, `kind`) after the four count blocks (own,
/// first, second, still hidden), pushed onto `out`, and the counts allowed.
/// `rem_k` is the copies of the kind still hidden, `running` the tiles of the
/// hand so far, `cap_after` the copies of the kinds above still hidden.
#[allow(clippy::too_many_arguments)]
fn small_features(
    hands: &Layout,
    sizes: &[u8; SEATS],
    seat: usize,
    kind: usize,
    rem_k: i32,
    running: i32,
    cap_after: i32,
    scan: Option<[i32; 5]>,
    out: &mut Vec<(usize, f32)>,
) -> (i32, i32) {
    let first = |t: usize| if seat >= 1 { i32::from(hands[0][t]) } else { 0 };
    let second = |t: usize| if seat >= 2 { i32::from(hands[1][t]) } else { 0 };
    let need = i32::from(sizes[seat]) - running;
    let hi = rem_k.min(need).min(VALUES as i32 - 1);
    let lo = (need - cap_after).max(0);
    let mut push = |i: usize, v: f32| {
        if v != 0.0 {
            out.push((i, v));
        }
    };
    let mut at = 4 * KINDS;
    let suited = kind < 27;
    let own_all = |t: usize| i32::from(hands[seat][t]);
    if suited && kind % 9 >= 1 {
        push(at + hot(own_all(kind - 1), VALUES), 1.0);
    }
    at += VALUES;
    if suited && kind % 9 >= 2 {
        push(at + hot(own_all(kind - 2), VALUES), 1.0);
    }
    at += VALUES;
    if seat >= 1 {
        push(at + hot(first(kind), VALUES), 1.0);
    }
    at += VALUES;
    if seat >= 2 {
        push(at + hot(second(kind), VALUES), 1.0);
    }
    at += VALUES;
    for x in [rem_k, lo, hi] {
        push(at + hot(x, VALUES), 1.0);
        at += VALUES;
    }
    push(at, need as f32 / 14.0);
    push(at + 1, running as f32 / 14.0);
    push(at + 2, cap_after as f32 / 40.0);
    at += 3;
    for (j, &s) in sizes.iter().enumerate() {
        push(at + j, f32::from(s) / 14.0);
    }
    at += SEATS;
    push(at + seat, 1.0);
    at += SEATS;
    push(at + kind, 1.0);
    at += KINDS;
    debug_assert_eq!(at, FEATS);
    if let Some(read) = scan {
        for (x, n) in read.into_iter().zip([VALUES, VALUES, VALUES, 4, 6]) {
            push(at + hot(x, n), 1.0);
            at += n;
        }
    }
    (lo, hi)
}

/// Log-softmax of `logits` over the counts `lo..=hi`, written into `out` (the
/// others `-inf`).
fn log_softmax_allowed(logits: &[f32; VALUES], lo: i32, hi: i32, out: &mut [f64; VALUES]) {
    let ok = |v: usize| (v as i32) >= lo && (v as i32) <= hi;
    let top = (0..VALUES)
        .filter(|&v| ok(v))
        .map(|v| logits[v])
        .fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = (0..VALUES)
        .filter(|&v| ok(v))
        .map(|v| (logits[v] - top).exp())
        .sum();
    let log_sum = top + sum.ln();
    for v in 0..VALUES {
        out[v] = if ok(v) {
            f64::from(logits[v] - log_sum)
        } else {
            f64::NEG_INFINITY
        };
    }
}

/// A draw from the log-probabilities `logp` (`-inf` for a count not allowed).
fn draw_from<R: Rng + ?Sized, const N: usize>(logp: &[f64; N], rng: &mut R) -> usize {
    let mut x = rng.gen::<f64>();
    let mut last = 0;
    for (v, &l) in logp.iter().enumerate() {
        if l == f64::NEG_INFINITY {
            continue;
        }
        let p = l.exp();
        if x < p {
            return v;
        }
        x -= p;
        last = v;
    }
    // Rounding at the top: the last count allowed.
    last
}

impl HandModel {
    /// Reads a model file (see [`HandModel::from_bytes`]).
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<HandModel, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Parses a model file: `MJHM`, version 1, then as `u32`s the inputs, width,
    /// ctx, glob and dec widths, the flags (1 scan, 2 ready, 4 blind) and the
    /// number type (0 `f32`, 1 `f16`); then the tensors in `HandNet`'s order,
    /// each a `u32` count and its numbers: `keep` (blind only), `bias`,
    /// `bag.weight`, `mid`, `pos`, `glob`, `marg`, `dec.0`, `dec.2`, `dec.4`,
    /// and with `ready` `cls.0`, `cls.2` (a layer: weight, then bias). The danger
    /// head is not stored.
    pub fn from_bytes(bytes: &[u8]) -> Result<HandModel, String> {
        let mut r = bytes;
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"MJHM" {
            return Err("not a hand model file".into());
        }
        let version = read_u32(&mut r)?;
        if version != 1 {
            return Err(format!("unsupported hand model version {version}"));
        }
        let mut cfg = [0usize; 7];
        for c in cfg.iter_mut() {
            *c = read_u32(&mut r)? as usize;
        }
        let [inputs, width, ctx, glob, dec, flags, dtype] = cfg;
        let (scan, ready, blind) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
        let half = match dtype {
            0 => false,
            1 => true,
            d => return Err(format!("number type {d}")),
        };
        let keep = if blind {
            Some(read_tensor(&mut r, inputs, half, "keep")?)
        } else {
            None
        };
        let bias = read_tensor(&mut r, width, half, "bias")?;
        let bag = read_tensor(&mut r, inputs * width, half, "bag.weight")?;
        let mid = dense(&mut r, width, width, half, "mid")?;
        let pos = dense(&mut r, STEPS * ctx, width, half, "pos")?;
        let glob_l = dense(&mut r, glob, width, half, "glob")?;
        let marg = dense(&mut r, STEPS * VALUES, width, half, "marg")?;
        let step_in = ctx + glob + FEATS + if scan { SCAN } else { 0 };
        let dec_in = step_in + if ready { CLASSES } else { 0 };
        let dec0 = dense(&mut r, dec, dec_in, half, "dec.0")?;
        let dec2 = dense(&mut r, dec, dec, half, "dec.2")?;
        let dec4 = dense(&mut r, VALUES, dec, half, "dec.4")?;
        let (cls0, cls2) = if ready {
            (
                Some(dense(&mut r, dec, step_in, half, "cls.0")?),
                Some(dense(&mut r, CLASSES, dec, half, "cls.2")?),
            )
        } else {
            (None, None)
        };
        if !r.is_empty() {
            return Err(format!("{} bytes after the last tensor", r.len()));
        }
        let dec0_feats = dec0.columns_from(ctx + glob);
        let cls0_feats = cls0
            .as_ref()
            .map_or(Vec::new(), |c| c.columns_from(ctx + glob));
        Ok(HandModel {
            inputs,
            width,
            ctx,
            glob_width: glob,
            scan,
            ready,
            keep,
            bias,
            bag,
            mid,
            pos,
            glob: glob_l,
            marg,
            dec0,
            dec0_feats,
            dec2,
            dec4,
            cls0,
            cls0_feats,
            cls2,
            cache: Mutex::new(None),
        })
    }

    /// The width of the input row the model reads.
    pub fn input_len(&self) -> usize {
        self.inputs
    }

    /// Whether the model reads none of the drawn-tile marks.
    pub fn blind(&self) -> bool {
        self.keep.is_some()
    }

    /// `encode`: the hidden layer an input row gives.
    fn encode(&self, row: &[f32]) -> Vec<f32> {
        assert_eq!(row.len(), self.inputs, "the hand model's input row");
        let mut h0 = self.bias.clone();
        for (i, &v) in row.iter().enumerate() {
            let v = v * self.keep.as_ref().map_or(1.0, |k| k[i]);
            if v != 0.0 {
                let w = &self.bag[i * self.width..(i + 1) * self.width];
                for (a, &b) in h0.iter_mut().zip(w) {
                    *a += v * b;
                }
            }
        }
        h0.iter_mut().for_each(|x| *x = x.max(0.0));
        let mut h = vec![0.0; self.width];
        self.mid.apply(&h0, &mut h);
        h.iter_mut().for_each(|x| *x = x.max(0.0));
        h
    }

    /// The one-at-a-time guess of an input row, as `hand_model.py tables` states
    /// it. Each chance stands alone: the hidden tiles and the hands' sizes do not
    /// bound it.
    ///
    /// # Panics
    /// Panics unless `row` has [`HandModel::input_len`] numbers.
    pub fn table(&self, row: &[f32]) -> Table {
        let mut marg = [0.0; STEPS * VALUES];
        self.marg.apply(&self.encode(row), &mut marg);
        let mut table = [[[0.0; VALUES]; KINDS]; SEATS];
        for (step, logits) in marg.chunks_exact(VALUES).enumerate() {
            let odds = &mut table[step / KINDS][step % KINDS];
            let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for (p, &x) in odds.iter_mut().zip(logits) {
                *p = f64::from(x - top).exp();
            }
            let sum: f64 = odds.iter().sum();
            odds.iter_mut().for_each(|p| *p /= sum);
        }
        table
    }

    /// `encode` and `heads` of an input row, with the decoder's per-position part.
    ///
    /// # Panics
    /// Panics unless `row` has [`HandModel::input_len`] numbers.
    pub fn prepare(&self, row: &[f32]) -> Prepared {
        let h = self.encode(row);
        let mut pos = vec![0.0; STEPS * self.ctx];
        self.pos.apply(&h, &mut pos);
        let mut glob = vec![0.0; self.glob_width];
        self.glob.apply(&h, &mut glob);
        glob.iter_mut().for_each(|x| *x = x.max(0.0));
        let mut marg = vec![0.0; STEPS * VALUES];
        self.marg.apply(&h, &mut marg);
        let base = |layer: &Dense, step: usize| -> Vec<f32> {
            let p = &pos[step * self.ctx..(step + 1) * self.ctx];
            (0..layer.out)
                .map(|o| {
                    layer.b[o]
                        + dot(layer.row(o, 0, self.ctx), p)
                        + dot(layer.row(o, self.ctx, self.ctx + self.glob_width), &glob)
                })
                .collect()
        };
        let dec_base = (0..STEPS).flat_map(|s| base(&self.dec0, s)).collect();
        let cls_base = match &self.cls0 {
            Some(c) => (0..SEATS).flat_map(|j| base(c, j * KINDS)).collect(),
            None => Vec::new(),
        };
        Prepared {
            marg,
            dec_base,
            cls_base,
        }
    }

    /// [`HandModel::prepare`], kept for the next call with the same row.
    pub fn prepared(&self, row: &[f32]) -> Arc<Prepared> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((r, p)) = cache.as_ref() {
            if r.as_slice() == row {
                return Arc::clone(p);
            }
        }
        let p = Arc::new(self.prepare(row));
        *cache = Some((row.to_vec(), Arc::clone(&p)));
        p
    }

    /// A first layer's pre-activation plus the columns of the sparse `feats`,
    /// through ReLU, into `x`.
    fn first_layer(base: &[f32], columns: &[f32], feats: &[(usize, f32)], x: &mut [f32]) {
        let n = base.len();
        x.copy_from_slice(base);
        for &(j, v) in feats {
            let col = &columns[j * n..(j + 1) * n];
            for (a, &b) in x.iter_mut().zip(col) {
                *a += v * b;
            }
        }
        x.iter_mut().for_each(|a| *a = a.max(0.0));
    }

    /// The logits of the count at `step` (`step_logits`, joint) from the first
    /// decoder layer's input part `acc` (its base and the count blocks), the
    /// rest of the step's features `feats` and the hand's class.
    #[allow(clippy::too_many_arguments)]
    fn step_logits(
        &self,
        prep: &Prepared,
        step: usize,
        acc: &[f32],
        feats: &mut Vec<(usize, f32)>,
        class: Option<usize>,
        x: &mut [f32],
        y: &mut [f32],
    ) -> [f32; VALUES] {
        if let Some(c) = class {
            feats.push((FEATS + if self.scan { SCAN } else { 0 } + c, 1.0));
        }
        Self::first_layer(acc, &self.dec0_feats, feats, x);
        self.dec2.apply(x, y);
        y.iter_mut().for_each(|a| *a = a.max(0.0));
        let mut z = [0.0f32; VALUES];
        self.dec4.apply(y, &mut z);
        for (v, zv) in z.iter_mut().enumerate() {
            *zv += prep.marg[step * VALUES + v];
        }
        z
    }

    /// Adds `v` times the first decoder layer's column `j` to `acc`.
    fn add_column(&self, acc: &mut [f32], j: usize, v: f32) {
        let n = acc.len();
        for (a, &b) in acc.iter_mut().zip(&self.dec0_feats[j * n..(j + 1) * n]) {
            *a += v * b;
        }
    }

    /// The log-probabilities of how far from ready `seat`'s hand is (`class_logits`).
    fn class_logp(&self, prep: &Prepared, seat: usize, feats: &[(usize, f32)]) -> [f64; CLASSES] {
        let (cls0, cls2) = (
            self.cls0.as_ref().expect("a ready model"),
            self.cls2.as_ref().expect("a ready model"),
        );
        let n = cls0.out;
        let mut x = vec![0.0; n];
        Self::first_layer(
            &prep.cls_base[seat * n..(seat + 1) * n],
            &self.cls0_feats,
            feats,
            &mut x,
        );
        let mut z = [0.0f32; CLASSES];
        cls2.apply(&x, &mut z);
        let top = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_sum = top + z.iter().map(|v| (v - top).exp()).sum::<f32>().ln();
        z.map(|v| f64::from(v - log_sum))
    }

    /// Fills `seat`'s hand kind by kind (drawing each count, or reading it from
    /// `given`), returning the log chance of its counts.
    #[allow(clippy::too_many_arguments)]
    fn fill<R: Rng + ?Sized>(
        &self,
        prep: &Prepared,
        hands: &mut Layout,
        unseen: &[u8; KINDS],
        sizes: &[u8; SEATS],
        seat: usize,
        class: Option<usize>,
        given: Option<&[u8; KINDS]>,
        rng: &mut R,
    ) -> f64 {
        hands[seat] = [0; KINDS];
        let dec = self.dec0.out;
        // The count blocks (own, first, second, still hidden) change by one kind
        // a step, so their part of the first layer is kept and updated: `blocks`.
        let mut rem = [0i32; KINDS];
        let mut blocks = vec![0.0f32; dec];
        for t in 0..KINDS {
            let first = if seat >= 1 { hands[0][t] } else { 0 };
            let second = if seat >= 2 { hands[1][t] } else { 0 };
            rem[t] = i32::from(unseen[t]) - i32::from(first) - i32::from(second);
            for (block, x) in [(1, first), (2, second)] {
                if x != 0 {
                    self.add_column(&mut blocks, block * KINDS + t, f32::from(x) / 4.0);
                }
            }
            if rem[t] != 0 {
                self.add_column(&mut blocks, 3 * KINDS + t, rem[t] as f32 / 4.0);
            }
        }
        let mut cap_after: i32 = rem.iter().sum();
        let mut running = 0;
        let mut scan = Scan::default();
        let mut feats = Vec::with_capacity(FEATS + SCAN);
        let (mut acc, mut x, mut y) = (vec![0.0f32; dec], vec![0.0f32; dec], vec![0.0f32; dec]);
        let mut logp = [0.0f64; VALUES];
        let mut lq = 0.0;
        for k in 0..KINDS {
            let read = scan.read(k);
            cap_after -= rem[k];
            feats.clear();
            let (lo, hi) = small_features(
                hands,
                sizes,
                seat,
                k,
                rem[k],
                running,
                cap_after,
                self.scan.then_some(read),
                &mut feats,
            );
            let step = seat * KINDS + k;
            for ((a, &b), &c) in acc
                .iter_mut()
                .zip(&prep.dec_base[step * dec..(step + 1) * dec])
                .zip(&blocks)
            {
                *a = b + c;
            }
            let logits = self.step_logits(prep, step, &acc, &mut feats, class, &mut x, &mut y);
            log_softmax_allowed(&logits, lo, hi, &mut logp);
            let v = match given {
                Some(g) => usize::from(g[k]),
                None => draw_from(&logp, rng),
            };
            lq += logp[v];
            hands[seat][k] = v as u8;
            scan.take(k, v as u8);
            if v > 0 {
                running += v as i32;
                rem[k] -= v as i32;
                self.add_column(&mut blocks, k, v as f32 / 4.0);
                self.add_column(&mut blocks, 3 * KINDS + k, -(v as f32) / 4.0);
            }
        }
        lq
    }

    /// The features of `seat`'s first step with the earlier seats filled (the
    /// class layer reads them).
    fn first_step(
        &self,
        hands: &Layout,
        unseen: &[u8; KINDS],
        sizes: &[u8; SEATS],
        seat: usize,
    ) -> Vec<(usize, f32)> {
        let mut feats = Vec::new();
        let scan = self.scan.then_some([0; 5]);
        step_features(hands, unseen, sizes, seat, 0, scan, &mut feats);
        feats
    }

    /// One layout drawn for a prepared position (`draw_layouts` for one row):
    /// the hands and the log chance of the draw under the model (with `tries`
    /// above 1, of the last filling of each hand, before that selection).
    /// `unseen` is the copies of each kind hidden from the player, `sizes` each
    /// other hand's size in fill order.
    pub fn draw<R: Rng + ?Sized>(
        &self,
        prep: &Prepared,
        unseen: &[u8; KINDS],
        sizes: &[u8; SEATS],
        tries: usize,
        rng: &mut R,
    ) -> (Layout, f64) {
        let mut hands = [[0u8; KINDS]; SEATS];
        let mut logq = 0.0;
        for seat in 0..SEATS {
            let class = if self.ready {
                let feats = self.first_step(&hands, unseen, sizes, seat);
                let lp = self.class_logp(prep, seat, &feats);
                let c = draw_from(&lp, rng);
                logq += lp[c];
                Some(c)
            } else {
                None
            };
            let mut seg = 0.0;
            for attempt in 0..tries.max(1) {
                seg = self.fill(prep, &mut hands, unseen, sizes, seat, class, None, rng);
                if class.is_none() || attempt + 1 >= tries {
                    break;
                }
                if Some(ready_class(&hands[seat])) == class {
                    break;
                }
            }
            logq += seg;
        }
        (hands, logq)
    }

    /// The log chance of the hands `layout` under the model, each hand's class
    /// taken as how far from ready it is: the class's log chance plus the
    /// counts' given that class (`losses` with every step).
    pub fn log_chance(
        &self,
        prep: &Prepared,
        unseen: &[u8; KINDS],
        sizes: &[u8; SEATS],
        layout: &Layout,
    ) -> f64 {
        let mut hands = [[0u8; KINDS]; SEATS];
        let mut logq = 0.0;
        let mut no_rng = rand::rngs::mock::StepRng::new(0, 0);
        for (seat, given) in layout.iter().enumerate() {
            let class = if self.ready {
                let feats = self.first_step(&hands, unseen, sizes, seat);
                let c = ready_class(given);
                logq += self.class_logp(prep, seat, &feats)[c];
                Some(c)
            } else {
                None
            };
            logq += self.fill(
                prep,
                &mut hands,
                unseen,
                sizes,
                seat,
                class,
                Some(given),
                &mut no_rng,
            );
        }
        logq
    }
}
