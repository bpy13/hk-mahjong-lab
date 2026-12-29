//! The suit-shared 1-D CNN (plan Task 14), stored as MJNN version 3.
//!
//! Trained in PyTorch (`python/mahjong/rl/cnn.py`, which documents the design);
//! this module runs its forward pass on one thread with no allocation-heavy
//! framework, for the solver, the tournaments and (later) the app.
//!
//! **Input**: [`crate::features::encode`]'s vector, viewed through
//! [`encode_planes`]: each suit's 9 tiles × 26 planes, and a rest block (the
//! 7 honours × 26 planes, then the scalars).
//!
//! **Network**:
//!
//! 1. *Honour branch*: two dense layers with ReLU on the rest block → `h`.
//! 2. *Suit tower*: a convolution (kernel `k`, 26 → `C` channels) and
//!    `blocks` residual blocks, the **same weights for every suit**. Each block
//!    first adds a context vector to every position: a dense layer of the sum
//!    and the maximum over suits of each suit's mean-pooled channels, and `h`.
//!    That is how suits see each other and the honours, and because sum and max
//!    do not care about suit order, swapping two suits in the input swaps them in
//!    the output.
//! 3. *Merge*: `z = relu(dense([sum, max of the pooled suits, h]))`.
//! 4. *Heads*: the per-tile actions of suited tiles (discard, concealed kong,
//!    added kong, chow from that tile) come from a 1×1 convolution over each
//!    suit's positions after adding a projection of `z`; honour-tile and global
//!    actions (self-drawn win, pass, win, pung, kong) from a dense layer on `z`.
//!    The **target** head scores 45 plan classes ([`crate::labels::target_class`]):
//!    flush classes per suit from that suit's pooled channels and `z`, the
//!    others from `z`; the 18 unused (suit-less plans with suit 1 or 2) get a
//!    fixed −10⁴. The **value** head gives four relative-seat values summing to
//!    zero (the mean is subtracted).
//!
//! **Passed block** (hyper-parameter `passed` = 1; plan 2026-11-09 Task 18): the
//! input is the features followed by [`crate::features::encode_passed`]'s block
//! (named input slice `passed`). Its 14 tile planes become channels 26–39 of the
//! suit tower and more honour columns of the rest block, its 12 scalars follow
//! the feature scalars. Files without the hyper-parameter read the features only.
//!
//! **History block** (hyper-parameter `history` = 1; plan 2026-11-16 Task 3): the
//! input continues with [`crate::features::encode_history`]'s block (named input
//! slice `history`, after `passed` when both are read). Its 96 tile planes (one
//! per seat and discard slot) become the next channels of the suit tower and
//! more honour columns of the rest block, its 196 scalars follow the earlier
//! scalars. Files without the hyper-parameter read no history.
//!
//! **File** (after `b"MJNN"`, `u32 3` and the v2 named input and output
//! slices): `u32 len` + architecture name ([`ARCH`]); `u32 n` hyper-parameters
//! as `u32 len` + name + `u32 value`; `u32 n` tensors as `u32 len` + name,
//! `u32 dtype` (0 = f32, 1 = int8 with one f32 scale per output row), `u32
//! ndim`, `u32` dims, then (int8 only) `f32` scales for each of `dims[0]` rows
//! and the values. Tensor names and shapes are PyTorch's (`stem.weight`
//! `[C, 26, k]`, `blocks.0.conv1.weight`, …). Int8 weights are expanded to f32
//! when loaded, so int8 only shrinks the file.

use crate::features::{
    HISTORY_LEN, HISTORY_PLANES, HISTORY_SCALARS, HONOUR_KINDS, PASSED_LEN, PASSED_PLANES,
    PASSED_SCALARS, PLANES, REST_LEN, STATE_LEN, SUIT_LEN,
};
use mahjong_tiles::NUM_KINDS;
use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// Architecture name in the file.
pub const ARCH: &str = "suitcnn-1";
/// Output lengths: policy (one per action code), target classes, values.
pub const POLICY_LEN: usize = 134;
pub const TARGET_LEN: usize = 45;
pub const VALUE_LEN: usize = 4;
/// Total output length: policy, then target, then value.
pub const OUTPUT_LEN: usize = POLICY_LEN + TARGET_LEN + VALUE_LEN;
/// Logit of the target classes no plan uses.
pub const UNUSED_TARGET: f32 = -1.0e4;
/// Outputs of the honour-and-global policy layer: discard, concealed kong and
/// added kong of each honour, then self-drawn win, pass, win, pung, kong.
pub(crate) const HONOUR_POLICY: usize = 3 * HONOUR_KINDS + 5;
pub(crate) const GLOBAL_CODES: [usize; 5] = [34, 103, 104, 105, 106];

use crate::net::dot;

fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_name(r: &mut impl Read) -> Result<String, String> {
    let len = read_u32(r)? as usize;
    if len > 4096 {
        return Err(format!("name of {len} bytes"));
    }
    let mut b = vec![0u8; len];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    String::from_utf8(b).map_err(|e| e.to_string())
}

fn read_f32s(r: &mut impl Read, n: usize) -> Result<Vec<f32>, String> {
    let mut b = vec![0u8; 4 * n];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// A tensor read from the file (int8 already expanded).
struct Tensor {
    dims: Vec<usize>,
    data: Vec<f32>,
}

/// A dense layer, row-major `[out][inp]`.
#[derive(Debug)]
pub(crate) struct Dense {
    pub(crate) out: usize,
    pub(crate) inp: usize,
    pub(crate) w: Vec<f32>,
    pub(crate) b: Vec<f32>,
}

impl Dense {
    pub(crate) fn apply(&self, x: &[f32], y: &mut [f32], relu: bool) {
        debug_assert_eq!(x.len(), self.inp);
        for (o, yo) in y.iter_mut().enumerate().take(self.out) {
            let v = self.b[o] + dot(&self.w[o * self.inp..(o + 1) * self.inp], x);
            *yo = if relu { v.max(0.0) } else { v };
        }
    }
}

/// A 1-D convolution with zero padding `k / 2` on each side; weights stored
/// `[out][tap][inp]` so each output is one dot product with a contiguous
/// window of a position-major input.
#[derive(Debug)]
pub(crate) struct Conv {
    out: usize,
    inp: usize,
    k: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Conv {
    /// `padded`: `(len + k - 1) × inp`, position-major, zeros at both ends;
    /// `y`: `len × out`.
    pub(crate) fn apply(&self, padded: &[f32], len: usize, y: &mut [f32]) {
        let win = self.k * self.inp;
        for i in 0..len {
            let x = &padded[i * self.inp..i * self.inp + win];
            for o in 0..self.out {
                y[i * self.out + o] = self.b[o] + dot(&self.w[o * win..(o + 1) * win], x);
            }
        }
    }
}

/// Tile of [`product`], rows × outputs: each loaded chunk of inputs serves
/// `TILE_OUTS` products and each chunk of weights `TILE_ROWS`. Without vector
/// instructions the tile is one product, which is [`dot`] itself.
#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
const TILE: (usize, usize) = (2, 4);
#[cfg(any(
    all(target_arch = "x86_64", not(target_feature = "avx")),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const TILE: (usize, usize) = (2, 4);
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
const TILE: (usize, usize) = (1, 1);
const TILE_ROWS: usize = TILE.0;
const TILE_OUTS: usize = TILE.1;

/// The rows and weights a tile reads: `x[at[r]..at[r] + n]` and
/// `w[(o0 + o) * n..(o0 + o + 1) * n]`.
#[inline(always)]
fn tile_slices<'a, const R: usize, const O: usize>(
    x: &'a [f32],
    at: [usize; R],
    w: &'a [f32],
    o0: usize,
    n: usize,
) -> ([&'a [f32]; R], [&'a [f32]; O]) {
    (
        std::array::from_fn(|r| &x[at[r]..at[r] + n]),
        std::array::from_fn(|o| &w[(o0 + o) * n..(o0 + o + 1) * n]),
    )
}

/// The end of [`dot`]'s sum from its eight lane sums: the lanes in order, then
/// the tail past the last whole chunk.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn finish<const R: usize, const O: usize>(
    lanes: &[[[f32; 8]; O]; R],
    xr: &[&[f32]; R],
    wo: &[&[f32]; O],
) -> [[f32; O]; R] {
    std::array::from_fn(|r| {
        std::array::from_fn(|o| {
            let full = xr[r].len() / 8 * 8;
            let tail: f32 = wo[o][full..]
                .iter()
                .zip(&xr[r][full..])
                .map(|(a, b)| a * b)
                .sum();
            lanes[r][o].iter().sum::<f32>() + tail
        })
    })
}

/// `s[r][o] = dot(w_o, x_r)` for `R` rows and `O` outputs ([`tile_slices`]).
/// Each lane adds the same products in the same order as [`dot`]'s eight lanes
/// (a product, then a sum, never fused), so every result is bit for bit
/// [`dot`]'s.
#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
#[inline(always)]
fn tile<const R: usize, const O: usize>(
    x: &[f32],
    at: [usize; R],
    w: &[f32],
    o0: usize,
    n: usize,
) -> [[f32; O]; R] {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    let (xr, wo) = tile_slices::<R, O>(x, at, w, o0, n);
    let nch = n / 8;
    let mut lanes = [[[0.0f32; 8]; O]; R];
    // SAFETY: AVX is on at compile time; every load reads floats `8 t..8 t + 8`
    // with `t < n / 8` of a slice of `n` floats, and every store writes eight.
    unsafe {
        let mut acc: [[__m256; O]; R] = [[_mm256_setzero_ps(); O]; R];
        for t in 0..nch {
            let wv: [__m256; O] =
                std::array::from_fn(|o| _mm256_loadu_ps(wo[o].as_ptr().add(8 * t)));
            for r in 0..R {
                let xv = _mm256_loadu_ps(xr[r].as_ptr().add(8 * t));
                for o in 0..O {
                    acc[r][o] = _mm256_add_ps(acc[r][o], _mm256_mul_ps(wv[o], xv));
                }
            }
        }
        for r in 0..R {
            for o in 0..O {
                _mm256_storeu_ps(lanes[r][o].as_mut_ptr(), acc[r][o]);
            }
        }
    }
    finish(&lanes, &xr, &wo)
}

/// Four-lane vectors: SSE on x86-64 without AVX, SIMD128 in WebAssembly.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx")))]
mod lane4 {
    use std::arch::x86_64::{
        __m128, _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_setzero_ps, _mm_storeu_ps,
    };
    pub type V = __m128;
    #[inline(always)]
    pub fn zero() -> V {
        // SAFETY: SSE is part of x86-64.
        unsafe { _mm_setzero_ps() }
    }
    /// # Safety
    /// `p` must be valid for reading four floats.
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> V {
        unsafe { _mm_loadu_ps(p) }
    }
    #[inline(always)]
    pub fn mul_add(acc: V, a: V, b: V) -> V {
        // SAFETY: SSE is part of x86-64.
        unsafe { _mm_add_ps(acc, _mm_mul_ps(a, b)) }
    }
    #[inline(always)]
    pub fn store(v: V, out: &mut [f32]) {
        assert!(out.len() >= 4);
        // SAFETY: `out` holds at least four floats.
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), v) }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod lane4 {
    use std::arch::wasm32::{f32x4_add, f32x4_mul, f32x4_splat, v128, v128_store};
    pub type V = v128;
    #[inline(always)]
    pub fn zero() -> V {
        f32x4_splat(0.0)
    }
    /// # Safety
    /// `p` must be valid for reading four floats.
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> V {
        unsafe { std::ptr::read_unaligned(p as *const v128) }
    }
    #[inline(always)]
    pub fn mul_add(acc: V, a: V, b: V) -> V {
        f32x4_add(acc, f32x4_mul(a, b))
    }
    #[inline(always)]
    pub fn store(v: V, out: &mut [f32]) {
        assert!(out.len() >= 4);
        // SAFETY: `out` holds at least four floats.
        unsafe { v128_store(out.as_mut_ptr() as *mut v128, v) }
    }
}

/// [`tile`] with four-lane vectors: lanes 0-3 of [`dot`]'s eight over every
/// chunk, then lanes 4-7, so only `R × O` sums are live at once.
#[cfg(any(
    all(target_arch = "x86_64", not(target_feature = "avx")),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn tile<const R: usize, const O: usize>(
    x: &[f32],
    at: [usize; R],
    w: &[f32],
    o0: usize,
    n: usize,
) -> [[f32; O]; R] {
    use lane4::{load, mul_add, store, zero, V};
    let (xr, wo) = tile_slices::<R, O>(x, at, w, o0, n);
    let nch = n / 8;
    let mut lanes = [[[0.0f32; 8]; O]; R];
    for half in 0..2 {
        let mut acc: [[V; O]; R] = [[zero(); O]; R];
        for t in 0..nch {
            let i = 8 * t + 4 * half;
            // SAFETY: floats `i..i + 4` lie inside every slice of `n` floats.
            let wv: [V; O] = std::array::from_fn(|o| unsafe { load(wo[o].as_ptr().add(i)) });
            for r in 0..R {
                // SAFETY: as above.
                let xv = unsafe { load(xr[r].as_ptr().add(i)) };
                for o in 0..O {
                    acc[r][o] = mul_add(acc[r][o], wv[o], xv);
                }
            }
        }
        for r in 0..R {
            for o in 0..O {
                store(acc[r][o], &mut lanes[r][o][4 * half..]);
            }
        }
    }
    finish(&lanes, &xr, &wo)
}

/// [`tile`] without vector instructions: one [`dot`] per row and output.
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
#[inline(always)]
fn tile<const R: usize, const O: usize>(
    x: &[f32],
    at: [usize; R],
    w: &[f32],
    o0: usize,
    n: usize,
) -> [[f32; O]; R] {
    let (xr, wo) = tile_slices::<R, O>(x, at, w, o0, n);
    std::array::from_fn(|r| std::array::from_fn(|o| dot(wo[o], xr[r])))
}

/// `y[r * out + o] = b[o] + dot(w[o * n..(o + 1) * n], x[at[r]..at[r] + n])` for
/// every row `r` of `at` and output `o < out = b.len()` (ReLU after when `relu`):
/// bit for bit what [`Dense::apply`] and [`Conv::apply`] give, computed in tiles
/// of `R` rows by `O` outputs.
fn product<const R: usize, const O: usize>(
    x: &[f32],
    at: &[usize],
    n: usize,
    (w, b): (&[f32], &[f32]),
    y: &mut [f32],
    relu: bool,
) {
    let (out, rows) = (b.len(), at.len());
    let put = |v: f32| if relu { v.max(0.0) } else { v };
    let (rf, of) = (rows - rows % R, out - out % O);
    for o0 in (0..of).step_by(O) {
        for r0 in (0..rf).step_by(R) {
            let s = tile::<R, O>(x, std::array::from_fn(|r| at[r0 + r]), w, o0, n);
            for (r, sr) in s.iter().enumerate() {
                for (o, &v) in sr.iter().enumerate() {
                    y[(r0 + r) * out + o0 + o] = put(b[o0 + o] + v);
                }
            }
        }
        for (r, &a) in at.iter().enumerate().skip(rf) {
            let s = tile::<1, O>(x, [a], w, o0, n);
            for (o, &v) in s[0].iter().enumerate() {
                y[r * out + o0 + o] = put(b[o0 + o] + v);
            }
        }
    }
    for o in of..out {
        for r0 in (0..rf).step_by(R) {
            let s = tile::<R, 1>(x, std::array::from_fn(|r| at[r0 + r]), w, o, n);
            for (r, sr) in s.iter().enumerate() {
                y[(r0 + r) * out + o] = put(b[o] + sr[0]);
            }
        }
        for (r, &a) in at.iter().enumerate().skip(rf) {
            y[r * out + o] = put(b[o] + tile::<1, 1>(x, [a], w, o, n)[0][0]);
        }
    }
}

impl Dense {
    /// [`Self::apply`] on `x.len() / self.inp` inputs laid one after another.
    fn apply_rows<const R: usize, const O: usize>(&self, x: &[f32], relu: bool) -> Vec<f32> {
        let rows = x.len() / self.inp;
        let at: Vec<usize> = (0..rows).map(|r| r * self.inp).collect();
        let mut y = vec![0.0f32; rows * self.out];
        product::<R, O>(x, &at, self.inp, (&self.w, &self.b), &mut y, relu);
        y
    }

    /// [`Self::apply`] in register tiles ([`product`]): the same numbers, bit
    /// for bit, with each chunk of `x` loaded once for several outputs.
    pub(crate) fn apply_tiled(&self, x: &[f32], y: &mut [f32], relu: bool) {
        debug_assert_eq!(x.len(), self.inp);
        let y = &mut y[..self.out];
        product::<1, TILE_OUTS>(x, &[0], self.inp, (&self.w, &self.b), y, relu);
    }
}

impl Conv {
    /// [`Self::apply`] in register tiles ([`product`]): the same numbers, bit
    /// for bit. `at[i]` is where position `i`'s window starts in `padded`,
    /// `i` times the layer's inputs.
    pub(crate) fn apply_tiled(&self, padded: &[f32], at: &[usize], y: &mut [f32]) {
        let (n, y) = (self.k * self.inp, &mut y[..at.len() * self.out]);
        product::<TILE_ROWS, TILE_OUTS>(padded, at, n, (&self.w, &self.b), y, false);
    }
}

#[derive(Debug)]
struct Block {
    ctx: Dense,
    conv1: Conv,
    conv2: Conv,
}

/// Whether [`SuitCnn::forward_batch`] reads its first layers from the inputs'
/// nonzero entries ([`sparse_first`]).
static SPARSE: AtomicBool = AtomicBool::new(false);

/// Turns the sparse first layers of [`SuitCnn::forward_batch`] on or off for the
/// whole process (off at the start). An input row is mostly zeros, and the two
/// layers that read it are most of a small network's arithmetic; the outputs
/// are the same either way, bit for bit ([`SuitCnn::forward_tiled_with`]).
pub fn sparse_first(on: bool) {
    SPARSE.store(on, Ordering::Relaxed);
}

/// The weights of the two layers that read the input, turned so that one
/// input's weights lie together: `honour1` and the stem.
#[derive(Debug)]
struct First {
    /// `honour1`'s weights, `[input][output]`.
    honour: Vec<f32>,
    /// The stem's weights, `[tap × planes + plane][output]`.
    stem: Vec<f32>,
}

impl First {
    /// `None` if a weight is not finite: a zero input then still counts (zero
    /// times infinity is not zero), and the layers must run densely.
    fn of(honour1: &Dense, stem: &Conv) -> Option<First> {
        if !honour1.w.iter().chain(&stem.w).all(|w| w.is_finite()) {
            return None;
        }
        let turn = |w: &[f32], out: usize, n: usize| {
            let mut t = vec![0.0f32; w.len()];
            for o in 0..out {
                for j in 0..n {
                    t[j * out + o] = w[o * n + j];
                }
            }
            t
        };
        Some(First {
            honour: turn(&honour1.w, honour1.out, honour1.inp),
            stem: turn(&stem.w, stem.out, stem.k * stem.inp),
        })
    }
}

/// Adds input `j`'s products (its value `v` times its weight for each output,
/// `wt[j * out..]`) to the sums [`dot`] puts them in: lane `j % 8` for an input
/// in a whole chunk of eight (`j < full`), else the tail. `acc` holds the eight
/// lanes and then the tail, each of `out` sums.
#[inline(always)]
fn add_input(acc: &mut [f32], wt: &[f32], out: usize, full: usize, j: usize, v: f32) {
    let lane = if j < full { j % 8 } else { 8 };
    let sums = &mut acc[lane * out..(lane + 1) * out];
    for (s, w) in sums.iter_mut().zip(&wt[j * out..(j + 1) * out]) {
        *s += w * v;
    }
}

/// The nonzero entries of `xs` (at most 64) as bits, worked out with no
/// branch: bit `i` is set when `xs[i] != 0.0`.
#[inline(always)]
fn nonzero_bits(xs: &[f32]) -> u64 {
    debug_assert!(xs.len() <= 64);
    let mut set = 0u64;
    for (i, &v) in xs.iter().enumerate() {
        set |= ((v != 0.0) as u64) << i;
    }
    set
}

/// The end of [`dot`]'s sum for each output, from [`add_input`]'s sums: the
/// eight lanes in order, then the tail, then the bias and the ReLU, as
/// [`product`] ends.
#[inline(always)]
fn finish_sparse(acc: &[f32], b: &[f32], y: &mut [f32]) {
    let out = b.len();
    let (lanes, tail) = acc.split_at(8 * out);
    // Each output's lanes are added in order from where a sum of `f32`s
    // starts, as `dot`'s `acc.iter().sum()` adds them; whole lanes at a time.
    let y = &mut y[..out];
    y.fill(std::iter::empty::<f32>().sum());
    for lane in lanes.chunks_exact(out) {
        for (s, &a) in y.iter_mut().zip(lane) {
            *s += a;
        }
    }
    for ((s, &t), &b) in y.iter_mut().zip(&tail[..out]).zip(b) {
        *s = (b + (*s + t)).max(0.0);
    }
}

/// A loaded suit-shared CNN.
#[derive(Debug)]
pub struct SuitCnn {
    channels: usize,
    kernel: usize,
    /// Reads the passed block after the features.
    passed: bool,
    /// Reads the history block after the features (and the passed block).
    history: bool,
    /// Input channels of the suit tower: 26, plus 14 with the passed block,
    /// plus 96 with the history block.
    planes: usize,
    honour1: Dense,
    honour2: Dense,
    stem: Conv,
    blocks: Vec<Block>,
    merge: Dense,
    zproj: Dense,
    suit_policy: Dense,
    honour_policy: Dense,
    flush_target: Dense,
    other_target: Dense,
    value1: Dense,
    value2: Dense,
    /// The first layers' weights by input ([`Self::first_sparse`]), turned when
    /// first asked for; `None` if one is not finite.
    first: OnceLock<Option<First>>,
}

/// The tensors of a file that no layer has read yet.
pub(crate) struct Tensors(HashMap<String, Tensor>);

impl Tensors {
    /// A tensor nothing has read, other than the training-only oracle critic's.
    pub(crate) fn unread(&self) -> Option<&String> {
        self.0.keys().find(|k| !k.starts_with("oracle"))
    }

    /// A tensor nothing has read, the oracle critic's included: the first by name.
    pub(crate) fn left(&self) -> Option<&String> {
        self.0.keys().min()
    }

    pub(crate) fn take(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>, String> {
        let t = self
            .0
            .remove(name)
            .ok_or_else(|| format!("tensor {name} missing"))?;
        if t.dims != dims {
            return Err(format!("tensor {name} is {:?}, expected {dims:?}", t.dims));
        }
        Ok(t.data)
    }

    pub(crate) fn dense(&mut self, name: &str, out: usize, inp: usize) -> Result<Dense, String> {
        Ok(Dense {
            out,
            inp,
            w: self.take(&format!("{name}.weight"), &[out, inp])?,
            b: self.take(&format!("{name}.bias"), &[out])?,
        })
    }

    pub(crate) fn conv(
        &mut self,
        name: &str,
        out: usize,
        inp: usize,
        k: usize,
    ) -> Result<Conv, String> {
        let torch = self.take(&format!("{name}.weight"), &[out, inp, k])?;
        // PyTorch's [out][inp][tap] → [out][tap][inp].
        let mut w = vec![0.0; out * k * inp];
        for o in 0..out {
            for c in 0..inp {
                for j in 0..k {
                    w[(o * k + j) * inp + c] = torch[(o * inp + c) * k + j];
                }
            }
        }
        Ok(Conv {
            out,
            inp,
            k,
            w,
            b: self.take(&format!("{name}.bias"), &[out])?,
        })
    }
}

impl SuitCnn {
    /// Reads the part of an MJNN v3 file after the named slices.
    pub(crate) fn read(r: &mut impl Read) -> Result<SuitCnn, String> {
        let (net, t, _) = Self::read_parts(r, ARCH)?;
        // Training-only tensors (the oracle critic) may follow; anything else is
        // a file this code does not understand.
        if let Some(extra) = t.unread() {
            return Err(format!("unexpected tensor {extra}"));
        }
        Ok(net)
    }

    /// [`Self::read`] for a file whose architecture name is `arch`: the network,
    /// the tensors it did not read and the hyper-parameters. For a file that adds
    /// layers to this network ([`crate::evnet`]); the caller checks what is left.
    pub(crate) fn read_parts(
        r: &mut impl Read,
        arch: &str,
    ) -> Result<(SuitCnn, Tensors, HashMap<String, usize>), String> {
        let name = read_name(r)?;
        if name != arch {
            return Err(format!("unknown MJNN v3 architecture {name:?}"));
        }
        let n = read_u32(r)? as usize;
        let mut hp = HashMap::new();
        for _ in 0..n.min(64) {
            let name = read_name(r)?;
            hp.insert(name, read_u32(r)? as usize);
        }
        let get = |k: &str| {
            hp.get(k)
                .copied()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("hyper-parameter {k} missing"))
        };
        let (c, blocks, k) = (get("channels")?, get("blocks")?, get("kernel")?);
        let (hh, m, vh) = (get("honour_hidden")?, get("merge")?, get("value_hidden")?);
        if k % 2 == 0 || k > SUIT_LEN {
            return Err(format!("kernel {k} must be odd and at most {SUIT_LEN}"));
        }
        let flag = |k: &str| match hp.get(k).copied().unwrap_or(0) {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(format!("hyper-parameter {k} is {v}, expected 0 or 1")),
        };
        let (passed, history) = (flag("passed")?, flag("history")?);
        let planes = PLANES
            + if passed { PASSED_PLANES } else { 0 }
            + if history { HISTORY_PLANES } else { 0 };
        let rest_len = REST_LEN
            + if passed {
                PASSED_PLANES * HONOUR_KINDS + PASSED_SCALARS
            } else {
                0
            }
            + if history {
                HISTORY_PLANES * HONOUR_KINDS + HISTORY_SCALARS
            } else {
                0
            };
        let n = read_u32(r)? as usize;
        if n > 4096 {
            return Err(format!("{n} tensors"));
        }
        let mut tensors = HashMap::new();
        for _ in 0..n {
            let name = read_name(r)?;
            let dtype = read_u32(r)?;
            let ndim = read_u32(r)? as usize;
            if ndim == 0 || ndim > 4 {
                return Err(format!("tensor {name}: {ndim} dimensions"));
            }
            let dims: Vec<usize> = (0..ndim)
                .map(|_| read_u32(r).map(|d| d as usize))
                .collect::<Result<_, _>>()?;
            let len: usize = dims.iter().product();
            if len > 64 << 20 {
                return Err(format!("tensor {name}: {len} values"));
            }
            let data = match dtype {
                0 => read_f32s(r, len)?,
                1 => {
                    let scales = read_f32s(r, dims[0])?;
                    let mut q = vec![0u8; len];
                    r.read_exact(&mut q).map_err(|e| e.to_string())?;
                    let row = len / dims[0];
                    q.iter()
                        .enumerate()
                        .map(|(i, &v)| v as i8 as f32 * scales[i / row])
                        .collect()
                }
                d => return Err(format!("tensor {name}: unknown dtype {d}")),
            };
            tensors.insert(name, Tensor { dims, data });
        }
        let mut t = Tensors(tensors);
        let net = SuitCnn {
            channels: c,
            kernel: k,
            passed,
            history,
            planes,
            honour1: t.dense("honour1", hh, rest_len)?,
            honour2: t.dense("honour2", hh, hh)?,
            stem: t.conv("stem", c, planes, k)?,
            blocks: (0..blocks)
                .map(|i| {
                    Ok(Block {
                        ctx: t.dense(&format!("blocks.{i}.ctx"), c, 2 * c + hh)?,
                        conv1: t.conv(&format!("blocks.{i}.conv1"), c, c, k)?,
                        conv2: t.conv(&format!("blocks.{i}.conv2"), c, c, k)?,
                    })
                })
                .collect::<Result<_, String>>()?,
            merge: t.dense("merge", m, 2 * c + hh)?,
            zproj: t.dense("zproj", c, m)?,
            suit_policy: {
                // A 1×1 convolution is a dense layer over channels.
                let w = t.take("suit_policy.weight", &[4, c, 1])?;
                Dense {
                    out: 4,
                    inp: c,
                    w,
                    b: t.take("suit_policy.bias", &[4])?,
                }
            },
            honour_policy: t.dense("honour_policy", HONOUR_POLICY, m)?,
            flush_target: t.dense("flush_target", 6, c + m)?,
            other_target: t.dense("other_target", 9, m)?,
            value1: t.dense("value1", vh, m)?,
            value2: t.dense("value2", VALUE_LEN, vh)?,
            first: OnceLock::new(),
        };
        Ok((net, t, hp))
    }

    /// Channels of the suit tower.
    pub(crate) fn channels(&self) -> usize {
        self.channels
    }

    /// Whether the network reads the passed block after the features.
    pub fn reads_passed(&self) -> bool {
        self.passed
    }

    /// Whether the network reads the history block (after the passed block).
    pub fn reads_history(&self) -> bool {
        self.history
    }

    /// Input length: [`STATE_LEN`], plus [`PASSED_LEN`] with the passed block,
    /// plus [`HISTORY_LEN`] with the history block.
    pub fn input_len(&self) -> usize {
        STATE_LEN
            + if self.passed { PASSED_LEN } else { 0 }
            + if self.history { HISTORY_LEN } else { 0 }
    }

    /// The suit block (27 suited tiles × [`Self::planes`] channels, position-major)
    /// and the rest block (honour columns of every plane, then the scalars), as
    /// `python/mahjong/rl/cnn.py`'s `split_planes`. Without the passed and
    /// history blocks this is [`crate::features::encode_planes`].
    fn split(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let np = self.planes;
        let mut suits = vec![0.0f32; 3 * SUIT_LEN * np];
        let mut rest = Vec::with_capacity(self.honour1.inp);
        let mut blocks = vec![(&x[..STATE_LEN], PLANES, 0)];
        let (mut at, mut first) = (STATE_LEN, PLANES);
        if self.passed {
            blocks.push((&x[at..at + PASSED_LEN], PASSED_PLANES, first));
            (at, first) = (at + PASSED_LEN, first + PASSED_PLANES);
        }
        if self.history {
            blocks.push((&x[at..at + HISTORY_LEN], HISTORY_PLANES, first));
        }
        for (blk, n, first) in blocks {
            for p in 0..n {
                let plane = &blk[p * NUM_KINDS..(p + 1) * NUM_KINDS];
                for (k, &v) in plane[..3 * SUIT_LEN].iter().enumerate() {
                    suits[k * np + first + p] = v;
                }
                rest.extend_from_slice(&plane[3 * SUIT_LEN..]);
            }
            rest.extend_from_slice(&blk[n * NUM_KINDS..]);
        }
        (suits, rest)
    }

    /// Whether the sparse first layers can run ([`sparse_first`]): every weight
    /// of the two layers is finite.
    #[doc(hidden)]
    pub fn sparse_ready(&self) -> bool {
        self.first().is_some()
    }

    /// The first layers' weights by input, turned at the first call.
    fn first(&self) -> Option<&First> {
        self.first
            .get_or_init(|| First::of(&self.honour1, &self.stem))
            .as_ref()
    }

    /// The honour branch's first layer (`inputs × honour_hidden`, after its
    /// ReLU) and the stem (`inputs × 27 cells × channels`, after its ReLU), read
    /// from each input's nonzero entries: bit for bit what [`Self::split`], then
    /// the dense `honour1` and the padded stem give.
    ///
    /// A zero input adds a zero to one of [`dot`]'s sums. A sum starts at +0 and
    /// never turns into -0 (two terms give -0 only when both are -0), so that
    /// zero changes no bit of it, whatever its sign: adding only the nonzero
    /// inputs' products, each to its own lane (or to the tail) in the order of
    /// the inputs, gives the same lanes. A tail may differ in the sign of a
    /// zero, which changes nothing when it is added to the lanes' sum, never -0
    /// either. The lanes are then summed, and the bias added, as [`product`]
    /// does it.
    fn first_sparse(&self, first: &First, inputs: &[&[f32]]) -> (Vec<f32>, Vec<f32>) {
        let nb = inputs.len();
        let (c, k, np) = (self.channels, self.kernel, self.planes);
        let pad = k / 2;
        let hh = self.honour1.out;
        let (rest_full, win_full) = (self.honour1.inp / 8 * 8, k * np / 8 * 8);
        // The input's blocks as `split` reads them: length and planes.
        let mut blocks = vec![(STATE_LEN, PLANES)];
        if self.passed {
            blocks.push((PASSED_LEN, PASSED_PLANES));
        }
        if self.history {
            blocks.push((HISTORY_LEN, HISTORY_PLANES));
        }
        let mut h1 = vec![0.0f32; nb * hh];
        let mut y = vec![0.0f32; nb * 3 * SUIT_LEN * c];
        // Each suited cell's nonzero planes, in the order of the planes.
        let mut cells: Vec<Vec<(usize, f32)>> = vec![Vec::new(); 3 * SUIT_LEN];
        // The rest block's nonzero entries, in the order of their places.
        let mut rest: Vec<(usize, f32)> = Vec::new();
        let mut acc_h = vec![0.0f32; 9 * hh];
        let mut acc_s = vec![0.0f32; 9 * c];
        for (b, x) in inputs.iter().enumerate() {
            cells.iter_mut().for_each(Vec::clear);
            rest.clear();
            // One walk in `split`'s order: the rest block's entries come in the
            // order of their places, and so do each cell's planes.
            let (mut at, mut first_plane, mut rest_at) = (0, 0, 0);
            for &(len, n) in &blocks {
                let blk = &x[at..at + len];
                for p in 0..n {
                    let plane = &blk[p * NUM_KINDS..(p + 1) * NUM_KINDS];
                    let set = nonzero_bits(plane);
                    let mut suited = set & ((1 << (3 * SUIT_LEN)) - 1);
                    while suited != 0 {
                        let i = suited.trailing_zeros() as usize;
                        suited &= suited - 1;
                        cells[i].push((first_plane + p, plane[i]));
                    }
                    let mut honours = set >> (3 * SUIT_LEN);
                    while honours != 0 {
                        let j = honours.trailing_zeros() as usize;
                        honours &= honours - 1;
                        rest.push((rest_at + p * HONOUR_KINDS + j, plane[3 * SUIT_LEN + j]));
                    }
                }
                let scalars = rest_at + n * HONOUR_KINDS;
                for (chunk_at, chunk) in blk[n * NUM_KINDS..].chunks(64).enumerate() {
                    let mut set = nonzero_bits(chunk);
                    while set != 0 {
                        let j = set.trailing_zeros() as usize;
                        set &= set - 1;
                        rest.push((scalars + chunk_at * 64 + j, chunk[j]));
                    }
                }
                at += len;
                first_plane += n;
                rest_at = scalars + len - n * NUM_KINDS;
            }
            debug_assert_eq!(rest_at, self.honour1.inp);
            acc_h.fill(0.0);
            for &(place, v) in &rest {
                add_input(&mut acc_h, &first.honour, hh, rest_full, place, v);
            }
            finish_sparse(&acc_h, &self.honour1.b, &mut h1[b * hh..(b + 1) * hh]);
            // The stem: a cell's window is the cells around it, tap by tap.
            for s in 0..3 {
                for i in 0..SUIT_LEN {
                    acc_s.fill(0.0);
                    for tap in 0..k {
                        let Some(j) = (i + tap).checked_sub(pad).filter(|&j| j < SUIT_LEN) else {
                            continue;
                        };
                        for &(plane, v) in &cells[s * SUIT_LEN + j] {
                            add_input(&mut acc_s, &first.stem, c, win_full, tap * np + plane, v);
                        }
                    }
                    let cell = ((b * 3 + s) * SUIT_LEN + i) * c;
                    finish_sparse(&acc_s, &self.stem.b, &mut y[cell..cell + c]);
                }
            }
        }
        (h1, y)
    }

    /// Learnable values used at play time.
    pub fn parameters(&self) -> usize {
        let d = |l: &Dense| l.w.len() + l.b.len();
        let cv = |l: &Conv| l.w.len() + l.b.len();
        d(&self.honour1)
            + d(&self.honour2)
            + cv(&self.stem)
            + self
                .blocks
                .iter()
                .map(|b| d(&b.ctx) + cv(&b.conv1) + cv(&b.conv2))
                .sum::<usize>()
            + d(&self.merge)
            + d(&self.zproj)
            + d(&self.suit_policy)
            + d(&self.honour_policy)
            + d(&self.flush_target)
            + d(&self.other_target)
            + d(&self.value1)
            + d(&self.value2)
    }

    /// Pooled channels per suit (mean over positions), and the context input
    /// `[sum over suits, max over suits, h]`.
    fn pool(&self, y: &[Vec<f32>; 3], h: &[f32]) -> ([Vec<f32>; 3], Vec<f32>) {
        let c = self.channels;
        let pooled: [Vec<f32>; 3] = std::array::from_fn(|s| {
            let mut p = vec![0.0f32; c];
            for i in 0..SUIT_LEN {
                for (pc, v) in p.iter_mut().zip(&y[s][i * c..(i + 1) * c]) {
                    *pc += v;
                }
            }
            p.iter_mut().for_each(|v| *v /= SUIT_LEN as f32);
            p
        });
        let mut ctx = Vec::with_capacity(2 * c + h.len());
        ctx.extend((0..c).map(|j| pooled[0][j] + pooled[1][j] + pooled[2][j]));
        ctx.extend((0..c).map(|j| pooled[0][j].max(pooled[1][j]).max(pooled[2][j])));
        ctx.extend_from_slice(h);
        (pooled, ctx)
    }

    /// The merged output `z` every head reads ([`Self::merge_len`] values).
    ///
    /// # Panics
    /// Panics if `input` is shorter than [`Self::input_len`].
    pub fn merged(&self, input: &[f32]) -> Vec<f32> {
        self.trunk(input).2
    }

    /// Length of [`Self::merged`]'s output.
    pub fn merge_len(&self) -> usize {
        self.merge.out
    }

    /// The value head's two layers as an MJNN v2 file (no inputs, output `value`):
    /// what [`crate::net::ValueHead`] loads.
    pub fn value_head_bytes(&self) -> Vec<u8> {
        let mut b = b"MJNN".to_vec();
        let u32s = |b: &mut Vec<u8>, xs: &[usize]| {
            xs.iter().for_each(|&x| b.extend((x as u32).to_le_bytes()))
        };
        u32s(&mut b, &[2, 0, 1, 5]);
        b.extend(b"value");
        u32s(&mut b, &[0, VALUE_LEN, 2]);
        for l in [&self.value1, &self.value2] {
            u32s(&mut b, &[l.out, l.inp]);
            l.w.iter()
                .chain(&l.b)
                .for_each(|x| b.extend(x.to_le_bytes()));
        }
        b
    }

    /// The suit tower's output per suit, the pooled suits and the merged output `z`.
    pub(crate) fn trunk(&self, input: &[f32]) -> ([Vec<f32>; 3], [Vec<f32>; 3], Vec<f32>) {
        let (c, k) = (self.channels, self.kernel);
        let pad = k / 2;
        let planes = self.planes;
        let (suits, rest) = self.split(input);

        let mut h1 = vec![0.0f32; self.honour1.out];
        self.honour1.apply(&rest, &mut h1, true);
        let mut h = vec![0.0f32; self.honour2.out];
        self.honour2.apply(&h1, &mut h, true);

        // Stem, per suit (shared weights).
        let padded_len = |inp: usize| (SUIT_LEN + k - 1) * inp;
        let mut y: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; SUIT_LEN * c]);
        let mut buf = vec![0.0f32; padded_len(planes.max(c))];
        for s in 0..3 {
            let b = &mut buf[..padded_len(planes)];
            b.fill(0.0);
            b[pad * planes..(pad + SUIT_LEN) * planes]
                .copy_from_slice(&suits[s * SUIT_LEN * planes..(s + 1) * SUIT_LEN * planes]);
            self.stem.apply(b, SUIT_LEN, &mut y[s]);
            y[s].iter_mut().for_each(|v| *v = v.max(0.0));
        }

        // Residual blocks with the cross-suit context.
        let mut ctx = vec![0.0f32; c];
        let mut t1 = vec![0.0f32; SUIT_LEN * c];
        let mut t2 = vec![0.0f32; SUIT_LEN * c];
        for blk in &self.blocks {
            let (_, ctx_in) = self.pool(&y, &h);
            blk.ctx.apply(&ctx_in, &mut ctx, false);
            for ys in y.iter_mut() {
                let b = &mut buf[..padded_len(c)];
                b.fill(0.0);
                for i in 0..SUIT_LEN {
                    for j in 0..c {
                        b[(pad + i) * c + j] = (ys[i * c + j] + ctx[j]).max(0.0);
                    }
                }
                blk.conv1.apply(b, SUIT_LEN, &mut t1);
                b.fill(0.0);
                for i in 0..SUIT_LEN * c {
                    b[pad * c + i] = t1[i].max(0.0);
                }
                blk.conv2.apply(b, SUIT_LEN, &mut t2);
                for (v, d) in ys.iter_mut().zip(&t2) {
                    *v = (*v + d).max(0.0);
                }
            }
        }

        // Merge.
        let (pooled, merge_in) = self.pool(&y, &h);
        let mut z = vec![0.0f32; self.merge.out];
        self.merge.apply(&merge_in, &mut z, true);
        (y, pooled, z)
    }

    /// One forward pass: policy (134), target (45) and value (4) outputs.
    ///
    /// # Panics
    /// Panics if `input` is shorter than [`Self::input_len`].
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        let c = self.channels;
        let (y, pooled, z) = self.trunk(input);

        let mut out = vec![0.0f32; OUTPUT_LEN];
        // Policy: suited tiles.
        let mut zp = vec![0.0f32; c];
        self.zproj.apply(&z, &mut zp, false);
        let mut cell = vec![0.0f32; c];
        let mut logits = [0.0f32; 4];
        for (s, ys) in y.iter().enumerate() {
            for i in 0..SUIT_LEN {
                for j in 0..c {
                    cell[j] = (ys[i * c + j] + zp[j]).max(0.0);
                }
                self.suit_policy.apply(&cell, &mut logits, false);
                let tile = s * SUIT_LEN + i;
                out[tile] = logits[0];
                out[35 + tile] = logits[1];
                out[69 + tile] = logits[2];
                out[107 + tile] = logits[3];
            }
        }
        // Policy: honour tiles and global actions.
        let mut hp = [0.0f32; HONOUR_POLICY];
        self.honour_policy.apply(&z, &mut hp, false);
        for j in 0..HONOUR_KINDS {
            out[27 + j] = hp[j];
            out[62 + j] = hp[HONOUR_KINDS + j];
            out[96 + j] = hp[2 * HONOUR_KINDS + j];
        }
        for (g, &code) in GLOBAL_CODES.iter().enumerate() {
            out[code] = hp[3 * HONOUR_KINDS + g];
        }

        // Target.
        let target = &mut out[POLICY_LEN..POLICY_LEN + TARGET_LEN];
        target.fill(UNUSED_TARGET);
        let mut fin = Vec::with_capacity(c + z.len());
        let mut f6 = [0.0f32; 6];
        for (s, p) in pooled.iter().enumerate() {
            fin.clear();
            fin.extend_from_slice(p);
            fin.extend_from_slice(&z);
            self.flush_target.apply(&fin, &mut f6, false);
            for (j, &v) in f6.iter().enumerate() {
                let kind = 1 + j / 3;
                target[kind * 9 + s * 3 + j % 3] = v;
            }
        }
        let mut o9 = [0.0f32; 9];
        self.other_target.apply(&z, &mut o9, false);
        for (j, &v) in o9.iter().enumerate() {
            let kind = [0, 3, 4][j / 3];
            target[kind * 9 + j % 3] = v;
        }

        // Value: four relative seats, zero-sum.
        let mut vh = vec![0.0f32; self.value1.out];
        self.value1.apply(&z, &mut vh, true);
        let mut v = [0.0f32; VALUE_LEN];
        self.value2.apply(&vh, &mut v, false);
        let mean = v.iter().sum::<f32>() / VALUE_LEN as f32;
        for (o, x) in out[POLICY_LEN + TARGET_LEN..].iter_mut().zip(v) {
            *o = x - mean;
        }
        out
    }

    /// [`Self::pool`] for one input of a batch: `y` is its three suits' cells
    /// (`3 × SUIT_LEN × channels`, suit-major); the same sums in the same order.
    fn pool_flat(&self, y: &[f32], h: &[f32]) -> ([Vec<f32>; 3], Vec<f32>) {
        let c = self.channels;
        let pooled: [Vec<f32>; 3] = std::array::from_fn(|s| {
            let mut p = vec![0.0f32; c];
            let ys = &y[s * SUIT_LEN * c..(s + 1) * SUIT_LEN * c];
            for i in 0..SUIT_LEN {
                for (pc, v) in p.iter_mut().zip(&ys[i * c..(i + 1) * c]) {
                    *pc += v;
                }
            }
            p.iter_mut().for_each(|v| *v /= SUIT_LEN as f32);
            p
        });
        let mut ctx = Vec::with_capacity(2 * c + h.len());
        ctx.extend((0..c).map(|j| pooled[0][j] + pooled[1][j] + pooled[2][j]));
        ctx.extend((0..c).map(|j| pooled[0][j].max(pooled[1][j]).max(pooled[2][j])));
        ctx.extend_from_slice(h);
        (pooled, ctx)
    }

    /// Forward passes of several inputs at once: for each input, bit for bit what
    /// [`Self::forward`] gives. Each layer runs as one product over the whole
    /// batch, in register tiles, so a weight is loaded once per few rows instead
    /// of once per product.
    ///
    /// # Panics
    /// Panics if an input is shorter than [`Self::input_len`].
    pub fn forward_batch(&self, inputs: &[&[f32]]) -> Vec<Vec<f32>> {
        self.forward_tiled::<TILE_ROWS, TILE_OUTS>(inputs)
    }

    /// [`Self::forward_batch`] with a chosen tile (`R` rows × `O` outputs), for
    /// timing the choice.
    #[doc(hidden)]
    pub fn forward_tiled<const R: usize, const O: usize>(
        &self,
        inputs: &[&[f32]],
    ) -> Vec<Vec<f32>> {
        self.forward_tiled_with::<R, O>(inputs, SPARSE.load(Ordering::Relaxed))
    }

    /// [`Self::forward_tiled`] with the first layers read from the inputs'
    /// nonzero entries (`sparse`, [`Self::first_sparse`]) or densely; the same
    /// outputs either way, bit for bit.
    #[doc(hidden)]
    pub fn forward_tiled_with<const R: usize, const O: usize>(
        &self,
        inputs: &[&[f32]],
        sparse: bool,
    ) -> Vec<Vec<f32>> {
        let nb = inputs.len();
        let (c, k) = (self.channels, self.kernel);
        let pad = k / 2;
        let planes = self.planes;
        let plen = SUIT_LEN + k - 1; // a suit's rows with the zero padding
        let nseq = 3 * nb; // suits in the batch
        let cells = nseq * SUIT_LEN;
        let item = 3 * SUIT_LEN * c; // one input's cells × channels
                                     // Where each cell's window starts in a padded buffer of `nseq` suits.
        let windows = |inp: usize| -> Vec<usize> {
            (0..nseq)
                .flat_map(|q| (0..SUIT_LEN).map(move |i| (q * plen + i) * inp))
                .collect()
        };
        let conv = |l: &Conv, padded: &[f32], at: &[usize], y: &mut [f32], relu: bool| {
            product::<R, O>(padded, at, l.k * l.inp, (&l.w, &l.b), y, relu)
        };

        // The honour branch's first layer and the stem, per suit (shared
        // weights): from each input's nonzero entries, or densely.
        let (h1, mut y) = match sparse.then(|| self.first()).flatten() {
            Some(first) => self.first_sparse(first, inputs),
            None => {
                // Split each input.
                let mut suits = Vec::with_capacity(nb * 3 * SUIT_LEN * planes);
                let mut rest = Vec::with_capacity(nb * self.honour1.inp);
                for x in inputs {
                    let (s, r) = self.split(x);
                    suits.extend_from_slice(&s);
                    rest.extend_from_slice(&r);
                }
                let h1 = self.honour1.apply_rows::<R, O>(&rest, true);
                let mut padded = vec![0.0f32; nseq * plen * planes];
                for q in 0..nseq {
                    let row = &suits[q * SUIT_LEN * planes..(q + 1) * SUIT_LEN * planes];
                    padded[(q * plen + pad) * planes..(q * plen + pad + SUIT_LEN) * planes]
                        .copy_from_slice(row);
                }
                let mut y = vec![0.0f32; cells * c];
                conv(&self.stem, &padded, &windows(planes), &mut y, true);
                (h1, y)
            }
        };
        let h = self.honour2.apply_rows::<R, O>(&h1, true);
        let hh = self.honour2.out;

        // Residual blocks with the cross-suit context.
        let at = windows(c);
        let mut padded = vec![0.0f32; nseq * plen * c];
        let mut t1 = vec![0.0f32; cells * c];
        let mut t2 = vec![0.0f32; cells * c];
        let mut ctx_in = Vec::with_capacity(nb * (2 * c + hh));
        for blk in &self.blocks {
            ctx_in.clear();
            for b in 0..nb {
                let (_, ci) =
                    self.pool_flat(&y[b * item..(b + 1) * item], &h[b * hh..(b + 1) * hh]);
                ctx_in.extend_from_slice(&ci);
            }
            let ctx = blk.ctx.apply_rows::<R, O>(&ctx_in, false);
            for q in 0..nseq {
                let cx = &ctx[q / 3 * c..(q / 3 + 1) * c];
                for i in 0..SUIT_LEN {
                    let row = &mut padded[(q * plen + pad + i) * c..(q * plen + pad + i + 1) * c];
                    let ys = &y[(q * SUIT_LEN + i) * c..(q * SUIT_LEN + i + 1) * c];
                    for ((p, v), x) in row.iter_mut().zip(ys).zip(cx) {
                        *p = (v + x).max(0.0);
                    }
                }
            }
            conv(&blk.conv1, &padded, &at, &mut t1, false);
            for q in 0..nseq {
                let row = &mut padded[(q * plen + pad) * c..(q * plen + pad + SUIT_LEN) * c];
                for (p, v) in row
                    .iter_mut()
                    .zip(&t1[q * SUIT_LEN * c..(q + 1) * SUIT_LEN * c])
                {
                    *p = v.max(0.0);
                }
            }
            conv(&blk.conv2, &padded, &at, &mut t2, false);
            for (v, d) in y.iter_mut().zip(&t2) {
                *v = (*v + d).max(0.0);
            }
        }

        // Merge.
        let mut pooled = Vec::with_capacity(nb);
        let mut merge_in = Vec::with_capacity(nb * (2 * c + hh));
        for b in 0..nb {
            let (p, mi) = self.pool_flat(&y[b * item..(b + 1) * item], &h[b * hh..(b + 1) * hh]);
            pooled.push(p);
            merge_in.extend_from_slice(&mi);
        }
        let z = self.merge.apply_rows::<R, O>(&merge_in, true);
        let m = self.merge.out;

        // Heads: the suited cells' policy, then everything read from `z`.
        let zp = self.zproj.apply_rows::<R, O>(&z, false);
        let mut cell = vec![0.0f32; cells * c];
        for (q, (cq, yq)) in cell
            .chunks_mut(SUIT_LEN * c)
            .zip(y.chunks(SUIT_LEN * c))
            .enumerate()
        {
            let zq = &zp[q / 3 * c..(q / 3 + 1) * c];
            for (ci, yi) in cq.chunks_mut(c).zip(yq.chunks(c)) {
                for ((o, v), x) in ci.iter_mut().zip(yi).zip(zq) {
                    *o = (v + x).max(0.0);
                }
            }
        }
        let logits = self.suit_policy.apply_rows::<R, O>(&cell, false);
        let hp = self.honour_policy.apply_rows::<R, O>(&z, false);
        let mut fin = Vec::with_capacity(nseq * (c + m));
        for (b, p) in pooled.iter().enumerate() {
            for ps in p {
                fin.extend_from_slice(ps);
                fin.extend_from_slice(&z[b * m..(b + 1) * m]);
            }
        }
        let f6 = self.flush_target.apply_rows::<R, O>(&fin, false);
        let o9 = self.other_target.apply_rows::<R, O>(&z, false);
        let vh = self.value1.apply_rows::<R, O>(&z, true);
        let v4 = self.value2.apply_rows::<R, O>(&vh, false);

        (0..nb)
            .map(|b| {
                let mut out = vec![0.0f32; OUTPUT_LEN];
                for tile in 0..3 * SUIT_LEN {
                    let l = &logits[(b * 3 * SUIT_LEN + tile) * 4..][..4];
                    out[tile] = l[0];
                    out[35 + tile] = l[1];
                    out[69 + tile] = l[2];
                    out[107 + tile] = l[3];
                }
                let hp = &hp[b * HONOUR_POLICY..(b + 1) * HONOUR_POLICY];
                for j in 0..HONOUR_KINDS {
                    out[27 + j] = hp[j];
                    out[62 + j] = hp[HONOUR_KINDS + j];
                    out[96 + j] = hp[2 * HONOUR_KINDS + j];
                }
                for (g, &code) in GLOBAL_CODES.iter().enumerate() {
                    out[code] = hp[3 * HONOUR_KINDS + g];
                }
                let target = &mut out[POLICY_LEN..POLICY_LEN + TARGET_LEN];
                target.fill(UNUSED_TARGET);
                for s in 0..3 {
                    for (j, &v) in f6[(b * 3 + s) * 6..(b * 3 + s + 1) * 6].iter().enumerate() {
                        let kind = 1 + j / 3;
                        target[kind * 9 + s * 3 + j % 3] = v;
                    }
                }
                for (j, &v) in o9[b * 9..(b + 1) * 9].iter().enumerate() {
                    let kind = [0, 3, 4][j / 3];
                    target[kind * 9 + j % 3] = v;
                }
                let v = &v4[b * VALUE_LEN..(b + 1) * VALUE_LEN];
                let mean = v.iter().sum::<f32>() / VALUE_LEN as f32;
                for (o, x) in out[POLICY_LEN + TARGET_LEN..].iter_mut().zip(v) {
                    *o = x - mean;
                }
                out
            })
            .collect()
    }
}
