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
use std::cell::RefCell;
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

/// Four-lane vectors: SSE on x86-64, SIMD128 in WebAssembly, arrays elsewhere.
#[cfg(target_arch = "x86_64")]
mod lane4 {
    use std::arch::x86_64::{
        __m128, _mm_add_ps, _mm_cmpneq_ps, _mm_loadu_ps, _mm_movemask_ps, _mm_mul_ps, _mm_set1_ps,
        _mm_setzero_ps, _mm_storeu_ps,
    };
    pub type V = __m128;
    #[inline(always)]
    pub fn zero() -> V {
        // SAFETY: SSE is part of x86-64.
        unsafe { _mm_setzero_ps() }
    }
    #[inline(always)]
    pub fn splat(v: f32) -> V {
        // SAFETY: SSE is part of x86-64.
        unsafe { _mm_set1_ps(v) }
    }
    #[inline(always)]
    pub fn add(a: V, b: V) -> V {
        // SAFETY: SSE is part of x86-64.
        unsafe { _mm_add_ps(a, b) }
    }
    /// Bit `i` is set when lane `i` is not zero.
    #[inline(always)]
    pub fn nonzero(v: V) -> u32 {
        // SAFETY: SSE is part of x86-64.
        unsafe { _mm_movemask_ps(_mm_cmpneq_ps(v, _mm_setzero_ps())) as u32 }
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
    use std::arch::wasm32::{
        f32x4_add, f32x4_mul, f32x4_ne, f32x4_splat, i32x4_bitmask, v128, v128_store,
    };
    pub type V = v128;
    #[inline(always)]
    pub fn zero() -> V {
        f32x4_splat(0.0)
    }
    #[inline(always)]
    pub fn splat(v: f32) -> V {
        f32x4_splat(v)
    }
    #[inline(always)]
    pub fn add(a: V, b: V) -> V {
        f32x4_add(a, b)
    }
    /// Bit `i` is set when lane `i` is not zero.
    #[inline(always)]
    pub fn nonzero(v: V) -> u32 {
        u32::from(i32x4_bitmask(f32x4_ne(v, f32x4_splat(0.0))))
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

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
mod lane4 {
    pub type V = [f32; 4];
    #[inline(always)]
    pub fn zero() -> V {
        [0.0; 4]
    }
    #[inline(always)]
    pub fn splat(v: f32) -> V {
        [v; 4]
    }
    #[inline(always)]
    pub fn add(a: V, b: V) -> V {
        std::array::from_fn(|i| a[i] + b[i])
    }
    /// Bit `i` is set when lane `i` is not zero.
    #[inline(always)]
    pub fn nonzero(v: V) -> u32 {
        (0..4).map(|i| u32::from(v[i] != 0.0) << i).sum()
    }
    /// # Safety
    /// `p` must be valid for reading four floats.
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> V {
        unsafe { std::ptr::read_unaligned(p as *const V) }
    }
    #[inline(always)]
    pub fn mul_add(acc: V, a: V, b: V) -> V {
        std::array::from_fn(|i| acc[i] + a[i] * b[i])
    }
    #[inline(always)]
    pub fn store(v: V, out: &mut [f32]) {
        out[..4].copy_from_slice(&v);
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

    /// The layer with its weights turned.
    pub(crate) fn turned(&self) -> Turned {
        Turned::of(&self.w, &self.b)
    }
}

impl Conv {
    /// The layer with its weights turned: the inputs are one position's window.
    pub(crate) fn turned(&self) -> Turned {
        Turned::of(&self.w, &self.b)
    }
}

/// The ReLU as a comparison, which every target turns into vector code
/// (`f32::max` is not one instruction in WebAssembly). The same number as
/// `v.max(0.0)` but for the sign of a zero, which no sum here shows.
#[inline(always)]
pub(crate) fn relu(v: f32) -> f32 {
    if v > 0.0 {
        v
    } else {
        0.0
    }
}

/// The sums of [`dot`] over `n` numbers: its eight lanes, then the tail past the
/// last whole chunk of eight. Sum `k` takes [`terms`]`(n, k)` of them.
const SUMS: usize = 9;

/// How many of `n` numbers go to sum `k` of [`dot`]'s nine ([`SUMS`]).
fn terms(n: usize, k: usize) -> usize {
    if k < 8 {
        n / 8
    } else {
        n % 8
    }
}

/// The places of the numbers that go to sum `k`, in its order.
fn places(n: usize, k: usize) -> impl Iterator<Item = usize> {
    let (from, step) = if k < 8 { (k, 8) } else { (n / 8 * 8, 1) };
    (0..terms(n, k)).map(move |t| from + step * t)
}

/// A layer whose weights are turned: one input's weights for a block of outputs
/// lie together, so a block's sums stay in registers while the inputs go by,
/// and the inputs stand in the order in which [`dot`]'s sums take them. Every
/// output adds the same products to the same sums as [`dot`], in the same order,
/// so it is bit for bit [`Dense::apply`]'s (or [`Conv::apply`]'s for one
/// position).
#[derive(Debug)]
pub(crate) struct Turned {
    inp: usize,
    /// `[block][sum][input of the sum][output of the block]`, the last block
    /// filled up to whole vectors of four with zeros ([`blocks`]).
    w: Vec<f32>,
    b: Vec<f32>,
}

/// The blocks of `out` outputs: where each starts and its vectors of four.
fn blocks(out: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut from = 0;
    std::iter::from_fn(move || {
        let vectors = match out.saturating_sub(from).div_ceil(4) {
            0 => return None,
            6 | 12 => 6,
            8.. => 8,
            4.. => 4,
            _ => 1,
        };
        from += 4 * vectors;
        Some((from - 4 * vectors, vectors))
    })
}

/// Calls `$f::<Q>` with the arguments for each block of a layer's outputs.
macro_rules! each_block {
    ($self:ident.$f:ident($($arg:expr),*)) => {
        for (from, vectors) in blocks($self.b.len()) {
            match vectors {
                8 => $self.$f::<8>(from, $($arg),*),
                6 => $self.$f::<6>(from, $($arg),*),
                4 => $self.$f::<4>(from, $($arg),*),
                _ => $self.$f::<1>(from, $($arg),*),
            }
        }
    };
}

impl Turned {
    /// `w`: a layer's weights, `[output][input]`; `b`: its biases.
    fn of(w: &[f32], b: &[f32]) -> Turned {
        let (out, inp) = (b.len(), w.len() / b.len());
        let mut turned = Vec::with_capacity(out.next_multiple_of(4) * inp);
        for (from, vectors) in blocks(out) {
            for j in (0..SUMS).flat_map(|k| places(inp, k)) {
                let of = |o: usize| if o < out { w[o * inp + j] } else { 0.0 };
                turned.extend((from..from + 4 * vectors).map(of));
            }
        }
        Turned {
            inp,
            w: turned,
            b: b.to_vec(),
        }
    }

    /// The layer's outputs for its inputs `x`, before any ReLU.
    #[inline]
    pub(crate) fn apply(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.inp, "a layer's inputs");
        each_block!(self.apply_block(x, y));
    }

    /// [`Self::apply`] for the `Q` vectors of outputs from `from` on.
    #[inline(always)]
    fn apply_block<const Q: usize>(&self, from: usize, x: &[f32], y: &mut [f32]) {
        use lane4::{add, load, mul_add, splat, zero, V};
        let w = &self.w[from * self.inp..(from + 4 * Q) * self.inp];
        // Adds the products of the number `j` of `x`, whose weights are the
        // `i`th of the block's.
        let one = |acc: &mut [V; Q], i: usize, j: usize| {
            debug_assert!(i < self.inp && j < x.len());
            // SAFETY: `apply` checks that every number of `x` is one of the
            // layer's inputs; `w` holds `4 * Q` floats for each of them.
            let v = splat(unsafe { *x.get_unchecked(j) });
            for (q, a) in acc.iter_mut().enumerate() {
                // SAFETY: as above.
                *a = mul_add(*a, unsafe { load(w.as_ptr().add(4 * (i * Q + q))) }, v);
            }
        };
        let each = self.inp / 8;
        let mut total = [zero(); Q];
        for k in 0..8 {
            let mut acc = [zero(); Q];
            for t in 0..each {
                one(&mut acc, k * each + t, 8 * t + k);
            }
            for (t, a) in total.iter_mut().zip(acc) {
                *t = add(*t, a);
            }
        }
        if self.inp % 8 > 0 {
            let mut acc = [zero(); Q];
            for j in 8 * each..self.inp {
                one(&mut acc, j, j);
            }
            for (t, a) in total.iter_mut().zip(acc) {
                *t = add(*t, a);
            }
        }
        self.end(from, &total, y);
    }

    /// Adds the bias to a block's sums: the outputs from `from` on.
    #[inline(always)]
    fn end<const Q: usize>(&self, from: usize, total: &[lane4::V; Q], y: &mut [f32]) {
        let mut sums = [[0.0f32; 4]; Q];
        for (s, &t) in sums.iter_mut().zip(total) {
            lane4::store(t, s);
        }
        let (y, b) = (&mut y[from..self.b.len()], &self.b[from..]);
        for ((y, b), s) in y.iter_mut().zip(b).zip(sums.as_flattened()) {
            *y = b + s;
        }
    }
}

/// Rows of numbers without their zeros. The other numbers stand under the sum
/// of [`dot`]'s that takes them, row after row and in each row's order, so the
/// rows a window covers lie together.
#[derive(Debug, Clone)]
struct Lists {
    rows: usize,
    /// Numbers in a row, zeros included.
    n: usize,
    /// For each sum, where each row starts in `at` and where the last one ends.
    start: Vec<u32>,
    /// Where each number stands among all the rows' numbers of its sum, zeros
    /// included, and the number.
    at: Vec<(u32, f32)>,
    /// What [`Self::push`] got since the last [`Self::sort`]: a place in
    /// `start`, then an entry of `at`.
    found: Vec<(u32, u32, f32)>,
}

impl Lists {
    /// Lists for `rows` rows of `n` numbers.
    fn new(rows: usize, n: usize) -> Lists {
        Lists {
            rows,
            n,
            start: vec![0; SUMS * (rows + 1)],
            at: Vec::new(),
            found: Vec::new(),
        }
    }

    /// Lists `x`, the rows one after another. No branch asks whether a number is
    /// zero: it is written, and the next one of its sum goes over it.
    fn fill(&mut self, x: &[f32]) {
        let (n, each) = (self.n, self.n / 8);
        assert_eq!(x.len(), self.rows * n);
        // A sum's list has a part of `at` to itself, one place longer than its
        // numbers for the write past the last one.
        let part = self.rows * each + 1;
        self.at.resize(8 * part + self.rows * (n % 8) + 1, (0, 0.0));
        let at = &mut self.at[..];
        let mut to: [usize; SUMS] = std::array::from_fn(|k| k * part);
        let mut mark = |row: usize, to: &[usize; SUMS]| {
            for (start, &to) in self.start.chunks_exact_mut(self.rows + 1).zip(to) {
                start[row] = to as u32;
            }
        };
        for (row, x) in x.chunks_exact(n).enumerate() {
            mark(row, &to);
            let (lanes, tail) = x.split_at(8 * each);
            for (t, x) in lanes.chunks_exact(8).enumerate() {
                let stand = (row * each + t) as u32;
                for (to, v) in to.iter_mut().zip(x) {
                    // SAFETY: each chunk moves a sum on by one place at most, so
                    // it stays inside its part of `at`.
                    *unsafe { at.get_unchecked_mut(*to) } = (stand, *v);
                    *to += usize::from(v.to_bits() << 1 != 0);
                }
            }
            for (t, v) in tail.iter().enumerate() {
                at[to[8]] = ((row * tail.len() + t) as u32, *v);
                to[8] += usize::from(v.to_bits() << 1 != 0);
            }
        }
        mark(self.rows, &to);
    }

    /// Takes one number of a row; a row's numbers come in the order of their
    /// places. [`Self::sort`] ends the lists.
    fn push(&mut self, row: usize, place: usize, v: f32) {
        let whole = self.n / 8 * 8;
        let (k, place) = if place < whole {
            (place % 8, place / 8)
        } else {
            (8, place - whole)
        };
        let slot = k * (self.rows + 1) + row;
        let stand = row * terms(self.n, k) + place;
        self.found.push((slot as u32, stand as u32, v));
    }

    /// The lists of what [`Self::push`] got: a counting sort.
    fn sort(&mut self) {
        self.start.fill(0);
        for &(slot, ..) in &self.found {
            self.start[slot as usize] += 1;
        }
        let mut end = 0;
        for start in &mut self.start {
            end += *start;
            *start = end;
        }
        if self.at.len() < self.found.len() {
            self.at.resize(self.found.len(), (0, 0.0));
        }
        for &(slot, stand, v) in self.found.iter().rev() {
            let start = &mut self.start[slot as usize];
            *start -= 1;
            self.at[*start as usize] = (stand, v);
        }
        self.found.clear();
    }

    /// The first `inputs` of the `kept` lists, for `rows` rows of `n` numbers.
    fn set(kept: &mut Vec<Lists>, inputs: usize, rows: usize, n: usize) -> &mut [Lists] {
        kept.resize_with(inputs.max(kept.len()), || Lists::new(rows, n));
        let lists = &mut kept[..inputs];
        for l in lists.iter_mut() {
            (l.rows, l.n) = (rows, n);
            l.start.resize(SUMS * (rows + 1), 0);
            // A panic in mid-listing leaves what it had found.
            l.found.clear();
        }
        lists
    }

    /// The numbers of the sum `k` in `rows` rows from `first` on.
    #[inline(always)]
    fn of(&self, k: usize, first: usize, rows: usize) -> &[(u32, f32)] {
        let start = &self.start[k * (self.rows + 1) + first..][..rows + 1];
        &self.at[start[0] as usize..start[rows] as usize]
    }
}

/// Bit `i` is set when number `i` of `xs` (at most 64) is not zero.
fn nonzero_bits(xs: &[f32]) -> u64 {
    let fours = xs.chunks_exact(4);
    let rest = fours.remainder();
    let mut set = 0u64;
    for (i, four) in fours.enumerate() {
        // SAFETY: `four` holds four floats.
        set |= u64::from(lane4::nonzero(unsafe { lane4::load(four.as_ptr()) })) << (4 * i);
    }
    for (i, &v) in rest.iter().enumerate() {
        set |= u64::from(v != 0.0) << (xs.len() - rest.len() + i);
    }
    set
}

/// The set bits, lowest first.
fn ones(mut set: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let i = set.trailing_zeros() as usize;
        (set != 0).then(|| {
            set &= set - 1;
            i
        })
    })
}

/// The rows one output row of a layer reads, side by side: `rows` of them from
/// `first` on, the first at input `at` times a row's length.
#[derive(Debug, Clone, Copy)]
struct Window {
    first: usize,
    rows: usize,
    at: usize,
}

/// The windows of a convolution with kernel `k` over `suits` suits' cells: a
/// place past a suit's end holds zeros, so no row stands for it.
fn windows(suits: usize, k: usize) -> Vec<Window> {
    let pad = k / 2;
    let of = |i: usize| {
        let at = pad.saturating_sub(i);
        Window {
            first: i + at - pad,
            rows: k.min(SUIT_LEN + pad - i) - at,
            at,
        }
    };
    let suit = |s: usize| {
        (0..SUIT_LEN).map(of).map(move |w| Window {
            first: s * SUIT_LEN + w.first,
            ..w
        })
    };
    (0..suits).flat_map(suit).collect()
}

/// The window of a layer that reads one row.
const WHOLE: [Window; 1] = [Window {
    first: 0,
    rows: 1,
    at: 0,
}];

impl Turned {
    /// [`Self::apply`] for each of `windows` over the listed rows of several
    /// inputs, the outputs one after another in `y`: the same numbers with the
    /// zeros' products left out, bit for bit when every weight is finite. A row
    /// that is not all the layer reads must be whole chunks of eight, so that a
    /// number's lane is its lane in the row. `totals` is scratch space.
    ///
    /// A zero input adds a zero to one of [`dot`]'s sums. A lane starts at +0
    /// and never turns into -0 (two terms give -0 only when both are -0), so
    /// that zero changes no bit of it, whatever its sign. A tail may differ in
    /// the sign of a zero, which changes nothing when it is added to the lanes'
    /// sum, never -0 either.
    fn listed(
        &self,
        inputs: &[Lists],
        windows: &[Window],
        totals: &mut Vec<lane4::V>,
        y: &mut [f32],
    ) {
        for lists in inputs {
            assert_eq!(lists.n, inputs[0].n, "the inputs' rows");
            for w in windows {
                assert!(w.first + w.rows <= lists.rows, "a window's rows");
                assert!((w.at + w.rows) * lists.n <= self.inp, "a layer's inputs");
                // A row with a tail must be all that the layer reads: then both
                // have the same tail.
                assert!(lists.n % 8 == 0 || lists.n == self.inp, "a row's tail");
            }
        }
        assert_eq!(y.len(), inputs.len() * windows.len() * self.b.len());
        each_block!(self.listed_block(inputs, windows, totals, y));
    }

    /// [`Self::listed`] for the `Q` vectors of outputs from `from` on. All
    /// windows of all inputs follow each other for one sum: its weights are few
    /// enough to stay in the fastest memory, and the layer's are fetched once
    /// for all inputs.
    #[inline(always)]
    fn listed_block<const Q: usize>(
        &self,
        from: usize,
        inputs: &[Lists],
        windows: &[Window],
        totals: &mut Vec<lane4::V>,
        y: &mut [f32],
    ) {
        use lane4::{add, load, mul_add, splat, zero};
        let mut w = &self.w[from * self.inp..(from + 4 * Q) * self.inp];
        totals.clear();
        totals.resize(inputs.len() * windows.len() * Q, zero());
        let (totals, _) = totals.as_chunks_mut::<Q>();
        for k in 0..SUMS {
            let (own, rest) = w.split_at(terms(self.inp, k) * 4 * Q);
            w = rest;
            let of = terms(inputs[0].n, k);
            if of == 0 {
                continue;
            }
            for (lists, totals) in inputs.iter().zip(totals.chunks_exact_mut(windows.len())) {
                for (win, total) in windows.iter().zip(totals) {
                    let mut acc = [zero(); Q];
                    // A number stands `first * of` places further among the
                    // rows than among the window's, which start at `at * of`.
                    let base = own.as_ptr().wrapping_add(4 * Q * win.at * of);
                    let base = base.wrapping_sub(4 * Q * win.first * of);
                    for &(j, v) in lists.of(k, win.first, win.rows) {
                        let (wj, v) = (base.wrapping_add(4 * Q * j as usize), splat(v));
                        for (q, a) in acc.iter_mut().enumerate() {
                            // SAFETY: the number is one of the window's rows',
                            // so its place among the sum's inputs is below
                            // `(at + rows) * of`, at most the inputs of this sum
                            // (`listed` checks it): `own` holds `4 * Q` floats
                            // for each of them.
                            *a = mul_add(*a, unsafe { load(wj.add(4 * q)) }, v);
                        }
                    }
                    for (t, a) in total.iter_mut().zip(acc) {
                        *t = add(*t, a);
                    }
                }
            }
        }
        for (total, y) in totals.iter().zip(y.chunks_exact_mut(self.b.len())) {
            self.end(from, total, y);
        }
    }
}

#[derive(Debug)]
struct Block {
    ctx: Dense,
    conv1: Conv,
    conv2: Conv,
}

/// Whether [`SuitCnn::forward_batch`] leaves out the zeros ([`skip_zeros`]).
static SPARSE: AtomicBool = AtomicBool::new(false);

/// Lets [`SuitCnn::forward_batch`] leave out every product by a zero, or not,
/// for the whole process (off at the start). An input row is mostly zeros, and
/// so is much of what a large network's layers read after their ReLUs; the
/// outputs are the same either way, bit for bit. The network keeps a second
/// copy of its weights for it, turned.
///
/// A network whose channels or input planes are not whole chunks of eight, or
/// that holds a weight that is not finite, runs densely all the same
/// ([`SuitCnn::sparse_ready`]). The planes are 26 without the passed block and
/// 122 with the history block alone; 40 with the passed block, and 136 with
/// both, are whole chunks.
pub fn skip_zeros(on: bool) {
    SPARSE.store(on, Ordering::Relaxed);
}

/// The working memory of [`SuitCnn::forward_sparse`].
#[derive(Default)]
struct Desk {
    lists: [Vec<Lists>; 6],
    numbers: Vec<f32>,
    totals: Vec<lane4::V>,
}

thread_local! {
    /// A thread keeps it between calls: to ask for it anew each time costs a few
    /// per cent of a pass in WebAssembly.
    static DESK: RefCell<Desk> = RefCell::default();
}

/// Every layer with its weights turned, for [`SuitCnn::forward_sparse`].
#[derive(Debug)]
struct Sparse {
    /// The convolutions' windows over an input's cells.
    slide: Vec<Window>,
    honour1: Turned,
    honour2: Turned,
    stem: Turned,
    /// Each block's context layer and its two convolutions.
    blocks: Vec<[Turned; 3]>,
    merge: Turned,
    zproj: Turned,
    suit_policy: Turned,
    honour_policy: Turned,
    flush_target: Turned,
    other_target: Turned,
    value1: Turned,
    value2: Turned,
}

/// The outputs a batched pass is asked for. The others may stand at zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Asked {
    All,
    Policy,
    Value,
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
    /// The layers of [`Self::forward_sparse`], turned when first asked for;
    /// `None` if that pass cannot run.
    turned: OnceLock<Option<Box<Sparse>>>,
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
            turned: OnceLock::new(),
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

    /// Whether the pass that leaves out the zeros can run ([`skip_zeros`]):
    /// every weight is finite (zero times infinity is not zero), and a cell's
    /// planes and channels are whole chunks of eight ([`Turned::listed`]).
    #[doc(hidden)]
    pub fn sparse_ready(&self) -> bool {
        self.sparse().is_some()
    }

    /// The layers of [`Self::forward_sparse`], turned at the first call.
    fn sparse(&self) -> Option<&Sparse> {
        let turn = || {
            let finite = |w: &[f32]| w.iter().all(|w| w.is_finite());
            let dense = |l: &Dense| finite(&l.w).then(|| l.turned());
            let conv = |l: &Conv| finite(&l.w).then(|| l.turned());
            if self.channels % 8 != 0 || self.planes % 8 != 0 {
                return None;
            }
            Some(Box::new(Sparse {
                slide: windows(3, self.kernel),
                honour1: dense(&self.honour1)?,
                honour2: dense(&self.honour2)?,
                stem: conv(&self.stem)?,
                blocks: self
                    .blocks
                    .iter()
                    .map(|b| Some([dense(&b.ctx)?, conv(&b.conv1)?, conv(&b.conv2)?]))
                    .collect::<Option<_>>()?,
                merge: dense(&self.merge)?,
                zproj: dense(&self.zproj)?,
                suit_policy: dense(&self.suit_policy)?,
                honour_policy: dense(&self.honour_policy)?,
                flush_target: dense(&self.flush_target)?,
                other_target: dense(&self.other_target)?,
                value1: dense(&self.value1)?,
                value2: dense(&self.value2)?,
            }))
        };
        self.turned.get_or_init(turn).as_deref()
    }

    /// Lists one input's suited cells, a row for each with a number for each
    /// plane, and its rest block ([`Self::split`]).
    fn list_input(&self, x: &[f32], cells: &mut Lists, rest: &mut Lists) {
        const CELLS: usize = 3 * SUIT_LEN;
        let (mut at, mut plane, mut place) = (0, 0, 0);
        let mut block = |len: usize, n: usize| {
            let (planes, scalars) = x[at..at + len].split_at(n * NUM_KINDS);
            for p in planes.chunks_exact(NUM_KINDS) {
                let set = nonzero_bits(p);
                ones(set & ((1 << CELLS) - 1)).for_each(|i| cells.push(i, plane, p[i]));
                ones(set >> CELLS).for_each(|i| rest.push(0, place + i, p[CELLS + i]));
                plane += 1;
                place += HONOUR_KINDS;
            }
            for s in scalars.chunks(64) {
                ones(nonzero_bits(s)).for_each(|i| rest.push(0, place + i, s[i]));
                place += s.len();
            }
            at += len;
        };
        block(STATE_LEN, PLANES);
        if self.passed {
            block(PASSED_LEN, PASSED_PLANES);
        }
        if self.history {
            block(HISTORY_LEN, HISTORY_PLANES);
        }
        cells.sort();
        rest.sort();
    }

    /// [`Self::forward`]'s outputs for each of `inputs`, bit for bit, with every
    /// product by a zero left out ([`Turned::listed`]).
    fn forward_sparse(&self, net: &Sparse, inputs: &[&[f32]], asked: Asked) -> Vec<Vec<f32>> {
        if inputs.is_empty() {
            return Vec::new();
        }
        let whole = |x: &&[f32]| x.len() >= self.input_len();
        assert!(inputs.iter().all(whole), "an input row is too short");
        DESK.with_borrow_mut(|desk| self.forward_at(desk, net, inputs, asked))
    }

    fn forward_at(
        &self,
        desk: &mut Desk,
        net: &Sparse,
        inputs: &[&[f32]],
        asked: Asked,
    ) -> Vec<Vec<f32>> {
        let (nb, c, m, np) = (inputs.len(), self.channels, self.merge.out, self.planes);
        let (h1n, hh, vh) = (self.honour1.out, self.honour2.out, self.value1.out);
        const CELLS: usize = 3 * SUIT_LEN;
        let item = CELLS * c; // one input's cells x channels
        let slide = &net.slide;
        const HEADS: usize = 4 * CELLS + HONOUR_POLICY + 3 * 6 + 9 + VALUE_LEN;
        // The kept memory is handed out in parts. Each is written before it is
        // read; the heads' are set to zero, as not every head may be asked for.
        let Desk {
            lists: [cells, rest, hs, pools, rows, zs],
            numbers,
            totals,
        } = desk;
        let all = nb * (h1n + 2 * hh + 3 * item + 6 * c + m + vh + HEADS);
        if numbers.len() < all {
            numbers.resize(all, 0.0);
        }
        let mut left = &mut numbers[..all];
        let mut take = |n: usize| {
            let (part, rest) = std::mem::take(&mut left).split_at_mut(nb * n);
            left = rest;
            part
        };
        let relus = |v: &mut [f32]| v.iter_mut().for_each(|v| *v = relu(*v));
        // Lists `n` numbers of each input that lie one after another in `x`.
        let list = |lists: &mut [Lists], x: &[f32]| {
            for (l, x) in lists.iter_mut().zip(x.chunks_exact(x.len() / nb)) {
                l.fill(x);
            }
        };

        // The honour branch and the stem (shared weights).
        let cells = Lists::set(cells, nb, CELLS, np);
        let rest = Lists::set(rest, nb, 1, self.honour1.inp);
        for ((x, cells), rest) in inputs.iter().zip(&mut *cells).zip(&mut *rest) {
            self.list_input(x, cells, rest);
        }
        let h1 = take(h1n);
        net.honour1.listed(rest, &WHOLE, totals, h1);
        relus(h1);
        let hs = Lists::set(hs, nb, 1, h1n);
        list(hs, h1);
        let h = take(hh);
        net.honour2.listed(hs, &WHOLE, totals, h);
        relus(h);
        let y = take(item);
        net.stem.listed(cells, slide, totals, y);
        relus(y);

        // Residual blocks with the cross-suit context.
        let suits = take(3 * c);
        // The two pools of each input's suits, then its `h`: what a context
        // layer and the merge read.
        let pool = take(2 * c + hh);
        for (p, h) in pool.chunks_exact_mut(2 * c + hh).zip(h.chunks_exact(hh)) {
            p[2 * c..].copy_from_slice(h);
        }
        let pool_all = |y: &[f32], suits: &mut [f32], pool: &mut [f32]| {
            for b in 0..nb {
                let suits = &mut suits[b * 3 * c..(b + 1) * 3 * c];
                pool_suits(
                    &y[b * item..(b + 1) * item],
                    c,
                    suits,
                    &mut pool[b * (2 * c + hh)..],
                );
            }
        };
        let pools = Lists::set(pools, nb, 1, 2 * c + hh);
        let rows = Lists::set(rows, nb, CELLS, c);
        let (ctx, x1, t) = (take(c), take(item), take(item));
        let plus = |y: &[f32], ctx: &[f32], x1: &mut [f32]| {
            for (b, ctx) in ctx.chunks_exact(c).enumerate() {
                let (y, x1) = (
                    &y[b * item..(b + 1) * item],
                    &mut x1[b * item..(b + 1) * item],
                );
                for (xs, ys) in x1.chunks_exact_mut(c).zip(y.chunks_exact(c)) {
                    for ((x, y), v) in xs.iter_mut().zip(ys).zip(ctx) {
                        *x = relu(y + v);
                    }
                }
            }
        };
        for [context, conv1, conv2] in &net.blocks {
            pool_all(y, suits, pool);
            list(pools, pool);
            context.listed(pools, &WHOLE, totals, ctx);
            plus(y, ctx, x1);
            list(rows, x1);
            conv1.listed(rows, slide, totals, t);
            relus(t);
            list(rows, t);
            conv2.listed(rows, slide, totals, x1);
            for (v, d) in y.iter_mut().zip(&*x1) {
                *v = relu(*v + d);
            }
        }
        pool_all(y, suits, pool);
        list(pools, pool);
        let z = take(m);
        net.merge.listed(pools, &WHOLE, totals, z);
        relus(z);

        // Heads: the suited cells' policy, then everything read from `z`.
        let zs = Lists::set(zs, nb, 1, m);
        list(zs, z);
        let (logits, hp) = (take(4 * CELLS), take(HONOUR_POLICY));
        let (f6, o9, v4) = (take(3 * 6), take(9), take(VALUE_LEN));
        for head in [&mut *logits, hp, f6, o9, v4] {
            head.fill(0.0);
        }
        if asked != Asked::Value {
            net.zproj.listed(zs, &WHOLE, totals, ctx);
            plus(y, ctx, x1);
            for (x, l) in x1.chunks_exact(c).zip(logits.chunks_exact_mut(4)) {
                net.suit_policy.apply(x, l);
            }
            net.honour_policy.listed(zs, &WHOLE, totals, hp);
        }
        if asked == Asked::All {
            let mut x = vec![0.0f32; c + m];
            for ((p, f), i) in suits.chunks_exact(c).zip(f6.chunks_exact_mut(6)).zip(0..) {
                x[..c].copy_from_slice(p);
                x[c..].copy_from_slice(&z[i / 3 * m..(i / 3 + 1) * m]);
                net.flush_target.apply(&x, f);
            }
            net.other_target.listed(zs, &WHOLE, totals, o9);
        }
        if asked != Asked::Policy {
            let v1 = take(vh);
            net.value1.listed(zs, &WHOLE, totals, v1);
            relus(v1);
            for (x, v) in v1.chunks_exact(vh).zip(v4.chunks_exact_mut(VALUE_LEN)) {
                net.value2.apply(x, v);
            }
        }
        join_heads(nb, logits, hp, f6, o9, v4)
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
        self.forward_asked(inputs, Asked::All)
    }

    /// [`Self::forward_batch`] for a caller that reads only the outputs `asked`.
    ///
    /// # Panics
    /// As [`Self::forward_batch`].
    pub fn forward_asked(&self, inputs: &[&[f32]], asked: Asked) -> Vec<Vec<f32>> {
        let sparse = SPARSE.load(Ordering::Relaxed);
        if let Some(net) = sparse.then(|| self.sparse()).flatten() {
            return self.forward_sparse(net, inputs, asked);
        }
        self.forward_tiled::<TILE_ROWS, TILE_OUTS>(inputs)
    }

    /// [`Self::forward_batch`] with a chosen tile (`R` rows × `O` outputs), for
    /// timing the choice. It works out every product, whatever [`skip_zeros`]
    /// said.
    #[doc(hidden)]
    pub fn forward_tiled<const R: usize, const O: usize>(
        &self,
        inputs: &[&[f32]],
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

        // Split each input.
        let mut suits = Vec::with_capacity(nb * 3 * SUIT_LEN * planes);
        let mut rest = Vec::with_capacity(nb * self.honour1.inp);
        for x in inputs {
            let (s, r) = self.split(x);
            suits.extend_from_slice(&s);
            rest.extend_from_slice(&r);
        }
        // The honour branch, then the stem, per suit (shared weights).
        let h1 = self.honour1.apply_rows::<R, O>(&rest, true);
        let mut padded = vec![0.0f32; nseq * plen * planes];
        for q in 0..nseq {
            let row = &suits[q * SUIT_LEN * planes..(q + 1) * SUIT_LEN * planes];
            padded[(q * plen + pad) * planes..(q * plen + pad + SUIT_LEN) * planes]
                .copy_from_slice(row);
        }
        let mut y = vec![0.0f32; cells * c];
        conv(&self.stem, &padded, &windows(planes), &mut y, true);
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

        join_heads(nb, &logits, &hp, &f6, &o9, &v4)
    }
}

/// The output rows of `nb` inputs from what the heads give for all of them
/// ([`outputs`]).
fn join_heads(
    nb: usize,
    logits: &[f32],
    hp: &[f32],
    f6: &[f32],
    o9: &[f32],
    v4: &[f32],
) -> Vec<Vec<f32>> {
    let row = |b: usize| {
        let [logits, hp, f6, o9, v4] = [logits, hp, f6, o9, v4].map(|v| {
            let n = v.len() / nb;
            &v[b * n..(b + 1) * n]
        });
        outputs(logits, hp, f6, o9, v4)
    };
    (0..nb).map(row).collect()
}

/// Mean of each suit's nine cells (`y`: `[suit][cell][channel]`) into `suits`,
/// and the sum and the maximum of the three over the first `2 * c` numbers of
/// `pool`: the same sums in the same order as [`SuitCnn::pool_flat`].
fn pool_suits(y: &[f32], c: usize, suits: &mut [f32], pool: &mut [f32]) {
    for (p, ys) in suits.chunks_exact_mut(c).zip(y.chunks_exact(SUIT_LEN * c)) {
        p.fill(0.0);
        for cell in ys.chunks_exact(c) {
            for (p, v) in p.iter_mut().zip(cell) {
                *p += v;
            }
        }
        p.iter_mut().for_each(|v| *v /= SUIT_LEN as f32);
    }
    let larger = |a: f32, b: f32| if b > a { b } else { a };
    let ((a, rest), (sum, top)) = (suits.split_at(c), pool.split_at_mut(c));
    let (b, d) = rest.split_at(c);
    for ((((s, t), a), b), d) in sum.iter_mut().zip(top).zip(a).zip(b).zip(d) {
        *s = a + b + d;
        *t = larger(larger(*a, *b), *d);
    }
}

/// One input's output row from its heads: four scores for each suited tile
/// (`logits`), the honour tiles' and the other moves' (`hp`), the target classes
/// of each suit (`f6`) and of none (`o9`), and the four values before their mean
/// is taken off (`v4`).
fn outputs(logits: &[f32], hp: &[f32], f6: &[f32], o9: &[f32], v4: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; OUTPUT_LEN];
    for (tile, l) in logits.chunks_exact(4).enumerate() {
        out[tile] = l[0];
        out[35 + tile] = l[1];
        out[69 + tile] = l[2];
        out[107 + tile] = l[3];
    }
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
    for (s, f6) in f6.chunks_exact(6).enumerate() {
        for (j, &v) in f6.iter().enumerate() {
            let kind = 1 + j / 3;
            target[kind * 9 + s * 3 + j % 3] = v;
        }
    }
    for (j, &v) in o9.iter().enumerate() {
        let kind = [0, 3, 4][j / 3];
        target[kind * 9 + j % 3] = v;
    }
    let mean = v4.iter().sum::<f32>() / VALUE_LEN as f32;
    for (o, x) in out[POLICY_LEN + TARGET_LEN..].iter_mut().zip(v4) {
        *o = x - mean;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Lists, SUMS};

    #[test]
    fn a_listing_cut_short_leaves_nothing_behind() {
        let mut kept = Vec::new();
        Lists::set(&mut kept, 1, 1, 8)[0].push(0, 3, 5.0); // (and no `sort`)
        let list = &mut Lists::set(&mut kept, 1, 1, 8)[0];
        list.push(0, 1, 2.0);
        list.sort();
        let all: Vec<_> = (0..SUMS).flat_map(|k| list.of(k, 0, 1)).collect();
        assert_eq!(all, [&(0, 2.0)]);
    }
}
