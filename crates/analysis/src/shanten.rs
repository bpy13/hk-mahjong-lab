//! Shanten: how many tile exchanges a hand is from being ready (one tile from
//! complete). `-1` means complete, `0` ready, `1` one exchange from ready, …
//!
//! The standard form uses the classic count: with `m` melds, `t` partial melds
//! (pairs, two-sided or gapped pairs of a suit) and `p` = 1 if a pair is set aside
//! as the eyes, a hand needing 4 melds is `8 − 2m − t − p` exchanges from complete,
//! where at most `4 − m` partials count. Each suit is searched once per count
//! vector and cached; honours are counted directly.
//!
//! Like the usual formula, this ignores how many copies remain: a hand whose
//! only wait would be a fifth copy of a tile it already holds four of counts as
//! ready. Tile-acceptance counts ([`crate::acceptance`]) do use availability.

use mahjong_tiles::{Suit, Tile, TileCounts};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::marker::PhantomData;

/// Which meld shapes a target hand may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Structure {
    /// Chows and pungs.
    Any,
    /// Pungs (and kongs) only (#15).
    AllPungs,
    /// Chows only (#14).
    AllChows,
}

/// For a group of tiles (one suit, or all honours): for each pair count `p`
/// (0 or 1) and meld count `m` (0–4), the most partial melds `t` that can be
/// formed alongside, or -1 if that `(p, m)` is impossible. For fixed `p` and
/// `m`, more partials are never worse, so this frontier is all that matters.
type Most = [[i8; 5]; 2];

fn insert(most: &mut Most, m: u8, t: u8, p: u8) {
    let cell = &mut most[p as usize][m.min(4) as usize];
    *cell = (*cell).max(t.min(4) as i8);
}

/// Every way to take one option from each group.
fn combined(a: &Most, b: &Most) -> Most {
    let mut out = [[-1; 5]; 2];
    for p1 in 0..2 {
        for m1 in 0..5 {
            let t1 = a[p1][m1];
            if t1 < 0 {
                continue;
            }
            for (p2, row) in b.iter().enumerate().take(2 - p1) {
                for (m2, &t2) in row.iter().enumerate() {
                    if t2 >= 0 {
                        insert(&mut out, (m1 + m2) as u8, (t1 + t2) as u8, (p1 + p2) as u8);
                    }
                }
            }
        }
    }
    out
}

/// A frontier ([`Most`]) by its number among those this thread has met.
///
/// There are few: whatever a suit or the honours hold of a hand's 14 tiles, a
/// group has one of 221 frontiers, and groups together one of 444 (a test counts
/// them). So what two of them combine to and the shanten each stands for are
/// kept in tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Frontier(u16);

/// More than all frontiers there are.
const LIMIT: usize = 512;

/// Tile counts [`shanten_of`] tells apart: from 13 on it always leaves one over.
const TILES: usize = 14;

struct Known {
    list: RefCell<Vec<Most>>,
    numbers: RefCell<HashMap<Most, Frontier>>,
    /// `[a][b]`: `a` and `b` combined, `UNKNOWN` until asked for.
    joined: Box<[Cell<Frontier>]>,
    /// `[f][melds][tiles]`: [`shanten_of`].
    shanten: Box<[Cell<i8>]>,
}

const UNKNOWN: Frontier = Frontier(u16::MAX);

thread_local! {
    static KNOWN: Known = {
        let known = Known {
            list: RefCell::default(),
            numbers: RefCell::default(),
            joined: vec![Cell::new(UNKNOWN); LIMIT * LIMIT].into(),
            shanten: vec![Cell::new(0); LIMIT * 5 * TILES].into(),
        };
        known.number([[0, -1, -1, -1, -1], [-1; 5]]);
        known
    };
}

impl Known {
    /// The number of a frontier, a new one for one not met before.
    fn number(&self, most: Most) -> Frontier {
        let mut list = self.list.borrow_mut();
        *self.numbers.borrow_mut().entry(most).or_insert_with(|| {
            let f = list.len();
            assert!(f < LIMIT, "more frontiers than there are");
            for (at, cell) in self.shanten[f * 5 * TILES..][..5 * TILES]
                .iter()
                .enumerate()
            {
                cell.set(shanten_from(&most, at / TILES, at % TILES));
            }
            list.push(most);
            Frontier(f as u16)
        })
    }
}

impl Frontier {
    /// The frontier of no tiles at all (the identity of [`Frontier::combine`]).
    pub(crate) const ZERO: Frontier = Frontier(0);

    /// Every way to take one option from each group. Associative and
    /// commutative (sums capped at 4, then the maximum), so groups can be
    /// combined in any order.
    pub(crate) fn combine(self, other: Frontier) -> Frontier {
        KNOWN.with(|known| {
            let kept = &known.joined[self.0 as usize * LIMIT + other.0 as usize];
            if kept.get() == UNKNOWN {
                let f = {
                    let list = known.list.borrow();
                    combined(&list[self.0 as usize], &list[other.0 as usize])
                };
                kept.set(known.number(f));
            }
            kept.get()
        })
    }
}

/// A cheap hasher for the cache's packed `u32` keys. The default SipHash took
/// most of the time of a cache hit, and the faan-aware measures look up the
/// cache hundreds of times per encoded position.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u32(&mut self, k: u32) {
        self.write_u64(k as u64);
    }
    fn write_u64(&mut self, k: u64) {
        // Fibonacci hashing; hashbrown takes its bucket from the top bits and its
        // tag from the top 7, so mix them well.
        self.0 = (self.0 ^ k).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

thread_local! {
    /// Key: the group's code ([`code_of`]) × 6 + honours × 3 + structure.
    static CACHE: RefCell<HashMap<u32, Frontier, BuildHasherDefault<KeyHasher>>> =
        RefCell::new(HashMap::default());
}

/// Slots of the small table in front of the map: a power of two.
const FRONT_SLOTS: usize = 1 << 12;

thread_local! {
    /// The frontier last asked for in each slot of a small table, by the map's
    /// key. A look-up here costs a fraction of one in the map, and a play-out
    /// asks for the same few groups again and again. No group has key 0, so 0
    /// marks an empty slot.
    static FRONT: RefCell<[(u32, Frontier); FRONT_SLOTS]> =
        const { RefCell::new([(0, UNKNOWN); FRONT_SLOTS]) };
}

/// What one copy of a group's tile adds to the group's code.
pub(crate) const FIVES: [u32; 9] = [1, 5, 25, 125, 625, 3_125, 15_625, 78_125, 390_625];

/// A group's counts as one base-5 number.
pub(crate) fn code_of(counts: &[u8]) -> u32 {
    counts.iter().rev().fold(0, |k, &c| k * 5 + c as u32)
}

/// The frontier for one group, by its code: a suit (`honours = false`, 9 counts)
/// or the seven honours (`honours = true`, which cannot form chows).
pub(crate) fn group_frontier(code: u32, honours: bool, structure: Structure) -> Frontier {
    if code == 0 {
        return Frontier::ZERO;
    }
    let key = code * 6 + honours as u32 * 3 + structure as u32;
    let slot = (key.wrapping_mul(0x9E37_79B9) >> (32 - FRONT_SLOTS.trailing_zeros())) as usize;
    let (front_key, front) = FRONT.with(|t| t.borrow()[slot]);
    if front_key == key {
        return front;
    }
    let known = CACHE.with(|c| c.borrow().get(&key).copied());
    let f = known.unwrap_or_else(|| {
        let counts: [u8; 9] = std::array::from_fn(|k| (code / FIVES[k] % 5) as u8);
        let f = group_search(&counts, honours, structure);
        let f = KNOWN.with(|known| known.number(f));
        CACHE.with(|cache| cache.borrow_mut().insert(key, f));
        f
    });
    FRONT.with(|t| t.borrow_mut()[slot] = (key, f));
    f
}

/// The frontier of one group worked out afresh ([`group_frontier`] keeps it).
fn group_search(counts: &[u8; 9], honours: bool, structure: Structure) -> Most {
    let mut out = [[-1; 5]; 2];
    let mut c = *counts;
    let chows = !honours && structure != Structure::AllPungs;
    search(
        &mut c,
        0,
        (0, 0, 0),
        chows,
        structure != Structure::AllChows,
        &mut out,
    );
    out
}

fn search(
    c: &mut [u8; 9],
    from: usize,
    (m, t, p): (u8, u8, u8),
    chows: bool,
    pungs: bool,
    out: &mut Most,
) {
    let Some(i) = (from..9).find(|&i| c[i] > 0) else {
        insert(out, m, t, p);
        return;
    };
    if pungs && c[i] >= 3 {
        c[i] -= 3;
        search(c, i, (m + 1, t, p), chows, pungs, out);
        c[i] += 3;
    }
    if chows && i + 2 < 9 && c[i + 1] > 0 && c[i + 2] > 0 {
        c[i] -= 1;
        c[i + 1] -= 1;
        c[i + 2] -= 1;
        search(c, i, (m + 1, t, p), chows, pungs, out);
        c[i] += 1;
        c[i + 1] += 1;
        c[i + 2] += 1;
    }
    if c[i] >= 2 {
        c[i] -= 2;
        if p == 0 {
            search(c, i, (m, t, 1), chows, pungs, out);
        }
        if pungs {
            search(c, i, (m, t + 1, p), chows, pungs, out);
        }
        c[i] += 2;
    }
    if chows {
        for gap in [1, 2] {
            if i + gap < 9 && c[i + gap] > 0 {
                c[i] -= 1;
                c[i + gap] -= 1;
                search(c, i, (m, t + 1, p), chows, pungs, out);
                c[i] += 1;
                c[i + gap] += 1;
            }
        }
    }
    // Leave one copy of tile i unused.
    c[i] -= 1;
    search(c, i, (m, t, p), chows, pungs, out);
    c[i] += 1;
}

/// Standard-form shanten of `concealed` with `melds` melds already on the table,
/// using only meld shapes allowed by `structure`. Works for 13- and 14-tile hands.
pub fn standard_shanten(concealed: &TileCounts, melds: usize, structure: Structure) -> i8 {
    let mut f = group_frontier(code_of(&concealed.0[27..34]), true, structure);
    for suit in Suit::ALL {
        let code = code_of(&concealed.suit_counts(suit));
        f = f.combine(group_frontier(code, false, structure));
    }
    shanten_of(f, melds, concealed.total())
}

/// Standard-form shanten from the combined frontier of all four groups, whose
/// groups hold `tiles` tiles in all.
///
/// Without a pair, the classic count assumes a leftover tile to wait on for the
/// eyes. A faan plan ([`crate::faan_shanten`]) sets aside the tiles it forbids, so
/// the tiles it keeps may all be used up in melds and partials: then the eyes
/// need one exchange more. Four pin pungs and a Green toward a full flush are one
/// exchange from ready, not ready (the review's rollout bot swapped a live flush
/// wait for an honour single because of this, plan 2026-11-09 Task 1). A full
/// hand of 13 − 3 × melds tiles always has a leftover tile, so plain shanten is
/// unchanged.
pub(crate) fn shanten_of(f: Frontier, melds: usize, tiles: usize) -> i8 {
    let at = (f.0 as usize * 5 + melds.min(4)) * TILES + tiles.min(TILES - 1);
    KNOWN.with(|known| known.shanten[at].get())
}

/// [`shanten_of`] worked out afresh.
fn shanten_from(most: &Most, melds: usize, tiles: usize) -> i8 {
    let need = 4 - melds as i8;
    let mut best = i8::MAX;
    for p in 0..2 {
        for m in 0..5 {
            let t = most[p][m];
            if t < 0 {
                continue;
            }
            let m = (m as i8).min(need);
            let t = t.min(need - m);
            let no_leftover = p == 0 && tiles <= (3 * m + 2 * t) as usize;
            best = best.min(2 * need - 2 * m - t - p as i8 + no_leftover as i8);
        }
    }
    best
}

/// Thirteen-orphans shanten (only meaningful with no melds).
pub fn orphans_shanten(concealed: &TileCounts) -> i8 {
    let (mut kinds, mut pair) = (0i8, false);
    for i in ORPHANS {
        let c = concealed.0[i];
        kinds += (c > 0) as i8;
        pair |= c >= 2;
    }
    13 - kinds - pair as i8
}

/// The thirteen orphans by tile index: each suit's 1 and 9, then the honours.
pub(crate) const ORPHANS: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

/// The smaller of standard and thirteen-orphans shanten.
pub fn shanten(concealed: &TileCounts, melds: usize) -> i8 {
    let s = standard_shanten(concealed, melds, Structure::Any);
    if melds == 0 {
        s.min(orphans_shanten(concealed))
    } else {
        s
    }
}

/// The group a tile belongs to: its suit (0 to 2) or the honours (3).
fn group_of(t: Tile) -> usize {
    (t.index() as usize / 9).min(3)
}

/// The code of group `g` of `hand` ([`group_of`]).
pub(crate) fn hand_code(hand: &TileCounts, g: usize) -> u32 {
    code_of(&hand.0[g * 9..(g * 9 + 9).min(34)])
}

/// The frontier of group `g` by its code, any meld shapes.
fn any_group(code: u32, g: usize) -> Frontier {
    group_frontier(code, g == 3, Structure::Any)
}

/// What one copy of `t` adds to its group's code.
fn step(t: Tile) -> u32 {
    FIVES[t.index() as usize % 9]
}

/// The tiles (a bit for each tile index) that can add something to `hand`'s
/// shape: a copy of theirs is held, or, for a suit's tile, one within two places
/// of theirs. Any other joins no meld, pair or partial meld.
pub(crate) fn touching(hand: &TileCounts) -> u64 {
    let mut out = 0;
    for g in 0..4 {
        let from = g * 9;
        let to = (from + 9).min(34);
        let held = (from..to).fold(0u64, |m, i| m | ((hand.0[i] > 0) as u64) << (i - from));
        let near = if g < 3 {
            held << 2 | held << 1 | held >> 1 | held >> 2
        } else {
            0
        };
        out |= ((held | near) & 0x1FF) << from;
    }
    out
}

/// [`shanten`] of one hand with a tile taken out and, perhaps, another put in,
/// for many such changes. A change touches one group or two, so the groups it
/// leaves alone are combined once for the hand ([`Frontier::combine`] gives the
/// same frontier in any order). Every answer is [`shanten`]'s on the changed
/// hand.
#[derive(Clone, Debug)]
pub struct Swaps {
    hand: TileCounts,
    /// Each group's code ([`code_of`]).
    codes: [u32; 4],
    /// The hand's tiles, counted once.
    tiles: usize,
    melds: usize,
    /// `[a]`: the three groups other than `a`, combined.
    rest3: [Frontier; 4],
    /// `[a][b]`, `a != b`: the two groups other than `a` and `b`, combined.
    rest2: [[Frontier; 4]; 4],
    /// `[tile]`: the tile's group with one more copy of it, once asked for.
    plus: [Option<Frontier>; 34],
    /// A frontier is a number in this thread's own list ([`Frontier`]), so no
    /// other thread may read it: neither `Send` nor `Sync`.
    here: PhantomData<*const ()>,
}

impl Swaps {
    /// For `hand` with `melds` melds on the table.
    pub fn new(hand: &TileCounts, melds: usize) -> Swaps {
        let codes = std::array::from_fn(|g| hand_code(hand, g));
        let groups: [Frontier; 4] = std::array::from_fn(|g| any_group(codes[g], g));
        let mut rest2 = [[Frontier::ZERO; 4]; 4];
        for a in 0..4 {
            for b in a + 1..4 {
                let mut others = (0..4).filter(|&g| g != a && g != b);
                let (c, d) = (others.next().expect("four"), others.next().expect("four"));
                rest2[a][b] = groups[c].combine(groups[d]);
                rest2[b][a] = rest2[a][b];
            }
        }
        let rest3 = std::array::from_fn(|a| {
            let b = (a + 1) % 4;
            groups[b].combine(rest2[a][b])
        });
        Swaps {
            hand: *hand,
            codes,
            tiles: hand.total(),
            melds,
            rest3,
            rest2,
            plus: [None; 34],
            here: PhantomData,
        }
    }

    /// The hand less one copy of `t`, which it must hold.
    pub fn minus(&mut self, t: Tile) -> Minus<'_> {
        let group = group_of(t);
        let mut hand = self.hand;
        hand.remove(t);
        let code = self.codes[group] - step(t);
        Minus {
            group,
            code,
            own: any_group(code, group),
            with: [None; 4],
            orphans: if self.melds == 0 {
                orphans_shanten(&hand)
            } else {
                i8::MAX
            },
            hand,
            swaps: self,
        }
    }
}

/// A hand less one tile ([`Swaps::minus`]).
#[derive(Debug)]
pub struct Minus<'s> {
    swaps: &'s mut Swaps,
    /// The group of the tile taken out, and that group's code and frontier
    /// without it.
    group: usize,
    code: u32,
    own: Frontier,
    /// `[b]`: `own` combined with the two groups other than `group` and `b`.
    with: [Option<Frontier>; 4],
    /// Thirteen-orphans shanten of the hand less the tile (none with melds).
    orphans: i8,
    /// The hand less the tile.
    hand: TileCounts,
}

impl Minus<'_> {
    /// [`shanten`] of the hand less the tile.
    pub fn shanten(&self) -> i8 {
        let f = self.own.combine(self.swaps.rest3[self.group]);
        shanten_of(f, self.swaps.melds, self.swaps.tiles - 1).min(self.orphans)
    }

    /// [`shanten`] of the hand less the tile and with one more copy of `x`
    /// (fewer than four held).
    pub fn shanten_with(&mut self, x: Tile) -> i8 {
        let b = group_of(x);
        let f = if b == self.group {
            any_group(self.code + step(x), b).combine(self.swaps.rest3[b])
        } else {
            let with = match self.with[b] {
                Some(f) => f,
                None => {
                    let f = self.own.combine(self.swaps.rest2[self.group][b]);
                    self.with[b] = Some(f);
                    f
                }
            };
            // The tile taken out lies in another group, so `x`'s group is the
            // whole hand's with `x` added.
            let i = x.index() as usize;
            let code = self.swaps.codes[b] + step(x);
            let plus = *self.swaps.plus[i].get_or_insert_with(|| any_group(code, b));
            with.combine(plus)
        };
        let s = shanten_of(f, self.swaps.melds, self.swaps.tiles);
        // One more tile brings the orphans one nearer at the most.
        if self.orphans > s {
            return s;
        }
        let mut hand = self.hand;
        hand.add(x);
        s.min(orphans_shanten(&hand))
    }

    /// The tiles of `ask` (a bit for each tile index, fewer than four of it held)
    /// that bring the hand less the tile below [`Minus::shanten`].
    pub fn lowering(&mut self, ask: u64) -> u64 {
        let base = self.shanten();
        // A tile that touches nothing only adds a leftover tile (see
        // `shanten_of`). Where that is enough, any tile is.
        let f = self.own.combine(self.swaps.rest3[self.group]);
        if shanten_of(f, self.swaps.melds, self.swaps.tiles) < base {
            return ask;
        }
        let orphans = if self.orphans <= base {
            ORPHANS.iter().fold(0, |m, &i| m | 1 << i)
        } else {
            0
        };
        let mut left = ask & (touching(&self.hand) | orphans);
        let mut low = 0;
        while left != 0 {
            let i = left.trailing_zeros();
            left &= left - 1;
            let x = Tile::from_index(i as u8);
            low |= ((self.shanten_with(x) < base) as u64) << i;
        }
        low
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahjong_tiles::parse_tiles;

    fn c(s: &str) -> TileCounts {
        TileCounts::from_tiles(&parse_tiles(s).unwrap())
    }

    /// A hand of `size` tiles, often kept to one suit and the honours, so that
    /// a group holds many tiles.
    fn random_hand(rng: &mut rand::rngs::SmallRng, size: usize) -> TileCounts {
        use rand::Rng;
        let suit = rng.gen_range(0..3u8);
        let narrow = rng.gen_bool(0.4);
        let mut hand = TileCounts::new();
        while hand.total() < size {
            let i = if narrow && rng.gen_bool(0.7) {
                suit * 9 + rng.gen_range(0..9)
            } else if rng.gen_bool(0.3) {
                rng.gen_range(27..34)
            } else {
                rng.gen_range(0..34)
            };
            let t = Tile::from_index(i);
            if hand[t] < 4 {
                hand.add(t);
            }
        }
        hand
    }

    /// The kept frontiers are those of a fresh search, for more groups than
    /// the small table has slots, asked for in two orders.
    #[test]
    fn kept_frontiers_match_a_fresh_search() {
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(9);
        let mut asks = Vec::new();
        for case in 0..6_000 {
            let honours = case % 4 == 3;
            let mut counts = [0u8; 9];
            let len = if honours { 7 } else { 9 };
            for _ in 0..rng.gen_range(1..=11) {
                let i = rng.gen_range(0..len);
                counts[i] = (counts[i] + 1).min(4);
            }
            for structure in [Structure::Any, Structure::AllPungs, Structure::AllChows] {
                asks.push((counts, honours, structure));
            }
        }
        assert!(asks.len() > 4 * FRONT_SLOTS, "{} asks", asks.len());
        let order: Vec<usize> = (0..asks.len()).chain((0..asks.len()).rev()).collect();
        for (n, &i) in order.iter().enumerate() {
            let (counts, honours, structure) = asks[i];
            let kept = group_frontier(code_of(&counts), honours, structure);
            let kept = KNOWN.with(|known| known.list.borrow()[kept.0 as usize]);
            let fresh = group_search(&counts, honours, structure);
            assert_eq!(kept, fresh, "ask {n} (group {i})");
        }
    }

    /// Every group there is, any counts of up to four, and all that groups
    /// combine to: few enough for the tables. Each group's frontier comes from
    /// smaller groups' (one option taken off its first tile), as [`search`]
    /// finds it.
    #[test]
    #[ignore = "slow in a debug build: cargo test --release -p mahjong-analysis frontiers -- --ignored"]
    fn frontiers_are_few() {
        use std::collections::HashSet;
        let none: Most = [[0, -1, -1, -1, -1], [-1; 5]];
        let (mut all, mut in_a_hand) = (HashSet::new(), HashSet::from([none]));
        for structure in [Structure::Any, Structure::AllPungs, Structure::AllChows] {
            for honours in [false, true] {
                let len = if honours { 7 } else { 9 };
                let chows = !honours && structure != Structure::AllPungs;
                let pungs = structure != Structure::AllChows;
                let mut kept: Vec<Most> = vec![none];
                for code in 1..5u32.pow(len as u32) {
                    let c = |k: usize| if k < len { code / FIVES[k] % 5 } else { 0 };
                    let i = (0..len).find(|&k| c(k) > 0).expect("a tile");
                    let mut out: Most = [[-1; 5]; 2];
                    let mut take = |tiles: &[usize], m: u8, t: u8, p: u8| {
                        let rest = code - tiles.iter().map(|&k| FIVES[k]).sum::<u32>();
                        let from = kept[rest as usize];
                        for (p0, row) in from.iter().enumerate().take(2 - p as usize) {
                            for (m0, &t0) in row.iter().enumerate().filter(|x| *x.1 >= 0) {
                                insert(&mut out, m0 as u8 + m, t0 as u8 + t, p0 as u8 + p);
                            }
                        }
                    };
                    take(&[i], 0, 0, 0);
                    if pungs && c(i) >= 3 {
                        take(&[i, i, i], 1, 0, 0);
                    }
                    if c(i) >= 2 {
                        take(&[i, i], 0, 0, 1);
                        if pungs {
                            take(&[i, i], 0, 1, 0);
                        }
                    }
                    if chows {
                        for gap in [1, 2] {
                            if c(i + gap) > 0 {
                                take(&[i, i + gap], 0, 1, 0);
                            }
                        }
                        if c(i + 1) > 0 && c(i + 2) > 0 {
                            take(&[i, i + 1, i + 2], 1, 0, 0);
                        }
                    }
                    if (0..len).map(c).sum::<u32>() <= 14 {
                        in_a_hand.insert(out);
                        if code % 997 == 0 {
                            let counts = std::array::from_fn(|k| c(k) as u8);
                            let found = group_search(&counts, honours, structure);
                            assert_eq!(out, found, "{counts:?}");
                        }
                    }
                    kept.push(out);
                }
                all.extend(kept);
            }
        }
        let ones: Vec<Most> = all.iter().copied().collect();
        assert_eq!(in_a_hand.len(), 221, "frontiers of one group in a hand");
        let mut edge = ones.clone();
        while !edge.is_empty() {
            let pairs = edge.iter().flat_map(|a| ones.iter().map(move |b| (a, b)));
            edge = pairs
                .map(|(a, b)| combined(a, b))
                .filter(|&f| all.insert(f))
                .collect();
        }
        assert_eq!(all.len(), 444, "frontiers in all");
        assert!(all.len() <= LIMIT);
    }

    /// Thirteen-orphans shanten by the fixed list is that by every tile's own
    /// answer to "terminal or honour".
    #[test]
    fn orphans_shanten_matches_its_first_form() {
        use rand::rngs::SmallRng;
        use rand::SeedableRng;
        let mut rng = SmallRng::seed_from_u64(13);
        for case in 0..3_000 {
            let hand = random_hand(&mut rng, 1 + case % 14);
            let mut kinds = 0;
            let mut pair = false;
            for t in Tile::all_kinds().filter(|t| t.is_terminal_or_honour()) {
                kinds += (hand[t] > 0) as i8;
                pair |= hand[t] >= 2;
            }
            assert_eq!(
                orphans_shanten(&hand),
                13 - kinds - pair as i8,
                "hand {case}"
            );
        }
    }

    /// [`Swaps`] gives [`shanten`] of the changed hand: every tile taken out
    /// of random hands, and every tile then put in.
    #[test]
    fn swaps_give_shanten_of_the_changed_hand() {
        use rand::rngs::SmallRng;
        use rand::SeedableRng;
        let mut rng = SmallRng::seed_from_u64(11);
        let mut asked = 0u32;
        for case in 0..2_000 {
            let melds = case % 5;
            let hand = random_hand(&mut rng, 14 - 3 * melds);
            let mut swaps = Swaps::new(&hand, melds);
            for t in hand.kinds() {
                let mut less = hand;
                less.remove(t);
                let mut minus = swaps.minus(t);
                assert_eq!(
                    minus.shanten(),
                    shanten(&less, melds),
                    "hand {case}, less a tile"
                );
                let (mut ask, mut low) = (0u64, 0u64);
                for x in Tile::all_kinds().filter(|&x| less[x] < 4) {
                    let mut more = less;
                    more.add(x);
                    let want = shanten(&more, melds);
                    assert_eq!(minus.shanten_with(x), want, "hand {case}, a tile swapped");
                    ask |= 1 << x.index();
                    low |= ((want < shanten(&less, melds)) as u64) << x.index();
                    asked += 1;
                }
                assert_eq!(
                    minus.lowering(ask),
                    low,
                    "hand {case}, the tiles that lower it"
                );
            }
        }
        assert!(asked > 300_000, "{asked} swaps checked");
    }

    #[test]
    fn known_values() {
        assert_eq!(shanten(&c("123m 456m 789p EEE 55s"), 0), -1);
        assert_eq!(shanten(&c("123m 456m 789p EEE 5s"), 0), 0);
        assert_eq!(shanten(&c("123m 456m 789p EE 56s"), 0), 0);
        assert_eq!(shanten(&c("123m 456m 789p E 5s 7s N"), 0), 1);
        assert_eq!(shanten(&c("19m 19p 19s ESWN WhG 5m"), 0), 1);
        assert_eq!(shanten(&c("19m 19p 19s ESWN WhGR"), 0), 0);
        // With a meld on the table, 10 concealed tiles.
        assert_eq!(shanten(&c("456m 789p EE 56s"), 1), 0);
        // Scattered: no partials, so 8 by the standard form, 7 toward orphans.
        let scattered = c("147m 258p 369s ESWN");
        assert_eq!(standard_shanten(&scattered, 0, Structure::Any), 8);
        assert_eq!(shanten(&scattered, 0), 7);
    }

    #[test]
    fn structures() {
        let h = c("123m 456m 789p EEE 5s");
        assert_eq!(standard_shanten(&h, 0, Structure::AllPungs), 6);
        assert_eq!(
            standard_shanten(&c("222m 555p 88s EE 9s 1p R"), 0, Structure::AllPungs),
            2
        );
        assert_eq!(
            standard_shanten(&c("234m 567m 345p 678s 9s"), 0, Structure::AllChows),
            0
        );
        assert_eq!(
            standard_shanten(&c("234m 567m 345p RRR 9s"), 0, Structure::AllChows),
            1
        );
    }
}
