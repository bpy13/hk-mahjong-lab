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
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Frontier([[i8; 5]; 2]);

impl Frontier {
    const EMPTY: Frontier = Frontier([[-1; 5]; 2]);
    /// The frontier of no tiles at all (the identity of [`Frontier::combine`]).
    pub(crate) const ZERO: Frontier = Frontier([[0, -1, -1, -1, -1], [-1; 5]]);

    fn insert(&mut self, m: u8, t: u8, p: u8) {
        let cell = &mut self.0[p as usize][m.min(4) as usize];
        *cell = (*cell).max(t.min(4) as i8);
    }

    /// Every way to take one option from each group. Associative and
    /// commutative (sums capped at 4, then the maximum), so groups can be
    /// combined in any order.
    pub(crate) fn combine(&self, other: &Frontier) -> Frontier {
        let mut out = Frontier::EMPTY;
        for p1 in 0..2 {
            for m1 in 0..5 {
                let t1 = self.0[p1][m1];
                if t1 < 0 {
                    continue;
                }
                for p2 in 0..2 - p1 {
                    for m2 in 0..5 {
                        let t2 = other.0[p2][m2];
                        if t2 >= 0 {
                            out.insert((m1 + m2) as u8, (t1 + t2) as u8, (p1 + p2) as u8);
                        }
                    }
                }
            }
        }
        out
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
    /// Key: the base-5 count code × 6 + honours × 3 + structure.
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
        const { RefCell::new([(0, Frontier([[0; 5]; 2])); FRONT_SLOTS]) };
}

/// The frontier for one group: a suit (`honours = false`, 9 counts) or the seven
/// honours (`honours = true`, which cannot form chows).
pub(crate) fn group_frontier(counts: &[u8], honours: bool, structure: Structure) -> Frontier {
    let code = counts.iter().rev().fold(0u32, |k, &c| k * 5 + c as u32);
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
        let f = group_search(counts, honours, structure);
        CACHE.with(|cache| cache.borrow_mut().insert(key, f));
        f
    });
    FRONT.with(|t| t.borrow_mut()[slot] = (key, f));
    f
}

/// The frontier of one group worked out afresh ([`group_frontier`] keeps it).
fn group_search(counts: &[u8], honours: bool, structure: Structure) -> Frontier {
    let mut out = Frontier::EMPTY;
    let mut c = [0u8; 9];
    c[..counts.len()].copy_from_slice(counts);
    let chows = !honours && structure != Structure::AllPungs;
    search(
        &mut c,
        counts.len(),
        0,
        (0, 0, 0),
        chows,
        structure != Structure::AllChows,
        &mut out,
    );
    out
}

#[allow(clippy::too_many_arguments)]
fn search(
    c: &mut [u8; 9],
    len: usize,
    from: usize,
    (m, t, p): (u8, u8, u8),
    chows: bool,
    pungs: bool,
    out: &mut Frontier,
) {
    let Some(i) = (from..len).find(|&i| c[i] > 0) else {
        out.insert(m, t, p);
        return;
    };
    if pungs && c[i] >= 3 {
        c[i] -= 3;
        search(c, len, i, (m + 1, t, p), chows, pungs, out);
        c[i] += 3;
    }
    if chows && i + 2 < len && c[i + 1] > 0 && c[i + 2] > 0 {
        c[i] -= 1;
        c[i + 1] -= 1;
        c[i + 2] -= 1;
        search(c, len, i, (m + 1, t, p), chows, pungs, out);
        c[i] += 1;
        c[i + 1] += 1;
        c[i + 2] += 1;
    }
    if c[i] >= 2 {
        c[i] -= 2;
        if p == 0 {
            search(c, len, i, (m, t, 1), chows, pungs, out);
        }
        if pungs {
            search(c, len, i, (m, t + 1, p), chows, pungs, out);
        }
        c[i] += 2;
    }
    if chows {
        for gap in [1, 2] {
            if i + gap < len && c[i + gap] > 0 {
                c[i] -= 1;
                c[i + gap] -= 1;
                search(c, len, i, (m, t + 1, p), chows, pungs, out);
                c[i] += 1;
                c[i + gap] += 1;
            }
        }
    }
    // Leave one copy of tile i unused.
    c[i] -= 1;
    search(c, len, i, (m, t, p), chows, pungs, out);
    c[i] += 1;
}

/// Standard-form shanten of `concealed` with `melds` melds already on the table,
/// using only meld shapes allowed by `structure`. Works for 13- and 14-tile hands.
pub fn standard_shanten(concealed: &TileCounts, melds: usize, structure: Structure) -> i8 {
    let mut f = group_frontier(&concealed.0[27..34], true, structure);
    for suit in Suit::ALL {
        f = f.combine(&group_frontier(
            &concealed.suit_counts(suit),
            false,
            structure,
        ));
    }
    shanten_of(&f, melds, concealed.total())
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
pub(crate) fn shanten_of(f: &Frontier, melds: usize, tiles: usize) -> i8 {
    let need = 4 - melds.min(4) as i8;
    let mut best = i8::MAX;
    for p in 0..2 {
        for m in 0..5 {
            let t = f.0[p][m];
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
const ORPHANS: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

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

/// The frontier of group `g` of `hand` ([`group_of`]), any meld shapes.
fn hand_group(hand: &TileCounts, g: usize) -> Frontier {
    if g == 3 {
        group_frontier(&hand.0[27..34], true, Structure::Any)
    } else {
        group_frontier(&hand.0[g * 9..g * 9 + 9], false, Structure::Any)
    }
}

/// [`shanten`] of one hand with a tile taken out and, perhaps, another put in,
/// for many such changes. A change touches one group or two, so the groups it
/// leaves alone are combined once for the hand ([`Frontier::combine`] gives the
/// same frontier in any order). Every answer is [`shanten`]'s on the changed
/// hand.
#[derive(Clone, Debug)]
pub struct Swaps {
    hand: TileCounts,
    /// The hand's tiles, counted once.
    tiles: usize,
    melds: usize,
    /// `[a]`: the three groups other than `a`, combined.
    rest3: [Frontier; 4],
    /// `[a][b]`, `a != b`: the two groups other than `a` and `b`, combined.
    rest2: [[Frontier; 4]; 4],
    /// `[tile]`: the tile's group with one more copy of it, once asked for.
    plus: [Option<Frontier>; 34],
}

impl Swaps {
    /// For `hand` with `melds` melds on the table.
    pub fn new(hand: &TileCounts, melds: usize) -> Swaps {
        let groups: [Frontier; 4] = std::array::from_fn(|g| hand_group(hand, g));
        let mut rest2 = [[Frontier::ZERO; 4]; 4];
        for a in 0..4 {
            for b in a + 1..4 {
                let mut others = (0..4).filter(|&g| g != a && g != b);
                let (c, d) = (others.next().expect("four"), others.next().expect("four"));
                rest2[a][b] = groups[c].combine(&groups[d]);
                rest2[b][a] = rest2[a][b];
            }
        }
        let rest3 = std::array::from_fn(|a| {
            let b = (a + 1) % 4;
            groups[b].combine(&rest2[a][b])
        });
        Swaps {
            hand: *hand,
            tiles: hand.total(),
            melds,
            rest3,
            rest2,
            plus: [None; 34],
        }
    }

    /// The hand less one copy of `t`, which it must hold.
    pub fn minus(&mut self, t: Tile) -> Minus<'_> {
        let group = group_of(t);
        let mut hand = self.hand;
        hand.remove(t);
        Minus {
            group,
            own: hand_group(&hand, group),
            with: [None; 4],
            hand,
            swaps: self,
        }
    }
}

/// A hand less one tile ([`Swaps::minus`]).
#[derive(Debug)]
pub struct Minus<'s> {
    swaps: &'s mut Swaps,
    /// The group of the tile taken out, and that group without it.
    group: usize,
    own: Frontier,
    /// `[b]`: `own` combined with the two groups other than `group` and `b`.
    with: [Option<Frontier>; 4],
    /// The hand less the tile.
    hand: TileCounts,
}

impl Minus<'_> {
    /// [`shanten`]'s end for the four groups' frontier `f` of `hand`.
    fn finish(&self, f: &Frontier, hand: &TileCounts, tiles: usize) -> i8 {
        debug_assert_eq!(tiles, hand.total());
        let s = shanten_of(f, self.swaps.melds, tiles);
        if self.swaps.melds == 0 {
            s.min(orphans_shanten(hand))
        } else {
            s
        }
    }

    /// [`shanten`] of the hand less the tile.
    pub fn shanten(&self) -> i8 {
        let f = self.own.combine(&self.swaps.rest3[self.group]);
        self.finish(&f, &self.hand, self.swaps.tiles - 1)
    }

    /// [`shanten`] of the hand less the tile and with one more copy of `x`
    /// (fewer than four held).
    pub fn shanten_with(&mut self, x: Tile) -> i8 {
        let b = group_of(x);
        let mut hand = self.hand;
        hand.add(x);
        let f = if b == self.group {
            hand_group(&hand, b).combine(&self.swaps.rest3[b])
        } else {
            let with = match self.with[b] {
                Some(f) => f,
                None => {
                    let f = self.own.combine(&self.swaps.rest2[self.group][b]);
                    self.with[b] = Some(f);
                    f
                }
            };
            // The tile taken out lies in another group, so `x`'s group is the
            // whole hand's with `x` added.
            let i = x.index() as usize;
            let plus = match self.swaps.plus[i] {
                Some(f) => f,
                None => {
                    let mut full = self.swaps.hand;
                    full.add(x);
                    let f = hand_group(&full, b);
                    self.swaps.plus[i] = Some(f);
                    f
                }
            };
            with.combine(&plus)
        };
        self.finish(&f, &hand, self.swaps.tiles)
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
                asks.push((counts, len, honours, structure));
            }
        }
        assert!(asks.len() > 4 * FRONT_SLOTS, "{} asks", asks.len());
        let order: Vec<usize> = (0..asks.len()).chain((0..asks.len()).rev()).collect();
        for (n, &i) in order.iter().enumerate() {
            let (counts, len, honours, structure) = asks[i];
            let kept = group_frontier(&counts[..len], honours, structure);
            let fresh = group_search(&counts[..len], honours, structure);
            assert_eq!(kept, fresh, "ask {n} (group {i})");
        }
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
                for x in Tile::all_kinds().filter(|&x| less[x] < 4) {
                    let mut more = less;
                    more.add(x);
                    let want = shanten(&more, melds);
                    assert_eq!(minus.shanten_with(x), want, "hand {case}, a tile swapped");
                    asked += 1;
                }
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
