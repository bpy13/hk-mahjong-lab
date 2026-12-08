//! The three-stage bot `stage` (plan agreed with the owner, 2026-11-16). No table.
//!
//! Four lines of play: half flush (with full flush and its all-pungs forms),
//! all pungs, thirteen orphans, all chows. The line with the lowest distance
//! leads; ties go in that order; all chows leads only when it is 4 tiles closer
//! than every other line.
//!
//! * **Stage 1**: the hand holds tiles outside the leading line. Throw the tile
//!   least relevant to the lines, in their order. For a half flush the two best
//!   suits are both kept while the third suit still has tiles.
//! * **Stage 2**: every tile fits. Order: distance, faan, helping tiles,
//!   connection, copies already visible (more: thrown first), random.
//! * **Stage 3**: the hand is ready or one tile from ready (any legal win; two from ready with `ready: 2`). The
//!   1-step and 2-step count: winning tiles times their points, plus the draws
//!   that lead to a better ready hand, weighted by their chance.
//!
//! Claims in stage 1: always take a win; never kong; pung when all pungs leads,
//! or an honour or a lone pair of a kept suit when the flush leads; chow only in
//! the flush suit, with 8 or more flush tiles and paired honours, and only when
//! the flush is closer afterwards.

use crate::belief::BeliefModel;
use crate::bots::{after_claim, live_winning_tiles, rank_discards, Key as RankKey, Metric};
use crate::danger;
use crate::defence;
use crate::ev::after_own_kong;
use crate::giveup;
use crate::pushfold;
use crate::route::{helpers_of, Route, RouteTarget};
use crate::view::SeatView;
use mahjong_analysis::{faan_shanten, for_each_route_target, Structure, SuitPlan};
use mahjong_games::Policy;
use mahjong_hk::{Action, Meld, State};
use mahjong_tiles::{Suit, Tile, TileCounts};
use rand::{Rng, SeedableRng};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::Arc;

/// A line of play, in tie order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Line {
    Flush = 0,
    Pungs = 1,
    Orphans = 2,
    Chows = 3,
}

const LINES: [Line; 4] = [Line::Flush, Line::Pungs, Line::Orphans, Line::Chows];
/// Distance of a line with no feasible target.
const FAR: i8 = 99;
/// All chows leads only when it is this many tiles closer than every other line
/// (The owner chose 4 on 2026-11-16 after the 40,000-deal matches; his first plan said 2; the env var `STAGE_CHOWS_LEAD` overrides it for test matches).
fn chows_lead() -> i8 {
    static LEAD: std::sync::OnceLock<i8> = std::sync::OnceLock::new();
    *LEAD.get_or_init(|| {
        std::env::var("STAGE_CHOWS_LEAD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
    })
}
/// Flush tiles plus paired honours a hand needs before it may chow in stage 1.
const CHOW_COUNT: u32 = 8;

/// The best targets of each line for one 13-tile hand (lowest distance, then
/// highest faan; all of them when several tie). The flush is kept per suit.
#[derive(Default)]
struct Goals {
    flush: [Vec<RouteTarget>; 3],
    pungs: Vec<RouteTarget>,
    orphans: Vec<RouteTarget>,
    chows: Vec<RouteTarget>,
}

fn push(list: &mut Vec<RouteTarget>, t: RouteTarget) {
    let key = |t: &RouteTarget| (t.distance, Reverse(t.faan));
    match list.first().map(|b| key(&t).cmp(&key(b))) {
        Some(std::cmp::Ordering::Greater) => return,
        Some(std::cmp::Ordering::Less) => list.clear(),
        _ => {}
    }
    list.push(t);
}

fn dist(list: &[RouteTarget]) -> i8 {
    list.first().map_or(FAR, |t| t.distance)
}

impl Goals {
    fn of(view: &SeatView) -> Goals {
        let mut g = Goals::default();
        for_each_route_target(
            &view.hand_view(),
            &view.rules,
            |plan, structure, pungs, faan, _limit, distance| {
                let t = RouteTarget {
                    plan,
                    structure,
                    pungs: pungs.to_vec(),
                    faan,
                    distance,
                };
                match (plan, structure) {
                    (SuitPlan::HalfFlush(s) | SuitPlan::FullFlush(s), _) => {
                        push(&mut g.flush[s as usize], t)
                    }
                    // All honours needs no suit: it serves whichever suit is kept.
                    (SuitPlan::Honours, _) => {
                        for list in &mut g.flush {
                            push(list, t.clone());
                        }
                    }
                    (SuitPlan::Orphans, _) => push(&mut g.orphans, t),
                    (SuitPlan::Mixed, Structure::AllPungs) => push(&mut g.pungs, t),
                    (SuitPlan::Mixed, Structure::AllChows) => push(&mut g.chows, t),
                    // Mixed hands that live on value pungs: dropped as a line.
                    (SuitPlan::Mixed, Structure::Any) => {}
                }
            },
        );
        g
    }

    /// The best flush targets over the given suits.
    fn flush_in(&self, suits: &[Suit]) -> Vec<RouteTarget> {
        let mut out = Vec::new();
        for &s in suits {
            for t in &self.flush[s as usize] {
                push(&mut out, t.clone());
            }
        }
        out
    }

    fn list(&self, line: Line, suits: &[Suit]) -> Vec<RouteTarget> {
        match line {
            Line::Flush => self.flush_in(suits),
            Line::Pungs => self.pungs.clone(),
            Line::Orphans => self.orphans.clone(),
            Line::Chows => self.chows.clone(),
        }
    }

    /// Distance of every line, the flush over the given suits.
    fn dists(&self, suits: &[Suit]) -> [i8; 4] {
        [
            suits
                .iter()
                .map(|&s| dist(&self.flush[s as usize]))
                .min()
                .unwrap_or(FAR),
            dist(&self.pungs),
            dist(&self.orphans),
            dist(&self.chows),
        ]
    }
}

/// The lines, leader first: lowest distance, ties in the fixed order; all chows
/// first only with its 4-tile lead, otherwise ranked as if 4 tiles further.
fn order(d: [i8; 4]) -> [Line; 4] {
    let mut lines = LINES;
    let rest = d[..3].iter().copied().min().unwrap_or(FAR);
    if d[3] < FAR && d[3].saturating_add(chows_lead()) <= rest {
        lines.rotate_right(1);
        return lines;
    }
    lines.sort_by_key(|&l| {
        let far = if l == Line::Chows { chows_lead() } else { 0 };
        (d[l as usize].saturating_add(far), l as usize)
    });
    lines
}

/// The route whose helper weights a line uses.
fn route_of(line: Line) -> Route {
    match line {
        Line::Flush => Route::HalfFlush,
        Line::Pungs => Route::AllPungs,
        Line::Orphans => Route::Limit,
        Line::Chows => Route::AllChows,
    }
}

/// Pairs and neighbours of `t` in the hand (the value bot's measure).
fn connection(hand: &TileCounts, t: Tile) -> i32 {
    let mut n = hand[t] as i32 - 1;
    for d in [-2i8, -1, 1, 2] {
        if let Some(u) = t.offset(d) {
            n += hand[u] as i32 * if d.abs() == 1 { 2 } else { 1 };
        }
    }
    n
}

/// An edge pair (the owner, 2026-11-16: "lone-pair is é‚Šå¼µ, 1 or 9, 2 or 8 when 1 or 9
/// absent respectively"): a pair of 1s or 9s, or of 2s with no 1 in the hand, or of 8s
/// with no 9 in the hand. "Absent" is read as absent from the own hand (my reading).
fn edge_pair(hand: &TileCounts, t: Tile) -> bool {
    let without = |d: i8| t.offset(d).is_none_or(|u| hand[u] == 0);
    match t.number() {
        Some(1 | 9) => true,
        Some(2) => without(-1),
        Some(8) => without(1),
        _ => false,
    }
}

/// Version 1 of the lone pair: no other tile of the hand within two steps.
fn lone_v1(hand: &TileCounts, t: Tile) -> bool {
    [-2i8, -1, 1, 2]
        .iter()
        .all(|&d| t.offset(d).is_none_or(|u| hand[u] == 0))
}

/// Pairs and triplets of the concealed hand among `main`-suit tiles and honours.
fn flush_groups(hand: &TileCounts, main: Suit) -> usize {
    hand.kinds()
        .filter(|t| hand[*t] >= 2 && (t.suit() == Some(main) || t.is_honour()))
        .count()
}

/// Copies of `t` the seat sees outside its own concealed hand.
fn visible(view: &SeatView, t: Tile) -> i32 {
    4 - view.unseen[t] as i32 - view.concealed[t] as i32
}

/// The suits a flush could still use, best first: lowest flush distance, then
/// most tiles, then most pairs and neighbours, then fewest copies visible.
fn suit_order(view: &SeatView, flush_dist: [i8; 3]) -> Vec<Suit> {
    let mut all = view.concealed;
    for m in &view.melds {
        m.add_to(&mut all);
    }
    let mut suits: Vec<Suit> = Suit::ALL
        .into_iter()
        .filter(|&s| flush_dist[s as usize] < FAR)
        .collect();
    suits.sort_by_key(|&s| {
        let of_suit = |t: &Tile| t.suit() == Some(s);
        let tiles: i32 = all.kinds().filter(of_suit).map(|t| all[t] as i32).sum();
        let conn: i32 = view
            .concealed
            .kinds()
            .filter(of_suit)
            .map(|t| connection(&view.concealed, t))
            .sum();
        let seen: i32 = Tile::all_kinds()
            .filter(of_suit)
            .map(|t| visible(view, t))
            .sum();
        (flush_dist[s as usize], -tiles, -conn, seen, s as usize)
    });
    suits
}

/// The flush suit a 13-tile hand plays toward: its best suit when the flush is
/// its leading line, else `None` (plan Task 21's check of the neighbour reading
/// against the neighbour's true line).
pub fn flush_suit(view: &SeatView) -> Option<Suit> {
    let goals = Goals::of(view);
    let flush_dist = [0, 1, 2].map(|s| dist(&goals.flush[s]));
    let suits = suit_order(view, flush_dist);
    let d = goals.dists(&suits);
    let lead = order(d)[0];
    (lead == Line::Flush && d[0] < FAR).then(|| suits[0])
}

/// Tiles of suit `s` in the hand, concealed and melded.
fn suit_tiles(view: &SeatView, s: Suit) -> i32 {
    let mut all = view.concealed;
    for m in &view.melds {
        m.add_to(&mut all);
    }
    all.kinds()
        .filter(|t| t.suit() == Some(s))
        .map(|t| all[t] as i32)
        .sum()
}

/// [`Note::neighbour`] bit: the neighbour rule changed the leading flush suit.
pub const NB_CHANGED: u8 = 1;
/// [`Note::neighbour`] bit: three suits were candidates (three-suit rule).
pub const NB_THREE: u8 = 2;
/// [`Note::neighbour`] bit: the three-suit rule chose another suit than the
/// two-suit rule (tile counts) would have.
pub const NB_DIFFERS: u8 = 4;

/// The flush suits the bot reads for its two neighbours (plan Task 21): 上家
/// (`before`, the seat that plays just before it, whose discards it may chow)
/// and 下家 (`after`, the seat that plays just after it). `None` is unknown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Neighbours {
    pub before: Option<Suit>,
    pub after: Option<Suit>,
}

impl Neighbours {
    /// The public reading of both neighbours of `seat` ([`read_suit`]).
    pub fn of(state: &State, seat: usize) -> Neighbours {
        let river = state.river_entries();
        let read = |s: usize| {
            let discards = river.iter().filter(|e| e.seat == s).map(|e| e.tile);
            read_suit(state.melds(s), discards)
        };
        Neighbours {
            before: read((seat + 3) % 4),
            after: read((seat + 1) % 4),
        }
    }
}

/// A seat's flush suit read from public facts only (plan Task 21): the suit of
/// its open suited sets when they are all of one suit (mixed suits: unknown);
/// with no open suited set, the one suit it has thrown no tile of while it has
/// thrown at least one tile of each of the other two (the owner, 2026-11-21: "If
/// never discarded while others discarded (so thrown least by 1 at minimum)
/// then that is good enough indication"); otherwise unknown. Concealed kongs do
/// not count as open sets.
pub fn read_suit(melds: &[Meld], discards: impl Iterator<Item = Tile>) -> Option<Suit> {
    let mut open = melds
        .iter()
        .filter(|m| !m.concealed)
        .filter_map(|m| m.tile.suit());
    if let Some(first) = open.next() {
        return open.all(|s| s == first).then_some(first);
    }
    let mut by_suit = [0u32; 3];
    for s in discards.filter_map(|t| t.suit()) {
        by_suit[s as usize] += 1;
    }
    let mut none = Suit::ALL.into_iter().filter(|&s| by_suit[s as usize] == 0);
    match (none.next(), none.next()) {
        (Some(s), None) => Some(s),
        _ => None,
    }
}

/// The suits the flush keeps: the two best while a third suit still has tiles in
/// the hand, else the best one.
fn kept_suits(view: &SeatView, order: &[Suit]) -> Vec<Suit> {
    let held = |s: Suit| view.concealed.kinds().any(|t| t.suit() == Some(s));
    let others = Suit::ALL
        .into_iter()
        .filter(|s| !order.iter().take(2).any(|k| k == s))
        .any(held);
    let keep = if others && order.len() >= 2 && held(order[1]) {
        2
    } else {
        1
    };
    order.iter().copied().take(keep).collect()
}

/// Whether `t` fits a flush in `suits`.
fn fits(t: Tile, suits: &[Suit]) -> bool {
    t.suit().is_none_or(|s| suits.contains(&s))
}

fn discard(view: &SeatView, t: Tile) -> SeatView {
    let mut h = view.concealed;
    h.remove(t);
    view.with(h, view.melds.clone())
}

fn faan_dist(view: &SeatView) -> i8 {
    faan_shanten(&view.hand_view(), &view.rules).shanten
}

/// Winning tiles times their points, for a ready hand (unseen copies only).
fn outs(view: &SeatView) -> f64 {
    live_winning_tiles(view, &view.concealed)
        .iter()
        .map(|&(w, faan)| view.unseen[w] as f64 * view.rules.points(faan) as f64)
        .sum()
}

/// Values at one from ready already worked out in one decision, by (concealed
/// hand, unseen tiles). Valid only while the melds and rules stay the same.
pub type Memo = RefCell<HashMap<(TileCounts, TileCounts), f64>>;

/// Stage 3 value of a hand without a 14th tile. `reach` is the distance at which
/// stage 3 starts (1 or 2). At two from ready (only when `reach` is 2) the count
/// goes one step further: every draw that brings the hand to one from ready,
/// weighted by its chance, times the best one-from-ready value after a discard
/// that keeps it there. That reading of "stage 3 from two from ready" is the
/// builder's, not the owner's (the owner said only "2 from ready", 2026-11-16).
/// Every other hand gets [`near_value`] (unchanged from the one-from-ready bot).
pub fn stage3_value(view: &SeatView, reach: i8, memo: &Memo) -> f64 {
    if reach < 2 || faan_dist(view) != 2 {
        return near_value(view);
    }
    let total = view.unseen.total().max(1) as f64;
    let mut value = 0.0;
    for t in Tile::all_kinds() {
        let n = view.unseen[t];
        if n == 0 || view.concealed[t] >= 4 {
            continue;
        }
        let mut drawn = view.clone();
        drawn.concealed.add(t);
        drawn.unseen.remove(t);
        // Prune: only draws that bring the hand to one from ready.
        if faan_dist(&drawn) != 1 {
            continue;
        }
        let best = drawn
            .concealed
            .kinds()
            .filter(|&d| d != t)
            .map(|d| discard(&drawn, d))
            // Prune: only discards that keep it one from ready.
            .filter(|v| faan_dist(v) == 1)
            .map(|v| {
                let key = (v.concealed, v.unseen);
                if let Some(&x) = memo.borrow().get(&key) {
                    return x;
                }
                let x = near_value(&v);
                memo.borrow_mut().insert(key, x);
                x
            })
            .fold(0.0, f64::max);
        value += n as f64 * best / total;
    }
    value
}

/// The 1-step and 2-step count of a hand without a 14th tile.
/// Ready: its outs, plus every other draw that leads to a better ready hand,
/// weighted by the chance of that draw. One from ready: the draws that make it
/// ready, each weighted the same way. Further away: 0.
fn near_value(view: &SeatView) -> f64 {
    let s = faan_dist(view);
    if !(0..=1).contains(&s) {
        return 0.0;
    }
    let base = if s == 0 { outs(view) } else { 0.0 };
    let total = view.unseen.total().max(1) as f64;
    let mut value = base;
    for t in Tile::all_kinds() {
        let n = view.unseen[t];
        if n == 0 || view.concealed[t] >= 4 {
            continue;
        }
        let mut drawn = view.clone();
        drawn.concealed.add(t);
        drawn.unseen.remove(t);
        // Complete (already counted as an out), or not ready after a discard: skip.
        if faan_dist(&drawn) != 0 {
            continue;
        }
        let best = drawn
            .concealed
            .kinds()
            .filter(|&d| d != t)
            .map(|d| discard(&drawn, d))
            .filter(|v| faan_dist(v) == 0)
            .map(|v| outs(&v))
            .fold(0.0, f64::max);
        if best > base {
            value += n as f64 * (best - base) / total;
        }
    }
    value
}

/// What the bot decided and why (for logs and the position checker).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    /// 1, 2 or 3; 0 when no line is feasible (value-bot order).
    pub stage: u8,
    pub line: Option<Line>,
    /// The give-up rule ([`crate::giveup`]) changed the discard: refused the
    /// chosen tile, or kept folding after an earlier refusal.
    pub gave_up: bool,
    /// The neighbour rule (plan Task 21): bit [`NB_CHANGED`] it changed the
    /// leading flush suit, [`NB_THREE`] three suits were candidates,
    /// [`NB_DIFFERS`] the three-suit choice differs from the two-suit rule's.
    pub neighbour: u8,
}

/// One candidate discard's figures in `stage`'s ranking
/// ([`StageBot::discard_figures`], plan Task 26).
#[derive(Clone, Copy, Debug)]
pub struct DiscardFigures {
    pub tile: Tile,
    /// Faan-aware distance from ready after the throw (0 = ready).
    pub distance_after: i8,
    /// Tile acceptance after the throw, for the tiles at the best distance.
    pub acceptance: Option<i32>,
    /// Faan of the nearest target hand after the throw.
    pub target_faan: i32,
    /// How many tiles of the hand are near this tile (higher: less isolated).
    pub connectedness: i32,
    /// The stage 3 count, for the tiles within the start distance of stage 3.
    pub stage3_value: Option<f64>,
}

/// The three-stage bot. The number is the version of the stage 1 pung rule for a
/// suited tile while the half flush leads:
/// 1 = a pair with no tile of the hand within two steps (my first reading);
/// 2 = an edge pair (the owner's correction, 2026-11-16);
/// 3 = an edge pair, or a tile of the flush suit when the hand holds three pairs or
///     triplets of flush-suit tiles and honours (the owner, 2026-11-16: "there should be 3
///     pair/trip ready for the half-suit"). The claimed pair counts as one of the three
///     (my reading).
///
/// `ready` is the faan distance at which stage 3 starts: 1 = one from ready (the
/// first build; default), 2 = two from ready (the owner, 2026-11-16: "I mean 2 from
/// ready, not 2 from winning"; the scoring there is the builder's reading, see
/// [`stage3_value`]).
///
/// `gate` decides whether a hand within `ready` may enter stage 3 while the flush
/// leads and the hand still holds a tile outside the kept suits (the `off` check
/// of stage 2):
/// 0 = it may (the first build, measured at +2.54 against three value bots; bot
///     `stage-gate0`);
/// 1 = it may not, even when ready: it plays stage 1 (the owner, 2026-11-16: "make
///     phase 3 the extra requirement that is found in phase 2 as well, no
///     irrelevant tile for top priority route"; and "use strict version as
///     default": the default, set by [`StageBot::new`]);
/// 2 = like 1, but a ready hand stays in stage 3 (the watch session's variant, for
///     comparison; not the owner's words).
///
/// Leads other than the flush have no outside tile, so stage 3 starts there as
/// with gate 0 (the watch session's reading).
///
/// `giveup` switches on the give-up rule for a ready hand ([`crate::giveup`],
/// plan Task 11): `None` (the default) plays exactly as before; `Some(scale)`
/// uses the measured figures with the push side's value times `scale`
/// (`stage-fold` 1, `stage-fold-half` 0.5, `stage-fold-double` 2).
///
/// `pushfold` switches on the learned push-or-fold choice for a ready hand
/// ([`crate::pushfold`], plan Task 12; bot `stage-fold-learned`): off by
/// default. With both switches on, `giveup` decides.
///
/// `exact` gives the learned choice Task 13's exact danger figure where it is 0
/// or 1 ([`crate::pushfold::Risk`], plan Task 14; bot `stage-fold-learned-exact`,
/// its own fitted model): off by default; nothing without `pushfold`.
///
/// `reading` names the belief model the give-up rule, the learned choice and the
/// defence read their danger from (plan Task 20, spec option `belief=`; set as
/// the thread's reading by [`crate::danger::with_reading`] during a decision):
/// 0 (the default) is the fitted tables, as before; else the id the model got
/// from [`crate::danger::register_reading`], so the bot stays `Copy`
/// ([`StageBot::reading_model`]).
///
/// `defence` switches on the defence bot ([`crate::defence`], plan Task 20, bot
/// `stage-ev:belief=...`): in stage 3 and in stage 0 the discard with the best
/// expected points read from `reading` (a Task 19 file). Off by default; nothing
/// without `reading`.
///
/// `neighbour` switches on the flush suit chosen by the neighbours' suits
/// (plan Task 21; the owner, 2026-11-21: "if top two choices were close (within 1
/// tiles), then always choose: 1. The one that is different from your 上家 2.
/// The one that is the same as your 下家"; "Prefer 1 over 2, and choose both if
/// possible"): 0 = off (the default); 1 = close means flush distances at most 1
/// apart (bot `stage-neighbour`); 2 = close means tile counts at most 1 apart
/// (bot `stage-neighbour-tiles`; the owner's rule, 2026-11-21); 3 = every suit
/// within 1 tile of the suit with most tiles is a candidate (bot
/// `stage-neighbour-three`); 4 = rule 2 alone, close by tile count as in 2,
/// 上家's suit plays no part (bot `stage-neighbour-next`, plan Task 22). Stage 1
/// of a leading flush only; see [`StageBot::neighbour_order`].
///
/// `safe` switches on the false-alarm test bot of plan Task 24 (bot
/// `stage-safe:t=1,belief=...` or `t=5`): for a hand that is not ready (one or
/// more from ready after its best discard), when the reading's deal-in chance
/// of `stage`'s pick, `1 - prod_o (1 - dealin_o)`, is above the threshold that
/// flags 1 % (`safe` = 1) or 5 % (`safe` = 5) of safe picks
/// ([`safe_threshold`]), it throws `stage`'s pick among the tiles read below
/// the threshold; no such tile, no change. 0 (the default) is off; nothing
/// without `reading`.
///
/// `early` switches on the early-game fixes of plan Task 30 (the owner,
/// 2026-11-23, on deal 99000316: "The early game algorithm needs fixing"), a
/// bit each, 0 (the default) plays exactly as before. They act only in stage 1,
/// among the throws tied on the leading line's distance, faan and helpers:
/// [`EARLY_SUIT`] a suited tile outside the best flush suit goes before a tile
/// of that suit or an honour (the owner: "it's a tiebreaker for all pungs but not
/// for half flush"; bot `stage-early-suit`); [`EARLY_FAR`] a far line counts
/// for nothing in the other lines' distances: a line counts only within 1 tile
/// of the leading line, each line read with its handicap (thirteen orphans
/// [`ORPHANS_HANDICAP`] tiles further, all chows its lead further; bot
/// `stage-early-far`); [`EARLY_VALUE`] an honour that scores a faan as a pung
/// goes after the other tied throws (found in the builder's 40-deal scan; bot
/// `stage-early-value`). All three: `stage-early`; A and B: `stage-early-ab`.
#[derive(Clone, Copy, Debug)]
pub struct StageBot {
    pub pung: u8,
    pub ready: i8,
    pub gate: u8,
    pub giveup: Option<f64>,
    pub pushfold: bool,
    pub exact: bool,
    pub reading: u16,
    pub defence: bool,
    pub neighbour: u8,
    pub safe: u8,
    pub early: u8,
}

/// [`StageBot::early`] bit: among tied stage 1 throws, a suited tile outside
/// the best flush suit goes first (plan Task 30).
pub const EARLY_SUIT: u8 = 1;
/// [`StageBot::early`] bit: a far line does not count in the other lines'
/// distances of the stage 1 order (plan Task 30).
pub const EARLY_FAR: u8 = 2;
/// [`StageBot::early`] bit: among tied stage 1 throws, an honour that scores a
/// faan as a pung (a dragon, the seat's or the round's wind) goes last (plan
/// Task 30, found in the 40-deal scan).
pub const EARLY_VALUE: u8 = 4;
/// Tiles thirteen orphans reads further than its distance under [`EARLY_FAR`]
/// (it needs thirteen given kinds and may claim only its last tile; the
/// builder's figure).
pub const ORPHANS_HANDICAP: i8 = 2;

/// Plan Task 24: the reading's deal-in chance above which `stage-safe:t=<pct>`
/// refuses `stage`'s pick, the threshold that flags `pct` % of the safe picks of
/// a hand that is not ready (`models/belief-order.mjnn`, Task 23's reading check
/// on 40,000 deals, seed 23: `runs/defence-ceiling/reading-40000-seed23.txt`,
/// range `notready`). `None` for any other `pct`.
pub fn safe_threshold(pct: u8) -> Option<f64> {
    match pct {
        1 => Some(0.1347),
        5 => Some(0.0220),
        _ => None,
    }
}

/// The reading's chance that throwing kind `i` deals in to any opponent:
/// `1 - prod_o (1 - dealin_o[i])` (plan Task 23's figure).
pub fn read_dealin(b: &crate::belief::BeliefOutput, i: usize) -> f64 {
    1.0 - b
        .opponents
        .iter()
        .map(|o| 1.0 - o.dealin[i])
        .product::<f64>()
}

impl Default for StageBot {
    fn default() -> StageBot {
        StageBot::new(3, 1)
    }
}

impl StageBot {
    /// A bot with the strict stage 3 gate (gate 1).
    pub const fn new(pung: u8, ready: i8) -> StageBot {
        StageBot {
            pung,
            ready,
            gate: 1,
            giveup: None,
            pushfold: false,
            exact: false,
            reading: 0,
            defence: false,
            neighbour: 0,
            safe: 0,
            early: 0,
        }
    }

    /// The same bot with another stage 3 gate (0, 1 or 2).
    pub const fn with_gate(self, gate: u8) -> StageBot {
        StageBot { gate, ..self }
    }

    /// The same bot with the give-up rule (`Some(scale)`) or without (`None`).
    pub const fn with_giveup(self, giveup: Option<f64>) -> StageBot {
        StageBot { giveup, ..self }
    }

    /// The same bot with the learned push-or-fold choice on or off.
    pub const fn with_pushfold(self, pushfold: bool) -> StageBot {
        StageBot { pushfold, ..self }
    }

    /// The same bot with the exact danger layer of the learned choice on or off.
    pub const fn with_exact(self, exact: bool) -> StageBot {
        StageBot { exact, ..self }
    }

    /// The same bot reading its danger from `model` (`None`: the fitted tables).
    pub fn with_reading(self, model: Option<Arc<BeliefModel>>) -> StageBot {
        let reading = model.map_or(0, danger::register_reading);
        StageBot { reading, ..self }
    }

    /// The belief model this bot reads its danger from (`None`: the tables).
    pub fn reading_model(&self) -> Option<Arc<BeliefModel>> {
        danger::registered_reading(self.reading)
    }

    /// The same bot with the defence ([`crate::defence`]) on or off.
    pub const fn with_defence(self, defence: bool) -> StageBot {
        StageBot { defence, ..self }
    }

    /// The same bot with the neighbour rule for the flush suit (0 off, 1 close by
    /// flush distance, 2 close by tile count, 3 three suits, 4 rule 2 alone).
    pub const fn with_neighbour(self, neighbour: u8) -> StageBot {
        StageBot { neighbour, ..self }
    }

    /// The same bot with the early-game fixes of plan Task 30 (bits
    /// [`EARLY_SUIT`], [`EARLY_FAR`], [`EARLY_VALUE`]; 0 off).
    pub const fn with_early(self, early: u8) -> StageBot {
        StageBot { early, ..self }
    }

    /// The same bot with the false-alarm test switch (plan Task 24): 0 off, 1 or
    /// 5 the share of safe picks flagged.
    pub const fn with_safe(self, safe: u8) -> StageBot {
        StageBot { safe, ..self }
    }

    /// Plan Task 24, `stage-safe`: the tile to throw instead of `tile`, when the
    /// reading flags it and the hand is not ready. The re-pick draws its
    /// tie-breaks from its own generator (seeded by the position), so the main
    /// stream stays in step with plain `stage`.
    pub fn safe_pick(
        &self,
        state: &State,
        view: &SeatView,
        candidates: &[Tile],
        tile: Tile,
        model: &BeliefModel,
    ) -> Option<Tile> {
        let thr = safe_threshold(self.safe)?;
        if rank_discards(view, candidates, Metric::Faan)[0].1 .0 < 1 {
            return None;
        }
        let b = model.run_for(state, view.seat);
        if read_dealin(&b, tile.index() as usize) <= thr {
            return None;
        }
        let below: Vec<Tile> = candidates
            .iter()
            .copied()
            .filter(|&t| t != tile && read_dealin(&b, t.index() as usize) < thr)
            .collect();
        if below.is_empty() {
            return None;
        }
        let key = (state.wall_remaining() * 4 + view.seat) * 64 + tile.index() as usize;
        let mut own = rand_chacha::ChaCha8Rng::seed_from_u64(key as u64);
        Some(self.pick_discard(view, &below, &mut own).0)
    }

    /// Plan Task 26 (log only): the figures `stage` ranks the discards of a
    /// 14-tile view by, best first: for each candidate the tile, the distance from
    /// ready after throwing it (faan-aware), the acceptance count (counted only
    /// for the tiles tied at the best distance, else `None`), the target's faan,
    /// the connectedness of the tile in the hand, and the stage 3 value (only for
    /// the tiles within `ready` of ready, else `None`).
    pub fn discard_figures(&self, view: &SeatView, candidates: &[Tile]) -> Vec<DiscardFigures> {
        let ranked = rank_discards(view, candidates, Metric::Faan);
        let best = ranked[0].1 .0;
        let memo = Memo::default();
        ranked
            .iter()
            .map(|&(tile, k)| DiscardFigures {
                tile,
                distance_after: k.0,
                acceptance: (k.0 == best).then_some(-k.1),
                target_faan: -k.2,
                connectedness: k.3,
                stage3_value: (k.0 <= self.ready)
                    .then(|| stage3_value(&discard(view, tile), self.ready, &memo)),
            })
            .collect()
    }

    /// Plan Task 21: reorders the flush suits by the neighbours' suits among the
    /// close candidates, all of which must still have tiles in the concealed
    /// hand. Modes 1 and 2: the two best suits `suits[0..2]`, close when their
    /// flush distances (1) or tile counts (2) are at most 1 apart; a suit that
    /// is not 上家's and is 下家's beats one that is neither; when the two rules
    /// point to different suits, rule 1 (not 上家's) wins. Mode 4 (plan Task
    /// 22): close as in mode 2, and only rule 2 counts: 下家's suit beats the
    /// other, 上家's suit plays no part. Mode 3 (the owner,
    /// 2026-11-21: "The new stage 1 rules could also be split between 3
    /// flushes"; "Second and third are to be considered when only 1 less tile
    /// than the flush with most tiles"): every suit whose tile count is at most
    /// 1 below the most is a candidate; 上家's suit is dropped, then 下家's is
    /// preferred among the rest; the chosen suit moves to the front, the others
    /// keep their order. An unknown neighbour settles nothing. Returns the
    /// flags of [`Note::neighbour`]. The caller calls this only in stage 1 of a
    /// leading flush.
    fn neighbour_order(
        &self,
        view: &SeatView,
        suits: &mut [Suit],
        flush_dist: [i8; 3],
        nb: Neighbours,
    ) -> u8 {
        if self.neighbour == 0 || suits.len() < 2 {
            return 0;
        }
        let held = |s: Suit| view.concealed.kinds().any(|t| t.suit() == Some(s));
        // The two-suit rule (modes 1 and 2): the suit it puts first, if it acts.
        let two = |mode: u8| -> Option<Suit> {
            let (a, b) = (suits[0], suits[1]);
            if !held(a) || !held(b) {
                return None;
            }
            let close = match mode {
                1 => (flush_dist[a as usize] - flush_dist[b as usize]).abs() <= 1,
                _ => (suit_tiles(view, a) - suit_tiles(view, b)).abs() <= 1,
            };
            if !close {
                return None;
            }
            // (is 上家's, is not 下家's): lower is better, rule 1 first; mode 4
            // reads rule 2 alone.
            let key = |s: Suit| {
                (
                    mode != 4 && nb.before == Some(s),
                    nb.after.is_some_and(|d| d != s),
                )
            };
            Some(if key(b) < key(a) { b } else { a })
        };
        let (pick, three, differs) = if self.neighbour == 3 {
            let most = suits
                .iter()
                .map(|&s| suit_tiles(view, s))
                .max()
                .unwrap_or(0);
            let cands: Vec<Suit> = suits
                .iter()
                .copied()
                .filter(|&s| held(s) && suit_tiles(view, s) + 1 >= most)
                .collect();
            if cands.len() < 2 {
                return 0;
            }
            let rest: Vec<Suit> = cands
                .iter()
                .copied()
                .filter(|&s| nb.before != Some(s))
                .collect();
            let pick = rest
                .iter()
                .copied()
                .find(|&s| nb.after == Some(s))
                .unwrap_or(rest[0]);
            let differs = two(2).unwrap_or(suits[0]) != pick;
            (pick, cands.len() == 3, differs)
        } else {
            match two(self.neighbour) {
                Some(pick) => (pick, false, false),
                None => return 0,
            }
        };
        let mut flags = 0;
        if three {
            flags |= NB_THREE;
        }
        if differs {
            flags |= NB_DIFFERS;
        }
        if pick != suits[0] {
            let i = suits.iter().position(|&s| s == pick).expect("a candidate");
            suits[..=i].rotate_right(1);
            flags |= NB_CHANGED;
        }
        flags
    }

    /// Whether the gate lets a hand with an outside tile into stage 3 anyway:
    /// always with gate 0, when ready (`dist` 0) with gate 2, never with gate 1.
    fn gate_open(&self, dist: i8) -> bool {
        match self.gate {
            0 => true,
            2 => dist == 0,
            _ => false,
        }
    }

    /// The discard from a 14-tile view among `candidates`.
    pub fn pick_discard<R: Rng + ?Sized>(
        &self,
        view: &SeatView,
        candidates: &[Tile],
        rng: &mut R,
    ) -> (Tile, Note) {
        self.pick_discard_with(view, candidates, rng, Neighbours::default())
    }

    /// [`StageBot::pick_discard`] with the neighbours' suits read (used only
    /// when the neighbour rule is on).
    pub fn pick_discard_with<R: Rng + ?Sized>(
        &self,
        view: &SeatView,
        candidates: &[Tile],
        rng: &mut R,
        nb: Neighbours,
    ) -> (Tile, Note) {
        let ranked = rank_discards(view, candidates, Metric::Faan);
        // Stage 3: within `ready` steps of ready after the best discard (and,
        // with a gate, no tile outside the flush; checked below).
        let near = ranked[0].1 .0 <= self.ready;
        if near && self.gate == 0 {
            return self.stage3_discard(view, &ranked);
        }
        let after: Vec<(Tile, SeatView, Goals)> = candidates
            .iter()
            .map(|&t| {
                let v = discard(view, t);
                let g = Goals::of(&v);
                (t, v, g)
            })
            .collect();
        // The 14-tile hand's distance on a line is its best over the discards.
        let mut flush_dist = [FAR; 3];
        for (_, _, g) in &after {
            for (best, list) in flush_dist.iter_mut().zip(&g.flush) {
                *best = (*best).min(dist(list));
            }
        }
        let mut suits = suit_order(view, flush_dist);
        let best_of = |line: Line| {
            after
                .iter()
                .map(|(_, _, g)| g.dists(&suits)[line as usize])
                .min()
                .unwrap_or(FAR)
        };
        let line_d = LINES.map(best_of);
        let lines = order(line_d);
        let lead = lines[0];
        let feasible = best_of(lead) < FAR;
        let kept_off = |suits: &[Suit]| {
            let kept = if lead == Line::Flush {
                kept_suits(view, suits)
            } else {
                suits.to_vec()
            };
            let off: Vec<Tile> = candidates
                .iter()
                .copied()
                .filter(|&t| feasible && lead == Line::Flush && !fits(t, &kept))
                .collect();
            (kept, off)
        };
        let (mut kept, mut off) = kept_off(&suits);
        if near && (off.is_empty() || self.gate_open(ranked[0].1 .0)) {
            return self.stage3_discard(view, &ranked);
        }
        if !feasible {
            // No line is feasible: play like the value bot.
            let note = Note {
                stage: 0,
                line: None,
                gave_up: false,
                neighbour: 0,
            };
            return (ranked[0].0, note);
        }
        // Stage 1 of a leading flush: the neighbour rule may swap the two best
        // suits (both stay held, so the hand stays in stage 1).
        let flags = if lead == Line::Flush && !off.is_empty() {
            self.neighbour_order(view, &mut suits, flush_dist, nb)
        } else {
            0
        };
        if flags & NB_CHANGED != 0 {
            (kept, off) = kept_off(&suits);
        }
        let (tile, note) = self.line_discard(
            view, &after, &suits, &lines, line_d, &kept, &off, candidates, rng,
        );
        let note = Note {
            neighbour: flags,
            ..note
        };
        (tile, note)
    }

    /// Stage 3 discard: the best 1-step and 2-step count among the discards
    /// within `ready` (`ranked` from [`rank_discards`], best first).
    fn stage3_discard(&self, view: &SeatView, ranked: &[(Tile, RankKey)]) -> (Tile, Note) {
        let memo = Memo::default();
        let best = ranked
            .iter()
            .enumerate()
            .filter(|(_, (_, k))| k.0 <= self.ready)
            .map(|(i, &(t, _))| {
                (
                    stage3_value(&discard(view, t), self.ready, &memo),
                    Reverse(i),
                    t,
                )
            })
            .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .expect("a candidate");
        let note = Note {
            stage: 3,
            line: None,
            gave_up: false,
            neighbour: 0,
        };
        (best.2, note)
    }

    /// Stage 1 or 2 discard on the leading line `lines[0]`.
    #[allow(clippy::too_many_arguments)]
    fn line_discard<R: Rng + ?Sized>(
        &self,
        view: &SeatView,
        after: &[(Tile, SeatView, Goals)],
        suits: &[Suit],
        lines: &[Line; 4],
        line_d: [i8; 4],
        kept: &[Suit],
        off: &[Tile],
        candidates: &[Tile],
        rng: &mut R,
    ) -> (Tile, Note) {
        let lead = lines[0];
        // Stage 1: tiles outside the flush go first. Every other line holds
        // spare tiles until it is ready, so it stays in stage 1.
        let stage1 = lead != Line::Flush || !off.is_empty();
        let pool = if off.is_empty() { candidates } else { off };
        // Plan Task 30, `EARLY_FAR`: the other lines that count, each read with
        // its handicap; a line further than 1 tile past the lead counts as 0.
        let handicap = |l: Line| match l {
            Line::Orphans => ORPHANS_HANDICAP,
            Line::Chows => chows_lead(),
            _ => 0,
        };
        let counts = |l: Line| {
            self.early & EARLY_FAR == 0
                || line_d[l as usize].saturating_add(handicap(l))
                    <= line_d[lead as usize]
                        .saturating_add(handicap(lead))
                        .saturating_add(1)
        };
        // Plan Task 30, `EARLY_SUIT`: 1 for a tile of the best flush suit or an
        // honour, 0 for a suited tile outside it (thrown first).
        let best_suit = suits.first().copied();
        let in_suit = |t: Tile| {
            let on = self.early & EARLY_SUIT != 0 && stage1 && best_suit.is_some();
            i32::from(on && t.suit().is_none_or(|s| Some(s) == best_suit))
        };
        // Plan Task 30, `EARLY_VALUE`: 1 for an honour that scores a faan as a
        // pung (a dragon, the seat's wind, the round's wind), thrown last.
        let value = |t: Tile| {
            let on = self.early & EARLY_VALUE != 0 && stage1;
            let scores = t.is_honour()
                && (!t.is_wind()
                    || t == Tile::wind(view.seat)
                    || t == Tile::wind(view.rules.prevailing_wind));
            i32::from(on && scores)
        };
        // (distance, -faan, -helpers, in best suit, value honour, other lines'
        // distances, connection, -visible, random): lowest wins.
        type Key = (i8, i32, i32, (i32, i32), [i8; 3], i32, i32, u32);
        let mut keyed: Vec<(Tile, Key)> = after
            .iter()
            .filter(|(t, _, _)| pool.contains(t))
            .map(|(t, _, g)| {
                let targets = g.list(lead, kept);
                let faan = targets.first().map_or(0, |x| x.faan as i32);
                let all = g.dists(suits);
                let mut others = [0i8; 3];
                if stage1 {
                    for (o, l) in others.iter_mut().zip(&lines[1..]) {
                        if counts(*l) {
                            *o = all[*l as usize];
                        }
                    }
                }
                let key = (
                    dist(&targets),
                    -faan,
                    0,
                    (in_suit(*t), value(*t)),
                    others,
                    connection(&view.concealed, *t),
                    -visible(view, *t),
                    rng.gen::<u32>(),
                );
                (*t, key)
            })
            .collect();
        // Helping tiles only for the discards tied on distance and faan.
        let top = keyed.iter().map(|k| (k.1 .0, k.1 .1)).min().expect("pool");
        for (t, key) in keyed.iter_mut().filter(|k| (k.1 .0, k.1 .1) == top) {
            let (_, v, g) = after.iter().find(|a| a.0 == *t).expect("candidate");
            let helpers = g
                .list(lead, kept)
                .iter()
                .map(|x| helpers_of(&v.hand_view(), route_of(lead), x).0)
                .fold(0f32, f32::max);
            key.2 = -(helpers * 100.0) as i32;
        }
        keyed.sort_by_key(|a| a.1);
        let note = Note {
            stage: if stage1 { 1 } else { 2 },
            line: Some(lead),
            gave_up: false,
            neighbour: 0,
        };
        (keyed[0].0, note)
    }

    /// The answer to a discard `tile` from seat `from` (a 13-tile view), among
    /// `legal`. A legal win is taken before this is called.
    pub fn claim(&self, view: &SeatView, tile: Tile, from: usize, legal: &[Action]) -> Action {
        self.claim_with(view, tile, from, legal, Neighbours::default())
            .0
    }

    /// [`StageBot::claim`] with the neighbours' suits read; also the neighbour
    /// rule's flags for this answer ([`Note::neighbour`]).
    pub fn claim_with(
        &self,
        view: &SeatView,
        tile: Tile,
        from: usize,
        legal: &[Action],
        nb: Neighbours,
    ) -> (Action, u8) {
        let melds = |a: &&Action| matches!(a, Action::Pung | Action::ClaimKong | Action::Chow(_));
        // The best of `f` over the discards of a 14-tile view.
        let best_discard = |v: &SeatView, f: &dyn Fn(&SeatView) -> f64| {
            v.concealed
                .kinds()
                .map(|d| f(&discard(v, d)))
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let goals = Goals::of(view);
        let flush_dist = [0, 1, 2].map(|s| dist(&goals.flush[s]));
        let mut suits = suit_order(view, flush_dist);
        let d = goals.dists(&suits);
        let lead = order(d)[0];
        let feasible = d[lead as usize] < FAR;
        let mut kept = if feasible && lead == Line::Flush {
            kept_suits(view, &suits)
        } else {
            Vec::new()
        };
        // A tile outside the leading flush (the stage 2 check below).
        let outside =
            feasible && lead == Line::Flush && !view.concealed.kinds().all(|t| fits(t, &kept));
        // Stage 3: claim when the 1-step and 2-step count is higher afterwards.
        let now = faan_dist(view);
        if now <= self.ready && (!outside || self.gate_open(now)) {
            let mut best = (
                stage3_value(view, self.ready, &Memo::default()),
                Action::Pass,
            );
            for &a in legal.iter().filter(melds) {
                let Some(after) = after_claim(view, a, tile, from) else {
                    continue;
                };
                // One memo per claim: the melds differ between claims.
                let memo = Memo::default();
                let worth = if a == Action::ClaimKong {
                    stage3_value(&after, self.ready, &memo)
                } else {
                    best_discard(&after, &|v| stage3_value(v, self.ready, &memo))
                };
                if worth > best.0 {
                    best = (worth, a);
                }
            }
            return (best.1, 0);
        }
        if !feasible {
            return (Action::Pass, 0);
        }
        // Stage 1 of a leading flush: the neighbour rule may swap the two best
        // suits (both stay held, so the hand stays in stage 1).
        let flags = if lead == Line::Flush && outside {
            self.neighbour_order(view, &mut suits, flush_dist, nb)
        } else {
            0
        };
        if flags & NB_CHANGED != 0 {
            kept = kept_suits(view, &suits);
        }
        let pung = legal.contains(&Action::Pung);
        let action = match lead {
            // A meld ends both of these lines.
            Line::Chows | Line::Orphans => Action::Pass,
            Line::Pungs if pung => Action::Pung,
            Line::Pungs => Action::Pass,
            Line::Flush => 'flush: {
                let main = suits[0];
                // Minus the flush distance in the main suit (higher is better).
                let closeness = |v: &SeatView| -(dist(&Goals::of(v).flush[main as usize]) as f64);
                let now = closeness(view);
                if !outside {
                    // Stage 2: claim when the flush is closer afterwards.
                    let mut best = (now, Action::Pass);
                    for &a in legal.iter().filter(melds) {
                        let Some(after) = after_claim(view, a, tile, from) else {
                            continue;
                        };
                        let then = if a == Action::ClaimKong {
                            closeness(&after)
                        } else {
                            best_discard(&after, &closeness)
                        };
                        let kong_over_pung =
                            then == best.0 && a == Action::ClaimKong && best.1 == Action::Pung;
                        if then > best.0 || kong_over_pung {
                            best = (then, a);
                        }
                    }
                    break 'flush best.1;
                }
                // Stage 1.
                let hand = &view.concealed;
                let lone = match self.pung {
                    1 => lone_v1(hand, tile),
                    _ => edge_pair(hand, tile),
                };
                let three =
                    self.pung >= 3 && tile.suit() == Some(main) && flush_groups(hand, main) >= 3;
                if pung && (tile.is_honour() || fits(tile, &kept) && lone || three) {
                    break 'flush Action::Pung;
                }
                if tile.suit() != Some(main) {
                    break 'flush Action::Pass;
                }
                let mut all = view.concealed;
                for m in &view.melds {
                    m.add_to(&mut all);
                }
                let count: u32 = all
                    .kinds()
                    .filter(|t| t.suit() == Some(main) || t.is_honour() && all[*t] >= 2)
                    .map(|t| all[t] as u32)
                    .sum();
                if count < CHOW_COUNT {
                    break 'flush Action::Pass;
                }
                let mut best = (now, Action::Pass);
                for &a in legal.iter().filter(|a| matches!(a, Action::Chow(_))) {
                    if let Some(after) = after_claim(view, a, tile, from) {
                        let then = best_discard(&after, &closeness);
                        if then > best.0 {
                            best = (then, a);
                        }
                    }
                }
                best.1
            }
        };
        (action, flags)
    }

    /// The answer in a claim window (a legal win first), and the neighbour
    /// rule's flags for it ([`Note::neighbour`]).
    pub fn claim_traced(&self, state: &State, legal: &[Action]) -> (Action, u8) {
        if let Some(&w) = legal
            .iter()
            .find(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
        {
            return (w, 0);
        }
        let Some((tile, from)) = state.claim_tile() else {
            return (Action::Pass, 0);
        };
        let view = SeatView::of_current(state);
        self.claim_with(&view, tile, from, legal, self.neighbours(state, view.seat))
    }

    /// The neighbours' suits when the neighbour rule is on (else unread).
    fn neighbours(&self, state: &State, seat: usize) -> Neighbours {
        if self.neighbour == 0 {
            Neighbours::default()
        } else {
            Neighbours::of(state, seat)
        }
    }

    /// The give-up rule ([`crate::giveup`], `scale` = `Some`) or the learned
    /// push-or-fold choice ([`crate::pushfold`], `scale` = `None`) on the discard
    /// `tile` picked in `note`'s stage: the tile to throw instead, or `None` to
    /// keep `tile`. Both share Task 11's fold memory.
    fn give_up(
        &self,
        state: &State,
        view: &SeatView,
        candidates: &[Tile],
        tile: Tile,
        note: Note,
        scale: Option<f64>,
    ) -> Option<Tile> {
        let seat = view.seat;
        if note.stage == 3 {
            // (the tile to throw, whether the rule refused `tile`), when it applies.
            let verdict = match scale {
                Some(scale) => {
                    let fig = giveup::measured();
                    giveup::judge(state, view, candidates, tile, &fig, scale)
                        .map(|v| (v.tile, v.gave_up))
                }
                None => pushfold::judge(state, view, candidates, tile, self.exact)
                    .map(|v| (v.tile, v.gave_up)),
            };
            if let Some((t, gave_up)) = verdict {
                if gave_up {
                    giveup::remember(state, seat, true);
                    return Some(t);
                }
                if giveup::folded(state, seat) {
                    giveup::remember(state, seat, false);
                }
                return None;
            }
        }
        // Not ready after the pick: a hand that gave up keeps folding (under the
        // learned choice's figures when that is the rule in force).
        giveup::folded(state, seat).then(|| {
            if scale.is_none() && self.exact {
                pushfold::fold_tile(state, seat, candidates, true)
            } else {
                giveup::fold_tile(state, seat, candidates)
            }
        })
    }

    /// The action and the stage it came from.
    pub fn decide<R: Rng + ?Sized>(
        &self,
        state: &State,
        legal: &[Action],
        rng: &mut R,
    ) -> (Action, Option<Note>) {
        match self.reading_model() {
            Some(m) => danger::with_reading(Some(m), || self.decide_on_reading(state, legal, rng)),
            None => self.decide_on_reading(state, legal, rng),
        }
    }

    /// [`StageBot::decide`] once the reading is in force.
    fn decide_on_reading<R: Rng + ?Sized>(
        &self,
        state: &State,
        legal: &[Action],
        rng: &mut R,
    ) -> (Action, Option<Note>) {
        if let Some(&w) = legal
            .iter()
            .find(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
        {
            return (w, None);
        }
        if state.in_claim() || state.in_rob() {
            return (self.claim_traced(state, legal).0, None);
        }
        let view = SeatView::of_current(state);
        let candidates: Vec<Tile> = legal
            .iter()
            .filter_map(|a| match a {
                Action::Discard(t) => Some(*t),
                _ => None,
            })
            .collect();
        let nb = self.neighbours(state, view.seat);
        let (tile, note) = self.pick_discard_with(&view, &candidates, rng, nb);
        if self.defence && (note.stage == 3 || note.stage == 0) {
            if let Some(m) = danger::reading() {
                if let Some(t) = defence::choose(state, &view, &candidates, tile, &m) {
                    if t != tile {
                        let note = Note {
                            gave_up: true,
                            ..note
                        };
                        return (Action::Discard(t), Some(note));
                    }
                }
            }
        }
        if self.safe > 0 {
            if let Some(m) = danger::reading() {
                if let Some(t) = self.safe_pick(state, &view, &candidates, tile, &m) {
                    let note = Note {
                        gave_up: true,
                        ..note
                    };
                    return (Action::Discard(t), Some(note));
                }
            }
        }
        if self.giveup.is_some() || self.pushfold {
            if let Some(t) = self.give_up(state, &view, &candidates, tile, note, self.giveup) {
                let note = Note {
                    gave_up: true,
                    ..note
                };
                return (Action::Discard(t), Some(note));
            }
        }
        // Kongs: never in stage 1; later, when the hand is no further from a win
        // afterwards (the value bot's rule).
        if note.stage >= 2 {
            let now = faan_dist(&discard(&view, tile));
            for &a in legal {
                let kong = matches!(a, Action::ConcealedKong(_) | Action::AddedKong(_));
                if kong && after_own_kong(&view, a).is_some_and(|v| faan_dist(&v) <= now) {
                    return (a, Some(note));
                }
            }
        }
        (Action::Discard(tile), Some(note))
    }
}

impl Policy<State> for StageBot {
    fn choose<R: Rng + ?Sized>(&self, state: &State, legal: &[Action], rng: &mut R) -> Action {
        self.decide(state, legal, rng).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahjong_hk::RuleSet;
    use mahjong_tiles::parse_tiles;
    use rand::SeedableRng;

    fn view(hand: &str) -> SeatView {
        let concealed = TileCounts::from_tiles(&parse_tiles(hand).unwrap());
        let mut unseen = TileCounts::full_set();
        for t in concealed.tiles() {
            unseen.remove(t);
        }
        SeatView {
            seat: 1,
            concealed,
            melds: Vec::new(),
            bonus: 0,
            unseen,
            rules: RuleSet {
                flowers: false,
                ..RuleSet::default()
            },
            river: Vec::new(),
        }
    }

    fn t(s: &str) -> Tile {
        parse_tiles(s).unwrap()[0]
    }

    fn pick(hand: &str) -> (Tile, Note) {
        let v = view(hand);
        let c: Vec<Tile> = v.concealed.kinds().collect();
        StageBot::default().with_gate(0).pick_discard(
            &v,
            &c,
            &mut rand::rngs::StdRng::seed_from_u64(1),
        )
    }

    #[test]
    fn all_chows_needs_a_four_tile_lead() {
        assert_eq!(order([5, 5, 9, 2])[0], Line::Flush);
        assert_eq!(order([5, 5, 9, 1])[0], Line::Chows);
        assert_eq!(order([5, 4, 9, 1])[0], Line::Pungs);
        assert_eq!(order([FAR, FAR, FAR, 6])[0], Line::Chows);
    }

    #[test]
    fn flush_throws_the_third_suit_and_keeps_honours() {
        // The owner's hand (2026-11-16): 8p goes before West.
        let (tile, note) = pick("678m8p12366sWNWhWhG");
        assert_eq!(note.line, Some(Line::Flush));
        assert_eq!(note.stage, 1);
        assert_eq!(tile, t("8p"));
    }

    #[test]
    fn pairs_lead_to_all_pungs() {
        let (tile, note) = pick("22m55p77s999s3m6pEW1s");
        assert_eq!(note.line, Some(Line::Pungs));
        assert!(!["2m", "5p", "7s", "9s"].contains(&tile.to_string().as_str()));
    }

    #[test]
    fn stage_one_claims_follow_the_rules() {
        // Bamboos lead; 22s stands alone, 778s is a chow shape.
        let v = view("22s7789sEEN2m5m9m3p");
        assert_eq!(v.concealed.total(), 13);
        let pung = [Action::Pass, Action::Pung];
        // 77s is no edge pair (version 2 passes); 22s, 77s and EE are three pairs (version 3 claims).
        assert_eq!(
            StageBot::new(2, 1)
                .with_gate(0)
                .claim(&v, t("7s"), 0, &pung),
            Action::Pass
        );
        assert_eq!(
            StageBot::new(3, 1)
                .with_gate(0)
                .claim(&v, t("7s"), 0, &pung),
            Action::Pung
        );
        assert_eq!(
            StageBot::default()
                .with_gate(0)
                .claim(&v, t("2s"), 0, &pung),
            Action::Pung
        );
        assert_eq!(
            StageBot::default().with_gate(0).claim(&v, t("E"), 0, &pung),
            Action::Pung
        );
        // A lone pair in the second kept suit is claimed; one in the third suit is not.
        assert_eq!(
            StageBot::default()
                .with_gate(0)
                .claim(&view("22s7789sEEN22m9m3p"), t("2m"), 0, &pung),
            Action::Pung
        );
        let v = view("22s789sEE2345m33p");
        assert_eq!(
            StageBot::default()
                .with_gate(0)
                .claim(&v, t("3p"), 0, &pung),
            Action::Pass
        );
        // Edge pairs only: 44s is no edge pair; 22s with a 1s is none; 99s always is.
        let three = view("44s99sEEN2m5m9m3p7p1p");
        assert_eq!(
            StageBot::new(2, 1)
                .with_gate(0)
                .claim(&three, t("4s"), 0, &pung),
            Action::Pass
        );
        // Version 3: 44s, 99s and EE are three pairs for the flush, so 4s is claimed.
        assert_eq!(
            StageBot::new(3, 1)
                .with_gate(0)
                .claim(&three, t("4s"), 0, &pung),
            Action::Pung
        );
        assert_eq!(
            StageBot::new(3, 1).with_gate(0).claim(
                &view("44s9sEENW2m5m9m3p7p1p"),
                t("4s"),
                0,
                &pung
            ),
            Action::Pass
        );
        assert_eq!(
            StageBot::default().with_gate(0).claim(
                &view("44s99sEEN2m5m9m3p7p1p"),
                t("9s"),
                0,
                &pung
            ),
            Action::Pung
        );
        assert_eq!(
            StageBot::new(2, 1).with_gate(0).claim(
                &view("122s99sEEN2m5m9m3p7p"),
                t("2s"),
                0,
                &pung
            ),
            Action::Pass
        );
    }

    #[test]
    fn chow_needs_eight_flush_tiles_and_a_closer_flush() {
        // 1357s with East and West pairs: 4 bamboos + 4 paired honours = 8.
        let v = view("1357sEEWW2m5m9m3p8p");
        let take = |tile: &str, lows: &[&str]| {
            let mut legal = vec![Action::Pass];
            legal.extend(lows.iter().map(|l| Action::Chow(t(l))));
            StageBot::default()
                .with_gate(0)
                .claim(&v, t(tile), 0, &legal)
        };
        // 4s: the chow 345s leaves 1s and 7s alone, so pass.
        assert_eq!(take("4s", &["3s"]), Action::Pass);
        // 6s: the chow 567s leaves 13s waiting for 2s.
        assert_eq!(take("6s", &["5s"]), Action::Chow(t("5s")));
        // One honour pair fewer: the count is 6, so pass.
        let v = view("1357sEEWN2m5m9m3p8p");
        let legal = [Action::Pass, Action::Chow(t("5s"))];
        assert_eq!(
            StageBot::default()
                .with_gate(0)
                .claim(&v, t("6s"), 0, &legal),
            Action::Pass
        );
    }

    #[test]
    fn ready_hand_counts_outs_times_points() {
        // Full flush in bamboos waiting on 3s and 6s (7 faan, 32 points... per rules).
        let v = view("1112345678999s");
        assert_eq!(v.concealed.total(), 13);
        assert!(stage3_value(&v, 1, &Memo::default()) > 0.0);
        let far = view("147m258p369sESWN");
        assert_eq!(stage3_value(&far, 1, &Memo::default()), 0.0);
    }

    /// Half flush in bamboos with 5p and North still to go: two from ready.
    const TWO_AWAY: &str = "1234567sEEES5pN";

    #[test]
    fn ready_switch_scores_two_from_ready() {
        let v = view(TWO_AWAY);
        assert_eq!(faan_dist(&v), 2);
        // One from ready (today): 0. Two from ready: a real number.
        assert_eq!(stage3_value(&v, 1, &Memo::default()), 0.0);
        let two = stage3_value(&v, 2, &Memo::default());
        assert!(two > 0.0, "{two}");
        // The memo gives the same number on a second use.
        let memo = Memo::default();
        assert_eq!(stage3_value(&v, 2, &memo), two);
        assert!(!memo.borrow().is_empty());
        assert_eq!(stage3_value(&v, 2, &memo), two);
        // Ready and one-from-ready hands score the same under both switches.
        for hand in ["1112345678999s", "1234567sEEESS5p"] {
            let v = view(hand);
            let one = stage3_value(&v, 1, &Memo::default());
            assert_eq!(stage3_value(&v, 2, &Memo::default()), one, "{hand}");
        }
        // Three or more from ready: 0 under both.
        assert_eq!(
            stage3_value(&view("147m258p369sESWN"), 2, &Memo::default()),
            0.0
        );
    }

    #[test]
    fn ready_switch_moves_the_start_of_stage_three() {
        let v = view(&format!("{TWO_AWAY}9m"));
        let c: Vec<Tile> = v.concealed.kinds().collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let (_, note) = StageBot::new(3, 1)
            .with_gate(0)
            .pick_discard(&v, &c, &mut rng);
        assert_ne!(note.stage, 3);
        let (tile, note) = StageBot::new(3, 2)
            .with_gate(0)
            .pick_discard(&v, &c, &mut rng);
        assert_eq!(note.stage, 3);
        assert!(tile.suit() != Some(Suit::Bamboo), "{tile}");
    }

    fn pick_with(bot: StageBot, hand: &str) -> (Tile, Note) {
        let v = view(hand);
        let c: Vec<Tile> = v.concealed.kinds().collect();
        bot.pick_discard(&v, &c, &mut rand::rngs::StdRng::seed_from_u64(1))
    }

    /// The owner's example (2026-11-16): one from ready while it still holds 1m and 5p.
    const OUTSIDE: &str = "11123456789s1m5p";

    #[test]
    fn gate_one_keeps_outside_tiles_out_of_stage_three() {
        assert_eq!(faan_dist(&view(OUTSIDE)), 1);
        // The example hand after drawing 9m: today it is in stage 3.
        let hand = format!("{OUTSIDE}9m");
        let (_, note) = pick_with(StageBot::new(3, 1).with_gate(0), &hand);
        assert_eq!(note.stage, 3);
        // Gate 1 (and gate 2, as it is not ready): stage 1, an outside tile goes.
        for gate in [1, 2] {
            let (tile, note) = pick_with(StageBot::new(3, 1).with_gate(gate), &hand);
            assert_eq!(
                (note.stage, note.line),
                (1, Some(Line::Flush)),
                "gate {gate}"
            );
            assert!(
                ["1m", "5p", "9m"].contains(&tile.to_string().as_str()),
                "{tile}"
            );
        }
    }

    #[test]
    fn gate_two_lets_a_ready_hand_stay_in_stage_three() {
        // Nine gates, ready, with a drawn 5p as its one outside tile.
        let hand = "1112345678999s5p";
        assert_eq!(faan_dist(&discard(&view(hand), t("5p"))), 0);
        let (_, note) = pick_with(StageBot::new(3, 1).with_gate(0), hand);
        assert_eq!(note.stage, 3);
        let (tile, note) = pick_with(StageBot::new(3, 1).with_gate(1), hand);
        assert_eq!((note.stage, tile), (1, t("5p")));
        let (tile, note) = pick_with(StageBot::new(3, 1).with_gate(2), hand);
        assert_eq!((note.stage, tile), (3, t("5p")));
        // A hand with every tile inside the flush enters stage 3 under every gate.
        for gate in 0..3 {
            let (_, note) = pick_with(StageBot::new(3, 1).with_gate(gate), "1112345678999s9s");
            assert_eq!(note.stage, 3, "gate {gate}");
        }
    }

    #[test]
    fn gate_applies_to_claims() {
        // The example hand (13 tiles, one from ready) is offered a 4s. Today stage 3
        // chows 456s to be ready; under gates 1 and 2 the hand plays stage 1, where
        // the chow does not bring the flush closer (1m and 5p are still to go).
        let v = view(OUTSIDE);
        let legal = [
            Action::Pass,
            Action::Chow(t("2s")),
            Action::Chow(t("3s")),
            Action::Chow(t("4s")),
        ];
        let claim = |gate| {
            StageBot::new(3, 1)
                .with_gate(gate)
                .claim(&v, t("4s"), 0, &legal)
        };
        assert_eq!(claim(0), Action::Chow(t("4s")));
        assert_eq!(claim(1), Action::Pass);
        assert_eq!(claim(2), Action::Pass);
        // A ready hand with no outside tile claims as today under every gate.
        let ready = view("1112345678999s");
        let pung = [Action::Pass, Action::Pung];
        for gate in 0..3 {
            assert_eq!(
                StageBot::new(3, 1)
                    .with_gate(gate)
                    .claim(&ready, t("9s"), 0, &pung),
                StageBot::new(3, 1)
                    .with_gate(0)
                    .claim(&ready, t("9s"), 0, &pung),
                "gate {gate}"
            );
        }
    }

    #[test]
    fn bot_names_set_both_switches() {
        let of = |name: &str| match crate::Bot::by_name(name) {
            Some(crate::Bot::Stage(b)) => (b.pung, b.ready, b.gate),
            _ => panic!("{name} is no three-stage bot"),
        };
        assert_eq!(of("stage"), (3, 1, 1));
        assert_eq!(of("stage-gate0"), (3, 1, 0));
        assert_eq!(of("stage1"), (1, 1, 0));
        assert_eq!(of("stage2"), (2, 1, 0));
        assert_eq!(of("stage-orig"), (1, 1, 0));
        assert_eq!(of("stage-pung"), (3, 1, 0));
        assert_eq!(of("stage-ready2"), (1, 2, 0));
        assert_eq!(of("stage-both"), (3, 2, 0));
        assert_eq!(of("stage-gate1"), (3, 1, 1));
        assert_eq!(of("stage-gate2"), (3, 1, 2));
        // The give-up rule (plan Task 11): off for every bot but the three test bots.
        let fold = |name: &str| match crate::Bot::by_name(name) {
            Some(crate::Bot::Stage(b)) => (b.pung, b.ready, b.gate, b.giveup),
            _ => panic!("{name} is no three-stage bot"),
        };
        assert_eq!(fold("stage"), (3, 1, 1, None));
        assert_eq!(StageBot::default().giveup, None);
        assert_eq!(fold("stage-fold"), (3, 1, 1, Some(1.0)));
        assert_eq!(fold("stage-fold-half"), (3, 1, 1, Some(0.5)));
        assert_eq!(fold("stage-fold-double"), (3, 1, 1, Some(2.0)));
        // The learned choice (plan Task 12): on for `stage-fold-learned` only.
        let learned = |name: &str| match crate::Bot::by_name(name) {
            Some(crate::Bot::Stage(b)) => (b.giveup, b.pushfold, b.exact),
            _ => panic!("{name} is no three-stage bot"),
        };
        assert_eq!(learned("stage"), (None, false, false));
        assert_eq!(learned("stage-fold"), (Some(1.0), false, false));
        assert_eq!(learned("stage-fold-learned"), (None, true, false));
        // Plan Task 14: the exact layer on for `stage-fold-learned-exact` only.
        assert_eq!(learned("stage-fold-learned-exact"), (None, true, true));
        assert!(!StageBot::default().pushfold && !StageBot::default().exact);
        // Plan Task 21: the neighbour rule on for its two test bots only.
        let nb = |name: &str| match crate::Bot::by_name(name) {
            Some(crate::Bot::Stage(b)) => (b.gate, b.giveup, b.pushfold, b.neighbour),
            _ => panic!("{name} is no three-stage bot"),
        };
        assert_eq!(nb("stage"), (1, None, false, 0));
        assert_eq!(nb("stage-neighbour"), (1, None, false, 1));
        assert_eq!(nb("stage-neighbour-tiles"), (1, None, false, 2));
        assert_eq!(nb("stage-neighbour-three"), (1, None, false, 3));
        // Plan Task 22: rule 2 alone.
        assert_eq!(nb("stage-neighbour-next"), (1, None, false, 4));
    }

    /// Plan Task 21: the pick of `bot` with the neighbours read as `nb`
    /// (`m`, `p`, `s` or `-` for unknown, 上家 first).
    fn pick_nb(bot: StageBot, hand: &str, nb: &str) -> (Tile, Note) {
        let suit = |c: char| match c {
            'm' => Some(Suit::Characters),
            'p' => Some(Suit::Dots),
            's' => Some(Suit::Bamboo),
            _ => None,
        };
        let c: Vec<char> = nb.chars().collect();
        let nb = Neighbours {
            before: suit(c[0]),
            after: suit(c[1]),
        };
        let v = view(hand);
        let cands: Vec<Tile> = v.concealed.kinds().collect();
        bot.pick_discard_with(&v, &cands, &mut rand::rngs::StdRng::seed_from_u64(1), nb)
    }

    /// The suit of the tile thrown (honours: `None`).
    fn thrown(hand: &str, bot: StageBot, nb: &str) -> (Option<Suit>, bool) {
        let (t, note) = pick_nb(bot, hand, nb);
        (t.suit(), note.neighbour & NB_CHANGED != 0)
    }

    // Seven 萬 and six 筒, no 索 left: the flush keeps one suit (萬, more tiles)
    // and throws the other; the two are one apart.
    const CLOSE: &str = "1235789m234679pW";
    const ON: StageBot = StageBot::new(3, 1).with_neighbour(1);
    const M: Option<Suit> = Some(Suit::Characters);
    const P: Option<Suit> = Some(Suit::Dots);
    const S: Option<Suit> = Some(Suit::Bamboo);

    #[test]
    fn neighbour_rule_leaves_unknown_neighbours_alone() {
        // Plain order: 萬 kept, a 筒 thrown.
        assert_eq!(thrown(CLOSE, StageBot::default(), "--"), (P, false));
        assert_eq!(thrown(CLOSE, ON, "--"), (P, false));
        // A neighbour on the third suit settles nothing either.
        assert_eq!(thrown(CLOSE, ON, "ss"), (P, false));
    }

    #[test]
    fn neighbour_rule_one_avoids_the_suit_of_the_seat_before() {
        // 上家 shows the better suit 萬: the bot keeps 筒 and throws 萬.
        assert_eq!(thrown(CLOSE, ON, "m-"), (M, true));
        // 上家 on 筒: 萬 already meets rule 1, unchanged.
        assert_eq!(thrown(CLOSE, ON, "p-"), (P, false));
    }

    #[test]
    fn neighbour_rule_two_follows_the_seat_after() {
        // 上家 unknown, 下家 on the second suit 筒: keeps 筒.
        assert_eq!(thrown(CLOSE, ON, "-p"), (M, true));
        assert_eq!(thrown(CLOSE, ON, "-m"), (P, false));
    }

    #[test]
    fn neighbour_rules_both_and_rule_one_first() {
        // The owner, 2026-11-21: "Prefer 1 over 2, and choose both if possible".
        // 筒 meets both rules (not 上家's, 下家's): chosen.
        assert_eq!(thrown(CLOSE, ON, "mp"), (M, true));
        // 萬 meets both: kept.
        assert_eq!(thrown(CLOSE, ON, "pm"), (P, false));
        // Both neighbours on 萬: rule 2 says 萬, rule 1 says 筒; rule 1 wins.
        assert_eq!(thrown(CLOSE, ON, "mm"), (M, true));
        // Both on 筒: rule 1 says 萬, rule 2 says 筒; rule 1 wins (萬 kept).
        assert_eq!(thrown(CLOSE, ON, "pp"), (P, false));
    }

    #[test]
    fn neighbour_rule_needs_close_suits_and_the_switch() {
        // Nine 萬 and four 筒: two or more apart, unchanged under both readings.
        let far = "123456789m2346pW";
        for bot in [ON, StageBot::new(3, 1).with_neighbour(2)] {
            assert_eq!(thrown(far, bot, "m-"), (P, false));
            assert_eq!(thrown(far, bot, "mp"), (P, false));
        }
        // Switch off: the neighbours are ignored.
        assert_eq!(thrown(CLOSE, StageBot::default(), "mp"), (P, false));
        // The tile-count reading: 7 against 6 is close too.
        assert_eq!(
            thrown(CLOSE, StageBot::new(3, 1).with_neighbour(2), "m-"),
            (M, true)
        );
    }

    #[test]
    fn neighbour_rule_two_alone() {
        // Plan Task 22: `stage-neighbour-next` follows 下家 and ignores 上家.
        let next = StageBot::new(3, 1).with_neighbour(4);
        let tiles = StageBot::new(3, 1).with_neighbour(2);
        // 上家 shows the second suit 筒, 下家 unknown: the present order stands
        // for rule 2 alone (萬 kept, a 筒 thrown); the full rule as before.
        assert_eq!(thrown(CLOSE, next, "p-"), (P, false));
        assert_eq!(thrown(CLOSE, tiles, "p-"), (P, false));
        // 上家 shows the better suit 萬: the full rule drops it, rule 2 alone not.
        assert_eq!(thrown(CLOSE, next, "m-"), (P, false));
        assert_eq!(thrown(CLOSE, tiles, "m-"), (M, true));
        // 下家 shows the second suit 筒: rule 2 alone picks it, 上家 or not.
        assert_eq!(thrown(CLOSE, next, "-p"), (M, true));
        assert_eq!(thrown(CLOSE, next, "pp"), (M, true));
        assert_eq!(thrown(CLOSE, tiles, "pp"), (P, false));
        // 下家 on the third suit, or the suits far apart: nothing changes.
        assert_eq!(thrown(CLOSE, next, "-s"), (P, false));
        assert_eq!(thrown("123456789m2346pW", next, "-p"), (P, false));
    }

    /// A hash of every action of 200 seeded deals played by four `bot`s.
    fn fingerprint(bot: StageBot) -> u64 {
        use mahjong_games::Game;
        use rand_chacha::ChaCha8Rng;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for deal in 0..200u64 {
            let mut state =
                State::new_deal(RuleSet::default(), &mut ChaCha8Rng::seed_from_u64(deal));
            let mut rng = ChaCha8Rng::seed_from_u64(deal + 1_000);
            while !state.is_terminal() {
                let legal = state.legal_actions_vec();
                let a = bot.choose(&state, &legal, &mut rng);
                h = (h ^ u64::from(a.code())).wrapping_mul(0x0100_0000_01b3);
                state.apply(a);
            }
        }
        h
    }

    #[test]
    fn neighbour_switch_off_leaves_stage_as_before() {
        // Plan Task 22: plain `stage` plays 200 seeded deals exactly as it did
        // before the rule-2-alone variant (hash taken on the Task 21 code).
        assert_eq!(fingerprint(StageBot::default()), FINGERPRINT_BEFORE);
        assert_eq!(
            fingerprint(StageBot::default().with_neighbour(0)),
            FINGERPRINT_BEFORE
        );
    }

    /// Recorded again for plan 2026-11-16 Task 32 (2026-11-23): the rules
    /// changed the games (the 食換 ban, 人糊, the liabilities), not the bot.
    const FINGERPRINT_BEFORE: u64 = 7_442_724_299_137_420_849;

    #[test]
    fn neighbour_rule_three_suits() {
        // Four 萬, four 筒, three 索 (one below the most): three candidates. The
        // flush keeps the first two suits and throws the third.
        let hand = "1357m1357p157sEEWh";
        let three = StageBot::new(3, 1).with_neighbour(3);
        let go = |nb: &str| {
            let (t, note) = pick_nb(three, hand, nb);
            (t.suit(), note.neighbour, note.stage)
        };
        // Unknown neighbours: the present order stands (索 thrown), three seen.
        assert_eq!(go("--"), (S, NB_THREE, 1));
        // 下家 on 索, the third suit: 索 leads, a 萬 or 筒 goes; the two-suit
        // rule could not have chosen it.
        let (thrown, flags, stage) = go("-s");
        assert_ne!(thrown, S);
        assert_eq!((flags, stage), (NB_CHANGED | NB_THREE | NB_DIFFERS, 1));
        // Both rules: 上家 on 萬, 下家 on 索: 索 leads.
        assert_ne!(go("ms").0, S);
        // 下家 on 筒, the second suit: 筒 leads, as the two-suit rule would.
        assert_eq!(go("-p"), (S, NB_CHANGED | NB_THREE, 1));
        // 上家 and 下家 on 索: rule 1 drops it, the present order stands.
        assert_eq!(go("ss"), (S, NB_THREE, 1));
        // 索 with two tiles against five: not a candidate, the third suit stays out.
        let (_, note) = pick_nb(three, "13579m1357p15sEEW", "-s");
        assert_eq!(note.line, Some(Line::Flush));
        assert_eq!(note.neighbour & (NB_THREE | NB_CHANGED), 0);
    }

    #[test]
    fn neighbour_suit_read_from_public_facts() {
        let tiles = |s: &str| parse_tiles(s).unwrap();
        let chow = |t: &str, concealed: bool| Meld {
            kind: mahjong_hk::MeldKind::Chow,
            tile: tiles(t)[0],
            concealed,
            claimed_from: Some(0),
        };
        // Open suited sets of one suit name it, whatever the discards say.
        assert_eq!(
            read_suit(&[chow("1p", false)], tiles("1m2m3m4m").into_iter()),
            P
        );
        // Mixed open suits: unknown.
        assert_eq!(
            read_suit(&[chow("1p", false), chow("1m", false)], [].into_iter()),
            None
        );
        // A concealed set is not open: the discards decide.
        assert_eq!(
            read_suit(&[chow("1p", true)], tiles("1m2m").into_iter()),
            None
        );
        // No open set: the one suit never thrown while both others were.
        assert_eq!(
            read_suit(&[], tiles("1m1p").into_iter()),
            Some(Suit::Bamboo)
        );
        assert_eq!(
            read_suit(&[], tiles("EW1m3m4m1sNN").into_iter()),
            Some(Suit::Dots)
        );
        // Two suits never thrown, or every suit thrown: unknown.
        assert_eq!(read_suit(&[], tiles("1m2m3mE").into_iter()), None);
        assert_eq!(read_suit(&[], tiles("1m2m3m1p2p9sE").into_iter()), None);
        assert_eq!(read_suit(&[], [].into_iter()), None);
    }

    // Plan Task 30, deal 99000316 (`docs/study-results/examples/safe1-99000316-seat0.json`).
    // Action 2, seat 2, first throw after drawing 1m: all pungs leads; seven
    // tiles tie on every ranked figure.
    const EARLY_1: &str = "1133m6m16p466sENWWh";
    // Action 24, seat 3, fifth throw after drawing 5m: all pungs leads; the hand
    // collects 索 and honours; 9m counts only for thirteen orphans (6 away).
    const EARLY_2: &str = "559m22588sESWNGWh";

    /// The tiles `bot` throws from `hand` over 64 random streams, as text.
    fn picks(bot: StageBot, hand: &str) -> Vec<String> {
        let v = view(hand);
        let c: Vec<Tile> = v.concealed.kinds().collect();
        let mut out: Vec<String> = (0..64)
            .map(|seed| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
                bot.pick_discard(&v, &c, &mut rng).0.to_string()
            })
            .collect();
        out.sort();
        out.dedup();
        out
    }

    #[test]
    fn early_suit_throws_an_off_suit_single_first() {
        // Position 1: the plain bot may throw 6m, a tile of its best flush suit
        // (萬: 1133m6m); with the switch an off-suit single goes: 1p, 6p or 4s.
        assert_eq!(view(EARLY_1).concealed.total(), 14);
        assert!(picks(StageBot::default(), EARLY_1).contains(&"6m".to_string()));
        for bot in [
            StageBot::default().with_early(EARLY_SUIT),
            StageBot::default().with_early(EARLY_SUIT | EARLY_FAR),
            StageBot::default().with_early(EARLY_SUIT | EARLY_FAR | EARLY_VALUE),
        ] {
            let p = picks(bot, EARLY_1);
            assert!(
                p.iter().all(|t| ["1p", "6p", "4s"].contains(&t.as_str())),
                "{p:?}"
            );
            assert_eq!(pick_with(bot, EARLY_1).1.line, Some(Line::Pungs));
        }
    }

    #[test]
    fn early_switches_keep_5s_while_9m_is_held() {
        // Position 2: plain `stage` throws 5s (9m and the honours count for
        // thirteen orphans); with both switches 9m goes, never 5s.
        assert_eq!(view(EARLY_2).concealed.total(), 14);
        assert_eq!(picks(StageBot::default(), EARLY_2), ["5s"]);
        assert_eq!(
            picks(
                StageBot::default().with_early(EARLY_SUIT | EARLY_FAR),
                EARLY_2
            ),
            ["9m"]
        );
        assert_eq!(
            picks(StageBot::default().with_early(EARLY_SUIT), EARLY_2),
            ["9m"]
        );
        assert_eq!(
            picks(
                StageBot::default().with_early(EARLY_SUIT | EARLY_FAR | EARLY_VALUE),
                EARLY_2
            ),
            ["9m"]
        );
        // The far switch alone: orphans no longer decides; the tie goes on.
        let far = picks(StageBot::default().with_early(EARLY_FAR), EARLY_2);
        assert!(far.len() > 1, "{far:?}");
    }

    #[test]
    fn early_switch_off_leaves_stage_as_before() {
        // Plan Task 30: with the switches off, `stage` plays 200 seeded deals as
        // before the early-game variants.
        assert_eq!(StageBot::default().early, 0);
        assert_eq!(
            fingerprint(StageBot::default().with_early(0)),
            FINGERPRINT_BEFORE
        );
        let of = |name: &str| match crate::Bot::by_name(name) {
            Some(crate::Bot::Stage(b)) => (b.gate, b.neighbour, b.early),
            _ => panic!("{name} is no three-stage bot"),
        };
        assert_eq!(of("stage"), (1, 0, 0));
        assert_eq!(of("stage-early-suit"), (1, 0, EARLY_SUIT));
        assert_eq!(of("stage-early-far"), (1, 0, EARLY_FAR));
        assert_eq!(of("stage-early-value"), (1, 0, EARLY_VALUE));
        assert_eq!(of("stage-early-ab"), (1, 0, EARLY_SUIT | EARLY_FAR));
        assert_eq!(
            of("stage-early"),
            (1, 0, EARLY_SUIT | EARLY_FAR | EARLY_VALUE)
        );
    }

    #[test]
    fn show_early_picks() {
        for hand in [EARLY_1, EARLY_2] {
            for early in 0..8 {
                let p = picks(StageBot::default().with_early(early), hand);
                println!("{hand} early={early}: {p:?}");
            }
        }
    }

    #[test]
    fn show_line_distances() {
        for hand in ["8m1357p1123sSSWWhG", "35667p1336677sEW"] {
            let v = view(hand);
            let mut best = [FAR; 4];
            for d in v.concealed.kinds() {
                let g = Goals::of(&discard(&v, d));
                let all = g.dists(&Suit::ALL);
                for i in 0..4 {
                    best[i] = best[i].min(all[i]);
                }
            }
            println!(
                "{hand}: flush {} pungs {} orphans {} chows {}",
                best[0], best[1], best[2], best[3]
            );
        }
    }
}
