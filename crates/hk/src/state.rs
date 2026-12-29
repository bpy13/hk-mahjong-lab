//! The hand as a state machine (§3–§9).
//!
//! A [`State`] holds the shuffled wall, every hand, the melds and bonus tiles on
//! the table, and the public event log. Decisions come in three phases:
//!
//! * **Turn**: the player to move may win by self-draw, declare a kong, or discard.
//! * **Claim**: after a discard, each other seat that has a claim available
//!   declares one ([`Action::Pass`] included). Seats with nothing but *pass* are
//!   skipped. Declarations stay hidden until all are in (§4.1.1).
//! * **Rob**: after a kong is declared, seats that could win on its tile declare
//!   whether to rob it (§5.1–§5.2).
//! * **Flower**: a seat that has just set aside its seventh bonus tile declares
//!   花糊 ([`Action::SelfDrawnWin`]) or replaces the tile and plays on
//!   ([`Action::Pass`]), §7.5.1.
//!
//! Tile draws (and bonus-tile replacements) happen inside [`State::apply`].

use crate::faan::{score_win, Score, WinContext};
use crate::hand::{is_complete, is_thirteen_orphans};
use crate::meld::{Meld, MeldKind};
use crate::position::{PositionError, PositionPhase, PositionSpec};
use crate::rules::{MultipleWinners, RuleSet};
use mahjong_games::{Game, Outcome, Player};
use mahjong_tiles::{Tile, TileCounts, NUM_KINDS};
use rand::seq::SliceRandom;
use rand::Rng;
use std::fmt;
use std::ops::Deref;

mod seat;
pub use seat::SeatSpec;

/// The dealer's seat (§2.2).
pub const DEALER: usize = 0;

/// A decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Action {
    /// Turn: discard a tile (§4.3).
    Discard(Tile),
    /// Turn: declare a self-drawn win (§4.2). Flower: declare 花糊 (§7.5.1).
    SelfDrawnWin,
    /// Turn: declare a concealed kong of the tile (§5.1).
    ConcealedKong(Tile),
    /// Turn: add the tile to an exposed pung (§5.2).
    AddedKong(Tile),
    /// Claim or rob: decline. Flower: give up 花糊, replace the seventh bonus
    /// tile and play on (§7.5.1).
    Pass,
    /// Claim or rob: win on the discard, or rob the kong.
    Win,
    /// Claim: pung the discard.
    Pung,
    /// Claim: kong the discard (holding three).
    ClaimKong,
    /// Claim (next seat only): chow, giving the chow's lowest tile.
    Chow(Tile),
}

/// Number of distinct action codes ([`Action::code`]).
pub const NUM_ACTION_CODES: usize = 134;

impl Action {
    /// A stable integer code, `0..134`, used by the Python bindings and as the
    /// fixed action space for learning:
    ///
    /// | Codes | Action |
    /// |---|---|
    /// | 0–33 | `Discard(tile)` |
    /// | 34 | `SelfDrawnWin` |
    /// | 35–68 | `ConcealedKong(tile)` |
    /// | 69–102 | `AddedKong(tile)` |
    /// | 103, 104, 105, 106 | `Pass`, `Win`, `Pung`, `ClaimKong` |
    /// | 107–133 | `Chow(lowest tile)` (suited tiles only) |
    ///
    /// In the flower phase (§7.5.1) only 34 (take 花糊) and 103 (play on) are
    /// legal: the codes are reused, so the space stays 134 (2026-11-23).
    pub fn code(self) -> u16 {
        let i = |t: Tile| t.index() as u16;
        match self {
            Action::Discard(t) => i(t),
            Action::SelfDrawnWin => 34,
            Action::ConcealedKong(t) => 35 + i(t),
            Action::AddedKong(t) => 69 + i(t),
            Action::Pass => 103,
            Action::Win => 104,
            Action::Pung => 105,
            Action::ClaimKong => 106,
            Action::Chow(t) => 107 + i(t),
        }
    }

    /// The action with the given code, if valid.
    pub fn from_code(code: u16) -> Option<Action> {
        let tile = |i: u16| Tile::from_index(i as u8);
        Some(match code {
            0..=33 => Action::Discard(tile(code)),
            34 => Action::SelfDrawnWin,
            35..=68 => Action::ConcealedKong(tile(code - 35)),
            69..=102 => Action::AddedKong(tile(code - 69)),
            103 => Action::Pass,
            104 => Action::Win,
            105 => Action::Pung,
            106 => Action::ClaimKong,
            107..=133 => Action::Chow(tile(code - 107)),
            _ => return None,
        })
    }
}

impl fmt::Display for Action {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Action::Discard(t) => write!(f, "discard {t}"),
            Action::SelfDrawnWin => f.write_str("self-drawn win"),
            Action::ConcealedKong(t) => write!(f, "concealed kong {t}"),
            Action::AddedKong(t) => write!(f, "added kong {t}"),
            Action::Pass => f.write_str("pass"),
            Action::Win => f.write_str("win"),
            Action::Pung => f.write_str("pung"),
            Action::ClaimKong => f.write_str("kong"),
            Action::Chow(t) => write!(f, "chow from {t}"),
        }
    }
}

/// A public event, in order. Draws do not reveal the tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// `seat` drew a tile (from the back if `replacement`).
    Draw { seat: u8, replacement: bool },
    /// `seat` set aside a bonus tile.
    Bonus { seat: u8, tile: Tile },
    /// `seat` discarded `tile`: from the hand 入章 (`from_hand`), or the tile it
    /// had just drawn 摸打 (§4.5).
    Discard {
        seat: u8,
        tile: Tile,
        from_hand: bool,
    },
    /// `seat` claimed `from`'s discard into an exposed meld.
    Claim { seat: u8, from: u8, meld: Meld },
    /// `seat` declared a concealed kong.
    ConcealedKong { seat: u8, tile: Tile },
    /// `seat` added a tile to a pung.
    AddedKong { seat: u8, tile: Tile },
    /// `seat` won.
    Win { seat: u8 },
    /// The wall ran out (§9).
    ExhaustiveDraw,
}

/// The melds one seat has on the table (at most 4).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeldList {
    items: [Meld; 4],
    len: u8,
}

impl MeldList {
    const EMPTY: MeldList = MeldList {
        items: [Meld::PLACEHOLDER; 4],
        len: 0,
    };

    fn push(&mut self, m: Meld) {
        self.items[self.len as usize] = m;
        self.len += 1;
    }

    /// Number of exposed (non-concealed) melds.
    pub fn exposed_count(&self) -> usize {
        self.iter().filter(|m| !m.concealed).count()
    }
}

impl Deref for MeldList {
    type Target = [Meld];
    fn deref(&self) -> &[Meld] {
        &self.items[..self.len as usize]
    }
}

impl fmt::Debug for MeldList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// One discard as every seat saw it ([`State::river_entries`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiverEntry {
    /// The discarding seat.
    pub seat: usize,
    pub tile: Tile,
    /// Taken into another seat's meld.
    pub claimed: bool,
    /// A tile from the hand 入章 (true), or the tile just drawn 摸打 (false), §4.5.
    pub from_hand: bool,
}

/// One winner's record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WinRecord {
    pub seat: usize,
    pub score: Score,
    pub self_drawn: bool,
    /// Who discarded (or declared the robbed kong, or drew the 8th bonus tile).
    pub from: Option<usize>,
    /// The winning tile. A claimed winning tile is not moved into the winner's
    /// hand (several players may win on it): it stays in the river, or, when a
    /// kong was robbed, is held only here.
    pub win_tile: Option<Tile>,
    /// Who paid how much for this win (positive = paid).
    pub paid_by: [i32; 4],
    /// Set if a liable player paid for the whole table (§8.3): only on a
    /// self-drawn win, and not on a kong replacement under 包大三元.
    pub liable: Option<usize>,
    /// Why `liable` is set (§8.3): `None` exactly when `liable` is `None`.
    pub liable_kind: Option<Liability>,
    /// Won by robbing a kong (§5.1–§5.2).
    pub robbed: bool,
}

/// How the hand ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandResult {
    /// Empty after an exhaustive draw.
    pub wins: Vec<WinRecord>,
    /// Net points per seat; sums to zero.
    pub deltas: [i32; 4],
}

/// A win about to be settled.
struct NewWin {
    seat: usize,
    score: Score,
    self_drawn: bool,
    from: Option<usize>,
    win_tile: Option<Tile>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Turn,
    Claim,
    Rob,
    /// A seat holding its seventh bonus tile chooses 花糊 or play on (§7.5.1).
    Flower,
    Over,
}

/// Why a seat is liable for another (§8.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Liability {
    /// 十二張落地: it fed the fourth exposed meld (§8.3.1).
    TwelveTiles,
    /// 包大三元: it fed the third dragon pung (§8.3.4). A win on a kong's
    /// replacement tile carries none.
    BigDragons,
}

/// Where the deal's flower replacement stands (§3.3), while it is paused for a
/// flower choice: `seat` has set aside its bonus tiles and still owes `left`
/// replacement draws; the seats after it have not set theirs aside yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DealCursor {
    seat: u8,
    left: u8,
}

/// Where each seat's tiles of the deal start in the wall (§3.2).
const DEAL_START: [usize; 5] = [0, 14, 27, 40, 53];

/// The tile being claimed or robbed, and the declarations so far.
#[derive(Clone, Copy, Debug)]
struct Window {
    tile: Tile,
    from: u8,
    /// Seats still to declare (bit mask).
    pending: u8,
    declared: [Option<Action>; 4],
    /// For the rob window: the kong was concealed (only thirteen orphans may rob).
    concealed_kong: bool,
}

/// A hand of Hong Kong mahjong in progress.
#[derive(Clone)]
pub struct State {
    rules: RuleSet,
    wall: Vec<Tile>,
    front: u8,
    back: u8,
    hands: [TileCounts; 4],
    melds: [MeldList; 4],
    bonus: [u8; 4],
    events: Vec<Event>,
    phase: Phase,
    /// The seat whose turn it is (Turn phase) or who is declaring (Claim/Rob).
    current: u8,
    /// The seat whose turn it is in the turn order.
    turn: u8,
    /// The current turn began with a draw, so a self-drawn win is possible.
    drew: bool,
    /// The tile drawn last in this turn.
    last_drawn: Option<Tile>,
    /// That draw emptied the wall (#6).
    drew_last_tile: bool,
    /// Kongs declared this turn (#7, #8).
    kong_chain: u8,
    /// The dealer's first turn, before any kong or discard (#29).
    dealer_first_turn: bool,
    /// Number of discards so far (#30 needs the first one).
    discards: u16,
    window: Option<Window>,
    /// `liable[p]` is the seat liable for `p` (§8.3).
    liable: [Option<u8>; 4],
    /// Bit `p` set: `liable[p]` comes from 包大三元, not the 12-tile rule.
    dragon_liable: u8,
    /// The deal's flower replacement, while unfinished (§3.3).
    deal: Option<DealCursor>,
    /// In the flower phase: the seventh bonus tile came from a draw (its
    /// replacement is still owed by that draw), not the deal's set-aside.
    flower_mid_draw: bool,
    /// The passed-win lock (§4.4): bit `k` of `passed_wins[p]` is set when `p`
    /// passed a win on tile kind `k` since `p`'s turn last started. Private to `p`.
    passed_wins: [u64; 4],
    result: Option<HandResult>,
}

fn bit(t: Tile) -> u8 {
    1 << (t.index() - NUM_KINDS as u8)
}

/// The bit of a playing tile kind in a passed-win mask.
fn kind_bit(t: Tile) -> u64 {
    1 << t.index()
}

/// The tile kinds banned from the discard right after claiming `claimed` into
/// a meld of `kind` starting at `low` (§4.1.4 食換), as a mask (a bit for each
/// tile index): the claimed kind; after a chow also the kind that re-forms it
/// with the two tiles from the hand (claim 4 with 5-6: 4 and 7; with 3-5: 4
/// only).
pub fn claim_ban(claimed: Tile, kind: MeldKind, low: Tile) -> u64 {
    let mut ban = kind_bit(claimed);
    if kind == MeldKind::Chow {
        let other_end = if claimed == low {
            low.offset(3)
        } else if Some(claimed) == low.offset(2) {
            low.offset(-1)
        } else {
            None
        };
        if let Some(t) = other_end {
            ban |= kind_bit(t);
        }
    }
    ban
}

/// The tiles of a passed-win mask, in index order.
fn mask_tiles(mask: u64) -> Vec<Tile> {
    Tile::all_kinds()
        .filter(|&t| mask & kind_bit(t) != 0)
        .collect()
}

impl State {
    /// A freshly shuffled and dealt hand.
    pub fn new_deal<R: Rng + ?Sized>(rules: RuleSet, rng: &mut R) -> State {
        let mut wall = Self::all_tiles(&rules);
        wall.shuffle(rng);
        Self::from_wall(rules, wall)
    }

    /// The tiles in play (144, or 136 without flowers), in index order.
    pub fn all_tiles(rules: &RuleSet) -> Vec<Tile> {
        let mut v: Vec<Tile> = Tile::all_kinds().flat_map(|t| [t; 4]).collect();
        if rules.flowers {
            v.extend(Tile::all_bonus());
        }
        v
    }

    /// Deals from a wall in the given order: tiles are drawn from the front, and
    /// replacements from the back (§3).
    ///
    /// # Panics
    /// Panics if `wall` is not exactly the tile set of `rules`.
    pub fn from_wall(rules: RuleSet, wall: Vec<Tile>) -> State {
        let mut sorted = wall.clone();
        sorted.sort();
        assert_eq!(
            sorted,
            Self::all_tiles(&rules),
            "wall must be a full tile set"
        );
        let n = wall.len() as u8;
        let mut s = State {
            rules,
            wall,
            front: 0,
            back: n,
            hands: [TileCounts::new(); 4],
            melds: [MeldList::EMPTY; 4],
            bonus: [0; 4],
            events: Vec::with_capacity(256),
            phase: Phase::Turn,
            current: DEALER as u8,
            turn: DEALER as u8,
            drew: true,
            last_drawn: None,
            drew_last_tile: false,
            kong_chain: 0,
            dealer_first_turn: true,
            discards: 0,
            window: None,
            liable: [None; 4],
            dragon_liable: 0,
            deal: Some(DealCursor { seat: 0, left: 0 }),
            flower_mid_draw: false,
            passed_wins: [0; 4],
            result: None,
        };
        // §3.2: the dealer takes 14 tiles, the others 13. Bonus tiles stay in the
        // hand list for now and are replaced in §3.3.
        let mut dealt: [Vec<Tile>; 4] = Default::default();
        for (seat, d) in dealt.iter_mut().enumerate() {
            let take = if seat == DEALER { 14 } else { 13 };
            for _ in 0..take {
                d.push(s.wall[s.front as usize]);
                s.front += 1;
            }
        }
        for (seat, d) in dealt.iter().enumerate() {
            for &t in d.iter().filter(|t| !t.is_bonus()) {
                s.hands[seat].add(t);
            }
        }
        // §3.3: flower replacement in seat order, from the back. Each player sets
        // aside all their bonus tiles at once (so all eight can arrive together,
        // #31), then draws the replacements. A seventh bonus tile pauses it for
        // the flower choice (§7.5.1).
        if !s.set_aside(0) {
            s.run_deal();
        }
        s
    }

    /// The deal's set-aside for `seat` (§3.3): its dealt bonus tiles go face up
    /// and it owes as many replacements. Returns `true` if a flower win ended
    /// the hand or a flower choice paused the deal.
    fn set_aside(&mut self, seat: usize) -> bool {
        let dealt: Vec<Tile> = self.wall[DEAL_START[seat]..DEAL_START[seat + 1]]
            .iter()
            .copied()
            .filter(|t| t.is_bonus())
            .collect();
        for &t in &dealt {
            self.record_bonus(seat, t);
        }
        self.deal = Some(DealCursor {
            seat: seat as u8,
            left: dealt.len() as u8,
        });
        self.flower_check(seat, false)
    }

    /// Runs the deal's flower replacement on from [`State::deal`] until it ends
    /// (the dealer's first turn), the hand ends, or a flower choice pauses it.
    fn run_deal(&mut self) {
        while let Some(c) = self.deal {
            if c.left > 0 {
                self.deal = Some(DealCursor {
                    left: c.left - 1,
                    ..c
                });
                if !self.draw(c.seat as usize, true) {
                    return;
                }
                continue;
            }
            let next = c.seat as usize + 1;
            if next == 4 {
                break;
            }
            if self.set_aside(next) {
                return;
            }
        }
        self.deal = None;
        self.last_drawn = None;
        self.phase = Phase::Turn;
        self.current = DEALER as u8;
        self.turn = DEALER as u8;
    }

    /// Builds a mid-hand state from a position, without a wall (see
    /// [`crate::position`]). The undrawn wall holds the tiles not accounted for,
    /// in index order; the log holds one `Discard` event per river entry (and a
    /// `Claim` after each claimed one), so danger estimates and features see the
    /// discard history. In a claim or rob window every seat with an option is
    /// asked again, starting with `to_move`.
    ///
    /// It is the dealer's first turn (#29) exactly when the dealer is on turn
    /// with an empty river and no melds on the table; then a self-drawn win is
    /// possible without `last_drawn`, as after the deal.
    ///
    /// Returns an error, never panics, when the spec is not a reachable
    /// position: a fifth copy of a tile, a hand of the wrong size, claimed
    /// discards that do not pair up with the exposed melds, a `wall_remaining`
    /// that does not balance, a claim tile that is not the last discard, or a
    /// player to move with no decision.
    pub fn from_position(rules: RuleSet, p: &PositionSpec) -> Result<State, PositionError> {
        let checked = crate::position::check(&rules, p)?;
        let mut melds = [MeldList::EMPTY; 4];
        for (list, given) in melds.iter_mut().zip(p.melds.iter()) {
            for &m in given {
                list.push(m);
            }
        }
        let on_turn = p.phase == PositionPhase::Turn;
        let dealer_first_turn = on_turn
            && p.to_move == DEALER
            && p.river.is_empty()
            && p.melds.iter().all(|m| m.is_empty());
        let drew = on_turn && (p.last_drawn.is_some() || dealer_first_turn);
        let n = checked.wall.len() as u8;
        let mut s = State {
            rules,
            wall: checked.wall,
            front: 0,
            back: n,
            hands: p.hands,
            melds,
            bonus: checked.bonus,
            events: checked.events,
            phase: Phase::Turn,
            current: p.to_move as u8,
            turn: p.to_move as u8,
            drew,
            last_drawn: if on_turn { p.last_drawn } else { None },
            drew_last_tile: drew && n == 0,
            kong_chain: p.kong_chain,
            dealer_first_turn,
            discards: p.river.len() as u16,
            window: None,
            liable: p.liable.map(|l| l.map(|x| x as u8)),
            dragon_liable: 0,
            deal: None,
            flower_mid_draw: false,
            passed_wins: checked.passed_wins,
            result: None,
        };
        // A position names the liable seat only: it is 包大三元 when the seat
        // shows three dragon pungs and fewer than four exposed melds.
        for seat in 0..4 {
            let dragons = s.melds[seat]
                .iter()
                .filter(|m| m.is_pung_like() && m.tile.is_dragon())
                .count();
            if s.liable[seat].is_some() && dragons == 3 && s.melds[seat].exposed_count() < 4 {
                s.dragon_liable |= 1 << seat;
            }
        }
        let window = match p.phase {
            PositionPhase::Turn => None,
            PositionPhase::Claim { tile, from } => Some((Phase::Claim, tile, from, false)),
            PositionPhase::Rob { tile, from } => {
                let concealed = s.melds[from]
                    .iter()
                    .any(|m| m.kind == MeldKind::Kong && m.tile == tile && m.concealed);
                Some((Phase::Rob, tile, from, concealed))
            }
        };
        if let Some((phase, tile, from, concealed)) = window {
            s.turn = from as u8;
            if !s.open_window(phase, tile, from, concealed) {
                return Err(PositionError::NoDecision);
            }
            let pending = s.window.map_or(0, |w| w.pending);
            if pending & (1 << p.to_move) == 0 {
                return Err(PositionError::NoDecision);
            }
            s.current = p.to_move as u8;
        }
        Ok(s)
    }

    // ----- Accessors (what is public is stated on each). -----

    /// The rules in force.
    pub fn rules(&self) -> &RuleSet {
        &self.rules
    }

    /// `seat`'s concealed tiles. Private to that seat.
    pub fn hand(&self, seat: usize) -> &TileCounts {
        &self.hands[seat]
    }

    /// How many concealed tiles `seat` holds. Public.
    pub fn concealed_count(&self, seat: usize) -> usize {
        self.hands[seat].total()
    }

    /// `seat`'s melds on the table. Public (concealed kongs show their tile, §5.1).
    pub fn melds(&self, seat: usize) -> &MeldList {
        &self.melds[seat]
    }

    /// `seat`'s bonus tiles as a bit mask (bit `i` = tile `34 + i`). Public.
    pub fn bonus(&self, seat: usize) -> u8 {
        self.bonus[seat]
    }

    /// The public event log.
    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// Tiles left in the wall. Public.
    pub fn wall_remaining(&self) -> usize {
        (self.back - self.front) as usize
    }

    /// The undrawn wall, in draw order from the front. Hidden from everyone.
    pub fn wall(&self) -> &[Tile] {
        &self.wall[self.front as usize..self.back as usize]
    }

    /// The seat whose turn it is in turn order (the discarder during a claim).
    pub fn turn(&self) -> usize {
        self.turn as usize
    }

    /// The tile being claimed or robbed, and who it came from.
    pub fn claim_tile(&self) -> Option<(Tile, usize)> {
        self.window.map(|w| (w.tile, w.from as usize))
    }

    /// Whether the current decision is in a claim window (after a discard).
    pub fn in_claim(&self) -> bool {
        self.phase == Phase::Claim
    }

    /// The decision phase: `"turn"`, `"claim"`, `"rob"`, `"flower"` or `"over"`.
    pub fn phase_name(&self) -> &'static str {
        match self.phase {
            Phase::Turn => "turn",
            Phase::Claim => "claim",
            Phase::Rob => "rob",
            Phase::Flower => "flower",
            Phase::Over => "over",
        }
    }

    /// Whether the current decision is the flower choice (§7.5.1): the player
    /// to move holds seven bonus tiles and may take 花糊
    /// ([`Action::SelfDrawnWin`]) or play on ([`Action::Pass`]).
    pub fn in_flower(&self) -> bool {
        self.phase == Phase::Flower
    }

    /// The score of the flower win the player to move may take now (§7.5), if
    /// in the flower phase.
    pub fn flower_score(&self) -> Option<Score> {
        if self.phase != Phase::Flower {
            return None;
        }
        let seat = self.current as usize;
        Score::flower_win_in(
            self.bonus[seat],
            self.flower_mid_draw && self.front == self.back,
            self.kong_chain,
            &self.rules,
        )
    }

    /// Whether the current decision is whether to rob a kong.
    pub fn in_rob(&self) -> bool {
        self.phase == Phase::Rob
    }

    /// The tile drawn last by the player to move, if this turn began with a draw.
    /// Private to that player.
    pub fn last_drawn(&self) -> Option<Tile> {
        if self.phase == Phase::Turn && self.drew {
            self.last_drawn
        } else {
            None
        }
    }

    /// Kongs declared in the current turn so far (#7, #8). Public.
    pub fn kong_chain(&self) -> u8 {
        self.kong_chain
    }

    /// Who is liable for whom (§8.3). Public.
    pub fn liable_for(&self, seat: usize) -> Option<usize> {
        self.liable[seat].map(usize::from)
    }

    /// Why [`State::liable_for`] `seat` is set, if it is (§8.3). Public.
    pub fn liability_kind(&self, seat: usize) -> Option<Liability> {
        self.liable[seat]?;
        Some(if self.dragon_liable & (1 << seat) != 0 {
            Liability::BigDragons
        } else {
            Liability::TwelveTiles
        })
    }

    /// The tile kinds the player to move may not discard now (§4.1.4 食換), as
    /// a mask (bit = tile index): right after claiming a pung, the claimed
    /// kind; after a chow, the claimed kind and the kind that would re-form the
    /// same chow with the two tiles from the hand. Empty in any other case, and
    /// if the ban would leave no legal discard (never so in play: such a claim
    /// is not offered).
    pub fn discard_ban(&self) -> u64 {
        if self.phase != Phase::Turn || self.drew {
            return 0;
        }
        let n = self.events.len();
        let Some(&Event::Claim { seat, meld, .. }) = self.events.last() else {
            return 0;
        };
        if seat != self.current || meld.kind == MeldKind::Kong {
            return 0;
        }
        let claimed = self.events[..n - 1].iter().rev().find_map(|e| match *e {
            Event::Discard { tile, .. } => Some(tile),
            _ => None,
        });
        let Some(claimed) = claimed else { return 0 };
        let ban = claim_ban(claimed, meld.kind, meld.tile);
        let hand = &self.hands[seat as usize];
        if hand.kinds().all(|t| ban & kind_bit(t) != 0) {
            return 0;
        }
        ban
    }

    /// The tiles `seat` may not win on from another player because it passed a
    /// win on them since its turn last started (§4.4), in index order. Private to
    /// that seat. Always empty with `RuleSet::passed_win_lock` off.
    pub fn passed_win_lock(&self, seat: usize) -> Vec<Tile> {
        mask_tiles(self.passed_wins[seat])
    }

    /// Whether `seat` is locked out of winning on `tile` from another player
    /// (§4.4). Private to that seat.
    pub fn passed_win_locked(&self, seat: usize, tile: Tile) -> bool {
        !tile.is_bonus() && self.passed_wins[seat] & kind_bit(tile) != 0
    }

    /// How the hand ended.
    pub fn result(&self) -> Option<&HandResult> {
        self.result.as_ref()
    }

    /// Each seat's discards still lying in the river (claimed ones excluded), in
    /// order, with the discarding seat. Public.
    pub fn river(&self) -> Vec<(usize, Tile, bool)> {
        self.river_entries()
            .into_iter()
            .map(|r| (r.seat, r.tile, r.claimed))
            .collect()
    }

    /// Every discard in order, claimed ones included, with whether it came from
    /// the hand or was the tile just drawn (§4.5). Public.
    pub fn river_entries(&self) -> Vec<RiverEntry> {
        let mut out: Vec<RiverEntry> = Vec::new();
        for e in &self.events {
            match *e {
                Event::Discard {
                    seat,
                    tile,
                    from_hand,
                } => out.push(RiverEntry {
                    seat: seat as usize,
                    tile,
                    claimed: false,
                    from_hand,
                }),
                Event::Claim { .. } => {
                    if let Some(last) = out.last_mut() {
                        last.claimed = true;
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// The playing tiles `observer` has not seen: not in their hand, not in any
    /// meld, not in the river. These are the other hands plus the wall.
    pub fn unseen(&self, observer: usize) -> TileCounts {
        let mut c = TileCounts::full_set();
        for t in self.hands[observer].tiles() {
            c.remove(t);
        }
        for melds in &self.melds {
            for m in melds.iter() {
                for t in m.tiles() {
                    c.remove(t);
                }
            }
        }
        for (_, t, claimed) in self.river() {
            if !claimed {
                c.remove(t);
            }
        }
        c
    }

    // ----- Rules helpers. -----

    fn exposed_melds_after_claim(&self, seat: usize) -> usize {
        self.melds[seat].exposed_count() + 1
    }

    fn win_context(&self, seat: usize, tile: Option<Tile>, self_drawn: bool) -> WinContext {
        WinContext {
            seat,
            win_tile: tile,
            self_drawn,
            bonus: self.bonus[seat],
            last_tile: self_drawn && self.drew_last_tile,
            kong_chain: if self_drawn { self.kong_chain } else { 0 },
            robbing_kong: self.phase == Phase::Rob,
            heavenly: self_drawn && seat == DEALER && self.dealer_first_turn,
            earthly: !self_drawn
                && self.phase == Phase::Claim
                && self.discards == 1
                && self.window.is_some_and(|w| w.from as usize == DEALER),
            // #33 人糊: the seat's first turn (with no claim, seat `s` moves first
            // after `s` discards) and no discard claimed yet. Concealed kongs do
            // not end the first go-round (as for 地糊, #30).
            human: self_drawn
                && seat != DEALER
                && self.discards as usize == seat
                && !self.events.iter().any(|e| matches!(e, Event::Claim { .. })),
        }
    }

    /// The score `seat` would get by winning with `tile` from another player,
    /// with its current hand: on a discard (`rob` false; `earthly` for the
    /// dealer's first discard, #30) or by robbing a kong (`rob`, of a concealed
    /// kong if `concealed_kong`). Ignores the passed-win lock.
    fn offer_win_score(
        &self,
        seat: usize,
        tile: Tile,
        rob: bool,
        concealed_kong: bool,
        earthly: bool,
    ) -> Option<Score> {
        let mut c = self.hands[seat];
        if c[tile] >= 4 {
            return None;
        }
        c.add(tile);
        if !is_complete(&c, self.melds[seat].len()) {
            return None;
        }
        // §5.1: only thirteen orphans may rob a concealed kong.
        if rob && concealed_kong && !(self.melds[seat].is_empty() && is_thirteen_orphans(&c)) {
            return None;
        }
        let ctx = WinContext {
            seat,
            win_tile: Some(tile),
            self_drawn: false,
            bonus: self.bonus[seat],
            last_tile: false,
            kong_chain: 0,
            robbing_kong: rob,
            heavenly: false,
            earthly,
            human: false,
        };
        score_win(&c, &self.melds[seat], &ctx, &self.rules).filter(|s| s.meets_minimum(&self.rules))
    }

    /// [`Self::offer_win_score`] in the current window's context (a discard
    /// if no window is open). Ignores the passed-win lock.
    fn claim_win_score_unlocked(&self, seat: usize, tile: Tile) -> Option<Score> {
        let rob = self.phase == Phase::Rob;
        let concealed = rob && self.window.is_some_and(|w| w.concealed_kong);
        let ctx = self.win_context(seat, Some(tile), false);
        self.offer_win_score(seat, tile, rob, concealed, ctx.earthly)
    }

    /// The score `seat` would get by winning with `tile` from another player (on
    /// a discard or by robbing a kong), if it is a legal win: complete, meeting
    /// the minimum, and not locked by a passed win (§4.4).
    fn claim_win_score(&self, seat: usize, tile: Tile) -> Option<Score> {
        if self.passed_win_locked(seat, tile) {
            return None;
        }
        self.claim_win_score_unlocked(seat, tile)
    }

    /// Whether `seat`'s hand wins on `tile` if another player discarded it now
    /// (complete, and meeting the minimum, §6). It ignores the passed-win lock
    /// (§4.4), so it says whether the hand is waiting on `tile`; see
    /// [`Self::passed_win_locked`] for whether the win would be allowed. For
    /// analysis: it reads `seat`'s concealed tiles, so callers must not use it to
    /// decide for another seat.
    pub fn wins_on(&self, seat: usize, tile: Tile) -> bool {
        self.claim_win_score_unlocked(seat, tile).is_some()
    }

    /// The score of a self-drawn win for the player to move, if legal now.
    pub fn self_drawn_score(&self) -> Option<Score> {
        if self.phase != Phase::Turn || !self.drew {
            return None;
        }
        let seat = self.current as usize;
        let c = &self.hands[seat];
        if !is_complete(c, self.melds[seat].len()) {
            return None;
        }
        let ctx = self.win_context(seat, self.last_drawn, true);
        score_win(c, &self.melds[seat], &ctx, &self.rules).filter(|s| s.meets_minimum(&self.rules))
    }

    /// The score `seat` would get by winning on the tile currently being claimed
    /// or robbed.
    pub fn claim_score(&self, seat: usize) -> Option<Score> {
        let w = self.window?;
        self.claim_win_score(seat, w.tile)
    }

    /// The claim-window options for `seat` on the current window's tile, other
    /// than [`Action::Pass`].
    fn window_options(&self, seat: usize, out: &mut Vec<Action>) {
        let Some(w) = self.window else { return };
        if seat == w.from as usize {
            return;
        }
        if self.claim_win_score(seat, w.tile).is_some() {
            out.push(Action::Win);
        }
        // Robbing (§5.2) and the last discard (§4.1.7) allow only a win.
        if self.phase == Phase::Rob || self.wall_remaining() == 0 {
            return;
        }
        let have = self.hands[seat][w.tile];
        // §4.1.4: a pung or chow is offered only if some tile left in the hand
        // may be discarded under the 食換 ban.
        let leaves_a_discard = |used: &[Tile], kind: MeldKind, low: Tile| {
            let mut rest = self.hands[seat];
            for &t in used {
                rest.remove(t);
            }
            let ban = claim_ban(w.tile, kind, low);
            let any = rest.kinds().any(|t| ban & kind_bit(t) == 0);
            any
        };
        if have >= 2 && leaves_a_discard(&[w.tile, w.tile], MeldKind::Pung, w.tile) {
            out.push(Action::Pung);
        }
        if have >= 3 {
            out.push(Action::ClaimKong);
        }
        if seat == (w.from as usize + 1) % 4 && w.tile.is_suited() {
            for start in -2i8..=0 {
                let tiles: Option<Vec<Tile>> = (0..3).map(|k| w.tile.offset(start + k)).collect();
                if let Some(tiles) = tiles {
                    if tiles
                        .iter()
                        .all(|&t| t == w.tile || self.hands[seat][t] > 0)
                    {
                        let used: Vec<Tile> =
                            tiles.iter().copied().filter(|&t| t != w.tile).collect();
                        if leaves_a_discard(&used, MeldKind::Chow, tiles[0]) {
                            out.push(Action::Chow(tiles[0]));
                        }
                    }
                }
            }
        }
    }

    fn has_window_options(&self, seat: usize) -> bool {
        let mut v = Vec::new();
        self.window_options(seat, &mut v);
        !v.is_empty()
    }

    // ----- Transitions. -----

    /// Places a drawn bonus tile for `seat` (§5.3) and checks the flower wins
    /// (#31, #32). Returns `true` if that ended the hand or paused it for the
    /// flower choice.
    fn place_bonus(&mut self, seat: usize, tile: Tile) -> bool {
        self.record_bonus(seat, tile);
        self.flower_check(seat, true)
    }

    fn record_bonus(&mut self, seat: usize, tile: Tile) {
        self.bonus[seat] |= bit(tile);
        self.events.push(Event::Bonus {
            seat: seat as u8,
            tile,
        });
    }

    /// The flower wins (§7.5): a seat holding all eight bonus tiles wins 大花糊
    /// (#31) at once; a seat that has just placed its seventh chooses between
    /// 花糊 (#32) and playing on (the flower phase, §7.5.1). `mid_draw`: the
    /// tile came from a draw (else from the deal's set-aside). Nobody else wins
    /// on another seat's bonus tile. Returns `true` if the hand ended or paused.
    fn flower_check(&mut self, seat: usize, mid_draw: bool) -> bool {
        if !self.rules.flowers {
            return false;
        }
        match self.bonus[seat].count_ones() {
            8 => {
                let score = Score::flower_win_in(
                    self.bonus[seat],
                    mid_draw && self.front == self.back,
                    self.kong_chain,
                    &self.rules,
                )
                .expect("eight bonus tiles");
                self.finish_flower_win(seat, score);
                true
            }
            7 => {
                self.phase = Phase::Flower;
                self.current = seat as u8;
                self.window = None;
                self.flower_mid_draw = mid_draw;
                true
            }
            _ => false,
        }
    }

    /// A flower win, paid like a self-drawn win by all three others (§8.2).
    fn finish_flower_win(&mut self, seat: usize, score: Score) {
        self.finish(vec![NewWin {
            seat,
            score,
            self_drawn: true,
            from: None,
            win_tile: None,
        }]);
    }

    /// The flower choice (§7.5.1): take 花糊, or replace the seventh bonus tile
    /// and carry on with the draw or the deal it interrupted.
    fn apply_flower(&mut self, action: Action) {
        let seat = self.current as usize;
        match action {
            Action::SelfDrawnWin => {
                let score = self.flower_score().expect("seven bonus tiles");
                self.finish_flower_win(seat, score);
            }
            Action::Pass => {
                self.phase = Phase::Turn;
                if self.flower_mid_draw && !self.draw(seat, true) {
                    return;
                }
                if self.deal.is_some() {
                    self.run_deal();
                }
            }
            _ => panic!("{action} is not a flower choice"),
        }
    }

    /// Draws a playing tile for `seat`, replacing bonus tiles. Returns `false` if
    /// the hand ended (wall exhausted, or a bonus-tile limit hand).
    fn draw(&mut self, seat: usize, from_back: bool) -> bool {
        let mut replacement = from_back;
        loop {
            if self.front == self.back {
                self.exhaustive_draw();
                return false;
            }
            let tile = if replacement {
                self.back -= 1;
                self.wall[self.back as usize]
            } else {
                self.front += 1;
                self.wall[self.front as usize - 1]
            };
            self.events.push(Event::Draw {
                seat: seat as u8,
                replacement,
            });
            if tile.is_bonus() {
                if self.place_bonus(seat, tile) {
                    return false;
                }
                replacement = true;
                continue;
            }
            self.hands[seat].add(tile);
            self.last_drawn = Some(tile);
            self.drew_last_tile = self.front == self.back;
            return true;
        }
    }

    fn exhaustive_draw(&mut self) {
        self.events.push(Event::ExhaustiveDraw);
        self.deal = None;
        self.phase = Phase::Over;
        self.window = None;
        self.result = Some(HandResult {
            wins: Vec::new(),
            deltas: [0; 4],
        });
    }

    /// Starts `seat`'s turn with a draw from the front (§4.1).
    fn start_turn(&mut self, seat: usize) {
        self.turn = seat as u8;
        self.current = seat as u8;
        self.phase = Phase::Turn;
        self.window = None;
        self.kong_chain = 0;
        self.drew = true;
        self.drew_last_tile = false;
        // §4.4: a new turn ends the seat's passed-win lock.
        self.passed_wins[seat] = 0;
        self.draw(seat, false);
    }

    /// After a kong: the replacement draw, then the same player continues (§5).
    fn kong_replacement(&mut self, seat: usize) {
        self.kong_chain += 1;
        self.turn = seat as u8;
        self.current = seat as u8;
        self.phase = Phase::Turn;
        self.window = None;
        self.drew = true;
        self.draw(seat, true);
    }

    /// Opens a claim or rob window on `tile`, or returns `false` if no seat has
    /// anything to declare.
    fn open_window(&mut self, phase: Phase, tile: Tile, from: usize, concealed_kong: bool) -> bool {
        self.phase = phase;
        self.window = Some(Window {
            tile,
            from: from as u8,
            pending: 0,
            declared: [None; 4],
            concealed_kong,
        });
        let mut pending = 0u8;
        for k in 1..4 {
            let seat = (from + k) % 4;
            if self.has_window_options(seat) {
                pending |= 1 << seat;
            }
        }
        if pending == 0 {
            self.window = None;
            return false;
        }
        let w = self.window.as_mut().expect("window just opened");
        w.pending = pending;
        self.current = Self::first_pending(pending, from) as u8;
        true
    }

    /// The first seat in `pending`, in turn order after `from`.
    fn first_pending(pending: u8, from: usize) -> usize {
        (1..4)
            .map(|k| (from + k) % 4)
            .find(|&s| pending & (1 << s) != 0)
            .expect("non-empty")
    }

    fn resolve_window(&mut self) {
        let w = self.window.expect("window open");
        let from = w.from as usize;
        let order: Vec<usize> = (1..4).map(|k| (from + k) % 4).collect();
        let mut winners: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&s| w.declared[s] == Some(Action::Win))
            .collect();
        if self.rules.multiple_winners == MultipleWinners::HeadBump {
            winners.truncate(1);
        }
        if !winners.is_empty() {
            let wins = winners
                .into_iter()
                .map(|s| {
                    let score = self
                        .claim_win_score(s, w.tile)
                        .expect("declared win is legal");
                    NewWin {
                        seat: s,
                        score,
                        self_drawn: false,
                        from: Some(from),
                        win_tile: Some(w.tile),
                    }
                })
                .collect();
            if self.phase == Phase::Rob {
                self.cancel_kong(from, w.tile, w.concealed_kong);
            }
            self.finish(wins);
            return;
        }
        // §4.4: every seat that could have won and did not is locked on this
        // tile until its next turn starts.
        if self.rules.passed_win_lock {
            for &s in &order {
                if w.declared[s].is_some() && self.claim_win_score(s, w.tile).is_some() {
                    self.passed_wins[s] |= kind_bit(w.tile);
                }
            }
        }
        if self.phase == Phase::Rob {
            self.kong_replacement(from);
            return;
        }
        let claim = order
            .iter()
            .find_map(|&s| match w.declared[s] {
                Some(a @ (Action::Pung | Action::ClaimKong)) => Some((s, a)),
                _ => None,
            })
            .or_else(|| {
                order.iter().find_map(|&s| match w.declared[s] {
                    Some(a @ Action::Chow(_)) => Some((s, a)),
                    _ => None,
                })
            });
        match claim {
            Some((seat, action)) => self.make_claim(seat, from, w.tile, action),
            None if self.wall_remaining() == 0 => self.exhaustive_draw(),
            None => self.start_turn((from + 1) % 4),
        }
    }

    /// The kong declarer's tile went to the robber: undo the kong (§5.2).
    fn cancel_kong(&mut self, seat: usize, tile: Tile, concealed: bool) {
        let melds = &mut self.melds[seat];
        let i = melds
            .iter()
            .position(|m| m.tile == tile && m.kind == MeldKind::Kong);
        let i = i.expect("kong being robbed");
        if concealed {
            // Remove the kong; its other three tiles return to the hand.
            let mut kept = MeldList::EMPTY;
            for (j, m) in melds.iter().enumerate() {
                if j != i {
                    kept.push(*m);
                }
            }
            *melds = kept;
            for _ in 0..3 {
                self.hands[seat].add(tile);
            }
        } else {
            melds.items[i].kind = MeldKind::Pung;
        }
    }

    fn make_claim(&mut self, seat: usize, from: usize, tile: Tile, action: Action) {
        let meld = match action {
            Action::Pung => {
                self.hands[seat][tile] -= 2;
                Meld::exposed(MeldKind::Pung, tile, from)
            }
            Action::ClaimKong => {
                self.hands[seat][tile] -= 3;
                Meld::exposed(MeldKind::Kong, tile, from)
            }
            Action::Chow(low) => {
                for k in 0..3 {
                    let t = low.offset(k).expect("valid chow");
                    if t != tile {
                        self.hands[seat].remove(t);
                    }
                }
                Meld::exposed(MeldKind::Chow, low, from)
            }
            _ => unreachable!("not a meld claim"),
        };
        self.lay_claim(seat, from, tile, action, meld);
        if action == Action::ClaimKong {
            self.kong_chain = 0;
            self.kong_replacement(seat);
        } else {
            self.turn = seat as u8;
            self.current = seat as u8;
            self.phase = Phase::Turn;
            self.window = None;
            self.kong_chain = 0;
            self.drew = false;
            self.drew_last_tile = false;
        }
    }

    /// The public side of a claim: the meld on the table, who is liable, the log.
    fn lay_claim(&mut self, seat: usize, from: usize, tile: Tile, action: Action, meld: Meld) {
        // §4.4: the claimer's turn starts, which ends its passed-win lock.
        self.passed_wins[seat] = 0;
        // §8.3: a later liability replaces an earlier one.
        if self.rules.twelve_tile_liability && self.exposed_melds_after_claim(seat) == 4 {
            // §8.3.3: none when the fourth set is a pung of a tile the claimer
            // itself discarded earlier in the hand.
            let own_tile = action == Action::Pung
                && self.events.iter().any(|e| {
                    matches!(*e, Event::Discard { seat: p, tile: t, .. }
                        if p as usize == seat && t == tile)
                });
            if !own_tile {
                self.liable[seat] = Some(from as u8);
                self.dragon_liable &= !(1 << seat);
            }
        }
        // §8.3.4 包大三元: feeding the third dragon pung (or kong).
        if matches!(action, Action::Pung | Action::ClaimKong)
            && tile.is_dragon()
            && self.melds[seat]
                .iter()
                .filter(|m| m.is_pung_like() && m.tile.is_dragon())
                .count()
                == 2
        {
            self.liable[seat] = Some(from as u8);
            self.dragon_liable |= 1 << seat;
        }
        self.melds[seat].push(meld);
        self.events.push(Event::Claim {
            seat: seat as u8,
            from: from as u8,
            meld,
        });
    }

    /// Ends the hand with the given wins and settles payment (§8).
    fn finish(&mut self, wins: Vec<NewWin>) {
        let robbed = self.phase == Phase::Rob;
        self.deal = None;
        let mut deltas = [0i32; 4];
        let mut records = Vec::new();
        for NewWin {
            seat,
            score,
            self_drawn,
            from,
            win_tile,
        } in wins
        {
            let share = self.rules.points(score.faan) as i32;
            let mut paid_by = [0i32; 4];
            // §8.3 covers only a self-drawn win with tiles (十二張落地包自摸): on a
            // discard the discarder pays 2 shares as in §8.2 (the maker of a robbed
            // kong 3), and a flower win is always paid by all three others.
            // §8.3.4: 包大三元 does not cover a win on a kong's replacement tile.
            let kong_win = self.kong_chain > 0 && self.dragon_liable & (1 << seat) != 0;
            let liable = if score.is_flower_win() || !self_drawn || kong_win {
                None
            } else {
                self.liable[seat].map(usize::from)
            };
            let liable_kind = liable.and_then(|_| self.liability_kind(seat));
            match (liable, self_drawn, from) {
                (Some(l), _, _) => paid_by[l] = 3 * share,
                (None, true, _) => {
                    for (p, paid) in paid_by.iter_mut().enumerate() {
                        if p != seat {
                            *paid = share;
                        }
                    }
                }
                // §8.2 (ADR 0005): the discarder pays 2 shares; a robbed kong's
                // maker pays the whole self-draw, 3.
                (None, false, Some(f)) => {
                    let shares = if robbed {
                        crate::rules::ROBBED_KONG_SHARES
                    } else {
                        crate::rules::DISCARD_SHARES
                    };
                    paid_by[f] = shares as i32 * share
                }
                (None, false, None) => unreachable!("a claimed win has a source"),
            }
            for p in 0..4 {
                deltas[p] -= paid_by[p];
                deltas[seat] += paid_by[p];
            }
            self.events.push(Event::Win { seat: seat as u8 });
            records.push(WinRecord {
                seat,
                score,
                self_drawn,
                from,
                win_tile,
                paid_by,
                liable,
                liable_kind,
                robbed,
            });
        }
        self.phase = Phase::Over;
        self.window = None;
        self.result = Some(HandResult {
            wins: records,
            deltas,
        });
    }

    fn apply_turn(&mut self, action: Action) {
        let seat = self.current as usize;
        match action {
            Action::SelfDrawnWin => {
                let score = self.self_drawn_score().expect("legal self-drawn win");
                let tile = self.last_drawn;
                self.finish(vec![NewWin {
                    seat,
                    score,
                    self_drawn: true,
                    from: None,
                    win_tile: tile,
                }]);
            }
            Action::ConcealedKong(t) => {
                self.hands[seat][t] -= 4;
                self.melds[seat].push(Meld::concealed_kong(t));
                self.events.push(Event::ConcealedKong {
                    seat: seat as u8,
                    tile: t,
                });
                self.dealer_first_turn = false;
                if !self.open_window(Phase::Rob, t, seat, true) {
                    self.kong_replacement(seat);
                }
            }
            Action::AddedKong(t) => {
                self.hands[seat].remove(t);
                let melds = &mut self.melds[seat];
                let i = melds
                    .iter()
                    .position(|m| m.kind == MeldKind::Pung && m.tile == t)
                    .expect("pung to add to");
                melds.items[i].kind = MeldKind::Kong;
                self.events.push(Event::AddedKong {
                    seat: seat as u8,
                    tile: t,
                });
                self.dealer_first_turn = false;
                if !self.open_window(Phase::Rob, t, seat, false) {
                    self.kong_replacement(seat);
                }
            }
            Action::Discard(t) => {
                self.hands[seat].remove(t);
                // §4.5: 摸打 when the tile thrown is the one just drawn this turn
                // (counts cannot tell copies apart, so throwing a tile of the
                // drawn kind counts as 摸打); otherwise 入章.
                let from_hand = !(self.drew && self.last_drawn == Some(t));
                self.events.push(Event::Discard {
                    seat: seat as u8,
                    tile: t,
                    from_hand,
                });
                self.discards += 1;
                self.dealer_first_turn = false;
                self.kong_chain = 0;
                self.drew = false;
                if !self.open_window(Phase::Claim, t, seat, false) {
                    if self.wall_remaining() == 0 {
                        self.exhaustive_draw();
                    } else {
                        self.start_turn((seat + 1) % 4);
                    }
                }
            }
            _ => panic!("{action} is not a turn action"),
        }
    }

    fn apply_declaration(&mut self, action: Action) {
        let seat = self.current as usize;
        let w = self.window.as_mut().expect("window open");
        w.declared[seat] = Some(action);
        w.pending &= !(1 << seat);
        if w.pending == 0 {
            self.resolve_window();
        } else {
            self.current = Self::first_pending(w.pending, w.from as usize) as u8;
        }
    }
}

impl State {
    /// `seat`'s passed-win lock (§4.4) as it follows from its current hand and
    /// the public log: every tile another player discarded, or declared a kong
    /// of, since `seat` last acted, on which this hand would have been offered a
    /// win. The hand ending at the first win means each such offer was passed.
    /// The tile of a window still open is not passed yet. Exact for a state
    /// played from the deal; a state from a position has no kong events in its
    /// log, so a passed robbing win there is missed.
    fn passed_wins_from_log(&self, seat: usize) -> u64 {
        if !self.rules.passed_win_lock {
            return 0;
        }
        let first_discard = self
            .events
            .iter()
            .position(|e| matches!(e, Event::Discard { .. }));
        let mut end = self.events.len();
        if let (Some(w), Some(last)) = (self.window, self.events.last()) {
            let open = match *last {
                Event::Discard { seat: p, tile, .. } => {
                    self.phase == Phase::Claim && (p, tile) == (w.from, w.tile)
                }
                Event::ConcealedKong { seat: p, tile } | Event::AddedKong { seat: p, tile } => {
                    self.phase == Phase::Rob && (p, tile) == (w.from, w.tile)
                }
                _ => false,
            };
            end -= open as usize;
        }
        let me = seat as u8;
        let mut mask = 0u64;
        for (i, e) in self.events[..end].iter().enumerate().rev() {
            let offer = match *e {
                Event::Draw { seat: p, .. }
                | Event::Discard { seat: p, .. }
                | Event::Claim { seat: p, .. }
                | Event::ConcealedKong { seat: p, .. }
                | Event::AddedKong { seat: p, .. }
                    if p == me =>
                {
                    break;
                }
                Event::Discard { seat: p, tile, .. } => {
                    let earthly = Some(i) == first_discard && p as usize == DEALER;
                    Some((tile, false, false, earthly))
                }
                Event::AddedKong { tile, .. } => Some((tile, true, false, false)),
                Event::ConcealedKong { tile, .. } => Some((tile, true, true, false)),
                _ => None,
            };
            if let Some((tile, rob, concealed, earthly)) = offer {
                if self
                    .offer_win_score(seat, tile, rob, concealed, earthly)
                    .is_some()
                {
                    mask |= kind_bit(tile);
                }
            }
        }
        mask
    }

    /// Everything hidden from `observer`, sorted (the other concealed hands and
    /// the undrawn wall, which may contain bonus tiles), and each seat's number
    /// of concealed tiles (0 for the observer). Sorting makes anything built from
    /// it depend only on what the observer knows, not on the real arrangement.
    pub fn hidden_pool(&self, observer: usize) -> (Vec<Tile>, [usize; 4]) {
        let mut pool: Vec<Tile> = self.wall().to_vec();
        let mut sizes = [0usize; 4];
        for seat in (0..4).filter(|&p| p != observer) {
            sizes[seat] = self.hands[seat].total();
            pool.extend(self.hands[seat].tiles());
        }
        pool.sort();
        (pool, sizes)
    }

    /// A copy in which the tile the player to move just drew is `tile` instead
    /// (plan 2026-11-16 Task 40b, draw luck), through [`State::with_hand`]: the
    /// real draw goes back where `tile` was hidden. `None` unless this turn began
    /// with a draw, or if `tile` is a bonus tile or none is hidden from the mover.
    pub fn with_drawn(&self, tile: Tile) -> Option<State> {
        let drawn = self.last_drawn()?;
        if tile.is_bonus() {
            return None;
        }
        let mut hand = self.hands[self.current as usize];
        hand.remove(drawn);
        hand.add(tile);
        self.with_hand(hand, Some(tile))
    }

    /// A copy in which the player to move, on their turn, holds `hand` (as many
    /// concealed tiles as now) instead (plan 2026-11-16 Task 40b: other starting
    /// hands). Each tile that comes into the hand leaves the undrawn wall (or, if
    /// none is left there, another seat's concealed hand) and a tile that leaves
    /// the hand takes its place, so every tile is still in play once and
    /// everything public stays the same. `drawn` is the tile of `hand` drawn this
    /// turn and must be given exactly when the turn began with a draw. `None` if
    /// the hand cannot be built from the mover's tiles and those hidden from them.
    pub fn with_hand(&self, hand: TileCounts, drawn: Option<Tile>) -> Option<State> {
        if self.phase != Phase::Turn {
            return None;
        }
        let seat = self.current as usize;
        let old = self.hands[seat];
        if hand.total() != old.total() {
            return None;
        }
        match (self.last_drawn(), drawn) {
            (Some(_), Some(d)) if !d.is_bonus() && hand[d] > 0 => {}
            (None, None) => {}
            _ => return None,
        }
        let mut s = self.clone();
        let mut incoming = Vec::new();
        let mut outgoing = Vec::new();
        for t in Tile::all_kinds() {
            let (now, was) = (hand[t], old[t]);
            incoming.extend(std::iter::repeat_n(t, now.saturating_sub(was) as usize));
            outgoing.extend(std::iter::repeat_n(t, was.saturating_sub(now) as usize));
        }
        for (inc, out) in incoming.into_iter().zip(outgoing) {
            if let Some(i) = (s.front as usize..s.back as usize).find(|&i| s.wall[i] == inc) {
                s.wall[i] = out;
            } else {
                let other = (0..4).find(|&p| p != seat && s.hands[p][inc] > 0)?;
                s.hands[other].remove(inc);
                s.hands[other].add(out);
            }
        }
        // Another seat's passed-win lock follows from its hand and the log.
        for p in (0..4).filter(|&p| p != seat) {
            s.passed_wins[p] = s.passed_wins_from_log(p);
        }
        s.hands[seat] = hand;
        if drawn.is_some() {
            s.last_drawn = drawn;
        }
        Some(s)
    }

    /// A copy in which the tiles hidden from `observer` are re-dealt: the other
    /// seats get `hands` (the observer's entry is ignored) and the undrawn wall
    /// becomes `wall`, in draw order. Other seats' pending claim declarations are
    /// forgotten and asked again, as their options may have changed.
    ///
    /// # Panics
    /// Panics unless the hands have the right sizes and, together with `wall`,
    /// contain exactly the tiles of [`State::hidden_pool`].
    pub fn redeal(&self, observer: usize, hands: &[TileCounts; 4], wall: Vec<Tile>) -> State {
        let (pool, sizes) = self.hidden_pool(observer);
        let mut given = wall.clone();
        for seat in (0..4).filter(|&p| p != observer) {
            assert_eq!(hands[seat].total(), sizes[seat], "seat {seat} hand size");
            given.extend(hands[seat].tiles());
        }
        given.sort();
        assert_eq!(given, pool, "redeal must use exactly the hidden tiles");
        let mut s = self.clone();
        for seat in (0..4).filter(|&p| p != observer) {
            s.hands[seat] = hands[seat];
        }
        // Another seat's passed-win lock is hidden, but it follows from its hand
        // and the public log: re-derive it for the new hands.
        for seat in (0..4).filter(|&p| p != observer) {
            s.passed_wins[seat] = s.passed_wins_from_log(seat);
        }
        let start = s.front as usize;
        s.wall[start..s.back as usize].copy_from_slice(&wall);
        // The player to move's last draw is only known to them.
        if s.current as usize != observer {
            s.last_drawn = None;
        }
        if let Some(mut w) = s.window {
            let from = w.from as usize;
            let mut pending = 0u8;
            for seat in (0..4).filter(|&p| p != from) {
                if seat == observer && w.pending & (1 << seat) == 0 {
                    continue; // the observer's own declaration is kept
                }
                w.declared[seat] = None;
                s.window = Some(w);
                if s.has_window_options(seat) {
                    pending |= 1 << seat;
                }
            }
            w.pending = pending;
            s.window = Some(w);
            if pending == 0 {
                s.resolve_window();
            } else if pending & (1 << observer) != 0 {
                s.current = observer as u8;
            } else {
                s.current = Self::first_pending(pending, from) as u8;
            }
        }
        s
    }
}

impl Game for State {
    type Action = Action;

    fn num_players(&self) -> usize {
        4
    }

    fn current_player(&self) -> Option<Player> {
        (self.phase != Phase::Over).then_some(self.current as usize)
    }

    fn legal_actions(&self, out: &mut Vec<Action>) {
        out.clear();
        let seat = self.current as usize;
        match self.phase {
            Phase::Over => {}
            Phase::Turn => {
                if self.self_drawn_score().is_some() {
                    out.push(Action::SelfDrawnWin);
                }
                let hand = &self.hands[seat];
                if self.wall_remaining() > 0 {
                    for t in hand.kinds() {
                        if hand[t] == 4 {
                            out.push(Action::ConcealedKong(t));
                        }
                    }
                    for m in self.melds[seat].iter() {
                        if m.kind == MeldKind::Pung && hand[m.tile] > 0 {
                            out.push(Action::AddedKong(m.tile));
                        }
                    }
                }
                let ban = self.discard_ban();
                out.extend(
                    hand.kinds()
                        .filter(|&t| ban & kind_bit(t) == 0)
                        .map(Action::Discard),
                );
            }
            Phase::Claim | Phase::Rob => {
                self.window_options(seat, out);
                out.push(Action::Pass);
            }
            Phase::Flower => {
                out.push(Action::SelfDrawnWin);
                out.push(Action::Pass);
            }
        }
    }

    fn apply(&mut self, action: Action) {
        debug_assert!(
            self.legal_actions_vec().contains(&action),
            "illegal {action}"
        );
        match self.phase {
            Phase::Turn => self.apply_turn(action),
            Phase::Claim | Phase::Rob => self.apply_declaration(action),
            Phase::Flower => self.apply_flower(action),
            Phase::Over => panic!("the hand is over"),
        }
    }

    fn outcome(&self) -> Option<Outcome> {
        let r = self.result.as_ref()?;
        Some(Outcome {
            scores: r.deltas.iter().map(|&d| d as f64).collect(),
            winners: r.wins.iter().map(|w| w.seat).collect(),
        })
    }

    fn max_abs_score(&self) -> f64 {
        self.rules.max_abs_score()
    }

    fn determinize<R: Rng + ?Sized>(&self, observer: Player, rng: &mut R) -> State {
        if self.phase == Phase::Over {
            return self.clone();
        }
        let (mut pool, sizes) = self.hidden_pool(observer);
        pool.shuffle(rng);
        // Bonus tiles cannot be in a hand: deal playing tiles to the hands first.
        let (mut playing, bonus): (Vec<Tile>, Vec<Tile>) =
            pool.into_iter().partition(|t| !t.is_bonus());
        let mut hands = [TileCounts::new(); 4];
        for seat in (0..4).filter(|&p| p != observer) {
            for _ in 0..sizes[seat] {
                hands[seat].add(playing.pop().expect("enough hidden tiles"));
            }
        }
        let mut wall = playing;
        wall.extend(bonus);
        wall.shuffle(rng);
        self.redeal(observer, &hands, wall)
    }
}

impl fmt::Debug for State {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "State {{ phase: {:?}, current: {}, wall: {} }}",
            self.phase,
            self.current,
            self.wall_remaining()
        )?;
        for seat in 0..4 {
            writeln!(
                f,
                "  {seat}: {} {:?} bonus {:08b}",
                self.hands[seat], self.melds[seat], self.bonus[seat]
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_codes_round_trip() {
        for code in 0..NUM_ACTION_CODES as u16 {
            let a = Action::from_code(code).unwrap();
            assert_eq!(a.code(), code);
        }
        assert_eq!(Action::from_code(NUM_ACTION_CODES as u16), None);
    }
}
