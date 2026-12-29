//! Faan-aware shanten: how far a hand is from a complete hand that scores at
//! least the minimum (§6), not merely from any complete hand.
//!
//! A **target** fixes a plan for the finished hand: which tiles it may use (any,
//! a half or full flush of one suit, or honours only), which meld shapes
//! ([`Structure`]), and which scoring pungs it must contain (dragons, the seat
//! wind, the prevailing wind). Each target has a *guaranteed* faan: what the
//! plan scores before anything lucky happens (self-draw, last tile, …), including
//! 門前清 if the hand is still concealed and flowers already held. Only targets
//! whose guaranteed faan *without flowers* reaches the minimum count, since bonus
//! tiles do not count toward it (§6). The hand's faan-aware shanten
//! is the smallest shanten among them.
//!
//! This is a lower bound on value and an estimate of distance: it does not try
//! every pattern combination (for example, it never plans on 自摸), so a hand can
//! sometimes win sooner than it predicts.

#[cfg(test)]
use crate::shanten::standard_shanten;
use crate::shanten::{
    group_frontier, hand_code, orphans_shanten, shanten_of, touching, Frontier, Structure, FIVES,
    ORPHANS,
};
use mahjong_hk::faan;
use mahjong_hk::{Meld, MeldKind, RuleSet};
use mahjong_tiles::{Suit, Tile, TileCounts};
use std::cell::RefCell;
use std::rc::Rc;

/// What one player knows about their own hand.
#[derive(Clone, Copy, Debug)]
pub struct HandView<'a> {
    /// Concealed tiles.
    pub concealed: &'a TileCounts,
    /// Melds on the table.
    pub melds: &'a [Meld],
    /// The player's seat.
    pub seat: usize,
    /// Bonus tiles held (bit mask, see [`mahjong_hk::WinContext::bonus`]).
    pub bonus: u8,
    /// Tiles the player has not seen (still obtainable).
    pub unseen: &'a TileCounts,
}

/// Which tiles a target hand may contain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SuitPlan {
    /// Any tiles.
    Mixed,
    /// One suit plus honours (#16).
    HalfFlush(Suit),
    /// One suit only (#17).
    FullFlush(Suit),
    /// Honours only (#23, a limit hand).
    Honours,
    /// Thirteen orphans (#25, a limit hand).
    Orphans,
}

impl SuitPlan {
    fn allows(self, t: Tile) -> bool {
        match self {
            SuitPlan::Mixed => true,
            SuitPlan::HalfFlush(s) => t.is_honour() || t.suit() == Some(s),
            SuitPlan::FullFlush(s) => t.suit() == Some(s),
            SuitPlan::Honours => t.is_honour(),
            SuitPlan::Orphans => t.is_terminal_or_honour(),
        }
    }
}

/// A plan for the finished hand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub plan: SuitPlan,
    pub structure: Structure,
    /// Scoring pungs the plan must contain.
    pub pungs: Vec<Tile>,
    /// Faan the plan guarantees (capped).
    pub faan: u8,
    /// Whether the plan is a limit hand.
    pub limit: bool,
}

/// The result of [`faan_shanten`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaanShanten {
    /// Exchanges to a ready hand that meets the minimum (`-1` = complete).
    /// [`UNREACHABLE`] if no target is feasible.
    pub shanten: i8,
    /// The best target (smallest shanten, then highest faan).
    pub target: Option<Target>,
}

/// Shanten value used when no feasible target exists.
pub const UNREACHABLE: i8 = 20;

fn melds_fit(melds: &[Meld], plan: SuitPlan, structure: Structure) -> bool {
    melds.iter().all(|m| {
        m.kinds().all(|t| plan.allows(t))
            && match structure {
                Structure::Any => true,
                Structure::AllPungs => m.is_pung_like(),
                Structure::AllChows => m.kind == MeldKind::Chow,
            }
    })
}

/// Guaranteed faan of a plan for this player (capped; `None` if below minimum).
/// `flowers` is the faan of the bonus tiles held ([`flower_faan`]) and
/// `concealed` whether every meld is concealed; both are the same for every
/// target of a hand, so the caller works them out once. `extra` is faan the
/// plan adds beyond these rules (the route bots' 自摸 on all chows).
#[allow(clippy::too_many_arguments)]
fn guaranteed_faan(
    view: &HandView,
    plan: SuitPlan,
    structure: Structure,
    pungs: &[Tile],
    rules: &RuleSet,
    flowers: u32,
    concealed: bool,
    extra: u32,
) -> Option<(u8, bool)> {
    if matches!(plan, SuitPlan::Honours | SuitPlan::Orphans) {
        return Some((rules.faan_cap, true));
    }
    let mut f: u32 = extra;
    if concealed {
        f += 1;
    }
    f += match plan {
        SuitPlan::HalfFlush(_) => 3,
        SuitPlan::FullFlush(_) => 7,
        _ => 0,
    };
    f += match structure {
        Structure::AllPungs => 3,
        Structure::AllChows => 1,
        Structure::Any => 0,
    };
    let dragons = pungs.iter().filter(|t| t.is_dragon()).count();
    f += if dragons == 3 { 8 } else { dragons as u32 };
    for &t in pungs.iter().filter(|t| t.is_wind()) {
        f += (t == Tile::wind(view.seat)) as u32 + (t == Tile::wind(rules.prevailing_wind)) as u32;
    }
    (f >= rules.min_faan as u32).then(|| ((f + flowers).min(rules.faan_cap as u32) as u8, false))
}

/// Faan of the bonus tiles held. They add faan but do not count toward the
/// minimum (§6).
fn flower_faan(view: &HandView, rules: &RuleSet) -> u32 {
    faan::flower_faan(view.bonus, view.seat, rules)
}

/// The most scoring pungs a target can plan: three dragons and two value winds.
const MAX_PUNGS: usize = 5;

/// A short list of tiles on the stack (the targets' pungs), so that
/// [`faan_shanten`], which runs hundreds of times per encoded position, does not
/// allocate.
#[derive(Clone, Copy)]
struct Tiles {
    tiles: [Tile; MAX_PUNGS],
    len: usize,
}

impl Tiles {
    fn new() -> Tiles {
        Tiles {
            tiles: [Tile::WHITE; MAX_PUNGS],
            len: 0,
        }
    }
    fn push(&mut self, t: Tile) {
        self.tiles[self.len] = t;
        self.len += 1;
    }
    fn as_slice(&self) -> &[Tile] {
        &self.tiles[..self.len]
    }
}

/// What a plan leaves of the honours: the counts it may still shape, with the
/// planned pungs set aside.
struct Honours {
    /// Their code ([`crate::shanten::code_of`]) and number.
    code: u32,
    held: usize,
    /// The melds on the table and planned together.
    melds: usize,
    /// The tiles the planned pungs still miss.
    missing: i8,
}

/// The work the plans of one hand share: the frontier of each suit under each
/// structure, filled in when first needed.
struct PlanShanten<'v, 'a> {
    view: &'v HandView<'a>,
    /// Each suit's code and the honours', and the tiles held in each.
    codes: [u32; 4],
    held: [usize; 4],
    /// `[structure][suit]`.
    suits: [[Option<Frontier>; 3]; 3],
    /// `[structure]`: the three suits combined (the mixed plan).
    mixed: [Option<Frontier>; 3],
}

impl<'v, 'a> PlanShanten<'v, 'a> {
    fn new(view: &'v HandView<'a>) -> Self {
        PlanShanten {
            view,
            codes: std::array::from_fn(|g| hand_code(view.concealed, g)),
            held: held(view.concealed),
            suits: [[None; 3]; 3],
            mixed: [None; 3],
        }
    }

    /// The honours under a plan with these `pungs` still to be made, or `None`
    /// if it is impossible.
    fn honours(&self, plan: SuitPlan, pungs: &[Tile]) -> Option<Honours> {
        // Honours are allowed by every plan here except a full flush.
        let (code, held) = match plan {
            SuitPlan::FullFlush(_) => (0, 0),
            _ => (self.codes[3], self.held[3]),
        };
        let mut left = Honours {
            code,
            held,
            melds: self.view.melds.len() + pungs.len(),
            missing: 0,
        };
        for &t in pungs {
            debug_assert!(t.is_honour() && plan.allows(t), "scoring pungs are honours");
            let copy = FIVES[t.index() as usize - 27];
            let take = (left.code / copy % 5).min(3);
            let missing = 3 - take as u8;
            if self.view.unseen[t] < missing {
                return None;
            }
            left.code -= take * copy;
            left.held -= take as usize;
            left.missing += missing as i8;
        }
        (left.melds <= 4).then_some(left)
    }

    fn suit(&mut self, structure: Structure, suit: Suit) -> Frontier {
        let code = self.codes[suit as usize];
        *self.suits[structure as usize][suit as usize]
            .get_or_insert_with(|| group_frontier(code, false, structure))
    }

    /// The combined frontier of the suit tiles the plan keeps, and their number.
    fn suits_of(&mut self, plan: SuitPlan, structure: Structure) -> (Frontier, usize) {
        match plan {
            SuitPlan::Mixed => {
                let f = match self.mixed[structure as usize] {
                    Some(f) => f,
                    None => {
                        let [a, b, c] = Suit::ALL.map(|s| self.suit(structure, s));
                        let f = a.combine(b).combine(c);
                        self.mixed[structure as usize] = Some(f);
                        f
                    }
                };
                (f, self.held[..3].iter().sum())
            }
            SuitPlan::HalfFlush(s) | SuitPlan::FullFlush(s) => {
                (self.suit(structure, s), self.held[s as usize])
            }
            SuitPlan::Honours | SuitPlan::Orphans => (Frontier::ZERO, 0),
        }
    }

    /// Shanten toward one plan, or `None` if the plan is impossible.
    ///
    /// The same as [`standard_shanten`] on the hand with the tiles the plan
    /// forbids taken out and the planned pungs set aside (the pungs are all
    /// honours, so only the honour group changes from target to target).
    fn get(&mut self, plan: SuitPlan, structure: Structure, pungs: &[Tile]) -> Option<i8> {
        let melds = self.view.melds;
        if !melds_fit(melds, plan, structure) || plan == SuitPlan::Orphans && !melds.is_empty() {
            return None;
        }
        let mut to_make = Tiles::new();
        for &t in pungs.iter().filter(|&&t| !on_table(melds, t)) {
            to_make.push(t);
        }
        self.toward(plan, structure, to_make.as_slice())
    }

    /// [`PlanShanten::get`] for a plan that the melds fit, with the `pungs` that
    /// are not on the table yet.
    fn toward(&mut self, plan: SuitPlan, structure: Structure, pungs: &[Tile]) -> Option<i8> {
        if plan == SuitPlan::Orphans {
            return Some(orphans_shanten(self.view.concealed));
        }
        let left = self.honours(plan, pungs)?;
        let (suits, held) = self.suits_of(plan, structure);
        let f = group_frontier(left.code, true, structure).combine(suits);
        // The tiles the plan keeps (see `shanten_of`: they may leave nothing to pair).
        Some(shanten_of(f, left.melds, held + left.held) + left.missing)
    }

    /// The tiles of `ask`, a copy of which is still unseen, that bring a plan
    /// below `base`, where [`PlanShanten::toward`] puts it without them.
    /// `touch` is [`touching`] of the hand.
    fn lowered(&mut self, x: &Listed, base: i8, ask: u64, touch: u64) -> u64 {
        let hand = self.view.concealed;
        if x.plan == SuitPlan::Orphans {
            // A kind not held yet, or the first pair.
            let pair = ORPHANS.iter().any(|&i| hand.0[i] >= 2);
            let low = ORPHANS.iter().filter(|&&i| hand.0[i] == 0 || !pair);
            return ask & low.fold(0, |m, &i| m | 1 << i);
        }
        let Some(left) = self.honours(x.plan, x.to_make()) else {
            return 0;
        };
        // The groups the plan keeps tiles of, and those tiles.
        let suits = match x.plan {
            SuitPlan::Mixed => 0..3,
            SuitPlan::HalfFlush(s) | SuitPlan::FullFlush(s) => s as usize..s as usize + 1,
            SuitPlan::Honours | SuitPlan::Orphans => 0..0,
        };
        let mut kept = left.held;
        let mut groups = [Frontier::ZERO; 4];
        let mut open = 0u64;
        for s in suits {
            kept += self.held[s];
            groups[s] = self.suit(x.structure, Suit::ALL[s]);
            open |= 0x1FF << (9 * s);
        }
        if !matches!(x.plan, SuitPlan::FullFlush(_)) {
            groups[3] = group_frontier(left.code, true, x.structure);
            open |= HONOURS;
        }
        let ask = ask & open;
        let below = |f| shanten_of(f, left.melds, kept + 1) + left.missing < base;
        let two = [groups[0].combine(groups[1]), groups[2].combine(groups[3])];
        // A tile that touches nothing the plan keeps only adds a leftover tile.
        // Where that is enough, any tile is.
        if below(two[0].combine(two[1])) {
            return ask;
        }
        // A planned pung short of a tile takes it, and misses one less.
        let short = x.to_make().iter().filter(|&&t| hand[t] < 3);
        let mut low = ask & short.fold(0, |m, t| m | 1 << t.index());
        let mut asked = ask & touch & !low;
        while asked != 0 {
            let i = asked.trailing_zeros() as usize;
            asked &= asked - 1;
            let g = i / 9;
            let code = if g < 3 { self.codes[g] } else { left.code };
            let f = group_frontier(code + FIVES[i % 9], g == 3, x.structure);
            let rest = groups[g ^ 1].combine(two[1 - g / 2]);
            low |= (below(rest.combine(f)) as u64) << i;
        }
        low
    }
}

/// The honours, a bit for each tile index.
const HONOURS: u64 = 0x7F << 27;

/// The tiles held of each suit and of the honours.
fn held(hand: &TileCounts) -> [usize; 4] {
    std::array::from_fn(|g| {
        let group = &hand.0[g * 9..(g * 9 + 9).min(34)];
        group.iter().map(|&n| n as usize).sum()
    })
}

/// Whether a pung or kong of `t` is among the melds.
fn on_table(melds: &[Meld], t: Tile) -> bool {
    melds.iter().any(|m| m.is_pung_like() && m.tile == t)
}

/// Shanten toward one plan, or `None` if the plan is impossible (the reference
/// form of [`PlanShanten::get`], kept for its test).
#[cfg(test)]
fn plan_shanten(
    view: &HandView,
    plan: SuitPlan,
    structure: Structure,
    pungs: &[Tile],
) -> Option<i8> {
    if plan == SuitPlan::Orphans {
        return view
            .melds
            .is_empty()
            .then(|| orphans_shanten(view.concealed));
    }
    if !melds_fit(view.melds, plan, structure) {
        return None;
    }
    let mut hand = TileCounts::new();
    for t in view.concealed.kinds().filter(|&t| plan.allows(t)) {
        hand[t] = view.concealed[t];
    }
    let mut melds = view.melds.len();
    let mut extra = 0i8;
    for &t in pungs {
        if view.melds.iter().any(|m| m.is_pung_like() && m.tile == t) {
            continue;
        }
        let take = hand[t].min(3);
        let missing = 3 - take;
        if view.unseen[t] < missing {
            return None;
        }
        hand[t] -= take;
        melds += 1;
        extra += missing as i8;
    }
    if melds > 4 {
        return None;
    }
    Some(standard_shanten(&hand, melds, structure) + extra)
}

/// The scoring tiles worth planning a pung of: dragons and the two value winds
/// already held at least `min_copies` times (`optional`), or already pung'ed on
/// the table (`fixed`). Returns `(fixed, optional)`.
fn value_pung_candidates(view: &HandView, rules: &RuleSet, min_copies: u8) -> (Tiles, Tiles) {
    let mut values = Tiles::new();
    for t in [Tile::WHITE, Tile::GREEN, Tile::RED, Tile::wind(view.seat)] {
        values.push(t);
    }
    if rules.prevailing_wind != view.seat {
        values.push(Tile::wind(rules.prevailing_wind));
    }
    let (mut fixed, mut optional) = (Tiles::new(), Tiles::new());
    for &t in values.as_slice() {
        if on_table(view.melds, t) {
            fixed.push(t);
        } else if view.concealed[t] >= min_copies {
            optional.push(t);
        }
    }
    (fixed, optional)
}

/// Calls `visit(plan, structure, pungs, faan, limit)` for every plan worth
/// considering for this hand, in the order [`targets`] lists them.
fn for_each_target(
    view: &HandView,
    rules: &RuleSet,
    visit: impl FnMut(SuitPlan, Structure, &[Tile], u8, bool),
) {
    let all = with_melds(held(view.concealed), view.melds);
    enumerate_targets(
        view,
        rules,
        all[3],
        Wide::near(&[longest_suit(&all)]),
        visit,
    );
}

/// The tiles of each suit and of the honours, `held` in hand and melded.
fn with_melds(held: [usize; 4], melds: &[Meld]) -> [usize; 4] {
    let mut all = held;
    for m in melds {
        all[m.tile.index() as usize / 9] += if m.kind == MeldKind::Kong { 4 } else { 3 };
    }
    all
}

/// The suit with the most tiles, melds included in `all` (the last of equals).
fn longest_suit(all: &[usize; 4]) -> Suit {
    let suits = Suit::ALL.into_iter();
    suits.max_by_key(|&s| all[s as usize]).expect("three suits")
}

/// A plan that the hand's melds fit, as [`for_each_target`] gives it.
#[derive(Clone, Copy)]
struct Listed {
    plan: SuitPlan,
    structure: Structure,
    /// Its scoring pungs, the `fixed` ones on the table first.
    pungs: Tiles,
    fixed: usize,
    faan: u8,
    limit: bool,
}

impl Listed {
    /// The pungs that are not on the table yet.
    fn to_make(&self) -> &[Tile] {
        &self.pungs.as_slice()[self.fixed..]
    }
}

const LIST_SLOTS: usize = 1 << 12;

thread_local! {
    /// The lists of plans met, in the place their key falls on ([`listed`]): a
    /// list hangs on little of a hand, so the many hands of a search share a few.
    static LISTS: RefCell<Vec<(u64, Rc<[Listed]>)>> =
        RefCell::new(vec![(u64::MAX, Rc::new([])); LIST_SLOTS]);
}

/// The plans of [`for_each_target`] that the melds fit, were `suit` the longest;
/// `honours` counts the honours held and melded.
fn listed(view: &HandView, rules: &RuleSet, honours: usize, suit: Suit) -> Rc<[Listed]> {
    // All that the list hangs on. Of the melds: the groups they lie in, the
    // chows, the pungs and kongs, whether all are concealed, and the value
    // honours among them; of the hand: the value honours held twice or more.
    let mut melds = 0u64;
    for m in view.melds {
        let group = m.tile.index() as u64 / 9;
        melds |= 1 << group | 16 << m.is_pung_like() as u64 | (!m.concealed as u64) << 6;
    }
    let winds = [Tile::wind(view.seat), Tile::wind(rules.prevailing_wind)];
    let values = [Tile::WHITE, Tile::GREEN, Tile::RED]
        .into_iter()
        .chain(winds);
    let key = values.fold(melds, |k, t| {
        k << 2 | (on_table(view.melds, t) as u64) << 1 | (view.concealed[t] >= 2) as u64
    });
    let key = [
        (view.seat as u64, 2),
        (rules.prevailing_wind as u64, 2),
        (suit as u64, 2),
        ((honours >= 7) as u64, 1),
        (flower_faan(view, rules) as u64, 8),
        (rules.min_faan as u64, 8),
        (rules.faan_cap as u64, 8),
    ]
    .into_iter()
    .fold(key, |k, (x, bits)| k << bits | x);
    let slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % LIST_SLOTS;
    LISTS.with_borrow_mut(|lists| {
        let kept = &mut lists[slot];
        if kept.0 != key {
            *kept = (key, list(view, rules, honours, suit));
        }
        kept.1.clone()
    })
}

/// [`listed`] worked out afresh.
fn list(view: &HandView, rules: &RuleSet, honours: usize, suit: Suit) -> Rc<[Listed]> {
    let mut out = Vec::new();
    let suits = [suit];
    let near = Wide::near(&suits);
    enumerate_targets(
        view,
        rules,
        honours,
        near,
        |plan, structure, pungs, faan, limit| {
            if melds_fit(view.melds, plan, structure) {
                let mut own = Tiles::new();
                pungs.iter().for_each(|&t| own.push(t));
                out.push(Listed {
                    plan,
                    structure,
                    pungs: own,
                    fixed: pungs.iter().filter(|&&t| on_table(view.melds, t)).count(),
                    faan,
                    limit,
                });
            }
        },
    );
    out.into()
}

/// How far [`enumerate_targets`] looks beyond the nearest plans.
#[derive(Clone, Copy)]
struct Wide<'s> {
    /// The suits a flush may be planned in.
    suits: &'s [Suit],
    /// Copies of a dragon or value wind held before its pung is planned.
    min_copies: u8,
    /// Whether a concealed mixed all-chow plan counts 自摸 (+1): a plan that
    /// commits to winning by self-draw.
    chows_self_draw: bool,
}

impl<'s> Wide<'s> {
    /// The nearest plans, with flushes in `suits`.
    fn near(suits: &'s [Suit]) -> Wide<'s> {
        Wide {
            suits,
            min_copies: 2,
            chows_self_draw: false,
        }
    }
}

/// The shared body of [`for_each_target`] and [`for_each_route_target`];
/// `honours` counts the honours held and melded.
fn enumerate_targets(
    view: &HandView,
    rules: &RuleSet,
    honours: usize,
    wide: Wide,
    mut visit: impl FnMut(SuitPlan, Structure, &[Tile], u8, bool),
) {
    // On the stack: the route bots run this hundreds of times per position.
    let mut plans = [SuitPlan::Mixed; 8];
    let mut len = 1;
    for flush in [SuitPlan::HalfFlush, SuitPlan::FullFlush] {
        for &s in wide.suits {
            plans[len] = flush(s);
            len += 1;
        }
    }
    if honours >= 7 {
        plans[len] = SuitPlan::Honours;
        len += 1;
    }
    let (fixed, optional) = value_pung_candidates(view, rules, wide.min_copies);
    let flowers = flower_faan(view, rules);
    let concealed = view.melds.iter().all(|m| m.concealed);
    for &plan in &plans[..len] {
        for structure in [Structure::Any, Structure::AllPungs, Structure::AllChows] {
            let extra = (wide.chows_self_draw
                && concealed
                && plan == SuitPlan::Mixed
                && structure == Structure::AllChows) as u32;
            for mask in 0..(1u32 << optional.len) {
                let mut pungs = fixed;
                for (i, &t) in optional.as_slice().iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        pungs.push(t);
                    }
                }
                let pungs = pungs.as_slice();
                if structure == Structure::AllChows && !pungs.is_empty() {
                    continue;
                }
                if pungs.iter().any(|&t| !plan.allows(t)) {
                    continue;
                }
                if let Some((faan, limit)) = guaranteed_faan(
                    view, plan, structure, pungs, rules, flowers, concealed, extra,
                ) {
                    visit(plan, structure, pungs, faan, limit);
                }
            }
        }
    }
    if view.melds.is_empty() {
        visit(SuitPlan::Orphans, Structure::Any, &[], rules.faan_cap, true);
    }
}

/// Every feasible plan for the route bots, with its shanten:
/// `visit(plan, structure, pungs, faan, limit, shanten)`.
///
/// Wider than [`faan_shanten`]'s set (which keeps its own): flushes in every
/// suit (not only the longest), a dragon or value wind pung planned from a
/// single copy (it needs two more), and the concealed mixed all-chow plan
/// scored with 自摸, the self-drawn win it commits to.
pub fn for_each_route_target(
    view: &HandView,
    rules: &RuleSet,
    mut visit: impl FnMut(SuitPlan, Structure, &[Tile], u8, bool, i8),
) {
    let wide = Wide {
        suits: &Suit::ALL,
        min_copies: 1,
        chows_self_draw: true,
    };
    let mut plans = PlanShanten::new(view);
    let all = with_melds(plans.held, view.melds);
    enumerate_targets(
        view,
        rules,
        all[3],
        wide,
        |plan, structure, pungs, faan, limit| {
            if let Some(s) = plans.get(plan, structure, pungs) {
                visit(plan, structure, pungs, faan, limit, s);
            }
        },
    );
}

/// Shanten toward one plan, or `None` if it is impossible: the measure
/// [`for_each_route_target`] reports, for one target at a time.
pub fn target_shanten(
    view: &HandView,
    plan: SuitPlan,
    structure: Structure,
    pungs: &[Tile],
) -> Option<i8> {
    PlanShanten::new(view).get(plan, structure, pungs)
}

/// The plans worth considering for this hand.
pub fn targets(view: &HandView, rules: &RuleSet) -> Vec<Target> {
    let mut out = Vec::new();
    for_each_target(view, rules, |plan, structure, pungs, faan, limit| {
        out.push(Target {
            plan,
            structure,
            pungs: pungs.to_vec(),
            faan,
            limit,
        });
    });
    out
}

/// Faan-aware shanten of the hand (see the module docs).
pub fn faan_shanten(view: &HandView, rules: &RuleSet) -> FaanShanten {
    match nearest(view, rules) {
        None => FaanShanten {
            shanten: UNREACHABLE,
            target: None,
        },
        Some((shanten, x)) => FaanShanten {
            shanten,
            target: Some(Target {
                plan: x.plan,
                structure: x.structure,
                pungs: x.pungs.as_slice().to_vec(),
                faan: x.faan,
                limit: x.limit,
            }),
        },
    }
}

/// The two numbers of [`faan_shanten`]: the shanten and its target's faan (0
/// without a target).
pub fn faan_distance(view: &HandView, rules: &RuleSet) -> (i8, u8) {
    nearest(view, rules).map_or((UNREACHABLE, 0), |(s, x)| (s, x.faan))
}

/// The nearest plan (smallest shanten, then highest faan, then first) and its
/// shanten.
fn nearest(view: &HandView, rules: &RuleSet) -> Option<(i8, Listed)> {
    let mut plans = PlanShanten::new(view);
    let all = with_melds(plans.held, view.melds);
    let mut best: Option<(i8, Listed)> = None;
    for x in listed(view, rules, all[3], longest_suit(&all)).iter() {
        let Some(s) = plans.toward(x.plan, x.structure, x.to_make()) else {
            continue;
        };
        if best.is_none_or(|(b, y)| s < b || s == b && x.faan > y.faan) {
            best = Some((s, *x));
        }
    }
    best
}

/// The tiles of `ask` (a bit for each tile index, a copy of each still unseen)
/// that lower the hand's faan-aware shanten `base` ([`faan_shanten`]'s) when
/// they come in: [`faan_shanten`] of the hand with each of them, in less time.
///
/// One more tile never raises the shanten toward a plan and lowers it by one at
/// the most. So of the plans listed without the tile, only those that stand at
/// `base` can fall below it. The tile can also bring plans onto the list: a
/// flush in the suit it makes the longest, a pung of its own with its second
/// copy, honours only with the seventh honour.
pub fn faan_lowering(view: &HandView, rules: &RuleSet, base: i8, ask: u64) -> u64 {
    let hand = view.concealed;
    let mut plans = PlanShanten::new(view);
    let all = with_melds(plans.held, view.melds);
    let mut low = 0u64;
    // The honours that bring plans.
    let winds = [Tile::wind(view.seat), Tile::wind(rules.prevailing_wind)];
    let values = [Tile::WHITE, Tile::GREEN, Tile::RED]
        .into_iter()
        .chain(winds);
    let bring = if all[3] == 6 {
        HONOURS
    } else {
        let second = values.filter(|&t| hand[t] == 1);
        second.fold(0, |m, t| m | 1 << t.index())
    };
    let mut asked = ask & bring;
    while asked != 0 {
        let i = asked.trailing_zeros();
        asked &= asked - 1;
        let mut more = *hand;
        more.add(Tile::from_index(i as u8));
        let with = HandView {
            concealed: &more,
            ..*view
        };
        low |= ((faan_distance(&with, rules).0 < base) as u64) << i;
    }
    let ask = ask & !bring;
    let touch = touching(hand);
    let longest = longest_suit(&all);
    for x in listed(view, rules, all[3], longest).iter() {
        if plans.toward(x.plan, x.structure, x.to_make()) == Some(base) {
            low |= plans.lowered(x, base, ask & !low, touch);
        }
    }
    for s in Suit::ALL {
        let own = ask & 0x1FF << (9 * s as u32);
        let grown = (all[s as usize] + 1, s as usize) > (all[longest as usize], longest as usize);
        if s == longest || !grown || own & !low == 0 {
            continue;
        }
        for x in listed(view, rules, all[3], s).iter() {
            if !matches!(x.plan, SuitPlan::HalfFlush(_) | SuitPlan::FullFlush(_)) {
                continue;
            }
            match plans.toward(x.plan, x.structure, x.to_make()) {
                Some(v) if v < base => low |= own,
                Some(v) if v == base => low |= plans.lowered(x, base, own & !low, touch),
                _ => {}
            }
        }
    }
    low
}

/// [`faan_shanten`] as it was first written (one full [`standard_shanten`] per
/// target), for the test that the shared-work version agrees with it.
#[cfg(test)]
fn faan_shanten_reference(view: &HandView, rules: &RuleSet) -> FaanShanten {
    let mut best = FaanShanten {
        shanten: UNREACHABLE,
        target: None,
    };
    for target in targets(view, rules) {
        let Some(s) = plan_shanten(view, target.plan, target.structure, &target.pungs) else {
            continue;
        };
        let better = match &best.target {
            None => true,
            Some(b) => {
                (s, std::cmp::Reverse(target.faan)) < (best.shanten, std::cmp::Reverse(b.faan))
            }
        };
        if better {
            best = FaanShanten {
                shanten: s,
                target: Some(target),
            };
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use mahjong_tiles::parse_tiles;

    fn c(s: &str) -> TileCounts {
        TileCounts::from_tiles(&parse_tiles(s).unwrap())
    }

    fn fs(hand: &str, melds: &[Meld], rules: &RuleSet) -> FaanShanten {
        let concealed = c(hand);
        let mut unseen = TileCounts::full_set();
        for t in concealed.tiles() {
            unseen.remove(t);
        }
        let view = HandView {
            concealed: &concealed,
            melds,
            seat: 1,
            bonus: 0,
            unseen: &unseen,
        };
        faan_shanten(&view, rules)
    }

    fn no_flowers() -> RuleSet {
        RuleSet {
            flowers: false,
            ..RuleSet::default()
        }
    }

    #[test]
    fn a_ready_chicken_hand_is_not_ready_under_the_minimum() {
        // Ready by tile count (waiting on 9p), but worth only 門前清.
        let r = no_flowers();
        let s = fs("123m 456p 789s 234s 9p", &[], &r);
        assert!(s.shanten >= 1, "{s:?}");
        // With a dragon pung and the concealed bonus it reaches... still 2 faan.
        // A half-flush plan in one suit makes it worth 4 when concealed.
        let s = fs("123p 456p 789p RR 1s 5s", &[], &r);
        assert!(s.shanten <= 1, "{s:?}");
    }

    /// The shared-work `faan_shanten` gives exactly what the original (one
    /// full `standard_shanten` per target) gave, on random hands with random
    /// melds, seats, flowers and rules.
    #[test]
    fn faan_shanten_matches_the_reference() {
        use mahjong_hk::MeldKind;
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};
        let mut rng = SmallRng::seed_from_u64(3);
        let mut seen_plans = std::collections::HashSet::new();
        let (mut pungs_planned, mut lowering) = (0u32, 0u32);
        for case in 0..20_000 {
            let mut wall: Vec<Tile> = TileCounts::full_set().tiles();
            let mut melds = Vec::new();
            // Often keep to one suit and honours, so flush and honour plans occur.
            let suit = rng.gen_range(0..3u8);
            let narrow = rng.gen_bool(0.4);
            let pick = |rng: &mut SmallRng| -> Tile {
                let i = if narrow && rng.gen_bool(0.7) {
                    suit * 9 + rng.gen_range(0..9)
                } else if rng.gen_bool(0.3) {
                    rng.gen_range(27..34)
                } else {
                    rng.gen_range(0..34)
                };
                Tile::from_index(i)
            };
            for _ in 0..rng.gen_range(0..=3) {
                let t = pick(&mut rng);
                let m = match rng.gen_range(0..4) {
                    0 if !t.is_honour() && t.index() % 9 <= 6 => {
                        Meld::exposed(MeldKind::Chow, t, 0)
                    }
                    1 => Meld::concealed_kong(t),
                    2 => Meld::exposed(MeldKind::Kong, t, 0),
                    _ => Meld::exposed(MeldKind::Pung, t, 0),
                };
                let tiles = m.tiles();
                if !tiles.iter().all(|x| wall.contains(x))
                    || tiles.iter().any(|x| {
                        tiles.iter().filter(|&y| y == x).count() > {
                            wall.iter().filter(|&w| w == x).count()
                        }
                    })
                {
                    continue;
                }
                for x in tiles {
                    let i = wall.iter().position(|&w| w == x).unwrap();
                    wall.swap_remove(i);
                }
                melds.push(m);
            }
            let size = 13 + rng.gen_range(0..2) - 3 * melds.len();
            let mut concealed = TileCounts::new();
            while concealed.0.iter().map(|&c| c as usize).sum::<usize>() < size {
                let t = pick(&mut rng);
                if let Some(i) = wall.iter().position(|&w| w == t) {
                    concealed.add(wall.swap_remove(i));
                }
            }
            let mut unseen = TileCounts::full_set();
            for t in concealed.tiles() {
                unseen.remove(t);
            }
            for m in &melds {
                for t in m.tiles() {
                    unseen.remove(t);
                }
            }
            // Random extra tiles seen elsewhere.
            for _ in 0..rng.gen_range(0..30) {
                let t = Tile::from_index(rng.gen_range(0..34));
                if unseen[t] > 0 {
                    unseen.remove(t);
                }
            }
            let rules = RuleSet {
                min_faan: rng.gen_range(0..8),
                flowers: rng.gen_bool(0.5),
                prevailing_wind: rng.gen_range(0..4),
                ..RuleSet::default()
            };
            let view = HandView {
                concealed: &concealed,
                melds: &melds,
                seat: rng.gen_range(0..4),
                bonus: rng.gen(),
                unseen: &unseen,
            };
            let got = faan_shanten(&view, &rules);
            let faan = got.target.as_ref().map_or(0, |t| t.faan);
            assert_eq!(faan_distance(&view, &rules), (got.shanten, faan));
            assert_eq!(
                got,
                faan_shanten_reference(&view, &rules),
                "case {case}: {concealed:?} {melds:?}"
            );
            // Every tile that lowers it, against the hand with that tile.
            let (mut ask, mut low) = (0u64, 0u64);
            for t in Tile::all_kinds().filter(|&t| concealed[t] < 4 && unseen[t] > 0) {
                let mut more = concealed;
                more.add(t);
                let with = HandView {
                    concealed: &more,
                    ..view
                };
                ask |= 1 << t.index();
                low |= ((faan_shanten(&with, &rules).shanten < got.shanten) as u64) << t.index();
            }
            assert_eq!(
                faan_lowering(&view, &rules, got.shanten, ask),
                low,
                "case {case}: {concealed:?} {melds:?}"
            );
            lowering += low.count_ones();
            if let Some(t) = &got.target {
                seen_plans.insert(std::mem::discriminant(&t.plan));
                pungs_planned += !t.pungs.is_empty() as u32;
            }
        }
        // The cases reached every kind of plan and planned scoring pungs.
        assert_eq!(seen_plans.len(), 5, "plans reached: {}", seen_plans.len());
        assert!(pungs_planned > 1000, "{pungs_planned}");
        assert!(lowering > 50_000, "{lowering}");
    }

    #[test]
    fn a_flush_plan_with_only_forbidden_tiles_left_is_not_ready() {
        // Four pin pungs and a Green: toward a full flush the Green must be
        // exchanged for a pin before the hand waits, so the flush is one exchange
        // away; the hand is ready only as a half flush (on the Green).
        let pungs: Vec<Meld> = ["1p", "3p", "7p", "8p"]
            .iter()
            .map(|t| Meld::exposed(MeldKind::Pung, t.parse().unwrap(), 2))
            .collect();
        let s = fs("G", &pungs, &no_flowers());
        assert_eq!(s.shanten, 0);
        assert_eq!(s.target.unwrap().plan, SuitPlan::HalfFlush(Suit::Dots));
        let s = fs("4p", &pungs, &no_flowers());
        assert_eq!(s.shanten, 0);
        assert_eq!(s.target.unwrap().plan, SuitPlan::FullFlush(Suit::Dots));
    }

    #[test]
    fn complete_valuable_hand_is_minus_one() {
        let s = fs("123p 456p 789p RRR NN", &[], &no_flowers());
        assert_eq!(s.shanten, -1);
    }

    #[test]
    fn thirteen_orphans_target() {
        let s = fs("19m 19p 19s ESWN WhGR", &[], &no_flowers());
        assert_eq!(s.shanten, 0);
        assert_eq!(s.target.unwrap().plan, SuitPlan::Orphans);
    }

    #[test]
    fn no_target_without_any_value() {
        // Min 13 faan with nothing special: unreachable except via limit hands.
        let r = RuleSet {
            min_faan: 13,
            faan_cap: 13,
            flowers: false,
            ..RuleSet::default()
        };
        let s = fs("123m 456p 789s 234s 9p", &[], &r);
        assert!(s.target.as_ref().is_some_and(|t| t.limit) || s.shanten == UNREACHABLE);
    }
}
