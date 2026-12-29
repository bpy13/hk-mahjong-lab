//! The stated model of the players: the network sampled at temperature 1.
//!
//! One model plays three parts in the check: it generates the hands the positions
//! come from, it says how likely each public action of the other players was
//! ([`Model::log_probs`], the weight of a layout), and it plays every seat in the
//! play-outs ([`Model::agent`]). The rule is the one of
//! `net:path=...,temperature=1` in `mahjong_search::agent`: a legal win is always
//! declared, a single legal move is played, otherwise the move is drawn from the
//! softmax of the network's scores over the legal moves.
//!
//! A model made with [`Model::with_pair`] prices with a two-part network
//! instead (`mahjong_search::pair`, plan 2026-11-16 Task 83):
//! [`Model::log_probs`] then gives that pair's odds, and the network still
//! plays every move. For a pair split by suit (plan Task 84) the pricer keeps
//! each suit's work and counts how often a suit had to be worked again
//! ([`Model::pair_suit_runs`]).
//!
//! Such a pair can price guessed hands the lean way ([`Model::with_lean`],
//! plan Task 91). The caller keeps the public part's work for a seen choice
//! ([`Model::public`]), and the hand part reads its few planes straight from
//! the guessed hand's tile counts ([`Model::log_probs_lean`]): no input row is
//! made and nothing but the answer is allocated. The odds are the same, bit for
//! bit.

use mahjong_games::Game;
use mahjong_hk::{Action, State};
use mahjong_search::{Agent, Handed, Lean, Mlp, NetPolicy, PairNet};
use mahjong_tiles::{Tile, TileCounts};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The feature planes a pair split by suit reads of a guessed hand: the
/// seat's own tiles (at least 1, 2, 3 and 4 copies), the copies it has not
/// seen, and the tile it just drew (`experiments/two_tower.py`, `raw`).
const RAW_PLANES: [usize; 6] = [0, 1, 2, 3, 16, 18];
const KINDS: usize = 34;

/// What the public part handed over for one seen choice, kept by the caller
/// ([`Model::public`]).
#[derive(Clone)]
pub struct Public {
    kept: Kept,
    /// Each kind's copies that lie in no meld and not in the river: the
    /// mover's own tiles and those it has not seen. The same for every
    /// guessed hand of the seen choice.
    pool: [u8; KINDS],
}

impl Public {
    /// How many copies of `t` lie in no meld and not in the river.
    pub fn pool(&self, t: Tile) -> u8 {
        self.pool[t.index() as usize]
    }

    /// Whether `hand` holds no more of any kind than that.
    pub fn fits(&self, hand: &TileCounts) -> bool {
        (0..KINDS).all(|k| hand.0[k] <= self.pool[k])
    }
}

/// The network at temperature 1 (see the module docs).
#[derive(Clone)]
pub struct Model {
    net: Arc<Mlp>,
    agent: Agent,
    /// A two-part network that prices in the network's place.
    pair: Option<Arc<Pricer>>,
    /// How far guessed hands are priced the lean way ([`Model::with_lean`]).
    lean: u8,
    /// Whether each shortcut is checked ([`Model::with_checked_shortcuts`]).
    check: bool,
}

impl Model {
    /// The model of a policy network.
    pub fn new(net: Arc<Mlp>) -> Model {
        let agent = Agent::NetSampled {
            net: NetPolicy(Arc::clone(&net)),
            temperature: 1.0,
        };
        Model {
            net,
            agent,
            pair: None,
            lean: 0,
            check: false,
        }
    }

    /// This model with the two-part network `pair` pricing in the network's
    /// place: [`Model::log_probs`] and [`Model::log_probs_batch`] then give
    /// the pair's odds. The network still plays every move.
    pub fn with_pair(&self, pair: PairNet) -> Model {
        Model {
            pair: Some(Arc::new(Pricer::new(pair))),
            ..self.clone()
        }
    }

    /// This model pricing guessed hands the lean way where it can
    /// ([`Model::lean`]). At `level` 1 a sampler keeps the public part's work
    /// for each seen choice and prices a guessed hand without its input row
    /// ([`Model::log_probs_lean`]). At `level` 2 it also takes a guessed
    /// hand's legal moves straight from the tile counts where it can
    /// ([`Model::fast`]). 0 is the plain way. Every level gives the same
    /// odds, bit for bit.
    ///
    /// # Panics
    /// Panics if `level` is above 2.
    pub fn with_lean(&self, level: u8) -> Model {
        assert!(level <= 2, "lean level {level}");
        Model {
            lean: level,
            ..self.clone()
        }
    }

    /// This model with every shortcut of [`Model::fast`] checked against the
    /// state it stands for: a sampler panics where the two differ. For tests.
    pub fn with_checked_shortcuts(&self) -> Model {
        Model {
            check: true,
            ..self.clone()
        }
    }

    /// For a model that prices with a pair: how many guessed hands the pair's
    /// hand part priced and how often its public part ran, so far. Copies of
    /// the model count together.
    pub fn pair_counts(&self) -> Option<(u64, u64)> {
        self.pair.as_ref().map(|p| {
            (
                p.hands.load(Ordering::Relaxed),
                p.publics.load(Ordering::Relaxed),
            )
        })
    }

    /// For a model that prices with a pair split by suit: how often the hand
    /// part worked on one suit, so far. A guessed hand has three suits; the
    /// work of the others was found in the thread's store ([`SUIT_SLOTS`], or
    /// the lean way's own).
    /// Copies of the model count together.
    pub fn pair_suit_runs(&self) -> Option<u64> {
        self.pair
            .as_ref()
            .filter(|p| p.net.is_split())
            .map(|p| p.suits.load(Ordering::Relaxed))
    }

    /// The network.
    pub fn net(&self) -> &Arc<Mlp> {
        &self.net
    }

    /// The sampling agent (`net:...,temperature=1`), for self-play and play-outs.
    pub fn agent(&self) -> &Agent {
        &self.agent
    }

    /// The model's move for a uniform number `u` in `[0, 1)`: exactly the move
    /// the sampling agent plays when its generator hands it `u` (a legal win
    /// outright, a single legal move outright, otherwise the move whose stretch
    /// of the cumulative probabilities, in the order of `legal`, contains `u`).
    /// With the same `u`, two positions that differ a little mostly get the same
    /// move, which is what keeps paired play-outs together.
    pub fn choose_at(&self, state: &State, legal: &[Action], u: f64) -> Action {
        forced(legal).unwrap_or_else(|| pick_at(legal, &self.net.scores(state, legal), u))
    }

    /// The model's top choice: a legal win outright, a single legal move
    /// outright, otherwise the move the network scores highest (the first of
    /// equals, in the order of `legal`). It is the move [`Model::choose_at`]
    /// plays most often, with the luck of the draw taken out.
    pub fn top_at(&self, state: &State, legal: &[Action]) -> Action {
        forced(legal).unwrap_or_else(|| {
            let scores = self.net.scores(state, legal);
            let mut best = 0;
            for (i, &x) in scores.iter().enumerate() {
                if x > scores[best] {
                    best = i;
                }
            }
            legal[best]
        })
    }

    /// [`Model::choose_at`] of several positions (state, legal moves, `u`) with
    /// batched network passes ([`Mlp::scores_batch`], [`BATCH`] at a time):
    /// the same moves.
    pub fn choose_at_batch(&self, items: &[(&State, &[Action], f64)]) -> Vec<Action> {
        let mut out: Vec<Option<Action>> = items.iter().map(|&(_, l, _)| forced(l)).collect();
        let asked: Vec<usize> = (0..items.len()).filter(|&i| out[i].is_none()).collect();
        for chunk in asked.chunks(BATCH) {
            let part: Vec<(&State, &[Action])> =
                chunk.iter().map(|&i| (items[i].0, items[i].1)).collect();
            for (&i, scores) in chunk.iter().zip(self.net.scores_batch(&part)) {
                out[i] = Some(pick_at(items[i].1, &scores, items[i].2));
            }
        }
        out.into_iter()
            .map(|a| a.expect("every move chosen"))
            .collect()
    }

    /// The natural log of the model's probability of each move in `legal` (the
    /// legal moves of the player to act in `state`, in the same order): a legal
    /// win has probability 1 and every other move 0 (`-inf`); a single legal move
    /// has probability 1; otherwise the softmax of the network's scores (of
    /// the pair's, where one prices: [`Model::with_pair`]).
    pub fn log_probs(&self, state: &State, legal: &[Action]) -> Vec<f64> {
        fixed(legal).unwrap_or_else(|| {
            log_softmax(&match &self.pair {
                Some(p) => p.scores(state, legal),
                None => self.net.scores(state, legal),
            })
        })
    }

    /// Whether guessed hands are priced the lean way: the model was asked to
    /// ([`Model::with_lean`]) and a pair split by suit prices, whose hand part
    /// reads the raw planes only.
    pub fn lean(&self) -> bool {
        self.lean >= 1 && self.pair.as_ref().is_some_and(|p| p.raw.is_some())
    }

    /// Whether the samplers may take the legal moves of a guessed hand
    /// straight from the tile counts (level 2 of [`Model::with_lean`], with
    /// the lean way).
    pub fn fast(&self) -> bool {
        self.lean >= 2 && self.lean()
    }

    /// Whether the samplers check each such shortcut against the state it
    /// stands for ([`Model::with_checked_shortcuts`]).
    pub fn checks(&self) -> bool {
        self.check
    }

    /// The public part's work for the seen choice of `state`: found among the
    /// kept ones or run, as [`Model::log_probs`] finds it.
    ///
    /// # Panics
    /// Panics unless a pair prices ([`Model::with_pair`]).
    pub fn public(&self, state: &State) -> Public {
        let p = self.pair.as_ref().expect("a pair prices");
        let row = p.net.encode(state);
        let kept = p.handed(&row);
        let me = state.current_player().expect("hand in progress");
        let (hand, unseen) = (state.hand(me), state.unseen(me));
        Public {
            kept,
            pool: std::array::from_fn(|k| hand.0[k] + unseen.0[k]),
        }
    }

    /// [`Model::log_probs`] of a guessed hand at a seen choice whose public
    /// work the caller kept (`public`, from a state of the same seen choice):
    /// the same values, bit for bit, without the input row.
    ///
    /// # Panics
    /// Panics unless a pair with raw planes prices (see [`Model::lean`]), or
    /// if the hand holds a tile that `public` says is not free.
    pub fn log_probs_lean(&self, public: &Public, state: &State, legal: &[Action]) -> Vec<f64> {
        let me = state.current_player().expect("hand in progress");
        self.log_probs_lean_at(public, state.hand(me), state.last_drawn(), legal)
    }

    /// [`Model::log_probs_lean`] from the guessed hand of the player to act
    /// and the tile it drew this turn, with no state.
    ///
    /// # Panics
    /// As [`Model::log_probs_lean`].
    pub fn log_probs_lean_at(
        &self,
        public: &Public,
        hand: &TileCounts,
        drawn: Option<Tile>,
        legal: &[Action],
    ) -> Vec<f64> {
        fixed(legal).unwrap_or_else(|| {
            let p = self.pair.as_ref().expect("a pair prices");
            p.log_probs_lean(public, hand, drawn, legal)
        })
    }

    /// [`Model::log_probs`] of several positions with batched network passes
    /// ([`Mlp::scores_batch`], [`BATCH`] positions at a time): the same values,
    /// bit for bit. Also returns which positions went through the network (a
    /// legal win or a single legal move needs none), in order. A pair prices
    /// them one by one.
    pub fn log_probs_batch(&self, items: &[(&State, &[Action])]) -> (Vec<Vec<f64>>, Vec<usize>) {
        let mut out: Vec<Vec<f64>> = vec![Vec::new(); items.len()];
        let mut asked = Vec::new();
        for (i, &(_, legal)) in items.iter().enumerate() {
            match fixed(legal) {
                Some(v) => out[i] = v,
                None => asked.push(i),
            }
        }
        for chunk in asked.chunks(BATCH) {
            let part: Vec<(&State, &[Action])> = chunk.iter().map(|&i| items[i]).collect();
            let scores = match &self.pair {
                Some(p) => part.iter().map(|&(s, l)| p.scores(s, l)).collect(),
                None => self.net.scores_batch(&part),
            };
            for (&i, scores) in chunk.iter().zip(scores) {
                out[i] = log_softmax(&scores);
            }
        }
        (out, asked)
    }
}

/// How many seen choices a [`Pricer`] keeps the public part's work for. One
/// position's samplers ask about a few hundred; past the limit all are dropped.
const KEPT: usize = 2048;

/// What the public part handed over for one seen choice, with the bits of the
/// inputs it read.
struct Choice {
    bits: Box<[u32]>,
    handed: Handed,
    /// The choice's number in its pricer, from 1. With the pricer's own
    /// number it names the choice in the store of the suits' work.
    serial: u64,
}

type Kept = Arc<Choice>;

/// How many suits' work a thread keeps for pairs split by suit: one slot for
/// each value of a 16-bit hash, and a slot holds the newest work that fell
/// into it, as a phone would hold it (plan 2026-11-16 Task 84 counted with
/// this size).
pub const SUIT_SLOTS: usize = 1 << 16;

/// How many works of each suit a thread keeps for the lean way ([`Bench`]).
const LEAN_SLOTS: usize = 1 << 13;

/// One suit's kept work: the pricer, the seen choice, the suit, the bits of
/// the suit's inputs, and the work.
struct SuitSlot {
    pricer: u64,
    choice: u64,
    suit: usize,
    bits: Vec<u32>,
    work: Vec<f32>,
}

thread_local! {
    /// This thread's kept work of single suits. A thread prices one position
    /// at a time, so the store is that position's own.
    static SUITS: RefCell<Vec<Option<Box<SuitSlot>>>> = const { RefCell::new(Vec::new()) };
    /// This thread's scratch space and kept work for the lean way.
    static BENCH: RefCell<Option<Box<Bench>>> = const { RefCell::new(None) };
}

/// A thread's scratch space and kept work for the lean way, of one pricer at a
/// time.
struct Bench {
    pricer: u64,
    /// The input row: only the raw planes are written.
    row: Vec<f32>,
    lean: Lean,
    /// The kept work of single suits: `LEAN_SLOTS` slots for each suit, one
    /// for each value of a hash, and a slot holds the newest work that fell
    /// into it. `names`: the seen choice's number (0: an empty slot) and the
    /// suit's tiles ([`suit_tiles`]). `work`: the slots' work in turn.
    names: Vec<[u64; 2]>,
    work: Vec<f32>,
    out: Vec<f32>,
}

/// The number of the next pricer made in this process.
static PRICERS: AtomicU64 = AtomicU64::new(1);

/// A two-part network that prices in a model's place. Its public part reads
/// nothing of the seat's concealed tiles, so its work is kept by the inputs
/// it read: it runs once for a seen choice, whatever the guessed hand.
struct Pricer {
    net: PairNet,
    /// The inputs the public part reads.
    open: Vec<usize>,
    /// The kept work by a hash of those inputs. Each entry holds the inputs
    /// too, so two seen choices never share one.
    kept: Mutex<HashMap<u64, Vec<Kept>>>,
    /// Guessed hands priced.
    hands: AtomicU64,
    /// Runs of the public part.
    publics: AtomicU64,
    /// Runs of the hand part on one suit (a pair split by suit).
    suits: AtomicU64,
    /// This pricer's number in the process.
    id: u64,
    /// Where the features start in the input row, if the hand part reads the
    /// raw planes only ([`RAW_PLANES`]) and works on each suit apart.
    raw: Option<usize>,
}

impl Pricer {
    fn new(net: PairNet) -> Pricer {
        let raw = net
            .inputs()
            .iter()
            .find(|s| s.name == "features")
            .map(|s| s.range.start)
            .filter(|&f| {
                let want: Vec<usize> = RAW_PLANES
                    .iter()
                    .flat_map(|&p| f + p * KINDS..f + (p + 1) * KINDS)
                    .collect();
                net.is_split() && net.hand_inputs() == want
            });
        Pricer {
            raw,
            open: net.public_inputs(),
            net,
            kept: Mutex::new(HashMap::new()),
            hands: AtomicU64::new(0),
            publics: AtomicU64::new(0),
            suits: AtomicU64::new(0),
            id: PRICERS.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// The pair's scores of the legal moves in `state`, as [`Mlp::scores`]
    /// gives the network's.
    fn scores(&self, state: &State, legal: &[Action]) -> Vec<f32> {
        let row = self.net.encode(state);
        let kept = self.handed(&row);
        self.hands.fetch_add(1, Ordering::Relaxed);
        let out = if self.net.is_split() {
            let y: [Vec<f32>; 3] = std::array::from_fn(|s| self.suit(&kept, &row, s));
            self.net.join(&row, &kept.handed, [&y[0], &y[1], &y[2]])
        } else {
            self.net.price(&row, &kept.handed)
        };
        legal.iter().map(|a| out[a.code() as usize]).collect()
    }

    /// The log-probabilities [`Model::log_probs`] gives the legal moves of a
    /// guessed hand at the seen choice of `public`, without the input row and
    /// without allocating on the way: the raw planes come straight from the
    /// hand of the player to act, the copies that player has not seen and the
    /// tile drawn, as `mahjong_search::features::encode_for` writes them, and
    /// only the legal moves are scored.
    fn log_probs_lean(
        &self,
        public: &Public,
        hand: &TileCounts,
        drawn: Option<Tile>,
        legal: &[Action],
    ) -> Vec<f64> {
        let f = self.raw.expect("the lean way needs raw planes");
        self.hands.fetch_add(1, Ordering::Relaxed);
        let kept = &public.kept;
        BENCH.with(|bench| {
            let mut bench = bench.borrow_mut();
            let len = self.net.suit_len();
            if bench.as_ref().is_none_or(|b| b.pricer != self.id) {
                *bench = Some(Box::new(Bench {
                    pricer: self.id,
                    row: vec![0.0; self.net.input_len()],
                    lean: self.net.lean(),
                    names: vec![[0; 2]; 3 * LEAN_SLOTS],
                    work: vec![0.0; 3 * LEAN_SLOTS * len],
                    out: Vec::new(),
                }));
            }
            let Bench {
                row,
                lean,
                names,
                work,
                out,
                ..
            } = &mut **bench.as_mut().expect("made above");
            let drawn = drawn.map(|t| t.index() as usize);
            // The raw planes of the kinds from `from` up to `to`.
            let write = |row: &mut [f32], from: usize, to: usize| {
                for i in from..to {
                    let c = usize::from(hand.0[i]).min(4);
                    for k in 0..4 {
                        row[f + k * KINDS + i] = if k < c { 1.0 } else { 0.0 };
                    }
                    let unseen = public.pool[i]
                        .checked_sub(hand.0[i])
                        .expect("a hand of tiles that are not public");
                    row[f + 16 * KINDS + i] = f32::from(unseen) / 4.0;
                    row[f + 18 * KINDS + i] = if drawn == Some(i) { 1.0 } else { 0.0 };
                }
            };
            // Each suit's slot: its work is kept there or worked now.
            let at: [usize; 3] = std::array::from_fn(|s| {
                let name = [kept.serial, suit_tiles(hand, &public.pool, drawn, s)];
                let hash = (name[0].wrapping_mul(0x517C_C1B7_2722_0A95) ^ name[1])
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let slot = s * LEAN_SLOTS + (hash >> 40) as usize % LEAN_SLOTS;
                if names[slot] != name {
                    write(row, 9 * s, 9 * s + 9);
                    let ys = &mut work[slot * len..(slot + 1) * len];
                    self.net.suit_work_into(row, &kept.handed, s, lean, ys);
                    self.suits.fetch_add(1, Ordering::Relaxed);
                    names[slot] = name;
                }
                slot
            });
            write(row, 27, KINDS);
            let codes = legal.iter().map(|a| a.code() as usize);
            let suits = at.map(|slot| &work[slot * len..(slot + 1) * len]);
            self.net
                .join_codes(row, &kept.handed, suits, codes, lean, out);
            log_softmax(out)
        })
    }

    /// The hand part's work on suit `s` of the guessed hand of `row` at the
    /// seen choice `kept` (a pair split by suit): this thread's kept work if
    /// the same suit was asked at that choice before and nothing took its
    /// slot since. Kept or worked again, the numbers are the same.
    fn suit(&self, kept: &Kept, row: &[f32], s: usize) -> Vec<f32> {
        let bits = self.net.suit_key(row, s);
        // The slot comes from the choice's number, the suit and the suit's
        // inputs, so one pricer's slots do not depend on other pricers.
        let mut hash = (kept.serial ^ ((s as u64) << 56)).wrapping_mul(0x517C_C1B7_2722_0A95);
        for &b in &bits {
            hash = (hash.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        let at = (hash >> 48) as usize % SUIT_SLOTS;
        SUITS.with(|store| {
            let mut store = store.borrow_mut();
            if store.is_empty() {
                store.resize_with(SUIT_SLOTS, || None);
            }
            if let Some(slot) = &store[at] {
                let same = slot.pricer == self.id && slot.choice == kept.serial && slot.suit == s;
                if same && slot.bits == bits {
                    return slot.work.clone();
                }
            }
            let work = self.net.suit_work(row, &kept.handed, s);
            self.suits.fetch_add(1, Ordering::Relaxed);
            store[at] = Some(Box::new(SuitSlot {
                pricer: self.id,
                choice: kept.serial,
                suit: s,
                bits,
                work: work.clone(),
            }));
            work
        })
    }

    /// What the public part hands over for the input row `row`: the kept work
    /// if a row with the same public inputs was asked before.
    fn handed(&self, row: &[f32]) -> Kept {
        let mut hash = 0u64;
        for &i in &self.open {
            hash = (hash.rotate_left(5) ^ u64::from(row[i].to_bits()))
                .wrapping_mul(0x517C_C1B7_2722_0A95);
        }
        // The lock is held only to copy the hash's few entries: the inputs
        // are compared outside it, and the public part runs outside it.
        let listed: Vec<Kept> = {
            let kept = self.kept.lock().expect("the pricer's store");
            kept.get(&hash).cloned().unwrap_or_default()
        };
        let same = |e: &&Kept| {
            self.open
                .iter()
                .zip(e.bits.iter())
                .all(|(&i, &b)| row[i].to_bits() == b)
        };
        if let Some(found) = listed.iter().find(same) {
            return Arc::clone(found);
        }
        let bits: Box<[u32]> = self.open.iter().map(|&i| row[i].to_bits()).collect();
        let handed = self.net.handed(row);
        let made: Kept = Arc::new(Choice {
            bits,
            handed,
            serial: self.publics.fetch_add(1, Ordering::Relaxed) + 1,
        });
        let mut kept = self.kept.lock().expect("the pricer's store");
        if kept.len() >= KEPT {
            kept.clear();
        }
        let slot = kept.entry(hash).or_default();
        // Two threads may both have run a new choice. They got the same
        // numbers, and the first one's work is kept.
        if let Some(first) = slot.iter().find(|e| e.bits == made.bits) {
            return Arc::clone(first);
        }
        slot.push(Arc::clone(&made));
        made
    }
}

/// Eight counts below 8, three bits each.
pub(crate) fn pack8(counts: &[u8]) -> u64 {
    let x = u64::from_le_bytes(counts.try_into().expect("eight counts"));
    // Moved together two, four and eight at a time.
    let x = (x | x >> 5) & 0x003f_003f_003f_003f;
    let x = (x | x >> 10) & 0x0000_0fff_0000_0fff;
    (x | x >> 20) & 0x00ff_ffff
}

/// All that the hand part reads of suit `s`, packed: each kind's copies in
/// `hand` and in the pool of tiles that are not public, and the tile drawn.
fn suit_tiles(hand: &TileCounts, pool: &[u8; KINDS], drawn: Option<usize>, s: usize) -> u64 {
    let nine = |c: &[u8]| pack8(&c[..8]) | u64::from(c[8]) << 24;
    let kinds = 9 * s..9 * s + 9;
    let drawn = drawn
        .filter(|i| kinds.contains(i))
        .map_or(0, |i| i - 9 * s + 1);
    nine(&hand.0[kinds.clone()]) | nine(&pool[kinds]) << 27 | (drawn as u64) << 54
}

/// How many positions [`Model::log_probs_batch`] puts through the network at
/// once: past a few dozen the batched pass gains no more.
pub const BATCH: usize = 32;

/// The log-probabilities the model gives without the network: a legal win
/// (probability 1, every other move 0) or a single legal move.
fn fixed(legal: &[Action]) -> Option<Vec<f64>> {
    if let Some(w) = legal
        .iter()
        .position(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
    {
        let mut v = vec![f64::NEG_INFINITY; legal.len()];
        v[w] = 0.0;
        return Some(v);
    }
    (legal.len() == 1).then(|| vec![0.0])
}

/// The move the model plays without the network: a legal win, or a single
/// legal move.
fn forced(legal: &[Action]) -> Option<Action> {
    if let Some(&w) = legal
        .iter()
        .find(|a| matches!(a, Action::Win | Action::SelfDrawnWin))
    {
        return Some(w);
    }
    (legal.len() == 1).then(|| legal[0])
}

/// The move whose stretch of the cumulative softmax of `scores` (in the order
/// of `legal`) contains `u` (see [`Model::choose_at`]).
fn pick_at(legal: &[Action], scores: &[f32], u: f64) -> Action {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let weights: Vec<f64> = scores.iter().map(|&x| (x as f64 - top).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mut x = u * total;
    for (a, w) in legal.iter().zip(&weights) {
        if x < *w {
            return *a;
        }
        x -= w;
    }
    legal[legal.len() - 1]
}

/// The log of the softmax of the network's scores, in f64.
fn log_softmax(scores: &[f32]) -> Vec<f64> {
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let total: f64 = scores.iter().map(|&x| (x as f64 - top).exp()).sum();
    let ln_total = total.ln();
    scores
        .iter()
        .map(|&x| (x as f64 - top) - ln_total)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    #[test]
    fn a_suits_name_holds_all_that_its_work_reads() {
        // Read back from the name's bits, so no two suits' tiles share one.
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(4);
        for _ in 0..2_000 {
            let mut hand = TileCounts::new();
            hand.0.iter_mut().for_each(|c| *c = rng.gen_range(0..=4));
            let pool: [u8; KINDS] = std::array::from_fn(|_| rng.gen_range(0..=4));
            let drawn = [None, Some(rng.gen_range(0..KINDS))][rng.gen_range(0..2)];
            for s in 0..3 {
                let name = suit_tiles(&hand, &pool, drawn, s);
                for i in 0..9 {
                    let k = 9 * s + i;
                    assert_eq!(name >> (3 * i) & 7, u64::from(hand.0[k]));
                    assert_eq!(name >> (27 + 3 * i) & 7, u64::from(pool[k]));
                    assert_eq!(name >> 54 == i as u64 + 1, drawn == Some(k));
                }
                assert!(name >> 54 <= 9);
            }
        }
    }
}
