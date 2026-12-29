//! The whole-hand form as one routine (`mahjong_evcheck::form`; plan 2026-11-16
//! Tasks 104 and 105). A decision asked for alone reads what it reads within
//! the whole hand. A deal with the same public story and other hidden tiles
//! gives the same figures, unless a guessed deal keeps the record's own story:
//! that one says how the other seats threw their tiles. The engine's tables
//! serve as stored ones do, and a win on offer gets no figure. The search
//! crate's tiny networks and small sizes: the test build is slow.
//! `tests/evform.rs` runs the routine through its program.

use mahjong_evcheck::carry::Tables;
use mahjong_evcheck::form::{
    figures, parse_stretches, Answer, Form, FormCfg, Given, Hand, Nets, Past, TableSource,
    STRETCHES,
};
use mahjong_evcheck::hands::PopCfg;
use mahjong_evcheck::positions::{draw_position, Position};
use mahjong_evcheck::readings::Row;
use mahjong_evcheck::record::Outcome;
use mahjong_evcheck::{Model, Record};
use mahjong_games::Game;
use mahjong_hk::{Action, Event, RuleSet, State, NUM_ACTION_CODES};
use mahjong_search::features::{HISTORY_LEN, STATE_LEN};
use mahjong_search::{EvNet, EvRule, HandModel, LeafValue, Mlp, PairNet};
use mahjong_tiles::Tile;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A file of the search crate's test data.
fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../search/tests/data")
        .join(name)
}

/// A small random policy network that reads how each discard was thrown (as
/// `tests/hands.rs`'s `model_marks`; the test build plays it quickly).
fn random_player() -> Model {
    let mut rng = ChaCha8Rng::seed_from_u64(6);
    let u32s = |b: &mut Vec<u8>, xs: &[usize]| {
        xs.iter().for_each(|&x| b.extend((x as u32).to_le_bytes()));
    };
    let slice = |b: &mut Vec<u8>, name: &str, at: usize, len: usize| {
        u32s(b, &[name.len()]);
        b.extend(name.as_bytes());
        u32s(b, &[at, len]);
    };
    let mut b = b"MJNN".to_vec();
    u32s(&mut b, &[2, 2]);
    slice(&mut b, "features", 0, STATE_LEN);
    slice(&mut b, "history", STATE_LEN, HISTORY_LEN);
    u32s(&mut b, &[1]);
    slice(&mut b, "policy", 0, NUM_ACTION_CODES);
    u32s(&mut b, &[2]);
    let hidden = 16;
    for (out, inp, scale) in [
        (hidden, STATE_LEN + HISTORY_LEN, 0.15f32),
        (NUM_ACTION_CODES, hidden, 1.2),
    ] {
        u32s(&mut b, &[out, inp]);
        for _ in 0..out * inp {
            b.extend((rng.gen_range(-1.0f32..1.0) * scale).to_le_bytes());
        }
        b.extend(vec![0; 4 * out]);
    }
    Model::new(Arc::new(Mlp::from_bytes(&b).unwrap()))
}

/// Tiny networks. The player and the network of the value reads read the
/// drawn-tile marks; the pair, the hand model and the per-move model do not.
struct Tiny {
    /// The value reads' network; its input row is the hand model's too.
    net: Arc<Mlp>,
    player: Model,
    pricer: Model,
    leaf: LeafValue,
    hands: HandModel,
    early: EvRule,
}

impl Tiny {
    fn new() -> Tiny {
        let net = Arc::new(Mlp::load(data("ev-tiny-net.mjnn")).unwrap());
        let ev = Arc::new(EvNet::load(data("ev-tiny.mjnn")).unwrap());
        let player = random_player();
        let pair = PairNet::load(data("pair-tiny-suit.mjnn")).unwrap();
        Tiny {
            pricer: player.with_pair(pair).with_lean(2),
            player,
            leaf: LeafValue::new(Arc::clone(&net), 1).unwrap(),
            hands: HandModel::load(data("hand-tiny.mjhm")).unwrap(),
            early: EvRule::new(Arc::clone(&net), ev, 0.0).unwrap(),
            net,
        }
    }

    /// The networks with the engine's tables.
    fn nets(&self) -> Nets<'_> {
        Nets {
            pricer: &self.pricer,
            player: &self.player,
            leaf: &self.leaf,
            tables: TableSource::Engine {
                model: &self.hands,
                net: &self.net,
            },
            early: Some(&self.early),
        }
    }

    /// The first of the player's own hands with `from` to `to` discards.
    fn position(&self, from: usize, to: usize) -> Position {
        (0u64..)
            .filter_map(|h| draw_position(&self.player, 16, h, 30))
            .find(|p| (from..=to).contains(&p.discards))
            .unwrap()
    }
}

/// A form with small populations.
fn small(stretches: &str) -> FormCfg {
    let mut cfg = FormCfg::new(parse_stretches(stretches).unwrap());
    let pop = PopCfg {
        n: 4,
        replace: 1,
        retime: 1,
        last: 1,
        swap: 1,
        ..cfg.pass.pop
    };
    cfg.pass.pop = pop;
    cfg.pass.step = PopCfg { last: 2, ..pop };
    cfg
}

fn hand(p: &Position) -> Hand<'_> {
    Hand {
        id: p.id as u64,
        rules: RuleSet::default(),
        wall: &p.wall,
        actions: &p.actions,
    }
}

/// Figures that every pass has a part in.
fn of_all_passes(moves: Vec<f64>) -> Answer {
    let failed = Vec::new();
    Answer::Figures { moves, failed }
}

/// How many of the answers hold figures.
fn figured(answers: &[(usize, Answer)]) -> usize {
    let is = |a: &&(usize, Answer)| matches!(a.1, Answer::Figures { .. });
    answers.iter().filter(is).count()
}

#[test]
fn a_decision_asked_alone_reads_as_within_the_whole_hand() {
    let t = Tiny::new();
    let cfg = small("16:1x1@3,26:2x2");
    let p = t.position(32, 36);
    let whole = Form::new(hand(&p), &cfg, t.nets(), true).unwrap();
    assert_eq!(whole.jobs(), [(0, 0), (1, 0), (1, 1)]);
    let all = whole.run();
    assert_eq!(all.len(), whole.decisions.len());
    let (_, states) = hand(&p).decisions().unwrap();
    let mut in_stretch = [Vec::new(), Vec::new()];
    for ((i, answer), (actions, state)) in all.iter().zip(&states) {
        let d = &whole.decisions[*i];
        assert_eq!(d.actions, *actions);
        assert_eq!(d.moves, state.legal_actions_vec());
        if let Some(s) = d.stretch {
            in_stretch[s].push(*i);
            continue;
        }
        // Before the first stretch: the per-move model's figures.
        let all = t.early.figures(state);
        let of = |a: &Action| f64::from(all[usize::from(a.code())]);
        let want = d.moves.iter().map(of).collect();
        assert_eq!(answer, &of_all_passes(want), "decision {i}");
    }
    let early = all.len() - in_stretch[0].len() - in_stretch[1].len();
    assert!(early > 0 && in_stretch.iter().all(|s| s.len() > 1));
    assert!(figured(&all) > early + 2, "{} figures", figured(&all));

    for i in in_stretch.iter().map(|s| *s.last().unwrap()) {
        let actions = &p.actions[..whole.decisions[i].actions];
        let cut = Hand {
            actions,
            ..hand(&p)
        };
        let alone = Form::new(cut, &cfg, t.nets(), false).unwrap();
        assert_eq!(alone.run(), [all[i].clone()], "decision {i}");
    }
}

/// The deal of `rec` with other hidden tiles, and the actions that tell the
/// same public story in it.
fn other_deal(rec: &Record, rng: &mut ChaCha8Rng) -> Option<(Vec<Tile>, Vec<Action>)> {
    let wall = rec.free_layout(rng, 20_000)?;
    let mut s = State::from_wall(rec.rules, wall.clone());
    let mut actions = Vec::new();
    for it in &rec.items {
        s.apply(it.action);
        actions.push(it.action);
        while matches!(s.phase_name(), "claim" | "rob") {
            let p = s.current_player()?;
            let a = if p == rec.observer {
                match it.observer_declared {
                    Some(a) => a,
                    None => break, // the open window of the decision
                }
            } else {
                match it.outcome {
                    Outcome::Claim { seat, action } if seat as usize == p => action,
                    _ => Action::Pass,
                }
            };
            s.apply(a);
            actions.push(a);
        }
    }
    (s.current_player() == Some(rec.observer)).then_some((wall, actions))
}

#[test]
fn nothing_hidden_changes_a_figure_but_the_records_own_story() {
    let t = Tiny::new();
    let mut cfg = small("24:1x1@3");
    let p = t.position(32, 36);
    let rec = Record::new(RuleSet::default(), &p.wall, &p.actions)
        .unwrap()
        .without_marks();
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let (wall, actions) = other_deal(&rec, &mut rng).expect("another deal");
    let other = Record::new(RuleSet::default(), &wall, &actions).unwrap();
    assert_eq!(other.events.len(), rec.events.len());
    let thrown = |r: &Record| -> Vec<bool> {
        let of = |e: &Event| match e {
            Event::Discard { from_hand, .. } => Some(*from_hand),
            _ => None,
        };
        r.events.iter().filter_map(of).collect()
    };
    assert_ne!(thrown(&rec), thrown(&other), "the marks of the two deals");
    assert!((0..4).any(|s| rec.state.hand(s) != other.state.hand(s)));
    assert_eq!(rec.state.hand(rec.observer), other.state.hand(rec.observer));

    let there = Hand {
        wall: &wall,
        actions: &actions,
        ..hand(&p)
    };
    let mut run = |past: Past, hand: Hand| {
        cfg.past = past;
        Form::new(hand, &cfg, t.nets(), true).unwrap().run()
    };
    let guess = run(Past::Guess, hand(&p));
    assert!(figured(&guess) >= 3, "{} figures", figured(&guess));
    assert_eq!(guess, run(Past::Guess, there));
    let record = run(Past::Record, hand(&p));
    assert_ne!(
        guess, record,
        "whose story a deal carries makes no difference"
    );
    assert_ne!(record, run(Past::Record, there), "the marks were not read");
}

#[test]
fn the_engines_tables_serve_as_stored_ones_do() {
    let t = Tiny::new();
    let cfg = small("24:1x1@3");
    let p = t.position(32, 36);
    let hand = hand(&p);
    let run = |tables: TableSource| {
        let nets = Nets { tables, ..t.nets() };
        let form = Form::new(hand, &cfg, nets, true).unwrap();
        assert_eq!(form.jobs(), [(0, 0)]);
        let run = form.pass(0, 0);
        let counts = (run.pass.table_cuts, run.pass.no_table_cuts);
        let decisions = run.pass.cuts.len();
        (form.answers(&[run]), counts, decisions)
    };
    let engine = run(t.nets().tables);
    assert!(engine.2 > 1 && figured(&engine.0) > 1);
    assert_eq!(engine.1, (engine.2, 0), "a table at every decision");
    let (_, states) = hand.decisions().unwrap();
    let table = |s: &State| t.hands.table(&t.net.encode_input(s)).to_vec();
    let mut tables: Tables = states
        .iter()
        .map(|(actions, s)| (hand.table_id(*actions), table(s)))
        .collect();
    assert_eq!(run(TableSource::Stored(&tables)), engine);
    let bare = run(TableSource::None);
    assert_eq!(bare.1, (0, 0));
    assert_ne!(bare.0, engine.0, "the tables chose the same deals");
    // A file that lacks a decision: the pass goes on without a table there.
    tables.remove(&hand.table_id(p.actions.len()));
    let short = run(TableSource::Stored(&tables));
    assert_eq!(short.1, (engine.2 - 1, 1));

    // A hand model that reads the marks is no part of a form that keeps them
    // out: the tiny one with the flag and the numbers of `keep` taken away.
    let mut bytes = std::fs::read(data("hand-tiny.mjhm")).unwrap();
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let (flags, first) = (28, 36);
    let half = u32_at(&bytes, 32) == 1;
    let keep = 4 + u32_at(&bytes, first) as usize * if half { 2 } else { 4 };
    bytes[flags] &= !4;
    bytes.drain(first..first + keep);
    let reads = HandModel::from_bytes(&bytes).unwrap();
    assert!(!reads.blind() && t.hands.blind());
    let nets = Nets {
        tables: TableSource::Engine {
            model: &reads,
            net: &t.net,
        },
        ..t.nets()
    };
    // Nor is a per-move model with one mark let through, or a pricing by the
    // record's marks.
    let mut bytes = std::fs::read(data("ev-tiny.mjnn")).unwrap();
    let name = b"moves.keep";
    let named = bytes.windows(name.len()).position(|w| w == name).unwrap();
    let keep = named + name.len() + 12; // (its type, how many sizes, its size)
    let mark = keep + 4 * t.early.blind_inputs()[300];
    bytes[mark..mark + 4].copy_from_slice(&1.0f32.to_le_bytes());
    let ev = Arc::new(EvNet::from_bytes(&bytes).unwrap());
    let early = EvRule::new(Arc::clone(&t.net), ev, 0.0).unwrap();
    let early = Nets {
        early: Some(&early),
        ..t.nets()
    };
    let mut priced = cfg.clone();
    priced.pass.marks = true;
    let mut record = cfg.clone();
    record.past = Past::Record;
    for (cfg, nets, reader) in [
        (&cfg, nets, "the hand model reads"),
        (&cfg, early, "the per-move model reads"),
        (&priced, t.nets(), "the pricing of the guessed hands reads"),
    ] {
        let refused = Form::new(hand, cfg, nets, true).err().unwrap();
        assert!(refused.contains(reader), "{refused}");
        assert!(refused.contains("threw their tiles"), "{refused}");
    }
    assert!(Form::new(hand, &cfg, t.nets(), true).is_ok());
    assert!(Form::new(hand, &record, nets, true).is_ok());
}

#[test]
fn the_passes_join_in_any_order_and_a_failed_one_is_named() {
    let t = Tiny::new();
    let cfg = small("24:3x1");
    let p = t.position(32, 36);
    let form = Form::new(hand(&p), &cfg, t.nets(), false).unwrap();
    let i = form.decisions.len() - 1;
    let moves = form.decisions[i].moves.len();
    // Made-up play-outs, one deal a pass: nothing is played.
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let mut deal = || -> Row {
        let mut end = |_| (Vec::new(), Some(rng.gen_range(-30.0..30.0)));
        (0..moves).map(&mut end).collect()
    };
    let deals = [[deal()], [deal()], [deal()]];
    let pass = |number: usize| Given {
        stretch: 0,
        number,
        reads: vec![(i, Ok(&deals[number][..]))],
    };
    let join = |numbers: &[usize]| form.answers_from(numbers.iter().map(|&n| pass(n)).collect());
    let want = join(&[0, 1, 2]).unwrap();
    let mean = figures(&[&deals[0], &deals[1], &deals[2]], None);
    assert_eq!(want, [(i, of_all_passes(mean))]);
    assert!(form.json(&want)[0].get("failed").is_none());
    for order in [[0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
        assert_eq!(join(&order).unwrap(), want, "{order:?}");
    }

    let with = |read: Result<&[Row], &str>| {
        let reads = vec![(i, read)];
        form.answers_from(vec![pass(2), Given { reads, ..pass(1) }, pass(0)])
    };
    let dry = with(Err("no hands fit")).unwrap();
    let failed = vec!["pass 1: no hands fit".to_string()];
    let moves = figures(&[&deals[0], &deals[2]], None);
    assert_eq!(form.json(&dry)[0]["failed"], serde_json::json!(failed));
    assert_eq!(dry, [(i, Answer::Figures { moves, failed })]);

    // Not this hand's passes, each of them once.
    assert!(join(&[0, 1]).is_err());
    assert!(join(&[0, 1, 1, 2]).is_err());
    assert!(with(Ok(&[vec![(Vec::new(), Some(0.0))]])).is_err());
    let none = Given {
        reads: Vec::new(),
        ..pass(1)
    };
    assert!(form.answers_from(vec![pass(0), none, pass(2)]).is_err());
}

#[test]
fn a_win_on_offer_gets_no_figure() {
    let t = Tiny::new();
    let rules = RuleSet::default();
    // The dealer is dealt a hand of one suit that is complete.
    let mut rest = State::all_tiles(&rules);
    let mut wall = Vec::new();
    for k in [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 8, 8] {
        let tile = Tile::from_index(k);
        wall.push(rest.remove(rest.iter().position(|&x| x == tile).unwrap()));
    }
    wall.append(&mut rest);
    let mut s = State::from_wall(rules, wall.clone());
    assert!(s.legal_actions_vec().contains(&Action::SelfDrawnWin));
    let cfg = small("0:1x2");
    let id = 7;
    let first = Hand {
        id,
        rules,
        wall: &wall,
        actions: &[],
    };
    let form = Form::new(first, &cfg, t.nets(), true).unwrap();
    assert!(form.decisions[0].win);
    assert!(form.jobs().is_empty(), "nothing is played out");
    assert_eq!(form.run(), [(0, Answer::Win)]);

    // The dealer passes the win up. At its next decision the form reads again.
    let mut actions = vec![Action::Discard(Tile::from_index(3))];
    s.apply(actions[0]);
    let win = |s: &State| {
        let of = |a: &Action| matches!(a, Action::Win | Action::SelfDrawnWin);
        s.legal_actions_vec().iter().any(of)
    };
    while s.current_player() != Some(0) || win(&s) || s.legal_actions_vec().len() < 2 {
        let legal = s.legal_actions_vec();
        let quiet = |a: &&Action| matches!(a, Action::Pass | Action::Discard(_));
        let a = *legal.iter().rev().find(quiet).unwrap();
        s.apply(a);
        actions.push(a);
    }
    let next = Hand {
        actions: &actions,
        ..first
    };
    let form = Form::new(next, &cfg, t.nets(), true).unwrap();
    let answers = form.run();
    assert!(form.decisions.len() > 1);
    for (i, answer) in &answers {
        assert_eq!(form.decisions[*i].win, *answer == Answer::Win);
    }
    assert_eq!(figured(&answers[answers.len() - 1..]), 1);
}

#[test]
fn a_figure_is_the_mean_over_deals_and_passes() {
    // passes[pass][deal][move] = (value reads, end)
    let row = |a: ([f64; 2], f64), b: ([f64; 2], f64)| {
        vec![(a.0.to_vec(), Some(a.1)), (b.0.to_vec(), Some(b.1))]
    };
    let one = [
        row(([1.0, 2.0], 8.0), ([0.0, 4.0], 0.0)),
        row(([1.0, 4.0], 0.0), ([0.0, 8.0], 16.0)),
    ];
    // (a pass counts once, however many deals it holds)
    let two = [row(([1.0, 1.0], 12.0), ([0.0, 2.0], 4.0))];
    let passes = [&one[..], &two[..]];
    // The ends: (4 + 12) / 2 and (8 + 4) / 2.
    assert_eq!(figures(&passes, None), [8.0, 6.0]);
    // The second read: (3 + 1) / 2 and (6 + 2) / 2, moved up by 7 - 3.
    assert_eq!(figures(&passes, Some(1)), [6.0, 8.0]);
}

#[test]
fn stretches_are_read_from_text() {
    let s = parse_stretches(STRETCHES).unwrap();
    let sizes: Vec<_> = s.iter().map(|s| (s.from, s.passes, s.layouts)).collect();
    assert_eq!(sizes, [(24, 3, 48), (36, 3, 64), (48, 5, 128)]);
    assert_eq!(s[0].gaps, Some(12));
    assert_eq!(s[1].depths, [12]);
    assert!(s[2].depths.is_empty() && s[2].gaps.is_none());
    assert_eq!(s.iter().map(|s| s.seed).collect::<Vec<_>>(), [1, 2, 3]);
    for bad in ["", "24", "24:3", "24:3x", "24:3x48@", "a:3x48", "24:3x48,"] {
        assert!(parse_stretches(bad).is_err(), "{bad:?}");
    }
    // What the text can say and a form cannot do.
    let t = Tiny::new();
    let p = t.position(0, 80);
    let refused = |cfg: &FormCfg| Form::new(hand(&p), cfg, t.nets(), false).is_err();
    assert!(!refused(&small("24:3x48@12,36:3x64@12")));
    for bad in ["36:3x48,24:3x64", "24:0x48", "24:3x0"] {
        assert!(refused(&small(bad)), "{bad:?}");
    }
    let mut cfg = small("24:3x48@12");
    cfg.stretches[0].depths = vec![4, 8];
    assert!(refused(&cfg), "the gaps' depth is not read");
    cfg.stretches[0].depths = vec![12, 4];
    assert!(refused(&cfg), "the depths do not rise");
}
