//! The carried pass as a library object (`mahjong_evcheck::carry`; plan
//! 2026-11-16 Task 104): one pass serves every decision of a hand, a late
//! start steps over the earlier decisions, a pass counts the tables it was
//! given, and the tables' parser reads a tables file. A tiny network and small
//! populations: the test build is slow. `tests/evkey.rs` runs the same pass
//! through `evkey cmd=carry`.

use mahjong_evcheck::carry::{parse_tables, At, Joined, Pass, PassCfg, SeatTable, Stop, TableAt};
use mahjong_evcheck::hands::{earlier_choices, PopCfg};
use mahjong_evcheck::positions::{draw_position, Position};
use mahjong_evcheck::{Model, Record};
use mahjong_hk::{Action, RuleSet, NUM_ACTION_CODES};
use mahjong_search::features::STATE_LEN;
use mahjong_search::Mlp;
use mahjong_tiles::NUM_KINDS;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;

/// A small random policy network (copy of `tests/sampler.rs`'s).
fn model(seed: u64, sharp: f32) -> Model {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let hidden = 16usize;
    let mut b = b"MJNN".to_vec();
    b.extend(1u32.to_le_bytes());
    b.extend(2u32.to_le_bytes());
    for (out, inp, scale) in [
        (hidden, STATE_LEN, 0.15f32),
        (NUM_ACTION_CODES, hidden, sharp),
    ] {
        b.extend((out as u32).to_le_bytes());
        b.extend((inp as u32).to_le_bytes());
        for _ in 0..out * inp {
            b.extend((rng.gen_range(-1.0f32..1.0) * scale).to_le_bytes());
        }
        for _ in 0..out {
            b.extend(0.0f32.to_le_bytes());
        }
    }
    Model::new(Arc::new(Mlp::from_bytes(&b).expect("a v1 network")))
}

/// Positions of the model's own hands with `from` to `to` discards.
fn positions(m: &Model, n: usize, from: usize, to: usize) -> Vec<Position> {
    (0u64..)
        .filter_map(|h| draw_position(m, 16, h, 30))
        .filter(|p| (from..=to).contains(&p.discards))
        .take(n)
        .collect()
}

/// Small populations: the test build is slow.
const QUICK: PopCfg = PopCfg {
    n: 6,
    replace: 1,
    retime: 1,
    ess: 0.5,
    last: 1,
    steps: 60,
    swap: 1,
};

fn cfg(cut_from: usize) -> PassCfg {
    PassCfg {
        pop: QUICK,
        step: PopCfg { last: 2, ..QUICK },
        eps: 0.2,
        shape: 0.0,
        adapt: true,
        marks: false,
        table_offers: false,
        table_start: false,
        cut_from,
    }
}

/// The player of position `p` and the decisions a pass steps through on the
/// way to it: the actions played before each, the position's own last.
fn cuts(p: &Position) -> (usize, Vec<usize>) {
    let rules = RuleSet::default();
    let obs = Record::new(rules, &p.wall, &p.actions)
        .expect("a record")
        .observer;
    let mut cuts = earlier_choices(rules, &p.wall, &p.actions, obs);
    cuts.push(p.actions.len());
    (obs, cuts)
}

fn at<'a>(
    p: &'a Position,
    obs: usize,
    cuts: &[usize],
    c: usize,
    last: bool,
    table: TableAt<'a>,
) -> At<'a> {
    At {
        rules: RuleSet::default(),
        wall: &p.wall,
        actions: &p.actions[..cuts[c]],
        observer: obs,
        index: c,
        last,
        table,
    }
}

/// The discards among the first `upto` actions of `p`.
fn discards(p: &Position, upto: usize) -> usize {
    p.actions[..upto]
        .iter()
        .filter(|a| matches!(a, Action::Discard(_)))
        .count()
}

/// What a join gave, in a shape that compares bit for bit.
type Drawn = Result<Option<(Vec<String>, Vec<u64>, Vec<[usize; 3]>)>, Stop>;

fn drawn(r: Result<Option<Joined>, Stop>) -> Drawn {
    r.map(|j| {
        j.map(|j| {
            (
                j.hands,
                j.logw.iter().map(|x| x.to_bits()).collect(),
                j.picks,
            )
        })
    })
}

#[test]
fn one_pass_serves_every_decision() {
    // A pass that goes on draws at each decision the layouts of a pass that
    // stops there (as `evkey cmd=carry` runs to a position): the join reads a
    // copy of the pass's generator, so the lines play forward untouched.
    let m = model(6, 1.2);
    let cfg = cfg(0);
    let (mut layouts, mut carried, mut stops) = (0, 0, 0);
    for p in positions(&m, 2, 6, 10) {
        let (obs, cuts) = cuts(&p);
        let mut whole = Pass::new(5, p.id as u64, 1);
        let all: Vec<Drawn> = (0..cuts.len())
            .map(|c| {
                let here = at(&p, obs, &cuts, c, false, TableAt::Unused);
                drawn(whole.layouts(&here, &cfg, &m, 5))
            })
            .collect();
        carried += whole.carried_steps;
        assert!(whole.fresh_runs >= 3, "each seat drew new lines once");
        assert_eq!(whole.table_cuts + whole.no_table_cuts, 0, "no tables");
        // A pass to the position itself, and one to a decision on the way.
        for j in [cuts.len() - 1, cuts.len() / 2] {
            let mut pass = Pass::new(5, p.id as u64, 1);
            let mut got = None;
            for c in 0..=j {
                let here = at(&p, obs, &cuts, c, c == j, TableAt::Unused);
                if c == j {
                    got = Some(drawn(pass.layouts(&here, &cfg, &m, 5)));
                } else {
                    let _ = pass.step(&here, &cfg, &m, |_, _| ());
                }
            }
            let got = got.expect("the pass reached the decision");
            assert_eq!(all[j], got, "position {}, decision {j}", p.id);
            match got {
                Ok(Some((hands, _, _))) => {
                    assert_eq!(hands.len(), 5);
                    assert!(hands.iter().all(|h| h.len() == 3 * NUM_KINDS));
                    layouts += hands.len();
                }
                _ => stops += 1,
            }
        }
        // Another pass of the same hand draws other lines.
        let mut other = Pass::new(5, p.id as u64, 0);
        let here = at(&p, obs, &cuts, 0, false, TableAt::Unused);
        let first = drawn(other.layouts(&here, &cfg, &m, 5));
        assert!(first != all[0] || first.is_err(), "pass 0 against pass 1");
    }
    assert!(layouts >= 10, "{layouts} layouts compared, {stops} stops");
    assert!(carried > 0, "lines were played forward");
}

/// A table that gives every count of every kind the same chance.
fn flat_tables() -> Vec<SeatTable> {
    vec![[[0.2; 5]; NUM_KINDS]; 3]
}

#[test]
fn a_late_start_steps_over_the_earlier_decisions() {
    // With `cut_from` a pass leaves the decisions before that discard alone,
    // but never the one asked for; and it counts the tables it was given.
    let m = model(6, 1.2);
    let p = positions(&m, 1, 9, 14).remove(0);
    let (obs, cuts) = cuts(&p);
    let from = 5;
    let tables = flat_tables();
    let mut cfg = cfg(from);
    cfg.table_start = true;
    cfg.table_offers = true;
    let mut pass = Pass::new(9, p.id as u64, 0);
    let (mut early, mut reached) = (0, 0);
    for (c, &upto) in cuts.iter().enumerate() {
        let last = c + 1 == cuts.len();
        let here = at(&p, obs, &cuts, c, last, TableAt::At(&tables));
        let before = pass.cuts.len();
        let got = pass.step(&here, &cfg, &m, |cut, _| {
            cut.lines.iter().map(Vec::len).sum::<usize>()
        });
        if !last && discards(&p, upto) < from {
            assert_eq!(got, Err(Stop::Early), "decision {c}");
            assert_eq!(
                pass.cuts.len(),
                before,
                "an early decision leaves no report"
            );
            early += 1;
            continue;
        }
        assert_ne!(got, Err(Stop::Early), "decision {c}");
        if pass.cuts.len() > before {
            reached += 1;
            let report = pass.cuts.last().unwrap();
            assert_eq!(report.actions, upto);
            assert_eq!(report.discards, discards(&p, upto));
            assert_eq!(report.seats.len(), 3);
            if let Ok(lines) = got {
                assert_eq!(lines, report.seats.iter().map(|s| s.lines).sum::<usize>());
            }
        }
    }
    assert!(early > 0 && reached > 0, "{early} early, {reached} reached");
    assert_eq!(
        pass.table_cuts, reached,
        "a table at every decision reached"
    );
    assert_eq!(pass.no_table_cuts, 0);
    assert_eq!(
        pass.calls,
        pass.cuts
            .iter()
            .flat_map(|c| &c.seats)
            .map(|s| s.evals)
            .sum::<usize>()
    );
    // The same decisions with no table for them.
    let mut bare = Pass::new(9, p.id as u64, 0);
    for c in 0..cuts.len() {
        let here = at(&p, obs, &cuts, c, c + 1 == cuts.len(), TableAt::Missing);
        let _ = bare.step(&here, &cfg, &m, |_, _| ());
    }
    assert_eq!((bare.table_cuts, bare.no_table_cuts), (0, bare.cuts.len()));

    // A table no hand can follow leaves a seat without a guide. The pass ends
    // there: a later step is refused.
    let none: Vec<SeatTable> = vec![[[1.0, 0.0, 0.0, 0.0, 0.0]; NUM_KINDS]; 3];
    let mut strict = cfg;
    strict.eps = 0.0;
    let mut pass = Pass::new(9, p.id as u64, 0);
    let last = cuts.len() - 1;
    let here = at(&p, obs, &cuts, last, true, TableAt::At(&none));
    let got = pass.step(&here, &strict, &m, |_, _| ());
    assert!(matches!(got, Err(Stop::Guide(_, false))), "{got:?}");
    let again = at(&p, obs, &cuts, last, true, TableAt::At(&tables));
    assert_eq!(pass.step(&again, &cfg, &m, |_, _| ()), Err(Stop::Ended));
}

#[test]
fn the_parser_reads_a_tables_file() {
    // One line a decision: its number and 510 chances, seat by seat, kind by
    // kind, counts 0 to 4.
    let line = |id: usize, n: usize| {
        let p: Vec<String> = (0..n).map(|i| format!("{}", i as f64 / 8.0)).collect();
        format!("{{\"id\": {id}, \"p\": [{}]}}", p.join(", "))
    };
    let text = format!("{}\n\n{}\n", line(700_041, 510), line(12, 510));
    let tables = parse_tables(&text).expect("two decisions");
    assert_eq!(tables.len(), 2);
    let t = &tables[&700_041];
    assert_eq!(t.len(), 3);
    for (seat, kind, count) in [(0, 0, 0), (0, 33, 4), (1, 0, 0), (2, 17, 3), (2, 33, 4)] {
        let i = seat * NUM_KINDS * 5 + kind * 5 + count;
        assert_eq!(
            t[seat][kind][count],
            i as f64 / 8.0,
            "seat {seat} kind {kind}"
        );
    }
    assert!(parse_tables(&line(1, 509)).is_err(), "a short line");
    assert!(parse_tables("{\"p\": []}").is_err(), "no id");
    assert!(parse_tables("{\"id\": 3}").is_err(), "no chances");
    assert!(parse_tables("not json").is_err());
    assert!(parse_tables("").expect("an empty file").is_empty());
}
