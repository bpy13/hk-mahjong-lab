//! The per-move EV model's port against PyTorch, and the rule that plays by it
//! (plan 2026-11-16 Task 61).
//!
//! The data comes from `experiments/evmove_export.py fixture`: a small model with
//! random weights (`ev-tiny.mjnn`), its trunk as a playing network
//! (`ev-tiny-net.mjnn`), and made-up input rows with the figures PyTorch gives
//! them and the inputs the model must not read (`ev-tiny.json`).

use mahjong_games::{Game, Policy};
use mahjong_hk::{Action, RuleSet, State};
use mahjong_search::net::mark_inputs;
use mahjong_search::{Agent, Bot, EvNet, EvRule, Mlp, NetPolicy};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn fixture() -> Value {
    let text = std::fs::read_to_string(data("ev-tiny.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The fixture's input rows, each with PyTorch's figures.
fn rows(d: &Value, len: usize) -> Vec<(Vec<f32>, Vec<f64>)> {
    d["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let mut row = vec![0.0f32; len];
            for (i, v) in nums(&r["idx"]).iter().zip(nums(&r["val"])) {
                row[*i as usize] = v as f32;
            }
            (row, nums(&r["figures"]))
        })
        .collect()
}

fn gap(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn figures_match_pytorch() {
    let ev = EvNet::load(data("ev-tiny.mjnn")).unwrap();
    let d = fixture();
    let rows = rows(&d, ev.input_len());
    assert_eq!(rows.len(), 4);
    let mut worst = 0.0f64;
    let mut spread = 0.0f64;
    for (row, want) in &rows {
        let got = ev.figures(row);
        assert_eq!(got.len(), 134);
        assert_eq!(want.len(), 134);
        for (g, w) in got.iter().zip(want) {
            worst = worst.max((f64::from(*g) - w).abs());
        }
        let (lo, hi) = want
            .iter()
            .fold((f64::MAX, f64::MIN), |(lo, hi), &w| (lo.min(w), hi.max(w)));
        spread = spread.max(hi - lo);
    }
    assert!(spread > 10.0, "the fixture's figures span {spread} points");
    assert!(worst < 1e-3, "largest gap to PyTorch: {worst} points");
}

#[test]
fn drawn_tile_marks_are_not_read() {
    let ev = EvNet::load(data("ev-tiny.mjnn")).unwrap();
    let d = fixture();
    let marks: Vec<usize> = nums(&d["marks"]).iter().map(|&i| i as usize).collect();
    assert_eq!(marks.len(), 489);
    let mut rising = marks.clone();
    rising.sort_unstable();
    assert_eq!(ev.blind_inputs(), rising);
    assert_eq!(mark_inputs(ev.inputs()), rising);
    assert!(ev.blind());
    let (row, _) = rows(&d, ev.input_len()).remove(0);
    assert!(
        marks.iter().any(|&i| row[i] != 0.0),
        "the row sets some marks"
    );
    let base = ev.figures(&row);

    let mut flipped = row.clone();
    for &i in &marks {
        flipped[i] = 1.0 - flipped[i];
    }
    assert_eq!(
        ev.figures(&flipped),
        base,
        "the marks do not reach the model"
    );

    // Inputs the model reads do move its figures.
    let mut other = row.clone();
    let mut changed = 0;
    for (i, v) in other.iter_mut().enumerate() {
        if changed < 40 && i % 97 == 0 && !marks.contains(&i) {
            *v = 1.0 - *v;
            changed += 1;
        }
    }
    assert_eq!(changed, 40);
    assert!(gap(&ev.figures(&other), &base) > 0.01);
}

#[test]
fn each_reader_refuses_the_other_file() {
    let ev = std::fs::read(data("ev-tiny.mjnn")).unwrap();
    let net = std::fs::read(data("ev-tiny-net.mjnn")).unwrap();
    assert!(EvNet::from_bytes(&ev).is_ok());
    assert!(Mlp::from_bytes(&net).is_ok());

    let e = Mlp::from_bytes(&ev).unwrap_err();
    assert!(e.contains("unknown MJNN v3 architecture"), "{e}");
    let e = EvNet::from_bytes(&net).unwrap_err();
    assert!(e.contains("unknown MJNN v3 architecture"), "{e}");
}

#[test]
fn damaged_files_are_refused() {
    let ev = std::fs::read(data("ev-tiny.mjnn")).unwrap();

    let mut v2 = ev.clone();
    v2[4] = 2;
    let e = EvNet::from_bytes(&v2).unwrap_err();
    assert!(e.contains("not an MJNN version 3 file"), "{e}");

    // A file cut anywhere is an error, never a panic.
    for len in (0..ev.len()).step_by(997).chain([ev.len() - 1]) {
        assert!(EvNet::from_bytes(&ev[..len]).is_err(), "cut at {len}");
    }
    let mut long = ev.clone();
    long.push(0);
    let e = EvNet::from_bytes(&long).unwrap_err();
    assert!(e.contains("after the last tensor"), "{e}");

    // The mask holds 0 and 1 only. Its numbers follow the name, the number type,
    // the count of dimensions and the one dimension (4 bytes each).
    let name = b"moves.keep";
    let at = ev
        .windows(name.len())
        .position(|w| w == name)
        .expect("the mask's tensor")
        + name.len()
        + 12;
    assert_eq!(ev[at..at + 4], 1.0f32.to_le_bytes());
    let mut half = ev.clone();
    half[at..at + 4].copy_from_slice(&0.5f32.to_le_bytes());
    let e = EvNet::from_bytes(&half).unwrap_err();
    assert!(e.contains("moves.keep"), "{e}");
}

/// Decisions of a few hands that the lab's `value` bot plays: the state and its
/// legal moves, wherever more than one move is legal.
fn decisions(hands: u64) -> Vec<(State, Vec<Action>)> {
    let bot = Bot::by_name("value").unwrap();
    let mut out = Vec::new();
    for seed in 0..hands {
        let mut rng = SmallRng::seed_from_u64(40 + seed);
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        while !s.is_terminal() {
            let legal = s.legal_actions_vec();
            if legal.len() > 1 {
                out.push((s.clone(), legal.clone()));
            }
            let a = bot.choose(&s, &legal, &mut rng);
            s.apply(a);
        }
    }
    out
}

fn models() -> (Arc<Mlp>, Arc<EvNet>) {
    (
        Arc::new(Mlp::load(data("ev-tiny-net.mjnn")).unwrap()),
        Arc::new(EvNet::load(data("ev-tiny.mjnn")).unwrap()),
    )
}

fn is_win(a: &Action) -> bool {
    matches!(a, Action::Win | Action::SelfDrawnWin)
}

#[test]
fn the_rule_plays_by_its_definition() {
    let (net, ev) = models();
    let rule = |margin: f64| EvRule::new(Arc::clone(&net), Arc::clone(&ev), margin).unwrap();
    let (never, always) = (rule(1e9), rule(0.0));
    let first_choice = NetPolicy(Arc::clone(&net));
    let positions = decisions(3);
    assert!(positions.len() > 100, "{} decisions", positions.len());
    let mut rng = SmallRng::seed_from_u64(1);

    // The lead of the EV model's best legal move over the network's first choice.
    let mut leads = Vec::new();
    let mut wins = 0;
    for (s, legal) in &positions {
        if let Some(&w) = legal.iter().find(|a| is_win(a)) {
            wins += 1;
            assert_eq!(always.choose(s, legal, &mut rng), w);
            assert_eq!(never.choose(s, legal, &mut rng), w);
            continue;
        }
        let first = first_choice.choose(s, legal, &mut rng);
        assert_eq!(never.choose(s, legal, &mut rng), first);

        // The best figure among the legal moves, the lowest action code among equals.
        let q = always.figures(s);
        assert_eq!(q, ev.figures(&net.encode_input(s)));
        let mut top = legal[0];
        for &a in legal {
            let (qa, qt) = (q[a.code() as usize], q[top.code() as usize]);
            if qa > qt || (qa == qt && a.code() < top.code()) {
                top = a;
            }
        }
        assert_eq!(always.choose(s, legal, &mut rng), top);
        let lead = f64::from(q[top.code() as usize]) - f64::from(q[first.code() as usize]);
        assert!(lead >= 0.0);
        let (i, j, l) = always.read(s, legal);
        assert_eq!((legal[i], legal[j], l), (first, top, lead));
        leads.push((s, legal, first, top, lead));
    }
    assert!(wins > 0, "no hand offered a win");

    // A margin in the middle of the leads seen: at or above it the EV model's move
    // plays, below it the first choice does.
    let mut sorted: Vec<f64> = leads.iter().map(|x| x.4).filter(|&l| l > 0.0).collect();
    sorted.sort_by(f64::total_cmp);
    let margin = sorted[sorted.len() / 2];
    let mid = rule(margin);
    assert_eq!(mid.margin(), margin);
    let (mut by_ev, mut by_net) = (0, 0);
    for &(s, legal, first, top, lead) in &leads {
        let got = mid.choose(s, legal, &mut rng);
        if lead >= margin {
            assert_eq!(got, top);
            by_ev += usize::from(top != first);
        } else {
            assert_eq!(got, first);
            by_net += usize::from(top != first);
        }
    }
    assert!(by_ev > 20 && by_net > 20, "{by_ev} and {by_net} decisions");
}

#[test]
fn the_rule_refuses_what_it_cannot_play() {
    let (net, ev) = models();
    for margin in [-0.5, f64::NAN, f64::INFINITY] {
        assert!(EvRule::new(Arc::clone(&net), Arc::clone(&ev), margin).is_err());
    }
    // A network that reads another input row.
    let other = Arc::new(Mlp::load(data("race-belief-tiny.mjnn")).unwrap());
    assert_ne!(other.inputs(), ev.inputs());
    assert!(EvRule::new(other, ev, 2.0).is_err());
}

#[test]
fn the_agent_spec_builds_the_rule() {
    let (net, ev) = (data("ev-tiny-net.mjnn"), data("ev-tiny.mjnn"));
    let (net, ev) = (net.to_str().unwrap(), ev.to_str().unwrap());
    let agent = Agent::parse(&format!("evrule:path={net},ev={ev}")).unwrap();
    assert!(matches!(&agent, Agent::EvRule(r) if r.margin() == 2.0));
    let agent3 = Agent::parse(&format!("evrule:path={net},ev={ev},margin=3.5")).unwrap();
    assert!(matches!(&agent3, Agent::EvRule(r) if r.margin() == 3.5));

    for bad in [
        format!("evrule:path={net}"),
        format!("evrule:ev={ev}"),
        format!("evrule:path={net},ev={ev},margin=-1"),
        format!("evrule:path={net},ev={ev},margin=x"),
        format!("evrule:path={net},ev={ev},samples=4"),
        format!("evrule:path={net},ev={net}"),
        format!("evrule:path={ev},ev={ev}"),
    ] {
        assert!(Agent::parse(&bad).is_err(), "{bad}");
    }

    // The agent plays the rule's move and offers no search analysis.
    let (n, e) = models();
    let rule = EvRule::new(n, e, 2.0).unwrap();
    let mut rng = SmallRng::seed_from_u64(2);
    for (s, legal) in decisions(1) {
        let want = rule.choose(&s, &legal, &mut rng);
        assert_eq!(agent.choose(&s, &legal, &mut rng), want);
        assert!(agent.search(&s, &legal, &mut rng).is_none());
    }
}
