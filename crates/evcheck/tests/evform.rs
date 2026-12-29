//! The program of the whole-hand form (`src/bin/evform.rs`; plan 2026-11-16
//! Tasks 104 and 105). On the record's own story `cmd=read` writes the hands
//! of `evkey cmd=carry` and the play-outs `evgrid` reads on them, `cmd=table`
//! writes a tables file that `evkey` takes, and `cmd=hand` states the same
//! play-outs as a figure for every move. Tiny networks stand in and the sizes
//! are small: the test build is slow. No figure is read against a key here.

mod common;

use common::{run, tiny_value_net};
use mahjong_evcheck::positions::Position;
use mahjong_hk::{RuleSet, State};
use mahjong_tiles::Tile;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const PASSES: usize = 2;
const LAYOUTS: usize = 3;

fn read(path: PathBuf) -> Value {
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    serde_json::from_str(&text).unwrap()
}

/// A position whose first decision has a win on offer: the dealer is dealt a
/// complete hand of one suit.
fn dealt_a_win() -> Position {
    let mut rest = State::all_tiles(&RuleSet::default());
    let mut wall = Vec::new();
    for k in [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 8, 8] {
        let tile = Tile::from_index(k);
        wall.push(rest.remove(rest.iter().position(|&x| x == tile).unwrap()));
    }
    wall.append(&mut rest);
    Position {
        id: 1,
        hand: 0,
        seat: 0,
        discards: 0,
        call: false,
        wall,
        actions: Vec::new(),
    }
}

/// The figures of `cmd=hand` from a grid's rounded play-outs: a pass is
/// `LAYOUTS` rows, and the reads after 8 discards state the gaps.
fn figures(net: &Value) -> Vec<f64> {
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let means = |what: &str| -> Vec<f64> {
        let rows = net[what].as_array().unwrap();
        assert_eq!(rows.len(), PASSES * LAYOUTS);
        let of = |m: usize| -> Vec<f64> { rows.iter().map(|r| r[m].as_f64().unwrap()).collect() };
        (0..rows[0].as_array().unwrap().len())
            .map(|m| mean(&of(m)))
            .collect()
    };
    let (ends, reads) = (means("full"), means("d8"));
    let up = mean(&ends) - mean(&reads);
    reads.iter().map(|r| r + up).collect()
}

#[test]
fn the_form_writes_what_the_labs_programs_write() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = std::env::temp_dir().join(format!("evform-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let data = |name: &str| root.join("../search/tests/data").join(name);
    let arg = |k: &str, p: &Path| format!("{k}={}", p.to_string_lossy());
    let words = |s: &str| -> Vec<String> { s.split(' ').map(str::to_string).collect() };

    // A call and a turn late in a hand (short play-outs), and a win on offer.
    let ids = [507u64, 549];
    let all = std::fs::read_to_string(root.join("tests/data/review-positions.jsonl")).unwrap();
    let mut lines: Vec<String> = all
        .lines()
        .filter(|l| {
            let v: Value = serde_json::from_str(l).unwrap();
            ids.contains(&v["id"].as_u64().unwrap())
        })
        .map(str::to_string)
        .collect();
    assert_eq!(lines.len(), ids.len());
    lines.push(dealt_a_win().to_json().to_string());
    let positions = arg("positions", &dir.join("positions.jsonl"));
    std::fs::write(dir.join("positions.jsonl"), lines.join("\n") + "\n").unwrap();

    let player = dir.join("player.mjnn");
    std::fs::write(&player, tiny_value_net()).unwrap();
    let value = data("ev-tiny-net.mjnn");
    let pair = data("pair-tiny-suit.mjnn");
    let tables = dir.join("tables.jsonl");
    let form = |cmd: &str, out: &str, more: &[String]| {
        let mut a = vec![
            format!("cmd={cmd}"),
            positions.clone(),
            arg("out", &dir.join(out)),
            arg("value", &value),
        ];
        a.extend(more.iter().cloned());
        run(env!("CARGO_BIN_EXE_evform"), &a);
    };
    form(
        "table",
        "tables.jsonl",
        &[arg("hand_model", &data("hand-tiny.mjhm"))],
    );

    // The lab's chain: the hands, their layouts as text, and the readings.
    let mut a = words("cmd=carry n=4 marks=0 adapt=1 lean=2 clast=2 seed=3 threads=2");
    a.extend(words("table_start=1 table_offers=1 cut_from=40"));
    a.extend([format!("halves={PASSES}"), format!("layouts={LAYOUTS}")]);
    a.extend([
        positions.clone(),
        arg("out", &dir.join("carry")),
        arg("net", &player),
        arg("seat_pair", &pair),
        arg("cut_tables", &tables),
    ]);
    run(env!("CARGO_BIN_EXE_evkey"), &a);
    std::fs::create_dir_all(dir.join("lay")).unwrap();
    for id in ids {
        let name = format!("pos-{id:05}.json");
        let v = read(dir.join("carry").join(&name));
        let layouts: Vec<&Value> = v["halves"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|h| h["hands"].as_array().unwrap())
            .collect();
        let text = json!({ "layouts": layouts }).to_string();
        std::fs::write(dir.join("lay").join(&name), text).unwrap();
    }
    let n = PASSES * LAYOUTS;
    let mut a = words("net_full=1 net_belief=1 walks=none depths=4,8 seed=5 threads=2");
    a.extend([format!("layouts={n}"), format!("net_layouts={n}")]);
    a.extend([
        positions.clone(),
        arg("out", &dir.join("grid")),
        arg("net", &value),
        arg("play_net", &player),
        arg("belief", &data("race-belief-tiny.mjnn")),
        arg("layouts_dir", &dir.join("lay")),
    ]);
    run(env!("CARGO_BIN_EXE_evgrid"), &a);

    // The same from the routine, on the record's own story.
    let stretch = format!("form=40:{PASSES}x{LAYOUTS}@8");
    let mut sizes = words("depths=4,8 seeds=3 read_seed=5 n=4 threads=2");
    sizes.extend([
        stretch.clone(),
        arg("player", &player),
        arg("pair", &pair),
        arg("tables", &tables),
    ]);
    let with = |more: &[String]| -> Vec<String> { [&sizes[..], more].concat() };
    form(
        "read",
        "mine",
        &with(&["past=record".into(), arg("grid", &dir.join("mine-grid"))]),
    );
    for id in ids {
        let name = format!("pos-{id:05}.json");
        let (lab, mine) = (
            read(dir.join("carry").join(&name)),
            read(dir.join("mine").join(&name)),
        );
        for k in [
            "id",
            "hand",
            "seat",
            "discards",
            "call",
            "cuts",
            "cut_from",
            "seat_net",
            "seat_pair",
            "adapt",
            "table_offers",
            "table_start",
        ] {
            assert!(!mine[k].is_null(), "position {id}: no {k}");
            assert_eq!(mine[k], lab[k], "position {id}: {k}");
        }
        let halves = |v: &Value| v["halves"].as_array().unwrap().clone();
        assert_eq!(halves(&mine).len(), PASSES);
        for (h, q) in halves(&mine).iter().zip(&halves(&lab)) {
            for k in [
                "hands",
                "logw",
                "joined",
                "triples",
                "cuts",
                "calls",
                "fresh_runs",
                "carried_steps",
                "table_cuts",
                "no_table_cuts",
            ] {
                assert!(!h[k].is_null(), "position {id}: no {k}");
                assert_eq!(h[k], q[k], "position {id}: {k}");
            }
            assert_eq!(h["no_table_cuts"], 0);
        }
        let name = format!("grid-{id:05}.json");
        let (lab, mine) = (
            read(dir.join("grid").join(&name)),
            read(dir.join("mine-grid").join(&name)),
        );
        for k in ["id", "moves", "legal", "win_legal", "depths", "seed"] {
            assert!(!mine[k].is_null(), "position {id}: no {k}");
            assert_eq!(mine[k], lab[k], "position {id}: {k}");
        }
        let net = |v: &Value| v["sources"]["belief"]["net"].clone();
        let rows = net(&mine)["d8"].as_array().unwrap().len();
        assert_eq!(rows, n);
        assert_eq!(net(&mine), net(&lab), "position {id}: the play-outs");
    }
    // A win on offer: no review, in both programs' files.
    assert!(read(dir.join("mine/pos-00001.json"))["skipped"].is_string());
    assert_eq!(
        read(dir.join("mine-grid/grid-00001.json")),
        read(dir.join("grid/grid-00001.json"))
    );

    // Every decision of the hand, the last one from the same play-outs.
    let early = arg("early", &data("ev-tiny.mjnn"));
    let whole = ["past=record".to_string(), early];
    form("hand", "hands", &with(&whole));
    for id in ids {
        let v = read(dir.join(format!("hands/hand-{id:05}.json")));
        let decisions = v["decisions"].as_array().unwrap();
        assert!(decisions.len() > 5);
        for d in decisions {
            let moves = d["moves"].as_array().unwrap().len();
            assert_eq!(d["figures"].as_array().unwrap().len(), moves);
            let late = d["discards"].as_u64().unwrap() >= 40;
            assert_eq!(d["stretch"], if late { json!(0) } else { Value::Null });
        }
        let grid = read(dir.join(format!("mine-grid/grid-{id:05}.json")));
        let last = decisions.last().unwrap();
        assert_eq!(last["moves"], grid["moves"]);
        let want = figures(&grid["sources"]["belief"]["net"]);
        for (x, w) in last["figures"].as_array().unwrap().iter().zip(want) {
            assert!((x.as_f64().unwrap() - w).abs() < 0.003, "position {id}");
        }
    }
    let win = read(dir.join("hands/hand-00001.json"));
    assert_eq!(win["decisions"][0]["win_legal"], true);
    assert!(win["passes"].as_array().unwrap().is_empty());

    // A guessed deal with a story of its own: the hands are the same.
    form(
        "read",
        "guess",
        &with(&[arg("grid", &dir.join("guess-grid"))]),
    );
    for id in ids {
        let hands = |out: &str| -> Vec<Value> {
            let v = read(dir.join(format!("{out}/pos-{id:05}.json")));
            let halves = v["halves"].as_array().unwrap();
            halves.iter().map(|h| h["hands"].clone()).collect()
        };
        assert_eq!(hands("guess"), hands("mine"), "position {id}");
        let g = read(dir.join(format!("guess-grid/grid-{id:05}.json")));
        assert_eq!(g["past"], "guess");
        let rows = g["sources"]["belief"]["net"]["full"].as_array().unwrap();
        assert_eq!(rows.len(), n);
    }

    // An option that cannot be met is refused, and so are files of another
    // form in a folder; the folder's own command goes on where it stopped.
    form("hand", "hands", &with(&whole));
    for (out, extra, why) in [
        ("refused", "form=40:2x3@12", "a bad stretch"),
        ("refused", "seeds=3,4", "one seed, or one for each stretch"),
        ("refused", "past=both", "guess or record"),
        ("hands", "seeds=4", "made with other options"),
    ] {
        let mut a = vec![
            "cmd=hand".to_string(),
            positions.clone(),
            arg("out", &dir.join(out)),
            arg("value", &value),
        ];
        a.extend(with(&whole));
        a.push(extra.to_string());
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_evform"))
            .args(a)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{extra}");
        let said = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(said.contains(why), "{extra}: {said}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
