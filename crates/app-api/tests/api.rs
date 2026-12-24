//! End-to-end tests of the JSON calls, as the app will use them.

use mahjong_app_api::Api;
use serde_json::{json, Value};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Tests that check `budget_used_ms` hold this lock exclusively, so they never share the CPU
/// with other tests of this file; under contention a search overruns its wall-clock budget.
static CPU: RwLock<()> = RwLock::new(());

fn shared() -> (RwLockReadGuard<'static, ()>, Api) {
    (CPU.read().unwrap_or_else(|e| e.into_inner()), Api::new())
}

fn exclusive() -> (RwLockWriteGuard<'static, ()>, Api) {
    (CPU.write().unwrap_or_else(|e| e.into_inner()), Api::new())
}

const GRADES: [&str; 6] = ["best", "great", "good", "inaccuracy", "mistake", "blunder"];

fn parse(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|e| panic!("bad JSON {e}: {s}"))
}

fn ok(s: &str) -> Value {
    let v = parse(s);
    assert!(v.get("error").is_none(), "unexpected error: {v}");
    assert_eq!(v["api"], 0, "every response carries api 0: {v}");
    v
}

fn error_code(s: &str) -> String {
    let v = parse(s);
    assert_eq!(v["api"], 0);
    v["error"]["code"]
        .as_str()
        .unwrap_or_else(|| panic!("expected an error, got {v}"))
        .to_string()
}

fn new_game(api: &mut Api, seed: u64) -> String {
    let v = ok(&api.new_game(&json!({ "seats": 4, "seed": seed, "human_seats": [0] }).to_string()));
    v["game_id"].as_str().unwrap().to_string()
}

/// Plays the hand to the end with `level` bots in every seat; returns the
/// number of actions and the last event list.
fn play_out(api: &mut Api, id: &str, level: &str) -> (usize, Vec<Value>) {
    let mut n = 0;
    let mut last = Vec::new();
    loop {
        let view = ok(&api.view(id, 0));
        if view["over"].as_bool().unwrap() {
            return (n, last);
        }
        let action = ok(&api.bot_action(id, level, 200));
        let r = ok(&api.apply(id, &action.to_string()));
        last = r["events"].as_array().unwrap().clone();
        n += 1;
        assert!(n < 1000, "the hand never ends");
    }
}

/// Wall-clock check for the two tests that time whole games: asserted in release
/// builds only, because a loaded machine runs a debug build too slowly to judge.
fn timing_ok(budget_ms: u64, used_ms: u64) -> bool {
    cfg!(debug_assertions) || within_budget(budget_ms, used_ms)
}
/// Whether a call kept to its budget: the contract allows 20% over, plus a
/// little fixed slack. A debug build is many times slower than the release
/// build the app ships, and the solver always runs at least one batch of
/// samples, so debug builds get more room.
fn within_budget(budget_ms: u64, used_ms: u64) -> bool {
    let allowed = budget_ms * 12 / 10 + 200;
    if cfg!(debug_assertions) {
        used_ms < allowed * 8
    } else {
        used_ms < allowed
    }
}

fn hand_over(events: &[Value]) -> &Value {
    let e = events.last().unwrap();
    assert_eq!(e["type"], "event.hand_over", "{events:?}");
    e
}

#[test]
fn meta_lists_variants_levels_and_keys() {
    let (_cpu, api) = shared();
    let m = ok(&api.meta());
    assert_eq!(m["game"], "mahjong");
    assert_eq!(m["seats"], json!([4, 4]));
    assert_eq!(m["bot_levels"][0], "random");
    assert_eq!(m["bot_levels"].as_array().unwrap().len(), 12);
    assert_eq!(m["bot_levels"][5], "selfplay");
    assert_eq!(m["bot_levels"][11], "hard-3");
    assert_eq!(m["variants"]["payout"][0], "half_spicy");
    assert_eq!(m["variants"]["flowers"], json!(["on", "off"]));
    assert_eq!(m["has_hint"], true);
    assert_eq!(m["has_review"], true);
    assert_eq!(m["tiles"]["5p"], "tile.5_dots");
    assert_eq!(m["tiles"].as_object().unwrap().len(), 42);
    let faan = m["faan"].as_array().unwrap();
    assert_eq!(faan.len(), 33);
    assert_eq!(faan[16]["key"], "faan.full_flush");
    assert_eq!(faan[16]["number"], 17);
    assert!(m["actions"]
        .as_array()
        .unwrap()
        .iter()
        .all(|a| a.as_str().unwrap().starts_with("action.")));
}

#[test]
fn four_random_bots_finish_hands() {
    let (_cpu, mut api) = shared();
    let mut wins = 0;
    let mut draws = 0;
    for seed in 1..=6 {
        let id = new_game(&mut api, seed);
        let (n, events) = play_out(&mut api, &id, "random");
        assert!(n > 20, "a hand takes many actions");
        let over = hand_over(&events);
        let deltas: Vec<i64> = over["result"]["deltas"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_i64().unwrap())
            .collect();
        assert_eq!(deltas.iter().sum::<i64>(), 0, "zero-sum: {deltas:?}");
        if over["result"]["wins"].as_array().unwrap().is_empty() {
            draws += 1;
            assert!(events.iter().any(|e| e["type"] == "event.exhaustive_draw"));
        } else {
            wins += 1;
            let w = &over["result"]["wins"][0];
            assert!(w["score"]["faan"].as_u64().unwrap() >= 3 || w["score"]["limit"] == true);
            assert!(w["score"]["patterns"][0]["key"]
                .as_str()
                .unwrap()
                .starts_with("faan."));
            assert!(events.iter().any(|e| e["type"] == "event.win"));
        }
        let view = ok(&api.view(&id, 2));
        assert_eq!(view["over"], true);
        assert_eq!(view["phase"], "over");
        assert_eq!(view["final_hands"].as_array().unwrap().len(), 4);
        assert_eq!(
            error_code(&api.bot_action(&id, "random", 10)),
            "error.game_over"
        );
        assert_eq!(
            error_code(&api.apply(&id, r#"{"type":"action.pass"}"#)),
            "error.game_over"
        );
    }
    assert_eq!(wins + draws, 6);
}

#[test]
fn hard_bots_win_a_hand() {
    let (_cpu, mut api) = shared();
    for seed in 20..40 {
        let id = new_game(&mut api, seed);
        let (_, events) = play_out(&mut api, &id, "hard");
        let over = hand_over(&events);
        let wins = over["result"]["wins"].as_array().unwrap();
        if wins.is_empty() {
            continue;
        }
        let w = &wins[0];
        let seat = w["seat"].as_u64().unwrap() as usize;
        let deltas = over["result"]["deltas"].as_array().unwrap();
        assert!(deltas[seat].as_i64().unwrap() > 0);
        assert_eq!(
            w["paid_by"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_i64().unwrap())
                .sum::<i64>(),
            deltas[seat].as_i64().unwrap()
        );
        assert!(w["points_per_share"].as_u64().unwrap() >= 8);
        let view = ok(&api.view(&id, (seat + 1) % 4));
        assert_eq!(view["result"]["wins"][0]["seat"], seat);
        assert!(
            view["history"]
                .as_array()
                .unwrap()
                .iter()
                .all(|t| !t["action"].is_null()),
            "nothing hidden once over"
        );
        return;
    }
    panic!("twenty hands of value bots and no win");
}

#[test]
fn four_easy_bots_finish_a_hand() {
    let (_cpu, mut api) = shared();
    let id = new_game(&mut api, 2);
    let (_, events) = play_out(&mut api, &id, "easy");
    hand_over(&events);
    let view = ok(&api.view(&id, 0));
    assert_eq!(view["result"]["deltas"].as_array().unwrap().len(), 4);
}

#[test]
fn rule_based_bots_and_expert_answer_timing_ok() {
    let (_cpu, mut api) = exclusive();
    let id = new_game(&mut api, 3);
    for level in ["easy", "easy-2", "medium", "medium-4", "hard", "hard-3"] {
        let a = ok(&api.bot_action(&id, level, 100));
        assert!(a["type"].as_str().unwrap().starts_with("action."));
        assert!(
            timing_ok(100, a["budget_used_ms"].as_u64().unwrap()),
            "{level}: {a}"
        );
    }
    let a = ok(&api.bot_action(&id, "expert", 300));
    assert!(a["type"].as_str().unwrap().starts_with("action."));
    assert!(
        timing_ok(300, a["budget_used_ms"].as_u64().unwrap()),
        "expert: {a}"
    );
    assert_eq!(
        error_code(&api.bot_action(&id, "grandmaster", 10)),
        "error.unknown_level"
    );
}

#[test]
fn opening_view_hides_other_hands_and_lists_legal_moves() {
    let (_cpu, mut api) = shared();
    let id = new_game(&mut api, 4);
    let view = ok(&api.view(&id, 0));
    // The dealer drew the 14th tile; the others hold 13.
    assert_eq!(view["hand"].as_array().unwrap().len(), 14);
    assert_eq!(view["concealed_counts"], json!([14, 13, 13, 13]));
    assert_eq!(view["current_player"], 0);
    assert_eq!(view["your_turn"], true);
    assert_eq!(view["phase"], "turn");
    assert!(view["final_hands"].is_null());
    assert!(view["result"].is_null());
    assert_eq!(
        view["wall_remaining"].as_u64().unwrap()
            + 53
            + view["bonus"]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| b.as_array().unwrap().len() as u64)
                .sum::<u64>(),
        144
    );
    let legal = ok(&api.legal_actions(&id));
    assert_eq!(legal["seat"], 0);
    let actions = legal["actions"].as_array().unwrap();
    assert!(actions.iter().all(
        |a| a["type"] == "action.discard" || a["type"].as_str().unwrap().starts_with("action.")
    ));
    assert!(
        actions
            .iter()
            .filter(|a| a["type"] == "action.discard")
            .count()
            >= 5
    );
    assert_eq!(view["legal"], legal["actions"]);
    let other = ok(&api.view(&id, 1));
    assert_eq!(other["hand"].as_array().unwrap().len(), 13);
    assert_eq!(other["legal"], json!([]));
    assert!(other["last_drawn"].is_null());
    assert_eq!(error_code(&api.view(&id, 4)), "error.bad_seat");
    assert_eq!(error_code(&api.view("nope", 0)), "error.unknown_game");
}

#[test]
fn illegal_actions_are_rejected_with_a_code() {
    let (_cpu, mut api) = shared();
    let id = new_game(&mut api, 5);
    let view = ok(&api.view(&id, 0));
    let hand: Vec<&str> = view["hand"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap())
        .collect();
    let foreign = ["1m", "5p", "9s", "E", "R"]
        .iter()
        .find(|t| !hand.contains(t))
        .unwrap();
    let a = json!({ "type": "action.discard", "tile": foreign }).to_string();
    assert_eq!(error_code(&api.apply(&id, &a)), "error.illegal_action");
    // Claim actions outside a claim window.
    assert_eq!(
        error_code(&api.apply(&id, r#"{"type":"action.pung"}"#)),
        "error.illegal_action"
    );
    assert_eq!(
        error_code(&api.apply(&id, r#"{"type":"action.pass"}"#)),
        "error.illegal_action"
    );
    assert_eq!(
        error_code(&api.apply(&id, r#"{"type":"action.discard","tile":"5x"}"#)),
        "error.bad_tile"
    );
    assert_eq!(
        error_code(&api.apply(&id, r#"{"type":"action.discard"}"#)),
        "error.bad_action"
    );
    assert_eq!(
        error_code(&api.apply(&id, r#"{"type":"action.fold"}"#)),
        "error.bad_action"
    );
    assert_eq!(
        error_code(&api.apply(&id, r#"{"code": 999}"#)),
        "error.bad_action"
    );
    assert_eq!(error_code(&api.apply(&id, "not json")), "error.bad_json");
    // The hand has not moved.
    assert_eq!(ok(&api.view(&id, 0))["history"], json!([]));
}

/// Plays random bots until a claim window where `wanted` is legal for the
/// declaring seat; returns that seat. Tries several seeds.
fn reach_claim(api: &mut Api, id: &mut String, wanted: &str) -> usize {
    for seed in 100..500 {
        *id = new_game(api, seed);
        loop {
            let legal = ok(&api.legal_actions(id));
            if legal["seat"].is_null() {
                break;
            }
            let actions = legal["actions"].as_array().unwrap();
            if legal["phase"] == "claim" && actions.iter().any(|a| a["type"] == wanted) {
                return legal["seat"].as_u64().unwrap() as usize;
            }
            let a = ok(&api.bot_action(id, "random", 10));
            ok(&api.apply(id, &a.to_string()));
        }
    }
    panic!("no claim window offering {wanted} in 400 seeds");
}

#[test]
fn claims_pung_chow_kong_pass_and_win() {
    let (_cpu, mut api) = shared();
    let mut id = String::new();
    for (wanted, kind) in [
        ("action.pung", "meld.pung"),
        ("action.chow", "meld.chow"),
        ("action.kong", "meld.kong"),
    ] {
        let seat = reach_claim(&mut api, &mut id, wanted);
        let before = ok(&api.view(&id, seat));
        assert_eq!(before["phase"], "claim");
        let claim = &before["claim"];
        assert!(claim["tile"].is_string());
        let from = claim["from"].as_u64().unwrap() as usize;
        assert_ne!(from, seat);
        let action = before["legal"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["type"] == wanted)
            .unwrap()
            .clone();
        if wanted == "action.chow" {
            assert_eq!(action["tiles"].as_array().unwrap().len(), 3);
            assert_eq!(seat, (from + 1) % 4, "only the next seat may chow");
        }
        // Everyone else in the window passes first, if they are ahead of us.
        loop {
            let legal = ok(&api.legal_actions(&id));
            if legal["seat"].as_u64().unwrap() as usize == seat {
                break;
            }
            ok(&api.apply(&id, r#"{"type":"action.pass"}"#));
        }
        let r = ok(&api.apply(&id, &action.to_string()));
        let events = r["events"].as_array().unwrap();
        assert_eq!(events[0]["type"], "event.declared");
        assert_eq!(events[0]["action"]["type"], wanted);
        // Let later declarers pass; then the claim resolves into a meld.
        let mut events = events.clone();
        while ok(&api.view(&id, seat))["phase"] == "claim" {
            let r = ok(&api.apply(&id, r#"{"type":"action.pass"}"#));
            events = r["events"].as_array().unwrap().clone();
        }
        let claim_event = events
            .iter()
            .find(|e| e["type"] == "event.claim")
            .unwrap_or_else(|| panic!("no claim event: {events:?}"));
        assert_eq!(claim_event["player"], seat);
        assert_eq!(claim_event["from"], from);
        assert_eq!(claim_event["meld"]["kind"], kind);
        let after = ok(&api.view(&id, seat));
        assert_eq!(
            after["melds"][seat].as_array().unwrap().last().unwrap()["kind"],
            kind
        );
        assert_eq!(after["current_player"], seat, "the claimer continues");
        assert_eq!(
            after["river"].as_array().unwrap().last().unwrap()["claimed"],
            true
        );
    }
    // A pass in a window, with the other seats' declarations hidden.
    let seat = reach_claim(&mut api, &mut id, "action.pung");
    let view = ok(&api.view(&id, seat));
    let history_len = view["history"].as_array().unwrap().len();
    let r = ok(&api.apply(&id, r#"{"type":"action.pass"}"#));
    assert_eq!(r["events"][0]["type"], "event.declared");
    assert_eq!(r["events"][0]["action"]["type"], "action.pass");
    assert_eq!(
        r["view"]["history"][history_len]["action"]["type"],
        "action.pass"
    );
    if ok(&api.view(&id, seat))["phase"] == "claim" {
        let other = ok(&api.view(&id, (seat + 1) % 4));
        assert!(
            other["history"][history_len]["action"].is_null(),
            "hidden until the window closes"
        );
    }
    // A win on a discard.
    let seat = reach_claim(&mut api, &mut id, "action.win");
    while ok(&api.legal_actions(&id))["seat"].as_u64().unwrap() as usize != seat {
        ok(&api.apply(&id, r#"{"type":"action.pass"}"#));
    }
    let mut events = ok(&api.apply(&id, r#"{"type":"action.win"}"#))["events"]
        .as_array()
        .unwrap()
        .clone();
    while ok(&api.view(&id, seat))["phase"] == "claim" {
        events = ok(&api.apply(&id, r#"{"type":"action.pass"}"#))["events"]
            .as_array()
            .unwrap()
            .clone();
    }
    let over = hand_over(&events);
    let win = over["result"]["wins"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["seat"] == seat)
        .unwrap();
    assert_eq!(win["self_drawn"], false);
    assert!(win["from"].is_number());
    assert!(
        win["paid_by"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_i64().unwrap())
            .sum::<i64>()
            > 0
    );
}

#[test]
fn snapshot_and_restore_give_identical_views() {
    let (_cpu, mut api) = shared();
    let id = new_game(&mut api, 7);
    for _ in 0..30 {
        let a = ok(&api.bot_action(&id, "easy", 50));
        ok(&api.apply(&id, &a.to_string()));
    }
    let snap = ok(&api.snapshot(&id));
    assert_eq!(snap["history"].as_array().unwrap().len(), 30);
    assert_eq!(snap["wall"].as_array().unwrap().len(), 144);
    assert_eq!(snap["game"], "mahjong");
    let restored = ok(&api.restore(&snap.to_string()));
    let id2 = restored["game_id"].as_str().unwrap();
    assert_ne!(id2, id);
    let strip = |mut v: Value| {
        let m = v.as_object_mut().unwrap();
        m.remove("game_id");
        m.remove("budget_used_ms");
        v
    };
    for seat in 0..4 {
        assert_eq!(
            strip(ok(&api.view(&id, seat))),
            strip(ok(&api.view(id2, seat)))
        );
    }
    assert_eq!(strip(ok(&api.snapshot(&id))), strip(ok(&api.snapshot(id2))));
    assert_eq!(ok(&api.legal_actions(&id)), ok(&api.legal_actions(id2)));
    // The two hands now continue identically: seeded bots draw the same moves.
    for level in ["random", "hard"] {
        let a1 = ok(&api.bot_action(&id, level, 10));
        let a2 = ok(&api.bot_action(id2, level, 10));
        assert_eq!(strip(a1), strip(a2));
    }
    // Drop and the id is gone.
    ok(&api.drop_game(&id));
    assert_eq!(error_code(&api.view(&id, 0)), "error.unknown_game");
    assert_eq!(api.len(), 1);
}

#[test]
fn restore_rejects_bad_positions() {
    let (_cpu, mut api) = shared();
    assert_eq!(error_code(&api.restore(r#"{"seed": 1}"#)), "error.bad_json");
    let bad_game = json!({ "game": "big2", "seed": 1, "wall": [] });
    assert_eq!(
        error_code(&api.restore(&bad_game.to_string())),
        "error.bad_position"
    );
    let short_wall = json!({ "game": "mahjong", "seed": 1, "wall": ["1m", "2m"] });
    assert_eq!(
        error_code(&api.restore(&short_wall.to_string())),
        "error.bad_position"
    );
    let id = new_game(&mut api, 8);
    let mut snap = ok(&api.snapshot(&id));
    snap["history"] = json!([{ "player": 2, "action": { "type": "action.pass" } }]);
    assert_eq!(
        error_code(&api.restore(&snap.to_string())),
        "error.bad_position"
    );
    // A different rule set with the same wall still restores (flowers stay in play).
    let mut snap = ok(&api.snapshot(&id));
    snap["rules"]["payout"] = json!("full_spicy");
    let v = ok(&api.restore(&snap.to_string()));
    assert_eq!(
        ok(&api.view(v["game_id"].as_str().unwrap(), 0))["rules"]["payout"],
        "full_spicy"
    );
}

#[test]
fn hint_gives_moves_with_numbers_reasons_and_study_extras() {
    let (_cpu, mut api) = exclusive();
    let id = new_game(&mut api, 9);
    assert_eq!(error_code(&api.hint(&id, 1, 100)), "error.not_your_turn");
    let h = ok(&api.hint(&id, 0, 600));
    assert_eq!(h["phase"], "turn");
    let moves = h["moves"].as_array().unwrap();
    assert!(!moves.is_empty() && moves.len() <= 3);
    for m in moves {
        assert!(m["action"]["type"].as_str().unwrap().starts_with("action."));
        assert!(m["score"].is_number());
        assert!(m["win_rate"].is_number());
        assert!(m["numbers"]["deal_in_rate"].is_number());
        assert!(m["numbers"]["samples"].as_u64().unwrap() > 0);
        let reasons = m["reasons"].as_array().unwrap();
        assert!(!reasons.is_empty(), "every hint move has a reason: {m}");
        assert!(reasons
            .iter()
            .all(|r| r["key"].as_str().unwrap().starts_with("reason.")));
    }
    let keys: Vec<&str> = moves[0]["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["key"].as_str().unwrap())
        .collect();
    assert!(
        keys.iter().any(|k| [
            "reason.keeps_faan_path",
            "reason.best_shanten",
            "reason.breaks_faan_path",
            "reason.no_faan_path",
            "reason.loses_shanten",
            "reason.ready_for_faan"
        ]
        .contains(k)),
        "a discard explains its effect on the hand: {keys:?}"
    );
    assert!(
        within_budget(600, h["budget_used_ms"].as_u64().unwrap()),
        "{}",
        h["budget_used_ms"]
    );
    assert!(h["samples"].as_u64().unwrap() > 0);
    assert!(h["baseline"]["type"].is_string());
    // Study extras: progress, danger and the discard table.
    assert!(h["progress"]["shanten"].is_number());
    assert!(h["progress"].get("faan_shanten").is_some());
    let danger = &h["danger"];
    assert_eq!(danger["threat"].as_array().unwrap().len(), 4);
    assert_eq!(danger["threat"][0], 0.0);
    assert!(!danger["tiles"].as_object().unwrap().is_empty());
    let discards = h["discards"].as_array().unwrap();
    assert!(discards.len() >= 5);
    for d in discards {
        assert!(d["tile"].is_string());
        assert!(d["shanten"].is_number());
        assert!(d["waits"].is_number());
        assert!(d["danger"].is_number());
    }
    // A hint during a claim window has no discard table.
    let mut cid = String::new();
    let seat = reach_claim(&mut api, &mut cid, "action.pung");
    let h = ok(&api.hint(&cid, seat, 300));
    assert_eq!(h["phase"], "claim");
    assert_eq!(h["discards"], json!([]));
    let kinds: Vec<&str> = h["moves"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["action"]["type"].as_str().unwrap())
        .collect();
    assert!(
        kinds.contains(&"action.pung") || kinds.contains(&"action.pass"),
        "{kinds:?}"
    );
}

#[test]
fn review_has_one_item_per_decision_of_the_seat() {
    let (_cpu, mut api) = exclusive();
    let id = new_game(&mut api, 10);
    play_out(&mut api, &id, "easy");
    let seat = 1;
    let view = ok(&api.view(&id, seat));
    let history = view["history"].as_array().unwrap();
    let mine = history.iter().filter(|t| t["player"] == seat).count();
    assert!(mine > 0);
    let r = ok(&api.review(&id, seat, 4000));
    let items = r["items"].as_array().unwrap();
    assert_eq!(items.len(), mine);
    assert!(
        timing_ok(4000, r["budget_used_ms"].as_u64().unwrap()),
        "{}",
        r["budget_used_ms"]
    );
    let mut searched = 0;
    for item in items {
        let turn = item["turn"].as_u64().unwrap() as usize;
        assert_eq!(history[turn]["player"], seat);
        assert_eq!(item["played"], history[turn]["action"]);
        assert!(GRADES.contains(&item["grade"].as_str().unwrap()), "{item}");
        assert!(item["loss"].as_f64().unwrap() >= 0.0);
        assert!(!item["reasons"].as_array().unwrap().is_empty());
        assert!(item["loss_se"].as_f64().unwrap() >= 0.0);
        if item["numbers"].as_object().unwrap().is_empty() {
            assert_eq!(item["reasons"][0]["key"], "reason.forced");
            assert_eq!(item["grade"], "best");
            assert_eq!(item["trivial"], "forced");
        } else {
            assert!(
                item["trivial"].is_null() || item["trivial"] == "flat",
                "{item}"
            );
            searched += 1;
            assert!(item["numbers"]["samples"].as_u64().unwrap() > 0);
            assert!(item["best"]["type"].is_string());
        }
    }
    assert!(searched > 0, "some decisions had a choice");
    // A review before the hand ends is allowed too, and covers the decisions so far.
    let id2 = new_game(&mut api, 11);
    let a = ok(&api.bot_action(&id2, "easy", 10));
    ok(&api.apply(&id2, &a.to_string()));
    let early = ok(&api.review(&id2, 0, 300));
    assert_eq!(early["items"].as_array().unwrap().len(), 1);
    assert_eq!(ok(&api.review(&id2, 2, 10))["items"], json!([]));
}

#[test]
fn grade_scores_an_action_against_the_best() {
    let (_cpu, mut api) = shared();
    let id = new_game(&mut api, 12);
    let snap = ok(&api.snapshot(&id)).to_string();
    let legal = ok(&api.legal_actions(&id));
    let discards: Vec<&Value> = legal["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|a| a["type"] == "action.discard")
        .collect();
    // The dealer's lowest tile is often not the best discard.
    let g = ok(&api.grade(&snap, &discards[0].to_string(), 500));
    assert!(GRADES.contains(&g["grade"].as_str().unwrap()), "{g}");
    assert!(g["best"]["type"].as_str().unwrap().starts_with("action."));
    assert!(!g["reasons"].as_array().unwrap().is_empty());
    assert!(g["numbers"]["played_score"].is_number());
    assert_eq!(
        error_code(&api.grade(&snap, r#"{"type":"action.pung"}"#, 50)),
        "error.illegal_action"
    );
    // Grading a position does not register a game.
    assert_eq!(api.len(), 1);
}

#[test]
fn variants_round_trip_through_config_and_snapshot() {
    let (_cpu, mut api) = shared();
    let cfg = json!({
        "seats": 4, "seed": 13,
        "variants": { "flowers": "off", "min_faan": "1", "payout": "full_spicy", "multiple_winners": "head_bump",
                      "twelve_tile_liability": false, "prevailing_wind": "south" }
    });
    let id = ok(&api.new_game(&cfg.to_string()))["game_id"]
        .as_str()
        .unwrap()
        .to_string();
    let view = ok(&api.view(&id, 0));
    assert_eq!(view["rules"]["flowers"], "off");
    assert_eq!(view["rules"]["min_faan"], 1);
    assert_eq!(view["rules"]["faan_cap"], 10);
    assert_eq!(view["rules"]["payout"], "full_spicy");
    assert_eq!(view["rules"]["multiple_winners"], "head_bump");
    assert_eq!(view["rules"]["twelve_tile_liability"], "off");
    assert_eq!(view["rules"]["prevailing_wind"], "south");
    assert_eq!(
        view["wall_remaining"].as_u64().unwrap() + 53,
        136,
        "no flowers: 136 tiles"
    );
    let snap = ok(&api.snapshot(&id));
    assert_eq!(snap["wall"].as_array().unwrap().len(), 136);
    let id2 = ok(&api.restore(&snap.to_string()))["game_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(ok(&api.view(&id2, 0))["rules"], view["rules"]);
    for bad in [
        json!({ "flowers": "maybe" }),
        json!({ "min_faan": 14 }),
        json!({ "min_faan": 5, "faan_cap": 4 }),
        json!({ "payout": "spicy" }),
        json!({ "prevailing_wind": "up" }),
        json!({ "jokers": "two" }),
    ] {
        let cfg = json!({ "seats": 4, "seed": 1, "variants": bad });
        assert_eq!(
            error_code(&api.new_game(&cfg.to_string())),
            "error.unknown_variant",
            "{bad}"
        );
    }
    assert_eq!(
        error_code(&api.new_game(r#"{"seats": 3, "seed": 1}"#)),
        "error.bad_config"
    );
    assert_eq!(
        error_code(&api.new_game(r#"{"seats": 4, "seed": 1, "human_seats": [4]}"#)),
        "error.bad_seat"
    );
}

/// Timings for the README: `cargo test -p mahjong-app-api --release -- --ignored --nocapture timing`.
#[test]
#[ignore]
fn timing_of_hint_bot_and_review() {
    let (_cpu, mut api) = exclusive();
    let id = new_game(&mut api, 100);
    for budget in [300u32, 1000, 3000] {
        let h = ok(&api.hint(&id, 0, budget));
        println!(
            "hint budget {budget} ms: {} ms, {} samples",
            h["budget_used_ms"], h["samples"]
        );
    }
    let h = ok(&api.hint_with_samples(&id, 0, 0, 400));
    println!("hint 400 samples, no budget: {} ms", h["budget_used_ms"]);
    for level in ["hard", "expert"] {
        let a = ok(&api.bot_action(&id, level, 0));
        println!("{level} bot, no budget: {} ms", a["budget_used_ms"]);
    }
    let a = ok(&api.bot_action(&id, "expert", 500));
    println!("expert bot, 500 ms budget: {} ms", a["budget_used_ms"]);
    play_out(&mut api, &id, "hard");
    for budget in [3000u32, 0] {
        let r = ok(&api.review(&id, 0, budget));
        println!(
            "review of seat 0, {} items, budget {budget} ms: {} ms",
            r["items"].as_array().unwrap().len(),
            r["budget_used_ms"]
        );
    }
}

/// Plays up to `max_moves` of a hand from `seed` with `level` bots at `budget_ms`; returns every
/// response (deal view, each action, each result) so two runs compare byte for byte.
fn transcript(seed: u64, level: &str, budget_ms: u32, max_moves: usize) -> Vec<String> {
    let mut api = Api::new();
    let id = new_game(&mut api, seed);
    let mut out = Vec::new();
    for seat in 0..4 {
        out.push(api.view(&id, seat));
    }
    for _ in 0..max_moves {
        if ok(&api.view(&id, 0))["over"].as_bool().unwrap() {
            break;
        }
        let action = api.bot_action(&id, level, budget_ms);
        let mut v = ok(&action);
        // The wall-clock time the call took is the one field that may differ.
        v.as_object_mut().unwrap().remove("budget_used_ms");
        let applied = api.apply(&id, &v.to_string());
        out.push(v.to_string());
        out.push(applied);
    }
    out.push(api.snapshot(&id));
    out
}

/// D28 (server replay): the deal depends only on the seed, and a bot's move depends only
/// on the position and the level. Rule-based levels ignore the budget; the expert is
/// deterministic at `budget_ms = 0` (a fixed number of samples, no clock).
#[test]
fn same_seed_replays_identically_through_the_json_api() {
    let (_cpu, _) = shared();
    // The expert searches, so only its first moves are compared (a full hand is slow in debug).
    for (level, budget, moves) in [
        ("random", 200, 1000),
        ("easy", 200, 1000),
        ("hard", 200, 1000),
        ("expert", 0, 3),
    ] {
        let a = transcript(20261030, level, budget, moves);
        let b = transcript(20261030, level, budget, moves);
        assert_eq!(a, b, "level {level} replayed differently");
        assert!(a.len() > 10, "level {level} played no hand");
    }
    let other = transcript(7, "random", 200, 1000);
    assert_ne!(
        transcript(20261030, "random", 200, 1000)[0],
        other[0],
        "different seeds deal different hands"
    );
}

/// Rules §4.4–§4.5: the passed-win variant and lock, and 摸打 / 入章 on every discard.
#[test]
fn views_carry_the_discard_record_and_the_own_passed_win_lock() {
    let (_cpu, mut api) = shared();
    let m = ok(&api.meta());
    assert_eq!(m["variants"]["passed_win_lock"], json!(["on", "off"]));
    let id = new_game(&mut api, 5);
    let (mut drawn, mut kept) = (0, 0);
    for _ in 0..60 {
        let view = ok(&api.view(&id, 0));
        if view["over"].as_bool().unwrap() {
            break;
        }
        assert_eq!(view["rules"]["passed_win_lock"], "on");
        assert!(view["passed_win_lock"].is_array());
        // Every seat sees the same river, record included.
        assert_eq!(view["river"], ok(&api.view(&id, 2))["river"]);
        let action = ok(&api.bot_action(&id, "easy", 200));
        let r = ok(&api.apply(&id, &action.to_string()));
        for e in r["events"].as_array().unwrap() {
            if e["type"] == "event.discard" {
                match e["from_hand"].as_bool().expect("from_hand is a bool") {
                    true => kept += 1,
                    false => drawn += 1,
                }
            }
        }
    }
    assert!(drawn > 0 && kept > 0, "摸打 {drawn}, 入章 {kept}");
    let river = ok(&api.view(&id, 1))["river"].clone();
    let flags: Vec<bool> = river
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["from_hand"].as_bool().unwrap())
        .collect();
    assert_eq!(flags.iter().filter(|&&f| !f).count(), drawn);
    // A restored hand replays to the same record.
    let snap = ok(&api.snapshot(&id));
    let copy = ok(&api.restore(&snap.to_string()))["game_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(ok(&api.view(&copy, 1))["river"], river);
}

// -- the belief model (Task 22) ---------------------------------------------------

/// The teacher's belief model, copied read-only into `models/`; the tests that need it skip
/// when it is missing (the file is not in git).
fn belief_bytes() -> Option<Vec<u8>> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/belief.mjnn");
    std::fs::read(p).ok()
}

/// Plays `hard` bots from `seed` until seat 0 has a real choice after `min_moves` actions.
fn mid_hand(api: &mut Api, seed: u64, min_moves: usize) -> String {
    let id = new_game(api, seed);
    let mut n = 0;
    loop {
        let view = ok(&api.view(&id, 0));
        assert!(!view["over"].as_bool().unwrap(), "hand ended early");
        let legal = ok(&api.legal_actions(&id));
        if n >= min_moves
            && view["your_turn"] == true
            && legal["actions"].as_array().unwrap().len() > 2
        {
            return id;
        }
        let action = ok(&api.bot_action(&id, "hard", 0));
        ok(&api.apply(&id, &action.to_string()));
        n += 1;
    }
}

#[test]
fn a_bad_belief_blob_is_an_error_and_hints_keep_working() {
    let (_cpu, mut api) = shared();
    assert_eq!(
        error_code(&api.set_belief(b"not a network")),
        "error.bad_belief"
    );
    assert_eq!(error_code(&api.set_belief(&[])), "error.bad_belief");
    let id = new_game(&mut api, 9);
    let h = ok(&api.hint_with_samples(&id, 0, 0, 8));
    assert!(!h["moves"].as_array().unwrap().is_empty());
}

#[test]
fn hint_and_expert_work_with_the_belief_model_set() {
    let Some(bytes) = belief_bytes() else {
        eprintln!("models/belief.mjnn missing: skipped");
        return;
    };
    let (_cpu, mut api) = shared();
    let v = ok(&api.set_belief(&bytes));
    assert_eq!(v["belief"], true);
    let id = mid_hand(&mut api, 5, 20);
    let legal = ok(&api.legal_actions(&id));
    let legal: Vec<Value> = legal["actions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["code"].clone())
        .collect();
    let h = ok(&api.hint_with_samples(&id, 0, 0, 16));
    assert!(h["samples"].as_u64().unwrap() > 0);
    for m in h["moves"].as_array().unwrap() {
        assert!(
            legal.contains(&m["action"]["code"]),
            "hint move {m} is not legal"
        );
    }
    let a = ok(&api.bot_action(&id, "expert", 0));
    let mut played = a.clone();
    played.as_object_mut().unwrap().remove("budget_used_ms");
    assert!(
        legal.contains(&played["code"]),
        "expert move {played} is not legal"
    );
    ok(&api.apply(&id, &played.to_string()));
    let r = ok(&api.review(&id, 0, 3000));
    assert!(!r["items"].as_array().unwrap().is_empty());
}

// -- the selfplay level (hk-games D135) ---------------------------------------------

#[test]
fn the_selfplay_level_needs_a_policy_network() {
    let (_cpu, mut api) = shared();
    let id = mid_hand(&mut api, 9, 10);
    assert_eq!(
        error_code(&api.bot_action(&id, "selfplay", 0)),
        "error.no_net"
    );
    assert_eq!(error_code(&api.set_net(b"not a network")), "error.bad_net");
    if let Some(belief) = belief_bytes() {
        // A real network, but with no policy output: refused, never played.
        assert_eq!(error_code(&api.set_net(&belief)), "error.bad_net");
    }
    assert_eq!(
        error_code(&api.bot_action(&id, "selfplay", 0)),
        "error.no_net"
    );
}

/// A one-layer MJNN v2 network of zeros with a full `policy` output and a `value`
/// output `value_len` wide (the leaf value needs 4).
fn tiny_net(value_len: u32) -> Vec<u8> {
    const POLICY: u32 = 134;
    let out = POLICY + value_len;
    let mut b = b"MJNN".to_vec();
    let u32s = |b: &mut Vec<u8>, xs: &[u32]| xs.iter().for_each(|x| b.extend(x.to_le_bytes()));
    u32s(&mut b, &[2, 0, 2]); // version 2, no input slices, two output slices
    b.extend(6u32.to_le_bytes());
    b.extend(b"policy");
    u32s(&mut b, &[0, POLICY]);
    b.extend(5u32.to_le_bytes());
    b.extend(b"value");
    u32s(&mut b, &[POLICY, value_len]);
    u32s(&mut b, &[1, out, 1]); // one layer, `out` outputs from 1 input
    b.extend(vec![0u8; 4 * 2 * out as usize]); // weights and biases
    b
}

#[test]
fn set_net_refuses_a_value_output_that_is_not_four_wide() {
    let (_cpu, mut api) = shared();
    assert_eq!(error_code(&api.set_net(&tiny_net(1))), "error.bad_net");
    assert_eq!(ok(&api.set_net(&tiny_net(4)))["net"], true);
}

#[test]
fn the_selfplay_level_plays_a_hand_with_the_network_set() {
    // Any policy network will do; the lab's test network is not in git either.
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cnn-test.mjnn");
    let Ok(bytes) = std::fs::read(p) else {
        eprintln!("models/cnn-test.mjnn missing: skipped");
        return;
    };
    let (_cpu, mut api) = shared();
    assert_eq!(ok(&api.set_net(&bytes))["net"], true);
    let id = new_game(&mut api, 3);
    // The same position gives the same move (the server replays the phone's deals).
    let a = ok(&api.bot_action(&id, "selfplay", 0));
    let b = ok(&api.bot_action(&id, "selfplay", 0));
    assert_eq!(a["code"], b["code"]);
    let (n, events) = play_out(&mut api, &id, "selfplay");
    assert!(n > 0);
    hand_over(&events);
}

#[test]
fn easy_medium_and_hard_play_the_network_at_their_temperatures() {
    // The owner, 2026-12-06, option (a): the network at temperatures 6.91, 4.94 and 3.41
    // with `set_net`; without it, the old rule-based bots (the other tests). Task 48's six
    // levels between them play the same way.
    let (_cpu, mut api) = shared();
    ok(&api.set_net(&test_net_bytes()));
    let id = new_game(&mut api, 5);
    for level in [
        "easy", "easy-2", "medium", "medium-2", "medium-3", "medium-4", "hard", "hard-2", "hard-3",
    ] {
        // Sampled, yet the same position gives the same move (replay, hk-games D28).
        let a = ok(&api.bot_action(&id, level, 0));
        let b = ok(&api.bot_action(&id, level, 0));
        assert_eq!(a["code"], b["code"], "{level}");
    }
    let (n, events) = play_out(&mut api, &id, "medium");
    assert!(n > 0);
    hand_over(&events);
}

// -- hint and review against the network (hk-games D139) ---------------------------

#[test]
fn hint_net_and_grade_net_need_the_network() {
    let (_cpu, mut api) = shared();
    let id = mid_hand(&mut api, 9, 10);
    let seat = ok(&api.legal_actions(&id))["seat"].as_u64().unwrap() as usize;
    assert_eq!(error_code(&api.hint_net(&id, seat)), "error.no_net");
    let pos = ok(&api.snapshot(&id));
    let first = ok(&api.legal_actions(&id))["actions"][0].clone();
    assert_eq!(
        error_code(&api.grade_net(&pos.to_string(), &first.to_string(), 0)),
        "error.no_net"
    );
}

#[test]
fn hint_net_and_grade_net_follow_the_network() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/cnn-test.mjnn");
    let Ok(bytes) = std::fs::read(p) else {
        eprintln!("models/cnn-test.mjnn missing: skipped");
        return;
    };
    let (_cpu, mut api) = shared();
    ok(&api.set_net(&bytes));
    // Find a decision with a real choice.
    let mut found = 0;
    for seed in 20..60 {
        let id = mid_hand(&mut api, seed, 12);
        let legal = ok(&api.legal_actions(&id));
        let actions = legal["actions"].as_array().unwrap().clone();
        if actions.len() < 2 {
            continue;
        }
        let seat = legal["seat"].as_u64().unwrap() as usize;
        let mut net_move = ok(&api.bot_action(&id, "selfplay", 0));
        net_move.as_object_mut().unwrap().remove("budget_used_ms");
        net_move.as_object_mut().unwrap().remove("api");

        let h = ok(&api.hint_net(&id, seat));
        assert_eq!(h["by"], "net");
        assert_eq!(h["moves"].as_array().unwrap().len(), 1);
        assert_eq!(h["moves"][0]["action"], net_move);
        assert_eq!(h["baseline"], net_move);
        assert!(h["moves"][0]["score"].is_null());
        assert!(h["progress"].is_object() && h["danger"].is_object());

        let pos = ok(&api.snapshot(&id)).to_string();
        let g = ok(&api.grade_net(&pos, &net_move.to_string(), 300));
        assert_eq!(g["grade"], "best");
        assert_eq!(g["best"], net_move);
        let other = actions.iter().find(|a| **a != net_move).unwrap();
        let g = ok(&api.grade_net(&pos, &other.to_string(), 300));
        assert_eq!(g["best"], net_move, "the best move is the network's");
        assert_ne!(g["grade"], "best");
        found += 1;
        if found == 3 {
            break;
        }
    }
    assert_eq!(found, 3, "three positions with a choice");
}

/// `cargo test -p mahjong-app-api --release -- --ignored --nocapture belief_timing`.
#[test]
#[ignore]
fn belief_timing() {
    let bytes = belief_bytes().expect("models/belief.mjnn");
    let (_cpu, mut api) = exclusive();
    let ids: Vec<String> = (0..20).map(|s| mid_hand(&mut api, 100 + s, 25)).collect();
    let samples = 32;
    let run = |api: &Api| {
        let (mut ms, mut n) = (0u64, 0u64);
        for id in &ids {
            let h = ok(&api.hint_with_samples(id, 0, 0, samples));
            ms += h["budget_used_ms"].as_u64().unwrap();
            n += h["samples"].as_u64().unwrap();
        }
        (ms, n)
    };
    let (ms0, n0) = run(&api);
    ok(&api.set_belief(&bytes));
    let (ms1, n1) = run(&api);
    println!(
        "without model: {ms0} ms for {n0} samples = {:.2} ms/sample",
        ms0 as f64 / n0 as f64
    );
    println!(
        "with model:    {ms1} ms for {n1} samples = {:.2} ms/sample",
        ms1 as f64 / n1 as f64
    );
}

// -- the network search: expert, hint, review, grade (plan Task 46) -------------------

/// A policy network in git (`models/`), enough to drive the network search in tests.
fn test_net_bytes() -> Vec<u8> {
    let p =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/stage-imitation.mjnn");
    std::fs::read(p).expect("models/stage-imitation.mjnn is in git")
}

/// The hour-72 policy with the distilled value head (Task 40e; not in git): the network
/// the app ships for the expert, hint, review and grade.
fn app_net_bytes() -> Option<Vec<u8>> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runs/p13_distill/value-distilled.mjnn");
    std::fs::read(p).ok()
}

/// A position where the player to act has exactly one legal move (random bots claim
/// often, so a hand of four melds with a banned discard comes up within a few hundred).
fn forced_position(api: &mut Api) -> String {
    for seed in 0..2000 {
        let id = new_game(api, seed);
        for _ in 0..400 {
            let legal = ok(&api.legal_actions(&id));
            let actions = legal["actions"].as_array().unwrap();
            if actions.is_empty() {
                break;
            }
            if actions.len() == 1 {
                return id;
            }
            let a = ok(&api.bot_action(&id, "random", 0));
            ok(&api.apply(&id, &a.to_string()));
        }
        api.drop_game(&id);
    }
    panic!("no one-legal-move decision in 2,000 hands");
}

#[test]
fn a_one_legal_move_decision_is_trivial_forced() {
    let (_cpu, mut api) = shared();
    let id = forced_position(&mut api);
    let pos = ok(&api.snapshot(&id)).to_string();
    let only = ok(&api.legal_actions(&id))["actions"][0].clone();
    for with_net in [false, true] {
        if with_net {
            ok(&api.set_net(&test_net_bytes()));
        }
        let g = ok(&api.grade(&pos, &only.to_string(), 100));
        assert_eq!(g["trivial"], "forced", "{g}");
        assert_eq!(g["grade"], "best");
        assert_eq!(g["loss_se"], 0.0);
        assert_eq!(g["complete"], true);
    }
}

#[test]
fn the_network_search_runs_expert_hint_review_and_grade() {
    let (_cpu, mut api) = shared();
    let id = mid_hand(&mut api, 7, 16);
    ok(&api.set_net(&test_net_bytes()));
    let legal = ok(&api.legal_actions(&id));
    let seat = legal["seat"].as_u64().unwrap() as usize;
    let codes: Vec<Value> = legal["actions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| a["code"].clone())
        .collect();

    let e = ok(&api.bot_action(&id, "expert", 300));
    assert!(codes.contains(&e["code"]), "expert move {e} is not legal");

    let h = ok(&api.hint(&id, seat, 600));
    assert_eq!(h["by"], "netsearch");
    assert!(h["complete"].is_boolean());
    let moves = h["moves"].as_array().unwrap();
    assert!(!moves.is_empty() && moves.len() <= 3);
    for m in moves {
        assert!(
            codes.contains(&m["action"]["code"]),
            "hint move {m} is not legal"
        );
        assert!(m["score"].is_number());
    }

    // The hint's first move is the steady search's best; graded, it is `best`.
    let pos = ok(&api.snapshot(&id)).to_string();
    let pick = moves[0]["action"].clone();
    let g = ok(&api.grade(&pos, &pick.to_string(), 600));
    assert_eq!(g["by"], "netsearch");
    assert_eq!(g["best"], pick);
    assert_eq!(g["grade"], "best");
    assert!(g["loss_se"].is_number());
    assert!(g["trivial"].is_null() || g["trivial"] == "flat", "{g}");
    assert!(g["numbers"]["played_score"].is_number());

    let mut played = e.clone();
    played.as_object_mut().unwrap().remove("budget_used_ms");
    played.as_object_mut().unwrap().remove("api");
    ok(&api.apply(&id, &played.to_string()));
    let r = ok(&api.review(&id, seat, 2000));
    assert_eq!(r["by"], "netsearch");
    let items = r["items"].as_array().unwrap();
    assert!(!items.is_empty());
    for item in items {
        assert!(GRADES.contains(&item["grade"].as_str().unwrap()), "{item}");
        assert!(item["loss"].as_f64().unwrap() >= 0.0);
        assert!(item.get("trivial").is_some() && item["loss_se"].is_number());
    }
}

#[test]
fn cancel_stops_a_review_and_returns_what_it_has() {
    let (_cpu, mut api) = exclusive();
    let id = new_game(&mut api, 10);
    play_out(&mut api, &id, "easy");
    ok(&api.set_net(&test_net_bytes()));
    let (api, idr) = (&api, id.as_str());
    let (r, waited) = std::thread::scope(|s| {
        let review = s.spawn(move || {
            let start = std::time::Instant::now();
            (ok(&api.review(idr, 1, 0)), start.elapsed())
        });
        std::thread::sleep(std::time::Duration::from_millis(300));
        ok(&api.cancel());
        review.join().unwrap()
    });
    assert_eq!(r["complete"], false, "{r}");
    // An unbounded review of a whole hand takes far longer than this.
    assert!(waited.as_secs_f64() < 20.0, "{waited:?}");
    let items = r["items"].as_array().unwrap();
    for item in items {
        assert!(GRADES.contains(&item["grade"].as_str().unwrap()), "{item}");
    }
    // The next call starts afresh: cancel only stops the call in hand.
    let again = ok(&api.review(idr, 1, 200));
    assert!(!again["items"].as_array().unwrap().is_empty());
}

/// Times the network expert, hint and review on the app's network, one thread, at
/// budget 0 (full samples): `cargo test -p mahjong-app-api --release -- --ignored
/// --nocapture network_search_timing`. Needs `runs/p13_distill/value-distilled.mjnn`.
#[test]
#[ignore]
fn network_search_timing() {
    let bytes = app_net_bytes().expect("runs/p13_distill/value-distilled.mjnn");
    let (_cpu, mut api) = exclusive();
    ok(&api.set_net(&bytes));
    if let Ok(b) = std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/belief-order.mjnn"),
    ) {
        ok(&api.set_belief(&b));
    }
    let ids: Vec<String> = (0..20).map(|s| mid_hand(&mut api, 200 + s, 20)).collect();
    let (mut expert, mut hint) = (Vec::new(), Vec::new());
    for id in &ids {
        let seat = ok(&api.legal_actions(id))["seat"].as_u64().unwrap() as usize;
        expert.push(
            ok(&api.bot_action(id, "expert", 0))["budget_used_ms"]
                .as_u64()
                .unwrap(),
        );
        hint.push(
            ok(&api.hint(id, seat, 0))["budget_used_ms"]
                .as_u64()
                .unwrap(),
        );
    }
    expert.sort();
    hint.sort();
    println!("expert ms: median {} max {}", expert[10], expert[19]);
    println!("hint (steady) ms: median {} max {}", hint[10], hint[19]);
}

/// Everything of a grade but the time it took.
fn untimed(s: &str) -> Value {
    let mut v = ok(s);
    v.as_object_mut().unwrap().remove("budget_used_ms");
    v
}

#[test]
fn a_grade_from_the_seats_view_is_the_grade_from_the_whole_hand() {
    let (_cpu, mut api) = shared();
    ok(&api.set_net(&app_net_bytes().unwrap_or_else(test_net_bytes)));
    let id = new_game(&mut api, 100);
    let (mut turns, mut windows) = (0, 0);
    for n in 0.. {
        let legal = ok(&api.legal_actions(&id));
        let actions = legal["actions"].as_array().unwrap();
        if actions.is_empty() {
            break;
        }
        // The last legal move of a few decisions, graded both ways.
        let turn = legal["phase"] == "turn";
        let count = if turn { &mut turns } else { &mut windows };
        if n % 6 == 5 && legal["phase"] != "flower" && *count < 3 {
            *count += 1;
            let action = actions.last().unwrap().to_string();
            let whole = untimed(&api.grade(&ok(&api.snapshot(&id)).to_string(), &action, 0));
            let mut view = ok(&api.view(&id, legal["seat"].as_u64().unwrap() as usize));
            let mine = untimed(&api.grade_view(&view.to_string(), &action, 0));
            assert_eq!(mine, whole, "decision {n}");
            if n < 6 {
                view.as_object_mut().unwrap().remove("seed");
                ok(&api.grade_view(&view.to_string(), &action, 0));
            }
        }
        let a = ok(&api.bot_action(&id, "medium", 0));
        ok(&api.apply(&id, &a.to_string()));
    }
    assert!(
        turns == 3 && windows >= 1,
        "{turns} turns, {windows} windows"
    );
    assert_eq!(
        error_code(&api.grade_view(r#"{"seat": 0}"#, "{}", 0)),
        "error.bad_json"
    );
}

// -- the expert level by the EV rule (plan 2026-11-16 Task 61) -----------------------

fn search_data(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../search/tests/data")
        .join(name)
}

fn code_of(api: &Api, id: &str, level: &str) -> Value {
    ok(&api.bot_action(id, level, 0))["code"].clone()
}

#[test]
fn with_the_ev_model_expert_plays_the_lab_agent_and_nothing_else_changes() {
    use mahjong_games::{Game, Policy};
    use mahjong_hk::{Action, State};
    use rand::{rngs::SmallRng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let (_cpu, mut old) = shared();
    let mut api = Api::new();
    let net = std::fs::read(search_data("ev-tiny-net.mjnn")).unwrap();
    for a in [&mut old, &mut api] {
        ok(&a.set_net(&net));
    }
    let ev = std::fs::read(search_data("ev-tiny.mjnn")).unwrap();
    assert_eq!(ok(&api.set_ev(&ev))["ev"], true);
    let agent = mahjong_search::Agent::parse(&format!(
        "evrule:path={},ev={},margin=2",
        search_data("ev-tiny-net.mjnn").display(),
        search_data("ev-tiny.mjnn").display()
    ))
    .unwrap();

    let rules = mahjong_app_api::shapes::rules_from_json(None).unwrap();
    let mut rng = SmallRng::seed_from_u64(1);
    let (mut decisions, mut not_the_search) = (0, 0);
    for seed in 0..1 {
        let (id, id_old) = (new_game(&mut api, seed), new_game(&mut old, seed));
        let mut state = State::new_deal(rules, &mut ChaCha8Rng::seed_from_u64(seed));
        while state.current_player().is_some() {
            let legal = state.legal_actions_vec();
            let want: Action = agent.choose(&state, &legal, &mut rng);
            assert_eq!(code_of(&api, &id, "expert"), want.code(), "seed {seed}");
            if decisions % 10 == 0 {
                // The search plays on under its own name, move for move as without the model.
                let search = code_of(&old, &id_old, "expert");
                assert_eq!(code_of(&api, &id, "expert-search"), search);
                assert_eq!(code_of(&old, &id_old, "expert-search"), search);
                not_the_search += usize::from(search != want.code());
                for level in mahjong_app_api::BOT_LEVELS
                    .iter()
                    .filter(|l| **l != "expert")
                {
                    assert_eq!(
                        code_of(&api, &id, level),
                        code_of(&old, &id_old, level),
                        "{level}"
                    );
                }
            }
            if decisions % 40 == 0 {
                let seat = state.current_player().unwrap();
                let hint = |a: &Api, id: &str| untimed(&a.hint_with_samples(id, seat, 0, 8));
                assert_eq!(hint(&api, &id), hint(&old, &id_old));
                let pos = ok(&old.snapshot(&id_old)).to_string();
                let last = ok(&old.legal_actions(&id_old))["actions"]
                    .as_array()
                    .unwrap()
                    .last()
                    .unwrap()
                    .to_string();
                let grade = |a: &Api| untimed(&a.grade(&pos, &last, 0));
                assert_eq!(grade(&api), grade(&old));
            }
            let mv = json!(want.code());
            for (a, i) in [(&mut api, &id), (&mut old, &id_old)] {
                let legal = ok(&a.legal_actions(i));
                let action = legal["actions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|x| x["code"] == mv)
                    .unwrap()
                    .to_string();
                ok(&a.apply(i, &action));
            }
            state.apply(want);
            decisions += 1;
        }
    }
    assert!(decisions > 40 && not_the_search > 0);
}

#[test]
fn a_bad_ev_model_is_an_error_and_expert_keeps_its_search() {
    let (_cpu, mut api) = shared();
    let id = mid_hand(&mut api, 5, 20);
    ok(&api.set_net(&test_net_bytes()));
    let search = code_of(&api, &id, "expert");
    assert_eq!(error_code(&api.set_ev(b"not a network")), "error.bad_ev");
    assert_eq!(error_code(&api.set_ev(&test_net_bytes())), "error.bad_ev");
    assert_eq!(code_of(&api, &id, "expert"), search);
}
