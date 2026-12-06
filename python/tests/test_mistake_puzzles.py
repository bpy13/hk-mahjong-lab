# ruff: noqa: E501
"""Plan Task 44: the ported theme tagger, the puzzle rating and the puzzle driver's rules."""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

import pytest
from mahjong.teach import themes
from mahjong.teach.grading import puzzle_elo as PE

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
POOL = ROOT.parent / "hk-games/runs/mahjong-puzzles/puzzles-old-rules.json"


def mv(kind: str, tile: str | None = None, *reasons: tuple[str, dict]) -> dict:
    act = {"type": f"action.{kind}", "code": 0}
    if tile:
        act["tile"] = tile
    return {"action": act, "reasons": [{"key": k, "args": a} for k, a in reasons]}


def hint(threat=(0, 0, 0, 0), rows=(), shanten=2) -> dict:
    return {
        "moves": [],
        "danger": {"threat": list(threat)},
        "discards": [{"tile": t, "danger": d} for t, d in rows],
        "progress": {"shanten": shanten},
    }


def test_claim_phase_is_claim_or_not():
    h = hint()
    assert themes.theme_of(h, "claim", mv("pung"), mv("pass")) == "skill.mj_claim_or_not"


def test_a_win_is_not_a_puzzle():
    assert themes.theme_of(hint(), "turn", mv("self_drawn_win"), mv("discard", "1m")) is None


def test_defence_needs_a_threat_and_a_much_safer_best():
    h = hint((0, 0.5, 0, 0), [("3m", 0.0), ("4m", 0.2)])
    a, b = mv("discard", "3m"), mv("discard", "4m")
    assert themes.theme_of(h, "turn", a, b) == "skill.mj_defence"
    assert themes.theme_of(h, "turn", a, b, seat=1) != "skill.mj_defence"  # the threat is own


def test_wait_shape_then_honours_then_efficiency_then_mixed():
    ready = ("reason.ready_for_faan", {"waits": 6})
    ready_b = ("reason.ready_for_faan", {"waits": 3})
    assert (
        themes.theme_of(hint(), "turn", mv("discard", "3m", ready), mv("discard", "4m", ready_b))
        == "skill.mj_wait_shape"
    )
    assert (
        themes.theme_of(hint(), "turn", mv("discard", "E"), mv("discard", "4m"))
        == "skill.mj_honours"
    )
    best = ("reason.best_shanten", {})
    assert (
        themes.theme_of(hint(), "turn", mv("discard", "3m", best), mv("discard", "4m"))
        == "skill.mj_efficient_discards"
    )
    assert (
        themes.theme_of(hint(), "turn", mv("discard", "3m"), mv("discard", "4m"))
        == "skill.mj_mixed"
    )
    assert (
        themes.theme_of(hint(), "turn", mv("concealed_kong", "3m"), mv("discard", "4m"))
        == "skill.mj_mixed"
    )


def test_faan_path_theme():
    a = mv("discard", "3m", ("reason.keeps_faan_path", {}))
    b = mv("discard", "4m", ("reason.breaks_faan_path", {}))
    assert themes.theme_of(hint(), "turn", a, b) == "skill.mj_reach_faan"


@pytest.mark.skipif(not POOL.exists(), reason="hk-games pool not beside this repo")
def test_theme_matches_the_pool_on_50_puzzles():
    """The app's own tagger named the pool's themes; the port gives the same on a stratified 50
    (puzzles whose second answer the cheap hint does not list carry no reasons and are skipped)."""
    mahjong_app_api = pytest.importorskip("mahjong_app_api")
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    by = collections.defaultdict(list)
    for p in pool:
        by[p["skill"]].append(p)
    rng = random.Random(1)
    sel = [p for v in by.values() for p in rng.sample(v, min(8, len(v)))]
    api = mahjong_app_api.MahjongApi()
    same = checked = 0
    for p in sel:
        gid = json.loads(api.restore(json.dumps(p["position"])))["game_id"]
        phase = json.loads(api.legal_actions(gid))["phase"]
        h = json.loads(api.hint_with_samples(gid, 0, 0, 24))
        api.drop_game(gid)
        by_code = {m["action"]["code"]: m for m in h["moves"]}
        codes = [a["action"]["code"] for a in p["answers"][:2]]
        if not all(c in by_code for c in codes):
            continue
        checked += 1
        same += themes.theme_of(h, phase, by_code[codes[0]], by_code[codes[1]], 0) == p["skill"]
    assert checked >= 50
    assert same == checked


def test_puzzle_rating_follows_the_rung_that_gets_it_right():
    rungs = {"weak": 0.0, "mid": 1000.0, "strong": 2000.0}
    easy = {"weak": 0.9, "mid": 0.95, "strong": 0.98}
    hard = {"weak": 0.02, "mid": 0.05, "strong": 0.4}
    assert PE.decision_rating(easy, rungs, 1 / 200) < PE.decision_rating(hard, rungs, 1 / 200)
    even = {"weak": 0.1, "mid": 0.5, "strong": 0.9}
    assert abs(PE.decision_rating(even, rungs, 1 / 300) - 1000) < 30


def test_slope_is_positive_when_better_rungs_pick_better():
    rungs = {"weak": 0.0, "strong": 1000.0}
    assert PE.fit_slope([{"weak": 0.2, "strong": 0.8}], rungs) > 0
    assert PE.fit_slope([{"weak": 0.5, "strong": 0.5}], rungs) == PE.SLOPE  # no signal: fallback


def test_clear_rule_and_grade_words():
    import mistake_puzzles as MP

    lines = {"great": 0.5, "good": 1.0, "inaccuracy": 3.5, "mistake": 5.5}
    assert [MP.grade_word(x, lines) for x in (-1, 0.9, 3.0, 5.0, 9)] == [
        "best",
        "good",
        "inaccuracy",
        "mistake",
        "blunder",
    ]
    # On a line: the harsher word, as the app's grade_for (loss < limit).
    assert [MP.grade_word(x, lines) for x in (1.0, 3.5, 5.5)] == [
        "inaccuracy",
        "mistake",
        "blunder",
    ]

    def m(a, ev, se=0.0):
        return {"action": a, "ev": ev, "se": 0.1, "loss": 0.0, "loss_se": se}

    # pick 1 (EV 5) leads the runner-up 2 (EV 1) by 4 with a paired SE of 0.5: clear at 3.5
    moves = [m(1, 5.0), m(2, 1.0, 0.5), m(3, -4.0, 0.5)]
    assert MP.is_clear(moves, 1, 3.5)
    assert not MP.is_clear(moves, 1, 4.5)  # the lead is under the line
    noisy = [m(1, 5.0), m(2, 1.0, 3.0)]
    assert not MP.is_clear(noisy, 1, 3.5)  # the 95 % range of the lead reaches 0


def test_validate_drill_checks_the_answers():
    import mistake_puzzles as MP

    good = {
        "id": "x",
        "game": "mahjong",
        "skill": "skill.mj_mixed",
        "prompt": "drill.mj_which_tile",
        "rating": 1000,
        "seat": 2,
        "source": "solver",
        "position": {"game": "mahjong", "history": [], "wall": []},
        "answers": [
            {
                "action": {"type": "action.discard", "tile": "3m"},
                "grade": "best",
                "reasons": [{"key": "reason.score_margin", "args": {}}],
            },
            {"action": {"type": "action.pass"}, "grade": "mistake", "reasons": []},
        ],
    }
    assert MP.validate_drill(good) == []
    bad = json.loads(json.dumps(good))
    bad["answers"][0]["reasons"] = []
    bad["answers"][1]["action"] = {"type": "action.discard", "tile": "F1"}
    assert len(MP.validate_drill(bad)) == 2
