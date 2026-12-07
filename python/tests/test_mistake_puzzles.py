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


def test_puzzle_rating_is_where_the_rungs_cross_the_bar():
    """Task 44b: linear between the two rungs either side of the bar, floor and ceiling at the end rungs."""
    rungs = {"random": -750.0, "weak": 0.0, "mid": 1000.0, "strong": 2000.0}
    even = {"random": 0.0, "weak": 0.1, "mid": 0.5, "strong": 0.9}
    assert PE.crossing_rating(even, rungs) == 1000.0
    # 0.3 -> 0.9 between mid and strong: the bar is a third of the way
    assert PE.crossing_rating({**even, "mid": 0.3}, rungs) == 1333.3
    # every rung solves it: the floor; none does: the ceiling
    assert PE.crossing_rating({r: 1.0 for r in rungs}, rungs) == -750.0
    assert PE.crossing_rating({r: 0.0 for r in rungs}, rungs) == 2000.0
    # a rung missing from the table does not count
    assert PE.crossing_rating({**even, "other": 1.0}, rungs) == 1000.0


def test_puzzle_rating_corrects_for_guessing():
    """A two-move puzzle: random scores 0.5, so the bar is 0.75, not 0.5."""
    rungs = {"random": -750.0, "weak": 0.0, "strong": 1000.0}
    probs = {"random": 0.5, "weak": 0.5, "strong": 1.0}
    assert PE.crossing_rating(probs, rungs, chance=0.5) == 500.0
    assert PE.crossing_rating(probs, rungs, chance=0.0) == -750.0  # without the correction: floor


def test_puzzle_rating_pools_rungs_out_of_order():
    """A sampled rung below its weaker neighbour is pooled with it (isotonic fit)."""
    assert PE.isotonic([0.2, 0.8, 0.4, 1.0]) == pytest.approx([0.2, 0.6, 0.6, 1.0])
    rungs = {"a": 0.0, "b": 1000.0, "c": 2000.0, "d": 3000.0}
    # b and c pool to 0.6: the 0.5 bar is crossed between a (0.2) and b (0.6)
    assert PE.crossing_rating({"a": 0.2, "b": 0.8, "c": 0.4, "d": 1.0}, rungs) == 750.0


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


def test_candidates_ship_and_drop_under_the_steady_best():
    """Task 44c: the steady best is the answer; bot mistakes between the good and inaccuracy
    lines stay out of the file; a puzzle the strongest rung fails more than random is dropped."""
    import mistake_puzzles as MP

    def m(a, ev, se=0.1):
        return {"action": a, "ev": ev, "se": 0.1, "loss": 0.0, "loss_se": se}

    moves = [m(1, 5.0, 0.0), m(2, 1.0), m(3, -4.0)]
    r = {"forced": False, "flat": False, "best": 2, "stable_best": 1, "moves": moves}
    assert MP.candidate({**r, "stable_loss": 4.0}, 2.0)  # the decider's pick 2 plays no part
    assert not MP.candidate({**r, "stable_loss": 1.5}, 2.0)  # the bot lost under the line
    bot = {"origin": "bot_mistake", "bot_loss": 7.0, "second": {"loss": 4.0}}
    assert not MP.ships(bot, 6.0)  # the lead is under 6 points: side file
    assert MP.ships({**bot, "second": {"loss": 6.5}}, 6.0)
    assert MP.ships({"origin": "pool"}, 6.0)
    assert MP.knee_below_random({"random": 0.5, "expert-knee": 0.25})
    assert not MP.knee_below_random({"random": 0.5, "expert-knee": 0.5})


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
        "options": [{"code": 2, "ev": 5.0, "se": 0.1}, {"code": 133, "ev": 1.0, "se": 0.1}],
        "answers": [
            {
                "action": {"type": "action.discard", "tile": "3m", "code": 2},
                "grade": "best",
                "ev": 5.0,
                "reasons": [{"key": "reason.score_margin", "args": {"points": 4.0, "se": 0.1}}],
            },
            {
                "action": {"type": "action.pass", "code": 133},
                "grade": "mistake",
                "ev": 1.0,
                "reasons": [{"key": "reason.score_loss", "args": {"points": 4.0, "se": 0.1}}],
            },
        ],
    }
    assert MP.validate_drill(good) == []
    bad = json.loads(json.dumps(good))
    bad["answers"][0]["reasons"] = []
    bad["answers"][1]["action"] = {"type": "action.discard", "tile": "F1", "code": 133}
    assert len(MP.validate_drill(bad)) == 3  # no reason, its missing figure, and the bad tile
    # Task 44d: a points figure that is not the steady search's fails
    hint = json.loads(json.dumps(good))
    hint["answers"][1]["reasons"][0]["args"]["points"] = 58.67
    assert MP.validate_drill(hint) == ["answers[1]: points [58.67] differ from options (4.00)"]


def test_drill_reasons_carry_the_steady_numbers():
    """Task 44d: the app hint's points sentence is replaced by the steady search's numbers, and
    each answer carries its steady EV."""
    import mistake_puzzles as MP

    def m(a, ev, loss_se, *reasons):
        act = {"type": "action.discard", "tile": ["1m", "2m", "3m"][a], "code": a}
        return {
            "action": a,
            "ev": ev,
            "se": 0.1,
            "loss_se": loss_se,
            "app_action": act,
            "reasons": [{"key": k, "args": x} for k, x in reasons],
        }

    shanten = ("reason.best_shanten", {"shanten": 1})
    moves = [
        m(0, 5.0, 0.0, shanten, ("reason.score_margin", {"points": 58.67, "se": 29.02})),
        m(1, 2.85, 0.5, ("reason.score_loss", {"points": 58.67, "se": 29.02})),
        m(2, 4.5, 1.0, ("reason.score_loss", {"points": 9.0, "se": 1.0})),
    ]
    r = {
        "id": "p",
        "theme": next(iter(themes.PROMPTS)),
        "position": {"game": "mahjong", "history": [], "wall": []},
        "seat": 0,
        "band": None,
        "origin": "pool",
        "best": 0,
        "moves": moves,
        "second": {"loss": 0.5, "loss_se": 1.0},
        "good_probs": {},
    }
    d = MP.drill_of(r, 1000.0, MP.lines_of())
    assert [a["ev"] for a in d["answers"]] == [5.0, 4.5, 2.85]
    assert [a["reasons"] for a in d["answers"]] == [
        [
            {"key": "reason.best_shanten", "args": {"shanten": 1}},
            {"key": "reason.score_margin", "args": {"points": 0.5, "se": 1.0}},
        ],
        [{"key": "reason.close_call", "args": {"points": 0.5, "se": 1.0}}],
        [{"key": "reason.score_loss", "args": {"points": 2.15, "se": 0.5}}],
    ]
    assert MP.validate_drill(d) == []
