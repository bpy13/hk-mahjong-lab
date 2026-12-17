"""`experiments/puzzle_compare_page.py`: tile names, the app's grades, tie-breaks, verdicts, what
another seat shows and the JSON export."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LINES = [("great", 0.5), ("good", 2.0), ("inaccuracy", 6.0), ("mistake", 9.0)]


def _load():
    spec = importlib.util.spec_from_file_location(
        "puzzle_compare_page", ROOT / "experiments" / "puzzle_compare_page.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["puzzle_compare_page"] = mod
    spec.loader.exec_module(mod)
    return mod


pcp = _load()


def test_tile_names() -> None:
    names = {0: "一萬", 8: "九萬", 9: "一筒", 26: "九索", 27: "東", 31: "白", 33: "中", 34: "梅"}
    for code, name in names.items():
        assert pcp.tile_name(code) == name
    assert pcp.tile_name(41) == "冬"


def test_grade_follows_the_app_lines() -> None:
    lines, worst = pcp.grade_lines()
    assert pcp.grade(True, 50.0, lines, worst) == "best"
    low = 0.0
    for word, limit in lines:
        assert pcp.grade(False, low, lines, worst) == word
        assert pcp.grade(False, limit - 0.01, lines, worst) == word
        low = limit
    assert pcp.grade(False, low, lines, worst) == worst
    # Every grade the app can give has a name on the page.
    assert {w for w, _ in lines} | {worst, "best"} == set(pcp.GRADE_WORDS)


def test_ties_go_to_the_network_liking() -> None:
    assert pcp.best_index(np.array([0.0, 0.0, -1.0]), np.array([-2.0, -0.5, 0.0])) == 1
    assert pcp.best_index(np.array([1.0, 0.0]), np.array([-5.0, 0.0])) == 0


def test_times_and_stages() -> None:
    assert pcp.pc_time(968) == "16 minutes"
    assert pcp.pc_time(62692) == "17.4 hours"
    assert [pcp.stage_of(d) for d in (23, 24, 47, 48)] == ["early", "middle", "middle", "late"]


def _verdict(today: list[float], best: dict[str, int]) -> str:
    key = np.array([10.0, 0.0, -20.0])
    halves = (np.array([12.0, 0.0, -18.0]), np.array([8.0, 0.0, -22.0]))
    values = {"key": key, "own": key, "today": np.array(today), "t59": np.array(today)}
    return pcp.verdict([0, 9, 31], values, best, halves, pcp.tile_name, LINES, "blunder")


def test_verdict_when_all_agree() -> None:
    best = dict.fromkeys(("key", "own", "today", "t59"), 0)
    assert _verdict([10.0, 0.0, -20.0], best) == "All four pick 一萬."


def test_verdict_groups_picks_and_names_the_kindest_miss() -> None:
    # Today's review and Task 59 pick 一筒 (0 points by the key against 10 for its own pick);
    # today grades 白 great (0.4 below its best) where the key grades it a blunder (30 below).
    # Every figure is a move's expected points, never its gap to the best move.
    best = {"key": 0, "own": 0, "today": 1, "t59": 1}
    assert _verdict([-5.0, 0.0, -0.4], best) == (
        "The answer key picks 一萬. Reading on the key's layouts agrees. Today's review and "
        "Task 59 pick 一筒: the key gives it 0.0 points against 10.0 for 一萬 (the key's two "
        "halves: 0.0 and 0.0 against 12.0 and 8.0). Today's review grades 白 很好 (great); the "
        "key grades it 大錯 (blunder): -20.0 points against 10.0 for 一萬."
    )


def test_quick_gaps_become_expected_points() -> None:
    # The first choice (gap 0) takes its own play-out points; the others keep their gaps to it.
    gaps = np.array([-5.0, 0.0, -0.4])
    assert pcp.with_points(gaps, [0, 9, 31], {9: 7.5, 0: 1.0}).tolist() == [2.5, 7.5, 7.1]
    # Without those points the gaps stay as they are.
    assert pcp.with_points(gaps, [0, 9, 31], {0: 1.0}).tolist() == gaps.tolist()


def test_another_seat_shows_no_hidden_tiles() -> None:
    view = {
        "hand": [31, 0, 5],
        "melds": [[], [{"kind": "kong", "tile": 27, "tiles": [27] * 4, "concealed": True}], [], []],
        "bonus": [[34], [], [], []],
        "concealed_counts": [3, 9, 13, 13],
        "river": [[1, 9, 0], [0, 31, 1]],
    }
    other = pcp.seat_html(view, 1, 0)
    assert "9 tiles" in other
    assert other.count('class="t back"') == 4
    assert "東" not in other
    mine = pcp.seat_html(view, 0, 0)
    assert mine.index('title="一萬"') < mine.index('title="六萬"') < mine.index('title="白"')
    assert 'title="白 (claimed)"' in mine
    assert 'title="梅"' in mine


def _puzzle() -> dict:
    return {
        "id": 7,
        "seat": 0,
        "discards": 30,
        "legal": [0, 9, 31],
        "values": {"key": np.array([10.0, 0.0, -20.0]), "today": np.array([-5.0, 0.0, -0.4])},
        "best": {"key": 0, "today": 1},
        "halves": (np.array([12.0, 0.0, -18.0]), np.array([8.0, 0.0, -22.0])),
        "key_seconds": 968.0,
        "key_layouts": 512,
        "view": {
            "hand": [31, 0, 9],
            "last_drawn": 9,
            "melds": [[], [{"kind": "kong", "tiles": [27] * 4, "concealed": True}], [], []],
            "bonus": [[34], [], [], []],
            "concealed_counts": [3, 9, 13, 13],
            "river": [[1, 5, 0], [0, 31, 1]],
            "wall_remaining": 40,
            "river_from_hand": [True, False],
        },
    }


def test_puzzle_data_is_plain_json_from_the_players_view() -> None:
    pz = _puzzle()
    d = pcp.puzzle_data(2, pz, LINES, "blunder", pcp.tile_name)
    assert json.loads(json.dumps(d)) == d
    key, today = d["methods"]
    assert (key["key"], key["kind"], today["key"], today["kind"]) == (
        "key",
        "expensive",
        "today",
        "quick",
    )
    assert key["best"] == 0 and key["loss"] == [0.0, 10.0, 30.0]
    assert key["grade"] == ["best", "blunder", "blunder"]
    assert today["best"] == 1 and today["grade"] == ["inaccuracy", "best", "great"]
    assert d["moves"][2] == {"code": 31, "name": "白"}
    assert (d["n"], d["stage"], d["key_time"]) == (2, "middle", "16 minutes")
    view = d["view"]
    # Only the deciding seat's own view: no drawn-or-from-hand marks, another seat's concealed
    # set face down; the player's own drawn tile is kept.
    assert "river_from_hand" not in view
    assert view["melds"][1][0]["tiles"] == [None] * 4
    assert view["last_drawn"] == 9
    assert view["river"] == [[1, 5, False], [0, 31, True]]
    assert d["verdict"].startswith("The answer key picks 一萬. Today's review picks 一筒:")
    assert d["pending"] is False
    assert (d["key_layouts"], d["key_plays"]) == (512, 512)


def test_a_layout_played_on_several_walls_counts_once() -> None:
    assert pcp.layout_count({"layouts": [0, 0, 1, 1, 2, 2], "points": [[1.0]] * 6}) == 3
    assert pcp.layout_count({"points": [[1.0]] * 6}) == 6
    # The plan key's files have a row a layout and say how many plays stand behind them.
    assert pcp.play_count({"layouts": [0, 1, 2], "plays": 15, "points": [[1.0]] * 3}) == 15
    # ... and whether the key's own play-out of each layout is one more.
    own = {"layouts": [0, 1, 2], "plays": 15, "own": 1, "points": [[1.0]] * 3}
    assert pcp.play_count(own) == 18
    assert pcp.play_count({"layouts": [0, 0, 1, 1], "points": [[1.0]] * 4}) == 4
    pz = {**_puzzle(), "key_layouts": 512, "key_plays": 1536}
    assert pcp.puzzle_data(1, pz, LINES, "blunder", pcp.tile_name)["key_plays"] == 1536


def _with_old() -> dict:
    # The plan key picks 一萬 (10 points); the old key gave 白 the most.
    pz = _puzzle()
    pz["values"]["old"] = np.array([4.0, 0.0, 6.0])
    pz["best"]["old"] = 2
    pz["plan_key"] = True
    return pz


def test_the_old_key_is_a_fifth_method() -> None:
    pz = _with_old()
    d = pcp.puzzle_data(1, pz, LINES, "blunder", pcp.tile_name)
    assert [m["key"] for m in d["methods"]] == ["key", "old", "today"]
    old = d["methods"][1]
    assert (old["name"], old["best"], old["value"]) == ("Old answer key", 2, [4.0, 0.0, 6.0])
    # The verdict gives the new key's points for the old key's pick.
    assert "Old answer key picks 白: the key gives it -20.0 points against 10.0" in d["verdict"]
    page = pcp.page_html([pz], LINES, "blunder", pcp.tile_html, pcp.tile_name)
    assert "<b>Old answer key</b>" in page and "on the old key" in page
    assert "<th>Old answer key<br>" in page
    # Without it the page names one key and no fifth column, in the cards or the summary.
    plain = pcp.page_html([_puzzle()], LINES, "blunder", pcp.tile_html, pcp.tile_name)
    assert "Old answer key" not in plain and "on the key" in plain


def test_a_position_still_on_the_old_key_is_marked() -> None:
    new, waiting = _with_old(), _puzzle()
    waiting["id"] = 8
    pcp.mark_pending([new, waiting])
    assert (new["pending"], waiting["pending"]) == (False, True)
    page = pcp.page_html([new, waiting], LINES, "blunder", pcp.tile_html, pcp.tile_name)
    assert page.count(pcp.PENDING) == 1
    assert page.index('id="p8"') < page.index(pcp.PENDING)
    assert pcp.puzzle_data(2, waiting, LINES, "blunder", pcp.tile_name)["pending"] is True
    # A page with no plan key at all marks nothing.
    both = [_puzzle(), _puzzle()]
    pcp.mark_pending(both)
    assert [pz["pending"] for pz in both] == [False, False]
