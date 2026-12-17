"""`experiments/puzzle_compare_page.py`: tile names, the app's grades, tie-breaks, verdicts, what
another seat shows, each figure's 95 % range, the too-close marks and the JSON export."""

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


def _verdict(today: list[float], best: dict[str, int], close: np.ndarray | None = None) -> str:
    key = np.array([10.0, 0.0, -20.0])
    halves = (np.array([12.0, 0.0, -18.0]), np.array([8.0, 0.0, -22.0]))
    values = {"key": key, "own": key, "today": np.array(today), "t59": np.array(today)}
    return pcp.verdict([0, 9, 31], values, best, halves, pcp.tile_name, LINES, "blunder", close)


def test_verdict_when_all_agree() -> None:
    best = dict.fromkeys(("key", "own", "today", "t59"), 0)
    assert _verdict([10.0, 0.0, -20.0], best) == "All four pick 一萬."


def test_verdict_groups_picks_and_names_the_kindest_miss() -> None:
    # Today's review and Task 59 pick 一筒 (0 points by the key against 10 for its own pick);
    # today grades 白 great (0.4 below its best) where the key grades it a blunder (30 below).
    # Every figure is a move's expected points, never its gap to the best move.
    best = {"key": 0, "own": 0, "today": 1, "t59": 1}
    assert _verdict([-5.0, 0.0, -0.4], best) == (
        "The answer key picks 一萬. Look-ahead test agrees. Today's review and Late-hand review "
        "pick 一筒: the key gives it 0.0 points against 10.0 for 一萬 (the key's two "
        "halves: 0.0 and 0.0 against 12.0 and 8.0). Today's review grades 白 很好 (great); the "
        "key grades it 大錯 (blunder): -20.0 points against 10.0 for 一萬."
    )
    # A move the key cannot tell from its best has no firm grade there: it is not named.
    unsure = _verdict([-5.0, 0.0, -0.4], best, np.array([False, False, True]))
    assert unsure.endswith("against 12.0 and 8.0).") and "白" not in unsure


def test_quick_gaps_become_expected_points() -> None:
    # The first choice (gap 0) takes its own play-out points; the others keep their gaps to it.
    gaps = np.array([-5.0, 0.0, -0.4])
    assert pcp.with_points(gaps, [0, 9, 31], {9: 7.5, 0: 1.0}).tolist() == [2.5, 7.5, 7.1]
    # Without those points the gaps stay as they are.
    assert pcp.with_points(gaps, [0, 9, 31], {0: 1.0}).tolist() == gaps.tolist()


def test_a_figure_carries_its_spread() -> None:
    # The standard error of a mean over rows: sd / root of the rows; one row gives none.
    rows = np.array([[1.0, 4.0], [3.0, 4.0], [5.0, 4.0], [7.0, 4.0]])
    se = pcp.mean_se(rows)
    assert np.allclose(se, [np.std([1, 3, 5, 7], ddof=1) / 2, 0.0])
    assert np.isnan(pcp.mean_se(rows[:1])).all()
    # A phone review's spread: the standard deviation over repeat runs; one run gives none.
    assert pcp.run_spread([np.array([1.0, 2.0])]) is None
    two = pcp.run_spread([np.array([1.0, 2.0]), np.array([3.0, 2.0])])
    assert two is not None and np.allclose(two, [np.sqrt(2.0), 0.0])
    assert pcp.pm(np.array([1.94, np.nan]), 0) == " ±1.9"
    assert pcp.pm(np.array([1.94, np.nan]), 1) == "" and pcp.pm(None, 0) == ""


def test_a_95_percent_range_and_the_moves_too_close_to_call() -> None:
    rows = np.array([[1.0, 4.0], [3.0, 4.0], [5.0, 4.0], [7.0, 4.0]])
    se = pcp.mean_se(rows)
    # A mean over layouts: 1.96 standard errors; the mean of two halves' means takes both.
    assert np.allclose(pcp.mean_range([rows]), 1.96 * se)
    assert np.allclose(pcp.mean_range([rows, rows]), 1.96 * se / np.sqrt(2))
    # Few repeat runs: Student's t in place of 1.96 (nine runs: 2.306); many runs: 1.96.
    assert (pcp.t95(1), pcp.t95(8), pcp.t95(30), pcp.t95(31)) == (12.706, 2.306, 2.042, 1.96)
    assert np.isnan(pcp.t95(0))
    runs = [np.array([1.0, 2.0]), np.array([3.0, 2.0]), np.array([2.0, 2.0])]
    got = pcp.run_range(runs)
    assert got is not None and np.allclose(got, [4.303 * 1.0, 0.0])
    assert pcp.run_range(runs[:1]) is None and pcp.run_gap_range(runs[:1], 0) is None
    # A gap's range comes from each layout's (or run's) own difference: two moves that rise and
    # fall together have a narrow one, however wide their own ranges.
    pair = np.array([[10.0, 8.0, 0.0], [30.0, 29.0, 0.0], [50.0, 47.0, 0.0], [70.0, 68.0, 0.0]])
    gap = pcp.gap_range([pair], 0)
    assert gap[0] == 0.0 and np.isclose(gap[1], 1.96 * np.std([2, 1, 3, 2], ddof=1) / 2)
    assert gap[1] < pcp.mean_range([pair])[0] / 10
    run_gap = pcp.run_gap_range(runs, 1)
    assert run_gap is not None and np.allclose(run_gap, [4.303 * 1.0, 0.0])
    # Too close to call: the gap to the best move is inside the gap's range. Never the best itself.
    values = np.array([10.0, 9.0, 4.0])
    assert pcp.too_close(values, 0, np.array([0.0, 1.5, 1.5])).tolist() == [False, True, False]
    assert pcp.too_close(values, 0, np.array([0.0, 0.5, np.nan])).tolist() == [False, False, False]
    assert pcp.too_close(values, 0, None) is None


def test_a_repeat_runs_level_is_its_own_play_outs_or_todays() -> None:
    legal = [0, 9]
    # Two runs of today's review: the gaps by move, and its own play-out points by move.
    today = [
        ({7: {0: 0.0, 9: -2.0}}, {7: {0: 30.0, 9: 27.0}}),
        ({7: {0: -1.0, 9: 0.0}}, {7: {0: 33.0, 9: 36.0}}),
    ]
    assert np.allclose(pcp.repeat_points(7, legal, today, today), [[30.0, 28.0], [35.0, 36.0]])
    # The late-hand review late in a hand makes no play-outs: the same run of today's review
    # gives the level of its first choice.
    late = [({7: {0: 0.0, 9: -4.0}}, {7: {}}), ({7: {0: 0.0, 9: -1.0}}, {})]
    assert np.allclose(pcp.repeat_points(7, legal, late, today), [[30.0, 26.0], [33.0, 32.0]])
    # A run with no level anywhere, without every move, or of another position is left out.
    assert len(pcp.repeat_points(7, legal, late, today[:1])) == 1
    assert pcp.repeat_points(7, legal, [({7: {0: 0.0}}, {})], today) == []
    assert pcp.repeat_points(8, legal, late, today) == []


def test_rows_without_play_out_points_give_no_level(tmp_path: Path) -> None:
    late = [{"move": 0, "ev": 0.0, "full": None}, {"move": 9, "ev": -1.0, "full": None}]
    early = [{"move": 0, "ev": 0.0, "full": 12.5}, {"move": 9, "ev": -3.0}]
    f = tmp_path / "rows.jsonl"
    f.write_text(
        json.dumps({"id": 7, "moves": late}) + "\n" + json.dumps({"id": 8, "moves": early}) + "\n",
        encoding="utf-8",
    )
    assert pcp._fulls(f, {7, 8}) == {7: {}, 8: {0: 12.5}}
    assert pcp._rows(f, {7}) == {7: {0: 0.0, 9: -1.0}}


def test_the_keys_lead_carries_the_spread_of_the_gap() -> None:
    # Two moves that rise and fall together over the layouts: each has a wide spread of its
    # own, their gap a narrow one.
    pa = np.array([[10.0, 8.0, 0.0], [30.0, 29.0, 0.0], [50.0, 47.0, 0.0], [70.0, 68.0, 0.0]])
    pb = pa + 1.0
    lead = pcp.key_lead(pa, pb, 0)
    assert lead is not None
    nxt, gap, se = lead
    assert nxt == 1 and np.isclose(gap, 2.0)
    half = np.std([2.0, 1.0, 3.0, 2.0], ddof=1) / 2
    assert np.isclose(se, np.sqrt(2 * half**2) / 2) and se < pcp.mean_se(pa)[0] / 10
    assert pcp.key_lead(pa[:, :1], pb[:, :1], 0) is None
    words = pcp.lead_words([0, 9, 31], 0, lead, pcp.tile_name)
    want = "The key puts 一萬 2.0 points ahead of its second choice, 一筒 "
    assert words == want + "(95 % range +1.4 to +2.6): clear."
    # A lead whose 95 % range reaches 0 is too close to call; no lead gives no sentence.
    close = pcp.lead_words([0, 9, 31], 0, (1, 2.0, 1.7), pcp.tile_name)
    assert close == want + "(95 % range -1.3 to +5.3): too close to call."
    assert pcp.signed(-0.04) == "+0.0" and pcp.signed(2.25) == "+2.2"
    assert pcp.lead_words([0, 9, 31], 0, None, pcp.tile_name) == ""
    # The puzzle's data carries the sentence, and the plain list ends the verdict with it.
    pz = {**_puzzle(), "lead": (1, 10.0, 1.5)}
    said = (
        "The key puts 一萬 10.0 points ahead of its second choice, 一筒 "
        "(95 % range +7.1 to +12.9): clear."
    )
    assert pcp.puzzle_data(1, pz, LINES, "blunder", pcp.tile_name)["lead"] == said
    assert pcp.puzzle_data(1, _puzzle(), LINES, "blunder", pcp.tile_name)["lead"] == ""
    card = pcp.puzzle_html(1, pz, LINES, "blunder", pcp.tile_html, pcp.tile_name)
    assert said + "</p>" in card


def test_the_table_shows_the_spread_and_one_hands_swing() -> None:
    values = {"key": np.array([10.0, 0.0]), "today": np.array([3.0, 4.0])}
    best = {"key": 0, "today": 1}
    spread = {"key": np.array([1.26, 2.0])}
    swing = np.array([95.4, 80.6])
    t = pcp.grades_table([0, 9], values, best, LINES, "blunder", pcp.tile_html, spread, swing)
    # The key's figures carry their spread; today's review has none here, so none is shown.
    assert "best · EV 10.0 ±1.3</small>" in t and "blunder · EV 0.0 ±2.0</small>" in t
    assert "best · EV 4.0</small>" in t
    assert "<th>One hand's swing<br><small>points, either side</small></th>" in t
    assert "<td class='sw'>95</td>" in t and "<td class='sw'>81</td>" in t
    # Without them the table is as before: no ± and no last column.
    plain = pcp.grades_table([0, 9], values, best, LINES, "blunder", pcp.tile_html)
    assert "±" not in plain and "swing" not in plain and "?" not in plain
    # A move too close to its column's best to call: its grade and the best move's end in a ?.
    close = {"key": np.array([False, True]), "today": np.array([False, False])}
    t = pcp.grades_table([0, 9], values, best, LINES, "blunder", pcp.tile_html, close=close)
    assert '<span class="gw best unsure">★ 最佳?</span>' in t
    assert '<span class="gw blunder unsure">大錯?</span>' in t
    assert '<span class="gw best">★ 最佳</span>' in t and t.count("unsure") == 2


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
    # No spread or swing was measured for this puzzle: the page gets none, not a zero.
    assert key["spread"] is None and d["swing"] is None and key["close"] is None
    pz["spread"] = {"key": np.array([1.234, np.nan, 2.0])}
    pz["close"] = {"key": np.array([False, True, False])}
    pz["swing"] = np.array([95.44, 80.0, 71.26])
    d = pcp.puzzle_data(2, pz, LINES, "blunder", pcp.tile_name)
    assert json.loads(json.dumps(d)) == d
    # Unrounded, so a page's one decimal is the plain list's; the swing in whole points.
    assert d["methods"][0]["spread"] == [1.234, None, 2.0] and d["methods"][1]["spread"] is None
    assert d["methods"][0]["close"] == [False, True, False] and d["methods"][1]["close"] is None
    assert d["swing"] == [95, 80, 71]
    page = pcp.page_html([pz], LINES, "blunder", pcp.tile_html, pcp.tile_name)
    assert "EV 10.0 ±1.2" in page and "± after a figure is its 95 % range" in page
    assert '<span class="gw best unsure">★ 最佳?</span>' in page
    assert "One hand's own result swings far more" in page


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
    assert "<th>Old answer key<br><small>PC, offline</small>" in page
    # Plain names and words only: where a grader runs, no task numbers.
    assert "<th>Today&#x27;s review<br><small>phone, seconds</small>" in page
    for word in ("Expensive", "Quick", "expensive", "Task 5", "the network"):
        assert word not in page, word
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
