"""`experiments/evkey_plan_checks.py`: the natural plan, the guard's calibration on the half that
did not choose, open moves, the placebo, the cut-list check and the plain counts."""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


epk = _load("evkey_plan_key")
chk = _load("evkey_plan_checks")


def half(plain: list, then: list, layout: list | None = None) -> dict[str, Any]:
    n = len(plain)
    return {
        "layout": np.array(range(n) if layout is None else layout, int),
        "plain": np.array(plain, float),
        "then": np.array(then, float),
    }


def test_the_natural_plan_is_the_best_discard_now_not_the_moves_own() -> None:
    # Discards 0, 1, 2 score 30, 20, 10 with the old player; the plans are tiles 2, 0, 1.
    h = half([[30, 20, 10]] * 2, [[[0] * 3] * 3] * 2)
    assert chk.natural_plans(h, [0, 1, 2], [2, 0, 1]).tolist() == [2, 1, 1]
    # A cut list without tile 0: the best discard that was played as a plan.
    assert chk.natural_plans(h, [0, 1, 2], [2, 1]).tolist() == [1, 0, 1]
    # A kong of the seat's own turn takes the best discard that is not its tile; a win, a pass
    # and a claim have no natural plan.
    k = half([[30, 20, 5, 5]] * 2, [[[0] * 2] * 4] * 2)
    assert chk.natural_plans(k, [0, 1, 35, 69 + 1], [0, 1]).tolist() == [1, 0, 1, 0]
    c = half([[30, 20, 10]] * 2, [[[0] * 2] * 3] * 2)
    assert chk.natural_plans(c, [103, 105, 34], [0, 1]).tolist() == [-1, -1, -1]


def test_the_natural_plan_can_have_a_guard_of_its_own() -> None:
    # Move 1's two plans both show the edge +4, -2, +4, -2 (mean 1, standard error 1.73); plan 0
    # throws the best discard now (tile 0), plan 1 the move's own tile again.
    h = half([[30, 10]] * 4, [[[30, 30], [14, 14]], [[30, 30], [8, 8]]] * 2)
    assert chk.natural_plans(h, [0, 1], [0, 1]).tolist() == [1, 0]
    assert chk.natural_guards(h, [0, 1], [0, 1], 3.0, 0.0).tolist() == [[3.0, 0.0], [0.0, 3.0]]
    pos = {"id": 7, "moves": [0, 1], "plans": [0, 1], "halves": [h, h]}
    assert chk.chosen([pos], 3.0)[(7, 0)].tolist() == [-1, -1]
    assert chk.chosen([pos], 3.0, 0.0)[(7, 0)].tolist() == [-1, 0]
    assert chk.chosen([pos], 3.0, 1.0)[(7, 0)].tolist() == [-1, -1]
    # The natural plan alone: no other plan may pass.
    assert chk.chosen([pos], float("inf"), 0.0)[(7, 1)].tolist() == [-1, 0]
    # Another plan with a clear edge still wins over the natural one's small edge.
    clear = half([[30, 10]] * 4, [[[30, 30], [14, 30]], [[30, 30], [8, 30]]] * 2)
    pos = {"id": 7, "moves": [0, 1], "plans": [0, 1], "halves": [clear, clear]}
    assert chk.chosen([pos], 3.0, 0.0)[(7, 1)].tolist() == [-1, 1]


def test_the_natural_plan_is_named_on_the_half_that_chooses() -> None:
    # Half 0 ranks tile 0 first, half 1 tile 1; each half names its own natural plan.
    # (the edge is +4, -2, +4, -2 again: enough for a natural plan at guard 0, not for another)
    first = half([[30, 10]] * 4, [[[30, 34], [10, 10]], [[30, 28], [10, 10]]] * 2)
    second = half([[10, 30]] * 4, [[[10, 10], [34, 30]], [[10, 10], [28, 30]]] * 2)
    pos = {"id": 7, "halves": [first, second], "moves": [0, 1], "plans": [0, 1]}
    picks = chk.chosen([pos], 3.0, 0.0)
    assert picks[(7, 0)].tolist() == [1, -1]  # half 0: move 0, then tile 1
    assert picks[(7, 1)].tolist() == [-1, 0]  # half 1: move 1, then tile 0
    # A row for each natural plan with a spread: its gain on its half, on the other, the position.
    rows = chk.plan_rows([pos], natural=True)
    assert rows[:, 1:].tolist() == [[1.0, 0.0, 7.0], [1.0, 0.0, 7.0]]


def test_a_chosen_plan_is_graded_on_the_half_that_did_not_choose() -> None:
    lucky = half([[30, 10]] * 4, [[[30], [20]]] * 4)
    flat = half([[30, 10]] * 4, [[[30], [10]]] * 4)
    pos = {"id": 7, "moves": [0, 1], "plans": [5], "halves": [lucky, flat]}
    picks = chk.chosen([pos], 0.5)
    assert picks[(7, 0)].tolist() == [-1, 0] and picks[(7, 1)].tolist() == [-1, -1]
    assert chk.captured([pos], picks) == [0.0]  # half 0's pick gains nothing on half 1


def test_the_strictest_guard_that_loses_nothing_is_named() -> None:
    # Move 0's plan is real (+9, +11, +9, +11 on both halves). Move 1's plan has a small edge on
    # half 0 (+4, -2, +4, -2: z 0.58) and loses on half 1 (-8, -4, -8, -4).
    a = half([[10, 10]] * 4, [[[19], [14]], [[21], [8]]] * 2)
    b = half([[10, 10]] * 4, [[[19], [2]], [[21], [6]]] * 2)
    pos = {"id": 7, "moves": [0, 1], "plans": [5], "halves": [a, b]}
    rows, best, sound = chk.strictest([pos], (0.5, 1.0, 2.0))
    assert [r[1] for r in rows] == [3, 2, 2]  # plans chosen
    assert [r[2] for r in rows] == [14.0, 20.0, 20.0]  # what they gain on the other half
    assert rows[0][3:5] == (20.0, -6.0)  # the loose guard's gains and losses
    assert rows[0][5] == 6.0 and abs(rows[0][6] - 1.1547) < 1e-3  # under the best, and its error
    assert best == 1.0 and sound == 2.0


def test_moves_on_the_same_walls_are_one_piece_of_evidence() -> None:
    # Two moves with the same plan results on the same layouts: the error of their sum doubles;
    # it does not grow by the root of two, as two separate samples' would.
    b = half([[10, 10]] * 4, [[[2], [2]], [[6], [6]]] * 2)
    pos = {"id": 7, "moves": [0, 1], "plans": [5], "halves": [b, b]}
    none = {(7, 0): np.array([-1, -1]), (7, 1): np.array([-1, -1])}
    both = {(7, 0): np.array([0, 0]), (7, 1): np.array([-1, -1])}
    less, se = chk.shortfall([pos], both, none)
    assert less == 12.0
    assert abs(se - 2 * 1.1547) < 1e-3


def test_a_band_of_z_counts_a_position_once_in_its_error() -> None:
    # Four rows of one band: the gains on the other half are 1, 1 (position 7) and 3, 3
    # (position 8). Two positions, not four rows, carry the error.
    rows = np.array([[0.7, 5, 1, 7], [0.8, 5, 1, 7], [0.6, 5, 3, 8], [0.9, 5, 3, 8]], float)
    ((lo, hi, n, here, there, se),) = chk.by_z(rows)
    assert (lo, hi, n, here, there) == (0.5, 1.0, 4, 5.0, 2.0)
    assert abs(se - 8**0.5 / 4) < 1e-9  # four separate rows would give 0.58
    assert chk.by_z(rows[:2])[0][5] != chk.by_z(rows[:2])[0][5]  # one position: no error known


def test_an_open_move_is_real_on_all_layouts_but_not_chosen_on_both_halves() -> None:
    # Move 0: the plan is clear on half 0 (+9, +11, ...) and unsure on half 1 (+14, -6, ...):
    # +7 with z 2.4 on all eight layouts, chosen on one half at guard 1.5. Move 1: clear on both
    # halves. Move 2: nothing.
    a = half([[10, 10, 10]] * 4, [[[19], [19], [10]], [[21], [21], [10]]] * 2)
    b = half([[10, 10, 10]] * 4, [[[24], [19], [10]], [[4], [21], [10]]] * 2)
    pos = {"id": 7, "moves": [0, 1, 2], "plans": [5], "halves": [a, b]}
    found, moves, settled = chk.open_moves([pos], 1.5, 2.0, 5.0)
    assert (moves, settled) == (3, 1)
    assert [(r["move"], r["plan"], r["chosen_on"], r["plays"]) for r in found] == [(0, 5, 1, 8)]
    assert found[0]["gain"] == 7.0 and abs(found[0]["z"] - 2.40) < 0.01
    # A stricter test of "real", or a plan that must gain more, leaves nothing open.
    assert chk.open_moves([pos], 1.5, 3.0, 5.0)[0] == []
    assert chk.open_moves([pos], 1.5, 2.0, 8.0)[0] == []
    # At a guard both halves pass, the move is settled.
    assert chk.open_moves([pos], 0.5, 2.0, 5.0)[1:] == (3, 2)
    # Two more plays of move 0 alone (layouts 0 and 1 of half 0, the same gains): its own
    # plays count them, so a move that has had its extra sets shows.
    a["more"] = {
        0: {
            "layout": np.array([0, 1]),
            "plain": np.array([10.0, 10.0]),
            "then": np.array([[19.0], [21.0]]),
        }
    }
    again = chk.open_moves([pos], 1.5, 2.0, 5.0)[0]
    assert [(r["move"], r["plays"], r["gain"]) for r in again] == [(0, 10, 7.0)]


def test_the_placebo_keeps_every_edges_size_and_flips_a_play_as_one() -> None:
    h = half([[10, 20]] * 6, [[[13, 8], [20, 25]]] * 6)
    fake = chk.flipped(h, np.random.default_rng(3))
    assert fake["plain"] is h["plain"] and fake["layout"] is h["layout"]
    d = fake["then"] - h["plain"][:, :, None]
    assert np.array_equal(np.abs(d), np.abs(h["then"] - h["plain"][:, :, None]))
    # One sign for a play and move: its plans flip together. (Both signs come up in six plays.)
    assert set(map(tuple, d[:, 0, :].tolist())) == {(3.0, -2.0), (-3.0, 2.0)}


def test_the_placebo_moves_nothing_when_no_plan_passes() -> None:
    h = half([[30, 10]] * 4, [[[30], [14]], [[30], [8]]] * 2)
    pos = {"id": 7, "moves": [1, 2], "legal": [1, 2], "plans": [1], "halves": [h, h]}
    old = {7: {"legal": [1, 2], "model_logp": [0.0, -1.0], "win_legal": False}}
    share, _, raw, gaps = chk.placebo([pos], old, 50.0, 5, np.random.default_rng(1))
    assert (share, raw) == (0.0, 0.0)
    assert gaps == 400.0  # move 2 is 20 points under the first choice on both halves


def test_only_fully_played_positions_without_a_win_are_scored() -> None:
    pos = {"id": 7, "moves": [1, 2], "legal": [1, 2], "plans": [1]}
    old = {7: {"legal": [1, 2], "win_legal": False}}
    assert chk.scored({7: pos}, old) == [pos]
    assert chk.scored({7: dict(pos, moves=[1])}, old) == []
    assert chk.scored({7: pos}, {7: {"legal": [1, 2], "win_legal": True}}) == []
    assert chk.scored({7: dict(pos, plans=[])}, old) == []
    assert chk.scored({7: pos}, {}) == []


def test_the_cut_list_check_counts_the_plans_outside_it() -> None:
    # Plans 1, 2 and 5; plan 5 lifts move 2 by 10 on every layout. A cut list without it loses
    # those 10 points.
    h = half([[30, 10]] * 4, [[[30, 30, 30], [10, 10, 20]]] * 4)
    pos = {"id": 7, "moves": [1, 2], "legal": [1, 2], "plans": [1, 2, 5], "halves": [h, h]}
    assert chk.cut_check([pos], {"7": [1, 2]}, 1.5) == [(7, 0, 2, -10.0, 2)]
    assert chk.cut_check([pos], {"7": [2, 5]}, 1.5) == [(7, 2, 0, 0.0, 1)]
    assert chk.cut_check([pos], {}, 1.5) == []  # no cut list: every plan is played anyway


def test_the_cut_list_keeps_a_share_of_what_moved() -> None:
    # Move 2 is 20 under the first choice on both halves; plan 5 brings it to 10 under. With every
    # plan the gap moves by 10 on each half (10 x 10 of 20 x 20); a cut list without plan 5 moves
    # nothing.
    h = half([[30, 10]] * 4, [[[30, 30, 30], [10, 10, 20]]] * 4)
    pos = {"id": 7, "moves": [1, 2], "legal": [1, 2], "plans": [1, 2, 5], "halves": [h, h]}
    old = {7: {"legal": [1, 2], "model_logp": [0.0, -1.0], "win_legal": False}}
    assert chk.cut_moved([pos], old, {"7": [1, 2]}, 1.5) == [100.0, 0.0, 400.0]
    assert chk.cut_moved([pos], old, {"7": [2, 5]}, 1.5) == [100.0, 100.0, 400.0]
    assert chk.cut_moved([pos], old, {}, 1.5) == [0.0, 0.0, 0.0]
    assert chk.cut_moved([pos], {}, {"7": [1, 2]}, 1.5) == [0.0, 0.0, 0.0]  # not a scored one


def plan_file(pid: int, plans: list[int], gain: float, layouts: int = 4) -> dict[str, Any]:
    """Moves 1 and 2; the old player scores 30 and 10; plan `1` lifts move 2 by `gain`."""
    then = [[[30.0] * len(plans), [10.0 + (gain if x == 1 else 0.0) for x in plans]]] * layouts
    one = {"layouts": list(range(layouts)), "plain": [[30.0, 10.0]] * layouts, "then": then}
    return {
        "id": pid,
        "key": "plan",
        "discards": 20,
        "legal": [1, 2],
        "moves": [1, 2],
        "plans": plans,
        "halves": [one, one],
    }


def varied_file(pid: int) -> dict[str, Any]:
    """Moves 1 and 2, plans 1, 2 and 5. "Then tile 1" lifts move 2 by 9 or 11 on every layout of
    both halves; "then tile 5" moves move 1 by +14 or -6 on half 0 and by nothing on half 1."""
    plain = [[30.0, 10.0]] * 4
    a = [[[30.0, 30.0, 44.0], [19.0, 10.0, 10.0]], [[30.0, 30.0, 24.0], [21.0, 10.0, 10.0]]] * 2
    b = [[[30.0, 30.0, 30.0], [19.0, 10.0, 10.0]], [[30.0, 30.0, 30.0], [21.0, 10.0, 10.0]]] * 2
    return {
        "id": pid,
        "key": "plan",
        "discards": 20,
        "legal": [1, 2],
        "moves": [1, 2],
        "plans": [1, 2, 5],
        "halves": [
            {"layouts": [0, 1, 2, 3], "plain": plain, "then": a},
            {"layouts": [0, 1, 2, 3], "plain": plain, "then": b},
        ],
    }


def write(folder: Path, v: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"pos-{v['id']:05d}.json").write_text(json.dumps(v), encoding="utf-8")


def old_file(pid: int) -> dict[str, Any]:
    one = {"points": [[30.0, 10.0]] * 2}
    return {"id": pid, "legal": [1, 2], "model_logp": [0.0, -1.0], "halves": [one, one]}


def test_the_plain_counts_of_what_the_key_changed(tmp_path: Path, capsys: Any) -> None:
    write(tmp_path / "p", plan_file(7, [1, 2], 30.0))  # move 2: 10 -> 40, past move 1's 30
    write(tmp_path / "p", plan_file(8, [1, 2], 4.0))  # move 2: 10 -> 14
    for i in (7, 8):
        write(tmp_path / "old", old_file(i))
    made = tmp_path / "out"
    assert epk.main([f"plan={tmp_path / 'p'}", f"key={tmp_path / 'old'}", f"out={made}"]) == 0
    rows = chk.changes(str(made))
    got = [(r["id"], r["largest"], r["move"], r["best_was"], r["best_new"]) for r in rows]
    assert got == [(7, 30.0, 2, 0, 1), (8, 4.0, 2, 0, 0)]
    assert [(r["both"], r["used"]) for r in rows] == [(1, 2), (1, 2)]
    # Position 7 is one of one in its part, position 8 one of two: weights 1 and 2.
    parts = {
        "stages": {
            "early": {"ids": [7, 8, 9], "take_all": [7]},
            "mid": {"ids": [], "take_all": []},
            "late": {"ids": [], "take_all": []},
        }
    }
    assert chk.part_weights(parts, {7, 8}) == {7: 1.0, 8: 2.0}
    (tmp_path / "parts.json").write_text(json.dumps(parts), encoding="utf-8")
    capsys.readouterr()
    args = ["cmd=changes", f"made={made}", f"parts={tmp_path / 'parts.json'}", "top=1"]
    assert chk.main(args) == 0
    text = capsys.readouterr().out
    assert "2 scored positions on the new key" in text
    assert "some move's value changed by 3+ points: 2" in text
    assert "some move's value changed by 5+ points: 1" in text
    assert "the best move changed: 1" in text
    assert "weighted by parts: 5+ points in 33.3% of positions" in text
    assert "3m  +30.0; best move 2m -> 3m; first choice 2m +0.0" in text
    assert "position    8" not in text  # top=1


def test_the_checks_print_from_plan_runs(tmp_path: Path, capsys: Any) -> None:
    for i in (7, 8):
        write(tmp_path / "p", varied_file(i))
        write(tmp_path / "old", old_file(i))
    plan, key = f"plan={tmp_path / 'p'}", f"key={tmp_path / 'old'}"

    assert chk.main(["cmd=guard", plan]) == 0
    text = capsys.readouterr().out
    # A position: move 2's plan on both halves, and move 1's weak one on half 0 (z 0.69).
    assert "2 positions, 6 best plans (a move, a half)" in text
    assert "z   0.5 to 1.0 :    2; gain on the half  +4.00; on the other  +0.00 (se 0.00)" in text
    assert "guard 0.5:    6 chosen; sum    +40.0" in text
    assert "guard 1.0:    4 chosen; sum    +40.0" in text
    assert "the strictest guard within one standard error: 4.0" in text

    assert chk.main(["cmd=natural", plan, "ids=7"]) == 0
    text = capsys.readouterr().out
    assert "1 positions, 2 natural plans (a move, a half)" in text
    assert "guard 0.0:    2 chosen; sum on the other half    +20.0" in text

    assert chk.main(["cmd=open", plan]) == 0
    assert "open (a plan with z >= 2.0 and gain >= 5.0" in capsys.readouterr().out
    assert chk.main(["cmd=open", plan, "z=0.5", "gain=1", "skip=8"]) == 0
    text = capsys.readouterr().out
    assert "position    7     2m then  6m:  +2.0" in text
    assert text.rstrip().endswith("positions: 7")

    assert chk.main(["cmd=placebo", plan, key, "guards=2", "runs=3"]) == 0
    text = capsys.readouterr().out
    assert "2 positions, 2 moves beside the first choice, 3 runs" in text
    assert "guard 2.0: share moved with no real gain" in text

    assert chk.main(["cmd=cut", plan, key, "top=1"]) == 0
    text = capsys.readouterr().out
    assert "chosen plans inside the cut list 4, outside 0" in text
    assert "with only the cut list (100% of it kept)" in text


def test_a_call_without_its_folders_prints_the_usage(capsys: Any) -> None:
    assert chk.main([]) == 2
    assert chk.main(["cmd=placebo", "plan=x"]) == 2
    assert chk.main(["cmd=changes"]) == 2
    assert "cmd=guard plan=" in capsys.readouterr().out


def test_a_moves_extra_rows_go_through_the_checks() -> None:
    # One move, two plans, two layouts a half; the move has one more play of layout 1 on half 0.
    def one(extra: bool) -> dict[str, Any]:
        h = half([[10]] * 2, [[[14, 11]], [[12, 11]]])
        if extra:
            h["more"] = {
                0: {
                    "layout": np.array([1]),
                    "plain": np.array([10.0]),
                    "then": np.array([[18.0, 11.0]]),
                }
            }
        return h

    pos = {"id": 7, "moves": [0], "plans": [3, 4], "halves": [one(True), one(False)]}
    # Per layout, the picked plan's gain: layout 1 of half 0 is (2 + 8) / 2.
    assert chk.per_layout(pos["halves"][0], np.array([0])).tolist() == [4.0, 5.0]
    assert chk.per_layout(pos["halves"][1], np.array([0])).tolist() == [4.0, 2.0]
    # Both halves as one: the extra row keeps its move and its layout (half 0's numbers first).
    both = chk.whole(pos)
    assert both["layout"].tolist() == [0, 1, 2, 3]
    assert both["more"][0]["layout"].tolist() == [1]
    assert epk.gains(both)[0][0].tolist() == [(4 + 5 + 4 + 2) / 4, 1.0]
    # Cut to one plan: the extra rows lose the other plan's column too.
    less = chk.cut_to(pos, [4])
    assert less["plans"] == [4]
    assert less["halves"][0]["more"][0]["then"].tolist() == [[11.0]]
    assert epk.gains(less["halves"][0])[0].tolist() == [[1.0]]
