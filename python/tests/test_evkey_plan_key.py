"""`experiments/evkey_plan_key.py`: a plan is chosen on the other half, the guard, layouts played
twice, several folders, and the files the scorer reads."""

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
score = _load("evkey_score")


def half(plain: list, then: list, layout: list | None = None) -> dict[str, Any]:
    n = len(plain)
    return {
        "layout": np.array(range(n) if layout is None else layout, int),
        "plain": np.array(plain, float),
        "then": np.array(then, float),
    }


def test_the_plan_for_a_half_is_chosen_on_the_other() -> None:
    # Two moves, one plan. On half 0 the plan lifts move 1 by 10 on every layout; on half 1 it
    # does nothing. So half 0's luck must show in neither half's value of move 1.
    lucky = half([[30, 10]] * 4, [[[30], [20]]] * 4)
    flat = half([[30, 10]] * 4, [[[30], [10]]] * 4)
    pos = {"halves": [lucky, flat]}
    points, picks = epk.values(pos, 0.5)
    assert picks[0].tolist() == [-1, -1]  # half 0's values: chosen on half 1, which saw no gain
    assert picks[1].tolist() == [-1, 0]  # half 1's values: the plan half 0 liked
    assert points[0].mean(0).tolist() == [30, 10]
    assert points[1].mean(0).tolist() == [30, 10]  # the plan's own result on half 1


def test_the_guard_asks_for_more_than_a_small_edge() -> None:
    # The plan's edge on move 0: +4, -2, +4, -2 (mean 1, standard error 1.73).
    h = half([[10]] * 4, [[[14]], [[8]], [[14]], [[8]]])
    assert epk.choose(h, 0.5).tolist() == [0]
    assert epk.choose(h, 1.0).tolist() == [-1]
    worse = half([[10]] * 4, [[[9]], [[9]], [[9]], [[9]]])
    assert epk.choose(worse, 0.0).tolist() == [-1]


def test_a_guard_for_each_plan() -> None:
    # Two plans with the same edge on move 0 (mean 1, standard error 1.73): only the one whose
    # own guard is low is chosen.
    h = half([[10]] * 4, [[[14, 14]], [[8, 8]], [[14, 14]], [[8, 8]]])
    assert epk.choose(h, np.array([[3.0, 0.5]])).tolist() == [1]
    assert epk.choose(h, np.array([[3.0, 3.0]])).tolist() == [-1]
    # No guard at all still wants a gain, and an endless one lets nothing pass.
    flat = half([[10]] * 4, [[[10]]] * 4)
    assert epk.choose(flat, 0.0).tolist() == [-1]
    assert epk.choose(h, float("inf")).tolist() == [-1]


def test_the_default_guard_is_the_one_the_whole_key_set() -> None:
    # The whole key set the guard at 2 standard errors (the study note, section 13). The
    # converter and its checks take it when `guard=` is left out.
    assert epk.GUARD == 2.0
    # An edge of 1.73 standard errors (+6, 0, +6, 0: mean 3, standard error 1.73) passed the
    # first guard of 1.5 and does not pass the key's.
    h = half([[10]] * 4, [[[16]], [[10]], [[16]], [[10]]])
    assert epk.choose(h, 1.5).tolist() == [0]
    assert epk.choose(h, epk.GUARD).tolist() == [-1]


def test_the_best_of_several_plans_is_taken() -> None:
    h = half([[10]] * 2, [[[12, 15, 9]], [[12, 15, 9]]])
    assert epk.choose(h, 0.5).tolist() == [1]


def test_a_layout_played_twice_counts_once() -> None:
    # Layout 0 twice (+6, +2: its mean +4) and layout 1 twice (0, 0): mean 2, se 2 from two
    # layouts, not the smaller figure four separate plays would give.
    h = half([[10]] * 4, [[[16]], [[12]], [[10]], [[10]]], layout=[0, 0, 1, 1])
    mean, se = epk.gains(h)
    assert mean[0, 0] == 2.0
    assert abs(se[0, 0] - 2.0) < 1e-9
    assert epk.choose(h, 1.5).tolist() == [-1]
    assert epk.choose(h, 0.5).tolist() == [0]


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


def write(folder: Path, v: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"pos-{v['id']:05d}.json").write_text(json.dumps(v), encoding="utf-8")


def test_the_scorer_reads_the_new_key(tmp_path: Path, capsys: Any) -> None:
    write(tmp_path / "p", plan_file(7, [1, 2], 10.0))
    write(tmp_path / "old", {"id": 7, "legal": [1, 2], "model_logp": [0.0, -1.0]})
    args = [
        f"plan={tmp_path / 'p'}",
        f"key={tmp_path / 'old'}",
        f"out={tmp_path / 'out'}",
        "show=7",
    ]
    assert epk.main(args) == 0
    text = capsys.readouterr().out
    # The old gap of move 2 is -20 on both halves, the new one -10: 10 * 10 over 20 * 20.
    assert "share of the old gaps that moved: 0.250" in text
    assert "next discard by plan: 2m / 2m" in text
    new = score.load_key([str(tmp_path / "out" / "plan")])[7]
    was = score.load_key([str(tmp_path / "out" / "plain")])[7]
    assert new["a"].tolist() == [-10.0] and new["b"].tolist() == [-10.0]
    assert was["a"].tolist() == [-20.0] and was["b"].tolist() == [-20.0]
    made = json.loads((tmp_path / "out" / "plan" / "pos-00007.json").read_text(encoding="utf-8"))
    assert made["picks"] == [[None, 1], [None, 1]]


def test_folders_add_rows_and_share_plans(tmp_path: Path) -> None:
    write(tmp_path / "s1", plan_file(7, [1, 2], 10.0))
    write(tmp_path / "s2", plan_file(7, [2, 1], 10.0, layouts=2))
    write(tmp_path / "s3", plan_file(7, [1], 10.0, layouts=2))
    pos = epk.load_plan([str(tmp_path / n) for n in ("s1", "s2", "s3")])[7]
    assert pos["plans"] == [1]
    assert pos["halves"][0]["plain"].shape == (8, 2)
    assert pos["halves"][0]["then"].shape == (8, 2, 1)
    assert pos["halves"][0]["then"][:, 1, 0].tolist() == [20.0] * 8
    assert pos["halves"][0]["layout"].tolist() == [0, 1, 2, 3, 0, 1, 0, 1]


def test_a_part_run_is_left_out(tmp_path: Path, capsys: Any) -> None:
    v = plan_file(7, [1, 2], 10.0)
    v["legal"] = [1, 2, 3]
    write(tmp_path / "p", v)
    write(tmp_path / "old", {"id": 7, "legal": [1, 2, 3], "model_logp": [0.0, -1.0, -2.0]})
    args = [f"plan={tmp_path / 'p'}", f"key={tmp_path / 'old'}", f"out={tmp_path / 'out'}"]
    assert epk.main(args) == 0
    assert "left out" in capsys.readouterr().out
    assert not (tmp_path / "out" / "plan" / "pos-00007.json").exists()


def test_move_names() -> None:
    names = {
        0: "1m",
        17: "9p",
        26: "9s",
        27: "E",
        33: "R",
        103: "pass",
        105: "pung",
        107: "chow from 1m",
    }
    for code, name in names.items():
        assert epk.move_name(code) == name


def test_plan_sets_keep_the_best_discards(tmp_path: Path, capsys: Any) -> None:
    def key(pid: int, legal: list[int], means: list[float]) -> dict[str, Any]:
        one = {"points": [means, means]}
        return {"id": pid, "legal": legal, "model_logp": [0.0] * len(legal), "halves": [one, one]}

    write(tmp_path / "k", key(3, [1, 5, 9, 20, 105], [10.0, 40.0, 30.0, 20.0, 99.0]))
    write(tmp_path / "k", key(4, [103, 105], [1.0, 2.0]))  # a claim: every tile kind held
    write(tmp_path / "k", key(5, [1, 5], [1.0, 2.0]))  # no more discards than the cut
    out = tmp_path / "sets.json"
    assert epk.main([f"sets={out}", f"key={tmp_path / 'k'}", "top=2"]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == {"3": [5, 9]}
    assert "1 positions" in capsys.readouterr().out


def test_a_second_step_is_chosen_the_same_way(tmp_path: Path, capsys: Any) -> None:
    # Plan `1` lifts move 2 from 10 to 20 on both halves; the chain run then finds that a second
    # step `2` after it lifts it to 26, and that nothing helps move 1.
    write(tmp_path / "p", plan_file(7, [1, 2], 10.0))
    write(tmp_path / "old", {"id": 7, "legal": [1, 2], "model_logp": [0.0, -1.0]})
    common = [f"plan={tmp_path / 'p'}", f"key={tmp_path / 'old'}"]
    assert epk.main([*common, f"chains={tmp_path / 'c.json'}"]) == 0
    chains = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert chains == {"7": {"1": [[None]], "2": [[1]]}}
    rows = [[[[30.0, 30.0, 29.0]], [[20.0, 20.0, 26.0]]]] * 4
    one = {"layouts": [0, 1, 2, 3], "chain": rows}
    made = {
        "id": 7,
        "key": "chain",
        "plans": [1, 2],
        "chain": [{"move": 1, "plans": [[None]]}, {"move": 2, "plans": [[1]]}],
        "halves": [one, one],
    }
    write(tmp_path / "c", made)
    capsys.readouterr()
    assert epk.main([*common, f"out={tmp_path / 'out'}", f"chain={tmp_path / 'c'}", "show=7"]) == 0
    text = capsys.readouterr().out
    assert "does not repeat" not in text
    # The first step moved the gap from -20 to -10 (0.250), the second from -10 to -4: 36 / 400.
    assert "share of the old gaps that moved: 0.250" in text
    assert "share of the old gaps that moved: 0.090" in text
    two = score.load_key([str(tmp_path / "out" / "plan2")])[7]
    assert two["a"].tolist() == [-4.0] and two["b"].tolist() == [-4.0]
    kept = json.loads((tmp_path / "out" / "plan2" / "pos-00007.json").read_text(encoding="utf-8"))
    assert kept["picks2"] == [[None, 2], [None, 2]]


def test_a_chain_run_on_other_walls_is_reported(tmp_path: Path, capsys: Any) -> None:
    write(tmp_path / "p", plan_file(7, [1, 2], 10.0))
    write(tmp_path / "old", {"id": 7, "legal": [1, 2], "model_logp": [0.0, -1.0]})
    rows = [[[[31.0, 30.0, 29.0]], [[20.0, 20.0, 26.0]]]] * 4  # move 1 as it is: 31, not 30
    one = {"layouts": [0, 1, 2, 3], "chain": rows}
    made = {
        "id": 7,
        "key": "chain",
        "plans": [1, 2],
        "chain": [{"move": 1, "plans": [[None]]}, {"move": 2, "plans": [[1]]}],
        "halves": [one, one],
    }
    write(tmp_path / "c", made)
    args = [f"plan={tmp_path / 'p'}", f"key={tmp_path / 'old'}", f"out={tmp_path / 'out'}"]
    assert epk.main([*args, f"chain={tmp_path / 'c'}"]) == 0
    assert "does not repeat the first run's points at: [7]" in capsys.readouterr().out


def test_the_new_files_carry_the_pc_time(tmp_path: Path) -> None:
    v = plan_file(7, [1, 2], 10.0)
    v["seconds"], v["threads"] = {"setup": 1.0, "play": 2.0}, 3
    write(tmp_path / "p", v)
    was = {
        "id": 7,
        "legal": [1, 2],
        "model_logp": [0.0, -1.0],
        "seconds": {"walk": 100, "play": 10},
    }
    write(tmp_path / "old", was)
    args = [f"plan={tmp_path / 'p'}", f"key={tmp_path / 'old'}", f"out={tmp_path / 'out'}"]
    assert epk.main(args) == 0
    for name, play in (("plan", 16.0), ("plain", 10.0)):
        made = json.loads((tmp_path / "out" / name / "pos-00007.json").read_text(encoding="utf-8"))
        assert made["seconds"] == {"walk": 100.0, "play": play}


def test_a_moves_own_rows_count_for_that_move_alone() -> None:
    # Two layouts, two moves, one plan: it adds 4 and 0 to move 0, and 2 and 2 to move 1.
    h = half([[10, 10]] * 2, [[[14], [12]], [[10], [12]]])
    assert epk.gains(h)[0][:, 0].tolist() == [2.0, 2.0]
    # Move 0 is played again, once on layout 0 and twice on layout 1, and the plan adds 4 each
    # time: its layouts now show (4 + 4) / 2 and (0 + 4 + 4) / 3. A row of a layout the full run
    # never played (9) is left out, and move 1 is as it was.
    h["more"] = {
        0: {
            "layout": np.array([0, 1, 1, 9]),
            "plain": np.array([10.0, 10.0, 10.0, 10.0]),
            "then": np.array([[14.0], [14.0], [14.0], [99.0]]),
        }
    }
    mean, se = epk.gains(h)
    assert abs(mean[0, 0] - (4 + 8 / 3) / 2) < 1e-12
    assert abs(se[0, 0] - (4 - 8 / 3) / 2) < 1e-12
    assert mean[1, 0] == 2.0 and se[1, 0] == 0.0
    layouts, _, plain, n = epk.by_layout(h)
    assert layouts.tolist() == [0, 1]
    assert n.tolist() == [[2.0, 1.0], [3.0, 1.0]]
    assert plain.tolist() == [[20.0, 10.0], [30.0, 10.0]]


def test_the_keys_own_play_out_is_one_more_set() -> None:
    # Layout 0 is played twice by the plan run, layout 1 once; the key's own file has one play of
    # each. Move 0 keeps the old player; move 1 takes the plan on half 0 only.
    h = half(
        [[10, 20], [14, 20], [30, 40]], [[[0], [26]], [[0], [22]], [[0], [44]]], layout=[0, 0, 1]
    )
    pos = {"halves": [h, h]}
    picks = [np.array([-1, 0]), np.array([-1, -1])]
    old = [np.array([[18.0, 26.0], [60.0, 10.0]])] * 2
    (layouts, first), (_, second) = epk.layout_values(pos, picks, old)
    assert layouts.tolist() == [0, 1]
    # move 0: (10 + 14 + 18) / 3 and (30 + 60) / 2
    assert first[:, 0].tolist() == [14.0, 45.0]
    # move 1 without the plan: (20 + 20 + 26) / 3 and (40 + 10) / 2
    assert second[:, 1].tolist() == [22.0, 25.0]
    # move 1 with it: the plan's gain on the layout's own plays is added, (6 + 2) / 2 and 4
    assert first[:, 1].tolist() == [26.0, 29.0]
    # Without the key's file: the plan run's plays alone.
    (_, alone), _ = epk.layout_values(pos, picks)
    assert alone.tolist() == [[12.0, 24.0], [30.0, 44.0]]


def test_a_run_of_some_moves_adds_rows_for_them(tmp_path: Path) -> None:
    write(tmp_path / "s1", plan_file(7, [1, 2], 10.0))
    # Move 2 alone on two layouts, its plans in another order: plan `1` gives 30, plan `2` 12.
    one = {"layouts": [0, 1], "plain": [[12.0]] * 2, "then": [[[12.0, 30.0]]] * 2}
    some = dict(plan_file(7, [2, 1], 0.0), moves=[2], halves=[one, one])
    some["seconds"], some["threads"] = {"play": 2.0}, 3
    write(tmp_path / "top", some)
    # (the order of the folders does not matter: the run of every move leads)
    pos = epk.load_plan([str(tmp_path / "top"), str(tmp_path / "s1")])[7]
    assert pos["moves"] == [1, 2] and pos["plans"] == [1, 2] and pos["cost"] == 6.0
    h = pos["halves"][0]
    assert h["plain"].shape == (4, 2)
    assert list(h["more"]) == [1]
    assert h["more"][1]["layout"].tolist() == [0, 1]
    assert h["more"][1]["plain"].tolist() == [12.0, 12.0]
    assert h["more"][1]["then"].tolist() == [[30.0, 12.0]] * 2
    # Move 2's plan `1`: +10 on four layouts, and on two of them once more +18; plan `2` adds
    # nothing anywhere.
    assert epk.gains(h)[0][1].tolist() == [12.0, 0.0]
    # A run of other moves than the position's own is not read.
    odd = dict(plan_file(7, [1, 2], 0.0), moves=[3])
    write(tmp_path / "odd", odd)
    again = epk.load_plan([str(tmp_path / n) for n in ("s1", "top", "odd")])[7]
    assert again["halves"][0]["more"][1]["layout"].tolist() == [0, 1]


def test_the_key_files_have_a_row_a_layout(tmp_path: Path, capsys: Any) -> None:
    # The plan run on two seeds, and the key's own play-outs in its file.
    write(tmp_path / "s1", plan_file(7, [1, 2], 10.0))
    write(tmp_path / "s2", plan_file(7, [1, 2], 10.0))
    one = {"points": [[36.0, 16.0]] * 4}
    was = {"id": 7, "legal": [1, 2], "model_logp": [0.0, -1.0], "halves": [one, one]}
    write(tmp_path / "old", was)
    args = [
        f"plan={tmp_path / 's1'},{tmp_path / 's2'}",
        f"key={tmp_path / 'old'}",
        f"out={tmp_path / 'out'}",
        "show=7",
    ]
    assert epk.main(args) == 0
    text = capsys.readouterr().out
    assert "position 7 (20 discards, 8 layouts, 16 plays a move)" in text
    made = json.loads((tmp_path / "out" / "plan" / "pos-00007.json").read_text(encoding="utf-8"))
    first = made["halves"][0]
    assert first["layouts"] == [0, 1, 2, 3] and first["plays"] == 8 and first["own"] == 1
    # Move 1 keeps the old player: (30 + 30 + 36) / 3. Move 2: (10 + 10 + 16) / 3 and the plan's 10.
    assert first["points"] == [[32.0, 22.0]] * 4
    kept = json.loads((tmp_path / "out" / "plain" / "pos-00007.json").read_text(encoding="utf-8"))
    assert kept["halves"][1]["points"] == [[32.0, 12.0]] * 4
    assert "share of the old gaps that moved: 0.250" in text
