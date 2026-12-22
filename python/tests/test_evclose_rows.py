"""`experiments/evclose_rows.py`: stored per-move figures against the answer key, by stage and
part, with the positions counted in the benchmark's own mix."""

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


er = _load("evclose_rows")
eh = sys.modules["evclose_halves"]


def test_the_line_to_a_noiseless_key_is_the_halves_scripts() -> None:
    rng = np.random.default_rng(2)
    for halves in (2, 4, 6):
        shares = list(rng.uniform(40, 80, halves))
        assert abs(er.line_weights(halves) @ np.array(shares) - eh.at_zero(shares, 1)) < 1e-9
    # Two halves: the share at the middle of both, carried on by its distance to one half's.
    assert np.allclose(er.line_weights(2), [-1.0, 2.0])


def test_a_positions_sums_against_two_halves() -> None:
    key = {"halves": np.array([[30.0, 5.0], [34.0, 5.0]]), "m0": 0}
    s = dict(zip((*er.COLS, *er.ONES), er.position_sums(key, [np.array([20.0, 5.0])]), strict=True))
    # Move one: 10 and 14 under the halves; move two exact.
    assert s["n"] == 2.0 and s["sq"] == 140.0 and s["in5"] == 1.0 and s["off"] == -12.0
    # The figure puts the moves 15 apart, the key 27: one gap of the two is off by 12.
    assert s["gap5"] == 1.0
    # The halves differ by 4 on move one: an exact figure is within 5 of the middle on both.
    assert s["exact"] == 2.0 and s["s2"] == 8.0 and s["midvar"] == 4.0
    assert s["line"] == 1.0  # one move within 5 of either half and of their middle
    assert abs(s["sxy"] / s["sxx"] - 27.0 / 15.0) < 1e-9
    assert (s["one"], s["pick"], s["loo"], s["up"]) == (1.0, 0.0, 0.0, 0.0)
    # Two blocks of a version count half each.
    two = er.position_sums(key, [np.array([20.0, 5.0]), np.array([32.0, 5.0])])
    assert two[er.COLS.index("in5")] == 1.5 and two[er.COLS.index("off")] == -6.0
    # A version whose top move is the key's worse one loses its gap to the first choice.
    worse = er.position_sums(key, [np.array([0.0, 9.0])])
    assert worse[len(er.COLS) + er.ONES.index("pick")] == -27.0


def test_the_key_noise_drops_out_of_the_typical_miss() -> None:
    rng = np.random.default_rng(4)
    truth = rng.normal(0, 20, (400, 6))
    rows = []
    for t in truth:
        key = {"halves": t + rng.normal(0, 6, (4, 6)), "m0": 0}
        rows.append(er.position_sums(key, [t + 3.0]))  # every figure 3 over the true value
    got = er.figures(np.array(rows).sum(0))
    assert abs(float(got["miss"]) - 3.0) < 0.35 and abs(float(got["off"]) - 3.0) < 0.35
    assert abs(float(got["half_noise"]) - 6.0) < 0.3 and abs(float(got["mid_noise"]) - 3.0) < 0.2
    assert abs(float(got["slope"]) - 1.0) < 0.02


def test_positions_are_redrawn_inside_their_own_group() -> None:
    groups = ["late/hard", "late/new", "late/hard", "early/sampled", "late/new"]
    idx = er.redraws(groups, 50, np.random.default_rng(1))
    assert idx.shape == (50, 5)
    drawn = np.array(groups)[idx]
    for row in drawn:
        assert sorted(row) == sorted(groups)  # every redraw keeps each group's count
    assert len({tuple(r) for r in idx}) > 1
    sums = np.array([er.position_sums({"halves": np.zeros((2, 1)), "m0": 0}, [np.ones(1)])] * 5)
    here, again = er.set_figures(sums, np.ones(5), idx)
    assert float(here["miss"]) == 1.0 and np.allclose(again["miss"], 1.0)


def write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def key(a: list[float], b: list[float], legal: list[int], **more: Any) -> dict[str, Any]:
    return {
        "legal": legal,
        "model_logp": [-1.0, -3.0],
        "discards": 50,
        "halves": [{"points": [a, a]}, {"points": [b, b]}],
        **more,
    }


def figure_lines(path: Path, rows: dict[int, dict[int, float]], field: str = "ev") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = [
        json.dumps({"id": i, "moves": [{"move": m, field: v} for m, v in r.items()]})
        for i, r in rows.items()
    ]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def test_a_run_from_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Late positions 1 (hard, tuning), 2 and 3 (sampled, held-out); position 8 is never-used.
    for i in (1, 2, 3):
        write(tmp_path / "s1" / f"pos-{i:05d}.json", key([30.0, 5.0], [34.0, 5.0], [3, 7]))
    for i in (1, 2):
        write(tmp_path / "s2" / f"pos-{i:05d}.json", key([31.0, 5.0], [33.0, 5.0], [3, 7]))
    write(tmp_path / "n1" / "pos-00008.json", key([20.0, 5.0], [20.0, 5.0], [3, 103]))
    # An early position where a win is legal.
    write(tmp_path / "s1" / "pos-00004.json", key([8.0, 0.0], [8.0, 0.0], [34, 7], win_legal=True))
    none: dict[str, list[int]] = {"middle": []}
    write(
        tmp_path / "split.json",
        {
            "tuning": dict(none, early=[4], late=[1]),
            "held_out": dict(none, early=[], late=[2, 3]),
        },
    )
    late = {"ids": [1, 2, 3, 5, 6, 7], "take_all": [1]}
    early = {"ids": [4, 9], "take_all": []}
    write(tmp_path / "parts.json", {"stages": {"early": early, "mid": {}, "late": late}})
    write(tmp_path / "ids.json", {"picked": {"early": [], "mid": [], "late": [8]}})
    # Version `fit` is 12 under the key on move 3 of the old positions and exact elsewhere.
    old = {i: {3: 20.0, 7: 5.0} for i in (1, 2, 3)}
    figure_lines(tmp_path / "fit.jsonl", {**old, 4: {34: 8.0, 7: 0.0}, 8: {3: 20.0, 103: 5.0}})
    # Version `flat` reads every move at 5, has no figure for position 3's second move, and
    # keeps its figures under another name.
    flat = {1: {3: 5.0, 7: 5.0}, 2: {3: 5.0, 7: 5.0}, 3: {3: 5.0}, 4: {34: 5.0, 7: 5.0}}
    figure_lines(tmp_path / "flat.jsonl", {**flat, 8: {3: 5.0, 103: 5.0}}, field="v")

    keys = er.read_keys([str(tmp_path / "s1"), str(tmp_path / "s2")], [1, 3, 4, 99])
    assert sorted(keys) == [1, 3, 4] and keys[1]["halves"].shape == (4, 2)
    assert keys[3]["halves"].shape == (2, 2) and keys[4]["win"] and not keys[1]["claim"]
    assert er.read_figures(tmp_path / "flat.jsonl", "v")[3] == {3: 5.0}

    argv = [
        "evclose_rows.py",
        f"rows=fit={tmp_path / 'fit.jsonl'},flat={tmp_path / 'flat.jsonl'}:v",
        f"key={tmp_path / 's1'},{tmp_path / 's2'}",
        f"new_key={tmp_path / 'n1'}",
        f"ids={tmp_path / 'ids.json'}",
        f"split={tmp_path / 'split.json'}",
        f"parts={tmp_path / 'parts.json'}",
        "base=flat",
        "boot=20",
        f"out={tmp_path / 'out.txt'}",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    er.main()
    out = capsys.readouterr().out
    assert out == (tmp_path / "out.txt").read_text(encoding="utf-8")
    # Position 3 lacks a figure in `flat`, so no version counts it: 4 of 5 positions.
    assert "4 of 5 positions have a key" in out and "a win is legal on 1 keyed positions" in out
    blocks = out.split("\n\n")
    fit = {ln[:20].strip(): ln for ln in blocks[1].splitlines()[2:]}
    # Never tuned, late: held-out position 2 (four halves) and the never-used claim (two), each
    # standing for half of the five sampled positions. One of their four figures is 12 off.
    never = fit["never tuned  late"]
    assert "0+1+1" in never and " 3.0 |" in never and "|  75.0 % (" in never
    assert f"| {math.sqrt((144.0 - 10 / 3 / 4) / 4):5.2f} (" in never
    # Every late position: the hard one counts 1 and the two others 2.5 each.
    assert f"| {math.sqrt((144.0 - 10 / 3 / 4) * 3.5 / 12):5.2f} (" in fit["every        late"]
    # All stages: the early position joins; a set of one stage has no such row.
    assert "every        all" in fit and "never tuned  all" not in fit
    assert "tuning       early" in fit and "1+0+0" in fit["tuning       late"]
    less = {ln[:20].strip(): ln for ln in blocks[3].splitlines()[2:]}
    assert blocks[3].startswith("fit less flat")
    # `flat` is 27 under the key on move 3 of position 2 and 15 on the claim's first move.
    flat_miss = math.sqrt((729.0 - 10 / 3 / 4 + 225.0) / 4)
    fit_miss = math.sqrt((144.0 - 10 / 3 / 4) / 4)
    assert f"| {fit_miss - flat_miss:+5.2f} (" in less["never tuned  late"]
    assert "| +25.0 (" in less["never tuned  late"]  # within 5: three of four against two

    # Counted once each, and without the position where a win is legal.
    monkeypatch.setattr(sys, "argv", [*argv[:-1], "mix=once", "wins=drop"])
    er.main()
    once = capsys.readouterr().out
    assert "every position once" in once and "(left out)" in once
    assert "3 of 5 positions have a key" in once and "tuning       early" not in once
    # Late positions need four halves: position 3 and the never-used claim have two.
    monkeypatch.setattr(sys, "argv", [*argv[:-1], "min_halves=early:2,late:4"])
    er.main()
    four = capsys.readouterr().out
    assert "'late': 4}): [3, 8]" in four and "\nnever-used " not in four
    assert "never tuned  late    0+1+0" in four
    assert f"| {math.sqrt((144.0 - 10 / 3 / 4) * 2 / 6):5.2f} (" in once


def test_the_phones_design_joins_from_its_grids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = [[20.0 + w, 5.0 - w] for w in (1.0, -1.0, 3.0, -3.0)]
    grid = {
        "moves": [3, 7],
        "sources": {"belief": {"net": {"full": plain}, "cost": {"net": {"choices": 10}}}},
    }
    for i in (1, 2):
        write(tmp_path / "grid" / f"grid-{i:05d}.json", grid)
        write(tmp_path / "s1" / f"pos-{i:05d}.json", key([30.0, 5.0], [34.0, 5.0], [3, 7]))
    none: dict[str, list[int]] = {"early": [], "middle": []}
    write(
        tmp_path / "split.json", {"tuning": dict(none, late=[1]), "held_out": dict(none, late=[2])}
    )
    late = {"ids": [1, 2], "take_all": []}
    write(tmp_path / "parts.json", {"stages": {"early": {}, "mid": {}, "late": late}})
    figure_lines(tmp_path / "fit.jsonl", {i: {3: 32.0, 7: 5.0} for i in (1, 2)})
    argv = [
        "evclose_rows.py",
        f"rows=fit={tmp_path / 'fit.jsonl'}",
        f"key={tmp_path / 's1'}",
        "design=phone",
        f"late={tmp_path / 'grid'}",
        "base_layouts=2",
        f"split={tmp_path / 'split.json'}",
        f"parts={tmp_path / 'parts.json'}",
        "base=phone",
        "boot=10",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    er.main()
    out = capsys.readouterr().out
    blocks = out.split("\n\n")
    assert blocks[2].startswith("phone\n") and blocks[3].startswith("fit less phone")
    phone = {ln[:20].strip(): ln for ln in blocks[2].splitlines()[2:]}
    # Both blocks read 20 and 5: 12 under the key's middle on move one.
    assert f"| {math.sqrt(140.0 / 2):5.2f} (" in phone["held-out     late"]
    assert "|  50.0 % (" in phone["held-out     late"]
