"""`experiments/evclose_halves.py`: the late stage against a key of several halves (the same
positions keyed again with other seeds), and that key against itself."""

import importlib.util
import itertools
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


eh = _load("evclose_halves")


def test_the_keys_noise_drops_out_of_the_miss_over_pairs_of_halves() -> None:
    rng = np.random.default_rng(3)
    x, hs = rng.normal(0, 10, 5), rng.normal(0, 10, (4, 5))
    pairs = [(x - hs[i]) * (x - hs[j]) for i, j in itertools.combinations(range(4), 2)]
    assert np.allclose(eh.pair_miss(x, hs), np.mean(pairs, axis=0))
    # With two halves it is section 15's (X - A)(X - B).
    a, b = np.array([10.0, -4.0]), np.array([14.0, 2.0])
    two = eh.pair_miss(np.array([11.0, 0.0]), np.array([a, b]))
    assert np.allclose(two, [(11 - 10) * (11 - 14), (0 + 4) * (0 - 2)])
    # A figure on the true value of noisy halves misses by nothing on average.
    truth = np.array([7.0])
    noisy = truth + rng.normal(0, 6, (6, 20000, 1))
    assert abs(float(np.mean([eh.pair_miss(truth, noisy[:, k]) for k in range(20000)]))) < 0.5


def test_a_balanced_contrast_carries_the_middles_error_and_none_of_the_true_figure() -> None:
    a, b = np.array([10.0, 20.0]), np.array([4.0, 26.0])
    assert eh.contrasts(np.array([a, b])).tolist() == [[3.0, -3.0]]  # half the halves' difference
    rng = np.random.default_rng(5)
    hs = rng.normal(0, 8, (6, 3))
    assert eh.contrasts(hs[:4]).shape == (3, 3) and eh.contrasts(hs).shape == (10, 3)
    # The true figure, added to every half, leaves a contrast as it was.
    assert np.allclose(eh.contrasts(hs + 100.0), eh.contrasts(hs))
    # Its variance is the middle's: a half's variance over the number of halves.
    many = rng.normal(0, 6, (6, 40000))
    assert abs(float(eh.contrasts(many)[0].var()) - 36 / 6) < 0.3


def test_the_share_within_5_is_carried_to_a_noiseless_key() -> None:
    # One move, the phone on 0, two halves on 4 and 8: one half alone is within 5 half the time,
    # their middle (6) never.
    assert eh.in5_by_size([np.array([0.0])], np.array([[4.0], [8.0]])) == [0.5, 0.0]
    # Two blocks of the phone count half each.
    two = eh.in5_by_size([np.array([0.0]), np.array([20.0])], np.array([[4.0], [4.0]]))
    assert two == [0.5, 0.5]
    # Shares that fall with 1 / k by 20 a unit from 30 at a noiseless key.
    shares = [30.0 + 20.0 / k for k in (1, 2, 3, 4)]
    assert abs(eh.at_zero(shares, 1) - 30.0) < 1e-9 and abs(eh.at_zero(shares, 2) - 30.0) < 1e-9
    assert abs(eh.at_zero(shares[:2], 2) - 30.0) < 1e-9  # two points give a line
    # A curve in 1 / k is followed by the curve, not by the line.
    bent = [30.0 + 20.0 / k + 12.0 / k**2 for k in (1, 2, 3, 4)]
    assert abs(eh.at_zero(bent, 2) - 30.0) < 1e-9 and eh.at_zero(bent, 1) < 29.0


def test_every_half_but_one_decides_and_the_last_scores() -> None:
    # Each half has its own favourite, worth nothing to the others.
    hs = np.array([[0.0, 12.0, 0.0], [0.0, 0.0, 6.0], [0.0, 0.0, 9.0]])
    assert eh.leave_one_out(hs, 0) == 0.0  # no half is scored by itself
    assert float(np.max(hs.mean(0))) == 5.0  # yet the middle's best move reads 5 over move 0
    # A move every half likes is worth its gain.
    hs = np.array([[0.0, 4.0, 1.0], [0.0, 6.0, 2.0], [0.0, 8.0, -3.0]])
    assert eh.leave_one_out(hs, 0) == 6.0 and eh.leave_one_out(hs, 1) == 0.0


def test_halves_of_one_file_are_compared_with_halves_of_other_files() -> None:
    f1, f2 = np.array([[0.0, 0.0], [2.0, 0.0]]), np.array([[1.0, 0.0], [1.0, 4.0]])
    # Inside a file: 4 and 16. Between the files: 1, 17, 1 and 17.
    assert eh.between_within([f1, f2]) == (9.0, 10.0)
    between, within = eh.between_within([f1])
    assert math.isnan(between) and within == 4.0


def test_a_position_stands_for_its_part_of_the_benchmark() -> None:
    w = eh.mix_weights(["hard", "sampled", "new", "new"], 40, 130)
    assert np.allclose(w, [40.0, 130 / 3, 130 / 3, 130 / 3])
    # A set with no hard position still shares out the others.
    assert np.allclose(eh.mix_weights(["new", "sampled"], 40, 130), [65.0, 65.0])


def write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def key(a: list[float], b: list[float], legal: list[int]) -> dict[str, Any]:
    return {
        "legal": legal,
        "model_logp": [-1.0, -3.0],
        "discards": 50,
        "halves": [{"points": [a, a]}, {"points": [b, b]}],
    }


def test_a_run_from_files_joins_the_halves_of_every_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The phone reads 20 and 5 on every position, with a wobble of 1 inside a block.
    plain = [[20.0 + w, 5.0 - w] for w in (1.0, -1.0, 1.0, -1.0)]
    grid = {"moves": [3, 7], "sources": {"belief": {"net": {"full": plain}}}}
    claim = {"moves": [3, 103], "sources": {"belief": {"net": {"full": plain}}}}
    for i in (1, 2, 3):
        write(tmp_path / "grid" / f"grid-{i:05d}.json", grid)
        # Seed 1 reads move 3 at 30 and 34, seed 2 at 31 and 33: the middle is 32.
        write(tmp_path / "s1" / f"pos-{i:05d}.json", key([30.0, 5.0], [34.0, 5.0], [3, 7]))
    for i in (1, 2):
        write(tmp_path / "s2" / f"pos-{i:05d}.json", key([31.0, 5.0], [33.0, 5.0], [3, 7]))
    # A never-used claim decision that the phone reads exactly.
    write(tmp_path / "grid2" / "grid-00008.json", claim)
    write(tmp_path / "n1" / "pos-00008.json", key([20.0, 5.0], [20.0, 5.0], [3, 103]))
    write(tmp_path / "n2" / "pos-00008.json", key([20.0, 5.0], [20.0, 5.0], [3, 103]))
    none: dict[str, list[int]] = {"early": [], "middle": []}
    write(
        tmp_path / "split.json", {"tuning": dict(none, late=[1]), "held_out": dict(none, late=[2])}
    )
    late = {"ids": [1, 2, 3, 4, 5, 6], "take_all": [1]}
    write(tmp_path / "parts.json", {"stages": {"early": {}, "mid": {}, "late": late}})
    write(tmp_path / "ids.json", {"picked": {"early": [], "mid": [], "late": [8]}})

    recs = eh.load(
        [str(tmp_path / "s1"), str(tmp_path / "s2")], str(tmp_path / "grid"), [2, 3], 2, 2
    )
    assert [(r["id"], len(r["halves"])) for r in recs] == [(2, 4), (3, 2)]
    assert recs[0]["m0"] == 0 and not recs[0]["claim"] and len(recs[0]["phone"]) == 2
    s = eh.position_sums(recs[0])
    # Move 3: the phone is 12 under a middle whose halves spread by 10 / 3 over four halves.
    assert abs(s["sq"] - (144.0 - 10 / 3 / 4)) < 1e-9 and s["in5"] == 1.0 and s["off"] == -12.0
    assert abs(s["s2"] - 10 / 3) < 1e-9 and s["exact"] == 2.0  # contrasts of 0, 1.5 and 0.5
    # Inside a file the halves differ by 4 and by 2; between the files by 1, 3, 3 and 1.
    assert s["by_size"] == [1.0, 1.0, 1.0, 1.0] and (s["between"], s["within"]) == (5.0, 10.0)
    # The first choice (move 3) is the key's best: no decider gains over it.
    assert s["ph"] == 0.0 and s["loo"] == 0.0 and s["up"] == 0.0
    # A key half is within 5 of the others' middle on both moves; the phone on the second only.
    assert s["khalf"] == 2.0 and s["phalf"] == 1.0

    argv = [
        "evclose_halves.py",
        f"keys={tmp_path / 's1'},{tmp_path / 's2'}",
        f"grid={tmp_path / 'grid'}",
        f"new_keys={tmp_path / 'n1'},{tmp_path / 'n2'}",
        f"new_grid={tmp_path / 'grid2'}",
        f"ids={tmp_path / 'ids.json'}",
        f"split={tmp_path / 'split.json'}",
        f"parts={tmp_path / 'parts.json'}",
        "base=2",
        "boot=20",
        f"out={tmp_path / 'out.txt'}",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    eh.main()
    out = capsys.readouterr().out
    assert out == (tmp_path / "out.txt").read_text(encoding="utf-8")
    rows = {ln[:34].strip(): ln for ln in out.splitlines()[2:]}
    # Position 3 has the two halves of one seed only and is left out.
    assert "fewer than 4 halves left out: [3]" in out
    # Never used for tuning: held-out position 2 (a sampled one) and the never-used claim, each
    # standing for half of the five other positions. One of their four figures is 12 off.
    never = rows["never used for tuning"]
    assert "0+1+1" in never and "|  75.0 % (" in never
    miss = math.sqrt((144.0 - 10 / 3 / 4) / 4)
    assert f"| {miss:5.2f} " in never
    # Every position: the hard one counts 1 and the two others 2.5 each.
    every = rows["every position"]
    assert "1+1+1" in every and f"| {math.sqrt((144.0 - 10 / 3 / 4) * 3.5 / 12):5.2f} " in every
    assert "1+0+0" in rows["the hard positions"] and "0+1+1" in rows["the others"]
    assert "0+0+1" in rows["claims"] and "1+1+0" in rows["discards"]
    # Counted once each, the three positions weigh the same.
    monkeypatch.setattr(sys, "argv", [*argv[:-1], "mix=once"])
    eh.main()
    once = capsys.readouterr().out
    assert "every position once" in once
    assert f"| {math.sqrt((144.0 - 10 / 3 / 4) * 2 / 6):5.2f} " in once.splitlines()[3]
