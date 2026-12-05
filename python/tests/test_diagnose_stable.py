"""Task 42b (docs/plans/2026-11-16-self-play-network.md): the measures of
`experiments/diagnose_stable.py` on hand-made decisions."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "diagnose_stable", ROOT / "experiments" / "diagnose_stable.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["diagnose_stable"] = mod
    spec.loader.exec_module(mod)
    return mod


ds = _load()


def _rec(phase: str, wall: int, texts: list[str], evs: list[float]) -> dict[str, Any]:
    pairs = enumerate(zip(texts, evs, strict=True))
    moves = [{"action": i, "text": t, "ev": e} for i, (t, e) in pairs]
    return {"phase": phase, "wall_left": wall, "moves": moves, "forced": False, "flat": False}


def test_kinds() -> None:
    assert ds.kind(_rec("claim", 50, ["pass", "win"], [0, 9])) == "win"
    assert ds.kind(_rec("turn", 50, ["discard 1m", "self-drawn win"], [0, 9])) == "win"
    assert ds.kind(_rec("claim", 50, ["pass", "pung 5p"], [0, 1])) == "claim"
    assert ds.kind(_rec("turn", 80, ["discard 1m", "added kong 5p"], [0, 1])) == "kong"
    assert ds.kind(_rec("turn", 60, ["discard 1m", "discard 2m"], [0, 1])) == "early"
    assert ds.kind(_rec("turn", 30, ["discard 1m", "discard 2m"], [0, 1])) == "mid"
    assert ds.kind(_rec("turn", 29, ["discard 1m", "discard 2m"], [0, 1])) == "late"


def test_random_loss_is_what_the_position_puts_at_stake() -> None:
    r = _rec("turn", 70, ["discard 1m", "discard 2m", "discard 3m"], [3.0, 1.0, 2.0])
    assert ds.to_best(r) == {0: 0.0, 1: 2.0, 2: 1.0}
    assert ds.random_loss(r) == pytest.approx(1.0)
    flat = _rec("turn", 70, ["discard 1m", "discard 2m"], [0.5, 0.5])
    assert ds.random_loss(flat) == 0.0


def test_sampled_probs_follow_the_agent() -> None:
    priors = {0: 0.6, 1: 0.3, 2: 0.1}
    assert ds.sampled_probs(priors, None) == {0: 1.0, 1: 0.0, 2: 0.0}
    p = ds.sampled_probs(priors, 1.0)
    assert p[0] == pytest.approx(0.6) and sum(p.values()) == pytest.approx(1.0)
    hot = ds.sampled_probs(priors, 100.0)
    assert max(hot.values()) - min(hot.values()) < 0.05
    assert ds.sampled_probs(priors, 5.0, win=2) == {0: 0.0, 1: 0.0, 2: 1.0}
    r = _rec("claim", 40, ["pass", "win"], [0.0, 9.0])
    assert ds.win_action(r) == 1
    assert ds.win_action(_rec("claim", 40, ["pass", "pung 5p"], [0.0, 1.0])) is None


def test_slope_and_corr() -> None:
    xs = [0.0, 1.0, 2.0, 3.0]
    assert ds.slope(xs, [2 * x + 1 for x in xs]) == pytest.approx(2.0)
    assert ds.corr(xs, [-x for x in xs]) == pytest.approx(-1.0)
    assert ds.slope([1.0, 1.0], [0.0, 5.0]) == 0.0


def test_consistency_uses_the_top_prior_pair() -> None:
    rows = []
    for d in (-2.0, -1.0, 1.0, 2.0):
        rows.append(
            {
                "prior": {0: 0.5, 1: 0.4, 2: 0.1},
                # Move 2 has the largest EVs but the lowest prior: it must not enter the pair.
                "stable": {0: d, 1: 0.0, 2: 50.0},
                "strong": {0: 3 * d, 1: 0.0, 2: -50.0},
                "strong_se": {0: 0.0, 1: 0.0, 2: 0.0},
            }
        )
    c = ds.consistency(rows)
    assert c["pairs"] == 4
    assert c["slope"] == pytest.approx(3.0)
    assert c["sign_agree"] == 1.0
    assert c["noise_share"] == 0.0


def test_ranks_and_spearman() -> None:
    assert ds.ranks([3.0, 1.0, 3.0, 2.0]) == [3.5, 1.0, 3.5, 2.0]
    assert ds.spearman([1.0, 2.0, 3.0], [10.0, 20.0, 40.0]) == pytest.approx(1.0)
    assert ds.spearman([1.0, 2.0, 3.0], [5.0, 4.0, 1.0]) == pytest.approx(-1.0)


def test_boot_ratio_resamples_whole_hands() -> None:
    same = {g: (1.0, 2.0) for g in range(20)}
    assert ds.boot_ratio(same) == (0.5, 0.5)
    rows = [
        {"game": "a", "x": 1.0, "y": 2.0},
        {"game": "a", "x": 1.0, "y": 2.0},
        {"game": "b", "x": 0.0, "y": 1.0},
    ]
    assert ds.by_game(rows, "x", "y") == {"a": (2.0, 4.0), "b": (0.0, 1.0)}
    assert ds.by_game(rows, "x", None) == {"a": (2.0, 2.0), "b": (0.0, 1.0)}
    lo, hi = ds.boot_ratio({g: (float(g % 2), 1.0) for g in range(200)})
    assert lo < 0.5 < hi
