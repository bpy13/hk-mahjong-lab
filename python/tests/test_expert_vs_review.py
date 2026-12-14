"""`experiments/expert_vs_review.py` on hand-made halves."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location(
        "expert_vs_review", ROOT / "experiments" / "expert_vs_review.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["expert_vs_review"] = mod
    spec.loader.exec_module(mod)
    return mod


evr = _load()


def test_loss_is_the_gap_to_the_best_candidate() -> None:
    a = np.array([0.0, 2.0, 1.0, 9.0])
    b = np.array([0.0, 2.0, 1.0, -9.0])
    # Candidates 0, 1, 2 (move 3 is not one): both halves name move 1; the pick 2 gives up 1.
    assert evr.loss(a, b, 2, [0, 1, 2]) == pytest.approx(1.0)
    assert evr.loss(a, b, 1, [0, 1, 2]) == pytest.approx(0.0)


def test_a_pick_outside_the_top_three_joins_the_candidates() -> None:
    a = np.array([0.0, 1.0, 0.0, 5.0])
    assert evr.loss(a, a, 3, [0, 1, 2]) == pytest.approx(0.0)


def test_review_sum_ranks_by_its_weights() -> None:
    prior = np.array([0.5, 0.5])
    s = evr.review_sum(prior, np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert s[1] - s[0] == pytest.approx(0.342)


def test_engine_clip_caps_at_the_95th_percentile() -> None:
    logw = np.log(np.concatenate([np.ones(99), [100.0]]))
    w = evr.engine_clip(logw)
    assert w.max() == pytest.approx(w.min())


def test_expert_pick_is_the_recorded_played_move_not_the_better_mean() -> None:
    # Legal codes 5, 7, 9; the search lists 7 and 9. By the mean 9 is better, but live play kept 7.
    ex = {"listed": [7, 9], "mean": [[0.0, 1.0, 2.0]], "played": [7]}
    played, by_mean = evr.expert_picks(ex, {5: 0, 7: 1, 9: 2})
    assert played == [1]
    assert by_mean == [2]
