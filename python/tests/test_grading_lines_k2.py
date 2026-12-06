"""The app's top-2 grade re-derived from a `score_all` label (plan Task 46e)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _driver():
    spec = importlib.util.spec_from_file_location(
        "grading_lines_k2", ROOT / "experiments" / "grading_lines_k2.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _move(action, ev, prior, loss_se):
    return {"action": action, "ev": ev, "prior": prior, "loss_se": loss_se}


# A `score_all` label: best EV first, `loss_se` paired against that move.
MOVES = [
    _move(5, 3.0, 0.05, 0.0),  # the EV best, but a low-prior move the app never prices
    _move(1, 2.0, 0.60, 0.4),  # the network's first choice
    _move(2, 1.0, 0.30, 0.5),  # its second
    _move(3, -4.0, 0.04, 0.6),  # a weak move
]


def test_the_app_prices_the_top_two_and_the_played_move():
    k2 = _driver()
    assert [m["action"] for m in k2.app_set(MOVES, 1, 2)] == [1, 2]
    assert [m["action"] for m in k2.app_set(MOVES, 3, 2)] == [1, 2, 3]


def test_best_is_the_highest_mean_of_the_app_set_not_of_every_move():
    k2 = _driver()
    g = k2.grade_as_app(MOVES, 2, 2)
    assert g["best"] == 1
    assert g["loss"] == 1.0
    # Neither move is the overall EV best, so the paired error is the sum (a bound).
    assert g["loss_se"] == 0.9 and not g["loss_se_exact"]
    assert g["scored"] == 2
    # Loss 1.0 is within 1.96 x 0.9 of 0: flat under the app's rule.
    assert g["flat"]


def test_a_forced_in_move_is_graded_against_the_set_and_is_not_flat():
    k2 = _driver()
    g = k2.grade_as_app(MOVES, 3, 2)
    assert g["best"] == 1 and g["loss"] == 6.0 and g["scored"] == 3
    assert not g["flat"]


def test_the_played_best_move_has_no_loss():
    k2 = _driver()
    g = k2.grade_as_app(MOVES, 1, 2)
    assert g["best"] == 1 and g["loss"] == 0.0 and g["loss_se"] == 0.0 and g["loss_se_exact"]
