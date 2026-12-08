"""Task 41's rung placement (``experiments/elo_ladder.py`` subcommand ``top``): the targets,
the probe temperatures and which rung fills a level, on synthetic ratings."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
spec = importlib.util.spec_from_file_location("elo_ladder", ROOT / "experiments" / "elo_ladder.py")
assert spec is not None and spec.loader is not None
el = importlib.util.module_from_spec(spec)
sys.modules["elo_ladder"] = el
spec.loader.exec_module(el)


def test_targets_are_equal_steps_from_random_to_the_knee() -> None:
    t = el.top_targets(-750.0, 2850.0)
    assert t == pytest.approx([-750, 150, 1050, 1950, 2850])


def test_tau_follows_the_measured_points_and_stays_in_range() -> None:
    measured = [(2.0, 2000.0), (8.0, 0.0)]
    assert el.top_tau_for(1000.0, measured) == pytest.approx(4.0)  # log-linear: sqrt(2 * 8)
    assert el.TAU_RANGE[0] <= el.top_tau_for(9999.0, measured) <= el.TAU_RANGE[1]
    assert el.top_tau_for(-9999.0, measured) <= el.TAU_RANGE[1]
    # no usable slope (one point, or equal ratings): the first guess answers
    assert el.top_tau_for(1000.0, []) == pytest.approx(el.top_tau_for(1000.0, [(3.0, 5.0)] * 2))


def test_fill_keeps_near_levels_and_leaves_far_targets_open() -> None:
    ratings = {
        "random": -750.0,
        "easy": 100.0,
        "medium": 2000.0,
        "hard": 2400.0,
        "expert-knee": 2850.0,
    }
    targets = el.top_targets(-750.0, 2850.0)
    filled, open_ = el.top_fill(ratings, targets, set())
    assert filled == {1: "easy", 3: "medium"}  # within a quarter step (225) of 150 and 1950
    assert open_ == [2]
    # a probe fills the open target only within TOP_ACCEPT points
    far = {**ratings, "net-t5": 1050.0 + el.TOP_ACCEPT + 1}
    assert el.top_fill(far, targets, {"net-t5"})[1] == [2]
    near = {**ratings, "net-t5": 1050.0 + el.TOP_ACCEPT - 1}
    assert el.top_fill(near, targets, {"net-t5"})[0][2] == "net-t5"
    # the last round takes the nearest rung anyway
    assert el.top_fill(far, targets, {"net-t5"}, final=True)[1] == []


def test_pairs_follow_the_bot_order_and_probes_meet_their_neighbours() -> None:
    order = ["random", "easy", "medium", "hard", "expert-knee", "net-t4"]
    ratings = {"random": -750.0, "easy": 0.0, "medium": 2000.0, "hard": 2400.0, "net-t4": 1900.0}
    pairs = el.top_pairs(order, {"net-t4": 4.0}, ratings)
    assert ("random", "expert-knee") in pairs and ("hard", "expert-knee") in pairs
    assert ("medium", "net-t4") in pairs and ("hard", "net-t4") in pairs
    assert all(order.index(a) < order.index(b) for a, b in pairs)
    assert ("random", "net-t4") not in pairs  # only the three nearest rungs


KEPT = {"net-t6.91": 300.0, "net-t4.94": 1100.0, "net-t3.41": 2300.0, "expert-knee": 3200.0}


def test_ten_targets_cut_each_gap_into_the_owners_counts() -> None:
    """The owner, 2026-12-08: one level between easy and medium, three between medium and hard,
    two between hard and expert, at equal steps."""
    t = dict(el.ten_targets(KEPT))
    assert t == pytest.approx(
        {
            "easy-2": 700.0,
            "medium-2": 1400.0,
            "medium-3": 1700.0,
            "medium-4": 2000.0,
            "hard-2": 2600.0,
            "hard-3": 2900.0,
        }
    )


def test_ten_fill_uses_probes_only_and_ladder_lists_ten_levels() -> None:
    ratings = {**KEPT, "net-t5.5": 710.0, "net-t4.3": 1400.0 + el.TEN_ACCEPT + 1, "hard": 2000.0}
    probes = {"net-t6.91", "net-t5.5", "net-t4.3"}
    targets = el.ten_targets(ratings)
    # a kept level's rung and a non-probe bot never fill a new level; far probes wait
    assert el.ten_fill(ratings, targets, probes, final=False) == {"easy-2": "net-t5.5"}
    filled = el.ten_fill(ratings, targets, probes, final=True)
    assert filled["medium-2"] == "net-t4.3"
    names = {f"net-t{i}" for i in range(6)}
    full = el.ten_fill(
        {**KEPT, **{n: 500.0 * i for i, n in enumerate(sorted(names))}},
        targets,
        names,
        final=True,
    )
    ladder = el.ten_ladder(full)
    assert [lv for lv, _ in ladder] == [
        "easy", "easy-2", "medium", "medium-2", "medium-3", "medium-4",
        "hard", "hard-2", "hard-3", "expert",
    ]  # fmt: skip
    assert len({r for _, r in ladder}) == 10
