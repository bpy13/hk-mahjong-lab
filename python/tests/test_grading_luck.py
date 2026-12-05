"""Mahjong luck terms (plan 2026-11-16 Task 43): the deal and every draw, zero on average."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from mahjong._core import HkState, play_to_end
from mahjong.drawluck import DISTILLED, is_draw
from mahjong.teach.grading import luck as L

needs_net = pytest.mark.skipif(not Path(DISTILLED).exists(), reason="distilled head not here")


def test_centred_sums_to_zero() -> None:
    c = L.centred([1.0, 2.0, 3.0, 6.0])
    assert sum(c) == pytest.approx(0.0)
    assert c == pytest.approx([-2.0, -1.0, 0.0, 3.0])


def test_luck_over_the_possible_outcomes_averages_to_zero() -> None:
    """Weighted by the counts (the chance of each outcome), the luck vectors of every possible
    outcome sum to exactly zero, on any values."""
    rng = np.random.default_rng(1)
    for _ in range(50):
        k = int(rng.integers(1, 34))
        alts = rng.normal(0, 20, size=(k, 4))
        counts = [int(c) for c in rng.integers(1, 5, size=k)]
        acc = np.zeros(4)
        for i in range(k):
            lk = L.luck_from_values(alts[i], alts, counts)
            assert sum(lk) == pytest.approx(0.0, abs=1e-9)
            acc += counts[i] * np.asarray(lk)
        assert acc == pytest.approx(np.zeros(4), abs=1e-9)
    with pytest.raises(ValueError):
        L.luck_from_values([0, 0, 0, 0], alts, counts[:-1])


def stand_in(states: list[HkState]) -> list[list[float]]:
    """A deterministic value of what the player to act sees: a hash of its concealed tiles and
    the public tiles, spread over the four seats. Any such function gives luck terms that
    average to zero over the wall's randomness."""
    out = []
    for s in states:
        p = s.current_player()
        assert p is not None
        obs = s.observation(p)
        key = f"{p}|{sorted(obs['hand'])}|{obs['last_drawn']}|{list(obs['unseen'])}".encode()
        h = hashlib.sha256(key).digest()
        out.append(
            [
                10.0 * (int.from_bytes(h[4 * i : 4 * i + 4], "little") / 2**32 - 0.5)
                for i in range(4)
            ]
        )
    return out


def test_hand_luck_is_zero_on_average_over_simulated_hands() -> None:
    """Over hands played by the fast `efficiency` bot, every seat's summed luck under a stand-in
    value averages to zero within its noise, each event is zero-sum over the seats, and the
    draw events are the hand's draws after each seat's first turn."""
    hands = 80
    totals = []
    for seed in range(hands):
        start = HkState(seed)
        actions = list(play_to_end(start, "efficiency", seed))
        res = L.hand_luck(start, actions, values=stand_in, n_start=8, seed=seed)
        for e in res["events"]:
            assert sum(e["luck"]) == pytest.approx(0.0, abs=1e-9)
        # the draw events: every draw state but the one that began a seat's first turn
        s = start.copy()
        draws = 0
        first: set[int] = set()
        for a in actions:
            p = s.current_player()
            if p is not None and s.phase() == "turn" and p not in first:
                first.add(p)
            elif p is not None and is_draw(s):
                draws += 1
            s.apply(a)
        assert res["n_draws"] == draws
        assert sum(e["kind"] == "start" for e in res["events"]) == len(first) <= 4
        assert res["totals"] == pytest.approx(
            [a + b for a, b in zip(res["start"], res["draws"], strict=True)]
        )
        totals.append(res["totals"])
    t = np.array(totals)
    se = t.std(axis=0, ddof=1) / np.sqrt(hands)
    assert (np.abs(t.mean(axis=0)) < 4 * se).all(), (t.mean(axis=0), se)
    assert (t.std(axis=0) > 0).all()


def test_hand_luck_rejects_a_wrong_action_list() -> None:
    start = HkState(3)
    actions = list(play_to_end(start, "efficiency", 3))
    with pytest.raises(ValueError):
        L.hand_luck(start, actions[:-1], values=stand_in, n_start=2)
    with pytest.raises(ValueError):
        L.hand_luck(start, [*actions, actions[0]], values=stand_in, n_start=2)


@needs_net
def test_hand_luck_with_the_distilled_head() -> None:
    start = HkState(7)
    actions = list(play_to_end(start, "efficiency", 7))
    res = L.hand_luck(start, actions, n_start=4)
    assert res["n_draws"] > 0
    assert all(np.isfinite(e["luck"]).all() for e in res["events"])
    assert sum(res["totals"]) == pytest.approx(0.0, abs=1e-9)
    ev = next(e for e in res["events"] if e["kind"] == "draw")
    assert ev["kinds"] <= 34 and ev["pool"] >= ev["kinds"]
