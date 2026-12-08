"""The luck-removed rating driver (plan Task 43, ``experiments/grading_rating.py``): the pure
parts (pairings, seeds, rescaling, the session for the top bot, hands for a half-width, the
adjusted games) on synthetic data."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from mahjong.teach.grading import chess

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "grading_rating", ROOT / "experiments" / "grading_rating.py"
)
assert spec is not None and spec.loader is not None
gr = importlib.util.module_from_spec(spec)
sys.modules["grading_rating"] = gr
spec.loader.exec_module(gr)


def test_pairings_and_seeds_are_distinct() -> None:
    bots = list(gr.BOTS)
    ps = gr.pairings(bots)
    assert len(ps) == len(bots) * (len(bots) - 1) // 2
    assert len({gr.pair_seed(a, b) for a, b in ps}) == len(ps)
    assert gr.hand_seed("a", "b", 3, 1) != gr.hand_seed("a", "b", 3, 2)
    assert gr.hand_seed("a", "b", 3, 1) != gr.hand_seed("a", "b", 4, 1)


def test_rescale_and_session_for_top() -> None:
    # a rating's gap to random grows with the square root of the session length
    assert gr.rescale(chess.RANDOM_RATING, 265, 1060) == chess.RANDOM_RATING
    assert gr.rescale(250.0, 265, 1060) == pytest.approx(chess.RANDOM_RATING + 2 * 1000)
    ratings = {"random": -750.0, "x": 200.0, "best": 1250.0}
    n = gr.session_for_top(ratings, 265, 3000.0)
    assert gr.rescale(1250.0, 265, n) == pytest.approx(3000.0, abs=3)


def test_hands_for_half_width() -> None:
    # +-100 at 95 %: n = (1.96 * points_per_z / 100)^2 * session
    n = gr.hands_for_half_width(800)
    assert n == math.ceil((1.96 * chess.POINTS_PER_Z / 100) ** 2 * 800)
    assert gr.hands_for_half_width(800, 300) < n / 8


def test_adjusted_games_take_the_luck_off_and_keep_the_rest() -> None:
    g = {
        "deal": "1:0",
        "players": ["a", "b", "a", "b"],
        "scores": [10.0, -4.0, -2.0, -4.0],
        "luck": [3.0, -1.0, -1.0, -1.0],
    }
    adj = gr.adjusted_games([g], "luck")[0]
    assert adj["scores"] == [7.0, -3.0, -1.0, -3.0]
    assert gr.adjusted_games([g], None)[0]["scores"] == g["scores"]
    # mahjong's luck weight (the owner, 2026-12-06): the luck times the weight comes off
    assert gr.adjusted_games([g], "luck", 2.0)[0]["scores"] == [4.0, -2.0, 0.0, -2.0]
    v = gr.seat_variance([g], "luck", weight=2.0)
    assert v["margin_sd"] == pytest.approx(float(np.std([4.0, -2.0, 0.0, -2.0])))
    assert gr.zero_luck([g]) == {"1:0": [0.0, 0.0, 0.0, 0.0]}
    assert gr.pct(None) == "-" and gr.pct(0.1234) == "12 %"


def test_margin_update_rests_at_the_predicted_gap_and_moves_with_the_surprise() -> None:
    session, sigma = 443, 78.0
    scale = chess.POINTS_PER_Z * math.sqrt(session)
    # the other seats' adjusted differences equal what the gaps predict: no move
    res = [(o, 1.0, sigma * (2000.0 - o) / scale) for o in (1500.0, 1800.0, 2300.0)]
    assert gr.margin_update(2000.0, res, 1.9, session, sigma) == pytest.approx(2000.0)
    # one more point than predicted against each seat moves the rating up by 3 * step / sigma
    up = [(o, 1.0, d + 1.0) for o, _, d in res]
    assert gr.margin_update(2000.0, up, 1.9, session, sigma) == pytest.approx(
        2000.0 + 3 * 1.9 / sigma
    )
    # the matched step converges like deal_update with the same k at an even gap
    even = [(2000.0, 1.0, 0.0)]
    k = 100.0
    dwin = chess.deal_update(2000.0, [(2000.0, 1.0)], k=k, session=session) - 2000.0
    dmar = gr.margin_update(
        2000.0, [(2000.0, 1.0, 0.1)], gr.PDF0 * k / math.sqrt(session), session, sigma
    )
    # a small nudge of the rating changes both expected results at the same rate
    slope_win = (chess.deal_update(2001.0, [(2000.0, 1.0)], k=k, session=session) - 2001.0) - dwin
    slope_mar = (
        gr.margin_update(2001.0, even, gr.PDF0 * k / math.sqrt(session), session, sigma) - 2001.0
    ) - (gr.margin_update(2000.0, even, gr.PDF0 * k / math.sqrt(session), session, sigma) - 2000.0)
    assert slope_win == pytest.approx(slope_mar, rel=1e-3)
    assert dmar > 2000.0


def test_fit_on_synthetic_games_orders_the_bots_and_random_is_pinned() -> None:
    """Three bots of known strength on duplicate walls: the fit orders them, random sits at
    -750, and taking a luck term off that is a function of the wall changes nothing."""
    rng = np.random.default_rng(0)
    strength = {"random": -6.0, "mid": 0.0, "top": 6.0}
    games = []
    for a, b in gr.pairings(list(strength)):
        for w in range(60):
            wall_luck = rng.normal(0, 15, size=4)
            wall_luck -= wall_luck.mean()
            for r in range(4):
                names = [a, b, a, b][r:] + [a, b, a, b][:r]
                s = np.array([strength[n] for n in names])
                scores = s - s.mean() + wall_luck + rng.normal(0, 8, size=4)
                scores -= scores.mean()
                games.append(
                    {
                        "deal": f"{a}{b}:{w}",
                        "rotation": r,
                        "players": names,
                        "scores": [float(x) for x in scores],
                        "luck": [float(x) for x in wall_luck],
                    }
                )
    raw = gr.fit(gr.adjusted_games(games, None), gr.zero_luck(games), 265, 0)["ratings"]
    adj = gr.fit(gr.adjusted_games(games, "luck"), gr.zero_luck(games), 265, 0)["ratings"]
    assert raw["random"] == pytest.approx(-750, abs=1e-6)
    assert raw["random"] < raw["mid"] < raw["top"]
    assert adj["random"] < adj["mid"] < adj["top"]
    # the exact luck term removes noise: the gaps are better resolved, so wider on this scale
    assert adj["top"] - adj["random"] > raw["top"] - raw["random"]
    n = gr.session_for_top(adj, 265, 3000.0)
    # the session is a whole number of walls, so the top lands within a few points of 3000
    assert gr.rescale(adj["top"], 265, n) == pytest.approx(3000, abs=10)
    # seats swapped: each half (rotations 0 and 2; 1 and 3) is a pinned fit of its own, so the
    # same bot comes out the same in both within the halves' noise
    halves = gr.seat_swapped_fits(gr.adjusted_games(games, "luck"), 265, 0)
    for tag in ("A", "B"):
        r = halves[tag]["ratings"]
        assert r["random"] == pytest.approx(-750, abs=1e-6)
        assert r["random"] < r["mid"] < r["top"]
    gap = adj["top"] - adj["random"]
    for n in ("mid", "top"):
        a, b = halves["A"]["ratings"][n], halves["B"]["ratings"][n]
        assert a == pytest.approx(b, abs=gap / 4)
