"""Puzzle rating of a graded decision (plan Task 44): the rating at which a rung picks a
good-or-better move half the time.

Game-agnostic, as in big2 ``big2.teach.puzzle_elo``. For each rung, ``good_probs[rung]`` is the
probability that the rung's bot picks a move graded best or good (exact softmax for the
temperature rungs, a sample share for the others). A logistic curve in rating with a common
slope through those points gives the rating of probability 1/2: ``rating_r - logit(p_r) /
slope`` for each rung, averaged, kept inside the span of the rungs widened by ``margin``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

EPS = 0.02
#: Logistic slope per rating point when the pooled fit is not positive (1 logit per 150).
SLOPE = 1.0 / 150.0


def logit(p: float) -> float:
    """Log odds, with ``p`` kept away from 0 and 1."""
    p = min(1 - EPS, max(EPS, p))
    return math.log(p / (1 - p))


def decision_rating(
    good_probs: Mapping[str, float],
    rungs: Mapping[str, float],
    slope: float = SLOPE,
    margin: float = 300.0,
) -> float:
    """The puzzle rating of one decision from the rungs' good-or-better probabilities."""
    pts = [rungs[r] - logit(p) / slope for r, p in good_probs.items() if r in rungs]
    lo, hi = min(rungs.values()) - margin, max(rungs.values()) + margin
    return round(min(hi, max(lo, sum(pts) / len(pts))), 1)


def fit_slope(decisions: Sequence[Mapping[str, float]], rungs: Mapping[str, float]) -> float:
    """The common slope per rating point: the pooled within-decision least-squares slope of
    the rungs' logits on their rating (a decision whose probabilities all sit at the clamp
    adds nothing). Falls back to :data:`SLOPE` when the pooled slope is not positive."""
    num = den = 0.0
    for probs in decisions:
        names = [r for r in probs if r in rungs]
        xs = [rungs[r] for r in names]
        ys = [logit(probs[r]) for r in names]
        if len(names) < 2 or max(ys) - min(ys) < 1e-9:
            continue
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        num += sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
        den += sum((x - mx) ** 2 for x in xs)
    return num / den if den and num > 0 else SLOPE
