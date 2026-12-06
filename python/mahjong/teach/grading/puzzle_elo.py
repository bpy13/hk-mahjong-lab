"""Puzzle rating of a graded decision (plan Tasks 44 and 44b): the rating at which a bot picks a
good-or-better move halfway between a random mover's chance and certainty.

For each rung, ``good_probs[rung]`` is the probability that the rung's bot picks a move graded
best or good. The rungs are put in rating order and their probabilities made non-decreasing
(an isotonic fit, which pools neighbours that a sample put out of order); the puzzle's rating is
where that line crosses the bar ``(1 + chance) / 2``, read linearly between the two neighbouring
rungs either side. ``chance`` is a random mover's probability, so a two-move puzzle with one
good move has its bar at 0.75, not at the 0.5 a coin already reaches (the guessing correction
of the three-parameter test-item model).

Task 44 used big2's ``decision_rating`` (``big2.teach.puzzle_elo``): a mean of
``rating - logit(p) / slope`` over the rungs, clamped. With mahjong's 11 rungs most of them
answer with p near 1, so 978 of 1,243 puzzles sat on the clamp (Task 47 review); this rule
replaced it here. Big 2 keeps its own copy.
"""

from __future__ import annotations

from collections.abc import Mapping


def isotonic(ys: list[float]) -> list[float]:
    """The closest non-decreasing sequence to ``ys`` (pool adjacent violators, equal weights)."""
    blocks: list[list[float]] = []  # [mean, count]
    for y in ys:
        blocks.append([y, 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, n2 = blocks.pop()
            m1, n1 = blocks.pop()
            blocks.append([(m1 * n1 + m2 * n2) / (n1 + n2), n1 + n2])
    return [m for m, n in blocks for _ in range(int(n))]


def crossing_rating(
    good_probs: Mapping[str, float], rungs: Mapping[str, float], chance: float = 0.0
) -> float:
    """The puzzle rating: where the rungs' good-or-better probability, in rating order and made
    non-decreasing, crosses ``(1 + chance) / 2``. A puzzle the weakest rung already solves gets
    that rung's rating (the floor); one the strongest rung does not solve gets the strongest
    rung's rating (the ceiling). Only rungs present in both mappings count."""
    pts = sorted((rungs[r], p) for r, p in good_probs.items() if r in rungs)
    xs = [x for x, _ in pts]
    fit = isotonic([p for _, p in pts])
    bar = (1.0 + chance) / 2
    if fit[0] >= bar:
        return round(xs[0], 1)
    if fit[-1] < bar:
        return round(xs[-1], 1)
    i = next(i for i, f in enumerate(fit) if f >= bar)
    x0, x1, f0, f1 = xs[i - 1], xs[i], fit[i - 1], fit[i]
    return round(x0 + (bar - f0) / (f1 - f0) * (x1 - x0), 1)
