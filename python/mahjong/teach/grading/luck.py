"""Mahjong luck terms of a hand (plan 2026-11-16 Task 43): the deal and every wall draw.

The chance events of a hand are the deal and every wall draw (front draws and the replacement
draws after a kong or a bonus tile; the engine replaces bonus tiles at once, so the draw that
counts is the playing tile that ends in the hand). Claims and discards are decisions and get no
term. For each event the **luck** is a four-seat vector: the value of the position after the
event minus its mean over everything the event could have brought, as seen by the seat that
drew. The value is the distilled value head (Task 40e, ``runs/p13_distill/value-distilled.mjnn``;
The owner, 2026-12-03: "let's go with distilled to handle the luck estimation"), read from the
drawer's view and giving every seat's expected final points (:func:`mahjong._core.net_values`).

* **Draw** (:func:`draw_event`): the tiles the drawer could have drawn are the tiles hidden from
  them just before the draw (:func:`mahjong.drawluck.draw_pool`); the mean is weighted by each
  tile's count, which is the chance of drawing it given what the drawer sees. From the drawer's
  view the tile is uniform over that pool, so the term has mean zero whatever anyone plays.
* **Start** (:func:`start_event`): at a seat's first turn its concealed tiles (the first draw
  included when the turn began with one) are compared with ``n`` hands of the same size cut at
  random from its tiles and those hidden from it (:meth:`HkState.with_hand`), everything public
  unchanged; the mean over the samples stands in for the mean over every hand it could have been
  dealt. The first draw is folded into this term and not counted again.

Every term is centred over the four seats (the game is zero-sum). Centring and the count-weighted
mean are linear, so a term's expectation stays zero. A seat's luck for the hand is the sum of its
terms; its **margin** is its score minus that luck, and the chess-style rating
(:mod:`mahjong.teach.grading.chess`) reads the margins. The sampling noise of the start term
(``n`` samples) is small beside a hand's score (about 0.3 against a score SD near 55 points at
``n = 32``). Not covered: the faan of bonus tiles drawn (the value head sees them as declared
flowers, so a flower's worth is in the next draw's value, not in a term of its own).

Pure helpers (:func:`centred`, :func:`luck_from_values`, :func:`totals`) have no engine
dependency; :func:`hand_luck` takes a ``values`` function so tests can run it on a stand-in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from mahjong._core import HkState, net_values
from mahjong.drawluck import DISTILLED, draw_pool, is_draw

Values = Callable[[list[HkState]], list[list[float]]]
"""Each state's four-seat expected final points, read from the view of the player to act."""

SEATS = 4
START_SAMPLES = 32
"""Hands cut at random for the start term (:func:`start_event`)."""


def distilled_values(states: list[HkState]) -> list[list[float]]:
    """The distilled value head on each state (the luck term's value, Task 40e)."""
    return [list(v) for v in net_values(DISTILLED, states)]


def centred(v: Sequence[float]) -> list[float]:
    """``v`` minus its mean over the seats (so the four entries sum to zero)."""
    m = sum(v) / len(v)
    return [float(x) - m for x in v]


def luck_from_values(
    actual: Sequence[float], alternatives: Sequence[Sequence[float]], counts: Sequence[int]
) -> list[float]:
    """The centred luck of an event: ``actual`` (the value after what happened) minus the
    count-weighted mean of ``alternatives`` (the value after each thing that could have
    happened, the actual one among them). Weighted by ``counts``, the luck of the possible
    outcomes averages to exactly zero."""
    if len(alternatives) != len(counts) or not counts:
        raise ValueError("one count per alternative, at least one alternative")
    w = np.asarray(counts, dtype=float)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("counts must be non-negative and not all zero")
    a = np.asarray(alternatives, dtype=float)
    mean = (a * w[:, None]).sum(0) / w.sum()
    return centred(np.asarray(actual, dtype=float) - mean)


def draw_event(state: HkState, values: Values = distilled_values) -> dict[str, Any]:
    """The luck of the draw the player to act has just made: ``{"kind": "draw", "seat",
    "tile", "kinds" (tile kinds in the pool), "pool" (tiles in it), "luck": [4]}``."""
    seat = state.current_player()
    if seat is None or not is_draw(state):
        raise ValueError("the player to act has not just drawn")
    drawn = int(state.observation(seat)["last_drawn"])
    pool = draw_pool(state)
    tiles = [t for t in range(34) if pool[t] > 0]
    alts = [state.with_drawn(t) for t in tiles]
    if any(a is None for a in alts):
        raise RuntimeError("an alternative draw could not be built")
    vals = values(alts)  # type: ignore[arg-type]
    actual = vals[tiles.index(drawn)]
    return {
        "kind": "draw",
        "seat": seat,
        "tile": drawn,
        "kinds": len(tiles),
        "pool": int(sum(pool)),
        "luck": luck_from_values(actual, vals, [pool[t] for t in tiles]),
    }


def start_event(
    state: HkState, n: int = START_SAMPLES, seed: int = 0, values: Values = distilled_values
) -> dict[str, Any]:
    """The luck of the hand the player to act was dealt, measured at its first turn: its
    concealed tiles (the tile drawn this turn included) against ``n`` hands of the same size cut
    at random from those tiles and the tiles hidden from it; ``{"kind": "start", "seat", "of":
    n + 1, "luck": [4]}``."""
    seat = state.current_player()
    if seat is None or state.phase() != "turn":
        raise ValueError("the player to act is not on its turn")
    obs = state.observation(seat)
    hand = list(obs["hand"])
    drew = obs["last_drawn"] is not None
    pool = list(obs["unseen"])
    for t in hand:
        pool[t] += 1
    tiles = np.repeat(np.arange(34), pool)
    rng = np.random.default_rng(seed)
    samples: list[HkState] = []
    tries = 0
    while len(samples) < n:
        tries += 1
        if tries > 20 * n:
            raise RuntimeError("could not cut enough hands")
        cut = [int(t) for t in rng.choice(tiles, size=len(hand), replace=False)]
        alt = state.with_hand(cut, cut[0] if drew else None)
        if alt is not None:
            samples.append(alt)
    vals = values([state, *samples])
    return {
        "kind": "start",
        "seat": seat,
        "of": n + 1,
        "luck": luck_from_values(vals[0], vals[1:], [1] * n),
    }


def hand_luck(
    start: HkState,
    actions: Sequence[int],
    *,
    values: Values = distilled_values,
    n_start: int = START_SAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """Every luck term of a hand replayed from its dealt state ``start`` through ``actions``:
    one start term per seat at its first turn (the draw that began that turn folded in) and
    one draw term for every later wall draw. Returns ``{"events": [...], "totals": [4] (the
    seats' luck for the hand), "start": [4], "draws": [4], "n_draws"}``."""
    state = start.copy()
    events: list[dict[str, Any]] = []
    started: set[int] = set()
    step = 0
    while not state.is_terminal():
        seat = state.current_player()
        if seat is not None and state.phase() == "turn" and seat not in started:
            started.add(seat)
            events.append(start_event(state, n_start, seed * 1000 + step, values))
        elif seat is not None and is_draw(state):
            events.append(draw_event(state, values))
        if step >= len(actions):
            raise ValueError("the actions end before the hand does")
        state.apply(int(actions[step]))
        step += 1
    if step != len(actions):
        raise ValueError("actions left after the hand ended")
    return {
        "events": events,
        "totals": totals(events),
        "start": totals(e for e in events if e["kind"] == "start"),
        "draws": totals(e for e in events if e["kind"] == "draw"),
        "n_draws": sum(e["kind"] == "draw" for e in events),
    }


def totals(events: Any) -> list[float]:
    """The seats' summed luck over ``events``."""
    out = [0.0] * SEATS
    for e in events:
        for i, x in enumerate(e["luck"]):
            out[i] += float(x)
    return out


__all__ = [
    "SEATS",
    "START_SAMPLES",
    "Values",
    "centred",
    "distilled_values",
    "draw_event",
    "hand_luck",
    "luck_from_values",
    "start_event",
    "totals",
]
