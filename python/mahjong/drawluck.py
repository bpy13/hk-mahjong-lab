"""Draw luck: every tile that could have been drawn, ranked by the network's value.

Plan 2026-11-16 Task 40b (the owner, 2026-12-02: "just lay out all the possible alternatives to
the one drawn or claimed, and rank them among the possible options"). At a wall draw (front
or replacement), the tiles the drawer could have drawn are the tiles hidden from them just
before it: :meth:`HkState.observation`'s ``unseen`` counts plus the tile drawn. Bonus tiles
are left out (the engine replaces them at once, so the draw that counts is the playing tile
that ends in the hand). For each such tile, :meth:`HkState.with_drawn` builds the same
position with that tile drawn (the real one goes back where it was hidden), and two values
of the hour-72 network (``runs/luckless48``) give the drawer's expected final points:

* ``head``: the exported ``final.mjnn`` value head, read in Rust from the drawer's own view
  (:func:`mahjong._core.net_values`; what ``leaf=value`` search uses). The run trained this
  head with an oracle input (opponents' hands, next wall tiles: ``oracle_baseline``); the
  export leaves that input out, so this head runs **without the oracle input it was trained
  with**.
* ``oracle``: the trainer checkpoint's critic (``final.pt``, PyTorch) with its oracle input,
  averaged over ``k`` re-deals of everything hidden from the drawer (the same seeds for
  every alternative): the critic as trained, the hidden tiles averaged out. Task 43 plans
  this critic for the luck term.
* ``distilled`` (Task 40e, when ``runs/p13_distill/value-distilled.mjnn`` exists): a value
  head on the same trunk, visible input only, trained to predict the ``oracle`` average
  (:mod:`mahjong.rl.distill_value`); read in Rust like ``head``.

For each value: **mean** = the value averaged over the alternatives, each weighted by its
count (the chance of drawing it, given what the drawer can see); **luck** of a tile = its
value minus that mean. The count-weighted luck sums to 0 (:func:`check_luck_sum`).

The values are estimates. :func:`playout_ranking` measures them: each alternative is played
to the end ``n`` times by the network at every seat (``temperature=1``, as in its
self-play), each time with everything hidden from the drawer re-dealt, and the mean points
rank the alternatives a third way (:func:`compare`).

Claims are not scored: an opponent's discard is their choice, not chance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from mahjong._core import (
    HkState,
    action_text,
    net_forward,
    net_inputs,
    net_values,
    play_to_end,
    playouts,
    tournament_wall,
)
from mahjong.hk import tile_chinese, tile_text

ROOT = Path(__file__).resolve().parents[2]
#: The hour-72 self-play network (Task 40's `net` rung) and its trainer checkpoint.
NET = str(ROOT / "runs" / "luckless48" / "final.mjnn")
CKPT = str(ROOT / "runs" / "luckless48" / "final.pt")
#: Task 40e: the value head distilled from the oracle average, visible input only
#: (``mahjong.rl.distill_value``; the policy of ``final.mjnn`` unchanged). A third value
#: wherever the file exists.
DISTILLED = str(ROOT / "runs" / "p13_distill" / "value-distilled.mjnn")
#: The values, as the page and the tables name them (``distilled`` only with its file).
POINT_METHODS = ("oracle",) + (("distilled",) if Path(DISTILLED).exists() else ())
#: Task 40f: ``policy`` (the main head's preference, a score not points) replaces ``head``.
#: Task 40g: ``distilled`` (the default ranking) first, so the rows come best distilled first.
METHODS = (("distilled",) if "distilled" in POINT_METHODS else ()) + ("policy", "oracle")
#: The value head's training scale (``sign(x) * ln(1 + |x| / 8)``, ``VALUE_LOG_SCALE``).
VALUE_LOG_SCALE = 8.0


def net_spec(net: str = NET, temperature: float | None = None) -> str:
    """The agent spec of ``net`` (raw, or sampled at ``temperature``)."""
    if temperature is None:
        return f"net:path={net}"
    return f"net:path={net},temperature={temperature:g}"


# ---------------------------------------------------------------------------
# The two values


def head_values(states: list[HkState], seat: int, net: str = NET) -> list[float]:
    """``seat``'s expected points in each state by the exported value head (no oracle)."""
    return [v[seat] for v in net_values(net, states)]


@lru_cache(maxsize=2)
def _critic(ckpt: str) -> Any:
    import torch

    from mahjong.rl.cnn import SuitCNN

    torch.set_num_threads(min(8, torch.get_num_threads()))
    net = SuitCNN.load(Path(ckpt))
    net.eval()
    if not net.cfg.oracle:
        raise ValueError(f"{ckpt} has no oracle critic")
    return net


def oracle_values(
    states: list[HkState], seat: int, k: int = 16, seed: int = 0, net: str = NET, ckpt: str = CKPT
) -> list[float]:
    """``seat``'s expected points in each state (``seat`` to act) by the checkpoint's critic
    with its oracle input, averaged over ``k`` re-deals of what is hidden from ``seat``
    (seeds ``seed .. seed + k - 1`` for every state)."""
    import torch

    critic = _critic(ckpt)
    # The trunk reads only the view of the player to act, the same in every re-deal: run it
    # once a state; only the oracle rows differ between re-deals.
    xb, _, (inp, olen) = net_inputs(net, states)
    x = torch.from_numpy(np.frombuffer(xb, dtype="<f4").reshape(len(states), inp).copy())
    rows = [s.determinize(seat, seed + j) for s in states for j in range(k)]
    _, ob, _ = net_inputs(net, rows)
    o = torch.from_numpy(np.frombuffer(ob, dtype="<f4").reshape(len(rows), olen).copy())
    with torch.no_grad():
        z = torch.cat([critic.trunk(x[lo : lo + 256]) for lo in range(0, len(states), 256)])
        v, _ = critic.critics(z.repeat_interleave(k, dim=0), o)
    y = v[:, 0].double().numpy()  # relative seat 0: the player to act
    pts = np.sign(y) * VALUE_LOG_SCALE * np.expm1(np.abs(y))
    return [float(m) for m in pts.reshape(len(states), k).mean(1)]


#: Task 40f: a declared win outranks every other reading of the policy.
WIN_SCORE = 2.0
#: Score of a win in the logit reading (``-ln P(discard)`` of a tile never discarded is far
#: below this).
WIN_LOGIT = 1e3


def policy_probs(states: list[HkState], net: str = NET) -> np.ndarray:
    """The network's policy in each state, ``(n, 134)``: a softmax over the legal action
    codes only (temperature 1), 0 elsewhere. Read from the view of the player to act."""
    xb, _, _ = net_inputs(net, states)
    yb, (_, out) = net_forward(net, xb)
    logits = np.frombuffer(yb, dtype="<f4").reshape(len(states), out)[:, :134].astype(float)
    probs = np.zeros_like(logits)
    for i, s in enumerate(states):
        legal = list(s.legal_actions())
        z = logits[i, legal]
        e = np.exp(z - z.max())
        probs[i, legal] = e / e.sum()
    return probs


def keep_scores(states: list[HkState], tiles: list[int], net: str = NET) -> dict[str, list[float]]:
    """How much the network wants to keep the drawn tile ``tiles[i]`` in ``states[i]``.
    ``keep``: a declared win (code 34) scores :data:`WIN_SCORE` plus its probability, else
    ``1 - P(discard the tile's type)`` (a kong of the tile is not a discard, so counts as
    keeping). ``logit``: the same on the log-odds scale, ``-ln P(discard)`` (a win
    :data:`WIN_LOGIT`), which does not saturate when the discard probability is near 0 or 1.
    Not points: only the ranking and its percentile mean anything."""
    p = policy_probs(states, net)
    keep, logit = [], []
    for i, t in enumerate(tiles):
        if p[i, 34] > 0:
            keep.append(WIN_SCORE + float(p[i, 34]))
            logit.append(WIN_LOGIT + float(p[i, 34]))
        else:
            d = float(p[i, t])
            keep.append(1.0 - d)
            logit.append(-math.log(max(d, 1e-12)))
    return {"keep": keep, "logit": logit}


def values(states: list[HkState], seat: int, k: int = 16, seed: int = 0) -> dict[str, list[float]]:
    """Every points value (:data:`POINT_METHODS`) of ``seat`` in each state."""
    out = {"oracle": oracle_values(states, seat, k, seed)}
    if "distilled" in POINT_METHODS:
        out["distilled"] = head_values(states, seat, DISTILLED)
    return out


# ---------------------------------------------------------------------------
# A hand to step through


@dataclass
class Hand:
    """A hand played to the end by one agent at every seat, kept as its actions."""

    source: dict[str, Any]
    rules: dict[str, Any]
    spec: str
    actions: list[int] = field(default_factory=list)

    def start(self) -> HkState:
        """The dealt state (before the first action)."""
        if self.source["kind"] == "ladder":
            wall = tournament_wall(self.source["seed"], self.source["deal"], **self.rules)
            return HkState.from_wall(wall, **self.rules)
        return HkState(self.source["seed"], **self.rules)

    def states(self) -> list[HkState]:
        """The state before each action, and the final one (``len(actions) + 1``)."""
        s = self.start()
        out = [s.copy()]
        for a in self.actions:
            s.apply(a)
            out.append(s.copy())
        return out


def new_hand(
    seed: int = 0,
    ladder: tuple[int, int] | None = None,
    spec: str | None = None,
    rules: dict[str, Any] | None = None,
) -> Hand:
    """Deals (``HkState(seed)``, or wall ``deal`` of a tournament with seed ``s`` for
    ``ladder=(s, deal)``: Task 40's ladder walls are ``"<s>:<deal>"``) and plays the hand to
    the end with ``spec`` (default the raw hour-72 network) at every seat."""
    rules = dict(rules or {})
    source: dict[str, Any] = (
        {"kind": "ladder", "seed": ladder[0], "deal": ladder[1]}
        if ladder is not None
        else {"kind": "seed", "seed": seed}
    )
    hand = Hand(source, rules, spec or net_spec())
    hand.actions = list(play_to_end(hand.start(), hand.spec, seed))
    return hand


def is_draw(state: HkState) -> bool:
    """Whether the player to act has just drawn from the wall (front or replacement)."""
    p = state.current_player()
    return p is not None and state.observation(p)["last_drawn"] is not None


def draw_pool(state: HkState) -> list[int]:
    """Counts (34 kinds) of the tiles the player to act could have drawn: hidden from them
    just before the draw, the real one included."""
    p = state.current_player()
    if p is None:
        raise ValueError("the hand is over")
    obs = state.observation(p)
    if obs["last_drawn"] is None:
        raise ValueError("the player to act has not just drawn")
    pool = list(obs["unseen"])
    pool[obs["last_drawn"]] += 1
    return pool


def tile_label(t: int) -> dict[str, Any]:
    """A tile as ``{tile, text, zh}``."""
    return {"tile": t, "text": tile_text(t), "zh": tile_chinese(t)}


def ranked(values: dict[int, float]) -> dict[int, int]:
    """Rank 1 = highest value; equal values share the better rank."""
    order = sorted(values, key=lambda t: -values[t])
    rank: dict[int, int] = {}
    for i, t in enumerate(order):
        rank[t] = rank[order[i - 1]] if i and values[t] == values[order[i - 1]] else i + 1
    return rank


def percentile(value: dict[int, float], count: dict[int, int], tile: int) -> float:
    """Percent of the count-weighted alternatives that ``tile`` beats (ties count half):
    100 = the best draw, 0 = the worst."""
    total = sum(count[t] for t in value)
    below = sum(count[t] for t in value if value[t] < value[tile])
    tied = sum(count[t] for t in value if value[t] == value[tile])
    return 100.0 * (below + 0.5 * tied) / total


def luck_table(
    tiles: list[int], count: dict[int, int], value: dict[str, dict[int, float]], drawn: int
) -> dict[str, Any]:
    """Rows (best first by the first method, ``distilled``) with each method's value, luck
    and rank; per method the count-weighted mean and the actual tile's rank and luck."""
    total = sum(count[t] for t in tiles)
    mean = {m: sum(count[t] * v[t] for t in tiles) / total for m, v in value.items()}
    rank = {m: ranked(v) for m, v in value.items()}
    first = next(iter(value))
    rows = []
    for t in sorted(tiles, key=lambda t: (rank[first][t], t)):
        r: dict[str, Any] = {
            **tile_label(t),
            "count": count[t],
            "chance": count[t] / total,
            "actual": t == drawn,
        }
        for m, v in value.items():
            r[f"value_{m}"] = v[t]
            r[f"luck_{m}"] = v[t] - mean[m]
            r[f"rank_{m}"] = rank[m][t]
            r[f"pct_{m}"] = percentile(v, count, t)
        rows.append(r)
    return {
        "pool": total,
        "kinds": len(tiles),
        "mean": mean,
        "actual": {
            m: {
                "rank": rank[m][drawn],
                "value": v[drawn],
                "luck": v[drawn] - mean[m],
                "percentile": percentile(v, count, drawn),
            }
            for m, v in value.items()
        },
        "rows": rows,
    }


def draw_luck(state: HkState, k: int = 16, seed: int = 0) -> dict[str, Any]:
    """Every tile the player to act could have drawn, with both values of the position
    after it (their expected final points), ranks and luck (value minus the count-weighted
    mean over the alternatives); ``actual`` the real draw's."""
    seat = state.current_player()
    assert seat is not None
    drawn = state.observation(seat)["last_drawn"]
    pool = draw_pool(state)
    tiles = [t for t in range(34) if pool[t] > 0]
    alts = [state.with_drawn(t) for t in tiles]
    if any(a is None for a in alts):
        raise RuntimeError("an alternative draw could not be built")
    vals = values(alts, seat, k, seed)  # type: ignore[arg-type]
    vals["policy"] = keep_scores(alts, tiles)["keep"]  # type: ignore[arg-type]
    value = {m: dict(zip(tiles, vals[m], strict=True)) for m in METHODS}
    return {
        "seat": seat,
        "drawn": tile_label(drawn),
        "k": k,
        **luck_table(tiles, {t: pool[t] for t in tiles}, value, drawn),
    }


def check_luck_sum(luck: dict[str, Any], method: str = "oracle") -> float:
    """The count-weighted mean luck over the alternatives (0 up to rounding)."""
    rows = luck["rows"]
    return float(
        sum(r["count"] * r[f"luck_{method}"] for r in rows) / sum(r["count"] for r in rows)
    )


def start_luck(state: HkState, n: int = 32, seed: int = 0, k: int = 16) -> dict[str, Any]:
    """The hand at the seat's first turn against ``n`` others: each a hand of the same size
    cut at random from the seat's tiles and those hidden from it (one of its tiles the
    draw, if the turn began with one), everything public unchanged
    (:meth:`HkState.with_hand`). Per method: value, rank among the ``n + 1`` hands and luck
    (value minus the other hands' mean, so 0 on average over deals)."""
    seat = state.current_player()
    assert seat is not None
    obs = state.observation(seat)
    hand = list(obs["hand"])
    drew = obs["last_drawn"] is not None
    pool = list(obs["unseen"])
    for t in hand:
        pool[t] += 1
    tiles = np.repeat(np.arange(34), pool)
    rng = np.random.default_rng(seed)
    samples: list[HkState] = []
    hands: list[list[int]] = []
    while len(samples) < n:
        cut = [int(t) for t in rng.choice(tiles, size=len(hand), replace=False)]
        alt = state.with_hand(cut, cut[0] if drew else None)
        if alt is not None:
            samples.append(alt)
            hands.append(sorted(cut))
    vals = values([state, *samples], seat, k, seed)
    out: dict[str, Any] = {
        "seat": seat,
        "hand": [tile_label(t) for t in hand],
        "of": n + 1,
        "k": k,
    }
    for m in POINT_METHODS:
        actual, others = vals[m][0], vals[m][1:]
        mean = float(np.mean(others))
        out[m] = {
            "value": actual,
            "mean": mean,
            "luck": actual - mean,
            "rank": 1 + sum(o > actual for o in others),
        }
    out["samples"] = sorted(
        (
            {
                "hand": " ".join(tile_text(t) for t in h),
                "tiles": h,
                **{m: vals[m][i + 1] for m in POINT_METHODS},
            }
            for i, h in enumerate(hands)
        ),
        key=lambda r: -r["oracle"],
    )
    return out


# ---------------------------------------------------------------------------
# Play-outs against the values


def spearman(a: list[float], b: list[float]) -> float:
    """Spearman's rank correlation (average ranks for ties); nan under 3 items or no
    spread."""
    if len(a) < 3:
        return math.nan

    def ranks(x: list[float]) -> np.ndarray:
        v = np.asarray(x, dtype=float)
        order = v.argsort(kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for u in np.unique(v):
            m = v == u
            r[m] = r[m].mean()
        return r

    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def playout_points(
    state: HkState, tiles: list[int], n: int = 32, seed: int = 0
) -> dict[int, list[int]]:
    """The drawer's points in ``n`` play-outs of each alternative draw (the network at
    temperature 1 at every seat, everything hidden from the drawer re-dealt each time, the
    same seeds for every alternative)."""
    seat = state.current_player()
    assert seat is not None
    spec = net_spec(NET, 1.0)
    pts: dict[int, list[int]] = {}
    for t in tiles:
        alt = state.with_drawn(t)
        assert alt is not None
        pts[t] = [p[seat] for p in playouts(alt, spec, n, seed)]
    return pts


def playout_ranking(
    state: HkState, n: int = 32, seed: int = 0, luck: dict[str, Any] | None = None
) -> dict[str, Any]:
    """:func:`playout_points` for every alternative, compared with both values."""
    luck = luck or draw_luck(state)
    return compare(luck, playout_points(state, [r["tile"] for r in luck["rows"]], n, seed))


def compare(luck: dict[str, Any], pts: dict[int, list[int]]) -> dict[str, Any]:
    """Both values of ``luck`` against play-out points per alternative.

    Per row: the play-out mean, its standard error, rank and luck (mean minus the
    count-weighted mean). Per method: Spearman (value against play-out mean, over the
    alternatives), the count-weighted mean absolute error and bias (value minus play-out
    mean), and the same error on luck (both centred, so a constant offset drops out).
    ``split_half``: the play-outs' own Spearman, first half of the hands against the
    second, the most that noise in the reference allows."""
    rows = luck["rows"]
    tiles = [r["tile"] for r in rows]
    mean = {t: float(np.mean(p)) for t, p in pts.items()}
    se = {
        t: float(np.std(p, ddof=1) / math.sqrt(len(p))) if len(p) > 1 else math.nan
        for t, p in pts.items()
    }
    w = {r["tile"]: r["count"] for r in rows}
    total = sum(w.values())
    po_mean = sum(w[t] * mean[t] for t in tiles) / total
    rank = ranked(mean)
    half = min(len(p) for p in pts.values()) // 2
    split = (
        spearman(
            [float(np.mean(pts[t][:half])) for t in tiles],
            [float(np.mean(pts[t][half : 2 * half])) for t in tiles],
        )
        if half
        else math.nan
    )
    out_rows = [
        {
            **r,
            "po_mean": mean[r["tile"]],
            "po_se": se[r["tile"]],
            "po_rank": rank[r["tile"]],
            "po_luck": mean[r["tile"]] - po_mean,
        }
        for r in rows
    ]
    methods = {}
    for m in luck["mean"]:
        if m == "policy":  # a preference score, not points: only the ranking compares
            methods[m] = {
                "spearman": spearman([r[f"value_{m}"] for r in rows], [mean[t] for t in tiles]),
                "mae": math.nan,
                "bias": math.nan,
                "luck_mae": math.nan,
            }
            continue
        methods[m] = {
            "spearman": spearman([r[f"value_{m}"] for r in rows], [mean[t] for t in tiles]),
            "mae": sum(w[r["tile"]] * abs(r[f"value_{m}"] - mean[r["tile"]]) for r in rows) / total,
            "bias": luck["mean"][m] - po_mean,
            "luck_mae": sum(
                w[r["tile"]] * abs(r[f"luck_{m}"] - (mean[r["tile"]] - po_mean)) for r in rows
            )
            / total,
        }
    drawn = next(r["tile"] for r in rows if r["actual"])
    return {
        "n": min(len(p) for p in pts.values()),
        "po_mean": po_mean,
        "split_half": split,
        "methods": methods,
        "actual": {"po_rank": rank[drawn], "po_luck": mean[drawn] - po_mean},
        "rows": out_rows,
    }


def action_tile(state: HkState, action: int | None) -> int | None:
    """The tile an action is about: the discard, the kong's tile, the lowest tile of a chow,
    the claimed discard for pung, kong and win on a discard; None for pass, self-drawn win
    and the end (action codes as ``mahjong_hk::Action::code``)."""
    if action is None:
        return None
    if action < 34:
        return action
    if 35 <= action < 69:
        return action - 35
    if 69 <= action < 103:
        return action - 69
    if 107 <= action < 134:
        return action - 107
    if action in (104, 105, 106):
        claim = state.observation(0)["claim"]
        return None if claim is None else int(claim[0])
    return None


def step_summary(state: HkState, action: int | None) -> dict[str, Any]:
    """One line of the hand: who acts, the phase, the action (``tile`` the tile it is
    about, :func:`action_tile`), whether it follows a draw."""
    p = state.current_player()
    drawn = None if p is None else state.observation(p)["last_drawn"]
    return {
        "tile": action_tile(state, action),
        "seat": p,
        "phase": state.phase(),
        "wall": state.observation(0)["wall_remaining"],
        "draw": drawn is not None,
        "drawn": None if drawn is None else tile_label(drawn),
        "action": None if action is None else action_text(action),
    }
