"""Luck-removed rating of the app's bots from graded bot games (plan 2026-11-16 Task 43).

    python experiments/grading_rating.py estimate --walls 50
    python experiments/grading_rating.py play   --out runs/p13_grading --walls 50
    python experiments/grading_rating.py luck   --out runs/p13_grading
    python experiments/grading_rating.py report --out runs/p13_grading
    python experiments/grading_rating.py all    --out runs/p13_grading --walls 50

``play``: every pairing of the app's bots (:data:`BOTS`: random, easy, medium, hard, the old
expert, the hour-24 and hour-72 networks, the new expert ``k3-n128-fast-full``) plays
``--walls`` duplicate walls ABAB with four rotations a wall (Task 40's lineup, today's rule
defaults), every action recorded so the hand replays (``<out>/hands/<a>__<b>.jsonl``).
``luck``: the mahjong luck terms of every hand (:mod:`mahjong.teach.grading.luck`: the deal and
every draw valued by the distilled head) into ``<out>/luck/<a>__<b>.jsonl``, and Task 40's old
term (the mean points a seat over 4 self-play hands of the hour-72 network at temperature 1 on
the same wall) into ``<out>/oldluck/<a>__<b>.json`` for the comparison. ``report``: the
chess-style rating (:mod:`mahjong.teach.grading.chess`: random pinned at -750, the new term at
``--luck-weight``, default :data:`LUCK_WEIGHT`) with raw points, the old term and the new term;
the session length that puts the best bot near 3,000 (the owner, 2026-12-02); 95 % ranges by a
bootstrap over walls; the variance cut; the
seats-swapped check; hands for +-100; how a player's rating moves hand by hand under
``deal_update``. Writes ``report.md``, ``report.json`` and ``proposal.json`` (the rating part;
the grade lines wait on the owner's loss question of 2026-12-05).

Resumable: a hand already in its file is not replayed; a hand with a luck line is not valued
again. Worker processes come from ``HKQ_THREADS`` (default 8), one search thread each.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from mahjong.teach.grading import chess  # noqa: E402

SEED = 43
ROTATIONS = 4
LUCK_SEATINGS = 4  # Task 40's old term: self-play hands a wall
TOP_RATING = 3000.0
RESAMPLES = 200
LUCK_WEIGHT = 2.2
"""Mahjong's luck weight (the owner, 2026-12-06, Task 43 inbox: "b, same rule but can have adjustable
config based on nature of the game"): the least-squares weight of job 859's hands, because the
distilled head reads about half of a draw's real swing. The shared config's weight is 1."""
K = 100.0
K_PROVISIONAL = 400.0
PROVISIONAL_HANDS = 200
"""The hand-by-hand update (the owner, 2026-12-06, Task 43 inbox, option a): wins and losses on the
luck-adjusted result against each other seat, k = 100, k = 400 for a player's first 200 hands."""

#: The app's bots (Task 43: "rate every app bot"); the new expert is the owner's Task 39 choice.
BOTS: dict[str, str] = {
    "random": "random",
    "easy": "efficiency",
    "medium": "defensive",
    "hard": "value",
    "expert-old": "pimc:samples=96,candidates=4",
    "net-h24": "net:path=runs/luckless/final.mjnn",
    "net": "net:path=runs/luckless48/final.mjnn",
    "expert": (
        "netsearch:path=runs/luckless48/final.mjnn,candidates=3,samples=128,rollout=fast,"
        "belief=models/belief-order.mjnn,weights=1,threads=1"
    ),
}
#: More bots for Task 41's rungs (the expert knee, temperature probes): a JSON file of name -> spec
#: named by this variable. An environment variable, not a call, so the worker processes see it.
EXTRA_BOTS_ENV = "GRADING_EXTRA_BOTS"
if os.environ.get(EXTRA_BOTS_ENV):
    BOTS.update(json.loads(Path(os.environ[EXTRA_BOTS_ENV]).read_text(encoding="utf-8")))
OLD_LUCK_SPEC = "net:path=runs/luckless48/final.mjnn,temperature=1"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def threads() -> int:
    return max(1, int(os.environ.get("HKQ_THREADS", "8")))


def rules_kwargs() -> dict[str, Any]:
    from mahjong.hk import Rules

    return Rules().kwargs()


def pairings(bots: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(bots) for b in bots[i + 1 :]]


def pair_seed(a: str, b: str) -> int:
    return SEED * 1_000_000_000 + (zlib.crc32(f"{a}|{b}".encode()) % 1_000_000) * 1000


def hand_seed(a: str, b: str, wall: int, rotation: int) -> int:
    return (pair_seed(a, b) + wall) * 10 + rotation


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def hand_key(h: dict[str, Any]) -> tuple[str, int]:
    return (h["deal"], h["rotation"])


# -- play ---------------------------------------------------------------------------------


def play_hand(a: str, b: str, wall: int, rotation: int) -> dict[str, Any]:
    """One hand of wall ``wall`` of the pairing: ABAB rotated ``rotation`` seats, each seat's bot
    choosing move by move (``agent_action``), every action kept."""
    from mahjong._core import HkState, agent_action, tournament_wall

    rules = rules_kwargs()
    names = [a, b, a, b]
    names = names[rotation:] + names[:rotation]
    seed = pair_seed(a, b)
    state = HkState.from_wall(tournament_wall(seed, wall, **rules), **rules)
    hs = hand_seed(a, b, wall, rotation)
    actions: list[int] = []
    t0 = time.perf_counter()
    while not state.is_terminal():
        seat = state.current_player()
        assert seat is not None
        action = int(agent_action(state, BOTS[names[seat]], hs * 1000 + len(actions)))
        state.apply(action)
        actions.append(action)
    res = state.result()
    assert res is not None
    return {
        "deal": f"{seed}:{wall}",
        "pair": [a, b],
        "wall": wall,
        "rotation": rotation,
        "players": names,
        "scores": [float(x) for x in res["deltas"]],
        "winners": [w["seat"] for w in res["wins"]],
        "actions": actions,
        "seconds": round(time.perf_counter() - t0, 3),
    }


def _play_block(job: tuple[str, str, list[tuple[int, int]]]) -> list[dict[str, Any]]:
    a, b, todo = job
    return [play_hand(a, b, w, r) for w, r in todo]


def stage_play(
    out: Path, walls: int, bots: list[str], pairs: list[tuple[str, str]] | None = None
) -> None:
    jobs = []
    for a, b in pairs if pairs is not None else pairings(bots):
        done = {hand_key(h) for h in read_jsonl(out / "hands" / f"{a}__{b}.jsonl")}
        seed = pair_seed(a, b)
        todo = [
            (w, r) for w in range(walls) for r in range(ROTATIONS) if (f"{seed}:{w}", r) not in done
        ]
        # blocks of two walls, so the slow pairings spread over the workers
        for lo in range(0, len(todo), 2 * ROTATIONS):
            jobs.append((a, b, todo[lo : lo + 2 * ROTATIONS]))
    # the costly bots first, so the tail of the run is short
    cost = {"expert": 4, "expert-old": 2, "expert-knee": 2}
    jobs.sort(key=lambda j: -(cost.get(j[0], 1) + cost.get(j[1], 1)))
    n_hands = sum(len(j[2]) for j in jobs)
    log(f"play: {n_hands} hands in {len(jobs)} blocks ({threads()} workers)")
    t0 = time.perf_counter()
    done_hands = 0
    with ProcessPoolExecutor(threads()) as pool:
        for rows in pool.map(_play_block, jobs):
            if rows:
                a, b = rows[0]["pair"]
                append_jsonl(out / "hands" / f"{a}__{b}.jsonl", rows)
            done_hands += len(rows)
            if done_hands % 200 < len(rows) or done_hands == n_hands:
                log(f"  {done_hands}/{n_hands} hands, {time.perf_counter() - t0:.0f} s")
    log(f"play done in {time.perf_counter() - t0:.0f} s")


# -- luck ---------------------------------------------------------------------------------


def luck_of(h: dict[str, Any]) -> dict[str, Any]:
    from mahjong._core import HkState, tournament_wall
    from mahjong.teach.grading import luck as L

    rules = rules_kwargs()
    seed, wall = h["deal"].split(":")
    start = HkState.from_wall(tournament_wall(int(seed), int(wall), **rules), **rules)
    t0 = time.perf_counter()
    a, b = h["pair"]
    res = L.hand_luck(start, h["actions"], seed=hand_seed(a, b, h["wall"], h["rotation"]))
    return {
        "deal": h["deal"],
        "rotation": h["rotation"],
        "luck": [round(x, 4) for x in res["totals"]],
        "start": [round(x, 4) for x in res["start"]],
        "draws": [round(x, 4) for x in res["draws"]],
        "n_draws": res["n_draws"],
        "seconds": round(time.perf_counter() - t0, 3),
    }


def _luck_block(
    job: tuple[str, str, list[dict[str, Any]]],
) -> tuple[str, str, list[dict[str, Any]]]:
    a, b, hands = job
    return a, b, [luck_of(h) for h in hands]


def _old_luck(job: tuple[str, str, int]) -> tuple[str, str, dict[str, list[float]]]:
    """Task 40's term for every wall of the pairing: the mean points a seat over
    :data:`LUCK_SEATINGS` self-play hands of the hour-72 network at temperature 1."""
    from mahjong._core import tournament_hands

    a, b, walls = job
    seed = pair_seed(a, b)
    sums: dict[str, list[float]] = {}
    count: dict[str, int] = {}
    for h in tournament_hands([OLD_LUCK_SPEC] * 4, walls, seed, LUCK_SEATINGS, **rules_kwargs()):
        key = f"{seed}:{h['wall']}"
        acc = sums.setdefault(key, [0.0] * 4)
        for s in range(4):
            acc[s] += h["points"][s]
        count[key] = count.get(key, 0) + 1
    return a, b, {k: [x / count[k] for x in acc] for k, acc in sums.items()}


def stage_luck(
    out: Path,
    bots: list[str],
    old: bool = True,
    pairs: list[tuple[str, str]] | None = None,
) -> None:
    jobs = []
    old_jobs = []
    for a, b in pairs if pairs is not None else pairings(bots):
        hands = read_jsonl(out / "hands" / f"{a}__{b}.jsonl")
        done = {hand_key(h) for h in read_jsonl(out / "luck" / f"{a}__{b}.jsonl")}
        todo = [h for h in hands if hand_key(h) not in done]
        for lo in range(0, len(todo), 8):
            jobs.append((a, b, todo[lo : lo + 8]))
        if old and hands and not (out / "oldluck" / f"{a}__{b}.json").exists():
            old_jobs.append((a, b, 1 + max(h["wall"] for h in hands)))
    n = sum(len(j[2]) for j in jobs)
    log(f"luck: {n} hands to value, old term for {len(old_jobs)} pairings ({threads()} workers)")
    t0 = time.perf_counter()
    done_n = 0
    with ProcessPoolExecutor(threads()) as pool:
        for a, b, rows in pool.map(_luck_block, jobs):
            append_jsonl(out / "luck" / f"{a}__{b}.jsonl", rows)
            done_n += len(rows)
            if done_n % 400 < len(rows) or done_n == n:
                log(f"  {done_n}/{n} hands, {time.perf_counter() - t0:.0f} s")
        for a, b, lk in pool.map(_old_luck, old_jobs):
            (out / "oldluck").mkdir(parents=True, exist_ok=True)
            (out / "oldluck" / f"{a}__{b}.json").write_text(json.dumps(lk), encoding="utf-8")
            log(f"  old term: {a} vs {b}, {len(lk)} walls")
    log(f"luck done in {time.perf_counter() - t0:.0f} s")


# -- report -------------------------------------------------------------------------------


def load(out: Path, bots: list[str]) -> dict[str, Any]:
    """Every hand with its luck terms: ``games`` (chess shape plus ``rotation``, ``luck``) and
    ``old`` (deal -> Task 40's term)."""
    games: list[dict[str, Any]] = []
    old: dict[str, list[float]] = {}
    seconds = {"play": 0.0, "luck": 0.0}
    for a, b in pairings(bots):
        lk = {hand_key(r): r for r in read_jsonl(out / "luck" / f"{a}__{b}.jsonl")}
        for h in read_jsonl(out / "hands" / f"{a}__{b}.jsonl"):
            r = lk.get(hand_key(h))
            if r is None:
                continue
            games.append(
                {
                    "deal": h["deal"],
                    "rotation": h["rotation"],
                    "players": h["players"],
                    "scores": h["scores"],
                    "luck": r["luck"],
                    "luck_start": r["start"],
                    "luck_draws": r["draws"],
                    "n_draws": r["n_draws"],
                }
            )
            seconds["play"] += h["seconds"]
            seconds["luck"] += r["seconds"]
        p = out / "oldluck" / f"{a}__{b}.json"
        if p.exists():
            old.update(json.loads(p.read_text(encoding="utf-8")))
    return {"games": games, "old": old, "seconds": seconds}


def adjusted_games(
    games: list[dict[str, Any]], key: str | None, weight: float = 1.0
) -> list[dict[str, Any]]:
    """The games with each seat's luck (``key``: ``luck``, ``luck_start``, ``luck_draws``; None
    = raw points) times ``weight`` already taken off its score, so the chess fit sees a zero
    luck term. The new term differs hand by hand (it follows the draws), where :mod:`chess`
    keys luck by deal."""
    out = []
    for g in games:
        lk = g[key] if key else [0.0] * 4
        out.append({**g, "scores": [s - weight * x for s, x in zip(g["scores"], lk, strict=True)]})
    return out


def zero_luck(games: list[dict[str, Any]]) -> dict[str, list[float]]:
    return {g["deal"]: [0.0] * 4 for g in games}


def fit(
    games: list[dict[str, Any]],
    luck: dict[str, list[float]],
    session: int,
    resamples: int,
    zero: str = "random",
) -> dict[str, Any]:
    pairs = chess.pair_diffs(games, luck, 1.0)
    r = chess.fit_ratings(pairs, zero, session, chess.RANDOM_RATING)
    ci = chess.bootstrap(
        games,
        luck,
        zero,
        session,
        1.0,
        resamples=resamples,
        seed=SEED,
        zero_value=chess.RANDOM_RATING,
    )
    return {"ratings": r, "range95": ci, "pairs": pairs}


def rescale(r: float, session_from: int, session_to: int) -> float:
    """A chess-style rating at another session length: the gap to the pinned random rating
    grows with the square root of the length."""
    return chess.RANDOM_RATING + (r - chess.RANDOM_RATING) * math.sqrt(session_to / session_from)


def session_for_top(ratings: dict[str, float], session: int, top_rating: float) -> int:
    """The session length that puts the best bot at ``top_rating``."""
    best = max(ratings.values())
    return int(
        round(session * ((top_rating - chess.RANDOM_RATING) / (best - chess.RANDOM_RATING)) ** 2)
    )


def hands_for_half_width(session: int, half_width: float = 100.0) -> int:
    """Hands whose mean adjusted result pins a player's rating within ``half_width`` (95 %):
    the gap to a known opponent is ``POINTS_PER_Z * sqrt(session) * mu / sigma`` and ``mu /
    sigma`` from ``n`` hands has standard error ``1 / sqrt(n)``."""
    return int(math.ceil((1.96 * chess.POINTS_PER_Z * math.sqrt(session) / half_width) ** 2))


def luck_checks(games: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean luck (new term) by seat and by bot with standard errors: both should be 0 within
    noise (the term's mean is zero whatever the seat or the player)."""
    by_seat: dict[int, list[float]] = {s: [] for s in range(4)}
    by_bot: dict[str, list[float]] = {}
    for g in games:
        for s, (n, x) in enumerate(zip(g["players"], g["luck"], strict=True)):
            by_seat[s].append(x)
            by_bot.setdefault(n, []).append(x)

    def row(v: list[float]) -> dict[str, float]:
        a = np.asarray(v)
        return {
            "mean": float(a.mean()),
            "se": float(a.std(ddof=1) / math.sqrt(len(a))),
            "sd": float(a.std(ddof=1)),
            "n": len(a),
        }

    return {
        "by_seat": {str(s): row(v) for s, v in by_seat.items()},
        "by_bot": {n: row(v) for n, v in by_bot.items()},
    }


def seat_variance(
    games: list[dict[str, Any]],
    key: str | None,
    old: dict[str, list[float]] | None = None,
    weight: float = 1.0,
) -> dict[str, float]:
    """SD of a seat's score with the given luck (times ``weight``) taken off, over every seat of
    every game, and the cut against the raw score variance."""
    raw, adj = [], []
    for g in games:
        if old is not None:
            lk = old.get(g["deal"])
            if lk is None:
                continue
        else:
            lk = g[key] if key else [0.0] * 4
        for s, x in zip(g["scores"], lk, strict=True):
            raw.append(s)
            adj.append(s - weight * x)
    r, a = np.asarray(raw), np.asarray(adj)
    return {
        "seats": len(r),
        "score_sd": float(r.std()),
        "margin_sd": float(a.std()),
        "cut": float(1 - a.var() / r.var()),
    }


def best_weight(games: list[dict[str, Any]]) -> float:
    """The luck weight that would cut the seat-score variance most (least squares of score on
    luck); 1 means the term is on the right scale, above 1 that the value head is compressed."""
    x = np.asarray([lk for g in games for lk in g["luck"]], dtype=float)
    y = np.asarray([s for g in games for s in g["scores"]], dtype=float)
    return float(np.dot(x, y) / np.dot(x, x))


def safe_cut(p_raw: chess.PairDiffs, p_adj: chess.PairDiffs) -> float | None:
    """:func:`chess.variance_cut`, ``None`` where the raw difference never varied."""
    if float(np.var(p_raw.values())) == 0.0:
        return None
    return chess.variance_cut(p_raw, p_adj)


def pct(x: float | None, digits: int = 0) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f} %"


PDF0 = 1 / math.sqrt(2 * math.pi)
"""Slope of the normal win chance at an even gap: the margin step that converges as fast as
``deal_update`` with ``k`` is ``PDF0 * k / sqrt(session)``."""


def margin_update(
    rating: float,
    results: Sequence[tuple[float, float, float]],
    step: float,
    session: int,
    sigma: float,
) -> float:
    """Trial form of the hand-by-hand update (not in the shared :mod:`chess` config): the rating
    moves by ``step`` times, summed over the other seats, the standardised adjusted difference
    ``d / sigma`` minus the gap the two ratings predict for it. Its fixed point is the fitted
    rating (the fit is defined by ``mu / sigma``), where :func:`chess.deal_update` settles where
    the per-hand win share equals the session model's one-hand chance."""
    scale = chess.POINTS_PER_Z * math.sqrt(session)
    return rating + step * sum(d / sigma - (rating - o) / scale for o, _, d in results)


def update_paths(
    games: list[dict[str, Any]],
    ratings: dict[str, float],
    name: str,
    session: int,
    ks: list[float],
    sigma: float,
) -> dict[str, Any]:
    """How ``name``'s rating moves hand by hand against the fitted ratings of its opponents,
    from 1500 and from its own fitted rating: the rating after 10, 50, 100, 200, 500 and all
    hands, the standard deviation of the second half of the path from the fitted start (the
    jitter a steady player sees), and the hands until the path from 1500 first crosses halfway
    to the fitted rating. Two forms for each ``k``: :func:`chess.deal_update` (win / draw / loss
    against each other seat) and :func:`margin_update` at the matched step. The hands come in
    a seeded random order (as a player meets opponents), not grouped by pairing as the files
    hold them."""
    seq = [g for g in games if name in g["players"]]
    seq.sort(key=lambda g: (g["deal"], g["rotation"]))
    np.random.default_rng(SEED).shuffle(seq)
    results: list[list[tuple[float, float, float]]] = []
    for g in seq:
        for i, n in enumerate(g["players"]):
            if n != name:
                continue
            mine = g["scores"][i]
            results.append(
                [
                    (ratings[o], 1.0 if mine > sc else 0.5 if mine == sc else 0.0, mine - sc)
                    for j, (o, sc) in enumerate(zip(g["players"], g["scores"], strict=True))
                    if j != i and o != name
                ]
            )
    target = ratings[name]
    out: dict[str, Any] = {"hands": len(results), "fitted": target, "sigma": sigma, "paths": {}}
    marks = [10, 50, 100, 200, 500, len(results)]
    Results = list[tuple[float, float, float]]
    for k in ks:
        step = k / math.sqrt(session)

        def win_loss(r: float, res: Results, k: float = k) -> float:
            return chess.deal_update(r, [(o, s) for o, s, _ in res], k=k, session=session)

        def margin(r: float, res: Results, step: float = step) -> float:
            return margin_update(r, res, PDF0 * step, session, sigma)

        forms: dict[str, Callable[[float, Results], float]] = {
            "win_loss": win_loss,
            "margin": margin,
        }
        for form, upd in forms.items():
            path_1500 = [1500.0]
            path_fit = [target]
            for res in results:
                path_1500.append(upd(path_1500[-1], res))
                path_fit.append(upd(path_fit[-1], res))
            half = next(
                (i for i, r in enumerate(path_1500) if abs(r - target) <= abs(1500 - target) / 2),
                None,
            )
            second = np.asarray(path_fit[len(path_fit) // 2 :])
            out["paths"][f"{k}/{form}"] = {
                "k": k,
                "form": form,
                "step": step if form == "win_loss" else PDF0 * step,
                "from_1500": {str(m): round(path_1500[min(m, len(path_1500) - 1)]) for m in marks},
                "from_fitted_sd": float(second.std()),
                "from_fitted_mean": float(second.mean()),
                "from_fitted_end": round(path_fit[-1]),
                "hands_to_halfway": half,
                "largest_move": float(np.abs(np.diff(path_1500)).max()),
            }
    return out


def seat_swapped_fits(
    games: list[dict[str, Any]], session: int, resamples: int
) -> dict[str, dict[str, Any]]:
    """The equal-players check: the hands of rotations 0 and 2 (``"A"``) and of 1 and 3
    (``"B"``) fitted apart, random pinned in each (:func:`fit`). Between the halves every
    pairing's two bots swap seat pairs, so the two fits should agree within their ranges."""
    return {
        tag: fit(
            [g for g in games if g["rotation"] % 2 == parity], zero_luck(games), session, resamples
        )
        for tag, parity in (("A", 0), ("B", 1))
    }


def stage_report(out: Path, bots: list[str], resamples: int, weight: float = LUCK_WEIGHT) -> str:
    data = load(out, bots)
    games, old = data["games"], data["old"]
    if not games:
        sys.exit("no hands with luck terms yet")
    log(f"report: {len(games)} hands, {len({g['deal'] for g in games})} walls")
    base = chess.SESSION_DEALS
    fits = {
        "raw": fit(adjusted_games(games, None), zero_luck(games), base, resamples),
        "new": fit(adjusted_games(games, "luck", weight), zero_luck(games), base, resamples),
        "new_w1": fit(adjusted_games(games, "luck"), zero_luck(games), base, 0),
        "start_only": fit(adjusted_games(games, "luck_start", weight), zero_luck(games), base, 0),
        "draws_only": fit(adjusted_games(games, "luck_draws", weight), zero_luck(games), base, 0),
    }
    with_old = [g for g in games if g["deal"] in old]
    if with_old:
        fits["old"] = fit(with_old, old, base, resamples)
    session = session_for_top(fits["new"]["ratings"], base, TOP_RATING)
    top = max(fits["new"]["ratings"], key=lambda n: fits["new"]["ratings"][n])
    order = sorted(bots, key=lambda n: fits["new"]["ratings"][n])

    # seats swapped: the hands of rotations 0 and 2 (half A) and of 1 and 3 (half B) fitted
    # apart, random pinned in each; between the halves every pairing's two bots swap seat pairs,
    # so equal play must come out equal. (Tagging names `/A` and `/B` in one fit does not work:
    # the A games and the B games never meet, and the unpinned half floats free of the pin.)
    luck_games = adjusted_games(games, "luck", weight)
    by_deal: dict[str, list[dict[str, Any]]] = {}
    for g in luck_games:
        by_deal.setdefault(g["deal"], []).append(g)
    half_fits = seat_swapped_fits(luck_games, base, max(resamples // 2, 20))

    # variance cut per pairing, and the per-hand check of the session model: the share of seat
    # pairs where `a`'s adjusted result beat `b`'s (ties half) against `deal_expected` from the
    # fitted gap (what the app's hand-by-hand update assumes; the same at any session length)
    raw_pairs = fits["raw"]["pairs"]
    new_ratings = fits["new"]["ratings"]
    cuts = []
    for key, p in sorted(fits["new"]["pairs"].items()):
        d = p.values()
        row = {
            "a": key[0],
            "b": key[1],
            "walls": len(p.by_deal),
            "hands": len(p.values()) // 2,
            "win_share": float(np.mean((d > 0) + 0.5 * (d == 0))),
            "model_share": chess.deal_expected(new_ratings[key[0]], new_ratings[key[1]], base),
            "sd_raw": float(np.std(raw_pairs[key].values(), ddof=1)),
            "sd_new": float(np.std(p.values(), ddof=1)),
            "cut_new": safe_cut(raw_pairs[key], p),
            "cut_old": safe_cut(raw_pairs[key], fits["old"]["pairs"][key])
            if "old" in fits and key in fits["old"]["pairs"]
            else None,
        }
        cuts.append(row)

    ks = [20.0, 100.0, 400.0]
    # one SD for the app's margin form: the adjusted seat difference pooled over every pairing
    sigma = float(np.concatenate([p.values() for p in fits["new"]["pairs"].values()]).std())
    paths = {
        n: update_paths(
            luck_games,
            {m: rescale(r, base, session) for m, r in new_ratings.items()},
            n,
            session,
            ks,
            sigma,
        )
        for n in ("net", "medium")
        if n in bots
    }

    n_hands = {n: sum(n in g["players"] for g in games) for n in bots}
    table = []
    for n in order:
        r = fits["new"]["ratings"][n]
        lo, hi = fits["new"]["range95"].get(n, (r, r))
        table.append(
            {
                "name": n,
                "spec": BOTS[n],
                "hands": n_hands[n],
                "rating": round(rescale(r, base, session)),
                "range95": [round(rescale(lo, base, session)), round(rescale(hi, base, session))],
                "rating_265": round(r),
                "rating_w1_265": round(fits["new_w1"]["ratings"][n]),
                "raw_265": round(fits["raw"]["ratings"][n]),
                "old_265": round(fits["old"]["ratings"][n]) if "old" in fits else None,
                "start_only_265": round(fits["start_only"]["ratings"][n]),
                "draws_only_265": round(fits["draws_only"]["ratings"][n]),
                "half_a": round(rescale(half_fits["A"]["ratings"][n], base, session)),
                "half_b": round(rescale(half_fits["B"]["ratings"][n], base, session)),
                "half_a_range95": [
                    round(rescale(x, base, session))
                    for x in half_fits["A"]["range95"].get(n, (math.nan, math.nan))
                ],
                "half_b_range95": [
                    round(rescale(x, base, session))
                    for x in half_fits["B"]["range95"].get(n, (math.nan, math.nan))
                ],
                "hands_for_100_from_range": int(
                    math.ceil(n_hands[n] * ((hi - lo) / 2 * math.sqrt(session / base) / 100) ** 2)
                ),
            }
        )
    var = {
        "raw": seat_variance(games, None),
        "new": seat_variance(games, "luck", weight=weight),
        "new_w1": seat_variance(games, "luck"),
        "start_only": seat_variance(games, "luck_start", weight=weight),
        "draws_only": seat_variance(games, "luck_draws", weight=weight),
    }
    if with_old:
        var["old"] = seat_variance(with_old, None, old)
        var["raw_on_old_walls"] = seat_variance(with_old, None)
    res: dict[str, Any] = {
        "task": "Task 43: the luck estimate and the luck-removed rating",
        "date": time.strftime("%Y-%m-%d"),
        "hands": len(games),
        "walls": len(by_deal),
        "n_draws_mean": float(np.mean([g["n_draws"] for g in games])),
        "thread_hours": {k: round(v / 3600, 2) for k, v in data["seconds"].items()},
        "luck": {
            "value": "runs/p13_distill/value-distilled.mjnn (Task 40e), the drawer's view, "
            "all four seats",
            "events": "the deal (each seat at its first turn, 32 sampled hands) and every wall "
            "draw after it (count-weighted mean over the unseen pool); terms centred over the "
            "seats",
            "weight": weight,
            "best_weight": best_weight(games),
            "checks": luck_checks(games),
        },
        "chess": {
            "zero": "random",
            "zero_rating": chess.RANDOM_RATING,
            "points_per_z": chess.POINTS_PER_Z,
            "base_session_walls": base,
            "session_walls": session,
            "top": top,
            "top_rating": TOP_RATING,
            "hands_for_100": hands_for_half_width(session),
            "hands_for_300": hands_for_half_width(session, 300),
            "hands_for_100_raw_scale": hands_for_half_width(
                session_for_top(fits["raw"]["ratings"], base, TOP_RATING)
            ),
            "session_walls_raw": session_for_top(fits["raw"]["ratings"], base, TOP_RATING),
            "session_walls_old": session_for_top(fits["old"]["ratings"], base, TOP_RATING)
            if "old" in fits
            else None,
            "session_walls_w1": session_for_top(fits["new_w1"]["ratings"], base, TOP_RATING),
        },
        "bots": table,
        "variance": var,
        "pairings": cuts,
        "update": paths,
    }
    (out / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = markdown(res)
    (out / "report.md").write_text(md, encoding="utf-8")
    proposal = {
        "task": 43,
        "status": {
            "rating": "decided (the owner, 2026-12-06, Task 43 inbox): option b, the session that "
            "puts the best bot at 3,000 with mahjong's own luck weight (the rule shared by every "
            "game, its settings per game); option a, wins and losses on the luck-adjusted result "
            "against each seat, k 100, k 400 for the first 200 hands",
            "lines": "Task 43b (the owner's rule of 2026-12-05: the best bot picks, the stable "
            "search prices, loss never below 0)",
        },
        "trivial": None,
        "lines": None,
        "accuracy_s": None,
        "luck": {**res["luck"], "checks": None},
        "rating": {
            "model": "chess-style (mahjong.teach.grading.chess): adjusted result = points - "
            "luck_weight x luck; session win chance Phi(sqrt(N) mu / sigma); 400 points = 10:1",
            "zero": "random",
            "zero_rating": chess.RANDOM_RATING,
            "session_walls": session,
            "luck_weight": weight,
            "update_form": "win_loss (chess.deal_update, the shared config): 1 / 0.5 / 0 against "
            "each other seat on the luck-adjusted result (points - luck_weight * luck)",
            "k": K,
            "step_per_hand": K / math.sqrt(session),
            "k_provisional": {
                "k": K_PROVISIONAL,
                "hands": PROVISIONAL_HANDS,
                "step_per_hand": K_PROVISIONAL / math.sqrt(session),
            },
            "sigma_pooled": sigma,
            "hands_for_pm100": hands_for_half_width(session),
            "display": "max(0, rating)",
        },
        "bots": {t["name"]: {"rating": t["rating"], "range95": t["range95"]} for t in table},
    }
    # Task 43b's keys (experiments/grading_lines.py) survive a rerun of the rating report
    path = out / "proposal.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("lines") is not None:
            for k, v in old.items():
                if k not in proposal or proposal[k] is None:
                    proposal[k] = v
            proposal["status"]["lines"] = old["status"]["lines"]
    path.write_text(json.dumps(proposal, indent=1), encoding="utf-8")
    return md


def row(*cells: Any) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def markdown(res: dict[str, Any]) -> str:
    c, v, th = res["chess"], res["variance"], res["thread_hours"]
    old_note = f", Task 40's term {c['session_walls_old']}" if c.get("session_walls_old") else ""
    lines = [
        f"# {res['task']} ({res['date']})",
        "",
        f"{res['hands']} hands on {res['walls']} walls, ABAB with four rotations a wall; "
        f"{res['n_draws_mean']:.1f} draw terms a hand after the four start terms; "
        f"{th['play']} thread-h of play, {th['luck']} of luck terms.",
        "",
        f"Luck weight {res['luck']['weight']:g} (least-squares best "
        f"{res['luck']['best_weight']:.2f}). Session length for `{c['top']}` at "
        f"{c['top_rating']:.0f}: **{c['session_walls']} walls** (265 is the shared config; at "
        f"weight 1 {c['session_walls_w1']}; raw points would need {c['session_walls_raw']}"
        f"{old_note}). Hands for +-100: {c['hands_for_100']:,} (+-300: {c['hands_for_300']:,}); "
        f"on raw points {c['hands_for_100_raw_scale']:,}.",
        "",
        row(
            "bot",
            "hands",
            "**rating**",
            "95 % range",
            "raw (265)",
            "old term (265)",
            "new term (265)",
            "weight 1 (265)",
            "start only",
            "draws only",
            "half A",
            "half B",
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in res["bots"]:
        lines.append(
            row(
                t["name"],
                t["hands"],
                f"**{t['rating']}**",
                f"[{t['range95'][0]}, {t['range95'][1]}]",
                t["raw_265"],
                "-" if t["old_265"] is None else t["old_265"],
                t["rating_265"],
                t["rating_w1_265"],
                t["start_only_265"],
                t["draws_only_265"],
                t["half_a"],
                t["half_b"],
            )
        )
    lines += [
        "",
        "Half A / half B: the same bot rated from the hands of rotations 0 and 2 alone and from "
        "those of rotations 1 and 3 alone (random pinned in each); between the halves every "
        "pairing's two bots swap seat pairs, so equal play must come out equal within the "
        "halves' ranges (about 1.4 x the full range).",
        "",
        "## Variance",
        "",
        row("term", "seats", "score SD", "margin SD", "cut"),
        "|---|---:|---:|---:|---:|",
    ]
    for k in ("raw", "old", "new", "new_w1", "start_only", "draws_only"):
        if k in v:
            lines.append(
                row(
                    k,
                    v[k]["seats"],
                    f"{v[k]['score_sd']:.1f}",
                    f"{v[k]['margin_sd']:.1f}",
                    pct(v[k]["cut"], 1),
                )
            )
    lines += [
        "",
        f"Best luck weight by least squares: {res['luck']['best_weight']:.2f} "
        "(1 = the term is on the points scale).",
        "",
        "Mean luck by seat and by bot (should be 0 within about 2 SE):",
        "",
        row("", "mean", "SE", "n"),
        "|---|---:|---:|---:|",
    ]
    ch = res["luck"]["checks"]
    for s, r in ch["by_seat"].items():
        lines.append(row(f"seat {s}", f"{r['mean']:+.2f}", f"{r['se']:.2f}", r["n"]))
    for n, r in ch["by_bot"].items():
        lines.append(row(n, f"{r['mean']:+.2f}", f"{r['se']:.2f}", r["n"]))
    lines += [
        "",
        "## Pairings: variance cut of the seat difference, and the per-hand win share",
        "",
        "`a` ahead: the share of seat pairs where `a`'s adjusted result beat `b`'s (ties half); "
        "model: what the session model predicts for one hand from the fitted gap "
        "(`deal_expected`), which the hand-by-hand update assumes.",
        "",
        row("a", "b", "walls", "SD raw", "SD new", "cut new", "cut old", "`a` ahead", "model"),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in res["pairings"]:
        lines.append(
            row(
                p["a"],
                p["b"],
                p["walls"],
                f"{p['sd_raw']:.1f}",
                f"{p['sd_new']:.1f}",
                pct(p["cut_new"]),
                pct(p["cut_old"]),
                pct(p["win_share"]),
                pct(p["model_share"]),
            )
        )
    lines += [
        "",
        "## A player's rating hand by hand (session as above)",
        "",
        "Two forms at each `k`: `win_loss` is the shared config's `deal_update` (1 / 0.5 / 0 "
        "against each other seat, step `k / sqrt(N)`); `margin` moves by the standardised "
        "adjusted difference minus the gap the ratings predict, at the step that converges as "
        "fast (`PDF0 * k / sqrt(N)`, SD of the adjusted seat difference pooled over the "
        "pairings). Hands in a seeded random order. `steady mean` is where a player of the "
        "fitted strength settles (second half of the path from the fitted rating).",
        "",
    ]
    for n, u in res["update"].items():
        lines += [
            f"**{n}** ({u['hands']} hands, fitted {u['fitted']:.0f}, sigma {u['sigma']:.1f}):",
            "",
            row(
                "k",
                "form",
                "step a hand",
                "after 10",
                "50",
                "100",
                "200",
                "500",
                "all",
                "hands to halfway",
                "steady mean",
                "jitter SD (steady)",
                "largest move",
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for p in u["paths"].values():
            f = p["from_1500"]
            half = p["hands_to_halfway"]
            lines.append(
                row(
                    f"{p['k']:.0f}",
                    p["form"],
                    f"{p['step']:.2f}",
                    f["10"],
                    f["50"],
                    f["100"],
                    f["200"],
                    f["500"],
                    f[str(u["hands"])],
                    "not reached" if half is None else half,
                    f"{p['from_fitted_mean']:.0f}",
                    f"{p['from_fitted_sd']:.0f}",
                    f"{p['largest_move']:.1f}",
                )
            )
        lines.append("")
    return "\n".join(lines) + "\n"


# -- estimate -----------------------------------------------------------------------------


def stage_estimate(walls: int, bots: list[str]) -> dict[str, Any]:
    """Times one hand of each bot pair class and one hand's luck terms; sizes the run."""
    t: dict[str, float] = {}
    for a, b in (
        ("easy", "hard"),
        ("expert-old", "net"),
        ("expert", "net-h24"),
        ("expert", "expert-old"),
    ):
        if a in bots and b in bots:
            h = play_hand(a, b, 0, 0)
            t[f"{a}__{b}"] = h["seconds"]
    h = play_hand("net", "medium", 1, 0)
    lk = luck_of(h)
    per_hand = {n: 0.0 for n in bots}
    for a, b in pairings(bots):
        cost = 0.0
        for n in (a, b):
            cost += {
                "expert": t.get("expert__net-h24", 20) / 2,
                "expert-old": t.get("expert-old__net", 4) / 2,
            }.get(n, 0.3)
        per_hand[a] += cost
    hands = len(pairings(bots)) * walls * ROTATIONS
    play_h = (
        sum(
            walls
            * ROTATIONS
            * sum(
                {
                    "expert": t.get("expert__net-h24", 20) / 2,
                    "expert-old": t.get("expert-old__net", 4) / 2,
                }.get(n, 0.3)
                for n in (a, b)
            )
            for a, b in pairings(bots)
        )
        / 3600
    )
    return {
        "seconds": t,
        "luck_seconds_a_hand": lk["seconds"],
        "n_draws": lk["n_draws"],
        "hands": hands,
        "thread_hours_play": round(play_h, 1),
        "thread_hours_luck": round(hands * lk["seconds"] / 3600, 1),
        "thread_hours_old_luck": round(len(pairings(bots)) * walls * LUCK_SEATINGS * 1.5 / 3600, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("stage", choices=["estimate", "play", "luck", "report", "all"])
    p.add_argument("--out", default="runs/p13_grading")
    p.add_argument("--walls", type=int, default=50)
    p.add_argument("--bots", help="comma-separated subset of the bots (default all)")
    p.add_argument("--no-old-luck", action="store_true", help="luck: skip Task 40's term")
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    p.add_argument("--luck-weight", type=float, default=LUCK_WEIGHT, help="report: luck weight")
    args = p.parse_args()
    os.chdir(ROOT)  # agent specs name networks by paths relative to the repo
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    bots = args.bots.split(",") if args.bots else list(BOTS)
    for n in bots:
        if n not in BOTS:
            sys.exit(f"unknown bot {n!r}; known: {', '.join(BOTS)}")
    if args.stage == "estimate":
        print(json.dumps(stage_estimate(args.walls, bots), indent=1))
        return
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("play", "all"):
        stage_play(out, args.walls, bots)
    if args.stage in ("luck", "all"):
        stage_luck(out, bots, old=not args.no_old_luck)
    if args.stage in ("report", "all"):
        print(stage_report(out, bots, args.resamples, args.luck_weight))


if __name__ == "__main__":
    main()
