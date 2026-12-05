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
chess-style rating (:mod:`mahjong.teach.grading.chess`: random pinned at -750, luck weight 1)
with raw points, the old term and the new term; the session length that puts the best bot near
3,000 (Brian, 2026-12-02); 95 % ranges by a bootstrap over walls; the variance cut; the
seats-swapped check; hands for +-100; how a player's rating moves hand by hand under
``deal_update``. Writes ``report.md``, ``report.json`` and ``proposal.json`` (the rating part;
the grade lines wait on Brian's loss question of 2026-12-05).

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

#: The app's bots (Task 43: "rate every app bot"); the new expert is Brian's Task 39 choice.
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


def stage_play(out: Path, walls: int, bots: list[str]) -> None:
    jobs = []
    for a, b in pairings(bots):
        done = {hand_key(h) for h in read_jsonl(out / "hands" / f"{a}__{b}.jsonl")}
        seed = pair_seed(a, b)
        todo = [
            (w, r) for w in range(walls) for r in range(ROTATIONS) if (f"{seed}:{w}", r) not in done
        ]
        # blocks of two walls, so the slow pairings spread over the workers
        for lo in range(0, len(todo), 2 * ROTATIONS):
            jobs.append((a, b, todo[lo : lo + 2 * ROTATIONS]))
    # the costly bots first, so the tail of the run is short
    cost = {"expert": 4, "expert-old": 2}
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


def stage_luck(out: Path, bots: list[str], old: bool = True) -> None:
    jobs = []
    old_jobs = []
    for a, b in pairings(bots):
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


def adjusted_games(games: list[dict[str, Any]], key: str | None) -> list[dict[str, Any]]:
    """The games with each seat's luck (``key``: ``luck``, ``luck_start``, ``luck_draws``; None
    = raw points) already taken off its score, so the chess fit sees a zero luck term. The new
    term differs hand by hand (it follows the draws), where :mod:`chess` keys luck by deal."""
    out = []
    for g in games:
        lk = g[key] if key else [0.0] * 4
        out.append({**g, "scores": [s - x for s, x in zip(g["scores"], lk, strict=True)]})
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
    games: list[dict[str, Any]], key: str | None, old: dict[str, list[float]] | None = None
) -> dict[str, float]:
    """SD of a seat's score with the given luck taken off, over every seat of every game, and
    the cut against the raw score variance."""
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
            adj.append(s - x)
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


def update_paths(
    games: list[dict[str, Any]], ratings: dict[str, float], name: str, session: int, ks: list[float]
) -> dict[str, Any]:
    """How ``name``'s rating moves hand by hand under :func:`chess.deal_update` against the
    fitted ratings of its opponents, from 1500 and from its own fitted rating: the rating after
    10, 50, 100, 200, 500 and all hands, the standard deviation of the second half of the
    path from the fitted start (the jitter a steady player sees), and the hands until the path
    from 1500 first crosses halfway to the fitted rating."""
    seq = [g for g in games if name in g["players"]]
    seq.sort(key=lambda g: (g["deal"], g["rotation"]))
    results = []
    for g in seq:
        for i, n in enumerate(g["players"]):
            if n != name:
                continue
            mine = g["scores"][i]
            results.append(
                [
                    (ratings[o], 1.0 if mine > sc else 0.5 if mine == sc else 0.0)
                    for j, (o, sc) in enumerate(zip(g["players"], g["scores"], strict=True))
                    if j != i and o != name
                ]
            )
    target = ratings[name]
    out: dict[str, Any] = {"hands": len(results), "fitted": target, "paths": {}}
    marks = [10, 50, 100, 200, 500, len(results)]
    for k in ks:
        path_1500 = [1500.0]
        path_fit = [target]
        for res in results:
            path_1500.append(chess.deal_update(path_1500[-1], res, k=k, session=session))
            path_fit.append(chess.deal_update(path_fit[-1], res, k=k, session=session))
        half = next(
            (i for i, r in enumerate(path_1500) if abs(r - target) <= abs(1500 - target) / 2),
            None,
        )
        second = np.asarray(path_fit[len(path_fit) // 2 :])
        out["paths"][str(k)] = {
            "step": k / math.sqrt(session),
            "from_1500": {str(m): round(path_1500[min(m, len(path_1500) - 1)]) for m in marks},
            "from_fitted_sd": float(second.std()),
            "from_fitted_end": round(path_fit[-1]),
            "hands_to_halfway": half,
            "largest_move": float(np.abs(np.diff(path_1500)).max()),
        }
    return out


def stage_report(out: Path, bots: list[str], resamples: int) -> str:
    data = load(out, bots)
    games, old = data["games"], data["old"]
    if not games:
        sys.exit("no hands with luck terms yet")
    log(f"report: {len(games)} hands, {len({g['deal'] for g in games})} walls")
    base = chess.SESSION_DEALS
    fits = {
        "raw": fit(adjusted_games(games, None), zero_luck(games), base, resamples),
        "new": fit(adjusted_games(games, "luck"), zero_luck(games), base, resamples),
        "start_only": fit(adjusted_games(games, "luck_start"), zero_luck(games), base, 0),
        "draws_only": fit(adjusted_games(games, "luck_draws"), zero_luck(games), base, 0),
    }
    with_old = [g for g in games if g["deal"] in old]
    if with_old:
        fits["old"] = fit(with_old, old, base, resamples)
    session = session_for_top(fits["new"]["ratings"], base, TOP_RATING)
    top = max(fits["new"]["ratings"], key=lambda n: fits["new"]["ratings"][n])
    order = sorted(bots, key=lambda n: fits["new"]["ratings"][n])

    # seats swapped: each name split by the rotation's parity (A: rotations 0 and 2, where `a`
    # sits in seats 0 and 2; B: 1 and 3)
    from mahjong.teach.grading.rating import split_by_rotation

    by_deal: dict[str, list[dict[str, Any]]] = {}
    for g in adjusted_games(games, "luck"):
        by_deal.setdefault(g["deal"], []).append(g)
    ordered = [g for d in by_deal.values() for g in sorted(d, key=lambda g: g["rotation"])]
    halves = split_by_rotation(ordered, lambda k: k % 2)
    half_fit = chess.fit_ratings(
        chess.pair_diffs(halves, zero_luck(halves), 1.0), "random/A", base, chess.RANDOM_RATING
    )
    half_ci = chess.bootstrap(
        halves,
        zero_luck(halves),
        "random/A",
        base,
        1.0,
        resamples=max(resamples // 2, 20),
        seed=SEED,
        zero_value=chess.RANDOM_RATING,
    )

    # variance cut per pairing
    raw_pairs = fits["raw"]["pairs"]
    cuts = []
    for key, p in sorted(fits["new"]["pairs"].items()):
        row = {
            "a": key[0],
            "b": key[1],
            "walls": len(p.by_deal),
            "hands": len(p.values()) // 2,
            "sd_raw": float(np.std(raw_pairs[key].values(), ddof=1)),
            "sd_new": float(np.std(p.values(), ddof=1)),
            "cut_new": safe_cut(raw_pairs[key], p),
            "cut_old": safe_cut(raw_pairs[key], fits["old"]["pairs"][key])
            if "old" in fits and key in fits["old"]["pairs"]
            else None,
        }
        cuts.append(row)

    ks = [20.0, 100.0, 400.0]
    paths = {
        n: update_paths(
            adjusted_games(games, "luck"),
            {m: rescale(r, base, session) for m, r in fits["new"]["ratings"].items()},
            n,
            session,
            ks,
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
                "raw_265": round(fits["raw"]["ratings"][n]),
                "old_265": round(fits["old"]["ratings"][n]) if "old" in fits else None,
                "start_only_265": round(fits["start_only"]["ratings"][n]),
                "draws_only_265": round(fits["draws_only"]["ratings"][n]),
                "half_a": round(rescale(half_fit[f"{n}/A"], base, session)),
                "half_b": round(rescale(half_fit[f"{n}/B"], base, session)),
                "half_a_range95": [
                    round(rescale(x, base, session))
                    for x in half_ci.get(f"{n}/A", (math.nan, math.nan))
                ],
                "half_b_range95": [
                    round(rescale(x, base, session))
                    for x in half_ci.get(f"{n}/B", (math.nan, math.nan))
                ],
                "hands_for_100_from_range": int(
                    math.ceil(n_hands[n] * ((hi - lo) / 2 * math.sqrt(session / base) / 100) ** 2)
                ),
            }
        )
    var = {
        "raw": seat_variance(games, None),
        "new": seat_variance(games, "luck"),
        "start_only": seat_variance(games, "luck_start"),
        "draws_only": seat_variance(games, "luck_draws"),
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
            "weight": 1.0,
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
            "rating": "proposed (this file); Brian's answer pending",
            "lines": "waiting: inbox question of 2026-12-05 (which loss the grade lines use)",
        },
        "trivial": None,
        "lines": None,
        "accuracy_s": None,
        "luck": {**res["luck"], "checks": None},
        "rating": {
            "model": "chess-style (mahjong.teach.grading.chess): adjusted result = points - luck;"
            " session win chance Phi(sqrt(N) mu / sigma); 400 points = 10:1",
            "zero": "random",
            "zero_rating": chess.RANDOM_RATING,
            "session_walls": session,
            "luck_weight": 1.0,
            "k": 20.0,
            "step_per_hand": 20.0 / math.sqrt(session),
            "hands_for_pm100": hands_for_half_width(session),
            "display": "max(0, rating)",
        },
        "bots": {t["name"]: {"rating": t["rating"], "range95": t["range95"]} for t in table},
    }
    (out / "proposal.json").write_text(json.dumps(proposal, indent=1), encoding="utf-8")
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
        f"Session length for `{c['top']}` at {c['top_rating']:.0f}: **{c['session_walls']} "
        f"walls** (265 is the shared config; raw points would need {c['session_walls_raw']}"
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
            "start only",
            "draws only",
            "half A",
            "half B",
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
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
                t["start_only_265"],
                t["draws_only_265"],
                t["half_a"],
                t["half_b"],
            )
        )
    lines += [
        "",
        "Half A / half B: the same bot rated from the rotations where it sits in seats 0 and 2 "
        "and from those where it sits in 1 and 3 (random/A pinned); equal play must come out "
        "equal.",
        "",
        "## Variance",
        "",
        row("term", "seats", "score SD", "margin SD", "cut"),
        "|---|---:|---:|---:|---:|",
    ]
    for k in ("raw", "old", "new", "start_only", "draws_only"):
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
        "## Pairings: variance cut of the seat difference",
        "",
        row("a", "b", "walls", "SD raw", "SD new", "cut new", "cut old"),
        "|---|---|---:|---:|---:|---:|---:|",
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
            )
        )
    lines += ["", "## A player's rating hand by hand (`deal_update`, session as above)", ""]
    for n, u in res["update"].items():
        lines += [
            f"**{n}** ({u['hands']} hands, fitted {u['fitted']:.0f}):",
            "",
            row(
                "k",
                "step a hand",
                "after 10",
                "50",
                "100",
                "200",
                "500",
                "all",
                "hands to halfway",
                "jitter SD (steady)",
                "largest move",
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, p in u["paths"].items():
            f = p["from_1500"]
            half = p["hands_to_halfway"]
            lines.append(
                row(
                    k,
                    f"{p['step']:.2f}",
                    f["10"],
                    f["50"],
                    f["100"],
                    f["200"],
                    f["500"],
                    f[str(u["hands"])],
                    "not reached" if half is None else half,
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
        print(stage_report(out, bots, args.resamples))


if __name__ == "__main__":
    main()
