"""Elo ladder of this game's bots and the self-play network (plan 2026-11-16 Task 40).

    python experiments/elo_ladder.py timing   # seconds a hand per rung (sizes the rest)
    python experiments/elo_ladder.py span     # every cheap rung against every other; the
                                              # PIMC experts against hard and the network
    python experiments/elo_ladder.py rungs    # network temperatures at equal steps of the
                                              # chess-style scale (bisection on log tau)
    python experiments/elo_ladder.py fit      # each rung vs the one and two above, grown
                                              # until every adjacent per-hand gap is +-25 Elo
    python experiments/elo_ladder.py report   # ladder.json and ladder.md from everything played
    python experiments/elo_ladder.py all      # the five in order (each stage resumes)
    python experiments/elo_ladder.py all --quick   # a tiny run with cheap searches

Every pairing is an ABAB duplicate match (both rungs hold two seats; the four rotations of
every wall; today's rule defaults, ``mahjong.hk.Rules``). Each hand is one record
``{"deal", "players", "scores"}``, and each wall has a **luck** term: the mean points of each
seat over 4 sampled self-play hands of the reference network (``net:...,temperature=1``) on
that very wall (``tournament_hands`` with the 4 rotations of one agent, ``LUCK_SEATINGS``).
Records live in
``runs/p13_ladder/pairs/<a>__<b>/block_w<lo>-<hi>.json`` (blocks of walls, so a job resumes).

Two fits, both game-agnostic (``mahjong.teach.grading``, copied from Big 2):

* **per hand** (``elo.py``): Bradley-Terry on the app's pairwise rule (every seat of one rung
  against every seat of the other, higher points = 1, equal = 0.5), 400 log10 scale, anchored
  random = 0; bootstrap over walls. It orders the rungs and sizes the pairings (adjacent gaps
  to +-25 Elo); per Big 2 decision 0008 it is not the rating players see.
* **chess-style** (``chess.py``, Big 2 ``grading-template.md`` section 7): a seat's adjusted
  score = points - luck weight x luck; a session of ``--session`` walls; a 400-point gap = a
  10 : 1 session favourite; random pinned at ``--zero-rating``; ratings by weighted least
  squares over every pairing. The shared config (Big 2 Task 68b, big2 615bc3a): luck weight 1
  at every table (the owner, 2026-12-02: "should subtract as much luck as possible"), random at
  -750, sessions of 265; the Big 2 Task 68 rule ``min(1, 0.25 + R / 4000)`` and no adjustment
  are reported beside it. Session length and the zero stay flags.

Runs from this checkout with ``PYTHONPATH=python``; Rust plays the walls of a block in
parallel on ``RAYON_NUM_THREADS`` (the job script sets it from ``HKQ_THREADS``). Deterministic:
pairing seeds come from the rung names.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from mahjong.teach.grading import chess, elo  # noqa: E402

NET = "runs/luckless48/final.mjnn"
"""The reference network (hour 72; the owner, 2026-12-02), relative to the checkout."""
NET_H24 = "runs/luckless/final.mjnn"
"""The hour-24 network the app plays today (hk-games D137)."""
BELIEF = "models/belief.mjnn"
ZERO = "random"
PER_HAND_ANCHOR = (ZERO, 0.0)
SEED = 13
#: Rungs that are not temperature probes: the app's levels (hk-games D137: random, easy,
#: medium, hard, expert = the hour-24 network), the three-stage bot, the old PIMC expert
#: with and without the belief model, and the reference network.
LEVELS = {
    "random": "random",
    "easy": "efficiency",
    "medium": "defensive",
    "hard": "value",
    "stage": "stage",
    "expert-old": "pimc:samples=96,candidates=4",
    "expert-old-belief": f"pimc:samples=96,candidates=4,belief={BELIEF}",
    "net-h24": f"net:path={NET_H24}",
    "net": f"net:path={NET}",
}
APP_LEVELS = {
    "random": "random",
    "easy": "easy",
    "medium": "medium",
    "hard": "hard",
    "expert": "net-h24",
}
SLOW = {"expert-old", "expert-old-belief"}
"""PIMC rungs: seconds a decision, so they get fewer walls and only nearby opponents."""
SPAN_WALLS = 60
SPAN_WALLS_SLOW = 100
PROBE_WALLS = 100
FIT_WALLS = 250
"""The 1,000-hand pilot of every adjacent pairing (4 hands a wall)."""
TARGET_HALF_WIDTH = 25.0
"""Per-hand Elo: every adjacent gap's 95 % half-width."""
CHESS_STEP = (300.0, 400.0)
"""Probe targets at equal steps of this size over random -> net on the chess scale."""
CHESS_TOLERANCE = 60.0
"""A probe within this many chess points of its target is accepted."""
CAP_WALLS = 2000
CAP_WALLS_SLOW = 400
TAU_RANGE = (0.05, 20.0)
MAX_BISECTIONS = 6
BLOCK = 50
LUCK_SEATINGS = 4
"""Sampled self-play hands a wall for the luck term (the four rotations of one seeded run;
24 would be the full permutation set). A network hand costs about 2 thread-seconds on the
loaded PC, so 4 keeps the luck terms near 20 thread-hours over the whole ladder."""
RESAMPLES = 1000
CHESS_RESAMPLES = 100
ALT_SESSIONS = (1, 50, 100, 150, 200, 265, 300, 400)
ALT_ZERO = 0.0
"""Task 68's earlier zero, reported beside the shared config's ``RANDOM_RATING``."""


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def net_spec(temperature: float) -> str:
    return f"net:path={NET},temperature={temperature:g}"


def tau_name(temperature: float) -> str:
    return "net" if temperature == 0 else f"net-t{temperature:g}"


def temperature_of(spec: str) -> float | None:
    if spec.startswith("net:") and "temperature=" in spec:
        return float(spec.rsplit("temperature=", 1)[1])
    return None


def threads() -> int:
    return int(os.environ.get("RAYON_NUM_THREADS") or os.cpu_count() or 1)


def progress(out: Path, msg: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "progress.txt").write_text(
        f"{msg} ({time.strftime('%Y-%m-%d %H:%M')})\n", encoding="utf-8"
    )


class Ladder:
    """The study's state on disk: rung specs, played blocks, luck terms, fits."""

    def __init__(self, out: Path, quick: bool, session: int, zero_rating: float) -> None:
        self.out = out
        self.quick = quick
        self.session = session
        self.zero_rating = zero_rating
        self.rungs: dict[str, str] = {}
        self.kinds: dict[str, str] = {}  # "ladder" | "level" | "probe"
        self.load()
        for name, spec in LEVELS.items():
            if quick and name in SLOW:
                spec = spec.replace("samples=96,candidates=4", "samples=4,candidates=2")
            self.add(name, spec, "ladder" if name in ("random", "net") else "level")
        self.add("net-t1", net_spec(1.0), "probe")
        from mahjong.hk import Rules

        self.rules_kwargs = Rules().kwargs()
        self._cache: dict[str, Any] | None = None

    # -- registry -------------------------------------------------------------------------
    def load(self) -> None:
        p = self.out / "rungs.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            self.rungs, self.kinds = d["specs"], d["kinds"]

    def save(self) -> None:
        write_json(self.out / "rungs.json", {"specs": self.rungs, "kinds": self.kinds})

    def add(self, name: str, spec: str, kind: str) -> None:
        if name not in self.rungs:
            self.rungs[name] = spec
            self.kinds[name] = kind
            self.save()
        elif kind == "ladder" and self.kinds[name] != "ladder":
            self.kinds[name] = kind
            self.save()

    def walls(self, n: int) -> int:
        return max(self.block(), int(round(n / 25))) if self.quick else n

    def block(self) -> int:
        return 10 if self.quick else BLOCK

    def is_slow(self, *names: str) -> bool:
        return any(n in SLOW for n in names)

    def cap(self, a: str, b: str) -> int:
        return self.walls(CAP_WALLS_SLOW if self.is_slow(a, b) else CAP_WALLS)

    def names(self, *kinds: str) -> list[str]:
        return [n for n, k in self.kinds.items() if k in kinds]

    # -- games ----------------------------------------------------------------------------
    def pair_dir(self, a: str, b: str) -> Path:
        a, b = sorted((a, b))
        return self.out / "pairs" / f"{a}__{b}"

    def pair_seed(self, a: str, b: str) -> int:
        a, b = sorted((a, b))
        return SEED * 1_000_000_000 + (zlib.crc32(f"{a}|{b}".encode()) % 1_000_000) * 1000

    @staticmethod
    def _range(p: Path) -> tuple[int, int]:
        lo, hi = p.stem[len("block_w") :].split("-")
        return int(lo), int(hi)

    def _blocks(self, a: str, b: str) -> list[Path]:
        return sorted(self.pair_dir(a, b).glob("block_w*.json"), key=lambda p: self._range(p)[0])

    def played(self, a: str, b: str) -> int:
        """Walls played so far between ``a`` and ``b`` (whole blocks)."""
        return sum(self._range(p)[1] - self._range(p)[0] for p in self._blocks(a, b))

    def play(self, a: str, b: str, walls: int) -> None:
        """Brings the pairing up to ``walls`` walls (ABAB, four rotations each) and
        computes the luck term of every new wall."""
        have = self.played(a, b)
        if have >= walls:
            return
        from mahjong._core import tournament_hands

        block = self.block()
        names = [a, b, a, b]
        specs = [self.rungs[n] for n in names]
        luck_spec = net_spec(1.0)
        log(f"play {a} vs {b}: {have} -> {walls} walls")
        t0 = time.perf_counter()
        for lo in range(have, walls, block):
            hi = min(lo + block, walls)
            n = hi - lo
            seed = self.pair_seed(a, b) + lo // block
            t1 = time.perf_counter()
            hands = tournament_hands(specs, n, seed, 4, **self.rules_kwargs)
            t_play = time.perf_counter() - t1
            t1 = time.perf_counter()
            self_play = tournament_hands(
                [luck_spec] * 4, n, seed, LUCK_SEATINGS, **self.rules_kwargs
            )
            t_luck = time.perf_counter() - t1
            sums: dict[str, list[float]] = {}
            count: dict[str, int] = {}
            for h in self_play:
                key = f"{seed}:{h['wall']}"
                acc = sums.setdefault(key, [0.0] * 4)
                for s in range(4):
                    acc[s] += h["points"][s]
                count[key] = count.get(key, 0) + 1
            luck = {key: [x / count[key] for x in acc] for key, acc in sums.items()}
            games = [
                {
                    "deal": f"{seed}:{h['wall']}",
                    "players": [names[i] for i in h["seating"]],
                    "scores": [float(x) for x in h["points"]],
                    "winners": h["winners"],
                }
                for h in hands
            ]
            write_json(
                self.pair_dir(a, b) / f"block_w{lo}-{hi}.json",
                {
                    "a": a,
                    "b": b,
                    "specs": {a: self.rungs[a], b: self.rungs[b]},
                    "seed": seed,
                    "walls": n,
                    "seconds_play": round(t_play, 2),
                    "seconds_luck": round(t_luck, 2),
                    "luck_spec": luck_spec,
                    "luck_seatings": LUCK_SEATINGS,
                    "games": games,
                    "luck": luck,
                },
            )
            self._cache = None
            progress(self.out, f"{a} vs {b}: {hi}/{walls} walls")
        log(f"  done in {time.perf_counter() - t0:.0f} s")

    def _load_all(self) -> dict[str, Any]:
        if self._cache is None:
            games: list[dict[str, Any]] = []
            luck: dict[str, list[float]] = {}
            pairings: dict[tuple[str, str], dict[str, Any]] = {}
            root = self.out / "pairs"
            for d in sorted(root.glob("*__*")) if root.exists() else []:
                a, b = d.name.split("__")
                row = pairings.setdefault(
                    (a, b),
                    {"a": a, "b": b, "walls": 0, "seconds_play": 0.0, "seconds_luck": 0.0},
                )
                for p in sorted(d.glob("block_w*.json"), key=lambda p: self._range(p)[0]):
                    blk = json.loads(p.read_text(encoding="utf-8"))
                    games.extend(blk["games"])
                    luck.update(blk["luck"])
                    row["walls"] += blk["walls"]
                    row["seconds_play"] += blk["seconds_play"]
                    row["seconds_luck"] += blk["seconds_luck"]
            self._cache = {"games": games, "luck": luck, "pairings": list(pairings.values())}
        return self._cache

    def games(self) -> list[dict[str, Any]]:
        return self._load_all()["games"]

    def luck(self) -> dict[str, list[float]]:
        return self._load_all()["luck"]

    def pairings(self) -> list[dict[str, Any]]:
        return self._load_all()["pairings"]

    # -- fits -----------------------------------------------------------------------------
    def per_hand(self) -> dict[str, float]:
        return elo.fit_elo(self.games(), anchor=PER_HAND_ANCHOR)

    def per_hand_report(self, order: list[str] | None, resamples: int) -> elo.LadderReport:
        return elo.ladder_report(
            self.games(), anchor=PER_HAND_ANCHOR, resamples=resamples, seed=SEED, order=order
        )

    def chess_pairs(self, beta: Any = 1.0) -> dict[tuple[str, str], chess.PairDiffs]:
        return chess.pair_diffs(self.games(), self.luck(), beta)

    def chess(self, session: int | None = None) -> dict[str, float]:
        """Chess-style ratings (luck weight 1) with the zero at ``zero_rating``."""
        return chess.fit_ratings(
            self.chess_pairs(1.0), ZERO, session or self.session, self.zero_rating
        )


# -- stages -------------------------------------------------------------------------------


def stage_timing(lad: Ladder) -> dict[str, Any]:
    """Seconds a hand per rung (one rung in all four seats, 8 walls, 4 rotations), and the
    luck term's cost; writes ``timing.json``."""
    from mahjong._core import tournament_hands

    walls = 2 if lad.quick else 8
    rows: dict[str, Any] = {}
    for name, spec in lad.rungs.items():
        if lad.kinds[name] == "probe" and name != "net-t1":
            continue
        t = time.perf_counter()
        hands = tournament_hands([spec] * 4, walls, 1, 4, **lad.rules_kwargs)
        secs = time.perf_counter() - t
        rows[name] = {"spec": spec, "hands": len(hands), "seconds_a_hand": secs / len(hands)}
        log(f"timing {name}: {secs / len(hands):.3f} s a hand (wall clock, all four seats)")
    t = time.perf_counter()
    hands = tournament_hands([net_spec(1.0)] * 4, walls, 1, LUCK_SEATINGS, **lad.rules_kwargs)
    secs = time.perf_counter() - t
    rows["luck"] = {"spec": net_spec(1.0), "hands": len(hands), "seconds_a_wall": secs / walls}
    log(f"timing luck: {secs / walls:.2f} s a wall ({LUCK_SEATINGS} hands)")
    res = {"threads": threads(), "walls": walls, "rows": rows}
    write_json(lad.out / "timing.json", res)
    return res


def stage_span(lad: Ladder) -> dict[str, Any]:
    cheap = [n for n in lad.names("ladder", "level", "probe") if not lad.is_slow(n)]
    pairs = [(a, b) for i, a in enumerate(cheap) for b in cheap[i + 1 :]]
    for a, b in pairs:
        lad.play(a, b, lad.walls(SPAN_WALLS))
    for s in sorted(SLOW & set(lad.rungs)):
        for opp in ("hard", "net"):
            lad.play(s, opp, lad.walls(SPAN_WALLS_SLOW))
    per_hand = lad.per_hand()
    ch = lad.chess()
    res = {
        "walls_per_pairing": lad.walls(SPAN_WALLS),
        "per_hand_elo": per_hand,
        "chess": ch,
        "span_per_hand": per_hand["net"] - per_hand["random"],
        "span_chess": ch["net"] - ch["random"],
    }
    write_json(lad.out / "span.json", res)
    log(
        f"span: per hand random->net {res['span_per_hand']:.0f}; chess "
        f"{json.dumps({k: round(v) for k, v in ch.items()})}"
    )
    return res


def targets_for(lo: float, hi: float) -> list[float]:
    """Equal steps of 300-400 chess points over the span."""
    span = hi - lo
    if span < CHESS_STEP[0]:
        return []
    n = max(1, round(span / 350.0))
    while n > 1 and span / n < CHESS_STEP[0]:
        n -= 1
    while span / n > CHESS_STEP[1]:
        n += 1
    step = span / n
    return [lo + step * k for k in range(1, n)]


def nearest_known(r: dict[str, float], known: list[str], target: float) -> list[str]:
    below = [n for n in known if r[n] <= target]
    above = [n for n in known if r[n] > target]
    picks = []
    if below:
        picks.append(max(below, key=lambda n: r[n]))
    if above:
        picks.append(min(above, key=lambda n: r[n]))
    if len(picks) < 2:
        rest = sorted((n for n in known if n not in picks), key=lambda n: abs(r[n] - target))
        picks += rest[: 2 - len(picks)]
    return picks


def stage_rungs(lad: Ladder) -> dict[str, Any]:
    """A network temperature per target on the chess scale, by bisection on log tau; a
    target already held by a cheap rung (within a quarter step) keeps that rung."""
    r = lad.chess()
    lo, hi = r["random"], r["net"]
    targets = targets_for(lo, hi)
    step = (targets[1] - targets[0]) if len(targets) > 1 else (hi - lo)
    log(f"rungs: chess span {lo:.0f} -> {hi:.0f}, targets {[round(t) for t in targets]}")
    probes: dict[float, str] = {0.0: "net"}
    for name, spec in lad.rungs.items():
        t = temperature_of(spec)
        if t is not None:
            probes[t] = name
    chosen: dict[str, Any] = {}
    for target in targets:
        r = lad.chess()
        known = [n for n in lad.rungs if n in r and not lad.is_slow(n)]
        close = min(known, key=lambda n: abs(r[n] - target))
        if abs(r[close] - target) <= step / 4:
            log(f"  target {target:.0f}: {close} already at {r[close]:.0f}")
            lad.add(close, lad.rungs[close], "ladder")
            chosen[close] = {"target": target, "chess": r[close], "existing": True}
            continue
        lo_t, hi_t = math.log(TAU_RANGE[0]), math.log(TAU_RANGE[1])
        for t, nm in probes.items():
            if t <= 0 or nm not in r:
                continue
            if r[nm] > target:
                lo_t = max(lo_t, math.log(t))
            else:
                hi_t = min(hi_t, math.log(t))
        best: tuple[float, str, float] | None = None
        for _ in range(MAX_BISECTIONS):
            tau = float(f"{math.exp((lo_t + hi_t) / 2):.3g}")
            name = tau_name(tau)
            lad.add(name, net_spec(tau), "probe")
            probes[tau] = name
            for opp in nearest_known(r, [n for n in known if n != name], target):
                lad.play(name, opp, lad.walls(PROBE_WALLS))
            r = lad.chess()
            known = [n for n in lad.rungs if n in r and not lad.is_slow(n)]
            e = r[name]
            log(f"  target {target:.0f}: tau={tau:g} -> {e:.0f}")
            if best is None or abs(e - target) < abs(best[2] - target):
                best = (tau, name, e)
            if abs(e - target) <= CHESS_TOLERANCE:
                break
            if e > target:
                lo_t = math.log(tau)
            else:
                hi_t = math.log(tau)
        assert best is not None
        tau, name, e = best
        lad.add(name, net_spec(tau), "ladder")
        chosen[name] = {"target": target, "chess": e, "temperature": tau}
    res = {"span_chess": [lo, hi], "targets": targets, "chosen": chosen, "chess": lad.chess()}
    write_json(lad.out / "rungs_stage.json", res)
    return res


def required_pairs(order: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(order) for b in order[i + 1 : i + 3]]


def stage_fit(lad: Ladder) -> dict[str, Any]:
    """Every rung and level plays the one and two above it (the 1,000-hand pilot), then
    each adjacent per-hand gap's pairing grows by the 1/sqrt(n) rule until its 95 %
    half-width is at most 25 Elo or its cap is reached."""
    names = lad.names("ladder", "level")
    fit = lad.per_hand()
    for n in names:
        fit.setdefault(n, fit.get("hard", 0.0))
    notes: dict[str, str] = {}
    for round_ in range(6):
        order = sorted(names, key=lambda n: fit[n])
        todo = [(a, b) for a, b in required_pairs(order) if lad.played(a, b) < lad.walls(FIT_WALLS)]
        log(f"fit round {round_}: {order}; {len(todo)} pairings to {lad.walls(FIT_WALLS)} walls")
        for a, b in todo:
            lad.play(a, b, lad.walls(FIT_WALLS))
        fit = lad.per_hand()
        if not todo:
            break
    for _ in range(6):
        order = sorted(names, key=lambda n: fit[n])
        rep = lad.per_hand_report(order, RESAMPLES // 4)
        grew = False
        for g in rep.gaps:
            a, b = g["lower"], g["upper"]
            have = lad.played(a, b)
            if g["half_width"] <= TARGET_HALF_WIDTH and have > 0:
                continue
            need = (
                lad.walls(FIT_WALLS)
                if have == 0
                else elo.deals_for_half_width(have, g["half_width"], TARGET_HALF_WIDTH)
            )
            need = min(int(math.ceil(need / lad.block()) * lad.block()), lad.cap(a, b))
            if need > have:
                log(f"  gap {a} -> {b}: half-width {g['half_width']:.0f} on {have}; to {need}")
                lad.play(a, b, need)
                grew = True
            else:
                notes[f"{a}->{b}"] = (
                    f"half-width {g['half_width']:.0f} Elo at the cap of {lad.cap(a, b)} walls"
                    + (" (a PIMC rung)" if lad.is_slow(a, b) else "")
                )
        fit = lad.per_hand()
        if not grew:
            break
    res = {"order": sorted(names, key=lambda n: fit[n]), "per_hand": fit, "notes": notes}
    write_json(lad.out / "fit_stage.json", res)
    return res


def stage_report(lad: Ladder) -> dict[str, Any]:
    games, luck = lad.games(), lad.luck()
    played = {n for g in games for n in g["players"]}
    names = [n for n in lad.names("ladder", "level") if n in played]
    per_hand = lad.per_hand()
    order = sorted(names, key=lambda n: per_hand[n])
    rep = lad.per_hand_report(order, RESAMPLES if not lad.quick else 100)
    session, zero = lad.session, lad.zero_rating
    pairs1 = lad.chess_pairs(1.0)
    ch = chess.fit_ratings(pairs1, ZERO, session, zero)
    ci = chess.bootstrap(
        games,
        luck,
        ZERO,
        session,
        1.0,
        resamples=CHESS_RESAMPLES if not lad.quick else 20,
        seed=SEED,
        zero_value=zero,
    )
    # The Big 2 luck-weight rule and no adjustment, for comparison.
    rule_r, rule_pairs = chess.fit_with_luck_weight(games, luck, ZERO, session)
    rule_r = {k: v + zero for k, v in rule_r.items()}
    raw_pairs = lad.chess_pairs(0.0)
    raw_r = chess.fit_ratings(raw_pairs, ZERO, session, zero)
    pair_rows = []
    for key, p in sorted(pairs1.items()):
        mu, sigma, se = p.stats()
        drawn = chess.session_win_rate(p, session, sessions=1000, seed=SEED)
        pair_rows.append(
            {
                "a": key[0],
                "b": key[1],
                "walls": len(p.by_deal),
                "mean_adjusted_diff": round(mu, 3),
                "sd": round(sigma, 2),
                "se": round(se, 3),
                "variance_cut_weight_1": round(chess.variance_cut(raw_pairs[key], p), 3),
                "variance_cut_rule": round(chess.variance_cut(raw_pairs[key], rule_pairs[key]), 3)
                if key in rule_pairs
                else None,
                "table_mean_rating": round((ch[key[0]] + ch[key[1]]) / 2),
                "session_win_model": round(chess.win_chance(abs(ch[key[0]] - ch[key[1]])), 3),
                "session_win_drawn": round(drawn if mu >= 0 else 1 - drawn, 3),
            }
        )
    chess_order = sorted(names, key=lambda n: ch[n])
    walls_of = {n: 0 for n in lad.rungs}
    for p in lad.pairings():
        walls_of[p["a"]] += p["walls"]
        walls_of[p["b"]] += p["walls"]
    rungs = []
    for n in chess_order:
        spec = lad.rungs[n]
        rungs.append(
            {
                "name": n,
                "kind": lad.kinds[n],
                "spec": spec,
                "temperature": temperature_of(spec),
                "chess": round(ch[n]),
                "chess_range95": [round(x) for x in ci.get(n, [math.nan, math.nan])],
                "chess_luck_rule": round(rule_r[n]),
                "chess_no_luck": round(raw_r[n]),
                "per_hand_elo": round(rep.elo[n], 1),
                "per_hand_range95": [round(x, 1) for x in rep.range95[n]],
                "walls": walls_of[n],
            }
        )
    gaps = [
        {
            **g,
            "gap": round(g["gap"], 1),
            "range95": [round(x, 1) for x in g["range95"]],
            "half_width": round(g["half_width"], 1),
            "walls": lad.played(g["lower"], g["upper"]),
            "within_25": g["half_width"] <= TARGET_HALF_WIDTH,
            "chess_gap": round(ch[g["upper"]] - ch[g["lower"]]),
        }
        for g in rep.gaps
    ]
    ladder = [n for n in chess_order if lad.kinds[n] == "ladder"]
    sessions_table = {
        str(s): {n: round(v) for n, v in chess.fit_ratings(pairs1, ZERO, s, zero).items()}
        for s in ALT_SESSIONS
    }
    notes = {}
    p_fit = lad.out / "fit_stage.json"
    if p_fit.exists():
        notes = json.loads(p_fit.read_text(encoding="utf-8")).get("notes", {})
    pairings = lad.pairings()
    res = {
        "task": "Task 40: ladder rungs and their Elo",
        "network": NET,
        "settings": {
            "lineup": "ABAB, four rotations a wall (duplicate), today's rule defaults",
            "luck": f"mean points a seat over {LUCK_SEATINGS} sampled self-play hands of "
            f"{net_spec(1.0)} on the same wall",
            "chess": {
                "session_walls": session,
                "zero": ZERO,
                "zero_rating": zero,
                "luck_weight": 1.0,
                "points_per_z": chess.POINTS_PER_Z,
                "ranges": f"95 % percentile bootstrap over walls, {CHESS_RESAMPLES} resamples",
                "alternative_zero_rating": ALT_ZERO,
            },
            "per_hand": {
                "anchor": list(PER_HAND_ANCHOR),
                "fit": "maximum-likelihood Bradley-Terry, draws as half, 400 log10 scale",
                "ranges": f"95 % percentile bootstrap over walls, {rep.resamples} resamples",
                "target_gap_half_width": TARGET_HALF_WIDTH,
            },
            "span_walls": lad.walls(SPAN_WALLS),
            "probe_walls": lad.walls(PROBE_WALLS),
            "fit_walls_first": lad.walls(FIT_WALLS),
            "caps": {"cheap": lad.walls(CAP_WALLS), "pimc": lad.walls(CAP_WALLS_SLOW)},
            "probe_step_chess": CHESS_STEP,
            "seed": SEED,
            "quick": lad.quick,
        },
        "rungs": rungs,
        "ladder": ladder,
        "order_per_hand": order,
        "order_chess": chess_order,
        "adjacent_gaps_per_hand": gaps,
        "strict_order_per_hand": all(g["gap"] > 0 for g in gaps),
        "gaps_within_25": all(g["within_25"] for g in gaps),
        "same_order_on_both_scales": order == chess_order,
        "app_levels": {
            lvl: {"rung": n, "chess": round(ch[n]), "per_hand_elo": round(rep.elo[n], 1)}
            for lvl, n in APP_LEVELS.items()
            if n in ch
        },
        "chess_by_session": sessions_table,
        "chess_with_alt_zero": {n: round(v - zero + ALT_ZERO) for n, v in ch.items()},
        "display": {n: chess.display_rating(v) for n, v in ch.items()},
        "pairings_chess": pair_rows,
        "gap_notes": notes,
        "pairings": pairings,
        "thread_hours_play": round(sum(p["seconds_play"] for p in pairings) * threads() / 3600, 2),
        "thread_hours_luck": round(sum(p["seconds_luck"] for p in pairings) * threads() / 3600, 2),
        "hands": len(games),
        "walls": len({g["deal"] for g in games}),
    }
    write_json(lad.out / "ladder.json", res)
    (lad.out / "ladder.md").write_text(markdown(res), encoding="utf-8")
    log(
        f"report: {len(rungs)} rungs, strict per-hand order {res['strict_order_per_hand']}, "
        f"gaps within 25: {res['gaps_within_25']}, chess net {ch['net']:.0f}"
    )
    return res


def markdown(res: dict[str, Any]) -> str:
    s = res["settings"]["chess"]
    short = {NET: "<net>", NET_H24: "<net-h24>"}
    lines = [
        f"Chess-style rating: {s['session_walls']}-wall sessions, random = "
        f"{s['zero_rating']:.0f}, luck weight 1; per-hand Elo anchored random = 0.",
        "",
        "| rung | kind | setting | rating | 95 % range | luck-rule | no luck | per-hand Elo "
        "| range | walls |",
        "|---|---|---|---:|---|---:|---:|---:|---|---:|",
    ]
    for r in res["rungs"]:
        spec = r["spec"]
        for k, v in short.items():
            spec = spec.replace(k, v)
        lines.append(
            f"| `{r['name']}` | {r['kind']} | `{spec}` | **{r['chess']}** | "
            f"[{r['chess_range95'][0]}, {r['chess_range95'][1]}] | {r['chess_luck_rule']} | "
            f"{r['chess_no_luck']} | {r['per_hand_elo']:.0f} | "
            f"[{r['per_hand_range95'][0]:.0f}, {r['per_hand_range95'][1]:.0f}] | {r['walls']} |"
        )
    lines += [
        "",
        "| lower | upper | per-hand gap | 95 % range | walls | within ±25 | chess gap |",
        "|---|---|---:|---|---:|---|---:|",
    ]
    for g in res["adjacent_gaps_per_hand"]:
        lines.append(
            f"| `{g['lower']}` | `{g['upper']}` | {g['gap']:+.0f} | "
            f"[{g['range95'][0]:.0f}, {g['range95'][1]:.0f}] | {g['walls']} | "
            f"{'yes' if g['within_25'] else 'no'} | {g['chess_gap']:+d} |"
        )
    lines += [
        "",
        "| pairing | walls | mean adj. diff | SD | cut (weight 1) | cut (Big 2 rule) | "
        "session win: model | drawn |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for p in res["pairings_chess"]:
        cut_rule = "" if p["variance_cut_rule"] is None else f"{p['variance_cut_rule']:+.0%}"
        lines.append(
            f"| `{p['a']}` vs `{p['b']}` | {p['walls']} | {p['mean_adjusted_diff']:+.2f} | "
            f"{p['sd']:.1f} | {p['variance_cut_weight_1']:+.0%} | {cut_rule} | "
            f"{p['session_win_model']:.2f} | {p['session_win_drawn']:.2f} |"
        )
    names = res["order_chess"]
    lines += ["", "| session (walls) | " + " | ".join(f"`{n}`" for n in names) + " |"]
    lines.append("|---:|" + "---:|" * len(names))
    for sess, row in res["chess_by_session"].items():
        lines.append(f"| {sess} | " + " | ".join(str(row[n]) for n in names) + " |")
    lines.append(
        f"\nTotal: {res['thread_hours_play']:.1f} thread-hours of play, "
        f"{res['thread_hours_luck']:.1f} of luck terms, {res['hands']} hands on "
        f"{res['walls']} walls."
    )
    return "\n".join(lines) + "\n"


# -- Task 41: the expert rung and the app's five levels (subcommand `top`) -------------------

KNEE = "expert-knee"
KNEE_SPEC = (
    f"netsearch:path={NET},candidates=2,samples=64,rollout=fast,"
    "belief=models/belief-order.mjnn,weights=1,threads=1"
)
"""Task 39's expert, ``k2-n64-fast-full`` (phone 326 ms a move, 546 at p95)."""
TOP_SESSION = 411
"""Task 43c's session length (walls, the owner 2026-12-06): it puts the analysis bot at 3,000 at luck
weight :data:`TOP_WEIGHT`. Job 893 played the probe rounds on the earlier 443-wall, weight 1 scale;
``top --refit`` refits its recorded hands on this one."""
TOP_WEIGHT = 2.2
"""Mahjong's luck weight (the owner, 2026-12-06): score = points - weight x luck."""
TOP_LEVELS = 5
TOP_NEIGHBOURS = 3
TOP_MAX_ROUNDS = 4
TOP_ACCEPT = 100.0
"""A probe counts as on its target within this many points (a step is about 900)."""
TOP_APP_LEVELS = ("easy", "medium", "hard")
"""Rule-based rungs that may fill a level; the networks and old experts stay mining bands."""
#: Network temperature against rating on Task 43's scale, a first guess to place the probes:
#: Task 40's ladder (tau 1, 3.07, 4.47, 5.92, 9.46) stretched from its scale onto Task 43's
#: (random -750, `net` 2,834). The rounds replace it with measured points.
TAU_GUESS = [(1.0, 2834.0), (3.07, 2064.0), (4.47, 1047.0), (5.92, 452.0), (9.46, -340.0)]


def top_tau_for(target: float, measured: list[tuple[float, float]]) -> float:
    """Temperature whose rating should be ``target``: log-linear through the measured (tau,
    rating) points, or through :data:`TAU_GUESS` where fewer than two are measured; the end
    segment is extended past the ends. Clamped to :data:`TAU_RANGE`."""
    pts = sorted(set(measured), key=lambda p: p[1])
    if len({p[1] for p in pts}) < 2:  # fewer than two distinct ratings: no slope to read
        pts = sorted(TAU_GUESS, key=lambda p: p[1])
    xs = [p[1] for p in pts]
    logs = [math.log(p[0]) for p in pts]
    if xs[0] < target < xs[-1]:
        lt = float(np.interp(target, xs, logs))
    else:
        i = 0 if target <= xs[0] else len(xs) - 2
        lt = logs[i] + (logs[i + 1] - logs[i]) / (xs[i + 1] - xs[i]) * (target - xs[i])
    return min(max(math.exp(lt), TAU_RANGE[0]), TAU_RANGE[1])


def top_targets(random: float, knee: float, levels: int = TOP_LEVELS) -> list[float]:
    """The ``levels`` ratings at equal steps from ``random`` up to the knee."""
    return [random + i * (knee - random) / (levels - 1) for i in range(levels)]


def top_fill(
    ratings: dict[str, float], targets: list[float], probes: set[str], final: bool = False
) -> tuple[dict[int, str], list[int]]:
    """Level index -> rung for each interior target, and the targets still open. A rung fills a
    target when it is the nearest unused one and within a quarter step (an app level) or
    :data:`TOP_ACCEPT` points (a probe). With ``final`` the nearest rung fills it anyway."""
    step = (targets[-1] - targets[0]) / (len(targets) - 1)
    pool = [n for n in ratings if n in TOP_APP_LEVELS or n in probes]
    filled: dict[int, str] = {}
    for i in range(1, len(targets) - 1):
        left = [n for n in pool if n not in filled.values()]
        if not left:
            continue
        d, n = min((abs(ratings[n] - targets[i]), n) for n in left)
        if final or d <= (TOP_ACCEPT if n in probes else step / 4):
            filled[i] = n
    return filled, [i for i in range(1, len(targets) - 1) if i not in filled]


def top_pairs(
    order: list[str], probes: dict[str, float], ratings: dict[str, float]
) -> list[tuple[str, str]]:
    """The knee plays every other bot; each probe plays the :data:`TOP_NEIGHBOURS` rungs nearest
    its measured (or guessed) rating. Pairs follow ``order`` (the seed follows the name order)."""
    pos = {n: i for i, n in enumerate(order)}
    pairs: set[tuple[str, str]] = set()
    for a in order:
        if a != KNEE:
            pairs.add((a, KNEE) if pos[a] < pos[KNEE] else (KNEE, a))
    for p, tau in probes.items():
        guess = ratings.get(
            p,
            float(
                np.interp(
                    math.log(tau), [math.log(t) for t, _ in TAU_GUESS], [r for _, r in TAU_GUESS]
                )
            ),
        )
        near = sorted(
            (a for a in order if a not in probes and a != "expert"),
            key=lambda a: abs(ratings.get(a, 0.0) - guess),
        )[:TOP_NEIGHBOURS]
        pairs.update((a, p) if pos[a] < pos[p] else (p, a) for a in near)
    return sorted(pairs, key=lambda ab: (pos[ab[0]], pos[ab[1]]))


def stage_top(out: Path, grading: Path, walls: int, resamples: int, refit: bool = False) -> None:
    """Task 41: rate the expert knee on Task 43's scale, place probe rungs at equal steps and
    write the five levels. Resumable: hands and luck terms live in ``grading`` (``hands``,
    ``luck``), the rounds in ``<out>/top.json``; a rerun carries on from there."""
    import grading_rating as gr  # noqa: PLC0415 (after the env var below is read at import)

    state_path = out / "top.json"
    state: dict[str, Any] = {"extra": {KNEE: KNEE_SPEC}, "probes": {}, "ratings": {}}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    for _round in range(0 if refit else TOP_MAX_ROUNDS + 1):
        # the workers (fresh processes) read the extra bots from this file when they import
        # grading_rating; this process takes them from the same dict
        write_json(out / "extra_bots.json", state["extra"])
        gr.BOTS.update(state["extra"])
        order = list(gr.BOTS)
        pairs = top_pairs(order, state["probes"], state["ratings"])
        log(f"round {_round}: {len(pairs)} pairings, bots {order}")
        gr.stage_play(grading, walls, order, pairs)
        gr.stage_luck(grading, order, old=False, pairs=pairs)
        games = gr.load(grading, order)["games"]
        last = _round == TOP_MAX_ROUNDS
        f = gr.fit(
            gr.adjusted_games(games, "luck", TOP_WEIGHT), gr.zero_luck(games), TOP_SESSION, 0
        )
        state["ratings"] = {n: float(r) for n, r in f["ratings"].items()}
        targets = top_targets(state["ratings"][ZERO], state["ratings"][KNEE])
        filled, open_ = top_fill(state["ratings"], targets, set(state["probes"]))
        log(
            "ratings "
            + ", ".join(
                f"{n} {r:.0f}" for n, r in sorted(state["ratings"].items(), key=lambda x: x[1])
            )
            + f"; targets {[round(t) for t in targets]}; open {open_}"
        )
        if open_ and not last:
            measured = [(t, state["ratings"][n]) for n, t in state["probes"].items()]
            for i in open_:
                tau = round(top_tau_for(targets[i], measured), 2)
                name = tau_name(tau)
                while name in state["probes"]:  # the rule cannot reach this target: step aside
                    tau = round(tau * 1.05, 2)
                    name = tau_name(tau)
                state["extra"][name] = net_spec(tau)
                state["probes"][name] = tau
                measured.append((tau, targets[i]))  # keeps two open targets apart
                log(f"target {i} ({targets[i]:.0f}): new probe {name}")
        write_json(state_path, state)
        if not open_ or last:
            break
    if refit:  # no new games: the recorded rounds' bots and hands, refitted
        write_json(out / "extra_bots.json", state["extra"])
        gr.BOTS.update(state["extra"])
        order = list(gr.BOTS)
    games = gr.load(grading, order)["games"]
    final = gr.fit(
        gr.adjusted_games(games, "luck", TOP_WEIGHT), gr.zero_luck(games), TOP_SESSION, resamples
    )
    top_report(out, order, state, final, games)


def top_report(
    out: Path, order: list[str], state: dict[str, Any], final: dict[str, Any], games: list[Any]
) -> None:
    ratings = {n: float(r) for n, r in final["ratings"].items()}
    ranges = {n: [round(x) for x in final["range95"].get(n, (r, r))] for n, r in ratings.items()}
    targets = top_targets(ratings[ZERO], ratings[KNEE])
    filled, _ = top_fill(ratings, targets, set(state["probes"]), final=True)
    names = {0: ZERO, **filled, TOP_LEVELS - 1: KNEE}
    names_app = ["random", "easy", "medium", "hard", "expert"]
    specs = {n: state["extra"].get(n) for n in order}
    levels: list[dict[str, Any]] = []
    for i, app in enumerate(names_app):
        n = names[i]
        levels.append(
            {
                "app_level": app,
                "rung": n,
                "setting": specs[n] if n in state["extra"] else LEVELS.get(n, n),
                "target": round(targets[i]),
                "rating": round(ratings[n]),
                "shown": max(0, round(ratings[n])),
                "range95": ranges[n],
                "phone_ms_move": {"expert-knee": "326 (546 at the 95th percentile, Task 39)"}.get(
                    n, "not measured"
                ),
            }
        )
    res = {
        "task": 41,
        "session_walls": TOP_SESSION,
        "walls": len({g["deal"] for g in games}),
        "hands": len(games),
        "ratings": {n: {"rating": round(r), "range95": ranges[n]} for n, r in ratings.items()},
        "probes": state["probes"],
        "levels": levels,
    }
    write_json(out / "top_result.json", res)
    ladder = out / "ladder.json"
    if ladder.exists():
        d = json.loads(ladder.read_text(encoding="utf-8"))
        d["top"] = res
        write_json(ladder, d)
    lines = [
        "| level | rung | rating | shown | 95 % range | target | phone ms a move |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for lv in levels:
        lines.append(
            f"| {lv['app_level']} | `{lv['rung']}` | {lv['rating']} | {lv['shown']} | "
            f"[{lv['range95'][0]}, {lv['range95'][1]}] | {lv['target']} | {lv['phone_ms_move']} |"
        )
    (out / "top.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# -- Task 48: ten levels across the rating ladder (subcommand `ten`) ------------------------

#: The four levels kept from Task 41 (app level -> rung), weakest first.
TEN_KEPT = {"easy": "net-t6.91", "medium": "net-t4.94", "hard": "net-t3.41", "expert": KNEE}
#: The new levels in each gap above a kept level (the owner, 2026-12-08: one between easy and medium,
#: three between medium and hard, two between hard and expert), each gap cut into equal steps.
#: Stable app names; the four old names keep working for old rated deals.
TEN_NEW = {
    "easy": ("easy-2",),
    "medium": ("medium-2", "medium-3", "medium-4"),
    "hard": ("hard-2", "hard-3"),
}
TEN_PROBE_WALLS = 50
"""Cheap first rating of a probe: 200 hands against each of :data:`TOP_NEIGHBOURS` rungs."""
TEN_PROBE_ROUNDS = 2
TEN_ACCEPT = 75.0
"""A probe fills a target within this many points (a quarter of the ~300-point step)."""
TEN_FINAL_WALLS = 250
"""Each pair of neighbouring levels: 1,000 hands, so every new level has 2,000 (orchestrator,
2026-12-08: option c, about 30 thread-hours)."""
TEN_SLOW = {"expert", "expert-old", KNEE}
"""Searches (8-19 s a hand): probes do not play them."""


def ten_targets(ratings: dict[str, float]) -> list[tuple[str, float]]:
    """(new level, target rating) at equal steps between the kept levels' current ratings."""
    kept = list(TEN_KEPT)
    out = []
    for lo, hi in zip(kept, kept[1:], strict=False):
        names = TEN_NEW.get(lo, ())
        r0, r1 = ratings[TEN_KEPT[lo]], ratings[TEN_KEPT[hi]]
        out += [(n, r0 + (i + 1) * (r1 - r0) / (len(names) + 1)) for i, n in enumerate(names)]
    return out


def ten_fill(
    ratings: dict[str, float], targets: list[tuple[str, float]], probes: set[str], final: bool
) -> dict[str, str]:
    """New level -> the nearest unused probe within :data:`TEN_ACCEPT` (any distance if
    ``final``). Kept levels' rungs are never reused."""
    pool = [n for n in probes if n in ratings and n not in TEN_KEPT.values()]
    filled: dict[str, str] = {}
    for level, t in targets:
        left = [n for n in pool if n not in filled.values()]
        if left:
            d, n = min((abs(ratings[n] - t), n) for n in left)
            if final or d <= TEN_ACCEPT:
                filled[level] = n
    return filled


def ten_ladder(filled: dict[str, str]) -> list[tuple[str, str]]:
    """(app level, rung) for all ten, weakest first."""
    out = []
    for lv, rung in TEN_KEPT.items():
        out.append((lv, rung))
        out += [(n, filled[n]) for n in TEN_NEW.get(lv, ()) if n in filled]
    return out


def ordered(pos: dict[str, int], a: str, b: str) -> tuple[str, str]:
    """A pairing in the bots' order: its hand file is ``<a>__<b>`` and its seed follows it."""
    return (a, b) if pos[a] < pos[b] else (b, a)


def stage_ten(out: Path, grading: Path, resamples: int) -> None:
    """Task 48: six new levels between Task 41's four. Probe rounds of short matches find a
    temperature for each target; then every pair of neighbouring levels plays
    :data:`TEN_FINAL_WALLS` walls. Resumable: hands and luck terms in ``grading``, the rounds in
    ``<out>/ten.json`` (started from Task 41's ``top.json``, so its probes and hands count)."""
    import grading_rating as gr  # noqa: PLC0415 (after the env var below is read at import)

    state_path = out / "ten.json"
    src = state_path if state_path.exists() else out / "top.json"
    state: dict[str, Any] = json.loads(src.read_text(encoding="utf-8"))
    state.setdefault("rounds", 0)

    def play(pairs: list[tuple[str, str]], walls: int) -> None:
        """Play and value ``pairs`` to ``walls`` walls, refit, and close the round. The pairs
        are saved first, so a restarted job finishes them before anything else."""
        state["pending"] = [[pairs, walls]] if pairs else []
        write_json(state_path, state)
        write_json(out / "extra_bots.json", state["extra"])  # the workers read it at import
        gr.BOTS.update(state["extra"])
        log(f"play {len(pairs)} pairings, {walls} walls each: {pairs}")
        gr.stage_play(grading, walls, list(gr.BOTS), pairs)
        gr.stage_luck(grading, list(gr.BOTS), old=False, pairs=pairs)
        state["pending"] = []
        refit()

    def refit() -> None:
        games = gr.load(grading, list(gr.BOTS))["games"]
        f = gr.fit(
            gr.adjusted_games(games, "luck", TOP_WEIGHT), gr.zero_luck(games), TOP_SESSION, 0
        )
        state["ratings"] = {n: float(r) for n, r in f["ratings"].items()}
        write_json(state_path, state)

    gr.BOTS.update(state["extra"])
    if src != state_path:  # top.json's ratings are from its last round, on the 443-wall scale
        refit()
    for todo, walls in state.get("pending", []):  # a round a restart cut short
        play([(a, b) for a, b in todo], walls)
    while state["rounds"] < TEN_PROBE_ROUNDS:
        ratings = state["ratings"]
        targets = ten_targets(ratings)
        filled = ten_fill(ratings, targets, set(state["probes"]), final=False)
        open_ = [(lv, t) for lv, t in targets if lv not in filled]
        log(f"round {state['rounds']}: targets {[(lv, round(t)) for lv, t in targets]}")
        log(f"filled {filled}; open {[lv for lv, _ in open_]}")
        if not open_:
            break
        # the greedy network rated level with tau 1 (Task 40), so it anchors the top of the curve
        measured = [(t, ratings[n]) for n, t in state["probes"].items() if n in ratings]
        measured.append((1.0, ratings["net"]))
        new: dict[str, float] = {}
        for _lv, t in open_:
            tau = round(top_tau_for(t, measured), 2)
            while tau_name(tau) in state["probes"]:  # the curve points at a played probe
                tau = round(tau * 1.05, 2)
            name = tau_name(tau)
            state["extra"][name] = net_spec(tau)
            state["probes"][name] = tau
            new[name] = t
            measured.append((tau, t))  # keeps two open targets apart
        gr.BOTS.update(state["extra"])
        pos = {n: i for i, n in enumerate(gr.BOTS)}
        probe_pairs: set[tuple[str, str]] = set()
        for p, t in new.items():
            near = sorted(
                (n for n in ratings if n not in TEN_SLOW and n != p),
                key=lambda n: abs(ratings[n] - t),
            )[:TOP_NEIGHBOURS]
            probe_pairs.update(ordered(pos, p, n) for n in near)
        state["rounds"] += 1
        play(sorted(probe_pairs, key=lambda ab: (pos[ab[0]], pos[ab[1]])), TEN_PROBE_WALLS)

    ratings = state["ratings"]
    # chosen once: a restart keeps the levels whose final pairings are already under way
    filled = state.get("filled") or ten_fill(
        ratings, ten_targets(ratings), set(state["probes"]), final=True
    )
    state["filled"] = filled
    ladder = ten_ladder(filled)
    pos = {n: i for i, n in enumerate(gr.BOTS)}
    play(
        [ordered(pos, a, b) for (_, a), (_, b) in zip(ladder, ladder[1:], strict=False)],
        TEN_FINAL_WALLS,
    )
    games = gr.load(grading, list(gr.BOTS))["games"]
    final = gr.fit(
        gr.adjusted_games(games, "luck", TOP_WEIGHT), gr.zero_luck(games), TOP_SESSION, resamples
    )
    ten_report(out, state, ten_ladder(filled), final, games)


def ten_report(
    out: Path,
    state: dict[str, Any],
    ladder: list[tuple[str, str]],
    final: dict[str, Any],
    games: list[Any],
) -> dict[str, Any]:
    """``ten_result.json``, ``ten.md`` and the ``ten`` key of ``ladder.json``."""
    ratings = {n: float(r) for n, r in final["ratings"].items()}
    ranges = {n: [round(x) for x in final["range95"].get(n, (r, r))] for n, r in ratings.items()}
    targets = dict(ten_targets(ratings))
    levels: list[dict[str, Any]] = []
    for lv, rung in ladder:
        spec = state["extra"].get(rung, LEVELS.get(rung, rung))
        levels.append(
            {
                "app_level": lv,
                "rung": rung,
                "setting": spec,
                "temperature": temperature_of(spec),
                "target": round(targets[lv]) if lv in targets else None,
                "rating": round(ratings[rung]),
                "range95": ranges[rung],
                "hands": sum(rung in g["players"] for g in games),
            }
        )
    overlaps = [
        [a["app_level"], b["app_level"]]
        for a, b in zip(levels, levels[1:], strict=False)
        if a["range95"][1] >= b["range95"][0]
    ]
    res = {
        "task": 48,
        "session_walls": TOP_SESSION,
        "luck_weight": TOP_WEIGHT,
        "hands": len(games),
        "levels": levels,
        "overlapping_neighbours": overlaps,
        "ratings": {n: {"rating": round(r), "range95": ranges[n]} for n, r in ratings.items()},
    }
    write_json(out / "ten_result.json", res)
    lad = out / "ladder.json"
    if lad.exists():
        d = json.loads(lad.read_text(encoding="utf-8"))
        d["ten"] = res
        write_json(lad, d)
    lines = [
        "| level | rung | setting | rating | 95 % range | target | hands |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    for row in levels:
        lines.append(
            f"| {row['app_level']} | `{row['rung']}` | `{row['setting']}` | {row['rating']} | "
            f"[{row['range95'][0]}, {row['range95'][1]}] | {row['target'] or ''} | {row['hands']} |"
        )
    lines.append(f"\nNeighbours whose ranges overlap: {overlaps or 'none'}")
    (out / "ten.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "stage", choices=["timing", "span", "rungs", "fit", "report", "all", "top", "ten"]
    )
    ap.add_argument(
        "--grading", default="runs/p13_grading", help="top: Task 43's hands and luck terms"
    )
    ap.add_argument("--walls", type=int, default=50, help="top: walls a pairing")
    ap.add_argument("--resamples", type=int, default=200, help="top: bootstrap resamples")
    ap.add_argument("--refit", action="store_true", help="top: refit recorded hands, play none")
    ap.add_argument("--quick", action="store_true", help="1/25 of the walls, cheap searches")
    ap.add_argument("--session", type=int, default=chess.SESSION_DEALS)
    ap.add_argument("--zero-rating", type=float, default=chess.RANDOM_RATING)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    os.chdir(ROOT)
    import mahjong

    if not Path(mahjong.__file__).resolve().is_relative_to(ROOT):
        sys.exit(f"mahjong imports from {mahjong.__file__}, not from {ROOT}")
    if args.stage in ("top", "ten"):
        out = Path(args.out) if args.out else ROOT / "runs" / "p13_ladder"
        out.mkdir(parents=True, exist_ok=True)
        os.environ["GRADING_EXTRA_BOTS"] = str(out / "extra_bots.json")
        grading = Path(args.grading)
        write_json(out / "extra_bots.json", {})  # replaced by the stage before the first play
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        if args.stage == "ten":
            stage_ten(out, grading if grading.is_absolute() else ROOT / grading, args.resamples)
            return
        stage_top(
            out,
            grading if grading.is_absolute() else ROOT / grading,
            args.walls,
            args.resamples,
            args.refit,
        )
        return
    default_out = ROOT / "runs" / ("p13_ladder_quick" if args.quick else "p13_ladder")
    out = Path(args.out) if args.out else default_out
    lad = Ladder(out, args.quick, args.session, args.zero_rating)
    stages = ["timing", "span", "rungs", "fit", "report"] if args.stage == "all" else [args.stage]
    fns = {
        "timing": stage_timing,
        "span": stage_span,
        "rungs": stage_rungs,
        "fit": stage_fit,
        "report": stage_report,
    }
    for st in stages:
        log(f"== stage {st} ({'quick' if args.quick else 'full'}) -> {out}")
        progress(out, f"stage {st} started")
        fns[st](lad)
    progress(out, f"finished {args.stage}")


if __name__ == "__main__":
    main()
