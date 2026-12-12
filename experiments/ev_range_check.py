"""The range-EV check of the hint's EV: the tables of
`docs/study-results/2026-12-10-hint-ev-range-check.md` from the files the `evcheck`
program writes (`crates/evcheck`, queued by `experiments/ev_range_check_job.ps1`).

    python experiments/ev_range_check.py report   --run runs/evcheck/main
                                                  [--big runs/evcheck/big] [--out summary.json]
    python experiments/ev_range_check.py validate --run runs/evcheck/val-sampler [--out v.json]
    python experiments/ev_range_check.py subset   --big runs/evcheck/big [--out big.json]

`report --big` adds the positions of the big run (more layouts on fewer positions), cut to
the first `--layouts` layouts of each half so that every position has the same benchmark size.

Words used below (the study explains them with examples):

* benchmark EV of a move: its mean points over the sampled layouts, every seat played
  on by the network at temperature 1. It comes as two independent halves `b1`, `b2`.
* stated EV: what the app's `steady` search gives the move on one seed.
* noise-corrected: the two halves have independent errors, so for any number `x` that
  does not depend on them, the mean of `(b1 - x) * (b2 - x)` estimates the mean of
  `(B - x)^2` for the true benchmark `B` with no error term of the benchmark left in.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import glob
import json
import math
import os
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

STAGES = [(0, 11), (12, 23), (24, 35), (36, 47), (48, 999)]
CLOSE = [(0.0, 0.5), (0.5, 2.0), (2.0, 6.0), (6.0, 1e9)]


# ----- loading ---------------------------------------------------------------------


class Pos:
    """One position of a `run`: benchmark halves, stated EVs and the hint's moves."""

    def __init__(self, d: dict[str, Any], layouts: int = 0, skip: int = 0):
        """`layouts` > 0 keeps that many layouts of each half, after the first `skip`."""
        self.id: int = d["id"]
        self.seat: int = d["seat"]
        self.discards: int = d["discards"]
        self.call: bool = d["call"]
        self.win_legal: bool = d["win_legal"]
        self.legal: list[int] = d["legal"]
        self.points = [np.asarray(h["points"], dtype=float) for h in d["halves"]]
        if layouts or skip:
            self.points = [pt[skip : skip + layouts if layouts else None] for pt in self.points]
        self.mix: dict[str, Any] | None = d.get("mix")
        self.b = [p.mean(axis=0) for p in self.points]
        self.bm = (self.b[0] + self.b[1]) / 2.0
        self.s = np.asarray([st["mean"] for st in d["stated"]], dtype=float)
        index = {c: i for i, c in enumerate(self.legal)}
        # The hint's moves on each seed, best stated mean first (the app's order).
        self.first = np.asarray([index[st["hint"][0][0]] for st in d["stated"]])
        self.hint3 = sorted(index[c] for c, _ in d["stated"][0]["hint"])
        self.pick: int = index[d["net_top3"][0]]
        self.prob = np.exp(np.asarray(d["model_logp"], dtype=float))
        self.value: float | None = d.get("net_value")
        self.complete = all(st["complete"] for st in d["stated"])
        self.hint_same: bool = d["hint_same_as_all"]
        self.halves = d["halves"]
        self.seconds = d.get("seconds", {})
        self.hidden_drawn: int = d.get("hidden_drawn", 0)


def load_run(folder: str, layouts: int = 0, skip: int = 0) -> list[Pos]:
    """Every position file of a run folder, by id (see `Pos` for `layouts`, `skip`)."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "pos-*.json"))):
        with open(f, encoding="utf-8") as fh:
            out.append(Pos(json.load(fh), layouts, skip))
    return out


def mix_summary(ps: list[Pos]) -> dict[str, Any]:
    """The mixing measure over positions: how far (share of the opponents' concealed
    tiles that differ) a sample is from the real layout, and from a sample of the other
    walk. Equal when the walks have forgotten their start; see the study, section 4."""
    m = [p.mix for p in ps if p.mix]
    if not m:
        return {}
    to_real = np.array([(x["truth_a"] + x["truth_b"]) / 2 for x in m])
    between = np.array([x["a_b"] for x in m])
    d = between - to_real
    return {
        "positions": len(m),
        "sample_to_real": float(to_real.mean()),
        "sample_to_sample_of_other_walk": float(between.mean()),
        "difference": [
            float(d.mean()),
            float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan"),
        ],
        "ratio": float(between.mean() / to_real.mean()) if to_real.mean() > 0 else float("nan"),
        "next_sample_same_walk": [float(np.mean([x["lag"][i] for x in m])) for i in range(6)],
    }


# ----- the estimators (one position at a time, pooled afterwards) --------------------


def error_terms(p: Pos, moves: list[int]) -> dict[str, float]:
    """Sums over `moves` for the EV error of a stated number against the benchmark:
    `sq` = sum of the noise-corrected squared error of one seed's stated EV, `seed` =
    sum of the between-seed variance of the stated EV, `diff` = sum of stated minus
    benchmark, `n` = moves."""
    s = p.s[:, moves]
    b1, b2 = p.b[0][moves], p.b[1][moves]
    sq = float(((s - b1) * (s - b2)).mean(axis=0).sum())
    seed = float(s.var(axis=0, ddof=1).sum()) if len(s) > 1 else 0.0
    diff = float((s.mean(axis=0) - (b1 + b2) / 2).sum())
    return {"sq": sq, "seed": seed, "diff": diff, "n": float(len(moves))}


def share_terms(p: Pos, moves: list[int]) -> dict[str, float]:
    """The share's two sums for one position, averaged over seeds. For a seed, with
    `f` the hint's first move on that seed and `diff(m) = EV(m) - EV(f)`:
    `num` = sum over the other moves of (bench diff - stated diff)^2 and `den` = sum
    of bench diff^2, both noise-corrected (products of the two halves)."""
    num = den = 0.0
    for k in range(len(p.s)):
        f = int(p.first[k])
        ms = [m for m in moves if m != f]
        if not ms:
            continue
        sd = p.s[k, ms] - p.s[k, f]
        d1 = p.b[0][ms] - p.b[0][f]
        d2 = p.b[1][ms] - p.b[1][f]
        num += float(((d1 - sd) * (d2 - sd)).sum())
        den += float((d1 * d2).sum())
    k = float(len(p.s))
    return {"num": num / k, "den": den / k}


def share_terms_seed_mean(p: Pos, moves: list[int]) -> dict[str, float]:
    """The same with the stated EV averaged over the seeds (the search's systematic
    part): the reference move is the best of the hint's three on the averaged EV, and
    the seed noise left in the average (variance / seeds) is subtracted."""
    k = len(p.s)
    sbar = p.s.mean(axis=0)
    f = max(p.hint3, key=lambda m: sbar[m])
    ms = [m for m in moves if m != f]
    if not ms:
        return {"num": 0.0, "den": 0.0}
    sdk = p.s[:, ms] - p.s[:, [f]]
    sd = sdk.mean(axis=0)
    noise = float(sdk.var(axis=0, ddof=1).sum()) / k if k > 1 else 0.0
    d1 = p.b[0][ms] - p.b[0][f]
    d2 = p.b[1][ms] - p.b[1][f]
    return {"num": float(((d1 - sd) * (d2 - sd)).sum()) - noise, "den": float((d1 * d2).sum())}


def cross_regret(p: Pos, chosen: int, among: list[int]) -> float:
    """Benchmark EV given up by `chosen` against the benchmark's best move of `among`:
    one half picks the best move, the other half values it (and the other way round),
    so the noise that made a move look best does not flatter it."""
    out = 0.0
    for pick, val in ((0, 1), (1, 0)):
        best = max(among, key=lambda m: p.b[pick][m])
        out += p.b[val][best] - p.b[val][chosen]
    return out / 2.0


def choice_terms(p: Pos) -> dict[str, float]:
    """Per position: what the hint's first move gives up, and the seed flips."""
    k = len(p.s)
    everything = list(range(len(p.legal)))
    sbar = p.s.mean(axis=0)
    steady_mean_best = max(p.hint3, key=lambda m: sbar[m])
    counts = np.bincount(p.first, minlength=len(p.legal))
    mode = int(counts.argmax())
    out = {
        "regret_all": float(np.mean([cross_regret(p, int(f), everything) for f in p.first])),
        "regret_hint3": float(np.mean([cross_regret(p, int(f), p.hint3) for f in p.first])),
        # Picked and valued on the same numbers: biased up (an upper bound).
        "regret_all_upper": float(np.mean([p.bm.max() - p.bm[f] for f in p.first])),
        "regret_hint3_upper": float(np.mean([p.bm[p.hint3].max() - p.bm[f] for f in p.first])),
        "regret_pick_all": cross_regret(p, p.pick, everything),
        "first_minus_pick": float(np.mean([p.bm[f] - p.bm[p.pick] for f in p.first])),
        "first_is_pick": float(np.mean(p.first == p.pick)),
        "bias_first": float(np.mean([p.s[i, f] - p.bm[f] for i, f in enumerate(p.first)])),
        "bias_pick": float(sbar[p.pick] - p.bm[p.pick]),
        "all_agree": float(counts.max() == k),
        "mode_minus_first": float(np.mean([p.bm[mode] - p.bm[f] for f in p.first])),
        "meanbest_minus_first": float(np.mean([p.bm[steady_mean_best] - p.bm[f] for f in p.first])),
    }
    # Seed pairs that name different first moves: the true EV gap between the two.
    pairs = gap2 = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            a, b = int(p.first[i]), int(p.first[j])
            if a != b:
                pairs += 1
                gap2 += (p.b[0][a] - p.b[0][b]) * (p.b[1][a] - p.b[1][b])
    total_pairs = k * (k - 1) / 2
    out["flip_pairs"] = pairs
    out["flip_gap2"] = gap2
    out["flip_rate"] = pairs / total_pairs if total_pairs else 0.0
    # For scale: the same gap between the hint's first and second move on each seed.
    g2 = 0.0
    for i in range(k):
        order = sorted(p.hint3, key=lambda m: -p.s[i, m])
        if len(order) > 1:
            a, b = order[0], order[1]
            g2 += (p.b[0][a] - p.b[0][b]) * (p.b[1][a] - p.b[1][b])
    out["top2_gap2"] = g2 / k
    return out


def batch_se2(points: np.ndarray, size: int) -> np.ndarray:
    """Squared standard error of each column's mean from the means of consecutive
    batches of `size` rows (honest when neighbouring layouts are alike)."""
    n = (len(points) // size) * size
    if n < 2 * size:
        return np.full(points.shape[1], np.nan)
    means = points[:n].reshape(n // size, size, -1).mean(axis=1)
    return means.var(axis=0, ddof=1) / len(means)


def bench_error_terms(p: Pos) -> dict[str, float]:
    """The benchmark's own error per move of one position: squared standard errors of
    a move's EV (both halves together) three ways, and of a move's difference to the
    hint's first move (seed 0)."""
    m = len(p.legal)
    half = float(((p.b[0] - p.b[1]) ** 2).sum()) / 4.0
    iid = sum(float(pt.var(axis=0, ddof=1).sum()) / len(pt) for pt in p.points) / 4.0
    batch = sum(float(np.nansum(batch_se2(pt, 16))) for pt in p.points) / 4.0
    f = int(p.first[0])
    others = [x for x in range(m) if x != f]
    d = [pt[:, others] - pt[:, [f]] for pt in p.points]
    dhalf = float(((d[0].mean(axis=0) - d[1].mean(axis=0)) ** 2).sum()) / 4.0
    diid = sum(float(x.var(axis=0, ddof=1).sum()) / len(x) for x in d) / 4.0
    sd_pair = float(np.mean([x.std(axis=0, ddof=1).mean() for x in d])) if others else float("nan")
    return {
        "n": float(m),
        "half": half,
        "iid": iid,
        "batch": batch,
        "dn": float(len(others)),
        "dhalf": dhalf,
        "diid": diid,
        "sd_pair": sd_pair,
        "sd_move": float(np.mean([pt.std(axis=0, ddof=1).mean() for pt in p.points])),
    }


def value_terms(p: Pos) -> dict[str, float] | None:
    """The plain network's value of the position against the benchmark EV of the
    model's own (sampled) move: the policy-weighted benchmark."""
    if p.value is None:
        return None
    t1, t2 = float(p.prob @ p.b[0]), float(p.prob @ p.b[1])
    return {"sq": (p.value - t1) * (p.value - t2), "diff": p.value - (t1 + t2) / 2.0}


# ----- pooling -----------------------------------------------------------------------


def ratio_ci(
    num: np.ndarray, den: np.ndarray, rng: np.random.Generator, n: int = 2000
) -> list[float]:
    """Bootstrap 95 % range over positions of `1 - sum(num) / sum(den)`."""
    if len(num) < 2:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, len(num), size=(n, len(num)))
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = 1.0 - num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def mean_se(x: np.ndarray) -> list[float]:
    """Mean and its standard error over positions."""
    if len(x) == 0:
        return [float("nan"), float("nan")]
    se = float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")
    return [float(x.mean()), se]


def root(x: float) -> float:
    """Signed square root: a noise-corrected square can come out a little below 0."""
    return math.copysign(math.sqrt(abs(x)), x)


def summarise(ps: list[Pos], seed: int = 1) -> dict[str, Any]:
    """Every score of the study for a set of positions."""
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"positions": len(ps)}
    if not ps:
        return out
    for scope in ("all", "hint3"):
        moves: Callable[[Pos], list[int]] = (
            (lambda p: list(range(len(p.legal)))) if scope == "all" else (lambda p: p.hint3)
        )
        e = [error_terms(p, moves(p)) for p in ps]
        n = sum(x["n"] for x in e)
        mse = sum(x["sq"] for x in e) / n
        seedvar = sum(x["seed"] for x in e) / n
        # Bootstrap range of the systematic RMS over positions.
        sq = np.array([x["sq"] for x in e])
        sv = np.array([x["seed"] for x in e])
        nn = np.array([x["n"] for x in e])
        idx = rng.integers(0, len(ps), size=(2000, len(ps)))
        sysb = (sq[idx].sum(axis=1) - sv[idx].sum(axis=1)) / nn[idx].sum(axis=1)
        totb = sq[idx].sum(axis=1) / nn[idx].sum(axis=1)
        out[f"error_{scope}"] = {
            "moves": n,
            "rms_total": root(mse),
            "rms_seed_noise": root(seedvar),
            "rms_systematic": root(mse - seedvar),
            "rms_total_ci": [
                root(float(np.percentile(totb, 2.5))),
                root(float(np.percentile(totb, 97.5))),
            ],
            "rms_systematic_ci": [
                root(float(np.percentile(sysb, 2.5))),
                root(float(np.percentile(sysb, 97.5))),
            ],
            "mean_stated_minus_bench": sum(x["diff"] for x in e) / n,
        }
        for name, fn in (("share", share_terms), ("share_seed_mean", share_terms_seed_mean)):
            t = [fn(p, moves(p)) for p in ps]
            num = np.array([x["num"] for x in t])
            den = np.array([x["den"] for x in t])
            pairs = sum(max(len(moves(p)) - 1, 0) for p in ps)
            out[f"{name}_{scope}"] = {
                "share": float(1.0 - num.sum() / den.sum()) if den.sum() != 0 else float("nan"),
                "ci": ratio_ci(num, den, rng),
                "rms_bench_diff": root(float(den.sum()) / max(pairs, 1)),
                "rms_diff_error": root(float(num.sum()) / max(pairs, 1)),
                "diffs": pairs,
            }
    c = [choice_terms(p) for p in ps]
    for key in (
        "regret_all",
        "regret_hint3",
        "regret_all_upper",
        "regret_hint3_upper",
        "regret_pick_all",
        "first_minus_pick",
        "first_is_pick",
        "bias_first",
        "bias_pick",
        "all_agree",
        "flip_rate",
        "mode_minus_first",
        "meanbest_minus_first",
    ):
        out[key] = mean_se(np.array([x[key] for x in c]))
    pairs = sum(x["flip_pairs"] for x in c)
    out["flip_gap_rms"] = root(sum(x["flip_gap2"] for x in c) / pairs) if pairs else float("nan")
    out["flip_pairs"] = pairs
    out["top2_gap_rms"] = root(float(np.mean([x["top2_gap2"] for x in c])))
    b = [bench_error_terms(p) for p in ps]
    n = sum(x["n"] for x in b)
    dn = max(sum(x["dn"] for x in b), 1.0)
    out["bench"] = {
        "se_move_half_vs_half": math.sqrt(sum(x["half"] for x in b) / n),
        "se_move_iid": math.sqrt(sum(x["iid"] for x in b) / n),
        "se_move_batch16": math.sqrt(sum(x["batch"] for x in b) / n),
        "se_diff_half_vs_half": math.sqrt(sum(x["dhalf"] for x in b) / dn),
        "se_diff_iid": math.sqrt(sum(x["diid"] for x in b) / dn),
        "sd_one_playout": float(np.mean([x["sd_move"] for x in b])),
        "sd_paired_diff": float(np.nanmean([x["sd_pair"] for x in b])),
        "layouts": float(np.mean([sum(len(pt) for pt in p.points) for p in ps])),
    }
    v = [x for x in (value_terms(p) for p in ps) if x is not None]
    if v:
        out["net_value"] = {
            "rms": root(float(np.mean([x["sq"] for x in v]))),
            "bias": mean_se(np.array([x["diff"] for x in v])),
        }
    return out


def closeness(p: Pos) -> float:
    """Stated gap between the best and the second of the hint's three moves, on the
    EV averaged over seeds."""
    v = sorted((float(x) for x in p.s.mean(axis=0)[p.hint3]), reverse=True)
    return v[0] - v[1] if len(v) > 1 else float("inf")


def groups(ps: list[Pos]) -> dict[str, list[Pos]]:
    """The study's cuts of the positions."""
    g: dict[str, list[Pos]] = {"all": ps}
    for lo, hi in STAGES:
        name = f"stage {lo}-{hi}" if hi < 999 else f"stage {lo}+"
        g[name] = [p for p in ps if lo <= p.discards <= hi]
    g["dealer (seat 0)"] = [p for p in ps if p.seat == 0]
    for s in (1, 2, 3):
        g[f"seat {s}"] = [p for p in ps if p.seat == s]
    g["turn decisions"] = [p for p in ps if not p.call]
    g["call decisions"] = [p for p in ps if p.call]
    for lo, hi in CLOSE:
        name = f"stated gap {lo:g}-{hi:g}" if hi < 1e8 else f"stated gap {lo:g}+"
        g[name] = [p for p in ps if lo <= closeness(p) < hi]
    return g


# ----- report ------------------------------------------------------------------------


def fmt(x: float, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def pm(v: list[float], d: int = 2) -> str:
    return f"{fmt(v[0], d)} ± {fmt(v[1], d)}"


def rng_(v: list[float], d: int = 2) -> str:
    return f"{fmt(v[0], d)} to {fmt(v[1], d)}"


def table(rows: list[list[str]], head: list[str]) -> str:
    lines = [
        "| " + " | ".join(head) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def report_tables(summaries: dict[str, dict[str, Any]]) -> str:
    """The Markdown tables of the study from `summaries` (group name to `summarise`)."""
    parts = []
    rows = []
    for name, s in summaries.items():
        if s["positions"] < 2:
            continue
        ea, eh = s["error_all"], s["error_hint3"]
        rows.append(
            [
                name,
                str(s["positions"]),
                fmt(eh["rms_total"]),
                fmt(eh["rms_seed_noise"]),
                fmt(eh["rms_systematic"]),
                fmt(ea["rms_total"]),
                fmt(ea["rms_seed_noise"]),
                fmt(ea["rms_systematic"]),
                pm(s["bias_first"]),
                pm(s["bias_pick"]),
            ]
        )
    parts.append(
        "EV error in points (RMS = root mean square), noise-corrected\n\n"
        + table(
            rows,
            [
                "Positions",
                "n",
                "3 priced: total",
                "seed noise",
                "systematic",
                "all moves: total",
                "seed noise",
                "systematic",
                "bias, hint's first move",
                "bias, network's move",
            ],
        )
    )
    rows = []
    for name, s in summaries.items():
        if s["positions"] < 2:
            continue
        a, h = s["share_all"], s["share_hint3"]
        am, hm = s["share_seed_mean_all"], s["share_seed_mean_hint3"]
        rows.append(
            [
                name,
                str(s["positions"]),
                fmt(h["share"]),
                rng_(h["ci"]),
                fmt(hm["share"]),
                fmt(h["rms_bench_diff"]),
                fmt(h["rms_diff_error"]),
                fmt(a["share"]),
                rng_(a["ci"]),
                fmt(am["share"]),
                fmt(a["rms_bench_diff"]),
                fmt(a["rms_diff_error"]),
            ]
        )
    parts.append(
        "Share of the benchmark's move-to-move differences the stated EV gets right\n\n"
        + table(
            rows,
            [
                "Positions",
                "n",
                "3 priced: share",
                "95 % range",
                "seed-mean share",
                "RMS true diff",
                "RMS diff error",
                "all moves: share",
                "95 % range",
                "seed-mean share",
                "RMS true diff",
                "RMS diff error",
            ],
        )
    )
    rows = []
    for name, s in summaries.items():
        if s["positions"] < 2:
            continue
        rows.append(
            [
                name,
                str(s["positions"]),
                pm(s["regret_all"]),
                fmt(s["regret_all_upper"][0]),
                pm(s["regret_hint3"]),
                fmt(s["regret_hint3_upper"][0]),
                pm(s["regret_pick_all"]),
                pm(s["first_minus_pick"]),
                fmt(100 * s["first_is_pick"][0], 1),
                fmt(100 * s["flip_rate"][0], 1),
                fmt(100 * (1 - s["all_agree"][0]), 1),
                fmt(s["flip_gap_rms"]),
                fmt(s["top2_gap_rms"]),
                pm(s["meanbest_minus_first"]),
            ]
        )
    parts.append(
        "Benchmark EV given up by the hint's first move, and the seed flips\n\n"
        + table(
            rows,
            [
                "Positions",
                "n",
                "vs benchmark-best of all moves (lower bound)",
                "upper bound",
                "vs best of the 3 priced (lower bound)",
                "upper bound",
                "network's move vs best of all",
                "hint's first minus network's move",
                "first = network's move %",
                "two seeds differ %",
                "not all seeds agree %",
                "RMS true gap of a flip",
                "RMS true gap first to second",
                "lost to flips",
            ],
        )
    )
    rows = []
    for name, s in summaries.items():
        if s["positions"] < 2:
            continue
        b = s["bench"]
        nv = s.get("net_value")
        rows.append(
            [
                name,
                str(s["positions"]),
                fmt(b["layouts"], 0),
                fmt(b["se_move_half_vs_half"]),
                fmt(b["se_move_iid"]),
                fmt(b["se_move_batch16"]),
                fmt(b["se_diff_half_vs_half"]),
                fmt(b["se_diff_iid"]),
                fmt(b["sd_one_playout"], 1),
                fmt(b["sd_paired_diff"], 1),
                fmt(nv["rms"]) if nv else "n/a",
                pm(nv["bias"]) if nv else "n/a",
            ]
        )
    parts.append(
        "The benchmark's own error (standard error, points), and the plain value head\n\n"
        + table(
            rows,
            [
                "Positions",
                "n",
                "layouts",
                "SE of a move's EV: half against half",
                "from the spread",
                "from batches of 16",
                "SE of a difference: half against half",
                "from the spread",
                "SD of one play-out",
                "SD of a paired difference",
                "value head RMS error",
                "value head bias",
            ],
        )
    )
    return "\n\n".join(parts)


def cmd_report(args: argparse.Namespace) -> None:
    ps = load_run(args.run)
    if args.big:
        ps += load_run(args.big, layouts=args.layouts)
        ps.sort(key=lambda p: p.id)
    kept = [p for p in ps if not p.win_legal]
    info = {
        "positions": len(ps),
        "with_a_legal_win": len(ps) - len(kept),
        "incomplete_searches": sum(not p.complete for p in ps),
        "hint_differs_from_all_moves_call": sum(not p.hint_same for p in ps),
        "thread_hours": {
            k: sum(p.seconds.get(k, 0.0) for p in ps) / 3600.0 for k in ("walk", "play", "stated")
        },
        "walk": walk_stats(ps),
        "mix": {
            name: mix_summary(g)
            for name, g in groups(ps).items()
            if name == "all" or name.startswith("stage")
        },
        "mean_legal_moves": float(np.mean([len(p.legal) for p in kept])) if kept else 0.0,
    }
    summaries = {name: summarise(g) for name, g in groups(kept).items()}
    summaries["with a legal win (left out above)"] = summarise([p for p in ps if p.win_legal])
    print(json.dumps(info, indent=1))
    print(report_tables(summaries))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"info": info, "groups": summaries}, f, indent=1)


def walk_stats(ps: list[Pos]) -> dict[str, float]:
    """Proposals, acceptances and distinct layouts of the walks of a run."""
    st = [h["stats"] for p in ps for h in p.halves]
    if not st:
        return {}
    tot = {k: float(sum(s[k] for s in st)) for k in st[0]}
    return {
        "walks": float(len(st)),
        "steps_per_walk": tot["steps"] / len(st),
        "weighed_share_of_steps": tot["weighed"] / tot["steps"],
        "accepted_share_of_steps": tot["accepted"] / tot["steps"],
        "accepted_share_of_weighed": tot["accepted"] / max(tot["weighed"], 1.0),
        "network_calls_per_step": tot["evals"] / tot["steps"],
        "distinct_layouts_share": float(
            np.mean([h["distinct"] / len(h["logw"]) for p in ps for h in p.halves])
        ),
        "min_distinct_layouts_share": float(
            min(h["distinct"] / len(h["logw"]) for p in ps for h in p.halves)
        ),
        "mean_distance_from_real_layout": float(
            np.mean([np.mean(h["dist"]) for p in ps for h in p.halves])
        ),
    }


# ----- the sampler's validation ------------------------------------------------------


def reliability(pred: np.ndarray, truth: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Rows of a reliability table: cells binned by predicted chance."""
    rows = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (pred >= lo) & ((pred < hi) | ((i == bins - 1) & (pred <= hi)))
        if m.sum() == 0:
            continue
        obs = float(truth[m].mean())
        rows.append(
            {
                "from": float(lo),
                "to": float(hi),
                "cells": float(m.sum()),
                "predicted": float(pred[m].mean()),
                "observed": obs,
                "se": float(math.sqrt(max(obs * (1 - obs), 1e-9) / m.sum())),
            }
        )
    return rows


def rank_of_truth(truth: float, logw: np.ndarray, rng: np.random.Generator) -> float:
    """Where the real layout's log weight falls among the samples', 0 to 1 (ties are
    broken at random)."""
    below = float((logw < truth - 1e-9).sum())
    ties = float((np.abs(logw - truth) <= 1e-9).sum())
    return (below + rng.random() * (ties + 1)) / (len(logw) + 1)


def agreement(a1: np.ndarray, a2: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> dict[str, float]:
    """Do two samplers agree within their own noise? `a1`, `a2`: two independent runs
    of sampler A (any shape), `b1`, `b2`: of sampler B. The mean square of
    (mean of A's runs - mean of B's runs) is compared with what the runs' own scatter
    predicts, (MS(a1 - a2) + MS(b1 - b2)) / 4. A ratio near 1: no difference found."""
    ms_a = float(np.mean((a1 - a2) ** 2))
    ms_b = float(np.mean((b1 - b2) ** 2))
    ms_ab = float(np.mean(((a1 + a2) / 2 - (b1 + b2) / 2) ** 2))
    expected = (ms_a + ms_b) / 4
    return {
        "rms_a_runs": math.sqrt(ms_a),
        "rms_b_runs": math.sqrt(ms_b),
        "rms_between": math.sqrt(ms_ab),
        "rms_expected": math.sqrt(expected),
        "ratio": ms_ab / expected if expected > 0 else float("nan"),
        "excess_rms": root(ms_ab - expected),
    }


def one_against_two(c: np.ndarray, a1: np.ndarray, a2: np.ndarray) -> dict[str, float]:
    """One run of sampler C against two runs of sampler A, assuming C scatters like one
    run of A: MS(c - mean of A) should be 3/4 of MS(a1 - a2)."""
    ms_a = float(np.mean((a1 - a2) ** 2))
    ms = float(np.mean((c - (a1 + a2) / 2) ** 2))
    expected = 0.75 * ms_a
    return {
        "rms_between": math.sqrt(ms),
        "rms_expected": math.sqrt(expected),
        "ratio": ms / expected if expected > 0 else float("nan"),
        "excess_rms": root(ms - expected),
    }


def boot_ratio(per_pos: list[tuple[float, float]], rng: np.random.Generator) -> list[float]:
    """Bootstrap range over positions of sum(observed) / sum(expected)."""
    arr = np.array(per_pos)
    idx = rng.integers(0, len(arr), size=(2000, len(arr)))
    v = arr[idx, 0].sum(axis=1) / arr[idx, 1].sum(axis=1)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def cmd_validate(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(1)
    files = sorted(glob.glob(os.path.join(args.run, "pos-*.json")))
    ds = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            ds.append(json.load(fh))
    out: dict[str, Any] = {"positions": len(ds)}
    names = ["plain_a", "plain_b", "temper_a", "temper_b", "mild_a", "mild_b", "cold"]
    cells = {n: [] for n in names}
    truth = []
    for d in ds:
        mask = np.asarray(d["open"], dtype=bool)
        truth.append(np.asarray(d["truth"], dtype=float)[mask])
        for n in names:
            cells[n].append(np.asarray(d["walks"][n]["hold"], dtype=float)[mask])
    t = np.concatenate(truth)
    c = {n: np.concatenate(v) for n, v in cells.items()}
    out["cells"] = int(len(t))
    out["reliability"] = {n: reliability(c[n], t) for n in ("plain_a", "cold", "temper_a")}
    # Brier score against always saying the base rate.
    base = float(t.mean())
    out["brier"] = {n: float(np.mean((c[n] - t) ** 2)) for n in names}
    out["brier"]["base_rate_only"] = float(np.mean((base - t) ** 2))
    ranks = np.array(
        [rank_of_truth(d["true_logw"], np.asarray(d["walks"]["plain_a"]["logw"]), rng) for d in ds]
    )
    hist, _ = np.histogram(ranks, bins=5, range=(0, 1))
    ks = (
        float(np.max(np.abs(np.sort(ranks) - (np.arange(len(ranks)) + 0.5) / len(ranks))))
        if len(ranks)
        else float("nan")
    )
    out["rank"] = {
        "mean": float(ranks.mean()),
        "se": float(ranks.std(ddof=1) / math.sqrt(len(ranks))),
        "fifths": hist.tolist(),
        "ks": ks,
        "ks_5pct_line": 1.36 / math.sqrt(max(len(ranks), 1)),
    }
    cr = np.array(
        [rank_of_truth(d["true_logw"], np.asarray(d["walks"]["cold"]["logw"]), rng) for d in ds]
    )
    hist, _ = np.histogram(cr, bins=5, range=(0, 1))
    out["rank_cold"] = {
        "mean": float(cr.mean()),
        "se": float(cr.std(ddof=1) / math.sqrt(len(cr))),
        "fifths": hist.tolist(),
    }
    out["hold_cold_vs_plain"] = one_against_two(c["cold"], c["plain_a"], c["plain_b"])
    for label, ta, tb in (("tempered", "temper_a", "temper_b"), ("mild", "mild_a", "mild_b")):
        out[f"hold_plain_vs_{label}"] = agreement(c["plain_a"], c["plain_b"], c[ta], c[tb])
        per = []
        for i in range(len(ds)):
            a = agreement(cells["plain_a"][i], cells["plain_b"][i], cells[ta][i], cells[tb][i])
            n = len(cells[ta][i])
            per.append((a["rms_between"] ** 2 * n, a["rms_expected"] ** 2 * n))
        out[f"hold_plain_vs_{label}"]["ratio_ci"] = boot_ratio(per, rng)
        out[f"{label}_ess_share"] = float(
            np.mean([d["walks"][ta]["ess"] / len(d["walks"][ta]["logw"]) for d in ds])
        )
    per = []
    for i in range(len(ds)):
        a = one_against_two(cells["cold"][i], cells["plain_a"][i], cells["plain_b"][i])
        per.append(
            (
                a["rms_between"] ** 2 * len(cells["cold"][i]),
                a["rms_expected"] ** 2 * len(cells["cold"][i]),
            )
        )
    out["hold_cold_vs_plain"]["ratio_ci"] = boot_ratio(per, rng)
    # The same for the benchmark EV of every legal move, and for differences to the
    # position's mean over moves (what the scores use).
    if ds and ds[0]["walks"]["plain_a"]["ev"]:
        for label, centre in (("ev", False), ("ev_diff", True)):
            ev = {}
            for n in names:
                rows = []
                for d in ds:
                    x = np.asarray(d["walks"][n]["ev"], dtype=float)
                    rows.append(x - x.mean() if centre else x)
                ev[n] = rows
            cat = {n: np.concatenate(v) for n, v in ev.items()}
            out[f"{label}_cold_vs_plain"] = one_against_two(
                cat["cold"], cat["plain_a"], cat["plain_b"]
            )
            per2 = []
            for i in range(len(ds)):
                b = one_against_two(ev["cold"][i], ev["plain_a"][i], ev["plain_b"][i])
                per2.append(
                    (
                        b["rms_between"] ** 2 * len(ev["cold"][i]),
                        b["rms_expected"] ** 2 * len(ev["cold"][i]),
                    )
                )
            out[f"{label}_cold_vs_plain"]["ratio_ci"] = boot_ratio(per2, rng)
            for name, ta, tb in (
                ("tempered", "temper_a", "temper_b"),
                ("mild", "mild_a", "mild_b"),
            ):
                out[f"{label}_plain_vs_{name}"] = agreement(
                    cat["plain_a"], cat["plain_b"], cat[ta], cat[tb]
                )
                per = []
                for i in range(len(ds)):
                    a = agreement(ev["plain_a"][i], ev["plain_b"][i], ev[ta][i], ev[tb][i])
                    per.append(
                        (
                            a["rms_between"] ** 2 * len(ev[ta][i]),
                            a["rms_expected"] ** 2 * len(ev[ta][i]),
                        )
                    )
                out[f"{label}_plain_vs_{name}"]["ratio_ci"] = boot_ratio(per, rng)

    # The mixing measure (see `mix_summary`), all positions and by stage.
    def mixrow(sel: list[dict[str, Any]]) -> dict[str, Any]:
        if not sel:
            return {}
        to_real = np.array([(d["mix"]["truth_a"] + d["mix"]["truth_b"]) / 2 for d in sel])
        between = np.array([d["mix"]["a_b"] for d in sel])
        diff = between - to_real
        return {
            "positions": len(sel),
            "sample_to_real": float(to_real.mean()),
            "sample_to_sample_of_other_walk": float(between.mean()),
            "difference": [
                float(diff.mean()),
                float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else float("nan"),
            ],
            "cold_to_plain": float(np.mean([d["cold_to_plain"] for d in sel])),
            "cold_to_real": float(np.mean([d["walks"]["cold"]["truth_dist"] for d in sel])),
            "mild_to_real": float(np.mean([d["walks"]["mild_a"]["truth_dist"] for d in sel])),
            "next_sample_same_walk": [
                float(np.mean([d["mix"]["lag"][i] for d in sel])) for i in range(6)
            ],
            "true_logw": float(np.mean([d["true_logw"] for d in sel])),
            "plain_logw": float(np.mean([np.mean(d["walks"]["plain_a"]["logw"]) for d in sel])),
            "cold_logw": float(np.mean([np.mean(d["walks"]["cold"]["logw"]) for d in sel])),
            "tempered_ess_share": float(
                np.mean(
                    [
                        d["walks"]["temper_a"]["ess"] / len(d["walks"]["temper_a"]["logw"])
                        for d in sel
                    ]
                )
            ),
            "mild_ess_share": float(
                np.mean(
                    [d["walks"]["mild_a"]["ess"] / len(d["walks"]["mild_a"]["logw"]) for d in sel]
                )
            ),
            "accepted_share_of_steps": float(
                np.mean(
                    [
                        d["walks"]["plain_a"]["stats"]["accepted"]
                        / d["walks"]["plain_a"]["stats"]["steps"]
                        for d in sel
                    ]
                )
            ),
        }

    out["mix"] = {"all": mixrow(ds)}
    for lo, hi in STAGES:
        name = f"stage {lo}-{hi}" if hi < 999 else f"stage {lo}+"
        out["mix"][name] = mixrow([d for d in ds if lo <= d["discards"] <= hi])
    out["walks"] = {}
    for n in names:
        st = [d["walks"][n]["stats"] for d in ds]
        steps = sum(s["steps"] for s in st)
        out["walks"][n] = {
            "accepted_share_of_steps": sum(s["accepted"] for s in st) / steps,
            "weighed_share_of_steps": sum(s["weighed"] for s in st) / steps,
            "network_calls_per_step": sum(s["evals"] for s in st) / steps,
            "distinct_share": float(
                np.mean([d["walks"][n]["distinct"] / len(d["walks"][n]["logw"]) for d in ds])
            ),
            "mean_distance_from_real": float(np.mean([d["walks"][n]["dist_mean"] for d in ds])),
            "seconds_per_position": float(np.mean([d["walks"][n]["seconds"] for d in ds])),
        }
    # How fast a walk leaves the real layout / how fast the cold start comes back:
    # mean distance and log weight along the burn-in.
    for n in ("plain_a", "cold"):
        paths = [np.asarray(d["walks"][n]["burn_path"], dtype=float) for d in ds]
        k = min(len(x) for x in paths)
        if k:
            arr = np.stack([x[:k] for x in paths])
            rel = arr[:, :, 1] - np.array([d["true_logw"] for d in ds])[:, None]
            out[f"burn_path_{n}"] = {
                "distance": arr[:, :, 0].mean(axis=0).round(3).tolist(),
                "logw_minus_real": rel.mean(axis=0).round(2).tolist(),
            }
    out["cold_start"] = {
        "distance": float(np.mean([d["walks"]["cold"]["start_dist"] for d in ds])),
        "logw_minus_real": float(
            np.mean([d["walks"]["cold"]["start_logw"] - d["true_logw"] for d in ds])
        ),
    }
    out["true_logw_mean"] = float(np.mean([d["true_logw"] for d in ds]))
    out["thread_hours"] = sum(d["seconds"] for d in ds) / 3600.0
    print(json.dumps(out, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


# ----- the big subset: the per-position picture ---------------------------------------


def cmd_subset(args: argparse.Namespace) -> None:
    big = [p for p in load_run(args.big) if not p.win_legal]
    out: dict[str, Any] = {"positions": len(big), "scores": summarise(big)}
    # 1. Are the stated errors honest? The first `--layouts` layouts of each half against
    #    the rest of the same walks: z = difference of the two means / its standard error.
    first = {p.id: p for p in load_run(args.big, layouts=args.layouts) if not p.win_legal}
    rest = {p.id: p for p in load_run(args.big, skip=args.layouts) if not p.win_legal}
    z = []
    for pid, p in first.items():
        q = rest[pid]
        if any(len(pt) < 2 for pt in q.points):
            continue
        se2 = sum(pt.var(axis=0, ddof=1) / len(pt) for pt in p.points) / 4.0
        se2q = sum(pt.var(axis=0, ddof=1) / len(pt) for pt in q.points) / 4.0
        z.extend(((p.bm - q.bm) / np.sqrt(se2 + se2q)).tolist())
    if z:
        za = np.asarray(z)
        out["first_layouts_vs_rest"] = {
            "moves": len(z),
            "rms_z": float(np.sqrt(np.mean(za**2))),
            "mean_z": float(za.mean()),
            "share_beyond_2": float(np.mean(np.abs(za) > 2)),
        }
    out["scores_first_layouts"] = summarise(list(first.values()))
    # 2. Position by position: the hint's first move against each other priced move.
    rows = []
    decided = agree = 0
    for p in big:
        sbar = p.s.mean(axis=0)
        f = max(p.hint3, key=lambda m: sbar[m])
        allp = np.concatenate(p.points)
        for m in p.hint3:
            if m == f:
                continue
            d = allp[:, m] - allp[:, f]
            bd, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
            sd = float(sbar[m] - sbar[f])
            rows.append((p.id, bd, se, sd))
            if abs(bd) > 2 * se:
                decided += 1
                agree += bd < 0
    r = np.asarray(rows).reshape(-1, 4)
    out["per_position"] = (
        {"pairs": 0}
        if not rows
        else {
            "pairs": len(rows),
            "mean_se_of_bench_diff": float(r[:, 2].mean()),
            "pairs_bench_decides": decided,
            "of_those_hint_first_is_better": agree,
            "corr_stated_bench_diff": float(np.corrcoef(r[:, 1], r[:, 3])[0, 1]),
            "rms_z_of_stated_diff": float(np.sqrt(np.mean(((r[:, 3] - r[:, 1]) / r[:, 2]) ** 2))),
            "share_within_2se": float(np.mean(np.abs(r[:, 3] - r[:, 1]) <= 2 * r[:, 2])),
        }
    )
    out["thread_hours"] = {
        k: sum(p.seconds.get(k, 0.0) for p in big) / 3600.0 for k in ("walk", "play", "stated")
    }
    out["walk"] = walk_stats(big)
    out["mix"] = mix_summary(big)
    print(json.dumps(out, indent=1))
    print(
        report_tables(
            {
                "big subset": out["scores"],
                "the same, first layouts only": out["scores_first_layouts"],
            }
        )
    )
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


# ----- the EV accuracy study: every EV the app shows or could show ------------------

# Phone time = native one-thread seconds x the Node/native factor of the same kind of
# work x 3 for a phone (`docs/study-results/expert-search-budget.md` §2 and
# `value-distill.md` §5): full play-outs 1.16, a value-head leaf 3.09, network calls 3.7
# (one play-out plays the network at every seat, so it costs network calls).
PHONE = {"full": 1.16 * 3, "leaf": 3.09 * 3, "call": 3.7 * 3}

ESTIMATORS = {
    "steady": ("the app's hint, review and grade: steady search k3-n64-fast-d4", "leaf"),
    "expert": ("the expert level's search k2-n64-fast-full", "full"),
    "look_distilled": ("one-round look-ahead read by the distilled value head", "leaf"),
    "look_old": ("one-round look-ahead read by the network's own value head", "leaf"),
    "playout": ("one network play-out a move on one sampled layout", "call"),
}

PHASES = {"early (0-23 discards)": (0, 23), "middle (24-47)": (24, 47), "late (48+)": (48, 999)}


def with_estimate(p: Pos, s: np.ndarray) -> Pos:
    """`p` with another estimator's EVs (`s`: seeds x legal moves). Each seed's first
    move is that estimator's best of the moves the app lists (`hint3`), so the share
    compares the same move set for every estimator."""
    q = copy.copy(p)
    q.s = np.asarray(s, dtype=float)
    q.first = np.asarray([max(p.hint3, key=lambda m: row[m]) for row in q.s])
    return q


def playout_estimate(p: Pos, seeds: int = 8) -> Pos:
    """One play-out as the estimate: each of `seeds` layouts of half 1 is one seed's
    EV for every move (paired play-outs). The benchmark is then half 2 cut into two
    halves, which keeps it independent of the estimate."""
    q = with_estimate(p, p.points[0][:seeds])
    rest = p.points[1]
    k = len(rest) // 2
    q.points = [rest[:k], rest[k:]]
    q.b = [x.mean(axis=0) for x in q.points]
    q.bm = (q.b[0] + q.b[1]) / 2.0
    return q


def load_scores(folder: str) -> dict[int, dict[str, Any]]:
    """The `evcheck score` files of a folder, by position id."""
    out = {}
    for f in glob.glob(os.path.join(folder, "score-*.json")):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        out[d["id"]] = d
    return out


def estimates(p: Pos, sc: dict[str, Any] | None) -> dict[str, Pos]:
    """Every estimator's version of position `p` (those `sc` has)."""
    out = {"steady": p}
    if sc is not None:
        assert sc["legal"] == p.legal, f"position {p.id}: legal moves differ"
        for name in ("expert", "look_distilled", "look_old"):
            m = sc["searches"][name]["mean"]
            if len(m) and not np.isnan(np.asarray(m, dtype=float)).any():
                out[name] = with_estimate(p, np.asarray(m, dtype=float))
    out["playout"] = playout_estimate(p)
    return out


def accuracy_groups(ps: list[Pos]) -> dict[str, list[Pos]]:
    """The cuts the study reports: dealer or not, early, middle and late hand."""
    g: dict[str, list[Pos]] = {"all": ps}
    g["dealer"] = [p for p in ps if p.seat == 0]
    g["not dealer"] = [p for p in ps if p.seat != 0]
    for name, (lo, hi) in PHASES.items():
        g[name] = [p for p in ps if lo <= p.discards <= hi]
    g["turn decisions"] = [p for p in ps if not p.call]
    g["call decisions"] = [p for p in ps if p.call]
    return g


def position_value_terms(value: float, p: Pos) -> dict[str, float]:
    """A value of the whole position against the benchmark EV of the network's own
    (policy-weighted) move, noise-corrected (as `value_terms`)."""
    t1, t2 = float(p.prob @ p.b[0]), float(p.prob @ p.b[1])
    return {"sq": (value - t1) * (value - t2), "diff": value - (t1 + t2) / 2.0}


def timing(ps: list[Pos], scores: dict[int, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Native seconds of one plain decision of each estimator (median, 95th
    percentile) and the phone estimate."""
    out = {}
    for name, (_, kind) in ESTIMATORS.items():
        if name == "playout":
            # One play-out of every legal move: the labels' play-out seconds a move.
            t = np.array(
                [
                    p.seconds.get("play", 0.0) / max(sum(len(h["points"]) for h in p.halves), 1)
                    for p in ps
                ]
            )
        else:
            t = np.array(
                [scores[p.id]["searches"][name]["decision_seconds"] for p in ps if p.id in scores]
            )
        if len(t) == 0:
            continue
        med, p95 = float(np.median(t)), float(np.percentile(t, 95))
        out[name] = {
            "native_median_ms": 1000 * med,
            "native_p95_ms": 1000 * p95,
            "phone_median_ms": 1000 * med * PHONE[kind],
            "phone_p95_ms": 1000 * p95 * PHONE[kind],
        }
    v = np.array([scores[p.id]["value_seconds"] for p in ps if p.id in scores])
    if len(v):
        out["value"] = {
            "native_median_ms": 1000 * float(np.median(v)),
            "native_p95_ms": 1000 * float(np.percentile(v, 95)),
            "phone_median_ms": 1000 * float(np.median(v)) * PHONE["call"],
            "phone_p95_ms": 1000 * float(np.percentile(v, 95)) * PHONE["call"],
        }
    return out


def accuracy_tables(res: dict[str, Any]) -> str:
    """The study's Markdown tables from `cmd_accuracy`'s result."""
    parts = []
    names = [n for n in ESTIMATORS if n in res["groups"]["all"]]
    head = ["EV", "positions", "EV error (RMS)", "systematic", "seed noise", "bias"]
    rows = []
    for n in names:
        s = res["groups"]["all"][n]
        e = s["error_all"]
        rows.append(
            [
                ESTIMATORS[n][0],
                str(s["positions"]),
                fmt(e["rms_total"]),
                fmt(e["rms_systematic"]),
                fmt(e["rms_seed_noise"]),
                fmt(e["mean_stated_minus_bench"]),
            ]
        )
    parts.append(
        "EV error per move, every legal move (points, noise-corrected)\n\n" + table(rows, head)
    )
    for scope, label in (("hint3", "the moves the app lists"), ("all", "every legal move")):
        rows = []
        for g, by in res["groups"].items():
            row = [g, str(by["steady"]["positions"])]
            for n in names:
                sh = by.get(n, {}).get(f"share_{scope}")
                row.append(f"{fmt(sh['share'])} ({rng_(sh['ci'])})" if sh else "n/a")
            rows.append(row)
        parts.append(
            f"Share of the benchmark's EV differences it gets right, {label} (1 = all, 0 = "
            "no better than calling every move equal; 95 % range)\n\n"
            + table(rows, ["Positions", "n"] + names)
        )
    rows = []
    for g, by in res["groups"].items():
        row = [g]
        for n in names:
            s = by.get(n)
            row.append(pm(s["regret_all"]) if s else "n/a")
        rows.append(row)
    parts.append(
        "Benchmark EV given up by each estimator's best move (points a decision; "
        "one benchmark half picks the best, the other values it)\n\n"
        + table(rows, ["Positions"] + names)
    )
    rows = []
    for g, by in res["groups"].items():
        row = [g]
        for n in names:
            e = by.get(n, {}).get("error_all")
            row.append(fmt(e["rms_total"]) if e else "n/a")
        rows.append(row)
    parts.append("EV error per move by group (RMS points)\n\n" + table(rows, ["Positions"] + names))
    rows = [[name, fmt(v["rms"]), pm(v["bias"])] for name, v in res["position_value"].items()]
    parts.append(
        "The value of the whole position against the benchmark EV of the network's move\n\n"
        + table(rows, ["Value", "RMS error", "bias"])
    )
    rows = [
        [
            n,
            fmt(t["native_median_ms"], 1),
            fmt(t["native_p95_ms"], 1),
            fmt(t["phone_median_ms"], 0),
            fmt(t["phone_p95_ms"], 0),
        ]
        for n, t in res["timing"].items()
    ]
    parts.append(
        "Time per decision (one thread; phone = estimate)\n\n"
        + table(rows, ["EV", "native ms median", "native p95", "phone ms median", "phone p95"])
    )
    return "\n\n".join(parts)


def cmd_accuracy(args: argparse.Namespace) -> None:
    ps = load_run(args.run)
    if args.big:
        ps += load_run(args.big, layouts=args.layouts)
    ps = sorted((p for p in ps if not p.win_legal), key=lambda p: p.id)
    scores = load_scores(args.scores) if args.scores else {}
    per = {p.id: estimates(p, scores.get(p.id)) for p in ps}
    res: dict[str, Any] = {"positions": len(ps), "scored": sum(p.id in scores for p in ps)}
    res["groups"] = {}
    for g, members in accuracy_groups(ps).items():
        res["groups"][g] = {}
        for n in ESTIMATORS:
            est = [per[p.id][n] for p in members if n in per[p.id]]
            if len(est) >= 2:
                res["groups"][g][n] = summarise(est)
    res["position_value"] = {}
    for name, get in (
        ("distilled head", lambda p: p.value),
        ("network's own head", lambda p: scores.get(p.id, {}).get("value_old")),
    ):
        t = [position_value_terms(v, p) for p in ps if (v := get(p)) is not None]
        if t:
            res["position_value"][name] = {
                "positions": len(t),
                "rms": root(float(np.mean([x["sq"] for x in t]))),
                "bias": mean_se(np.array([x["diff"] for x in t])),
            }
    res["timing"] = timing(ps, scores)
    text = accuracy_tables(res)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


def main(argv: list[str] | None = None) -> None:
    """Command line (module docs)."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("report", "validate", "subset", "accuracy"):
        sp = sub.add_parser(name)
        sp.add_argument("--run", required=name != "subset", default="")
        sp.add_argument("--scores", default="")
        sp.add_argument("--out", default="")
        sp.add_argument("--big", required=name == "subset", default="")
        sp.add_argument("--layouts", type=int, default=128)
    args = ap.parse_args(argv)
    with contextlib.suppress(AttributeError):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    {
        "report": cmd_report,
        "validate": cmd_validate,
        "subset": cmd_subset,
        "accuracy": cmd_accuracy,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
