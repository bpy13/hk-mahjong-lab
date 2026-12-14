"""Points a decision each bot's first choice gives up against the slow reference's best move.

Same stored positions and reference EVs as the review study
(`docs/study-results/2026-12-13-review-ev.md`); no new reference run.

    python experiments/expert_vs_review.py [--out docs/study-results/data/expert-vs-review.json]

Reference: the benchmark's two independent halves a, b of every move's EV. As in the review
study, the best move is the best of the candidates (the network's three first choices and the
pick itself), and a half's best move is valued by the other half, so the benchmark's noise does
not pick the winner it scores:

    loss = mean over (x, y) in {(a, b), (b, a)} of  y[argmax_c x] - y[m]

The benchmark's noise makes the best move it names fall short of the true best, so a figure can
fall below zero (a pick that is as good as the candidates reads slightly negative); read the
columns against each other, not as absolute points.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Any

import numpy as np

RUN = "runs/evcheck"
GRID = ("runs/evgap/grid-0", "runs/evgap/grid-1")
STAGES = [(0, 11), (12, 23), (24, 35), (36, 47), (48, 999)]
SUM = (0.126, 0.342, 0.380)  # liking, 4 discards (64 layouts), to the end (256 layouts)


def read_json(path: str) -> dict[str, Any]:
    """A JSON file as a dict."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)  # type: ignore[no-any-return]


def engine_clip(logw: np.ndarray) -> np.ndarray:
    """The engine's clipped weights (crates/search/src/pimc.rs): largest scaled to 1, then capped
    at the element at the 95th percentile."""
    w: np.ndarray = np.exp(logw - logw.max())
    cap = np.sort(w)[max((len(w) * 95 + 99) // 100 - 1, 0)]
    return np.asarray(np.minimum(w, cap))


def review_sum(prior: np.ndarray, d4: np.ndarray, full: np.ndarray) -> np.ndarray:
    """The review sum's EV of every legal move (up to one constant)."""
    return SUM[0] * np.log(prior) + SUM[1] * d4 + SUM[2] * full


def loss(a: np.ndarray, b: np.ndarray, m: int, top3: list[int]) -> float:
    """Points a pick `m` gives up against the best of the candidates, read across the halves."""
    c = sorted(set(top3) | {m})
    ca, cb = a[c], b[c]
    return float(0.5 * ((cb[int(np.argmax(ca))] - b[m]) + (ca[int(np.argmax(cb))] - a[m])))


def expert_picks(ex: dict[str, Any], ix: dict[int, int]) -> tuple[list[int], list[int]]:
    """The expert search's pick on each seed, as indices into `legal`: the move live play makes
    (`NetAnalysis::choose`, recorded by `evcheck score` as `played`), and the better of its two
    listed moves by the mean (Task 54's column)."""
    listed = [ix[c] for c in ex["listed"]]
    em = np.asarray(ex["mean"], float)  # seeds x legal moves
    by_mean = [listed[int(np.argmax(row[listed]))] for row in em]
    return [ix[c] for c in ex["played"]], by_mean


def load(run: str, grid_dirs: tuple[str, ...]) -> list[dict[str, Any]]:
    """The positions with every bot's pick (indices into `legal`)."""
    grid = {}
    for gd in grid_dirs:
        for f in glob.glob(f"{gd}/grid-*.json"):
            g = read_json(f)
            if g.get("sources"):
                grid[g["id"]] = g
    out = []
    for f in sorted(glob.glob(f"{run}/main/pos-*.json") + glob.glob(f"{run}/big/pos-*.json")):
        d = read_json(f)
        if d["win_legal"] or len(d["legal"]) < 2:
            continue
        sf = f"{run}/score/score-{d['id']:05d}.json"
        gr = grid.get(d["id"])
        if gr is None or not os.path.exists(sf):
            continue
        g, s = gr, read_json(sf)
        legal = d["legal"]
        assert s["legal"] == legal and g["moves"] == legal
        ix = {c: i for i, c in enumerate(legal)}
        a, b = (np.mean(h["points"], axis=0) for h in d["halves"])
        prior = np.exp(np.asarray(d["model_logp"], float))
        prior /= prior.sum()
        bel = g["sources"]["belief"]
        full = np.average(
            np.asarray(bel["fast"]["full"], float)[:256],
            axis=0,
            weights=engine_clip(np.asarray(bel["logw"], float)[:256]),
        )
        d4 = np.asarray(g["steady"]["mean"], float)
        ex = s["searches"]["expert"]
        played, by_mean = expert_picks(ex, ix)
        picks = {
            "expert": played,
            "expert_by_mean": by_mean,
            "review": [int(np.argmax(review_sum(prior, d4, full)))],
            "hint": [ix[st["hint"][0][0]] for st in d["stated"]],
            "network": [int(np.argmax(prior))],
        }
        out.append(
            {
                "id": d["id"],
                "discards": d["discards"],
                "a": a,
                "b": b,
                "top3": [ix[c] for c in d["net_top3"]],
                "picks": picks,
            }
        )
    return out


def table(positions: list[dict[str, Any]], n_boot: int = 2000, seed: int = 1) -> dict[str, Any]:
    """Mean points lost a decision by each bot, with a 90 % range from drawing positions again."""
    names = ["expert", "expert_by_mean", "review", "hint", "network"]
    L = np.array(
        [
            [np.mean([loss(p["a"], p["b"], m, p["top3"]) for m in p["picks"][n]]) for n in names]
            for p in positions
        ]
    )
    disc = np.array([p["discards"] for p in positions])
    # Share of decisions (position x seed) in which the expert plays another move than the
    # network's first choice.
    off = np.array(
        [np.mean([m != p["picks"]["network"][0] for m in p["picks"]["expert"]]) for p in positions]
    )
    rng = np.random.default_rng(seed)
    groups = {"all": np.ones(len(positions), bool)}
    for lo, hi in STAGES:
        groups[f"{lo}-{hi}" if hi < 999 else f"{lo}+"] = (disc >= lo) & (disc <= hi)
    res: dict[str, dict[str, Any]] = {}
    for g, mask in groups.items():
        X = L[mask]
        boots = np.array([X[rng.integers(0, len(X), len(X))].mean(0) for _ in range(n_boot)])
        res[g] = {"n": int(mask.sum()), "expert_off_first_choice": float(off[mask].mean())}
        for i, n in enumerate(names):
            lo, hi = np.percentile(boots[:, i], [5, 95])
            res[g][n] = [float(X[:, i].mean()), float(lo), float(hi)]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/study-results/data/expert-vs-review.json")
    a = ap.parse_args()
    res = table(load(RUN, GRID))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(
        "| discards before the decision | decisions | expert (move played live) | share not the"
        " network's first choice | expert (better of two by the mean) | review sum | hint today |"
        " network |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for g, r in res.items():
        cells = [
            f"{r[n][0]:.2f} [{r[n][1]:.2f}, {r[n][2]:.2f}]"
            for n in ("expert", "expert_by_mean", "review", "hint", "network")
        ]
        cells.insert(1, f"{100 * r['expert_off_first_choice']:.0f} %")
        print(f"| {g} | {r['n']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
