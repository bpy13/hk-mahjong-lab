"""The late stage against a key of several halves, and that key against itself.

Study: docs/study-results/2026-12-15-answer-key.md, section 17.

A key file holds two halves, separate runs of the sampler. The same positions keyed again with
another seed (`evkey ... seed=N`) give two more each time. With h_1 .. h_H the halves' figures of
a move, M their mean and s^2 their variance, and X a phone figure that shares no layout with them:

    typical miss      the root of the mean of (X - M)^2 - s^2 / H. That is the mean over pairs of
                      halves of (X - h_i)(X - h_j), so the key's own noise drops out
    within 5          |X - M| <= 5. M's own noise is the root of the mean of s^2 / H
    no bias           a reading with no bias and the phone's sampling error. M's own error is
                      drawn as a balanced contrast of the halves (half of them added, half taken
                      away, over H): it has the variance of M's error and none of the true figure
    a noiseless key   the share within 5 of the middle of k halves, k = 1 .. H over every subset,
                      against 1 / k: the value at zero of the straight line and of the curve
    like for like     one half, and the phone's figure, each against the middle of the other
                      halves: what one run of the key's own method reaches on the same count
    deciders          gain over the network's first choice, in points a decision: the phone's top
                      figure scored on M; every half but one decides and the last one scores
    between / within  the squared difference of a move's figure between two files over that
                      inside one file. Near 1, a file's two halves are as unlike as two seeds

The phone figure is the fixed design's of section 15 for the stage from the 48th discard: the
reading to the end on blocks of `base` layouts, with no planned-discard pass.

    python experiments/evclose_halves.py keys=<key dir>,<dir>[,<dir>] grid=<late grid dir>
        [new_keys=<key dir>,<dir>[,<dir>] new_grid=<late grid dir> ids=<picked ids.json>]
        [split=experiments/evclose_split.json] [parts=experiments/evkey_parts_bench.json]
        [mix=own|once] [min_halves=4] [base=128] [blocks=2] [boot=2000] [out=<file>]

`keys` are folders that key the benchmark's own late positions (the hard ones in full and a
sample of the others), `new_keys` folders that key the positions of `ids` (`picked.late`, drawn
from the others and used for nothing before). A position counts with every half found for it, and
only if it has `min_halves` or more. mix=own (the default) counts a position by how many of the
benchmark's positions it stands for; a position of `ids` stands with the sampled ones.

Reads no real hidden tile: only `moves` and `sources.belief.net.full` of a grid, and `legal`,
`model_logp`, `discards` and `halves[].points` of a key file.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

Rec = dict[str, Any]
WITHIN = 5.0
SUMS = ("n", "sq", "d2", "in5", "gap5", "off", "unb", "exact", "s2", "midvar", "khalf", "phalf")
ONES = ("ph", "loo", "up")
PASS = 103  # the action "pass": legal only when the decision is a claim


def _cdf(t: np.ndarray) -> np.ndarray:
    erf = np.vectorize(math.erf)
    return np.asarray(0.5 * (1.0 + erf(np.asarray(t, dtype=float) / math.sqrt(2.0))))


def root(v: float) -> float:
    """Signed square root: a squared miss can be a little below zero by the key's noise."""
    return float(np.sign(v) * np.sqrt(abs(v)))


def pair_miss(x: np.ndarray, hs: np.ndarray) -> np.ndarray:
    """Per move: the mean over pairs of halves of (x - h_i)(x - h_j)."""
    return np.asarray((x - hs.mean(0)) ** 2 - hs.var(0, ddof=1) / len(hs))


def contrasts(hs: np.ndarray) -> np.ndarray:
    """Every balanced contrast of the halves (each split of them into two equal sets once): half
    added, half taken away, over their number. Splits x moves."""
    n = len(hs)
    out = []
    for chosen in itertools.combinations(range(n), n // 2):
        if 0 in chosen:
            sign = np.array([1.0 if k in chosen else -1.0 for k in range(n)])
            out.append((sign[:, None] * hs).sum(0) / n)
    return np.array(out)


def in5_by_size(xs: list[np.ndarray], hs: np.ndarray) -> list[float]:
    """For k = 1 .. H: the mean count of figures within 5 of the middle of k halves, over every
    subset of k halves and every block of the phone's figures `xs`."""
    out = []
    for k in range(1, len(hs) + 1):
        counts = []
        for chosen in itertools.combinations(range(len(hs)), k):
            mid = hs[list(chosen)].mean(0)
            counts.append(np.mean([(np.abs(x - mid) <= WITHIN).sum() for x in xs]))
        out.append(float(np.mean(counts)))
    return out


def at_zero(shares: list[float], degree: int) -> float:
    """The value at a noiseless key of the polynomial through the shares at 1 / k, k = 1, 2, .."""
    v = [1.0 / k for k in range(1, len(shares) + 1)]
    return float(np.polyfit(v, shares, min(degree, len(shares) - 1))[-1])


def leave_one_out(hs: np.ndarray, m0: int) -> float:
    """Every half but one names the move and the last one scores it: the gain over move `m0`."""
    total = hs.sum(0)
    return float(np.mean([h[int(np.argmax(total - h))] - h[m0] for h in hs]))


def between_within(files: list[np.ndarray]) -> tuple[float, float]:
    """The summed squared difference of the moves' figures between halves of different files and
    between the two halves of one file, each a mean over the pairs there are."""
    within = float(np.mean([((f[0] - f[1]) ** 2).sum() for f in files]))
    pairs = [
        ((fa[i] - fb[j]) ** 2).sum()
        for fa, fb in itertools.combinations(files, 2)
        for i in (0, 1)
        for j in (0, 1)
    ]
    return (float(np.mean(pairs)) if pairs else math.nan), within


def position_sums(r: Rec) -> Rec:
    """A position's sums over its moves (`SUMS`), its deciders' gains (`ONES`), the counts of
    `in5_by_size`, and the two squared differences of `between_within`."""
    hs, m0 = r["halves"], r["m0"]
    n = len(hs)
    mid, s2 = hs.mean(0), hs.var(0, ddof=1)
    con = np.abs(contrasts(hs))
    xs = [x for x, _ in r["phone"]]
    o: Rec = dict.fromkeys(SUMS, 0.0)
    o.update(n=float(hs.shape[1]), s2=float(s2.sum()), midvar=float((s2 / n).sum()))
    o["exact"] = float((con <= WITHIN).mean(0).sum())
    for x, se in r["phone"]:
        d = x - mid
        se = np.maximum(se, 1e-9)
        o["sq"] += float(pair_miss(x, hs).sum()) / len(xs)
        o["d2"] += float((d**2).sum()) / len(xs)
        o["in5"] += float((np.abs(d) <= WITHIN).sum()) / len(xs)
        o["gap5"] += float((np.abs((x - x.max()) - (mid - mid.max())) <= WITHIN).sum()) / len(xs)
        o["off"] += float(d.sum()) / len(xs)
        inside = _cdf((WITHIN - con) / se) - _cdf((-WITHIN - con) / se)
        o["unb"] += float(inside.mean(0).sum()) / len(xs)
    for i in range(n):
        others = (hs.sum(0) - hs[i]) / (n - 1)
        o["khalf"] += float((np.abs(hs[i] - others) <= WITHIN).sum()) / n
        o["phalf"] += float(np.mean([(np.abs(x - others) <= WITHIN).sum() for x in xs])) / n
    o["ph"] = float(np.mean([mid[int(np.argmax(x))] - mid[m0] for x in xs]))
    o["loo"] = leave_one_out(hs, m0)
    o["up"] = float(mid.max() - mid[m0])
    o["by_size"] = in5_by_size(xs, hs)
    o["between"], o["within"] = between_within(r["files"])
    return o


def noiseless(rows: list[Rec], w: np.ndarray, degree: int) -> float:
    """The share within 5 at a noiseless key. Positions with the same number of halves are
    carried to zero together, and the groups are joined by their weighted moves."""
    total = value = 0.0
    for n in sorted({len(r["by_size"]) for r in rows}):
        idx = [i for i, r in enumerate(rows) if len(r["by_size"]) == n]
        moves = sum(w[i] * rows[i]["n"] for i in idx)
        shares = [100 * sum(w[i] * rows[i]["by_size"][k] for i in idx) / moves for k in range(n)]
        value += at_zero(shares, degree) * moves
        total += moves
    return value / total


def stat(rows: list[Rec], w: np.ndarray) -> Rec:
    """A set's figures from its positions' sums and weights."""
    t = {k: float(sum(wi * r[k] for wi, r in zip(w, rows, strict=True))) for k in SUMS}
    n = t["n"]
    out: Rec = {
        "miss": root(t["sq"] / n),
        "dist": math.sqrt(t["d2"] / n),
        "half_noise": math.sqrt(t["s2"] / n),
        "mid_noise": math.sqrt(t["midvar"] / n),
        "off": t["off"] / n,
        "line": noiseless(rows, w, 1),
        "curve": noiseless(rows, w, 2),
    }
    out.update({k: 100 * t[k] / n for k in ("in5", "gap5", "unb", "exact", "khalf", "phalf")})
    for k in ONES:
        out[k] = float(sum(wi * r[k] for wi, r in zip(w, rows, strict=True)) / w.sum())
    files = [r for r in rows if not math.isnan(r["between"])]
    within = sum(r["within"] for r in files)
    out["ratio"] = sum(r["between"] for r in files) / within if within > 0 else math.nan
    return out


def mix_weights(kinds: list[str], n_hard: int, n_rest: int) -> np.ndarray:
    """What each position counts in the benchmark's own mix: the hard ones here share the
    stage's `n_hard` hard positions, every other one its `n_rest` others."""
    hard = np.array([k == "hard" for k in kinds], dtype=bool)
    here_hard, here_rest = int(hard.sum()), int((~hard).sum())
    return np.where(hard, n_hard / max(here_hard, 1), n_rest / max(here_rest, 1))


def summary(rows: list[Rec], kinds: list[str], w: np.ndarray, boot: int, seed: int = 23) -> Rec:
    """The set's figures and, for each, the 90 % range when the positions are drawn again within
    their kind."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(kinds):
        groups.setdefault(k, []).append(i)
    draws = []
    for _ in range(boot):
        idx = np.concatenate([rng.choice(v, size=len(v)) for _, v in sorted(groups.items())])
        draws.append(stat([rows[i] for i in idx], w[idx]))
    out = stat(rows, w)
    spans: Rec = {}
    for k in out if draws else ():
        values = [d[k] for d in draws]
        spans[k] = (float(np.percentile(values, 5)), float(np.percentile(values, 95)))
    out["range"] = spans
    return out


def load(key_dirs: list[str], grid_dir: str, ids: list[int], base: int, blocks: int) -> list[Rec]:
    """One record a position that has a stored reading and a key file in some folder: every
    half found for it (two a folder), the network's first choice, and the phone's blocks."""
    out: list[Rec] = []
    for i in sorted(ids):
        files: list[np.ndarray] = []
        legal: list[int] | None = None
        m0 = discards = 0
        for d in key_dirs:
            p = Path(d) / f"pos-{i:05d}.json"
            if not p.exists():
                continue
            key = json.loads(p.read_text(encoding="utf-8-sig"))
            moves = [int(m) for m in key["legal"]]
            if legal is None:
                legal, m0 = moves, int(np.argmax(key["model_logp"]))
                discards = int(key.get("discards", 0))
            elif moves != legal:
                raise ValueError(f"position {i}: the key folders list other moves")
            pts = [np.asarray(h["points"], dtype=float).mean(0) for h in key["halves"][:2]]
            files.append(np.array(pts))
        gp = Path(grid_dir) / f"grid-{i:05d}.json"
        if legal is None or not gp.exists():
            continue
        grid = json.loads(gp.read_text(encoding="utf-8"))
        if "sources" not in grid or [int(m) for m in grid["moves"]] != legal:
            continue
        x = np.asarray(grid["sources"]["belief"]["net"]["full"], dtype=float)
        phone = []
        for k in range(max(1, len(x) // base))[:blocks]:
            xb = x[k * base : (k + 1) * base]
            phone.append((xb.mean(0), xb.std(0, ddof=1) / np.sqrt(len(xb))))
        out.append(
            {
                "id": i,
                "files": files,
                "halves": np.concatenate(files),
                "m0": m0,
                "phone": phone,
                "claim": PASS in legal,
                "discards": discards,
            }
        )
    return out


def line(name: str, recs: list[Rec], own: bool, n_hard: int, n_rest: int, boot: int) -> str:
    """One row of the table for a set of positions."""
    if not recs:
        return f"{name:<34} no positions"
    kinds = [r["kind"] for r in recs]
    w = mix_weights(kinds, n_hard, n_rest) if own else np.ones(len(recs))
    s = summary([r["sums"] for r in recs], kinds, w, boot)
    rg = s["range"]

    def span(k: str, f: str = "{:.1f}") -> str:
        return f"({f.format(rg[k][0])} to {f.format(rg[k][1])})" if rg else ""

    count = "+".join(str(kinds.count(k)) for k in ("hard", "sampled", "new"))
    halves = sum(len(r["halves"]) for r in recs) / len(recs)
    return (
        f"{name:<34} {count:<9} {halves:3.1f} | {s['miss']:5.2f} {span('miss')} |"
        f" {s['in5']:5.1f} % {span('in5')} | {s['gap5']:5.1f} % |"
        f" {s['off']:+5.2f} {span('off', '{:+.2f}')} | {s['unb']:5.1f} %, {s['exact']:5.1f} % |"
        f" {s['half_noise']:5.2f}, {s['mid_noise']:5.2f} |"
        f" {s['line']:5.1f} % {span('line')}, {s['curve']:5.1f} % {span('curve')} |"
        f" {s['khalf']:5.1f} %, {s['phalf']:5.1f} % |"
        f" {s['ph']:+5.2f} {span('ph', '{:+.2f}')}, {s['loo']:+5.2f} {span('loo', '{:+.2f}')},"
        f" {s['up']:+5.2f} | {s['ratio']:4.2f} {span('ratio', '{:.2f}')}"
    )


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    base, blocks = int(args.get("base", 128)), int(args.get("blocks", 2))
    boot, own = int(args.get("boot", 2000)), args.get("mix", "own") != "once"
    min_halves = int(args.get("min_halves", 4))
    here = Path(__file__)
    split = json.loads(
        Path(args.get("split", str(here.with_name("evclose_split.json")))).read_text(
            encoding="utf-8"
        )
    )
    bench = json.loads(
        Path(args.get("parts", str(here.with_name("evkey_parts_bench.json")))).read_text(
            encoding="utf-8"
        )
    )["stages"]["late"]
    hard = set(bench["take_all"])
    n_hard, n_rest = len(hard), len(bench["ids"]) - len(hard)
    held = set(split["held_out"]["late"])
    recs = load(args["keys"].split(","), args["grid"], sorted(bench["ids"]), base, blocks)
    for r in recs:
        r["kind"] = "hard" if r["id"] in hard else "sampled"
        r["tuned"] = r["id"] not in held
    if "new_keys" in args:
        picked = json.loads(Path(args["ids"]).read_text(encoding="utf-8"))["picked"]["late"]
        fresh = load(args["new_keys"].split(","), args["new_grid"], sorted(picked), base, blocks)
        for r in fresh:
            r.update(kind="new", tuned=False)
        recs += fresh
    few = sorted(r["id"] for r in recs if len(r["halves"]) < min_halves)
    recs = [r for r in recs if len(r["halves"]) >= min_halves]
    for r in recs:
        r["sums"] = position_sums(r)
    sets = [
        ("never used for tuning", [r for r in recs if not r["tuned"]]),
        ("every position", recs),
        ("the hard positions", [r for r in recs if r["kind"] == "hard"]),
        ("the others", [r for r in recs if r["kind"] != "hard"]),
        ("the old sampled positions", [r for r in recs if r["kind"] == "sampled"]),
        ("the never-used positions", [r for r in recs if r["kind"] == "new"]),
        ("discards", [r for r in recs if not r["claim"]]),
        ("claims", [r for r in recs if r["claim"]]),
    ]
    mix = "the benchmark's own mix" if own else "every position once"
    lines = [
        f"from the 48th discard; positions counted in {mix}; a phone figure = {base} layouts,"
        f" {blocks} block(s) averaged; positions with fewer than {min_halves} halves left out:"
        f" {few}",
        "set                                hard+sampled+never-used, halves a position |"
        " typical miss (90 % range) | figures within 5 | gap to the best move within 5 | offset |"
        " no bias, an exact figure: within 5 | the key's own noise: a half, the middle |"
        " within 5 at a noiseless key: line, curve | like for like, within 5 of the other"
        " halves' middle: a key half, the phone | gain over the first choice: the phone's EV,"
        " every half but one decides, the middle's best move (reads high) |"
        " squared difference between files over within a file",
    ]
    lines += [line(name, rs, own, n_hard, n_rest, boot) for name, rs in sets]
    text = "\n".join(lines) + "\n"
    if "out" in args:
        Path(args["out"]).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
