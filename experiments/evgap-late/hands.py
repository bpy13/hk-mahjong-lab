"""hands.py <grid dirs, comma list> <benchmark dirs, comma list> [reading=d4] [stages]

A grid dir written `dir=name` contributes only its app source, read as `name` (a candidate hand
reading, plan Task 52b).

Late mahjong positions: each source of layouts read against two yardsticks, over every legal move
(values centred on the position's mean over its legal moves, summed over position x move cells):

* R = the same reading on the REAL hands with the undrawn wall reshuffled (source r64). For a method
  that does not know the real hands, mean (R - x)^2 = its true error + a term that is the same for
  every such method, so DIFFERENCES between two honest methods are their true differences.
* T = the benchmark's own EV (two halves a, b): share = 1 - sum (a - x)(b - x) / sum a b.

Sources are merged by position id over the grid dirs (first dir wins)."""

# ruff: noqa: E501 (a table row is kept on one line)

import json
import os
import sys

import numpy as np


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


gdirs = sys.argv[1].split(",")
bdirs = sys.argv[2].split(",")
reading = sys.argv[3] if len(sys.argv) > 3 else "d4"
rng = np.random.default_rng(7)

pos = {}
for d in gdirs:
    # `dir=name` reads that dir's app source ("belief") as `name`: a candidate hand reading run
    # through evgrid with `belief=<candidate> walks=none` (plan Task 52b).
    d, _, rename = d.partition("=")
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("grid-") and fn.endswith(".json")):
            continue
        r = read_json(os.path.join(d, fn))
        if "sources" not in r:
            continue
        e = pos.setdefault(r["id"], {"discards": r["discards"], "moves": r["moves"], "s": {}})
        if e["moves"] != r["moves"]:
            continue
        for k, v in r["sources"].items():
            if rename:
                if k != "belief":
                    continue
                k = rename
            if "fast" in v and reading in v["fast"]:
                e["s"].setdefault(k, np.array(v["fast"][reading], float))

truth = {}
for d in bdirs:
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("pos-") and fn.endswith(".json")):
            continue
        i = int(fn[4:-5])
        if i not in pos:
            continue
        r = read_json(os.path.join(d, fn))
        if r.get("win_legal") or "halves" not in r:
            continue
        halves = [np.array(h["points"], float).mean(axis=0) for h in r["halves"]]
        truth[i] = (r["legal"], halves)

rows = []
for i, e in pos.items():
    if "r64" not in e["s"] or i not in truth:
        continue
    legal, halves = truth[i]
    if legal != e["moves"] or len(halves) < 2:
        continue
    rows.append((i, e))
print(
    "positions with the real-hands reading and the benchmark's EV:", len(rows), "| reading", reading
)


def centred(v):
    return v - v.mean()


names = sorted({k for _, e in rows for k in e["s"] if k != "r64"})
order = ["belief", "post", "p0", "p20k", "c0", "c100", "c300", "c1000", "c3000", "c10k", "c20k"]
names = [n for n in order if n in names] + [n for n in names if n not in order]


def table(stage_name, keep):
    print(f"\n== {stage_name}")
    print(
        "source   n  | against the real hands: share, slope, mean sq error, less the app's [90 %] | "
        "against the benchmark: share [90 %] | layouts"
    )
    sel = [(i, e) for i, e in rows if keep(e["discards"])]
    for k in ["r64"] + names:
        per = []
        for i, e in sel:
            if k not in e["s"] or "belief" not in e["s"]:
                continue
            x = centred(e["s"][k].mean(axis=0))
            app = centred(e["s"]["belief"].mean(axis=0))
            real = centred(e["s"]["r64"].mean(axis=0))
            a, b = (centred(h) for h in truth[i][1])
            per.append(
                (
                    ((real - x) ** 2).sum(),
                    (real**2).sum(),
                    (real * x).sum(),
                    (x**2).sum(),
                    ((real - app) ** 2).sum(),
                    ((a - x) * (b - x)).sum(),
                    (a * b).sum(),
                    len(x),
                    len(e["s"][k]),
                )
            )
        if len(per) < 5:
            continue
        p = np.array(per, float)

        def stats(q):
            s = q.sum(axis=0)
            return (
                1 - s[0] / s[1],
                s[2] / s[3] if s[3] > 0 else float("nan"),
                s[0] / s[7],
                (s[0] - s[4]) / s[7],
                1 - s[5] / s[6],
            )

        v = stats(p)
        boots = np.array([stats(p[rng.integers(0, len(p), len(p))]) for _ in range(1000)])
        lo, hi = np.percentile(boots, 5, axis=0), np.percentile(boots, 95, axis=0)
        print(
            f"{k:7s} {len(p):3d} | {v[0]:+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]  {v[1]:.2f}  {v[2]:7.1f}  "
            f"{v[3]:+7.1f} [{lo[3]:+7.1f}, {hi[3]:+7.1f}] | {v[4]:+.2f} [{lo[4]:+.2f}, {hi[4]:+.2f}] | {int(p[0, 8])}"
        )


if len(sys.argv) > 4 and sys.argv[4] == "stages":
    for lo in (0, 12, 24, 36, 48, 60):
        table(
            f"{lo} to {lo + 11} discards" if lo < 60 else "from the 60th discard",
            lambda d, lo=lo: lo <= d < (lo + 12 if lo < 60 else 999),
        )
    table("before the 48th discard", lambda d: d < 48)
    table("from the 48th discard", lambda d: d >= 48)
    table("every position", lambda d: True)
else:
    table("48 to 59 discards", lambda d: 48 <= d < 60)
    table("from the 60th discard", lambda d: d >= 60)
    table("from the 48th discard", lambda d: d >= 48)
