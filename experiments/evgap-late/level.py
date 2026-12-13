"""level.py <dir>[,<dir>...]: each walk's layouts against the real layout's own log weight.

The source `real` (spec real:0:0:0:2) is the real wall itself. For every other walk source of the same
position: its layouts' log weight less the real layout's, and the share of its layouts that are heavier than
the real one (a sampler of the true posterior gives a uniform share: the real layout is one draw of it,
if the players were the model). Sources are merged by position id over the dirs (first dir wins)."""

# ruff: noqa: E501 (a table row is kept on one line)

import json
import os
import sys

import numpy as np


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


dirs = sys.argv[1].split(",")
pos = {}
for d in dirs:
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("grid-") and fn.endswith(".json")):
            continue
        r = read_json(os.path.join(d, fn))
        if "sources" not in r:
            continue
        e = pos.setdefault(r["id"], {"discards": r["discards"], "s": {}})
        for k, v in r["sources"].items():
            if k != "belief" and "logw" in v:
                e["s"].setdefault(k, v)
            if k == "belief" and "hand_dist" in v:
                e.setdefault("belief_hand", float(np.mean(v["hand_dist"])))
have = {i: e for i, e in pos.items() if "real" in e["s"]}
print("positions", len(pos), "with the real layout's weight", len(have))
bad = [
    i
    for i, e in have.items()
    if max(e["s"]["real"]["dist"]) > 0 or np.ptp(e["s"]["real"]["logw"]) > 1e-9
]
print("real source not the real wall in", len(bad), "positions")
names = sorted({k for e in have.values() for k in e["s"] if k != "real"})


def stage(dv):
    return "48-59" if dv < 60 else "60+  "


print(
    "\nsource stage  n | median layout less the real one: median over positions, 10 %, 90 % | share of layouts heavier "
    "than the real one: mean, positions with none, with all | rank thirds | dist"
)
for k in names:
    rows = []
    for e in have.values():
        if k not in e["s"]:
            continue
        real = e["s"]["real"]["logw"][0]
        lw = np.array(e["s"][k]["logw"], float)
        v = e["s"][k]
        rows.append(
            (
                e["discards"],
                np.median(lw) - real,
                np.mean(lw > real),
                np.mean(v.get("dist", [np.nan])),
                np.mean(v.get("hand_dist", [np.nan])),
                v.get("stats", {}).get("evals", np.nan),
                v.get("ramp_evals", np.nan),
                v.get("stats", {}).get("steps", np.nan),
            )
        )
    a = np.array(rows, float)
    for lab, m in (("48-59", a[:, 0] < 60), ("60+  ", a[:, 0] >= 60), ("all  ", a[:, 0] >= 0)):
        b = a[m]
        if not len(b):
            continue
        thirds = [
            np.mean(b[:, 2] < 1 / 3),
            np.mean((b[:, 2] >= 1 / 3) & (b[:, 2] <= 2 / 3)),
            np.mean(b[:, 2] > 2 / 3),
        ]
        print(
            f"{k:6s} {lab} {len(b):3d} | {np.median(b[:, 1]):+7.1f} {np.percentile(b[:, 1], 10):+7.1f} "
            f"{np.percentile(b[:, 1], 90):+7.1f} | {np.mean(b[:, 2]):.2f} {np.mean(b[:, 2] == 0):.2f} "
            f"{np.mean(b[:, 2] == 1):.2f} | {thirds[0]:.2f} {thirds[1]:.2f} {thirds[2]:.2f} | {np.mean(b[:, 3]):.3f}"
            f" | hand {np.mean(b[:, 4]):.3f} | calls {np.mean(b[:, 5]):8.0f} ramp {np.mean(b[:, 6]):8.0f} steps {np.mean(b[:, 7]):6.0f}"
        )
bh = [(e["discards"], e["belief_hand"]) for e in have.values() if "belief_hand" in e]
if bh:
    a = np.array(bh, float)
    print(
        f"\nthe app's sampler, share of the others' concealed tiles not really held: 48-59 "
        f"{np.mean(a[a[:, 0] < 60, 1]):.3f} | 60+ {np.mean(a[a[:, 0] >= 60, 1]):.3f} | all {np.mean(a[:, 1]):.3f} (n {len(a)})"
    )

# The path of a walk from the real wall: its kept layouts in order (name, steps before the first, steps apart).
paths = [a.split(":") for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else []
for name, first, apart in paths:
    first, apart = int(first), int(apart)
    rows = [
        (
            e["discards"],
            np.array(e["s"][name]["logw"], float) - e["s"]["real"]["logw"][0],
            np.array(e["s"][name]["dist"], float),
        )
        for e in have.values()
        if name in e["s"]
    ]
    if not rows:
        continue
    n = min(len(r[1]) for r in rows)
    picks = sorted({0, 1, 3, 7, 15, 31, n - 1} & set(range(n)))
    print(
        f"\npath of {name}: steps from its start | log weight less the real layout's, median over positions (48-59 | 60+) | dist"
    )
    for j in picks:
        lo = [r[1][j] for r in rows if r[0] < 60]
        hi = [r[1][j] for r in rows if r[0] >= 60]
        dd = [r[2][j] for r in rows]
        print(
            f"  {first + (j + 1) * apart:6d} | {np.median(lo) if lo else float('nan'):+7.1f} | "
            f"{np.median(hi) if hi else float('nan'):+7.1f} | {np.mean(dd):.3f}"
        )
