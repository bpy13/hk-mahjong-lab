"""ramp.py <grid dirs, comma list> [walk names, comma list]

Per walk and per position: where its layouts sit against the real layout's log weight, how far its hands
are from the real hands, and how close its 4-discard reading is to the same reading on the real hands
(squared error over the legal moves, centred, as a share of the real-hands reading's own spread).
Positions are then grouped by the walk's level, to see whether a walk that reaches the real layout's level
without starting from it also reads like the real hands."""

# ruff: noqa: E501 (a table row is kept on one line)

import json
import os
import sys

import numpy as np


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


dirs = sys.argv[1].split(",")
want = sys.argv[2].split(",") if len(sys.argv) > 2 else None
pos = {}
for d in dirs:
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("grid-") and fn.endswith(".json")):
            continue
        r = read_json(os.path.join(d, fn))
        if "sources" not in r:
            continue
        e = pos.setdefault(r["id"], {"discards": r["discards"], "moves": r["moves"], "s": {}})
        for k, v in r["sources"].items():
            e["s"].setdefault(k, v)


def centred(v):
    v = np.array(v, float).mean(axis=0)
    return v - v.mean()


rows = {}
for i, e in pos.items():
    s = e["s"]
    if "real" not in s or "r64" not in s or "belief" not in s:
        continue
    real_w = s["real"]["logw"][0]
    R = centred(s["r64"]["fast"]["d4"])
    app = centred(s["belief"]["fast"]["d4"])
    for k, v in s.items():
        if k in ("real", "r64", "belief") or "logw" not in v or "hand_dist" not in v:
            continue
        if want and k not in want:
            continue
        lw = np.array(v["logw"], float) - real_w
        x = centred(v["fast"]["d4"])
        rows.setdefault(k, []).append(
            (
                i,
                e["discards"],
                float(np.median(lw)),
                float(np.mean(lw > 0)),
                float(np.mean(v["hand_dist"])),
                float(((R - x) ** 2).sum()),
                float((R**2).sum()),
                float(((R - app) ** 2).sum()),
                float(np.mean(s["belief"]["hand_dist"])),
                float(np.max(lw)),
            )
        )

for k in sorted(rows):
    a = np.array(rows[k], float)
    print(f"\n== {k}: {len(a)} positions")
    print(
        "level of its layouts (median log weight less the real layout's) | n | hand distance | share of the real-hands reading stated | the app's sampler on the same positions: hand distance, share"
    )
    bands = [(-1e9, -30), (-30, -15), (-15, -6), (-6, -2), (-2, 1e9)]
    for lo, hi in bands:
        b = a[(a[:, 2] >= lo) & (a[:, 2] < hi)]
        if not len(b):
            continue
        lab = (
            f"{lo:+.0f} to {hi:+.0f}"
            if lo > -1e8 and hi < 1e8
            else (f"under {hi:+.0f}" if lo < -1e8 else f"{lo:+.0f} or more")
        )
        print(
            f"  {lab:14s} | {len(b):3d} | {b[:, 4].mean():.3f} | {1 - b[:, 5].sum() / b[:, 6].sum():+.2f} | "
            f"{b[:, 8].mean():.3f}  {1 - b[:, 7].sum() / b[:, 6].sum():+.2f}"
        )
    print(
        f"  all            | {len(a):3d} | {a[:, 4].mean():.3f} | {1 - a[:, 5].sum() / a[:, 6].sum():+.2f} | "
        f"{a[:, 8].mean():.3f}  {1 - a[:, 7].sum() / a[:, 6].sum():+.2f}   median level {np.median(a[:, 2]):+.1f}, "
        f"positions with a layout heavier than the real one {np.mean(a[:, 3] > 0):.2f}"
    )
    if "-v" in sys.argv:
        for r in sorted(rows[k], key=lambda r: -r[2])[:14]:
            print(
                f"     id {int(r[0]):4d} discards {int(r[1]):3d} level {r[2]:+6.1f} best {r[9]:+6.1f} heavier {r[3]:.2f} hand {r[4]:.2f} "
                f"err/spread {r[5] / max(r[6], 1e-9):.2f} (app {r[7] / max(r[6], 1e-9):.2f}, hand {r[8]:.2f}) spread {r[6]:.0f}"
            )
