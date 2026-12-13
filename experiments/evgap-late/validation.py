"""validation.py <run dir>[,<run dir>...]: the benchmark's stored validation (`evcheck validate`) by stage.

Each run dir holds `pos-*.json` of `evcheck validate` (runs/evcheck/val-sampler: 64 positions with the
log weights; runs/evcheck/val-ev: 40 positions, also with EVs). Per stage of the hand: the real
layout's log weight, the mean log weight of the plain walk's layouts (it starts at the real layout) and
of the cold walk's (free steps first, then the weights on), the real layout's rank among each walk's
layouts (a fair sampler gives 0.5), and with EVs, how far the cold walk's EVs sit from the plain
walk's two halves, beyond what their noise explains (root mean square a move, points)."""

# ruff: noqa: E501 (a table row is kept on one line)

import glob
import json
import os
import sys

import numpy as np

STAGES = [
    (0, 12, "0-11"),
    (12, 24, "12-23"),
    (24, 36, "24-35"),
    (36, 48, "36-47"),
    (48, 999, "48+"),
]


def rank(truth, logw):
    """The share of layouts lighter than the real one (ties count half)."""
    lw = np.asarray(logw, float)
    return float(np.mean(lw < truth - 1e-9) + 0.5 * np.mean(np.abs(lw - truth) <= 1e-9))


for d in sys.argv[1].split(","):
    ds = []
    for f in sorted(glob.glob(os.path.join(d, "pos-*.json"))):
        with open(f, encoding="utf-8") as fh:
            ds.append(json.load(fh))
    cold = ds[0]["walks"]["cold"]
    print(
        f"\n{d}: {len(ds)} positions; cold walk {cold['stats']['steps']} steps "
        f"(free steps, then the weights on), plain walk {ds[0]['walks']['plain_a']['stats']['steps']} steps"
    )
    has_ev = all(len(x["walks"]["cold"]["ev"]) for x in ds)
    print(
        "discards | positions | log weight: real layout, plain walk, cold walk | rank of the real layout: plain, cold"
        + (" | cold EV off the plain halves, rms a move beyond noise" if has_ev else "")
    )
    for lo, hi, name in STAGES:
        sel = [x for x in ds if lo <= x["discards"] < hi]
        if not sel:
            continue
        real = np.mean([x["true_logw"] for x in sel])
        plain = np.mean([np.mean(x["walks"]["plain_a"]["logw"]) for x in sel])
        cw = np.mean([np.mean(x["walks"]["cold"]["logw"]) for x in sel])
        rp = np.mean([rank(x["true_logw"], x["walks"]["plain_a"]["logw"]) for x in sel])
        rc = np.mean([rank(x["true_logw"], x["walks"]["cold"]["logw"]) for x in sel])
        line = f"{name:8s} | {len(sel):3d} | {real:6.1f} {plain:6.1f} {cw:6.1f} | {rp:.2f} {rc:.2f}"
        if has_ev:
            # (cold - a)(cold - b) has mean (cold - truth)^2 plus the cold walk's own noise only:
            # the plain halves' noise cancels. Reported as a root, clipped at 0.
            num = 0.0
            n = 0
            for x in sel:
                c = np.asarray(x["walks"]["cold"]["ev"], float)
                a = np.asarray(x["walks"]["plain_a"]["ev"], float)
                b = np.asarray(x["walks"]["plain_b"]["ev"], float)
                num += float(np.sum((c - a) * (c - b)))
                n += len(c)
            line += f" | {np.sqrt(max(num / n, 0.0)):5.1f}"
        print(line)
