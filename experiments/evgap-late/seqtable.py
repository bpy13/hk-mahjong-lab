"""seqtable.py <run dirs, comma list> <late-hands dir>: Task 52's table of the samplers that start
without the real layout (`evgrid` sources `name:seq:...`, each with the source `real:0:0:0:2`).

Per source, over the positions it ran on:
* level: the median of its layouts' log weight less the real layout's (median over positions), the
  share of its layouts heavier than the real one, the share of positions where the real one
  outweighs all of them (the gate: 0.4 to 0.6, and under 0.1);
* hand distance (share of the others' concealed tiles the same seat does not hold): from its layouts
  to the real hands, and between two of its own layouts (a run that covers the range is as far from
  itself as from the real hands);
* its 4-discard reading against R (the real hands with the undrawn wall reshuffled, source `r64` of
  the late-hands dir): mean squared distance less the app's sampler's (source `belief` of the same
  dir), points squared a move, with a 90 % bootstrap range (exact between methods that do not know
  the real hands);
* what the weights were worth at the end (share of particles), distinct starts the kept layouts
  descend from, network calls and seconds a position (one thread of this PC)."""

# ruff: noqa: E501 (a table row is kept on one line)

import json
import os
import sys

import numpy as np

rng = np.random.default_rng(5)


def load(d):
    out = {}
    for fn in sorted(os.listdir(d)):
        if fn.startswith("grid-") and fn.endswith(".json"):
            with open(os.path.join(d, fn), encoding="utf-8") as f:
                r = json.load(f)
            if "sources" in r:
                out[r["id"]] = r
    return out


def hands_of(rows):
    return np.array([[[int(c) for c in seat] for seat in lay] for lay in rows], float)


def hdist(a, b, skip_same=False):
    a2 = a.reshape(len(a), 1, -1)
    b2 = b.reshape(1, len(b), -1)
    off = np.clip(a2 - b2, 0, None).sum(axis=2) / a2.sum(axis=2)
    if skip_same:
        off = off[~np.eye(len(a), dtype=bool)]
    return float(off.mean())


def centred(v):
    return v - v.mean()


def reading(src):
    return centred(np.array(src["fast"]["d4"], float).mean(axis=0))


runs = [load(d) for d in sys.argv[1].split(",")]
hands = load(sys.argv[2])
names = sorted(
    {k for r in runs for p in r.values() for k, v in p["sources"].items() if v.get("seq")}
)
print(
    "source | positions | level: median, share heavier, real outweighs all | hand distance: to the real hands, between its layouts "
    "| reading: sq. distance to R less the app's [90 %] | weights worth, starts kept | network calls, seconds"
)
for k in names:
    rows = []
    for r in runs:
        for i, p in r.items():
            s = p["sources"].get(k)
            if not s or not s.get("seq") or "real" not in p["sources"]:
                continue
            real = p["sources"]["real"]["logw"][0]
            lw = np.array(s["logw"], float) - real
            row = {
                "level": float(np.median(lw)),
                "heavier": float(np.mean(lw > 0)),
                "none": float(np.all(lw <= 0)),
                "to_real": float(np.mean(s["hand_dist"])),
                "between": hdist(hands_of(s["hands"]), hands_of(s["hands"]), True)
                if "hands" in s
                else np.nan,
                "ess": s["ess"],
                "lineages": s["lineages"],
                "calls": s["stats"]["evals"],
                "secs": s["walk_s"],
                "sq": None,
            }
            h = hands.get(i)
            if h and h["moves"] == p["moves"] and "r64" in h["sources"]:
                R = reading(h["sources"]["r64"])
                app = reading(h["sources"]["belief"])
                x = reading(s)
                row["sq"] = (((R - x) ** 2).sum() - ((R - app) ** 2).sum(), len(x))
            rows.append(row)
    if not rows:
        continue

    def col(c, rows=rows):
        return np.array([r[c] for r in rows], float)

    sq = np.array([r["sq"] for r in rows if r["sq"] is not None], float)
    if len(sq):
        est = sq[:, 0].sum() / sq[:, 1].sum()
        boots = []
        for _ in range(2000):
            b = sq[rng.integers(0, len(sq), len(sq))]
            boots.append(b[:, 0].sum() / b[:, 1].sum())
        lo, hi = np.percentile(boots, [5, 95])
        sq_txt = f"{est:+7.1f} [{lo:+7.1f}, {hi:+7.1f}]"
    else:
        sq_txt = "   -"
    print(
        f"{k:6s} | {len(rows):3d} | {np.median(col('level')):+6.1f} {col('heavier').mean():.2f} {col('none').mean():.2f} "
        f"| {col('to_real').mean():.3f} {np.nanmean(col('between')):.3f} | {sq_txt} | {col('ess').mean():.2f} "
        f"{col('lineages').mean():.1f} | {col('calls').mean():8.0f} {col('secs').mean():6.0f}"
    )
