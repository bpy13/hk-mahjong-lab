"""follow.py <grid dirs, comma list> <benchmark dirs, comma list> [reading=d4] [mean|first]

How much of the benchmark's EV follows the real hands, by stage. Per position x move cell, values
less the position's mean over its legal moves (`mean`, as hands.py) or less the value of the
network's first choice (`first`, as the study's main tables):

  m = the benchmark's EV (mean of its two halves a, b)
  x = the app's reading (source belief, 64 layouts)        R = the same reading on the REAL hands (r64)
  g = R - x: what the real hands add to the reading

If the app's reading is fair (it does not know the real hands, and the real hands add nothing to it
on average), then sum (m - x) g, less the app's own sampling noise, is the part of the benchmark's
EV that moves with the real hands. follow = that sum / sum g^2 (noise taken out): 0 when the
benchmark is the fair EV, about 1 when it follows the real hands as far as this reading shows
them. hind >= (sum (m - x) g)^2 / sum g^2 is then a lower bound on the hindsight part H of
sum a b = S + H, and every share measured with the benchmark is the true share times S / (S + H)
<= top. A method's own noise is read from two halves of its layouts."""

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
ref = sys.argv[4] if len(sys.argv) > 4 else "mean"
assert ref in ("mean", "first")
rng = np.random.default_rng(7)

pos = {}
for d in gdirs:
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("grid-") and fn.endswith(".json")):
            continue
        r = read_json(os.path.join(d, fn))
        if "sources" not in r:
            continue
        e = pos.setdefault(r["id"], {"discards": r["discards"], "moves": r["moves"], "s": {}})
        if e["moves"] != r["moves"]:
            continue
        for k in ("belief", "r64"):
            v = r["sources"].get(k)
            if v and "fast" in v and reading in v["fast"]:
                e["s"].setdefault(k, np.array(v["fast"][reading], float))

rows = []
for d in bdirs:
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("pos-") and fn.endswith(".json")):
            continue
        i = int(fn[4:-5])
        e = pos.get(i)
        if e is None or "belief" not in e["s"] or "r64" not in e["s"]:
            continue
        r = read_json(os.path.join(d, fn))
        if r.get("win_legal") or "halves" not in r or r["legal"] != e["moves"]:
            continue
        halves = [np.array(h["points"], float).mean(axis=0) for h in r["halves"]]
        if len(halves) < 2:
            continue
        top = int(np.argmax(r["net_scores"]))
        rows.append((e["discards"], e["s"]["belief"], e["s"]["r64"], halves[0], halves[1], top))
print("positions:", len(rows), "| reading", reading, "| values less the", ref)


def rel(v, top):
    return v - (v.mean() if ref == "mean" else v[top])


def halves_noise(layouts, top):
    """Sum over moves of the squared sampling error of the mean over all the layouts."""
    n = len(layouts) // 2
    d = rel(layouts[:n].mean(axis=0), top) - rel(layouts[n : 2 * n].mean(axis=0), top)
    return (d**2).sum() / 4


def cells(sel):
    per = []
    for _, bel, real, a, b, top in sel:
        x, big_r = rel(bel.mean(axis=0), top), rel(real.mean(axis=0), top)
        a, b = rel(a, top), rel(b, top)
        m = (a + b) / 2
        per.append(
            (
                (a * b).sum(),
                ((a - x) * (b - x)).sum(),
                ((a - big_r) * (b - big_r)).sum(),
                ((big_r - x) ** 2).sum(),
                ((m - x) * (big_r - x)).sum(),
                halves_noise(bel, top),
                halves_noise(real, top),
                len(x),
                ((a - b) ** 2).sum() / 4,
            )
        )
    return np.array(per, float)


def stats(p):
    s = p.sum(axis=0)
    n = s[7]
    vb, dx, dr, g, c, ee, er = (s[k] / n for k in range(7))
    g_clean = g - ee - er
    c_clean = c - ee
    follow = c_clean / g_clean if g_clean > 0 else float("nan")
    hind = c_clean**2 / g_clean if g_clean > 0 and c_clean > 0 else 0.0
    top = 1 - hind / vb if vb > 0 else float("nan")
    return (vb, 1 - dx / vb, 1 - dr / vb, g, ee, er, follow, hind / vb, top, s[8] / n)


def line(name, sel):
    if len(sel) < 5:
        return
    p = cells(sel)
    v = stats(p)
    boots = np.array([stats(p[rng.integers(0, len(p), len(p))]) for _ in range(2000)])
    lo, hi = np.nanpercentile(boots, 5, axis=0), np.nanpercentile(boots, 95, axis=0)
    print(
        f"{name:8s} {len(p):4d} | {v[0]:7.1f} {v[9]:6.1f} | {v[1]:+.2f} {v[2]:+.2f} | {v[3]:7.1f} {v[4]:5.1f} {v[5]:5.1f} | "
        f"{v[6]:+.2f} [{lo[6]:+.2f}, {hi[6]:+.2f}] | {v[7]:.2f} [{lo[7]:.2f}, {hi[7]:.2f}] | {v[8]:.2f} [{lo[8]:.2f}, {hi[8]:.2f}]"
    )


print(
    "discards    n | sum ab, half noise | share of the benchmark: app, R | sum g^2, app noise, R noise | "
    "follow [90 %] | hindsight part of sum ab, at least | top measured share, at most"
)
for lo in (0, 12, 24, 36, 48, 60):
    line(
        f"{lo}-{lo + 11}" if lo < 60 else "60+",
        [r for r in rows if lo <= r[0] < (lo + 12 if lo < 60 else 999)],
    )
line("0-47", [r for r in rows if r[0] < 48])
line("48+", [r for r in rows if r[0] >= 48])
line("all", rows)
