"""chains.py <chains dir> <other grid dirs, comma list> <benchmark dirs, comma list> [chain prefix=k]

Independent cooled walks from free draws (sources k1, k2, ... of the chains dir, each with its log
importance weight `ais` and every layout's hands), read against:

* the real layout's own log weight (source `real` of another grid dir),
* R, the 4-discard reading on the real hands (source `r64`), and the app's sampler (`belief`),
* the benchmark's EV (two halves).

Prints: the level each chain reached, how the chains' weights spread, hand distances between
chains against their distance to the real hands, and the EV reading of several ways to combine
the chains (differences in squared error against R between two methods that do not know the real
hands are exact)."""

# ruff: noqa: E501 (a table row is kept on one line)

import json
import os
import sys

import numpy as np


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


cdir = sys.argv[1]
gdirs = sys.argv[2].split(",")
bdirs = sys.argv[3].split(",")
prefix = sys.argv[4] if len(sys.argv) > 4 else "k"
rng = np.random.default_rng(11)
READ = "d4"


def load(d):
    out = {}
    for fn in sorted(os.listdir(d)):
        if fn.startswith("grid-") and fn.endswith(".json"):
            r = read_json(os.path.join(d, fn))
            if "sources" in r:
                out[r["id"]] = r
    return out


def hands_of(rows):
    """[layout][seat][34] counts from the digit strings."""
    return np.array([[[int(c) for c in seat] for seat in lay] for lay in rows], float)


def hdist(a, b):
    """Mean over layout pairs of the share of a's tiles the same seat lacks in b."""
    a2 = a.reshape(len(a), 1, -1)
    b2 = b.reshape(1, len(b), -1)
    off = np.clip(a2 - b2, 0, None).sum(axis=2)
    return float((off / a2.sum(axis=2)).mean())


def centred(v):
    return v - v.mean()


chains = load(cdir)
other = [load(d) for d in gdirs]
truth = {}
for d in bdirs:
    for fn in sorted(os.listdir(d)):
        if fn.startswith("pos-") and fn.endswith(".json"):
            i = int(fn[4:-5])
            if i in chains:
                r = read_json(os.path.join(d, fn))
                if "halves" in r and len(r["halves"]) >= 2:
                    truth[i] = (
                        r["legal"],
                        [np.array(h["points"], float).mean(axis=0) for h in r["halves"]],
                    )


def src(i, name, moves):
    for o in other:
        r = o.get(i)
        if r and r["moves"] == moves and name in r["sources"]:
            return r["sources"][name]
    return None


rows = []
for i, r in chains.items():
    moves = r["moves"]
    real = src(i, "real", moves)
    r64 = src(i, "r64", moves)
    if real is None or r64 is None or i not in truth or truth[i][0] != moves:
        continue
    names = sorted(k for k in r["sources"] if k.startswith(prefix) and "ais" in r["sources"][k])
    if len(names) < 2:
        continue
    real_logw = real["logw"][0]
    ch = []
    for k in names:
        s = r["sources"][k]
        lw = np.array(s["logw"], float) - real_logw
        ch.append(
            {
                "ais": s["ais"] if s["ais"] is not None else -1e9,
                "lw": lw,
                "level": float(np.median(lw)),
                "path": np.array(s["ramp_logw"], float) - real_logw,
                "hands": hands_of(s["hands"]),
                "hd": float(np.mean(s["hand_dist"])),
                "read": centred(np.array(s["fast"][READ], float).mean(axis=0)),
                "calls": s["stats"]["evals"],
            }
        )
    post = src(i, "post", moves)
    rows.append(
        {
            "id": i,
            "discards": r["discards"],
            "ch": ch,
            "real_hands": hands_of([r["real_hands"]]),
            "app_hands": hands_of(r["sources"]["belief"]["hands"]),
            "app": centred(np.array(r["sources"]["belief"]["fast"][READ], float).mean(axis=0)),
            "R": centred(np.array(r64["fast"][READ], float).mean(axis=0)),
            "post": None
            if post is None
            else centred(np.array(post["fast"][READ], float).mean(axis=0)),
            "ab": [centred(h) for h in truth[i][1]],
        }
    )
n_ch = len(rows[0]["ch"])
print(f"positions {len(rows)}, chains a position {n_ch}, reading {READ}")

# 1. Levels.
lv = np.array([c["level"] for e in rows for c in e["ch"]])
hv = np.array([(c["lw"] > 0).mean() for e in rows for c in e["ch"]])
calls = np.mean([c["calls"] for e in rows for c in e["ch"]])
print(
    f"\n1. level of a chain (median log weight of its layouts less the real layout's), {len(lv)} chains: "
    f"median {np.median(lv):+.1f}, 10 % {np.percentile(lv, 10):+.1f}, 90 % {np.percentile(lv, 90):+.1f}; "
    f"chains within 2: {np.mean(lv >= -2):.2f}, within 6: {np.mean(lv >= -6):.2f}; "
    f"share of layouts heavier than the real one {hv.mean():.2f}; network calls a chain {calls:.0f}"
)
best = np.array([max(c["level"] for c in e["ch"]) for e in rows])
print(
    f"   best chain of a position: median {np.median(best):+.1f}, positions with one within 2: {np.mean(best >= -2):.2f}, "
    f"within 6: {np.mean(best >= -6):.2f}"
)
paths = np.array([c["path"] for e in rows for c in e["ch"]])
marks = [0, 5, 10, 15, 20, 25, 30, 35, 40]
print(
    "   level along the ramp (median over chains) at stage "
    + ", ".join(f"{m}: {np.median(paths[:, m]):+.0f}" for m in marks if m < paths.shape[1])
)

# 2. Weights.
ess, top_is_best, wspread = [], [], []
for e in rows:
    a = np.array([c["ais"] for c in e["ch"]])
    w = np.exp(a - a.max())
    ess.append(w.sum() ** 2 / (w**2).sum())
    top_is_best.append(int(np.argmax(a) == np.argmax([c["level"] for c in e["ch"]])))
    wspread.append(a.max() - np.median(a))
    e["w"] = w / w.sum()
ess = np.array(ess)
print(
    f"\n2. chain weights: chains the weights are worth, mean {ess.mean():.2f} of {n_ch} (positions under 1.5: {np.mean(ess < 1.5):.2f}); "
    f"heaviest chain's log weight less the median chain's: median {np.median(wspread):.1f}; "
    f"heaviest chain is the highest-level chain in {np.mean(top_is_best):.2f}"
)


# 3. Hand distances.
def band(name, keep):
    to_real, between, within, n_pairs = [], [], [], 0
    for e in rows:
        ok = [c for c in e["ch"] if keep(c)]
        for c in ok:
            to_real.append(hdist(c["hands"], e["real_hands"]))
            within.append(hdist(c["hands"][::2], c["hands"][1::2]))
        for x in range(len(ok)):
            for y in range(x + 1, len(ok)):
                between.append(hdist(ok[x]["hands"], ok[y]["hands"]))
                n_pairs += 1
    if to_real:
        b = f"{np.mean(between):.3f}" if between else "  -  "
        print(
            f"   {name:22s} chains {len(to_real):3d} | to the real hands {np.mean(to_real):.3f} | between chains of a position {b} ({n_pairs} pairs) | inside a chain {np.mean(within):.3f}"
        )


print(
    "\n3. hand distance (share of the others' concealed tiles the same seat does not hold in the other layout)"
)
band("every chain", lambda c: True)
band("level under -15", lambda c: c["level"] < -15)
band("level -15 to -6", lambda c: -15 <= c["level"] < -6)
band("level -6 to -2", lambda c: -6 <= c["level"] < -2)
band("level -2 or more", lambda c: c["level"] >= -2)
app_real = np.mean([hdist(e["app_hands"], e["real_hands"]) for e in rows])
app_in = np.mean([hdist(e["app_hands"][::2], e["app_hands"][1::2]) for e in rows])
app_ch = np.mean([hdist(c["hands"], e["app_hands"]) for e in rows for c in e["ch"]])
print(
    f"   the app's sampler: to the real hands {app_real:.3f} | between its own layouts {app_in:.3f} | chain to the app's layouts {app_ch:.3f}"
)


# 4. Readings.
def combos(e):
    ch = e["ch"]
    reads = np.array([c["read"] for c in ch])
    out = {
        "one chain (first)": reads[0],
        "plain mean of chains": reads.mean(axis=0),
        "weighted mean": (e["w"][:, None] * reads).sum(axis=0),
        "heaviest chain": reads[int(np.argmax(e["w"]))],
        "highest-level chain": reads[int(np.argmax([c["level"] for c in ch]))],
        "the app's sampler": e["app"],
    }
    if e["post"] is not None:
        out["benchmark's walk"] = e["post"]
    return out


def table(name, sel):
    print(f"\n4. EV reading, {name}: {len(sel)} positions")
    print(
        "   method                 | against the real hands: share, slope, mean sq error, less the app's [90 %] | share of the benchmark"
    )
    names = list(combos(sel[0]).keys()) if sel else []
    for k in names:
        per = []
        for e in sel:
            c = combos(e)
            if k not in c:
                continue
            x, R, app = c[k], e["R"], e["app"]
            a, b = e["ab"]
            per.append(
                (
                    ((R - x) ** 2).sum(),
                    (R**2).sum(),
                    (R * x).sum(),
                    (x**2).sum(),
                    ((R - app) ** 2).sum(),
                    ((a - x) * (b - x)).sum(),
                    (a * b).sum(),
                    len(x),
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
            f"   {k:22s} | {v[0]:+.2f}  {v[1]:5.2f}  {v[2]:7.1f}  {v[3]:+7.1f} [{lo[3]:+7.1f}, {hi[3]:+7.1f}] | {v[4]:+.2f} [{lo[4]:+.2f}, {hi[4]:+.2f}]   n {len(p)}"
        )


table("every position", rows)
table(
    "positions where a chain came within 2 of the real level",
    [e for e in rows if max(c["level"] for c in e["ch"]) >= -2],
)
table(
    "positions where two chains came within 6",
    [e for e in rows if sum(c["level"] >= -6 for c in e["ch"]) >= 2],
)

# 5. Do two chains of a position agree with each other as well as with the real hands?
dd, dr, dd_hi, dr_hi = [], [], [], []
for e in rows:
    ch = e["ch"]
    for x in range(len(ch)):
        dr.append(((ch[x]["read"] - e["R"]) ** 2).mean())
        for y in range(x + 1, len(ch)):
            dd.append(((ch[x]["read"] - ch[y]["read"]) ** 2).mean())
            if ch[x]["level"] >= -6 and ch[y]["level"] >= -6:
                dd_hi.append(dd[-1])
        if ch[x]["level"] >= -6:
            dr_hi.append(dr[-1])
print(
    f"\n5. mean squared difference of readings: two chains of a position {np.mean(dd):.1f}, a chain and the real hands {np.mean(dr):.1f}"
    + (
        f"; chains within 6 of the level: {np.mean(dd_hi):.1f} ({len(dd_hi)} pairs) and {np.mean(dr_hi):.1f} ({len(dr_hi)} chains)"
        if dd_hi
        else ""
    )
)
