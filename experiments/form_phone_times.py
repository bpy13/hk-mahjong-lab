"""What the whole-hand form costs a phone, from the hands that form_phone_timing.mjs timed.

Plan 2026-11-16 Task 106; study docs/study-results/2026-12-23-move-ev.md.

    python experiments/form_phone_times.py <times.jsonl>... [native=<folder>[,<folder>]]

A hand's load factor is the median of its unit checks over 2.18 ms, what a quiet PC reads. A
phone's time is three times the Node time over that factor. For each stretch a line is fitted
(least squares) to the hands' times over the decisions read there, by the hands with one or
more. The long hand is the one the lab's count stands on: 8 early decisions, then 4.45, 4.05
and 7.8 in the three stretches. It is read off the lines; the early decisions and the joining
stand at their mean. Ranges (90 %) come from redrawing the hands.

`native=` folders hold `evform cmd=hand` files of the same hands. A native run draws other
guessed hands than the WebAssembly build, so the two are compared as two native runs are.
"""

import json
import sys
from pathlib import Path

import numpy as np

QUIET_MS, PHONE = 2.18, 3.0
LONG = (4.45, 4.05, 7.8)  # the long hand's decisions in the three stretches
# The count's phone thread-seconds for them, and the form it was made for (plan Task 102).
COUNT, COUNTED = (122.1, 148.6, 302.6), "24:3x48@12,36:3x64@12,48:5x128"
SPARE, DECISIONS, HAND_S, THREADS = 618.0, 23, 127.0, 6
NAMES = ("24 to 35 discards", "36 to 47 discards", "48 on")


def load_factor(rows, processor=False):
    """The median unit check over a quiet PC's: by the clock, or by the processor's time."""
    checks = [ms * share if processor else ms for r in rows for ms, share in r["units"]]
    return np.median(checks) / QUIET_MS


def table(rows, how="hand"):
    """By hand: decisions read in each stretch, phone seconds of its passes there, of the rest.
    `how` takes the load: each hand's own, the whole run's, by processor time, or not at all."""
    cpu = how == "processor"
    run = load_factor(rows)
    n, t, rest = np.zeros((len(rows), 3)), np.zeros((len(rows), 3)), np.zeros(len(rows))
    for i, r in enumerate(rows):
        factor = {"run": run, "plain": 1.0}.get(how) or load_factor([r], cpu)
        for d in r["decisions"]:
            if d["stretch"] is not None and "win_legal" not in d:
                n[i, d["stretch"]] += 1
        for p in r["passes"]:
            t[i, p["stretch"]] += PHONE * p["cpu_s" if cpu else "s"] / factor
        rest[i] = PHONE * r["join_cpu_s" if cpu else "join_s"] / factor
    return n, t, rest


def lines(n, t):
    """Each stretch's start and cost a decision."""
    out = []
    for s in range(3):
        has = n[:, s] > 0
        slope, start = np.polyfit(n[has, s], t[has, s], 1)
        out.append((start, slope))
    return out


def long_hand(n, t, rest):
    return sum(a + b * x for (a, b), x in zip(lines(n, t), LONG, strict=True)) + rest.mean()


def waits(row):
    """How long each decision waits for its figures, in phone seconds, and when the last one is
    ready after the hand's end. The decisions come evenly over the shortest hand's time. Six
    threads take the work in the decisions' order, and a pass takes its own steps in turn."""
    gap = HAND_S / DECISIONS
    factor = load_factor([row])
    work = {}
    for p in row["passes"]:
        for i, s, *_ in p["steps"]:
            work.setdefault(i, []).append(((p["stretch"], p["number"]), PHONE * s / factor))
    free, ready, out = [0.0] * THREADS, {}, []
    for i in sorted(work):
        ends = []
        for name, s in work[i]:
            k = int(np.argmin(free))
            free[k] = ready[name] = max(i * gap, ready.get(name, 0.0), free[k]) + s
            ends.append(ready[name])
        d = row["decisions"][i]
        if "figures" in d:
            out.append((d["stretch"], max(ends) - i * gap))
    return out, max(free) - len(row["decisions"]) * gap


def spread(x):
    return f"{np.median(x):.1f} (9 in 10 under {np.percentile(x, 90):.1f}, most {np.max(x):.1f})"


def native(rows, folders):
    """The figures against native runs of the same hands, and two native runs against each other."""
    runs = []
    for f in folders:
        files = {p.name: json.loads(p.read_text("utf-8")) for p in Path(f).glob("hand-*.json")}
        runs.append({v["id"]: v["decisions"] for v in files.values()})
    pairs = [("the WebAssembly build", {r["id"]: r["decisions"] for r in rows}, runs[0])]
    if len(runs) > 1:
        pairs.append(("a second native run", runs[1], runs[0]))
    for name, a, b in pairs:
        both = sorted(set(a) & set(b))
        gaps, alone = [[], [], [], []], 0
        for h in both:
            assert len(a[h]) == len(b[h]), f"hand {h} has other decisions"
            for x, y in zip(a[h], b[h], strict=True):
                assert x["actions"] == y["actions"] and ("win_legal" in x) == ("win_legal" in y)
                if "figures" in x and "figures" in y:
                    s = 0 if x["stretch"] is None else x["stretch"] + 1
                    gaps[s].append(np.subtract(x["figures"], y["figures"]))
                alone += ("figures" in x) != ("figures" in y)
        text = []
        for part, g in zip(("early", *NAMES), gaps, strict=True):
            if not g:
                text.append(f"{part} no decision")
                continue
            level = np.array([x.mean() for x in g])
            rms = np.sqrt(np.mean(np.concatenate(g) ** 2))
            text.append(f"{part} {rms:.3f} (level {level.mean():+.2f}, {len(g)} decisions)")
        if alone:
            text.append(f"{alone} decisions have figures in one run only")
        print(f"  {name}, {len(both)} hands, rms difference in points: " + "; ".join(text))


def main():
    options = [a for a in sys.argv[1:] if a.startswith("native=")]
    files = [a for a in sys.argv[1:] if a not in options]
    rows = [json.loads(x) for f in files for x in Path(f).read_text("utf-8").splitlines()]
    assert len({r["id"] for r in rows}) == len(rows), "a hand stands twice"
    (form,) = {r["stretches"] for r in rows}  # one form at a time
    n, t, rest = table(rows)
    total = t.sum(1) + rest
    f = np.array([load_factor([r]) for r in rows])
    share = np.concatenate([[u[1] for u in r["units"]] for r in rows])
    print(
        f"{form}: {len(rows)} hands; "
        f"load factor {np.median(f):.2f} (from {f.min():.2f} to {f.max():.2f}); "
        f"the processor's share of a unit check {np.median(share):.2f}; "
        f"Node time {sum(p['s'] for r in rows for p in r['passes']) / 3600:.2f} hours"
    )
    rng = np.random.default_rng(106)
    draws = [rng.integers(0, len(rows), len(rows)) for _ in range(2000)]
    print("\nphone thread-seconds by stretch: start + a decision; the long hand's")
    fits = lines(n, t)
    for s, (a, b) in enumerate(fits):
        has = n[:, s] > 0
        off = t[has, s] - (a + b * n[has, s])
        long = a + b * LONG[s]
        mine = [p for r in rows for p in r["passes"] if p["stretch"] == s]
        read = sum(x[2] for p in mine for x in p["steps"]) / sum(p["s"] for p in mine)
        print(
            f"  {NAMES[s]:18s} {has.sum():3d} hands, {n[:, s].sum():.0f} decisions: {a:5.1f} + "
            f"{b:4.1f}; {long:5.1f}"
            + (f" ({long / COUNT[s]:.2f} of the count's {COUNT[s]})" if form == COUNTED else "")
            + f"; the guessed deals and their play-outs take {read:.0%}; "
            f"a hand off its line by {off.std():.1f}"
        )
    print(f"  the early decisions and the joining {rest.mean():.2f}")
    boot = [long_hand(n[d], t[d], rest[d]) for d in draws]
    x = long_hand(n, t, rest)
    lo, hi = np.percentile(boot, [5, 95])
    print(
        f"\nTHE LONG HAND: {x:.1f} phone thread-seconds ({lo:.1f} to {hi:.1f}); the mark is at "
        f"most {SPARE:.0f}: {'MET' if x <= SPARE else 'MISSED'}"
    )
    for how, text in (
        ("run", "one load factor for the whole run"),
        ("processor", "processor time in place of the clock"),
        ("plain", "no load factor"),
    ):
        print(f"  with {text}: {long_hand(*table(rows, how)):.1f}")
    mean = [total[d].mean() for d in draws]
    print(
        f"the mean dealt hand: {total.mean():.1f} ({np.percentile(mean, 5):.1f} to "
        f"{np.percentile(mean, 95):.1f}); a hand's median {np.median(total):.1f}, "
        f"most {total.max():.1f}"
    )
    own = np.array([len(r["decisions"]) for r in rows]) * SPARE / DECISIONS
    past = total > own
    print(
        f"past {SPARE:.0f}: {(total > SPARE).sum()} hands; past a spare time of "
        f"{SPARE / DECISIONS:.1f} a decision: {past.sum()} hands"
        + (f", by {spread((total - own)[past] / THREADS)} s of six threads" if past.any() else "")
    )
    waited = [waits(r) for r in rows]
    print("\nthe wait for a decision's figures, in phone seconds with six threads:")
    for s in range(3):
        print(f"  {NAMES[s]:18s} {spread([w for out, _ in waited for at, w in out if at == s])}")
    print(f"  the last figures after the hand's end: {spread([max(0.0, e) for _, e in waited])}")
    memory = np.array([r["memory"] for r in rows]) / 2**20
    print(f"a worker's memory: {np.median(memory):.0f} MB (median), most {memory.max():.0f} MB")
    failed = sum("error" in d for r in rows for d in r["decisions"])
    print(f"decisions without a figure: {failed}")
    if options:
        print("\nthe figures:")
        native(rows, options[0].split("=", 1)[1].split(","))


if __name__ == "__main__":
    main()
