"""Scores review versions against the answer key that reads no real hidden tile (`evkey cmd=run`).

Study: docs/study-results/2026-12-15-answer-key.md.

A key file (`pos-00012.json`) holds two halves made from separate draws of the hidden tiles; a
half's `points` are every legal move's result on each of its layouts. A review version is a rows
file: one JSON line a position, `{"id": 12, "moves": [{"move": 31, "ev": -3.2}, ...]}` (the shape
`evreview` writes).

    share = 1 - sum((A - X)(B - X)) / sum(A B)

over every legal move but the network's first choice, all figures taken as gaps to that first
choice. A and B are the means of the key's two halves, X is the review's figure. Because A and B
share only the public facts, the key's own noise drops out of both sums.

The key is not made on every position. A few positions carry most of the sums, so each stage
(0-23, 24-47, 48+ discards) has a heavy list on which the key is made whole, and a sample of the
others. The parts file (`experiments/evkey_parts_bench.json`, `..._fresh.json`) states both lists.
The sums of a part are scaled by N / n: N positions in the part, n of them with a key file. A
stage with no key file in one of its parts is left out, and "every move" is printed only when all
three stages are there.

Ranges are 90 % ranges from redrawing positions inside each part. `base=<name>` adds each other
version's share less that version's, with the same redraws (paired).

    python experiments/evkey_score.py key=<dir>[,<dir>] parts=experiments/evkey_parts_bench.json \
        rows=today:<rows.jsonl>,head:<rows.jsonl> [base=today] [boot=2000] [seed=7]

Only positions that every named rows file covers are counted, so the versions are compared on the
same positions.
"""

import glob
import json
import sys

import numpy as np

STAGES = ("early", "mid", "late")


def load_key(dirs):
    """Key files of the folders, first folder first: gaps of both halves to the first choice."""
    truth = {}
    for d in dirs:
        for path in sorted(glob.glob(d.rstrip("/\\") + "/pos-*.json")):
            with open(path, encoding="utf-8-sig") as f:
                v = json.load(f)
            halves = v.get("halves") or []
            if (
                int(v["id"]) in truth
                or len(halves) < 2
                or v.get("win_legal")
                or len(v["legal"]) < 2
            ):
                continue
            logp = np.array(v["model_logp"], float)
            top = int(np.argsort(-logp, kind="stable")[0])
            a, b = (np.array(h["points"], float).mean(0) for h in halves[:2])
            keep = np.arange(len(logp)) != top
            truth[int(v["id"])] = {
                "legal": [int(m) for m in v["legal"]],
                "top": top,
                "keep": keep,
                "a": (a - a[top])[keep],
                "b": (b - b[top])[keep],
            }
    return truth


def load_rows(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[int(r["id"])] = {int(m["move"]): float(m["ev"]) for m in r["moves"]}
    return rows


def terms(t, row):
    """(sum (A - X)(B - X), sum A B) of one position, or None when the row lacks a legal move."""
    if row is None or any(m not in row for m in t["legal"]):
        return None
    x = np.array([row[m] for m in t["legal"]], float)
    x = (x - x[t["top"]])[t["keep"]]
    return float((t["a"] - x) @ (t["b"] - x)), float(t["a"] @ t["b"])


def build(truth, parts, rows):
    """Per stage a list of parts: (weight N / n, array [positions, versions, 2])."""
    names = list(rows)
    out, notes = {}, []
    for stage in STAGES:
        spec = parts["stages"][stage]
        covered = [i for i in spec["ids"] if all(i in rows[n] for n in names)]
        heavy = set(spec["take_all"])
        groups = (
            ("heavy", [i for i in covered if i in heavy]),
            ("rest", [i for i in covered if i not in heavy]),
        )
        made = []
        for label, ids in groups:
            got = []
            for i in ids:
                t = truth.get(i)
                if t is None:
                    continue
                per = [terms(t, rows[n][i]) for n in names]
                if all(p is not None for p in per):
                    got.append(per)
            notes.append(f"{stage} {label}: {len(got)} of {len(ids)}")
            if ids and not got:
                made = None
                break
            if got:
                made.append((len(ids) / len(got), np.array(got, float)))
        if made:
            out[stage] = made
    return out, notes


def sums(stage_parts, picks=None):
    """Pooled [versions, 2] sums; with `picks`, one array of redrawn row numbers a part."""
    tot = 0.0
    for k, (w, arr) in enumerate(stage_parts):
        tot = tot + w * (arr.sum(0) if picks is None else arr[picks[k]].sum(1))
    return tot


def share(s):
    return 1.0 - s[..., 0] / s[..., 1]


def main(argv):
    args = dict(a.split("=", 1) for a in argv if "=" in a)
    if not {"key", "parts", "rows"} <= set(args):
        print(__doc__)
        return 2
    boot, seed = int(args.get("boot", 2000)), int(args.get("seed", 7))
    truth = load_key(args["key"].split(","))
    with open(args["parts"], encoding="utf-8") as f:
        parts = json.load(f)
    rows = {}
    for spec in args["rows"].split(","):
        name, path = spec.split(":", 1)
        rows[name] = load_rows(path)
    names = list(rows)
    base = args.get("base")
    if base is not None and base not in rows:
        print(f"base={base} is not one of the rows: {names}")
        return 2
    data, notes = build(truth, parts, rows)
    print(
        f"set {parts.get('set', '?')}: {len(truth)} key files; positions with a key file by part: "
        + "; ".join(notes)
    )
    rng = np.random.default_rng(seed)
    picks = {
        s: [rng.integers(0, len(arr), (boot, len(arr))) for _, arr in ps] for s, ps in data.items()
    }
    scopes = [(s, [s]) for s in STAGES if s in data]
    if all(s in data for s in STAGES):
        scopes.append(("every move", list(STAGES)))
    else:
        print("every move: not printed, a stage has no key file in one of its parts")
    for label, stages in scopes:
        tot = sum(sums(data[s]) for s in stages)
        totb = sum(sums(data[s], picks[s]) for s in stages)
        print(f"{label}: the key's second moment {tot[0, 1]:.0f}")
        for j, n in enumerate(names):
            b = share(totb[:, j])
            lo, hi = np.percentile(b, 5), np.percentile(b, 95)
            line = f"   {n:<24} {share(tot[j]):+.3f} [{lo:+.3f}, {hi:+.3f}]"
            if base is not None and n != base:
                k = names.index(base)
                d = b - share(totb[:, k])
                gap = share(tot[j]) - share(tot[k])
                lo, hi = np.percentile(d, 5), np.percentile(d, 95)
                line += f"   less {base}: {gap:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
