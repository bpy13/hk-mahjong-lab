"""The share over every legal move of two reviews on several position sets pooled (plan
2026-11-16 Task 57): 1 - sum(num) / sum(den) of the study scorer's plain statistic over the
positions of every set together, each review against the same benchmark truth, and the paired
difference with a 90 % range from resampling positions within each set.

The scorer is the Dou Dizhu repo's scripts/analysis/ev-gap/review_measure.py (it scores one set
at a time; position ids repeat across sets, so the sets cannot share one run of it).

    python -s experiments/review_pooled_share.py <ev-gap dir> <score dir> \
        "<set name>=<positions dir>[,<positions dir>]=<old rows>=<new rows>" [...]

Prints each set's and the pooled share of `old` and `new` and new - old.
"""
import sys

import numpy as np


def plain_rows(rm, positions, name):
    """Per position the plain statistic's numerator and denominator over every move but the
    highest-prior one (as review_measure.build), and the positions' indices."""
    num, den, idx = [], [], []
    for i, pos in enumerate(positions):
        x = pos["methods"].get(name)
        if x is None:
            continue
        a, b, *_ = rm.truth_of(pos, name)
        top = np.argsort(-pos["prior"], kind="stable")[0]
        m = np.arange(len(x)) != top
        A, B, X = a - a[top], b - b[top], x - x[top]
        num.append(np.sum(((A - X) * (B - X))[m]))
        den.append(np.sum((A * B)[m]))
        idx.append(i)
    return np.array(num), np.array(den), np.array(idx)


def main():
    ev_gap, score_dir, *sets = sys.argv[1:]
    sys.path.insert(0, ev_gap)
    import review_measure as rm

    rng = np.random.default_rng(57)
    rows = {}  # set -> {method: (num, den)}
    for spec in sets:
        name, dirs, old, new = spec.split("=")
        notes = []
        P = rm.load_mahjong(score_dir, dirs.split(","), notes)
        rm.add_extra(P, [("old", old), ("new", new)], notes)
        rows[name] = {}
        for m in ("old", "new"):
            rows[name][m] = plain_rows(rm, P, m)
        assert np.array_equal(rows[name]["old"][2], rows[name]["new"][2]), "the same positions"

    def share(num, den):
        return 1 - num.sum() / den.sum()

    def report(label, parts):
        num = {m: np.concatenate([p[m][0] for p in parts]) for m in ("old", "new")}
        den = {m: np.concatenate([p[m][1] for p in parts]) for m in ("old", "new")}
        s = {m: share(num[m], den[m]) for m in ("old", "new")}
        boots = []
        sizes = [len(p["old"][0]) for p in parts]
        for _ in range(2000):
            # Resample positions within each set, the same picks for both reviews.
            picks = np.concatenate(
                [off + rng.integers(0, n, n) for off, n in zip(np.cumsum([0] + sizes[:-1]), sizes)]
            )
            boots.append(
                share(num["new"][picks], den["new"][picks])
                - share(num["old"][picks], den["old"][picks])
            )
        lo, hi = np.quantile(boots, [0.05, 0.95])
        print(
            f"{label:<12} {len(num['old']):>5} positions  old {s['old']:.3f}  new {s['new']:.3f}"
            f"  new - old {s['new'] - s['old']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        )

    for name, r in rows.items():
        report(name, [r])
    report("pooled", list(rows.values()))


if __name__ == "__main__":
    main()
