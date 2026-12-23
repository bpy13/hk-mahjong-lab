"""Tables of one match of `experiments/evmove_play.py`, read from its round files (study
`docs/study-results/2026-12-23-move-ev.md`, "The match test").

    python evmove_tables.py <match folder> <tag> [--base first] [--pairs ev:ev>2 ...] [--stages]
        [--across <other tag> search:search ...]

The ways are read from the rounds' own note (`rounds-<tag>/meta.json`); a summary
(`match-<tag>.json`) that names other ways is refused, and round files beyond the deals the
summary covers are left out. Printed:

* every way: the tested seat's points a hand with its standard error, how often it won, gave
  another seat its winning tile or saw nobody win, and how many decisions were not the
  network's first choice, with the lead the model stated for them, by stage as well;
* every way less the base way on the same deals: the mean with a 90 % range (1.645 standard
  errors), and what one changed decision brings;
* the pairing check: a deal in which a way changed no decision must end as the base way's
  game (only with the base way `first`);
* `--pairs a:b`: the way `a` less the way `b`, the same way;
* where the points come from (wins, deal-ins, other losses) and the two halves of the deals;
* `--stages`: for every way that departs from the first choice, the regression without a
  constant of a deal's result less the first choice's on the number of decisions the way
  changed in each stage (early, middle, late), and on the sum of the leads it stated there,
  with 90 % ranges from redraws of the deals. A deal with no change is exactly zero, hence no
  constant. It describes and does not test: a later change follows the earlier ones. A stage
  in which the way never departs prints as "-";
* `--across <tag> a:b`: the way `a` of this match less the way `b` of the match `<tag>` in
  the same folder, on the deals both matches hold (two matches made to share their deals).
  The other seats must play alike in both, and a shared deal must have the same tested seat.

The round files hold results only: no hidden tile is read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("seed", "seat", "points", "won", "dealt", "drawn", "asked", "differ", "lead")
STAGES = ("early", "middle", "late")
#: Standard errors either side of a mean for a 90 % range.
Z90 = 1.645


def load(folder: Path, tag: str) -> tuple[list[str], str, dict[str, np.ndarray], str]:
    """The ways, the other seats' play, the rounds' arrays (a row a deal) and a remark."""
    rounds = folder / f"rounds-{tag}"
    meta = json.loads((rounds / "meta.json").read_text(encoding="utf-8"))
    files = sorted(rounds.glob("round-*.npz"))
    remark = ""
    summary = folder / f"match-{tag}.json"
    if summary.exists():
        rec = json.loads(summary.read_text(encoding="utf-8"))
        if rec["args"]["ways"] != meta["ways"] or rec["args"]["others"] != meta["others"]:
            raise SystemExit(f"{summary} is the summary of another match than {rounds}")
        keep = -(-int(rec["deals"]) // int(meta["round"]))
        if keep < len(files):
            remark = f"{len(files)} round files, the summary covers {keep}: only those are read"
            files = files[:keep]
    else:
        remark = "no summary file: every round file so far is read"
    parts: dict[str, list[np.ndarray]] = {k: [] for k in KEYS}
    for f in files:
        with np.load(f) as z:
            for k in KEYS:
                parts[k].append(z[k])
    d = {k: np.concatenate(v) for k, v in parts.items()}
    if len(set(d["seed"].tolist())) != len(d["seed"]):
        raise SystemExit(f"{rounds} holds a deal twice")
    return meta["ways"].split(","), meta["others"], d, remark


def pair(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float, float]:
    """`a` less `b` on the same deals: mean, the 90 % range's two ends, the standard error
    and the share of deals that end the same."""
    diff = a.astype(float) - b.astype(float)
    m = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    return m, m - Z90 * se, m + Z90 * se, se, float((diff == 0).mean())


def unchanged(d: dict[str, np.ndarray], k: int, b: int) -> tuple[int, int]:
    """Deals in which the way `k` changed no decision, and how many of them end otherwise
    than the base way `b`'s game (none, when the base way is the first choice)."""
    none = d["differ"][:, k].sum(axis=1) == 0
    return int(none.sum()), int((d["points"][none, k] != d["points"][none, b]).sum())


def by_stage(
    y: np.ndarray, x: np.ndarray, draws: int, rng: np.random.Generator
) -> list[tuple[float, float, float] | None]:
    """The regression without a constant of `y` (a deal) on the three columns of `x`: for
    each stage the coefficient and its 90 % range from `draws` redraws of the deals, or None
    for a stage whose column is all zero."""
    live = [s for s in range(x.shape[1]) if np.any(x[:, s] != 0)]
    out: list[tuple[float, float, float] | None] = [None] * x.shape[1]
    if not live:
        return out
    xs = x[:, live].astype(float)
    beta = np.linalg.lstsq(xs, y, rcond=None)[0]
    boots = np.empty((draws, len(live)))
    n = len(y)
    for i in range(draws):
        idx = rng.integers(0, n, n)
        boots[i] = np.linalg.lstsq(xs[idx], y[idx], rcond=None)[0]
    lo, hi = np.percentile(boots, [5, 95], axis=0)
    for j, s in enumerate(live):
        out[s] = (float(beta[j]), float(lo[j]), float(hi[j]))
    return out


def across(
    d: dict[str, np.ndarray], k: int, e: dict[str, np.ndarray], j: int
) -> tuple[int, tuple[float, float, float, float, float]]:
    """The way `k` of one match less the way `j` of another on the deals both hold (the same
    seed): how many those are, and `pair` of them. A shared deal must have the same tested
    seat in both matches."""
    _, at, bt = np.intersect1d(d["seed"], e["seed"], return_indices=True)
    if len(at) < 2:
        raise SystemExit("the two matches share fewer than two deals")
    if not np.array_equal(d["seat"][at], e["seat"][bt]):
        raise SystemExit("a shared deal has another tested seat in the other match")
    return len(at), pair(d["points"][at, k], e["points"][bt, j])


def across_lines(
    tag: str,
    names: list[str],
    d: dict[str, np.ndarray],
    other: str,
    other_names: list[str],
    e: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
) -> list[str]:
    """The lines of `--across`: each pair (a way of the match `tag`, a way of the match
    `other`) on the deals both hold."""
    out = [
        "across two matches, on the deals both hold: points a hand (90 % range), se | "
        "deals that end the same"
    ]
    for one, two in pairs:
        n, (m, lo, hi, se, same) = across(d, names.index(one), e, other_names.index(two))
        out.append(
            f"{tag} {one} less {other} {two}, {n} deals: {_ranged(m, lo, hi)}, se {se:.2f} | "
            f"{100 * same:5.1f} %"
        )
    return out


def _ranged(m: float, lo: float, hi: float) -> str:
    return f"{m:+.2f} ({lo:+.2f} to {hi:+.2f})"


def report(
    names: list[str],
    others: str,
    d: dict[str, np.ndarray],
    base: str,
    pairs: list[tuple[str, str]],
    stages: bool,
    draws: int = 300,
) -> str:
    """The tables as text."""
    n = len(d["seed"])
    b = names.index(base)
    pts = d["points"].astype(float)
    out = [
        f"others {others}, {n} deals, seeds {int(d['seed'].min())} to {int(d['seed'].max())}",
        "",
        "way | points a hand (se) | won | dealt in | nobody won | not first | changed a hand "
        "| stated lead a change",
    ]
    for k, name in enumerate(names):
        p = pts[:, k]
        asked, differ, lead = (float(d[x][:, k].sum()) for x in ("asked", "differ", "lead"))
        out.append(
            f"{name:<12} {p.mean():+6.2f} ({p.std(ddof=1) / np.sqrt(n):.2f}) | "
            f"{100 * d['won'][:, k].mean():5.1f} % | {100 * d['dealt'][:, k].mean():5.1f} % | "
            f"{100 * d['drawn'][:, k].mean():5.1f} % | {100 * differ / max(asked, 1):5.1f} % | "
            f"{differ / n:5.2f} | {lead / differ if differ else 0:5.2f}"
        )
    out += ["", "by stage (early / middle / late): share not first ; stated lead a change"]
    for k, name in enumerate(names):
        a, f, le = (d[x][:, k].sum(axis=0) for x in ("asked", "differ", "lead"))
        out.append(
            f"{name:<12} "
            + " / ".join(f"{100 * f[s] / a[s]:.1f} %" if a[s] else "-" for s in range(3))
            + " ; "
            + " / ".join(f"{le[s] / f[s]:.2f}" if f[s] else "-" for s in range(3))
        )
    out += [
        "",
        f"less {base}: points a hand (90 % range), se | deals that end the same | "
        "a changed decision brings",
    ]
    for k, name in enumerate(names):
        if k == b:
            continue
        m, lo, hi, se, same = pair(pts[:, k], pts[:, b])
        changed = float(d["differ"][:, k].sum()) / n
        out.append(
            f"{name:<12} {_ranged(m, lo, hi)}, se {se:.2f} | {100 * same:5.1f} % | "
            f"{m / changed if changed else 0:+.2f}"
        )
        if base == "first":
            none, bad = unchanged(d, k, b)
            out.append(
                f"{'':<12} check: {none} deals with no changed decision, {bad} of them end "
                "otherwise than the first choice's game"
            )
    if pairs:
        out += ["", "more pairs: points a hand (90 % range), se | deals that end the same"]
    for one, two in pairs:
        m, lo, hi, se, same = pair(pts[:, names.index(one)], pts[:, names.index(two)])
        out.append(f"{one} less {two}: {_ranged(m, lo, hi)}, se {se:.2f} | {100 * same:5.1f} %")
    out += [
        "",
        "where the points come from: share and mean when won | when dealt in | otherwise ; "
        "the three parts of the mean a hand",
    ]
    for k, name in enumerate(names):
        p, won, dealt = pts[:, k], d["won"][:, k].astype(bool), d["dealt"][:, k].astype(bool)
        cells, parts = [], []
        for mask in (won, dealt, ~won & ~dealt):
            mean = p[mask].mean() if mask.any() else 0.0
            cells.append(f"{100 * mask.mean():5.1f} % at {mean:+6.1f}")
            parts.append(f"{p[mask].sum() / n:+.2f}")
        out.append(f"{name:<12} " + " | ".join(cells) + " ; " + ", ".join(parts))
    out += ["", f"the two halves of the deals (even / odd seeds), less {base}"]
    even = d["seed"] % 2 == 0
    for k, name in enumerate(names):
        if k != b:
            diff = pts[:, k] - pts[:, b]
            out.append(f"{name:<12} {diff[even].mean():+.2f} / {diff[~even].mean():+.2f}")
    if stages:
        first = names.index("first")
        rng = np.random.default_rng(1)
        out += ["", "by stage, less first (early / middle / late; 90 % ranges from redraws)"]
        for k, name in enumerate(names):
            if k == first or name == "sample":
                continue
            y = pts[:, k] - pts[:, first]
            for label, key in (
                ("a changed decision brings", "differ"),
                ("share of the stated lead that comes true", "lead"),
            ):
                cells = [
                    "-" if c is None else _ranged(*c)
                    for c in by_stage(y, d[key][:, k].astype(float), draws, rng)
                ]
                if any(c != "-" for c in cells):
                    out.append(f"{name:<12} {label}: " + " / ".join(cells))
            tot = d["differ"][:, k].sum(axis=0)
            out.append(f"{'':<12} changed decisions: {tot[0]} / {tot[1]} / {tot[2]}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path, help="the match's folder (--out of evmove_play.py)")
    ap.add_argument("tag")
    ap.add_argument("--base", default="first")
    ap.add_argument("--pairs", nargs="*", default=[], help="more pairs, as `ev:ev>2`")
    ap.add_argument("--stages", action="store_true")
    ap.add_argument(
        "--across", nargs="+", default=[], help="another tag of the folder, then pairs `a:b`"
    )
    args = ap.parse_args()
    names, others, d, remark = load(args.folder, args.tag)
    if remark:
        print(f"NOTE: {remark}")
    pairs = [(one, two) for one, _, two in (p.partition(":") for p in args.pairs)]
    print(report(names, others, d, args.base, pairs, args.stages))
    if args.across:
        other, *specs = args.across
        other_names, other_seats, e, remark = load(args.folder, other)
        if other_seats != others:
            raise SystemExit(
                f"the other seats play {other_seats} in the match {other} and {others} in "
                f"{args.tag}"
            )
        if remark:
            print(f"NOTE ({other}): {remark}")
        both = [(one, two) for one, _, two in (p.partition(":") for p in specs)]
        print("")
        print("\n".join(across_lines(args.tag, names, d, other, other_names, e, both)))


if __name__ == "__main__":
    main()
