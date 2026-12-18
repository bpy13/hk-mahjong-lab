"""A stated margin for a phone EV figure, and the answer key against itself.

Study: docs/study-results/2026-12-15-answer-key.md, section 15.

The key against itself. A key file has two halves made by separate runs of the sampler, so the
halves' disagreement is the key's own noise, the likeness between the layouts of one run included.
With a and b the two halves' figures of a move:

    the key's own noise            the root of the mean of (a - b)^2 / 4
    an exact figure                misses the key's middle by (a - b) / 2
    the key's own method again     one more run the size of a half misses the key's middle by
                                   about (a - b) x sqrt(3) / 2

The last two say what the pass mark's counts can reach on this key: no reading lands within 5
points of the key's middle more often than an exact figure would. A reading with no bias and
the phone's own sampling error misses the key's middle by (a - b) / 2 plus a normal error of
that size: its share within 5 stands beside the phone's. Also printed: the variance of
a half's figure by that disagreement, (a - b)^2 / 2, over the variance its layouts would give
if they were unlike (their spread over their number). Above 1, the layouts of one run are
alike. The same for a move's gap to the network's first choice, which the scores use.

The margin. A phone figure X is the mean of its layouts' readings and SE the standard error of
that mean. The stated range of a figure is

    X +- z x sqrt((c x SE)^2 + tau^2)        z = 1.645 for "9 times in 10"

with one pair (tau, c) a stage. The pair is fitted on the tuning half only: for each tau of a grid
the c whose range holds the key's middle 9 times in 10 there, and of those pairs the one with the
lowest interval score (the range's width plus 20 times what the key's figure lies outside it).
The held-out half then shows how often the key's middle lies inside the stated range.

The phone figure is the fixed design's of section 15: the stage's reading on blocks of `base`
layouts, and before the 48th discard the planned-next-discard pass (gain read at 8 discards, the
first plan tile, 32 layouts, guard 2.5, chosen and valued on the same layouts).

    python experiments/evclose_margin.py key=<key dir>[,<dir>] plan=<plan grid dir>[,<dir>]
        early=<grid dir> middle=<grid dir> late=<grid dir> [split=experiments/evclose_split.json]
        [parts=experiments/evkey_parts_bench.json] [mix=own|once] [kind=all|hard|sampled]
        [ids=<picked ids.json>] [numbers=early:4.0:1.38,middle:2.0:1.99,late:1.0:2.34]
        [base=128] [blocks=2] [boot=2000] [out=<file>]

mix=own (the default) counts a position by how many of the benchmark's positions it stands for:
the key holds every hard position and a sample of the others (`evkey_parts_bench.json`); mix=once
counts every position once. kind=hard or kind=sampled keeps only those positions. Without ids=
the positions are the split's, and with kind=all the numbers are fitted on its tuning half and
rounded to two places (numbers= replaces the fit). With ids= (a file with `picked: {early, mid,
late}`, positions used for nothing before) or with one kind alone, nothing is fitted: the
numbers are the ones given, or the ones this study fitted (`NUMBERS`).

Reads no real hidden tile: only `moves`, `depths` and `sources.belief.{net,plan,cost}` of a grid,
and `legal`, `model_logp` and `halves[].points` of a key file.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

STAGES = ("early", "middle", "late")
NAMES = {"early": "before the 24th", "middle": "24th to 47th", "late": "from the 48th"}
PART_NAMES = {"early": "early", "middle": "mid", "late": "late"}  # as the parts file names them
Z = {50: 0.6745, 80: 1.2816, 90: 1.6449, 95: 1.9600}
# (tau, c) a stage, fitted on the tuning half against the plan key at guard 2.0, own mix.
NUMBERS = {"early": (4.0, 1.38), "middle": (2.0, 1.99), "late": (1.0, 2.34)}
PASS_GAIN, PASS_TOP, PASS_LAYOUTS, PASS_GUARD, PASS_MODE = "d8", 1, 32, 2.5, "same"
TAUS = tuple(0.5 * k for k in range(17))
KEY_COLS = ("unlike", "gap_d2", "gap_unlike")
PHONE_COLS = ("d", "se", "w", "sq", "gap5", "half")
Rec = dict[str, Any]


def _sibling(name: str) -> Any:
    """Another script of this folder (the folder is no package)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


pp = _sibling("evclose_plan_pass")


def wquantile(v: np.ndarray, w: np.ndarray, q: float) -> float:
    """The value at or under which the share q of the weight lies."""
    order = np.argsort(v)
    share = np.cumsum(w[order]) / w.sum()
    return float(v[order][min(int(np.searchsorted(share, q)), len(v) - 1)])


def mix_weights(heavy: np.ndarray, n_heavy: int, n_rest: int) -> np.ndarray:
    """What each position counts in the benchmark's own mix: the hard ones here share the
    benchmark's `n_heavy` hard positions, the sampled ones its `n_rest` others."""
    heavy = np.asarray(heavy, dtype=bool)
    here_heavy, here_rest = int(heavy.sum()), int((~heavy).sum())
    return np.where(heavy, n_heavy / max(here_heavy, 1), n_rest / max(here_rest, 1))


def key_itself(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> Rec:
    """The key against itself over moves: a and b are the halves' figures, w a move's weight."""
    d = np.abs(a - b)
    exact, again = d / 2, d * np.sqrt(0.75)
    mean_sq = float((w * d**2).sum() / w.sum())
    return {
        "noise": float(np.sqrt(mean_sq / 4)),
        "exact_in5": float(100 * (w * (exact <= 5)).sum() / w.sum()),
        "again_in5": float(100 * (w * (again <= 5)).sum() / w.sum()),
        "again_miss": float(np.sqrt(mean_sq / 2)),
        "exact_q": [wquantile(exact, w, q) for q in (0.5, 0.9)],
        "again_q": [wquantile(again, w, q) for q in (0.5, 0.9)],
    }


def unbiased_in5(half: np.ndarray, se: np.ndarray, w: np.ndarray, within: float = 5.0) -> float:
    """The share of figures within `within` of the key's middle for a reading with no bias and
    the sampling error se: its miss is an exact figure's (`half`, half the halves' difference)
    plus a normal error."""
    cdf = np.vectorize(lambda t: 0.5 * (1.0 + math.erf(t / math.sqrt(2.0))))
    e, s = np.abs(half), np.maximum(se, 1e-9)
    inside = cdf((within - e) / s) - cdf((-within - e) / s)
    return float(100 * (w * inside).sum() / w.sum())


def run_likeness(d2: np.ndarray, unlike: np.ndarray, w: np.ndarray) -> float:
    """The variance of a half's figure by the halves' disagreement (d2 = (a - b)^2, halved)
    over the variance `unlike` that the half's layouts would give if they were unlike."""
    below = float((w * unlike).sum())
    return float((w * d2).sum() / 2 / below) if below > 0 else float("nan")


Blocks = list[tuple[np.ndarray, np.ndarray]]


def figures(x: np.ndarray, add: np.ndarray, base: int, blocks: int) -> Blocks:
    """For each block of `base` layouts: a move's figure and the standard error of its mean."""
    out: Blocks = []
    for k in range(max(1, len(x) // base))[:blocks]:
        xb = x[k * base : (k + 1) * base]
        out.append((xb.mean(0) + add, xb.std(0, ddof=1) / np.sqrt(len(xb))))
    return out


def half_width(se: np.ndarray, tau: float, c: float, z: float) -> np.ndarray:
    """Half the stated range at level z."""
    return z * np.sqrt((c * se) ** 2 + tau**2)


def cover(d: np.ndarray, se: np.ndarray, w: np.ndarray, tau: float, c: float, z: float) -> float:
    """The weighted share of misses d that lie inside the stated range."""
    return float(np.average(np.abs(d) <= half_width(se, tau, c, z), weights=w))


def interval_score(d: np.ndarray, h: np.ndarray, w: np.ndarray, outside: float = 0.1) -> float:
    """The mean of a range's width plus 2 / `outside` times what the miss lies beyond it."""
    return float((w * (2 * h + 2 / outside * np.maximum(0.0, np.abs(d) - h))).sum() / w.sum())


def fit(d: np.ndarray, se: np.ndarray, w: np.ndarray, level: int = 90) -> tuple[float, float]:
    """(tau, c): for each tau the smallest c whose range covers the share `level` of the misses,
    and of those pairs the one with the lowest interval score."""
    best: tuple[float, float, float] | None = None
    for tau in TAUS:
        lo, hi = 0.0, 64.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if cover(d, se, w, tau, mid, Z[level]) < level / 100:
                lo = mid
            else:
                hi = mid
        score = interval_score(d, half_width(se, tau, hi, Z[level]), w, 1 - level / 100)
        if best is None or score < best[0]:
            best = (score, tau, hi)
    assert best is not None
    return best[1], best[2]


def key_layouts(key: Rec) -> Rec:
    """From a key file's layouts: the variance of one half's figure if its layouts were unlike
    (`unlike`), and for a move's gap to the network's first choice the halves' squared
    disagreement (`gap_d2`) and the same variance (`gap_unlike`)."""
    halves = [np.asarray(h["points"], dtype=float) for h in key["halves"][:2]]

    def spread(hs: list[np.ndarray]) -> np.ndarray:
        var = [h.var(0, ddof=1) / len(h) if len(h) > 1 else np.zeros(h.shape[1]) for h in hs]
        return np.asarray(np.mean(var, axis=0))

    moves = halves[0].shape[1]
    out: Rec = {"unlike": spread(halves), "gap_d2": np.zeros(moves), "gap_unlike": np.zeros(moves)}
    if "model_logp" in key:
        first = int(np.argmax(key["model_logp"]))
        gaps = [h - h[:, [first]] for h in halves]
        out["gap_d2"] = (gaps[0].mean(0) - gaps[1].mean(0)) ** 2
        out["gap_unlike"] = spread(gaps)
    return out


def load(
    plan_dirs: list[str],
    grid_dir: str,
    key_dirs: list[str],
    ids: list[int],
    stage: str,
    base: int,
    blocks: int,
) -> list[Rec]:
    """One record a position that has a stored reading and a key file: the halves' figures and
    each block's figures and standard errors, the planned-discard pass added before the 48th."""
    out: list[Rec] = []
    seen: set[int] = set()
    read = pp.READS[stage]
    for key_dir in key_dirs:
        todo = [i for i in ids if i not in seen]
        for r in pp.load(plan_dirs, grid_dir, key_dir, todo, read, base, blocks, [PASS_GAIN], True):
            i = r["id"]
            seen.add(i)
            grid = json.loads((Path(grid_dir) / f"grid-{i:05d}.json").read_text(encoding="utf-8"))
            x = np.asarray(grid["sources"]["belief"]["net"][read], dtype=float)
            add = np.zeros(x.shape[1])
            if stage != "late" and PASS_GAIN in r["plan"]:
                plan = r["plan"][PASS_GAIN][:, :, :PASS_TOP]
                layouts = min(PASS_LAYOUTS, len(plan))
                add, _ = pp.added(r["plain"][PASS_GAIN], plan, layouts, PASS_GUARD, PASS_MODE)
            rec = {"id": i, "a": r["a"], "b": r["b"]}
            rec["blocks"] = figures(x, np.asarray(add, dtype=float), base, blocks)
            key = json.loads((Path(key_dir) / f"pos-{i:05d}.json").read_text(encoding="utf-8-sig"))
            rec.update(key_layouts(key))
            out.append(rec)
    return sorted(out, key=lambda r: r["id"])


def flat(recs: list[Rec], w: np.ndarray) -> Rec:
    """Arrays over (position, block, move) for the phone, over (position, move) for the key."""
    cols: dict[str, list[np.ndarray]] = {k: [] for k in (*PHONE_COLS, "pos")}
    keys: dict[str, list[np.ndarray]] = {k: [] for k in ("a", "b", "kw", *KEY_COLS)}
    for p, (r, wt) in enumerate(zip(recs, w, strict=True)):
        a, b = r["a"], r["b"]
        mid = (a + b) / 2
        for x, se in r["blocks"]:
            cols["d"].append(x - mid)
            cols["se"].append(se)
            cols["w"].append(np.full(len(mid), wt / len(r["blocks"])))
            cols["pos"].append(np.full(len(mid), p))
            cols["sq"].append((x - a) * (x - b))
            cols["half"].append((a - b) / 2)
            cols["gap5"].append(np.abs((x - x.max()) - (mid - mid.max())) <= 5)
        keys["a"].append(a)
        keys["b"].append(b)
        keys["kw"].append(np.full(len(mid), float(wt)))
        for k in KEY_COLS:
            keys[k].append(np.asarray(r.get(k, np.zeros(len(mid))), dtype=float))
    out: Rec = {k: np.concatenate(v) for k, v in cols.items()}
    out.update({k: np.concatenate(v) for k, v in keys.items()}, n=len(recs))
    return out


def closeness(f: Rec) -> Rec:
    """The design's figures against the key: the counts of the pass mark and plain quantiles."""
    w, d = f["w"], np.abs(f["d"])
    tot = w.sum()
    return {
        "miss": pp.root(float((w * f["sq"]).sum() / tot)),
        "in5": float(100 * (w * (d <= 5)).sum() / tot),
        "gap5": float(100 * (w * f["gap5"]).sum() / tot),
        "offset": float((w * f["d"]).sum() / tot),
        "q": [wquantile(d, w, q) for q in (0.5, 0.9)],
        "unbiased": unbiased_in5(f["half"], f["se"], w),
    }


def covers(f: Rec, tau: float, c: float, boot: int, rng: np.random.Generator) -> Rec:
    """How often the key's middle lies inside the stated range, and how wide the range is."""
    d, se, w = f["d"], f["se"], f["w"]
    inside = w * (np.abs(d) <= half_width(se, tau, c, Z[90]))
    pos = f["pos"].astype(int)
    num = np.bincount(pos, weights=inside, minlength=f["n"])
    den = np.bincount(pos, weights=w, minlength=f["n"])
    idx = rng.integers(0, f["n"], size=(boot, f["n"]))
    drawn = 100 * num[idx].sum(1) / den[idx].sum(1) if boot else np.zeros(1)
    h = half_width(se, tau, c, Z[90])
    return {
        "cover": [100 * cover(d, se, w, tau, c, Z[q]) for q in (50, 80, 90, 95)],
        "range": (float(np.percentile(drawn, 5)), float(np.percentile(drawn, 95))),
        "width": [wquantile(h, w, q) for q in (0.25, 0.5, 0.75)],
    }


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    base, blocks = int(args.get("base", 128)), int(args.get("blocks", 2))
    boot, own = int(args.get("boot", 2000)), args.get("mix", "own") != "once"
    kind = args.get("kind", "all")
    here = Path(__file__)
    split = json.loads(
        Path(args.get("split", str(here.with_name("evclose_split.json")))).read_text(
            encoding="utf-8"
        )
    )
    bench = json.loads(
        Path(args.get("parts", str(here.with_name("evkey_parts_bench.json")))).read_text(
            encoding="utf-8"
        )
    )["stages"]
    numbers = dict(NUMBERS)
    for item in args.get("numbers", "").split(","):
        if item:
            stage, tau_text, c_text = item.split(":")
            numbers[stage] = (float(tau_text), float(c_text))
    fresh = "ids" in args
    if fresh:
        picked = json.loads(Path(args["ids"]).read_text(encoding="utf-8"))["picked"]
        ids = {st: {"new": sorted(picked[PART_NAMES[st]])} for st in STAGES}
    else:
        ids = {st: {p: sorted(split[p][st]) for p in ("tuning", "held_out")} for st in STAGES}
    data: dict[tuple[str, str], Rec] = {}
    counts: dict[tuple[str, str], str] = {}
    for st in STAGES:
        if st not in args:
            continue
        hard = set(bench[PART_NAMES[st]]["take_all"])
        n_rest = len(bench[PART_NAMES[st]]["ids"]) - len(hard)
        recs = {
            p: load(args["plan"].split(","), args[st], args["key"].split(","), i, st, base, blocks)
            for p, i in ids[st].items()
        }
        if not fresh:
            recs["all"] = sorted(recs["tuning"] + recs["held_out"], key=lambda r: r["id"])
        for p, every_kind in recs.items():
            rs = [r for r in every_kind if kind == "all" or (r["id"] in hard) == (kind == "hard")]
            if not rs:
                continue
            heavy = np.array([r["id"] in hard for r in rs])
            w = mix_weights(heavy, len(hard), n_rest) if own else np.ones(len(rs))
            data[st, p] = flat(rs, w)
            counts[st, p] = f"{int(heavy.sum())} + {int((~heavy).sum())}"
    parts = ["new"] if fresh else ["all", "held_out", "tuning"]
    mix = "the benchmark's own mix" if own else "every position once"
    which = {"all": "positions", "hard": "the hard positions only,"}.get(
        kind, "the sampled positions only,"
    )
    lines = [
        f"{which} counted in {mix}; a phone figure = {base} layouts, {blocks} block(s) averaged"
    ]
    lines += [
        "",
        "THE KEY AGAINST ITSELF (from its two halves)",
        "part     stage  positions | key's own noise | an exact figure: within 5, 9 in 10 within |"
        " the key's own method again on a half's layouts: within 5, typical miss, half within,"
        " 9 in 10 within | a half's variance by the halves over the variance of unlike layouts:"
        " the figure, the gap to the network's first choice",
    ]
    for p in parts:
        for st in STAGES:
            if (st, p) in data:
                f = data[st, p]
                k = key_itself(f["a"], f["b"], f["kw"])
                lines.append(
                    f"{p:<8} {st:<6} {f['n']:3d} | {k['noise']:5.2f} | {k['exact_in5']:5.1f} %,"
                    f" {k['exact_q'][1]:5.1f} | {k['again_in5']:5.1f} %, {k['again_miss']:5.2f},"
                    f" {k['again_q'][0]:5.1f}, {k['again_q'][1]:5.1f} |"
                    f" {run_likeness((f['a'] - f['b']) ** 2, f['unlike'], f['kw']):5.2f},"
                    f" {run_likeness(f['gap_d2'], f['gap_unlike'], f['kw']):5.2f}"
                )
    lines += [
        "",
        "THE FIXED PHONE DESIGN AGAINST THE KEY",
        "part     stage  positions (hard + sampled) | typical miss | figures within 5 | gap to the"
        " best move within 5 | offset | half within, 9 in 10 within | a reading with no bias and"
        " the same sampling error: figures within 5",
    ]
    for p in parts:
        every = [data[st, p] for st in STAGES if (st, p) in data]
        for st in STAGES:
            if (st, p) in data:
                f = data[st, p]
                s = closeness(f)
                lines.append(
                    f"{p:<8} {st:<6} {f['n']:3d} ({counts[st, p]}) | {s['miss']:5.2f} |"
                    f" {s['in5']:5.1f} % | {s['gap5']:5.1f} % | {s['offset']:+5.2f} |"
                    f" {s['q'][0]:5.1f}, {s['q'][1]:5.1f} | {s['unbiased']:5.1f} %"
                )
        if len(every) > 1:
            f = {k: np.concatenate([e[k] for e in every]) for k in PHONE_COLS}
            s = closeness(f)
            lines.append(
                f"{p:<8} every  {sum(e['n'] for e in every):3d} | {s['miss']:5.2f} |"
                f" {s['in5']:5.1f} % | {s['gap5']:5.1f} % | {s['offset']:+5.2f} |"
                f" {s['q'][0]:5.1f}, {s['q'][1]:5.1f} | {s['unbiased']:5.1f} %"
            )
    fitted = not fresh and "numbers" not in args and kind == "all"
    lines += [
        "",
        "THE STATED RANGE: figure +- z x sqrt((c x SE)^2 + tau^2); numbers "
        + ("fitted on the tuning half" if fitted else "as given, nothing fitted"),
        "stage  tau    c   | part: the key's middle inside the range at 50 / 80 / 90 / 95 (range of"
        " the 90 when positions are drawn again) | half-width at 90: quartile, median, quartile",
    ]
    for st in STAGES:
        if fitted and (st, "tuning") in data:
            f = data[st, "tuning"]
            tau, c = fit(f["d"], f["se"], f["w"])
            numbers[st] = (tau, round(c, 2))
        tau, c = numbers[st]
        for p in parts:
            if (st, p) in data and p != "all":
                s = covers(data[st, p], tau, c, boot, np.random.default_rng(7))
                cv, wd = s["cover"], s["width"]
                lines.append(
                    f"{st:<6} {tau:3.1f} {c:5.2f} | {p:<8} {cv[0]:5.1f} {cv[1]:5.1f} {cv[2]:5.1f}"
                    f" {cv[3]:5.1f} ({s['range'][0]:.1f} to {s['range'][1]:.1f}) |"
                    f" {wd[0]:5.1f} {wd[1]:5.1f} {wd[2]:5.1f}"
                )
    lines += [
        "",
        "THE SAMPLING ERROR ALONE (tau 0, c 1): the key's middle inside figure +- z x SE",
        "stage  | part: at 50 / 80 / 90 / 95",
    ]
    for st in STAGES:
        for p in parts:
            if (st, p) in data and p != "all":
                f = data[st, p]
                cv = [
                    100 * cover(f["d"], f["se"], f["w"], 0.0, 1.0, Z[q]) for q in (50, 80, 90, 95)
                ]
                lines.append(
                    f"{st:<6} | {p:<8} {cv[0]:5.1f} {cv[1]:5.1f} {cv[2]:5.1f} {cv[3]:5.1f}"
                )
    text = "\n".join(lines) + "\n"
    if "out" in args:
        Path(args["out"]).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
