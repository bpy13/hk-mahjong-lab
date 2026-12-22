"""Who should decide: the network's first choice, or the move with the highest EV figure.

Study: docs/study-results/2026-12-15-answer-key.md, section 16.

A decider names one move a position, and the answer key judges it. With a and b the two halves'
figures of each move, mid their mean and m0 the network's first choice (the largest `model_logp`
of the key file), a position gives:

    best     whether the decider names the move with the largest mid
    same     whether it names m0
    gain     mid[pick] - mid[m0], points a decision. The key's noise does not bias it: the
             pick is made without the key.
    under    points under the key's best move, between two figures: half a's best move scored
             by half b and the reverse (too low: the best move of a noisy half is not the best
             move), and the best of mid scored by mid (too high: it picks its own noise)

The deciders:

    the network's first choice
    the phone's EV       the fixed design of section 15 (the stage's reading on a block of
                         `base` layouts, and before the 48th discard the planned-next-discard
                         pass); its top move decides. One pick a block.
    with a margin        the same, but it leaves the first choice only when its top move leads
                         the first choice by z standard errors of that lead (paired over the
                         block's layouts). z is fitted on the tuning half only: the z of a grid
                         with the largest gain there. z= replaces the fit.
    reads=d4,d12,full    the same hand guesses with one reading in every stage and no pass
    figures=<name>=<rows.jsonl>:<field>[+<rows.jsonl>:<field>][;<name>=...]
                         a stored figure decides: lines {"id", "moves": [{"move", "<field>"}]}
                         (a review's stored rows); several files are several runs of one
                         version
    moves=<name>=<rows.jsonl>:<field>[;<name>=...]
                         a decider stored as the move it names: lines {"id", "<field>": move}

Also printed for each stage: one half of the key decides and the other half scores it (its gain
over the first choice, without bias), how often the halves name the same best move, and how
many legal moves a position has. kind=discard or kind=claim keeps the decisions of that kind
(a claim decision is one where passing is legal).

The 90 % range of a gain: the positions drawn again within their stage and their part of the
benchmark (hard, sampled), `boot` times.

    python experiments/evclose_pick.py key=<key dir>[,<dir>] plan=<plan grid dir>[,<dir>]
        early=<grid dir> middle=<grid dir> late=<grid dir> [split=experiments/evclose_split.json]
        [parts=experiments/evkey_parts_bench.json] [mix=own|once] [kind=all|discard|claim]
        [ids=<picked ids.json>] [z=1.0] [reads=d4,d12,full] [figures=...] [moves=...]
        [base=128] [blocks=2] [boot=2000] [out=<file>]

Without ids= the positions are the split's (its tuning half, its held-out half, and both). With
ids= (a file with `picked: {early, mid, late}`) nothing is fitted: z is the one given, or the
one this study fitted (`Z_RULE`).

Reads no real hidden tile: only `moves`, `depths` and `sources.belief.{net,plan,cost}` of a grid,
and `legal`, `model_logp` and `halves[].points` of a key file.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

STAGES = ("early", "middle", "late")
NAMES = {
    "early": "before the 24th",
    "middle": "24th to 47th",
    "late": "from the 48th",
    "every": "every stage",
}
PART_NAMES = {"early": "early", "middle": "mid", "late": "late"}  # as the parts file names them
PASS = 103  # the action "pass": legal only when another seat's discard can be claimed
Z_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
Z_RULE = 1.0  # fitted on the tuning half against the plan key at guard 2.0, own mix
COLS = ("best", "same", "gain", "plain", "cross", "differs", "better")
FIRST = "the network's first choice"
Rec = dict[str, Any]
Picker = Callable[[Rec], "list[int] | None"]


def _sibling(name: str) -> Any:
    """Another script of this folder (the folder is no package)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


em = _sibling("evclose_margin")
pp = _sibling("evclose_plan_pass")


def ev_pick(x: np.ndarray, add: np.ndarray, m0: int, z: float) -> int:
    """The move a block of layouts' readings `x` names: the top of its figure (the layouts'
    mean plus `add`). With z > 0 it stays with the first choice `m0` unless the top move leads
    it by z standard errors of the lead, paired over the layouts."""
    fig = x.mean(0) + add
    top = int(np.argmax(fig))
    if top == m0 or z <= 0:
        return top
    lead = x[:, top] - x[:, m0]
    se = float(lead.std(ddof=1)) / math.sqrt(len(lead))
    return top if se == 0 or float(fig[top] - fig[m0]) / se >= z else m0


def score(a: np.ndarray, b: np.ndarray, m0: int, picks: list[int]) -> np.ndarray:
    """A position's numbers (`COLS`) for a decider's picks, averaged over the picks."""
    mid = (a + b) / 2
    best, best_a, best_b = int(np.argmax(mid)), int(np.argmax(a)), int(np.argmax(b))
    out = np.zeros(len(COLS))
    for p in picks:
        cross = 0.5 * ((b[best_a] - b[p]) + (a[best_b] - a[p]))
        better = p != m0 and mid[p] > mid[m0]
        out += [p == best, p == m0, mid[p] - mid[m0], mid[best] - mid[p], cross, p != m0, better]
    return out / len(picks)


def half_decides(a: np.ndarray, b: np.ndarray, m0: int) -> float:
    """One half of the key names the move and the other half scores it: the gain over m0."""
    return 0.5 * float((b[int(np.argmax(a))] - b[m0]) + (a[int(np.argmax(b))] - a[m0]))


def first_choice(r: Rec) -> list[int]:
    return [r["m0"]]


def phone(z: float, base: int, blocks: int) -> Callable[[Rec], list[int]]:
    """The fixed design's figure decides, one pick a block of `base` layouts."""

    def pick(r: Rec) -> list[int]:
        n = range(max(1, len(r["x"]) // base))[:blocks]
        return [ev_pick(r["x"][k * base : (k + 1) * base], r["add"], r["m0"], z) for k in n]

    return pick


def reading(read: str, base: int, blocks: int) -> Picker:
    """One stored reading decides in every stage, with no planned-discard pass."""

    def pick(r: Rec) -> list[int] | None:
        x = r["reads"].get(read)
        if x is None:
            return None
        n = range(max(1, len(x) // base))[:blocks]
        return [int(np.argmax(x[k * base : (k + 1) * base].mean(0))) for k in n]

    return pick


def stored_figures(runs: list[dict[int, dict[int, float]]]) -> Picker:
    """A stored figure decides: the top legal move of each run's row."""

    def pick(r: Rec) -> list[int] | None:
        out = []
        for rows in runs:
            row = rows.get(r["id"])
            if row is None or any(m not in row for m in r["legal"]):
                return None
            out.append(int(np.argmax([row[m] for m in r["legal"]])))
        return out

    return pick


def stored_moves(rows: dict[int, int]) -> Picker:
    """A decider stored as the move it names."""

    def pick(r: Rec) -> list[int] | None:
        move = rows.get(r["id"])
        return [r["legal"].index(move)] if move in r["legal"] else None

    return pick


def figure_rows(path: str, field: str) -> dict[int, dict[int, float]]:
    out: dict[int, dict[int, float]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            moves = {int(m["move"]): m.get(field) for m in row["moves"]}
            out[int(row["id"])] = {m: float(v) for m, v in moves.items() if v is not None}
    return out


def move_rows(path: str, field: str) -> dict[int, int]:
    out: dict[int, int] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get(field) is not None:
                out[int(row["id"])] = int(row[field])
    return out


def weights(recs: list[Rec], bench: Rec | None) -> np.ndarray:
    """What each position counts: once (`bench` None), or in the benchmark's own mix, stage by
    stage (the hard ones here share the stage's hard positions, the sampled ones its others)."""
    w = np.ones(len(recs))
    if bench is None:
        return w
    for st in STAGES:
        here = np.array([r["stage"] == st for r in recs], dtype=bool)
        if here.any():
            hard = set(bench[PART_NAMES[st]]["take_all"])
            n_rest = len(bench[PART_NAMES[st]]["ids"]) - len(hard)
            heavy = np.array([r["hard"] for r in recs if r["stage"] == st])
            w[here] = em.mix_weights(heavy, len(hard), n_rest)
    return w


def summary(
    sc: np.ndarray, w: np.ndarray, strata: list[Any], boot: int, rng: np.random.Generator
) -> Rec:
    """The weighted mean of each column, and the 90 % range of the gain when the positions are
    drawn again within their strata."""
    mean = (w[:, None] * sc).sum(0) / w.sum()
    groups: dict[Any, list[int]] = {}
    for k, s in enumerate(strata):
        groups.setdefault(s, []).append(k)
    gain = COLS.index("gain")
    draws = []
    for _ in range(boot):
        jj = np.concatenate([rng.choice(v, size=len(v)) for v in groups.values()])
        draws.append((w[jj] * sc[jj, gain]).sum() / w[jj].sum())
    lo, hi = (float(v) for v in np.percentile(draws, [5, 95])) if draws else (math.nan, math.nan)
    return dict(zip(COLS, (float(v) for v in mean), strict=True)) | {"range": (lo, hi)}


def fit_z(
    recs: list[Rec], w: np.ndarray, base: int, blocks: int, grid: tuple[float, ...] = Z_GRID
) -> tuple[float, list[tuple[float, float]]]:
    """The z of the grid with the largest gain over the first choice, and every z's gain."""
    gain = COLS.index("gain")
    curve = []
    for z in grid:
        pick = phone(z, base, blocks)
        sc = np.array([score(r["a"], r["b"], r["m0"], pick(r))[gain] for r in recs])
        curve.append((z, float((w * sc).sum() / w.sum())))
    return max(curve, key=lambda zg: (zg[1], zg[0]))[0], curve


def load(
    plan_dirs: list[str],
    grid_dir: str,
    key_dirs: list[str],
    ids: list[int],
    stage: str,
    base: int,
    blocks: int,
    reads: list[str],
) -> list[Rec]:
    """One record a position that has a stored reading and a key file with the network's
    choice: the halves' figures, the fixed design's layouts and its planned-discard gain, and
    the other readings asked for."""
    out: list[Rec] = []
    seen: set[int] = set()
    read, gain = pp.READS[stage], em.PASS_GAIN
    for key_dir in key_dirs:
        todo = [i for i in ids if i not in seen]
        for r in pp.load(plan_dirs, grid_dir, key_dir, todo, read, base, blocks, [gain], True):
            i = r["id"]
            seen.add(i)
            key = json.loads((Path(key_dir) / f"pos-{i:05d}.json").read_text(encoding="utf-8-sig"))
            if "model_logp" not in key:
                continue
            grid = json.loads((Path(grid_dir) / f"grid-{i:05d}.json").read_text(encoding="utf-8"))
            net = grid["sources"]["belief"]["net"]
            x = np.asarray(net[read], dtype=float)
            add = np.zeros(x.shape[1])
            if stage != "late" and gain in r["plan"]:
                plan = r["plan"][gain][:, :, : em.PASS_TOP]
                layouts = min(em.PASS_LAYOUTS, len(plan))
                got, _ = pp.added(r["plain"][gain], plan, layouts, em.PASS_GUARD, em.PASS_MODE)
                add = np.asarray(got, dtype=float)
            legal = [int(m) for m in key["legal"]]
            rec: Rec = {"id": i, "stage": stage, "legal": legal, "a": r["a"], "b": r["b"]}
            rec |= {"m0": int(np.argmax(key["model_logp"])), "x": x, "add": add}
            rec["reads"] = {rd: np.asarray(net[rd], dtype=float) for rd in reads if rd in net}
            out.append(rec)
    return sorted(out, key=lambda r: r["id"])


def table(
    recs: list[Rec],
    bench: Rec | None,
    pickers: list[tuple[str, Picker]],
    boot: int,
    rng: np.random.Generator,
) -> tuple[list[str], dict[tuple[str, str], Rec]]:
    """A line a stage and a decider, then the stage's reference lines."""
    lines: list[str] = []
    res: dict[tuple[str, str], Rec] = {}
    for st in (*STAGES, "every"):
        rs = [r for r in recs if st in ("every", r["stage"])]
        if not rs:
            continue
        for name, pick in pickers:
            got = [(r, p) for r, p in ((r, pick(r)) for r in rs) if p is not None]
            if not got:
                continue
            kept = [r for r, _ in got]
            w = weights(kept, bench)
            sc = np.array([score(r["a"], r["b"], r["m0"], p) for r, p in got])
            s = summary(sc, w, [(r["stage"], r["hard"]) for r in kept], boot, rng)
            res[st, name] = s
            lo, hi = s["range"]
            pref = f"{100 * s['better'] / s['differs']:5.1f} %" if s["differs"] > 0 else "    -  "
            lines.append(
                f"{NAMES[st]:<15} | {name:<46} | {len(kept):3d} | {100 * s['best']:5.1f} % |"
                f" {100 * s['same']:5.1f} % | {pref} | {s['gain']:+6.2f} ({lo:+.2f} to {hi:+.2f})"
                f" | {s['cross']:+5.2f} to {s['plain']:5.2f}"
            )
        w = weights(rs, bench)

        def mean(values: list[float], w: np.ndarray = w) -> float:
            return float((w * np.asarray(values, dtype=float)).sum() / w.sum())

        tops = [(int(np.argmax(r["a"])), int(np.argmax(r["b"])), r["m0"]) for r in rs]
        half = mean([half_decides(r["a"], r["b"], r["m0"]) for r in rs])
        res[st, "key"] = {
            "half": half,
            "legal": mean([len(r["legal"]) for r in rs]),
            "agree": mean([ta == tb for ta, tb, _ in tops]),
            "both": mean([ta == m0 and tb == m0 for ta, tb, m0 in tops]),
            "neither": mean([ta != m0 and tb != m0 for ta, tb, m0 in tops]),
        }
        k = res[st, "key"]
        lines.append(
            f"{NAMES[st]:<15} | the key: one half decides, the other scores it {half:+.2f} |"
            f" legal moves a position {k['legal']:4.1f} | the halves name the same best move"
            f" {100 * k['agree']:4.1f} %, both name the first choice {100 * k['both']:4.1f} %,"
            f" neither does {100 * k['neither']:4.1f} %"
        )
    return lines, res


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    base, blocks = int(args.get("base", 128)), int(args.get("blocks", 2))
    boot, own = int(args.get("boot", 2000)), args.get("mix", "own") != "once"
    kind = args.get("kind", "all")
    reads = [rd for rd in args.get("reads", "").split(",") if rd]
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
    fresh = "ids" in args
    if fresh:
        picked = json.loads(Path(args["ids"]).read_text(encoding="utf-8"))["picked"]
        ids = {"new": {st: sorted(picked[PART_NAMES[st]]) for st in STAGES}}
    else:
        ids = {p: {st: sorted(split[p][st]) for st in STAGES} for p in ("tuning", "held_out")}
    sets: dict[str, list[Rec]] = {}
    for part, by_stage in ids.items():
        recs: list[Rec] = []
        for st in STAGES:
            if st not in args:
                continue
            hard = set(bench[PART_NAMES[st]]["take_all"])
            plan, keys = args["plan"].split(","), args["key"].split(",")
            for r in load(plan, args[st], keys, by_stage[st], st, base, blocks, reads):
                r["hard"] = r["id"] in hard
                if kind == "all" or (PASS in r["legal"]) == (kind == "claim"):
                    recs.append(r)
        sets[part] = recs
    if not fresh:
        sets = {"all": sets["tuning"] + sets["held_out"], **sets}
    mix = "the benchmark's own mix" if own else "every position once"
    which = {"all": "every decision", "claim": "claim decisions only"}.get(kind, "discards only")
    lines = [f"{which}, counted in {mix}; a pick = {base} layouts, {blocks} pick(s) a position"]
    lines.append("positions: " + "; ".join(f"{p} {len(rs)}" for p, rs in sets.items()))
    if "z" in args:
        z, how = float(args["z"]), "given"
    elif fresh or not sets["tuning"]:
        z, how = Z_RULE, "this study's, nothing fitted"
    else:
        tuning = sets["tuning"]
        z, curve = fit_z(tuning, weights(tuning, bench if own else None), base, blocks)
        how = "fitted on the tuning half: " + "; ".join(f"z {zz:g}: {g:+.3f}" for zz, g in curve)
    lines.append(f"the margin: z = {z:g} ({how})")
    pickers: list[tuple[str, Picker]] = [
        (FIRST, first_choice),
        ("the phone's EV", phone(0.0, base, blocks)),
        (f"the phone's EV when it leads by {z:g} SE", phone(z, base, blocks)),
    ]
    pickers += [(f"same guesses, {rd} throughout", reading(rd, base, blocks)) for rd in reads]
    for item in args.get("figures", "").split(";"):
        if item:
            name, files = item.split("=", 1)
            runs = [figure_rows(*f.rsplit(":", 1)) for f in files.split("+")]
            pickers.append((name, stored_figures(runs)))
    for item in args.get("moves", "").split(";"):
        if item:
            name, source = item.split("=", 1)
            path, field = source.rsplit(":", 1)
            pickers.append((name, stored_moves(move_rows(path, field))))
    for part, recs in sets.items():
        if not recs:
            continue
        lines += [
            "",
            f"== {part} ==",
            "stage | who decides | positions | names the key's best move | names the first choice |"
            " where it differs, the key prefers its move | gain over the first choice, points a"
            " decision (90 % range) | points under the key's best move: between",
        ]
        lines += table(recs, bench if own else None, pickers, boot, np.random.default_rng(7))[0]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if "out" in args:
        Path(args["out"]).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
