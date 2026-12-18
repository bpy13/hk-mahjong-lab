"""The phone's planned-next-discard pass, scored against the corrected answer key.

Study: docs/study-results/2026-12-15-answer-key.md, section 15.

`evgrid ... plans_file=<plans.json> plan_layouts=N` plays every move again on its first N layouts
as "this move now, that tile at the seat's next discard", once for each plan tile of the position.
A move's figure is then its plain reading plus the gain of its best plan, when that gain is clear:

    gain = mean over the plan layouts of (planned play-out - plain play-out), same layout and seed
    added when gain > guard x its standard error

mode=same chooses and values a plan on the same layouts (the guard keeps the luck out); mode=cross
chooses on the even layouts and values on the odd ones and the other way round, the two averaged
(as the key does).

Closeness is measured as in the design table. For a reading X that shares no layout with the key's
halves A and B, the mean over moves of (X - A)(X - B) is X's squared miss against the key's true
value: the key's own noise drops out. Its root is the "typical miss". Also printed: moves within 5
points of the key's middle, the mean offset, and the range of the change in typical miss when the
positions are drawn again.

    python experiments/evclose_plan_pass.py plan=<plan grid dir>[,<dir>] key=<plan key dir>
        early=<grid dir> middle=<grid dir> late=<grid dir> [split=experiments/evclose_split.json]
        [part=tuning] [out=<file>] [gains=d8,d12,d24] [tops=1,2] [nps=16,32,64]
        [guards=1.5,2,2.5,3] [modes=same,cross] [base=128] [blocks=2] [fill=1] [boot=2000]
        [reads=early:d12,middle:d24,late:full] [maxs=<phone thread-seconds the pass may add>]

part: tuning, held_out or all. A grid dir holds `grid-XXXXX.json` (the stored plain readings of
`evgrid`); a plan grid dir holds the same files from a run with `plans_file=`; the plan key dir
holds `pos-XXXXX.json` (`experiments/evkey_plan_key.py`). base: layouts of the plain reading;
blocks: how many blocks of `base` layouts are averaged (the plan layouts are the first ones of
block 0). fill=1 counts a position that has no plan run (a claim decision) with its plain reading.

Reads no real hidden tile: only `moves`, `depths` and `sources.belief.{net,plan,cost}` of a grid,
and `legal` and `halves[].points` of a key file.

Phone thread-seconds: 0.76 ms a play-network call (the small network, batched), 3.7 ms a value
read (the main network, batched), one value read for a play-out that stops at a depth.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

CALL_S, READ_S = 0.00076, 0.0037
STAGES = ("early", "middle", "late")
READS = {"early": "d12", "middle": "d24", "late": "full"}
Rec = dict[str, Any]


def root(v: float) -> float:
    """Signed square root: a squared miss can be a little below zero by the key's noise."""
    return float(np.sign(v) * np.sqrt(abs(v)))


def gains(plain: np.ndarray, plan: np.ndarray, rows: np.ndarray, guard: float) -> list[tuple]:
    """Per move: (its best clear plan's index or -1, that plan's mean paired gain) on `rows`.

    plain: layouts x moves; plan: layouts x moves x tiles, NaN where a pair was not played.
    """
    out: list[tuple] = []
    for m in range(plain.shape[1]):
        best = (-1, 0.0)
        for k in range(plan.shape[2]):
            d = plan[rows, m, k] - plain[rows, m]
            if len(d) < 2 or np.isnan(d).any():
                continue
            se = d.std(ddof=1) / np.sqrt(len(d))
            if se > 0 and d.mean() > guard * se and d.mean() > best[1]:
                best = (k, float(d.mean()))
        out.append(best)
    return out


def added(
    plain: np.ndarray, plan: np.ndarray, n: int, guard: float, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per move: the gain added to the plain reading and whether a plan was chosen."""
    moves = plain.shape[1]
    if mode == "cross":
        even, odd = np.arange(0, n, 2), np.arange(1, n, 2)
        ga, gb = gains(plain, plan, even, guard), gains(plain, plan, odd, guard)
        add, picked = np.zeros(moves), np.zeros(moves, dtype=bool)
        for m in range(moves):
            for (k, _), other in ((ga[m], odd), (gb[m], even)):
                if k >= 0:
                    add[m] += float((plan[other, m, k] - plain[other, m]).mean()) / 2
                    picked[m] = True
        return add, picked
    ga = gains(plain, plan, np.arange(n), guard)
    return np.array([g if k >= 0 else 0.0 for k, g in ga]), np.array([k >= 0 for k, _ in ga])


def score(x0s: list, add: Any, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Squared miss per move, moves within 5 and the sum of offsets, averaged over the blocks."""
    mid = (a + b) / 2
    miss = np.mean([((x + add) - a) * ((x + add) - b) for x in x0s], axis=0)
    inside = float(np.mean([(np.abs(x + add - mid) <= 5).sum() for x in x0s]))
    off = float(np.mean([(x + add - mid).sum() for x in x0s]))
    return miss, inside, off


def load(
    plan_dirs: list[str],
    grid_dir: str,
    key_dir: str,
    ids: list[int],
    read: str,
    base: int,
    blocks: int,
    gdeps: list[str],
    fill: bool,
) -> list[Rec]:
    """One record a position that has a stored plain reading and a key file."""
    out: list[Rec] = []
    for i in sorted(ids):
        gp, vp = Path(grid_dir) / f"grid-{i:05d}.json", Path(key_dir) / f"pos-{i:05d}.json"
        pp = next((q for q in (Path(d) / gp.name for d in plan_dirs) if q.exists()), None)
        if not gp.exists() or not vp.exists() or not (fill or pp):
            continue
        g = json.loads(gp.read_text(encoding="utf-8"))
        v = json.loads(vp.read_text(encoding="utf-8-sig"))
        if "sources" not in g or [int(m) for m in g["moves"]] != [int(m) for m in v["legal"]]:
            continue
        net = g["sources"]["belief"]["net"]
        x = np.asarray(net[read], dtype=float)
        a, b = (np.asarray(h["points"], dtype=float).mean(0) for h in v["halves"][:2])
        cost = g["sources"]["belief"]["cost"]["net"]
        per = base / len(x)
        if read == "full":
            cost_plain = per * cost["choices"] * CALL_S
        else:
            to = cost["choices_to"][g["depths"].index(int(read[1:]))]
            cost_plain = per * (to * CALL_S + cost["playouts"] * READ_S)
        rec: Rec = {
            "id": i,
            "x0": [x[k * base : (k + 1) * base].mean(0) for k in range(max(1, len(x) // base))][
                :blocks
            ],
            "a": a,
            "b": b,
            "cost_plain": cost_plain,
            "plain": {},
            "plan": {},
            "cost": {},
            "tiles": 1,
        }
        pg = json.loads(pp.read_text(encoding="utf-8")) if pp else {}
        src = pg.get("sources", {}).get("belief", {})
        if "plan" not in src:
            if fill:
                out.append(rec)
            continue
        if pg["moves"] != g["moves"]:
            raise ValueError(f"position {i}: the plan run's moves are not the stored reading's")
        pc = src["plan"]["cost"]
        rec["tiles"] = len(src["plan"]["tiles"])
        for gdep in gdeps:
            if gdep not in src["net"] or gdep not in src["plan"]:
                continue
            rec["plain"][gdep] = np.asarray(src["net"][gdep], dtype=float)
            cells = src["plan"][gdep]
            rec["plan"][gdep] = np.array(
                [[[np.nan if c is None else c for c in mv] for mv in lay] for lay in cells],
                dtype=float,
            )
            to = pc["choices_to"][pg["depths"].index(int(gdep[1:]))]
            rec["cost"][gdep] = (to - pc["planned"]) * CALL_S + pc["playouts"] * READ_S
        out.append(rec)
    return out


def evaluate(recs: list[Rec], gdep: str, top: int, npl: int, guard: float, mode: str) -> list[Rec]:
    """One row a position: its squared miss, moves within 5 and offset, plain and with the pass."""
    rows: list[Rec] = []
    for r in recs:
        e0, i0, o0 = score(r["x0"], 0.0, r["a"], r["b"])
        row: Rec = {"id": r["id"], "mv": len(r["a"]), "m0": float(e0.sum()), "in0": i0, "off0": o0}
        row["cost_plain"] = r["cost_plain"]
        if not r["plan"]:
            row.update(m1=row["m0"], in1=i0, off1=o0, picked=0, pc=0, pf=0, cost=0.0)
            rows.append(row)
            continue
        if gdep not in r["plan"]:
            continue
        plain, plan = r["plain"][gdep], r["plan"][gdep][:, :, :top]
        n = min(npl, len(plan))
        add, picked = added(plain, plan, n, guard, mode)
        e1, i1, o1 = score(r["x0"], add, r["a"], r["b"])
        share = (n / len(plan)) * (min(top, r["tiles"]) / r["tiles"])
        row.update(
            m1=float(e1.sum()),
            in1=i1,
            off1=o1,
            picked=int(picked.sum()),
            pc=int((picked & (e1 < e0)).sum()),
            pf=int((picked & (e1 > e0)).sum()),
            cost=share * r["cost"][gdep],
        )
        rows.append(row)
    return rows


def summary(rows: list[Rec], boot: int, rng: np.random.Generator) -> Rec:
    """A stage's figures, with the range of the change when the positions are drawn again."""
    mv = np.array([r["mv"] for r in rows], dtype=float)
    m0, m1 = np.array([r["m0"] for r in rows]), np.array([r["m1"] for r in rows])
    big = int(np.argmax(m0))
    keep = np.arange(len(rows)) != big
    idx = rng.integers(0, len(rows), size=(boot, len(rows)))
    d = np.array(
        [root(m1[j].sum() / mv[j].sum()) - root(m0[j].sum() / mv[j].sum()) for j in idx] or [0.0]
    )
    tot = mv.sum()
    return {
        "n": len(rows),
        "mv": int(tot),
        "t0": root(m0.sum() / tot),
        "t1": root(m1.sum() / tot),
        "big": rows[big]["id"],
        "r0": root(m0[keep].sum() / mv[keep].sum()) if keep.any() else 0.0,
        "r1": root(m1[keep].sum() / mv[keep].sum()) if keep.any() else 0.0,
        "lo": float(np.percentile(d, 5)),
        "hi": float(np.percentile(d, 95)),
        "better": float((d < 0).mean()),
        "in0": 100 * sum(r["in0"] for r in rows) / tot,
        "in1": 100 * sum(r["in1"] for r in rows) / tot,
        "off0": sum(r["off0"] for r in rows) / tot,
        "off1": sum(r["off1"] for r in rows) / tot,
        "picked": sum(r["picked"] for r in rows),
        "pc": sum(r["pc"] for r in rows),
        "pf": sum(r["pf"] for r in rows),
        "closer": sum(1 for r in rows if r["m1"] < r["m0"] - 1e-9),
        "farther": sum(1 for r in rows if r["m1"] > r["m0"] + 1e-9),
        "cost": float(np.mean([r["cost"] for r in rows])),
        "cost_plain": float(np.mean([r["cost_plain"] for r in rows])),
    }


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    part, base = args.get("part", "tuning"), int(args.get("base", 128))
    boot, blocks = int(args.get("boot", 2000)), int(args.get("blocks", 2))
    gdeps = args.get("gains", "d8,d12,d24").split(",")
    tops = [int(x) for x in args.get("tops", "1,2").split(",")]
    nps = [int(x) for x in args.get("nps", "16,32,64").split(",")]
    guards = [float(x) for x in args.get("guards", "1.5,2,2.5,3").split(",")]
    modes = args.get("modes", "same,cross").split(",")
    maxs, fill = float(args.get("maxs", "1e9")), args.get("fill", "1") != "0"
    reads = dict(READS, **dict(x.split(":") for x in args.get("reads", "").split(",") if x))
    split_file = args.get("split", str(Path(__file__).with_name("evclose_split.json")))
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    parts = ["tuning", "held_out"] if part == "all" else [part]
    lines = [
        f"plan-pass settings on the {part} part; plain reading {base} layouts, {blocks} block(s)"
        f" averaged; range = 5-95 % of the change in typical miss when positions are drawn again"
    ]
    every: dict[tuple, list[Rec]] = {}
    for stage in STAGES:
        if stage not in args:
            continue
        ids = [i for p in parts for i in split[p][stage]]
        plan_dirs, read = args["plan"].split(","), reads[stage]
        recs = load(plan_dirs, args[stage], args["key"], ids, read, base, blocks, gdeps, fill)
        res = []
        for tag in itertools.product(gdeps, tops, nps, guards, modes):
            rows = evaluate(recs, *tag)
            if rows:
                res.append(dict(summary(rows, boot, np.random.default_rng(7)), tag=tag))
                every.setdefault(tag, []).extend(rows)
        if not res:
            continue
        s = res[0]
        lines += [
            "",
            f"{stage} ({reads[stage]}): {s['n']} positions, {s['mv']} moves; plain typical miss"
            f" {s['t0']:.2f} (without position {s['big']}: {s['r0']:.2f}); within 5:"
            f" {s['in0']:.1f} %; offset {s['off0']:+.2f}; {s['cost_plain']:.1f} phone thread-s",
            "  gain top np guard mode  | miss  | w/o big | change range (share better) | within 5"
            " | offset | plans (closer/farther) | positions closer/farther | +s",
        ]
        for s in sorted(res, key=lambda s: s["r1"]):
            if s["cost"] <= maxs:
                g, t, n, gu, mo = s["tag"]
                lines.append(
                    f"  {g:>4} {t:3d} {n:2d} {gu:5.1f} {mo:<5} | {s['t1']:5.2f} | {s['r1']:7.2f} |"
                    f" {s['lo']:+5.2f} to {s['hi']:+5.2f} ({100 * s['better']:3.0f} %) |"
                    f" {s['in1']:8.1f} | {s['off1']:+6.2f} | {s['picked']:3d} ({s['pc']:3d}/"
                    f"{s['pf']:3d}) | {s['closer']:2d}/{s['farther']:2d} | {s['cost']:4.1f}"
                )
    if every:
        lines += ["", "every stage given, one setting for all"]
        for tag, rows in every.items():
            s = summary(rows, boot, np.random.default_rng(7))
            g, t, n, gu, mo = tag
            lines.append(
                f"  {g:>4} {t:3d} {n:2d} {gu:5.1f} {mo:<5} | {s['t0']:5.2f} -> {s['t1']:5.2f} |"
                f" {s['lo']:+5.2f} to {s['hi']:+5.2f} ({100 * s['better']:3.0f} %) | within 5"
                f" {s['in0']:.1f} -> {s['in1']:.1f} % | plans {s['picked']} ({s['pc']}/{s['pf']})"
                f" | positions {s['closer']}/{s['farther']}"
            )
    text = "\n".join(lines) + "\n"
    if "out" in args:
        Path(args["out"]).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
