"""Plan 2026-11-16 Task 40b: how well the network's value ranks the tiles a draw could have
brought, against play-outs, over about 200 draws.

Hands: ``HkState(seed)`` for seeds 0, 1, ... played by the raw hour-72 network at every seat;
from each hand two wall draws at random (seeded), until ``--draws``. At each draw, every
alternative tile gets both values of :mod:`mahjong.drawluck` (``head``: the exported value
head, without the oracle input it was trained with; ``oracle``: the checkpoint's critic with
its oracle input, averaged over ``--k`` re-deals) and ``--playouts`` play-outs (network at
temperature 1 at every seat, hidden tiles re-dealt, the same seeds for every alternative).

``run`` appends one JSON line a draw to ``<out>/draws.jsonl`` (resumable: a draw already
there is skipped). ``summary`` writes ``<out>/summary.json`` (read by the draw-luck page) and
``<out>/summary.md``. Per value and group of draws (all; wall at least 60 tiles left; fewer):

* per-draw Spearman (value against play-out mean over the alternatives), mean and median;
* pooled correlation over every (alternative value, play-out mean) pair, both centred per
  draw on their count-weighted means (so only the ranking within a draw counts);
* the play-outs' split-half reliability (first half of the hands against the second, the
  same pooled centred correlation, stepped up to the full count by Spearman-Brown,
  ``2r / (1 + r)``) and the pooled correlation corrected for it (``r / sqrt(reliability)``:
  noise in the reference does not read as an inaccurate value);
* mean absolute error, value against play-out mean (count-weighted within a draw), its
  bias, and the error on luck (both centred per draw), each with its SE over draws; and the
  play-out mean's own SE, the error that noise alone gives.

    python experiments/draw_luck_study.py run --out runs/p13_drawluck --draws 200
    python experiments/draw_luck_study.py summary --out runs/p13_drawluck
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from mahjong import drawluck

ROOT = Path(__file__).resolve().parents[1]
PER_HAND = 2
WALL_SPLIT = 60


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def pick(hand_seed: int, n_draws: int) -> list[int]:
    """The draw indices (into the hand's draws) studied in hand ``hand_seed``."""
    rng = np.random.default_rng(40_000 + hand_seed)
    return sorted(rng.choice(n_draws, size=min(PER_HAND, n_draws), replace=False).tolist())


def run(out: Path, draws: int, playouts: int, k: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "draws.jsonl"
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["hand"], r["step"]))
    log(f"{len(done)} draws already in {path}")
    seed = 0
    have = len(done)
    while have < draws:
        hand = drawluck.new_hand(seed)
        states = hand.states()
        idx = [i for i, s in enumerate(states) if drawluck.is_draw(s)]
        for j in pick(seed, len(idx)):
            if have >= draws:
                break
            step = idx[j]
            if (seed, step) in done:
                continue
            t0 = time.perf_counter()
            s = states[step]
            luck = drawluck.draw_luck(s, k=k, seed=step)
            tiles = [r["tile"] for r in luck["rows"]]
            pts = drawluck.playout_points(s, tiles, playouts, seed=1_000_003 * seed + step)
            rec = {
                "hand": seed,
                "step": step,
                "seat": luck["seat"],
                "wall": s.observation(0)["wall_remaining"],
                "drawn": luck["drawn"]["tile"],
                "k": k,
                "alts": [
                    {
                        "tile": r["tile"],
                        "count": r["count"],
                        **{m: r[f"value_{m}"] for m in drawluck.METHODS},
                        "points": pts[r["tile"]],
                    }
                    for r in luck["rows"]
                ],
                "seconds": time.perf_counter() - t0,
            }
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            have += 1
            log(
                f"draw {have}/{draws}: hand {seed} step {step}, {len(tiles)} kinds, "
                f"{rec['seconds']:.0f} s"
            )
        seed += 1


def centred(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x - (w * x).sum() / w.sum()


def pooled_r(pairs: list[tuple[np.ndarray, np.ndarray]]) -> float:
    a = np.concatenate([p[0] for p in pairs])
    b = np.concatenate([p[1] for p in pairs])
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def mean_se(x: list[float]) -> tuple[float, float]:
    v = np.asarray(x, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else math.nan


def stats(recs: list[dict[str, Any]], method: str) -> dict[str, float]:
    """The table's numbers for one value over a group of draws."""
    sp, sp_half = [], []
    pairs, half_pairs = [], []
    mae, bias, luck_mae, noise = [], [], [], []
    for r in recs:
        alts = r["alts"]
        w = np.array([a["count"] for a in alts], dtype=float)
        v = np.array([a[method] for a in alts], dtype=float)
        pts = [np.asarray(a["points"], dtype=float) for a in alts]
        po = np.array([p.mean() for p in pts])
        h = min(len(p) for p in pts) // 2
        ha = np.array([p[:h].mean() for p in pts])
        hb = np.array([p[h : 2 * h].mean() for p in pts])
        se = np.array([p.std(ddof=1) / math.sqrt(len(p)) for p in pts])
        sp.append(drawluck.spearman(v.tolist(), po.tolist()))
        sp_half.append(drawluck.spearman(ha.tolist(), hb.tolist()))
        pairs.append((centred(v, w), centred(po, w)))
        half_pairs.append((centred(ha, w), centred(hb, w)))
        mae.append(float((w * np.abs(v - po)).sum() / w.sum()))
        bias.append(float((w * (v - po)).sum() / w.sum()))
        luck_mae.append(float((w * np.abs(centred(v, w) - centred(po, w))).sum() / w.sum()))
        noise.append(float((w * se).sum() / w.sum()))
    r = pooled_r(pairs)
    r_half = pooled_r(half_pairs)
    rel = 2 * r_half / (1 + r_half) if r_half > -1 else math.nan
    sp_ok = [x for x in sp if not math.isnan(x)]
    sph_ok = [x for x in sp_half if not math.isnan(x)]
    m_mae, s_mae = mean_se(mae)
    m_bias, s_bias = mean_se(bias)
    m_lmae, s_lmae = mean_se(luck_mae)
    return {
        "draws": len(recs),
        "spearman_mean": float(np.mean(sp_ok)) if sp_ok else math.nan,
        "spearman_median": float(np.median(sp_ok)) if sp_ok else math.nan,
        "split_half_spearman": float(np.mean(sph_ok)) if sph_ok else math.nan,
        "pooled_r": r,
        "split_half_r": r_half,
        "reliability": rel,
        "pooled_r_corrected": r / math.sqrt(rel) if rel > 0 else math.nan,
        "mae": m_mae,
        "mae_se": s_mae,
        "bias": m_bias,
        "bias_se": s_bias,
        "luck_mae": m_lmae,
        "luck_mae_se": s_lmae,
        "playout_se": float(np.mean(noise)),
    }


COLUMNS = [
    ("draws", "draws"),
    ("spearman_mean", "Spearman, mean"),
    ("spearman_median", "Spearman, median"),
    ("split_half_spearman", "play-out split-half Spearman"),
    ("pooled_r", "pooled r (centred)"),
    ("reliability", "play-out reliability"),
    ("pooled_r_corrected", "pooled r corrected"),
    ("mae", "|value - play-out|"),
    ("mae_se", "± SE"),
    ("bias", "bias"),
    ("bias_se", "± SE"),
    ("luck_mae", "|luck error|"),
    ("luck_mae_se", "± SE"),
    ("playout_se", "play-out SE"),
]
LABEL = {"head": "head (no oracle input)", "oracle": "oracle critic"}


def summary(out: Path) -> dict[str, Any]:
    recs = [
        json.loads(line)
        for line in (out / "draws.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    groups = {
        "all": recs,
        f"wall ≥ {WALL_SPLIT}": [r for r in recs if r["wall"] >= WALL_SPLIT],
        f"wall < {WALL_SPLIT}": [r for r in recs if r["wall"] < WALL_SPLIT],
    }
    table = []
    for g, rs in groups.items():
        if len(rs) < 3:
            continue
        for m in drawluck.METHODS:
            s = stats(rs, m)
            table.append(
                {
                    "group": f"{g} · {LABEL[m]}",
                    "method": m,
                    "stats": s,
                    "values": [s[c] for c, _ in COLUMNS],
                }
            )
    n_po = min(len(a["points"]) for r in recs for a in r["alts"])
    secs = sum(r["seconds"] for r in recs)
    res = {
        "note": (
            f"{len(recs)} draws from {len({r['hand'] for r in recs})} hands of the raw hour-72 "
            f"network, {n_po} play-outs an alternative, oracle critic averaged over "
            f"{recs[0]['k']} re-deals; {secs / 3600:.1f} h of wall time."
        ),
        "columns": [label for _, label in COLUMNS],
        "table": table,
    }
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = [
        "| draws | value | " + " | ".join(lb for _, lb in COLUMNS[1:]) + " |",
        "|" + "---|" * (len(COLUMNS) + 1),
    ]
    for row in table:
        g, m = row["group"].split(" · ")
        vals = [f"{x:.2f}" if isinstance(x, float) else str(x) for x in row["values"][1:]]
        lines.append(f"| {g} ({row['stats']['draws']}) | {m} | " + " | ".join(vals) + " |")
    (out / "summary.md").write_text(
        res["note"] + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(res["note"])
    print("\n".join(lines))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["run", "summary", "all"])
    ap.add_argument("--out", default="runs/p13_drawluck")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--playouts", type=int, default=32)
    ap.add_argument("--k", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    if a.stage in ("run", "all"):
        run(out, a.draws, a.playouts, a.k)
    if a.stage in ("summary", "all"):
        summary(out)


if __name__ == "__main__":
    main()
