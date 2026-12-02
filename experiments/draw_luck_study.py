"""Plan 2026-11-16 Task 40b: how well the network's value ranks the tiles a draw could have
brought, against play-outs, over about 200 draws.

Hands: ``HkState(seed)`` for seeds 0, 1, ... played by the raw hour-72 network at every seat;
from each hand two wall draws at random (seeded), until ``--draws``. At each draw, every
alternative tile gets both values of :mod:`mahjong.drawluck` (``head``: the exported value
head, without the oracle input it was trained with; ``oracle``: the checkpoint's critic with
its oracle input, averaged over ``--k`` re-deals) and ``--playouts`` play-outs (network at
temperature 1 at every seat, hidden tiles re-dealt, the same seeds for every alternative).

``run`` appends one JSON line a draw to ``<out>/draws.jsonl`` (resumable: a draw already
there is skipped). ``extend`` (Task 40e) adds the distilled head's value of every alternative
to ``<out>/distilled.jsonl``, on the same draws and play-outs. ``summary`` writes
``<out>/summary.json`` (read by the draw-luck page) and ``<out>/summary.md``: every value
against the play-outs, and the heads against the oracle average. Per value and group of
draws (all; wall at least 60 tiles left; fewer):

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
    python experiments/draw_luck_study.py extend --out runs/p13_drawluck   # Task 40e
    python experiments/draw_luck_study.py policy --out runs/p13_drawluck   # Task 40f
    python experiments/draw_luck_study.py summary --out runs/p13_drawluck

Task 40f adds the network's policy preference (``policy``: ``1 - P(discard the tile's
type)``, a win highest; ``policy_logit``: ``-ln P(discard)``, the same order without float
saturation; ``policy_tb``: ``policy`` with ties broken by the distilled value) as rankings
only: a preference score is not points, so the MAE, bias and luck-error columns are empty
for them, and the table beside them holds the rank statistics.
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


def stats(recs: list[dict[str, Any]], method: str, ref: str = "po") -> dict[str, float]:
    """The table's numbers for one value over a group of draws, against the play-out means
    (``ref="po"``) or against another value (``ref="oracle"``: Task 40e measures the
    distilled head against the oracle average it was taught; no reliability then)."""
    sp, sp_half = [], []
    pairs, half_pairs = [], []
    mae, bias, luck_mae, noise = [], [], [], []
    for r in recs:
        alts = r["alts"]
        w = np.array([a["count"] for a in alts], dtype=float)
        v = np.array([a[method] for a in alts], dtype=float)
        pts = [np.asarray(a["points"], dtype=float) for a in alts]
        po = (
            np.array([p.mean() for p in pts])
            if ref == "po"
            else np.array([a[ref] for a in alts], dtype=float)
        )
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
    if ref != "po":
        rel = math.nan
    if method in POLICY_METHODS:  # not points: no error columns
        mae = bias = luck_mae = noise = [math.nan]
    sp_ok = [x for x in sp if not math.isnan(x)]
    sph_ok = [x for x in sp_half if not math.isnan(x)]
    m_mae, s_mae = mean_se(mae)
    m_bias, s_bias = mean_se(bias)
    m_lmae, s_lmae = mean_se(luck_mae)
    return {
        "draws": len(recs),
        "spearman_mean": float(np.mean(sp_ok)) if sp_ok else math.nan,
        "spearman_median": float(np.median(sp_ok)) if sp_ok else math.nan,
        "split_half_spearman": float(np.mean(sph_ok)) if sph_ok and ref == "po" else math.nan,
        "pooled_r": r,
        "split_half_r": r_half if ref == "po" else math.nan,
        "reliability": rel,
        "pooled_r_corrected": r / math.sqrt(rel) if rel > 0 else math.nan,
        "mae": m_mae,
        "mae_se": s_mae,
        "bias": m_bias,
        "bias_se": s_bias,
        "luck_mae": m_lmae,
        "luck_mae_se": s_lmae,
        "playout_se": float(np.mean(noise)) if ref == "po" else math.nan,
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
#: The columns that mean something with the oracle average as the reference.
ORACLE_COLUMNS = [
    c
    for c in COLUMNS
    if c[0] not in ("split_half_spearman", "reliability", "pooled_r_corrected", "playout_se")
]
LABEL = {
    "head": "head (no oracle input)",
    "oracle": "oracle critic",
    "distilled": "distilled head (Task 40e)",
    "policy": "policy preference (Task 40f)",
    "policy_logit": "policy, log-odds reading",
    "policy_tb": "policy, ties by distilled value",
}
SIDE = "distilled.jsonl"
POLICY_SIDE = "policy.jsonl"
POLICY_METHODS = ("policy", "policy_logit", "policy_tb")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def records(out: Path) -> list[dict[str, Any]]:
    """The draws of ``out/draws.jsonl``, each alternative with the ``distilled`` value from
    ``out/distilled.jsonl`` (:func:`extend`) when every draw has one."""
    recs = read_jsonl(out / "draws.jsonl")
    if (out / SIDE).exists():
        side = {
            (r["hand"], r["step"]): {int(t): v for t, v in r["values"].items()}
            for r in read_jsonl(out / SIDE)
        }
        if all((r["hand"], r["step"]) in side for r in recs):
            for r in recs:
                for a in r["alts"]:
                    a["distilled"] = side[(r["hand"], r["step"])][a["tile"]]
    if (out / POLICY_SIDE).exists():
        side = {(r["hand"], r["step"]): r["scores"] for r in read_jsonl(out / POLICY_SIDE)}
        if all((r["hand"], r["step"]) in side for r in recs):
            for r in recs:
                sc = side[(r["hand"], r["step"])]
                for a in r["alts"]:
                    keep, logit = sc[str(a["tile"])]
                    a["policy"] = keep
                    a["policy_logit"] = logit
                    # ties (to 1e-9) in the keep score fall back to the distilled value
                    a["policy_tb"] = round(keep, 9) + 1e-6 * a.get("distilled", a["oracle"])
    return recs


def policy(out: Path) -> None:
    """Task 40f: the policy's keep scores of every alternative of every draw in
    ``out/draws.jsonl`` (positions rebuilt, as :func:`extend`), appended to
    ``out/policy.jsonl`` (resumable). The draws' play-outs are reused."""
    path = out / POLICY_SIDE
    done = {(r["hand"], r["step"]) for r in read_jsonl(path)} if path.exists() else set()
    todo = [r for r in read_jsonl(out / "draws.jsonl") if (r["hand"], r["step"]) not in done]
    log(f"policy: {len(done)} draws have the policy scores, {len(todo)} to do")
    states_of: dict[int, list[Any]] = {}
    for r in todo:
        if r["hand"] not in states_of:
            states_of = {r["hand"]: drawluck.new_hand(r["hand"]).states()}
        s = states_of[r["hand"]][r["step"]]
        tiles = [a["tile"] for a in r["alts"]]
        alts = [s.with_drawn(t) for t in tiles]
        if any(a is None for a in alts) or s.current_player() != r["seat"]:
            raise RuntimeError(f"hand {r['hand']} step {r['step']} does not rebuild")
        sc = drawluck.keep_scores(alts, tiles)
        rec = {
            "hand": r["hand"],
            "step": r["step"],
            "scores": {
                str(t): [k, g] for t, k, g in zip(tiles, sc["keep"], sc["logit"], strict=True)
            },
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def extend(out: Path, net: str | None = None) -> None:
    """Task 40e: the distilled head's value of every alternative of every draw in
    ``out/draws.jsonl`` (the same hands and positions rebuilt: the raw network is
    deterministic), appended to ``out/distilled.jsonl`` (resumable). No new play-outs: the
    draws' play-outs are reused, so the three values are measured on the same draws."""
    net = net or drawluck.DISTILLED
    if not Path(net).exists():
        raise FileNotFoundError(net)
    path = out / SIDE
    done = {(r["hand"], r["step"]) for r in read_jsonl(path)} if path.exists() else set()
    todo = [r for r in read_jsonl(out / "draws.jsonl") if (r["hand"], r["step"]) not in done]
    log(f"extend: {len(done)} draws have the distilled value, {len(todo)} to do")
    states_of: dict[int, list[Any]] = {}
    for r in todo:
        if r["hand"] not in states_of:
            states_of = {r["hand"]: drawluck.new_hand(r["hand"]).states()}
        s = states_of[r["hand"]][r["step"]]
        tiles = [a["tile"] for a in r["alts"]]
        alts = [s.with_drawn(t) for t in tiles]
        if any(a is None for a in alts) or s.current_player() != r["seat"]:
            raise RuntimeError(f"hand {r['hand']} step {r['step']} does not rebuild")
        vals = drawluck.head_values(alts, r["seat"], net)  # type: ignore[arg-type]
        rec = {
            "hand": r["hand"],
            "step": r["step"],
            "net": str(net),
            "values": dict(zip(tiles, vals, strict=True)),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def summary(out: Path) -> dict[str, Any]:
    recs = records(out)
    methods = [m for m in LABEL if all(m in a for r in recs for a in r["alts"])]
    groups = {
        "all": recs,
        f"wall ≥ {WALL_SPLIT}": [r for r in recs if r["wall"] >= WALL_SPLIT],
        f"wall < {WALL_SPLIT}": [r for r in recs if r["wall"] < WALL_SPLIT],
    }
    table = []
    table_oracle = []
    for g, rs in groups.items():
        if len(rs) < 3:
            continue
        for m in methods:
            s = stats(rs, m)
            table.append(
                {
                    "group": f"{g} · {LABEL[m]}",
                    "method": m,
                    "stats": s,
                    "values": [s[c] for c, _ in COLUMNS],
                }
            )
            if m not in ("oracle", *POLICY_METHODS):
                s = stats(rs, m, "oracle")
                table_oracle.append(
                    {
                        "group": f"{g} · {LABEL[m]}",
                        "method": m,
                        "stats": s,
                        "values": [s[c] for c, _ in ORACLE_COLUMNS],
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
        "methods": methods,
        "columns": [label for _, label in COLUMNS],
        "table": table,
        "columns_oracle": [label.replace("play-out", "oracle") for _, label in ORACLE_COLUMNS],
        "table_oracle": table_oracle,
    }
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    def md(columns: list[tuple[str, str]], rows: list[dict[str, Any]], ref: str) -> str:
        lines = [
            "| draws | value | "
            + " | ".join(lb.replace("play-out", ref) for _, lb in columns[1:])
            + " |",
            "|" + "---|" * (len(columns) + 1),
        ]
        for row in rows:
            g, m = row["group"].split(" · ")
            vals = [f"{x:.2f}" if isinstance(x, float) else str(x) for x in row["values"][1:]]
            lines.append(f"| {g} ({row['stats']['draws']}) | {m} | " + " | ".join(vals) + " |")
        return "\n".join(lines) + "\n"

    text = res["note"] + "\n\nAgainst the play-out means:\n\n" + md(COLUMNS, table, "play-out")
    if table_oracle:
        text += "\nAgainst the oracle average (the same draws):\n\n" + md(
            ORACLE_COLUMNS, table_oracle, "oracle"
        )
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["run", "extend", "policy", "summary", "all"])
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
    if a.stage == "extend" or (a.stage == "all" and Path(drawluck.DISTILLED).exists()):
        extend(out)
    if a.stage in ("policy", "all"):
        policy(out)
    if a.stage in ("summary", "all"):
        summary(out)


if __name__ == "__main__":
    main()
