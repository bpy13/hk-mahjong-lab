"""Learning curve of the result head (study docs/study-results/2026-12-15-review-late.md).

The result head is a value head of the phone's shape on the frozen trunk, fitted first to the
critic at the real hidden tiles put on the scale of real results (the `calibrated` head of
experiments/value_real.py), then tuned on the real results of self-play hands (squared error
in points, rate 1e-4, best held-out epoch kept). Here the same tuning runs on the
first 1/16, 1/8, 1/4, 1/2 and all of the fitting hands of a stored run, and on wider heads from
scratch, and every head is scored on the same held-out hands against the hand's real result
(the player to act), by stage, as the gain over the distilled head through its curve.

usage: python value_curve.py <run folder> <code folder> <distilled head.pt> <out.json> <threads>
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

run, code, old_head, out_path, threads = (
    Path(sys.argv[1]),
    sys.argv[2],
    Path(sys.argv[3]),
    sys.argv[4],
    int(sys.argv[5]),
)
sys.path.insert(0, code)
import value_real as vr  # noqa: E402
from mahjong.rl import distill_value as dv  # noqa: E402

torch.set_num_threads(threads)
STAGES = ((0, 999), (0, 24), (24, 48), (48, 60), (60, 999))
data = dv.load_data(run)
z, meta, disc = data["z"], data["meta"], data["disc"]
fit, held = vr.split(meta)
ret = data["ret"].astype(np.float32)
hands_fit = np.unique(meta[fit, 0])
print(
    f"positions {len(meta)}, fitting {len(fit)} of {len(hands_fit)} hands, "
    f"held out {len(held)}; z {z.dtype}",
    flush=True,
)
zh = torch.from_numpy(z[held].astype(np.float32))
r_held = ret[held, 0].astype(np.float64)
d_held = disc[held]
hand_held = meta[held, 0]


def value0(head: torch.nn.Module) -> np.ndarray:
    head.eval()
    with torch.no_grad():
        got = torch.cat([vr.points_t(head(zh[lo : lo + 8192])) for lo in range(0, len(zh), 8192)])
    return got[:, 0].double().numpy()


def fit_head(rows: np.ndarray, hidden: int, init: Path | None, lr: float, epochs: int, tag: str):
    """value_real.train's loop on the rows given; the held-out hands pick the epoch."""
    torch.manual_seed(0)
    head = dv.ValueHead(z.shape[1], hidden)
    if init is not None:
        head.load_state_dict(dv.load_head(init).state_dict())
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    batch = 1024
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(len(rows) / batch))
    wh = torch.from_numpy(ret[held])

    def held_out() -> float:
        head.eval()
        with torch.no_grad():
            total = sum(
                F.mse_loss(vr.points_t(head(zh[lo : lo + 8192])), wh[lo : lo + 8192]).item()
                * len(zh[lo : lo + 8192])
                for lo in range(0, len(zh), 8192)
            )
        return total / len(zh)

    rng = np.random.default_rng(0)
    best = (
        (held_out(), {k: v.clone() for k, v in head.state_dict().items()}, 0)
        if init is not None
        else None
    )
    t0 = time.perf_counter()
    for epoch in range(epochs):
        head.train()
        perm = rng.permutation(len(rows))
        for lo in range(0, len(rows), batch):
            idx = np.sort(rows[perm[lo : lo + batch]])
            zb = torch.from_numpy(z[idx].astype(np.float32))
            step = F.mse_loss(vr.points_t(head(zb)), torch.from_numpy(ret[idx]))
            opt.zero_grad()
            step.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 100.0)
            opt.step()
            sched.step()
        h = held_out()
        if best is None or h < best[0]:
            best = (h, {k: v.clone() for k, v in head.state_dict().items()}, epoch + 1)
    head.load_state_dict(best[1])
    print(
        f"{tag}: best epoch {best[2]} of {epochs}, held out (four seats) {best[0]:.2f}, "
        f"{time.perf_counter() - t0:.0f} s",
        flush=True,
    )
    return head, best[2], best[0]


# The yardstick of value_real.measure: the distilled head through its curve (the curve is
# fitted on the fitting hands).
fit_result = ret[fit, 0].astype(np.float64)
uni = dv.load_head(old_head)
knots = vr.curve(vr.points(dv.predict(uni, z[fit])[:, 0]), fit_result)
base = vr.through(knots, vr.points(dv.predict(uni, z[held])[:, 0]))
hands_h = np.unique(hand_held)
where = {h: np.flatnonzero(hand_held == h) for h in hands_h}
rng = np.random.default_rng(20261215)
draws = [np.concatenate([where[h] for h in rng.choice(hands_h, len(hands_h))]) for _ in range(300)]


def gains(v: np.ndarray) -> dict:
    g = (base - r_held) ** 2 - (v - r_held) ** 2
    out = {}
    for lo, hi in STAGES:
        m = (d_held >= lo) & (d_held < hi)
        b = np.array([g[i][m[i]].mean() for i in draws])
        name = f"{lo}-{hi - 1}" if hi < 999 else f"{lo}+"
        out[name] = [
            float(g[m].mean()),
            float(np.quantile(b, 0.05)),
            float(np.quantile(b, 0.95)),
            float(((base - r_held) ** 2)[m].mean()),
        ]
    return out


rec = {
    "run": str(run),
    "fit_hands": int(len(hands_fit)),
    "held_out_positions": int(len(held)),
    "rows": [],
}
cal = run / "head-calibrated.pt"
plan = []
for part in (16, 8, 4, 2, 1):
    keep = hands_fit[: len(hands_fit) // part]
    rows = fit[np.isin(meta[fit, 0], keep)]
    plan.append(
        (
            f"tuned from the calibrated head, 1/{part} of the hands",
            rows,
            256,
            cal,
            1e-4,
            30,
            len(keep),
        )
    )
for hidden in (256, 1024):
    plan.append(
        (f"from scratch, {hidden} wide, all hands", fit, hidden, None, 1e-3, 30, len(hands_fit))
    )
plan.append(
    (
        "tuned from the calibrated head, all hands, rate 3e-4",
        fit,
        256,
        cal,
        3e-4,
        30,
        len(hands_fit),
    )
)
for tag, rows, hidden, init, lr, epochs, nh in plan:
    head, ep, ho = fit_head(rows, hidden, init, lr, epochs, tag)
    g = gains(value0(head))
    rec["rows"].append(
        {
            "tag": tag,
            "hands": int(nh),
            "positions": int(len(rows)),
            "hidden": hidden,
            "rate": lr,
            "best_epoch": ep,
            "held_out_four_seats": ho,
            "gain": g,
        }
    )
    print(
        "   gain over the distilled head through its curve [90 %], by stage: "
        + "; ".join(f"{k} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]" for k, v in g.items()),
        flush=True,
    )
    Path(out_path).write_text(json.dumps(rec, indent=1), encoding="utf-8")
for tag, p in (("stored result head (ft)", run / "head-ft.pt"), ("stored calibrated head", cal)):
    g = gains(value0(dv.load_head(p)))
    rec["rows"].append({"tag": tag, "gain": g})
    print(
        f"{tag}: " + "; ".join(f"{k} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]" for k, v in g.items()),
        flush=True,
    )
Path(out_path).write_text(json.dumps(rec, indent=1), encoding="utf-8")
print("done", flush=True)
