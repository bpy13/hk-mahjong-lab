"""A value head fitted to what really lay hidden, not to an average over uniform re-deals
(study `docs/study-results/2026-12-15-review-late.md`).

The phone's value head (`mahjong.rl.distill_value`, Task 40e) copies the checkpoint's critic
averaged over 16 **uniform** re-deals of what the player to act cannot see. A uniform re-deal
gives the other seats hands that the play so far would not have left them, so that average is
not the expected result given what the player saw. The hidden tiles of a self-play position
are themselves a fair draw of what the play allows. So three labels that need no sampler:

* `critic`: the critic read once at the **real** hidden tiles, in points. A least-squares fit
  on what the player sees gives its mean over the fair draws: Task 40e's label with the fair
  draw in the place of the uniform one.
* `result`: the hand's real result in points. Its mean given what the player saw is the value
  itself, with nothing of the critic in it; the label is much noisier.
* `calibrated`: the critic at the real hidden tiles put on the scale of real results (the
  mean real result given its value, a monotone curve). It keeps the critic's low noise and
  takes out its squashed scale; what the curve cannot mend of the critic's errors stays in.

Same hands (Task 40e's 5,000 and as many more as asked), same frozen trunk output, same head.
The fit is by squared error **in points** (`--loss points`): the critic was trained on the
squashed scale, and a squared error there would fit the mean of the squashed value, which is
not the squashed mean. `--loss log` is Task 40e's own fit, kept for the comparison.

    python experiments/value_real.py generate --out <dir> --old <task 40e data dir> --procs 6
    python experiments/value_real.py train --out <dir> --tag critic --label critic
    python experiments/value_real.py export --out <dir> --tag critic
    python experiments/value_real.py measure --out <dir> --old-head <task 40e head.pt>

`generate` writes, a chunk of hands, `z` (trunk output), `y` (the critic at the real hidden
tiles, log scale, four relative seats), `ret` (the hand's real result in points, four relative
seats), `y_uni` (Task 40e's label of the same position when `--old` holds it), `disc` (discards
made before the position) and `meta`. `measure` scores every head on the held-out hands against
the hand's real result: the mean squared error is smallest for the expected result given what
the player saw, whatever the luck of the hidden tiles. Each head is scored as it is and
**through its curve**: the mean real result given the head's value, a monotone fit on the
other hands. The curve takes the scale out of the comparison (Task 40e's head is on the
critic's squashed scale: the real result moves about two points for each point of its value).

**Branch pairs** (`generate --branches N`, `pairs`). The review reads positions that follow a
move the network may never play. Each hand is played once; at N of its decisions another
legal move is drawn evenly and the network plays that line to the end as well. Both lines are
recorded where the review would read them (the first time the player is to act after at least
4 and 8 discards) with the line's own result. `pairs` scores a head on the difference between
the two lines: its value at the other line's position less its value at the played line's,
against the difference of the two real results. Both lines share the real hands and the wall,
so much of the luck cancels. `train --more <dir>` adds such positions to a fit. `pairtune`
fits a head on the pairs themselves: the squared error of the difference between the two
lines, and of each line's own result so the levels stay.

    python experiments/value_real.py generate --out <dir> --seed0 1200000 --branches 8
    python experiments/value_real.py pairs --out <dir> --heads <dir with head-*.pt> ...
    python experiments/value_real.py pairtune --out <dir> --tag pt --start <head.pt>
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from mahjong import drawluck
from mahjong._core import HkState, net_inputs, play_to_end
from mahjong.rl import distill_value as dv
from mahjong.rl.cnn import VALUE_LEN, SuitCNN, export

#: Stages by discards made, as the review study's tables.
STAGES = ((0, 24), (24, 48), (48, 60), (60, 999))
#: Task 40e's hands: the first 5,000 seeds from `dv.SEED0`. Its head saw nine in ten of them.
OLD_HANDS = 5000
#: The review's reading rule: a line is read the first time its player is to act after at
#: least this many discards (the engine reads at 4; the study also tried 8 and 12).
DEPTHS = (4, 8)


def read_states(states: list[HkState]) -> tuple[np.ndarray, np.ndarray]:
    """The trunk output of each state (the player to act) and the critic at its real hidden
    tiles (log scale, four relative seats)."""
    critic = drawluck._critic(drawluck.CKPT)
    xb, ob, (inp, olen) = net_inputs(drawluck.NET, states)
    x = torch.from_numpy(np.frombuffer(xb, dtype="<f4").reshape(len(states), inp).copy())
    o = torch.from_numpy(np.frombuffer(ob, dtype="<f4").reshape(len(states), olen).copy())
    with torch.no_grad():
        z = torch.cat([critic.trunk(x[lo : lo + 256]) for lo in range(0, len(states), 256)])
        v, _ = critic.critics(z, o)
    y = dv.to_log(dv.to_points(v.double().numpy()).reshape(len(states), VALUE_LEN))
    return z.numpy().astype(np.float16), y.astype(np.float32)


def is_discard(state: HkState, action: int) -> bool:
    return state.phase() == "turn" and action < 34


def line_leaves(
    state: HkState, actions: list[int], seat: int, depths: tuple[int, ...] = DEPTHS
) -> tuple[list[tuple[int, HkState, int]], HkState]:
    """Walks `actions` from `state`. For each depth of `depths`: the state the first time
    `seat` is to act after at least that many discards (the review's reading rule; none when
    the hand ends first) and the discards made by then. Also the final state."""
    s = state.copy()
    out: list[tuple[int, HkState, int]] = []
    made, k = 0, 0
    for a in actions:
        while k < len(depths) and made >= depths[k] and s.current_player() == seat:
            out.append((depths[k], s.copy(), made))
            k += 1
        if is_discard(s, a):
            made += 1
        s.apply(a)
    return out, s


def branch_rows(seeds: range, branches: int) -> dict[str, np.ndarray]:
    """One chunk of branch pairs. Each hand is played once by the network. At `branches` of
    its decisions that have a choice (drawn with the seed) another legal move is drawn evenly
    and the network plays that line to the end. Rows are the positions the review would read
    on the line played (`side` 0) and on the other line (`side` 1), at each depth of `DEPTHS`,
    labelled as `chunk_rows` labels with the line's own result; `pair` names the decision.
    A row a pair: `b_pair`, `b_meta` (seed, action index, seat, phase, discards made before,
    legal moves, the action played, the other move) and `b_ret` (the player's result on the
    line played and on the other line; a line that ends before a depth has no row there)."""
    spec = drawluck.net_spec(drawluck.NET, 1.0)
    states, meta, ret, disc, pair, side, depth = [], [], [], [], [], [], []
    b_pair, b_meta, b_ret = [], [], []
    for seed in seeds:
        hand = drawluck.Hand({"kind": "seed", "seed": seed}, {}, spec)
        hand.actions = list(play_to_end(hand.start(), spec, seed))
        played = hand.states()
        before = np.cumsum(
            [0] + [is_discard(s, a) for s, a in zip(played[:-1], hand.actions, strict=True)]
        )
        spots = [
            i
            for i, s in enumerate(played[:-1])
            if s.current_player() is not None and len(s.legal_actions()) > 1
        ]
        rng = np.random.default_rng(seed)
        picked = sorted(rng.choice(spots, size=min(branches, len(spots)), replace=False).tolist())
        for b, i in enumerate(picked):
            root = played[i]
            seat = root.current_player()
            assert seat is not None
            legal = root.legal_actions()
            others = [a for a in legal if a != hand.actions[i]]
            move = others[int(rng.integers(len(others)))]
            name = seed * 64 + b
            results = []
            for which, first in enumerate((hand.actions[i], move)):
                start = root.copy()
                start.apply(first)
                if which == 0:
                    tail = hand.actions[i + 1 :]
                else:
                    tail = [] if start.is_terminal() else list(play_to_end(start, spec, name + 1))
                leaves, last = line_leaves(start, tail, seat)
                deltas = last.result()["deltas"]
                results.append(deltas[seat])
                for d, leaf, made in leaves:
                    states.append(leaf)
                    wall = leaf.observation(0)["wall_remaining"]
                    meta.append((seed, i, seat, dv.PHASES[leaf.phase()], wall))
                    ret.append([deltas[(seat + j) % 4] for j in range(4)])
                    disc.append(int(before[i]) + int(is_discard(root, first)) + made)
                    pair.append(name)
                    side.append(which)
                    depth.append(d)
            b_pair.append(name)
            b_meta.append(
                (
                    seed,
                    i,
                    seat,
                    dv.PHASES[root.phase()],
                    int(before[i]),
                    len(legal),
                    hand.actions[i],
                    move,
                )
            )
            b_ret.append(results)
    z, y = read_states(states)
    return {
        "z": z,
        "y": y,
        "ret": np.asarray(ret, dtype=np.float32),
        "disc": np.asarray(disc, dtype=np.int32),
        "meta": np.asarray(meta, dtype=np.int32),
        "noise": np.zeros(len(states), dtype=np.float32),
        "y_uni": np.full((len(states), VALUE_LEN), np.nan, dtype=np.float32),
        "pair": np.asarray(pair, dtype=np.int64),
        "side": np.asarray(side, dtype=np.int8),
        "depth": np.asarray(depth, dtype=np.int8),
        "b_pair": np.asarray(b_pair, dtype=np.int64),
        "b_meta": np.asarray(b_meta, dtype=np.int32),
        "b_ret": np.asarray(b_ret, dtype=np.float32),
    }


def chunk_rows(seeds: range, old: Path | None, index: int, every: int = 1) -> dict[str, np.ndarray]:
    """One chunk: the decision positions of the hands `seeds`, labelled at the real tiles.
    With `every` above 1 a hand keeps one decision in `every` (which ones turns with the
    seed), so many hands fit in memory; `step` still counts every decision."""
    spec = drawluck.net_spec(drawluck.NET, 1.0)
    states, meta, ret, disc = [], [], [], []
    for seed in seeds:
        hand = drawluck.Hand({"kind": "seed", "seed": seed}, {}, spec)
        hand.actions = list(play_to_end(hand.start(), spec, seed))
        played = hand.states()
        deltas = played[-1].result()["deltas"]
        made, step = 0, 0
        for i, s in enumerate(played[:-1]):
            seat = s.current_player()
            if seat is not None:
                if (step + seed) % every == 0:
                    states.append(s)
                    wall = s.observation(0)["wall_remaining"]
                    meta.append((seed, step, seat, dv.PHASES[s.phase()], wall))
                    ret.append([deltas[(seat + j) % 4] for j in range(4)])
                    disc.append(made)
                step += 1
            if s.phase() == "turn" and hand.actions[i] < 34:
                made += 1
    z, y = read_states(states)
    out = {
        "z": z,
        "y": y,
        "ret": np.asarray(ret, dtype=np.float32),
        "disc": np.asarray(disc, dtype=np.int32),
        "meta": np.asarray(meta, dtype=np.int32),
        "noise": np.zeros(len(states), dtype=np.float32),
    }
    y_uni = np.full((len(states), VALUE_LEN), np.nan, dtype=np.float32)
    if old is not None and (old / f"chunk-{index:04d}.npz").exists():
        prev = np.load(old / f"chunk-{index:04d}.npz")
        if prev["meta"].shape == out["meta"].shape and np.array_equal(prev["meta"], out["meta"]):
            y_uni = prev["y"].astype(np.float32)
    out["y_uni"] = y_uni
    return out


def make_chunk(job: tuple[str, int, int, int, int, str | None, int, int]) -> str:
    out, index, seed0, chunk, hands, old, every, branches = job
    path = Path(out) / "data" / f"chunk-{index:04d}.npz"
    if path.exists():
        return f"chunk {index}: already there"
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    seeds = range(seed0 + index * chunk, seed0 + min(hands, (index + 1) * chunk))
    if branches:
        arrays = branch_rows(seeds, branches)
    else:
        arrays = chunk_rows(seeds, Path(old) if old else None, index, every)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)  # type: ignore[arg-type]
    tmp.replace(path)
    same = int(np.isfinite(arrays["y_uni"][:, 0]).sum())
    return (
        f"{time.strftime('%H:%M:%S')} chunk {index}: hands {seeds.start}-{seeds.stop - 1}, "
        f"{len(arrays['y'])} positions, {same} with Task 40e's label, "
        f"{time.perf_counter() - t0:.0f} s"
    )


def generate(
    out: Path,
    hands: int,
    chunk: int,
    seed0: int,
    old: str | None,
    procs: int,
    every: int = 1,
    branches: int = 0,
) -> None:
    (out / "data").mkdir(parents=True, exist_ok=True)
    note = {"hands": hands, "chunk": chunk, "seed0": seed0, "label": "real", "old": old}
    note = {**note, "every": every, "branches": branches}
    (out / "data" / "meta.json").write_text(json.dumps(note), encoding="utf-8")
    jobs = [
        (str(out), c, seed0, chunk, hands, old, every, branches)
        for c in range(math.ceil(hands / chunk))
    ]
    with mp.get_context("spawn").Pool(procs) as pool:
        for line in pool.imap_unordered(make_chunk, jobs):
            print(line, flush=True)


#: What a fit reads of a position.
ROW_KEYS = ("z", "y", "ret", "disc", "meta", "noise", "y_uni")


def load(out: Path, more: list[Path] | None = None) -> dict[str, np.ndarray]:
    """The positions of `out` and of every folder of `more`, one after the other."""
    parts = [dv.load_data(p) for p in (out, *(more or []))]
    if len(parts) == 1:
        return parts[0]
    return {k: np.concatenate([p[k] for p in parts]) for k in ROW_KEYS}


def points(y: np.ndarray) -> np.ndarray:
    return dv.to_points(y.astype(np.float64))


def points_t(y: torch.Tensor) -> torch.Tensor:
    """`dv.to_points` on a tensor (the value scale -> points)."""
    return torch.sign(y) * dv.LOG_SCALE * torch.expm1(torch.abs(y))


def split(meta: np.ndarray, seed0: int = dv.SEED0) -> tuple[np.ndarray, np.ndarray]:
    """Rows to fit on and rows held out, whole hands to one side. Task 40e's hands are split
    as Task 40e split them, so no held-out hand was seen by its head either; the later hands
    are split the same way on their own."""
    first = meta[:, 0] < seed0 + OLD_HANDS
    fit, held = [], []
    for rows in (np.flatnonzero(first), np.flatnonzero(~first)):
        if len(rows):
            a, b = dv.split_by_hand(meta[rows], 0.1, seed=0)
            fit.append(rows[a])
            held.append(rows[b])
    return np.concatenate(fit), np.concatenate(held)


def targets(data: dict[str, np.ndarray], label: str, fit: np.ndarray) -> np.ndarray:
    """The label in points, four relative seats. `calibrated` is the critic at the real tiles
    put on the scale of real results: the mean real result given its value, one monotone
    curve for the four seats, fitted on the rows `fit` alone."""
    result = data["ret"].astype(np.float64)
    if label == "result":
        return result
    value = points(data["y"])
    if label == "critic":
        return value
    knots = curve(value[fit].ravel(), result[fit].ravel(), bins=200)
    return through(knots, value.ravel()).reshape(value.shape)


def train(
    out: Path,
    tag: str,
    label: str,
    loss: str,
    epochs: int,
    hidden: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch: int = 1024,
    init: str | None = None,
    last_only: bool = False,
    more: list[Path] | None = None,
) -> dict[str, Any]:
    """Task 40e's fit (`dv.train`: Adam, cosine rate, the best held-out epoch kept) with the
    label and the scale of the squared error to choose. With `init` the fit starts from
    `head-<init>.pt` (which is kept if no epoch beats it on the held-out hands); `last_only`
    then moves the last layer alone. `more` names other data folders whose positions join the
    fit (branch pairs, say), split by hand the same way. Writes `head-<tag>.pt` and
    `train-<tag>.json`."""
    data = load(out, more)
    z, meta = data["z"], data["meta"]
    tr, ho = split(meta)
    pts = targets(data, label, tr)
    torch.manual_seed(0)
    head = dv.ValueHead(z.shape[1], hidden)
    if init:
        head.load_state_dict(dv.load_head(out / f"head-{init}.pt").state_dict())
    moved = list(head.value2.parameters()) if last_only else list(head.parameters())
    opt = torch.optim.AdamW(moved, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(len(tr) / batch))
    zt = torch.from_numpy(z[tr].astype(np.float32))
    zh = torch.from_numpy(z[ho].astype(np.float32))
    want = torch.from_numpy((dv.to_log(pts) if loss == "log" else pts).astype(np.float32))
    wt, wh = want[tr], want[ho]

    def err(rows: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        got = head(rows)
        return F.mse_loss(got if loss == "log" else points_t(got), goal)

    def held_out() -> float:
        head.eval()
        with torch.no_grad():
            total = sum(
                err(zh[lo : lo + 8192], wh[lo : lo + 8192]).item() * len(zh[lo : lo + 8192])
                for lo in range(0, len(zh), 8192)
            )
        return total / len(zh)

    rng = np.random.default_rng(0)
    best: tuple[float, dict[str, torch.Tensor], int] | None = None
    history = []
    if init:
        best = (held_out(), {k: v.clone() for k, v in head.state_dict().items()}, 0)
        history.append({"epoch": 0, "fit": None, "held_out": best[0]})
        print(f"{tag} starts from {init}: held out {best[0]:.4f}")
    t0 = time.perf_counter()
    for epoch in range(epochs):
        head.train()
        perm = torch.from_numpy(rng.permutation(len(tr)))
        total = 0.0
        for lo in range(0, len(tr), batch):
            idx = perm[lo : lo + batch]
            step = err(zt[idx], wt[idx])
            opt.zero_grad()
            step.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 100.0 if loss == "points" else 10.0)
            opt.step()
            sched.step()
            total += step.item() * len(idx)
        held = held_out()
        history.append({"epoch": epoch + 1, "fit": total / len(tr), "held_out": held})
        if best is None or held < best[0]:
            best = (held, {k: v.clone() for k, v in head.state_dict().items()}, epoch + 1)
        print(f"{tag} epoch {epoch + 1}: fit {total / len(tr):.4f}, held out {held:.4f}")
    assert best is not None
    head.load_state_dict(best[1])
    rec = {
        "tag": tag,
        "label": label,
        "loss": loss,
        "init": init,
        "last_only": last_only,
        "more": [str(p) for p in more or []],
        "rate": lr,
        "hidden": hidden,
        "positions": int(len(meta)),
        "hands": int(len(np.unique(meta[:, 0]))),
        "fit_positions": int(len(tr)),
        "held_out_positions": int(len(ho)),
        "epochs": epochs,
        "best_epoch": best[2],
        "best_held_out": best[0],
        "seconds": time.perf_counter() - t0,
        "history": history,
    }
    torch.save(
        {"hidden": hidden, "merge": int(z.shape[1]), "state": head.state_dict()},
        out / f"head-{tag}.pt",
    )
    (out / f"train-{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "history"}))
    return rec


def export_head(out: Path, tag: str) -> Path:
    """`value-real-<tag>.mjnn`: the checkpoint with `head-<tag>.pt` as its value head (the
    policy tensors unchanged, as `dv.export_head`)."""
    net = dv.with_head(SuitCNN.load(Path(drawluck.CKPT)), dv.load_head(out / f"head-{tag}.pt"))
    path = out / f"value-real-{tag}.mjnn"
    size = export(net, path)
    print(f"{path}: {size / 1e6:.2f} MB")
    return path


def curve(value: np.ndarray, result: np.ndarray, bins: int = 100) -> tuple[np.ndarray, ...]:
    """Knots of the mean result given a head's value: equal-count bins, made non-decreasing by
    pooling neighbours that fall (the pool-adjacent-violators fit)."""
    order = np.argsort(value)
    cuts = np.array_split(order, bins)
    pools = [[value[c].mean(), result[c].mean(), float(len(c))] for c in cuts]
    done: list[list[float]] = []
    for pool in pools:
        done.append(pool)
        while len(done) > 1 and done[-2][1] > done[-1][1]:
            a, b = done[-2], done[-1]
            w = a[2] + b[2]
            done[-2:] = [[(a[0] * a[2] + b[0] * b[2]) / w, (a[1] * a[2] + b[1] * b[2]) / w, w]]
    slope = float(np.cov(value, result)[0, 1] / value.var())
    return np.array([p[0] for p in done]), np.array([p[1] for p in done]), np.array([slope])


def through(knots: tuple[np.ndarray, ...], value: np.ndarray) -> np.ndarray:
    """`value` through the curve; beyond its ends a straight line of the overall slope."""
    kx, ky, slope = knots
    out = np.interp(value, kx, ky)
    lo, hi = value < kx[0], value > kx[-1]
    out[lo] = ky[0] + slope[0] * (value[lo] - kx[0])
    out[hi] = ky[-1] + slope[0] * (value[hi] - kx[-1])
    return out


def measure(out: Path, old_head: Path, boot: int = 400) -> dict[str, Any]:
    """Every head on the held-out hands against the hand's real result (the player to act,
    points), by stage; ranges from redrawing whole hands. Each head as it is and through its
    curve (`<head>_curve`); `gain` is the mean squared error of the uniform head through its
    curve less the head's."""
    data = dv.load_data(out)
    z, meta, disc = data["z"], data["meta"], data["disc"]
    fit, held = split(meta)
    heads = {"uniform": old_head, **{p.stem[5:]: p for p in sorted(out.glob("head-*.pt"))}}
    value, slopes = {}, {}
    fit_result = data["ret"][fit, 0].astype(np.float64)
    for k, p in heads.items():
        head = dv.load_head(p)
        value[k] = points(dv.predict(head, z[held])[:, 0])
        knots = curve(points(dv.predict(head, z[fit])[:, 0]), fit_result)
        value[f"{k}_curve"] = through(knots, value[k])
        slopes[k] = float(knots[2][0])
    y_real, y_uni = points(data["y"][held, 0]), points(data["y_uni"][held, 0])
    r, d, hand = data["ret"][held, 0].astype(np.float64), disc[held], meta[held, 0]
    hands = np.unique(hand)
    where = {h: np.flatnonzero(hand == h) for h in hands}
    rng = np.random.default_rng(20261215)
    draws = [np.concatenate([where[h] for h in rng.choice(hands, len(hands))]) for _ in range(boot)]
    rows = []
    for lo, hi in ((0, 999), *STAGES):
        m = (d >= lo) & (d < hi)
        row: dict[str, Any] = {
            "discards": f"{lo}-{hi - 1}" if hi < 999 else f"{lo}+",
            "positions": int(m.sum()),
            "result_sd": float(r[m].std()),
            "uniform_label_less_result": (
                float(np.nanmean((y_uni - r)[m])) if np.isfinite(y_uni[m]).any() else None
            ),
            "critic_at_real_tiles_less_result": float((y_real - r)[m].mean()),
            "critic_at_real_tiles_mse": float(((y_real - r) ** 2)[m].mean()),
        }
        for k, v in value.items():
            row[f"{k}_less_result"] = float((v - r)[m].mean())
            row[f"{k}_mse"] = float(((v - r) ** 2)[m].mean())
            if k != "uniform_curve":
                base = value["uniform_curve"]
                gain = (base - r) ** 2 - (v - r) ** 2
                b = np.array([gain[i][m[i]].mean() for i in draws])
                row[f"{k}_gain"] = float(gain[m].mean())
                row[f"{k}_gain_90"] = [float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))]
                row[f"{k}_apart_rms"] = float(np.sqrt(((base - v) ** 2)[m].mean()))
        rows.append(row)
    rec = {
        "held_out_hands": len(hands),
        "held_out_positions": len(held),
        "result_per_point_of_value": slopes,
        "by_stage": rows,
    }
    (out / "measure.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for row in rows:
        print(json.dumps(row))
    return rec


def pair_rows(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The branch pairs with a position on both lines at the same depth: the row of the line
    played and the row of the other line."""
    key = data["pair"].astype(np.int64) * 16 + data["depth"]
    played = np.flatnonzero(data["side"] == 0)
    other = np.flatnonzero(data["side"] == 1)
    _, a, b = np.intersect1d(key[played], key[other], return_indices=True)
    return played[a], other[b]


def pairtune(
    out: Path,
    tag: str,
    start: Path,
    epochs: int,
    lr: float = 1e-4,
    level: float = 0.5,
    last_only: bool = False,
    weight_decay: float = 1e-4,
    batch: int = 512,
) -> dict[str, Any]:
    """Fits the head `start` on the branch pairs of `out` (nine hands in ten; the best epoch
    on the others is kept, the start itself when no epoch beats it). The error of a pair is
    the squared error, in points, of the head's difference between the two lines against the
    difference of the two real results (the player who chose), plus `level` times the mean
    squared error of both positions against their own line's result (four seats), so the
    levels stay. `last_only` moves the last layer alone. Writes `head-<tag>.pt` and
    `train-<tag>.json`."""
    data = dv.load_data(out)
    tr, ho = split(data["meta"])
    played, other = pair_rows(data)
    fit_row = np.zeros(len(data["meta"]), dtype=bool)
    fit_row[tr] = True
    in_fit = fit_row[played]
    z = torch.from_numpy(data["z"].astype(np.float32))
    ret = torch.from_numpy(data["ret"].astype(np.float32))
    torch.manual_seed(0)
    head = dv.load_head(start)
    moved = list(head.value2.parameters()) if last_only else list(head.parameters())
    opt = torch.optim.AdamW(moved, lr=lr, weight_decay=weight_decay)
    fa, fb = torch.from_numpy(played[in_fit]), torch.from_numpy(other[in_fit])
    ha, hb = torch.from_numpy(played[~in_fit]), torch.from_numpy(other[~in_fit])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(len(fa) / batch))

    def err(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        va, vb = points_t(head(z[a])), points_t(head(z[b]))
        apart = F.mse_loss(vb[:, 0] - va[:, 0], ret[b, 0] - ret[a, 0])
        own = (F.mse_loss(va, ret[a]) + F.mse_loss(vb, ret[b])) / 2
        return apart, own

    def held_out() -> tuple[float, float]:
        head.eval()
        with torch.no_grad():
            apart, own = err(ha, hb)
        return apart.item(), own.item()

    rng = np.random.default_rng(0)
    first = held_out()
    best = (first[0] + level * first[1], {k: v.clone() for k, v in head.state_dict().items()}, 0)
    history: list[dict[str, Any]] = [
        {"epoch": 0, "held_out_pairs": first[0], "held_out_own": first[1]}
    ]
    print(f"{tag} starts from {start}: held out pairs {first[0]:.2f}, own {first[1]:.2f}")
    t0 = time.perf_counter()
    for epoch in range(epochs):
        head.train()
        perm = torch.from_numpy(rng.permutation(len(fa)))
        total = 0.0
        for lo in range(0, len(fa), batch):
            idx = perm[lo : lo + batch]
            apart, own = err(fa[idx], fb[idx])
            step = apart + level * own
            opt.zero_grad()
            step.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 100.0)
            opt.step()
            sched.step()
            total += apart.item() * len(idx)
        held = held_out()
        history.append(
            {
                "epoch": epoch + 1,
                "fit_pairs": total / len(fa),
                "held_out_pairs": held[0],
                "held_out_own": held[1],
            }
        )
        if held[0] + level * held[1] < best[0]:
            best = (
                held[0] + level * held[1],
                {k: v.clone() for k, v in head.state_dict().items()},
                epoch + 1,
            )
        print(
            f"{tag} epoch {epoch + 1}: fit pairs {total / len(fa):.2f}, "
            f"held out pairs {held[0]:.2f}, own {held[1]:.2f}"
        )
    head.load_state_dict(best[1])
    rec = {
        "tag": tag,
        "start": str(start),
        "rate": lr,
        "level": level,
        "last_only": last_only,
        "fit_pairs": int(len(fa)),
        "held_out_pairs": int(len(ha)),
        "epochs": epochs,
        "best_epoch": best[2],
        "seconds": time.perf_counter() - t0,
        "history": history,
    }
    merge = int(data["z"].shape[1])
    hidden = int(head.value1.out_features)
    torch.save(
        {"hidden": hidden, "merge": merge, "state": head.state_dict()}, out / f"head-{tag}.pt"
    )
    (out / f"train-{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "history"}))
    return rec


def pairs(
    out: Path, heads: dict[str, Path], curve_data: Path | None, boot: int = 400
) -> dict[str, Any]:
    """Every head on the branch pairs of `out`: the head's reading of the other line less its
    reading of the line played, against the difference of the two real results (the player
    who chose). A line's reading is the head's value at the position the review would read,
    or the line's real result when the hand ended first (as in the review). Pairs with no
    position on either line are left out. Each head as it is and, with `curve_data`, through
    its curve (fitted on that folder's held-out hands). `gain` is the mean squared error of
    the first head less the head's, ranges from redrawing whole hands; `stated` is the part
    of the real differences' mean square the head states at its best multiplier."""
    data = dv.load_data(out)
    z, pair, side, depth = data["z"], data["pair"], data["side"], data["depth"]
    b_pair, b_meta, b_ret = data["b_pair"], data["b_meta"], data["b_ret"].astype(np.float64)
    where = {int(p): j for j, p in enumerate(b_pair)}
    row_pair = np.array([where[int(p)] for p in pair])
    real = b_ret[:, 1] - b_ret[:, 0]
    fit = None
    if curve_data is not None:
        fit = dv.load_data(curve_data)
        held = split(fit["meta"])[1]
        fit = {"z": fit["z"][held], "ret": fit["ret"][held, 0].astype(np.float64)}
    value = {}
    for k, p in heads.items():
        head = dv.load_head(p)
        value[k] = points(dv.predict(head, z)[:, 0])
        if fit is not None:
            knots = curve(points(dv.predict(head, fit["z"])[:, 0]), fit["ret"])
            value[f"{k}_curve"] = through(knots, value[k])
    hand = b_meta[:, 0]
    hands = np.unique(hand)
    of_hand = {h: np.flatnonzero(hand == h) for h in hands}
    rng = np.random.default_rng(20261215)
    draws = [
        np.concatenate([of_hand[h] for h in rng.choice(hands, len(hands))]) for _ in range(boot)
    ]
    made = b_meta[:, 4]
    turn = b_meta[:, 3] == dv.PHASES["turn"]
    rows = []
    for d in sorted(set(depth.tolist())):
        at = depth == d
        seen = np.zeros(len(b_pair), dtype=bool)
        seen[row_pair[at]] = True
        diff = {}
        for k, v in value.items():
            reading = b_ret.copy()
            reading[row_pair[at], side[at]] = v[at]
            diff[k] = reading[:, 1] - reading[:, 0]
        first = next(iter(diff))
        groups = [("all", seen), ("discards", seen & turn), ("other choices", seen & ~turn)]
        groups += [
            (f"{lo}-{hi - 1}" if hi < 999 else f"{lo}+", seen & (made >= lo) & (made < hi))
            for lo, hi in STAGES
        ]
        for title, m in groups:
            row: dict[str, Any] = {
                "depth": int(d),
                "pairs": title,
                "count": int(m.sum()),
                "real_mean_square": float((real[m] ** 2).mean()),
            }
            for k, v in diff.items():
                err = (real - v) ** 2
                row[f"{k}_mse"] = float(err[m].mean())
                row[f"{k}_slope"] = float((real[m] * v[m]).sum() / (v[m] ** 2).sum())
                row[f"{k}_stated"] = float(
                    (real[m] * v[m]).sum() ** 2 / (v[m] ** 2).sum() / (real[m] ** 2).sum()
                )
                if k != first:
                    gain = (real - diff[first]) ** 2 - err
                    b = np.array([gain[i][m[i]].mean() for i in draws])
                    row[f"{k}_gain"] = float(gain[m].mean())
                    row[f"{k}_gain_90"] = [float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))]
            rows.append(row)
    rec = {"pairs": int(len(b_pair)), "hands": int(len(hands)), "heads": list(value), "rows": rows}
    (out / "pairs.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for row in rows:
        print(json.dumps(row))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    stages = ["generate", "train", "export", "measure", "pairs", "pairtune"]
    ap.add_argument("stage", choices=stages)
    ap.add_argument("--out", required=True)
    ap.add_argument("--old", default=None, help="Task 40e's data folder (its labels are kept)")
    ap.add_argument("--old-head", default=None, help="Task 40e's head.pt")
    ap.add_argument("--hands", type=int, default=OLD_HANDS)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=dv.SEED0)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--every", type=int, default=1, help="keep one decision in this many")
    ap.add_argument("--branches", type=int, default=0, help="generate branch pairs: a hand")
    ap.add_argument("--more", default=None, help="train: more data folders, comma-separated")
    ap.add_argument("--heads", default=None, help="pairs: name=head.pt or a folder, commas")
    ap.add_argument("--curve-data", default=None, help="pairs: positions to fit the curves on")
    ap.add_argument("--start", default=None, help="pairtune: the head.pt the fit starts from")
    ap.add_argument("--level", type=float, default=0.5, help="pairtune: weight of the own results")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tag", default="critic")
    ap.add_argument("--label", choices=["critic", "result", "calibrated"], default="critic")
    ap.add_argument("--loss", choices=["points", "log"], default="points")
    ap.add_argument("--init", default=None, help="start the fit from head-<init>.pt")
    ap.add_argument("--last-only", action="store_true", help="with --init: move the last layer")
    ap.add_argument("--rate", type=float, default=1e-3)
    a = ap.parse_args()
    out = Path(a.out)
    torch.set_num_threads(a.threads)
    if a.stage == "generate":
        generate(out, a.hands, a.chunk, a.seed0, a.old, a.procs, a.every, a.branches)
    elif a.stage == "train":
        more = [Path(p) for p in a.more.split(",")] if a.more else None
        train(
            out,
            a.tag,
            a.label,
            a.loss,
            a.epochs,
            lr=a.rate,
            init=a.init,
            last_only=a.last_only,
            more=more,
        )
    elif a.stage == "pairtune":
        pairtune(out, a.tag, Path(a.start), a.epochs, a.rate, a.level, a.last_only)
    elif a.stage == "pairs":
        heads: dict[str, Path] = {}
        for item in (a.heads or "").split(","):
            if "=" in item:
                name, _, path = item.partition("=")
                heads[name] = Path(path)
            elif item:
                heads.update(
                    {
                        f"{Path(item).name}:{p.stem[5:]}": p
                        for p in sorted(Path(item).glob("head-*.pt"))
                    }
                )
        pairs(out, heads, Path(a.curve_data) if a.curve_data else None)
    elif a.stage == "export":
        export_head(out, a.tag)
    else:
        measure(out, Path(a.old_head))


if __name__ == "__main__":
    main()
