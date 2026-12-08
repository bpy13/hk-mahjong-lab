"""A visible-only value head taught to match the oracle critic's averaged value (plan
2026-11-16 Task 40e).

The owner, 2026-12-02, on the draw-luck page: "oracle is clearly better than heads". The hour-72
run (``runs/luckless48``) trained its value head with an oracle input (opponents' hands and
the next wall tiles); the exported ``final.mjnn`` drops that input, so the head the phone runs
(**old head**) works without an input it was trained with. The **oracle** value, the
checkpoint's critic with its oracle input averaged over re-deals of the hidden tiles, is
better but needs the PyTorch checkpoint and K forward passes a position: too slow for a phone.

This module **distils** the oracle average into a head the phone can run:

1. :func:`generate`: self-play hands of the hour-72 network (temperature 1 at every seat, as
   in its training) give decision positions; for each, from the player to act's view, the
   trunk output ``z`` (:meth:`SuitCNN.trunk`, 512 values, the visible input only) and the
   **label**: the oracle critic's four-seat value averaged over ``k`` uniform re-deals of
   everything hidden from that player (:func:`mahjong.drawluck.oracle_values`' method),
   stored on the network's log scale (``sign(p) * ln(1 + |p| / 8)`` of the mean points, so
   that the exported head's points equal the oracle's mean points when the fit is exact).
   The label's noise is measured as the SD of the mean over the ``k`` re-deals.
2. :func:`train`: fits a new value head (``value1``, ``value2``: the same two dense layers as
   the exported head, zero-sum over the four relative seats) on the cached ``z`` by mean
   squared error on the log scale, hands held out for the score. The **trunk is frozen**:
   the policy and target heads read the same trunk, so fine-tuning it would change the
   policy (the plan keeps it unchanged) and a second trunk would double the phone cost. The
   old head is the same function class on the same ``z``, so the new head costs the phone
   exactly what the old one does.
3. :func:`export_head`: ``final.pt`` with the new ``value1``/``value2`` written as MJNN
   version 3 (:func:`mahjong.rl.cnn.export`): the policy tensors are byte-identical to
   ``final.mjnn``; Rust and wasm read ``value_hidden`` from the file.

    python -m mahjong.rl.distill_value generate --out runs/p13_distill --hands 5000
    python -m mahjong.rl.distill_value train --out runs/p13_distill --hidden 256
    python -m mahjong.rl.distill_value export --out runs/p13_distill
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mahjong import drawluck
from mahjong._core import HkState, net_inputs, play_to_end
from mahjong.rl.cnn import VALUE_LEN, SuitCNN, export

ROOT = Path(__file__).resolve().parents[3]
#: Where the data, the fitted head and the exported network live.
OUT = ROOT / "runs" / "p13_distill"
#: The exported network with the distilled head (the policy of ``final.mjnn`` unchanged).
MJNN_NAME = "value-distilled.mjnn"
LOG_SCALE = drawluck.VALUE_LOG_SCALE
#: Phase codes kept with each position.
PHASES = {"turn": 0, "claim": 1, "rob": 2, "flower": 3}
#: Seeds of the training hands start here: far from the study's hands (seeds 0, 1, ...).
SEED0 = 1_000_000


def to_log(points: np.ndarray) -> np.ndarray:
    """Points -> the network's value scale (``sign(p) * ln(1 + |p| / 8)``)."""
    return np.sign(points) * np.log1p(np.abs(points) / LOG_SCALE)


def to_points(y: np.ndarray) -> np.ndarray:
    """The network's value scale -> points (the inverse of :func:`to_log`)."""
    return np.sign(y) * LOG_SCALE * np.expm1(np.abs(y))


# ---------------------------------------------------------------------------
# 1. Positions and labels


def hand_states(seed: int, spec: str, rules: dict[str, Any] | None = None) -> list[HkState]:
    """Every decision state of hand ``seed`` played by ``spec`` at every seat (the player to
    act is defined; the final state is left out)."""
    hand = drawluck.Hand({"kind": "seed", "seed": seed}, dict(rules or {}), spec)
    hand.actions = list(play_to_end(hand.start(), spec, seed))
    return [s for s in hand.states() if s.current_player() is not None]


def mover(state: HkState) -> int:
    """The player to act (the hand is not over)."""
    seat = state.current_player()
    if seat is None:
        raise ValueError("the hand is over")
    return seat


def label_states(
    states: list[HkState], k: int, seed: int, net: str = drawluck.NET, ckpt: str = drawluck.CKPT
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``z`` (n, merge) float32, the label ``y`` (n, 4) on the log scale (the oracle critic's
    points averaged over ``k`` re-deals of what the player to act cannot see, seeds
    ``seed .. seed + k - 1``), and the label's noise: the SD of that mean, in points, for the
    player to act (n,)."""
    critic = drawluck._critic(ckpt)
    xb, _, (inp, olen) = net_inputs(net, states)
    x = torch.from_numpy(np.frombuffer(xb, dtype="<f4").reshape(len(states), inp).copy())
    rows = [s.determinize(mover(s), seed + j) for s in states for j in range(k)]
    _, ob, _ = net_inputs(net, rows)
    o = torch.from_numpy(np.frombuffer(ob, dtype="<f4").reshape(len(rows), olen).copy())
    with torch.no_grad():
        z = torch.cat([critic.trunk(x[lo : lo + 256]) for lo in range(0, len(states), 256)])
        v, _ = critic.critics(z.repeat_interleave(k, dim=0), o)
    pts = to_points(v.double().numpy()).reshape(len(states), k, VALUE_LEN)
    mean = pts.mean(1)
    noise = pts[:, :, 0].std(1, ddof=1) / math.sqrt(k) if k > 1 else np.zeros(len(states))
    return z.numpy().astype(np.float32), to_log(mean).astype(np.float32), noise.astype(np.float32)


def generate_chunk(
    seeds: range, k: int, temperature: float | None = 1.0, net: str = drawluck.NET
) -> dict[str, np.ndarray]:
    """Positions and labels of the hands ``seeds``: ``z`` float16, ``y`` float32 (log scale),
    ``noise`` float32 (points), ``meta`` int32 ``(hand seed, step, seat, phase, wall)``."""
    spec = drawluck.net_spec(net, temperature)
    states: list[HkState] = []
    meta: list[tuple[int, int, int, int, int]] = []
    for seed in seeds:
        for i, s in enumerate(hand_states(seed, spec)):
            states.append(s)
            meta.append((seed, i, mover(s), PHASES[s.phase()], s.observation(0)["wall_remaining"]))
    z, y, noise = label_states(states, k, seeds.start * 1000, net)
    return {
        "z": z.astype(np.float16),
        "y": y,
        "noise": noise,
        "meta": np.asarray(meta, dtype=np.int32),
    }


def generate(
    out: Path = OUT,
    hands: int = 5000,
    chunk: int = 100,
    k: int = 16,
    seed0: int = SEED0,
    temperature: float | None = 1.0,
) -> None:
    """Writes ``out/data/chunk-<i>.npz`` for every ``chunk`` hands (resumable: a chunk already
    there is skipped) and ``out/data/meta.json``."""
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "meta.json").write_text(
        json.dumps(
            {"hands": hands, "chunk": chunk, "k": k, "seed0": seed0, "temperature": temperature}
        ),
        encoding="utf-8",
    )
    for c in range(math.ceil(hands / chunk)):
        path = data / f"chunk-{c:04d}.npz"
        if path.exists():
            continue
        t0 = time.perf_counter()
        seeds = range(seed0 + c * chunk, seed0 + min(hands, (c + 1) * chunk))
        arrays = generate_chunk(seeds, k, temperature)
        np.savez(path, **arrays)  # type: ignore[arg-type]
        print(
            f"{time.strftime('%H:%M:%S')} chunk {c}: hands {seeds.start}-{seeds.stop - 1}, "
            f"{len(arrays['y'])} positions, label noise SD median "
            f"{np.median(arrays['noise']):.2f} pts, {time.perf_counter() - t0:.0f} s",
            flush=True,
        )


def load_data(out: Path = OUT) -> dict[str, np.ndarray]:
    """Every chunk of ``out/data`` concatenated."""
    files = sorted((out / "data").glob("chunk-*.npz"))
    if not files:
        raise FileNotFoundError(f"no chunks in {out / 'data'}")
    parts = [dict(np.load(f)) for f in files]
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


# ---------------------------------------------------------------------------
# 2. The head


class ValueHead(nn.Module):
    """The exported value head: ``value2(relu(value1(z)))`` minus its mean over the four
    relative seats (as ``SuitCNN.critics`` without the oracle input and as ``cnn.rs``)."""

    def __init__(self, merge: int = 512, hidden: int = 256) -> None:
        super().__init__()
        self.value1 = nn.Linear(merge, hidden)
        self.value2 = nn.Linear(hidden, VALUE_LEN)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        v: torch.Tensor = self.value2(F.relu(self.value1(z)))
        return v - v.mean(1, keepdim=True)

    @staticmethod
    def from_critic(critic: SuitCNN) -> ValueHead:
        """The old head: the checkpoint's ``value1``/``value2`` (what ``final.mjnn`` runs)."""
        head = ValueHead(critic.value1.in_features, critic.value1.out_features)
        head.value1.load_state_dict(critic.value1.state_dict())
        head.value2.load_state_dict(critic.value2.state_dict())
        return head


def split_by_hand(meta: np.ndarray, holdout: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of the training and held-out positions: whole hands go to one side."""
    hands = np.unique(meta[:, 0])
    rng = np.random.default_rng(seed)
    held = set(
        rng.choice(hands, size=max(1, int(round(holdout * len(hands)))), replace=False).tolist()
    )
    mask = np.array([h in held for h in meta[:, 0]])
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def score(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """How a head's log-scale output ``pred`` (n, 4) fits the label ``y``: MSE on the log scale
    (all seats) and, for the player to act in points, the mean absolute error, the bias
    (pred minus label), Pearson r and the explained variance (R2)."""
    p0, y0 = to_points(pred[:, 0].astype(np.float64)), to_points(y[:, 0].astype(np.float64))
    return {
        "mse_log": float(np.mean((pred - y) ** 2)),
        "mae_points": float(np.mean(np.abs(p0 - y0))),
        "bias_points": float(np.mean(p0 - y0)),
        "r_points": float(np.corrcoef(p0, y0)[0, 1]),
        "r2_points": float(1 - np.mean((p0 - y0) ** 2) / np.var(y0)),
    }


def predict(head: ValueHead, z: np.ndarray, batch: int = 8192) -> np.ndarray:
    head.eval()
    out = []
    with torch.no_grad():
        for lo in range(0, len(z), batch):
            out.append(head(torch.from_numpy(z[lo : lo + batch].astype(np.float32))).numpy())
    return np.concatenate(out)


def train(
    out: Path = OUT,
    hidden: int = 256,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch: int = 1024,
    holdout: float = 0.1,
    seed: int = 0,
    ckpt: str | None = drawluck.CKPT,
    data: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Fits :class:`ValueHead` on the cached trunk outputs (Adam, cosine learning rate, the
    epoch with the best held-out MSE kept), saves ``out/head.pt`` and ``out/train.json``
    (the held-out :func:`score` of the new head and, with ``ckpt``, of the old head on the same
    positions; the label noise; sizes) and returns that record."""
    data = data or load_data(out)
    z, y, meta = data["z"], data["y"], data["meta"]
    tr, ho = split_by_hand(meta, holdout, seed)
    torch.manual_seed(seed)
    head = ValueHead(z.shape[1], hidden)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(tr) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    zt = torch.from_numpy(z[tr].astype(np.float32))
    yt = torch.from_numpy(y[tr])
    rng = np.random.default_rng(seed)
    best: tuple[float, dict[str, torch.Tensor], int] | None = None
    history = []
    t0 = time.perf_counter()
    for epoch in range(epochs):
        head.train()
        perm = torch.from_numpy(rng.permutation(len(tr)))
        total = 0.0
        for lo in range(0, len(tr), batch):
            idx = perm[lo : lo + batch]
            loss = F.mse_loss(head(zt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        held = score(predict(head, z[ho]), y[ho])
        history.append({"epoch": epoch + 1, "train_mse_log": total / len(tr), **held})
        if best is None or held["mse_log"] < best[0]:
            best = (
                held["mse_log"],
                {k: v.clone() for k, v in head.state_dict().items()},
                epoch + 1,
            )
        print(
            f"epoch {epoch + 1}: train mse {total / len(tr):.4f}, "
            f"held-out mse {held['mse_log']:.4f}, MAE {held['mae_points']:.2f} pts, "
            f"r {held['r_points']:.3f}",
            flush=True,
        )
    assert best is not None
    head.load_state_dict(best[1])
    rec = {
        "hidden": hidden,
        "merge": int(z.shape[1]),
        "positions": int(len(y)),
        "hands": int(len(np.unique(meta[:, 0]))),
        "train_positions": int(len(tr)),
        "holdout_positions": int(len(ho)),
        "holdout_hands": int(len(np.unique(meta[ho, 0]))),
        "epochs": epochs,
        "best_epoch": best[2],
        "lr": lr,
        "weight_decay": weight_decay,
        "batch": batch,
        "label_noise_sd_points": {
            "median": float(np.median(data["noise"])),
            "mean": float(np.mean(data["noise"])),
            "p90": float(np.percentile(data["noise"], 90)),
        },
        "label_sd_points": float(np.std(to_points(y[:, 0].astype(np.float64)))),
        "new": score(predict(head, z[ho]), y[ho]),
        "seconds": time.perf_counter() - t0,
        "history": history,
    }
    if ckpt is not None:
        old = ValueHead.from_critic(drawluck._critic(ckpt))
        rec["old"] = score(predict(old, z[ho]), y[ho])
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"hidden": hidden, "merge": int(z.shape[1]), "state": head.state_dict()}, out / "head.pt"
    )
    (out / "train.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    shown = ("new", "old", "best_epoch", "label_noise_sd_points")
    print(json.dumps({k: rec[k] for k in shown if k in rec}, indent=1))
    return rec


def load_head(path: Path) -> ValueHead:
    ckpt = torch.load(path, map_location="cpu")
    head = ValueHead(ckpt["merge"], ckpt["hidden"])
    head.load_state_dict(ckpt["state"])
    return head


# ---------------------------------------------------------------------------
# 3. Export


def with_head(critic: SuitCNN, head: ValueHead) -> SuitCNN:
    """``critic`` with ``head`` as its value head (``cfg.value_hidden`` follows the head; the
    oracle layers are dropped, as the export leaves them out anyway)."""
    cfg = critic.cfg.__class__(
        **{**critic.cfg.__dict__, "value_hidden": head.value1.out_features, "oracle": False}
    )
    net = SuitCNN(cfg)
    state = {k: v for k, v in critic.state_dict().items() if not k.startswith(("value", "oracle"))}
    state.update({f"value1.{k}": v for k, v in head.value1.state_dict().items()})
    state.update({f"value2.{k}": v for k, v in head.value2.state_dict().items()})
    net.load_state_dict(state, strict=True)
    net.eval()
    return net


def export_head(out: Path = OUT, ckpt: str = drawluck.CKPT, name: str = MJNN_NAME) -> Path:
    """Writes ``out/<name>``: ``ckpt`` with ``out/head.pt`` as its value head, MJNN version 3."""
    net = with_head(SuitCNN.load(Path(ckpt)), load_head(out / "head.pt"))
    path = out / name
    size = export(net, path)
    print(f"{path}: {size / 1e6:.2f} MB, value_hidden {net.cfg.value_hidden}")
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["generate", "train", "export", "all"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--hands", type=int, default=5000)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    if not out.is_absolute():
        out = ROOT / out
    if a.stage in ("generate", "all"):
        generate(out, a.hands, a.chunk, a.k, a.seed0)
    if a.stage in ("train", "all"):
        train(out, a.hidden, a.epochs, a.lr, a.weight_decay)
    if a.stage in ("export", "all"):
        export_head(out)


if __name__ == "__main__":
    main()
