"""A small network for drawing the other seats' hands, blind to their drawn-tile marks
(study `docs/study-results/2026-12-15-answer-key.md`).

The answer key and the review draw each other seat's concealed hand from the public play:
every choice the seat made is priced by the key's network (`runs/evcheck/pkg/
value-distilled.mjnn`, 128 channels, 6 blocks). On a phone those calls are most of the
review's time. This script distils that network into a small one, for the drawing only:

1. `generate`: self-play hands of the key's network at temperature 1 (the choice rule the key
   gives every seat); at every decision with two or more legal moves and no legal win (the
   ones the key prices with the network), the input row the network reads and its own output
   there (Rust's forward pass, `mahjong._core.net_forward`).
2. `train`: a small suit-shared CNN fitted to the teacher's move probabilities (KL divergence
   over the legal moves) and to its value output. The inputs that tell how another seat threw
   a tile (the tile just drawn, or one from the hand) are zeroed: the owner ruled on
   2026-11-20 that nobody at the table can tell, so the student never reads them. At export
   their first-layer weights are zeroed too, so the file is blind to them whatever its input
   says. The seat's own marks stay: it knows how it threw its own tiles.
3. `train` ends by checking the exported file in Rust: its outputs against PyTorch's, and
   with every such mark changed (the same outputs, bit for bit).

Those inputs (`crates/search/src/features.rs`, `passed.rs`): passed planes 0-8 (another seat's
passed tiles, shown only while no `reshaped` reset, which reads the mark, and its from-hand
discards since), planes 10-12 (each other seat's from-hand discards), passed scalars 3-11 (the
marks of each other seat's last three discards) and the history scalars `(r * 24 + k) * 2`
for the other seats `r` = 1-3. The 933 features read no mark.

    python experiments/sampler_student.py generate --out <dir> --teacher <net.mjnn>
        [--hands 10000] [--chunk 250] [--procs 2]
    python experiments/sampler_student.py train --out <dir> --teacher <net.mjnn> [--tag s64x3]
        [--channels 64] [--blocks 3] [--hidden 256] [--epochs 12] [--batch 1024]
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from mahjong._core import net_forward, net_inputs  # noqa: E402
from mahjong.rl.cnn import (  # noqa: E402
    HISTORY_LEN,
    HISTORY_PLANES,
    NUM_ACTIONS,
    OUTPUT_LEN,
    PASSED_LEN,
    PASSED_PLANES,
    STATE_LEN,
    VALUE_LEN,
    CnnConfig,
    SuitCNN,
    export,
    split_planes,
)
from mahjong.rl.distill_value import PHASES, hand_states, mover  # noqa: E402

#: The key's network (`evkey net=`), relative to the lab's root.
TEACHER = ROOT / "runs" / "evcheck" / "pkg" / "value-distilled.mjnn"
#: Hand seeds start here: far from the study's positions and from Task 40e's hands.
SEED0 = 3_000_000
#: Self-drawn win and win: a position where either is legal is priced without the network.
WIN_CODES = {34, 104}
#: The input: features, the passed block, the history block.
INPUT_LEN = STATE_LEN + PASSED_LEN + HISTORY_LEN
HIST0 = STATE_LEN + PASSED_LEN
HIST_SCALARS0 = HIST0 + HISTORY_PLANES * 34
#: Held out: hands whose seed is 0 modulo this.
HOLD = 20


def mark_inputs() -> np.ndarray:
    """The flat input positions that tell how another seat threw a tile (module docstring)."""
    out: list[int] = []
    for p in [*range(9), 10, 11, 12]:
        out += range(STATE_LEN + 34 * p, STATE_LEN + 34 * (p + 1))
    out += range(STATE_LEN + PASSED_PLANES * 34 + 3, STATE_LEN + PASSED_LEN)
    for r in (1, 2, 3):
        out += [HIST_SCALARS0 + 2 * (24 * r + k) for k in range(24)]
    return np.asarray(sorted(out), dtype=np.int64)


MARKS = mark_inputs()


# ---------------------------------------------------------------------------
# 1. Data


def pack_history(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The history block ``(n, 3460)`` as each slot's tile (``(n, 96)`` uint8, 255 = empty)
    and each scalar times 4 (``(n, 196)`` uint8); both read back exactly."""
    n = len(h)
    planes = h[:, : HISTORY_PLANES * 34].reshape(n, HISTORY_PLANES, 34)
    if not np.isin(planes, (0.0, 1.0)).all() or (planes.sum(2) > 1).any():
        raise ValueError("a history plane is not one-hot")
    idx = np.where(planes.any(2), planes.argmax(2), 255).astype(np.uint8)
    codes = np.rint(h[:, HISTORY_PLANES * 34 :] * 4)
    if not np.array_equal(codes / 4, h[:, HISTORY_PLANES * 34 :]) or codes.max() > 255:
        raise ValueError("a history scalar is not a multiple of 1/4")
    return idx, codes.astype(np.uint8)


def chunk_arrays(seeds: range, teacher: str) -> dict[str, np.ndarray]:
    """The kept decisions of hands ``seeds`` and the teacher's outputs there."""
    spec = f"net:path={teacher},temperature=1"
    states: list[Any] = []
    meta: list[tuple[int, int, int, int]] = []
    legal: list[np.ndarray] = []
    for seed in seeds:
        for i, s in enumerate(hand_states(seed, spec)):
            codes = s.legal_actions()
            if len(codes) < 2 or WIN_CODES.intersection(codes):
                continue
            states.append(s)
            meta.append((seed, i, mover(s), PHASES[s.phase()]))
            m = np.zeros(NUM_ACTIONS, dtype=bool)
            m[list(codes)] = True
            legal.append(m)
    xb, _, (inp, _) = net_inputs(teacher, states)
    yb, (_, width) = net_forward(teacher, xb)
    if inp != INPUT_LEN or width != OUTPUT_LEN:
        raise ValueError(f"the teacher reads {inp} inputs and writes {width} outputs")
    x = np.frombuffer(xb, dtype="<f4").reshape(len(states), inp)
    y = np.frombuffer(yb, dtype="<f4").reshape(len(states), width)
    x16 = x[:, :HIST0].astype(np.float16)
    err = float(np.abs(x16.astype(np.float32) - x[:, :HIST0]).max())
    if err > 2e-3:
        raise ValueError(f"float16 loses {err} on an input")
    idx, codes = pack_history(x[:, HIST0:])
    return {
        "x": x16,
        "hist_idx": idx,
        "hist_codes": codes,
        "logits": y[:, :NUM_ACTIONS].copy(),
        "value": y[:, OUTPUT_LEN - VALUE_LEN :].copy(),
        "legal": np.packbits(np.asarray(legal), axis=1),
        "meta": np.asarray(meta, dtype=np.int32),
    }


def _write_chunk(job: tuple[int, int, int, int, str, str]) -> str:
    c, seed0, chunk, hands, teacher, out = job
    path = Path(out) / f"chunk-{c:04d}.npz"
    t0 = time.perf_counter()
    seeds = range(seed0 + c * chunk, seed0 + min(hands, (c + 1) * chunk))
    arrays = chunk_arrays(seeds, teacher)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)  # type: ignore[arg-type]
    os.replace(tmp, path)
    return (
        f"{time.strftime('%H:%M:%S')} chunk {c}: hands {seeds.start}-{seeds.stop - 1}, "
        f"{len(arrays['meta'])} decisions, {time.perf_counter() - t0:.0f} s"
    )


def generate(out: Path, teacher: str, hands: int, chunk: int, procs: int) -> None:
    """``out/data/chunk-<i>.npz`` for every ``chunk`` hands (resumable)."""
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "meta.json").write_text(
        json.dumps({"hands": hands, "chunk": chunk, "seed0": SEED0, "teacher": Path(teacher).name}),
        encoding="utf-8",
    )
    todo = [
        (c, SEED0, chunk, hands, teacher, str(data))
        for c in range(math.ceil(hands / chunk))
        if not (data / f"chunk-{c:04d}.npz").exists()
    ]
    # One Rust thread a process: the processes are the parallelism.
    os.environ["RAYON_NUM_THREADS"] = "1"
    with mp.get_context("spawn").Pool(procs) as pool:
        for line in pool.imap_unordered(_write_chunk, todo):
            print(line, flush=True)


def load_data(out: Path) -> dict[str, np.ndarray]:
    files = sorted((out / "data").glob("chunk-*.npz"))
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    if not files:
        raise FileNotFoundError(f"no chunks in {out / 'data'}")
    # Filled in place (not concatenated), so the peak memory is the data once plus one chunk.
    sizes = [len(np.load(f)["meta"]) for f in files]
    with np.load(files[0]) as z:
        out_arrays = {k: np.empty((sum(sizes), *z[k].shape[1:]), z[k].dtype) for k in z.files}
    at = 0
    for f, n in zip(files, sizes, strict=True):
        with np.load(f) as z:
            for k, a in out_arrays.items():
                a[at : at + n] = z[k]
        at += n
    return out_arrays


# ---------------------------------------------------------------------------
# 2. The student


class Rows:
    """The decisions on the device; `x(ix)` rebuilds full input rows with the marks zeroed."""

    def __init__(self, d: dict[str, np.ndarray], dev: torch.device) -> None:
        self.n = len(d["meta"])
        self.x16 = torch.from_numpy(d["x"]).to(dev)
        self.idx = torch.from_numpy(d["hist_idx"]).to(dev)
        self.codes = torch.from_numpy(d["hist_codes"]).to(dev)
        self.logits = torch.from_numpy(d["logits"]).to(dev)
        self.value = torch.from_numpy(d["value"]).to(dev)
        legal = np.unpackbits(d["legal"], axis=1)[:, :NUM_ACTIONS].astype(bool)
        self.legal = torch.from_numpy(legal).to(dev)
        self.phase = torch.from_numpy(d["meta"][:, 3].astype(np.int64)).to(dev)
        self.marks = torch.from_numpy(MARKS).to(dev)

    def x(self, ix: torch.Tensor, blind: bool = True) -> torch.Tensor:
        b = len(ix)
        planes = F.one_hot(self.idx[ix].long().clamp(max=34), 35)[..., :34].reshape(b, -1)
        x = torch.cat([self.x16[ix].float(), planes.float(), self.codes[ix].float() / 4], 1)
        if blind:
            x[:, self.marks] = 0.0
        return x


def kl_terms(
    logits_s: torch.Tensor, logits_t: torch.Tensor, legal: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: KL(teacher || student) over the legal moves, and whether the two put the same
    move first."""
    ls = torch.log_softmax(logits_s.masked_fill(~legal, -1e9), 1)
    lt = torch.log_softmax(logits_t.masked_fill(~legal, -1e9), 1)
    kl = (lt.exp() * (lt - ls)).masked_fill(~legal, 0.0).sum(1)
    same = ls.masked_fill(~legal, -1e9).argmax(1) == lt.masked_fill(~legal, -1e9).argmax(1)
    return kl, same


def evaluate(model: SuitCNN, rows: Rows, ix: torch.Tensor) -> dict[str, Any]:
    model.eval()
    kls, sames, phases = [], [], []
    with torch.no_grad():
        for lo in range(0, len(ix), 4096):
            j = ix[lo : lo + 4096]
            p, _, _ = model(rows.x(j))
            kl, same = kl_terms(p, rows.logits[j], rows.legal[j])
            kls.append(kl)
            sames.append(same)
            phases.append(rows.phase[j])
    model.train()
    kl, same, ph = torch.cat(kls), torch.cat(sames), torch.cat(phases)
    by_phase = {
        name: round(float(kl[ph == code].mean()), 4)
        for name, code in PHASES.items()
        if bool((ph == code).any())
    }
    return {
        "kl": round(float(kl.mean()), 4),
        "kl_p90": round(float(kl.quantile(0.9)), 4),
        "top1": round(float(same.float().mean()), 4),
        "kl_by_phase": by_phase,
        "rows": len(ix),
    }


def make_blind(model: SuitCNN) -> dict[str, int]:
    """Zeroes the first-layer weights that read the marks: the stem's input channels of the
    marked planes and `honour1`'s columns of their honour tiles and of the marked scalars."""
    probe = torch.zeros(1, INPUT_LEN)
    probe[0, torch.from_numpy(MARKS)] = 1.0
    suits, rest = split_planes(probe, True, True)
    dev = model.stem.weight.device
    channels = (suits[0].abs().sum((0, 2)) > 0).nonzero()[:, 0].to(dev)
    columns = (rest[0] != 0).nonzero()[:, 0].to(dev)
    with torch.no_grad():
        model.stem.weight[:, channels, :] = 0.0
        model.honour1.weight[:, columns] = 0.0
    return {"channels": len(channels), "columns": len(columns)}


def rust_check(path: Path, model: SuitCNN, rows: Rows, ix: torch.Tensor) -> dict[str, Any]:
    """The exported file in Rust: against PyTorch on the same (blind) rows, and on the rows
    with their real marks and with every mark changed (bit for bit the same)."""
    x_real = rows.x(ix, blind=False).cpu()
    x_blind = rows.x(ix).cpu()
    x_flip = x_real.clone()
    gen = torch.Generator().manual_seed(7)
    choice = torch.tensor([0.0, 0.5, 1.0])
    x_flip[:, MARKS] = choice[torch.randint(0, 3, (len(ix), len(MARKS)), generator=gen)]

    def rust(x: torch.Tensor) -> np.ndarray:
        yb, (_, width) = net_forward(str(path), x.numpy().astype("<f4").tobytes())
        return np.frombuffer(yb, dtype="<f4").reshape(len(x), width)

    y_real, y_blind, y_flip = rust(x_real), rust(x_blind), rust(x_flip)
    model.eval()
    with torch.no_grad():
        p, t, v = model.cpu()(x_blind)
    y_torch = torch.cat([p, t, v], 1).numpy()
    policy = slice(0, NUM_ACTIONS)
    return {
        "rows": len(ix),
        "marks_changed_same_bits": bool(
            np.array_equal(y_real.view(np.uint32), y_flip.view(np.uint32))
            and np.array_equal(y_real.view(np.uint32), y_blind.view(np.uint32))
        ),
        "max_policy_diff_vs_torch": float(np.abs(y_blind[:, policy] - y_torch[:, policy]).max()),
    }


def train(args: argparse.Namespace) -> None:
    out = Path(args.out)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    d = load_data(out)
    rows = Rows(d, dev)
    held = torch.from_numpy(np.nonzero(d["meta"][:, 0] % HOLD == 0)[0]).to(dev)
    fit = torch.from_numpy(np.nonzero(d["meta"][:, 0] % HOLD != 0)[0]).to(dev)
    cfg = CnnConfig(
        channels=args.channels,
        blocks=args.blocks,
        honour_hidden=args.hidden,
        merge=args.hidden,
        value_hidden=args.value_hidden,
        passed=True,
        history=True,
    )
    model = SuitCNN(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(fit) // args.batch
    total = steps_per_epoch * args.epochs
    warm = min(300, total // 10)

    def lr_at(step: int) -> float:
        if step < warm:
            return args.lr * (step + 1) / warm
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    ckpt = out / f"{args.tag}-ckpt.pt"
    log: list[dict[str, Any]] = []
    start_epoch, step = 0, 0
    if ckpt.exists():
        c = torch.load(ckpt, map_location=dev)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        start_epoch, step, log = c["epoch"], c["step"], c["log"]
    t0 = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        gen = torch.Generator(device=dev).manual_seed(args.seed * 1000 + epoch)
        order = fit[torch.randperm(len(fit), generator=gen, device=dev)]
        run_kl = 0.0
        for b in range(steps_per_epoch):
            j = order[b * args.batch : (b + 1) * args.batch]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            p, _, v = model(rows.x(j))
            kl, _ = kl_terms(p, rows.logits[j], rows.legal[j])
            loss = kl.mean() + args.value_weight * F.mse_loss(v, rows.value[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_kl += float(kl.detach().mean())
            step += 1
        res = evaluate(model, rows, held)
        res.update(epoch=epoch + 1, train_kl=round(run_kl / max(1, steps_per_epoch), 4))
        res["minutes"] = round((time.perf_counter() - t0) / 60, 1)
        log.append(res)
        print(json.dumps(res), flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "epoch": epoch + 1,
                "step": step,
                "log": log,
            },
            ckpt,
        )
    blind = make_blind(model)
    final = evaluate(model, rows, held)
    model.save(out / f"{args.tag}.pt")
    path = out / f"{args.tag}.mjnn"
    size = export(model.cpu(), path)
    check = rust_check(path, model, rows, held[:2000])
    result = {
        "tag": args.tag,
        "config": cfg.__dict__,
        "params": model.parameters_at_play(),
        "file_bytes": size,
        "rows": {"fit": len(fit), "held": len(held)},
        "held_after_blind": final,
        "blind": blind,
        "rust": check,
        "epochs": log,
    }
    (out / f"{args.tag}-result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("params", "file_bytes", "held_after_blind", "rust")}))
    if not check["marks_changed_same_bits"]:
        raise SystemExit("the exported file still reads a mark")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", required=True)
    g.add_argument("--teacher", default=str(TEACHER))
    g.add_argument("--hands", type=int, default=10_000)
    g.add_argument("--chunk", type=int, default=250)
    g.add_argument("--procs", type=int, default=2)
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--teacher", default=str(TEACHER))
    t.add_argument("--tag", default="s64x3")
    t.add_argument("--channels", type=int, default=64)
    t.add_argument("--blocks", type=int, default=3)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--value-hidden", type=int, default=64)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--value-weight", type=float, default=0.1)
    t.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(Path(a.out), a.teacher, a.hands, a.chunk, a.procs)
    else:
        train(a)


if __name__ == "__main__":
    main()
