"""The per-move EV model as a file the engine reads (plan 2026-11-16 Task 61; study
`docs/study-results/2026-12-23-move-ev.md`).

    python experiments/evmove_export.py export --model <ev-a-e3.pt> --out <ev.mjnn> [--int8]
    python experiments/evmove_export.py fixture --out crates/search/tests/data

`export` writes `evmove.EvNet` as MJNN version 3 with the architecture name
`suitcnn-1+moves` (`crates/search/src/evnet.rs` documents the file and reads it): the
trunk's tensors as `mahjong.rl.cnn.export` writes them, the move head's under `moves.`, and
`moves.keep`, the mask that zeroes the other seats' drawn-tile marks. `--int8` stores every
matrix in 8 bits with one scale a row, as `cnn.export` does; `rounded` gives the PyTorch
model those 8-bit weights, so its figures can be measured against the full model's. The
file goes under the ignored `runs/`: nothing here publishes it.

`fixture` writes what `crates/search/tests/evnet.rs` reads: a small model with random
weights (`ev-tiny.mjnn`), its trunk as a playing network (`ev-tiny-net.mjnn`) and
`ev-tiny.json` with input rows, PyTorch's figures for them and the mask's zeros.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

#: Architecture name in the file (`crates/search/src/evnet.rs`, `ARCH`).
ARCH = "suitcnn-1+moves"


def _sibling(name: str) -> Any:
    """Another script of this folder (the folder is no package)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def tensors(model: Any) -> list[tuple[str, torch.Tensor]]:
    """The file's tensors in order: the trunk's (no oracle critic), the mask, the head's."""
    body = [(n, p) for n, p in model.body.state_dict().items() if not n.startswith("oracle")]
    head = [(f"moves.{n}", p) for n, p in model.head.state_dict().items()]
    return [*body, ("moves.keep", model.keep), *head]


def check_mask(model: Any) -> None:
    """Raises unless the model reads every input but the drawn-tile marks."""
    ev = _sibling("evmove")
    keep = model.keep.detach().cpu().numpy()
    want = np.ones(ev.INPUTS, dtype=np.float32)
    want[ev.MARK_INPUTS] = 0.0
    if keep.shape != want.shape or not np.array_equal(keep, want):
        raise ValueError("the model's mask is not the drawn-tile marks")


def export(model: Any, path: str | Path, int8: bool = False) -> int:
    """Writes the EV model `model` (`evmove.EvNet`) to `path`; returns the file's size in
    bytes. A model that is told the other seats' hands is refused: no player sees them."""
    from mahjong.rl import cnn

    check_mask(model)
    if model.config.get("layout"):
        raise ValueError(
            "the model is told the other seats' hands (`evmove.py --layout`): the engine's "
            "reader has no such inputs"
        )
    cfg = model.body.cfg
    hp = {
        "channels": cfg.channels,
        "blocks": cfg.blocks,
        "kernel": cfg.kernel,
        "honour_hidden": cfg.honour_hidden,
        "merge": cfg.merge,
        "value_hidden": cfg.value_hidden,
    }
    inputs = [("features", 0, cnn.STATE_LEN)]
    if cfg.passed:
        hp["passed"] = 1
        inputs.append(("passed", cnn.STATE_LEN, cnn.PASSED_LEN))
    if cfg.history:
        hp["history"] = 1
        inputs.append(("history", cnn.input_len(cfg.passed), cnn.HISTORY_LEN))
    hp["move_hidden"] = model.config["hidden"]
    out = bytearray(b"MJNN" + struct.pack("<I", 3))
    out += cnn._slices(inputs)
    out += cnn._slices([("ev", 0, cnn.NUM_ACTIONS)])
    out += cnn._name(ARCH)
    out += struct.pack("<I", len(hp))
    for k, v in hp.items():
        out += cnn._name(k) + struct.pack("<I", v)
    parts = tensors(model)
    out += struct.pack("<I", len(parts))
    for n, t in parts:
        out += cnn._tensor(n, t, int8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return len(out)


def _as_read(name: str, t: torch.Tensor) -> torch.Tensor:
    """`t` as the engine reads it from an 8-bit file: `cnn._tensor`'s bytes decoded."""
    from mahjong.rl import cnn

    raw = cnn._tensor(name, t, True)
    at = len(cnn._name(name))
    dtype, ndim = struct.unpack_from("<II", raw, at)
    dims = struct.unpack_from(f"<{ndim}I", raw, at + 8)
    at += 8 + 4 * ndim
    if dtype == 0:
        return t.detach().clone()
    scale = np.frombuffer(raw, dtype="<f4", count=dims[0], offset=at)
    q = np.frombuffer(raw, dtype=np.int8, offset=at + 4 * dims[0]).reshape(dims[0], -1)
    return torch.from_numpy((q.astype(np.float32) * scale[:, None]).reshape(dims))


def rounded(model: Any) -> Any:
    """A copy of `model` with the weights an 8-bit file gives the engine."""
    out = copy.deepcopy(model)
    for part in (out.body, out.head):
        state = part.state_dict()
        part.load_state_dict({n: _as_read(n, p).to(p.device) for n, p in state.items()})
    return out.eval()


def tiny_model(seed: int = 0) -> Any:
    """A small EV model with random weights, for tests."""
    torch.manual_seed(seed)
    cfg = {
        "channels": 8,
        "blocks": 2,
        "kernel": 3,
        "honour_hidden": 10,
        "merge": 12,
        "value_hidden": 5,
        "oracle": False,
        "passed": True,
        "history": True,
    }
    model = _sibling("evmove").EvNet(cfg, hidden=9).eval()
    with torch.no_grad():
        # Fresh weights let the inputs move the figures by a tenth of a point: doubled,
        # they move them by points, so a wrong wire shows.
        for p in model.parameters():
            if p.ndim >= 2:
                p.mul_(2.0)
    return model


def fixture(out: Path, rows: int = 4, seed: int = 0) -> None:
    """A small model with random weights, its trunk as a playing network, and PyTorch's
    figures for `rows` made-up input rows (some marks set in each)."""
    from mahjong.rl import cnn

    ev = _sibling("evmove")
    model = tiny_model(seed)
    out.mkdir(parents=True, exist_ok=True)
    export(model, out / "ev-tiny.mjnn")
    cnn.export(model.body, out / "ev-tiny-net.mjnn")
    rng = np.random.default_rng(seed)
    marks = np.array(ev.MARK_INPUTS)
    recs = []
    for _ in range(rows):
        idx = np.unique(
            np.concatenate(
                [rng.choice(ev.INPUTS, size=240, replace=False), rng.choice(marks, size=24)]
            )
        )
        val = np.where(rng.random(len(idx)) < 0.8, 1.0, rng.random(len(idx))).astype(np.float32)
        x = np.zeros((1, ev.INPUTS), dtype=np.float32)
        x[0, idx] = val
        with torch.no_grad():
            q = model(torch.from_numpy(x))[0]
        recs.append(
            {
                "idx": idx.tolist(),
                "val": [float(v) for v in val],
                "figures": [float(v) for v in q],
            }
        )
    data = {"marks": ev.MARK_INPUTS, "rows": recs}
    (out / "ev-tiny.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"written {out / 'ev-tiny.mjnn'}, ev-tiny-net.mjnn and ev-tiny.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("export")
    p.add_argument("--model", type=Path, required=True, help="the EV model's file (ev-<tag>.pt)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--int8", action="store_true")
    p = sub.add_parser("fixture")
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.stage == "fixture":
        fixture(args.out)
        return
    model = _sibling("evmove").EvNet.load(args.model)
    size = export(model, args.out, int8=args.int8)
    count = sum(int(t.numel()) for _, t in tensors(model))
    print(f"{args.out}: {count:,} numbers, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
