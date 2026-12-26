"""Fit a weighing network on the practice rows AND on the swapped-hand rows (plan 2026-11-16
Task 82; study `docs/study-results/2026-12-23-move-ev.md`).

A thin wrapper: the fits themselves are `sampler_student.py train` (a whole-row network)
and `two_tower.py` (a pair of a public and a hand part). Two things change, nothing else:

* the data: the stored practice rows (`<out>/data`) and the swapped-hand rows of `swap_gen.py`
  (`<out>/<dir>`) together. Swapped rows come from fit hands only, so the held-out rows and every
  held-out figure stay what they were;
* how the rows are held, so that twice the rows cost no more memory than before. Each chunk goes to
  the card as it is read. An input column with at most 256 different values is held as one byte a
  row, with a table of its values; the few other columns stay as they are. A row read back is the
  stored row, bit for bit (checked on every chunk).

    python experiments/swap_fit.py whole --out <student dir> --teacher <mjnn> --tag s32x1w
        --channels 32 --blocks 1
    python experiments/swap_fit.py pair --out <student dir> --tag tt16w --hand-channels 16
        --hand-hidden 32
    (every other option as in the wrapped script; --swap-dir data-swap, --swap-share 1.0)
    python experiments/swap_fit.py check --out <student dir>
    (loads the rows and compares them with the plain loader)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sampler_student as ss  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import two_tower as tt  # noqa: E402

SWAP_DIR = "data-swap"
SWAP_SHARE = 1.0
WIDTH = ss.HIST0  # the features and the passed block: 1,421 inputs a row
KEYS = ("x", "hist_idx", "hist_codes", "logits", "value", "legal", "meta")


def chunk_files(out: Path) -> tuple[list[Path], list[Path]]:
    real = [
        f
        for f in sorted((Path(out) / "data").glob("chunk-*.npz"))
        if not f.name.endswith(".tmp.npz")
    ]
    swap = [
        f
        for f in sorted((Path(out) / SWAP_DIR).glob("chunk-*.npz"))
        if not f.name.endswith(".tmp.npz")
    ]
    if not real:
        raise FileNotFoundError(f"no stored chunks under {out}")
    if SWAP_SHARE > 0:
        if not swap:
            raise FileNotFoundError(f"no swapped chunks under {Path(out) / SWAP_DIR}")
        swap = swap[: max(1, round(len(swap) * SWAP_SHARE))]
    else:
        swap = []
    return real, swap


def load_both(out: Path) -> dict[str, Any]:
    """Every row on the device, chunk by chunk; the dict holds `meta` and the device's tensors."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real, swap = chunk_files(out)
    files = real + swap
    sizes = [len(np.load(f)["meta"]) for f in files]
    n = sum(sizes)
    # Which columns take many values: read off the first stored and the first swapped chunk.
    probe = np.concatenate([np.load(f)["x"] for f in ([real[0]] + swap[:1])])
    distinct = np.array([len(np.unique(probe[:, c])) for c in range(WIDTH)])
    wide = np.nonzero(distinct > 128)[0]
    coded = np.nonzero(distinct <= 128)[0]
    del probe
    code_of = np.full((len(coded), 65536), -1, dtype=np.int16)
    used = np.zeros(len(coded), dtype=np.int64)
    lut = np.zeros((len(coded), 256), dtype=np.float16)
    t = {
        "x8": torch.empty((n, len(coded)), dtype=torch.uint8, device=dev),
        "xw": torch.empty((n, len(wide)), dtype=torch.float16, device=dev),
        "idx": torch.empty((n, ss.HISTORY_PLANES), dtype=torch.uint8, device=dev),
        "codes": torch.empty((n, 0), dtype=torch.uint8, device=dev),
        "logits": torch.empty((n, ss.NUM_ACTIONS), dtype=torch.float32, device=dev),
        "value": torch.empty((n, ss.VALUE_LEN), dtype=torch.float32, device=dev),
        "legal": torch.empty((n, ss.NUM_ACTIONS), dtype=torch.bool, device=dev),
    }
    meta = np.empty((n, 4), dtype=np.int32)
    rows = np.arange(len(coded))[None, :]
    at = 0
    for f, m in zip(files, sizes, strict=True):
        with np.load(f) as z:
            x = z["x"]
            xu = x.view(np.uint16)[:, coded]
            c = code_of[rows, xu]
            for col in np.nonzero((c < 0).any(0))[0]:
                new = np.unique(xu[c[:, col] < 0, col])
                if used[col] + len(new) > 256:
                    raise ValueError(f"input column {int(coded[col])} takes over 256 values")
                code_of[col, new] = np.arange(used[col], used[col] + len(new))
                lut[col, used[col] : used[col] + len(new)] = new.astype(np.uint16).view(np.float16)
                used[col] += len(new)
            c = code_of[rows, xu]
            back = lut[rows, c]
            if not np.array_equal(back.view(np.uint16), xu):
                raise ValueError(f"{f.name}: a coded row does not read back")
            sl = slice(at, at + m)
            t["x8"][sl] = torch.from_numpy(c.astype(np.uint8)).to(dev)
            t["xw"][sl] = torch.from_numpy(np.ascontiguousarray(x[:, wide])).to(dev)
            t["idx"][sl] = torch.from_numpy(z["hist_idx"]).to(dev)
            if t["codes"].shape[1] == 0:
                t["codes"] = torch.empty(
                    (n, z["hist_codes"].shape[1]), dtype=torch.uint8, device=dev
                )
            t["codes"][sl] = torch.from_numpy(z["hist_codes"]).to(dev)
            t["logits"][sl] = torch.from_numpy(z["logits"]).to(dev)
            t["value"][sl] = torch.from_numpy(z["value"]).to(dev)
            legal = np.unpackbits(z["legal"], axis=1)[:, : ss.NUM_ACTIONS].astype(bool)
            t["legal"][sl] = torch.from_numpy(legal).to(dev)
            meta[sl] = z["meta"]
        at += m
    n_real = sum(sizes[: len(real)])
    t["lut"] = torch.from_numpy(lut.astype(np.float32)).to(dev)
    t["coded"] = torch.from_numpy(coded).to(dev)
    t["wide"] = torch.from_numpy(wide).to(dev)
    print(
        f"rows: {n_real} stored, {n - n_real} on swapped hands ({len(swap)} chunks); "
        f"{len(coded)} columns as bytes (at most {int(used.max())} values),"
        f" {len(wide)} as they are",
        flush=True,
    )
    return {"meta": meta, "_tensors": t}


class Rows(ss.Rows):
    """As `sampler_student.Rows`, on the tensors `load_both` put on the device."""

    def __init__(self, d: dict[str, Any], dev: torch.device) -> None:
        t = d["_tensors"]
        self.n = len(d["meta"])
        self.x8, self.xw, self.lut = t["x8"], t["xw"], t["lut"]
        self.coded, self.wide = t["coded"], t["wide"]
        self.col = torch.arange(len(self.coded), device=self.x8.device)[None, :]
        self.idx, self.codes = t["idx"], t["codes"]
        self.logits, self.value, self.legal = t["logits"], t["value"], t["legal"]
        self.phase = torch.from_numpy(d["meta"][:, 3].astype(np.int64)).to(dev)
        self.marks = torch.from_numpy(ss.MARKS).to(dev)

    def x(self, ix: torch.Tensor, blind: bool = True) -> torch.Tensor:
        b = len(ix)
        feat = torch.empty((b, WIDTH), dtype=torch.float32, device=self.x8.device)
        feat[:, self.coded] = self.lut[self.col, self.x8[ix].long()]
        feat[:, self.wide] = self.xw[ix].float()
        planes = F.one_hot(self.idx[ix].long().clamp(max=34), 35)[..., :34].reshape(b, -1)
        x = torch.cat([feat, planes.float(), self.codes[ix].float() / 4], 1)
        if blind:
            x[:, self.marks] = 0.0
        return x


def check(out: Path) -> None:
    """The new holder against the plain one on the stored rows: the same input rows, bit for
    bit."""
    global SWAP_SHARE
    SWAP_SHARE = 0.0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_new = load_both(out)
    new = Rows(d_new, dev)
    real, _ = chunk_files(out)
    at = 0
    worst = 0
    for f in real[:4]:
        with np.load(f) as z:
            d_old = {k: z[k] for k in KEYS}
        old = ss.Rows(d_old, dev)
        ix = torch.arange(old.n, device=dev)
        for blind in (True, False):
            a = old.x(ix, blind=blind)
            b = new.x(ix + at, blind=blind)
            worst = max(worst, int((a != b).sum()))
        same = bool(
            torch.equal(old.logits, new.logits[at : at + old.n])
            and torch.equal(old.legal, new.legal[at : at + old.n])
        )
        at += old.n
        print(
            f"{f.name}: {old.n} rows, inputs that differ {worst},"
            f" targets and legal the same {same}",
            flush=True,
        )
    if worst:
        raise SystemExit("the new holder changes a row")


def main() -> None:
    global SWAP_DIR, SWAP_SHARE
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("whole", "pair", "check"):
        raise SystemExit("swap_fit.py whole|pair|check <the wrapped script's options>")
    kind, rest = argv[0], argv[1:]
    for name in ("--swap-dir", "--swap-share"):
        if name in rest:
            i = rest.index(name)
            value = rest[i + 1]
            del rest[i : i + 2]
            if name == "--swap-dir":
                SWAP_DIR = value
            else:
                SWAP_SHARE = float(value)
    if kind == "check":
        check(Path(rest[rest.index("--out") + 1]))
        return
    ss.load_data = load_both  # type: ignore[assignment]
    ss.Rows = Rows  # type: ignore[misc]
    if kind == "whole":
        sys.argv = ["sampler_student.py", "train", *rest]
        ss.main()
    else:
        sys.argv = ["two_tower.py", *rest]
        tt.main()


if __name__ == "__main__":
    main()
