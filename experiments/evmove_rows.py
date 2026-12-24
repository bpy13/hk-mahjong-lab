"""The rows of a chunk of practice hands for `evmove.py`, replayed and encoded with NumPy and
the engine alone.

This module loads no PyTorch, on purpose. `evmove.py train` makes its rows in worker
processes, and on Windows a process that loads PyTorch takes 0.9 GB of the PC's memory for
the graphics card's libraries before it does anything. `evmove.py` takes the names here as
its own; `evmove_run.py` starts it so that its workers load this module and nothing more.

Reads real hidden tiles as `evmove.py` says: the practice hands' final points and, with
`layout`, the rows' other hands, which stay in memory and are never stored or shown.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from typing import Any

import numpy as np

#: Width of the network's input row.
INPUTS = 4881
#: With `--layout`, the inputs after them: the concealed tiles of the three other seats (the
#: next seat, the one across, the one before), for each the count of each of the 34 kinds
#: over 4. The network's oracle block starts with them, and a layout file's digits are them.
OPP = 102
#: The inputs that carry another seat's drawn-tile mark (`hand_model.MARK_INPUTS`): the model
#: reads none of them.
MARK_INPUTS = sorted(
    {933 + 34 * p + t for p in (*range(9), 10, 11, 12) for t in range(34)}
    | {1409 + j for j in range(3, 12)}
    | {4685 + 2 * (24 * r + k) for r in (1, 2, 3) for k in range(24)}
)
PHASES = {"turn": 0, "claim": 1, "rob": 2, "flower": 3}
ROW_KEYS = ("move", "g", "nxt", "seat", "disc", "phase", "kind")
#: A row's legal moves as bits (the 134 action codes, the lowest first) take this many bytes.
LEGAL_BYTES = 17
EXTRA_KEYS = ("e_row", "e_move", "e_g", "e_nxt")
Chunk = dict[str, np.ndarray]


def _worker_init() -> None:
    os.environ["RAYON_NUM_THREADS"] = "1"
    # PyTorch is here only when `evmove.py` itself started the fit (`evmove_run.py`).
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(1)


def _net_rows(states: list[Any]) -> np.ndarray:
    """The network's input rows for the player to act of each state."""
    from mahjong import drawluck
    from mahjong._core import net_inputs

    xb, _, (inp, _) = net_inputs(drawluck.NET, states)
    return np.frombuffer(xb, dtype="<f4").reshape(len(states), inp)


def _layout_rows(states: list[Any]) -> np.ndarray:
    """`_net_rows` and, after each row, the real concealed tiles of the three other seats
    (`OPP` inputs)."""
    from mahjong import drawluck
    from mahjong._core import net_inputs

    xb, ob, (inp, width) = net_inputs(drawluck.NET, states)
    x = np.frombuffer(xb, dtype="<f4").reshape(len(states), inp)
    hands = np.frombuffer(ob, dtype="<f4").reshape(len(states), width)[:, :OPP]
    return np.concatenate([x, hands], axis=1)


def _draw(seed: int, t: int, salt: int) -> float:
    """A fixed draw in [0, 1) for move `t` of the hand `seed` (SplitMix64's finaliser)."""
    full = 0xFFFFFFFFFFFFFFFF
    z = (seed * 0x9E3779B97F4A7C15 + t * 0xBF58476D1CE4E5B9 + salt * 0x94D049BB133111EB + 1) & full
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & full
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & full
    return ((z ^ (z >> 31)) >> 11) / 9007199254740992.0


def chunk_rows(
    path: str,
    batch: int = 4096,
    encode: Callable[[list[Any]], np.ndarray] | None = None,
    share: float = 1.0,
    salt: int = 0,
    layout: bool = False,
    legal: bool = False,
) -> Chunk:
    """The rows and branch samples of one chunk file, replayed and encoded.

    Rows: `x_ptr`, `x_idx`, `x_val` (the blind input rows, sparse), `move`, `g` (the mover's
    final points in the row's line), `nxt` (the mover's next row in that line, -1 at its
    end), `depth` (rows after this one in the line), `seat`, `disc`, `phase`, `kind` (0 a
    hand's row, 1 a branch's). Branch samples: `e_row` (the hand's row where the branch
    left), `e_move`, `e_g`, `e_nxt` (the branch's first row, -1 when it has none).
    `encode` stands in for the network's encoder (tests). With `share` below 1 a hand's row
    that no branch leaves is made with that chance only (a fixed draw of the hand's seed, the
    move's place and `salt`); `nxt` is then the mover's next row that was made. A branch's
    rows are all made. With `layout` every row ends with the real concealed tiles of the
    three other seats (`OPP` more inputs; `width` is the rows' width): they live in this
    process's and the fit's memory only. With `legal` every row also carries its legal moves
    (`legal`: `LEGAL_BYTES` bytes of bits).
    """
    from mahjong._core import HkState

    encode = encode or (_layout_rows if layout else _net_rows)
    width = INPUTS + (OPP if layout else 0)
    c = np.load(path)
    seed, deltas, a_ptr = c["seed"], c["deltas"], c["a_ptr"]
    a_code, a_seat, a_phase = c["a_code"], c["a_seat"], c["a_phase"]
    a_legal, a_disc = c["a_legal"], c["a_disc"]
    b_seat, b_move, b_deltas = c["b_seat"], c["b_move"], c["b_deltas"]
    b_ptr, b_code = c["b_ptr"], c["b_code"]
    at_step: dict[tuple[int, int], list[int]] = {}
    for j, (h, t) in enumerate(zip(c["b_hand"].tolist(), c["b_t"].tolist(), strict=True)):
        at_step.setdefault((h, t), []).append(j)
    keep = np.ones(width, dtype=bool)
    keep[MARK_INPUTS] = False

    pending: list[Any] = []
    counts: list[np.ndarray] = []
    idx: list[np.ndarray] = []
    val: list[np.ndarray] = []
    cols: dict[str, list[int]] = {k: [] for k in ROW_KEYS}
    extra: dict[str, list[int]] = {k: [] for k in EXTRA_KEYS}
    legals: list[np.ndarray] = []

    def flush() -> None:
        if not pending:
            return
        x = encode(pending) * keep
        r, col = np.nonzero(x)
        counts.append(np.bincount(r, minlength=len(x)))
        idx.append(col.astype(np.int16))
        val.append(x[r, col].astype(np.float16))
        pending.clear()

    def add(state: Any, move: int, g: int, seat: int, disc: int, phase: int, kind: int) -> int:
        pending.append(state.copy())
        for k, v in zip(ROW_KEYS, (move, g, -1, seat, min(disc, 255), phase, kind), strict=True):
            cols[k].append(v)
        if legal:
            codes = np.zeros(8 * LEGAL_BYTES, dtype=bool)
            codes[state.legal_actions()] = True
            legals.append(np.packbits(codes, bitorder="little"))
        if len(pending) >= batch:
            flush()
        return len(cols["move"]) - 1

    for h in range(len(seed)):
        s = HkState(int(seed[h]))
        lo, hi = int(a_ptr[h]), int(a_ptr[h + 1])
        last = [-1, -1, -1, -1]
        disc = 0
        for t in range(hi - lo):
            a, turn = int(a_code[lo + t]), a_phase[lo + t] == 0
            if min(disc, 255) != int(a_disc[lo + t]):
                raise ValueError(f"{path}: hand {h} move {t}: {disc} discards, not as stored")
            leaves = at_step.get((h, t), ())
            use = share >= 1.0 or bool(leaves) or _draw(int(seed[h]), t, salt) < share
            if a_legal[lo + t] > 1 and use:
                seat = int(a_seat[lo + t])
                r = add(s, a, int(deltas[h][seat]), seat, disc, int(a_phase[lo + t]), 0)
                if last[seat] >= 0:
                    cols["nxt"][last[seat]] = r
                last[seat] = r
                for j in leaves:
                    b = s.copy()
                    other, mover = int(b_move[j]), int(b_seat[j])
                    if mover != seat or int(c["b_main"][j]) != a:
                        raise ValueError(f"{path}: branch {j} does not leave its hand's move")
                    b.apply(other)
                    made, prev, first = disc + int(turn and other < 34), -1, -1
                    for a2 in b_code[int(b_ptr[j]) : int(b_ptr[j + 1])].tolist():
                        if b.current_player() == mover and len(b.legal_actions()) > 1:
                            g2 = int(b_deltas[j][mover])
                            r2 = add(b, a2, g2, mover, made, PHASES[b.phase()], 1)
                            if prev >= 0:
                                cols["nxt"][prev] = r2
                            else:
                                first = r2
                            prev = r2
                        made += int(a2 < 34 and b.phase() == "turn")
                        b.apply(a2)
                    if not b.is_terminal() or list(b.result()["deltas"]) != b_deltas[j].tolist():
                        raise ValueError(f"{path}: branch {j} does not replay to its result")
                    sample = (r, other, int(b_deltas[j][mover]), first)
                    for k, v in zip(EXTRA_KEYS, sample, strict=True):
                        extra[k].append(v)
            s.apply(a)
            disc += int(turn and a < 34)
        if not s.is_terminal() or list(s.result()["deltas"]) != deltas[h].tolist():
            raise ValueError(f"{path}: hand {h} does not replay to its result")
    flush()
    n = len(cols["move"])
    nxt = np.asarray(cols["nxt"], dtype=np.int32)
    depth = np.zeros(n, dtype=np.int16)
    for r in range(n - 1, -1, -1):
        if nxt[r] >= 0:
            depth[r] = depth[nxt[r]] + 1
    ptr = np.zeros(n + 1, dtype=np.int64)
    if counts:
        np.cumsum(np.concatenate(counts), out=ptr[1:])
    out = {
        "x_ptr": ptr,
        "x_idx": np.concatenate(idx) if idx else np.zeros(0, dtype=np.int16),
        "x_val": np.concatenate(val) if val else np.zeros(0, dtype=np.float16),
        "move": np.asarray(cols["move"], dtype=np.uint8),
        "g": np.asarray(cols["g"], dtype=np.float32),
        "nxt": nxt,
        "depth": depth,
        "seat": np.asarray(cols["seat"], dtype=np.uint8),
        "disc": np.asarray(cols["disc"], dtype=np.uint8),
        "phase": np.asarray(cols["phase"], dtype=np.uint8),
        "kind": np.asarray(cols["kind"], dtype=np.uint8),
        "e_row": np.asarray(extra["e_row"], dtype=np.int32),
        "e_move": np.asarray(extra["e_move"], dtype=np.uint8),
        "e_g": np.asarray(extra["e_g"], dtype=np.float32),
        "e_nxt": np.asarray(extra["e_nxt"], dtype=np.int32),
        "width": np.asarray(width, dtype=np.int32),
    }
    if legal:
        out["legal"] = np.stack(legals) if legals else np.zeros((0, LEGAL_BYTES), dtype=np.uint8)
    return out
