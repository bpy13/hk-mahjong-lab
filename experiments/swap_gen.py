"""Practice rows on swapped hands for a network that weighs guessed hands (plan 2026-11-16
Task 82; study `docs/study-results/2026-12-23-move-ev.md`).

The answer key's sampler asks its weighing network about GUESSED hands of a seat at a seen choice.
The stored practice rows (`sampler_student.py generate`) hold each decision with the mover's real
hand only, so no fit ever saw a hand that the mover did not hold. Here every kept turn decision of
the fit hands gets rows in which the mover holds other tiles:

* a discard is drawn from the teacher's own odds on the real hand (the "seen choice");
* some concealed tiles are swapped for tiles the mover cannot see (`State::with_hand`), the thrown
  kind stays in the hand, so the seen choice is open to the new hand;
* in some rows the tile "just drawn" is another tile of the hand (the sampler's lines differ in
  that);
* the teacher's odds on the new row are the target.

Only hands of the fit set are used (seed not a multiple of 20): the held-out hands stay unseen in
any form. A row is the mover's own input row, as in the stored chunks, with the same arrays, plus
`act` (the drawn discard), `swaps` (tiles swapped) and `redrawn`. Printed: counts only.

    python experiments/swap_gen.py --out <student dir> --teacher <mjnn> [--hands 16000]
        [--chunk 250] [--procs 2]
"""

from __future__ import annotations

import argparse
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sampler_student as ss  # noqa: E402
from mahjong._core import net_forward, net_inputs  # noqa: E402
from mahjong.rl.distill_value import PHASES, hand_states, mover  # noqa: E402

NUM_ACTIONS = ss.NUM_ACTIONS
#: The second row of a decision, in turn: (tiles swapped, another tile is the drawn one).
SECOND = [(2, False), (1, True), (3, False), (0, True)]


def swapped(s: Any, seat: int, kind: int, j: int, redraw: bool, rng: np.random.Generator) -> Any:
    """The same turn with `j` concealed tiles of the mover swapped for unseen ones; the thrown kind
    stays, and the drawn tile too unless `redraw`. None when it cannot be built or nothing
    changed."""
    obs = s.observation(seat)
    hand = list(s.hand(seat))
    drawn = obs["last_drawn"]
    if redraw and drawn is None:
        return None
    unseen = list(obs["unseen"])[:34]
    pool = list(hand)
    pool.remove(kind)
    if drawn is not None and not redraw and drawn != kind:
        pool.remove(drawn)
    bag = [t for t in range(34) for _ in range(unseen[t])]
    if len(pool) < j or len(bag) < j:
        return None
    outs = [pool[i] for i in rng.choice(len(pool), size=j, replace=False)] if j else []
    ins = [bag[i] for i in rng.choice(len(bag), size=j, replace=False)] if j else []
    if set(outs) & set(ins):
        return None
    new = list(hand)
    for t in outs:
        new.remove(t)
    new += ins
    if redraw:
        other = [t for t in new if t != drawn]
        if not other:
            return None
        drawn = int(other[rng.integers(len(other))])
    return s.with_hand(sorted(new), drawn)


def log_odds(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    z = np.where(legal, logits.astype(np.float64), -1e9)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def forward(teacher: str, states: list[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The movers' input rows, the teacher's outputs and the legal masks."""
    xb, _, (inp, _) = net_inputs(teacher, states)
    yb, (_, width) = net_forward(teacher, xb)
    if inp != ss.INPUT_LEN or width != ss.OUTPUT_LEN:
        raise ValueError(f"the teacher reads {inp} inputs and writes {width} outputs")
    x = np.frombuffer(xb, dtype="<f4").reshape(len(states), inp)
    y = np.frombuffer(yb, dtype="<f4").reshape(len(states), width)
    legal = np.zeros((len(states), NUM_ACTIONS), dtype=bool)
    for i, s in enumerate(states):
        legal[i, list(s.legal_actions())] = True
    return x, y, legal


def chunk_arrays(c: int, seeds: range, teacher: str) -> dict[str, np.ndarray]:
    spec = f"net:path={teacher},temperature=1"
    rng = np.random.default_rng([97, c])
    real: list[Any] = []
    meta0: list[tuple[int, int, int, int]] = []
    for seed in seeds:
        if seed % ss.HOLD == 0:
            continue
        for i, s in enumerate(hand_states(seed, spec)):
            codes = s.legal_actions()
            if s.phase() != "turn" or len(codes) < 2 or ss.WIN_CODES.intersection(codes):
                continue
            real.append(s)
            meta0.append((seed, i, mover(s), PHASES[s.phase()]))
    _, y0, legal0 = forward(teacher, real)
    lp0 = log_odds(y0[:, :NUM_ACTIONS], legal0)
    states: list[Any] = []
    meta: list[tuple[int, int, int, int]] = []
    act: list[int] = []
    swaps: list[int] = []
    redrawn: list[bool] = []
    g = 0
    for i, s in enumerate(real):
        p = np.exp(lp0[i])
        kind = int(rng.choice(NUM_ACTIONS, p=p / p.sum()))
        if kind >= 34:
            continue
        seat = mover(s)
        for j, redraw in ((1, False), SECOND[g % len(SECOND)]):
            s2 = swapped(s, seat, kind, j, redraw, rng)
            if s2 is None:
                continue
            codes = s2.legal_actions()
            if kind not in codes or len(codes) < 2 or ss.WIN_CODES.intersection(codes):
                continue
            states.append(s2)
            meta.append(meta0[i])
            act.append(kind)
            swaps.append(j)
            redrawn.append(redraw)
        g += 1
    x, y, legal = forward(teacher, states)
    x16 = x[:, : ss.HIST0].astype(np.float16)
    err = float(np.abs(x16.astype(np.float32) - x[:, : ss.HIST0]).max())
    if err > 2e-3:
        raise ValueError(f"float16 loses {err} on an input")
    idx, codes8 = ss.pack_history(x[:, ss.HIST0 :])
    return {
        "x": x16,
        "hist_idx": idx,
        "hist_codes": codes8,
        "logits": y[:, :NUM_ACTIONS].copy(),
        "value": y[:, ss.OUTPUT_LEN - ss.VALUE_LEN :].copy(),
        "legal": np.packbits(legal, axis=1),
        "meta": np.asarray(meta, dtype=np.int32),
        "act": np.asarray(act, dtype=np.uint8),
        "swaps": np.asarray(swaps, dtype=np.uint8),
        "redrawn": np.asarray(redrawn, dtype=bool),
    }


def _write_chunk(job: tuple[int, int, int, str, str]) -> str:
    c, chunk, hands, teacher, out = job
    path = Path(out) / f"chunk-{c:04d}.npz"
    t0 = time.perf_counter()
    seeds = range(ss.SEED0 + c * chunk, ss.SEED0 + min(hands, (c + 1) * chunk))
    arrays = chunk_arrays(c, seeds, teacher)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)  # type: ignore[arg-type]
    os.replace(tmp, path)
    by = {j: int((arrays["swaps"] == j).sum()) for j in range(4)}
    return (
        f"{time.strftime('%H:%M:%S')} chunk {c}: hands {seeds.start}-{seeds.stop - 1}, "
        f"{len(arrays['meta'])} rows, by tiles swapped {by},"
        f" {int(arrays['redrawn'].sum())} redrawn, "
        f"{time.perf_counter() - t0:.0f} s"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--hands", type=int, default=16_000)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--dir", default="data-swap")
    a = ap.parse_args()
    data = Path(a.out) / a.dir
    data.mkdir(parents=True, exist_ok=True)
    todo = [
        (c, a.chunk, a.hands, a.teacher, str(data))
        for c in range(math.ceil(a.hands / a.chunk))
        if not (data / f"chunk-{c:04d}.npz").exists()
    ]
    os.environ["RAYON_NUM_THREADS"] = "1"
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for line in pool.imap_unordered(_write_chunk, todo):
            print(line, flush=True)


if __name__ == "__main__":
    main()
