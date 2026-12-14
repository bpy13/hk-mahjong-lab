"""The other players' hands, learned from the network's own play
(study `docs/study-results/2026-12-15-review-late.md`).

The review reads a move on guessed layouts of the hidden tiles. The app's guess comes from a
hand reading trained on other bots' games, one tile kind at a time, and late in a hand it is
far from what the play allows. In self-play of the app's network the real hidden tiles are a
fair draw of what the player to act could not see. So a model fitted to them, read from the
network's own input row, learns the fair guess with no sampler. This file makes the data;
`hand_model.py` fits the model, scores it on held-out hands and draws layouts from it.

`generate` plays hands by seed with the network at every seat (temperature 1, the
benchmark's play) and keeps, for some decisions, what the player to act sees and what it
could not see:

    python experiments/hand_real.py generate --out <dir> --hands 40000 --procs 7

Rows of a chunk (`data/chunk-*.npz`), one a kept decision:

* `x_ptr`, `x_idx`, `x_val`: the network's input row of the player to act, non-zero entries
  only (row `r` is `x_idx[x_ptr[r]:x_ptr[r+1]]` with values `x_val[...]`, float16). The row
  holds nothing that tells a drawn tile from a hand tile.
* `hands`: the three other seats' concealed tiles as counts (next, across, previous; 34 kinds).
* `unseen`: copies of each kind the player to act cannot see.
* `act`, `legal`: the move played and the legal moves (bits, `np.packbits`).
* `ret`: the hand's real result in points, four relative seats.
* `dealin`, `pay`: for a discard decision and each tile kind, 1 when another seat wins on it
  at once with the real hands (0 when not, -1 when the kind is no legal discard), and the
  player's points for the hand then (every seat that may win does, as `evdanger`).
* `disc`: discards made before the decision; `meta`: seed, decision index in the hand, seat,
  phase, wall tiles left; `deal`: a number that names the deal (to keep test hands out).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
from mahjong import drawluck
from mahjong._core import HkState, net_inputs, play_to_end

#: Phase codes kept with each position (as `mahjong.rl.distill_value.PHASES`).
PHASES = {"turn": 0, "claim": 1, "rob": 2, "flower": 3}
KINDS = 34
#: Action codes: a discard of kind `k` is `k`; these two as `mahjong_hk::Action::code`.
PASS, WIN = 103, 104
#: Stages by discards made, as the review study's tables.
STAGES = ((0, 24), (24, 48), (48, 60), (60, 999))


def deal_id(state: HkState) -> int:
    """A number that names a deal: the four dealt hands and the undrawn wall."""
    text = json.dumps([[state.hand(s) for s in range(4)], state.wall()])
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little") >> 1


def counts(tiles: list[int]) -> np.ndarray:
    return np.bincount(np.asarray(tiles, dtype=np.int64), minlength=KINDS)[:KINDS].astype(np.uint8)


def deal_in(state: HkState, seat: int, tile: int) -> int | None:
    """`seat`'s points for the hand if it discards `tile` now and every seat that may win on
    it does; `None` when nobody wins on it (as `evdanger`'s `deal_in`)."""
    s = state.copy()
    s.apply(tile)
    while s.phase() == "claim" and s.current_player() is not None:
        legal = s.legal_actions()
        if WIN in legal:
            s.apply(WIN)
        elif PASS in legal:
            s.apply(PASS)
        else:
            break
    if not s.is_terminal():
        return None
    result = s.result()
    if not result["wins"]:
        return None
    return int(result["deltas"][seat])


def sparse_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of `x` as non-zero entries: row starts, column indices, values."""
    rows, cols = np.nonzero(x)
    ptr = np.zeros(len(x) + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=len(x)), out=ptr[1:])
    return ptr, cols.astype(np.uint16), x[rows, cols].astype(np.float16)


def hand_rows(seeds: range, every: int, late_from: int, late_every: int) -> dict[str, np.ndarray]:
    """One chunk: kept decisions of the hands `seeds`. A hand keeps one decision in `every`
    (one in `late_every` from `late_from` discards on); which ones turns with the seed."""
    spec = drawluck.net_spec(drawluck.NET, 1.0)
    width = drawluck_actions()
    states: list[HkState] = []
    cols: dict[str, list[Any]] = {
        k: [] for k in ("hands", "unseen", "act", "legal", "ret", "dealin", "pay", "disc", "meta")
    }
    deals = []
    for seed in seeds:
        start = HkState(seed)
        deal = deal_id(start)
        actions = list(play_to_end(start, spec, seed))
        s = start.copy()
        made, step = 0, 0
        kept: list[tuple[HkState, int, int, int]] = []
        for a in actions:
            seat = s.current_player()
            if seat is not None:
                gap = late_every if made >= late_from else every
                if (step + seed) % gap == 0:
                    kept.append((s.copy(), a, made, step))
                step += 1
            if s.phase() == "turn" and a < KINDS:
                made += 1
            s.apply(a)
        deltas = s.result()["deltas"]
        for state, a, made_before, at in kept:
            seat = state.current_player()
            assert seat is not None
            legal = state.legal_actions()
            obs = state.observation(seat)
            bits = np.zeros(width, dtype=np.uint8)
            bits[legal] = 1
            dealin = np.full(KINDS, -1, dtype=np.int8)
            pay = np.zeros(KINDS, dtype=np.int16)
            if state.phase() == "turn":
                for tile in legal:
                    if tile < KINDS:
                        lost = deal_in(state, seat, tile)
                        dealin[tile] = 0 if lost is None else 1
                        pay[tile] = 0 if lost is None else lost
            states.append(state)
            cols["hands"].append([counts(state.hand((seat + j) % 4)) for j in (1, 2, 3)])
            cols["unseen"].append(np.frombuffer(bytes(obs["unseen"]), dtype=np.uint8))
            cols["act"].append(a)
            cols["legal"].append(np.packbits(bits))
            cols["ret"].append([deltas[(seat + j) % 4] for j in range(4)])
            cols["dealin"].append(dealin)
            cols["pay"].append(pay)
            cols["disc"].append(made_before)
            cols["meta"].append((seed, at, seat, PHASES[state.phase()], obs["wall_remaining"]))
            deals.append(deal)
    xb, _, (inp, _) = net_inputs(drawluck.NET, states)
    ptr, idx, val = sparse_rows(np.frombuffer(xb, dtype="<f4").reshape(len(states), inp))
    return {
        "x_ptr": ptr,
        "x_idx": idx,
        "x_val": val,
        "hands": np.asarray(cols["hands"], dtype=np.uint8),
        "unseen": np.asarray(cols["unseen"], dtype=np.uint8),
        "act": np.asarray(cols["act"], dtype=np.int16),
        "legal": np.asarray(cols["legal"], dtype=np.uint8),
        "ret": np.asarray(cols["ret"], dtype=np.float32),
        "dealin": np.asarray(cols["dealin"], dtype=np.int8),
        "pay": np.asarray(cols["pay"], dtype=np.int16),
        "disc": np.asarray(cols["disc"], dtype=np.int16),
        "meta": np.asarray(cols["meta"], dtype=np.int32),
        "deal": np.asarray(deals, dtype=np.int64),
    }


def drawluck_actions() -> int:
    """How many action codes there are (the width of `legal` before packing)."""
    from mahjong._core import NUM_ACTION_CODES

    return int(NUM_ACTION_CODES)


def make_chunk(job: tuple[str, int, int, int, int, int, int, int]) -> str:
    out, index, seed0, chunk, hands, every, late_from, late_every = job
    path = Path(out) / "data" / f"chunk-{index:04d}.npz"
    if path.exists():
        return f"chunk {index}: already there"
    t0 = time.perf_counter()
    seeds = range(seed0 + index * chunk, seed0 + min(hands, (index + 1) * chunk))
    arrays = hand_rows(seeds, every, late_from, late_every)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)  # type: ignore[arg-type]
    tmp.replace(path)
    rows = len(arrays["disc"])
    return (
        f"{time.strftime('%H:%M:%S')} chunk {index}: hands {seeds.start}-{seeds.stop - 1}, "
        f"{rows} positions, {len(arrays['x_idx']) / max(rows, 1):.0f} inputs a position, "
        f"{time.perf_counter() - t0:.0f} s"
    )


def generate(
    out: Path,
    hands: int,
    chunk: int,
    seed0: int,
    procs: int,
    every: int,
    late_from: int,
    late_every: int,
) -> None:
    (out / "data").mkdir(parents=True, exist_ok=True)
    note = {"hands": hands, "chunk": chunk, "seed0": seed0, "every": every}
    note = {**note, "late_from": late_from, "late_every": late_every}
    (out / "data" / "meta.json").write_text(json.dumps(note), encoding="utf-8")
    jobs = [
        (str(out), c, seed0, chunk, hands, every, late_from, late_every)
        for c in range(math.ceil(hands / chunk))
    ]
    with mp.get_context("spawn").Pool(procs) as pool:
        for line in pool.imap_unordered(make_chunk, jobs):
            print(line, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--hands", type=int, default=40000)
    g.add_argument("--chunk", type=int, default=100)
    g.add_argument("--seed0", type=int, default=3_000_000)
    g.add_argument("--procs", type=int, default=6)
    g.add_argument("--every", type=int, default=4)
    g.add_argument("--late-from", type=int, default=48)
    g.add_argument("--late-every", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "generate":
        generate(
            args.out,
            args.hands,
            args.chunk,
            args.seed0,
            args.procs,
            args.every,
            args.late_from,
            args.late_every,
        )


if __name__ == "__main__":
    main()
