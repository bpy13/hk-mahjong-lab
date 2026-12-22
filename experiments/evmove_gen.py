"""Practice hands for a per-move EV reading (study `docs/study-results/2026-12-23-move-ev.md`).

The answer key prices a move as the mover's average final points over layouts of what it
cannot see, the benchmark network (temperature 1) in every seat to the end of the hand. When
that network plays every seat, the real deal is a fair draw of those layouts at any decision
picked by a rule that looks no further than the decision (`crates/evcheck/src/positions.rs`).
So the mover's real final points after a move are one fair draw of the key's figure for that
move, and a least-squares fit from what the mover sees to those points learns the figure with
no play-outs and no guessed hands.

The network's own play gives such a draw for the move it chose. For the other moves a hand
is branched: at some decisions (a fixed chance a decision by stage, drawn before the move is
known) a copy of the hand plays one other legal move, each as likely as the next, and is then
played on by the network as the hand itself. The hand and its branches share every later
random number (one uniform number a seat, phase, wall count and number of melds), so a branch
that changes little ends as the hand does and the difference between the two results is far
steadier than either: the pairing the key's own play-outs use. A seat that decides twice at
one phase, wall count and number of melds (a second claim before the next draw) gets the same
number both times: 5 of 38,812 numbers in the first 500 hands (`evmove_play.py --practice`).

    python evmove_gen.py --out <dir> --hands 200000 --first 0 --device cuda

Run from a frozen package as `hand_real_gpu.py` (its network check and input rows are used).
Chunk `c` (`data/chunk-<c>.npz`) holds the hands with seeds `seed0 + c * chunk` on; chunks
already written are skipped. A chunk stores, for every hand, its moves (`a_code`, with the
seat to act, phase, legal-move count and discards made before each) and the four seats' final
points (`deltas`), and for every branch the hand (`b_hand`), the number of moves before the
decision (`b_t`), the move the hand played (`b_main`), the branch's move (`b_move`), its
later moves (`b_code`) and its final points (`b_deltas`). Positions are rebuilt by replaying
the moves on `HkState(seed)`; no input row and no hidden tile is stored.

`--same` is a self-check: every branch plays the hand's own move, so it must end as the hand.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import hand_real_gpu as hg
import numpy as np
import torch
from mahjong._core import HkState

#: Action codes of a win, as `mahjong_hk::Action::code` (self-drawn, on a discard).
WINS = (34, 104)
PHASES = {"turn": 0, "claim": 1, "rob": 2, "flower": 3}
#: Discards made from which the middle and the late stage start (as the answer-key study).
STAGES = (24, 48)
#: Keys that keep the random streams apart.
PLAY, PICK, MOVE = 1, 2, 3


def mix(z: np.ndarray) -> np.ndarray:
    """SplitMix64's finaliser on a uint64 array (`crates/evcheck/src/lib.rs::mix`)."""
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def unit(*keys: np.ndarray) -> np.ndarray:
    """One uniform number in [0, 1) a row, fixed by the row's keys."""
    z = np.zeros(len(keys[0]), dtype=np.uint64)
    for k in keys:
        z = mix(z ^ np.asarray(k, dtype=np.uint64))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0**-53


def stage_of(discards: int) -> int:
    return 0 if discards < STAGES[0] else 1 if discards < STAGES[1] else 2


def is_meld(code: int) -> bool:
    """A kong declared or a discard claimed: the moves that add a meld."""
    return 35 <= code <= 102 or 105 <= code <= 133


class Line:
    """One hand being played: the hand itself (`branch` is None) or a branch of it."""

    __slots__ = ("seed", "state", "acts", "melds", "disc", "hand", "branch", "steps")

    def __init__(self, seed: int, state: HkState, hand: int, melds: int, disc: int) -> None:
        self.seed = seed
        self.state = state
        self.acts: list[int] = []
        self.melds = melds
        self.disc = disc
        self.hand = hand
        self.branch: tuple[int, ...] | None = None
        #: The hand itself: seat, phase, legal moves and discards made, before each move.
        self.steps: list[tuple[int, int, int, int]] = []


def choose(
    net: torch.nn.Module,
    device: torch.device,
    states: list[HkState],
    legal: list[list[int]],
    u: np.ndarray,
    batch: int = 4096,
) -> list[int]:
    """The network's move at temperature 1 for each state: the legal move whose stretch of
    the cumulative chances (in the order of the action codes) holds the state's number `u`."""
    out: list[int] = []
    for lo in range(0, len(states), batch):
        part, part_legal = states[lo : lo + batch], legal[lo : lo + batch]
        x = torch.from_numpy(hg.rows_of(part).copy()).to(device, non_blocking=True)
        with torch.no_grad():
            logits = net(x)[0].double()
        ok = torch.zeros(logits.shape, dtype=torch.bool, device=device)
        r = np.repeat(np.arange(len(part_legal)), [len(a) for a in part_legal])
        c = np.concatenate([np.asarray(a, dtype=np.int64) for a in part_legal])
        ok[torch.from_numpy(r).to(device), torch.from_numpy(c).to(device)] = True
        logits = logits.masked_fill(~ok, float("-inf"))
        cum = torch.cumsum(torch.softmax(logits, dim=1), dim=1)
        at = torch.from_numpy(u[lo : lo + batch]).to(device) * cum[:, -1]
        pick = (cum <= at[:, None]).sum(1).clamp(max=logits.shape[1] - 1).cpu().numpy()
        best = logits.argmax(1).cpu().numpy()
        for a_legal, a, top in zip(part_legal, pick, best, strict=True):
            out.append(int(a) if int(a) in a_legal else int(top))
    return out


def play_round(
    seeds: list[int],
    net: torch.nn.Module,
    device: torch.device,
    rates: tuple[float, ...],
    same: bool,
) -> tuple[list[Line], list[Line]]:
    """The hands of `seeds` and their branches, all played to the end in lockstep."""
    live = [Line(seed, HkState(seed), k, 0, 0) for k, seed in enumerate(seeds)]
    hands: list[Line] = list(live)
    branches: list[Line] = []
    while live:
        legal = [ln.state.legal_actions() for ln in live]
        seats = [ln.state.current_player() for ln in live]
        phases = [PHASES[ln.state.phase()] for ln in live]
        moves: list[int] = [0] * len(live)
        ask: list[int] = []
        for i, a in enumerate(legal):
            win = next((w for w in a if w in WINS), None)
            if win is not None:
                moves[i] = win
            elif len(a) == 1:
                moves[i] = a[0]
            else:
                ask.append(i)
        if ask:
            u = unit(
                np.array([live[i].seed for i in ask], dtype=np.uint64),
                np.full(len(ask), PLAY, dtype=np.uint64),
                np.array([seats[i] for i in ask], dtype=np.uint64),
                np.array([phases[i] for i in ask], dtype=np.uint64),
                np.array([len(live[i].state.wall()) for i in ask], dtype=np.uint64),
                np.array([live[i].melds for i in ask], dtype=np.uint64),
            )
            picked = choose(net, device, [live[i].state for i in ask], [legal[i] for i in ask], u)
            for i, a in zip(ask, picked, strict=True):
                moves[i] = a
        # The hands' decisions that branch: drawn from the hand's seed and the move's number.
        own = [i for i, ln in enumerate(live) if ln.branch is None and len(legal[i]) > 1]
        if own:
            seed_key = np.array([live[i].seed for i in own], dtype=np.uint64)
            step_key = np.array([len(live[i].acts) for i in own], dtype=np.uint64)
            pick = unit(seed_key, np.full(len(own), PICK, dtype=np.uint64), step_key)
            which = unit(seed_key, np.full(len(own), MOVE, dtype=np.uint64), step_key)
            for i, p, w in zip(own, pick, which, strict=True):
                ln = live[i]
                if p >= rates[stage_of(ln.disc)]:
                    continue
                others = [a for a in legal[i] if a != moves[i]]
                other = moves[i] if same else others[min(int(w * len(others)), len(others) - 1)]
                b = Line(ln.seed, ln.state.copy(), ln.hand, ln.melds, ln.disc)
                at = (len(ln.acts), seats[i], ln.disc, phases[i])
                b.branch = (*at, len(legal[i]), moves[i], other)
                b.state.apply(other)
                b.melds += is_meld(other)
                b.disc += phases[i] == 0 and other < 34
                branches.append(b)
                if not b.state.is_terminal():
                    live.append(b)
                    # The branch moves from the next step on.
                    legal.append([])
                    moves.append(-1)
                    seats.append(-1)
                    phases.append(-1)
        keep = []
        for ln, a_legal, seat, phase, move in zip(live, legal, seats, phases, moves, strict=True):
            if move >= 0:
                if ln.branch is None:
                    ln.steps.append((seat, phase, min(len(a_legal), 255), min(ln.disc, 255)))
                ln.state.apply(move)
                ln.acts.append(move)
                ln.melds += is_meld(move)
                ln.disc += phase == 0 and move < 34
            if not ln.state.is_terminal():
                keep.append(ln)
        live = keep
    return hands, branches


def final(line: Line) -> list[int]:
    result = line.state.result()
    assert result is not None
    return [int(v) for v in result["deltas"]]


def pack(lists: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    ptr = np.zeros(len(lists) + 1, dtype=np.int64)
    np.cumsum([len(a) for a in lists], out=ptr[1:])
    flat = np.concatenate([np.asarray(a, dtype=np.uint8) for a in lists]) if lists else []
    return ptr, np.asarray(flat, dtype=np.uint8)


def chunk_arrays(hands: list[Line], branches: list[Line]) -> dict[str, np.ndarray]:
    """One chunk: `hands` (numbered 0 on in this chunk) and the branches of those hands."""
    first = hands[0].hand
    a_ptr, a_code = pack([ln.acts for ln in hands])
    steps = np.array([s for ln in hands for s in ln.steps], dtype=np.uint8).reshape(-1, 4)
    b_ptr, b_code = pack([ln.acts for ln in branches])
    info = np.array([ln.branch for ln in branches], dtype=np.int64).reshape(-1, 7)
    return {
        "seed": np.array([ln.seed for ln in hands], dtype=np.int64),
        "deltas": np.array([final(ln) for ln in hands], dtype=np.int16).reshape(-1, 4),
        "a_ptr": a_ptr,
        "a_code": a_code,
        "a_seat": steps[:, 0],
        "a_phase": steps[:, 1],
        "a_legal": steps[:, 2],
        "a_disc": steps[:, 3],
        "b_hand": np.array([ln.hand - first for ln in branches], dtype=np.int32),
        "b_t": info[:, 0].astype(np.int32),
        "b_seat": info[:, 1].astype(np.uint8),
        "b_disc": info[:, 2].astype(np.int16),
        "b_phase": info[:, 3].astype(np.uint8),
        "b_legal": info[:, 4].astype(np.int16),
        "b_main": info[:, 5].astype(np.uint8),
        "b_move": info[:, 6].astype(np.uint8),
        "b_deltas": np.array([final(ln) for ln in branches], dtype=np.int16).reshape(-1, 4),
        "b_ptr": b_ptr,
        "b_code": b_code,
    }


def pair_note(arrays: dict[str, np.ndarray]) -> dict[str, list[float]]:
    """By stage: branches, the spread of the mover's points in the hand and in the branch,
    the spread of their difference and how alike the two are (correlation)."""
    seat = arrays["b_seat"].astype(np.int64)
    at = np.arange(len(seat))
    g = arrays["deltas"][arrays["b_hand"], seat].astype(np.float64)
    h = arrays["b_deltas"][at, seat].astype(np.float64)
    stage = np.digitize(arrays["b_disc"], STAGES)
    note: dict[str, list[float]] = {}
    for k, name in enumerate(("early", "middle", "late")):
        m = stage == k
        if m.sum() < 3:
            continue
        corr = float(np.corrcoef(g[m], h[m])[0, 1]) if g[m].std() > 0 and h[m].std() > 0 else 1.0
        note[name] = [
            int(m.sum()),
            round(float(g[m].std()), 2),
            round(float(h[m].std()), 2),
            round(float((h[m] - g[m]).std()), 2),
            round(corr, 3),
            round(float((h[m] - g[m]).mean()), 2),
        ]
    return note


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hands", type=int, default=100000)
    ap.add_argument("--first", type=int, default=0, help="index of the first chunk")
    ap.add_argument("--seed0", type=int, default=40_000_000)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--round", type=int, default=2000, help="hands played in lockstep")
    ap.add_argument(
        "--rates",
        default="0.06,0.08,0.12",
        help="chance that a decision branches: early, middle, late",
    )
    ap.add_argument("--same", action="store_true", help="self-check: branches repeat the move")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-gap", type=float, default=1e-3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    # Full float32 on the graphics card (no TF32), as the Rust export computes.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    rates = tuple(float(v) for v in args.rates.split(","))
    if len(rates) != 3:
        raise SystemExit("--rates needs three numbers: early, middle, late")
    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    note = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (data / f"meta-{args.first}.json").write_text(json.dumps(note), encoding="utf-8")
    net = hg.load_net(device)
    first_seed = args.seed0 + args.first * args.chunk
    gap = hg.check_net(net, device, list(range(first_seed, first_seed + 64)))
    if gap > args.max_gap:
        raise SystemExit(f"the PyTorch network differs from the Rust export by {gap:.2e}")
    chunks = range(args.first, args.first + (args.hands + args.chunk - 1) // args.chunk)
    per_round = max(1, args.round // args.chunk)
    t0 = time.perf_counter()
    made = 0
    for lo in range(0, len(chunks), per_round):
        todo = [
            c for c in chunks[lo : lo + per_round] if not (data / f"chunk-{c:05d}.npz").exists()
        ]
        if not todo:
            continue
        seeds = [args.seed0 + c * args.chunk + j for c in todo for j in range(args.chunk)]
        t1 = time.perf_counter()
        hands, branches = play_round(seeds, net, device, rates, args.same)
        moves = sum(len(ln.acts) for ln in hands)
        more = sum(len(ln.acts) for ln in branches)
        notes = []
        for k, c in enumerate(todo):
            mine = hands[k * args.chunk : (k + 1) * args.chunk]
            lo_hand, hi_hand = mine[0].hand, mine[-1].hand
            arrays = chunk_arrays(mine, [b for b in branches if lo_hand <= b.hand <= hi_hand])
            path = data / f"chunk-{c:05d}.npz"
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **arrays)  # type: ignore[arg-type]
            tmp.replace(path)
            notes.append(arrays)
        made += len(seeds)
        merged = {
            "deltas": np.concatenate([a["deltas"] for a in notes]),
            "b_hand": np.concatenate([a["b_hand"] + k * args.chunk for k, a in enumerate(notes)]),
            **{k: np.concatenate([a[k] for a in notes]) for k in ("b_seat", "b_deltas", "b_disc")},
        }
        if args.same:
            seat = merged["b_seat"].astype(np.int64)
            alike = (merged["deltas"][merged["b_hand"]] == merged["b_deltas"]).all(1)
            print(
                f"self-check: {int(alike.sum())} of {len(seat)} branches end as their hand",
                flush=True,
            )
        print(
            f"{time.strftime('%H:%M:%S')} chunks {todo[0]}-{todo[-1]}: {len(seeds)} hands, "
            f"{moves} moves, {len(branches)} branches, {more} branch moves, "
            f"{time.perf_counter() - t1:.0f} s; pairs {json.dumps(pair_note(merged))}; "
            f"{made} hands in {time.perf_counter() - t0:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
