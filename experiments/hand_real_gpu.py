"""Self-play hands for the hand model, with the network's pass on the graphics card.

`hand_real.py generate` plays each hand in Rust, one network pass a move on one CPU thread:
100,000 hands took 67 minutes on 7 threads. Here many hands are played in lockstep: each
step asks `net_inputs` (Rust) for the input rows of every hand waiting on a move, runs the
benchmark network's trainer checkpoint (`drawluck.CKPT`, exported as `drawluck.NET`) on the
graphics card, and applies one move to each hand. The deals (`HkState(seed)`), the kept
decisions and every row are `hand_real.hand_rows`'s, unchanged: only who computes the move
chances changes.

Moves as the Rust agent `net:path=<NET>,temperature=1` makes them (`NetAtTemperature`): a
legal win is always declared; otherwise a draw from the softmax of the legal moves' policy
logits. Before playing, the PyTorch logits are checked against the Rust export
(`net_forward`) on the first hands' first decisions.

    python hand_real_gpu.py --out <dir> --hands 100000 --first 1000 --seed0 3000000
        --chunk 100 --envs 2048 --device cuda

Chunk `c` holds the hands with seeds `seed0 + c * chunk` on, as `hand_real.py` numbers
them, so `--first 1000` with the same `seed0` continues the first 100,000 hands
(chunks 0-999) with new deals. Chunks already written are skipped (resumable).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import hand_real as hr
import numpy as np
import torch
from mahjong import drawluck
from mahjong._core import HkState, net_forward, net_inputs
from mahjong.rl.cnn import SuitCNN

#: Action codes of a win, as `mahjong_hk::Action::code` (self-drawn, on a discard).
WINS = (34, 104)


def load_net(device: torch.device) -> SuitCNN:
    net = SuitCNN.load(Path(drawluck.CKPT))
    return net.to(device).eval()


def rows_of(states: list[HkState]) -> np.ndarray:
    xb, _, (inp, _) = net_inputs(drawluck.NET, states)
    return np.frombuffer(xb, dtype="<f4").reshape(len(states), inp)


def check_net(net: SuitCNN, device: torch.device, seeds: list[int]) -> float:
    """Largest gap between the PyTorch and Rust policy logits on the legal moves of the
    first decisions of `seeds` (a few moves played at random to reach later phases)."""
    rng = np.random.default_rng(0)
    states = []
    for seed in seeds:
        s = HkState(seed)
        for _ in range(int(rng.integers(0, 60))):
            if s.is_terminal():
                break
            legal = s.legal_actions()
            s.apply(int(legal[int(rng.integers(len(legal)))]))
        if not s.is_terminal() and s.current_player() is not None:
            states.append(s)
    x = rows_of(states)
    yb, (inp, out) = net_forward(drawluck.NET, np.ascontiguousarray(x).tobytes())
    y = np.frombuffer(yb, dtype="<f4").reshape(len(states), out)
    with torch.no_grad():
        p = net(torch.from_numpy(x.copy()).to(device))[0].float().cpu().numpy()
    width = p.shape[1]
    worst = 0.0
    for k, s in enumerate(states):
        legal = np.asarray(s.legal_actions(), dtype=np.int64)
        gap = np.abs(p[k, legal] - y[k, :width][legal]).max()
        worst = max(worst, float(gap))
    print(f"network check: {len(states)} positions, rust rows {inp} wide, {out} outputs, "
          f"largest policy gap on legal moves {worst:.2e}", flush=True)
    return worst


def play_many(
    seeds: list[int], net: SuitCNN, device: torch.device, envs: int, gen: torch.Generator
) -> dict[int, list[int]]:
    """Every hand of `seeds` played to the end, `envs` at a time; seed -> action codes."""
    todo = list(reversed(seeds))
    live: list[tuple[int, HkState, list[int]]] = []
    done: dict[int, list[int]] = {}

    def refill() -> None:
        while len(live) < envs and todo:
            seed = todo.pop()
            live.append((seed, HkState(seed), []))

    refill()
    while live:
        states = [g[1] for g in live]
        legal = [s.legal_actions() for s in states]
        x = torch.from_numpy(rows_of(states).copy()).to(device, non_blocking=True)
        with torch.no_grad():
            logits = net(x)[0].float()
        ok = torch.zeros_like(logits, dtype=torch.bool)
        r = np.repeat(np.arange(len(legal)), [len(a) for a in legal])
        c = np.concatenate([np.asarray(a, dtype=np.int64) for a in legal])
        ok[torch.from_numpy(r).to(device), torch.from_numpy(c).to(device)] = True
        probs = torch.softmax(logits.masked_fill(~ok, float("-inf")), dim=1)
        picks = torch.multinomial(probs, 1, generator=gen)[:, 0].cpu().numpy()
        keep = []
        for (seed, s, acts), a_legal, a in zip(live, legal, picks, strict=True):
            win = next((w for w in a_legal if w in WINS), None)
            if win is None:
                win = a_legal[0] if len(a_legal) == 1 else a
            move = int(win)
            s.apply(move)
            acts.append(move)
            if s.is_terminal():
                done[seed] = acts
            else:
                keep.append((seed, s, acts))
        live = keep
        refill()
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hands", type=int, default=100000)
    ap.add_argument("--first", type=int, default=0, help="index of the first chunk")
    ap.add_argument("--seed0", type=int, default=3_000_000)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--late-from", type=int, default=48)
    ap.add_argument("--late-every", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-gap", type=float, default=1e-3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    # Full float32 on the graphics card (no TF32), as the Rust export computes.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    note = {k: v for k, v in vars(args).items() if k not in ("out",)}
    note["out"] = str(args.out)
    meta = args.out / "data" / f"meta-gpu-{args.first}.json"
    meta.write_text(json.dumps(note), encoding="utf-8")
    net = load_net(device)
    first_seed = args.seed0 + args.first * args.chunk
    gap = check_net(net, device, list(range(first_seed, first_seed + 64)))
    if gap > args.max_gap:
        raise SystemExit(f"the PyTorch network differs from the Rust export by {gap:.2e}")
    gen = torch.Generator(device=device).manual_seed(args.seed0 + args.first)
    chunks = range(args.first, args.first + (args.hands + args.chunk - 1) // args.chunk)
    # Several chunks a round, so that `envs` hands are in flight.
    per_round = max(1, args.envs // args.chunk)
    t0 = time.perf_counter()
    made = 0
    for lo in range(0, len(chunks), per_round):
        todo = [c for c in chunks[lo : lo + per_round]
                if not (args.out / "data" / f"chunk-{c:04d}.npz").exists()]
        if not todo:
            continue
        seeds = [args.seed0 + c * args.chunk + j for c in todo for j in range(args.chunk)]
        t1 = time.perf_counter()
        actions = play_many(seeds, net, device, args.envs, gen)
        t2 = time.perf_counter()
        played = hr.play_to_end
        hr.play_to_end = lambda start, spec, seed, done=actions: done[seed]  # just played
        try:
            for c in todo:
                path = args.out / "data" / f"chunk-{c:04d}.npz"
                arrays = hr.hand_rows(
                    range(args.seed0 + c * args.chunk, args.seed0 + (c + 1) * args.chunk),
                    args.every, args.late_from, args.late_every,
                )
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **arrays)  # type: ignore[arg-type]
                tmp.replace(path)
        finally:
            hr.play_to_end = played
        made += len(seeds)
        moves = sum(len(a) for a in actions.values())
        print(f"{time.strftime('%H:%M:%S')} chunks {todo[0]}-{todo[-1]}: {len(seeds)} hands, "
              f"{moves} moves, play {t2 - t1:.0f} s, rows {time.perf_counter() - t2:.0f} s; "
              f"{made} hands in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
