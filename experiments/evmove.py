"""A per-move EV reading taught on the network's own practice hands
(study `docs/study-results/2026-12-23-move-ev.md`).

`evmove_gen.py` plays hands with the benchmark network (temperature 1) in every seat and, at
some decisions, a branch that plays one other legal move. The mover's final points after a
move are one fair draw of what the answer key averages for that move, so a least-squares fit
from what the mover sees to those points learns the key's figure: one pass of a network a
decision, no play-outs and no guessed hands.

    python experiments/evmove.py check --data <dir> [--chunks 2]
    python experiments/evmove.py train --data <dir> --out <dir> --tag a [--lambdas 1,0.8]
    python experiments/evmove.py read --out <dir> --tag a-e2 --positions <file> --to <file>

Run from a frozen package as `evmove_gen.py`. `--data` is the generator's folder (its
`data/chunk-*.npz`). No input row is stored: worker processes replay each chunk's hands and
branches from their seeds and moves and encode the rows as they are needed (`chunk_rows`),
checking that every replay ends with the stored final points.

Rows. Every decision with more than one legal move of every seat of a hand, and in a branch
every such decision of the branch's mover. A row holds what the player to act sees (the
network's input row, less the inputs that carry another seat's drawn-tile mark, which no new
model may read), the move played, and the mover's final points in that line. A branch adds a
sample on the hand's row where it left the hand: the other move and the branch's final points.

Model. A copy of the benchmark network's trunk, trained on, with a head shaped as the
network's own move head (`move_real.MoveNet`): one figure in points for each action code.

Targets. With `lambda` 1 a sample's target is its line's final points: the plain fit, with no
bias and all of a hand's luck. Below 1 the target leans on the model's own figure at the
mover's later decisions in the same line (SARSA(lambda), a slow copy of the model as the
judge): `T = (1 - lambda) x Q(next decision, its move) + lambda x T(next)`, and the final
points at the line's last decision. That carries less luck and some of the model's own error.
`--lambdas` gives one value an epoch (the last one repeats).

Loss. Squared error on every row and, with `--branch-weight`, on every branch sample. A
branch and its hand share their tiles and their later luck, so their results move together;
`--pair-weight` adds the squared error of the gap between the branch's move and the hand's
move at the same decision, against the gap of the two targets, which that shared luck
cancels in part.

A stopped `train` goes on from its last saved state (`ev-<tag>.state.pt`, written every
`--save-minutes` and at each epoch's end) when the same command is run again; a state saved
under other arguments or other chunks is refused. `--seed` fixes the head's first weights,
the order of the chunks and the batches. `--half` runs the model's pass in 16-bit floats
(mixed precision: the weights, the loss and the steps stay in 32 bits), which takes about half
the graphics card's memory; its figures differ from a plain fit's in the last digits.

The last `--hold` chunks are never fitted (with `--held-from`, the `--hold` chunks from that
place on, so that hands made later can be fitted without changing the held-out ones;
`--mixed` then shuffles the fitted chunks, so that hands with and without branches share
their groups). With `--keep` below 1 a pass fits only that share of the hands' rows, drawn
anew in every epoch (the rows of one seat in one hand share their result, so more hands
teach more than more rows of the same hands); the rows where a branch leaves and the
branches' rows are always fitted. After every epoch the held-out chunks give, by stage: how much of
the results' spread the figures state, the mean residual on the hands' own moves and on the
branches' other moves, and how the gaps the model states between the branch's move and the
hand's move compare with the real gaps, in ten bins. `read` writes a figures file for a
positions file: `{"id", "moves": [{"move", "ev"}]}`, every legal move, for
`evclose_rows.py`, `evkey_score.py rows=` and `evclose_pick.py figures=`.

Reads real hidden tiles only as the practice hands' final points. A positions file's `wall`
and `actions` are used to replay the position to the mover's input row and are never shown.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

#: Width of the network's input row.
INPUTS = 4881
#: The inputs that carry another seat's drawn-tile mark (`hand_model.MARK_INPUTS`): the model
#: reads none of them.
MARK_INPUTS = sorted(
    {933 + 34 * p + t for p in (*range(9), 10, 11, 12) for t in range(34)}
    | {1409 + j for j in range(3, 12)}
    | {4685 + 2 * (24 * r + k) for r in (1, 2, 3) for k in range(24)}
)
#: Points a unit of the head's output.
SCALE = 32.0
#: Discards made from which the middle and the late stage start.
STAGES = (24, 48)
STAGE_NAMES = ("early", "middle", "late")
PHASES = {"turn": 0, "claim": 1, "rob": 2, "flower": 3}
ROW_KEYS = ("move", "g", "nxt", "seat", "disc", "phase", "kind")
EXTRA_KEYS = ("e_row", "e_move", "e_g", "e_nxt")
Rec = dict[str, Any]
Chunk = dict[str, np.ndarray]


def _sibling(name: str) -> Any:
    """Another script of this folder (the folder is no package)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


mr = _sibling("move_real")


# ----- rows of a chunk -------------------------------------------------------------------


def _worker_init() -> None:
    os.environ["RAYON_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _net_rows(states: list[Any]) -> np.ndarray:
    """The network's input rows for the player to act of each state."""
    from mahjong import drawluck
    from mahjong._core import net_inputs

    xb, _, (inp, _) = net_inputs(drawluck.NET, states)
    return np.frombuffer(xb, dtype="<f4").reshape(len(states), inp)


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
    rows are all made.
    """
    from mahjong._core import HkState

    encode = encode or _net_rows
    c = np.load(path)
    seed, deltas, a_ptr = c["seed"], c["deltas"], c["a_ptr"]
    a_code, a_seat, a_phase = c["a_code"], c["a_seat"], c["a_phase"]
    a_legal, a_disc = c["a_legal"], c["a_disc"]
    b_seat, b_move, b_deltas = c["b_seat"], c["b_move"], c["b_deltas"]
    b_ptr, b_code = c["b_ptr"], c["b_code"]
    at_step: dict[tuple[int, int], list[int]] = {}
    for j, (h, t) in enumerate(zip(c["b_hand"].tolist(), c["b_t"].tolist(), strict=True)):
        at_step.setdefault((h, t), []).append(j)
    keep = np.ones(INPUTS, dtype=bool)
    keep[MARK_INPUTS] = False

    pending: list[Any] = []
    counts: list[np.ndarray] = []
    idx: list[np.ndarray] = []
    val: list[np.ndarray] = []
    cols: dict[str, list[int]] = {k: [] for k in ROW_KEYS}
    extra: dict[str, list[int]] = {k: [] for k in EXTRA_KEYS}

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
    return {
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
    }


class Group:
    """Several chunks' rows on the device, numbered as one."""

    def __init__(self, chunks: list[Chunk], device: torch.device) -> None:
        rows = np.cumsum([0] + [len(c["move"]) for c in chunks])
        cells = np.cumsum([0] + [len(c["x_idx"]) for c in chunks])

        def cat(key: str, shift: np.ndarray | None = None) -> torch.Tensor:
            parts = []
            for k, c in enumerate(chunks):
                v = c[key]
                if shift is not None:
                    v = np.where(v >= 0, v.astype(np.int64) + shift[k], -1)
                parts.append(v)
            return torch.from_numpy(np.concatenate(parts)).to(device)

        self.device = device
        self.n = int(rows[-1])
        ptr = [c["x_ptr"][:-1] + cells[k] for k, c in enumerate(chunks)] + [cells[-1:]]
        self.ptr = torch.from_numpy(np.concatenate(ptr).astype(np.int64)).to(device)
        self.idx, self.val = cat("x_idx"), cat("x_val")
        self.move = cat("move").long()
        self.g = cat("g")
        self.nxt = cat("nxt", rows)
        self.depth = cat("depth").long()
        self.disc, self.kind = cat("disc").long(), cat("kind").long()
        self.e_row, self.e_nxt = cat("e_row", rows), cat("e_nxt", rows)
        self.e_move, self.e_g = cat("e_move").long(), cat("e_g")

    def dense(self, rows: torch.Tensor) -> torch.Tensor:
        """The input rows `rows` (indices on the device) as a dense batch."""
        starts = self.ptr[rows]
        lens = self.ptr[rows + 1] - starts
        place = torch.repeat_interleave(torch.arange(len(rows), device=self.device), lens)
        first = torch.cumsum(lens, 0) - lens
        take = torch.arange(int(lens.sum()), device=self.device) - first[place] + starts[place]
        x = torch.zeros((len(rows), INPUTS), dtype=torch.float32, device=self.device)
        x[place, self.idx[take].long()] = self.val[take].float()
        return x


# ----- the model -------------------------------------------------------------------------


class EvNet(nn.Module):
    """The benchmark network's trunk and a move head: points for each of the 134 action
    codes from the input row. The inputs of `MARK_INPUTS` are zeroed before the trunk."""

    def __init__(self, cfg: dict[str, Any], hidden: int = 256) -> None:
        super().__init__()
        from mahjong.rl.cnn import CnnConfig, SuitCNN

        self.config = {"cfg": dict(cfg), "hidden": hidden}
        self.body = SuitCNN(CnnConfig(**cfg))
        self.head = mr.MoveNet(["ev"], "tile", cfg["channels"], cfg["merge"], hidden)
        keep = torch.ones(INPUTS)
        keep[MARK_INPUTS] = 0.0
        self.register_buffer("keep", keep)
        self.frozen = False

    @staticmethod
    def fresh(ckpt: Path, hidden: int = 256) -> EvNet:
        """The trunk of the trainer checkpoint `ckpt` and a new head."""
        from dataclasses import asdict

        from mahjong.rl.cnn import SuitCNN

        net = SuitCNN.load(ckpt)
        model = EvNet(asdict(net.cfg), hidden)
        model.body.load_state_dict(net.state_dict())
        return model

    def trunk_parameters(self) -> list[nn.Parameter]:
        b = self.body
        parts = (b.honour1, b.honour2, b.stem, b.blocks, b.merge)
        return [p for m in parts for p in m.parameters()]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Points for every action code, `(B, 134)`."""
        x = x * self.keep
        if self.frozen:
            with torch.no_grad():
                feat, z = mr.trunk_feats(self.body, x)
        else:
            feat, z = mr.trunk_feats(self.body, x)
        return self.head(feat, z)[..., 0] * SCALE

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.pt")
        torch.save({"config": self.config, "state": self.state_dict()}, tmp)
        tmp.replace(path)

    @staticmethod
    def load(path: Path) -> EvNet:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = EvNet(saved["config"]["cfg"], saved["config"]["hidden"])
        model.load_state_dict(saved["state"])
        return model.eval()


def half_pass(device: torch.device, on: bool) -> torch.autocast:
    """The model's pass in 16-bit floats when `on` (a graphics card's own kind, else the
    processor's)."""
    kind = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.autocast(device.type, dtype=kind, enabled=on)


def own_figures(
    model: nn.Module, grp: Group, batch: int = 8192, half: bool = False
) -> torch.Tensor:
    """The model's figures for every action code at every row of `grp`: `(rows, 134)`."""
    out = []
    with torch.no_grad():
        for lo in range(0, grp.n, batch):
            rows = torch.arange(lo, min(lo + batch, grp.n), device=grp.device)
            with half_pass(grp.device, half):
                q = model(grp.dense(rows))
            out.append(q.float())
    return torch.cat(out) if out else torch.zeros((0, 134), device=grp.device)


def lambda_targets(
    g: torch.Tensor, nxt: torch.Tensor, depth: torch.Tensor, q: torch.Tensor, lam: float
) -> torch.Tensor:
    """A row's target: its line's final points `g` at the line's last row, else
    `(1 - lam) * q[next] + lam * target[next]`, `q` the judge's figure of each row's move."""
    t = g.clone()
    if lam >= 1.0 or len(g) == 0:
        return t
    for d in range(1, int(depth.max()) + 1):
        at = (depth == d).nonzero()[:, 0]
        n = nxt[at]
        t[at] = (1.0 - lam) * q[n] + lam * t[n]
    return t


def branch_targets(
    e_g: torch.Tensor, e_nxt: torch.Tensor, q: torch.Tensor, t: torch.Tensor, lam: float
) -> torch.Tensor:
    """The same for a branch's sample: its first row stands for `next`."""
    if lam >= 1.0 or len(e_g) == 0:
        return e_g.clone()
    n = e_nxt.clamp(min=0)
    return torch.where(e_nxt >= 0, (1.0 - lam) * q[n] + lam * t[n], e_g)


def fit_group(
    model: nn.Module,
    judge: nn.Module | None,
    opt: torch.optim.Optimizer,
    grp: Group,
    lam: float,
    *,
    batch: int = 4096,
    branch_weight: float = 2.0,
    pair_weight: float = 1.0,
    clip: float = 5.0,
    ema: float = 0.002,
    seed: int = 0,
    scaler: torch.amp.GradScaler | None = None,
) -> Rec:
    """One pass over a group's rows and branch samples in batches drawn without return.
    Returns the mean squared error in points squared of the figures and of the branch gaps.
    With `scaler` the model's and the judge's passes run in 16-bit floats (`--half`)."""
    device = grp.device
    half = scaler is not None
    every = torch.arange(grp.n, device=device)
    if lam < 1.0:
        assert judge is not None
        q = own_figures(judge, grp, half=half)[every, grp.move]
    else:
        q = grp.g
    t_row = lambda_targets(grp.g, grp.nxt, grp.depth, q, lam)
    t_extra = branch_targets(grp.e_g, grp.e_nxt, q, t_row, lam)
    extras = len(grp.e_row)
    row = torch.cat([every, grp.e_row])
    move = torch.cat([grp.move, grp.e_move])
    want = torch.cat([t_row, t_extra])
    # A branch sample's other half: the hand's move at the same row, and its target.
    move0 = torch.cat([grp.move, grp.move[grp.e_row]])
    want0 = torch.cat([t_row, t_row[grp.e_row]])
    weight = torch.cat([torch.ones(grp.n, device=device), torch.full_like(grp.e_g, branch_weight)])
    pair = torch.cat([torch.zeros(grp.n, device=device), torch.full_like(grp.e_g, pair_weight)])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(len(row), generator=gen).to(device)
    learned = [p for g in opt.param_groups for p in g["params"]]
    sums = torch.zeros(4, dtype=torch.float64, device=device)
    model.train()
    for lo in range(0, len(perm), batch):
        at = perm[lo : lo + batch]
        with half_pass(device, half):
            out = model(grp.dense(row[at]))
        out = out.float()
        got = out.gather(1, move[at, None])[:, 0]
        got0 = out.gather(1, move0[at, None])[:, 0]
        err = (got - want[at]) / SCALE
        gap = ((got - got0) - (want[at] - want0[at])) / SCALE
        w, pw = weight[at], pair[at]
        loss = (w * err * err + pw * gap * gap).sum() / w.sum()
        opt.zero_grad(set_to_none=True)
        if scaler is None:
            loss.backward()
            nn.utils.clip_grad_norm_(learned, clip)
            opt.step()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(learned, clip)
            scaler.step(opt)
            scaler.update()
        if judge is not None:
            with torch.no_grad():
                for a, b in zip(judge.parameters(), model.parameters(), strict=True):
                    a.lerp_(b, ema)
        with torch.no_grad():
            branch = (at >= grp.n).double()
            sums += torch.stack(
                [
                    (w * err * err).sum().double(),
                    w.sum().double(),
                    (branch * gap * gap).sum().double(),
                    branch.sum(),
                ]
            )
    s = sums.tolist()
    return {
        "rows": grp.n,
        "branches": extras,
        "loss": round(s[0] / max(s[1], 1e-9) * SCALE * SCALE, 2),
        "gap_loss": round(s[2] / max(s[3], 1e-9) * SCALE * SCALE, 2),
        "target_spread": round(float(want.std()), 2) if len(want) > 1 else 0.0,
    }


# ----- the held-out chunks ---------------------------------------------------------------


def held_sums(model: nn.Module, grp: Group) -> Rec:
    """Sums of one held-out group, by stage: for the hands' rows `n, g, gg, e, ee` (results
    `g`, residuals `e = g - q`); for the branch samples the same and, of the gaps (branch
    less hand), `d, dd, p, pp, dp, r, rr` (real, stated, residual). `gap` holds every
    sample's stated gap, real gap and stage."""
    q = own_figures(model, grp)
    own = q[torch.arange(grp.n, device=grp.device), grp.move]
    stage = torch.bucketize(grp.disc, torch.tensor(STAGES, device=grp.device), right=True)
    out: Rec = {"rows": [], "branches": []}
    eq = q[grp.e_row, grp.e_move]
    real = grp.e_g - grp.g[grp.e_row]
    said = eq - own[grp.e_row]
    e_stage = stage[grp.e_row]
    for k in range(3):
        m = (stage == k) & (grp.kind == 0)
        g, e = grp.g[m].double(), (grp.g[m] - own[m]).double()
        sums = (m.sum(), g.sum(), (g * g).sum(), e.sum(), (e * e).sum())
        out["rows"].append([float(v) for v in sums])
        m = e_stage == k
        g, e = grp.e_g[m].double(), (grp.e_g[m] - eq[m]).double()
        d, p = real[m].double(), said[m].double()
        r = d - p
        sums = (m.sum(), g.sum(), (g * g).sum(), e.sum(), (e * e).sum())
        sums += (d.sum(), (d * d).sum(), p.sum(), (p * p).sum(), (d * p).sum())
        sums += (r.sum(), (r * r).sum())
        out["branches"].append([float(v) for v in sums])
    out["gap"] = (said.cpu().numpy(), real.cpu().numpy(), e_stage.cpu().numpy())
    return out


def held_table(sums: list[Rec]) -> Rec:
    """The held-out chunks' figures from their groups' sums, by stage.

    `stated`: the share of the results' spread the figures of the hands' own moves state
    (1 less the mean squared residual over the variance); `residual`: the mean of result less
    figure. `branch_*`: the same on the branches' other moves. `gap_real`, `gap_said`: the
    mean real and stated gap, branch less hand; `gap_slope`: the real gap a point of stated
    gap stands for (least squares through 0; 1 when the stated gaps are neither too wide nor
    too narrow); `gap_bins`: the mean stated and real gap in ten bins by stated gap."""
    table: Rec = {}
    for k, name in enumerate(STAGE_NAMES):
        n, g, gg, e, ee = np.sum([s["rows"][k] for s in sums], axis=0)
        b = np.sum([s["branches"][k] for s in sums], axis=0)
        row: Rec = {"rows": int(n), "branches": int(b[0])}
        if n > 1:
            var = gg / n - (g / n) ** 2
            row.update(
                spread=round(math.sqrt(var), 2),
                stated=round(1 - (ee / n) / var, 4),
                residual=round(e / n, 3),
            )
        if b[0] > 1:
            m = b[0]
            var = b[2] / m - (b[1] / m) ** 2
            row.update(
                branch_stated=round(1 - (b[4] / m) / var, 4),
                branch_residual=round(b[3] / m, 3),
                gap_real=round(b[5] / m, 3),
                gap_said=round(b[7] / m, 3),
                gap_slope=round(b[9] / b[8], 3) if b[8] > 0 else None,
            )
        table[name] = row
    said = np.concatenate([s["gap"][0] for s in sums])
    real = np.concatenate([s["gap"][1] for s in sums])
    stage = np.concatenate([s["gap"][2] for s in sums])
    for k, name in enumerate(STAGE_NAMES):
        m = stage == k
        if m.sum() < 100:
            continue
        cut = np.array_split(np.argsort(said[m]), 10)
        table[name]["gap_bins"] = [
            [round(float(said[m][c].mean()), 2), round(float(real[m][c].mean()), 2)] for c in cut
        ]
    return table


# ----- stages ----------------------------------------------------------------------------


def chunk_files(
    data: Path, hold: int, part: float, held_from: int = -1, mixed: int = -1
) -> tuple[list[Path], list[Path]]:
    """(the chunks to fit on, the held-out chunks). `hold` chunks are held out: the last
    ones, or with `held_from` those from that place of the sorted list on (so that chunks
    made later leave the held-out ones as they were). With `mixed` (a seed) the others are
    shuffled, so that chunks made in different ways (with and without branches) share their
    groups. Of the others the first share `part` is used."""
    files = [p for p in sorted((data / "data").glob("chunk-*.npz")) if p.name.count(".") == 1]
    if len(files) <= hold:
        raise SystemExit(f"{data}: {len(files)} chunks, {hold} are to be held out")
    lo = len(files) - hold if held_from < 0 else held_from
    if lo + hold > len(files):
        raise SystemExit(
            f"{data}: {len(files)} chunks, {hold} from place {held_from} are not there"
        )
    fit = files[:lo] + files[lo + hold :]
    if mixed >= 0:
        fit = [fit[i] for i in np.random.default_rng(mixed).permutation(len(fit))]
    return fit[: max(1, round(len(fit) * part))], files[lo : lo + hold]


def check(data: Path, chunks: int) -> None:
    """Replays the first chunks in this process and prints their counts and the time."""
    _worker_init()
    for path in chunk_files(data, 0, 1.0)[0][:chunks]:
        t0 = time.perf_counter()
        c = chunk_rows(str(path))
        n, e = len(c["move"]), len(c["e_row"])
        note = {
            "chunk": path.name,
            "rows": n,
            "hand_rows": int((c["kind"] == 0).sum()),
            "branches": e,
            "branches_with_rows": int((c["e_nxt"] >= 0).sum()),
            "cells_a_row": round(len(c["x_idx"]) / max(n, 1), 1),
            "deepest": int(c["depth"].max()) if n else 0,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(json.dumps(note), flush=True)


#: The arguments that define a fit: a restart goes on from a saved state only with the same.
PLAN_KEYS = (
    "pool",
    "hold",
    "part",
    "epochs",
    "lambdas",
    "trunk",
    "hidden",
    "rate",
    "head_rate",
    "decay",
    "batch",
    "clip",
    "ema",
    "branch_weight",
    "pair_weight",
    "seed",
    "groups",
    "half",
    "keep",
)


def fit_plan(args: argparse.Namespace, fit: list[Path], held: list[Path]) -> Rec:
    """What defines a fit: its arguments and the chunks it fits on and holds out."""
    plan: Rec = {k: getattr(args, k) for k in PLAN_KEYS}
    plan.update(fit=[p.name for p in fit], held=[p.name for p in held])
    return plan


def rate_at(progress: float, warm: float = 0.02) -> float:
    """The share of the stated rate at `progress` of the whole fit (0 to 1): a short linear
    start, then half a cosine down to a twentieth."""
    if progress < warm:
        return progress / warm
    rest = min(1.0, (progress - warm) / (1 - warm))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * rest))


def train(args: argparse.Namespace) -> None:
    from mahjong import drawluck

    torch.set_num_threads(max(1, args.threads - args.workers))
    device = torch.device(args.device)
    mixed = args.seed if args.mixed else -1
    fit, held = chunk_files(args.data, args.hold, args.part, args.held_from, mixed)
    lambdas = [float(v) for v in args.lambdas.split(",")]
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    state_path, log_path = out / f"ev-{args.tag}.state.pt", out / f"train-{args.tag}.jsonl"
    # The new head's first weights follow `--seed` too.
    torch.manual_seed(args.seed)
    model = EvNet.fresh(Path(drawluck.CKPT), args.hidden)
    model.frozen = args.trunk == "frozen"
    model.to(device)
    groups_of = [fit[i : i + args.pool] for i in range(0, len(fit), args.pool)]
    params = [{"params": list(model.head.parameters()), "lr": args.head_rate}]
    if not model.frozen:
        params.append({"params": model.trunk_parameters(), "lr": args.rate})
    base = [p["lr"] for p in params]
    opt = torch.optim.AdamW(params, weight_decay=args.decay)
    judge = None
    if any(v < 1.0 for v in lambdas):
        judge = copy.deepcopy(model).requires_grad_(False).eval()
    scaler = torch.amp.GradScaler(device.type) if args.half else None
    plan = fit_plan(args, fit, held)
    epoch0 = group0 = 0
    held_due = False
    if state_path.exists():
        saved = torch.load(state_path, map_location=device, weights_only=False)
        # A state saved before `--half` and `--keep` existed is a plain fit of every row.
        old = {"half": False, "keep": 1.0, **(saved.get("plan") or {})}
        if old != plan:
            differs = sorted(k for k in plan if k not in old or old[k] != plan[k])
            raise SystemExit(
                f"{state_path} was saved by another fit (it differs in: {', '.join(differs)}): "
                "use a new --tag or remove the file"
            )
        held_due = bool(saved.get("held_due"))
        model.load_state_dict(saved["model"])
        if judge is not None:
            judge.load_state_dict(saved["judge"])
        opt.load_state_dict(saved["opt"])
        if scaler is not None:
            scaler.load_state_dict(saved["scaler"])
        epoch0, group0 = saved["epoch"], saved["group"]
        print(f"resumed at epoch {epoch0 + 1}, group {group0 + 1}", flush=True)
    note = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    note.update(fit_chunks=len(fit), held_chunks=len(held), fit_groups=len(groups_of))
    print(json.dumps(note), flush=True)

    def log(rec: Rec) -> None:
        text = json.dumps(rec)
        print(text, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    def save_state(epoch: int, group: int, held_due: bool = False) -> None:
        """`held_due`: the epoch that has just ended still owes its held-out reading."""
        tmp = state_path.with_suffix(".tmp.pt")
        state = {
            "model": model.state_dict(),
            "judge": judge.state_dict() if judge is not None else None,
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "plan": plan,
            "held_due": held_due,
        }
        torch.save({**state, "epoch": epoch, "group": group}, tmp)
        tmp.replace(state_path)

    with ProcessPoolExecutor(args.workers, initializer=_worker_init) as pool:
        Waiting = dict[int, list[Future[Chunk]]]

        def ask(waiting: Waiting, order: np.ndarray, k: int, salt: int) -> None:
            if k < len(order) and k not in waiting:
                files = groups_of[int(order[k])]
                more = (4096, None, args.keep, salt)
                waiting[k] = [pool.submit(chunk_rows, str(p), *more) for p in files]

        def held_out(epoch: int) -> None:
            model.eval()
            sums = []
            for lo in range(0, len(held), args.pool):
                chunks = list(pool.map(chunk_rows, [str(p) for p in held[lo : lo + args.pool]]))
                sums.append(held_sums(model, Group(chunks, device)))
            log({"epoch": epoch, "held_out": held_table(sums)})

        if held_due:
            # The run stopped in the held-out reading of the epoch that had just ended.
            held_out(epoch0)
            save_state(epoch0, 0)
        total = args.epochs * len(groups_of)
        saved_at = time.perf_counter()
        for epoch in range(epoch0, args.epochs):
            lam = lambdas[min(epoch, len(lambdas) - 1)]
            order = np.random.default_rng(args.seed + epoch).permutation(len(groups_of))
            first = group0 if epoch == epoch0 else 0
            waiting: Waiting = {}
            for k in range(first, len(order)):
                if args.groups and k - first >= args.groups:
                    break
                for ahead in range(k, k + 1 + args.ahead):
                    ask(waiting, order, ahead, args.seed * 1009 + epoch)
                t0 = time.perf_counter()
                grp = Group([f.result() for f in waiting.pop(k)], device)
                t1 = time.perf_counter()
                share = rate_at((epoch * len(groups_of) + k + 0.5) / total)
                for p, lr in zip(opt.param_groups, base, strict=True):
                    p["lr"] = lr * share
                rec = fit_group(
                    model,
                    judge,
                    opt,
                    grp,
                    lam,
                    batch=args.batch,
                    branch_weight=args.branch_weight,
                    pair_weight=args.pair_weight,
                    clip=args.clip,
                    ema=args.ema,
                    seed=args.seed * 1000003 + epoch * 1009 + k,
                    scaler=scaler,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                rec = {"epoch": epoch + 1, "group": k + 1, "of": len(order), "lambda": lam, **rec}
                rec.update(
                    rate_share=round(share, 4),
                    wait_s=round(t1 - t0, 1),
                    fit_s=round(t2 - t1, 1),
                    at=time.strftime("%H:%M:%S"),
                )
                log(rec)
                del grp
                if time.perf_counter() - saved_at > args.save_minutes * 60:
                    save_state(epoch, k + 1)
                    saved_at = time.perf_counter()
            for f in (f for fs in waiting.values() for f in fs):
                f.cancel()
            if args.groups:
                break
            model.save(out / f"ev-{args.tag}-e{epoch + 1}.pt")
            save_state(epoch + 1, 0, held_due=True)
            held_out(epoch + 1)
            save_state(epoch + 1, 0)
        if args.groups:
            model.save(out / f"ev-{args.tag}-part.pt")
            held_out(0)


def read(out: Path, tag: str, positions: Path, to: Path, device_name: str) -> None:
    """A figures file for `positions`: the model's points for every legal move."""
    device = torch.device(device_name)
    model = EvNet.load(out / f"ev-{tag}.pt").to(device)
    lines = mr.read_lines(positions)
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = to.with_suffix(".tmp")
    states: list[Any] = []
    done = 0

    def flush(f: Any) -> None:
        nonlocal done
        if not states:
            return
        x = torch.from_numpy(_net_rows(states).copy()).to(device)
        with torch.no_grad():
            q = model(x).cpu().numpy()
        for s, row in zip(states, q, strict=True):
            p = lines[done]
            moves = [{"move": int(m), "ev": round(float(row[m]), 3)} for m in s.legal_actions()]
            f.write(json.dumps({"id": p["id"], "discards": p["discards"], "moves": moves}) + "\n")
            done += 1
        states.clear()

    with tmp.open("w", encoding="utf-8") as f:
        for state in mr.replay(lines):
            states.append(state)
            if len(states) >= 256:
                flush(f)
        flush(f)
    tmp.replace(to)
    print(f"{done} positions read into {to}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=("check", "train", "read"))
    ap.add_argument("--data", type=Path, help="the generator's folder (holds data/chunk-*.npz)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tag", default="a")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunks", type=int, default=2, help="check: chunks to replay")
    ap.add_argument("--workers", type=int, default=4, help="train: processes that make rows")
    ap.add_argument("--pool", type=int, default=8, help="train: chunks fitted as one group")
    ap.add_argument("--ahead", type=int, default=1, help="train: groups made in advance")
    ap.add_argument("--hold", type=int, default=20, help="train: last chunks, never fitted")
    ap.add_argument(
        "--held-from", type=int, default=-1, help="train: place of the first held-out chunk"
    )
    ap.add_argument("--mixed", action="store_true", help="train: shuffle the chunks fitted on")
    ap.add_argument("--part", type=float, default=1.0, help="train: share of the chunks used")
    ap.add_argument("--keep", type=float, default=1.0, help="train: share of a hand's rows a pass")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lambdas", default="1", help="train: one value an epoch, the last repeats")
    ap.add_argument("--trunk", choices=("tuned", "frozen"), default="tuned")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--rate", type=float, default=1e-4, help="train: the trunk's step size")
    ap.add_argument("--head-rate", type=float, default=1e-3)
    ap.add_argument("--decay", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--ema", type=float, default=0.002, help="train: the judge's step a batch")
    ap.add_argument("--branch-weight", type=float, default=2.0)
    ap.add_argument("--pair-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--half", action="store_true", help="train: the model's pass in 16 bits")
    ap.add_argument("--save-minutes", type=float, default=20.0)
    ap.add_argument("--groups", type=int, default=0, help="train: stop after this many (a trial)")
    ap.add_argument("--positions", type=Path)
    ap.add_argument("--to", type=Path)
    args = ap.parse_args()
    if args.stage == "check":
        if args.data is None:
            raise SystemExit("check needs --data")
        check(args.data, args.chunks)
    elif args.stage == "train":
        if args.data is None or args.out is None:
            raise SystemExit("train needs --data and --out")
        train(args)
    else:
        if args.out is None or args.positions is None or args.to is None:
            raise SystemExit("read needs --out, --positions and --to")
        read(args.out, args.tag, args.positions, args.to, args.device)


if __name__ == "__main__":
    main()
