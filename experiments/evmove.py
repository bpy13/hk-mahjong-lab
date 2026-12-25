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
    python experiments/evmove.py train ... --tag b --layout --start <dir>/ev-a-e3.pt
    python experiments/evmove.py train ... --tag d --layout --deal --start <dir>/ev-b-e3.pt
    python experiments/evmove.py read ... --tag b-e3 --layouts <dir>[,<dir>] [--block 128]
    python experiments/evmove.py train ... --tag c --teacher <dir>/ev-b-e3.pt
    python experiments/evmove.py train ... --tag m --more-blocks 6

Run from a frozen package as `evmove_gen.py`. `--data` is the generator's folder (its
`data/chunk-*.npz`). No input row is stored: worker processes replay each chunk's hands and
branches from their seeds and moves and encode the rows as they are needed
(`evmove_rows.chunk_rows`), checking that every replay ends with the stored final points.
Started as `python experiments/evmove_run.py train ...` (the same arguments), those processes
load no PyTorch, which saves 0.9 GB of the PC's memory a process.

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

`--layout`: a model that is also told the other three seats' concealed tiles (`OPP` more
inputs). A fit gives it each row's real ones, so its figure is a move's mean result for one
whole layout of the four hands: what the answer key gets from play-outs of that layout,
without their luck. `read` gives it guessed layouts only (`--layouts`: folders of layout
files `pos-<id>.json`, whose `layouts` are 102 digits each: the answer key's own draws or a
hand model's), and writes the mean over a position's layouts as `ev` and, with `--block`,
the mean of each run of that many layouts as `b0`, `b1`, and so on. `--start` begins a fit
from a saved model; one fitted without `--layout` may start one with it.

`--deal` (with `--layout`): the model is also told what the other seats' hands decide at
once (`DEAL` more inputs, `evmove_rows._deal_row`): for each discard the mover may make, its
points if every seat that may win on it does, and each seat's distance from ready. A fit
on the hands alone stated about a sixth of such a loss (the study note); the table states
it whole. No position has a table for a guessed layout, so `read` refuses such a model: it
is a teacher for `--teacher`, judged on the held-out practice hands.

`--teacher`: a fit of a model that does not see the hands, taught by a saved one that does.
At every row the teacher reads the real hands and states a figure for every legal move; the
model is fitted to those figures from what the mover sees. A row's real hands are one fair
draw of what the mover cannot see, so the fit learns the teacher's figure averaged over the
hidden hands, for every legal move. The figures carry the luck of the hand's later draws
only as far as the teacher has learned its own practice rows by heart, so the data, `--hold`
and `--held-from` must be the teacher's: the held-out chunks then show how far that goes.
`--lambdas`, `--ema`, `--branch-weight` and `--pair-weight` have no part in it, but a restart
must repeat them. A taught fit that goes on reads its teacher's file again, and refuses one
with other contents.

`--more-blocks N`: the model's trunk gets N blocks after the network's own. A block adds
its last layer's output to its input, and in an added block that layer starts at zero.
So a fit without `--start` begins at the figures and the head of a fit without them. The
added blocks are fitted at the head's step size, so the trunk is tuned, never frozen.
`--start` takes only a model of the same depth. A saved model holds its whole trunk, and
`read` takes it as any other.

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

Reads real hidden tiles only as the practice hands' final points and, with `--layout` or
`--teacher`, as the other hands of the practice rows (fitted and held out), which stay in
memory and are never stored or shown; with `--teacher` only the teacher reads them. With
`--deal` the rows also hold what those hands decide at once, kept and read the same way. A
positions file's `wall` and `actions` are used to replay the position to the mover's input
row and are never shown. Of a position's real hidden hands `read --layouts` uses only each
seat's count of tiles, which every player sees: a layout's hands must have those sizes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

#: The other seats' planes in the trunk: for each seat, it holds at least 1, 2, 3, all 4 of a
#: kind.
OPP_PLANES = 12
#: Points a unit of the head's output.
SCALE = 32.0
#: Discards made from which the middle and the late stage start.
STAGES = (24, 48)
STAGE_NAMES = ("early", "middle", "late")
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
# The rows of a chunk come from a module that loads no PyTorch, so that the processes that
# make them can stay light (`evmove_run.py`).
_rows = _sibling("evmove_rows")
INPUTS, OPP, MARK_INPUTS = _rows.INPUTS, _rows.OPP, _rows.MARK_INPUTS
ROW_KEYS, EXTRA_KEYS = _rows.ROW_KEYS, _rows.EXTRA_KEYS
chunk_rows, _net_rows, _layout_rows = _rows.chunk_rows, _rows._net_rows, _rows._layout_rows
DEAL, _deal_row = _rows.DEAL, _rows._deal_row
_worker_init = _rows._worker_init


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
        self.width = int(chunks[0].get("width", INPUTS)) if chunks else INPUTS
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
        #: The rows whose discard another seat won on (a chunk made before the mark has none).
        self.won = cat("won") if chunks and "won" in chunks[0] else None
        #: A taught fit's rows: which of the 134 action codes are legal at each row.
        self.legal: torch.Tensor | None = None
        if chunks and "legal" in chunks[0]:
            bits = np.concatenate([c["legal"] for c in chunks])
            codes = np.unpackbits(bits, axis=1, bitorder="little")[:, :134]
            self.legal = torch.from_numpy(codes.astype(bool)).to(device)

    def dense(self, rows: torch.Tensor) -> torch.Tensor:
        """The input rows `rows` (indices on the device) as a dense batch."""
        starts = self.ptr[rows]
        lens = self.ptr[rows + 1] - starts
        place = torch.repeat_interleave(torch.arange(len(rows), device=self.device), lens)
        first = torch.cumsum(lens, 0) - lens
        take = torch.arange(int(lens.sum()), device=self.device) - first[place] + starts[place]
        x = torch.zeros((len(rows), self.width), dtype=torch.float32, device=self.device)
        x[place, self.idx[take].long()] = self.val[take].float()
        return x


# ----- the model -------------------------------------------------------------------------


class EvNet(nn.Module):
    """The benchmark network's trunk and a move head: points for each of the 134 action
    codes from the input row. The inputs of `MARK_INPUTS` are zeroed before the trunk.

    With `layout` a row holds `OPP` more inputs, the other seats' concealed tiles. They enter
    the trunk as `OPP_PLANES` planes beside the mover's own, through a convolution added to
    the stem's output and a layer added to the honours' first layer. Both start at zero, so
    a new model answers as one without them.

    With `deal` (and `layout`) a row holds `DEAL` more inputs after the hands: what those
    hands decide at once (`evmove_rows._deal_row`). The table of the discards another seat
    wins on enters as one more plane, its honours and the seats' distances from ready
    through one more layer; both start at zero too."""

    def __init__(
        self, cfg: dict[str, Any], hidden: int = 256, layout: bool = False, deal: bool = False
    ) -> None:
        super().__init__()
        from mahjong.rl.cnn import HONOURS, CnnConfig, SuitCNN

        if deal and not layout:
            raise ValueError("a model told the deal-in table is told the hands too")
        self.config = {"cfg": dict(cfg), "hidden": hidden, "layout": layout, "deal": deal}
        self.body = SuitCNN(CnnConfig(**cfg))
        self.head = mr.MoveNet(["ev"], "tile", cfg["channels"], cfg["merge"], hidden)
        keep = torch.ones(INPUTS)
        keep[MARK_INPUTS] = 0.0
        self.register_buffer("keep", keep)
        self.frozen = False
        #: Blocks `deepen` added after the trunk's own: fitted at the head's step size.
        self.more = 0
        self.layout, self.deal = layout, deal
        self.width = INPUTS + (OPP if layout else 0) + (DEAL if deal else 0)
        if layout:
            c, k, hh = (getattr(self.body.cfg, n) for n in ("channels", "kernel", "honour_hidden"))
            self.opp_stem = nn.Conv1d(OPP_PLANES, c, k, padding=k // 2, bias=False)
            self.opp_honour = nn.Linear(OPP_PLANES * HONOURS, hh, bias=False)
            nn.init.zeros_(self.opp_stem.weight)
            nn.init.zeros_(self.opp_honour.weight)
        if deal:
            # One plane (the deal-in table) beside the hands'; the honours' layer also takes
            # the three seats' distances from ready.
            self.deal_stem = nn.Conv1d(1, c, k, padding=k // 2, bias=False)
            self.deal_honour = nn.Linear(HONOURS + DEAL - 34, hh, bias=False)
            nn.init.zeros_(self.deal_stem.weight)
            nn.init.zeros_(self.deal_honour.weight)

    @staticmethod
    def fresh(
        ckpt: Path, hidden: int = 256, layout: bool = False, deal: bool = False, more: int = 0
    ) -> EvNet:
        """The trunk of the trainer checkpoint `ckpt` and a new head; with `more`, that
        many blocks after the trunk's own (`deepen`)."""
        from dataclasses import asdict

        from mahjong.rl.cnn import SuitCNN

        net = SuitCNN.load(ckpt)
        model = EvNet(asdict(net.cfg), hidden, layout, deal)
        model.body.load_state_dict(net.state_dict())
        if more:
            model.deepen(more)
        return model

    def deepen(self, more: int) -> None:
        """Adds `more` blocks after the trunk's last. A block adds its last layer's output
        to its input, and that layer starts at zero here: the model answers as before
        until the blocks learn. The head is made first, so a fit's head starts as that of
        a fit without the blocks."""
        from dataclasses import asdict

        from mahjong.rl.cnn import Block

        if more < 0:
            raise SystemExit(f"--more-blocks {more}: blocks are added, never taken away")
        cfg = self.body.cfg
        for _ in range(more):
            blk = Block(cfg.channels, 2 * cfg.channels + cfg.honour_hidden, cfg.kernel)
            nn.init.zeros_(blk.conv2.weight)
            self.body.blocks.append(blk)
        cfg.blocks += more
        self.config["cfg"] = asdict(cfg)
        self.more += more

    def start_from(self, path: Path) -> None:
        """Takes the weights of the saved model `path`, of the same trunk and head. One
        fitted without `layout` may start one with it, whose added layers stay zero; so
        may one fitted without `deal` start one with it."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        theirs = saved["config"]
        if (theirs["cfg"], theirs["hidden"]) != (self.config["cfg"], self.config["hidden"]):
            raise SystemExit(f"{path}: not this fit's trunk and head")
        if theirs.get("layout", False) and not self.layout:
            raise SystemExit(f"{path}: fitted with --layout, and this fit is not")
        missing, extra = self.load_state_dict(saved["state"], strict=False)
        if theirs.get("deal", False) and not self.deal:
            raise SystemExit(f"{path}: fitted with --deal, and this fit is not")
        if extra or any(not k.startswith(("opp_", "deal_")) for k in missing):
            raise SystemExit(f"{path}: its weights are not this model's")

    def trunk_parameters(self) -> list[nn.Parameter]:
        """The trunk's own layers, without the blocks `deepen` added."""
        b = self.body
        own = b.blocks[: len(b.blocks) - self.more]
        parts = (b.honour1, b.honour2, b.stem, own, b.merge)
        return [p for m in parts for p in m.parameters()]

    def more_parameters(self) -> list[nn.Parameter]:
        """The blocks `deepen` added (none without)."""
        b = self.body
        return list(b.blocks[len(b.blocks) - self.more :].parameters())

    def layout_parameters(self) -> list[nn.Parameter]:
        """The layers that read the other seats' hands and, with `deal`, the table (none
        without `layout`)."""
        told = [self.opp_stem.weight, self.opp_honour.weight] if self.layout else []
        return told + ([self.deal_stem.weight, self.deal_honour.weight] if self.deal else [])

    def _feats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`move_real.trunk_feats` of the blind row; with `layout` the hands' planes join
        the stem's output and the honours' first layer's, and with `deal` so does the table."""
        if x.shape[1] != self.width:
            raise ValueError(f"rows of {x.shape[1]} inputs are not this model's")
        own = x[:, :INPUTS] * self.keep
        if not self.layout:
            return mr.trunk_feats(self.body, own)
        from mahjong.rl.cnn import SUIT_LEN, _pool, split_planes

        body, b = self.body, x.shape[0]
        suits, rest = split_planes(own, body.cfg.passed, body.cfg.history)
        # (B, seat, kind) to (B, seat x 4, kind): the seat holds at least 1, 2, 3, 4 of it.
        least = torch.arange(1, 5, device=x.device).reshape(1, 1, 4, 1) / 4 - 0.125
        planes = (x[:, INPUTS : INPUTS + OPP].reshape(b, 3, 1, 34) >= least).to(own.dtype)
        planes = planes.reshape(b, OPP_PLANES, 34)
        tiles = planes[:, :, : 3 * SUIT_LEN].reshape(b, OPP_PLANES, 3, SUIT_LEN).transpose(1, 2)
        h = body.honour1(rest) + self.opp_honour(planes[:, :, 3 * SUIT_LEN :].reshape(b, -1))
        y = body.stem(suits.reshape(b * 3, body.in_planes, SUIT_LEN))
        y = y + self.opp_stem(tiles.reshape(b * 3, OPP_PLANES, SUIT_LEN))
        if self.deal:
            table = x[:, INPUTS + OPP :].to(own.dtype)
            h = h + self.deal_honour(table[:, 3 * SUIT_LEN :])
            y = y + self.deal_stem(table[:, : 3 * SUIT_LEN].reshape(b * 3, 1, SUIT_LEN))
        h = F.relu(body.honour2(F.relu(h)))
        y = F.relu(y)
        for blk in body.blocks:
            _, ctx_in = _pool(y, h)
            y = blk(y, ctx_in)
        _, merge_in = _pool(y, h)
        return y.reshape(b, 3, y.shape[1], SUIT_LEN), F.relu(body.merge(merge_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Points for every action code, `(B, 134)`."""
        if self.frozen:
            with torch.no_grad():
                feat, z = self._feats(x)
        else:
            feat, z = self._feats(x)
        return self.head(feat, z)[..., 0] * SCALE

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.pt")
        torch.save({"config": self.config, "state": self.state_dict()}, tmp)
        tmp.replace(path)

    @staticmethod
    def load(path: Path) -> EvNet:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        config = saved["config"]
        told = config.get("layout", False), config.get("deal", False)
        model = EvNet(config["cfg"], config["hidden"], *told)
        model.load_state_dict(saved["state"])
        return model.eval()


def spare(device: torch.device) -> None:
    """Gives back the card's memory that PyTorch keeps for reuse: on Windows it counts
    against the PC's own memory."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def half_pass(device: torch.device, on: bool) -> torch.autocast:
    """The model's pass in 16-bit floats when `on` (a graphics card's own kind, else the
    processor's)."""
    kind = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.autocast(device.type, dtype=kind, enabled=on)


def seen_by(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """What `model` reads of rows `x`: a model without `layout` gets no other seat's hand,
    and one without `deal` no table."""
    width = INPUTS + (OPP if getattr(model, "layout", False) else 0)
    return x[:, : width + (DEAL if getattr(model, "deal", False) else 0)]


def own_figures(
    model: nn.Module, grp: Group, batch: int = 8192, half: bool = False
) -> torch.Tensor:
    """The model's figures for every action code at every row of `grp`: `(rows, 134)`."""
    out = []
    with torch.no_grad():
        for lo in range(0, grp.n, batch):
            rows = torch.arange(lo, min(lo + batch, grp.n), device=grp.device)
            with half_pass(grp.device, half):
                q = model(seen_by(model, grp.dense(rows)))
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


def fit_taught(
    model: nn.Module,
    teacher: nn.Module,
    opt: torch.optim.Optimizer,
    grp: Group,
    *,
    batch: int = 4096,
    clip: float = 5.0,
    seed: int = 0,
    scaler: torch.amp.GradScaler | None = None,
) -> Rec:
    """One pass over a group's rows in batches drawn without return: `model`, which does not
    see the hands, is fitted to the figures `teacher` states for every legal move from the
    same rows with their real hands. A row counts once: the squared error is averaged over
    its legal moves. Returns that error in points squared, and the spread of the teacher's
    figures over every legal move (a move counts once there, where the error counts a row
    once)."""
    device = grp.device
    half = scaler is not None
    assert grp.legal is not None
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(grp.n, generator=gen).to(device)
    learned = [p for g in opt.param_groups for p in g["params"]]
    sums = torch.zeros(4, dtype=torch.float64, device=device)
    model.train()
    for lo in range(0, len(perm), batch):
        at = perm[lo : lo + batch]
        x, legal = grp.dense(at), grp.legal[at]
        with torch.no_grad(), half_pass(device, half):
            want = teacher(x)
        want = want.float()
        with half_pass(device, half):
            out = model(seen_by(model, x))
        err = (out.float() - want) / SCALE * legal
        moves = legal.sum(1).clamp(min=1)
        loss = ((err * err).sum(1) / moves).mean()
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
        with torch.no_grad():
            told = want[legal].double()
            sums += torch.stack(
                [loss.double() * len(at), told.sum(), (told * told).sum(), legal.sum().double()]
            )
    s = sums.tolist()
    n = max(s[3], 1.0)
    return {
        "rows": grp.n,
        "loss": round(s[0] / max(grp.n, 1) * SCALE * SCALE, 2),
        "target_spread": round(math.sqrt(max(s[2] / n - (s[1] / n) ** 2, 0.0)), 2),
    }


# ----- the held-out chunks ---------------------------------------------------------------


def held_sums(model: nn.Module, grp: Group, teacher: nn.Module | None = None) -> Rec:
    """Sums of one held-out group, by stage: for the hands' rows `n, g, gg, e, ee` (results
    `g`, residuals `e = g - q`); for the branch samples the same and, of the gaps (branch
    less hand), `d, dd, p, pp, dp, r, rr` (real, stated, residual). `gap` holds every
    sample's stated gap, real gap and stage. With `teacher`, `taught` holds by stage the
    rows and the sum of their squared distances to the teacher's figures (a row's mean over
    its legal moves)."""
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
    if grp.won is not None:
        out["won"] = []
        for k in range(3):
            m = grp.won & (stage == k)
            sums = (m.sum(), grp.g[m].double().sum(), own[m].double().sum())
            out["won"].append([float(v) for v in sums])
    if teacher is not None:
        assert grp.legal is not None
        off = (q - own_figures(teacher, grp)) * grp.legal
        far = (off * off).sum(1) / grp.legal.sum(1).clamp(min=1)
        out["taught"] = [
            [float((stage == k).sum()), float(far[stage == k].double().sum())] for k in range(3)
        ]
    return out


def held_table(sums: list[Rec]) -> Rec:
    """The held-out chunks' figures from their groups' sums, by stage.

    `stated`: the share of the results' spread the figures of the hands' own moves state
    (1 less the mean squared residual over the variance); `residual`: the mean of result less
    figure. `branch_*`: the same on the branches' other moves. `gap_real`, `gap_said`: the
    mean real and stated gap, branch less hand; `gap_slope`: the real gap a point of stated
    gap stands for (least squares through 0; 1 when the stated gaps are neither too wide nor
    too narrow); `gap_bins`: the mean stated and real gap in ten bins by stated gap.
    `won_rows`, `won_real`, `won_said`: the rows whose discard another seat won on, their mean
    result and the mean figure of that discard.
    `to_teacher` (a taught fit): the typical distance in points between a figure and the
    teacher's (the root of the rows' mean squared distance, the branches' rows included)."""
    table: Rec = {}
    for k, name in enumerate(STAGE_NAMES):
        n, g, gg, e, ee = np.sum([s["rows"][k] for s in sums], axis=0)
        b = np.sum([s["branches"][k] for s in sums], axis=0)
        row: Rec = {"rows": int(n), "branches": int(b[0])}
        if all("won" in s for s in sums):
            w = np.sum([s["won"][k] for s in sums], axis=0)
            row["won_rows"] = int(w[0])
            if w[0]:
                row["won_real"], row["won_said"] = float(w[1] / w[0]), float(w[2] / w[0])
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
        if sums and "taught" in sums[0]:
            rows, far = np.sum([s["taught"][k] for s in sums], axis=0)
            if rows > 0:
                row["to_teacher"] = round(math.sqrt(far / rows), 2)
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


def check(data: Path, chunks: int, layout: bool = False, deal: bool = False) -> None:
    """Replays the first chunks in this process and prints their counts and the time."""
    _worker_init()
    for path in chunk_files(data, 0, 1.0)[0][:chunks]:
        t0 = time.perf_counter()
        c = chunk_rows(str(path), layout=layout, deal=deal)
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
    "layout",
    "deal",
    "start",
    "more_blocks",
)


def fit_plan(args: argparse.Namespace, fit: list[Path], held: list[Path]) -> Rec:
    """What defines a fit: its arguments, its teacher (by the file's contents, whatever its
    name) and the chunks it fits on and holds out."""
    plan: Rec = {k: getattr(args, k) for k in PLAN_KEYS}
    told = Path(args.teacher).read_bytes() if args.teacher else None
    plan["teacher"] = hashlib.sha256(told).hexdigest()[:16] if told else None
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
    if args.deal and not args.layout:
        raise SystemExit("--deal goes with --layout: the table comes after the hands")
    model = EvNet.fresh(Path(drawluck.CKPT), args.hidden, args.layout, args.deal, args.more_blocks)
    # A fit that goes on takes its weights from its own state: the start is not read again.
    if args.start and not state_path.exists():
        model.start_from(Path(args.start))
    model.frozen = args.trunk == "frozen"
    if model.frozen and args.layout:
        raise SystemExit("--layout needs --trunk tuned: a frozen trunk never reads the hands")
    if model.frozen and args.more_blocks:
        raise SystemExit("--more-blocks needs --trunk tuned: a frozen trunk is never fitted")
    model.to(device)
    teacher = None
    if args.teacher:
        if args.layout:
            raise SystemExit("--teacher fits a model without the hands: not with --layout")
        teacher = EvNet.load(Path(args.teacher))
        if not teacher.layout:
            raise SystemExit(f"{args.teacher}: a teacher is a model fitted with --layout")
        teacher.requires_grad_(False).to(device)
    # A taught fit's rows carry the real hands for the teacher, and each row's legal moves.
    taught = teacher is not None
    deal = args.deal or (taught and bool(getattr(teacher, "deal", False)))
    rows_of = partial(chunk_rows, layout=args.layout or taught, legal=taught, deal=deal)
    groups_of = [fit[i : i + args.pool] for i in range(0, len(fit), args.pool)]
    # The layers that read the other seats' hands and the blocks `--more-blocks` adds are
    # new, as the head is: its step size.
    head = list(model.head.parameters()) + model.layout_parameters() + model.more_parameters()
    params = [{"params": head, "lr": args.head_rate}]
    if not model.frozen:
        params.append({"params": model.trunk_parameters(), "lr": args.rate})
    base = [p["lr"] for p in params]
    opt = torch.optim.AdamW(params, weight_decay=args.decay)
    judge = None
    if not taught and any(v < 1.0 for v in lambdas):
        judge = copy.deepcopy(model).requires_grad_(False).eval()
    scaler = torch.amp.GradScaler(device.type) if args.half else None
    plan = fit_plan(args, fit, held)
    epoch0 = group0 = 0
    held_due = False
    if state_path.exists():
        saved = torch.load(state_path, map_location=device, weights_only=False)
        # A state saved before `--half`, `--keep`, `--layout`, `--start`, `--teacher`,
        # `--deal` and `--more-blocks` existed is a plain fit of every blind row from the
        # network's trunk.
        first = {"half": False, "keep": 1.0, "layout": False, "start": None, "teacher": None}
        first.update(deal=False, more_blocks=0)
        old = {**first, **(saved.get("plan") or {})}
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
                waiting[k] = [pool.submit(rows_of, str(p), *more) for p in files]

        def held_out(epoch: int) -> None:
            model.eval()
            sums = []
            for lo in range(0, len(held), args.pool):
                chunks = list(pool.map(rows_of, [str(p) for p in held[lo : lo + args.pool]]))
                sums.append(held_sums(model, Group(chunks, device), teacher))
                spare(device)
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
                seed = args.seed * 1000003 + epoch * 1009 + k
                if teacher is not None:
                    rec = fit_taught(
                        model,
                        teacher,
                        opt,
                        grp,
                        batch=args.batch,
                        clip=args.clip,
                        seed=seed,
                        scaler=scaler,
                    )
                else:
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
                        seed=seed,
                        scaler=scaler,
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                head: Rec = {"epoch": epoch + 1, "group": k + 1, "of": len(order)}
                if teacher is None:
                    head["lambda"] = lam
                rec = {**head, **rec}
                rec.update(
                    rate_share=round(share, 4),
                    wait_s=round(t1 - t0, 1),
                    fit_s=round(t2 - t1, 1),
                    at=time.strftime("%H:%M:%S"),
                )
                log(rec)
                del grp
                spare(device)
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


def stored_layouts(folders: list[Path], pid: int, count: int = 0) -> np.ndarray | None:
    """The stored layouts of position `pid` (the first `count`; all with 0) as `OPP` inputs
    each, from the first of `folders` that holds the position. None when none does. A file
    with fewer layouts than asked or with none is refused, and so is one whose layouts carry
    weights (`logw`), which a plain mean would drop."""
    for folder in folders:
        path = folder / f"pos-{pid:05d}.json"
        if path.exists():
            with path.open(encoding="utf-8") as f:
                stored = json.load(f)
            lays = stored["layouts"]
            if stored.get("logw") is not None:
                raise SystemExit(f"{path}: its layouts carry weights (`logw`); `read` uses none")
            if len(lays) < max(count, 1):
                raise SystemExit(f"{path}: {len(lays)} layouts, at least {max(count, 1)} needed")
            lays = lays[:count] if count else lays
            digits = np.frombuffer("".join(lays).encode("ascii"), dtype=np.uint8) - 48
            return digits.reshape(len(lays), OPP).astype(np.float32) / 4.0
    return None


def read_layouts(
    model: EvNet, lines: list[dict], to: Path, folders: list[Path], count: int, block: int
) -> None:
    """`read` for a model fitted with `--layout`: a position's figures are the mean of the
    model's over its stored layouts (`ev`; `layouts` their number) and, with `block`, over
    each run of `block` of them (`b0`, `b1`, and so on). A position without layouts is left
    out. Layouts that the seat to act could tell are wrong are refused (hands of other sizes,
    or more of a kind than it cannot see), and so are layouts that do not make whole runs."""
    device = model.keep.device
    tmp = to.with_suffix(".tmp")
    done = 0
    with tmp.open("w", encoding="utf-8") as f:
        for p, s in zip(lines, mr.replay(lines), strict=True):
            hands = stored_layouts(folders, p["id"], count)
            if hands is None:
                continue
            full = _layout_rows([s])
            lay = hands.reshape(-1, 3, 34)
            # Of the real hands, only their sizes: a layout's hands must have them.
            sizes = full[0, INPUTS:].reshape(3, 34).sum(1)
            if not np.allclose(lay.sum(2), sizes):
                raise SystemExit(f"position {p['id']}: a layout's hands are not the seats' size")
            # And they hold no more of a kind than the seat to act cannot see (its own view).
            hidden = np.frombuffer(bytes(s.observation(s.current_player())["unseen"]), np.uint8)
            if (np.rint(4 * lay.sum(1)) > hidden).any():
                raise SystemExit(
                    f"position {p['id']}: a layout holds more of a kind than is hidden"
                )
            if block and len(hands) % block:
                raise SystemExit(
                    f"position {p['id']}: {len(hands)} layouts are not whole runs of {block}"
                )
            x = np.concatenate([np.repeat(full[:, :INPUTS], len(hands), 0), hands], axis=1)
            with torch.no_grad():
                parts = [x[i : i + 2048] for i in range(0, len(x), 2048)]
                q = torch.cat([model(torch.from_numpy(v).to(device)) for v in parts])
            runs = [q[i : i + block] for i in range(0, len(q), block)] if block else []
            mean = [v.mean(0).cpu().numpy() for v in (q, *runs)]
            moves = []
            for m in s.legal_actions():
                rec = {"move": int(m), "ev": round(float(mean[0][m]), 3)}
                rec.update({f"b{k}": round(float(v[m]), 3) for k, v in enumerate(mean[1:])})
                moves.append(rec)
            rec = {"id": p["id"], "discards": p["discards"], "layouts": len(hands), "moves": moves}
            f.write(json.dumps(rec) + "\n")
            done += 1
    tmp.replace(to)
    print(f"{done} of {len(lines)} positions read into {to}", flush=True)


def read(
    out: Path,
    tag: str,
    positions: Path,
    to: Path,
    device_name: str,
    layouts: list[Path] | None = None,
    count: int = 0,
    block: int = 0,
) -> None:
    """A figures file for `positions`: the model's points for every legal move. A model
    fitted with `--layout` needs `layouts`, the folders of the positions' stored layouts
    (`read_layouts`)."""
    device = torch.device(device_name)
    model = EvNet.load(out / f"ev-{tag}.pt").to(device)
    if getattr(model, "deal", False):
        raise SystemExit("a model fitted with --deal reads practice rows only: no position")
    if model.layout != bool(layouts):
        raise SystemExit("--layouts goes with a model fitted with --layout, and only with one")
    lines = mr.read_lines(positions)
    to.parent.mkdir(parents=True, exist_ok=True)
    if layouts:
        read_layouts(model, lines, to, layouts, count, block)
        return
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
    ap.add_argument("--layout", action="store_true", help="rows with the other seats' hands")
    ap.add_argument("--deal", action="store_true", help="--layout rows with the deal-in table")
    ap.add_argument("--start", help="train: a saved model to begin from")
    ap.add_argument("--more-blocks", type=int, default=0, help="train: blocks added to the trunk")
    ap.add_argument("--teacher", help="train: a saved model with the hands to be taught by")
    ap.add_argument("--positions", type=Path)
    ap.add_argument("--to", type=Path)
    ap.add_argument("--layouts", help="read: folders of layout files, comma-separated")
    ap.add_argument("--count", type=int, default=0, help="read: layouts a position (0: all)")
    ap.add_argument("--block", type=int, default=0, help="read: also each run of so many")
    args = ap.parse_args()
    if args.stage == "check":
        if args.data is None:
            raise SystemExit("check needs --data")
        check(args.data, args.chunks, args.layout, args.deal)
    elif args.stage == "train":
        if args.data is None or args.out is None:
            raise SystemExit("train needs --data and --out")
        train(args)
    else:
        if args.out is None or args.positions is None or args.to is None:
            raise SystemExit("read needs --out, --positions and --to")
        folders = [Path(d) for d in args.layouts.split(",")] if args.layouts else None
        more = (folders, args.count, args.block)
        read(args.out, args.tag, args.positions, args.to, args.device, *more)


if __name__ == "__main__":
    main()
