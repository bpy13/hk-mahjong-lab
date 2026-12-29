"""A joint guess of the other players' hands, fitted to the network's own play
(study `docs/study-results/2026-12-15-review-late.md`; the data is `hand_real.py generate`).

The model reads the network's input row of the player to act and gives the chance of every
set of three hands the hidden tiles can make. It fills the hands one count at a time: the
seat after the player, the one across, the one before; within a hand the 34 tile kinds in
order. Each count is drawn given the counts already drawn, so a drawn hand hangs together
(runs, pairs, a hand close to winning), which 102 separate guesses do not. A count that the
hidden tiles or the hand's size rule out is never drawn, so every draw is a whole layout the
position allows, and its chance under the model is known exactly.

With `--scan` the decoder also reads, for the hand it is filling, which sets, pairs and
loose tiles the kinds already drawn make (`scan_hands`).

With `--ready` the model first says how far from ready each hand is (`hand_ready.py`: 0
ready, 1, 2, or 3 and more tiles away), given the hands already filled, and then fills the
hand knowing that. A hand filled count by count is seldom whole by chance; told what to aim
for, it is. `--tries N` (check, sample) fills a hand again, up to N times, while it does not
come out as far from ready as was said. `--device cuda` (train) fits on the graphics card, about
nine times faster than two busy CPU threads; the CPU fit is unchanged. `--min-disc N` (train)
fits on the decisions from N discards on only; the held-out watch still covers every stage.
`--more <dirs>` (train) adds the chunks of more folders (`hand_real_gpu.py`'s new hands), and
`--group N` streams them N chunks at a time (200 chunks hold about 3 GB; 1,000 at once, 8),
in a new order each epoch. `--best late` keeps the epoch that fits the held-out decisions
from the 48th discard on best. `--blind` reads none of `MARK_INPUTS`, the other seats'
drawn-tile marks, which the owner ruled nobody can tell (2026-11-20).

Two more outputs on the same body: `marg`, the same counts guessed one at a time from the
input row alone (the yardstick: what the joint model adds over separate guesses), and
`danger`, the chance that a discard is won at once and the points it costs then.

    python experiments/hand_model.py train --out <dir> --tag a [--chunks 0:400] [--epochs 8]
        [--scan] [--ready] [--device cuda] [--min-disc 36] [--more <dir,...> --group 200]
        [--best late] [--blind]
    python experiments/hand_model.py check --out <dir> --tag a [--tries 1]
    python experiments/hand_model.py sample --out <dir> --tag a --positions <file> --to <dir>
        [--layouts 256] [--ids 0:860] [--one-at-a-time] [--tries 1]
    python experiments/hand_model.py tables --out <dir> --tag a --positions <file>
        --to <file.jsonl> [--ids 0:860]

`train` holds out the hands whose seed is a multiple of 20. `check` scores a fit on them:
the log chance of the real hands (joint and one at a time), the danger output against the
base rate, how far drawn hands lie from the real ones and from each other (for a fair
guess the two are equal), and how often a drawn hand is ready against the real hands.
`sample` writes, for each position of a `positions.jsonl` file,
`<to>/pos-<id>.json` with `layouts` (the three hands as 102 digits, `evgrid`'s and
`evdanger`'s `layouts_dir=`), `logq` (each layout's log chance under the model; with
`--tries` above 1, before the refilling) and the
danger output for the 34 tile kinds (`dealin`: the chance that a discard of the kind is won
at once; `pay`: the player's points then).
`export` writes a model in the engine's format (`crates/search/src/hand_model.rs`:
`HandModel::from_bytes`; `--half` stores the weights as half-precision numbers). `fixture`
writes the engine's parity test data for one position of a `positions.jsonl` file: the model
(`--tag`, or with `--tiny` a small model with random weights, rounded to half precision), its
input row, the log chance PyTorch gives a few fixed layouts, the mean and spread of every
count over `--draws` draws with `--tries`, and the one-at-a-time chances `tables` states
(`crates/search/tests/hand_model.rs`).

    python experiments/hand_model.py export --out <dir> --tag i --to <file.mjhm> [--half]
    python experiments/hand_model.py fixture --out <dir> (--tag i | --tiny) --positions <file>
        --id 53 --to <file.json> --model-to <file.mjhm> [--draws 10000] [--tries 8] [--half]

`tables` writes one line a position to `<to>` (a `.jsonl` file): `p`, the one-at-a-time
guess as 102 rows of five chances (the seat after the player, across, before; 34 kinds
each; a count of 0 to 4). The answer key's hand sampler draws its candidate hands from them
(`crates/evcheck/src/hands.rs`); nothing in them reads a hidden tile. The engine states the
same rows (`HandModel::table`).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from hand_ready import classes as ready_classes
from hand_real import KINDS, STAGES
from torch import nn

SEATS = 3
STEPS = SEATS * KINDS
VALUES = 5
#: Width of `step_features`.
FEATS = 4 * KINDS + 4 * VALUES + 3 * VALUES + 3 + SEATS + SEATS + KINDS
#: Width of `scan_hands`' reading as `step_features` adds it (one-hot).
SCAN = 3 * VALUES + 4 + 6
#: Classes of `--ready`: 0 ready, 1, 2, and 3 for three tiles from ready or more.
CLASSES = 4
#: Width of the network's input row.
INPUTS = 4881
#: Hands held out of a fit: seeds that are a multiple of this.
HOLD = 20
#: The inputs of the row that carry another seat's drawn-tile mark (whether a discard was the
#: tile just drawn or came from the hand), which the owner ruled nobody can tell (2026-11-20):
#: passed planes 0-8 and 10-12, passed scalars 3-11, history scalars (24r + k) * 2 for the other
#: seats r = 1-3. Flipping only the other seats' marks on the 1,200 benchmark positions changes
#: 382 inputs, all of these. A `blind` model reads none of them.
MARK_INPUTS = sorted(
    {933 + 34 * p + t for p in (*range(9), 10, 11, 12) for t in range(34)}
    | {1409 + j for j in range(3, 12)}
    | {4685 + 2 * (24 * r + k) for r in (1, 2, 3) for k in range(24)}
)
ROW_KEYS = ("hands", "unseen", "dealin", "pay", "disc", "meta")


# ----- data ------------------------------------------------------------------------------


def chunk_paths(folder: Path) -> list[Path]:
    """The finished chunks of a data folder, in order (`chunk-*.tmp.npz` is being written)."""
    return sorted(p for p in folder.glob("chunk-*.npz") if ".tmp" not in p.name)


def load(out: Path, first: int = 0, last: int | None = None) -> dict[str, np.ndarray]:
    """Chunks `first` to `last` of `out/data`, one after the other."""
    paths = chunk_paths(out / "data")[first:last]
    if not paths:
        raise SystemExit(f"no chunks in {out / 'data'}")
    return load_paths(paths)


def load_paths(paths: list[Path]) -> dict[str, np.ndarray]:
    """The rows of `paths`, one chunk after the other."""
    # Sizes first, then one chunk at a time into place: the peak stays near the data's size.
    ptrs = []
    for p in paths:
        with np.load(p) as f:
            ptrs.append(f["x_ptr"].astype(np.int64))
    rows = sum(len(p) - 1 for p in ptrs)
    entries = sum(int(p[-1]) for p in ptrs)
    data: dict[str, np.ndarray] = {"x_ptr": np.zeros(rows + 1, dtype=np.int64)}
    r = z = 0
    for path, ptr in zip(paths, ptrs, strict=True):
        n, m = len(ptr) - 1, int(ptr[-1])
        with np.load(path) as f:
            for k in (*ROW_KEYS, "x_idx", "x_val"):
                part = f[k]
                if k not in data:
                    size = entries if k.startswith("x_") else rows
                    data[k] = np.empty((size, *part.shape[1:]), dtype=part.dtype)
                if k.startswith("x_"):
                    data[k][z : z + m] = part
                else:
                    data[k][r : r + n] = part
        data["x_ptr"][r + 1 : r + n + 1] = ptr[1:] + z
        r += n
        z += m
    return data


def take_rows(data: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    """A compact copy of `rows` of `data` (their input rows packed again)."""
    starts, ends = data["x_ptr"][rows], data["x_ptr"][rows + 1]
    lens = ends - starts
    ptr = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(lens, out=ptr[1:])
    take = np.repeat(starts - ptr[:-1], lens) + np.arange(int(ptr[-1]))
    out = {k: data[k][rows] for k in ROW_KEYS}
    out.update(x_ptr=ptr, x_idx=data["x_idx"][take], x_val=data["x_val"][take])
    return out


def split(meta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows to fit on and rows held out (whole hands to one side)."""
    held = meta[:, 0] % HOLD == 0
    return np.flatnonzero(~held), np.flatnonzero(held)


def sparse_batch(
    ptr: np.ndarray, idx: np.ndarray, val: np.ndarray, rows: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The input rows `rows` as `nn.EmbeddingBag` takes them: indices, row starts, values."""
    starts = ptr[rows]
    lens = ptr[rows + 1] - starts
    offsets = np.zeros(len(rows), dtype=np.int64)
    np.cumsum(lens[:-1], out=offsets[1:])
    take = np.repeat(starts - offsets, lens) + np.arange(int(lens.sum()))
    return (
        torch.from_numpy(idx[take].astype(np.int64)),
        torch.from_numpy(offsets),
        torch.from_numpy(val[take].astype(np.float32)),
    )


def dense_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dense input rows as `hand_real.sparse_rows` stores them (values as float16)."""
    rows, cols = np.nonzero(x)
    ptr = np.zeros(len(x) + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=len(x)), out=ptr[1:])
    return ptr, cols.astype(np.uint16), x[rows, cols].astype(np.float16)


# ----- the model -------------------------------------------------------------------------


def scan_hands(hands: torch.Tensor) -> torch.Tensor:
    """For every kind of every hand (rows, 3, 34), what the kinds below it hold when they are
    read once from the lowest up: tiles of the kind two below and of the kind below still
    free for a run, sets made, pairs, and tiles that fit nothing (rows, 3, 34, 5). The reading
    takes a run before a triplet, so it is one way to split the hand, not the best one. A
    count at or above the kind is not read.
    """
    zero = hands.new_zeros(hands.shape[0], SEATS)
    x, y, sets, pairs, dead = zero, zero, zero, zero, zero
    out = []
    for k in range(KINDS):
        if k in (9, 18, 27):
            # What the suit below left over fits nothing more.
            for t in (x, y):
                two = (t >= 2).float()
                pairs = pairs + two
                dead = dead + t - 2 * two
            x, y = zero, zero
        out.append(torch.stack([x, y, sets, pairs, dead], dim=-1))
        c = hands[:, :, k]
        if k < 27:
            run = torch.minimum(torch.minimum(x, y), c)
            x, y, c = x - run, y - run, c - run
            three = (c >= 3).float()
            two = (x >= 2).float()
            sets = sets + run + three
            pairs = pairs + two
            dead = dead + x - 2 * two
            x, y = y, c - 3 * three
        else:
            three = (c >= 3).float()
            rest = c - 3 * three
            sets = sets + three
            pairs = pairs + (rest == 2).float()
            dead = dead + (rest == 1).float()
    return torch.stack(out, dim=2)


def step_features(
    hands: torch.Tensor,
    unseen: torch.Tensor,
    sizes: torch.Tensor,
    steps: torch.Tensor,
    bounds_only: bool = False,
    scan: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """What is known when the count at each of `steps` is drawn, and the counts allowed.

    `hands` (rows, 3, 34) holds the counts drawn so far (a count at or after the step is not
    read, so the real hands may be passed whole), `unseen` (rows, 34) the copies hidden from
    the player, `sizes` (rows, 3) each hand's size, `steps` (rows, S) the steps (seat * 34 +
    kind). `scan` adds `scan_hands`' reading of the step's hand (SCAN more features).
    Returns the features (rows, S, FEATS; empty with `bounds_only`) and the smallest
    and largest count allowed.
    """
    rows, s = steps.shape
    j = steps // KINDS
    k = steps % KINDS
    kinds = torch.arange(KINDS, device=steps.device)
    before = (kinds[None, None, :] < k[..., None]).float()
    after = (kinds[None, None, :] > k[..., None]).float()
    own_all = hands.gather(1, j[..., None].expand(rows, s, KINDS))
    own = own_all * before
    first = hands[:, 0, :][:, None, :] * (j >= 1)[..., None]
    second = hands[:, 1, :][:, None, :] * (j >= 2)[..., None]
    rem = unseen[:, None, :] - first - second - own
    running = own.sum(-1)
    need = sizes.gather(1, j) - running
    at = k[..., None]
    rem_k = rem.gather(-1, at).squeeze(-1)
    cap_after = (rem * after).sum(-1)
    hi = torch.minimum(torch.minimum(rem_k, need), torch.full_like(need, VALUES - 1.0))
    lo = (need - cap_after).clamp(min=0.0)
    if bounds_only:
        return hands.new_zeros(0), lo, hi

    def hot(x: torch.Tensor, on: torch.Tensor | None = None, n: int = VALUES) -> torch.Tensor:
        h = F.one_hot(x.clamp(0, n - 1).long(), n).float()
        return h if on is None else h * on[..., None]

    # The same hand's counts one and two kinds below, inside a suit (a run's neighbours).
    suited = k < 27
    one = suited & (k % 9 >= 1)
    two = suited & (k % 9 >= 2)
    below1 = own_all.gather(-1, (k - 1).clamp(min=0)[..., None]).squeeze(-1)
    below2 = own_all.gather(-1, (k - 2).clamp(min=0)[..., None]).squeeze(-1)
    parts = [
        *(
            own / 4,
            first / 4,
            second / 4,
            rem / 4,
            hot(below1, one),
            hot(below2, two),
            hot(first.gather(-1, at).squeeze(-1), j >= 1),
            hot(second.gather(-1, at).squeeze(-1), j >= 2),
            hot(rem_k),
            hot(lo),
            hot(hi),
            (need / 14)[..., None],
            (running / 14)[..., None],
            (cap_after / 40)[..., None],
            (sizes / 14)[:, None, :].expand(rows, s, SEATS),
            F.one_hot(j, SEATS).float(),
            F.one_hot(k, KINDS).float(),
        )
    ]
    if scan:
        read = scan_hands(hands).view(rows, STEPS, 5)
        read = read.gather(1, steps[..., None].expand(rows, s, 5))
        widths = (VALUES, VALUES, VALUES, 4, 6)
        parts += [hot(read[..., i], n=n) for i, n in enumerate(widths)]
    return torch.cat(parts, dim=-1), lo, hi


def allowed(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Which of the counts 0..4 lie between `lo` and `hi` (a last axis of 5)."""
    v = torch.arange(VALUES, dtype=lo.dtype, device=lo.device)
    return (v >= lo[..., None]) & (v <= hi[..., None])


class HandNet(nn.Module):
    def __init__(
        self,
        inputs: int,
        width: int = 768,
        ctx: int = 32,
        glob: int = 128,
        dec: int = 256,
        scan: bool = False,
        ready: bool = False,
        blind: bool = False,
    ) -> None:
        super().__init__()
        self.config = {"inputs": inputs, "width": width, "ctx": ctx, "glob": glob, "dec": dec}
        self.config["scan"] = scan
        self.config["ready"] = ready
        self.config["blind"] = blind
        self.blind = blind
        if blind:
            keep = torch.ones(inputs)
            keep[MARK_INPUTS] = 0.0
            self.register_buffer("keep", keep)
        self.ctx = ctx
        self.scan = scan
        self.ready = ready
        self.bag = nn.EmbeddingBag(inputs, width, mode="sum")
        nn.init.normal_(self.bag.weight, std=0.05)
        self.bias = nn.Parameter(torch.zeros(width))
        self.mid = nn.Linear(width, width)
        self.pos = nn.Linear(width, STEPS * ctx)
        self.glob = nn.Linear(width, glob)
        self.marg = nn.Linear(width, STEPS * VALUES)
        self.danger = nn.Linear(width, 2 * KINDS)
        step_in = ctx + glob + FEATS + (SCAN if scan else 0)
        self.dec = nn.Sequential(
            nn.Linear(step_in + (CLASSES if ready else 0), dec),
            nn.ReLU(),
            nn.Linear(dec, dec),
            nn.ReLU(),
            nn.Linear(dec, VALUES),
        )
        if ready:
            # Read at a hand's first step: how far from ready the hand is.
            self.cls = nn.Sequential(nn.Linear(step_in, dec), nn.ReLU(), nn.Linear(dec, CLASSES))

    def encode(
        self, idx: torch.Tensor, offsets: torch.Tensor, values: torch.Tensor
    ) -> torch.Tensor:
        if self.blind:
            values = values * self.keep[idx]
        h = torch.relu(self.bag(idx, offsets, per_sample_weights=values) + self.bias)
        return torch.relu(self.mid(h))

    def heads(
        self, h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per step: the context the joint model reads and the one-at-a-time logits; the
        whole-position context; the danger output (2, 34: logit, points / 100)."""
        pos = self.pos(h).view(-1, STEPS, self.ctx)
        marg = self.marg(h).view(-1, STEPS, VALUES)
        return pos, torch.relu(self.glob(h)), marg, self.danger(h).view(-1, 2, KINDS)

    def step_logits(
        self,
        pos: torch.Tensor,
        glob: torch.Tensor,
        marg: torch.Tensor,
        feats: torch.Tensor,
        steps: torch.Tensor,
        joint: bool = True,
        cls: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Logits of the counts at `steps` (rows, S, 5). `joint=False`: the one-at-a-time
        guess alone. `cls` (rows, 3): with `ready`, how far from ready each hand is."""
        base = marg.gather(1, steps[..., None].expand(-1, -1, VALUES))
        if not joint:
            return base
        p = pos.gather(1, steps[..., None].expand(-1, -1, self.ctx))
        g = glob[:, None, :].expand(-1, steps.shape[1], -1)
        parts = [p, g, feats]
        if self.ready:
            assert cls is not None
            parts.append(F.one_hot(cls.gather(1, steps // KINDS), CLASSES).float())
        return self.dec(torch.cat(parts, dim=-1)) + base.detach()

    def class_logits(
        self, pos: torch.Tensor, glob: torch.Tensor, feats: torch.Tensor, steps: torch.Tensor
    ) -> torch.Tensor:
        """With `ready`: logits of how far from ready the hand that starts at each of `steps`
        is (rows, S, 4), read from that step's context and features."""
        p = pos.gather(1, steps[..., None].expand(-1, -1, self.ctx))
        g = glob[:, None, :].expand(-1, steps.shape[1], -1)
        return self.cls(torch.cat([p, g, feats], dim=-1))


def masked_nll(logits: torch.Tensor, ok: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Minus the log chance of `target` among the allowed counts, a step."""
    logits = logits.masked_fill(~ok, -1e9)
    return F.cross_entropy(logits.reshape(-1, VALUES), target.reshape(-1), reduction="none").view(
        target.shape
    )


def losses(
    model: HandNet,
    h: torch.Tensor,
    hands: torch.Tensor,
    unseen: torch.Tensor,
    picks: int,
    ready: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A row's minus log chance of the real hands under the joint model and one at a time
    (nats), the danger output, and with `ready` (rows, 3: how far from ready the real hands
    are) the minus log chance of those classes (else zeros); the joint figure is then the
    hands' given their classes, and the model's chance of the hands is at least the product.
    With `picks` below 102 the joint figure is an unbiased estimate from that many steps a
    row, drawn among the steps with more than one count allowed."""
    rows = hands.shape[0]
    sizes = hands.sum(-1)
    pos, glob, marg, danger = model.heads(h)
    nll_cls = hands.new_zeros(rows)
    if model.ready:
        assert ready is not None
        starts = (torch.arange(SEATS, device=hands.device) * KINDS)[None, :].expand(rows, SEATS)
        at_start, _, _ = step_features(hands, unseen, sizes, starts, scan=model.scan)
        logits = model.class_logits(pos, glob, at_start, starts)
        nll_cls = (
            F.cross_entropy(logits.reshape(-1, CLASSES), ready.reshape(-1), reduction="none")
            .view(rows, SEATS)
            .sum(1)
        )
    every = torch.arange(STEPS, device=hands.device)[None, :].expand(rows, STEPS)
    part = picks < STEPS
    feats, lo, hi = step_features(hands, unseen, sizes, every, part, scan=model.scan)
    ok = allowed(lo, hi)
    target = hands.view(rows, STEPS).long()
    assert bool(ok.gather(-1, target[..., None]).all()), "a real count is not allowed"
    nll_marg = masked_nll(marg, ok, target).sum(1)
    if picks >= STEPS:
        logits = model.step_logits(pos, glob, marg, feats, every, cls=ready)
        return masked_nll(logits, ok, target).sum(1), nll_marg, danger, nll_cls
    open_ = hi > lo
    chosen = (
        (torch.rand(rows, STEPS, device=hands.device) + open_.float()).topk(picks, dim=1).indices
    )
    feats, _, _ = step_features(hands, unseen, sizes, chosen, scan=model.scan)
    logits = model.step_logits(pos, glob, marg, feats, chosen, cls=ready)
    ok_chosen = ok.gather(1, chosen[..., None].expand(-1, -1, VALUES))
    ce = masked_nll(logits, ok_chosen, target.gather(1, chosen))
    took = open_.gather(1, chosen).float()
    scale = open_.sum(1).clamp(min=1) / took.sum(1).clamp(min=1)
    return (ce * took).sum(1) * scale, nll_marg, danger, nll_cls


def danger_loss(
    danger: torch.Tensor, dealin: torch.Tensor, pay: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed over a batch: the log loss of `won at once` over the legal discards, and the
    squared error of the points (in hundreds) where a discard is won."""
    legal = dealin >= 0
    won = dealin == 1
    bce = F.binary_cross_entropy_with_logits(
        danger[:, 0, :][legal], won[legal].float(), reduction="sum"
    )
    cost = ((danger[:, 1, :][won] - pay[won] / 100) ** 2).sum()
    return bce, cost


@torch.no_grad()
def draw_layouts(
    model: HandNet,
    h: torch.Tensor,
    unseen: torch.Tensor,
    sizes: torch.Tensor,
    n: int,
    gen: torch.Generator,
    joint: bool = True,
    tries: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`n` layouts for each position of `h`: the hands (positions * n, 3, 34; a position's
    layouts follow each other) and each layout's log chance under the model. With a `ready`
    model each hand's class is drawn first; with `tries` above 1 a hand that does not come
    out in its class is filled again, up to `tries` times in all (the log chance is then the
    last filling's, before that selection)."""
    pos, glob, marg, _ = model.heads(h)
    pos, glob, marg = (t.repeat_interleave(n, dim=0) for t in (pos, glob, marg))
    unseen = unseen.repeat_interleave(n, dim=0)
    sizes = sizes.repeat_interleave(n, dim=0)
    rows = unseen.shape[0]
    hands = torch.zeros(rows, SEATS, KINDS)
    logq = torch.zeros(rows)
    cls = torch.zeros(rows, SEATS, dtype=torch.long)
    aimed = model.ready and joint

    def fill(todo: torch.Tensor, seat: int) -> torch.Tensor:
        """Draws the 34 counts of `seat`'s hand in the rows `todo`; their log chance."""
        part = hands[todo]
        p, g, m, u, s, c = pos[todo], glob[todo], marg[todo], unseen[todo], sizes[todo], cls[todo]
        lq = torch.zeros(len(todo))
        for k in range(KINDS):
            steps = torch.full((len(todo), 1), seat * KINDS + k, dtype=torch.long)
            feats, lo, hi = step_features(part, u, s, steps, scan=model.scan)
            logits = model.step_logits(p, g, m, feats, steps, joint, c).squeeze(1)
            ok = allowed(lo, hi).squeeze(1)
            logp = torch.log_softmax(logits.masked_fill(~ok, -1e9), dim=-1)
            v = torch.multinomial(logp.exp(), 1, generator=gen)
            lq += logp.gather(1, v).squeeze(1)
            part[:, seat, k] = v.squeeze(1).float()
        hands[todo] = part
        return lq

    for seat in range(SEATS):
        todo = torch.arange(rows)
        if aimed:
            start = torch.full((rows, 1), seat * KINDS, dtype=torch.long)
            feats, _, _ = step_features(hands, unseen, sizes, start, scan=model.scan)
            logp = torch.log_softmax(model.class_logits(pos, glob, feats, start).squeeze(1), -1)
            c = torch.multinomial(logp.exp(), 1, generator=gen)
            cls[:, seat] = c.squeeze(1)
            logq += logp.gather(1, c).squeeze(1)
        seg = torch.zeros(rows)
        for attempt in range(max(tries, 1)):
            seg[todo] = fill(todo, seat)
            if not aimed or attempt + 1 >= tries:
                break
            got = torch.from_numpy(ready_classes(hands[todo, seat].numpy()))
            todo = todo[got != cls[todo, seat]]
            if len(todo) == 0:
                break
            hands[todo, seat] = 0.0
        logq += seg
    return hands, logq


# ----- stages ----------------------------------------------------------------------------


def tensors(data: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, torch.Tensor]:
    idx, offsets, values = sparse_batch(data["x_ptr"], data["x_idx"], data["x_val"], rows)
    return {
        "idx": idx,
        "offsets": offsets,
        "values": values,
        "hands": torch.from_numpy(data["hands"][rows].astype(np.float32)),
        "unseen": torch.from_numpy(data["unseen"][rows].astype(np.float32)),
        "dealin": torch.from_numpy(data["dealin"][rows].astype(np.int64)),
        "pay": torch.from_numpy(data["pay"][rows].astype(np.float32)),
        "ready": torch.from_numpy(ready_classes(data["hands"][rows])),
    }


@torch.no_grad()
def score(
    model: HandNet, data: dict[str, np.ndarray], rows: np.ndarray, batch: int = 512
) -> dict[str, np.ndarray]:
    """A row of `rows`: the exact minus log chance of the real hands (joint, one at a time)
    and the danger logits. With a `ready` model the joint figure counts the classes' part,
    given apart as `cls`: an upper bound on the model's own figure."""
    model.eval()
    dev = next(model.parameters()).device
    joint, marg, logit, cls = [], [], [], []
    for lo in range(0, len(rows), batch):
        t = {k: v.to(dev) for k, v in tensors(data, rows[lo : lo + batch]).items()}
        h = model.encode(t["idx"], t["offsets"], t["values"])
        a, b, d, c = losses(model, h, t["hands"], t["unseen"], STEPS, t["ready"])
        joint.append((a + c).cpu().numpy())
        marg.append(b.cpu().numpy())
        logit.append(d[:, 0, :].cpu().numpy())
        cls.append(c.cpu().numpy())
    model.train()
    return {
        "joint": np.concatenate(joint),
        "marg": np.concatenate(marg),
        "logit": np.concatenate(logit),
        "cls": np.concatenate(cls),
    }


def stage_rows(disc: np.ndarray) -> list[tuple[str, np.ndarray]]:
    out = [("all", np.ones(len(disc), dtype=bool))]
    for lo, hi in STAGES:
        name = f"{lo}-{hi - 1}" if hi < 999 else f"{lo}+"
        out.append((name, (disc >= lo) & (disc < hi)))
    return out


def bce_rows(logit: np.ndarray, dealin: np.ndarray) -> tuple[float, float, int]:
    """Over the legal discards: the danger output's log loss, the base rate's, the count."""
    legal = dealin >= 0
    y = (dealin[legal] == 1).astype(np.float64)
    if not len(y):
        return math.nan, math.nan, 0
    z = logit[legal].astype(np.float64)
    loss = np.mean(np.logaddexp(0, z) - y * z)
    p = float(np.clip(y.mean(), 1e-9, 1 - 1e-9))
    base = -(p * math.log(p) + (1 - p) * math.log(1 - p))
    return float(loss), float(base), int(len(y))


def summary(data: dict[str, np.ndarray], rows: np.ndarray, s: dict[str, np.ndarray]) -> dict:
    out = {}
    disc = data["disc"][rows]
    dealin = data["dealin"][rows]
    tiles = data["hands"][rows].sum((1, 2))
    for name, m in stage_rows(disc):
        if not m.any():
            continue
        loss, base, n = bce_rows(s["logit"][m], dealin[m])
        out[name] = {
            "rows": int(m.sum()),
            "joint": float(s["joint"][m].mean()),
            "marg": float(s["marg"][m].mean()),
            "joint_tile": float(s["joint"][m].sum() / tiles[m].sum()),
            "marg_tile": float(s["marg"][m].sum() / tiles[m].sum()),
            "danger": loss,
            "danger_base": base,
            "discards": n,
            "ready": float(s["cls"][m].mean()),
        }
    return out


def show(table: dict) -> str:
    lines = []
    for name, r in table.items():
        lines.append(
            f"  {name:>6}: {r['rows']:7d} rows, real hands {r['joint']:.2f} nats joint, "
            f"{r['marg']:.2f} one at a time ({r['joint_tile']:.3f} / {r['marg_tile']:.3f} a "
            f"tile); danger {r['danger']:.4f} against {r['danger_base']:.4f}"
            + (f"; of the joint, {r['ready']:.2f} for how far from ready" if r["ready"] else "")
        )
    return "\n".join(lines)


def watch_figure(table: dict, best: str) -> float:
    """The held-out figure that picks the checkpoint kept: the joint over all rows (`all`), or
    over the late rows (`late`: from the 48th discard on, the stages the late review reads)."""
    if best == "all":
        return float(table["all"]["joint"])
    late = [table[f"{lo}-{hi - 1}" if hi < 999 else f"{lo}+"] for lo, hi in STAGES if lo >= 48]
    return sum(t["joint"] * t["rows"] for t in late) / sum(t["rows"] for t in late)


def save(model: HandNet, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"config": model.config, "state": model.state_dict()}, tmp)
    tmp.replace(path)


def export(model: HandNet, path: Path, half: bool) -> None:
    """The model in the engine's format (`HandModel::from_bytes`): `MJHM`, version 1, the
    widths, flags and number type, then each tensor as a count and its numbers."""
    c = model.config
    flags = (1 if c["scan"] else 0) | (2 if c["ready"] else 0) | (4 if c["blind"] else 0)
    head = [1, c["inputs"], c["width"], c["ctx"], c["glob"], c["dec"], flags, 1 if half else 0]
    st = model.state_dict()
    names = ["keep"] if c["blind"] else []
    names += ["bias", "bag.weight"]
    for layer in ["mid", "pos", "glob", "marg", "dec.0", "dec.2", "dec.4"] + (
        ["cls.0", "cls.2"] if c["ready"] else []
    ):
        names += [f"{layer}.weight", f"{layer}.bias"]
    parts = [b"MJHM", np.asarray(head, dtype="<u4").tobytes()]
    for n in names:
        t = st[n].detach().cpu().numpy().ravel()
        parts.append(np.asarray([t.size], dtype="<u4").tobytes())
        parts.append(t.astype("<f2" if half else "<f4").tobytes())
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(b"".join(parts))
    tmp.replace(path)


def fixture(
    out: Path,
    tag: str | None,
    positions: Path,
    pid: int,
    to: Path,
    model_to: Path,
    draws: int,
    tries: int,
    half: bool,
    seed: int,
) -> None:
    """The engine's parity data for position `pid` (see the module docs)."""
    from mahjong import drawluck
    from mahjong._core import HkState, net_inputs

    torch.manual_seed(seed)
    if tag is None:
        model = HandNet(INPUTS, width=16, ctx=4, glob=8, dec=16, scan=True, ready=True, blind=True)
        with torch.no_grad():
            # Larger weights than the default start, so the counts' chances are far from even.
            for name, prm in model.named_parameters():
                if name.startswith(("dec", "cls", "marg")):
                    prm.mul_(4.0)
    else:
        model = load_model(out / f"hand-{tag}.pt")
    model.eval()
    if half:
        with torch.no_grad():
            for prm in model.parameters():
                prm.copy_(prm.half().float())
    export(model, model_to, half)
    p = next(
        json.loads(s)
        for s in positions.read_text(encoding="utf-8").splitlines()
        if s and json.loads(s)["id"] == pid
    )
    st = HkState.from_wall(p["wall"])
    for a in p["actions"]:
        st.apply(a)
    seat = st.current_player()
    obs = st.observation(seat)
    unseen = np.frombuffer(bytes(obs["unseen"]), dtype=np.uint8).astype(np.float32)
    sizes = np.asarray([obs["concealed_counts"][(seat + j) % 4] for j in (1, 2, 3)], np.float32)
    xb, _, (inp, _) = net_inputs(drawluck.NET, [st])
    ptr, idx, val = dense_rows(np.frombuffer(xb, dtype="<f4").reshape(1, inp))
    i, o, v = sparse_batch(ptr, idx, val, np.arange(1))
    gen = torch.Generator().manual_seed(seed)
    u, z = torch.from_numpy(unseen[None]), torch.from_numpy(sizes[None])
    with torch.no_grad():
        h = model.encode(i, o, v)
        fixed = torch.cat(
            [
                draw_layouts(model, h, u, z, 8, gen)[0],
                draw_layouts(model, h, u, z, 4, gen, joint=False)[0],
            ]
        )
        n = len(fixed)
        cls = torch.from_numpy(ready_classes(fixed.numpy()))
        nll, _, _, nll_cls = losses(
            model, h.expand(n, -1), fixed, u.expand(n, -1), STEPS, cls if model.ready else None
        )
        many, _ = draw_layouts(model, h, u, z, draws, gen, tries=tries)
        table = torch.softmax(model.heads(h)[2], dim=-1).reshape(-1)
    many = many.numpy().reshape(draws, STEPS)
    note = {
        "id": pid,
        "tag": tag or "tiny",
        "half": half,
        "tries": tries,
        "row_idx": [int(x) for x in i.tolist()],
        "row_val": [float(x) for x in v.tolist()],
        "unseen": [int(x) for x in unseen],
        "sizes": [int(x) for x in sizes],
        "layouts": ["".join(str(int(c)) for c in row) for row in fixed.reshape(n, STEPS).tolist()],
        "logq": [float(x) for x in (-(nll + nll_cls)).tolist()],
        "draws": draws,
        "mean": [round(float(x), 6) for x in many.mean(0)],
        "sd": [round(float(x), 6) for x in many.std(0)],
        "table": [round(float(x), 7) for x in table],
    }
    to.write_text(json.dumps(note), encoding="utf-8")
    size = model_to.stat().st_size
    print(f"{to}: {n} fixed layouts, {draws} draws; model {model_to} ({size} bytes)")


def load_model(path: Path) -> HandNet:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model = HandNet(**blob["config"])
    model.load_state_dict(blob["state"])
    return model


def train(
    out: Path,
    tag: str,
    chunks: tuple[int, int | None],
    epochs: int,
    batch: int,
    picks: int,
    rate: float,
    threads: int,
    width: int,
    dec: int,
    watch: int,
    seed: int,
    scan: bool = False,
    ready: bool = False,
    device: str = "cpu",
    min_disc: int = 0,
    best_by: str = "all",
    blind: bool = False,
) -> None:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    dev = torch.device(device)
    data = load(out, *chunks)
    fit, held = split(data["meta"])
    # Fit on the decisions from that many discards on only; the watch covers every stage as before.
    if min_disc > 0:
        fit = fit[data["disc"][fit] >= min_disc]
    held = held[:watch]
    model = HandNet(INPUTS, width=width, dec=dec, scan=scan, ready=ready, blind=blind).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=rate)
    total = epochs * math.ceil(len(fit) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=rate, total_steps=total, pct_start=0.05)
    print(
        f"{len(fit)} rows to fit, {len(held)} held out to watch, {total} steps, "
        f"{sum(p.numel() for p in model.parameters())} weights, {threads} threads, on {dev}",
        flush=True,
    )
    rng = np.random.default_rng(seed)
    log: list[dict] = []
    t0 = time.perf_counter()
    step = 0
    best = math.inf
    for epoch in range(epochs):
        order = rng.permutation(fit)
        run = np.zeros(4)
        seen = 0
        for lo in range(0, len(order), batch):
            t = {
                k: v.to(dev, non_blocking=True)
                for k, v in tensors(data, np.sort(order[lo : lo + batch])).items()
            }
            h = model.encode(t["idx"], t["offsets"], t["values"])
            joint, marg, danger, cls = losses(model, h, t["hands"], t["unseen"], picks, t["ready"])
            joint = joint + cls
            bce, cost = danger_loss(danger, t["dealin"], t["pay"])
            n = len(joint)
            loss = joint.mean() + marg.mean() + (5.0 * bce + cost) / n
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            run += np.array([joint.sum().item(), marg.sum().item(), bce.item(), cost.item()])
            seen += n
            if step % 200 == 0:
                a = run / seen
                print(
                    f"{time.strftime('%H:%M:%S')} epoch {epoch + 1} step {step}/{total}: "
                    f"joint {a[0]:.2f} (estimate), one at a time {a[1]:.2f}, danger {a[2]:.4f}, "
                    f"{time.perf_counter() - t0:.0f} s",
                    flush=True,
                )
                run[:] = 0
                seen = 0
        table = summary(data, held, score(model, data, held))
        print(f"epoch {epoch + 1}, held out:\n{show(table)}", flush=True)
        log.append({"epoch": epoch + 1, "seconds": time.perf_counter() - t0, "held": table})
        save(model, out / f"hand-{tag}-last.pt")
        if watch_figure(table, best_by) < best:
            best = watch_figure(table, best_by)
            save(model, out / f"hand-{tag}.pt")
        (out / f"train-{tag}.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


def watch_rows(paths: list[Path], group: int, watch: int) -> dict[str, np.ndarray]:
    """The first `watch` held-out rows of `paths` (whole hands, the rows `train` watches),
    loading `group` chunks at a time."""
    parts: list[dict[str, np.ndarray]] = []
    for k in range(0, len(paths), group):
        part = load_paths(paths[k : k + group])
        parts.append(take_rows(part, split(part["meta"])[1]))
        del part
        if sum(len(x["meta"]) for x in parts) >= watch:
            break
    keys = (*ROW_KEYS, "x_idx", "x_val")
    out = {key: np.concatenate([x[key] for x in parts]) for key in keys}
    lens = np.concatenate([np.diff(x["x_ptr"]) for x in parts])
    out["x_ptr"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    return take_rows(out, np.arange(min(watch, len(out["meta"]))))


def train_stream(
    out: Path,
    tag: str,
    more: list[Path],
    group: int,
    epochs: int,
    batch: int,
    picks: int,
    rate: float,
    threads: int,
    width: int,
    dec: int,
    watch: int,
    seed: int,
    scan: bool = False,
    ready: bool = False,
    device: str = "cpu",
    min_disc: int = 0,
    best_by: str = "all",
    blind: bool = False,
) -> None:
    """`train` on more hands than fit in memory: the chunks of `out/data` and of each chunk
    folder in `more`, `group` chunks at a time in a new order each epoch, rows shuffled within
    a group (the next group loads while one trains). It watches the rows `train` watches (the
    first `watch` held-out rows of `out/data`), so the figures compare."""
    from concurrent.futures import ThreadPoolExecutor

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    dev = torch.device(device)
    paths = chunk_paths(out / "data") + [p for m in more for p in chunk_paths(m)]
    if not paths:
        raise SystemExit("no chunks")
    seen_data = watch_rows(paths, group, watch)
    held = np.arange(len(seen_data["meta"]))
    # Rows to fit in each chunk (the small arrays only), then the exact number of steps.
    counts = []
    for p in paths:
        with np.load(p) as f:
            keep = f["meta"][:, 0] % HOLD != 0
            if min_disc > 0:
                keep &= f["disc"] >= min_disc
            counts.append(int(keep.sum()))
    order_rng = np.random.default_rng(seed + 1)
    orders = [order_rng.permutation(len(paths)) for _ in range(epochs)]
    groups = [[o[k : k + group] for k in range(0, len(o), group)] for o in orders]
    total = sum(math.ceil(sum(counts[i] for i in g) / batch) for e in groups for g in e)
    model = HandNet(INPUTS, width=width, dec=dec, scan=scan, ready=ready, blind=blind).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=rate)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=rate, total_steps=total, pct_start=0.05)
    print(
        f"{len(paths)} chunks, {sum(counts)} rows to fit, {len(held)} held out to watch, "
        f"groups of {group} chunks, {total} steps, "
        f"{sum(p.numel() for p in model.parameters())} weights, {threads} threads, on {dev}",
        flush=True,
    )
    rng = np.random.default_rng(seed)
    log: list[dict] = []
    t0 = time.perf_counter()
    step = 0
    best = math.inf
    pool = ThreadPoolExecutor(1)

    def get(ids: np.ndarray) -> dict[str, np.ndarray]:
        return load_paths([paths[i] for i in sorted(ids)])

    for epoch in range(epochs):
        run = np.zeros(4)
        seen = 0
        nxt = pool.submit(get, groups[epoch][0])
        for g in range(len(groups[epoch])):
            data = nxt.result()
            if g + 1 < len(groups[epoch]):
                nxt = pool.submit(get, groups[epoch][g + 1])
            fit = split(data["meta"])[0]
            if min_disc > 0:
                fit = fit[data["disc"][fit] >= min_disc]
            rows = rng.permutation(fit)
            for lo in range(0, len(rows), batch):
                t = {
                    k: v.to(dev, non_blocking=True)
                    for k, v in tensors(data, np.sort(rows[lo : lo + batch])).items()
                }
                h = model.encode(t["idx"], t["offsets"], t["values"])
                joint, marg, danger, cls = losses(
                    model, h, t["hands"], t["unseen"], picks, t["ready"]
                )
                joint = joint + cls
                bce, cost = danger_loss(danger, t["dealin"], t["pay"])
                n = len(joint)
                loss = joint.mean() + marg.mean() + (5.0 * bce + cost) / n
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                step += 1
                run += np.array([joint.sum().item(), marg.sum().item(), bce.item(), cost.item()])
                seen += n
                if step % 200 == 0:
                    a = run / seen
                    print(
                        f"{time.strftime('%H:%M:%S')} epoch {epoch + 1} step {step}/{total}: "
                        f"joint {a[0]:.2f} (estimate), one at a time {a[1]:.2f}, "
                        f"danger {a[2]:.4f}, {time.perf_counter() - t0:.0f} s",
                        flush=True,
                    )
                    run[:] = 0
                    seen = 0
            del data
        table = summary(seen_data, held, score(model, seen_data, held))
        print(f"epoch {epoch + 1}, held out:\n{show(table)}", flush=True)
        log.append(
            {"epoch": epoch + 1, "steps": step, "seconds": time.perf_counter() - t0, "held": table}
        )
        save(model, out / f"hand-{tag}-last.pt")
        if watch_figure(table, best_by) < best:
            best = watch_figure(table, best_by)
            save(model, out / f"hand-{tag}.pt")
        (out / f"train-{tag}.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    pool.shutdown()


def hand_distance(layout: np.ndarray, real: np.ndarray) -> np.ndarray:
    """The share of the layouts' tiles that the same seat does not hold in `real` (as
    `evgrid`'s `hand_dist`); the last two axes are (3, 34)."""
    off = np.clip(layout.astype(np.int64) - real.astype(np.int64), 0, None).sum((-1, -2))
    return off / np.maximum(layout.sum((-1, -2)), 1)


def check(
    out: Path,
    tag: str,
    chunks: tuple[int, int | None],
    threads: int,
    n: int,
    positions: int,
    tries: int = 1,
) -> None:
    torch.set_num_threads(threads)
    model = load_model(out / f"hand-{tag}.pt")
    model.eval()
    data = load(out, *chunks)
    _, held = split(data["meta"])
    table = summary(data, held, score(model, data, held))
    print(f"held out, {len(held)} rows:\n{show(table)}", flush=True)
    # Drawn hands against the real ones and against each other.
    rng = np.random.default_rng(0)
    some = np.sort(rng.choice(held, size=min(positions, len(held)), replace=False))
    gen = torch.Generator().manual_seed(0)
    rows = []
    for joint in (True, False):
        to_real, between, ready = [], [], []
        for lo in range(0, len(some), 32):
            part = some[lo : lo + 32]
            t = tensors(data, part)
            h = model.encode(t["idx"], t["offsets"], t["values"])
            sizes = t["hands"].sum(-1)
            hands, _ = draw_layouts(model, h, t["unseen"], sizes, n, gen, joint, tries)
            drawn = hands.numpy().reshape(len(part), n, SEATS, KINDS)
            real = data["hands"][part][:, None]
            to_real.append(hand_distance(drawn, real).mean(1))
            between.append(hand_distance(drawn[:, : n // 2], drawn[:, n // 2 :]).mean(1))
            # A seat's share of layouts in which its hand is ready.
            ready.append((ready_classes(drawn) == 0).mean(1))
        rows.append((np.concatenate(to_real), np.concatenate(between), np.concatenate(ready)))
    disc = data["disc"][some]
    is_ready = (ready_classes(data["hands"][some]) == 0).astype(np.float64)
    dist = {}
    for name, m in stage_rows(disc):
        if not m.any():
            continue
        dist[name] = {
            "rows": int(m.sum()),
            "joint_to_real": float(rows[0][0][m].mean()),
            "joint_between": float(rows[0][1][m].mean()),
            "marg_to_real": float(rows[1][0][m].mean()),
            "marg_between": float(rows[1][1][m].mean()),
            "ready_real": float(is_ready[m].mean()),
        }
        d = dist[name]
        spread = float(((is_ready[m] - is_ready[m].mean()) ** 2).mean())
        for key, said in (("joint", rows[0][2][m]), ("marg", rows[1][2][m])):
            d[f"{key}_ready"] = float(said.mean())
            # 1 less the squared error of the said chance over the base rate's.
            miss = float(((is_ready[m] - said) ** 2).mean())
            d[f"{key}_ready_skill"] = 1 - miss / spread if spread > 0 else math.nan
        print(
            f"  {name:>6}: {d['rows']:5d} positions, drawn hands differ from the real ones in "
            f"{d['joint_to_real']:.3f} of their tiles and from each other in "
            f"{d['joint_between']:.3f}; one at a time {d['marg_to_real']:.3f} and "
            f"{d['marg_between']:.3f}; a hand is ready: real {d['ready_real']:.3f}, drawn "
            f"{d['joint_ready']:.3f} (skill {d['joint_ready_skill']:+.3f}), one at a time "
            f"{d['marg_ready']:.3f} ({d['marg_ready_skill']:+.3f})",
            flush=True,
        )
    result = {"held": table, "distance": dist, "layouts": n, "tries": tries}
    (out / f"check-{tag}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def sample(
    out: Path,
    tag: str,
    positions: Path,
    to: Path,
    n: int,
    threads: int,
    seed: int,
    joint: bool,
    ids: tuple[int, int | None] = (0, None),
    tries: int = 1,
) -> None:
    from mahjong import drawluck
    from mahjong._core import HkState, net_inputs

    torch.set_num_threads(threads)
    model = load_model(out / f"hand-{tag}.pt")
    model.eval()
    to.mkdir(parents=True, exist_ok=True)
    lines = [json.loads(s) for s in positions.read_text(encoding="utf-8").splitlines() if s]
    lines = [p for p in lines if p["id"] >= ids[0] and (ids[1] is None or p["id"] < ids[1])]
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    done = 0
    for lo in range(0, len(lines), 16):
        part = [p for p in lines[lo : lo + 16] if not (to / f"pos-{p['id']:05d}.json").exists()]
        if not part:
            continue
        states, unseen, sizes = [], [], []
        for p in part:
            s = HkState.from_wall(p["wall"])
            for a in p["actions"]:
                s.apply(a)
            seat = s.current_player()
            if seat != p["seat"]:
                raise SystemExit(f"position {p['id']}: seat {seat} is to act, not {p['seat']}")
            obs = s.observation(seat)
            states.append(s)
            unseen.append(np.frombuffer(bytes(obs["unseen"]), dtype=np.uint8))
            sizes.append([obs["concealed_counts"][(seat + j) % 4] for j in (1, 2, 3)])
        xb, _, (inp, _) = net_inputs(drawluck.NET, states)
        ptr, idx, val = dense_rows(np.frombuffer(xb, dtype="<f4").reshape(len(states), inp))
        i, o, v = sparse_batch(ptr, idx, val, np.arange(len(states)))
        h = model.encode(i, o, v)
        with torch.no_grad():
            danger = model.heads(h)[3]
        won = torch.sigmoid(danger[:, 0, :]).numpy()
        pay = 100 * danger[:, 1, :].numpy()
        hands, logq = draw_layouts(
            model,
            h,
            torch.from_numpy(np.asarray(unseen, dtype=np.float32)),
            torch.from_numpy(np.asarray(sizes, dtype=np.float32)),
            n,
            gen,
            joint,
            tries,
        )
        digits = hands.numpy().astype(np.uint8).reshape(len(part), n, STEPS)
        logq = logq.numpy().reshape(len(part), n)
        for k, p in enumerate(part):
            rows = ["".join(map(str, row)) for row in digits[k].tolist()]
            note = {
                "id": p["id"],
                "layouts": rows,
                "logq": [round(float(x), 3) for x in logq[k]],
                "dealin": [round(float(x), 5) for x in won[k]],
                "pay": [round(float(x), 1) for x in pay[k]],
            }
            path = to / f"pos-{p['id']:05d}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(note), encoding="utf-8")
            tmp.replace(path)
        done += len(part)
        if (lo // 16) % 10 == 0:
            print(f"{done} positions, {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"{done} positions written to {to}", flush=True)


def tables(
    out: Path,
    tag: str,
    positions: Path,
    to: Path,
    threads: int,
    ids: tuple[int, int | None] = (0, None),
) -> None:
    from mahjong import drawluck
    from mahjong._core import HkState, net_inputs

    torch.set_num_threads(threads)
    model = load_model(out / f"hand-{tag}.pt")
    model.eval()
    to.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.loads(s) for s in positions.read_text(encoding="utf-8").splitlines() if s]
    lines = [p for p in lines if p["id"] >= ids[0] and (ids[1] is None or p["id"] < ids[1])]
    t0 = time.perf_counter()
    rows_out: list[str] = []
    for lo in range(0, len(lines), 64):
        part = lines[lo : lo + 64]
        states = []
        for p in part:
            s = HkState.from_wall(p["wall"])
            for a in p["actions"]:
                s.apply(a)
            seat = s.current_player()
            if seat != p["seat"]:
                raise SystemExit(f"position {p['id']}: seat {seat} is to act, not {p['seat']}")
            states.append(s)
        xb, _, (inp, _) = net_inputs(drawluck.NET, states)
        ptr, idx, val = dense_rows(np.frombuffer(xb, dtype="<f4").reshape(len(states), inp))
        i, o, v = sparse_batch(ptr, idx, val, np.arange(len(states)))
        with torch.no_grad():
            marg = model.heads(model.encode(i, o, v))[2]
            prob = torch.softmax(marg, dim=-1).numpy()
        for k, p in enumerate(part):
            flat = [float(f"{x:.4e}") for x in prob[k].reshape(-1).tolist()]
            rows_out.append(json.dumps({"id": p["id"], "seat": p["seat"], "p": flat}))
    tmp = to.with_suffix(".tmp")
    tmp.write_text("\n".join(rows_out) + "\n", encoding="utf-8")
    tmp.replace(to)
    took = time.perf_counter() - t0
    print(f"{len(rows_out)} positions written to {to}, {took:.0f} s", flush=True)


def chunk_range(text: str) -> tuple[int, int | None]:
    lo, _, hi = text.partition(":")
    return int(lo or 0), int(hi) if hi else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("train", "check", "sample", "tables", "export", "fixture"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--tag", required=name != "fixture")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--seed", type=int, default=1)
        if name in ("export", "fixture"):
            p.add_argument("--to", type=Path, required=True)
            p.add_argument("--half", action="store_true")
        if name == "fixture":
            p.add_argument("--tiny", action="store_true")
            p.add_argument("--positions", type=Path, required=True)
            p.add_argument("--id", type=int, required=True)
            p.add_argument("--model-to", type=Path, required=True)
            p.add_argument("--draws", type=int, default=10000)
            p.add_argument("--tries", type=int, default=8)
        if name not in ("sample", "tables", "export", "fixture"):
            p.add_argument("--chunks", type=chunk_range, default=(0, None))
        if name == "train":
            p.add_argument("--epochs", type=int, default=8)
            p.add_argument("--batch", type=int, default=1024)
            p.add_argument("--picks", type=int, default=24)
            p.add_argument("--rate", type=float, default=1e-3)
            p.add_argument("--width", type=int, default=768)
            p.add_argument("--dec", type=int, default=256)
            p.add_argument("--scan", action="store_true")
            p.add_argument("--ready", action="store_true")
            p.add_argument("--watch", type=int, default=20000)
            p.add_argument("--device", default="cpu")
            p.add_argument("--min-disc", type=int, default=0)
            p.add_argument("--more", default="", help="more chunk folders, comma-separated")
            p.add_argument("--group", type=int, default=0, help="stream this many chunks at a time")
            p.add_argument(
                "--best", choices=("all", "late"), default="all", help="keep the best on"
            )
            p.add_argument(
                "--blind", action="store_true", help="read no other seat's drawn-tile mark"
            )
        if name not in ("train", "tables", "export", "fixture"):
            p.add_argument("--tries", type=int, default=1)
        if name == "check":
            p.add_argument("--layouts", type=int, default=64)
            p.add_argument("--positions", type=int, default=2000)
        if name == "sample":
            p.add_argument("--positions", type=Path, required=True)
            p.add_argument("--to", type=Path, required=True)
            p.add_argument("--layouts", type=int, default=256)
            p.add_argument("--ids", type=chunk_range, default=(0, None))
            p.add_argument("--one-at-a-time", action="store_true")
        if name == "tables":
            p.add_argument("--positions", type=Path, required=True)
            p.add_argument("--to", type=Path, required=True)
            p.add_argument("--ids", type=chunk_range, default=(0, None))
    args = parser.parse_args()
    if args.stage == "train" and (args.group > 0 or args.more):
        train_stream(
            args.out,
            args.tag,
            [Path(m) for m in args.more.split(",") if m],
            args.group if args.group > 0 else 200,
            args.epochs,
            args.batch,
            args.picks,
            args.rate,
            args.threads,
            args.width,
            args.dec,
            args.watch,
            args.seed,
            args.scan,
            args.ready,
            args.device,
            args.min_disc,
            args.best,
            args.blind,
        )
    elif args.stage == "train":
        train(
            args.out,
            args.tag,
            args.chunks,
            args.epochs,
            args.batch,
            args.picks,
            args.rate,
            args.threads,
            args.width,
            args.dec,
            args.watch,
            args.seed,
            args.scan,
            args.ready,
            args.device,
            args.min_disc,
            args.best,
            args.blind,
        )
    elif args.stage == "check":
        check(
            args.out,
            args.tag,
            args.chunks,
            args.threads,
            args.layouts,
            args.positions,
            args.tries,
        )
    elif args.stage == "export":
        export(load_model(args.out / f"hand-{args.tag}.pt"), args.to, args.half)
    elif args.stage == "fixture":
        fixture(
            args.out,
            None if args.tiny else args.tag,
            args.positions,
            args.id,
            args.to,
            args.model_to,
            args.draws,
            args.tries,
            args.half,
            args.seed,
        )
    elif args.stage == "tables":
        tables(args.out, args.tag, args.positions, args.to, args.threads, args.ids)
    else:
        sample(
            args.out,
            args.tag,
            args.positions,
            args.to,
            args.layouts,
            args.threads,
            args.seed,
            not args.one_at_a_time,
            args.ids,
            args.tries,
        )


if __name__ == "__main__":
    main()
