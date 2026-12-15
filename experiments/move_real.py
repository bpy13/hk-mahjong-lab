"""A move reader fitted on the review's own readings made with the real hands
(study `docs/study-results/2026-12-15-review-late.md`).

The review after a game values each move on guessed layouts of the other players' hands.
From the 24th discard what limits it is the guess, not the reading: made on the real hands,
the same reading states nearly all of the truth. The real hands of a self-play position are
a fair draw of what the play so far allows. So the reading made on the real hands, averaged
over the positions that look alike to the player, is the reading a perfect guess would give
with no limit on layouts. A least-squares fit from what the player sees to that reading
learns this average, and needs no guess of the hands.

Data: `crates/evcheck/src/bin/evpos.rs` writes decisions of self-play hands (several a hand)
and `evgrid labels=N` reads every legal move of each on the real hands, the undrawn wall in
N orders: the value head's reads after the 4-discard round (`h`), the real points of the
rounds that ended first (`r`), the fast play-outs' ends (`e`) and, with `labels_net`, the
same two for the network's own round (`nh`, `nr`); each as two halves of the orders. With
`net_full=1` the network's round is played on to the end of the hand and `ne` is its real
points: one draw of what the benchmark without the real hands averages (the real hands of a
self-play decision are a fair draw of the hands its play allows), so a fit to `ne` learns
that benchmark's value of each move from what the player sees.

    python experiments/move_real.py rows --out <dir> --positions <pos.jsonl> \
        --labels <label dir> --name p0
    python experiments/move_real.py train --out <dir> --tag a
    python experiments/move_real.py read --out <dir> --tag a --positions <file> --to <file.npz>

Run from a frozen package (`<pkg>\\python` on `PYTHONPATH`, the package as the working
folder), as `value_real.py`. `rows` replays each decision and stores the network's input row
for the player to act (sparse), its merged trunk output and the labels (`data/<name>.npz`);
without `--labels` no labels. `train` fits one net from the frozen network's features to
every reading of every action code. `--model tile` (the default) is built as the network's
own move head: a suited tile's moves read that tile's column of the conv tower's output with
the merged output added in, honour and other moves read the merged output. `--model flat`
reads the merged output alone (it has no column a tile). The fit is scored on the legal
moves as the difference from the position's mean over them (a reading's level is common to
the moves and tells nothing about which is better). Hands whose number is a multiple of 20
are held out; the epoch that states most of the held-out `h` and `r` readings is kept.
`read` writes the fitted readings of every action code for the decisions of a positions file.
`train --cache <folder>` keeps each data file's tile features there, so a second fit on the
same files does not compute them again (about 7 kB a decision).

`ne` is far noisier than the round's readings (one play-out to the end a wall order). `train
--residual` fits, beside the readings, what `ne` leaves over them, `nc = ne - nh - nr`: the
round's two readings carry most of `ne` with little noise, and `nh + nr + nc` states `ne`.
`--weights ne=0.1,nc=0.1` scales a reading's squared error in the loss, so the noisy ones do
not drown the others in the shared layers. `--judge` names what the kept epoch is chosen by:
readings, or a sum of the held-out table (`nh+nr`, `nh+nr+nc`: each scored against `ne`).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

#: Stages by discards made, as the review study's tables.
STAGES = ((0, 24), (24, 48), (48, 60), (60, 999))
#: The readings `evgrid labels=` writes, in the order they are stored.
READINGS = ("h", "r", "e", "nh", "nr", "ne")
#: Hands held out of a fit: numbers that are a multiple of this.
HOLD = 20
META = ("id", "hand", "seat", "discards", "call")
#: Action codes (`NUM_ACTION_CODES`); honour tiles a kind of move; moves that name no tile.
CODES, HONOURS, GLOBALS = 134, 7, 5


# ----- the network's features ------------------------------------------------------------


def replay(lines: list[dict]) -> Iterator[Any]:
    """The state at each decision of `lines` (`Position::to_json` objects), the player to
    act checked. Decisions of one hand that follow each other are replayed in one pass."""
    from mahjong._core import HkState

    state, played, hand = None, [], None
    for p in lines:
        acts = p["actions"]
        if state is None or hand != p["hand"] or acts[: len(played)] != played:
            state, played = HkState.from_wall(p["wall"]), []
        for a in acts[len(played) :]:
            state.apply(a)
        played, hand = acts, p["hand"]
        if state.current_player() != p["seat"]:
            raise SystemExit(f"decision {p['id']}: seat {state.current_player()} is to act")
        yield state.copy()


def input_batches(lines: list[dict], size: int = 256) -> Iterator[np.ndarray]:
    """The network's input rows for the player to act, `size` decisions at a time."""
    from mahjong import drawluck
    from mahjong._core import net_inputs

    def rows_of(states: list) -> np.ndarray:
        xb, _, (inp, _) = net_inputs(drawluck.NET, states)
        return np.frombuffer(xb, dtype="<f4").reshape(len(states), inp).copy()

    batch: list = []
    for state in replay(lines):
        batch.append(state)
        if len(batch) == size:
            yield rows_of(batch)
            batch = []
    if batch:
        yield rows_of(batch)


def trunk_feats(critic: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The frozen network's features for input rows `x`: the conv tower's output for every
    suited tile `(B, 3, C, 9)` and the merged output `(B, merge)`, as `SuitCNN.forward_all`
    builds them before its heads."""
    from mahjong.rl.cnn import SUIT_LEN, _pool, split_planes

    b = x.shape[0]
    suits, rest = split_planes(x, critic.cfg.passed, critic.cfg.history)
    h = F.relu(critic.honour2(F.relu(critic.honour1(rest))))
    y = F.relu(critic.stem(suits.reshape(b * 3, critic.in_planes, SUIT_LEN)))
    for blk in critic.blocks:
        _, ctx_in = _pool(y, h)
        y = blk(y, ctx_in)
    _, merge_in = _pool(y, h)
    return y.reshape(b, 3, y.shape[1], SUIT_LEN), F.relu(critic.merge(merge_in))


def dense(part: dict[str, np.ndarray], lo: int, hi: int) -> np.ndarray:
    """Rows `lo..hi` of a stored part's sparse input rows."""
    ptr = part["x_ptr"]
    out = np.zeros((hi - lo, int(part["width"])), dtype=np.float32)
    a, b = int(ptr[lo]), int(ptr[hi])
    at = np.repeat(np.arange(hi - lo), np.diff(ptr[lo : hi + 1]))
    out[at, part["x_idx"][a:b].astype(np.int64)] = part["x_val"][a:b]
    return out


# ----- rows ------------------------------------------------------------------------------


def read_lines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def rows(out: Path, positions: Path, labels: Path | None, name: str, threads: int) -> None:
    """`data/<name>.npz`: the input rows, the merged trunk output and, with `labels`, the
    readings of the decisions of `positions` (a decision without a label line is left out)."""
    from mahjong import drawluck

    torch.set_num_threads(threads)
    lines = read_lines(positions)
    note: dict[str, np.ndarray] = {}
    if labels is not None:
        found: dict[int, dict] = {}
        for path in sorted(labels.glob("labels-*.jsonl")):
            for rec in read_lines(path):
                found[rec["id"]] = rec
        lines = [p for p in lines if p["id"] in found]
        got = [found[p["id"]] for p in lines]
        keys = [k for k in READINGS if all(k in g for g in got)]
        counts = np.array([len(g["moves"]) for g in got], dtype=np.int64)
        ptr = np.zeros(len(got) + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        # lab[move, reading, half]
        lab = np.zeros((int(ptr[-1]), len(keys), 2), dtype=np.float32)
        for i, g in enumerate(got):
            for k, key in enumerate(keys):
                lab[ptr[i] : ptr[i + 1], k, :] = np.asarray(g[key], dtype=np.float32).T
        note = {
            "m_ptr": ptr,
            "m_code": np.concatenate([np.asarray(g["moves"], dtype=np.int16) for g in got]),
            "m_logp": np.concatenate([np.asarray(g["logp"], dtype=np.float32) for g in got]),
            "y": lab,
            "readings": np.array(keys),
            "orders": np.array([got[0]["n"], got[0]["net_n"]] if got else [0, 0]),
        }
    t0 = time.perf_counter()
    critic = drawluck._critic(drawluck.CKPT)
    zs, counts_x, idx, val, width = [], [], [], [], 0
    for x in input_batches(lines):
        with torch.no_grad():
            _, z = trunk_feats(critic, torch.from_numpy(x))
            if not zs and not torch.allclose(z, critic.trunk(torch.from_numpy(x)), atol=1e-5):
                raise SystemExit("trunk_feats does not rebuild the network's trunk output")
        zs.append(z.numpy().astype(np.float16))
        mask = x != 0
        counts_x.append(mask.sum(1))
        idx.append(np.nonzero(mask)[1].astype(np.int16))
        val.append(x[mask])
        width = x.shape[1]
    x_ptr = np.zeros(len(lines) + 1, dtype=np.int64)
    if lines:
        np.cumsum(np.concatenate(counts_x), out=x_ptr[1:])
    meta = np.array([[int(p[k]) for k in META] for p in lines], dtype=np.int64).reshape(-1, 5)
    folder = out / "data"
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{name}.tmp.npz"
    np.savez_compressed(
        tmp,
        z=np.concatenate(zs) if zs else np.zeros((0, 512), dtype=np.float16),
        x_ptr=x_ptr,
        x_idx=np.concatenate(idx) if idx else np.zeros(0, dtype=np.int16),
        x_val=np.concatenate(val) if val else np.zeros(0, dtype=np.float32),
        width=np.array(width),
        meta=meta,
        **note,
    )
    tmp.replace(folder / f"{name}.npz")
    kind = f"readings {[str(k) for k in note['readings']]}" if note else "no readings"
    print(f"{name}: {len(lines)} decisions, {kind}, {time.perf_counter() - t0:.0f} s", flush=True)


# ----- the fit ---------------------------------------------------------------------------


def tile_feats(part: dict[str, np.ndarray], critic: Any, name: str) -> np.ndarray:
    """The conv tower's output `(n, 3, C, 9)` for a stored part's decisions, as float16."""
    n = len(part["meta"])
    out: np.ndarray | None = None
    t0 = time.perf_counter()
    for lo in range(0, n, 512):
        hi = min(lo + 512, n)
        with torch.no_grad():
            y, _ = trunk_feats(critic, torch.from_numpy(dense(part, lo, hi)))
        if out is None:
            out = np.zeros((n, *y.shape[1:]), dtype=np.float16)
        out[lo:hi] = y.numpy()
    print(f"  features of {name}: {n} decisions, {time.perf_counter() - t0:.0f} s", flush=True)
    return out if out is not None else np.zeros((0, 3, 128, 9), dtype=np.float16)


def part_feats(part: dict[str, np.ndarray], name: str, cache: Path | None) -> np.ndarray:
    """The conv tower's output for a stored part, from `cache/<name>-feat.npy` when that
    file fits the part; else computed (and kept there for the next fit)."""
    n = len(part["meta"])
    file = cache / f"{name}-feat.npy" if cache is not None else None
    if file is not None and file.exists():
        kept = np.load(file, mmap_mode="r")
        if len(kept) == n:
            return kept
    from mahjong import drawluck

    feats = tile_feats(part, drawluck._critic(drawluck.CKPT), name)
    if file is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".tmp.npy")
        np.save(tmp, feats)
        tmp.replace(file)
    return feats


def load(
    out: Path, names: list[str] | None, kind: str, cache: Path | None = None
) -> dict[str, np.ndarray]:
    """Every labelled file of `out/data` (or those named), one after the other; for the
    `tile` model with the conv tower's output for every decision."""
    paths = sorted(p for p in (out / "data").glob("*.npz") if ".tmp" not in p.name)
    if names:
        paths = [p for p in paths if p.stem in names]
    sizes = []
    for path in list(paths):
        with np.load(path) as f:
            if "y" not in f.files:
                paths.remove(path)
                continue
            sizes.append(len(f["meta"]))
    if not paths:
        raise SystemExit(f"no labelled rows in {out / 'data'}")
    feat: np.ndarray | None = None
    parts = []
    at = 0
    for path, size in zip(paths, sizes, strict=True):
        with np.load(path) as f:
            part = {k: f[k] for k in f.files}
        if kind == "tile":
            got = part_feats(part, path.stem, cache)
            if feat is None:
                feat = np.empty((sum(sizes), *got.shape[1:]), dtype=np.float16)
            feat[at : at + size] = got
        at += size
        for k in ("x_ptr", "x_idx", "x_val"):
            part.pop(k, None)
        parts.append(part)
    keys = [k for k in READINGS if all(k in list(p["readings"]) for p in parts)]
    data = {
        "z": np.concatenate([p["z"] for p in parts]),
        "meta": np.concatenate([p["meta"] for p in parts]),
        "m_code": np.concatenate([p["m_code"] for p in parts]).astype(np.int64),
        "y": np.concatenate(
            [p["y"][:, [list(p["readings"]).index(k) for k in keys], :] for p in parts]
        ),
        "readings": np.array(keys),
    }
    if feat is not None:
        data["feat"] = feat
    counts = np.concatenate([np.diff(p["m_ptr"]) for p in parts])
    data["m_ptr"] = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=data["m_ptr"][1:])
    return data


class MoveNet(nn.Module):
    """From the frozen network's features to every reading of every action code.

    `tile`: as the network's own move head, a suited tile's four kinds of move (discard,
    concealed kong, added kong, chow) read that tile's column of the conv tower's output
    with a projection of the merged output added in; the honour tiles' moves and the five
    moves that name no tile read the merged output. `flat`: all from the merged output."""

    def __init__(
        self,
        readings: list[str],
        kind: str = "tile",
        channels: int = 128,
        width: int = 512,
        hidden: int = 256,
    ):
        super().__init__()
        self.config = {
            "readings": readings,
            "kind": kind,
            "channels": channels,
            "width": width,
            "hidden": hidden,
        }
        r = len(readings)
        if kind == "flat":
            self.flat = nn.Sequential(
                nn.Linear(width, 2 * hidden),
                nn.ReLU(),
                nn.Linear(2 * hidden, 2 * hidden),
                nn.ReLU(),
                nn.Linear(2 * hidden, CODES * r),
            )
        else:
            self.zproj = nn.Linear(width, channels)
            self.suit = nn.Sequential(
                nn.Conv1d(channels, hidden, 3, padding=1),
                nn.ReLU(),
                nn.Conv1d(hidden, hidden, 1),
                nn.ReLU(),
                nn.Conv1d(hidden, 4 * r, 1),
            )
            self.rest = nn.Sequential(
                nn.Linear(width, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, (3 * HONOURS + GLOBALS) * r),
            )

    def forward(self, feat: torch.Tensor | None, z: torch.Tensor) -> torch.Tensor:
        """(positions, codes, readings); `feat` is the conv tower's output `(B, 3, C, 9)`."""
        b, r = z.shape[0], len(self.config["readings"])
        if self.config["kind"] == "flat":
            return self.flat(z).reshape(b, CODES, r)
        assert feat is not None
        t = F.relu(feat + self.zproj(z)[:, None, :, None])
        s = self.suit(t.reshape(b * 3, t.shape[2], t.shape[3]))
        # (B, suit, kind, reading, rank) -> (B, kind, tile, reading)
        s = s.reshape(b, 3, 4, r, -1).permute(0, 2, 1, 4, 3).reshape(b, 4, 27, r)
        g = self.rest(z).reshape(b, 3 * HONOURS + GLOBALS, r)
        h = HONOURS
        # The order of the action codes, as the network's own move head lays them out.
        return torch.cat(
            [
                s[:, 0],  # 0-26 discard, suited
                g[:, 0:h],  # 27-33 discard, honours
                g[:, 3 * h : 3 * h + 1],  # 34 self-drawn win
                s[:, 1],  # 35-61 concealed kong, suited
                g[:, h : 2 * h],  # 62-68
                s[:, 2],  # 69-95 added kong, suited
                g[:, 2 * h : 3 * h],  # 96-102
                g[:, 3 * h + 1 :],  # 103-106 pass, win, pung, kong
                s[:, 3],  # 107-133 chow
            ],
            1,
        )


def move_batch(ptr: np.ndarray, picked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For the positions `picked`: the indices of their moves and, per move, the place of
    its position in `picked`."""
    starts, lens = ptr[picked], ptr[picked + 1] - ptr[picked]
    offsets = np.zeros(len(picked), dtype=np.int64)
    np.cumsum(lens[:-1], out=offsets[1:])
    take = np.repeat(starts - offsets, lens) + np.arange(int(lens.sum()))
    return take, np.repeat(np.arange(len(picked)), lens)


def centred(x: torch.Tensor, place: torch.Tensor, n: int) -> torch.Tensor:
    """`x` (moves, ...) less its position's mean over the position's moves."""
    total = torch.zeros((n, *x.shape[1:]), dtype=x.dtype).index_add_(0, place, x)
    count = torch.zeros(n, dtype=x.dtype).index_add_(0, place, torch.ones(len(x), dtype=x.dtype))
    shape = (n, *([1] * (x.dim() - 1)))
    return x - (total / count.reshape(shape))[place]


def predict(
    model: MoveNet, data: dict[str, np.ndarray], picked: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fitted readings of the legal moves of `picked` (ascending) and the labels' two
    halves, all less the position's mean: (moves, readings) and (moves, readings, 2)."""
    take, place = move_batch(data["m_ptr"], picked)
    place_t = torch.from_numpy(place)
    feat = None
    if "feat" in data:
        feat = torch.from_numpy(data["feat"][picked].astype(np.float32))
    out = model(feat, torch.from_numpy(data["z"][picked].astype(np.float32)))
    got = out[place_t, torch.from_numpy(data["m_code"][take])]
    want = torch.from_numpy(data["y"][take])
    n = len(picked)
    return centred(got, place_t, n), centred(want, place_t, n)


def held_table(
    model: MoveNet,
    data: dict[str, np.ndarray],
    held: np.ndarray,
    sums: tuple[tuple[str, list[int], int], ...] = (),
) -> dict:
    """On the held-out positions, by stage and reading: the share of the labels' differences
    the fit states, with the luck of the wall's order taken out by the two halves
    (`1 - sum (a - x)(b - x) / sum a b`), the same at the fit's best scale (`best`), and the
    labels' mean square a position. `sums` are `(name, readings added up, reading stated)`:
    the share of the stated reading's labels that the sum of the fitted readings states."""
    model.eval()
    disc = data["meta"][held, 3]
    r = len(model.config["readings"])
    table: dict[str, dict] = {}
    with torch.no_grad():
        for lo, hi in ((0, 999), *STAGES):
            part = held[(disc >= lo) & (disc < hi)]
            if len(part) == 0:
                continue
            miss = torch.zeros(r, dtype=torch.float64)
            base = torch.zeros(r, dtype=torch.float64)
            cross = torch.zeros(r, dtype=torch.float64)
            own = torch.zeros(r, dtype=torch.float64)
            added = {label: [0.0, 0.0] for label, _, _ in sums}
            for at in range(0, len(part), 2048):
                got, want = predict(model, data, part[at : at + 2048])
                a, b = want[..., 0].double(), want[..., 1].double()
                miss += ((a - got) * (b - got)).sum(0)
                base += (a * b).sum(0)
                cross += (got * (a + b) / 2).sum(0)
                own += (got * got).sum(0)
                for label, cols, target in sums:
                    x = got[:, cols].sum(1).double()
                    added[label][0] += float(((a[:, target] - x) * (b[:, target] - x)).sum())
                    added[label][1] += float((a[:, target] * b[:, target]).sum())
            name = "all" if hi == 999 and lo == 0 else f"{lo}+" if hi == 999 else f"{lo}-{hi - 1}"
            table[name] = {
                "positions": int(len(part)),
                "share": [
                    round(float(1 - m / b), 4) if b > 0 else None
                    for m, b in zip(miss, base, strict=True)
                ],
                "best": [
                    round(float(c * c / (o * b)), 4) if b > 0 and o > 0 else None
                    for c, o, b in zip(cross, own, base, strict=True)
                ],
                "square": [round(float(b) / len(part), 2) for b in base],
            }
            if sums:
                table[name]["sums"] = {
                    label: round(1 - m / b, 4) if b > 0 else None for label, (m, b) in added.items()
                }
    return table


def train(
    out: Path,
    tag: str,
    names: list[str] | None,
    kind: str,
    epochs: int,
    hidden: int,
    lr: float,
    weight_decay: float,
    batch: int,
    threads: int,
    part: float,
    cache: Path | None = None,
    judge: tuple[str, ...] = ("h", "r"),
    weights: dict[str, float] | None = None,
    residual: bool = False,
) -> None:
    torch.set_num_threads(threads)
    data = load(out, names, kind, cache)
    # Seeded here, so the fit does not depend on whether the features came from the cache.
    torch.manual_seed(0)
    readings = [str(k) for k in data["readings"]]
    if residual:
        if any(k not in readings for k in ("ne", "nh", "nr")):
            raise SystemExit("--residual needs the readings ne, nh and nr in every data file")
        y = data["y"]
        e, h, r = (readings.index(k) for k in ("ne", "nh", "nr"))
        data["y"] = np.concatenate([y, (y[:, e] - y[:, h] - y[:, r])[:, None, :]], 1)
        readings.append("nc")
    sums: tuple[tuple[str, list[int], int], ...] = ()
    if all(k in readings for k in ("ne", "nh", "nr")):
        round_ = [readings.index("nh"), readings.index("nr")]
        sums = (("nh+nr", round_, readings.index("ne")),)
        if "nc" in readings:
            sums += (("nh+nr+nc", [*round_, readings.index("nc")], readings.index("ne")),)
    scale = torch.tensor([(weights or {}).get(k, 1.0) for k in readings], dtype=torch.float32)
    hands = data["meta"][:, 1]
    fit, held = np.flatnonzero(hands % HOLD != 0), np.flatnonzero(hands % HOLD == 0)
    if part < 1.0:
        # A learning curve: the first `part` of the hands that are fitted on.
        own = np.unique(hands[fit])
        fit = fit[np.isin(hands[fit], own[: max(1, int(len(own) * part))])]
    model = MoveNet(readings, kind, width=data["z"].shape[1], hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(fit) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = np.random.default_rng(0)
    judged = [k for k, name in enumerate(readings) if name in judge]
    judged_sums = [label for label, _, _ in sums if label in judge]
    if not judged and not judged_sums:
        judged = [0]
    best: tuple[float, dict] | None = None
    history = []
    t0 = time.perf_counter()
    print(
        f"{tag}: model {kind}, {len(fit)} decisions to fit on, {len(held)} held out, "
        f"readings {readings}",
        flush=True,
    )
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(fit)
        total = np.zeros(len(readings))
        for at in range(0, len(order), batch):
            picked = np.sort(order[at : at + batch])
            got, want = predict(model, data, picked)
            err = ((got - want.mean(-1)) ** 2).sum(0) / len(picked)
            opt.zero_grad()
            (err * scale).sum().backward()
            opt.step()
            sched.step()
            total += err.detach().numpy() * len(picked)
        table = held_table(model, data, held, sums)
        shares = table["all"]["share"]
        marks = [shares[k] for k in judged] + [table["all"]["sums"][s] for s in judged_sums]
        score = float(np.mean([m if m is not None else -1.0 for m in marks]))
        if best is None or score > best[0]:
            best = (score, {n: v.clone() for n, v in model.state_dict().items()})
        history.append({"epoch": epoch + 1, "fit": (total / len(fit)).round(3).tolist(), **table})
        late = table.get("48-59", {}).get("share")
        both = f", sums {table['all']['sums']}" if sums else ""
        print(
            f"{tag} epoch {epoch + 1}: fit {(total / len(fit)).round(1).tolist()}, held-out "
            f"share {shares}, at 48-59 {late}{both}, {time.perf_counter() - t0:.0f} s",
            flush=True,
        )
    if best is not None:
        model.load_state_dict(best[1])
    final = held_table(model, data, held, sums)
    torch.save({"config": model.config, "state": model.state_dict()}, out / f"move-{tag}.pt")
    rec = {
        "tag": tag,
        "model": kind,
        "decisions": int(len(fit)),
        "hands": int(len(np.unique(hands[fit]))),
        "held_out": int(len(held)),
        "readings": readings,
        "epochs": epochs,
        "hidden": hidden,
        "rate": lr,
        "judge": list(judge),
        "weights": weights or {},
        "kept": final,
        "history": history,
        "seconds": time.perf_counter() - t0,
    }
    (out / f"train-{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({"tag": tag, "readings": readings, "kept": final}), flush=True)


def load_model(path: Path) -> MoveNet:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    c = saved["config"]
    model = MoveNet(c["readings"], c["kind"], c["channels"], c["width"], c["hidden"])
    model.load_state_dict(saved["state"])
    model.eval()
    return model


def read(out: Path, tag: str, positions: Path, to: Path, threads: int) -> None:
    """`to` (npz): `id`, `discards` and `out` (decisions, codes, readings): the fitted
    readings of every action code at each decision of `positions`."""
    from mahjong import drawluck

    torch.set_num_threads(threads)
    model = load_model(out / f"move-{tag}.pt")
    critic = drawluck._critic(drawluck.CKPT)
    lines = read_lines(positions)
    got = []
    for x in input_batches(lines):
        with torch.no_grad():
            feat, z = trunk_feats(critic, torch.from_numpy(x))
            got.append(model(feat, z).numpy().astype(np.float32))
    to.parent.mkdir(parents=True, exist_ok=True)
    tmp = to.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        id=np.array([p["id"] for p in lines], dtype=np.int64),
        discards=np.array([p["discards"] for p in lines], dtype=np.int64),
        out=np.concatenate(got),
        readings=np.array(model.config["readings"]),
    )
    tmp.replace(to)
    print(f"{len(lines)} decisions read into {to}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("stage", choices=("rows", "train", "read"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--positions", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--names", help="train: the data files to fit on, comma-separated (all)")
    ap.add_argument("--tag", default="a")
    ap.add_argument("--to", type=Path)
    ap.add_argument("--model", choices=("tile", "flat"), default="tile")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--rate", type=float, default=1e-3)
    ap.add_argument("--decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--part", type=float, default=1.0, help="train: share of the hands used")
    ap.add_argument("--cache", type=Path, help="train: a folder that keeps the tile features")
    ap.add_argument("--judge", default="h,r", help="train: what the kept epoch is chosen by")
    ap.add_argument("--weights", default="", help="train: loss weights, as ne=0.1,nc=0.1")
    ap.add_argument("--residual", action="store_true", help="train: also fit nc = ne - nh - nr")
    args = ap.parse_args()
    if args.stage == "rows":
        if args.positions is None or not args.name:
            raise SystemExit("rows needs --positions and --name")
        rows(args.out, args.positions, args.labels, args.name, args.threads)
    elif args.stage == "train":
        names = args.names.split(",") if args.names else None
        train(
            args.out,
            args.tag,
            names,
            args.model,
            args.epochs,
            args.hidden,
            args.rate,
            args.decay,
            args.batch,
            args.threads,
            args.part,
            args.cache,
            tuple(args.judge.split(",")),
            {k: float(v) for k, v in (w.split("=") for w in args.weights.split(",") if w)},
            args.residual,
        )
    else:
        if args.positions is None or args.to is None:
            raise SystemExit("read needs --positions and --to")
        read(args.out, args.tag, args.positions, args.to, args.threads)


if __name__ == "__main__":
    main()
