"""`experiments/evmove.py`: the rows of a chunk of practice hands, the targets, one pass of
the fit and the held-out figures. The fit from the benchmark network's own trunk needs the
network files and runs as a trial on real chunks (the study note)."""

import argparse
import importlib.util
import json
import os
import pickle
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ev = _load("evmove")
CPU = torch.device("cpu")
TINY = {
    "channels": 16,
    "blocks": 1,
    "kernel": 3,
    "honour_hidden": 16,
    "merge": 32,
    "value_hidden": 8,
    "oracle": False,
    "passed": True,
    "history": True,
}


def _chunk(x: np.ndarray, move: list[int], g: list[float], nxt: list[int], **more: Any) -> dict:
    """A chunk as `chunk_rows` returns it, from dense input rows."""
    n = len(x)
    r, col = np.nonzero(x)
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(r, minlength=n), out=ptr[1:])
    link = np.asarray(nxt, dtype=np.int32)
    depth = np.zeros(n, dtype=np.int16)
    for i in range(n - 1, -1, -1):
        if link[i] >= 0:
            depth[i] = depth[link[i]] + 1
    return {
        "x_ptr": ptr,
        "x_idx": col.astype(np.int16),
        "x_val": x[r, col].astype(np.float16),
        "move": np.asarray(move, dtype=np.uint8),
        "g": np.asarray(g, dtype=np.float32),
        "nxt": link,
        "depth": depth,
        "seat": np.zeros(n, dtype=np.uint8),
        "disc": np.asarray(more.get("disc", np.zeros(n)), dtype=np.uint8),
        "phase": np.zeros(n, dtype=np.uint8),
        "kind": np.asarray(more.get("kind", np.zeros(n)), dtype=np.uint8),
        "e_row": np.asarray(more.get("e_row", []), dtype=np.int32),
        "e_move": np.asarray(more.get("e_move", []), dtype=np.uint8),
        "e_g": np.asarray(more.get("e_g", []), dtype=np.float32),
        "e_nxt": np.asarray(more.get("e_nxt", []), dtype=np.int32),
        "width": np.asarray(x.shape[1], dtype=np.int32),
    }


def _numbered(n: int) -> np.ndarray:
    """Input rows whose first input is the row's number, from 1."""
    x = np.zeros((n, ev.INPUTS), dtype=np.float32)
    x[:, 0] = np.arange(1, n + 1)
    return x


class Table(nn.Module):
    """A stand-in model: a fixed figure for every row (by the row's first input) and code."""

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.table = nn.Parameter(table.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.table[x[:, 0].long() - 1]


#: Five rows: 0 then 2 are one seat's decisions of a hand, 3 then 4 another's; 1 is the first
#: row of the branch that left row 0. A second branch left row 3 and a third row 2.
FIVE = {
    "move": [3, 7, 3, 20, 9],
    "g": [10.0, -12.0, 10.0, 8.0, 8.0],
    "nxt": [2, -1, -1, 4, -1],
    "kind": [0, 1, 0, 0, 0],
    "disc": [3, 30, 50, 50, 10],
    "e_row": [0, 3, 2],
    "e_move": [5, 21, 30],
    "e_g": [-12.0, 30.0, 4.0],
    "e_nxt": [1, -1, -1],
}


def _five() -> tuple[Any, torch.Tensor]:
    grp = ev.Group([_chunk(_numbered(5), **FIVE)], CPU)
    table = torch.from_numpy(np.random.default_rng(5).normal(0, 20, (5, 134))).float()
    return grp, table


@pytest.fixture(autouse=True, scope="module")
def _one_thread() -> Any:
    """Tiny tensors: more threads only wait on each other beside the PC's other work."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_the_mark_inputs_are_the_hand_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    hm = _load("hand_model")
    assert hm.MARK_INPUTS == ev.MARK_INPUTS
    assert hm.INPUTS == ev.INPUTS


def test_targets_lean_on_the_next_decision_of_the_line() -> None:
    g = torch.tensor([10.0, 4.0, 10.0, 10.0])
    nxt = torch.tensor([2, -1, 3, -1])
    depth = torch.tensor([2, 0, 1, 0])
    q = torch.tensor([1.0, 2.0, 3.0, 5.0])
    assert ev.lambda_targets(g, nxt, depth, q, 1.0).tolist() == [10.0, 4.0, 10.0, 10.0]
    # Row 2: half the judge's figure of row 3 and half row 3's own target; row 0 the same
    # one decision earlier.
    assert ev.lambda_targets(g, nxt, depth, q, 0.5).tolist() == [5.25, 4.0, 7.5, 10.0]
    assert ev.lambda_targets(g, nxt, depth, q, 0.0).tolist() == [3.0, 4.0, 5.0, 10.0]
    t = ev.lambda_targets(g, nxt, depth, q, 0.5)
    e_g, e_nxt = torch.tensor([20.0, -6.0]), torch.tensor([2, -1])
    assert ev.branch_targets(e_g, e_nxt, q, t, 1.0).tolist() == [20.0, -6.0]
    # A branch with a later decision of its mover leans on it; one without keeps its result.
    assert ev.branch_targets(e_g, e_nxt, q, t, 0.5).tolist() == [5.25, -6.0]


def test_a_group_numbers_its_chunks_rows_as_one() -> None:
    rng = np.random.default_rng(1)
    dense = []
    for n in (4, 3):
        x = np.zeros((n, ev.INPUTS), dtype=np.float32)
        for row in x:
            row[rng.choice(ev.INPUTS, size=12, replace=False)] = rng.integers(1, 9, 12) / 8
        dense.append(x)
    one = _chunk(dense[0], [1, 2, 3, 4], [5, 5, 6, 6], [1, -1, 3, -1], e_row=[2], e_nxt=[-1])
    two = _chunk(dense[1], [7, 8, 9], [1, 1, 2], [1, -1, -1], e_row=[0], e_nxt=[2])
    grp = ev.Group([one, two], CPU)
    assert grp.n == 7
    assert grp.nxt.tolist() == [1, -1, 3, -1, 5, -1, -1]
    assert grp.e_row.tolist() == [2, 4]
    assert grp.e_nxt.tolist() == [-1, 6]
    assert grp.depth.tolist() == [1, 0, 1, 0, 1, 0, 0]
    rows = torch.tensor([6, 0, 4, 3])
    assert np.array_equal(grp.dense(rows).numpy(), np.concatenate(dense)[rows.numpy()])


def test_a_pass_reports_the_errors_of_the_figures_and_of_the_gaps() -> None:
    grp, table = _five()
    model = Table(table)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    got = ev.fit_group(model, None, opt, grp, 1.0, batch=3, branch_weight=2.0, pair_weight=1.0)
    q = table.numpy().astype(np.float64)
    rows = [
        (q[r, m] - g) ** 2 for r, (m, g) in enumerate(zip(FIVE["move"], FIVE["g"], strict=True))
    ]
    samples = list(zip(FIVE["e_row"], FIVE["e_move"], FIVE["e_g"], strict=True))
    branch = [(q[r, m] - g) ** 2 for r, m, g in samples]
    gaps = [((q[r, m] - q[r, FIVE["move"][r]]) - (g - FIVE["g"][r])) ** 2 for r, m, g in samples]
    assert got["rows"] == 5 and got["branches"] == 3
    assert got["loss"] == pytest.approx((sum(rows) + 2 * sum(branch)) / (5 + 2 * 3), abs=0.02)
    assert got["gap_loss"] == pytest.approx(sum(gaps) / 3, abs=0.02)


def test_a_pass_below_lambda_one_asks_the_judge() -> None:
    grp, table = _five()
    model = Table(table)
    judge = Table(table + 3.0).requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    got = ev.fit_group(
        model, judge, opt, grp, 0.0, batch=4, branch_weight=1.0, pair_weight=0.0, ema=0.0
    )
    q = table.numpy().astype(np.float64)
    told = q + 3.0
    move, nxt = FIVE["move"], FIVE["nxt"]
    want = [told[n, move[n]] if n >= 0 else g for n, g in zip(nxt, FIVE["g"], strict=True)]
    rows = [(q[r, move[r]] - want[r]) ** 2 for r in range(5)]
    # The first branch's mover decides again at row 1; the others' lines end with no decision.
    want_e = [told[1, move[1]], 30.0, 4.0]
    branch = [
        (q[r, m] - t) ** 2 for r, m, t in zip(FIVE["e_row"], FIVE["e_move"], want_e, strict=True)
    ]
    assert got["loss"] == pytest.approx((sum(rows) + sum(branch)) / 8, abs=0.02)


def test_the_judge_follows_the_model() -> None:
    grp, table = _five()
    model = Table(table)
    judge = Table(torch.zeros_like(table)).requires_grad_(False)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    ev.fit_group(model, judge, opt, grp, 0.5, batch=100, ema=0.25)
    assert torch.allclose(judge.table, 0.25 * table)


def test_the_model_does_not_read_the_mark_inputs() -> None:
    torch.manual_seed(3)
    net = ev.EvNet(TINY, hidden=16)
    x = torch.rand(5, ev.INPUTS)
    marked = x.clone()
    marked[:, ev.MARK_INPUTS] += 3.0
    out = net(x)
    assert out.shape == (5, 134)
    assert torch.equal(out, net(marked))
    other = x.clone()
    other[:, 0] += 3.0
    assert not torch.equal(out, net(other))


def test_a_frozen_trunk_is_not_taught() -> None:
    torch.manual_seed(4)
    net = ev.EvNet(TINY, hidden=16)
    x = torch.rand(3, ev.INPUTS)
    net(x).sum().backward()
    assert all(p.grad is not None for p in net.trunk_parameters())
    net.zero_grad(set_to_none=True)
    net.frozen = True
    net(x).sum().backward()
    assert all(p.grad is None for p in net.trunk_parameters())
    assert all(p.grad is not None for p in net.head.parameters())


@pytest.mark.parametrize("half", [False, True])
def test_passes_bring_the_figures_to_the_results(half: bool) -> None:
    # `half`: the model's pass in 16-bit floats, the steps through a scaler (`--half`).
    scaler = torch.amp.GradScaler("cpu") if half else None
    torch.manual_seed(6)
    rng = np.random.default_rng(6)
    n = 48
    x = np.zeros((n, ev.INPUTS), dtype=np.float32)
    free = np.setdiff1d(np.arange(ev.INPUTS), ev.MARK_INPUTS)
    for row in x:
        row[rng.choice(free, size=30, replace=False)] = 1.0
    move = rng.integers(0, 34, n)
    g = np.where(np.arange(n) % 2 == 0, 24.0, -24.0)
    e_row = np.arange(0, n, 4)
    chunk = _chunk(
        x,
        move.tolist(),
        g.tolist(),
        [-1] * n,
        e_row=e_row,
        e_move=((move[e_row] + 1) % 34),
        e_g=(g[e_row] - 16.0),
        e_nxt=[-1] * len(e_row),
    )
    grp = ev.Group([chunk], CPU)
    net = ev.EvNet(TINY, hidden=16)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    first = ev.fit_group(net, None, opt, grp, 1.0, batch=16, seed=0, scaler=scaler)
    for k in range(1, 80):
        last = ev.fit_group(net, None, opt, grp, 1.0, batch=16, seed=k, scaler=scaler)
    assert last["loss"] < 0.25 * first["loss"]
    assert last["gap_loss"] < 0.25 * first["gap_loss"]


def test_the_held_out_figures_by_stage() -> None:
    grp, table = _five()
    model = Table(table)
    sums = ev.held_sums(model, grp)
    out = ev.held_table([sums])
    q = table.numpy().astype(np.float64)
    move, g = FIVE["move"], FIVE["g"]
    # Rows 0 and 4 are early hand rows; row 1 (middle) is a branch's row and is not counted.
    assert [out[s]["rows"] for s in ev.STAGE_NAMES] == [2, 0, 2]
    assert [out[s]["branches"] for s in ev.STAGE_NAMES] == [1, 0, 2]
    early = np.mean([g[0] - q[0, move[0]], g[4] - q[4, move[4]]])
    assert out["early"]["residual"] == pytest.approx(early, abs=1e-3)
    # The two late branches left rows 3 and 2.
    real = np.array([30.0 - 8.0, 4.0 - 10.0])
    said = np.array([q[3, 21] - q[3, move[3]], q[2, 30] - q[2, move[2]]])
    assert out["late"]["gap_real"] == pytest.approx(real.mean(), abs=1e-3)
    assert out["late"]["gap_said"] == pytest.approx(said.mean(), abs=1e-3)
    assert out["late"]["gap_slope"] == pytest.approx(
        (real * said).sum() / (said**2).sum(), abs=1e-3
    )
    assert out["late"]["branch_residual"] == pytest.approx(
        np.mean([30.0 - q[3, 21], 4.0 - q[2, 30]]), abs=1e-3
    )


def test_the_step_size_rises_then_falls() -> None:
    assert ev.rate_at(0.0) == 0.0
    assert ev.rate_at(0.01) == pytest.approx(0.5)
    assert ev.rate_at(0.02) == pytest.approx(1.0)
    assert ev.rate_at(1.0) == pytest.approx(0.05)
    steps = [ev.rate_at(p) for p in np.linspace(0.02, 1.0, 50)]
    assert all(a >= b for a, b in zip(steps, steps[1:], strict=False))


def test_the_last_chunks_are_held_out(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for k in range(10):
        (data / f"chunk-{k:05d}.npz").write_bytes(b"")
    (data / "chunk-00010.tmp.npz").write_bytes(b"")
    fit, held = ev.chunk_files(tmp_path, 3, 1.0)
    assert [p.name for p in fit] == [f"chunk-{k:05d}.npz" for k in range(7)]
    assert [p.name for p in held] == [f"chunk-{k:05d}.npz" for k in (7, 8, 9)]
    fit, held = ev.chunk_files(tmp_path, 3, 0.3)
    assert len(fit) == 2 and len(held) == 3
    with pytest.raises(SystemExit):
        ev.chunk_files(tmp_path, 10, 1.0)
    # Held out from a place on: chunks made later are fitted, the held-out ones stay.
    fit, held = ev.chunk_files(tmp_path, 3, 1.0, held_from=4)
    assert [p.name for p in held] == [f"chunk-{k:05d}.npz" for k in (4, 5, 6)]
    assert [p.name for p in fit] == [f"chunk-{k:05d}.npz" for k in (0, 1, 2, 3, 7, 8, 9)]
    with pytest.raises(SystemExit):
        ev.chunk_files(tmp_path, 3, 1.0, held_from=8)
    # Mixed: the same chunks in an order that follows the seed; the held-out ones as before.
    mixed, held2 = ev.chunk_files(tmp_path, 3, 1.0, held_from=4, mixed=1)
    again, _ = ev.chunk_files(tmp_path, 3, 1.0, held_from=4, mixed=1)
    other, _ = ev.chunk_files(tmp_path, 3, 1.0, held_from=4, mixed=2)
    assert sorted(mixed) == fit and mixed != fit and mixed == again and mixed != other
    assert held2 == held


def _played(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    choose: Callable[..., list[int]] | None = None,
) -> tuple[dict, Path]:
    """A chunk file as the generator writes it: three hands played with a uniform draw over
    the legal moves in place of the network (or with `choose`), a branch at three decisions
    in ten."""
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    gen = _load("evmove_gen")

    def uniform(net: Any, device: Any, states: list, legal: list, u: np.ndarray) -> list[int]:
        return [a[min(int(x * len(a)), len(a) - 1)] for a, x in zip(legal, u, strict=True)]

    monkeypatch.setattr(gen, "choose", choose or uniform)
    hands, branches = gen.play_round([40000001, 40000002, 40000003], None, None, (0.3,) * 3, False)
    arrays = gen.chunk_arrays(hands, branches)
    path = tmp_path / "chunk-00000.npz"
    np.savez_compressed(path, **arrays)
    return arrays, path


def _fake_rows(states: list) -> np.ndarray:
    """In place of the network's encoder: the seat to act, its legal moves, and a 1 at a
    mark input."""
    x = np.zeros((len(states), ev.INPUTS), dtype=np.float32)
    for i, s in enumerate(states):
        x[i, 0] = s.current_player() + 1
        x[i, 1] = len(s.legal_actions())
        x[i, ev.MARK_INPUTS[i % len(ev.MARK_INPUTS)]] = 1.0
    return x


def test_a_chunks_rows_are_its_hands_and_branches_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, path = _played(tmp_path, monkeypatch)
    c = ev.chunk_rows(str(path), batch=64, encode=_fake_rows)
    n = len(c["move"])
    hand = c["kind"] == 0
    choice = a["a_legal"] > 1
    of_hand = np.repeat(np.arange(len(a["seed"])), np.diff(a["a_ptr"]))[choice]
    # A hand's rows: its decisions in order, each with its mover's final points.
    assert hand.sum() == choice.sum()
    assert np.array_equal(c["move"][hand], a["a_code"][choice])
    assert np.array_equal(c["seat"][hand], a["a_seat"][choice])
    assert np.array_equal(c["disc"][hand], a["a_disc"][choice])
    assert np.array_equal(c["phase"][hand], a["a_phase"][choice])
    assert np.array_equal(c["g"][hand], a["deltas"][of_hand, a["a_seat"][choice]])
    # The input rows: what the encoder gave for the player to act, less the mark inputs.
    x = ev.Group([c], CPU).dense(torch.arange(n)).numpy()
    assert np.array_equal(x[:, 0], c["seat"] + 1)
    assert np.array_equal(x[hand, 1], a["a_legal"][choice])
    assert (x[:, 1] > 1).all()
    assert x[:, ev.MARK_INPUTS].sum() == 0
    assert np.count_nonzero(x) == 2 * n
    # A line's rows follow each other for one seat and carry the same result.
    linked = np.flatnonzero(c["nxt"] >= 0)
    nxt = c["nxt"][linked]
    assert (nxt > linked).all()
    for key in ("seat", "g", "kind"):
        assert np.array_equal(c[key][linked], c[key][nxt])
    assert np.array_equal(c["depth"][linked], c["depth"][nxt] + 1)
    assert (c["depth"][c["nxt"] < 0] == 0).all()
    assert len(np.unique(nxt)) == len(nxt)
    ends = (c["nxt"] < 0) & hand
    assert ends.sum() == len({(h, s) for h, s in zip(of_hand, a["a_seat"][choice], strict=True)})
    # A branch: the other move at its hand's row, the branch's result for the mover, and
    # the mover's later decisions in the branch as rows of their own.
    e_row = c["e_row"]
    assert len(e_row) == len(a["b_move"]) > 20
    assert (c["kind"][e_row] == 0).all()
    assert (c["e_move"] != c["move"][e_row]).all()
    mine = sorted(zip(c["move"][e_row], c["e_move"], c["e_g"], c["seat"][e_row], strict=True))
    at = np.arange(len(a["b_move"]))
    theirs = zip(a["b_main"], a["b_move"], a["b_deltas"][at, a["b_seat"]], a["b_seat"], strict=True)
    assert mine == sorted(theirs)
    first = c["e_nxt"]
    has = first >= 0
    assert has.any() and (~has).any()
    assert (c["kind"][first[has]] == 1).all()
    assert np.array_equal(c["seat"][first[has]], c["seat"][e_row[has]])
    assert np.array_equal(c["g"][first[has]], c["e_g"][has])
    assert (~hand).sum() == (c["depth"][first[has]] + 1).sum()


def test_a_chunk_that_does_not_replay_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, path = _played(tmp_path, monkeypatch)
    for key in ("deltas", "b_deltas"):
        bad = {k: v.copy() for k, v in a.items()}
        bad[key][0, 0] += 1
        other = tmp_path / f"bad-{key}.npz"
        np.savez_compressed(other, **bad)
        with pytest.raises(ValueError, match="does not replay"):
            ev.chunk_rows(str(other), encode=_fake_rows)


# ----- the whole fit: restarts, the seed, another fit's state -------------------------------


def _toy(
    seed: int, n: int = 60, layout: bool = False, legal: bool = False, deal: bool = False
) -> dict:
    """A chunk of `n` rows in five lines (a line's rows follow each other and end with one
    result) and twelve branch samples. With `layout` every row ends with other seats' hands;
    with `legal` it carries legal moves, its own move among them; with `deal` it ends with a
    deal-in table of two discards and the seats' distances from ready."""
    rng = np.random.default_rng(seed)
    width = ev.INPUTS + (ev.OPP if layout else 0) + (ev.DEAL if deal else 0)
    x = np.zeros((n, width), dtype=np.float32)
    for row in x:
        row[rng.choice(ev.INPUTS, 30, replace=False)] = 1.0
        if layout:
            row[ev.INPUTS + rng.choice(ev.OPP, 12, replace=False)] = 0.25 * rng.integers(1, 5, 12)
        if deal:
            row[WIDE + rng.choice(34, 2, replace=False)] = -0.5
            row[WIDE + 34 :] = rng.integers(0, 8, 6) / 8
    last: dict[int, int] = {}
    nxt = [-1] * n
    g = [0.0] * n
    for i in range(n):
        line = int(rng.integers(5))
        g[i] = float(line * 7 - 12)
        if line in last:
            nxt[last[line]] = i
        last[line] = i
    c = _chunk(
        x,
        rng.integers(0, 134, n).tolist(),
        g,
        nxt,
        disc=rng.integers(0, 80, n),
        e_row=rng.integers(0, n // 2, 12),
        e_move=rng.integers(0, 134, 12),
        e_g=rng.normal(0, 20, 12),
        e_nxt=np.full(12, -1),
    )
    if legal:
        c["legal"] = _bits(_some_legal(rng, c["move"]))
    return c


def _some_legal(rng: np.random.Generator, move: np.ndarray) -> np.ndarray:
    """Legal moves for rows that played `move`: about one code in twelve, and the move."""
    codes = rng.random((len(move), 134)) < 0.08
    codes[np.arange(len(move)), move] = True
    return codes


def _bits(codes: np.ndarray) -> np.ndarray:
    """Rows of legal moves as `chunk_rows` stores them."""
    return np.packbits(np.pad(codes, ((0, 0), (0, 2))), axis=1, bitorder="little")


#: What the last `fit` fixture's `train` asked of `chunk_rows` beyond the path: (keep, salt),
#: the kinds of rows: (with the hands, with the legal moves), and whether with the table
#: of the discards another seat wins on.
asked: list[tuple[Any, ...]] = []
kinds: list[tuple[bool, bool]] = []
tabled: list[bool] = []


class _Pool:
    """In place of the worker processes: a chunk's rows are made at once, in this process."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __enter__(self) -> "_Pool":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def submit(self, fn: Callable[..., dict], path: str, *more: Any) -> Future:
        done: Future = Future()
        done.set_result(fn(path, *more))
        return done

    def map(self, fn: Callable[[str], dict], paths: list[str]) -> list[dict]:
        return [fn(p) for p in paths]


@pytest.fixture
def fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Callable[..., Any], list[str]]:
    """`train` on a folder of eleven chunk files, with toy rows for each, a tiny network in
    place of the benchmark network's trunk and no worker processes: a maker of `train`'s
    arguments (a state is saved after every group) and the names of the chunks made into
    rows, in order."""
    (tmp_path / "data").mkdir()
    for k in range(11):
        (tmp_path / "data" / f"chunk-{k:05d}.npz").write_bytes(b"")
    made: list[str] = []
    asked.clear()
    kinds.clear()
    tabled.clear()

    def rows(
        path: str, *more: Any, layout: bool = False, legal: bool = False, deal: bool = False
    ) -> dict:
        made.append(Path(path).name)
        asked.append(more[2:])
        kinds.append((layout, legal))
        tabled.append(deal)
        return _toy(int(Path(path).stem[-5:]) + 10, layout=layout, legal=legal, deal=deal)

    def fresh(
        ckpt: Path, hidden: int = 256, layout: bool = False, deal: bool = False, more: int = 0
    ) -> Any:
        model = ev.EvNet(TINY, 16, layout, deal)
        if more:
            model.deepen(more)
        return model

    monkeypatch.setattr(ev, "chunk_rows", rows)
    monkeypatch.setattr(ev, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(ev.EvNet, "fresh", staticmethod(fresh))

    def args(tag: str, **more: Any) -> argparse.Namespace:
        base: dict[str, Any] = {
            "data": tmp_path,
            "out": tmp_path / "fit",
            "tag": tag,
            "threads": 1,
            "workers": 0,
            "device": "cpu",
            "hold": 2,
            "held_from": -1,
            "mixed": False,
            "part": 1.0,
            "keep": 1.0,
            "pool": 3,
            "ahead": 1,
            "epochs": 2,
            "lambdas": "1,0.8",
            "trunk": "tuned",
            "hidden": 16,
            "rate": 1e-4,
            "head_rate": 1e-3,
            "decay": 1e-5,
            "batch": 32,
            "clip": 5.0,
            "ema": 0.01,
            "branch_weight": 2.0,
            "pair_weight": 1.0,
            "seed": 1,
            "half": False,
            "save_minutes": 0.0,
            "groups": 0,
            "layout": False,
            "start": None,
            "teacher": None,
            "deal": False,
            "more_blocks": 0,
        }
        return argparse.Namespace(**{**base, **more})

    return args, made


def _weights(args: argparse.Namespace) -> dict[str, torch.Tensor]:
    path = args.out / f"ev-{args.tag}-e{args.epochs}.pt"
    return torch.load(path, map_location="cpu", weights_only=True)["state"]


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a)


def _log(args: argparse.Namespace) -> list[dict]:
    text = (args.out / f"train-{args.tag}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _groups(args: argparse.Namespace) -> list[tuple[int, int, float]]:
    return [(r["epoch"], r["group"], r["lambda"]) for r in _log(args) if "group" in r]


def _tables(args: argparse.Namespace) -> list[int]:
    return [r["epoch"] for r in _log(args) if "held_out" in r]


def _stop_at(monkeypatch: pytest.MonkeyPatch, name: str, call: int) -> Callable[[], None]:
    """Makes `evmove.<name>` raise at its call number `call`, as a stopped job would end
    there; returns what puts the function back."""
    real = getattr(ev, name)
    calls = [0]

    def stopping(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == call:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(ev, name, stopping)
    return lambda: monkeypatch.setattr(ev, name, real)


def test_a_fit_uses_every_chunk_once_an_epoch_and_follows_its_seed(
    fit: tuple[Callable[..., Any], list[str]],
) -> None:
    args, made = fit
    a = args("a")
    ev.train(a)
    # Nine chunks are fitted in each of the two epochs; the last two are only read, once
    # after each epoch.
    assert Counter(made) == {f"chunk-{k:05d}.npz": 2 for k in range(11)}
    assert _groups(a) == [(e, g, lam) for e, lam in ((1, 1.0), (2, 0.8)) for g in (1, 2, 3)]
    assert _tables(a) == [1, 2]
    first = torch.load(a.out / "ev-a-e1.pt", map_location="cpu", weights_only=True)["state"]
    assert not _same(first, _weights(a))
    # The same seed gives the same fit, weight for weight; another seed another.
    b, c = args("b"), args("c", seed=2)
    ev.train(b)
    ev.train(c)
    assert _same(_weights(a), _weights(b))
    assert not _same(_weights(a), _weights(c))


def test_a_stopped_fit_goes_on_as_if_never_stopped(
    fit: tuple[Callable[..., Any], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    args, made = fit
    whole = args("whole")
    ev.train(whole)
    for call in (2, 5):
        cut = args(f"cut{call}")
        back = _stop_at(monkeypatch, "fit_group", call)
        with pytest.raises(KeyboardInterrupt):
            ev.train(cut)
        back()
        assert len(_groups(cut)) == call - 1
        ev.train(cut)
        assert _same(_weights(cut), _weights(whole))
        assert _groups(cut) == _groups(whole) and _tables(cut) == [1, 2]
    # A fit that is done is not fitted again.
    before = len(made)
    ev.train(whole)
    assert len(made) == before and _tables(whole) == [1, 2]


def test_a_stop_in_the_held_out_reading_loses_no_table(
    fit: tuple[Callable[..., Any], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    args, _ = fit
    whole = args("whole")
    ev.train(whole)
    for call in (1, 2):
        cut = args(f"held{call}")
        back = _stop_at(monkeypatch, "held_sums", call)
        with pytest.raises(KeyboardInterrupt):
            ev.train(cut)
        back()
        assert _tables(cut) == [1] * (call - 1)
        ev.train(cut)
        # The table of the epoch that had ended is read first; no group is fitted twice.
        assert _tables(cut) == [1, 2] and _groups(cut) == _groups(whole)
        assert _same(_weights(cut), _weights(whole))
        assert _log(cut)[-1] == _log(whole)[-1]


def test_a_state_of_another_fit_is_refused(
    fit: tuple[Callable[..., Any], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    args, _ = fit
    # A trial of two groups leaves its state: the whole fit does not go on from it.
    ev.train(args("t", groups=2))
    with pytest.raises(SystemExit, match="another fit.*groups"):
        ev.train(args("t"))
    ev.train(args("t", groups=2))
    # Other targets.
    ev.train(args("u", lambdas="1", epochs=1))
    with pytest.raises(SystemExit, match="another fit.*epochs, lambdas"):
        ev.train(args("u"))
    # Chunks added since the fit began: other chunks would be fitted and held out.
    cut = args("v")
    back = _stop_at(monkeypatch, "fit_group", 3)
    with pytest.raises(KeyboardInterrupt):
        ev.train(cut)
    back()
    (cut.data / "data" / "chunk-00011.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match="another fit.*fit, held"):
        ev.train(cut)
    # A state saved without its plan (an older program's) is refused too.
    path = cut.out / "ev-v.state.pt"
    saved = torch.load(path, weights_only=False)
    del saved["plan"]
    torch.save(saved, path)
    (cut.data / "data" / "chunk-00011.npz").unlink()
    with pytest.raises(SystemExit, match="another fit"):
        ev.train(cut)


def test_a_fit_in_16_bits_goes_on_after_a_stop_and_is_another_fit(
    fit: tuple[Callable[..., Any], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    args, _ = fit
    whole = args("whole", half=True)
    ev.train(whole)
    assert _tables(whole) == [1, 2]
    cut = args("cut", half=True)
    back = _stop_at(monkeypatch, "fit_group", 4)
    with pytest.raises(KeyboardInterrupt):
        ev.train(cut)
    back()
    ev.train(cut)
    assert _same(_weights(cut), _weights(whole)) and _groups(cut) == _groups(whole)
    # Its figures are not a plain fit's, and neither goes on from the other's state.
    plain = args("p")
    back = _stop_at(monkeypatch, "fit_group", 3)
    with pytest.raises(KeyboardInterrupt):
        ev.train(plain)
    back()
    with pytest.raises(SystemExit, match="another fit.*half"):
        ev.train(args("p", half=True))
    with pytest.raises(SystemExit, match="another fit.*half"):
        ev.train(args("cut"))
    # A state saved before `--half`, `--keep`, `--layout`, `--start`, `--teacher` and
    # `--deal` existed is a plain fit's.
    path = plain.out / "ev-p.state.pt"
    saved = torch.load(path, weights_only=False)
    del saved["scaler"]
    for key in ("half", "keep", "layout", "start", "teacher", "deal"):
        del saved["plan"][key]
    torch.save(saved, path)
    ev.train(plain)
    assert _tables(plain) == [1, 2]
    assert not _same(_weights(plain), _weights(whole))


def test_a_fit_holds_out_the_chunks_it_is_told_and_mixes_the_others(
    fit: tuple[Callable[..., Any], list[str]],
) -> None:
    args, made = fit
    a = args("m", held_from=3, mixed=True, epochs=1, lambdas="1")
    ev.train(a)
    # Chunks 3 and 4 are only read (once, after the epoch); the nine others are fitted once,
    # in an order that is not the files'.
    assert Counter(made) == {f"chunk-{k:05d}.npz": 1 for k in range(11)}
    assert sorted(made[-2:]) == ["chunk-00003.npz", "chunk-00004.npz"]
    assert made[:9] != sorted(made[:9]) and _tables(a) == [1]
    # The same command goes on from its state; without `--mixed` it is another fit.
    ev.train(a)
    with pytest.raises(SystemExit, match="another fit.*fit"):
        ev.train(args("m", held_from=3, epochs=1, lambdas="1"))


def test_a_share_of_a_hands_rows_can_be_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, path = _played(tmp_path, monkeypatch)
    whole = ev.chunk_rows(str(path), batch=64, encode=_fake_rows)
    part = ev.chunk_rows(str(path), batch=64, encode=_fake_rows, share=0.4, salt=1)
    hand_w, hand_p = whole["kind"] == 0, part["kind"] == 0
    # Every branch and every row a branch leaves is still there; of the other rows a share.
    assert len(part["e_row"]) == len(whole["e_row"]) and (~hand_p).sum() == (~hand_w).sum()
    assert np.array_equal(part["e_g"], whole["e_g"])
    free = hand_w.sum() - len(np.unique(whole["e_row"]))
    kept = hand_p.sum() - len(np.unique(part["e_row"]))
    assert 0.2 * free < kept < 0.6 * free

    # The rows made are rows of the whole, in order (a row is known by its place in its line:
    # seat, result, kind, discards, phase and move).
    def keys(c: dict) -> list[tuple]:
        cols = [c[k].tolist() for k in ("kind", "seat", "g", "disc", "phase", "move")]
        return list(zip(*cols, strict=True))

    it = iter(keys(whole))
    assert all(any(k == w for w in it) for k in keys(part))
    # A line's rows still follow each other for one seat with one result.
    linked = np.flatnonzero(part["nxt"] >= 0)
    nxt = part["nxt"][linked]
    assert (nxt > linked).all() and len(np.unique(nxt)) == len(nxt)
    for key in ("seat", "g", "kind"):
        assert np.array_equal(part[key][linked], part[key][nxt])
    assert np.array_equal(part["depth"][linked], part["depth"][nxt] + 1)
    # The draw follows `salt`; the same call makes the same rows.
    again = ev.chunk_rows(str(path), batch=64, encode=_fake_rows, share=0.4, salt=1)
    other = ev.chunk_rows(str(path), batch=64, encode=_fake_rows, share=0.4, salt=2)
    assert keys(again) == keys(part) and keys(other) != keys(part)


def test_a_fit_draws_its_share_of_rows_anew_in_every_epoch(
    fit: tuple[Callable[..., Any], list[str]],
) -> None:
    args, _ = fit
    ev.train(args("k", keep=0.5))
    # Nine fitted chunks an epoch with that epoch's draw; the held-out chunks whole.
    fitted = [a for a in asked if a]
    assert [a[0] for a in fitted] == [0.5] * 18
    assert len({a[1] for a in fitted[:9]}) == 1 and len({a[1] for a in fitted}) == 2
    assert asked.count(()) == 4
    # Another share is another fit.
    with pytest.raises(SystemExit, match="another fit.*keep"):
        ev.train(args("k", keep=0.25))


# ----- a model that is told the other seats' hands (`--layout`) ------------------------------

WIDE = ev.INPUTS + ev.OPP


def _hands(rng: np.random.Generator, sizes: list[int]) -> np.ndarray:
    """One layout: for each of the three other seats, the count of each kind in a hand of
    its size."""
    out = np.zeros((3, 34), dtype=np.int64)
    for seat, size in enumerate(sizes):
        for _ in range(size):
            out[seat, rng.choice(np.flatnonzero(out[seat] < 4))] += 1
    return out.reshape(-1)


def _fake_layout_rows(states: list) -> np.ndarray:
    """`_fake_rows` and, as the other seats' hands, one count that follows the state: the
    seat to act names its place, the number of legal moves its size."""
    hands = np.zeros((len(states), ev.OPP), dtype=np.float32)
    for i, s in enumerate(states):
        hands[i, s.current_player()] = 0.25 * (1 + len(s.legal_actions()) % 4)
    return np.concatenate([_fake_rows(states), hands], axis=1)


def test_a_chunks_rows_end_with_the_other_seats_hands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, path = _played(tmp_path, monkeypatch)
    blind = ev.chunk_rows(str(path), batch=64, encode=_fake_rows)
    c = ev.chunk_rows(str(path), batch=64, encode=_fake_layout_rows, layout=True)
    assert int(blind["width"]) == ev.INPUTS and int(c["width"]) == WIDE
    for key in (*ev.ROW_KEYS, *ev.EXTRA_KEYS, "depth"):
        assert np.array_equal(c[key], blind[key])
    every = torch.arange(len(c["move"]))
    x = ev.Group([c], CPU).dense(every).numpy()
    assert x.shape == (len(every), WIDE)
    # The blind part is the blind chunk's (no mark input); the hands follow it whole.
    assert np.array_equal(x[:, : ev.INPUTS], ev.Group([blind], CPU).dense(every).numpy())
    hands = x[:, ev.INPUTS :]
    assert np.array_equal(hands[every, c["seat"]], 0.25 * (1 + x[:, 1] % 4))
    assert np.count_nonzero(hands) == len(every)


def test_a_new_model_with_the_hands_answers_as_one_without_until_its_layers_learn(
    tmp_path: Path,
) -> None:
    torch.manual_seed(3)
    rng = np.random.default_rng(3)
    blind = ev.EvNet(TINY, hidden=16).eval()
    blind.save(tmp_path / "blind.pt")
    full = ev.EvNet(TINY, hidden=16, layout=True).eval()
    full.start_from(tmp_path / "blind.pt")
    x = torch.rand(5, ev.INPUTS)
    hands = torch.from_numpy(np.stack([_hands(rng, [13, 10, 7]) for _ in range(5)]) / 4.0)
    wide = torch.cat([x, hands.float()], 1)
    # Its added layers are zero: the blind model's figures bit for bit, whatever the hands.
    assert len(full.layout_parameters()) == 2 and not blind.layout_parameters()
    assert torch.equal(full(wide), blind(x))
    # Once they are not, the figures follow the hands, and still no mark input.
    for p in full.layout_parameters():
        nn.init.normal_(p, std=0.5)
    out = full(wide)
    assert not torch.equal(out, blind(x))
    other = wide.clone()
    other[:, ev.INPUTS :] = wide[:, ev.INPUTS :].flip(0)
    assert not torch.equal(out, full(other))
    marked = wide.clone()
    marked[:, ev.MARK_INPUTS] += 3.0
    assert torch.equal(out, full(marked))
    # A saved model comes back as it was.
    full.save(tmp_path / "full.pt")
    again = ev.EvNet.load(tmp_path / "full.pt")
    assert again.layout and torch.equal(again(wide), out)
    assert not ev.EvNet.load(tmp_path / "blind.pt").layout
    # Rows of the other width are refused; so is a start from a model with the hands for
    # one without, and a start from another trunk.
    with pytest.raises(ValueError, match="not this model's"):
        full(x)
    with pytest.raises(ValueError, match="not this model's"):
        blind(wide)
    with pytest.raises(SystemExit, match="fitted with --layout"):
        ev.EvNet(TINY, hidden=16).start_from(tmp_path / "full.pt")
    with pytest.raises(SystemExit, match="trunk and head"):
        ev.EvNet({**TINY, "channels": 8}, hidden=16, layout=True).start_from(tmp_path / "blind.pt")


@pytest.mark.parametrize("cell", [4, 34 + 30])
def test_a_model_with_the_hands_learns_what_only_the_hands_tell(cell: int) -> None:
    # `cell`: the next seat's suited kind 4, which only the added convolution reads, or the
    # seat across's honour 30, which only the added honours' layer reads.
    torch.manual_seed(8)
    rng = np.random.default_rng(8)
    n = 48
    # One blind row and one move for every decision: the result follows the hands alone.
    x = np.zeros((n, WIDE), dtype=np.float32)
    free = np.setdiff1d(np.arange(ev.INPUTS), ev.MARK_INPUTS)
    x[:, rng.choice(free, size=30, replace=False)] = 1.0
    holds = np.arange(n) % 2 == 0
    x[holds, ev.INPUTS + cell] = 0.5
    g = np.where(holds, 24.0, -24.0)
    grp = ev.Group([_chunk(x, [7] * n, g.tolist(), [-1] * n)], CPU)
    net = ev.EvNet(TINY, hidden=16, layout=True)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    first = ev.fit_group(net, None, opt, grp, 1.0, batch=16, seed=0)
    for k in range(1, 80):
        last = ev.fit_group(net, None, opt, grp, 1.0, batch=16, seed=k)
    # A model without the hands can do no better than the results' spread, 24 points.
    assert first["loss"] > 0.9 * 24.0**2
    assert last["loss"] < 0.25 * 24.0**2


def test_a_fit_with_the_hands_starts_from_one_without_and_is_another_fit(
    fit: tuple[Callable[..., Any], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    args, _ = fit
    blind = args("a")
    ev.train(blind)
    start = str(blind.out / "ev-a-e2.pt")
    full = args("b", layout=True, start=start)
    ev.train(full)
    assert _tables(full) == [1, 2]
    model = ev.EvNet.load(full.out / "ev-b-e2.pt")
    assert model.layout and all(bool(p.any()) for p in model.layout_parameters())
    # With steps of no size the fit ends where it began: at the blind fit's weights, its
    # added layers zero.
    still = args("c", layout=True, start=start, rate=0.0, head_rate=0.0)
    ev.train(still)
    began, kept = _weights(blind), _weights(still)
    assert all(torch.equal(kept[k], v) for k, v in began.items())
    assert sorted(k for k in kept if k not in began) == ["opp_honour.weight", "opp_stem.weight"]
    assert not any(bool(kept[k].any()) for k in kept if k not in began)
    # A stopped fit goes on from its own state: its start is not read again and may be gone.
    copy = blind.out / "start.pt"
    shutil.copy(start, copy)
    cut = args("e", layout=True, start=str(copy))
    back = _stop_at(monkeypatch, "fit_group", 2)
    with pytest.raises(KeyboardInterrupt):
        ev.train(cut)
    back()
    copy.unlink()
    # Its state as one saved before `--deal` existed: a fit without the table all the same.
    path = cut.out / "ev-e.state.pt"
    saved = torch.load(path, weights_only=False)
    del saved["plan"]["deal"]
    torch.save(saved, path)
    ev.train(cut)
    assert _same(_weights(cut), _weights(full))
    # Neither kind of fit goes on from the other's state, nor a fit from another start.
    with pytest.raises(SystemExit, match="another fit.*layout"):
        ev.train(args("a", layout=True))
    with pytest.raises(SystemExit, match="another fit.*start"):
        ev.train(args("b", layout=True))
    # A frozen trunk would never read the hands.
    with pytest.raises(SystemExit, match="--trunk tuned"):
        ev.train(args("d", layout=True, trunk="frozen"))


# ----- more blocks after the trunk's own ----------------------------------------------------


def test_a_model_with_more_blocks_answers_as_one_without_until_they_learn(
    tmp_path: Path,
) -> None:
    from mahjong.rl.cnn import CnnConfig, SuitCNN

    torch.manual_seed(11)
    SuitCNN(CnnConfig(**TINY)).save(tmp_path / "trunk.pt")
    torch.manual_seed(12)
    plain = ev.EvNet.fresh(tmp_path / "trunk.pt", hidden=16).eval()
    torch.manual_seed(12)
    deep = ev.EvNet.fresh(tmp_path / "trunk.pt", hidden=16, more=2).eval()
    x = torch.rand(5, ev.INPUTS)
    # Two blocks after the trunk's one, their last layer zero, and the plain model's head:
    # its figures bit for bit.
    assert (len(plain.body.blocks), len(deep.body.blocks)) == (1, 3)
    assert (plain.more, deep.more, deep.body.cfg.blocks) == (0, 2, 3)
    assert _same(plain.head.state_dict(), deep.head.state_dict())
    assert torch.equal(deep(x), plain(x))
    # The trunk's own layers and the added blocks are apart: each has its step size.
    own, added = deep.trunk_parameters(), deep.more_parameters()
    assert len(own) == len(plain.trunk_parameters()) and not plain.more_parameters()
    assert len(added) == 2 * len(list(deep.body.blocks[0].parameters()))
    assert not {id(p) for p in own} & {id(p) for p in added}
    # Once their last layer is not zero, the figures are another model's.
    for blk in deep.body.blocks[1:]:
        nn.init.normal_(blk.conv2.weight, std=0.5)
    out = deep(x)
    assert not torch.equal(out, plain(x))
    # A model told the other seats' hands, and one told the table too, pass the blocks
    # in a loop of their own: the same figures bit for bit there.
    for deal in (False, True):
        told = ev.EvNet(TINY, 16, layout=True, deal=deal).eval()
        for p in told.layout_parameters():
            nn.init.normal_(p, std=0.5)
        deeper = ev.EvNet(TINY, 16, layout=True, deal=deal)
        deeper.load_state_dict(told.state_dict())
        deeper.deepen(2)
        wide = torch.rand(5, told.width)
        other = wide.clone()
        other[:, ev.INPUTS :] = wide[:, ev.INPUTS :].flip(0)
        assert not torch.equal(told(wide), told(other))
        assert len(deeper.body.blocks) == 3
        assert torch.equal(deeper.eval()(wide), told(wide))
        for blk in deeper.body.blocks[1:]:
            nn.init.normal_(blk.conv2.weight, std=0.5)
        assert not torch.equal(deeper(wide), told(wide))
    # A saved model holds its whole trunk and comes back as it was.
    deep.save(tmp_path / "deep.pt")
    again = ev.EvNet.load(tmp_path / "deep.pt")
    assert again.config["cfg"] == {**TINY, "blocks": 3}
    assert torch.equal(again(x), out)
    # A model of the trunk's own depth is no start for a deeper one.
    plain.save(tmp_path / "plain.pt")
    with pytest.raises(SystemExit, match="trunk and head"):
        deep.start_from(tmp_path / "plain.pt")


def test_a_fit_with_more_blocks_fits_them_at_the_heads_step_size_and_is_another_fit(
    fit: tuple[Callable[..., Any], list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    args, _ = fit
    deep = args("m", more_blocks=2)
    ev.train(deep)
    assert _tables(deep) == [1, 2]
    model = ev.EvNet.load(deep.out / "ev-m-e2.pt")
    assert len(model.body.blocks) == 3
    assert all(bool(blk.conv2.weight.any()) for blk in model.body.blocks[1:])
    # What a fit of seed 1 begins with: the tiny trunk, a new head, then the two blocks.
    torch.manual_seed(1)
    start = ev.EvNet(TINY, 16)
    start.deepen(2)
    began = start.state_dict()
    own = [k for k in began if k.startswith("body.blocks.0.")]
    added = [k for k in began if k.startswith(("body.blocks.1.", "body.blocks.2."))]
    assert len(own) == 6 and len(added) == 12
    # Every layer of the added blocks is fitted.
    done = _weights(deep)
    assert all(not torch.equal(done[k], began[k]) for k in added)
    # A stopped fit with the blocks goes on as if never stopped.
    halted = args("mh", more_blocks=2)
    back = _stop_at(monkeypatch, "fit_group", 5)
    with pytest.raises(KeyboardInterrupt):
        ev.train(halted)
    back()
    assert len(_groups(halted)) == 4
    ev.train(halted)
    assert _same(_weights(halted), done)
    assert _groups(halted) == _groups(deep) and _tables(halted) == [1, 2]
    # With no step for the trunk only the added blocks and the head move; with no step
    # for the head the added blocks stay as they began and the trunk's own block moves.
    by_head = args("n", more_blocks=2, rate=0.0)
    ev.train(by_head)
    kept = _weights(by_head)
    assert all(torch.equal(kept[k], began[k]) for k in own)
    assert all(not torch.equal(kept[k], began[k]) for k in added)
    by_trunk = args("o", more_blocks=2, head_rate=0.0)
    ev.train(by_trunk)
    kept = _weights(by_trunk)
    assert all(torch.equal(kept[k], began[k]) for k in added)
    assert all(torch.equal(kept[k], began[k]) for k in began if k.startswith("head."))
    assert any(not torch.equal(kept[k], began[k]) for k in own)
    # A stopped fit without the blocks, its state as one saved before `--more-blocks`
    # existed, goes on as the plain fit it is.
    plain, cut = args("a"), args("p")
    ev.train(plain)
    back = _stop_at(monkeypatch, "fit_group", 2)
    with pytest.raises(KeyboardInterrupt):
        ev.train(cut)
    back()
    path = cut.out / "ev-p.state.pt"
    saved = torch.load(path, weights_only=False)
    del saved["plan"]["more_blocks"]
    torch.save(saved, path)
    ev.train(cut)
    assert _same(_weights(cut), _weights(plain))
    # Neither kind of fit goes on from the other's state.
    with pytest.raises(SystemExit, match="another fit.*more_blocks"):
        ev.train(args("m"))
    with pytest.raises(SystemExit, match="another fit.*more_blocks"):
        ev.train(args("a", more_blocks=2))
    # A frozen trunk's blocks would never be fitted.
    with pytest.raises(SystemExit, match="--more-blocks needs --trunk tuned"):
        ev.train(args("q", more_blocks=2, trunk="frozen"))
    # Blocks are never taken away: such a model's file would not load.
    with pytest.raises(SystemExit, match="never taken away"):
        ev.train(args("r", more_blocks=-1))


# ----- a model that does not see the hands, taught by one that does -------------------------


def test_a_chunks_rows_can_carry_their_legal_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, path = _played(tmp_path, monkeypatch)
    plain = ev.chunk_rows(str(path), batch=64, encode=_fake_rows)
    c = ev.chunk_rows(str(path), batch=64, encode=_fake_rows, legal=True)
    # The other keys are as without them.
    assert sorted(c) == sorted([*plain, "legal"])
    assert all(np.array_equal(plain[k], c[k]) for k in plain)
    assert ev.Group([plain], CPU).legal is None
    grp = ev.Group([c, c], CPU)
    n = len(c["move"])
    legal = grp.legal.numpy()
    assert legal.shape == (2 * n, 134) and np.array_equal(legal[:n], legal[n:])
    # The encoder's stand-in wrote the number of legal moves into input 1.
    x = grp.dense(torch.arange(n)).numpy()
    assert np.array_equal(legal[:n].sum(1), x[:, 1])
    # The move played is legal, and so is a branch's other move at its hand's row.
    assert legal[np.arange(n), c["move"]].all()
    assert legal[c["e_row"], c["e_move"]].all()


class ByHands(nn.Module):
    """A stand-in teacher: a fixed figure for every row and code, by the first input of the
    other seats' hands."""

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.layout = True
        self.table = nn.Parameter(table.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.table[x[:, ev.INPUTS].long() - 1]


def test_a_taught_pass_fits_the_teachers_mean_over_the_hands_on_the_legal_moves() -> None:
    rng = np.random.default_rng(3)
    n = 40
    # Rows 2k and 2k + 1 look alike to the mover and differ in the other seats' hands.
    x = np.zeros((n, WIDE), dtype=np.float32)
    x[:, 0] = 1 + np.arange(n) // 2
    x[:, ev.INPUTS] = 1 + np.arange(n)
    legal = np.repeat(_some_legal(rng, np.zeros(n // 2, dtype=np.int64)), 2, axis=0)
    grp = ev.Group([{**_chunk(x, [0] * n, [0.0] * n, [-1] * n), "legal": _bits(legal)}], CPU)
    assert np.array_equal(grp.legal.numpy(), legal)
    told = torch.from_numpy(rng.normal(0, 20, (n, 134))).float()
    teacher, model = ByHands(told), Table(torch.zeros(n // 2, 134))
    mask = torch.from_numpy(legal)
    # A pass with steps of no size: the error of a model that states 0, a row counting once.
    still = torch.optim.SGD(model.parameters(), lr=0.0)
    first = ev.fit_taught(model, teacher, still, grp, batch=16, seed=1)
    want = ((told**2 * mask).sum(1) / mask.sum(1)).mean()
    assert first["rows"] == n and first["loss"] == pytest.approx(float(want), abs=0.01)
    assert first["target_spread"] == pytest.approx(float(told[mask].std(unbiased=False)), abs=0.01)
    # Whole passes as one batch, with a step that brings the pair with the fewest legal
    # moves to its end at once and the others there in a few passes.
    opt = torch.optim.SGD(model.parameters(), lr=n * ev.SCALE**2 / 4 * int(mask.sum(1).min()))
    for k in range(60):
        last = ev.fit_taught(model, teacher, opt, grp, batch=n, seed=2 + k)
    # The model cannot tell a pair's rows apart: it ends at the mean of the teacher's two
    # figures, and what is left is half the pair's gap.
    mean = (told[0::2] + told[1::2]) / 2
    pair = mask[0::2]
    assert torch.allclose(model.table[pair], mean[pair], atol=0.01)
    left = ((((told[0::2] - told[1::2]) / 2) ** 2 * pair).sum(1) / pair.sum(1)).mean()
    assert last["loss"] == pytest.approx(float(left), rel=0.02)
    # Codes that are not legal are never fitted, and the teacher is not.
    assert (model.table[~pair] == 0).all()
    assert torch.equal(teacher.table, told)


def test_the_held_out_table_of_a_taught_fit_states_the_distance_to_the_teacher() -> None:
    rng = np.random.default_rng(4)
    n = 12
    x = np.zeros((n, WIDE), dtype=np.float32)
    x[:, 0] = x[:, ev.INPUTS] = 1 + np.arange(n)
    # Two groups of six rows, two a stage in each; the second row is a branch's.
    disc = np.array([3, 3, 30, 30, 60, 60] * 2)
    kind = np.array([0, 1] + [0] * (n - 2))
    g = np.arange(1.0, n + 1)
    legal = _some_legal(rng, np.zeros(n, dtype=np.int64))
    told = torch.from_numpy(rng.normal(0, 20, (n, 134))).float()
    mine = torch.from_numpy(rng.normal(0, 20, (n, 134))).float()
    model, teacher = Table(mine), ByHands(told)
    groups = []
    for part in (slice(0, 6), slice(6, 12)):
        more = {"disc": disc[part], "kind": kind[part]}
        chunk = _chunk(x[part], [0] * 6, g[part].tolist(), [-1] * 6, **more)
        groups.append(ev.Group([{**chunk, "legal": _bits(legal[part])}], CPU))
    table = ev.held_table([ev.held_sums(model, grp, teacher) for grp in groups])
    mask = torch.from_numpy(legal)
    far = ((mine - told) ** 2 * mask).sum(1) / mask.sum(1)
    for k, name in enumerate(ev.STAGE_NAMES):
        want = float(far[torch.from_numpy(disc // 24 == k)].mean().sqrt())
        assert table[name]["to_teacher"] == pytest.approx(want, abs=0.01)
    # The distance counts the branch's row; the table's `rows` are the hands' rows.
    assert table["early"]["rows"] == 3
    assert "to_teacher" not in ev.held_table([ev.held_sums(model, groups[0])])["early"]


def test_a_taught_fit_follows_its_teacher_and_is_another_fit(
    fit: tuple[Callable[..., Any], list[str]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    args, _ = fit
    torch.manual_seed(7)
    told = ev.EvNet(TINY, 16, layout=True)
    for p in told.layout_parameters():
        nn.init.normal_(p, std=0.3)
    path = tmp_path / "told.pt"
    told.save(path)
    before = path.read_bytes()
    whole = args("s", teacher=str(path))
    ev.train(whole)
    # Its rows carry the real hands and the legal moves. The model fitted does not see the
    # hands, and the teacher's file is as it was.
    assert set(kinds) == {(True, True)}
    assert not ev.EvNet.load(whole.out / "ev-s-e2.pt").layout
    assert path.read_bytes() == before
    log = _log(whole)
    passes = [r for r in log if "group" in r]
    assert len(passes) == 6 and all(r["loss"] > 0 for r in passes)
    assert not any(key in r for r in passes for key in ("gap_loss", "lambda"))
    tables = [r["held_out"] for r in log if "held_out" in r]
    assert len(tables) == 2
    assert all(t[name]["to_teacher"] > 0 for t in tables for name in ev.STAGE_NAMES)
    # A stopped taught fit goes on as if never stopped, in 16 bits too (another fit).
    whole16 = args("h", teacher=str(path), half=True)
    ev.train(whole16)
    assert not _same(_weights(whole16), _weights(whole))
    for tag, full in (("s2", whole), ("h2", whole16)):
        cut = args(tag, teacher=str(path), half=full.half)
        back = _stop_at(monkeypatch, "fit_taught", 3)
        with pytest.raises(KeyboardInterrupt):
            ev.train(cut)
        back()
        ev.train(cut)
        assert _same(_weights(cut), _weights(full))
    # It is another fit than one on the results, and than one of another teacher, which
    # teaches other weights.
    with pytest.raises(SystemExit, match="another fit.*teacher"):
        ev.train(args("s"))
    nn.init.normal_(told.opp_stem.weight, std=0.3)
    told.save(tmp_path / "other.pt")
    with pytest.raises(SystemExit, match="another fit.*teacher"):
        ev.train(args("s", teacher=str(tmp_path / "other.pt")))
    led = args("o", teacher=str(tmp_path / "other.pt"))
    ev.train(led)
    assert not _same(_weights(led), _weights(whole))
    # The same teacher under another name is the same fit: nothing is fitted again.
    shutil.copy(path, tmp_path / "twin.pt")
    ev.train(args("s", teacher=str(tmp_path / "twin.pt")))
    assert _log(whole) == log
    # A teacher sees the hands, and the model it teaches does not.
    with pytest.raises(SystemExit, match="fitted with --layout"):
        ev.train(args("x", teacher=str(whole.out / "ev-s-e2.pt")))
    with pytest.raises(SystemExit, match="not with --layout"):
        ev.train(args("y", layout=True, teacher=str(path)))


class _Seen:
    """In place of a replayed position: its place in the file, its legal moves and the count
    of each kind that its seat to act cannot see."""

    def __init__(self, at: int, legal: list[int], hidden: np.ndarray) -> None:
        self.at, self._legal, self._hidden = at, legal, hidden

    def legal_actions(self) -> list[int]:
        return self._legal

    def current_player(self) -> int:
        return 2

    def observation(self, seat: int) -> dict:
        assert seat == 2
        return {"unseen": bytes(self._hidden.astype(np.uint8))}


def test_a_model_with_the_hands_reads_a_position_once_for_each_stored_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(9)
    rng = np.random.default_rng(9)
    net = ev.EvNet(TINY, hidden=16, layout=True).eval()
    for p in net.layout_parameters():
        nn.init.normal_(p, std=0.5)
    net.save(tmp_path / "ev-b.pt")
    ev.EvNet(TINY, hidden=16).save(tmp_path / "ev-a.pt")
    # Three positions (7, 8, 9): one folder holds four layouts of the first, another two
    # layouts of the last. The seat to act of the middle one cannot see one layout's tiles
    # exactly (`good`); the others' cannot see plenty of every kind.
    sizes = [[13, 10, 13], [7, 13, 4], [13, 13, 13]]
    blind = rng.random((3, ev.INPUTS)).astype(np.float32)
    real = (np.stack([_hands(rng, s) for s in sizes]) / 4.0).astype(np.float32)
    lays = {
        7: [_hands(rng, sizes[0]) for _ in range(4)],
        9: [_hands(rng, sizes[2]) for _ in range(2)],
    }
    good = _hands(rng, sizes[1])
    plenty = np.full(34, 12)
    seen = [
        _Seen(0, [0, 5, 33], plenty),
        _Seen(1, [1, 2], good.reshape(3, 34).sum(0)),
        _Seen(2, [103, 105], plenty),
    ]
    first, second = tmp_path / "lay1", tmp_path / "lay2"

    def store(folder: Path, pid: int, layouts: list[np.ndarray], **more: Any) -> None:
        folder.mkdir(exist_ok=True)
        text = json.dumps({"layouts": ["".join(map(str, v)) for v in layouts], **more})
        (folder / f"pos-{pid:05d}.json").write_text(text, encoding="utf-8")

    store(first, 7, lays[7])
    store(second, 9, lays[9])
    positions = tmp_path / "positions.jsonl"
    lines = [{"id": pid, "discards": 10 * pid} for pid in (7, 8, 9)]
    positions.write_text("".join(json.dumps(p) + "\n" for p in lines), encoding="utf-8")

    def rows(states: list) -> np.ndarray:
        at = [s.at for s in states]
        return np.concatenate([blind[at], real[at]], axis=1)

    monkeypatch.setattr(ev.mr, "replay", lambda lines: iter(seen))
    monkeypatch.setattr(ev, "_layout_rows", rows)
    to = tmp_path / "rows.jsonl"

    def recs() -> list[dict]:
        return [json.loads(s) for s in to.read_text(encoding="utf-8").splitlines()]

    ev.read(tmp_path, "b", positions, to, "cpu", [first, second], block=2)
    whole = recs()
    assert [(r["id"], r["discards"], r["layouts"]) for r in whole] == [(7, 70, 4), (9, 90, 2)]
    assert [m["move"] for m in whole[0]["moves"]] == [0, 5, 33]
    hands = torch.from_numpy(np.stack(lays[7]) / 4.0).float()
    with torch.no_grad():
        q = net(torch.cat([torch.from_numpy(blind[:1]).repeat(4, 1), hands], 1))
    for m in whole[0]["moves"]:
        col = q[:, m["move"]]
        want = [float(col.mean()), float(col[:2].mean()), float(col[2:].mean())]
        assert [m["ev"], m["b0"], m["b1"]] == pytest.approx(want, abs=2e-3)
    # Other layouts, other figures.
    assert all(abs(m["b0"] - m["b1"]) > 0.01 for m in whole[0]["moves"])
    # `count`: the first layouts only.
    ev.read(tmp_path, "b", positions, to, "cpu", [first, second], count=2)
    less = recs()
    assert less[0]["layouts"] == 2 and "b0" not in less[0]["moves"][0]
    assert [m["ev"] for m in less[0]["moves"]] == pytest.approx(
        [m["b0"] for m in whole[0]["moves"]], abs=2e-3
    )
    # Fewer layouts than asked, and layouts that do not make whole runs, are refused.
    with pytest.raises(SystemExit, match="pos-00009.json: 2 layouts, at least 3 needed"):
        ev.read(tmp_path, "b", positions, to, "cpu", [first, second], count=3)
    with pytest.raises(SystemExit, match="position 7: 4 layouts are not whole runs of 3"):
        ev.read(tmp_path, "b", positions, to, "cpu", [first, second], block=3)
    # A layout that the hidden tiles can make is read.
    store(second, 8, [good])
    ev.read(tmp_path, "b", positions, to, "cpu", [first, second])
    assert [r["id"] for r in recs()] == [7, 8, 9]
    # One whose hands are not of the seats' sizes is refused (another order of the seats,
    # or another position's file), and so is one that needs more of a kind than is hidden.
    store(second, 8, [lays[7][0]])
    with pytest.raises(SystemExit, match="position 8.*size"):
        ev.read(tmp_path, "b", positions, to, "cpu", [first, second])
    # The next seat gives up a tile of a kind it holds for one of a kind it has none of.
    bad = good.copy()
    bad[np.flatnonzero(good[:34])[0]] -= 1
    bad[np.flatnonzero(good[:34] == 0)[0]] += 1
    store(second, 8, [bad])
    with pytest.raises(SystemExit, match="position 8.*more of a kind"):
        ev.read(tmp_path, "b", positions, to, "cpu", [first, second])
    # So are layouts with weights, which a plain mean would drop, and a file with none.
    store(second, 8, [good], logw=[0.0])
    with pytest.raises(SystemExit, match="pos-00008.json.*logw"):
        ev.read(tmp_path, "b", positions, to, "cpu", [first, second])
    store(second, 8, [])
    with pytest.raises(SystemExit, match="pos-00008.json: 0 layouts"):
        ev.read(tmp_path, "b", positions, to, "cpu", [first, second])
    store(second, 8, [good])
    # The folders go with a model that reads the hands, and only with one.
    with pytest.raises(SystemExit, match="--layouts"):
        ev.read(tmp_path, "b", positions, to, "cpu")
    with pytest.raises(SystemExit, match="--layouts"):
        ev.read(tmp_path, "a", positions, to, "cpu", [first])


def test_a_fits_worker_processes_load_no_pytorch() -> None:
    """A worker process runs the starter `evmove_run.py` again as its own main and then loads
    the rows' module by name. Neither loads PyTorch (0.9 GB of the PC's memory a process on
    Windows), and the trainer hands its workers that module's own functions."""
    folder = ROOT / "experiments"
    code = (
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(folder)!r})\n"
        f"runpy.run_path({str(folder / 'evmove_run.py')!r}, run_name='__mp_main__')\n"
        "import evmove_rows\n"
        # What a worker loads when it makes its first rows.
        "from mahjong import drawluck\n"
        "from mahjong._core import net_inputs\n"
        "print(sorted(m for m in ('torch', 'evmove') if m in sys.modules))\n"
    )
    # The package as this test run finds it.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.strip() == "[]"
    for f in (ev.chunk_rows, ev._worker_init):
        assert f.__module__ == "evmove_rows"
        assert pickle.loads(pickle.dumps(partial(f))).func is f


def test_the_starter_runs_the_trainer() -> None:
    out = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "evmove_run.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "{check,train,read}" in out.stdout


def _towards_ready(net: Any, device: Any, states: list, legal: list, u: np.ndarray) -> list[int]:
    """In place of the network: a seat throws the discard that leaves it nearest to ready and
    claims nothing. The generator itself declares every win, so such hands end as real ones
    do: often with a discard another seat wins on."""
    from mahjong import _core

    out = []
    for s, moves in zip(states, legal, strict=True):
        if s.phase() == "turn" and any(m < 34 for m in moves):
            near = min(_core.discard_table(s), key=lambda r: r["shanten"])["tile"]
            out.append(near if near in moves else min(moves))
        else:
            out.append(103 if 103 in moves else moves[0])
    return out


def _a_discard_another_seat_wins_on() -> tuple[Any, int]:
    """A turn of a hand played towards ready hands (every seat throws its nearest discard and
    claims nothing) at which the table names a discard, and that discard."""
    from mahjong import _core
    from mahjong._core import HkState

    s = HkState(50000001)
    while not s.is_terminal():
        moves = s.legal_actions()
        if s.phase() == "turn" and any(m < 34 for m in moves):
            table = ev._deal_row(s)[:34]
            if table.any():
                return s, int(np.flatnonzero(table)[0])
            near = min(_core.discard_table(s), key=lambda r: r["shanten"])["tile"]
            s.apply(near if near in moves else min(moves))
        else:
            s.apply(103 if 103 in moves else moves[0])
    raise AssertionError("the hand ended with no discard another seat wins on")


def test_the_deal_in_table_names_the_discards_another_seat_wins_on_and_their_price() -> None:
    from mahjong._core import hand_progress

    s, tile = _a_discard_another_seat_wins_on()
    me = s.current_player()
    row = ev._deal_row(s)
    table, far = row[:34] * ev._rows.DEAL_SCALE, row[34:] * 8
    legal = [m for m in s.legal_actions() if m < 34]
    assert table[tile] < 0 and not table[[t for t in range(34) if t not in legal]].any()
    for t in legal:
        after = s.copy()
        after.apply(t)
        able = []
        while not after.is_terminal() and after.phase() == "claim":
            moves = after.legal_actions()
            if 104 in moves:
                able.append(after.current_player())
            after.apply(104 if 104 in moves else 103)
        # A discard is in the table exactly when a seat may win on it; the entry is what the
        # mover then gets when every such seat declares.
        assert bool(table[t]) == bool(able) and me not in able
        if able:
            assert after.is_terminal() and table[t] == after.result()["deltas"][me]
    # Each other seat's distance from ready, plain and faan-aware, the next seat first.
    seats = [hand_progress(s, (me + j) % 4) for j in (1, 2, 3)]
    want = [seat[k] for seat in seats for k in ("shanten", "faan_shanten")]
    assert far.tolist() == [float(min(v, 8)) for v in want]
    # Off the mover's own turn there is no table.
    s.apply(tile)
    assert s.phase() == "claim" and not ev._deal_row(s)[:34].any()


def test_a_chunks_rows_can_end_with_the_deal_in_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, path = _played(tmp_path, monkeypatch, _towards_ready)
    told = ev.chunk_rows(str(path), batch=7, encode=_fake_layout_rows, layout=True)
    seen: list[tuple[int, int, np.ndarray]] = []
    real = ev._rows._deal_row

    def noted(state: Any) -> np.ndarray:
        seen.append((state.current_player() + 1, len(state.legal_actions()), real(state)))
        return seen[-1][2]

    monkeypatch.setattr(ev._rows, "_deal_row", noted)
    c = ev.chunk_rows(str(path), batch=7, encode=_fake_layout_rows, layout=True, deal=True)
    assert int(c["width"]) == WIDE + ev.DEAL
    for key in (*ev.ROW_KEYS, *ev.EXTRA_KEYS, "depth"):
        assert np.array_equal(c[key], told[key])
    every = torch.arange(len(c["move"]))
    x = ev.Group([c], CPU).dense(every).numpy()
    assert np.array_equal(x[:, :WIDE], ev.Group([told], CPU).dense(every).numpy())
    # Every row ends with the table of its own state, whatever the encoder's batches: the
    # seat to act and its number of legal moves are the row's, the figures the table's.
    assert len(seen) == len(x) > 7 * 20
    assert np.array_equal(x[:, 0], [s[0] for s in seen])
    assert np.array_equal(x[:, 1], [s[1] for s in seen])
    assert np.array_equal(x[:, WIDE:], np.stack([s[2] for s in seen]))
    table, far = x[:, WIDE : WIDE + 34], x[:, WIDE + 34 :] * 8
    assert table.any() and not table[c["phase"] != 0].any() and (table <= 0).all()
    assert np.array_equal(far, np.round(far)) and far.min() >= 0 and far.max() <= 8
    with pytest.raises(ValueError, match="with `layout` only"):
        ev.chunk_rows(str(path), batch=64, encode=_fake_rows, deal=True)


def test_a_model_told_the_table_starts_as_one_told_the_hands_and_then_reads_the_table(
    tmp_path: Path,
) -> None:
    torch.manual_seed(4)
    rng = np.random.default_rng(4)
    told = ev.EvNet(TINY, hidden=16, layout=True).eval()
    for p in told.layout_parameters():
        nn.init.normal_(p, std=0.5)
    told.save(tmp_path / "told.pt")
    full = ev.EvNet(TINY, hidden=16, layout=True, deal=True).eval()
    full.start_from(tmp_path / "told.pt")
    x = torch.rand(5, ev.INPUTS)
    hands = torch.from_numpy(np.stack([_hands(rng, [13, 10, 7]) for _ in range(5)]) / 4.0)
    table = torch.zeros(5, ev.DEAL)
    table[torch.arange(5), torch.tensor([0, 9, 20, 27, 33])] = -0.75
    table[:, 34:] = torch.rand(5, 6)
    wide = torch.cat([x, hands.float()], 1)
    rows = torch.cat([wide, table], 1)
    # Its two new layers are zero: the figures of the model it starts from, whatever the table.
    assert len(full.layout_parameters()) == 4
    assert torch.equal(full(rows), told(wide))
    for p in full.layout_parameters()[2:]:
        nn.init.normal_(p, std=0.5)
    out = full(rows)
    assert not torch.equal(out, told(wide))
    # A suited kind's entry, an honour's, and a seat's distance from ready all count.
    for cell in (0, 27, 34):
        other = rows.clone()
        other[:, WIDE + cell] += 0.5
        assert not torch.equal(out, full(other))
    # Each model reads its own part of a row, and no more.
    blind = ev.EvNet(TINY, hidden=16)
    widths = [ev.seen_by(m, rows).shape[1] for m in (blind, told, full)]
    assert widths == [ev.INPUTS, WIDE, WIDE + ev.DEAL]
    full.save(tmp_path / "full.pt")
    again = ev.EvNet.load(tmp_path / "full.pt")
    assert again.deal and again.layout and torch.equal(again(rows), out)
    assert not ev.EvNet.load(tmp_path / "told.pt").deal
    with pytest.raises(ValueError, match="not this model's"):
        full(wide)
    with pytest.raises(ValueError, match="told the hands too"):
        ev.EvNet(TINY, hidden=16, deal=True)
    with pytest.raises(SystemExit, match="fitted with --deal"):
        ev.EvNet(TINY, hidden=16, layout=True).start_from(tmp_path / "full.pt")


def test_a_fit_told_the_table_is_another_fit_and_can_teach(
    fit: tuple[Callable[..., Any], list[str]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    args, _ = fit
    # The table comes after the hands: not without them.
    with pytest.raises(SystemExit, match="--deal goes with --layout"):
        ev.train(args("x", deal=True))
    whole = args("d", layout=True, deal=True)
    ev.train(whole)
    assert set(kinds) == {(True, False)} and tabled and all(tabled)
    saved = ev.EvNet.load(whole.out / "ev-d-e2.pt")
    assert saved.deal and saved.layout
    # A stopped fit goes on as if never stopped; one without the table is another fit.
    cut = args("d2", layout=True, deal=True)
    back = _stop_at(monkeypatch, "fit_group", 3)
    with pytest.raises(KeyboardInterrupt):
        ev.train(cut)
    back()
    ev.train(cut)
    assert _same(_weights(cut), _weights(whole))
    with pytest.raises(SystemExit, match="another fit.*deal"):
        ev.train(args("d", layout=True))
    # It reads practice rows only: no position has a table for a guessed layout.
    with pytest.raises(SystemExit, match="practice rows only"):
        ev.read(whole.out, "d-e2", tmp_path / "none.jsonl", tmp_path / "out.jsonl", "cpu")
    # It may start from a model told the hands alone: with steps of no size the fit ends at
    # that model's weights, its two new layers zero.
    tabled.clear()
    told = args("b", layout=True)
    ev.train(told)
    assert tabled and not any(tabled)
    start = str(told.out / "ev-b-e2.pt")
    still = args("s", layout=True, deal=True, start=start, rate=0.0, head_rate=0.0)
    ev.train(still)
    began, kept = _weights(told), _weights(still)
    assert all(torch.equal(kept[k], v) for k, v in began.items())
    assert sorted(k for k in kept if k not in began) == ["deal_honour.weight", "deal_stem.weight"]
    assert not any(bool(kept[k].any()) for k in kept if k not in began)
    # It can teach a model that sees neither the hands nor the table: the rows the teacher
    # reads carry both.
    kinds.clear()
    tabled.clear()
    taught = args("t", teacher=str(whole.out / "ev-d-e2.pt"))
    ev.train(taught)
    assert set(kinds) == {(True, True)} and tabled and all(tabled)
    blind = ev.EvNet.load(taught.out / "ev-t-e2.pt")
    assert not blind.layout and not blind.deal
    tables = [r["held_out"] for r in _log(taught) if "held_out" in r]
    assert all(t[name]["to_teacher"] > 0 for t in tables for name in ev.STAGE_NAMES)


def test_the_held_out_table_states_the_discards_another_seat_won_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A chunk marks the discard a hand ended on when another seat won on it. Every win is
    # declared in a practice hand, so these are the hands' own discards that the table of the
    # row names, and the table states their result. Of the three hands one ends so; the two
    # others end on a discard nobody wins on. (No hand here ends with a flower win after a
    # discard, which is no such end either.)
    a, path = _played(tmp_path, monkeypatch, _towards_ready)
    c = ev.chunk_rows(str(path), batch=64, encode=_fake_layout_rows, layout=True, deal=True)
    x = ev.Group([c], CPU).dense(torch.arange(len(c["move"]))).numpy()
    won, move = c["won"], c["move"].astype(np.int64)
    thrown = (c["kind"] == 0) & (c["phase"] == 0) & (move < 34)
    named = np.zeros(len(won), dtype=bool)
    named[thrown] = x[thrown, WIDE + move[thrown]] != 0
    assert won.dtype == bool and np.array_equal(won, named)
    ends = [int(a["a_code"][p - 1]) for p in a["a_ptr"][1:]]
    assert won.sum() == sum(e == 104 for e in ends) == 1 and len(ends) == 3
    assert np.array_equal(x[won, WIDE + move[won]] * ev._rows.DEAL_SCALE, c["g"][won])
    assert (c["g"][won] < 0).all() and (c["nxt"][won] < 0).all()
    # The table: their number, mean result and mean figure, by stage.
    n = 6
    x = np.zeros((n, ev.INPUTS), dtype=np.float32)
    x[:, 0] = 1 + np.arange(n)
    disc = [3, 3, 30, 30, 60, 60]
    g = [-40.0, 5.0, -64.0, -32.0, 7.0, -8.0]
    chunk = _chunk(x, [0] * n, g, [-1] * n, disc=disc)
    chunk["won"] = np.array([True, False, True, True, False, False])
    grp = ev.Group([chunk], CPU)
    mine = torch.zeros(n, 134)
    mine[:, 0] = torch.tensor([-30.0, 0.0, -60.0, -20.0, 0.0, 0.0])
    table = ev.held_table([ev.held_sums(Table(mine), grp)])
    assert (table["early"]["won_rows"], table["early"]["won_real"], table["early"]["won_said"]) == (
        1,
        -40.0,
        -30.0,
    )
    assert (table["middle"]["won_rows"], table["middle"]["won_real"]) == (2, -48.0)
    assert table["middle"]["won_said"] == -40.0
    assert table["late"]["won_rows"] == 0 and "won_real" not in table["late"]
    # A chunk without the mark has no such figures.
    del chunk["won"]
    plain = ev.held_table([ev.held_sums(Table(mine), ev.Group([chunk], CPU))])
    assert "won_rows" not in plain["early"]
