"""The visible-only value head distilled from the oracle average (plan 2026-11-16 Task 40e)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from mahjong import drawluck
from mahjong.rl import distill_value as dv

HAVE_NETS = Path(drawluck.NET).exists() and Path(drawluck.CKPT).exists()
needs_nets = pytest.mark.skipif(not HAVE_NETS, reason="runs/luckless48 networks not here")


def test_log_scale_round_trips() -> None:
    pts = np.array([-300.0, -8.0, -0.5, 0.0, 0.5, 8.0, 300.0])
    assert dv.to_points(dv.to_log(pts)) == pytest.approx(pts)
    assert dv.to_log(np.array([8.0])) == pytest.approx([np.log(2)])


def test_split_by_hand_keeps_hands_whole() -> None:
    meta = np.array([[h, i, 0, 0, 50] for h in range(20) for i in range(7)], dtype=np.int32)
    tr, ho = split = dv.split_by_hand(meta, 0.25, seed=3)
    assert len(tr) + len(ho) == len(meta)
    assert not set(meta[tr, 0]) & set(meta[ho, 0])
    assert len(set(meta[ho, 0])) == 5
    assert all(len(np.unique(meta[s, 1])) == 7 for s in split)


def test_head_is_zero_sum_and_fits_a_known_function(tmp_path: Path) -> None:
    """A head fitted on synthetic trunk outputs recovers a zero-sum target far better than a
    constant; the fit, the old-head baseline and the file outputs come from one call."""
    rng = np.random.default_rng(0)
    n, merge = 6000, 16
    z = rng.normal(size=(n, merge)).astype(np.float32)
    teacher = dv.ValueHead(merge, 32)
    with torch.no_grad():
        y = teacher(torch.from_numpy(z)).numpy() + rng.normal(0, 0.02, size=(n, 4)).astype(
            np.float32
        )
    meta = np.array([[i // 60, i % 60, 0, 0, 50] for i in range(n)], dtype=np.int32)
    data = {"z": z.astype(np.float16), "y": y, "noise": np.full(n, 0.3, np.float32), "meta": meta}
    rec = dv.train(tmp_path, hidden=32, epochs=15, lr=3e-3, batch=256, data=data, ckpt=None)
    assert rec["new"]["mse_log"] < 0.2 * float(np.var(y))
    assert rec["new"]["r_points"] > 0.9
    assert rec["holdout_hands"] == 10 and "old" not in rec
    head = dv.load_head(tmp_path / "head.pt")
    out = head(torch.from_numpy(z[:5]))
    assert out.sum(1).abs().max() < 1e-5  # zero-sum over the four relative seats
    assert (tmp_path / "train.json").exists()


@needs_nets
def test_labels_export_and_rust_agree(tmp_path: Path) -> None:
    """Two hands' positions labelled (k = 2), a tiny head fitted, exported; Rust reads the
    export and returns the torch head's points; the policy is unchanged (the raw network
    plays the same hand with either file); the label noise is reported."""
    from mahjong._core import net_inputs, net_values, play_to_end

    chunk = dv.generate_chunk(range(dv.SEED0, dv.SEED0 + 2), k=2)
    assert chunk["z"].shape[1] == 512 and chunk["y"].shape[1] == 4
    assert len(chunk["z"]) == len(chunk["meta"]) == len(chunk["noise"]) > 100
    assert set(chunk["meta"][:, 0].tolist()) == {dv.SEED0, dv.SEED0 + 1}
    assert np.all(chunk["noise"] >= 0) and np.isfinite(chunk["y"]).all()
    (tmp_path / "data").mkdir()
    np.savez(tmp_path / "data" / "chunk-0000.npz", **chunk)
    dv.train(tmp_path, hidden=8, epochs=1, holdout=0.5)
    path = dv.export_head(tmp_path, name="t.mjnn")
    assert path.stat().st_size < Path(drawluck.NET).stat().st_size

    states = dv.hand_states(3, drawluck.net_spec())[:20]
    seats = [s.current_player() for s in states]
    rust = [net_values(str(path), states)[i][seats[i]] for i in range(len(states))]
    critic = drawluck._critic(drawluck.CKPT)
    xb, _, (inp, _) = net_inputs(drawluck.NET, states)
    x = torch.from_numpy(np.frombuffer(xb, dtype="<f4").reshape(len(states), inp).copy())
    with torch.no_grad():
        z = critic.trunk(x).numpy()
    tor = dv.to_points(dv.predict(dv.load_head(tmp_path / "head.pt"), z)[:, 0])
    assert rust == pytest.approx(tor, abs=1e-3)

    start = states[0]
    assert list(play_to_end(start, drawluck.net_spec(str(path)), 9)) == list(
        play_to_end(start, drawluck.net_spec(), 9)
    )
