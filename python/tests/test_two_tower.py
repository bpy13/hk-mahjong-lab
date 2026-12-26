"""`experiments/two_tower.py`: the weighing network in two parts and its file for the lab's
Rust code (plan 2026-11-16 Tasks 80 and 83). The Rust reader gives PyTorch's scores on the input
rows of real decisions, whether the other seats' drawn-tile marks are set or zeroed, and each
part reads only its own inputs. Small pairs with random weights stand in for the fitted ones."""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from mahjong._core import HkState, agent_action, net_inputs
from mahjong.rl import cnn

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tt = _load("two_tower")
ss = tt.ss

FEATURES = ("all", "plain", "raw")


@pytest.fixture(scope="module")
def pairs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A small pair for each choice of hand inputs, and its file."""
    d = tmp_path_factory.mktemp("pair")
    out = {}
    for seed, features in enumerate(FEATURES):
        model = tt.tiny(features, seed)
        path = d / f"{features}.mjnn"
        tt.export(model, path)
        out[features] = (model, path)
    cnn.export(out["all"][0].pub, d / "trunk.mjnn")
    out["trunk"] = d / "trunk.mjnn"
    return out


@pytest.fixture(scope="module")
def rows(pairs: dict[str, Any]) -> torch.Tensor:
    """The input row of every decision with a choice in two hands that the lab's `value` bot
    plays (the hidden-tile rows the encoder also returns are dropped)."""
    states = []
    for seed in range(2):
        s = HkState(seed)
        while not s.is_terminal():
            if len(s.legal_actions()) > 1:
                states.append(s.copy())
            s.apply(agent_action(s, "value", seed))
    raw, _, (width, _) = net_inputs(str(pairs["trunk"]), states)
    assert width == ss.INPUT_LEN
    x = np.frombuffer(raw, dtype=np.float32).reshape(len(states), width).copy()
    return torch.from_numpy(x)


def test_the_split_holds_on_random_rows() -> None:
    tt.selftest()


@pytest.mark.parametrize("features", FEATURES)
def test_the_file_gives_pytorchs_scores(
    pairs: dict[str, Any], rows: torch.Tensor, features: str
) -> None:
    model, path = pairs[features]
    assert len(rows) > 100
    # Real rows carry the other seats' marks; the fit's rows have them zeroed.
    assert bool((rows[:, torch.from_numpy(ss.MARKS)] != 0).any())
    res = tt.rust_check(path, model, rows)
    assert res["rows"] == len(rows)
    assert res["spread"] > 0.1, res
    assert res["max_gap"] < 2e-4, res
    assert res["marks_change_nothing"], res


@pytest.mark.parametrize("features", FEATURES)
def test_the_masks_say_what_each_part_reads(pairs: dict[str, Any], features: str) -> None:
    model, _ = pairs[features]
    named = dict(tt.tensors(model))
    assert not any(n.startswith(("pub.", "oracle")) for n in named)
    keep = named["pair.keep"]
    shut = set(np.nonzero(keep.numpy() == 0)[0].tolist())
    hidden = set(tt.hidden_inputs().tolist())
    assert shut == hidden | set(ss.MARKS.tolist())
    assert not hidden & set(ss.MARKS.tolist())
    own = tt.own_inputs(model)
    assert set(own) <= hidden
    assert (len(own) == len(hidden)) == (features == "all")
    reads = named["pair.reads"].numpy()
    assert len(reads) == cnn.PLANES + tt.SCALARS + 1
    assert int(reads.sum()) == len(model.hp) + len(model.hs) + int(model.lock)
    assert bool(reads[-1]) == (features != "raw")


def test_the_hand_changes_the_scores_and_the_marks_do_not(
    pairs: dict[str, Any], rows: torch.Tensor
) -> None:
    model, path = pairs["all"]
    x = rows[:64]
    base = tt.rust_scores(path, x)
    # A tile moved inside the own hand's first plane changes the scores.
    moved = x.clone()
    moved[:, :34] = torch.roll(moved[:, :34], 1, dims=1)
    assert not torch.equal(tt.rust_scores(path, moved), base)
    # Every mark of the other seats set to another value changes nothing.
    marked = x.clone()
    marked[:, torch.from_numpy(ss.MARKS)] = 0.5
    assert torch.equal(tt.rust_scores(path, marked), base)
    with torch.no_grad():
        assert torch.allclose(model(tt.blind(marked)), base, atol=2e-4)
