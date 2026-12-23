"""`experiments/evmove_export.py`: the EV model's file for the engine (plan 2026-11-16
Task 61). The engine reads what the exporter writes and gives the study code's figures and
picks (`evmove.EvNet`, `evmove_play.ev_pick`) on hands played on `HkState`; an 8-bit file
gives the figures of the model with the rounded weights. A small model with random weights
stands in for the trained one."""

import copy
import importlib.util
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from mahjong._core import EvRule, HkState, agent_action, net_inputs
from mahjong.rl import cnn

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ex = _load("evmove_export")
ev = ex._sibling("evmove")
pl = ex._sibling("evmove_play")


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A small EV model, its file in 32 and in 8 bits, and its trunk as a playing network."""
    d = tmp_path_factory.mktemp("evrule")
    model = ex.tiny_model(1)
    sizes = (ex.export(model, d / "ev.mjnn"), ex.export(model, d / "ev8.mjnn", int8=True))
    cnn.export(model.body, d / "net.mjnn")
    return {"model": model, "dir": d, "sizes": sizes}


@pytest.fixture(scope="module")
def decisions(files: dict[str, Any]) -> tuple[list[HkState], np.ndarray]:
    """Every decision with a choice of two hands that the lab's `value` bot plays, and the
    network's input row of each (the hidden-tile rows the encoder also returns are dropped)."""
    states = []
    for seed in range(2):
        s = HkState(seed)
        while not s.is_terminal():
            if len(s.legal_actions()) > 1:
                states.append(s.copy())
            s.apply(agent_action(s, "value", seed))
    rows, _, (width, _) = net_inputs(str(files["dir"] / "net.mjnn"), states)
    return states, np.frombuffer(rows, dtype=np.float32).reshape(len(states), width).copy()


def _spec(d: Path, ev_file: str, margin: float | None = None) -> str:
    tail = "" if margin is None else f",margin={margin}"
    return f"evrule:path={d / 'net.mjnn'},ev={d / ev_file}{tail}"


def test_the_engine_gives_the_study_s_figures_and_picks(files, decisions) -> None:
    model, d = files["model"], files["dir"]
    states, x = decisions
    assert len(states) > 100
    legal = [s.legal_actions() for s in states]
    with torch.no_grad():
        t = torch.from_numpy(x)
        q = model(t).numpy().astype(np.float64)
    logits = cnn.outputs(model.body, t)[:, : cnn.NUM_ACTIONS].numpy().astype(np.float64)
    first = pl.masked(logits, legal).argmax(1)
    figures = pl.masked(q, legal)
    lead = figures.max(1) - figures[np.arange(len(first)), first]
    # A margin in the middle of the small model's leads, so that both ways of deciding
    # are played; the trained model's rule uses 2 points, the default.
    margin = round(float(np.median(lead[lead > 0])), 3)
    pick = pl.ev_pick(figures, first, margin)
    rule = EvRule(_spec(d, "ev.mjnn", margin))
    assert rule.margin == margin
    assert EvRule(_spec(d, "ev.mjnn")).margin == 2.0
    by_ev = by_net = wins = 0
    for i, s in enumerate(states):
        assert np.abs(np.array(rule.figures(s)) - q[i]).max() < 1e-3
        win = next((a for a in legal[i] if a in pl.WINS), None)
        if win is not None:
            assert rule.choice(s) == win
            wins += 1
            continue
        got_first, got_top, got_lead = rule.read(s)
        assert (got_first, got_top) == (first[i], figures[i].argmax())
        assert abs(got_lead - lead[i]) < 1e-3
        if abs(lead[i] - margin) > 1e-3:
            assert rule.choice(s) == pick[i]
            by_ev += int(pick[i] != first[i])
            by_net += int(pick[i] == first[i] and figures[i].argmax() != first[i])
    assert by_ev > 10 and by_net > 10 and wins > 0, (by_ev, by_net, wins)


def test_an_8_bit_file_gives_the_rounded_model_s_figures(files, decisions) -> None:
    model, d = files["model"], files["dir"]
    states, x = decisions
    full, small = files["sizes"]
    assert small < 0.6 * full
    rule = EvRule(_spec(d, "ev8.mjnn"))
    with torch.no_grad():
        t = torch.from_numpy(x)
        q, q8 = model(t).numpy(), ex.rounded(model)(t).numpy()
    # The rounding moves the figures, and the engine follows it.
    assert 1e-2 < np.abs(q8 - q).max() < 5.0
    for i, s in enumerate(states[::5]):
        assert np.abs(np.array(rule.figures(s)) - q8[5 * i]).max() < 1e-3


def _header(raw: bytes) -> dict[str, Any]:
    """The parts of an MJNN version 3 file before its tensors."""
    at = 8

    def u32() -> int:
        nonlocal at
        at += 4
        return struct.unpack_from("<I", raw, at - 4)[0]

    def name() -> str:
        nonlocal at
        n = u32()
        at += n
        return raw[at - n : at].decode("utf-8")

    def slices() -> list[tuple[str, int, int]]:
        return [(name(), u32(), u32()) for _ in range(u32())]

    out: dict[str, Any] = {"magic": raw[:4], "version": struct.unpack_from("<I", raw, 4)[0]}
    out["inputs"], out["outputs"] = slices(), slices()
    out["arch"] = name()
    out["hp"] = dict((name(), u32()) for _ in range(u32()))
    out["tensors"] = u32()
    return out


def test_the_file_s_header(files) -> None:
    model, d = files["model"], files["dir"]
    h = _header((d / "ev.mjnn").read_bytes())
    assert (h["magic"], h["version"], h["arch"]) == (b"MJNN", 3, "suitcnn-1+moves")
    assert [n for n, _, _ in h["inputs"]] == ["features", "passed", "history"]
    assert sum(length for _, _, length in h["inputs"]) == ev.INPUTS
    assert h["outputs"] == [("ev", 0, 134)]
    assert h["hp"]["move_hidden"] == 9 and h["hp"]["channels"] == 8
    names = [n for n, _ in ex.tensors(model)]
    assert h["tensors"] == len(names)
    assert "moves.keep" in names and not any(n.startswith("oracle") for n in names)
    # The same header in 8 bits: only the tensors' bytes differ.
    assert _header((d / "ev8.mjnn").read_bytes()) == h


def test_each_reader_refuses_the_other_file(files) -> None:
    d = files["dir"]
    state = HkState(3)
    assert agent_action(state, f"net:path={d / 'net.mjnn'}", 0) in state.legal_actions()
    with pytest.raises(ValueError, match="architecture"):
        agent_action(state, f"net:path={d / 'ev.mjnn'}", 0)
    with pytest.raises(ValueError, match="architecture"):
        EvRule(f"evrule:path={d / 'net.mjnn'},ev={d / 'net.mjnn'}")
    with pytest.raises(ValueError, match="evrule"):
        EvRule("value")


def test_a_model_with_another_mask_is_not_exported(files, tmp_path: Path) -> None:
    for at, value in ((0, 0.0), (ev.MARK_INPUTS[0], 1.0)):
        bad = copy.deepcopy(files["model"])
        bad.keep[at] = value
        with pytest.raises(ValueError, match="mask"):
            ex.export(bad, tmp_path / "bad.mjnn")
    assert not (tmp_path / "bad.mjnn").exists()


def test_a_model_that_is_told_the_other_seats_hands_is_not_exported(files, tmp_path: Path) -> None:
    blind = files["model"]
    told = ev.EvNet(blind.config["cfg"], blind.config["hidden"], layout=True)
    with pytest.raises(ValueError, match="other seats' hands"):
        ex.export(told, tmp_path / "told.mjnn")
    assert not (tmp_path / "told.mjnn").exists()


def test_the_engine_names_the_inputs_it_does_not_read(files) -> None:
    d = files["dir"]
    for name in ("ev.mjnn", "ev8.mjnn"):
        assert EvRule(_spec(d, name)).blind_inputs == ev.MARK_INPUTS


def test_files_with_other_parts_are_refused(files, tmp_path: Path, monkeypatch) -> None:
    model, d = files["model"], files["dir"]
    raw = (d / "ev.mjnn").read_bytes()

    spec = f"evrule:path={d / 'net.mjnn'},ev={tmp_path / 'bad.mjnn'}"

    def refused(data: bytes, why: str) -> None:
        (tmp_path / "bad.mjnn").write_bytes(data)
        with pytest.raises(ValueError, match=why):
            EvRule(spec)

    # Another output than the 134 figures.
    good = cnn._slices([("ev", 0, cnn.NUM_ACTIONS)])
    assert raw.count(good) == 1
    refused(raw.replace(good, cnn._slices([("eq", 0, cnn.NUM_ACTIONS)])), "one output slice")
    refused(raw.replace(good, cnn._slices([("ev", 0, cnn.NUM_ACTIONS - 1)])), "one output slice")
    # No width of the head, or another width than the head's tensors have.
    key = cnn._name("move_hidden")
    assert raw.count(key) == 1
    refused(raw.replace(key, cnn._name("move_hiddem")), "move_hidden missing")
    wide = copy.deepcopy(model)
    wide.config = {**wide.config, "hidden": wide.config["hidden"] + 1}
    ex.export(wide, tmp_path / "wide.mjnn")
    refused((tmp_path / "wide.mjnn").read_bytes(), "expected")
    # A tensor the model does not read, the training-only critic's too.
    for extra in ("moves.extra", "oracle.extra"):
        with monkeypatch.context() as m:
            m.setattr(
                ex, "tensors", lambda mod, old=ex.tensors, n=extra: [*old(mod), (n, torch.zeros(3))]
            )
            ex.export(model, tmp_path / "extra.mjnn")
        refused((tmp_path / "extra.mjnn").read_bytes(), f"unexpected tensor {extra}")
    # The untouched bytes still load.
    (tmp_path / "bad.mjnn").write_bytes(raw)
    assert EvRule(spec).margin == 2.0
