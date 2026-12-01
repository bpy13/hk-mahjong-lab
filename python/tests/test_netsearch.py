"""Task 38 (docs/plans/2026-11-16-self-play-network.md): the network search through
``mahjong._core`` scores every option, forced-in moves included."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from mahjong._core import HkState, NetSearcher, agent_action, feature_sizes


def _tiny_net(path: Path) -> Path:
    """A small MJNN v2 network: ``features`` in, ``policy`` and a 4-wide ``value`` out."""
    state_len, _oracle, n_actions = feature_sizes()
    b = bytearray(b"MJNN") + struct.pack("<I", 2)

    def slices(items: list[tuple[str, int, int]]) -> None:
        b.extend(struct.pack("<I", len(items)))
        for name, off, n in items:
            b.extend(struct.pack("<I", len(name)) + name.encode() + struct.pack("<II", off, n))

    slices([("features", 0, state_len)])
    slices([("policy", 0, n_actions), ("value", n_actions, 4)])
    rng = np.random.default_rng(0)
    layers = [(16, state_len), (n_actions + 4, 16)]
    b.extend(struct.pack("<I", len(layers)))
    for out, inp in layers:
        b.extend(struct.pack("<II", out, inp))
        b.extend(rng.normal(0, 0.1, out * inp + out).astype("<f4").tobytes())
    path.write_bytes(bytes(b))
    return path


def _decision(min_legal: int = 4) -> HkState:
    for seed in range(100):
        s = HkState(seed)
        for _ in range(20):
            if s.is_terminal():
                break
            s.apply(agent_action(s, "fast", seed))
        if not s.is_terminal() and len(s.legal_actions()) >= min_legal:
            return s
    raise AssertionError("no decision found")


def test_every_option_scored_and_forced_move(tmp_path: Path) -> None:
    net = _tiny_net(tmp_path / "tiny.mjnn")
    search = NetSearcher(f"netsearch:path={net},candidates=2,samples=12,threads=1,seed=3")
    s = _decision()
    legal = s.legal_actions()
    a = search.analyse(s)
    assert len(a["options"]) == 2 and a["samples"] == 12
    ranked = {o["action"] for o in a["options"]}
    assert a["network"] in ranked
    forced = next(c for c in legal if c not in ranked)
    f = search.analyse(s, forced=[forced])
    fo = next(o for o in f["options"] if o["action"] == forced)
    assert fo["forced"] and fo["n"] == 12 and fo["to_best"] <= 0.0
    every = search.score_all(s)
    assert sorted(o["action"] for o in every["options"]) == sorted(legal)
    same = next(o for o in every["options"] if o["action"] == forced)
    assert same["mean"] == fo["mean"] and same["to_net"] == fo["to_net"]  # root-fixed
    assert every["options"][0]["to_best"] == 0.0
    assert search.analyse(s, seed=3)["options"] == a["options"]
    assert abs(sum(o["prior"] for o in every["options"]) - 1.0) < 1e-9
    assert agent_action(s, f"netsearch:path={net},samples=4,threads=1", 1) in legal


def test_spec_errors() -> None:
    with pytest.raises(ValueError):
        NetSearcher("value")
    with pytest.raises(ValueError):
        NetSearcher("netsearch:samples=4")
