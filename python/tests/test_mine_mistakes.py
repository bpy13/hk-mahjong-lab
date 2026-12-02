"""Task 42a (docs/plans/2026-11-16-self-play-network.md): the mistake miner's decision shape,
candidate rules and summary, on a tiny network and a few hands."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from mahjong._core import feature_sizes

ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "mine_mistakes", ROOT / "experiments" / "mine_mistakes.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mine_mistakes"] = mod
    spec.loader.exec_module(mod)
    return mod


mm = _load()


def _tiny_net(path: Path) -> Path:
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


def test_hand_labels_every_decision_and_validates(tmp_path: Path) -> None:
    net = _tiny_net(tmp_path / "tiny.mjnn")
    cfg = {
        "net": str(net),
        "belief": None,
        "reference": {"samples": 4, "rollout": "fast", "depth": None},
        "elo": {"easy": -461},
    }
    hand, decisions = mm.play_hand("easy", "efficiency", None, 0, cfg)
    assert hand["actions"] and len(hand["actions"]) == len(decisions)
    assert sum(hand["points"]) == 0
    assert any(not r["forced"] for r in decisions)
    for r in decisions:
        assert mm.validate_decision(r) == []
        assert r["rung_elo"] == -461 and r["reference"].startswith("netsearch:")
        if not r["forced"]:
            assert r["moves"][0]["loss"] == 0.0
            assert r["moves"][0]["loss"] <= r["moves"][-1]["loss"]
    json.dumps(decisions)  # lines are plain JSON


def test_rung_probabilities_for_a_sampled_rung() -> None:
    analysis = {
        "options": [
            {
                "action": 1,
                "text": "a",
                "prior": 0.7,
                "mean": 1.0,
                "se": 0.1,
                "to_best": 0.0,
                "to_best_se": 0.0,
            },
            {
                "action": 2,
                "text": "b",
                "prior": 0.3,
                "mean": 0.4,
                "se": 0.1,
                "to_best": -0.6,
                "to_best_se": 0.2,
            },
        ]
    }
    moves = mm.moves_of(analysis, 2, 2.0)
    assert [m["action"] for m in moves] == [1, 2]
    assert sum(m["rung_prob"] for m in moves) == pytest.approx(1.0, abs=1e-4)
    assert moves[0]["rung_prob"] > moves[1]["rung_prob"] > 0.3 * 0  # tempered, still ordered
    assert moves[1]["loss"] == 0.6 and moves[1]["loss_se"] == 0.2
    assert all(m["rung_prob"] is None for m in mm.moves_of(analysis, 1, None))


def _decision(played_loss: float, second: float, second_se: float = 0.5) -> dict[str, object]:
    moves = [
        {"action": 1, "loss": 0.0, "loss_se": 0.0, "prior": 0.5},
        {"action": 2, "loss": second, "loss_se": second_se, "prior": 0.3},
        {"action": 3, "loss": played_loss, "loss_se": 0.5, "prior": 0.2},
    ]
    moves.sort(key=lambda m: m["loss"])
    return {
        "game": "g",
        "band": "net",
        "rung_elo": 1400,
        "seat": 0,
        "turn": 3,
        "phase": "turn",
        "position": {},
        "forced": False,
        "flat": False,
        "played": 3,
        "loss": played_loss,
        "loss_se": 0.5,
        "moves": moves,
    }


def test_candidate_rules_at_todays_lines() -> None:
    assert mm.candidate(_decision(5.0, 4.0)) is not None  # lost >= 3, second best >= 3, clear
    assert mm.candidate(_decision(2.0, 4.0)) is None  # the bot lost under the inaccuracy line
    assert mm.candidate(_decision(5.0, 1.0)) is None  # the second best is nearly as good
    assert mm.candidate(_decision(5.0, 4.0, second_se=3.0)) is None  # lead's range covers 0
    flat = _decision(5.0, 4.0)
    flat["flat"] = True
    assert mm.candidate(flat) is None
    forced = _decision(5.0, 4.0)
    forced["forced"] = True
    assert mm.candidate(forced) is None
    assert mm.word(0.1) == "great" and mm.word(2.0) == "inaccuracy" and mm.word(9.0) == "blunder"


def test_summary_and_puzzles(tmp_path: Path) -> None:
    rows = []
    for i in range(3):
        r = _decision(5.0, 4.0)
        r.update(game=f"net-{i}", turn=i, seconds=1.0, repeat={"best": 1, "loss": 5.0})
        r["position"] = {"seat": 0, "hand": [0], "step": i}
        rows.append(r)
    rows.append({"game": "net-0", "forced": True, "band": "net"})
    (tmp_path / "decisions-net.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    s = mm.summarize(tmp_path, ["net"])["net"]
    assert s["decisions"] == 4 and s["forced_share"] == 0.25 and s["flat_share"] == 0.0
    assert s["label_seconds_per_decision"] == 1.0 and s["same_best_share"] == 1.0
    chosen = mm.stage_puzzles(tmp_path, 2, ["net"])
    assert len(chosen) == 2 and (tmp_path / "candidates.json").exists()
