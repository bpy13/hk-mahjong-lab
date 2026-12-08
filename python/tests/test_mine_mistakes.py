"""Task 42a (docs/plans/2026-11-16-self-play-network.md): the mistake miner's decision shape,
candidate rules and summary, on a tiny network and a few hands."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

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


# -- Task 42 ------------------------------------------------------------------------------


def test_reference_from_a_task39_setting_name() -> None:
    ref = mm.parse_setting("k3-n128-fast-full")
    assert ref == {
        "name": "k3-n128-fast-full",
        "candidates": 3,
        "samples": 128,
        "rollout": "fast",
        "depth": None,
    }
    spec = mm.reference_spec("n.mjnn", "b.mjnn", ref)
    assert "samples=128" in spec and "candidates=3" in spec and "leaf=" not in spec
    assert "belief=b.mjnn,weights=1" in spec and spec.endswith("threads=1")
    assert mm.parse_setting("k3-n64-fast-d4")["depth"] == 4
    assert "belief" not in mm.reference_spec("n.mjnn", None, ref)  # the uniform relabel
    with pytest.raises(ValueError):
        mm.parse_setting("n128")


def test_bands_are_every_rung_but_random() -> None:
    bands = mm.resolve_bands("all")
    assert "random" not in bands and bands[0] == "easy" and bands[-1] == "net"
    assert len(bands) == 11
    assert mm.resolve_bands(None) == mm.BANDS and mm.resolve_bands("easy,net") == ["easy", "net"]


def test_hand_has_both_relabels_and_claims(tmp_path: Path) -> None:
    net = _tiny_net(tmp_path / "tiny.mjnn")
    cfg = {
        "net": str(net),
        "belief": str(ROOT / "models" / "belief-order.mjnn"),
        "reference": mm.parse_setting("k3-n4-fast-full"),
        "elo": {"easy": -461},
    }
    if not (ROOT / "models" / "belief-order.mjnn").exists():
        cfg["belief"] = None
    _hand, decisions = mm.play_hand("easy", "efficiency", None, 1, cfg)
    phases = {r["phase"] for r in decisions}
    assert {"turn", "claim"} <= phases
    assert any("repeat" in r for r in decisions) and any("uniform" in r for r in decisions)
    for r in decisions:
        assert mm.validate_decision(r) == []
        assert not ("repeat" in r and "uniform" in r)  # different decisions
        if "uniform" in r:
            assert r["uniform"]["loss"] >= 0


def test_summary_quantiles_report_and_histograms(tmp_path: Path) -> None:
    rows = []
    for i in range(100):
        r = _decision(i / 10, 4.0)
        r.update(game=f"net-{i // 10}", turn=i, seconds=2.0)
        if i % 20 == 0:
            r["repeat"] = {"best": 1, "loss": i / 10}
        if i % 20 == 10:
            r["uniform"] = {"best": 2, "loss": i / 10 + 5}
        rows.append(r)
    (tmp_path / "decisions-net.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    s = mm.summarize(tmp_path, ["net"])["net"]
    assert s["graded"] == 100
    assert s["played_loss_quantiles"] == {"50": 5.0, "75": 7.5, "90": 9.0, "97": 9.7, "99": 9.9}
    assert s["uniform_checked"] == 5 and s["uniform_same_best_share"] == 0.0
    assert s["uniform_same_word_share"] is not None and s["same_word_share"] == 1.0
    cfg = {"elo": {"net": 1400}}
    text = mm.stage_report(tmp_path, ["net"], cfg, tmp_path / "img")
    assert "| net | 1400 | 10 | 100 |" in text and "hist-net" in text
    assert (tmp_path / "img" / "hist-net.svg").read_text().count("<rect") > 10
    assert (tmp_path / "report.md").exists()


def test_run_size_from_the_pilot() -> None:
    pilot = {"a": {"decisions_per_hand": 100.0, "forced_share": 0.0}}
    hours = mm.size_run(3.6, 10, pilot, (200,))
    assert hours["200"] == pytest.approx(3.6 * 100 * 1.1 * 200 * 10 / 3600)


def test_stable_loss_is_signed_and_its_se_exact_where_it_can_be() -> None:
    moves = [
        {"action": 1, "ev": 2.0, "loss": 0.0, "loss_se": 0.0},
        {"action": 2, "ev": 1.5, "loss": 0.5, "loss_se": 0.2},
        {"action": 3, "ev": 0.5, "loss": 1.5, "loss_se": 0.3},
    ]
    assert mm.stable_loss(moves, 2, 2) == (0.0, 0.0, True)
    assert mm.stable_loss(moves, 1, 3) == (1.5, 0.3, True)  # stronger's move = stable best
    assert mm.stable_loss(moves, 3, 1) == (-1.5, 0.3, True)  # played = stable best: below 0
    assert mm.stable_loss(moves, 2, 3) == (1.0, 0.5, False)  # neither: the sum bounds it


def test_stable_relabel_replays_the_hands(tmp_path: Path) -> None:
    """The owner, 2026-12-03: the stronger bot's move is the best move, the stable reference
    gives every EV; the relabel replays hands.jsonl and every line validates."""
    net = _tiny_net(tmp_path / "tiny.mjnn")
    src, out = tmp_path / "strong", tmp_path / "stable"
    src.mkdir()
    cfg: dict[str, Any] = {
        "net": str(net),
        "belief": None,
        "reference": mm.parse_setting("k3-n4-fast-full"),
        "elo": {"easy": -461},
        "bands": ["easy"],
    }
    hand, decisions = mm.play_hand("easy", "efficiency", None, 0, cfg)
    (src / "hands.jsonl").write_text(json.dumps(hand) + "\n", encoding="utf-8")
    (src / "decisions-easy.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in decisions), encoding="utf-8"
    )
    (src / "reference.json").write_text(json.dumps({"reference": "strong"}), encoding="utf-8")
    cfg["stable"] = mm.parse_setting("k3-n4-fast-d2")
    cfg["recheck_every"], cfg["uniform_every"] = 3, 3
    mm.stage_stable(src, out, 1, cfg)
    rows = mm.read_jsonl(out / "decisions-easy.jsonl")
    assert [r["turn"] for r in rows] == [r["turn"] for r in decisions]
    strong = {r["turn"]: r for r in decisions}
    for r in rows:
        assert mm.validate_stable(r) == [], r
        assert r["decider"] == decisions[0]["reference"] and "depth=2" in r["reference"]
        if not r["forced"]:
            assert r["best"] == strong[r["turn"]]["moves"][0]["action"]
            if r["best"] == r["played"]:
                assert r["loss"] == 0.0
    assert any("repeat" in r for r in rows) and any("uniform" in r for r in rows)
    mm.stage_stable(src, out, 1, cfg)  # resumes: nothing new
    assert len(mm.read_jsonl(out / "decisions-easy.jsonl")) == len(rows)
    s = mm.summarize_stable(out, ["easy"])["easy"]
    assert 0 <= s["negative_loss_share"] <= 1 and s["rechecked"] > 0
    text = mm.stage_stable_report(out, ["easy"], cfg, tmp_path / "img")
    assert "Stable best" in text and (tmp_path / "img" / "hist-easy.svg").exists()
