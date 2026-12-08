"""Task 43b (docs/plans/2026-11-16-self-play-network.md): the mahjong driver
`experiments/grading_lines.py` on hand-made stable decisions (the owner's rule: the stronger bot's
pick is the best move, the stable search prices it, loss never below 0)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "grading_lines", ROOT / "experiments" / "grading_lines.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["grading_lines"] = mod
    spec.loader.exec_module(mod)
    return mod


gl_drv = _load()


def row(band: str, game: int, turn: int, evs: dict[int, float], best: int, played: int, **kw):
    """One relabelled decision as `mine_mistakes.py stable` writes it (the fields used here)."""
    top = max(evs.values())
    moves = [
        {
            "action": a,
            "text": f"discard {a}",
            "ev": ev,
            "se": 0.2,
            "loss": top - ev,
            "loss_se": 0.0 if ev == top else 0.25,
        }
        for a, ev in sorted(evs.items(), key=lambda t: -t[1])
    ]
    r = {
        "game": f"{band}-{game}",
        "deal_id": game,
        "band": band,
        "rung_elo": {"net": 1400, "medium": 957, "easy": -461}[band],
        "seat": turn % 4,
        "turn": turn,
        "forced": False,
        "flat": False,
        "played": played,
        "best": best,
        "moves": moves,
        "loss": round(evs[best] - evs[played], 4),
        "loss_se": 0.0 if best == played else 0.5,
        "stable_loss": top - evs[played],
    }
    r.update(kw)
    return r


def test_rule_loss_floors_and_slim_keeps_both_losses():
    r = row("net", 1, 0, {1: 1.0, 2: 0.6, 3: 0.0}, best=2, played=1)  # played beats the pick
    d = gl_drv.slim(r)
    assert d["loss"] == 0.0 and d["stable_loss"] == 0.0
    r = row("net", 1, 1, {1: 1.0, 2: 0.6, 3: 0.0}, best=2, played=3)
    d = gl_drv.slim(r, keep_evs=True)
    assert d["loss"] == pytest.approx(0.6) and d["stable_loss"] == pytest.approx(1.0)
    assert d["loss_se"] == 0.25 and d["pair_se_bound"] == 0.5
    assert d["random_loss"] == pytest.approx((0 + 0.4 + 1.0) / 3)
    assert d["ev"] == {1: 1.0, 2: 0.6, 3: 0.0}
    r["repeat"] = {"best": 1, "loss": -0.3}
    assert gl_drv.slim(r)["repeat"] == {"loss": 0.0}


def _synthetic(tmp_path: Path) -> Path:
    """Three bands of 40 hands x 10 decisions: `net` loses i/10 points to the pick on decision i
    (so its 10 % line is 0.9), `medium` 2 x that, `easy` 3 x; one cross position a hand."""
    cross = []
    for band, scale in (("net", 1.0), ("medium", 2.0), ("easy", 3.0)):
        with (tmp_path / f"decisions-{band}.jsonl").open("w", encoding="utf-8") as f:
            for g in range(40):
                for i in range(10):
                    loss = scale * i / 10
                    # move 3 keeps the stake in step with the band
                    evs = {1: 2.0, 2: 2.0 - loss, 3: 2.0 - 7 * scale}
                    played = 1 if i == 0 else 2
                    r = row(band, g, i, evs, best=1, played=played)
                    if i == 5:
                        r["repeat"] = {"best": 1, "loss": loss}
                    if i == 9:
                        r["flat"] = True
                    f.write(json.dumps(r) + "\n")
                cross.append(
                    {
                        "band": band,
                        "game": f"{band}-{g}",
                        "turn": 3,
                        "played": 2,
                        "picks": {
                            b: (1 if b in ("net", "net-h24") else 2) for b in gl_drv.APP_BOTS
                        },
                    }
                )
    (tmp_path / "cross.jsonl").write_text(
        "\n".join(json.dumps(c) for c in cross) + "\n", encoding="utf-8"
    )
    return tmp_path


def test_report_lines_are_monotone_and_give_the_quantiles_back(tmp_path: Path, monkeypatch):
    src = _synthetic(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "proposal.json").write_text(
        json.dumps({"task": 43, "status": {"rating": "x", "lines": "y"}, "rating": {"k": 1}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(gl_drv, "BANDS", ["easy", "medium", "net"])
    res = gl_drv.report(src, out)
    L = res["lines"]["rule"]
    # net's graded losses are 40 each of 0, 0.1, ..., 0.8 (0.9 is flat): the top 10 % and the
    # top 3 % both sit on 0.8; medium's losses are 2 x net's
    assert L["raw"][1] == pytest.approx(0.8, abs=1e-9)
    assert L["raw"][2] == pytest.approx(0.8, abs=1e-9)
    assert L["raw"][3] == pytest.approx(1.6, abs=1e-9)
    gl_drv.gl.check_lines(L["lines"], gl_drv.RATIO)
    assert L["lines"] == sorted(L["lines"])
    assert all(x == round(x, 6) for x in L["lines"])
    assert res["trivial"]["by_band"]["net"]["flat_share"] == pytest.approx(0.1)
    # the common pool: net and net-h24 pick the best move, the rest lose
    bots = res["cross"]["bots"]
    assert bots["net"]["rule_mean"] == 0 and bots["net-h24"]["best_share"] == 1.0
    assert bots["easy"]["rule_mean"] == pytest.approx(
        0.3 * 2, abs=1e-9
    )  # turn 3 of an easy hand loses 0.9, of medium 0.6, net 0.3: mean 0.6
    assert bots["easy"]["minus_net"] == pytest.approx(0.6)
    # the stake ratio: easy loses 3 x net per decision on positions 3 x as rich, so the ratios match
    st = res["stake"]["by_band"]
    assert st["easy"]["share_of_stake"] == pytest.approx(st["net"]["share_of_stake"], rel=1e-6)
    assert res["accuracy"]["s"] == pytest.approx(L["lines"][2] / 0.6931, rel=1e-3)
    prop = json.loads((out / "proposal.json").read_text(encoding="utf-8"))
    assert (
        prop["rating"] == {"k": 1} and prop["status"]["rating"] == "x"
    )  # Task 43's keys untouched
    assert list(prop["lines"]) == ["great", "good", "inaccuracy", "mistake"]
    # The owner's option (e) (Task 46d): the lines and accuracy on the loss against the stable best
    stable = res["lines"]["stable"]["lines"]
    assert list(prop["lines"].values()) == stable
    assert prop["lines_best_bot_pick"] == dict(zip(prop["lines"], L["lines"], strict=True))
    assert prop["accuracy_s"] == pytest.approx(stable[2] / 0.6931, rel=1e-3)
    assert "Best" in prop["loss"]["best"]
    assert (out / "lines.md").read_text(encoding="utf-8").startswith("## Trivial decisions")
