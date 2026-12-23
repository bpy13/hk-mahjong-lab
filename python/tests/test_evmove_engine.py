"""`experiments/evmove_engine.py`: the EV rule's checks in the engine (plan 2026-11-16
Task 61). The parity rows on a small model with random weights, and what the summaries make
of made-up chunks, blocks and timing runs: a verdict only on a run of the plan's size, and
none from the results of another run."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from mahjong._core import EvRule, HkState, net_inputs
from mahjong.rl import cnn

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


en = _load("evmove_engine")
ex = en._sibling("evmove_export")


# ----- parity ------------------------------------------------------------------------------


def _players(model: Any, net_file: Path) -> tuple[Any, Any, Any]:
    """The study's three readers for a small model: input rows (the hidden-tile rows the
    encoder also returns are dropped), the network's logits and the EV model's figures."""

    def rows_of(states: list[HkState]) -> np.ndarray:
        rows, _, (width, _) = net_inputs(str(net_file), states)
        return np.frombuffer(rows, dtype=np.float32).reshape(len(states), width).copy()

    def logits_of(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return cnn.outputs(model.body, torch.from_numpy(x))[:, : cnn.NUM_ACTIONS].numpy()

    def figures_of(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()

    return rows_of, logits_of, figures_of


def test_parity_rows_on_a_small_model(tmp_path: Path) -> None:
    model = ex.tiny_model(2)
    ex.export(model, tmp_path / "ev.mjnn")
    ex.export(model, tmp_path / "ev8.mjnn", int8=True)
    cnn.export(model.body, tmp_path / "net.mjnn")
    margin = 6.0
    spec = f"evrule:path={tmp_path / 'net.mjnn'},ev={tmp_path / 'ev.mjnn'},margin={margin}"
    rule, rule8 = EvRule(spec), EvRule(spec.replace("ev.mjnn", "ev8.mjnn"))
    rows_of, logits_of, figures_of = _players(model, tmp_path / "net.mjnn")
    figures8_of = _players(ex.rounded(model), tmp_path / "net.mjnn")[2]

    got = en.parity_chunk(
        [0, 1, 2], HkState, rows_of, logits_of, figures_of, rule, margin, figures8_of, rule8
    )
    n = len(got["gap"])
    assert n > 150 and set(got) == {*en.COLUMNS, *en.COLUMNS8, "wins", "games"}
    assert all(len(got[c]) == n for c in en.COLUMNS + en.COLUMNS8)
    # The engine reads what the study's code reads, in 32 and in 8 bits.
    assert got["gap_all"].max() < 1e-3 and got["port8"].max() < 1e-3
    assert (got["gap"] <= got["gap_all"]).all()
    assert (got["first_t"] == got["first_e"]).all() and (got["top_t"] == got["top_e"]).all()
    assert np.abs(got["lead_t"] - got["lead_e"]).max() < 1e-3
    away = np.abs(got["lead_t"] - margin) > 1e-3
    assert (got["pick_t"] == got["pick_e"])[away].all()
    # Both ways of deciding are played, and the rounding moves the figures.
    by_ev = got["pick_t"] != got["first_t"]
    assert 10 < by_ev.sum() < n - 10
    assert (got["lead_t"][by_ev] >= margin).all() and (got["lead_t"][~by_ev] < margin).all()
    assert got["max8"].max() > 1e-2 and (got["mean8"] <= got["max8"]).all()
    assert got["wins"][0] == got["wins"][1] and got["games"][0] == 3
    assert set(got["stage"]) <= {0.0, 1.0, 2.0} and got["legal"].min() >= 2

    folder = tmp_path / "parity"
    folder.mkdir()
    np.savez(folder / "chunk_000.npz", **got)
    s = en.parity_summary(folder, margin, decisions=n)
    assert s["decisions"] == n and s["games"] == 3 and s["passes"] is True
    assert s["rule_departs"] == pytest.approx(by_ev.mean())
    assert s["int8"]["port_gap_max"] < 1e-3 and s["int8"]["figure_off_max"] > 1e-2


MARGIN = 2.0


def _chunk(n: int = 40, eight: bool = False) -> dict[str, np.ndarray]:
    """A made-up chunk on which the engine and the study's code agree: the first choice is
    move 5, the EV model's best is move 7 with a lead of 3 points, so move 7 plays."""
    z = {c: np.zeros(n) for c in en.COLUMNS + (en.COLUMNS8 if eight else ())}
    for key, value in (("first", 5.0), ("top", 7.0), ("pick", 7.0), ("lead", 3.0)):
        z[f"{key}_t"], z[f"{key}_e"] = np.full(n, value), np.full(n, value)
    z["gap"], z["gap_all"] = np.full(n, 1e-4), np.full(n, 2e-4)
    z["logit_lead"], z["legal"] = np.full(n, 1.0), np.full(n, 9.0)
    return z | {"wins": np.array([3, 3]), "games": np.array([2])}


def _summary(folder: Path, *chunks: dict[str, np.ndarray], decisions: int = 40) -> dict[str, Any]:
    folder.mkdir()
    for i, z in enumerate(chunks):
        np.savez(folder / f"chunk_{i:03d}.npz", **z)
    return en.parity_summary(folder, MARGIN, decisions=decisions)


def test_parity_passes_only_on_a_complete_run_that_agrees(tmp_path: Path) -> None:
    s = _summary(tmp_path / "a", _chunk(), _chunk())
    assert (s["decisions"], s["games"], s["wins_offered"]) == (80, 4, 6)
    assert s["complete"] and s["passes"] is True and s["decision_differs"] == 0
    assert s["rule_departs"] == 1.0 and "int8" not in s
    # The plan's size by default: a smaller run has no verdict.
    small = en.parity_summary(tmp_path / "a", MARGIN)
    assert small["complete"] is False and small["passes"] is None
    assert en.parity_summary(tmp_path / "none", MARGIN) == {}
    # A file half written by a stopped job is no chunk.
    (tmp_path / "a" / "chunk_002.tmp").write_bytes(b"half a file")
    assert en.parity_summary(tmp_path / "a", MARGIN, decisions=40) == s


def test_parity_fails_on_each_kind_of_difference(tmp_path: Path) -> None:
    def changed(**cells: float) -> dict[str, np.ndarray]:
        z = _chunk()
        for column, value in cells.items():
            z[column][0] = value
        return z

    # A figure 0.02 point off, on a legal move or on any action code.
    s = _summary(tmp_path / "gap", changed(gap=0.02, gap_all=0.02))
    assert s["passes"] is False and s["figure_gap"]["max"] == 0.02
    assert _summary(tmp_path / "gap_all", changed(gap_all=0.02))["passes"] is False
    # Another move played with the lead a point off the margin.
    s = _summary(tmp_path / "pick", changed(pick_e=5.0))
    assert s["passes"] is False and s["decision_differs_other"] == 1
    # The same with the lead within 0.01 point of the margin: counted, and no failure.
    s = _summary(tmp_path / "near", changed(pick_e=5.0, lead_t=2.005, lead_e=1.999))
    assert s["passes"] is True
    assert (s["decision_differs"], s["decision_differs_lead_near_margin"]) == (1, 1)
    assert s["leads_within_0.01_of_margin"] == 1
    # Another first choice that changes the move played fails, near the margin or not ...
    s = _summary(
        tmp_path / "first",
        changed(first_e=6.0, pick_t=5.0, pick_e=6.0, lead_t=2.005, lead_e=2.005, logit_lead=1e-6),
    )
    assert s["passes"] is False and s["decision_differs_first_choice_differs"] == 1
    assert s["first_choice_differs_logit_lead_max"] == 1e-6 and s["decision_differs_exact_tie"] == 0
    # Two moves with exactly the same score: counted apart, and still a failure.
    s = _summary(
        tmp_path / "tie", changed(first_e=6.0, pick_t=5.0, pick_e=6.0, lead_t=0.0, logit_lead=0.0)
    )
    assert s["passes"] is False and s["decision_differs_exact_tie"] == 1
    assert s["decision_differs_tie_of_one_tile_in_two_suits"] == 0
    # ... as when the two are the same tile of two suits (the 6 of the first and second).
    s = _summary(
        tmp_path / "suits",
        changed(first_e=14.0, pick_t=5.0, pick_e=14.0, lead_t=0.0, logit_lead=0.0),
    )
    assert s["passes"] is False and s["decision_differs_tie_of_one_tile_in_two_suits"] == 1
    # ... and one that leaves the move as it was is counted.
    s = _summary(tmp_path / "first_same", changed(first_e=6.0))
    assert s["passes"] is True and s["first_choice_differs"] == 1
    # A win the engine did not declare.
    z = _chunk()
    z["wins"] = np.array([3, 2])
    assert _summary(tmp_path / "win", z)["passes"] is False


def test_parity_chunks_with_and_without_the_8_bit_file_do_not_mix(tmp_path: Path) -> None:
    s = _summary(tmp_path / "eight", _chunk(eight=True))
    assert s["passes"] is True and s["int8"]["decision_differs"] == 40
    with pytest.raises(ValueError, match="8-bit"):
        _summary(tmp_path / "mixed", _chunk(), _chunk(eight=True))


# ----- the match -----------------------------------------------------------------------------

AGENTS = {"rule": "evrule:path=n,ev=e,margin=2.0", "net": "net:path=n", "search": "netsearch:x"}


def _block(folder: Path, name: str, b: int, points: np.ndarray, seed: int = en.MATCH_SEED) -> Path:
    """A block as `budget_match` writes it: `points[w, r]` are agent 0's points on wall `w`
    in the rotation that seats it at `r`; the other seats share the loss."""
    hands = []
    for w, row in enumerate(points):
        for r, v in enumerate(row):
            deltas = [float(-v / 3)] * 4
            deltas[r] = float(v)
            hands.append({"wall": w, "seating": [(s - r) % 4 for s in range(4)], "deltas": deltas})
    raw = AGENTS["net"]
    block = {
        "deals": len(points),
        "seed": seed + b,
        "seconds": 0.1,
        "agents": [AGENTS[name], raw, raw, raw],
        "hands": hands,
    }
    (folder / name).mkdir(parents=True, exist_ok=True)
    path = folder / name / f"block_{b:03d}.json"
    path.write_text(json.dumps(block), encoding="utf-8")
    return path


def _match(folder: Path, rule: np.ndarray, search: np.ndarray) -> None:
    """A match folder: `rule` and `search` are agent 0's points `(blocks, walls, 4)`; the
    all-network lineup scores nothing."""
    folder.mkdir()
    meta = {"seed": en.MATCH_SEED, "walls_a_block": rule.shape[1], "agents": AGENTS}
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    for name, points in (("rule", rule), ("search", search), ("net", np.zeros_like(rule))):
        for b, block in enumerate(points):
            _block(folder, name, b, block)


def test_block_points_reads_one_hand_a_wall_and_seat(tmp_path: Path) -> None:
    points = np.arange(12.0).reshape(3, 4) * 3
    agents = [AGENTS["rule"], AGENTS["net"], AGENTS["net"], AGENTS["net"]]
    path = _block(tmp_path, "rule", 2, points)
    mine, full = en.block_points(path, en.MATCH_SEED + 2, 3, agents)
    assert (mine == points).all() and full.shape == (3, 4, 4)
    assert full[1, 2].tolist() == [-6.0, -6.0, 18.0, -6.0]
    # The block of another seed, size or lineup is refused.
    for seed, walls, who in (
        (en.MATCH_SEED, 3, agents),
        (en.MATCH_SEED + 2, 4, agents),
        (en.MATCH_SEED + 2, 3, [AGENTS["search"], *agents[1:]]),
    ):
        with pytest.raises(ValueError, match="another seed"):
            en.block_points(path, seed, walls, who)
    # So is a block with a hand missing or played twice.
    block = json.loads(path.read_text(encoding="utf-8"))
    for hands in (block["hands"][1:], [*block["hands"][1:], block["hands"][1]]):
        path.write_text(json.dumps(block | {"hands": hands}), encoding="utf-8")
        with pytest.raises(ValueError, match="not one hand"):
            en.block_points(path, en.MATCH_SEED + 2, 3, agents)


def test_match_pairs_by_wall_and_passes_only_on_a_complete_lead(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    search = rng.normal(0.0, 30.0, size=(2, 5, 4)).round()
    lead = rng.normal(2.0, 1.0, size=(2, 5, 4)).round(1)
    _match(tmp_path / "ahead", search + lead, search)
    s = en.match_summary(tmp_path / "ahead", walls=10)
    by_wall = lead.reshape(10, 4).mean(axis=1)
    assert (s["blocks"], s["walls"], s["hands_a_lineup"]) == (2, 10, 40)
    assert s["points_a_hand"]["rule"] == pytest.approx((search + lead).mean())
    assert s["points_a_hand"]["net"] == 0.0
    assert s["rule_hands_as_the_network_s"] == ((search + lead) == 0).mean()
    assert s["rule_less_search"]["mean"] == pytest.approx(by_wall.mean())
    assert s["rule_less_search"]["se"] == pytest.approx(by_wall.std(ddof=1) / np.sqrt(10))
    lo, hi = s["rule_less_search"]["range90"]
    assert by_wall.min() <= lo < by_wall.mean() < hi <= by_wall.max()
    assert s["rule_less_net"]["mean"] == pytest.approx(s["points_a_hand"]["rule"])
    assert s["won"]["search"] == pytest.approx((search > 0).mean())
    assert s["complete"] is True and s["passes"] is True
    # The plan's size by default: a smaller match has no verdict.
    small = en.match_summary(tmp_path / "ahead")
    assert small["complete"] is False and small["passes"] is None
    assert small["rule_less_search"] == s["rule_less_search"]

    # No lead and a lead the other way do not pass.
    _match(tmp_path / "level", search, search)
    s = en.match_summary(tmp_path / "level", walls=10)
    assert s["rule_less_search"]["range90"] == [0.0, 0.0] and s["passes"] is False
    _match(tmp_path / "behind", search - lead, search)
    assert en.match_summary(tmp_path / "behind", walls=10)["passes"] is False
    # A lead on some walls only: the range holds zero.
    part = np.zeros_like(lead)
    part[0, 0] = 8.0
    part[1, 0] = -6.0
    _match(tmp_path / "unclear", search + part, search)
    s = en.match_summary(tmp_path / "unclear", walls=10)
    assert s["rule_less_search"]["mean"] > 0 and s["passes"] is False


def test_match_counts_the_blocks_every_lineup_has_played(tmp_path: Path) -> None:
    points = np.ones((2, 5, 4))
    _match(tmp_path / "m", points, points)
    _block(tmp_path / "m", "rule", 2, points[0])
    assert en.match_summary(tmp_path / "m", walls=10)["blocks"] == 2
    # A block left by a match on other walls is refused.
    _block(tmp_path / "m", "rule", 1, points[0], seed=en.MATCH_SEED + 50)
    with pytest.raises(ValueError, match="another seed"):
        en.match_summary(tmp_path / "m", walls=10)
    assert en.match_summary(tmp_path / "nothing") == {}


def test_bootstrap_range_of_a_mean() -> None:
    assert en.bootstrap(np.full(50, 1.5)) == [1.5, 1.5]
    x = np.random.default_rng(1).normal(0.0, 1.0, size=400)
    lo, hi = en.bootstrap(x)
    half = 1.645 * x.std(ddof=1) / 20
    assert lo == pytest.approx(x.mean() - half, abs=0.01)
    assert hi == pytest.approx(x.mean() + half, abs=0.01)
    assert en.bootstrap(x) == [lo, hi]
    wide = en.bootstrap(x, level=0.99)
    assert wide[0] < lo and wide[1] > hi


# ----- the time of a decision, records, report -------------------------------------------


def test_time_summary_sets_each_agent_beside_the_raw_network_of_its_round(
    tmp_path: Path,
) -> None:
    def run(name: str, r: int, ms: list[float]) -> None:
        rows = [{"ms": m, "legal": 5, "phase": "turn"} for m in ms]
        (tmp_path / f"native-{name}-r{r}.json").write_text(json.dumps(rows), encoding="utf-8")

    run("raw", 0, [2.0, 2.0, 2.0, 2.0, 7.0])
    run("rule", 0, [4.0, 4.0, 4.0, 4.0, 5.0])
    # A busier round: both take three times as long.
    run("raw", 1, [6.0, 6.0, 6.0, 6.0, 21.0])
    run("rule", 1, [12.0, 12.0, 12.0, 12.0, 15.0])
    (tmp_path / "meta.json").write_text("{}", encoding="utf-8")
    s = en.time_summary(tmp_path)
    assert set(s) == {"native-raw", "native-rule"}
    raw, rule = s["native-raw"], s["native-rule"]
    assert (raw["rounds"], raw["median_ms"], raw["mean_ms"]) == (2, 4.0, 6.0)
    assert raw["median_ms_by_round"] == [2.0, 6.0] and raw["mean_ms_by_round"] == [3.0, 9.0]
    assert raw["mean_times_raw_mean"] == 1.0 and raw["median_times_raw_median"] == 1.0
    assert rule["median_times_raw_median"] == 2.0 and rule["p95_times_raw_median"] == 2.5
    assert rule["mean_times_raw_mean"] == pytest.approx(4.2 / 3.0)
    # An agent with no raw run beside it has no ratio.
    (tmp_path / "native-raw-r1.json").unlink()
    (tmp_path / "native-raw-r0.json").unlink()
    assert en.time_summary(tmp_path)["native-rule"]["mean_times_raw_mean"] is None


def test_a_folder_keeps_the_record_of_what_made_its_results(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"abc")
    got = en.hashes({"a": tmp_path / "a.bin", "b": None})
    assert got == {"a": hashlib.sha256(b"abc").hexdigest(), "b": None}
    meta = {"seed": 1, "sizes": (2, 3), "sha256": got}
    en.stage_meta(tmp_path / "stage", meta)
    assert en.read_meta(tmp_path / "stage") == {"seed": 1, "sizes": [2, 3], "sha256": got}
    # The same run goes on; another run is refused, and so are results with no record.
    en.stage_meta(tmp_path / "stage", meta)
    with pytest.raises(SystemExit, match="another run"):
        en.stage_meta(tmp_path / "stage", meta | {"seed": 2})
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "chunk_000.npz").write_bytes(b"")
    with pytest.raises(SystemExit, match="no meta.json"):
        en.stage_meta(tmp_path / "old", meta)
    assert en.read_meta(tmp_path / "old") is None


def test_report_refuses_stages_that_read_different_files(tmp_path: Path) -> None:
    def stage(name: str, net: str) -> None:
        (tmp_path / name).mkdir(exist_ok=True)
        meta = {"margin": 2.0, "sha256": {"net": net, "ev": "e", "ev8": None}}
        (tmp_path / name / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    args = argparse.Namespace(out=tmp_path, margin=2.0)
    stage("parity", "one")
    stage("match", "two")
    with pytest.raises(SystemExit, match="the same net file"):
        en.report(args)
    assert not (tmp_path / "report.json").exists()
    stage("match", "one")
    en.report(args)
    out = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert out["sha256"]["match"]["net"] == "one"
    assert out["parity"] == {} and out["match"] == {} and out["time"] == {}
