"""`experiments/evclose_pick.py`: who should decide, the network's first choice or the move with
the highest EV figure, judged by the answer key's two halves."""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ep = _load("evclose_pick")

WOBBLE = [1.0 if k % 2 == 0 else -1.0 for k in range(8)]
COST = {"choices": 400, "choices_to": [100, 200], "playouts": 16, "planned": 20}


def write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_the_top_figure_decides_and_a_margin_keeps_the_first_choice_on_a_thin_lead() -> None:
    # Move 1 averages 10.5 against the first choice's 10: a lead of 0.5 with a standard error
    # of 1.19 over the four layouts, 0.42 standard errors.
    x = np.array([[10.0, 12.0, 0.0], [10.0, 8.0, 0.0], [10.0, 13.0, 0.0], [10.0, 9.0, 0.0]])
    none = np.zeros(3)
    assert ep.ev_pick(x, none, 0, 0.0) == 1
    assert ep.ev_pick(x, none, 0, 0.4) == 1 and ep.ev_pick(x, none, 0, 0.5) == 0
    # Where the top move is the first choice, the margin changes nothing.
    assert ep.ev_pick(x, none, 1, 3.0) == 1
    # What the planned-discard pass adds counts in the figure and in the lead.
    assert ep.ev_pick(x, np.array([0.0, 4.5, 0.0]), 0, 4.0) == 1
    # A lead that is the same on every layout has no sampling error: it is clear at any z.
    assert ep.ev_pick(x, np.array([0.0, 0.0, 11.0]), 0, 50.0) == 2


def test_a_pick_is_scored_by_the_keys_middle_and_bracketed_by_its_halves() -> None:
    # The halves disagree on the best move: half a says move 1, half b says move 0.
    a, b = np.array([10.0, 16.0, 2.0]), np.array([12.0, 8.0, 2.0])
    col = {name: k for k, name in enumerate(ep.COLS)}
    # The key's middle is 11, 12 and 2: move 1 is its best, one point over the first choice.
    s = ep.score(a, b, 0, [1])
    assert [s[col[c]] for c in ("best", "same", "gain", "plain", "differs", "better")] == [
        1.0,
        0.0,
        1.0,
        0.0,
        1.0,
        1.0,
    ]
    # Half a's best (move 1) scored by half b, and half b's best (move 0) by half a: -3 under.
    assert s[col["cross"]] == -3.0
    s = ep.score(a, b, 0, [0])
    assert s[col["same"]] == 1.0 and s[col["gain"]] == 0.0 and s[col["differs"]] == 0.0
    assert s[col["plain"]] == 1.0 and s[col["cross"]] == -2.0
    s = ep.score(a, b, 0, [2])
    assert s[col["gain"]] == -9.0 and s[col["better"]] == 0.0 and s[col["cross"]] == 7.0
    # Two picks a position (two blocks of layouts) are averaged.
    assert ep.score(a, b, 0, [0, 1])[col["gain"]] == 0.5
    # One half decides, the other scores: half a names move 1, which half b puts 4 under the
    # first choice; half b names the first choice itself.
    assert ep.half_decides(a, b, 0) == -2.0


def test_the_range_of_a_gain_draws_positions_again_within_their_strata() -> None:
    gain = ep.COLS.index("gain")
    sc = np.zeros((2, len(ep.COLS)))
    sc[:, gain] = [0.0, 2.0]
    rng = np.random.default_rng(3)
    # A position that counts for three pulls the mean to it.
    s = ep.summary(sc, np.array([1.0, 3.0]), ["x", "y"], 50, rng)
    assert s["gain"] == 1.5
    # Each position alone in its stratum is drawn every time: no range.
    assert s["range"] == (1.5, 1.5)
    # Both in one stratum: a draw may hold either one twice.
    s = ep.summary(sc, np.ones(2), ["x", "x"], 200, rng)
    assert s["gain"] == 1.0 and s["range"] == (0.0, 2.0)


def test_the_margin_is_the_one_with_the_largest_gain_where_it_is_fitted() -> None:
    thin = np.array([[10.0, 12.0], [10.0, 8.0], [10.0, 13.0], [10.0, 9.0]])  # 0.42 SE ahead
    clear = np.array([[10.0, 12.0], [10.0, 13.0], [10.0, 12.0], [10.0, 13.0]])  # 8.7 SE ahead
    add = np.zeros(2)
    recs = [
        # The key puts the thin lead's move 4 under the first choice, the clear one's 3 over.
        {"x": thin, "add": add, "m0": 0, "a": np.array([5.0, 1.0]), "b": np.array([5.0, 1.0])},
        {"x": clear, "add": add, "m0": 0, "a": np.array([5.0, 8.0]), "b": np.array([5.0, 8.0])},
    ]
    z, curve = ep.fit_z(recs, np.ones(2), 4, 1, (0.0, 1.0, 20.0))
    assert curve == [(0.0, -0.5), (1.0, 1.5), (20.0, 0.0)]
    assert z == 1.0


def test_a_position_counts_as_its_part_of_the_stage_does_in_the_benchmark() -> None:
    bench = {
        "early": {"ids": list(range(10)), "take_all": [1]},
        "late": {"ids": list(range(10, 40)), "take_all": [10, 11, 12, 13, 14, 15]},
    }
    recs = [
        {"stage": "early", "hard": True},
        {"stage": "early", "hard": False},
        {"stage": "late", "hard": True},
        {"stage": "late", "hard": True},
        {"stage": "late", "hard": False},
    ]
    assert ep.weights(recs, bench).tolist() == [1.0, 9.0, 3.0, 3.0, 24.0]
    assert ep.weights(recs, None).tolist() == [1.0] * 5


def test_stored_figures_and_stored_moves_decide_only_where_they_cover_the_position(
    tmp_path: Path,
) -> None:
    rows = tmp_path / "rows.jsonl"
    full = {"id": 4, "best": 7, "moves": [{"move": 3, "full": 1.0}, {"move": 7, "full": 2.5}]}
    part = {"id": 9, "best": None, "moves": [{"move": 3, "full": 1.0}, {"move": 7}]}
    rows.write_text(json.dumps(full) + "\n\n" + json.dumps(part) + "\n", encoding="utf-8")
    figures = ep.stored_figures([ep.figure_rows(str(rows), "full")] * 2)
    moves = ep.stored_moves(ep.move_rows(str(rows), "best"))
    # Position 4: move 7 has the larger figure in both runs, and it is the stored move.
    assert figures({"id": 4, "legal": [3, 7]}) == [1, 1]
    assert moves({"id": 4, "legal": [3, 7]}) == [1]
    # No figure for one legal move, no stored move, or a move that is not legal: no pick.
    assert figures({"id": 9, "legal": [3, 7]}) is None and moves({"id": 9, "legal": [3, 7]}) is None
    assert figures({"id": 5, "legal": [3, 7]}) is None and moves({"id": 4, "legal": [3, 8]}) is None


def test_a_run_from_files_adds_the_planned_discard_gain_before_the_48th_only(
    tmp_path: Path,
) -> None:
    plain = [[20.0 + w, 25.0 - w] for w in WOBBLE]
    net = {"d8": plain, "d12": plain, "d24": plain, "full": plain}
    grid = {
        "moves": [3, 7],
        "depths": [8, 24],
        "sources": {"belief": {"net": net, "cost": {"net": COST}}},
    }
    planned = dict(grid)
    planned["sources"] = {
        "belief": {
            "net": {"d8": plain},
            "plan": {
                "tiles": [7],
                "d8": [[[p[0] + 12.0 + w], [None]] for p, w in zip(plain, WOBBLE, strict=True)],
                "cost": COST,
            },
        }
    }
    halves = [{"points": [[31.0, 5.0]]}, {"points": [[33.0, 5.0]]}]
    key = {"legal": [3, 7], "model_logp": [-3.0, -1.0], "halves": halves}
    for i in (4, 9):
        write(tmp_path / "grid" / f"grid-{i:05d}.json", grid)
        write(tmp_path / "plan" / f"grid-{i:05d}.json", planned)
    write(tmp_path / "key" / "pos-00004.json", key)
    write(tmp_path / "key" / "pos-00009.json", {"legal": [3, 7], "halves": halves})
    plan, grid_dir, keys = [str(tmp_path / "plan")], str(tmp_path / "grid"), [str(tmp_path / "key")]
    # Position 9's key file has no network choice to compare with: it is left out.
    middle = ep.load(plan, grid_dir, keys, [9, 4], "middle", 8, 1, ["full", "d16"])
    assert [r["id"] for r in middle] == [4] and middle[0]["m0"] == 1
    # "Tile 7 next" is worth 12 to move 3: 32 against 25, so the phone's EV names move 3.
    assert np.allclose(middle[0]["add"], [12.0, 0.0])
    assert ep.phone(0.0, 8, 1)(middle[0]) == [0]
    # The plain reading names move 7, and a reading that is not stored names nothing.
    assert ep.reading("full", 8, 1)(middle[0]) == [1]
    assert ep.reading("d16", 8, 1)(middle[0]) is None
    late = ep.load(plan, grid_dir, keys, [4], "late", 8, 1, [])
    assert np.allclose(late[0]["add"], [0.0, 0.0])  # no pass from the 48th discard
    assert ep.phone(0.0, 8, 1)(late[0]) == [1]


def test_the_table_from_files_counts_the_benchmarks_mix_and_splits_claims_from_discards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every reading puts the first listed move 15 points ahead, about 20 standard errors.
    plain = [[20.0 + w, 5.0 - w] for w in WOBBLE]
    net = {"d8": plain, "full": plain}
    good = [{"points": [[30.0, 5.0]]}, {"points": [[34.0, 5.0]]}]  # the key agrees: 27 better
    bad = [{"points": [[0.0, 5.0]]}, {"points": [[2.0, 5.0]]}]  # the key says 4 worse
    for i in (1, 2, 3, 4):
        # Position 4 is a claim decision: pass or pung. The network's choice is the second move.
        legal = [103, 105] if i == 4 else [3, 7]
        grid = {
            "moves": legal,
            "depths": [8, 24],
            "sources": {"belief": {"net": net, "cost": {"net": COST}}},
        }
        write(tmp_path / "grid" / f"grid-{i:05d}.json", grid)
        key = {"legal": legal, "model_logp": [-3.0, -1.0], "halves": good if i % 2 else bad}
        write(tmp_path / "key" / f"pos-{i:05d}.json", key)
    none: dict[str, list[int]] = {"early": [], "middle": []}
    write(
        tmp_path / "split.json",
        {"tuning": dict(none, late=[1, 2]), "held_out": dict(none, late=[3, 4])},
    )
    write(
        tmp_path / "parts.json",
        {"stages": {"late": {"ids": list(range(1, 11)), "take_all": [1, 3]}}},
    )
    write(tmp_path / "ids.json", {"picked": {"early": [], "mid": [], "late": [3, 4]}})
    rows = tmp_path / "rows.jsonl"
    stored = [
        {"id": 3, "best": 3, "moves": [{"move": 3, "full": 1.0}, {"move": 7, "full": 2.0}]},
        {"id": 4, "best": 105, "moves": []},
    ]
    rows.write_text("\n".join(json.dumps(r) for r in stored) + "\n", encoding="utf-8")
    base = ["evclose_pick.py", f"key={tmp_path / 'key'}", f"plan={tmp_path / 'none'}"]
    base += [f"late={tmp_path / 'grid'}", f"split={tmp_path / 'split.json'}", "base=8", "blocks=1"]
    base += [f"parts={tmp_path / 'parts.json'}", "boot=10"]

    def run(*more: str) -> tuple[str, dict[str, str]]:
        monkeypatch.setattr(sys, "argv", base + list(more))
        ep.main()
        text = capsys.readouterr().out
        part = text.split("== new ==" if "== new ==" in text else "== held_out ==")[-1]
        rows = [ln.split(" | ", 2) for ln in part.splitlines() if ln.startswith("every stage")]
        return text, {r[1].strip(): r[2] for r in rows if len(r) == 3}

    text, got = run(f"figures=a review={rows}:full", f"moves=a search={rows}:best", "reads=full")
    # Every z of the grid keeps the 20-standard-error lead: the largest of the equal ones.
    assert "the margin: z = 4 (fitted on the tuning half: z 0: +2.200;" in text
    assert "positions: all 4; tuning 2; held_out 2" in text
    assert got[ep.FIRST].startswith("  2 |  80.0 % | 100.0 % |     -   |  +0.00 (+0.00 to +0.00)")
    # Own mix: the hard position stands for 2 of the benchmark's 10 and the sampled one for 8.
    # The phone's EV names the first move in both: 27 better in one, 4 worse in the other.
    want = "  2 |  20.0 % |   0.0 % |  20.0 % |  +2.20 (+2.20 to +2.20) | +3.20 to  3.20"
    assert got["the phone's EV"] == want
    assert got["the phone's EV when it leads by 4 SE"] == want
    assert got["same guesses, full throughout"] == want
    # The stored figure covers position 3 only and names the network's choice there.
    assert got["a review"].startswith("  1 |   0.0 % | 100.0 % |     -   |  +0.00")
    # The stored moves: the key's best in position 3, the network's choice in position 4.
    assert got["a search"].startswith("  2 | 100.0 % |  80.0 % | 100.0 % |  +5.40")
    key_line = [ln for ln in text.splitlines() if "one half decides" in ln][-1]
    assert "the other scores it +5.40 | legal moves a position  2.0" in key_line
    assert "same best move 100.0 %, both name the first choice 80.0 %, neither does 20.0 %" in (
        key_line
    )
    text, got = run("mix=once", "z=25")
    assert "the margin: z = 25 (given)" in text
    assert got["the phone's EV"].startswith("  2 |  50.0 % |   0.0 % |  50.0 % | +11.50")
    # A margin of 25 standard errors keeps the network's choice everywhere.
    assert got["the phone's EV when it leads by 25 SE"].startswith("  2 |  50.0 % | 100.0 % |")
    text, got = run("kind=discard")
    assert "discards only" in text and "positions: all 3; tuning 2; held_out 1" in text
    assert got["the phone's EV"].startswith("  1 | 100.0 % |   0.0 % | 100.0 % | +27.00")
    text, got = run("kind=claim")
    assert "claim decisions only" in text and "positions: all 1; tuning 0; held_out 1" in text
    assert "the margin: z = 1 (this study's, nothing fitted)" in text
    assert got["the phone's EV"].startswith("  1 |   0.0 % |   0.0 % |   0.0 % |  -4.00")
    # Positions used for nothing before: nothing is fitted on them.
    text, got = run(f"ids={tmp_path / 'ids.json'}")
    assert "positions: new 2" in text and "nothing fitted" in text
    assert got["the phone's EV"] == want
