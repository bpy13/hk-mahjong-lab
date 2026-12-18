"""`experiments/evclose_margin.py`: the answer key against itself, and the range stated around a
phone EV figure (fitted on one half of the positions, checked on the other)."""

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


em = _load("evclose_margin")


def test_the_keys_own_noise_is_read_from_its_two_halves() -> None:
    # Three moves whose halves differ by 0, 6 and 12 points.
    a, b = np.array([10.0, 20.0, -30.0]), np.array([10.0, 14.0, -18.0])
    k = em.key_itself(a, b, np.ones(3))
    assert abs(k["noise"] - np.sqrt((0 + 36 + 144) / 3 / 4)) < 1e-9
    # An exact figure misses the key's middle by 0, 3 and 6: two of three are within 5.
    assert abs(k["exact_in5"] - 200 / 3) < 1e-9
    # One more run the size of a half misses it by 0, 5.2 and 10.4: one of three.
    assert abs(k["again_in5"] - 100 / 3) < 1e-9
    assert abs(k["again_miss"] - np.sqrt((0 + 36 + 144) / 3 / 2)) < 1e-9
    assert k["exact_q"] == [3.0, 6.0]
    # A move that counts for more moves the shares.
    heavy = em.key_itself(a, b, np.array([1.0, 1.0, 8.0]))
    assert abs(heavy["exact_in5"] - 20.0) < 1e-9


def test_layouts_of_one_run_that_are_alike_show_as_halves_that_disagree_too_much() -> None:
    # Two layouts a half. Move 0's readings spread by 2 inside a half, yet the halves differ by 4.
    halves = [{"points": [[0.0, 2.0], [2.0, 2.0]]}, {"points": [[4.0, 2.0], [6.0, 2.0]]}]
    k = em.key_layouts({"halves": halves, "model_logp": [-3.0, -1.0]})
    assert k["unlike"].tolist() == [1.0, 0.0]  # a spread of 2 over two unlike layouts
    # Against the network's first choice (move 1) the halves' gaps are -1 and +3.
    assert k["gap_d2"].tolist() == [16.0, 0.0] and k["gap_unlike"].tolist() == [1.0, 0.0]
    a, b, w = np.array([1.0, 2.0]), np.array([5.0, 2.0]), np.ones(2)
    assert em.run_likeness((a - b) ** 2, k["unlike"], w) == 8.0
    assert em.run_likeness(np.array([2.0, 0.0]), k["unlike"], w) == 1.0  # as unlike layouts give
    assert np.isnan(em.run_likeness(np.zeros(2), np.zeros(2), w))  # nothing to compare
    # A key file without the network's choice gives the figure's part only.
    assert em.key_layouts({"halves": halves})["gap_unlike"].tolist() == [0.0, 0.0]


def test_a_reading_with_no_bias_still_misses_by_the_keys_noise_and_its_own() -> None:
    w = np.ones(2)
    # No sampling error: the miss is half the halves' difference, here 0 and 20 points.
    assert em.unbiased_in5(np.array([0.0, 20.0]), np.zeros(2), w) == 50.0
    # A sampling error of 5 points on a noiseless key: within one standard error, 68.3 %.
    assert abs(em.unbiased_in5(np.zeros(2), np.full(2, 5.0), w) - 68.27) < 0.01
    # Both together are worse than either, and a move that counts for more moves the share.
    both = em.unbiased_in5(np.array([4.0, 4.0]), np.full(2, 5.0), w)
    assert both < em.unbiased_in5(np.zeros(2), np.full(2, 5.0), w)
    heavy = em.unbiased_in5(np.array([0.0, 20.0]), np.zeros(2), np.array([1.0, 3.0]))
    assert heavy == 25.0


def test_a_hard_position_stands_for_the_hard_ones_and_a_sampled_one_for_the_rest() -> None:
    w = em.mix_weights(np.array([True, True, False, False, False]), 30, 300)
    assert w.tolist() == [15.0, 15.0, 100.0, 100.0, 100.0]
    assert em.mix_weights(np.array([False, False]), 30, 300).tolist() == [150.0, 150.0]
    assert abs(em.wquantile(np.array([4.0, 1.0, 9.0]), np.array([1.0, 1.0, 2.0]), 0.5) - 4.0) < 1e-9


def test_a_figure_and_its_standard_error_come_from_each_block_of_layouts() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 40.0, size=(16, 2))
    add = np.array([0.0, 7.0])
    first, second = em.figures(x, add, 8, 2)
    assert np.allclose(first[0], x[:8].mean(0) + add) and np.allclose(
        second[0], x[8:].mean(0) + add
    )
    assert np.allclose(first[1], x[:8].std(0, ddof=1) / np.sqrt(8))  # the added gain has no part
    assert len(em.figures(x, add, 8, 1)) == 1 and len(em.figures(x[:5], add, 8, 2)) == 1


def test_the_stated_range_grows_with_the_spread_and_keeps_its_fixed_part() -> None:
    h = em.half_width(np.array([0.0, 3.0]), 4.0, 2.0, 1.0)
    assert np.allclose(h, [4.0, np.sqrt(36.0 + 16.0)])
    d, se, w = np.array([3.9, -7.3, 4.1]), np.array([0.0, 3.0, 0.0]), np.array([1.0, 1.0, 2.0])
    assert em.cover(d, se, w, 4.0, 2.0, 1.0) == 0.25  # 3.9 is inside, 7.3 and 4.1 are outside
    # The score is the width, plus 20 times what a miss lies outside a 9-in-10 range.
    assert (
        abs(em.interval_score(np.array([0.0, 10.0]), np.array([5.0, 5.0]), np.ones(2)) - 60.0)
        < 1e-9
    )


def test_the_fit_covers_nine_in_ten_where_it_is_fitted_and_about_that_on_fresh_misses() -> None:
    rng = np.random.default_rng(11)
    se = rng.uniform(1.0, 6.0, size=4000)
    # Misses twice as wide as the sampling error says, plus a fixed part of 2 points.
    d = rng.normal(0.0, 1.0, size=4000) * np.sqrt((2.0 * se) ** 2 + 2.0**2)
    w = np.ones(4000)
    tau, c = em.fit(d[:2000], se[:2000], w[:2000])
    assert 0.9 <= em.cover(d[:2000], se[:2000], w[:2000], tau, c, em.Z[90]) < 0.902
    assert 0.87 < em.cover(d[2000:], se[2000:], w[2000:], tau, c, em.Z[90]) < 0.93
    assert 0.45 < em.cover(d[2000:], se[2000:], w[2000:], tau, c, em.Z[50]) < 0.55
    # The sampling error alone would state far too narrow a range.
    assert em.cover(d[2000:], se[2000:], w[2000:], 0.0, 1.0, em.Z[90]) < 0.65
    # Misses that do not depend on the sampling error are covered by the fixed part.
    flat = rng.normal(0.0, 5.0, size=2000)
    tau, c = em.fit(flat, se[:2000], w[:2000])
    assert tau >= 3.0 and 0.9 <= em.cover(flat, se[:2000], w[:2000], tau, c, em.Z[90]) < 0.93


def write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_a_run_from_files_adds_the_planned_discard_gain_before_the_48th_only(
    tmp_path: Path,
) -> None:
    layouts = 8
    wobble = [1.0 if k % 2 == 0 else -1.0 for k in range(layouts)]
    plain = [[20.0 + w, 5.0 - w] for w in wobble]
    cost = {"choices": 400, "choices_to": [100, 200], "playouts": 16, "planned": 20}
    net = {"d8": plain, "d12": plain, "d24": plain, "full": plain}
    grid = {
        "moves": [3, 7],
        "depths": [8, 24],
        "sources": {"belief": {"net": net, "cost": {"net": cost}}},
    }
    planned = dict(grid)
    planned["sources"] = {
        "belief": {
            "net": {"d8": plain},
            "plan": {
                "tiles": [7],
                "d8": [[[p[0] + 12.0 + w], [None]] for p, w in zip(plain, wobble, strict=True)],
                "cost": cost,
            },
        }
    }
    key = {"legal": [3, 7], "halves": [{"points": [[31.0, 5.0]]}, {"points": [[33.0, 5.0]]}]}
    for i in (4, 9):
        write(tmp_path / "grid" / f"grid-{i:05d}.json", grid)
        write(tmp_path / "plan" / f"grid-{i:05d}.json", planned)
    write(tmp_path / "key1" / "pos-00004.json", key)
    write(tmp_path / "key2" / "pos-00004.json", dict(key, legal=[3, 8]))  # never reached
    write(tmp_path / "key2" / "pos-00009.json", key)
    plan, grid_dir = [str(tmp_path / "plan")], str(tmp_path / "grid")
    keys = [str(tmp_path / "key1"), str(tmp_path / "key2")]
    middle = em.load(plan, grid_dir, keys, [9, 4], "middle", 8, 1)
    # Each position comes from the first key folder that has it.
    assert [r["id"] for r in middle] == [4, 9]
    x, se = middle[0]["blocks"][0]
    assert np.allclose(x, [32.0, 5.0])  # "tile 7 next" is worth 12 to move 3
    assert np.allclose(se, np.std([20.0 + w for w in wobble], ddof=1) / np.sqrt(8))
    late = em.load(plan, grid_dir, keys, [4], "late", 8, 1)
    assert np.allclose(late[0]["blocks"][0][0], [20.0, 5.0])  # no pass from the 48th discard
    f = em.flat(middle, np.array([1.0, 3.0]))
    assert f["n"] == 2 and np.allclose(f["d"], [0.0, 0.0, 0.0, 0.0])
    assert f["w"].tolist() == [1, 1, 3, 3]
    s = em.closeness(f)
    assert s["in5"] == 100.0 and s["gap5"] == 100.0 and abs(s["miss"] + np.sqrt(0.5)) < 1e-9
    assert 99.9 < s["unbiased"] <= 100.0  # the halves differ by 2 and the error is small
    c = em.covers(f, 1.0, 1.0, 20, np.random.default_rng(7))
    assert c["cover"] == [100.0] * 4 and c["range"] == (100.0, 100.0)


def test_one_kind_alone_keeps_those_positions_and_fits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    wobble = [1.0 if k % 2 == 0 else -1.0 for k in range(8)]
    plain = [[20.0 + w, 5.0 - w] for w in wobble]
    cost = {"choices": 400, "choices_to": [100, 200], "playouts": 16, "planned": 20}
    grid = {
        "moves": [3, 7],
        "depths": [8, 24],
        "sources": {"belief": {"net": {"d8": plain, "full": plain}, "cost": {"net": cost}}},
    }
    far = [{"points": [[30.0, 5.0], [32.0, 5.0]]}, {"points": [[32.0, 5.0], [34.0, 5.0]]}]
    near = [{"points": [[19.0, 5.0], [21.0, 5.0]]}, {"points": [[19.0, 5.0], [21.0, 5.0]]}]
    for i in (1, 2, 3, 4):
        write(tmp_path / "grid" / f"grid-{i:05d}.json", grid)
        # The hard positions (1 and 3) are the ones the phone misses by 12 on its first move.
        key = {"legal": [3, 7], "model_logp": [-1.0, -3.0], "halves": far if i % 2 else near}
        write(tmp_path / "key" / f"pos-{i:05d}.json", key)
    none: dict[str, list[int]] = {"early": [], "middle": []}
    split = {"tuning": dict(none, late=[1, 2]), "held_out": dict(none, late=[3, 4])}
    write(tmp_path / "split.json", split)
    write(
        tmp_path / "parts.json",
        {"stages": {"late": {"ids": list(range(1, 11)), "take_all": [1, 3]}}},
    )
    base = ["evclose_margin.py", f"key={tmp_path / 'key'}", f"plan={tmp_path / 'none'}"]
    base += [f"late={tmp_path / 'grid'}", f"split={tmp_path / 'split.json'}", "base=8", "blocks=1"]
    base += [f"parts={tmp_path / 'parts.json'}", "boot=10"]

    def design(*more: str) -> tuple[str, list[str]]:
        monkeypatch.setattr(sys, "argv", base + list(more))
        em.main()
        text = capsys.readouterr().out
        table = text.split("THE FIXED PHONE DESIGN")[1].split("THE STATED RANGE")[0]
        return text, [ln for ln in table.splitlines() if ln.startswith("held_out late")]

    text, rows = design()
    assert "numbers fitted on the tuning half" in text and "(1 + 1)" in rows[0]
    # Own mix: the hard position stands for 2 of the benchmark's 10 and the sampled one for 8,
    # so the one move that misses (of the hard position's two) is 2 parts in 20.
    assert "|  90.0 % |" in rows[0]
    text, rows = design("mix=once")
    assert "|  75.0 % |" in rows[0]  # three of the four moves are within 5
    text, rows = design("kind=hard")
    assert "nothing fitted" in text and "the hard positions only" in text
    assert "(1 + 0)" in rows[0] and "|  50.0 % |" in rows[0]
    # The halves differ by 2 where unlike layouts would give a variance of 1: twice the variance.
    key_row = [ln for ln in text.splitlines() if ln.startswith("held_out late")][0]
    assert key_row.rstrip().endswith("2.00,  2.00")
    text, rows = design("kind=sampled")
    assert "(0 + 1)" in rows[0] and "| 100.0 % |" in rows[0]
    assert "THE SAMPLING ERROR ALONE" in text
