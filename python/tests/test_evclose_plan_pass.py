"""`experiments/evclose_plan_pass.py`: when a planned-next-discard gain is added to a phone
reading, how it is valued, and the closeness figures it is judged by."""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pp = _load("evclose_plan_pass")


def arrays(layouts: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Three moves and two plan tiles. Tile 0 lifts move 0 by 10 a layout (clear), move 1 by a
    noisy nothing, and was not played for move 2; tile 1 lifts move 0 by 4 a layout."""
    rng = np.random.default_rng(3)
    plain = rng.normal(20.0, 30.0, size=(layouts, 3))
    plan = np.full((layouts, 3, 2), np.nan)
    wobble = np.where(np.arange(layouts) % 2 == 0, 1.0, -1.0)
    plan[:, 0, 0] = plain[:, 0] + 10.0 + wobble
    plan[:, 0, 1] = plain[:, 0] + 4.0 + wobble
    plan[:, 1, 0] = plain[:, 1] + 40.0 * wobble
    plan[:, 1, 1] = plain[:, 1] - 3.0 + wobble
    plan[:, 2, 1] = plain[:, 2] + wobble
    return plain, plan


def test_only_a_clear_gain_is_added_and_the_larger_of_two_wins() -> None:
    plain, plan = arrays()
    got = pp.gains(plain, plan, np.arange(32), 2.5)
    assert got[0][0] == 0 and abs(got[0][1] - 10.0) < 1e-9  # tile 0 beats tile 1 on move 0
    assert got[1] == (-1, 0.0)  # +-40 a layout: no clear gain; tile 1 loses 3
    assert got[2] == (-1, 0.0)  # tile 0 not played for move 2 (NaN), tile 1 gains nothing
    add, picked = pp.added(plain, plan, 32, 2.5, "same")
    assert picked.tolist() == [True, False, False]
    assert np.allclose(add, [10.0, 0.0, 0.0])


def test_the_first_plan_tiles_and_the_first_layouts_are_the_ones_used() -> None:
    plain, plan = arrays()
    plan[16:, 0, 0] = plain[16:, 0] - 50.0  # the later layouts would undo tile 0's gain
    add, picked = pp.added(plain, plan[:, :, :1], 16, 2.5, "same")
    assert picked[0] and abs(add[0] - 10.0) < 1e-9
    add, picked = pp.added(plain, plan[:, :, :1], 32, 2.5, "same")
    assert not picked.any() and not add.any()


def test_cross_values_a_plan_on_the_layouts_that_did_not_choose_it() -> None:
    plain, plan = arrays()
    # Tile 0 lifts move 0 on the even layouts only: the odd layouts choose nothing, and the even
    # layouts' choice is valued on the odd ones, where it is worth nothing.
    plan[1::2, 0, 0] = plain[1::2, 0]
    plan[:, 0, 1] = np.nan
    plan[0::2, 0, 0] += np.where(np.arange(16) % 2 == 0, 0.5, -0.5)
    add, picked = pp.added(plain, plan, 32, 2.5, "cross")
    assert picked[0] and abs(add[0]) < 1e-9
    same, _ = pp.added(plain, plan, 32, 2.5, "same")
    assert same[0] > 4.0  # the same layouts would have counted their own luck


def test_the_miss_is_taken_against_both_halves_of_the_key() -> None:
    a, b = np.array([10.0, 0.0]), np.array([14.0, 2.0])
    x = [np.array([13.0, 9.0]), np.array([11.0, 9.0])]
    miss, inside, off = pp.score(x, 0.0, a, b)
    # (13-10)(13-14) = -3 and (11-10)(11-14) = -3: inside the key's own noise, so below zero.
    assert np.allclose(miss, [-3.0, 63.0])
    assert inside == 1.0  # move 0 is within 5 of the key's middle, move 1 is 8 away
    assert abs(off - 8.0) < 1e-9
    lifted, inside, _ = pp.score(x, np.array([0.0, -8.0]), a, b)
    assert np.allclose(lifted, [-3.0, -1.0]) and inside == 2.0
    assert pp.root(-4.0) == -2.0 and pp.root(9.0) == 3.0


def write(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def test_a_run_from_files_and_a_position_with_no_plan_run(tmp_path: Path) -> None:
    layouts = 8
    wobble = [1.0 if k % 2 == 0 else -1.0 for k in range(layouts)]
    plain = [[20.0 + w, 5.0 - w] for w in wobble]
    cost = {"choices": 400, "choices_to": [100, 200], "playouts": 16, "planned": 20}
    grid = {
        "moves": [3, 7],
        "depths": [8, 24],
        "sources": {"belief": {"net": {"d8": plain, "d24": plain}, "cost": {"net": cost}}},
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
        write(tmp_path / "key" / f"pos-{i:05d}.json", key)
    write(tmp_path / "plan" / "grid-00004.json", planned)  # position 9 has no plan run
    dirs = [str(tmp_path / "plan")], str(tmp_path / "grid"), str(tmp_path / "key")
    recs = pp.load(*dirs, [4, 9], "d24", 8, 1, ["d8"], True)
    assert [r["id"] for r in recs] == [4, 9] and not recs[1]["plan"]
    rows = pp.evaluate(recs, "d8", 1, 8, 2.5, "same")
    with_plan, without = rows
    # Move 3 reads 20 against the key's 31 and 33; "tile 7 next" is worth 12: 32 is between them.
    assert abs(with_plan["m0"] - (20 - 31) * (20 - 33)) < 1e-9
    assert abs(with_plan["m1"] - (32 - 31) * (32 - 33)) < 1e-9
    assert (with_plan["picked"], with_plan["pc"], with_plan["pf"]) == (1, 1, 0)
    assert (with_plan["in0"], with_plan["in1"]) == (1.0, 2.0)
    assert without["m1"] == without["m0"] and without["picked"] == 0 and without["cost"] == 0.0
    # Phone time: the plain reading 200 calls and 16 value reads; the pass 100 - 20 calls and 16.
    assert abs(with_plan["cost_plain"] - (200 * pp.CALL_S + 16 * pp.READ_S)) < 1e-12
    assert abs(with_plan["cost"] - (80 * pp.CALL_S + 16 * pp.READ_S)) < 1e-12
    assert pp.load(*dirs, [4, 9], "d24", 8, 1, ["d8"], False)[0]["id"] == 4
    s = pp.summary(rows, 50, np.random.default_rng(7))
    assert (s["n"], s["mv"], s["picked"], s["closer"], s["farther"]) == (2, 4, 1, 1, 0)
    assert s["t1"] < s["t0"] and s["hi"] <= 0.0
