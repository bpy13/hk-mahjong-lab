"""`experiments/evkey_score.py`: the share, and the play-out noise of a score (`noise=`)."""

import importlib.util
import json
import re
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


score = _load("evkey_score")

# Three positions in one stage: 1 is on the heavy list, 2 and 3 stand for a part of four.
PARTS = {
    "set": "test",
    "stages": {
        "early": {"ids": [1, 2, 3, 4, 5], "take_all": [1]},
        "mid": {"ids": [], "take_all": []},
        "late": {"ids": [], "take_all": []},
    },
}


def key_file(pid: int, a: list, b: list) -> dict[str, Any]:
    """Two legal moves (the first is the network's choice) and both halves' points."""
    return {
        "id": pid,
        "legal": [10, 11],
        "model_logp": [0.0, -1.0],
        "halves": [{"points": a}, {"points": b}],
    }


def write_key(folder: Path, files: list[dict[str, Any]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for v in files:
        (folder / f"pos-{v['id']:05d}.json").write_text(json.dumps(v), encoding="utf-8")


def rows_of(gap: float) -> dict[int, dict[int, float]]:
    """A review's rows for all five positions; only 1, 2 and 3 get a key file."""
    return {i: {10: 0.0, 11: gap} for i in (1, 2, 3, 4, 5)}


def test_the_same_layouts_every_time_have_no_noise(tmp_path: Path) -> None:
    # Every layout gives the same points, so a redraw changes nothing: the sums are `build`'s.
    files = [key_file(i, [[0.0, -4.0]] * 3, [[0.0, -2.0]] * 5) for i in (1, 2, 3)]
    write_key(tmp_path, files)
    truth = score.load_key([str(tmp_path)])
    rows = {"x": rows_of(-3.0), "y": rows_of(0.0)}
    data, _ = score.build(truth, PARTS, rows)
    plain = score.sums(data["early"])
    drawn = score.noise(truth, PARTS, rows, 6, np.random.default_rng(3))
    assert list(drawn) == ["early"]
    assert drawn["early"].shape == (6, 2, 2)
    assert np.allclose(drawn["early"], plain)
    # Position 1 counts once and the two sampled ones twice each (a part of four, two with a file).
    # x: (-4 + 3)(-2 + 3) = -1 a position; y: (-4)(-2) = 8; the key's own sum 8.
    assert plain.tolist() == [[-5.0, 40.0], [40.0, 40.0]]


def test_a_redraw_moves_the_score_but_two_equal_versions_together(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    files = [
        key_file(
            i,
            rng.normal([0.0, -6.0], 8.0, (16, 2)).tolist(),
            rng.normal([0.0, -6.0], 8.0, (16, 2)).tolist(),
        )
        for i in (1, 2, 3)
    ]
    write_key(tmp_path, files)
    truth = score.load_key([str(tmp_path)])
    rows = {"x": rows_of(-5.0), "same": rows_of(-5.0), "other": rows_of(0.0)}
    drawn = score.share(score.noise(truth, PARTS, rows, 200, np.random.default_rng(3))["early"])
    assert np.std(drawn[:, 0]) > 0.01
    # The same rows are measured on the same redrawn layouts: no noise in their difference.
    assert np.allclose(drawn[:, 0], drawn[:, 1])
    # "other" says every gap is 0: its sum is the key's own, so its share is 0 in every redraw.
    assert np.allclose(drawn[:, 2], 0.0)


def test_the_first_choices_luck_shifts_every_gap(tmp_path: Path) -> None:
    # One position, three moves. Only the first choice's points vary between layouts, so a
    # redraw moves both other gaps of a half by the same amount.
    v = {
        "id": 1,
        "legal": [10, 11, 12],
        "model_logp": [0.0, -1.0, -2.0],
        "halves": [
            {"points": [[4.0, 0.0, 1.0], [-4.0, 0.0, 1.0]]},
            {"points": [[0.0, 0.0, 1.0]] * 2},
        ],
    }
    write_key(tmp_path, [v])
    t = score.load_key([str(tmp_path)])[1]
    counts = [np.array([[2, 0], [1, 1], [0, 2]]), np.array([[1, 1]] * 3)]
    got = score.redrawn(t, {10: 0.0, 11: 0.0, 12: 0.0}, counts)
    # Half a's gaps (-4, -3), (0, 1), (4, 5); half b's (0, 1). The key's own sum: a . b.
    assert got[:, 1].tolist() == [-3.0, 1.0, 5.0]
    assert got[:, 0].tolist() == [-3.0, 1.0, 5.0]


def test_main_prints_the_noise_when_asked(tmp_path: Path, capsys: Any) -> None:
    rng = np.random.default_rng(7)
    files = [
        key_file(
            i,
            rng.normal([0.0, -6.0], 8.0, (16, 2)).tolist(),
            rng.normal([0.0, -6.0], 8.0, (16, 2)).tolist(),
        )
        for i in (1, 2, 3)
    ]
    write_key(tmp_path / "key", files)
    (tmp_path / "parts.json").write_text(json.dumps(PARTS), encoding="utf-8")
    for name, gap in (("x", -5.0), ("y", -1.0)):
        lines = [
            json.dumps({"id": i, "moves": [{"move": 10, "ev": 0.0}, {"move": 11, "ev": gap}]})
            for i in (1, 2, 3, 4, 5)
        ]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    args = [
        f"key={tmp_path / 'key'}",
        f"parts={tmp_path / 'parts.json'}",
        f"rows=x:{tmp_path / 'x.jsonl'},y:{tmp_path / 'y.jsonl'}",
        "base=x",
        "boot=50",
    ]
    assert score.main(args) == 0
    quiet = capsys.readouterr().out
    assert "play-out noise" not in quiet
    assert score.main([*args, "noise=40"]) == 0
    loud = capsys.readouterr().out
    # The scores themselves are printed as before; one line a scope is added.
    assert [x for x in loud.splitlines() if "play-out noise" not in x] == quiet.splitlines()
    line = next(x for x in loud.splitlines() if "play-out noise" in x)
    assert re.search(
        r"over 40 redraws of the layouts: x \d+\.\d{3}; y \d+\.\d{3} \(less x: \d+\.\d{3}\)$", line
    )
