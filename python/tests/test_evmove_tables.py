"""`experiments/evmove_tables.py`: the tables of a match, on made-up round files."""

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


tb = _load("evmove_tables")
WAYS = "first,ev>2,ev>0/2/inf"


def _round(seed0: int, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """A made-up round of three ways: `first` changes nothing, the third way never late."""
    differ = rng.integers(0, 3, (n, 3, 3))
    differ[:, 0] = 0
    differ[:, 2, 2] = 0
    points = rng.integers(-30, 31, (n, 3))
    # A deal in which a way changed nothing ends as the first choice's game.
    for k in (1, 2):
        same = differ[:, k].sum(axis=1) == 0
        points[same, k] = points[same, 0]
    return {
        "seed": np.arange(seed0, seed0 + n),
        "seat": np.arange(n) % 4,
        "points": points,
        "won": points > 15,
        "dealt": points < -15,
        "drawn": points == 0,
        "asked": np.full((n, 3, 3), 7),
        "differ": differ,
        "lead": differ * 2.5,
    }


def _match(
    folder: Path,
    rounds: list[dict[str, np.ndarray]],
    size: int,
    tag: str = "t",
    others: str = "first",
) -> None:
    d = folder / f"rounds-{tag}"
    d.mkdir(parents=True)
    note = {"ways": WAYS, "others": others, "seed0": 0, "round": size}
    (d / "meta.json").write_text(json.dumps(note), encoding="utf-8")
    for r, got in enumerate(rounds):
        np.savez_compressed(d / f"round-{r:04d}.npz", **got)  # type: ignore[arg-type]


def test_a_pair_is_the_mean_difference_with_its_90_range() -> None:
    m, lo, hi, se, same = tb.pair(np.array([1, 2, 3, 4, 7]), np.array([0, 0, 0, 0, 7]))
    diff = np.array([1.0, 2.0, 3.0, 4.0, 0.0])
    want = diff.std(ddof=1) / np.sqrt(5)
    assert m == pytest.approx(2.0)
    assert se == pytest.approx(want)
    assert (lo, hi) == pytest.approx((2.0 - 1.645 * want, 2.0 + 1.645 * want))
    assert same == pytest.approx(0.2)


def test_a_stage_without_a_change_has_no_coefficient() -> None:
    rng = np.random.default_rng(3)
    x = rng.integers(0, 4, (400, 3)).astype(float)
    x[:, 2] = 0
    y = 2.0 * x[:, 0] - 3.0 * x[:, 1]
    early, middle, late = tb.by_stage(y, x, 20, np.random.default_rng(1))
    assert late is None
    assert early == pytest.approx((2.0, 2.0, 2.0))
    assert middle == pytest.approx((-3.0, -3.0, -3.0))
    assert tb.by_stage(y, np.zeros((400, 3)), 5, rng) == [None, None, None]
    # With noise the range holds the coefficient.
    noisy = y + rng.normal(0, 5, 400)
    b, lo, hi = tb.by_stage(noisy, x, 200, np.random.default_rng(1))[0]
    assert lo < b < hi and lo < 2.0 < hi


def test_rounds_are_read_by_their_own_note(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    _match(tmp_path, [_round(100 + 10 * r, 10, rng) for r in range(3)], 10)
    names, others, d, remark = tb.load(tmp_path, "t")
    assert names == WAYS.split(",") and others == "first"
    assert len(d["seed"]) == 30 and "no summary" in remark
    summary = tmp_path / "match-t.json"
    summary.write_text(json.dumps({"args": {"ways": WAYS, "others": "first"}, "deals": 20}))
    names, others, d, remark = tb.load(tmp_path, "t")
    assert d["seed"].tolist() == list(range(100, 120)) and "covers 2" in remark
    summary.write_text(json.dumps({"args": {"ways": WAYS, "others": "first"}, "deals": 30}))
    assert tb.load(tmp_path, "t")[3] == ""
    summary.write_text(json.dumps({"args": {"ways": "first,ev", "others": "first"}, "deals": 30}))
    with pytest.raises(SystemExit, match="another match"):
        tb.load(tmp_path, "t")


def test_a_deal_played_twice_is_refused(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)
    _match(tmp_path, [_round(100, 10, rng), _round(105, 10, rng)], 10)
    with pytest.raises(SystemExit, match="a deal twice"):
        tb.load(tmp_path, "t")


def test_a_deal_without_a_change_is_checked_against_the_first_choices_game() -> None:
    d = _round(0, 200, np.random.default_rng(7))
    none, bad = tb.unchanged(d, 1, 0)
    assert none == int((d["differ"][:, 1].sum(axis=1) == 0).sum()) > 0 and bad == 0
    spoilt = np.flatnonzero(d["differ"][:, 1].sum(axis=1) == 0)[:2]
    d["points"][spoilt, 1] += 1
    assert tb.unchanged(d, 1, 0) == (none, 2)


def test_the_report_has_every_table() -> None:
    d = _round(0, 300, np.random.default_rng(8))
    text = tb.report(WAYS.split(","), "first", d, "first", [("ev>0/2/inf", "ev>2")], True, 20)
    lines = text.splitlines()
    assert lines[0] == "others first, 300 deals, seeds 0 to 299"
    assert sum(line.startswith("ev>0/2/inf ") for line in lines) >= 6
    assert any(line.startswith("ev>0/2/inf less ev>2: ") for line in lines)
    assert sum("0 of them end otherwise" in line for line in lines) == 2
    # The third way never departs late: its late column prints as "-", not as a zero.
    stage = [line for line in lines if line.startswith("ev>0/2/inf ") and "brings: " in line]
    assert len(stage) == 1 and stage[0].endswith(" / -")
    m, lo, hi, se, _ = tb.pair(d["points"][:, 1], d["points"][:, 0])
    assert f"ev>2         {m:+.2f} ({lo:+.2f} to {hi:+.2f}), se {se:.2f}" in text


def test_two_matches_are_compared_on_the_deals_both_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = np.random.default_rng(9)
    one = _round(100, 40, rng)
    two = _round(120, 40, rng)
    # Deals 120 to 139 are in both matches, and the first choice's games there are the same.
    two["points"][:20, 0] = one["points"][20:, 0]
    _match(tmp_path, [one], 40)
    _match(tmp_path, [two], 40, tag="u")
    names, _, d, _ = tb.load(tmp_path, "t")
    other_names, _, e, _ = tb.load(tmp_path, "u")
    n, (m, lo, hi, se, same) = tb.across(d, 0, e, 0)
    assert (n, m, lo, hi, se, same) == (20, 0.0, 0.0, 0.0, 0.0, 1.0)
    n, got = tb.across(d, 1, e, 2)
    assert n == 20
    assert got == pytest.approx(tb.pair(one["points"][20:, 1], two["points"][:20, 2]))
    lines = tb.across_lines("t", names, d, "u", other_names, e, [("first", "first")])
    assert lines[1] == "t first less u first, 20 deals: +0.00 (+0.00 to +0.00), se 0.00 | 100.0 %"
    # The command prints the match's tables and then the lines across the two matches.
    argv = ["evmove_tables.py", str(tmp_path), "t", "--across", "u", "first:first", "ev>2:ev>2"]
    monkeypatch.setattr(sys, "argv", argv)
    tb.main()
    text = capsys.readouterr().out
    assert (
        "t first less u first, 20 deals: +0.00" in text and "t ev>2 less u ev>2, 20 deals: " in text
    )
    # Refused: another tested seat on a shared deal, too few shared deals, other players.
    spoilt = dict(e, seat=(e["seat"] + 1) % 4)
    with pytest.raises(SystemExit, match="tested seat"):
        tb.across(d, 0, spoilt, 0)
    with pytest.raises(SystemExit, match="fewer than two"):
        tb.across(d, 0, _round(500, 10, rng), 0)
    _match(tmp_path, [two], 40, tag="v", others="sample")
    monkeypatch.setattr(sys, "argv", [*argv[:4], "v", "first:first"])
    with pytest.raises(SystemExit, match="other seats play sample"):
        tb.main()
