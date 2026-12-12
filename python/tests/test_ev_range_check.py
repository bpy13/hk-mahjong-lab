"""The estimators of `experiments/ev_range_check.py` (the range-EV check of the hint's
EV, `docs/study-results/2026-12-10-hint-ev-range-check.md`) on made-up positions whose
true numbers are known."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "ev_range_check", ROOT / "experiments" / "ev_range_check.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ev_range_check"] = mod
    spec.loader.exec_module(mod)
    return mod


erc = _load()

MOVES = 6
SEEDS = 8
LAYOUTS = 64
SD_TRUE = 4.0  # spread of the true EV between the moves of a position
SD_SYS = 1.5  # the search's systematic error per move
SD_SEED = 1.0  # the search's seed noise per move
SD_PLAY = 30.0  # one play-out
OFFSET = 2.0  # the search reads every move this much too high


def fake(rng: np.random.Generator, pid: int, noise: float = SD_PLAY) -> dict[str, Any]:
    """A position: true EVs, two benchmark halves around them, stated EVs with a
    systematic error and seed noise. The hint prices moves 0-2."""
    true = rng.normal(0, SD_TRUE, MOVES)
    sys_err = rng.normal(0, SD_SYS, MOVES)
    stated = true + OFFSET + sys_err + rng.normal(0, SD_SEED, (SEEDS, MOVES))
    halves = [
        {
            "points": (true + rng.normal(0, noise, (LAYOUTS, MOVES))).tolist(),
            "stats": {"steps": 10, "noops": 1, "bonus": 1, "weighed": 8, "accepted": 2, "evals": 9},
            "distinct": LAYOUTS,
            "logw": [0.0] * LAYOUTS,
            "dist": [0.5] * LAYOUTS,
        }
        for _ in range(2)
    ]
    legal = list(range(MOVES))
    return {
        "id": pid,
        "seat": pid % 4,
        "discards": pid % 60,
        "call": pid % 5 == 0,
        "win_legal": False,
        "legal": legal,
        "halves": halves,
        "stated": [
            {
                "mean": stated[k].tolist(),
                "complete": True,
                "hint": sorted(([m, float(stated[k, m])] for m in range(3)), key=lambda x: -x[1]),
            }
            for k in range(SEEDS)
        ],
        "net_top3": [0, 1, 2],
        "model_logp": np.log(np.full(MOVES, 1 / MOVES)).tolist(),
        "net_value": float(true.mean() + 1.0),
        "hint_same_as_all": True,
        "_true": true.tolist(),
    }


@pytest.fixture(scope="module")
def many() -> list[Any]:
    rng = np.random.default_rng(3)
    return [erc.Pos(fake(rng, i)) for i in range(1500)]


def test_error_split_recovers_seed_noise_and_systematic_part(many: list[Any]) -> None:
    s = erc.summarise(many)
    e = s["error_all"]
    # One seed's stated EV is off by the offset, the systematic error and the seed noise.
    assert e["rms_seed_noise"] == pytest.approx(SD_SEED, rel=0.03)
    assert e["rms_systematic"] == pytest.approx(np.hypot(OFFSET, SD_SYS), rel=0.08)
    assert e["rms_total"] == pytest.approx(np.sqrt(OFFSET**2 + SD_SYS**2 + SD_SEED**2), rel=0.08)
    assert e["mean_stated_minus_bench"] == pytest.approx(OFFSET, abs=0.15)
    lo, hi = e["rms_systematic_ci"]
    assert lo < np.hypot(OFFSET, SD_SYS) < hi
    # The benchmark's own error (SD_PLAY / sqrt(2 * LAYOUTS) = 2.65 a move) is larger
    # than the seed noise and still does not leak into the split.
    assert s["bench"]["se_move_iid"] == pytest.approx(SD_PLAY / np.sqrt(2 * LAYOUTS), rel=0.03)
    assert s["bench"]["se_move_half_vs_half"] == pytest.approx(s["bench"]["se_move_iid"], rel=0.05)
    assert s["bench"]["se_move_batch16"] == pytest.approx(s["bench"]["se_move_iid"], rel=0.08)


def test_share_is_noise_corrected(many: list[Any]) -> None:
    s = erc.summarise(many)
    # Among all moves but the first: a difference of two true EVs has variance
    # 2 * SD_TRUE^2 (a little more, as the first move is picked for looking good); the
    # stated difference is wrong by two systematic errors and two seed noises. The
    # constant offset cancels in a difference.
    sh = s["share_all"]
    err = np.sqrt(2 * (SD_SYS**2 + SD_SEED**2))
    assert sh["rms_diff_error"] == pytest.approx(err, rel=0.12)
    assert sh["share"] == pytest.approx(
        1 - sh["rms_diff_error"] ** 2 / sh["rms_bench_diff"] ** 2, abs=1e-9
    )
    assert 0.7 < sh["share"] < 0.9
    assert sh["ci"][0] < sh["share"] < sh["ci"][1]
    # The seed-averaged stated EV has no seed noise left: only the systematic part.
    sm = s["share_seed_mean_all"]
    assert sm["rms_diff_error"] == pytest.approx(np.sqrt(2) * SD_SYS, rel=0.15)
    assert sm["share"] > sh["share"]


def test_share_does_not_depend_on_the_benchmarks_noise() -> None:
    # The same positions with a benchmark four times as noisy give the same share
    # within sampling error; a naive share (one half's squares) would not.
    quiet = [erc.Pos(fake(np.random.default_rng(100 + i), i, noise=10.0)) for i in range(1200)]
    loud = [erc.Pos(fake(np.random.default_rng(100 + i), i, noise=40.0)) for i in range(1200)]
    a, b = erc.summarise(quiet)["share_all"], erc.summarise(loud)["share_all"]
    assert a["share"] == pytest.approx(b["share"], abs=0.08)
    naive_num = naive_den = 0.0
    for p in loud:
        f = int(p.first[0])
        for m in range(MOVES):
            if m != f:
                d = p.b[0][m] - p.b[0][f]
                naive_num += (d - (p.s[0, m] - p.s[0, f])) ** 2
                naive_den += d**2
    assert 1 - naive_num / naive_den < b["share"] - 0.2


def test_regret_uses_one_half_to_pick_and_the_other_to_value() -> None:
    # Every move has the same true EV: nothing is given up, whatever the noise says.
    rng = np.random.default_rng(5)
    ps = []
    for i in range(800):
        d = fake(rng, i)
        for h in d["halves"]:
            h["points"] = rng.normal(0, SD_PLAY, (LAYOUTS, MOVES)).tolist()
        ps.append(erc.Pos(d))
    s = erc.summarise(ps)
    assert abs(s["regret_all"][0]) < 3 * s["regret_all"][1]
    # Picking and valuing on the same numbers would report a large loss.
    naive = np.mean([p.bm.max() - p.bm[int(p.first[0])] for p in ps])
    assert naive > 2.0
    assert s["regret_all_upper"][0] == pytest.approx(naive, rel=0.2)
    # With real differences the hint's first move (best of three noisy readings of
    # moves 0-2) gives up something against the best of all six. The half-picked best
    # is not always the true best, so this is a lower bound (true value here: 1.9);
    # picking and valuing on the same numbers gives an upper bound.
    s2 = erc.summarise([erc.Pos(fake(np.random.default_rng(900 + i), i)) for i in range(800)])
    assert 0.2 < s2["regret_all"][0] < 1.9 < s2["regret_all_upper"][0]
    # Among the three priced moves the half-picked best (noise 3.75 a move) is a worse
    # pick than the search's own (noise 1.8), so the lower bound falls below 0.
    assert s2["regret_hint3"][0] < s2["regret_hint3_upper"][0]


def test_flips_and_bias(many: list[Any]) -> None:
    s = erc.summarise(many)
    # The first move is the best of three noisy stated EVs, so its stated EV is biased
    # up beyond the offset; the fixed move 0... the network's move here... is not.
    assert s["bias_pick"][0] == pytest.approx(OFFSET, abs=0.2)
    assert s["bias_first"][0] > OFFSET + 0.3
    assert 0 < s["flip_rate"][0] < 0.6
    # Moves the seeds flip between are closer in true EV than first and second overall.
    assert s["flip_gap_rms"] < s["top2_gap_rms"] * 1.2
    assert s["net_value"]["bias"][0] == pytest.approx(1.0, abs=0.3)


def test_validation_helpers() -> None:
    rng = np.random.default_rng(1)
    # Reliability: calibrated predictions give observed = predicted in every bin.
    pred = rng.random(40000)
    truth = (rng.random(40000) < pred).astype(float)
    for row in erc.reliability(pred, truth):
        assert abs(row["observed"] - row["predicted"]) < 4 * row["se"] + 0.005
    # Two samplers of the same target agree within their own noise (ratio near 1); a
    # shifted one does not.
    base = rng.normal(0, 1, 5000)
    runs = [base + rng.normal(0, 0.2, 5000) for _ in range(4)]
    same = erc.agreement(runs[0], runs[1], runs[2], runs[3])
    assert same["ratio"] == pytest.approx(1.0, abs=0.1)
    off = erc.agreement(runs[0], runs[1], runs[2] + 0.3, runs[3] + 0.3)
    assert off["ratio"] > 2.5 and off["excess_rms"] == pytest.approx(0.3, abs=0.03)
    assert erc.one_against_two(runs[2], runs[0], runs[1])["ratio"] == pytest.approx(1.0, abs=0.1)
    # The real layout's rank among samples of the same distribution is uniform.
    ranks = [erc.rank_of_truth(rng.normal(), rng.normal(size=50), rng) for _ in range(4000)]
    assert np.mean(ranks) == pytest.approx(0.5, abs=0.02)
    assert erc.rank_of_truth(0.0, np.zeros(10), rng) <= 1.0
    assert erc.root(-4.0) == -2.0


def test_groups_cover_the_positions(many: list[Any]) -> None:
    g = erc.groups(many)
    assert sum(len(g[k]) for k in g if k.startswith("stage")) == len(many)
    assert sum(len(g[k]) for k in g if k.startswith("stated gap")) == len(many)
    assert len(g["turn decisions"]) + len(g["call decisions"]) == len(many)
    text = erc.report_tables({k: erc.summarise(v[:60]) for k, v in list(g.items())[:3]})
    assert "3 priced: share" in text and "| all |" in text


def test_subset_on_a_run_with_no_positions_yet(tmp_path: Path) -> None:
    # 2026-12-10: `subset` ran before the big run had written a position and crashed on
    # the empty table (`IndexError: too many indices for array`).
    out = tmp_path / "big.json"
    erc.main(["subset", "--big", str(tmp_path), "--out", str(out)])
    assert '"pairs": 0' in out.read_text(encoding="utf-8")


def test_other_estimators_are_scored_on_the_same_benchmark() -> None:
    rng = np.random.default_rng(5)
    raw = [fake(rng, i) for i in range(400)]
    ps = [erc.Pos(d) for d in raw]
    # The true EV as another estimator: no error, every difference right.
    exact = [
        erc.with_estimate(p, np.tile(np.asarray(d["_true"]), (2, 1)))
        for p, d in zip(ps, raw, strict=True)
    ]
    s = erc.summarise(exact)
    # Noise-corrected: the mean square is 0 within the benchmark noise (about 0.3 here).
    assert abs(s["error_all"]["rms_total"]) ** 2 < 1.0
    assert s["share_hint3"]["share"] == pytest.approx(1.0, abs=0.1)
    # Each seed's first move is the estimator's own best of the listed moves.
    p, d = exact[0], raw[0]
    assert int(p.first[0]) == max(p.hint3, key=lambda m: d["_true"][m])
    # One play-out: its error is the play-out's spread, measured against a benchmark
    # it does not share layouts with.
    one = erc.summarise([erc.playout_estimate(p) for p in ps])
    assert one["error_all"]["rms_total"] == pytest.approx(SD_PLAY, rel=0.1)
    assert one["error_all"]["rms_seed_noise"] == pytest.approx(SD_PLAY, rel=0.1)
