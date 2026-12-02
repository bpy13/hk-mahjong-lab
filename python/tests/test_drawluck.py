"""Draw luck (plan 2026-11-16 Task 40b): the alternatives a draw could have brought, their
luck terms, the comparison with play-outs and the page's API."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from mahjong import drawluck
from mahjong._core import HkState
from mahjong.hk import tile_text

HAVE_NETS = Path(drawluck.NET).exists() and Path(drawluck.CKPT).exists()
needs_nets = pytest.mark.skipif(not HAVE_NETS, reason="runs/luckless48 networks not here")


def test_ranked_shares_ties_and_spearman() -> None:
    assert drawluck.ranked({1: 5.0, 2: 7.0, 3: 5.0, 4: 1.0}) == {2: 1, 1: 2, 3: 2, 4: 4}
    assert drawluck.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert drawluck.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(drawluck.spearman([1, 2], [1, 2]))


def test_luck_table_sums_to_zero_and_ranks() -> None:
    """Count-weighted luck over the alternatives is 0 for every value, on any numbers."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        tiles = sorted(rng.choice(34, size=int(rng.integers(2, 34)), replace=False).tolist())
        count = {t: int(rng.integers(1, 5)) for t in tiles}
        value = {m: {t: float(rng.normal(0, 10)) for t in tiles} for m in drawluck.METHODS}
        drawn = tiles[int(rng.integers(len(tiles)))]
        table = drawluck.luck_table(tiles, count, value, drawn)
        for m in drawluck.METHODS:
            assert drawluck.check_luck_sum(table, m) == pytest.approx(0.0, abs=1e-9)
            best = max(tiles, key=lambda t: value[m][t])
            assert next(r for r in table["rows"] if r["tile"] == best)[f"rank_{m}"] == 1
        assert sum(r["actual"] for r in table["rows"]) == 1


def test_draw_pool_puts_the_drawn_tile_back() -> None:
    s = HkState(11)
    s.apply(s.legal_actions()[0])  # the dealer discards; the next seat draws
    while not drawluck.is_draw(s):
        s.apply(s.legal_actions()[0])
    p = s.current_player()
    obs = s.observation(p)
    pool = drawluck.draw_pool(s)
    assert pool[obs["last_drawn"]] == obs["unseen"][obs["last_drawn"]] + 1
    assert sum(pool) == sum(obs["unseen"]) + 1
    for t in range(34):
        alt = s.with_drawn(t)
        assert (alt is not None) == (pool[t] > 0)
        if alt is not None:
            assert alt.observation(p)["last_drawn"] == t
            assert alt.current_player() == p


def test_compare_on_known_points() -> None:
    """Values equal to the play-out means agree perfectly; an offset is bias, not luck error."""
    # Every value the module knows (``distilled`` joins when its file exists): oracle offset by 5.
    rows = [
        {"tile": t, "count": c}
        | {f"value_{m}": v + (5.0 if m == "oracle" else 0.0) for m in drawluck.METHODS}
        for t, c, v in [(0, 4, 3.0), (1, 2, 1.0), (2, 1, -2.0)]
    ]
    tiles = [r["tile"] for r in rows]
    table = drawluck.luck_table(
        tiles,
        {r["tile"]: r["count"] for r in rows},
        {m: {r["tile"]: r[f"value_{m}"] for r in rows} for m in drawluck.METHODS},
        drawn=1,
    )
    pts = {0: [2, 4, 2, 4], 1: [0, 2, 0, 2], 2: [-3, -1, -3, -1]}
    res = drawluck.compare(table, pts)
    assert res["methods"]["policy"]["spearman"] == pytest.approx(1.0)
    assert math.isnan(res["methods"]["policy"]["mae"])  # a preference score, not points
    assert res["methods"]["oracle"]["bias"] == pytest.approx(5.0)
    assert res["methods"]["oracle"]["luck_mae"] == pytest.approx(0.0)
    assert res["actual"]["po_rank"] == 2


@needs_nets
def test_luck_sums_to_zero_on_real_draws() -> None:
    """Both values on real draws of a network hand: luck averages 0 over the alternatives,
    and the real tile is one of them."""
    hand = drawluck.new_hand(5)
    states = hand.states()
    draws = [s for s in states if drawluck.is_draw(s)]
    assert len(draws) > 10
    for s in draws[:: max(1, len(draws) // 3)][:3]:
        luck = drawluck.draw_luck(s, k=4)
        for m in drawluck.METHODS:
            assert drawluck.check_luck_sum(luck, m) == pytest.approx(0.0, abs=1e-9)
            assert all(math.isfinite(r[f"value_{m}"]) for r in luck["rows"])
        assert sum(r["count"] for r in luck["rows"]) == luck["pool"]
        assert [r["tile"] for r in luck["rows"] if r["actual"]] == [luck["drawn"]["tile"]]


@needs_nets
def test_start_luck_and_playouts_run() -> None:
    hand = drawluck.new_hand(2)
    states = hand.states()
    start = drawluck.start_luck(states[0], n=8, k=2)
    assert start["of"] == 9 and len(start["samples"]) == 8
    assert 1 <= start["oracle"]["rank"] <= 9 and "policy" not in start
    s = next(s for s in states if drawluck.is_draw(s))
    luck = drawluck.draw_luck(s, k=2)
    pts = drawluck.playout_points(s, [r["tile"] for r in luck["rows"]][:3], n=2, seed=1)
    assert all(len(p) == 2 for p in pts.values())


@needs_nets
def test_page_api() -> None:
    from fastapi.testclient import TestClient
    from mahjong.server.drawluck_app import app

    c = TestClient(app)
    assert "摸牌運氣" in c.get("/").text
    sprite = c.get("/tiles.svg")
    assert sprite.headers["content-type"].startswith("image/svg+xml")
    assert all(f'id="t{t}"' in sprite.text for t in range(42))
    h = c.post("/api/hand", json={"seed": 3}).json()
    i = next(n for n, st in enumerate(h["steps"]) if st["draw"])
    step = c.get(f"/api/hand/{h['id']}/step/{i}").json()
    assert step["luck"]["drawn"]["tile"] == h["steps"][i]["drawn"]["tile"]
    # Task 40c: tile indices beside the text, for the pictures.
    seat = step["board"]["seats"][h["steps"][i]["seat"]]
    assert h["steps"][i]["drawn"]["tile"] in [t["tile"] for t in seat["hand"]]
    assert all(set(s) >= {"bonus_tiles", "river_all"} for s in step["board"]["seats"])
    assert c.post(f"/api/hand/{h['id']}/step/{i}/playouts?n=7").status_code == 400
    assert c.post("/api/hand", json={"ladder": "5:3"}).json()["source"]["kind"] == "ladder"


@needs_nets
def test_action_tile() -> None:
    """The tile a history line shows (Task 40c): discards, kongs and chows from the code,
    claims on a discard from the claim; none for pass and self-drawn win."""
    from mahjong._core import action_text

    for code in [*range(34), *range(35, 103), *range(107, 134)]:
        assert tile_text(drawluck.action_tile(HkState(1), code)) == action_text(code).split()[-1]
    assert drawluck.action_tile(HkState(1), 103) is None
    assert drawluck.action_tile(HkState(1), 34) is None
    hand = drawluck.new_hand(1, None, None)
    states = hand.states()
    claims = [(s, a) for s, a in zip(states, hand.actions, strict=False) if a in (104, 105, 106)]
    assert claims
    for s, a in claims:
        assert drawluck.action_tile(s, a) == s.observation(0)["claim"][0]


def test_study_stats_on_synthetic_draws() -> None:
    """The study's corrected correlation is near 1 when the value is the true mean and the
    play-outs are noise around it."""
    path = Path(__file__).resolve().parents[2] / "experiments" / "draw_luck_study.py"
    spec = importlib.util.spec_from_file_location("draw_luck_study", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["draw_luck_study"] = mod
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(0)
    recs = []
    for _ in range(150):
        true = rng.normal(0, 3, size=20)
        recs.append(
            {
                "wall": 80,
                "alts": [
                    {
                        "count": 3,
                        "policy": float(t),
                        "head": float(t),
                        "oracle": float(t) + 2,
                        "points": (t + rng.normal(0, 16, size=32)).tolist(),
                    }
                    for t in true
                ],
            }
        )
    st = mod.stats(recs, "head")
    assert st["pooled_r"] < 0.9  # the noisy reference hides the agreement...
    assert st["pooled_r_corrected"] == pytest.approx(1.0, abs=0.1)  # ...the correction finds it
    assert mod.stats(recs, "oracle")["bias"] == pytest.approx(2.0, abs=0.3)


def test_page_rank_by_orders_and_ranks() -> None:
    """Task 40d: the page's `orderRows` sorts by policy, oracle or play-out mean and re-ranks."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    html = (Path(__file__).parents[1] / "mahjong" / "server" / "drawluck.html").read_text(
        encoding="utf-8"
    )
    code = html.split("// ORDER-BEGIN")[1].split("// ORDER-END")[0]
    rows = [
        {"tile": 1, "value_policy": 3.0, "value_oracle": 1.0, "actual": False},
        {"tile": 2, "value_policy": 2.0, "value_oracle": 5.0, "actual": True},
        {"tile": 3, "value_policy": 1.0, "value_oracle": 5.0, "actual": False},
    ]
    po = {1: {"po_mean": 0.0}, 2: {"po_mean": 9.0}, 3: {"po_mean": 4.0}}
    js = (
        code
        + f"const rows={json.dumps(rows)}, po={json.dumps(po)};"
        + "const o=(k,p)=>orderRows(rows,k,p).map(r=>[r.tile,r.shown_rank]);"
        + "const r=[o('policy',null),o('oracle',null),o('po',po),o('po',null),o('distilled',null)];"
        + "console.log(JSON.stringify(r));"
    )
    out = subprocess.run([node, "-e", js], capture_output=True, text=True, check=True).stdout
    head, oracle, playout, fallback, missing = json.loads(out)
    assert head == [[1, 1], [2, 2], [3, 3]]
    assert oracle == [[2, 1], [3, 1], [1, 3]]  # tie shares rank 1, then rank 3
    assert playout == [[2, 1], [3, 2], [1, 3]]
    assert fallback == head  # no play-outs and no distilled value in these rows: policy
    assert missing == head
    assert 'let RANKBY = "distilled"' in html  # Task 40g: distilled is the default ranking
    assert html.index("  distilled:") < html.index("  policy:")  # and the first number shown


def test_percentile_counts_ties_half() -> None:
    v = {0: 1.0, 1: 2.0, 2: 2.0, 3: 3.0}
    c = {0: 1, 1: 1, 2: 2, 3: 1}
    # the tile itself counts as a tie with itself: half of its own chance
    assert drawluck.percentile(v, c, 3) == pytest.approx(100 * 4.5 / 5)
    assert drawluck.percentile(v, c, 0) == pytest.approx(100 * 0.5 / 5)
    assert drawluck.percentile(v, c, 1) == pytest.approx(100 * (1 + 0.5 * 3) / 5)


@needs_nets
def test_policy_scores_on_real_draws() -> None:
    """Task 40f: the policy is a distribution over the legal moves, and the keep score is
    one minus the probability of discarding the drawn tile (a win scores above every other)."""
    states = drawluck.new_hand(5).states()
    draws = [s for s in states if drawluck.is_draw(s)][:6]
    p = drawluck.policy_probs(draws)
    assert p.shape == (6, 134)
    assert np.allclose(p.sum(1), 1.0)
    for s, row in zip(draws, p, strict=True):
        assert {i for i in range(134) if row[i] > 0} == set(s.legal_actions())
    tiles = [s.observation(s.current_player())["last_drawn"] for s in draws]
    sc = drawluck.keep_scores(draws, tiles)
    for i, t in enumerate(tiles):
        if p[i, 34] == 0:
            assert sc["keep"][i] == pytest.approx(1.0 - p[i, t])
            assert 0.0 <= sc["keep"][i] <= 1.0
        else:
            assert sc["keep"][i] > drawluck.WIN_SCORE
    luck = drawluck.draw_luck(draws[0], k=2)
    assert luck["rows"][0][f"rank_{drawluck.METHODS[0]}"] == 1  # best first
    first = "distilled" if "distilled" in drawluck.POINT_METHODS else "policy"
    assert drawluck.METHODS[0] == first
    assert 0 <= luck["actual"]["policy"]["percentile"] <= 100
