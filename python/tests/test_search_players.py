"""Task 42c driver: the specs and the head-to-head arithmetic (no matches played)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
import search_players as sp  # noqa: E402


def test_steady_spec_uses_distilled_head_at_depth_4():
    assert "path=runs/p13_distill/value-distilled.mjnn" in sp.STEADY["spec"]
    assert "leaf=value,depth=4" in sp.STEADY["spec"]
    assert "samples=64" in sp.STEADY["spec"]
    assert "samples=128" in sp.STRONG["spec"] and "leaf=value" not in sp.STRONG["spec"]


def test_h2h_difference_is_steady_minus_strong(tmp_path, monkeypatch):
    monkeypatch.setattr(sp.esb, "OUT", tmp_path)
    monkeypatch.setattr(sp, "OUT", tmp_path)
    folder = tmp_path / "matches" / "h2h" / sp.H2H
    folder.mkdir(parents=True)
    # One wall, one rotation: agents 0 and 2 (steady) win 10 and 6, agents 1 and 3 lose 8 and 8.
    hand = {"wall": 0, "seating": [0, 1, 2, 3], "deltas": [10, -8, 6, -8]}
    (folder / "block_000.json").write_text(json.dumps({"hands": [hand], "seconds": 4.0}))
    d, secs = sp.h2h_blocks(1)
    assert list(d) == [8.0 - (-8.0)] and secs == 4.0
