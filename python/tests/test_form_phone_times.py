"""The reader of the whole-hand form's phone times, on made-up hands with a known answer."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "form_phone_times", ROOT / "experiments" / "form_phone_times.py"
)
times = importlib.util.module_from_spec(spec)
spec.loader.exec_module(times)

LOAD = 1.5  # the made-up PC reads the unit check this much slower than a quiet one
LINES = ((30.0, 6.0), (20.0, 5.0), (40.0, 14.0))  # each stretch's start and cost a decision


def hand(number, counts, passes=2):
    """A hand with these many decisions in the three stretches, after two early ones, whose
    passes take what `LINES` says in phone seconds."""
    decisions = [{"actions": k, "stretch": None, "figures": [0.0]} for k in range(2)]
    runs = []
    for s, n in enumerate(counts):
        first = len(decisions)
        decisions += [{"actions": first + k, "stretch": s, "figures": [0.0]} for k in range(n)]
        if n:
            start, slope = LINES[s]
            node = (start + slope * n) * LOAD / times.PHONE / passes
            runs += [
                {
                    "stretch": s,
                    "number": p,
                    "s": node,
                    "cpu_s": node,
                    "steps": [[first + k, 0.0, 0.0, 1] for k in range(n)],
                }
                for p in range(passes)
            ]
    check = [LOAD * times.QUIET_MS, 1.0]
    return {
        "id": number,
        "decisions": decisions,
        "passes": runs,
        "join_s": 0.5 * LOAD / times.PHONE,
        "join_cpu_s": 0.5 * LOAD / times.PHONE,
        "units": [check, [9 * LOAD * times.QUIET_MS, 1.0], check],
    }


def test_the_long_hand_is_read_off_the_lines():
    rows = [hand(k, c) for k, c in enumerate([(3, 4, 6), (5, 3, 0), (4, 0, 0), (6, 5, 9)])]
    n, t, rest = times.table(rows)
    assert n.tolist() == [[3, 4, 6], [5, 3, 0], [4, 0, 0], [6, 5, 9]]
    # A hand without a decision in a stretch has no part in that stretch's line.
    assert np.allclose(times.lines(n, t), LINES)
    want = sum(a + b * x for (a, b), x in zip(LINES, times.LONG, strict=True)) + 0.5
    assert times.long_hand(n, t, rest) == pytest.approx(want)
    for how, factor in (("run", 1.0), ("processor", 1.0), ("plain", LOAD)):
        assert times.long_hand(*times.table(rows, how)) == pytest.approx(want * factor)


def test_a_decision_waits_for_its_slowest_pass():
    row = hand(0, (1, 0, 0), passes=3)
    for p, phone in zip(row["passes"], (4.0, 10.0, 6.0), strict=True):
        p["steps"][0][1] = phone * LOAD / times.PHONE
    waited, end = times.waits(row)
    assert waited == [(0, pytest.approx(10.0))]
    # It is the hand's last decision: one gap between decisions later the hand ends.
    assert end == pytest.approx(10.0 - times.HAND_S / times.DECISIONS)


def test_two_runs_figures_are_compared_where_both_have_them(tmp_path, capsys):
    ours, theirs = hand(7, (2, 0, 1)), hand(7, (2, 0, 1))
    for d in theirs["decisions"]:
        d["figures"] = [2.0]
    late = theirs["decisions"][-1]
    del late["figures"]
    late["error"] = "nothing was read here"
    (tmp_path / "hand-00007.json").write_text(json.dumps(theirs), "utf-8")
    times.native([ours], [tmp_path])
    said = capsys.readouterr().out
    assert "early 2.000 (level -2.00, 2 decisions)" in said
    assert "24 to 35 discards 2.000 (level -2.00, 2 decisions)" in said
    assert "36 to 47 discards no decision; 48 on no decision" in said
    assert "1 decisions have figures in one run only" in said
