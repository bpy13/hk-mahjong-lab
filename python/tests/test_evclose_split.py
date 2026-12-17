"""The one split of the benchmark's positions for closeness to the answer key.

Anything fitted or chosen for closeness is fitted on the tuning half; pass-mark figures come from
the held-out half only. The split was made once, before any such fitting, so it must not change.
"""

import json
from pathlib import Path

SPLIT = Path(__file__).resolve().parents[2] / "experiments" / "evclose_split.json"
STAGES = ("early", "middle", "late")


def test_the_two_halves_share_no_position_and_are_balanced_by_stage() -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    sizes = {st: (len(split["tuning"][st]), len(split["held_out"][st])) for st in STAGES}
    assert sizes == {"early": (27, 26), "middle": (33, 33), "late": (43, 43)}
    tuning = {i for st in STAGES for i in split["tuning"][st]}
    held = {i for st in STAGES for i in split["held_out"][st]}
    assert not tuning & held
    assert len(tuning) + len(held) == 205


def test_the_split_is_the_one_made_on_17_december() -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    assert split["seed"] == 20261217
    assert split["tuning"]["early"][:5] == [128, 180, 229, 285, 300]
    assert all(
        ids == sorted(ids) for part in ("tuning", "held_out") for ids in split[part].values()
    )
