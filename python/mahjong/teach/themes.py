"""Puzzle themes of a solved mahjong decision (plan Task 44).

A port of ``themeOf`` and the ``waits`` / ``discard`` category rules in hk-games
``app/scripts/make-mahjong-drills.mjs`` (read-only source), so the lab and the app's pool
name the same theme for the same position. The input is a hint of the app engine
(``mahjong_app_api.MahjongApi.hint_with_samples``, shape in ``crates/app-api/README.md``):
``moves`` (each with ``action`` and ``reasons``), ``danger.threat`` and ``discards``.
``a`` and ``b`` are the two moves compared: the pick and the second best. By default they are
the hint's first two moves, as in the app.
"""

from __future__ import annotations

from typing import Any

#: Theme keys (``skill``) and the prompt each carries, as in the app's drills.
PROMPTS = {
    "skill.mj_claim_or_not": "drill.mj_claim_or_pass",
    "skill.mj_defence": "drill.mj_is_safe",
    "skill.mj_wait_shape": "drill.mj_count_waits",
    "skill.mj_reach_faan": "drill.mj_which_tile",
    "skill.mj_honours": "drill.mj_which_tile",
    "skill.mj_efficient_discards": "drill.mj_which_tile",
    "skill.mj_mixed": "drill.mj_which_tile",
}
THEMES = list(PROMPTS)

HONOURS = {"E", "S", "W", "N", "Wh", "G", "R"}


def _has(move: dict[str, Any], key: str) -> bool:
    return bool(any(r["key"] == key for r in move.get("reasons", [])))


def _arg(move: dict[str, Any], key: str, name: str) -> Any:
    for r in move.get("reasons", []):
        if r["key"] == key:
            return (r.get("args") or {}).get(name)
    return None


def _is_discard(move: dict[str, Any]) -> bool:
    return bool(move["action"]["type"] == "action.discard")


def _max_threat(hint: dict[str, Any], seat: int = 0) -> float:
    """The largest threat of an opponent of ``seat`` (the app's drills always ask seat 0)."""
    return float(max(t for s, t in enumerate(hint["danger"]["threat"]) if s != seat))


def _row(hint: dict[str, Any], move: dict[str, Any]) -> dict[str, Any] | None:
    for d in hint.get("discards", []):
        if d["tile"] == move["action"].get("tile"):
            return dict(d)
    return None


def accepts_waits(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """``CATEGORIES.waits.accept``: the best discard leaves a hand ready for the minimum faan
    with at least 4 waits, and at least 2 more than the runner-up's."""
    if not (_is_discard(a) and _is_discard(b)):
        return False
    w = _arg(a, "reason.ready_for_faan", "waits")
    if not isinstance(w, (int, float)) or w < 4:
        return False
    wb = _arg(b, "reason.ready_for_faan", "waits")
    return wb is None or w - wb >= 2


def accepts_discard(
    hint: dict[str, Any], a: dict[str, Any], b: dict[str, Any], seat: int = 0
) -> bool:
    """``CATEGORIES.discard.accept``: nobody is a threat, the hand is not ready, and the best
    discard wins on shanten or waits."""
    return (
        _is_discard(a)
        and _is_discard(b)
        and hint["progress"]["shanten"] >= 1
        and _max_threat(hint, seat) < 0.25
        and (_has(a, "reason.best_shanten") or _has(a, "reason.more_waits"))
    )


def theme_of(
    hint: dict[str, Any],
    phase: str,
    a: dict[str, Any] | None = None,
    b: dict[str, Any] | None = None,
    seat: int = 0,
) -> str | None:
    """The theme key of a solved decision, or ``None`` when it is not worth a puzzle (the
    pick or the second best is a win)."""
    moves = hint["moves"]
    if a is None or b is None:
        if len(moves) < 2:
            return None
        a, b = moves[0], moves[1]
    if phase == "claim":
        return "skill.mj_claim_or_not"
    if (
        a["action"]["type"] == "action.self_drawn_win"
        or b["action"]["type"] == "action.self_drawn_win"
    ):
        return None
    if not (_is_discard(a) and _is_discard(b)):
        return "skill.mj_mixed"  # a kong against a discard
    ra, rb = _row(hint, a), _row(hint, b)
    if (
        _max_threat(hint, seat) >= 0.4
        and ra
        and rb
        and ra["danger"] < rb["danger"]
        and rb["danger"] >= 0.05
        and ra["danger"] <= rb["danger"] / 2
    ):
        return "skill.mj_defence"
    if accepts_waits(a, b):
        return "skill.mj_wait_shape"
    if _has(a, "reason.keeps_faan_path") and _has(b, "reason.breaks_faan_path"):
        return "skill.mj_reach_faan"
    if (a["action"].get("tile") in HONOURS) != (b["action"].get("tile") in HONOURS):
        return "skill.mj_honours"
    if accepts_discard(hint, a, b, seat):
        return "skill.mj_efficient_discards"
    return "skill.mj_mixed"
