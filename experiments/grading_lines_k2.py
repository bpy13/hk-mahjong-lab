"""Grade lines, reseed agreement and the trivial share for the app's one search (plan Task 46e).

    python experiments/grading_lines_k2.py --src runs/p13_mistakes_k2 --out runs/p13_grading

The owner, 2026-12-06: "stick with k2-n64 search for all" (expert bot, hint, review, EV). The app's
``hint``, ``review`` and ``grade`` run ``k2-n64-fast-full``: the network's top 2 moves plus the
move played, each priced on the same 64 play-outs; the best move is the highest mean of that
set. Reads a relabelling of Task 42's hands made by ``mine_mistakes.py stable --stable
k2-n64-fast-full`` (``score_all``: every legal move priced, with the same keyed play-outs a move
gets inside the app's search), restricts every decision to the app's set and derives the lines
by the rule of ``docs/study-results/grading-template.md`` §5.3 (:func:`gl.derive_lines`: great =
the search's noise, good / inaccuracy = what the top band exceeds on 10 % / 3 %, mistake = what
``medium`` exceeds on 3 %, rounded to the half point, each line at least 1.5x the one below).
Also: the share of decisions flagged trivial (forced or flat under the app's rule), how often the
grade word is the same when the decision is graded again on a new seed (the 1-in-20 ``repeat``
relabels, which carry every move's new EV), and the time a ``score_all`` label took.
Writes ``<out>/lines-k2.md`` and ``<out>/lines-k2.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("MJ_CORE", str(ROOT / "python")))

from mahjong.teach.grading import lines as gl  # noqa: E402
from mahjong.teach.grading.losses import WORDS, percentile  # noqa: E402

#: Weakest to strongest, as in Task 40's ladder (every rung but random).
BANDS = [
    "easy",
    "net-t5.92",
    "net-t4.47",
    "net-t3.07",
    "medium",
    "hard",
    "expert-old-belief",
    "expert-old",
    "stage",
    "net-h24",
    "net",
]
TOP_BAND, MEDIUM_BAND = "net", "medium"
STEP, RATIO = 0.5, 1.5
#: The app's trivial rule (`engine-settings.json`): every other scored move loses under
#: `flat_loss` points or within `flat_z` standard errors of 0.
FLAT_LOSS, FLAT_Z = 0.2, 1.96
#: Line sets the owner has seen: (e) is in the app today, (a) was Task 43b's first proposal.
KNOWN = {
    "(e) 0.5 / 2 / 6 / 9": (0.5, 2.0, 6.0, 9.0),
    "(a) 0.5 / 1 / 3.5 / 5.5": (0.5, 1.0, 3.5, 5.5),
}


def app_set(moves: list[dict[str, Any]], played: int, candidates: int) -> list[dict[str, Any]]:
    """The moves the app's search prices: the top ``candidates`` by the network's prior, and
    the played move forced in."""
    by_prior = sorted(moves, key=lambda m: -m["prior"])
    chosen = by_prior[:candidates]
    if all(m["action"] != played for m in chosen):
        chosen.append(next(m for m in moves if m["action"] == played))
    return chosen


def pair_se(moves: list[dict[str, Any]], a: int, b: int) -> tuple[float, bool]:
    """Standard error of the EV difference of moves ``a`` and ``b`` from a ``score_all`` label,
    whose ``loss_se`` pairs every move with the overall best (``moves[0]``): exact when one of
    them is that move, else the sum of the two (an upper bound)."""
    top = moves[0]["action"]
    by = {m["action"]: m for m in moves}
    if a == b:
        return 0.0, True
    if top == a:
        return float(by[b]["loss_se"]), True
    if top == b:
        return float(by[a]["loss_se"]), True
    return float(by[a]["loss_se"]) + float(by[b]["loss_se"]), False


def grade_as_app(moves: list[dict[str, Any]], played: int, candidates: int) -> dict[str, Any]:
    """One decision as the app grades it: ``best`` (highest EV of the app's set), ``loss`` of
    the played move (never below 0), its ``loss_se`` (and whether exact), ``flat``."""
    chosen = app_set(moves, played, candidates)
    best = max(chosen, key=lambda m: m["ev"])
    ev = {m["action"]: m["ev"] for m in chosen}
    loss = max(0.0, round(ev[best["action"]] - ev[played], 4))
    se, exact = pair_se(moves, best["action"], played)
    others = []
    for m in chosen:
        if m["action"] == best["action"]:
            continue
        lost = ev[best["action"]] - m["ev"]
        others.append((lost, pair_se(moves, best["action"], m["action"])[0]))
    flat = all(lost < FLAT_LOSS or lost <= FLAT_Z * s for lost, s in others)
    return {
        "best": best["action"],
        "loss": loss,
        "loss_se": se,
        "loss_se_exact": exact,
        "flat": flat,
        "scored": len(chosen),
    }


def read_src(src: Path, bands: list[str], candidates: int) -> list[dict[str, Any]]:
    """Every decision of ``src`` in the shape of :mod:`mahjong.teach.grading.lines`, graded as
    the app does; ``repeat`` carries the new-seed grade when the relabel stored its moves."""
    out: list[dict[str, Any]] = []
    for band in bands:
        path = src / f"decisions-{band}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["forced"]:
                    out.append({"band": band, "forced": True, "flat": False, "loss": 0.0})
                    continue
                g = grade_as_app(r["moves"], r["played"], candidates)
                d: dict[str, Any] = {
                    "band": band,
                    "game": r["game"],
                    "turn": r["turn"],
                    "rung_elo": r.get("rung_elo"),
                    "forced": False,
                    "played": r["played"],
                    "legal_count": r["legal_count"],
                    "seconds": r.get("seconds"),
                    **g,
                }
                rep = r.get("repeat")
                if rep and "moves" in rep:
                    d["repeat"] = grade_as_app(rep["moves"], r["played"], candidates)
                out.append(d)
    return out


def exceed_table(decisions: list[dict[str, Any]], shares=(0.10, 0.05, 0.03, 0.01)) -> dict:
    """Per band: the loss exceeded on each share of its graded decisions, the share graded
    best, and the search's noise (median 95 % half-width of a non-best move's exact loss)."""
    by = gl.losses_by_band(decisions)
    out = {}
    for b, ls in by.items():
        row = {str(s): gl.exceeded_on(ls, s) for s in shares}
        row["best_share"] = sum(1 for x in ls if x <= 0) / len(ls)
        hw = sorted(
            1.96 * d["loss_se"]
            for d in decisions
            if d["band"] == b and not gl.trivial(d) and d["loss"] > 0 and d["loss_se_exact"]
        )
        row["noise"] = percentile(hw, 50)
        row["graded"] = len(ls)
        out[b] = row
    return out


def trivial_table(decisions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for d in decisions:
        t = out.setdefault(d["band"], {"decisions": 0, "forced": 0, "flat": 0})
        t["decisions"] += 1
        if d.get("forced"):
            t["forced"] += 1
        elif d["flat"]:
            t["flat"] += 1
    for t in out.values():
        t["trivial_share"] = (t["forced"] + t["flat"]) / t["decisions"]
    return out


def word_table(decisions: list[dict[str, Any]], lines) -> dict[str, dict[str, float]]:
    return gl.word_shares(decisions, lines)


def repeat_agreement(decisions: list[dict[str, Any]], lines) -> dict[str, Any]:
    """Over relabelled graded decisions: the same word on the new seed, the same best move,
    and the same trivial flag (flat both times or neither)."""
    rows = [d for d in decisions if "repeat" in d and not gl.trivial(d)]
    if not rows:
        return {"checked": 0}
    same_word = sum(gl.word(d["repeat"]["loss"], lines) == gl.word(d["loss"], lines) for d in rows)
    same_best = sum(d["repeat"]["best"] == d["best"] for d in rows)
    flat_rows = [d for d in decisions if "repeat" in d and not d.get("forced")]
    same_flat = sum(d["repeat"]["flat"] == d["flat"] for d in flat_rows)
    return {
        "checked": len(rows),
        "same_word": same_word / len(rows),
        "same_best": same_best / len(rows),
        "same_flat": same_flat / len(flat_rows) if flat_rows else None,
    }


def exact_noise(decisions: list[dict[str, Any]]) -> float | None:
    hw = sorted(
        1.96 * d["loss_se"]
        for d in decisions
        if not gl.trivial(d) and d["loss"] > 0 and d["loss_se_exact"]
    )
    return percentile(hw, 50)


def analyse(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    """Everything the report shows."""
    graded = [d for d in decisions if not gl.trivial(d)]
    # The noise line uses exact paired errors only (the bound would overstate it).
    exact = [d for d in decisions if gl.trivial(d) or d["loss"] <= 0 or d["loss_se_exact"]]
    der = gl.derive_lines(exact, TOP_BAND, MEDIUM_BAND, ratio=RATIO, step=STEP)
    # Percentiles are over every graded decision; the noise over exact ones.
    by = gl.losses_by_band(decisions)
    raw = [
        max(0.2, exact_noise(decisions) or 0.0),
        gl.exceeded_on(by[TOP_BAND], 0.10),
        gl.exceeded_on(by[TOP_BAND], 0.03),
        gl.exceeded_on(by[MEDIUM_BAND], 0.03),
    ]
    rounded = [gl.round_to(x, STEP) for x in raw]
    lines = [gl.ceil_to(x, STEP) for x in gl.enforce_monotone(rounded, RATIO)]
    sets = {"derived " + " / ".join(f"{x:g}" for x in lines): tuple(lines), **KNOWN}
    secs = [d["seconds"] for d in decisions if d.get("seconds") is not None]
    secs.sort()
    exact_share = sum(1 for d in graded if d["loss_se_exact"]) / max(len(graded), 1)
    return {
        "decisions": len(decisions),
        "graded": len(graded),
        "lines": lines,
        "raw": raw,
        "noise": raw[0],
        "noise_all_exact_inputs": der["lines"],
        "exact_se_share": exact_share,
        "exceed": exceed_table(decisions),
        "trivial": trivial_table(decisions),
        "words": {name: word_table(decisions, ls) for name, ls in sets.items()},
        "repeat": {name: repeat_agreement(decisions, ls) for name, ls in sets.items()},
        "seconds": {
            "n": len(secs),
            "mean": sum(secs) / len(secs) if secs else None,
            "median": percentile(secs, 50) if secs else None,
            "p95": percentile(secs, 95) if secs else None,
        },
    }


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def _num(x: float | None, nd: int = 2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def markdown(res: dict[str, Any], src: str, candidates: int) -> str:
    o: list[str] = []
    o.append(f"## Lines for the app's search (`k{candidates}-n64-fast-full`, Task 46e)\n")
    o.append(
        f"Source `{src}`: {res['decisions']} decisions, {res['graded']} graded (not forced, not "
        f"flat under the app's rule). Every decision restricted to the network's top "
        f"{candidates} moves plus the move played; best = the highest mean of that set. Paired "
        f"errors are exact on {_pct(res['exact_se_share'])} of graded decisions (the rest "
        f"an upper bound; the noise uses exact ones only).\n"
    )
    o.append(
        "Rule (grading-template.md §5.3): "
        + " / ".join(_num(x) for x in res["raw"])
        + "; rounded to 0.5 and lifted to 1.5x the line below: **"
        + " / ".join(f"{x:g}" for x in res["lines"])
        + "**.\n"
    )
    o.append("| Band | Elo | Graded | Best (loss 0) | 10 % | 5 % | 3 % | 1 % | noise |")
    o.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    elo = {}
    for b in BANDS:
        e = res["exceed"].get(b)
        if not e:
            continue
        o.append(
            f"| {b} | {elo.get(b, '')} | {e['graded']} | {_pct(e['best_share'])} | "
            f"{_num(e['0.1'])} | {_num(e['0.05'])} | {_num(e['0.03'])} | {_num(e['0.01'])} | "
            f"{_num(e['noise'], 3)} |"
        )
    o.append("")
    o.append("Trivial decisions (forced, or flat under the app's rule on the scored set):\n")
    o.append("| Band | Decisions | Forced | Flat | Trivial |")
    o.append("|---|---:|---:|---:|---:|")
    for b in BANDS:
        t = res["trivial"].get(b)
        if not t:
            continue
        o.append(
            f"| {b} | {t['decisions']} | {_pct(t['forced'] / t['decisions'])} | "
            f"{_pct(t['flat'] / t['decisions'])} | {_pct(t['trivial_share'])} |"
        )
    o.append("")
    for name, words in res["words"].items():
        o.append(f"Word shares over graded decisions, {name}:\n")
        o.append("| Band | " + " | ".join(WORDS) + " |")
        o.append("|---|" + "---:|" * len(WORDS))
        for b in BANDS:
            w = words.get(b)
            if not w:
                continue
            o.append(f"| {b} | " + " | ".join(_pct(w[x]) for x in WORDS) + " |")
        o.append("")
    o.append("Repeatability (the same decision graded again on a new seed; graded decisions):\n")
    o.append("| Lines | Checked | Same word | Same best move | Same trivial flag |")
    o.append("|---|---:|---:|---:|---:|")
    for name, r in res["repeat"].items():
        o.append(
            f"| {name} | {r['checked']} | {_pct(r.get('same_word'))} | "
            f"{_pct(r.get('same_best'))} | {_pct(r.get('same_flat'))} |"
        )
    o.append("")
    s = res["seconds"]
    o.append(
        f"Label time (`score_all`, every legal move priced, one thread, beside other jobs): "
        f"mean {_num(s['mean'])} s, median {_num(s['median'])} s, 95th percentile "
        f"{_num(s['p95'])} s over {s['n']} decisions. The app prices {candidates}-3 moves, "
        f"so a graded decision costs less.\n"
    )
    return "\n".join(o)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--src", default="runs/p13_mistakes_k2")
    p.add_argument("--out", default="runs/p13_grading")
    p.add_argument("--candidates", type=int, default=2)
    p.add_argument("--bands", help="comma list (default: every band of the ladder but random)")
    args = p.parse_args()
    src = Path(args.src)
    src = src if src.is_absolute() else ROOT / src
    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    bands = [b.strip() for b in args.bands.split(",")] if args.bands else BANDS
    decisions = read_src(src, bands, args.candidates)
    if not decisions:
        sys.exit(f"no decisions under {src}")
    res = analyse(decisions)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lines-k2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    text = markdown(res, args.src, args.candidates)
    (out / "lines-k2.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
