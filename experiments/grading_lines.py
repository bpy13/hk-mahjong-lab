"""Grade lines, the trivial flag and accuracy for mahjong (plan Task 43b).

    python experiments/grading_lines.py report --src <stable relabelling> --out runs/p13_grading

Reads Task 42's stable relabelling (``decisions-<band>.jsonl``: the stronger bot's pick in
``best``, every move's EV from the stable search ``k3-n64-fast-d4`` with the distilled value
head) and the common pool of Task 42b (``cross.jsonl``: every app bot's pick on the same 4,400
positions). The owner's rule (2026-12-05, 2026-12-06): the best move shown is the stronger bot's
pick; the loss is the stable EV of that pick minus the stable EV of the move played, never
below 0 (a played move at or above the pick is "Best" alongside the pick). Every EV comes from
the stable search. The game-agnostic rules (trivial, the line rule, accuracy) are
:mod:`mahjong.teach.grading.lines` and :mod:`mahjong.teach.grading.accuracy`; this driver
turns the mahjong files into that shape, derives the lines under the owner's rule and, for
comparison, under the loss against the stable search's own best (``stable_loss``), and
compares the bands on the common pool and by the loss divided by the position's stake
(``docs/study-results/mistakes.md`` §2.4-2.5). Writes ``lines.md``, ``lines.json`` and the
``trivial`` / ``lines`` / ``accuracy_s`` keys of ``proposal.json`` (the rating keys are Task 43's).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("MJ_CORE", str(ROOT / "python")))

from mahjong.teach.grading import accuracy as acc  # noqa: E402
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
#: The eight app bots whose picks ``cross.jsonl`` records (weakest to strongest).
APP_BOTS = ["easy", "medium", "hard", "expert-old-belief", "expert-old", "stage", "net-h24", "net"]
#: Today's lines in the app (points a hand): great, good, inaccuracy, mistake.
TODAY = (0.3, 1.0, 3.0, 8.0)
TOP_BAND, MEDIUM_BAND = "net", "medium"
#: Lines are rounded to the half point, as big2's are (players see round numbers).
STEP = 0.5
RATIO = 1.5
LOSSES = ("rule", "stable")  # the owner's rule; the stable search's own best (the comparison)


def rule_loss(signed: float) -> float:
    """The owner's rule: the loss against the stronger bot's pick, never below 0."""
    return max(0.0, float(signed))


def to_best(moves: list[dict[str, Any]]) -> dict[int, float]:
    """Stable loss of every scored move against the stable search's own best (>= 0)."""
    top = max(m["ev"] for m in moves)
    return {m["action"]: top - m["ev"] for m in moves}


def random_loss(moves: list[dict[str, Any]]) -> float:
    """What the position puts at stake: the mean stable loss of a legal move picked at random
    against the stable best (``mistakes.md`` §2.2)."""
    tb = to_best(moves)
    return sum(tb.values()) / len(tb)


def slim(r: dict[str, Any], keep_evs: bool = False) -> dict[str, Any]:
    """One relabelled decision in the shape of :mod:`mahjong.teach.grading.lines`, with both
    losses: ``loss`` is the owner's rule, ``stable_loss`` the loss against the stable best.
    ``loss_se`` is the stable search's own noise on the played move (the paired error of its EV
    against the stable best's); ``pair_se_bound`` is the file's error of the played move
    against the pick, which is only an upper bound (the sum of two errors) when neither move is
    the stable best, so it overstates the noise by about half."""
    by = {m["action"]: m for m in r["moves"]}
    out: dict[str, Any] = {
        "band": r["band"],
        "game": r["game"],
        "deal_id": r["deal_id"],
        "seat": r["seat"],
        "turn": r["turn"],
        "rung_elo": r.get("rung_elo"),
        "forced": bool(r["forced"]),
        "flat": bool(r["flat"]),
        "played": r["played"],
        "best": r["best"],
        "loss": rule_loss(r["loss"]),
        "loss_se": float(by[r["played"]]["loss_se"]),
        "pair_se_bound": float(r["loss_se"]),
        "stable_loss": float(r["stable_loss"]),
        "random_loss": random_loss(r["moves"]),
        "moves": [],
    }
    for key in ("repeat", "uniform"):
        if key in r:
            out[key] = {"loss": rule_loss(r[key]["loss"])}
    if keep_evs:
        out["ev"] = {m["action"]: m["ev"] for m in r["moves"]}
    return out


def read_band(src: Path, band: str, want: set[tuple[str, int]]) -> list[dict[str, Any]]:
    """The slim decisions of one band; EVs kept for the common-pool positions ``want``."""
    out = []
    with (src / f"decisions-{band}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["forced"]:
                out.append({"band": band, "forced": True, "flat": False, "loss": 0.0})
                continue
            out.append(slim(r, (r["game"], r["turn"]) in want))
    return out


def as_loss(decisions: list[dict[str, Any]], which: str) -> list[dict[str, Any]]:
    """The decisions with ``loss`` set to the owner's rule (``rule``) or to the loss against the
    stable best (``stable``); ``loss_se`` is the stable search's own noise either way."""
    if which == "rule":
        return decisions
    out = []
    for d in decisions:
        if d.get("forced"):
            out.append(d)
            continue
        e = dict(d)
        e["loss"] = d["stable_loss"]
        out.append(e)
    return out


def boot_mean(values: list[float], n: int = 400, seed: int = 0) -> tuple[float, float]:
    """95 % percentile range of the mean over ``values`` resampled with replacement."""
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        means.append(sum(values[rng.randrange(len(values))] for _ in values) / len(values))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def boot_ratio(
    groups: list[tuple[float, float]], n: int = 400, seed: int = 0
) -> tuple[float, float]:
    """95 % range of ``sum(num) / sum(den)`` over groups (a hand's decisions move together)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        pick = [groups[rng.randrange(len(groups))] for _ in groups]
        den = sum(d for _, d in pick)
        out.append(sum(x for x, _ in pick) / den if den else float("nan"))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n) - 1]


def trivial_table(decisions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per band: decisions, the share forced, flat and trivial, graded decisions."""
    out: dict[str, dict[str, Any]] = {}
    for d in decisions:
        t = out.setdefault(
            d["band"], {"decisions": 0, "forced": 0, "flat": 0, "graded": 0, "rung_elo": None}
        )
        t["decisions"] += 1
        t["rung_elo"] = d.get("rung_elo", t["rung_elo"])
        if d.get("forced"):
            t["forced"] += 1
        elif d["flat"]:
            t["flat"] += 1
        else:
            t["graded"] += 1
    for t in out.values():
        n = t["decisions"]
        t["forced_share"] = t["forced"] / n
        t["flat_share"] = t["flat"] / n
        t["trivial_share"] = (t["forced"] + t["flat"]) / n
    return out


def exceed_table(decisions: list[dict[str, Any]], shares=(0.10, 0.05, 0.03, 0.01)) -> dict:
    """Per band: the loss exceeded on each share of its graded decisions, and the noise."""
    by = gl.losses_by_band(decisions)
    out = {}
    for b, ls in by.items():
        out[b] = {str(s): gl.exceeded_on(ls, s) for s in shares}
        out[b]["best_share"] = sum(1 for x in ls if x <= 0) / len(ls)
        hw = sorted(
            1.96 * d["loss_se"]
            for d in decisions
            if d["band"] == b and not gl.trivial(d) and d["loss"] > 0
        )
        out[b]["noise"] = percentile(hw, 50)
        bound = sorted(
            1.96 * d["pair_se_bound"]
            for d in decisions
            if d["band"] == b and not gl.trivial(d) and d["loss"] > 0 and "pair_se_bound" in d
        )
        out[b]["noise_bound"] = percentile(bound, 50)
    return out


def noise_bound(decisions: list[dict[str, Any]]) -> float | None:
    """Median 95 % half-width of the file's paired error against the pick (an upper bound)."""
    hw = sorted(
        1.96 * d["pair_se_bound"]
        for d in decisions
        if not gl.trivial(d) and d["loss"] > 0 and "pair_se_bound" in d
    )
    return percentile(hw, 50)


def pooled_words(decisions: list[dict[str, Any]], lines) -> dict[str, float]:
    """Word shares over every band's graded decisions pooled."""
    counts = dict.fromkeys(WORDS, 0)
    n = 0
    for d in decisions:
        if not gl.trivial(d):
            counts[gl.word(float(d["loss"]), lines)] += 1
            n += 1
    return {w: c / max(n, 1) for w, c in counts.items()}


def alternative(decisions: list[dict[str, Any]], **kw) -> dict[str, Any]:
    """Another line set from :func:`gl.derive_lines` with its pooled shares and repeatability."""
    der = gl.derive_lines(decisions, TOP_BAND, MEDIUM_BAND, **{"ratio": RATIO, "step": STEP, **kw})
    lines = [round(x, 6) for x in der["lines"]]
    return {
        "lines": lines,
        "words": pooled_words(decisions, lines),
        "repeat": gl.same_word_share(decisions, lines),
    }


def stake_table(decisions: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per band on its own positions: mean loss, the loss divided by the position's stake
    (ratio of sums, 95 % range by resampling hands) and the stake itself."""
    out = {}
    for b in BANDS:
        rows = [d for d in decisions if d["band"] == b and not gl.trivial(d)]
        if not rows:
            continue
        games: dict[str, list[float]] = {}
        for d in rows:
            g = games.setdefault(d["game"], [0.0, 0.0])
            g[0] += d["loss"]
            g[1] += d["random_loss"]
        groups = [(a, c) for a, c in games.values()]
        lo, hi = boot_ratio(groups)
        mean_loss = sum(d["loss"] for d in rows) / len(rows)
        stake = sum(d["random_loss"] for d in rows) / len(rows)
        out[b] = {
            "rung_elo": rows[0]["rung_elo"],
            "graded": len(rows),
            "mean_loss": mean_loss,
            "stake": stake,
            "share_of_stake": mean_loss / stake,
            "share_range95": [lo, hi],
        }
    return out


def cross_table(
    cross: list[dict[str, Any]],
    index: dict[tuple[str, int], dict[str, Any]],
    lines: list[float],
    s: float,
) -> dict[str, Any]:
    """Each app bot on the common pool: mean loss under the owner's rule and against the stable
    best (95 % ranges over positions), the paired difference to ``net``, word shares under
    ``lines``, accuracy at scale ``s``."""
    per_bot: dict[str, dict[str, list[float]]] = {b: {"rule": [], "stable": []} for b in APP_BOTS}
    for c in cross:
        d = index[c["game"], c["turn"]]
        ev = d["ev"]
        for b in APP_BOTS:
            pick = c["picks"][b]
            per_bot[b]["rule"].append(rule_loss(ev[d["best"]] - ev[pick]))
            per_bot[b]["stable"].append(max(ev.values()) - ev[pick])
    out: dict[str, Any] = {"positions": len(cross), "bots": {}}
    ref = per_bot["net"]["rule"]
    for b in APP_BOTS:
        ls = per_bot[b]["rule"]
        diff = [x - y for x, y in zip(ls, ref, strict=True)]
        counts = dict.fromkeys(WORDS, 0)
        for x in ls:
            counts[gl.word(x, lines)] += 1
        out["bots"][b] = {
            "rule_mean": sum(ls) / len(ls),
            "rule_range95": list(boot_mean(ls)),
            "minus_net": sum(diff) / len(diff),
            "minus_net_range95": list(boot_mean(diff, seed=1)),
            "stable_mean": sum(per_bot[b]["stable"]) / len(ls),
            "best_share": sum(1 for x in ls if x <= 0) / len(ls),
            "words": {w: n / len(ls) for w, n in counts.items()},
            "accuracy": acc.accuracy(ls, s),
        }
    return out


def spearman_vs(table: dict[str, dict[str, Any]], key: str, elo: dict[str, float]) -> float | None:
    bands = [b for b in table if b in elo]
    return acc.spearman([elo[b] for b in bands], [table[b][key] for b in bands])


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def _num(x: float | None, nd: int = 2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def markdown(res: dict[str, Any]) -> str:
    """The results as tables (pasted into ``grading-template.md`` §5)."""
    o: list[str] = []
    o.append("## Trivial decisions\n")
    o.append("| Band | Elo | Decisions | Forced | Flat | Trivial | Graded |")
    o.append("|---|---:|---:|---:|---:|---:|---:|")
    for b in BANDS:
        t = res["trivial"]["by_band"].get(b)
        if t:
            o.append(
                f"| {b} | {t['rung_elo']} | {t['decisions']:,} | {_pct(t['forced_share'])} | "
                f"{_pct(t['flat_share'])} | {_pct(t['trivial_share'])} | {t['graded']:,} |"
            )
    for which, label in (
        ("rule", "the owner's rule (loss against the stronger bot's pick, floored at 0)"),
        ("stable", "loss against the stable search's own best"),
    ):
        L = res["lines"][which]
        o.append(f"\n## Lines, {label}\n")
        o.append(
            f"Noise (median 95 % half-width of a graded non-best move's stable loss): {L['noise']:.3f}"  # noqa: E501
            + (
                f"; the file's paired error against the pick, an upper bound: {L['noise_bound']:.3f}"  # noqa: E501
                if L.get("noise_bound")
                else ""
            )
            + ". Loss exceeded on a share of each band's graded decisions, and the share at 0 (Best):\n"  # noqa: E501
        )
        o.append("| Band | Elo | Best (loss 0) | 10 % | 5 % | 3 % | 1 % | noise | bound |")
        o.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b in BANDS:
            e = L["exceeded"].get(b)
            if e:
                o.append(
                    f"| {b} | {res['trivial']['by_band'][b]['rung_elo']} | {_pct(e['best_share'])} | "  # noqa: E501
                    f"{e['0.1']:.2f} | {e['0.05']:.2f} | {e['0.03']:.2f} | {e['0.01']:.2f} | {_num(e['noise'], 3)} | {_num(e.get('noise_bound'), 3)} |"  # noqa: E501
                )
        raw = " / ".join(f"{x:.2f}" for x in L["raw"])
        fin = " / ".join(f"{x:g}" for x in L["lines"])
        o.append(
            f"\nRule: {raw}; rounded to {STEP} and lifted to {RATIO}x the line below: **{fin}** "
            f"(today {' / '.join(f'{x:g}' for x in TODAY)}).\n"
        )
        for name, lines in (("today's lines", TODAY), ("these lines", L["lines"])):
            o.append(
                f"Word shares over graded decisions, {name} ({' / '.join(f'{x:g}' for x in lines)}):\n"  # noqa: E501
            )
            o.append("| Band | great | good | inaccuracy | mistake | blunder |")
            o.append("|---|---:|---:|---:|---:|---:|")
            key = "today" if name.startswith("today") else "proposed"
            for b in BANDS:
                w = L["words"][key].get(b)
                if w:
                    o.append(f"| {b} | " + " | ".join(_pct(w[x]) for x in WORDS) + " |")
            o.append("")
        r = L["repeat"]
        o.append(
            f"Repeatability: the same word on a new seed {_pct(r['today'][0])} under today's lines, "  # noqa: E501
            f"**{_pct(r['proposed'][0])}** under these ({r['proposed'][1]:,} relabelled decisions); "  # noqa: E501
            f"under the uniform belief {_pct(r['uniform_today'][0])} and {_pct(r['uniform_proposed'][0])} "  # noqa: E501
            f"({r['uniform_proposed'][1]:,}).\n"
        )
        if L.get("alternatives"):
            o.append(
                "Alternatives (pooled word shares great / good / inaccuracy / mistake / blunder; same word on a new seed):\n"  # noqa: E501
            )
            o.append("| Lines | great | good | inaccuracy | mistake | blunder | Same word |")
            o.append("|---|---:|---:|---:|---:|---:|---:|")
            for name, a in L["alternatives"].items():
                o.append(
                    f"| {name}: {' / '.join(f'{x:g}' for x in a['lines'])} | "
                    + " | ".join(_pct(a["words"][w]) for w in WORDS)
                    + f" | {_pct(a['repeat'][0])} |"
                )
            o.append("")
    A = res["accuracy"]
    o.append(f"## Accuracy, APL and today's best-or-good share (the owner's rule, s = {A['s']:.2f})\n")
    o.append(
        "| Band | Elo | Graded | APL | per-game APL SD | Accuracy | per-game SD | Best-or-good (loss <= good) |"  # noqa: E501
    )
    o.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for b in BANDS:
        t = A["by_band"].get(b)
        if t:
            o.append(
                f"| {b} | {t['rung_elo']} | {t['decisions']:,} | {t['apl']:.3f} | {_num(t['apl_game_sd'])} | "  # noqa: E501
                f"{t['accuracy']:.1f} | {_num(t['accuracy_game_sd'], 1)} | {_pct(t['best_good_share'])} |"  # noqa: E501
            )
    f = A["fit_log_apl"]
    o.append(
        f"\nRating from APL (own positions): Elo = {f['a']:.0f} + ({f['b']:.0f}) x ln(APL), RMS residual "  # noqa: E501
        f"{f['rms_residual']:.0f}. Spearman with the rungs' Elo over bands: APL {_num(A['spearman']['apl'])}, "  # noqa: E501
        f"accuracy {_num(A['spearman']['accuracy'])}, best-or-good share {_num(A['spearman']['best_good'])}; "  # noqa: E501
        f"over single games (one seat of one hand, {A['games']:,}): APL {_num(A['spearman']['game_apl'])}, "  # noqa: E501
        f"accuracy {_num(A['spearman']['game_accuracy'])}.\n"
    )
    S = res["stake"]
    o.append("## Own positions divided by the stake (the owner's rule)\n")
    o.append(
        "| Band | Elo | Graded | Mean loss | Stake (random move's loss) | Loss / stake (95 % range) |"  # noqa: E501
    )
    o.append("|---|---:|---:|---:|---:|---:|")
    for b in BANDS:
        t = S["by_band"].get(b)
        if t:
            lo, hi = t["share_range95"]
            o.append(
                f"| {b} | {t['rung_elo']} | {t['graded']:,} | {t['mean_loss']:.2f} | {t['stake']:.2f} | "  # noqa: E501
                f"{t['share_of_stake']:.2f} ({lo:.2f}-{hi:.2f}) |"
            )
    o.append(
        f"\nSpearman with Elo: mean loss {_num(S['spearman']['mean_loss'])}, loss / stake "
        f"{_num(S['spearman']['share_of_stake'])}.\n"
    )
    C = res["cross"]
    o.append(
        f"## The common pool ({C['positions']:,} positions, every app bot's pick; the owner's rule)\n"
    )
    o.append(
        "| Bot | Elo | Mean loss (95 % range) | Minus `net` (95 % range) | Best | great | good | inaccuracy | mistake | blunder | Accuracy | Loss vs stable best |"  # noqa: E501
    )
    o.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b in APP_BOTS:
        t = C["bots"][b]
        lo, hi = t["rule_range95"]
        dlo, dhi = t["minus_net_range95"]
        o.append(
            f"| {b} | {res['trivial']['by_band'].get(b, {}).get('rung_elo', '-')} | {t['rule_mean']:.2f} ({lo:.2f}-{hi:.2f}) | "  # noqa: E501
            f"{t['minus_net']:+.2f} ({dlo:+.2f} to {dhi:+.2f}) | {_pct(t['best_share'])} | "
            + " | ".join(_pct(t["words"][w]) for w in WORDS)
            + f" | {t['accuracy']:.1f} | {t['stable_mean']:.2f} |"
        )
    o.append(
        f"\nSpearman with Elo over the eight bots: mean loss {_num(C['spearman']['rule_mean'])}, "
        f"accuracy {_num(C['spearman']['accuracy'])}, loss vs stable best {_num(C['spearman']['stable_mean'])}.\n"  # noqa: E501
    )
    return "\n".join(o)


def report(src: Path, out: Path) -> dict[str, Any]:
    cross = [
        json.loads(x)
        for x in (src / "cross.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    want = {(c["game"], c["turn"]) for c in cross}
    decisions: list[dict[str, Any]] = []
    for b in BANDS:
        decisions += read_band(src, b, want)
    index = {(d["game"], d["turn"]): d for d in decisions if "ev" in d}
    elo = {
        b: t["rung_elo"] for b, t in trivial_table(decisions).items() if t["rung_elo"] is not None
    }
    res: dict[str, Any] = {
        "src": str(src),
        "trivial": {"rule": "forced or flat", "by_band": trivial_table(decisions)},
    }
    res["lines"] = {}
    for which in LOSSES:
        ds = as_loss(decisions, which)
        der = gl.derive_lines(ds, TOP_BAND, MEDIUM_BAND, ratio=RATIO, step=STEP)
        der["lines"] = [round(x, 6) for x in der["lines"]]  # 1.2000000000000002 -> 1.2
        gl.check_lines(der["lines"], RATIO)
        res["lines"][which] = {
            **der,
            "noise_bound": noise_bound(ds) if which == "rule" else None,
            "alternatives": {
                "step 0.1": alternative(ds, step=0.1),
                "great from the paired bound": alternative(ds, min_great=noise_bound(ds) or 0.2),
                "today": {
                    "lines": list(TODAY),
                    "words": pooled_words(ds, TODAY),
                    "repeat": gl.same_word_share(ds, TODAY),
                },
            }
            if which == "rule"
            else None,
            "exceeded": exceed_table(ds),
            "words": {
                "today": gl.word_shares(ds, TODAY),
                "proposed": gl.word_shares(ds, der["lines"]),
            },
            "repeat": {
                "today": gl.same_word_share(ds, TODAY),
                "proposed": gl.same_word_share(ds, der["lines"]),
                "uniform_today": gl.same_word_share(ds, TODAY, "uniform"),
                "uniform_proposed": gl.same_word_share(ds, der["lines"], "uniform"),
            },
        }
    lines = res["lines"]["rule"]["lines"]
    s = acc.accuracy_scale(lines[2])
    games = acc.per_game(decisions, s, good_line=lines[1])
    by_band = acc.per_band(games)
    fit = acc.fit_log_apl(elo, {b: t["apl"] for b, t in by_band.items()})
    res["accuracy"] = {
        "s": s,
        "by_band": by_band,
        "games": len(games),
        "fit_log_apl": fit,
        "spearman": {
            "apl": spearman_vs(by_band, "apl", elo),
            "accuracy": spearman_vs(by_band, "accuracy", elo),
            "best_good": spearman_vs(by_band, "best_good_share", elo),
            "game_apl": acc.spearman([g["rung_elo"] for g in games], [g["apl"] for g in games]),
            "game_accuracy": acc.spearman(
                [g["rung_elo"] for g in games], [g["accuracy"] for g in games]
            ),
        },
    }
    stake = stake_table(decisions)
    res["stake"] = {
        "by_band": stake,
        "spearman": {
            "mean_loss": spearman_vs(stake, "mean_loss", elo),
            "share_of_stake": spearman_vs(stake, "share_of_stake", elo),
        },
    }
    cr = cross_table(cross, index, lines, s)
    cr["spearman"] = {
        k: spearman_vs(cr["bots"], k, elo) for k in ("rule_mean", "accuracy", "stable_mean")
    }
    res["cross"] = cr
    out.mkdir(parents=True, exist_ok=True)
    (out / "lines.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    (out / "lines.md").write_text(markdown(res), encoding="utf-8")
    write_proposal(out / "proposal.json", res)
    return res


def write_proposal(path: Path, res: dict[str, Any]) -> None:
    """Fills the Task 43b keys of ``proposal.json``; the rating keys (Task 43) stay as they are."""
    p = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"task": 43}
    L = res["lines"]["rule"]
    decided = (
        "decided (the owner, 2026-12-06): option (a) after Task 42c, the steady search picks the best "
        "move and gives every EV; option (e), the lines against the steady search's own best "
        "(Task 46d)"
    )
    if isinstance(p.get("status"), dict):
        p["status"]["lines"] = decided
    else:
        p["status"] = {"lines": decided}
    p["trivial"] = {
        "rule": "forced (one legal move) or flat (every scored move's loss under 0.2 points or its "
        "95 % range covers 0); no grade word, counts in no score",
        "share_by_band": {b: t["trivial_share"] for b, t in res["trivial"]["by_band"].items()},
    }
    p["loss"] = {
        "rule": "the owner, 2026-12-06 (option (a) after Task 42c): the best move is the stable "
        "search's own best (k3-n64-fast-d4 + the distilled value head, highest mean); loss = its "
        "EV minus the EV of the move played, so never below 0; every EV from that search",
        "best": "only the stable search's best move is Best (no other move scores above it)",
        "display": "where the played move scores at or above the pick the app shows each move's "
        "stable EV as it is, not a 0 difference; the grade word is still Best (the owner, 2026-12-05)",
    }
    # The owner's option (e): the lines on the loss against the stable search's own best. The
    # lines on the loss against the stronger bot's pick stay on record as the alternative.
    stable = res["lines"]["stable"]["lines"]
    p["lines"] = dict(zip(gl.LINE_NAMES, stable, strict=True))
    p["lines_words"] = list(WORDS)
    p["lines_rule"] = {
        **L["inputs"],
        "noise_half_width": L["noise"],
        "noise_paired_bound": L["noise_bound"],
        "raw": L["raw"],
        "alternatives": {k: v["lines"] for k, v in (L.get("alternatives") or {}).items()},
    }
    p["lines_best_bot_pick"] = dict(zip(gl.LINE_NAMES, L["lines"], strict=True))
    p.pop("lines_stable_best", None)
    p["today"] = dict(zip(gl.LINE_NAMES, TODAY, strict=True))
    p["accuracy_s"] = acc.accuracy_scale(stable[2])
    p["accuracy"] = "mean over non-trivial decisions of 100 * exp(-loss / accuracy_s)"
    p["apl"] = "mean points lost over non-trivial decisions"
    p["elo_from_apl"] = {
        k: res["accuracy"]["fit_log_apl"][k] for k in ("a", "b", "rms_residual")
    } | {"scale": "Task 40 per-hand Elo of the rungs; own positions, so not for comparing players"}
    path.write_text(json.dumps(p, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("stage", choices=["report"])
    ap.add_argument("--src", default=str(ROOT / "runs/p13_mistakes_stable"))
    ap.add_argument("--out", default=str(ROOT / "runs/p13_grading"))
    a = ap.parse_args()
    res = report(Path(a.src), Path(a.out))
    print((Path(a.out) / "lines.md").read_text(encoding="utf-8"))
    print(
        "lines (the owner's rule):",
        res["lines"]["rule"]["lines"],
        "accuracy s:",
        round(res["accuracy"]["s"], 3),
    )


if __name__ == "__main__":
    main()
