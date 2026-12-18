"""Makes the plan key: the answer key with the play-out player's next discard put right.

Study: docs/study-results/2026-12-15-answer-key.md (the part on carry-forward).

The key (`evkey cmd=run`) plays a move and then lets the network play every seat to the end, so a
move is also graded by what the network does next. `evkey cmd=plan` plays each move again on the
key's layouts: once as the key does (no plan), and once for every tile kind X as "the seat throws X
at its next discard, then the network plays on". Here each move takes the value of its best plan:

- the plan used on half A's layouts is chosen on half B's, and the other way round, so the luck
  that chose a plan is never counted in its value;
- a plan is chosen when it beats no plan by `guard` standard errors of the paired difference
  (layouts played more than once count once); with none, the move keeps the old player. The
  guard's size and the other checks of this rule: `evkey_plan_checks.py`.

Two folders are written in the key's format, which `evkey_score.py` reads: `<out>/plan` (the new
key) and `<out>/plain` (the old player on the same layouts). Printed: how far the gaps moved.

The files have a row a layout. A move that keeps the old player takes the mean of all its no-plan
play-outs of the layout: every plan run's, and the key's own, which is one more set on the same
layouts. A move with a plan adds the plan's paired gain to that, so the new key is the old
player's value plus what the plan was seen to add. (With `chain=` the rows stay the plays of the
plan run alone: the longer plans are compared play by play.)

    share moved = sum(dA dB) / sum(gA gB)

over every legal move but the network's first choice, with g a half's gap to that first choice
under the old player and d the change of that gap under the new key. The two halves share only
the public facts, so their noise drops out of both sums. Positions are weighted as in
`evkey_score.py` when `parts=` is given.

    python experiments/evkey_plan_key.py plan=<dir>[,<dir>] key=<dir>[,<dir>] out=<dir> \
        [guard=2.0] [parts=experiments/evkey_parts_bench.json] [show=502,859] [boot=2000]

Several `plan=` folders (other seeds) add their rows; only plans that every folder of a position
played are candidates. A folder may hold a run of only some of a position's moves (`evkey cmd=plan
moves=`): its rows count for those moves alone. That is how the first choice, which every gap is
measured against, gets more play-outs than the other moves.

Every plan on every layout costs about ten times the key's own play-outs. `sets=` writes the file
`evkey cmd=plan plans_file=` reads, which cuts a position's plans to its `top` best discards by the
old key (a tile that is a poor discard now is a poor one a turn later); a position with no more
legal discards than that, or none (a claim), is left out and keeps every tile kind held.

    python experiments/evkey_plan_key.py sets=<file.json> key=<dir>[,<dir>] [top=4]

A plan fixes one later discard, so what the network does after that still counts. How much is
left is measured by making the chosen plans one step longer: `chains=<file.json>` (with `ids=`)
writes the plans chosen here for `evkey cmd=plan chain_file=`, which plays each as it is and with
every tile kind as a second step; `chain=<dir>` reads that run back, chooses the second step the
same way (on the other half, by the guard), writes `<out>/plan2` and prints how far the gaps
moved again.
"""

from __future__ import annotations

import glob
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

STAGES = ("early", "mid", "late")
# The plan key's guard: by how many standard errors of the paired difference a plan must beat the
# network's own next discard on the choosing half. Set on the whole key (the study note
# docs/study-results/2026-12-15-answer-key.md, section 13); `evkey_plan_checks.py` reads it too.
GUARD = 2.0


def load_plan(dirs: Sequence[str]) -> dict[int, dict[str, Any]]:
    """Plan files by position: the rows of every folder, the plans all of them played.

    A file that played only some of the position's moves gives those moves more rows (`more`).
    """
    found: dict[int, list[dict[str, Any]]] = {}
    for d in dirs:
        for path in sorted(glob.glob(d.rstrip("/\\") + "/pos-*.json")):
            with open(path, encoding="utf-8-sig") as f:
                v = json.load(f)
            if v.get("key") != "plan" or len(v.get("halves") or []) < 2:
                continue
            found.setdefault(int(v["id"]), []).append(v)
    out: dict[int, dict[str, Any]] = {}
    for pid, every in found.items():
        played = [[int(m) for m in v["moves"]] for v in every]
        moves = max(played, key=len)
        files = [v for v, m in zip(every, played, strict=True) if m == moves]
        some = [v for v, m in zip(every, played, strict=True) if m != moves and set(m) < set(moves)]
        plans = [int(x) for x in files[0]["plans"]]
        plans = [x for x in plans if all(x in f["plans"] for f in files + some)]
        pos: dict[str, Any] = {
            "id": pid,
            "legal": [int(m) for m in files[0]["legal"]],
            "moves": moves,
            "discards": files[0].get("discards"),
            # (thread-seconds of play, as the key's own files count them)
            "cost": sum(
                float((f.get("seconds") or {}).get("play", 0.0)) * float(f.get("threads", 1))
                for f in files + some
            ),
            "plans": plans,
            "halves": [],
        }
        for h in (0, 1):
            layout, plain, then = [], [], []
            for f in files:
                half = f["halves"][h]
                cols = [f["plans"].index(x) for x in plans]
                layout += [int(x) for x in half["layouts"]]
                plain += half["plain"]
                then += [[[row[c] for c in cols] for row in per_move] for per_move in half["then"]]
            made: dict[str, Any] = {
                "layout": np.array(layout, int),
                "plain": np.array(plain, float).reshape(len(layout), len(moves)),
                "then": np.array(then, float).reshape(len(layout), len(moves), len(plans)),
            }
            more: dict[int, dict[str, list]] = {}
            for f in some:
                half = f["halves"][h]
                cols = [f["plans"].index(x) for x in plans]
                for k, m in enumerate(f["moves"]):
                    block = more.setdefault(
                        moves.index(int(m)), {"layout": [], "plain": [], "then": []}
                    )
                    block["layout"] += [int(x) for x in half["layouts"]]
                    block["plain"] += [row[k] for row in half["plain"]]
                    block["then"] += [[per_move[k][c] for c in cols] for per_move in half["then"]]
            if more:
                made["more"] = {
                    j: {
                        "layout": np.array(b["layout"], int),
                        "plain": np.array(b["plain"], float),
                        "then": np.array(b["then"], float).reshape(len(b["layout"]), len(plans)),
                    }
                    for j, b in more.items()
                }
            pos["halves"].append(made)
        out[pid] = pos
    return out


def by_layout(half: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The layouts, and for each layout and move: the sum of every plan's result less no plan's
    [layouts, moves, plans], the sum of no plan's results and the number of plays [layouts, moves].

    A move's extra rows (`more`) go into its own sums; a layout the full runs did not play is
    left out.
    """
    groups, index = np.unique(half["layout"], return_inverse=True)
    d = half["then"] - half["plain"][:, :, None]
    gain = np.zeros((len(groups),) + d.shape[1:])
    np.add.at(gain, index, d)
    plain = np.zeros((len(groups), d.shape[1]))
    np.add.at(plain, index, half["plain"])
    plays = np.bincount(index, minlength=len(groups)).astype(float)
    n = np.repeat(plays[:, None], d.shape[1], axis=1)
    extra = half.get("more") or {}
    for j, m in extra.items() if len(groups) else ():
        at = np.minimum(np.searchsorted(groups, m["layout"]), len(groups) - 1)
        ok = groups[at] == m["layout"]
        np.add.at(gain[:, j], at[ok], (m["then"] - m["plain"][:, None])[ok])
        np.add.at(plain[:, j], at[ok], m["plain"][ok])
        np.add.at(n[:, j], at[ok], 1.0)
    return groups, gain, plain, n


def gains(half: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(mean, standard error) of every plan's result less no plan's, [moves, plans].

    A layout played several times counts once: its plays are averaged first.
    """
    _, gain, _, n = by_layout(half)
    per = gain / n[:, :, None]
    mean = per.mean(0)
    if len(per) < 2:
        return mean, np.full(mean.shape, np.inf)
    return mean, per.std(0, ddof=1) / np.sqrt(len(per))


def choose(half: dict[str, Any], guard: float | np.ndarray) -> np.ndarray:
    """Each move's plan on this half's layouts: its index, or -1 for the old player.

    A plan must beat the old player by `guard` standard errors (one figure, or one for each move
    and plan); the largest mean gain among those that do wins.
    """
    mean, se = gains(half)
    picks = np.full(mean.shape[0], -1, int)
    if mean.shape[1] == 0:
        return picks
    with np.errstate(invalid="ignore"):  # (an endless guard times no spread: not chosen)
        ok = (mean > 0) & (mean > np.asarray(guard, float) * se)
    best = np.where(ok, mean, -np.inf).argmax(1)
    rows = np.arange(mean.shape[0])
    picks[ok[rows, best]] = best[ok[rows, best]]
    return picks


def values(pos: dict[str, Any], guard: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per half: every play's result with the plans the other half chose; and those plans.

    (The rows are the full runs' plays; `layout_values` makes the key's own rows.)
    """
    picks = [choose(pos["halves"][1 - h], guard) for h in (0, 1)]
    points = []
    for h in (0, 1):
        half = pos["halves"][h]
        cols = [
            half["plain"][:, j] if x < 0 else half["then"][:, j, x] for j, x in enumerate(picks[h])
        ]
        points.append(np.stack(cols, axis=1))
    return points, picks


def layout_values(
    pos: dict[str, Any], picks: Sequence[np.ndarray], old: Sequence[Any] | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per half: the layouts, and every layout's value of every move under those plans.

    A move that keeps the old player (-1) takes the mean of all its no-plan plays of the layout:
    the plan runs', its own extra rows, and with `old` (the key's own points, a row a layout) the
    key's play-out as one more. A move with a plan adds the plan's mean gain on the layout's plays
    that have both.
    """
    out = []
    for h in (0, 1):
        groups, gain, plain, n = by_layout(pos["halves"][h])
        tot, plays = plain.copy(), n.copy()
        if old is not None:
            rows = np.asarray(old[h], float)
            ok = groups < len(rows)
            tot[ok] += rows[groups[ok]]
            plays[ok] += 1.0
        value = tot / plays
        for j, x in enumerate(picks[h]):
            if x >= 0:
                value[:, j] += gain[:, j, x] / n[:, j]
        out.append((groups, value))
    return out


def load_old(dirs: Sequence[str]) -> dict[int, dict[str, Any]]:
    """What the new files take from the key's own: the legal moves, the network's choice and,
    where the file holds them, its play-outs (`points`, a row a layout)."""
    old: dict[int, dict[str, Any]] = {}
    for d in dirs:
        for path in sorted(glob.glob(d.rstrip("/\\") + "/pos-*.json")):
            with open(path, encoding="utf-8-sig") as f:
                v = json.load(f)
            if int(v["id"]) not in old and "model_logp" in v:
                halves = (v.get("halves") or [])[:2]
                held = len(halves) == 2 and all("points" in h for h in halves)
                old[int(v["id"])] = {
                    "legal": [int(m) for m in v["legal"]],
                    "model_logp": v["model_logp"],
                    "win_legal": bool(v.get("win_legal")),
                    "seconds": v.get("seconds") or {},
                    "points": [np.array(h["points"], float) for h in halves] if held else None,
                }
    return old


def plan_sets(dirs: Sequence[str], top: int) -> dict[str, list[int]]:
    """Per position its `top` best legal discards by the key's mean points (`plans_file=`)."""
    sets: dict[str, list[int]] = {}
    for d in dirs:
        for path in sorted(glob.glob(d.rstrip("/\\") + "/pos-*.json")):
            with open(path, encoding="utf-8-sig") as f:
                v = json.load(f)
            halves = v.get("halves") or []
            if str(int(v["id"])) in sets or not halves or "points" not in halves[0]:
                continue
            mean = np.concatenate([np.array(h["points"], float) for h in halves]).mean(0)
            discards = [(-mean[j], int(m)) for j, m in enumerate(v["legal"]) if int(m) < 34]
            if len(discards) > top:
                sets[str(int(v["id"]))] = sorted(m for _, m in sorted(discards)[:top])
    return sets


def key_file(
    pos: dict[str, Any],
    old: dict[str, Any],
    points: Sequence[np.ndarray],
    extra: dict[str, Any],
    layouts: Sequence[np.ndarray] | None = None,
    own: bool = False,
) -> dict[str, Any]:
    """One position in the key's format (`halves[].points`: a column a move).

    A row is a play of the plan runs, or with `layouts` (each row's layout) a layout; `plays` is
    the number of plan-run plays behind a half's rows, and `own` says that the key's own
    play-out of every layout is counted in beside them. `seconds` is the key's own PC time,
    plus the plans' play-outs where the file holds them.
    """
    sec = old.get("seconds") or {}
    plans_cost = 0.0 if extra.get("key") == "plan-plain" else float(pos.get("cost", 0.0))
    return {
        "id": pos["id"],
        "discards": pos["discards"],
        "legal": pos["legal"],
        "model_logp": old["model_logp"],
        "win_legal": old["win_legal"],
        "plans": pos["plans"],
        "seconds": {
            "walk": float(sec.get("walk", 0.0)),
            "play": float(sec.get("play", 0.0)) + plans_cost,
        },
        **extra,
        "halves": [
            {
                "layouts": [
                    int(x) for x in (pos["halves"][h]["layout"] if layouts is None else layouts[h])
                ],
                "plays": int(len(pos["halves"][h]["layout"])),
                "own": int(own),
                "points": points[h].tolist(),
            }
            for h in (0, 1)
        ],
    }


def moved(old: dict[str, Any], plain: Sequence[np.ndarray], new: Sequence[np.ndarray]) -> list:
    """[sum dA dB, sum gA gB, sum g'A g'B] of one position, gaps taken to the first choice."""
    logp = np.array(old["model_logp"], float)
    top = int(np.argsort(-logp, kind="stable")[0])
    keep = np.arange(len(logp)) != top
    g = [(p.mean(0) - p.mean(0)[top])[keep] for p in plain]
    n = [(p.mean(0) - p.mean(0)[top])[keep] for p in new]
    return [float((n[0] - g[0]) @ (n[1] - g[1])), float(g[0] @ g[1]), float(n[0] @ n[1])]


def pooled(
    terms: dict[int, list], parts: dict[str, Any] | None, boot: int, seed: int
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The three sums over positions, weighted by part as in `evkey_score.py`, and redraws."""
    rng = np.random.default_rng(seed)
    if parts is None:
        groups = [(1.0, np.array(list(terms.values()), float))]
        notes = [f"{len(terms)} positions, each counted once"]
    else:
        groups, notes = [], []
        for stage in STAGES:
            spec = parts["stages"][stage]
            heavy = set(spec["take_all"])
            for label, ids in (
                ("heavy", [i for i in spec["ids"] if i in heavy]),
                ("rest", [i for i in spec["ids"] if i not in heavy]),
            ):
                got = [terms[i] for i in ids if i in terms]
                notes.append(f"{stage} {label}: {len(got)} of {len(ids)}")
                if got:
                    groups.append((len(ids) / len(got), np.array(got, float)))
    tot = sum(w * arr.sum(0) for w, arr in groups)
    redraws = sum(w * arr[rng.integers(0, len(arr), (boot, len(arr)))].sum(1) for w, arr in groups)
    return np.asarray(tot), np.asarray(redraws), notes


def tile(c: int) -> str:
    if c < 27:
        return f"{c % 9 + 1}{'mps'[c // 9]}"
    return ("E", "S", "W", "N", "Wh", "G", "R")[c - 27]


def move_name(c: int) -> str:
    """A move by the engine's code (`Action::code`)."""
    if c < 34:
        return tile(c)
    if c in (34, 103, 104, 105, 106):
        return {34: "self-drawn win", 103: "pass", 104: "win", 105: "pung", 106: "kong"}[c]
    if c < 69:
        return f"hidden kong {tile(c - 35)}"
    if c < 103:
        return f"added kong {tile(c - 69)}"
    return f"chow from {tile(c - 107)}"


def show(
    pos: dict[str, Any],
    points: Sequence[np.ndarray],
    picks: Sequence[np.ndarray],
    plain: Sequence[np.ndarray] | None = None,
    layouts: Sequence[np.ndarray] | None = None,
) -> None:
    """One position's moves: the old player's points, the new key's, and the plans used.

    The rows of `points` and `plain` are the plan runs' plays, or with `layouts` those layouts.
    """
    halves = pos["halves"]
    was = np.concatenate([h["plain"] for h in halves] if plain is None else list(plain))
    new = np.concatenate(list(points))
    rows = [h["layout"] for h in halves] if layouts is None else list(layouts)
    # A layout played several times (other seeds) counts once in the standard error.
    step = 1 + max(int(h["layout"].max()) for h in halves)
    group = np.concatenate([r + k * step for k, r in enumerate(rows)])
    _, index = np.unique(group, return_inverse=True)
    per = np.zeros((index.max() + 1, new.shape[1]))
    np.add.at(per, index, new - was)
    per /= np.bincount(index)[:, None]
    se = per.std(0, ddof=1) / np.sqrt(len(per))
    n = sum(len(h["layout"]) for h in halves)
    print(
        f"position {pos['id']} ({pos['discards']} discards, {len(per)} layouts, {n} plays a move)"
    )
    for j, m in enumerate(pos["moves"]):
        used = " / ".join(
            tile(pos["plans"][x]) if x >= 0 else "-" for x in (picks[0][j], picks[1][j])
        )
        more = sum(len(h["more"][j]["layout"]) for h in halves if j in (h.get("more") or {}))
        print(
            f"   {move_name(m):>14}: old player {was[:, j].mean():6.1f}, "
            f"new key {new[:, j].mean():6.1f} ({new[:, j].mean() - was[:, j].mean():+5.1f}, "
            f"se {se[j]:.1f}); next discard by plan: {used}"
            + (f"; {n + more} plays" if more else "")
        )


def load_chain(dirs: Sequence[str]) -> dict[int, dict[str, Any]]:
    """Longer-plan files by position (`evkey cmd=plan chain_file=`)."""
    out: dict[int, dict[str, Any]] = {}
    for d in dirs:
        for path in sorted(glob.glob(d.rstrip("/\\") + "/pos-*.json")):
            with open(path, encoding="utf-8-sig") as f:
                v = json.load(f)
            if v.get("key") != "chain" or int(v["id"]) in out:
                continue
            out[int(v["id"])] = {
                "plans": [int(x) for x in v["plans"]],
                "order": [int(c["move"]) for c in v["chain"]],
                "so_far": [c["plans"] for c in v["chain"]],
                "halves": [
                    {"layout": np.array(h["layouts"], int), "chain": h["chain"]}
                    for h in v["halves"][:2]
                ],
            }
    return out


def longer(
    pos: dict[str, Any],
    ch: dict[str, Any],
    points: Sequence[np.ndarray],
    used: Sequence[Sequence[int | None]],
    guard: float,
) -> tuple[list[np.ndarray], list[list[int | None]], int]:
    """The second step: per half the points with each plan one step longer where that pays (the
    step chosen on the other half), the steps added, and how many columns of the chain run do not
    repeat the first run's points (they must: same walls, same seeds).

    A move whose plan the chain run did not play keeps its points.
    """
    points2 = [p.copy() for p in points]
    added: list[list[int | None]] = [[None] * len(pos["moves"]) for _ in (0, 1)]
    misfit = 0
    if any(
        not np.array_equal(ch["halves"][h]["layout"], pos["halves"][h]["layout"]) for h in (0, 1)
    ):
        return points2, added, -1
    for j, m in enumerate(pos["moves"]):
        if m not in ch["order"]:
            continue
        mi = ch["order"].index(m)
        for h in (0, 1):
            so_far = [used[h][j]]
            if so_far not in ch["so_far"][mi]:
                continue
            pi = ch["so_far"][mi].index(so_far)
            rows = [np.array([r[mi][pi] for r in ch["halves"][k]["chain"]], float) for k in (0, 1)]
            misfit += int(not np.array_equal(rows[h][:, 0], points[h][:, j]))
            other = {
                "layout": ch["halves"][1 - h]["layout"],
                "plain": rows[1 - h][:, :1],
                "then": rows[1 - h][:, None, 1:],
            }
            pick = int(choose(other, guard)[0])
            if pick >= 0:
                points2[h][:, j] = rows[h][:, 1 + pick]
                added[h][j] = ch["plans"][pick]
    return points2, added, misfit


def report(
    label: str, terms: dict[int, list], parts: dict[str, Any] | None, boot: int, seed: int
) -> None:
    tot, redraws, notes = pooled(terms, parts, boot, seed)
    share = redraws[:, 0] / redraws[:, 1]
    print(f"{label}: " + "; ".join(notes))
    print(
        f"   old player's gaps, second moment {tot[1]:.0f}; after {tot[2]:.0f}; "
        f"the change's {tot[0]:.0f}"
    )
    print(
        f"   share of the old gaps that moved: {tot[0] / tot[1]:.3f} "
        f"[{np.percentile(share, 5):.3f}, {np.percentile(share, 95):.3f}]"
    )


def main(argv: Sequence[str]) -> int:
    args = dict(a.split("=", 1) for a in argv if "=" in a)
    if {"sets", "key"} <= set(args):
        sets = plan_sets(args["key"].split(","), int(args.get("top", 4)))
        with open(args["sets"], "w", encoding="utf-8") as f:
            json.dump(sets, f)
        print(f"{len(sets)} positions with a cut list of plans written to {args['sets']}")
        return 0
    if not {"plan", "key"} <= set(args) or not {"out", "chains"} & set(args):
        print(__doc__)
        return 2
    guard = float(args.get("guard", GUARD))
    plans = load_plan(args["plan"].split(","))
    old = load_old(args["key"].split(","))
    chain = load_chain(args["chain"].split(",")) if "chain" in args else {}
    only = {int(x) for x in args.get("ids", "").split(",") if x}
    out = Path(args["out"]) if "out" in args else None
    for name in ("plan", "plain") + (("plan2",) if chain else ()):
        if out is not None:
            (out / name).mkdir(parents=True, exist_ok=True)
    wanted = {int(x) for x in args.get("show", "").split(",") if x}
    terms: dict[int, list] = {}
    terms2: dict[int, list] = {}
    chains: dict[str, dict[str, list]] = {}
    left_out, misfits = [], []
    for i in sorted(plans):
        pos = plans[i]
        if only and i not in only:
            continue
        if i not in old or pos["moves"] != pos["legal"] or old[i]["legal"] != pos["legal"]:
            left_out.append(i)
            continue
        points, picks = values(pos, guard)
        plain = [h["plain"] for h in pos["halves"]]
        layouts, own = None, False
        if i not in chain:
            # The key's rows: a row a layout, the key's own play-out counted in.
            keeps = [np.full(len(p), -1, int) for p in picks]
            own = old[i]["points"] is not None
            new = layout_values(pos, picks, old[i]["points"])
            layouts = [g for g, _ in new]
            points = [v for _, v in new]
            plain = [v for _, v in layout_values(pos, keeps, old[i]["points"])]
        used = [[pos["plans"][x] if x >= 0 else None for x in p] for p in picks]
        # The plans so far, for a run that makes them one step longer.
        chains[str(i)] = {
            str(m): [list(x) for x in dict.fromkeys(((used[0][j],), (used[1][j],)))]
            for j, m in enumerate(pos["moves"])
        }
        about = {"key": "plan", "guard": guard, "picks": used}
        files = [
            ("plan", key_file(pos, old[i], points, about, layouts, own)),
            ("plain", key_file(pos, old[i], plain, {"key": "plan-plain"}, layouts, own)),
        ]
        scored = len(pos["legal"]) >= 2 and not old[i]["win_legal"]
        if scored:
            terms[i] = moved(old[i], plain, points)
        if i in chain:
            points2, added, misfit = longer(pos, chain[i], points, used, guard)
            if misfit:
                misfits.append(i)
            extra = {"key": "plan2", "guard": guard, "picks": used, "picks2": added}
            files.append(("plan2", key_file(pos, old[i], points2, extra)))
            if scored:
                terms2[i] = [moved(old[i], points, points2)[0], terms[i][1], terms[i][2]]
        if out is not None:
            for name, v in files:
                with open(out / name / f"pos-{i:05d}.json", "w", encoding="utf-8") as f:
                    json.dump(v, f)
        if i in wanted:
            show(pos, points, picks, plain, layouts)
            if i in chain:
                print("   with a second step:")
                for j, m in enumerate(pos["moves"]):
                    steps = " / ".join(
                        "-" if x is None else tile(x) for x in (added[0][j], added[1][j])
                    )
                    both = np.concatenate([p[:, j] for p in points2])
                    print(f"   {move_name(m):>14}: {both.mean():6.1f}; second step: {steps}")
    if "chains" in args:
        with open(args["chains"], "w", encoding="utf-8") as f:
            json.dump(chains, f)
        print(f"the plans of {len(chains)} positions written to {args['chains']}")
    if out is not None:
        print(f"{len(chains)} positions written to {out} (guard {guard})")
    if left_out:
        print(f"left out (not every legal move played, or no key file): {left_out}")
    if misfits:
        print(f"the chain run does not repeat the first run's points at: {misfits}")
    parts = None
    if "parts" in args:
        with open(args["parts"], encoding="utf-8") as f:
            parts = json.load(f)
    boot, seed = int(args.get("boot", 2000)), int(args.get("seed", 7))
    if terms:
        report("one later discard by plan", terms, parts, boot, seed)
    if terms2:
        report("a second one, against the first", terms2, parts, boot, seed)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
