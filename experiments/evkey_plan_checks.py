"""The checks behind the plan key (`evkey_plan_key.py`): how strict its guard must be, which
positions need more play-outs, what a cut list of plans loses, and what the key changed.

Study: docs/study-results/2026-12-15-answer-key.md (the part on carry-forward).

The plan key gives a move its best plan's value when that plan beats no plan by `guard` standard
errors on the other half of the layouts. Luck in the choice is never counted in the value (the
other half grades it), but a plan chosen by luck is as often worse than the old player as
better. Every check reads the plan runs (`evkey cmd=plan`) themselves.

    python experiments/evkey_plan_checks.py cmd=guard plan=<dir>[,<dir>] [ids=..] [skip=..]

Every move's best plan on a half, by its z there, and the same plan's gain on the other half,
which never saw the choice. Then per guard: the plans chosen, the sum of their gains on the
other half, and how far that sum is under the best guard's, with the standard error of the
difference (taken per layout: moves that share a wall are one piece of evidence). The key's
guard is the strictest one within one standard error of the best.

    ... cmd=natural plan=<dir>[,<dir>] [ids=..] [skip=..]

May a plan named beforehand pass on weaker evidence than one found by search? The natural plan
throws at the next discard the tile that is the best discard now. Printed: its gain on the other
half by its z on the half that names it, and the sums for the natural plan alone, for every plan
alike, and for "the natural plan at guard 0, any other at 3". (On positions the idea was not
found on, the natural plan at a low guard loses points, so the key treats every plan alike.)

    ... cmd=open plan=<dir>[,<dir>] [guard=2.0] [z=2] [gain=5]

The moves whose best plan is real on all layouts together (its z and gain at least those) but
is not chosen on both halves at the guard. They get more play-outs, once (`evkey cmd=plan
seed=`: the whole position again, or with `moves=` the open moves alone); all sets together
then decide by the same rule. A line gives the move's own number of plays, so a move that
has had its sets shows.

    ... cmd=placebo plan=<dir>[,<dir>] key=<dir>[,<dir>] [guards=0.5,1.5,2,2.5] [runs=100]

Does choosing plans make the two halves' luck move together? Every play's (plan less no plan)
gets a random sign, one for all its plans, so no plan has a real gain; what the gaps then "move"
is what the choice itself adds to `evkey_plan_key.py`'s share (positions counted once each).

    ... cmd=cut plan=<dir>[,<dir>] key=<dir>[,<dir>] [top=4] [guard=2.0]

For positions played with every plan: how many of the chosen plans lie in the cut list
(`evkey_plan_key.py sets=`), and the largest change of a move's value had only the cut list
been played. Then the share of the old gaps that moved on those positions, with every plan and
with only the cut list (positions counted once each).

    ... cmd=changes made=<the converter's out folder> [parts=<file>] [top=15]

Plain counts of what the new key changed: positions where some move's value moved by so many
points, where the best move changed, and the largest changes.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

Z_EDGES = (-99.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 99.0)
GUARDS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
NATURAL_GUARDS = (0.0, 0.5, 1.0, 1.5, 2.0)

Picks = dict[tuple[int, int], np.ndarray]  # (position, choosing half) -> a plan's index a move


def _sibling(name: str) -> Any:
    """Another script of this folder (the folder is no package)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


pk = _sibling("evkey_plan_key")


def natural_plans(half: dict[str, Any], moves: Sequence[int], plans: Sequence[int]) -> np.ndarray:
    """Each move's natural plan, as an index into `plans`, or -1 where it has none.

    The natural plan throws, at the next discard, the tile that is the best discard now: the
    legal discard with the old player's highest mean points on this half's layouts, the move's
    own tile left out. A pass, a claim and a win have none (no discard is legal beside them).
    """
    plain = half["plain"].mean(0)
    order = [moves[j] for j in np.argsort(-plain, kind="stable") if moves[j] < 34]
    out = np.full(len(moves), -1, int)
    for j, m in enumerate(moves):
        if m < 34:
            own = m
        elif 35 <= m < 103:  # a kong of the seat's own turn: a discard follows
            own = (m - 35) % 34
        else:
            continue
        for t in order:
            if t != own and t in plans:
                out[j] = list(plans).index(t)
                break
    return out


def natural_guards(
    half: dict[str, Any],
    moves: Sequence[int],
    plans: Sequence[int],
    guard: float,
    natural_guard: float,
) -> np.ndarray:
    """A guard for each move and plan: `natural_guard` for a move's natural plan (as this half
    names it), `guard` for every other."""
    need = np.full((len(moves), len(plans)), float(guard))
    natural = natural_plans(half, moves, plans)
    rows = np.arange(len(moves))[natural >= 0]
    need[rows, natural[natural >= 0]] = natural_guard
    return need


def chosen(
    positions: Sequence[dict[str, Any]], guard: float, natural_guard: float | None = None
) -> Picks:
    """The plans a rule chooses on each half: every plan at `guard`, or with `natural_guard` the
    natural plan at that and every other at `guard`."""
    out: Picks = {}
    for pos in positions:
        for h in (0, 1):
            half = pos["halves"][h]
            need: float | np.ndarray = guard
            if natural_guard is not None:
                need = natural_guards(half, pos["moves"], pos["plans"], guard, natural_guard)
            out[(pos["id"], h)] = pk.choose(half, need)
    return out


def per_layout(half: dict[str, Any], picks: np.ndarray) -> np.ndarray:
    """Per layout of this half: the picked plans' results less no plan's, summed over the moves."""
    _, gain, _, n = pk.by_layout(half)
    d = np.zeros(len(n))
    for j, x in enumerate(picks):
        if x >= 0:
            d += gain[:, j, x] / n[:, j]
    return d


def captured(positions: Sequence[dict[str, Any]], picks: Picks) -> list[float]:
    """Each chosen plan's mean gain on the half that did not choose it."""
    each = []
    for pos in positions:
        for h in (0, 1):
            mean, _ = pk.gains(pos["halves"][1 - h])
            each += [float(mean[j, x]) for j, x in enumerate(picks[(pos["id"], h)]) if x >= 0]
    return each


def shortfall(
    positions: Sequence[dict[str, Any]], picks: Picks, best: Picks
) -> tuple[float, float]:
    """How much less `picks` gain than `best` on the halves that did not choose, and the standard
    error of that.

    Taken per layout: two rules differ on some moves of a position, and a position's moves share
    their walls, so their gains are not separate pieces of evidence.
    """
    less, var = 0.0, 0.0
    for pos in positions:
        for h in (0, 1):
            other = pos["halves"][1 - h]
            d = per_layout(other, best[(pos["id"], h)]) - per_layout(other, picks[(pos["id"], h)])
            less += float(d.mean())
            if len(d) > 1:
                var += float(d.var(ddof=1) / len(d))
    return less, var**0.5


def strictest(
    positions: Sequence[dict[str, Any]], guards: Sequence[float]
) -> tuple[list[tuple[float, int, float, float, float, float, float]], float, float]:
    """Per guard: (guard, plans chosen, the sum of their gains on the other half, its gains, its
    losses, how far it is under the best guard's sum, that difference's standard error); then the
    guard with the best sum and the strictest guard within one standard error of it."""
    picks = {g: chosen(positions, g) for g in guards}
    each = {g: captured(positions, picks[g]) for g in guards}
    best = max(guards, key=lambda g: sum(each[g]))
    rows, sound = [], []
    for g in guards:
        less, se = shortfall(positions, picks[g], picks[best])
        gains = sum(v for v in each[g] if v > 0)
        losses = sum(v for v in each[g] if v < 0)
        rows.append((g, len(each[g]), sum(each[g]), gains, losses, less, se))
        if less <= se:
            sound.append(g)
    return rows, best, max(sound)


def plan_rows(positions: Sequence[dict[str, Any]], natural: bool = False) -> np.ndarray:
    """A row for every move and half: a plan's z and gain on that half, the same plan's gain on
    the other half, and the position. The plan is the one with the largest mean gain on the half,
    or with `natural` the move's natural plan as that half names it."""
    rows = []
    for pos in positions:
        g = [pk.gains(h) for h in pos["halves"]]
        for h in (0, 1):
            mean, se = g[h]
            if natural:
                which = natural_plans(pos["halves"][h], pos["moves"], pos["plans"])
            else:
                which = mean.argmax(1)
            for j, x in enumerate(which):
                if x >= 0 and np.isfinite(se[j, x]) and se[j, x] > 0:
                    rows.append((mean[j, x] / se[j, x], mean[j, x], g[1 - h][0][j, x], pos["id"]))
    return np.array(rows, float).reshape(-1, 4)


def by_z(
    rows: np.ndarray, edges: Sequence[float] = Z_EDGES
) -> list[tuple[float, float, int, float, float, float]]:
    """Per band of z: (from, to, rows, mean gain on the half, mean gain on the other half, the
    standard error of that last mean). The error counts a position's rows as one piece of
    evidence (its moves share their walls)."""
    out = []
    for lo, hi in zip(edges, edges[1:], strict=False):
        band = rows[(rows[:, 0] >= lo) & (rows[:, 0] < hi)]
        if not len(band):
            continue
        there = band[:, 2]
        resid = there - there.mean()
        _, index = np.unique(band[:, 3], return_inverse=True)
        sums = np.bincount(index, weights=resid)
        se = float(np.sqrt((sums**2).sum()) / len(band)) if len(sums) > 1 else float("nan")
        out.append((lo, hi, len(band), float(band[:, 1].mean()), float(there.mean()), se))
    return out


def whole(pos: dict[str, Any]) -> dict[str, Any]:
    """Both halves as one set of layouts (a layout's number is its half's own)."""
    step = 1 + max(int(h["layout"].max()) for h in pos["halves"])
    out = {
        "layout": np.concatenate([h["layout"] + k * step for k, h in enumerate(pos["halves"])]),
        "plain": np.concatenate([h["plain"] for h in pos["halves"]]),
        "then": np.concatenate([h["then"] for h in pos["halves"]]),
    }
    # A move's own extra rows (more play-outs of the first choice) go with it.
    more: dict[int, list[dict[str, Any]]] = {}
    for k, h in enumerate(pos["halves"]):
        for j, m in (h.get("more") or {}).items():
            more.setdefault(j, []).append(dict(m, layout=m["layout"] + k * step))
    if more:
        out["more"] = {
            j: {x: np.concatenate([b[x] for b in blocks]) for x in ("layout", "plain", "then")}
            for j, blocks in more.items()
        }
    return out


def open_moves(
    positions: Sequence[dict[str, Any]], guard: float, z_min: float, gain_min: float
) -> tuple[list[dict[str, Any]], int, int]:
    """The open moves, the number of moves and how many have a plan chosen on both halves.

    A move is open when a plan is real on all layouts together (z at least `z_min`, gain at
    least `gain_min`) and yet no plan is chosen on both halves at the guard. `plays` is the
    move's own number of plays, its extra rows counted in.
    """
    found: list[dict[str, Any]] = []
    moves = settled = 0
    for pos in positions:
        both = whole(pos)
        mean, se = pk.gains(both)
        own = pk.by_layout(both)[3].sum(0)
        halves = [pk.gains(h) for h in pos["halves"]]
        picks = [pk.choose(h, guard) for h in pos["halves"]]
        for j, m in enumerate(pos["moves"]):
            moves += 1
            on = int(picks[0][j] >= 0) + int(picks[1][j] >= 0)
            if on == 2:
                settled += 1
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.where(se[j] > 0, mean[j] / se[j], 0.0)
            real = (z >= z_min) & (mean[j] >= gain_min)
            if not real.any():
                continue
            x = int(np.where(real, mean[j], -np.inf).argmax())
            with np.errstate(divide="ignore", invalid="ignore"):
                half_z = [float(hm[j, x] / hs[j, x]) for hm, hs in halves]
            found.append(
                {
                    "id": pos["id"],
                    "move": m,
                    "plan": pos["plans"][x],
                    "gain": float(mean[j, x]),
                    "se": float(se[j, x]),
                    "z": float(z[x]),
                    "half_z": half_z,
                    "chosen_on": on,
                    "plays": int(own[j]),
                }
            )
    return found, moves, settled


def scored(plans: dict[int, dict[str, Any]], old: dict[int, dict[str, Any]]) -> list:
    """The positions the share is taken over: every legal move played, two or more, no win."""
    return [
        pos
        for i, pos in sorted(plans.items())
        if pos["plans"]
        and i in old
        and pos["moves"] == pos["legal"]
        and old[i]["legal"] == pos["legal"]
        and len(pos["legal"]) >= 2
        and not old[i]["win_legal"]
    ]


def flipped(half: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """The half with a random sign on every play's (plan less no plan): one sign for a play and
    move, so every edge keeps its size and none is real."""
    d = half["then"] - half["plain"][:, :, None]
    sign = rng.choice([-1.0, 1.0], size=half["plain"].shape)
    return {
        "layout": half["layout"],
        "plain": half["plain"],
        "then": half["plain"][:, :, None] + sign[:, :, None] * d,
    }


def placebo(
    positions: Sequence[dict[str, Any]],
    old: dict[int, dict[str, Any]],
    guard: float,
    runs: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """With no real gain anywhere: the mean share of the gaps that "moves", its standard error,
    the same in points squared a move, and the old gaps' own size in that unit."""
    n_moves = sum(len(pos["moves"]) - 1 for pos in positions)
    shares, raw, gaps = [], [], 0.0
    for _ in range(runs):
        tot = np.zeros(3)
        for pos in positions:
            fake = dict(pos, halves=[flipped(h, rng) for h in pos["halves"]])
            points, _ = pk.values(fake, guard)
            plain = [h["plain"] for h in pos["halves"]]
            tot += np.array(pk.moved(old[pos["id"]], plain, points))
        shares.append(tot[0] / tot[1])
        raw.append(tot[0] / n_moves)
        gaps = float(tot[1] / n_moves)
    se = float(np.std(shares, ddof=1) / np.sqrt(runs)) if runs > 1 else float("nan")
    return float(np.mean(shares)), se, float(np.mean(raw)), gaps


def cut_to(pos: dict[str, Any], tiles: Sequence[int]) -> dict[str, Any]:
    """The position as if only these tiles had been played as plans."""
    keep = [k for k, x in enumerate(pos["plans"]) if x in tiles]

    def cut(h: dict[str, Any]) -> dict[str, Any]:
        out = dict(h, then=h["then"][:, :, keep])
        if h.get("more"):
            out["more"] = {j: dict(m, then=m["then"][:, keep]) for j, m in h["more"].items()}
        return out

    return dict(pos, plans=[pos["plans"][k] for k in keep], halves=[cut(h) for h in pos["halves"]])


def cut_check(
    positions: Sequence[dict[str, Any]], sets: dict[str, list[int]], guard: float
) -> list[tuple[int, int, int, float, int]]:
    """Per position with a cut list: (position, chosen plans inside the list, outside it, the
    largest change of a move's value with only the list played, that move)."""
    out = []
    for pos in positions:
        cut = sets.get(str(pos["id"]))
        if cut is None or pos["moves"] != pos["legal"]:
            continue
        points, picks = pk.values(pos, guard)
        tiles = [pos["plans"][x] for p in picks for x in p if x >= 0]
        inside = sum(1 for x in tiles if x in cut)
        less, _ = pk.values(cut_to(pos, cut), guard)
        d = np.concatenate(less).mean(0) - np.concatenate(points).mean(0)
        j = int(np.abs(d).argmax())
        out.append((pos["id"], inside, len(tiles) - inside, float(d[j]), pos["moves"][j]))
    return out


def cut_moved(
    positions: Sequence[dict[str, Any]],
    old: dict[int, dict[str, Any]],
    sets: dict[str, list[int]],
    guard: float,
) -> list[float]:
    """Over the scored positions with a cut list: [sum dA dB with every plan played, the same
    with only the cut list played, sum gA gB], the terms of the share of the old gaps that moved."""
    tot = np.zeros(3)
    for pos in scored({pos["id"]: pos for pos in positions}, old):
        cut = sets.get(str(pos["id"]))
        if cut is None:
            continue
        was = old[pos["id"]]
        plain = [h["plain"] for h in pos["halves"]]
        full = pk.moved(was, plain, pk.values(pos, guard)[0])
        less = pk.moved(was, plain, pk.values(cut_to(pos, cut), guard)[0])
        tot += [full[0], less[0], full[1]]
    return [float(x) for x in tot]


def changes(made: str) -> list[dict[str, Any]]:
    """Per scored position of the converter's output: what the new key changed."""
    rows = []
    for path in sorted(glob.glob(made.rstrip("/\\") + "/plan/pos-*.json")):
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        with open(Path(made) / "plain" / Path(path).name, encoding="utf-8") as f:
            was = json.load(f)
        if len(v["legal"]) < 2 or v.get("win_legal"):
            continue
        new = np.concatenate([np.array(h["points"], float) for h in v["halves"]]).mean(0)
        plain = np.concatenate([np.array(h["points"], float) for h in was["halves"]]).mean(0)
        first = int(np.argsort(-np.array(v["model_logp"], float), kind="stable")[0])
        d = new - plain
        j = int(np.abs(d).argmax())
        picks = v.get("picks") or [[], []]
        rows.append(
            {
                "id": int(v["id"]),
                "legal": [int(m) for m in v["legal"]],
                "largest": float(d[j]),
                "move": int(v["legal"][j]),
                "best_was": int(plain.argmax()),
                "best_new": int(new.argmax()),
                "first": first,
                "lead_was": float(plain.max() - plain[first]),
                "lead_new": float(new.max() - new[first]),
                "first_change": float(d[first]),
                "mean_change": float(d.mean()),
                "both": sum(
                    1
                    for a, b in zip(picks[0], picks[1], strict=False)
                    if a is not None and b is not None
                ),
                "used": sum(1 for half in picks for x in half if x is not None),
            }
        )
    return rows


def part_weights(parts: dict[str, Any], have: set[int]) -> dict[int, float]:
    """A position's weight as in `evkey_score.py`: its part's size over its positions here."""
    weight: dict[int, float] = {}
    for stage in pk.STAGES:
        spec = parts["stages"][stage]
        heavy = set(spec["take_all"])
        for ids in (
            [i for i in spec["ids"] if i in heavy],
            [i for i in spec["ids"] if i not in heavy],
        ):
            got = [i for i in ids if i in have]
            for i in got:
                weight[i] = len(ids) / len(got)
    return weight


def ints(text: str | None) -> set[int]:
    return {int(x) for x in (text or "").split(",") if x}


def show_bands(rows: np.ndarray) -> None:
    for lo, hi, n, here, there, se in by_z(rows):
        print(
            f"   z {lo:>5} to {hi:<4}: {n:4d}; gain on the half {here:+6.2f}; "
            f"on the other {there:+6.2f} (se {se:.2f})"
        )


def show_guard(positions: Sequence[dict[str, Any]]) -> None:
    rows = plan_rows(positions)
    print(f"{len(positions)} positions, {len(rows)} best plans (a move, a half)")
    print("z of a move's best plan on its own half -> the same plan on the other half")
    show_bands(rows)
    print("guard -> the plans chosen and what they gain on the other half")
    table, best, sound = strictest(positions, GUARDS)
    for g, n, total, up, down, less, se in table:
        print(
            f"   guard {g:>3}: {n:4d} chosen; sum {total:+8.1f} (gains {up:+8.1f}, "
            f"losses {down:+7.1f}); under the best by {less:6.1f} (se {se:.1f})"
        )
    print(f"best sum at guard {best}; the strictest guard within one standard error: {sound}")


def show_natural(positions: Sequence[dict[str, Any]]) -> None:
    rows = plan_rows(positions, natural=True)
    print(f"{len(positions)} positions, {len(rows)} natural plans (a move, a half)")
    print("z of the natural plan on the half that names it -> its gain on the other half")
    show_bands(rows)

    def line(label: str, picks: Picks) -> None:
        each = captured(positions, picks)
        print(f"   {label}: {len(each):4d} chosen; sum on the other half {sum(each):+8.1f}")

    print("the natural plan alone, by its guard")
    for g in NATURAL_GUARDS:
        line(f"guard {g:>3}", chosen(positions, float("inf"), g))
    print("every plan alike, by the guard")
    for g in (0.0, *GUARDS[:5]):
        line(f"guard {g:>3}", chosen(positions, g))
    print("the natural plan at guard 0, any other plan at 3")
    line("         ", chosen(positions, 3.0, 0.0))


def show_open(positions: Sequence[dict[str, Any]], guard: float, z: float, gain: float) -> None:
    found, moves, settled = open_moves(positions, guard, z, gain)
    print(
        f"{len(positions)} positions, {moves} moves; a plan chosen on both halves at guard "
        f"{guard}: {settled}; open (a plan with z >= {z} and gain >= {gain} on all layouts "
        f"together, not chosen on both halves): {len(found)}"
    )
    for r in found:
        print(
            f"   position {r['id']:4d} {pk.move_name(r['move']):>6} then {pk.tile(r['plan']):>3}: "
            f"{r['gain']:+5.1f} (se {r['se']:.1f}, z {r['z']:.1f}); halves z "
            f"{r['half_z'][0]:+.1f} / {r['half_z'][1]:+.1f}; chosen on {r['chosen_on']}; "
            f"{r['plays']} plays of the move"
        )
    print("positions: " + ",".join(str(i) for i in sorted({r["id"] for r in found})))


def show_placebo(
    positions: Sequence[dict[str, Any]],
    old: dict[int, dict[str, Any]],
    guards: Sequence[float],
    runs: int,
) -> None:
    n_moves = sum(len(pos["moves"]) - 1 for pos in positions)
    print(f"{len(positions)} positions, {n_moves} moves beside the first choice, {runs} runs")
    rng = np.random.default_rng(11)
    for g in guards:
        share, se, raw, gaps = placebo(positions, old, g, runs, rng)
        print(
            f"   guard {g:>3}: share moved with no real gain {share:+.4f} (se {se:.4f}); "
            f"{raw:+.2f} points squared a move against the old gaps' {gaps:.0f}"
        )


def show_cut(
    positions: Sequence[dict[str, Any]],
    sets: dict[str, list[int]],
    guard: float,
    top: int,
    old: dict[int, dict[str, Any]] | None = None,
) -> None:
    rows = cut_check(positions, sets, guard)
    for i, inside, outside, d, m in rows:
        print(
            f"   position {i:4d}: chosen plans in the cut list {inside} of {inside + outside}; "
            f"largest change of a move's value {d:+5.1f} ({pk.move_name(m)})"
        )
    print(
        f"{len(rows)} positions with more than {top} discards, guard {guard}: chosen plans inside "
        f"the cut list {sum(r[1] for r in rows)}, outside {sum(r[2] for r in rows)}; a move's "
        f"value changed by 3+ points in {sum(abs(r[3]) >= 3 for r in rows)} positions"
    )
    if old is None:
        return
    full, less, gaps = cut_moved(positions, old, sets, guard)
    if gaps > 0:
        kept = f" ({less / full:.0%} of it kept)" if full > 0 else ""
        print(
            f"   share of the old gaps that moved on them: {full / gaps:.3f} with every plan, "
            f"{less / gaps:.3f} with only the cut list{kept}"
        )


def show_changes(made: str, parts: dict[str, Any] | None, top: int) -> None:
    rows = changes(made)
    print(f"{len(rows)} scored positions on the new key")
    for cut in (3, 5, 10, 20):
        n = sum(abs(r["largest"]) >= cut for r in rows)
        print(f"   some move's value changed by {cut}+ points: {n}")
    print(f"   the best move changed: {sum(r['best_was'] != r['best_new'] for r in rows)}")
    print(
        "   the network's first choice is the best move: old player "
        f"{sum(r['best_was'] == r['first'] for r in rows)}, new key "
        f"{sum(r['best_new'] == r['first'] for r in rows)}"
    )
    if rows:
        print(
            "   mean lead of the best move over the first choice: old player "
            f"{np.mean([r['lead_was'] for r in rows]):.2f}, new key "
            f"{np.mean([r['lead_new'] for r in rows]):.2f}"
        )
        print(f"   mean change of a move's value: {np.mean([r['mean_change'] for r in rows]):+.2f}")
    print(
        f"   moves: {sum(len(r['legal']) for r in rows)}; with a plan on both halves "
        f"{sum(r['both'] for r in rows)}; plans used (a move, a half) "
        f"{sum(r['used'] for r in rows)}"
    )
    if parts is not None and rows:
        weight = part_weights(parts, {r["id"] for r in rows})
        tot = sum(weight.get(r["id"], 0.0) for r in rows)
        for cut in (5, 10):
            w = sum(weight.get(r["id"], 0.0) for r in rows if abs(r["largest"]) >= cut)
            print(f"   weighted by parts: {cut}+ points in {w / tot:.1%} of positions")
    print(f"largest changes (top {top}):")
    for r in sorted(rows, key=lambda r: -abs(r["largest"]))[:top]:
        legal = r["legal"]
        print(
            f"   position {r['id']:4d}: {pk.move_name(r['move']):>6} {r['largest']:+6.1f}; "
            f"best move {pk.move_name(legal[r['best_was']])} -> "
            f"{pk.move_name(legal[r['best_new']])}; first choice "
            f"{pk.move_name(legal[r['first']])} {r['first_change']:+.1f}"
        )


def main(argv: Sequence[str]) -> int:
    args = dict(a.split("=", 1) for a in argv if "=" in a)
    cmd = args.get("cmd")
    if cmd == "changes" and "made" in args:
        parts = None
        if "parts" in args:
            with open(args["parts"], encoding="utf-8") as f:
                parts = json.load(f)
        show_changes(args["made"], parts, int(args.get("top", 15)))
        return 0
    needs_key = cmd in ("placebo", "cut")
    if (
        cmd not in ("guard", "natural", "open", "placebo", "cut")
        or "plan" not in args
        or (needs_key and "key" not in args)
    ):
        print(__doc__)
        return 2
    plans = pk.load_plan(args["plan"].split(","))
    only, skip = ints(args.get("ids")), ints(args.get("skip"))
    plans = {i: p for i, p in plans.items() if (not only or i in only) and i not in skip}
    positions = [pos for _, pos in sorted(plans.items()) if pos["plans"]]
    guard = float(args.get("guard", pk.GUARD))
    if cmd == "guard":
        show_guard(positions)
    elif cmd == "natural":
        show_natural(positions)
    elif cmd == "open":
        show_open(positions, guard, float(args.get("z", 2.0)), float(args.get("gain", 5.0)))
    elif cmd == "placebo":
        old = pk.load_old(args["key"].split(","))
        guards = [float(x) for x in args.get("guards", "0.5,1.5,2,2.5").split(",")]
        show_placebo(scored(plans, old), old, guards, int(args.get("runs", 100)))
    else:
        top = int(args.get("top", 4))
        dirs = args["key"].split(",")
        show_cut(positions, pk.plan_sets(dirs, top), guard, top, pk.load_old(dirs))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
