"""Stored per-move figures against the answer key: how close they are, by stage and by part.

Study: docs/study-results/2026-12-23-move-ev.md.

A figures file is one JSON line a position, `{"id": 12, "moves": [{"move": 31, "ev": -3.2}, ...]}`
(the shape `evkey_score.py rows=` reads): a figure for every legal move, in points. A key folder
holds two halves a position, and the same positions keyed again with another seed give two more
a folder. With h_1 .. h_H the halves' figures of a move, M their mean and X the stored figure:

    typical miss   the root of the mean, over moves, of the mean over pairs of halves of
                   (X - h_i)(X - h_j): the key's own noise drops out
    within 5       |X - M| <= 5
    gap within 5   the same for a move's gap to the position's best move (X's best, M's best)
    offset         the mean of X - M
    exact          the share within 5 that an exact figure would reach on this key
    line           the share within 5 carried to a noiseless key: the straight line through the
                   shares against the middle of 1, 2, .. H halves, read at zero
    slope          M on X over a position's moves, each less the position's mean: under 1 the
                   figures spread the moves too far apart, over 1 too little
    gain           points a decision over the network's first choice when the figure's top move
                   is played, scored on M; beside it every half but one deciding and the last
                   one scoring, and the middle's own best move (which reads high)
    level, gaps    the typical miss taken apart: the miss of a position's level (the mean of its
                   moves' figures) and of its moves' gaps to that level; their squares add up
                   to the typical miss's

    python experiments/evclose_rows.py rows=<name>=<file>[:<field>][,<name>=<file>...]
        key=<key dir>[,<dir>] [new_key=<key dir>[,<dir>] ids=<picked ids.json>]
        [design=<name> plan=<dir>[,<dir>] early=<grid dir> middle=<grid dir> late=<grid dir>
         [new_plan=<dir>[,<dir>] new_early=<dir> new_middle=<dir> new_late=<dir>]]
        [mixes=<name>=<a>+<b>[@<share>|@<early>/<middle>/<late>][,<name>=...]]
        [splits=<name>=<a>+<b>[:policy][@<level>~<gap>|@<l>~<g>/<l>~<g>/<l>~<g>][,...]]
        [base=<name>] [split=experiments/evclose_split.json]
        [parts=experiments/evkey_parts_bench.json] [mix=own|once] [wins=keep|drop]
        [min_halves=2|early:2,middle:2,late:4] [boot=2000] [out=<file>]

`key` folders key the benchmark's positions (the split's tuning and held-out halves), `new_key`
folders the positions of `ids` (`picked: {early, mid, late}`, used for nothing before). A
position counts with every half found for it, and only when every named version has a figure
for each of its legal moves, so the versions stand on the same positions. mix=own (the default)
counts a position by how many of the benchmark's positions it stands for: the key holds every
hard position of a stage and a sample of the others; a position of `ids` stands with the
sampled ones. `design=` adds the phone's fixed design of the answer-key study (section 15) from
its stored grids as one more version. `base=` adds each other version less that one, with the
same redraws of the positions. wins=drop leaves out the positions where a win is legal, and
min_halves the positions with fewer halves than that (one number, or one a stage).

`mixes=` adds a version whose figure is a share of version `<a>`'s and the rest of `<b>`'s.
`splits=` does so with two shares: one for a position's level (the mean of its moves' figures;
with `:policy` the mean weighed by the network's chances of the moves, which is the figure of
the network's own play) and one for each move's gap to that level. With no share given, a
stage's shares are the ones
of 0, 0.05, .. 1 with the smallest typical miss on that stage's tuning positions (counted as
`mix=` says; a stage with none takes the shares of every tuning position together). So the
tuning rows fit a mix and only the other sets judge it.

Reads no real hidden tile: of a key file only `legal`, `model_logp`, `discards`, `win_legal`
and `halves[].points`; of a grid what `evclose_margin.py` reads.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

STAGES = ("early", "middle", "late")
PART_NAMES = {"early": "early", "middle": "mid", "late": "late"}  # as the parts file names them
WITHIN = 5.0
#: A position's sums over its moves, then its per-decision figures (`one` counts the position).
COLS = (
    "n",
    "sq",
    "in5",
    "gap5",
    "off",
    "exact",
    "s2",
    "midvar",
    "line",
    "sxy",
    "sxx",
    "lev",
    "gap",
)
ONES = ("one", "pick", "loo", "up")
#: The shares tried for a mix: the first version's part of the mixed figure.
SHARES = tuple(round(0.05 * k, 2) for k in range(21))
SETS = (
    ("never tuned", ("held_out", "new")),
    ("held-out", ("held_out",)),
    ("never-used", ("new",)),
    ("tuning", ("tuning",)),
    ("every", ("tuning", "held_out", "new")),
)
Rec = dict[str, Any]
#: A version's figures: per position, one array over its legal moves a block.
Figures = dict[int, list[np.ndarray]]


def _sibling(name: str) -> Any:
    """Another script of this folder (the folder is no package)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


eh = _sibling("evclose_halves")


def read_figures(path: Path, field: str = "ev") -> dict[int, dict[int, float]]:
    """A figures file: per position, a move's figure by its action code."""
    out: dict[int, dict[int, float]] = {}
    with path.open(encoding="utf-8") as f:
        for text in f:
            if text.strip():
                r = json.loads(text)
                out[int(r["id"])] = {
                    int(m["move"]): float(m[field]) for m in r["moves"] if m.get(field) is not None
                }
    return out


def read_keys(dirs: list[str], ids: list[int]) -> dict[int, Rec]:
    """Per position with a key file in some folder: its legal moves, the network's first
    choice and every half found for it (two a folder)."""
    out: dict[int, Rec] = {}
    for i in ids:
        files: list[np.ndarray] = []
        rec: Rec = {}
        for d in dirs:
            p = Path(d) / f"pos-{i:05d}.json"
            if not p.exists():
                continue
            key = json.loads(p.read_text(encoding="utf-8-sig"))
            halves = key.get("halves") or []
            if len(halves) < 2:
                continue
            moves = [int(m) for m in key["legal"]]
            if not rec:
                rec = {
                    "id": i,
                    "legal": moves,
                    "m0": int(np.argmax(key["model_logp"])),
                    "p": chances(key["model_logp"]),
                    "discards": int(key.get("discards", 0)),
                    "win": bool(key.get("win_legal")),
                    "claim": eh.PASS in moves,
                }
            elif moves != rec["legal"]:
                raise ValueError(f"position {i}: the key folders list other moves")
            files.append(
                np.array([np.asarray(h["points"], dtype=float).mean(0) for h in halves[:2]])
            )
        if rec:
            rec["halves"] = np.concatenate(files)
            out[i] = rec
    return out


def chances(logp: list[float]) -> np.ndarray:
    """The network's chances of a position's legal moves from their log chances."""
    v = np.exp(np.asarray(logp, dtype=float) - np.max(logp))
    return np.asarray(v / v.sum())


def line_weights(halves: int) -> np.ndarray:
    """What turns the shares within 5 of the middle of 1, 2, .. `halves` halves into the
    straight line's value at a noiseless key (as `evclose_halves.at_zero` at degree 1)."""
    v = np.array([1.0 / k for k in range(1, halves + 1)])
    return np.asarray(np.linalg.pinv(np.stack([v, np.ones_like(v)], axis=1))[1])


def position_sums(key: Rec, xs: list[np.ndarray]) -> np.ndarray:
    """A position's `COLS` and `ONES` for a version whose figures are `xs` (one array a block
    of the version; the blocks are averaged)."""
    hs, m0 = key["halves"], key["m0"]
    mid, s2 = hs.mean(0), hs.var(0, ddof=1)
    o = dict.fromkeys((*COLS, *ONES), 0.0)
    o.update(n=float(hs.shape[1]), s2=float(s2.sum()), midvar=float((s2 / len(hs)).sum()), one=1.0)
    o["exact"] = float((np.abs(eh.contrasts(hs)) <= WITHIN).mean(0).sum())
    h_level = hs.mean(1)  # a half's level, and its moves' gaps to it
    h_gaps = hs - h_level[:, None]
    for x in xs:
        d = x - mid
        xc, mc = x - x.mean(), mid - mid.mean()
        o["sq"] += float(eh.pair_miss(x, hs).sum()) / len(xs)
        level_sq = (x.mean() - h_level.mean()) ** 2 - h_level.var(ddof=1) / len(hs)
        o["lev"] += float(len(x) * level_sq) / len(xs)
        o["gap"] += float(eh.pair_miss(xc, h_gaps).sum()) / len(xs)
        o["in5"] += float((np.abs(d) <= WITHIN).sum()) / len(xs)
        o["gap5"] += float((np.abs((x - x.max()) - (mid - mid.max())) <= WITHIN).sum()) / len(xs)
        o["off"] += float(d.sum()) / len(xs)
        o["sxy"] += float((xc * mc).sum()) / len(xs)
        o["sxx"] += float((xc * xc).sum()) / len(xs)
        o["pick"] += float(mid[int(np.argmax(x))] - mid[m0]) / len(xs)
    o["line"] = float(line_weights(len(hs)) @ np.array(eh.in5_by_size(xs, hs)))
    o["loo"] = eh.leave_one_out(hs, m0)
    o["up"] = float(mid.max() - mid[m0])
    return np.array([o[k] for k in (*COLS, *ONES)])


def figures(t: np.ndarray) -> dict[str, np.ndarray]:
    """A set's figures from its weighted sums `t` (the last axis as `COLS` then `ONES`)."""
    c = {k: t[..., j] for j, k in enumerate((*COLS, *ONES))}
    n = c["n"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "miss": np.sign(c["sq"]) * np.sqrt(np.abs(c["sq"]) / n),
            "level": np.sign(c["lev"]) * np.sqrt(np.abs(c["lev"]) / n),
            "gaps": np.sign(c["gap"]) * np.sqrt(np.abs(c["gap"]) / n),
            "in5": 100 * c["in5"] / n,
            "gap5": 100 * c["gap5"] / n,
            "off": c["off"] / n,
            "exact": 100 * c["exact"] / n,
            "half_noise": np.sqrt(c["s2"] / n),
            "mid_noise": np.sqrt(c["midvar"] / n),
            "line": 100 * c["line"] / n,
            "slope": c["sxy"] / c["sxx"],
            "pick": c["pick"] / c["one"],
            "loo": c["loo"] / c["one"],
            "up": c["up"] / c["one"],
        }


def redraws(groups: list[str], boot: int, rng: np.random.Generator) -> np.ndarray:
    """`boot` redraws of the positions, each group redrawn within itself: (boot, positions)."""
    cols = []
    for g in sorted(set(groups)):
        at = np.array([i for i, k in enumerate(groups) if k == g])
        cols.append(at[rng.integers(0, len(at), size=(boot, len(at)))])
    return np.concatenate(cols, axis=1) if cols else np.zeros((boot, 0), dtype=int)


def set_figures(sums: np.ndarray, w: np.ndarray, idx: np.ndarray) -> tuple[Rec, Rec]:
    """A set's figures, and the same on every redraw `idx` of its positions."""
    here = figures((w[:, None] * sums).sum(0))
    drawn = figures((w[idx][:, :, None] * sums[idx]).sum(1))
    return here, drawn


def mixed(
    a: list[np.ndarray],
    b: list[np.ndarray],
    share: float,
    gap: float | None = None,
    weigh: np.ndarray | None = None,
) -> list[np.ndarray]:
    """A mix's figures, block by block (a version with fewer blocks repeats them): `share` of
    version `a`'s level (the mean of a position's figures, weighed by `weigh` when given) and
    the rest of version `b`'s, and `gap` of `a`'s gaps to its level and the rest of `b`'s. With
    no `gap` it is `share`: the figures themselves are mixed."""
    gap = share if gap is None else gap
    out = []
    for j in range(max(len(a), len(b))):
        xa, xb = a[j % len(a)], b[j % len(b)]
        la, lb = (xa.mean(), xb.mean()) if weigh is None else (weigh @ xa, weigh @ xb)
        out.append(share * la + (1.0 - share) * lb + gap * (xa - la) + (1.0 - gap) * (xb - lb))
    return out


def fitted_share(
    keys: list[Rec],
    a: list[list[np.ndarray]],
    b: list[list[np.ndarray]],
    w: np.ndarray,
    split: bool = False,
    policy: bool = False,
) -> tuple[float, float]:
    """The shares of `a` (level, gap) in a mix with `b` with the smallest typical miss on these
    positions, each counted `w`: the first such values of `SHARES`. Without `split` the two
    are one share; with `policy` a level is weighed by the network's chances of the moves."""
    best, at = math.inf, (SHARES[0], SHARES[0])
    for share in SHARES:
        for gap in SHARES if split else (share,):
            sq = 0.0
            for key, xa, xb, wi in zip(keys, a, b, w, strict=True):
                xs = mixed(xa, xb, share, gap, key["p"] if policy else None)
                sq += wi * sum(float(eh.pair_miss(x, key["halves"]).sum()) for x in xs) / len(xs)
            if sq < best - 1e-9:
                best, at = sq, (share, gap)
    return at


def span(v: np.ndarray, form: str = "{:.1f}") -> str:
    if len(v) == 0:
        return ""
    return f"({form.format(np.percentile(v, 5))} to {form.format(np.percentile(v, 95))})"


def design_figures(args: dict[str, str], pre: str, ids: dict[str, list[int]]) -> Figures:
    """The phone's fixed design from its stored grids: per position the figures of each block."""
    em = _sibling("evclose_margin")
    keys = args["key" if not pre else "new_key"].split(",")
    base, blocks = int(args.get("base_layouts", 128)), int(args.get("blocks", 2))
    out: Figures = {}
    for st in STAGES:
        if pre + st not in args or not ids.get(st):
            continue
        plan = args.get(pre + "plan", "").split(",")
        for r in em.load(plan, args[pre + st], keys, sorted(ids[st]), st, base, blocks):
            out[r["id"]] = [x for x, _ in r["blocks"]]
    return out


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    boot, own = int(args.get("boot", 2000)), args.get("mix", "own") != "once"
    drop_wins = args.get("wins", "keep") == "drop"
    least = dict.fromkeys(STAGES, 2)
    for item in args.get("min_halves", "2").split(","):
        stage, _, number = item.rpartition(":")
        least.update({stage: int(number)} if stage else dict.fromkeys(STAGES, int(number)))
    here = Path(__file__)
    split = json.loads(
        Path(args.get("split", str(here.with_name("evclose_split.json")))).read_text(
            encoding="utf-8"
        )
    )
    bench = json.loads(
        Path(args.get("parts", str(here.with_name("evkey_parts_bench.json")))).read_text(
            encoding="utf-8"
        )
    )["stages"]
    picked: dict[str, list[int]] = {}
    if "ids" in args:
        raw = json.loads(Path(args["ids"]).read_text(encoding="utf-8"))["picked"]
        picked = {st: sorted(int(i) for i in raw.get(PART_NAMES[st], [])) for st in STAGES}

    # The positions: id -> (stage, part, kind).
    where: dict[int, tuple[str, str, str]] = {}
    old: dict[str, list[int]] = {st: [] for st in STAGES}
    for st in STAGES:
        hard = set(bench[PART_NAMES[st]].get("take_all", []))
        listed = set(bench[PART_NAMES[st]].get("ids", []))
        for part in ("tuning", "held_out"):
            for i in split[part][st]:
                if i in listed:
                    where[int(i)] = (st, part, "hard" if i in hard else "sampled")
                    old[st].append(int(i))
        for i in picked.get(st, []):
            where.setdefault(i, (st, "new", "new"))
    new_ids = sorted(i for i, v in where.items() if v[1] == "new")
    keys = read_keys(args["key"].split(","), sorted(i for i, v in where.items() if v[1] != "new"))
    if "new_key" in args:
        keys.update(read_keys(args["new_key"].split(","), new_ids))

    versions: dict[str, Figures] = {}
    for item in args.get("rows", "").split(","):
        if item:
            name, spec = item.split("=", 1)
            path, _, field = spec.rpartition(":") if ":" in spec[2:] else (spec, "", "ev")
            stored = read_figures(Path(path), field or "ev")
            versions[name] = {
                i: [np.array([stored[i][m] for m in k["legal"]])]
                for i, k in keys.items()
                if i in stored and all(m in stored[i] for m in k["legal"])
            }
    if "design" in args:
        got = design_figures(args, "", old)
        got.update(design_figures(args, "new_", picked) if "new_key" in args else {})
        versions[args["design"]] = {i: v for i, v in got.items() if i in keys}
    if not versions:
        raise SystemExit("name at least one version: rows=<name>=<file> or design=<name>")

    few = sorted(i for i, k in keys.items() if len(k["halves"]) < least[where[i][0]])
    wins = sorted(i for i, k in keys.items() if k["win"])
    kept = [
        i
        for i in sorted(keys)
        if i not in few
        and not (drop_wins and keys[i]["win"])
        and all(i in v for v in versions.values())
    ]

    def counted(ids: list[int], st: str) -> np.ndarray:
        """What each of a stage's positions counts."""
        hard = set(bench[PART_NAMES[st]].get("take_all", []))
        n_rest = len(bench[PART_NAMES[st]].get("ids", [])) - len(hard)
        kinds = [where[i][2] for i in ids]
        return eh.mix_weights(kinds, len(hard), n_rest) if own else np.ones(len(ids))

    mix_notes: list[str] = []
    asked = [(kind, item) for kind in ("mixes", "splits") for item in args.get(kind, "").split(",")]
    for kind, item in asked:
        if not item:
            continue
        split_mix = kind == "splits"
        name, spec = item.split("=", 1)
        pair, _, given = spec.partition("@")
        pair, _, level_by = pair.partition(":")
        a, _, b = pair.partition("+")
        if name in versions or a not in versions or b not in versions:
            raise SystemExit(
                f"{kind}={item}: a new name, then two of the versions {list(versions)}"
            )
        if level_by not in ("", "policy") or (level_by and not split_mix):
            raise SystemExit(f"{kind}={item}: only a split mix takes `:policy` after its pair")
        by_policy = level_by == "policy"
        share: dict[str, tuple[float, float]] = {}
        if given:
            said_shares = [
                (float(x.partition("~")[0]), float(x.rpartition("~")[2])) for x in given.split("/")
            ]
            if len(said_shares) not in (1, len(STAGES)) or ("~" in given) != split_mix:
                raise SystemExit(
                    f"{kind}={item}: one {'<level>~<gap>' if split_mix else 'share'}, or one a"
                    f" stage ({'/'.join(STAGES)})"
                )
            said_shares *= len(STAGES) // len(said_shares)
            share = dict(zip(STAGES, said_shares, strict=True))
            how = "as given"
        else:
            tuning = {
                st: [i for i in kept if where[i][0] == st and where[i][1] == "tuning"]
                for st in STAGES
            }
            every = [i for st in STAGES for i in tuning[st]]
            if not every:
                raise SystemExit(f"{kind}={item}: no tuning position to fit on; give the share")
            w_every = np.concatenate([counted(tuning[st], st) for st in STAGES])
            for st in STAGES:
                on, w_on = (tuning[st], counted(tuning[st], st)) if tuning[st] else (every, w_every)
                share[st] = fitted_share(
                    [keys[i] for i in on],
                    [versions[a][i] for i in on],
                    [versions[b][i] for i in on],
                    w_on,
                    split_mix,
                    by_policy,
                )
            how = "fitted a stage on the tuning positions"
        versions[name] = {
            i: mixed(
                versions[a][i],
                versions[b][i],
                *share[where[i][0]],
                keys[i]["p"] if by_policy else None,
            )
            for i in kept
        }
        said = ", ".join(
            f"{st} {share[st][0]:.2f} of the level and {share[st][1]:.2f} of the gaps"
            if split_mix
            else f"{st} {share[st][0]:.2f}"
            for st in STAGES
        )
        if by_policy:
            how += "; a level is weighed by the network's chances of the moves"
        mix_notes.append(f"mix {name}: the share of {a} is {said} (the rest {b}), {how}")
    base = args.get("base")
    if base is not None and base not in versions:
        raise SystemExit(f"base={base} is not one of the versions: {list(versions)}")
    sums = {n: {i: position_sums(keys[i], v[i]) for i in kept} for n, v in versions.items()}

    mix = "the benchmark's own mix" if own else "every position once"
    lines = [
        f"positions counted in {mix}; {len(kept)} of {len(where)} positions have a key and a"
        f" figure for every legal move in every version; too few halves ({least}): {few};"
        f" a win is legal on {len(wins)} keyed positions"
        + (" (left out)" if drop_wins else " (kept)"),
        *mix_notes,
    ]
    head = (
        "set          stage   hard+sampled+never-used, halves a position | typical miss (90 %"
        " range) | figures within 5 (range) | gap to the best move within 5 | offset (range) |"
        " an exact figure within 5 | the key's own noise: a half, the middle | within 5 at a"
        " noiseless key | slope | gain over the first choice: the figure's top move (range),"
        " every half but one decides, the middle's best move (reads high) | the typical miss"
        " apart: a position's level, its moves' gaps to it"
    )
    less = (
        "set          stage   | typical miss | figures within 5 | gap to the best move within 5"
        " | gain over the first choice (each with the 90 % range of the difference)"
    )
    blocks: dict[str, list[str]] = {n: [f"{n}", head] for n in versions}
    diffs: dict[str, list[str]] = {
        n: [f"{n} less {base}, on the same redraws of the positions", less]
        for n in versions
        if base is not None and n != base
    }
    for label, parts in SETS:
        scopes = [(st, [st]) for st in STAGES] + [("all", list(STAGES))]
        for scope, stages in scopes:
            ids, w_parts, groups = [], [], []
            for st in stages:
                mine = [i for i in kept if where[i][0] == st and where[i][1] in parts]
                if not mine:
                    continue
                w_parts.append(counted(mine, st))
                ids += mine
                groups += [f"{st}/{where[i][2]}" for i in mine]
            if not ids or (scope == "all" and len({g.split("/")[0] for g in groups}) < 2):
                continue
            w = np.concatenate(w_parts)
            idx = redraws(groups, boot, np.random.default_rng(23))
            kinds = [where[i][2] for i in ids]
            count = "+".join(str(kinds.count(k)) for k in ("hard", "sampled", "new"))
            halves = sum(len(keys[i]["halves"]) for i in ids) / len(ids)
            made = {n: set_figures(np.array([sums[n][i] for i in ids]), w, idx) for n in versions}
            for n, (s, d) in made.items():
                blocks[n].append(
                    f"{label:<12} {scope:<7} {count:<11} {halves:3.1f} |"
                    f" {s['miss']:5.2f} {span(d['miss'])} | {s['in5']:5.1f} % {span(d['in5'])} |"
                    f" {s['gap5']:5.1f} % | {s['off']:+5.2f} {span(d['off'], '{:+.2f}')} |"
                    f" {s['exact']:5.1f} % | {s['half_noise']:5.2f}, {s['mid_noise']:5.2f} |"
                    f" {s['line']:5.1f} % {span(d['line'])} | {s['slope']:4.2f} |"
                    f" {s['pick']:+5.2f} {span(d['pick'], '{:+.2f}')}, {s['loo']:+5.2f},"
                    f" {s['up']:+5.2f} | {s['level']:5.2f}, {s['gaps']:5.2f}"
                )
            for n in diffs:
                assert base is not None
                (s, d), (s0, d0) = made[n], made[base]
                diffs[n].append(
                    f"{label:<12} {scope:<7} |"
                    f" {s['miss'] - s0['miss']:+5.2f} {span(d['miss'] - d0['miss'], '{:+.2f}')} |"
                    f" {s['in5'] - s0['in5']:+5.1f} {span(d['in5'] - d0['in5'], '{:+.1f}')} |"
                    f" {s['gap5'] - s0['gap5']:+5.1f} {span(d['gap5'] - d0['gap5'], '{:+.1f}')} |"
                    f" {s['pick'] - s0['pick']:+5.2f} {span(d['pick'] - d0['pick'], '{:+.2f}')}"
                )
    for n in versions:
        lines += ["", *blocks[n]]
    for n in diffs:
        lines += ["", *diffs[n]]
    text = "\n".join(lines) + "\n"
    if "out" in args:
        Path(args["out"]).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
