"""Why the stable score does not rank the bots by strength (Task 42b).

    python experiments/diagnose_stable.py cross  --per-band 400 --threads 4
    python experiments/diagnose_stable.py report

Reads Task 42's two labellings of the same 1,650 hands: the stronger bot's
(``runs/p13_mistakes``, ``k3-n128-fast-full``) and the stable search's
(``runs/p13_mistakes_stable``, ``k3-n64-fast-d4`` with the distilled value head). Nothing is
scored again: every legal move already has a stable EV.

``cross`` takes a common pool of positions (every ``k``-th graded decision of every band, so
``--per-band`` of each), replays each one and asks every rung of the ladder for its move
(``agent_action``; the sampled network rungs get their exact move probabilities from the
network's priors instead, so they carry no sampling noise). It writes
``<stable>/cross.jsonl``. ``report`` prints the tables of ``docs/study-results/mistakes.md`` §2:
per band and decision kind on the band's own positions, the consistency of the two searches,
and each rung's loss on the common pool.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
STABLE = ROOT / "runs/p13_mistakes_stable"
STRONG = ROOT / "runs/p13_mistakes"
LADDER = ROOT / "runs/p13_ladder/ladder.json"
# `mahjong._core` comes from MJ_CORE (a frozen package's `python` folder) or this checkout.
sys.path.insert(0, os.environ.get("MJ_CORE", str(ROOT / "python")))
#: Weakest to strongest, as in Task 40's ladder.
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
KINDS = ["early", "mid", "late", "claim", "win", "kong"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def kind(r: dict[str, Any]) -> str:
    """Decision kind: ``win`` (a win is legal), ``claim`` (a pass-or-claim on a discard),
    ``kong`` (an own-turn kong is legal), else a discard by tiles left in the wall:
    ``early`` (60 or more), ``mid`` (30-59), ``late`` (under 30)."""
    first = {m["text"].split()[0] for m in r["moves"]}
    if first & {"win", "self-drawn"}:
        return "win"
    if r["phase"] == "claim":
        return "claim"
    if first & {"added", "concealed"}:
        return "kong"
    if r["wall_left"] >= 60:
        return "early"
    return "mid" if r["wall_left"] >= 30 else "late"


def graded(r: dict[str, Any]) -> bool:
    return not r["forced"] and not r["flat"]


def to_best(r: dict[str, Any]) -> dict[int, float]:
    """Stable loss of every legal move against the stable search's own best (>= 0)."""
    top = max(m["ev"] for m in r["moves"])
    return {m["action"]: top - m["ev"] for m in r["moves"]}


def random_loss(r: dict[str, Any]) -> float:
    """Expected stable loss of a uniformly random legal move: what the position puts at
    stake (0 when every move scores the same)."""
    return mean(list(to_best(r).values()))


def win_action(r: dict[str, Any]) -> int | None:
    """The legal win of a decision, if any."""
    return next(
        (m["action"] for m in r["moves"] if m["text"].split()[0] in ("win", "self-drawn")), None
    )


def sampled_probs(
    priors: dict[int, float], temperature: float | None, win: int | None = None
) -> dict[int, float]:
    """Move probabilities of a network rung: a legal ``win`` is always declared; else greedy
    (all on the top prior) without a temperature, else ``prior ** (1 / t)`` normalized
    (``Agent::NetSampled``: softmax of the scores over ``t``)."""
    if win is not None:
        return {a: float(a == win) for a in priors}
    if not temperature:
        top = max(priors, key=lambda a: priors[a])
        return {a: float(a == top) for a in priors}
    w = {a: max(p, 1e-300) ** (1.0 / temperature) for a, p in priors.items()}
    tot = sum(w.values())
    return {a: x / tot for a, x in w.items()}


def slope(xs: list[float], ys: list[float]) -> float:
    """Least-squares slope of ``ys`` on ``xs``."""
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx if sxx else 0.0


def corr(xs: list[float], ys: list[float]) -> float:
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else 0.0


def ranks(xs: list[float]) -> list[float]:
    """Ranks from 1, ties sharing their mean rank."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in order[i : j + 1]:
            out[k] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(xs: list[float], ys: list[float]) -> float:
    return corr(ranks(xs), ranks(ys))


def boot_ratio(
    groups: dict[Any, tuple[float, float]], n: int = 400, seed: int = 0
) -> tuple[float, float]:
    """95 % percentile range of ``sum(num) / sum(den)`` over groups resampled with
    replacement (``groups``: group -> (num, den); a hand is a group, so its decisions move
    together)."""
    rng = random.Random(seed)
    vals = list(groups.values())
    out = []
    for _ in range(n):
        pick = [vals[rng.randrange(len(vals))] for _ in vals]
        den = sum(d for _, d in pick)
        out.append(sum(x for x, _ in pick) / den if den else float("nan"))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n) - 1]


def by_game(
    rows: list[dict[str, Any]], num: str, den: str | None
) -> dict[Any, tuple[float, float]]:
    """Per hand: (sum of ``num``, sum of ``den`` or the count)."""
    g: dict[Any, list[float]] = {}
    for x in rows:
        t = g.setdefault(x["game"], [0.0, 0.0])
        t[0] += float(x[num])
        t[1] += float(x[den]) if den else 1.0
    return {k: (a, b) for k, (a, b) in g.items()}


def rungs() -> dict[str, dict[str, Any]]:
    d = json.loads(LADDER.read_text(encoding="utf-8"))
    return {r["name"]: r for r in d["rungs"] if r["name"] in BANDS}


# --- cross: every rung's move on a common pool of positions --------------------------------


def pool(per_band: int) -> list[dict[str, Any]]:
    """Every ``k``-th graded stable decision of each band, ``per_band`` of each."""
    out = []
    for b in BANDS:
        rs = [r for r in read_jsonl(STABLE / f"decisions-{b}.jsonl") if graded(r)]
        step = max(1, len(rs) // per_band)
        out += [
            {"band": b, "game": r["game"], "turn": r["turn"], "played": r["played"]}
            for r in rs[::step][:per_band]
        ]
    return out


def _choose(args: tuple[dict[str, Any], list[int], dict[str, str]]) -> dict[str, Any]:
    from mahjong._core import HkState, agent_action

    pos, actions, specs = args
    state = HkState(pos["seed"])
    for a in actions[: pos["turn"]]:
        state.apply(a)
    seed = pos["seed"] * 1000 + pos["turn"] + 7
    picks = {name: int(agent_action(state.copy(), spec, seed)) for name, spec in specs.items()}
    return {k: pos[k] for k in ("band", "game", "turn", "played")} | {"picks": picks}


def stage_cross(per_band: int, threads: int) -> None:
    hands = {h["game"]: h for h in read_jsonl(STRONG / "hands.jsonl")}
    rs = rungs()
    # The sampled network rungs are scored exactly from their priors in `report`.
    specs = {b: rs[b]["spec"] for b in BANDS if not rs[b]["temperature"]}
    out = STABLE / "cross.jsonl"
    # Resumable: positions already in the file are not asked again.
    done = {(c["game"], c["turn"]) for c in read_jsonl(out)} if out.exists() else set()
    jobs = []
    for p in pool(per_band):
        if (p["game"], p["turn"]) in done:
            continue
        h = hands[p["game"]]
        jobs.append(({**p, "seed": h["seed"]}, h["actions"], specs))
    with (
        ProcessPoolExecutor(max(threads, 1)) as ex,
        out.open("a", encoding="utf-8") as f,
    ):
        for n, rec in enumerate(ex.map(_choose, jobs, chunksize=8), 1):
            f.write(json.dumps(rec) + "\n")
            if n % 500 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    print(f"wrote {out} ({len(jobs)} positions)")


# --- report ---------------------------------------------------------------------------------


def band_rows(b: str) -> list[dict[str, Any]]:
    """Graded decisions of band ``b``, with the stronger bot's move EVs beside the stable ones."""
    strong = {
        (r["game"], r["turn"]): r
        for r in read_jsonl(STRONG / f"decisions-{b}.jsonl")
        if not r["forced"]
    }
    rows = []
    for r in read_jsonl(STABLE / f"decisions-{b}.jsonl"):
        if not graded(r):
            continue
        s = strong[r["game"], r["turn"]]
        rows.append(
            {
                "game": r["game"],
                "kind": kind(r),
                "loss": r["loss"],
                "stable_loss": r["stable_loss"],
                "random_loss": random_loss(r),
                "agree_strong": r["played"] == r["best"],
                "agree_stable": r["played"] == r["stable_best"],
                "stable": {m["action"]: m["ev"] for m in r["moves"]},
                "strong": {m["action"]: m["ev"] for m in s["moves"]},
                "strong_se": {m["action"]: m["se"] for m in s["moves"]},
                "prior": {m["action"]: m["prior"] for m in s["moves"]},
            }
        )
    return rows


def consistency(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Do the two searches agree on how much better one move is than another? The pair is
    the network's two top-prior moves (chosen by neither search, so neither search's noise
    picks it). Slope of the stronger search's difference on the stable one: 1 when the
    stable search predicts the full play-outs, 0 when it does not. The stronger search's
    noise does not bias this slope; the stable search's own (small) noise lowers it a little.
    ``noise_share``: the share of the stronger search's spread of differences that its own
    sampling noise explains (an upper bound, from the per-move SEs)."""
    xs, ys, var_noise = [], [], []
    for x in rows:
        top2 = sorted(x["prior"], key=lambda a: -x["prior"][a])[:2]
        if len(top2) < 2:
            continue
        a, b = top2
        xs.append(x["stable"][a] - x["stable"][b])
        ys.append(x["strong"][a] - x["strong"][b])
        var_noise.append(x["strong_se"][a] ** 2 + x["strong_se"][b] ** 2)
    my = mean(ys)
    var_y = mean([(y - my) ** 2 for y in ys])
    return {
        "pairs": len(xs),
        "slope": slope(xs, ys),
        "corr": corr(xs, ys),
        "sd_stable": mean([v * v for v in xs]) ** 0.5,
        "noise_share": min(1.0, mean(var_noise) / var_y) if var_y else float("nan"),
        "sign_agree": mean(
            [float((x > 0) == (y > 0)) for x, y in zip(xs, ys, strict=True) if x and y]
        ),
    }


def cross_losses(cross: list[dict[str, Any]], temps: dict[str, float | None]) -> dict[str, Any]:
    """Each rung's mean stable loss (against the stable best) on the common pool, and its
    share of the random move's loss. Network rungs with a temperature are exact expectations."""
    stable = {}
    priors = {}
    for b in BANDS:
        want = {(c["game"], c["turn"]) for c in cross if c["band"] == b}
        if not want:
            continue
        for r in read_jsonl(STABLE / f"decisions-{b}.jsonl"):
            if (r["game"], r["turn"]) in want:
                stable[r["game"], r["turn"]] = r
        for r in read_jsonl(STRONG / f"decisions-{b}.jsonl"):
            if (r["game"], r["turn"]) in want:
                priors[r["game"], r["turn"]] = {m["action"]: m["prior"] for m in r["moves"]}
    out: dict[str, Any] = {}
    rand = [random_loss(stable[c["game"], c["turn"]]) for c in cross]
    for b in BANDS:
        losses: list[float] = []
        kinds: dict[str, list[float]] = {}
        for c in cross:
            r = stable[c["game"], c["turn"]]
            tb = to_best(r)
            if b in c["picks"]:
                loss = tb[c["picks"][b]]
            else:
                probs = sampled_probs(priors[c["game"], c["turn"]], temps[b], win_action(r))
                loss = sum(p * tb[a] for a, p in probs.items())
            losses.append(loss)
            kinds.setdefault(kind(r), []).append(loss)
        out[b] = {
            "losses": losses,
            "mean": mean(losses),
            "share_of_random": mean(losses) / mean(rand),
            "kinds": {k: mean(v) for k, v in kinds.items()},
            "own_replay": mean(
                [
                    float(c["picks"][b] == c["played"])
                    for c in cross
                    if c["band"] == b and b in c["picks"]
                ]
            ),
        }
    out["random"] = {"mean": mean(rand)}
    return out


def report() -> None:
    rs = rungs()
    print("Own positions (graded decisions)")
    print(
        "| Band | Elo | Graded | Loss vs stronger | Loss vs stable best | Random move's loss "
        "| Share of random (95 % range) | Same move as stable best (95 % range) "
        "| Same move as stronger bot |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    cols: dict[str, list[float]] = {}
    kind_rows = []
    cons_rows = []
    for b in BANDS:
        rows = band_rows(b)
        sl = mean([x["stable_loss"] for x in rows])
        rl = mean([x["random_loss"] for x in rows])
        lo, hi = boot_ratio(by_game(rows, "stable_loss", "random_loss"))
        agree = mean([float(x["agree_stable"]) for x in rows])
        alo, ahi = boot_ratio(by_game(rows, "agree_stable", None))
        vals = {
            "Loss vs stronger": mean([x["loss"] for x in rows]),
            "Loss vs stable best": sl,
            "Random move's loss": rl,
            "Share of random": sl / rl,
            "Same move as stable best": agree,
            "Same move as stronger bot": mean([float(x["agree_strong"]) for x in rows]),
        }
        for k, v in vals.items():
            cols.setdefault(k, []).append(v)
        print(
            f"| {b} | {rs[b]['chess']} | {len(rows):,} | {vals['Loss vs stronger']:.2f} "
            f"| {sl:.2f} | {rl:.2f} | {sl / rl:.2f} ({lo:.2f}-{hi:.2f}) "
            f"| {agree:.1%} ({alo:.1%}-{ahi:.1%}) "
            f"| {vals['Same move as stronger bot']:.1%} |"
        )
        ks: dict[str, list[dict[str, Any]]] = {}
        for x in rows:
            ks.setdefault(x["kind"], []).append(x)
        kind_rows.append((b, len(rows), ks))
        cons_rows.append((b, consistency(rows)))
    elos = [float(rs[b]["chess"]) for b in BANDS]
    print("\nRank correlation with Elo (Spearman; 1 = the measure rises with strength):")
    for k, col in cols.items():
        print(f"- {k}: {spearman(elos, col):+.2f}")
    print(
        "\nBy decision kind: share of graded decisions / loss vs stable best / random move's loss"
    )
    print("| Band | " + " | ".join(KINDS) + " |")
    print("|---|" + "---|" * len(KINDS))
    for b, n, ks in kind_rows:
        cells = []
        for k in KINDS:
            xs = ks.get(k, [])
            cells.append(
                f"{len(xs) / n:.0%} / {mean([x['stable_loss'] for x in xs]):.2f} / "
                f"{mean([x['random_loss'] for x in xs]):.2f}"
            )
        print(f"| {b} | " + " | ".join(cells) + " |")
    print("\nThe two searches on the network's two top-prior moves")
    print(
        "| Band | Pairs | Slope (stronger on stable) | Correlation | Same sign "
        "| Stable diff RMS | Noise share |"
    )
    print("|---|---|---|---|---|---|---|")
    for b, c in cons_rows:
        print(
            f"| {b} | {c['pairs']:,} | {c['slope']:.2f} | {c['corr']:.2f} | {c['sign_agree']:.0%} "
            f"| {c['sd_stable']:.2f} | {c['noise_share']:.0%} |"
        )
    path = STABLE / "cross.jsonl"
    if not path.exists():
        return
    cross = read_jsonl(path)
    cl = cross_losses(cross, {b: rs[b]["temperature"] for b in BANDS})
    print(
        f"\nCommon pool: {len(cross):,} positions; a random move loses {cl['random']['mean']:.2f}"
    )
    print(
        "| Rung | Elo | Mean loss vs stable best (95 % range) | Share of random | "
        + " | ".join(KINDS)
        + " | Replays own move |"
    )
    print("|---|---|---|---|" + "---|" * len(KINDS) + "---|")
    for b in BANDS:
        c = cl[b]
        rep = "exact" if rs[b]["temperature"] else f"{c['own_replay']:.0%}"
        lo, hi = boot_ratio({i: (x, 1.0) for i, x in enumerate(c["losses"])})
        print(
            f"| {b} | {rs[b]['chess']} | {c['mean']:.2f} ({lo:.2f}-{hi:.2f}) "
            f"| {c['share_of_random']:.2f} | "
            + " | ".join(f"{c['kinds'].get(k, float('nan')):.2f}" for k in KINDS)
            + f" | {rep} |"
        )
    means = [cl[b]["mean"] for b in BANDS]
    print(
        f"\nRank correlation of the pool loss with Elo: {spearman(elos, means):+.2f} "
        "(-1 = falls with strength)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["cross", "report"])
    ap.add_argument("--per-band", type=int, default=400)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "cross":
        stage_cross(a.per_band, a.threads)
    else:
        report()


if __name__ == "__main__":
    main()
