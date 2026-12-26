"""How well a weighing network tells guessed hands apart at ONE seen choice (plan 2026-11-16
Task 82; study `docs/study-results/2026-12-23-move-ev.md`).

The sampler compares guessed hands of a seat at the same seen choice. A network's error that is the
same for every guessed hand cancels there. What counts is the error of the odds between hands.

For held-out practice hands of the key's network (seeds that are multiples of 20, as the fits held
them out), every turn decision with a discard drawn from the teacher's own odds is kept. The mover's
real hand and K hands with one to three tiles swapped for unseen ones form a group. Each network's
log chance of the seen discard is read for every hand of the group, on the mover's own input row.

Printed: sums only. No tile, no hand, no row.

    python experiments/within_decision.py --student <student dir> --teacher <mjnn> --hands 400
        --out within.json [--whole s64x3,s32x1] [--pairs tt32w,tt16w] [--k 8] [--first 0]

`--whole` names whole-row networks (`<student dir>/<tag>.mjnn`), `--pairs` fitted pairs
(`<tag>.pt` with `<tag>-result.json`, as `two_tower.py` writes them).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sampler_student as ss  # noqa: E402
import torch  # noqa: E402
import two_tower as tt  # noqa: E402
from mahjong._core import net_forward, net_inputs  # noqa: E402
from mahjong.rl.distill_value import hand_states, mover  # noqa: E402

NUM_ACTIONS = ss.NUM_ACTIONS
WHOLE = ["s64x3", "s32x1", "s8x1", "s96x4", "s16x1"]
PAIRS = ["tt32all", "tt16all", "tt8all"]
SWAPS = [1, 1, 1, 1, 2, 2, 3, 3]


def swapped(s: Any, seat: int, kind: int, j: int, rng: np.random.Generator) -> Any:
    """The same turn with `j` concealed tiles of the mover swapped for unseen ones; the thrown kind
    and the drawn tile stay. None when it cannot be built or nothing changed."""
    obs = s.observation(seat)
    hand = list(s.hand(seat))
    drawn = obs["last_drawn"]
    unseen = list(obs["unseen"])[:34]
    pool = list(hand)
    pool.remove(kind)
    if drawn is not None and drawn != kind:
        pool.remove(drawn)
    bag = [t for t in range(34) for _ in range(unseen[t])]
    if len(pool) < j or len(bag) < j:
        return None
    outs = [pool[i] for i in rng.choice(len(pool), size=j, replace=False)]
    ins = [bag[i] for i in rng.choice(len(bag), size=j, replace=False)]
    if set(outs) & set(ins):
        return None
    new = list(hand)
    for t in outs:
        new.remove(t)
    new += ins
    return s.with_hand(sorted(new), drawn)


def rows_of(teacher: str, states: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    """The movers' input rows and the legal masks."""
    xb, _, (inp, _) = net_inputs(teacher, states)
    x = np.frombuffer(xb, dtype="<f4").reshape(len(states), inp).copy()
    legal = np.zeros((len(states), NUM_ACTIONS), dtype=bool)
    for i, s in enumerate(states):
        legal[i, list(s.legal_actions())] = True
    return x, legal


def whole_logits(path: Path, x: np.ndarray) -> np.ndarray:
    out = []
    for lo in range(0, len(x), 4096):
        yb, (_, width) = net_forward(str(path), x[lo : lo + 4096].astype("<f4").tobytes())
        y = np.frombuffer(yb, dtype="<f4").reshape(-1, width)
        out.append(y[:, :NUM_ACTIONS].copy())
    return np.concatenate(out)


def pair_logits(stu: Path, tag: str, x: np.ndarray) -> np.ndarray:
    model = tt.load(stu, tag)
    xb = torch.from_numpy(x).clone()
    xb[:, torch.from_numpy(ss.MARKS)] = 0.0
    out = []
    with torch.no_grad():
        for lo in range(0, len(xb), 2048):
            out.append(model(xb[lo : lo + 2048]).numpy())
    return np.concatenate(out)


def log_odds(logits: np.ndarray, legal: np.ndarray) -> np.ndarray:
    z = np.where(legal, logits.astype(np.float64), -1e9)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def batch(
    stu: Path,
    teacher: str,
    spec: str,
    hands: range,
    k: int,
    rng: np.random.Generator,
    whole: list[str],
    pairs: list[str],
) -> dict[str, np.ndarray]:
    """One batch of held-out hands: per row the group, the swaps, and each network's readings."""
    # 1. The kept turn decisions, and a discard drawn from the teacher's odds.
    real: list[Any] = []
    for h in hands:
        seed = ss.SEED0 + ss.HOLD * h
        for s in hand_states(seed, spec):
            codes = s.legal_actions()
            if s.phase() != "turn" or len(codes) < 2 or ss.WIN_CODES.intersection(codes):
                continue
            real.append(s)
    x0, legal0 = rows_of(teacher, real)
    lp0 = log_odds(whole_logits(Path(teacher), x0), legal0)
    acts = np.array([rng.choice(NUM_ACTIONS, p=np.exp(r) / np.exp(r).sum()) for r in lp0])
    keep = np.nonzero(acts < 34)[0]
    del x0
    # 2. The groups: the real hand, then the swapped hands.
    states: list[Any] = []
    group: list[int] = []
    swaps: list[int] = []
    act: list[int] = []
    for g, i in enumerate(keep):
        s, kind = real[i], int(acts[i])
        seat = mover(s)
        states.append(s)
        group.append(g)
        swaps.append(0)
        act.append(kind)
        for j in (SWAPS * (k // len(SWAPS) + 1))[:k]:
            s2 = swapped(s, seat, kind, j, rng)
            if s2 is None:
                continue
            codes = s2.legal_actions()
            if kind not in codes or ss.WIN_CODES.intersection(codes):
                continue
            states.append(s2)
            group.append(g)
            swaps.append(j)
            act.append(kind)
    x, legal = rows_of(teacher, states)
    n, ac = len(states), np.array(act)
    lt_all = log_odds(whole_logits(Path(teacher), x), legal)
    out = {
        "grp": np.array(group),
        "swp": np.array(swaps),
        "turns": np.array([len(real)]),
        "lt": lt_all[np.arange(n), ac],
    }
    for tag in whole + pairs:
        if tag in whole:
            path = stu / f"{tag}.mjnn"
            if not path.exists():
                continue
            logits = whole_logits(path, x)
        else:
            if not (stu / f"{tag}.pt").exists():
                continue
            logits = pair_logits(stu, tag, x)
        ls_all = log_odds(logits, legal)
        out["ls:" + tag] = ls_all[np.arange(n), ac]
        out["kl:" + tag] = (np.exp(lt_all) * np.where(legal, lt_all - ls_all, 0.0)).sum(1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--student", type=Path, required=True, help="the folder with the fits")
    ap.add_argument("--teacher", required=True, help="the key's network (an MJNN file)")
    ap.add_argument("--hands", type=int, default=150)
    ap.add_argument("--first", type=int, default=0, help="skip this many held-out hands")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--step", type=int, default=25, help="hands a batch")
    ap.add_argument("--whole", default=",".join(WHOLE))
    ap.add_argument("--pairs", default=",".join(PAIRS))
    a = ap.parse_args()
    torch.set_num_threads(2)
    teacher = a.teacher.replace("\\", "/")
    spec = f"net:path={teacher},temperature=1"
    rng = np.random.default_rng(a.seed)
    t0 = time.perf_counter()
    parts: list[dict[str, np.ndarray]] = []
    base = 0
    for lo in range(a.first, a.first + a.hands, a.step):
        b = batch(
            a.student,
            teacher,
            spec,
            range(lo, min(lo + a.step, a.first + a.hands)),
            a.k,
            rng,
            [t for t in a.whole.split(",") if t],
            [t for t in a.pairs.split(",") if t],
        )
        b["grp"] = b["grp"] + base
        base = int(b["grp"].max()) + 1
        parts.append(b)
        print(
            f"hands to {lo + a.step}: {base} groups, {time.perf_counter() - t0:.0f} s", flush=True
        )
    d = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    grp, swp, lt = d["grp"], d["swp"], d["lt"]
    n = len(grp)
    is_real = swp == 0
    first = np.zeros(base, dtype=np.int64)
    first[grp[is_real]] = np.nonzero(is_real)[0]
    base_t = lt - lt[first[grp]]
    order = np.argsort(grp, kind="stable")
    groups = [g for g in np.split(order, np.nonzero(np.diff(grp[order]))[0] + 1) if len(g) >= 3]

    def hands_kl(lw: np.ndarray, lv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Over a group's hands, with the same prior chance for each: the teacher's shares against a
        network's, in nats (both directions), one value a group."""
        fwd, rev = [], []
        for part in groups:
            w = lw[part] - np.logaddexp.reduce(lw[part])
            v = lv[part] - np.logaddexp.reduce(lv[part])
            fwd.append(float((np.exp(w) * (w - v)).sum()))
            rev.append(float((np.exp(v) * (v - w)).sum()))
        return np.array(fwd), np.array(rev)

    out: dict[str, Any] = {
        "hands": a.hands,
        "first": a.first,
        "k": a.k,
        "seed": a.seed,
        "turn_decisions": int(d["turns"].sum()),
        "groups": int(base),
        "groups_of_3": len(groups),
        "rows": int(n),
        "rows_by_swaps": {str(j): int((swp == j).sum()) for j in (0, 1, 2, 3)},
        "teacher": {
            "move_of_odds_rms": {
                str(j): round(float(np.sqrt((base_t[swp == j] ** 2).mean())), 4) for j in (1, 2, 3)
            },
            "move_of_odds_median_abs": {
                str(j): round(float(np.median(np.abs(base_t[swp == j]))), 4) for j in (1, 2, 3)
            },
        },
        "nets": {},
    }
    boot = np.random.default_rng(5)
    picks = boot.integers(0, len(groups), size=(1000, len(groups)))
    for key in d:
        if not key.startswith("ls:"):
            continue
        tag = key[3:]
        ls, kl_moves = d[key], d["kl:" + tag]
        e = ls - lt
        dd = e - e[first[grp]]
        fwd, rev = hands_kl(lt, ls)
        means = fwd[picks].mean(1)
        res = {
            "kl_moves_real": round(float(kl_moves[is_real].mean()), 4),
            "kl_moves_swapped": round(float(kl_moves[~is_real].mean()), 4),
            "seen_err_rms_real": round(float(np.sqrt((e[is_real] ** 2).mean())), 4),
            "odds_err_rms": {
                str(j): round(float(np.sqrt((dd[swp == j] ** 2).mean())), 4) for j in (1, 2, 3)
            },
            "odds_err_median_abs": {
                str(j): round(float(np.median(np.abs(dd[swp == j]))), 4) for j in (1, 2, 3)
            },
            "odds_corr": round(
                float(np.corrcoef((ls - ls[first[grp]])[~is_real], base_t[~is_real])[0, 1]), 4
            ),
            "hands_kl": round(float(fwd.mean()), 4),
            "hands_kl_range": [
                round(float(np.quantile(means, 0.025)), 4),
                round(float(np.quantile(means, 0.975)), 4),
            ],
            "hands_kl_rev": round(float(rev.mean()), 4),
        }
        out["nets"][tag] = res
        print(tag, json.dumps(res), flush=True)
    out["seconds"] = round(time.perf_counter() - t0)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=1))
    print("teacher", json.dumps(out["teacher"]), out["seconds"], "s")


if __name__ == "__main__":
    main()
