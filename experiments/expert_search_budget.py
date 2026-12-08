"""The expert's search budget study: where the curve bends (plan 2026-11-16 Task 39).

Results: ``docs/study-results/expert-search-budget.md``. Search: ``crates/search/src/netsearch.rs``
on the hour-72 self-play network ``runs/luckless48/final.mjnn`` (Task 37) with the belief model
``models/belief-order.mjnn`` (importance weights on). Rust tools: ``budget_match`` (one duplicate
match, every hand written out) and ``budget_time`` (one-thread timing on fixed positions), both
examples of ``crates/search``; ``crates/search-wasm`` is the timer's Node WebAssembly build.

Usage (each stage is one queue job, see ``experiments/expert_search_budget_job.ps1``)::

    python experiments/expert_search_budget.py timing --where native|node [--settings a,b]
    python experiments/expert_search_budget.py screen [--walls 1000] [--settings a,b]
    python experiments/expert_search_budget.py finalists
    python experiments/expert_search_budget.py confirm [--walls 5000] [--level-walls 1000]
    python experiments/expert_search_budget.py report

* **Settings**: ``k`` (candidates) in {2, 3, 5, 8}, ``n`` (determinizations) in {16, 32, 64, 128,
  256}, rollout ``fast`` or ``net`` (the network in every seat), leaf ``full`` (play to the end)
  or the value head at depth 4, 8 or 16, one knob at a time from ``k 3, n 64, fast, full``.
  Orchestrator's call (2026-12-02, option b, about 200-250 thread-hours): of the ``net`` rollouts
  only depth 4 is played (full costs about 30 s a decision, 60-100 x ``fast``), so 12 settings.
  The **raw network** is the network's top legal move with no search (``net:path=...``, one
  forward pass).
* **Matches**: each setting in one seat against three raw networks, seats rotated on every wall
  (four hands a wall), paired with an all-network twin on the same walls. **Gain** = the
  setting's mean points over the four rotations of a wall minus the twin's for the same agent
  slot, averaged over walls; 95 % bootstrap range over walls. Walls come in blocks of 100 (seed
  ``7 * 10_000 + block``), so every stage resumes where it stopped. The raw network is
  deterministic, so its twin is 0 on every wall by construction (the four rotations are one game
  relabelled, and the seats' points sum to zero): the gain is the setting's own mean against
  three raw networks; the twin stays in the method for the non-deterministic levels. Screen 500
  walls (2,000 hands, 95 % half-width about 1.4 points; ``k8`` and ``n256`` 250 walls, as the
  ``net`` depth-4 row); finalists 2,500 walls (10,000 hands, about 0.65; the screen's blocks are
  the first ones), also 500 walls against the app's ``hard`` (``value``) and the old expert
  ``pimc:samples=96,candidates=4``, each paired with that level's own all-level twin.
* **Finalists**: the efficient frontier of (native median ms, gain) — no cheaper setting gains
  at least as much — taking the three with the highest gain (filled from the next-best gains if
  the frontier is short).
* **Time**: one thread pinned to one performance core (CPU 4), 300 decisions with a choice
  after 30 warm-up ones, one per game the raw network plays against itself (seed 7): native
  for every setting, Node WebAssembly for the finalists. **Phone** = 3 x Node, assumed:
  hk-games ``docs/bot-speed.md`` has no phone row for mahjong yet (a real phone comes with its
  Task P2); the other settings' phone column is native x the finalists' median Node/native
  factor x 3.
* **Knee rule** (as big2's, with the 1,200 ms pace of hk-games D143): among settings whose phone
  95th percentile is at most 1,000 ms for a bot move, the cheapest (native median) whose gain
  is within 0.2 points a hand of the best measured gain or whose 95 % range overlaps the best's.
  The analysis setting: the same rule with no time limit. Gain per doubling of time: the slope
  along the frontier, step by step and least squares.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "p13_budget"
NET = "runs/luckless48/final.mjnn"
BELIEF = "models/belief-order.mjnn"
#: The raw network: the top legal move, no search.
RAW = f"net:path={NET}"
#: The app's levels the finalists also meet (`crates/app-api/src/api.rs` maps `hard` to `value`).
LEVELS = {"hard": "value", "old-expert": "pimc:samples=96,candidates=4"}
SEED = 7
BLOCK = 100
SCREEN_WALLS = 500
#: Screen walls for the dear settings (`k8`, `n256`, the `net` rollout).
SCREEN_WALLS_DEAR = 250
CONFIRM_WALLS = 2500
LEVEL_WALLS = 500
FINALISTS = 3
TIMING_COUNT = 300
TIMING_WARMUP = 30
#: The performance core the timers are pinned to (CPUs 0-3 stay free for the owner; 4 is a P-core).
TIMING_CPU_MASK = "10"
#: Phone time per Node time (assumed; no phone timing for mahjong in hk-games yet).
PHONE_PER_NODE = 3.0
#: Phone budget for a bot move (hk-games D143: a bot move shows for 1,200 ms).
MOVE_BUDGET_MS = 1000.0
KNEE_MARGIN = 0.2
BOOTSTRAP = 2000


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def threads() -> int:
    return int(os.environ.get("HKQ_THREADS", "8"))


def exe(name: str) -> Path:
    p = ROOT / "target" / "release" / "examples" / f"{name}.exe"
    if not p.exists():
        sys.exit(f"{p} missing: cargo build --release -p mahjong-search --example {name}")
    return p


# settings ---------------------------------------------------------------------------


def setting(k: int, n: int, rollout: str, leaf: int | str) -> dict[str, Any]:
    """One setting: ``leaf`` is ``"full"`` or the value-head depth."""
    name = f"k{k}-n{n}-{rollout}-" + ("full" if leaf == "full" else f"d{leaf}")
    text = f"candidates={k},samples={n},rollout={rollout}"
    if leaf != "full":
        text += f",leaf=value,depth={leaf}"
    spec = f"netsearch:path={NET},{text},belief={BELIEF},weights=1,threads=1"
    dear = k == 8 or n == 256 or rollout == "net"
    return {
        "name": name,
        "text": text,
        "spec": spec,
        "k": k,
        "n": n,
        "rollout": rollout,
        "leaf": leaf,
        "screen_walls": SCREEN_WALLS_DEAR if dear else SCREEN_WALLS,
    }


SETTINGS: list[dict[str, Any]] = [
    setting(3, 64, "fast", "full"),
    *(setting(k, 64, "fast", "full") for k in (2, 5, 8)),
    *(setting(3, n, "fast", "full") for n in (16, 32, 128, 256)),
    *(setting(3, 64, "fast", d) for d in (4, 8, 16)),
    setting(3, 64, "net", 4),
]
#: Network rollouts not played (orchestrator 2026-12-02: 60-100 x the cost of `fast`); kept
#: so `--settings` and the timing stage can name them.
DROPPED: list[dict[str, Any]] = [setting(3, 64, "net", leaf) for leaf in ("full", 8, 16)]
BY_NAME = {s["name"]: s for s in [*SETTINGS, *DROPPED]}
RAW_SETTING = {"name": "raw", "text": "raw", "spec": RAW}


def chosen(text: str | None) -> list[dict[str, Any]]:
    """``--settings``: names, ``all``, ``fast`` (the fast-rollout settings) or ``finalists``."""
    if not text or text == "all":
        return SETTINGS
    if text == "fast":
        return [s for s in SETTINGS if s["rollout"] == "fast"]
    if text == "finalists":
        return [BY_NAME[n] for n in read_json(OUT / "finalists.json")["finalists"]]
    return [BY_NAME[n.strip()] for n in text.split(",") if n.strip()]


# matches ----------------------------------------------------------------------------


def block_seed(block: int) -> int:
    return SEED * 10_000 + block


def play_block(folder: Path, block: int, specs: list[str]) -> Path:
    """One block of 100 walls for ``specs`` (agent 0 is the one measured), cached."""
    path = folder / f"block_{block:03d}.json"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "RAYON_NUM_THREADS": str(threads())}
    t = time.time()
    subprocess.run(
        [str(exe("budget_match")), str(path), str(BLOCK), str(block_seed(block)), *specs],
        check=True,
        cwd=ROOT,
        env=env,
    )
    log(f"  block {block} of {folder.relative_to(OUT)}: {time.time() - t:.0f} s")
    return path


def slot_scores(path: Path) -> np.ndarray:
    """Agent slot 0's mean points per wall over the wall's seatings, in wall order."""
    data = read_json(path)
    per_wall: dict[int, list[float]] = {}
    for h in data["hands"]:
        seat = h["seating"].index(0)
        per_wall.setdefault(h["wall"], []).append(float(h["deltas"][seat]))
    return np.array([float(np.mean(per_wall[w])) for w in sorted(per_wall)])


def block_seconds(path: Path) -> float:
    return float(read_json(path).get("seconds", 0.0))


def lineup_folder(name: str, opp: str) -> Path:
    return OUT / "matches" / opp / name


def paired(name: str, spec: str, opp: str, walls: int) -> dict[str, Any]:
    """``spec`` in one seat against three ``opp`` agents, paired with the all-``opp`` twin on
    the same walls. ``opp`` is ``raw`` or a key of ``LEVELS``."""
    opp_spec = RAW if opp == "raw" else LEVELS[opp]
    blocks = math.ceil(walls / BLOCK)
    own, twin, secs = [], [], 0.0
    for b in range(blocks):
        p_twin = play_block(lineup_folder("twin", opp), b, [opp_spec] * 4)
        p_own = play_block(lineup_folder(name, opp), b, [spec, opp_spec, opp_spec, opp_spec])
        own.append(slot_scores(p_own))
        twin.append(slot_scores(p_twin))
        secs += block_seconds(p_own)
    s = np.concatenate(own)[:walls]
    t = np.concatenate(twin)[:walls]
    d = s - t
    return {
        "setting": name,
        "spec": spec,
        "opponent": opp,
        "walls": int(len(d)),
        "hands": int(4 * len(d)),
        "gain": {"mean": float(d.mean()), "ci95": bootstrap(d), "sd_wall": float(d.std(ddof=1))},
        "unpaired": {
            "mean": float(s.mean()),
            "ci95": bootstrap(s),
            "sd_wall": float(s.std(ddof=1)),
        },
        "twin_mean": float(t.mean()),
        "seconds": secs,
        "thread_hours": secs * threads() / 3600.0,
    }


def bootstrap(x: np.ndarray, seed: int = 3) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(BOOTSTRAP, len(x)))
    means = x[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def versus(s: dict[str, Any], opp: str, walls: int) -> dict[str, Any]:
    path = OUT / "results" / opp / f"{s['name']}_{walls}.json"
    if path.exists():
        return read_json(path)
    log(f"{s['name']} vs three {opp}, {walls} walls (paired with the {opp} twin)")
    res = paired(s["name"], s["spec"], opp, walls)
    write_json(path, res)
    log(
        f"  gain {fmt(res['gain']['mean'], res['gain']['ci95'])} points a hand, {res['thread_hours']:.1f} thread-h"  # noqa: E501
    )
    return res


def screen_stage(args: argparse.Namespace) -> None:
    for s in chosen(args.settings):
        versus(s, "raw", args.walls or s["screen_walls"])
    report_stage(args)


def confirm_stage(args: argparse.Namespace) -> None:
    fin = read_json(OUT / "finalists.json")["finalists"]
    for name in fin:
        versus(BY_NAME[name], "raw", args.walls)
    for level in LEVELS:
        versus(RAW_SETTING, level, args.level_walls)
        for name in fin:
            versus(BY_NAME[name], level, args.level_walls)
    report_stage(args)


# timing -----------------------------------------------------------------------------


def quantiles(ms: list[float]) -> dict[str, float]:
    v = sorted(ms)
    q = lambda p: v[round((len(v) - 1) * p)]  # noqa: E731
    return {"n": len(v), "median": q(0.5), "p95": q(0.95), "mean": float(np.mean(v)), "max": v[-1]}


def pinned(cmd: list[str]) -> list[str]:
    """Runs ``cmd`` on one performance core (Windows `start /affinity`)."""
    if os.name != "nt":
        return cmd
    return ["cmd", "/c", "start", "/b", "/wait", "/affinity", TIMING_CPU_MASK, *cmd]


def wasm_pkg() -> Path:
    pkg = OUT / "pkg"
    if not (pkg / "mahjong_search_wasm.js").exists():
        log("building crates/search-wasm for Node (wasm-pack)")
        subprocess.run(
            [
                "wasm-pack",
                "build",
                "crates/search-wasm",
                "--target",
                "nodejs",
                "--release",
                "--out-dir",
                str(pkg),
            ],
            check=True,
            cwd=ROOT,
        )
    return pkg


def timing_stage(args: argparse.Namespace) -> None:
    settings = (
        [RAW_SETTING, *chosen(args.settings)]
        if args.settings != "finalists"
        else [
            RAW_SETTING,
            *chosen(args.settings),
        ]
    )
    out = OUT / "timing" / f"{args.where}.json"
    done: dict[str, Any] = read_json(out) if out.exists() else {}
    count = str(args.count + TIMING_WARMUP)
    for s in settings:
        if s["name"] in done and done[s["name"]]["n"] == args.count:
            continue
        log(f"timing {args.where}: {s['name']} ({s['text']})")
        if args.where == "native":
            cmd = [
                str(exe("budget_time")),
                NET,
                BELIEF,
                s["text"],
                count,
                str(TIMING_WARMUP),
                str(SEED),
            ]
        else:
            cmd = [
                "node",
                str(ROOT / "experiments" / "search_budget_timing.mjs"),
                str(wasm_pkg()),
                NET,
                BELIEF,
                s["text"],
                count,
                str(TIMING_WARMUP),
                str(SEED),
            ]
        r = subprocess.run(pinned(cmd), check=True, capture_output=True, text=True, cwd=ROOT)
        rows = json.loads(r.stdout.strip().splitlines()[-1])
        ms = [row["ms"] for row in rows]
        done[s["name"]] = {
            **quantiles(ms),
            "text": s["text"],
            "legal_mean": float(np.mean([row["legal"] for row in rows])),
            "phases": {
                p: sum(1 for row in rows if row["phase"] == p)
                for p in sorted({row["phase"] for row in rows})
            },
            "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        log(f"  median {done[s['name']]['median']:.1f} ms, p95 {done[s['name']]['p95']:.1f} ms")
        write_json(out, done)
    report_stage(args)


# finalists, knee, report -------------------------------------------------------------


def results(opp: str = "raw") -> dict[str, Any]:
    """Every setting's result with the most walls against ``opp``."""
    out = {}
    folder = OUT / "results" / opp
    if not folder.exists():
        return out
    for s in [*SETTINGS, RAW_SETTING]:
        files = sorted(
            folder.glob(f"{s['name']}_*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1])
        )
        if files:
            out[s["name"]] = read_json(files[-1])
    return out


def timing(where: str) -> dict[str, Any]:
    p = OUT / "timing" / f"{where}.json"
    return read_json(p) if p.exists() else {}


def frontier(rows: list[tuple[str, float, float]]) -> list[str]:
    """Names on the efficient frontier of (ms, gain): no cheaper row gains at least as much."""
    best = -math.inf
    out = []
    for name, _ms, gain in sorted(rows, key=lambda r: (r[1], -r[2])):
        if gain > best:
            out.append(name)
            best = gain
    return out


def finalists_stage(args: argparse.Namespace) -> list[str]:
    res = results()
    nat = timing("native")
    names = [s["name"] for s in SETTINGS]
    rows = [(n, nat[n]["median"], res[n]["gain"]["mean"]) for n in names if n in res and n in nat]
    missing = [n for n in names if n not in res or n not in nat]
    if missing:
        log(f"finalists: no screen result or native timing yet for {missing}")
    front = frontier(rows)
    by_gain = sorted(front, key=lambda n: -res[n]["gain"]["mean"])[:FINALISTS]
    if len(by_gain) < FINALISTS:
        rest = sorted(
            (n for n, _, _ in rows if n not in by_gain), key=lambda n: -res[n]["gain"]["mean"]
        )
        by_gain += rest[: FINALISTS - len(by_gain)]
    fin = {
        "finalists": by_gain,
        "frontier": front,
        "rule": "efficient frontier of (native median ms, gain over the raw network), the five with the highest gain",  # noqa: E501
        "screen_walls": {n: res[n]["walls"] for n in res},
        "missing": missing,
        "decided": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(OUT / "finalists.json", fin)
    log(f"finalists: {by_gain} (frontier {front})")
    return by_gain


def fmt(m: float, ci: list[float]) -> str:
    return f"{m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"


def phone_estimates() -> dict[str, Any]:
    """Phone ms (median, p95) for every timed setting: Node x 3 where Node was timed, else
    native x the median Node/native factor of the timed ones (8 if none yet: Task 37's
    `hint_net` factor)."""
    nat, node = timing("native"), timing("node")
    factors = {
        n: node[n]["median"] / nat[n]["median"]
        for n in node
        if n in nat and nat[n]["median"] > 0 and n != "raw"
    }
    f_all = float(np.median(list(factors.values()))) if factors else 8.0
    # The factor differs by leaf: full rollouts run the fast bots (cheap in WebAssembly, about
    # 1.0-1.3 x native), a value leaf runs the network at every leaf (about 3 x, like the raw
    # network's 3.7 x). Use the timed settings with the same leaf when there are any.
    by_leaf: dict[str, float] = {}
    for leaf in {BY_NAME[n]["leaf"] for n in factors}:
        same = [factors[n] for n in factors if BY_NAME[n]["leaf"] == leaf]
        by_leaf[str(leaf)] = float(np.median(same))
    out: dict[str, Any] = {}
    for n, t in nat.items():
        if n in node:
            out[n] = {
                "median": PHONE_PER_NODE * node[n]["median"],
                "p95": PHONE_PER_NODE * node[n]["p95"],
                "from": "node",
            }
        else:
            f = by_leaf.get(str(BY_NAME[n]["leaf"]), f_all) if n in BY_NAME else f_all
            out[n] = {
                "median": PHONE_PER_NODE * f * t["median"],
                "p95": PHONE_PER_NODE * f * t["p95"],
                "from": f"native x {f:.2f}",
            }
    out["_node_per_native"] = {"factor": f_all, "timed": len(factors), "by_leaf": by_leaf}
    return out


def wall_scores(name: str, opp: str = "raw") -> np.ndarray:
    """A setting's slot-0 points per wall over every played block against ``opp``, in wall
    order (the same walls for every setting: block ``b`` is seed ``70,000 + b``)."""
    folder = lineup_folder(name, opp)
    blocks = sorted(folder.glob("block_*.json")) if folder.exists() else []
    return np.concatenate([slot_scores(p) for p in blocks]) if blocks else np.array([])


def paired_difference(a: str, b: str, opp: str = "raw") -> dict[str, Any] | None:
    """``a`` minus ``b`` on their shared walls (same walls, same opponents): mean, 95 %
    bootstrap range, standard error and wall-to-wall correlation; ``None`` without shared walls."""
    x, y = wall_scores(a, opp), wall_scores(b, opp)
    m = min(len(x), len(y))
    if m < 2:
        return None
    d = x[:m] - y[:m]
    return {
        "walls": int(m),
        "mean": float(d.mean()),
        "ci95": bootstrap(d),
        "se": float(d.std(ddof=1) / math.sqrt(m)),
        "corr": float(np.corrcoef(x[:m], y[:m])[0, 1]),
    }


def knee(
    res: dict[str, Any], nat: dict[str, Any], phone: dict[str, Any], budget_ms: float | None
) -> dict[str, Any]:
    """The rule of the plan, read on the confirmed rows: the cheapest (native median) setting
    within ``budget_ms`` at the phone 95th percentile that is (1) itself above the raw network
    (its 95 % range excludes 0: a setting the raw network cannot be told from is no knee, the
    raw network at 2 ms being cheaper) and (2) within ``KNEE_MARGIN`` points of the best gain or
    not resolvably below it (the paired difference best - setting on their shared walls has a
    95 % range that reaches 0). With no time limit (``budget_ms`` None) the pick is the best
    confirmed gain itself: the plan's analysis setting is "the best setting", not the cheapest
    at parity. The best gain is read among the settings with the most hands (the confirmed ones),
    since a screen row picked for its high mean regresses when played on (2026-12-02: the three
    finalists' 2,000-hand gains of +2.50, +2.26 and +0.87 became +0.88, +1.34 and +0.82 at
    10,000); a row with fewer hands than the best is never at parity by overlap alone
    (2026-12-03: by marginal ranges `k3-n16` at +0.31 [-0.28, +0.89] "overlapped" the best's
    [+0.59, +2.16], while the paired difference +1.03 [+0.06, +1.97] says it is below)."""
    names = [n for n in res if n in nat and n != "raw"]
    if not names:
        return {"setting": None}
    most = max(res[n]["hands"] for n in names)
    confirmed = [n for n in names if res[n]["hands"] == most]
    best = max(confirmed, key=lambda n: res[n]["gain"]["mean"])
    bg, bci = res[best]["gain"]["mean"], res[best]["gain"]["ci95"]
    ok, pairs = [], {}
    for n in names:
        g, ci = res[n]["gain"]["mean"], res[n]["gain"]["ci95"]
        above_raw = ci[0] > 0
        if n == best:
            parity = True
        elif n in confirmed:
            pd = paired_difference(best, n)
            pairs[n] = pd
            parity = pd is not None and pd["ci95"][0] <= 0
        else:
            parity = False
        within = g >= bg - KNEE_MARGIN or parity
        in_budget = budget_ms is None or (n in phone and phone[n]["p95"] <= budget_ms)
        if above_raw and within and in_budget:
            ok.append(n)
    if budget_ms is None:
        pick: str | None = best
    else:
        pick = min(ok, key=lambda n: nat[n]["median"]) if ok else None
    return {
        "setting": pick,
        "best": best,
        "best_gain": bg,
        "best_ci95": bci,
        "budget_ms": budget_ms,
        "candidates": ok,
        "paired_vs_best": pairs,
        "gain": res[pick]["gain"] if pick else None,
        "native_median_ms": nat[pick]["median"] if pick else None,
        "phone_median_ms": phone[pick]["median"] if pick and pick in phone else None,
        "phone_p95_ms": phone[pick]["p95"] if pick and pick in phone else None,
    }


def gain_per_doubling(res: dict[str, Any], nat: dict[str, Any]) -> dict[str, Any]:
    rows = [(n, nat[n]["median"], res[n]["gain"]["mean"]) for n in res if n in nat and n != "raw"]
    front = frontier(rows)
    pts = [(math.log2(nat[n]["median"]), res[n]["gain"]["mean"], n) for n in front]
    steps = []
    for (x0, g0, a), (x1, g1, b) in zip(pts, pts[1:], strict=False):
        if x1 > x0:
            steps.append(
                {
                    "from": a,
                    "to": b,
                    "doublings": x1 - x0,
                    "gain_per_doubling": (g1 - g0) / (x1 - x0),
                }
            )
    slope = None
    if len(pts) >= 2:
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        slope = float(np.polyfit(x, y, 1)[0])
    return {"frontier": front, "slope": slope, "steps": steps}


def report_stage(args: argparse.Namespace | None = None) -> str:
    res = results()
    nat, node = timing("native"), timing("node")
    phone = phone_estimates()
    fin_path = OUT / "finalists.json"
    fin = read_json(fin_path)["finalists"] if fin_path.exists() else []
    levels = {lv: results(lv) for lv in LEVELS}
    head = (
        "| Setting | Hands | Gain over raw network | native ms median / p95 | Node ms median / p95 "
        "| phone ms median / p95 (est.) | vs three `hard` | vs three old expert | thread-h |"
    )
    lines = [head, "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = sorted(res, key=lambda n: nat[n]["median"] if n in nat else math.inf)
    if "raw" in nat and "raw" not in order:
        order.insert(0, "raw")
    for n in order:
        r = res.get(n)
        cells = [
            n + (" (finalist)" if n in fin else ""),
            f"{r['hands']:,}" if r else "",
            fmt(r["gain"]["mean"], r["gain"]["ci95"]) if r else "(0)",
            f"{nat[n]['median']:.0f} / {nat[n]['p95']:.0f}" if n in nat else "",
            f"{node[n]['median']:.0f} / {node[n]['p95']:.0f}" if n in node else "",
            f"{phone[n]['median']:.0f} / {phone[n]['p95']:.0f}" if n in phone else "",
        ]
        for lv in LEVELS:
            e = levels[lv].get(n)
            cells.append(fmt(e["gain"]["mean"], e["gain"]["ci95"]) if e else "")
        cells.append(f"{r['thread_hours']:.1f}" if r else "")
        lines.append("| " + " | ".join(cells) + " |")
    k_move = knee(res, nat, phone, MOVE_BUDGET_MS)
    k_analysis = knee(res, nat, phone, None)
    slope = gain_per_doubling(res, nat)
    hours = sum(r["thread_hours"] for r in res.values()) + sum(
        e["thread_hours"] for lv in levels.values() for e in lv.values()
    )
    text = "\n".join(lines) + "\n\n"
    text += f"Knee (bot move, phone p95 <= {MOVE_BUDGET_MS:.0f} ms): {json.dumps(k_move)}\n\n"
    text += f"Analysis setting (no time limit): {json.dumps(k_analysis)}\n\n"
    text += f"Gain per doubling of time: {json.dumps(slope)}\n\n"
    text += f"Phone factor: {json.dumps(phone.get('_node_per_native'))}, phone = {PHONE_PER_NODE:g} x Node (assumed)\n\n"  # noqa: E501
    text += f"Match thread-hours so far (measured settings' own lineups): {hours:.0f}\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    write_json(
        OUT / "report.json",
        {
            "knee_move": k_move,
            "knee_analysis": k_analysis,
            "gain_per_doubling": slope,
            "phone": phone,
            "finalists": fin,
            "thread_hours": hours,
        },
    )
    curve(res, nat, fin, k_move)
    print(text, flush=True)
    return text


# the curve --------------------------------------------------------------------------


def curve(res: dict[str, Any], nat: dict[str, Any], fin: list[str], k_move: dict[str, Any]) -> None:
    """Gain against native ms a decision (log scale), one mark per setting, ranges as bars;
    SVG always, PNG through Playwright's Chromium when it is installed."""
    pts = [
        (n, nat[n]["median"], res[n]["gain"]["mean"], res[n]["gain"]["ci95"])
        for n in res
        if n in nat and n != "raw"
    ]
    if not pts:
        return
    W, H, L, R, T, B = 900, 560, 70, 30, 30, 70
    xs = [p[1] for p in pts]
    x0, x1 = math.log10(min(xs) / 1.3), math.log10(max(xs) * 1.3)
    gs = [p[3][0] for p in pts] + [p[3][1] for p in pts] + [0.0]
    y0, y1 = min(gs) - 0.3, max(gs) + 0.3
    sx = lambda ms: L + (math.log10(ms) - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    sy = lambda g: T + (y1 - g) / (y1 - y0) * (H - T - B)  # noqa: E731
    colours = {"fast": "#1f77b4", "net": "#d62728"}
    el = [f'<rect width="{W}" height="{H}" fill="white"/>']
    for e in range(int(math.floor(x0)), int(math.ceil(x1)) + 1):
        for m in (1, 2, 5):
            v = m * 10**e
            if x0 <= math.log10(v) <= x1:
                el.append(
                    f'<line x1="{sx(v):.1f}" y1="{T}" x2="{sx(v):.1f}" y2="{H - B}" stroke="#eee"/>'
                )
                el.append(
                    f'<text x="{sx(v):.1f}" y="{H - B + 18}" font-size="12" text-anchor="middle">{v:g}</text>'  # noqa: E501
                )
    step = 0.5 if y1 - y0 < 5 else 1.0
    g = math.ceil(y0 / step) * step
    while g <= y1:
        el.append(f'<line x1="{L}" y1="{sy(g):.1f}" x2="{W - R}" y2="{sy(g):.1f}" stroke="#eee"/>')
        el.append(
            f'<text x="{L - 6}" y="{sy(g) + 4:.1f}" font-size="12" text-anchor="end">{g:+.1f}</text>'  # noqa: E501
        )
        g += step
    el.append(f'<line x1="{L}" y1="{sy(0):.1f}" x2="{W - R}" y2="{sy(0):.1f}" stroke="#999"/>')
    el.append(
        f'<text x="{(L + W - R) / 2}" y="{H - B + 42}" font-size="13" text-anchor="middle">'
        "native ms per decision, one thread (median, log scale)</text>"
    )
    el.append(
        f'<text transform="translate(16,{(T + H - B) / 2}) rotate(-90)" font-size="13" text-anchor="middle">'  # noqa: E501
        "points a hand over the raw network</text>"
    )
    for n, ms, gain, ci in pts:
        c = colours[BY_NAME[n]["rollout"]]
        x, y = sx(ms), sy(gain)
        el.append(
            f'<line x1="{x:.1f}" y1="{sy(ci[0]):.1f}" x2="{x:.1f}" y2="{sy(ci[1]):.1f}" stroke="{c}" stroke-width="1.5"/>'  # noqa: E501
        )
        r = 6 if n in fin else 4
        el.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{c if n in fin else "white"}" stroke="{c}" stroke-width="2"/>'  # noqa: E501
        )
        label = n + (" ◆" if n == k_move.get("setting") else "")
        el.append(f'<text x="{x + 8:.1f}" y="{y - 6:.1f}" font-size="11" fill="{c}">{label}</text>')
    front = frontier([(n, ms, gain) for n, ms, gain, _ in pts])
    path = " ".join(
        f"{'M' if i == 0 else 'L'}{sx(nat[n]['median']):.1f},{sy(res[n]['gain']['mean']):.1f}"
        for i, n in enumerate(front)
    )
    el.append(f'<path d="{path}" fill="none" stroke="#555" stroke-dasharray="4 3"/>')
    el.append(
        f'<text x="{W - R}" y="{T + 12}" font-size="12" text-anchor="end" fill="#1f77b4">● fast rollouts</text>'  # noqa: E501
    )
    el.append(
        f'<text x="{W - R}" y="{T + 28}" font-size="12" text-anchor="end" fill="#d62728">● network rollouts</text>'  # noqa: E501
    )
    el.append(
        f'<text x="{W - R}" y="{T + 44}" font-size="12" text-anchor="end" fill="#555">filled = finalist, ◆ = knee, dashed = frontier</text>'  # noqa: E501
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif">'  # noqa: E501
        + "".join(el)
        + "</svg>"
    )
    (OUT / "curve.svg").write_text(svg, encoding="utf-8")
    svg_to_png(OUT / "curve.svg", OUT / "curve.png")


def svg_to_png(svg: Path, png: Path) -> bool:
    """Screenshots the SVG with Playwright's Chromium (this repo's web/ has the package, else
    hk-games' app); False when neither is there."""
    candidates = [
        ROOT / "web" / "node_modules" / "playwright",
        ROOT.parent.parent / "hk-games" / "app" / "node_modules" / "playwright",
    ]
    pw = next((p for p in candidates if p.exists()), None)
    if pw is None or shutil.which("node") is None:
        log("curve: no Playwright, PNG not written (SVG is)")
        return False
    script = f"""
const {{ chromium }} = require({json.dumps(str(pw))});
(async () => {{
  const b = await chromium.launch();
  const p = await b.newPage({{ viewport: {{ width: 900, height: 560 }}, deviceScaleFactor: 2 }});
  await p.goto('file:///' + {json.dumps(str(svg).replace(os.sep, "/"))});
  await p.screenshot({{ path: {json.dumps(str(png))} }});
  await b.close();
}})().catch(e => {{ console.error(e); process.exit(1); }});
"""
    r = subprocess.run(["node", "-e", script], capture_output=True, text=True)
    if r.returncode:
        log(f"curve: PNG failed: {r.stderr.strip()[:300]}")
        return False
    return True


# main -------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("timing")
    p.add_argument("--where", choices=("native", "node"), required=True)
    p.add_argument("--settings", default="all")
    p.add_argument("--count", type=int, default=TIMING_COUNT)
    p.set_defaults(fn=timing_stage)
    p = sub.add_parser("screen")
    p.add_argument("--walls", type=int, default=0, help="0: each setting's own screen size")
    p.add_argument("--settings", default="all")
    p.set_defaults(fn=screen_stage)
    p = sub.add_parser("finalists")
    p.set_defaults(fn=finalists_stage)
    p = sub.add_parser("confirm")
    p.add_argument("--walls", type=int, default=CONFIRM_WALLS)
    p.add_argument("--level-walls", type=int, default=LEVEL_WALLS)
    p.set_defaults(fn=confirm_stage)
    p = sub.add_parser("report")
    p.set_defaults(fn=report_stage)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
