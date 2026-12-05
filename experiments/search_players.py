"""Plan 2026-11-16 Task 42c: the steady search against the stronger search, as players.

Stronger = ``k3-n128-fast-full`` (Task 39's analysis setting, the hour-72 network, no value head
used). Steady = ``k3-n64-fast-d4`` with the distilled value head
``runs/p13_distill/value-distilled.mjnn`` (Task 40e; its policy is the hour-72 network's),
choosing its own best move.
Matches reuse Task 39's driver (``expert_search_budget``): blocks of 100 walls, seed 70,000 + block,
four rotations a wall, cached under ``runs/p13_budget/matches``. The stronger search against raw
networks is Task 39's own cached run (same walls and spec).

    python experiments/search_players.py play [--walls 2500] [--h2h-walls 1600]
    python experiments/search_players.py time
    python experiments/search_players.py report

``report`` writes ``runs/p13_budget/players.json``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expert_search_budget as esb  # noqa: E402

DISTILLED = "runs/p13_distill/value-distilled.mjnn"
STRONG = esb.BY_NAME["k3-n128-fast-full"]
#: The steady search: Task 39's `k3-n64-fast-d4` text, the distilled network as the value head.
STEADY_TEXT = esb.BY_NAME["k3-n64-fast-d4"]["text"]
STEADY = {
    "name": "steady-distilled-d4",
    "text": STEADY_TEXT,
    "spec": f"netsearch:path={DISTILLED},{STEADY_TEXT},belief={esb.BELIEF},weights=1,threads=1",
}
H2H = "steady-vs-strong"
OUT = esb.OUT


def h2h_blocks(walls: int) -> tuple[np.ndarray, float]:
    """Per wall: the steady players' mean points a hand minus the stronger players' (agents 0, 2
    are steady, 1, 3 stronger), over the four rotations; and the thread-seconds spent."""
    specs = [STEADY["spec"], STRONG["spec"], STEADY["spec"], STRONG["spec"]]
    folder = OUT / "matches" / "h2h" / H2H
    diffs, secs = [], 0.0
    for b in range(-(-walls // esb.BLOCK)):
        p = esb.play_block(folder, b, specs)
        per_wall: dict[int, list[float]] = {}
        for h in esb.read_json(p)["hands"]:
            steady = [h["deltas"][s] for s, a in enumerate(h["seating"]) if a in (0, 2)]
            strong = [h["deltas"][s] for s, a in enumerate(h["seating"]) if a in (1, 3)]
            per_wall.setdefault(h["wall"], []).append(float(np.mean(steady) - np.mean(strong)))
        diffs += [float(np.mean(per_wall[w])) for w in sorted(per_wall)]
        secs += esb.block_seconds(p)
    return np.array(diffs[:walls]), secs


def play(args: argparse.Namespace) -> None:
    for s in (STRONG, STEADY):
        esb.versus(s, "raw", args.walls)
    d, _ = h2h_blocks(args.h2h_walls)
    esb.log(f"head to head: {len(d)} walls, {d.mean():+.2f} {esb.bootstrap(d)}")


def time_stage(_: argparse.Namespace) -> None:
    out = OUT / "timing" / "players.json"
    done: dict[str, Any] = esb.read_json(out) if out.exists() else {}
    for name, text, net in (
        (STEADY["name"], STEADY_TEXT, DISTILLED),
        (STRONG["name"], STRONG["text"], esb.NET),
    ):
        if name in done:
            continue
        cmd = [
            str(esb.exe("budget_time")), net, esb.BELIEF, text,
            str(esb.TIMING_COUNT + esb.TIMING_WARMUP), str(esb.TIMING_WARMUP), str(esb.SEED),
        ]  # fmt: skip
        r = subprocess.run(
            esb.pinned(cmd), check=True, capture_output=True, text=True, cwd=esb.ROOT
        )
        rows = json.loads(r.stdout.strip().splitlines()[-1])
        done[name] = esb.quantiles([row["ms"] for row in rows])
        esb.write_json(out, done)


def report(args: argparse.Namespace) -> None:
    res = {s["name"]: esb.versus(s, "raw", args.walls) for s in (STRONG, STEADY)}
    d, secs = h2h_blocks(args.h2h_walls)
    ci = esb.bootstrap(d)
    t = esb.read_json(OUT / "timing" / "players.json")
    out = {
        "vs_raw": {n: {k: r[k] for k in ("walls", "hands", "gain")} for n, r in res.items()},
        "h2h": {
            "walls": len(d), "hands": 4 * len(d), "mean": float(d.mean()), "ci95": ci,
            "half_width": (ci[1] - ci[0]) / 2, "thread_hours": secs * esb.threads() / 3600,
        },
        "timing_native_ms": t,
    }  # fmt: skip
    esb.write_json(OUT / "players.json", out)
    for n, r in out["vs_raw"].items():
        print(n, r["hands"], "hands", esb.fmt(r["gain"]["mean"], r["gain"]["ci95"]), t.get(n))
    print("h2h steady - strong", out["h2h"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["play", "time", "report"])
    ap.add_argument("--walls", type=int, default=2500)
    ap.add_argument("--h2h-walls", type=int, default=1600)
    a = ap.parse_args()
    {"play": play, "time": time_stage, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
