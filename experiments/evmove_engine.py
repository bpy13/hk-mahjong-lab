"""The 2-point EV rule in the engine (plan 2026-11-16 Task 61; study
`docs/study-results/2026-12-23-move-ev.md`): the engine's figures and decisions against the
study's code, the repeat of the match against the app's expert search, and the time of a
decision.

    python experiments/evmove_engine.py parity --out <dir> --model <ev.pt> --ev <ev.mjnn>
        [--ev8 <ev-int8.mjnn>] [--decisions 100000] [--games 256] [--seed 64000000]
    python experiments/evmove_engine.py match --out <dir> --exe <budget_match> --net <net.mjnn>
        --ev <ev.mjnn> --belief <belief.mjnn> [--blocks 100] [--walls 100] [--threads 8]
    python experiments/evmove_engine.py time --out <dir> --exe <budget_time> --wasm <pkg dir>
        --net <net.mjnn> --ev <ev.mjnn> --belief <belief.mjnn> [--ev8 <ev-int8.mjnn>]
        [--rounds 3] [--timed 300] [--warmup 30]
    python experiments/evmove_engine.py report --out <dir>

`parity`: hands in which every seat plays the rule by the study's code (`evmove_play`: the
PyTorch network and EV model in full 32-bit floats, `ev_pick`). At every decision with a
choice the engine (`mahjong._core.EvRule` on the file `evmove_export` wrote) reads the same
state: its figures, the network's first choice, the EV model's best move and the move it
plays are set beside the study's. With `--ev8` the 8-bit file's figures are set beside
PyTorch's with the rounded weights and beside the 32-bit file's. The engine's file must hide
exactly the drawn-tile marks (`evmove.MARK_INPUTS`).

`match`: `budget_match` (`crates/search/examples`) on new walls: block `b` plays `--walls`
walls from seed 71,000 + b in all four seat rotations, once for each lineup: the rule, the
app's expert search as shipped (`crates/app-api/engine-settings.json`: 2 candidates, 64
layouts from the hand-reading model with weights, fast-bot play-outs to the end) or the raw
network in seat 0 of the lineup, three raw networks in the others. The walls are the same
for every lineup, and the rule and the network draw no random number.

`time`: one decision of the raw network, the rule and the expert search on the lab study's
timing positions (`budget_time`, natively and in Node WebAssembly, pinned to one core), in
rounds, so each round times all of them under the same load.

Every stage writes a file a chunk, block or run and skips those already there: a stopped
job goes on with the same command. Beside them it keeps `meta.json`: the SHA-256 of every
file that made the results (models, network, programs), the seeds and the sizes. A folder
that holds another run's results is refused, and `report` refuses stages that read
different files. `report` reads what is there and writes `report.json`. A verdict
(`passes`) is given only on a run of the plan's size: 100,000 decisions, 10,000 walls.
No file holds a hidden tile: `parity` stores moves and figures, `match` points.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

#: The sizes plan Task 61 names: the parity check reads at least so many decisions, and
#: the match's pass mark is defined on so many walls a lineup. A smaller run has no verdict.
PARITY_DECISIONS = 100_000
MATCH_WALLS = 10_000
#: Block `b` of the match plays the walls of this seed plus `b` (the lab's budget study
#: used 70,000 on; the study note's matches other seeds).
MATCH_SEED = 71_000
#: The app's expert search as shipped, in `budget_time`'s words and as an agent's.
EXPERT = "candidates=2,samples=64,rollout=fast"
#: Decisions timed a run after the warm-up ones, and the positions' seed (the lab's budget
#: study, `experiments/expert_search_budget.py`).
TIMED, WARMUP, TIME_SEED = 300, 30, 7
#: One performance core (CPU 4), as the budget study.
TIMING_CPU_MASK = "10"


def _sibling(name: str) -> Any:
    """Another script of this folder (the folder is no package)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def log(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def hashes(files: dict[str, Any]) -> dict[str, str | None]:
    """The SHA-256 of each named file (`None` for one that is not given)."""
    file_hash = _sibling("evmove_play").file_hash
    return {k: file_hash(Path(v)) if v else None for k, v in files.items()}


def stage_meta(folder: Path, meta: dict[str, Any]) -> None:
    """Keeps `meta`, what made a stage's results, as `folder/meta.json`. A folder that holds
    the results of another run, or results and no record, is refused."""
    meta = json.loads(json.dumps(meta))
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / "meta.json"
    if note.exists():
        if json.loads(note.read_text(encoding="utf-8")) != meta:
            raise SystemExit(f"{folder} holds the results of another run: use a new --out")
        return
    if any(folder.iterdir()):
        raise SystemExit(f"{folder} holds results and no meta.json: use a new --out")
    note.write_text(json.dumps(meta, indent=1), encoding="utf-8")


def read_meta(folder: Path) -> dict[str, Any] | None:
    note = folder / "meta.json"
    return json.loads(note.read_text(encoding="utf-8")) if note.exists() else None


# ----- parity ------------------------------------------------------------------------------

#: What a chunk stores for every decision with a choice.
COLUMNS = (
    "gap",  # largest |engine - PyTorch| figure over the legal moves, in points
    "gap_all",  # the same over all 134 action codes
    "first_t",  # the network's first choice: PyTorch
    "first_e",  # ... and the engine
    "top_t",  # the EV model's best legal move: PyTorch
    "top_e",  # ... and the engine
    "pick_t",  # the move played: the study's code
    "pick_e",  # ... and the engine's agent
    "lead_t",  # the best move's figure above the first choice's: PyTorch
    "lead_e",  # ... and the engine
    "logit_lead",  # PyTorch's first choice above its second, in logits
    "stage",  # 0 early, 1 middle, 2 late (discards made, as the study)
    "legal",  # legal moves
)
COLUMNS8 = (
    "port8",  # largest |engine - PyTorch with the rounded weights| over the legal moves
    "max8",  # largest |8-bit - 32-bit| engine figure over the legal moves
    "mean8",  # mean of the same
    "top8",  # the 8-bit model's best legal move
    "pick8",  # the move the rule plays with the 8-bit file
    "lead8",  # its best move's figure above the first choice's
)


def parity_chunk(
    seeds: list[int],
    new_state: Any,
    rows_of: Any,
    logits_of: Any,
    figures_of: Any,
    rule: Any,
    margin: float,
    figures8_of: Any = None,
    rule8: Any = None,
) -> dict[str, np.ndarray]:
    """The hands of `seeds` played to the end by the study's code in every seat; a row a
    decision with a choice (see `COLUMNS`), and the decisions with a legal win counted."""
    pl = _sibling("evmove_play")
    states = [new_state(s) for s in seeds]
    discards = [0] * len(states)
    cols: dict[str, list[float]] = {c: [] for c in COLUMNS + (COLUMNS8 if rule8 else ())}
    wins = wins_same = 0
    while states:
        legal = [s.legal_actions() for s in states]
        moves = [0] * len(states)
        ask = []
        for i, a in enumerate(legal):
            win = next((w for w in a if w in pl.WINS), None)
            if win is not None:
                moves[i] = win
                if len(a) > 1:
                    wins += 1
                    wins_same += int(rule.choice(states[i]) == win)
            elif len(a) == 1:
                moves[i] = a[0]
            else:
                ask.append(i)
        if ask:
            part = [states[i] for i in ask]
            part_legal = [legal[i] for i in ask]
            x = rows_of(part)
            logits = pl.masked(np.asarray(logits_of(x), dtype=np.float64), part_legal)
            first = logits.argmax(1)
            raw = np.asarray(figures_of(x), dtype=np.float64)
            q = pl.masked(raw, part_legal)
            pick = pl.ev_pick(q, first, margin)
            raw8 = np.asarray(figures8_of(x), dtype=np.float64) if rule8 else None
            two = np.sort(logits, axis=1)[:, -2:]
            for j, s in enumerate(part):
                codes = np.asarray(part_legal[j], dtype=np.int64)
                got_first, got_top, got_lead = rule.read(s)
                mine = np.asarray(rule.figures(s), dtype=np.float64)
                row = {
                    "gap": np.abs(mine[codes] - raw[j, codes]).max(),
                    "gap_all": np.abs(mine - raw[j]).max(),
                    "first_t": first[j],
                    "first_e": got_first,
                    "top_t": q[j].argmax(),
                    "top_e": got_top,
                    "pick_t": pick[j],
                    "pick_e": rule.choice(s),
                    "lead_t": q[j].max() - q[j, first[j]],
                    "lead_e": got_lead,
                    "logit_lead": two[j, 1] - two[j, 0],
                    "stage": pl.stage_of(discards[ask[j]]),
                    "legal": len(codes),
                }
                if rule8:
                    small = np.asarray(rule8.figures(s), dtype=np.float64)
                    top8 = int(codes[small[codes].argmax()])
                    lead8 = small[top8] - small[got_first]
                    off = np.abs(small[codes] - mine[codes])
                    row |= {
                        "port8": np.abs(small[codes] - raw8[j, codes]).max(),
                        "max8": off.max(),
                        "mean8": off.mean(),
                        "top8": top8,
                        "pick8": top8 if lead8 >= margin else got_first,
                        "lead8": lead8,
                    }
                for c, v in row.items():
                    cols[c].append(float(v))
                moves[ask[j]] = int(pick[j])
        keep = []
        for i, s in enumerate(states):
            discards[i] += int(s.phase() == "turn" and moves[i] < 34)
            s.apply(moves[i])
            if not s.is_terminal():
                keep.append(i)
        states = [states[i] for i in keep]
        discards = [discards[i] for i in keep]
    out = {c: np.asarray(v, dtype=np.float64) for c, v in cols.items()}
    out["wins"] = np.array([wins, wins_same], dtype=np.int64)
    out["games"] = np.array([len(seeds)], dtype=np.int64)
    return out


def parity(args: argparse.Namespace) -> None:
    import torch
    from mahjong import _core, drawluck

    pl, ex, ev = _sibling("evmove_play"), _sibling("evmove_export"), _sibling("evmove")
    torch.set_num_threads(args.threads)
    rows_of, logits_of, figures_of = pl.players(args.model, args.device)
    net = Path(drawluck.NET)
    rule = _core.EvRule(f"evrule:path={net},ev={args.ev},margin={args.margin}")
    rule8 = figures8_of = None
    if args.ev8:
        rule8 = _core.EvRule(f"evrule:path={net},ev={args.ev8},margin={args.margin}")
        device = torch.device(args.device)
        small = ex.rounded(ev.EvNet.load(args.model)).to(device).eval()

        def figures8_of(x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                y = small(torch.from_numpy(x.copy()).to(device))
            return y.double().cpu().numpy()

    for r in (rule, rule8):
        if r is not None and list(r.blind_inputs) != list(ev.MARK_INPUTS):
            raise SystemExit("the engine's file does not hide exactly the drawn-tile marks")
    folder = args.out / "parity"
    files = {
        "core": _core.__file__,
        "net": net,
        "ckpt": drawluck.CKPT,
        "model": args.model,
        "ev": args.ev,
        "ev8": args.ev8,
    }
    stage_meta(
        folder,
        {
            "stage": "parity",
            "seed": args.seed,
            "games_a_chunk": args.games,
            "margin": args.margin,
            "device": args.device,
            "blind_inputs": len(ev.MARK_INPUTS),
            "sha256": hashes(files),
        },
    )
    done, chunk = 0, 0
    while done < args.decisions:
        path = folder / f"chunk_{chunk:03d}.npz"
        if not path.exists():
            seeds = [args.seed + chunk * args.games + i for i in range(args.games)]
            t0 = time.time()
            got = parity_chunk(
                seeds, _core.HkState, rows_of, logits_of, figures_of, rule, args.margin,
                figures8_of, rule8,
            )  # fmt: skip
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, **got)
            tmp.replace(path)
            log(f"chunk {chunk}: {len(got['gap'])} decisions in {time.time() - t0:.0f} s")
        with np.load(path) as z:
            done += len(z["gap"])
        chunk += 1
    log(f"parity: {done} decisions in {chunk} chunks")
    print(json.dumps(parity_summary(folder, args.margin), indent=1), flush=True)


def parity_summary(
    folder: Path, margin: float, decisions: int = PARITY_DECISIONS
) -> dict[str, Any]:
    """What the chunks of `folder` say (the Done-when of plan Task 61). `passes` is given
    once they hold `decisions` decisions: the engine's figures within 0.01 point of
    PyTorch's on every action code, every decision that differs with its lead within 0.01
    point of the margin, and every offered win declared."""
    parts = []
    for p in sorted(folder.glob("chunk_*.npz")):
        with np.load(p) as z:
            parts.append({k: z[k] for k in z.files})
    if not parts:
        return {}
    if len({frozenset(p) for p in parts}) != 1:
        raise ValueError(f"{folder}: chunks made with and without the 8-bit file")
    cols = {
        c: np.concatenate([p[c] for p in parts]) for c in parts[0] if c not in ("wins", "games")
    }
    wins = np.sum([p["wins"] for p in parts], axis=0)
    n = len(cols["gap"])
    differ = cols["pick_t"] != cols["pick_e"]
    first_differs = cols["first_t"] != cols["first_e"]
    near = np.abs(cols["lead_t"] - margin) <= 0.01
    by_ev = cols["pick_t"] != cols["first_t"]
    # PyTorch's two best moves with exactly the same score: the study's code then takes the
    # lower action code, the engine's network policy (as in the app) the higher.
    tie = differ & first_differs & (cols["logit_lead"] == 0)
    twins = (np.maximum(cols["first_t"], cols["first_e"]) < 27) & (
        (cols["first_t"] - cols["first_e"]) % 9 == 0
    )
    out: dict[str, Any] = {
        "decisions": n,
        "games": int(np.sum([p["games"] for p in parts])),
        "margin": margin,
        "figure_gap": {
            "max": float(cols["gap"].max()),
            "p999": float(np.quantile(cols["gap"], 0.999)),
            "median": float(np.median(cols["gap"])),
            "max_all_codes": float(cols["gap_all"].max()),
        },
        "lead_gap_max": float(np.abs(cols["lead_t"] - cols["lead_e"]).max()),
        "first_choice_differs": int(first_differs.sum()),
        "first_choice_differs_logit_lead_max": float(cols["logit_lead"][first_differs].max())
        if first_differs.any()
        else 0.0,
        "best_move_differs": int((cols["top_t"] != cols["top_e"]).sum()),
        "decision_differs": int(differ.sum()),
        "decision_differs_lead_near_margin": int((differ & near).sum()),
        "decision_differs_first_choice_differs": int((differ & first_differs).sum()),
        "decision_differs_exact_tie": int(tie.sum()),
        # ... of which the two first choices discard the same tile of two suits.
        "decision_differs_tie_of_one_tile_in_two_suits": int((tie & twins).sum()),
        "decision_differs_other": int((differ & ~near & ~first_differs).sum()),
        "leads_within_0.01_of_margin": int(near.sum()),
        "rule_departs": float(by_ev.mean()),
        "rule_departs_by_stage": [
            float(by_ev[cols["stage"] == s].mean()) if (cols["stage"] == s).any() else None
            for s in range(3)
        ],
        "decisions_by_stage": [int((cols["stage"] == s).sum()) for s in range(3)],
        "wins_offered": int(wins[0]),
        "wins_declared_by_engine": int(wins[1]),
        "complete": n >= decisions,
    }
    out["passes"] = (
        bool(
            out["figure_gap"]["max_all_codes"] <= 0.01
            and out["decision_differs_other"] == 0
            and out["decision_differs_first_choice_differs"] == 0
            and wins[0] == wins[1]
        )
        if out["complete"]
        else None
    )
    if "max8" in cols:
        differ8 = cols["pick8"] != cols["pick_e"]
        out["int8"] = {
            "port_gap_max": float(cols["port8"].max()),
            "figure_off_mean": float(cols["mean8"].mean()),
            "figure_off_max_median": float(np.median(cols["max8"])),
            "figure_off_max_p95": float(np.quantile(cols["max8"], 0.95)),
            "figure_off_max": float(cols["max8"].max()),
            "best_move_differs": float((cols["top8"] != cols["top_e"]).mean()),
            "decision_differs": int(differ8.sum()),
            "decision_differs_share": float(differ8.mean()),
            "decision_differs_lead_off_margin_median": float(
                np.median(np.abs(cols["lead_e"][differ8] - margin))
            )
            if differ8.any()
            else 0.0,
        }
    return out


# ----- the match -----------------------------------------------------------------------------

LINEUPS = ("rule", "net", "search")


def lineup_specs(net: Path, ev: Path, belief: Path, margin: float) -> dict[str, str]:
    """Agent 0's spec for each lineup; the other three agents are the raw network."""
    return {
        "rule": f"evrule:path={net},ev={ev},margin={margin}",
        "net": f"net:path={net}",
        "search": f"netsearch:path={net},{EXPERT},belief={belief},weights=1,threads=1",
    }


def match(args: argparse.Namespace) -> None:
    specs = lineup_specs(args.net, args.ev, args.belief, args.margin)
    raw = specs["net"]
    folder = args.out / "match"
    files = {"exe": args.exe, "net": args.net, "ev": args.ev, "belief": args.belief}
    stage_meta(
        folder,
        {
            "stage": "match",
            "seed": MATCH_SEED,
            "walls_a_block": args.walls,
            "margin": args.margin,
            "agents": specs,
            "sha256": hashes(files),
        },
    )
    env = dict(os.environ, RAYON_NUM_THREADS=str(args.threads))
    for block in range(args.blocks):
        for name in LINEUPS:
            (folder / name).mkdir(exist_ok=True)
            path = folder / name / f"block_{block:03d}.json"
            if path.exists():
                continue
            tmp = path.with_suffix(".tmp")
            t0 = time.time()
            cmd = [
                str(args.exe), str(tmp), str(args.walls), str(MATCH_SEED + block),
                specs[name], raw, raw, raw,
            ]  # fmt: skip
            subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
            tmp.replace(path)
            log(f"block {block} {name}: {args.walls} walls in {time.time() - t0:.0f} s")
    print(json.dumps(match_summary(folder), indent=1), flush=True)


def block_points(
    path: Path, seed: int, walls: int, agents: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """A block's hands: agent 0's points by wall and seating `(walls, 4)`, and all four
    seats' points by wall and seating `(walls, 4, 4)`. The block must be the one of `seed`,
    `walls` and `agents`, with one hand for every wall and seat of agent 0."""
    d = json.loads(path.read_text(encoding="utf-8"))
    if (d["seed"], d["deals"], d["agents"]) != (seed, walls, agents):
        raise ValueError(f"{path}: the block of another seed, size or lineup")
    mine = np.zeros((walls, 4))
    full = np.zeros((walls, 4, 4))
    seen = np.zeros((walls, 4), dtype=np.int64)
    for h in d["hands"]:
        seat = h["seating"].index(0)
        mine[h["wall"], seat] = h["deltas"][seat]
        full[h["wall"], seat] = h["deltas"]
        seen[h["wall"], seat] += 1
    if not (seen == 1).all():
        raise ValueError(f"{path}: not one hand for every wall and seat of agent 0")
    return mine, full


def bootstrap(
    x: np.ndarray, level: float = 0.90, draws: int = 10_000, seed: int = 3
) -> list[float]:
    """The percentile range of the mean of `x` over `draws` resamples of its rows."""
    rng = np.random.default_rng(seed)
    means = np.concatenate(
        [x[rng.integers(0, len(x), size=(500, len(x)))].mean(axis=1) for _ in range(draws // 500)]
    )
    tail = (1 - level) / 2
    return [float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))]


def paired(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """`a` less `b` in points a hand, paired by wall (the mean of the wall's four seats)."""
    d = a.mean(axis=1) - b.mean(axis=1)
    return {
        "mean": float(d.mean()),
        "se": float(d.std(ddof=1) / np.sqrt(len(d))),
        "range90": bootstrap(d),
        "walls": len(d),
    }


def match_summary(folder: Path, walls: int = MATCH_WALLS) -> dict[str, Any]:
    """The blocks that every lineup has played: each lineup's points a hand at agent 0, and
    the paired differences with their 90 % ranges (bootstrap over walls). `passes` is given
    once they hold `walls` walls."""
    meta = read_meta(folder)
    names = sorted(
        set.intersection(*[{p.name for p in (folder / n).glob("block_*.json")} for n in LINEUPS])
    )
    if meta is None or not names:
        return {}
    raw = meta["agents"]["net"]
    mine: dict[str, np.ndarray] = {}
    full: dict[str, np.ndarray] = {}
    for n in LINEUPS:
        got = [
            block_points(
                folder / n / name,
                meta["seed"] + int(Path(name).stem.split("_")[1]),
                meta["walls_a_block"],
                [meta["agents"][n], raw, raw, raw],
            )
            for name in names
        ]
        mine[n] = np.concatenate([g[0] for g in got])
        full[n] = np.concatenate([g[1] for g in got])
    lead = paired(mine["rule"], mine["search"])
    same = (full["rule"] == full["net"]).all(axis=2)
    complete = len(mine["rule"]) >= walls
    return {
        "blocks": len(names),
        "walls": len(mine["rule"]),
        "hands_a_lineup": int(mine["rule"].size),
        "points_a_hand": {n: float(mine[n].mean()) for n in LINEUPS},
        "won": {n: float((mine[n] > 0).mean()) for n in LINEUPS},
        "lost": {n: float((mine[n] < 0).mean()) for n in LINEUPS},
        "rule_less_search": lead,
        "rule_less_net": paired(mine["rule"], mine["net"]),
        "search_less_net": paired(mine["search"], mine["net"]),
        "rule_hands_as_the_network_s": float(same.mean()),
        "pass_mark": "the 90 % range of rule_less_search lies wholly above zero",
        "complete": complete,
        "passes": bool(lead["range90"][0] > 0) if complete else None,
    }


# ----- the time of a decision ----------------------------------------------------------------


def pinned(cmd: list[str]) -> list[str]:
    """`cmd` on one performance core (Windows `start /affinity`)."""
    if os.name != "nt":
        return cmd
    return ["cmd", "/c", "start", "/b", "/wait", "/affinity", TIMING_CPU_MASK, *cmd]


def time_stage(args: argparse.Namespace) -> None:
    rule = f"evrule:path={args.net},ev={args.ev},margin={args.margin}"
    runs = [("raw", "raw", "none"), ("rule", rule, "none"), ("search", EXPERT, str(args.belief))]
    if args.ev8:
        runs.insert(
            2, ("rule8", f"evrule:path={args.net},ev={args.ev8},margin={args.margin}", "none")
        )
    folder = args.out / "time"
    mjs = Path(__file__).with_name("search_budget_timing.mjs")
    files = {
        "exe": args.exe,
        "mjs": mjs,
        "net": args.net,
        "ev": args.ev,
        "ev8": args.ev8,
        "belief": args.belief,
    }
    files |= {p.name: p for p in sorted(args.wasm.glob("*.wasm"))}
    stage_meta(
        folder,
        {
            "stage": "time",
            "timed": args.timed,
            "warmup": args.warmup,
            "seed": TIME_SEED,
            "margin": args.margin,
            "expert": EXPERT,
            "cpu_mask": TIMING_CPU_MASK,
            "sha256": hashes(files),
        },
    )
    tail = [str(args.timed + args.warmup), str(args.warmup), str(TIME_SEED)]
    for r in range(args.rounds):
        for name, setting, belief in runs:
            for side, head in (
                ("native", [str(args.exe)]),
                ("node", ["node", str(mjs), str(args.wasm)]),
            ):
                path = folder / f"{side}-{name}-r{r}.json"
                if path.exists():
                    continue
                cmd = pinned([*head, str(args.net), belief, setting, *tail])
                got = subprocess.run(cmd, check=True, capture_output=True, text=True)
                rows = json.loads(got.stdout.strip().splitlines()[-1])
                if len(rows) != args.timed:
                    raise SystemExit(f"{path.name}: {len(rows)} rows")
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows), encoding="utf-8")
                tmp.replace(path)
                q = quantiles([row["ms"] for row in rows])
                log(f"{path.stem}: median {q['median']:.2f} ms, mean {q['mean']:.2f} ms")
    print(json.dumps(time_summary(folder), indent=1), flush=True)


def quantiles(ms: list[float]) -> dict[str, float]:
    v = sorted(ms)
    at = lambda p: v[round((len(v) - 1) * p)]  # noqa: E731
    return {
        "n": len(v),
        "median": at(0.5),
        "p95": at(0.95),
        "mean": float(np.mean(v)),
        "max": v[-1],
    }


def run_times(
    rounds: dict[int, dict[str, float]], raw: dict[int, dict[str, float]]
) -> dict[str, Any]:
    """One agent's rounds on one side, and the same as multiples of the raw network's
    figures `raw` of the same rounds: each figure is the median over the rounds."""
    both = [r for r in sorted(rounds) if r in raw]

    def over(key: str) -> float:
        return float(np.median([q[key] for q in rounds.values()]))

    def to_raw(key: str, base: str) -> float | None:
        return float(np.median([rounds[r][key] / raw[r][base] for r in both])) if both else None

    return {
        "rounds": len(rounds),
        "median_ms": over("median"),
        "p95_ms": over("p95"),
        "mean_ms": over("mean"),
        "median_ms_by_round": [rounds[r]["median"] for r in sorted(rounds)],
        "mean_ms_by_round": [rounds[r]["mean"] for r in sorted(rounds)],
        "mean_times_raw_mean": to_raw("mean", "mean"),
        "median_times_raw_median": to_raw("median", "median"),
        "p95_times_raw_median": to_raw("p95", "median"),
    }


def time_summary(folder: Path) -> dict[str, Any]:
    """For each agent and side, over the rounds: the median of the round's median, p95 and
    mean, and the same as multiples of the raw network's in the same round. A core shared
    with other jobs stretches a long decision more surely than a short one, so the ratio of
    the means is the fair one under load; the medians are the lab study's measure."""
    runs: dict[tuple[str, str], dict[int, dict[str, float]]] = {}
    for p in sorted(folder.glob("*-r*.json")):
        side, name, r = p.stem.split("-")
        rows = json.loads(p.read_text(encoding="utf-8"))
        runs.setdefault((side, name), {})[int(r[1:])] = quantiles([row["ms"] for row in rows])
    return {
        f"{side}-{name}": run_times(rounds, runs.get((side, "raw"), {}))
        for (side, name), rounds in sorted(runs.items())
    }


# ----- report --------------------------------------------------------------------------------

STAGES = ("parity", "match", "time")


def report(args: argparse.Namespace) -> None:
    """Every stage's summary in `report.json`. Stages that read another network, EV model
    or hand-reading model than each other are refused."""
    metas = {s: m for s in STAGES if (m := read_meta(args.out / s)) is not None}
    for key in ("net", "ev", "ev8", "belief"):
        seen = {m["sha256"][key] for m in metas.values() if m["sha256"].get(key)}
        if len(seen) > 1:
            raise SystemExit(f"{args.out}: the stages did not read the same {key} file")
    out = {
        "sha256": {s: m["sha256"] for s, m in metas.items()},
        "parity": parity_summary(
            args.out / "parity", metas.get("parity", {}).get("margin", args.margin)
        ),
        "match": match_summary(args.out / "match"),
        "time": time_summary(args.out / "time"),
    }
    (args.out / "report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=("parity", "match", "time", "report"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--net", type=Path, help="the playing network (hour-72 .mjnn)")
    ap.add_argument("--ev", type=Path, help="the EV model's engine file")
    ap.add_argument("--ev8", type=Path, help="its 8-bit file")
    ap.add_argument("--belief", type=Path, help="the app's hand-reading model")
    ap.add_argument("--exe", type=Path, help="budget_match (match) or budget_time (time)")
    ap.add_argument("--model", type=Path, help="parity: the EV model's PyTorch file")
    ap.add_argument("--device", default="cuda", help="parity: where PyTorch runs")
    ap.add_argument(
        "--decisions", type=int, default=PARITY_DECISIONS, help="parity: at least so many"
    )
    ap.add_argument("--games", type=int, default=256, help="parity: hands a chunk")
    ap.add_argument("--seed", type=int, default=64_000_000, help="parity: the first hand's seed")
    ap.add_argument("--blocks", type=int, default=100, help="match: blocks of walls")
    ap.add_argument("--walls", type=int, default=100, help="match: walls a block")
    ap.add_argument("--wasm", type=Path, help="time: the wasm-pack package of search-wasm")
    ap.add_argument("--rounds", type=int, default=3, help="time: rounds")
    ap.add_argument("--timed", type=int, default=TIMED, help="time: decisions timed a run")
    ap.add_argument("--warmup", type=int, default=WARMUP, help="time: decisions played first")
    args = ap.parse_args()
    {"parity": parity, "match": match, "time": time_stage, "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
