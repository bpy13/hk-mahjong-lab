"""Mistake mining: same-rung hands, every decision labelled by network + search (Tasks 42a, 42).

    python experiments/mine_mistakes.py label     --out runs/p13_mistakes_pilot --hands 50
    python experiments/mine_mistakes.py summary   --out runs/p13_mistakes_pilot
    python experiments/mine_mistakes.py puzzles   --out runs/p13_mistakes_pilot --count 40
    python experiments/mine_mistakes.py all       --out runs/p13_mistakes_pilot --hands 50

``label`` plays, per band, ``--hands`` hands with all four seats held by that band's rung (so
the positions are the ones the band's games produce) and writes one line per decision to
``<out>/decisions-<band>.jsonl`` (shape: :func:`validate_decision`) and one line per hand to
``<out>/hands.jsonl`` (seed and every action, so any position replays). Every decision with
more than one legal move gets the **reference**: the network's search with every legal move
scored root-fixed against the same determinizations (``NetSearcher.score_all``), so each
option has a mean EV, a standard error and a paired loss to the best. Bands are rungs of
``runs/p13_ladder/ladder.json`` (Task 40). Resumable: a hand already in ``hands.jsonl`` is not
replayed. Runs from this checkout; worker processes come from ``HKQ_THREADS`` (default 8), one
search thread each.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

NET = "runs/luckless48/final.mjnn"
BELIEF = "models/belief-order.mjnn"
LADDER = "runs/p13_ladder/ladder.json"
#: Pilot bands (Task 42a): the lowest non-random rung, two middle ones, the raw network
#: (rungs of Task 40's ladder.json).
BANDS = ["easy", "net-t4.47", "net-t3.07", "net"]
#: The provisional reference (Task 39 not finished): the deepest `fast`-rollout setting timed:
#: `k3-n64-fast-d4` is the screen's only setting with a gain above 0 (+2.50 [+0.55, +4.38]);
#: timed here at 1.9 s a decision on one thread (n64 full: 0.62 s). Every legal move is scored.
REFERENCE = {"samples": 64, "rollout": "fast", "depth": 4}
FLAT_LOSS = 0.2
#: Today's grade lines in the app (points a hand): great, good, inaccuracy, mistake.
LINES = (0.3, 1.0, 3.0, 8.0)
WORDS = ("great", "good", "inaccuracy", "mistake", "blunder")
#: One decision in this many is labelled again with a new seed (repeatability).
RECHECK_EVERY = 20


def word(loss: float, lines: tuple[float, ...] = LINES) -> str:
    """The grade word of a loss under ``lines`` (upper limit of each word)."""
    for limit, w in zip(lines, WORDS, strict=False):
        if loss <= limit:
            return w
    return WORDS[-1]


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def reference_spec(net: str, belief: str | None, ref: dict[str, Any]) -> str:
    """The ``netsearch:`` spec of the reference (one thread; every legal move is forced in)."""
    text = f"path={net},candidates=1,samples={ref['samples']},rollout={ref['rollout']}"
    if ref.get("depth") is not None:
        text += f",leaf=value,depth={ref['depth']}"
    if belief:
        text += f",belief={belief},weights=1"
    return f"netsearch:{text},threads=1"


def band_specs(ladder: str = LADDER, bands: list[str] | None = None) -> dict[str, dict[str, Any]]:
    d = json.loads((ROOT / ladder).read_text(encoding="utf-8"))
    rungs = {r["name"]: r for r in d["rungs"]}
    return {
        b: {
            "spec": rungs[b]["spec"],
            "elo": rungs[b]["chess"],
            "temperature": rungs[b]["temperature"],
        }
        for b in (bands or BANDS)
    }


def hand_seed(band: str, i: int) -> int:
    return (zlib.crc32(f"mistakes|{band}".encode()) % 100_000) * 100_000 + i


_SEARCHERS: dict[str, Any] = {}


def searcher(spec: str) -> Any:
    from mahjong._core import NetSearcher

    if spec not in _SEARCHERS:
        _SEARCHERS[spec] = NetSearcher(spec)
    return _SEARCHERS[spec]


def moves_of(
    analysis: dict[str, Any], played: int, temperature: float | None
) -> list[dict[str, Any]]:
    """Options best first: action code, EV, SE, prior, loss to the best, its paired SE, and
    the probability the band's rung plays it (exact for a sampled rung, 1/0 for the raw
    network, ``None`` for the old bots)."""
    opts = analysis["options"]
    rung: dict[int, float] = {}
    if temperature:
        w = {o["action"]: max(o["prior"], 1e-300) ** (1.0 / temperature) for o in opts}
        tot = sum(w.values())
        rung = {a: x / tot for a, x in w.items()}
    out = []
    for o in opts:
        a = o["action"]
        out.append(
            {
                "action": a,
                "text": o["text"],
                "ev": round(o["mean"], 4),
                "se": round(o["se"], 4),
                "prior": round(o["prior"], 5),
                "loss": round(max(0.0, -o["to_best"]), 4),
                "loss_se": round(o["to_best_se"], 4),
                "rung_prob": round(rung[a], 5) if a in rung else None,
            }
        )
    out.sort(key=lambda m: (m["loss"], -m["prior"]))
    return out


def is_flat(moves: list[dict[str, Any]]) -> bool:
    """Every move's loss is below 0.2 points or its 95 % range covers 0."""
    return all(m["loss"] < FLAT_LOSS or m["loss"] - 1.96 * m["loss_se"] <= 0 for m in moves)


def label(
    state: Any, played: int, seed: int, spec: str, temperature: float | None
) -> dict[str, Any]:
    """The reference labels of one decision (the state before ``played``)."""
    legal = state.legal_actions()
    rec: dict[str, Any] = {"legal_count": len(legal), "forced": len(legal) == 1}
    if rec["forced"]:
        return rec
    t0 = time.perf_counter()
    a = searcher(spec).score_all(state, seed=seed)
    secs = time.perf_counter() - t0
    moves = moves_of(a, played, temperature)
    by = {m["action"]: m for m in moves}
    rec.update(
        moves=moves,
        flat=is_flat(moves),
        loss=by[played]["loss"],
        loss_se=by[played]["loss_se"],
        seed=seed,
        seconds=round(secs, 4),
    )
    return rec


def play_hand(
    band: str, band_spec: str, temperature: float | None, i: int, cfg: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One same-rung hand: all four seats are ``band_spec``; every decision labelled."""
    from mahjong._core import HkState, agent_action

    seed = hand_seed(band, i)
    state = HkState(seed)
    spec = reference_spec(cfg["net"], cfg["belief"], cfg["reference"])
    decisions: list[dict[str, Any]] = []
    actions: list[int] = []
    turn = 0
    while not state.is_terminal():
        seat = state.current_player()
        assert seat is not None
        action = int(agent_action(state, band_spec, seed * 1000 + turn))
        rec: dict[str, Any] = {
            "game": f"{band}-{i}",
            "deal_id": seed,
            "band": band,
            "rung_elo": cfg["elo"][band],
            "seat": seat,
            "turn": turn,
            "phase": state.phase(),
            "wall_left": len(state.wall()),
            "position": {"seat": seat, "hand": sorted(state.hand(seat)), "step": turn},
            "played": action,
            "reference": spec,
        }
        rec.update(label(state, action, seed * 1000 + turn, spec, temperature))
        if not rec["forced"] and turn % RECHECK_EVERY == 0:
            again = label(state, action, seed * 1000 + turn + 500, spec, temperature)
            rec["repeat"] = {"best": again["moves"][0]["action"], "loss": again["loss"]}
        decisions.append(rec)
        state.apply(action)
        actions.append(action)
        turn += 1
    res = state.result() or {}
    hand = {
        "game": f"{band}-{i}",
        "band": band,
        "seed": seed,
        "actions": actions,
        "points": list(res.get("deltas", [])) if isinstance(res, dict) else [],
    }
    return hand, decisions


def _worker(args: tuple[str, str, float | None, int, dict[str, Any]]) -> Any:
    return play_hand(*args)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def config(args: argparse.Namespace | None = None) -> dict[str, Any]:
    ref = dict(REFERENCE)
    if args is not None:
        ref["samples"] = args.samples
        ref["depth"] = args.depth
    specs = band_specs()
    return {
        "net": NET,
        "belief": BELIEF,
        "reference": ref,
        "elo": {b: s["elo"] for b, s in specs.items()},
        "specs": specs,
    }


def stage_label(out: Path, hands: int, threads: int, cfg: dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    done = {h["game"] for h in read_jsonl(out / "hands.jsonl")}
    jobs = [
        (b, cfg["specs"][b]["spec"], cfg["specs"][b]["temperature"], i, cfg)
        for i in range(hands)
        for b in BANDS
        if f"{b}-{i}" not in done
    ]
    log(f"label: {len(jobs)} hands to play ({threads} workers); reference {cfg['reference']}")
    t0 = time.perf_counter()
    with (
        ProcessPoolExecutor(threads) as pool,
        (out / "hands.jsonl").open("a", encoding="utf-8") as hf,
    ):
        for n, (hand, recs) in enumerate(pool.map(_worker, jobs), 1):
            with (out / f"decisions-{hand['band']}.jsonl").open("a", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            hf.write(json.dumps(hand) + "\n")
            hf.flush()
            if n % 5 == 0 or n == len(jobs):
                log(f"  {n}/{len(jobs)} hands, {time.perf_counter() - t0:.0f} s")
    log(f"label done in {time.perf_counter() - t0:.0f} s")


def validate_decision(r: dict[str, Any]) -> list[str]:
    """Problems with one decision line (empty when valid)."""
    keys = (
        "game",
        "deal_id",
        "seat",
        "band",
        "rung_elo",
        "position",
        "legal_count",
        "forced",
        "played",
        "phase",
        "wall_left",
        "reference",
        "turn",
    )
    errors = [f"missing {k}" for k in keys if k not in r]
    if errors:
        return errors
    if r["phase"] not in ("turn", "claim", "rob", "flower"):
        errors.append(f"unknown phase {r['phase']}")
    if r["forced"]:
        return errors
    for k in ("moves", "flat", "loss", "loss_se", "seed"):
        if k not in r:
            errors.append(f"missing {k}")
    if errors:
        return errors
    moves = r["moves"]
    if len(moves) != r["legal_count"]:
        errors.append("every legal move must be scored")
    by = {m["action"]: m for m in moves}
    if r["played"] not in by:
        errors.append("the move played must be among the scored moves")
    elif by[r["played"]]["loss"] != r["loss"]:
        errors.append("loss must be the played move's loss")
    if moves and moves[0]["loss"] != min(m["loss"] for m in moves):
        errors.append("moves must be best first")
    for m in moves:
        for k in ("action", "ev", "se", "prior", "loss", "loss_se", "rung_prob"):
            if k not in m:
                errors.append(f"move missing {k}")
        if m.get("loss", 0) < 0:
            errors.append("negative loss")
    return errors


# -- puzzle candidates (rules of Task 44 at today's lines) ---------------------------------


def position_key(r: dict[str, Any]) -> str:
    """Own hand, seat and wall left, plus the hand's actions up to the decision (the game id
    and step name them in the pilot; Task 44 uses the full river key)."""
    return json.dumps([r["game"], r["turn"]])


def candidate(r: dict[str, Any], lines: tuple[float, ...] = LINES) -> dict[str, Any] | None:
    """A candidate from a decision, or ``None``: not forced or flat, the band's bot lost at
    least the inaccuracy line, the best move is clear (the second best loses at least that
    line and its 95 % range is above 0)."""
    if r["forced"] or r["flat"] or r["loss"] < lines[2]:
        return None
    ranked = r["moves"]
    if len(ranked) < 2:
        return None
    second = ranked[1]
    if second["loss"] < lines[2] or second["loss"] - 1.96 * second["loss_se"] <= 0:
        return None
    return {
        "game": r["game"],
        "band": r["band"],
        "rung_elo": r["rung_elo"],
        "seat": r["seat"],
        "turn": r["turn"],
        "phase": r["phase"],
        "position": r["position"],
        "best": ranked[0]["action"],
        "bot_move": r["played"],
        "bot_loss": r["loss"],
        "bot_loss_se": r["loss_se"],
        "word": word(r["loss"], lines),
        "moves": ranked,
    }


def stage_puzzles(out: Path, count: int, bands: list[str] | None = None) -> list[dict[str, Any]]:
    bands = bands or BANDS
    per_band: dict[str, list[dict[str, Any]]] = {b: [] for b in bands}
    seen: set[str] = set()
    for b in bands:
        for r in read_jsonl(out / f"decisions-{b}.jsonl"):
            c = candidate(r)
            if c is None or (key := position_key(r)) in seen:
                continue
            seen.add(key)
            per_band[b].append(c)
        per_band[b].sort(key=lambda d: -d["bot_loss"])
    quota = count // len(bands)
    chosen = [d for b in bands for d in per_band[b][:quota]]
    rest = sorted((d for b in bands for d in per_band[b][quota:]), key=lambda d: -d["bot_loss"])
    chosen += rest[: count - len(chosen)]
    chosen.sort(key=lambda d: (bands.index(d["band"]), -d["bot_loss"]))
    (out / "candidates.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    avail = {b: len(v) for b, v in per_band.items()}
    log(f"puzzles: {len(chosen)} chosen; available per band {json.dumps(avail)}")
    return chosen


def summarize(out: Path, bands: list[str] | None = None) -> dict[str, Any]:
    """Per band: counts, the share forced and flat, seconds a labelled decision, how often a
    second labelling picks the same best move, and the played-move loss distribution."""
    res: dict[str, Any] = {}
    for b in bands or BANDS:
        rows = read_jsonl(out / f"decisions-{b}.jsonl")
        if not rows:
            continue
        scored = [r for r in rows if not r["forced"]]
        graded = [r for r in scored if not r["flat"]]
        ls = sorted(r["loss"] for r in graded)

        def q(p: float, ls: list[float] = ls) -> float | None:
            return ls[min(len(ls) - 1, int(p * len(ls)))] if ls else None

        rep = [r for r in scored if "repeat" in r]
        secs = sum(r["seconds"] for r in scored)
        n = max(len(scored), 1)
        res[b] = {
            "hands": len({r["game"] for r in rows}),
            "decisions": len(rows),
            "decisions_per_hand": len(rows) / len({r["game"] for r in rows}),
            "forced_share": 1 - len(scored) / len(rows),
            "flat_share": sum(bool(r["flat"]) for r in scored) / n,
            "label_seconds_per_decision": secs / n,
            "label_thread_hours": secs / 3600,
            "played_loss_mean": sum(ls) / len(ls) if ls else None,
            "played_loss_p50_p90_p97": [q(0.5), q(0.9), q(0.97)],
            "share_above_lines": [
                sum(1 for x in ls if x > line) / len(ls) if ls else None for line in LINES
            ],
            "rechecked": len(rep),
            "same_best_share": (
                sum(r["repeat"]["best"] == r["moves"][0]["action"] for r in rep) / len(rep)
                if rep
                else None
            ),
            "same_word_share": (
                sum(word(r["repeat"]["loss"]) == word(r["loss"]) for r in rep) / len(rep)
                if rep
                else None
            ),
        }
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("stage", choices=["label", "summary", "puzzles", "all"])
    p.add_argument("--out", default="runs/p13_mistakes_pilot")
    p.add_argument("--hands", type=int, default=50)
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--samples", type=int, default=REFERENCE["samples"])
    p.add_argument("--depth", type=int, default=REFERENCE["depth"])
    args = p.parse_args()
    out = ROOT / args.out
    threads = int(os.environ.get("HKQ_THREADS", "8"))
    if args.stage in ("label", "all"):
        stage_label(out, args.hands, threads, config(args))
    if args.stage in ("summary", "all"):
        print(json.dumps(summarize(out), indent=1))
    if args.stage in ("puzzles", "all"):
        stage_puzzles(out, args.count)


if __name__ == "__main__":
    main()
