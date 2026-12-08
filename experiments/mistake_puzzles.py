# ruff: noqa: E501
"""Plan Tasks 44, 44b and 44c: spot puzzles from the bots' mistakes, and the old pool re-solved.

    python experiments/mistake_puzzles.py cands  [--cap 450]
    python experiments/mistake_puzzles.py deep   [--workers N]      # job: mistake_puzzles_job.ps1
    python experiments/mistake_puzzles.py pool   [--workers N]      # job: mistake_puzzles_job.ps1
    python experiments/mistake_puzzles.py rungs  [--workers N]      # job: mistake_puzzles_job.ps1
    python experiments/mistake_puzzles.py build  [--out drills/mahjong-puzzles-v2.json]

Input: the stable relabelling of Task 42 (``runs/p13_mistakes_stable``). Task 44c: the answer is
the steady search's best (``k3-n64-fast-d4``, distilled value head: ``stable_best``), every EV is
its own (the owner, 2026-12-07: "any EV related task must use steady"); Task 44 took the stronger
bot's pick (``k3-n128-fast-full``). Outputs go to ``runs/p13_puzzles_steady``.

``cands``: a decision is a candidate when it is not trivial (forced or flat), the band's bot lost
at least the ``good`` line (2 points) against the steady best, and the best is clear (the second
best loses at least that line and the 95 % range of that lead is above 0); deduped on the position
key (own hand, every seat's melds and flowers, every river in order, wall left, seat, round wind),
then at most ``--cap`` a band (seeded shuffle). ``build`` ships only those that also pass the
``inaccuracy`` line (6 points, both bars; orchestrator's call, 2026-12-07) and keeps the 2-to-6
point ones in a side file, so a lower bar needs no new solve.
``deep``: per candidate, the steady search on two new seeds at 4 times the samples must pick the same best; the
theme (``mahjong.teach.themes``, from the app engine's hint reasons) and the good-or-better
probability of every ladder rung (exact softmax for the temperature rungs, 16 samples for the
others) are recorded, so the puzzle rating can be refitted on any rung table.
``pool``: the 2,063 old pool puzzles replayed under today's rules and graded with the same
reference: keep (same best, still clear), re-answer (best changed, clear), drop.
``rungs``: brings older rows onto today's rung table (Task 44b; new rows have it already).
``build``: puzzle ratings (``puzzle_elo.crossing_rating`` on ``ladder.json``'s ``top`` scale), dedupe,
drop a puzzle the strongest rung (``expert-knee``) answers well less often than a random mover
(Task 44c), ``drills/mahjong-puzzles-v2.json``, counts.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments"))

#: Data (inputs and outputs) live in the checkout; a frozen job runs the code from its own copy
#: and sets ``PUZZLES_DATA`` to the checkout. The network paths in the specs are relative to the cwd.
DATA = Path(os.environ.get("PUZZLES_DATA", ROOT))
STABLE = DATA / "runs/p13_mistakes_stable"
HANDS = (
    DATA / "runs/p13_mistakes/hands.jsonl"
)  # seed and actions (the stable run keeps only the labels)
OUT = DATA / "runs/p13_puzzles_steady"
PROPOSAL = DATA / "runs/p13_grading/proposal.json"
LADDER = DATA / "runs/p13_ladder/ladder.json"
#: hk-games beside the checkout, or beside the main clone for a worktree in ``.worktrees``.
_POOL = "hk-games/runs/mahjong-puzzles/puzzles-old-rules.json"
POOL_IN = next(
    (d / _POOL for d in (DATA.parent, DATA.parent.parent) if (d / _POOL).exists()),
    DATA.parent / _POOL,
)
#: Offsets of the two deeper solves' seeds (the stable relabel's own seed is ``deal_id * 1000 + turn``).
SEED_OFFSETS = (101_003, 202_007)
DEEP_FACTOR = 4
SAMPLES_RUNG = 16
HINT_SAMPLES = 24
TILE_NAMES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + [
    "E",
    "S",
    "W",
    "N",
    "Wh",
    "G",
    "R",
    "F1",
    "F2",
    "F3",
    "F4",
    "S1",
    "S2",
    "S3",
    "S4",
]
GRADES = ("best", "good", "inaccuracy", "mistake", "blunder")
#: Reasons whose ``points`` is a search's EV gap (``reason.wins`` states the hand's value instead).
POINTS_KEYS = ("reason.score_margin", "reason.score_loss", "reason.close_call")
#: The strongest rung of the top scale (``elo_ladder.KNEE``).
KNEE = "expert-knee"


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def lines_of(which: str = "proposal") -> dict[str, float]:
    """The grade lines (points): ``proposal`` is the owner's (option (e), Task 46d), ``today`` the
    old app lines."""
    if which == "today":
        return {"great": 0.3, "good": 1.0, "inaccuracy": 3.0, "mistake": 8.0}
    return json.loads(PROPOSAL.read_text(encoding="utf-8"))["lines"]


def grade_word(loss: float, lines: dict[str, float]) -> str:
    """Best at 0 or below; then each word while the loss is under its line, as the app's
    ``grade_for`` (solver.rs): ``best`` (no loss), ``good``, ``inaccuracy``, ``mistake``,
    ``blunder``. A loss exactly on a line takes the harsher word, as in the app."""
    if loss <= 0:
        return "best"
    if loss < lines["good"]:
        return "good"
    if loss < lines["inaccuracy"]:
        return "inaccuracy"
    if loss < lines["mistake"]:
        return "mistake"
    return "blunder"


# -- positions -----------------------------------------------------------------------------------


def position_key(obs: dict[str, Any]) -> str:
    """Own hand, every seat's melds and flowers, every river in order, wall left, seat, phase, the
    claimed tile and the round wind (always east in this rule set)."""
    return json.dumps(
        [
            sorted(obs["hand"]),
            [
                [(m["kind"], m["tile"], m["concealed"], m["from"]) for m in ms]
                for ms in obs["melds"]
            ],
            obs["bonus"],
            obs["river"],
            obs["wall_remaining"],
            obs["seat"],
            obs["phase"],
            obs.get("claim"),
            "east",
        ],
        default=str,
    )


def replay(seed: int, actions: list[int], upto: int) -> tuple[Any, list[tuple[int, int]]]:
    """The lab state before action ``upto`` of the hand, and ``(player, code)`` of every earlier action."""
    from mahjong._core import HkState

    state = HkState(seed)
    hist = []
    for code in actions[:upto]:
        hist.append((state.current_player(), code))
        state.apply(code)
    return state, hist


_API: Any = None


def app_api() -> Any:
    global _API
    if _API is None:
        import mahjong_app_api

        _API = mahjong_app_api.MahjongApi()
    return _API


def app_position(
    wall: list[int], seed: int, hist: list[tuple[int, int]], seat: int
) -> dict[str, Any]:
    """The app engine's position JSON of a hand: wall, rules and history in the app's shapes."""
    api = app_api()
    pos = {
        "api": 0,
        "game": "mahjong",
        "seed": seed,
        "human_seats": [seat],
        "wall": [TILE_NAMES[t] for t in wall],
        "history": [{"player": p, "action": {"code": c}} for p, c in hist],
    }
    r = json.loads(api.restore(json.dumps(pos)))
    if "error" in r:
        raise ValueError(r["error"])
    gid = r["game_id"]
    try:
        snap = json.loads(api.snapshot(gid))
    finally:
        api.drop_game(gid)
    return {k: snap[k] for k in ("api", "game", "rules", "seed", "human_seats", "wall", "history")}


def app_hint(
    position: dict[str, Any], seat: int
) -> tuple[dict[str, Any], dict[int, dict[str, Any]], str]:
    """``(hint, legal action objects by code, phase)`` of the app engine at ``position``."""
    api = app_api()
    gid = json.loads(api.restore(json.dumps(position)))["game_id"]
    try:
        legal = json.loads(api.legal_actions(gid))
        hint = json.loads(api.hint_with_samples(gid, seat, 0, HINT_SAMPLES))
    finally:
        api.drop_game(gid)
    return hint, {a["code"]: a for a in legal["actions"]}, legal["phase"]


# -- the clear-best rule -------------------------------------------------------------------------


def second_best(
    moves: list[dict[str, Any]], pick: int
) -> tuple[dict[str, Any], float, float, bool] | None:
    """``(second best move, its loss to the pick, paired SE, exact)`` among the moves other than the pick."""
    import mine_mistakes as M

    others = [m for m in moves if m["action"] != pick]
    if not others or pick not in {m["action"] for m in moves}:
        return None
    s = max(others, key=lambda m: m["ev"])
    loss, se, exact = M.stable_loss(moves, pick, s["action"])
    return s, loss, se, exact


def is_clear(moves: list[dict[str, Any]], pick: int, line: float) -> bool:
    """The second best loses at least ``line`` to the pick and the 95 % range of that lead is above 0."""
    sb = second_best(moves, pick)
    if sb is None:
        return False
    _, loss, se, _ = sb
    return loss >= line and loss - 1.96 * se > 0


def candidate(r: dict[str, Any], line: float) -> bool:
    """A graded stable decision the band's bot lost by ``line`` or more against the steady best,
    with a clear best."""
    if r["forced"] or r["flat"] or r["stable_loss"] < line:
        return False
    return is_clear(r["moves"], r["stable_best"], line)


def ships(r: dict[str, Any], line: float) -> bool:
    """A solved row goes into the puzzle file: a pool puzzle always (its own bar), a bot mistake
    when the bot's loss and the lead of the best both reach ``line`` (the inaccuracy line)."""
    return r["origin"] != "bot_mistake" or (r["bot_loss"] >= line and r["second"]["loss"] >= line)


def knee_below_random(gp: dict[str, float]) -> bool:
    """The strongest rung answers well less often than a random mover: the answer likely
    contradicts every strong bot (Task 44b's note), so the puzzle is dropped."""
    return gp.get(KNEE, 1.0) < gp["random"]


# -- rungs -----------------------------------------------------------------------------------------


def rung_table() -> dict[str, dict[str, Any]]:
    """The rungs a puzzle is rated on (Task 44b): every bot of ``ladder.json``'s ``top`` scale
    (411-wall sessions, luck weight 2.2; the owner, 2026-12-06) with spec, temperature and rating.
    ``expert`` (``k3-n128``, 3,008) is left out: Task 44 had it name the best move; since Task 44c
    the steady search does, but 16 plays of ``k3-n128`` a puzzle would cost about as much as the
    rest of the solve, and ``expert-knee`` (3,019) already tops the scale."""
    import elo_ladder as EL
    import grading_rating as GR

    top = json.loads(LADDER.read_text(encoding="utf-8"))["top"]
    specs = {**GR.BOTS, EL.KNEE: EL.KNEE_SPEC}
    out = {}
    for name, r in top["ratings"].items():
        t = top["probes"].get(name)
        if name == "expert" or (t is None and name not in specs):
            continue
        spec = f"net:path={EL.NET},temperature={t}" if t else specs[name]
        out[name] = {"spec": spec, "temperature": t, "rating": r["rating"]}
    return out


def net_priors(state: Any) -> dict[int, float]:
    """The hour-72 network's policy over the legal moves: the temperature rungs play this
    network, so their probabilities come from its priors (Task 44 used the stable search's
    distilled network by mistake; its policy differs by up to 0.70)."""
    import elo_ladder as EL
    from mahjong import drawluck

    p = drawluck.policy_probs([state], EL.NET)[0]
    return {a: float(p[a]) for a in state.legal_actions()}


def good_set(moves: list[dict[str, Any]], pick: int, good: float) -> set[int]:
    """Moves graded best or good against the pick (loss at most ``good``, signed)."""
    ev = {m["action"]: m["ev"] for m in moves}
    return {a for a, e in ev.items() if ev[pick] - e <= good}


def rung_good_probs(
    state: Any, good: set[int], seed: int, skip: frozenset[str] = frozenset()
) -> dict[str, float]:
    """Each rung's probability of picking a good-or-better move: exact for ``random`` (the share
    of good moves among the legal ones) and for a temperature rung (softmax of the hour-72
    network's priors), a share of ``SAMPLES_RUNG`` plays for the others (one play for a network
    without temperature, which is deterministic). Sampled rungs named in ``skip`` are left out."""
    from mahjong._core import agent_action

    priors = net_priors(state)
    out = {}
    for name, r in rung_table().items():
        t = r["temperature"]
        if name == "random":
            out[name] = sum(a in good for a in priors) / len(priors)
            continue
        if t:
            w = {a: max(p, 1e-300) ** (1.0 / t) for a, p in priors.items()}
            tot = sum(w.values())
            out[name] = sum(x for a, x in w.items() if a in good) / tot
            continue
        if name in skip:
            continue
        n = 1 if r["spec"].startswith("net:") else SAMPLES_RUNG
        hits = sum(int(agent_action(state, r["spec"], seed * 31 + i)) in good for i in range(n))
        out[name] = hits / n
    return out


# -- grading one position --------------------------------------------------------------------------


def _specs() -> tuple[str, str]:
    """``(steady, deep steady)`` spec strings: the stable relabelling's reference search and the
    same at ``DEEP_FACTOR`` times its samples."""
    ref = json.loads((STABLE / "reference.json").read_text(encoding="utf-8"))
    steady = ref["reference"]
    deep = re.sub(r"samples=(\d+)", lambda m: f"samples={int(m[1]) * DEEP_FACTOR}", steady)
    return steady, deep


def grade_position(state: Any, seed: int) -> dict[str, Any]:
    """The steady search on one position: ``best`` (its highest EV), ``moves`` (EV, loss to the
    best) and the exact network priors."""
    import mine_mistakes as M

    steady, _ = _specs()
    legal = state.legal_actions()
    if len(legal) == 1:
        return {"forced": True, "legal_count": 1}
    b = M.searcher(steady).score_all(state, seed=seed)
    moves = M.moves_of(b, legal[0], None)
    best = moves[0]["action"]
    return {
        "forced": False,
        "legal_count": len(legal),
        "best": best,
        "moves": moves,
        "flat": M.is_flat(moves),
        "priors": {o["action"]: o["prior"] for o in b["options"]},
    }


def deep_bests(state: Any, seed: int) -> list[int]:
    """The best move of the steady search at ``DEEP_FACTOR`` times its samples, on two new seeds."""
    import mine_mistakes as M

    _, deep = _specs()
    legal = state.legal_actions()
    return [
        M.moves_of(M.searcher(deep).score_all(state, seed=seed + off), legal[0], None)[0]["action"]
        for off in SEED_OFFSETS
    ]


def build_row(
    state: Any,
    wall: list[int],
    seed: int,
    hist: list[tuple[int, int]],
    g: dict[str, Any],
    lines: dict[str, float],
    meta: dict[str, Any],
    deep: bool,
    clear_line: float,
) -> dict[str, Any]:
    """One puzzle row from a graded position. ``clear`` says the second best loses at least
    ``clear_line`` with a 95 % range above 0 (the inaccuracy line for a bot mistake; the pool's own
    bar, the ``good`` line of 1 point, for an old pool puzzle). Without ``clear`` (or, for a
    candidate, without ``agree``) the row stops there; otherwise it carries the theme, the answers
    and the rungs' good-or-better probabilities the build step needs."""
    from mahjong.teach import themes

    t0 = time.perf_counter()
    seat = state.current_player()
    pick, moves = g["best"], g["moves"]
    sb = second_best(moves, pick)
    row: dict[str, Any] = {
        **meta,
        "seat": seat,
        "best": pick,
        "clear": is_clear(moves, pick, clear_line),
    }
    if deep:
        row["deep_bests"] = deep_bests(state, meta["seed_base"])
        row["agree"] = all(b == pick for b in row["deep_bests"])
    if not row["clear"] or (deep and not row["agree"]) or sb is None:
        return row
    position = app_position(wall, seed, hist, seat)
    hint, legal, phase = app_hint(position, seat)
    by_code = {m["action"]["code"]: m for m in hint["moves"]}
    stub = lambda c: {"action": legal[c], "reasons": []}  # noqa: E731
    a = by_code.get(pick, stub(pick))
    b = by_code.get(sb[0]["action"], stub(sb[0]["action"]))
    row["theme"] = themes.theme_of(hint, phase, a, b, seat)
    row["phase"] = phase
    row["position"] = position
    row["key"] = position_key(state.observation(seat))
    row["moves"] = [
        {
            **m,
            "app_action": legal[m["action"]],
            "reasons": by_code.get(m["action"], {}).get("reasons", []),
        }
        for m in moves
    ]
    row["second"] = {"action": sb[0]["action"], "loss": sb[1], "loss_se": sb[2], "exact": sb[3]}
    good = good_set(moves, pick, lines["good"])
    row["good_probs"] = rung_good_probs(state, good, meta["seed_base"])
    row["seconds"] = round(time.perf_counter() - t0, 2)
    return row


# -- stage: cands ----------------------------------------------------------------------------------


def cands(a: argparse.Namespace) -> None:
    import mine_mistakes as M

    lines = lines_of(a.lines)
    OUT.mkdir(parents=True, exist_ok=True)
    hands = {h["game"]: h for h in read(HANDS)}
    seen: set[str] = set()
    rng = random.Random(44)
    out, counts = [], {}
    for band in M.ladder_bands():
        found = []
        for r in read(STABLE / f"decisions-{band}.jsonl"):
            if not candidate(r, lines["good"]):
                continue
            h = hands[r["game"]]
            state, _ = replay(h["seed"], h["actions"], r["turn"])
            if sorted(state.hand(r["seat"])) != r["position"]["hand"]:
                raise SystemExit(f"{r['game']} turn {r['turn']}: the replay does not match")
            key = position_key(state.observation(r["seat"]))
            if key in seen:
                continue
            seen.add(key)
            found.append(
                {
                    "id": f"mahjong-{band}-{r['deal_id']}-{r['turn']:03d}",
                    "band": band,
                    "game": r["game"],
                    "deal_id": r["deal_id"],
                    "turn": r["turn"],
                    "seat": r["seat"],
                    "played": r["played"],
                    "best": r["stable_best"],
                    "bot_loss": r["stable_loss"],
                    "rung_elo": r["rung_elo"],
                    "wall_left": r["wall_left"],
                    "key": key,
                }
            )
        counts[band] = {"found": len(found)}
        rng.shuffle(found)
        found = found[: a.cap]
        counts[band]["kept"] = len(found)
        out += found
    with (OUT / "cands.jsonl").open("w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    (OUT / "cands-counts.json").write_text(
        json.dumps({"lines": lines, "cap": a.cap, "bands": counts}, indent=1), encoding="utf-8"
    )
    log(f"cands: {len(out)} written; {json.dumps(counts)}")


# -- stage: deep -----------------------------------------------------------------------------------


def _deep_worker(c: dict[str, Any]) -> str:
    from mahjong._core import deal_wall

    lines = lines_of(_ARGS.lines)
    h = _HANDS[c["game"]]
    state, hist = replay(h["seed"], h["actions"], c["turn"])
    seed = c["deal_id"] * 1000 + c["turn"]  # the stable relabel's seed
    g = grade_position(state, seed)
    meta = {
        k: c[k]
        for k in (
            "id",
            "band",
            "game",
            "deal_id",
            "turn",
            "played",
            "bot_loss",
            "rung_elo",
            "wall_left",
        )
    }
    meta.update(origin="bot_mistake", seed_base=seed, bot_move=c["played"])
    if g["forced"] or g["best"] != c["best"]:
        return json.dumps({**meta, "clear": False, "note": "regrade differs"})
    row = build_row(
        state,
        deal_wall(h["seed"]),
        h["seed"],
        hist,
        g,
        lines,
        meta,
        deep=True,
        clear_line=lines["good"],
    )
    return json.dumps(row)


_ARGS: Any = None
_HANDS: dict[str, Any] = {}


def _init(args: argparse.Namespace) -> None:
    global _ARGS, _HANDS
    _ARGS = args
    _HANDS = {h["game"]: h for h in read(HANDS)}


def deep(a: argparse.Namespace) -> None:
    done = {r["id"] for r in read(OUT / "deep.jsonl")}
    todo = [c for c in read(OUT / "cands.jsonl") if c["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    log(f"deep: {len(todo)} candidates ({len(done)} done), {a.workers} workers")
    t0 = time.perf_counter()
    with (OUT / "deep.jsonl").open("a", encoding="utf-8") as f, Pool(a.workers, _init, (a,)) as pl:
        for n, text in enumerate(pl.imap_unordered(_deep_worker, todo, chunksize=2), 1):
            f.write(text + "\n")
            f.flush()
            if n % 25 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)}, {time.perf_counter() - t0:.0f} s")


# -- stage: pool -----------------------------------------------------------------------------------


def _pool_worker(p: dict[str, Any]) -> str:
    from mahjong._core import HkState

    lines = lines_of(_ARGS.lines)
    pos = p["position"]
    wall = [TILE_NAMES.index(t) for t in pos["wall"]]
    out: dict[str, Any] = {
        "id": p["id"],
        "old_skill": p["skill"],
        "old_best": p["answers"][0]["action"]["code"],
    }
    try:
        state = HkState.from_wall(wall)
        hist = []
        for turn in pos["history"]:
            hist.append((state.current_player(), turn["action"]["code"]))
            state.apply(turn["action"]["code"])
        seat = state.current_player()
        legal = set(state.legal_actions())
        if seat != p["seat"] or not {a["action"]["code"] for a in p["answers"]} <= legal:
            raise ValueError("the position no longer asks the same question")
    except Exception as e:  # noqa: BLE001 - any replay failure is a drop with its reason
        return json.dumps({**out, "verdict": "drop", "reason": f"does not restore: {e}"})
    seed = zlib.crc32(p["id"].encode())
    g = grade_position(state, seed)
    if g["forced"]:
        return json.dumps({**out, "verdict": "drop", "reason": "forced"})
    meta = {
        "id": p["id"],
        "band": None,
        "origin": "pool",
        "seed_base": seed,
        "bot_move": None,
        "seed": pos["seed"],
        "game": "mahjong",
        "old_skill": p["skill"],
        "old_best": out["old_best"],
    }
    row = build_row(
        state, wall, pos["seed"], hist, g, lines, meta, deep=False, clear_line=lines["good"]
    )
    if not row["clear"]:
        row["verdict"], row["reason"] = "drop", "best not clear"
    elif row.get("theme") is None:
        row["verdict"], row["reason"] = "drop", "no theme"
    else:
        row["verdict"] = "keep" if row["best"] == out["old_best"] else "reanswer"
    return json.dumps(row)


def pool(a: argparse.Namespace) -> None:
    done = {r["id"] for r in read(OUT / "pool.jsonl")}
    todo = [p for p in json.loads(POOL_IN.read_text(encoding="utf-8")) if p["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    log(f"pool: {len(todo)} puzzles ({len(done)} done), {a.workers} workers")
    t0 = time.perf_counter()
    with (OUT / "pool.jsonl").open("a", encoding="utf-8") as f, Pool(a.workers, _init, (a,)) as pl:
        for n, text in enumerate(pl.imap_unordered(_pool_worker, todo, chunksize=2), 1):
            f.write(text + "\n")
            f.flush()
            if n % 50 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)}, {time.perf_counter() - t0:.0f} s")


# -- stage: rungs ----------------------------------------------------------------------------------


def puzzle_rows() -> list[dict[str, Any]]:
    """The solved rows that become puzzles: the pool's kept ones first, then the agreed candidates."""
    new = [
        r for r in read(OUT / "deep.jsonl") if r.get("clear") and r.get("agree") and r.get("theme")
    ]
    kept = [r for r in read(OUT / "pool.jsonl") if r.get("verdict") in ("keep", "reanswer")]
    return kept + new


def _rungs_worker(r: dict[str, Any]) -> str:
    from mahjong._core import HkState

    pos = r["position"]
    state = HkState.from_wall([TILE_NAMES.index(t) for t in pos["wall"]])
    for turn in pos["history"]:
        state.apply(turn["action"]["code"])
    good = good_set(r["moves"], r["best"], lines_of(_ARGS.lines)["good"])
    have = frozenset(r["good_probs"]) & frozenset(rung_table())
    probs = rung_good_probs(state, good, r["seed_base"], skip=have)
    # Task 44's temperature rungs (wrong network) and old rung names are dropped
    kept = {k: v for k, v in r["good_probs"].items() if k in have}
    return json.dumps({"id": r["id"], "good_probs": {**kept, **probs}})


def rungs(a: argparse.Namespace) -> None:
    """Task 44b: bring every puzzle row's rung probabilities onto :func:`rung_table`: the exact
    ones (random, temperature rungs) recomputed, the sampled rungs the row lacks played. Rows
    solved after Task 44b already have them all and are skipped. Resumable (``rungs.jsonl``)."""
    done = {r["id"] for r in read(OUT / "rungs.jsonl")}
    names = set(rung_table())
    todo = [r for r in puzzle_rows() if r["id"] not in done and not names <= set(r["good_probs"])]
    if a.limit:
        todo = todo[: a.limit]
    log(f"rungs: {len(todo)} rows ({len(done)} done), {a.workers} workers")
    t0 = time.perf_counter()
    with (OUT / "rungs.jsonl").open("a", encoding="utf-8") as f, Pool(a.workers, _init, (a,)) as pl:
        for n, text in enumerate(pl.imap_unordered(_rungs_worker, todo, chunksize=2), 1):
            f.write(text + "\n")
            f.flush()
            if n % 50 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)}, {time.perf_counter() - t0:.0f} s")


# -- stage: build ----------------------------------------------------------------------------------


def validate_drill(d: dict[str, Any]) -> list[str]:
    """Port of hk-games ``validateDrill`` for a mahjong drill, except the rating range (the app's
    900-1500 predates the new rating scale; the import widens it)."""
    tile = re.compile(r"^([1-9][mps]|[ESWN]|Wh|G|R)$")
    err = [f"{k} missing" for k in ("id", "game", "skill", "prompt") if not d.get(k)]
    if not isinstance(d.get("rating"), (int, float)):
        err.append("rating missing")
    if d.get("seat") not in (0, 1, 2, 3):
        err.append("seat must be 0-3")
    if d.get("source") not in ("hand", "solver"):
        err.append("source must be hand or solver")
    pos = d.get("position") or {}
    if (
        pos.get("game") != "mahjong"
        or not isinstance(pos.get("history"), list)
        or not isinstance(pos.get("wall"), list)
    ):
        err.append("position is not a mahjong position")
    answers = d.get("answers")
    if not answers:
        return [*err, "answers missing"]
    claims = {
        "action.pass",
        "action.pung",
        "action.kong",
        "action.win",
        "action.added_kong",
        "action.concealed_kong",
    }
    for i, ans in enumerate(answers):
        act = ans.get("action", {})
        t = act.get("type")
        if t in claims:
            pass
        elif t == "action.chow":
            tl = act.get("tiles")
            if not (isinstance(tl, list) and len(tl) == 3 and all(tile.match(x) for x in tl)):
                err.append(f"answers[{i}]: bad chow tiles")
        elif t == "action.discard":
            if not (isinstance(act.get("tile"), str) and tile.match(act["tile"])):
                err.append(f"answers[{i}]: bad tile")
        else:
            err.append(f"answers[{i}]: a mahjong drill answer must be a discard or a claim")
        if ans.get("grade") not in GRADES:
            err.append(f"answers[{i}]: bad grade")
        if not isinstance(ans.get("reasons"), list):
            err.append(f"answers[{i}]: reasons missing")
    best = next((a for a in answers if a.get("grade") == "best"), None)
    if best is None:
        err.append("no best answer")
    elif not best.get("reasons"):
        err.append("best answer has no reason")
    return err + _points_errors(d, best)


def _points_errors(d: dict[str, Any], best: dict[str, Any] | None) -> list[str]:
    """Task 44d: each answer's ``ev`` and every points figure in its reasons must be the steady
    search's (``options``): a loss is best EV minus its EV, the best's margin is its lead over
    the next option, and each answer carries one such figure."""
    opts = {o["code"]: o["ev"] for o in d.get("options", [])}
    if best is None or best["action"].get("code") not in opts:
        return ["best answer has no option EV"]
    top = opts[best["action"]["code"]]
    others = [ev for c, ev in opts.items() if c != best["action"]["code"]]
    err = []
    for i, ans in enumerate(d["answers"]):
        ev = opts.get(ans["action"].get("code"))
        if ev is None or ans.get("ev") != ev:
            err.append(f"answers[{i}]: ev differs from options")
            continue
        want = top - max(others) if ans is best else max(0.0, top - ev)
        figs = [x["args"]["points"] for x in ans["reasons"] if x["key"] in POINTS_KEYS]
        if len(figs) != 1 or abs(figs[0] - want) > 0.006:
            err.append(f"answers[{i}]: points {figs} differ from options ({want:.2f})")
    return err


def drill_of(r: dict[str, Any], rating: float, lines: dict[str, float]) -> dict[str, Any]:
    """One graded row as a drill (``validate_drill`` shape plus ``band``, ``elo``, ``origin``,
    ``bot_move``, every option's EV and the rungs' good-or-better probabilities)."""
    import mine_mistakes as M
    from mahjong.teach import themes

    ev = {m["action"]: m for m in r["moves"]}
    pick = ev[r["best"]]
    second = r["second"]
    answers = []
    for m in r["moves"]:
        loss = max(0.0, pick["ev"] - m["ev"])
        # the app hint's points sentence comes from its own quicker search: drop it and say the
        # steady search's numbers instead (Task 44d), so every figure matches ``options``
        reasons = [x for x in m["reasons"] if x["key"] not in POINTS_KEYS]
        if m["action"] == r["best"]:
            key, points, se = "reason.score_margin", second["loss"], second["loss_se"]
        else:
            _, se, _ = M.stable_loss(r["moves"], r["best"], m["action"])
            points = loss
            key = "reason.close_call" if loss <= 1.96 * se else "reason.score_loss"
        reasons.append({"key": key, "args": {"points": round(points, 2), "se": round(se, 2)}})
        answers.append(
            {
                "action": m["app_action"],
                "grade": grade_word(loss, lines),
                "ev": m["ev"],
                "reasons": reasons,
            }
        )
    # the pick first, then by the stable EV
    order = {
        m["app_action"]["code"]: i
        for i, m in enumerate(
            sorted(r["moves"], key=lambda m: (m["action"] != r["best"], -m["ev"]))
        )
    }
    answers.sort(key=lambda x: order[x["action"]["code"]])
    return {
        "id": r["id"],
        "game": "mahjong",
        "skill": r["theme"],
        "prompt": themes.PROMPTS[r["theme"]],
        "position": r["position"],
        "seat": r["seat"],
        "rating": int(round(rating)),
        "elo": rating,
        "band": r["band"],
        "origin": r["origin"],
        "bot_move": ev[r["bot_move"]]["app_action"] if r.get("bot_move") is not None else None,
        "answers": answers,
        "brilliant_answers": [],
        "options": [{"code": m["action"], "ev": m["ev"], "se": m["se"]} for m in r["moves"]],
        "good_probs": {k: round(v, 4) for k, v in r["good_probs"].items()},
        "source": "solver",
        "solver": {
            "reference": "k3-n64-fast-d4 pick and EVs",
            "deep_seeds": 2 if r["origin"] == "bot_mistake" else 0,
            "gap": round(r["second"]["loss"], 2),
            "se": round(r["second"]["loss_se"], 2),
        },
    }


def build(a: argparse.Namespace) -> None:
    from mahjong.teach.grading import puzzle_elo as PE

    lines = lines_of(a.lines)
    ratings = {k: v["rating"] for k, v in rung_table().items()}
    deep_rows = read(OUT / "deep.jsonl")
    pool_rows = read(OUT / "pool.jsonl")
    new = [r for r in deep_rows if r.get("clear") and r.get("agree") and r.get("theme")]
    kept = [r for r in pool_rows if r.get("verdict") in ("keep", "reanswer")]
    topped = {r["id"]: r["good_probs"] for r in read(OUT / "rungs.jsonl")}
    seen: set[str] = set()
    out, side = [], []
    no_wrong = knee_drops = 0
    for r in kept + new:  # the pool first, as big2
        if r["key"] in seen:
            continue
        seen.add(r["key"])
        gp = topped.get(r["id"], r["good_probs"])
        if missing := set(ratings) - set(gp):
            raise SystemExit(f"{r['id']} lacks rungs {sorted(missing)}: run the rungs stage")
        gp = {k: v for k, v in gp.items() if k in ratings}
        if gp["random"] >= 1.0:  # every legal move is good: no wrong answer to rate (Task 44b)
            no_wrong += 1
            continue
        if knee_below_random(gp):
            knee_drops += 1
            continue
        d = drill_of({**r, "good_probs": gp}, PE.crossing_rating(gp, ratings, gp["random"]), lines)
        if e := validate_drill(d):
            raise SystemExit(f"invalid drill {d['id']}: {e}")
        (out if ships(r, lines["inaccuracy"]) else side).append(d)
    out.sort(key=lambda d: (d["rating"], d["id"]))
    path = DATA / a.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    # the bot mistakes between the good and inaccuracy lines: solved, not shipped
    (OUT / "side-good-to-inaccuracy.json").write_text(
        json.dumps(side, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    # the mining bands: Task 42's rungs on the old scale
    bands = [
        r["name"]
        for r in json.loads(LADDER.read_text(encoding="utf-8"))["rungs"]
        if r["name"] != "random"
    ]
    lo, hi = min(ratings.values()), max(ratings.values())
    elos = [d["elo"] for d in out]
    band_n = Counter(d["band"] for d in out if d["band"])
    theme_n = Counter(d["skill"] for d in out)
    from mahjong.teach import themes

    verdicts = Counter(r.get("verdict") for r in pool_rows)
    drops = Counter(
        r.get("reason", "").split(":")[0] for r in pool_rows if r.get("verdict") == "drop"
    )
    counts = {
        "total": len(out),
        "file_bytes": path.stat().st_size,
        "lines": lines,
        "rating_rule": "crossing (1 + chance) / 2 on the top scale (Task 44b)",
        "rungs": ratings,
        "on_floor": sum(e <= lo for e in elos),
        "on_ceiling": sum(e >= hi for e in elos),
        "per_500": dict(sorted(Counter(int((e - lo) // 500 * 500 + lo) for e in elos).items())),
        "two_legal_moves": sum(len(d["options"]) == 2 for d in out),
        "origin": dict(Counter(d["origin"] for d in out)),
        "bands": {b: band_n.get(b, 0) for b in bands},
        "bands_short_of_150": {b: 150 - band_n.get(b, 0) for b in bands if band_n.get(b, 0) < 150},
        "themes": {t: theme_n.get(t, 0) for t in themes.THEMES},
        "themes_short_of_30": {
            t: 30 - theme_n.get(t, 0) for t in themes.THEMES if theme_n.get(t, 0) < 30
        },
        "candidates": len(deep_rows),
        "candidates_agree": sum(bool(r.get("agree")) for r in deep_rows),
        "candidates_kept": len(new),
        "candidates_shipped": sum(d["origin"] == "bot_mistake" for d in out),
        "pool": dict(verdicts),
        "pool_drop_reasons": dict(drops),
        "pool_same_theme": sum(r.get("theme") == r.get("old_skill") for r in kept),
        "pool_kept": len(kept),
        "dropped_no_wrong_answer": no_wrong,
        "dropped_knee_below_random": knee_drops,
        "side_file_good_to_inaccuracy": len(side),
        "side_bands": dict(Counter(d["band"] for d in side)),
        "deduped": len(kept) + len(new) - len(out) - len(side) - no_wrong - knee_drops,
        "rating_min_max": [min(d["elo"] for d in out), max(d["elo"] for d in out)] if out else None,
    }
    (OUT / "counts.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(json.dumps(counts, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["cands", "deep", "pool", "rungs", "build"])
    ap.add_argument("--out", default="drills/mahjong-puzzles-v2.json")
    ap.add_argument("--cap", type=int, default=450)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lines", choices=["proposal", "today"], default="proposal")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HKQ_THREADS", "8")))
    a = ap.parse_args()
    {"cands": cands, "deep": deep, "pool": pool, "rungs": rungs, "build": build}[a.stage](a)


if __name__ == "__main__":
    main()
