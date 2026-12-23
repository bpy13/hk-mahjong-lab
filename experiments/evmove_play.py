"""A match test of the per-move EV reading (study `docs/study-results/2026-12-23-move-ev.md`).

The owner asked (21 Dec) whether a model that states every move's EV could decide by
itself, in place of the model that only names the move. This plays the question out, with
no answer key: every deal is played once for each way of deciding at one tested seat, and
the tested seat's final points are compared.

    ev        the legal move with the highest figure of the per-move EV model
    first     the benchmark network's first choice
    sample    the benchmark network sampled at temperature 1, the practice hands' player
    ev>M      the first choice, unless the EV model puts another move M points or more above
    ev>E/M/L  the same with one margin for each stage of a hand (early, middle, late);
              `inf` is a stage in which the first choice always plays (`ev>0/2/inf`)
    search    the lab's search on top of the network (`--search <netsearch spec>`, the
              agent of `crates/search/src/netsearch.rs`; the app's expert is one setting).
              Its network file must be the benchmark network's export (`drawluck.NET`)
              byte for byte and it may have no time limit (`ms=`): see `search_files`

The three other seats play the benchmark network: sampled at temperature 1 as in the
practice hands (`--others sample`, the play the EV model was taught on) or its first choice
(`--others first`). Two more kinds of other seats ask whether a result leans on those
players: an EV rule in every other seat (`--others 'ev>2'`: the table when all four use the
rule) and a rule-based bot of the lab, which the EV model never met (`--others bot:value`;
the bots of `crates/search/src/bots.rs` see their own seat only). Every seat declares a
legal win and plays a single legal move, as the practice hands do. The tested seat is the
deal's number modulo four.

The games of one deal share the wall and every random number (one uniform number a seat,
phase, wall count and number of melds, and a new one each time those four repeat in a
game), so they run as one game until the tested seat's choices part them, and the
difference between two ways of deciding is steadier than either result.

    python evmove_play.py --out <dir> --model <ev-a-e3.pt> --hands 20000 --device cuda

Run from a frozen package as `evmove_gen.py`. Deals are played in rounds of `--round`;
`rounds-<tag>/round-<k>.npz` holds a round's results and a round already written is
skipped, so the same command goes on after a stop; rounds played with other ways, other
players, another model file or other search files are refused. `match-<tag>.json` holds,
for every way of deciding, the tested seat's mean points, how often it won, gave another
seat its winning tile or saw nobody win, and how often its move was not the network's
first choice; and for every two ways the mean difference of the points on the same deals
with its standard error and 95 % range.

`--practice <generator folder>` is a self-check in place of a match: hands of that folder's
first chunk are played again with `sample` in every seat and must end as the stored hands
did (the tested seat's points and the number of moves). A hand in which a seat decides
twice at one phase, wall count and number of melds may end otherwise: the generator used
one number for both decisions and this program draws a new one; the check counts the
numbers drawn for such repeats.

Seats read their own input row only (`evmove._net_rows`), the EV model is blind to the
drawn-tile marks, and no hidden tile is read. Deal seeds inside the practice hands' range
are refused, so no deal of the match was fitted.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: Action codes of a win, as `mahjong_hk::Action::code` (self-drawn, on a discard).
WINS = (34, 104)
PHASES = {"turn": 0, "claim": 1, "rob": 2, "flower": 3}
#: Discards made from which the middle and the late stage start (as the answer-key study).
STAGES = (24, 48)
STAGE_NAMES = ("early", "middle", "late")
CODES = 134
#: The key of the play's random stream, as `evmove_gen.PLAY`.
PLAY = 1
#: Seeds the practice hands may hold (`evmove_gen.py --seed0`, two million hands at most).
PRACTICE = range(40_000_000, 42_000_000)
Rows = Callable[[list[Any]], np.ndarray]
Figures = Callable[[np.ndarray], np.ndarray]
#: The search's moves for a list of states and one random seed for each.
Searches = Callable[[list[Any], list[int]], list[int]]
Rec = dict[str, Any]


def _sibling(name: str) -> Any:
    """Another script of this folder (the folder is no package)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


# ----- random numbers and picks ----------------------------------------------------------


def mix(z: np.ndarray) -> np.ndarray:
    """SplitMix64's finaliser on a uint64 array (as `evmove_gen.mix`)."""
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def unit(keys: np.ndarray, repeat: np.ndarray) -> np.ndarray:
    """One uniform number in [0, 1) a row of `keys`. Where `repeat` is 0 it is
    `evmove_gen.unit` of the row's keys; a repeat of the same keys in a game gets a number
    of its own."""
    z = np.zeros(len(keys), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in keys.T:
            z = mix(z ^ k.astype(np.uint64))
        again = repeat > 0
        z[again] = mix(z[again] ^ repeat[again].astype(np.uint64))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0**-53


def search_seed(seed: int, moves: int) -> int:
    """The search's random seed at the `moves`-th move of the deal `seed`."""
    with np.errstate(over="ignore"):
        z = mix(mix(np.array([seed], dtype=np.uint64)) ^ np.uint64(moves))
    return int(z[0] >> np.uint64(1))


def masked(values: np.ndarray, legal: list[list[int]]) -> np.ndarray:
    """`values` (a row a decision, a column an action code) with minus infinity at every
    move that is not legal."""
    out = np.full(values.shape, -np.inf, dtype=np.float64)
    r = np.repeat(np.arange(len(legal)), [len(a) for a in legal])
    c = np.concatenate([np.asarray(a, dtype=np.int64) for a in legal])
    out[r, c] = values[r, c]
    return out


def sampled(logits: np.ndarray, u: np.ndarray) -> np.ndarray:
    """A draw from the softmax of each row of masked `logits`: the move whose stretch of
    the cumulative chances (in the order of the action codes) holds the row's number `u`."""
    p = np.exp(logits - logits.max(1, keepdims=True))
    cum = np.cumsum(p, axis=1)
    at = u * cum[:, -1]
    pick = np.minimum((cum <= at[:, None]).sum(1), logits.shape[1] - 1)
    rows = np.arange(len(pick))
    # A number at the very top of the last stretch can land past it: the first choice then.
    off = ~np.isfinite(logits[rows, pick])
    pick[off] = logits.argmax(1)[off]
    return pick


# ----- ways of deciding ------------------------------------------------------------------


@dataclass(frozen=True)
class Way:
    """One way of deciding at the tested seat."""

    name: str
    kind: str
    #: For an `ev` way: the lead the EV model's move needs over the first choice in the
    #: early, the middle and the late stage; infinite where the first choice always plays.
    margins: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def reads_ev(self) -> bool:
        return self.kind == "ev"


def ways_of(text: str) -> list[Way]:
    """`ev,first,sample,ev>3,ev>0/2/inf` as ways of deciding."""
    ways = []
    for name in (part.strip() for part in text.split(",")):
        if name in ("first", "sample", "search"):
            ways.append(Way(name, name))
        elif name == "ev":
            ways.append(Way(name, "ev"))
        elif name.startswith("ev>"):
            try:
                margins = [float(part) for part in name[3:].split("/")]
            except ValueError:
                raise SystemExit(f"unknown way of deciding: {name!r}") from None
            if len(margins) == 1:
                margins = margins * 3
            if len(margins) != 3 or not all(m >= 0 for m in margins):
                raise SystemExit(f"unknown way of deciding: {name!r}")
            ways.append(Way(name, "ev", (margins[0], margins[1], margins[2])))
        else:
            raise SystemExit(f"unknown way of deciding: {name!r}")
    if len({w.name for w in ways}) != len(ways) or not ways:
        raise SystemExit("--ways needs one or more different ways")
    return ways


def others_of(text: str) -> Way:
    """The other seats' way of deciding: `sample` or `first` (the benchmark network), an EV
    rule (`ev`, `ev>M`, `ev>E/M/L`: the EV model read as the tested seat reads it) or
    `bot:<name>`, a rule-based bot of the lab by its name (`bot:value`). A spec with
    options is refused: a search or a network asked this way would read its files again at
    every decision."""
    name = text[4:]
    if text.startswith("bot:") and name and name.replace("-", "").isalnum():
        return Way(text, "bot")
    try:
        (way,) = ways_of(text)
    except (SystemExit, ValueError):
        raise ValueError(f"others: {text!r}") from None
    if way.kind == "search":
        raise ValueError(f"others: {text!r}")
    return way


def ev_pick(figures: np.ndarray, first: np.ndarray, margin: float) -> np.ndarray:
    """The move with the highest masked figure where it stands `margin` or more above the
    first choice's figure; the first choice elsewhere."""
    top = figures.argmax(1)
    rows = np.arange(len(top))
    lead = figures[rows, top] - figures[rows, first]
    return np.where(lead >= margin, top, first)


# ----- play ------------------------------------------------------------------------------


class Game:
    """One deal being played with one way of deciding at the tested seat."""

    __slots__ = ("deal", "way", "seed", "seat", "state", "melds", "disc", "used", "moves")

    def __init__(self, deal: int, way: int, seed: int, seat: int, state: Any) -> None:
        self.deal = deal
        self.way = way
        self.seed = seed
        self.seat = seat
        self.state = state
        self.melds = 0
        self.disc = 0
        #: Times each (seat, phase, wall count, melds) has asked for a random number.
        self.used: dict[tuple[int, int, int, int], int] = {}
        self.moves = 0


def is_meld(code: int) -> bool:
    """A kong declared or a discard claimed: the moves that add a meld."""
    return 35 <= code <= 102 or 105 <= code <= 133


def stage_of(discards: int) -> int:
    return 0 if discards < STAGES[0] else 1 if discards < STAGES[1] else 2


def play(
    deals: list[tuple[int, int]],
    ways: list[Way],
    new_state: Callable[[int], Any],
    rows_of: Rows,
    logits_of: Figures,
    figures_of: Figures | None,
    others: str = "sample",
    batch: int = 4096,
    search_of: Searches | None = None,
    bot_of: Searches | None = None,
) -> dict[str, np.ndarray]:
    """Every deal of `deals` (seed, tested seat) played to the end once for each way.

    `rows_of` gives the input rows of the players to act of a list of states, `logits_of`
    the network's move logits and `figures_of` the EV model's points, both for input rows
    and every action code; `search_of` gives the search's moves for a list of states (the
    way `search`) and `bot_of` a bot's moves (other seats of `others` `bot:<name>`); `others`
    is the other seats' way of deciding (`others_of`). Returns arrays with a row a deal and
    a column a way: `points`
    (the tested seat's), `won`, `dealt` (it gave another seat its winning tile),
    `drawn` (nobody won), `moves`; with a third axis by stage `asked` (the tested seat's
    decisions with more than one legal move), `differ` (those where it did not play the
    network's first choice) and `lead` (the summed EV figure of its move above the first
    choice's, for the ways that read the EV model); and for a deal `seed`, `seat`, and for
    a way `draws` (random numbers drawn) and `repeats` (those drawn for keys met before in
    the game)."""
    other = others_of(others)
    if figures_of is None and (other.reads_ev or any(w.reads_ev for w in ways)):
        raise ValueError("a way reads the EV model and none is given")
    if search_of is None and any(w.kind == "search" for w in ways):
        raise ValueError("a way asks the search and none is given")
    if bot_of is None and other.kind == "bot":
        raise ValueError("the other seats ask a bot and none is given")
    n, k = len(deals), len(ways)
    out: dict[str, np.ndarray] = {
        "seed": np.array([d[0] for d in deals], dtype=np.int64),
        "seat": np.array([d[1] for d in deals], dtype=np.int8),
        "points": np.zeros((n, k), dtype=np.int32),
        "won": np.zeros((n, k), dtype=bool),
        "dealt": np.zeros((n, k), dtype=bool),
        "drawn": np.zeros((n, k), dtype=bool),
        "moves": np.zeros((n, k), dtype=np.int32),
        "asked": np.zeros((n, k, 3), dtype=np.int32),
        "differ": np.zeros((n, k, 3), dtype=np.int32),
        "lead": np.zeros((n, k, 3), dtype=np.float64),
        "draws": np.zeros(k, dtype=np.int64),
        "repeats": np.zeros(k, dtype=np.int64),
    }
    live = [
        Game(d, w, seed, seat, new_state(seed))
        for d, (seed, seat) in enumerate(deals)
        for w in range(k)
    ]
    while live:
        legal = [g.state.legal_actions() for g in live]
        seats = [g.state.current_player() for g in live]
        phases = [PHASES[g.state.phase()] for g in live]
        moves: list[int] = [0] * len(live)
        ask: list[int] = []
        for i, a in enumerate(legal):
            win = next((w for w in a if w in WINS), None)
            if win is not None:
                moves[i] = win
            elif len(a) == 1:
                moves[i] = a[0]
            else:
                ask.append(i)
        for lo in range(0, len(ask), batch):
            part = ask[lo : lo + batch]
            games = [live[i] for i in part]
            part_legal = [legal[i] for i in part]
            x = rows_of([g.state for g in games])
            logits = masked(np.asarray(logits_of(x), dtype=np.float64), part_legal)
            first = logits.argmax(1)
            mine = np.array([seats[i] == g.seat for i, g in zip(part, games, strict=True)])
            # Who decides: the game's way at the tested seat, the others' way elsewhere.
            deciding = [ways[g.way] if own else other for own, g in zip(mine, games, strict=True)]
            # A random number where the network is sampled.
            draws = np.array([w.kind == "sample" for w in deciding])
            pick = first.copy()
            if draws.any():
                at = np.flatnonzero(draws)
                keys = np.zeros((len(at), 6), dtype=np.uint64)
                repeat = np.zeros(len(at), dtype=np.int64)
                for j, t in enumerate(at):
                    g, i = games[t], part[t]
                    key = (seats[i], phases[i], len(g.state.wall()), g.melds)
                    seen = g.used.get(key, 0)
                    g.used[key] = seen + 1
                    repeat[j] = seen
                    keys[j] = (g.seed, PLAY, *key)
                    out["draws"][g.way] += 1
                    out["repeats"][g.way] += seen > 0
                pick[at] = sampled(logits[at], unit(keys, repeat))
            # The margin of each decider at the game's stage; the EV model is read at the
            # decisions of an EV way where that margin can be met.
            need = np.array(
                [w.margins[stage_of(g.disc)] for w, g in zip(deciding, games, strict=True)]
            )
            reads = np.array(
                [w.reads_ev and np.isfinite(m) for w, m in zip(deciding, need, strict=True)]
            )
            if reads.any():
                assert figures_of is not None
                at = np.flatnonzero(reads)
                q = masked(
                    np.asarray(figures_of(x[at]), dtype=np.float64), [part_legal[t] for t in at]
                )
                for margin in set(need[at].tolist()):
                    sel = need[at] == margin
                    chosen = ev_pick(q[sel], first[at[sel]], margin)
                    pick[at[sel]] = chosen
                    rows = np.flatnonzero(sel)
                    lead = q[rows, chosen] - q[rows, first[at[sel]]]
                    for t, gain in zip(at[sel], lead, strict=True):
                        # The lead is counted at the tested seat, as `asked` and `differ`.
                        if mine[t]:
                            g = games[t]
                            out["lead"][g.deal, g.way, stage_of(g.disc)] += gain
            # The search at the tested seat and the bot in the other seats: each with a
            # seed that follows from the deal and the number of moves made, so the games of
            # a deal still run alike until the tested seat parts them.
            for kind, ask_of in (("search", search_of), ("bot", bot_of)):
                asks = [t for t, w in enumerate(deciding) if w.kind == kind]
                if not asks:
                    continue
                assert ask_of is not None
                found = ask_of(
                    [games[t].state for t in asks],
                    [search_seed(games[t].seed, games[t].moves) for t in asks],
                )
                for t, move in zip(asks, found, strict=True):
                    if move not in part_legal[t]:
                        raise ValueError(f"the {kind} played {move}, which is not legal")
                    pick[t] = move
            for t, (i, g) in enumerate(zip(part, games, strict=True)):
                moves[i] = int(pick[t])
                if mine[t]:
                    s = stage_of(g.disc)
                    out["asked"][g.deal, g.way, s] += 1
                    out["differ"][g.deal, g.way, s] += pick[t] != first[t]
        keep = []
        for g, phase, move in zip(live, phases, moves, strict=True):
            g.state.apply(move)
            g.moves += 1
            g.melds += is_meld(move)
            g.disc += phase == 0 and move < 34
            if g.state.is_terminal():
                result = g.state.result()
                assert result is not None
                at = (g.deal, g.way)
                out["points"][at] = int(result["deltas"][g.seat])
                out["won"][at] = any(w["seat"] == g.seat for w in result["wins"])
                out["dealt"][at] = any(
                    not w["self_drawn"] and w["from"] == g.seat and w["seat"] != g.seat
                    for w in result["wins"]
                )
                out["drawn"][at] = not result["wins"]
                out["moves"][at] = g.moves
            else:
                keep.append(g)
        live = keep
    return out


# ----- the summary -----------------------------------------------------------------------


def mean_se(x: np.ndarray) -> tuple[float, float]:
    """A mean and its standard error."""
    n = len(x)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0


def summary(rounds: list[dict[str, np.ndarray]], ways: list[Way]) -> Rec:
    """The match's figures from its rounds' arrays."""
    cat = {key: np.concatenate([r[key] for r in rounds]) for key in rounds[0] if key != "draws"}
    cat.pop("repeats", None)
    draws = sum(r["draws"] for r in rounds)
    repeats = sum(r["repeats"] for r in rounds)
    points = cat["points"].astype(np.float64)
    rec: Rec = {"deals": int(len(points)), "ways": {}, "pairs": {}}
    for k, way in enumerate(ways):
        mean, se = mean_se(points[:, k])
        asked = cat["asked"][:, k].sum(0)
        differ = cat["differ"][:, k].sum(0)
        lead = cat["lead"][:, k].sum(0)
        stages: Rec = {}
        for s, name in enumerate(STAGE_NAMES):
            stages[name] = {
                "decisions": int(asked[s]),
                "not_first": round(float(differ[s] / asked[s]), 4) if asked[s] else None,
                "lead": round(float(lead[s] / differ[s]), 2)
                if way.reads_ev and differ[s]
                else None,
            }
        rec["ways"][way.name] = {
            "points": round(mean, 3),
            "se": round(se, 3),
            "won": round(float(cat["won"][:, k].mean()), 4),
            "dealt_in": round(float(cat["dealt"][:, k].mean()), 4),
            "nobody_won": round(float(cat["drawn"][:, k].mean()), 4),
            "decisions_a_hand": round(float(asked.sum() / len(points)), 2),
            "not_first": round(float(differ.sum() / asked.sum()), 4) if asked.sum() else None,
            "stages": stages,
            "draws": int(draws[k]),
            "repeat_draws": int(repeats[k]),
        }
    for a in range(len(ways)):
        for b in range(a + 1, len(ways)):
            d = points[:, a] - points[:, b]
            mean, se = mean_se(d)
            rec["pairs"][f"{ways[a].name} - {ways[b].name}"] = {
                "points": round(mean, 3),
                "se": round(se, 3),
                "low": round(mean - 1.96 * se, 3),
                "high": round(mean + 1.96 * se, 3),
                "spread": round(float(d.std(ddof=1)), 2) if len(d) > 1 else 0.0,
                "same_result": round(float((d == 0).mean()), 4),
            }
    return rec


def table(rec: Rec) -> str:
    """The summary as text."""
    lines = [f"{rec['deals']} deals, the tested seat's points a hand"]
    for name, w in rec["ways"].items():
        lines.append(
            f"  {name:<8} {w['points']:+8.3f} (se {w['se']:.3f})  won {100 * w['won']:.1f} %"
            f"  dealt in {100 * w['dealt_in']:.1f} %  nobody won {100 * w['nobody_won']:.1f} %"
            f"  not the first choice {100 * (w['not_first'] or 0):.1f} % of"
            f" {w['decisions_a_hand']} decisions a hand"
        )
    for name, p in rec["pairs"].items():
        lines.append(
            f"  {name:<18} {p['points']:+8.3f} ({p['low']:+.3f} to {p['high']:+.3f}),"
            f" spread {p['spread']}, same result on {100 * p['same_result']:.1f} % of deals"
        )
    return "\n".join(lines)


# ----- rounds on disk --------------------------------------------------------------------


def file_hash(path: Path) -> str:
    """The SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def search_files(spec: str, net: Path) -> dict[str, str | None]:
    """The SHA-256 of the files a netsearch spec names (`path=` its network, `belief=` its
    hand reading), once the search may stand beside the other ways of a match: its network
    must be the benchmark network's export `net` byte for byte (a search on another network
    measures the two networks' difference as well), and it may carry no time limit (`ms=`
    lets the PC's load decide how far a search gets)."""
    options: dict[str, str] = {}
    for part in spec.partition(":")[2].split(","):
        key, eq, value = part.partition("=")
        if eq:
            options[key] = value
    if "ms" in options:
        raise SystemExit("a search with a time limit (ms=) follows the PC's load: leave it out")
    if "path" not in options:
        raise SystemExit("the search's spec names no network (path=)")
    found = file_hash(Path(options["path"]))
    if found != file_hash(net):
        raise SystemExit(
            f"the search's network {options['path']} is not the benchmark network's export {net}"
        )
    belief = options.get("belief")
    return {"path": found, "belief": file_hash(Path(belief)) if belief else None}


def play_rounds(
    folder: Path,
    meta: Rec,
    deals: list[tuple[int, int]],
    size: int,
    one_round: Callable[[list[tuple[int, int]]], dict[str, np.ndarray]],
    names: list[str],
) -> list[dict[str, np.ndarray]]:
    """`deals` played in rounds of `size` by `one_round`, each round kept in `folder` as
    `round-<k>.npz`. A round that is there with exactly its deals is read, not played again.
    `meta` names the match (ways, players, model): a folder that holds the rounds of another
    match is refused."""
    folder.mkdir(parents=True, exist_ok=True)
    note = folder / "meta.json"
    if note.exists() and json.loads(note.read_text(encoding="utf-8")) != meta:
        raise SystemExit(f"{folder} holds the rounds of another match: use a new --tag")
    note.write_text(json.dumps(meta), encoding="utf-8")
    rounds: list[dict[str, np.ndarray]] = []
    t0 = time.perf_counter()
    for r, lo in enumerate(range(0, len(deals), size)):
        part = deals[lo : lo + size]
        path = folder / f"round-{r:04d}.npz"
        if path.exists():
            with np.load(path) as z:
                got = {key: z[key] for key in z.files}
            # A round of other deals (the match was made longer since) is played again.
            if np.array_equal(got["seed"], [d[0] for d in part]) and np.array_equal(
                got["seat"], [d[1] for d in part]
            ):
                rounds.append(got)
                continue
        t1 = time.perf_counter()
        got = one_round(part)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **got)  # type: ignore[arg-type]
        tmp.replace(path)
        rounds.append(got)
        means = " ".join(
            f"{name} {got['points'][:, k].mean():+.2f}" for k, name in enumerate(names)
        )
        print(
            f"{time.strftime('%H:%M:%S')} round {r}: {len(part)} deals in "
            f"{time.perf_counter() - t1:.0f} s ({means}); "
            f"{sum(len(x['seed']) for x in rounds)} deals, {time.perf_counter() - t0:.0f} s",
            flush=True,
        )
    return rounds


# ----- the networks ----------------------------------------------------------------------


def players(model_path: Path | None, device_name: str) -> tuple[Rows, Figures, Figures | None]:
    """`rows_of`, `logits_of` and `figures_of` of the benchmark network and the EV model."""
    import torch
    from mahjong import drawluck
    from mahjong.rl.cnn import SuitCNN

    ev = _sibling("evmove")
    device = torch.device(device_name)
    # Full float32 on the graphics card (no TF32), as the Rust export computes.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net = SuitCNN.load(Path(drawluck.CKPT)).to(device).eval()
    model = ev.EvNet.load(model_path).to(device) if model_path is not None else None

    def logits_of(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            y = net(torch.from_numpy(x.copy()).to(device))[0]
        return y.double().cpu().numpy()

    def figures_of(x: np.ndarray) -> np.ndarray:
        assert model is not None
        with torch.no_grad():
            y = model(torch.from_numpy(x.copy()).to(device))
        return y.double().cpu().numpy()

    return ev._net_rows, logits_of, (figures_of if model is not None else None)


def searcher(spec: str, threads: int) -> Searches:
    """`search_of` for the lab's search built from the agent spec `spec`
    (`mahjong._core.NetSearcher`), `threads` searches at a time. A search runs outside the
    interpreter's lock on its own copy of the state, and its result follows from the state
    and the seed alone."""
    from concurrent.futures import ThreadPoolExecutor

    from mahjong._core import NetSearcher

    search = NetSearcher(spec)
    pool = ThreadPoolExecutor(max_workers=max(1, threads))

    def one(pair: tuple[Any, int]) -> int:
        return int(search.analyse(pair[0], seed=pair[1])["choice"])

    def search_of(states: list[Any], seeds: list[int]) -> list[int]:
        return list(pool.map(one, zip(states, seeds, strict=True)))

    return search_of


def bot(name: str, threads: int) -> Searches:
    """`bot_of` for the lab's rule-based bot `name` (`mahjong._core.agent_action`, which
    works on its own copy of the state outside the interpreter's lock), `threads` lists of
    decisions at a time. A bot sees its own seat only (`crates/search/src/bots.rs`)."""
    from concurrent.futures import ThreadPoolExecutor

    from mahjong._core import agent_action

    lanes = max(1, threads)
    pool = ThreadPoolExecutor(max_workers=lanes)

    def some(pairs: list[tuple[Any, int]]) -> list[int]:
        return [int(agent_action(state, name, seed)) for state, seed in pairs]

    def bot_of(states: list[Any], seeds: list[int]) -> list[int]:
        pairs = list(zip(states, seeds, strict=True))
        size = max(1, -(-len(pairs) // lanes))
        parts = [pairs[lo : lo + size] for lo in range(0, len(pairs), size)]
        return [move for part in pool.map(some, parts) for move in part]

    return bot_of


def practice_check(
    data: Path, hands: int, new_state: Callable[[int], Any], rows_of: Rows, logits_of: Figures
) -> Rec:
    """The first `hands` hands of the generator's first chunk played again with `sample` in
    every seat: how many end as the stored hands did."""
    path = sorted((data / "data").glob("chunk-*.npz"))[0]
    with np.load(path) as z:
        seeds = z["seed"][:hands].astype(np.int64)
        deltas = z["deltas"][:hands].astype(np.int64)
        length = np.diff(z["a_ptr"])[:hands]
    deals = [(int(seed), k % 4) for k, seed in enumerate(seeds)]
    got = play(deals, [Way("sample", "sample")], new_state, rows_of, logits_of, None)
    mine = deltas[np.arange(len(deals)), [d[1] for d in deals]]
    same = (got["points"][:, 0] == mine) & (got["moves"][:, 0] == length)
    return {
        "chunk": path.name,
        "hands": int(len(deals)),
        "end_alike": int(same.sum()),
        "draws": int(got["draws"][0]),
        "repeat_draws": int(got["repeats"][0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, help="the EV model's file (ev-<tag>.pt)")
    ap.add_argument("--tag", default="a")
    ap.add_argument("--ways", default="ev,first,sample")
    ap.add_argument(
        "--others", default="sample", help="sample, first, an EV rule (ev>2) or bot:<name>"
    )
    ap.add_argument("--hands", type=int, default=20000, help="deals played")
    ap.add_argument("--seed0", type=int, default=60_000_000)
    ap.add_argument("--round", type=int, default=1000, help="deals played in lockstep")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-gap", type=float, default=1e-3)
    ap.add_argument("--practice", type=Path, help="self-check on this generator folder")
    ap.add_argument("--search", help="the netsearch agent spec of the way `search`")
    ap.add_argument(
        "--search-threads", type=int, default=0, help="searches at a time (0: --threads)"
    )
    args = ap.parse_args()
    import hand_real_gpu as hg
    import torch
    from mahjong._core import HkState

    torch.set_num_threads(args.threads)
    ways = ways_of(args.ways)
    try:
        other = others_of(args.others)
    except ValueError:
        raise SystemExit(f"unknown --others: {args.others!r}") from None
    needs_model = args.practice is None and (other.reads_ev or any(w.reads_ev for w in ways))
    if needs_model and args.model is None:
        raise SystemExit("--model is needed for the ways that read the EV model")
    rows_of, logits_of, figures_of = players(args.model if needs_model else None, args.device)
    bot_of = None
    if args.practice is None and other.kind == "bot":
        bot_of = bot(other.name[4:], args.threads)
    search_of = None
    search_hashes = None
    if args.practice is None and any(w.kind == "search" for w in ways):
        if not args.search:
            raise SystemExit("--search is needed for the way `search`")
        from mahjong import drawluck

        search_hashes = search_files(args.search, Path(drawluck.NET))
        search_of = searcher(args.search, args.search_threads or args.threads)
    device = torch.device(args.device)
    gap = hg.check_net(hg.load_net(device), device, list(range(args.seed0, args.seed0 + 64)))
    if gap > args.max_gap:
        raise SystemExit(f"the PyTorch network differs from the Rust export by {gap:.2e}")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.practice is not None:
        rec = practice_check(args.practice, args.hands, HkState, rows_of, logits_of)
        print(json.dumps(rec), flush=True)
        return
    last = args.seed0 + args.hands - 1
    if args.seed0 in PRACTICE or last in PRACTICE or (args.seed0 < PRACTICE[0] <= last):
        raise SystemExit("the deals' seeds meet the practice hands' range")
    note = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    # The rounds of one folder are one match: the same deals, ways, players and model.
    meta = {k: note[k] for k in ("ways", "others", "seed0", "round", "model")}
    meta["model_sha256"] = file_hash(args.model) if needs_model else None
    if search_of is not None:
        meta["search"] = args.search
        meta["search_sha256"] = search_hashes
    deals = [(args.seed0 + j, j % 4) for j in range(args.hands)]

    def one_round(part: list[tuple[int, int]]) -> dict[str, np.ndarray]:
        return play(
            part,
            ways,
            HkState,
            rows_of,
            logits_of,
            figures_of,
            args.others,
            args.batch,
            search_of,
            bot_of,
        )

    folder = args.out / f"rounds-{args.tag}"
    rounds = play_rounds(folder, meta, deals, args.round, one_round, [w.name for w in ways])
    rec = {"args": note, **summary(rounds, ways)}
    out = args.out / f"match-{args.tag}.json"
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(table(rec), flush=True)
    print(f"written {out}", flush=True)


if __name__ == "__main__":
    main()
