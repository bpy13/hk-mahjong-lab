"""`experiments/evmove_play.py`: the random numbers and picks, the play of a deal once for
each way of deciding, and the summary. The networks are stood in for; real deals are played
on `HkState`. The match on the trained model runs as a queue job (the study note)."""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mahjong._core import HkState, agent_action

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pl = _load("evmove_play")
WAYS = pl.ways_of("ev,first,sample")


def _rows(states: list) -> np.ndarray:
    """In place of the network's encoder: the seat to act, the number of legal moves and
    the move of the lab's quick rule-based bot (so that hands are won)."""
    x = np.zeros((len(states), 3), dtype=np.float32)
    for i, s in enumerate(states):
        real = getattr(s, "state", s)
        x[i] = (s.current_player(), len(s.legal_actions()), agent_action(real, "fast", 1))
    return x


def _plain_rows(states: list) -> np.ndarray:
    """The seat to act and the number of legal moves."""
    return np.array([(s.current_player(), len(s.legal_actions())) for s in states], np.float32)


def _logits(x: np.ndarray) -> np.ndarray:
    """In place of the network: the bot's move is the likeliest by far; the chances of the
    others fall with the action code, faster for a higher seat."""
    codes = np.arange(pl.CODES, dtype=np.float64)
    out = -codes[None, :] * 0.01 * (1 + x[:, :1])
    out[np.arange(len(x)), x[:, 2].astype(np.int64)] += 4.5
    return out


def _flat(x: np.ndarray) -> np.ndarray:
    """Level chances."""
    return np.zeros((len(x), pl.CODES))


def _high_code(x: np.ndarray) -> np.ndarray:
    """In place of the EV model: the higher the action code, the more points."""
    return np.tile(np.arange(pl.CODES, dtype=np.float64), (len(x), 1))


def test_a_number_is_the_generators_until_its_keys_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    gen = _load("evmove_gen")
    assert (pl.PLAY, pl.WINS, pl.PHASES, pl.STAGES) == (gen.PLAY, gen.WINS, gen.PHASES, gen.STAGES)
    rng = np.random.default_rng(3)
    keys = rng.integers(0, 2**40, size=(500, 6)).astype(np.uint64)
    none = np.zeros(500, dtype=np.int64)
    u = pl.unit(keys, none)
    assert np.array_equal(u, gen.unit(*keys.T))
    assert ((u >= 0) & (u < 1)).all()
    again = pl.unit(keys, none + 1)
    assert (again != u).all() and (pl.unit(keys, none + 2) != again).all()
    assert abs(again.mean() - 0.5) < 0.05
    # A repeat changes its own row's number only.
    some = none.copy()
    some[::2] = 1
    mixed = pl.unit(keys, some)
    assert np.array_equal(mixed[1::2], u[1::2]) and np.array_equal(mixed[::2], again[::2])
    for code in range(pl.CODES):
        assert pl.is_meld(code) == gen.is_meld(code)
    for discards in (0, 23, 24, 47, 48, 90):
        assert pl.stage_of(discards) == gen.stage_of(discards)


def test_a_draw_is_the_move_whose_stretch_holds_the_number() -> None:
    legal = [[3, 10, 50]] * 6
    values = np.zeros((6, pl.CODES))
    values[:, [3, 10, 50]] = np.log([0.2, 0.3, 0.5])
    logits = pl.masked(values, legal)
    assert np.isinf(logits[0, [0, 4, 133]]).all() and np.isfinite(logits[0, [3, 10, 50]]).all()
    u = np.array([0.0, 0.19, 0.21, 0.49, 0.51, 0.999999])
    assert pl.sampled(logits, u).tolist() == [3, 3, 10, 10, 50, 50]
    # A number at the very end of the last stretch lands past the legal moves: the first
    # choice is played.
    assert pl.sampled(logits[:1], np.array([1.0])).tolist() == [50]
    # Over many numbers the moves come as often as their chances say.
    many = pl.sampled(np.repeat(logits[:1], 20000, axis=0), (np.arange(20000) + 0.5) / 20000)
    assert [int((many == c).sum()) for c in (3, 10, 50)] == [4000, 6000, 10000]


def test_the_ev_move_needs_its_margin_over_the_first_choice() -> None:
    q = pl.masked(np.array([[0.0, 5.0, 7.0, 99.0], [1.0, 4.0, 2.0, 99.0]]), [[0, 1, 2]] * 2)
    first = np.array([1, 1])
    assert pl.ev_pick(q, first, 0.0).tolist() == [2, 1]
    assert pl.ev_pick(q, first, 2.0).tolist() == [2, 1]
    assert pl.ev_pick(q, first, 2.5).tolist() == [1, 1]
    assert pl.ev_pick(q, np.array([0, 0]), 3.0).tolist() == [2, 1]


def test_the_ways_are_read_from_their_names() -> None:
    ways = pl.ways_of("ev, first,sample,ev>2.5")
    inf = float("inf")
    assert [(w.name, w.kind, w.margins) for w in ways] == [
        ("ev", "ev", (0.0, 0.0, 0.0)),
        ("first", "first", (0.0, 0.0, 0.0)),
        ("sample", "sample", (0.0, 0.0, 0.0)),
        ("ev>2.5", "ev", (2.5, 2.5, 2.5)),
    ]
    assert [w.reads_ev for w in ways] == [True, False, False, True]
    staged = pl.ways_of("ev>0/2/inf,ev>inf/0/1.5")
    assert [(w.name, w.kind, w.margins) for w in staged] == [
        ("ev>0/2/inf", "ev", (0.0, 2.0, inf)),
        ("ev>inf/0/1.5", "ev", (inf, 0.0, 1.5)),
    ]
    for bad in ("", "ev,ev", "best", "evx", "ev>", "ev>1/2", "ev>1/2/3/4", "ev>a/1/2", "ev>-1"):
        with pytest.raises(SystemExit):
            pl.ways_of(bad)
    with pytest.raises(SystemExit):
        pl.ways_of("ev>nan/0/0")
    (search,) = pl.ways_of("search")
    assert (search.kind, search.reads_ev) == ("search", False)


class Watched:
    """A deal's state that notes the legal moves before each move played."""

    def __init__(self, seed: int, log: list) -> None:
        self.state = HkState(seed)
        self.log = log

    def __getattr__(self, name: str) -> Any:
        return getattr(self.state, name)

    def apply(self, move: int) -> None:
        self.log.append((self.state.legal_actions(), move, self.state.current_player()))
        self.state.apply(move)


def test_a_win_is_declared_and_a_single_move_played() -> None:
    log: list = []
    deals = [(70_000_000 + j, j % 4) for j in range(12)]
    got = pl.play(deals, WAYS, lambda seed: Watched(seed, log), _rows, _logits, _high_code)
    assert len(log) == got["moves"].sum()
    wins = [(legal, move) for legal, move, _ in log if set(legal) & set(pl.WINS)]
    assert wins and all(move in pl.WINS for _, move in wins)
    assert all(move in legal for legal, move, _ in log)
    assert all(move == legal[0] for legal, move, _ in log if len(legal) == 1)
    # Every game ended, and a seat that won or gave the winning tile has the points to show.
    assert (got["moves"] > 0).all()
    assert (got["points"][got["won"]] > 0).all()
    assert (got["points"][got["dealt"]] < 0).all()
    assert (got["points"][got["drawn"]] == 0).all()
    assert not (got["won"] & got["dealt"]).any() and not (got["won"] & got["drawn"]).any()


def test_the_ev_model_is_asked_at_the_tested_seats_decisions_only() -> None:
    asked: list[np.ndarray] = []

    def figures(x: np.ndarray) -> np.ndarray:
        asked.append(x.copy())
        return _high_code(x)

    deals = [(70_000_100 + j, 2) for j in range(6)]
    got = pl.play(deals, WAYS, HkState, _rows, _logits, figures)
    rows = np.concatenate(asked)
    # Only the tested seat's rows, only where it has a choice, and only in the `ev` games.
    assert (rows[:, 0] == 2).all() and (rows[:, 1] > 1).all()
    assert len(rows) == got["asked"][:, 0].sum() > 20
    # The stand-in EV model wants the highest code, which is seldom the network's choice;
    # its lead over the first choice is counted where the two differ.
    assert got["asked"][:, 0].sum() / 2 < got["differ"][:, 0].sum() <= got["asked"][:, 0].sum()
    assert np.array_equal(got["lead"][:, 0] > 0, got["differ"][:, 0] > 0)
    assert got["differ"][:, 1].sum() == 0 and got["lead"][:, 1:].sum() == 0
    assert 0 < got["differ"][:, 2].sum() < got["asked"][:, 2].sum()
    # Random numbers: the three other seats in every game, the tested seat under `sample`.
    assert got["draws"][0] > 0 and got["draws"][1] > 0 and got["draws"][2] > got["draws"][1]
    assert (got["repeats"] <= got["draws"]).all()
    with pytest.raises(ValueError, match="reads the EV model"):
        pl.play(deals[:1], WAYS, HkState, _rows, _logits, None)


def test_a_way_with_a_margin_a_stage_reads_the_model_where_it_can_be_met() -> None:
    asked: list[np.ndarray] = []

    def figures(x: np.ndarray) -> np.ndarray:
        asked.append(x.copy())
        return _high_code(x)

    ways = pl.ways_of(
        "ev,first,ev>0/inf/inf,ev>inf/0/inf,ev>inf/inf/0,ev>0/0/inf,ev>1e9/inf/inf,ev>0/1e9/inf"
    )
    deals = [(70_000_150 + j, j % 4) for j in range(10)]
    got = pl.play(deals, ways, HkState, _rows, _logits, figures)
    # Every stage is met in the first choice's games, so each way is put to the test.
    assert (got["asked"][:, 1].sum(0) > 0).all()
    for k, allowed in ((2, (0,)), (3, (1,)), (4, (2,)), (5, (0, 1))):
        barred = [s for s in range(3) if s not in allowed]
        # Where it may not read, it plays the first choice and counts no lead.
        assert got["differ"][:, k][:, barred].sum() == 0 and got["lead"][:, k][:, barred].sum() == 0
        assert got["differ"][:, k][:, list(allowed)].sum() > 0
        assert (got["asked"][:, k].sum(1) > 0).all()
    # The model is read once for each decision at which a way's margin can be met.
    reading = sum(
        got["asked"][:, k][:, [s for s in range(3) if np.isfinite(ways[k].margins[s])]].sum()
        for k in (0, 2, 3, 4, 5, 6, 7)
    )
    assert sum(len(x) for x in asked) == reading
    # A way of the early stage is the plain way's game until the early stage ends, and the
    # first choice's game from its last early change on; a way of the late stage is the
    # first choice's game until the late stage begins.
    assert np.array_equal(got["asked"][:, 2][:, 0], got["asked"][:, 0][:, 0])
    assert np.array_equal(got["differ"][:, 2][:, 0], got["differ"][:, 0][:, 0])
    assert np.array_equal(got["asked"][:, 4][:, :2], got["asked"][:, 1][:, :2])
    assert np.array_equal(got["asked"][:, 5][:, :2], got["asked"][:, 0][:, :2])
    # A margin never met in its stage leaves the first choice's very game, and one never
    # met in the middle the game of the way that reads early only.
    for key in ("points", "won", "dealt", "drawn", "moves"):
        assert np.array_equal(got[key][:, 6], got[key][:, 1]), key
        assert np.array_equal(got[key][:, 7], got[key][:, 2]), key
    assert got["differ"][:, 6].sum() == 0 and got["lead"][:, 6].sum() == 0
    assert got["differ"][:, 7][:, 1:].sum() == 0
    # The plain ways play as they do without the staged ones beside them.
    plain = pl.play(deals, ways[:2], HkState, _rows, _logits, _high_code)
    for key in ("points", "moves", "asked", "differ", "lead"):
        assert np.array_equal(plain[key], got[key][:, :2]), key


def test_the_search_is_asked_at_the_tested_seats_decisions_of_its_way() -> None:
    asked: list[tuple[int, int, int]] = []

    def highest(states: list, seeds: list[int]) -> list[int]:
        """In place of the search: the highest legal code, as `_high_code` has the EV model."""
        for s, seed in zip(states, seeds, strict=True):
            asked.append((s.current_player(), len(s.legal_actions()), seed))
        return [max(s.legal_actions()) for s in states]

    def as_the_network(states: list, seeds: list[int]) -> list[int]:
        return [
            int(pl.masked(_logits(_rows([s])), [s.legal_actions()]).argmax(1)[0]) for s in states
        ]

    ways = pl.ways_of("ev,first,search")
    deals = [(70_000_400 + j, (j + 1) % 4) for j in range(8)]
    got = pl.play(deals, ways, HkState, _rows, _logits, _high_code, search_of=highest)
    # The search that plays the EV model's moves plays the EV model's games.
    for key in ("points", "won", "dealt", "drawn", "moves", "asked", "differ"):
        assert np.array_equal(got[key][:, 2], got[key][:, 0]), key
    assert got["lead"][:, 2].sum() == 0 and got["differ"][:, 2].sum() > 0
    # It is asked once a decision of its way's tested seat, where there is a choice.
    assert len(asked) == got["asked"][:, 2].sum()
    assert all(legal > 1 for _, legal, _ in asked)
    assert {seat for seat, _, _ in asked} == {d[1] for d in deals}
    # Its seed follows from the deal and the number of moves made: no two alike here.
    seeds = [seed for _, _, seed in asked]
    assert len(set(seeds)) == len(seeds) and all(0 <= s < 2**63 for s in seeds)
    assert pl.search_seed(5, 7) == pl.search_seed(5, 7) != pl.search_seed(5, 8)
    assert pl.search_seed(5, 7) != pl.search_seed(6, 7)
    # A search that agrees with the network plays the first choice's very game.
    agreed = pl.play(
        deals, pl.ways_of("first,search"), HkState, _rows, _logits, None, search_of=as_the_network
    )
    for key in ("points", "moves"):
        assert np.array_equal(agreed[key][:, 1], agreed[key][:, 0]), key
    assert agreed["differ"].sum() == 0
    with pytest.raises(ValueError, match="asks the search"):
        pl.play(deals[:1], ways, HkState, _rows, _logits, _high_code)
    with pytest.raises(ValueError, match="not legal"):
        pl.play(
            deals[:1],
            ways,
            HkState,
            _rows,
            _logits,
            _high_code,
            search_of=lambda states, _: [999] * len(states),
        )


def test_searches_run_side_by_side_and_keep_their_order(monkeypatch: pytest.MonkeyPatch) -> None:
    import mahjong._core as core

    built: list[str] = []

    class Stand:
        def __init__(self, spec: str) -> None:
            built.append(spec)

        def analyse(self, state: int, seed: int) -> dict:
            return {"choice": state * 1000 + seed, "network": 0}

    monkeypatch.setattr(core, "NetSearcher", Stand, raising=False)
    search_of = pl.searcher("netsearch:path=x.mjnn", 3)
    assert built == ["netsearch:path=x.mjnn"]
    states, seeds = list(range(40)), list(range(100, 140))
    assert search_of(states, seeds) == [s * 1000 + t for s, t in zip(states, seeds, strict=True)]
    assert search_of([], []) == []


def test_games_of_a_deal_run_alike_until_the_tested_seat_parts_them() -> None:
    """An EV model that agrees with the network, and one whose margin is never met, play the
    first choice's very game: the other seats' random numbers are the same in each."""
    ways = pl.ways_of("ev,first,ev>1e9")
    deals = [(70_000_200 + j, j % 4) for j in range(10)]
    got = pl.play(deals, ways, HkState, _rows, _logits, _logits)
    for key in ("points", "won", "dealt", "drawn", "moves"):
        assert np.array_equal(got[key][:, 0], got[key][:, 1]), key
        assert np.array_equal(got[key][:, 2], got[key][:, 1]), key
    assert got["differ"].sum() == 0 and got["lead"].sum() == 0
    assert np.array_equal(got["asked"][:, 0], got["asked"][:, 1])
    # With the highest code as the EV move the games part.
    other = pl.play(deals, ways, HkState, _rows, _logits, _high_code)
    assert np.array_equal(other["points"][:, 1], got["points"][:, 1])
    assert np.array_equal(other["points"][:, 2], other["points"][:, 1])
    assert (other["points"][:, 0] != other["points"][:, 1]).any()
    # In batches of seven decisions the play is the same.
    small = pl.play(deals, ways, HkState, _rows, _logits, _high_code, batch=7)
    for key in other:
        assert np.array_equal(small[key], other[key]), key


def test_four_tested_seats_of_one_game_share_out_nothing() -> None:
    """With the first choice in every seat a deal is one game whichever seat is tested."""
    ways = pl.ways_of("first")
    deals = [(70_000_300 + j // 4, j % 4) for j in range(24)]
    got = pl.play(deals, ways, HkState, _rows, _logits, None, others="first")
    points = got["points"][:, 0].reshape(6, 4)
    assert (points.sum(1) == 0).all() and (points != 0).any()
    assert got["draws"].sum() == 0
    assert (got["won"][:, 0].reshape(6, 4).sum(1) <= 3).all()
    assert np.array_equal(got["drawn"][:, 0].reshape(6, 4).all(1), (points == 0).all(1))
    with pytest.raises(ValueError, match="others"):
        pl.play(deals[:1], ways, HkState, _rows, _logits, None, others="best")


def test_the_other_seats_way_is_read_from_its_name() -> None:
    assert pl.others_of("first").kind == "first" and pl.others_of("sample").kind == "sample"
    rule = pl.others_of("ev>0/2/inf")
    assert rule.reads_ev and rule.margins == (0.0, 2.0, float("inf"))
    assert pl.others_of("ev").margins == (0.0, 0.0, 0.0)
    value = pl.others_of("bot:value")
    assert value.kind == "bot" and value.name == "bot:value" and not value.reads_ev
    assert pl.others_of("bot:stage-orig").kind == "bot"
    # No search in the other seats, one way only, and no agent with options (it would read
    # its files again at every decision).
    for bad in ("best", "search", "bot", "bot:", "first,ev", "bot:net:path=x.mjnn", "bot:a b", ""):
        with pytest.raises(ValueError, match="others"):
            pl.others_of(bad)


def _now_and_then(x: np.ndarray) -> np.ndarray:
    """In place of the EV model: the network's view, but the highest code wherever the
    number of legal moves is a multiple of three."""
    out = _logits(x)
    third = x[:, 1].astype(np.int64) % 3 == 0
    out[third] = _high_code(x[third])
    return out


def test_other_seats_may_decide_by_the_ev_model() -> None:
    asked: list[np.ndarray] = []

    def figures(x: np.ndarray) -> np.ndarray:
        asked.append(x.copy())
        return _now_and_then(x)

    log: list = []
    ways = pl.ways_of("first,ev")
    deals = [(70_000_500 + j, 1) for j in range(6)]
    got = pl.play(
        deals, ways, lambda seed: Watched(seed, log), _rows, _logits, figures, others="ev"
    )
    rows = np.concatenate(asked)
    # The model is read at every seat's decisions: at the three other seats in every game,
    # at the tested seat in the `ev` games only.
    assert set(rows[:, 0].astype(int)) == {0, 1, 2, 3} and (rows[:, 1] > 1).all()
    assert (rows[:, 0] == 1).sum() == got["asked"][:, 1].sum() > 20
    # `asked`, `differ` and `lead` count the tested seat's decisions alone.
    choices = [
        legal
        for legal, _, seat in log
        if seat == 1 and len(legal) > 1 and not set(legal) & set(pl.WINS)
    ]
    assert got["asked"].sum() == len(choices)
    assert got["differ"][:, 0].sum() == 0 and got["lead"][:, 0].sum() == 0
    assert got["differ"][:, 1].sum() > 0
    assert np.array_equal(got["lead"][:, 1] > 0, got["differ"][:, 1] > 0)
    assert got["draws"].sum() == 0
    # All four seats under the one rule: a deal is one game whichever seat is tested.
    deals = [(70_000_520 + j // 4, j % 4) for j in range(24)]
    one = pl.play(deals, pl.ways_of("ev"), HkState, _rows, _logits, _now_and_then, others="ev")
    points = one["points"][:, 0].reshape(6, 4)
    assert (points.sum(1) == 0).all() and (points != 0).any()
    assert (one["moves"][:, 0].reshape(6, 4) == one["moves"][::4, :1]).all()
    # It is not the first choice's game.
    plain = pl.play(deals, pl.ways_of("first"), HkState, _rows, _logits, None, others="first")
    assert (one["moves"] != plain["moves"]).any()
    # Other seats whose margin is never met play the games of `first` in the other seats.
    both = pl.ways_of("first,ev")
    never = pl.play(deals, both, HkState, _rows, _logits, _now_and_then, others="ev>1e9")
    first = pl.play(deals, both, HkState, _rows, _logits, _now_and_then, others="first")
    for key in first:
        assert np.array_equal(never[key], first[key]), key
    with pytest.raises(ValueError, match="reads the EV model"):
        pl.play(deals[:1], pl.ways_of("first"), HkState, _rows, _logits, None, others="ev")


def test_other_seats_may_be_a_bot_of_the_lab() -> None:
    asked: list[tuple[int, int, int]] = []

    def as_the_network(states: list, seeds: list[int]) -> list[int]:
        for s, seed in zip(states, seeds, strict=True):
            asked.append((s.current_player(), len(s.legal_actions()), seed))
        return [
            int(pl.masked(_logits(_rows([s])), [s.legal_actions()]).argmax(1)[0]) for s in states
        ]

    ways = pl.ways_of("first,ev")
    deals = [(70_000_600 + j, 3) for j in range(6)]
    got = pl.play(
        deals, ways, HkState, _rows, _logits, _high_code, others="bot:x", bot_of=as_the_network
    )
    # A bot that plays the network's first choice plays the games of `first` in its seats.
    first = pl.play(deals, ways, HkState, _rows, _logits, _high_code, others="first")
    for key in first:
        assert np.array_equal(got[key], first[key]), key
    # It is asked at the other seats' decisions alone, where there is a choice, and its
    # seed follows from the deal and the moves made.
    assert len(asked) > 100 and all(seat != 3 and legal > 1 for seat, legal, _ in asked)
    assert all(0 <= seed < 2**63 for _, _, seed in asked)
    assert got["draws"].sum() == 0
    # The lab's own bots in the other seats: the stand-in network's first choice is the
    # `fast` bot's move, so `bot:fast` plays those games once more, in one lane or three;
    # another bot plays other games.
    for lanes in (1, 3):
        fast = pl.play(
            deals,
            ways,
            HkState,
            _rows,
            _logits,
            _high_code,
            "bot:fast",
            bot_of=pl.bot("fast", lanes),
        )
        for key in first:
            assert np.array_equal(fast[key], first[key]), key
    value = pl.play(
        deals, ways, HkState, _rows, _logits, _high_code, "bot:value", bot_of=pl.bot("value", 2)
    )
    assert (value["moves"] > 0).all() and (value["moves"] != first["moves"]).any()
    with pytest.raises(ValueError, match="ask a bot"):
        pl.play(deals[:1], ways, HkState, _rows, _logits, _high_code, others="bot:fast")
    with pytest.raises(ValueError, match="the bot played 999"):
        pl.play(
            deals[:1],
            ways,
            HkState,
            _rows,
            _logits,
            _high_code,
            others="bot:fast",
            bot_of=lambda states, _: [999] * len(states),
        )


def test_a_bot_answers_in_the_order_asked() -> None:
    states = [HkState(70_000_700 + j) for j in range(11)]
    seeds = list(range(11))
    want = [int(agent_action(s, "value", seed)) for s, seed in zip(states, seeds, strict=True)]
    for lanes in (1, 4, 20):
        assert pl.bot("value", lanes)(states, seeds) == want
    assert pl.bot("value", 4)([], []) == []
    assert all(move in s.legal_actions() for s, move in zip(states, want, strict=True))


class Scripted:
    """A game of three decisions: seat 1 chooses twice at one phase, wall count and number
    of melds, then seat 0 chooses once; the moves played are kept."""

    def __init__(self, seed: int) -> None:
        self.played: list[int] = []

    def legal_actions(self) -> list[int]:
        return [3, 10, 20]

    def current_player(self) -> int:
        return 1 if len(self.played) < 2 else 0

    def phase(self) -> str:
        return "turn"

    def wall(self) -> list[int]:
        return [0] * 40

    def apply(self, move: int) -> None:
        self.played.append(move)

    def is_terminal(self) -> bool:
        return len(self.played) == 3

    def result(self) -> dict:
        return {"wins": [], "deltas": [len(self.played), 0, 0, 0]}


def test_a_repeat_of_a_seats_keys_draws_a_new_number() -> None:
    states: list[Scripted] = []

    def new_state(seed: int) -> Scripted:
        states.append(Scripted(seed))
        return states[-1]

    seeds = list(range(70_000_400, 70_000_460))
    deals = [(seed, 0) for seed in seeds]
    got = pl.play(deals, pl.ways_of("first"), new_state, _plain_rows, _flat, None)
    assert got["draws"][0] == 2 * len(seeds) and got["repeats"][0] == len(seeds)
    assert (got["points"][:, 0] == 3).all() and got["drawn"].all() and not got["won"].any()
    keys = np.array([(seed, pl.PLAY, 1, pl.PHASES["turn"], 40, 0) for seed in seeds])
    keys = keys.astype(np.uint64)
    one = np.zeros(len(seeds), dtype=np.int64)
    moves = np.array([3, 10, 20])
    for step, u in enumerate((pl.unit(keys, one), pl.unit(keys, one + 1))):
        want = moves[np.minimum((3 * u).astype(int), 2)]
        assert [s.played[step] for s in states] == want.tolist()
    # The two draws of a game are not one number: some games play two different moves.
    assert any(s.played[0] != s.played[1] for s in states)
    # The tested seat plays the first choice: the lowest code when the chances are level.
    assert all(s.played[2] == 3 for s in states)


class Won:
    """A game of one decision: a win is legal beside two other moves."""

    def __init__(self, seed: int, win: int) -> None:
        self.win = win
        self.played: list[int] = []

    def legal_actions(self) -> list[int]:
        return [5, self.win, 103] if self.win == 34 else [103, self.win, 105]

    def current_player(self) -> int:
        return 0

    def phase(self) -> str:
        return "turn" if self.win == 34 else "claim"

    def wall(self) -> list[int]:
        return [0] * 40

    def apply(self, move: int) -> None:
        self.played.append(move)

    def is_terminal(self) -> bool:
        return bool(self.played)

    def result(self) -> dict:
        win = {"seat": 0, "self_drawn": self.win == 34, "from": 0 if self.win == 34 else 2}
        return {"wins": [win], "deltas": [24, -8, -8, -8]}


def test_a_legal_win_is_declared_whoever_decides() -> None:
    def never(x: np.ndarray) -> np.ndarray:
        raise AssertionError("no network is asked where a win is legal")

    for win in pl.WINS:
        states: list[Won] = []

        def new_state(seed: int, win: int = win, states: list[Won] = states) -> Won:
            states.append(Won(seed, win))
            return states[-1]

        # The tested seat (0) and another seat (the tested seat is 3) alike.
        got = pl.play([(1, 0), (2, 3)], WAYS, new_state, _plain_rows, never, never)
        assert [s.played for s in states] == [[win]] * 6
        assert got["points"].tolist() == [[24] * 3, [-8] * 3]
        assert got["won"].tolist() == [[True] * 3, [False] * 3]
        assert got["dealt"].tolist() == [[False] * 3, [False] * 3]
        assert got["asked"].sum() == 0 and got["draws"].sum() == 0


def test_the_summary_pairs_the_ways_on_the_same_deals() -> None:
    def part(points: list[list[int]]) -> dict[str, np.ndarray]:
        p = np.array(points, dtype=np.int32)
        n, k = p.shape
        asked = np.zeros((n, k, 3), dtype=np.int32)
        asked[:, :, 0], asked[:, :, 2] = 10, 5
        differ = np.zeros((n, k, 3), dtype=np.int32)
        differ[:, 0, 0], differ[:, 2, 2] = 2, 1
        lead = np.zeros((n, k, 3))
        lead[:, 0, 0] = 3.0
        return {
            "seed": np.arange(n),
            "seat": np.zeros(n, dtype=np.int8),
            "points": p,
            "won": p > 0,
            "dealt": p < -5,
            "drawn": p == 0,
            "moves": np.full((n, k), 80, dtype=np.int32),
            "asked": asked,
            "differ": differ,
            "lead": lead,
            "draws": np.array([100, 100, 150]),
            "repeats": np.array([1, 1, 2]),
        }

    rounds = [part([[8, 0, -8], [16, 8, 0]]), part([[0, 0, 0], [-8, 8, -16]])]
    rec = pl.summary(rounds, WAYS)
    assert rec["deals"] == 4
    ev, first, sample = (rec["ways"][name] for name in ("ev", "first", "sample"))
    assert (ev["points"], first["points"], sample["points"]) == (4.0, 4.0, -6.0)
    assert ev["se"] == round(float(np.std([8, 16, 0, -8], ddof=1) / 2), 3)
    assert (ev["won"], ev["dealt_in"], ev["nobody_won"]) == (0.5, 0.25, 0.25)
    assert (sample["won"], sample["dealt_in"], sample["nobody_won"]) == (0.0, 0.5, 0.5)
    assert ev["decisions_a_hand"] == 15.0 and ev["not_first"] == round(8 / 60, 4)
    assert ev["stages"]["early"] == {"decisions": 40, "not_first": 0.2, "lead": 1.5}
    assert ev["stages"]["middle"] == {"decisions": 0, "not_first": None, "lead": None}
    assert ev["stages"]["late"] == {"decisions": 20, "not_first": 0.0, "lead": None}
    assert sample["stages"]["late"] == {"decisions": 20, "not_first": 0.2, "lead": None}
    assert (first["draws"], sample["draws"], sample["repeat_draws"]) == (200, 300, 4)
    pair = rec["pairs"]["ev - first"]
    d = np.array([8, 8, 0, -16], dtype=np.float64)
    se = float(d.std(ddof=1) / 2)
    assert pair["points"] == 0.0 and pair["se"] == round(se, 3)
    assert (pair["low"], pair["high"]) == (round(-1.96 * se, 3), round(1.96 * se, 3))
    assert pair["same_result"] == 0.25 and pair["spread"] == round(float(d.std(ddof=1)), 2)
    assert rec["pairs"]["ev - sample"]["points"] == 10.0
    assert list(rec["pairs"]) == ["ev - first", "ev - sample", "first - sample"]
    text = pl.table(rec)
    assert "4 deals" in text and "ev - sample" in text and "+10.000" in text


def test_practice_hands_played_again_end_alike(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The generator's hands, played with a level draw over the legal moves in place of the
    network, end the same when this program plays their seeds with level logits."""
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    gen = _load("evmove_gen")

    def level(net: Any, device: Any, states: list, legal: list, u: np.ndarray) -> list[int]:
        # In the order of the action codes, as the generator's own draw (a state's list of
        # legal moves is not always in that order).
        return [sorted(a)[min(int(x * len(a)), len(a) - 1)] for a, x in zip(legal, u, strict=True)]

    monkeypatch.setattr(gen, "choose", level)
    seeds = list(range(40_000_100, 40_000_112))
    hands, branches = gen.play_round(seeds, None, None, (0.0, 0.0, 0.0), False)
    assert not branches
    (tmp_path / "data").mkdir()
    np.savez_compressed(tmp_path / "data" / "chunk-00000.npz", **gen.chunk_arrays(hands, []))

    rec = pl.practice_check(tmp_path, 10, HkState, _plain_rows, _flat)
    assert rec["chunk"] == "chunk-00000.npz" and rec["hands"] == 10
    assert rec["draws"] > 500
    # A hand can end otherwise only where a seat's keys repeated in it.
    assert rec["end_alike"] >= rec["hands"] - rec["repeat_draws"]
    assert rec["end_alike"] >= 5


def test_rounds_already_played_are_read_from_disk(tmp_path: Path) -> None:
    calls: list[int] = []

    def one_round(part: list[tuple[int, int]]) -> dict[str, np.ndarray]:
        calls.append(len(part))
        return {
            "seed": np.array([d[0] for d in part], dtype=np.int64),
            "seat": np.array([d[1] for d in part], dtype=np.int8),
            "points": np.arange(2 * len(part)).reshape(len(part), 2),
        }

    deals = [(70_000_500 + j, j % 4) for j in range(25)]
    meta = {
        "ways": "ev,first",
        "others": "sample",
        "seed0": 70_000_500,
        "round": 10,
        "model": "ev-a-e3.pt",
        "model_sha256": "ab",
    }
    folder, names = tmp_path / "rounds-a", ["ev", "first"]
    first = pl.play_rounds(folder, meta, deals, 10, one_round, names)
    assert calls == [10, 10, 5] and [len(r["seed"]) for r in first] == [10, 10, 5]
    again = pl.play_rounds(folder, meta, deals, 10, one_round, names)
    assert calls == [10, 10, 5]
    for a, b in zip(first, again, strict=True):
        assert all(np.array_equal(a[key], b[key]) for key in a)
    # A longer match: the short last round is played again in full, and one more follows.
    longer = deals + [(70_000_525 + j, (25 + j) % 4) for j in range(7)]
    more = pl.play_rounds(folder, meta, longer, 10, one_round, names)
    assert calls == [10, 10, 5, 10, 2] and [len(r["seed"]) for r in more] == [10, 10, 10, 2]
    assert np.concatenate([r["seed"] for r in more]).tolist() == [d[0] for d in longer]
    # Another model file, other players or other ways make another match.
    for key, value in (("model_sha256", "cd"), ("others", "first"), ("ways", "ev,sample")):
        with pytest.raises(SystemExit, match="another match"):
            pl.play_rounds(folder, {**meta, key: value}, longer, 10, one_round, names)
    assert calls == [10, 10, 5, 10, 2]


def test_a_files_hash_follows_its_bytes(tmp_path: Path) -> None:
    a, b, c = (tmp_path / name for name in "abc")
    a.write_bytes(b"x" * 2_500_000)
    b.write_bytes(b"x" * 2_500_000)
    c.write_bytes(b"x" * 2_499_999 + b"y")
    assert pl.file_hash(a) == pl.file_hash(b) != pl.file_hash(c)
    assert len(pl.file_hash(a)) == 64


def test_a_search_reads_the_benchmark_network_and_has_no_time_limit(tmp_path: Path) -> None:
    net, same, other, hands = (
        tmp_path / f"{name}.mjnn" for name in ("net", "same", "other", "hands")
    )
    net.write_bytes(b"the benchmark network")
    same.write_bytes(b"the benchmark network")
    other.write_bytes(b"a later hour of the training")
    hands.write_bytes(b"a hand reading")
    got = pl.search_files(f"netsearch:path={same},candidates=2,belief={hands},weights=1", net)
    assert got == {"path": pl.file_hash(net), "belief": pl.file_hash(hands)}
    assert pl.search_files(f"netsearch:path={same},candidates=2", net)["belief"] is None
    with pytest.raises(SystemExit, match="not the benchmark network"):
        pl.search_files(f"netsearch:path={other},candidates=2", net)
    with pytest.raises(SystemExit, match="time limit"):
        pl.search_files(f"netsearch:path={same},candidates=2,ms=250", net)
    with pytest.raises(SystemExit, match="names no network"):
        pl.search_files("netsearch:candidates=2,samples=64", net)
