"""Type stubs for the Rust extension module `mahjong._core`.

A tile is an ``int`` index (docs/rules/hk.md §1): ``1m``–``9m`` = 0–8,
``1p``–``9p`` = 9–17, ``1s``–``9s`` = 18–26, ``E S W N`` = 27–30, ``Wh G R`` = 31–33,
``F1``–``F4`` = 34–37, ``S1``–``S4`` = 38–41.
"""

from typing import Any, Literal, overload

__version__: str

def parse_tiles(text: str) -> list[int]:
    """Parse tile text such as ``"123m 55p EEE Wh F2"``. Raises ``ValueError``."""

def format_tiles(tiles: list[int]) -> str:
    """Format tile indices in sorted, grouped notation (``"123m 55p EEE"``)."""

NUM_ACTION_CODES: int

def action_text(code: int) -> str:
    """Describe an action code in English (``"discard 5p"``)."""

def deal_wall(seed: int) -> list[int]:
    """The full shuffled wall ``HkState(seed)`` deals from (default rules), in draw order."""

def pattern_names() -> list[tuple[int, str, str]]:
    """Faan-table rows as ``(number, chinese, english)``."""

def score_hand(
    concealed: list[int],
    melds: list[tuple[str, int, bool]],
    seat: int,
    win_tile: int | None,
    self_drawn: bool,
    bonus: list[int] = ...,
    last_tile: bool = ...,
    kong_chain: int = ...,
    robbing_kong: bool = ...,
    heavenly: bool = ...,
    earthly: bool = ...,
    **rules: object,
) -> dict[str, Any] | None:
    """Score a complete hand (docs/rules/hk.md §7); ``None`` if incomplete."""

class HkState:
    """A hand of Hong Kong mahjong."""

    def __init__(self, seed: int | None = None, **rules: object) -> None: ...
    @staticmethod
    def from_wall(wall: list[int], **rules: object) -> HkState: ...
    @staticmethod
    def from_position(
        hands: list[list[int]],
        melds: list[list[tuple[str, int, bool, int | None]]],
        river: list[tuple[int, int, bool]],
        wall_remaining: int,
        to_move: int,
        phase: str = "turn",
        claim_tile: int | None = None,
        claim_from: int | None = None,
        last_drawn: int | None = None,
        bonus: list[list[int]] | None = None,
        liable: list[int | None] | None = None,
        kong_chain: int = 0,
        passed_wins: list[list[int]] | None = None,
        river_from_hand: list[bool] | None = None,
        **rules: object,
    ) -> HkState:
        """Build a mid-hand state without a wall (``State::from_position``).

        ``melds`` are ``(kind, tile, concealed, from)`` per seat; ``river`` is
        ``(seat, tile, claimed)`` in discard order; ``phase`` is ``"turn"``,
        ``"claim"`` or ``"rob"`` (the last two name ``claim_tile`` and
        ``claim_from``); ``passed_wins`` lists each seat's passed-win lock
        (rules §4.4); ``river_from_hand`` (parallel to ``river``) marks each
        discard from the hand (True) or the tile just drawn (False, rules §4.5).
        Raises ``ValueError`` on a malformed position.
        """
    def current_player(self) -> int | None: ...
    def phase(self) -> str:
        """``"turn"``, ``"claim"``, ``"rob"``, ``"flower"`` (the seven-flower choice:
        34 takes 花糊, 103 plays on, rules §7.5.1) or ``"over"``."""
    def is_terminal(self) -> bool: ...
    def legal_actions(self) -> list[int]: ...
    def apply(self, code: int) -> None: ...
    def copy(self) -> HkState: ...
    def determinize(self, observer: int, seed: int | None = None) -> HkState: ...
    def with_drawn(self, tile: int) -> HkState | None:
        """The same position with ``tile`` drawn instead of the mover's last draw (the real
        draw goes back where ``tile`` was hidden); ``None`` unless this turn began with a
        draw and a ``tile`` is hidden from the mover (plan 2026-11-16 Task 40b)."""
    def with_hand(self, hand: list[int], drawn: int | None = None) -> HkState | None:
        """The same position with the mover (on their turn) holding ``hand`` instead, cut
        from their tiles and those hidden from them; ``drawn`` names this turn's draw."""
    def wall(self) -> list[int]: ...
    def hand(self, seat: int) -> list[int]: ...
    def passed_wins(self) -> list[list[int]]:
        """Each seat's passed-win lock (rules §4.4). Hidden information."""
    def observation(self, seat: int) -> dict[str, Any]: ...
    def events(self) -> list[dict[str, Any]]: ...
    def result(self) -> dict[str, Any] | None: ...
    def self_drawn_score(self) -> dict[str, Any] | None: ...
    def claim_score(self, seat: int) -> dict[str, Any] | None: ...

def analyze(
    state: HkState,
    samples: int = 400,
    candidates: int = 6,
    time_ms: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """PIMC analysis of the decision for the player to act."""

def agent_action(state: HkState, spec: str, seed: int | None = None) -> int:
    """The action an agent spec (``"value"``, ``"pimc:samples=64"``) chooses."""

def ev_terms(state: HkState, spec: str = "ev") -> dict[str, Any]:
    """The ``ev`` bot's decision for the player to act (``docs/ev-bot.md`` §2.3): ``choice``
    (action code), ``text``, ``candidates`` (best ``ev`` first, every term; per-seat lists of
    four) and ``reasons`` (``[{"key": "reason.ev....", "args": {...}}]``). ``x`` per candidate
    is each opponent's discard-win chance: the belief model's ``outcome`` head with
    ``spec="ev:belief=models/belief.mjnn"``, else ``r_disc × sd``. ``defensive:belief=<model>``
    is also an agent spec (folds on expected loss)."""

def danger(state: HkState, seat: int) -> dict[str, Any]:
    """Heuristic per-tile deal-in danger (``tiles``) and per-seat ``threat``."""

def hand_progress(state: HkState, seat: int) -> dict[str, Any]:
    """Plain and faan-aware shanten of ``seat``'s hand, with the target plan."""

def target_value_table() -> dict[str, Any]:
    """The fitted target value table: ``kinds``, ``shape`` (kind, faan-shanten, tiles-left
    bucket, melds) and flat ``p_win``, ``p_self_draw``, ``points`` lists in row-major order."""

def discard_table(state: HkState) -> list[dict[str, Any]]:
    """Every discard's shanten, acceptance and target, for a turn decision."""

def solo(
    state: HkState, draws: int | None = None, samples: int = 200, seed: int = 0
) -> list[dict[str, Any]]:
    """Offense-only win estimates per discard."""

def tournament(
    agents: list[str],
    deals: int,
    seed: int = 0,
    seatings: int = 4,
    bootstrap: int = 2000,
    **rules: object,
) -> dict[str, Any]:
    """Duplicate tournament between four agent specs, in 4 or 24 seatings per wall.

    Returns the ``hk-tournament/1`` report: per-agent points with independent and
    wall-paired bootstrap intervals, rates, pattern shares, pairwise differences.
    """

def tournament_hands(
    agents: list[str],
    deals: int,
    seed: int = 0,
    seatings: int = 4,
    **rules: object,
) -> list[dict[str, Any]]:
    """Every hand of a duplicate tournament: ``wall``, ``seating`` (agent index per
    seat), ``points`` (net points per seat, zero-sum) and ``winners`` (seats that won).

    Same walls and play as :func:`tournament` for the same ``seed``.
    """

def feature_sizes() -> tuple[int, int, int]:
    """``(STATE_LEN, ORACLE_LEN, NUM_ACTION_CODES)``."""

def net_forward(path: str, features: bytes) -> tuple[bytes, tuple[int, int]]:
    """Runs an MJNN file (v1-v3) in Rust on ``n x input_len`` float32 rows; returns the
    ``n x output_len`` float32 outputs and ``(input_len, output_len)``."""

def pair_forward(path: str, features: bytes) -> tuple[bytes, tuple[int, int]]:
    """Runs a two-part weighing network's file (``experiments/two_tower.py``) in Rust on
    ``n x input_len`` float32 rows; returns the ``n x 134`` float32 move scores and
    ``(input_len, 134)``."""

def net_values(path: str, states: list[HkState]) -> list[list[float]]:
    """Each seat's expected final points (absolute seats) by an MJNN value head, read from
    the view of the player to act in each state."""

def net_inputs(path: str, states: list[HkState]) -> tuple[bytes, bytes, tuple[int, int]]:
    """Network input rows and oracle rows (float32 bytes) of each state's player to act,
    with ``(input_len, ORACLE_LEN)``."""

def playouts(
    state: HkState, spec: str, n: int, seed: int = 0, observer: int | None = None
) -> list[list[int]]:
    """``n`` hands played to the end by ``spec`` at every seat, each after re-dealing what is
    hidden from ``observer`` (default the player to act, seed ``seed + i``): points per seat."""

def play_to_end(state: HkState, spec: str, seed: int = 0) -> list[int]:
    """The action codes ``spec`` plays from ``state`` to the end at every seat."""

def tournament_wall(seed: int, deal: int, **rules: object) -> list[int]:
    """Wall ``deal`` of a duplicate tournament with ``seed`` (``tournament_hands``' walls)."""

def encode_state(state: HkState) -> tuple[list[float], list[float], list[int]]:
    """Features, oracle features and legal-action mask for the player to act."""

def encode_history(state: HkState) -> list[float]:
    """The full discard history (``features::encode_history``) for the player to act."""

def teacher_data(
    hands: int, teacher: str = ..., seed: int = ..., **rules: object
) -> tuple[bytes, bytes, bytes, list[int], list[float], list[int]]:
    """Teacher self-play decisions: features, oracle, masks, actions, returns, hand index."""

class HkVecEnv:
    """Many hands stepped in lockstep for learning.

    ``opponents=None``: the learner plays every seat; otherwise it plays seat
    ``i % 4`` of game ``i`` against the agent spec. ``paired=True`` (idea 5a) plays
    every wall twice, the second copy with ``baseline`` (an agent spec, or Python
    when None: role 1 in ``observed_roles``) in the learner's seat; with
    ``opponents=None`` the other seats of both copies are played from Python
    (role 2, not trained on).
    """

    def __init__(
        self,
        n: int,
        seed: int = 0,
        opponents: str | None = None,
        paired: bool = False,
        baseline: str | None = None,
        **rules: object,
    ) -> None: ...
    @property
    def min_faan(self) -> int: ...
    @property
    def paired(self) -> bool: ...
    def set_min_faan(self, min_faan: int) -> None:
        """Minimum faan of hands dealt from now on (the curriculum)."""
    def observe(self) -> tuple[bytes, bytes, bytes, list[int], list[int]]:
        """``(features, oracle, masks, env_ids, seats)`` of games waiting on Python."""
    def observed_roles(self) -> tuple[bytes, bytes]:
        """``(sides, roles)`` of the last observe, one byte per decision: copy 0/1; role
        0 learner, 1 baseline, 2 untrained seat. Call it before ``step``."""
    def observe_passed(self) -> bytes:
        """The passed-tile block (``PASSED_LEN`` float32 values per row) of each
        decision of the last observe, in its order."""
    def observe_history(self) -> bytes:
        """The discard-history block (``HISTORY_LEN`` float32 values per row) of each
        decision of the last observe, in its order."""
    def agent_actions(self, spec: str, seed: int = 0) -> list[int]:
        """The moves agent ``spec`` would choose in each observed game."""
    def step(self, actions: list[int]) -> None: ...
    @overload
    def finished(self) -> list[tuple[int, list[int], int]]: ...
    @overload
    def finished(self, detail: Literal[False]) -> list[tuple[int, list[int], int]]: ...
    @overload
    def finished(self, detail: Literal[True]) -> list[dict[str, Any]]:
        """Per finished game: ``env``, ``seed``, ``min_faan``, ``deltas``, ``learner``,
        ``wins`` [(seat, target_class, faan, pattern_bits)], and in paired mode
        ``paired``, ``baseline_deltas``, ``baseline_wins``."""

class NetSearcher:
    """The network plus search with every option scored (plan 2026-11-16 Task 38), built
    once from a ``netsearch:`` spec (``docs/solver.md`` §4, "Every option scored")."""

    def __init__(self, spec: str) -> None: ...
    def analyse(
        self, state: HkState, forced: list[int] | None = None, seed: int | None = None
    ) -> dict[str, Any]:
        """The network's top moves plus every action code in ``forced``: ``seat``,
        ``samples``, ``elapsed_ms``, ``network``, ``choice`` and ``options`` (best mean
        first; ``action``, ``text``, ``net_rank``, ``prior``, ``forced``, ``n``, ``mean``,
        ``se``, ``win_rate``, ``deal_in_rate``, ``draw_rate``, ``to_best``, ``to_best_se``,
        ``to_net``, ``to_net_se``)."""
    def score_all(self, state: HkState, seed: int | None = None) -> dict[str, Any]:
        """``analyse`` with every legal move forced."""

class EvRule:
    """The EV rule (plan 2026-11-16 Task 61): the playing network's first choice, unless
    the per-move EV model's best legal move leads it by the margin. Built once from an
    ``evrule:`` spec (``evrule:path=<net.mjnn>,ev=<ev.mjnn>,margin=2``)."""

    def __init__(self, spec: str) -> None: ...
    @property
    def margin(self) -> float:
        """The lead the EV model's move needs over the first choice, in points."""
    @property
    def blind_inputs(self) -> list[int]:
        """The inputs the EV model does not read (the drawn-tile marks), in rising
        order."""
    def figures(self, state: HkState) -> list[float]:
        """The EV model's figure of every action code (134, in points) for the player
        to act."""
    def read(self, state: HkState) -> tuple[int, int, float]:
        """The network's first choice and the EV model's best legal move (action
        codes), and the lead of the second over the first in points."""
    def choice(self, state: HkState) -> int:
        """The action code the rule plays for the player to act."""
