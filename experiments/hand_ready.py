"""How many tiles a concealed hand is from ready, from its tile counts alone.

A hand is *ready* when one more tile completes it (four sets and a pair, or the thirteen
orphans); the figure is 0 then, 1 when one tile makes it ready, and so on. It is the game
library's plain figure (`mahjong._core.hand_progress(state, seat)["shanten"]`), which needs a
game state; this one needs only the 34 counts and the number of sets already shown, so it
reads drawn hands by the million (`hand_model.py`: the model first says how far from ready
each hand is, then fills it).

    python experiments/hand_ready.py            # self-test
    python experiments/hand_ready.py <hands>    # the same figure against the game library
                                                # on self-play hands (run from the package)

Kinds 0-8, 9-17 and 18-26 are the three suits, 27-33 the honours.
"""

from __future__ import annotations

import sys
from functools import cache

import numpy as np

#: A group holds 0 to 4 whole sets.
SETS = 5
#: Marks a number of sets a group cannot make.
NEG = -100
GROUPS = ((0, 9, True), (9, 18, True), (18, 27, True), (27, 34, False))
ORPHANS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


@cache
def _best(c: tuple[int, ...], runs: bool) -> tuple[int, ...]:
    """For 0 to 4 whole sets made of the group's tiles, the most partial sets (a pair, or
    two tiles one or two apart in a suit) the rest can make."""
    i = 0
    while i < len(c) and c[i] == 0:
        i += 1
    if i == len(c):
        return (0, *([NEG] * (SETS - 1)))
    out = [NEG] * SETS

    def sub(take: tuple[tuple[int, int], ...], sets: int, partial: int) -> None:
        rest = list(c)
        for j, d in take:
            rest[j] -= d
        for s, p in enumerate(_best(tuple(rest), runs)):
            if p >= 0 and s + sets < SETS:
                out[s + sets] = max(out[s + sets], p + partial)

    if c[i] >= 3:
        sub(((i, 3),), 1, 0)
    if c[i] >= 2:
        sub(((i, 2),), 0, 1)
    if runs:
        if i + 2 < len(c) and c[i + 1] and c[i + 2]:
            sub(((i, 1), (i + 1, 1), (i + 2, 1)), 1, 0)
        if i + 1 < len(c) and c[i + 1]:
            sub(((i, 1), (i + 1, 1)), 0, 1)
        if i + 2 < len(c) and c[i + 2]:
            sub(((i, 1), (i + 2, 1)), 0, 1)
    sub(((i, 1),), 0, 0)
    return tuple(out)


@cache
def _group(c: tuple[int, ...], runs: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """`_best` of a group, and the same with one of its pairs set aside as the hand's pair."""
    head = [NEG] * SETS
    for i, v in enumerate(c):
        if v >= 2:
            rest = list(c)
            rest[i] -= 2
            for s, p in enumerate(_best(tuple(rest), runs)):
                head[s] = max(head[s], p)
    return _best(c, runs), tuple(head)


def shanten_many(hands: np.ndarray, melds: np.ndarray) -> np.ndarray:
    """Tiles from ready for each row of `hands` (N, 34) with `melds` (N,) sets shown."""
    hands = np.asarray(hands).astype(np.int64)
    melds = np.asarray(melds).astype(np.int64)
    n = len(hands)
    acc = None
    for lo, hi, runs in GROUPS:
        codes = hands[:, lo:hi] @ (5 ** np.arange(hi - lo))
        uniq, inv = np.unique(codes, return_inverse=True)
        table = np.empty((len(uniq), 2, SETS), dtype=np.int64)
        for u, code in enumerate(uniq.tolist()):
            c = []
            for _ in range(hi - lo):
                c.append(code % 5)
                code //= 5
            table[u] = _group(tuple(c), runs)
        g = table[inv]
        if acc is None:
            acc = g
            continue
        new = np.full((n, 2, SETS), NEG, dtype=np.int64)
        for h1 in range(2):
            for h2 in range(2 - h1):
                for s1 in range(SETS):
                    for s2 in range(SETS - s1):
                        cand = acc[:, h1, s1] + g[:, h2, s2]
                        np.maximum(new[:, h1 + h2, s1 + s2], cand, out=new[:, h1 + h2, s1 + s2])
        acc = np.where(new < 0, NEG, new)
    assert acc is not None
    best = np.full(n, 99, dtype=np.int64)
    for h in range(2):
        for s in range(SETS):
            p = acc[:, h, s]
            done = s + melds
            ok = (p >= 0) & (done <= 4)
            value = 8 - 2 * done - np.minimum(p, 4 - done) - h
            best = np.where(ok & (value < best), value, best)
    ends = hands[:, ORPHANS]
    orphans = 13 - (ends > 0).sum(1) - (ends >= 2).any(1)
    return np.where((melds == 0) & (orphans < best), orphans, best)


def shanten(counts: list[int] | np.ndarray, melds: int = 0) -> int:
    """Tiles from ready for one hand."""
    return int(shanten_many(np.asarray(counts)[None, :], np.array([melds]))[0])


def melds_of(tiles: np.ndarray) -> np.ndarray:
    """Sets shown by a hand that holds `tiles` concealed tiles (13 or 14 less three a set)."""
    tiles = np.asarray(tiles).astype(np.int64)
    return np.where(tiles % 3 == 1, (13 - tiles) // 3, (14 - tiles) // 3)


def classes(hands: np.ndarray, top: int = 3) -> np.ndarray:
    """For hands (..., 34): 0 ready, 1, 2, and `top` for that many tiles away or more."""
    flat = np.asarray(hands).reshape(-1, hands.shape[-1])
    away = shanten_many(flat, melds_of(flat.sum(1)))
    return np.clip(away, 0, top).reshape(hands.shape[:-1]).astype(np.int64)


def _hand(text: str) -> list[int]:
    counts = [0] * 34
    base = {"m": 0, "p": 9, "s": 18, "z": 27}
    digits: list[int] = []
    for ch in text:
        if ch.isdigit():
            digits.append(int(ch))
        else:
            for d in digits:
                counts[base[ch] + d - 1] += 1
            digits = []
    return counts


def self_test() -> None:
    cases = [
        ("123456789m1122p", 0, 0),
        ("123456789m11p23s", 0, 0),
        ("1112345678999m", 0, 0),
        ("19m19p19s1234567z", 0, 0),
        ("19m19p19s123456z5m", 0, 1),
        ("147m258p369s1234z", 0, 7),
        ("1123m", 3, 0),
        ("1m", 4, 0),
        ("12m45p", 3, 1),
        ("123m123p123s1122z", 0, 0),
        ("123m123p123s112z3m", 0, 1),
        ("123456789m11p222s", 0, -1),
    ]
    for text, melds, want in cases:
        got = shanten(_hand(text), melds)
        assert got == want, (text, melds, got, want)
    hands = np.array([_hand(text) for text, _, _ in cases[:6]])
    assert classes(hands).tolist() == [0, 0, 0, 0, 1, 3]
    print("ok")


def against_library(hands: int) -> None:
    """The figure against the game library's on every seventh state of self-play hands."""
    from mahjong import drawluck
    from mahjong._core import HkState, hand_progress, play_to_end

    spec = drawluck.net_spec(drawluck.NET, 1.0)
    total = differ = 0
    for seed in range(3_200_000, 3_200_000 + hands):
        state = HkState(seed)
        for k, action in enumerate(play_to_end(state.copy(), spec, seed)):
            if k % 7 == 3:
                for seat in range(4):
                    counts = np.bincount([t for t in state.hand(seat) if t < 34], minlength=34)
                    mine = shanten(counts, int(melds_of(counts.sum())))
                    total += 1
                    differ += mine != hand_progress(state, seat)["shanten"]
            state.apply(action)
    print(f"{total} hands, {differ} differ from the game library")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        against_library(int(sys.argv[1]))
    else:
        self_test()
