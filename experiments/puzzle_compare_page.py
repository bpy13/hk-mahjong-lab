"""A read-only page: a few benchmark decisions shown the way the deciding player sees them, with
every candidate move graded four ways: the answer key, the network's 4-discard reading on the key's
own layouts, today's review (Task 55) and Task 59's reading (before the 48th discard Task 59 answers
as Task 57's result head); with old=, a fifth: the old answer key. Grades use the app's lines
(`crates/app-api/engine-settings.json`).

No opponent's real hidden tiles reach the page. The stored wall and actions are replayed only to
reach the decision; the page shows the deciding seat's own observation: its hand, every seat's
melds, flowers and discards, and the tiles left in the wall. The answer key and the reading on
its layouts draw the hidden tiles from those public facts (study note
`docs/study-results/2026-12-15-answer-key.md`).

usage: python experiments/puzzle_compare_page.py out=<page.html> [data=<puzzles.json>]
       [lab=<folder holding runs/>] [ids=502,562,...] [key=<dir>,<dir>] [grids=<dir>,<dir>]
       [today=<rows>] [t59=<rows>] [positions=<positions.jsonl>] [old=<dir>,<dir>]
       [today_runs=<rows>,<rows>] [t59_runs=<rows>,<rows>] [hands=<dir>,<dir>]
Give out=, data= or both. data= writes the same puzzles as plain JSON (`puzzle_data`) for a page
that draws its own table. Paths are relative to lab= (default: this repository). The first key or
grid folder holding a position wins.

old= adds a fifth column, the old answer key: give key= the plan key's folder
(`experiments/evkey_plan_key.py` writes `<out>/plan`) and old= the old player's on the same walls
(`<out>/plain`). The old key let the network choose every later move; the plan key puts the
seat's next discard right first.

Each figure carries its 95 % range (± after it) where the stored results give one: with unlimited
play-outs that method's own figure would land inside it 19 times in 20. For the answer keys and
the look-ahead test that is 1.96 standard errors over their layouts (`mean_range`); for a phone
review Student's t times the standard deviation over repeat runs with other seeds (`run_range`;
today_runs= and t59_runs= name their rows files, both in the same order of seeds: a run with no
play-outs of its own takes its level from the same run of today's review, `repeat_points`).
A move whose gap to its column's best move is inside that gap's own 95 % range is marked too
close to call (`too_close`, a ? after the grade): a column's moves share their layouts or runs,
so the gap's range is taken from each layout's or run's own difference (`gap_range`,
`run_gap_range`) and can be well under the two figures' ranges. A puzzle's verdict ends with the
key's lead over its second choice and that lead's 95 % range (`key_lead`, `lead_words`).
hands= names key folders whose files have a row a play-out (the key of 16 December): from them
the page gives one hand's swing, how far a single hand's result lies from the move's expected
points.
"""

from __future__ import annotations

import html
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "ids": "502,573,859,418,591,158,45,434",
    "key": "runs/evgap/key/m0-mid7,runs/evgap/key/m0-bench",
    "grids": "runs/evgap/key/grid-m0-bench-net,runs/evgap/key/grid-m0-mid7-net",
    "today": "runs/evgap/t55-review.jsonl",
    "t59": "runs/evgap/t59-review-late-cut.jsonl",
    "positions": "runs/evcheck/positions.jsonl",
    "hands": "runs/evgap/key/m0-mid7,runs/evgap/key/m0-bench",
    "today_runs": "",
    "t59_runs": "",
}
NUMBERS = "一二三四五六七八九"
SUITS = "萬筒索"
HONOURS = "東南西北白發中"
BONUS = "梅蘭菊竹春夏秋冬"
WINDS = "東南西北"
RELATIVE = ("你", "下家", "對家", "上家")
# (key, heading, kind); the first is the reference the verdicts use.
METHODS = (
    ("key", "Answer key", "expensive"),
    ("old", "Old answer key", "expensive"),
    ("own", "Look-ahead test", "expensive"),
    ("today", "Today's review", "quick"),
    ("t59", "Late-hand review", "quick"),
)
# The headings are plain names for a reader of the page: "Look-ahead test" is the network's
# 4-discard reading on the key's own layouts, "Late-hand review" the plan's Task 59. A kind
# is shown as where it runs.
KIND_WORDS = {"expensive": "PC, offline", "quick": "phone, seconds"}
GRADE_WORDS = {
    "best": "最佳",
    "great": "很好",
    "good": "良好",
    "inaccuracy": "不準確",
    "mistake": "失誤",
    "blunder": "大錯",
}
OWN_LAYOUTS = 128
# A 95 % range is 1.96 standard errors of a mean over many layouts; over a few repeat runs it
# is Student's t times their standard deviation (two-sided, by degrees of freedom from 1).
Z95 = 1.96
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179)
T95 += (2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064)
T95 += (2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
# A page that mixes the plan key with positions the plan runs have not reached yet.
PENDING = (
    "This position still shows the old answer key: its new key is being made. The old key "
    "lets the network choose the seat's next discard too."
)

Values = dict[str, np.ndarray]
# One run of a quick method: each position's gaps by move, and each position's play-out points
# by move where its rows hold them.
Run = tuple[dict[int, dict[int, float]], dict[int, dict[int, float]]]
# The key's best move against its second choice: the second choice's index among the legal
# moves, the lead in points and the lead's standard error.
Lead = tuple[int, float, float]


def grade_lines(root: Path = ROOT) -> tuple[list[tuple[str, float]], str]:
    """The app's grade lines and its worst grade."""
    path = root / "crates" / "app-api" / "engine-settings.json"
    s = json.loads(path.read_text(encoding="utf-8"))
    return [(str(g), float(x)) for g, x in s["grade_lines"]], str(s["worst_grade"])


def grade(is_best: bool, loss: float, lines: Sequence[tuple[str, float]], worst: str) -> str:
    """As the app's `grade_for`: only the best move is best, else the first line above the loss."""
    if is_best:
        return "best"
    for word, limit in lines:
        if loss < limit:
            return word
    return worst


def tile_name(t: int) -> str:
    """Traditional Chinese name of tile code `t` (0-26 suits, 27-33 honours, 34-41 flowers)."""
    if t < 27:
        return NUMBERS[t % 9] + SUITS[t // 9]
    if t < 34:
        return HONOURS[t - 27]
    return BONUS[t - 34]


def tile_html(t: int, small: bool = False, faded: bool = False) -> str:
    """One tile drawn as a small box."""
    extra = (" sm" if small else "") + (" claimed" if faded else "")
    if t < 27:
        cls, inner = "mps"[t // 9], f"<b>{NUMBERS[t % 9]}</b><i>{SUITS[t // 9]}</i>"
    elif t < 34:
        cls, inner = ("w", "w", "w", "w", "dw", "dg", "dr")[t - 27], HONOURS[t - 27]
    else:
        cls, inner = "f", BONUS[t - 34]
    title = tile_name(t) + (" (claimed)" if faded else "")
    return f'<span class="t {cls}{extra}" title="{title}">{inner}</span>'


def hidden_tile(small: bool = False) -> str:
    return f'<span class="t back{" sm" if small else ""}" title="face down"></span>'


def best_index(values: np.ndarray, prior: np.ndarray) -> int:
    """The best move; ties go to the network's first liking, as the review breaks them."""
    order = np.lexsort((-prior, -values))
    return int(order[0])


def pc_time(seconds: float) -> str:
    minutes = seconds / 60
    return f"{minutes:.0f} minutes" if minutes < 90 else f"{minutes / 60:.1f} hours"


def stage_of(discards: int) -> str:
    if discards < 24:
        return "early"
    return "middle" if discards < 48 else "late"


def verdict(
    legal: Sequence[int],
    values: Values,
    best: dict[str, int],
    halves: tuple[np.ndarray, np.ndarray],
    name: Callable[[int], str],
    lines: Sequence[tuple[str, float]],
    worst: str,
    close: np.ndarray | None = None,
) -> str:
    """Who picks what, and what the key says a different pick loses; then, of the other moves, the
    one today's review grades most kindly against the key, when the gap is 2 points or more.
    `close` marks the moves the key cannot tell from its best (`too_close`): the key has no
    firm grade for them, so that last sentence leaves them out."""
    k = best["key"]
    a, b = halves
    key = values["key"]
    if len(set(best.values())) == 1:
        count = {2: "Both", 3: "All three", 4: "All four", 5: "All five"}.get(len(best), "All")
        parts = [f"{count} pick {name(legal[k])}."]
    else:
        parts = [f"The answer key picks {name(legal[k])}."]
        picks: dict[int, list[str]] = {}
        for m, heading, _ in METHODS[1:]:
            if m in best:
                picks.setdefault(best[m], []).append(heading)
        for j, heads in picks.items():
            who = heads[0] if len(heads) == 1 else ", ".join(heads[:-1]) + " and " + heads[-1]
            one = len(heads) == 1
            if j == k:
                parts.append(f"{who} {'agrees' if one else 'agree'}.")
            else:
                parts.append(
                    f"{who} {'picks' if one else 'pick'} {name(legal[j])}: the key gives it "
                    f"{key[j]:.1f} points against {key[k]:.1f} for {name(legal[k])} (the key's "
                    f"two halves: {a[j]:.1f} and {b[j]:.1f} against {a[k]:.1f} and {b[k]:.1f})."
                )
    if "today" in values:
        t = values["today"]
        key_loss = key[k] - key
        today_loss = t[best["today"]] - t
        ranks = list(GRADE_WORDS)
        gap = np.full(len(legal), -np.inf)
        for i in range(len(legal)):
            if i in (k, best["today"]) or (close is not None and close[i]):
                continue
            wt = grade(i == best["today"], float(today_loss[i]), lines, worst)
            wk = grade(i == k, float(key_loss[i]), lines, worst)
            if ranks.index(wk) > ranks.index(wt):
                gap[i] = key_loss[i] - today_loss[i]
        j = int(np.argmax(gap))
        if gap[j] >= 2.0:
            wt = grade(j == best["today"], float(today_loss[j]), lines, worst)
            wk = grade(j == k, float(key_loss[j]), lines, worst)
            parts.append(
                f"Today's review grades {name(legal[j])} {GRADE_WORDS[wt]} ({wt}); the key "
                f"grades it {GRADE_WORDS[wk]} ({wk}): {key[j]:.1f} points against "
                f"{key[k]:.1f} for {name(legal[k])}."
            )
    return " ".join(parts)


def mean_se(rows: np.ndarray) -> np.ndarray:
    """The standard error of each move's mean over independent rows (one row a layout)."""
    if len(rows) < 2:
        return np.full(rows.shape[1], np.nan)
    return rows.std(0, ddof=1) / np.sqrt(len(rows))


def key_lead(pa: np.ndarray, pb: np.ndarray, best: int) -> Lead | None:
    """The key's best move against its second choice. Both moves were played on the same
    layouts, so the lead's spread is the standard error of each layout's own difference (a
    half each, combined as the key's own spread): it can be well under what the two moves' own
    spreads would suggest."""
    val = (pa.mean(0) + pb.mean(0)) / 2
    rest = [int(j) for j in np.argsort(-val, kind="stable") if int(j) != best]
    if not rest:
        return None
    nxt = rest[0]
    da, db = (h[:, [best]] - h[:, [nxt]] for h in (pa, pb))
    se = float(np.sqrt(mean_se(da)[0] ** 2 + mean_se(db)[0] ** 2) / 2)
    return nxt, float(val[best] - val[nxt]), se


def signed(x: float) -> str:
    """`+2.2` or `-2.1`, one decimal; a figure that rounds to zero is `+0.0`."""
    return f"{round(x, 1) + 0.0:+.1f}"


def lead_words(
    legal: Sequence[int], best: int, lead: Lead | None, name: Callable[[int], str]
) -> str:
    """One sentence: how far the key's best move leads its second choice, the lead's 95 % range
    and whether that range settles the two (it is clear when the whole range is above 0)."""
    if lead is None or not np.isfinite(lead[2]):
        return ""
    nxt, gap, se = lead
    half = Z95 * se
    call = "too close to call" if gap <= half else "clear"
    return (
        f"The key puts {name(legal[best])} {gap:.1f} points ahead of its second choice, "
        f"{name(legal[nxt])} (95 % range {signed(gap - half)} to {signed(gap + half)}): {call}."
    )


def run_spread(runs: Sequence[np.ndarray]) -> np.ndarray | None:
    """A quick method's spread: the standard deviation of each move's points over repeat runs
    (other seeds). Fewer than two runs give none."""
    if len(runs) < 2:
        return None
    return np.std(np.array(runs, float), axis=0, ddof=1)


def t95(freedom: int) -> float:
    """Student's two-sided 95 % multiplier for a spread taken with `freedom` degrees of freedom."""
    if freedom < 1:
        return float("nan")
    return T95[freedom - 1] if freedom <= len(T95) else Z95


def mean_range(halves: Sequence[np.ndarray]) -> np.ndarray:
    """The 95 % range (± this much) of each move's mean over layouts: `Z95` standard errors.
    A figure that is the mean of several halves' means takes each half's standard error."""
    return Z95 * np.sqrt(sum(mean_se(h) ** 2 for h in halves)) / len(halves)


def gap_range(halves: Sequence[np.ndarray], best: int) -> np.ndarray:
    """The 95 % range of each move's gap to `best`. Every move was played on the same layouts,
    so the range comes from each layout's own difference between the two moves."""
    return mean_range([h[:, [best]] - h for h in halves])


def run_range(runs: Sequence[np.ndarray]) -> np.ndarray | None:
    """A quick method's 95 % range: one run is shown, so Student's t times the standard
    deviation over the repeat runs. Fewer than two runs give none."""
    s = run_spread(runs)
    return None if s is None else t95(len(runs) - 1) * s


def run_gap_range(runs: Sequence[np.ndarray], best: int) -> np.ndarray | None:
    """The 95 % range of each move's gap to `best` in a quick method, from each run's own gap."""
    if len(runs) < 2:
        return None
    r = np.array(runs, float)
    return run_range(list(r[:, [best]] - r))


def too_close(values: np.ndarray, best: int, half: np.ndarray | None) -> np.ndarray | None:
    """Which moves a method cannot tell from its best move: the gap's 95 % range (`half`
    either side) reaches 0. None where no range is known."""
    if half is None:
        return None
    close = np.isfinite(half) & (values[best] - values <= half)
    close[best] = False
    return close


def pm(spread: np.ndarray | None, i: int) -> str:
    """` ±1.9` to follow move `i`'s figure; nothing where the range is not known."""
    if spread is None or not np.isfinite(spread[i]):
        return ""
    return f" ±{spread[i]:.1f}"


def seat_html(view: dict[str, Any], seat: int, me: int) -> str:
    """One seat as the player at `me` sees it."""
    rel = (seat - me) % 4
    dealer = " · 莊" if seat == 0 else ""
    head = f'<div class="who"><b>{RELATIVE[rel]}</b> {WINDS[seat]}{dealer}</div>'
    melds = []
    for meld in view["melds"][seat]:
        if meld.get("concealed") and seat != me:
            tiles = "".join(hidden_tile() for _ in meld["tiles"])
        else:
            tiles = "".join(tile_html(t) for t in meld["tiles"])
        melds.append(f'<span class="meld">{tiles}</span>')
    flowers = "".join(tile_html(t) for t in view["bonus"][seat])
    river = "".join(
        tile_html(t, small=True, faded=bool(claimed))
        for s, t, claimed in view["river"]
        if s == seat
    )
    rows = []
    if seat == me:
        hand = "".join(tile_html(t) for t in sorted(view["hand"]))
        rows.append(f'<div class="row"><span class="k">Hand</span><span>{hand}</span></div>')
    else:
        n = view["concealed_counts"][seat]
        rows.append(f'<div class="row"><span class="k">Hand</span><span>{n} tiles</span></div>')
    if melds:
        rows.append(
            f'<div class="row"><span class="k">Melds</span><span>{"".join(melds)}</span></div>'
        )
    if flowers:
        rows.append(f'<div class="row"><span class="k">Flowers</span><span>{flowers}</span></div>')
    rows.append(
        f'<div class="row"><span class="k">Discards</span><span>{river or "none yet"}</span></div>'
    )
    cls = "seat you" if seat == me else "seat"
    return f'<div class="{cls}">{head}{"".join(rows)}</div>'


def grades_table(
    legal: Sequence[int],
    values: Values,
    best: dict[str, int],
    lines: Sequence[tuple[str, float]],
    worst: str,
    move_html: Callable[[int], str],
    spread: dict[str, np.ndarray] | None = None,
    swing: np.ndarray | None = None,
    close: dict[str, np.ndarray] | None = None,
) -> str:
    """Rows are the legal moves in the key's order; each cell the grade and the move's expected
    points by that method (not its gap to the best move), with the figure's 95 % range where it
    is known. `swing` adds a last column: how far one hand's own result lies from those points.
    `close` marks the moves a method cannot tell from its best move: their grade, and then the
    best move's too, ends in a ? and is drawn hollow."""
    spread = spread or {}
    close = close or {}
    heads = "".join(
        f"<th>{html.escape(h)}<br><small>{KIND_WORDS[kind]}</small></th>"
        for m, h, kind in METHODS
        if m in values
    )
    body = []
    for i in np.argsort(-values["key"], kind="stable"):
        cells = [f"<td class='mv'>{move_html(legal[i])}</td>"]
        for m, _, _ in METHODS:
            if m not in values:
                continue
            v = values[m]
            loss = float(v[best[m]] - v[i])
            word = grade(i == best[m], loss, lines, worst)
            star = "★ " if i == best[m] else ""
            c = close.get(m)
            unsure = c is not None and bool(c.any() if i == best[m] else c[i])
            cls, mark = (f"{word} unsure", "?") if unsure else (word, "")
            cells.append(
                f'<td><span class="gw {cls}">{star}{GRADE_WORDS[word]}{mark}</span>'
                f"<small>{word} · EV {v[i]:.1f}{pm(spread.get(m), i)}</small></td>"
            )
        if swing is not None:
            cells.append(f"<td class='sw'>{swing[i]:.0f}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    last = (
        "<th>One hand's swing<br><small>points, either side</small></th>"
        if swing is not None
        else ""
    )
    return (
        f'<table class="g"><thead><tr><th>Move</th>{heads}{last}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table>"
    )


def puzzle_html(
    n: int,
    pz: dict[str, Any],
    lines: Sequence[tuple[str, float]],
    worst: str,
    move_html: Callable[[int], str],
    move_name: Callable[[int], str],
) -> str:
    view, me, legal = pz["view"], pz["seat"], pz["legal"]
    order = [(me + 3) % 4, (me + 2) % 4, (me + 1) % 4, me]
    table = "".join(seat_html(view, s, me) for s in order)
    head = (
        f'<h2 id="p{pz["id"]}">Puzzle {n} · {stage_of(pz["discards"])} · '
        f"after {pz['discards']} discards · you sit {WINDS[me]}</h2>"
        f'<p class="meta">{view["wall_remaining"]} tiles left in the wall · '
        f"the answer key took {pc_time(pz['key_seconds'])} of PC time · "
        f"benchmark position {pz['id']}</p>"
    )
    if pz.get("pending"):
        head += f'<p class="meta pending">{PENDING}</p>'
    close = pz.get("close") or {}
    say = verdict(
        legal, pz["values"], pz["best"], pz["halves"], move_name, lines, worst, close.get("key")
    )
    lead = lead_words(legal, pz["best"]["key"], pz.get("lead"), move_name)
    if lead:
        say = f"{say} {lead}"
    grades = grades_table(
        legal,
        pz["values"],
        pz["best"],
        lines,
        worst,
        move_html,
        pz.get("spread"),
        pz.get("swing"),
        close,
    )
    return (
        f'<section class="puzzle">{head}<p class="verdict">{html.escape(say)}</p>'
        f'<div class="table">{table}</div>{grades}</section>'
    )


def summary_html(puzzles: Sequence[dict[str, Any]], move_html: Callable[[int], str]) -> str:
    shown = [(m, h) for m, h, _ in METHODS if any(m in pz["best"] for pz in puzzles)]
    heads = "".join(f"<th>{html.escape(h)}</th>" for _, h in shown)
    rows = []
    for n, pz in enumerate(puzzles, 1):
        k = pz["best"]["key"]
        cells = []
        for m, _ in shown:
            if m not in pz["best"]:
                cells.append("<td>—</td>")
                continue
            j = pz["best"][m]
            cls = "" if j == k else " class='off'"
            cells.append(f"<td{cls}>{move_html(pz['legal'][j])}</td>")
        rows.append(
            f'<tr><td><a href="#p{pz["id"]}">Puzzle {n}</a></td>'
            f"<td>{stage_of(pz['discards'])}</td>{''.join(cells)}</tr>"
        )
    return (
        '<table class="sum"><thead><tr><th></th><th>Stage</th>'
        f"{heads}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


CSS = """
body{margin:0;background:#f4f1ea;color:#1d1d1b;font:15px/1.45 system-ui,"Segoe UI",
"Microsoft JhengHei","PingFang TC","Noto Sans TC",sans-serif}
main{max-width:980px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:23px;margin:8px 0 6px}
h2{font-size:18px;margin:0 0 2px}
.lead{margin:0 0 14px;color:#444}
.methods{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;
margin:12px 0}
.methods div{background:#fff;border:1px solid #e1dbcd;border-radius:10px;padding:10px 12px}
.methods b{display:block}
.methods small{color:#555}
.lines{color:#444;font-size:14px}
.puzzle{background:#fff;border:1px solid #e1dbcd;border-radius:12px;padding:16px;margin:22px 0}
.meta{margin:0 0 8px;color:#666;font-size:13px}
.meta.pending{color:#8a5a00}
.verdict{margin:6px 0 12px;padding:8px 10px;background:#f7f3e8;border-left:4px solid #b08a3e;
border-radius:6px}
.table{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:14px}
.seat.you{grid-column:1/-1}
@media (max-width:760px){.table{grid-template-columns:1fr}}
.seat{border:1px solid #ece6d8;border-radius:8px;padding:6px 10px}
.seat.you{border-color:#b08a3e;background:#fffaf0}
.who{font-size:14px;margin-bottom:2px}
.row{display:flex;gap:10px;align-items:flex-start;margin:2px 0}
.row .k{flex:0 0 64px;color:#777;font-size:12px;padding-top:6px}
.row>span:last-child{display:flex;flex-wrap:wrap;align-items:center}
.meld{margin-right:10px;display:inline-flex}
.t{display:inline-flex;flex-direction:column;align-items:center;justify-content:center;
width:33px;height:45px;margin:1px;border:1px solid #c9c2b2;border-radius:5px;
background:linear-gradient(#fffdf7,#efe9da);box-shadow:0 2px 0 #d6cebd;font-size:21px;
line-height:1.05;font-family:"Microsoft JhengHei","PingFang TC","Noto Sans TC",serif}
.t b{font-size:16px}.t i{font-style:normal;font-size:14px}
.t.sm{width:26px;height:35px;font-size:17px}.t.sm b{font-size:13px}.t.sm i{font-size:11px}
.t.m{color:#b3261e}.t.p{color:#1f5fae}.t.s{color:#2e7d32}.t.w{color:#222}
.t.dr{color:#c62828}.t.dg{color:#2e7d32}.t.dw{color:#1f5fae}.t.f{color:#7b3fa0}
.t.back{background:#2f6f5e;border-color:#245548;box-shadow:0 2px 0 #1d4a3e}
.t.claimed{opacity:.35}
table{border-collapse:collapse;width:100%}
.g th,.g td,.sum th,.sum td{border-bottom:1px solid #eee7d8;padding:5px 6px;text-align:center}
.g th,.sum th{font-size:13px;font-weight:600;background:#faf7f0}
.g th small{font-weight:400;color:#777}
.g td small{display:block;color:#777;font-size:11px}
.g td.mv{white-space:nowrap}
.g td.sw{color:#555;font-size:13px}
.gw{display:inline-block;padding:1px 7px;border-radius:9px;font-size:14px}
.gw.best{background:#1b7f3b;color:#fff;font-weight:700}
.gw.great{background:#cdebdc}.gw.good{background:#e3f2d3}.gw.inaccuracy{background:#fff0bf}
.gw.mistake{background:#ffd5ad}.gw.blunder{background:#f7bcb6}
.gw.unsure{background:none;color:#555;font-weight:400;outline:1px dashed #999}
.gw.best.unsure{color:#1b7f3b;font-weight:700;outline-color:#1b7f3b}
.sum td.off{background:#fde6e1}
.sum{margin:8px 0 4px}
.note{color:#555;font-size:13px}
"""


def page_html(
    puzzles: Sequence[dict[str, Any]],
    lines: Sequence[tuple[str, float]],
    worst: str,
    move_html: Callable[[int], str],
    move_name: Callable[[int], str],
) -> str:
    line_text = (
        ", ".join(f"{GRADE_WORDS[w]} {w} under {x:g}" for w, x in lines)
        + f", else {GRADE_WORDS[worst]} {worst}"
    )
    lay = sorted({pz["key_layouts"] for pz in puzzles})
    layouts = f"{lay[0]}" if len(lay) == 1 else f"{lay[0]} to {lay[-1]}"
    walls = max(pz.get("key_plays", pz["key_layouts"]) // pz["key_layouts"] for pz in puzzles)
    again = (
        f" (a layout is played up to {walls} times, each on a fresh shuffle of the wall)"
        if walls > 1
        else ""
    )
    secs = [pz["key_seconds"] for pz in puzzles]
    took = f"From {pc_time(min(secs))} to {pc_time(max(secs))} of PC time for one decision here."
    if any("old" in pz["values"] for pz in puzzles):
        # The plan key (`experiments/evkey_plan_key.py`) beside the key it replaces.
        ref = "the old key"
        keys = (
            "<div><b>Answer key</b><small>PC, offline; the reference. After each move the bot "
            f"plays every seat to the end of the hand, on {layouts} layouts{again}. The "
            "seat's next discard is the bot's own or one named tile, whichever scores more on "
            f"the other half of the layouts. {took}</small></div>"
            "<div><b>Old answer key</b><small>PC, offline. The same play-outs with the bot "
            "choosing that next discard too. A move then also paid for what the bot does a "
            "turn later, such as keeping a pair it should break.</small></div>"
        )
    else:
        ref = "the key"
        keys = (
            "<div><b>Answer key</b><small>PC, offline; the reference. After each move the bot "
            f"plays every seat to the end of the hand, on {layouts} layouts. {took}"
            "</small></div>"
        )
    methods = (
        f"{keys}"
        "<div><b>Look-ahead test</b><small>PC, offline. The bot looks four discards ahead, "
        f"then judges the position, on {OWN_LAYOUTS} of the answer key's layouts: what a short "
        f"look-ahead can do with good guesses of the hidden hands. Scores 0.89 on {ref} over "
        "every move. No phone can run it: drawing those layouts takes most of the key's PC "
        "time.</small></div>"
        "<div><b>Today's review</b><small>On the phone, in seconds: what the app's review "
        "uses now. It mixes a four-discard look-ahead with quick play-outs by simple bots "
        "and rates no move above the bot's first choice. "
        f"Scores 0.735 on {ref} over every move.</small></div>"
        "<div><b>Late-hand review</b><small>On the phone, in seconds; not in the app yet. "
        "From the 48th discard the bot itself looks four discards ahead, on 128 layouts a "
        "second small network draws; before that it is today's review with a judge of "
        f"positions trained on real results. Scores 0.81 on {ref} (mean of three runs; this "
        "page shows the first).</small></div>"
    )
    cards = "".join(
        puzzle_html(n, pz, lines, worst, move_html, move_name) for n, pz in enumerate(puzzles, 1)
    )
    spreads = ""
    if any(pz.get("spread") for pz in puzzles):
        spreads = (
            '<p class="lines">± after a figure is its 95 % range: with unlimited play-outs that '
            "grader's own figure would land inside it 19 times in 20. A grade with a ? is too "
            "close to call: that move's gap to the column's ★ is inside the gap's own 95 % range."
        )
        if any(pz.get("swing") is not None for pz in puzzles):
            spreads += (
                " One hand's own result swings far more: the last column gives how far a "
                "single hand lands from the expected points, either side (the standard "
                "deviation over the play-outs of the key of 16 December)."
            )
        spreads += "</p>"
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Mahjong puzzles: the PC's answer keys and the phone's reviews</title>"
        f"<style>{CSS}</style></head><body><main>"
        "<h1>Mahjong puzzles: how the PC's answer keys and the phone's reviews grade each "
        "move</h1>"
        f'<p class="lead">{len(puzzles)} decisions from the benchmark\'s self-play hands, '
        "shown as the player to move sees them. Each cell gives the move's expected points "
        "for the hand (EV) by that method, and the grade of its gap to that method's own best "
        "move (★). Rows follow the answer key's order. A phone review's points should match "
        "the answer key's and do not yet: each grader fills in the rest of the hand its own "
        "way, so its level differs. The two phone reviews store gaps: their best move takes "
        "the points of today's review's own quick play-outs.</p>"
        f'<div class="methods">{methods}</div>'
        '<p class="lines">The bot is the app\'s network. A layout is one guess of the three '
        "hands you cannot see, drawn to fit what you have seen. A score says how closely a "
        "grader's point gaps between moves match the key's: 1 is a perfect match.</p>"
        f"{spreads}"
        f'<p class="lines">Grades, as in the app: {html.escape(line_text)}. '
        "A red cell in the summary is a best move that differs from the answer key's.</p>"
        f"{summary_html(puzzles, move_html)}{cards}"
        '<p class="note">Built from stored results. Nothing here uses an opponent\'s real '
        "hidden tiles: the table is the player's own view, and the key's layouts are drawn "
        "from those public facts. Faded discards were claimed for a meld. Whether a discard "
        "was the tile just drawn is not shown.</p>"
        "</main></body></html>"
    )


def puzzle_data(
    n: int,
    pz: dict[str, Any],
    lines: Sequence[tuple[str, float]],
    worst: str,
    move_name: Callable[[int], str],
) -> dict[str, Any]:
    """Puzzle `n` as plain JSON for a page that draws its own table: the deciding seat's view and,
    per method, each move's value, its loss against that method's best, the app's grade, the
    value's 95 % range (`spread`: ± this much; `None` where it is not known) and which moves
    are too close to that method's best to call (`close`; `None` where no range is known);
    `swing` is one hand's own swing a move, in whole points. Values and ranges go out
    unrounded, so a page that shows them to one decimal shows what `grades_table` shows.
    `lead` is the sentence on the key's lead over its second choice ("" where it is not known).
    Another seat's concealed set goes out face down (tiles `None`), as `seat_html` shows it."""
    view, me, legal = pz["view"], pz["seat"], pz["legal"]
    spread = pz.get("spread") or {}
    close = pz.get("close") or {}
    swing = pz.get("swing")

    def plain(x: np.ndarray | None) -> list[float | None] | None:
        if x is None:
            return None
        return [float(v) if np.isfinite(v) else None for v in x]

    methods = []
    for m, heading, kind in METHODS:
        if m not in pz["values"]:
            continue
        v, b = pz["values"][m], pz["best"][m]
        loss = [float(v[b] - x) for x in v]
        methods.append(
            {
                "key": m,
                "name": heading,
                "kind": kind,
                "best": b,
                "value": [float(x) for x in v],
                "loss": [round(x, 2) for x in loss],
                "grade": [grade(i == b, x, lines, worst) for i, x in enumerate(loss)],
                "spread": plain(spread.get(m)),
                "close": None if close.get(m) is None else [bool(x) for x in close[m]],
            }
        )

    def meld(seat: int, x: dict[str, Any]) -> dict[str, Any]:
        hidden = bool(x.get("concealed")) and seat != me
        tiles = [None if hidden else int(t) for t in x["tiles"]]
        return {"kind": str(x["kind"]), "tiles": tiles, "concealed": bool(x.get("concealed"))}

    drawn = view.get("last_drawn")
    return {
        "n": n,
        "id": int(pz["id"]),
        "seat": int(me),
        "discards": int(pz["discards"]),
        "stage": stage_of(pz["discards"]),
        "key_time": pc_time(pz["key_seconds"]),
        "key_layouts": int(pz["key_layouts"]),
        "key_plays": int(pz.get("key_plays", pz["key_layouts"])),
        "pending": bool(pz.get("pending")),
        "moves": [{"code": int(m), "name": move_name(m)} for m in legal],
        "methods": methods,
        "verdict": verdict(
            legal, pz["values"], pz["best"], pz["halves"], move_name, lines, worst, close.get("key")
        ),
        "lead": lead_words(legal, pz["best"]["key"], pz.get("lead"), move_name),
        "swing": None if swing is None else [int(f"{float(x):.0f}") for x in swing],
        "view": {
            "hand": [int(t) for t in view["hand"]],
            "last_drawn": None if drawn is None else int(drawn),
            "melds": [[meld(s, x) for x in ms] for s, ms in enumerate(view["melds"])],
            "bonus": [[int(t) for t in b] for b in view["bonus"]],
            "concealed_counts": [int(c) for c in view["concealed_counts"]],
            "river": [[int(s), int(t), bool(c)] for s, t, c in view["river"]],
            "wall_remaining": int(view["wall_remaining"]),
        },
    }


# --- loading (needs the stored results and the compiled `mahjong._core`) ----------------------


def _rows(path: Path, ids: set[int]) -> dict[int, dict[int, float]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if int(r["id"]) in ids:
                out[int(r["id"])] = {int(m["move"]): float(m["ev"]) for m in r["moves"]}
    return out


def _fulls(path: Path, ids: set[int]) -> dict[int, dict[int, float]]:
    """Each move's own points where the rows hold them (`full`: today's review's play-outs; the
    late-hand review makes none late in the hand and writes null)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if int(r["id"]) in ids:
                out[int(r["id"])] = {
                    int(m["move"]): float(m["full"])
                    for m in r["moves"]
                    if m.get("full") is not None
                }
    return out


def with_points(gaps: np.ndarray, legal: Sequence[int], full: dict[int, float]) -> np.ndarray:
    """A quick method's gaps as expected points: its first choice (the largest gap, 0) takes the
    points today's review's play-outs give that move and every other move keeps its gap to it.
    The gaps come back unchanged where those points are not known."""
    top = int(np.argmax(gaps))
    if legal[top] not in full:
        return gaps
    return gaps - gaps[top] + full[legal[top]]


def repeat_points(
    pid: int, legal: Sequence[int], own: Sequence[Run], today: Sequence[Run]
) -> list[np.ndarray]:
    """A quick method's expected points in each of its repeat runs (other seeds). A run's level
    is its own play-outs' where its rows hold them; otherwise (the late-hand review late in the
    hand) those of the same run of today's review, as the page's own figure borrows them. A run
    with no level, or without every move, is left out."""
    out = []
    for i, (gaps_by_id, fulls) in enumerate(own):
        r = gaps_by_id.get(pid)
        if r is None or not all(x in r for x in legal):
            continue
        gaps = np.array([r[x] for x in legal], float)
        top = legal[int(np.argmax(gaps))]
        sources = (fulls.get(pid), today[i][1].get(pid) if i < len(today) else None)
        level = next((s for s in sources if s and top in s), None)
        if level is not None:
            out.append(with_points(gaps, legal, level))
    return out


def layout_count(half: dict[str, Any]) -> int:
    """A half's layouts; one played on several walls (other seeds) counts once."""
    return len(set(half["layouts"])) if half.get("layouts") else len(half["points"])


def play_count(half: dict[str, Any]) -> int:
    """The plays behind a half's rows. The plan key's files have a row a layout: they give the
    plan runs' plays and say whether the key's own play-out of every layout is counted in."""
    own = layout_count(half) if half.get("own") else 0
    return int(half.get("plays", len(half["points"]))) + own


def mark_pending(puzzles: Sequence[dict[str, Any]]) -> None:
    """On a page that has the plan key, marks the puzzles still read from the old key."""
    mixed = any(pz.get("plan_key") for pz in puzzles)
    for pz in puzzles:
        pz["pending"] = mixed and not pz.get("plan_key")


def _first(dirs: Sequence[Path], name: str) -> Path | None:
    for d in dirs:
        if (d / name).exists():
            return d / name
    return None


def load_puzzle(
    pid: int,
    lab: Path,
    args: dict[str, str],
    core: Any,
    positions: dict[int, dict[str, Any]],
    rows: dict[str, dict[int, dict[int, float]]],
    runs: dict[str, list[Run]] | None = None,
) -> dict[str, Any]:
    keyf = _first([lab / d for d in args["key"].split(",")], f"pos-{pid:05d}.json")
    if keyf is None:
        raise SystemExit(f"position {pid}: no answer key file")
    k = json.loads(keyf.read_text(encoding="utf-8-sig"))
    legal = [int(m) for m in k["legal"]]
    pa, pb = (np.array(h["points"], float) for h in k["halves"][:2])
    a, b = pa.mean(0), pb.mean(0)
    prior = np.array(k["model_logp"], float)
    values: Values = {"key": (a + b) / 2}
    # The rows behind each figure: a PC grader's layouts (the key is the mean of its two
    # halves' means) and a phone review's repeat runs.
    layouts: dict[str, tuple[np.ndarray, ...]] = {"key": (pa, pb)}
    repeats: dict[str, list[np.ndarray]] = {}
    oldf = _first([lab / d for d in args.get("old", "").split(",") if d], f"pos-{pid:05d}.json")
    if oldf is not None:
        o = json.loads(oldf.read_text(encoding="utf-8-sig"))
        if [int(m) for m in o["legal"]] == legal:
            both = np.concatenate([np.array(h["points"], float) for h in o["halves"][:2]])
            values["old"] = both.mean(0)
            layouts["old"] = (both,)
    gridf = _first([lab / d for d in args["grids"].split(",")], f"grid-{pid:05d}.json")
    if gridf is not None:
        g = json.loads(gridf.read_text(encoding="utf-8"))
        if [int(m) for m in g["moves"]] == legal:
            d4 = np.array(g["sources"]["belief"]["net"]["d4"], float)
            read = d4[: len(d4) // 2][:OWN_LAYOUTS]
            values["own"] = read.mean(0)
            layouts["own"] = (read,)
    for m in ("today", "t59"):
        r = rows[m].get(pid)
        if r is not None and all(x in r for x in legal):
            gaps = np.array([r[x] for x in legal], float)
            full = rows.get("full", {}).get(pid, {})
            values[m] = with_points(gaps, legal, full)
            every = runs or {}
            repeats[m] = repeat_points(pid, legal, every.get(m, []), every.get("today", []))
    # One hand's own swing: the standard deviation over the play-outs of a key file that has a
    # row a play-out (the plan key's files have a row a layout and name their `plays`).
    swing = None
    handf = _first([lab / d for d in args.get("hands", "").split(",") if d], f"pos-{pid:05d}.json")
    if handf is not None:
        hk = json.loads(handf.read_text(encoding="utf-8-sig"))
        single = not any("plays" in h for h in hk["halves"][:2])
        if single and [int(m) for m in hk["legal"]] == legal:
            swing = np.concatenate([np.array(h["points"], float) for h in hk["halves"][:2]]).std(
                0, ddof=1
            )
    p = positions[pid]
    s = core.HkState.from_wall(p["wall"])
    for act in p["actions"]:
        s.apply(act)
    if s.current_player() != p["seat"] or sorted(s.legal_actions()) != sorted(legal):
        raise SystemExit(f"position {pid}: the replay does not reach the key's decision")
    o = s.observation(p["seat"])
    # The player's own drawn tile may show apart in the hand, as the app shows it. Whether another
    # seat's discard was the tile it just drew (`river_from_hand`) is never read.
    view = {
        k2: o[k2]
        for k2 in (
            "hand",
            "last_drawn",
            "melds",
            "bonus",
            "concealed_counts",
            "river",
            "wall_remaining",
        )
    }
    best = {m: best_index(v, prior) for m, v in values.items()}
    # Each figure's 95 % range, and the moves each method cannot tell from its own best move.
    spread: Values = {m: mean_range(h) for m, h in layouts.items()}
    gaps95 = {m: gap_range(h, best[m]) for m, h in layouts.items()}
    for m, r in repeats.items():
        s95 = run_range(r)
        if s95 is not None:
            spread[m] = s95
            gaps95[m] = run_gap_range(r, best[m])
    close = {m: c for m, g in gaps95.items() if (c := too_close(values[m], best[m], g)) is not None}
    return {
        "id": pid,
        "seat": int(p["seat"]),
        "discards": int(p["discards"]),
        "legal": legal,
        "values": values,
        "spread": spread,
        "close": close,
        "swing": swing,
        "lead": key_lead(pa, pb, best["key"]),
        "best": best,
        "halves": (a, b),
        "view": view,
        "key_seconds": sum(float((k.get("seconds") or {}).get(x, 0.0)) for x in ("walk", "play")),
        "key_layouts": sum(layout_count(h) for h in k["halves"][:2]),
        "key_plays": sum(play_count(h) for h in k["halves"][:2]),
        "plan_key": k.get("key") == "plan",
    }


def main(argv: Sequence[str]) -> int:
    args = {**DEFAULTS, **dict(a.split("=", 1) for a in argv if "=" in a)}
    if "out" not in args and "data" not in args:
        print(__doc__)
        return 2
    lab = Path(args.get("lab", str(ROOT)))
    sys.path.insert(0, str(lab / "python"))
    from mahjong import _core as core

    ids = [int(x) for x in args["ids"].split(",")]
    want = set(ids)
    positions = {}
    for line in (lab / args["positions"]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            v = json.loads(line)
            if int(v["id"]) in want:
                positions[int(v["id"])] = v
    rows = {m: _rows(lab / args[m], want) for m in ("today", "t59")}
    rows["full"] = _fulls(lab / args["today"], want)
    runs = {
        m: [
            (_rows(lab / f, want), _fulls(lab / f, want)) for f in args[f"{m}_runs"].split(",") if f
        ]
        for m in ("today", "t59")
    }
    puzzles = [load_puzzle(i, lab, args, core, positions, rows, runs) for i in ids]
    mark_pending(puzzles)
    lines, worst = grade_lines()

    def move_html(m: int) -> str:
        return tile_html(m) if m < 34 else html.escape(core.action_text(m))

    def move_name(m: int) -> str:
        return tile_name(m) if m < 34 else str(core.action_text(m))

    written = []
    if "out" in args:
        out = Path(args["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page_html(puzzles, lines, worst, move_html, move_name), encoding="utf-8")
        written.append(out)
    if "data" in args:
        data = [puzzle_data(n, pz, lines, worst, move_name) for n, pz in enumerate(puzzles, 1)]
        out = Path(args["data"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        written.append(out)
    for pz in puzzles:
        # Move codes, not tile names: a Windows console may not print Chinese.
        picks = " ".join(f"{m}={pz['legal'][j]}" for m, j in pz["best"].items())
        print(f"position {pz['id']} ({stage_of(pz['discards'])}): {picks}")
    for out in written:
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
