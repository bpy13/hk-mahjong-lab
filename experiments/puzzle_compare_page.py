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
Give out=, data= or both. data= writes the same puzzles as plain JSON (`puzzle_data`) for a page
that draws its own table. Paths are relative to lab= (default: this repository). The first key or
grid folder holding a position wins.

old= adds a fifth column, the old answer key: give key= the plan key's folder
(`experiments/evkey_plan_key.py` writes `<out>/plan`) and old= the old player's on the same walls
(`<out>/plain`). The old key let the network choose every later move; the plan key puts the
seat's next discard right first.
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
    ("own", "Reading on the key's layouts", "expensive"),
    ("today", "Today's review", "quick"),
    ("t59", "Task 59", "quick"),
)
GRADE_WORDS = {
    "best": "最佳",
    "great": "很好",
    "good": "良好",
    "inaccuracy": "不準確",
    "mistake": "失誤",
    "blunder": "大錯",
}
OWN_LAYOUTS = 128
# A page that mixes the plan key with positions the plan runs have not reached yet.
PENDING = (
    "This position still shows the old answer key: its new key is being made. The old key "
    "lets the network choose the seat's next discard too."
)

Values = dict[str, np.ndarray]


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
) -> str:
    """Who picks what, and what the key says a different pick loses; then, of the other moves, the
    one today's review grades most kindly against the key, when the gap is 2 points or more."""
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
            if i in (k, best["today"]):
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
) -> str:
    """Rows are the legal moves in the key's order; each cell the grade and the move's expected
    points by that method (not its gap to the best move)."""
    heads = "".join(
        f"<th>{html.escape(h)}<br><small>{kind}</small></th>"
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
            cells.append(
                f'<td><span class="gw {word}">{star}{GRADE_WORDS[word]}</span>'
                f"<small>{word} · EV {v[i]:.1f}</small></td>"
            )
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        f'<table class="g"><thead><tr><th>Move</th>{heads}</tr></thead>'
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
    say = verdict(legal, pz["values"], pz["best"], pz["halves"], move_name, lines, worst)
    grades = grades_table(legal, pz["values"], pz["best"], lines, worst, move_html)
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
.gw{display:inline-block;padding:1px 7px;border-radius:9px;font-size:14px}
.gw.best{background:#1b7f3b;color:#fff;font-weight:700}
.gw.great{background:#cdebdc}.gw.good{background:#e3f2d3}.gw.inaccuracy{background:#fff0bf}
.gw.mistake{background:#ffd5ad}.gw.blunder{background:#f7bcb6}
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
    again = f" (a layout is played on up to {walls} walls)" if walls > 1 else ""
    secs = [pz["key_seconds"] for pz in puzzles]
    took = f"From {pc_time(min(secs))} to {pc_time(max(secs))} of PC time for one decision here."
    if any("old" in pz["values"] for pz in puzzles):
        # The plan key (`experiments/evkey_plan_key.py`) beside the key it replaces.
        ref = "the old key"
        keys = (
            "<div><b>Answer key</b><small>Expensive. Every move played to the end of the hand, "
            f"on {layouts} layouts of the hidden tiles drawn to fit what you have seen{again}. "
            "After the move, the seat's next discard is the network's own or one named tile, "
            "whichever scores more on the other half of the layouts; then the network plays "
            f"every seat. {took} The reference the grades below are measured against."
            "</small></div>"
            "<div><b>Old answer key</b><small>Expensive. The same play-outs with the network "
            "choosing that next discard too. A move then also paid for what the network does a "
            "turn later, such as keeping a pair it should break.</small></div>"
        )
    else:
        ref = "the key"
        keys = (
            "<div><b>Answer key</b><small>Expensive. Every move played to the end of the hand by "
            f"the network, on {layouts} layouts of the hidden tiles drawn to fit what you have "
            f"seen. {took} The reference the scores below are measured against.</small></div>"
        )
    methods = (
        f"{keys}"
        "<div><b>Reading on the key's layouts</b><small>Expensive. The network looks four "
        f"discards ahead on {OWN_LAYOUTS} of the key's layouts. Scores 0.89 on {ref} over "
        "every move. It needs the key's layouts, and drawing those takes most of the key's "
        "PC time.</small></div>"
        f"<div><b>Today's review</b><small>Quick: seconds on the phone. Scores 0.735 on {ref} "
        "over every move.</small></div>"
        "<div><b>Task 59</b><small>Quick. From the 48th discard the network looks four discards "
        "ahead on 128 layouts a phone network draws; before that, Task 57's result head. "
        f"Scores 0.81 on {ref} (mean of three runs; this page shows the first).</small></div>"
    )
    cards = "".join(
        puzzle_html(n, pz, lines, worst, move_html, move_name) for n, pz in enumerate(puzzles, 1)
    )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Mahjong puzzles: expensive and quick grades</title>"
        f"<style>{CSS}</style></head><body><main>"
        "<h1>Mahjong puzzles: how the expensive and quick methods grade each move</h1>"
        f'<p class="lead">{len(puzzles)} decisions from the benchmark\'s self-play hands, '
        "shown as the player to move sees them. Each cell gives the move's expected points "
        "for the hand (EV) by that method, and the grade of its gap to that method's own best "
        "move (★). Rows follow the answer key's order. Today's review and Task 59 store gaps: "
        "their best move takes the points of today's review's own play-outs.</p>"
        f'<div class="methods">{methods}</div>'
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
    per method, each move's value, its loss against that method's best and the app's grade.
    Another seat's concealed set goes out face down (tiles `None`), as `seat_html` shows it."""
    view, me, legal = pz["view"], pz["seat"], pz["legal"]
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
                "value": [round(float(x), 2) for x in v],
                "loss": [round(x, 2) for x in loss],
                "grade": [grade(i == b, x, lines, worst) for i, x in enumerate(loss)],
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
        "verdict": verdict(legal, pz["values"], pz["best"], pz["halves"], move_name, lines, worst),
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
    """Each move's own points where the rows hold them (`full`: today's review's play-outs)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if int(r["id"]) in ids:
                out[int(r["id"])] = {
                    int(m["move"]): float(m["full"]) for m in r["moves"] if "full" in m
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
) -> dict[str, Any]:
    keyf = _first([lab / d for d in args["key"].split(",")], f"pos-{pid:05d}.json")
    if keyf is None:
        raise SystemExit(f"position {pid}: no answer key file")
    k = json.loads(keyf.read_text(encoding="utf-8-sig"))
    legal = [int(m) for m in k["legal"]]
    a, b = (np.array(h["points"], float).mean(0) for h in k["halves"][:2])
    prior = np.array(k["model_logp"], float)
    values: Values = {"key": (a + b) / 2}
    oldf = _first([lab / d for d in args.get("old", "").split(",") if d], f"pos-{pid:05d}.json")
    if oldf is not None:
        o = json.loads(oldf.read_text(encoding="utf-8-sig"))
        if [int(m) for m in o["legal"]] == legal:
            values["old"] = np.concatenate(
                [np.array(h["points"], float) for h in o["halves"][:2]]
            ).mean(0)
    gridf = _first([lab / d for d in args["grids"].split(",")], f"grid-{pid:05d}.json")
    if gridf is not None:
        g = json.loads(gridf.read_text(encoding="utf-8"))
        if [int(m) for m in g["moves"]] == legal:
            d4 = np.array(g["sources"]["belief"]["net"]["d4"], float)
            values["own"] = d4[: len(d4) // 2][:OWN_LAYOUTS].mean(0)
    for m in ("today", "t59"):
        r = rows[m].get(pid)
        if r is not None and all(x in r for x in legal):
            gaps = np.array([r[x] for x in legal], float)
            values[m] = with_points(gaps, legal, rows.get("full", {}).get(pid, {}))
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
    return {
        "id": pid,
        "seat": int(p["seat"]),
        "discards": int(p["discards"]),
        "legal": legal,
        "values": values,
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
    puzzles = [load_puzzle(i, lab, args, core, positions, rows) for i in ids]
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
