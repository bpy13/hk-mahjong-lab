"""The draw-luck page (plan 2026-11-16 Task 40b): step through a hand and see, at every wall
draw, every tile that could have been drawn ranked by the hour-72 network's value.

    uvicorn mahjong.server.drawluck_app:app --port 8035

then http://127.0.0.1:8035. A study page on its own port (8000 is the lab UI, 8020 and 5180
belong to hk-games); nothing in the play UI changes. See ``docs/ui.md``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from mahjong import drawluck
from mahjong.hk import tile_chinese, tile_text

app = FastAPI(title="mahjong draw luck", version="0.1.0")
PAGE = Path(__file__).with_name("drawluck.html")
#: Tile faces as SVG symbols ``#t0``..``#t41``, made from the study UI's ``TileFace``
#: (``web/src/tileSprite.test.ts``).
TILES = Path(__file__).with_name("drawluck_tiles.svg")
STUDY = drawluck.ROOT / "runs" / "p13_drawluck" / "summary.json"
HANDS: dict[int, tuple[drawluck.Hand, list[Any]]] = {}


def finite(x: Any) -> Any:
    """JSON has no NaN: nan becomes None, recursively."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [finite(v) for v in x]
    return x


class NewHand(BaseModel):
    seed: int = Field(default=1, ge=0)
    #: Task 40's ladder wall ``"<seed>:<deal>"``; overrides ``seed`` for the deal.
    ladder: str | None = None
    spec: str | None = None


def get(hid: int) -> tuple[drawluck.Hand, list[Any]]:
    if hid not in HANDS:
        raise HTTPException(404, "no such hand")
    return HANDS[hid]


def board(state: Any) -> dict[str, Any]:
    """All four seats (a study page shows every hand), rivers, melds and bonus tiles.

    Text fields for reading, tile indices (``tile``, ``idx``, ``*_tiles``) for the pictures;
    ``river_all`` is the seat's every discard in order with its claimed flag."""
    obs = state.observation(0)
    seats = []
    for p in range(4):
        river = [(t, bool(c)) for s, t, c in obs["river"] if s == p]
        seats.append(
            {
                "hand": [
                    {"tile": t, "text": tile_text(t), "zh": tile_chinese(t)} for t in state.hand(p)
                ],
                "melds": [
                    {
                        "kind": m["kind"],
                        "tiles": " ".join(tile_text(t) for t in m["tiles"]),
                        "idx": list(m["tiles"]),
                    }
                    for m in obs["melds"][p]
                ],
                "bonus": [tile_text(t) for t in obs["bonus"][p]],
                "bonus_tiles": list(obs["bonus"][p]),
                "river": [tile_text(t) for t, claimed in river if not claimed],
                "river_all": [{"tile": t, "claimed": c} for t, c in river],
            }
        )
    return {"seats": seats, "wall": obs["wall_remaining"], "to_act": state.current_player()}


@app.get("/")
def page() -> FileResponse:
    return FileResponse(PAGE)


@app.get("/tiles.svg")
def tiles() -> FileResponse:
    return FileResponse(TILES, media_type="image/svg+xml")


@app.post("/api/hand")
def new_hand(req: NewHand) -> dict[str, Any]:
    ladder = None
    if req.ladder:
        try:
            a, b = req.ladder.split(":")
            ladder = (int(a), int(b))
        except ValueError as e:
            raise HTTPException(400, "ladder wall is <seed>:<deal>") from e
    try:
        hand = drawluck.new_hand(req.seed, ladder, req.spec)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    states = hand.states()
    hid = len(HANDS) + 1
    HANDS[hid] = (hand, states)
    steps = [
        drawluck.step_summary(s, a) for s, a in zip(states, [*hand.actions, None], strict=True)
    ]
    first_turn: dict[int, int] = {}
    for i, st in enumerate(steps):
        if st["phase"] == "turn" and st["seat"] is not None:
            first_turn.setdefault(st["seat"], i)
    res = states[-1].result() or {}
    return {
        "id": hid,
        "source": hand.source,
        "spec": hand.spec,
        "steps": steps,
        "first_turn": first_turn,
        "deltas": res.get("deltas"),
    }


@app.get("/api/hand/{hid}/step/{i}")
def step(hid: int, i: int) -> dict[str, Any]:
    hand, states = get(hid)
    if not 0 <= i < len(states):
        raise HTTPException(404, "no such step")
    s = states[i]
    out: dict[str, Any] = {"board": board(s)}
    if drawluck.is_draw(s):
        out["luck"] = drawluck.draw_luck(s)
    out_: dict[str, Any] = finite(out)
    return out_


@app.get("/api/hand/{hid}/step/{i}/start")
def start(hid: int, i: int, n: int = 32) -> dict[str, Any]:
    _, states = get(hid)
    s = states[i]
    if s.phase() != "turn":
        raise HTTPException(400, "not a turn")
    out_: dict[str, Any] = finite(drawluck.start_luck(s, n=min(n, 256), seed=i))
    return out_


@app.post("/api/hand/{hid}/step/{i}/playouts")
def run_playouts(hid: int, i: int, n: int = 32) -> dict[str, Any]:
    _, states = get(hid)
    s = states[i]
    if not drawluck.is_draw(s):
        raise HTTPException(400, "not a draw")
    if n not in (32, 128, 512):
        raise HTTPException(400, "n is 32, 128 or 512")
    out_: dict[str, Any] = finite(drawluck.playout_ranking(s, n=n, seed=1000 * hid + i))
    return out_


@app.get("/api/study")
def study() -> dict[str, Any]:
    if not STUDY.exists():
        return {"ready": False}
    return {"ready": True, **json.loads(STUDY.read_text(encoding="utf-8"))}
