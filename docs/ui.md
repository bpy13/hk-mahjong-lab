# Web UI and study mode

## Running it

```sh
conda activate mahjong
make serve            # builds web/ and serves UI + API on http://127.0.0.1:8000
```

During UI development, run the API and the Vite dev server side by side (the dev
server forwards `/api` to port 8000 and reloads on save):

```sh
uvicorn mahjong.server.app:app --reload     # terminal 1
make web-dev                                # terminal 2 → http://127.0.0.1:5173
```

URL options: `?botDelay=0` makes bots move instantly (default 600 ms per move);
`?hintMs=500` changes the solver's thinking time for hints (default 2000 ms).

The UI is in Traditional Chinese (繁體中文).

## Playing

* You sit at the bottom; the next player (下家) is on your right. As at a real
  table, each player's concealed tiles and melds run along their edge (the side
  players' vertically), and their discards lie out on the felt in front of them,
  growing toward the centre. The latest discard is outlined; claimed ones fade.
* On your turn, click a tile to raise it and click it again (or press **Enter**) to
  discard it (打出). The tile you just drew sits apart on the right.
* When you can claim a discard, buttons appear: 食糊 (win), 碰, 槓, 上 (chow, one
  button per way), 過 (pass, also **P**). On your turn: 自摸, 暗槓, 加槓.
* **新局** chooses the opponents, your seat and every rule variant in
  [rules/hk.md](rules/hk.md).

| Level | Bot | About |
|---|---|---|
| 初級 Easy | `efficiency` | Plays for any complete hand as fast as possible and ignores the faan minimum, so it often cannot win |
| 中級 Medium | `defensive` | Plays for hands that meet the minimum; folds when far from ready against a threat |
| 高級 Hard | `pimc:samples=96,candidates=4,ms=500` | The solver, about 0.5 s per decision |

## Study mode (研究)

The panel on the right has three settings:

* **關**: no solver output.
* **提示 (hints)**: on each of your decisions, the solver's top 3 moves with
  expected points (期望分), win rate (勝率) and deal-in rate (出銃率). Click a row to
  select that tile (or take that action). Below it:
  * 向聽 (shanten) and 番數向聽 (faan-aware shanten), with the target the
    faan-aware measure is following and the faan it guarantees;
  * on your turn, a discard table: faan-aware shanten after each discard, its
    effective tiles (有效張), plain shanten and acceptance, and 自摸率, the
    offense-only chance of reaching a legal self-drawn win.
* **測驗 (quiz)**: the solver works out its answer silently. After you move, it
  says whether you matched its top move and, if not, the difference in expected
  points.

**顯示危險度** draws a bar under each tile in your hand: the heuristic danger
model's estimate that discarding it lets an opponent win (green safe, amber, red).

### How to read the numbers

* **期望分** is the average points of the simulated hands: each sample re-deals the
  hidden tiles (with opponents' hands as developed as real ones at this stage),
  then the `fast` bot plays all four seats to the end.
* **±** is a 95% interval from sampling noise only. It does not cover the model's
  assumptions (how opponents are simulated and sampled). See
  [solver.md](solver.md).
* The bots themselves act on the paired difference from the `value` heuristic, so
  the solver's first row is not always what the 高級 bot would play.

### End of the hand

A window shows every winner's hand, the faan breakdown and the payments. Close
it with ✕, 關閉, Esc or a click outside to look at the final table (all hands are
revealed); **結果** in the header reopens it.

### Post-hand review (檢討)

After a hand, **檢討** re-analyzes each of your decisions that had a choice (300
samples, 8 candidates) and lists those where your move scored more than half a
point below the solver's best, with the total.

## Benchmark (基準測試)

Brian's 400-hand human benchmark (decision B21). In the 新局 dialog, the button
**基準測試 n / 400** starts the next unplayed hand. Each hand uses a fixed wall from
`runs/benchmark/walls.json` (400 walls, seed 2026); you sit in seat `index % 4`.
The three opponents use the spec in `runs/benchmark/config.json` (default `value`).

* No study panel, no hints and no 檢討 in benchmark hands; the API refuses them (403).
* The header shows which hand it is (基準測試 第 n / 400 局).
* Every action is logged to `runs/benchmark/hands/<index>.json` (gitignored: Brian's
  data). A hand left unfinished comes back first, from its log (the button says 續打).
* At the end of a hand, **下一局 · 基準測試 n / 400** starts the next one.
* Every bot move is seeded from the wall index and the actions so far. A replay
  therefore meets the same bot moves until the agent first differs from Brian.

After playing:

```sh
mahjong hk benchmark progress
mahjong hk benchmark replay --agent value --out runs/benchmark/replay-value.json
mahjong hk benchmark labels --agent value --out runs/benchmark/labels.json
```

`replay` prints the paired margin (agent minus Brian, points per hand) with a 95%
interval. `labels` exports every decision where Brian's move and the agent's first
choice differ: a `Position` snapshot (`HkState.from_position` arguments) plus both
moves. `MAHJONG_BENCHMARK_HANDS_DIR` moves the hand logs (the tests use it).

## Game logs

Every finished hand is written to `runs/games/<id>.json` (seed, rules, level, your
seat, every action and the result), enough to replay it exactly:
`HkState(seed, **rules)` then apply the actions in order.

## Draw luck (study page, port 8035)

Plan 2026-11-16 Task 40b. A separate page on its own port; the play UI does not change.

```powershell
conda activate mahjong
$env:PYTHONPATH = "python"          # a worker checkout; not needed after `pip install -e .`
uvicorn mahjong.server.drawluck_app:app --port 8035
```

Open http://127.0.0.1:8035. For now (2026-12-02) the new build (Task 40c) runs on **8036** (`--port 8036`): the 8035 process still serves the old text page until it is restarted. It needs `runs/luckless48/final.mjnn` and `final.pt` (the
hour-72 network and its trainer checkpoint).

* **發牌開打** (deal and play): a seed (`HkState(seed)`) or a wall of Task 40's ladder
  (`seed:deal`, the `deal` keys of `runs/p13_ladder/pairs/*`); the raw hour-72 network plays
  every seat. The left column lists every action with tile pictures (摸 a wall draw, the
  drawn tile outlined; 打 discard; 碰 槓 上 食糊 claims in brown; 過 passes faded); ↑ ↓ step.
  Above the draw, the table: all four hands (the drawn tile set apart and outlined), melds,
  bonus tiles and rivers (claimed discards faded), wall count in the middle.
* **policy** (Task 40f, replaces the old head): the hour-72 network's own move preference, the second
  choice on the rank-by radio (Task 40g: **distilled** is the default again, first in the hero box): `1 − P(discard the drawn tile's type)` over the legal moves from the drawer's
  view, a declared win highest. A preference score, not points, so its luck is the drawn tile's
  rank and percentile among the count-weighted alternatives (hero box, tooltip, table); the score
  sits under each tile and the bars show only the values in points. No policy in the starting-hand
  comparison. Measured in `docs/study-results/value-distill.md` §7.
* **distilled** (Task 40e): a value appears beside oracle (bars, hero box, rank-by
  radio, table, starting hand) when `runs/p13_distill/value-distilled.mjnn` exists at start-up: a
  value head on the same trunk that reads only the visible tiles, trained to predict the oracle
  average (`python -m mahjong.rl.distill_value`; `docs/study-results/value-distill.md`). The
  study table below the hand then has a second table, the heads against the oracle average.
* **Tile pictures** are the study UI's (`web/src/components/TileFace.tsx`), as an SVG sprite
  `python/mahjong/server/drawluck_tiles.svg` served at `/tiles.svg`. `web/src/tileSprite.test.ts`
  fails when the sprite is stale; rewrite it with
  `UPDATE_TILE_SPRITE=1 npx vitest run src/tileSprite.test.ts` (in `web/`).
* **The chart** (Task 40c): one column per tile that could have been drawn, its picture and
  count on the axis, sorted by the chosen ranking (default distilled); oracle (orange) and distilled bars, play-out
  means as dots with ±1 SE whiskers once run, the real tile's column outlined. 運氣 view
  (default) plots luck, so both values share the zero line; 估值 view plots raw values with
  each method's count-weighted mean dashed. Hover a column for its numbers; 數字表 opens the
  table. The luck numbers stand above in large type.
* **A draw**: every tile the drawer could have drawn (the tiles hidden from them just
  before, with counts), each ranked by the policy's preference (**policy**, above) and by values of
  the position after it, in the drawer's expected final points: **oracle**, the checkpoint's critic with that
  input, averaged over 16 re-deals of what is hidden from the drawer. **Luck** = value −
  the count-weighted mean over the alternatives (0 on average). The real tile is
  highlighted.
* **Play-outs** (32, 128 or 512 hands a tile): each alternative played to the end by the
  network at every seat (temperature 1, hidden tiles re-dealt), ranked by mean points beside
  both values, with Spearman, mean absolute error, bias and the play-outs' own split-half
  Spearman (the agreement their noise allows). 32 hands a tile took about 4 minutes
  (2026-12-02, PC busy with other jobs); the first request after a start loads the
  checkpoint (about a minute), later draws about 4 s.
* **Starting hand**: at a seat's first turn, its hand against 32 others cut at random from
  its tiles and those hidden from it.
* Claims are shown, not scored (an opponent's discard is their choice).
* Below: the agreement table over about 200 draws (`experiments/draw_luck_study.py`,
  `runs/p13_drawluck/summary.json`; `docs/study-results/elo-ladder.md` §6).

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/meta` | Levels, faan-table names, tile names |
| POST | `/api/games` | New game: `{level, seat, seed, rules}` |
| GET | `/api/games/{id}` | Your view of the game |
| POST | `/api/games/{id}/act` | Your action: `{action}` (an action code) |
| POST | `/api/games/{id}/step` | Let the next bot move once |
| GET | `/api/games/{id}/hints?ms=` | Solver, danger, progress and discard table |
| GET | `/api/games/{id}/review` | Post-hand review |
| POST | `/api/benchmark/next` | The next benchmark hand (or the one under way); 409 once all 400 are played |
| GET | `/api/benchmark/progress` | `{played, total, next, in_progress, opponents}` |
