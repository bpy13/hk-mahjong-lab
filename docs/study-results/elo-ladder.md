# Elo ladder of the bots and the self-play network (plan 2026-11-16 Phase 13, Task 40)

Brian, 2026-12-01: "use the same way to rank bots elo and generate puzzles" (as Big 2);
2026-12-01: "rescale elo like big2, same for other games", "I'd like it to match the chess one,
so it becomes intuitive to people", "you can't win 10 out of 11 with these cards game unlike
chess, so still need adjustment"; 2026-12-02: "should subtract as much luck as possible. It's
fine for weaker tables to be noisier", "I insist that players should sit near 1500, or at least
below 2000".

Status (slot 2, 2026-12-02): the code, its tests and the job are in; the matches run as cpu-lane
queue job JOB-ID (`jobq.ps1 log JOB-ID`; progress in `runs\p13_ladder\progress.txt`, log
`runs\p13_ladder\elo_ladder.log`; the result files `runs\p13_ladder\ladder.json` and
`ladder.md`). Sections 3 to 5 are written by the run that reads them. The timings of §2 are
from this checkout before the job was queued.

## 1. Method

Template: Big 2 Task 40 (`elo-ladder.md` there) and Task 68 (`grading-template.md` §7, the
shared chess-style config). Code: `experiments/elo_ladder.py` (stages `timing`, `span`, `rungs`,
`fit`, `report`; every stage resumes from the blocks on disk), `experiments/elo_ladder_job.ps1`,
the game-agnostic fits in `python/mahjong/teach/grading/` (copied from big2 commit f5355da
`python/big2/teach/grading/`, the package name changed, five type annotations and two
formatting fixes for this repo's `mypy --strict` and `ruff format`; tests
`python/tests/test_grading_*.py` copied the same way, 36 pass), and two engine additions:

* `net:path=...,temperature=τ` (`crates/search/src/agent.rs`, `Agent::NetSampled`): the
  network's scores over the legal moves divided by τ, softmax, one draw from the caller's
  generator (so the same seed gives the same move; a legal win is still declared outright).
  `temperature=0` or no option is the plain top-move network. Test:
  `agent::tests::net_temperature_option_parses_and_samples_legal_moves`.
* `mahjong._core.tournament_hands(agents, deals, seed, seatings, **rules)` (`crates/pybind/`):
  every hand of a duplicate tournament as `{wall, seating, points, winners}`, the same walls
  and play as `tournament` for the same seed (test `test_tournament_hands_records_every_hand`).
  The Elo fits read these records instead of the summary.

**Rungs.** The app's levels as `crates/app-api` runs them (hk-games D137): `random`, `easy` =
`efficiency`, `medium` = `defensive`, `hard` = `value`, expert = the hour-24 network
(`runs/luckless/final.mjnn`, `net-h24`); the three-stage bot `stage`; the old PIMC expert
`pimc:samples=96,candidates=4` with and without `belief=models/belief.mjnn`; the reference
network, hour 72 (`runs/luckless48/final.mjnn`, `net`; Brian, 2026-12-02); and the reference
network sampled at temperature τ (`net-t<τ>`), τ found by bisection on log τ in [0.05, 20].

**Matches.** Every pairing is an ABAB duplicate match: both rungs hold two seats, every wall
is played in its four rotations, today's rule defaults (`mahjong.hk.Rules`). Each wall also
gets a **luck term**: the mean points of each seat over 4 sampled self-play hands of the
reference network at τ = 1 on that very wall (`tournament_hands` with the 4 rotations of one
agent; the walls are the same because the wall's generator is seeded from the seed and the
wall index). Four samples, not Big 2's 16: a network hand costs about 2 thread-seconds on the
loaded PC (§2), so 16 would cost more than the matches; the sampling noise this leaves in a
seat's luck is a quarter of one hand's variance, and §5 reports the variance cut it still
gives. Blocks of 50 walls per pairing on disk, so the job resumes.

**Fit 1, per hand** (`grading/elo.py`): every seat of one rung against every seat of the
other, higher points = 1, equal = 0.5 (the app's rule, hk-games `server/hkgames/elo.py`);
maximum-likelihood Bradley-Terry, draws as half, 400 log10 scale, anchored `random` = 0; 95 %
ranges by percentile bootstrap over walls (a wall's four rotations resample together). This
fit **orders** the rungs and **sizes** the pairings: every adjacent gap's 95 % half-width must
be at most 25 Elo (a 1,000-hand pilot = 250 walls first, then the 1/√n rule, capped at 2,000
walls, 400 where a PIMC rung plays). Per Big 2 decision 0008 it is not the rating shown.

**Fit 2, chess-style** (`grading/chess.py`, Big 2 `grading-template.md` §7, copied unchanged):
a seat's adjusted score = points − luck weight × luck; two seats of a table compare their
summed adjusted scores over a **session** of N walls; a 400-point gap = a 10 : 1 session
favourite (Elo's normal model, 299.6 points per normal quantile); ratings by weighted least
squares over every pairing's `sqrt(N) × mu / sigma`, `random` pinned at the zero. The shared
config is Big 2 Task 68b's (big2 615bc3a, `chess.py` copied from there): **session 265
walls, random −750, luck weight 1 at every table** (Brian, 2026-12-02: "should subtract as
much luck as possible"), the best bot not pinned, the app shows `max(0, rating)`. Session
length and the zero stay flags of the driver (`--session`, `--zero-rating`); the report also
lists every rung at other session lengths and with the earlier zero 0. The Big 2 Task 68 rule
`min(1, 0.25 + R / 4000)` and no adjustment are reported beside the config, with each
pairing's variance cut.

**Probe placement** (orchestrator, 2026-12-02, option c): targets at equal steps of 300-400
points on the chess-style scale between `random` and `net`; a target within a quarter step of
an existing cheap rung keeps that rung; otherwise bisection on log τ (each probe 150 walls
against the two nearest known rungs, the whole set refitted after each probe, accepted within
60 points, at most 6 probes a target). With random at −750 the span is about 3,600 points,
so there are about 9 steps, several of them filled by existing levels.

## 2. Settings and cost

| item | value |
|---|---|
| reference network | `runs/luckless48/final.mjnn` (hour 72) |
| luck | 4 sampled hands of `net:...,temperature=1` a wall |
| span | every cheap rung against every other, 60 walls; each PIMC rung vs `hard` and `net`, 100 walls |
| probes | 100 walls against the two nearest rungs |
| fit | each rung vs the one and two above it, 250 walls, grown to ±25 per-hand Elo a gap; caps 2,000 / 400 (PIMC) |
| chess-style | session 265 walls, random −750, luck weight 1 (other sessions and zero 0 in the report) |
| seed | 13 (pairing seeds from the rung names) |
| threads | 8 (`RAYON_NUM_THREADS` from `HKQ_THREADS`; Rust plays a block's walls in parallel) |

Wall-clock seconds a hand on 8 threads over 2 walls (8 hands; too few hands to fill the
threads, so an upper bound), all four seats the same agent, this checkout before queueing,
with other projects' queue jobs on 16 threads beside it: `value` 0.007, `stage` 0.020, the
network 0.24-0.38, `pimc:samples=96,candidates=4` 13.4 (12.2 with the belief model). In the
first quick run a block of 10 walls with 24 luck hands each took 60 s on 8 threads: about 2
thread-seconds a network hand under this load, which is why the luck term uses 4 hands a wall.
Estimate for about 9,000 walls: luck 20 thread-hours, pairings with network seats 10-15, the
PIMC rungs 10-15, the rest under 5: 40-55 thread-hours (the plan said 20-40; the loaded PC
roughly doubles every network cost), 5-7 hours wall on 8 threads. The job's `timing` stage
records the real numbers in `runs\p13_ladder\timing.json`.

## 3. Span and rungs

RESULT-PLACEHOLDER (from `runs\p13_ladder\span.json` and `rungs_stage.json`: the chess-style
span random → net, the targets, each probe's τ and rating, which targets an existing level
filled).

## 4. The ladder

RESULT-PLACEHOLDER (from `runs\p13_ladder\ladder.json` / `ladder.md`: every rung's setting,
chess-style rating with its 95 % range, the luck-rule and no-luck columns, the per-hand Elo and
range, walls; every adjacent per-hand gap with its range and whether it is within ±25 or the
cap reached and why; strict order; the app's five levels on the scale; the session-length table;
where the best bot lands against Big 2's 3045).

## 5. Luck adjustment and variance

RESULT-PLACEHOLDER (per pairing: variance cut with luck weight 1 and with the Big 2 rule; any
pairing where weight 1 raises variance, with the proposed fix; the session-model check, model
against drawn session win rates).
