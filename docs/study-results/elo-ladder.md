# Elo ladder of the bots and the self-play network (plan 2026-11-16 Phase 13, Task 40)

Brian, 2026-12-01: "use the same way to rank bots elo and generate puzzles" (as Big 2);
2026-12-01: "rescale elo like big2, same for other games", "I'd like it to match the chess one,
so it becomes intuitive to people", "you can't win 10 out of 11 with these cards game unlike
chess, so still need adjustment"; 2026-12-02: "should subtract as much luck as possible. It's
fine for weaker tables to be noisier", "I insist that players should sit near 1500, or at least
below 2000".

Status (slot 1, 2026-12-02): done. The matches ran as cpu-lane queue job 624 (06:30-13:06, exit 0,
`jobq.ps1 log 624`) in checkout `hk-mahjong-lab-2`; the result files are copied to
`runs\p13_ladder\` in the workers clone (`ladder.json`, `ladder.md`, the stage files and the log).
Two questions are in the inbox: the session length (this game's best bot lands at 1,400 on the
shared config, §4) and the luck samples (§5). The timings of §2 are from before the job was
queued; §3 has the real ones.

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

Job 624 (cpu lane, 8 threads, CPUs 4-19) ran 2026-12-02 06:30-13:06, exit 0: 6 h 36 min wall,
50.0 thread-hours of play and 2.2 of luck terms, 35,840 hands on 8,890 walls, inside the 40-55
thread-hour estimate. Real timing (`timing.json`, 8 walls on 8 threads, seconds a hand):
`random` 0.00005, `efficiency` 0.0004, `defensive` 0.0019, `value` 0.0018, `stage` 0.0046, the
networks 0.036-0.042, `pimc:samples=96,candidates=4` 2.81 (3.05 with the belief model); a wall's
4 luck hands 0.15 s. The PIMC rungs took 4.5 of the 6.6 hours.

**Span** (60 walls a pairing, `span.json`): chess-style `random` −750 → `net` 1,274, a span of
2,024 points (the plan's guess of 3,600 assumed Big 2's spread). Five targets at equal steps of
337 points: −413, −75, 262, 599, 936 (`rungs_stage.json`).

| target | filled by | rating at placement | how |
|---:|---|---:|---|
| −413 | `easy` | −468 | existing level, within a quarter step |
| −75 | `net-t5.92` | −103 | bisection on log τ: 4.47 (239), 9.46 (−504), 6.5 (−232), 5.39 (57), 5.92 accepted |
| 262 | `net-t4.47` | 239 | the first probe of the step above, kept |
| 599 | `net-t3.07` | 596 | probes 2.11 (1,034), then 3.07 accepted |
| 936 | `medium` | 903 | existing level |

The final fit (250 walls a pairing) moved the probes: `net-t5.92` −29, `net-t4.47` 328,
`net-t3.07` 938, so `net-t3.07` and `medium` coincide (19 chess points, 23 per-hand Elo apart)
and the step from `net-t4.47` to them is 610 points, not 337. The ladder as handed to Task 41 is
`random`, `easy`, `net-t5.92`, `net-t4.47`, `net-t3.07`, `medium`, `net` (`ladder.json`
`ladder`); the other levels sit on the same scale as `kind: level`. A side result: the network
**sampled at τ = 1** (`net-t1`, a probe) rated level with the greedy network (per-hand 159 vs
160; chess 1,469 vs 1,400 shown, within the ranges), so sampling costs nothing in strength and
gives varied play.

## 4. The ladder

Chess-style rating: 265-wall sessions, `random` = −750, luck weight 1; per-hand Elo anchored
`random` = 0; 95 % ranges by bootstrap over walls (`ladder.json`, `ladder.md`).

| rung | kind | setting | rating | 95 % range | luck-rule | no luck | per-hand Elo | range | walls |
|---|---|---|---:|---|---:|---:|---:|---|---:|
| `random` | ladder | `random` | **−750** | [−750, −750] | −750 | −750 | 0 | [0, 0] | 860 |
| `easy` | ladder | `efficiency` | **−461** | [−524, −395] | −270 | −220 | 21 | [16, 26] | 1,210 |
| `net-t5.92` | ladder | `net:...,temperature=5.92` | **−29** | [−119, 55] | 258 | 330 | 42 | [38, 47] | 1,200 |
| `net-t4.47` | ladder | `net:...,temperature=4.47` | **328** | [241, 420] | 677 | 781 | 68 | [63, 74] | 1,650 |
| `net-t3.07` | ladder | `net:...,temperature=3.07` | **938** | [840, 1,019] | 1,324 | 1,460 | 114 | [108, 121] | 1,250 |
| `medium` | ladder | `defensive` | **957** | [857, 1,058] | 1,345 | 1,477 | 137 | [130, 143] | 1,710 |
| `hard` | level | `value` | **1,135** | [1,025, 1,251] | 1,514 | 1,646 | 142 | [135, 149] | 1,490 |
| `expert-old-belief` | level | `pimc:samples=96,candidates=4,belief=models/belief.mjnn` | **1,184** | [1,068, 1,307] | 1,569 | 1,711 | 142 | [135, 149] | 1,350 |
| `expert-old` | level | `pimc:samples=96,candidates=4` | **1,210** | [1,096, 1,307] | 1,603 | 1,754 | 140 | [133, 147] | 1,600 |
| `stage` | level | `stage` | **1,248** | [1,148, 1,389] | 1,628 | 1,770 | 139 | [133, 146] | 1,740 |
| `net-h24` | level | `net:path=runs/luckless/final.mjnn` | **1,355** | [1,240, 1,485] | 1,731 | 1,864 | 154 | [146, 162] | 1,240 |
| `net` | ladder | `net:path=runs/luckless48/final.mjnn` | **1,400** | [1,252, 1,543] | 1,781 | 1,926 | 160 | [151, 169] | 1,000 |

(`net:...` = `net:path=runs/luckless48/final.mjnn`; "luck-rule" = Big 2 Task 68's weight
`min(1, 0.25 + R / 4000)`; "no luck" = raw points. The whole per-hand ladder spans 160 Elo
because most hands are drawn between two seats that both score 0.)

**Adjacent gaps, per-hand fit** (the sizing rule): every gap's 95 % half-width is 4-8 Elo after
250 walls (4,000 pairwise results), so `gaps_within_25` is true at the pilot size and no pairing
grew. `strict_order_per_hand` is true on the point estimates:

| lower | upper | per-hand gap | 95 % range | chess gap |
|---|---|---:|---|---:|
| `random` | `easy` | +21 | [16, 26] | +289 |
| `easy` | `net-t5.92` | +21 | [16, 26] | +431 |
| `net-t5.92` | `net-t4.47` | +26 | [21, 32] | +357 |
| `net-t4.47` | `net-t3.07` | +46 | [40, 51] | +610 |
| `net-t3.07` | `medium` | +23 | [17, 29] | +19 |
| `medium` | `stage` | +3 | [−4, 10] | +291 |
| `stage` | `expert-old` | +0 | [−6, 7] | −38 |
| `expert-old` | `expert-old-belief` | +2 | [−5, 8] | −26 |
| `expert-old-belief` | `hard` | +0 | [−7, 7] | −49 |
| `hard` | `net-h24` | +12 | [4, 20] | +220 |
| `net-h24` | `net` | +6 | [−4, 16] | +45 |

**The middle is not separated.** `medium`, `stage`, `expert-old`, `expert-old-belief` and
`hard` lie within 6 per-hand Elo of each other and every one of their four gaps has a range
spanning 0: the per-hand fit cannot tell them apart, and the two scales order them differently
(`same_order_on_both_scales` false; chess-style puts `hard` lowest of the four and `stage`
highest, with ranges of about ±110 that all overlap). Only the chess-style scale separates
`medium` from that group (957 vs `hard` 1,135, ranges touching). The two networks separate from
the group (`hard` → `net-h24` +12 [4, 20]; +220 chess) but not from each other (+6 [−4, 16];
+45). So the strict order is a point-estimate order: a ladder that must show distinct rungs has
seven of them (`random`, `easy`, `net-t5.92`, `net-t4.47`, `net-t3.07`/`medium`, `hard`, the
networks). Why the old levels bunch: `defensive`, `value`, `stage` and the PIMC expert all
inherit the same hand-building core and differ in defence, which moves points a hand but rarely
who finishes a hand ahead.

**The app's five levels** (`crates/app-api` today; `ladder.json` `app_levels`): `random` −750
(shown 0), `easy` = `efficiency` −461 (shown 0), `medium` = `defensive` 957, `hard` = `value`
1,135, expert = the hour-24 network 1,355; per-hand 0, 21, 137, 142, 154. The hour-72 network
sits at 1,400. Task 41 picks the final rungs; with this data the natural five are `easy`,
`net-t5.92` (or `net-t4.47`), `medium`, `hard` and a network, since `net-t4.47` → `medium` is a
610-point hole and `stage`, the old experts and `hard` are one rung.

**Where the best bot lands.** On the shared config this game's best bot is at **1,400**, Big 2's
network at 2,888 and its PUCT-2000 at 2,995. Mahjong's luck is larger: a 265-wall session
separates `net` from `random` by 7.2 session standard deviations, where Big 2's separates its
network from random by about 12. The rating is linear in √N (`chess_by_session`, plus the rows
above 400 by that rule):

| session walls | `easy` | `net-t5.92` | `net-t4.47` | `medium` | `hard` | `stage` | `net-h24` | `net` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 | −532 | −208 | 61 | 534 | 668 | 753 | 834 | 868 |
| 265 (config) | −461 | −29 | 328 | 957 | 1,135 | 1,248 | 1,355 | 1,400 |
| 400 | −394 | 135 | 574 | 1,347 | 1,566 | 1,705 | 1,837 | 1,892 |
| 500 | −353 | 240 | 731 | 1,595 | 1,839 | 1,994 | 2,141 | 2,203 |
| 700 | −280 | 422 | 1,002 | 2,024 | 2,314 | 2,497 | 2,671 | 2,744 |
| 800 | −248 | 503 | 1,123 | 2,216 | 2,525 | 2,722 | 2,907 | 2,986 |

A best bot near 3,000 needs about 806-wall sessions in this game. With the zero at 0 instead of
−750 (`chess_with_alt_zero`): `easy` 289, `medium` 1,707, `hard` 1,885, `net` 2,150. A player
who finishes level with a rung over a session sits at that rung's rating, so at 265 walls a
player near 1,500 would be ahead of every bot here, and `easy` and the first probe show as 0.
Session length is Brian's call (inbox, 2026-12-02); the driver takes it as `--session`.

## 5. Luck adjustment and variance

Fifty-nine pairings (`pairings_chess`). The luck term with weight 1 (4 sampled hands of the
hour-72 network a wall) **lowers the variance of the adjusted seat difference on 56 of them**,
median cut 33 % (20-60 % on most tables; over 100 % on `random` and `easy` tables, where
variance is small to begin with), and **raises it on three**: `net` vs `net-h24` +12 % (240
walls), `net` vs `stage` +7 % (60), `net-t1` vs `stage` +13 % (60), each the reference network
itself against a near-equal. Big 2's rule `min(1, 0.25 + R / 4000)` cuts a median 14 % and
raises variance on those three and on `easy` vs `net-h24`, so weight 1 is the better setting
here, as Brian asked.

Why the three rise: the luck estimate is itself a mean of 4 sampled hands, so it carries noise of
about a quarter of a hand's variance (SD about 45 points against a seat difference SD of 85-105).
Subtracting it helps where the true luck correlation is strong (a weak seat's result follows
the deal) and hurts where it is weak (two strong seats already play the deal out alike and most
of the term is the sampling noise). The fix is more samples, not a smaller weight: 16 hands a
wall quarters that noise (its SD to about 22 points) at about 4× the 2.2 thread-hours spent on
luck, 9 thread-hours more over the whole ladder, no GPU; a mixed reference (network + `stage`
samples) would also lower the correlation of the term with the network's own play on the three
tables. Proposed to Brian in the inbox (2026-12-02); the default keeps weight 1 and 4 samples
for the ladder and raises the samples where Task 43's shown rating is fitted.

**Session model.** The session win chance from the normal model against the one drawn from the
walls by bootstrap: mean absolute difference 0.057 over the 59 pairings, largest 0.24 (`expert-
old` vs `net`, 100 walls: model 0.74, drawn 0.95). Eight pairings differ by more than 0.15, all
with 60-100 walls, where a 265-wall session can only be drawn by resampling the same walls, so
the model is the one the fit uses. On the 250-wall pairings the two agree within 0.1 except
`medium` vs `net-t3.07` (0.53 vs 0.76), the coinciding pair.

Files: `runs/p13_ladder/ladder.json`, `ladder.md`, `span.json`, `rungs_stage.json`,
`fit_stage.json`, `timing.json`, `elo_ladder.log` (in the workers clone; produced in checkout
`hk-mahjong-lab-2` by job 624 and copied). No GPU, no paid calls.

## 6. Draw luck: how well the network's value ranks the tiles a draw could have brought

Plan 2026-11-16 Task 40b. Brian, 2026-12-02: "lay out all the possible alternatives to the one
drawn or claimed, and rank them among the possible options"; "we know for big2 that the EV is
not accurate on an absolute sense, but I am unaware of its performance in mahjong, absolute or
relative". The page (`docs/ui.md`, "Draw luck", port 8035) shows every draw of a hand this way;
this section measures it over about 200 draws.

**Two values.** The hour-72 run (`runs/luckless48`) trained its value head with an oracle input
(opponents' hands and the next wall tiles, `oracle_baseline`). The exported `final.mjnn` drops
that input, so its head (**head**, what `leaf=value` search reads) runs without an input it
was trained with. **oracle** is the checkpoint's critic (`final.pt`) with that input, averaged
over 16 re-deals of what is hidden from the drawer (Task 43 plans this critic for the luck term).
Both give the drawer's expected final points after each alternative tile.

**Method** (`experiments/draw_luck_study.py`): hands `HkState(seed)` for seeds 0, 1, ... played
by the raw network at every seat; two wall draws a hand at random. Every alternative tile gets
both values and 32 play-outs (the network at temperature 1 at every seat, everything hidden from
the drawer re-dealt, the same seeds for every alternative). Per draw: Spearman between each value
and the play-out means; pooled over draws: the correlation of (value, play-out mean) pairs, both
centred per draw (only the ranking within a draw counts), the play-outs' own split-half
reliability (Spearman-Brown) and the correlation corrected for it, so that noise in the
reference does not read as an inaccurate value; mean absolute error with its SE.

**Pilot (one draw, hand 4 step 6, 32 play-outs):** head Spearman 0.47, oracle 0.31; the
play-outs' own split-half Spearman 0.23, so 32 play-outs a tile rank the alternatives little
better than chance on their own. Mean |value − play-out| 12.9 (head, bias −11.8) and 8.6
(oracle, bias −3.6) points. One draw says nothing yet; the table below does.

**Result (queue job 633, 2026-12-02, 8 threads).** 200 draws from 100 hands of the raw hour-72 network, 32 play-outs an alternative, oracle critic averaged over 16 re-deals; 1.6 h of wall time.

| draws | value | Spearman, mean | Spearman, median | play-out split-half Spearman | pooled r (centred) | play-out reliability | pooled r corrected | |value - play-out| | ± SE | bias | ± SE | |luck error| | ± SE | play-out SE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all (200) | head (no oracle input) | 0.28 | 0.30 | 0.15 | 0.47 | 0.49 | 0.67 | 16.94 | 1.29 | -15.07 | 1.37 | 6.90 | 0.26 | 7.88 |
| all (200) | oracle critic | 0.29 | 0.33 | 0.15 | 0.49 | 0.49 | 0.69 | 15.05 | 1.20 | -11.75 | 1.34 | 6.83 | 0.25 | 7.88 |
| wall ≥ 60 (97) | head (no oracle input) | 0.30 | 0.32 | 0.12 | 0.38 | 0.31 | 0.69 | 11.08 | 0.68 | -8.22 | 0.89 | 6.94 | 0.24 | 8.32 |
| wall ≥ 60 (97) | oracle critic | 0.34 | 0.37 | 0.12 | 0.39 | 0.31 | 0.71 | 9.84 | 0.58 | -4.56 | 0.89 | 6.89 | 0.24 | 8.32 |
| wall < 60 (103) | head (no oracle input) | 0.25 | 0.28 | 0.17 | 0.52 | 0.62 | 0.66 | 22.46 | 2.29 | -21.52 | 2.36 | 6.86 | 0.44 | 7.48 |
| wall < 60 (103) | oracle critic | 0.25 | 0.27 | 0.17 | 0.54 | 0.62 | 0.69 | 19.96 | 2.17 | -18.52 | 2.26 | 6.78 | 0.44 | 7.48 |

Values in points a hand for the drawer. Spearman is per draw; pooled r is over every (draw, tile)
pair, both centred per draw; "wall" is the tiles left before the draw; |luck error| is
|value luck − play-out luck| per tile; play-out SE is the play-out mean's own standard error.

What it says:

* **Ranking.** Both values rank a draw's alternatives about equally well. The raw per-draw
  Spearman (0.25-0.34) looks weak, but 32 play-outs barely rank the tiles themselves (split-half
  Spearman 0.15, reliability 0.49). Corrected for that noise, the pooled correlation with the
  true play-out value is 0.67 (head) and 0.69 (oracle): each value explains a little under half
  of the real spread between the tiles a draw could have brought. The oracle is ahead on the
  corrected r in every row, by little (0.02-0.03).
* **Luck.** The per-tile luck error (6.8-6.9 points) is smaller than the play-out mean's own SE
  (7.5-8.3): at 32 play-outs a tile it cannot be told apart from the reference's own noise, so
  this study bounds the luck error from above and cannot rank the two values on it. That needs
  several hundred play-outs a tile.
* **Absolute level.** Both values sit below the play-outs: −15.1 ± 1.4 points (head) and
  −11.8 ± 1.3 (oracle) over all draws; −8.2 and −4.6 early in the wall (60 or more tiles left),
  −21.5 and −18.5 late. Luck is a difference within a draw, so this offset cancels there; it
  matters wherever a value is read as expected points (a search leaf, a hint's number). The
  oracle's offset is the smaller one.

Files: `runs/p13_drawluck/summary.md`, `summary.json`, `draws.jsonl`, `draw_luck_study.log`
(in the workers clone; produced by job 633 from the frozen copy `runs/p13_drawluck/pkg`).
No GPU, no paid calls.

## 7. The expert rung and the app's five levels (Task 41)

Plan 2026-11-16 Task 41. Cpu job 893 (`hk-41-top`, slot 2, ended 2026-12-06 07:25, exit 0) rated
Task 39's knee `k2-n64-fast-full` (rung `expert-knee`) against Task 43's eight bots, then played
probe rungs `net-t<tau>` (the hour-72 network at a move temperature) to fill the open levels: 3,900
walls, 15,600 hands, 19 rungs. The job ran on Task 43's first scale (443-wall sessions, luck weight 1).
Brian chose luck weight 2.2 on 2026-12-06 and Task 43c refitted to 411-wall sessions
(`grading-handover.md`), so the table below is the same recorded hands refitted on that scale
(`elo_ladder.py top --refit`, luck weight 2.2, 411 walls, random pinned at -750, 200 bootstrap
resamples). No new games were needed: the refit only reweights the luck terms and rescales the
session. Equal steps are chosen on the refitted ratings, so the targets moved a little (the
443-wall run picked the same four rungs).

| level | rung | setting | rating | shown | 95 % range | target | phone ms a move |
|---|---|---|---:|---:|---|---:|---|
| random | `random` | random | -750 | 0 | pinned | -750 | not measured |
| easy | `net-t6.91` | hour-72 network, temperature 6.91 | 315 | 315 | [78, 612] | 192 | not measured |
| medium | `net-t4.94` | temperature 4.94 | 1,063 | 1,063 | [824, 1,324] | 1,135 | not measured |
| hard | `net-t3.41` | temperature 3.41 | 2,264 | 2,264 | [1,976, 2,599] | 2,077 | not measured |
| expert | `expert-knee` | `netsearch` k2, 64 samples, fast rollouts, belief net | 3,019 | 3,019 | [2,860, 3,237] | 3,019 | 326 (546 at the 95th percentile, Task 39) |

Every rung on this scale (rating, 95 % range): `random` -750; `net-t7.38` -82 [-413, 259]; `easy`
(`efficiency`) -54 [-227, 149]; `net-t6.91` 315 [78, 612]; `net-t7.09` 423 [139, 820]; `net-t4.72` 904
[598, 1,207]; `net-t4.94` 1,063 [824, 1,324]; `net-t4.34` 1,383 [1,106, 1,734]; `net-t4.75` 1,436
[1,181, 1,801]; `net-t3.44` 1,636 [1,372, 1,994]; `net-t3.53` 1,767 [1,528, 2,122]; `net-t3.41` 2,264
[1,976, 2,599]; `hard` (`value`) 2,426 [2,250, 2,690]; `medium` (`defensive`) 2,442 [2,308, 2,697];
`expert-old` 2,707 [2,527, 2,958]; `net-h24` 2,736 [2,479, 3,017]; `net` (hour 72) 2,941 [2,768, 3,168];
`expert` (`k3-n128-fast-full`) 3,008 [2,745, 3,304]; `expert-knee` 3,019 [2,860, 3,237].

What it says:

* The knee (`k2-n64`) and the analysis bot (`k3-n128`) are level within their ranges (3,019 and
  3,008); the knee is the app's `expert`.
* `medium` (2,442) and `hard` (2,426) are level and `easy` (-54) is too close to random, so the three
  middle levels are network temperatures. The steps are about 1,065, 750, 1,200 and 755 points against
  a target of 942: each level is within 190 of its target, and no two neighbouring ranges overlap.
* The probe ratings are noisy (a range of 250-300 points): `net-t4.34` (1,383) sits above
  `net-t4.72` (904) as expected, but `net-t3.44` (1,636) and `net-t3.53` (1,767) sit well below
  `net-t3.41` (2,264). Temperature is therefore not a smooth knob in the middle of the scale;
  the three levels are chosen by measured rating, not by temperature.
* Phone times for the temperature rungs were not measured; they cost one network pass a move like
  the raw network (about 20 ms), well under the expert's 326 ms.

Files: `runs/p13_ladder/top_result.json`, `top.md`, `ladder.json` key `top` (local: `runs/` is not in git),
driver `experiments/elo_ladder.py top [--refit]`.

Hand-over for hk-games (`shared/ratings.json`, `bots.mahjong`), five levels (rating shown to players):
`random` 0 (-750), `easy` `net-t6.91` 315, `medium` `net-t4.94` 1,063, `hard` `net-t3.41` 2,264,
`expert` `k2-n64-fast-full` 3,019; network `runs/luckless48/final.mjnn`; session length 411.

## 8. Ten levels across the ladder (Task 48)

Plan 2026-11-16 Task 48. Brian, 2026-12-08: one level between `easy` and `medium`, three between
`medium` and `hard`, two between `hard` and `expert`, so a level sits about every 250 to 300
points. Cpu job 1221 (`hk-48-ten`, 8 workers, 2026-12-08 19:29 to 23:08) ran
`elo_ladder.py ten` from commit f74b39e: two probe rounds of 50 walls against the three nearest
rungs, then 250 walls on each pair of neighbouring levels. It played 28,800 hands on the same
scale as section 7 (411-wall sessions, luck weight 2.2, random pinned at -750). Measured cost:
3 h 39 min at 8 workers, about 29 thread-hours.

| level | rung | temperature | rating | 95 % range | target | hands |
|---|---|---:|---:|---|---:|---:|
| easy | `net-t6.91` | 6.91 | 194 | [-21, 440] | | 1,800 |
| easy-2 | `net-t5.66` | 5.66 | 678 | [443, 895] | 640 | 2,600 |
| medium | `net-t4.94` | 4.94 | 1,086 | [911, 1,275] | | 3,000 |
| medium-2 | `net-t4.34` | 4.34 | 1,416 | [1,219, 1,669] | 1,345 | 3,000 |
| medium-3 | `net-t3.53` | 3.53 | 1,751 | [1,454, 2,073] | 1,605 | probe rounds only |
| medium-4 | `net-t3.45` | 3.45 | 1,908 | [1,658, 2,203] | 1,865 | 2,400 |
| hard | `net-t3.41` | 3.41 | 2,125 | [1,930, 2,388] | | 3,000 |
| hard-2 | `net-t2.16` | 2.16 | 2,787 | [2,539, 3,090] | 2,431 | 2,800 |
| hard-3 | `net-t1.56` | 1.56 | 2,937 | [2,761, 3,205] | 2,738 | 2,400 |
| expert | `expert-knee` | search | 3,044 | [2,896, 3,262] | | 4,600 |

What it says:

* The driver filled `medium-3` with `net-t3.44`, which rated 1,636 in section 7. Here it rated
  1,902, level with `medium-4` (1,908). The orchestrator chose (2026-12-08, option b) to use
  `net-t3.53` instead: 1,751, already measured, no new matches, but a wide range (about ±310).
* Temperature stays a steep, noisy knob between 3.41 and 3.53: five rungs there rate 1,751 to
  2,125, with ranges of 400-700 points.
* The four old levels moved with the extra games: `easy` 315 → 194, `medium` 1,063 → 1,086,
  `hard` 2,264 → 2,125, `expert` 3,019 → 3,044. Each stays inside its section 7 range.
* Neighbours whose 95 % ranges still overlap: medium/medium-2, medium-2/medium-3,
  medium-3/medium-4, medium-4/hard, hard-2/hard-3, hard-3/expert. Only easy/easy-2,
  easy-2/medium and hard/hard-2 separate cleanly.
* The gap from `hard` (2,125) to `hard-2` (2,787) is about 660 points, the widest step.
  `net-t2.48` (2,339, range ±400) is the candidate if a level is wanted there.

Files: `runs/p13_ladder/ten_result.json`, `ten.md`, `ten.json`, `ladder.json` (local, except
`ladder.json`). App levels: `crates/app-api/engine-settings.json` and `BOT_LEVELS`; the six new
names come after `selfplay`, so the old levels keep their places and their moves.
