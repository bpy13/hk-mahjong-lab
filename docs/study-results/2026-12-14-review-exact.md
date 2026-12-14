# The review's EV, second look (Hong Kong mahjong): no move shown above the network's first choice

Study of 2026-12-14, by the EV research session. It follows `2026-12-13-review-ev.md` and uses
its words and measures. The owner asked on 14 December to investigate the mahjong review
further. Dou Dizhu has its own second look of the same day in its repo.

## Newest: the capped review built into the engine (Task 55, 14 December)

The engine's `review` now cuts each move's EV off at the network's first choice's, so the first
choice is always its best move (`crates/app-api`, `solver::review_from`; a setting of each
review, `cap_first_choice`, on in both). Its multipliers are this study's fit on the 1,974 new
positions, with 512 play-outs to the end: liking 0.107, 4-discard reading 0.779, to the end
0.374; stopped early 0.191 and 1.356; `review-no-value` 0.107 and 0.632. Nothing in hk-games,
`ranked`, the hint or the grade changed.

**The engine's own answers**, every legal move scored (queue jobs 1804 and 1805, rows in
`runs/evgap/t55-review.jsonl` and `t55-review-fresh.jsonl`; today's are Task 51's rows; reports
in `runs/evgap/t55/`). The study's scorer, K = 3, every position:

| positions | measure | `review` today | `review` now |
|---|---|---|---|
| benchmark (856) | share over every legal move | 0.56 [0.43, 0.70] | **0.61 [0.46, 0.76]** |
| | beginner, pair share | 0.56 | **0.63** [0.52, 0.75] |
| | club, pair share | 0.09 | **0.49** [0.14, 0.65] |
| | beginner, true-loss share | 0.55 | 0.59 [0.49, 0.69] |
| | club, true-loss share | 0.14 | 0.19 [0.05, 0.33] |
| fresh (218) | share over every legal move | 0.53 [0.38, 0.68] | **0.61 [0.44, 0.75]** |
| | beginner, pair share | 0.46 | **0.56** [0.42, 0.75] |
| | club, pair share | -0.09 | **0.29** [0.09, 0.54] |
| | beginner, true-loss share | 0.49 | 0.58 [0.46, 0.73] |
| | club, true-loss share | -0.02 | 0.10 [0.03, 0.19] |

The pair-share figures equal this study's forecast (section 4, "By set and by stage") to the
digit. The study's "loss share" is the scorer's pair share (section 2): the stated loss against
the true difference of the same two moves. The true-loss share compares the stated loss with
the human's loss against the truly best move; it rises too, by less. Task 55's gates (every
move and beginner at least today's on both sets; club above today's on both and 0.25 or more on
the 856) were written from the pair share and pass on it (orchestrator's reading, 14 December).
On the true-loss share the club human reaches 0.19 on the 856, under the 0.25 line.

The points lost by the named best move, less the hint's (club, 856): today -0.23 [-0.45, -0.003],
now -0.20 [-0.40, -0.002]; on the fresh set +0.54 and +0.41. Now the named best is the network's
first choice, so its figure equals the network alone's.

**Time** (queue job 1807, `experiments/review_phone_timing.mjs`, SIMD build, Node 22, 60
benchmark positions, on a PC loaded by other jobs; phone = Node x 3, an estimate; data in
`docs/study-results/data/review-timing/simd-review-t55.json`):

| threads | one decision, phone s, median (9 in 10) | a hand of 23, phone s, median (9 in 10) | reviews left at the hand's end |
|---|---|---|---|
| 1 | 7.6 (12.8) | 192 (202) | 11-13 |
| 4 | 2.8 (4.0) | 66 (70) | 0 |
| **6** | **1.8 (5.3)** | **59 (63)** | 0 |

Units: one value read 3.0 ms, one fast-bot choice 17 µs. A hand of 23 on six phone threads takes
about 59 s against 127 s for the shortest hand (estimate; section 7 forecast about 50 s). On one
thread it does not fit.

Not run: the same figures on a new draw of 220 positions (the study chose the cut on the 1,074
positions it is gated on).

## The answer in short

1. **Today's reviews often name a best move that is no better.** A review's best move is its
   best of the network's three first choices and the human's move. Today's hint (`steady`)
   puts a move other than the network's first choice on top in 52 % of decisions, the engine's
   `review` sum in 34 %. Played out from the real hands on 3,048 positions, that other move is
   worth 0.24 points less than the first choice for the hint [-0.78, +0.30] and 0.30 less for
   the sum [-1.01, +0.46]. No reading tested here names a better move than the first choice.
2. **A reading that puts a move ahead of the first choice carries no information at these
   layout counts.** Fitted apart, the part of a reading above the first choice gets a
   multiplier of zero or less. The part below it gets nearly all the weight. The cause is
   noise: play-outs to the end on 256 layouts place a move against the first choice with a
   standard error of 3.8 points, and a club-level human gives up 0.29 points a decision.
3. **The change: show no move above the network's first choice.** A move's EV is the sum's
   difference to the first choice, cut off at zero ("capped"). The first choice is then the
   review's best move. With today's multipliers this alone lifts the club human's loss share
   from 0.07 to 0.40 (+0.33 [+0.17, +0.43]) on 1,074 test positions. No measure gets worse.
4. **With multipliers fitted anew on 1,974 other positions**, at today's phone time: the share
   over every move goes from 0.56 to 0.60, the beginner's loss share from 0.55 to 0.60, the
   second-choice human's from 0.46 to 0.56 and the club human's from 0.07 to 0.41.
5. **With 512 play-outs to the end instead of 256**: 0.61, 0.62, 0.60 and 0.46. A hand's
   review then takes about 50 s on six phone threads against 34 s today (estimates; a hand
   lasts 127 s or more). 1,024 play-outs add little. The hint, which the app's review screen
   grades with today, scores 0.43, 0.44, 0.47 and -0.01 on the same four measures.
6. **The two reduced settings gain as well.** Stopped early (the liking and the 4-discard
   reading): club 0.30. Without a value read (the liking and 1,024 play-outs): club 0.48.
7. **For the owner's open question, which reference names the best move:** with the hint
   naming the best move and the sum sizing the loss, the club human's loss share is 0.14 to
   0.21. With the network's first choice as the best move it is 0.40 to 0.46. The expert
   bot's own rule leaves the first choice in 2 % of decisions and scores as the first choice
   does (0.45). The decision is the owner's; section 6 lists the evidence.
8. **What still limits the review** is the noise of the readings against the small gaps among
   good moves. More layouts help slowly. A club-level share well above 0.5 needs more exact
   readings: follow-up research, not started.

## Words

The words of `2026-12-13-review-ev.md` hold (review, layout, reading, fast bots, liking, sum,
share, walk). Added here:

- **First choice**: the move the network likes most at the decision.
- **Candidates**: the network's three first choices and the human's move. The review values
  these four.
- **`d4/64`**: the fast bots play 4 discards ahead and the value head reads the points, on 64
  layouts. **`end/256`**, **`end/512`**, **`end/1024`**: fast-bot play-outs to the end of the
  hand on that many layouts.
- **Capped**: a move's EV less the first choice's, cut off at zero. No move is shown above
  the first choice.
- **The benchmark's truth**: the two halves of the range-EV benchmark (Task 50), as in the
  13 December note.
- **The exact target**: every legal move played out from the real hands (section 1).
- **Model humans** (13 December note): *beginner*, any legal move alike, 4.4 points lost a
  decision; *second choice*, always the network's second choice, 2.0 points; *club*, the
  liking flattened by a square root, 0.29 points; *expert-like*, the liking itself, 0.19.

## 1. A second truth: play-outs from the real hands

The benchmark values a move by play-outs on layouts from a walk over the hidden tiles. It is
slow, so only 1,074 positions carry it: the 856 of the benchmark and the 218 fresh ones of
Task 51b. Task 51 fitted the multipliers on the same 856 positions it was scored on, and its
best move did not hold on the fresh set. Fitting and testing need separate, larger sets.

**The exact target.** For every position the real deal is one fair draw from all the layouts
that fit what the player has seen. So a play-out from the real hands, with the undrawn wall
shuffled again, is an unbiased reading of a move's true EV. `evgrid`'s source `r16` does this:
16 reshuffles, every legal move, the network at temperature 1 in every seat to the end of the
hand, as the benchmark plays. It needs no walk. It is very noisy: one play-out spreads 44
points.

A review does not see the real hands, so its error does not depend on which fair draw the
real deal was. Three things are therefore unbiased against this target, late positions
included:

- multipliers fitted by least squares;
- the difference in squared error between two reviews over the same pairs of moves;
- the mean points of the moves a rule names.

A share is not: the target's noise does not cancel as the benchmark's two halves do. Shares
are read against the benchmark's truth only.

**The runs** (`experiments/evexact_job.ps1`, queue jobs 1777, 1778 and 1795):

| set | positions | scored | truth | used for |
|---|---|---|---|---|
| new (the benchmark's generator, seed 20261214) | 2,000 | 1,974 | exact target | fitting |
| fresh (Task 51b's positions) | 220 | 218 | benchmark and exact target | test |
| benchmark (Task 50's positions) | 860 | 856 | benchmark and exact target | test |

Positions where a win is legal are left out, as in the 13 December study. Every position
holds, for every legal move: the liking, the 4-discard reading on the app's own layouts, fast-bot
play-outs to the end on 1,024 layouts of the same sampler, the hint's EV (`steady`) and the
exact target. The first 64 layouts give `d4/64`; the first 256 and 512 give the smaller counts
of play-outs. One position costs about 29 PC thread-seconds; the 2,000 new positions took two
hours on eight threads. The three sets have the same make-up by stage of the hand and by
number of legal moves (8.4 to 8.8).

## 2. How a review is scored here

The measures are the 13 December note's, against the benchmark's truth:

- **Share over every legal move**: each move against the first choice.
- **Loss share** for the four model humans: the review calls its best of the candidates the
  best move and states the human's loss against it. 1 is perfect, 0 is as good as stating no
  loss. In `review_measure.py`'s tables this is the **pair share** column (the stated gap
  against the true gap of the same pair), not its column named "loss share" (the stated gap
  against the true loss to the truly best move). Every "loss share" figure in this note is the
  pair share (Task 55 found the mix-up; the newest section gives both columns).
- **Points lost by the move called best**: lower is better.

Two are added:

- **Fixed pairs**: the squared error of the stated difference between the human's move and
  each of the network's three first choices, less today's review's. The pairs do not depend
  on what a review calls best. It is read against both truths.
- **Naming**: how often a review's best of the three first choices is not the first choice,
  and what that move is truly worth against the first choice.

Multipliers are fitted on the 1,974 new positions against the exact target, every legal move
alike, and tested on the other 1,074. Ranges in square brackets are 90 % ranges from drawing
the positions again (2,000 times). A comparison of two reviews is paired: both are scored on
the same drawn positions.

Today's `review` multipliers were fitted on the 856 benchmark positions, which are four
fifths of the test set. So the comparison favours today's review, if anything.

## 3. A move placed ahead of the first choice

**Over 3,048 positions no rule names a better move.** The exact target on all three sets. A
fitted sum uses on each set the multipliers fitted on the other.

| the best move is named by | it is not the first choice | that move against the first choice, points | all decisions, points a decision |
|---|---|---|---|
| hint today (`steady`) | 52 % | -0.24 [-0.78, +0.30] | -0.12 [-0.41, +0.18] |
| `review` today | 34 % | -0.30 [-1.01, +0.46] | -0.10 [-0.36, +0.16] |
| `review-no-value` today | 40 % | -0.13 [-0.80, +0.55] | -0.05 [-0.32, +0.22] |
| sum fitted anew, `end/256` | 32 % | -0.20 [-0.95, +0.59] | -0.06 [-0.31, +0.21] |
| sum fitted anew, `end/512` | 34 % | -0.15 [-0.88, +0.57] | -0.05 [-0.29, +0.20] |
| sum fitted anew, `end/1024` | 33 % | -0.14 [-0.88, +0.58] | -0.05 [-0.29, +0.19] |
| liking and `d4/64` only | 14 % | -0.46 [-1.76, +0.81] | -0.06 [-0.24, +0.12] |
| liking and `end/1024` only | 36 % | -0.11 [-0.81, +0.62] | -0.04 [-0.29, +0.21] |

Every figure is at or below zero and every range holds zero. The benchmark's truth says the
same on the 1,074 test positions: the hint's other move shows a lead of 0.82 points and is
truly 0.14 behind [-0.47, +0.18]; the `review` sum's shows 1.62 and is 0.02 behind
[-0.58, +0.45]. The benchmark agrees that the other move is better in 48 % and 53 % of the
cases: a coin toss.

**The points lost by the named best move swing between sets.** By the benchmark, on the fresh
218 positions the hint's best move gives up 0.02 points a decision, the `review` sum's 0.56
and the first choice 0.42. On the 856 the same three give up 0.41, 0.17 and 0.20. One rule
moves by 0.4 points from set to set, more than any two rules differ. Task 51's two results
fit this: the sum's best move beat the hint's by 0.23 on the 856, where its multipliers were
fitted, and lost 0.54 to it on the fresh set. Over all 3,048 positions the two are level.

**Fitted apart, the lead gets no weight.** Each reading's difference to the first choice is
split into its part above zero and its part below zero, with a multiplier each (fitting set):

| play-outs to the end | `d4/64` above | `d4/64` below | liking | to the end, above | to the end, below |
|---|---|---|---|---|---|
| 256 | -0.39 | 0.94 | 0.06 | -0.02 | 0.34 |
| 512 | -0.39 | 0.84 | 0.05 | -0.05 | 0.41 |
| 1,024 | -0.40 | 0.82 | 0.05 | +0.06 | 0.42 |

A free monotone map of each sum, fitted on the same positions, agrees: its highest level is
0.6 to 0.9 points below the first choice. It never shows a move above it.

**Why: the noise.** The standard error of a move's reading less the first choice's, in points,
over all 3,048 positions:

| reading | median | 9 in 10 under |
|---|---|---|
| `d4/64` | 0.27 | 1.90 |
| `end/256` | 3.81 | 6.44 |
| `end/512` | 2.74 | 4.48 |
| `end/1024` | 1.95 | 3.16 |

The 4-discard reading varies little from layout to layout, but its error is the value head's
own and does not average out. The play-outs to the end have no such bias and much noise.
Against both, a club-level human's whole loss is 0.29 points a decision.

**A lead means something only from about three standard errors.** The network's second and
third choices, grouped by the reading's lead over the first choice in its own standard
errors. The cell is the move's mean true gap to the first choice, with the number of moves.

| reading | truth | lead 0 to 1 | 1 to 2 | 2 to 3 | 3 or more |
|---|---|---|---|---|---|
| `d4/64` | benchmark, test set | -0.39 [-0.77, -0.01] (396) | -0.23 [-0.74, +0.26] (274) | +0.73 [+0.15, +1.27] (94) | +1.20 [+0.42, +2.08] (54) |
| `d4/64` | exact, fitting set | -0.71 [-1.57, +0.14] (702) | +0.80 [-0.33, +1.90] (436) | -1.22 [-3.40, +0.68] (150) | +0.95 [-0.82, +2.79] (108) |
| `end/256` | benchmark, test set | -0.64 [-1.25, -0.13] (514) | -0.28 [-0.73, +0.15] (280) | +0.81 [-0.22, +2.04] (62) | +1.42 [-1.39, +4.17] (13) |
| `end/256` | exact, fitting set | -0.34 [-1.03, +0.36] (978) | -0.71 [-1.85, +0.45] (443) | -1.61 [-3.68, +0.59] (123) | +0.44 [-3.56, +4.42] (25) |
| `end/512` | benchmark, test set | -0.28 [-0.66, +0.06] (491) | -0.09 [-0.45, +0.28] (248) | +0.03 [-0.84, +1.02] (88) | +2.25 [+0.42, +4.17] (26) |
| `end/512` | exact, fitting set | +0.15 [-0.56, +0.90] (892) | -1.05 [-2.15, +0.04] (445) | -0.11 [-2.22, +1.91] (137) | +0.48 [-3.25, +4.16] (51) |
| `end/1024` | benchmark, test set | -0.30 [-0.61, +0.02] (441) | +0.21 [-0.16, +0.58] (233) | -0.16 [-0.77, +0.44] (99) | +1.54 [+0.22, +3.06] (60) |
| `end/1024` | exact, fitting set | -0.18 [-0.97, +0.60] (827) | -0.86 [-1.97, +0.25] (419) | -0.10 [-2.08, +1.88] (164) | +0.36 [-1.98, +2.68] (97) |

Under three standard errors a lead says nothing. From three it may be real: the benchmark
shows +1.2 to +2.3 points, the exact target +0.4 to +1.0 with ranges through zero. Such leads
are rare: 1 to 3 % of the second and third choices. The engine's playing bots already follow
this idea: they leave the network's move only for a move two standard errors ahead
(`NetAnalysis::choose`). The hint and the review rank by the mean alone.

## 4. The capped review

The review's EV of a move m, less the first choice f:

    capped(m) = min(0, a x ln(liking(m) / liking(f)) + b x (d4(m) - d4(f)) + c x (end(m) - end(f)))

The first choice shows 0 and is the best move. A move the sum would place ahead shows 0 too.

**Multipliers** (least squares on the 1,974 new positions, every legal move alike):

| setting | liking (a) | 4-discard reading (b) | to the end (c) | today in the engine |
|---|---|---|---|---|
| `d4/64` + `end/256` | 0.126 | 0.886 | 0.298 | 0.126, 0.342, 0.380 |
| `d4/64` + `end/512` | 0.107 | 0.779 | 0.374 | (none) |
| `d4/64` + `end/1024` | 0.098 | 0.738 | 0.412 | (none) |
| stopped early: `d4/64` | 0.191 | 1.356 | (none) | 0.208, 0.753 |
| no value read: `end/1024` | 0.107 | (none) | 0.632 | 0.078, 0.626 |

The 4-discard reading gets far more weight than in Task 51's fit, and the play-outs to the end
less. Task 51 fitted on the benchmark's halves with each move counted as often as a club
human plays it; section 5 gives that weighting on the new positions.

**All 1,074 test positions, the benchmark's truth.** Share over every legal move, then the loss
share of each model human.

| review | every move | beginner | second choice | club | expert-like |
|---|---|---|---|---|---|
| hint today (`steady`) | 0.43 [0.34, 0.52] | 0.44 [0.36, 0.52] | 0.47 | -0.01 [-0.18, 0.14] | -0.22 |
| `review` today | 0.56 [0.44, 0.67] | 0.55 [0.45, 0.64] | 0.46 [0.31, 0.60] | 0.07 [-0.08, 0.24] | -0.10 |
| `review` today, capped | 0.56 | 0.56 | 0.50 | 0.40 [0.16, 0.52] | 0.20 |
| fitted anew, `end/256`, not capped | 0.59 | 0.59 | 0.54 | 0.05 [-0.24, 0.27] | -0.29 |
| **fitted anew, `end/256`, capped** | 0.60 [0.48, 0.71] | 0.60 [0.50, 0.70] | 0.56 [0.40, 0.69] | 0.41 [0.10, 0.57] | 0.14 |
| **fitted anew, `end/512`, capped** | 0.61 [0.49, 0.73] | 0.62 [0.52, 0.72] | 0.60 [0.46, 0.72] | 0.46 [0.17, 0.61] | 0.20 |
| fitted anew, `end/1024`, capped | 0.61 [0.49, 0.74] | 0.62 [0.52, 0.72] | 0.61 [0.47, 0.73] | 0.48 [0.20, 0.63] | 0.26 |
| stopped early, capped | 0.53 | 0.54 | 0.51 | 0.30 [-0.05, 0.48] | -0.05 |
| no value read, capped | 0.57 | 0.58 | 0.56 | 0.48 [0.22, 0.62] | 0.29 |

The expert-like column is unsteady (the capped `end/512` row: 0.20 [-0.38, 0.49]): that human
gives up 0.19 points a decision, too little for 1,074 positions to resolve.

**One review less another, paired** (the same drawn positions for both):

| comparison | every move | beginner | second choice | club |
|---|---|---|---|---|
| `review` today capped, less `review` today | +0.003 [+0.001, +0.006] | +0.013 [-0.007, +0.040] | +0.038 [-0.011, +0.118] | +0.330 [+0.168, +0.430] |
| fitted anew (`end/256`) capped, less `review` today capped | +0.036 [+0.021, +0.050] | +0.041 [+0.025, +0.056] | +0.055 [+0.016, +0.085] | +0.013 [-0.088, +0.066] |
| fitted anew (`end/256`) capped, less `review` today | +0.039 | +0.053 [+0.028, +0.085] | +0.093 [+0.027, +0.170] | +0.343 [+0.130, +0.463] |
| fitted anew (`end/512`) capped, less `review` today | +0.053 | +0.075 [+0.043, +0.111] | +0.139 [+0.061, +0.211] | +0.390 [+0.188, +0.504] |
| `end/512` capped, less `end/256` capped | +0.014 [+0.005, +0.025] | +0.021 [+0.006, +0.039] | +0.046 [+0.007, +0.084] | +0.047 [+0.012, +0.083] |
| `end/1024` capped, less `end/512` capped | +0.005 [+0.000, +0.010] | +0.002 [-0.003, +0.008] | +0.009 [-0.003, +0.023] | +0.024 [+0.006, +0.049] |
| stopped early capped, less `end/256` capped | -0.064 [-0.089, -0.042] | -0.059 [-0.083, -0.035] | -0.048 [-0.100, +0.002] | -0.108 [-0.204, -0.018] |
| no value read capped, less `end/256` capped | -0.024 [-0.049, -0.000] | -0.016 [-0.049, +0.016] | -0.000 [-0.086, +0.068] | +0.073 [-0.016, +0.193] |

The cap gives the club human's gain. The new multipliers give the gain over every move, for
the beginner and for the second-choice human. Doubling the play-outs to 512 adds a little to
every measure; doubling again adds less.

**Fixed pairs: squared error less today's review's**, points squared; below zero is better.

| review | beginner, benchmark | club, benchmark | beginner, exact target | club, exact target |
|---|---|---|---|---|
| hint today (`steady`) | +13.1 [+9.3, +17.0] | +4.9 [+0.9, +9.1] | +14.5 [+9.3, +19.8] | +7.4 [+2.3, +12.9] |
| `review` today, capped | +0.5 [+0.1, +1.0] | -0.4 [-0.8, -0.0] | +0.4 [-0.5, +1.2] | -0.4 [-1.4, +0.5] |
| fitted anew, `end/256`, capped | -4.0 [-6.0, -2.2] | -3.1 [-5.2, -1.0] | -2.7 [-5.9, +0.1] | -2.1 [-5.8, +1.7] |
| fitted anew, `end/512`, capped | -6.7 [-10.6, -3.7] | -5.6 [-9.6, -2.4] | -5.7 [-10.6, -1.8] | -4.8 [-10.0, -0.2] |
| fitted anew, `end/1024`, capped | -6.8 [-10.4, -3.9] | -5.8 [-9.7, -2.5] | -5.2 [-9.9, -1.3] | -4.4 [-9.7, +0.1] |
| stopped early, capped | +3.3 [-0.2, +6.5] | +1.7 [-2.0, +5.1] | +5.3 [-0.2, +10.5] | +2.9 [-3.5, +9.4] |
| no value read, capped | -2.7 [-6.6, +0.7] | -3.1 [-7.3, +0.5] | -2.7 [-7.6, +1.9] | -3.0 [-8.1, +1.5] |

Both truths agree on the order. The cap alone barely moves this measure: its gain lies in
which move is called best, not in the sizes. The new multipliers improve the sizes.

**By set and by stage** (`review` today, then fitted anew and capped):

| positions | measure | `review` today | `end/256` | `end/512` | `end/1024` |
|---|---|---|---|---|---|
| fresh (218) | every move | 0.53 | 0.58 | 0.61 | 0.60 |
| | beginner | 0.46 | 0.49 | 0.56 | 0.55 |
| | club | -0.09 | 0.18 | 0.29 | 0.26 |
| benchmark (856) | every move | 0.56 | 0.60 | 0.61 | 0.62 |
| | beginner | 0.57 | 0.62 | 0.63 | 0.64 |
| | club | 0.09 | 0.46 | 0.49 | 0.53 |
| before the 48th discard (861) | every move | 0.67 | 0.73 | 0.74 | 0.75 |
| | beginner | 0.69 | 0.73 | 0.75 | 0.76 |
| | club | 0.05 | 0.54 | 0.56 | 0.59 |
| from the 48th discard (213) | every move | 0.38 | 0.40 | 0.41 | 0.41 |
| | beginner | 0.38 | 0.43 | 0.46 | 0.45 |
| | club | 0.07 | 0.25 | 0.32 | 0.34 |

The club human's gain over today's review holds on each part: +0.27 [+0.07, +0.69] on the
fresh set and +0.37 [+0.08, +0.50] on the benchmark set (`end/256`); +0.49 [+0.30, +0.78]
before the 48th discard and +0.17 [-0.31, +0.41] from it. Today's multipliers with the cap
alone gain +0.20 [+0.02, +0.60] on the fresh set and +0.37 [+0.17, +0.47] on the benchmark
set. From the 48th discard the benchmark's truth is a floor (13 December note, section 2), so
the late figures understate every review.

## 5. Other forms tried

All were fitted on the new positions and scored on the same 1,074 as section 4.

- **Only the parts below the first choice** ("behind"), **a multiplier for each sign**, and
  **a monotone map of the sum**: level with the capped sum. With the three full settings
  they differ from it by 0.01 at most on the shares and by 0.03 at most on the club human's
  loss share; with the two reduced settings by 0.02 at most. Paired at `end/256`, "behind"
  less the cap: every move +0.006 [+0.002, +0.012], club -0.000 [-0.033, +0.017]. The plain
  cap is the simplest of them, so it is the one proposed.
- **Multipliers fitted with each move counted as often as a club human plays it** (Task 51's
  weighting; for `end/512`: liking 0.206, `d4/64` 0.396, to the end 0.270). Not capped:
  every move 0.54, beginner 0.55, second choice 0.50, club 0.33. Capped: 0.54, 0.54, 0.50 and
  0.39. Both are below the plain capped sum on every measure (every move -0.069
  [-0.090, -0.049]).
- **The club-weighted sum names the best move and the capped sum sizes the loss.** On the test
  set the named move gave up 0.12 points a decision less [-0.21, -0.03], but the club human's
  loss share fell by 0.05 [-0.10, -0.00]. On the fitting set the same rule's other moves are
  0.7 to 1.2 points worse than the first choice, and over all 3,048 positions its best move
  is level with the first choice (-0.08 [-0.31, +0.16]). The test-set gain was chance.

## 6. Which reference names the best move

This is the owner's open question (`docs/inbox.md`). The measurements, all 1,074 test positions:

| the best move is named by | the loss is sized by | beginner | second choice | club |
|---|---|---|---|---|
| the sum itself (`review` today) | today's sum | 0.55 | 0.46 | 0.07 [-0.08, 0.24] |
| the hint (`steady`) | today's sum | 0.55 | 0.51 | 0.14 [-0.01, 0.29] |
| the hint (`steady`) | sum fitted anew, `end/512`, capped | 0.60 | 0.61 | 0.21 [0.06, 0.39] |
| the network's first choice | today's sum, capped | 0.56 | 0.50 | 0.40 [0.16, 0.52] |
| the network's first choice | sum fitted anew, `end/512`, capped | 0.62 | 0.60 | 0.46 [0.17, 0.61] |
| the expert bot's own rule (rebuilt, see below) | sum fitted anew, `end/512`, capped | 0.62 | 0.60 | 0.45 [0.16, 0.61] |
| the better of the expert bot's two moves by the mean | sum fitted anew, `end/512`, capped | 0.61 | 0.64 | 0.26 [0.08, 0.43] |

"The hint names" means: the best move is the candidate the hint values highest, and the
human's loss is the sum's difference to it, never below zero. Paired against the first choice
as the best move (same sum, `end/512`): beginner -0.02 [-0.04, +0.00], second choice
+0.01 [-0.03, +0.05], club -0.25 [-0.33, -0.08].

- The hint's best move is not the first choice in 52 to 54 % of decisions, and that move is
  truly no better (section 3). The human's loss is then measured from a move that is not
  the best one.
- The points the named best move gives up do not separate the three: 0.32 for the hint, 0.25
  for the sum and 0.25 for the first choice, with the hint 0.08 above the first choice
  [-0.11, +0.26].
- **The expert bot's own move as the best move.** The expert bot scores the network's two
  first choices by play-outs to the end on 64 layouts. It leaves the first choice only when
  the second leads by more than two standard errors (`"z": 2.0` of the `expert` search in
  `crates/app-api/engine-settings.json`). The stored records hold no standard errors, so the
  rule was rebuilt here on the first 64 layouts of each position: the same sampler, not the
  engine's own draw. It leaves the first choice in 2.0 % of decisions (62 of 3,048). The
  move it then plays is worth +0.59 points against the first choice by the exact target
  [-2.22, +3.45] and +0.13 by the benchmark [-0.97, +1.19]. As the namer it is level with
  the first choice: club -0.004 [-0.023, +0.008], paired.
- **Task 54 read the expert bot as the better of its two moves by the mean**, without the
  two-standard-error rule. That pick leaves the first choice in 46 % of decisions, and the
  move is worth 0.49 points less [-1.11, +0.12] (exact target, 3,048 positions). As the namer
  it costs the club human 0.19 of loss share [-0.28, -0.05]. So Task 54's 0.33 points a
  decision [0.13, 0.53], against the first choice's 0.25 [0.05, 0.44], is that pick's figure.
  The live bot plays the first choice in 98 % of decisions, so its own figure should lie
  next to the first choice's. Task 56 in the plan scores the live rule in the engine.
- In real matches the search bots do beat the plain network: by 0.82 points a hand for the
  expert bot and 1.34 for the stronger search (`docs/inbox.md`, Task 39). That is 0.04 to
  0.06 points a decision, far below what 1,074 or 3,048 positions can show (about 0.2 to 0.3
  either way). So the truly best move is sometimes another one. None of the readings here
  finds it reliably; the bots find a little of it by waiting for a two-standard-error lead
  (here +0.01 points a decision [-0.05, +0.07] by the exact target: too little to show).
- Both truths value a move by the plain network's own play afterwards, at temperature 1.

## 7. Time on a phone

Nothing here ran on a phone. The figures scale Task 53's table (SIMD build, Node time x 3,
`2026-12-13-review-ev.md`): the value reads stay as they are and the play-outs grow with their
number. Today's review costs 2.6 thread-seconds of value reads and 2.4 of play-outs a decision.

| setting | thread-seconds a decision | a hand of 23 decisions, six threads | four threads |
|---|---|---|---|
| today: `d4/64` + `end/256` (Task 53, timed in Node) | 5.0 | 34 s | 43 s |
| `d4/64` + `end/512` (estimate) | 7.4 | about 50 s | about 62 s |
| `d4/64` + `end/1024` (estimate) | 12.2 | about 80 s | about 100 s |
| no value read: `end/1024` (Task 53, timed in Node) | 9.8 | 60 s | 77 s |

A hand lasts 127 s or more. The cap costs nothing. `end/512` fits on four and six threads with
room. `end/1024` is tight on four threads and gains little. On one thread only today's setting
fits (121 s).

## 8. For the workers

Task 55 of `docs/plans/2026-11-16-self-play-network.md`:

1. In `solver::review_from`, cut each move's EV off at the first choice's. Equal EVs keep the
   network's order, so the first choice is the best move.
2. New multipliers in `engine-settings.json`: `review` with 512 play-outs to the end
   (liking 0.107, 4-discard reading 0.779, to the end 0.374); stopped early 0.191 and 1.356;
   `review-no-value` 0.107 and 0.632.
3. Time the new `review` with Task 53's script.
4. Score the engine's own answers on the 856 and the 218 positions against this note.

The app's review screen grades each decision with the hint (`steady`) today. It does not
read the engine's `review` yet, and nothing in hk-games changes here.

## 9. Limits

- **The form was chosen on the test positions.** About 60 forms were scored on the 1,074
  positions, and the cap was picked there. Its multipliers were not: they come from the 1,974
  new positions. The cap's gain shows on the fresh and the benchmark positions apart, before
  and after the 48th discard, and with today's multipliers. The fitting set says the same in
  another way (section 3: the lead gets no weight). A new draw with the benchmark's truth
  would test it once more.
- **The human is modelled, not recorded**, as in the 13 December note.
- **From the 48th discard the benchmark's truth is a floor.** Late shares understate every
  review. The exact target has no such limit but gives no share.
- **Both truths use the plain network's play after the move.** A move that is better only
  under the search bots' play is not seen.
- **The expert bot's rule was rebuilt from the stored layouts** (section 6), not run in the
  engine. Its 2 % rests on the same sampler and the engine's own formula.
- **The expert-like human's share is unsteady**, and so are the points lost by the named best
  move (section 3). Neither is used to rank the reviews.
- **Mistakes missed and good moves blamed** (13 December note) were not computed here.
- **The 4-discard reading on 128 layouts** was not tested again.
- **Phone times are estimates.** No review has run on a phone.

## 10. Files

- `experiments/evexact_job.ps1`: the runs as a queue job (new positions, the readings and the
  exact target). Its header gives the commands.
- `crates/evcheck/src/bin/evgrid.rs`: two options for these runs. `read_layouts=N` reads the
  depths in the first N layouts only, the others are played to the end. `net_belief=0` keeps
  the network's play-outs out of the app's layouts. Every record now holds `model_logp`, the
  liking.
- The scorers are in the Dou Dizhu repo, `scripts/analysis/ev-gap/`: `mj_exact.py` (loading,
  the benchmark's halves, the measures' base), `mj_exact_first.py` (sections 3 to 6: the fits
  and every table), `mj_exact_naming.py` (section 3: standard errors, leads and the pooled
  naming table), `mj_exact_expert.py` (section 6: the expert bot's rule as the namer),
  `mj_exact_fit.py` and `mj_exact_truths.py` (earlier steps: fits by fold, the two truths
  side by side).
- Results (not in git): `runs/evgap/x4-new`, `x4-fresh`, `x4-bench`; positions of the new set
  in `runs/evgap/x4-positions.jsonl`; the frozen build `runs/evgap/evgrid-x4.exe`.

To run the tables again, from the Dou Dizhu checkout's `scripts/analysis/ev-gap` (Python with
numpy; `R` is this repo's `runs` folder):

    python mj_exact_first.py R/evgap/x4-new R/evgap/x4-fresh,R/evgap/x4-bench --bench "x4-fresh=R/evcheck/fresh,x4-bench=R/evcheck/main;R/evcheck/big"
    python mj_exact_naming.py R/evgap/x4-new R/evgap/x4-fresh,R/evgap/x4-bench --bench "x4-fresh=R/evcheck/fresh,x4-bench=R/evcheck/main;R/evcheck/big"

Each takes under a minute. `mj_exact_expert.py` takes the same arguments.
