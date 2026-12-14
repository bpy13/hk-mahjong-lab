# How accurate are the app's EVs? The range-EV check (2026-12-12)

Plan 2026-11-16 Task 50. The owner, 2026-12-12: "consider starting the mahjong one please" (the
EV work done for Dou Dizhu and Big 2). His goal (2026-12-09): an accurate EV for every move at a
reasonable time, the best bot choosing the moves; "the metric should be EV differences for the
designated moves, not the best move".

## Summary (one screen)

We took 856 real decisions from network self-play. For each one, a slow, careful benchmark worked
out what every legal move is really worth: 256 guesses of the hidden tiles, weighted by how well
each guess explains what the other players did, each move played to the end of the hand by the
network at every seat. The benchmark's own error is about 3.9 points a move. Every figure below
has that error removed (two independent halves of the benchmark, multiplied).

| EV the app shows or could show | Error a move (points) | Share of the listed moves' differences right | EV lost by its best move (points a decision) | Phone time a decision (est.) |
|---|---:|---:|---:|---:|
| **Hint, review and grade today: steady search `k3-n64-fast-d4`** | **12.9** | **0.42** (0.27 to 0.59) | **0.24 ± 0.16** | **4.4 s** (9.7 s p95) |
| Expert level's search `k2-n64-fast-full` | 13.1 | -0.40 (-1.04 to -0.05) | 0.42 ± 0.18 | 0.6 s |
| One-round look-ahead, distilled value head | 13.1 | 0.42 (0.29 to 0.56) | 0.18 ± 0.16 | 2.1 s |
| One-round look-ahead, the network's own value head | 12.8 | 0.35 (0.22 to 0.50) | 0.22 ± 0.16 | 2.1 s |
| One play-out a move | 47.6 | far below 0 (-34) | 1.15 ± 0.23 | 6.1 s |

"Share right" is the owner's measure: take the differences between the moves the hint lists
(each against the estimator's own top move). 1 means every difference is right; 0 means no
better than calling all listed moves equal; below 0 means worse than that.

In plain words:

1. **The hint's numbers are off by about 13 points a move, and that error is almost all
   systematic.** Seed-to-seed noise is only 1.4 points; the rest (12.8) would stay with any number
   of samples. The hint also reads moves too high: by 6 points on average, 3.5 points on the move
   it names first.
2. **It gets 42 % of the differences between its listed moves right.** Worse for the dealer
   (0.34) than for the others (0.49), and worst late in the hand (early 0.48, middle 0.57, late
   0.30, after the 48th discard).
3. **Its choice of move is good even where its numbers are not.** Its top move gives up 0.24
   points a decision against the benchmark's best; 1.45 late in the hand.
4. **The expert search cannot be used to show EVs.** Its play-outs to the end of the hand add
   7.6 points of seed noise, so its differences are worse than calling the moves equal.
5. **A cheaper search does as well as the hint's.** Look one round ahead and read the distilled
   value head there: the same share (0.42), the same error, half the phone time (2.1 s against
   4.4 s). The network's own (pre-distillation) head is a little worse (0.35).
6. **One play-out says nothing about a single move** (error 48 points), as in Dou Dizhu.
7. **What the numbers point to.** All four searches miss by about the same 13 points in the same
   places. They share two parts: the guess of the hidden tiles (the belief model, which reads a
   ready hand at 14 % where such hands are ready 48 % of the time, an open inbox item) and
   play-outs by fast bots instead of the network. More samples cannot fix either. A cheap run
   can tell which part causes the miss (section 5).

Note that the plan line named `k2-n64-fast-full` as the hint's search. Since Task 46f (the owner,
2026-12-07: "any EV related task must use steady") the hint, review and grade run the steady search
`k3-n64-fast-d4`; `k2-n64-fast-full` plays the expert level only. Both are scored above.

## 1. The benchmark

Built on 2026-12-10 by the Dou Dizhu diagnosis session (branch `ev-range-check`, merged into main
by this task; crate `crates/evcheck`, script `experiments/ev_range_check.py`).

* **Positions.** 1,000 decisions from self-play of the app's network (hour 72 with the distilled
  value head, `runs/p13_distill/value-distilled.mjnn`), one a hand, 20 % of them call decisions.
  This study uses positions 0-859: 60 of the "big" run and 800 of the "main" run. The 4 with a
  legal win are left out (a win is always right), leaving 856.
* **Layouts.** The hidden tiles (opponents' hands and the wall) are guessed by a Metropolis walk
  whose weight is how likely the other players' actual moves were under the network, given that
  guess. Two independent walks (the halves) of 128 kept layouts each (burn-in 3,000 or 10,000
  steps, 100 steps between kept layouts). The big run kept 512 a half; the study cuts it to the
  first 128 so every position has the same benchmark.
* **Play-outs.** On each layout every legal move is played to the end of the hand by the network
  at temperature 1 at all four seats, with the same random numbers for every move (paired).
* **Its own error.** A move's EV: 3.9 points standard error (half against half), 2.9 from the
  spread. One play-out has a spread of 44 points. The two halves are independent, so for any
  estimate x the mean of (half 1 − x)(half 2 − x) measures the squared error of x with no
  benchmark noise left in. Every error and share here is corrected that way.
* **Honesty check** (big run, 60 positions, 512 layouts a half): the first 128 layouts against the
  other 384 differ by z RMS 1.26 (1.0 if the stated errors were exact): the benchmark's stated
  error is about a quarter too small, so treat its ranges as a little narrow.
* **Cost.** Main run 5.7 h on 12 threads (queue, 2026-12-11), big run 1.7 h.

The 2026-12-10 report step crashed (`IndexError` in `subset`): it ran on the big run's folder
before the run had written a position. The labels were complete. This task made `subset` handle
an empty run (test `test_subset_on_a_run_with_no_positions_yet`, which failed with the same
`IndexError` before the fix) and re-ran only the report steps. Nothing was re-labelled.

## 2. What was scored

| Name | What it is | Where it shows |
|---|---|---|
| steady | `k3-n64-fast-d4`: the network's 3 best moves (all legal moves forced in here), 64 belief-sampled deals, fast bots play 4 discards, then the distilled value head | Hint, review, grade, puzzles |
| expert | `k2-n64-fast-full`: 2 moves (all forced in here), 64 deals, fast bots to the end of the hand | Expert level's moves |
| look_distilled | 3 moves (all forced in), 32 deals, fast bots until the player's next decision, then the distilled value head | Could show |
| look_old | The same with the hour-72 network's own value head (`runs/luckless48/final.mjnn`) | Could show |
| playout | One layout of the benchmark's first half, every move played out once by the network | Could show |
| distilled / own head, position value | The value head's number for the whole position, against the benchmark EV of the network's move (weighted by its move probabilities) | Draw-luck page |

Seeds: steady 8 (from the labels), expert and look-aheads 2, play-out 8 layouts. Each estimator's
top move is its own best of the hint's listed moves, so every estimator is judged on the same
moves. Times: one plain decision (no move forced in) on one thread, measured during the scoring job
on 12 busy threads; phone = native × the Node/native factor of the same kind of work × 3
(full play-outs 1.16, value-head leaf 3.09, network calls 3.7; `expert-search-budget.md` §2,
`value-distill.md` §5). Estimates, not measured on a phone.

## 3. Results

### EV error a move, every legal move (points)

| EV | Error | systematic | seed noise | bias (reads too high by) |
|---|---:|---:|---:|---:|
| steady | 12.88 | 12.80 | 1.44 | 5.96 |
| expert | 13.07 | 10.64 | 7.59 | 4.03 |
| look_distilled | 13.06 | 13.01 | 1.17 | 6.26 |
| look_old | 12.75 | 12.70 | 1.15 | 3.20 |
| playout | 47.59 | 5.74 | 47.24 | 0.06 |

The position value: distilled head error 13.96, reads 3.53 ± 0.49 too high; the network's own
head 15.28, -0.65 ± 0.55.

### Share of the differences right, the moves the app lists (95 % range)

| Positions | n | steady | expert | look_distilled | look_old |
|---|---:|---:|---:|---:|---:|
| all | 856 | 0.42 (0.27 to 0.59) | -0.40 (-1.04 to -0.05) | 0.42 (0.29 to 0.56) | 0.35 (0.22 to 0.50) |
| dealer | 218 | 0.34 (0.15 to 0.72) | -0.08 (-1.38 to 0.26) | 0.36 (0.17 to 0.68) | 0.27 (0.11 to 0.59) |
| not dealer | 638 | 0.49 (0.34 to 0.60) | -0.65 (-1.65 to -0.12) | 0.47 (0.34 to 0.56) | 0.42 (0.27 to 0.54) |
| early (0-23 discards) | 354 | 0.48 (0.28 to 0.73) | -5.92 (-34.88 to -2.14) | 0.53 (0.31 to 0.78) | 0.35 (-0.01 to 0.51) |
| middle (24-47) | 332 | 0.57 (0.42 to 0.70) | -0.15 (-1.16 to 0.25) | 0.56 (0.41 to 0.70) | 0.45 (0.30 to 0.61) |
| late (48+) | 170 | 0.30 (0.11 to 0.58) | -0.02 (-0.87 to 0.30) | 0.29 (0.15 to 0.49) | 0.27 (0.09 to 0.53) |
| turn decisions | 724 | 0.43 (0.26 to 0.62) | -0.35 (-1.11 to 0.04) | 0.42 (0.27 to 0.59) | 0.36 (0.20 to 0.55) |
| call decisions | 132 | 0.39 (0.13 to 0.54) | -0.66 (-3.14 to -0.02) | 0.43 (0.28 to 0.49) | 0.31 (0.15 to 0.36) |

Over every legal move the shares are close: steady 0.42 (0.31 to 0.55), expert -0.52, look_distilled
0.42, look_old 0.32. In the first 12 discards the listed moves are nearly equal (their true
differences are about 1.2 points RMS), so the early ranges are wide.

### EV lost by the estimator's top move (points a decision)

| Positions | steady | expert | look_distilled | look_old | playout |
|---|---:|---:|---:|---:|---:|
| all | 0.24 ± 0.16 | 0.42 ± 0.18 | 0.18 ± 0.16 | 0.22 ± 0.16 | 1.15 ± 0.23 |
| dealer | 0.67 ± 0.39 | 0.69 ± 0.39 | 0.37 ± 0.34 | 0.62 ± 0.37 | 1.32 ± 0.54 |
| not dealer | 0.09 ± 0.16 | 0.33 ± 0.21 | 0.12 ± 0.17 | 0.08 ± 0.17 | 1.09 ± 0.25 |
| early | -0.53 ± 0.19 | -0.57 ± 0.19 | -0.63 ± 0.19 | -0.49 ± 0.20 | -0.10 ± 0.33 |
| middle | 0.44 ± 0.25 | 0.97 ± 0.30 | 0.54 ± 0.26 | 0.47 ± 0.27 | 1.77 ± 0.37 |
| late | 1.45 ± 0.44 | 1.42 ± 0.59 | 1.19 ± 0.43 | 1.18 ± 0.42 | 2.54 ± 0.59 |

One benchmark half picks the best move and the other values it, so luck in the benchmark does not
flatter its own pick. Below zero early means the estimator's pick is better than what one noisy
benchmark half picks.

### EV error a move by group (points)

| Positions | steady | expert | look_distilled | look_old | playout |
|---|---:|---:|---:|---:|---:|
| dealer | 15.94 | 16.40 | 16.00 | 16.26 | 52.30 |
| not dealer | 11.62 | 11.68 | 11.86 | 11.28 | 45.83 |
| early | 9.11 | 10.07 | 9.12 | 8.68 | 50.10 |
| middle | 13.68 | 12.65 | 13.78 | 13.60 | 45.67 |
| late | 19.99 | 20.97 | 20.61 | 20.22 | 43.21 |

### Time a decision (one thread, ms)

| EV | native median | native p95 | phone median (est.) | phone p95 (est.) |
|---|---:|---:|---:|---:|
| steady | 471 | 1,051 | 4,363 | 9,745 |
| expert | 177 | 367 | 617 | 1,277 |
| look_distilled | 228 | 529 | 2,116 | 4,902 |
| look_old | 231 | 516 | 2,144 | 4,786 |
| playout (every move once) | 554 | 1,538 | 6,149 | 17,072 |
| value of the position | 1.9 | 3.1 | 21 | 35 |

The steady estimate fits the 2026-12-07 Node measurement (1.4 s, so 4-7 s on a phone).

## 4. Compared with Dou Dizhu

Dou Dizhu's 64-deal search scored a share of 0.44 on its listed moves and its EV network about 0
(`doudizhu/docs/study-results/2026-12-09-ev-network-diagnosis.md`). Retraining that network on
range-EV labels moved its EV error from 1.15 to 1.06 stakes and its listed-move share not at all
(-0.05 to -0.02). Mahjong's steady search is at the same place as Dou Dizhu's search (0.42).

## 5. What to do next (inbox question, 2026-12-12)

The question in `docs/inbox.md` asks the owner to choose. The worker's pick is to find the cause
first: run the steady search on the benchmark's own layouts (the right deals instead of the belief
model's guesses), and once with the network instead of fast bots in the play-outs. That splits the
13 points into "wrong deals" and "wrong play-outs". About 2-4 thread-hours on the cpu lane, no GPU.

## 6. The benchmark's own validation by stage, and a caution from the 48th discard (2026-12-13)

Plan 2026-11-16 Task 52. Added after the review EV study
(`2026-12-13-review-ev.md`, section 2) found that the benchmark follows the real hands late in
the hand.

**The stored validation.** Task 50 ran `evcheck validate` twice and stored the figures without a
write-up: `runs/evcheck/val-sampler.json` (64 positions, log weights only) and `val-ev.json` (40
positions, with EVs). Each ran the plain walk (it starts at the real layout) beside a cold walk:
6,000 free steps with the weights off, then 20,000 steps with them on, then the kept layouts. A
walk that covers the range forgets its start, so the cold walk should end level with the plain
one. By stage (`experiments/evgap-late/validation.py`):

| run | discards | positions | log weight of the real layout | of the plain walk's layouts | of the cold walk's | rank of the real layout among the plain walk's layouts | among the cold walk's | cold EVs off the plain ones, beyond noise (points a move) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val-sampler | 0-11 | 20 | -1.3 | -1.2 | -1.2 | 0.49 | 0.49 | |
| | 12-23 | 11 | -3.5 | -3.6 | -8.3 | 0.52 | 0.66 | |
| | 24-35 | 11 | -5.5 | -5.3 | -10.9 | 0.41 | 0.86 | |
| | 36-47 | 11 | -6.1 | -7.2 | -26.5 | 0.57 | 1.00 | |
| | 48+ | 11 | -10.2 | -10.3 | -32.2 | 0.46 | 0.91 | |
| val-ev | 0-11 | 1 | -4.1 | -1.0 | -2.3 | 0.05 | 0.20 | 8.2 |
| | 12-23 | 12 | -2.6 | -3.6 | -4.8 | 0.63 | 0.80 | 5.8 |
| | 24-35 | 8 | -5.1 | -5.9 | -14.0 | 0.62 | 0.97 | 12.5 |
| | 36-47 | 10 | -7.4 | -7.7 | -23.2 | 0.61 | 0.82 | 26.0 |
| | 48+ | 9 | -7.9 | -9.1 | -35.1 | 0.67 | 1.00 | 12.2 |

(Rank: the share of a walk's layouts lighter than the real one; a fair sampler gives 0.5 on
average. Sourced: the stored files, recomputed by the script.)

- **The cold walk is level with the plain one in the first twelve discards only.** From the
  12th discard it ends lighter, by 20 or more units of log weight from the 36th, and the real
  layout outweighs nearly all its layouts.
- **The plain walk passes its checks because it starts at the real layout.** The real layout is
  itself a fair draw of the layouts the play allows, so a walk started there is at the right
  likelihood from its first step, whether it covers the range or not. Its level, the real
  layout's rank among its layouts and the agreement of its two halves pass either way.

**The caution, from the 48th discard** (the review EV study's late checks, scripts in
`experiments/evgap-late`; my inference from those runs where it says "so"):

1. The plain walk does not cover the late range. A walk moved 20 free steps from the real layout
   is still 6.7 under it after 9,400 steps; the plain walk's distance from the real hands still
   rises when it stops (0.30 to 0.35 over its kept layouts).
2. From the 48th discard the benchmark follows the real hands. A 4-discard reading made with the
   real hands known (R) states 0.75 of the benchmark's EV differences, the app's reading 0.17.
   The benchmark's EV carries 0.78 of what the real hands add to the app's reading, against 0.08
   before the 48th discard (0.13 at 36 to 47).
3. Walks from free draws, cooled over 10,000 steps, end within 2 of the real layout's log weight
   in 11 % of the cases. No walk tested reads closer to R than the app's sampler.
4. So, from the 48th discard: the benchmark's EV is the fair EV plus noise that only the real
   hands explain. The late shares in section 3 ("late 0.30") are floors by one common factor;
   differences between estimators stand; the benchmark's own late error bars are too small.
   Before the 48th discard none of this shows.

The proof is a sampler that starts without the real layout and still ends level with it. Task 52
built and tried one; its result follows.

**A sampler that never sees the real layout (Task 52): none passed yet.** `crates/evcheck/src/seq.rs`
(used by `evgrid` as `name:seq:...` and by `evcheck run sampler=seq`). It starts 32 layouts built
from what the observer saw only, each moved 2,000 free steps. It then switches the record's weight
on one turn at a time, from the first discard: each turn's weight rises in small steps of power,
the layouts are redrawn by weight when the weights grow uneven, and each layout walks a number of
Metropolis steps after every step of power (a sequential Monte Carlo sampler). Before any turn a
free start is a fair draw, so the sampler starts level and has to stay level. Tests check that it
never reads the hidden tiles (a different real wall with the same public story gives the same
layouts), that every layout agrees with the record, and that `evcheck run` gives the same output as
before by default (byte-compared, timings aside, against the binary of the previous commit).

The gate (Task 52 step 2): share of layouts heavier than the real layout 0.4 to 0.6; the real
layout outweighs all of them in under 10 % of positions; a run's layouts as far from each other
as from the real hands. Tried on 12 of the 170 late positions (every 15th, runs
`runs/evgap/t52-*`, `experiments/evgap-late/seqtable.py`; the first row ran on every 29th, 6
positions):

| sampler (32 layouts unless said) | positions | log weight less the real layout's, median | share of layouts heavier | real layout outweighs all | hand distance to the real hands | between its own layouts | 4-discard reading: squared distance to R less the app's [90 %] | network calls a position | seconds a position (one thread) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 steps a turn | 6 | -8.2 | 0.21 | 67 % | 0.48 | | +0.5 [-1.8, +2.0] | 44,000 | 150 |
| 10 steps a turn, 128 layouts | 12 | -12.7 | 0.06 | 58 % | 0.53 | 0.30 | +31.6 [-4.8, +90.5] | 159,000 | 340 |
| 40 steps a turn | 12 | -4.2 | 0.21 | 58 % | 0.47 | 0.30 | +5.5 [-3.1, +15.1] | 168,000 | 370 |
| 40 steps, half on the seat that acted | 12 | -7.2 | 0.17 | 67 % | 0.45 | 0.27 | -143 [-384, -0.0] | 175,000 | 330 |
| 160 steps a turn | 12 | -2.1 | 0.32 | 25 % | 0.46 | 0.35 | -406 [-1117, -0.4] | 635,000 | 910 |
| 640 steps a turn (Task 52c) | 12 | -1.0 | 0.37 | 8 % | 0.43 | 0.39 | -904 [-2498, +4.3] | 2,368,000 | 3,640 |
| 2,560 steps a turn (Task 52d) | 12 | -1.2 | 0.37 | 17 % | 0.43 | 0.40 | -684 [-1889, +2.5] | 9,336,000 | 11,600 |
| for comparison: the slowest cooled walk (review EV study) | 55 | -6.9 | 0.15 | 76 % | 0.50 | | +4.9 [-5.4, +15.9] | 41,600 | |
| the benchmark's walk, from the real layout | 170 | -0.1 | 0.47 | 8 % | 0.34 | | | 14,200 | |

(Sourced: the runs, scored by the scripts named. The reading column uses the app's sampler and R
of the `late-hands` run; 12 positions make its ranges wide and a single position can carry it.)

- **No sampler passes.** The best, 160 steps a turn, ends 2.1 under the real layout, with a third
  of its layouts heavier (the gate wants about half) and the real layout heavier than all of them
  in a quarter of the positions.
- **More steps help; more layouts do not.** Four times the steps took the median from -4.2 to
  -2.1 and the share from 0.21 to 0.32. Four times the layouts did worse (-12.7): the cost went
  into layouts that each walked too little. Steps on the acting seat's tiles only did no better.
- **One run holds one region of the range.** Every run's kept layouts descend from one or two of
  its 32 starts, and they lie closer to each other (0.27 to 0.35) than to the real hands (0.45
  to 0.53). So the third gate fails too. The positions' weights are steep: the real layout makes
  nearly every opponent move almost certain under the network, and from about the 12th discard
  the layouts fall behind it and stay behind (my inference from the diagnosis path `real_path`).
- **Its late reading may still be closer to the real hands than the app's.** At 160 steps the
  squared distance to R is 406 points squared a move less than the app's, its 90 % range just
  under zero, on 12 positions. That is a hint, not a result.
- **What it costs.** 160 steps a turn: about 15 minutes a position on one thread of this PC; all
  170 late positions about 3 hours on 16 threads. A run at 640 steps a turn (queue job 1706) tests
  whether the trend reaches the gate (follow-up task 52c in the plan).

**640 steps a turn (Task 52c, 2026-12-14): closer, still short of the gate.** Queue job 1720 (job
1706 run again after a stop), same 12 positions, `runs/evgap/t52-m640`.

- **One of three gates passes.** The real layout now outweighs all the sampler's layouts in 8 %
  of positions (gate under 10 %). The share of layouts heavier is 0.37 (gate 0.4 to 0.6). A run's
  layouts are still closer to each other (0.39) than to the real hands (0.43). Its kept layouts
  still descend from one or two of its 32 starts (1.4 on average).
- **The trend slows.** Each fourfold rise in steps moved the share 0.21, 0.32, 0.37 and the
  median -4.2, -2.1, -1.0; each costs four times the time. A guess from that trend (my inference,
  not run): 2,560 steps a turn might reach a share of 0.4, at about 4 hours a position on one
  thread.
- **The late-reading hint weakens.** Its squared distance to R is 904 points squared a move less
  than the app's, but the 90 % range now crosses zero (+4.3). Still a hint, not a result.
- **So the full gate and step 3 did not run.** The plan runs them only when this run meets the
  level gates. Had it passed, the full gate (170 positions, four runs each) would have cost about
  680 thread-hours at 640 steps (1 hour a position-run, measured above); at 2,560 steps, about
  2,700 (estimated).

**2,560 steps a turn (Task 52d, 2026-12-14): no gain; the step-count line ends here.** Queue job
1722, same 12 positions, `runs/evgap/t52-m2560`, 7.2 hours on 8 threads.

- **No gate moves closer.** The share of layouts heavier stays at 0.37 (gate 0.4 to 0.6). The
  median is -1.2 (640 steps: -1.0). The real layout now outweighs all the sampler's layouts in
  17 % of positions (640 steps: 8 %; gate under 10 %), so that gate fails again. A run's layouts
  are 0.40 apart against 0.43 to the real hands (fails, as before).
- **The gain per fourfold rise has stopped.** The share went 0.21, 0.32, 0.37, 0.37 at 40, 160,
  640 and 2,560 steps a turn, each step four times the time (about 15 minutes, 1 hour and 3.2
  hours a position on one thread from 160 steps on). Its kept layouts still descend from about
  two of its 32 starts (1.9 on average). On 12 positions a change of one position moves "outweighs
  all" by 8 points, so 8 % against 17 % is within noise (my inference); the share is the steadier
  figure, and it did not rise.
- **So the step-count line ends here**, and the full gate and step 3 did not run. More steps a
  turn no longer bring the sampler level with the real layout. The late benchmark's scores
  (section 3, "late 0.30" and the other late figures) stay floors, by the reasoning in the
  caution above.
- **The late-reading hint stays a hint.** Its squared distance to R is 684 points squared a move
  less than the app's, with the 90 % range crossing zero (+2.5).

So the caution above stands unproven but unrefuted: the benchmark's late EVs were not made again,
and the study's late figures are not re-scored.

## 7. A better hand reading for the late guess (Task 52b, 2026-12-14)

The app's guess of the hidden tiles is its hand reading (`models/belief.mjnn`, frozen in
`runs/evcheck/pkg`). The guess reads only its copies-per-kind head (`counts`); a shanten tilt then
favours hands close to ready (`crates/search/src/world.rs`). So a better late guess needs a
`counts` head that is better late. Inputs that tell a drawn tile from a hand tile stay out (the
owner, 2026-11-20).

**Candidate 1: the reading already trained on the discard order** (`models/belief-order.mjnn`,
Task 19's fit E: order and suit summary inputs, 40,000 hands of four three-stage bots). Held out
(2 chunks, 154,844 rows; 38,192 from the 48th discard on; `experiments/belief-late/late_nll.py`):

| Reading | counts, all rows | counts, late rows | ready, all rows | ready, late rows |
|---|---|---|---|---|
| the app's (`belief.pt`) | 19.589 | 13.780 | 0.1570 | 0.4401 |
| fit E (`order-suits.pt`) | 18.983 | 13.298 | 0.1329 | 0.3709 |
| fit F (E with dropout) | 19.225 | 13.484 | 0.1380 | 0.3866 |

(nats; `counts` summed over the 34 kinds, a mean over opponents.) Fit E reads late hands 0.48
nats a row better and the ready state much better. Its 4-discard reading on the 170 late
positions (evgrid, 64 layouts, `walks=none`, run `runs/evgap/cand-order`), scored by `hands.py`
against R:

| Stage | positions | squared distance to R | less the app's [90 % range] |
|---|---|---|---|
| 48 to 59 discards | 122 | 152.1 | -0.3 [-2.9, +2.2] |
| from the 60th discard | 48 | 124.6 | -2.2 [-4.9, +0.3] |
| from the 48th discard | 170 | 145.6 | -0.7 [-2.7, +1.5] |

(Sourced: the run and the script.) **Level.** A clearly better late `counts` head moved the
reading by under 1 % of its distance to R. My inference: the distance is set less by the head
than by what the sampler keeps of it (each kind's expected count, then the tilt), so a better
reading alone may not close the gap.

**Candidate 2: fit E's settings with late rows weighted 4 times in the `counts` loss**
(`python -m mahjong.belief.train ... --late-weight 4`, `experiments/belief-late/train_job.ps1`):
queue job 1713, 20 minutes on the GPU (`runs/belief-late/late4.pt` and `.mjnn`, not in git).
Held out on 4 chunks (312,116 rows; 77,769 late):

| Reading | counts, all rows | counts, late rows | ready, all rows | ready, late rows |
|---|---|---|---|---|
| the app's (`belief.pt`) | 19.593 | 13.771 | 0.1575 | 0.4339 |
| fit E (`order-suits.pt`) | 18.969 | 13.263 | 0.1316 | 0.3633 |
| late × 4 (`late4.pt`) | 19.004 | 13.195 | 0.1313 | 0.3631 |

Its late `counts` loss is 0.07 nats better than fit E's, at 0.04 worse on all rows. Its reading
on the 170 late positions (`runs/evgap/cand-late4`, scored as above):

| Stage | positions | squared distance to R | less the app's [90 % range] |
|---|---|---|---|
| 48 to 59 discards | 122 | 150.3 | -2.1 [-7.8, +2.5] |
| from the 60th discard | 48 | 133.9 | +7.1 [+0.5, +16.0] |
| from the 48th discard | 170 | 146.4 | +0.1 [-4.8, +4.2] |

(Sourced: the runs and the scripts.) **Level overall, and worse from the 60th discard**, where its
slope against R falls to 0.47 (the app's 0.98): its layouts swing the move values more than the
real hands do. Scored again in the same call, candidate 1's figures are unchanged; only its
ranges moved, by 0.3 at most (the bootstrap draws).

**Verdict.** Neither candidate meets the bar (the 90 % range of the distance less the app's below
zero). Two readings that guess the late hidden tiles clearly better held out (0.5 nats a row) leave
the app's late reading where it was. My inference: the gap to R is not in the hand reading's copies
head but in how the sampler uses it (each kind's expected count, then the tilt towards ready hands)
or in what no reading can know. The app keeps its reading; nothing in the app changed.

## How to reproduce

From the checkout (`experiments/ev_range_check_job.ps1` header for the queue commands):

```powershell
# Labels (done; resumable): -Stage run -Name main / big. Scores of the other searches (job 1576,
# 2026-12-12, 444 s on 12 threads):
jobq.ps1 add -Lane cpu -Threads 12 -Label hk-evcheck-score -Script <c>\experiments\ev_range_check_job.ps1 `
    -Dir <c> -ScriptArgs "-Stage score -Name score -Extra 'seeds=2 vsamples=32 to=860'"
# Tables (about 10 minutes):
python experiments\ev_range_check.py report   --run runs\evcheck\main --big runs\evcheck\big
python experiments\ev_range_check.py subset   --big runs\evcheck\big
python experiments\ev_range_check.py accuracy --run runs\evcheck\main --big runs\evcheck\big --scores runs\evcheck\score
```

Outputs (not in git): `runs/evcheck/accuracy.txt` and `.json`, `main-report.txt`,
`main-summary.json`, `big-subset.txt` and `.json`.

Section 6 (Task 52), from the checkout with the `mahjong` env's python:

```powershell
# The stored validation by stage:
python experiments\evgap-late\validation.py runs\evcheck\val-sampler,runs\evcheck\val-ev
# The sampler runs (queue jobs 1701, 1704, 1705; 1720 at 640 steps; 1722 at 2560): experiments\evgrid_job.ps1 with
# -Positions runs\evgap\late-positions.jsonl and -Extra 'from=0 to=173 step=15 depths=4 layouts=8
# net_layouts=0 hands=1 walks=real:0:0:0:2,<name>:seq:<layouts>:2000:<steps a turn>:50[:80:<focus>]'
# (binaries runs\evgap\evgrid-seq.exe and evgrid-seq2.exe), then the table:
python experiments\evgap-late\seqtable.py runs\evgap\t52-m2560,runs\evgap\t52-m640,runs\evgap\t52-m160,runs\evgap\t52-size,runs\evgap\t52-focus,runs\evgap\t52-proto2 runs\evgap\late-hands
```

Section 7 (Task 52b):

```powershell
# Held-out losses on all and late rows:
python experiments\belief-late\late_nll.py runs\belief-order\holdout models\belief.pt runs\belief-order\order-suits.pt runs\belief-order\order-suits-dropout.pt
# A candidate's late reading (8 threads, about 5 minutes), then the score against R:
experiments\evgrid_job.ps1 -Exe runs\evgap\evgrid.exe -Net runs\evcheck\pkg\value-distilled.mjnn -Belief models\belief-order.mjnn -Positions runs\evgap\late-positions.jsonl -Out runs\evgap\cand-order -Extra 'from=0 to=173 depths=4 layouts=64 net_layouts=0 walks=none'
python experiments\evgap-late\hands.py runs\evgap\late-hands,runs\evgap\cand-order=order,runs\evgap\cand-late4=late4 runs\evcheck\big,runs\evcheck\main
# Candidate 2 (queue job 1713, GPU lane), then evgrid as above with -Belief runs\belief-late\late4.mjnn -Out runs\evgap\cand-late4:
jobq.ps1 add -Lane gpu -Threads 8 -Label mj-t52b-late4 -Script experiments\belief-late\train_job.ps1 -Dir <checkout> -ScriptArgs "-LateWeight 4"
```
