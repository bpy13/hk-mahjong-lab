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
