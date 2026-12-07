# Mistakes and their EV distributions

## 0. Pilot (Task 42a, 2026-12-02)

Four bands of Task 40's ladder (`easy`, `net-t4.47`, `net-t3.07`, `net`), 50 hands each, all four
seats played by the band's rung. Every decision with more than one legal move is labelled by
`NetSearcher.score_all` (every legal move scored against the same determinizations, `k-all n64
fast d4`, `belief-order.mjnn`; the provisional reference, since Task 39 has not ended). Loss = the
reference EV of the best move minus that of the move played, in points a hand. Lines: today's app
lines 0.3 / 1 / 3 / 8. Run: queue job 632, 7.1 thread-h in all (cpu, 8 threads). Files:
`runs/p13_mistakes_pilot/summary.json`, `candidates.json` (the decision files are not kept).

| Band | Hands | Decisions | Per hand | Forced | Flat (loss ≤ 0.2 for all moves) | s / decision | Mean loss | p50 / p90 / p97 |
|---|---|---|---|---|---|---|---|---|
| easy | 50 | 5,330 | 106.6 | 0.0 % | 19.2 % | 1.70 | 0.44 | 0.20 / 1.02 / 2.23 |
| net-t4.47 | 50 | 4,568 | 91.4 | 0.04 % | 26.1 % | 1.85 | 1.06 | 0.26 / 2.00 / 6.52 |
| net-t3.07 | 50 | 4,482 | 89.6 | 0.04 % | 22.5 % | 1.83 | 0.87 | 0.20 / 1.83 / 5.35 |
| net | 50 | 3,751 | 75.0 | 0.0 % | 18.3 % | 1.86 | 0.86 | 0.16 / 1.68 / 5.19 |
| all | 200 | 18,131 | 90.7 | 0.02 % | 21.7 % | 1.81 | | |

Share of decisions with loss above each line (0.3 / 1 / 3 / 8):

| Band | > 0.3 | > 1 | > 3 | > 8 |
|---|---|---|---|---|
| easy | 39.9 % | 10.3 % | 1.8 % | 0.3 % |
| net-t4.47 | 46.5 % | 18.7 % | 7.1 % | 2.3 % |
| net-t3.07 | 41.4 % | 16.9 % | 6.3 % | 1.8 % |
| net | 39.0 % | 15.4 % | 5.5 % | 1.7 % |

Repeatability: 1 decision in 20 was labelled again with a new seed (209-289 a band): the same best
move 49-59 %, the same grade word 61-72 %. So the reference at this budget is noisy; Task 42 should
use a deeper setting (Task 39's) before the lines move.

Cost: 1.81 s per labelled decision on one thread; 1,000 hands a band at about 90 decisions would
cost about 150 thread-h a band at this setting.

Puzzle candidates (Task 44's rules at today's lines): 40 chosen, 10 a band (available: easy 16,
net-t4.47 32, net-t3.07 29, net 17); `runs/p13_mistakes_pilot/candidates.json`.

Reading: the lower bands are not simply worse. `easy` shows the smallest mean loss because the
search judges its simple moves close to the best, and its hands run longer (106.6 decisions a hand
against 75.0); losses are in the search's own currency, not independent truth. No paid calls.

## 1. Every rung: the stronger bot picks, the stable search scores (Task 42, 2026-12-05)

Brian, 2026-12-03: "the decision should still use the stronger bot, but the EV calculation should
use the more stable one". The same 11 bands × 150 hands as below (`runs/p13_mistakes/hands.jsonl`
replayed, no new self-play). The best move is the stronger bot's (`k3-n128-fast-full`, the labels
below). Every legal move is scored again by the stable reference `k3-n64-fast-d4`: 64
determinizations from `belief-order.mjnn` with weights, `fast` play to depth 4, then the distilled
value head of Task 40e (`runs/p13_distill/value-distilled.mjnn`; the orchestrator's call for
grading only, it does not settle the Task 40e swap question). Loss = stable EV of the stronger
bot's move minus stable EV of the played move, in points a hand; it can be below 0. Paired SE:
exact when either move is the stable best, else the sum of the two SEs (an upper bound). Graded
and lines as below. 1 in 20 decisions relabelled on a new seed, 1 in 20 with uniform
determinizations (no belief). Run: queue job 743 (cpu, 8 threads, 2026-12-04 10:22-19:26),
141,613 decisions, 65.1 thread-h. Every band file validates (`validate_stable`: 0 invalid lines,
0 duplicate positions, 150 hands each). Files: `runs/p13_mistakes_stable/summary.json` and
`report.md` here; the decision files stay in the workers checkout. Report:
`python experiments/mine_mistakes.py stable-report --out runs/p13_mistakes_stable --bands all
--img-dir docs/img/mistakes`.

| Band | Elo | Hands | Decisions | Forced | Flat | Graded | Mean loss | p50 | p75 | p90 | p97 | p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| easy | -461 | 150 | 15,687 | 0.0 % | 21.2 % | 12367 | 0.09 | 0.00 | 0.24 | 0.71 | 2.07 | 4.41 |
| net-t5.92 | -29 | 150 | 15,326 | 0.0 % | 28.5 % | 10958 | 0.38 | 0.00 | 0.23 | 1.13 | 4.79 | 12.89 |
| net-t4.47 | 328 | 150 | 13,741 | 0.0 % | 26.2 % | 10138 | 0.23 | 0.00 | 0.20 | 1.26 | 5.16 | 12.37 |
| net-t3.07 | 938 | 150 | 13,301 | 0.0 % | 24.1 % | 10099 | 0.15 | 0.00 | 0.12 | 1.05 | 4.60 | 11.61 |
| medium | 957 | 150 | 13,013 | 0.0 % | 24.0 % | 9896 | -0.04 | 0.00 | 0.12 | 0.80 | 3.29 | 8.16 |
| hard | 1135 | 150 | 11,971 | 0.0 % | 21.6 % | 9385 | -0.07 | 0.00 | 0.09 | 0.79 | 3.40 | 7.42 |
| expert-old-belief | 1184 | 150 | 11,633 | 0.0 % | 20.5 % | 9254 | -0.12 | 0.00 | 0.07 | 0.71 | 2.93 | 7.39 |
| expert-old | 1210 | 150 | 11,640 | 0.0 % | 20.6 % | 9237 | -0.01 | 0.00 | 0.08 | 0.74 | 3.57 | 9.15 |
| stage | 1248 | 150 | 12,344 | 0.0 % | 19.8 % | 9900 | 0.00 | 0.00 | 0.06 | 0.78 | 3.64 | 9.34 |
| net-h24 | 1355 | 150 | 11,452 | 0.0 % | 19.8 % | 9187 | -0.12 | 0.00 | 0.04 | 0.71 | 3.39 | 9.97 |
| net | 1400 | 150 | 11,505 | 0.0 % | 18.6 % | 9363 | -0.04 | 0.00 | 0.03 | 0.76 | 3.44 | 10.63 |

Share of graded decisions with loss above each line (0.3 / 1 / 3 / 8), and how often the grade
word holds when the decision is labelled again:

| Band | > 0.3 | > 1 | > 3 | > 8 | New seed: same word (n) | Uniform, no belief: same word (n) | s / decision |
|---|---|---|---|---|---|---|---|
| easy | 21.6 % | 7.0 % | 1.8 % | 0.3 % | 83.8 % (841) | 87.6 % (796) | 1.41 |
| net-t5.92 | 22.5 % | 11.0 % | 4.8 % | 1.8 % | 80.2 % (842) | 79.4 % (758) | 1.68 |
| net-t4.47 | 21.7 % | 11.5 % | 5.3 % | 1.8 % | 78.0 % (762) | 78.8 % (684) | 1.56 |
| net-t3.07 | 19.1 % | 10.3 % | 4.5 % | 1.6 % | 79.1 % (731) | 80.3 % (659) | 1.52 |
| medium | 18.3 % | 8.8 % | 3.3 % | 1.0 % | 79.1 % (729) | 81.0 % (647) | 1.56 |
| hard | 17.4 % | 8.4 % | 3.4 % | 0.9 % | 81.1 % (672) | 83.4 % (591) | 1.48 |
| expert-old-belief | 16.4 % | 7.6 % | 3.0 % | 0.9 % | 83.3 % (657) | 80.2 % (576) | 1.69 |
| expert-old | 16.6 % | 8.1 % | 3.6 % | 1.2 % | 79.5 % (654) | 78.5 % (576) | 1.83 |
| stage | 16.3 % | 8.7 % | 3.7 % | 1.2 % | 81.0 % (689) | 78.7 % (609) | 1.91 |
| net-h24 | 15.5 % | 8.2 % | 3.5 % | 1.3 % | 81.8 % (638) | 79.3 % (571) | 1.91 |
| net | 16.4 % | 8.4 % | 3.4 % | 1.4 % | 84.4 % (646) | 82.1 % (571) | 1.76 |

How the two searches agree, and how steady the stable scores are:

| Band | Loss < 0 | Played = stronger's move | Stable best ≠ stronger's move | Paired SE median (p90) | SE exact | New seed: same stable best (n) |
|---|---|---|---|---|---|---|
| easy | 35.5 % | 22.3 % | 67.8 % | 0.22 (0.87) | 39.1 % | 59.8 % (841) |
| net-t5.92 | 38.0 % | 22.1 % | 67.1 % | 0.33 (2.35) | 40.5 % | 43.6 % (842) |
| net-t4.47 | 37.9 % | 26.1 % | 64.9 % | 0.42 (2.87) | 45.0 % | 45.7 % (762) |
| net-t3.07 | 38.9 % | 29.4 % | 62.7 % | 0.48 (3.19) | 47.4 % | 45.3 % (731) |
| medium | 38.2 % | 30.0 % | 63.9 % | 0.49 (3.13) | 46.8 % | 46.0 % (729) |
| hard | 38.9 % | 30.9 % | 63.1 % | 0.47 (2.97) | 48.1 % | 44.6 % (672) |
| expert-old-belief | 38.6 % | 32.5 % | 63.0 % | 0.48 (3.09) | 47.3 % | 48.2 % (657) |
| expert-old | 37.8 % | 32.4 % | 62.3 % | 0.47 (3.18) | 48.3 % | 46.2 % (654) |
| stage | 39.8 % | 32.4 % | 63.0 % | 0.51 (3.16) | 49.2 % | 46.0 % (689) |
| net-h24 | 40.0 % | 33.4 % | 62.1 % | 0.54 (3.51) | 50.5 % | 47.2 % (638) |
| net | 40.0 % | 33.6 % | 62.0 % | 0.55 (3.65) | 49.8 % | 49.1 % (646) |

For comparison only (computed from the same files, not by `stable-report`): the loss against the
stable search's own best move (`stable_loss`, never below 0), graded decisions:

| Band | Mean | p50 | p75 | p90 | p97 | p99 | > 0.3 | > 1 | > 3 | > 8 |
|---|---|---|---|---|---|---|---|---|---|---|
| easy | 0.49 | 0.24 | 0.52 | 1.08 | 2.53 | 4.94 | 43.4 % | 11.0 % | 2.2 % | 0.3 % |
| net-t5.92 | 0.97 | 0.20 | 0.61 | 1.90 | 6.08 | 14.08 | 41.0 % | 17.3 % | 6.6 % | 2.2 % |
| net-t4.47 | 1.01 | 0.19 | 0.65 | 2.20 | 6.63 | 15.18 | 40.6 % | 18.4 % | 7.7 % | 2.3 % |
| net-t3.07 | 0.93 | 0.14 | 0.59 | 2.04 | 6.26 | 14.14 | 37.6 % | 17.4 % | 7.0 % | 2.2 % |
| medium | 0.76 | 0.15 | 0.59 | 1.77 | 4.78 | 9.51 | 38.1 % | 16.4 % | 5.6 % | 1.3 % |
| hard | 0.70 | 0.12 | 0.53 | 1.63 | 4.84 | 8.95 | 35.3 % | 15.3 % | 5.4 % | 1.3 % |
| expert-old-belief | 0.70 | 0.12 | 0.52 | 1.56 | 4.49 | 9.65 | 35.1 % | 14.7 % | 5.1 % | 1.3 % |
| expert-old | 0.81 | 0.11 | 0.51 | 1.70 | 5.25 | 11.45 | 34.7 % | 15.2 % | 5.9 % | 1.8 % |
| stage | 0.83 | 0.10 | 0.52 | 1.82 | 5.40 | 10.92 | 34.4 % | 15.9 % | 5.9 % | 1.5 % |
| net-h24 | 0.85 | 0.09 | 0.53 | 1.77 | 5.49 | 12.11 | 34.7 % | 15.7 % | 6.0 % | 1.8 % |
| net | 0.89 | 0.09 | 0.55 | 1.85 | 5.97 | 13.67 | 35.1 % | 16.2 % | 6.2 % | 2.1 % |

Histograms (share of graded decisions by the played move's loss, log scale; dashed: today's
lines; these replace the first labelling's):

![easy](../img/mistakes/hist-easy.svg)
![net-t5.92](../img/mistakes/hist-net-t5.92.svg)
![net-t4.47](../img/mistakes/hist-net-t4.47.svg)
![net-t3.07](../img/mistakes/hist-net-t3.07.svg)
![medium](../img/mistakes/hist-medium.svg)
![hard](../img/mistakes/hist-hard.svg)
![expert-old-belief](../img/mistakes/hist-expert-old-belief.svg)
![expert-old](../img/mistakes/hist-expert-old.svg)
![stage](../img/mistakes/hist-stage.svg)
![net-h24](../img/mistakes/hist-net-h24.svg)
![net](../img/mistakes/hist-net.svg)

**Reading.**
- The stable scores are steady. The paired loss SE fell from 4.4 points to 0.2-0.55 (median),
  and a new seed keeps the same grade word 78-84 % of the time (first labelling: 37-46 %).
- The two searches disagree on the best move. The stable search's own best differs from the
  stronger bot's move in 62-68 % of graded decisions. Its own best repeats on a new seed only
  44-60 %, so many moves sit within a fraction of a point of each other.
- So the loss is often below 0. In 36-40 % of graded decisions the stable search scores the
  played move above the stronger bot's. Every band's mean loss sits between -0.12 and +0.38.
- The bands do not order by loss. `easy` shows the smallest losses on both measures (mean 0.09;
  against the stable best 0.49, under every other band). The three weak network rungs lose the
  most; from `medium` up the bands are about level. Under this measure a grade would rate
  `easy` play as the most accurate. Likely cause (not measured): `easy` hands rarely reach
  close, high-stakes spots, so its decisions carry less at stake.
- Belief against uniform: a uniform relabel keeps the word as often as a new seed (79-88 %), so
  the belief's effect on the word stays within the repeat noise.
- What this means for Task 43's grade lines: the lines can sit on a steady scale now. But a
  grade built on "the stronger bot's move" punishes many moves the scoring search prefers. The
  choice of loss (against the stronger bot's move, or against the stable search's own best)
  is open for the orchestrator and Brian.

### First labelling: the stronger bot's own EV (2026-12-03)

Eleven bands (every rung of Task 40's ladder but `random`), 150 same-rung hands each, all four
seats played by the band's rung. Every decision with more than one legal move is labelled by
`NetSearcher.score_all` at Brian's analysis setting `k3-n128-fast-full` (every legal move scored,
128 determinizations from `belief-order.mjnn` with weights, `fast` rollouts to the end of the
hand, the hour-72 network). Loss = the reference EV of the best move minus that of the move
played, in points a hand. Graded = not forced and not flat (flat: every move's loss is under 0.2
or its 95 % range covers 0). Lines: today's 0.3 / 1 / 3 / 8. Runs: queue job 681 (cpu, 8
threads, 15:48-20:56, killed by the PC running out of memory with 5 hands left) and job 730 (the
resume, 82 s); 35.3 thread-h in total. Every band file validates (`validate_decision`: 0
invalid lines, 0 duplicates, 150 hands each). Files: `runs/p13_mistakes/summary.json` and
`report.md` here; the 11 decision files (216 MB) stay in the workers checkout's
`runs/p13_mistakes/`.

| Band | Elo | Hands | Decisions | Forced | Flat | Graded | Mean loss | p50 | p75 | p90 | p97 | p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| easy | -461 | 150 | 15,687 | 0.0 % | 59.1 % | 6411 | 6.27 | 4.31 | 8.90 | 14.48 | 23.49 | 33.41 |
| net-t5.92 | -29 | 150 | 15,326 | 0.0 % | 46.4 % | 8207 | 6.81 | 4.84 | 9.63 | 15.63 | 25.27 | 38.48 |
| net-t4.47 | 328 | 150 | 13,741 | 0.0 % | 39.4 % | 8322 | 6.32 | 4.20 | 9.19 | 15.21 | 24.43 | 37.13 |
| net-t3.07 | 938 | 150 | 13,301 | 0.0 % | 35.3 % | 8605 | 5.58 | 3.51 | 8.43 | 13.76 | 22.29 | 33.00 |
| medium | 957 | 150 | 13,013 | 0.0 % | 35.4 % | 8411 | 5.41 | 3.33 | 8.15 | 13.51 | 21.29 | 30.25 |
| hard | 1135 | 150 | 11,971 | 0.0 % | 35.0 % | 7785 | 5.21 | 3.41 | 7.97 | 13.17 | 20.55 | 27.94 |
| expert-old-belief | 1184 | 150 | 11,633 | 0.0 % | 33.4 % | 7748 | 4.99 | 3.11 | 7.87 | 12.82 | 19.15 | 27.83 |
| expert-old | 1210 | 150 | 11,640 | 0.0 % | 34.0 % | 7678 | 5.07 | 3.00 | 7.83 | 13.04 | 20.51 | 28.83 |
| stage | 1248 | 150 | 12,344 | 0.0 % | 33.5 % | 8209 | 5.09 | 3.21 | 7.83 | 12.98 | 19.77 | 27.35 |
| net-h24 | 1355 | 150 | 11,452 | 0.0 % | 31.7 % | 7816 | 5.24 | 3.31 | 8.02 | 13.40 | 20.28 | 28.24 |
| net | 1400 | 150 | 11,505 | 0.0 % | 31.7 % | 7854 | 5.25 | 3.14 | 8.06 | 13.08 | 21.14 | 31.75 |

Share of graded decisions with loss above each line (0.3 / 1 / 3 / 8), and how often the grade
word holds when the decision is labelled again (first labelling):

| Band | > 0.3 | > 1 | > 3 | > 8 | New seed: same word (n) | Uniform, no belief: same word (n) | s / decision |
|---|---|---|---|---|---|---|---|
| easy | 80.3 % | 75.5 % | 60.8 % | 28.7 % | 45.5 % (841) | 47.7 % (796) | 0.84 |
| net-t5.92 | 76.6 % | 72.7 % | 61.2 % | 32.4 % | 40.3 % (842) | 36.9 % (758) | 0.86 |
| net-t4.47 | 71.6 % | 68.4 % | 57.1 % | 30.0 % | 42.0 % (762) | 39.8 % (684) | 0.89 |
| net-t3.07 | 68.3 % | 64.3 % | 53.0 % | 27.0 % | 36.8 % (731) | 41.9 % (659) | 0.89 |
| medium | 66.8 % | 63.0 % | 51.9 % | 25.6 % | 40.9 % (729) | 39.9 % (647) | 0.85 |
| hard | 66.4 % | 63.0 % | 52.3 % | 24.8 % | 41.2 % (672) | 39.8 % (591) | 0.87 |
| expert-old-belief | 64.2 % | 60.9 % | 50.7 % | 24.4 % | 39.7 % (657) | 38.0 % (576) | 0.98 |
| expert-old | 64.3 % | 61.1 % | 50.0 % | 24.1 % | 38.5 % (654) | 34.7 % (576) | 0.97 |
| stage | 65.4 % | 62.0 % | 51.2 % | 24.3 % | 37.9 % (689) | 38.9 % (609) | 0.92 |
| net-h24 | 65.2 % | 62.2 % | 51.9 % | 25.1 % | 39.7 % (638) | 41.0 % (571) | 0.94 |
| net | 65.1 % | 61.9 % | 51.0 % | 25.3 % | 42.4 % (646) | 46.6 % (571) | 0.94 |

The first labelling's histograms were replaced by §1's (same file names).

**Reading: at this setting the labels are mostly noise.** One move's EV has a standard error of
about 4.7 points (median over all scored moves), and the played move's paired loss has an SE of
about 4.4 points (median). A full-length rollout's points swing by about 50 a sample, and 128
samples do not average that down. Every band's mean loss comes out at 5-7 points (the pilot's
depth-4 leaf gave 0.4-1.1), and half of every band's graded decisions lose more than 3 points,
the network's as much as `easy`'s. With about 10 moves of equal true value, the best of 10
noisy means already sits about 1.5 SE (about 7 points) above the mean, so this is roughly the
loss a fair labeller would report for a band that plays well. A second label on a new seed picks
the same best move only 30-36 % of the time (pilot 49-59 %) and gives the same word 37-46 %.
Labels without the belief agree with labels with it just as often, so the belief's effect is
lost in the noise. The bands still order roughly by mean loss, but the lines of Task 43 cannot
come from these distributions: the noise floor sits above today's 0.3 / 1 / 3 lines.

### 1a. Pairing the rollouts does not help: they are already paired (2026-12-03)

Orchestrator's call (2026-12-03): keep Brian's reference strength and cut the noise with common
random numbers across moves. The reference already does this. Determinization `i` (the hidden
hands and the whole wall) is shared by every move (`NetSearch::sample`), and the `fast` rollout
bots never draw from their random generator (`Brain::choose` ignores it,
`crates/search/src/bots.rs` `bot!`). So after a move, the rollout in a determinization is
fixed. The only per-move part of the seed, the rollout generator's move key, is never read. A
`crn=1` switch that dropped that key was built and tested, then reverted: on the test network it
gave bit-identical scores. The 4.4-point SE above is already the paired one: two different
discards change who draws what and who claims what for the rest of the hand, and full-length
play-outs carry that through to the score. So the pilot's three numbers are the run's own:
paired loss SE 4.4 points (median), the same best move on a repeat label 30-36 %, and 35 thread-h
for 11 bands × 150 hands (about 3.2 a band).

At this reference, an SE under 1 point takes about (4.4)^2 ≈ 19 times the samples (n ≈ 2,500),
about 680 thread-h for the same hands. A value-head leaf (the pilot's `d4`, or the distilled
head of Task 40e) cuts the play-out's spread at the cost of changing the reference. That choice
goes to the orchestrator.

## 2. Why the stable score does not rank the bots, and a measure that does (Task 42b, 2026-12-05)

Brian, 2026-12-05: "Yes, diagnose first please". Read-only on the files of §1 (the stronger
labelling `runs/p13_mistakes`, the stable relabelling `runs/p13_mistakes_stable`), plus one
cheap new run: every rung named its move on one common pool of positions (below). Nothing was
scored again and no paid calls were made. Script: `experiments/diagnose_stable.py`
(`cross`, then `report`); tests in `python/tests/test_diagnose_stable.py`. Graded decisions
only (not forced, not flat), as in §1. 95 % ranges come from resampling whole hands (own
positions) or positions (the common pool), 400 times.

**Answer.** Two causes, both measured. (1) Each band's games reach different positions: in the
strong bands' games a decision puts about four times as much at stake as in `easy`'s, so the
same skill shows as a larger loss. (2) The stronger bot's move is a noisy target: its own
sampling noise decides most of its picks between close moves, so a good played move often
scores above it. The stable search itself is sound: it agrees with the stronger search on
average, and no fault was found in the relabelling. On the same positions for every bot, the
stable loss does rise as Elo falls: from 0.71 points (`net`) to 1.09 (`easy`), rank
correlation with Elo -0.94.

### 2.1 The four suspected causes

| Suspected cause | Holds? | Evidence |
|---|---|---|
| Each band's positions differ | **Yes, the main cause** | A random legal move loses 0.97 points in `easy`'s positions and 3.84-3.98 in `net`'s and `net-h24`'s (table 2.2; rank correlation with Elo +0.98). In late discards it is 0.79 against 10.0. All-`easy` hands seldom reach close, high-stakes spots. |
| The stronger bot's move is too noisy a target | **Yes** | On the network's two top moves, 40-81 % of the spread in the stronger search's difference is its own sampling noise; it agrees with the stable search on which of the two is better only 56-60 % of the time (table 2.3). So loss against its move sits near 0 for good players and falls below 0 in 36-40 % of decisions. |
| The stable reference is too weak or too noisy | **No** | It repeats its scores (§1: grade word kept 78-84 % on a new seed). Its differences predict the stronger search's: slope 0.84-0.95 in every band (1 = full agreement on average). Its best move repeats only 44-60 % because many moves sit within a fraction of a point. |
| A fault in the relabelling (seat, sign, value head input) | **No fault found** | Slope positive and near 1 in every band, claim and turn decisions alike. A legal win is the stable best in 98-100 % of win decisions. The leaf reads the searching seat's own value at that seat's own turn (`LeafValue::points`, `crates/search/src/pimc.rs`). The relabel checks every replayed move against the stored hand. |
| Most of the skill gap sits in a few decision kinds | **No, it is spread out** | On the common pool, `easy`'s extra 0.38 points over `net` comes from early discards 0.14, middle discards 0.11, late discards 0.08, claims 0.04, kongs 0.01, wins 0 (every rung declares a legal win). Late discards cost the most per decision (2.52 against 1.65) but are only 10 % of decisions. |

### 2.2 The band's own positions

| Band | Elo | Graded | Loss vs stronger | Loss vs stable best | Random move's loss | Loss ÷ random move's loss (95 % range) | Same move as stable best (95 % range) | Same move as stronger bot |
|---|---|---|---|---|---|---|---|---|
| easy | -461 | 12,367 | 0.09 | 0.49 | 0.97 | 0.51 (0.47-0.56) | 24.8 % (23.5-25.9) | 22.3 % |
| net-t5.92 | -29 | 10,958 | 0.38 | 0.97 | 1.81 | 0.53 (0.50-0.58) | 26.3 % (25.1-27.4) | 22.1 % |
| net-t4.47 | 328 | 10,138 | 0.23 | 1.01 | 2.61 | 0.39 (0.36-0.42) | 31.4 % (30.1-32.7) | 26.1 % |
| net-t3.07 | 938 | 10,099 | 0.15 | 0.93 | 3.06 | 0.30 (0.27-0.34) | 36.4 % (35.1-37.6) | 29.4 % |
| medium | 957 | 9,896 | -0.04 | 0.76 | 2.85 | 0.27 (0.24-0.29) | 35.9 % (34.6-37.1) | 30.0 % |
| hard | 1135 | 9,385 | -0.07 | 0.70 | 3.10 | 0.23 (0.21-0.25) | 38.8 % (37.5-40.0) | 30.9 % |
| expert-old-belief | 1184 | 9,254 | -0.12 | 0.70 | 3.28 | 0.21 (0.19-0.24) | 39.1 % (37.8-40.4) | 32.5 % |
| expert-old | 1210 | 9,237 | -0.01 | 0.81 | 3.45 | 0.23 (0.21-0.28) | 39.2 % (38.0-40.4) | 32.4 % |
| stage | 1248 | 9,900 | 0.00 | 0.83 | 3.47 | 0.24 (0.21-0.28) | 40.9 % (39.6-42.0) | 32.4 % |
| net-h24 | 1355 | 9,187 | -0.12 | 0.85 | 3.98 | 0.21 (0.19-0.25) | 42.1 % (40.6-43.4) | 33.4 % |
| net | 1400 | 9,363 | -0.04 | 0.89 | 3.84 | 0.23 (0.20-0.26) | 42.1 % (40.9-43.3) | 33.6 % |

Rank correlation with Elo (11 bands): loss vs stronger -0.68; loss vs stable best -0.02;
random move's loss +0.98; loss ÷ random move's loss -0.82; same move as stable best +0.99;
same move as stronger bot +0.95. "Random move's loss" is what the position puts at stake: the
mean stable loss of a legal move picked at random.

By decision kind (share of graded decisions / loss vs stable best / random move's loss):

| Band | early discard (wall ≥ 60) | middle (30-59) | late (< 30) | claim | win | kong |
|---|---|---|---|---|---|---|
| easy | 36 % / 0.51 / 0.91 | 30 % / 0.56 / 0.92 | 16 % / 0.48 / 0.79 | 17 % / 0.34 / 0.73 | 0 % / 0.00 / 31.3 | 1 % / 0.58 / 0.95 |
| net-t5.92 | 39 % / 0.52 / 1.03 | 33 % / 1.04 / 1.73 | 15 % / 2.24 / 3.43 | 11 % / 0.53 / 1.03 | 0 % / 0.01 / 36.8 | 2 % / 1.82 / 2.42 |
| net-t3.07 | 43 % / 0.45 / 1.39 | 32 % / 1.11 / 3.29 | 11 % / 2.76 / 6.03 | 12 % / 0.47 / 1.73 | 1 % / 0.00 / 40.2 | 2 % / 1.84 / 5.52 |
| stage | 43 % / 0.42 / 1.58 | 33 % / 0.96 / 3.83 | 8 % / 3.23 / 8.27 | 13 % / 0.36 / 1.94 | 1 % / 0.21 / 38.4 | 2 % / 1.59 / 5.37 |
| net | 46 % / 0.42 / 1.82 | 32 % / 1.21 / 4.61 | 6 % / 3.73 / 10.0 | 13 % / 0.38 / 1.92 | 1 % / 0.00 / 40.0 | 2 % / 1.78 / 5.78 |

(All 11 bands: `python experiments/diagnose_stable.py report`.) In every kind the stake grows
with the band's strength, most of all in late discards.

### 2.3 The two searches on the same pair of moves

The pair is the network's two top-prior moves, so neither search's noise chooses it. Slope:
the stronger search's difference regressed on the stable one (its noise does not bias the
slope). Noise share: the part of the stronger search's spread of differences that its own
per-move standard errors explain (an upper bound: its play-outs are paired).

| Band | Pairs | Slope | Correlation | Same better move | Stable difference RMS | Noise share |
|---|---|---|---|---|---|---|
| easy | 12,367 | 0.94 | 0.44 | 56 % | 2.84 | 81 % |
| net-t5.92 | 10,958 | 0.95 | 0.63 | 56 % | 6.88 | 69 % |
| net-t4.47 | 10,138 | 0.85 | 0.61 | 58 % | 8.54 | 60 % |
| net-t3.07 | 10,099 | 0.92 | 0.72 | 60 % | 10.50 | 47 % |
| medium | 9,896 | 0.90 | 0.61 | 60 % | 7.10 | 68 % |
| hard | 9,385 | 0.94 | 0.74 | 60 % | 10.09 | 47 % |
| expert-old-belief | 9,254 | 0.86 | 0.72 | 59 % | 10.66 | 50 % |
| expert-old | 9,237 | 0.92 | 0.72 | 60 % | 10.91 | 46 % |
| stage | 9,900 | 0.92 | 0.75 | 59 % | 11.70 | 40 % |
| net-h24 | 9,187 | 0.92 | 0.76 | 60 % | 12.78 | 40 % |
| net | 9,363 | 0.84 | 0.67 | 59 % | 11.00 | 51 % |

### 2.4 The measure on the same positions

Pool: 400 graded positions from each band's hands (every k-th), 4,400 in all. Every rung named
its move there (`agent_action`); the temperature rungs' expected loss is exact from the
network's priors (a legal win is always declared, as the agent does). Each move is scored by
the stable EVs already stored. A random move loses 2.81 on this pool. Run: 4 processes on CPUs
4-19, about 25 minutes, frozen `_core` of `runs/p13_mistakes_stable/pkg`; output
`runs/p13_mistakes_stable/cross.jsonl` (workers checkout, not tracked).

| Rung | Elo | Mean loss vs stable best (95 % range) | Minus `net`, same positions (95 % range) | early | middle | late | claim | win | kong |
|---|---|---|---|---|---|---|---|---|---|
| easy | -461 | 1.09 (1.00-1.20) | +0.38 (+0.28 to +0.46) | 0.66 | 1.49 | 2.52 | 0.56 | 0.00 | 1.60 |
| net-t5.92 | -29 | 1.08 (0.99-1.16) | +0.37 (+0.30 to +0.43) | 0.48 | 1.50 | 2.84 | 0.86 | 0.00 | 1.55 |
| net-t4.47 | 328 | 0.99 (0.91-1.07) | +0.28 (+0.22 to +0.33) | 0.45 | 1.40 | 2.60 | 0.72 | 0.00 | 1.48 |
| net-t3.07 | 938 | 0.88 (0.81-0.95) | +0.17 (+0.12 to +0.21) | 0.40 | 1.27 | 2.27 | 0.54 | 0.00 | 1.39 |
| medium | 957 | 0.80 (0.73-0.87) | +0.08 (+0.03 to +0.14) | 0.43 | 1.22 | 1.77 | 0.29 | 0.00 | 1.34 |
| hard | 1135 | 0.83 (0.75-0.91) | +0.11 (+0.06 to +0.16) | 0.42 | 1.23 | 2.11 | 0.29 | 0.00 | 1.36 |
| expert-old-belief | 1184 | 0.77 (0.70-0.84) | +0.05 (-0.00 to +0.10) | 0.40 | 1.16 | 1.85 | 0.25 | 0.00 | 1.36 |
| expert-old | 1210 | 0.81 (0.74-0.88) | +0.09 (+0.04 to +0.15) | 0.42 | 1.19 | 2.07 | 0.27 | 0.00 | 1.36 |
| stage | 1248 | 0.79 (0.71-0.86) | +0.07 (+0.04 to +0.11) | 0.36 | 1.18 | 2.03 | 0.35 | 0.00 | 1.42 |
| net-h24 | 1355 | 0.74 (0.66-0.82) | +0.02 (-0.02 to +0.07) | 0.35 | 1.15 | 1.77 | 0.31 | 0.00 | 1.21 |
| net | 1400 | 0.71 (0.65-0.79) | 0 | 0.35 | 1.14 | 1.65 | 0.22 | 0.00 | 1.29 |

Rank correlation with Elo: -0.94. Every rung but `expert-old-belief` and `net-h24` loses
measurably more than `net` on the same positions; those two are the nearest to `net` by Elo
too. The middle rungs (`medium` to `stage`, Elo 957-1248) sit within 0.06 of each other; Task
40's per-hand Elo also has them nearly level (137-142). Two orders differ from the Elo: `easy`
ties `net-t5.92` (1.09 against 1.08, Elo -461 against -29), and `medium` sits just below
`hard`. A likely reason for `easy` (not measured): it loses its games through deal-ins at
the end of hands it never folds, a cost that falls on few decisions and that the depth-4 leaf
may not see.

Replay check: asked again on their own band's positions, the fixed bots repeat their played
move 100 % (`easy`, `medium`, `hard`), the searches 91-94 % (they sample). The greedy network
repeats only 92 % (`net`) and 100 % (`net-h24`). Inferred, not checked: the hands were played
with the first run's frozen `_core` (from a4cf212) and this pool used the stable run's (from
c65840a); a small change in the network's inputs between the two would flip near-tied top
moves. The pool asks every rung under one build, so the comparison holds.

### 2.5 What follows for the grade lines (Task 43)

- The loss against the stronger bot's move mostly measures that bot's noise. It is unfit for
  grades at today's budget; making its pick steady takes about 19 times the samples (§1a,
  about 680 thread-h for these hands).
- The loss against the stable search's own best is a sound per-move score. But a band's or a
  player's average depends on the positions they reach. Comparing players needs the same
  positions (as in 2.4), or a loss divided by what the position puts at stake (2.2: rank
  correlation -0.82, levels off above Elo 1100).
- The choice of loss for the lines is Brian's: `docs/inbox.md`, "Should the grade lines
  score a move against the stable search's own best move?". Task 43 was not started.


## 3. The steady search against the stronger search as players (Task 42c, 2026-12-06)

Source: `runs/p13_budget/players.json` (`python experiments/search_players.py report`). Same walls
for each comparison, seats rotated, as in Task 39. Hands are 4 seatings a wall.

| Search | Hands | Points a hand over three raw networks (95 % range) | Time a decision (native, median / 95th percentile) |
|---|---|---|---|
| stronger: `k3-n128-fast-full` | 10,000 | +1.34 [+0.59, +2.16] | 248 / 450 ms |
| steady: `k3-n64-fast-d4`, distilled value head | 10,000 | +0.77 [-0.10, +1.69] | 457 / 560 ms |

Head to head (two seats each, 1,600 walls, 6,400 hands): steady minus stronger = **+0.15 points a
hand [-1.39, +1.68]**. The job cost 64 thread-hours.

**The ranges overlap: the steady search is not shown to be worse than the stronger one as a
player.** The head-to-head range includes 0 and its centre slightly favours the steady search.
Against the raw network the stronger one's gain is larger (+1.34 against +0.77), but the two
ranges overlap and the head-to-head difference is the direct test. By Brian's rule of
2026-12-05/06 ("unless the benchmark returns that steady is not worse than best"), the picker in
Task 43b therefore changes: the decision may come from the steady search.

Hand count: the head-to-head range is ±1.53, not under ±1. The planned 1,600 walls were all
played (per-wall SD about 20 points: ±1 needs about 3,700 walls, about 150 thread-hours more). I
stopped there because the answer to the question (is steady worse?) is already "not shown", and a
tighter range would only separate a difference under 1.5 points a hand.

Time: the steady search is slower a decision here (457 ms against 248 ms, one searcher, native).
No grade line, rating or app setting changed.

## 4. Spot puzzles from the mistakes and the re-solved old pool (Task 44, 2026-12-06)

Source: `runs/p13_puzzles/counts.json` (`python experiments/mistake_puzzles.py build`); the file is
`drills/mahjong-puzzles-v2.json`. Grade lines 0.5 / 1 / 3.5 / 5.5 points (the proposal of Task 43b,
not yet confirmed by Brian). Solves: job 905 (about 10 CPU-hours).

| Part | Count |
|---|---|
| Bot-mistake candidates (from the 150-hand bands of Task 42) | 474 |
| ... that the deeper solve (2 new seeds, 4 x samples) agrees with | 360 |
| Old pool puzzles re-solved under today's rules | 2,063 |
| ... kept 855, re-answered 28, dropped 1,180 (1,177 "best not clear", 3 "does not restore") | 883 kept |
| Duplicates by position key | 0 |
| **Puzzles in the file** | **1,243** (bot_mistake 360, pool 883), 7.4 MB |

Puzzle rating range -761 to 1,700 (slope 0.00127 per rating point).

**Shortfalls against the bar (stated, not hidden):**
- Total 1,243 against 2,000 wanted. The old pool lost 57 % of its puzzles, mostly because the best
  move is no longer clear under today's lines.
- Every band is under 150: see `counts.json` `bands` (easy 47, net-t5.92 66, net-t4.47 66,
  net-t3.07 47, medium 11, hard 27, expert-old-belief 10, others 10-30). The 150-hand bands give only 21-87
  candidates a band.
- Themes under 30: `mj_defence` 27, `mj_reach_faan` 11, `mj_efficient_discards` 15. The rest are
  `mj_claim_or_not` 777, `mj_wait_shape` 159, `mj_mixed` 131, `mj_honours` 123.
- Closing the gap needs more labelled hands per band (Task 42 ran 150 a band), about 100+ CPU-hours.

### 4.1 Ratings that spread, on the agreed scale (Task 44b, 2026-12-06)

The table above and its rating range describe Task 44's file. Task 44b rebuilt it: the counts below
replace them. Grade lines 0.5 / 2 / 6 / 9 points (Brian's choice, Task 46d). Rungs: queue job 928
(`hk-44b-rungs`, about 6 minutes on 8 threads). Source: `runs/p13_puzzles/counts.json`.

**The rule.** A puzzle's rating is where the bots, ordered by strength on the `top` scale (411 walls,
luck weight 2.2), first pick a good-or-better move often enough: halfway between a random mover's
chance and certain.

**Example.** `mahjong-p100160-5` offers two moves: pass (best) or chow 5s6s7s (inaccuracy). A random
mover passes half the time, so the bar is 0.75. `easy` (-54) never passes; the temperature rungs
from -82 up pass 95-100 % of the time. After the ordering fix that pools `easy` with its neighbour,
the line crosses 0.75 between -54 and 315: rating 155.

**What changed in the file:**
- 148 puzzles are dropped: under the 2-point "good" line, every legal move in them is good, so they
  have no wrong answer to rate. All 148 came from the old pool (`mj_claim_or_not`).
- The file now holds **1,095 puzzles** (pool 735, bot mistakes 360), 7.0 MB; 564 have only two
  legal moves.
- Ratings run from -398 to 3,019. No puzzle sits on the floor.

| Rating band (points) | Puzzles |
|---|---|
| -750 to -251 | 186 |
| -250 to 249 | 499 |
| 250 to 749 | 95 |
| 750 to 1,249 | 10 |
| 1,250 to 1,749 | 40 |
| 1,750 to 2,249 | 3 |
| 2,250 to 2,749 | 121 |
| 2,750 to 3,019 | 141 (116 on the ceiling) |

**Bar not met: 116 of 1,095 (10.6 %) sit on the ceiling, against under 10 %.** On these, even the
strongest rung (`expert-knee`, 3,019) misses the bar. On 96 of the 123 such puzzles before the drop,
it picks a good move less often than a random mover would, and most strong rungs score 0. So the
stored answer likely contradicts every strong bot, rather than the puzzle being above 3,019. Task 44c
rebuilds the file under the app's new search and re-runs this check (orchestrator's call).

Themes under 30 after the drop: `mj_defence` 27, `mj_reach_faan` 11, `mj_efficient_discards` 15
(`mj_claim_or_not` now 629).

### 4.2 Rebuilt under the steady search (Task 44c, 2026-12-07)

The counts below replace 4.1's. The steady search (`k3-n64-fast-d4`, distilled value head) names
every answer and prices every option; each option in the file carries its EV and standard error
(`options`). Grade lines 0.5 / 2 / 6 / 9 points (Brian, "option (e) then"). Rating rule as in 4.1.
Solves: queue job 1049 (`hk-44c-steady-puzzles`, 38 minutes on 8 threads). Source:
`runs/p13_puzzles_steady/counts.json`.

| Part | Count |
|---|---|
| Bot-mistake candidates (bot loss and lead of 2+ points) | 1,173 |
| ... that the deep check (steady search, 4 x samples, 2 new seeds) agrees with | 938 |
| ... shipped (bot loss and lead of 6+ points) | 201 |
| ... 2-to-6-point mistakes, solved but kept in the side file | 355 |
| Old pool puzzles re-solved | 2,063 |
| ... kept 718, re-answered 51, dropped 1,294 (1,291 "best not clear", 3 "does not restore") | 769 kept |
| Dropped: every legal move good (no wrong answer) | 0 |
| Dropped: `expert-knee` answers well less often than a random mover | 396 (382 bot mistakes, 14 pool) |
| Duplicates by position key | 0 |
| **Puzzles in the file** | **956** (pool 755, bot_mistake 201), 6.0 MB; 493 with two legal moves |

Ratings run from -396 to 3,019. No puzzle sits on the floor.

| Rating band (points) | Puzzles |
|---|---|
| -750 to -251 | 182 |
| -250 to 249 | 488 |
| 250 to 749 | 96 |
| 750 to 1,249 | 3 |
| 1,250 to 1,749 | 40 |
| 1,750 to 2,249 | 3 |
| 2,250 to 2,749 | 112 |
| 2,750 to 3,019 | 32 (19 on the ceiling) |

**The ceiling check.** 19 of 956 (2.0 %) sit on the ceiling, against under 10 %: the bar is met. The
check from 4.1 (the strongest rung picks a good move less often than random) now drops 396 puzzles
before rating, so none in the file fails it. On the 19 ceiling puzzles, `expert-knee` picks a good
move as often as random or more (for example 0.38 against 0.14).

**Where the drops come from.** 382 of the 938 agreed bot mistakes fail the check: the steady search's
answer differs from what every strong rung plays. Those positions test the search against the
network, not a player against a clear answer, so they stay out.

**Shortfalls against the bar (stated, not hidden):**
- Total 956 against 2,000 wanted.
- Every band is under 150 (easy 13, net-t5.92 46, net-t4.47 56, net-t3.07 30, the rest 3-12).
- Themes under 30: `mj_defence` 24, `mj_reach_faan` 11, `mj_efficient_discards` 4 (`mj_claim_or_not`
  542, `mj_wait_shape` 172, `mj_mixed` 117, `mj_honours` 86).

**Seeing graded puzzles.** This lab has no page for them. hk-games' mahjong drill screen shows them
after `hkgames import-puzzles mahjong <file>` (hk-games' own step).
