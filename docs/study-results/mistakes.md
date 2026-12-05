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
