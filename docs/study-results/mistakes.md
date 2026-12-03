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

## 1. Every rung, the Task 39 reference (Task 42, 2026-12-03)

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

Share of graded decisions with loss above each line (0.3 / 1 / 3 / 8), and how often the grade word holds when the decision is labelled again:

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


Histograms (share of graded decisions by the played move's loss, log scale; dashed: today's
lines):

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
