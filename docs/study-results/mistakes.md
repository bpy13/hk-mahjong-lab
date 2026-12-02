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
