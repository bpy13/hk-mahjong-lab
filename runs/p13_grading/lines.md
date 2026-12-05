## Trivial decisions

| Band | Elo | Decisions | Forced | Flat | Trivial | Graded |
|---|---:|---:|---:|---:|---:|---:|
| easy | -461 | 15,687 | 0.0 % | 21.2 % | 21.2 % | 12,367 |
| net-t5.92 | -29 | 15,326 | 0.0 % | 28.5 % | 28.5 % | 10,958 |
| net-t4.47 | 328 | 13,741 | 0.0 % | 26.2 % | 26.2 % | 10,138 |
| net-t3.07 | 938 | 13,301 | 0.0 % | 24.1 % | 24.1 % | 10,099 |
| medium | 957 | 13,013 | 0.0 % | 24.0 % | 24.0 % | 9,896 |
| hard | 1135 | 11,971 | 0.0 % | 21.6 % | 21.6 % | 9,385 |
| expert-old-belief | 1184 | 11,633 | 0.0 % | 20.5 % | 20.5 % | 9,254 |
| expert-old | 1210 | 11,640 | 0.0 % | 20.6 % | 20.6 % | 9,237 |
| stage | 1248 | 12,344 | 0.0 % | 19.8 % | 19.8 % | 9,900 |
| net-h24 | 1355 | 11,452 | 0.0 % | 19.8 % | 19.8 % | 9,187 |
| net | 1400 | 11,505 | 0.0 % | 18.6 % | 18.6 % | 9,363 |

## Lines, Brian's rule (loss against the stronger bot's pick, floored at 0)

Noise (median 95 % half-width of a graded non-best move's stable loss): 0.595; the file's paired error against the pick, an upper bound: 0.847. Loss exceeded on a share of each band's graded decisions, and the share at 0 (Best):

| Band | Elo | Best (loss 0) | 10 % | 5 % | 3 % | 1 % | noise | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | -461 | 57.8 % | 0.71 | 1.38 | 2.07 | 4.40 | 0.267 | 0.415 |
| net-t5.92 | -29 | 60.2 % | 1.13 | 2.83 | 4.79 | 12.89 | 0.484 | 0.729 |
| net-t4.47 | 328 | 64.1 % | 1.26 | 3.22 | 5.16 | 12.32 | 0.642 | 0.916 |
| net-t3.07 | 938 | 68.4 % | 1.05 | 2.70 | 4.60 | 11.58 | 0.809 | 1.063 |
| medium | 957 | 68.3 % | 0.80 | 1.99 | 3.29 | 8.13 | 0.726 | 1.034 |
| hard | 1135 | 69.8 % | 0.79 | 2.10 | 3.39 | 7.33 | 0.735 | 0.987 |
| expert-old-belief | 1184 | 71.1 % | 0.71 | 1.73 | 2.93 | 7.39 | 0.699 | 0.979 |
| expert-old | 1210 | 70.3 % | 0.74 | 2.05 | 3.57 | 9.11 | 0.728 | 1.016 |
| stage | 1248 | 72.2 % | 0.78 | 2.17 | 3.63 | 9.34 | 0.909 | 1.230 |
| net-h24 | 1355 | 73.4 % | 0.71 | 1.96 | 3.38 | 9.86 | 0.846 | 1.176 |
| net | 1400 | 73.6 % | 0.76 | 2.07 | 3.43 | 10.54 | 0.896 | 1.216 |

Rule: 0.59 / 0.76 / 3.43 / 3.29; rounded to 0.5 and lifted to 1.5x the line below: **0.5 / 1 / 3.5 / 5.5** (today 0.3 / 1 / 3 / 8).

Word shares over graded decisions, today's lines (0.3 / 1 / 3 / 8):

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 78.4 % | 14.6 % | 5.2 % | 1.5 % | 0.3 % |
| net-t5.92 | 77.5 % | 11.5 % | 6.2 % | 3.1 % | 1.8 % |
| net-t4.47 | 78.3 % | 10.2 % | 6.2 % | 3.6 % | 1.8 % |
| net-t3.07 | 80.9 % | 8.8 % | 5.8 % | 2.9 % | 1.6 % |
| medium | 81.7 % | 9.5 % | 5.4 % | 2.3 % | 1.0 % |
| hard | 82.6 % | 9.1 % | 5.0 % | 2.5 % | 0.9 % |
| expert-old-belief | 83.6 % | 8.8 % | 4.7 % | 2.1 % | 0.9 % |
| expert-old | 83.4 % | 8.5 % | 4.5 % | 2.3 % | 1.2 % |
| stage | 83.7 % | 7.6 % | 5.0 % | 2.5 % | 1.2 % |
| net-h24 | 84.5 % | 7.3 % | 4.7 % | 2.2 % | 1.3 % |
| net | 83.6 % | 7.9 % | 5.0 % | 2.0 % | 1.4 % |

Word shares over graded decisions, these lines (0.5 / 1 / 3.5 / 5.5):

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 85.9 % | 7.1 % | 5.6 % | 0.8 % | 0.7 % |
| net-t5.92 | 82.9 % | 6.1 % | 6.9 % | 1.4 % | 2.6 % |
| net-t4.47 | 83.1 % | 5.4 % | 6.9 % | 1.7 % | 2.8 % |
| net-t3.07 | 85.1 % | 4.6 % | 6.3 % | 1.4 % | 2.6 % |
| medium | 86.2 % | 5.0 % | 5.9 % | 1.2 % | 1.6 % |
| hard | 86.6 % | 5.0 % | 5.4 % | 1.4 % | 1.6 % |
| expert-old-belief | 87.5 % | 4.9 % | 5.1 % | 1.1 % | 1.4 % |
| expert-old | 87.4 % | 4.6 % | 5.0 % | 1.1 % | 2.0 % |
| stage | 87.1 % | 4.3 % | 5.5 % | 1.2 % | 1.9 % |
| net-h24 | 87.8 % | 4.0 % | 5.3 % | 1.0 % | 1.9 % |
| net | 86.8 % | 4.8 % | 5.5 % | 0.9 % | 2.0 % |

Repeatability: the same word on a new seed 82.3 % under today's lines, **86.2 %** under these (6,337 relabelled decisions); under the uniform belief 82.1 % and 86.0 % (5,466).

Alternatives (pooled word shares great / good / inaccuracy / mistake / blunder; same word on a new seed):

| Lines | great | good | inaccuracy | mistake | blunder | Same word |
|---|---:|---:|---:|---:|---:|---:|
| step 0.1: 0.6 / 0.9 / 3.4 / 5.1 | 87.5 % | 2.9 % | 6.4 % | 1.1 % | 2.1 % | 87.5 % |
| great from the paired bound: 1 / 1.5 / 3.5 / 5.5 | 91.1 % | 2.2 % | 3.6 % | 1.2 % | 1.9 % | 90.6 % |
| today: 0.3 / 1 / 3 / 8 | 81.5 % | 9.6 % | 5.3 % | 2.4 % | 1.2 % | 82.3 % |


## Lines, loss against the stable search's own best

Noise (median 95 % half-width of a graded non-best move's stable loss): 0.484. Loss exceeded on a share of each band's graded decisions, and the share at 0 (Best):

| Band | Elo | Best (loss 0) | 10 % | 5 % | 3 % | 1 % | noise | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | -461 | 24.8 % | 1.08 | 1.79 | 2.53 | 4.92 | 0.244 | 0.379 |
| net-t5.92 | -29 | 26.4 % | 1.90 | 3.78 | 6.06 | 14.07 | 0.372 | 0.557 |
| net-t4.47 | 328 | 31.6 % | 2.19 | 4.45 | 6.62 | 15.13 | 0.483 | 0.657 |
| net-t3.07 | 938 | 36.5 % | 2.03 | 4.16 | 6.23 | 14.10 | 0.595 | 0.757 |
| medium | 957 | 36.0 % | 1.77 | 3.25 | 4.76 | 9.48 | 0.570 | 0.720 |
| hard | 1135 | 38.8 % | 1.63 | 3.21 | 4.84 | 8.91 | 0.567 | 0.696 |
| expert-old-belief | 1184 | 39.1 % | 1.56 | 3.04 | 4.48 | 9.62 | 0.564 | 0.705 |
| expert-old | 1210 | 39.2 % | 1.70 | 3.48 | 5.25 | 11.45 | 0.590 | 0.681 |
| stage | 1248 | 40.9 % | 1.82 | 3.52 | 5.40 | 10.92 | 0.644 | 0.749 |
| net-h24 | 1355 | 42.1 % | 1.77 | 3.53 | 5.49 | 12.06 | 0.693 | 0.786 |
| net | 1400 | 42.1 % | 1.84 | 3.55 | 5.97 | 13.64 | 0.671 | 0.795 |

Rule: 0.48 / 1.84 / 5.97 / 4.76; rounded to 0.5 and lifted to 1.5x the line below: **0.5 / 2 / 6 / 9** (today 0.3 / 1 / 3 / 8).

Word shares over graded decisions, today's lines (0.3 / 1 / 3 / 8):

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 56.6 % | 32.4 % | 8.7 % | 1.9 % | 0.3 % |
| net-t5.92 | 59.0 % | 23.6 % | 10.8 % | 4.4 % | 2.2 % |
| net-t4.47 | 59.4 % | 22.2 % | 10.7 % | 5.4 % | 2.3 % |
| net-t3.07 | 62.4 % | 20.3 % | 10.3 % | 4.8 % | 2.2 % |
| medium | 61.9 % | 21.7 % | 10.8 % | 4.3 % | 1.3 % |
| hard | 64.7 % | 20.0 % | 9.9 % | 4.2 % | 1.3 % |
| expert-old-belief | 64.9 % | 20.4 % | 9.6 % | 3.7 % | 1.3 % |
| expert-old | 65.3 % | 19.5 % | 9.3 % | 4.1 % | 1.8 % |
| stage | 65.6 % | 18.5 % | 9.9 % | 4.4 % | 1.5 % |
| net-h24 | 65.3 % | 19.0 % | 9.7 % | 4.2 % | 1.8 % |
| net | 64.9 % | 18.9 % | 10.0 % | 4.1 % | 2.1 % |

Word shares over graded decisions, these lines (0.5 / 2 / 6 / 9):

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 73.7 % | 22.1 % | 3.6 % | 0.4 % | 0.2 % |
| net-t5.92 | 71.2 % | 19.2 % | 6.6 % | 1.1 % | 1.9 % |
| net-t4.47 | 70.1 % | 19.0 % | 7.4 % | 1.4 % | 2.0 % |
| net-t3.07 | 72.2 % | 17.6 % | 7.0 % | 1.1 % | 2.0 % |
| medium | 72.0 % | 19.1 % | 6.8 % | 1.0 % | 1.1 % |
| hard | 74.0 % | 17.6 % | 6.1 % | 1.3 % | 1.0 % |
| expert-old-belief | 74.4 % | 17.7 % | 5.8 % | 1.0 % | 1.1 % |
| expert-old | 74.5 % | 16.8 % | 6.1 % | 1.1 % | 1.5 % |
| stage | 74.2 % | 16.9 % | 6.3 % | 1.1 % | 1.4 % |
| net-h24 | 74.1 % | 16.9 % | 6.4 % | 1.0 % | 1.6 % |
| net | 73.2 % | 17.5 % | 6.3 % | 1.1 % | 1.8 % |

Repeatability: the same word on a new seed 66.0 % under today's lines, **75.6 %** under these (6,337 relabelled decisions); under the uniform belief 65.5 % and 74.6 % (5,466).

## Accuracy, APL and today's best-or-good share (Brian's rule, s = 5.05)

| Band | Elo | Graded | APL | per-game APL SD | Accuracy | per-game SD | Best-or-good (loss <= good) |
|---|---:|---:|---:|---:|---:|---:|---:|
| easy | -461 | 12,367 | 0.300 | 0.34 | 95.3 | 4.0 | 93.0 % |
| net-t5.92 | -29 | 10,958 | 0.680 | 0.95 | 93.2 | 4.8 | 89.0 % |
| net-t4.47 | 328 | 10,138 | 0.679 | 0.85 | 93.1 | 4.8 | 88.5 % |
| net-t3.07 | 938 | 10,099 | 0.591 | 0.81 | 93.8 | 4.9 | 89.7 % |
| medium | 957 | 9,896 | 0.443 | 0.63 | 94.9 | 4.2 | 91.2 % |
| hard | 1135 | 9,385 | 0.408 | 0.51 | 95.0 | 4.5 | 91.6 % |
| expert-old-belief | 1184 | 9,254 | 0.394 | 0.61 | 95.4 | 4.3 | 92.4 % |
| expert-old | 1210 | 9,237 | 0.494 | 0.97 | 94.9 | 4.7 | 91.9 % |
| stage | 1248 | 9,900 | 0.517 | 1.11 | 94.9 | 5.0 | 91.3 % |
| net-h24 | 1355 | 9,187 | 0.501 | 1.07 | 95.2 | 4.7 | 91.8 % |
| net | 1400 | 9,363 | 0.530 | 0.98 | 95.0 | 4.8 | 91.6 % |

Rating from APL (own positions): Elo = 1015 + (243) x ln(APL), RMS residual 587. Spearman with the rungs' Elo over bands: APL -0.04, accuracy 0.39, best-or-good share 0.26; over single games (one seat of one hand, 6,600): APL -0.11, accuracy 0.13.

## Own positions divided by the stake (Brian's rule)

| Band | Elo | Graded | Mean loss | Stake (random move's loss) | Loss / stake (95 % range) |
|---|---:|---:|---:|---:|---:|
| easy | -461 | 12,367 | 0.30 | 0.97 | 0.31 (0.28-0.34) |
| net-t5.92 | -29 | 10,958 | 0.68 | 1.81 | 0.38 (0.34-0.41) |
| net-t4.47 | 328 | 10,138 | 0.68 | 2.61 | 0.26 (0.24-0.29) |
| net-t3.07 | 938 | 10,099 | 0.59 | 3.06 | 0.19 (0.17-0.22) |
| medium | 957 | 9,896 | 0.44 | 2.85 | 0.16 (0.14-0.18) |
| hard | 1135 | 9,385 | 0.41 | 3.10 | 0.13 (0.12-0.15) |
| expert-old-belief | 1184 | 9,254 | 0.39 | 3.28 | 0.12 (0.11-0.13) |
| expert-old | 1210 | 9,237 | 0.49 | 3.45 | 0.14 (0.12-0.19) |
| stage | 1248 | 9,900 | 0.52 | 3.47 | 0.15 (0.12-0.18) |
| net-h24 | 1355 | 9,187 | 0.50 | 3.98 | 0.13 (0.10-0.15) |
| net | 1400 | 9,363 | 0.53 | 3.84 | 0.14 (0.11-0.16) |

Spearman with Elo: mean loss -0.04, loss / stake -0.79.

## The common pool (4,400 positions, every app bot's pick; Brian's rule)

| Bot | Elo | Mean loss (95 % range) | Minus `net` (95 % range) | Best | great | good | inaccuracy | mistake | blunder | Accuracy | Loss vs stable best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| easy | -461 | 0.70 (0.62-0.80) | +0.31 (+0.23 to +0.38) | 55.8 % | 77.8 % | 8.7 % | 9.2 % | 2.0 % | 2.3 % | 92.1 | 1.09 |
| medium | 957 | 0.44 (0.39-0.51) | +0.04 (-0.01 to +0.09) | 67.3 % | 85.7 % | 5.7 % | 5.6 % | 1.3 % | 1.7 % | 94.7 | 0.80 |
| hard | 1135 | 0.49 (0.42-0.57) | +0.09 (+0.05 to +0.14) | 67.6 % | 85.9 % | 5.6 % | 5.4 % | 1.4 % | 1.7 % | 94.6 | 0.83 |
| expert-old-belief | 1184 | 0.43 (0.37-0.50) | +0.03 (-0.01 to +0.08) | 68.9 % | 86.9 % | 5.3 % | 5.1 % | 1.3 % | 1.5 % | 95.1 | 0.77 |
| expert-old | 1210 | 0.46 (0.40-0.54) | +0.06 (+0.02 to +0.11) | 68.9 % | 86.7 % | 5.4 % | 4.9 % | 1.3 % | 1.6 % | 95.0 | 0.81 |
| stage | 1248 | 0.45 (0.39-0.52) | +0.05 (+0.02 to +0.09) | 70.2 % | 87.3 % | 4.9 % | 4.8 % | 1.2 % | 1.8 % | 95.1 | 0.79 |
| net-h24 | 1355 | 0.41 (0.36-0.48) | +0.01 (-0.02 to +0.06) | 71.0 % | 88.3 % | 4.4 % | 4.4 % | 1.4 % | 1.5 % | 95.4 | 0.74 |
| net | 1400 | 0.40 (0.34-0.47) | +0.00 (+0.00 to +0.00) | 71.5 % | 88.5 % | 4.5 % | 4.4 % | 1.2 % | 1.5 % | 95.5 | 0.71 |

Spearman with Elo over the eight bots: mean loss -0.74, accuracy 0.90, loss vs stable best -0.83.
