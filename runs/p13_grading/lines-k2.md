## Lines for the app's search (`k2-n64-fast-full`, Task 46e)

Source `runs/p13_mistakes_k2`: 70748 decisions, 5909 graded (not forced, not flat under the app's rule). Every decision restricted to the network's top 2 moves plus the move played; best = the highest mean of that set. Paired errors are exact on 99.6 % of graded decisions (the rest an upper bound; the noise uses exact ones only).

Rule (grading-template.md §5.3): 15.09 / 20.58 / 39.93 / 40.11; rounded to 0.5 and lifted to 1.5x the line below: **15 / 22.5 / 40 / 60**.

| Band | Elo | Graded | Best (loss 0) | 10 % | 5 % | 3 % | 1 % | noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| easy |  | 479 | 43.2 % | 25.44 | 32.54 | 43.94 | 55.67 | 12.046 |
| net-t5.92 |  | 469 | 42.6 % | 33.72 | 43.26 | 50.43 | 71.28 | 16.369 |
| net-t4.47 |  | 534 | 49.8 % | 30.58 | 42.88 | 63.11 | 90.39 | 15.844 |
| net-t3.07 |  | 579 | 65.8 % | 23.72 | 31.91 | 39.43 | 54.47 | 15.017 |
| medium |  | 546 | 65.0 % | 23.30 | 33.35 | 40.11 | 50.55 | 14.494 |
| hard |  | 524 | 69.8 % | 23.74 | 31.83 | 36.77 | 43.33 | 15.167 |
| expert-old-belief |  | 579 | 72.5 % | 20.83 | 31.65 | 35.04 | 53.25 | 15.585 |
| expert-old |  | 578 | 73.2 % | 20.20 | 28.71 | 33.51 | 45.99 | 15.950 |
| stage |  | 548 | 72.6 % | 20.75 | 29.00 | 37.75 | 45.79 | 15.352 |
| net-h24 |  | 515 | 70.3 % | 22.88 | 30.14 | 39.74 | 58.21 | 16.448 |
| net |  | 558 | 74.0 % | 20.58 | 31.35 | 39.93 | 62.07 | 15.931 |

Trivial decisions (forced, or flat under the app's rule on the scored set):

| Band | Decisions | Forced | Flat | Trivial |
|---|---:|---:|---:|---:|
| easy | 7745 | 0.0 % | 93.8 % | 93.8 % |
| net-t5.92 | 7496 | 0.0 % | 93.7 % | 93.7 % |
| net-t4.47 | 6993 | 0.0 % | 92.3 % | 92.4 % |
| net-t3.07 | 6695 | 0.0 % | 91.3 % | 91.4 % |
| medium | 6507 | 0.0 % | 91.6 % | 91.6 % |
| hard | 5955 | 0.0 % | 91.2 % | 91.2 % |
| expert-old-belief | 5893 | 0.0 % | 90.2 % | 90.2 % |
| expert-old | 5963 | 0.0 % | 90.3 % | 90.3 % |
| stage | 6185 | 0.0 % | 91.1 % | 91.1 % |
| net-h24 | 5649 | 0.0 % | 90.9 % | 90.9 % |
| net | 5667 | 0.0 % | 90.2 % | 90.2 % |

Word shares over graded decisions, derived 15 / 22.5 / 40 / 60:

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 71.4 % | 15.7 % | 9.6 % | 2.7 % | 0.6 % |
| net-t5.92 | 60.8 % | 17.5 % | 16.0 % | 4.1 % | 1.7 % |
| net-t4.47 | 65.4 % | 16.1 % | 12.7 % | 2.6 % | 3.2 % |
| net-t3.07 | 78.6 % | 10.4 % | 8.1 % | 2.2 % | 0.7 % |
| medium | 80.0 % | 9.7 % | 7.1 % | 2.7 % | 0.4 % |
| hard | 80.7 % | 8.0 % | 9.4 % | 1.9 % | 0.0 % |
| expert-old-belief | 83.2 % | 8.1 % | 6.2 % | 1.7 % | 0.7 % |
| expert-old | 84.4 % | 6.7 % | 6.7 % | 1.7 % | 0.3 % |
| stage | 81.8 % | 9.1 % | 6.6 % | 2.0 % | 0.5 % |
| net-h24 | 78.6 % | 10.7 % | 7.8 % | 1.9 % | 1.0 % |
| net | 83.5 % | 7.7 % | 5.9 % | 1.6 % | 1.3 % |

Word shares over graded decisions, (e) 0.5 / 2 / 6 / 9:

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 43.4 % | 0.8 % | 4.8 % | 5.8 % | 45.1 % |
| net-t5.92 | 42.9 % | 0.2 % | 3.0 % | 3.6 % | 50.3 % |
| net-t4.47 | 49.8 % | 0.4 % | 1.5 % | 3.9 % | 44.4 % |
| net-t3.07 | 65.8 % | 0.0 % | 1.4 % | 2.2 % | 30.6 % |
| medium | 65.2 % | 0.2 % | 1.5 % | 2.4 % | 30.8 % |
| hard | 69.8 % | 0.0 % | 0.8 % | 2.1 % | 27.3 % |
| expert-old-belief | 72.7 % | 0.0 % | 1.4 % | 1.6 % | 24.4 % |
| expert-old | 73.2 % | 0.2 % | 0.9 % | 1.6 % | 24.2 % |
| stage | 72.6 % | 0.2 % | 0.4 % | 1.1 % | 25.7 % |
| net-h24 | 70.3 % | 0.0 % | 0.0 % | 1.6 % | 28.2 % |
| net | 74.0 % | 0.0 % | 0.5 % | 1.4 % | 24.0 % |

Word shares over graded decisions, (a) 0.5 / 1 / 3.5 / 5.5:

| Band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| easy | 43.4 % | 0.2 % | 1.9 % | 2.1 % | 52.4 % |
| net-t5.92 | 42.9 % | 0.0 % | 1.3 % | 1.3 % | 54.6 % |
| net-t4.47 | 49.8 % | 0.4 % | 0.6 % | 0.4 % | 48.9 % |
| net-t3.07 | 65.8 % | 0.0 % | 0.3 % | 0.9 % | 33.0 % |
| medium | 65.2 % | 0.2 % | 0.2 % | 1.3 % | 33.2 % |
| hard | 69.8 % | 0.0 % | 0.4 % | 0.2 % | 29.6 % |
| expert-old-belief | 72.7 % | 0.0 % | 0.2 % | 1.0 % | 26.1 % |
| expert-old | 73.2 % | 0.0 % | 0.5 % | 0.5 % | 25.8 % |
| stage | 72.6 % | 0.0 % | 0.4 % | 0.2 % | 26.8 % |
| net-h24 | 70.3 % | 0.0 % | 0.0 % | 0.0 % | 29.7 % |
| net | 74.0 % | 0.0 % | 0.2 % | 0.0 % | 25.8 % |

Repeatability (the same decision graded again on a new seed; graded decisions):

| Lines | Checked | Same word | Same best move | Same trivial flag |
|---|---:|---:|---:|---:|
| derived 15 / 22.5 / 40 / 60 | 303 | 74.6 % | 71.3 % | 89.9 % |
| (e) 0.5 / 2 / 6 / 9 | 303 | 67.0 % | 71.3 % | 89.9 % |
| (a) 0.5 / 1 / 3.5 / 5.5 | 303 | 71.9 % | 71.3 % | 89.9 % |

Label time (`score_all`, every legal move priced, one thread, beside other jobs): mean 0.50 s, median 0.38 s, 95th percentile 1.26 s over 70743 decisions. The app prices 2-3 moves, so a graded decision costs less.
