# Task 43: the luck estimate and the luck-removed rating (2026-12-06)

5600 hands on 1400 walls, ABAB with four rotations a wall; 57.2 draw terms a hand after the four start terms; 11.43 thread-h of play, 10.06 of luck terms.

Session length for `expert` at 3000: **443 walls** (265 is the shared config; raw points would need 519, Task 40's term 758). Hands for +-100: 15,275 (+-300: 1,698); on raw points 17,895.

| bot | hands | **rating** | 95 % range | raw (265) | old term (265) | new term (265) | start only | draws only | half A | half B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 1400 | **-750** | [-750, -750] | -750 | -750 | -750 | -750 | -750 | -750 | -750 |
| easy | 1400 | **-40** | [-306, 201] | -217 | -386 | -201 | -224 | -192 | -253 | 174 |
| medium | 1400 | **2139** | [1909, 2540] | 1282 | 857 | 1485 | 1286 | 1479 | 2362 | 2154 |
| hard | 1400 | **2394** | [2167, 2740] | 1568 | 1059 | 1681 | 1572 | 1676 | 2438 | 2458 |
| expert-old | 1400 | **2594** | [2370, 2907] | 1640 | 1141 | 1837 | 1644 | 1830 | 2683 | 2582 |
| net-h24 | 1400 | **2700** | [2440, 3003] | 1738 | 1246 | 1919 | 1741 | 1913 | 2822 | 2740 |
| net | 1400 | **2834** | [2560, 3115] | 1823 | 1330 | 2022 | 1832 | 2008 | 2814 | 3026 |
| expert | 1400 | **3000** | [2780, 3251] | 1931 | 1467 | 2150 | 1945 | 2131 | 3331 | 2821 |

Half A / half B: the same bot rated from the hands of rotations 0 and 2 alone and from those of rotations 1 and 3 alone (random pinned in each); between the halves every pairing's two bots swap seat pairs, so equal play must come out equal within the halves' ranges (about 1.4 x the full range).

## Variance

| term | seats | score SD | margin SD | cut |
|---|---:|---:|---:|---:|
| raw | 22400 | 52.0 | 52.0 | 0.0 % |
| old | 22400 | 52.0 | 58.5 | -26.7 % |
| new | 22400 | 52.0 | 47.6 | 16.0 % |
| start_only | 22400 | 52.0 | 51.5 | 1.6 % |
| draws_only | 22400 | 52.0 | 48.1 | 14.4 % |

Best luck weight by least squares: 2.20 (1 = the term is on the points scale).

Mean luck by seat and by bot (should be 0 within about 2 SE):

|  | mean | SE | n |
|---|---:|---:|---:|
| seat 0 | -0.23 | 0.15 | 5600 |
| seat 1 | -0.15 | 0.15 | 5600 |
| seat 2 | +0.17 | 0.15 | 5600 |
| seat 3 | +0.20 | 0.15 | 5600 |
| random | -0.03 | 0.12 | 2800 |
| easy | +0.30 | 0.15 | 2800 |
| medium | -0.39 | 0.19 | 2800 |
| hard | +0.27 | 0.22 | 2800 |
| expert-old | -0.03 | 0.25 | 2800 |
| net-h24 | -0.01 | 0.23 | 2800 |
| net | -0.02 | 0.26 | 2800 |
| expert | -0.11 | 0.24 | 2800 |

## Pairings: variance cut of the seat difference, and the per-hand win share

`a` ahead: the share of seat pairs where `a`'s adjusted result beat `b`'s (ties half); model: what the session model predicts for one hand from the fitted gap (`deal_expected`), which the hand-by-hand update assumes.

| a | b | walls | SD raw | SD new | cut new | cut old | `a` ahead | model |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| easy | expert | 50 | 71.2 | 65.5 | 15 % | -39 % | 22 % | 31 % |
| easy | expert-old | 50 | 68.4 | 64.3 | 12 % | -44 % | 25 % | 34 % |
| easy | hard | 50 | 69.1 | 66.8 | 7 % | -34 % | 24 % | 35 % |
| easy | medium | 50 | 71.6 | 63.3 | 22 % | -27 % | 30 % | 36 % |
| easy | net | 50 | 66.8 | 62.6 | 12 % | -60 % | 22 % | 32 % |
| easy | net-h24 | 50 | 89.7 | 84.3 | 12 % | -46 % | 25 % | 33 % |
| easy | random | 50 | 44.1 | 43.6 | 2 % | -147 % | 58 % | 54 % |
| expert | expert-old | 50 | 94.8 | 87.4 | 15 % | -19 % | 50 % | 53 % |
| expert | hard | 50 | 97.3 | 84.7 | 24 % | -20 % | 52 % | 54 % |
| expert | medium | 50 | 100.6 | 94.6 | 12 % | -34 % | 56 % | 55 % |
| expert | net | 50 | 96.0 | 87.3 | 17 % | 9 % | 52 % | 51 % |
| expert | net-h24 | 50 | 85.1 | 75.3 | 22 % | -11 % | 48 % | 52 % |
| expert | random | 50 | 68.6 | 64.6 | 11 % | -31 % | 82 % | 72 % |
| expert-old | hard | 50 | 74.5 | 67.5 | 18 % | -15 % | 50 % | 51 % |
| expert-old | medium | 50 | 94.7 | 85.3 | 19 % | -22 % | 53 % | 53 % |
| expert-old | net | 50 | 83.1 | 73.2 | 22 % | -17 % | 47 % | 48 % |
| expert-old | net-h24 | 50 | 102.6 | 94.9 | 15 % | -23 % | 46 % | 49 % |
| expert-old | random | 50 | 86.1 | 76.8 | 20 % | -64 % | 78 % | 70 % |
| hard | medium | 50 | 83.0 | 78.0 | 12 % | -55 % | 57 % | 52 % |
| hard | net | 50 | 81.6 | 74.4 | 17 % | -29 % | 43 % | 47 % |
| hard | net-h24 | 50 | 102.5 | 91.3 | 21 % | -19 % | 45 % | 48 % |
| hard | random | 50 | 66.4 | 63.5 | 8 % | -92 % | 78 % | 69 % |
| medium | net | 50 | 61.7 | 56.3 | 17 % | -125 % | 47 % | 46 % |
| medium | net-h24 | 50 | 80.6 | 72.9 | 18 % | -10 % | 48 % | 46 % |
| medium | random | 50 | 56.2 | 53.3 | 10 % | -92 % | 79 % | 68 % |
| net | net-h24 | 50 | 114.3 | 100.8 | 22 % | 32 % | 56 % | 51 % |
| net | random | 50 | 75.8 | 70.2 | 14 % | -32 % | 82 % | 72 % |
| net-h24 | random | 50 | 76.2 | 69.4 | 17 % | -51 % | 79 % | 71 % |

## A player's rating hand by hand (session as above)

Two forms at each `k`: `win_loss` is the shared config's `deal_update` (1 / 0.5 / 0 against each other seat, step `k / sqrt(N)`); `margin` moves by the standardised adjusted difference minus the gap the ratings predict, at the step that converges as fast (`PDF0 * k / sqrt(N)`, SD of the adjusted seat difference pooled over the pairings). Hands in a seeded random order. `steady mean` is where a player of the fitted strength settles (second half of the path from the fitted rating).

**net** (2800 hands, fitted 2834, sigma 78.3):

| k | form | step a hand | after 10 | 50 | 100 | 200 | 500 | all | hands to halfway | steady mean | jitter SD (steady) | largest move |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | win_loss | 0.95 | 1506 | 1512 | 1519 | 1537 | 1606 | 2072 | not reached | 2971 | 37 | 1.3 |
| 20 | margin | 0.38 | 1503 | 1504 | 1509 | 1526 | 1567 | 1835 | not reached | 2793 | 10 | 4.7 |
| 100 | win_loss | 4.75 | 1530 | 1561 | 1590 | 1678 | 1979 | 3189 | 663 | 3280 | 117 | 7.0 |
| 100 | margin | 1.90 | 1517 | 1517 | 1545 | 1625 | 1805 | 2454 | 994 | 2684 | 47 | 23.1 |
| 400 | win_loss | 19.00 | 1621 | 1732 | 1826 | 2098 | 2858 | 3727 | 226 | 3504 | 276 | 29.2 |
| 400 | margin | 7.58 | 1566 | 1564 | 1667 | 1929 | 2394 | 2690 | 438 | 2578 | 214 | 90.4 |

**medium** (2800 hands, fitted 2139, sigma 78.3):

| k | form | step a hand | after 10 | 50 | 100 | 200 | 500 | all | hands to halfway | steady mean | jitter SD (steady) | largest move |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | win_loss | 0.95 | 1497 | 1494 | 1499 | 1518 | 1561 | 1780 | not reached | 2209 | 18 | 1.2 |
| 20 | margin | 0.38 | 1496 | 1497 | 1498 | 1502 | 1524 | 1617 | not reached | 2078 | 9 | 4.2 |
| 100 | win_loss | 4.75 | 1487 | 1471 | 1498 | 1588 | 1776 | 2329 | 550 | 2366 | 53 | 6.5 |
| 100 | margin | 1.90 | 1482 | 1484 | 1491 | 1513 | 1609 | 1861 | 2692 | 1947 | 23 | 20.9 |
| 400 | win_loss | 19.00 | 1447 | 1388 | 1505 | 1830 | 2298 | 2612 | 200 | 2480 | 120 | 26.9 |
| 400 | margin | 7.58 | 1431 | 1442 | 1480 | 1556 | 1807 | 2087 | 331 | 1882 | 83 | 83.8 |

