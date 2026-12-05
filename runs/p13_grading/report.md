# Task 43: the luck estimate and the luck-removed rating (2026-12-06)

5600 hands on 1400 walls, ABAB with four rotations a wall; 57.2 draw terms a hand after the four start terms; 11.43 thread-h of play, 10.06 of luck terms.

Luck weight 2.2 (least-squares best 2.20). Session length for `expert` at 3000: **411 walls** (265 is the shared config; at weight 1 443; raw points would need 519, Task 40's term 758). Hands for +-100: 14,171 (+-300: 1,575); on raw points 17,895.

| bot | hands | **rating** | 95 % range | raw (265) | old term (265) | new term (265) | weight 1 (265) | start only | draws only | half A | half B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 1400 | **-750** | [-750, -750] | -750 | -750 | -750 | -750 | -750 | -750 | -750 | -750 |
| easy | 1400 | **-93** | [-334, 159] | -217 | -386 | -222 | -201 | -235 | -194 | -293 | 155 |
| medium | 1400 | **2206** | [1972, 2607] | 1282 | 857 | 1623 | 1485 | 1271 | 1631 | 2434 | 2208 |
| hard | 1400 | **2280** | [2046, 2622] | 1568 | 1059 | 1683 | 1681 | 1555 | 1697 | 2389 | 2313 |
| expert-old | 1400 | **2569** | [2321, 2894] | 1640 | 1141 | 1915 | 1837 | 1627 | 1922 | 2668 | 2605 |
| net-h24 | 1400 | **2679** | [2375, 2991] | 1738 | 1246 | 2003 | 1919 | 1725 | 2014 | 2795 | 2689 |
| net | 1400 | **2824** | [2583, 3127] | 1823 | 1330 | 2120 | 2022 | 1821 | 2115 | 2899 | 2915 |
| expert | 1400 | **2999** | [2796, 3249] | 1931 | 1467 | 2260 | 2150 | 1937 | 2243 | 3321 | 2825 |

Half A / half B: the same bot rated from the hands of rotations 0 and 2 alone and from those of rotations 1 and 3 alone (random pinned in each); between the halves every pairing's two bots swap seat pairs, so equal play must come out equal within the halves' ranges (about 1.4 x the full range).

## Variance

| term | seats | score SD | margin SD | cut |
|---|---:|---:|---:|---:|
| raw | 22400 | 52.0 | 52.0 | 0.0 % |
| old | 22400 | 52.0 | 58.5 | -26.7 % |
| new | 22400 | 52.0 | 45.7 | 22.8 % |
| new_w1 | 22400 | 52.0 | 47.6 | 16.0 % |
| start_only | 22400 | 52.0 | 51.4 | 2.2 % |
| draws_only | 22400 | 52.0 | 46.2 | 20.8 % |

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
| easy | expert | 50 | 71.2 | 63.5 | 20 % | -39 % | 23 % | 31 % |
| easy | expert-old | 50 | 68.4 | 62.7 | 16 % | -44 % | 27 % | 33 % |
| easy | hard | 50 | 69.1 | 67.8 | 4 % | -34 % | 26 % | 35 % |
| easy | medium | 50 | 71.6 | 57.0 | 36 % | -27 % | 30 % | 35 % |
| easy | net | 50 | 66.8 | 61.2 | 16 % | -60 % | 24 % | 32 % |
| easy | net-h24 | 50 | 89.7 | 81.0 | 18 % | -46 % | 25 % | 32 % |
| easy | random | 50 | 44.1 | 45.4 | -6 % | -147 % | 57 % | 54 % |
| expert | expert-old | 50 | 94.8 | 83.2 | 23 % | -19 % | 50 % | 53 % |
| expert | hard | 50 | 97.3 | 76.9 | 37 % | -20 % | 52 % | 55 % |
| expert | medium | 50 | 100.6 | 94.1 | 12 % | -34 % | 55 % | 55 % |
| expert | net | 50 | 96.0 | 82.1 | 27 % | 9 % | 53 % | 51 % |
| expert | net-h24 | 50 | 85.1 | 70.2 | 32 % | -11 % | 49 % | 52 % |
| expert | random | 50 | 68.6 | 63.0 | 16 % | -31 % | 80 % | 73 % |
| expert-old | hard | 50 | 74.5 | 64.1 | 26 % | -15 % | 50 % | 52 % |
| expert-old | medium | 50 | 94.7 | 77.9 | 32 % | -22 % | 54 % | 52 % |
| expert-old | net | 50 | 83.1 | 69.0 | 31 % | -17 % | 49 % | 48 % |
| expert-old | net-h24 | 50 | 102.6 | 93.6 | 17 % | -23 % | 47 % | 49 % |
| expert-old | random | 50 | 86.1 | 75.1 | 24 % | -64 % | 77 % | 71 % |
| hard | medium | 50 | 83.0 | 76.9 | 14 % | -55 % | 54 % | 50 % |
| hard | net | 50 | 81.6 | 72.4 | 21 % | -29 % | 42 % | 46 % |
| hard | net-h24 | 50 | 102.5 | 84.0 | 33 % | -19 % | 45 % | 47 % |
| hard | random | 50 | 66.4 | 63.7 | 8 % | -92 % | 75 % | 69 % |
| medium | net | 50 | 61.7 | 55.1 | 20 % | -125 % | 45 % | 46 % |
| medium | net-h24 | 50 | 80.6 | 67.6 | 30 % | -10 % | 49 % | 47 % |
| medium | random | 50 | 56.2 | 52.4 | 13 % | -92 % | 78 % | 69 % |
| net | net-h24 | 50 | 114.3 | 96.3 | 29 % | 32 % | 55 % | 51 % |
| net | random | 50 | 75.8 | 67.3 | 21 % | -32 % | 81 % | 72 % |
| net-h24 | random | 50 | 76.2 | 64.9 | 27 % | -51 % | 76 % | 71 % |

## A player's rating hand by hand (session as above)

Two forms at each `k`: `win_loss` is the shared config's `deal_update` (1 / 0.5 / 0 against each other seat, step `k / sqrt(N)`); `margin` moves by the standardised adjusted difference minus the gap the ratings predict, at the step that converges as fast (`PDF0 * k / sqrt(N)`, SD of the adjusted seat difference pooled over the pairings). Hands in a seeded random order. `steady mean` is where a player of the fitted strength settles (second half of the path from the fitted rating).

**net** (2800 hands, fitted 2824, sigma 75.4):

| k | form | step a hand | after 10 | 50 | 100 | 200 | 500 | all | hands to halfway | steady mean | jitter SD (steady) | largest move |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | win_loss | 0.99 | 1505 | 1512 | 1517 | 1534 | 1606 | 2049 | not reached | 2920 | 39 | 1.3 |
| 20 | margin | 0.39 | 1507 | 1507 | 1514 | 1529 | 1577 | 1850 | not reached | 2783 | 10 | 4.5 |
| 100 | win_loss | 4.93 | 1527 | 1558 | 1583 | 1664 | 1977 | 3090 | 703 | 3140 | 142 | 7.3 |
| 100 | margin | 1.97 | 1532 | 1535 | 1569 | 1639 | 1846 | 2444 | 941 | 2673 | 44 | 22.4 |
| 400 | win_loss | 19.73 | 1606 | 1720 | 1797 | 2051 | 2843 | 3536 | 234 | 3354 | 345 | 30.6 |
| 400 | margin | 7.87 | 1628 | 1630 | 1748 | 1957 | 2481 | 2583 | 434 | 2568 | 197 | 89.7 |

**medium** (2800 hands, fitted 2206, sigma 75.4):

| k | form | step a hand | after 10 | 50 | 100 | 200 | 500 | all | hands to halfway | steady mean | jitter SD (steady) | largest move |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | win_loss | 0.99 | 1497 | 1497 | 1502 | 1524 | 1576 | 1782 | not reached | 2259 | 11 | 1.3 |
| 20 | margin | 0.39 | 1497 | 1497 | 1497 | 1503 | 1530 | 1638 | not reached | 2133 | 9 | 5.1 |
| 100 | win_loss | 4.93 | 1486 | 1484 | 1510 | 1615 | 1843 | 2287 | 461 | 2362 | 30 | 6.8 |
| 100 | margin | 1.97 | 1485 | 1484 | 1488 | 1516 | 1636 | 1915 | 2433 | 1986 | 21 | 25.4 |
| 400 | win_loss | 19.73 | 1445 | 1436 | 1544 | 1919 | 2433 | 2482 | 190 | 2404 | 85 | 28.0 |
| 400 | margin | 7.87 | 1442 | 1443 | 1469 | 1568 | 1886 | 2150 | 332 | 1923 | 95 | 102.1 |

