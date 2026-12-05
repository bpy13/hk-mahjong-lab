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

Share of graded decisions with loss above each line (0.3 / 1 / 3 / 8), and how often the grade word holds when the decision is labelled again:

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

![hist-easy](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-easy.svg)
![hist-net-t5.92](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-net-t5.92.svg)
![hist-net-t4.47](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-net-t4.47.svg)
![hist-net-t3.07](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-net-t3.07.svg)
![hist-medium](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-medium.svg)
![hist-hard](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-hard.svg)
![hist-expert-old-belief](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-expert-old-belief.svg)
![hist-expert-old](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-expert-old.svg)
![hist-stage](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-stage.svg)
![hist-net-h24](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-net-h24.svg)
![hist-net](C:/Users/brian/OneDrive/Documents/workspace/repo/hk-mahjong-lab/docs/img/mistakes/hist-net.svg)
