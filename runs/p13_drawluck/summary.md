200 draws from 100 hands of the raw hour-72 network, 32 play-outs an alternative, oracle critic averaged over 16 re-deals; 1.6 h of wall time.

Against the play-out means:

| draws | value | Spearman, mean | Spearman, median | play-out split-half Spearman | pooled r (centred) | play-out reliability | pooled r corrected | |value - play-out| | ± SE | bias | ± SE | |luck error| | ± SE | play-out SE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all (200) | head (no oracle input) | 0.28 | 0.30 | 0.15 | 0.47 | 0.49 | 0.67 | 16.94 | 1.29 | -15.07 | 1.37 | 6.90 | 0.26 | 7.88 |
| all (200) | oracle critic | 0.29 | 0.33 | 0.15 | 0.49 | 0.49 | 0.69 | 15.05 | 1.20 | -11.75 | 1.34 | 6.83 | 0.25 | 7.88 |
| all (200) | distilled head (Task 40e) | 0.30 | 0.33 | 0.15 | 0.48 | 0.49 | 0.69 | 14.94 | 1.18 | -11.70 | 1.31 | 6.84 | 0.25 | 7.88 |
| all (200) | policy preference (Task 40f) | 0.29 | 0.30 | 0.15 | 0.35 | 0.49 | 0.49 | nan | nan | nan | nan | nan | nan | nan |
| all (200) | policy, log-odds reading | 0.29 | 0.30 | 0.15 | 0.36 | 0.49 | 0.52 | nan | nan | nan | nan | nan | nan | nan |
| all (200) | policy, ties by distilled value | 0.30 | 0.32 | 0.15 | 0.35 | 0.49 | 0.49 | nan | nan | nan | nan | nan | nan | nan |
| wall ≥ 60 (97) | head (no oracle input) | 0.30 | 0.32 | 0.12 | 0.38 | 0.31 | 0.69 | 11.08 | 0.68 | -8.22 | 0.89 | 6.94 | 0.24 | 8.32 |
| wall ≥ 60 (97) | oracle critic | 0.34 | 0.37 | 0.12 | 0.39 | 0.31 | 0.71 | 9.84 | 0.58 | -4.56 | 0.89 | 6.89 | 0.24 | 8.32 |
| wall ≥ 60 (97) | distilled head (Task 40e) | 0.34 | 0.37 | 0.12 | 0.39 | 0.31 | 0.71 | 9.81 | 0.58 | -4.62 | 0.89 | 6.90 | 0.24 | 8.32 |
| wall ≥ 60 (97) | policy preference (Task 40f) | 0.29 | 0.28 | 0.12 | 0.22 | 0.31 | 0.40 | nan | nan | nan | nan | nan | nan | nan |
| wall ≥ 60 (97) | policy, log-odds reading | 0.29 | 0.28 | 0.12 | 0.34 | 0.31 | 0.61 | nan | nan | nan | nan | nan | nan | nan |
| wall ≥ 60 (97) | policy, ties by distilled value | 0.31 | 0.31 | 0.12 | 0.22 | 0.31 | 0.40 | nan | nan | nan | nan | nan | nan | nan |
| wall < 60 (103) | head (no oracle input) | 0.25 | 0.28 | 0.17 | 0.52 | 0.62 | 0.66 | 22.46 | 2.29 | -21.52 | 2.36 | 6.86 | 0.44 | 7.48 |
| wall < 60 (103) | oracle critic | 0.25 | 0.27 | 0.17 | 0.54 | 0.62 | 0.69 | 19.96 | 2.17 | -18.52 | 2.26 | 6.78 | 0.44 | 7.48 |
| wall < 60 (103) | distilled head (Task 40e) | 0.25 | 0.28 | 0.17 | 0.54 | 0.62 | 0.68 | 19.78 | 2.13 | -18.36 | 2.22 | 6.78 | 0.44 | 7.48 |
| wall < 60 (103) | policy preference (Task 40f) | 0.30 | 0.32 | 0.17 | 0.43 | 0.62 | 0.55 | nan | nan | nan | nan | nan | nan | nan |
| wall < 60 (103) | policy, log-odds reading | 0.30 | 0.32 | 0.17 | 0.45 | 0.62 | 0.57 | nan | nan | nan | nan | nan | nan | nan |
| wall < 60 (103) | policy, ties by distilled value | 0.29 | 0.32 | 0.17 | 0.43 | 0.62 | 0.55 | nan | nan | nan | nan | nan | nan | nan |

Against the oracle average (the same draws):

| draws | value | Spearman, mean | Spearman, median | pooled r (centred) | |value - oracle| | ± SE | bias | ± SE | |luck error| | ± SE |
|---|---|---|---|---|---|---|---|---|---|---|
| all (200) | head (no oracle input) | 0.79 | 0.86 | 0.98 | 3.33 | 0.17 | -3.32 | 0.17 | 0.43 | 0.02 |
| all (200) | distilled head (Task 40e) | 0.91 | 0.95 | 0.99 | 0.53 | 0.04 | 0.05 | 0.05 | 0.20 | 0.01 |
| wall ≥ 60 (97) | head (no oracle input) | 0.76 | 0.79 | 0.93 | 3.67 | 0.29 | -3.66 | 0.29 | 0.46 | 0.03 |
| wall ≥ 60 (97) | distilled head (Task 40e) | 0.93 | 0.96 | 0.99 | 0.37 | 0.03 | -0.06 | 0.05 | 0.14 | 0.01 |
| wall < 60 (103) | head (no oracle input) | 0.82 | 0.89 | 0.99 | 3.02 | 0.19 | -3.00 | 0.19 | 0.41 | 0.03 |
| wall < 60 (103) | distilled head (Task 40e) | 0.90 | 0.94 | 0.99 | 0.68 | 0.07 | 0.16 | 0.10 | 0.25 | 0.03 |
