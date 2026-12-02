# A visible-only value head distilled from the oracle average (Task 40e)

Plan 2026-11-16 Task 40e. Brian, 2026-12-02, on the draw-luck page: "oracle is clearly better
than heads"; asked whether to train a visible-only value estimate that copies the oracle so it
fits on a phone: "yes, add it".

Status (2026-12-02, slot 1): done. The pipeline, its tests and the page toggle were built first;
queue job 634 (`hk-40e-distill`, cpu lane, 2.3 h) labelled the positions, fitted the head and
measured it (sections 3 and 4); section 6 gives the verdict.

## 1. The three values

The hour-72 run (`runs/luckless48`) trained its value head with an oracle input (opponents'
hands and the next wall tiles, `oracle_baseline`). The exported `final.mjnn` drops that input,
so the head the phone runs (**old head**, what `leaf=value` search and the hints read) works
without an input it was trained with. The **oracle** value is the checkpoint's critic
(`final.pt`) with that input, averaged over 16 uniform re-deals of what the drawer cannot see
(`docs/study-results/elo-ladder.md` §6 measured both). It needs PyTorch and 16 critic passes a
position: not for phones. The **distilled head** is a value head on the same trunk that reads
only the visible input and is trained to predict the oracle average.

## 2. Method (`python/mahjong/rl/distill_value.py`)

* **Positions.** Self-play of the hour-72 network, temperature 1 at every seat (as in its
  training), hands `HkState(seed)` for seeds from 1,000,000 (the draw-luck study's hands are
  seeds 0-99, so the measurement below is on hands the head never saw). Every decision state
  (turn and claim phases, about 82 a hand) from the player to act's view. 5,000 hands, about
  400,000 positions.
* **Label.** The oracle critic's four-seat value, averaged over K re-deals of everything hidden
  from the player to act (the same method as the page's oracle value), stored on the network's
  log scale (`sign(p) ln(1 + |p| / 8)` of the mean points, so the exported head's points equal
  the oracle's mean points when the fit is exact). **K = 16.** Measured on 256 positions with
  K = 64: the label's spread across positions is SD 4.8 points; the SD over re-deals within a
  position is 1.4 points (median), so the mean over 16 re-deals carries noise SD 0.34 points,
  0.8 % of the label variance (K = 4: 3.0 %, K = 8: 1.5 %, K = 32: 0.4 %). Below 1 % the noise
  cannot move the fit; K = 16 also matches the page and the study. Each chunk reports the
  noise it measured; section 3 gives the figure over the whole set.
* **The head and the frozen trunk.** The new head is the same two dense layers as the exported
  one (`value1`: 512 → 256, ReLU, `value2`: 256 → 4, zero-sum over the four relative seats),
  fitted by mean squared error on the log scale to the cached trunk outputs (AdamW, cosine
  learning rate, 30 epochs, 10 % of the hands held out, the best held-out epoch kept). The
  trunk stays **frozen**: the policy and target heads read the same trunk output, so
  fine-tuning it would change the policy (the plan keeps it unchanged), and a second trunk
  would double the phone's cost. The old head is the same function class on the same input,
  so the new head is a refit of it to the right target and costs the phone exactly what the
  old head does (section 5).
* **Export.** `final.pt` with the new `value1`/`value2` written as MJNN version 3 by the same
  exporter (`mahjong.rl.cnn.export`); the file is the size of `final.mjnn`, every policy tensor
  byte-identical. Rust reads `value_hidden` from the file. Test
  (`python/tests/test_distill_value.py`): Rust's value from the export equals the torch head on
  the torch trunk within 1e-3 points, and the raw network plays the same hand from either file.
* **Where it shows.** `runs/p13_distill/value-distilled.mjnn`; the draw-luck page lists it as a
  third value (bars, rank-by radio, table, starting hand) when the file exists at start-up
  (`docs/ui.md`); `experiments/draw_luck_study.py extend` scores the study's 200 draws with it,
  on the same play-outs, and `summary` adds it to the tables.

## 3. Fit on held-out hands

Job 634 (`hk-40e-distill`, cpu lane, 20:37-22:57, exit 0; `runs/p13_distill/train.json`,
`job.log`). 5,000 self-play hands gave 396,344 positions (79 a hand); 500 hands (39,718
positions) held out by hand. Label noise over the whole set, from each chunk's K = 64 check:
SD over re-deals of the K = 16 mean, median 0.36 points, mean 0.42, p90 0.63, against a label
SD of 8.35 points across positions: 0.2 % of the label variance (median), under the 1 %
target. The fit took 522 s on the cached trunk outputs; the best held-out epoch was 29 of 30
(train MSE 0.00606, held-out 0.00730 on the log scale: little overfit).

Held-out positions, each head against the oracle average (K = 16) on the same positions:

| Head (visible input only) | MSE, log scale | MAE, points | bias, points | r | R² |
|---|---|---|---|---|---|
| old head (`final.mjnn`) | 0.0582 | 3.35 | −3.34 | 0.941 | 0.717 |
| distilled head (`value-distilled.mjnn`) | 0.0073 | 0.51 | +0.03 | 0.995 | 0.990 |

The old head's error against the oracle is almost all a constant offset (MAE 3.35, bias −3.34):
dropping the oracle input it was trained with shifted its scale by about 3.3 points for the
player to act and left the ordering mostly intact (r 0.94). The distilled head removes the
offset and takes the residual MAE from 3.35 to 0.51 points, about 1.4 × the label's own noise
(0.36), so the remaining error is close to the floor K = 16 allows. R² 0.99 on a frozen trunk
means the trunk already encodes what the oracle average depends on; fine-tuning it was not
needed.

## 4. On the study's 200 draws

Job 634 ran `experiments/draw_luck_study.py extend` and `summary` on the Task 40b draws
(`runs/p13_drawluck/summary.md`, `summary.json`, `distilled.jsonl`): 200 wall draws from 100
hands of the raw hour-72 network (seeds 0-99, none in the training set), every tile that could
have come valued by the three values and played out 32 times. The Task 40b statistics
(`docs/study-results/elo-ladder.md` §6 defines them).

Against the play-out means:

| draws | value | Spearman, mean | Spearman, median | play-out split-half | pooled r (centred) | play-out reliability | pooled r corrected | \|value − play-out\| ± SE | bias ± SE | \|luck error\| ± SE | play-out SE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all (200) | old head | 0.28 | 0.30 | 0.15 | 0.47 | 0.49 | 0.67 | 16.94 ± 1.29 | −15.07 ± 1.37 | 6.90 ± 0.26 | 7.88 |
| all (200) | oracle | 0.29 | 0.33 | 0.15 | 0.49 | 0.49 | 0.69 | 15.05 ± 1.20 | −11.75 ± 1.34 | 6.83 ± 0.25 | 7.88 |
| all (200) | distilled head | 0.30 | 0.33 | 0.15 | 0.48 | 0.49 | 0.69 | 14.94 ± 1.18 | −11.70 ± 1.31 | 6.84 ± 0.25 | 7.88 |
| wall ≥ 60 (97) | old head | 0.30 | 0.32 | 0.12 | 0.38 | 0.31 | 0.69 | 11.08 ± 0.68 | −8.22 ± 0.89 | 6.94 ± 0.24 | 8.32 |
| wall ≥ 60 (97) | oracle | 0.34 | 0.37 | 0.12 | 0.39 | 0.31 | 0.71 | 9.84 ± 0.58 | −4.56 ± 0.89 | 6.89 ± 0.24 | 8.32 |
| wall ≥ 60 (97) | distilled head | 0.34 | 0.37 | 0.12 | 0.39 | 0.31 | 0.71 | 9.81 ± 0.58 | −4.62 ± 0.89 | 6.90 ± 0.24 | 8.32 |
| wall < 60 (103) | old head | 0.25 | 0.28 | 0.17 | 0.52 | 0.62 | 0.66 | 22.46 ± 2.29 | −21.52 ± 2.36 | 6.86 ± 0.44 | 7.48 |
| wall < 60 (103) | oracle | 0.25 | 0.27 | 0.17 | 0.54 | 0.62 | 0.69 | 19.96 ± 2.17 | −18.52 ± 2.26 | 6.78 ± 0.44 | 7.48 |
| wall < 60 (103) | distilled head | 0.25 | 0.28 | 0.17 | 0.54 | 0.62 | 0.68 | 19.78 ± 2.13 | −18.36 ± 2.22 | 6.78 ± 0.44 | 7.48 |

Against the oracle average, the same draws:

| draws | value | Spearman, mean | Spearman, median | pooled r (centred) | \|value − oracle\| ± SE | bias ± SE | \|luck error\| ± SE |
|---|---|---|---|---|---|---|---|
| all (200) | old head | 0.79 | 0.86 | 0.98 | 3.33 ± 0.17 | −3.32 ± 0.17 | 0.43 ± 0.02 |
| all (200) | distilled head | 0.91 | 0.95 | 0.99 | 0.53 ± 0.04 | +0.05 ± 0.05 | 0.20 ± 0.01 |
| wall ≥ 60 (97) | old head | 0.76 | 0.79 | 0.93 | 3.67 ± 0.29 | −3.66 ± 0.29 | 0.46 ± 0.03 |
| wall ≥ 60 (97) | distilled head | 0.93 | 0.96 | 0.99 | 0.37 ± 0.03 | −0.06 ± 0.05 | 0.14 ± 0.01 |
| wall < 60 (103) | old head | 0.82 | 0.89 | 0.99 | 3.02 ± 0.19 | −3.00 ± 0.19 | 0.41 ± 0.03 |
| wall < 60 (103) | distilled head | 0.90 | 0.94 | 0.99 | 0.68 ± 0.07 | +0.16 ± 0.10 | 0.25 ± 0.03 |

Reading the tables:

* **The distilled head is the oracle, to the play-outs.** On every row against the play-outs
  the distilled head and the oracle agree within 0.01 of Spearman or r and within 0.1 points
  of error or bias, far inside the ± 1.2-point SE. The old head is behind both on every row,
  by the same small margins Task 40b found (corrected r 0.67 against 0.69; 3.3 points more
  offset).
* **Against the oracle itself, the gap closes.** Per-draw Spearman 0.79 → 0.91 (median
  0.86 → 0.95), |value − oracle| 3.33 → 0.53 points, offset −3.32 → +0.05. The luck term,
  where the offset cancels within a draw, still halves its error (0.43 → 0.20 points a tile):
  the old head's error was not only the offset. The remaining 0.2 points is small beside the
  play-outs' own 7.5-8.3 SE a tile.
* **What it does not fix.** All three values sit 12-15 points below the play-out means
  (Task 40b's finding: the critic's absolute scale, trained on the self-play reward, is not
  the play-out mean), and the corrected pooled r stays near 0.69. The distilled head copies the
  oracle, so it inherits the oracle's own gap to the play-outs.
* **The hands-seen caveat.** Labels came from the hour-72 network's own self-play at
  temperature 1; the study's draws are the same distribution. Positions far from it (weak bots'
  hands, hand-made puzzle positions) are extrapolation for the new head exactly as for the old
  one, since both read the same frozen trunk.

## 5. Phone cost

One raw network call (policy, target and value in one forward pass; the value is never run
alone) on 330 positions native and 100 in Node, pinned to CPU 4 while two 8-thread queue jobs ran (so the p95 shows the
load, the median the cost):

| Where | Old head | Distilled head |
|---|---|---|
| native, median ms | 3.30 | 3.28 |
| native, p95 ms | 71.95 | 25.98 |
| Node WebAssembly, median ms (100 positions) | 12.6 | 12.1 |
| Node, p95 ms | 22.2 | 22.2 |
| phone = 3 × Node, median ms (assumed factor, as Task 39) | 37.8 | 36.3 |

The two files have the same layers and sizes (10.92 MB), so the cost is equal by construction;
the 0.5 ms between the Node medians is run-to-run noise under load. Files:
`runs/p13_distill/timing/` (`value_call.json` native, `node-*.json` the Node rows).

## 6. Verdict

**Close enough to replace the old head.** On 39,718 held-out positions the distilled head
matches the oracle's 16-re-deal average to 0.51 points MAE with no offset (r 0.995, R² 0.99),
against 3.35 points and a −3.3-point offset for the old head; on the study's 200 draws it is
indistinguishable from the oracle on every play-out statistic and halves the old head's luck
error against the oracle. It costs the phone exactly what the old head costs (same layers, same
10.92 MB file, 3.3 ms native, 12 ms Node, about 37 ms a call on a phone), and the policy
tensors are byte-identical, so swapping the file changes only the value every reader sees.

What the swap buys, by reader:

* **Hint numbers and anything that shows a value as points** (the draw-luck page, the Task 46
  hints): the −3.3-point offset goes; the number shown is the oracle's mean points to about
  ±0.5.
* **Expert search with `leaf=value`** (Task 39's rungs) and the luck term (Task 43): only the
  relative accuracy counts, because the offset cancels between options and within a draw. That
  gain is real but modest: Spearman against the oracle 0.79 → 0.91, luck error 0.43 → 0.20
  points a tile. Task 39's strength numbers were measured with the old head; a search that
  reads the new head should be re-timed and re-measured before its rung is moved, since nothing
  here measures play strength.
* **The oracle stays the reference** where PyTorch is available (Task 43's rating computed
  after the hand), per Brian's 2026-12-02 note; the distilled head is its phone-sized stand-in,
  not an improvement on it.

Proposal to Brian (inbox, checkpoint): make `runs/p13_distill/value-distilled.mjnn` the value
the app's expert search and hints read, keeping `final.mjnn`'s policy; a one-line change of the
network path in the hk-games hand-over. Alternatives: keep the old head (nothing changes), or
first re-run Task 39's confirm match with the new head as the search leaf (about 30 thread-h in
the cpu lane) to see whether the better value moves the knee.

Files: `runs/p13_distill/value-distilled.mjnn` (10.92 MB, in the workers worktree only, like
the other networks; other checkouts copy it in), `train.json` (tracked), `head.pt`,
`data/chunk-*.npz` (the labelled positions), `job.log`; `runs/p13_drawluck/summary.md` and
`summary.json` (tracked), `distilled.jsonl`.

## 7. Ranking the draws by the policy instead of a value (Task 40f)

Brian, 2026-12-02: rank the draws by the network's own move preference, not a value head.
`drawluck.keep_scores` reads the hour-72 policy (main head of `final.mjnn`, softmax over the
legal moves, drawer's view) in each alternative draw: a declared win scores 2 + its
probability, otherwise **keep = 1 − P(discard the drawn tile's type)** (a kong of it is not a
discard, so counts as keeping). Not points, so the page shows rank and percentile among the
count-weighted alternatives, not luck in points. Two other readings measured beside it:
`log-odds` (−ln P(discard), the same order without float saturation) and `ties by distilled`
(keep, equal scores to 1e-9 broken by the distilled value). Same 200 draws and 32 play-outs as
§4 (`python experiments/draw_luck_study.py policy`, then `summary`; `runs/p13_drawluck/
policy.jsonl`, `summary.md`).

| value | per-draw Spearman, mean (median) | pooled r (centred) | pooled r corrected for play-out noise |
|---|---|---|---|
| old head | 0.28 (0.30) | 0.47 | 0.67 |
| oracle | 0.29 (0.33) | 0.49 | 0.69 |
| distilled | 0.30 (0.33) | 0.48 | 0.69 |
| **policy keep** | 0.29 (0.30) | 0.35 | 0.49 |
| policy, log-odds | 0.29 (0.30) | 0.36 | 0.52 |
| policy, ties by distilled | 0.30 (0.32) | 0.35 | 0.49 |

Play-out split-half Spearman is 0.15 (the most the reference allows). By wall left: with at
least 60 tiles the policy's per-draw Spearman is 0.29 against 0.34 (oracle, distilled) and
pooled corrected r 0.40 (log-odds 0.61) against 0.71; with fewer it is 0.30 against 0.25 and
0.55 against 0.68.

Reading: the per-draw **rank** agreement with the play-outs is the same as the values' (0.29
against 0.28-0.30; the differences are far inside the noise of a reference whose own split-half
is 0.15). The pooled r is lower (0.49 against 0.69 corrected) because it also weighs how far
apart the tiles sit, and the keep score is nearly flat (many tiles about 1.0, the discards
about 0): the log-odds reading, which spreads the flat part, recovers some (0.52, and 0.61 when
much wall is left) but is not clearly better than keep, so the page uses **keep**. The
policy is not clearly better than the values at ranking draws, and not worse by the rank
statistic; its numbers do not compare in points (no MAE, bias or luck-error columns). A win
is the alternative in only 26 of the 6,393 alternatives, so the win-highest rule hardly shows in these numbers.

Page (`python/mahjong/server/drawluck.html`): the old head is gone; **policy** is the default
ranking and the first number (rank / kinds, percentile, score), the score sits under each tile
in the chart, the bars show only the two values in points (oracle, distilled), the table has
rank, score and percentile for the policy. The starting-hand comparison has no policy (it is a
preference about a drawn tile). The study table keeps the old head's row for reference.
