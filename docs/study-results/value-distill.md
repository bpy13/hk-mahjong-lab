# A visible-only value head distilled from the oracle average (Task 40e)

Plan 2026-11-16 Task 40e. Brian, 2026-12-02, on the draw-luck page: "oracle is clearly better
than heads"; asked whether to train a visible-only value estimate that copies the oracle so it
fits on a phone: "yes, add it".

Status (2026-12-02, slot 1): the pipeline, its tests and the page toggle are built; the labelled
positions, the fitted head and the measurement come from queue job 634 (`hk-40e-distill`, about
1.2 h in the cpu lane). Sections 3 and 4 hold its numbers when it ends; nothing from the 40-hand
smoke test is reported here.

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

Pending job 634 (`runs/p13_distill/train.json`): positions, hands, label noise over the set;
held-out MSE (log scale), MAE and bias in points, r and R² against the label, for the new head
and the old head on the same positions.

## 4. On the study's 200 draws

Pending job 634 (`runs/p13_drawluck/summary.md`): the Task 40b statistics (per-draw Spearman,
pooled centred r, play-out reliability and the corrected r, |value − play-out|, bias, |luck
error|) for old head, new head and oracle against the play-outs, and old head and new head
against the oracle average.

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

Pending: whether the new head is close enough to the oracle to replace the old head in the
expert search and the hints (inbox checkpoint).
