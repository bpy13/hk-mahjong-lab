## 2026-12-06 · bot stream · mahjong: the network expert, one reference for hint, review and grade, the trivial flag, the five levels and grade lines (plan 2026-11-16 Tasks 46, 46b and 46d)

- **What changed:** once the app calls `set_net`, the engine plays and grades with the network
  search instead of PIMC. `expert` is `k3-n128-fast-full` (Brian, 2026-12-03: "stronger"): the
  network's move, unless another of its top 3 beats it by 2 standard errors over 128 play-outs.
  `hint`, `review` and `grade` run one search, the steady search `k3-n64-fast-d4` with the
  network's value head: it names the best move (its highest mean) and gives every
  expected-points number (`score`, `loss`, `loss_se`, `numbers`) (Brian, 2026-12-06, after Task
  42c: "go for option (a) to swap and make steady picks and prices"; Task 46d). Without `set_net`
  every call answers as before (PIMC).
- **The network to ship:** `runs/p13_distill/value-distilled.mjnn` in hk-mahjong-lab (10.9 MB,
  float32): the hour-72 self-play policy with the distilled value head (Task 40e). It replaces the
  `selfplay` network: its policy is the same, so the `selfplay` level plays as before. Give it to
  `set_net`. Give the belief model to `set_belief` lazily, before the first analysis
  (`models/belief-order.mjnn`, what Task 39 timed with; until then the best-of-K sampler deals).
- **New fields** (existing keys keep their meaning and shape):
  - every review item and `Grade`: `trivial`: `"forced"` (one legal move), `"flat"` (every other
    scored move loses under 0.2 points or within 1.96 standard errors of 0) or `null`; and
    `loss_se` at the top level (as before inside `numbers`).
  - `Hint`, `review` and `Grade`: `by` (`"netsearch"` or `"pimc"`) and `complete` (`false` when the
    budget or `cancel` stopped the search early; the result is then the best so far).
  - a new call `cancel()`: the running `hint`, `review` or `grade` stops after its current batch
    of samples and returns what it has. On the server another thread calls it; in the browser a
    call cannot be interrupted, so the worker gives `budget_ms` (D163: analysis runs in the
    background) or calls `grade` decision by decision and stops between calls.
- **Grade word:** with a network the best move is the steady search's highest mean, so no other
  move scores above it and `loss` is never below 0; only the played best move is `best`.
- **Levels (Task 46b; Brian, 2026-12-06, option (a)):** with `set_net`, `easy`, `medium` and
  `hard` play the network's move sampled at temperatures 6.91, 4.94 and 3.41; the ratings on the
  luck-removed scale are random 0, easy 315, medium 1,063, hard 2,264, expert 3,019 (rated as
  `k2-n64-fast-full`; the shipped `k3-n128` expert is stronger and not rated). For
  `shared/ratings.json`: `docs/study-results/elo-ladder.md` §7. Without `set_net` the three levels
  play their old rule-based bots (`efficiency`, `defensive`, `value`). The same position still
  gives the same move (the sample is seeded as before), so the server replays the phone's game.
- **Grade lines (Task 46d; Brian, 2026-12-06, option (e), with the steady search picking):**
  `great` under 0.5 points lost, `good` under 2, `inaccuracy` under 6, `mistake` under 9,
  `blunder` from 9 (`docs/study-results/grading-template.md` §5.3). The new word
  `great` needs a dictionary key beside the others. The grade now reads the loss itself, no longer
  the loss minus 1.96 standard errors: the lines were derived that way (orchestrator's call,
  2026-12-06). For `shared/puzzle-lines.json`: the same four lines. Trivial decisions (above) get
  no word and count in no score (Brian, 2026-12-06). Accuracy over a hand = the mean of
  `100 × exp(−loss / 8.66)` over its graded moves (8.66 = 6 / ln 2: a loss on the inaccuracy line
  scores 50); the app computes it. The trivial rule is unchanged. Puzzles under these lines: plan
  Task 44c rebuilds `drills/mahjong-puzzles-v2.json`; until then that file still names the
  stronger search's move with the 3.5-point lines.
- **Speed (Node WebAssembly, one thread, budget 0; measured beside other jobs, queue job 921):**
  `expert` median 401 ms, 95th percentile 727 ms over 300 positions (Task 39 measured the same
  search pinned at 253 / 432 ms). At 3 x Node that is about 0.8-1.2 s a phone move at the median
  and 1.3-2.2 s at the 95th percentile, over the 1,000 ms pace line, as Brian accepted with
  "stronger"; `budget_ms` caps it (the search stops at 80 % of the budget, with fewer samples).
  `hint` or `grade` now run one search a decision (Task 46d): 2.2 s of CPU a decision in Node
  (95th percentile 2.4-2.5 s), against 2.3-2.6 s with the second search before (two old/new
  pairs on one pinned core beside other jobs, `crates/app-api/examples/expert_time.mjs`
  `cpu_ms`; the steady search was most of the cost). At Task 39's pinned speed about 1.4 s: a
  phone takes an estimated 4-7 s a decision, and with 16.8 decisions with a choice per seat a
  hand, 70-110 s to review a hand. Run it in the background (D163). All phone figures are
  estimates (3 x Node, assumed; no mahjong phone timing yet).
- **Action for you:** pin the commit below; load `value-distilled.mjnn` through `set_net`; run
  hint and review in the background worker with a budget; show `trivial` decisions without a
  grade word and leave them out of scores; add the `great` grade word to the dictionary; update
  the level ratings and puzzle lines from the two items above.
- **Commit to pin:** the commit that added this file (`git log -1 -- docs/bot-notes-grading-entry.md` in hk-mahjong-lab).
