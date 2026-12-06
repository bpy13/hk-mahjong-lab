## 2026-12-06 · bot stream · mahjong: the network expert, one reference for hint, review and grade, the trivial flag (plan 2026-11-16 Task 46)

- **What changed:** once the app calls `set_net`, the engine plays and grades with the network
  search instead of PIMC. `expert` is `k3-n128-fast-full` (Brian, 2026-12-03: "stronger"): the
  network's move, unless another of its top 3 beats it by 2 standard errors over 128 play-outs.
  `hint`, `review` and `grade` name their best move with the same search (the "picker") and take
  every expected-points number (`score`, `loss`, `loss_se`, `numbers`) from the steady search,
  `k3-n64-fast-d4` with the network's value head (Brian, 2026-12-06: "EV always use steady
  model, and decision use best bot"). Without `set_net` every call answers as before (PIMC).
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
- **Grade word change:** with a network, a played move the steady search scores at or above the
  picker's move is graded `best` too (Brian, 2026-12-05). Show both moves' steady scores as they
  are there, not a 0 difference (Brian, 2026-12-05: "show the EV as it is").
- **Not yet in (waiting on Brian's inbox answers, plan Task 46b):** the five levels' new bots
  (network rungs at temperatures 6.91, 4.94 and 3.41) and the new grade lines (0.5 / 1 / 3.5 /
  5.5 with a `great` word). Today's levels and the 1 / 3 / 8 lines stay until then; the change
  will only edit `crates/app-api/engine-settings.json`. The trivial rule above is part of the
  same pending question.
- **Speed (Node WebAssembly, one thread, budget 0; measured beside other jobs, queue job 921):**
  `expert` median 401 ms, 95th percentile 727 ms over 300 positions (Task 39 measured the same
  search pinned at 253 / 432 ms). At 3 x Node that is about 0.8-1.2 s a phone move at the median
  and 1.3-2.2 s at the 95th percentile, over the 1,000 ms pace line, as Brian accepted with
  "stronger"; `budget_ms` caps it (the search stops at 80 % of the budget, with fewer samples).
  `hint` or `grade` (picker + steady): 2.9 s a decision in Node (95th percentile 3.4 s), about
  1.8 s at Task 39's pinned speed: a phone takes an estimated 5-9 s a decision, and with 16.8
  decisions with a choice per seat a hand, 90-145 s to review a hand. Run it in the background
  (D163). All phone figures are estimates (3 x Node, assumed; no mahjong phone timing yet).
- **Action for you:** pin the commit below; load `value-distilled.mjnn` through `set_net`; run
  hint and review in the background worker with a budget; show `trivial` decisions without a
  grade word and leave them out of scores (Brian's pending answer may change this); the
  dictionary needs no new keys.
- **Commit to pin:** the commit that added this file (`git log -1 -- docs/bot-notes-grading-entry.md` in hk-mahjong-lab).
