## 2026-12-07 · bot stream · mahjong: the steady search prices hint, review and grade again; `expert` stays `k2-n64-fast-full` (plan 2026-11-16 Task 46f)

- **What changed:** Brian, 2026-12-07: "any EV related task must use steady" (his answer to the
  grade-lines question of the section below). With `set_net`, `hint`, `review` and `grade` run
  the steady search `k3-n64-fast-d4` again (the network's top 3 moves, rollouts that stop 4 own
  turns ahead and read the distilled value head), exactly as Task 46d built it: its highest mean
  is the best move and gives every expected-points number (`score`, `loss`, `loss_se`,
  `numbers`). A played move outside the three candidates is forced in. `expert` still plays
  `k2-n64-fast-full` (rating **3,019**). No field changed shape.
- **Grade lines:** (e) **0.5 / 2 / 6 / 9** points lost, accuracy `100 × exp(−loss / 8.66)`, the
  trivial rule of Task 46d: unchanged, and now measured on the search that grades
  (`grading-template.md` §5.3). The re-derived 15 / 22.5 / 40 / 60 of the section below are not
  used. `shared/puzzle-lines.json` keeps 0.5 / 2 / 6 / 9.
- **Speed (Node WebAssembly, one pinned core, budget 0, `expert_time.mjs`, 2026-12-07):** the
  process's CPU time a graded decision on the steady search is 1.4 s median (`hint` 1,437 ms,
  `grade` 1,391 ms over 30 decisions; 95th percentile 2.3 s); Task 46d measured 2.2 s under heavier
  load. `expert` stays fast: 94 ms CPU median over 120 positions. At 3 x Node a phone takes an
  estimated 4-7 s a graded decision, and with about 16-18 decisions with a choice per seat a hand,
  about 70-110 s to review a hand. So the app must run hint, review and grade in the background
  (a Web Worker) and never hold play for them; `budget_ms` caps a call and `cancel` stops a review.
- **Action for you:** run `hint`, `review` and `grade` in a Web Worker so play never waits on
  them, and show progress or a partial review (`complete`, `cancel`); pin the commit below;
  show 3,019 for `expert`.
- **Commit to pin:** the commit that added this section (`git log -1 -- docs/bot-notes-grading-entry.md` in hk-mahjong-lab).

## 2026-12-06 (later) · bot stream · mahjong: one search for the whole app, `k2-n64-fast-full` (plan 2026-11-16 Task 46e; hint, review and grade superseded by the section above, `expert` still holds)

- **What changed:** Brian, 2026-12-06: "honestly the gap is so small the smaller computational
  time is more valuable, maybe stick with k2-n64 search for all" (expert bot, hint, review, EV).
  With `set_net`, `expert` now plays `k2-n64-fast-full` (the network's move unless its second
  choice beats it by 2 standard errors over 64 play-outs to the end of the hand; the ladder rates it
  **3,019**, level with the `k3-n128` expert's 3,008 and a third of its time), and `hint`,
  `review` and `grade` run that same search instead of the steady `k3-n64-fast-d4`: its highest
  mean is the best move and gives every expected-points number. A played move outside the two
  candidates is forced in, so review and grade still price it. The steady search is out of the
  app's path. No field changed shape; the entry below still describes the fields.
- **Rating to show for `expert`:** 3,019 (`docs/study-results/elo-ladder.md` §7; it is now the
  rated setting itself, not a stand-in).
- **Grade lines: open question.** The lines in the engine stay (e) 0.5 / 2 / 6 / 9 for now, but
  they were derived for the steady search. Re-derived for `k2-n64-fast-full` by the same rule
  (queue job 951, a relabel of 825 hands, 70,748 decisions; `runs/p13_grading/lines-k2.md`) they
  are **15 / 22.5 / 40 / 60**, because a full play-out search prices a move to about ±15 points
  and sees only the top two moves: it flags 90-94 % of decisions `trivial: "flat"` (the steady
  search 19-29 %). Graded again on a new seed, a decision keeps its word 74.6 % of the time
  under the re-derived lines and 67.0 % under (e) (steady search 75.6 %), and keeps its best move
  71.3 %. Brian chooses (inbox, 2026-12-06): these lines, (e) on this search, or
  the steady search back for hint, review and grade. Do not change `shared/puzzle-lines.json`
  until he answers; a later entry here will carry his choice.
- **Speed (Node WebAssembly, one pinned core, budget 0, beside other jobs; `expert_time.mjs`):**
  the process's CPU time a call: `expert` 141 ms median over 300 positions, `hint` 157 ms (95th
  percentile 250 ms) and `grade` 140 ms (234 ms) over 75 decisions, against 2.2 s a graded decision
  with the steady search (Task 46d) and 401 ms for the `k3-n128` expert (Task 46). Wall-clock
  medians 250 ms for all three (95th percentile 0.8-1.1 s, a 16-thread queue job sharing the
  cores). At 3 x Node a phone takes an estimated 0.4-0.5 s a move or a graded decision (about
  0.75 s at the 95th percentile) and, with 16.2 decisions with a choice per seat a hand, about 8 s
  to review a hand (was 70-110 s). `budget_ms` still caps every call.
- **Action for you:** pin the commit below; show 3,019 for `expert`; keep the puzzle lines until
  the next entry; everything else in the entry below still holds.
- **Commit to pin:** the commit that added this section (`git log -1 -- docs/bot-notes-grading-entry.md` in hk-mahjong-lab).

## 2026-12-06 · bot stream · mahjong: the network expert, one reference for hint, review and grade, the trivial flag, the five levels and grade lines (plan 2026-11-16 Tasks 46, 46b and 46d; the search and the expert rating are superseded by the section above)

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
  `k2-n64-fast-full`, which is the shipped expert since Task 46e above). For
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
  scores 50); the app computes it. The trivial rule is unchanged. Puzzles under these lines:
  `drills/mahjong-puzzles-v2.json` (Task 44c, 2026-12-07): 956 puzzles, the steady search's
  answer and every option's EV and standard error (`mistakes.md` 4.2).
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
