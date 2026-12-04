# Plan: fix the review's playout bot, then build the race bot (2026-11-09)

**Goal.** (1) The app's mahjong review stops calling sound moves "critical mistakes" because of
flaws in the rollout bot. (2) A new bot, the **race bot**, values every move by a formula over
all four players' chances (Brian's design, 2026-11-09), learns its estimates from self-play
that improves round by round, and is measured against the teacher.

**Why (evidence, 2026-11-09).** Brian's expert hand (kept-hand JSON from the app; decision at
history index 85: pung the 8p with `4588p` + three pin pungs, 30 wall tiles). The phone review
graded the pung a blunder (pass better by 48 points). `crates/app-api/examples/regrade.rs`
showed: (a) 150,000 samples give the same verdict, so it is not noise; (b) with `ev` rollouts
the verdict flips (pung +20 ± 4); (c) traced rollouts: after the pung the `fast` bot discards
4p in 5,000 of 5,000 samples and keeps 5p, whose four copies are all visible (dead wait), then
swaps to honour singles that break the full flush; (d) after a pass, two thirds of the bot's
wins come on the unchanged `4588p` with one unseen 3p and one unseen 6p: the defending `fast`
opponents keep feeding pins to an obvious pin flush (in `Brain::turn` a bot that is ready or
one away never defends). The sampler itself deals the hidden tiles correctly (checked).

**Brian's decisions for this plan (2026-11-09, verbatim or close; record in bot-stream
`docs/decisions.md` as B28, Brian's call):**
- The real offence EV sums every player's chances: if other players are better placed, my EV
  goes negative. Drawing a good tile raises my side; compare it with the expected loss from
  later throwing a tile I don't need (opportunity cost).
- Decisions are nested: once a player plays defensively they give up winning equity, and
  opponents read it from the discards. A player's EV is worked out over the chances of their
  actions: **fold, detour, push**. A folded player's threat becomes (about) zero.
- Opponents one tile away who have not started defending matter; throw tiles that are
  dangerous later, but useless to my goal, early. That includes tiles that let opponents
  pung or chow (faster for them), and honour tiles that give faan (keeping them raises my
  chance and my risk; balance them).
- Two threats: fold temporarily against B, push again once B folds if I hold nothing that
  loses to A. The mode is chosen fresh every turn and against each threat separately.
- Pushing a cheap hand can be defence: it removes the opponents' chance of an expensive hand.
- Hand value enters only through the EV calculation (no extra rule).
- My own table image (opponents reading my folds): left out at first.
- Training: learn from bot play, self-improving over the training period until it converges.
- Never trust simulation blindly; let measured matches decide between methods (the
  coordinator's recommendation, accepted by Brian's go-ahead "go ahead with the mahjong
  changes", 2026-11-09).

**Constraints (bot-stream and hk-games decisions).** Engines return keys, never display text
(D42). Edit this repo only in its standalone checkout; hk-games moves the pin and rebuilds
`app/src/engine/wasm/mahjong/` in the same commit. CPU- or GPU-heavy jobs go through the job
queue (`.claude\job-queue\jobq.ps1`, B26); Dou Dizhu holds the GPU lane until about
2026-11-12. The app-api's `PimcConfig` literal names every field (a new field breaks it).
The app's review budget stays 12 s per hand (`REVIEW_BUDGET_MS`), 0.2–1.5 s per decision.

**Acceptance criteria.**
- AC1: on Brian's hand, the phone-sized grade of decision 85 is no longer `blunder`, and the
  regrade shows the rollout bot discards 5p after the pung.
- AC2: the fixed rollout bot never keeps a wait with zero live tiles when a discard with live
  tiles exists at the same distance (test), and a defending opponent with a ready or one-away
  hand still declines to feed an obvious flush when a safe tile costs it little (test).
- AC3: the teacher spec with the fixed rollouts is not weaker than with the old ones:
  duplicate match, 1,000 walls × 4 seatings, difference with a 95 % interval whose lower end
  is above −0.5 points per hand.
- AC4: `docs/race-bot.md` specifies the race bot term by term, with Brian's pung hand worked
  by hand, the training labels and the self-play loop.
- AC5: the race bot v0 (heuristic estimates) plays legal hands within 5 ms per decision on one
  thread and has a measured strength against three `value` bots (4,000 hands, interval).
- AC6: the self-play loop runs at least three generations with a league and a stop rule; the
  best generation's strength against the teacher is reported with an interval (no bar: the
  report decides what the review uses next, with Brian).
- AC7: the app's review wording for pass and decline reasons describes the move, not the
  player (all three languages), and the app ships the rebuilt engine.

## Phase 1 – Review fixes (opus; Tasks 1–3 [parallel-ok] apart from shared `bots.rs`) (archived)
All 4 tasks ticked; moved to `docs/plans/archive/2026-11-09-review-fix-and-race-bot.md` on 2026-12-04.

## Phase 2 – Race bot design (fable: method open) (archived)
All 1 tasks ticked; moved to `docs/plans/archive/2026-11-09-review-fix-and-race-bot.md` on 2026-12-04.

## Phase 3 – Race bot v0 with existing estimates (opus) (archived)
All 2 tasks ticked; moved to `docs/plans/archive/2026-11-09-review-fix-and-race-bot.md` on 2026-12-04.

## Phase 4 – Learned estimates and the self-play loop (opus; GPU training through the queue) (archived)
All 2 tasks ticked; moved to `docs/plans/archive/2026-11-09-review-fix-and-race-bot.md` on 2026-12-04.

## Phase 5 – App (sonnet; in hk-games) (archived)
All 2 tasks ticked; moved to `docs/plans/archive/2026-11-09-review-fix-and-race-bot.md` on 2026-12-04.

## Phase 6 – The passed-win rule and passed-tile reading (Brian, 2026-11-09; waits for his go) (archived)
All 7 tasks ticked; moved to `docs/plans/archive/2026-11-09-review-fix-and-race-bot.md` on 2026-12-04.

## Phase 7 – Strength checks (opus; added 2026-11-10 on Brian's word "Yes, add all three") (archived)
All 2 tasks ticked; moved to `docs/plans/archive/2026-11-09-review-fix-and-race-bot.md` on 2026-12-04.

## Phase 8 - Fix the race bot's over-folding (Brian, 2026-11-11: "Ok, need fixing then") (archived)
All 2 tasks ticked; moved to `docs/plans/archive/2026-11-09-review-fix-and-race-bot.md` on 2026-12-04.

## Phase 4 - The teacher in the app, for now (sonnet)
Brian, 2026-11-13: "just swap in the teacher model for now, it will get changed later during
Milestone 1, I need to better see for myself how it performs". Today the app's hint, review and
expert bot run plain PIMC: `crates/app-api/src/solver.rs` calls `pimc_with`, which deals guesses
with `WorldSampler::BestOfK` (a hand-written rule). The teacher (`pimc:samples=64,candidates=4,
belief=models/belief.mjnn,weights=1`) deals them with the belief model. This phase gives the app
the teacher's guesses. hk-games then ships it (its milestone-1 plan, Task T1).

- [x] **Task 22: The app-api can deal its guesses with the belief model** (commit 321c384; hint 6.85 vs 4.34 ms/sample with the model; study-results/teacher-in-app.md)
  - Files: `crates/app-api/src/solver.rs`, `api.rs`, `lib.rs` (wasm and Python bindings),
    `crates/app-api/tests/api.rs`; `crates/search` only if `BELIEF_DRAWS`, `default_tilt` or
    `BeliefModel::from_mlp` need exporting.
  - What: a new call `set_belief(bytes)` on the Api (wasm: `&[u8]`; Python: `bytes`) builds
    `BeliefModel::from_mlp(Mlp::from_bytes(bytes))` and keeps it; it returns the usual JSON
    (ok, or an error key for a bad blob). While a model is set, `hint`, `review` and the
    `expert` bot use `WorldSampler::Belief { weights: true, draws: BELIEF_DRAWS, tilt:
    default_tilt(true) }` (the teacher's `weights=1`) through `pimc_with_sampler`. The expert
    bot then uses the teacher's 64 samples and 4 candidates; hint and review keep their sample
    caps, candidates and time budgets. `grade` (drills) and every call without a model set stay
    exactly as today (`BestOfK`), so drills, the server module and the replay checks do not change.
    No model file goes into git here: hk-games ships the file and passes its bytes in.
  - Done when: tests: (a) a bad blob gives an error and hints keep working on `BestOfK`;
    (b) with a model set (a tiny test MLP with the five belief heads, or `models/belief.mjnn`
    copied read-only from `repo\hk-mahjong-lab\models\` when the test is `#[ignore]`d), `hint`
    and an `expert` move return legal answers; (c) every existing app-api test passes unchanged.
    `cargo test -p mahjong-app-api` and clippy pass. A native timing on 20 mid-hand positions,
    one thread: hint milliseconds per sample with and without the model (via
    `hint_with_samples`), written in `docs/study-results/teacher-in-app.md`. If
    `models/belief.mjnn` (the teacher's measured model, 2026-10-29) no longer loads with today's
    feature encoding, use `belief-v2.mjnn` and say so in that file.
  - Push to main. The hk-games task needs this task's commit hash: write it in the tick note.

## Shared resources
`crates/search/src/bots.rs` (Tasks 1, 2, 6: serial), the job queue (Tasks 4, 7, 8, 9), the GPU
lane (Task 8, after Dou Dizhu's block), `models/` (Task 8 adds a file; nothing is replaced).

## Self-review
AC1 → Tasks 1, 4, 11; AC2 → Tasks 1, 2; AC3 → Task 4; AC4 → Task 5; AC5 → Tasks 6, 7;
AC6 → Tasks 8, 9; AC7 → Tasks 10, 11. Every task has a "done when".
