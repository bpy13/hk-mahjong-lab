# Expert network and search budget (plan 2026-11-16, Phase 13)

## 0. The expert network in Rust (Task 37, slot 2, 2026-12-02)

Network: `runs/luckless48/final.mjnn` (hour 72, MJNN v3, 2,730,545 parameters, 10.92 MB, input
4,881 floats: features, passed block, history block), exported from `final.pt`. No export change
was needed: the file already has the 4-wide `value` output (four relative-seat values summing to
zero) that `leaf=value` reads, next to the 134-wide policy and 45-wide target outputs.

**Agreement, Rust against PyTorch** (`experiments/expert_net_check.py`, seed 37): 1,000 live
decisions from `stage`-played hands in the vector environment (min_faan 3), all with a choice.

| Measure | Result | Needed |
|---|---|---|
| Top legal move equal | 1,000 / 1,000 (100 %) | at least 99 % |
| Value RMS difference | 1.7e-7 (largest 9.1e-7; the value's own RMS is 0.350) | at most 0.01 |
| Policy logits, largest difference on legal moves | 1.3e-5 | – |

**Speed** (this PC, other workers' jobs running, release build, one thread, 1,000 decisions with a
choice from hands the network plays, medians and 95th percentiles):

| Call | Median | 95th percentile |
|---|---|---|
| Input encoding (`Mlp::encode_input`), native | 69 µs | 239 µs |
| One forward pass (`Mlp::forward`), native | 1,408 µs | 1,572 µs |
| App's `hint_net` (encode, forward, reasons), native | 1,762 µs | 2,012 µs |
| App's `hint_net`, Node 22 on the WebAssembly build | 14,476 µs | 53,324 µs |

The WebAssembly build has no call that is only the forward pass, so its row is the whole `hint_net`
call (native 1.76 ms for the same call): about 8× slower in Node, with a long tail (the 95th
percentile is 3.7× the median; the PC was loaded). A search of N network calls on a phone costs
about N × 15 ms at this size.

Commands: `python experiments/expert_net_check.py --pt .../final.pt --mjnn .../final.mjnn`;
`cargo run --release -p mahjong-search --example expert_net_time -- .../final.mjnn`;
`cargo run --release -p mahjong-app-api --example net_hint_time -- .../final.mjnn`;
`wasm-pack build crates/app-api --target nodejs --release --out-dir <dir>` then
`node crates/app-api/examples/net_hint_time.mjs <dir> .../final.mjnn`.

## 1. The search budget study: method (Task 39, slot 1, 2026-12-02)

Driver `experiments/expert_search_budget.py` (stages `timing`, `screen`, `finalists`, `confirm`,
`report`), queue script `experiments/expert_search_budget_job.ps1`; Rust tools
`crates/search/examples/budget_match.rs` (one duplicate match, every hand written out) and
`budget_time.rs` (one-thread timing on fixed positions), the timing code shared through
`crates/search/src/budget.rs` and built to Node WebAssembly by `crates/search-wasm`
(`experiments/search_budget_timing.mjs`). Outputs under `runs/p13_budget/` (gitignored):
`report.md`, `report.json`, `curve.svg`, `curve.png`, the match blocks and timing files.

- **Network and belief**: the hour-72 network of §0 (`runs/luckless48/final.mjnn`) with the
  belief model `models/belief-order.mjnn`, importance weights on (`weights=1`), the default 16
  draws and tilt. **Raw network** = the network's top legal move, no search (agent `net:path=`,
  one forward pass, about 2.6 ms natively).
- **Settings (12)**: `netsearch` (Task 38) from `k 3, n 64, fast, full`, one knob at a time:
  `k` (candidates) in {2, 3, 5, 8}; `n` (determinizations) in {16, 32, 64, 128, 256}; rollout
  `fast` (the fast bots) or `net` (the network in every seat); leaf `full` (play to the end of
  the hand) or the value head at depth 4, 8 or 16 discards. `threads=1`, `z` 2 (the network's
  move unless another beats it by two standard errors), no time limit. **Sizing (orchestrator's
  call, 2026-12-02, option b of slot 1's question, about 200-250 thread-hours):** the plan's
  sizes would have cost 800-1,000 thread-hours (a pilot match: 16 thread-seconds a hand for the
  base setting on the loaded PC; the `net` rollout costs 5 s a decision at depth 4 and about
  30 s with full rollouts, 60-100 x `fast`). So: of the `net` rollouts only depth 4 is played;
  the screen is 500 walls (2,000 hands) a setting, 250 for `k8`, `n256` and `net` depth 4;
  three finalists go to 2,500 walls (10,000 hands); the finalists and the raw network meet the
  app's levels on 500 walls. Native timing and the screen run side by side (the timing does not
  gate the screen).
- **Matches**: each setting in one seat against three raw networks, the four rotations of the
  seats on every wall, paired with an all-network twin on the same walls: **gain** = the
  setting's mean points over a wall's four hands minus the twin's for the same agent slot,
  averaged over walls, with a 95 % bootstrap range over walls (2,000 resamples). **The twin is
  0 on every wall by construction**: the raw network is deterministic, so its four rotations are
  one game relabelled and slot 0 collects the four seats' zero-sum points; the gain is therefore
  the setting's own mean against three raw networks (the twin still matters for the levels,
  which draw random numbers). **Resolution**: the per-wall standard deviation of a setting's
  points (the mean of its four hands) is about 16 points (pilot, 24 walls), so 500 walls give a
  95 % half-width of about 1.4 points a hand, 250 walls about 2.0, 2,500 walls about 0.65; the
  knee rule's 0.2-point margin is below all of these, so within the screen the rule separates
  only large effects. Walls come in blocks of 100 (block `b` from seed `70,000 + b`), so a
  stage added again resumes. The finalists also meet the app's `hard` (`value`) and the old expert
  (`pimc:samples=96,candidates=4`), each paired with that level's all-level twin, and the raw
  network's own row against them is played the same way.
- **Finalists**: the efficient frontier of (native median ms, gain), no cheaper setting
  gaining at least as much, taking the three with the highest gain (filled from the next-best
  gains if the frontier is short).
- **Time**: one thread pinned to CPU 4 (a performance core: an unpinned thread on this loaded
  PC read 10-30 x slower, 23-78 ms for the raw network's 2.6 ms, as Windows moved it between
  cores), 300 decisions with a choice after 30 warm-up ones, one per game the raw network plays
  against itself from seed 7, drawn by reservoir sampling over the game's decisions so claims and
  turns appear in their natural shares. Native for every setting, Node 22 WebAssembly for the
  finalists. Both timing jobs run in the cpu lane (2 threads declared, one used) rather than the
  quiet lane: a ready quiet job would hold back the Dou Dizhu and Big 2 jobs until the PC was
  idle (orchestrator, 2026-12-02: do not hold them). Pinned medians are robust under load (the
  raw network's 2.6 ms matches §0's 1.4 ms forward pass plus encoding); the 95th percentiles
  carry the load's tail and are read with that in mind. Queue jobs: 626 and 627 (screen), 628
  (native timing), 629 (finalists and confirm), 630 (Node timing), 631 (report); check with
  `jobq.ps1 status` and `runs\p13_budget\report.md`. **Phone** = 3 x Node, assumed: hk-games `docs/bot-speed.md`
  has no phone row for mahjong (a real phone comes with its Task P2); the other settings' phone
  column is native x the finalists' median Node/native factor x 3.
- **Knee rule**: among settings whose phone 95th percentile is at most 1,000 ms for a bot move
  (the 1,200 ms pace, hk-games D143), the cheapest (native median) whose gain is within 0.2
  points a hand of the best measured gain or whose 95 % range overlaps the best's. The analysis
  setting: the same rule with no time limit, and the best measured gain beside it. Gain per
  doubling of time: the step slopes along the frontier and the least-squares slope.
