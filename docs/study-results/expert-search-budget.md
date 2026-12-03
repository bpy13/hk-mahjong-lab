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
  (native timing), 629 (finalists and confirm), 630 (Node timing), 631 (report), 680 (`k3-n16`
  and `k3-n32` to 2,500 walls, then the report again); check with
  `jobq.ps1 status` and `runs\p13_budget\report.md`. **Phone** = 3 x Node, assumed: hk-games `docs/bot-speed.md`
  has no phone row for mahjong (a real phone comes with its Task P2); the other settings' phone
  column is native x the finalists' median Node/native factor x 3.
- **Knee rule**: among settings whose phone 95th percentile is at most 1,000 ms for a bot move
  (the 1,200 ms pace, hk-games D143), the cheapest (native median) whose gain is within 0.2
  points a hand of the best measured gain or whose 95 % range overlaps the best's. The analysis
  setting: the same rule with no time limit, and the best measured gain beside it. Gain per
  doubling of time: the step slopes along the frontier and the least-squares slope.

## 2. Results (Task 39, slot 1, 2026-12-03; queue jobs 626-631 and 680, 185 thread-hours)

Every setting in one seat against three raw networks (the hour-72 network's top move), gain in
points a hand with its 95 % bootstrap range over walls; native one-thread ms a decision pinned to
one performance core (median / 95th percentile, 300 decisions); Node 22 WebAssembly for the
finalists; phone = 3 x Node where Node was timed, else native x the timed Node/native factor of
the settings with the same leaf (full rollouts 1.16 x, a value leaf 3.09 x: the fast bots are
cheap in WebAssembly, the network is not) x 3. The levels columns are 500 walls (2,000 hands)
each; the raw network's own row against the levels is played the same way. Rows in order of cost.

| Setting | Hands | Gain over raw network | native ms median / p95 | Node ms median / p95 | phone ms median / p95 (est.) | vs three `hard` | vs three old expert | thread-h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw |  | (0) | 2 / 3 | 7 / 10 | 20 / 29 | +5.93 [+3.30, +8.35] | +2.20 [-1.26, +5.54] |  |
| k3-n16-fast-full | 10,000 | +0.31 [-0.28, +0.89] | 38 / 72 |  | 133 / 249 |  |  | 3.6 |
| k3-n32-fast-full | 10,000 | +0.48 [-0.19, +1.15] | 69 / 130 |  | 241 / 453 |  |  | 5.9 |
| **k2-n64-fast-full** (finalist, knee) | 10,000 | **+0.82 [+0.20, +1.45]** | 84 / 150 | 109 / 182 | 326 / 546 | +5.46 [+2.87, +7.91] | +4.45 [+0.98, +7.82] | 7.5 |
| k3-n64-fast-full | 2,000 | +0.86 [-0.81, +2.55] | 114 / 200 |  | 395 / 693 |  |  | 2.1 |
| k5-n64-fast-full | 2,000 | +0.70 [-1.06, +2.44] | 156 / 316 |  | 543 / 1097 |  |  | 3.1 |
| k8-n64-fast-full | 1,000 | -0.55 [-3.34, +2.18] | 220 / 497 |  | 764 / 1724 |  |  | 2.7 |
| **k3-n128-fast-full** (finalist, analysis) | 10,000 | **+1.34 [+0.59, +2.16]** | 246 / 459 | 253 / 432 | 758 / 1297 | +7.30 [+4.89, +9.52] | +4.60 [+1.31, +8.03] | 21.1 |
| k3-n64-fast-d16 | 2,000 | +1.10 [-0.44, +2.66] | 400 / 550 |  | 1546 / 2126 |  |  | 4.6 |
| k3-n64-fast-d8 | 2,000 | +1.29 [-0.53, +3.00] | 414 / 522 |  | 1598 / 2016 |  |  | 4.8 |
| k3-n64-fast-d4 (finalist) | 10,000 | +0.88 [+0.03, +1.77] | 458 / 561 | 1415 / 1686 | 4245 / 5058 | +5.14 [+2.96, +7.50] | +2.76 [-0.26, +5.76] | 26.5 |
| k3-n256-fast-full | 1,000 | +0.02 [-2.43, +2.51] | 520 / 911 |  | 1806 / 3163 |  |  | 4.5 |
| k3-n64-net-d4 | 1,000 | +1.36 [-0.84, +3.68] | 3688 / 4691 |  | 34201 / 43499 |  |  | 27.5 |

![Gain over the raw network against native ms a decision](../img/expert-search-budget/curve.png)

(`docs/img/expert-search-budget/curve.png`, also `curve.svg`; filled marks are the finalists,
the diamond the knee, the dashed line the efficient frontier.)

**What the table says.**

- **Search gains, but little, and only with full rollouts.** The three finalists at 10,000 hands
  all beat the raw network with ranges above zero: +0.82, +1.34 and +0.88 points a hand. For
  scale, the raw network beats three `hard` by +5.9 and the old expert by +2.2, so the best
  search adds about a fifth of the network's own margin over `hard`. **Regression to the
  mean**: the same three read +0.87, +2.26 and +2.50 on their first 2,000 hands; a screen row
  chosen for a high mean loses about half of it when played on, so the 2,000-hand rows
  (`d8` +1.29, `d16` +1.10, `net-d4` +1.36) should be read as "about +1 or less", not as the
  best settings.
- **More determinizations help up to 128, then nothing.** Along `n` at `k 3`: 16 reads +0.31
  and 32 +0.48 (both 10,000 hands, job 680, neither range clear of zero), 64 +0.86 (2,000
  hands), 128 +1.34, 256 +0.02 (1,000 hands only, range ±2.5). The two cheap rows had read
  +0.08 at 2,000 hands; at 10,000 they rose, but stay below the finalists. More candidates hurt:
  `k 5` +0.70, `k 8` -0.55 (the fourth and later candidates are rarely better than the
  network's move, and each costs rollouts). Cutting the rollout at depth 4, 8 or 16 and reading
  the value head is no better than playing the hand out (`d4` +0.88 at 10,000 hands against
  `full` +0.86 at 2,000) and costs 4 x the time, 13 x on a phone (the value leaf calls the
  network, 3 x slower in WebAssembly). The network rollout at depth 4 (`net-d4`) reads +1.36
  but costs 15 x `k3-n128` and its range covers 0; it is not resolved and not affordable (34 s
  a decision on a phone, 3.7 s native). **Task 38b's condition** (no play-out setting with a
  95 % range above the raw network) is not met: three settings have ranges above zero, so by
  its own line Task 38b is ticked with no PUCT search.
- **Paired differences between the 10,000-hand rows** (same 2,500 walls, same opponents; the
  wall-to-wall correlation between two settings' points is only 0.05-0.19, so pairing narrows
  little): `k3-n128` - `k2-n64` +0.52 [-0.40, +1.44]; `k3-n128` - `d4` +0.46 [-0.71, +1.58];
  `d4` - `k2-n64` +0.06 [-0.98, +1.10]; `k3-n128` - `k3-n16` **+1.03 [+0.06, +1.97]** (2.1
  standard errors); `k3-n128` - `k3-n32` +0.86 [-0.08, +1.80] (1.7); `k2-n64` - `k3-n16`
  +0.51 [-0.24, +1.29] (1.2); `k2-n64` - `k3-n32` +0.34 [-0.48, +1.16]; `k3-n32` - `k3-n16`
  +0.17 [-0.62, +1.00]. The five confirmed rows rise monotonically with cost (every paired step
  positive); only the step from `k3-n16` to the best is resolved. The step from `k2-n64` to
  `k3-n128` is 1.1 standard errors: likely real but not resolved at 10,000 hands (resolving
  ±0.5 at this noise needs about 40,000 hands a side).
- **Against the app's levels** (500 walls): every finalist and the raw network beat three
  `hard` by 5-7 points a hand and the old expert (`pimc:samples=96,candidates=4`) by 2-5. The
  knee `k2-n64` beats the old expert by +4.45 [+0.98, +7.82] at a quarter of its time on this
  measure (the old expert's bot move is 360 ms in the app's own Chromium timing, hk-games
  `docs/bot-speed.md`; `k2-n64` is 109 ms in Node).
- **Gain per doubling of time** along the frontier of the measured rows: 38 -> 84 ms
  (`k3-n16` -> `k2-n64`, +0.31 -> +0.82) +0.45 a doubling (+0.20 to `k3-n32`, then +1.20 over
  the short step to `k2-n64`); 84 -> 246 ms (`k2-n64` -> `k3-n128`) +0.34 a doubling (+0.09
  then +0.43 through `k3-n64`); 246 -> 3,688 ms (`k3-n128` -> `net-d4`) +0.005 a doubling.
  Least-squares slope over the frontier 0.15 points a doubling. **The curve bends between 84
  and 246 ms native: steady returns up to about 100 ms, three-quarters of that to 250 ms, and
  past 250 ms nothing measurable.**

## 3. The knee: expert and analysis settings

Rule (plan Task 39, as big2): among settings whose phone 95th percentile is at most 1,000 ms
for a bot move, the cheapest whose gain is within 0.2 points a hand of the best measured gain
or whose 95 % range overlaps the best's. Three readings were needed and are in the driver
(`experiments/expert_search_budget.py`, `knee`): the best gain is read among the settings with
the most hands (the confirmed ones, since a screen row picked for its mean regresses: above);
"range overlaps the best's" is read as the paired difference best - setting on their shared walls
reaching 0 (the marginal ranges of two 10,000-hand rows are ±0.6-0.8 wide and overlap even when
the paired difference, the test that uses the same walls, says one is below: `k3-n16` at +0.31
[-0.28, +0.89] overlaps `k3-n128`'s [+0.59, +2.16], yet `k3-n128` - `k3-n16` is +1.03
[+0.06, +1.97]); and a setting whose own range includes 0 is no knee (the raw network, at 2 ms,
is the cheaper setting it cannot be told from). Without these the driver named
`k3-n16-fast-full`, first (2026-12-02, +0.08 at 2,000 hands) because its ±1.5 range overlapped
the `net-d4` screen row's ±2.3 range, then (2026-12-03, +0.31 at 10,000 hands, job 680) by the
marginal overlap above: a knee by lack of evidence, not by evidence. The analysis setting with
no time limit is the best confirmed gain itself (the plan asks for "the best setting for
background analysis"), with the cheaper settings at parity listed beside it.

- **Expert (bot move, phone 95th percentile at most 1,000 ms): `k2-n64-fast-full`**
  (`netsearch:path=runs/luckless48/final.mjnn,candidates=2,samples=64,rollout=fast,belief=models/belief-order.mjnn,weights=1`):
  +0.82 [+0.20, +1.45] points a hand over the raw network at 10,000 hands; native 84 ms median,
  150 ms p95; Node 109 / 182 ms; phone (3 x Node, assumed) 326 / 546 ms, within the 1,000 ms
  budget with half to spare. Within budget: `k3-n16` (phone p95 249 ms) and `k3-n32` (453 ms)
  are cheaper and were taken to 10,000 hands by **queue job 680** (`hk-39-cheap-confirm`,
  8 thread-hours) so the cheaper rows were resolved before Brian is asked: they read +0.31
  [-0.28, +0.89] and +0.48 [-0.19, +1.15], neither clear of the raw network, and `k3-n16` is
  resolvably below the best (paired +1.03 [+0.06, +1.97]); `k2-n64` is the cheapest setting
  whose gain is clear of zero. The 8 thread-hours bought 0.3-0.5 points a hand of cheaper
  setting over `k2-n64`'s 84 ms, about 46 ms a decision: not worth it at 326 ms a phone move
  against a 1,000 ms budget. `k3-n64-fast-full` (phone p95 693 ms) reads +0.86 at 2,000 hands
  for 1.35 x the time, no better than `k2-n64`; `k3-n128` (phone p95 1,297 ms, median 758) is
  over budget at the 95th percentile.
- **Analysis (hint, review, grade; no hard limit): `k3-n128-fast-full`**
  (`...,candidates=3,samples=128,rollout=fast,...`): +1.34 [+0.59, +2.16], the best measured
  gain; native 246 / 459 ms, Node 253 / 432 ms, phone about 0.76 s a decision (1.3 s at the
  95th percentile). `k2-n64` and `d4` are at parity by the paired test (`k3-n128` - `k2-n64`
  +0.52 [-0.40, +1.44], 1.1 standard errors), so a cheapest-at-parity reading would name
  `k2-n64`; the verdict takes `k3-n128` because there is no time limit, it is the best point
  estimate at 10,000 hands, and the rows below it rise monotonically with cost. If Task 42's labelling budget is tight, one setting (`k2-n64`) for expert and
  analysis is defensible; the grade lines then come from the same reference the expert plays.
  Cost for Task 42: about 0.25 thread-seconds a decision natively (`k3-n128`), 0.08 for
  `k2-n64`; a hand has about 70 decisions with a choice over four seats.
- **Not chosen**: value-leaf settings (`d4`, `d8`, `d16`): no gain over full rollouts, 4 x the
  native time and 13 x on a phone; `k 5` and `k 8`: no gain, more time; `n 256`: +0.02 at
  1,000 hands for twice `k3-n128`'s time; `net-d4`: unresolved, 15 x the time.

## 4. Caveats

- The phone column is an estimate: 3 x Node 22 on this PC for the finalists and the raw
  network, the rest scaled from native by the timed factor of the same leaf. hk-games
  `docs/bot-speed.md` has no phone row for mahjong (its Task P2); the app's own Chromium timing
  of the old expert (360 ms a bot move) suggests the factor is not far off. A real phone's number
  replaces the budget check when it exists; `k2-n64` would still fit at 2 x the assumed factor.
- Gains are against three copies of the raw network. Against the app's levels the ordering
  holds (`k3-n128` first, `k2-n64` and the raw network level with each other within ±2.4), but
  the levels columns are 2,000 hands each and separate little.
- The 95th percentiles were timed on a loaded PC (other workers' jobs); the medians are pinned
  and robust, the tails carry the load.
- The all-network twin is 0 on every wall by construction (deterministic raw network): the gain
  is the setting's mean against three raw networks; the twin only matters against the levels.
- Rows at 1,000-2,000 hands (±1.5 to ±2.5 points) order the knobs but do not resolve
  differences below about 1.5 points a hand; see the regression of the finalists above.
