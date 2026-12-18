# Known issues

Limits and traps found so far, newest first within each section.

## Windows build and environment

- **A one-item argument array built by an `if` reaches a native command as single characters.**
  `$a = if ($x) { @("k=v") } else { @() }` unrolls to a string, and `& node script @a` then
  passes `k`, `=`, `v` one by one (2026-12-16: timing job 2196 ran without `hand=`, so without
  the late reading). Write `$a = @(if ($x) { "k=v" })`.
- **`test_ppo_cnn.py::test_smoke_run_checkpoints_and_resume` can fail under load.** It trains
  for a fixed 0.67 minutes and needs two iterations; with several queue jobs running, one
  iteration took 0.69 minutes (`assert (1 >= 2)`, 2026-12-06, job 949). Rerun the one test
  inline before blaming a change: it passed alone in 4 minutes.

- **PPO rollouts stall at normal priority when other jobs fill every core.** The rollout
  wakes its Rust threads for a short burst after each GPU call; at equal priority each
  wake-up waits for a time slice. On 2026-10-30 the same code gave 47 K learner hands per
  hour at normal priority and 219 K at above normal, and a 5× cheaper encoding made no
  difference at normal priority. Measure throughput at both priorities
  (`ppo_cnn --priority above_normal`), and compare builds back to back.
- **The env's own cargo cannot link.** `environment.yml` installs conda-forge `rust`
  (`envs\mahjong\Library\bin\cargo.exe`, GNU toolchain). On Windows its link step fails with
  `dlltool.exe` not found. Fix: put rustup's MSVC toolchain first on `PATH`
  (`$env:PATH = "C:\Users\brian\.cargo\bin;" + $env:PATH`) after `conda activate mahjong`.
  The `rust` line stays in `environment.yml` because macOS uses it.
- **PyO3 needs `PYO3_PYTHON`.** With rustup's cargo, set
  `$env:PYO3_PYTHON = "C:\Users\brian\miniconda3\envs\mahjong\python.exe"` before
  `cargo test`, `cargo clippy` or `pip install -e`, so the `pybind` crate builds against the
  env's Python and not whichever one PyO3 finds first.
- **App Control blocks some fresh executables.** A just-built build script or test binary can
  fail with os error 4551. Running the same command again passes (see
  `crates/app-api/README.md`).
- **`npm install --prefix web` fails** with npm 10.8.2 from the env: npm looks for
  `package.json` in the repo root (ENOENT). Run `npm install` inside `web\` instead.
- **`make` is not installed** on this PC. Run each recipe's lines from the Makefile by hand;
  `CLAUDE.md` lists them for Windows.
- **CUDA torch:** with driver 610.88, `pip install torch --index-url
  https://download.pytorch.org/whl/cu130` gives torch 2.14.1+cu130 with
  `torch.cuda.is_available() == True`.

## Tests

- **The pre-push check's debug `cargo test` takes about 40 minutes on a loaded PC** (2026-12-18, Task 60:
  2,404 s, then pytest 742 s). The registry gives hk-mahjong-lab `ciLocal.stepTimeoutMinutes` 60; at the default
  30 the step was stopped. A push that fails in seconds on "dlltool.exe not found" found the env's own GNU cargo:
  `ci-local.ps1` puts rustup's cargo first since framework commit 357e3c1.

- **On a loaded PC a debug `cargo test` of the app engine can pass 30 minutes in the build**
  (2026-12-17, Task 60: two crates' debug build and the hand-model tests did not finish in 30
  minutes beside five queue jobs). Run the targeted tests with `--release` when the release
  build already exists (`evreview`): both tests ran in about 1 minute there.

- **`make lint`'s clippy step fails on main with Rust 1.100** (2026-12-13): `needless_range_loop`
  in `crates/hk/src/hand.rs`, `position.rs` and `crates/analysis/src/shanten.rs`, code untouched
  since October; a newer clippy flags it. CI runs no clippy. Lint a change with
  `cargo clippy -p <crate> --all-targets` and read only its own crate's warnings.

- **The pre-push hook runs the Linux CI jobs in WSL and needs Rust there.** Installed once on
  2026-12-12 (`wsl -d Ubuntu-24.04 -- bash .../.claude/tools/ci-wsl-setup.sh --rust stable`,
  Rust 1.100.1) and a C linker for the build scripts
  (`wsl -d Ubuntu-24.04 -u root -- apt-get install -y build-essential`, gcc 13.3). Without
  either, the hook refuses every push.

- **`ev_range_check.py accuracy` takes about 10 minutes, `report` several.** Each group's
  scores bootstrap 2,000 times per estimator; a call with a 2-minute tool timeout gets moved to
  the background. Run them in the background and read the output file. Run `subset`/`report`
  only after the evcheck run has finished writing (2026-12-10: `subset` on an empty folder
  crashed; fixed 2026-12-12).

- **Two app-api budget tests fail under outside CPU load.**
  `rule_based_bots_and_expert_answer_within_budget` and
  `review_has_one_item_per_decision_of_the_seat` (`crates/app-api/tests/api.rs`) check wall-clock
  time. Their test lock keeps other tests in the same binary away, but not other programs. On
  2026-10-29, with other projects' training jobs running, `cargo test --workspace` failed them
  twice (expert used 5.8 s and 6.6 s; the debug limit is 4.5 s). Run alone,
  `cargo test -p mahjong-app-api --test api` passed all 14 in 32 s, and a third full run passed. When they fail, rerun that
  binary alone before treating it as a real failure. `crates/app-api/` belongs to the app
  stream, so this repo's sessions do not change those tests.
- **Load slows the whole suite.** On an idle PC `cargo test --workspace` took 112 s; under load
  it took 255–636 s (277 s for the passing run) (`faan_targets` and `shanten_brute` alone took 1–5 min each). `pytest` took
  368 s under load, and 821 s on 2026-10-30 beside the Task 13 labeller (8 threads).

## Random streams

- **Use `ChaCha8Rng` and u32 index draws in anything the app runs.** `SmallRng` is a
  different generator on wasm32 than on 64-bit, and rand 0.8 reads 32 bits for a usize
  range on wasm32 but 64 on native. Either one made the app's WebAssembly `expert` play
  other moves than the server for the same seed (hk-games D28). Since 2026-10-30 PIMC,
  `solo`, the tournament walls and bootstrap use `ChaCha8Rng`, and the random bots draw
  `gen_range(0..len as u32)`. `shuffle` and `choose` are safe: rand 0.8 draws u32 for them.
  A check on 3 seeded hands × 30 moves (`expert`, budget 0): the native and Node builds
  agreed on 90 of 90 moves; before the change they differed on 5 of 24.
  Consequence: a tournament seed deals other walls than it did before that date.

## Worker sessions

- **Health-check commits can drop "(waiting: ...)" marks from plan lines.** On 2026-12-02
  two "Health check:" commits removed the marks on Tasks 39 and 40, so both read as startable
  while their queue jobs still ran. Before claiming a task, compare its plan line with its
  `docs/board.md` Results line and `jobq.ps1 status`; if a job for it runs, ask the
  orchestrator. A queue job writes its results into the checkout of the slot that started it
  (for example slot 2's `runs\...`), not the workers worktree; copy them over (`runs/` is
  gitignored except listed files).
- **Self-play networks live only in the workers worktree.** `runs/luckless48/final.mjnn`
  (hour 72) and `runs/luckless/final.mjnn` (hour 24) are in
  `repo\.worktrees\hk-mahjong-lab-workers\runs\`; other worker checkouts copy them in. Build
  `_core` per checkout without touching the shared env: `cargo build --release -p
  mahjong-pybind`, then `Copy-Item target\release\_core.dll python\mahjong\_core.pyd`, and run
  Python with `PYTHONPATH=python`. The luckless48 `.mjnn` export drops the value head's oracle
  input; the oracle critic is in `final.pt` (`python/mahjong/drawluck.py` `oracle_values`).
- **Timing from a worker shell must be pinned to one performance core.** Unpinned, the raw
  network read 23–78 ms against 2.6 ms pinned to CPU 4 (2026-12-02). Pin from the PowerShell
  tool (`cmd /c start /b /wait /affinity 10 ...`, or `Start-Process -PassThru` with
  `ProcessorAffinity = 0x10`, see `runs/p13_distill/time_node.ps1`); the same `cmd /c` line
  hangs from the Bash tool because MSYS rewrites `/c`. Queue jobs are already pinned by
  `run-job.ps1`.
- **Judge parity by the paired difference, not by overlapping ranges.** At a per-wall SD of
  15–20 points, two 10,000-hand rows' 95 % ranges overlap even when the paired difference on
  the same walls is resolved (Task 39: `k3-n128` − `k3-n16` = +1.03 [+0.06, +1.97]).
  `knee()` in `experiments/expert_search_budget.py` now tests parity this way.
- **Call the env's Python by path.** The Bash tool has no `python` on PATH and `conda activate
  mahjong` fails in the PowerShell tool ("Run 'conda init'"); use
  `C:\Users\brian\miniconda3\envs\mahjong\python.exe`.
- **Windows PowerShell `Get-Content`/`Set-Content` mangles non-ASCII text.** It reads a UTF-8
  Rust file as ANSI and writes a BOM; edit with the Edit tool or Python
  (`encoding="utf-8"`). PowerShell here-strings passed through the tool lose their double
  quotes, and Bash heredocs above about 20 KB fail with ENAMETOOLONG: put scripts in a file.
- **`cargo test` can fail with LNK1104** on `target\release\examples\budget_match.exe` while a
  queue job runs it; test with `--lib --tests`.
- **`drawluck.METHODS` has three entries when `runs/p13_distill/value-distilled.mjnn` exists**;
  tests must iterate it, not hard-code head/oracle. The draw-luck page shows the third value
  only if the file existed at server start-up.
- Workers set `PYTHONPATH` and check `mahjong.__file__` points at their own checkout; never repoint a shared conda env. (From the orchestrator's rules-for-me, framework Task R20, 2026-12-05)
- **`python -I` ignores `PYTHONPATH`.** The working agreement's `python -I <file>` is for
  stand-alone scratch scripts only: `-I` implies `-E`, so a script that imports `mahjong`
  from the checkout fails with "No module named 'mahjong'". Run repo code with `python -s`
  (or no flag) and an absolute `PYTHONPATH` (Task 43, 2026-12-05).
- **Unpinned luck terms and bot play run 3-5x slower than their pinned timings.** From a worker
  shell with other jobs loading the PC, one hand's luck terms (about 60 draws × 30 alternatives
  of the distilled head) took 6.5 s and `netsearch` `k3-n128` 0.9 s a decision; the queue's
  pinned jobs are the timings to size by (Task 43's job 859 sizes the run from the unpinned
  figures, so it is an upper bound).
- **The test job hangs for hours in a checkout without `web
ode_modules`.** The project's test
  command ends with `npx vitest run`; where `web
ode_modules` is missing, npx asks whether to
  install vitest and waits on a console nobody answers (jobs 894 and 896, 2026-12-06: cargo and
  pytest done in 20 minutes, then 2 hours idle at 2 s of CPU). Before `run-project-tests.ps1`,
  run `npm install` inside `web\` once per checkout (the env's npm; `npm install --prefix web`
  fails, see above). Cancel a hung job with `jobq.ps1 cancel <id>` (Task 43b, 2026-12-06).
- **A stray `.mjnn` in `models/` fails `cargo test`.** `crates/search/tests/model_files.rs` plays
  every `models/*.mjnn` as a policy or a belief network; a file that is neither (Task 15's
  `risk.mjnn`, left untracked in checkout `hk-mahjong-lab-3`) panics with "not a belief model".
  Keep study models under `runs/` (the risk files now sit in `runs/risk/`); only the app's
  networks go in `models/` (Task 43b, 2026-12-06).
- **The stable relabelling's `loss_se` against the pick is an upper bound.** In
  `runs/p13_mistakes_stable/decisions-*.jsonl` (main checkout `repo\hk-mahjong-lab`, not the
  worktrees: pass `--src`) `loss_se` is the sum of two moves' errors whenever neither the pick nor
  the played move is the stable best (`mine_mistakes.stable_loss`), about half the decisions; its
  median is 0.85 against 0.60 for the played move's own `moves[].loss_se`. Measure noise (the great
  line) on the per-move errors, not on that field (Task 43b, 2026-12-06).
- **A seats-swapped check must pin every half.** `split_by_rotation` tags all four seats of a
  game `/A` or `/B` by rotation parity, so the A games and the B games never meet. In
  `chess.fit_ratings` (one pin, `random/A`) the B half then floats free: the least-squares
  solver returns the half whose ratings sum to zero, about 1,700 points below A in Task 43's
  first report, which read like a seat effect (the seat means were flat). Fit each half apart
  with random pinned (`seat_swapped_fits` in `experiments/grading_rating.py`). Task 40's
  `fit_strengths` is safe only because its default pin normalises both halves the same way
  (Task 43, 2026-12-06).

- **A smoke run of the rating fit needs two walls a pairing.** `chess.fit_ratings` drops a
  pairing whose standard error is infinite, and one wall gives exactly that. A probe that played
  one wall per opponent stays at rating 0 and its bootstrap ranges run over thousands of points
  (Task 48's `elo_ladder.py ten` smoke run, 2026-12-08). Smoke-test the drivers at 2 walls or more.
- **Rebuild `_core.pyd` before freezing a job package.** A checkout's `python\mahjong\_core.pyd`
  is not rebuilt by `git pull`. On 2026-12-08 the main clone's build predated Task 46's
  `netsearch.rs` change. Compare `git log --since=<pyd time> -- crates/` first (Task 48).

## Task 46 (the app engine), 2026-12-06

- **`run-project-tests.ps1` outlives a 10-minute tool call.** The debug suite takes about 20
  minutes; started with `run_in_background` and the default timeout, the wrapper was killed while
  its queue job kept running. Give the call `timeout` 2400000 or read `jobq.ps1 log <id>`.
- **A one-legal-move decision is rare.** `easy` bots on 40 hands never met one; `random` bots
  (who claim often) do within a few hundred hands (`forced_position` in
  `crates/app-api/tests/api.rs`).
- **The app's levels, searches and grade lines live in `crates/app-api/engine-settings.json`**,
  compiled in with `include_str!`; a test checks every `BOT_LEVELS` entry has settings.

- **Wall-clock timings of a pinned Node run swing 2-3x while a 16-thread queue job shares the
  cores** (Task 46d: hint medians 6.7-9.4 s for the same build). Compare builds on the process's
  CPU time instead (`expert_time.mjs` prints `cpu_ms`; 2.2-2.6 s, in line with Task 46's 2.9 s
  wall-clock), alternate old and new runs, and build the old one in its own `CARGO_TARGET_DIR`:
  wasm-pack from a second worktree into the same target dir reused the new `.wasm` unchanged.

## Task 44 (puzzles), 2026-12-06

- **A running Python holds `python\mahjong\_core.pyd` open** ("Device or resource busy" on copy).
  Rename the old file first (`mv _core.pyd _core.old.pyd.tmp`), copy the new build in, delete the
  `.tmp` later. Build the extension and the app engine outside OneDrive:
  `$env:CARGO_TARGET_DIR = <temp>`; `cargo build --release -p mahjong-pybind` and
  `cargo build --release -p mahjong-app-api --features python`; copy `_core.dll` to
  `python\mahjong\_core.pyd` and `mahjong_app_api.dll` to `python\mahjong_app_api.pyd` (both
  gitignored; the puzzle job's `-Freeze` copies both).
- **The old hk-games pool sits beside the main clone, not beside a worktree.** From
  `.worktrees\hk-mahjong-lab-N`, `..\hk-games` does not exist; `mistake_puzzles.py` looks one level
  higher too (2026-12-07), but `test_theme_matches_the_pool_on_50_puzzles` still skips there.
- **`HkState(seed)` and the app's `new_game(seed)` deal different walls** (SmallRng against
  ChaCha8). `mahjong._core.deal_wall(seed)` gives the wall `HkState(seed)` deals from, so a bot
  game can be handed to the app engine as a position (`from_wall`, then history codes).
- **`runs/p13_mistakes_stable/hands.jsonl` keeps only game and band**; seeds and actions are in
  `runs/p13_mistakes/hands.jsonl`.

## Puzzles

- **A search's option priors are its own network's.** `NetSearcher(spec).score_all` reports each
  option's `prior` from the network in that spec. Task 44 priced the hour-72 temperature rungs
  from the stable reference's priors (`value-distilled.mjnn`), whose policy differs by up to 0.70;
  Task 44b reads the rungs' own network with `drawluck.policy_probs` (`mistake_puzzles.net_priors`).

## Task 46e (one search for the app), 2026-12-06

- **A queued cpu job can start within seconds.** `jobq status` showed 17 queued jobs ahead, but
  job 948 started 20 s after `add` (the running 16-thread job had ended). Finish every edit of the
  files a job reads (the frozen `pkg`, the driver) before `jobq.ps1 add`, never after.
- **`-Freeze` on a running job's package destroys it.** `Remove-Item -Recurse` on `<out>\pkg` fails
  at the worker processes' `_core.pyd` (access denied; renaming does not help) after deleting the
  rest, so the running job keeps its loaded code but a restarted worker would crash. Cancel the job
  first (`jobq.ps1 cancel <id>`), wait for its python processes to exit, then freeze and re-add.
- **The `stable` relabel's `repeat` records now carry every move's new-seed EV** (`moves`:
  action, ev, prior, loss_se) so a reader can grade the repeat under another candidate rule;
  older files (`runs/p13_mistakes_stable`) have only `best` and `loss`, and
  `experiments/grading_lines_k2.py` then reports 0 repeats checked.

## Task 57 (the review reads the result head), 2026-12-15

- **The `review` reference reads `models/value-result.head`, which fits the app network only.**
  The head reads the suit-shared network's 512 merged outputs; `ValueHead::fits` checks the
  shape, not the weights, so another CNN of the same shape runs but reads nonsense. It was
  exported from `runs/evgap/value-real-100k/value-real-ft.mjnn` with
  `crates/search/examples/export_value_head.rs`, which checks the trunk and the policy against
  `value-distilled.mjnn` (hash d23b3a4c…, the one hk-games ships) bit for bit. A dense test
  network has no merged output: tests and `evreview` runs with one set `value_head: None`
  (`evreview ... value_head=own`). A new app network needs a new head.
- **`review_measure.py`'s stdout stops after the regret table; the full tables are in
  `<out dir>/review-<label>.txt`.** It is a Windows Python: give it `C:/...` paths, not Git
  Bash's `/c/...` ("--extra: no file"). Position ids repeat between the benchmark sets
  (`runs/evcheck/main`, `big`) and the fresh set (`runs/evcheck/fresh`), so the two cannot share
  one run; `experiments/review_pooled_share.py` pools the share over every legal move.

## Task 59 (the late reading on the hand model's layouts), 2026-12-16

- **The hand model's engine files are not in git.** `hand_model.py export --tag i --to
  runs/evgap/hand-real/hand-i-half.mjhm --half` writes the 7.6 MB file the late reading reads
  (15.2 MB without `--half`); the `.pt` checkpoints stay under `runs/evgap/hand-real`. Only the
  small random test model (`crates/search/tests/data/hand-tiny.mjhm`) is committed. The
  `.mjhm` extension keeps these files out of `model_files.rs`, which plays every
  `models/*.mjnn`.
- **The hand model reads the input row in float16 in PyTorch.** `hand_real.py` stores the rows
  as float16 and `sparse_batch` feeds those values; the engine reads the exact float32 row. The
  parity fixtures store the float16-rounded values, so the test compares like with like.
- **The small model's parity test takes about 100 s in a debug build.** Its random weights
  seldom fill a hand at the distance from ready they drew, so most hands are filled the full 8
  times. Model i's own check runs in release: `cargo test --release -p mahjong-search --test
  hand_model -- --ignored` (fixtures from `hand_model.py fixture --tag i`, under `runs/`).
- **Split a queued `evreview` into separate output files.** Two processes appending to one
  rows file can interleave lines; give each its own `out=` (and `from=`/`to=` or its own
  positions file) and join them afterwards. With the CPU lane full, 2-thread jobs still start
  at once (at most 4 small jobs), so two 2-thread halves start where one 6-thread job waits.

## Task 58 (the review's second pass), 2026-12-15

- **Worktrees of this repo must not share one `CARGO_TARGET_DIR`.** Cargo keys workspace crates
  by their relative path, so a second checkout's build reuses the first one's stale `mahjong-search`
  rlib ("no variant `NetSampled`" while `cargo check` passed). Give each checkout its own target folder.
- **`jobq.ps1 add -ScriptArgs "... -Threads 4,6"` fails** ("Cannot convert value to type
  System.String"): PowerShell reads `4,6` as an array. Quote it: `-Threads '4,6'`.
- **A review pin by exact bits passes on Windows and fails in WSL**: the last bits of the EVs
  differ between the platforms' maths. Pin EVs within 1e-9 (`the_first_pass_answers_as_task_57`).
- **In the timing harness every decision gets the second pass**: its played move is the network's
  fourth choice, never the first. The app runs it only where the human left the first choice, so
  the harness's times are an upper bound.

## Task 53 (the review timed as a phone would run it), 2026-12-13

- **Build the SIMD WebAssembly in its own target folder.** `RUSTFLAGS="-C target-feature=+simd128"`
  with its own `CARGO_TARGET_DIR`, or cargo rebuilds everything each time the flags change.
  `crates/search-wasm`'s `wasm-opt` line carries `--enable-simd` so the same line optimises both builds.
- **The SIMD build reads the value network 3.5 times faster** (3.5 ms against 12.4 ms a read, Node,
  pinned to CPU 4, under load, 2026-12-13). A hand-blocked kernel (one weight row against four
  positions at once, same results) gained 7 % on the plain build and made the SIMD build twice as
  slow (6.7 ms): the compiler stops vectorising it. Don't hand-block `net::dot` without
  `core::arch::wasm32` intrinsics.
- **Node 22 has no WebGPU** (`navigator.gpu` is undefined), so a GPU backend cannot be timed in
  Node; only the phone (hk-games) can time one.
- **WebAssembly worker threads here are separate instances**, each with its own copy of the networks
  (`crates/search-wasm/js/review-pool.mjs`); the search's own `threads` setting needs rayon and shared
  memory, which this build does not have.
