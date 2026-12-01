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
