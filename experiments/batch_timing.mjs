// The network's batched forward pass against one input at a time, timed in Node
// WebAssembly on one thread (answer key study, docs/study-results/2026-12-15-answer-key.md;
// natively: the `evbatch` binary).
//
//   wasm-pack build crates/search-wasm --target nodejs --release --out-dir <pkg>
//   (SIMD: the same with RUSTFLAGS="-C target-feature=+simd128", its own CARGO_TARGET_DIR)
//   node experiments/batch_timing.mjs pkg=<pkg> net=<.mjnn> [count=256]
//        [batches=1,2,4,8,16,32,64] [reps=3] [seed=1] [out=<result.json>]
//
// Prints the JSON of mahjong_evcheck::batch::timing_json: calls a second of the single
// pass and of the batched pass at each size, and how many outputs differ in any bit.
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const a = Object.fromEntries(process.argv.slice(2).map((s) => s.split(/=(.*)/s).slice(0, 2)));
for (const k of ["pkg", "net"]) {
  if (!a[k]) {
    console.error(`missing ${k}=; see the header`);
    process.exit(2);
  }
}
const require = createRequire(import.meta.url);
const pkg = require(resolve(a.pkg));
const out = pkg.time_batch(
  readFileSync(a.net),
  Number(a.count ?? 256),
  a.batches ?? "1,2,4,8,16,32,64",
  Number(a.reps ?? 3),
  BigInt(a.seed ?? 1),
);
console.log(out);
if (a.out) writeFileSync(a.out, out + "\n");
