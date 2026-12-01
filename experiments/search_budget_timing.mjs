// Node twin of crates/search/examples/budget_time.rs for the budget study (plan 2026-11-16
// Task 39): the same setting timed in the WebAssembly build of crates/search-wasm.
//   wasm-pack build crates/search-wasm --target nodejs --release --out-dir <dir>
//   node experiments/search_budget_timing.mjs <dir> <net.mjnn> <belief.mjnn|none> <setting> [count=330] [warmup=30] [seed=7]
// Prints one JSON line with the rows after the warm-up ([{ms, legal, phase}, ...]).
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
const require = createRequire(import.meta.url);
const [dir, netPath, beliefPath, setting, countArg, warmupArg, seedArg] = process.argv.slice(2);
if (!setting) {
  console.error("usage: search_budget_timing.mjs <pkg dir> <net.mjnn> <belief.mjnn|none> <setting> [count] [warmup] [seed]");
  process.exit(2);
}
const pkg = require(resolve(dir));
const net = readFileSync(netPath);
const belief = beliefPath && beliefPath !== "none" ? readFileSync(beliefPath) : new Uint8Array(0);
const count = Number(countArg ?? 330);
const warmup = Number(warmupArg ?? 30);
const seed = BigInt(seedArg ?? 7);
const text = pkg.time_setting(net, belief, setting, count, seed);
const rows = JSON.parse(text);
if (!Array.isArray(rows)) throw new Error(text);
const kept = rows.slice(Math.min(warmup, rows.length));
const ms = kept.map((r) => r.ms).sort((a, b) => a - b);
const q = (p) => ms[Math.round((ms.length - 1) * p)];
console.error(`${setting}: Node median ${q(0.5).toFixed(1)} ms, p95 ${q(0.95).toFixed(1)} ms (${ms.length} decisions)`);
console.log(JSON.stringify(kept));
