// The whole-hand form as a phone would run it, timed in Node WebAssembly (plan 2026-11-16
// Task 106; docs/study-results/2026-12-23-move-ev.md).
//
//   RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_DIR=<its own folder>
//        wasm-pack build crates/search-wasm --target nodejs --release --out-dir <pkg>
//   node experiments/form_phone_timing.mjs pkg=<pkg> net=<key's network .mjnn>
//        belief=<belief .mjnn> player=<play-out player .mjnn> pair=<pair .mjnn>
//        value=<value network .mjnn> hand=<hand model .mjhm> early=<per-move model .mjnn>
//        positions=<positions.jsonl> out=<times.jsonl>
//        [stretches=24:3x48@12,36:3x64@12,48:5x128] [step=1] [offset=0]
//
// A line of `positions` is a hand of `evpos`: every decision its seat had up to the line's
// own gets figures. On one thread the script runs each pass of the hand whole and times it,
// then joins the passes (the early decisions' per-move model runs there). A pass finds no
// kept work of another, as on a thread that runs one pass of a stretch.
//
// The lab's unit check, one value read of the key's network, stands before a hand's first
// pass and after each one. It runs in a module instance of its own. A quiet PC reads 2.18 ms
// there; a phone's time is three times the Node time over (unit check / 2.18). `memory` is
// the form's own instance's, which lives for the whole run and loads the networks anew before
// each pass: more than a worker needs that loads them once.
//
// `out` gets one JSON line a hand, with times and figures and no tile. A hand that is in the
// file already is skipped, so a run that was stopped goes on where it was.
import { createRequire } from "node:module";
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const a = Object.fromEntries(process.argv.slice(2).map((s) => s.split(/=(.*)/s).slice(0, 2)));
const files = ["player", "pair", "value", "hand", "early"];
const fail = (why) => {
  console.error(why);
  process.exit(2);
};
for (const k of ["pkg", "net", "belief", ...files, "positions", "out"]) {
  if (!a[k]) fail(`missing ${k}=; see the header`);
}
const stretches = a.stretches ?? "24:3x48@12,36:3x64@12,48:5x128";
const [step, offset] = [Number(a.step ?? 1), Number(a.offset ?? 0)];
const lines = readFileSync(a.positions, "utf8").split("\n").filter((l) => l.trim());

// Each call makes a new instance of the module, with a memory of its own.
const require = createRequire(import.meta.url);
const instance = () => {
  const file = require.resolve(resolve(a.pkg));
  delete require.cache[file];
  return require(file);
};
const lab = instance();
const pkg = instance();
const nets = files.map((k) => readFileSync(a[k]));
const load = () => pkg.form_init(...nets, stretches);
const cpu = () => {
  const u = process.cpuUsage();
  return (u.user + u.system) / 1e6;
};
// The seconds `f` takes by the clock and by the processor, and what it gives.
const timed = (f) => {
  const [c, t] = [cpu(), performance.now()];
  const got = f();
  return { s: (performance.now() - t) / 1000, cpu_s: cpu() - c, got };
};
const median = (v) => [...v].sort((x, y) => x - y)[Math.floor(v.length / 2)];
// The unit check in ms: ten reads a timing, three rounds over the same six hands (the first
// ones whose last decision the review can read). Beside it the processor's share of the
// check's time.
const checks = [];
const unit = () => {
  const v = [];
  const read = (l) => v.push(timed(() => lab.review_value_reads(l, 10)).s * 100);
  const whole = timed(() => {
    for (let k = 0; k < 3; k++) checks.forEach(read);
  });
  return [median(v), whole.cpu_s / whole.s];
};

const done = new Set();
if (existsSync(a.out)) {
  const kept = readFileSync(a.out, "utf8").split("\n");
  // A run that was stopped may have cut its last line short: that hand is timed again.
  if (kept.pop()) writeFileSync(a.out, kept.map((l) => l + "\n").join(""));
  for (const l of kept) {
    const row = JSON.parse(l);
    if (row.stretches !== stretches) fail(`${a.out} holds times of ${row.stretches}`);
    done.add(row.id);
  }
}

lab.review_init(readFileSync(a.net), readFileSync(a.belief));
for (const l of lines) {
  try {
    if (checks.length < 6 && lab.review_value_reads(l, 1)) checks.push(l);
  } catch {
    // (no decision the review reads)
  }
}
if (!checks.length) fail("no hand for the unit check");
unit(); // warm-up, not counted
load();
const warm = lines.find((l) => pkg.form_jobs(l).length);
if (!warm) fail("no hand reaches a stretch");
pkg.form_pass(warm, ...[...pkg.form_jobs(warm)].slice(0, 2)); // warm-up, not counted

// How many numbers a move has in a pass: each stretch's value read, and the end.
const wide = stretches.split(",").map((s) => (s.includes("@") ? 2 : 1));
const mine = lines.filter((_, i) => i % step === offset);
for (const line of mine) {
  const { id, seat, discards } = JSON.parse(line);
  if (done.has(id)) continue;
  const units = [unit()];
  const jobs = [...pkg.form_jobs(line)];
  const passes = [];
  let all = [];
  for (let j = 0; j < jobs.length; j += 2) {
    const [stretch, number] = jobs.slice(j, j + 2);
    load();
    const { s, cpu_s, got } = timed(() => pkg.form_pass(line, stretch, number));
    // Each decision's place in the hand, its seconds, its play-outs', its moves (none where the
    // pass read nothing). The pass's own three numbers stand before them.
    const steps = [];
    for (let i = 3; i < got.length; i += 4 + got[i + 3] * wide[stretch]) {
      steps.push([...got.slice(i, i + 4)]);
    }
    passes.push({ stretch, number, s, cpu_s, steps });
    all = all.concat([...got]);
    units.push(unit());
  }
  const join = timed(() => JSON.parse(pkg.form_figures(line, Float64Array.from(all))));
  const decisions = join.got.decisions.map(({ moves, ...d }) => ({ ...d, choices: moves.length }));
  const row = {
    id, seat, discards, stretches, decisions, passes, join_s: join.s, join_cpu_s: join.cpu_s,
    units, memory: pkg.form_memory(), at: new Date().toISOString(),
  };
  appendFileSync(a.out, JSON.stringify(row) + "\n");
  const sum = passes.reduce((x, p) => x + p.s, join.s);
  console.error(
    `hand ${id}: ${decisions.length} decisions, ${passes.length} passes, ${sum.toFixed(1)} s, ` +
      `unit check ${median(units.map((u) => u[0])).toFixed(2)} ms, ` +
      `${(row.memory / 2 ** 20).toFixed(0)} MB`,
  );
}
console.error("done");
