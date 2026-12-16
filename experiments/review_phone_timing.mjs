// The review as a phone would run it, timed in Node WebAssembly (plan 2026-11-16 Task 53).
//
//   wasm-pack build crates/search-wasm --target nodejs --release --out-dir <pkg>
//   (SIMD: the same with RUSTFLAGS="-C target-feature=+simd128", its own CARGO_TARGET_DIR)
//   node experiments/review_phone_timing.mjs pkg=<pkg> label=<plain|simd> net=<value .mjnn>
//        belief=<belief .mjnn> positions=<positions.jsonl> out=<result.json>
//        [threads=1,4,6] [review=review] [per_band=10] [hands=3] [units=1] [seed=1]
//        [second=0] [hand=<hand model .mjhm>]
//
// `second=1` (Task 58): each decision also gets the review's second pass (the network
// plays the 4-discard round for the played move and the first choice), queued behind
// every first pass; a decision's time is then until its second pass is in (`first_s`:
// until its first review), and the hands' time includes the second passes.
// `hand=` (Task 59): each decision from the late reading's discard on (the 48th) is read
// the late way instead: every legal move, the network's round on layouts the hand model
// draws (results get "-late"). The units then add the hand model's draw, per layout and per
// late decision, so the late reading's thread time splits into the draws and the round.
// With a hand model the review's middle reading (Task 60) is on too: each decision from its
// `from` (the 24th discard) up to the late reading's is read the same way on the middle's
// layouts, and the late reading then uses the middle's `late_layouts`; its thread time is
// reported apart (`middle_thread_s`).
// What it times, on `per_band` benchmark positions in each of the six bands of discards
// (0-11, 12-23, 24-35, 36-47, 48-59, 60+; evenly spread by id among the positions where
// no win is legal):
// 1. Unit costs on one thread: one value read, one fast-bot choice (the counts the study
//    prices a review by).
// 2. For each thread count T: one decision at a time through crates/search-wasm/js/review-pool.mjs
//    (the network's top three and one played move scored, as the app reviews): the
//    seconds until its review is ready, and the thread time of each reading (the
//    4-discard look-ahead read by the value head, and the fast-bot play-outs to the end).
// 3. For each T: `hands` hands of 23 decisions (4, 4, 4, 4, 4 and 3 from the six bands, in
//    band order) through the queue, one decision every 127 / 23 phone seconds (the
//    shortest hand), so the queue meets the hand's real pace; at the hand's end the pool
//    says how many reviews are left, and the script times the rest. Plus a whole hand's
//    seconds from the decision times by resampling (2,000 hands of 23).
// Phone seconds are Node seconds times PHONE (an estimate: the study's ratio).
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { ReviewPool } from "../crates/search-wasm/js/review-pool.mjs";

const PHONE = 3; // phone seconds per Node second (estimate, docs/study-results/2026-12-13-review-ev.md)
const HAND_PHONE_S = 127; // the shortest hand, phone seconds
const HAND_DECISIONS = 23;
const BANDS = [0, 12, 24, 36, 48, 60];
const HAND_SPLIT = [4, 4, 4, 4, 4, 3];

const a = Object.fromEntries(process.argv.slice(2).map((s) => s.split(/=(.*)/s).slice(0, 2)));
for (const k of ["pkg", "net", "belief", "positions", "out"]) {
  if (!a[k]) {
    console.error(`missing ${k}=; see the header`);
    process.exit(2);
  }
}
const require = createRequire(import.meta.url);
const pkgDir = resolve(a.pkg);
const pkg = require(pkgDir);
const net = readFileSync(a.net);
const belief = readFileSync(a.belief);
const review = a.review ?? "review";
const seed = BigInt(a.seed ?? 1);
const threadsList = (a.threads ?? "1,4,6").split(",").filter(Boolean).map(Number);
const perBand = Number(a.per_band ?? 10);
const hands = Number(a.hands ?? 3);
const label = a.label ?? "plain";
const second = a.second === "1";
const hand = a.hand ? readFileSync(a.hand) : null;
const late = hand ? JSON.parse(pkg.review_late(review)) : null;
const isLate = (p) => late !== null && p.discards >= late.from;
const isMiddle = (p) => isLate(p) && late.middle !== null && p.discards < late.late_from;

const q = (xs, p) => {
  const s = [...xs].sort((x, y) => x - y);
  return s[Math.min(s.length - 1, Math.round((s.length - 1) * p))];
};
const band = (discards) => BANDS.findLastIndex((b) => discards >= b);
// A small seeded generator for the resampled hands (mulberry32).
const rng = (s) => () => {
  s = (s + 0x6d2b79f5) | 0;
  let t = Math.imul(s ^ (s >>> 15), 1 | s);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

// -- the positions ------------------------------------------------------------------
const byBand = BANDS.map(() => []);
for (const line of readFileSync(a.positions, "utf8").split("\n")) {
  if (!line.trim()) continue;
  try {
    const d = JSON.parse(pkg.review_decision(line, seed));
    byBand[band(d.discards)].push({ line, ...d, band: band(d.discards) });
  } catch {
    // a win is legal there: the review leaves it out
  }
}
const chosen = byBand.map((ps) =>
  Array.from({ length: Math.min(perBand, ps.length) }, (_, i) => ps[Math.floor((i * ps.length) / perBand)]),
);
const positions = chosen.flat();
console.error(`${positions.length} positions: ${chosen.map((c) => c.length).join(" / ")} by band`);

const result = { label, review, second, late, phone_factor: PHONE, positions: positions.map((p) => p.id), units: null, runs: [] };

// -- 1. unit costs on one thread ----------------------------------------------------
if (a.units !== "0") {
  pkg.review_init(net, belief);
  pkg.review_value_reads(positions[0].line, 5); // warm-up
  pkg.review_fast_choices(positions[0].line, 4);
  const value = [];
  const fast = [];
  for (const p of positions) {
    let t = performance.now();
    pkg.review_value_reads(p.line, 10);
    value.push((performance.now() - t) / 10);
    t = performance.now();
    const n = pkg.review_fast_choices(p.line, 20);
    fast.push(((performance.now() - t) * 1000) / n);
  }
  result.units = {
    value_read_ms: { median: q(value, 0.5), p90: q(value, 0.9) },
    fast_choice_us: { median: q(fast, 0.5), p90: q(fast, 0.9) },
  };
  if (hand) {
    // The hand model's draws alone, per layout, on the late positions.
    pkg.review_init_hand(hand);
    const lateOnes = positions.filter(isLate);
    pkg.review_late_draws(lateOnes[0].line, seed, 2); // warm-up
    const draw = [];
    for (const p of lateOnes) {
      const t = performance.now();
      pkg.review_late_draws(p.line, seed, 16);
      draw.push((performance.now() - t) / 16);
    }
    result.units.late_draw_ms = { median: q(draw, 0.5), p90: q(draw, 0.9), layouts: late.layouts };
    console.error(
      `units (${label}): the hand model's draw ${q(draw, 0.5).toFixed(2)} ms a layout (9 in 10 under ` +
        `${q(draw, 0.9).toFixed(2)}), ${((q(draw, 0.5) * late.layouts) / 1000).toFixed(2)} s for a late decision's ${late.layouts}`,
    );
  }
  console.error(
    `units (${label}): value read ${q(value, 0.5).toFixed(2)} ms (9 in 10 under ${q(value, 0.9).toFixed(2)}), ` +
      `fast-bot choice ${q(fast, 0.5).toFixed(2)} us (${q(fast, 0.9).toFixed(2)})`,
  );
}

// -- 2 and 3. decisions and hands on T threads ---------------------------------------
const readings = pkg.review_readings(review);
for (const threads of threadsList) {
  const pool = new ReviewPool({ pkgDir, net, belief, threads, review, seed, readings, second, hand });
  await pool.ready();
  await pool.add(positions[0].line); // warm-up, not counted
  const decisions = [];
  for (const p of positions) {
    const r = await pool.add(p.line, { late: isLate(p) });
    decisions.push({
      id: p.id,
      band: p.band,
      wall_s: r.wallMs / 1000,
      first_s: (r.firstMs ?? r.wallMs) / 1000,
      second_thread_s: (r.partMs.second ?? 0) / 1000,
      d4_thread_s: (r.partMs.d4 ?? 0) / 1000,
      full_thread_s: (r.partMs.full ?? 0) / 1000,
      late: isLate(p),
      middle: isMiddle(p),
      late_thread_s: (r.partMs.late ?? 0) / 1000,
      merge_s: r.mergeMs / 1000,
      best: r.review.best,
      moves: r.review.moves.length,
    });
  }
  // A whole hand by resampling the decision times: 23 decisions in the hand's band split.
  const next = rng(53 + threads);
  const sums = [];
  for (let h = 0; h < 2000; h++) {
    let s = 0;
    HAND_SPLIT.forEach((n, b) => {
      const pool_b = decisions.filter((d) => d.band === b);
      for (let i = 0; i < n; i++) s += pool_b[Math.floor(next() * pool_b.length)].wall_s;
    });
    sums.push(s);
  }
  // Paced hands through the queue.
  const gapMs = ((HAND_PHONE_S / HAND_DECISIONS) * 1000) / PHONE;
  const paced = [];
  for (let h = 0; h < hands; h++) {
    const pick = [];
    HAND_SPLIT.forEach((n, b) => {
      const ps = chosen[b];
      for (let i = 0; i < n; i++) pick.push(ps[Math.floor(next() * ps.length)]);
    });
    const t0 = performance.now();
    const done = [];
    for (let k = 0; k < pick.length; k++) {
      const wait = t0 + k * gapMs - performance.now();
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
      done.push(pool.add(pick[k].line, { late: isLate(pick[k]) }));
    }
    const endWait = t0 + pick.length * gapMs - performance.now();
    if (endWait > 0) await new Promise((r) => setTimeout(r, endWait));
    const handEnd = performance.now();
    const { left } = pool.endHand();
    const all = await Promise.all(done);
    const last = Math.max(...all.map((r) => r.doneAt));
    paced.push({ left, after_end_s: Math.max(0, last - handEnd) / 1000, hand_s: (handEnd - t0) / 1000 });
  }
  await pool.close();
  const walls = decisions.map((d) => d.wall_s);
  const run = {
    threads,
    decision_s: { median: q(walls, 0.5), p90: q(walls, 0.9) },
    first_s: { median: q(decisions.map((d) => d.first_s), 0.5), p90: q(decisions.map((d) => d.first_s), 0.9) },
    second_thread_s: { median: q(decisions.map((d) => d.second_thread_s), 0.5), p90: q(decisions.map((d) => d.second_thread_s), 0.9) },
    d4_thread_s: { median: q(decisions.map((d) => d.d4_thread_s), 0.5) },
    full_thread_s: { median: q(decisions.map((d) => d.full_thread_s), 0.5) },
    late_thread_s: late
      ? {
          median: q(decisions.filter((d) => d.late && !d.middle).map((d) => d.late_thread_s), 0.5),
          p90: q(decisions.filter((d) => d.late && !d.middle).map((d) => d.late_thread_s), 0.9),
        }
      : null,
    middle_thread_s: late?.middle
      ? {
          median: q(decisions.filter((d) => d.middle).map((d) => d.late_thread_s), 0.5),
          p90: q(decisions.filter((d) => d.middle).map((d) => d.late_thread_s), 0.9),
        }
      : null,
    hand_s: { median: q(sums, 0.5), p90: q(sums, 0.9) },
    by_band: BANDS.map((_, b) => q(decisions.filter((d) => d.band === b).map((d) => d.wall_s), 0.5)),
    paced,
    decisions,
  };
  result.runs.push(run);
  const ph = (x) => `${x.toFixed(2)} s (phone ${(x * PHONE).toFixed(1)} s)`;
  console.error(
    `${label} ${review}${second ? " +second" : ""}${late ? " +late" : ""} T=${threads}: decision ${ph(run.decision_s.median)}, 9 in 10 ${ph(run.decision_s.p90)}; ` +
      `hand ${ph(run.hand_s.median)}, 9 in 10 ${ph(run.hand_s.p90)}; ` +
      (second ? `second pass ${run.second_thread_s.median.toFixed(2)} thread-s (phone ${(run.second_thread_s.median * PHONE).toFixed(1)}); ` : "") +
      (late
        ? `late reading ${run.late_thread_s.median.toFixed(2)} thread-s a decision (9 in 10 ${run.late_thread_s.p90.toFixed(2)}; ` +
          `phone ${(run.late_thread_s.median * PHONE).toFixed(1)}), of which draws ` +
          `${((result.units?.late_draw_ms.median ?? 0) * late.layouts / 1000).toFixed(2)}; `
        : "") +
      (run.middle_thread_s
        ? `middle reading ${run.middle_thread_s.median.toFixed(2)} thread-s a decision (9 in 10 ` +
          `${run.middle_thread_s.p90.toFixed(2)}; phone ${(run.middle_thread_s.median * PHONE).toFixed(1)}); `
        : "") +
      `paced: left at the end ${paced.map((p) => p.left).join(",")}, ready ${paced.map((p) => p.after_end_s.toFixed(1)).join(",")} s after`,
  );
  writeFileSync(a.out, JSON.stringify(result, null, 1));
}
