// Plan 2026-11-16 Task 46: the network expert, hint and grade in Node WebAssembly.
//   wasm-pack build crates/app-api --target nodejs --release --out-dir <dir>
//   node crates/app-api/examples/expert_time.mjs <dir> <net.mjnn> <belief.mjnn> [positions] [analysed]
// Plays `hard` bots through seeded hands; at every decision with a choice (up to `positions`,
// default 300) times `bot_action` at `expert` (budget 0: every sample), and at every fourth
// one of those (up to `analysed`, default 75) times `hint` and `grade` (the steady search),
// wall-clock and the process's CPU time (`cpu_ms`: steadier than wall-clock beside other jobs).
// Also counts each seat's decisions with a choice per hand, for the per-hand time.
// Prints one JSON line.
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
const require = createRequire(import.meta.url);
const pkg = require(resolve(process.argv[2]));
const api = new pkg.MahjongApi();
const j = (s) => JSON.parse(s);
const must = (r) => {
  if (r.error) throw new Error(JSON.stringify(r));
  return r;
};
must(j(api.set_net(readFileSync(process.argv[3]))));
must(j(api.set_belief(readFileSync(process.argv[4]))));
const positions = Number(process.argv[5] ?? 300);
const analysed = Number(process.argv[6] ?? 75);
const expert = [], hint = [], grade = [], perHand = [], expertCpu = [], hintCpu = [], gradeCpu = [];
const cpuMs = (c) => { const d = process.cpuUsage(c); return (d.user + d.system) / 1000; };
const strip = (a) => {
  const { api: _a, budget_used_ms: _b, ...rest } = a;
  return rest;
};
for (let seed = 0; expert.length < positions; seed++) {
  const id = must(j(api.new_game(JSON.stringify({ seed, seats: 4, human_seats: [] })))).game_id;
  const choices = [0, 0, 0, 0];
  for (;;) {
    const l = j(api.legal_actions(id));
    if (l.seat === null || l.seat === undefined) break;
    if (l.actions.length > 1) {
      choices[l.seat] += 1;
      if (expert.length < positions) {
        let t = performance.now(); let c = process.cpuUsage();
        must(j(api.bot_action(id, "expert", 0)));
        expert.push(performance.now() - t); expertCpu.push(cpuMs(c));
        if (expert.length % 4 === 0 && hint.length < analysed) {
          t = performance.now(); c = process.cpuUsage();
          const h = must(j(api.hint(id, l.seat, 0)));
          hint.push(performance.now() - t); hintCpu.push(cpuMs(c));
          const pos = api.snapshot(id);
          t = performance.now(); c = process.cpuUsage();
          must(j(api.grade(pos, JSON.stringify(h.moves[0].action), 0)));
          grade.push(performance.now() - t); gradeCpu.push(cpuMs(c));
        }
      }
    }
    const a = must(j(api.bot_action(id, "hard", 0)));
    must(j(api.apply(id, JSON.stringify(strip(a)))));
  }
  perHand.push(...choices);
  api.drop_game(id);
}
const q = (xs, p) => {
  const s = [...xs].sort((a, b) => a - b);
  return Math.round(s[Math.round((s.length - 1) * p)]);
};
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
console.log(
  JSON.stringify({
    expert_ms: { n: expert.length, median: q(expert, 0.5), p95: q(expert, 0.95), max: q(expert, 1) },
    hint_ms: { n: hint.length, median: q(hint, 0.5), p95: q(hint, 0.95), mean: Math.round(mean(hint)) },
    grade_ms: { n: grade.length, median: q(grade, 0.5), p95: q(grade, 0.95), mean: Math.round(mean(grade)) },
    cpu_ms: { expert: q(expertCpu, 0.5), hint: q(hintCpu, 0.5), hint_p95: q(hintCpu, 0.95), grade: q(gradeCpu, 0.5), grade_p95: q(gradeCpu, 0.95) },
    decisions_with_a_choice_per_seat_hand: { hands: perHand.length / 4, mean: +mean(perHand).toFixed(1) },
  }),
);
