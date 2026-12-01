// Node twin of net_hint_time.rs: `hint_net` time on 1,000 decisions, WebAssembly build.
//   wasm-pack build crates/app-api --target nodejs --release --out-dir <dir>
//   node crates/app-api/examples/net_hint_time.mjs <dir> runs/luckless48/final.mjnn
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
const require = createRequire(import.meta.url);
const pkg = require(resolve(process.argv[2]));
const Api = pkg.MahjongApi;
const api = new Api();
const j = (s) => JSON.parse(s);
const r = j(api.set_net(readFileSync(process.argv[3])));
if (r.error) throw new Error(JSON.stringify(r));
const times = [];
for (let seed = 0; times.length < 1000; seed++) {
  const id = j(api.new_game(JSON.stringify({ seed, seats: 4, human_seats: [0, 1, 2, 3] }))).game_id;
  for (;;) {
    const l = j(api.legal_actions(id));
    if (l.seat === null || l.seat === undefined) break;
    const t = performance.now();
    const h = j(api.hint_net(id, l.seat));
    const dt = (performance.now() - t) * 1000;
    if (l.actions.length > 1 && times.length < 1000) times.push(dt);
    const a = j(api.apply(id, JSON.stringify(h.moves[0].action)));
    if (a.error) throw new Error(JSON.stringify(a));
  }
  api.drop_game(id);
}
times.sort((a, b) => a - b);
const q = (p) => times[Math.round((times.length - 1) * p)];
console.log(`hint_net Node/WebAssembly median ${q(0.5).toFixed(0)} us, p95 ${q(0.95).toFixed(0)} us (${times.length} decisions)`);
