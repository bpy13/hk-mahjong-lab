// One worker thread of review-pool.mjs: its own instance of crates/search-wasm.
// Messages: {kind: "part", position, seed, review, app, reading, part, parts} -> rows;
// {kind: "merge", position, seed, review, app, d4, full} -> the review as JSON;
// {kind: "merge2", ..., second} -> the review with its second pass (Task 58) as JSON;
// {kind: "merge_late", ..., late} -> the late reading's review (Task 59) as JSON.
// workerData.hand (optional): the late reading's hand model (.mjhm bytes).
// Replies {ok, out, ms} (ms: the call's time on this thread) or {ok: false, error}.
import { parentPort, workerData } from "node:worker_threads";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const require = createRequire(import.meta.url);
try {
  const pkg = require(resolve(workerData.pkgDir));
  pkg.review_init(workerData.net, workerData.belief);
  if (workerData.hand) pkg.review_init_hand(workerData.hand);
  parentPort.postMessage({ ok: true });
  parentPort.on("message", (m) => {
    const t0 = performance.now();
    try {
      const out =
        m.kind === "part"
          ? pkg.review_part(m.position, m.seed, m.review, m.reading, m.part, m.parts, m.app)
          : m.kind === "merge2"
            ? pkg.review_merge_second(m.position, m.seed, m.review, m.d4, m.full, m.second, m.app)
            : m.kind === "merge_late"
              ? pkg.review_merge_late(m.position, m.seed, m.review, m.late, m.app)
              : pkg.review_merge(m.position, m.seed, m.review, m.d4, m.full, m.app);
      const ms = performance.now() - t0;
      parentPort.postMessage({ ok: true, out, ms }, out instanceof Float64Array ? [out.buffer] : []);
    } catch (e) {
      parentPort.postMessage({ ok: false, error: String(e?.message ?? e) });
    }
  });
} catch (e) {
  parentPort.postMessage({ ok: false, error: String(e?.message ?? e) });
}
