// The review on worker threads, with a queue across the hand (plan 2026-11-16 Task 53).
//
// Each worker thread is its own instance of crates/search-wasm (built with wasm-pack
// --target nodejs) holding its own copy of the networks. A decision is cut into parts:
// for each reading of the review (the 4-discard look-ahead "d4" and the play-outs to the
// end "full"), worker k of T plays the layouts i with i % T == k. Parts wait in one queue,
// oldest decision first; a free worker takes the next part, so one decision spreads over
// every idle thread and the next decision starts as threads free up. When all parts of a
// decision are in, a merge (first in the queue) adds them up: the engine's own answer,
// bit for bit (crates/search-wasm/tests/review_parts.rs).
//
//   const pool = new ReviewPool({ pkgDir, net, belief, threads: 6 });
//   await pool.ready();
//   const done = pool.add(positionLine); // when the human's move is known
//   const { left } = pool.endHand();     // at the hand's end: reviews still running
//   const { review, wallMs, partMs } = await done;
//
// With `second: true` (plan 2026-11-16 Task 58) each decision gets a second pass after its
// review: the network plays the 4-discard round for the human's move and the first choice
// ("second" parts, then a merge of all three readings). Second-pass work waits in its own
// queue and runs only when no first-pass work is waiting; `done` then resolves after the
// second pass, with the first pass's review and time beside it (`first`, `firstMs`).
//
// With `hand` (plan 2026-11-16 Task 59: the late reading's hand model, .mjhm bytes) a
// decision added with `{ late: true }` is read the late way instead: one reading "late"
// (every legal move, the network's round on the hand model's layouts) cut into parts, then
// a "merge_late"; it gets no second pass.
//
// Node's worker_threads stand in for a browser's Web Workers here; the queue is the same.
import { Worker } from "node:worker_threads";

const WORKER = new URL("./review-worker.mjs", import.meta.url);

export class ReviewPool {
  /**
   * @param {object} o
   * @param {string} o.pkgDir   the wasm-pack output folder (--target nodejs)
   * @param {Uint8Array} o.net  the value network (.mjnn bytes)
   * @param {Uint8Array} o.belief the hand reading (.mjnn bytes)
   * @param {number} o.threads  worker threads
   * @param {string} [o.review] the reference: "review" or "review-no-value"
   * @param {bigint} [o.seed]   the base seed (evreview's: position id keyed from it)
   * @param {string[]} o.readings the reference's readings (the module's review_readings)
   * @param {boolean} [o.app]  score the network's top moves and one played move (true), or every legal move
   * @param {boolean} [o.second] run the second pass after each review (Task 58)
   * @param {Uint8Array} [o.hand] the late reading's hand model (Task 59)
   */
  constructor({ pkgDir, net, belief, threads, review = "review", seed = 1n, readings, app = true, second = false, hand = null }) {
    this.app = app;
    this.second = second;
    this.later = []; // second-pass tasks: run only when `queue` is empty
    this.review = review;
    this.seed = seed;
    this.readings = readings;
    this.threads = threads;
    this.queue = []; // tasks: {kind, decision, reading?, part?}
    this.idle = [];
    this.open = new Set(); // decisions not yet merged
    this.workers = [];
    this.starting = [];
    for (let i = 0; i < threads; i++) {
      const w = new Worker(WORKER, { workerData: { pkgDir, net, belief, hand } });
      this.workers.push(w);
      this.starting.push(
        new Promise((resolve, reject) => {
          w.once("message", (m) => (m.ok ? resolve() : reject(new Error(m.error))));
          w.once("error", reject);
        }),
      );
    }
  }

  async ready() {
    await Promise.all(this.starting);
    for (const w of this.workers) {
      w.on("message", (m) => this.#finished(w, m));
      this.idle.push(w);
    }
  }

  /** Queues the review of one decision (a benchmark position line); resolves when done.
   * `late`: read it the late way (needs `hand`). */
  add(position, { late = false } = {}) {
    return new Promise((resolve, reject) => {
      const readings = late ? ["late"] : this.readings;
      const d = {
        position,
        late,
        resolve,
        reject,
        added: performance.now(),
        started: null,
        rows: Object.fromEntries([...this.readings, "second", "late"].map((r) => [r, []])),
        partMs: Object.fromEntries([...this.readings, "second", "late"].map((r) => [r, 0])),
        left: readings.length * this.threads,
      };
      this.open.add(d);
      for (const reading of readings) {
        for (let part = 0; part < this.threads; part++) {
          this.queue.push({ kind: "part", d, reading, part });
        }
      }
      this.#dispatch();
    });
  }

  /** The hand is over: reviews still queued or running keep going; says how many. */
  endHand() {
    return { left: this.open.size };
  }

  async close() {
    await Promise.all(this.workers.map((w) => w.terminate()));
  }

  #dispatch() {
    while (this.idle.length && (this.queue.length || this.later.length)) {
      const w = this.idle.pop();
      const t = this.queue.length ? this.queue.shift() : this.later.shift();
      w.task = t;
      const d = t.d;
      d.started ??= performance.now();
      const base = { position: d.position, seed: this.seed, review: this.review, app: this.app };
      if (t.kind === "part") {
        w.postMessage({ ...base, kind: "part", reading: t.reading, part: t.part, parts: this.threads });
      } else {
        const rows = (r) => concat(d.rows[r] ?? []);
        const second = t.kind === "merge2" ? { second: rows("second") } : {};
        const late = t.kind === "merge_late" ? { late: rows("late") } : {};
        w.postMessage({ ...base, kind: t.kind, d4: rows("d4"), full: rows("full"), ...second, ...late });
      }
    }
  }

  #finished(w, m) {
    const t = w.task;
    w.task = null;
    this.idle.push(w);
    const d = t.d;
    if (!m.ok) {
      this.open.delete(d);
      d.reject(new Error(m.error));
    } else if (t.kind === "part") {
      d.rows[t.reading].push(m.out);
      d.partMs[t.reading] += m.ms;
      if (--d.left === 0) {
        if (t.reading === "second") this.later.unshift({ kind: "merge2", d });
        else this.queue.unshift({ kind: d.late ? "merge_late" : "merge", d });
      }
    } else if (t.kind === "merge" && this.second) {
      d.first = JSON.parse(m.out);
      d.firstMs = performance.now() - d.started;
      d.mergeMs = m.ms;
      d.left = this.threads;
      for (let part = 0; part < this.threads; part++) {
        this.later.push({ kind: "part", d, reading: "second", part });
      }
    } else {
      this.open.delete(d);
      const now = performance.now();
      d.resolve({
        review: JSON.parse(m.out),
        wallMs: now - d.started,
        waitMs: d.started - d.added,
        doneAt: now,
        partMs: d.partMs,
        mergeMs: m.ms + (d.mergeMs ?? 0),
        first: d.first ?? null,
        firstMs: d.firstMs ?? null,
      });
    }
    this.#dispatch();
  }
}

function concat(arrays) {
  const out = new Float64Array(arrays.reduce((n, a) => n + a.length, 0));
  let at = 0;
  for (const a of arrays) {
    out.set(a, at);
    at += a.length;
  }
  return out;
}
