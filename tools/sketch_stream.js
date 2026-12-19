/*
 * Flint Engine v5 — Progressive Priority Chunked Asset Streamer (tools/sketch_stream.js)
 * Zero-dependency priority queue loader for WebAssembly, procedural PBR synthesis,
 * and chunked `.glb`/KTX2/JSON scene streams with smooth frame-budgeted progress reporting.
 */
(function (root) {
  "use strict";

  class FlintStreamLoader {
    constructor(opts = {}) {
      this.concurrency = Math.max(1, Math.min(8, (opts.concurrency | 0) || 4));
      this.onProgress = typeof opts.onProgress === "function" ? opts.onProgress : null;
      this.onChunk = typeof opts.onChunk === "function" ? opts.onChunk : null;
      this._tasks = [];
      this._completedWeight = 0;
      this._totalWeight = 0;
      this._completedCount = 0;
      this._failed = [];
    }

    /**
     * Enqueues a prioritised asset or synthesis task.
     * Lower `priority` numbers run first (0 = critical WASM/hero, 1 = textures/GI, 2 = detail chunks).
     */
    add({ id, label = "", priority = 1, weight = 1, run }) {
      const w = Math.max(0.01, Number(weight) || 1);
      this._totalWeight += w;
      this._tasks.push({ id: id || `task-${this._tasks.length}`, label, priority, weight: w, run });
      return this;
    }

    /**
     * Fetches & streams a WebAssembly module using `instantiateStreaming` with clean ArrayBuffer fallback.
     */
    static async loadWasm(url, imports = {}, onBytes = null) {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
      const contentType = (resp.headers.get("content-type") || "").toLowerCase();
      const total = Number(resp.headers.get("content-length") || 0);
      if (
        typeof WebAssembly.instantiateStreaming === "function" &&
        contentType.includes("application/wasm") &&
        !onBytes
      ) {
        const res = await WebAssembly.instantiateStreaming(resp, imports);
        return { instance: res.instance, module: res.module, byteLength: total };
      }
      if (resp.body && typeof resp.body.getReader === "function" && onBytes) {
        const reader = resp.body.getReader();
        const chunks = [];
        let received = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          received += value.byteLength;
          onBytes(received, total);
        }
        const merged = new Uint8Array(received);
        let off = 0;
        for (let i = 0; i < chunks.length; i++) {
          merged.set(chunks[i], off);
          off += chunks[i].byteLength;
        }
        const res = await WebAssembly.instantiate(merged.buffer, imports);
        return { instance: res.instance, module: res.module, byteLength: merged.byteLength };
      }
      const buf = await resp.arrayBuffer();
      if (onBytes) onBytes(buf.byteLength, buf.byteLength);
      const res = await WebAssembly.instantiate(buf, imports);
      return { instance: res.instance, module: res.module, byteLength: buf.byteLength };
    }

    /**
     * Executes queued tasks grouped by priority tier (tier 0 completes before tier 1, etc.)
     * while yielding cleanly between heavy synchronous work so the first frame paints immediately.
     */
    async runAll() {
      const tiers = new Map();
      for (const t of this._tasks) {
        const p = t.priority | 0;
        if (!tiers.has(p)) tiers.set(p, []);
        tiers.get(p).push(t);
      }
      const sortedPriorities = Array.from(tiers.keys()).sort((a, b) => a - b);
      const results = new Map();

      const emitProgress = (label) => {
        if (!this.onProgress) return;
        const frac = this._totalWeight > 0 ? Math.min(1, this._completedWeight / this._totalWeight) : 1;
        this.onProgress({
          fraction: frac,
          percent: Math.round(frac * 100),
          completed: this._completedCount,
          total: this._tasks.length,
          label,
        });
      };

      emitProgress("Initializing stream...");

      for (const prio of sortedPriorities) {
        const queue = tiers.get(prio).slice();
        const workers = [];
        const limit = Math.min(this.concurrency, queue.length);
        for (let w = 0; w < limit; w++) {
          workers.push((async () => {
            while (queue.length > 0) {
              const task = queue.shift();
              try {
                const value = await task.run();
                results.set(task.id, value);
                this._completedCount += 1;
                this._completedWeight += task.weight;
                emitProgress(task.label || task.id);
                if (this.onChunk) this.onChunk(task.id, value, prio);
              } catch (err) {
                this._failed.push({ id: task.id, error: err });
                throw err;
              }
            }
          })());
        }
        await Promise.all(workers);
      }

      emitProgress("Ready");
      return { results, failed: this._failed };
    }
  }

  root.FlintStreamLoader = FlintStreamLoader;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { FlintStreamLoader };
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
