// Flint Fflate — 100% Pure-Mojo 1.3 WASM DEFLATE / ZLIB / GZIP / PKZIP Studio (Zero External JS)

const FMT_META = [
  { id: 0, label: "Raw DEFLATE (RFC 1951)", ext: "deflate", mime: "application/octet-stream" },
  { id: 1, label: "ZLIB (RFC 1950)", ext: "zlib", mime: "application/zlib" },
  { id: 2, label: "GZIP (RFC 1952)", ext: "gz", mime: "application/gzip" },
];

function makePayload(presetId) {
  const enc = new TextEncoder();
  if (presetId === 0) {
    // 48 KiB GLTF 3D Scene JSON
    const chunks = ['{"asset":{"version":"2.0","generator":"Flint Engine v5"},"scene":0,"nodes":['];
    for (let i = 0; i < 420; i++) {
      chunks.push(`${i ? "," : ""}{"name":"meshlet_${String(i).padStart(3, "0")}","mesh":${i % 16},"translation":[${(Math.sin(i) * 4).toFixed(3)},${(i * 0.125).toFixed(3)},${(Math.cos(i) * 4).toFixed(3)}],"extras":{"acmr":0.761,"cone_culled":${i % 3 === 0}}}`);
    }
    chunks.push("]}");
    return { name: "flint_scene.gltf.json", bytes: enc.encode(chunks.join("")) };
  }
  if (presetId === 1) {
    // 38 KiB Mojo GPU Source Code
    const block = `def _kernel_pass(buf: Pointer[Float32, MutAnyOrigin], n: Int32, scale: Float32):\n    var i = Int(global_idx.x)\n    if i >= Int(n): return\n    var v = buf.unsafe_offset(i).unsafe_load()\n    buf.unsafe_offset(i).unsafe_store(v * scale + Float32(0.001))\n\n`;
    const parts = ['"""Flint Engine v5 MAX 26.8 GPU Compute Module."""\n\n'];
    for (let i = 0; i < 140; i++) parts.push(`# Pass ${i}\n` + block.replace("_kernel_pass", `_kernel_pass_${i % 12}`));
    return { name: "compute_kernels.mojo", bytes: enc.encode(parts.join("")) };
  }
  if (presetId === 2) {
    // 40 KiB SVG Architectural Blueprint
    const parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000">\n'];
    for (let i = 0; i < 460; i++) {
      const x = (i % 20) * 48 + 20, y = Math.floor(i / 20) * 42 + 20;
      parts.push(`  <rect x="${x}" y="${y}" width="36" height="28" rx="4" fill="#0ea5e9" stroke="#38bdf8" stroke-width="1.5" opacity="0.85"/>\n`);
    }
    parts.push("</svg>\n");
    return { name: "floorplan_blueprint.svg", bytes: enc.encode(parts.join("")) };
  }
  if (presetId === 3) {
    // 52 KiB Structured Telemetry Log
    const parts = [];
    for (let i = 0; i < 480; i++) {
      parts.push(`2026-12-22T09:${String(Math.floor(i / 60)).padStart(2, "0")}:${String(i % 60).padStart(2, "0")}Z [INFO] [Flint.GPU] frame=${1000 + i} ms=0.412 vis_meshlets=192 culled=64 acmr=0.761 deviation=0.000000 status=OK\n`);
    }
    return { name: "gpu_telemetry.log", bytes: enc.encode(parts.join("")) };
  }
  // 32 KiB High-Entropy Pseudo-Random Binary (tests near-8 bits/byte Shannon limit)
  const out = new Uint8Array(32768);
  let s = 0x13579BDF;
  for (let i = 0; i < out.length; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = (s >>> 24) & 0xFF;
  }
  return { name: "noise_entropy.bin", bytes: out };
}

class FlintFflateApp {
  constructor() {
    this.wasm = null;
    this.ptr = 0;
    this.presetId = 0;
    this.fmt = 2; // GZIP default
    this.level = 6;
    this.activeName = "";
    this.activeBytes = new Uint8Array(0);
    this.lastCompBytes = new Uint8Array(0);
    this.zipItems = []; // [{name, bytes, compLen, crc32}]
    this.lastMs = 0;
  }

  async init() {
    await this._loadWasm();
    this._bindControls();

    // Seed multi-file PKZIP workbench with 3 realistic presets
    for (const pid of [0, 1, 2]) {
      const p = makePayload(pid);
      this.zipItems.push({ name: p.name, bytes: p.bytes, compLen: 0, crc32: 0 });
    }
    this._rebuildZipTable();

    this._loadPreset(0);
    this._setStatus("Pure-Mojo 1.3 WASM Fflate ready — drop any local file (.json, .glb, .gz, .zip) to compress or inspect!");
  }

  async _loadWasm() {
    const resp = await fetch("./flint_fflate.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_fflate.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const env = {
      fmaf: (a, b, c) => a * b + c,
      log2f: Math.log2,
      fmaxf: Math.max,
      fminf: Math.min,
    };
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const heapBase = this.wasm.__heap_base ? Number(this.wasm.__heap_base.value ?? this.wasm.__heap_base) : 65536;
    const stateSize = this.wasm.ff_state_size();
    const ptr = (heapBase + 15) & ~15;
    const needed = ptr + stateSize + 65536;
    const cur = this.wasm.memory.buffer.byteLength;
    if (needed > cur) this.wasm.memory.grow(Math.ceil((needed - cur) / 65536));
    this.ptr = ptr;
  }

  _loadPreset(id) {
    this.presetId = id;
    document.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("active", Number(b.dataset.preset) === id));
    const p = makePayload(id);
    this.activeName = p.name;
    this.activeBytes = p.bytes;
    this._runCompression();
  }

  _runCompression() {
    const w = this.wasm;
    const n = Math.min(262144, this.activeBytes.length);
    const inBuf = new Uint8Array(w.memory.buffer, w.ff_in_ptr(this.ptr), n);
    inBuf.set(this.activeBytes.subarray(0, n));

    const t0 = performance.now();
    const outLen = w.ff_run_compress(this.ptr, n, this.fmt, this.level);
    this.lastMs = Math.max(0.05, performance.now() - t0);

    this.lastCompBytes = new Uint8Array(w.memory.buffer, w.ff_out_ptr(this.ptr), outLen).slice();

    const crc = w.ff_get_crc32(this.ptr) >>> 0;
    const adl = w.ff_get_adler32(this.ptr) >>> 0;
    const ent = w.ff_get_entropy(this.ptr);
    const lzMatches = w.ff_get_lz_matches(this.ptr);
    const lzMatched = w.ff_get_lz_matched_bytes(this.ptr);
    const lzLit = w.ff_get_lz_literals(this.ptr);
    const diffs = w.ff_get_roundtrip_diffs(this.ptr);

    const ratio = outLen > 0 ? n / outLen : 1.0;
    const savedPct = n > 0 ? (1.0 - outLen / n) * 100.0 : 0.0;
    const bpb = n > 0 ? (outLen * 8.0) / n : 0.0;
    const avgLen = lzMatches > 0 ? lzMatched / lzMatches : 0.0;
    const mbps = (n / (1024 * 1024)) / (this.lastMs / 1000.0);

    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set("m-file", this.activeName);
    set("m-raw", `${(n / 1024).toFixed(1)} KiB (${n.toLocaleString()} B)`);
    set("m-comp", `${(outLen / 1024).toFixed(2)} KiB (${outLen.toLocaleString()} B)`);
    set("m-ratio", `${ratio.toFixed(2)}× (${savedPct >= 0 ? "-" : "+"}${Math.abs(savedPct).toFixed(1)}%)`);
    set("m-ent", `${ent.toFixed(2)} b/B → ${bpb.toFixed(2)} b/B achieved`);
    set("m-crc", `0x${crc.toString(16).toUpperCase().padStart(8, "0")}`);
    set("m-adler", `0x${adl.toString(16).toUpperCase().padStart(8, "0")}`);
    set("m-lz", `${lzMatches.toLocaleString()} matches (avg ${avgLen.toFixed(1)} B · ${lzLit.toLocaleString()} lit)`);
    set("m-speed", `${this.lastMs.toFixed(2)} ms (${mbps.toFixed(1)} MB/s enc+dec)`);

    const rt = document.getElementById("m-rt");
    if (rt) {
      rt.textContent = diffs === 0 ? "BIT-EXACT (0 diff bytes)" : `${diffs} diff bytes!`;
      rt.style.color = diffs === 0 ? "var(--emerald)" : "var(--rose)";
    }

    const bar = document.getElementById("ratio-bar");
    if (bar) bar.style.width = `${Math.max(4, Math.min(100, (outLen / Math.max(1, n)) * 100))}%`;

    this._drawMatchMap();
    this._drawHistogram(ent, bpb);
  }

  _drawMatchMap() {
    const cv = document.getElementById("cv-matchmap");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.floor(W * dpr) || cv.height !== Math.floor(H * dpr)) {
      cv.width = Math.floor(W * dpr); cv.height = Math.floor(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#08101d";
    ctx.fillRect(0, 0, W, H);

    const mm = new Float32Array(this.wasm.memory.buffer, this.wasm.ff_match_map_ptr(this.ptr), 256);
    const padX = 12, padY = 22, usableW = W - padX * 2, usableH = H - padY - 16;
    const bw = usableW / 256;

    for (let i = 0; i < 256; i++) {
      const m = mm[i]; // 0 = literals, 1 = LZ77 matches
      const x = padX + i * bw;
      const mh = m * usableH;
      const lh = (1 - m) * usableH;
      // Literal portion (top, sky blue)
      if (lh > 0.5) {
        ctx.fillStyle = "rgba(56, 189, 248, 0.55)";
        ctx.fillRect(x, padY, Math.max(1, bw - 0.3), lh);
      }
      // LZ77 Match portion (bottom, emerald -> gold!)
      if (mh > 0.5) {
        ctx.fillStyle = m > 0.85 ? "#34d399" : m > 0.5 ? "#10b981" : "#fbbf24";
        ctx.fillRect(x, padY + lh, Math.max(1, bw - 0.3), mh);
      }
    }

    ctx.fillStyle = "#9fb4d1";
    ctx.font = "600 10.5px Inter, sans-serif";
    ctx.fillText("LZ77 BACK-REFERENCE MATCH DENSITY ACROSS STREAM (EMERALD = MATCHED · BLUE = LITERAL)", padX, 14);
  }

  _drawHistogram(ent, bpb) {
    const cv = document.getElementById("cv-hist");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== Math.floor(W * dpr) || cv.height !== Math.floor(H * dpr)) {
      cv.width = Math.floor(W * dpr); cv.height = Math.floor(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#08101d";
    ctx.fillRect(0, 0, W, H);

    const hist = new Int32Array(this.wasm.memory.buffer, this.wasm.ff_hist_ptr(this.ptr), 256);
    let mx = 1;
    for (let i = 0; i < 256; i++) if (hist[i] > mx) mx = hist[i];

    const padX = 12, padY = 24, usableW = W - padX * 2, usableH = H - padY - 18;
    const bw = usableW / 256;
    for (let i = 0; i < 256; i++) {
      if (hist[i] === 0) continue;
      const h = (hist[i] / mx) * usableH;
      const isAscii = i >= 32 && i <= 126;
      ctx.fillStyle = isAscii ? "#38bdf8" : "#fbbf24";
      ctx.fillRect(padX + i * bw, padY + usableH - h, Math.max(1.2, bw), h);
    }

    ctx.fillStyle = "#9fb4d1";
    ctx.font = "600 10.5px Inter, sans-serif";
    ctx.fillText(`256-BIN BYTE HISTOGRAM · SHANNON ENTROPY ${ent.toFixed(2)} bits/B · ACHIEVED ${bpb.toFixed(2)} bits/B`, padX, 15);
    ctx.fillStyle = "#6c82a3";
    ctx.font = "10px ui-monospace, monospace";
    ctx.fillText("0x00", padX, H - 5);
    ctx.fillText("0x20 (ASCII)", padX + usableW * (32 / 256), H - 5);
    ctx.fillText("0x7F", padX + usableW * (127 / 256), H - 5);
    ctx.fillText("0xFF", W - padX - 24, H - 5);
  }

  _rebuildZipTable() {
    const w = this.wasm;
    w.ff_zip_reset(this.ptr);
    const enc = new TextEncoder();
    let totalRaw = 0, totalComp = 0;

    for (const item of this.zipItems) {
      const n = Math.min(262144, item.bytes.length);
      const inB = new Uint8Array(w.memory.buffer, w.ff_in_ptr(this.ptr), n);
      inB.set(item.bytes.subarray(0, n));
      const nb = enc.encode(item.name);
      const nl = Math.min(255, nb.length);
      const nBuf = new Uint8Array(w.memory.buffer, w.ff_name_ptr(this.ptr), nl);
      nBuf.set(nb.subarray(0, nl));
      const cl = w.ff_zip_add_inbuf(this.ptr, n, nl, this.level);
      item.compLen = cl >= 0 ? cl : n;
      item.crc32 = w.ff_get_crc32(this.ptr) >>> 0;
      totalRaw += n;
      totalComp += item.compLen;
    }

    const zipTotal = w.ff_zip_finish(this.ptr);
    const tbody = document.getElementById("zip-tbody");
    if (tbody) {
      tbody.innerHTML = this.zipItems.map((it, idx) => {
        const pct = it.bytes.length > 0 ? (1 - it.compLen / it.bytes.length) * 100 : 0;
        return `<tr>
          <td><strong>${it.name}</strong></td>
          <td class="mono">${(it.bytes.length / 1024).toFixed(1)} KiB</td>
          <td class="mono" style="color:var(--accent)">${(it.compLen / 1024).toFixed(2)} KiB</td>
          <td style="color:var(--emerald);font-weight:600">${pct >= 0 ? "-" : "+"}${Math.abs(pct).toFixed(1)}%</td>
          <td class="mono">0x${it.crc32.toString(16).toUpperCase().padStart(8, "0")}</td>
          <td><button class="mini-btn" data-rm-zip="${idx}">✕</button></td>
        </tr>`;
      }).join("");
      tbody.querySelectorAll("[data-rm-zip]").forEach((btn) => {
        btn.addEventListener("click", () => {
          this.zipItems.splice(Number(btn.dataset.rmZip), 1);
          this._rebuildZipTable();
        });
      });
    }

    const zLbl = document.getElementById("zip-summary");
    if (zLbl) {
      const r = zipTotal > 0 ? totalRaw / zipTotal : 1;
      zLbl.textContent = `${this.zipItems.length} files · Raw ${(totalRaw / 1024).toFixed(1)} KiB → PKZIP ${(zipTotal / 1024).toFixed(2)} KiB (${r.toFixed(2)}×)`;
    }
    this._zipTotalBytes = zipTotal;
  }

  _bindControls() {
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => this._loadPreset(Number(btn.dataset.preset)));
    });

    document.querySelectorAll("[data-fmt]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.fmt = Number(btn.dataset.fmt);
        document.querySelectorAll("[data-fmt]").forEach((b) => b.classList.toggle("active", Number(b.dataset.fmt) === this.fmt));
        this._runCompression();
      });
    });

    const slLvl = document.getElementById("sl-level");
    slLvl?.addEventListener("input", () => {
      this.level = Number(slLvl.value);
      const lbl = this.level === 0 ? "0 (Store)" : this.level <= 2 ? `${this.level} (Fast)` : this.level <= 6 ? `${this.level} (Balanced)` : `${this.level} (Best)`;
      document.getElementById("lbl-level").textContent = lbl;
      this._runCompression();
      this._rebuildZipTable();
    });

    document.getElementById("btn-dl-comp")?.addEventListener("click", () => {
      const m = FMT_META[this.fmt];
      this._download(new Blob([this.lastCompBytes], { type: m.mime }), `${this.activeName}.${m.ext}`);
      this._setStatus(`Downloaded ${this.activeName}.${m.ext} (${(this.lastCompBytes.length / 1024).toFixed(2)} KiB) built in Pure-Mojo WASM.`);
    });

    document.getElementById("btn-add-zip")?.addEventListener("click", () => {
      this.zipItems.push({ name: this.activeName, bytes: this.activeBytes.slice(), compLen: 0, crc32: 0 });
      this._rebuildZipTable();
      this._setStatus(`Added "${this.activeName}" to PKZIP archive (${this.zipItems.length} entries).`);
    });

    document.getElementById("btn-dl-zip")?.addEventListener("click", () => {
      this._rebuildZipTable();
      if (this._zipTotalBytes <= 0) return;
      const zBytes = new Uint8Array(this.wasm.memory.buffer, this.wasm.ff_zip_ptr(this.ptr), this._zipTotalBytes).slice();
      this._download(new Blob([zBytes], { type: "application/zip" }), "flint_fflate_bundle.zip");
      this._setStatus(`Exported standard PKZIP archive flint_fflate_bundle.zip (${(zBytes.length / 1024).toFixed(2)} KiB, ${this.zipItems.length} files).`);
    });

    const fi = document.getElementById("file-drop");
    document.getElementById("btn-upload")?.addEventListener("click", () => fi?.click());
    fi?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) this._handleFile(f);
    });
    document.body.addEventListener("dragover", (e) => e.preventDefault());
    document.body.addEventListener("drop", (e) => {
      e.preventDefault();
      const f = e.dataTransfer?.files?.[0];
      if (f) this._handleFile(f);
    });
  }

  async _handleFile(file) {
    const u8 = new Uint8Array(await file.arrayBuffer());
    // If user drops a .gz file, decompress it right inside Pure-Mojo WASM!
    if (file.name.toLowerCase().endsWith(".gz") && u8.length >= 18 && u8[0] === 0x1F && u8[1] === 0x8B) {
      const w = this.wasm;
      const n = Math.min(294912, u8.length);
      new Uint8Array(w.memory.buffer, w.ff_out_ptr(this.ptr), n).set(u8.subarray(0, n));
      let p = 10;
      const flg = u8[3];
      if (flg & 4) p += 2 + u8[p] + (u8[p + 1] << 8);
      if (flg & 8) { while (p < n && u8[p] !== 0) p++; p++; }
      if (flg & 16) { while (p < n && u8[p] !== 0) p++; p++; }
      if (flg & 2) p += 2;
      const dn = w.ff_inflate_raw(this.ptr, n, p, n - 8);
      const dec = new Uint8Array(w.memory.buffer, w.ff_dec_ptr(this.ptr), dn).slice();
      this.activeName = file.name.replace(/\.gz$/i, "");
      this.activeBytes = dec;
      this._runCompression();
      this._setStatus(`Decompressed dropped GZIP "${file.name}" (${n} B → ${dn} B) inside Pure-Mojo WASM!`);
      return;
    }

    this.activeName = file.name;
    this.activeBytes = u8.subarray(0, 262144);
    document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
    this._runCompression();
    this._setStatus(`Compressed local file "${file.name}" (${(this.activeBytes.length / 1024).toFixed(1)} KiB) in Pure-Mojo WASM.`);
  }

  _download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  _setStatus(msg) {
    const el = document.getElementById("status-msg");
    if (el) el.textContent = msg;
  }
}

const app = new FlintFflateApp();
window.__flintFflate = app;
app.init().catch((err) => {
  console.error(err);
  const el = document.getElementById("status-msg");
  if (el) el.textContent = `Init error: ${err.message}`;
});
