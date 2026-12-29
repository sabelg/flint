// Flint Earcut — Pure-Mojo 1.3 WASM + WebGPU 2D Blueprint & 3D Extruder App

import { EarcutWebGPU } from "./earcut_webgpu.js";

const PRESET_NAMES = [
  "BIM Floorplate (3 Atriums)",
  "24-Tooth Gear (3 Holes)",
  "Archipelago (Twin Lakes)",
  "City Block (4 Courtyards)",
  "Vector Glyph 'B' (2 Counters)",
  "Custom GeoJSON Polygon",
];

class FlintEarcutApp {
  constructor() {
    this.wasm = null;
    this.ptr = 0;
    this.gpu = null;
    this.bp = null;
    this.bpCtx = null;
    this.presetId = 0;
    this.stepPct = 100;
    this.extrudeH = 0.85;
    this.colorMode = 0;
    this.showZOrder = true;
    this.showBridges = true;
    this.showTriWire = true;
    this.wireframe3d = false;
    this.turntable = false;
    this.animateClip = false;
    this.clipAnimPhase = 1.0;
    this.frames = 0;
    this.lastFpsT = performance.now();
    this.fps = 60;
    this.startT = performance.now();
    this.bpScale = 1;
    this.bpOffX = 0;
    this.bpOffY = 0;
  }

  async init() {
    this.bp = document.getElementById("blueprint-2d");
    this.bpCtx = this.bp.getContext("2d");
    const canvas = document.getElementById("viewport");
    this.gpu = new EarcutWebGPU(canvas);
    await this.gpu.init();
    await this._loadWasm();
    this._bindControls();
    this._bindOrbit(canvas);
    this._syncFromWasm();
    this._setStatus("Pure-Mojo 1.3 WASM Earcut ready — click inside the 2D blueprint to punch a live hole!");
    requestAnimationFrame((t) => this._loop(t));
  }

  async _loadWasm() {
    const resp = await fetch("./flint_earcut.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_earcut.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const env = { cosf: Math.cos, sinf: Math.sin, fmaxf: Math.max, fminf: Math.min };
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const heapBase = this.wasm.__heap_base ? Number(this.wasm.__heap_base.value ?? this.wasm.__heap_base) : 65536;
    const stateSize = this.wasm.ec_state_size();
    const ptr = (heapBase + 15) & ~15;
    const needed = ptr + stateSize + 65536;
    const cur = this.wasm.memory.buffer.byteLength;
    if (needed > cur) this.wasm.memory.grow(Math.ceil((needed - cur) / 65536));
    this.ptr = ptr;
    this.wasm.ec_init(this.ptr);
  }

  _syncFromWasm() {
    const w = this.wasm;
    const vc3 = w.ec_get_gpu_vcount(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.ec_gpu_verts_ptr(this.ptr), vc3 * 10);
    this.gpu.upload(vF32, vc3);
    this._drawBlueprint2D();
    this._updateMetrics();
  }

  _updateMetrics() {
    const w = this.wasm;
    const np = w.ec_get_n_pts(this.ptr);
    const nh = w.ec_get_n_holes(this.ptr);
    const nt = w.ec_get_n_tris(this.ptr);
    const st = w.ec_get_shown_tris(this.ptr);
    const nb = w.ec_get_n_bridges(this.ptr);
    const pa = w.ec_get_poly_area(this.ptr);
    const ta = w.ec_get_tri_area(this.ptr);
    const dev = w.ec_get_deviation(this.ptr);

    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set("m-dev", dev < 1e-5 ? "0.000000 (EXACT)" : dev.toExponential(2));
    set("m-area", `${pa.toFixed(3)} / ${ta.toFixed(3)}`);
    set("m-verts", `${np} pts · ${nh} holes`);
    set("m-tris", `${st} / ${nt} ears clipped`);
    set("m-bridges", `${nb} bridge seams`);

    set("hud-mode", PRESET_NAMES[this.presetId] || "Custom");
    set("hud-geo", `${np} verts · ${nh} holes · ${st}/${nt} tris`);
    set("hud-dev", `Deviation ${dev < 1e-5 ? "0.000000" : dev.toExponential(1)}`);
  }

  _drawBlueprint2D() {
    const w = this.wasm;
    const ctx = this.bpCtx;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(1, Math.floor(this.bp.clientWidth * dpr));
    const ch = Math.max(1, Math.floor(this.bp.clientHeight * dpr));
    if (this.bp.width !== cw || this.bp.height !== ch) { this.bp.width = cw; this.bp.height = ch; }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = this.bp.clientWidth, H = this.bp.clientHeight;

    ctx.fillStyle = "#08101d";
    ctx.fillRect(0, 0, W, H);

    // Blueprint grid
    ctx.strokeStyle = "rgba(56, 189, 248, 0.08)";
    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 22) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 0; y < H; y += 22) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

    const np = w.ec_get_n_pts(this.ptr);
    const nh = w.ec_get_n_holes(this.ptr);
    const nt = w.ec_get_n_tris(this.ptr);
    const shown = w.ec_get_shown_tris(this.ptr);
    const nb = w.ec_get_n_bridges(this.ptr);
    const nz = w.ec_get_n_zorder(this.ptr);

    const coords = new Float32Array(w.memory.buffer, w.ec_coords_ptr(this.ptr), np * 2);
    const holes = new Int32Array(w.memory.buffer, w.ec_holes_ptr(this.ptr), Math.max(1, nh));
    const tris = new Int32Array(w.memory.buffer, w.ec_tris_ptr(this.ptr), nt * 3);
    const bridges = new Float32Array(w.memory.buffer, w.ec_bridges_ptr(this.ptr), nb * 4);
    const zxy = new Float32Array(w.memory.buffer, w.ec_zorder_ptr(this.ptr), nz * 2);

    const pad = 20;
    const scale = Math.min((W - pad * 2) / 3.8, (H - pad * 2) / 3.5);
    this.bpScale = scale; this.bpOffX = W * 0.5; this.bpOffY = H * 0.5;
    const sx = (x) => W * 0.5 + x * scale;
    const sy = (y) => H * 0.5 + y * scale;

    // 1. Filled clipped ear triangles
    for (let t = 0; t < shown; t++) {
      const a = tris[t * 3], b = tris[t * 3 + 1], c = tris[t * 3 + 2];
      const frac = nt > 1 ? t / (nt - 1) : 0;
      const hue = this.colorMode === 1 ? 192 + frac * 18 : this.colorMode === 2 ? 235 - frac * 180 : (frac * 290 + 185) % 360;
      ctx.fillStyle = `hsla(${hue.toFixed(0)}, 68%, 48%, 0.38)`;
      ctx.beginPath();
      ctx.moveTo(sx(coords[a * 2]), sy(coords[a * 2 + 1]));
      ctx.lineTo(sx(coords[b * 2]), sy(coords[b * 2 + 1]));
      ctx.lineTo(sx(coords[c * 2]), sy(coords[c * 2 + 1]));
      ctx.closePath();
      ctx.fill();
      if (this.showTriWire) {
        ctx.strokeStyle = "rgba(148, 210, 255, 0.34)";
        ctx.lineWidth = 0.9;
        ctx.stroke();
      }
    }

    // 2. Z-Order Morton Curve overlay (connecting vertices in 30-bit Z-order!)
    if (this.showZOrder && nz > 1) {
      ctx.strokeStyle = "rgba(56, 189, 248, 0.58)";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(sx(zxy[0]), sy(zxy[1]));
      for (let i = 1; i < nz; i++) ctx.lineTo(sx(zxy[i * 2]), sy(zxy[i * 2 + 1]));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 3. Outer & Hole ring contours
    const nRings = nh + 1;
    for (let r = 0; r < nRings; r++) {
      const sv = r === 0 ? 0 : holes[r - 1];
      const ev = r === 0 ? (nh > 0 ? holes[0] : np) : (r < nh ? holes[r] : np);
      if (ev - sv < 3) continue;
      ctx.strokeStyle = r === 0 ? "#38bdf8" : "#fb7185";
      ctx.lineWidth = r === 0 ? 2.0 : 1.7;
      ctx.beginPath();
      ctx.moveTo(sx(coords[sv * 2]), sy(coords[sv * 2 + 1]));
      for (let i = sv + 1; i < ev; i++) ctx.lineTo(sx(coords[i * 2]), sy(coords[i * 2 + 1]));
      ctx.closePath();
      ctx.stroke();
    }

    // 4. Eberly Hole Bridge Seams (glowing gold!)
    if (this.showBridges && nb > 0) {
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2.2;
      for (let i = 0; i < nb; i++) {
        ctx.beginPath();
        ctx.moveTo(sx(bridges[i * 4]), sy(bridges[i * 4 + 1]));
        ctx.lineTo(sx(bridges[i * 4 + 2]), sy(bridges[i * 4 + 3]));
        ctx.stroke();
        ctx.fillStyle = "#fbbf24";
        ctx.beginPath(); ctx.arc(sx(bridges[i * 4]), sy(bridges[i * 4 + 1]), 3, 0, Math.PI * 2); ctx.fill();
      }
    }

    ctx.fillStyle = "rgba(186, 214, 245, 0.82)";
    ctx.font = "600 10px Inter, sans-serif";
    ctx.fillText("Click anywhere inside polygon to punch a live circular hole", 10, H - 9);
  }

  _setStatus(msg) {
    const el = document.getElementById("status-msg");
    if (el) el.textContent = msg;
  }

  _bindControls() {
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.presetId = Number(btn.dataset.preset);
        document.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("active", Number(b.dataset.preset) === this.presetId));
        this.wasm.ec_set_preset(this.ptr, this.presetId);
        this._syncFromWasm();
        this._setStatus(`Loaded ${PRESET_NAMES[this.presetId]} — exact deviation = 0.000000.`);
      });
    });

    document.querySelectorAll("[data-cmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.colorMode = Number(btn.dataset.cmode);
        document.querySelectorAll("[data-cmode]").forEach((b) => b.classList.toggle("active", Number(b.dataset.cmode) === this.colorMode));
        this.wasm.ec_set_view(this.ptr, this.stepPct / 100.0, this.extrudeH, this.colorMode);
        this._syncFromWasm();
      });
    });

    const slStep = document.getElementById("sl-step");
    slStep?.addEventListener("input", () => {
      this.animateClip = false;
      const ca = document.getElementById("chk-anim"); if (ca) ca.checked = false;
      this.stepPct = Number(slStep.value);
      document.getElementById("lbl-step").textContent = `${this.stepPct}%`;
      this.wasm.ec_set_view(this.ptr, this.stepPct / 100.0, this.extrudeH, this.colorMode);
      this._syncFromWasm();
    });

    const slExt = document.getElementById("sl-extrude");
    slExt?.addEventListener("input", () => {
      this.extrudeH = Number(slExt.value);
      document.getElementById("lbl-extrude").textContent = `${this.extrudeH.toFixed(2)} m`;
      this.wasm.ec_set_view(this.ptr, this.stepPct / 100.0, this.extrudeH, this.colorMode);
      this._syncFromWasm();
    });

    const bindChk = (id, key, redrawBp = false) => {
      const el = document.getElementById(id);
      el?.addEventListener("change", () => {
        this[key] = el.checked;
        if (redrawBp) this._drawBlueprint2D();
      });
    };
    bindChk("chk-zorder", "showZOrder", true);
    bindChk("chk-bridges", "showBridges", true);
    bindChk("chk-triwire", "showTriWire", true);
    bindChk("chk-wire3d", "wireframe3d", false);
    bindChk("chk-turn", "turntable", false);
    bindChk("chk-anim", "animateClip", false);

    // Click inside 2D Blueprint to punch a live circular hole!
    this.bp.addEventListener("click", (e) => {
      const r = this.bp.getBoundingClientRect();
      const x = (e.clientX - r.left - this.bpOffX) / this.bpScale;
      const y = (e.clientY - r.top - this.bpOffY) / this.bpScale;
      this.wasm.ec_punch_hole(this.ptr, x, y, 0.22);
      this._syncFromWasm();
      this._setStatus(`Punched live hole at (${x.toFixed(2)}, ${y.toFixed(2)}) — re-triangulated & 3D extruded in WASM!`);
    });

    // GeoJSON Paste Modal
    const modal = document.getElementById("geo-modal");
    document.getElementById("btn-geojson")?.addEventListener("click", () => modal?.classList.add("open"));
    document.getElementById("geo-close")?.addEventListener("click", () => modal?.classList.remove("open"));
    document.getElementById("geo-apply")?.addEventListener("click", () => {
      try {
        const raw = JSON.parse(document.getElementById("geo-txt").value);
        const rings = raw.type === "Feature" ? raw.geometry.coordinates : raw.type === "Polygon" ? raw.coordinates : raw;
        if (!Array.isArray(rings) || !Array.isArray(rings[0])) throw new Error("Expected GeoJSON Polygon coordinates");
        const flat = [];
        const holeStarts = [];
        let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
        for (let r = 0; r < rings.length; r++) {
          const ring = rings[r];
          if (r > 0) holeStarts.push(flat.length / 2);
          const n = ring.length > 1 && ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1] ? ring.length - 1 : ring.length;
          for (let i = 0; i < n; i++) {
            const px = Number(ring[i][0]), py = Number(ring[i][1]);
            flat.push(px, py);
            minX = Math.min(minX, px); maxX = Math.max(maxX, px);
            minY = Math.min(minY, py); maxY = Math.max(maxY, py);
          }
        }
        const cx = (minX + maxX) * 0.5, cy = (minY + maxY) * 0.5;
        const sc = 3.0 / Math.max(1e-4, Math.max(maxX - minX, maxY - minY));
        const np = Math.min(512, flat.length / 2);
        const nh = Math.min(24, holeStarts.length);
        const cArr = new Float32Array(this.wasm.memory.buffer, this.wasm.ec_coords_ptr(this.ptr), np * 2);
        for (let i = 0; i < np; i++) {
          cArr[i * 2] = (flat[i * 2] - cx) * sc;
          cArr[i * 2 + 1] = (flat[i * 2 + 1] - cy) * sc;
        }
        const hArr = new Int32Array(this.wasm.memory.buffer, this.wasm.ec_holes_ptr(this.ptr), Math.max(1, nh));
        for (let i = 0; i < nh; i++) hArr[i] = holeStarts[i];
        this.presetId = 5;
        document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
        this.wasm.ec_commit_custom(this.ptr, np, nh);
        this._syncFromWasm();
        modal?.classList.remove("open");
        this._setStatus(`Triangulated custom GeoJSON (${np} verts, ${nh} holes) directly in Pure-Mojo WASM.`);
      } catch (err) {
        this._setStatus(`GeoJSON error: ${err.message}`);
      }
    });

    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this._exportGLB());
    document.getElementById("btn-exp-obj")?.addEventListener("click", () => this._exportOBJ());
    document.getElementById("btn-exp-json")?.addEventListener("click", () => this._exportJSON());
  }

  _exportGLB() {
    const w = this.wasm;
    const vc = w.ec_get_gpu_vcount(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.ec_gpu_verts_ptr(this.ptr), vc * 10);
    const pos = new Float32Array(vc * 3), nrm = new Float32Array(vc * 3);
    let min = [1e9, 1e9, 1e9], max = [-1e9, -1e9, -1e9];
    for (let i = 0; i < vc; i++) {
      for (let k = 0; k < 3; k++) {
        const p = vF32[i * 10 + k]; pos[i * 3 + k] = p; nrm[i * 3 + k] = vF32[i * 10 + 3 + k];
        min[k] = Math.min(min[k], p); max[k] = Math.max(max[k], p);
      }
    }
    const pB = pos.byteLength, nB = nrm.byteLength, binLen = (pB + nB + 3) & ~3;
    const gltf = {
      asset: { version: "2.0", generator: "Flint Earcut Pure-Mojo WASM" },
      scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, name: PRESET_NAMES[this.presetId] || "FlintEarcut" }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 } }] }],
      buffers: [{ byteLength: binLen }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: pB, target: 34962 },
        { buffer: 0, byteOffset: pB, byteLength: nB, target: 34962 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: vc, type: "VEC3", min, max },
        { bufferView: 1, componentType: 5126, count: vc, type: "VEC3" },
      ],
    };
    const jb = new TextEncoder().encode(JSON.stringify(gltf));
    const jp = (jb.length + 3) & ~3;
    const total = 12 + 8 + jp + 8 + binLen;
    const out = new ArrayBuffer(total);
    const dv = new DataView(out), u8 = new Uint8Array(out);
    dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
    dv.setUint32(12, jp, true); dv.setUint32(16, 0x4e4f534a, true);
    u8.set(jb, 20); for (let i = jb.length; i < jp; i++) u8[20 + i] = 0x20;
    const bOff = 20 + jp;
    dv.setUint32(bOff, binLen, true); dv.setUint32(bOff + 4, 0x004e4942, true);
    u8.set(new Uint8Array(pos.buffer), bOff + 8);
    u8.set(new Uint8Array(nrm.buffer), bOff + 8 + pB);
    this._download(new Blob([out], { type: "model/gltf-binary" }), "flint_earcut_extruded.glb");
    this._setStatus(`Exported flint_earcut_extruded.glb (${(total / 1024).toFixed(1)} KiB).`);
  }

  _exportOBJ() {
    const w = this.wasm;
    const vc = w.ec_get_gpu_vcount(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.ec_gpu_verts_ptr(this.ptr), vc * 10);
    const lines = ["# Exported by Flint Earcut Pure-Mojo 1.3 WASM"];
    for (let i = 0; i < vc; i++) lines.push(`v ${vF32[i * 10].toFixed(5)} ${vF32[i * 10 + 1].toFixed(5)} ${vF32[i * 10 + 2].toFixed(5)}`);
    for (let i = 0; i + 2 < vc; i += 3) lines.push(`f ${i + 1} ${i + 2} ${i + 3}`);
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain" });
    this._download(blob, "flint_earcut_extruded.obj");
    this._setStatus(`Exported flint_earcut_extruded.obj (${(blob.size / 1024).toFixed(1)} KiB).`);
  }

  _exportJSON() {
    const w = this.wasm;
    const np = w.ec_get_n_pts(this.ptr), nt = w.ec_get_n_tris(this.ptr);
    const coords = Array.from(new Float32Array(w.memory.buffer, w.ec_coords_ptr(this.ptr), np * 2)).map((x) => Number(x.toFixed(4)));
    const tris = Array.from(new Int32Array(w.memory.buffer, w.ec_tris_ptr(this.ptr), nt * 3));
    const data = {
      engine: "Flint Earcut (Pure-Mojo 1.3 WASM)",
      preset: PRESET_NAMES[this.presetId] || "Custom",
      vertices: np, holes: w.ec_get_n_holes(this.ptr), triangles: nt,
      deviation: Number(w.ec_get_deviation(this.ptr).toFixed(8)),
      coords, indices: tris,
    };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    this._download(blob, "flint_earcut_triangles.json");
    this._setStatus(`Exported flint_earcut_triangles.json (${(blob.size / 1024).toFixed(1)} KiB).`);
  }

  _download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  _bindOrbit(canvas) {
    let drag = false, lx = 0, ly = 0;
    canvas.addEventListener("pointerdown", (e) => { drag = true; lx = e.clientX; ly = e.clientY; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      this.gpu.yaw -= (e.clientX - lx) * 0.007;
      this.gpu.pitch = Math.max(0.08, Math.min(1.42, this.gpu.pitch + (e.clientY - ly) * 0.007));
      lx = e.clientX; ly = e.clientY;
    });
    canvas.addEventListener("pointerup", () => { drag = false; });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.gpu.dist = Math.max(2.2, Math.min(9.0, this.gpu.dist + e.deltaY * 0.003));
    }, { passive: false });
  }

  _loop(now) {
    if (this.turntable) this.gpu.yaw += 0.008;
    if (this.animateClip) {
      this.clipAnimPhase = (this.clipAnimPhase + 0.009) % 1.08;
      const pct = Math.max(4, Math.min(100, Math.round(this.clipAnimPhase * 100)));
      this.stepPct = pct;
      const sl = document.getElementById("sl-step"); if (sl) sl.value = String(pct);
      const lb = document.getElementById("lbl-step"); if (lb) lb.textContent = `${pct}%`;
      this.wasm.ec_set_view(this.ptr, pct / 100.0, this.extrudeH, this.colorMode);
      this._syncFromWasm();
    }

    this.gpu.render({ wireframe: this.wireframe3d, time: (now - this.startT) * 0.001 });
    this.frames++;
    if (now - this.lastFpsT >= 500) {
      this.fps = Math.round((this.frames * 1000) / (now - this.lastFpsT));
      this.frames = 0; this.lastFpsT = now;
      const el = document.getElementById("hud-fps"); if (el) el.textContent = `${this.fps} FPS`;
    }
    requestAnimationFrame((t) => this._loop(t));
  }
}

const app = new FlintEarcutApp();
window.__flintEarcut = app;
app.init().catch((err) => {
  console.error(err);
  const el = document.getElementById("status-msg");
  if (el) el.textContent = `Init error: ${err.message}`;
});
