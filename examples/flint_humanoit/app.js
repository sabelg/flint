// Flint Humanoit — Pure-Mojo 1.3 WASM 4-in-1 Character, Hair Grooming & 2D Pattern Controller
// Zero Three.js / Zero Companion Server.

import { HumanoitRenderer } from "./humanoit_webgpu.js";

class FlintHumanoitApp {
  constructor() {
    this.wasm = null;
    this.statePtr = 0;
    this.renderer = null;

    this.activeTab = "body";
    this.body = { height: 168, sh: 1.00, wa: 0.96, hi: 1.04, jaw: 0.96, smile: 0.45, skin: 0 };
    this.hair = { style: 0, trim: 0.92, curl: 0.55, base: 0, tint: 1 };
    this.garment = { showSw: 1, showSk: 1, hem: 0.44, pleats: 0.022, swDye: 0, skDye: 0 };
    this.poseId = 1;

    this.eyeYaw = 0;
    this.eyePitch = 0;
    this.targetEyeYaw = 0;
    this.targetEyePitch = 0;
    this._t0 = performance.now();
  }

  async init() {
    this._bindUI();
    await this._loadWasm();

    const canvas = document.getElementById("viewport-3d");
    this.renderer = new HumanoitRenderer(canvas);
    await this.renderer.init();

    this.wasm.hum_init(this.statePtr);
    this._pushAllParams();
    this._draw2DPattern();

    // Live cursor eye-gaze tracking across viewport!
    canvas.addEventListener("pointermove", (e) => {
      const r = canvas.getBoundingClientRect();
      const nx = ((e.clientX - r.left) / Math.max(1, r.width)) * 2.0 - 1.0;
      const ny = 1.0 - ((e.clientY - r.top) / Math.max(1, r.height)) * 2.0;
      this.targetEyeYaw = Math.max(-0.48, Math.min(0.48, nx * 0.45));
      this.targetEyePitch = Math.max(-0.30, Math.min(0.30, ny * 0.30));
    });

    const tick = (now) => {
      const t = (now - this._t0) / 1000;
      this.eyeYaw += (this.targetEyeYaw - this.eyeYaw) * 0.14;
      this.eyePitch += (this.targetEyePitch - this.eyePitch) * 0.14;

      this.wasm.hum_set_pose_and_gaze(this.statePtr, this.poseId, this.eyeYaw, this.eyePitch, t);
      this._syncBuffersAndHud();
      this.renderer.renderFrame(t);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  async _loadWasm() {
    const env = { sinf: Math.sin, cosf: Math.cos, fminf: Math.min, fmaxf: Math.max };
    const resp = await fetch("./flint_humanoit.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_humanoit.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const stateBytes = this.wasm.hum_state_size();
    const heapBase = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    this.statePtr = (heapBase + 15) & ~15;
    const needed = this.statePtr + stateBytes + 65536;
    if (needed > this.wasm.memory.buffer.byteLength) {
      this.wasm.memory.grow(Math.ceil((needed - this.wasm.memory.buffer.byteLength) / 65536));
    }
  }

  _pushAllParams() {
    this.wasm.hum_set_body(
      this.statePtr,
      this.body.height, this.body.sh, this.body.wa, this.body.hi,
      this.body.jaw, this.body.smile, this.body.skin
    );
    this.wasm.hum_set_hair(
      this.statePtr,
      this.hair.style, this.hair.trim, this.hair.curl, this.hair.base, this.hair.tint
    );
    this.wasm.hum_set_garment(
      this.statePtr,
      this.garment.showSw, this.garment.showSk,
      this.garment.hem, this.garment.pleats,
      this.garment.swDye, this.garment.skDye
    );
    this._draw2DPattern();
  }

  _syncBuffersAndHud() {
    const buf = this.wasm.memory.buffer;
    const vCnt = this.wasm.hum_get_vert_count(this.statePtr);
    const iCnt = this.wasm.hum_get_idx_count(this.statePtr);
    const mCnt = this.wasm.hum_get_mline_count(this.statePtr);
    const strands = this.wasm.hum_get_hair_count(this.statePtr);

    const verts = new Float32Array(buf, this.wasm.hum_verts_ptr(this.statePtr), Math.max(1, vCnt) * 10);
    const indices = new Uint32Array(buf, this.wasm.hum_indices_ptr(this.statePtr), Math.max(1, iCnt));
    const mlines = new Float32Array(buf, this.wasm.hum_mlines_ptr(this.statePtr), Math.max(1, mCnt) * 6);

    this.renderer.uploadCharacter(verts, vCnt, indices, iCnt, mlines, mCnt);

    const shCm = this.wasm.hum_get_shoulder_cm(this.statePtr);
    const waCm = this.wasm.hum_get_waist_cm(this.statePtr);
    const hiCm = this.wasm.hum_get_hip_cm(this.statePtr);
    const hmCm = this.wasm.hum_get_hem_cm(this.statePtr);

    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set("m-height", `${this.body.height.toFixed(1)} cm`);
    set("m-shoulder", `${shCm.toFixed(1)} cm`);
    set("m-waist", `${waCm.toFixed(1)} cm`);
    set("m-hip", `${hiCm.toFixed(1)} cm`);
    set("m-hem", `${hmCm.toFixed(1)} cm`);

    set("hud-geom", `${vCnt.toLocaleString()} verts · ${Math.round(iCnt / 3).toLocaleString()} tris`);
    set("hud-hair", `${strands} 3D Hair Strands`);
    set("hud-meas", `${this.body.height.toFixed(0)}cm · W ${waCm.toFixed(0)} · H ${hiCm.toFixed(0)}`);
    set("hud-fps", `${this.renderer.fps || 60} FPS`);
  }

  _draw2DPattern() {
    const canvas = document.getElementById("pattern-2d");
    if (!canvas) return;
    const W = 296, H = 190;
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0a101b";
    ctx.fillRect(0, 0, W, H);

    // Cutting mat 1cm grid
    ctx.strokeStyle = "rgba(56, 189, 248, 0.10)";
    ctx.lineWidth = 1;
    for (let x = 0; x < W; x += 18) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 0; y < H; y += 18) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

    const waW = 54 * this.body.wa;
    const hemW = waW + 24 + this.garment.pleats * 1400;
    const hemH = 42 + this.garment.hem * 165;
    const swColors = ["#e5dfd4", "#709480", "#383c48", "#c26142"];
    const skColors = ["#273b6a", "#7a2433", "#245742", "#3e424d"];

    // Draw Front & Back Knife-Pleated Skirt Pattern Panels
    const drawSkirtPanel = (cx, label) => {
      const y0 = 26;
      const y1 = Math.min(H - 18, y0 + hemH);
      ctx.fillStyle = this.garment.showSk ? skColors[this.garment.skDye] : "rgba(40,52,72,0.35)";
      ctx.beginPath();
      ctx.moveTo(cx - waW * 0.5, y0);
      ctx.lineTo(cx + waW * 0.5, y0);
      ctx.lineTo(cx + hemW * 0.5, y1);
      ctx.lineTo(cx - hemW * 0.5, y1);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Knife pleat fold lines
      ctx.strokeStyle = "rgba(255,255,255,0.35)";
      ctx.lineWidth = 1;
      for (let i = 1; i <= 5; i++) {
        const f = i / 6 - 0.5;
        ctx.beginPath();
        ctx.moveTo(cx + f * waW, y0);
        ctx.lineTo(cx + f * hemW, y1);
        ctx.stroke();
      }
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "600 10px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(label, cx, y0 - 7);
    };

    drawSkirtPanel(W * 0.28, "FRONT SKIRT PANEL");
    drawSkirtPanel(W * 0.72, "BACK SKIRT PANEL");

    // Seam sewing indicator badge
    ctx.fillStyle = swColors[this.garment.swDye];
    ctx.fillRect(10, H - 18, 10, 10);
    ctx.fillStyle = "#93a5bf";
    ctx.textAlign = "left";
    ctx.font = "500 10px Inter, system-ui, sans-serif";
    ctx.fillText(`Sweater Knit · 16 Knife Pleats · Auto-Sewn to W ${Math.round(this.body.wa * 68)}cm`, 26, H - 9);
  }

  exportCSV() {
    const sh = this.wasm.hum_get_shoulder_cm(this.statePtr).toFixed(2);
    const wa = this.wasm.hum_get_waist_cm(this.statePtr).toFixed(2);
    const hi = this.wasm.hum_get_hip_cm(this.statePtr).toFixed(2);
    const hm = this.wasm.hum_get_hem_cm(this.statePtr).toFixed(2);
    const csv = [
      "measurement,value_cm,unit",
      `height,${this.body.height.toFixed(2)},cm`,
      `shoulder_width,${sh},cm`,
      `waist_circumference,${wa},cm`,
      `hip_circumference,${hi},cm`,
      `skirt_hem_length,${hm},cm`,
      `hair_strands,${this.wasm.hum_get_hair_count(this.statePtr)},count`,
    ].join("\n");
    this._download(new Blob([csv], { type: "text/csv" }), "flint_humanoit_measurements.csv");
  }

  exportOBJ() {
    const vCnt = this.wasm.hum_get_vert_count(this.statePtr);
    const iCnt = this.wasm.hum_get_idx_count(this.statePtr);
    const verts = new Float32Array(this.wasm.memory.buffer, this.wasm.hum_verts_ptr(this.statePtr), vCnt * 10);
    const idx = new Uint32Array(this.wasm.memory.buffer, this.wasm.hum_indices_ptr(this.statePtr), iCnt);
    const lines = ["# Flint Humanoit Character + Hair + Garment Export (OBJ)"];
    for (let i = 0; i < vCnt; i++) {
      const o = i * 10;
      lines.push(`v ${verts[o].toFixed(4)} ${verts[o + 1].toFixed(4)} ${verts[o + 2].toFixed(4)} ${verts[o + 6].toFixed(3)} ${verts[o + 7].toFixed(3)} ${verts[o + 8].toFixed(3)}`);
    }
    for (let t = 0; t < iCnt; t += 3) lines.push(`f ${idx[t] + 1} ${idx[t + 1] + 1} ${idx[t + 2] + 1}`);
    this._download(new Blob([lines.join("\n")], { type: "text/plain" }), "flint_humanoit_character.obj");
  }

  exportGLB() {
    const vCnt = this.wasm.hum_get_vert_count(this.statePtr);
    const iCnt = this.wasm.hum_get_idx_count(this.statePtr);
    const verts = new Float32Array(this.wasm.memory.buffer, this.wasm.hum_verts_ptr(this.statePtr), vCnt * 10);
    const idx = new Uint32Array(this.wasm.memory.buffer, this.wasm.hum_indices_ptr(this.statePtr), iCnt);

    const pos = new Float32Array(vCnt * 3), nrm = new Float32Array(vCnt * 3), col = new Float32Array(vCnt * 3);
    let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < vCnt; i++) {
      const o = i * 10;
      const x = verts[o], y = verts[o + 1], z = verts[o + 2];
      pos[i * 3] = x; pos[i * 3 + 1] = y; pos[i * 3 + 2] = z;
      nrm[i * 3] = verts[o + 3]; nrm[i * 3 + 1] = verts[o + 4]; nrm[i * 3 + 2] = verts[o + 5];
      col[i * 3] = verts[o + 6]; col[i * 3 + 1] = verts[o + 7]; col[i * 3 + 2] = verts[o + 8];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const posB = pos.byteLength, nrmB = nrm.byteLength, colB = col.byteLength, idxB = idx.byteLength;
    const binRaw = posB + nrmB + colB + idxB;
    const binPad = (4 - (binRaw % 4)) % 4;
    const binLen = binRaw + binPad;
    const gltf = {
      asset: { version: "2.0", generator: "Flint Humanoit Pure-Mojo WASM" },
      scene: 0, scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0, name: "FlintHumanoitCharacter" }],
      meshes: [{ primitives: [{ mode: 4, attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 }, indices: 3 }] }],
      buffers: [{ byteLength: binLen }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: posB, target: 34962 },
        { buffer: 0, byteOffset: posB, byteLength: nrmB, target: 34962 },
        { buffer: 0, byteOffset: posB + nrmB, byteLength: colB, target: 34962 },
        { buffer: 0, byteOffset: posB + nrmB + colB, byteLength: idxB, target: 34963 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: vCnt, type: "VEC3", min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
        { bufferView: 1, componentType: 5126, count: vCnt, type: "VEC3" },
        { bufferView: 2, componentType: 5126, count: vCnt, type: "VEC3" },
        { bufferView: 3, componentType: 5125, count: iCnt, type: "SCALAR" },
      ],
    };
    const jsonRaw = new TextEncoder().encode(JSON.stringify(gltf));
    const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
    const jsonLen = jsonRaw.byteLength + jsonPad;
    const total = 12 + 8 + jsonLen + 8 + binLen;
    const out = new ArrayBuffer(total);
    const dv = new DataView(out), u8 = new Uint8Array(out);
    dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
    dv.setUint32(12, jsonLen, true); dv.setUint32(16, 0x4e4f534a, true);
    u8.set(jsonRaw, 20);
    for (let i = 0; i < jsonPad; i++) u8[20 + jsonRaw.byteLength + i] = 0x20;
    const bo = 20 + jsonLen;
    dv.setUint32(bo, binLen, true); dv.setUint32(bo + 4, 0x004e4942, true);
    u8.set(new Uint8Array(pos.buffer), bo + 8);
    u8.set(new Uint8Array(nrm.buffer), bo + 8 + posB);
    u8.set(new Uint8Array(col.buffer), bo + 8 + posB + nrmB);
    u8.set(new Uint8Array(idx.buffer, idx.byteOffset, idxB), bo + 8 + posB + nrmB + colB);
    this._download(new Blob([out], { type: "model/gltf-binary" }), "flint_humanoit_character.glb");
  }

  _download(blob, name) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    const st = document.getElementById("status-bar");
    if (st) st.textContent = `Exported ${name} (${(blob.size / 1024).toFixed(1)} KiB) directly from WASM memory.`;
  }

  _bindUI() {
    // 4 Workspace Tabs
    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.activeTab = btn.dataset.tab;
        document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === this.activeTab));
        document.querySelectorAll(".side-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${this.activeTab}`));
        if (this.activeTab === "pattern") this._draw2DPattern();
      });
    });

    // Camera framing buttons
    document.getElementById("btn-frame-body")?.addEventListener("click", () => this.renderer.frameView("body"));
    document.getElementById("btn-frame-face")?.addEventListener("click", () => this.renderer.frameView("face"));

    // Body sliders
    const bindRange = (id, valId, fmt, fn) => {
      document.getElementById(id)?.addEventListener("input", (e) => {
        const v = Number(e.target.value);
        const lbl = document.getElementById(valId);
        if (lbl) lbl.textContent = fmt(v);
        fn(v);
        this._pushAllParams();
      });
    };
    bindRange("sl-height", "v-height", (v) => `${v} cm`, (v) => { this.body.height = v; });
    bindRange("sl-sh", "v-sh", (v) => `${Math.round(v * 100)}%`, (v) => { this.body.sh = v; });
    bindRange("sl-wa", "v-wa", (v) => `${Math.round(v * 100)}%`, (v) => { this.body.wa = v; });
    bindRange("sl-hi", "v-hi", (v) => `${Math.round(v * 100)}%`, (v) => { this.body.hi = v; });
    bindRange("sl-jaw", "v-jaw", (v) => `${Math.round(v * 100)}%`, (v) => { this.body.jaw = v; });
    bindRange("sl-smile", "v-smile", (v) => `${Math.round(v * 100)}%`, (v) => { this.body.smile = v; });

    document.querySelectorAll("[data-skin]").forEach((b) => {
      b.addEventListener("click", () => {
        this.body.skin = Number(b.dataset.skin);
        document.querySelectorAll("[data-skin]").forEach((x) => x.classList.toggle("active", x === b));
        this._pushAllParams();
      });
    });

    // Hair grooming controls
    document.querySelectorAll("[data-hstyle]").forEach((b) => {
      b.addEventListener("click", () => {
        this.hair.style = Number(b.dataset.hstyle);
        document.querySelectorAll("[data-hstyle]").forEach((x) => x.classList.toggle("active", x === b));
        this._pushAllParams();
      });
    });
    bindRange("sl-trim", "v-trim", (v) => `${Math.round(v * 100)}%`, (v) => { this.hair.trim = v; });
    bindRange("sl-curl", "v-curl", (v) => `${Math.round(v * 100)}%`, (v) => { this.hair.curl = v; });
    document.querySelectorAll("[data-hbase]").forEach((b) => {
      b.addEventListener("click", () => {
        this.hair.base = Number(b.dataset.hbase);
        document.querySelectorAll("[data-hbase]").forEach((x) => x.classList.toggle("active", x === b));
        this._pushAllParams();
      });
    });
    document.querySelectorAll("[data-htint]").forEach((b) => {
      b.addEventListener("click", () => {
        this.hair.tint = Number(b.dataset.htint);
        document.querySelectorAll("[data-htint]").forEach((x) => x.classList.toggle("active", x === b));
        this._pushAllParams();
      });
    });

    // Garment & 2D Pattern controls
    document.getElementById("chk-sweater")?.addEventListener("change", (e) => { this.garment.showSw = e.target.checked ? 1 : 0; this._pushAllParams(); });
    document.getElementById("chk-skirt")?.addEventListener("change", (e) => { this.garment.showSk = e.target.checked ? 1 : 0; this._pushAllParams(); });
    bindRange("sl-hem", "v-hem", (v) => `${Math.round(v * 100)} cm`, (v) => { this.garment.hem = v; });
    bindRange("sl-pleats", "v-pleats", (v) => `${(v * 100).toFixed(1)} cm`, (v) => { this.garment.pleats = v; });
    document.querySelectorAll("[data-swdye]").forEach((b) => {
      b.addEventListener("click", () => {
        this.garment.swDye = Number(b.dataset.swdye);
        document.querySelectorAll("[data-swdye]").forEach((x) => x.classList.toggle("active", x === b));
        this._pushAllParams();
      });
    });
    document.querySelectorAll("[data-skdye]").forEach((b) => {
      b.addEventListener("click", () => {
        this.garment.skDye = Number(b.dataset.skdye);
        document.querySelectorAll("[data-skdye]").forEach((x) => x.classList.toggle("active", x === b));
        this._pushAllParams();
      });
    });

    // Pose, Viewport toggles & Exports
    document.querySelectorAll("[data-pose]").forEach((b) => {
      b.addEventListener("click", () => {
        this.poseId = Number(b.dataset.pose);
        document.querySelectorAll("[data-pose]").forEach((x) => x.classList.toggle("active", x === b));
      });
    });
    document.getElementById("chk-measure")?.addEventListener("change", (e) => { this.renderer.showMeasure = e.target.checked; });
    document.getElementById("chk-wire")?.addEventListener("change", (e) => { this.renderer.showWire = e.target.checked; });
    document.getElementById("chk-turntable")?.addEventListener("change", (e) => { this.renderer.turntable = e.target.checked; });

    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this.exportGLB());
    document.getElementById("btn-exp-obj")?.addEventListener("click", () => this.exportOBJ());
    document.getElementById("btn-exp-csv")?.addEventListener("click", () => this.exportCSV());
  }
}

const app = new FlintHumanoitApp();
window.__flintHumanoit = app;
app.init().catch((err) => {
  console.error("[Flint Humanoit Init Failed]", err);
});
