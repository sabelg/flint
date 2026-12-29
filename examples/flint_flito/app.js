// Flint FLiTo — Pure-Mojo 1.3 WASM + WebGPU 1-Step Image-to-3D Dual-Decoder Studio

import { FlitoWebGPU } from "./flito_webgpu.js";

const PRESET_NAMES = [
  "Ceramic Bonsai Vase",
  "Retro Espresso Machine",
  "Iridescent Sneaker",
  "Cyberpunk Visor Helmet",
  "Art-Deco Brass Lamp",
  "Custom Uploaded Photo",
];
const VIEW_NAMES = ["Split A/B (3DGS | PBR Mesh)", "View-Dependent 3D Gaussians", "Watertight SDF PBR Mesh", "LiTo Surface Light Field Tokens"];
const SAMPLERS = [
  { name: "1-Step FLiTo", steps: 1, msRef: 67.5, speedup: "25.0× vs Teacher" },
  { name: "4-Step FLiTo", steps: 4, msRef: 210.0, speedup: "6.25× vs Teacher" },
  { name: "25-Step LiTo Teacher", steps: 25, msRef: 1680.0, speedup: "1.0× Baseline" },
];

class FlintFlitoApp {
  constructor() {
    this.wasm = null;
    this.ptr = 0;
    this.gpu = null;
    this.presetId = 0;
    this.viewMode = 0; // Split A/B default!
    this.samplerMode = 0; // 1-Step FLiTo default!
    this.splitPct = 50;
    this.splatScale = 1.0;
    this.denoiseT = 1.0;
    this.animatingGen = false;
    this.genStepCur = 1;
    this.genTimer = 0;
    this.wireframe = false;
    this.turntable = true;
    this.customImg = null;
    this.frames = 0;
    this.lastFpsT = performance.now();
    this.fps = 60;
    this.startT = performance.now();
  }

  async init() {
    const canvas = document.getElementById("viewport");
    this.gpu = new FlitoWebGPU(canvas);
    await this.gpu.init();
    await this._loadWasm();
    this._bindControls();
    this._bindOrbit(canvas);
    this._drawConditioning2D();
    this._syncFromWasm();
    this._setStatus("Pure-Mojo 1.3 WASM FLiTo ready — 1-Step Image-to-3D dual 3DGS + PBR Mesh decoder online.");
    requestAnimationFrame((t) => this._loop(t));
  }

  async _loadWasm() {
    const resp = await fetch("./flint_flito.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_flito.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const env = { cosf: Math.cos, sinf: Math.sin, fmaxf: Math.max, fminf: Math.min };
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const heapBase = this.wasm.__heap_base ? Number(this.wasm.__heap_base.value ?? this.wasm.__heap_base) : 65536;
    const stateSize = this.wasm.fl_state_size();
    const ptr = (heapBase + 15) & ~15;
    const needed = ptr + stateSize + 65536;
    const cur = this.wasm.memory.buffer.byteLength;
    if (needed > cur) this.wasm.memory.grow(Math.ceil((needed - cur) / 65536));
    this.ptr = ptr;
    this.wasm.fl_init(this.ptr);
  }

  _syncFromWasm() {
    const w = this.wasm;
    const mc = w.fl_mesh_vcount(this.ptr);
    const sc = w.fl_splat_count(this.ptr);
    const tc = w.fl_token_count(this.ptr);

    const mF32 = new Float32Array(w.memory.buffer, w.fl_mesh_ptr(this.ptr), mc * 10);
    const sF32 = new Float32Array(w.memory.buffer, w.fl_splats_ptr(this.ptr), sc * 10);
    const tF32 = new Float32Array(w.memory.buffer, w.fl_tokens_ptr(this.ptr), tc * 10);
    this.gpu.upload(mF32, mc, sF32, sc, tF32, tc);

    const sm = SAMPLERS[this.samplerMode];
    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set("m-sampler", `${sm.name} (${sm.steps} NFE)`);
    set("m-speedup", `${sm.speedup} · ~${sm.msRef.toFixed(1)} ms B200`);
    set("m-tokens", `${tc} Surface Light Field Tokens`);
    set("m-splats", `${sc.toLocaleString()} View-Dependent 3DGS`);
    set("m-mesh", `${Math.floor(mc / 3).toLocaleString()} SDF PBR Tris`);
    set("m-denoise", `t = ${this.denoiseT.toFixed(2)} ${this.denoiseT >= 0.99 ? "(CONVERGED)" : "(DENOISING...)"}`);

    set("hud-asset", `${PRESET_NAMES[this.presetId]} · ${VIEW_NAMES[this.viewMode]}`);
    set("hud-stats", `${sm.name} · ${sc.toLocaleString()} 3DGS · ${Math.floor(mc / 3).toLocaleString()} Tris`);

    const div = document.getElementById("split-line");
    if (div) {
      div.style.display = this.viewMode === 0 ? "block" : "none";
      div.style.left = `${this.splitPct}%`;
    }
  }

  _drawConditioning2D() {
    const cv = document.getElementById("input-2d");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;
    const grd = ctx.createRadialGradient(W * 0.5, H * 0.45, 10, W * 0.5, H * 0.5, W * 0.65);
    grd.addColorStop(0, "#1c2b45"); grd.addColorStop(1, "#09101c");
    ctx.fillStyle = grd; ctx.fillRect(0, 0, W, H);

    if (this.presetId === 5 && this.customImg) {
      const s = Math.min((W - 24) / this.customImg.width, (H - 24) / this.customImg.height);
      const dw = this.customImg.width * s, dh = this.customImg.height * s;
      ctx.drawImage(this.customImg, (W - dw) * 0.5, (H - dh) * 0.5, dw, dh);
    } else if (this.presetId === 0) {
      // Ceramic Bonsai Vase studio illustration
      const vg = ctx.createLinearGradient(W * 0.35, 20, W * 0.65, H - 20);
      vg.addColorStop(0, "#38bdf8"); vg.addColorStop(0.5, "#1d4ed8"); vg.addColorStop(1, "#1e3a8a");
      ctx.fillStyle = vg;
      ctx.beginPath();
      ctx.moveTo(W * 0.36, 26); ctx.bezierCurveTo(W * 0.44, 52, W * 0.24, 90, W * 0.32, 134);
      ctx.lineTo(W * 0.68, 134); ctx.bezierCurveTo(W * 0.76, 90, W * 0.56, 52, W * 0.64, 26); ctx.closePath(); ctx.fill();
      ctx.fillStyle = "#fbbf24"; ctx.fillRect(W * 0.34, 22, W * 0.32, 7); ctx.fillRect(W * 0.32, 132, W * 0.36, 7);
    } else if (this.presetId === 1) {
      // Espresso Machine
      ctx.fillStyle = "#dc2626"; ctx.fillRect(W * 0.28, 36, W * 0.44, 86);
      ctx.fillStyle = "#cbd5e1"; ctx.fillRect(W * 0.24, 28, W * 0.52, 24); ctx.fillRect(W * 0.22, 122, W * 0.56, 14);
      ctx.fillStyle = "#f8fafc"; ctx.fillRect(W * 0.42, 92, W * 0.16, 26);
      ctx.fillStyle = "#fbbf24"; ctx.beginPath(); ctx.arc(W * 0.62, 40, 8, 0, Math.PI * 2); ctx.fill();
    } else if (this.presetId === 2) {
      // Iridescent Sneaker
      const sg = ctx.createLinearGradient(30, 50, W - 30, 110);
      sg.addColorStop(0, "#38bdf8"); sg.addColorStop(0.5, "#a855f7"); sg.addColorStop(1, "#34d399");
      ctx.fillStyle = sg;
      ctx.beginPath(); ctx.moveTo(42, 112); ctx.lineTo(60, 48); ctx.quadraticCurveTo(130, 58, 224, 96); ctx.lineTo(224, 114); ctx.closePath(); ctx.fill();
      ctx.fillStyle = "#f1f5f9"; ctx.fillRect(38, 110, 190, 18);
    } else if (this.presetId === 3) {
      // Cyberpunk Helmet
      ctx.fillStyle = "#1e293b"; ctx.beginPath(); ctx.arc(W * 0.5, H * 0.52, 54, 0, Math.PI * 2); ctx.fill();
      const vg = ctx.createLinearGradient(W * 0.25, H * 0.4, W * 0.75, H * 0.6);
      vg.addColorStop(0, "#22d3ee"); vg.addColorStop(1, "#3b82f6");
      ctx.fillStyle = vg; ctx.beginPath(); ctx.roundRect(W * 0.30, H * 0.40, W * 0.40, 28, 12); ctx.fill();
      ctx.fillStyle = "#fbbf24"; ctx.fillRect(W * 0.48, 26, 6, 24);
    } else {
      // Art-Deco Brass Lamp
      ctx.fillStyle = "#d97706"; ctx.fillRect(W * 0.46, 78, W * 0.08, 46); ctx.fillRect(W * 0.32, 124, W * 0.36, 12);
      const lg = ctx.createRadialGradient(W * 0.5, 62, 6, W * 0.5, 68, 56);
      lg.addColorStop(0, "#fef3c7"); lg.addColorStop(1, "#f59e0b");
      ctx.fillStyle = lg; ctx.beginPath(); ctx.arc(W * 0.5, 78, 52, Math.PI, 0); ctx.closePath(); ctx.fill();
    }

    ctx.fillStyle = "rgba(186, 214, 245, 0.85)";
    ctx.font = "600 10px Inter, sans-serif";
    ctx.fillText(`2D Input: ${PRESET_NAMES[this.presetId]}`, 10, H - 8);
  }

  _triggerGenerationAnimation() {
    this.animatingGen = true;
    this.denoiseT = 0.0;
    this.genStepCur = 0;
    this.genTimer = performance.now();
    this.wasm.fl_set_params(this.ptr, this.samplerMode, 0.0, this.splatScale);
    this._syncFromWasm();
    const sm = SAMPLERS[this.samplerMode];
    this._setStatus(`Running ${sm.name} (${sm.steps} flow step${sm.steps > 1 ? "s" : ""})...`);
  }

  _bindControls() {
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.presetId = Number(btn.dataset.preset);
        document.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("active", Number(b.dataset.preset) === this.presetId));
        this.wasm.fl_set_preset(this.ptr, this.presetId);
        this.denoiseT = 1.0; this.animatingGen = false;
        this.wasm.fl_set_params(this.ptr, this.samplerMode, 1.0, this.splatScale);
        this._drawConditioning2D();
        this._syncFromWasm();
        this._setStatus(`Decoded "${PRESET_NAMES[this.presetId]}" into 3DGS + SDF PBR Mesh in ${SAMPLERS[this.samplerMode].name}.`);
      });
    });

    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.viewMode = Number(btn.dataset.view);
        document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("active", Number(b.dataset.view) === this.viewMode));
        this._syncFromWasm();
      });
    });

    document.querySelectorAll("[data-sampler]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.samplerMode = Number(btn.dataset.sampler);
        document.querySelectorAll("[data-sampler]").forEach((b) => b.classList.toggle("active", Number(b.dataset.sampler) === this.samplerMode));
        this._triggerGenerationAnimation();
      });
    });

    document.getElementById("btn-regen")?.addEventListener("click", () => this._triggerGenerationAnimation());

    const slSplit = document.getElementById("sl-split");
    slSplit?.addEventListener("input", () => {
      this.splitPct = Number(slSplit.value);
      document.getElementById("lbl-split").textContent = `${this.splitPct}%`;
      this._syncFromWasm();
    });

    const slScale = document.getElementById("sl-scale");
    slScale?.addEventListener("input", () => {
      this.splatScale = Number(slScale.value);
      document.getElementById("lbl-scale").textContent = `${this.splatScale.toFixed(2)}×`;
      this.wasm.fl_set_params(this.ptr, this.samplerMode, this.denoiseT, this.splatScale);
      this._syncFromWasm();
    });

    document.getElementById("chk-wire")?.addEventListener("change", (e) => { this.wireframe = e.target.checked; });
    document.getElementById("chk-turn")?.addEventListener("change", (e) => { this.turntable = e.target.checked; });

    // Custom 2D Photo Upload -> 1-Step 3D Reconstruction in WASM!
    const fi = document.getElementById("file-img");
    document.getElementById("btn-upload")?.addEventListener("click", () => fi?.click());
    fi?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) this._loadLocalImage(f);
    });
    document.body.addEventListener("dragover", (e) => e.preventDefault());
    document.body.addEventListener("drop", (e) => {
      e.preventDefault();
      const f = e.dataTransfer?.files?.[0];
      if (f) this._loadLocalImage(f);
    });

    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this._exportGLB());
    document.getElementById("btn-exp-ply")?.addEventListener("click", () => this._exportPLY());
    document.getElementById("btn-exp-obj")?.addEventListener("click", () => this._exportOBJ());
  }

  _loadLocalImage(file) {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      URL.revokeObjectURL(url);
      this.customImg = img;
      const off = document.createElement("canvas");
      off.width = 48; off.height = 48;
      const ctx = off.getContext("2d");
      ctx.clearRect(0, 0, 48, 48);
      ctx.drawImage(img, 0, 0, 48, 48);
      const idata = ctx.getImageData(0, 0, 48, 48).data;
      // Copy 48x48 RGBA into WASM (auto-segment light/uniform corner background if opaque JPG!)
      const bgR = idata[0], bgG = idata[1], bgB = idata[2];
      const dst = new Uint8Array(this.wasm.memory.buffer, this.wasm.fl_img_ptr(this.ptr), 48 * 48 * 4);
      for (let i = 0; i < 48 * 48 * 4; i += 4) {
        const dr = Math.abs(idata[i] - bgR) + Math.abs(idata[i + 1] - bgG) + Math.abs(idata[i + 2] - bgB);
        dst[i] = idata[i]; dst[i + 1] = idata[i + 1]; dst[i + 2] = idata[i + 2];
        dst[i + 3] = idata[i + 3] < 40 ? 0 : (dr < 36 ? 0 : 255);
      }
      this.presetId = 5;
      document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
      this.wasm.fl_commit_custom_image(this.ptr);
      this._drawConditioning2D();
      this._syncFromWasm();
      this._setStatus(`Reconstructed "${file.name}" into 3DGS + SDF PBR Mesh in 1-Step Pure-Mojo WASM!`);
    };
    img.src = url;
  }

  _exportGLB() {
    const w = this.wasm;
    const vc = w.fl_mesh_vcount(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.fl_mesh_ptr(this.ptr), vc * 10);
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
      asset: { version: "2.0", generator: "Flint FLiTo Pure-Mojo WASM" },
      scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, name: PRESET_NAMES[this.presetId] }],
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
    this._download(new Blob([out], { type: "model/gltf-binary" }), "flint_flito_mesh.glb");
    this._setStatus(`Exported flint_flito_mesh.glb (${(total / 1024).toFixed(1)} KiB).`);
  }

  _exportPLY() {
    const w = this.wasm;
    const sc = w.fl_splat_count(this.ptr);
    const sF32 = new Float32Array(w.memory.buffer, w.fl_splats_ptr(this.ptr), sc * 10);
    const lines = [
      "ply", "format ascii 1.0", `element vertex ${sc}`,
      "property float x", "property float y", "property float z",
      "property float nx", "property float ny", "property float nz",
      "property uchar red", "property uchar green", "property uchar blue",
      "property float scale_0", "end_header",
    ];
    for (let i = 0; i < sc; i++) {
      const o = i * 10;
      const r = Math.round(Math.max(0, Math.min(255, sF32[o + 6] * 255)));
      const g = Math.round(Math.max(0, Math.min(255, sF32[o + 7] * 255)));
      const b = Math.round(Math.max(0, Math.min(255, sF32[o + 8] * 255)));
      lines.push(`${sF32[o].toFixed(4)} ${sF32[o+1].toFixed(4)} ${sF32[o+2].toFixed(4)} ${sF32[o+3].toFixed(3)} ${sF32[o+4].toFixed(3)} ${sF32[o+5].toFixed(3)} ${r} ${g} ${b} ${sF32[o+9].toFixed(4)}`);
    }
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain" });
    this._download(blob, "flint_flito_3dgs.ply");
    this._setStatus(`Exported flint_flito_3dgs.ply (${sc} 3D Gaussians, ${(blob.size / 1024).toFixed(1)} KiB).`);
  }

  _exportOBJ() {
    const w = this.wasm;
    const vc = w.fl_mesh_vcount(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.fl_mesh_ptr(this.ptr), vc * 10);
    const lines = [`# Exported by Flint FLiTo Pure-Mojo WASM (${PRESET_NAMES[this.presetId]})`];
    for (let i = 0; i < vc; i++) lines.push(`v ${vF32[i * 10].toFixed(4)} ${vF32[i * 10 + 1].toFixed(4)} ${vF32[i * 10 + 2].toFixed(4)}`);
    for (let i = 0; i + 2 < vc; i += 3) lines.push(`f ${i + 1} ${i + 2} ${i + 3}`);
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain" });
    this._download(blob, "flint_flito_mesh.obj");
    this._setStatus(`Exported flint_flito_mesh.obj (${(blob.size / 1024).toFixed(1)} KiB).`);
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
      this.gpu.pitch = Math.max(-1.1, Math.min(1.2, this.gpu.pitch + (e.clientY - ly) * 0.007));
      lx = e.clientX; ly = e.clientY;
    });
    canvas.addEventListener("pointerup", () => { drag = false; });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.gpu.dist = Math.max(2.1, Math.min(8.0, this.gpu.dist + e.deltaY * 0.003));
    }, { passive: false });
  }

  _setStatus(msg) {
    const el = document.getElementById("status-msg");
    if (el) el.textContent = msg;
  }

  _loop(now) {
    if (this.turntable) this.gpu.yaw += 0.0065;

    if (this.animatingGen) {
      const sm = SAMPLERS[this.samplerMode];
      const stepDelay = sm.steps === 1 ? 120 : sm.steps === 4 ? 110 : 55;
      if (now - this.genTimer >= stepDelay) {
        this.genTimer = now;
        this.genStepCur++;
        this.denoiseT = Math.min(1.0, this.genStepCur / sm.steps);
        this.wasm.fl_set_params(this.ptr, this.samplerMode, this.denoiseT, this.splatScale);
        this._syncFromWasm();
        if (this.denoiseT >= 1.0) {
          this.animatingGen = false;
          this._setStatus(`${sm.name} converged in ${sm.steps} step${sm.steps > 1 ? "s" : ""} (${sm.speedup}).`);
        }
      }
    }

    this.gpu.render({
      viewMode: this.viewMode,
      splitNdc: (this.splitPct / 100.0) * 2.0 - 1.0,
      wireframe: this.wireframe,
      time: (now - this.startT) * 0.001,
    });

    this.frames++;
    if (now - this.lastFpsT >= 500) {
      this.fps = Math.round((this.frames * 1000) / (now - this.lastFpsT));
      this.frames = 0; this.lastFpsT = now;
      const el = document.getElementById("hud-fps"); if (el) el.textContent = `${this.fps} FPS`;
    }
    requestAnimationFrame((t) => this._loop(t));
  }
}

const app = new FlintFlitoApp();
window.__flintFlito = app;
app.init().catch((err) => {
  console.error(err);
  const el = document.getElementById("status-msg");
  if (el) el.textContent = `Init error: ${err.message}`;
});
