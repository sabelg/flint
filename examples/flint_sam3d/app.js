// Flint SAM-3D — Pure-Mojo 1.3 WASM Body (MHR) & Objects (MoGe + FlexiCubes) Studio Controller
// Zero Go Server / Zero Three.js / Zero Server Uploads.

import { Sam3dRenderer } from "./sam3d_webgpu.js";

const IMG_W = 160;
const IMG_H = 120;
const IMG_PIX = IMG_W * IMG_H;

const BODY_PRESETS = ["Sprinter Stride", "Ballet Arabesque", "Gymnast Balance"];
const OBJ_PRESETS = ["Espresso Vase", "Lounge Chair", "Vintage Camera"];

const SKELETON_2D_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [2, 5], [5, 6], [6, 7],
  [2, 8], [8, 9], [9, 10],
  [0, 11], [11, 12], [12, 13], [13, 14],
  [0, 15], [15, 16], [16, 17], [17, 18],
];

class FlintSam3dApp {
  constructor() {
    this.wasm = null;
    this.statePtr = 0;
    this.renderer = null;

    this.mode = 0;        // 0=Body (MHR), 1=Objects (FlexiCubes)
    this.presetId = 0;
    this.frameIdx = 0;
    this.playing = true;
    this.lastFrameTs = performance.now();
    this.lastInferMs = 0;

    // 2D Prompt state
    this.bbox = { x0: 0.20, y0: 0.08, x1: 0.80, y1: 0.92 };
    this.brushMode = 1;   // 1=Paint mask, 0=Erase mask
    this.brushRadius = 11;
  }

  async init() {
    this._bindUI();
    this._setStatus("Loading 37.3 KiB Pure-Mojo 1.3 SAM-3D WASM runtime...");

    await this._loadWasm();
    const canvas3d = document.getElementById("viewport-3d");
    this.renderer = new Sam3dRenderer(canvas3d);
    await this.renderer.init();
    this._bindPromptCanvas();

    this.setMode(0, 0);

    const tick = (now) => {
      if (this.mode === 0 && this.playing && now - this.lastFrameTs >= 95) {
        this.lastFrameTs = now;
        this.frameIdx = (this.frameIdx + 1) % 24;
        const t0 = performance.now();
        this.wasm.sam_set_frame(this.statePtr, this.frameIdx);
        this.lastInferMs = performance.now() - t0;
        const slider = document.getElementById("frame-slider");
        if (slider) slider.value = String(this.frameIdx);
        this._syncAll();
      }
      this.renderer.renderFrame();
      const fpsEl = document.getElementById("hud-fps");
      if (fpsEl) fpsEl.textContent = `${this.renderer.fps || 60} FPS`;
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  async _loadWasm() {
    const env = {
      sinf: Math.sin,
      cosf: Math.cos,
      tanf: Math.tan,
      sqrtf: Math.sqrt,
      fabsf: Math.abs,
      fminf: Math.min,
      fmaxf: Math.max,
      fmaf: (a, b, c) => a * b + c,
      floorf: Math.floor,
      ceilf: Math.ceil,
      expf: Math.exp,
      atan2f: Math.atan2,
    };
    const resp = await fetch("./flint_sam3d.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_sam3d.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const stateBytes = this.wasm.sam_state_size();
    const heapBase = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    this.statePtr = (heapBase + 15) & ~15;
    const needed = this.statePtr + stateBytes + 65536;
    if (needed > this.wasm.memory.buffer.byteLength) {
      this.wasm.memory.grow(Math.ceil((needed - this.wasm.memory.buffer.byteLength) / 65536));
    }
  }

  setMode(mode, presetId = 0) {
    this.mode = mode;
    this.presetId = presetId;
    this.frameIdx = 0;
    this.bbox = { x0: 0.20, y0: 0.08, x1: 0.80, y1: 0.92 };

    const t0 = performance.now();
    this.wasm.sam_init(this.statePtr, mode, presetId);
    this.lastInferMs = performance.now() - t0;

    this.renderer.resetCamera(mode);
    document.querySelectorAll("[data-mode]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.mode) === mode);
    });
    document.getElementById("sec-body-controls")?.classList.toggle("hidden", mode !== 0);
    document.getElementById("sec-obj-controls")?.classList.toggle("hidden", mode !== 1);
    document.getElementById("prompt-hint").textContent = mode === 0
      ? "Drag on 2D photo to draw/adjust Bounding Box prompt · Live 22-joint MHR projection"
      : "Paint directly on 2D photo with Brush/Eraser · Instant MoGe + FlexiCubes 3D rebuild";

    this._renderPresetButtons();
    this._syncAll();
    this._setStatus(
      mode === 0
        ? `SAM 3D Body (${BODY_PRESETS[presetId] || "Local Photo"}) · 22-joint MHR skeleton + 24-frame video tracking.`
        : `SAM 3D Objects (${OBJ_PRESETS[presetId] || "Local Photo"}) · Paint or erase mask to sculpt 3D FlexiCubes geometry.`
    );
  }

  _renderPresetButtons() {
    const box = document.getElementById("preset-list");
    if (!box) return;
    box.innerHTML = "";
    const list = this.mode === 0 ? BODY_PRESETS : OBJ_PRESETS;
    list.forEach((name, idx) => {
      const btn = document.createElement("button");
      btn.textContent = name;
      btn.className = idx === this.presetId ? "active" : "";
      btn.addEventListener("click", () => this.setMode(this.mode, idx));
      box.appendChild(btn);
    });
  }

  async handlePhotoUpload(file) {
    if (!file) return;
    const bmp = await createImageBitmap(file);
    const off = document.createElement("canvas");
    off.width = IMG_W;
    off.height = IMG_H;
    const ctx = off.getContext("2d", { willReadFrequently: true });
    const sc = Math.max(IMG_W / bmp.width, IMG_H / bmp.height);
    const dw = bmp.width * sc, dh = bmp.height * sc;
    ctx.drawImage(bmp, (IMG_W - dw) * 0.5, (IMG_H - dh) * 0.5, dw, dh);
    bmp.close();

    const rgba = ctx.getImageData(0, 0, IMG_W, IMG_H).data;
    const dst = new Uint8Array(this.wasm.memory.buffer, this.wasm.sam_photo_ptr(this.statePtr), IMG_PIX * 4);
    dst.set(rgba);

    this.presetId = 3;
    const t0 = performance.now();
    this.wasm.sam_init(this.statePtr, this.mode, 3);
    this.lastInferMs = performance.now() - t0;
    this._renderPresetButtons();
    this._syncAll();
    this._setStatus(`Loaded local photo "${file.name}" in browser WASM memory (0 bytes uploaded).`);
  }

  _syncAll() {
    const buf = this.wasm.memory.buffer;
    const vCnt = this.wasm.sam_get_vert_count(this.statePtr);
    const iCnt = this.wasm.sam_get_idx_count(this.statePtr);
    const lCnt = this.wasm.sam_get_line_count(this.statePtr);

    const verts = new Float32Array(buf, this.wasm.sam_verts_ptr(this.statePtr), Math.max(1, vCnt) * 10);
    const indices = new Uint32Array(buf, this.wasm.sam_indices_ptr(this.statePtr), Math.max(1, iCnt));
    const lines = new Float32Array(buf, this.wasm.sam_lines_ptr(this.statePtr), Math.max(1, lCnt) * 6);
    this.renderer.uploadGeometry(verts, vCnt, indices, iCnt, lines, lCnt);

    this._draw2DPromptCanvas();

    const iou = this.wasm.sam_get_iou(this.statePtr);
    const conf = this.wasm.sam_get_confidence(this.statePtr);
    const mpix = this.wasm.sam_get_mask_pixels(this.statePtr);
    const camDist = this.wasm.sam_get_cam_dist(this.statePtr);

    const set = (id, t) => { const el = document.getElementById(id); if (el) el.textContent = t; };
    set("stat-geom", `${vCnt.toLocaleString()} verts · ${Math.round(iCnt / 3).toLocaleString()} tris`);
    set("stat-metric-k", this.mode === 0 ? "Pose Confidence" : "Silhouette IoU");
    set("stat-metric-v", this.mode === 0 ? `${(conf * 100).toFixed(1)}% (22 MHR joints)` : `${(iou * 100).toFixed(2)}% (${mpix} px)`);
    set("stat-extra-k", this.mode === 0 ? "Video Frame / Cam" : "Geometry Pipeline");
    set("stat-extra-v", this.mode === 0 ? `F${this.frameIdx + 1}/24 · z=${camDist.toFixed(2)}m` : "MoGe + FlexiCubes");
    set("stat-latency", `${this.lastInferMs.toFixed(2)} ms (WASM)`);
    set("frame-lbl", `Frame ${this.frameIdx + 1} / 24`);

    set("hud-mode", this.mode === 0 ? "SAM 3D Body · MHR Mesh" : "SAM 3D Objects · FlexiCubes");
    set("hud-geom", `${Math.round(iCnt / 3).toLocaleString()} tris`);
    set("hud-score", this.mode === 0 ? `MHR ${(conf * 100).toFixed(1)}%` : `IoU ${(iou * 100).toFixed(1)}%`);
    set("hud-ms", `${this.lastInferMs.toFixed(2)} ms`);
  }

  _draw2DPromptCanvas() {
    const canvas = document.getElementById("prompt-2d");
    if (!canvas) return;
    const W = 320, H = 240;
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W; canvas.height = H;
    }
    const ctx = canvas.getContext("2d");
    const buf = this.wasm.memory.buffer;
    const photo = new Uint8Array(buf, this.wasm.sam_photo_ptr(this.statePtr), IMG_PIX * 4);

    // Draw 160x120 photo cleanly upscaled
    const tmp = document.createElement("canvas");
    tmp.width = IMG_W; tmp.height = IMG_H;
    const tctx = tmp.getContext("2d");
    const imgData = new ImageData(new Uint8ClampedArray(photo), IMG_W, IMG_H);

    // In Objects mode, composite translucent emerald mask directly over photo pixels
    if (this.mode === 1) {
      const mask = new Uint8Array(buf, this.wasm.sam_mask_ptr(this.statePtr), IMG_PIX);
      const d = imgData.data;
      for (let i = 0; i < IMG_PIX; i++) {
        if (mask[i] > 127) {
          d[i * 4 + 0] = Math.min(255, Math.round(d[i * 4 + 0] * 0.62 + 30));
          d[i * 4 + 1] = Math.min(255, Math.round(d[i * 4 + 1] * 0.62 + 95));
          d[i * 4 + 2] = Math.min(255, Math.round(d[i * 4 + 2] * 0.62 + 65));
        }
      }
    }
    tctx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(tmp, 0, 0, W, H);

    if (this.mode === 0) {
      // Draw projected 22-joint 2D MHR skeleton
      const j2d = new Float32Array(buf, this.wasm.sam_joints_2d_ptr(this.statePtr), 22 * 2);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.90)";
      ctx.lineWidth = 2;
      for (const [a, b] of SKELETON_2D_EDGES) {
        ctx.beginPath();
        ctx.moveTo(j2d[a * 2] * W, j2d[a * 2 + 1] * H);
        ctx.lineTo(j2d[b * 2] * W, j2d[b * 2 + 1] * H);
        ctx.stroke();
      }
      ctx.fillStyle = "#fbbf24";
      for (let j = 0; j < 19; j++) {
        ctx.beginPath();
        ctx.arc(j2d[j * 2] * W, j2d[j * 2 + 1] * H, 2.8, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw interactive Bounding Box prompt
      const bx = this.bbox.x0 * W, by = this.bbox.y0 * H;
      const bw = (this.bbox.x1 - this.bbox.x0) * W, bh = (this.bbox.y1 - this.bbox.y0) * H;
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(bx, by, bw, bh);
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(251, 191, 36, 0.92)";
      ctx.fillRect(bx, Math.max(0, by - 16), 92, 16);
      ctx.fillStyle = "#0b1017";
      ctx.font = "700 10px Inter, system-ui, sans-serif";
      ctx.fillText("MHR BBox Prompt", bx + 4, Math.max(11, by - 4));
    }
  }

  _bindPromptCanvas() {
    const canvas = document.getElementById("prompt-2d");
    if (!canvas) return;
    let dragging = false;
    let startU = 0, startV = 0;

    const getUV = (e) => {
      const r = canvas.getBoundingClientRect();
      return [
        Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width))),
        Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(1, r.height))),
      ];
    };

    const applyPaint = (u, v) => {
      const t0 = performance.now();
      this.wasm.sam_paint_mask(this.statePtr, u, v, this.brushRadius, this.brushMode);
      this.lastInferMs = performance.now() - t0;
      this._syncAll();
    };

    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      dragging = true;
      const [u, v] = getUV(e);
      startU = u; startV = v;
      if (this.mode === 1) applyPaint(u, v);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const [u, v] = getUV(e);
      if (this.mode === 0) {
        this.bbox = {
          x0: Math.min(startU, u),
          y0: Math.min(startV, v),
          x1: Math.max(startU, u),
          y1: Math.max(startV, v),
        };
        if (this.bbox.x1 - this.bbox.x0 > 0.05 && this.bbox.y1 - this.bbox.y0 > 0.08) {
          const t0 = performance.now();
          this.wasm.sam_set_bbox(this.statePtr, this.bbox.x0, this.bbox.y0, this.bbox.x1, this.bbox.y1);
          this.lastInferMs = performance.now() - t0;
          this._syncAll();
        }
      } else {
        applyPaint(u, v);
      }
    });
    const end = () => { dragging = false; };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
  }

  exportOBJ() {
    const vCnt = this.wasm.sam_get_vert_count(this.statePtr);
    const iCnt = this.wasm.sam_get_idx_count(this.statePtr);
    if (vCnt === 0 || iCnt === 0) return;
    const verts = new Float32Array(this.wasm.memory.buffer, this.wasm.sam_verts_ptr(this.statePtr), vCnt * 10);
    const idx = new Uint32Array(this.wasm.memory.buffer, this.wasm.sam_indices_ptr(this.statePtr), iCnt);
    const lines = ["# Flint SAM-3D Mesh Export (Wavefront OBJ)"];
    for (let i = 0; i < vCnt; i++) {
      const o = i * 10;
      lines.push(`v ${verts[o].toFixed(4)} ${verts[o + 1].toFixed(4)} ${verts[o + 2].toFixed(4)} ${verts[o + 6].toFixed(3)} ${verts[o + 7].toFixed(3)} ${verts[o + 8].toFixed(3)}`);
    }
    for (let t = 0; t < iCnt; t += 3) {
      lines.push(`f ${idx[t] + 1} ${idx[t + 1] + 1} ${idx[t + 2] + 1}`);
    }
    this._download(new Blob([lines.join("\n")], { type: "text/plain" }), this.mode === 0 ? "flint_sam3d_body.obj" : "flint_sam3d_object.obj");
  }

  exportGLB() {
    const vCnt = this.wasm.sam_get_vert_count(this.statePtr);
    const iCnt = this.wasm.sam_get_idx_count(this.statePtr);
    if (vCnt === 0 || iCnt === 0) return;
    const verts = new Float32Array(this.wasm.memory.buffer, this.wasm.sam_verts_ptr(this.statePtr), vCnt * 10);
    const idx = new Uint32Array(this.wasm.memory.buffer, this.wasm.sam_indices_ptr(this.statePtr), iCnt);

    const pos = new Float32Array(vCnt * 3);
    const nrm = new Float32Array(vCnt * 3);
    const col = new Float32Array(vCnt * 3);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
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
      asset: { version: "2.0", generator: "Flint SAM-3D Pure-Mojo WASM" },
      scene: 0,
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0, name: this.mode === 0 ? "FlintSam3dBodyMHR" : "FlintSam3dObjectFlexiCubes" }],
      meshes: [{
        primitives: [{
          mode: 4, // TRIANGLES
          attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 },
          indices: 3,
        }],
      }],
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
    const dv = new DataView(out);
    const u8 = new Uint8Array(out);

    dv.setUint32(0, 0x46546c67, true);
    dv.setUint32(4, 2, true);
    dv.setUint32(8, total, true);
    dv.setUint32(12, jsonLen, true);
    dv.setUint32(16, 0x4e4f534a, true);
    u8.set(jsonRaw, 20);
    for (let i = 0; i < jsonPad; i++) u8[20 + jsonRaw.byteLength + i] = 0x20;

    const bo = 20 + jsonLen;
    dv.setUint32(bo, binLen, true);
    dv.setUint32(bo + 4, 0x004e4942, true);
    u8.set(new Uint8Array(pos.buffer), bo + 8);
    u8.set(new Uint8Array(nrm.buffer), bo + 8 + posB);
    u8.set(new Uint8Array(col.buffer), bo + 8 + posB + nrmB);
    u8.set(new Uint8Array(idx.buffer, idx.byteOffset, idxB), bo + 8 + posB + nrmB + colB);

    this._download(new Blob([out], { type: "model/gltf-binary" }), this.mode === 0 ? "flint_sam3d_body.glb" : "flint_sam3d_object.glb");
  }

  _download(blob, name) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    this._setStatus(`Exported ${name} (${(blob.size / 1024).toFixed(1)} KiB) directly from WASM memory.`);
  }

  _bindUI() {
    document.querySelectorAll("[data-mode]").forEach((b) => {
      b.addEventListener("click", () => this.setMode(Number(b.dataset.mode), 0));
    });

    const upload = document.getElementById("photo-upload");
    document.getElementById("btn-upload")?.addEventListener("click", () => upload?.click());
    upload?.addEventListener("change", (e) => {
      if (e.target.files?.[0]) this.handlePhotoUpload(e.target.files[0]);
    });

    document.getElementById("btn-play")?.addEventListener("click", () => {
      this.playing = !this.playing;
      const b = document.getElementById("btn-play");
      if (b) b.textContent = this.playing ? "Pause Video" : "Play Video";
    });
    document.getElementById("frame-slider")?.addEventListener("input", (e) => {
      this.playing = false;
      const b = document.getElementById("btn-play");
      if (b) b.textContent = "Play Video";
      this.frameIdx = Number(e.target.value);
      const t0 = performance.now();
      this.wasm.sam_set_frame(this.statePtr, this.frameIdx);
      this.lastInferMs = performance.now() - t0;
      this._syncAll();
    });
    document.getElementById("chk-ema")?.addEventListener("change", (e) => {
      this.wasm.sam_set_ema(this.statePtr, e.target.checked ? 1 : 0);
    });

    document.getElementById("btn-brush")?.addEventListener("click", () => {
      this.brushMode = 1;
      document.getElementById("btn-brush")?.classList.add("active");
      document.getElementById("btn-eraser")?.classList.remove("active");
    });
    document.getElementById("btn-eraser")?.addEventListener("click", () => {
      this.brushMode = 0;
      document.getElementById("btn-eraser")?.classList.add("active");
      document.getElementById("btn-brush")?.classList.remove("active");
    });
    document.getElementById("btn-clear-mask")?.addEventListener("click", () => {
      this.wasm.sam_clear_mask(this.statePtr);
      this._syncAll();
    });
    document.getElementById("btn-automask")?.addEventListener("click", () => {
      this.setMode(1, this.presetId);
    });
    document.getElementById("depth-slider")?.addEventListener("input", (e) => {
      const v = Number(e.target.value);
      const lbl = document.getElementById("depth-val");
      if (lbl) lbl.textContent = `${v.toFixed(2)}×`;
      const t0 = performance.now();
      this.wasm.sam_set_depth_scale(this.statePtr, v);
      this.lastInferMs = performance.now() - t0;
      this._syncAll();
    });

    // 3D viewport display controls
    document.querySelectorAll("[data-shade]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.renderer.shadeMode = Number(btn.dataset.shade);
        document.querySelectorAll("[data-shade]").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });
    document.getElementById("chk-skel")?.addEventListener("change", (e) => { this.renderer.showSkeleton = e.target.checked; });
    document.getElementById("chk-wire")?.addEventListener("change", (e) => {
      this.renderer.showWire = e.target.checked;
      this._syncAll();
    });
    document.getElementById("chk-turntable")?.addEventListener("change", (e) => { this.renderer.turntable = e.target.checked; });

    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this.exportGLB());
    document.getElementById("btn-exp-obj")?.addEventListener("click", () => this.exportOBJ());
  }

  _setStatus(msg) {
    const el = document.getElementById("status-bar");
    if (el) el.textContent = msg;
  }
}

const app = new FlintSam3dApp();
window.__flintSam3d = app;
app.init().catch((err) => {
  console.error("[Flint SAM-3D Init Failed]", err);
  const el = document.getElementById("status-bar");
  if (el) el.textContent = `Init Error: ${err.message}`;
});
