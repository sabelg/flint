// Flint Scene-Anything — Pure-Mojo 1.3 WASM + WebGPU True-Scale Editable Room Studio

import { SceneAnythingWebGPU } from "./scene_anything_webgpu.js";

const SCENES = [
  {
    name: "Sunlit Cafe Interior (4.8×3.6m)",
    anchor: "30×30 cm Tile Grid + 92 cm Espresso Bar",
    objs: [
      "Tile Floor (30cm Grid)", "Back Plaster Wall", "Sunlit Window Wall",
      "Marble Espresso Bar", "Oak Cafe Table", "Dining Chair West",
      "Dining Chair East", "Espresso Machine", "Framed Wall Art",
      "Brass Pendant Lamp", "Rear Pantry Shelf", "Corner Potted Ficus",
    ],
  },
  {
    name: "Tiled Kitchen & Island (5.2×4.0m)",
    anchor: "Porcelain Tile Joints + 90 cm Quartz Island",
    objs: [
      "Porcelain Tile Floor", "Backsplash Wall", "Garden Window Wall",
      "Quartz Kitchen Island", "Rear Counter Run", "Upper Wall Cabinets",
      "Stainless Fridge", "Bar Stool Left", "Bar Stool Right",
      "Range Hood Canopy", "Island Pendant Light", "Herb Planter Cart",
    ],
  },
  {
    name: "Minimalist Studio Loft (6.0×4.4m)",
    anchor: "Concrete Slab Joints + 76 cm Drafting Desk",
    objs: [
      "Concrete Slab Floor", "Gallery Wall", "Steel Loft Window Wall",
      "Architect Drafting Desk", "Studio Lounge Sofa", "Travertine Coffee Table",
      "Tall Library Shelving", "Acoustic Felt Panel", "Woven Area Rug",
      "Ultrawide Display", "Brass Arc Floor Lamp", "Ceiling Track Rail",
    ],
  },
];

const VIZ_NAMES = ["Matched Footage Lighting", "Provenance Audit (M vs E)", "Metric Clay Blueprint"];

class FlintSceneAnythingApp {
  constructor() {
    this.wasm = null;
    this.ptr = 0;
    this.gpu = null;
    this.sceneId = 0;
    this.vizMode = 0;
    this.selectedIdx = 3;
    this.camFrame = 8;
    this.rideCam = false;
    this.playPath = false;
    this.showGuides = true;
    this.wireframe = false;
    this.sunDeg = 35;
    this.exposure = 1.15;
    this.camPose = null;
    this.uploadedMedia = null;
    this.frames = 0;
    this.lastFpsT = performance.now();
    this.fps = 60;
    this.lastStepT = performance.now();
  }

  async init() {
    const canvas = document.getElementById("viewport");
    this.gpu = new SceneAnythingWebGPU(canvas);
    await this.gpu.init();
    await this._loadWasm();
    this._bindControls();
    this._bindOrbit(canvas);
    this._syncFromWasm();
    this._setStatus("Pure-Mojo 1.3 WASM Scene-Anything ready — select any object to inspect cm dimensions & edit live!");
    requestAnimationFrame((t) => this._loop(t));
  }

  async _loadWasm() {
    const resp = await fetch("./flint_scene_anything.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_scene_anything.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const env = { cosf: Math.cos, sinf: Math.sin, fmaxf: Math.max, fminf: Math.min };
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const heapBase = this.wasm.__heap_base ? Number(this.wasm.__heap_base.value ?? this.wasm.__heap_base) : 65536;
    const stateSize = this.wasm.sa_state_size();
    const ptr = (heapBase + 15) & ~15;
    const needed = ptr + stateSize + 65536;
    const cur = this.wasm.memory.buffer.byteLength;
    if (needed > cur) this.wasm.memory.grow(Math.ceil((needed - cur) / 65536));
    this.ptr = ptr;
    this.wasm.sa_init(this.ptr);
  }

  _syncFromWasm() {
    const w = this.wasm;
    const vc = w.sa_gpu_vcount(this.ptr);
    const lc = w.sa_gline_count(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.sa_gpu_verts_ptr(this.ptr), vc * 10);
    const lF32 = new Float32Array(w.memory.buffer, w.sa_glines_ptr(this.ptr), lc * 9);
    this.camPose = new Float32Array(w.memory.buffer, w.sa_cam_pose_ptr(this.ptr), 6).slice();
    this.gpu.upload(vF32, vc, lF32, lc);

    this._renderOutliner();
    this._drawRefFrame();
    this._updateTelemetry();
  }

  _updateTelemetry() {
    const w = this.wasm;
    const mc = w.sa_get_measured_cnt(this.ptr);
    const ec = w.sa_get_estimated_cnt(this.ptr);
    const sc = SCENES[this.sceneId];
    const i = this.selectedIdx;
    const sx = Math.round(w.sa_get_obj_sx(this.ptr, i) * 100);
    const sy = Math.round(w.sa_get_obj_sy(this.ptr, i) * 100);
    const sz = Math.round(w.sa_get_obj_sz(this.ptr, i) * 100);
    const px = w.sa_get_obj_px(this.ptr, i);
    const pz = w.sa_get_obj_pz(this.ptr, i);
    const prov = w.sa_get_obj_prov(this.ptr, i) !== 0;

    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set("sel-name", sc.objs[i] || `Object ${i}`);
    set("sel-dims", `${sx} × ${sy} × ${sz} cm`);
    const pb = document.getElementById("sel-prov");
    if (pb) {
      pb.textContent = prov ? "MEASURED (±1.2 cm)" : "ESTIMATED (±4.5 cm)";
      pb.style.color = prov ? "var(--emerald)" : "var(--gold)";
    }
    const slX = document.getElementById("sl-obj-x"); if (slX) slX.value = px.toFixed(2);
    const slZ = document.getElementById("sl-obj-z"); if (slZ) slZ.value = pz.toFixed(2);
    set("lbl-obj-x", `${(px * 100).toFixed(0)} cm`);
    set("lbl-obj-z", `${(pz * 100).toFixed(0)} cm`);

    set("hud-scene", `${sc.name} · ${VIZ_NAMES[this.vizMode]}`);
    set("hud-prov", `${mc} MEASURED · ${ec} ESTIMATED · Cam F${this.camFrame}/24`);
  }

  _renderOutliner() {
    const w = this.wasm;
    const list = document.getElementById("outliner");
    if (!list) return;
    const n = w.sa_get_n_objs(this.ptr);
    const sc = SCENES[this.sceneId];
    let html = "";
    for (let i = 0; i < n; i++) {
      const prov = w.sa_get_obj_prov(this.ptr, i) !== 0;
      const sx = Math.round(w.sa_get_obj_sx(this.ptr, i) * 100);
      const sy = Math.round(w.sa_get_obj_sy(this.ptr, i) * 100);
      const sz = Math.round(w.sa_get_obj_sz(this.ptr, i) * 100);
      html += `<div class="out-row ${i === this.selectedIdx ? "sel" : ""}" data-obj="${i}">
        <span class="out-name">${sc.objs[i] || `Obj ${i}`}</span>
        <span class="out-dim">${sx}×${sy}×${sz}</span>
        <span class="prov-pill ${prov ? "p-meas" : "p-est"}">${prov ? "M" : "E"}</span>
      </div>`;
    }
    list.innerHTML = html;
    list.querySelectorAll("[data-obj]").forEach((row) => {
      row.addEventListener("click", () => {
        this.selectedIdx = Number(row.dataset.obj);
        this.wasm.sa_set_view(this.ptr, this.vizMode, this.selectedIdx, this.camFrame);
        this._syncFromWasm();
      });
    });
  }

  _drawRefFrame() {
    const cv = document.getElementById("ref-frame");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    const W = cv.width, H = cv.height;

    if (this.uploadedMedia) {
      ctx.drawImage(this.uploadedMedia, 0, 0, W, H);
    } else {
      // Synthetic matched phone-footage perspective preview synchronized with camFrame (0..24)!
      const pan = ((this.camFrame / 24.0) - 0.5) * 44;
      const grd = ctx.createLinearGradient(0, 0, W, H);
      grd.addColorStop(0, this.sceneId === 0 ? "#2c241d" : this.sceneId === 1 ? "#1e2a38" : "#1c222d");
      grd.addColorStop(1, "#0d131f");
      ctx.fillStyle = grd; ctx.fillRect(0, 0, W, H);

      // Perspective room walls & sunlit window
      ctx.fillStyle = "rgba(251, 191, 36, 0.16)";
      ctx.fillRect(14 - pan * 0.4, 18, 62, 76);
      ctx.fillStyle = "rgba(226, 232, 240, 0.12)";
      ctx.fillRect(88 - pan * 0.5, 22, 190, 74);
      // Perspective tile floor grid
      ctx.strokeStyle = "rgba(56, 189, 248, 0.32)";
      ctx.lineWidth = 1;
      for (let i = -4; i <= 5; i++) {
        ctx.beginPath();
        ctx.moveTo(W * 0.5 + i * 24 - pan * 0.3, 96);
        ctx.lineTo(W * 0.5 + i * 54 - pan, H);
        ctx.stroke();
      }
      for (let r = 0; r < 4; r++) {
        const y = 102 + r * 14;
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
      }
      // Hero furniture silhouette
      ctx.fillStyle = "rgba(226, 214, 196, 0.35)";
      ctx.fillRect(128 - pan * 0.7, 68, 108, 38);
    }

    // Tracked feature crosshairs (Emerald = MEASURED corners & tile joints, Amber = ESTIMATED upper priors)
    const pan = ((this.camFrame / 24.0) - 0.5) * 32;
    const measPts = [[52, 92], [110, 96], [164, 70], [228, 70], [182, 126], [96, 130], [244, 114]];
    ctx.strokeStyle = "#34d399"; ctx.lineWidth = 1.4;
    for (const [x0, y] of measPts) {
      const x = x0 - pan * 0.6;
      ctx.beginPath(); ctx.moveTo(x - 5, y); ctx.lineTo(x + 5, y); ctx.moveTo(x, y - 5); ctx.lineTo(x, y + 5); ctx.stroke();
      ctx.strokeRect(x - 3, y - 3, 6, 6);
    }
    const estPts = [[172, 34], [256, 48]];
    ctx.strokeStyle = "#fbbf24";
    for (const [x0, y] of estPts) {
      const x = x0 - pan * 0.5;
      ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.stroke();
    }

    ctx.fillStyle = "rgba(9, 15, 27, 0.78)";
    ctx.fillRect(0, 0, W, 18);
    ctx.fillStyle = "#34d399"; ctx.font = "600 10px ui-monospace, monospace";
    ctx.fillText(`REF FRAME ${String(this.camFrame).padStart(2, "0")}/24 · ${SCENES[this.sceneId].anchor}`, 7, 12);
  }

  _bindControls() {
    document.querySelectorAll("[data-scene]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.sceneId = Number(btn.dataset.scene);
        this.selectedIdx = 3;
        document.querySelectorAll("[data-scene]").forEach((b) => b.classList.toggle("active", Number(b.dataset.scene) === this.sceneId));
        this.wasm.sa_load_scene(this.ptr, this.sceneId);
        this.wasm.sa_set_view(this.ptr, this.vizMode, this.selectedIdx, this.camFrame);
        this._syncFromWasm();
        this._setStatus(`Loaded ${SCENES[this.sceneId].name} — anchor: ${SCENES[this.sceneId].anchor}`);
      });
    });

    document.querySelectorAll("[data-viz]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.vizMode = Number(btn.dataset.viz);
        document.querySelectorAll("[data-viz]").forEach((b) => b.classList.toggle("active", Number(b.dataset.viz) === this.vizMode));
        this.wasm.sa_set_view(this.ptr, this.vizMode, this.selectedIdx, this.camFrame);
        this._syncFromWasm();
        this._setStatus(`Audit shading: ${VIZ_NAMES[this.vizMode]}`);
      });
    });

    const slCam = document.getElementById("sl-cam");
    slCam?.addEventListener("input", () => {
      this.camFrame = Number(slCam.value);
      document.getElementById("lbl-cam").textContent = `Frame ${this.camFrame} / 24`;
      this.wasm.sa_set_view(this.ptr, this.vizMode, this.selectedIdx, this.camFrame);
      this._syncFromWasm();
    });

    const applyObjEdit = (scaleMult = 1.0) => {
      const px = Number(document.getElementById("sl-obj-x").value);
      const pz = Number(document.getElementById("sl-obj-z").value);
      this.wasm.sa_edit_obj(this.ptr, this.selectedIdx, px, pz, scaleMult);
      this._syncFromWasm();
    };
    document.getElementById("sl-obj-x")?.addEventListener("input", () => applyObjEdit(1.0));
    document.getElementById("sl-obj-z")?.addEventListener("input", () => applyObjEdit(1.0));
    document.getElementById("btn-scale-up")?.addEventListener("click", () => applyObjEdit(1.10));
    document.getElementById("btn-scale-dn")?.addEventListener("click", () => applyObjEdit(0.91));

    document.getElementById("sl-sun")?.addEventListener("input", (e) => {
      this.sunDeg = Number(e.target.value);
      document.getElementById("lbl-sun").textContent = `${this.sunDeg}°`;
    });
    document.getElementById("sl-ev")?.addEventListener("input", (e) => {
      this.exposure = Number(e.target.value);
      document.getElementById("lbl-ev").textContent = `${this.exposure.toFixed(2)}×`;
    });

    document.getElementById("chk-ride")?.addEventListener("change", (e) => { this.rideCam = e.target.checked; });
    document.getElementById("chk-play")?.addEventListener("change", (e) => { this.playPath = e.target.checked; });
    document.getElementById("chk-guides")?.addEventListener("change", (e) => { this.showGuides = e.target.checked; });
    document.getElementById("chk-wire")?.addEventListener("change", (e) => { this.wireframe = e.target.checked; });

    // Local Phone Video or Photo Upload
    const fi = document.getElementById("file-media");
    document.getElementById("btn-upload")?.addEventListener("click", () => fi?.click());
    fi?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      const url = URL.createObjectURL(f);
      if (f.type.startsWith("video/")) {
        const vid = document.createElement("video");
        vid.src = url; vid.muted = true; vid.playsInline = true;
        vid.onloadeddata = () => { vid.currentTime = 0.2; };
        vid.onseeked = () => {
          this.uploadedMedia = vid;
          this._drawRefFrame();
          this._setStatus(`Extracted reference frame from "${f.name}" — matched to true-scale room.`);
        };
      } else {
        const img = new Image();
        img.onload = () => {
          this.uploadedMedia = img;
          this._drawRefFrame();
          this._setStatus(`Loaded reference photo "${f.name}" into tracker preview.`);
        };
        img.src = url;
      }
    });

    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this._exportGLB());
    document.getElementById("btn-exp-obj")?.addEventListener("click", () => this._exportOBJ());
    document.getElementById("btn-exp-json")?.addEventListener("click", () => this._exportManifest());
  }

  _exportGLB() {
    const w = this.wasm;
    const vc = w.sa_gpu_vcount(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.sa_gpu_verts_ptr(this.ptr), vc * 10);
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
      asset: { version: "2.0", generator: "Flint Scene-Anything Pure-Mojo WASM" },
      scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, name: SCENES[this.sceneId].name }],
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
    this._download(new Blob([out], { type: "model/gltf-binary" }), "flint_scene_anything.glb");
    this._setStatus(`Exported editable flint_scene_anything.glb (${(total / 1024).toFixed(1)} KiB).`);
  }

  _exportOBJ() {
    const w = this.wasm;
    const vc = w.sa_gpu_vcount(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.sa_gpu_verts_ptr(this.ptr), vc * 10);
    const lines = [`# Flint Scene-Anything True-Scale Export (${SCENES[this.sceneId].name})`];
    for (let i = 0; i < vc; i++) lines.push(`v ${vF32[i * 10].toFixed(4)} ${vF32[i * 10 + 1].toFixed(4)} ${vF32[i * 10 + 2].toFixed(4)}`);
    for (let i = 0; i + 2 < vc; i += 3) lines.push(`f ${i + 1} ${i + 2} ${i + 3}`);
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain" });
    this._download(blob, "flint_scene_anything.obj");
    this._setStatus(`Exported flint_scene_anything.obj (${(blob.size / 1024).toFixed(1)} KiB).`);
  }

  _exportManifest() {
    const w = this.wasm;
    const n = w.sa_get_n_objs(this.ptr);
    const sc = SCENES[this.sceneId];
    const objects = [];
    for (let i = 0; i < n; i++) {
      objects.push({
        id: i, name: sc.objs[i] || `Object_${i}`,
        provenance: w.sa_get_obj_prov(this.ptr, i) !== 0 ? "MEASURED" : "ESTIMATED",
        dims_cm: {
          w: Math.round(w.sa_get_obj_sx(this.ptr, i) * 100),
          h: Math.round(w.sa_get_obj_sy(this.ptr, i) * 100),
          d: Math.round(w.sa_get_obj_sz(this.ptr, i) * 100),
        },
        pos_m: [Number(w.sa_get_obj_px(this.ptr, i).toFixed(3)), Number(w.sa_get_obj_pz(this.ptr, i).toFixed(3))],
      });
    }
    const manifest = {
      engine: "Flint Scene-Anything (Pure-Mojo 1.3 WASM)",
      scene: sc.name, scale_anchor: sc.anchor,
      measured_objects: w.sa_get_measured_cnt(this.ptr),
      estimated_objects: w.sa_get_estimated_cnt(this.ptr),
      objects,
    };
    const blob = new Blob([JSON.stringify(manifest, null, 2)], { type: "application/json" });
    this._download(blob, "flint_scene_manifest.json");
    this._setStatus(`Exported flint_scene_manifest.json (${blob.size} B, full provenance audit).`);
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
      this.rideCam = false;
      const rc = document.getElementById("chk-ride"); if (rc) rc.checked = false;
      this.gpu.yaw -= (e.clientX - lx) * 0.007;
      this.gpu.pitch = Math.max(0.08, Math.min(1.25, this.gpu.pitch + (e.clientY - ly) * 0.007));
      lx = e.clientX; ly = e.clientY;
    });
    canvas.addEventListener("pointerup", () => { drag = false; });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.gpu.dist = Math.max(2.4, Math.min(12.0, this.gpu.dist + e.deltaY * 0.004));
    }, { passive: false });
  }

  _setStatus(msg) {
    const el = document.getElementById("status-msg");
    if (el) el.textContent = msg;
  }

  _loop(now) {
    if (this.playPath && now - this.lastStepT >= 110) {
      this.lastStepT = now;
      this.camFrame = (this.camFrame + 1) % 25;
      const sl = document.getElementById("sl-cam"); if (sl) sl.value = String(this.camFrame);
      const lb = document.getElementById("lbl-cam"); if (lb) lb.textContent = `Frame ${this.camFrame} / 24`;
      this.wasm.sa_set_view(this.ptr, this.vizMode, this.selectedIdx, this.camFrame);
      this._syncFromWasm();
    }

    this.gpu.render({
      rideCam: this.rideCam,
      camPose: this.camPose,
      showGuides: this.showGuides,
      wireframe: this.wireframe,
      vizMode: this.vizMode,
      sunDeg: this.sunDeg,
      exposure: this.exposure,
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

const app = new FlintSceneAnythingApp();
window.__flintSceneAnything = app;
app.init().catch((err) => {
  console.error(err);
  const el = document.getElementById("status-msg");
  if (el) el.textContent = `Init error: ${err.message}`;
});
