// Flint MeshOpt — Pure-Mojo 1.3 WASM + WebGPU Geometry Optimizer & Meshlet Inspector

import { MeshOptWebGPU } from "./meshopt_webgpu.js";

const PRESET_NAMES = ["Torus Knot", "Sculpted Bust", "Helical Gear", "Geodesic Dome", "Custom Upload"];
const VIZ_NAMES = ["Lit Studio PBR", "Meshlet Clusters", "Normal-Cone Culling", "Vertex Fetch Heatmap", "Overdraw Heatmap"];

class FlintMeshOptApp {
  constructor() {
    this.wasm = null;
    this.ptr = 0;
    this.gpu = null;
    this.presetId = 0;
    this.vizMode = 1; // Meshlet Clusters default
    this.optCache = true;
    this.optFetch = true;
    this.optOverdraw = true;
    this.lodPct = 100;
    this.wireframe = false;
    this.hideCulled = false;
    this.turntable = false;
    this.autoSweepCam = false;
    this.vcamYaw = 0.65;
    this.vcamPitch = 0.32;
    this.vcamDist = 3.8;
    this.frames = 0;
    this.lastFpsT = performance.now();
    this.fps = 60;
    this.startT = performance.now();
  }

  async init() {
    const canvas = document.getElementById("viewport");
    this.gpu = new MeshOptWebGPU(canvas);
    await this.gpu.init();

    await this._loadWasm();
    this._bindControls();
    this._bindOrbit(canvas);
    this._syncFromWasm();
    this._setStatus("Pure-Mojo 1.3 WASM MeshOpt ready — drop any .obj or .glb file to optimize live.");
    requestAnimationFrame((t) => this._loop(t));
  }

  async _loadWasm() {
    const resp = await fetch("./flint_meshopt.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_meshopt.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const env = {
      cosf: Math.cos, sinf: Math.sin, fmaxf: Math.max, fminf: Math.min,
      sqrtf: Math.sqrt, fabsf: Math.abs, cos: Math.cos, sin: Math.sin,
    };
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const heapBase = this.wasm.__heap_base ? Number(this.wasm.__heap_base.value ?? this.wasm.__heap_base) : 65536;
    const stateSize = this.wasm.mopt_state_size();
    const ptr = (heapBase + 15) & ~15;
    const needed = ptr + stateSize + 65536;
    const curBytes = this.wasm.memory.buffer.byteLength;
    if (needed > curBytes) {
      this.wasm.memory.grow(Math.ceil((needed - curBytes) / 65536));
    }
    this.ptr = ptr;
    this.wasm.mopt_init(this.ptr);
  }

  _syncFromWasm() {
    const w = this.wasm;
    const vPtr = w.mopt_gpu_verts_ptr(this.ptr);
    const vCnt = w.mopt_gpu_vert_count(this.ptr);
    const lPtr = w.mopt_glines_ptr(this.ptr);
    const lCnt = w.mopt_gline_count(this.ptr);

    const vF32 = new Float32Array(w.memory.buffer, vPtr, vCnt * 10);
    const lF32 = new Float32Array(w.memory.buffer, lPtr, lCnt * 6);
    this.gpu.uploadMesh(vF32, vCnt, lF32, lCnt);

    this._updateMetrics();
  }

  _applyPipeline() {
    this.wasm.mopt_set_pipeline(
      this.ptr,
      this.vizMode,
      this.optCache ? 1 : 0,
      this.optFetch ? 1 : 0,
      this.optOverdraw ? 1 : 0,
      this.lodPct / 100.0
    );
    this._syncFromWasm();
  }

  _updateMetrics() {
    const w = this.wasm;
    const vc = w.mopt_get_vcount(this.ptr);
    const tc = w.mopt_get_tcount(this.ptr);
    const ml = w.mopt_get_ml_count(this.ptr);
    const culMl = w.mopt_get_culled_ml(this.ptr);
    const culPct = ml > 0 ? (culMl / ml) * 100.0 : 0.0;
    const rawAcmr = w.mopt_get_raw_acmr(this.ptr);
    const curAcmr = w.mopt_get_cur_acmr(this.ptr);
    const rawAtvr = w.mopt_get_raw_atvr(this.ptr);
    const curAtvr = w.mopt_get_cur_atvr(this.ptr);
    const rawOf = w.mopt_get_raw_overfetch(this.ptr);
    const curOf = w.mopt_get_cur_overfetch(this.ptr);
    const curOd = w.mopt_get_cur_overdraw(this.ptr);
    const rawB = w.mopt_get_raw_bytes(this.ptr);
    const qB = w.mopt_get_quant_bytes(this.ptr);
    const cB = w.mopt_get_codec_bytes(this.ptr);
    const ratio = cB > 0 ? rawB / cB : 1.0;

    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set("m-acmr", `${rawAcmr.toFixed(2)} → ${curAcmr.toFixed(2)}`);
    set("m-atvr", `${rawAtvr.toFixed(2)} → ${curAtvr.toFixed(2)}`);
    set("m-fetch", `${rawOf.toFixed(1)}× → ${curOf.toFixed(2)}×`);
    set("m-overdraw", `${curOd.toFixed(2)}×`);
    set("m-meshlets", `${ml} (${culMl} culled · ${culPct.toFixed(0)}%)`);
    set("m-raw-kb", `${(rawB / 1024).toFixed(1)} KiB`);
    set("m-quant-kb", `${(qB / 1024).toFixed(1)} KiB`);
    set("m-codec-kb", `${(cB / 1024).toFixed(1)} KiB (${ratio.toFixed(2)}×)`);

    const bar = document.getElementById("codec-bar-fill");
    if (bar) bar.style.width = `${Math.max(8, Math.min(100, (cB / Math.max(1, rawB)) * 100))}%`;

    set("hud-geo", `${vc.toLocaleString()} verts · ${tc.toLocaleString()} tris`);
    set("hud-ml", `${ml} Meshlets · ${culPct.toFixed(0)}% Cone-Culled`);
    set("hud-mode", `${PRESET_NAMES[this.presetId] || "Custom"} · ${VIZ_NAMES[this.vizMode]}`);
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
        this.wasm.mopt_set_preset(this.ptr, this.presetId);
        this._syncFromWasm();
        this._setStatus(`Loaded ${PRESET_NAMES[this.presetId]} benchmark mesh (scrambled baseline -> optimized).`);
      });
    });

    document.querySelectorAll("[data-viz]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.vizMode = Number(btn.dataset.viz);
        document.querySelectorAll("[data-viz]").forEach((b) => b.classList.toggle("active", Number(b.dataset.viz) === this.vizMode));
        this._applyPipeline();
        this._setStatus(`Shading mode: ${VIZ_NAMES[this.vizMode]}`);
      });
    });

    const bindChk = (id, key, apply = true) => {
      const el = document.getElementById(id);
      el?.addEventListener("change", () => {
        this[key] = el.checked;
        if (apply) this._applyPipeline();
      });
    };
    bindChk("chk-cache", "optCache", true);
    bindChk("chk-fetch", "optFetch", true);
    bindChk("chk-overdraw", "optOverdraw", true);
    bindChk("chk-wire", "wireframe", false);
    bindChk("chk-hide-culled", "hideCulled", false);
    bindChk("chk-turn", "turntable", false);
    bindChk("chk-sweep", "autoSweepCam", false);

    const lodSlider = document.getElementById("sl-lod");
    lodSlider?.addEventListener("input", () => {
      this.lodPct = Number(lodSlider.value);
      document.getElementById("lbl-lod").textContent = `${this.lodPct}%`;
      this._applyPipeline();
    });

    const vcamSlider = document.getElementById("sl-vcam");
    vcamSlider?.addEventListener("input", () => {
      const deg = Number(vcamSlider.value);
      document.getElementById("lbl-vcam").textContent = `${deg}°`;
      this.vcamYaw = (deg * Math.PI) / 180.0;
      this.wasm.mopt_set_vcam(this.ptr, this.vcamYaw, this.vcamPitch, this.vcamDist);
      this._syncFromWasm();
    });

    // Custom .obj / .glb file input & drag-drop
    const fileInput = document.getElementById("file-mesh");
    document.getElementById("btn-upload")?.addEventListener("click", () => fileInput?.click());
    fileInput?.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) this._loadLocalFile(f);
    });
    const vp = document.getElementById("viewport");
    vp.addEventListener("dragover", (e) => { e.preventDefault(); vp.classList.add("drop-hover"); });
    vp.addEventListener("dragleave", () => vp.classList.remove("drop-hover"));
    vp.addEventListener("drop", (e) => {
      e.preventDefault();
      vp.classList.remove("drop-hover");
      const f = e.dataTransfer?.files?.[0];
      if (f) this._loadLocalFile(f);
    });

    // Exports
    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this._exportGLB());
    document.getElementById("btn-exp-obj")?.addEventListener("click", () => this._exportOBJ());
    document.getElementById("btn-exp-json")?.addEventListener("click", () => this._exportReport());
  }

  async _loadLocalFile(file) {
    try {
      const name = file.name.toLowerCase();
      let positions = [];
      let indices = [];
      if (name.endsWith(".obj")) {
        const txt = await file.text();
        for (const line of txt.split(/\r?\n/)) {
          const s = line.trim();
          if (s.startsWith("v ")) {
            const p = s.split(/\s+/);
            if (p.length >= 4) positions.push(parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3]));
          } else if (s.startsWith("f ")) {
            const toks = s.split(/\s+/).slice(1).map((t) => parseInt(t.split("/")[0], 10) - 1);
            for (let k = 1; k + 1 < toks.length; k++) {
              indices.push(toks[0], toks[k], toks[k + 1]);
            }
          }
        }
      } else if (name.endsWith(".glb")) {
        const buf = await file.arrayBuffer();
        const dv = new DataView(buf);
        if (dv.getUint32(0, true) !== 0x46546c67) throw new Error("Invalid GLB magic");
        const jsonLen = dv.getUint32(12, true);
        const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
        const binOff = 20 + jsonLen + 8;
        const prim = gltf.meshes?.[0]?.primitives?.[0];
        if (!prim) throw new Error("No mesh primitive in GLB");
        const pAcc = gltf.accessors[prim.attributes.POSITION];
        const pBv = gltf.bufferViews[pAcc.bufferView];
        const pArr = new Float32Array(buf, binOff + (pBv.byteOffset || 0) + (pAcc.byteOffset || 0), pAcc.count * 3);
        positions = Array.from(pArr);
        if (prim.indices !== undefined) {
          const iAcc = gltf.accessors[prim.indices];
          const iBv = gltf.bufferViews[iAcc.bufferView];
          const off = binOff + (iBv.byteOffset || 0) + (iAcc.byteOffset || 0);
          const iArr = iAcc.componentType === 5123 ? new Uint16Array(buf, off, iAcc.count) : new Uint32Array(buf, off, iAcc.count);
          indices = Array.from(iArr);
        } else {
          for (let i = 0; i < pAcc.count; i++) indices.push(i);
        }
      } else {
        throw new Error("Drop a .obj or .glb mesh file");
      }

      const vc = Math.min(8192, Math.floor(positions.length / 3));
      const tc = Math.min(12288, Math.floor(indices.length / 3));
      if (vc < 3 || tc < 1) throw new Error("Mesh has no valid triangles");

      const bp = new Float32Array(this.wasm.memory.buffer, this.wasm.mopt_base_pos_ptr(this.ptr), vc * 3);
      for (let i = 0; i < vc * 3; i++) bp[i] = positions[i];
      const bi = new Int32Array(this.wasm.memory.buffer, this.wasm.mopt_base_idx_ptr(this.ptr), tc * 3);
      for (let i = 0; i < tc * 3; i++) bi[i] = Math.max(0, Math.min(vc - 1, indices[i]));

      this.presetId = 4;
      document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
      this.wasm.mopt_commit_custom_mesh(this.ptr, vc, tc);
      this._syncFromWasm();
      this._setStatus(`Loaded custom mesh "${file.name}" (${vc} verts, ${tc} tris) — optimized 100% locally in WASM!`);
    } catch (err) {
      this._setStatus(`Upload error: ${err.message}`);
    }
  }

  _exportGLB() {
    const w = this.wasm;
    const vc = w.mopt_get_vcount(this.ptr);
    const tc = w.mopt_get_tcount(this.ptr);
    const pos = new Float32Array(w.memory.buffer, w.mopt_work_pos_ptr(this.ptr), vc * 3).slice();
    const nrm = new Float32Array(w.memory.buffer, w.mopt_work_nrm_ptr(this.ptr), vc * 3).slice();
    const idx = new Uint32Array(w.memory.buffer, w.mopt_work_idx_ptr(this.ptr), tc * 3).slice();

    let min = [1e9, 1e9, 1e9], max = [-1e9, -1e9, -1e9];
    for (let i = 0; i < vc; i++) {
      for (let k = 0; k < 3; k++) {
        min[k] = Math.min(min[k], pos[i * 3 + k]);
        max[k] = Math.max(max[k], pos[i * 3 + k]);
      }
    }
    const pB = pos.byteLength, nB = nrm.byteLength, iB = idx.byteLength;
    const binLen = (pB + nB + iB + 3) & ~3;
    const gltf = {
      asset: { version: "2.0", generator: "Flint MeshOpt Pure-Mojo WASM" },
      scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0, name: PRESET_NAMES[this.presetId] || "FlintMeshOpt" }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2 }] }],
      buffers: [{ byteLength: binLen }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: pB, target: 34962 },
        { buffer: 0, byteOffset: pB, byteLength: nB, target: 34962 },
        { buffer: 0, byteOffset: pB + nB, byteLength: iB, target: 34963 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: vc, type: "VEC3", min, max },
        { bufferView: 1, componentType: 5126, count: vc, type: "VEC3" },
        { bufferView: 2, componentType: 5125, count: tc * 3, type: "SCALAR" },
      ],
    };
    const jsonBytes = new TextEncoder().encode(JSON.stringify(gltf));
    const jsonPad = (jsonBytes.length + 3) & ~3;
    const total = 12 + 8 + jsonPad + 8 + binLen;
    const out = new ArrayBuffer(total);
    const dv = new DataView(out);
    const u8 = new Uint8Array(out);
    dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
    dv.setUint32(12, jsonPad, true); dv.setUint32(16, 0x4e4f534a, true);
    u8.set(jsonBytes, 20);
    for (let i = jsonBytes.length; i < jsonPad; i++) u8[20 + i] = 0x20;
    const bOff = 20 + jsonPad;
    dv.setUint32(bOff, binLen, true); dv.setUint32(bOff + 4, 0x004e4942, true);
    u8.set(new Uint8Array(pos.buffer), bOff + 8);
    u8.set(new Uint8Array(nrm.buffer), bOff + 8 + pB);
    u8.set(new Uint8Array(idx.buffer), bOff + 8 + pB + nB);
    this._download(new Blob([out], { type: "model/gltf-binary" }), "flint_meshopt_optimized.glb");
    this._setStatus(`Exported flint_meshopt_optimized.glb (${(total / 1024).toFixed(1)} KiB) from WASM linear memory.`);
  }

  _exportOBJ() {
    const w = this.wasm;
    const vc = w.mopt_get_vcount(this.ptr);
    const tc = w.mopt_get_tcount(this.ptr);
    const pos = new Float32Array(w.memory.buffer, w.mopt_work_pos_ptr(this.ptr), vc * 3);
    const idx = new Int32Array(w.memory.buffer, w.mopt_work_idx_ptr(this.ptr), tc * 3);
    const lines = ["# Exported by Flint MeshOpt Pure-Mojo 1.3 WASM"];
    for (let i = 0; i < vc; i++) {
      lines.push(`v ${pos[i * 3].toFixed(5)} ${pos[i * 3 + 1].toFixed(5)} ${pos[i * 3 + 2].toFixed(5)}`);
    }
    for (let t = 0; t < tc; t++) {
      lines.push(`f ${idx[t * 3] + 1} ${idx[t * 3 + 1] + 1} ${idx[t * 3 + 2] + 1}`);
    }
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain" });
    this._download(blob, "flint_meshopt_optimized.obj");
    this._setStatus(`Exported flint_meshopt_optimized.obj (${(blob.size / 1024).toFixed(1)} KiB).`);
  }

  _exportReport() {
    const w = this.wasm;
    const report = {
      engine: "Flint MeshOpt (Pure-Mojo 1.3 WASM + WebGPU)",
      preset: PRESET_NAMES[this.presetId] || "Custom",
      vertices: w.mopt_get_vcount(this.ptr),
      triangles: w.mopt_get_tcount(this.ptr),
      meshlets: w.mopt_get_ml_count(this.ptr),
      cone_culled_meshlets: w.mopt_get_culled_ml(this.ptr),
      acmr: { raw: Number(w.mopt_get_raw_acmr(this.ptr).toFixed(3)), optimized: Number(w.mopt_get_cur_acmr(this.ptr).toFixed(3)) },
      atvr: { raw: Number(w.mopt_get_raw_atvr(this.ptr).toFixed(3)), optimized: Number(w.mopt_get_cur_atvr(this.ptr).toFixed(3)) },
      overfetch: { raw: Number(w.mopt_get_raw_overfetch(this.ptr).toFixed(2)), optimized: Number(w.mopt_get_cur_overfetch(this.ptr).toFixed(2)) },
      compression: {
        raw_bytes: w.mopt_get_raw_bytes(this.ptr),
        quantized_bytes: w.mopt_get_quant_bytes(this.ptr),
        meshopt_codec_bytes: w.mopt_get_codec_bytes(this.ptr),
      },
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    this._download(blob, "flint_meshopt_report.json");
    this._setStatus(`Exported flint_meshopt_report.json (${blob.size} B).`);
  }

  _download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  }

  _bindOrbit(canvas) {
    let dragging = false, lx = 0, ly = 0;
    canvas.addEventListener("pointerdown", (e) => {
      dragging = true; lx = e.clientX; ly = e.clientY;
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      this.gpu.yaw -= (e.clientX - lx) * 0.007;
      this.gpu.pitch = Math.max(-1.25, Math.min(1.25, this.gpu.pitch + (e.clientY - ly) * 0.007));
      lx = e.clientX; ly = e.clientY;
    });
    canvas.addEventListener("pointerup", () => { dragging = false; });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.gpu.dist = Math.max(2.1, Math.min(9.0, this.gpu.dist + e.deltaY * 0.003));
    }, { passive: false });
  }

  _loop(now) {
    if (this.turntable) {
      this.gpu.yaw += 0.008;
    }
    if (this.autoSweepCam) {
      this.vcamYaw = (this.vcamYaw + 0.016) % (Math.PI * 2);
      const deg = Math.round(((this.vcamYaw * 180) / Math.PI) % 360);
      const sl = document.getElementById("sl-vcam");
      if (sl) sl.value = String(deg);
      const lbl = document.getElementById("lbl-vcam");
      if (lbl) lbl.textContent = `${deg}°`;
      this.wasm.mopt_set_vcam(this.ptr, this.vcamYaw, this.vcamPitch, this.vcamDist);
      this._syncFromWasm();
    }

    this.gpu.render({
      vizMode: this.vizMode,
      wireframe: this.wireframe,
      hideCulled: this.hideCulled,
      showFrustum: this.vizMode === 2 || this.vizMode === 4,
      time: (now - this.startT) * 0.001,
    });

    this.frames++;
    if (now - this.lastFpsT >= 500) {
      this.fps = Math.round((this.frames * 1000) / (now - this.lastFpsT));
      this.frames = 0;
      this.lastFpsT = now;
      const el = document.getElementById("hud-fps");
      if (el) el.textContent = `${this.fps} FPS`;
    }
    requestAnimationFrame((t) => this._loop(t));
  }
}

const app = new FlintMeshOptApp();
window.__flintMeshOpt = app;
app.init().catch((err) => {
  console.error(err);
  const el = document.getElementById("status-msg");
  if (el) el.textContent = `Init error: ${err.message}`;
});
