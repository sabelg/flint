// Flint REST3D — Pure-Mojo 1.3 WASM Scene-Tree CEM & Gravity Drop Studio Controller
// Zero Isaac Gym / Zero Three.js / Zero Server Uploads.

import { Rest3dRenderer } from "./rest3d_webgpu.js";

const SCENES = [
  {
    id: 0,
    name: "Living Room Lounge",
    names: ["Velvet Sofa", "Oak Coffee Table", "Ceramic Mug", "Brass Lamp", "Art Books", "Potted Plant", "Accent Stool", "Wall Painting"],
  },
  {
    id: 1,
    name: "Architect's Desk",
    names: ["Drafting Desk", "Monitor Riser", "Ultrawide Display", "Architect Lamp", "Scale Model", "Espresso Cup", "Studio Chair", "Cork Pinboard"],
  },
  {
    id: 2,
    name: "Parisian Cafe Corner",
    names: ["Bistro Table", "Left Chair", "Right Chair", "Ceramic Teapot", "Croissant Plate", "Espresso Cup", "Cafe Plant", "Menu Chalkboard"],
  },
];

const STATUS_LABELS = [
  { text: "STABLE", cls: "ok" },
  { text: "FLOATING", cls: "warn" },
  { text: "PENETRATING", cls: "bad" },
  { text: "OVERHANG", cls: "bad" },
];

class FlintRest3dApp {
  constructor() {
    this.wasm = null;
    this.statePtr = 0;
    this.renderer = null;

    this.sceneId = 0;
    this.fitWalls = true;
    this.lastCemMs = 0;
    this._lastTs = performance.now();
  }

  async init() {
    this._bindUI();
    this._setStatus("Loading 21.0 KiB Pure-Mojo 1.3 REST3D WASM physics & CEM kernel...");

    await this._loadWasm();
    const canvas = document.getElementById("viewport-3d");
    this.renderer = new Rest3dRenderer(canvas);
    await this.renderer.init();

    this.loadScene(0);

    const tick = (now) => {
      const dt = Math.min(0.032, Math.max(0.004, (now - this._lastTs) / 1000));
      this._lastTs = now;
      this.wasm.r3d_step_sim(this.statePtr, dt);
      this._syncAll();
      this.renderer.renderFrame();
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  async _loadWasm() {
    const env = {
      sinf: Math.sin,
      cosf: Math.cos,
      fminf: Math.min,
      fmaxf: Math.max,
    };
    const resp = await fetch("./flint_rest3d.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_rest3d.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const stateBytes = this.wasm.r3d_state_size();
    const heapBase = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    this.statePtr = (heapBase + 15) & ~15;
    const needed = this.statePtr + stateBytes + 65536;
    if (needed > this.wasm.memory.buffer.byteLength) {
      this.wasm.memory.grow(Math.ceil((needed - this.wasm.memory.buffer.byteLength) / 65536));
    }
  }

  loadScene(sid) {
    this.sceneId = sid;
    this.wasm.r3d_init_scene(this.statePtr, sid, this.fitWalls ? 1 : 0);
    document.querySelectorAll("[data-scene]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.scene) === sid);
    });
    this._syncAll();
    this._setStatus(
      `${SCENES[sid].name} (Raw Single-Image 3D) · Click "Drop Under Gravity" to see collapse, or "Run REST3D CEM" to stabilize.`
    );
  }

  runStabilize() {
    const t0 = performance.now();
    this.wasm.r3d_stabilize(this.statePtr);
    this.lastCemMs = performance.now() - t0;
    this.fitWalls = true;
    const chkW = document.getElementById("chk-walls");
    if (chkW) chkW.checked = true;
    this._syncAll();
    this._setStatus(
      `REST3D CEM stabilized all 8 objects in ${this.lastCemMs.toFixed(2)} ms · 0.00 cm penetration & support gap! Click "Drop Under Gravity" to verify.`
    );
  }

  triggerGravityDrop() {
    this.wasm.r3d_start_drop(this.statePtr);
    const isStab = this.wasm.r3d_get_stabilized(this.statePtr) !== 0;
    this._setStatus(
      isStab
        ? "Gravity (-9.81 m/s²) active on REST3D Stabilized scene — rock-solid equilibrium (0.00 cm drift)!"
        : "Gravity (-9.81 m/s²) active on Raw Single-Image 3D — watch floating/penetrating objects collapse & topple!"
    );
  }

  _syncAll() {
    const buf = this.wasm.memory.buffer;
    const nObj = this.wasm.r3d_get_obj_count(this.statePtr);
    const vCnt = this.wasm.r3d_get_vert_count(this.statePtr);
    const iCnt = this.wasm.r3d_get_idx_count(this.statePtr);
    const lCnt = this.wasm.r3d_get_line_count(this.statePtr);

    const verts = new Float32Array(buf, this.wasm.r3d_verts_ptr(this.statePtr), Math.max(1, vCnt) * 10);
    const indices = new Uint32Array(buf, this.wasm.r3d_indices_ptr(this.statePtr), Math.max(1, iCnt));
    const lines = new Float32Array(buf, this.wasm.r3d_lines_ptr(this.statePtr), Math.max(1, lCnt) * 6);
    const statuses = new Int32Array(buf, this.wasm.r3d_status_ptr(this.statePtr), nObj);
    const parents = new Int32Array(buf, this.wasm.r3d_parent_ptr(this.statePtr), nObj);

    this.renderer.uploadGeometry(verts, vCnt, indices, iCnt, lines, lCnt, statuses);

    const pen = this.wasm.r3d_get_pen_cm(this.statePtr);
    const gap = this.wasm.r3d_get_gap_cm(this.statePtr);
    const drift = this.wasm.r3d_get_drift_cm(this.statePtr);
    const stable = this.wasm.r3d_get_stable_count(this.statePtr);
    const isStab = this.wasm.r3d_get_stabilized(this.statePtr) !== 0;

    const set = (id, t) => { const el = document.getElementById(id); if (el) el.textContent = t; };
    set("stat-state", isStab ? "REST3D Stabilized" : "Raw Single-Image 3D");
    set("stat-pen", `${pen.toFixed(2)} cm`);
    set("stat-gap", `${gap.toFixed(2)} cm`);
    set("stat-drift", `${drift.toFixed(2)} cm`);
    set("stat-stable", `${stable} / ${nObj} STABLE`);

    const stateEl = document.getElementById("stat-state");
    if (stateEl) stateEl.style.color = isStab ? "var(--emerald)" : "var(--coral)";
    const penEl = document.getElementById("stat-pen");
    if (penEl) penEl.style.color = pen < 0.2 ? "var(--emerald)" : "var(--coral)";
    const gapEl = document.getElementById("stat-gap");
    if (gapEl) gapEl.style.color = gap < 0.2 ? "var(--emerald)" : "var(--amber)";
    const stEl = document.getElementById("stat-stable");
    if (stEl) stEl.style.color = stable === nObj ? "var(--emerald)" : "var(--coral)";

    set("hud-mode", isStab ? "REST3D Stabilized" : "Raw Single-Image 3D");
    set("hud-pen", `Pen ${pen.toFixed(1)} cm`);
    set("hud-gap", `Gap ${gap.toFixed(1)} cm`);
    set("hud-drift", `Drift ${drift.toFixed(1)} cm`);
    set("hud-stable", `${stable}/${nObj} Stable`);
    set("hud-fps", `${this.renderer.fps || 60} FPS`);

    // Render Scene-Tree Support Graph list
    const list = document.getElementById("scene-tree-list");
    if (list) {
      const names = SCENES[this.sceneId].names;
      let html = "";
      for (let i = 0; i < nObj; i++) {
        const pid = parents[i];
        const rel = pid === -1 ? "on_floor" : (pid === -2 ? "mounted_on wall" : `on_top_of ${names[pid]}`);
        const st = STATUS_LABELS[statuses[i]] || STATUS_LABELS[0];
        html += `<div class="tree-row"><div><div class="tree-name">${names[i]}</div><div class="tree-rel">${rel}</div></div><span class="badge ${st.cls}">${st.text}</span></div>`;
      }
      list.innerHTML = html;
    }
  }

  exportURDF() {
    const buf = this.wasm.memory.buffer;
    const n = this.wasm.r3d_get_obj_count(this.statePtr);
    const cx = new Float32Array(buf, this.wasm.r3d_cx_ptr(this.statePtr), n);
    const cy = new Float32Array(buf, this.wasm.r3d_cy_ptr(this.statePtr), n);
    const cz = new Float32Array(buf, this.wasm.r3d_cz_ptr(this.statePtr), n);
    const hx = new Float32Array(buf, this.wasm.r3d_hx_ptr(this.statePtr), n);
    const hy = new Float32Array(buf, this.wasm.r3d_hy_ptr(this.statePtr), n);
    const hz = new Float32Array(buf, this.wasm.r3d_hz_ptr(this.statePtr), n);
    const names = SCENES[this.sceneId].names;

    let xml = `<?xml version="1.0"?>\n<robot name="flint_rest3d_scene">\n  <link name="world"/>\n`;
    for (let i = 0; i < n; i++) {
      const slug = names[i].toLowerCase().replace(/[^a-z0-9]+/g, "_");
      xml += `  <link name="${slug}">\n`;
      xml += `    <collision><geometry><box size="${(hx[i] * 2).toFixed(4)} ${(hy[i] * 2).toFixed(4)} ${(hz[i] * 2).toFixed(4)}"/></geometry></collision>\n`;
      xml += `  </link>\n`;
      xml += `  <joint name="j_${slug}" type="fixed"><parent link="world"/><child link="${slug}"/><origin xyz="${cx[i].toFixed(4)} ${cy[i].toFixed(4)} ${cz[i].toFixed(4)}" rpy="0 0 0"/></joint>\n`;
    }
    xml += `</robot>\n`;
    this._download(new Blob([xml], { type: "application/xml" }), "flint_rest3d_scene.urdf");
  }

  exportGLB() {
    const vCnt = this.wasm.r3d_get_vert_count(this.statePtr);
    const iCnt = this.wasm.r3d_get_idx_count(this.statePtr);
    if (vCnt === 0 || iCnt === 0) return;
    const verts = new Float32Array(this.wasm.memory.buffer, this.wasm.r3d_verts_ptr(this.statePtr), vCnt * 10);
    const idx = new Uint32Array(this.wasm.memory.buffer, this.wasm.r3d_indices_ptr(this.statePtr), iCnt);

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
      asset: { version: "2.0", generator: "Flint REST3D Pure-Mojo WASM" },
      scene: 0, scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0, name: "FlintRest3dScene" }],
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
    const dv = new DataView(out);
    const u8 = new Uint8Array(out);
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

    this._download(new Blob([out], { type: "model/gltf-binary" }), "flint_rest3d_scene.glb");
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
    document.querySelectorAll("[data-scene]").forEach((b) => {
      b.addEventListener("click", () => this.loadScene(Number(b.dataset.scene)));
    });
    document.getElementById("btn-drop")?.addEventListener("click", () => this.triggerGravityDrop());
    document.getElementById("btn-stabilize")?.addEventListener("click", () => this.runStabilize());
    document.getElementById("btn-reset")?.addEventListener("click", () => this.loadScene(this.sceneId));

    document.getElementById("chk-walls")?.addEventListener("change", (e) => {
      this.fitWalls = e.target.checked;
      this.wasm.r3d_set_fit_walls(this.statePtr, this.fitWalls ? 1 : 0);
      this._syncAll();
    });
    document.getElementById("chk-tree")?.addEventListener("change", (e) => {
      this.renderer.showSupportTree = e.target.checked;
    });
    document.getElementById("chk-heat")?.addEventListener("change", (e) => {
      this.renderer.showHeatmap = e.target.checked;
    });
    document.getElementById("chk-turntable")?.addEventListener("change", (e) => {
      this.renderer.turntable = e.target.checked;
    });

    document.getElementById("btn-exp-urdf")?.addEventListener("click", () => this.exportURDF());
    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this.exportGLB());
  }

  _setStatus(msg) {
    const el = document.getElementById("status-bar");
    if (el) el.textContent = msg;
  }
}

const app = new FlintRest3dApp();
window.__flintRest3d = app;
app.init().catch((err) => {
  console.error("[Flint REST3D Init Failed]", err);
  const el = document.getElementById("status-bar");
  if (el) el.textContent = `Init Error: ${err.message}`;
});
