// Flint Physika — Pure-Mojo 1.3 WASM + WebGPU Multi-Physics & AI Agent Bake Studio

import { PhysikaWebGPU } from "./physika_webgpu.js";

const SCENE_NAMES = ["Fracture Wall Impact", "PBF Liquid Dam-Break", "XPBD Cloth & Drop", "Coupled 4-Way Arena"];

class FlintPhysikaApp {
  constructor() {
    this.wasm = null;
    this.ptr = 0;
    this.gpu = null;
    this.sceneId = 0;
    this.playing = true;
    this.speedScale = 1.0;
    this.accum = 0;
    this.wireframe = false;
    this.turntable = false;
    this.bakedFrames = 0;
    this.lastBakeMs = 0;
    this.cmdHistory = [];
    this.frames = 0;
    this.lastFpsT = performance.now();
    this.fps = 60;
    this.startT = performance.now();
  }

  async init() {
    const canvas = document.getElementById("viewport");
    this.gpu = new PhysikaWebGPU(canvas);
    await this.gpu.init();
    await this._loadWasm();
    this._bindControls();
    this._bindOrbit(canvas);
    this._syncFromWasm();
    this._logAgent("Physika WASM ready — Fracture, PBF Liquid, XPBD Cloth & Rigid solvers online.");
    requestAnimationFrame((t) => this._loop(t));
  }

  async _loadWasm() {
    const resp = await fetch("./flint_physika.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_physika.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const env = { cosf: Math.cos, sinf: Math.sin, fmaxf: Math.max, fminf: Math.min };
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const heapBase = this.wasm.__heap_base ? Number(this.wasm.__heap_base.value ?? this.wasm.__heap_base) : 65536;
    const stateSize = this.wasm.ph_state_size();
    const ptr = (heapBase + 15) & ~15;
    const needed = ptr + stateSize + 65536;
    const cur = this.wasm.memory.buffer.byteLength;
    if (needed > cur) this.wasm.memory.grow(Math.ceil((needed - cur) / 65536));
    this.ptr = ptr;
    this.wasm.ph_init(this.ptr);
  }

  _syncFromWasm() {
    const w = this.wasm;
    const vc = w.ph_gpu_vcount(this.ptr);
    const lc = w.ph_gline_count(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.ph_gpu_verts_ptr(this.ptr), vc * 10);
    const lF32 = new Float32Array(w.memory.buffer, w.ph_glines_ptr(this.ptr), lc * 6);
    this.gpu.upload(vF32, vc, lF32, lc);

    const frame = w.ph_get_frame(this.ptr);
    const shards = w.ph_get_shards(this.ptr);
    const shat = w.ph_get_shattered(this.ptr);
    const fluid = w.ph_get_fluid_count(this.ptr);
    const cloth = w.ph_get_cloth_count(this.ptr);
    const ke = w.ph_get_ke(this.ptr);
    const grav = w.ph_get_gravity(this.ptr);

    const set = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    set("m-frame", `Frame ${frame} / 120`);
    set("m-shards", `${shat} / ${shards} shattered`);
    set("m-fluid", `${fluid} PBF particles`);
    set("m-cloth", `${cloth} XPBD nodes`);
    set("m-ke", `${ke.toFixed(1)} J`);
    set("m-grav", `${grav.toFixed(2)} m/s²`);
    set("m-bake", this.bakedFrames > 0 ? `${this.bakedFrames}f in ${this.lastBakeMs.toFixed(1)} ms` : "Not baked yet");

    const sl = document.getElementById("sl-frame");
    if (sl) sl.value = String(Math.min(120, frame));
    set("lbl-frame", `${Math.min(120, frame)} / 120`);

    set("hud-scene", SCENE_NAMES[this.sceneId]);
    set("hud-stats", `F${frame} · Shards ${shat}/${shards} · Fluid ${fluid} · Cloth ${cloth} · KE ${ke.toFixed(0)}J`);
  }

  _logAgent(msg) {
    this.cmdHistory.unshift(msg);
    if (this.cmdHistory.length > 5) this.cmdHistory.pop();
    const log = document.getElementById("agent-log");
    if (log) log.innerHTML = this.cmdHistory.map((m, i) => `<div style="opacity:${1 - i * 0.16}">› ${m}</div>`).join("");
    const st = document.getElementById("status-msg");
    if (st) st.textContent = msg;
  }

  runAgentCommand(rawText) {
    const txt = rawText.trim().toLowerCase();
    if (!txt) return;
    const numMatch = txt.match(/-?\d+(\.\d+)?/);
    const num = numMatch ? parseFloat(numMatch[0]) : null;

    if (txt.includes("reset") || txt.includes("restart")) {
      this.wasm.ph_load_scene(this.ptr, this.sceneId);
      this.playing = true;
      this._syncPlayBtn();
      this._syncFromWasm();
      this._logAgent(`Agent executed: reset scene "${SCENE_NAMES[this.sceneId]}"`);
    } else if (txt.includes("bake")) {
      const target = Math.max(10, Math.min(120, Math.round(num || 120)));
      const t0 = performance.now();
      this.wasm.ph_seek_frame(this.ptr, target);
      this.lastBakeMs = Math.max(0.1, performance.now() - t0);
      this.bakedFrames = target;
      this.playing = false;
      this._syncPlayBtn();
      // Leave scrubbed to dramatic peak impact frame (frame 34) if baking full 120!
      const showF = target >= 60 ? 34 : target;
      this.wasm.ph_seek_frame(this.ptr, showF);
      this._syncFromWasm();
      this._logAgent(`Agent baked ${target} deterministic frames in ${this.lastBakeMs.toFixed(1)} ms → paused at impact F${showF}`);
    } else if (txt.includes("launch") || txt.includes("ball") || txt.includes("fire")) {
      const spd = num !== null ? num : 18.0;
      this.wasm.ph_exec_cmd(this.ptr, 0, spd);
      this.playing = true; this._syncPlayBtn();
      this._syncFromWasm();
      this._logAgent(`Agent launched wrecking orb at ${spd.toFixed(1)} m/s`);
    } else if (txt.includes("shatter") || txt.includes("blast") || txt.includes("explode")) {
      const force = num !== null ? num : 16.0;
      this.wasm.ph_exec_cmd(this.ptr, 1, force);
      this.playing = true; this._syncPlayBtn();
      this._syncFromWasm();
      this._logAgent(`Agent detonated radial shatter impulse (${force.toFixed(0)} kN)`);
    } else if (txt.includes("quake") || txt.includes("shake")) {
      this.wasm.ph_exec_cmd(this.ptr, 2, 1.0);
      this.playing = true; this._syncPlayBtn();
      this._syncFromWasm();
      this._logAgent("Agent triggered seismic earthquake floor impulse");
    } else if (txt.includes("zero") && txt.includes("grav")) {
      this.wasm.ph_exec_cmd(this.ptr, 3, 0.0);
      this._syncFromWasm();
      this._logAgent("Agent set gravity = 0.00 m/s² (Zero-G float)");
    } else if (txt.includes("moon")) {
      this.wasm.ph_exec_cmd(this.ptr, 3, -1.62);
      this._syncFromWasm();
      this._logAgent("Agent set gravity = -1.62 m/s² (Lunar)");
    } else if (txt.includes("grav")) {
      const g = num !== null ? num : -9.81;
      this.wasm.ph_exec_cmd(this.ptr, 3, g);
      this._syncFromWasm();
      this._logAgent(`Agent set gravity = ${g.toFixed(2)} m/s²`);
    } else if (txt.includes("wind") || txt.includes("gale")) {
      const wv = num !== null ? num : 14.0;
      this.wasm.ph_exec_cmd(this.ptr, 4, wv);
      this.playing = true; this._syncPlayBtn();
      this._syncFromWasm();
      this._logAgent(`Agent set wind gale = ${wv.toFixed(1)} m/s`);
    } else if (txt.includes("drop") || txt.includes("sphere")) {
      this.wasm.ph_exec_cmd(this.ptr, 5, 1.0);
      this.playing = true; this._syncPlayBtn();
      this._syncFromWasm();
      this._logAgent("Agent spawned 3 metallic drop spheres");
    } else {
      this.wasm.ph_exec_cmd(this.ptr, 1, 14.0);
      this._syncFromWasm();
      this._logAgent(`Agent parsed "${rawText}" → applied shatter impulse`);
    }
  }

  _syncPlayBtn() {
    const b = document.getElementById("btn-play");
    if (b) b.textContent = this.playing ? "Pause ⏸" : "Play ▶";
  }

  _bindControls() {
    document.querySelectorAll("[data-scene]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.sceneId = Number(btn.dataset.scene);
        document.querySelectorAll("[data-scene]").forEach((b) => b.classList.toggle("active", Number(b.dataset.scene) === this.sceneId));
        this.wasm.ph_load_scene(this.ptr, this.sceneId);
        this.playing = true;
        this._syncPlayBtn();
        this._syncFromWasm();
        this._logAgent(`Switched to scene: ${SCENE_NAMES[this.sceneId]}`);
      });
    });

    const inp = document.getElementById("agent-input");
    const runInp = () => {
      if (!inp?.value.trim()) return;
      this.runAgentCommand(inp.value);
      inp.value = "";
    };
    document.getElementById("btn-agent-run")?.addEventListener("click", runInp);
    inp?.addEventListener("keydown", (e) => { if (e.key === "Enter") runInp(); });

    document.querySelectorAll("[data-cmd]").forEach((btn) => {
      btn.addEventListener("click", () => this.runAgentCommand(btn.dataset.cmd));
    });

    document.getElementById("btn-play")?.addEventListener("click", () => {
      this.playing = !this.playing;
      this._syncPlayBtn();
    });
    document.getElementById("btn-step")?.addEventListener("click", () => {
      this.playing = false; this._syncPlayBtn();
      this.wasm.ph_step(this.ptr, 2);
      this._syncFromWasm();
    });
    document.getElementById("btn-bake")?.addEventListener("click", () => this.runAgentCommand("bake 120 frames"));

    document.querySelectorAll("[data-spd]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.speedScale = Number(btn.dataset.spd);
        document.querySelectorAll("[data-spd]").forEach((b) => b.classList.toggle("active", Number(b.dataset.spd) === this.speedScale));
      });
    });

    const slFrame = document.getElementById("sl-frame");
    slFrame?.addEventListener("input", () => {
      this.playing = false; this._syncPlayBtn();
      const f = Number(slFrame.value);
      this.wasm.ph_seek_frame(this.ptr, f);
      this._syncFromWasm();
    });

    document.getElementById("chk-wire")?.addEventListener("change", (e) => { this.wireframe = e.target.checked; });
    document.getElementById("chk-turn")?.addEventListener("change", (e) => { this.turntable = e.target.checked; });

    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this._exportGLB());
    document.getElementById("btn-exp-obj")?.addEventListener("click", () => this._exportOBJ());
    document.getElementById("btn-exp-json")?.addEventListener("click", () => this._exportBakeJSON());
  }

  _exportGLB() {
    const w = this.wasm;
    const vc = w.ph_gpu_vcount(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.ph_gpu_verts_ptr(this.ptr), vc * 10);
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
      asset: { version: "2.0", generator: "Flint Physika Pure-Mojo WASM" },
      scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, name: SCENE_NAMES[this.sceneId] }],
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
    this._download(new Blob([out], { type: "model/gltf-binary" }), "flint_physika_frame.glb");
    this._logAgent(`Exported flint_physika_frame.glb (${(total / 1024).toFixed(1)} KiB)`);
  }

  _exportOBJ() {
    const w = this.wasm;
    const vc = w.ph_gpu_vcount(this.ptr);
    const vF32 = new Float32Array(w.memory.buffer, w.ph_gpu_verts_ptr(this.ptr), vc * 10);
    const lines = [`# Flint Physika Frame ${w.ph_get_frame(this.ptr)}`];
    for (let i = 0; i < vc; i++) lines.push(`v ${vF32[i * 10].toFixed(4)} ${vF32[i * 10 + 1].toFixed(4)} ${vF32[i * 10 + 2].toFixed(4)}`);
    for (let i = 0; i + 2 < vc; i += 3) lines.push(`f ${i + 1} ${i + 2} ${i + 3}`);
    const blob = new Blob([lines.join("\n") + "\n"], { type: "text/plain" });
    this._download(blob, "flint_physika_frame.obj");
    this._logAgent(`Exported flint_physika_frame.obj (${(blob.size / 1024).toFixed(1)} KiB)`);
  }

  _exportBakeJSON() {
    const w = this.wasm;
    const data = {
      engine: "Flint Physika (Pure-Mojo 1.3 WASM + WebGPU)",
      scene: SCENE_NAMES[this.sceneId],
      frame: w.ph_get_frame(this.ptr),
      shards_total: w.ph_get_shards(this.ptr),
      shards_shattered: w.ph_get_shattered(this.ptr),
      fluid_particles: w.ph_get_fluid_count(this.ptr),
      cloth_nodes: w.ph_get_cloth_count(this.ptr),
      kinetic_energy_j: Number(w.ph_get_ke(this.ptr).toFixed(2)),
      gravity_y: Number(w.ph_get_gravity(this.ptr).toFixed(2)),
      baked_frames: this.bakedFrames,
      bake_ms: Number(this.lastBakeMs.toFixed(2)),
      agent_log: this.cmdHistory,
    };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    this._download(blob, "flint_physika_bake.json");
    this._logAgent(`Exported flint_physika_bake.json (${blob.size} B)`);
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
      this.gpu.pitch = Math.max(0.05, Math.min(1.25, this.gpu.pitch + (e.clientY - ly) * 0.007));
      lx = e.clientX; ly = e.clientY;
    });
    canvas.addEventListener("pointerup", () => { drag = false; });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.gpu.dist = Math.max(2.6, Math.min(11.0, this.gpu.dist + e.deltaY * 0.004));
    }, { passive: false });
  }

  _loop(now) {
    if (this.turntable) this.gpu.yaw += 0.008;
    if (this.playing) {
      this.accum += this.speedScale;
      if (this.accum >= 1.0) {
        const steps = Math.min(2, Math.floor(this.accum));
        this.accum -= steps;
        for (let s = 0; s < steps; s++) this.wasm.ph_step(this.ptr, 2);
        this._syncFromWasm();
        // Auto-loop cleanly after 180 frames for continuous live preview
        if (this.wasm.ph_get_frame(this.ptr) >= 180) {
          this.wasm.ph_seek_frame(this.ptr, 0);
        }
      }
    }

    this.gpu.render({ wireframe: this.wireframe, time: (now - this.startT) * 0.001 });
    this.frames++;
    if (now - this.lastFpsT >= 500) {
      this.fps = Math.round((this.frames * 1000) / (now - this.lastFpsT));
      this.frames = 0; this.lastFpsT = now;
      const el = document.getElementById("hud-fps"); if (el) el.textContent = `${this.fps} FPS`;
    }
    requestAnimationFrame((t) => this._loop(t));
  }
}

const app = new FlintPhysikaApp();
window.__flintPhysika = app;
app.init().catch((err) => {
  console.error(err);
  const el = document.getElementById("status-msg");
  if (el) el.textContent = `Init error: ${err.message}`;
});
