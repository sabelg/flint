// Flint ThreadFit — Pure-Mojo 1.3 WASM Interactive Cloth Cutting & Multi-Layer Wind Studio
// Zero C++ / Zero Three.js / Zero External Frameworks.

import { ThreadFitRenderer } from "./threadfit_webgpu.js";

const FABRICS = [
  { id: 0, name: "Gauze", mass: "45 g/m²" },
  { id: 1, name: "Silk", mass: "75 g/m²" },
  { id: 2, name: "Cotton", mass: "160 g/m²" },
  { id: 3, name: "Hemp", mass: "240 g/m²" },
  { id: 4, name: "Denim", mass: "380 g/m²" },
  { id: 5, name: "Winter Wear", mass: "520 g/m²" },
  { id: 6, name: "Sheet", mass: "130 g/m²" },
  { id: 7, name: "Light Quilt", mass: "420 g/m²" },
  { id: 8, name: "Heavy Quilt", mass: "680 g/m²" },
];

class FlintThreadFitApp {
  constructor() {
    this.wasm = null;
    this.statePtr = 0;
    this.renderer = null;

    this.mode = 0;       // 0=Cut & Pull Lab, 1=Multi-Layer Wind Tunnel
    this.tool = "cut";   // "cut" | "grab"
    this.fabricId = 1;   // Default Silk for luminous atelier drape
    this.paused = false;
    this.substeps = 5;
    this.windSpeed = 2.4;
    this.windAngle = 0.35;

    // Mode 1 layer & runner states
    this.showSkirt = true;
    this.showCoat = true;
    this.showSash = true;
    this.showForm = true;
    this.autoRun = true;
    this.keys = new Set();

    this.slashPoints = [];
    this.simTime = 0;
    this.lastStepMs = 0;
    this._lastTs = performance.now();
  }

  async init() {
    this._buildFabricButtons();
    this._bindUI();
    this._setStatus("Loading 23.3 KiB Pure-Mojo 1.3 WASM cloth engine...");

    await this._loadWasm();
    const canvas = document.getElementById("viewport-3d");
    this.renderer = new ThreadFitRenderer(canvas);
    await this.renderer.init();
    this._bindCanvasControls(canvas);

    this.setMode(0);
    // Warm up a few frames so the hanging sheet starts with graceful natural drape
    for (let i = 0; i < 10; i++) {
      this.wasm.tf_step(this.statePtr, 0.016, 1);
    }
    this._syncBuffersAndHud();
    this._setStatus("Ready · Drag across cloth to cut, switch to Grab to pull/flick, or try Multi-Layer Wind Tunnel.");

    const tick = (ts) => {
      const dt = Math.min(0.032, Math.max(0.004, (ts - this._lastTs) / 1000));
      this._lastTs = ts;

      if (this.mode === 1) {
        const fwd = (this.keys.has("KeyW") ? 1 : 0) - (this.keys.has("KeyS") ? 1 : 0);
        const turn = (this.keys.has("KeyD") ? 1 : 0) - (this.keys.has("KeyA") ? 1 : 0);
        const brake = this.keys.has("Space") ? 1 : 0;
        const auto = fwd !== 0 || turn !== 0 ? 0 : (this.autoRun ? 1 : 0);
        this.wasm.tf_set_run_input(this.statePtr, fwd, turn, brake, auto);
      }

      const t0 = performance.now();
      this.wasm.tf_step(this.statePtr, dt, 0);
      this.lastStepMs = performance.now() - t0;
      if (!this.paused) this.simTime += dt;

      this._syncBuffersAndHud();
      this.renderer.renderFrame(this.simTime);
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
    const resp = await fetch("./flint_threadfit.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_threadfit.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const stateBytes = this.wasm.tf_state_size();
    const heapBase = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    this.statePtr = (heapBase + 15) & ~15;
    const needed = this.statePtr + stateBytes + 65536;
    if (needed > this.wasm.memory.buffer.byteLength) {
      this.wasm.memory.grow(Math.ceil((needed - this.wasm.memory.buffer.byteLength) / 65536));
    }
  }

  setMode(mode) {
    this.mode = mode;
    this.paused = false;
    this.slashPoints = [];
    this.renderer.uploadSlashTrail([]);
    this.wasm.tf_init(this.statePtr, mode, this.fabricId);
    this.windSpeed = mode === 0 ? 2.4 : 5.4;
    this.wasm.tf_set_wind(this.statePtr, this.windSpeed, this.windAngle);
    this.wasm.tf_set_substeps(this.statePtr, this.substeps);
    this.renderer.setModeCamera(mode);

    if (mode === 1) {
      this.wasm.tf_set_layers(
        this.statePtr,
        this.showSkirt ? 1 : 0,
        this.showCoat ? 1 : 0,
        this.showSash ? 1 : 0,
        this.showForm ? 1 : 0
      );
      this.renderer.showForm = this.showForm;
    }

    document.querySelectorAll("[data-mode]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.mode) === mode);
    });
    document.getElementById("sec-cut-tools")?.classList.toggle("hidden", mode !== 0);
    document.getElementById("sec-fabrics")?.classList.toggle("hidden", mode !== 0);
    document.getElementById("sec-layers")?.classList.toggle("hidden", mode !== 1);
    document.getElementById("cut-header-actions")?.classList.toggle("hidden", mode !== 0);
    document.getElementById("run-header-actions")?.classList.toggle("hidden", mode !== 1);

    const wSlider = document.getElementById("wind-slider");
    const wVal = document.getElementById("wind-val");
    if (wSlider) wSlider.value = String(this.windSpeed);
    if (wVal) wVal.textContent = `${this.windSpeed.toFixed(1)} m/s`;

    const pauseBtn = document.getElementById("btn-pause");
    if (pauseBtn) pauseBtn.textContent = "Pause (Space)";
    this._setStatus(
      mode === 0
        ? `Cut & Pull Lab (${FABRICS[this.fabricId].name}) · Drag across fabric to slice with gold seams, or run Slow-Mo Diagonal Cut.`
        : "Multi-Layer Wind Tunnel · Inner Skirt -> Outer Coat -> Silk Sash solved inside-out (0 clips). WASD + Space to brake."
    );
  }

  setFabric(fid) {
    this.fabricId = fid;
    this.wasm.tf_set_fabric(this.statePtr, fid);
    document.querySelectorAll("[data-fabric]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.fabric) === fid);
    });
    const f = FABRICS[fid];
    this._setStatus(`Fabric switched to ${f.name} (${f.mass}) — existing cuts preserved.`);
  }

  triggerSlowMoDemoCut() {
    if (this.mode !== 0) this.setMode(0);
    this.paused = false;
    this.wasm.tf_set_paused(this.statePtr, 0);
    this.wasm.tf_start_demo_cut(this.statePtr);
    this._setStatus("Slow-motion diagonal cut running (0.32× speed) — watch gold cut seams separate & drape.");
  }

  triggerBrakePulse() {
    if (this.mode !== 1) return;
    this.keys.add("Space");
    this._setStatus("Hard brake applied — inertia throws Outer Coat & Silk Sash forward with 0 inter-layer clipping!");
    setTimeout(() => {
      this.keys.delete("Space");
    }, 900);
  }

  _syncBuffersAndHud() {
    const buf = this.wasm.memory.buffer;
    const vCnt = this.wasm.tf_get_vert_count(this.statePtr);
    const iCnt = this.wasm.tf_get_index_count(this.statePtr);
    const cSegs = this.wasm.tf_get_cut_seg_count(this.statePtr);
    const wSegs = this.wasm.tf_get_wire_seg_count(this.statePtr);
    const capCnt = this.wasm.tf_get_capsule_count(this.statePtr);

    const verts = new Float32Array(buf, this.wasm.tf_gpu_verts_ptr(this.statePtr), vCnt * 12);
    const indices = new Uint32Array(buf, this.wasm.tf_gpu_indices_ptr(this.statePtr), Math.max(1, iCnt));
    const cutLines = new Float32Array(buf, this.wasm.tf_gpu_cut_lines_ptr(this.statePtr), Math.max(1, cSegs) * 6);
    const wireLines = new Float32Array(buf, this.wasm.tf_gpu_wire_lines_ptr(this.statePtr), Math.max(1, wSegs) * 6);
    const capsules = new Float32Array(buf, this.wasm.tf_gpu_capsules_ptr(this.statePtr), Math.max(1, capCnt) * 8);

    this.renderer.uploadCloth(verts, vCnt, indices, iCnt, cutLines, cSegs, wireLines, wSegs, capsules, capCnt);

    const cutEdges = this.wasm.tf_get_cut_edge_count(this.statePtr);
    const sleepPct = this.wasm.tf_get_sleep_percent(this.statePtr);
    const clipsRes = this.wasm.tf_get_clips_resolved(this.statePtr);
    const clipsRem = this.wasm.tf_get_clips_remaining(this.statePtr);
    const spd = this.wasm.tf_get_runner_speed(this.statePtr);

    const set = (id, t) => { const el = document.getElementById(id); if (el) el.textContent = t; };
    set("stat-verts", `${vCnt} verts · ${Math.round(iCnt / 3)} tris`);
    set("stat-cuts", `${cutEdges} severed edges`);
    set("stat-sleep", `${sleepPct.toFixed(1)}% local sleep`);
    set("stat-clips", this.mode === 1 ? `${clipsRes} resolved · ${clipsRem} clips` : "Table + Top Clips");
    set("stat-simms", `${this.lastStepMs.toFixed(2)} ms / frame`);

    set("hud-mode", this.mode === 0 ? `Cut & Pull · ${FABRICS[this.fabricId].name}` : `Ordered 3-Layer · ${spd.toFixed(1)} m/s`);
    set("hud-cuts", this.mode === 0 ? `${cutEdges} Cut Edges` : `${clipsRem} Layer Clips`);
    set("hud-sleep", `Sleep ${sleepPct.toFixed(0)}%`);
    set("hud-sim", `WASM ${this.lastStepMs.toFixed(2)} ms`);
    set("hud-fps", `${this.renderer.fps || 60} FPS`);
  }

  _buildFabricButtons() {
    const grid = document.getElementById("fabric-grid");
    if (!grid) return;
    grid.innerHTML = "";
    for (const f of FABRICS) {
      const btn = document.createElement("button");
      btn.dataset.fabric = String(f.id);
      btn.className = f.id === this.fabricId ? "active" : "";
      btn.innerHTML = `<span>${f.name}</span><small>${f.mass}</small>`;
      btn.addEventListener("click", () => this.setFabric(f.id));
      grid.appendChild(btn);
    }
  }

  _bindCanvasControls(canvas) {
    let action = null; // "orbit" | "cut" | "grab"
    let lastX = 0, lastY = 0;
    let prevW = null;

    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      lastX = e.clientX;
      lastY = e.clientY;
      if (e.button === 2 || e.altKey || this.mode === 1) {
        action = "orbit";
      } else if (this.tool === "cut") {
        action = "cut";
        prevW = this.renderer.screenToPlaneZ0(e.clientX, e.clientY);
        this.slashPoints = [prevW];
        this.renderer.uploadSlashTrail(this.slashPoints);
      } else {
        action = "grab";
        const p = this.renderer.screenToPlaneZ0(e.clientX, e.clientY);
        this.wasm.tf_grab_begin(this.statePtr, p[0], p[1], p[2]);
      }
    });

    canvas.addEventListener("pointermove", (e) => {
      if (!action) return;
      if (action === "orbit") {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        this.renderer.yaw -= dx * 0.007;
        this.renderer.pitch = Math.max(-0.25, Math.min(1.28, this.renderer.pitch + dy * 0.007));
      } else if (action === "cut") {
        const cur = this.renderer.screenToPlaneZ0(e.clientX, e.clientY);
        if (prevW) {
          this.wasm.tf_cut_segment(this.statePtr, prevW[0], prevW[1], prevW[2], cur[0], cur[1], cur[2]);
        }
        prevW = cur;
        this.slashPoints.push(cur);
        if (this.slashPoints.length > 48) this.slashPoints.shift();
        this.renderer.uploadSlashTrail(this.slashPoints);
      } else if (action === "grab") {
        const p = this.renderer.screenToPlaneZ0(e.clientX, e.clientY);
        this.wasm.tf_grab_move(this.statePtr, p[0], p[1], p[2]);
      }
    });

    const endPtr = () => {
      if (action === "grab") this.wasm.tf_grab_end(this.statePtr);
      if (action === "cut") {
        setTimeout(() => {
          this.slashPoints = [];
          this.renderer.uploadSlashTrail([]);
        }, 260);
      }
      action = null;
      prevW = null;
    };
    canvas.addEventListener("pointerup", endPtr);
    canvas.addEventListener("pointercancel", endPtr);
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.renderer.distance = Math.max(1.5, Math.min(7.5, this.renderer.distance * (1.0 + Math.sign(e.deltaY) * 0.09)));
    }, { passive: false });
  }

  _bindUI() {
    document.querySelectorAll("[data-mode]").forEach((b) => {
      b.addEventListener("click", () => this.setMode(Number(b.dataset.mode)));
    });

    document.getElementById("btn-tool-cut")?.addEventListener("click", () => {
      this.tool = "cut";
      document.getElementById("btn-tool-cut")?.classList.add("active");
      document.getElementById("btn-tool-grab")?.classList.remove("active");
    });
    document.getElementById("btn-tool-grab")?.addEventListener("click", () => {
      this.tool = "grab";
      document.getElementById("btn-tool-grab")?.classList.add("active");
      document.getElementById("btn-tool-cut")?.classList.remove("active");
    });

    document.getElementById("btn-demo-cut")?.addEventListener("click", () => this.triggerSlowMoDemoCut());
    document.getElementById("btn-rehang")?.addEventListener("click", () => this.setMode(this.mode));
    document.getElementById("btn-brake")?.addEventListener("click", () => this.triggerBrakePulse());

    document.getElementById("btn-pause")?.addEventListener("click", () => {
      this.paused = !this.paused;
      this.wasm.tf_set_paused(this.statePtr, this.paused ? 1 : 0);
      const b = document.getElementById("btn-pause");
      if (b) b.textContent = this.paused ? "Resume (Space)" : "Pause (Space)";
    });
    document.getElementById("btn-step")?.addEventListener("click", () => {
      this.paused = true;
      this.wasm.tf_set_paused(this.statePtr, 1);
      this.wasm.tf_step(this.statePtr, 0.016, 1);
      const b = document.getElementById("btn-pause");
      if (b) b.textContent = "Resume (Space)";
    });

    document.getElementById("wind-slider")?.addEventListener("input", (e) => {
      this.windSpeed = Number(e.target.value);
      this.wasm.tf_set_wind(this.statePtr, this.windSpeed, this.windAngle);
      const lbl = document.getElementById("wind-val");
      if (lbl) lbl.textContent = `${this.windSpeed.toFixed(1)} m/s`;
    });

    document.getElementById("btn-sub-std")?.addEventListener("click", () => {
      this.substeps = 5;
      this.wasm.tf_set_substeps(this.statePtr, 5);
      document.getElementById("btn-sub-std")?.classList.add("active");
      document.getElementById("btn-sub-fine")?.classList.remove("active");
    });
    document.getElementById("btn-sub-fine")?.addEventListener("click", () => {
      this.substeps = 12;
      this.wasm.tf_set_substeps(this.statePtr, 12);
      document.getElementById("btn-sub-fine")?.classList.add("active");
      document.getElementById("btn-sub-std")?.classList.remove("active");
    });

    document.getElementById("chk-print")?.addEventListener("change", (e) => {
      this.renderer.printOn = e.target.checked;
    });
    document.getElementById("chk-wire")?.addEventListener("change", (e) => {
      this.renderer.showWire = e.target.checked;
    });
    document.getElementById("chk-sleep")?.addEventListener("change", (e) => {
      this.renderer.showSleepMap = e.target.checked;
    });

    // Multi-layer garment toggles
    const syncLayers = () => {
      this.wasm.tf_set_layers(
        this.statePtr,
        this.showSkirt ? 1 : 0,
        this.showCoat ? 1 : 0,
        this.showSash ? 1 : 0,
        this.showForm ? 1 : 0
      );
      this.renderer.showForm = this.showForm;
    };
    document.getElementById("chk-skirt")?.addEventListener("change", (e) => { this.showSkirt = e.target.checked; syncLayers(); });
    document.getElementById("chk-coat")?.addEventListener("change", (e) => { this.showCoat = e.target.checked; syncLayers(); });
    document.getElementById("chk-sash")?.addEventListener("change", (e) => { this.showSash = e.target.checked; syncLayers(); });
    document.getElementById("chk-form")?.addEventListener("change", (e) => { this.showForm = e.target.checked; syncLayers(); });
    document.getElementById("chk-autorun")?.addEventListener("change", (e) => { this.autoRun = e.target.checked; });

    window.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      this.keys.add(e.code);
      if (e.code === "KeyR") {
        this.setMode(this.mode);
      } else if (e.code === "Period" && this.mode === 0) {
        this.paused = true;
        this.wasm.tf_set_paused(this.statePtr, 1);
        this.wasm.tf_step(this.statePtr, 0.016, 1);
      } else if (e.code === "Space" && this.mode === 0) {
        e.preventDefault();
        document.getElementById("btn-pause")?.click();
      }
    });
    window.addEventListener("keyup", (e) => {
      this.keys.delete(e.code);
    });
  }

  _setStatus(msg) {
    const el = document.getElementById("status-bar");
    if (el) el.textContent = msg;
  }
}

const app = new FlintThreadFitApp();
window.__flintThreadFit = app;
app.init().catch((err) => {
  console.error("[Flint ThreadFit Init Failed]", err);
  const el = document.getElementById("status-bar");
  if (el) el.textContent = `Init Error: ${err.message}`;
});
