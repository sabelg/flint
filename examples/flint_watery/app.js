// Flint Watery — 6-Scene Real-Time Optical Water Studio (Pure Mojo WASM + WebGPU)
import { FlintWateryRenderer } from "./watery_webgpu.js";

const SCENE_CAMERAS = [
  { name: "Glacier Calving",      yaw: 0.34,  pitch: 0.32, dist: 21.5, target: [0, 1.4, -2.5], clarity: 0.78, wind: 0.95 },
  { name: "Deep-Sea Whirlpool",   yaw: 0.45,  pitch: 0.62, dist: 19.5, target: [0, -0.5, 0.0], clarity: 0.68, wind: 1.15 },
  { name: "Underwater Coral Reef",yaw: 0.62,  pitch: -0.24,dist: 12.2, target: [0, -0.8, 0.0], clarity: 1.08, wind: 0.65 }, // Underwater view framing Snell's Window + Coral Caustics
  { name: "Forest Stream",        yaw: 0.22,  pitch: 0.56, dist: 16.5, target: [0, 0.0, 0.0],  clarity: 1.00, wind: 0.75 },
  { name: "Speedboat Wake",       yaw: 0.42,  pitch: 0.46, dist: 22.0, target: [0, 0.2, 0.0],  clarity: 0.85, wind: 0.60 },
  { name: "Polar Sea Ice",        yaw: -0.55, pitch: 0.28, dist: 20.5, target: [0, 0.2, 0.0],  clarity: 0.82, wind: 1.25 },
];

class FlintWateryApp {
  constructor() {
    this.sceneId = 0;
    this.wasm = null;
    this.statePtr = 0;
    this.wasmSizeKiB = "0";
    this.lastTime = 0;
    this.simMs = 0;
    this.fps = 60;
    this.frames = 0;
    this.fpsAccum = 0;
  }

  async boot() {
    const canvas = document.getElementById("viewport");
    this.renderer = new FlintWateryRenderer(canvas);
    const ok = await this.renderer.init();
    if (!ok) {
      document.getElementById("stat-backend").textContent = "WebGPU required";
      return;
    }
    await this._loadWasm();
    this._bindControls(canvas);
    this.selectScene(0);
    this.lastTime = performance.now();
    this._loop(this.lastTime);
  }

  async _loadWasm() {
    const env = {
      sin: Math.sin, sinf: Math.sin, cos: Math.cos, cosf: Math.cos,
      tan: Math.tan, tanf: Math.tan, atan2: Math.atan2, atan2f: Math.atan2,
      sqrt: Math.sqrt, sqrtf: Math.sqrt, exp: Math.exp, expf: Math.exp,
      log: Math.log, logf: Math.log, pow: Math.pow, powf: Math.pow,
      fabs: Math.abs, fabsf: Math.abs, fmin: Math.min, fminf: Math.min,
      fmax: Math.max, fmaxf: Math.max, floor: Math.floor, floorf: Math.floor,
      ceil: Math.ceil, ceilf: Math.ceil, fmod: (a, b) => a % b, fmodf: (a, b) => a % b,
      fma: (a, b, c) => a * b + c, fmaf: (a, b, c) => Math.fround(a * b + c),
    };
    const resp = await fetch("./flint_watery.wasm?v=2");
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;
    this.wasmSizeKiB = (bytes.byteLength / 1024).toFixed(1);

    const stateBytes = this.wasm.fw_state_size();
    const heapBase = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    const needed = heapBase + stateBytes + 65536;
    if (needed > this.wasm.memory.buffer.byteLength) {
      this.wasm.memory.grow(Math.ceil((needed - this.wasm.memory.buffer.byteLength) / 65536));
    }
    this.statePtr = (heapBase + 15) & ~15;
    this.wasm.fw_init(this.statePtr);
    this.gridDim = this.wasm.fw_grid_dim();
    this.maxParts = this.wasm.fw_max_particles();
  }

  _f32(ptr, len) { return new Float32Array(this.wasm.memory.buffer, ptr, len); }

  selectScene(id) {
    this.sceneId = id;
    this.wasm.fw_set_scene(this.statePtr, id);
    const cfg = SCENE_CAMERAS[id];
    this.renderer.sceneId = id;
    this.renderer.camera = { yaw: cfg.yaw, pitch: cfg.pitch, dist: cfg.dist, target: [...cfg.target] };
    this.renderer.clarity = cfg.clarity;
    this.renderer.wind = cfg.wind;
    this.wasm.fw_set_wind(this.statePtr, cfg.wind);
    document.getElementById("slider-wind").value = String(cfg.wind);
    document.getElementById("slider-clarity").value = String(cfg.clarity);

    // Pre-warm 38 simulation steps so whirlpool funnel, glacier plunge splash & Kelvin wake look alive on frame 1!
    for (let i = 0; i < 38; i++) this.wasm.fw_step(this.statePtr, 0.016);

    this.renderer.uploadBed(this._f32(this.wasm.fw_bed_ptr(this.statePtr), this.gridDim * this.gridDim));
    document.querySelectorAll("[data-scene]").forEach((b) => b.classList.toggle("active", Number(b.dataset.scene) === id));
    document.getElementById("btn-calve").style.display = id === 0 ? "inline-flex" : "none";
    document.getElementById("scene-hint").textContent =
      id === 0 ? "Click 'Calve Glacier!' or click water to splash · Drag to orbit" :
      id === 1 ? "Rankine vortex depression + spiral foam + orbiting debris · Click water to splash" :
      id === 2 ? "Underwater Snell's Window (48.6° TIR) + RGB Coral Caustics · Toggle 'Dive' to surface" :
      id === 3 ? "Mossy boulder rapids + flow-advected stream currents · Click water to splash" :
      id === 4 ? "Click anywhere on water to steer the speedboat & carve 19.47° Kelvin V-wakes!" :
      "24 Arctic sea-ice floes bobbing via Archimedes buoyancy · Drag to orbit";
  }

  _bindControls(canvas) {
    let dragging = false, downPos = null, lastX = 0, lastY = 0;
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("pointerdown", (e) => {
      dragging = true; downPos = [e.clientX, e.clientY]; lastX = e.clientX; lastY = e.clientY;
    });
    window.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX, dy = e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      this.renderer.camera.yaw -= dx * 0.0065;
      this.renderer.camera.pitch = Math.max(-0.55, Math.min(1.42, this.renderer.camera.pitch + dy * 0.0065));
    });
    window.addEventListener("pointerup", (e) => {
      if (dragging && downPos && Math.hypot(e.clientX - downPos[0], e.clientY - downPos[1]) < 6) {
        const pt = this.renderer.screenToWaterPlane(e.clientX, e.clientY);
        if (pt && Math.abs(pt[0]) < 15.5 && Math.abs(pt[1]) < 15.5) {
          if (this.sceneId === 4) {
            this.wasm.fw_steer_boat(this.statePtr, pt[0], pt[1]);
          } else {
            this.wasm.fw_splash(this.statePtr, pt[0], pt[1], 1.6, -1.1);
          }
        }
      }
      dragging = false; downPos = null;
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.renderer.camera.dist = Math.max(5.5, Math.min(34, this.renderer.camera.dist * (1 + e.deltaY * 0.001)));
    }, { passive: false });

    document.querySelectorAll("[data-scene]").forEach((b) => {
      b.addEventListener("click", () => this.selectScene(Number(b.dataset.scene)));
    });
    document.querySelectorAll("[data-tier]").forEach((b) => {
      b.addEventListener("click", () => {
        const t = Number(b.dataset.tier);
        this.renderer.setTier(t);
        document.querySelectorAll("[data-tier]").forEach((x) => x.classList.toggle("active", Number(x.dataset.tier) === t));
      });
    });
    document.getElementById("btn-calve").addEventListener("click", () => this.wasm.fw_calve_glacier(this.statePtr));
    document.getElementById("btn-dive").addEventListener("click", () => {
      if (this.renderer.camera.pitch > 0) {
        this.renderer.camera.pitch = -0.24;
        this.renderer.camera.target[1] = -0.7;
        this.renderer.camera.dist = 10.5;
      } else {
        this.renderer.camera.pitch = 0.36;
        this.renderer.camera.target[1] = 0.4;
        this.renderer.camera.dist = 19.5;
      }
    });
    document.getElementById("slider-wind").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      this.renderer.wind = v;
      this.wasm.fw_set_wind(this.statePtr, v);
    });
    document.getElementById("slider-clarity").addEventListener("input", (e) => {
      this.renderer.clarity = Number(e.target.value);
    });
    document.getElementById("slider-sun").addEventListener("input", (e) => {
      this.renderer.sunElevOffset = Number(e.target.value);
    });
  }

  _loop(now) {
    const dt = Math.min(0.033, Math.max(0.004, (now - this.lastTime) * 0.001));
    this.lastTime = now;

    const s0 = performance.now();
    this.wasm.fw_step(this.statePtr, dt);
    this.simMs = performance.now() - s0;

    const hf = this._f32(this.wasm.fw_hf_ptr(this.statePtr), this.gridDim * this.gridDim * 2);
    const bc = this.wasm.fw_body_count(this.statePtr);
    const bodies = this._f32(this.wasm.fw_bodies_ptr(this.statePtr), Math.max(1, bc) * 12);
    const parts = this._f32(this.wasm.fw_particles_ptr(this.statePtr), this.maxParts * 8);
    this.renderer.uploadDynamic(hf, bodies, bc, parts);
    this.renderer.render(now * 0.001);

    this.frames++;
    this.fpsAccum += dt;
    if (this.fpsAccum >= 0.4) {
      this.fps = Math.round(this.frames / this.fpsAccum);
      this.frames = 0; this.fpsAccum = 0;
      const uwTag = this.renderer.underwater ? " · Snell's Window 48.6°" : "";
      document.getElementById("stat-backend").textContent =
        `${this.renderer.backend} · Mojo WASM ${this.wasmSizeKiB} KiB · ${this.simMs.toFixed(2)} ms sim · ${this.fps} FPS${uwTag}`;
    }
    requestAnimationFrame((t) => this._loop(t));
  }
}

window.__flintWatery = new FlintWateryApp();
window.__flintWatery.boot();
