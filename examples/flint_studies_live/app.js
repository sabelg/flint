// Flint Studies Live — Interactive 16-Study WebGPU + Pure-Mojo WASM Shader Gallery
import { FlintStudiesRenderer, STUDIES_CATALOG, getWgslSource } from "./studies_webgpu.js";

class FlintStudiesApp {
  constructor() {
    this.wasm = null;
    this.statePtr = 0;
    this.wasmSizeKiB = "0";
    this.frames = 0;
    this.fpsAccum = 0;
    this.lastNow = 0;
  }

  async boot() {
    const canvas = document.getElementById("viewport");
    this.renderer = new FlintStudiesRenderer(canvas);
    await this.renderer.init();
    await this._loadWasm();
    this._renderGalleryList();
    this._bindControls(canvas);
    this.selectStudy(0);
    this.lastNow = performance.now();
    this._loop(this.lastNow);
  }

  async _loadWasm() {
    const env = {
      sin: Math.sin, sinf: Math.sin, cos: Math.cos, cosf: Math.cos,
      atan2: Math.atan2, atan2f: Math.atan2, sqrt: Math.sqrt, sqrtf: Math.sqrt,
      fabs: Math.abs, fabsf: Math.abs, fmin: Math.min, fminf: Math.min,
      fmax: Math.max, fmaxf: Math.max, fma: (a, b, c) => a * b + c, fmaf: (a, b, c) => Math.fround(a * b + c),
    };
    const resp = await fetch("./flint_studies.wasm?v=1");
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;
    this.wasmSizeKiB = (bytes.byteLength / 1024).toFixed(1);
    const heapBase = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    this.statePtr = (heapBase + 15) & ~15;
    const needed = this.statePtr + Math.max(64, this.wasm.fs_state_size()) + 1024;
    if (needed > this.wasm.memory.buffer.byteLength) {
      this.wasm.memory.grow(Math.ceil((needed - this.wasm.memory.buffer.byteLength) / 65536));
    }
  }

  _runWasmQa() {
    if (!this.wasm) return;
    this.wasm.fs_eval_qa(this.statePtr, this.renderer.shapeId, this.renderer.bumpAmt, this.renderer.scale);
    const maxLip = this.wasm.fs_max_lip(this.statePtr);
    const meanLip = this.wasm.fs_mean_lip(this.statePtr);
    const steps = this.wasm.fs_avg_steps(this.statePtr);
    const seam = this.wasm.fs_seam_err(this.statePtr);
    document.getElementById("qa-maxlip").textContent = maxLip.toFixed(3);
    document.getElementById("qa-meanlip").textContent = meanLip.toFixed(3);
    document.getElementById("qa-steps").textContent = `${Math.round(steps)} steps`;
    document.getElementById("qa-seam").textContent = seam < 1e-5 ? "0.000000 (PASS)" : seam.toFixed(6);
    const badge = document.getElementById("qa-status");
    const ok = maxLip <= 1.25;
    badge.textContent = ok ? "LIPSCHITZ PASS" : "RELAX STEP";
    badge.className = `qa-pill ${ok ? "pass" : "warn"}`;
  }

  _renderGalleryList() {
    const box = document.getElementById("study-list");
    box.innerHTML = "";
    for (const s of STUDIES_CATALOG) {
      const btn = document.createElement("button");
      btn.className = "study-card";
      btn.dataset.study = String(s.id);
      btn.innerHTML = `<span class="s-title">${s.title}</span><span class="s-cat">${s.cat}</span>`;
      btn.addEventListener("click", () => this.selectStudy(s.id));
      box.appendChild(btn);
    }
  }

  selectStudy(id) {
    this.renderer.studyId = id;
    const item = STUDIES_CATALOG[id] || STUDIES_CATALOG[0];
    document.querySelectorAll(".study-card").forEach((b) => b.classList.toggle("active", Number(b.dataset.study) === id));
    document.getElementById("active-title").textContent = item.title;
    document.getElementById("active-cat").textContent = item.cat;
    document.getElementById("active-desc").textContent = item.desc;
    this._runWasmQa();
  }

  _download(filename, text) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
    a.download = filename; a.click();
  }

  _bindControls(canvas) {
    let drag = false, lx = 0, ly = 0;
    canvas.addEventListener("pointerdown", (e) => { drag = true; lx = e.clientX; ly = e.clientY; this.renderer.autoRotate = false; document.getElementById("btn-spin").classList.remove("active"); });
    window.addEventListener("pointermove", (e) => {
      if (!drag) return;
      this.renderer.yaw -= (e.clientX - lx) * 0.008;
      this.renderer.pitch = Math.max(-0.5, Math.min(1.25, this.renderer.pitch + (e.clientY - ly) * 0.008));
      lx = e.clientX; ly = e.clientY;
    });
    window.addEventListener("pointerup", () => { drag = false; });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.renderer.dist = Math.max(2.1, Math.min(6.5, this.renderer.dist * (1 + e.deltaY * 0.001)));
    }, { passive: false });

    document.querySelectorAll("[data-shape]").forEach((b) => {
      b.addEventListener("click", () => {
        this.renderer.shapeId = Number(b.dataset.shape);
        document.querySelectorAll("[data-shape]").forEach((x) => x.classList.toggle("active", x === b));
        this._runWasmQa();
      });
    });
    document.querySelectorAll("[data-view]").forEach((b) => {
      b.addEventListener("click", () => {
        this.renderer.viewMode = Number(b.dataset.view);
        document.querySelectorAll("[data-view]").forEach((x) => x.classList.toggle("active", x === b));
      });
    });
    document.getElementById("btn-spin").addEventListener("click", (e) => {
      this.renderer.autoRotate = !this.renderer.autoRotate;
      e.currentTarget.classList.toggle("active", this.renderer.autoRotate);
    });

    const bindRange = (id, fn) => document.getElementById(id).addEventListener("input", (e) => { fn(Number(e.target.value)); this._runWasmQa(); });
    bindRange("sl-scale", (v) => { this.renderer.scale = v; document.getElementById("vl-scale").textContent = v.toFixed(1); });
    bindRange("sl-rough", (v) => { this.renderer.roughBias = v; document.getElementById("vl-rough").textContent = (v >= 0 ? "+" : "") + v.toFixed(2); });
    bindRange("sl-bump",  (v) => { this.renderer.bumpAmt = v; document.getElementById("vl-bump").textContent = v.toFixed(2); });
    bindRange("sl-film",  (v) => { this.renderer.filmAmt = v; document.getElementById("vl-film").textContent = v.toFixed(2); });
    bindRange("sl-light", (v) => { this.renderer.lightAz = v; document.getElementById("vl-light").textContent = `${Math.round(v * 57.3)}°`; });

    document.getElementById("btn-exp-wgsl").addEventListener("click", () => {
      const s = STUDIES_CATALOG[this.renderer.studyId];
      this._download(`flint_study_${s.slug}.wgsl`, getWgslSource());
    });
    document.getElementById("btn-exp-glsl").addEventListener("click", () => {
      const s = STUDIES_CATALOG[this.renderer.studyId];
      this._download(`flint_study_${s.slug}.glsl`, `// Flint Studies Live -> GLSL ES 3.00 Export (${s.title})\n#version 300 es\nprecision highp float;\n// Exact-periodic microstructure PBR study '${s.slug}' (category: ${s.cat})\n// Scale=${this.renderer.scale.toFixed(2)}, RoughnessBias=${this.renderer.roughBias.toFixed(2)}, Bump=${this.renderer.bumpAmt.toFixed(2)}\n`);
    });
    document.getElementById("btn-exp-mojo").addEventListener("click", () => {
      const s = STUDIES_CATALOG[this.renderer.studyId];
      this._download(`flint_study_${s.slug}.mojo`, `# Flint Engine v5 MAX 26.8 GPU Micro-Material Bake Snippet\nfrom flint.procedural.micro_materials_gpu import bake_micro_material_gpu\n\ndef main() raises:\n    var res = bake_micro_material_gpu(mat_id=${s.id}, res=1024)  # ${s.title}\n    print("GPU=", res[0], "floats=", len(res[1]))\n`);
    });
  }

  _loop(now) {
    const dt = (now - this.lastNow) * 0.001;
    this.lastNow = now;
    this.renderer.render(now * 0.001);
    this.frames++;
    this.fpsAccum += dt;
    if (this.fpsAccum >= 0.4) {
      const fps = Math.round(this.frames / this.fpsAccum);
      this.frames = 0; this.fpsAccum = 0;
      document.getElementById("stat-pill").textContent = `${this.renderer.backend} · Mojo WASM ${this.wasmSizeKiB} KiB · ${fps} FPS`;
    }
    requestAnimationFrame((t) => this._loop(t));
  }
}

window.__flintStudies = new FlintStudiesApp();
window.__flintStudies.boot();
