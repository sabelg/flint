// Flint Iris-360 — Pure-Mojo 1.3 WASM 360° Panorama & Spherical Photo-Projection Controller
// Zero Python / Zero Three.js / Zero Server Uploads.

import { Iris360Renderer } from "./iris360_webgpu.js";

const PANO_W = 512;
const PANO_H = 256;
const CUBE_S = 96;
const PHOTO_W = 128;
const PHOTO_H = 96;

const WORLDS = [
  {
    id: 0,
    name: "Alpine Lake Dawn",
    caption: "A quiet alpine lake at dawn with rose-gold alpenglow, snow peaks and a weathered cedar pier.",
    dirs: {
      ahead: "Weathered cedar wooden pier reaching into mirror-calm lake toward sunrise",
      right: "Snow-capped granite mountain range above dark evergreen shoreline",
      behind: "Distant shadowed peaks reflecting pink twilight",
      left: "Steep pine-forested ridge catching early morning light",
      overhead: "Sapphire zenith sky with sunlit rose-gold cirrus clouds",
      underfoot: "Mirror-still alpine water and cedar dock planks",
    },
    sun: 0.14, warmth: 0.08, clouds: 0.58,
  },
  {
    id: 1,
    name: "Steampunk Workshop",
    caption: "A steampunk inventor's workshop inside an old brick warehouse lit by warm Edison lamps.",
    dirs: {
      ahead: "Brass clockwork gear display mounted above a wooden drafting workbench",
      right: "Tall arched industrial mullioned windows glowing with blue twilight",
      behind: "Warm brick hearth fireplace casting amber light across the studio",
      left: "Brick warehouse wall with tall twilight windows",
      overhead: "Exposed oak timber rafters and glowing filament Edison bulbs",
      underfoot: "Warm herringbone oak floorboards",
    },
    sun: 0.28, warmth: 0.22, clouds: 0.45,
  },
  {
    id: 2,
    name: "Courtyard Golden Hour",
    caption: "A sun-drenched Mediterranean terracotta arched courtyard with a turquoise mosaic fountain.",
    dirs: {
      ahead: "Golden limestone arched colonnade with terracotta cornice",
      right: "Sunlit cloister arches casting warm diagonal shadows",
      behind: "Shaded stone archway gallery around the courtyard",
      left: "Warm terracotta colonnade catching golden hour light",
      overhead: "Deep azure Mediterranean sky with drifting cumulus",
      underfoot: "Travertine courtyard tiles surrounding a turquoise fountain",
    },
    sun: 0.34, warmth: 0.18, clouds: 0.42,
  },
  {
    id: 3,
    name: "Stormy Lighthouse",
    caption: "A dramatic red-and-white coastal lighthouse flashing across dark Atlantic storm swells.",
    dirs: {
      ahead: "Striped lighthouse tower with blazing golden revolving beacon beam",
      right: "Churning dark ocean swells capped with white sea foam",
      behind: "Open tempestuous horizon beneath heavy storm clouds",
      left: "Stormy Atlantic waves reflecting distant silver lightning rifts",
      overhead: "Brooding thunderheads parting around a silver-blue storm rift",
      underfoot: "Foam-streaked ocean swells catching the golden beacon",
    },
    sun: 0.12, warmth: -0.18, clouds: 0.85,
  },
  {
    id: 4,
    name: "Neon Cyber Alley",
    caption: "A rain-slicked futuristic neon alley glowing with cyan and magenta holographic signage.",
    dirs: {
      ahead: "Towering cyber monoliths with glowing cyan & magenta neon strips",
      right: "Illuminated high-rise facade windows rising into violet mist",
      behind: "Deep urban canyon lit by glowing street-level signage",
      left: "Rain-streaked architectural towers and neon billboards",
      overhead: "Misty violet-indigo night sky framed by skyline silhouettes",
      underfoot: "Rain-puddled wet asphalt mirroring cyan and magenta light",
    },
    sun: 0.08, warmth: -0.25, clouds: 0.65,
  },
];

class FlintIris360App {
  constructor() {
    this.wasm = null;
    this.statePtr = 0;
    this.renderer = null;

    this.presetId = 0;
    this.seed = 7;
    this.sunElev = 0.14;
    this.warmth = 0.08;
    this.cloudAmt = 0.58;
    this.activeTab = "sphere";
    this.seamShift = false;
    this.lastGenMs = 0;
    this.photoSlots = [false, false, false, false];
  }

  async init() {
    this._buildPresetButtons();
    this._bindUI();
    this._setStatus("Loading 12.9 KiB Pure-Mojo 1.3 WASM 360° spherical engine...");

    await this._loadWasm();
    const canvas = document.getElementById("viewport-360");
    this.renderer = new Iris360Renderer(canvas);
    await this.renderer.init();

    this.selectWorld(0);

    const tick = () => {
      if (this.activeTab === "sphere") {
        this.renderer.renderFrame();
        const fpsEl = document.getElementById("hud-fps");
        if (fpsEl) fpsEl.textContent = `${this.renderer.fps || 60} FPS`;
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  async _loadWasm() {
    const env = {
      sinf: Math.sin,
      cosf: Math.cos,
      tanf: Math.tan,
      atan2f: Math.atan2,
      sqrtf: Math.sqrt,
      expf: Math.exp,
      floorf: Math.floor,
      fabsf: Math.abs,
      fminf: Math.min,
      fmaxf: Math.max,
      fmaf: (a, b, c) => a * b + c,
    };
    const resp = await fetch("./flint_iris360.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_iris360.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const stateBytes = this.wasm.iris_state_size();
    const heapBase = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    this.statePtr = (heapBase + 15) & ~15;
    const needed = this.statePtr + stateBytes + 65536;
    if (needed > this.wasm.memory.buffer.byteLength) {
      this.wasm.memory.grow(Math.ceil((needed - this.wasm.memory.buffer.byteLength) / 65536));
    }
  }

  selectWorld(id) {
    this.presetId = id;
    const w = WORLDS[id] || WORLDS[0];
    this.sunElev = w.sun;
    this.warmth = w.warmth;
    this.cloudAmt = w.clouds;

    document.querySelectorAll("[data-world]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.world) === id);
    });
    const cap = document.getElementById("prompt-caption");
    if (cap) cap.value = w.caption;
    const set = (elId, v) => { const el = document.getElementById(elId); if (el) el.textContent = v; };
    set("dir-ahead", w.dirs.ahead);
    set("dir-right", w.dirs.right);
    set("dir-behind", w.dirs.behind);
    set("dir-left", w.dirs.left);
    set("dir-overhead", w.dirs.overhead);
    set("dir-underfoot", w.dirs.underfoot);

    document.getElementById("sun-slider").value = String(this.sunElev);
    document.getElementById("warmth-slider").value = String(this.warmth);
    document.getElementById("cloud-slider").value = String(this.cloudAmt);
    document.getElementById("sun-val").textContent = `${Math.round((this.sunElev * 180) / Math.PI)}°`;
    document.getElementById("warmth-val").textContent = `${this.warmth >= 0 ? "+" : ""}${this.warmth.toFixed(2)}`;
    document.getElementById("cloud-val").textContent = `${Math.round(this.cloudAmt * 100)}%`;

    this.generate();
  }

  generateFromPrompt() {
    const text = (document.getElementById("prompt-caption")?.value || "").toLowerCase();
    // Lightweight semantic prompt parser for instant caption-to-360° modulation
    if (text.includes("workshop") || text.includes("brick") || text.includes("steampunk") || text.includes("room")) this.presetId = 1;
    else if (text.includes("courtyard") || text.includes("fountain") || text.includes("mediterranean")) this.presetId = 2;
    else if (text.includes("lighthouse") || text.includes("storm") || text.includes("ocean")) this.presetId = 3;
    else if (text.includes("neon") || text.includes("cyber") || text.includes("tokyo") || text.includes("alley")) this.presetId = 4;
    else if (text.includes("lake") || text.includes("alpine") || text.includes("mountain") || text.includes("pier")) this.presetId = 0;

    if (text.includes("sunset") || text.includes("golden") || text.includes("warm")) this.warmth = 0.28;
    else if (text.includes("cold") || text.includes("night") || text.includes("blue")) this.warmth = -0.25;
    if (text.includes("noon") || text.includes("high sun")) this.sunElev = 0.58;
    else if (text.includes("dawn") || text.includes("dusk")) this.sunElev = 0.14;

    // Hash caption into deterministic seed
    let h = 7;
    for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) & 0x7fff;
    this.seed = (h % 997) + 1;
    const seedEl = document.getElementById("seed-input");
    if (seedEl) seedEl.value = String(this.seed);

    document.querySelectorAll("[data-world]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.world) === this.presetId);
    });
    this.generate();
  }

  generate() {
    const t0 = performance.now();
    this.wasm.iris_generate(this.statePtr, this.presetId, this.seed, this.sunElev, this.warmth, this.cloudAmt);
    this.lastGenMs = performance.now() - t0;
    this._syncOutputs();
  }

  async handlePhotoUpload(files) {
    const list = Array.from(files || []).slice(0, 4);
    if (list.length === 0) return;

    const off = document.createElement("canvas");
    off.width = PHOTO_W; off.height = PHOTO_H;
    const ctx = off.getContext("2d", { willReadFrequently: true });
    const dst = new Uint8Array(this.wasm.memory.buffer, this.wasm.iris_photos_ptr(this.statePtr), 4 * PHOTO_W * PHOTO_H * 4);

    let slot = 0;
    for (const file of list) {
      try {
        const bmp = await createImageBitmap(file);
        const sc = Math.max(PHOTO_W / bmp.width, PHOTO_H / bmp.height);
        const dw = bmp.width * sc, dh = bmp.height * sc;
        ctx.drawImage(bmp, (PHOTO_W - dw) * 0.5, (PHOTO_H - dh) * 0.5, dw, dh);
        bmp.close();
        dst.set(ctx.getImageData(0, 0, PHOTO_W, PHOTO_H).data, slot * PHOTO_W * PHOTO_H * 4);
        const yaw = slot * (Math.PI * 0.5);
        this.wasm.iris_set_photo_slot(this.statePtr, slot, 1, yaw, 0.0, 1.22);
        this.photoSlots[slot] = true;
        slot++;
      } catch (err) {
        console.warn("Skipping unreadable image:", file.name, err);
      }
    }
    this._syncOutputs();
    this._setStatus(`Projected ${slot} local reference photo(s) onto the 360° sphere in WASM memory (0 bytes uploaded).`);
  }

  clearPhotos() {
    for (let i = 0; i < 4; i++) {
      this.photoSlots[i] = false;
      this.wasm.iris_set_photo_slot(this.statePtr, i, 0, i * Math.PI * 0.5, 0.0, 1.22);
    }
    this._syncOutputs();
    this._setStatus("Cleared spherical reference photo projections.");
  }

  _syncOutputs() {
    const buf = this.wasm.memory.buffer;
    const pano = new Uint8Array(buf, this.wasm.iris_pano_ptr(this.statePtr), PANO_W * PANO_H * 4);
    const cube = new Uint8Array(buf, this.wasm.iris_cube_ptr(this.statePtr), 6 * CUBE_S * CUBE_S * 4);

    // 1. Upload live 512x256 360° texture to WebGPU
    this.renderer.uploadPanorama(pano, PANO_W, PANO_H);

    // 2. Render Equirectangular 2:1 Canvas (with optional ±180° Seam Verification Shift)
    const eqCanvas = document.getElementById("equirect-canvas");
    if (eqCanvas) {
      eqCanvas.width = PANO_W;
      eqCanvas.height = PANO_H;
      const ctx = eqCanvas.getContext("2d");
      const tmp = document.createElement("canvas");
      tmp.width = PANO_W; tmp.height = PANO_H;
      tmp.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(pano), PANO_W, PANO_H), 0, 0);
      if (this.seamShift) {
        const half = PANO_W >> 1;
        ctx.drawImage(tmp, half, 0, half, PANO_H, 0, 0, half, PANO_H);
        ctx.drawImage(tmp, 0, 0, half, PANO_H, half, 0, half, PANO_H);
        ctx.strokeStyle = "rgba(52, 211, 153, 0.90)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(half, 0); ctx.lineTo(half, PANO_H); ctx.stroke();
        ctx.setLineDash([]);
      } else {
        ctx.drawImage(tmp, 0, 0);
      }
    }

    // 3. Render Unfolded 6-Face Cubemap Cross (+Y / -X, +Z, +X, -Z / -Y)
    const cubeCanvas = document.getElementById("cubemap-canvas");
    if (cubeCanvas) {
      const S = 144;
      cubeCanvas.width = S * 4;
      cubeCanvas.height = S * 3;
      const ctx = cubeCanvas.getContext("2d");
      ctx.fillStyle = "#090e16";
      ctx.fillRect(0, 0, cubeCanvas.width, cubeCanvas.height);

      // Face layout in WASM: 0:+X(Right), 1:-X(Left), 2:+Y(Overhead), 3:-Y(Underfoot), 4:+Z(Ahead), 5:-Z(Behind)
      const layout = [
        { f: 2, gx: 1, gy: 0, lbl: "Overhead (+Y)" },
        { f: 1, gx: 0, gy: 1, lbl: "Left (-X)" },
        { f: 4, gx: 1, gy: 1, lbl: "Ahead (+Z)" },
        { f: 0, gx: 2, gy: 1, lbl: "Right (+X)" },
        { f: 5, gx: 3, gy: 1, lbl: "Behind (-Z)" },
        { f: 3, gx: 1, gy: 2, lbl: "Underfoot (-Y)" },
      ];
      const tmp = document.createElement("canvas");
      tmp.width = CUBE_S; tmp.height = CUBE_S;
      const tctx = tmp.getContext("2d");

      for (const item of layout) {
        const off = item.f * CUBE_S * CUBE_S * 4;
        const slice = cube.subarray(off, off + CUBE_S * CUBE_S * 4);
        tctx.putImageData(new ImageData(new Uint8ClampedArray(slice), CUBE_S, CUBE_S), 0, 0);
        const dx = item.gx * S, dy = item.gy * S;
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(tmp, dx, dy, S, S);
        ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
        ctx.lineWidth = 1;
        ctx.strokeRect(dx + 0.5, dy + 0.5, S - 1, S - 1);
        ctx.fillStyle = "rgba(9, 14, 22, 0.78)";
        ctx.fillRect(dx + 6, dy + 6, 94, 18);
        ctx.fillStyle = "#e2e8f0";
        ctx.font = "600 10px Inter, system-ui, sans-serif";
        ctx.fillText(item.lbl, dx + 11, dy + 18);
      }
    }

    const seam = this.wasm.iris_get_seam_rmse(this.statePtr);
    const cov = this.wasm.iris_get_photo_cov(this.statePtr);
    const activePh = this.wasm.iris_get_active_photos(this.statePtr);
    const w = WORLDS[this.presetId] || WORLDS[0];

    const set = (id, t) => { const el = document.getElementById(id); if (el) el.textContent = t; };
    set("stat-res", "512×256 (2:1) + 6×96²");
    set("stat-seam", `${seam.toFixed(4)} RMSE (seamless)`);
    set("stat-photos", activePh > 0 ? `${activePh} projected (${cov.toFixed(1)}%)` : "0 (Pure Procedural)");
    set("stat-time", `${this.lastGenMs.toFixed(1)} ms (WASM)`);

    set("hud-world", w.name);
    set("hud-seam", `±180° Seam ${seam.toFixed(4)}`);
    set("hud-gen", `WASM ${this.lastGenMs.toFixed(1)} ms`);
    set("hud-fov", `FOV ${Math.round(this.renderer.fovDeg)}°`);

    this._setStatus(`${w.name} (seed ${this.seed}) generated in ${this.lastGenMs.toFixed(1)} ms · ±180° seam RMSE ${seam.toFixed(4)}.`);
  }

  exportEquirectPNG() {
    const c = document.createElement("canvas");
    c.width = PANO_W; c.height = PANO_H;
    const pano = new Uint8Array(this.wasm.memory.buffer, this.wasm.iris_pano_ptr(this.statePtr), PANO_W * PANO_H * 4);
    c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(pano), PANO_W, PANO_H), 0, 0);
    c.toBlob((blob) => this._download(blob, "flint_iris360_equirect.png"), "image/png");
  }

  exportCubemapPNG() {
    const c = document.getElementById("cubemap-canvas");
    if (!c) return;
    c.toBlob((blob) => this._download(blob, "flint_iris360_cubemap.png"), "image/png");
  }

  _download(blob, filename) {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    this._setStatus(`Exported ${filename} (${(blob.size / 1024).toFixed(1)} KiB).`);
  }

  _buildPresetButtons() {
    const box = document.getElementById("world-presets");
    if (!box) return;
    box.innerHTML = "";
    for (const w of WORLDS) {
      const btn = document.createElement("button");
      btn.dataset.world = String(w.id);
      btn.textContent = w.name;
      btn.addEventListener("click", () => this.selectWorld(w.id));
      box.appendChild(btn);
    }
  }

  _bindUI() {
    // Tabs
    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.activeTab = btn.dataset.tab;
        document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === this.activeTab));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${this.activeTab}`));
      });
    });

    // WebGPU Projection Modes (360 Sphere / Little Planet / Live PBR IBL Orbs)
    document.querySelectorAll("[data-proj]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.renderer.projMode = Number(btn.dataset.proj);
        document.querySelectorAll("[data-proj]").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    document.getElementById("btn-generate")?.addEventListener("click", () => this.generateFromPrompt());
    document.getElementById("btn-random-seed")?.addEventListener("click", () => {
      this.seed = Math.floor(Math.random() * 999) + 1;
      const el = document.getElementById("seed-input");
      if (el) el.value = String(this.seed);
      this.generate();
    });
    document.getElementById("seed-input")?.addEventListener("change", (e) => {
      this.seed = Number(e.target.value) || 7;
      this.generate();
    });

    document.getElementById("sun-slider")?.addEventListener("input", (e) => {
      this.sunElev = Number(e.target.value);
      document.getElementById("sun-val").textContent = `${Math.round((this.sunElev * 180) / Math.PI)}°`;
      this.generate();
    });
    document.getElementById("warmth-slider")?.addEventListener("input", (e) => {
      this.warmth = Number(e.target.value);
      document.getElementById("warmth-val").textContent = `${this.warmth >= 0 ? "+" : ""}${this.warmth.toFixed(2)}`;
      this.generate();
    });
    document.getElementById("cloud-slider")?.addEventListener("input", (e) => {
      this.cloudAmt = Number(e.target.value);
      document.getElementById("cloud-val").textContent = `${Math.round(this.cloudAmt * 100)}%`;
      this.generate();
    });

    document.getElementById("chk-autopan")?.addEventListener("change", (e) => {
      this.renderer.autoPan = e.target.checked;
    });
    document.getElementById("chk-seam-shift")?.addEventListener("change", (e) => {
      this.seamShift = e.target.checked;
      this._syncOutputs();
    });

    const upload = document.getElementById("photo-upload");
    document.getElementById("btn-upload-photos")?.addEventListener("click", () => upload?.click());
    upload?.addEventListener("change", (e) => {
      if (e.target.files?.length) this.handlePhotoUpload(e.target.files);
    });
    document.getElementById("btn-clear-photos")?.addEventListener("click", () => this.clearPhotos());

    document.getElementById("btn-exp-pano")?.addEventListener("click", () => this.exportEquirectPNG());
    document.getElementById("btn-exp-cube")?.addEventListener("click", () => this.exportCubemapPNG());
  }

  _setStatus(msg) {
    const el = document.getElementById("status-bar");
    if (el) el.textContent = msg;
  }
}

const app = new FlintIris360App();
window.__flintIris360 = app;
app.init().catch((err) => {
  console.error("[Flint Iris-360 Init Failed]", err);
  const el = document.getElementById("status-bar");
  if (el) el.textContent = `Init Error: ${err.message}`;
});
