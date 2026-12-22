// Flint Walk-In — Pure-Mojo 1.3 WASM Scroll-Driven 3D Walk-In Website Engine
// Single time value t ∈ [0, 1] drives spline camera, swinging doors, elevator ascent,
// live 3D light/oven switches, floorplan minimap, and stop cards — forwards & backwards!

import { WalkInRenderer } from "./walkin_webgpu.js";

const VENUES = [
  {
    id: 0,
    brand: "KINGS & CO.",
    name: "Atelier Barbershop",
    switchA: "Pendant Globes",
    switchB: "Storefront Glow",
    ctaLabel: "Book a Precision Cut — $55",
    ctaConfirm: "Chair #1 reserved for Today at 4:30 PM · Kings & Co. Atelier.",
    stops: [
      { t: 0.00, tag: "01 · Night Street", title: "Step in from the rain", body: "Scroll down to approach the brass marquee and glowing barber pole on Rue Mercer." },
      { t: 0.36, tag: "02 · Brass Entrance", title: "The doors swing open", body: "Real-time 3D brass-framed glass doors part smoothly as your scroll advances — scroll back to watch them close." },
      { t: 0.68, tag: "03 · Marble Aisle", title: "Checkered marble & warm light", body: "Walk past walnut grooming stations and backlit brass mirrors. Flip the live room switches on the right." },
      { t: 0.98, tag: "04 · The Chair", title: "Your seat is ready", body: "Hand-stitched oxblood leather, hot towel finish, and zero rush. Reserve your chair directly." },
    ],
  },
  {
    id: 1,
    brand: "MAISON LÉON",
    name: "Parisian Bakery Tour",
    switchA: "Chandelier Lights",
    switchB: "Deck Oven Glow",
    ctaLabel: "Fill Croissant Box (6 pcs · €22)",
    ctaConfirm: "Added 6× Warm Beurre d'Isigny Croissants to your Maison Léon pickup box!",
    stops: [
      { t: 0.00, tag: "01 · Boulangerie Entry", title: "Warm butter & terracotta", body: "Scroll through Maison Léon's oak-beamed pastry room, rendered live in 20.6 KiB Pure-Mojo WASM." },
      { t: 0.35, tag: "02 · Marble Vitrine", title: "Fresh from the brass trays", body: "Pass flaky croissants and rustic sourdough boules arranged along the fluted-oak counter." },
      { t: 0.70, tag: "03 · Hearth Deck Ovens", title: "Flip the live oven switch", body: "Toggle Deck Oven Glow and Chandelier Lights to see real-time WebGPU 3D illumination shift immediately." },
      { t: 0.98, tag: "04 · Order Counter", title: "Build your morning box", body: "Pick up warm straight from the stone deck oven in 15 minutes." },
    ],
  },
  {
    id: 2,
    brand: "SOMMET 36",
    name: "Alpine Tower Ride",
    switchA: "Cabin Lighting",
    switchB: "Atrium & Pool Glow",
    ctaLabel: "Schedule Private Penthouse Tour",
    ctaConfirm: "Private glass-elevator residence tour confirmed · Sommet 36 Concierge.",
    stops: [
      { t: 0.00, tag: "Floor 01 · Granite Lobby", title: "Board the scenic elevator", body: "Scroll smoothly to ascend 36 floors inside Sommet's glass-and-mass-timber vertical shaft." },
      { t: 0.34, tag: "Floor 12 · Timber Atrium", title: "Double-height cedar terrace", body: "Glide past warm architectural timber decks suspended inside the sunlit tower spine." },
      { t: 0.67, tag: "Floor 24 · Sky Lounge", title: "Above the valley clouds", body: "Panoramic glazing opens onto snow-capped alpine silhouettes bathed in twilight." },
      { t: 1.00, tag: "Floor 36 · Rooftop Pool", title: "Infinity pool at the summit", body: "Heated turquoise waters overlooking the peaks. Step out onto the sky deck." },
    ],
  },
];

class FlintWalkInApp {
  constructor() {
    this.wasm = null;
    this.statePtr = 0;
    this.renderer = null;

    this.venueId = 0;
    this.targetT = 0.0;
    this.smoothT = 0.0;
    this.autoWalk = false;
    this.switchLights = true;
    this.switchOvens = true;

    this.parallaxX = 0;
    this.parallaxY = 0;
    this.targetPX = 0;
    this.targetPY = 0;
    this.reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this._t0 = performance.now();
    this._lastTs = performance.now();
  }

  async init() {
    this._bindUI();
    await this._loadWasm();

    const canvas = document.getElementById("stage-3d");
    this.renderer = new WalkInRenderer(canvas);
    await this.renderer.init();

    this.selectVenue(0);

    const tick = (now) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - this._lastTs) / 1000));
      this._lastTs = now;

      if (this.autoWalk) {
        this.targetT += dt * 0.14;
        if (this.targetT >= 1.0) {
          this.targetT = 1.0;
          this.autoWalk = false;
          this._syncAutoBtn();
        }
        const sc = document.getElementById("scrub-slider");
        if (sc) sc.value = String(Math.round(this.targetT * 1000));
      }

      const ease = this.reducedMotion ? 1.0 : Math.min(1.0, dt * 8.5);
      this.smoothT += (this.targetT - this.smoothT) * ease;
      this.parallaxX += (this.targetPX - this.parallaxX) * Math.min(1.0, dt * 6.0);
      this.parallaxY += (this.targetPY - this.parallaxY) * Math.min(1.0, dt * 6.0);

      this.wasm.wi_update(
        this.statePtr,
        this.smoothT,
        this.switchLights ? 1 : 0,
        this.switchOvens ? 1 : 0
      );

      const buf = this.wasm.memory.buffer;
      const vCnt = this.wasm.wi_get_vert_count(this.statePtr);
      const iCnt = this.wasm.wi_get_idx_count(this.statePtr);
      const lCnt = this.wasm.wi_get_light_count(this.statePtr);

      const verts = new Float32Array(buf, this.wasm.wi_verts_ptr(this.statePtr), Math.max(1, vCnt) * 10);
      const indices = new Uint32Array(buf, this.wasm.wi_indices_ptr(this.statePtr), Math.max(1, iCnt));
      const lights = new Float32Array(buf, this.wasm.wi_lights_ptr(this.statePtr), Math.max(1, lCnt) * 8);

      this.renderer.uploadGeometry(verts, vCnt, indices, iCnt);

      const eye = [
        this.wasm.wi_get_cam_x(this.statePtr) + this.parallaxX * 0.28,
        this.wasm.wi_get_cam_y(this.statePtr) + this.parallaxY * 0.16,
        this.wasm.wi_get_cam_z(this.statePtr),
      ];
      const tgt = [
        this.wasm.wi_get_tgt_x(this.statePtr) + this.parallaxX * 0.72,
        this.wasm.wi_get_tgt_y(this.statePtr) + this.parallaxY * 0.42,
        this.wasm.wi_get_tgt_z(this.statePtr),
      ];

      this.renderer.renderFrame(this.venueId, eye, tgt, lights, lCnt, (now - this._t0) / 1000);
      this._updateOverlayAndMinimap(vCnt, iCnt);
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
    const resp = await fetch("./flint_walkin.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_walkin.wasm (${resp.status})`);
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;

    const stateBytes = this.wasm.wi_state_size();
    const heapBase = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    this.statePtr = (heapBase + 15) & ~15;
    const needed = this.statePtr + stateBytes + 65536;
    if (needed > this.wasm.memory.buffer.byteLength) {
      this.wasm.memory.grow(Math.ceil((needed - this.wasm.memory.buffer.byteLength) / 65536));
    }
  }

  selectVenue(id) {
    this.venueId = id;
    this.targetT = 0.0;
    this.smoothT = 0.0;
    this.autoWalk = false;
    this.switchLights = true;
    this.switchOvens = true;
    this.wasm.wi_init(this.statePtr, id);

    const v = VENUES[id];
    document.querySelectorAll("[data-venue]").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.venue) === id);
    });
    document.getElementById("lbl-sw-a").textContent = v.switchA;
    document.getElementById("lbl-sw-b").textContent = v.switchB;
    document.getElementById("sw-lights").checked = true;
    document.getElementById("sw-ovens").checked = true;
    document.getElementById("venue-brand").textContent = v.brand;
    document.getElementById("cta-btn").textContent = v.ctaLabel;
    document.getElementById("cta-toast").textContent = "";
    document.getElementById("scrub-slider").value = "0";
    this._syncAutoBtn();

    // Render stop jump pills
    const bar = document.getElementById("stop-pills");
    bar.innerHTML = "";
    v.stops.forEach((st, idx) => {
      const btn = document.createElement("button");
      btn.dataset.stopIdx = String(idx);
      btn.textContent = st.tag;
      btn.addEventListener("click", () => {
        this.autoWalk = false;
        this._syncAutoBtn();
        this.targetT = st.t;
        document.getElementById("scrub-slider").value = String(Math.round(st.t * 1000));
      });
      bar.appendChild(btn);
    });
  }

  _syncAutoBtn() {
    const b = document.getElementById("btn-autowalk");
    if (!b) return;
    b.textContent = this.autoWalk ? "Pause Walk" : "Auto Walk";
    b.classList.toggle("active", this.autoWalk);
  }

  _updateOverlayAndMinimap(vCnt, iCnt) {
    const v = VENUES[this.venueId];
    const t = this.smoothT;

    // Pick closest active stop card from single time value t
    let activeIdx = 0;
    let bestD = 99;
    v.stops.forEach((st, idx) => {
      const d = Math.abs(t - st.t);
      if (d < bestD) { bestD = d; activeIdx = idx; }
    });
    const st = v.stops[activeIdx];
    document.getElementById("stop-tag").textContent = st.tag;
    document.getElementById("stop-title").textContent = st.title;
    document.getElementById("stop-body").textContent = st.body;
    document.getElementById("cta-wrap").classList.toggle("show", t > 0.78);

    document.querySelectorAll("#stop-pills button").forEach((b, i) => {
      b.classList.toggle("active", i === activeIdx);
    });

    const pct = Math.round(t * 100);
    const doorPct = Math.round(this.wasm.wi_get_door_open(this.statePtr) * 100);
    const floorNum = this.wasm.wi_get_floor_num(this.statePtr);

    document.getElementById("hud-venue").textContent = v.name;
    document.getElementById("hud-progress").textContent = this.venueId === 2
      ? `Floor ${floorNum} / 36 (${pct}%)`
      : (this.venueId === 0 ? `Walk ${pct}% · Doors ${doorPct}%` : `Tour ${pct}%`);
    document.getElementById("hud-geom").textContent = `${Math.round(iCnt / 3)} tris`;
    document.getElementById("hud-fps").textContent = `${this.renderer.fps || 60} FPS`;

    // Draw crisp top-down floorplan / vertical shaft minimap
    const mm = document.getElementById("minimap-canvas");
    if (mm) {
      const ctx = mm.getContext("2d");
      const W = mm.width, H = mm.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "rgba(10, 15, 24, 0.90)";
      ctx.fillRect(0, 0, W, H);

      ctx.strokeStyle = "rgba(251, 191, 36, 0.35)";
      ctx.lineWidth = 1.2;
      if (this.venueId === 2) {
        // Vertical elevator shaft minimap
        ctx.strokeRect(W * 0.32, 10, W * 0.36, H - 20);
        for (const fy of [0.10, 0.38, 0.66, 0.90]) {
          ctx.beginPath(); ctx.moveTo(W * 0.22, H * fy); ctx.lineTo(W * 0.78, H * fy); ctx.stroke();
        }
      } else {
        // Top-down architectural room plan
        ctx.strokeRect(18, 12, W - 36, H - 24);
        ctx.beginPath(); ctx.moveTo(18, H * 0.45); ctx.lineTo(W - 18, H * 0.45); ctx.stroke();
      }

      const mu = this.wasm.wi_get_mini_u(this.statePtr);
      const mv = this.wasm.wi_get_mini_v(this.statePtr);
      const px = 18 + mu * (W - 36);
      const py = H - 14 - mv * (H - 28);
      ctx.fillStyle = "#fbbf24";
      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _bindUI() {
    document.querySelectorAll("[data-venue]").forEach((btn) => {
      btn.addEventListener("click", () => this.selectVenue(Number(btn.dataset.venue)));
    });

    document.getElementById("btn-autowalk")?.addEventListener("click", () => {
      if (this.targetT >= 0.99) this.targetT = 0.0;
      this.autoWalk = !this.autoWalk;
      this._syncAutoBtn();
    });

    document.getElementById("scrub-slider")?.addEventListener("input", (e) => {
      this.autoWalk = false;
      this._syncAutoBtn();
      this.targetT = Number(e.target.value) / 1000;
    });

    document.getElementById("sw-lights")?.addEventListener("change", (e) => {
      this.switchLights = e.target.checked;
    });
    document.getElementById("sw-ovens")?.addEventListener("change", (e) => {
      this.switchOvens = e.target.checked;
    });

    document.getElementById("cta-btn")?.addEventListener("click", () => {
      const v = VENUES[this.venueId];
      document.getElementById("cta-toast").textContent = v.ctaConfirm;
    });

    // Wheel anywhere on the stage scrubs the walk forwards & backwards!
    window.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.autoWalk = false;
      this._syncAutoBtn();
      this.targetT = Math.max(0.0, Math.min(1.0, this.targetT + e.deltaY * 0.00055));
      const sc = document.getElementById("scrub-slider");
      if (sc) sc.value = String(Math.round(this.targetT * 1000));
    }, { passive: false });

    // Subtle look-around parallax with pointer
    window.addEventListener("pointermove", (e) => {
      this.targetPX = (e.clientX / Math.max(1, window.innerWidth) - 0.5) * 2.0;
      this.targetPY = -(e.clientY / Math.max(1, window.innerHeight) - 0.5) * 2.0;
    });

    // Arrow keys / Space support
    window.addEventListener("keydown", (e) => {
      if (e.code === "ArrowDown" || e.code === "ArrowRight") {
        this.autoWalk = false; this._syncAutoBtn();
        this.targetT = Math.min(1.0, this.targetT + 0.08);
        document.getElementById("scrub-slider").value = String(Math.round(this.targetT * 1000));
      } else if (e.code === "ArrowUp" || e.code === "ArrowLeft") {
        this.autoWalk = false; this._syncAutoBtn();
        this.targetT = Math.max(0.0, this.targetT - 0.08);
        document.getElementById("scrub-slider").value = String(Math.round(this.targetT * 1000));
      }
    });
  }
}

const app = new FlintWalkInApp();
window.__flintWalkIn = app;
app.init().catch((err) => {
  console.error("[Flint Walk-In Init Failed]", err);
});
