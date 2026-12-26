// Flint Pascal — Synchronized 2D/3D Split Architectural & Scan-to-BIM Editor
// Powered by 100% Pure Mojo 1.3 Freestanding WASM (22.6 KiB) + WebGPU + Live MCP JSON-RPC 2.0
import { FlintPascalRenderer } from "./webgpu_renderer.js";
import { FlintPlan2DRenderer } from "./plan2d_renderer.js";
import { ProceduralNatureAudio } from "./nature_audio.js";

const NODE_STRIDE = 16;
const KIND_META = {
  site: { id: 0, sx: 18, sy: 0.1, sz: 14, mat: "terrain" },
  building: { id: 1, sx: 11.6, sy: 2.8, sz: 8.6, mat: "structure" },
  level: { id: 2, sx: 11.6, sy: 2.8, sz: 8.6, mat: "level" },
  wall: { id: 4, sx: 4.5, sy: 2.75, sz: 0.22, mat: "plaster_masonry" },
  slab: { id: 5, sx: 12.2, sy: 0.22, sz: 9.2, mat: "concrete" },
  ceiling: { id: 6, sx: 11.4, sy: 0.14, sz: 8.4, mat: "gypsum" },
  roof: { id: 7, sx: 12.4, sy: 1.85, sz: 9.4, mat: "terracotta_tile" },
  skylight: { id: 10, sx: 1.4, sy: 0.18, sz: 1.2, mat: "triple_glass" },
  column: { id: 11, sx: 0.34, sy: 2.75, sz: 0.34, mat: "reinforced_concrete" },
  beam: { id: 12, sx: 5.0, sy: 0.32, sz: 0.28, mat: "structural_steel" },
  stair: { id: 14, sx: 3.1, sy: 2.8, sz: 1.1, mat: "oak_timber" },
  door: { id: 17, sx: 0.96, sy: 2.12, sz: 0.22, mat: "oak" },
  window: { id: 18, sx: 1.5, sy: 1.3, sz: 0.22, mat: "low_e_glass" },
  hvac_equipment: { id: 22, sx: 1.1, sy: 0.85, sz: 0.85, mat: "steel" },
  duct_segment: { id: 23, sx: 4.2, sy: 0.32, sz: 0.36, mat: "galvanized_steel" },
  pipe_segment: { id: 26, sx: 3.4, sy: 0.14, sz: 0.14, mat: "copper" },
  solar_panel: { id: 30, sx: 2.2, sy: 0.08, sz: 1.15, mat: "monocrystalline_si" },
  robot: { id: 38, sx: 0.65, sy: 0.95, sz: 0.65, mat: "anodized_alu" },
  scan: { id: 39, sx: 10, sy: 3.2, sz: 7, mat: "point_cloud" },
  floor_wood: { id: 40, sx: 4.0, sy: 0.04, sz: 4.0, mat: "oak_parquet" },
  floor_tile: { id: 41, sx: 3.2, sy: 0.04, sz: 2.8, mat: "porcelain_tile" },
  bed: { id: 42, sx: 2.1, sy: 0.65, sz: 1.75, mat: "oak_linen" },
  sofa: { id: 43, sx: 2.4, sy: 0.82, sz: 0.95, mat: "warm_boucle" },
  table: { id: 44, sx: 2.0, sy: 0.76, sz: 1.0, mat: "solid_oak" },
  counter: { id: 45, sx: 2.4, sy: 0.9, sz: 0.65, mat: "quartz_cabinet" },
  bath: { id: 46, sx: 1.75, sy: 0.58, sz: 0.85, mat: "ceramic" },
  tree: { id: 47, sx: 1.9, sy: 3.8, sz: 1.9, mat: "foliage" },
  canopy: { id: 48, sx: 2.1, sy: 0.65, sz: 1.15, mat: "standing_seam_green" },
  stove: { id: 49, sx: 0.65, sy: 1.15, sz: 0.65, mat: "cast_iron_green" },
  deck: { id: 50, sx: 8.0, sy: 0.18, sz: 3.4, mat: "weathered_cedar" },
  boulder: { id: 51, sx: 1.6, sy: 0.9, sz: 1.4, mat: "mossy_granite" },
  birch: { id: 52, sx: 2.8, sy: 6.2, sz: 2.8, mat: "silver_birch" },
  lamp: { id: 53, sx: 0.45, sy: 0.25, sz: 0.45, mat: "warm_led_2700k" },
};
const ID_TO_KIND = Object.fromEntries(Object.entries(KIND_META).map(([k, v]) => [v.id, k]));
const PROV_TO_ID = { measured: 0, inferred: 1, unknown: 2, proposed: 3 };
const ID_TO_PROV = ["measured", "inferred", "unknown", "proposed"];
const DIAG_NAMES = {
  1: ["ERROR", "INVALID_OPENING_HOST", "Opening must be hosted in an active wall"],
  2: ["WARN", "IBC_MIN_HEIGHT", "Height below IBC 2.286m minimum"],
  3: ["ERROR", "IBC_DOOR_WIDTH", "Door clear width below IBC/ADA 0.81m minimum"],
  4: ["ERROR", "MEP_STRUCTURAL_CLASH", "Hard 3D clash between MEP & structural element"],
  5: ["WARN", "SCAN_DRIFT_HIGH", "Inferred element exceeds 50mm scan RMSE tolerance"],
};

class BimAuthority {
  constructor() {
    this.project = "2025 German Cozy House";
    this.nodes = [];
    this.rooms = [];
    this.nextId = 1;
    this.history = [];
    this.cursor = 0;
    this.selectedId = -1;
    this.diags = [];
  }

  reset(projectName) {
    this.project = projectName;
    this.nodes = [];
    this.rooms = [];
    this.nextId = 1;
    this.history = [];
    this.cursor = 0;
    this.selectedId = -1;
    this.diags = [];
  }

  _record(op, nodeId, author, reason, before, after) {
    this.history.length = this.cursor;
    this.history.push({ tx: this.history.length + 1, op, nodeId, author, reason, before, after });
    this.cursor = this.history.length;
  }

  createNode(spec, author = "human", reason = "create") {
    const meta = KIND_META[spec.kind] || KIND_META.wall;
    const node = {
      id: this.nextId++,
      kind: spec.kind || "wall",
      name: spec.name || `${spec.kind || "wall"} #${this.nextId - 1}`,
      host_id: spec.host_id ?? -1,
      level_id: spec.level_id ?? 1,
      provenance: spec.provenance || "proposed",
      x: Number(spec.x ?? 0),
      y: Number(spec.y ?? 0),
      z: Number(spec.z ?? 0),
      yaw: Number(spec.yaw ?? 0),
      sx: Number(spec.sx ?? meta.sx),
      sy: Number(spec.sy ?? meta.sy),
      sz: Number(spec.sz ?? meta.sz),
      rmse_m: Number(spec.rmse_m ?? 0),
      material: spec.material || meta.mat,
      author,
      alive: true,
    };
    this.nodes.push(node);
    this._record("create", node.id, author, reason, null, structuredClone(node));
    return node;
  }

  getNode(id) {
    return this.nodes.find((n) => n.id === id && n.alive) || null;
  }

  updateNode(id, patch, author = "human", reason = "update") {
    const n = this.getNode(id);
    if (!n) return null;
    const before = structuredClone(n);
    Object.assign(n, patch, { id, alive: true, author });
    this._record("update", id, author, reason, before, structuredClone(n));
    return n;
  }

  deleteNode(id, author = "human", reason = "delete") {
    const n = this.getNode(id);
    if (!n) return false;
    const before = structuredClone(n);
    n.alive = false;
    this._record("delete", id, author, reason, before, null);
    if (this.selectedId === id) this.selectedId = -1;
    return true;
  }

  undo() {
    if (this.cursor <= 0) return false;
    const tx = this.history[--this.cursor];
    const idx = this.nodes.findIndex((n) => n.id === tx.nodeId);
    if (idx < 0) return false;
    if (tx.before === null) this.nodes[idx].alive = false;
    else this.nodes[idx] = structuredClone(tx.before);
    return true;
  }

  redo() {
    if (this.cursor >= this.history.length) return false;
    const tx = this.history[this.cursor++];
    const idx = this.nodes.findIndex((n) => n.id === tx.nodeId);
    if (idx < 0) return false;
    if (tx.after === null) this.nodes[idx].alive = false;
    else this.nodes[idx] = structuredClone(tx.after);
    return true;
  }

  activeNodes() {
    return this.nodes.filter((n) => n.alive);
  }

  provenanceCounts() {
    const c = { measured: 0, inferred: 0, unknown: 0, proposed: 0 };
    for (const n of this.activeNodes()) c[n.provenance] = (c[n.provenance] || 0) + 1;
    return c;
  }
}

class FlintPascalApp {
  constructor() {
    this.auth = new BimAuthority();
    this.preset = "cozy_house";
    this.layout = "split"; // "2d" | "3d" | "split"
    this.theme = "studio"; // "studio" | "dark"
    this.tool = "select";
    this.renderMode = 0;   // 0=Studio PBR, 1=Provenance, 2=Clash
    this.showRoof = false; // Open architectural cutaway by default!
    this.showRooms = true;
    this.sectionCutY = 8.0;
    this.wallDragStart = null;
    this.wasm = null;
    this.statePtr = 0;
    this.lastWasmMs = 0;
    this.ransacMs = 0;
    this.ransacRmseMm = 0;
    this.scanXyzCache = null;
    this.scanCountCache = 0;
    this.cinemaMode = false;
    this.autoOrbit = false;
    this.keysDown = new Set();
    this.audio = new ProceduralNatureAudio();
  }

  async boot() {
    const canvas3d = document.getElementById("viewport");
    const canvas2d = document.getElementById("viewport2d");
    this.renderer = new FlintPascalRenderer(canvas3d);
    this.plan2d = new FlintPlan2DRenderer(canvas2d);
    await this.renderer.init();
    await this._loadWasm();
    this._bindControls(canvas3d, canvas2d);
    this.loadPreset("cozy_house");
    this._renderLoop();
  }

  async _loadWasm() {
    const env = {
      sin: Math.sin, sinf: Math.sin,
      cos: Math.cos, cosf: Math.cos,
      tan: Math.tan, tanf: Math.tan,
      asin: Math.asin, asinf: Math.asin,
      acos: Math.acos, acosf: Math.acos,
      atan: Math.atan, atanf: Math.atan,
      atan2: Math.atan2, atan2f: Math.atan2,
      sqrt: Math.sqrt, sqrtf: Math.sqrt,
      exp: Math.exp, expf: Math.exp,
      log: Math.log, logf: Math.log,
      pow: Math.pow, powf: Math.pow,
      floor: Math.floor, floorf: Math.floor,
      ceil: Math.ceil, ceilf: Math.ceil,
      round: Math.round, roundf: Math.round,
      fabs: Math.abs, fabsf: Math.abs,
      fmin: Math.min, fminf: Math.min,
      fmax: Math.max, fmaxf: Math.max,
      fmod: (a, b) => a % b, fmodf: (a, b) => a % b,
      fma: (a, b, c) => a * b + c, fmaf: (a, b, c) => Math.fround(a * b + c),
      trunc: Math.trunc, truncf: Math.trunc,
      exp2: (x) => Math.pow(2, x), exp2f: (x) => Math.pow(2, x),
      log2: Math.log2, log2f: Math.log2,
      hypot: Math.hypot, hypotf: Math.hypot,
      copysign: (x, y) => Math.sign(y) * Math.abs(x), copysignf: (x, y) => Math.sign(y) * Math.abs(x),
      sinh: Math.sinh, sinhf: Math.sinh,
      cosh: Math.cosh, coshf: Math.cosh,
      tanh: Math.tanh, tanhf: Math.tanh,
    };
    const resp = await fetch("./flint_pascal.wasm?v=5");
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, { env });
    this.wasm = instance.exports;
    this.wasmSizeKiB = (bytes.byteLength / 1024).toFixed(1);

    const stateBytes = this.wasm.fp_state_size();
    const heapBase = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    const needed = heapBase + stateBytes + 65536;
    const curBytes = this.wasm.memory.buffer.byteLength;
    if (needed > curBytes) {
      this.wasm.memory.grow(Math.ceil((needed - curBytes) / 65536));
    }
    this.statePtr = (heapBase + 15) & ~15;
    this.wasm.fp_init(this.statePtr);
  }

  _f32(ptr, len) { return new Float32Array(this.wasm.memory.buffer, ptr, len); }
  _u32(ptr, len) { return new Uint32Array(this.wasm.memory.buffer, ptr, len); }
  _i32(ptr, len) { return new Int32Array(this.wasm.memory.buffer, ptr, len); }

  loadPreset(name) {
    this.preset = name;
    document.getElementById("preset-select").value = name;
    if (name === "cozy_house") {
      this._seedCozyHouseScene();
    } else if (name === "lakeside_villa") {
      this._seedLakesideVillaScene();
    } else {
      this._seedScanToBimHallScene();
    }
  }

  _seedLakesideVillaScene() {
    this.auth.reset("Lakeside Timber Villa");
    this.showRoof = true;
    this.renderer.hasLake = true;
    this.renderer.mistDensity = 0.020;
    this.renderer.sunHour = 9.4;
    this.renderer.showScan = false;
    this.renderer.showEdges = false;
    this.plan2d.hasLake = true;
    document.getElementById("slider-sun").value = "9.4";
    document.getElementById("val-sun").textContent = "09:24";
    this.renderer.camera = { yaw: 0.46, pitch: 0.22, dist: 14.5, target: [-0.8, 1.4, 0.5], mode: "persp" };
    this._syncToggleButtons();

    const scanPts = this.wasm.fp_generate_demo_scan(this.statePtr);
    const sXyz = this._f32(this.wasm.fp_scan_xyz_ptr(this.statePtr), scanPts * 3);
    const sCol = this._f32(this.wasm.fp_scan_rgba_ptr(this.statePtr), scanPts * 4);
    this.scanXyzCache = new Float32Array(sXyz);
    this.scanCountCache = scanPts;
    this.renderer.uploadScan(sXyz, sCol, scanPts);

    const add = (spec) => this.auth.createNode(spec, "human", "preset_lakeside_villa");

    // 1. Weathered Cedar Lakeside Boardwalk Deck overhanging the rippling misty lake + Concrete Plinth
    add({ kind: "slab", name: "Villa Foundation", x: 0.2, y: -0.22, z: -2.2, sx: 11.4, sy: 0.22, sz: 7.4, provenance: "measured" });
    add({ kind: "deck", name: "Lakeside Cedar Boardwalk", x: 1.6, y: -0.14, z: 3.1, sx: 9.6, sy: 0.18, sz: 3.8, provenance: "proposed" });
    add({ kind: "deck", name: "East Pier Lounge", x: 5.4, y: -0.14, z: 5.8, sx: 3.4, sy: 0.18, sz: 4.8, provenance: "proposed" });

    // 2. Interior Oak & Spa Stone Floor Finishes
    add({ kind: "floor_wood", name: "Great Room Oak", x: 2.2, y: 0.0, z: -2.2, sx: 6.4, sy: 0.04, sz: 6.8, provenance: "proposed" });
    add({ kind: "floor_wood", name: "Master Lake Suite Oak", x: -3.2, y: 0.0, z: -1.1, sx: 4.2, sy: 0.04, sz: 4.6, provenance: "proposed" });
    add({ kind: "floor_tile", name: "Spa Bath Stone", x: -3.2, y: 0.0, z: -4.4, sx: 4.2, sy: 0.04, sz: 2.2, provenance: "proposed" });

    // 3. Modern Glass-and-Timber Villa Walls (with wide panoramic lakefront windows!)
    const h = 3.05, th = 0.22;
    const wNorth = add({ kind: "wall", name: "Forest North Wall", x: 0.2, y: 0, z: -5.7, yaw: 0, sx: 11.0, sy: h, sz: th, provenance: "measured" });
    const wSouth = add({ kind: "wall", name: "Lakefront Glass Facade", x: 0.2, y: 0, z: 1.3, yaw: 0, sx: 11.0, sy: h, sz: th, provenance: "measured" });
    const wWest  = add({ kind: "wall", name: "West Birch Wall", x: -5.2, y: 0, z: -2.2, yaw: Math.PI * 0.5, sx: 7.2, sy: h, sz: th, provenance: "measured" });
    const wEast  = add({ kind: "wall", name: "East Cedar Wall", x: 5.6, y: 0, z: -2.2, yaw: Math.PI * 0.5, sx: 7.2, sy: h, sz: th, provenance: "measured" });
    const pMid   = add({ kind: "wall", name: "Suite Divider Wall", x: -1.0, y: 0, z: -2.2, yaw: Math.PI * 0.5, sx: 6.8, sy: h, sz: 0.16, provenance: "inferred" });
    const pSpa   = add({ kind: "wall", name: "Spa Bath Partition", x: -3.1, y: 0, z: -3.3, yaw: 0, sx: 4.2, sy: h, sz: 0.16, provenance: "inferred" });

    // Panoramic Lakefront Glazing & Sliding Deck Doors
    add({ kind: "window", name: "Panoramic Lake Window L", host_id: wSouth.id, x: -3.1, y: 0.25, z: 1.3, yaw: 0, sx: 3.1, sy: 2.45, sz: th, provenance: "proposed" });
    add({ kind: "window", name: "Panoramic Lake Window R", host_id: wSouth.id, x: 1.2, y: 0.25, z: 1.3, yaw: 0, sx: 3.4, sy: 2.45, sz: th, provenance: "proposed" });
    add({ kind: "door",   name: "Cedar Deck Slider", host_id: wSouth.id, x: 4.1, y: 0, z: 1.3, yaw: 0, sx: 1.7, sy: 2.55, sz: th, provenance: "proposed" });
    add({ kind: "window", name: "East Cove Window", host_id: wEast.id, x: 5.6, y: 0.45, z: -1.4, yaw: Math.PI * 0.5, sx: 2.6, sy: 2.15, sz: th, provenance: "proposed" });
    add({ kind: "window", name: "Forest North Window", host_id: wNorth.id, x: 2.2, y: 0.75, z: -5.7, yaw: 0, sx: 2.8, sy: 1.65, sz: th, provenance: "proposed" });
    add({ kind: "door",   name: "Suite Door", host_id: pMid.id, x: -1.0, y: 0, z: -1.8, yaw: Math.PI * 0.5, sx: 0.95, sy: 2.2, sz: 0.18, provenance: "proposed" });
    add({ kind: "door",   name: "Spa Door", host_id: pSpa.id, x: -2.0, y: 0, z: -3.3, yaw: 0, sx: 0.90, sy: 2.2, sz: 0.18, provenance: "proposed" });

    // 4. Furnished Interior + Warm Glowing 2700K Pendant Lamps + Outdoor Bistro Set on Cedar Deck
    add({ kind: "sofa", name: "Lakeside Lounge Sofa", x: 1.6, y: 0.04, z: -0.6, yaw: 0, sx: 2.9, sy: 0.82, sz: 1.0, provenance: "proposed" });
    add({ kind: "table", name: "Oak Coffee Table", x: 1.6, y: 0.04, z: -2.0, yaw: 0, sx: 1.3, sy: 0.44, sz: 0.75, provenance: "proposed" });
    add({ kind: "counter", name: "Cedar Kitchen Island", x: 3.4, y: 0.04, z: -3.9, yaw: 0, sx: 3.2, sy: 0.92, sz: 0.95, provenance: "proposed" });
    add({ kind: "table", name: "Lakeview Dining Table", x: 4.1, y: 0.04, z: -1.4, yaw: Math.PI * 0.5, sx: 2.2, sy: 0.76, sz: 1.0, provenance: "proposed" });
    add({ kind: "stove", name: "Nordic Hearth Stove", x: 0.0, y: 0.04, z: -4.8, yaw: 0, sx: 0.7, sy: 1.2, sz: 0.7, provenance: "proposed" });
    add({ kind: "bed", name: "Lakeview King Bed", x: -3.3, y: 0.04, z: -1.2, yaw: 0, sx: 2.2, sy: 0.65, sz: 1.9, provenance: "proposed" });
    add({ kind: "bath", name: "Spa Soaking Tub", x: -3.5, y: 0.04, z: -4.5, yaw: 0, sx: 1.8, sy: 0.58, sz: 0.9, provenance: "proposed" });
    add({ kind: "table", name: "Deck Bistro Table", x: 5.2, y: 0.04, z: 4.6, yaw: 0.2, sx: 1.05, sy: 0.74, sz: 1.05, provenance: "proposed" });
    // Warm golden interior architectural lamps glowing through the lakefront glass!
    add({ kind: "lamp", name: "Great Room Pendant 1", x: 1.6, y: 2.45, z: -1.2, sx: 0.45, sy: 0.25, sz: 0.45, provenance: "proposed" });
    add({ kind: "lamp", name: "Kitchen Island Pendant", x: 3.4, y: 2.45, z: -3.9, sx: 0.55, sy: 0.22, sz: 0.35, provenance: "proposed" });
    add({ kind: "lamp", name: "Suite Warm Lamp", x: -3.2, y: 2.40, z: -1.2, sx: 0.42, sy: 0.24, sz: 0.42, provenance: "proposed" });

    // 5. Overhanging Cantilevered Roof + Timber Deck Columns
    add({ kind: "roof", name: "Modern Gable Villa Roof", x: 0.2, y: 3.05, z: -1.7, yaw: 0, sx: 12.6, sy: 1.65, sz: 9.6, level_id: 2, provenance: "proposed" });
    add({ kind: "column", name: "Deck Post West", x: -2.8, y: 0.0, z: 3.6, sx: 0.22, sy: 3.05, sz: 0.22, provenance: "proposed" });
    add({ kind: "column", name: "Deck Post East", x: 5.8, y: 0.0, z: 3.6, sx: 0.22, sy: 3.05, sz: 0.22, provenance: "proposed" });

    // 6. Mossy Shoreline Boulders hugging the curved lake edge!
    add({ kind: "boulder", name: "Shore Boulder W1", x: -5.8, y: -0.22, z: 3.5, yaw: 0.4, sx: 2.3, sy: 1.15, sz: 1.8, provenance: "measured" });
    add({ kind: "boulder", name: "Shore Boulder W2", x: -3.6, y: -0.22, z: 4.5, yaw: 1.2, sx: 1.8, sy: 0.85, sz: 1.5, provenance: "measured" });
    add({ kind: "boulder", name: "Shore Boulder W3", x: -8.2, y: -0.22, z: 3.8, yaw: 2.1, sx: 2.8, sy: 1.35, sz: 2.2, provenance: "measured" });
    add({ kind: "boulder", name: "Shore Boulder C1", x: 0.2,  y: -0.22, z: 5.0, yaw: 0.8, sx: 1.5, sy: 0.72, sz: 1.3, provenance: "measured" });
    add({ kind: "boulder", name: "Shore Boulder E1", x: 8.6,  y: -0.22, z: 3.2, yaw: 1.7, sx: 2.4, sy: 1.15, sz: 1.9, provenance: "measured" });

    // 7. Layered Birch & Pine Forest framing the misty cove (matching the lakeside woodland mood!)
    add({ kind: "birch", name: "Lakeside Silver Birch 1", x: -7.4, y: -0.22, z: 1.4, yaw: 0.3, sx: 3.0, sy: 6.8, sz: 3.0, provenance: "measured" });
    add({ kind: "birch", name: "Lakeside Silver Birch 2", x: -10.2, y: -0.22, z: 3.2, yaw: 1.1, sx: 3.4, sy: 7.4, sz: 3.4, provenance: "measured" });
    add({ kind: "tree",  name: "Cove Spruce West",        x: -8.8, y: -0.22, z: -1.8, yaw: 0.7, sx: 3.2, sy: 6.4, sz: 3.2, provenance: "measured" });
    add({ kind: "birch", name: "Forest Birch North",      x: -4.6, y: -0.22, z: -8.2, yaw: 2.0, sx: 3.2, sy: 7.0, sz: 3.2, provenance: "measured" });
    add({ kind: "tree",  name: "Forest Pine North",       x: 1.8,  y: -0.22, z: -8.8, yaw: 0.5, sx: 3.4, sy: 7.2, sz: 3.4, provenance: "measured" });
    add({ kind: "birch", name: "Deck Edge Birch East",    x: 7.8,  y: -0.22, z: 1.8, yaw: 1.5, sx: 2.8, sy: 6.6, sz: 2.8, provenance: "measured" });
    add({ kind: "tree",  name: "Shoreline Pine East",     x: 9.6,  y: -0.22, z: -1.2, yaw: 0.9, sx: 3.2, sy: 6.5, sz: 3.2, provenance: "measured" });

    this.auth.rooms = [
      { name: "Lakeside Great Room", area_m2: 42.5, x: 2.2, z: -1.8, color: "#34d399" },
      { name: "Master Lake Suite",   area_m2: 19.2, x: -3.2, z: -1.1, color: "#60a5fa" },
      { name: "Spa Bath",            area_m2: 9.4,  x: -3.2, z: -4.4, color: "#38bdf8" },
      { name: "Cedar Lake Deck",     area_m2: 36.5, x: 1.6, z: 3.1, color: "#f59e0b" },
    ];

    this.syncToWasmAndRender();
    this.plan2d.fitBounds(this.auth.activeNodes());
    this._logMcp("System", `Loaded Lakeside Timber Villa (${this.auth.activeNodes().length} nodes · Misty WebGPU Lake · 2K PCF Shadows)`);
  }

  enterCinemaMode(ensureLakeside = true) {
    if (ensureLakeside && this.preset !== "lakeside_villa") {
      this.loadPreset("lakeside_villa");
    }
    this.cinemaMode = true;
    this.showRoof = true;
    this.showRooms = false;
    this.renderer.showEdges = false;
    this.renderer.showScan = false;
    this._syncToggleButtons();
    document.body.classList.add("cinema-mode");
    this.setCinemaView("deck");
    this.syncToWasmAndRender();
  }

  exitCinemaMode() {
    this.cinemaMode = false;
    this.autoOrbit = false;
    this.showRooms = true;
    document.body.classList.remove("cinema-mode");
    document.getElementById("btn-auto-orbit").classList.remove("active");
    this.syncToWasmAndRender();
    setTimeout(() => this.plan2d.fitBounds(this.auth.activeNodes()), 30);
  }

  setCinemaView(viewName) {
    document.querySelectorAll("#btn-cam-deck,#btn-cam-hero,#btn-cam-aerial").forEach((b) => b.classList.remove("active"));
    if (viewName === "deck") {
      // Eye-level standing on the weathered cedar boardwalk looking across the misty lake, boulders & birches!
      this.renderer.camera = { yaw: 1.02, pitch: 0.07, dist: 9.2, target: [-2.6, 1.05, 1.8], mode: "persp" };
      document.getElementById("btn-cam-deck").classList.add("active");
    } else if (viewName === "hero") {
      // Lakefront Hero 3/4 view across the rippling water toward the glowing glass villa & birch forest
      this.renderer.camera = { yaw: 0.34, pitch: 0.14, dist: 15.8, target: [0.2, 1.35, 0.2], mode: "persp" };
      document.getElementById("btn-cam-hero").classList.add("active");
    } else {
      // Aerial Villa overview
      this.renderer.camera = { yaw: 0.42, pitch: 0.56, dist: 21.0, target: [0.2, 0.8, 0.4], mode: "persp" };
      document.getElementById("btn-cam-aerial").classList.add("active");
    }
  }

  _seedCozyHouseScene() {
    this.auth.reset("2025 German Cozy House");
    this.showRoof = false;
    this.renderer.hasLake = false;
    this.renderer.mistDensity = 0.0;
    this.renderer.sunHour = 14.5;
    this.renderer.showEdges = true;
    this.renderer.showScan = false;
    this.plan2d.hasLake = false;
    document.getElementById("slider-sun").value = "14.5";
    document.getElementById("val-sun").textContent = "14:30";
    this.renderer.camera = { yaw: 0.08, pitch: 0.72, dist: 16.5, target: [0, 0.7, 0.2], mode: "persp" };
    this._syncToggleButtons();

    // Generate measured scan cloud in background so clicking "Scan" or "Run RANSAC" works instantly
    const scanPts = this.wasm.fp_generate_demo_scan(this.statePtr);
    const sXyz = this._f32(this.wasm.fp_scan_xyz_ptr(this.statePtr), scanPts * 3);
    const sCol = this._f32(this.wasm.fp_scan_rgba_ptr(this.statePtr), scanPts * 4);
    this.scanXyzCache = new Float32Array(sXyz);
    this.scanCountCache = scanPts;
    this.renderer.uploadScan(sXyz, sCol, scanPts);

    const add = (spec) => this.auth.createNode(spec, "human", "preset_cozy_house");

    // 1. Foundation Plinth & Outdoor Patio Apron
    add({ kind: "slab", name: "Foundation Plinth", x: 0, y: -0.22, z: 0, sx: 12.0, sy: 0.22, sz: 8.8, provenance: "measured" });
    add({ kind: "slab", name: "Garden Terrace", x: 4.5, y: -0.20, z: -5.2, sx: 3.0, sy: 0.20, sz: 1.8, provenance: "proposed" });

    // 2. Room Floor Finishes (Oak Parquet & Ceramic Tile)
    add({ kind: "floor_wood", name: "Main Bedroom Oak", x: -3.9, y: 0.0, z: -2.4, sx: 3.8, sy: 0.03, sz: 3.6, provenance: "proposed" });
    add({ kind: "floor_tile", name: "Utility Tile", x: -0.5, y: 0.0, z: -2.6, sx: 2.6, sy: 0.03, sz: 3.2, provenance: "proposed" });
    add({ kind: "floor_tile", name: "Bathroom Tile", x: -3.9, y: 0.0, z: 0.4, sx: 3.8, sy: 0.03, sz: 2.2, provenance: "proposed" });
    add({ kind: "floor_wood", name: "Guest & Study Oak", x: -3.9, y: 0.0, z: 2.8, sx: 3.8, sy: 0.03, sz: 2.6, provenance: "proposed" });
    add({ kind: "floor_wood", name: "Hallway Oak", x: -0.5, y: 0.0, z: 1.5, sx: 2.6, sy: 0.03, sz: 5.2, provenance: "proposed" });
    add({ kind: "floor_wood", name: "Living / Kitchen Oak", x: 3.3, y: 0.0, z: 0.0, sx: 5.0, sy: 0.03, sz: 8.2, provenance: "proposed" });

    // 3. Exterior Masonry Envelope Walls (with boolean windows & doors!)
    const h = 2.75, th = 0.24;
    const wNorth = add({ kind: "wall", name: "North Exterior Wall", x: 0, y: 0, z: -4.2, yaw: 0, sx: 11.8, sy: h, sz: th, provenance: "measured" });
    const wSouth = add({ kind: "wall", name: "South Front Facade", x: 0, y: 0, z: 4.2, yaw: 0, sx: 11.8, sy: h, sz: th, provenance: "measured" });
    const wWest  = add({ kind: "wall", name: "West Exterior Wall", x: -5.8, y: 0, z: 0, yaw: Math.PI * 0.5, sx: 8.6, sy: h, sz: th, provenance: "measured" });
    const wEast  = add({ kind: "wall", name: "East Garden Wall", x: 5.8, y: 0, z: 0, yaw: Math.PI * 0.5, sx: 8.6, sy: h, sz: th, provenance: "measured" });

    // 4. Interior Partition Walls (defining all 5 rooms cleanly)
    const pVertLeft  = add({ kind: "wall", name: "Hallway West Wall", x: -1.9, y: 0, z: 0, yaw: Math.PI * 0.5, sx: 8.2, sy: h, sz: 0.16, provenance: "inferred" });
    const pVertRight = add({ kind: "wall", name: "Living Spine Wall", x: 0.85, y: 0, z: -0.6, yaw: Math.PI * 0.5, sx: 7.0, sy: h, sz: 0.16, provenance: "inferred" });
    const pBathN     = add({ kind: "wall", name: "Bed-Bath Partition", x: -3.85, y: 0, z: -0.65, yaw: 0, sx: 3.8, sy: h, sz: 0.15, provenance: "inferred" });
    const pBathS     = add({ kind: "wall", name: "Bath-Guest Partition", x: -3.85, y: 0, z: 1.5, yaw: 0, sx: 3.8, sy: h, sz: 0.15, provenance: "inferred" });
    const pUtilS     = add({ kind: "wall", name: "Utility Partition", x: -0.5, y: 0, z: -1.1, yaw: 0, sx: 2.7, sy: h, sz: 0.15, provenance: "inferred" });

    // 5. Boolean-Cut Exterior Doors, Windows (with forest-green shutters!) & Interior Doors
    add({ kind: "door", name: "Front Entry Door", host_id: wSouth.id, x: -0.5, y: 0, z: 4.2, yaw: 0, sx: 1.05, sy: 2.15, sz: th, provenance: "proposed" });
    add({ kind: "canopy", name: "Front Entry Canopy", x: -0.5, y: 2.25, z: 4.85, yaw: 0, sx: 2.1, sy: 0.65, sz: 1.15, provenance: "proposed" });
    add({ kind: "window", name: "Guest South Window", host_id: wSouth.id, x: -3.8, y: 0.9, z: 4.2, yaw: 0, sx: 1.55, sy: 1.3, sz: th, provenance: "proposed" });
    add({ kind: "window", name: "Living South Window", host_id: wSouth.id, x: 3.4, y: 0.9, z: 4.2, yaw: 0, sx: 1.85, sy: 1.35, sz: th, provenance: "proposed" });
    add({ kind: "window", name: "Master West Window", host_id: wWest.id, x: -5.8, y: 0.9, z: -2.4, yaw: Math.PI * 0.5, sx: 1.5, sy: 1.3, sz: th, provenance: "proposed" });
    add({ kind: "window", name: "Bath West Window", host_id: wWest.id, x: -5.8, y: 1.15, z: 0.4, yaw: Math.PI * 0.5, sx: 0.95, sy: 1.0, sz: th, provenance: "proposed" });
    add({ kind: "window", name: "Kitchen Patio Window", host_id: wNorth.id, x: 3.4, y: 0.75, z: -4.2, yaw: 0, sx: 2.4, sy: 1.55, sz: th, provenance: "proposed" });
    add({ kind: "door", name: "Utility Garden Door", host_id: wNorth.id, x: -0.5, y: 0, z: -4.2, yaw: 0, sx: 0.95, sy: 2.1, sz: th, provenance: "proposed" });
    add({ kind: "window", name: "Living East Window", host_id: wEast.id, x: 5.8, y: 0.85, z: 1.2, yaw: Math.PI * 0.5, sx: 1.8, sy: 1.35, sz: th, provenance: "proposed" });

    // Interior room doors (boolean-cut + 2D CAD swing arcs!)
    add({ kind: "door", name: "Main Bedroom Door", host_id: pVertLeft.id, x: -1.9, y: 0, z: -1.7, yaw: Math.PI * 0.5, sx: 0.92, sy: 2.1, sz: 0.18, provenance: "proposed" });
    add({ kind: "door", name: "Bathroom Door", host_id: pVertLeft.id, x: -1.9, y: 0, z: 0.45, yaw: Math.PI * 0.5, sx: 0.88, sy: 2.1, sz: 0.18, provenance: "proposed" });
    add({ kind: "door", name: "Guest Room Door", host_id: pVertLeft.id, x: -1.9, y: 0, z: 2.55, yaw: Math.PI * 0.5, sx: 0.92, sy: 2.1, sz: 0.18, provenance: "proposed" });
    add({ kind: "door", name: "Utility Door", host_id: pUtilS.id, x: -0.5, y: 0, z: -1.1, yaw: 0, sx: 0.88, sy: 2.1, sz: 0.18, provenance: "proposed" });
    add({ kind: "door", name: "Living Arch Opening", host_id: pVertRight.id, x: 0.85, y: 0, z: 1.1, yaw: Math.PI * 0.5, sx: 1.35, sy: 2.25, sz: 0.18, provenance: "proposed" });

    // 6. Rich Interior Architectural Furniture (all rendered natively in Mojo WASM + 2D CAD!)
    add({ kind: "bed", name: "Master King Bed", x: -4.2, y: 0.03, z: -2.4, yaw: 0, sx: 2.15, sy: 0.65, sz: 1.85, provenance: "proposed" });
    add({ kind: "counter", name: "Master Wardrobe", x: -3.8, y: 0.03, z: -3.75, yaw: 0, sx: 2.6, sy: 1.9, sz: 0.55, provenance: "proposed" });
    add({ kind: "counter", name: "Laundry Counter & Sink", x: -0.5, y: 0.03, z: -3.7, yaw: 0, sx: 2.1, sy: 0.9, sz: 0.62, provenance: "proposed" });
    add({ kind: "bath", name: "Freestanding Soaking Tub", x: -4.65, y: 0.03, z: 0.4, yaw: 0, sx: 1.75, sy: 0.58, sz: 0.88, provenance: "proposed" });
    add({ kind: "counter", name: "Double Vanity", x: -3.1, y: 0.03, z: -0.22, yaw: 0, sx: 1.5, sy: 0.85, sz: 0.52, provenance: "proposed" });
    add({ kind: "bed", name: "Guest Bed", x: -4.4, y: 0.03, z: 2.85, yaw: 0, sx: 2.0, sy: 0.6, sz: 1.25, provenance: "proposed" });
    add({ kind: "counter", name: "Study Desk", x: -2.9, y: 0.03, z: 3.65, yaw: 0, sx: 1.4, sy: 0.76, sz: 0.62, provenance: "proposed" });

    // Open-plan Living / Dining / Kitchen
    add({ kind: "counter", name: "Kitchen Back Run", x: 3.3, y: 0.03, z: -3.72, yaw: 0, sx: 4.2, sy: 0.92, sz: 0.65, provenance: "proposed" });
    add({ kind: "counter", name: "Kitchen Island", x: 3.1, y: 0.03, z: -2.1, yaw: 0, sx: 2.5, sy: 0.92, sz: 0.95, provenance: "proposed" });
    add({ kind: "table", name: "Oak Dining Table", x: 3.2, y: 0.03, z: -0.1, yaw: 0, sx: 2.2, sy: 0.76, sz: 1.05, provenance: "proposed" });
    add({ kind: "sofa", name: "Living Room Sofa", x: 3.2, y: 0.03, z: 2.6, yaw: Math.PI, sx: 2.75, sy: 0.84, sz: 0.98, provenance: "proposed" });
    add({ kind: "table", name: "Coffee Table", x: 3.2, y: 0.03, z: 1.45, yaw: 0, sx: 1.25, sy: 0.42, sz: 0.72, provenance: "proposed" });
    add({ kind: "stove", name: "Cast-Iron Wood Stove", x: 5.15, y: 0.03, z: 2.25, yaw: 0, sx: 0.62, sy: 1.15, sz: 0.62, provenance: "proposed" });

    // 7. Roof + PV Solar (toggled cleanly via Level Stack "Roof" switch!)
    add({ kind: "roof", name: "Pitched Terracotta Roof", x: 0, y: 2.75, z: 0, yaw: 0, sx: 12.6, sy: 2.1, sz: 9.4, level_id: 2, provenance: "proposed" });
    add({ kind: "solar_panel", name: "Roof PV Array", x: 2.2, y: 3.85, z: 2.1, yaw: 0, sx: 3.4, sy: 0.1, sz: 1.5, level_id: 2, provenance: "proposed" });

    // 8. Stylized Garden Trees (framing the cozy house like the Pascal video)
    add({ kind: "tree", name: "Garden Birch West", x: -7.6, y: -0.2, z: -2.6, sx: 2.2, sy: 4.6, sz: 2.2, provenance: "measured" });
    add({ kind: "tree", name: "Garden Oak North", x: -6.8, y: -0.2, z: -5.4, sx: 1.8, sy: 3.8, sz: 1.8, provenance: "measured" });
    add({ kind: "tree", name: "Garden Maple East", x: 7.7, y: -0.2, z: -3.2, sx: 2.0, sy: 4.2, sz: 2.0, provenance: "measured" });

    // 9. Auto-computed Semantic Room Zones (floating pills synced in BOTH 2D & 3D!)
    this.auth.rooms = [
      { name: "Main bedroom", area_m2: 15.8, x: -4.1, z: -1.8, color: "#60a5fa" },
      { name: "Utility / Laundry", area_m2: 7.6, x: -0.5, z: -3.25, color: "#94a3b8" },
      { name: "Bathroom", area_m2: 9.8, x: -3.9, z: 0.45, color: "#38bdf8" },
      { name: "Bedroom 2 / Guest & study", area_m2: 10.5, x: -3.9, z: 2.95, color: "#a78bfa" },
      { name: "Living / dining / kitchen", area_m2: 51.4, x: 3.35, z: 0.45, color: "#34d399" },
    ];

    this.syncToWasmAndRender();
    this.plan2d.fitBounds(this.auth.activeNodes());
    this._logMcp("System", `Loaded 2025 German Cozy House (${this.auth.activeNodes().length} nodes · ${this.wasmSizeKiB} KiB Mojo WASM · Split 2D+3D)`);
  }

  _seedScanToBimHallScene() {
    this.auth.reset("Flint Scan-to-BIM Hall (RANSAC)");
    this.showRoof = false;
    this.renderer.hasLake = false;
    this.renderer.mistDensity = 0.0;
    this.renderer.showEdges = true;
    this.renderer.showScan = true;
    this.plan2d.hasLake = false;
    this.renderer.camera = { yaw: 0.56, pitch: 0.58, dist: 16.5, target: [0, 1.2, 0], mode: "persp" };
    this._syncToggleButtons();

    const scanPts = this.wasm.fp_generate_demo_scan(this.statePtr);
    const sXyz = this._f32(this.wasm.fp_scan_xyz_ptr(this.statePtr), scanPts * 3);
    const sCol = this._f32(this.wasm.fp_scan_rgba_ptr(this.statePtr), scanPts * 4);
    this.scanXyzCache = new Float32Array(sXyz);
    this.scanCountCache = scanPts;
    this.renderer.uploadScan(sXyz, sCol, scanPts);

    this.auth.createNode({ kind: "scan", name: "MapAnything MAX 26.8 Scan", provenance: "measured", sx: 10, sy: 3.2, sz: 7 }, "agent:map_anything", "ingest_scan");
    this.runRansacScanToBim(false);

    this.auth.createNode({ kind: "stair", name: "Timber Stair S-01", x: 3.4, y: 0.0, z: -1.8, yaw: 0.0, sx: 2.6, sy: 3.0, sz: 1.1, provenance: "proposed" }, "human", "add_stair");
    this.auth.createNode({ kind: "roof", name: "Pitched Gable Roof", x: 0.0, y: 3.2, z: 0.0, sx: 10.6, sy: 1.55, sz: 7.6, level_id: 2, provenance: "proposed" }, "human", "add_roof");
    this.auth.createNode({ kind: "solar_panel", name: "PV Solar Array 01", x: -2.0, y: 4.15, z: 1.3, sx: 2.6, sy: 0.1, sz: 1.3, level_id: 2, provenance: "proposed" }, "human", "add_pv");
    // Intentional hard MEP-vs-column clash to demonstrate live Auto-Resolve
    this.auth.createNode({ kind: "duct_segment", name: "HVAC Main Trunk D-01", x: 0.35, y: 2.45, z: 0.3, sx: 4.8, sy: 0.34, sz: 0.38, provenance: "proposed" }, "agent:mep_copilot", "route_hvac");
    this.auth.createNode({ kind: "pipe_segment", name: "Hydronic Copper Line P-01", x: -2.4, y: 2.2, z: -1.6, sx: 3.8, sy: 0.14, sz: 0.14, provenance: "proposed" }, "agent:mep_copilot", "route_pipe");
    this.auth.createNode({ kind: "robot", name: "Site Inspection Bot", x: -2.6, y: 0.0, z: 1.4, provenance: "measured" }, "agent:field_bot", "telemetry");

    this.auth.rooms = [
      { name: "Scanned Exhibition Hall", area_m2: 70.0, x: 0.0, z: 0.0, color: "#f59e0b" },
    ];

    this.syncToWasmAndRender();
    this.plan2d.fitBounds(this.auth.activeNodes());
    this._logMcp("System", `Loaded Scan-to-BIM Hall (${scanPts} scan pts · RANSAC ${this.ransacMs.toFixed(1)} ms · RMSE ${this.ransacRmseMm.toFixed(1)} mm)`);
  }

  runRansacScanToBim(logResult = true) {
    const t0 = performance.now();
    const count = this.wasm.fp_run_ransac_scan_to_bim(this.statePtr, 6, 0.09);
    this.ransacMs = performance.now() - t0;
    this.ransacRmseMm = this.wasm.fp_ransac_rmse_mm(this.statePtr);
    const out = this._f32(this.wasm.fp_out_nodes_ptr(this.statePtr), count * NODE_STRIDE);

    // Replace previous RANSAC inferred nodes cleanly
    for (const n of this.auth.nodes) {
      if (n.author === "agent:ransac_wasm") n.alive = false;
    }
    const idMap = new Map();
    for (let i = 0; i < count; i++) {
      const b = i * NODE_STRIDE;
      const tmpId = Math.round(out[b + 0]);
      const kind = ID_TO_KIND[Math.round(out[b + 1])] || "wall";
      const tmpHost = Math.round(out[b + 2]);
      const name =
        kind === "slab" ? "Floor Slab (Inferred)" :
        kind === "wall" ? `Wall R-${i} (RANSAC)` :
        kind === "door" ? `Door (Scan Void)` :
        kind === "window" ? `Window (Scan Void)` :
        kind === "column" ? `Column C1 (RANSAC)` : kind;
      const created = this.auth.createNode({
        kind, name,
        host_id: idMap.get(tmpHost) ?? -1,
        provenance: "inferred",
        x: out[b + 4], y: out[b + 5], z: out[b + 6], yaw: out[b + 7],
        sx: out[b + 8], sy: out[b + 9], sz: out[b + 10],
        rmse_m: out[b + 11],
      }, "agent:ransac_wasm", "ransac_scan_to_bim");
      idMap.set(tmpId, created.id);
    }
    this.syncToWasmAndRender();
    if (logResult) {
      this._logMcp("RANSAC", `Extracted ${count} inferred nodes in ${this.ransacMs.toFixed(2)} ms (mean RMSE ${this.ransacRmseMm.toFixed(1)} mm)`);
    }
    return count;
  }

  syncToWasmAndRender() {
    if (!this.wasm) return;
    const t0 = performance.now();
    // Filter Roof level cleanly when showRoof is OFF (architectural cutaway!)
    const active = this.auth.activeNodes().filter((n) => this.showRoof || (n.level_id !== 2 && n.kind !== "roof"));
    const buf = this._f32(this.wasm.fp_nodes_ptr(this.statePtr), active.length * NODE_STRIDE);
    for (let i = 0; i < active.length; i++) {
      const n = active[i], b = i * NODE_STRIDE;
      buf[b + 0] = n.id;
      buf[b + 1] = (KIND_META[n.kind] || KIND_META.wall).id;
      buf[b + 2] = n.host_id;
      buf[b + 3] = PROV_TO_ID[n.provenance] ?? 3;
      buf[b + 4] = n.x; buf[b + 5] = n.y; buf[b + 6] = n.z; buf[b + 7] = n.yaw;
      buf[b + 8] = n.sx; buf[b + 9] = n.sy; buf[b + 10] = n.sz;
      buf[b + 11] = n.rmse_m;
      buf[b + 12] = n.id === this.auth.selectedId ? 1 : 0;
      buf[b + 13] = 0;
      buf[b + 14] = 1;
      buf[b + 15] = n.level_id;
    }
    this.wasm.fp_set_counts(this.statePtr, active.length, this.renderMode, this.sectionCutY);
    const diagCount = this.wasm.fp_validate(this.statePtr);
    const idxCount = this.wasm.fp_rebuild_mesh(this.statePtr);
    this.lastWasmMs = performance.now() - t0;

    const vertCount = this.wasm.fp_vert_count(this.statePtr);
    const edgeCount = this.wasm.fp_edge_vert_count(this.statePtr);
    this.renderer.uploadMesh(
      this._f32(this.wasm.fp_pos_ptr(this.statePtr), vertCount * 3),
      this._f32(this.wasm.fp_norm_ptr(this.statePtr), vertCount * 3),
      this._f32(this.wasm.fp_rgba_ptr(this.statePtr), vertCount * 4),
      this._f32(this.wasm.fp_mat_ptr(this.statePtr), vertCount),
      this._u32(this.wasm.fp_idx_ptr(this.statePtr), idxCount),
      this._f32(this.wasm.fp_edge_ptr(this.statePtr), edgeCount * 3),
      vertCount, idxCount, edgeCount,
    );

    const dRaw = this._i32(this.wasm.fp_diags_ptr(this.statePtr), diagCount * 4);
    this.auth.diags = [];
    for (let i = 0; i < diagCount; i++) {
      const code = dRaw[i * 4 + 1];
      const info = DIAG_NAMES[code] || ["WARN", "CHECK", "Diagnostic"];
      this.auth.diags.push({ severity: info[0], code: info[1], message: info[2], nodeA: dRaw[i * 4 + 2], nodeB: dRaw[i * 4 + 3] });
    }
    this._refreshUI(vertCount, idxCount);
  }

  _update3DRoomLabels() {
    const layer = document.getElementById("labels-3d");
    if (!this.showRooms || this.showRoof || this.layout === "2d") {
      layer.innerHTML = "";
      return;
    }
    let html = "";
    for (const r of this.auth.rooms) {
      const pt = this.renderer.projectWorldToScreen(r.x, 1.35, r.z);
      if (!pt || !pt.visible) continue;
      html += `<div class="room-pill-3d" style="left:${pt.x.toFixed(1)}px;top:${pt.y.toFixed(1)}px"><span class="rdot" style="background:${r.color}"></span>${r.name}<span class="rarea">${r.area_m2.toFixed(1)} m²</span></div>`;
    }
    layer.innerHTML = html;
  }

  async handleMcpJsonRpc(reqObj) {
    const id = reqObj.id ?? 1;
    const method = reqObj.method || "";
    if (method === "initialize") {
      return { jsonrpc: "2.0", id, result: { protocolVersion: "2025-03-26", serverInfo: { name: "flint-pascal-wasm-mcp", version: "2.0.0" }, capabilities: { tools: {}, resources: {} } } };
    }
    if (method === "tools/list") {
      return { jsonrpc: "2.0", id, result: { tools: [
        { name: "bim.scene_summary", description: "Inspect active nodes, rooms, provenance counts & diagnostics" },
        { name: "bim.list_nodes", description: "List active semantic nodes" },
        { name: "bim.create_node", description: "Create architectural wall/opening/furniture/MEP node" },
        { name: "bim.update_node", description: "Update transform, dimensions, or provenance tier" },
        { name: "bim.delete_node", description: "Reversibly delete a node" },
        { name: "bim.undo", description: "Undo last attributable transaction" },
        { name: "bim.redo", description: "Redo undone transaction" },
        { name: "bim.extract_scan_to_bim", description: "Run pure-Mojo WASM RANSAC Scan-to-BIM" },
        { name: "bim.validate", description: "Run real-time IBC/ADA/host & MEP clash validation" },
        { name: "bim.resolve_clashes", description: "Automatically reroute clashing MEP trunks clear of structure" },
      ] } };
    }
    if (method === "tools/call") {
      const name = reqObj.params?.name || "";
      const a = reqObj.params?.arguments || {};
      let payload = {};
      if (name === "bim.scene_summary") {
        payload = { project: this.auth.project, active_nodes: this.auth.activeNodes().length, rooms: this.auth.rooms.length, provenance: this.auth.provenanceCounts(), scan_points: this.wasm.fp_scan_pt_count(this.statePtr), diagnostics: this.auth.diags.length };
      } else if (name === "bim.list_nodes") {
        payload = { nodes: this.auth.activeNodes().filter((n) => (!a.kind || n.kind === a.kind) && (!a.provenance || n.provenance === a.provenance)) };
      } else if (name === "bim.create_node") {
        const nd = this.auth.createNode(a, a.author || "agent:mcp", "mcp_create");
        this.syncToWasmAndRender();
        payload = { created_id: nd.id, kind: nd.kind, provenance: nd.provenance };
      } else if (name === "bim.update_node") {
        const nd = this.auth.updateNode(a.id, a, a.author || "agent:mcp", "mcp_update");
        this.syncToWasmAndRender();
        payload = nd ? { updated_id: nd.id } : { error: "not found" };
      } else if (name === "bim.delete_node") {
        const ok = this.auth.deleteNode(a.id, a.author || "agent:mcp", "mcp_delete");
        this.syncToWasmAndRender();
        payload = { deleted: ok };
      } else if (name === "bim.undo") {
        const ok = this.auth.undo(); this.syncToWasmAndRender(); payload = { undone: ok, cursor: this.auth.cursor };
      } else if (name === "bim.redo") {
        const ok = this.auth.redo(); this.syncToWasmAndRender(); payload = { redone: ok, cursor: this.auth.cursor };
      } else if (name === "bim.extract_scan_to_bim") {
        const c = this.runRansacScanToBim(true);
        payload = { extracted_nodes: c, mean_rmse_mm: Number(this.ransacRmseMm.toFixed(2)), elapsed_ms: Number(this.ransacMs.toFixed(2)) };
      } else if (name === "bim.validate") {
        this.syncToWasmAndRender();
        payload = { valid: this.auth.diags.filter((d) => d.severity === "ERROR").length === 0, diagnostics: this.auth.diags };
      } else if (name === "bim.resolve_clashes") {
        let fixed = 0;
        for (let pass = 0; pass < 6; pass++) {
          const clashes = this.auth.diags.filter((d) => d.code === "MEP_STRUCTURAL_CLASH");
          if (clashes.length === 0) break;
          const seen = new Set();
          for (const d of clashes) {
            if (seen.has(d.nodeA)) continue;
            seen.add(d.nodeA);
            const mep = this.auth.getNode(d.nodeA);
            const st = this.auth.getNode(d.nodeB);
            if (!mep) continue;
            if (st && st.kind === "wall") {
              const dx = mep.x - st.x, dz = mep.z - st.z;
              const patch = Math.abs(dx) > Math.abs(dz)
                ? { sx: Math.max(1.2, mep.sx - 0.9), x: mep.x + (dx >= 0 ? 0.35 : -0.35) }
                : { z: mep.z + (dz >= 0 ? 0.65 : -0.65) };
              this.auth.updateNode(mep.id, patch, "agent:mep_resolver", "auto_reroute_wall_clash");
            } else {
              const dz = st && mep.z < st.z ? -0.65 : 0.65;
              this.auth.updateNode(mep.id, { z: mep.z + dz }, "agent:mep_resolver", "auto_reroute_column_clash");
            }
            fixed++;
          }
          this.syncToWasmAndRender();
        }
        payload = { clashes_resolved: fixed, remaining_errors: this.auth.diags.filter((d) => d.severity === "ERROR").length };
      } else {
        payload = { error: `Unknown tool ${name}` };
      }
      return { jsonrpc: "2.0", id, result: { content: [{ type: "text", text: JSON.stringify(payload) }], isError: Boolean(payload.error) } };
    }
    return { jsonrpc: "2.0", id, error: { code: -32601, message: "Method not found" } };
  }

  _pickNodeAt(gx, gz) {
    let best = null, bestD = 1.6;
    for (const n of this.auth.activeNodes()) {
      if (n.kind === "scan" || n.kind === "slab" || n.kind === "ceiling" || n.kind === "floor_wood" || n.kind === "floor_tile" || n.kind === "roof") continue;
      const d = Math.hypot(gx - n.x, gz - n.z);
      const rad = Math.max(n.sx, n.sz) * 0.55;
      if (d <= rad && d < bestD) { bestD = d; best = n; }
    }
    return best;
  }

  _findNearestWall(gx, gz) {
    let best = null, bestDist = 1.2, bestPt = [gx, gz];
    for (const n of this.auth.activeNodes()) {
      if (n.kind !== "wall") continue;
      const c = Math.cos(n.yaw), s = Math.sin(n.yaw);
      const dx = gx - n.x, dz = gz - n.z;
      const u = dx * c + dz * s;
      const v = -dx * s + dz * c;
      if (Math.abs(u) <= n.sx * 0.5 && Math.abs(v) < bestDist) {
        bestDist = Math.abs(v);
        best = n;
        bestPt = [n.x + u * c, n.z + u * s];
      }
    }
    return best ? { wall: best, pt: bestPt } : null;
  }

  _placeWithToolAt(gx, gz) {
    const snap = (v) => Math.round(v * 4) / 4;
    const sx = snap(gx), sz = snap(gz);
    if (this.tool === "door" || this.tool === "window") {
      const hit = this._findNearestWall(gx, gz);
      if (hit) {
        const nd = this.auth.createNode({
          kind: this.tool, host_id: hit.wall.id, provenance: "proposed",
          x: hit.pt[0], y: this.tool === "window" ? 0.9 : 0.0, z: hit.pt[1], yaw: hit.wall.yaw,
        }, "human", `place_${this.tool}`);
        this.auth.selectedId = nd.id;
        this.syncToWasmAndRender();
        this._logMcp("Human", `Cut ${this.tool} #${nd.id} into ${hit.wall.name}`);
        return;
      }
    }
    const yOff = this.tool === "roof" ? 2.75 : this.tool === "solar_panel" ? 3.85 : this.tool === "duct_segment" ? 2.45 : this.tool === "pipe_segment" ? 2.2 : 0.03;
    const nd = this.auth.createNode({ kind: this.tool, provenance: "proposed", x: sx, y: yOff, z: sz }, "human", `place_${this.tool}`);
    this.auth.selectedId = nd.id;
    this.syncToWasmAndRender();
    this._logMcp("Human", `Placed ${this.tool} #${nd.id} at (${sx}, ${yOff}, ${sz})`);
  }

  _setTheme(theme) {
    this.theme = theme;
    document.documentElement.setAttribute("data-theme", theme);
    this.renderer.theme = theme;
    this.plan2d.theme = theme;
    document.getElementById("btn-theme").textContent = theme === "studio" ? "Studio Light" : "Dark CAD";
  }

  _syncToggleButtons() {
    document.getElementById("btn-roof-toggle").classList.toggle("active", this.showRoof);
    document.getElementById("lvl-roof").classList.toggle("active", this.showRoof);
    document.getElementById("lvl-roof-state").textContent = this.showRoof ? "ON" : "OFF";
    document.getElementById("btn-scan-toggle").classList.toggle("active", this.renderer.showScan);
    document.getElementById("btn-edges-toggle").classList.toggle("active", this.renderer.showEdges);
  }

  _bindControls(canvas3d, canvas2d) {
    const snap = (v) => Math.round(v * 4) / 4;

    // --- 3D Canvas Interactions ---
    let draggingCam = false, panning3d = false, lastX = 0, lastY = 0;
    canvas3d.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas3d.addEventListener("pointerdown", (e) => {
      lastX = e.clientX; lastY = e.clientY;
      if (e.button === 2 || e.shiftKey) { panning3d = true; return; }
      if (e.button === 0 && this.tool === "wall") {
        const g = this.renderer.screenToGroundPlane(e.clientX, e.clientY, 0);
        if (g) this.wallDragStart = [snap(g[0]), snap(g[1])];
        return;
      }
      if (e.button === 0 && this.tool !== "select") {
        const g = this.renderer.screenToGroundPlane(e.clientX, e.clientY, 0);
        if (g) this._placeWithToolAt(g[0], g[1]);
        return;
      }
      if (e.button === 0 && this.tool === "select") {
        this._downPos3d = [e.clientX, e.clientY];
        draggingCam = true;
      }
    });

    canvas3d.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.renderer.camera.dist = Math.max(4.5, Math.min(44, this.renderer.camera.dist * (1 + e.deltaY * 0.0011)));
    }, { passive: false });

    // --- 2D Architectural Blueprint Interactions ---
    let panning2d = false, dragWall2d = false, last2X = 0, last2Y = 0;
    canvas2d.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas2d.addEventListener("pointerdown", (e) => {
      last2X = e.clientX; last2Y = e.clientY;
      const w = this.plan2d.screenToWorld(e.clientX, e.clientY);
      if (e.button === 2 || e.shiftKey) { panning2d = true; return; }
      if (e.button === 0 && this.tool === "wall") {
        this.wallDragStart = [snap(w[0]), snap(w[1])];
        dragWall2d = true;
        return;
      }
      if (e.button === 0 && this.tool !== "select") {
        this._placeWithToolAt(w[0], w[1]);
        return;
      }
      if (e.button === 0 && this.tool === "select") {
        this._downPos2d = [e.clientX, e.clientY];
        panning2d = true;
      }
    });

    canvas2d.addEventListener("wheel", (e) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 0.91 : 1.1;
      this.plan2d.scale = Math.max(12, Math.min(110, this.plan2d.scale * factor));
    }, { passive: false });

    window.addEventListener("pointermove", (e) => {
      if (this.wallDragStart) {
        const g = dragWall2d
          ? this.plan2d.screenToWorld(e.clientX, e.clientY)
          : this.renderer.screenToGroundPlane(e.clientX, e.clientY, 0);
        if (g) {
          const p1 = [snap(g[0]), snap(g[1])];
          this.renderer.setPreviewWall(this.wallDragStart, p1);
          this.plan2d.previewWall = [this.wallDragStart, p1];
        }
        return;
      }
      if (panning2d) {
        const dx = e.clientX - last2X, dy = e.clientY - last2Y;
        last2X = e.clientX; last2Y = e.clientY;
        this.plan2d.panX -= dx / this.plan2d.scale;
        this.plan2d.panZ -= dy / this.plan2d.scale;
        return;
      }
      const dx = e.clientX - lastX, dy = e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      if (panning3d) {
        const s = this.renderer.camera.dist * 0.0018;
        const c = Math.cos(this.renderer.camera.yaw), sn = Math.sin(this.renderer.camera.yaw);
        this.renderer.camera.target[0] -= (dx * c + dy * sn) * s;
        this.renderer.camera.target[2] -= (-dx * sn + dy * c) * s;
      } else if (draggingCam) {
        this.renderer.camera.yaw -= dx * 0.007;
        this.renderer.camera.pitch = Math.max(0.08, Math.min(1.48, this.renderer.camera.pitch + dy * 0.007));
      }
    });

    window.addEventListener("pointerup", (e) => {
      if (this.wallDragStart) {
        const g = dragWall2d
          ? this.plan2d.screenToWorld(e.clientX, e.clientY)
          : this.renderer.screenToGroundPlane(e.clientX, e.clientY, 0);
        this.renderer.setPreviewWall(null, null);
        this.plan2d.previewWall = null;
        if (g) {
          const p0 = this.wallDragStart, p1 = [snap(g[0]), snap(g[1])];
          const len = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
          if (len >= 0.4) {
            const nd = this.auth.createNode({
              kind: "wall", provenance: "proposed",
              x: (p0[0] + p1[0]) * 0.5, y: 0.0, z: (p0[1] + p1[1]) * 0.5,
              yaw: Math.atan2(p1[1] - p0[1], p1[0] - p0[0]), sx: len, sy: 2.75, sz: 0.2,
            }, "human", "draw_wall");
            this.auth.selectedId = nd.id;
            this.syncToWasmAndRender();
            this._logMcp("Human", `Drew wall #${nd.id} (${len.toFixed(2)} m)`);
          }
        }
        this.wallDragStart = null;
        dragWall2d = false;
      }
      if (draggingCam && this._downPos3d && Math.hypot(e.clientX - this._downPos3d[0], e.clientY - this._downPos3d[1]) < 5) {
        const g = this.renderer.screenToGroundPlane(e.clientX, e.clientY, 0.5);
        const hit = g ? this._pickNodeAt(g[0], g[1]) : null;
        this.auth.selectedId = hit ? hit.id : -1;
        this.syncToWasmAndRender();
      }
      if (panning2d && this._downPos2d && Math.hypot(e.clientX - this._downPos2d[0], e.clientY - this._downPos2d[1]) < 5) {
        const w = this.plan2d.screenToWorld(e.clientX, e.clientY);
        const hit = this._pickNodeAt(w[0], w[1]);
        this.auth.selectedId = hit ? hit.id : -1;
        this.syncToWasmAndRender();
      }
      draggingCam = false; panning3d = false; panning2d = false;
      this._downPos3d = null; this._downPos2d = null;
    });

    // --- Header & Panel Controls ---
    document.getElementById("preset-select").addEventListener("change", (e) => this.loadPreset(e.target.value));

    const toggleNatureAudio = () => {
      const on = this.audio.toggle();
      document.getElementById("btn-audio").classList.toggle("active", on);
      document.getElementById("btn-cinema-audio").classList.toggle("active", on);
      document.getElementById("btn-audio").textContent = on ? "Audio: ON" : "Nature Audio";
      document.getElementById("btn-cinema-audio").textContent = on ? "Audio: ON" : "Nature Audio";
    };
    document.getElementById("btn-audio").addEventListener("click", toggleNatureAudio);
    document.getElementById("btn-cinema-audio").addEventListener("click", toggleNatureAudio);
    document.getElementById("btn-cinema").addEventListener("click", () => this.enterCinemaMode(true));
    document.getElementById("btn-exit-cinema").addEventListener("click", () => this.exitCinemaMode());
    document.getElementById("btn-cam-deck").addEventListener("click", () => this.setCinemaView("deck"));
    document.getElementById("btn-cam-hero").addEventListener("click", () => this.setCinemaView("hero"));
    document.getElementById("btn-cam-aerial").addEventListener("click", () => this.setCinemaView("aerial"));
    document.getElementById("btn-auto-orbit").addEventListener("click", (e) => {
      this.autoOrbit = !this.autoOrbit;
      e.currentTarget.classList.toggle("active", this.autoOrbit);
    });
    window.addEventListener("keydown", (e) => {
      if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
      this.keysDown.add(e.key.toLowerCase());
      if (e.key === "Escape" && this.cinemaMode) this.exitCinemaMode();
    });
    window.addEventListener("keyup", (e) => this.keysDown.delete(e.key.toLowerCase()));

    document.querySelectorAll("#layout-switch button").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.layout = btn.dataset.layout;
        document.querySelectorAll("#layout-switch button").forEach((b) => b.classList.toggle("active", b === btn));
        const st = document.getElementById("split-stage");
        st.classList.toggle("view-2d", this.layout === "2d");
        st.classList.toggle("view-3d", this.layout === "3d");
        setTimeout(() => this.plan2d.fitBounds(this.auth.activeNodes()), 30);
      });
    });

    document.getElementById("btn-theme").addEventListener("click", () => {
      this._setTheme(this.theme === "studio" ? "dark" : "studio");
    });
    document.getElementById("btn-toggle-panel").addEventListener("click", (e) => {
      const ws = document.getElementById("workspace");
      const collapsed = ws.classList.toggle("panel-collapsed");
      e.currentTarget.classList.toggle("active", !collapsed);
      setTimeout(() => this.plan2d.fitBounds(this.auth.activeNodes()), 30);
    });

    document.querySelectorAll("[data-tool]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.tool = btn.dataset.tool;
        document.getElementById("active-tool-lbl").textContent = btn.textContent;
        document.querySelectorAll("[data-tool]").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });
    document.querySelectorAll("[data-cam]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.renderer.camera.mode = btn.dataset.cam;
        document.querySelectorAll("[data-cam]").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });
    document.querySelectorAll("[data-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.renderMode = Number(btn.dataset.mode);
        document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        this.syncToWasmAndRender();
      });
    });

    const toggleRoof = () => {
      this.showRoof = !this.showRoof;
      this._syncToggleButtons();
      this.syncToWasmAndRender();
    };
    document.getElementById("btn-roof-toggle").addEventListener("click", toggleRoof);
    document.getElementById("lvl-roof").addEventListener("click", toggleRoof);
    document.getElementById("lvl-ground").addEventListener("click", () => {
      this.showRoof = false;
      this._syncToggleButtons();
      this.syncToWasmAndRender();
    });
    document.getElementById("lvl-found").addEventListener("click", () => {
      this.showRoof = false;
      this.sectionCutY = this.sectionCutY < 1.0 ? 8.0 : 0.85;
      document.getElementById("slider-section").value = String(this.sectionCutY);
      document.getElementById("val-section").textContent = this.sectionCutY >= 7.9 ? "OFF" : `${this.sectionCutY.toFixed(1)}m`;
      this._syncToggleButtons();
      this.syncToWasmAndRender();
    });

    document.getElementById("btn-2d-fit").addEventListener("click", () => this.plan2d.fitBounds(this.auth.activeNodes()));
    document.getElementById("btn-rooms-toggle").addEventListener("click", (e) => {
      this.showRooms = !this.showRooms;
      e.currentTarget.classList.toggle("active", this.showRooms);
    });
    document.getElementById("btn-scan-toggle").addEventListener("click", () => {
      this.renderer.showScan = !this.renderer.showScan;
      this._syncToggleButtons();
    });
    document.getElementById("btn-edges-toggle").addEventListener("click", () => {
      this.renderer.showEdges = !this.renderer.showEdges;
      this._syncToggleButtons();
    });
    document.getElementById("slider-sun").addEventListener("input", (e) => {
      const hr = Number(e.target.value);
      this.renderer.sunHour = hr;
      const hh = Math.floor(hr);
      const mm = Math.round((hr - hh) * 60);
      document.getElementById("val-sun").textContent = `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
    });
    document.getElementById("slider-section").addEventListener("input", (e) => {
      this.sectionCutY = Number(e.target.value);
      document.getElementById("val-section").textContent = this.sectionCutY >= 7.9 ? "OFF" : `${this.sectionCutY.toFixed(1)}m`;
      this.syncToWasmAndRender();
    });

    document.getElementById("btn-undo").addEventListener("click", () => { if (this.auth.undo()) this.syncToWasmAndRender(); });
    document.getElementById("btn-redo").addEventListener("click", () => { if (this.auth.redo()) this.syncToWasmAndRender(); });
    document.getElementById("btn-ransac").addEventListener("click", () => {
      this.renderer.showScan = true;
      this._syncToggleButtons();
      this.runRansacScanToBim(true);
    });
    document.getElementById("btn-resolve-clash").addEventListener("click", async () => {
      const r = await this.handleMcpJsonRpc({ jsonrpc: "2.0", id: Date.now(), method: "tools/call", params: { name: "bim.resolve_clashes", arguments: {} } });
      this._logMcp("MCP bim.resolve_clashes", r.result.content[0].text);
    });
    document.getElementById("btn-mcp-run").addEventListener("click", async () => {
      const box = document.getElementById("mcp-input");
      try {
        const req = JSON.parse(box.value);
        const resp = await this.handleMcpJsonRpc(req);
        this._logMcp(`MCP ${req.method}`, JSON.stringify(resp));
      } catch (err) {
        this._logMcp("MCP Error", String(err));
      }
    });
    document.getElementById("btn-export-glb").addEventListener("click", () => this._downloadGlb());
    document.getElementById("btn-export-ifc").addEventListener("click", () => this._downloadIfc());
    document.getElementById("btn-export-json").addEventListener("click", () => this._downloadText("flint_pascal_scene.json", JSON.stringify({ project: this.auth.project, rooms: this.auth.rooms, nodes: this.auth.activeNodes() }, null, 2), "application/json"));
  }

  _downloadText(filename, text, mime) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: mime }));
    a.download = filename; a.click();
  }

  _downloadGlb() {
    const vc = this.wasm.fp_vert_count(this.statePtr);
    const ic = this.wasm.fp_idx_count(this.statePtr);
    const pos = this._f32(this.wasm.fp_pos_ptr(this.statePtr), vc * 3);
    const norm = this._f32(this.wasm.fp_norm_ptr(this.statePtr), vc * 3);
    const idx = this._u32(this.wasm.fp_idx_ptr(this.statePtr), ic);
    const col3 = new Float32Array(vc * 3);
    const rgba = this._f32(this.wasm.fp_rgba_ptr(this.statePtr), vc * 4);
    for (let i = 0; i < vc; i++) { col3[i*3] = rgba[i*4]; col3[i*3+1] = rgba[i*4+1]; col3[i*3+2] = rgba[i*4+2]; }
    const posB = pos.byteLength, nrmB = norm.byteLength, colB = col3.byteLength, idxB = idx.byteLength;
    const binLen = (posB + nrmB + colB + idxB + 3) & ~3;
    const json = JSON.stringify({
      asset: { version: "2.0", generator: "Flint Pascal Scan-to-BIM WASM" },
      scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0, name: "FlintBimScene" }],
      meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 }, indices: 3 }] }],
      buffers: [{ byteLength: binLen }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: posB, target: 34962 },
        { buffer: 0, byteOffset: posB, byteLength: nrmB, target: 34962 },
        { buffer: 0, byteOffset: posB + nrmB, byteLength: colB, target: 34962 },
        { buffer: 0, byteOffset: posB + nrmB + colB, byteLength: idxB, target: 34963 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: vc, type: "VEC3" },
        { bufferView: 1, componentType: 5126, count: vc, type: "VEC3" },
        { bufferView: 2, componentType: 5126, count: vc, type: "VEC3" },
        { bufferView: 3, componentType: 5125, count: ic, type: "SCALAR" },
      ],
    });
    const jb = new TextEncoder().encode(json);
    const jLen = (jb.length + 3) & ~3;
    const total = 12 + 8 + jLen + 8 + binLen;
    const out = new Uint8Array(total);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, 0x46546C67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
    dv.setUint32(12, jLen, true); dv.setUint32(16, 0x4E4F534A, true);
    out.set(jb, 20); for (let i = jb.length; i < jLen; i++) out[20 + i] = 0x20;
    const bOff = 20 + jLen;
    dv.setUint32(bOff, binLen, true); dv.setUint32(bOff + 4, 0x004E4942, true);
    out.set(new Uint8Array(pos.buffer, pos.byteOffset, posB), bOff + 8);
    out.set(new Uint8Array(norm.buffer, norm.byteOffset, nrmB), bOff + 8 + posB);
    out.set(new Uint8Array(col3.buffer, col3.byteOffset, colB), bOff + 8 + posB + nrmB);
    out.set(new Uint8Array(idx.buffer, idx.byteOffset, idxB), bOff + 8 + posB + nrmB + colB);
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([out], { type: "model/gltf-binary" }));
    a.download = "flint_pascal_bim.glb"; a.click();
    this._logMcp("Export", `Downloaded Binary glTF 2.0 (${(total / 1024).toFixed(1)} KiB, ${(ic / 3) | 0} tris)`);
  }

  _downloadIfc() {
    let eid = 10;
    const lines = [
      "ISO-10303-21;", "HEADER;",
      "FILE_DESCRIPTION(('ViewDefinition [ReferenceView_V1.2]'),'2;1');",
      "FILE_NAME('flint_pascal_bim.ifc','2026-12-22T00:00:00',('Flint BIM'),('Flint Engine v5'),'Flint Mojo WASM','Flint Pascal','');",
      "FILE_SCHEMA(('IFC4X3_ADD2'));", "ENDSEC;", "DATA;",
      `#1=IFCPROJECT('FLINT_PASCAL_001',$,'${this.auth.project}',$,$,$,$,$,$);`,
      "#2=IFCDIRECTION((0.,0.,1.));", "#3=IFCDIRECTION((1.,0.,0.));",
    ];
    const ifcKind = { wall: "IFCWALL", slab: "IFCSLAB", roof: "IFCROOF", column: "IFCCOLUMN", door: "IFCDOOR", window: "IFCWINDOW", stair: "IFCSTAIR", duct_segment: "IFCDUCTSEGMENT", pipe_segment: "IFCPIPESEGMENT", solar_panel: "IFCSOLARDEVICE", bed: "IFCFURNISHINGELEMENT", sofa: "IFCFURNISHINGELEMENT", table: "IFCFURNISHINGELEMENT", counter: "IFCFURNISHINGELEMENT", bath: "IFCSANITARYTERMINAL" };
    for (const n of this.auth.activeNodes()) {
      const p = eid, pl = eid + 1, pr = eid + 2, s = eid + 3, sh = eid + 4, e = eid + 5, pv = eid + 6, ps = eid + 7;
      lines.push(`#${p}=IFCCARTESIANPOINT((${n.x.toFixed(3)},${n.z.toFixed(3)},${n.y.toFixed(3)}));`);
      lines.push(`#${pl}=IFCAXIS2PLACEMENT3D(#${p},#2,#3);`);
      lines.push(`#${pr}=IFCRECTANGLEPROFILEDEF(.AREA.,$,$,${n.sx.toFixed(3)},${n.sz.toFixed(3)});`);
      lines.push(`#${s}=IFCEXTRUDEDAREASOLID(#${pr},#${pl},#2,${n.sy.toFixed(3)});`);
      lines.push(`#${sh}=IFCPRODUCTDEFINITIONSHAPE($,$,(#${s}));`);
      lines.push(`#${e}=${ifcKind[n.kind] || "IFCBUILDINGELEMENTPROXY"}('FLINT_${n.id}',$,'${n.name}','${n.provenance}:${n.material}',$,#${pl},#${sh},$);`);
      lines.push(`#${pv}=IFCPROPERTYSINGLEVALUE('FlintProvenance',$,IFCLABEL('${n.provenance}'),$);`);
      lines.push(`#${ps}=IFCPROPERTYSET('PSET_${n.id}',$,'Pset_FlintProvenance',$,(#${pv}));`);
      eid += 9;
    }
    lines.push("ENDSEC;", "END-ISO-10303-21;");
    this._downloadText("flint_pascal_bim.ifc", lines.join("\n"), "application/x-step");
    this._logMcp("Export", `Downloaded ISO-10303-21 IFC4X3 STEP (${this.auth.activeNodes().length} entities)`);
  }

  _logMcp(tag, msg) {
    const el = document.getElementById("mcp-log");
    const row = document.createElement("div");
    row.className = "log-line";
    row.innerHTML = `<span class="log-tag">${tag}</span> ${msg.replace(/</g, "&lt;")}`;
    el.prepend(row);
  }

  _refreshUI(vertCount, idxCount) {
    const prov = this.auth.provenanceCounts();
    document.getElementById("prov-measured").textContent = prov.measured;
    document.getElementById("prov-inferred").textContent = prov.inferred;
    document.getElementById("prov-proposed").textContent = prov.proposed;
    document.getElementById("stat-backend").textContent = `${this.renderer.backend} · Mojo WASM ${this.wasmSizeKiB} KiB`;
    document.getElementById("stat-geom").textContent = `${this.auth.activeNodes().length} nodes · ${(idxCount / 3) | 0} tris · ${this.lastWasmMs.toFixed(2)} ms`;

    const active = this.auth.activeNodes();
    document.getElementById("node-count-lbl").textContent = String(active.length);
    const list = document.getElementById("node-list");
    list.innerHTML = "";
    for (const n of active) {
      const row = document.createElement("div");
      row.className = `node-row${n.id === this.auth.selectedId ? " sel" : ""}`;
      row.innerHTML = `<span class="dot prov-${n.provenance}"></span><span class="n-name">${n.name}</span><span class="n-kind">${n.kind}</span>`;
      row.onclick = () => { this.auth.selectedId = n.id; this.syncToWasmAndRender(); };
      list.appendChild(row);
    }

    const insp = document.getElementById("inspector-body");
    const sel = this.auth.getNode(this.auth.selectedId);
    if (!sel) {
      insp.innerHTML = `<div class="muted">Click any element in 2D, 3D, or the outliner to edit dimensions, promote provenance, or delete.</div>`;
    } else {
      insp.innerHTML = `
        <div class="insp-head"><strong>${sel.name}</strong><span class="badge prov-${sel.provenance}">${sel.provenance}</span></div>
        <div class="insp-grid">
          <label>X <input type="number" step="0.1" id="in-x" value="${sel.x.toFixed(2)}"></label>
          <label>Y <input type="number" step="0.1" id="in-y" value="${sel.y.toFixed(2)}"></label>
          <label>Z <input type="number" step="0.1" id="in-z" value="${sel.z.toFixed(2)}"></label>
          <label>Len <input type="number" step="0.1" id="in-sx" value="${sel.sx.toFixed(2)}"></label>
          <label>Hgt <input type="number" step="0.1" id="in-sy" value="${sel.sy.toFixed(2)}"></label>
          <label>Thk <input type="number" step="0.05" id="in-sz" value="${sel.sz.toFixed(2)}"></label>
        </div>
        <div class="insp-meta">Author: <code>${sel.author}</code> · Material: <code>${sel.material}</code></div>
        <div class="insp-actions">
          <button id="btn-apply-insp" class="btn-sm primary">Apply</button>
          <button id="btn-promote" class="btn-sm">Verify → Measured</button>
          <button id="btn-del-node" class="btn-sm danger">Delete</button>
        </div>`;
      document.getElementById("btn-apply-insp").onclick = () => {
        this.auth.updateNode(sel.id, {
          x: Number(document.getElementById("in-x").value),
          y: Number(document.getElementById("in-y").value),
          z: Number(document.getElementById("in-z").value),
          sx: Number(document.getElementById("in-sx").value),
          sy: Number(document.getElementById("in-sy").value),
          sz: Number(document.getElementById("in-sz").value),
        }, "human", "inspector_edit");
        this.syncToWasmAndRender();
      };
      document.getElementById("btn-promote").onclick = () => {
        this.auth.updateNode(sel.id, { provenance: "measured", rmse_m: 0.0 }, "human", "promote_verified");
        this.syncToWasmAndRender();
      };
      document.getElementById("btn-del-node").onclick = () => {
        this.auth.deleteNode(sel.id, "human", "inspector_delete");
        this.syncToWasmAndRender();
      };
    }

    const dBox = document.getElementById("diag-list");
    if (this.auth.diags.length === 0) {
      dBox.innerHTML = `<div class="diag-ok">0 clashes · 0 IBC/host errors · All elements verified</div>`;
    } else {
      dBox.innerHTML = this.auth.diags.map((d) => `<div class="diag-row diag-${d.severity.toLowerCase()}"><strong>${d.code}</strong> #${d.nodeA}${d.nodeB > 0 ? " ↔ #" + d.nodeB : ""}: ${d.message}</div>`).join("");
    }
  }

  _renderLoop() {
    // Smooth WASD / Arrow walkthrough + gentle Cinema auto-orbit
    if (this.autoOrbit) {
      this.renderer.camera.yaw += 0.0022;
    }
    if (this.keysDown.size > 0) {
      const spd = 0.14;
      const y = this.renderer.camera.yaw;
      const fx = -Math.sin(y), fz = -Math.cos(y);
      const rx = Math.cos(y),  rz = -Math.sin(y);
      if (this.keysDown.has("w") || this.keysDown.has("arrowup")) {
        this.renderer.camera.target[0] += fx * spd; this.renderer.camera.target[2] += fz * spd;
      }
      if (this.keysDown.has("s") || this.keysDown.has("arrowdown")) {
        this.renderer.camera.target[0] -= fx * spd; this.renderer.camera.target[2] -= fz * spd;
      }
      if (this.keysDown.has("d") || this.keysDown.has("arrowright")) {
        this.renderer.camera.target[0] += rx * spd; this.renderer.camera.target[2] += rz * spd;
      }
      if (this.keysDown.has("a") || this.keysDown.has("arrowleft")) {
        this.renderer.camera.target[0] -= rx * spd; this.renderer.camera.target[2] -= rz * spd;
      }
    }
    if (this.cinemaMode || this.layout !== "2d") {
      this.renderer.render();
      this._update3DRoomLabels();
    }
    if (!this.cinemaMode && this.layout !== "3d") {
      this.plan2d.render(
        this.auth.nodes,
        this.showRooms ? this.auth.rooms : [],
        this.auth.selectedId,
        this.renderMode,
        this.renderer.showScan,
        this.scanXyzCache,
        this.scanCountCache,
      );
    }
    requestAnimationFrame(() => this._renderLoop());
  }
}

window.__flintPascal = new FlintPascalApp();
window.__flintPascal.boot();
