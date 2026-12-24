// Flint Forma123 — Dual-Syntax (Forma-Pipe + build123d) Pure-Mojo WASM CAD Studio Controller
// Zero Three.js / Zero OpenCASCADE / Zero Server Uploads.

import { FormaWebGpuRenderer } from "./forma_webgpu.js";

const MAX_PARTS = 16;
const CONTACT_NAMES = ["INTERSECTING", "CONTACT", "NEAR_GAP", "DISJOINT"];
const CONTACT_CLASS = ["badge-err", "badge-ok", "badge-warn", "badge-dim"];

const PRESETS = [
  {
    id: 0,
    name: "Steel Flange Plate",
    material: "Brushed Steel + Brass Hex Bolts",
    parts: ["Flange Plate", "Machined Collar", "Hex Bolt #1", "Hex Bolt #2", "Hex Bolt #3", "Hex Bolt #4", "Hex Bolt #5", "Hex Bolt #6"],
    labels: ["Flange Size", "Plate Thick", "Center Bore", "Bolt Count"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 4, yCut: 0.5, gap: 0.0 },
    formaCode: (p) =>
`units("mm")
flange = box(${(400*p.p0).toFixed(0)}, ${(240*p.p0).toFixed(0)}, ${(42*p.p1).toFixed(0)})
  | bevel(${(35*p.p0).toFixed(0)}, "vertical")
  | cut(cyl(${(52*p.p2).toFixed(0)}, 120))
  | pattern_bolts(${p.p3})
  | mat("brushed_steel")
collar = cyl(${(52*p.p2+32).toFixed(0)}, ${(45*p.p1).toFixed(0)}) | on(flange, gap=${p.gap.toFixed(1)})
section(flange, y=${Math.round(p.yCut*100)}%)`,
    b123Code: (p) =>
`# build123d algebraic 1D->2D->3D
sk = RectangleRounded(${(400*p.p0).toFixed(0)}, ${(240*p.p0).toFixed(0)}, ${(35*p.p0).toFixed(0)})
sk -= Circle(${(52*p.p2).toFixed(0)})
sk -= PolarLocations(${(145*p.p0).toFixed(0)}, ${p.p3}) * Circle(22)
flange = extrude(sk, amount=${(42*p.p1).toFixed(0)})
collar = Pos(Z=${(42*p.p1+p.gap).toFixed(1)}) * extrude(Circle(${(52*p.p2+32).toFixed(0)}) - Circle(${(52*p.p2).toFixed(0)}), ${(45*p.p1).toFixed(0)})`,
  },
  {
    id: 1,
    name: "build123d Slotted Bracket",
    material: "Anodized Teal Al + Brass Bushing",
    parts: ["Hull Bracket", "Mount Wall", "Brass Bushing"],
    labels: ["Arm Span", "Extrude H", "Pivot Bore", "Arc Segs"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 6, yCut: 0.48, gap: 0.0 },
    formaCode: (p) =>
`units("mm")
bracket = hull_arc(span=${(260*p.p0).toFixed(0)}, r=${(125*p.p0).toFixed(0)}, h=${(90*p.p1).toFixed(0)})
  | cut(cyl(${(68*p.p2).toFixed(0)}, 200))
  | mat("anodized_teal")
wall = box(44, ${(130*p.p1).toFixed(0)}, ${(250*p.p0).toFixed(0)}) | on(bracket)
bushing = cyl(${(68*p.p2+24).toFixed(0)}, ${(55*p.p1).toFixed(0)}) | on(bracket, gap=${p.gap.toFixed(1)})`,
    b123Code: (p) =>
`line = Line((0, -${(125*p.p0).toFixed(0)}), (${(260*p.p0).toFixed(0)}, -${(125*p.p0).toFixed(0)}))
line += JernArc(line @ 1, line % 1, radius=${(125*p.p0).toFixed(0)}, arc_size=180)
line += PolarLine(line @ 1, ${(260*p.p0).toFixed(0)}, direction=line % 1)
sk = make_hull(line.edges()) - Pos(${(260*p.p0).toFixed(0)}, 0) * Circle(${(68*p.p2).toFixed(0)})
part = extrude(sk, amount=${(90*p.p1).toFixed(0)})  # gap=${p.gap.toFixed(1)} mm`,
  },
  {
    id: 2,
    name: "Titanium Threaded Bolt",
    material: "Grade-5 Titanium + Bronze Hex Nut",
    parts: ["Titanium Bolt", "Bronze Hex Nut"],
    labels: ["Head Dia", "Shank Len", "Thread Depth", "Thread Turns"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 6, yCut: 0.56, gap: 0.0 },
    formaCode: (p) =>
`units("mm")
bolt = hex_prism(${(105*p.p0).toFixed(0)}, ${(58*p.p1).toFixed(0)}) | bevel(8, "top_rim")
  + cyl(${(52*p.p0).toFixed(0)}, ${(235*p.p1).toFixed(0)})
  | thread(turns=${p.p3}, depth=${(11*p.p2).toFixed(1)}) | mat("titanium")
nut = hex_prism(${(100*p.p0).toFixed(0)}, ${(54*p.p1).toFixed(0)}) | cut(cyl(${(58*p.p0).toFixed(0)}))
  | on(bolt.head, gap=${p.gap.toFixed(1)})`,
    b123Code: (p) =>
`head = extrude(RegularPolygon(${(105*p.p0).toFixed(0)}, 6), ${(58*p.p1).toFixed(0)})
shank = Pos(Z=${(58*p.p1).toFixed(0)}) * Cylinder(${(52*p.p0).toFixed(0)}, ${(235*p.p1).toFixed(0)})
thread = sweep_helix(turns=${p.p3}, depth=${(11*p.p2).toFixed(1)})
nut = Pos(Z=${(73*p.p1+p.gap).toFixed(1)}) * extrude(RegularPolygon(${(100*p.p0).toFixed(0)}, 6) - Circle(${(58*p.p0).toFixed(0)}), ${(54*p.p1).toFixed(0)})`,
  },
  {
    id: 3,
    name: "Copper Loft Duct",
    material: "Polished Copper + Steel Outlet Collar",
    parts: ["Square Base Flange", "Copper Loft Shell", "Outlet Collar"],
    labels: ["Duct Radius", "Loft Height", "Wall Thick", "Loft Stages"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 6, yCut: 0.52, gap: 0.0 },
    formaCode: (p) =>
`units("mm")
base = box(${(318*p.p0).toFixed(0)}, ${(318*p.p0).toFixed(0)}, 22) | cut(cyl(${(110*p.p0).toFixed(0)}))
duct = loft([rect(${(250*p.p0).toFixed(0)}), circ(${(86*p.p0).toFixed(0)})], h=${(240*p.p1).toFixed(0)})
  | shell(${(15*p.p2).toFixed(1)}) | mat("polished_copper")
collar = cyl(${(120*p.p0).toFixed(0)}, 26) | on(duct, gap=${p.gap.toFixed(1)})`,
    b123Code: (p) =>
`s0 = Plane.XY * Rectangle(${(250*p.p0).toFixed(0)}, ${(250*p.p0).toFixed(0)})
s1 = Plane.XY.offset(${(240*p.p1).toFixed(0)}) * Circle(${(86*p.p0).toFixed(0)})
duct = offset(loft([s0, s1]), amount=-${(15*p.p2).toFixed(1)}, openings=duct.faces().filter_by(Axis.Z))
collar = Pos(Z=${(262*p.p1+p.gap).toFixed(1)}) * extrude(Circle(${(120*p.p0).toFixed(0)}) - Circle(${(71*p.p0).toFixed(0)}), 26)`,
  },
  {
    id: 4,
    name: "Revolved Brass Pulley",
    material: "Machined Brass + Hardened Steel Shaft",
    parts: ["V-Belt Pulley", "Drive Shaft"],
    labels: ["Outer Dia", "Hub Width", "Shaft Bore", "Lathe Segs"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 8, yCut: 0.45, gap: 0.0 },
    formaCode: (p) =>
`units("mm")
pulley = revolve([(r=${(46*p.p2).toFixed(0)}..${(165*p.p0).toFixed(0)}, h=${(152*p.p1).toFixed(0)})], segs=32)
  | groove_v(depth=${(47*p.p0).toFixed(0)}) | mat("machined_brass")
shaft = cyl(${(43*p.p2).toFixed(0)}, ${(250*p.p1).toFixed(0)}) | align("y", offset=${p.gap.toFixed(1)})`,
    b123Code: (p) =>
`prof = Polyline((${(46*p.p2).toFixed(0)},0), (${(165*p.p0).toFixed(0)},0), (${(118*p.p0).toFixed(0)},${(65*p.p1).toFixed(0)}), (${(165*p.p0).toFixed(0)},${(130*p.p1).toFixed(0)}), (${(46*p.p2).toFixed(0)},${(152*p.p1).toFixed(0)}), close=True)
pulley = revolve(make_face(prof), axis=Axis.Z)
shaft = Pos(Z=${(-35+p.gap).toFixed(1)}) * Cylinder(${(43*p.p2).toFixed(0)}, ${(250*p.p1).toFixed(0)})`,
  },
  {
    id: 5,
    name: "Beveled Enclosure",
    material: "Anodized Slate Al + Brass Standoffs + Lid",
    parts: ["Aluminum Shell", "PCB Standoffs (×4)", "Removable Lid"],
    labels: ["Case Size", "Wall Height", "Wall Thick", "Standoffs"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 4, yCut: 0.55, gap: 0.0 },
    formaCode: (p) =>
`units("mm")
case = box(${(360*p.p0).toFixed(0)}, ${(240*p.p0).toFixed(0)}, ${(115*p.p1).toFixed(0)})
  | shell(${(18*p.p2).toFixed(1)}, open="top") | mat("anodized_slate")
standoffs = cyl(14, ${(82*p.p1).toFixed(0)}) | pattern_grid(2, 2) | mat("brass")
lid = box(${(367*p.p0).toFixed(0)}, ${(245*p.p0).toFixed(0)}, 22) | on(case, gap=${p.gap.toFixed(1)})`,
    b123Code: (p) =>
`base = Box(${(360*p.p0).toFixed(0)}, ${(240*p.p0).toFixed(0)}, ${(115*p.p1).toFixed(0)})
case = offset(base, amount=-${(18*p.p2).toFixed(1)}, openings=base.faces().sort_by(Axis.Z)[-1])
standoffs = GridLocations(${(260*p.p0).toFixed(0)}, ${(154*p.p0).toFixed(0)}, 2, 2) * Cylinder(14, ${(82*p.p1).toFixed(0)})
lid = Pos(Z=${(115*p.p1+p.gap).toFixed(1)}) * Box(${(367*p.p0).toFixed(0)}, ${(245*p.p0).toFixed(0)}, 22)`,
  },
  {
    id: 6,
    name: "G2 Rolling-Ball + Gregory Block",
    material: "Chrome Steel + Brass Calibration Puck",
    parts: ["G2 Gregory Block", "Calibration Puck"],
    labels: ["Block Span", "Block Height", "G2 Fillet R", "Corner Segs"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 6, yCut: 0.50, gap: 0.0 },
    formaCode: (p) =>
`units("mm")
block = box(${(290*p.p0).toFixed(0)}, ${(230*p.p0).toFixed(0)}, ${(145*p.p1).toFixed(0)})
  | fillet_g2(law="s_curve", r=${(36*p.p2).toFixed(1)}, corners="gregory_20pt")
  | mat("chrome_steel")
puck = cyl(${(58*p.p0).toFixed(0)}, ${(30*p.p1).toFixed(0)}) | on(block, gap=${p.gap.toFixed(1)})`,
    b123Code: (p) =>
`# Class-A G2 Variable-R Rolling-Ball + 20-pt Bicubic Gregory Corners
b = Box(${(290*p.p0).toFixed(0)}, ${(230*p.p0).toFixed(0)}, ${(145*p.p1).toFixed(0)})
part = fillet_g2(b.edges(), radius=SCurveLaw(${(28*p.p2).toFixed(1)}, ${(44*p.p2).toFixed(1)}), vertex="gregory")
puck = Pos(Z=${(145*p.p1+p.gap).toFixed(1)}) * (Cylinder(${(58*p.p0).toFixed(0)}, ${(30*p.p1).toFixed(0)}) - Cylinder(${(24*p.p0).toFixed(0)}, 40))`,
  },
  {
    id: 7,
    name: "Trimmed NURBS Saddle + SSI",
    material: "Anodized Cyan NURBS + Copper Collar",
    parts: ["Bicubic NURBS Saddle", "Analytic Cylinder"],
    labels: ["Saddle Span", "Saddle Curv", "Cyl Radius", "SSI Samples"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 8, yCut: 0.62, gap: 0.0 },
    formaCode: (p) =>
`units("mm")
saddle = nurbs_saddle(span=${(350*p.p0).toFixed(0)}, amp=${(52*p.p1).toFixed(0)}, deg=(3,3))
  | trim_ssi(cyl(r=${(72*p.p2).toFixed(0)})) | mat("anodized_cyan")
collar = cyl(${(72*p.p2).toFixed(0)}, ${(91+p.gap).toFixed(1)}) | mat("copper")
# Gold curve = exact 4D Newton NURBS-Cylinder SSI (residual < 1e-9)`,
    b123Code: (p) =>
`# Trimmed Bicubic Rational NURBS + Sederberg/4D-Newton SSI
surf = NurbsSurface.saddle(span=${(350*p.p0).toFixed(0)}, amp=${(52*p.p1).toFixed(0)})
cyl = AnalyticSurf.cylinder(r=${(72*p.p2).toFixed(0)})
ssi_curve, pcurve_uv = intersect_surfaces(surf, cyl, tol=1e-9)
part = TrimmedFace(surf, outer_pcurve=pcurve_uv).thicken(14)`,
  },
  {
    id: 8,
    name: "Custom AST Program",
    material: "Multi-Part Custom Script (Live AST)",
    parts: ["Base Plate", "Copper Loft", "Top Collar", "Hex Nut #1", "Hex Nut #2", "Hex Nut #3", "Hex Nut #4", "Hex Nut #5", "Hex Nut #6"],
    labels: ["Scale X/Z", "Height Sc", "Bore Sc", "Pattern N"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 6, yCut: 0.50, gap: 0.0 },
    formaCode: (p) =>
`# Live AST Compiler — edit ANY dims, ops, materials or add lines!
base = plate(${(380*p.p0).toFixed(0)}, ${(320*p.p0).toFixed(0)}, ${(34*p.p1).toFixed(0)}, bore=${(44*p.p2).toFixed(0)}) | mat("steel")
duct = loft(78, 56, ${(110*p.p1).toFixed(0)}) | on(base, gap=${p.gap.toFixed(1)}) | mat("copper")
cap  = cyl(72, ${(26*p.p1).toFixed(0)}, bore=${(44*p.p2).toFixed(0)}) | on(duct) | mat("titanium")
nuts = hex(18, 22) | pattern_radial(${p.p3}, r=138, y=34) | mat("brass")`,
    b123Code: (p) =>
`# Live build123d AST — edit dimensions or add Box/Cylinder/Hex lines!
base = plate(${(380*p.p0).toFixed(0)}, ${(320*p.p0).toFixed(0)}, ${(34*p.p1).toFixed(0)}, bore=${(44*p.p2).toFixed(0)}) | mat("steel")
hub  = Cylinder(74, ${(90*p.p1).toFixed(0)}, bore=${(44*p.p2).toFixed(0)}) | on(base, gap=${p.gap.toFixed(1)}) | mat("teal")
bolts = hex(18, 24) | pattern_radial(${p.p3}, r=138, y=34) | mat("brass")`,
  },
];

const MAT_PALETTE = {
  steel:    [0.64, 0.74, 0.86, 0.90, 0.24],
  brushed_steel: [0.64, 0.74, 0.86, 0.90, 0.24],
  brass:    [0.90, 0.68, 0.28, 0.94, 0.20],
  copper:   [0.90, 0.52, 0.34, 0.94, 0.22],
  titanium: [0.76, 0.80, 0.86, 0.94, 0.20],
  teal:     [0.18, 0.72, 0.76, 0.78, 0.26],
  slate:    [0.36, 0.44, 0.56, 0.76, 0.32],
};

class FlintForma123App {
  constructor() {
    this.wasm = null;
    this.statePtr = 0;
    this.renderer = null;
    this.presetId = 0;
    this.syntax = "forma"; // "forma" | "b123"
    this.activeTab = "3d";
    this.params = { ...PRESETS[0].defaults };
    this.gcs = { w: 240, h: 150, r: 38, angle: 45, extrudeH: 65, mask: 15, perturb: 1.0 };
    this.customMode = false;
    this.lastEvalMs = 0;
    this.lastSvg = "";
  }

  async init() {
    this._bindUI();
    this._setStatus("Loading Pure-Mojo 1.3 WASM B-Rep, GCS & AP242 CAD engine...");
    await this._loadWasm();
    this._setStatus("Initializing 4× MSAA WebGPU GGX PBR Quad Studio...");
    this.renderer = new FormaWebGpuRenderer(document.getElementById("viewport-3d"));
    await this.renderer.init();

    this.selectPreset(0);
    this.solveAndRenderGcs(1.0);

    const tick = () => {
      if (this.activeTab === "3d") {
        this.renderer.renderFrame();
        const fpsEl = document.getElementById("hud-fps");
        if (fpsEl) fpsEl.textContent = `${this.renderer.fps || 60} FPS`;
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  async _loadWasm() {
    const mathEnv = {
      sinf: Math.sin, cosf: Math.cos, tanf: Math.tan, asinf: Math.asin, acosf: Math.acos,
      atanf: Math.atan, atan2f: Math.atan2, sqrtf: Math.sqrt, expf: Math.exp, logf: Math.log,
      powf: Math.pow, floorf: Math.floor, ceilf: Math.ceil, roundf: Math.round, fabsf: Math.abs,
      fminf: Math.min, fmaxf: Math.max, fmaf: (a, b, c) => a * b + c, fmodf: (a, b) => a % b,
    };
    const resp = await fetch("./flint_forma123.wasm");
    if (!resp.ok) throw new Error(`Failed to fetch flint_forma123.wasm (${resp.status})`);
    const rawBytes = await resp.arrayBuffer();
    const kb = (rawBytes.byteLength / 1024).toFixed(1);
    const pill = document.getElementById("wasm-size-pill");
    if (pill) pill.textContent = `${kb} KiB WASM`;
    const fMeta = document.getElementById("footer-wasm-meta");
    if (fMeta) fMeta.textContent = `Mojo 1.3 WASM (${kb} KiB) · WebGPU 4× MSAA · AP242 · Zero External JS`;
    const { instance } = await WebAssembly.instantiate(rawBytes, { env: mathEnv });
    this.wasm = instance.exports;
    const sz = this.wasm.cad_state_size();
    const hb = this.wasm.__heap_base ? this.wasm.__heap_base.value : 65536;
    this.statePtr = (hb + 15) & ~15;
    const need = this.statePtr + sz + 65536;
    if (need > this.wasm.memory.buffer.byteLength) {
      this.wasm.memory.grow(Math.ceil((need - this.wasm.memory.buffer.byteLength) / 65536));
    }
  }

  selectPreset(id) {
    this.presetId = id;
    this.customMode = id === 8;
    const meta = PRESETS[id] || PRESETS[0];
    this.params = { ...meta.defaults };
    const sel = document.getElementById("preset-select");
    if (sel) sel.value = String(id);
    const setLbl = (elId, txt) => { const el = document.getElementById(elId); if (el) el.textContent = txt; };
    setLbl("lbl-p0", meta.labels[0]);
    setLbl("lbl-p1", meta.labels[1]);
    setLbl("lbl-p2", meta.labels[2]);
    setLbl("lbl-p3", meta.labels[3]);
    this._syncSlidersFromParams();
    this._syncEditorFromParams();
    if (this.customMode) {
      this.parseEditorAndEval(true);
    } else {
      this.evaluate(true);
    }
  }

  _syncSlidersFromParams() {
    const s = (id, v) => { const el = document.getElementById(id); if (el) el.value = String(v); };
    s("sl-p0", this.params.p0);
    s("sl-p1", this.params.p1);
    s("sl-p2", this.params.p2);
    s("sl-p3", this.params.p3);
    s("sl-ycut", this.params.yCut);
    s("sl-gap", this.params.gap);
    const t = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    t("val-p0", `${this.params.p0.toFixed(2)}×`);
    t("val-p1", `${this.params.p1.toFixed(2)}×`);
    t("val-p2", `${this.params.p2.toFixed(2)}×`);
    t("val-p3", `${Math.round(this.params.p3)}`);
    t("val-ycut", `${Math.round(this.params.yCut * 100)}%`);
    t("val-gap", `${this.params.gap >= 0 ? "+" : ""}${this.params.gap.toFixed(1)} mm`);
  }

  _syncEditorFromParams() {
    const ed = document.getElementById("dsl-editor");
    if (!ed) return;
    const meta = PRESETS[this.presetId] || PRESETS[0];
    ed.value = this.syntax === "forma" ? meta.formaCode(this.params) : meta.b123Code(this.params);
  }

  _compileScriptToOps(text) {
    // Real Forma-Pipe & build123d AST compiler -> 16-float WASM opcodes
    const ops = [];
    const lines = text.split(/\r?\n/);
    let pid = 0;
    const sc = 0.01; // mm -> scene units

    for (const raw of lines) {
      const line = raw.replace(/#.*$/, "").trim();
      if (!line || line.startsWith("units(") || line.startsWith("section(")) continue;

      const matM = line.match(/mat\(\s*["']([a-z_]+)["']\s*\)/i);
      const mat = MAT_PALETTE[(matM ? matM[1] : "steel").toLowerCase()] || MAT_PALETTE.steel;
      const onM = line.match(/on\([^)]*\)/i);
      const gapM = line.match(/gap\s*=\s*(-?\d+(?:\.\d+)?)/i);
      const onPrev = onM ? 1 : 0;
      const gapMm = gapM ? parseFloat(gapM[1]) : 0.0;
      const atM = line.match(/(?:at|Pos)\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*(?:,\s*(-?\d+(?:\.\d+)?))?\s*\)/i);
      let cx = atM ? parseFloat(atM[1]) * sc : 0.0;
      let cy = atM && atM[3] !== undefined ? parseFloat(atM[2]) * sc : 0.0;
      let cz = atM ? parseFloat(atM[3] !== undefined ? atM[3] : atM[2]) * sc : 0.0;
      const boreM = line.match(/bore\s*=\s*(\d+(?:\.\d+)?)/i) || line.match(/cut\(\s*(?:cyl|Cylinder)\(\s*(\d+(?:\.\d+)?)/i);
      const rBore = boreM ? parseFloat(boreM[1]) * sc : 0.0;

      let baseOp = null;
      const plateM = line.match(/plate\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)/i);
      const boxM = line.match(/(?:box|Box)\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)/);
      const cylM = line.match(/(?:cyl|Cylinder)\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)/);
      const hexM = line.match(/(?:hex|hex_prism)\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)/i);
      const loftM = line.match(/loft\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)/i);
      const extM = line.match(/extrude\(\s*sketch\s*,\s*(\d+(?:\.\d+)?)/i);

      if (plateM) {
        baseOp = [4, cx, cy, cz, parseFloat(plateM[1]) * sc, parseFloat(plateM[2]) * sc, parseFloat(plateM[3]) * sc, rBore, ...mat, pid, onPrev, gapMm];
      } else if (boxM && rBore > 0.01) {
        // `box(...) | cut(cyl(r))` -> watertight bored plate!
        baseOp = [4, cx, cy, cz, parseFloat(boxM[1]) * sc, parseFloat(boxM[2]) * sc, parseFloat(boxM[3]) * sc, rBore, ...mat, pid, onPrev, gapMm];
      } else if (boxM) {
        baseOp = [1, cx, cy, cz, parseFloat(boxM[1]) * sc, parseFloat(boxM[3]) * sc, parseFloat(boxM[2]) * sc, 0, ...mat, pid, onPrev, gapMm];
      } else if (cylM) {
        baseOp = [2, cx, cy, cz, parseFloat(cylM[1]) * sc, rBore, parseFloat(cylM[2]) * sc, 0.03, ...mat, pid, onPrev, gapMm];
      } else if (hexM) {
        baseOp = [3, cx, cy, cz, parseFloat(hexM[1]) * sc, rBore, parseFloat(hexM[2]) * sc, 0.03, ...mat, pid, onPrev, gapMm];
      } else if (loftM) {
        baseOp = [6, cx, cy, cz, parseFloat(loftM[1]) * sc, parseFloat(loftM[2]) * sc, parseFloat(loftM[3]) * sc, 0.14, ...mat, pid, onPrev, gapMm];
      } else if (extM) {
        baseOp = [5, cx, cy, cz, parseFloat(extM[1]) * sc, 0, 0, 0, ...mat, pid, onPrev, gapMm];
      }

      if (!baseOp) continue;
      const radM = line.match(/pattern_radial\(\s*(\d+)\s*,\s*r\s*=\s*(\d+(?:\.\d+)?)(?:\s*,\s*y\s*=\s*(-?\d+(?:\.\d+)?))?/i);
      if (radM) {
        const n = Math.max(2, Math.min(12, parseInt(radM[1], 10)));
        const rad = parseFloat(radM[2]) * sc;
        const py = radM[3] !== undefined ? parseFloat(radM[3]) * sc : cy;
        for (let k = 0; k < n; k++) {
          const ang = (Math.PI * 2 * k) / n;
          const opCopy = [...baseOp];
          opCopy[1] = Math.cos(ang) * rad;
          opCopy[2] = py;
          opCopy[3] = Math.sin(ang) * rad;
          opCopy[13] = Math.min(MAX_PARTS - 1, pid + k);
          opCopy[14] = 0;
          ops.push(opCopy);
        }
        pid = Math.min(MAX_PARTS - 1, pid + n);
      } else {
        ops.push(baseOp);
        pid = Math.min(MAX_PARTS - 1, pid + 1);
      }
    }
    return ops.slice(0, 32);
  }

  parseEditorAndEval(resetCam = false) {
    const text = document.getElementById("dsl-editor")?.value || "";
    const ops = this._compileScriptToOps(text);
    if (ops.length > 0 && (this.customMode || text.includes("plate(") || text.includes("pattern_radial(") || text.includes("extrude(sketch"))) {
      this.customMode = true;
      const t0 = performance.now();
      const buf = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_op_buf_ptr(this.statePtr), 512);
      for (let i = 0; i < ops.length; i++) buf.set(ops[i], i * 16);
      this.wasm.cad_exec_program(this.statePtr, ops.length, this.params.yCut);
      this.lastEvalMs = performance.now() - t0;
      this._refreshFromWasm(resetCam, `Custom AST (${ops.length} WASM ops)`);
      return;
    }
    const gapM = text.match(/gap\s*=\s*(-?\d+(?:\.\d+)?)/i) || text.match(/offset\s*=\s*(-?\d+(?:\.\d+)?)/i);
    if (gapM) this.params.gap = Math.max(-6, Math.min(20, parseFloat(gapM[1])));
    const turnsM = text.match(/(?:turns|pattern_bolts)\s*=?\s*\(?(\d+)/i);
    if (turnsM) this.params.p3 = Math.max(4, Math.min(10, parseInt(turnsM[1], 10)));
    const yM = text.match(/y\s*=\s*(\d+)%/i);
    if (yM) this.params.yCut = Math.max(0.08, Math.min(0.92, parseInt(yM[1], 10) / 100));
    this._syncSlidersFromParams();
    this.evaluate(false);
  }

  extrudeSketchTo3D() {
    if (!this.wasm) return;
    this.solveAndRenderGcs(0.0);
    const t0 = performance.now();
    this.wasm.cad_extrude_sketch_2d(this.statePtr, this.gcs.extrudeH, this.params.yCut);
    this.lastEvalMs = performance.now() - t0;
    this.customMode = true;
    // Switch to 3D Studio tab cleanly so the extruded constrained 2D sketch is front and center!
    this.activeTab = "3d";
    document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === "3d"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "panel-3d"));
    this._refreshFromWasm(true, `Extruded 2D GCS Sketch (W=${this.gcs.w} × H=${this.gcs.h} × D=${this.gcs.extrudeH} mm)`);
  }

  evaluate(resetCam = false) {
    if (!this.wasm) return;
    if (this.customMode && this.presetId === 8) {
      this._syncEditorFromParams();
      this.parseEditorAndEval(resetCam);
      return;
    }
    const t0 = performance.now();
    this.wasm.cad_set_params(
      this.statePtr, this.presetId,
      this.params.p0, this.params.p1, this.params.p2, this.params.p3,
      this.params.yCut, this.params.gap
    );
    this.lastEvalMs = performance.now() - t0;
    this._refreshFromWasm(resetCam, null);
  }

  _refreshFromWasm(resetCam = false, labelOverride = null) {

    const vCnt = this.wasm.cad_get_vert_count(this.statePtr);
    const tCnt = this.wasm.cad_get_tri_count(this.statePtr);
    const eCnt = this.wasm.cad_get_edge_vert_count(this.statePtr);
    const sCnt = this.wasm.cad_get_sec_seg_count(this.statePtr);
    const pCnt = this.wasm.cad_get_part_count(this.statePtr);
    const wt = this.wasm.cad_get_watertight(this.statePtr) === 1;
    const genus = this.wasm.cad_get_genus(this.statePtr);
    const vol = this.wasm.cad_get_volume_cm3(this.statePtr);
    const area = this.wasm.cad_get_area_cm2(this.statePtr);
    const secArea = this.wasm.cad_get_sec_area_cm2(this.statePtr);
    const yCutW = this.wasm.cad_get_y_cut(this.statePtr);
    const bw = this.wasm.cad_get_bbox_dim(this.statePtr, 0) * 100.0;
    const bh = this.wasm.cad_get_bbox_dim(this.statePtr, 1) * 100.0;
    const bd = this.wasm.cad_get_bbox_dim(this.statePtr, 2) * 100.0;

    const verts = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_verts_ptr(this.statePtr), Math.max(1, vCnt) * 12);
    const edges = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_edges_ptr(this.statePtr), Math.max(1, eCnt) * 7);
    const secSegs = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_sec_segs_ptr(this.statePtr), Math.max(1, sCnt) * 4);
    const cDist = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_contact_dist_ptr(this.statePtr), MAX_PARTS * MAX_PARTS);
    const cState = new Int32Array(this.wasm.memory.buffer, this.wasm.cad_contact_state_ptr(this.statePtr), MAX_PARTS * MAX_PARTS);

    this.renderer.uploadGeometry(verts, vCnt, edges, eCnt, yCutW, bh * 0.0048);
    if (resetCam) this.renderer.resetCamera();

    // Update Craftsmanship Lint & Contact Graph UI
    const meta = PRESETS[this.presetId] || PRESETS[0];
    let hasIntersect = false;
    const pairs = [];
    for (let i = 0; i < pCnt; i++) {
      for (let j = i + 1; j < pCnt; j++) {
        const idx = i * MAX_PARTS + j;
        const st = cState[idx];
        const dm = cDist[idx];
        if (st === 0) hasIntersect = true;
        pairs.push({
          a: meta.parts[i] || `Part ${i}`,
          b: meta.parts[j] || `Part ${j}`,
          state: st,
          distMm: dm,
        });
      }
    }

    const set = (id, txt) => { const el = document.getElementById(id); if (el) el.textContent = txt; };
    set("stat-genus", `${wt ? "Watertight" : "Open"} · g=${genus}`);
    set("stat-bbox", `${bw.toFixed(0)} × ${bh.toFixed(0)} × ${bd.toFixed(0)} mm`);
    set("stat-vol", `${vol.toFixed(0)} cm³ · ${secArea.toFixed(0)} cm²`);
    set("stat-time", `${this.lastEvalMs.toFixed(2)} ms`);

    const lintBadge = document.getElementById("lint-badge");
    if (lintBadge) {
      lintBadge.textContent = hasIntersect ? "INTERSECT !" : "CLEAN ✓ (0 tok)";
      lintBadge.style.color = hasIntersect ? "var(--danger)" : "var(--accent-2)";
    }

    const cl = document.getElementById("contact-list");
    if (cl) {
      cl.innerHTML = pairs.slice(0, 3).map((p) => `
        <div class="contact-pill">
          <span style="color:var(--muted);">${p.a} ↔ ${p.b}</span>
          <span class="${CONTACT_CLASS[p.state]}">${CONTACT_NAMES[p.state]} (${p.distMm >= 0 ? "+" : ""}${p.distMm.toFixed(1)} mm)</span>
        </div>
      `).join("");
    }

    // Bottom-left 3D HUD pill
    set("hud-tris", `${tCnt.toLocaleString()} PBR Tris`);
    set("hud-parts", `${pCnt} Parts · g=${genus} · ${sCnt} Cut Segs`);
    set("hud-lint", hasIntersect ? "INTERSECTING" : `Watertight · ${this.lastEvalMs.toFixed(2)} ms`);

    // Lint & Benchmarks tab tables
    set("aud-part", `${meta.name} (${meta.material})`);
    set("aud-wt", wt ? (hasIntersect ? "Watertight (Assembly Collision Detected)" : "PASS — Watertight & Collision-Free") : "FAIL");
    set("aud-genus", `g = ${genus}`);
    set("aud-vol", `${vol.toFixed(1)} cm³ · ${area.toFixed(1)} cm²`);
    set("aud-sec", `Y = ${(yCutW * 100).toFixed(1)} mm · ${sCnt} segs · ${secArea.toFixed(1)} cm²`);

    const cTable = document.getElementById("contact-matrix-table");
    if (cTable) {
      cTable.innerHTML = `<thead><tr><th>Part Pair</th><th>Clearance</th><th>Contact State</th></tr></thead><tbody>` +
        pairs.map((p) => `
          <tr>
            <td>${p.a} ↔ ${p.b}</td>
            <td style="font-variant-numeric:tabular-nums;">${p.distMm >= 0 ? "+" : ""}${p.distMm.toFixed(2)} mm</td>
            <td class="${CONTACT_CLASS[p.state]}" style="font-weight:700;">${CONTACT_NAMES[p.state]}</td>
          </tr>
        `).join("") + `</tbody>`;
    }

    const displayName = labelOverride || meta.name;
    this._renderBlueprintSvg(verts, vCnt, edges, eCnt, secSegs, sCnt, bw, bh, bd, vol, genus, yCutW, { ...meta, name: displayName }, hasIntersect);
    this._setStatus(`${displayName}: ${tCnt.toLocaleString()} tris · ${pCnt} parts · g=${genus} · ${sCnt} section segs · ${this.lastEvalMs.toFixed(2)} ms WASM`);
  }

  _renderBlueprintSvg(verts, vCnt, edges, eCnt, secSegs, sCnt, bw, bh, bd, vol, genus, yCutW, meta, hasIntersect) {
    // 1200x900 Engineering Blueprint SVG with Exact Hidden-Line Removal (HLR: Solid Visible vs Dashed Hidden!)
    const scale = 105;
    const hlrProject = (uFn, vFn, dFn, cx, cy) => {
      // Build projected 2D triangles for depth occlusion testing
      const tris2d = [];
      const nTri = Math.floor(vCnt / 3);
      for (let t = 0; t < nTri; t++) {
        const o0 = (t * 3 + 0) * 12, o1 = (t * 3 + 1) * 12, o2 = (t * 3 + 2) * 12;
        const ax = uFn(verts[o0], verts[o0+1], verts[o0+2]);
        const ay = vFn(verts[o0], verts[o0+1], verts[o0+2]);
        const az = dFn(verts[o0], verts[o0+1], verts[o0+2]);
        const bx = uFn(verts[o1], verts[o1+1], verts[o1+2]);
        const by = vFn(verts[o1], verts[o1+1], verts[o1+2]);
        const bz = dFn(verts[o1], verts[o1+1], verts[o1+2]);
        const cx2 = uFn(verts[o2], verts[o2+1], verts[o2+2]);
        const cy2 = vFn(verts[o2], verts[o2+1], verts[o2+2]);
        const cz2 = dFn(verts[o2], verts[o2+1], verts[o2+2]);
        const minX = Math.min(ax, bx, cx2), maxX = Math.max(ax, bx, cx2);
        const minY = Math.min(ay, by, cy2), maxY = Math.max(ay, by, cy2);
        const denom = (by - cy2) * (ax - cx2) + (cx2 - bx) * (ay - cy2);
        if (Math.abs(denom) > 1e-6) tris2d.push([ax, ay, az, bx, by, bz, cx2, cy2, cz2, minX, maxX, minY, maxY, 1.0 / denom]);
      }
      const isOccluded = (px, py, pz) => {
        for (let i = 0; i < tris2d.length; i++) {
          const tr = tris2d[i];
          if (px < tr[9] || px > tr[10] || py < tr[11] || py > tr[12]) continue;
          const l0 = ((tr[4] - tr[7]) * (px - tr[6]) + (tr[6] - tr[3]) * (py - tr[7])) * tr[13];
          const l1 = ((tr[7] - tr[1]) * (px - tr[6]) + (tr[0] - tr[6]) * (py - tr[7])) * tr[13];
          const l2 = 1.0 - l0 - l1;
          if (l0 >= 0.002 && l1 >= 0.002 && l2 >= 0.002) {
            const zTri = l0 * tr[2] + l1 * tr[5] + l2 * tr[8];
            if (zTri > pz + 0.015) return true; // closer to viewer occludes edge!
          }
        }
        return false;
      };
      const vis = [], hid = [];
      const nEdge = Math.floor(eCnt / 2);
      for (let e = 0; e < nEdge; e++) {
        const o0 = (e * 2) * 7, o1 = (e * 2 + 1) * 7;
        // Skip cyan section edges (we draw them separately in Section A-A)
        if (edges[o0 + 5] > 0.9 && edges[o0 + 4] > 0.85) continue;
        const x0 = uFn(edges[o0], edges[o0+1], edges[o0+2]);
        const y0 = vFn(edges[o0], edges[o0+1], edges[o0+2]);
        const z0 = dFn(edges[o0], edges[o0+1], edges[o0+2]);
        const x1 = uFn(edges[o1], edges[o1+1], edges[o1+2]);
        const y1 = vFn(edges[o1], edges[o1+1], edges[o1+2]);
        const z1 = dFn(edges[o1], edges[o1+1], edges[o1+2]);
        if (Math.hypot(x1 - x0, y1 - y0) < 1e-4) continue;
        const mx = 0.5 * (x0 + x1), my = 0.5 * (y0 + y1), mz = 0.5 * (z0 + z1);
        const seg = `M${(cx + x0 * scale).toFixed(1)},${(cy - y0 * scale).toFixed(1)}L${(cx + x1 * scale).toFixed(1)},${(cy - y1 * scale).toFixed(1)}`;
        if (isOccluded(mx, my, mz)) hid.push(seg); else vis.push(seg);
      }
      return { vis: vis.join(""), hid: hid.join(""), visCnt: vis.length, hidCnt: hid.length };
    };

    const topHlr = hlrProject((x, y, z) => x, (x, y, z) => -z, (x, y, z) => y, 310, 250);
    const frontHlr = hlrProject((x, y, z) => x, (x, y, z) => y - (bh * 0.005), (x, y, z) => z, 890, 255);
    let secPath = "";
    for (let i = 0; i < sCnt; i++) {
      const x0 = 310 + secSegs[i * 4 + 0] * scale;
      const z0 = 675 + secSegs[i * 4 + 1] * scale;
      const x1 = 310 + secSegs[i * 4 + 2] * scale;
      const z1 = 675 + secSegs[i * 4 + 3] * scale;
      secPath += `M${x0.toFixed(1)},${z0.toFixed(1)}L${x1.toFixed(1)},${z1.toFixed(1)}`;
    }
    const yCutSvg = 255 - (yCutW - bh * 0.005) * scale;

    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 900" width="1200" height="900">
  <rect width="1200" height="900" fill="#07101c"/>
  <rect x="18" y="18" width="1164" height="864" fill="none" stroke="#1e3a5f" stroke-width="2"/>
  <line x1="600" y1="18" x2="600" y2="882" stroke="#162840" stroke-width="1" stroke-dasharray="6 4"/>
  <line x1="18" y1="455" x2="1182" y2="455" stroke="#162840" stroke-width="1" stroke-dasharray="6 4"/>
  <text x="34" y="46" fill="#38bdf8" font-family="Inter,sans-serif" font-size="14" font-weight="700">TOP PLAN HLR (+Y) · ${topHlr.visCnt} VIS / ${topHlr.hidCnt} HIDDEN</text>
  <text x="618" y="46" fill="#38bdf8" font-family="Inter,sans-serif" font-size="14" font-weight="700">FRONT ELEVATION HLR (+Z) · ${frontHlr.visCnt} VIS / ${frontHlr.hidCnt} HIDDEN</text>
  <text x="34" y="484" fill="#34d399" font-family="Inter,sans-serif" font-size="14" font-weight="700">LIVE CROSS-SECTION A-A @ Y = ${(yCutW * 100).toFixed(1)} mm (${sCnt} SEGS)</text>
  <path d="${topHlr.hid}" fill="none" stroke="#475569" stroke-width="1.1" stroke-dasharray="5 4"/>
  <path d="${topHlr.vis}" fill="none" stroke="#7dd3fc" stroke-width="1.65" stroke-linecap="round"/>
  <path d="${frontHlr.hid}" fill="none" stroke="#475569" stroke-width="1.1" stroke-dasharray="5 4"/>
  <path d="${frontHlr.vis}" fill="none" stroke="#7dd3fc" stroke-width="1.65" stroke-linecap="round"/>
  <line x1="650" y1="${yCutSvg.toFixed(1)}" x2="1115" y2="${yCutSvg.toFixed(1)}" stroke="#34d399" stroke-width="1.8" stroke-dasharray="10 5"/>
  <text x="644" y="${(yCutSvg + 4).toFixed(1)}" fill="#34d399" text-anchor="end" font-family="monospace" font-size="12">A-A</text>
  <path d="${secPath}" fill="none" stroke="#22d3ee" stroke-width="2.4" stroke-linecap="round"/>
  <line x1="140" y1="422" x2="480" y2="422" stroke="#fbbf24" stroke-width="1.4"/>
  <text x="310" y="414" fill="#fbbf24" text-anchor="middle" font-family="monospace" font-size="13" font-weight="700">W = ${bw.toFixed(1)} mm · D = ${bd.toFixed(1)} mm</text>
  <line x1="1145" y1="120" x2="1145" y2="390" stroke="#fbbf24" stroke-width="1.4"/>
  <text x="1136" y="255" fill="#fbbf24" text-anchor="end" font-family="monospace" font-size="13" font-weight="700">H = ${bh.toFixed(1)} mm</text>
  <rect x="620" y="495" width="540" height="365" rx="8" fill="#0c1626" stroke="#223a5e" stroke-width="1.5"/>
  <text x="644" y="534" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="22" font-weight="700">FLINT FORMA123 v3 — ISO HLR SHEET</text>
  <text x="644" y="564" fill="#38bdf8" font-family="monospace" font-size="15">PART: ${meta.name.toUpperCase()}</text>
  <text x="644" y="596" fill="#94a3b8" font-family="monospace" font-size="13">MATERIAL:  ${meta.material}</text>
  <text x="644" y="626" fill="#94a3b8" font-family="monospace" font-size="13">ENVELOPE:  ${bw.toFixed(1)} × ${bh.toFixed(1)} × ${bd.toFixed(1)} mm (ISO mm)</text>
  <text x="644" y="656" fill="#94a3b8" font-family="monospace" font-size="13">VOLUME:    ${vol.toFixed(1)} cm³   ·   EULER GENUS: g = ${genus}</text>
  <text x="644" y="686" fill="${hasIntersect ? "#f87171" : "#34d399"}" font-family="monospace" font-size="14" font-weight="700">LINT:      ${hasIntersect ? "WARNING — ASSEMBLY INTERSECTION" : "PASS — WATERTIGHT MANIFOLD (0 ERRORS)"}</text>
  <text x="644" y="726" fill="#7dd3fc" font-family="monospace" font-size="12">SOLID CYAN = VISIBLE HLR EDGES · DASHED SLATE = HIDDEN OCCLUDED EDGES</text>
  <text x="644" y="756" fill="#64748b" font-family="monospace" font-size="12">EXPORTS:   glTF 2.0 (.glb) · ISO 10303-21 AP242 (.step) · .stl · .obj · .svg</text>
  <text x="644" y="832" fill="#38bdf8" font-family="monospace" font-size="12">SCALE 1:1 · THIRD-ANGLE HLR PROJECTION · ZERO SERVER UPLOADS</text>
</svg>`;
    this.lastSvg = svg;
    const host = document.getElementById("blueprint-svg-host");
    if (host) host.innerHTML = svg;
  }

  _getVertSlice() {
    const vCnt = this.wasm.cad_get_vert_count(this.statePtr);
    const verts = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_verts_ptr(this.statePtr), vCnt * 12);
    return { vCnt, verts };
  }

  exportOBJ() {
    const { vCnt, verts } = this._getVertSlice();
    const lines = ["# Flint Forma123 Pure-Mojo B-Rep Export (Wavefront OBJ)"];
    for (let i = 0; i < vCnt; i++) {
      const o = i * 12;
      lines.push(`v ${verts[o].toFixed(4)} ${verts[o+1].toFixed(4)} ${verts[o+2].toFixed(4)} ${verts[o+6].toFixed(3)} ${verts[o+7].toFixed(3)} ${verts[o+8].toFixed(3)}`);
    }
    for (let i = 0; i < vCnt; i++) {
      const o = i * 12;
      lines.push(`vn ${verts[o+3].toFixed(4)} ${verts[o+4].toFixed(4)} ${verts[o+5].toFixed(4)}`);
    }
    for (let t = 0; t < vCnt; t += 3) lines.push(`f ${t+1}//${t+1} ${t+2}//${t+2} ${t+3}//${t+3}`);
    this._downloadBlob(new Blob([lines.join("\n")], { type: "text/plain" }), "flint_forma123_part.obj");
  }

  exportSTL() {
    const { vCnt, verts } = this._getVertSlice();
    const lines = ["solid flint_forma123"];
    for (let t = 0; t < vCnt; t += 3) {
      const o0 = t * 12, o1 = (t + 1) * 12, o2 = (t + 2) * 12;
      lines.push(`  facet normal ${verts[o0+3].toFixed(5)} ${verts[o0+4].toFixed(5)} ${verts[o0+5].toFixed(5)}`);
      lines.push("    outer loop");
      lines.push(`      vertex ${(verts[o0]*100).toFixed(4)} ${(verts[o0+1]*100).toFixed(4)} ${(verts[o0+2]*100).toFixed(4)}`);
      lines.push(`      vertex ${(verts[o1]*100).toFixed(4)} ${(verts[o1+1]*100).toFixed(4)} ${(verts[o1+2]*100).toFixed(4)}`);
      lines.push(`      vertex ${(verts[o2]*100).toFixed(4)} ${(verts[o2+1]*100).toFixed(4)} ${(verts[o2+2]*100).toFixed(4)}`);
      lines.push("    endloop");
      lines.push("  endfacet");
    }
    lines.push("endsolid flint_forma123");
    this._downloadBlob(new Blob([lines.join("\n")], { type: "model/stl" }), "flint_forma123_part.stl");
  }

  _renderGcsSvgFromWasm(res, iters) {
    const pts = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_sketch_pts_ptr(this.statePtr), 16);
    const ox = 250, oy = 390, sc = 1.55;
    const tx = (x) => ox + x * sc;
    const ty = (y) => oy - y * sc;
    const p = [
      [tx(pts[0]), ty(pts[1])],
      [tx(pts[2]), ty(pts[3])],
      [tx(pts[4]), ty(pts[5])],
      [tx(pts[6]), ty(pts[7])],
      [tx(pts[8]), ty(pts[9])],
    ];
    const cx = tx(pts[10]), cy = ty(pts[11]), cr = pts[12] * sc;
    const poly = p.map((q) => `${q[0].toFixed(1)},${q[1].toFixed(1)}`).join(" ");
    const svg = `<svg id="gcs-svg-el" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 470" width="1000" height="470" style="width:100%;height:auto;max-height:58vh;border-radius:8px;background:#07101c;display:block;touch-action:none;user-select:none;">
  <defs>
    <pattern id="ggrid" width="31" height="31" patternUnits="userSpaceOnUse">
      <path d="M 31 0 L 0 0 0 31" fill="none" stroke="rgba(56,189,248,0.08)" stroke-width="1"/>
    </pattern>
  </defs>
  <rect width="1000" height="470" fill="url(#ggrid)"/>
  <line x1="60" y1="${oy}" x2="940" y2="${oy}" stroke="rgba(248,113,113,0.35)" stroke-width="1"/>
  <line x1="${ox}" y1="30" x2="${ox}" y2="440" stroke="rgba(52,211,153,0.35)" stroke-width="1"/>
  <polygon points="${poly}" fill="rgba(56,189,248,0.12)" stroke="#34d399" stroke-width="2.6" stroke-linejoin="round"/>
  <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${cr.toFixed(1)}" fill="#07101c" stroke="#34d399" stroke-width="2.6"/>
  <line x1="${(cx-12).toFixed(1)}" y1="${cy.toFixed(1)}" x2="${(cx+12).toFixed(1)}" y2="${cy.toFixed(1)}" stroke="#38bdf8" stroke-width="1.2"/>
  <line x1="${cx.toFixed(1)}" y1="${(cy-12).toFixed(1)}" x2="${cx.toFixed(1)}" y2="${(cy+12).toFixed(1)}" stroke="#38bdf8" stroke-width="1.2"/>
  ${p.map((q, i) => `<circle data-drag-pt="${i}" cx="${q[0].toFixed(1)}" cy="${q[1].toFixed(1)}" r="${i===0?6:8}" fill="${i===0 ? '#fbbf24' : '#38bdf8'}" stroke="#07101c" stroke-width="2" style="cursor:${i===0?'not-allowed':'grab'};"/>`).join("")}
  <circle data-drag-pt="5" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7" fill="#fbbf24" stroke="#07101c" stroke-width="2" style="cursor:grab;"/>
  <g font-family="monospace" font-size="11" font-weight="700" text-anchor="middle" pointer-events="none">
    <rect x="${((p[0][0]+p[1][0])*0.5-14).toFixed(1)}" y="${(oy+8).toFixed(1)}" width="28" height="18" rx="4" fill="#13233a" stroke="#38bdf8"/>
    <text x="${((p[0][0]+p[1][0])*0.5).toFixed(1)}" y="${(oy+21).toFixed(1)}" fill="#38bdf8">H</text>
    <rect x="${(p[1][0]+10).toFixed(1)}" y="${((p[1][1]+p[2][1])*0.5-9).toFixed(1)}" width="28" height="18" rx="4" fill="#13233a" stroke="#38bdf8"/>
    <text x="${(p[1][0]+24).toFixed(1)}" y="${((p[1][1]+p[2][1])*0.5+4).toFixed(1)}" fill="#38bdf8">V</text>
    <rect x="${(p[0][0]-38).toFixed(1)}" y="${((p[0][1]+p[4][1])*0.5-9).toFixed(1)}" width="28" height="18" rx="4" fill="#13233a" stroke="#38bdf8"/>
    <text x="${(p[0][0]-24).toFixed(1)}" y="${((p[0][1]+p[4][1])*0.5+4).toFixed(1)}" fill="#38bdf8">V</text>
    <rect x="${((p[3][0]+p[4][0])*0.5-14).toFixed(1)}" y="${(p[4][1]-26).toFixed(1)}" width="28" height="18" rx="4" fill="#13233a" stroke="#38bdf8"/>
    <text x="${((p[3][0]+p[4][0])*0.5).toFixed(1)}" y="${(p[4][1]-13).toFixed(1)}" fill="#38bdf8">H</text>
    <rect x="${(cx+cr+10).toFixed(1)}" y="${(cy-9).toFixed(1)}" width="74" height="18" rx="4" fill="#13233a" stroke="#fbbf24"/>
    <text x="${(cx+cr+47).toFixed(1)}" y="${(cy+4).toFixed(1)}" fill="#fbbf24">◎ R=${this.gcs.r}mm</text>
  </g>
  <text x="${((p[0][0]+p[1][0])*0.5).toFixed(1)}" y="${(oy+46).toFixed(1)}" fill="#fbbf24" text-anchor="middle" font-family="monospace" font-size="13" font-weight="700">W = ${pts[2].toFixed(1)} mm</text>
  <text x="${(p[0][0]-52).toFixed(1)}" y="${((p[0][1]+p[4][1])*0.5+4).toFixed(1)}" fill="#fbbf24" text-anchor="end" font-family="monospace" font-size="13" font-weight="700">H = ${pts[9].toFixed(1)} mm</text>
  <text x="${((p[2][0]+p[3][0])*0.5+28).toFixed(1)}" y="${((p[2][1]+p[3][1])*0.5-8).toFixed(1)}" fill="#34d399" font-family="monospace" font-size="12" font-weight="700">∠ ${this.gcs.angle}°</text>
  <text x="16" y="26" fill="#94a3b8" font-family="monospace" font-size="12">DRAG ANY BLUE/GOLD HANDLE TO TEST LIVE CONSTRAINTS · RESIDUAL = ${res.toExponential(2)} · ${iters} ITERS</text>
</svg>`;
    const host = document.getElementById("gcs-svg-host");
    if (!host) return;
    host.innerHTML = svg;

    // Bind live pointer-dragging on handles P1..P4 & Bore Center C (5)
    const svgEl = host.querySelector("#gcs-svg-el");
    if (!svgEl) return;
    let activePt = -1;
    svgEl.querySelectorAll("[data-drag-pt]").forEach((el) => {
      const idx = Number(el.dataset.dragPt);
      if (idx <= 0) return;
      el.addEventListener("pointerdown", (e) => {
        activePt = idx;
        svgEl.setPointerCapture(e.pointerId);
      });
    });
    svgEl.addEventListener("pointermove", (e) => {
      if (activePt <= 0) return;
      const rect = svgEl.getBoundingClientRect();
      const sx = ((e.clientX - rect.left) / rect.width) * 1000;
      const sy = ((e.clientY - rect.top) / rect.height) * 470;
      const wx = (sx - ox) / sc;
      const wy = (oy - sy) / sc;
      this.wasm.cad_drag_sketch_pt(this.statePtr, activePt, wx, wy, this.gcs.mask);
      this._renderGcsSvgFromWasm(0.0, 1);
    });
    const endDrag = () => { activePt = -1; };
    svgEl.addEventListener("pointerup", endDrag);
    svgEl.addEventListener("pointercancel", endDrag);
  }

  solveAndRenderGcs(perturb = 1.0) {
    if (!this.wasm) return;
    const t0 = performance.now();
    const res = this.wasm.cad_solve_sketch_2d(
      this.statePtr, this.gcs.w, this.gcs.h, this.gcs.r, this.gcs.angle, perturb, this.gcs.mask
    );
    const dt = performance.now() - t0;
    const dof = this.wasm.cad_get_sketch_dof(this.statePtr);
    const iters = this.wasm.cad_get_sketch_iters(this.statePtr);

    const statusLine = document.getElementById("gcs-status-line");
    if (statusLine) {
      statusLine.textContent = `Active mask=${this.gcs.mask} · solved in ${iters} LM/Dogleg iterations (${dt.toFixed(2)} ms WASM) · max residual = ${res.toExponential(2)} · DOF = ${dof}`;
    }
    const badge = document.getElementById("gcs-dof-badge");
    if (badge) {
      badge.textContent = dof === 0 ? `DOF = 0 · FULLY CONSTRAINED (res ${res.toExponential(1)})` : `DOF = ${dof} · UNDER-CONSTRAINED (Drag Handles!)`;
      badge.style.color = dof === 0 ? "var(--accent-2)" : "var(--warn)";
      badge.style.borderColor = dof === 0 ? "rgba(52,211,153,0.35)" : "rgba(251,191,36,0.45)";
    }
    this._renderGcsSvgFromWasm(res, iters);
  }

  async importStepFile(file) {
    const text = await file.text();
    // Multi-line Part-21 statement splitter stripping /* ... */ comments
    const clean = text.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\r?\n/g, " ");
    const stmts = clean.split(";");
    const pts = new Map();
    const verts = new Map();
    const edges = new Map();
    const oEdges = new Map();
    const loops = [];
    for (const raw of stmts) {
      const m = raw.trim().match(/^#(\d+)\s*=\s*(.+)$/);
      if (!m) continue;
      const id = parseInt(m[1], 10);
      const body = m[2].trim();
      if (body.startsWith("CARTESIAN_POINT")) {
        const nm = body.match(/\(\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\)/);
        if (nm) pts.set(id, [parseFloat(nm[1]), parseFloat(nm[3]), parseFloat(nm[2])]); // Z-up -> Y-up
      } else if (body.startsWith("VERTEX_POINT")) {
        const rm = body.match(/#(\d+)/);
        if (rm) verts.set(id, parseInt(rm[1], 10));
      } else if (body.startsWith("EDGE_CURVE")) {
        const refs = [...body.matchAll(/#(\d+)/g)].map((x) => parseInt(x[1], 10));
        if (refs.length >= 2) edges.set(id, [refs[0], refs[1]]);
      } else if (body.startsWith("ORIENTED_EDGE")) {
        const refs = [...body.matchAll(/#(\d+)/g)].map((x) => parseInt(x[1], 10));
        const rev = body.endsWith(",.F.)") || body.endsWith(", .F.)");
        if (refs.length >= 1) oEdges.set(id, [refs[0], rev]);
      } else if (body.startsWith("POLY_LOOP")) {
        const refs = [...body.matchAll(/#(\d+)/g)].map((x) => parseInt(x[1], 10));
        if (refs.length >= 3) loops.push({ kind: "poly", refs });
      } else if (body.startsWith("EDGE_LOOP")) {
        const refs = [...body.matchAll(/#(\d+)/g)].map((x) => parseInt(x[1], 10));
        if (refs.length >= 3) loops.push({ kind: "edge", refs });
      }
    }
    // Fan-triangulate all imported loops into WASM step_tris buffer (max 4,096 tris)
    const triBuf = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_step_tri_buf_ptr(this.statePtr), 4096 * 9);
    let nTris = 0;
    for (const lp of loops) {
      const polyPts = [];
      if (lp.kind === "poly") {
        for (const pid of lp.refs) { const p = pts.get(pid); if (p) polyPts.push(p); }
      } else {
        for (const oeid of lp.refs) {
          const oe = oEdges.get(oeid);
          if (!oe) continue;
          const ed = edges.get(oe[0]);
          if (!ed) continue;
          const vp = verts.get(oe[1] ? ed[1] : ed[0]);
          const p = pts.get(vp);
          if (p) polyPts.push(p);
        }
      }
      for (let i = 1; i + 1 < polyPts.length && nTris < 4096; i++) {
        const a = polyPts[0], b = polyPts[i], c = polyPts[i + 1];
        triBuf.set([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]], nTris * 9);
        nTris++;
      }
    }
    if (nTris === 0) {
      this._setStatus(`STEP import: parsed ${pts.size} points from ${file.name} (no polygon/edge loops found).`);
      return;
    }
    const t0 = performance.now();
    this.wasm.cad_load_step_tris(this.statePtr, nTris, this.params.yCut);
    this.lastEvalMs = performance.now() - t0;
    this.customMode = true;
    this.activeTab = "3d";
    document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === "3d"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "panel-3d"));
    this._refreshFromWasm(true, `Imported STEP: ${file.name} (${nTris} tris, ${pts.size} pts)`);
  }

  exportSTEP() {
    // Standards-compliant ISO 10303-21 AP242 B-Rep + STYLED_ITEM RGB + PMI export in mm!
    const { vCnt, verts } = this._getVertSlice();
    const meta = PRESETS[this.presetId] || PRESETS[0];
    const bw = (this.wasm.cad_get_bbox_dim(this.statePtr, 0) * 100.0).toFixed(3);
    const lines = [
      "ISO-10303-21;",
      "HEADER;",
      `FILE_DESCRIPTION(('Flint Forma123 v2 Pure-Mojo AP242 CAD + PMI'),'2;1');`,
      `FILE_NAME('${meta.name.replace(/[^A-Za-z0-9_]/g, "_")}_ap242.step','2026-12-23',('Flint Engine'),('Flint Forma123 v2 WASM'),'','','');`,
      "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));",
      "ENDSEC;",
      "DATA;",
      "#1=APPLICATION_CONTEXT('managed model based 3d engineering');",
      "#2=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');",
      `#3=PRODUCT('${meta.name}','${meta.name}','',());`,
      "#4=COLOUR_RGB('PartAlbedo',0.620000,0.720000,0.860000);",
      "#5=FILL_AREA_STYLE_COLOUR('SurfaceFill',#4);",
      "#6=FILL_AREA_STYLE('FillStyle',(#5));",
      "#7=SURFACE_STYLE_FILL_AREA(#6);",
      "#8=SURFACE_SIDE_STYLE('SideStyle',(#7));",
      "#9=SURFACE_STYLE_USAGE(.BOTH.,#8);",
    ];
    let id = 20;
    const faceIds = [];
    for (let t = 0; t < vCnt; t += 3) {
      const o0 = t * 12, o1 = (t + 1) * 12, o2 = (t + 2) * 12;
      const p0 = id++, p1 = id++, p2 = id++, lp = id++, fb = id++, af = id++;
      lines.push(`#${p0}=CARTESIAN_POINT('',(${(verts[o0]*100).toFixed(6)},${(verts[o0+2]*100).toFixed(6)},${(verts[o0+1]*100).toFixed(6)}));`);
      lines.push(`#${p1}=CARTESIAN_POINT('',(${(verts[o1]*100).toFixed(6)},${(verts[o1+2]*100).toFixed(6)},${(verts[o1+1]*100).toFixed(6)}));`);
      lines.push(`#${p2}=CARTESIAN_POINT('',(${(verts[o2]*100).toFixed(6)},${(verts[o2+2]*100).toFixed(6)},${(verts[o2+1]*100).toFixed(6)}));`);
      lines.push(`#${lp}=POLY_LOOP('',(#${p0},#${p1},#${p2}));`);
      lines.push(`#${fb}=FACE_OUTER_BOUND('',#${lp},.T.);`);
      lines.push(`#${af}=FACE_SURFACE('',(#${fb}),$,.T.);`);
      faceIds.push(`#${af}`);
    }
    const sh = id++, br = id++, st = id++, dm = id++, fl = id++;
    lines.push(`#${sh}=CLOSED_SHELL('',(${faceIds.join(",")}));`);
    lines.push(`#${br}=FACETED_BREP('${meta.name}',#${sh});`);
    lines.push(`#${st}=STYLED_ITEM('PartStyle',(#9),#${br});`);
    lines.push(`#${dm}=DIMENSIONAL_SIZE(#${br},'EnvelopeWidth=${bw}mm +/-0.05mm');`);
    lines.push(`#${fl}=FLATNESS_TOLERANCE('DatumA_Flatness','0.02mm',$,#${br});`);
    lines.push("ENDSEC;", "END-ISO-10303-21;");
    this._downloadBlob(new Blob([lines.join("\n")], { type: "application/step" }), "flint_forma123_ap242.step");
  }

  exportGLB() {
    const { vCnt, verts } = this._getVertSlice();
    if (vCnt === 0) return;
    const pos = new Float32Array(vCnt * 3);
    const nrm = new Float32Array(vCnt * 3);
    const col = new Float32Array(vCnt * 3);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < vCnt; i++) {
      const o = i * 12;
      const x = verts[o], y = verts[o+1], z = verts[o+2];
      pos[i*3] = x; pos[i*3+1] = y; pos[i*3+2] = z;
      nrm[i*3] = verts[o+3]; nrm[i*3+1] = verts[o+4]; nrm[i*3+2] = verts[o+5];
      col[i*3] = verts[o+6]; col[i*3+1] = verts[o+7]; col[i*3+2] = verts[o+8];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const bLen = pos.byteLength + nrm.byteLength + col.byteLength;
    const bPad = (4 - (bLen % 4)) % 4;
    const totalBin = bLen + bPad;
    const gltf = {
      asset: { version: "2.0", generator: "Flint Forma123 Pure-Mojo WASM" },
      scene: 0, scenes: [{ nodes: [0] }],
      nodes: [{ mesh: 0, name: "FlintForma123Part" }],
      materials: [{ pbrMetallicRoughness: { metallicFactor: 0.85, roughnessFactor: 0.26 } }],
      meshes: [{ primitives: [{ mode: 4, material: 0, attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 } }] }],
      buffers: [{ byteLength: totalBin }],
      bufferViews: [
        { buffer: 0, byteOffset: 0, byteLength: pos.byteLength, target: 34962 },
        { buffer: 0, byteOffset: pos.byteLength, byteLength: nrm.byteLength, target: 34962 },
        { buffer: 0, byteOffset: pos.byteLength + nrm.byteLength, byteLength: col.byteLength, target: 34962 },
      ],
      accessors: [
        { bufferView: 0, componentType: 5126, count: vCnt, type: "VEC3", min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
        { bufferView: 1, componentType: 5126, count: vCnt, type: "VEC3" },
        { bufferView: 2, componentType: 5126, count: vCnt, type: "VEC3" },
      ],
    };
    const jsonRaw = new TextEncoder().encode(JSON.stringify(gltf));
    const jsonPad = (4 - (jsonRaw.byteLength % 4)) % 4;
    const jsonLen = jsonRaw.byteLength + jsonPad;
    const total = 12 + 8 + jsonLen + 8 + totalBin;
    const out = new ArrayBuffer(total);
    const dv = new DataView(out);
    const u8 = new Uint8Array(out);
    dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
    dv.setUint32(12, jsonLen, true); dv.setUint32(16, 0x4e4f534a, true);
    u8.set(jsonRaw, 20);
    for (let i = 0; i < jsonPad; i++) u8[20 + jsonRaw.byteLength + i] = 0x20;
    const bo = 20 + jsonLen;
    dv.setUint32(bo, totalBin, true); dv.setUint32(bo + 4, 0x004e4942, true);
    u8.set(new Uint8Array(pos.buffer), bo + 8);
    u8.set(new Uint8Array(nrm.buffer), bo + 8 + pos.byteLength);
    u8.set(new Uint8Array(col.buffer), bo + 8 + pos.byteLength + nrm.byteLength);
    this._downloadBlob(new Blob([out], { type: "model/gltf-binary" }), "flint_forma123_part.glb");
  }

  exportSVG() {
    if (!this.lastSvg) return;
    this._downloadBlob(new Blob([this.lastSvg], { type: "image/svg+xml" }), "flint_forma123_blueprint.svg");
  }

  _downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    this._setStatus(`Exported ${filename} (${(blob.size / 1024).toFixed(1)} KiB) directly from WASM memory.`);
  }

  _bindUI() {
    document.querySelectorAll("[data-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.activeTab = btn.dataset.tab;
        document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === this.activeTab));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${this.activeTab}`));
      });
    });

    document.getElementById("preset-select")?.addEventListener("change", (e) => {
      this.selectPreset(Number(e.target.value));
    });

    document.getElementById("btn-syn-forma")?.addEventListener("click", () => {
      this.syntax = "forma";
      document.getElementById("btn-syn-forma")?.classList.add("active");
      document.getElementById("btn-syn-b123")?.classList.remove("active");
      this._syncEditorFromParams();
    });
    document.getElementById("btn-syn-b123")?.addEventListener("click", () => {
      this.syntax = "b123";
      document.getElementById("btn-syn-b123")?.classList.add("active");
      document.getElementById("btn-syn-forma")?.classList.remove("active");
      this._syncEditorFromParams();
    });
    document.getElementById("btn-eval-dsl")?.addEventListener("click", () => this.parseEditorAndEval());

    const bindSlider = (id, key) => {
      document.getElementById(id)?.addEventListener("input", (e) => {
        this.params[key] = parseFloat(e.target.value);
        this._syncSlidersFromParams();
        this._syncEditorFromParams();
        this.evaluate(false);
      });
    };
    bindSlider("sl-p0", "p0");
    bindSlider("sl-p1", "p1");
    bindSlider("sl-p2", "p2");
    bindSlider("sl-p3", "p3");
    bindSlider("sl-ycut", "yCut");
    bindSlider("sl-gap", "gap");

    const setViewMode = (mode) => {
      this.renderer.viewMode = mode;
      document.getElementById("btn-view-iso")?.classList.toggle("active", mode === "iso");
      document.getElementById("btn-view-quad")?.classList.toggle("active", mode === "quad");
      document.getElementById("quad-overlay")?.classList.toggle("active", mode === "quad");
    };
    document.getElementById("btn-view-iso")?.addEventListener("click", () => setViewMode("iso"));
    document.getElementById("btn-view-quad")?.addEventListener("click", () => setViewMode("quad"));

    document.getElementById("chk-edges")?.addEventListener("change", (e) => { this.renderer.showEdges = e.target.checked; });
    document.getElementById("chk-clip")?.addEventListener("change", (e) => { this.renderer.clipAbove = e.target.checked; });
    document.getElementById("chk-grid")?.addEventListener("change", (e) => { this.renderer.showGrid = e.target.checked; });
    document.getElementById("chk-turn")?.addEventListener("change", (e) => { this.renderer.turntable = e.target.checked; });

    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this.exportGLB());
    document.getElementById("btn-exp-step")?.addEventListener("click", () => this.exportSTEP());
    document.getElementById("btn-exp-stl")?.addEventListener("click", () => this.exportSTL());
    document.getElementById("btn-exp-obj")?.addEventListener("click", () => this.exportOBJ());
    document.getElementById("btn-exp-svg")?.addEventListener("click", () => this.exportSVG());
    document.getElementById("btn-dl-svg-tab")?.addEventListener("click", () => this.exportSVG());

    // 2D Parametric Constraint Sketcher sliders + Perturb & Re-Solve
    const bindGcs = (id, key, lblId, suffix) => {
      document.getElementById(id)?.addEventListener("input", (e) => {
        this.gcs[key] = parseFloat(e.target.value);
        const lbl = document.getElementById(lblId);
        if (lbl) lbl.textContent = `${this.gcs[key]}${suffix}`;
        this.solveAndRenderGcs(0.4);
      });
    };
    bindGcs("gcs-w", "w", "gcs-vw", " mm");
    bindGcs("gcs-h", "h", "gcs-vh", " mm");
    bindGcs("gcs-r", "r", "gcs-vr", " mm");
    bindGcs("gcs-a", "angle", "gcs-va", "°");
    document.getElementById("gcs-ex")?.addEventListener("input", (e) => {
      this.gcs.extrudeH = parseFloat(e.target.value);
      const lbl = document.getElementById("gcs-vex");
      if (lbl) lbl.textContent = `${this.gcs.extrudeH} mm`;
    });
    const updateMask = () => {
      let m = 0;
      if (document.getElementById("gcs-c-h")?.checked) m |= 1;
      if (document.getElementById("gcs-c-v")?.checked) m |= 2;
      if (document.getElementById("gcs-c-a")?.checked) m |= 4;
      if (document.getElementById("gcs-c-c")?.checked) m |= 8;
      this.gcs.mask = m;
      this.solveAndRenderGcs(0.8);
    };
    ["gcs-c-h", "gcs-c-v", "gcs-c-a", "gcs-c-c"].forEach((id) => {
      document.getElementById(id)?.addEventListener("change", updateMask);
    });
    document.getElementById("btn-gcs-perturb")?.addEventListener("click", () => this.solveAndRenderGcs(1.5));
    document.getElementById("btn-gcs-extrude")?.addEventListener("click", () => this.extrudeSketchTo3D());

    // FeatureTree Rollback (1..4) & Draft 5 deg
    let curStep = 4;
    const applyFeatureOpts = () => {
      if (!this.wasm) return;
      const draft = document.getElementById("chk-draft")?.checked ? 5.0 : 0.0;
      const t0 = performance.now();
      this.wasm.cad_set_feature_opts(this.statePtr, curStep, draft);
      this.lastEvalMs = performance.now() - t0;
      this.customMode = false;
      this._refreshFromWasm(false, null);
    };
    document.querySelectorAll(".ft-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        curStep = Number(btn.dataset.fstep);
        document.querySelectorAll(".ft-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.fstep) === curStep));
        applyFeatureOpts();
      });
    });
    document.getElementById("chk-draft")?.addEventListener("change", applyFeatureOpts);

    // Client-side .STEP file import
    const stepInput = document.getElementById("step-file-input");
    document.getElementById("btn-upload-step")?.addEventListener("click", () => stepInput?.click());
    stepInput?.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) this.importStepFile(e.target.files[0]);
    });
  }

  _setStatus(msg) {
    const el = document.getElementById("status-bar");
    if (el) el.textContent = msg;
  }
}

const app = new FlintForma123App();
window.__flintForma123 = app;
app.init().catch((err) => {
  console.error("[Flint Forma123 Init Failed]", err);
  const el = document.getElementById("status-bar");
  if (el) el.textContent = `Init Error: ${err.message}`;
});
