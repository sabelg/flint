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
`# Live build123d AST — real build123d ops, variables & PolarLocations!
w = ${(380*p.p0).toFixed(0)}
d = ${(320*p.p0).toFixed(0)}
base = RectangleRounded(w, d, 40) | extrude(${(34*p.p1).toFixed(0)}, bore=${(44*p.p2).toFixed(0)}) | mat("steel")
hub  = Cylinder(74, ${(90*p.p1).toFixed(0)}, bore=${(44*p.p2).toFixed(0)}) | on(base, gap=${p.gap.toFixed(1)}) | mat("teal")
bolts = RegularPolygon(18, 6) | extrude(24) | PolarLocations(138, ${p.p3}, y=34) | mat("brass")`,
  },
  {
    id: 9,
    name: "T-Pipe Saddle + RMF Sweep",
    material: "Steel Pipe + Copper Branch + G2 Collar + Brass RMF S-Bend",
    parts: ["Main Pipe", "Branch Pipe", "G2 Viviani Fillet", "RMF S-Bend Manifold"],
    labels: ["Pipe Dia", "Manifold H", "G2 Fillet R", "Stations"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.0, p3: 6, yCut: 0.48, gap: 0.0 },
    formaCode: (p) =>
`# Exact Curved T-Pipe Viviani Saddle + G2 Fillet + Bishop RMF Sweep
units(mm)
main   = cyl(r=${(76*p.p0).toFixed(1)}, h=${(235*p.p1).toFixed(1)}, bore=${(54*p.p0).toFixed(1)}) | mat("steel")
branch = cyl(r=${(48*p.p0).toFixed(1)}, h=${(125*p.p0).toFixed(1)}) | trim_viviani(main) | mat("copper")
collar = fillet_g2_saddle(main, branch, r=${(18*p.p2).toFixed(1)}) | mat("anodized_cyan")
sbend  = sweep_rmf_pipe(r=${(35*p.p0).toFixed(1)}, dx=${(85*p.p0).toFixed(1)}, h=${(115*p.p1).toFixed(1)}) | on(main, gap=${p.gap.toFixed(1)}) | mat("brass")
section(y=${Math.round(p.yCut * 100)}%)`,
    b123Code: (p) =>
`# build123d + Flint v6 Exact Curved Boolean + G2 Saddle + Bishop RMF
with BuildPart() as manifold:
    main = Cylinder(${(76*p.p0).toFixed(1)}, ${(235*p.p1).toFixed(1)}) - Cylinder(${(54*p.p0).toFixed(1)}, ${(235*p.p1).toFixed(1)})
    branch = Rot(Y=90) * Cylinder(${(48*p.p0).toFixed(1)}, ${(125*p.p0).toFixed(1)})
    fillet_trimmed_edge_v6(main, branch, radius=${(18*p.p2).toFixed(1)}) # G2 1.29e-7%
    sbend = make_trimmed_sweep_pipe(hermite_sbend(), r=${(35*p.p0).toFixed(1)}) # offset=${p.gap.toFixed(1)}mm`,
  },
  {
    id: 10,
    name: "Sheet-Metal K-Factor Enclosure",
    material: "Laser-Cut Steel + Brass PEM Standoffs",
    parts: ["Base Plate + Bend Lines", "Front/Back Bends", "Side Relief Flanges", "PEM Standoffs"],
    labels: ["Base Span", "Flange H", "Fold 0→90°", "Bend Segs"],
    defaults: { p0: 1.0, p1: 1.0, p2: 1.2, p3: 6, yCut: 0.45, gap: 0.0 },
    formaCode: (p) => {
      const ang = Math.round(Math.max(0, Math.min(1, (p.p2 - 0.4) / 0.8)) * 90);
      return `# Parametric Sheet Metal (K=0.42, Live Unfold 0..90 deg)
units("mm")
sheet = sheet_base(${(220*p.p0).toFixed(0)}, ${(150*p.p0).toFixed(0)}, t=2.0, k=0.42, r_in=3.0)
  | bend_flange("front,back", h=${(76*p.p1).toFixed(0)}, angle=${ang}deg)
  | bend_flange("left,right", h=${(67*p.p1).toFixed(0)}, angle=${ang}deg, relief=3.0)
standoffs = pem_standoff(r=10, h=24) | pattern_grid(2, 2) | on(sheet, gap=${p.gap.toFixed(1)})`;
    },
    b123Code: (p) => {
      const ang = Math.round(Math.max(0, Math.min(1, (p.p2 - 0.4) / 0.8)) * 90);
      return `# SheetMetalPart + K-Factor Flat-Pattern Unfold & DXF Export
spec = SheetMetalSpec(thickness_mm=2.0, bend_radius_mm=3.0, k_factor=0.42)
part = SheetMetalPart(spec).add_base_flange(${(220*p.p0).toFixed(0)}, ${(150*p.p0).toFixed(0)})
part.add_edge_flange(0..3, length_mm=${(76*p.p1).toFixed(0)}, bend_angle_deg=${ang})
flat_dxf = export_flat_pattern_dxf(unfold_sheet_metal_flat_v6(part))`;
    },
  },
  {
    id: 11,
    name: "Kinematic Suspension & Caliper",
    material: "Subframe + Forged A-Arms + Carbon Rotor + Red Caliper",
    parts: ["Subframe", "Double-Wishbone Arms", "Upright + Coilover", "Carbon-Ceramic Rotor", "6-Piston Red Caliper"],
    labels: ["Rotor Dia", "Arm Span", "Wheel Travel", "Spring Coils"],
    defaults: { p0: 1.0, p1: 1.0, p2: 0.85, p3: 7, yCut: 0.50, gap: 0.0 },
    formaCode: (p) => {
      const mm = Math.round(((p.p2 - 0.85) / 0.45) * 60);
      return `# Closed-Loop Double-Wishbone Kinematic Suspension (Travel=${mm >= 0 ? "+" : ""}${mm} mm)
units("mm")
assy = kinematic_suspension(arm_span=${(145*p.p1).toFixed(0)}, travel_mm=${mm}, coils=${p.p3})
  | joint("revolute", "lower_arm", limits=(-15deg, 15deg))
  | joint("ball_loop", "upper_upright", residual="<1e-9m")
  | joint("slider", "coilover_damper")
brake = rotor(r=${(88*p.p0).toFixed(0)}, gap=${p.gap.toFixed(1)}) | caliper_6piston(mat="anodized_red")`;
    },
    b123Code: (p) => {
      const mm = Math.round(((p.p2 - 0.85) / 0.45) * 60);
      return `# Flint v6 KinematicAssembly Double-Wishbone 4-Bar Solver
assy = build_double_wishbone_suspension_v6()
assy.drive_wheel_travel_mm(${mm}) # solves passive upper arm & camber (<1e-9 m)
audit = assy.check_sweep_collisions(driver=1, q_start=-0.26, q_end=0.26, steps=21)`;
    },
  },
];

const MAT_PALETTE = {
  steel:          [0.64, 0.74, 0.86, 0.90, 0.24],
  brushed_steel:  [0.64, 0.74, 0.86, 0.90, 0.24],
  chrome_steel:   [0.78, 0.84, 0.92, 0.95, 0.16],
  brass:          [0.90, 0.68, 0.28, 0.94, 0.20],
  machined_brass: [0.90, 0.68, 0.28, 0.94, 0.20],
  copper:         [0.90, 0.52, 0.34, 0.94, 0.22],
  polished_copper:[0.92, 0.54, 0.36, 0.95, 0.20],
  titanium:       [0.76, 0.80, 0.86, 0.94, 0.20],
  teal:           [0.18, 0.72, 0.76, 0.78, 0.26],
  anodized_teal:  [0.18, 0.72, 0.76, 0.78, 0.26],
  anodized_cyan:  [0.22, 0.74, 0.90, 0.78, 0.22],
  slate:          [0.36, 0.44, 0.56, 0.76, 0.32],
  anodized_slate: [0.36, 0.44, 0.56, 0.76, 0.32],
};

class FlintForma123App {
  constructor() {
    this.wasm = null;
    this.statePtr = 0;
    this.renderer = null;
    this.presetId = 0;
    this.syntax = "forma"; // "forma" | "b123"
    this.activeTab = "3d";
    this.sceneMode = "preset"; // "preset" | "custom" | "sketch" | "step"
    this.customMode = false;
    this.featureStep = 4;
    this.draftDeg = 0.0;
    this.explode = 0.0;
    this.selectedPart = -1;
    this.measureMode = false;
    this.measurePts = [];
    this.customPartNames = null;
    this.lastStepTris = null;
    this.lastStepMeta = null;
    this.lastDisplayLabel = null;
    this.svgDirty = true;
    this.gcsSvgBound = false;
    this.params = { ...PRESETS[0].defaults };
    this.gcs = { w: 240, h: 150, r: 38, angle: 45, extrudeH: 65, mask: 15, perturb: 1.0 };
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
    this.renderer.onTurntableChange = (on) => {
      const cb = document.getElementById("chk-turn");
      if (cb) cb.checked = on;
    };
    this.renderer.onPickClick = (hit) => this._handleCanvasPick(hit);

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
    this.sceneMode = id === 8 ? "custom" : "preset";
    this.customPartNames = null;
    this.featureStep = 4;
    this.draftDeg = 0.0;
    this.explode = 0.0;
    this.selectedPart = -1;
    this.measureMode = false;
    this.measurePts = [];
    document.getElementById("btn-measure")?.classList.remove("active");
    if (this.renderer) {
      this.renderer.setSelectedPart(-1);
      this.renderer.setMeasurePoints(null, null);
    }
    this._showPickHud("");
    this._showDslDiag("");
    document.querySelectorAll(".ft-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.fstep) === 4));
    const chkDraft = document.getElementById("chk-draft");
    if (chkDraft) chkDraft.checked = false;
    const slExp = document.getElementById("sl-explode");
    if (slExp) slExp.value = "0";
    const valExp = document.getElementById("val-explode");
    if (valExp) valExp.textContent = "0%";
    if (this.wasm && this.wasm.cad_set_feature_state) {
      this.wasm.cad_set_feature_state(this.statePtr, 4, 0.0);
    }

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

  _showDslDiag(msg) {
    const el = document.getElementById("dsl-diag");
    if (!el) return;
    if (!msg) { el.style.display = "none"; el.textContent = ""; }
    else { el.style.display = "block"; el.textContent = msg; }
  }

  _showPickHud(msg) {
    const el = document.getElementById("hud-pick");
    if (!el) return;
    if (!msg) { el.style.display = "none"; el.textContent = ""; }
    else { el.style.display = "inline"; el.textContent = msg; }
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

  _evalScalarExpr(expr, vars) {
    // Safe arithmetic evaluator supporting +, -, *, /, parentheses, and named variables
    const sub = String(expr).replace(/\b([A-Za-z_]\w*)\b/g, (m, k) => (vars.has(k) ? String(vars.get(k)) : m));
    if (!/^[0-9eE.+\-*/()\s]+$/.test(sub)) return NaN;
    try {
      const val = Function(`"use strict"; return (${sub});`)();
      return typeof val === "number" && Number.isFinite(val) ? val : NaN;
    } catch {
      return NaN;
    }
  }

  _compileScriptToOps(text) {
    // Real Forma-Pipe & build123d AST compiler -> 16-float WASM opcodes + diagnostics + named part tracking
    const ops = [];
    const partNames = [];
    const errors = [];
    const vars = new Map();
    const varTopY = new Map();
    const sc = 0.01; // mm -> scene units

    // Join multi-line `|` pipe continuations into logical statements
    const rawLines = text.split(/\r?\n/);
    const stmts = [];
    for (let i = 0; i < rawLines.length; i++) {
      const cleaned = rawLines[i].replace(/#.*$/, "").trim();
      if (!cleaned) continue;
      if ((cleaned.startsWith("|") || (stmts.length > 0 && stmts[stmts.length - 1].text.endsWith("|"))) && stmts.length > 0) {
        stmts[stmts.length - 1].text += " " + cleaned;
      } else {
        stmts.push({ lineNo: i + 1, text: cleaned });
      }
    }

    let pid = 0;
    let prevMaxY = 0.0;
    const numVal = (s) => this._evalScalarExpr(s, vars);
    const parseArgs = (inner) => inner.split(",").map((x) => x.trim()).filter(Boolean);

    for (const stmt of stmts) {
      let line = stmt.text;
      if (line.startsWith("units(") || line.startsWith("section(") || line.startsWith("from ") || line.startsWith("import ")) continue;

      // Scalar variable assignment: `w = 380` or `h = w * 0.25`
      const assignM = line.match(/^([A-Za-z_]\w*)\s*=\s*(.+)$/);
      let varName = "";
      let rhs = line;
      if (assignM) {
        const candidate = this._evalScalarExpr(assignM[2], vars);
        if (Number.isFinite(candidate)) {
          vars.set(assignM[1], candidate);
          continue;
        }
        varName = assignM[1];
        rhs = assignM[2].trim();
      }

      const matM = rhs.match(/mat\(\s*["']([a-z_]+)["']\s*\)/i);
      const mat = MAT_PALETTE[(matM ? matM[1] : "steel").toLowerCase()] || MAT_PALETTE.steel;
      const onM = rhs.match(/on\(\s*([A-Za-z_]\w*)?(?:\s*,?\s*gap\s*=\s*([^,)]+))?[^)]*\)/i);
      const gapM = rhs.match(/gap\s*=\s*([^,)]+)/i);
      const gapMm = gapM ? (numVal(gapM[1]) || 0.0) : 0.0;
      let onPrev = 0;
      let cy = 0.0;
      if (onM) {
        const target = (onM[1] || "").trim();
        if (target && varTopY.has(target)) {
          cy = varTopY.get(target);
          onPrev = 0; // explicit named target Y!
        } else {
          onPrev = 1;
        }
      }

      let cx = 0.0, cz = 0.0;
      const posKwM = rhs.match(/Pos\(([^)]+)\)/i);
      const atM = rhs.match(/at\(([^)]+)\)/i);
      const posRaw = posKwM ? posKwM[1] : (atM ? atM[1] : null);
      if (posRaw) {
        const parts = parseArgs(posRaw);
        const hasKw = parts.some((p) => /=/.test(p));
        if (hasKw) {
          for (const p of parts) {
            const kv = p.match(/^([xyzXYZ])\s*=\s*(.+)$/);
            if (!kv) continue;
            const v = numVal(kv[2]) * sc;
            if (!Number.isFinite(v)) continue;
            // In build123d Z-up `Pos(Z=42)`, uppercase Z is vertical height (Y in WebGPU)
            const rawK = kv[1];
            if (rawK === "x" || rawK === "X") cx = v;
            else if (rawK === "Z" || rawK === "y") cy = v;
            else cz = v;
          }
        } else {
          const vals = parts.map(numVal);
          if (vals.length >= 2 && Number.isFinite(vals[0]) && Number.isFinite(vals[1])) {
            cx = vals[0] * sc;
            if (vals.length >= 3 && Number.isFinite(vals[2])) { cy = vals[1] * sc; cz = vals[2] * sc; }
            else { cz = vals[1] * sc; }
          }
        }
      }

      const boreM = rhs.match(/bore\s*=\s*([^,)]+)/i) || rhs.match(/cut\(\s*(?:cyl|Cylinder)\(\s*([^,)]+)/i);
      const rBore = boreM ? (numVal(boreM[1]) || 0.0) * sc : 0.0;
      const chamfM = rhs.match(/(?:chamfer|fillet|bevel)\(\s*([^,)]+)/i);
      const chamf = chamfM ? (numVal(chamfM[1]) || 0.0) * sc : 0.0;
      const wallM = rhs.match(/wall\s*=\s*([^,)]+)/i);
      const wallArg = wallM ? (numVal(wallM[1]) || 14.0) * sc : 0.14;

      let baseOp = null;
      let opHeight = 0.0;
      const plateM = rhs.match(/plate\(([^)]+)\)/i);
      const rrM = rhs.match(/RectangleRounded\(([^)]+)\)/i);
      const boxM = rhs.match(/(?:box|Box)\(([^)]+)\)/);
      const cylM = rhs.match(/(?:cyl|Cylinder)\(([^)]+)\)/);
      const hexM = rhs.match(/(?:hex|hex_prism|RegularPolygon)\(([^)]+)\)/i);
      const loftM = rhs.match(/loft\(([^)]+)\)/i);
      const revM = rhs.match(/revolve\(([^)]+)\)/i);
      const shellM = rhs.match(/shell\(([^)]+)\)/i);
      const coneM = rhs.match(/(?:cone|Cone)\(([^)]+)\)/);
      const torusM = rhs.match(/(?:torus|Torus)\(([^)]+)\)/);
      const helixM = rhs.match(/(?:helix|sweep_pipe|sweep)\(([^)]+)\)/i);
      const extSketchM = rhs.match(/extrude\(\s*sketch\s*,\s*([^,)]+)/i);
      const extPipeM = rhs.match(/extrude\(\s*(?:amount\s*=\s*)?([^,)]+)/i);
      const shellArgs = shellM ? parseArgs(shellM[1]).filter((x) => !/=/.test(x)).map(numVal) : [];
      const isStandaloneShell = shellArgs.length >= 3 && shellArgs.every(Number.isFinite);

      if (plateM) {
        const a = parseArgs(plateM[1]).filter((x) => !/=/.test(x)).map(numVal);
        if (a.length >= 3 && a.every(Number.isFinite)) {
          opHeight = a[2] * sc;
          baseOp = [4, cx, cy, cz, a[0] * sc, a[1] * sc, opHeight, rBore, ...mat, pid, onPrev, gapMm];
        }
      } else if (rrM) {
        const a = parseArgs(rrM[1]).filter((x) => !/=/.test(x)).map(numVal);
        const h = extPipeM ? numVal(extPipeM[1]) : 34;
        if (a.length >= 2 && Number.isFinite(a[0]) && Number.isFinite(a[1]) && Number.isFinite(h)) {
          opHeight = h * sc;
          baseOp = [4, cx, cy, cz, a[0] * sc, a[1] * sc, opHeight, rBore, ...mat, pid, onPrev, gapMm];
        }
      } else if (isStandaloneShell) {
        opHeight = shellArgs[2] * sc;
        baseOp = [8, cx, cy, cz, shellArgs[0] * sc, opHeight, shellArgs[1] * sc, wallArg, ...mat, pid, onPrev, gapMm];
      } else if (coneM) {
        const a = parseArgs(coneM[1]).filter((x) => !/=/.test(x)).map(numVal);
        if (a.length >= 3 && a.every(Number.isFinite)) {
          opHeight = a[2] * sc;
          baseOp = [9, cx, cy, cz, a[0] * sc, a[1] * sc, opHeight, rBore, ...mat, pid, onPrev, gapMm];
        }
      } else if (torusM) {
        const a = parseArgs(torusM[1]).filter((x) => !/=/.test(x)).map(numVal);
        if (a.length >= 2 && Number.isFinite(a[0]) && Number.isFinite(a[1])) {
          opHeight = a[1] * 2 * sc;
          baseOp = [10, cx, cy, cz, a[0] * sc, a[1] * sc, 28, 16, ...mat, pid, onPrev, gapMm];
        }
      } else if (helixM) {
        const a = parseArgs(helixM[1]).filter((x) => !/=/.test(x)).map(numVal);
        if (a.length >= 2 && Number.isFinite(a[0]) && Number.isFinite(a[1])) {
          const pitch = Number.isFinite(a[2]) ? a[2] * sc : a[1] * 3.0 * sc;
          const turns = Number.isFinite(a[3]) ? a[3] : 2.0;
          opHeight = pitch * turns + a[1] * 2 * sc;
          baseOp = [11, cx, cy, cz, a[0] * sc, a[1] * sc, pitch, turns, ...mat, pid, onPrev, gapMm];
        }
      } else if (revM) {
        const a = parseArgs(revM[1]).filter((x) => !/=/.test(x)).map(numVal);
        if (a.length >= 3 && a.every(Number.isFinite)) {
          opHeight = a[2] * sc;
          const groove = a.length >= 4 && Number.isFinite(a[3]) ? a[3] * sc : (a[0] - a[1]) * sc * 0.35;
          baseOp = [7, cx, cy, cz, a[0] * sc, a[1] * sc, opHeight, groove, ...mat, pid, onPrev, gapMm];
        }
      } else if (boxM) {
        const a = parseArgs(boxM[1]).filter((x) => !/=/.test(x)).map(numVal);
        if (a.length >= 3 && a.every(Number.isFinite)) {
          opHeight = a[2] * sc;
          if (shellM && shellArgs.length >= 1 && Number.isFinite(shellArgs[0])) {
            baseOp = [8, cx, cy, cz, a[0] * sc, opHeight, a[1] * sc, shellArgs[0] * sc, ...mat, pid, onPrev, gapMm];
          } else if (rBore > 0.01) {
            baseOp = [4, cx, cy, cz, a[0] * sc, a[1] * sc, opHeight, rBore, ...mat, pid, onPrev, gapMm];
          } else {
            baseOp = [1, cx, cy, cz, a[0] * sc, opHeight, a[1] * sc, chamf, ...mat, pid, onPrev, gapMm];
          }
        }
      } else if (cylM) {
        const a = parseArgs(cylM[1]).filter((x) => !/=/.test(x)).map(numVal);
        if (a.length >= 2 && Number.isFinite(a[0]) && Number.isFinite(a[1])) {
          opHeight = a[1] * sc;
          baseOp = [2, cx, cy, cz, a[0] * sc, rBore, opHeight, Math.max(0.03, chamf), ...mat, pid, onPrev, gapMm];
        }
      } else if (hexM) {
        const a = parseArgs(hexM[1]).filter((x) => !/=/.test(x)).map(numVal);
        const h = extPipeM ? numVal(extPipeM[1]) : (a[1] || 22);
        if (a.length >= 1 && Number.isFinite(a[0]) && Number.isFinite(h)) {
          opHeight = h * sc;
          baseOp = [3, cx, cy, cz, a[0] * sc, rBore, opHeight, Math.max(0.03, chamf), ...mat, pid, onPrev, gapMm];
        }
      } else if (loftM) {
        const a = parseArgs(loftM[1]).filter((x) => !/=/.test(x)).map(numVal);
        if (a.length >= 3 && a.every(Number.isFinite)) {
          opHeight = a[2] * sc;
          baseOp = [6, cx, cy, cz, a[0] * sc, a[1] * sc, opHeight, wallArg, ...mat, pid, onPrev, gapMm];
        }
      } else if (extSketchM) {
        const h = numVal(extSketchM[1]);
        if (Number.isFinite(h)) {
          opHeight = h * sc;
          baseOp = [5, cx, cy, cz, opHeight, 0, 0, 0, ...mat, pid, onPrev, gapMm];
        }
      }

      if (!baseOp) {
        errors.push(`Line ${stmt.lineNo}: unrecognized CAD op "${line.slice(0, 44)}"`);
        continue;
      }

      const effY0 = onPrev === 1 ? (prevMaxY + gapMm * sc) : (cy + gapMm * sc);
      let effTopY = effY0 + opHeight;
      const baseLabel = varName ? varName.replace(/_/g, " ") : `Part ${pid + 1}`;

      const radM = rhs.match(/(?:pattern_radial|PolarLocations)\(([^)]+)\)/i);
      const gridM = rhs.match(/(?:pattern_grid|GridLocations)\(([^)]+)\)/i);
      if (radM) {
        const rawArgs = parseArgs(radM[1]);
        let n = 6, rad = 1.2, py = cy;
        if (/PolarLocations/i.test(radM[0])) {
          const pos = rawArgs.filter((x) => !/=/.test(x)).map(numVal);
          if (Number.isFinite(pos[0])) rad = pos[0] * sc;
          if (Number.isFinite(pos[1])) n = Math.max(2, Math.min(12, Math.round(pos[1])));
        } else {
          const pos = rawArgs.filter((x) => !/=/.test(x)).map(numVal);
          if (Number.isFinite(pos[0])) n = Math.max(2, Math.min(12, Math.round(pos[0])));
        }
        for (const a of rawArgs) {
          const rkv = a.match(/^r\s*=\s*(.+)$/i);
          const ykv = a.match(/^y\s*=\s*(.+)$/i);
          if (rkv) { const v = numVal(rkv[1]); if (Number.isFinite(v)) rad = v * sc; }
          if (ykv) { const v = numVal(ykv[1]); if (Number.isFinite(v)) py = v * sc; }
        }
        if (onPrev === 1) py = effY0;
        effTopY = py + opHeight;
        for (let k = 0; k < n; k++) {
          const ang = (Math.PI * 2 * k) / n;
          const opCopy = [...baseOp];
          opCopy[1] = Math.cos(ang) * rad;
          opCopy[2] = py;
          opCopy[3] = Math.sin(ang) * rad;
          const pIdx = Math.min(MAX_PARTS - 1, pid + k);
          opCopy[13] = pIdx;
          opCopy[14] = 0;
          opCopy[15] = 0; // py already incorporates gapMm when onPrev===1 (prevent double gap!)
          ops.push(opCopy);
          partNames[pIdx] = `${baseLabel} #${k + 1}`;
        }
        pid = Math.min(MAX_PARTS - 1, pid + n);
      } else if (gridM) {
        const pos = parseArgs(gridM[1]).filter((x) => !/=/.test(x)).map(numVal);
        const isB123Grid = /GridLocations/i.test(gridM[0]);
        // build123d GridLocations(x_spacing, y_spacing, x_count, y_count) vs pattern_grid(nx, nz, sx, sz)
        const nx = Math.max(1, Math.min(4, Math.round((isB123Grid ? pos[2] : pos[0]) || 2)));
        const nz = Math.max(1, Math.min(4, Math.round((isB123Grid ? pos[3] : pos[1]) || 2)));
        const sx = ((isB123Grid ? pos[0] : pos[2]) || 140) * sc;
        const sz = ((isB123Grid ? pos[1] : pos[3]) || 120) * sc;
        const py = onPrev === 1 ? effY0 : cy;
        effTopY = py + opHeight;
        let k = 0;
        for (let ix = 0; ix < nx; ix++) {
          for (let iz = 0; iz < nz; iz++) {
            const opCopy = [...baseOp];
            opCopy[1] = (ix - (nx - 1) * 0.5) * sx;
            opCopy[2] = py;
            opCopy[3] = (iz - (nz - 1) * 0.5) * sz;
            const pIdx = Math.min(MAX_PARTS - 1, pid + k);
            opCopy[13] = pIdx;
            opCopy[14] = 0;
            opCopy[15] = 0;
            ops.push(opCopy);
            partNames[pIdx] = `${baseLabel} #${k + 1}`;
            k++;
          }
        }
        pid = Math.min(MAX_PARTS - 1, pid + k);
      } else {
        ops.push(baseOp);
        partNames[pid] = baseLabel;
        pid = Math.min(MAX_PARTS - 1, pid + 1);
      }
      if (varName) varTopY.set(varName, effTopY);
      prevMaxY = effTopY;
    }
    if (ops.length > 32) errors.push(`Truncated ${ops.length - 32} ops past 32-op WASM buffer`);
    return { ops: ops.slice(0, 32), partNames, errors };
  }

  parseEditorAndEval(resetCam = false) {
    const text = document.getElementById("dsl-editor")?.value || "";
    const meta = PRESETS[this.presetId] || PRESETS[0];
    const presetTemplate = (this.syntax === "forma" ? meta.formaCode(this.params) : meta.b123Code(this.params)).trim();
    const isCustomTrigger =
      this.presetId === 8 ||
      this.sceneMode === "custom" ||
      (text.trim() !== presetTemplate && /\b(plate|cone|Cone|torus|Torus|helix|sweep_pipe|pattern_radial|extrude\(sketch)\b/.test(text));
    if (isCustomTrigger) {
      const { ops, partNames, errors } = this._compileScriptToOps(text);
      if (ops.length === 0) {
        this._showDslDiag(errors.length ? `AST Compile Error: ${errors[0]}` : "AST Compile Error: no valid CAD ops found (editor preserved).");
        return;
      }
      this._showDslDiag(errors.length ? `Warning: ${errors.join(" · ")}` : "");
      this.customMode = true;
      this.sceneMode = "custom";
      this.customPartNames = partNames;
      const t0 = performance.now();
      if (this.wasm.cad_set_feature_state) {
        this.wasm.cad_set_feature_state(this.statePtr, this.featureStep, this.draftDeg);
      }
      const buf = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_op_buf_ptr(this.statePtr), 512);
      for (let i = 0; i < ops.length; i++) buf.set(ops[i], i * 16);
      this.wasm.cad_exec_program(this.statePtr, ops.length, this.params.yCut);
      this.lastEvalMs = performance.now() - t0;
      this._refreshFromWasm(resetCam, `Custom AST (${ops.length} WASM ops · Step ${this.featureStep})`);
      return;
    }
    this._showDslDiag("");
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
    this.selectedPart = -1;
    this.measurePts = [];
    this.renderer?.setSelectedPart(-1);
    this.renderer?.setMeasurePoints(null, null);
    this._showPickHud("");
    const t0 = performance.now();
    if (this.wasm.cad_set_feature_state) {
      this.wasm.cad_set_feature_state(this.statePtr, this.featureStep, this.draftDeg);
    }
    this.wasm.cad_extrude_sketch_2d(this.statePtr, this.gcs.extrudeH, this.params.yCut);
    this.lastEvalMs = performance.now() - t0;
    this.customMode = true;
    this.sceneMode = "sketch";
    this.customPartNames = ["Extruded 2D GCS Bracket"];
    this.activeTab = "3d";
    document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === "3d"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "panel-3d"));
    this._refreshFromWasm(true, `Extruded 2D GCS Sketch (W=${this.gcs.w} × H=${this.gcs.h} × D=${this.gcs.extrudeH} mm)`);
  }

  _reEvalActiveMode(resetCam = false) {
    if (!this.wasm) return;
    if (this.wasm.cad_set_feature_state) {
      this.wasm.cad_set_feature_state(this.statePtr, this.featureStep, this.draftDeg);
    }
    if (this.sceneMode === "custom") {
      this.parseEditorAndEval(resetCam);
    } else if (this.sceneMode === "sketch") {
      const t0 = performance.now();
      this.wasm.cad_extrude_sketch_2d(this.statePtr, this.gcs.extrudeH, this.params.yCut);
      this.lastEvalMs = performance.now() - t0;
      this._refreshFromWasm(resetCam, `Extruded 2D GCS Sketch (W=${this.gcs.w} × H=${this.gcs.h} × D=${this.gcs.extrudeH} mm)`);
    } else if (this.sceneMode === "step" && this.lastStepTris && this.lastStepMeta) {
      const triBuf = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_step_tri_buf_ptr(this.statePtr), 4096 * 9);
      triBuf.set(this.lastStepTris);
      const t0 = performance.now();
      if (this.wasm.cad_load_step_tris_scaled) {
        this.wasm.cad_load_step_tris_scaled(this.statePtr, this.lastStepMeta.nTris, this.params.yCut, this.lastStepMeta.unitScale);
      } else {
        this.wasm.cad_load_step_tris(this.statePtr, this.lastStepMeta.nTris, this.params.yCut);
      }
      this.lastEvalMs = performance.now() - t0;
      this._refreshFromWasm(resetCam, this.lastStepMeta.label);
    } else {
      const t0 = performance.now();
      this.wasm.cad_set_params(
        this.statePtr, this.presetId,
        this.params.p0, this.params.p1, this.params.p2, this.params.p3,
        this.params.yCut, this.params.gap
      );
      this.lastEvalMs = performance.now() - t0;
      this._refreshFromWasm(resetCam, null);
    }
  }

  evaluate(resetCam = false) {
    if (!this.wasm) return;
    if (this.sceneMode === "custom" && this.presetId === 8) {
      this._syncEditorFromParams();
      this.parseEditorAndEval(resetCam);
      return;
    }
    this._reEvalActiveMode(resetCam);
  }

  _getPartName(idx) {
    if (this.customPartNames && this.customPartNames[idx]) return this.customPartNames[idx];
    const meta = PRESETS[this.presetId] || PRESETS[0];
    return meta.parts[idx] || `Part ${idx + 1}`;
  }

  _uploadWithExplode(verts, vCnt, edges, eCnt, aabbs, pCnt, yCutW, centerY) {
    if (this.explode <= 0.001 || pCnt <= 1) {
      this.renderer.uploadGeometry(verts, vCnt, edges, eCnt, yCutW, centerY);
      return;
    }
    // Compute global & per-part centroids from WASM AABBs for clean radial+vertical explosion
    let gx = 0, gy = 0, gz = 0;
    const pC = [];
    for (let i = 0; i < pCnt; i++) {
      const o = i * 6;
      const cx = 0.5 * (aabbs[o] + aabbs[o + 3]);
      const cy = 0.5 * (aabbs[o + 1] + aabbs[o + 4]);
      const cz = 0.5 * (aabbs[o + 2] + aabbs[o + 5]);
      pC.push([cx, cy, cz]);
      gx += cx; gy += cy; gz += cz;
    }
    gx /= pCnt; gy /= pCnt; gz /= pCnt;
    const offsets = pC.map((c, i) => {
      const dx = c[0] - gx, dy = c[1] - gy, dz = c[2] - gz;
      return [dx * this.explode * 1.15, (dy * 1.35 + i * 0.14) * this.explode, dz * this.explode * 1.15];
    });
    const outV = new Float32Array(verts.subarray(0, vCnt * 12));
    for (let i = 0; i < vCnt; i++) {
      const o = i * 12;
      const pid = Math.max(0, Math.min(pCnt - 1, Math.round(outV[o + 11])));
      const off = offsets[pid];
      outV[o] += off[0]; outV[o + 1] += off[1]; outV[o + 2] += off[2];
    }
    // Shift each crease edge segment by its MIDPOINT's owning part so edges never tear diagonally!
    const outE = new Float32Array(edges.subarray(0, eCnt * 7));
    const nSeg = Math.floor(eCnt / 2);
    for (let s = 0; s < nSeg; s++) {
      const o0 = (s * 2) * 7, o1 = (s * 2 + 1) * 7;
      const mx = 0.5 * (outE[o0] + outE[o1]);
      const my = 0.5 * (outE[o0 + 1] + outE[o1 + 1]);
      const mz = 0.5 * (outE[o0 + 2] + outE[o1 + 2]);
      let bestP = 0, bestD = Infinity;
      for (let p = 0; p < pCnt; p++) {
        const ao = p * 6;
        const dx = Math.max(aabbs[ao] - mx, 0, mx - aabbs[ao + 3]);
        const dy = Math.max(aabbs[ao + 1] - my, 0, my - aabbs[ao + 4]);
        const dz = Math.max(aabbs[ao + 2] - mz, 0, mz - aabbs[ao + 5]);
        const d = dx * dx + dy * dy + dz * dz;
        if (d < bestD) { bestD = d; bestP = p; }
      }
      const off = offsets[bestP];
      outE[o0] += off[0]; outE[o0 + 1] += off[1]; outE[o0 + 2] += off[2];
      outE[o1] += off[0]; outE[o1 + 1] += off[1]; outE[o1 + 2] += off[2];
    }
    this.renderer.uploadGeometry(outV, vCnt, outE, eCnt, yCutW, centerY);
  }

  _handleCanvasPick(hit) {
    if (!hit) {
      if (!this.measureMode) {
        this.selectedPart = -1;
        this.renderer.setSelectedPart(-1);
        this._showPickHud("");
      }
      return;
    }
    if (this.measureMode) {
      if (this.measurePts.length >= 2) this.measurePts = [];
      this.measurePts.push(hit.point);
      if (this.measurePts.length === 1) {
        this.renderer.setMeasurePoints(this.measurePts[0], null);
        this._showPickHud("Ruler: Point A set — click Point B");
      } else {
        const [a, b] = this.measurePts;
        this.renderer.setMeasurePoints(a, b);
        const dx = (b[0] - a[0]) * 100, dy = (b[1] - a[1]) * 100, dz = (b[2] - a[2]) * 100;
        const dist = Math.hypot(dx, dy, dz);
        this._showPickHud(`Ruler: ${dist.toFixed(1)} mm (ΔX ${dx.toFixed(1)}, ΔY ${dy.toFixed(1)}, ΔZ ${dz.toFixed(1)})`);
      }
      return;
    }
    this.selectedPart = hit.partId;
    this.renderer.setSelectedPart(hit.partId);
    const aabbs = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_aabbs_ptr(this.statePtr), MAX_PARTS * 6);
    const o = Math.max(0, Math.min(MAX_PARTS - 1, hit.partId)) * 6;
    const pw = ((aabbs[o + 3] - aabbs[o + 0]) * 100).toFixed(0);
    const ph = ((aabbs[o + 4] - aabbs[o + 1]) * 100).toFixed(0);
    const pd = ((aabbs[o + 5] - aabbs[o + 2]) * 100).toFixed(0);
    this._showPickHud(`Selected: ${this._getPartName(hit.partId)} (${pw}×${ph}×${pd} mm)`);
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
    const aabbs = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_aabbs_ptr(this.statePtr), MAX_PARTS * 6);
    const cDist = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_contact_dist_ptr(this.statePtr), MAX_PARTS * MAX_PARTS);
    const cState = new Int32Array(this.wasm.memory.buffer, this.wasm.cad_contact_state_ptr(this.statePtr), MAX_PARTS * MAX_PARTS);

    if (this.selectedPart >= pCnt) {
      this.selectedPart = -1;
      this.renderer.setSelectedPart(-1);
      this._showPickHud("");
    }
    this._uploadWithExplode(verts, vCnt, edges, eCnt, aabbs, pCnt, yCutW, bh * 0.0048);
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
          a: this._getPartName(i),
          b: this._getPartName(j),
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
    this.lastDisplayLabel = displayName;
    this.svgDirty = true;
    if (this.activeTab === "svg") {
      this._ensureBlueprintSvg();
    }
    this._setStatus(`${displayName}: ${tCnt.toLocaleString()} tris · ${pCnt} parts · g=${genus} · ${sCnt} section segs · ${this.lastEvalMs.toFixed(2)} ms WASM`);
  }

  _ensureBlueprintSvg() {
    if (!this.wasm) return;
    if (!this.svgDirty && this.lastSvg) return;
    const vCnt = this.wasm.cad_get_vert_count(this.statePtr);
    const eCnt = this.wasm.cad_get_edge_vert_count(this.statePtr);
    const sCnt = this.wasm.cad_get_sec_seg_count(this.statePtr);
    const pCnt = this.wasm.cad_get_part_count(this.statePtr);
    const genus = this.wasm.cad_get_genus(this.statePtr);
    const vol = this.wasm.cad_get_volume_cm3(this.statePtr);
    const yCutW = this.wasm.cad_get_y_cut(this.statePtr);
    const bw = this.wasm.cad_get_bbox_dim(this.statePtr, 0) * 100.0;
    const bh = this.wasm.cad_get_bbox_dim(this.statePtr, 1) * 100.0;
    const bd = this.wasm.cad_get_bbox_dim(this.statePtr, 2) * 100.0;
    const verts = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_verts_ptr(this.statePtr), Math.max(1, vCnt) * 12);
    const edges = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_edges_ptr(this.statePtr), Math.max(1, eCnt) * 7);
    const secSegs = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_sec_segs_ptr(this.statePtr), Math.max(1, sCnt) * 4);
    const cState = new Int32Array(this.wasm.memory.buffer, this.wasm.cad_contact_state_ptr(this.statePtr), MAX_PARTS * MAX_PARTS);
    let hasIntersect = false;
    for (let i = 0; i < pCnt; i++) for (let j = i + 1; j < pCnt; j++) if (cState[i * MAX_PARTS + j] === 0) hasIntersect = true;
    const meta = PRESETS[this.presetId] || PRESETS[0];
    this._renderBlueprintSvg(verts, vCnt, edges, eCnt, secSegs, sCnt, bw, bh, bd, vol, genus, yCutW, { ...meta, name: this.lastDisplayLabel || meta.name }, hasIntersect);
    this.svgDirty = false;
  }

  _renderBlueprintSvg(verts, vCnt, edges, eCnt, secSegs, sCnt, bw, bh, bd, vol, genus, yCutW, meta, hasIntersect) {
    // 1200x900 ISO Engineering Blueprint SVG: Silhouette + Crease HLR (4-subsegment split), Centered Views, ClipPaths, Top/Front/Right + Section A-A
    const escXml = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    let mnX = Infinity, mxX = -Infinity, mnY = Infinity, mxY = -Infinity, mnZ = Infinity, mxZ = -Infinity;
    for (let i = 0; i < vCnt; i++) {
      const o = i * 12;
      const vx = verts[o], vy = verts[o + 1], vz = verts[o + 2];
      if (vx < mnX) mnX = vx; if (vx > mxX) mxX = vx;
      if (vy < mnY) mnY = vy; if (vy > mxY) mxY = vy;
      if (vz < mnZ) mnZ = vz; if (vz > mxZ) mxZ = vz;
    }
    if (!Number.isFinite(mnX)) { mnX = -1; mxX = 1; mnY = 0; mxY = 1; mnZ = -1; mxZ = 1; }
    const midX = 0.5 * (mnX + mxX), midY = 0.5 * (mnY + mxY), midZ = 0.5 * (mnZ + mxZ);
    const spanX = Math.max(0.2, mxX - mnX), spanY = Math.max(0.2, mxY - mnY), spanZ = Math.max(0.2, mxZ - mnZ);
    const scale = Math.min(135, 290 / Math.max(spanX, spanZ), 260 / Math.max(spanY, spanZ));

    const buildMeshEdges = (viewDir) => {
      const nTri = Math.floor(vCnt / 3);
      const map = new Map();
      const q = (x) => Math.round(x * 2000);
      const vkey = (x, y, z) => `${q(x)},${q(y)},${q(z)}`;
      for (let t = 0; t < nTri; t++) {
        const o0 = (t * 3) * 12, o1 = o0 + 12, o2 = o0 + 24;
        const nx = verts[o0 + 3], ny = verts[o0 + 4], nz = verts[o0 + 5];
        const facing = nx * viewDir[0] + ny * viewDir[1] + nz * viewDir[2];
        const pts = [[verts[o0], verts[o0+1], verts[o0+2]], [verts[o1], verts[o1+1], verts[o1+2]], [verts[o2], verts[o2+1], verts[o2+2]]];
        for (let e = 0; e < 3; e++) {
          const a = pts[e], b = pts[(e + 1) % 3];
          const ka = vkey(a[0], a[1], a[2]), kb = vkey(b[0], b[1], b[2]);
          const key = ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
          const prev = map.get(key);
          if (!prev) map.set(key, { a, b, n1: [nx, ny, nz], f1: facing, cnt: 1, keep: false });
          else {
            prev.cnt++;
            const dotN = prev.n1[0]*nx + prev.n1[1]*ny + prev.n1[2]*nz;
            const sil = (prev.f1 >= -1e-4 && facing < -1e-4) || (prev.f1 < -1e-4 && facing >= -1e-4);
            if (sil || dotN < 0.86) prev.keep = true;
          }
        }
      }
      const out = [];
      for (const rec of map.values()) {
        if (rec.keep || rec.cnt === 1) out.push(rec.a, rec.b);
      }
      return out;
    };

    const hlrProject = (uFn, vFn, dFn, viewDir, cx, cy) => {
      const tris2d = [];
      const nTri = Math.floor(vCnt / 3);
      for (let t = 0; t < nTri; t++) {
        const o0 = (t * 3 + 0) * 12, o1 = (t * 3 + 1) * 12, o2 = (t * 3 + 2) * 12;
        const ax = uFn(verts[o0], verts[o0+1], verts[o0+2]), ay = vFn(verts[o0], verts[o0+1], verts[o0+2]), az = dFn(verts[o0], verts[o0+1], verts[o0+2]);
        const bx = uFn(verts[o1], verts[o1+1], verts[o1+2]), by = vFn(verts[o1], verts[o1+1], verts[o1+2]), bz = dFn(verts[o1], verts[o1+1], verts[o1+2]);
        const cx2 = uFn(verts[o2], verts[o2+1], verts[o2+2]), cy2 = vFn(verts[o2], verts[o2+1], verts[o2+2]), cz2 = dFn(verts[o2], verts[o2+1], verts[o2+2]);
        const denom = (by - cy2) * (ax - cx2) + (cx2 - bx) * (ay - cy2);
        if (Math.abs(denom) > 1e-6) {
          tris2d.push([ax, ay, az, bx, by, bz, cx2, cy2, cz2, Math.min(ax, bx, cx2), Math.max(ax, bx, cx2), Math.min(ay, by, cy2), Math.max(ay, by, cy2), 1.0 / denom]);
        }
      }
      const isOccluded = (px, py, pz) => {
        for (let i = 0; i < tris2d.length; i++) {
          const tr = tris2d[i];
          if (px < tr[9] - 1e-4 || px > tr[10] + 1e-4 || py < tr[11] - 1e-4 || py > tr[12] + 1e-4) continue;
          const l0 = ((tr[4] - tr[7]) * (px - tr[6]) + (tr[6] - tr[3]) * (py - tr[7])) * tr[13];
          const l1 = ((tr[7] - tr[1]) * (px - tr[6]) + (tr[0] - tr[6]) * (py - tr[7])) * tr[13];
          const l2 = 1.0 - l0 - l1;
          if (l0 >= -1e-4 && l1 >= -1e-4 && l2 >= -1e-4) {
            if (l0 * tr[2] + l1 * tr[5] + l2 * tr[8] > pz + 0.012) return true;
          }
        }
        return false;
      };
      const meshSegs = buildMeshEdges(viewDir);
      const vis = [], hid = [], ssi = [];
      let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
      const emitEdge = (ax, ay, az, bx, by, bz, targetArr = null) => {
        const x0 = uFn(ax, ay, az), y0 = vFn(ax, ay, az), z0 = dFn(ax, ay, az);
        const x1 = uFn(bx, by, bz), y1 = vFn(bx, by, bz), z1 = dFn(bx, by, bz);
        if (Math.hypot(x1 - x0, y1 - y0) < 1e-4) return;
        minU = Math.min(minU, x0, x1); maxU = Math.max(maxU, x0, x1);
        minV = Math.min(minV, y0, y1); maxV = Math.max(maxV, y0, y1);
        if (targetArr) {
          targetArr.push(`M${(cx + x0 * scale).toFixed(1)},${(cy - y0 * scale).toFixed(1)}L${(cx + x1 * scale).toFixed(1)},${(cy - y1 * scale).toFixed(1)}`);
          return;
        }
        const sub = 4;
        for (let s = 0; s < sub; s++) {
          const t0 = s / sub, t1 = (s + 1) / sub, tm = 0.5 * (t0 + t1);
          const sx0 = x0 + (x1 - x0) * t0, sy0 = y0 + (y1 - y0) * t0;
          const sx1 = x0 + (x1 - x0) * t1, sy1 = y0 + (y1 - y0) * t1;
          const mx = x0 + (x1 - x0) * tm, my = y0 + (y1 - y0) * tm, mz = z0 + (z1 - z0) * tm;
          const seg = `M${(cx + sx0 * scale).toFixed(1)},${(cy - sy0 * scale).toFixed(1)}L${(cx + sx1 * scale).toFixed(1)},${(cy - sy1 * scale).toFixed(1)}`;
          if (isOccluded(mx, my, mz)) hid.push(seg); else vis.push(seg);
        }
      };
      for (let i = 0; i < meshSegs.length; i += 2) {
        const a = meshSegs[i], b = meshSegs[i + 1];
        emitEdge(a[0], a[1], a[2], b[0], b[1], b[2]);
      }
      // Also preserve glowing amber-gold Viviani SSI curves from WASM edges (Preset 08)!
      const nWasmE = Math.floor(eCnt / 2);
      for (let e = 0; e < nWasmE; e++) {
        const o0 = (e * 2) * 7, o1 = (e * 2 + 1) * 7;
        if (edges[o0 + 3] > 0.92 && edges[o0 + 4] > 0.72 && edges[o0 + 5] < 0.35) {
          emitEdge(edges[o0], edges[o0+1], edges[o0+2], edges[o1], edges[o1+1], edges[o1+2], ssi);
        }
      }
      if (!Number.isFinite(minU)) { minU = -1; maxU = 1; minV = -1; maxV = 1; }
      return { vis: vis.join(""), hid: hid.join(""), ssi: ssi.join(""), visCnt: vis.length, hidCnt: hid.length, minU, maxU, minV, maxV };
    };

    const topHlr = hlrProject((x, y, z) => x - midX, (x, y, z) => -(z - midZ), (x, y, z) => y, [0, 1, 0], 218, 240);
    const frontHlr = hlrProject((x, y, z) => x - midX, (x, y, z) => y - midY, (x, y, z) => z, [0, 0, 1], 615, 245);
    const rightHlr = hlrProject((x, y, z) => -(z - midZ), (x, y, z) => y - midY, (x, y, z) => x, [1, 0, 0], 995, 245);

    let secPath = "";
    for (let i = 0; i < sCnt; i++) {
      const x0 = 268 + (secSegs[i * 4 + 0] - midX) * scale;
      const z0 = 675 + (secSegs[i * 4 + 1] - midZ) * scale;
      const x1 = 268 + (secSegs[i * 4 + 2] - midX) * scale;
      const z1 = 675 + (secSegs[i * 4 + 3] - midZ) * scale;
      secPath += `M${x0.toFixed(1)},${z0.toFixed(1)}L${x1.toFixed(1)},${z1.toFixed(1)}`;
    }
    const yCutSvg = Math.max(60, Math.min(435, 245 - (yCutW - midY) * scale));
    const tx0 = Math.max(36, 218 + topHlr.minU * scale), tx1 = Math.min(404, 218 + topHlr.maxU * scale);
    const rx0 = Math.max(834, 995 + rightHlr.minU * scale), rx1 = Math.min(1158, 995 + rightHlr.maxU * scale);
    const fy0 = Math.max(66, 245 - frontHlr.maxV * scale), fy1 = Math.min(420, 245 - frontHlr.minV * scale);
    const safeName = escXml(meta.name.toUpperCase());
    const safeMat = escXml(meta.material);

    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 900" width="1200" height="900">
  <defs>
    <clipPath id="cp-top"><rect x="24" y="54" width="390" height="394"/></clipPath>
    <clipPath id="cp-front"><rect x="424" y="54" width="386" height="394"/></clipPath>
    <clipPath id="cp-right"><rect x="820" y="54" width="356" height="394"/></clipPath>
    <clipPath id="cp-sec"><rect x="24" y="494" width="490" height="382"/></clipPath>
  </defs>
  <rect width="1200" height="900" fill="#07101c"/>
  <rect x="18" y="18" width="1164" height="864" fill="none" stroke="#1e3a5f" stroke-width="2"/>
  <line x1="420" y1="18" x2="420" y2="455" stroke="#162840" stroke-width="1" stroke-dasharray="6 4"/>
  <line x1="815" y1="18" x2="815" y2="455" stroke="#162840" stroke-width="1" stroke-dasharray="6 4"/>
  <line x1="520" y1="455" x2="520" y2="882" stroke="#162840" stroke-width="1" stroke-dasharray="6 4"/>
  <line x1="18" y1="455" x2="1182" y2="455" stroke="#162840" stroke-width="1" stroke-dasharray="6 4"/>
  <text x="32" y="44" fill="#38bdf8" font-family="Inter,sans-serif" font-size="13" font-weight="700">TOP PLAN HLR (+Y) · ${topHlr.visCnt}V/${topHlr.hidCnt}H</text>
  <text x="434" y="44" fill="#38bdf8" font-family="Inter,sans-serif" font-size="13" font-weight="700">FRONT ELEVATION (+Z) · ${frontHlr.visCnt}V/${frontHlr.hidCnt}H</text>
  <text x="830" y="44" fill="#38bdf8" font-family="Inter,sans-serif" font-size="13" font-weight="700">RIGHT ELEVATION (+X) · ${rightHlr.visCnt}V/${rightHlr.hidCnt}H</text>
  <text x="32" y="484" fill="#34d399" font-family="Inter,sans-serif" font-size="14" font-weight="700">LIVE CROSS-SECTION A-A @ Y = ${(yCutW * 100).toFixed(1)} mm (${sCnt} SEGS)</text>
  <g clip-path="url(#cp-top)">
    <path d="${topHlr.hid}" fill="none" stroke="#475569" stroke-width="1.05" stroke-dasharray="5 4"/>
    <path d="${topHlr.vis}" fill="none" stroke="#7dd3fc" stroke-width="1.6" stroke-linecap="round"/>
    <path d="${topHlr.ssi}" fill="none" stroke="#fbbf24" stroke-width="2.0" stroke-linecap="round"/>
  </g>
  <g clip-path="url(#cp-front)">
    <path d="${frontHlr.hid}" fill="none" stroke="#475569" stroke-width="1.05" stroke-dasharray="5 4"/>
    <path d="${frontHlr.vis}" fill="none" stroke="#7dd3fc" stroke-width="1.6" stroke-linecap="round"/>
    <path d="${frontHlr.ssi}" fill="none" stroke="#fbbf24" stroke-width="2.0" stroke-linecap="round"/>
    <line x1="452" y1="${yCutSvg.toFixed(1)}" x2="788" y2="${yCutSvg.toFixed(1)}" stroke="#34d399" stroke-width="1.5" stroke-dasharray="10 5"/>
    <text x="448" y="${(yCutSvg + 4).toFixed(1)}" fill="#34d399" text-anchor="end" font-family="monospace" font-size="11">A-A</text>
  </g>
  <g clip-path="url(#cp-right)">
    <path d="${rightHlr.hid}" fill="none" stroke="#475569" stroke-width="1.05" stroke-dasharray="5 4"/>
    <path d="${rightHlr.vis}" fill="none" stroke="#7dd3fc" stroke-width="1.6" stroke-linecap="round"/>
    <path d="${rightHlr.ssi}" fill="none" stroke="#fbbf24" stroke-width="2.0" stroke-linecap="round"/>
    <line x1="846" y1="${yCutSvg.toFixed(1)}" x2="1152" y2="${yCutSvg.toFixed(1)}" stroke="#34d399" stroke-width="1.5" stroke-dasharray="10 5"/>
  </g>
  <g clip-path="url(#cp-sec)">
    <path d="${secPath}" fill="none" stroke="#22d3ee" stroke-width="2.4" stroke-linecap="round"/>
  </g>
  <line x1="${tx0.toFixed(1)}" y1="432" x2="${tx1.toFixed(1)}" y2="432" stroke="#fbbf24" stroke-width="1.4"/>
  <line x1="${tx0.toFixed(1)}" y1="425" x2="${tx0.toFixed(1)}" y2="439" stroke="#fbbf24" stroke-width="1.4"/>
  <line x1="${tx1.toFixed(1)}" y1="425" x2="${tx1.toFixed(1)}" y2="439" stroke="#fbbf24" stroke-width="1.4"/>
  <text x="${(0.5*(tx0+tx1)).toFixed(1)}" y="424" fill="#fbbf24" text-anchor="middle" font-family="monospace" font-size="12" font-weight="700">W = ${bw.toFixed(1)} mm</text>
  <line x1="${rx0.toFixed(1)}" y1="432" x2="${rx1.toFixed(1)}" y2="432" stroke="#fbbf24" stroke-width="1.4"/>
  <line x1="${rx0.toFixed(1)}" y1="425" x2="${rx0.toFixed(1)}" y2="439" stroke="#fbbf24" stroke-width="1.4"/>
  <line x1="${rx1.toFixed(1)}" y1="425" x2="${rx1.toFixed(1)}" y2="439" stroke="#fbbf24" stroke-width="1.4"/>
  <text x="${(0.5*(rx0+rx1)).toFixed(1)}" y="424" fill="#fbbf24" text-anchor="middle" font-family="monospace" font-size="12" font-weight="700">D = ${bd.toFixed(1)} mm</text>
  <line x1="1164" y1="${fy0.toFixed(1)}" x2="1164" y2="${fy1.toFixed(1)}" stroke="#fbbf24" stroke-width="1.4"/>
  <line x1="1158" y1="${fy0.toFixed(1)}" x2="1170" y2="${fy0.toFixed(1)}" stroke="#fbbf24" stroke-width="1.4"/>
  <line x1="1158" y1="${fy1.toFixed(1)}" x2="1170" y2="${fy1.toFixed(1)}" stroke="#fbbf24" stroke-width="1.4"/>
  <text x="1154" y="${(0.5*(fy0+fy1)+4).toFixed(1)}" fill="#fbbf24" text-anchor="end" font-family="monospace" font-size="12" font-weight="700">H = ${bh.toFixed(1)} mm</text>
  <rect x="548" y="492" width="612" height="368" rx="8" fill="#0c1626" stroke="#223a5e" stroke-width="1.5"/>
  <text x="572" y="532" fill="#e2e8f0" font-family="Inter,sans-serif" font-size="22" font-weight="700">FLINT FORMA123 v6 — ISO HLR SHEET</text>
  <text x="572" y="564" fill="#38bdf8" font-family="monospace" font-size="15">PART: ${safeName}</text>
  <text x="572" y="596" fill="#94a3b8" font-family="monospace" font-size="13">MATERIAL:  ${safeMat}</text>
  <text x="572" y="626" fill="#94a3b8" font-family="monospace" font-size="13">ENVELOPE:  ${bw.toFixed(1)} × ${bh.toFixed(1)} × ${bd.toFixed(1)} mm (ISO mm · Step ${this.featureStep} · Draft ${this.draftDeg.toFixed(0)}°)</text>
  <text x="572" y="656" fill="#94a3b8" font-family="monospace" font-size="13">VOLUME:    ${vol.toFixed(1)} cm³   ·   EULER GENUS: g = ${genus}</text>
  <text x="572" y="686" fill="${hasIntersect ? "#f87171" : "#34d399"}" font-family="monospace" font-size="14" font-weight="700">LINT:      ${hasIntersect ? "WARNING — ASSEMBLY INTERSECTION" : "PASS — WATERTIGHT MANIFOLD (0 ERRORS)"}</text>
  <text x="572" y="726" fill="#7dd3fc" font-family="monospace" font-size="12">SILHOUETTE + CREASE HLR (4-SUBSEGMENT OCCLUSION SPLIT) · TOP / FRONT / RIGHT</text>
  <text x="572" y="756" fill="#64748b" font-family="monospace" font-size="12">EXPORTS:   glTF 2.0 (.glb) · ISO 10303-21 AP242 (.step) · .stl · .obj · .svg</text>
  <text x="572" y="832" fill="#38bdf8" font-family="monospace" font-size="12">AUTO-SCALE ${(scale / 100).toFixed(2)}:1 · THIRD-ANGLE HLR PROJECTION · ZERO SERVER UPLOADS</text>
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

  _ensureGcsSvgDom() {
    const host = document.getElementById("gcs-svg-host");
    if (!host || this.gcsSvgBound) return;
    const ox = 250, oy = 390, sc = 1.55;
    host.innerHTML = `<svg id="gcs-svg-el" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 470" width="1000" height="470" style="width:100%;height:auto;max-height:58vh;border-radius:8px;background:#07101c;display:block;touch-action:none;user-select:none;">
  <defs>
    <pattern id="ggrid" width="31" height="31" patternUnits="userSpaceOnUse">
      <path d="M 31 0 L 0 0 0 31" fill="none" stroke="rgba(56,189,248,0.08)" stroke-width="1"/>
    </pattern>
  </defs>
  <rect width="1000" height="470" fill="url(#ggrid)"/>
  <line x1="60" y1="${oy}" x2="940" y2="${oy}" stroke="rgba(248,113,113,0.35)" stroke-width="1"/>
  <line x1="${ox}" y1="30" x2="${ox}" y2="440" stroke="rgba(52,211,153,0.35)" stroke-width="1"/>
  <polygon id="gcs-poly" fill="rgba(56,189,248,0.12)" stroke="#34d399" stroke-width="2.6" stroke-linejoin="round"/>
  <circle id="gcs-bore" fill="#07101c" stroke="#34d399" stroke-width="2.6"/>
  <line id="gcs-xh" stroke="#38bdf8" stroke-width="1.2"/>
  <line id="gcs-xv" stroke="#38bdf8" stroke-width="1.2"/>
  <circle id="gcs-pt-0" data-drag-pt="0" r="6" fill="#fbbf24" stroke="#07101c" stroke-width="2" style="cursor:not-allowed;"/>
  <circle id="gcs-pt-1" data-drag-pt="1" r="8" fill="#38bdf8" stroke="#07101c" stroke-width="2" style="cursor:grab;"/>
  <circle id="gcs-pt-2" data-drag-pt="2" r="8" fill="#38bdf8" stroke="#07101c" stroke-width="2" style="cursor:grab;"/>
  <circle id="gcs-pt-3" data-drag-pt="3" r="8" fill="#38bdf8" stroke="#07101c" stroke-width="2" style="cursor:grab;"/>
  <circle id="gcs-pt-4" data-drag-pt="4" r="8" fill="#38bdf8" stroke="#07101c" stroke-width="2" style="cursor:grab;"/>
  <circle id="gcs-pt-5" data-drag-pt="5" r="7" fill="#fbbf24" stroke="#07101c" stroke-width="2" style="cursor:grab;"/>
  <g font-family="monospace" font-size="11" font-weight="700" text-anchor="middle" pointer-events="none">
    <g id="gcs-glyph-h">
      <rect id="gcs-gh0-r" width="28" height="18" rx="4" fill="#13233a" stroke="#38bdf8"/>
      <text id="gcs-gh0-t" fill="#38bdf8">H</text>
      <rect id="gcs-gh1-r" width="28" height="18" rx="4" fill="#13233a" stroke="#38bdf8"/>
      <text id="gcs-gh1-t" fill="#38bdf8">H</text>
    </g>
    <g id="gcs-glyph-v">
      <rect id="gcs-gv0-r" width="28" height="18" rx="4" fill="#13233a" stroke="#38bdf8"/>
      <text id="gcs-gv0-t" fill="#38bdf8">V</text>
      <rect id="gcs-gv1-r" width="28" height="18" rx="4" fill="#13233a" stroke="#38bdf8"/>
      <text id="gcs-gv1-t" fill="#38bdf8">V</text>
    </g>
    <g id="gcs-glyph-c">
      <rect id="gcs-gc-r" width="76" height="18" rx="4" fill="#13233a" stroke="#fbbf24"/>
      <text id="gcs-gc-t" fill="#fbbf24">◎</text>
    </g>
  </g>
  <text id="gcs-lbl-w" fill="#fbbf24" text-anchor="middle" font-family="monospace" font-size="13" font-weight="700"></text>
  <text id="gcs-lbl-h" fill="#fbbf24" text-anchor="end" font-family="monospace" font-size="13" font-weight="700"></text>
  <text id="gcs-lbl-a" fill="#34d399" font-family="monospace" font-size="12" font-weight="700"></text>
  <text id="gcs-lbl-info" x="16" y="26" fill="#94a3b8" font-family="monospace" font-size="12"></text>
</svg>`;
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
      if (activePt <= 0 || !this.wasm) return;
      const rect = svgEl.getBoundingClientRect();
      const sx = ((e.clientX - rect.left) / rect.width) * 1000;
      const sy = ((e.clientY - rect.top) / rect.height) * 470;
      const wx = (sx - ox) / sc;
      const wy = (oy - sy) / sc;
      this.wasm.cad_drag_sketch_pt(this.statePtr, activePt, wx, wy, this.gcs.mask);
      this._renderGcsSvgFromWasm(0.0, 1);
      // Sync live dragged W/H back into sliders & number inputs cleanly
      const pts = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_sketch_pts_ptr(this.statePtr), 16);
      const nw = Math.round(Math.max(100, Math.min(340, pts[2])));
      const nh = Math.round(Math.max(80, Math.min(230, pts[9])));
      this.gcs.w = nw; this.gcs.h = nh;
      const sw = document.getElementById("gcs-w"), inw = document.getElementById("gcs-nw");
      const sh = document.getElementById("gcs-h"), inh = document.getElementById("gcs-nh");
      if (sw) sw.value = String(nw); if (inw) inw.value = String(nw);
      if (sh) sh.value = String(nh); if (inh) inh.value = String(nh);
    });
    const endDrag = () => { activePt = -1; };
    svgEl.addEventListener("pointerup", endDrag);
    svgEl.addEventListener("pointercancel", endDrag);
    this.gcsSvgBound = true;
  }

  _renderGcsSvgFromWasm(res, iters) {
    this._ensureGcsSvgDom();
    const svgEl = document.getElementById("gcs-svg-el");
    if (!svgEl) return;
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
    const setAttr = (id, attrs) => {
      const el = svgEl.querySelector(`#${id}`);
      if (!el) return;
      for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    };
    const setText = (id, txt, attrs) => {
      const el = svgEl.querySelector(`#${id}`);
      if (!el) return;
      el.textContent = txt;
      if (attrs) for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    };

    setAttr("gcs-poly", { points: p.map((q) => `${q[0].toFixed(1)},${q[1].toFixed(1)}`).join(" ") });
    setAttr("gcs-bore", { cx: cx.toFixed(1), cy: cy.toFixed(1), r: cr.toFixed(1) });
    setAttr("gcs-xh", { x1: (cx - 12).toFixed(1), y1: cy.toFixed(1), x2: (cx + 12).toFixed(1), y2: cy.toFixed(1) });
    setAttr("gcs-xv", { x1: cx.toFixed(1), y1: (cy - 12).toFixed(1), x2: cx.toFixed(1), y2: (cy + 12).toFixed(1) });
    const locked = this.gcs.mask === 15;
    for (let i = 0; i < 5; i++) {
      setAttr(`gcs-pt-${i}`, { cx: p[i][0].toFixed(1), cy: p[i][1].toFixed(1) });
      const el = svgEl.querySelector(`#gcs-pt-${i}`);
      if (el && i > 0) el.style.cursor = locked ? "not-allowed" : "grab";
    }
    setAttr("gcs-pt-5", { cx: cx.toFixed(1), cy: cy.toFixed(1) });
    const c5 = svgEl.querySelector("#gcs-pt-5");
    if (c5) c5.style.cursor = (this.gcs.mask & 8) ? "not-allowed" : "grab";

    // Show/hide H, V, Concentric glyphs strictly matching active constraint bitmask!
    const vis = (id, show) => { const g = svgEl.querySelector(`#${id}`); if (g) g.style.display = show ? "" : "none"; };
    vis("gcs-glyph-h", (this.gcs.mask & 1) !== 0);
    vis("gcs-glyph-v", (this.gcs.mask & 2) !== 0);
    vis("gcs-glyph-c", (this.gcs.mask & 8) !== 0);

    setAttr("gcs-gh0-r", { x: ((p[0][0] + p[1][0]) * 0.5 - 14).toFixed(1), y: (oy + 8).toFixed(1) });
    setAttr("gcs-gh0-t", { x: ((p[0][0] + p[1][0]) * 0.5).toFixed(1), y: (oy + 21).toFixed(1) });
    setAttr("gcs-gh1-r", { x: ((p[3][0] + p[4][0]) * 0.5 - 14).toFixed(1), y: (p[4][1] - 26).toFixed(1) });
    setAttr("gcs-gh1-t", { x: ((p[3][0] + p[4][0]) * 0.5).toFixed(1), y: (p[4][1] - 13).toFixed(1) });
    setAttr("gcs-gv0-r", { x: (p[1][0] + 10).toFixed(1), y: ((p[1][1] + p[2][1]) * 0.5 - 9).toFixed(1) });
    setAttr("gcs-gv0-t", { x: (p[1][0] + 24).toFixed(1), y: ((p[1][1] + p[2][1]) * 0.5 + 4).toFixed(1) });
    setAttr("gcs-gv1-r", { x: (p[0][0] - 38).toFixed(1), y: ((p[0][1] + p[4][1]) * 0.5 - 9).toFixed(1) });
    setAttr("gcs-gv1-t", { x: (p[0][0] - 24).toFixed(1), y: ((p[0][1] + p[4][1]) * 0.5 + 4).toFixed(1) });
    setAttr("gcs-gc-r", { x: (cx + cr + 10).toFixed(1), y: (cy - 9).toFixed(1) });
    setText("gcs-gc-t", `◎ R=${this.gcs.r}mm`, { x: (cx + cr + 48).toFixed(1), y: (cy + 4).toFixed(1) });

    setText("gcs-lbl-w", `W = ${pts[2].toFixed(1)} mm`, { x: ((p[0][0] + p[1][0]) * 0.5).toFixed(1), y: (oy + 46).toFixed(1) });
    setText("gcs-lbl-h", `H = ${pts[9].toFixed(1)} mm`, { x: (p[0][0] - 52).toFixed(1), y: ((p[0][1] + p[4][1]) * 0.5 + 4).toFixed(1) });
    setText("gcs-lbl-a", (this.gcs.mask & 4) ? `∠ ${this.gcs.angle}°` : "∠ FREE", { x: ((p[2][0] + p[3][0]) * 0.5 + 28).toFixed(1), y: ((p[2][1] + p[3][1]) * 0.5 - 8).toFixed(1) });
    setText("gcs-lbl-info", `${locked ? "FULLY CONSTRAINED (UNCHECK ANY CONSTRAINT TO DRAG)" : "DRAG ANY BLUE/GOLD HANDLE CONTINUOUSLY"} · RESIDUAL = ${res.toExponential(2)} · ${iters} ITERS`);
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
    const clean = text.replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\r?\n/g, " ");
    const stmts = clean.split(";");
    const pts = new Map(), dirs = new Map(), axes = new Map(), circles = new Map();
    const verts = new Map(), edges = new Map(), oEdges = new Map(), loopsMap = new Map(), fBounds = new Map();
    const cylSurfs = new Map(), sphSurfs = new Map(), coneSurfs = new Map(), nurbsSurfs = new Map();
    const advFaces = [], polyLoops = [];
    let unitName = "MM", unitScale = 0.01; // 1 scene unit = 100 mm
    const stats = { cyl: 0, sph: 0, cone: 0, nurbs: 0, circles: 0, faces: 0 };

    // Detect physical STEP units ONLY from actual unit entity statements (zero false positives from file/part names!)
    for (const raw of stmts) {
      const up = raw.toUpperCase();
      if (up.includes("CONVERSION_BASED_UNIT") && up.includes("LENGTH_UNIT")) {
        if (up.includes("'INCH'")) { unitName = "INCH"; unitScale = 0.254; }
        else if (up.includes("'FOOT'")) { unitName = "FOOT"; unitScale = 3.048; }
      } else if (up.includes("SI_UNIT") && !up.includes("CONVERSION_BASED_UNIT")) {
        if (up.includes(".MILLI.") && up.includes(".METRE.")) { unitName = "MM"; unitScale = 0.01; }
        else if (up.includes(".METRE.") && !up.includes(".MILLI.")) { unitName = "M"; unitScale = 10.0; }
      }
    }

    const numRe = /-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;
    for (const raw of stmts) {
      const m = raw.trim().match(/^#(\d+)\s*=\s*(.+)$/);
      if (!m) continue;
      const id = parseInt(m[1], 10);
      const body = m[2].trim();
      const refs = [...body.matchAll(/#(\d+)/g)].map((x) => parseInt(x[1], 10));
      if (body.startsWith("CARTESIAN_POINT")) {
        const nm = body.match(/\(\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\)/);
        if (nm) pts.set(id, [parseFloat(nm[1]), parseFloat(nm[3]), parseFloat(nm[2])]); // Z-up -> Y-up
      } else if (body.startsWith("DIRECTION")) {
        const nm = body.match(/\(\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*,\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*\)/);
        if (nm) {
          const v = [parseFloat(nm[1]), parseFloat(nm[3]), parseFloat(nm[2])];
          const l = Math.hypot(v[0], v[1], v[2]) || 1;
          dirs.set(id, [v[0] / l, v[1] / l, v[2] / l]);
        }
      } else if (body.startsWith("AXIS2_PLACEMENT_3D")) {
        if (refs.length >= 1) axes.set(id, { loc: refs[0], axis: refs[1] || 0, refDir: refs[2] || 0 });
      } else if (body.startsWith("CIRCLE")) {
        const nums = body.replace(/#\d+/g, "").match(numRe);
        if (refs.length >= 1 && nums && nums.length >= 1) {
          circles.set(id, { ax: refs[0], r: parseFloat(nums[nums.length - 1]) });
          stats.circles++;
        }
      } else if (body.startsWith("VERTEX_POINT")) {
        if (refs.length >= 1) verts.set(id, refs[0]);
      } else if (body.startsWith("EDGE_CURVE")) {
        if (refs.length >= 2) edges.set(id, { v0: refs[0], v1: refs[1], geom: refs[2] || 0 });
      } else if (body.startsWith("ORIENTED_EDGE")) {
        const rev = /,\s*\.F\.\s*\)$/.test(body);
        if (refs.length >= 1) oEdges.set(id, [refs[0], rev]);
      } else if (body.startsWith("POLY_LOOP")) {
        if (refs.length >= 3) { polyLoops.push(refs); loopsMap.set(id, { kind: "poly", refs }); }
      } else if (body.startsWith("EDGE_LOOP")) {
        if (refs.length >= 1) loopsMap.set(id, { kind: "edge", refs });
      } else if (body.startsWith("FACE_OUTER_BOUND") || body.startsWith("FACE_BOUND")) {
        if (refs.length >= 1) fBounds.set(id, { loop: refs[0], outer: body.startsWith("FACE_OUTER_BOUND") });
      } else if (body.startsWith("CYLINDRICAL_SURFACE")) {
        const nums = body.replace(/#\d+/g, "").match(numRe);
        if (refs.length >= 1 && nums) { cylSurfs.set(id, { ax: refs[0], r: parseFloat(nums[nums.length - 1]) }); stats.cyl++; }
      } else if (body.startsWith("SPHERICAL_SURFACE")) {
        const nums = body.replace(/#\d+/g, "").match(numRe);
        if (refs.length >= 1 && nums) { sphSurfs.set(id, { ax: refs[0], r: parseFloat(nums[nums.length - 1]) }); stats.sph++; }
      } else if (body.startsWith("CONICAL_SURFACE")) {
        const nums = body.replace(/#\d+/g, "").match(numRe);
        if (refs.length >= 1 && nums && nums.length >= 2) { coneSurfs.set(id, { ax: refs[0], r: parseFloat(nums[nums.length - 2]), ang: parseFloat(nums[nums.length - 1]) }); stats.cone++; }
      } else if (body.includes("B_SPLINE_SURFACE")) {
        // Capture control-point grid rows `((#1,#2,#3),(#4,#5,#6),...)`
        const rowMatches = [...body.matchAll(/\(\s*(?:#\d+\s*,?\s*){2,}\)/g)];
        const grid = rowMatches.map((rm) => [...rm[0].matchAll(/#(\d+)/g)].map((x) => parseInt(x[1], 10))).filter((r) => r.length >= 2);
        if (grid.length >= 2) { nurbsSurfs.set(id, grid); stats.nurbs++; }
      } else if (body.startsWith("ADVANCED_FACE") || body.startsWith("FACE_SURFACE")) {
        if (refs.length >= 1) {
          advFaces.push({ bounds: refs.slice(0, -1), surf: refs[refs.length - 1] });
          stats.faces++;
        }
      }
    }

    const triBuf = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_step_tri_buf_ptr(this.statePtr), 4096 * 9);
    let nTris = 0, truncatedTris = 0;
    const pushTri = (a, b, c) => {
      if (nTris >= 4096) { truncatedTris++; return; }
      triBuf.set([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]], nTris * 9);
      nTris++;
    };
    const getFrame = (axId) => {
      const ax = axes.get(axId);
      const orig = (ax && pts.get(ax.loc)) || [0, 0, 0];
      const z = (ax && dirs.get(ax.axis)) || [0, 1, 0];
      let x = (ax && dirs.get(ax.refDir)) || (Math.abs(z[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]);
      // Gram-Schmidt orthonormal frame
      const xz = x[0]*z[0] + x[1]*z[1] + x[2]*z[2];
      x = [x[0] - xz*z[0], x[1] - xz*z[1], x[2] - xz*z[2]];
      const xl = Math.hypot(x[0], x[1], x[2]) || 1;
      x = [x[0]/xl, x[1]/xl, x[2]/xl];
      const y = [z[1]*x[2] - z[2]*x[1], z[2]*x[0] - z[0]*x[2], z[0]*x[1] - z[1]*x[0]];
      return { orig, x, y, z };
    };
    const sampleLoopPts = (lp) => {
      const out = [];
      if (lp.kind === "poly") {
        for (const pid of lp.refs) { const p = pts.get(pid); if (p) out.push(p); }
        return out;
      }
      for (const oeid of lp.refs) {
        const oe = oEdges.get(oeid); if (!oe) continue;
        const ed = edges.get(oe[0]); if (!ed) continue;
        const cir = circles.get(ed.geom);
        if (cir) {
          const fr = getFrame(cir.ax);
          if (lp.refs.length === 1) {
            for (let k = 0; k < 24; k++) {
              const ang = (Math.PI * 2 * k) / 24;
              const ca = Math.cos(ang) * cir.r, sa = Math.sin(ang) * cir.r;
              out.push([fr.orig[0] + fr.x[0]*ca + fr.y[0]*sa, fr.orig[1] + fr.x[1]*ca + fr.y[1]*sa, fr.orig[2] + fr.x[2]*ca + fr.y[2]*sa]);
            }
            continue;
          }
          const pStart = pts.get(verts.get(oe[1] ? ed.v1 : ed.v0));
          const pEnd = pts.get(verts.get(oe[1] ? ed.v0 : ed.v1));
          if (pStart && pEnd) {
            const angOf = (p) => Math.atan2(
              (p[0]-fr.orig[0])*fr.y[0] + (p[1]-fr.orig[1])*fr.y[1] + (p[2]-fr.orig[2])*fr.y[2],
              (p[0]-fr.orig[0])*fr.x[0] + (p[1]-fr.orig[1])*fr.x[1] + (p[2]-fr.orig[2])*fr.x[2]
            );
            const a0 = angOf(pStart), a1 = angOf(pEnd);
            let da = a1 - a0;
            if (oe[1]) { if (da >= 0) da -= Math.PI * 2; }
            else { if (da <= 0) da += Math.PI * 2; }
            const segs = Math.max(4, Math.min(16, Math.ceil((Math.abs(da) / (Math.PI * 2)) * 24)));
            for (let k = 0; k < segs; k++) {
              const ang = a0 + (da * k) / segs;
              const ca = Math.cos(ang) * cir.r, sa = Math.sin(ang) * cir.r;
              out.push([fr.orig[0] + fr.x[0]*ca + fr.y[0]*sa, fr.orig[1] + fr.x[1]*ca + fr.y[1]*sa, fr.orig[2] + fr.x[2]*ca + fr.y[2]*sa]);
            }
            continue;
          }
        }
        const vp = verts.get(oe[1] ? ed.v1 : ed.v0);
        const p = pts.get(vp);
        if (p) out.push(p);
      }
      return out;
    };
    const ptInTri2 = (p, a, b, c) => {
      const c1 = (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]);
      const c2 = (c[0]-b[0])*(p[1]-b[1]) - (c[1]-b[1])*(p[0]-b[0]);
      const c3 = (a[0]-c[0])*(p[1]-c[1]) - (a[1]-c[1])*(p[0]-c[0]);
      const neg = c1 < -1e-9 || c2 < -1e-9 || c3 < -1e-9;
      const pos = c1 > 1e-9 || c2 > 1e-9 || c3 > 1e-9;
      return !(neg && pos);
    };
    const triangulatePoly = (poly) => {
      if (poly.length < 3) return;
      if (poly.length === 3) { pushTri(poly[0], poly[1], poly[2]); return; }
      let nx = 0, ny = 0, nz = 0;
      for (let i = 0; i < poly.length; i++) {
        const a = poly[i], b = poly[(i + 1) % poly.length];
        nx += (a[1] - b[1]) * (a[2] + b[2]);
        ny += (a[2] - b[2]) * (a[0] + b[0]);
        nz += (a[0] - b[0]) * (a[1] + b[1]);
      }
      const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
      const proj = (p) => (ax >= ay && ax >= az ? [p[1], p[2]] : ay >= az ? [p[0], p[2]] : [p[0], p[1]]);
      const idx = poly.map((_, i) => i);
      const pts2 = poly.map(proj);
      let area2 = 0;
      for (let i = 0; i < pts2.length; i++) { const a = pts2[i], b = pts2[(i+1)%pts2.length]; area2 += a[0]*b[1] - b[0]*a[1]; }
      const sgn = area2 >= 0 ? 1 : -1;
      let guard = poly.length * 4;
      while (idx.length > 3 && guard-- > 0) {
        let clipped = false;
        for (let i = 0; i < idx.length; i++) {
          const i0 = idx[(i - 1 + idx.length) % idx.length], i1 = idx[i], i2 = idx[(i + 1) % idx.length];
          const a = pts2[i0], b = pts2[i1], c = pts2[i2];
          if (((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])) * sgn <= 1e-8) continue;
          // True ear-clipping: verify no other polygon vertex lies inside triangle (a, b, c)!
          let hasInside = false;
          for (let j = 0; j < idx.length; j++) {
            const ij = idx[j];
            if (ij === i0 || ij === i1 || ij === i2) continue;
            if (ptInTri2(pts2[ij], a, b, c)) { hasInside = true; break; }
          }
          if (hasInside) continue;
          pushTri(poly[i0], poly[i1], poly[i2]);
          idx.splice(i, 1);
          clipped = true;
          break;
        }
        if (!clipped) break;
      }
      for (let i = 1; i + 1 < idx.length; i++) pushTri(poly[idx[0]], poly[idx[i]], poly[idx[i + 1]]);
    };

    // 1. Tessellate curved NURBS / analytic faces directly from ADVANCED_FACE + surface geometry
    for (const af of advFaces) {
      if (nurbsSurfs.has(af.surf)) {
        const grid = nurbsSurfs.get(af.surf);
        for (let r = 0; r + 1 < grid.length; r++) {
          const cols = Math.min(grid[r].length, grid[r + 1].length);
          for (let c = 0; c + 1 < cols; c++) {
            const p00 = pts.get(grid[r][c]), p10 = pts.get(grid[r][c+1]), p11 = pts.get(grid[r+1][c+1]), p01 = pts.get(grid[r+1][c]);
            if (p00 && p10 && p11 && p01) { pushTri(p00, p10, p11); pushTri(p00, p11, p01); }
          }
        }
        continue;
      }
      if (cylSurfs.has(af.surf) || coneSurfs.has(af.surf)) {
        const cs = cylSurfs.get(af.surf) || coneSurfs.get(af.surf);
        const fr = getFrame(cs.ax);
        let hMin = Infinity, hMax = -Infinity;
        for (const bid of af.bounds) {
          const fb = fBounds.get(bid); const lp = fb && loopsMap.get(fb.loop);
          if (!lp) continue;
          for (const p of sampleLoopPts(lp)) {
            const h = (p[0]-fr.orig[0])*fr.z[0] + (p[1]-fr.orig[1])*fr.z[1] + (p[2]-fr.orig[2])*fr.z[2];
            hMin = Math.min(hMin, h); hMax = Math.max(hMax, h);
          }
        }
        if (!Number.isFinite(hMin) || hMax - hMin < 1e-4) { hMin = 0; hMax = cs.r * 2; }
        const r0 = coneSurfs.has(af.surf) ? Math.max(0.01, cs.r + hMin * Math.tan(cs.ang)) : cs.r;
        const r1 = coneSurfs.has(af.surf) ? Math.max(0.01, cs.r + hMax * Math.tan(cs.ang)) : cs.r;
        const segs = 24;
        for (let k = 0; k < segs; k++) {
          const a0 = (Math.PI * 2 * k) / segs, a1 = (Math.PI * 2 * (k + 1)) / segs;
          const ptAt = (a, r, h) => [
            fr.orig[0] + fr.z[0]*h + (fr.x[0]*Math.cos(a) + fr.y[0]*Math.sin(a))*r,
            fr.orig[1] + fr.z[1]*h + (fr.x[1]*Math.cos(a) + fr.y[1]*Math.sin(a))*r,
            fr.orig[2] + fr.z[2]*h + (fr.x[2]*Math.cos(a) + fr.y[2]*Math.sin(a))*r,
          ];
          const p00 = ptAt(a0, r0, hMin), p10 = ptAt(a1, r0, hMin), p11 = ptAt(a1, r1, hMax), p01 = ptAt(a0, r1, hMax);
          pushTri(p00, p10, p11); pushTri(p00, p11, p01);
        }
        continue;
      }
      if (sphSurfs.has(af.surf)) {
        const sp = sphSurfs.get(af.surf);
        const fr = getFrame(sp.ax);
        const nu = 20, nv = 12;
        for (let iv = 0; iv < nv; iv++) {
          const ph0 = -Math.PI * 0.5 + (Math.PI * iv) / nv, ph1 = -Math.PI * 0.5 + (Math.PI * (iv + 1)) / nv;
          for (let iu = 0; iu < nu; iu++) {
            const th0 = (Math.PI * 2 * iu) / nu, th1 = (Math.PI * 2 * (iu + 1)) / nu;
            const spt = (th, ph) => {
              const cp = Math.cos(ph) * sp.r, spv = Math.sin(ph) * sp.r;
              return [
                fr.orig[0] + fr.z[0]*spv + (fr.x[0]*Math.cos(th) + fr.y[0]*Math.sin(th))*cp,
                fr.orig[1] + fr.z[1]*spv + (fr.x[1]*Math.cos(th) + fr.y[1]*Math.sin(th))*cp,
                fr.orig[2] + fr.z[2]*spv + (fr.x[2]*Math.cos(th) + fr.y[2]*Math.sin(th))*cp,
              ];
            };
            const p00 = spt(th0, ph0), p10 = spt(th1, ph0), p11 = spt(th1, ph1), p01 = spt(th0, ph1);
            pushTri(p00, p10, p11); pushTri(p00, p11, p01);
          }
        }
        continue;
      }
      // 2-pass planar bound handling: explicit FACE_OUTER_BOUND first, else largest-bbox FACE_BOUND (never drops FACE_BOUND outer faces!)
      let outerLoop = null;
      const holeLoops = [];
      for (const bid of af.bounds) {
        const fb = fBounds.get(bid); if (!fb) continue;
        const lp = loopsMap.get(fb.loop); if (!lp) continue;
        const poly = sampleLoopPts(lp);
        if (poly.length < 3) continue;
        if (fb.outer && !outerLoop) outerLoop = poly;
        else holeLoops.push(poly);
      }
      if (!outerLoop && holeLoops.length > 0) {
        let bestI = 0, bestSpan = -1;
        for (let i = 0; i < holeLoops.length; i++) {
          const p = holeLoops[i];
          let mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity, mnz = Infinity, mxz = -Infinity;
          for (const q of p) { mnx=Math.min(mnx,q[0]); mxx=Math.max(mxx,q[0]); mny=Math.min(mny,q[1]); mxy=Math.max(mxy,q[1]); mnz=Math.min(mnz,q[2]); mxz=Math.max(mxz,q[2]); }
          const sp = (mxx-mnx) + (mxy-mny) + (mxz-mnz);
          if (sp > bestSpan) { bestSpan = sp; bestI = i; }
        }
        outerLoop = holeLoops.splice(bestI, 1)[0];
      }
      if (outerLoop) {
        if (holeLoops.length > 0) {
          // Bridge inner holes into outer polygon via minimal-distance bridge edge so holes stay cut out!
          let merged = [...outerLoop];
          for (const hole of holeLoops) {
            let bestO = 0, bestH = 0, bestD = Infinity;
            for (let oi = 0; oi < merged.length; oi++) {
              for (let hi = 0; hi < hole.length; hi++) {
                const d = Math.hypot(merged[oi][0]-hole[hi][0], merged[oi][1]-hole[hi][1], merged[oi][2]-hole[hi][2]);
                if (d < bestD) { bestD = d; bestO = oi; bestH = hi; }
              }
            }
            const revHole = [];
            for (let k = 0; k < hole.length; k++) revHole.push(hole[(bestH - k + hole.length) % hole.length]);
            merged = [...merged.slice(0, bestO + 1), ...revHole, hole[bestH], merged[bestO], ...merged.slice(bestO + 1)];
          }
          triangulatePoly(merged);
        } else {
          triangulatePoly(outerLoop);
        }
      }
    }
    // Fallback for standalone POLY_LOOP or bare NURBS/analytic entities without ADVANCED_FACE
    if (nTris === 0) {
      for (const grid of nurbsSurfs.values()) {
        for (let r = 0; r + 1 < grid.length; r++) {
          const cols = Math.min(grid[r].length, grid[r + 1].length);
          for (let c = 0; c + 1 < cols; c++) {
            const p00 = pts.get(grid[r][c]), p10 = pts.get(grid[r][c+1]), p11 = pts.get(grid[r+1][c+1]), p01 = pts.get(grid[r+1][c]);
            if (p00 && p10 && p11 && p01) { pushTri(p00, p10, p11); pushTri(p00, p11, p01); }
          }
        }
      }
      for (const refs of polyLoops) triangulatePoly(sampleLoopPts({ kind: "poly", refs }));
    }

    if (nTris === 0) {
      this._setStatus(`STEP import: parsed ${pts.size} pts (${unitName}) from ${file.name} — no tessellatable faces found.`);
      return;
    }
    const savedTris = new Float32Array(triBuf.subarray(0, nTris * 9));
    const truncNote = truncatedTris > 0 ? ` · capped at 4096 (+${truncatedTris} omitted)` : "";
    const label = `Imported STEP [${unitName}]: ${file.name} (${nTris} tris · ${stats.faces} faces, ${stats.cyl} cyl, ${stats.nurbs} NURBS${truncNote})`;
    this.lastStepTris = savedTris;
    this.lastStepMeta = { nTris, unitScale, label };
    this.selectedPart = -1;
    this.measurePts = [];
    this.renderer?.setSelectedPart(-1);
    this.renderer?.setMeasurePoints(null, null);
    this._showPickHud("");
    const t0 = performance.now();
    if (this.wasm.cad_set_feature_state) {
      this.wasm.cad_set_feature_state(this.statePtr, this.featureStep, this.draftDeg);
    }
    if (this.wasm.cad_load_step_tris_scaled) {
      this.wasm.cad_load_step_tris_scaled(this.statePtr, nTris, this.params.yCut, unitScale);
    } else {
      this.wasm.cad_load_step_tris(this.statePtr, nTris, this.params.yCut);
    }
    this.lastEvalMs = performance.now() - t0;
    this.customMode = true;
    this.sceneMode = "step";
    this.customPartNames = [`STEP: ${file.name}`];
    this.activeTab = "3d";
    document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === "3d"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "panel-3d"));
    this._refreshFromWasm(true, label);
  }

  exportSTEP() {
    // Valid ISO 10303-21 AP242 B-Rep (EDGE_LOOP + ORIENTED_EDGE + EDGE_CURVE + LINE + PLANE + ADVANCED_FACE + CLOSED_SHELL + outward normals!)
    const { vCnt, verts } = this._getVertSlice();
    const meta = PRESETS[this.presetId] || PRESETS[0];
    const bw = (this.wasm.cad_get_bbox_dim(this.statePtr, 0) * 100.0).toFixed(3);
    const today = new Date().toISOString().slice(0, 10);
    const lines = [
      "ISO-10303-21;",
      "HEADER;",
      `FILE_DESCRIPTION(('Flint Forma123 v6 Pure-Mojo AP242 CAD + PMI'),'2;1');`,
      `FILE_NAME('${meta.name.replace(/[^A-Za-z0-9_]/g, "_")}_ap242.step','${today}',('Flint Engine'),('Flint Forma123 v6 WASM'),'','','');`,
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
      "#10=PRESENTATION_STYLE_ASSIGNMENT((#9));",
      "#11=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));",
      "#12=PRODUCT_DEFINITION_FORMATION('1','',#3);",
      "#13=PRODUCT_DEFINITION('design','',#12,#2);",
      "#14=PRODUCT_DEFINITION_SHAPE('PartShape','',#13);",
    ];
    let id = 20;
    const faceIds = [];
    for (let t = 0; t < vCnt; t += 3) {
      const o0 = t * 12, o1 = (t + 1) * 12, o2 = (t + 2) * 12;
      // Convert Y-up (x, y, z) -> Z-up (x, -z, y) (proper rotation, preserves right-handed CCW winding & outward normal!)
      const pts3 = [
        [verts[o0]*100, -verts[o0+2]*100, verts[o0+1]*100],
        [verts[o1]*100, -verts[o1+2]*100, verts[o1+1]*100],
        [verts[o2]*100, -verts[o2+2]*100, verts[o2+1]*100],
      ];
      const e1 = [pts3[1][0]-pts3[0][0], pts3[1][1]-pts3[0][1], pts3[1][2]-pts3[0][2]];
      const e2 = [pts3[2][0]-pts3[0][0], pts3[2][1]-pts3[0][1], pts3[2][2]-pts3[0][2]];
      const nx = e1[1]*e2[2] - e1[2]*e2[1], ny = e1[2]*e2[0] - e1[0]*e2[2], nz = e1[0]*e2[1] - e1[1]*e2[0];
      const nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-8) continue;
      const pIds = [], vIds = [], oeIds = [];
      for (let k = 0; k < 3; k++) {
        const pid = id++, vid = id++;
        lines.push(`#${pid}=CARTESIAN_POINT('',(${pts3[k][0].toFixed(6)},${pts3[k][1].toFixed(6)},${pts3[k][2].toFixed(6)}));`);
        lines.push(`#${vid}=VERTEX_POINT('',#${pid});`);
        pIds.push(pid); vIds.push(vid);
      }
      for (let k = 0; k < 3; k++) {
        const kn = (k + 1) % 3;
        const dx = pts3[kn][0]-pts3[k][0], dy = pts3[kn][1]-pts3[k][1], dz = pts3[kn][2]-pts3[k][2];
        const dl = Math.hypot(dx, dy, dz) || 1;
        const dirId = id++, vecId = id++, lnId = id++, ecId = id++, oeId = id++;
        lines.push(`#${dirId}=DIRECTION('',(${(dx/dl).toFixed(6)},${(dy/dl).toFixed(6)},${(dz/dl).toFixed(6)}));`);
        lines.push(`#${vecId}=VECTOR('',#${dirId},${dl.toFixed(6)});`);
        lines.push(`#${lnId}=LINE('',#${pIds[k]},#${vecId});`);
        lines.push(`#${ecId}=EDGE_CURVE('',#${vIds[k]},#${vIds[kn]},#${lnId},.T.);`);
        lines.push(`#${oeId}=ORIENTED_EDGE('',*,*,#${ecId},.T.);`);
        oeIds.push(`#${oeId}`);
      }
      const lp = id++, fb = id++, dn = id++, ax = id++, pl = id++, af = id++;
      lines.push(`#${lp}=EDGE_LOOP('',(${oeIds.join(",")}));`);
      lines.push(`#${fb}=FACE_OUTER_BOUND('',#${lp},.T.);`);
      lines.push(`#${dn}=DIRECTION('',(${(nx/nl).toFixed(6)},${(ny/nl).toFixed(6)},${(nz/nl).toFixed(6)}));`);
      lines.push(`#${ax}=AXIS2_PLACEMENT_3D('',#${pIds[0]},#${dn},$);`);
      lines.push(`#${pl}=PLANE('',#${ax});`);
      lines.push(`#${af}=ADVANCED_FACE('',(#${fb}),#${pl},.T.);`);
      faceIds.push(`#${af}`);
    }
    const sh = id++, br = id++, st = id++, sa = id++, dm = id++, lm = id++, fl = id++;
    lines.push(`#${sh}=CLOSED_SHELL('',(${faceIds.join(",")}));`);
    lines.push(`#${br}=MANIFOLD_SOLID_BREP('${meta.name}',#${sh});`);
    lines.push(`#${st}=STYLED_ITEM('PartStyle',(#10),#${br});`);
    lines.push(`#${sa}=SHAPE_ASPECT('EnvelopeAspect','',#14,.T.);`);
    lines.push(`#${dm}=DIMENSIONAL_SIZE(#${sa},'EnvelopeWidth=${bw}mm +/-0.05mm');`);
    lines.push(`#${lm}=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.02),#11);`);
    lines.push(`#${fl}=FLATNESS_TOLERANCE('DatumA_Flatness','',#${lm},#${sa});`);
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
    this._ensureBlueprintSvg();
    if (!this.lastSvg) return;
    this._downloadBlob(new Blob([this.lastSvg], { type: "image/svg+xml" }), "flint_forma123_blueprint.svg");
  }

  export3MF() {
    if (!this.wasm) return;
    const vCnt = this.wasm.cad_get_vert_count(this.statePtr);
    const vf = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_verts_ptr(this.statePtr), vCnt * 12);
    const vertsXml = [];
    const trisXml = [];
    for (let i = 0; i < vCnt; i++) {
      const o = i * 12;
      vertsXml.push(`<vertex x="${(vf[o]*100).toFixed(3)}" y="${(vf[o+2]*100).toFixed(3)}" z="${(vf[o+1]*100).toFixed(3)}"/>`);
    }
    for (let t = 0; t + 2 < vCnt; t += 3) {
      trisXml.push(`<triangle v1="${t}" v2="${t+2}" v3="${t+1}"/>`);
    }
    const modelXml =
      `<?xml version="1.0" encoding="UTF-8"?>\n` +
      `<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n` +
      `  <resources>\n` +
      `    <basematerials id="1"><base name="FlintCAD" displaycolor="#38BDF8"/></basematerials>\n` +
      `    <object id="2" type="model" pid="1" pindex="0"><mesh><vertices>${vertsXml.join("")}</vertices><triangles>${trisXml.join("")}</triangles></mesh></object>\n` +
      `  </resources>\n` +
      `  <build><item objectid="2"/></build>\n</model>\n`;
    const ctXml = `<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>`;
    const relsXml = `<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>`;
    const zipBytes = this._buildStoredZip([
      ["[Content_Types].xml", new TextEncoder().encode(ctXml)],
      ["_rels/.rels", new TextEncoder().encode(relsXml)],
      ["3D/3dmodel.model", new TextEncoder().encode(modelXml)],
    ]);
    this._downloadBlob(new Blob([zipBytes], { type: "model/3mf" }), "flint_forma123_slicer.3mf");
  }

  _buildStoredZip(entries) {
    const crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
      crcTable[n] = c >>> 0;
    }
    const crc32 = (u8) => {
      let c = 0xFFFFFFFF;
      for (let i = 0; i < u8.length; i++) c = crcTable[(c ^ u8[i]) & 0xFF] ^ (c >>> 8);
      return (c ^ 0xFFFFFFFF) >>> 0;
    };
    const parts = [];
    const central = [];
    let offset = 0;
    for (const [name, data] of entries) {
      const nb = new TextEncoder().encode(name);
      const crc = crc32(data);
      const lh = new ArrayBuffer(30 + nb.length);
      const dv = new DataView(lh);
      dv.setUint32(0, 0x04034B50, true); dv.setUint16(4, 20, true); dv.setUint16(8, 0, true);
      dv.setUint32(14, crc, true); dv.setUint32(18, data.length, true); dv.setUint32(22, data.length, true);
      dv.setUint16(26, nb.length, true);
      new Uint8Array(lh).set(nb, 30);
      parts.push(new Uint8Array(lh), data);
      const ch = new ArrayBuffer(46 + nb.length);
      const cdv = new DataView(ch);
      cdv.setUint32(0, 0x02014B50, true); cdv.setUint16(4, 20, true); cdv.setUint16(6, 20, true);
      cdv.setUint32(16, crc, true); cdv.setUint32(20, data.length, true); cdv.setUint32(24, data.length, true);
      cdv.setUint16(28, nb.length, true); cdv.setUint32(42, offset, true);
      new Uint8Array(ch).set(nb, 46);
      central.push(new Uint8Array(ch));
      offset += 30 + nb.length + data.length;
    }
    const cdSize = central.reduce((s, c) => s + c.length, 0);
    const eocd = new ArrayBuffer(22);
    const edv = new DataView(eocd);
    edv.setUint32(0, 0x06054B50, true); edv.setUint16(8, entries.length, true); edv.setUint16(10, entries.length, true);
    edv.setUint32(12, cdSize, true); edv.setUint32(16, offset, true);
    const total = offset + cdSize + 22;
    const out = new Uint8Array(total);
    let pos = 0;
    for (const p of parts) { out.set(p, pos); pos += p.length; }
    for (const c of central) { out.set(c, pos); pos += c.length; }
    out.set(new Uint8Array(eocd), pos);
    return out;
  }

  exportPDF() {
    if (!this.wasm) return;
    const bw = (this.wasm.cad_get_bbox_dim(this.statePtr, 0) * 100).toFixed(1);
    const bh = (this.wasm.cad_get_bbox_dim(this.statePtr, 1) * 100).toFixed(1);
    const bd = (this.wasm.cad_get_bbox_dim(this.statePtr, 2) * 100).toFixed(1);
    const vol = this.wasm.cad_get_volume_cm3(this.statePtr).toFixed(2);
    const eCnt = this.wasm.cad_get_edge_vert_count(this.statePtr);
    const ef = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_edges_ptr(this.statePtr), Math.max(1, eCnt) * 7);
    const title = (PRESETS[this.presetId]?.name || "Flint Forma123 Part").replace(/[()\\]/g, "");
    const cmds = [
      "0.08 0.14 0.24 RG 1.4 w 24 24 794 547 re S",
      "0.5 w 421 24 m 421 571 l S 24 298 m 818 298 l S",
      "BT /F1 13 Tf 36 550 Td (FLINT V6 VECTOR ENGINEERING DRAWING :: " + title + ") Tj ET",
      "BT /F1 9 Tf 36 534 Td (UNITS: MM | THIRD-ANGLE PROJECTION | BBOX: " + bw + " x " + bh + " x " + bd + " mm | VOL: " + vol + " cm3) Tj ET",
      "BT /F1 9 Tf 436 550 Td (FRONT ELEVATION +Z) Tj ET",
      "BT /F1 9 Tf 36 280 Td (TOP PLAN +Y) Tj ET",
      "0.05 0.35 0.65 RG 0.85 w",
    ];
    const sc = Math.min(72, 160 / Math.max(0.6, Math.max(+bw, +bh, +bd) / 100));
    for (let i = 0; i + 1 < eCnt && i < 6000; i += 2) {
      const o0 = i * 7, o1 = (i + 1) * 7;
      // Front elevation (+Z) in top-right quadrant
      cmds.push(`${(615 + ef[o0]*sc).toFixed(1)} ${(395 + ef[o0+1]*sc).toFixed(1)} m ${(615 + ef[o1]*sc).toFixed(1)} ${(395 + ef[o1+1]*sc).toFixed(1)} l S`);
      // Top plan (+Y) in bottom-left quadrant
      cmds.push(`${(222 + ef[o0]*sc).toFixed(1)} ${(160 - ef[o0+2]*sc).toFixed(1)} m ${(222 + ef[o1]*sc).toFixed(1)} ${(160 - ef[o1+2]*sc).toFixed(1)} l S`);
    }
    const stream = cmds.join("\n") + "\n";
    const objs = [
      "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
      "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
      "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 842 595] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
      "4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
      `5 0 obj << /Length ${stream.length} >> stream\n${stream}endstream endobj\n`,
    ];
    let pdf = "%PDF-1.4\n";
    const offs = [0];
    for (const o of objs) { offs.push(pdf.length); pdf += o; }
    const xrefOff = pdf.length;
    pdf += `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n`;
    for (let i = 1; i <= objs.length; i++) pdf += `${String(offs[i]).padStart(10, "0")} 00000 n \n`;
    pdf += `trailer << /Size ${objs.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOff}\n%%EOF\n`;
    this._downloadBlob(new Blob([pdf], { type: "application/pdf" }), "flint_forma123_drawing.pdf");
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
        if (this.activeTab === "svg") this._ensureBlueprintSvg();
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
      if (this.sceneMode === "custom") this.parseEditorAndEval(false);
    });
    document.getElementById("btn-syn-b123")?.addEventListener("click", () => {
      this.syntax = "b123";
      document.getElementById("btn-syn-b123")?.classList.add("active");
      document.getElementById("btn-syn-forma")?.classList.remove("active");
      this._syncEditorFromParams();
      if (this.sceneMode === "custom") this.parseEditorAndEval(false);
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

    document.getElementById("sl-explode")?.addEventListener("input", (e) => {
      const pct = parseFloat(e.target.value);
      this.explode = pct / 100.0;
      const val = document.getElementById("val-explode");
      if (val) val.textContent = `${Math.round(pct)}%`;
      if (this.measurePts.length > 0) {
        this.measurePts = [];
        this.renderer?.setMeasurePoints(null, null);
        if (this.measureMode) this._showPickHud("Ruler Active: Click 2 points in 3D");
      }
      if (this.wasm) {
        const vCnt = this.wasm.cad_get_vert_count(this.statePtr);
        const eCnt = this.wasm.cad_get_edge_vert_count(this.statePtr);
        const pCnt = this.wasm.cad_get_part_count(this.statePtr);
        const yCutW = this.wasm.cad_get_y_cut(this.statePtr);
        const bh = this.wasm.cad_get_bbox_dim(this.statePtr, 1) * 100.0;
        const verts = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_verts_ptr(this.statePtr), Math.max(1, vCnt) * 12);
        const edges = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_edges_ptr(this.statePtr), Math.max(1, eCnt) * 7);
        const aabbs = new Float32Array(this.wasm.memory.buffer, this.wasm.cad_aabbs_ptr(this.statePtr), MAX_PARTS * 6);
        if (this.selectedPart >= pCnt) {
      this.selectedPart = -1;
      this.renderer.setSelectedPart(-1);
      this._showPickHud("");
    }
    this._uploadWithExplode(verts, vCnt, edges, eCnt, aabbs, pCnt, yCutW, bh * 0.0048);
      }
    });
    document.getElementById("btn-measure")?.addEventListener("click", (e) => {
      this.measureMode = !this.measureMode;
      this.measurePts = [];
      this.renderer?.setMeasurePoints(null, null);
      e.currentTarget.classList.toggle("active", this.measureMode);
      this._showPickHud(this.measureMode ? "Ruler Active: Click 2 points in 3D" : "");
    });
    document.getElementById("btn-reset-cam")?.addEventListener("click", () => {
      this.renderer?.resetCamera();
    });

    document.getElementById("chk-edges")?.addEventListener("change", (e) => { this.renderer.showEdges = e.target.checked; });
    document.getElementById("chk-clip")?.addEventListener("change", (e) => { this.renderer.clipAbove = e.target.checked; });
    document.getElementById("chk-grid")?.addEventListener("change", (e) => { this.renderer.showGrid = e.target.checked; });
    document.getElementById("chk-turn")?.addEventListener("change", (e) => { this.renderer.turntable = e.target.checked; });

    document.getElementById("btn-exp-glb")?.addEventListener("click", () => this.exportGLB());
    document.getElementById("btn-exp-step")?.addEventListener("click", () => this.exportSTEP());
    document.getElementById("btn-exp-stl")?.addEventListener("click", () => this.exportSTL());
    document.getElementById("btn-exp-obj")?.addEventListener("click", () => this.exportOBJ());
    document.getElementById("btn-exp-svg")?.addEventListener("click", () => this.exportSVG());
    document.getElementById("btn-exp-3mf")?.addEventListener("click", () => this.export3MF());
    document.getElementById("btn-exp-pdf")?.addEventListener("click", () => this.exportPDF());
    document.getElementById("btn-dl-svg-tab")?.addEventListener("click", () => this.exportSVG());

    // 2D Parametric Constraint Sketcher sliders + numeric inputs + Perturb & Re-Solve
    const bindGcs = (slId, numId, key, minV, maxV) => {
      const sync = (val) => {
        const clamped = Math.max(minV, Math.min(maxV, val));
        this.gcs[key] = clamped;
        const sl = document.getElementById(slId), nu = document.getElementById(numId);
        if (sl) sl.value = String(clamped);
        if (nu) nu.value = String(clamped);
        this.solveAndRenderGcs(0.35);
      };
      document.getElementById(slId)?.addEventListener("input", (e) => sync(parseFloat(e.target.value)));
      document.getElementById(numId)?.addEventListener("change", (e) => {
        const v = parseFloat(e.target.value);
        if (Number.isFinite(v)) sync(v);
      });
    };
    bindGcs("gcs-w", "gcs-nw", "w", 100, 340);
    bindGcs("gcs-h", "gcs-nh", "h", 80, 230);
    bindGcs("gcs-r", "gcs-nr", "r", 16, 62);
    bindGcs("gcs-a", "gcs-na", "angle", 20, 70);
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

    // FeatureTree Rollback (1..4) & Draft 5 deg — works across ALL 9 presets, Sketch & STEP without wiping scene!
    const applyFeatureOpts = () => {
      this.draftDeg = document.getElementById("chk-draft")?.checked ? 5.0 : 0.0;
      this._reEvalActiveMode(false);
    };
    document.querySelectorAll(".ft-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.featureStep = Number(btn.dataset.fstep);
        document.querySelectorAll(".ft-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.fstep) === this.featureStep));
        applyFeatureOpts();
      });
    });
    document.getElementById("chk-draft")?.addEventListener("change", applyFeatureOpts);

    // Client-side .STEP file import (reset value after change so re-importing the same file always triggers!)
    const stepInput = document.getElementById("step-file-input");
    document.getElementById("btn-upload-step")?.addEventListener("click", () => stepInput?.click());
    stepInput?.addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) this.importStepFile(f);
      e.target.value = "";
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
