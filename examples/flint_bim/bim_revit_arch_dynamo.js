/*
 * Flint BIM Studio v7 -> v10 — Compound Walls, Room Schedules, Parametric Stairs/Toposolid,
 * Custom 3D Family Editor (Safe Formula Engine) & "Flint Dynamo" Interactive Visual Scripting
 * (examples/flint_bim/bim_revit_arch_dynamo.js)
 *
 * Zero-CDN, zero-eval() ES2022 browser & Node module exporting `FlintBimArchDynamo`:
 *   1. v7 — Compound Wall Assembly Designer & Room/Area Schedule:
 *        COMPOUND_WALL_PRESETS, evalCompoundWall, renderCompoundSectionSVG, generateRoomSchedule
 *   2. v8 — Parametric Stair/Railing & Toposolid Helpers:
 *        STAIR_PRESETS, evaluateStairCode, buildToposolidGrid
 *   3. v9 — Parametric Custom 3D Family Editor w/ Safe Recursive-Descent Formula Engine:
 *        evalFormula, CUSTOM_FAMILY_TEMPLATES, CustomFamilyEditor
 *   4. v10 — "Flint Dynamo" Interactive HTML5 Canvas Visual Node-Graph Scripting:
 *        DYNAMO_RECIPES, DynamoGraphCanvas
 */
(function (root) {
  "use strict";

  // =========================================================================
  // 0. Shared Utilities, Geometry & BIM Element Synthesizers
  // =========================================================================

  const CLS_UNIT_COST = [420, 360, 1450, 1650, 980, 1100, 920, 880, 620, 740, 520, 310, 480, 1250];
  const CLS_CARBON_M3 = [310, 340, 1420, 1520, 620, 290, 580, 360, 780, 840, 690, 320, 280, 640];
  const STOREY_NAMES = ["Foundation (B1)", "Level 1 (Lobby)", "Level 2", "Level 3", "Roof / Penthouse"];

  let _synthExpressCounter = 72000;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function roundN(v, digits = 2) {
    const p = Math.pow(10, digits);
    return Math.round((Number(v) || 0) * p) / p;
  }

  function escXml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function csvCell(val) {
    const s = String(val ?? "");
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  function makeGlobalId(seed) {
    if (root && root.FlintBimIO && typeof root.FlintBimIO.makeGlobalId === "function") {
      return root.FlintBimIO.makeGlobalId(seed);
    }
    const chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let v = ((seed | 0) * 2654435761) >>> 0;
    let out = "3Flt";
    for (let i = 0; i < 18; i++) {
      v = ((v * 1664525) + 1013904223) >>> 0;
      out += chars[(v >>> 26) & 63];
    }
    return out;
  }

  function getBounds(e) {
    const x0 = e.min ? Number(e.min[0]) : Number(e.x0 ?? 0);
    const y0 = e.min ? Number(e.min[1]) : Number(e.y0 ?? 0);
    const z0 = e.min ? Number(e.min[2]) : Number(e.z0 ?? 0);
    const x1 = e.max ? Number(e.max[0]) : Number(e.x1 ?? x0 + 0.25);
    const y1 = e.max ? Number(e.max[1]) : Number(e.y1 ?? y0 + 0.25);
    const z1 = e.max ? Number(e.max[2]) : Number(e.z1 ?? z0 + 0.25);
    return {
      min: [Math.min(x0, x1), Math.min(y0, y1), Math.min(z0, z1)],
      max: [Math.max(x0, x1), Math.max(y0, y1), Math.max(z0, z1)],
    };
  }

  function makeBimElement(spec) {
    const expressId = spec.expressId || _synthExpressCounter++;
    const x0 = Math.min(spec.x0, spec.x1);
    const y0 = Math.min(spec.y0, spec.y1);
    const z0 = Math.min(spec.z0, spec.z1);
    const x1 = Math.max(spec.x0, spec.x1);
    const y1 = Math.max(spec.y0, spec.y1);
    const z1 = Math.max(spec.z0, spec.z1);
    const dx = Math.max(0.01, x1 - x0);
    const dy = Math.max(0.01, y1 - y0);
    const dz = Math.max(0.01, z1 - z0);
    const cls = clamp((spec.cls ?? 0) | 0, 0, CLS_UNIT_COST.length - 1);
    const vol = spec.vol != null ? spec.vol : dx * dy * dz;
    const area = spec.area != null ? spec.area : 2 * (dx * dy + dy * dz + dx * dz);
    const len = spec.len != null ? spec.len : Math.max(dx, dy, dz);
    const cost = spec.cost != null ? spec.cost : Math.max(15, vol * CLS_UNIT_COST[cls]);
    const carbonKg = spec.carbonKg != null ? spec.carbonKg : Math.max(1, vol * CLS_CARBON_M3[cls]);
    const rgb = Array.isArray(spec.rgb) ? [spec.rgb[0], spec.rgb[1], spec.rgb[2]] : [0.72, 0.74, 0.78];

    const el = {
      expressId,
      globalId: spec.globalId || makeGlobalId(expressId),
      name: spec.name || `Element_${expressId}`,
      familyId: spec.familyId || null,
      typeId: spec.typeId || null,
      storey: spec.storey != null ? (spec.storey | 0) : 1,
      disc: spec.disc != null ? (spec.disc | 0) : 0,
      cls,
      shape: spec.shape != null ? (spec.shape | 0) : 0,
      phase: spec.phase != null ? (spec.phase | 0) : 16,
      fire: spec.fire != null ? (spec.fire | 0) : 60,
      load: spec.load != null ? (spec.load | 0) : 0,
      clashFlag: 0,
      min: [roundN(x0, 4), roundN(y0, 4), roundN(z0, 4)],
      max: [roundN(x1, 4), roundN(y1, 4), roundN(z1, 4)],
      x0: roundN(x0, 4),
      y0: roundN(y0, 4),
      z0: roundN(z0, 4),
      x1: roundN(x1, 4),
      y1: roundN(y1, 4),
      z1: roundN(z1, 4),
      rgb,
      alpha: spec.alpha != null ? spec.alpha : 1.0,
      rough: spec.rough != null ? spec.rough : 0.52,
      metal: spec.metal != null ? spec.metal : 0.15,
      vol: roundN(vol, 4),
      area: roundN(area, 4),
      len: roundN(len, 4),
      cost: roundN(cost, 2),
      carbonKg: roundN(carbonKg, 2),
    };
    if (spec.customMesh) el.customMesh = spec.customMesh;
    if (spec.sweptSpine) el.sweptSpine = spec.sweptSpine;
    if (spec.material) el.material = spec.material;
    if (spec.meta) el.meta = spec.meta;
    return el;
  }

  /**
   * Builds a watertight 12-triangle oriented 3D prism connecting point `a` to `b`
   * with rectangular cross-section `width` x `depth`, suitable for WebGPU `customMesh`.
   */
  function buildOrientedPrismMesh(a, b, width, depth) {
    const vx = b[0] - a[0];
    const vy = b[1] - a[1];
    const vz = b[2] - a[2];
    const len = Math.hypot(vx, vy, vz);
    if (len < 1e-6) return null;
    const tx = vx / len, ty = vy / len, tz = vz / len;

    // Pick reference vector not parallel to tangent
    const ref = Math.abs(tz) < 0.9 ? [0, 0, 1] : [0, 1, 0];
    let ux = ty * ref[2] - tz * ref[1];
    let uy = tz * ref[0] - tx * ref[2];
    let uz = tx * ref[1] - ty * ref[0];
    const ul = Math.hypot(ux, uy, uz) || 1;
    ux /= ul; uy /= ul; uz /= ul;

    const wx = uy * tz - uz * ty;
    const wy = uz * tx - ux * tz;
    const wz = ux * ty - uy * tx;

    const hw = width * 0.5;
    const hd = depth * 0.5;
    const offsets = [
      [-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd],
    ];
    const corners = [];
    for (const base of [a, b]) {
      for (const [ou, ow] of offsets) {
        corners.push([
          base[0] + ux * ou + wx * ow,
          base[1] + uy * ou + wy * ow,
          base[2] + uz * ou + wz * ow,
        ]);
      }
    }

    const faces = [
      [0, 3, 2, 1], // cap A
      [4, 5, 6, 7], // cap B
      [0, 1, 5, 4], // side 0
      [1, 2, 6, 5], // side 1
      [2, 3, 7, 6], // side 2
      [3, 0, 4, 7], // side 3
    ];
    const positions = [];
    const normals = [];
    const indices = [];
    let vBase = 0;

    for (const f of faces) {
      const p0 = corners[f[0]], p1 = corners[f[1]], p2 = corners[f[2]], p3 = corners[f[3]];
      const e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
      const e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
      let nx = e1[1] * e2[2] - e1[2] * e2[1];
      let ny = e1[2] * e2[0] - e1[0] * e2[2];
      let nz = e1[0] * e2[1] - e1[1] * e2[0];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;

      for (const p of [p0, p1, p2, p3]) {
        positions.push(p[0], p[1], p[2]);
        normals.push(nx, ny, nz);
      }
      indices.push(vBase, vBase + 1, vBase + 2, vBase, vBase + 2, vBase + 3);
      vBase += 4;
    }

    return {
      positions: new Float32Array(positions),
      normals: new Float32Array(normals),
      indices: new Uint16Array(indices),
    };
  }

  // =========================================================================
  // 1. v7 — COMPOUND WALL ASSEMBLY DESIGNER & ROOM/AREA SCHEDULE
  // =========================================================================

  const COMPOUND_WALL_PRESETS = [
    {
      id: "ext_precast_brick",
      name: "Exterior Insulated Precast + Brick",
      category: "Exterior Wall",
      typeId: "wall_conc_250",
      fireRatingMin: 180,
      stc: 58,
      isExterior: true,
      description: "Architectural masonry cavity veneer over continuous rockwool insulation and structural precast core.",
      layers: [
        { name: "Face Brick Veneer", thicknessMm: 102, k: 0.77, costM2: 92, carbonM2: 46.0, color: "#a84c38", hatch: "brick" },
        { name: "Ventilated Air Cavity", thicknessMm: 38, k: 0.21, costM2: 12, carbonM2: 1.2, color: "#1e293b", hatch: "cavity" },
        { name: "Mineral Wool Cont. Insulation", thicknessMm: 100, k: 0.036, costM2: 48, carbonM2: 11.5, color: "#d9a441", hatch: "insulation" },
        { name: "Fluid-Applied Air/Vapor Barrier", thicknessMm: 3, k: 0.17, costM2: 18, carbonM2: 3.4, color: "#22b8cf", hatch: "membrane" },
        { name: "Structural Precast Concrete", thicknessMm: 150, k: 1.65, costM2: 145, carbonM2: 74.0, color: "#788292", hatch: "concrete" },
        { name: "Hat-Channel + Type X Gypsum", thicknessMm: 32, k: 0.18, costM2: 34, carbonM2: 7.8, color: "#e2e8f0", hatch: "gypsum" },
      ],
    },
    {
      id: "curtain_spandrel_tb",
      name: "Curtain Spandrel Thermal Break",
      category: "Curtain Wall",
      typeId: "wall_curtain",
      fireRatingMin: 120,
      stc: 46,
      isExterior: true,
      description: "Unitized low-E spandrel glass with polyamide thermal break, rockwool safing, and sealed backpan.",
      layers: [
        { name: "Fritted Low-E Spandrel Glass", thicknessMm: 12, k: 1.00, costM2: 168, carbonM2: 38.0, color: "#4ba3c7", hatch: "glass" },
        { name: "Sealed Argon Shadow-Box", thicknessMm: 24, k: 0.085, costM2: 42, carbonM2: 6.5, color: "#1c3648", hatch: "cavity" },
        { name: "Polyamide Thermal Break Frame", thicknessMm: 8, k: 0.25, costM2: 65, carbonM2: 19.0, color: "#64748b", hatch: "metal" },
        { name: "High-Density Rockwool Safing", thicknessMm: 102, k: 0.035, costM2: 52, carbonM2: 12.4, color: "#d49b35", hatch: "insulation" },
        { name: "Galvanized Steel Foil Backpan", thicknessMm: 14, k: 45.0, costM2: 38, carbonM2: 24.0, color: "#94a3b8", hatch: "metal" },
        { name: "Interior Aluminum Trim & Liner", thicknessMm: 20, k: 0.20, costM2: 44, carbonM2: 14.0, color: "#cbd5e1", hatch: "gypsum" },
      ],
    },
    {
      id: "shaft_2hr_acoustic",
      name: "2-Hr Rated Acoustic Shaft Wall",
      category: "Fire / Shaft Wall",
      typeId: "wall_part_150",
      fireRatingMin: 120,
      stc: 62,
      isExterior: false,
      description: "UL U415 2-hour elevator/MEP shaft assembly with resilient sound channels and dual Type-X gypsum.",
      layers: [
        { name: "2x16mm Type X Gypsum (Corridor)", thicknessMm: 32, k: 0.16, costM2: 42, carbonM2: 9.2, color: "#e5e7eb", hatch: "gypsum" },
        { name: "Resilient Sound Isolation Channel", thicknessMm: 16, k: 0.45, costM2: 22, carbonM2: 5.8, color: "#60a5fa", hatch: "metal" },
        { name: "C-H Steel Stud + Acoustic Batts", thicknessMm: 102, k: 0.038, costM2: 46, carbonM2: 14.5, color: "#eab308", hatch: "insulation" },
        { name: "25mm Gypsum Shaftliner Core", thicknessMm: 25, k: 0.16, costM2: 36, carbonM2: 8.1, color: "#86efac", hatch: "gypsum" },
        { name: "Intumescent Smoke Seal Liner", thicknessMm: 3, k: 0.19, costM2: 16, carbonM2: 2.6, color: "#f87171", hatch: "membrane" },
      ],
    },
    {
      id: "clt_wood_fiber",
      name: "Mass Timber CLT + Wood Fiber Envelope",
      category: "Mass Timber Envelope",
      typeId: "wall_conc_250",
      fireRatingMin: 120,
      stc: 55,
      isExterior: true,
      description: "Carbon-negative 5-ply cross-laminated timber wall insulated with rigid wood-fiber board and charred cedar.",
      layers: [
        { name: "Charred Cedar Rainscreen", thicknessMm: 24, k: 0.12, costM2: 78, carbonM2: -14.0, color: "#6b442a", hatch: "wood" },
        { name: "Ventilated Rainscreen Furring", thicknessMm: 28, k: 0.19, costM2: 15, carbonM2: 0.8, color: "#1e293b", hatch: "cavity" },
        { name: "Rigid Wood-Fiber Insulation", thicknessMm: 120, k: 0.038, costM2: 64, carbonM2: -18.5, color: "#c28e4b", hatch: "insulation" },
        { name: "Smart Vapor-Variable WRB", thicknessMm: 2, k: 0.18, costM2: 19, carbonM2: 2.1, color: "#38bdf8", hatch: "membrane" },
        { name: "5-Ply Cross-Laminated Timber", thicknessMm: 175, k: 0.13, costM2: 192, carbonM2: -62.0, color: "#c8965c", hatch: "clt" },
        { name: "Low-VOC Acoustic Lime Plaster", thicknessMm: 15, k: 0.70, costM2: 28, carbonM2: 4.2, color: "#f1efe9", hatch: "gypsum" },
      ],
    },
  ];

  function resolveCompoundWall(assemblyOrId) {
    if (typeof assemblyOrId === "string") {
      const found = COMPOUND_WALL_PRESETS.find((p) => p.id === assemblyOrId || p.name === assemblyOrId);
      if (found) return found;
      return COMPOUND_WALL_PRESETS[0];
    }
    if (typeof assemblyOrId === "number") {
      return COMPOUND_WALL_PRESETS[clamp(assemblyOrId | 0, 0, COMPOUND_WALL_PRESETS.length - 1)];
    }
    if (assemblyOrId && Array.isArray(assemblyOrId.layers)) return assemblyOrId;
    return COMPOUND_WALL_PRESETS[0];
  }

  /**
   * Evaluates ISO 6946 thermal resistance (R-value SI & IP), U-value, acoustic STC,
   * 5D unit cost ($/m²), and 6D embodied carbon (kgCO2e/m²) for a multi-layer compound wall.
   */
  function evalCompoundWall(assemblyOrId, options = {}) {
    const asm = resolveCompoundWall(assemblyOrId);
    const layers = Array.isArray(asm.layers) ? asm.layers : [];
    const rSi = asm.isExterior === false ? 0.13 : 0.13; // interior surface film m2*K/W
    const rSe = asm.isExterior === false ? 0.13 : 0.04; // exterior or interior opposite film

    let totalThicknessMm = 0;
    let sumLayerR = 0;
    let totalCostPerM2 = 0;
    let netCarbonM2 = 0;
    let grossCarbonM2 = 0;
    let biogenicCreditM2 = 0;
    let hasAcousticCavity = false;

    const evaluatedLayers = layers.map((ly, idx) => {
      const tMm = Math.max(0.5, Number(ly.thicknessMm ?? ly.thickness ?? 10));
      const k = Math.max(0.005, Number(ly.k ?? 0.25));
      const costM2 = Number(ly.costM2 ?? ly.cost ?? 0);
      const carbonM2 = Number(ly.carbonM2 ?? ly.carbon ?? 0);
      const rLayerSI = (tMm / 1000) / k;
      const rLayerIP = rLayerSI * 5.678263;

      totalThicknessMm += tMm;
      sumLayerR += rLayerSI;
      totalCostPerM2 += costM2;
      netCarbonM2 += carbonM2;
      if (carbonM2 >= 0) grossCarbonM2 += carbonM2;
      else biogenicCreditM2 += carbonM2;
      if (ly.hatch === "insulation" || ly.hatch === "cavity") hasAcousticCavity = true;

      return {
        index: idx + 1,
        name: ly.name || `Layer ${idx + 1}`,
        thicknessMm: roundN(tMm, 1),
        k: roundN(k, 4),
        costM2: roundN(costM2, 2),
        carbonM2: roundN(carbonM2, 2),
        color: ly.color || "#94a3b8",
        hatch: ly.hatch || "concrete",
        rValueSI: roundN(rLayerSI, 4),
        rValueIP: roundN(rLayerIP, 2),
      };
    });

    const rValueSI = rSi + rSe + sumLayerR;
    const rValueIP = rValueSI * 5.678263;
    const uValueSI = 1.0 / Math.max(0.01, rValueSI);
    const uValueIP = 1.0 / Math.max(0.01, rValueIP);

    for (const ly of evaluatedLayers) {
      ly.pctThickness = totalThicknessMm > 0 ? roundN((ly.thicknessMm / totalThicknessMm) * 100, 1) : 0;
      ly.pctRValue = sumLayerR > 0 ? roundN((ly.rValueSI / sumLayerR) * 100, 1) : 0;
    }

    const stc = Number.isFinite(asm.stc)
      ? asm.stc
      : Math.round(clamp(32 + Math.log10(Math.max(10, totalThicknessMm)) * 10 + (hasAcousticCavity ? 6 : 0), 34, 68));
    const fireRatingMin = Number.isFinite(asm.fireRatingMin) ? asm.fireRatingMin : 120;
    const ashrae901Pass = asm.isExterior === false ? true : uValueSI <= 0.36;
    const passiveHousePass = asm.isExterior === false ? true : uValueSI <= 0.22;

    const areaM2 = Number(options.areaM2 ?? 0);
    const hdd = Number(options.heatingDegreeDays ?? 2400); // K-days
    const annualHeatLossKwh = areaM2 > 0 ? roundN((uValueSI * areaM2 * hdd * 24) / 1000, 1) : 0;

    return {
      id: asm.id || "custom_wall",
      name: asm.name || "Custom Compound Wall",
      category: asm.category || "Wall Assembly",
      typeId: asm.typeId || "wall_conc_250",
      isExterior: asm.isExterior !== false,
      layerCount: evaluatedLayers.length,
      layers: evaluatedLayers,
      totalThicknessMm: roundN(totalThicknessMm, 1),
      totalThicknessM: roundN(totalThicknessMm / 1000, 4),
      totalThicknessIn: roundN(totalThicknessMm / 25.4, 2),
      rSurfaceSI: roundN(rSi + rSe, 3),
      rValueSI: roundN(rValueSI, 3),
      rValueIP: roundN(rValueIP, 2),
      uValueSI: roundN(uValueSI, 4),
      uValueIP: roundN(uValueIP, 4),
      stc,
      fireRatingMin,
      totalCostPerM2: roundN(totalCostPerM2, 2),
      embodiedCarbonKgM2: roundN(netCarbonM2, 2),
      grossCarbonKgM2: roundN(grossCarbonM2, 2),
      biogenicCreditKgM2: roundN(biogenicCreditM2, 2),
      ashrae901Pass,
      passiveHousePass,
      areaM2: roundN(areaM2, 2),
      totalCost: areaM2 > 0 ? roundN(totalCostPerM2 * areaM2, 2) : 0,
      totalCarbonKg: areaM2 > 0 ? roundN(netCarbonM2 * areaM2, 2) : 0,
      annualHeatLossKwh,
    };
  }

  /**
   * Renders a crisp dark-CAD architectural compound wall cross-section diagram SVG
   * with hatch patterns, layer callout leaders, dimension chain, and thermal/carbon badges.
   */
  function renderCompoundSectionSVG(assemblyOrId, options = {}) {
    const ev = evalCompoundWall(assemblyOrId, options);
    const W = Math.max(520, Number(options.width ?? 680));
    const H = Math.max(360, Number(options.height ?? 420));

    const uid = `cw_${String(ev.id).replace(/[^a-zA-Z0-9_]/g, "")}`;
    const secLeft = 72;
    const secTop = 94;
    const secH = 196;
    const maxDrawW = 248;
    const minLayerPx = 11;

    // Allocate proportional widths with guaranteed visibility for thin membranes
    const rawTotalMm = Math.max(1, ev.totalThicknessMm);
    let widths = ev.layers.map((ly) => Math.max(minLayerPx, (ly.thicknessMm / rawTotalMm) * maxDrawW));
    const wSum = widths.reduce((a, b) => a + b, 0);
    if (wSum > maxDrawW) {
      const scale = maxDrawW / wSum;
      widths = widths.map((w) => Math.max(7, w * scale));
    }
    const drawW = widths.reduce((a, b) => a + b, 0);
    const secRight = secLeft + drawW;

    const patterns = `
      <pattern id="${uid}_brick" width="14" height="8" patternUnits="userSpaceOnUse">
        <path d="M0 4 H14 M7 0 V4 M0 4 V8 M14 4 V8" stroke="rgba(255,255,255,0.28)" stroke-width="0.9" fill="none"/>
      </pattern>
      <pattern id="${uid}_cavity" width="12" height="12" patternUnits="userSpaceOnUse">
        <path d="M0 12 L12 0" stroke="rgba(148,163,184,0.22)" stroke-width="0.8" stroke-dasharray="2,3"/>
      </pattern>
      <pattern id="${uid}_insulation" width="12" height="16" patternUnits="userSpaceOnUse">
        <path d="M0 4 C3 0, 9 0, 12 4 C9 8, 3 8, 0 12 C3 16, 9 16, 12 12" stroke="rgba(15,23,42,0.52)" stroke-width="1.2" fill="none"/>
      </pattern>
      <pattern id="${uid}_membrane" width="6" height="6" patternUnits="userSpaceOnUse">
        <path d="M0 0 L6 6 M6 0 L0 6" stroke="rgba(255,255,255,0.45)" stroke-width="0.7"/>
      </pattern>
      <pattern id="${uid}_concrete" width="14" height="14" patternUnits="userSpaceOnUse">
        <path d="M0 14 L14 0" stroke="rgba(15,23,42,0.34)" stroke-width="0.8"/>
        <circle cx="4" cy="4" r="1.1" fill="rgba(255,255,255,0.28)"/>
        <polygon points="9,10 11,13 7,13" fill="rgba(15,23,42,0.35)"/>
      </pattern>
      <pattern id="${uid}_gypsum" width="8" height="8" patternUnits="userSpaceOnUse">
        <circle cx="2" cy="2" r="0.7" fill="rgba(15,23,42,0.32)"/>
        <circle cx="6" cy="6" r="0.7" fill="rgba(15,23,42,0.32)"/>
      </pattern>
      <pattern id="${uid}_glass" width="12" height="12" patternUnits="userSpaceOnUse">
        <path d="M-2 10 L10 -2 M4 14 L14 4" stroke="rgba(255,255,255,0.55)" stroke-width="1.0"/>
      </pattern>
      <pattern id="${uid}_metal" width="8" height="8" patternUnits="userSpaceOnUse">
        <path d="M0 8 L8 0 M0 0 L8 8" stroke="rgba(15,23,42,0.40)" stroke-width="0.8"/>
      </pattern>
      <pattern id="${uid}_wood" width="12" height="10" patternUnits="userSpaceOnUse">
        <path d="M0 3 Q6 1 12 3 M0 8 Q6 6 12 8" stroke="rgba(255,255,255,0.22)" stroke-width="0.9" fill="none"/>
      </pattern>
      <pattern id="${uid}_clt" width="16" height="16" patternUnits="userSpaceOnUse">
        <path d="M0 0 V16 M5 0 V16 M11 0 V16" stroke="rgba(60,32,12,0.36)" stroke-width="0.9"/>
        <path d="M5 4 L11 10 M5 12 L11 16 M0 6 Q2.5 3 5 6" stroke="rgba(60,32,12,0.28)" stroke-width="0.8" fill="none"/>
      </pattern>
    `;

    const layerRects = [];
    const callouts = [];
    const dims = [];
    const calloutX = secRight + 48;
    const calloutStepY = Math.min(34, (secH + 34) / Math.max(1, ev.layers.length));

    let curX = secLeft;
    ev.layers.forEach((ly, i) => {
      const lw = widths[i];
      const cx = curX + lw * 0.5;
      const hatchId = `${uid}_${ly.hatch}`;
      layerRects.push(
        `<rect x="${curX.toFixed(1)}" y="${secTop}" width="${lw.toFixed(1)}" height="${secH}" fill="${escXml(ly.color)}" stroke="#0f172a" stroke-width="1"/>` +
        `<rect x="${curX.toFixed(1)}" y="${secTop}" width="${lw.toFixed(1)}" height="${secH}" fill="url(#${hatchId})"/>`
      );

      // Callout leader to right-side legend
      const dotY = secTop + 18 + (i + 0.5) * ((secH - 36) / Math.max(1, ev.layers.length));
      const labelY = secTop + 4 + i * calloutStepY;
      const elbowX = secRight + 14 + (i % 3) * 8;
      callouts.push(
        `<polyline points="${cx.toFixed(1)},${dotY.toFixed(1)} ${elbowX.toFixed(1)},${dotY.toFixed(1)} ${elbowX.toFixed(1)},${labelY.toFixed(1)} ${(calloutX - 6).toFixed(1)},${labelY.toFixed(1)}" fill="none" stroke="#38bdf8" stroke-width="1.0" opacity="0.85"/>` +
        `<circle cx="${cx.toFixed(1)}" cy="${dotY.toFixed(1)}" r="2.6" fill="#38bdf8" stroke="#0b111c" stroke-width="1"/>` +
        `<rect x="${calloutX}" y="${(labelY - 10).toFixed(1)}" width="15" height="15" rx="3" fill="${escXml(ly.color)}" stroke="#94a3b8" stroke-width="0.7"/>` +
        `<text x="${calloutX + 7.5}" y="${(labelY + 1).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="700" fill="#0b111c">${ly.index}</text>` +
        `<text x="${calloutX + 21}" y="${(labelY - 1).toFixed(1)}" font-size="10.5" font-weight="600" fill="#e2e8f0">${escXml(ly.name)}</text>` +
        `<text x="${calloutX + 21}" y="${(labelY + 10.5).toFixed(1)}" font-size="9" fill="#94a3b8">${ly.thicknessMm} mm · R-${ly.rValueIP.toFixed(1)} · $${ly.costM2}/m² · ${ly.carbonM2 >= 0 ? "+" : ""}${ly.carbonM2} kgCO₂e</text>`
      );

      // Bottom dimension tick
      dims.push(
        `<line x1="${curX.toFixed(1)}" y1="${secTop + secH + 6}" x2="${curX.toFixed(1)}" y2="${secTop + secH + 22}" stroke="#64748b" stroke-width="0.9"/>` +
        (lw >= 20 ? `<text x="${cx.toFixed(1)}" y="${secTop + secH + 17}" text-anchor="middle" font-size="8.5" fill="#cbd5e1">${Math.round(ly.thicknessMm)}</text>` : "")
      );
      curX += lw;
    });
    dims.push(`<line x1="${curX.toFixed(1)}" y1="${secTop + secH + 6}" x2="${curX.toFixed(1)}" y2="${secTop + secH + 22}" stroke="#64748b" stroke-width="0.9"/>`);

    // Overall dimension bar
    const overallY = secTop + secH + 34;
    const dimOverall =
      `<line x1="${secLeft}" y1="${overallY}" x2="${secRight.toFixed(1)}" y2="${overallY}" stroke="#38bdf8" stroke-width="1.3"/>` +
      `<line x1="${secLeft}" y1="${overallY - 5}" x2="${secLeft}" y2="${overallY + 5}" stroke="#38bdf8" stroke-width="1.3"/>` +
      `<line x1="${secRight.toFixed(1)}" y1="${overallY - 5}" x2="${secRight.toFixed(1)}" y2="${overallY + 5}" stroke="#38bdf8" stroke-width="1.3"/>` +
      `<text x="${((secLeft + secRight) * 0.5).toFixed(1)}" y="${overallY + 14}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#38bdf8">TOTAL ${ev.totalThicknessMm} mm (${ev.totalThicknessIn}")</text>`;

    const carbonColor = ev.embodiedCarbonKgM2 < 0 ? "#34d399" : (ev.embodiedCarbonKgM2 < 80 ? "#fbbf24" : "#f87171");
    const ashraeColor = ev.ashrae901Pass ? "#34d399" : "#f87171";

    const badges = [
      { label: "THICKNESS", val: `${ev.totalThicknessMm} mm`, col: "#38bdf8" },
      { label: "R-VALUE", val: `R-${ev.rValueIP.toFixed(1)} (${ev.rValueSI.toFixed(2)} SI)`, col: "#a78bfa" },
      { label: "U-VALUE", val: `${ev.uValueSI.toFixed(3)} W/m²K`, col: ashraeColor },
      { label: "ACOUSTIC", val: `STC ${ev.stc} · ${ev.fireRatingMin}m`, col: "#fbbf24" },
      { label: "CARBON (A1-A3)", val: `${ev.embodiedCarbonKgM2 >= 0 ? "+" : ""}${ev.embodiedCarbonKgM2} kgCO₂e/m²`, col: carbonColor },
    ];
    const badgeW = (W - 36 - (badges.length - 1) * 8) / badges.length;
    const badgeHtml = badges.map((b, i) => {
      const bx = 18 + i * (badgeW + 8);
      return (
        `<rect x="${bx.toFixed(1)}" y="34" width="${badgeW.toFixed(1)}" height="38" rx="5" fill="#111a2c" stroke="rgba(148,163,184,0.22)" stroke-width="1"/>` +
        `<text x="${(bx + 8).toFixed(1)}" y="47" font-size="8" font-weight="700" letter-spacing="0.6" fill="#94a3b8">${escXml(b.label)}</text>` +
        `<text x="${(bx + 8).toFixed(1)}" y="63" font-size="10.5" font-weight="700" fill="${b.col}">${escXml(b.val)}</text>`
      );
    }).join("");

    // Cut break lines top & bottom of wall section
    const midX = (secLeft + secRight) * 0.5;
    const cutTop = `<path d="M${secLeft - 8} ${secTop} H${midX - 10} L${midX - 4} ${secTop - 8} L${midX + 4} ${secTop + 8} L${midX + 10} ${secTop} H${secRight + 8}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>`;
    const cutBot = `<path d="M${secLeft - 8} ${secTop + secH} H${midX - 10} L${midX - 4} ${secTop + secH - 8} L${midX + 4} ${secTop + secH + 8} L${midX + 10} ${secTop + secH} H${secRight + 8}" fill="none" stroke="#94a3b8" stroke-width="1.1"/>`;

    return (
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#0b111c;border-radius:8px;">` +
      `<defs>${patterns}</defs>` +
      `<rect x="0" y="0" width="${W}" height="${H}" fill="#0b111c"/>` +
      `<text x="18" y="22" font-size="13" font-weight="700" fill="#f8fafc">${escXml(ev.name)} — Compound Section</text>` +
      `<text x="${W - 18}" y="22" text-anchor="end" font-size="10" fill="${ashraeColor}">${ev.ashrae901Pass ? "ASHRAE 90.1 PASS" : "ASHRAE 90.1 CHECK"} · $${ev.totalCostPerM2}/m²</text>` +
      badgeHtml +
      `<text x="${secLeft - 14}" y="${secTop + secH * 0.5}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#38bdf8" transform="rotate(-90 ${secLeft - 14} ${secTop + secH * 0.5})">${ev.isExterior ? "EXTERIOR" : "CORRIDOR SIDE"}</text>` +
      `<text x="${secRight + 10}" y="${secTop - 8}" font-size="8.5" font-weight="700" fill="#94a3b8">${ev.isExterior ? "INTERIOR →" : "SHAFT SIDE →"}</text>` +
      layerRects.join("") +
      cutTop + cutBot +
      dims.join("") +
      dimOverall +
      callouts.join("") +
      `<text x="18" y="${H - 12}" font-size="9" fill="#64748b">ISO 6946 Surface Films Rsi+Rse=${ev.rSurfaceSI} m²K/W · Biogenic Credit: ${ev.biogenicCreditKgM2} kgCO₂e/m² · Layers: ${ev.layerCount}</text>` +
      `</svg>`
    );
  }

  /**
   * Extracts architectural room/space zones per storey from BIM elements, computing
   * gross/net floor area (m²), IBC 2021 occupancy load, finish tags, and HTML/CSV Room Schedules.
   */
  function generateRoomSchedule(elements = [], options = {}) {
    const active = (Array.isArray(elements) ? elements : []).filter((e) => e && (e.phase ?? 0) < 900);

    // Group geometry bounds per storey to infer actual floor plate dimensions
    const storeyMap = new Map();
    for (const e of active) {
      const st = Number.isFinite(e.storey) ? (e.storey | 0) : 1;
      if (st <= 0) continue; // skip foundation below grade
      const b = getBounds(e);
      let rec = storeyMap.get(st);
      if (!rec) {
        rec = {
          storey: st,
          minX: Infinity, maxX: -Infinity,
          minY: Infinity, maxY: -Infinity,
          minZ: Infinity, maxZ: -Infinity,
          wallColArea: 0,
          elemCount: 0,
        };
        storeyMap.set(st, rec);
      }
      rec.minX = Math.min(rec.minX, b.min[0]);
      rec.maxX = Math.max(rec.maxX, b.max[0]);
      rec.minY = Math.min(rec.minY, b.min[1]);
      rec.maxY = Math.max(rec.maxY, b.max[1]);
      rec.minZ = Math.min(rec.minZ, b.min[2]);
      rec.maxZ = Math.max(rec.maxZ, b.max[2]);
      rec.elemCount++;
      // Estimate structural column & partition footprint deduction
      if (e.cls === 0 || e.cls === 2) {
        const dx = b.max[0] - b.min[0];
        const dz = b.max[2] - b.min[2];
        if (dx * dz < 16) rec.wallColArea += dx * dz;
      }
    }

    // Default to standard 4 architectural storeys (L1..L3 + Roof Penthouse) if none present
    if (storeyMap.size === 0) {
      for (let st = 1; st <= 4; st++) {
        storeyMap.set(st, {
          storey: st,
          minX: -10.0, maxX: 10.0,
          minY: (st - 1) * 4.0, maxY: st === 4 ? 14.6 : st * 4.0,
          minZ: -7.0, maxZ: 7.0,
          wallColArea: st === 4 ? 4.8 : 11.2,
          elemCount: 0,
        });
      }
    }

    const sortedStoreys = Array.from(storeyMap.values()).sort((a, b) => a.storey - b.storey);
    const rooms = [];

    for (const sr of sortedStoreys) {
      const st = sr.storey;
      const x0 = Number.isFinite(sr.minX) && sr.maxX > sr.minX + 4 ? sr.minX : -10.0;
      const x1 = Number.isFinite(sr.maxX) && sr.maxX > sr.minX + 4 ? sr.maxX : 10.0;
      const z0 = Number.isFinite(sr.minZ) && sr.maxZ > sr.minZ + 4 ? sr.minZ : -7.0;
      const z1 = Number.isFinite(sr.maxZ) && sr.maxZ > sr.minZ + 4 ? sr.maxZ : 7.0;
      const y0 = Number.isFinite(sr.minY) ? sr.minY : (st - 1) * 4.0;
      const clearH = clamp(Number.isFinite(sr.maxY) ? (sr.maxY - y0) : (st === 4 ? 2.8 : 3.72), 2.6, 5.0);

      const plateW = Math.max(8, x1 - x0);
      const plateD = Math.max(6, z1 - z0);
      const plateArea = plateW * plateD;
      const deductRatio = clamp((sr.wallColArea || plateArea * 0.045) / plateArea, 0.02, 0.12);
      const storeyLabel = STOREY_NAMES[st] || `Level ${st}`;

      let zoneTemplates;
      if (st === 1) {
        zoneTemplates = [
          {
            code: "101", name: "Lobby", dept: "Public / Entry", ibcGroup: "A-3 Assembly",
            occFactorM2: 4.65, fx0: 0.22, fx1: 0.68, fz0: 0.56, fz1: 1.00,
            floorFinish: "Terrazzo Honed", wallFinish: "Acoustic Oak Slats", ceilingFinish: "Linear Metal Baffle",
          },
          {
            code: "102", name: "Open Office North", dept: "Workplace", ibcGroup: "B Business",
            occFactorM2: 13.9, fx0: 0.00, fx1: 0.66, fz0: 0.00, fz1: 0.44,
            floorFinish: "Carpet Tile Modular", wallFinish: "Low-VOC Matte Gypsum", ceilingFinish: "ACT 600x600 NRC 0.85",
          },
          {
            code: "103", name: "Open Office South", dept: "Workplace", ibcGroup: "B Business",
            occFactorM2: 13.9, fx0: 0.68, fx1: 1.00, fz0: 0.44, fz1: 1.00,
            floorFinish: "Carpet Tile Modular", wallFinish: "Glass Partition + Gyp", ceilingFinish: "ACT 600x600 NRC 0.85",
          },
          {
            code: "104", name: "Core/MEP", dept: "Building Services", ibcGroup: "S-1 Utility/Core",
            occFactorM2: 27.9, fx0: 0.36, fx1: 0.64, fz0: 0.34, fz1: 0.62,
            floorFinish: "Epoxy Sealed Concrete", wallFinish: "2-Hr Shaft Gypsum", ceilingFinish: "Exposed Deck Fireproofed",
          },
          {
            code: "105", name: "Conference Suite", dept: "Collaboration", ibcGroup: "A-3 Assembly",
            occFactorM2: 1.85, fx0: 0.66, fx1: 1.00, fz0: 0.00, fz1: 0.44,
            floorFinish: "Engineered White Oak", wallFinish: "Fabric Acoustic Panel", ceilingFinish: "Gypsum Cove + LED",
          },
        ];
      } else if (st === 4) {
        zoneTemplates = [
          {
            code: "401", name: "Penthouse", dept: "Executive / Amenity", ibcGroup: "B Business",
            occFactorM2: 9.3, fx0: 0.14, fx1: 0.72, fz0: 0.18, fz1: 0.82,
            floorFinish: "Wide-Plank CLT Oak", wallFinish: "Architectural Lime Plaster", ceilingFinish: "Exposed CLT Soffit",
          },
          {
            code: "402", name: "Core/MEP", dept: "Mechanical Penthouse", ibcGroup: "F-2 Mechanical",
            occFactorM2: 27.9, fx0: 0.72, fx1: 0.94, fz0: 0.22, fz1: 0.78,
            floorFinish: "Neoprene Acoustic Pad", wallFinish: "Galvanized Louver Screen", ceilingFinish: "Open Sky / Steel Truss",
          },
        ];
      } else {
        const prefix = String(st);
        zoneTemplates = [
          {
            code: `${prefix}01`, name: "Open Office North", dept: "Workplace", ibcGroup: "B Business",
            occFactorM2: 13.9, fx0: 0.00, fx1: 0.66, fz0: 0.00, fz1: 0.46,
            floorFinish: "Carpet Tile Modular", wallFinish: "Low-VOC Matte Gypsum", ceilingFinish: "ACT 600x600 NRC 0.85",
          },
          {
            code: `${prefix}02`, name: "Open Office South", dept: "Workplace", ibcGroup: "B Business",
            occFactorM2: 13.9, fx0: 0.00, fx1: 0.70, fz0: 0.56, fz1: 1.00,
            floorFinish: "Carpet Tile Modular", wallFinish: "Curtain Wall + Gyp", ceilingFinish: "ACT 600x600 NRC 0.85",
          },
          {
            code: `${prefix}03`, name: "Core/MEP", dept: "Building Services", ibcGroup: "S-1 Utility/Core",
            occFactorM2: 27.9, fx0: 0.36, fx1: 0.64, fz0: 0.34, fz1: 0.62,
            floorFinish: "Epoxy Sealed Concrete", wallFinish: "2-Hr Shaft Gypsum", ceilingFinish: "Exposed Deck Fireproofed",
          },
          {
            code: `${prefix}04`, name: "Conference Suite", dept: "Collaboration", ibcGroup: "A-3 Assembly",
            occFactorM2: 1.85, fx0: 0.66, fx1: 1.00, fz0: 0.00, fz1: 0.56,
            floorFinish: "Engineered White Oak", wallFinish: "Fabric Acoustic Panel", ceilingFinish: "Gypsum Cove + LED",
          },
        ];
      }

      for (const zt of zoneTemplates) {
        const rx0 = x0 + plateW * zt.fx0;
        const rx1 = x0 + plateW * zt.fx1;
        const rz0 = z0 + plateD * zt.fz0;
        const rz1 = z0 + plateD * zt.fz1;
        const w = Math.max(1.5, rx1 - rx0);
        const d = Math.max(1.5, rz1 - rz0);
        const grossAreaM2 = w * d;
        const netAreaM2 = grossAreaM2 * (1 - deductRatio);
        const volumeM3 = netAreaM2 * clearH;
        const perimeterM = 2 * (w + d);
        const occupancyLoad = Math.max(1, Math.ceil(netAreaM2 / zt.occFactorM2));
        const hvacCfm = Math.round(netAreaM2 * 9.5 + occupancyLoad * 15);

        rooms.push({
          roomNumber: zt.code,
          storey: st,
          storeyName: storeyLabel,
          name: zt.name,
          department: zt.dept,
          ibcGroup: zt.ibcGroup,
          occFactorM2: zt.occFactorM2,
          grossAreaM2: roundN(grossAreaM2, 2),
          netAreaM2: roundN(netAreaM2, 2),
          perimeterM: roundN(perimeterM, 2),
          ceilingHeightM: roundN(clearH, 2),
          volumeM3: roundN(volumeM3, 1),
          occupancyLoad,
          hvacCfm,
          floorFinish: zt.floorFinish,
          wallFinish: zt.wallFinish,
          ceilingFinish: zt.ceilingFinish,
          tag: `${zt.code} · ${zt.name} (${roundN(netAreaM2, 1)} m²)`,
          bounds: {
            min: [roundN(rx0, 2), roundN(y0, 2), roundN(rz0, 2)],
            max: [roundN(rx1, 2), roundN(y0 + clearH, 2), roundN(rz1, 2)],
            center: [roundN((rx0 + rx1) * 0.5, 2), roundN(y0 + 1.2, 2), roundN((rz0 + rz1) * 0.5, 2)],
          },
        });
      }
    }

    const totalGrossAreaM2 = roundN(rooms.reduce((s, r) => s + r.grossAreaM2, 0), 2);
    const totalNetAreaM2 = roundN(rooms.reduce((s, r) => s + r.netAreaM2, 0), 2);
    const totalOccupancy = rooms.reduce((s, r) => s + r.occupancyLoad, 0);
    const totalHvacCfm = rooms.reduce((s, r) => s + r.hvacCfm, 0);

    const byStorey = {};
    for (const r of rooms) {
      if (!byStorey[r.storey]) {
        byStorey[r.storey] = { storey: r.storey, storeyName: r.storeyName, rooms: 0, netAreaM2: 0, occupancy: 0 };
      }
      byStorey[r.storey].rooms++;
      byStorey[r.storey].netAreaM2 = roundN(byStorey[r.storey].netAreaM2 + r.netAreaM2, 2);
      byStorey[r.storey].occupancy += r.occupancyLoad;
    }

    const htmlRows = rooms.map((r) =>
      `<tr>` +
      `<td style="font-weight:700;color:#38bdf8">${escXml(r.roomNumber)}</td>` +
      `<td>${escXml(r.storeyName)}</td>` +
      `<td style="font-weight:600;color:#f8fafc">${escXml(r.name)}</td>` +
      `<td>${escXml(r.ibcGroup)}</td>` +
      `<td style="text-align:right">${r.netAreaM2.toFixed(1)}</td>` +
      `<td style="text-align:right;color:#fbbf24;font-weight:700">${r.occupancyLoad}</td>` +
      `<td>${escXml(r.floorFinish)}</td>` +
      `<td>${escXml(r.wallFinish)}</td>` +
      `<td>${escXml(r.ceilingFinish)}</td>` +
      `</tr>`
    ).join("");

    const html =
      `<div class="flint-room-schedule" style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;color:#e2e8f0;background:#0b111c;border:1px solid rgba(148,163,184,0.22);border-radius:8px;overflow:auto;">` +
      `<div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:#111a2c;border-bottom:1px solid rgba(148,163,184,0.2);">` +
      `<span style="font-weight:700;color:#f8fafc">ARCHITECTURAL ROOM &amp; FINISH SCHEDULE (IBC 2021)</span>` +
      `<span style="color:#38bdf8">${rooms.length} Rooms · ${totalNetAreaM2.toFixed(1)} m² Net · ${totalOccupancy} Occupants</span>` +
      `</div>` +
      `<table style="width:100%;border-collapse:collapse;">` +
      `<thead><tr style="background:#0f172a;color:#94a3b8;text-align:left;border-bottom:1px solid rgba(148,163,184,0.2);">` +
      `<th style="padding:6px 8px">#</th><th style="padding:6px 8px">Storey</th><th style="padding:6px 8px">Room Name</th>` +
      `<th style="padding:6px 8px">IBC Group</th><th style="padding:6px 8px;text-align:right">Net m²</th>` +
      `<th style="padding:6px 8px;text-align:right">Occ.</th><th style="padding:6px 8px">Floor Finish</th>` +
      `<th style="padding:6px 8px">Wall Finish</th><th style="padding:6px 8px">Ceiling Finish</th>` +
      `</tr></thead><tbody>${htmlRows}</tbody>` +
      `<tfoot><tr style="background:#111a2c;font-weight:700;border-top:1px solid rgba(56,189,248,0.35);">` +
      `<td colspan="4" style="padding:6px 8px">TOTAL BUILDING PROGRAM</td>` +
      `<td style="padding:6px 8px;text-align:right;color:#34d399">${totalNetAreaM2.toFixed(1)}</td>` +
      `<td style="padding:6px 8px;text-align:right;color:#fbbf24">${totalOccupancy}</td>` +
      `<td colspan="3" style="padding:6px 8px;color:#94a3b8">Gross ${totalGrossAreaM2.toFixed(1)} m² · Est. Ventilation ${totalHvacCfm} CFM</td>` +
      `</tr></tfoot></table></div>`;

    const csvHeader = [
      "Room Number", "Storey", "Room Name", "Department", "IBC Group",
      "Gross Area (m2)", "Net Area (m2)", "Ceiling Height (m)", "Occupancy Load",
      "HVAC (CFM)", "Floor Finish", "Wall Finish", "Ceiling Finish",
    ].map(csvCell).join(",");
    const csvLines = [csvHeader];
    for (const r of rooms) {
      csvLines.push([
        r.roomNumber, r.storeyName, r.name, r.department, r.ibcGroup,
        r.grossAreaM2.toFixed(2), r.netAreaM2.toFixed(2), r.ceilingHeightM.toFixed(2), r.occupancyLoad,
        r.hvacCfm, r.floorFinish, r.wallFinish, r.ceilingFinish,
      ].map(csvCell).join(","));
    }

    return {
      rooms,
      summary: {
        roomCount: rooms.length,
        totalGrossAreaM2,
        totalNetAreaM2,
        totalOccupancy,
        totalHvacCfm,
        byStorey,
      },
      html,
      csv: csvLines.join("\n"),
    };
  }

  // =========================================================================
  // 2. v8 — PARAMETRIC STAIR/RAILING & TOPOSOLID GRADING HELPERS
  // =========================================================================

  const STAIR_PRESETS = [
    {
      id: "monumental_atrium",
      name: "Monumental Atrium Feature Stair",
      ibcType: "commercial",
      totalRiseM: 4.0,
      widthM: 1.80,
      targetRiserM: 0.165,
      targetTreadM: 0.305,
      nosingM: 0.025,
      landingDepthM: 1.80,
      railingHeightM: 1.07,
      handrailHeightM: 0.915,
      balusterSpacingM: 0.095,
      stringerStyle: "central_box_steel",
      material: "White Oak + Brushed Steel + Laminated Glass",
      rgb: [0.76, 0.58, 0.36],
      fireRatingMin: 120,
    },
    {
      id: "switchback_egress",
      name: "IBC Commercial Egress Switchback",
      ibcType: "commercial",
      totalRiseM: 4.0,
      widthM: 1.32,
      targetRiserM: 0.174,
      targetTreadM: 0.285,
      nosingM: 0.020,
      landingDepthM: 1.40,
      railingHeightM: 1.07,
      handrailHeightM: 0.915,
      balusterSpacingM: 0.098,
      stringerStyle: "closed_steel_channel",
      material: "Concrete-Filled Steel Pan",
      rgb: [0.64, 0.67, 0.72],
      fireRatingMin: 120,
    },
    {
      id: "cantilever_timber",
      name: "Cantilevered Mass Timber Stair",
      ibcType: "commercial",
      totalRiseM: 3.8,
      widthM: 1.40,
      targetRiserM: 0.172,
      targetTreadM: 0.295,
      nosingM: 0.020,
      landingDepthM: 1.50,
      railingHeightM: 1.07,
      handrailHeightM: 0.915,
      balusterSpacingM: 0.090,
      stringerStyle: "concealed_wall_plate",
      material: "5-Ply CLT Glulam Treads",
      rgb: [0.78, 0.60, 0.38],
      fireRatingMin: 120,
    },
    {
      id: "industrial_steel",
      name: "Mechanical Penthouse Steel Stair",
      ibcType: "commercial",
      totalRiseM: 3.2,
      widthM: 1.15,
      targetRiserM: 0.176,
      targetTreadM: 0.280,
      nosingM: 0.015,
      landingDepthM: 1.25,
      railingHeightM: 1.07,
      handrailHeightM: 0.915,
      balusterSpacingM: 0.100,
      stringerStyle: "open_c_channel",
      material: "Galvanized Bar-Grating Steel",
      rgb: [0.46, 0.52, 0.58],
      fireRatingMin: 120,
    },
  ];

  function resolveStairSpec(specOrId) {
    if (typeof specOrId === "string") {
      return { ...(STAIR_PRESETS.find((p) => p.id === specOrId) || STAIR_PRESETS[0]) };
    }
    const base = specOrId?.presetId
      ? (STAIR_PRESETS.find((p) => p.id === specOrId.presetId) || STAIR_PRESETS[0])
      : STAIR_PRESETS[0];
    return { ...base, ...(specOrId || {}) };
  }

  /**
   * Evaluates IBC 2021 stair ergonomics & life-safety compliance, pairing with Stream 1's
   * Mojo WASM `revit_build_stair_flight` if present and falling back to an exact JS builder.
   */
  function evaluateStairCode(specOrId = {}, wasmModule = null) {
    const spec = resolveStairSpec(specOrId);
    const totalRiseM = Math.max(0.4, Number(spec.totalRiseM ?? 4.0));
    const widthM = Math.max(0.6, Number(spec.widthM ?? 1.4));
    const targetRiserM = clamp(Number(spec.targetRiserM ?? 0.17), 0.09, 0.25);
    const targetTreadM = clamp(Number(spec.targetTreadM ?? 0.29), 0.18, 0.45);
    const handrailHeightM = Number(spec.handrailHeightM ?? 0.915);
    const railingHeightM = Number(spec.railingHeightM ?? 1.07);
    const balusterSpacingM = Number(spec.balusterSpacingM ?? 0.098);
    const landingDepthM = Math.max(widthM, Number(spec.landingDepthM ?? 1.4));
    const isRes = spec.ibcType === "residential";

    const riserCount = Math.max(2, Math.ceil(totalRiseM / targetRiserM));
    const actualRiserM = totalRiseM / riserCount;
    const treadCount = riserCount - 1;
    const actualTreadM = targetTreadM;
    const hasIntermediateLanding = totalRiseM > 3.66;
    const flight1Risers = hasIntermediateLanding ? Math.floor(riserCount / 2) : riserCount;
    const flight2Risers = riserCount - flight1Risers;
    const totalRunM = treadCount * actualTreadM + (hasIntermediateLanding ? landingDepthM : 0);
    const slopeRad = Math.atan2(actualRiserM, actualTreadM);
    const slopeDeg = (slopeRad * 180) / Math.PI;
    const blondelMm = (2 * actualRiserM + actualTreadM) * 1000;

    // IBC 2021 Section 1011 Checks
    const maxRiserMm = isRes ? 197 : 178;
    const minRiserMm = 102;
    const minTreadMm = isRes ? 254 : 279;
    const minWidthMm = isRes ? 914 : 1118;

    const checks = [
      {
        id: "IBC-1011.5.2-Riser",
        label: "Riser Height",
        actual: `${roundN(actualRiserM * 1000, 1)} mm`,
        limit: `${minRiserMm}–${maxRiserMm} mm`,
        pass: actualRiserM * 1000 >= minRiserMm - 0.5 && actualRiserM * 1000 <= maxRiserMm + 0.5,
      },
      {
        id: "IBC-1011.5.2-Tread",
        label: "Tread Depth",
        actual: `${roundN(actualTreadM * 1000, 1)} mm`,
        limit: `>= ${minTreadMm} mm`,
        pass: actualTreadM * 1000 >= minTreadMm - 0.5,
      },
      {
        id: "BLONDEL-ERGONOMIC",
        label: "Blondel Formula (2R+T)",
        actual: `${roundN(blondelMm, 1)} mm`,
        limit: "600–660 mm",
        pass: blondelMm >= 600 && blondelMm <= 660,
      },
      {
        id: "IBC-1011.2-Width",
        label: "Clear Egress Width",
        actual: `${roundN(widthM * 1000, 0)} mm`,
        limit: `>= ${minWidthMm} mm`,
        pass: widthM * 1000 >= minWidthMm - 1,
      },
      {
        id: "IBC-1014.2-Handrail",
        label: "Handrail Height",
        actual: `${roundN(handrailHeightM * 1000, 0)} mm`,
        limit: "864–965 mm",
        pass: handrailHeightM * 1000 >= 864 && handrailHeightM * 1000 <= 965,
      },
      {
        id: "IBC-1015.4-Baluster",
        label: "4-Inch Sphere Guard Gap",
        actual: `${roundN(balusterSpacingM * 1000, 0)} mm`,
        limit: "<= 102 mm",
        pass: balusterSpacingM * 1000 <= 102,
      },
    ];

    const passedCount = checks.filter((c) => c.pass).length;
    const compliant = passedCount === checks.length;
    const score = Math.round((passedCount / checks.length) * 100);

    // Optional Stream 1 Pure-Mojo WASM bridge
    let wasmResult = null;
    const wasmFn = wasmModule && (wasmModule.revit_build_stair_flight || wasmModule.flint_bim_build_stair_flight);
    if (typeof wasmFn === "function" && wasmModule._statePtr != null) {
      try {
        wasmResult = wasmFn(
          wasmModule._statePtr,
          spec.storey ?? 1,
          spec.originX ?? 0.2,
          spec.originY ?? 0.0,
          spec.originZ ?? -1.65,
          widthM,
          totalRiseM,
          actualTreadM,
          riserCount,
        );
      } catch (_err) {
        wasmResult = null;
      }
    }

    // Build real 3D BIM elements (treads, landing, stringers, guardrails) in JS fallback
    const ox = Number(spec.originX ?? 0.2);
    const oy = Number(spec.originY ?? 0.0);
    const oz = Number(spec.originZ ?? -1.65);
    const storey = Number(spec.storey ?? 1);
    const rgb = spec.rgb || [0.72, 0.56, 0.36];
    const elements = [];

    let curZ = oz;
    for (let i = 0; i < riserCount; i++) {
      const ty = oy + (i + 1) * actualRiserM;
      if (hasIntermediateLanding && i === flight1Risers) {
        elements.push(makeBimElement({
          name: `${spec.name} Intermediate Landing`,
          familyId: "stair_parametric",
          typeId: spec.id,
          storey, disc: 0, cls: 7, shape: 0, phase: 16, fire: spec.fireRatingMin ?? 120, load: 1,
          x0: ox, y0: ty - 0.18, z0: curZ, x1: ox + widthM, y1: ty, z1: curZ + landingDepthM,
          rgb, rough: 0.56, metal: 0.08,
        }));
        curZ += landingDepthM;
        continue;
      }
      elements.push(makeBimElement({
        name: `${spec.name} Tread #${i + 1}`,
        familyId: "stair_parametric",
        typeId: spec.id,
        storey, disc: 0, cls: 7, shape: 0, phase: 16, fire: spec.fireRatingMin ?? 120, load: 1,
        x0: ox, y0: ty - 0.06, z0: curZ, x1: ox + widthM, y1: ty, z1: curZ + actualTreadM + (spec.nosingM ?? 0.02),
        rgb, rough: 0.54, metal: 0.06,
      }));
      curZ += actualTreadM;
    }

    // Left & right steel stringers + top handrails (angled prisms)
    const runEndZ = curZ;
    for (const sideX of [ox + 0.04, ox + widthM - 0.04]) {
      const strA = [sideX, oy + 0.08, oz];
      const strB = [sideX, oy + totalRiseM - 0.06, runEndZ];
      elements.push(makeBimElement({
        name: `${spec.name} Stringer`,
        familyId: "stair_parametric",
        typeId: spec.id,
        storey, disc: 1, cls: 3, shape: 0, phase: 16, fire: 120, load: 1,
        x0: sideX - 0.04, y0: oy, z0: oz, x1: sideX + 0.04, y1: oy + totalRiseM, z1: runEndZ,
        rgb: [0.28, 0.34, 0.42], rough: 0.34, metal: 0.82,
        customMesh: buildOrientedPrismMesh(strA, strB, 0.08, 0.24),
      }));

      const railA = [sideX, oy + handrailHeightM, oz];
      const railB = [sideX, oy + totalRiseM + handrailHeightM, runEndZ];
      elements.push(makeBimElement({
        name: `${spec.name} Handrail`,
        familyId: "stair_parametric",
        typeId: spec.id,
        storey, disc: 0, cls: 7, shape: 0, phase: 18, fire: 60, load: 0,
        x0: sideX - 0.03, y0: oy + handrailHeightM, z0: oz,
        x1: sideX + 0.03, y1: oy + totalRiseM + handrailHeightM + 0.05, z1: runEndZ,
        rgb: [0.76, 0.80, 0.85], rough: 0.24, metal: 0.88,
        customMesh: buildOrientedPrismMesh(railA, railB, 0.05, 0.05),
      }));
    }

    const balusterCount = Math.ceil((Math.hypot(totalRunM, totalRiseM) / Math.max(0.05, balusterSpacingM))) * 2;

    return {
      presetId: spec.id,
      name: spec.name,
      compliant,
      score,
      checks,
      usedWasm: wasmResult != null,
      wasmResult,
      geometry: {
        riserCount,
        treadCount,
        flight1Risers,
        flight2Risers,
        actualRiserM: roundN(actualRiserM, 4),
        actualRiserMm: roundN(actualRiserM * 1000, 1),
        actualTreadM: roundN(actualTreadM, 4),
        actualTreadMm: roundN(actualTreadM * 1000, 1),
        totalRiseM: roundN(totalRiseM, 3),
        totalRunM: roundN(totalRunM, 3),
        widthM: roundN(widthM, 3),
        slopeDeg: roundN(slopeDeg, 2),
        blondelMm: roundN(blondelMm, 1),
        hasIntermediateLanding,
        landingDepthM: hasIntermediateLanding ? roundN(landingDepthM, 2) : 0,
        handrailHeightM: roundN(handrailHeightM, 3),
        railingHeightM: roundN(railingHeightM, 3),
        balusterCount,
      },
      elements,
      summary: `${spec.name}: ${riserCount}R × ${roundN(actualRiserM * 1000, 1)}mm / ${treadCount}T × ${roundN(actualTreadM * 1000, 1)}mm · Blondel ${roundN(blondelMm, 0)}mm · ${compliant ? "IBC PASS" : "CHECK CODE"}`,
    };
  }

  /**
   * Generates a parametric Toposolid site terrain grid with building-pad excavation/grading,
   * exact cut/fill earthwork volumes, contour bands, and WebGPU mesh + BIM elements.
   * Pairs with Stream 1's Mojo WASM `revit_solve_toposolid` when supplied.
   */
  function buildToposolidGrid(spec = {}, wasmModule = null) {
    const widthM = clamp(Number(spec.widthM ?? 48), 16, 200);
    const depthM = clamp(Number(spec.depthM ?? 40), 16, 200);
    const nx = clamp((spec.nx ?? 17) | 0, 5, 65);
    const nz = clamp((spec.nz ?? 15) | 0, 5, 65);
    const dx = widthM / (nx - 1);
    const dz = depthM / (nz - 1);
    const halfW = widthM * 0.5;
    const halfD = depthM * 0.5;

    const pad = {
      x0: Number(spec.pad?.x0 ?? -10.6),
      z0: Number(spec.pad?.z0 ?? -7.6),
      x1: Number(spec.pad?.x1 ?? 10.6),
      z1: Number(spec.pad?.z1 ?? 7.6),
      elev: Number(spec.pad?.elev ?? -0.18),
      slopeRatio: clamp(Number(spec.pad?.slopeRatio ?? 0.35), 0.1, 1.5), // rise / run for grading batter
    };

    const controlPoints = Array.isArray(spec.points) && spec.points.length
      ? spec.points
      : [
          { x: -22, z: -18, y: 1.85 },
          { x: 0, z: -18, y: 1.40 },
          { x: 22, z: -18, y: 0.75 },
          { x: -22, z: 0, y: 0.55 },
          { x: 22, z: 0, y: -0.35 },
          { x: -22, z: 18, y: -0.65 },
          { x: 0, z: 18, y: -0.95 },
          { x: 22, z: 18, y: -1.35 },
        ];

    // Optional Stream 1 Mojo WASM bridge
    let wasmResult = null;
    const wasmFn = wasmModule && (wasmModule.revit_solve_toposolid || wasmModule.flint_bim_solve_toposolid);
    if (typeof wasmFn === "function" && wasmModule._statePtr != null) {
      try {
        wasmResult = wasmFn(
          wasmModule._statePtr,
          widthM, depthM, nx, nz,
          pad.x0, pad.z0, pad.x1, pad.z1, pad.elev,
        );
      } catch (_err) {
        wasmResult = null;
      }
    }

    const totalPts = nx * nz;
    const existingHeights = new Float32Array(totalPts);
    const gradedHeights = new Float32Array(totalPts);

    function sampleExisting(x, z) {
      // Smooth inverse-distance-weighted interpolation over site survey control points
      let wSum = 0;
      let ySum = 0;
      for (const cp of controlPoints) {
        const d2 = (x - cp.x) * (x - cp.x) + (z - cp.z) * (z - cp.z);
        if (d2 < 1e-4) return cp.y;
        const w = 1.0 / (d2 + 12.0);
        wSum += w;
        ySum += w * cp.y;
      }
      const gentleRoll = Math.sin(x * 0.14) * Math.cos(z * 0.16) * 0.18;
      return (wSum > 0 ? ySum / wSum : 0) + gentleRoll;
    }

    let minY = Infinity;
    let maxY = -Infinity;
    for (let iz = 0; iz < nz; iz++) {
      const z = -halfD + iz * dz;
      for (let ix = 0; ix < nx; ix++) {
        const x = -halfW + ix * dx;
        const idx = iz * nx + ix;
        const exY = sampleExisting(x, z);
        existingHeights[idx] = exY;

        // Signed distance to rectangular building pad
        const ddx = Math.max(pad.x0 - x, 0, x - pad.x1);
        const ddz = Math.max(pad.z0 - z, 0, z - pad.z1);
        const distPad = Math.hypot(ddx, ddz);

        let grY = exY;
        if (distPad <= 1e-4) {
          grY = pad.elev;
        } else {
          const maxDelta = distPad * pad.slopeRatio;
          if (Math.abs(exY - pad.elev) > maxDelta) {
            grY = pad.elev + Math.sign(exY - pad.elev) * maxDelta;
          } else {
            // Smooth daylight blend over 3.5m transition apron
            const blend = clamp(distPad / 3.5, 0, 1);
            const smooth = blend * blend * (3 - 2 * blend);
            grY = pad.elev * (1 - smooth) + exY * smooth;
          }
        }
        gradedHeights[idx] = grY;
        if (grY < minY) minY = grY;
        if (grY > maxY) maxY = grY;
      }
    }

    // Exact cell-by-cell Cut/Fill volumes & max slope
    let cutVolM3 = 0;
    let fillVolM3 = 0;
    let maxSlopePct = 0;
    const cellArea = dx * dz;

    for (let iz = 0; iz < nz - 1; iz++) {
      for (let ix = 0; ix < nx - 1; ix++) {
        const i00 = iz * nx + ix;
        const i10 = i00 + 1;
        const i01 = i00 + nx;
        const i11 = i01 + 1;

        const d00 = gradedHeights[i00] - existingHeights[i00];
        const d10 = gradedHeights[i10] - existingHeights[i10];
        const d01 = gradedHeights[i01] - existingHeights[i01];
        const d11 = gradedHeights[i11] - existingHeights[i11];
        const avgDiff = (d00 + d10 + d01 + d11) * 0.25;
        if (avgDiff < 0) cutVolM3 += Math.abs(avgDiff) * cellArea;
        else fillVolM3 += avgDiff * cellArea;

        const sx = Math.abs(gradedHeights[i10] - gradedHeights[i00]) / dx;
        const sz = Math.abs(gradedHeights[i01] - gradedHeights[i00]) / dz;
        const slopePct = Math.hypot(sx, sz) * 100;
        if (slopePct > maxSlopePct) maxSlopePct = slopePct;
      }
    }

    // Build GPU-ready mesh buffers (positions, normals, vertex colors, indices)
    const positions = new Float32Array(totalPts * 3);
    const normals = new Float32Array(totalPts * 3);
    const colors = new Float32Array(totalPts * 3);
    const indices = new Uint32Array((nx - 1) * (nz - 1) * 6);

    for (let iz = 0; iz < nz; iz++) {
      const z = -halfD + iz * dz;
      for (let ix = 0; ix < nx; ix++) {
        const x = -halfW + ix * dx;
        const idx = iz * nx + ix;
        const y = gradedHeights[idx];
        positions[idx * 3 + 0] = x;
        positions[idx * 3 + 1] = y;
        positions[idx * 3 + 2] = z;

        const yL = gradedHeights[iz * nx + Math.max(0, ix - 1)];
        const yR = gradedHeights[iz * nx + Math.min(nx - 1, ix + 1)];
        const yD = gradedHeights[Math.max(0, iz - 1) * nx + ix];
        const yU = gradedHeights[Math.min(nz - 1, iz + 1) * nx + ix];
        const gx = (yR - yL) / (2 * dx);
        const gz = (yU - yD) / (2 * dz);
        const nl = Math.hypot(-gx, 1, -gz) || 1;
        normals[idx * 3 + 0] = -gx / nl;
        normals[idx * 3 + 1] = 1 / nl;
        normals[idx * 3 + 2] = -gz / nl;

        // Hypsometric + cut/fill tinting (gravel pad vs grass turf vs cut slope)
        const inPad = x >= pad.x0 && x <= pad.x1 && z >= pad.z0 && z <= pad.z1;
        if (inPad) {
          colors[idx * 3 + 0] = 0.56;
          colors[idx * 3 + 1] = 0.55;
          colors[idx * 3 + 2] = 0.52;
        } else {
          const t = clamp((y - minY) / Math.max(0.1, maxY - minY), 0, 1);
          colors[idx * 3 + 0] = 0.24 + t * 0.26;
          colors[idx * 3 + 1] = 0.44 + t * 0.22;
          colors[idx * 3 + 2] = 0.22 + t * 0.10;
        }
      }
    }

    let ii = 0;
    for (let iz = 0; iz < nz - 1; iz++) {
      for (let ix = 0; ix < nx - 1; ix++) {
        const i00 = iz * nx + ix;
        const i10 = i00 + 1;
        const i01 = i00 + nx;
        const i11 = i01 + 1;
        indices[ii++] = i00; indices[ii++] = i01; indices[ii++] = i10;
        indices[ii++] = i10; indices[ii++] = i01; indices[ii++] = i11;
      }
    }

    // Extract marching-squares contour segments at 0.5m intervals
    const contourInterval = Number(spec.contourIntervalM ?? 0.5);
    const contours = [];
    const startElev = Math.ceil(minY / contourInterval) * contourInterval;
    for (let elev = startElev; elev <= maxY; elev += contourInterval) {
      const segs = [];
      for (let iz = 0; iz < nz - 1; iz++) {
        const z0 = -halfD + iz * dz;
        const z1 = z0 + dz;
        for (let ix = 0; ix < nx - 1; ix++) {
          const x0 = -halfW + ix * dx;
          const x1 = x0 + dx;
          const v0 = gradedHeights[iz * nx + ix];
          const v1 = gradedHeights[iz * nx + ix + 1];
          const v2 = gradedHeights[(iz + 1) * nx + ix + 1];
          const v3 = gradedHeights[(iz + 1) * nx + ix];
          const pts = [];
          const interp = (a, b, xa, za, xb, zb) => {
            if ((a < elev && b >= elev) || (b < elev && a >= elev)) {
              const t = (elev - a) / (b - a || 1e-6);
              pts.push([roundN(xa + (xb - xa) * t, 2), roundN(za + (zb - za) * t, 2)]);
            }
          };
          interp(v0, v1, x0, z0, x1, z0);
          interp(v1, v2, x1, z0, x1, z1);
          interp(v2, v3, x1, z1, x0, z1);
          interp(v3, v0, x0, z1, x0, z0);
          if (pts.length >= 2) segs.push([pts[0], pts[1]]);
        }
      }
      if (segs.length) contours.push({ elevationM: roundN(elev, 2), segments: segs });
    }

    const padAreaM2 = Math.max(0, (pad.x1 - pad.x0) * (pad.z1 - pad.z0));
    const netVolM3 = fillVolM3 - cutVolM3;

    // Synthesize a single BIM Toposolid site element wrapping the custom mesh
    const siteElement = makeBimElement({
      name: "Site Toposolid (Graded)",
      familyId: "toposolid_site",
      typeId: "site_toposolid",
      storey: 0, disc: 0, cls: 11, shape: 0, phase: 1, fire: 0, load: 0,
      x0: -halfW, y0: minY - 0.8, z0: -halfD, x1: halfW, y1: maxY, z1: halfD,
      rgb: [0.32, 0.50, 0.28], rough: 0.92, metal: 0.0,
      vol: Math.max(10, cutVolM3 + fillVolM3),
      cost: roundN(cutVolM3 * 28 + fillVolM3 * 36, 2),
      carbonKg: roundN(cutVolM3 * 4.2 + fillVolM3 * 6.8, 2),
      customMesh: { positions, normals, colors, indices },
    });

    function renderContourSVG(svgW = 420, svgH = 300) {
      const padPx = 28;
      const sx = (x) => padPx + ((x + halfW) / widthM) * (svgW - padPx * 2);
      const sz = (z) => padPx + ((z + halfD) / depthM) * (svgH - padPx * 2);
      const lines = contours.map((c) => {
        const major = Math.abs(c.elevationM % 1.0) < 0.01;
        const d = c.segments.map((s) => `M${sx(s[0][0]).toFixed(1)},${sz(s[0][1]).toFixed(1)}L${sx(s[1][0]).toFixed(1)},${sz(s[1][1]).toFixed(1)}`).join("");
        return `<path d="${d}" stroke="${major ? "#34d399" : "#38bdf8"}" stroke-width="${major ? 1.4 : 0.8}" opacity="${major ? 0.9 : 0.55}" fill="none"/>`;
      }).join("");
      const px0 = sx(pad.x0), pz0 = sz(pad.z0), pw = sx(pad.x1) - px0, ph = sz(pad.z1) - pz0;
      return (
        `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" style="background:#0b111c;font-family:ui-monospace,monospace;border-radius:8px;">` +
        `<rect width="${svgW}" height="${svgH}" fill="#0b111c"/>` +
        lines +
        `<rect x="${px0.toFixed(1)}" y="${pz0.toFixed(1)}" width="${pw.toFixed(1)}" height="${ph.toFixed(1)}" fill="rgba(251,191,36,0.16)" stroke="#fbbf24" stroke-width="1.4" stroke-dasharray="4,3"/>` +
        `<text x="${(px0 + pw * 0.5).toFixed(1)}" y="${(pz0 + ph * 0.5 + 3).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#fbbf24">BUILDING PAD (${pad.elev.toFixed(2)}m)</text>` +
        `<text x="12" y="18" font-size="10.5" font-weight="700" fill="#f8fafc">TOPOSOLID GRADING CONTOURS (${contourInterval}m)</text>` +
        `<text x="12" y="${svgH - 10}" font-size="9.5" fill="#94a3b8">Cut: ${roundN(cutVolM3, 1)} m³ · Fill: ${roundN(fillVolM3, 1)} m³ · Net: ${netVolM3 >= 0 ? "+" : ""}${roundN(netVolM3, 1)} m³ · Max Slope: ${roundN(maxSlopePct, 1)}%</text>` +
        `</svg>`
      );
    }

    return {
      widthM,
      depthM,
      nx,
      nz,
      pad,
      usedWasm: wasmResult != null,
      wasmResult,
      existingHeights,
      gradedHeights,
      minElevationM: roundN(minY, 3),
      maxElevationM: roundN(maxY, 3),
      cutVolM3: roundN(cutVolM3, 2),
      fillVolM3: roundN(fillVolM3, 2),
      netVolM3: roundN(netVolM3, 2),
      padAreaM2: roundN(padAreaM2, 2),
      maxSlopePct: roundN(maxSlopePct, 2),
      earthworkCostUsd: roundN(cutVolM3 * 28 + fillVolM3 * 36, 2),
      contours,
      mesh: { positions, normals, colors, indices },
      elements: [siteElement],
      renderContourSVG,
    };
  }

  // =========================================================================
  // 3. v9 — PARAMETRIC CUSTOM 3D FAMILY EDITOR WITH SAFE FORMULA ENGINE
  // =========================================================================

  class FormulaError extends Error {
    constructor(message) {
      super(message);
      this.name = "FormulaError";
    }
  }

  const FORBIDDEN_IDENTIFIERS = new Set([
    "__proto__", "constructor", "prototype", "window", "global", "globalThis",
    "self", "process", "require", "module", "exports", "eval", "Function",
    "fetch", "XMLHttpRequest", "document", "alert", "import", "return", "this",
  ]);

  const FORMULA_CONSTANTS = Object.freeze({
    PI: Math.PI,
    E: Math.E,
    TAU: Math.PI * 2,
  });

  const FORMULA_FUNCTIONS = Object.freeze({
    min: (...args) => {
      if (args.length < 1) throw new FormulaError("min() requires at least 1 argument");
      return Math.min(...args);
    },
    max: (...args) => {
      if (args.length < 1) throw new FormulaError("max() requires at least 1 argument");
      return Math.max(...args);
    },
    floor: (x) => Math.floor(x),
    ceil: (x) => Math.ceil(x),
    round: (x, d) => (d == null ? Math.round(x) : roundN(x, clamp(d | 0, 0, 8))),
    sqrt: (x) => {
      if (x < 0) throw new FormulaError(`sqrt() domain error: ${x}`);
      return Math.sqrt(x);
    },
    sin: (x) => Math.sin(x),
    cos: (x) => Math.cos(x),
    tan: (x) => Math.tan(x),
    abs: (x) => Math.abs(x),
    pow: (a, b) => Math.pow(a, b),
    log: (x) => {
      if (x <= 0) throw new FormulaError(`log() domain error: ${x}`);
      return Math.log(x);
    },
    exp: (x) => Math.exp(x),
    clamp: (v, lo, hi) => clamp(v, lo, hi),
    deg2rad: (d) => (d * Math.PI) / 180,
    rad2deg: (r) => (r * 180) / Math.PI,
  });

  function tokenizeFormula(expr) {
    if (typeof expr !== "string") throw new FormulaError("Formula must be a string");
    const s = expr.trim();
    if (!s) throw new FormulaError("Formula expression is empty");
    if (s.length > 512) throw new FormulaError("Formula exceeds maximum length (512 chars)");

    const tokens = [];
    let i = 0;
    const n = s.length;

    while (i < n) {
      const ch = s[i];
      if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n") {
        i++;
        continue;
      }

      // Numeric literal (digits, optional decimal, optional scientific exponent)
      if ((ch >= "0" && ch <= "9") || (ch === "." && i + 1 < n && s[i + 1] >= "0" && s[i + 1] <= "9")) {
        const start = i;
        let hasDot = false;
        while (i < n && ((s[i] >= "0" && s[i] <= "9") || (s[i] === "." && !hasDot))) {
          if (s[i] === ".") hasDot = true;
          i++;
        }
        if (i < n && (s[i] === "e" || s[i] === "E")) {
          i++;
          if (i < n && (s[i] === "+" || s[i] === "-")) i++;
          const expStart = i;
          while (i < n && s[i] >= "0" && s[i] <= "9") i++;
          if (i === expStart) throw new FormulaError(`Malformed exponent in number at index ${start}`);
        }
        if (i < n && /[A-Za-z_.]/.test(s[i])) {
          throw new FormulaError(`Unexpected character '${s[i]}' after number at index ${i}`);
        }
        const val = Number(s.slice(start, i));
        if (!Number.isFinite(val)) throw new FormulaError(`Invalid numeric literal at index ${start}`);
        tokens.push({ type: "NUM", value: val, pos: start });
        continue;
      }

      // Identifier (parameter name, constant, or whitelisted function)
      if ((ch >= "A" && ch <= "Z") || (ch >= "a" && ch <= "z") || ch === "_") {
        const start = i;
        while (i < n && /[A-Za-z0-9_]/.test(s[i])) i++;
        const name = s.slice(start, i);
        if (FORBIDDEN_IDENTIFIERS.has(name)) {
          throw new FormulaError(`Forbidden identifier '${name}' in formula`);
        }
        // Strictly reject property access like `foo.bar`
        if (i < n && s[i] === ".") {
          throw new FormulaError(`Property access '${name}.' is not permitted in safe formulas`);
        }
        tokens.push({ type: "IDENT", value: name, pos: start });
        continue;
      }

      // Permitted single-char operators and punctuation
      if ("+-*/^%(),".includes(ch)) {
        tokens.push({ type: "OP", value: ch, pos: i });
        i++;
        continue;
      }

      throw new FormulaError(`Disallowed character '${ch}' at position ${i}`);
    }

    if (tokens.length > 256) throw new FormulaError("Formula exceeds maximum token limit (256)");
    tokens.push({ type: "EOF", value: "", pos: n });
    return tokens;
  }

  /**
   * Safe zero-eval() recursive-descent mathematical formula evaluator.
   * Grammar:
   *   Expr   := Add
   *   Add    := Mul ( ('+' | '-') Mul )*
   *   Mul    := Unary ( ('*' | '/' | '%') Unary )*
   *   Unary  := ('+' | '-') Unary | Pow
   *   Pow    := Primary ( '^' Unary )?       // right-associative; -2^2 = -(2^2)
   *   Primary:= NUM | IDENT '(' ArgList? ')' | IDENT | '(' Expr ')'
   */
  function evalFormula(expr, params = {}) {
    const tokens = tokenizeFormula(expr);
    let pos = 0;
    let depth = 0;
    const MAX_DEPTH = 64;

    const safeParams = Object.create(null);
    if (params && typeof params === "object") {
      for (const key of Object.keys(params)) {
        if (!FORBIDDEN_IDENTIFIERS.has(key) && /^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) {
          const num = Number(params[key]);
          if (Number.isFinite(num)) safeParams[key] = num;
        }
      }
    }

    function peek() { return tokens[pos]; }
    function consume() { return tokens[pos++]; }

    function enter() {
      depth++;
      if (depth > MAX_DEPTH) throw new FormulaError("Formula recursion depth limit exceeded");
    }
    function leave() { depth--; }

    function parseAdd() {
      enter();
      let left = parseMul();
      while (peek().type === "OP" && (peek().value === "+" || peek().value === "-")) {
        const op = consume().value;
        const right = parseMul();
        left = op === "+" ? left + right : left - right;
      }
      leave();
      return left;
    }

    function parseMul() {
      enter();
      let left = parseUnary();
      while (peek().type === "OP" && (peek().value === "*" || peek().value === "/" || peek().value === "%")) {
        const op = consume().value;
        const right = parseUnary();
        if ((op === "/" || op === "%") && Math.abs(right) < 1e-12) {
          throw new FormulaError("Division by zero in formula");
        }
        left = op === "*" ? left * right : op === "/" ? left / right : left % right;
      }
      leave();
      return left;
    }

    function parseUnary() {
      enter();
      if (peek().type === "OP" && (peek().value === "+" || peek().value === "-")) {
        const op = consume().value;
        const val = parseUnary();
        leave();
        return op === "-" ? -val : val;
      }
      const res = parsePow();
      leave();
      return res;
    }

    function parsePow() {
      enter();
      const base = parsePrimary();
      if (peek().type === "OP" && peek().value === "^") {
        consume();
        const exp = parseUnary(); // right-associative
        const res = Math.pow(base, exp);
        if (!Number.isFinite(res)) throw new FormulaError(`Invalid exponentiation result: ${base}^${exp}`);
        leave();
        return res;
      }
      leave();
      return base;
    }

    function parsePrimary() {
      enter();
      const tok = peek();

      if (tok.type === "NUM") {
        consume();
        leave();
        return tok.value;
      }

      if (tok.type === "IDENT") {
        consume();
        // Function call
        if (peek().type === "OP" && peek().value === "(") {
          const fnName = tok.value.toLowerCase();
          if (!Object.prototype.hasOwnProperty.call(FORMULA_FUNCTIONS, fnName)) {
            throw new FormulaError(`Unknown or disallowed function '${tok.value}()'`);
          }
          consume(); // '('
          const args = [];
          if (!(peek().type === "OP" && peek().value === ")")) {
            args.push(parseAdd());
            while (peek().type === "OP" && peek().value === ",") {
              consume();
              args.push(parseAdd());
            }
          }
          if (!(peek().type === "OP" && peek().value === ")")) {
            throw new FormulaError(`Expected ')' after arguments to '${tok.value}()'`);
          }
          consume(); // ')'
          const out = FORMULA_FUNCTIONS[fnName](...args);
          if (!Number.isFinite(out)) throw new FormulaError(`Function '${tok.value}()' returned non-finite value`);
          leave();
          return out;
        }

        // Parameter or constant lookup
        if (Object.prototype.hasOwnProperty.call(safeParams, tok.value)) {
          leave();
          return safeParams[tok.value];
        }
        // Case-insensitive parameter fallback
        const lower = tok.value.toLowerCase();
        for (const k of Object.keys(safeParams)) {
          if (k.toLowerCase() === lower) {
            leave();
            return safeParams[k];
          }
        }
        if (Object.prototype.hasOwnProperty.call(FORMULA_CONSTANTS, tok.value.toUpperCase())) {
          leave();
          return FORMULA_CONSTANTS[tok.value.toUpperCase()];
        }
        throw new FormulaError(`Unknown parameter '${tok.value}'`);
      }

      if (tok.type === "OP" && tok.value === "(") {
        consume();
        const val = parseAdd();
        if (!(peek().type === "OP" && peek().value === ")")) {
          throw new FormulaError("Unclosed '(' in formula");
        }
        consume();
        leave();
        return val;
      }

      throw new FormulaError(`Unexpected token '${tok.value || tok.type}' at position ${tok.pos}`);
    }

    const result = parseAdd();
    if (peek().type !== "EOF") {
      throw new FormulaError(`Unexpected trailing token '${peek().value}' at position ${peek().pos}`);
    }
    if (!Number.isFinite(result)) {
      throw new FormulaError("Formula evaluated to a non-finite number");
    }
    return result;
  }

  // -------------------------------------------------------------------------
  // 5 Rich Parametric 3D Custom Families
  // -------------------------------------------------------------------------

  const CUSTOM_FAMILY_TEMPLATES = {
    pratt_truss: {
      id: "pratt_truss",
      name: "Structural Steel Pratt Roof Truss",
      category: "Structural Framing",
      description: "Long-span welded HSS steel Pratt roof truss with parametric span, depth ratio, and web triangulation.",
      params: [
        { name: "Span", label: "Clear Span", value: 12.0, min: 4.0, max: 30.0, step: 0.5, unit: "m" },
        { name: "ChordWidth", label: "Chord Width", value: 0.24, min: 0.12, max: 0.50, step: 0.02, unit: "m" },
        { name: "ChordDepth", label: "Chord Depth", value: 0.22, min: 0.12, max: 0.45, step: 0.02, unit: "m" },
        { name: "DepthRatio", label: "Depth / Span Ratio", value: 0.14, min: 0.08, max: 0.28, step: 0.01, unit: "x" },
      ],
      formulas: [
        { name: "Height", expr: "Span * DepthRatio", unit: "m" },
        { name: "BayCount", expr: "max(4, floor(Span / 1.6))", unit: "bays" },
        { name: "BayWidth", expr: "Span / BayCount", unit: "m" },
        { name: "Diagonal", expr: "sqrt((Span / BayCount)^2 + Height^2)", unit: "m" },
        { name: "TotalSteelLen", expr: "Span * 2 + (BayCount + 1) * Height + BayCount * Diagonal", unit: "m" },
      ],
      buildElements(v, origin, storey) {
        const [ox, oy, oz] = origin;
        const span = v.Span;
        const h = v.Height;
        const cw = v.ChordWidth;
        const cd = v.ChordDepth;
        const bays = Math.max(4, Math.round(v.BayCount));
        const bw = span / bays;
        const xStart = ox - span * 0.5;
        const steelRgb = [0.26, 0.36, 0.48];
        const webRgb = [0.34, 0.46, 0.58];
        const elems = [];

        // Bottom Chord
        elems.push(makeBimElement({
          name: "Pratt Truss Bottom Chord",
          familyId: "pratt_truss", typeId: "beam_w18x50",
          storey, disc: 1, cls: 3, shape: 4, phase: 8, fire: 120, load: 1,
          x0: xStart, y0: oy, z0: oz - cw * 0.5,
          x1: xStart + span, y1: oy + cd, z1: oz + cw * 0.5,
          rgb: steelRgb, rough: 0.32, metal: 0.86,
        }));
        // Top Chord
        elems.push(makeBimElement({
          name: "Pratt Truss Top Chord",
          familyId: "pratt_truss", typeId: "beam_w18x50",
          storey, disc: 1, cls: 3, shape: 4, phase: 8, fire: 120, load: 1,
          x0: xStart, y0: oy + h - cd, z0: oz - cw * 0.5,
          x1: xStart + span, y1: oy + h, z1: oz + cw * 0.5,
          rgb: steelRgb, rough: 0.32, metal: 0.86,
        }));

        // Vertical web posts
        const webW = Math.max(0.08, cw * 0.55);
        for (let i = 0; i <= bays; i++) {
          const vx = xStart + i * bw;
          elems.push(makeBimElement({
            name: `Pratt Vertical #${i + 1}`,
            familyId: "pratt_truss", typeId: "col_w14x90",
            storey, disc: 1, cls: 2, shape: 0, phase: 8, fire: 120, load: 1,
            x0: vx - webW * 0.5, y0: oy + cd * 0.5, z0: oz - webW * 0.5,
            x1: vx + webW * 0.5, y1: oy + h - cd * 0.5, z1: oz + webW * 0.5,
            rgb: webRgb, rough: 0.35, metal: 0.84,
          }));
        }

        // Diagonal tension web members (Pratt pattern: sloping down toward mid-span)
        const midBay = bays * 0.5;
        for (let i = 0; i < bays; i++) {
          const xL = xStart + i * bw;
          const xR = xL + bw;
          const leftHalf = (i + 0.5) < midBay;
          const a = leftHalf ? [xL, oy + h - cd * 0.5, oz] : [xL, oy + cd * 0.5, oz];
          const b = leftHalf ? [xR, oy + cd * 0.5, oz] : [xR, oy + h - cd * 0.5, oz];
          const diagThick = Math.max(0.07, cw * 0.45);
          elems.push(makeBimElement({
            name: `Pratt Diagonal #${i + 1}`,
            familyId: "pratt_truss", typeId: "beam_w18x50",
            storey, disc: 1, cls: 3, shape: 0, phase: 8, fire: 120, load: 1,
            x0: xL, y0: oy + cd * 0.5, z0: oz - diagThick * 0.5,
            x1: xR, y1: oy + h - cd * 0.5, z1: oz + diagThick * 0.5,
            rgb: [0.42, 0.56, 0.70], rough: 0.34, metal: 0.85,
            vol: v.Diagonal * diagThick * diagThick,
            len: v.Diagonal,
            customMesh: buildOrientedPrismMesh(a, b, diagThick, diagThick),
          }));
        }
        return elems;
      },
    },

    brise_soleil: {
      id: "brise_soleil",
      name: "Parametric Sun-Shading Louver Frame",
      category: "Facade & Shading",
      description: "Extruded aluminum brise-soleil shading cassette with tilt-controlled solar louver blades.",
      params: [
        { name: "Width", label: "Frame Width", value: 5.6, min: 1.2, max: 14.0, step: 0.2, unit: "m" },
        { name: "Height", label: "Frame Height", value: 3.2, min: 1.0, max: 6.0, step: 0.2, unit: "m" },
        { name: "Depth", label: "Blade Depth", value: 0.42, min: 0.18, max: 1.10, step: 0.02, unit: "m" },
        { name: "TiltDeg", label: "Blade Tilt Angle", value: 30, min: 0, max: 75, step: 5, unit: "deg" },
      ],
      formulas: [
        { name: "BladeCount", expr: "max(3, floor(Height / 0.35))", unit: "blades" },
        { name: "BladePitch", expr: "Height / BladeCount", unit: "m" },
        { name: "ProjectedDepth", expr: "Depth * cos(TiltDeg * PI / 180)", unit: "m" },
        { name: "BladeDrop", expr: "Depth * sin(TiltDeg * PI / 180)", unit: "m" },
        { name: "ShadingCoeff", expr: "round(min(0.95, (ProjectedDepth + BladeDrop * 0.5) / max(0.1, BladePitch)), 2)", unit: "SC" },
      ],
      buildElements(v, origin, storey) {
        const [ox, oy, oz] = origin;
        const w = v.Width;
        const h = v.Height;
        const d = v.Depth;
        const count = Math.max(3, Math.round(v.BladeCount));
        const pitch = h / count;
        const tiltRad = (v.TiltDeg * Math.PI) / 180;
        const frameRgb = [0.22, 0.25, 0.30];
        const bladeRgb = [0.80, 0.56, 0.34];
        const elems = [];

        // Left & right structural outrigger mullions
        for (const sx of [ox - w * 0.5, ox + w * 0.5 - 0.08]) {
          elems.push(makeBimElement({
            name: "Brise-Soleil Side Mullion",
            familyId: "brise_soleil", typeId: "wall_curtain",
            storey, disc: 0, cls: 4, shape: 0, phase: 18, fire: 60, load: 0,
            x0: sx, y0: oy, z0: oz, x1: sx + 0.08, y1: oy + h, z1: oz + d,
            rgb: frameRgb, rough: 0.32, metal: 0.84,
          }));
        }

        // Angled horizontal louver blades
        const dzProj = Math.max(0.06, d * Math.cos(tiltRad));
        const dyProj = Math.max(0.04, d * Math.sin(tiltRad));
        for (let i = 0; i < count; i++) {
          const by = oy + (i + 0.5) * pitch;
          const a = [ox - w * 0.5 + 0.08, by + dyProj * 0.5, oz + 0.02];
          const b = [ox + w * 0.5 - 0.08, by + dyProj * 0.5, oz + 0.02];
          elems.push(makeBimElement({
            name: `Solar Louver Blade #${i + 1}`,
            familyId: "brise_soleil", typeId: "wall_curtain",
            storey, disc: 0, cls: 4, shape: 0, phase: 18, fire: 60, load: 0,
            x0: ox - w * 0.5 + 0.08, y0: by - dyProj * 0.5, z0: oz + 0.02,
            x1: ox + w * 0.5 - 0.08, y1: by + dyProj * 0.5, z1: oz + 0.02 + dzProj,
            rgb: bladeRgb, rough: 0.28, metal: 0.78,
            vol: (w - 0.16) * d * 0.035,
            customMesh: buildOrientedPrismMesh(a, b, 0.035, d),
          }));
        }
        return elems;
      },
    },

    conf_table: {
      id: "conf_table",
      name: "Parametric Architectural Conference Table",
      category: "Interior Furniture",
      description: "Executive walnut & brushed-steel conference table with automatic leg bays and seating layout.",
      params: [
        { name: "Length", label: "Table Length", value: 4.5, min: 1.8, max: 9.0, step: 0.3, unit: "m" },
        { name: "Width", label: "Table Width", value: 1.5, min: 0.9, max: 2.4, step: 0.1, unit: "m" },
        { name: "Height", label: "Table Height", value: 0.75, min: 0.68, max: 1.10, step: 0.02, unit: "m" },
      ],
      formulas: [
        { name: "SeatCount", expr: "floor(Length / 0.75) * 2", unit: "seats" },
        { name: "LegCount", expr: "max(2, ceil(Length / 2.2))", unit: "legs" },
        { name: "SurfaceArea", expr: "round(Length * Width, 2)", unit: "m²" },
        { name: "SeatPitch", expr: "Length / max(1, SeatCount / 2)", unit: "m" },
      ],
      buildElements(v, origin, storey) {
        const [ox, oy, oz] = origin;
        const L = v.Length;
        const W = v.Width;
        const H = v.Height;
        const legs = Math.max(2, Math.round(v.LegCount));
        const seatsPerSide = Math.max(1, Math.round(v.SeatCount / 2));
        const elems = [];

        // Chamfered architectural walnut slab top
        elems.push(makeBimElement({
          name: "Conference Tabletop (Walnut)",
          familyId: "conf_table", typeId: "furn_conf_table",
          storey, disc: 0, cls: 13, shape: 0, phase: 22, fire: 60, load: 0,
          x0: ox - L * 0.5, y0: oy + H - 0.055, z0: oz - W * 0.5,
          x1: ox + L * 0.5, y1: oy + H, z1: oz + W * 0.5,
          rgb: [0.46, 0.30, 0.18], rough: 0.42, metal: 0.04,
        }));

        // Recessed brushed-aluminum power/data trough
        elems.push(makeBimElement({
          name: "Power/Data Cable Trough",
          familyId: "conf_table", typeId: "furn_conf_table",
          storey, disc: 4, cls: 10, shape: 0, phase: 22, fire: 60, load: 0,
          x0: ox - L * 0.38, y0: oy + H - 0.075, z0: oz - 0.09,
          x1: ox + L * 0.38, y1: oy + H + 0.004, z1: oz + 0.09,
          rgb: [0.68, 0.72, 0.76], rough: 0.26, metal: 0.82,
        }));

        // Architectural pedestal legs
        const legSpan = Math.max(0.6, L - 0.9);
        for (let i = 0; i < legs; i++) {
          const lx = legs === 1 ? ox : ox - legSpan * 0.5 + (i / (legs - 1)) * legSpan;
          elems.push(makeBimElement({
            name: `Table Pedestal Leg #${i + 1}`,
            familyId: "conf_table", typeId: "furn_conf_table",
            storey, disc: 0, cls: 13, shape: 0, phase: 22, fire: 60, load: 0,
            x0: lx - 0.06, y0: oy, z0: oz - W * 0.34,
            x1: lx + 0.06, y1: oy + H - 0.055, z1: oz + W * 0.34,
            rgb: [0.22, 0.25, 0.30], rough: 0.32, metal: 0.85,
          }));
        }

        // Symmetrical conference chairs
        const seatStep = L / seatsPerSide;
        let idx = 1;
        for (const side of [-1, 1]) {
          for (let i = 0; i < seatsPerSide; i++) {
            const cx = ox - L * 0.5 + (i + 0.5) * seatStep;
            const cz = oz + side * (W * 0.5 + 0.32);
            elems.push(makeBimElement({
              name: `Conference Chair #${idx++}`,
              familyId: "conf_table", typeId: "furn_chair",
              storey, disc: 0, cls: 13, shape: 0, phase: 23, fire: 60, load: 0,
              x0: cx - 0.24, y0: oy, z0: cz - 0.24,
              x1: cx + 0.24, y1: oy + 0.86, z1: cz + 0.24,
              rgb: [0.26, 0.34, 0.44], rough: 0.65, metal: 0.15,
            }));
          }
        }
        return elems;
      },
    },

    ahu_skid: {
      id: "ahu_skid",
      name: "Modular Rooftop Mechanical Skid",
      category: "MEP Equipment",
      description: "Pre-packaged rooftop HVAC AHU & modular chiller skid with isolation curb, fans, and CW headers.",
      params: [
        { name: "Length", label: "Skid Length", value: 6.6, min: 2.4, max: 14.0, step: 0.4, unit: "m" },
        { name: "Width", label: "Skid Width", value: 2.6, min: 1.5, max: 4.8, step: 0.2, unit: "m" },
        { name: "Height", label: "Unit Height", value: 2.2, min: 1.4, max: 3.6, step: 0.1, unit: "m" },
      ],
      formulas: [
        { name: "ChillerCount", expr: "max(1, floor(Length / 2.2))", unit: "units" },
        { name: "ModuleLen", expr: "(Length - 0.4) / ChillerCount", unit: "m" },
        { name: "CoolingTons", expr: "ChillerCount * 45 + floor(Width * 8)", unit: "TR" },
        { name: "AirflowCfm", expr: "CoolingTons * 400", unit: "CFM" },
        { name: "OperatingWeightKg", expr: "round(Length * Width * 340 + ChillerCount * 820)", unit: "kg" },
      ],
      buildElements(v, origin, storey) {
        const [ox, oy, oz] = origin;
        const L = v.Length;
        const W = v.Width;
        const H = v.Height;
        const count = Math.max(1, Math.round(v.ChillerCount));
        const modLen = (L - 0.4) / count;
        const elems = [];

        // Structural steel vibration-isolation base skid
        elems.push(makeBimElement({
          name: "AHU Structural Isolation Skid",
          familyId: "ahu_skid", typeId: "mep_ahu_skid",
          storey, disc: 1, cls: 3, shape: 0, phase: 20, fire: 120, load: 1,
          x0: ox - L * 0.5, y0: oy, z0: oz - W * 0.5,
          x1: ox + L * 0.5, y1: oy + 0.26, z1: oz + W * 0.5,
          rgb: [0.30, 0.34, 0.38], rough: 0.42, metal: 0.80,
        }));

        // Modular chiller/AHU cabinets + top condenser fan drums
        for (let i = 0; i < count; i++) {
          const mx0 = ox - (L - 0.4) * 0.5 + i * modLen + 0.08;
          const mx1 = mx0 + modLen - 0.16;
          elems.push(makeBimElement({
            name: `Modular Chiller Unit #${i + 1}`,
            familyId: "ahu_skid", typeId: "mep_ahu_skid",
            storey, disc: 2, cls: 13, shape: 0, phase: 21, fire: 60, load: 0,
            x0: mx0, y0: oy + 0.26, z0: oz - W * 0.44,
            x1: mx1, y1: oy + H - 0.32, z1: oz + W * 0.44,
            rgb: [0.40, 0.56, 0.68], rough: 0.38, metal: 0.62,
          }));
          const fx = (mx0 + mx1) * 0.5;
          const fr = Math.min(0.45, (mx1 - mx0) * 0.32, W * 0.28);
          elems.push(makeBimElement({
            name: `Condenser Fan Shroud #${i + 1}`,
            familyId: "ahu_skid", typeId: "mep_ahu_skid",
            storey, disc: 2, cls: 13, shape: 1, phase: 21, fire: 60, load: 0,
            x0: fx - fr, y0: oy + H - 0.32, z0: oz - fr,
            x1: fx + fr, y1: oy + H, z1: oz + fr,
            rgb: [0.24, 0.28, 0.34], rough: 0.36, metal: 0.78,
          }));
        }

        // Main Supply Duct Plenum & Chilled Water Manifold Pipe
        elems.push(makeBimElement({
          name: "AHU Supply Duct Header",
          familyId: "ahu_skid", typeId: "duct_hvac_600",
          storey, disc: 2, cls: 8, shape: 0, phase: 21, fire: 60, load: 0,
          x0: ox - L * 0.46, y0: oy + 0.55, z0: oz + W * 0.44,
          x1: ox + L * 0.46, y1: oy + 1.15, z1: oz + W * 0.44 + 0.48,
          rgb: [0.18, 0.64, 0.94], rough: 0.34, metal: 0.74,
        }));
        elems.push(makeBimElement({
          name: "Chilled-Water Manifold Pipe",
          familyId: "ahu_skid", typeId: "pipe_cw_200",
          storey, disc: 3, cls: 9, shape: 2, phase: 21, fire: 60, load: 0,
          x0: ox - L * 0.48, y0: oy + 0.45, z0: oz - W * 0.56,
          x1: ox + L * 0.48, y1: oy + 0.69, z1: oz - W * 0.32,
          rgb: [0.10, 0.78, 0.68], rough: 0.28, metal: 0.72,
        }));
        return elems;
      },
    },

    canopy_pergola: {
      id: "canopy_pergola",
      name: "Entrance Steel & Timber Canopy",
      category: "Architectural Canopy",
      description: "Welcoming lobby entrance pergola combining steel HSS columns, glulam rafters, and glass skylight.",
      params: [
        { name: "Width", label: "Canopy Width", value: 6.4, min: 2.4, max: 16.0, step: 0.4, unit: "m" },
        { name: "Depth", label: "Projection Depth", value: 3.2, min: 1.5, max: 6.0, step: 0.2, unit: "m" },
        { name: "ClearHeight", label: "Clear Headroom", value: 3.4, min: 2.6, max: 5.2, step: 0.1, unit: "m" },
      ],
      formulas: [
        { name: "RafterCount", expr: "max(4, floor(Width / 0.8))", unit: "rafters" },
        { name: "RafterSpacing", expr: "Width / max(1, RafterCount - 1)", unit: "m" },
        { name: "PostCount", expr: "max(2, ceil(Width / 4.2) + 1)", unit: "posts" },
        { name: "CanopyAreaM2", expr: "round(Width * Depth, 2)", unit: "m²" },
      ],
      buildElements(v, origin, storey) {
        const [ox, oy, oz] = origin;
        const W = v.Width;
        const D = v.Depth;
        const H = v.ClearHeight;
        const rafters = Math.max(4, Math.round(v.RafterCount));
        const posts = Math.max(2, Math.round(v.PostCount));
        const elems = [];

        // Front HSS circular steel support columns
        for (let i = 0; i < posts; i++) {
          const px = ox - W * 0.5 + 0.22 + (i / (posts - 1)) * (W - 0.44);
          elems.push(makeBimElement({
            name: `Canopy HSS Column #${i + 1}`,
            familyId: "canopy_pergola", typeId: "col_w14x90",
            storey, disc: 1, cls: 2, shape: 1, phase: 20, fire: 120, load: 1,
            x0: px - 0.10, y0: oy, z0: oz + D - 0.26,
            x1: px + 0.10, y1: oy + H, z1: oz + D - 0.06,
            rgb: [0.24, 0.29, 0.36], rough: 0.30, metal: 0.86,
          }));
        }

        // Front & back steel fascia beams
        for (const fz of [oz, oz + D - 0.24]) {
          elems.push(makeBimElement({
            name: "Canopy Steel Fascia Beam",
            familyId: "canopy_pergola", typeId: "beam_w18x50",
            storey, disc: 1, cls: 3, shape: 4, phase: 20, fire: 120, load: 1,
            x0: ox - W * 0.5, y0: oy + H - 0.24, z0: fz,
            x1: ox + W * 0.5, y1: oy + H + 0.04, z1: fz + 0.24,
            rgb: [0.24, 0.29, 0.36], rough: 0.32, metal: 0.85,
          }));
        }

        // Glulam timber pergola rafters
        const step = W / Math.max(1, rafters - 1);
        for (let i = 0; i < rafters; i++) {
          const rx = ox - W * 0.5 + i * step;
          elems.push(makeBimElement({
            name: `Glulam Timber Rafter #${i + 1}`,
            familyId: "canopy_pergola", typeId: "roof_glulam",
            storey, disc: 0, cls: 12, shape: 0, phase: 21, fire: 60, load: 0,
            x0: rx - 0.045, y0: oy + H - 0.16, z0: oz,
            x1: rx + 0.045, y1: oy + H + 0.08, z1: oz + D,
            rgb: [0.76, 0.56, 0.34], rough: 0.54, metal: 0.0,
          }));
        }

        // Laminated skylight glass canopy roof
        elems.push(makeBimElement({
          name: "Laminated Canopy Glass Roof",
          familyId: "canopy_pergola", typeId: "wall_curtain",
          storey, disc: 0, cls: 12, shape: 0, phase: 22, fire: 60, load: 0,
          x0: ox - W * 0.5, y0: oy + H + 0.08, z0: oz,
          x1: ox + W * 0.5, y1: oy + H + 0.12, z1: oz + D,
          rgb: [0.50, 0.78, 0.94], alpha: 0.36, rough: 0.08, metal: 0.16,
        }));
        return elems;
      },
    },
  };

  /**
   * Live Parametric Custom 3D Family Editor:
   * Manages input parameters, dependent formula evaluation (zero-eval), SVG preview,
   * and 3D BIM scene instantiation.
   */
  class CustomFamilyEditor {
    constructor(templateId = "pratt_truss", options = {}) {
      this.options = options || {};
      this.params = {};
      this.formulas = [];
      this.templateId = null;
      this.lastEval = null;
      this.selectTemplate(templateId);
    }

    listTemplates() {
      return Object.values(CUSTOM_FAMILY_TEMPLATES).map((t) => ({
        id: t.id,
        name: t.name,
        category: t.category,
        description: t.description,
        paramCount: t.params.length,
        formulaCount: t.formulas.length,
      }));
    }

    selectTemplate(templateId) {
      const tpl = CUSTOM_FAMILY_TEMPLATES[templateId] || CUSTOM_FAMILY_TEMPLATES.pratt_truss;
      this.templateId = tpl.id;
      this.params = {};
      for (const p of tpl.params) this.params[p.name] = p.value;
      this.formulas = tpl.formulas.map((f) => ({ ...f }));
      return this.evaluate();
    }

    getTemplate() {
      return CUSTOM_FAMILY_TEMPLATES[this.templateId];
    }

    setParam(name, value) {
      const tpl = this.getTemplate();
      const def = tpl.params.find((p) => p.name === name);
      const num = Number(value);
      if (!Number.isFinite(num)) return this.lastEval;
      this.params[name] = def ? clamp(num, def.min, def.max) : num;
      const ev = this.evaluate();
      if (typeof this.options.onChange === "function") this.options.onChange(ev);
      return ev;
    }

    setParams(patch) {
      if (patch && typeof patch === "object") {
        for (const [k, v] of Object.entries(patch)) {
          const tpl = this.getTemplate();
          const def = tpl.params.find((p) => p.name === k);
          const num = Number(v);
          if (Number.isFinite(num)) this.params[k] = def ? clamp(num, def.min, def.max) : num;
        }
      }
      const ev = this.evaluate();
      if (typeof this.options.onChange === "function") this.options.onChange(ev);
      return ev;
    }

    setFormula(name, expr) {
      const existing = this.formulas.find((f) => f.name === name);
      if (!existing) return { ok: false, error: `Unknown formula parameter '${name}'` };
      // Validate before mutating
      const testScope = { ...this.params };
      for (const f of this.formulas) {
        if (f.name === name) break;
        testScope[f.name] = evalFormula(f.expr, testScope);
      }
      try {
        const val = evalFormula(expr, testScope);
        existing.expr = String(expr).trim();
        const ev = this.evaluate();
        if (typeof this.options.onChange === "function") this.options.onChange(ev);
        return { ok: true, value: val, evalResult: ev };
      } catch (err) {
        return { ok: false, error: err.message };
      }
    }

    evaluate() {
      const tpl = this.getTemplate();
      const scope = { ...this.params };
      const derived = {};
      const formulaResults = [];
      const errors = [];

      for (const f of this.formulas) {
        try {
          const val = evalFormula(f.expr, scope);
          scope[f.name] = val;
          derived[f.name] = roundN(val, 4);
          formulaResults.push({ name: f.name, expr: f.expr, value: roundN(val, 3), unit: f.unit || "", ok: true });
        } catch (err) {
          errors.push({ name: f.name, expr: f.expr, error: err.message });
          formulaResults.push({ name: f.name, expr: f.expr, value: NaN, unit: f.unit || "", ok: false, error: err.message });
        }
      }

      const previewElems = errors.length === 0 ? tpl.buildElements(scope, [0, 0, 0], 1) : [];
      const estimatedCost = roundN(previewElems.reduce((s, e) => s + (e.cost || 0), 0), 2);
      const estimatedCarbonKg = roundN(previewElems.reduce((s, e) => s + (e.carbonKg || 0), 0), 2);

      this.lastEval = {
        templateId: tpl.id,
        name: tpl.name,
        category: tpl.category,
        params: { ...this.params },
        paramDefs: tpl.params.map((p) => ({ ...p, value: this.params[p.name] })),
        derived,
        allValues: scope,
        formulas: formulaResults,
        errors,
        ok: errors.length === 0,
        elementCount: previewElems.length,
        estimatedCost,
        estimatedCarbonKg,
      };
      return this.lastEval;
    }

    /**
     * Renders a crisp isometric (3D projected) or 2D elevation SVG preview of the live family.
     */
    renderPreviewSVG(view = "iso", width = 440, height = 250) {
      const ev = this.lastEval || this.evaluate();
      const tpl = this.getTemplate();
      const elems = ev.ok ? tpl.buildElements(ev.allValues, [0, 0, 0], 1) : [];
      const W = Math.max(280, width);
      const H = Math.max(180, height);

      // Compute 3D bounding box of family elements
      let mnX = Infinity, mnY = Infinity, mnZ = Infinity;
      let mxX = -Infinity, mxY = -Infinity, mxZ = -Infinity;
      for (const e of elems) {
        mnX = Math.min(mnX, e.min[0]); mnY = Math.min(mnY, e.min[1]); mnZ = Math.min(mnZ, e.min[2]);
        mxX = Math.max(mxX, e.max[0]); mxY = Math.max(mxY, e.max[1]); mxZ = Math.max(mxZ, e.max[2]);
      }
      if (!Number.isFinite(mnX)) { mnX = -1; mnY = 0; mnZ = -1; mxX = 1; mxY = 2; mxZ = 1; }

      const cx = (mnX + mxX) * 0.5;
      const cy = (mnY + mxY) * 0.5;
      const cz = (mnZ + mxZ) * 0.5;
      const yaw = view === "2d" ? 0 : 0.62;
      const pitch = view === "2d" ? 0 : 0.42;
      const cY = Math.cos(yaw), sY = Math.sin(yaw);
      const cP = Math.cos(pitch), sP = Math.sin(pitch);

      function projectRaw(x, y, z) {
        const dx = x - cx, dy = y - cy, dz = z - cz;
        const rx = dx * cY - dz * sY;
        const rz = dx * sY + dz * cY;
        const py = dy * cP - rz * sP;
        const pz = dy * sP + rz * cP;
        return [rx, -py, pz];
      }

      // Compute projected extent to auto-fit cleanly inside SVG
      let pMinX = Infinity, pMaxX = -Infinity, pMinY = Infinity, pMaxY = -Infinity;
      for (const e of elems) {
        for (const x of [e.min[0], e.max[0]]) {
          for (const y of [e.min[1], e.max[1]]) {
            for (const z of [e.min[2], e.max[2]]) {
              const [px, py] = projectRaw(x, y, z);
              if (px < pMinX) pMinX = px;
              if (px > pMaxX) pMaxX = px;
              if (py < pMinY) pMinY = py;
              if (py > pMaxY) pMaxY = py;
            }
          }
        }
      }
      const spanX = Math.max(0.5, pMaxX - pMinX);
      const spanY = Math.max(0.5, pMaxY - pMinY);
      const scale = Math.min((W - 64) / spanX, (H - 86) / spanY);
      const offX = W * 0.5 - (pMinX + pMaxX) * 0.5 * scale;
      const offY = H * 0.52 - (pMinY + pMaxY) * 0.5 * scale;
      const proj = (x, y, z) => {
        const [px, py, pz] = projectRaw(x, y, z);
        return [offX + px * scale, offY + py * scale, pz];
      };

      // Painter's algorithm sort (back to front)
      const facesToDraw = [];
      for (const e of elems) {
        const rgb = e.rgb || [0.7, 0.7, 0.7];
        const a = e.alpha ?? 1.0;
        const [x0, y0, z0] = e.min;
        const [x1, y1, z1] = e.max;

        // If element is an oriented diagonal prism, draw its crisp center axis strut
        if (e.customMesh && e.name.includes("Diagonal")) {
          const pts = e.customMesh.positions;
          const pA = proj((pts[0] + pts[6]) * 0.5, (pts[1] + pts[7]) * 0.5, (pts[2] + pts[8]) * 0.5);
          const pB = proj((pts[12] + pts[18]) * 0.5, (pts[13] + pts[19]) * 0.5, (pts[14] + pts[20]) * 0.5);
          facesToDraw.push({
            depth: (pA[2] + pB[2]) * 0.5,
            svg: `<line x1="${pA[0].toFixed(1)}" y1="${pA[1].toFixed(1)}" x2="${pB[0].toFixed(1)}" y2="${pB[1].toFixed(1)}" stroke="rgb(${Math.round(rgb[0] * 255)},${Math.round(rgb[1] * 255)},${Math.round(rgb[2] * 255)})" stroke-width="3.2" stroke-linecap="round"/>`,
          });
          continue;
        }

        const c = [
          proj(x0, y0, z0), proj(x1, y0, z0), proj(x1, y1, z0), proj(x0, y1, z0),
          proj(x0, y0, z1), proj(x1, y0, z1), proj(x1, y1, z1), proj(x0, y1, z1),
        ];
        const quads = [
          { idx: [4, 5, 6, 7], shade: 1.00 }, // front +Z
          { idx: [3, 2, 6, 7], shade: 1.15 }, // top +Y
          { idx: [1, 5, 6, 2], shade: 0.78 }, // right +X
          { idx: [0, 3, 7, 4], shade: 0.68 }, // left -X
          { idx: [0, 1, 2, 3], shade: 0.62 }, // back -Z
        ];
        for (const q of quads) {
          const pts = q.idx.map((k) => c[k]);
          const depth = (pts[0][2] + pts[1][2] + pts[2][2] + pts[3][2]) * 0.25;
          const r = clamp(Math.round(rgb[0] * 255 * q.shade), 0, 255);
          const g = clamp(Math.round(rgb[1] * 255 * q.shade), 0, 255);
          const b = clamp(Math.round(rgb[2] * 255 * q.shade), 0, 255);
          const pStr = pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
          facesToDraw.push({
            depth,
            svg: `<polygon points="${pStr}" fill="rgba(${r},${g},${b},${(a * 0.92).toFixed(2)})" stroke="rgba(15,23,42,0.72)" stroke-width="0.7"/>`,
          });
        }
      }

      facesToDraw.sort((a, b) => a.depth - b.depth);
      const formulaStrip = ev.formulas.slice(0, 3)
        .map((f) => `${f.name}=${f.value}${f.unit ? " " + f.unit : ""}`)
        .join("  ·  ");

      return (
        `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="background:#0b111c;font-family:ui-monospace,monospace;border-radius:8px;">` +
        `<rect width="${W}" height="${H}" fill="#0b111c"/>` +
        `<text x="14" y="20" font-size="11.5" font-weight="700" fill="#f8fafc">${escXml(ev.name)}</text>` +
        `<text x="${W - 14}" y="20" text-anchor="end" font-size="9.5" fill="#38bdf8">${ev.elementCount} elems · $${ev.estimatedCost.toLocaleString()}</text>` +
        facesToDraw.map((f) => f.svg).join("") +
        `<rect x="10" y="${H - 28}" width="${W - 20}" height="20" rx="4" fill="#111a2c" stroke="rgba(56,189,248,0.25)"/>` +
        `<text x="18" y="${H - 14.5}" font-size="9" fill="#34d399">${escXml(formulaStrip)}</text>` +
        `</svg>`
      );
    }

    /**
     * Instantiates the evaluated parametric family as real 3D BIM elements placed at
     * `(originX, originY, originZ)` on `storey`, optionally invoking `options.pushElement`.
     */
    instantiateIntoScene(originX = 0, originY = 0, originZ = 0, storey = 1, options = {}) {
      const ev = this.evaluate();
      if (!ev.ok) {
        throw new FormulaError(`Cannot instantiate family with formula errors: ${ev.errors.map((e) => e.error).join("; ")}`);
      }
      const tpl = this.getTemplate();
      const ox = Number(originX) || 0;
      const oy = Number(originY) || 0;
      const oz = Number(originZ) || 0;
      const st = storey | 0;
      const elements = tpl.buildElements(ev.allValues, [ox, oy, oz], st);

      const pushedIndices = [];
      if (typeof options.pushElement === "function") {
        for (const el of elements) {
          const idx = options.pushElement(el);
          if (idx != null) pushedIndices.push(idx);
        }
      } else if (Array.isArray(options.targetElements)) {
        for (const el of elements) {
          el.idx = options.targetElements.length;
          options.targetElements.push(el);
          pushedIndices.push(el.idx);
        }
      }

      const result = {
        templateId: tpl.id,
        familyName: tpl.name,
        category: tpl.category,
        origin: [ox, oy, oz],
        storey: st,
        values: { ...ev.allValues },
        elements,
        pushedIndices,
        elementCount: elements.length,
        totalCost: roundN(elements.reduce((s, e) => s + e.cost, 0), 2),
        totalCarbonKg: roundN(elements.reduce((s, e) => s + e.carbonKg, 0), 2),
      };
      if (typeof this.options.onInstantiate === "function") this.options.onInstantiate(result);
      return result;
    }
  }

  // =========================================================================
  // 4. v10 — "FLINT DYNAMO" INTERACTIVE VISUAL NODE-GRAPH SCRIPTING
  // =========================================================================

  const NODE_TYPE_COLORS = {
    query:    { header: "#0284c7", accent: "#38bdf8", tag: "QUERY" },
    input:    { header: "#b45309", accent: "#fbbf24", tag: "INPUT" },
    geometry: { header: "#2563eb", accent: "#60a5fa", tag: "GEOM" },
    filter:   { header: "#7c3aed", accent: "#a78bfa", tag: "FILTER" },
    mutate:   { header: "#c2410c", accent: "#fb923c", tag: "MUTATE" },
    audit:    { header: "#0f766e", accent: "#2dd4bf", tag: "AUDIT" },
    verify:   { header: "#15803d", accent: "#4ade80", tag: "VERIFY" },
    analysis: { header: "#047857", accent: "#34d399", tag: "LCA" },
    action:   { header: "#0e7490", accent: "#22d3ee", tag: "EXEC" },
  };

  function runFireIdsCheck(elements) {
    const active = (elements || []).filter((e) => e && (e.phase ?? 0) < 900);
    // Check both IDS-01 (Structural >= 120m) and IDS-02 (Arch walls/curtain/doors >= 60m)
    const failing = [];
    let applicable = 0;
    for (const e of active) {
      const isStructFire = e.disc === 1 && (e.cls === 0 || e.cls === 1 || e.cls === 2 || e.cls === 3);
      const isArchFire = e.disc === 0 && (e.cls === 0 || e.cls === 4 || e.cls === 5);
      if (!isStructFire && !isArchFire) continue;
      applicable++;
      const req = isStructFire ? 120 : 60;
      if ((e.fire ?? 0) < req) {
        failing.push({ elem: e, requiredFire: req, currentFire: e.fire ?? 0 });
      }
    }
    const passed = applicable - failing.length;
    const scorePct = applicable > 0 ? Math.round((passed / applicable) * 100) : 100;
    return { applicable, passed, failedCount: failing.length, scorePct, failing };
  }

  const DYNAMO_RECIPES = {
    solar_louvers: {
      id: "solar_louvers",
      name: "Solar Shading Louvers on South Facade",
      category: "Generative Facade",
      description: "Queries South Curtain Wall bays, computes optimal tilt from solar azimuth, arrays shading blades, and spawns real BIM elements.",
      nodes: [
        {
          id: "n1", title: "Select South Facade", type: "query", x: 24, y: 42, w: 196, h: 102,
          inputs: [],
          outputs: [{ name: "bays", type: "array" }],
          params: { minZ: 5.5 },
          execute(_in, ctx, params) {
            const elems = (ctx.elements || []).filter((e) => e && (e.phase ?? 0) < 900);
            let bays = elems
              .filter((e) => (e.cls === 4 || e.cls === 0) && getBounds(e).max[2] >= (params.minZ ?? 5.5))
              .map((e) => {
                const b = getBounds(e);
                return {
                  storey: e.storey ?? 1,
                  x0: b.min[0], x1: b.max[0],
                  y0: b.min[1], y1: b.max[1],
                  z: b.max[2],
                };
              })
              .filter((b) => (b.x1 - b.x0) >= 2.0 && (b.y1 - b.y0) >= 1.5);

            // Fallback to Flint BIM south curtain bays if scene is empty
            if (bays.length === 0) {
              bays = [
                { storey: 1, x0: -9.6, x1: -3.2, y0: 0.2, y1: 3.7, z: 7.0 },
                { storey: 1, x0: 3.2, x1: 9.6, y0: 0.2, y1: 3.7, z: 7.0 },
                { storey: 2, x0: -9.6, x1: -3.2, y0: 4.2, y1: 7.7, z: 7.0 },
                { storey: 2, x0: -2.8, x1: 2.8, y0: 4.2, y1: 7.7, z: 7.0 },
                { storey: 2, x0: 3.2, x1: 9.6, y0: 4.2, y1: 7.7, z: 7.0 },
                { storey: 3, x0: -9.6, x1: 9.6, y0: 8.2, y1: 11.7, z: 7.0 },
              ];
            }
            return {
              outputs: { bays },
              display: `${bays.length} south bays @ Z≈${bays[0].z.toFixed(1)}m`,
            };
          },
        },
        {
          id: "n2", title: "Solar Azimuth Input", type: "input", x: 24, y: 176, w: 196, h: 112,
          inputs: [],
          outputs: [{ name: "solar", type: "object" }],
          params: { azimuthDeg: 195, altitudeDeg: 42, bladePitchM: 0.65, bladeDepthM: 0.42 },
          execute(_in, _ctx, params) {
            const az = Number(params.azimuthDeg ?? 195);
            const alt = clamp(Number(params.altitudeDeg ?? 42), 10, 80);
            const optTilt = roundN(clamp(90 - alt - Math.abs(az - 180) * 0.18, 12, 62), 1);
            const solar = {
              azimuthDeg: az,
              altitudeDeg: alt,
              tiltDeg: optTilt,
              bladePitchM: clamp(Number(params.bladePitchM ?? 0.65), 0.25, 1.4),
              bladeDepthM: clamp(Number(params.bladeDepthM ?? 0.42), 0.2, 0.9),
            };
            return {
              outputs: { solar },
              display: `Az ${az}° · Alt ${alt}° → Tilt ${optTilt}°`,
            };
          },
        },
        {
          id: "n3", title: "Array Louver Blades", type: "geometry", x: 266, y: 106, w: 204, h: 112,
          inputs: [{ name: "bays", type: "array" }, { name: "solar", type: "object" }],
          outputs: [{ name: "elements", type: "elements" }],
          params: {},
          execute(inputs) {
            const bays = Array.isArray(inputs.bays) ? inputs.bays : [];
            const solar = inputs.solar || { tiltDeg: 30, bladePitchM: 0.65, bladeDepthM: 0.42 };
            const tiltRad = (solar.tiltDeg * Math.PI) / 180;
            const dProj = Math.max(0.08, solar.bladeDepthM * Math.cos(tiltRad));
            const hProj = Math.max(0.05, solar.bladeDepthM * Math.sin(tiltRad));
            const generated = [];

            for (let bi = 0; bi < bays.length; bi++) {
              const bay = bays[bi];
              const bh = Math.max(0.6, bay.y1 - bay.y0);
              const count = clamp(Math.floor(bh / solar.bladePitchM), 2, 8);
              const step = bh / (count + 1);
              for (let k = 1; k <= count; k++) {
                const y = bay.y0 + k * step;
                const a = [bay.x0 + 0.08, y, bay.z + 0.08];
                const b = [bay.x1 - 0.08, y, bay.z + 0.08];
                generated.push(makeBimElement({
                  name: `Dynamo Solar Louver L${bay.storey} B${bi + 1}-${k}`,
                  familyId: "dynamo_solar_louver",
                  typeId: "wall_curtain",
                  storey: bay.storey, disc: 0, cls: 4, shape: 0, phase: 19, fire: 60, load: 0,
                  x0: bay.x0 + 0.08, y0: y - hProj * 0.5, z0: bay.z + 0.06,
                  x1: bay.x1 - 0.08, y1: y + hProj * 0.5, z1: bay.z + 0.06 + dProj,
                  rgb: [0.86, 0.60, 0.32], rough: 0.28, metal: 0.78,
                  vol: Math.max(0.01, (bay.x1 - bay.x0 - 0.16) * solar.bladeDepthM * 0.035),
                  customMesh: buildOrientedPrismMesh(a, b, 0.035, solar.bladeDepthM),
                }));
              }
            }
            return {
              outputs: { elements: generated },
              display: `${generated.length} shading blades ready`,
            };
          },
        },
        {
          id: "n4", title: "Create BIM Elements", type: "action", x: 516, y: 106, w: 204, h: 112,
          inputs: [{ name: "elements", type: "elements" }],
          outputs: [{ name: "summary", type: "object" }],
          params: {},
          execute(inputs, ctx) {
            const elems = Array.isArray(inputs.elements) ? inputs.elements : [];
            const indices = [];
            for (const el of elems) {
              if (typeof ctx.pushElement === "function") {
                indices.push(ctx.pushElement(el));
              } else if (Array.isArray(ctx.elements)) {
                el.idx = ctx.elements.length;
                ctx.elements.push(el);
                indices.push(el.idx);
              }
              ctx.createdElements.push(el);
            }
            const shgcReductionPct = roundN(clamp(elems.length * 1.15, 8, 42), 1);
            return {
              outputs: { summary: { createdCount: elems.length, shgcReductionPct, indices } },
              display: `Spawned ${elems.length} louvers (-${shgcReductionPct}% SHGC)`,
            };
          },
        },
      ],
      wires: [
        { fromNode: "n1", fromPort: "bays", toNode: "n3", toPort: "bays" },
        { fromNode: "n2", fromPort: "solar", toNode: "n3", toPort: "solar" },
        { fromNode: "n3", fromPort: "elements", toNode: "n4", toPort: "elements" },
      ],
    },

    struct_grid_bay: {
      id: "struct_grid_bay",
      name: "Parametric Structural Grid Bay Generator",
      category: "Structural Automation",
      description: "Generates a complete multi-storey steel column & wide-flange I-beam bay framing extension and pushes directly to Mojo WASM.",
      nodes: [
        {
          id: "n1", title: "Grid X/Z Sliders", type: "input", x: 24, y: 42, w: 196, h: 112,
          inputs: [],
          outputs: [{ name: "grid", type: "object" }],
          params: { baysX: 2, baysZ: 2, spanX: 6.0, spanZ: 6.0, originX: 10.5, originZ: -6.0 },
          execute(_in, _ctx, params) {
            const grid = {
              baysX: clamp((params.baysX ?? 2) | 0, 1, 6),
              baysZ: clamp((params.baysZ ?? 2) | 0, 1, 5),
              spanX: clamp(Number(params.spanX ?? 6.0), 3.0, 12.0),
              spanZ: clamp(Number(params.spanZ ?? 6.0), 3.0, 12.0),
              originX: Number(params.originX ?? 10.5),
              originZ: Number(params.originZ ?? -6.0),
            };
            return {
              outputs: { grid },
              display: `${grid.baysX}×${grid.baysZ} bays (${grid.spanX}m × ${grid.spanZ}m)`,
            };
          },
        },
        {
          id: "n2", title: "Storey Count", type: "input", x: 24, y: 176, w: 196, h: 106,
          inputs: [],
          outputs: [{ name: "levels", type: "object" }],
          params: { storeys: 2, floorHeight: 4.0, baseY: 0.0, startStorey: 1 },
          execute(_in, _ctx, params) {
            const levels = {
              storeys: clamp((params.storeys ?? 2) | 0, 1, 6),
              floorHeight: clamp(Number(params.floorHeight ?? 4.0), 2.8, 6.0),
              baseY: Number(params.baseY ?? 0.0),
              startStorey: clamp((params.startStorey ?? 1) | 0, 1, 8),
            };
            return {
              outputs: { levels },
              display: `${levels.storeys} storeys @ ${levels.floorHeight}m H`,
            };
          },
        },
        {
          id: "n3", title: "Generate Columns & Beams", type: "geometry", x: 266, y: 106, w: 204, h: 112,
          inputs: [{ name: "grid", type: "object" }, { name: "levels", type: "object" }],
          outputs: [{ name: "elements", type: "elements" }],
          params: {},
          execute(inputs) {
            const g = inputs.grid || { baysX: 2, baysZ: 2, spanX: 6, spanZ: 6, originX: 10.5, originZ: -6 };
            const lv = inputs.levels || { storeys: 2, floorHeight: 4, baseY: 0, startStorey: 1 };
            const out = [];
            let colN = 0, beamN = 0;

            for (let s = 0; s < lv.storeys; s++) {
              const st = lv.startStorey + s;
              const yb = lv.baseY + s * lv.floorHeight;
              const yt = yb + lv.floorHeight;

              // Columns at every grid intersection
              for (let ix = 0; ix <= g.baysX; ix++) {
                const cx = g.originX + ix * g.spanX;
                for (let iz = 0; iz <= g.baysZ; iz++) {
                  const cz = g.originZ + iz * g.spanZ;
                  colN++;
                  out.push(makeBimElement({
                    name: `Dynamo W14x90 Col L${st} (${ix + 1},${iz + 1})`,
                    familyId: "dynamo_struct_grid", typeId: "col_w14x90",
                    storey: st, disc: 1, cls: 2, shape: 0, phase: 4 + s * 2, fire: 120, load: 1,
                    x0: cx - 0.22, y0: yb, z0: cz - 0.22, x1: cx + 0.22, y1: yt - 0.28, z1: cz + 0.22,
                    rgb: [0.30, 0.38, 0.48], rough: 0.34, metal: 0.82,
                  }));
                }
              }

              // Primary X I-Beams
              for (let iz = 0; iz <= g.baysZ; iz++) {
                const cz = g.originZ + iz * g.spanZ;
                for (let ix = 0; ix < g.baysX; ix++) {
                  const bx0 = g.originX + ix * g.spanX + 0.22;
                  const bx1 = g.originX + (ix + 1) * g.spanX - 0.22;
                  beamN++;
                  out.push(makeBimElement({
                    name: `Dynamo W18x50 X-Beam L${st}`,
                    familyId: "dynamo_struct_grid", typeId: "beam_w18x50",
                    storey: st, disc: 1, cls: 3, shape: 4, phase: 5 + s * 2, fire: 120, load: 1,
                    x0: bx0, y0: yt - 0.72, z0: cz - 0.16, x1: bx1, y1: yt - 0.28, z1: cz + 0.16,
                    rgb: [0.24, 0.34, 0.46], rough: 0.32, metal: 0.85,
                  }));
                }
              }

              // Secondary Z I-Beams
              for (let ix = 0; ix <= g.baysX; ix++) {
                const cx = g.originX + ix * g.spanX;
                for (let iz = 0; iz < g.baysZ; iz++) {
                  const bz0 = g.originZ + iz * g.spanZ + 0.22;
                  const bz1 = g.originZ + (iz + 1) * g.spanZ - 0.22;
                  beamN++;
                  out.push(makeBimElement({
                    name: `Dynamo W18x50 Z-Beam L${st}`,
                    familyId: "dynamo_struct_grid", typeId: "beam_w18x50",
                    storey: st, disc: 1, cls: 3, shape: 5, phase: 5 + s * 2, fire: 120, load: 1,
                    x0: cx - 0.15, y0: yt - 0.68, z0: bz0, x1: cx + 0.15, y1: yt - 0.28, z1: bz1,
                    rgb: [0.28, 0.38, 0.50], rough: 0.32, metal: 0.85,
                  }));
                }
              }
            }

            return {
              outputs: { elements: out },
              display: `${colN} cols + ${beamN} beams (${out.length})`,
            };
          },
        },
        {
          id: "n4", title: "Push to Mojo WASM", type: "action", x: 516, y: 106, w: 204, h: 112,
          inputs: [{ name: "elements", type: "elements" }],
          outputs: [{ name: "summary", type: "object" }],
          params: {},
          execute(inputs, ctx) {
            const elems = Array.isArray(inputs.elements) ? inputs.elements : [];
            const indices = [];
            let totalVol = 0;
            for (const el of elems) {
              totalVol += el.vol || 0;
              if (typeof ctx.pushElement === "function") {
                indices.push(ctx.pushElement(el));
              } else if (Array.isArray(ctx.elements)) {
                el.idx = ctx.elements.length;
                ctx.elements.push(el);
                indices.push(el.idx);
              }
              ctx.createdElements.push(el);
            }
            const steelTonnes = roundN(totalVol * 1.15, 2); // equivalent hollow/wide-flange steel mass
            return {
              outputs: { summary: { pushedCount: elems.length, steelTonnes, indices } },
              display: `Pushed ${elems.length} steel (~${steelTonnes}t)`,
            };
          },
        },
      ],
      wires: [
        { fromNode: "n1", fromPort: "grid", toNode: "n3", toPort: "grid" },
        { fromNode: "n2", fromPort: "levels", toNode: "n3", toPort: "levels" },
        { fromNode: "n3", fromPort: "elements", toNode: "n4", toPort: "elements" },
      ],
    },

    ids_fire_autofix: {
      id: "ids_fire_autofix",
      name: "buildingSMART IDS Fire-Rating Auto-Fix",
      category: "QA & Compliance",
      description: "Runs live IDS-01/IDS-02 fire audit, filters failing walls/members, upgrades FireRating to 120 min, and verifies 100% pass.",
      nodes: [
        {
          id: "n1", title: "Run IDS Audit", type: "audit", x: 18, y: 106, w: 162, h: 112,
          inputs: [],
          outputs: [{ name: "audit", type: "audit" }],
          params: {},
          execute(_in, ctx) {
            const audit = runFireIdsCheck(ctx.elements || []);
            return {
              outputs: { audit },
              display: `${audit.scorePct}% pass (${audit.failedCount} fail)`,
            };
          },
        },
        {
          id: "n2", title: "Filter Failing Fire Walls", type: "filter", x: 204, y: 106, w: 168, h: 112,
          inputs: [{ name: "audit", type: "audit" }],
          outputs: [{ name: "failing", type: "array" }],
          params: { targetFireMin: 120 },
          execute(inputs) {
            const audit = inputs.audit || { failing: [] };
            const failing = (audit.failing || []).map((f) => f.elem);
            return {
              outputs: { failing },
              display: `${failing.length} failing elements`,
            };
          },
        },
        {
          id: "n3", title: "Set FireRating = 120m", type: "mutate", x: 396, y: 106, w: 168, h: 112,
          inputs: [{ name: "targets", type: "array" }],
          outputs: [{ name: "updated", type: "array" }],
          params: { fireRatingMin: 120 },
          execute(inputs, ctx, params) {
            const targets = Array.isArray(inputs.targets) ? inputs.targets : [];
            const rating = Number(params.fireRatingMin ?? 120);
            for (const el of targets) {
              el.fire = rating;
              if (typeof ctx.updateElement === "function") ctx.updateElement(el, { fire: rating });
              ctx.mutatedElements.push(el);
            }
            return {
              outputs: { updated: targets },
              display: `Upgraded ${targets.length} → ${rating}m`,
            };
          },
        },
        {
          id: "n4", title: "Verify 100% Pass", type: "verify", x: 588, y: 106, w: 158, h: 112,
          inputs: [{ name: "updated", type: "array" }],
          outputs: [{ name: "report", type: "object" }],
          params: {},
          execute(inputs, ctx) {
            const after = runFireIdsCheck(ctx.elements || []);
            const fixedCount = Array.isArray(inputs.updated) ? inputs.updated.length : 0;
            return {
              outputs: {
                report: {
                  scorePct: after.scorePct,
                  remainingFails: after.failedCount,
                  fixedCount,
                  verified100: after.scorePct === 100,
                },
              },
              display: `${after.scorePct}% PASS (${after.failedCount} fail)`,
            };
          },
        },
      ],
      wires: [
        { fromNode: "n1", fromPort: "audit", toNode: "n2", toPort: "audit" },
        { fromNode: "n2", fromPort: "failing", toNode: "n3", toPort: "targets" },
        { fromNode: "n3", fromPort: "updated", toNode: "n4", toPort: "updated" },
      ],
    },

    carbon_clt_opt: {
      id: "carbon_clt_opt",
      name: "6D Embodied Carbon Mass Timber CLT Optimizer",
      category: "6D Sustainability",
      description: "Queries BIM elements, isolates high-carbon concrete/steel (>3500 kgCO2e), swaps to Mass Timber CLT, and recalculates 60-Yr LCA.",
      nodes: [
        {
          id: "n1", title: "Query Elements", type: "query", x: 18, y: 106, w: 162, h: 112,
          inputs: [],
          outputs: [{ name: "bundle", type: "object" }],
          params: {},
          execute(_in, ctx) {
            const active = (ctx.elements || []).filter((e) => e && (e.phase ?? 0) < 900);
            const baselineCarbonKg = active.reduce((s, e) => s + (Number(e.carbonKg) || 0), 0);
            return {
              outputs: { bundle: { elements: active, baselineCarbonKg } },
              display: `${active.length} elems (${roundN(baselineCarbonKg / 1000, 1)} tCO₂e)`,
            };
          },
        },
        {
          id: "n2", title: "Filter Carbon > 3500 kg", type: "filter", x: 204, y: 106, w: 168, h: 112,
          inputs: [{ name: "bundle", type: "object" }],
          outputs: [{ name: "filtered", type: "object" }],
          params: { thresholdKg: 3500 },
          execute(inputs, _ctx, params) {
            const bundle = inputs.bundle || { elements: [], baselineCarbonKg: 0 };
            const thr = Number(params.thresholdKg ?? 3500);
            const highCarbon = bundle.elements.filter((e) => (Number(e.carbonKg) || 0) > thr);
            return {
              outputs: { filtered: { targets: highCarbon, baselineCarbonKg: bundle.baselineCarbonKg, thresholdKg: thr } },
              display: `${highCarbon.length} elems > ${thr} kg`,
            };
          },
        },
        {
          id: "n3", title: "Swap to Mass Timber CLT", type: "mutate", x: 396, y: 106, w: 168, h: 112,
          inputs: [{ name: "filtered", type: "object" }],
          outputs: [{ name: "swapped", type: "object" }],
          params: { cltReductionFactor: 0.38 },
          execute(inputs, ctx, params) {
            const filtered = inputs.filtered || { targets: [], baselineCarbonKg: 0 };
            const factor = clamp(Number(params.cltReductionFactor ?? 0.38), 0.15, 0.85);
            let savedEmbodiedKg = 0;
            for (const el of filtered.targets) {
              const oldC = Number(el.carbonKg) || 0;
              const newC = roundN(oldC * factor, 2);
              savedEmbodiedKg += (oldC - newC);
              el.carbonKg = newC;
              el.material = "Mass Timber CLT (5-Ply)";
              el.rgb = [0.78, 0.60, 0.36];
              el.rough = 0.62;
              el.metal = 0.0;
              if (el.cls === 2) el.typeId = "col_clt_450";
              if (typeof ctx.updateElement === "function") {
                ctx.updateElement(el, { carbonKg: newC, rgb: el.rgb, material: el.material });
              }
              ctx.mutatedElements.push(el);
            }
            return {
              outputs: {
                swapped: {
                  swappedCount: filtered.targets.length,
                  savedEmbodiedKg: roundN(savedEmbodiedKg, 1),
                  baselineCarbonKg: filtered.baselineCarbonKg,
                },
              },
              display: `Swapped ${filtered.targets.length} (-${roundN(savedEmbodiedKg / 1000, 1)}t)`,
            };
          },
        },
        {
          id: "n4", title: "Recalc 60-Yr LCA", type: "analysis", x: 588, y: 106, w: 158, h: 112,
          inputs: [{ name: "swapped", type: "object" }],
          outputs: [{ name: "lca", type: "object" }],
          params: { operationalAnnualKg: 14800, horizonYears: 60 },
          execute(inputs, ctx, params) {
            const sw = inputs.swapped || { swappedCount: 0, savedEmbodiedKg: 0, baselineCarbonKg: 0 };
            const active = (ctx.elements || []).filter((e) => e && (e.phase ?? 0) < 900);
            const newEmbodiedKg = active.reduce((s, e) => s + (Number(e.carbonKg) || 0), 0);
            const years = Number(params.horizonYears ?? 60);
            const opTotalKg = Number(params.operationalAnnualKg ?? 14800) * years;
            const moduleDCreditKg = -sw.savedEmbodiedKg * 0.18; // end-of-life timber reuse credit
            const total60YrKg = newEmbodiedKg + opTotalKg + moduleDCreditKg;
            const savedPct = sw.baselineCarbonKg > 0
              ? roundN((sw.savedEmbodiedKg / sw.baselineCarbonKg) * 100, 1)
              : 0;
            return {
              outputs: {
                lca: {
                  swappedCount: sw.swappedCount,
                  baselineEmbodiedKg: roundN(sw.baselineCarbonKg, 1),
                  newEmbodiedKg: roundN(newEmbodiedKg, 1),
                  savedEmbodiedKg: roundN(sw.savedEmbodiedKg, 1),
                  savedEmbodiedPct: savedPct,
                  moduleDCreditKg: roundN(moduleDCreditKg, 1),
                  lca60YrTonnes: roundN(total60YrKg / 1000, 2),
                },
              },
              display: `-${savedPct}% A1-A3 · ${roundN(total60YrKg / 1000, 0)}t/60yr`,
            };
          },
        },
      ],
      wires: [
        { fromNode: "n1", fromPort: "bundle", toNode: "n2", toPort: "bundle" },
        { fromNode: "n2", fromPort: "filtered", toNode: "n3", toPort: "filtered" },
        { fromNode: "n3", fromPort: "swapped", toNode: "n4", toPort: "swapped" },
      ],
    },
  };

  /**
   * Interactive HTML5 <canvas> Visual Node-Graph Editor & Executor ("Flint Dynamo").
   * Supports node dragging, cubic Bezier wires, live port values, custom wire creation,
   * and headless execution in Node tests.
   */
  class DynamoGraphCanvas {
    constructor(canvas, options = {}) {
      this.canvas = canvas || null;
      this.ctx = canvas && typeof canvas.getContext === "function" ? canvas.getContext("2d") : null;
      this.options = options || {};
      this.recipeId = null;
      this.recipeName = "";
      this.nodes = [];
      this.wires = [];
      this.nodeRuntime = new Map();
      this.selectedNodeId = null;
      this.draggingNode = null;
      this.dragOffset = { x: 0, y: 0 };
      this.connectingPort = null; // { nodeId, portName, x, y }
      this.pointerPos = { x: 0, y: 0 };
      this.lastRunReport = null;
      this._boundListeners = [];

      if (this.canvas) this._bindEvents();
      this.loadRecipe(options.recipeId || "solar_louvers");
    }

    listRecipes() {
      return Object.values(DYNAMO_RECIPES).map((r) => ({
        id: r.id,
        name: r.name,
        category: r.category,
        description: r.description,
        nodeCount: r.nodes.length,
        wireCount: r.wires.length,
      }));
    }

    loadRecipe(recipeId) {
      const rec = DYNAMO_RECIPES[recipeId] || DYNAMO_RECIPES.solar_louvers;
      this.recipeId = rec.id;
      this.recipeName = rec.name;
      this.nodes = rec.nodes.map((n) => ({
        ...n,
        inputs: (n.inputs || []).map((p) => ({ ...p })),
        outputs: (n.outputs || []).map((p) => ({ ...p })),
        params: { ...(n.params || {}) },
      }));
      this.wires = rec.wires.map((w) => ({ ...w }));
      this.nodeRuntime.clear();
      this.selectedNodeId = this.nodes[0]?.id || null;
      this.lastRunReport = null;
      for (const n of this.nodes) {
        this.nodeRuntime.set(n.id, { status: "idle", display: "Ready — click ▶ Run", outputs: {}, ms: 0 });
      }
      this.render();
      return { recipeId: this.recipeId, name: this.recipeName, nodeCount: this.nodes.length };
    }

    setNodeParam(nodeId, key, value) {
      const node = this.nodes.find((n) => n.id === nodeId);
      if (!node) return false;
      node.params[key] = value;
      this.render();
      return true;
    }

    connect(fromNode, fromPort, toNode, toPort) {
      if (fromNode === toNode) return false;
      const exists = this.wires.some(
        (w) => w.fromNode === fromNode && w.fromPort === fromPort && w.toNode === toNode && w.toPort === toPort
      );
      if (exists) return false;
      // Single input wire per input port: replace existing incoming wire on that port
      this.wires = this.wires.filter((w) => !(w.toNode === toNode && w.toPort === toPort));
      this.wires.push({ fromNode, fromPort, toNode, toPort });
      this.render();
      return true;
    }

    disconnect(wireIndex) {
      if (wireIndex < 0 || wireIndex >= this.wires.length) return false;
      this.wires.splice(wireIndex, 1);
      this.render();
      return true;
    }

    /**
     * Topologically sorts the graph (Kahn's algorithm) and executes every node in order,
     * propagating live typed values along wires and updating port readouts.
     */
    runGraph(execContext = {}) {
      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const inDegree = new Map();
      const adj = new Map();
      for (const n of this.nodes) {
        inDegree.set(n.id, 0);
        adj.set(n.id, []);
      }
      for (const w of this.wires) {
        if (!adj.has(w.fromNode) || !inDegree.has(w.toNode)) continue;
        adj.get(w.fromNode).push(w.toNode);
        inDegree.set(w.toNode, inDegree.get(w.toNode) + 1);
      }

      const queue = [];
      for (const [id, deg] of inDegree.entries()) {
        if (deg === 0) queue.push(id);
      }
      const order = [];
      while (queue.length > 0) {
        const cur = queue.shift();
        order.push(cur);
        for (const nxt of adj.get(cur) || []) {
          const d = inDegree.get(nxt) - 1;
          inDegree.set(nxt, d);
          if (d === 0) queue.push(nxt);
        }
      }

      if (order.length !== this.nodes.length) {
        return {
          ok: false,
          error: "Cycle detected in Dynamo node graph",
          recipeId: this.recipeId,
          executionOrder: order,
        };
      }

      const ctx = {
        elements: execContext.elements || (typeof this.options.getElements === "function" ? this.options.getElements() : []),
        pushElement: execContext.pushElement || this.options.pushElement || null,
        updateElement: execContext.updateElement || this.options.updateElement || null,
        createdElements: [],
        mutatedElements: [],
      };

      const nodeResults = {};
      let ok = true;

      for (const nodeId of order) {
        const node = this.nodes.find((n) => n.id === nodeId);
        const nt0 = typeof performance !== "undefined" ? performance.now() : Date.now();
        // Gather inputs from incoming wires
        const inputs = {};
        for (const w of this.wires) {
          if (w.toNode !== nodeId) continue;
          const srcRun = this.nodeRuntime.get(w.fromNode);
          if (srcRun && srcRun.outputs) {
            inputs[w.toPort] = srcRun.outputs[w.fromPort];
          }
        }
        try {
          const res = typeof node.execute === "function"
            ? node.execute(inputs, ctx, node.params || {})
            : { outputs: {}, display: "No-op" };
          const nt1 = typeof performance !== "undefined" ? performance.now() : Date.now();
          const rt = {
            status: "done",
            display: res.display || "Done",
            outputs: res.outputs || {},
            ms: roundN(nt1 - nt0, 3),
          };
          this.nodeRuntime.set(nodeId, rt);
          nodeResults[nodeId] = { title: node.title, ...rt };
        } catch (err) {
          ok = false;
          const rt = { status: "error", display: `ERR: ${err.message}`, outputs: {}, error: err.message, ms: 0 };
          this.nodeRuntime.set(nodeId, rt);
          nodeResults[nodeId] = { title: node.title, ...rt };
          break;
        }
      }

      const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const lastNodeId = order[order.length - 1];
      const report = {
        ok,
        recipeId: this.recipeId,
        recipeName: this.recipeName,
        durationMs: roundN(t1 - t0, 3),
        executionOrder: order,
        nodeResults,
        finalOutput: nodeResults[lastNodeId]?.outputs || {},
        summary: nodeResults[lastNodeId]?.display || "",
        createdElements: ctx.createdElements,
        mutatedElements: ctx.mutatedElements,
      };
      this.lastRunReport = report;
      this.render();
      if (typeof this.options.onRunComplete === "function") this.options.onRunComplete(report);
      return report;
    }

    _getPortPos(node, kind, portIndex) {
      const yBase = node.y + 42 + portIndex * 22;
      return {
        x: kind === "in" ? node.x : node.x + node.w,
        y: yBase,
      };
    }

    _hitPort(mx, my) {
      for (const n of this.nodes) {
        for (let i = 0; i < n.outputs.length; i++) {
          const p = this._getPortPos(n, "out", i);
          if (Math.hypot(mx - p.x, my - p.y) <= 10) {
            return { nodeId: n.id, kind: "out", portName: n.outputs[i].name, x: p.x, y: p.y };
          }
        }
        for (let i = 0; i < n.inputs.length; i++) {
          const p = this._getPortPos(n, "in", i);
          if (Math.hypot(mx - p.x, my - p.y) <= 10) {
            return { nodeId: n.id, kind: "in", portName: n.inputs[i].name, x: p.x, y: p.y };
          }
        }
      }
      return null;
    }

    _hitNode(mx, my) {
      for (let i = this.nodes.length - 1; i >= 0; i--) {
        const n = this.nodes[i];
        if (mx >= n.x && mx <= n.x + n.w && my >= n.y && my <= n.y + n.h) return n;
      }
      return null;
    }

    _canvasCoords(evt) {
      const rect = this.canvas.getBoundingClientRect();
      return {
        x: ((evt.clientX - rect.left) / Math.max(1, rect.width)) * (this.canvas.clientWidth || rect.width),
        y: ((evt.clientY - rect.top) / Math.max(1, rect.height)) * (this.canvas.clientHeight || rect.height),
      };
    }

    _bindEvents() {
      const onDown = (e) => {
        const pt = this._canvasCoords(e);
        this.pointerPos = pt;
        const port = this._hitPort(pt.x, pt.y);
        if (port && port.kind === "out") {
          this.connectingPort = port;
          this.render();
          return;
        }
        const node = this._hitNode(pt.x, pt.y);
        if (node) {
          this.selectedNodeId = node.id;
          this.draggingNode = node;
          this.dragOffset = { x: pt.x - node.x, y: pt.y - node.y };
          // Bring dragged node to top z-order
          const idx = this.nodes.indexOf(node);
          if (idx >= 0) {
            this.nodes.splice(idx, 1);
            this.nodes.push(node);
          }
          if (typeof this.options.onSelectNode === "function") this.options.onSelectNode(node);
          this.render();
        }
      };

      const onMove = (e) => {
        const pt = this._canvasCoords(e);
        this.pointerPos = pt;
        if (this.draggingNode) {
          this.draggingNode.x = Math.max(8, pt.x - this.dragOffset.x);
          this.draggingNode.y = Math.max(8, pt.y - this.dragOffset.y);
          this.render();
        } else if (this.connectingPort) {
          this.render();
        }
      };

      const onUp = (e) => {
        const pt = this._canvasCoords(e);
        if (this.connectingPort) {
          const hit = this._hitPort(pt.x, pt.y);
          if (hit && hit.kind === "in" && hit.nodeId !== this.connectingPort.nodeId) {
            this.connect(this.connectingPort.nodeId, this.connectingPort.portName, hit.nodeId, hit.portName);
          }
          this.connectingPort = null;
          this.render();
        }
        this.draggingNode = null;
      };

      this.canvas.addEventListener("pointerdown", onDown);
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      this._boundListeners = [
        [this.canvas, "pointerdown", onDown],
        [window, "pointermove", onMove],
        [window, "pointerup", onUp],
      ];
    }

    destroy() {
      for (const [target, ev, fn] of this._boundListeners) {
        target.removeEventListener(ev, fn);
      }
      this._boundListeners = [];
    }

    _drawRoundedRect(ctx, x, y, w, h, r) {
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.arcTo(x + w, y, x + w, y + h, r);
      ctx.arcTo(x + w, y + h, x, y + h, r);
      ctx.arcTo(x, y + h, x, y, r);
      ctx.arcTo(x, y, x + w, y, r);
      ctx.closePath();
    }

    _drawBezierWire(ctx, x0, y0, x1, y1, color, active = false) {
      const dx = Math.max(48, Math.abs(x1 - x0) * 0.5);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.bezierCurveTo(x0 + dx, y0, x1 - dx, y1, x1, y1);
      ctx.strokeStyle = active ? "rgba(56,189,248,0.28)" : "rgba(15,23,42,0.5)";
      ctx.lineWidth = active ? 6 : 4;
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.bezierCurveTo(x0 + dx, y0, x1 - dx, y1, x1, y1);
      ctx.strokeStyle = color;
      ctx.lineWidth = active ? 2.4 : 1.8;
      ctx.stroke();
      ctx.restore();
    }

    render() {
      if (!this.canvas || !this.ctx) return;
      const ctx = this.ctx;
      const dpr = (typeof window !== "undefined" && window.devicePixelRatio) ? Math.min(2, window.devicePixelRatio) : 1;
      const cssW = this.canvas.clientWidth || this.canvas.width || 760;
      const cssH = this.canvas.clientHeight || this.canvas.height || 320;
      if (this.canvas.width !== Math.round(cssW * dpr) || this.canvas.height !== Math.round(cssH * dpr)) {
        this.canvas.width = Math.round(cssW * dpr);
        this.canvas.height = Math.round(cssH * dpr);
      }

      ctx.save();
      ctx.scale(dpr, dpr);

      // Dark architectural blueprint grid
      ctx.fillStyle = "#0b111c";
      ctx.fillRect(0, 0, cssW, cssH);
      ctx.strokeStyle = "rgba(148,163,184,0.06)";
      ctx.lineWidth = 1;
      for (let gx = 0; gx < cssW; gx += 24) {
        ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, cssH); ctx.stroke();
      }
      for (let gy = 0; gy < cssH; gy += 24) {
        ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(cssW, gy); ctx.stroke();
      }

      // Draw Cubic Bezier Wires
      for (const w of this.wires) {
        const src = this.nodes.find((n) => n.id === w.fromNode);
        const dst = this.nodes.find((n) => n.id === w.toNode);
        if (!src || !dst) continue;
        const si = Math.max(0, src.outputs.findIndex((p) => p.name === w.fromPort));
        const di = Math.max(0, dst.inputs.findIndex((p) => p.name === w.toPort));
        const p0 = this._getPortPos(src, "out", si);
        const p1 = this._getPortPos(dst, "in", di);
        const rt = this.nodeRuntime.get(src.id);
        const active = rt && rt.status === "done";
        this._drawBezierWire(ctx, p0.x, p0.y, p1.x, p1.y, active ? "#38bdf8" : "#64748b", active);
      }

      // Live rubber-band wire while connecting
      if (this.connectingPort) {
        this._drawBezierWire(
          ctx,
          this.connectingPort.x, this.connectingPort.y,
          this.pointerPos.x, this.pointerPos.y,
          "#fbbf24", true
        );
      }

      // Draw Nodes
      ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      for (const n of this.nodes) {
        const pal = NODE_TYPE_COLORS[n.type] || NODE_TYPE_COLORS.action;
        const rt = this.nodeRuntime.get(n.id) || { status: "idle", display: "" };
        const selected = this.selectedNodeId === n.id;

        // Drop shadow + dark card
        ctx.save();
        ctx.shadowColor = "rgba(0,0,0,0.45)";
        ctx.shadowBlur = 10;
        ctx.shadowOffsetY = 4;
        this._drawRoundedRect(ctx, n.x, n.y, n.w, n.h, 8);
        ctx.fillStyle = "#111a2c";
        ctx.fill();
        ctx.restore();

        // Colored header bar
        ctx.save();
        this._drawRoundedRect(ctx, n.x, n.y, n.w, 24, 8);
        ctx.fillStyle = pal.header;
        ctx.fill();
        ctx.fillRect(n.x, n.y + 14, n.w, 10);
        ctx.restore();

        // Card border
        this._drawRoundedRect(ctx, n.x, n.y, n.w, n.h, 8);
        ctx.strokeStyle = rt.status === "error"
          ? "#f87171"
          : (selected ? "#38bdf8" : (rt.status === "done" ? "#34d399" : "rgba(148,163,184,0.28)"));
        ctx.lineWidth = selected ? 1.8 : 1.1;
        ctx.stroke();

        // Title & type badge
        ctx.fillStyle = "#f8fafc";
        ctx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillText(n.title.slice(0, 23), n.x + 8, n.y + 15);

        // Input ports (left)
        ctx.font = "500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        n.inputs.forEach((p, idx) => {
          const pt = this._getPortPos(n, "in", idx);
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
          ctx.fillStyle = "#0b111c";
          ctx.fill();
          ctx.strokeStyle = "#a78bfa";
          ctx.lineWidth = 1.6;
          ctx.stroke();
          ctx.fillStyle = "#cbd5e1";
          ctx.fillText(p.name, pt.x + 9, pt.y + 3);
        });

        // Output ports (right)
        n.outputs.forEach((p, idx) => {
          const pt = this._getPortPos(n, "out", idx);
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
          ctx.fillStyle = rt.status === "done" ? "#34d399" : "#38bdf8";
          ctx.fill();
          ctx.strokeStyle = "#0b111c";
          ctx.lineWidth = 1.4;
          ctx.stroke();
          ctx.fillStyle = "#cbd5e1";
          const tw = ctx.measureText(p.name).width;
          ctx.fillText(p.name, pt.x - 9 - tw, pt.y + 3);
        });

        // Live runtime port readout footer pill
        const pillY = n.y + n.h - 24;
        this._drawRoundedRect(ctx, n.x + 6, pillY, n.w - 12, 18, 4);
        ctx.fillStyle = rt.status === "done"
          ? "rgba(16,185,129,0.14)"
          : (rt.status === "error" ? "rgba(248,113,113,0.18)" : "rgba(148,163,184,0.10)");
        ctx.fill();
        ctx.fillStyle = rt.status === "done" ? "#34d399" : (rt.status === "error" ? "#f87171" : "#94a3b8");
        ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillText(String(rt.display || "").slice(0, 26), n.x + 11, pillY + 12);
      }

      // Header status watermark
      ctx.fillStyle = "rgba(148,163,184,0.75)";
      ctx.font = "700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      const statusText = this.lastRunReport
        ? `FLINT DYNAMO · ${this.recipeName} · Executed in ${this.lastRunReport.durationMs}ms · ${this.lastRunReport.summary}`
        : `FLINT DYNAMO · ${this.recipeName} · Drag nodes or ports, click ▶ Run Graph`;
      ctx.fillText(statusText, 12, cssH - 10);

      ctx.restore();
    }
  }

  // =========================================================================
  // Export Public API
  // =========================================================================

  const api = {
    // v7 — Compound Wall Assembly Designer & Room Schedule
    COMPOUND_WALL_PRESETS,
    evalCompoundWall,
    renderCompoundSectionSVG,
    generateRoomSchedule,

    // v8 — Parametric Stair/Railing & Toposolid Helpers
    STAIR_PRESETS,
    evaluateStairCode,
    buildToposolidGrid,

    // v9 — Parametric Custom 3D Family Editor + Safe Formula Engine
    FormulaError,
    evalFormula,
    CUSTOM_FAMILY_TEMPLATES,
    CustomFamilyEditor,

    // v10 — Flint Dynamo Visual Node-Graph Scripting
    DYNAMO_RECIPES,
    DynamoGraphCanvas,
  };

  if (root && typeof root === "object") {
    root.FlintBimArchDynamo = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.FlintBimArchDynamo = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof window !== "undefined" ? window : (typeof globalThis !== "undefined" ? globalThis : this));
