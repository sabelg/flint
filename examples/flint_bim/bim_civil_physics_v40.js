/*
 * Flint BIM Studio v21 -> v40 — Stream 2:
 *   Era III (v21-v30): Heavy Civil & IFC4.3 Infrastructure
 *     v21_alignment            Clothoid spiral + parabolic vertical alignment (IfcAlignment)
 *     v22_bridge               Parametric box-girder / cable-stayed IfcBridge + 3D fallback mesh
 *     v23_tunnel               TBM segmented precast IfcTunnel ring & rock-bolt calculator
 *     v24_stormwater           Rational method Q=CiA + Manning gravity pipe sizing & slope check
 *     v25_geotech              4-layer borehole stratigraphy + Terzaghi/Meyerhof pile bearing capacity
 *     v26_massHaul             Corridor cut/fill cumulative mass-haul curve & balance station
 *     v27_trafficSight         AASHTO stopping sight distance & IDM car-following corridor LOS (A..F)
 *     v28_utilityClash         Underground gas/water/fiber/power separation-distance code check
 *     v29_floodplain           100-year storm surge inundation elevation check vs live BIM elements
 *     v30_exportCityGml3       Standards-compliant OGC CityGML 3.0 XML exporter
 *
 *   Era IV (v31-v40): Deep Computational Physics & Building Engineering
 *     v31_windCfd              Wind tunnel Cp, Lawson pedestrian comfort & 2D CFD streamline SVG
 *     v32_seismicPushover      ASCE 7 Sa(T), modal T1 & Fixed-Base vs Base-Isolated pushover SVG
 *     v33_energy8760           8,760-hr annual building energy + PV + BESS dispatch & 12-mo SVG
 *     v34_daylightLeed         LEED v4.1 sDA 300/50%, ASE 1000,250, Glare DGP & heatmap SVG
 *     v35_fireSmokeAset        NFPA 92 smoke layer descent, visibility, toxic FED & ASET vs RSET
 *     v36_hygrothermalDewPoint ISO 13788 Glaser interstitial condensation T vs dew-point SVG
 *     v37_ptPunchingShear      ACI 318 PT slab tendon drape & column punching shear (vu / phi*vc)
 *     v38_aiscSteelConnection  AISC 360 bolted moment end-plate / shear-tab & base-plate checks
 *     v39_simpTopology         16x8 Q4 FEM SIMP topology optimization density field + truss/arch SVG
 *     v40_footfallVibration    AISC Design Guide 11 floor acceleration (%g) vs Office/Lab/OR limits
 *
 *   runEra3And4SelfTest        20/20 falsifiable verification suite across v21..v40
 *
 * Zero external dependencies. ES2022. Works offline in Browser & Node.
 * Exports window.FlintBimCivilPhysicsV40, globalThis.FlintBimCivilPhysicsV40, and module.exports.
 */
(function (root) {
  "use strict";

  // =========================================================================
  // 0. Shared Engineering Math, Dark-CAD SVG & BIM Element Adapter Utilities
  // =========================================================================

  const PI = Math.PI;
  const DEG2RAD = PI / 180;
  const RAD2DEG = 180 / PI;
  const GRAVITY = 9.80665;

  const CAD = {
    bg: "#0b1019",
    panel: "#101826",
    grid: "#1b283c",
    gridMajor: "#253650",
    axis: "#4b6282",
    text: "#e2e8f0",
    muted: "#94a3b8",
    cyan: "#38bdf8",
    teal: "#2dd4bf",
    green: "#22c55e",
    amber: "#f59e0b",
    orange: "#fb923c",
    rose: "#f43f5e",
    violet: "#a78bfa",
    blue: "#60a5fa",
    font: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
  };

  function nowMs() {
    if (typeof performance !== "undefined" && typeof performance.now === "function") {
      return performance.now();
    }
    return Date.now();
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function round(v, dp = 2) {
    if (!Number.isFinite(v)) return 0;
    const f = Math.pow(10, dp);
    return Math.round(v * f) / f;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function escXml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function svgHeader(w, h, title, subtitle) {
    return [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" style="background:${CAD.bg};font-family:${CAD.font};border-radius:6px;">`,
      `<rect x="0" y="0" width="${w}" height="${h}" fill="${CAD.bg}"/>`,
      `<rect x="1" y="1" width="${w - 2}" height="${h - 2}" fill="none" stroke="${CAD.gridMajor}" stroke-width="1"/>`,
      `<rect x="1" y="1" width="${w - 2}" height="32" fill="${CAD.panel}"/>`,
      `<line x1="1" y1="33" x2="${w - 1}" y2="33" stroke="${CAD.gridMajor}" stroke-width="1"/>`,
      `<text x="14" y="21" fill="${CAD.text}" font-size="12" font-weight="700">${escXml(title)}</text>`,
      subtitle
        ? `<text x="${w - 14}" y="21" text-anchor="end" fill="${CAD.muted}" font-size="10">${escXml(subtitle)}</text>`
        : "",
    ].join("");
  }

  function drawGrid(x0, y0, pw, ph, nx = 8, ny = 5) {
    let s = `<rect x="${x0}" y="${y0}" width="${pw}" height="${ph}" fill="#0d1421" stroke="${CAD.gridMajor}" stroke-width="1"/>`;
    for (let i = 1; i < nx; i++) {
      const gx = x0 + (pw * i) / nx;
      s += `<line x1="${round(gx, 1)}" y1="${y0}" x2="${round(gx, 1)}" y2="${y0 + ph}" stroke="${CAD.grid}" stroke-width="0.75"/>`;
    }
    for (let j = 1; j < ny; j++) {
      const gy = y0 + (ph * j) / ny;
      s += `<line x1="${x0}" y1="${round(gy, 1)}" x2="${x0 + pw}" y2="${round(gy, 1)}" stroke="${CAD.grid}" stroke-width="0.75"/>`;
    }
    return s;
  }

  function colorRampHeat(t) {
    const u = clamp(t, 0, 1);
    // Dark navy -> cyan -> emerald -> amber -> rose
    const stops = [
      [15, 23, 42],
      [14, 165, 233],
      [34, 197, 94],
      [245, 158, 11],
      [244, 63, 94],
    ];
    const scaled = u * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(scaled));
    const f = scaled - i;
    const r = Math.round(lerp(stops[i][0], stops[i + 1][0], f));
    const g = Math.round(lerp(stops[i][1], stops[i + 1][1], f));
    const b = Math.round(lerp(stops[i][2], stops[i + 1][2], f));
    return `rgb(${r},${g},${b})`;
  }

  // Synthesize a representative multi-storey BIM element list when none is provided
  function createDefaultBimElements() {
    const elems = [];
    const storeys = 4;
    const hStory = 3.8;
    const bx0 = -12, bx1 = 12, bz0 = -8, bz1 = 8;
    let id = 1001;
    // Foundation & ground floor slab
    elems.push({
      expressId: id++, globalId: "2V40_SLAB_L0", name: "Mat Foundation Slab",
      ifcType: "IfcSlab", storey: 0, disc: 1, cls: 1,
      x0: bx0, y0: 0.0, z0: bz0, x1: bx1, y1: 0.45, z1: bz1,
      vol: 24 * 16 * 0.45, area: 384, cost: 92000,
    });
    for (let s = 0; s < storeys; s++) {
      const y0 = s * hStory + 0.45;
      const y1 = (s + 1) * hStory;
      // Floor slab above
      elems.push({
        expressId: id++, globalId: `2V40_SLAB_L${s + 1}`, name: s === storeys - 1 ? "Roof Slab" : `PT Slab L${s + 1}`,
        ifcType: s === storeys - 1 ? "IfcRoof" : "IfcSlab", storey: s + 1, disc: 1, cls: 1,
        x0: bx0, y0: y1 - 0.25, z0: bz0, x1: bx1, y1: y1, z1: bz1,
        vol: 24 * 16 * 0.25, area: 384, cost: 74000,
      });
      // Perimeter walls (N/S/E/W)
      elems.push({
        expressId: id++, globalId: `2V40_WALL_S_${s}`, name: `South Curtain Wall L${s}`,
        ifcType: "IfcCurtainWall", storey: s, disc: 0, cls: 0,
        x0: bx0, y0, z0: bz1 - 0.25, x1: bx1, y1: y1 - 0.25, z1: bz1,
        vol: 24 * 0.25 * (hStory - 0.7), area: 24 * (hStory - 0.7), cost: 48000,
      });
      elems.push({
        expressId: id++, globalId: `2V40_WALL_N_${s}`, name: `North Wall L${s}`,
        ifcType: "IfcWall", storey: s, disc: 0, cls: 0,
        x0: bx0, y0, z0: bz0, x1: bx1, y1: y1 - 0.25, z1: bz0 + 0.28,
        vol: 24 * 0.28 * (hStory - 0.7), area: 24 * (hStory - 0.7), cost: 32000,
      });
      elems.push({
        expressId: id++, globalId: `2V40_WALL_W_${s}`, name: `West Wall L${s}`,
        ifcType: "IfcWall", storey: s, disc: 0, cls: 0,
        x0: bx0, y0, z0: bz0, x1: bx0 + 0.28, y1: y1 - 0.25, z1: bz1,
        vol: 16 * 0.28 * (hStory - 0.7), area: 16 * (hStory - 0.7), cost: 24000,
      });
      elems.push({
        expressId: id++, globalId: `2V40_WALL_E_${s}`, name: `East Wall L${s}`,
        ifcType: "IfcWall", storey: s, disc: 0, cls: 0,
        x0: bx1 - 0.28, y0, z0: bz0, x1: bx1, y1: y1 - 0.25, z1: bz1,
        vol: 16 * 0.28 * (hStory - 0.7), area: 16 * (hStory - 0.7), cost: 24000,
      });
      // Structural columns on 8m x 8m grid
      for (const cx of [-8, 0, 8]) {
        for (const cz of [-4, 4]) {
          elems.push({
            expressId: id++, globalId: `2V40_COL_${s}_${cx}_${cz}`, name: `Column C-${s}-${cx}`,
            ifcType: "IfcColumn", storey: s, disc: 1, cls: 2,
            x0: cx - 0.25, y0, z0: cz - 0.25, x1: cx + 0.25, y1: y1 - 0.25, z1: cz + 0.25,
            vol: 0.5 * 0.5 * (hStory - 0.7), area: 2.0 * (hStory - 0.7), cost: 4200,
          });
        }
      }
    }
    // Mechanical & Electrical gear on Ground Level (critical for floodplain exposure)
    elems.push({
      expressId: id++, globalId: "2V40_MEP_MDP", name: "Main Switchgear MDP-1",
      ifcType: "IfcElectricDistributionBoard", storey: 0, disc: 3, cls: 7,
      x0: -10, y0: 0.55, z0: -6, x1: -8.2, y1: 2.65, z1: -5.1,
      vol: 3.4, area: 11.2, cost: 145000,
    });
    elems.push({
      expressId: id++, globalId: "2V40_MEP_AHU", name: "Ground Chiller Plant CH-1",
      ifcType: "IfcChiller", storey: 0, disc: 2, cls: 6,
      x0: 6.5, y0: 0.55, z0: -6.5, x1: 10.2, y1: 2.8, z1: -4.2,
      vol: 19.1, area: 34.0, cost: 210000,
    });
    return elems;
  }

  function normBounds(e) {
    const x0 = Number.isFinite(e.x0) ? e.x0 : (Array.isArray(e.min) ? e.min[0] : (Number.isFinite(e.x) ? e.x : 0));
    const y0 = Number.isFinite(e.y0) ? e.y0 : (Array.isArray(e.min) ? e.min[1] : (Number.isFinite(e.elevation) ? e.elevation : 0));
    const z0 = Number.isFinite(e.z0) ? e.z0 : (Array.isArray(e.min) ? e.min[2] : (Number.isFinite(e.z) ? e.z : 0));
    const x1 = Number.isFinite(e.x1) ? e.x1 : (Array.isArray(e.max) ? e.max[0] : x0 + (e.w || e.width || 1));
    const y1 = Number.isFinite(e.y1) ? e.y1 : (Array.isArray(e.max) ? e.max[1] : y0 + (e.h || e.height || 3));
    const z1 = Number.isFinite(e.z1) ? e.z1 : (Array.isArray(e.max) ? e.max[2] : z0 + (e.d || e.depth || 1));
    return {
      x0: Math.min(x0, x1), x1: Math.max(x0, x1),
      y0: Math.min(y0, y1), y1: Math.max(y0, y1),
      z0: Math.min(z0, z1), z1: Math.max(z0, z1),
    };
  }

  function extractBuildingProfile(elements) {
    const list = Array.isArray(elements) && elements.length > 0 ? elements : createDefaultBimElements();
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;
    let slabArea = 0, totalVol = 0, totalCost = 0;
    const storeySet = new Set();
    const columns = [];
    const slabs = [];
    const walls = [];
    const curtainWalls = [];

    for (let i = 0; i < list.length; i++) {
      const e = list[i];
      const b = normBounds(e);
      if (b.x0 < minX) minX = b.x0;
      if (b.x1 > maxX) maxX = b.x1;
      if (b.y0 < minY) minY = b.y0;
      if (b.y1 > maxY) maxY = b.y1;
      if (b.z0 < minZ) minZ = b.z0;
      if (b.z1 > maxZ) maxZ = b.z1;

      const dx = Math.max(0.05, b.x1 - b.x0);
      const dy = Math.max(0.05, b.y1 - b.y0);
      const dz = Math.max(0.05, b.z1 - b.z0);
      const vol = Number.isFinite(e.vol) && e.vol > 0 ? e.vol : dx * dy * dz;
      totalVol += vol;
      totalCost += Number.isFinite(e.cost) && e.cost > 0 ? e.cost : vol * 650;
      if (Number.isFinite(e.storey)) storeySet.add(e.storey | 0);

      const t = String(e.ifcType || e.type || "").toLowerCase();
      if (t.includes("column")) {
        columns.push({ elem: e, b, c1: dx, c2: dz, h: dy, cx: (b.x0 + b.x1) * 0.5, cz: (b.z0 + b.z1) * 0.5 });
      } else if (t.includes("slab") || t.includes("floor") || t.includes("roof")) {
        const a = dx * dz;
        slabArea += a;
        slabs.push({ elem: e, b, thickness: dy, area: a, spanX: dx, spanZ: dz });
      } else if (t.includes("curtain") || t.includes("window")) {
        curtainWalls.push({ elem: e, b, area: Math.max(dx, dz) * dy });
      } else if (t.includes("wall")) {
        walls.push({ elem: e, b, area: Math.max(dx, dz) * dy });
      }
    }

    const widthX = Math.max(6, maxX - minX);
    const depthZ = Math.max(6, maxZ - minZ);
    const heightY = Math.max(3.5, maxY - minY);
    const footprintM2 = widthX * depthZ;
    const storeys = Math.max(1, storeySet.size > 0 ? Math.min(80, Math.max(storeySet.size, Math.round(heightY / 3.8))) : Math.round(heightY / 3.8));
    const gfaM2 = Math.max(footprintM2 * storeys, slabArea > 0 ? slabArea : footprintM2 * storeys);
    const typicalStoryH = heightY / storeys;
    const avgSlabThickM = slabs.length > 0
      ? clamp(slabs.reduce((acc, s) => acc + s.thickness, 0) / slabs.length, 0.15, 0.55)
      : 0.24;

    // Estimate column grid spacing from column centroids if available
    let baySpanX = clamp(widthX / Math.max(2, Math.round(widthX / 8)), 5.0, 11.5);
    let baySpanZ = clamp(depthZ / Math.max(2, Math.round(depthZ / 8)), 5.0, 11.5);
    if (columns.length >= 4) {
      const xs = Array.from(new Set(columns.map((c) => round(c.cx, 1)))).sort((a, b) => a - b);
      const zs = Array.from(new Set(columns.map((c) => round(c.cz, 1)))).sort((a, b) => a - b);
      if (xs.length >= 2) {
        const diffs = [];
        for (let i = 1; i < xs.length; i++) if (xs[i] - xs[i - 1] > 2.0) diffs.push(xs[i] - xs[i - 1]);
        if (diffs.length) baySpanX = clamp(diffs.reduce((a, b) => a + b, 0) / diffs.length, 4.5, 13.0);
      }
      if (zs.length >= 2) {
        const diffs = [];
        for (let i = 1; i < zs.length; i++) if (zs[i] - zs[i - 1] > 2.0) diffs.push(zs[i] - zs[i - 1]);
        if (diffs.length) baySpanZ = clamp(diffs.reduce((a, b) => a + b, 0) / diffs.length, 4.5, 13.0);
      }
    }

    const totalWallArea = walls.reduce((a, w) => a + w.area, 0) + curtainWalls.reduce((a, w) => a + w.area, 0);
    const cwArea = curtainWalls.reduce((a, w) => a + w.area, 0);
    const estimatedWwr = totalWallArea > 10 ? clamp(cwArea / totalWallArea + 0.18, 0.22, 0.78) : 0.42;

    return {
      elements: list,
      count: list.length,
      minX, maxX, minY, maxY, minZ, maxZ,
      widthX, depthZ, heightY,
      footprintM2, gfaM2, storeys, typicalStoryH,
      avgSlabThickM, baySpanX, baySpanZ,
      totalVol, totalCost, estimatedWwr,
      columns, slabs, walls, curtainWalls,
    };
  }

  // 3D Procedural Mesh Builder (for v22_bridge fallback mesh)
  class MeshBuilder {
    constructor() {
      this.pos = [];
      this.nrm = [];
      this.uv = [];
      this.idx = [];
    }
    addQuad(p0, p1, p2, p3, n, uScale = 1, vScale = 1) {
      const base = this.pos.length / 3;
      const pts = [p0, p1, p2, p3];
      const uvs = [[0, 0], [uScale, 0], [uScale, vScale], [0, vScale]];
      for (let i = 0; i < 4; i++) {
        this.pos.push(pts[i][0], pts[i][1], pts[i][2]);
        this.nrm.push(n[0], n[1], n[2]);
        this.uv.push(uvs[i][0], uvs[i][1]);
      }
      this.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
    }
    addBox(x0, y0, z0, x1, y1, z1) {
      const a0 = Math.min(x0, x1), a1 = Math.max(x0, x1);
      const b0 = Math.min(y0, y1), b1 = Math.max(y0, y1);
      const c0 = Math.min(z0, z1), c1 = Math.max(z0, z1);
      // +Z
      this.addQuad([a0, b0, c1], [a1, b0, c1], [a1, b1, c1], [a0, b1, c1], [0, 0, 1]);
      // -Z
      this.addQuad([a1, b0, c0], [a0, b0, c0], [a0, b1, c0], [a1, b1, c0], [0, 0, -1]);
      // +X
      this.addQuad([a1, b0, c1], [a1, b0, c0], [a1, b1, c0], [a1, b1, c1], [1, 0, 0]);
      // -X
      this.addQuad([a0, b0, c0], [a0, b0, c1], [a0, b1, c1], [a0, b1, c0], [-1, 0, 0]);
      // +Y
      this.addQuad([a0, b1, c1], [a1, b1, c1], [a1, b1, c0], [a0, b1, c0], [0, 1, 0]);
      // -Y
      this.addQuad([a0, b0, c0], [a1, b0, c0], [a1, b0, c1], [a0, b0, c1], [0, -1, 0]);
    }
    addTube(pA, pB, radius = 0.14, segs = 6) {
      const dx = pB[0] - pA[0], dy = pB[1] - pA[1], dz = pB[2] - pA[2];
      const len = Math.hypot(dx, dy, dz);
      if (len < 1e-4) return;
      const tx = dx / len, ty = dy / len, tz = dz / len;
      // Pick arbitrary orthogonal basis
      let rx = Math.abs(ty) < 0.9 ? 0 : 1;
      let ry = Math.abs(ty) < 0.9 ? 1 : 0;
      let rz = 0;
      // u = normalize(cross(t, r))
      let ux = ty * rz - tz * ry, uy = tz * rx - tx * rz, uz = tx * ry - ty * rx;
      const ul = Math.hypot(ux, uy, uz) || 1;
      ux /= ul; uy /= ul; uz /= ul;
      // v = cross(t, u)
      const vx = ty * uz - tz * uy, vy = tz * ux - tx * uz, vz = tx * uy - ty * ux;
      const ringA = [], ringB = [], norms = [];
      for (let i = 0; i < segs; i++) {
        const ang = (2 * PI * i) / segs;
        const ca = Math.cos(ang), sa = Math.sin(ang);
        const nx = ux * ca + vx * sa, ny = uy * ca + vy * sa, nz = uz * ca + vz * sa;
        norms.push([nx, ny, nz]);
        ringA.push([pA[0] + nx * radius, pA[1] + ny * radius, pA[2] + nz * radius]);
        ringB.push([pB[0] + nx * radius, pB[1] + ny * radius, pB[2] + nz * radius]);
      }
      for (let i = 0; i < segs; i++) {
        const j = (i + 1) % segs;
        const n = norms[i];
        this.addQuad(ringA[i], ringA[j], ringB[j], ringB[i], n, 1, 1);
      }
    }
    build() {
      return {
        positions: new Float32Array(this.pos),
        normals: new Float32Array(this.nrm),
        uvs: new Float32Array(this.uv),
        indices: new Uint32Array(this.idx),
        vertexCount: this.pos.length / 3,
        triangleCount: this.idx.length / 3,
      };
    }
  }

  // =========================================================================
  // ERA III — HEAVY CIVIL & IFC4.3 INFRASTRUCTURE (v21–v30)
  // =========================================================================

  // -------------------------------------------------------------------------
  // v21: Clothoid Spiral + Parabolic Vertical Alignment (IFC4.3 IfcAlignment)
  // -------------------------------------------------------------------------
  function v21_alignment(opts = {}) {
    const V = clamp(Number(opts.designSpeedKph ?? 100), 40, 160);
    const R = clamp(Number(opts.radiusM ?? 450), 80, 3000);
    const Ls = clamp(Number(opts.spiralLenM ?? 120), 30, 400);
    const deflectionDeg = clamp(Number(opts.deflectionDeg ?? 36), 8, 120);
    const totalLenM = clamp(Number(opts.totalLenM ?? 1200), 400, 5000);
    const stepM = clamp(Number(opts.stepM ?? 25), 5, 100);
    const g1Pct = Number(opts.grade1Pct ?? 2.4);
    const g2Pct = Number(opts.grade2Pct ?? -1.8);
    const startElevM = Number(opts.startElevM ?? 102.0);
    const eMaxPct = clamp(Number(opts.eMaxPct ?? 8.0), 4.0, 10.0);
    const normalCrownPct = -2.0;

    // Clothoid spiral parameter A = sqrt(R * Ls)
    const clothoidA = Math.sqrt(R * Ls);
    const tauS = Ls / (2 * R); // spiral deflection angle (rad)
    const totalDeltaRad = deflectionDeg * DEG2RAD;
    const circularAngle = Math.max(0.05, totalDeltaRad - 2 * tauS);
    const Lc = R * circularAngle;
    const leadTangent = Math.max(80, (totalLenM - (2 * Ls + Lc)) * 0.5);
    const actualTotalLen = Math.max(totalLenM, 2 * leadTangent + 2 * Ls + Lc);

    // AASHTO superelevation e = V^2 / (127 * R) - f_s
    const fs = clamp(0.18 - 0.0006 * V, 0.08, 0.16);
    const eRawPct = ((V * V) / (127 * R) - fs) * 100;
    const maxSuperelevationPct = round(clamp(Math.max(2.0, eRawPct), 2.0, eMaxPct), 2);

    // Parabolic vertical curve
    const Agrade = Math.abs(g2Pct - g1Pct);
    const pviStation = actualTotalLen * 0.5;
    const Lv = clamp(Number(opts.verticalCurveLenM ?? 360), 100, actualTotalLen * 0.7);
    const bvcStation = pviStation - Lv * 0.5;
    const evcStation = pviStation + Lv * 0.5;
    const kValue = Agrade > 1e-4 ? Lv / Agrade : 999;
    // AASHTO SSD-based K_min (crest curve approx)
    const ssdM = 0.278 * V * 2.5 + (V * V) / (254 * (3.4 / GRAVITY));
    const isCrest = g2Pct < g1Pct;
    const minKRequired = isCrest ? (ssdM * ssdM) / 658 : (ssdM * ssdM) / (120 + 3.5 * ssdM);
    const kPass = kValue >= minKRequired;

    // Build horizontal & vertical station points by numerical integration of heading
    const stTS = leadTangent;
    const stSC = stTS + Ls;
    const stCS = stSC + Lc;
    const stST = stCS + Ls;

    const stationPoints = [];
    const subSteps = 5;
    let curX = 0, curY = 0, heading = 0;
    let prevS = 0;

    function curvatureAt(s) {
      if (s < stTS || s > stST) return 0;
      if (s < stSC) return ((s - stTS) / Ls) / R;
      if (s <= stCS) return 1 / R;
      return ((stST - s) / Ls) / R;
    }

    function superelevAt(s) {
      if (s <= stTS || s >= stST) return normalCrownPct;
      if (s < stSC) return lerp(normalCrownPct, maxSuperelevationPct, (s - stTS) / Ls);
      if (s <= stCS) return maxSuperelevationPct;
      return lerp(maxSuperelevationPct, normalCrownPct, (s - stCS) / Ls);
    }

    function segmentName(s) {
      if (s < stTS) return "TANGENT_IN";
      if (s < stSC) return "CLOTHOID_IN";
      if (s <= stCS) return "CIRCULAR_ARC";
      if (s <= stST) return "CLOTHOID_OUT";
      return "TANGENT_OUT";
    }

    function verticalElev(s) {
      const g1 = g1Pct / 100;
      const g2 = g2Pct / 100;
      const zBVC = startElevM + g1 * bvcStation;
      if (s <= bvcStation) return startElevM + g1 * s;
      if (s <= evcStation) {
        const dx = s - bvcStation;
        return zBVC + g1 * dx + ((g2 - g1) / (2 * Lv)) * dx * dx;
      }
      const zEVC = zBVC + g1 * Lv + 0.5 * (g2 - g1) * Lv;
      return zEVC + g2 * (s - evcStation);
    }

    function verticalGradePct(s) {
      if (s <= bvcStation) return g1Pct;
      if (s >= evcStation) return g2Pct;
      return g1Pct + ((g2Pct - g1Pct) * (s - bvcStation)) / Lv;
    }

    const nPts = Math.ceil(actualTotalLen / stepM);
    for (let i = 0; i <= nPts; i++) {
      const s = Math.min(actualTotalLen, i * stepM);
      if (i > 0) {
        const ds = (s - prevS) / subSteps;
        for (let k = 0; k < subSteps; k++) {
          const sm = prevS + (k + 0.5) * ds;
          const kap = curvatureAt(sm);
          heading += kap * ds;
          curX += Math.cos(heading) * ds;
          curY += Math.sin(heading) * ds;
        }
        prevS = s;
      }
      const elev = verticalElev(s);
      const groundElev = startElevM + 1.8 * Math.sin(s * 0.0052) + 3.2 * Math.sin(s * 0.0021) + 0.003 * s;
      stationPoints.push({
        station: round(s, 1),
        stationLabel: `${Math.floor(s / 100)}+${String(Math.round(s % 100)).padStart(2, "0")}`,
        x: round(curX, 2),
        y: round(curY, 2),
        elev: round(elev, 3),
        groundElev: round(groundElev, 3),
        gradePct: round(verticalGradePct(s), 2),
        curvature: round(curvatureAt(s), 6),
        superelevationPct: round(superelevAt(s), 2),
        segment: segmentName(s),
      });
    }

    // Build dark-CAD Longitudinal Profile + Horizontal Plan + Superelevation SVG
    const W = 760, H = 400;
    let svg = svgHeader(
      W, H,
      `v21 · IFC4.3 IfcAlignment — Clothoid Spiral (A=${round(clothoidA, 1)}m) & Parabolic Profile`,
      `V=${V} km/h | R=${R}m | e_max=${maxSuperelevationPct}% | K=${round(kValue, 1)} (${kPass ? "PASS" : "CHECK"})`
    );

    // Top panel: Longitudinal Vertical Profile
    const px = 56, py = 48, pw = 684, ph = 152;
    svg += drawGrid(px, py, pw, ph, 10, 4);
    const elevs = stationPoints.flatMap((p) => [p.elev, p.groundElev]);
    const minE = Math.floor(Math.min(...elevs) - 2);
    const maxE = Math.ceil(Math.max(...elevs) + 2);
    const sx = (s) => px + (s / actualTotalLen) * pw;
    const sy = (e) => py + ph - ((e - minE) / Math.max(1, maxE - minE)) * ph;

    const groundPts = stationPoints.map((p) => `${round(sx(p.station), 1)},${round(sy(p.groundElev), 1)}`).join(" ");
    const gradePts = stationPoints.map((p) => `${round(sx(p.station), 1)},${round(sy(p.elev), 1)}`).join(" ");
    svg += `<polyline points="${groundPts}" fill="none" stroke="${CAD.amber}" stroke-width="1.5" stroke-dasharray="5,3"/>`;
    svg += `<polyline points="${gradePts}" fill="none" stroke="${CAD.cyan}" stroke-width="2.4"/>`;
    // BVC / PVI / EVC vertical markers
    for (const [label, st] of [["BVC", bvcStation], ["PVI", pviStation], ["EVC", evcStation]]) {
      const mx = sx(st);
      svg += `<line x1="${round(mx, 1)}" y1="${py}" x2="${round(mx, 1)}" y2="${py + ph}" stroke="${CAD.violet}" stroke-width="1" stroke-dasharray="3,3"/>`;
      svg += `<text x="${round(mx + 3, 1)}" y="${py + 12}" fill="${CAD.violet}" font-size="9">${label} ${Math.round(st)}m</text>`;
    }
    svg += `<text x="${px - 6}" y="${py + 10}" text-anchor="end" fill="${CAD.muted}" font-size="9">${maxE}m</text>`;
    svg += `<text x="${px - 6}" y="${py + ph}" text-anchor="end" fill="${CAD.muted}" font-size="9">${minE}m</text>`;
    svg += `<text x="${px + 8}" y="${py + ph - 6}" fill="${CAD.cyan}" font-size="9">━ Design Grade (${g1Pct}% → ${g2Pct}%)</text>`;
    svg += `<text x="${px + 210}" y="${py + ph - 6}" fill="${CAD.amber}" font-size="9">┅ Existing Ground</text>`;

    // Bottom-left: Horizontal Plan View (Clothoid colored)
    const hx = 56, hy = 222, hw = 340, hh = 152;
    svg += drawGrid(hx, hy, hw, hh, 6, 4);
    const xs = stationPoints.map((p) => p.x);
    const ys = stationPoints.map((p) => p.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const spanH = Math.max(maxX - minX, maxY - minY, 1);
    const mapHx = (x) => hx + 16 + ((x - minX) / spanH) * (hw - 32);
    const mapHy = (y) => hy + hh - 16 - ((y - minY) / spanH) * (hh - 32);
    const segColor = {
      TANGENT_IN: CAD.muted, CLOTHOID_IN: CAD.amber,
      CIRCULAR_ARC: CAD.cyan, CLOTHOID_OUT: CAD.amber, TANGENT_OUT: CAD.muted,
    };
    for (let i = 1; i < stationPoints.length; i++) {
      const a = stationPoints[i - 1], b = stationPoints[i];
      svg += `<line x1="${round(mapHx(a.x), 1)}" y1="${round(mapHy(a.y), 1)}" x2="${round(mapHx(b.x), 1)}" y2="${round(mapHy(b.y), 1)}" stroke="${segColor[b.segment] || CAD.cyan}" stroke-width="2.5"/>`;
    }
    svg += `<text x="${hx + 8}" y="${hy + 14}" fill="${CAD.text}" font-size="10" font-weight="600">Horizontal Plan (Clothoid Spirals in Amber)</text>`;

    // Bottom-right: Superelevation Transition Diagram
    const ex = 416, ey = 222, ew = 324, eh = 152;
    svg += drawGrid(ex, ey, ew, eh, 6, 4);
    const seY = (pct) => ey + eh - ((pct + 4) / (eMaxPct + 6)) * eh;
    const seZero = seY(0);
    svg += `<line x1="${ex}" y1="${round(seZero, 1)}" x2="${ex + ew}" y2="${round(seZero, 1)}" stroke="${CAD.axis}" stroke-width="1"/>`;
    const sePts = stationPoints.map((p) => `${round(ex + (p.station / actualTotalLen) * ew, 1)},${round(seY(p.superelevationPct), 1)}`).join(" ");
    svg += `<polyline points="${sePts}" fill="none" stroke="${CAD.green}" stroke-width="2.2"/>`;
    svg += `<text x="${ex + 8}" y="${ey + 14}" fill="${CAD.text}" font-size="10" font-weight="600">Superelevation Runoff (e_max = ${maxSuperelevationPct}%)</text>`;
    svg += `<text x="${ex + ew - 8}" y="${ey + eh - 6}" text-anchor="end" fill="${CAD.green}" font-size="9">TS ${Math.round(stTS)}m · SC ${Math.round(stSC)}m · CS ${Math.round(stCS)}m · ST ${Math.round(stST)}m</text>`;
    svg += `</svg>`;

    return {
      version: "v21",
      ifcEntity: "IfcAlignment",
      designSpeedKph: V,
      radiusM: R,
      spiralLenM: Ls,
      clothoidA: round(clothoidA, 2),
      circularArcLenM: round(Lc, 2),
      totalLengthM: round(actualTotalLen, 1),
      maxSuperelevationPct,
      verticalCurve: {
        type: isCrest ? "CREST_PARABOLA" : "SAG_PARABOLA",
        grade1Pct: g1Pct,
        grade2Pct: g2Pct,
        lengthM: Lv,
        bvcStation: round(bvcStation, 1),
        pviStation: round(pviStation, 1),
        evcStation: round(evcStation, 1),
        kValue: round(kValue, 2),
        minKRequired: round(minKRequired, 2),
        kPass,
      },
      stationPoints,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v22: Parametric Box-Girder / Cable-Stayed IfcBridge + 3D Fallback Mesh
  // -------------------------------------------------------------------------
  function v22_bridge(opts = {}) {
    const bridgeType = opts.bridgeType === "cable_stayed" ? "cable_stayed" : "box_girder";
    const spanM = clamp(Number(opts.spanM ?? (bridgeType === "cable_stayed" ? 160 : 90)), 30, 450);
    const spans = clamp(Math.round(Number(opts.spans ?? 3)), 1, 7);
    const deckWidthM = clamp(Number(opts.deckWidthM ?? 16.4), 8, 36);
    const girderDepthM = clamp(Number(opts.girderDepthM ?? (bridgeType === "cable_stayed" ? 2.6 : spanM / 22)), 1.6, 8.0);
    const pierHeightM = clamp(Number(opts.pierHeightM ?? 18.0), 6, 80);
    const pylonHeightM = bridgeType === "cable_stayed"
      ? clamp(Number(opts.pylonHeightM ?? spanM * 0.28), 25, 160)
      : 0;
    const fcMpa = clamp(Number(opts.fcMpa ?? 50), 30, 80);

    const totalLengthM = bridgeType === "cable_stayed" ? spanM * 1.8 : spanM * spans;
    // Box-girder cross-section mechanics
    const tTop = 0.28, tBot = 0.32, tWeb = 0.45, nWebs = 2;
    const botWidth = deckWidthM * 0.56;
    const webH = Math.max(0.8, girderDepthM - tTop - tBot);
    const areaSectionM2 = deckWidthM * tTop + botWidth * tBot + nWebs * tWeb * webH;
    const yBar = (
      deckWidthM * tTop * (girderDepthM - tTop * 0.5) +
      botWidth * tBot * (tBot * 0.5) +
      nWebs * tWeb * webH * (tBot + webH * 0.5)
    ) / areaSectionM2;
    const Ix = (
      (deckWidthM * Math.pow(tTop, 3)) / 12 + deckWidthM * tTop * Math.pow(girderDepthM - tTop * 0.5 - yBar, 2) +
      (botWidth * Math.pow(tBot, 3)) / 12 + botWidth * tBot * Math.pow(yBar - tBot * 0.5, 2) +
      nWebs * ((tWeb * Math.pow(webH, 3)) / 12 + tWeb * webH * Math.pow(tBot + webH * 0.5 - yBar, 2))
    );
    const EcGpa = 4.7 * Math.sqrt(fcMpa); // ACI/AASHTO approx GPa
    const wDeadKnM = areaSectionM2 * 25.0 + deckWidthM * 3.2; // concrete + wearing surface/barriers
    const nLanes = Math.max(2, Math.floor((deckWidthM - 2.0) / 3.6));
    const wLiveKnM = nLanes * 9.3 * 1.15; // AASHTO HL-93 lane load + dynamic allowance
    const effSpan = bridgeType === "cable_stayed" ? spanM * 0.34 : spanM * 0.82; // effective continuous/cable-supported moment span
    const momentMuKnM = (1.25 * wDeadKnM + 1.75 * wLiveKnM) * effSpan * effSpan / 10.0;
    const maxFlexStressMpa = (momentMuKnM * 1e-3 * Math.max(yBar, girderDepthM - yBar)) / Ix;
    const liveDeflectionMm = (5 * wLiveKnM * Math.pow(effSpan, 4)) / (384 * EcGpa * 1e6 * Ix) * 1000;
    const deflectionLimitMm = (spanM * 1000) / 800;
    const deflectionPass = liveDeflectionMm <= deflectionLimitMm;

    const concreteVolM3 = areaSectionM2 * totalLengthM + (spans - 1) * pierHeightM * (deckWidthM * 0.45 * 2.2) + pylonHeightM * 18;
    const steelTons = concreteVolM3 * (bridgeType === "cable_stayed" ? 0.165 : 0.135);
    const cablePairsPerPylon = bridgeType === "cable_stayed" ? 6 : 0;
    const maxCableTensionKn = bridgeType === "cable_stayed"
      ? ((wDeadKnM + wLiveKnM) * (spanM / (2 * cablePairsPerPylon))) / Math.sin(32 * DEG2RAD)
      : 0;

    // Build real 3D fallback mesh (positions, normals, uvs, indices)
    const mb = new MeshBuilder();
    const xStart = -totalLengthM * 0.5;
    const deckY = pierHeightM;
    // Main deck slab & lower box spine
    mb.addBox(xStart, deckY + girderDepthM - tTop, -deckWidthM * 0.5, xStart + totalLengthM, deckY + girderDepthM, deckWidthM * 0.5);
    mb.addBox(xStart, deckY, -botWidth * 0.5, xStart + totalLengthM, deckY + girderDepthM - tTop, botWidth * 0.5);
    // Twin Jersey parapets
    mb.addBox(xStart, deckY + girderDepthM, -deckWidthM * 0.5, xStart + totalLengthM, deckY + girderDepthM + 1.1, -deckWidthM * 0.5 + 0.45);
    mb.addBox(xStart, deckY + girderDepthM, deckWidthM * 0.5 - 0.45, xStart + totalLengthM, deckY + girderDepthM + 1.1, deckWidthM * 0.5);
    // Abutments at ends
    mb.addBox(xStart - 3.5, 0, -deckWidthM * 0.52, xStart + 0.5, deckY + girderDepthM, deckWidthM * 0.52);
    mb.addBox(xStart + totalLengthM - 0.5, 0, -deckWidthM * 0.52, xStart + totalLengthM + 3.5, deckY + girderDepthM, deckWidthM * 0.52);

    const pierPositions = [];
    if (bridgeType === "cable_stayed") {
      const px1 = -spanM * 0.5, px2 = spanM * 0.5;
      pierPositions.push(px1, px2);
      for (const px of pierPositions) {
        // Twin pylon legs + crossbeams
        const zLeg = deckWidthM * 0.5 + 1.2;
        mb.addBox(px - 1.6, 0, -zLeg - 1.2, px + 1.6, deckY + pylonHeightM, -zLeg + 1.2);
        mb.addBox(px - 1.6, 0, zLeg - 1.2, px + 1.6, deckY + pylonHeightM, zLeg + 1.2);
        mb.addBox(px - 1.4, deckY - 2.0, -zLeg, px + 1.4, deckY, zLeg);
        mb.addBox(px - 1.2, deckY + pylonHeightM - 3.0, -zLeg, px + 1.2, deckY + pylonHeightM - 0.8, zLeg);
        // Stay cables on both faces & both sides
        for (let k = 1; k <= cablePairsPerPylon; k++) {
          const anchorY = deckY + pylonHeightM * (0.48 + 0.46 * (k / cablePairsPerPylon));
          const deckOffset = (spanM * 0.46) * (k / cablePairsPerPylon);
          for (const side of [-1, 1]) {
            const zc = side * (deckWidthM * 0.48);
            mb.addTube([px, anchorY, side * zLeg], [px + deckOffset, deckY + girderDepthM, zc], 0.14, 6);
            mb.addTube([px, anchorY, side * zLeg], [px - deckOffset * 0.82, deckY + girderDepthM, zc], 0.14, 6);
          }
        }
      }
    } else {
      for (let i = 1; i < spans; i++) {
        const px = xStart + i * spanM;
        pierPositions.push(px);
        // Pier cap + twin columns + footing
        mb.addBox(px - 1.8, deckY - 1.6, -botWidth * 0.62, px + 1.8, deckY, botWidth * 0.62);
        mb.addBox(px - 1.2, 0, -botWidth * 0.42, px + 1.2, deckY - 1.6, -botWidth * 0.12);
        mb.addBox(px - 1.2, 0, botWidth * 0.12, px + 1.2, deckY - 1.6, botWidth * 0.42);
        mb.addBox(px - 3.2, -1.5, -botWidth * 0.68, px + 3.2, 0, botWidth * 0.68);
      }
    }
    const mesh = mb.build();

    // Dark-CAD Bridge Elevation SVG
    const W = 760, H = 300;
    let svg = svgHeader(
      W, H,
      `v22 · IFC4.3 IfcBridge — ${bridgeType === "cable_stayed" ? "Cable-Stayed" : "Prestressed Box-Girder"} (${round(totalLengthM, 0)}m)`,
      `Span ${spanM}m | Width ${deckWidthM}m | Ix=${round(Ix, 2)} m⁴ | δ=${round(liveDeflectionMm, 1)}mm (${deflectionPass ? "PASS" : "FAIL"})`
    );
    const px0 = 40, py0 = 48, pw = 680, ph = 226;
    svg += drawGrid(px0, py0, pw, ph, 10, 5);
    const maxYPlot = deckY + pylonHeightM + girderDepthM + 8;
    const mapX = (x) => px0 + 24 + ((x - xStart) / totalLengthM) * (pw - 48);
    const mapY = (y) => py0 + ph - 18 - (y / Math.max(10, maxYPlot)) * (ph - 36);
    // Ground & water line
    svg += `<line x1="${px0}" y1="${round(mapY(0), 1)}" x2="${px0 + pw}" y2="${round(mapY(0), 1)}" stroke="${CAD.cyan}" stroke-width="1.2" stroke-dasharray="4,3"/>`;
    // Deck box
    const dTop = mapY(deckY + girderDepthM), dBot = mapY(deckY);
    svg += `<rect x="${round(mapX(xStart), 1)}" y="${round(dTop, 1)}" width="${round(mapX(xStart + totalLengthM) - mapX(xStart), 1)}" height="${round(Math.max(4, dBot - dTop), 1)}" fill="#1e3a5f" stroke="${CAD.cyan}" stroke-width="1.5"/>`;
    for (const pLoc of pierPositions) {
      const cx = mapX(pLoc);
      svg += `<rect x="${round(cx - 5, 1)}" y="${round(dBot, 1)}" width="10" height="${round(mapY(0) - dBot, 1)}" fill="#334155" stroke="${CAD.muted}" stroke-width="1.2"/>`;
      if (bridgeType === "cable_stayed") {
        const topPy = mapY(deckY + pylonHeightM);
        svg += `<rect x="${round(cx - 4, 1)}" y="${round(topPy, 1)}" width="8" height="${round(dTop - topPy, 1)}" fill="#475569" stroke="${CAD.amber}" stroke-width="1.2"/>`;
        for (let k = 1; k <= cablePairsPerPylon; k++) {
          const ay = mapY(deckY + pylonHeightM * (0.48 + 0.46 * (k / cablePairsPerPylon)));
          const dx = (spanM * 0.46) * (k / cablePairsPerPylon);
          svg += `<line x1="${round(cx, 1)}" y1="${round(ay, 1)}" x2="${round(mapX(pLoc + dx), 1)}" y2="${round(dTop, 1)}" stroke="${CAD.teal}" stroke-width="1"/>`;
          svg += `<line x1="${round(cx, 1)}" y1="${round(ay, 1)}" x2="${round(mapX(pLoc - dx * 0.82), 1)}" y2="${round(dTop, 1)}" stroke="${CAD.teal}" stroke-width="1"/>`;
        }
      }
    }
    svg += `<text x="${px0 + 10}" y="${py0 + ph - 4}" fill="${CAD.muted}" font-size="9">Mesh: ${mesh.vertexCount} verts / ${mesh.triangleCount} tris | Concrete: ${round(concreteVolM3, 0)} m³ | Steel: ${round(steelTons, 0)} t</text>`;
    svg += `</svg>`;

    return {
      version: "v22",
      ifcEntity: "IfcBridge",
      bridgeType,
      spans,
      spanM,
      totalLengthM: round(totalLengthM, 1),
      deckWidthM,
      girderDepthM: round(girderDepthM, 2),
      pierHeightM,
      pylonHeightM: round(pylonHeightM, 1),
      section: {
        areaM2: round(areaSectionM2, 2),
        centroidYM: round(yBar, 2),
        IxM4: round(Ix, 3),
        EcGpa: round(EcGpa, 1),
      },
      structural: {
        deadLoadKnM: round(wDeadKnM, 1),
        liveLoadKnM: round(wLiveKnM, 1),
        designMomentMuKnM: round(momentMuKnM, 0),
        maxFlexStressMpa: round(maxFlexStressMpa, 2),
        liveDeflectionMm: round(liveDeflectionMm, 2),
        deflectionLimitMm: round(deflectionLimitMm, 2),
        deflectionPass,
        maxCableTensionKn: round(maxCableTensionKn, 1),
      },
      quantities: {
        concreteVolM3: round(concreteVolM3, 1),
        steelTons: round(steelTons, 1),
      },
      ifcParts: ["SUPERSTRUCTURE", "SUBSTRUCTURE", "ABUTMENT", "PIER"].concat(bridgeType === "cable_stayed" ? ["PYLON", "STAY_CABLE"] : []),
      mesh,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v23: TBM Segmented Precast IfcTunnel Ring Calculator
  // -------------------------------------------------------------------------
  function v23_tunnel(opts = {}) {
    const excavatedDiaM = clamp(Number(opts.excavatedDiaM ?? 10.8), 4.0, 18.0);
    const overburdenM = clamp(Number(opts.overburdenM ?? 32.0), 6.0, 200.0);
    const unitWeightKnM3 = clamp(Number(opts.unitWeightKnM3 ?? 22.5), 16.0, 28.0);
    const k0 = clamp(Number(opts.k0 ?? 0.65), 0.35, 1.5);
    const waterTableDepthM = clamp(Number(opts.waterTableDepthM ?? 8.0), 0.0, overburdenM);
    const tunnelLengthM = clamp(Number(opts.tunnelLengthM ?? 1400), 50, 20000);
    const ringWidthM = clamp(Number(opts.ringWidthM ?? 1.6), 1.0, 2.4);
    const fcMpa = clamp(Number(opts.fcMpa ?? 50), 35, 80);
    const rmr = clamp(Number(opts.rmr ?? 58), 15, 95);
    const segmentsPerRing = clamp(Math.round(Number(opts.segmentsPerRing ?? 7)), 5, 11);

    const radiusExc = excavatedDiaM * 0.5;
    // Overburden vertical stress at crown & springline
    const depthSpringline = overburdenM + radiusExc;
    const overburdenStressMpa = (unitWeightKnM3 * depthSpringline) / 1000;
    const waterHeadM = Math.max(0, depthSpringline - waterTableDepthM);
    const hydrostaticPressureMpa = (9.81 * waterHeadM) / 1000;
    const effectiveStressMpa = Math.max(0.05, overburdenStressMpa - hydrostaticPressureMpa);

    // Precast lining ring thickness (empirical D/22..D/18 adjusted by stress & RMR)
    const baseThickM = Math.max(0.28, excavatedDiaM / 22);
    const stressAdj = Math.max(1.0, overburdenStressMpa / 0.65);
    const rmrAdj = rmr < 45 ? 1.22 : rmr < 65 ? 1.08 : 1.0;
    const ringThicknessM = round(clamp(baseThickM * Math.pow(stressAdj, 0.32) * rmrAdj, 0.28, 0.85), 3);
    const ringThicknessMm = Math.round(ringThicknessM * 1000);
    const tailVoidGapM = clamp(Number(opts.tailVoidGapM ?? 0.16), 0.10, 0.25);
    const outerLiningDiaM = excavatedDiaM - 2 * tailVoidGapM;
    const innerDiaM = round(outerLiningDiaM - 2 * ringThicknessM, 3);
    const meanRadius = (outerLiningDiaM + innerDiaM) * 0.25;

    // Muir Wood elastic thrust & bending moment
    const pAvgMpa = 0.5 * (1 + k0) * effectiveStressMpa + hydrostaticPressureMpa;
    const pDevMpa = 0.5 * Math.abs(1 - k0) * effectiveStressMpa;
    const hoopThrustKnM = pAvgMpa * 1000 * meanRadius; // kN per m of tunnel
    const bendingMomentKnM = 0.16 * pDevMpa * 1000 * meanRadius * meanRadius; // kN·m/m
    const axialStressMpa = hoopThrustKnM / (ringThicknessM * 1000);
    const flexStressMpa = (6 * bendingMomentKnM) / (ringThicknessM * ringThicknessM * 1000);
    const phiFc = 0.65 * 0.85 * fcMpa;
    const ringUtilization = (axialStressMpa + flexStressMpa) / phiFc;

    // Rock bolts (supplemental portal / crown stabilization pattern)
    const boltLengthM = round(2.0 + 0.15 * excavatedDiaM, 2);
    const boltSpacingM = rmr < 40 ? 1.2 : rmr < 65 ? 1.6 : 2.2;
    const crownArcM = PI * excavatedDiaM * 0.55;
    const boltsPerRing = Math.max(4, Math.ceil(crownArcM / boltSpacingM));
    const ringCount = Math.ceil(tunnelLengthM / ringWidthM);
    const totalRockBolts = boltsPerRing * Math.ceil(tunnelLengthM / boltSpacingM);

    // Annular tail-void backfill grout volume (with 1.15 overbreak factor)
    const groutAreaM2 = (PI / 4) * (excavatedDiaM * excavatedDiaM - outerLiningDiaM * outerLiningDiaM);
    const groutVolPerRingM3 = groutAreaM2 * ringWidthM * 1.15;
    const groutVolM3 = groutVolPerRingM3 * ringCount;

    // Dark-CAD TBM Segmental Ring Cross-Section SVG
    const W = 720, H = 340;
    let svg = svgHeader(
      W, H,
      `v23 · IFC4.3 IfcTunnel — TBM Precast Segmental Ring (Ø${excavatedDiaM}m, ${segmentsPerRing} Segs)`,
      `σv=${round(overburdenStressMpa, 2)} MPa | t=${ringThicknessMm}mm | Grout=${round(groutVolM3, 0)} m³`
    );
    const cx = 190, cy = 190, scale = 110 / radiusExc;
    const rExcPx = radiusExc * scale;
    const rOutPx = (outerLiningDiaM * 0.5) * scale;
    const rInPx = (innerDiaM * 0.5) * scale;

    // Grout annulus + precast concrete ring + excavated boundary
    svg += `<circle cx="${cx}" cy="${cy}" r="${round(rExcPx, 1)}" fill="#1e293b" stroke="${CAD.amber}" stroke-width="1.5" stroke-dasharray="5,3"/>`;
    svg += `<circle cx="${cx}" cy="${cy}" r="${round(rOutPx, 1)}" fill="#334155" stroke="${CAD.cyan}" stroke-width="2"/>`;
    svg += `<circle cx="${cx}" cy="${cy}" r="${round(rInPx, 1)}" fill="${CAD.bg}" stroke="${CAD.cyan}" stroke-width="1.5"/>`;
    // Segment radial joints + key segment highlight
    for (let i = 0; i < segmentsPerRing; i++) {
      const ang = -PI / 2 + (2 * PI * i) / segmentsPerRing;
      const x1 = cx + Math.cos(ang) * rInPx, y1 = cy + Math.sin(ang) * rInPx;
      const x2 = cx + Math.cos(ang) * rOutPx, y2 = cy + Math.sin(ang) * rOutPx;
      svg += `<line x1="${round(x1, 1)}" y1="${round(y1, 1)}" x2="${round(x2, 1)}" y2="${round(y2, 1)}" stroke="${CAD.text}" stroke-width="1.4"/>`;
    }
    // Radial rock bolts around crown
    for (let i = 0; i < boltsPerRing; i++) {
      const ang = -PI * 0.85 + (PI * 0.70 * i) / Math.max(1, boltsPerRing - 1);
      const bx1 = cx + Math.cos(ang) * rExcPx, by1 = cy + Math.sin(ang) * rExcPx;
      const bx2 = cx + Math.cos(ang) * (rExcPx + 24), by2 = cy + Math.sin(ang) * (rExcPx + 24);
      svg += `<line x1="${round(bx1, 1)}" y1="${round(by1, 1)}" x2="${round(bx2, 1)}" y2="${round(by2, 1)}" stroke="${CAD.green}" stroke-width="1.6"/>`;
    }
    svg += `<text x="${cx}" y="${cy - 4}" text-anchor="middle" fill="${CAD.text}" font-size="11" font-weight="700">ID ${innerDiaM}m</text>`;
    svg += `<text x="${cx}" y="${cy + 12}" text-anchor="middle" fill="${CAD.muted}" font-size="9">t = ${ringThicknessMm} mm</text>`;

    // Right telemetry summary table
    const rx = 360, ry = 54;
    svg += `<rect x="${rx}" y="${ry}" width="336" height="256" rx="4" fill="${CAD.panel}" stroke="${CAD.gridMajor}"/>`;
    const rows = [
      ["Overburden Depth / RMR", `${overburdenM} m / RMR ${rmr}`],
      ["Vertical Overburden σ_v", `${round(overburdenStressMpa, 3)} MPa`],
      ["Hydrostatic Pore Pressure", `${round(hydrostaticPressureMpa, 3)} MPa`],
      ["Effective Stress σ'_v", `${round(effectiveStressMpa, 3)} MPa`],
      ["Precast Ring Thickness", `${ringThicknessMm} mm (f'c=${fcMpa} MPa)`],
      ["Hoop Thrust N / Moment M", `${round(hoopThrustKnM, 0)} kN/m · ${round(bendingMomentKnM, 1)} kN·m/m`],
      ["Ring Stress Utilization", `${round(ringUtilization * 100, 1)}% (${ringUtilization <= 0.95 ? "PASS" : "CHECK"})`],
      ["Crown Rock Bolts", `${boltsPerRing}/ring · L=${boltLengthM}m · ${totalRockBolts} total`],
      ["Annular Grout Vol.", `${round(groutVolPerRingM3, 2)} m³/ring · ${round(groutVolM3, 0)} m³ total`],
      ["Total Precast Rings", `${ringCount} rings (${ringWidthM}m × ${tunnelLengthM}m)`],
    ];
    rows.forEach(([k, v], idx) => {
      const y = ry + 24 + idx * 23;
      svg += `<text x="${rx + 12}" y="${y}" fill="${CAD.muted}" font-size="10">${escXml(k)}</text>`;
      svg += `<text x="${rx + 324}" y="${y}" text-anchor="end" fill="${idx === 6 ? (ringUtilization <= 0.95 ? CAD.green : CAD.rose) : CAD.text}" font-size="10" font-weight="600">${escXml(v)}</text>`;
    });
    svg += `</svg>`;

    return {
      version: "v23",
      ifcEntity: "IfcTunnel",
      excavatedDiaM,
      outerLiningDiaM: round(outerLiningDiaM, 3),
      innerDiaM,
      overburdenM,
      overburdenStressMpa: round(overburdenStressMpa, 3),
      hydrostaticPressureMpa: round(hydrostaticPressureMpa, 3),
      effectiveStressMpa: round(effectiveStressMpa, 3),
      ringThicknessMm,
      ringThicknessM,
      hoopThrustKnM: round(hoopThrustKnM, 1),
      bendingMomentKnM: round(bendingMomentKnM, 1),
      ringUtilization: round(ringUtilization, 3),
      segmentsPerRing,
      ringWidthM,
      ringCount,
      rockBolts: {
        lengthM: boltLengthM,
        spacingM: boltSpacingM,
        perRing: boltsPerRing,
        totalCount: totalRockBolts,
      },
      groutVolPerRingM3: round(groutVolPerRingM3, 2),
      groutVolM3: round(groutVolM3, 1),
      pass: ringUtilization <= 0.95,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v24: Rational Method Q = C*i*A + Manning Gravity Pipe Sizing & Slope Check
  // -------------------------------------------------------------------------
  function v24_stormwater(opts = {}) {
    const areaHa = clamp(Number(opts.areaHa ?? 4.8), 0.1, 500);
    const runoffC = clamp(Number(opts.runoffC ?? 0.72), 0.1, 0.98);
    const intensityMmHr = clamp(Number(opts.intensityMmHr ?? 85.0), 10, 300);
    const slopePct = clamp(Number(opts.slopePct ?? 1.2), 0.1, 15.0);
    const manningN = clamp(Number(opts.manningN ?? 0.013), 0.009, 0.030);
    const maxFillRatio = clamp(Number(opts.maxFillRatio ?? 0.85), 0.5, 0.95);

    // Rational method SI: Q (m^3/s) = (C * i [mm/hr] * A [ha]) / 360
    const peakRunoffM3s = (runoffC * intensityMmHr * areaHa) / 360.0;
    const slope = slopePct / 100.0;

    // Standard RCP diameters (mm)
    const stdDiametersMm = [300, 375, 450, 525, 600, 750, 900, 1050, 1200, 1350, 1500, 1800, 2100, 2400, 3000];

    function manningFull(diaM, S, n) {
      const A = (PI * diaM * diaM) / 4;
      const Rh = diaM / 4;
      const V = (1 / n) * Math.pow(Rh, 2 / 3) * Math.sqrt(S);
      return { Q: A * V, V, A, Rh };
    }

    let selectedDiaMm = stdDiametersMm[stdDiametersMm.length - 1];
    let full = manningFull(selectedDiaMm / 1000, slope, manningN);
    for (const dMm of stdDiametersMm) {
      const f = manningFull(dMm / 1000, slope, manningN);
      if (f.Q * maxFillRatio >= peakRunoffM3s) {
        selectedDiaMm = dMm;
        full = f;
        break;
      }
    }

    // Solve partially-full circular pipe depth ratio y/D via bisection on central angle theta in (0, 2*PI)
    const D = selectedDiaMm / 1000;
    const qRatio = clamp(peakRunoffM3s / Math.max(1e-9, full.Q), 0.01, 1.0);
    let lo = 0.05, hi = 2 * PI - 0.001;
    for (let it = 0; it < 36; it++) {
      const th = 0.5 * (lo + hi);
      const A = (D * D / 8) * (th - Math.sin(th));
      const P = (D / 2) * th;
      const Rh = A / P;
      const Qp = (1 / manningN) * A * Math.pow(Rh, 2 / 3) * Math.sqrt(slope);
      if (Qp < peakRunoffM3s) lo = th;
      else hi = th;
    }
    const theta = 0.5 * (lo + hi);
    const depthRatio = 0.5 * (1 - Math.cos(theta / 2));
    const flowDepthM = depthRatio * D;
    const areaFlow = (D * D / 8) * (theta - Math.sin(theta));
    const velActualMs = peakRunoffM3s / Math.max(1e-6, areaFlow);
    const topWidthM = Math.max(0.01, D * Math.sin(theta / 2));
    const hydDepth = areaFlow / topWidthM;
    const froude = velActualMs / Math.sqrt(GRAVITY * hydDepth);

    // Minimum slope required for self-cleansing velocity (0.75 m/s at full flow)
    const minSlopePct = Math.pow((0.75 * manningN) / Math.pow(D / 4, 2 / 3), 2) * 100;
    const selfCleansingPass = velActualMs >= 0.75;
    const scourPass = velActualMs <= 4.5;
    const slopePass = slopePct >= minSlopePct;
    const capacityPass = full.Q * maxFillRatio >= peakRunoffM3s;
    const pass = selfCleansingPass && scourPass && slopePass && capacityPass;

    // Dark-CAD Circular Pipe Partial-Flow & Rating Curve SVG
    const W = 720, H = 310;
    let svg = svgHeader(
      W, H,
      `v24 · Stormwater Rational Q=CiA & Manning Gravity Pipe Sizing (Ø${selectedDiaMm}mm RCP)`,
      `Q=${round(peakRunoffM3s, 3)} m³/s | V=${round(velActualMs, 2)} m/s | y/D=${round(depthRatio * 100, 1)}% (${pass ? "PASS" : "CHECK"})`
    );
    // Left: Pipe Cross-Section with water fill level
    const cx = 165, cy = 175, rPx = 88;
    svg += `<circle cx="${cx}" cy="${cy}" r="${rPx + 10}" fill="#1e293b" stroke="${CAD.muted}" stroke-width="1.5"/>`;
    svg += `<circle cx="${cx}" cy="${cy}" r="${rPx}" fill="${CAD.bg}" stroke="${CAD.cyan}" stroke-width="2"/>`;
    const waterTopY = cy + rPx - depthRatio * 2 * rPx;
    svg += `<clipPath id="pipeClip24"><circle cx="${cx}" cy="${cy}" r="${rPx - 1}"/></clipPath>`;
    svg += `<rect x="${cx - rPx}" y="${round(waterTopY, 1)}" width="${2 * rPx}" height="${round(2 * rPx, 1)}" fill="#0284c7" fill-opacity="0.65" clip-path="url(#pipeClip24)"/>`;
    svg += `<line x1="${cx - rPx}" y1="${round(waterTopY, 1)}" x2="${cx + rPx}" y2="${round(waterTopY, 1)}" stroke="${CAD.cyan}" stroke-width="2" clip-path="url(#pipeClip24)"/>`;
    svg += `<text x="${cx}" y="${cy - 18}" text-anchor="middle" fill="${CAD.text}" font-size="11" font-weight="700">Ø ${selectedDiaMm} mm</text>`;
    svg += `<text x="${cx}" y="${cy + 36}" text-anchor="middle" fill="#e0f2fe" font-size="10">y/D = ${round(depthRatio * 100, 1)}%</text>`;

    // Right: Hydraulic & Slope Check Panel
    const rx = 310, ry = 50, rw = 390, rh = 236;
    svg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="4" fill="${CAD.panel}" stroke="${CAD.gridMajor}"/>`;
    const rows = [
      ["Catchment Area / Runoff C", `${areaHa} ha · C = ${runoffC}`],
      ["Design Rainfall Intensity i", `${intensityMmHr} mm/hr`],
      ["Peak Runoff Q = C·i·A / 360", `${round(peakRunoffM3s, 3)} m³/s (${round(peakRunoffM3s * 1000, 0)} L/s)`],
      ["Selected Gravity Pipe", `Ø ${selectedDiaMm} mm RCP (n=${manningN})`],
      ["Full-Flow Capacity Q_full", `${round(full.Q, 3)} m³/s (Util ${round(qRatio * 100, 1)}%)`],
      ["Pipe Slope vs Min Slope", `${slopePct}% vs ${round(minSlopePct, 3)}% (${slopePass ? "PASS" : "FAIL"})`],
      ["Flow Velocity V (0.75–4.5)", `${round(velActualMs, 2)} m/s (${selfCleansingPass && scourPass ? "PASS" : "CHECK"})`],
      ["Flow Depth / Froude Fr", `${round(flowDepthM * 1000, 0)} mm · Fr = ${round(froude, 2)} (${froude < 1 ? "Subcritical" : "Supercritical"})`],
    ];
    rows.forEach(([k, v], i) => {
      const y = ry + 26 + i * 26;
      svg += `<text x="${rx + 14}" y="${y}" fill="${CAD.muted}" font-size="10">${escXml(k)}</text>`;
      svg += `<text x="${rx + rw - 14}" y="${y}" text-anchor="end" fill="${CAD.text}" font-size="10" font-weight="600">${escXml(v)}</text>`;
    });
    svg += `</svg>`;

    return {
      version: "v24",
      areaHa,
      runoffC,
      intensityMmHr,
      slopePct,
      manningN,
      peakRunoffM3s: round(peakRunoffM3s, 4),
      selectedDiaMm,
      fullCapacityM3s: round(full.Q, 4),
      fullVelocityMs: round(full.V, 3),
      utilizationRatio: round(qRatio, 3),
      depthRatio: round(depthRatio, 3),
      flowDepthMm: round(flowDepthM * 1000, 1),
      velocityMs: round(velActualMs, 3),
      froudeNumber: round(froude, 3),
      minSlopePct: round(minSlopePct, 3),
      checks: { selfCleansingPass, scourPass, slopePass, capacityPass },
      pass,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v25: 4-Layer Borehole Stratigraphy + Terzaghi/Meyerhof Pile Bearing Capacity
  // -------------------------------------------------------------------------
  function v25_geotech(opts = {}) {
    const defaultLayers = [
      { name: "Engineered Fill", thicknessM: 3.0, gammaKnM3: 18.0, cohesionKpa: 5, phiDeg: 26, sptN: 10, esMpa: 15, color: "#78716c" },
      { name: "Soft Silty Clay", thicknessM: 6.0, gammaKnM3: 17.5, cohesionKpa: 38, phiDeg: 8, sptN: 7, esMpa: 12, color: "#0ea5e9" },
      { name: "Medium Dense Sand", thicknessM: 8.0, gammaKnM3: 19.5, cohesionKpa: 0, phiDeg: 34, sptN: 26, esMpa: 45, color: "#d97706" },
      { name: "Dense Gravel / Till", thicknessM: 11.0, gammaKnM3: 21.5, cohesionKpa: 10, phiDeg: 40, sptN: 52, esMpa: 110, color: "#64748b" },
    ];
    const layers = Array.isArray(opts.layers) && opts.layers.length >= 4 ? opts.layers : defaultLayers;
    const pileDiaM = clamp(Number(opts.pileDiaM ?? 0.9), 0.3, 2.5);
    const pileLengthM = clamp(Number(opts.pileLengthM ?? 19.5), 4.0, 45.0);
    const waterTableM = clamp(Number(opts.waterTableM ?? 4.0), 0.0, 30.0);
    const factorOfSafety = clamp(Number(opts.factorOfSafety ?? 2.5), 1.5, 4.0);
    const workingLoadKn = clamp(Number(opts.workingLoadKn ?? 2200), 100, 30000);

    const Ab = (PI * pileDiaM * pileDiaM) / 4;
    const perimeter = PI * pileDiaM;

    // Integrate effective overburden & shaft skin friction across 4 strata
    let zTop = 0;
    let sigmaVPrime = 0;
    let totalShaftKn = 0;
    let tipLayer = layers[layers.length - 1];
    let sigmaVTip = 0;
    const layerBreakdown = [];

    for (const L of layers) {
      const zBot = zTop + L.thicknessM;
      const inPileTop = Math.min(zTop, pileLengthM);
      const inPileBot = Math.min(zBot, pileLengthM);
      const embedM = Math.max(0, inPileBot - inPileTop);

      // Compute effective unit weight average over layer segment
      const zMid = 0.5 * (zTop + zBot);
      const gammaEff = zMid > waterTableM ? Math.max(6.0, L.gammaKnM3 - 9.81) : L.gammaKnM3;
      const sigmaMid = sigmaVPrime + gammaEff * (0.5 * L.thicknessM);

      let layerShaftKn = 0;
      let unitSkinKpa = 0;
      if (embedM > 0) {
        const segMidSigma = sigmaVPrime + gammaEff * (0.5 * embedM);
        // Alpha method for clay + Beta/Meyerhof method for sand
        const alpha = L.cohesionKpa > 0 ? clamp(0.55 + 25 / Math.max(25, L.cohesionKpa + 25), 0.45, 0.95) : 0;
        const deltaRad = (0.75 * L.phiDeg) * DEG2RAD;
        const ks = 1.0 - Math.sin(L.phiDeg * DEG2RAD) + 0.35;
        unitSkinKpa = Math.min(180, alpha * L.cohesionKpa + ks * segMidSigma * Math.tan(deltaRad));
        layerShaftKn = unitSkinKpa * perimeter * embedM;
        totalShaftKn += layerShaftKn;
      }

      if (pileLengthM >= zTop && pileLengthM <= zBot + 1e-6) {
        tipLayer = L;
        sigmaVTip = sigmaVPrime + gammaEff * (pileLengthM - zTop);
      }

      layerBreakdown.push({
        name: L.name,
        zTopM: round(zTop, 1),
        zBotM: round(zBot, 1),
        embedM: round(embedM, 2),
        sptN: L.sptN,
        sigmaVPrimeKpa: round(sigmaMid, 1),
        unitSkinKpa: round(unitSkinKpa, 1),
        shaftKn: round(layerShaftKn, 1),
        color: L.color || CAD.muted,
      });

      sigmaVPrime += gammaEff * L.thicknessM;
      zTop = zBot;
    }
    if (sigmaVTip <= 0) sigmaVTip = sigmaVPrime;

    // Terzaghi / Meyerhof pile tip bearing capacity factors
    const phiRad = tipLayer.phiDeg * DEG2RAD;
    const Nq = Math.exp(PI * Math.tan(phiRad)) * Math.pow(Math.tan(PI / 4 + phiRad / 2), 2);
    const Nc = tipLayer.phiDeg > 1 ? (Nq - 1) / Math.tan(phiRad) : 9.0;
    const Ngamma = 2 * (Nq + 1) * Math.tan(phiRad);
    // Limiting unit point resistance (Meyerhof)
    const qbRawKpa = tipLayer.cohesionKpa * Nc + sigmaVTip * Nq + 0.3 * tipLayer.gammaKnM3 * pileDiaM * Ngamma;
    const qbLimitKpa = Math.max(1500, 400 * tipLayer.sptN);
    const qbKpa = Math.min(qbRawKpa, qbLimitKpa);
    const tipCapacityKn = qbKpa * Ab;

    const ultimateLoadKn = tipCapacityKn + totalShaftKn;
    const quKpa = ultimateLoadKn / Ab;
    const safeLoadKn = ultimateLoadKn / factorOfSafety;
    const utilization = workingLoadKn / Math.max(1, safeLoadKn);

    // Vesic semi-empirical pile settlement under working load (mm)
    const EpMpa = 28000; // concrete pile elastic modulus
    const Qwp = workingLoadKn * (tipCapacityKn / Math.max(1, ultimateLoadKn));
    const Qws = workingLoadKn - Qwp;
    const sElasticMm = ((Qwp + 0.5 * Qws) * pileLengthM) / (Ab * EpMpa * 1000) * 1000;
    const sTipMm = (0.04 * Qwp) / (pileDiaM * Math.max(5, tipLayer.esMpa)) * 10;
    const sShaftMm = (0.015 * Qws) / (pileLengthM * Math.max(5, tipLayer.esMpa)) * 10;
    const settlementMm = round(sElasticMm + sTipMm + sShaftMm, 2);

    // Dark-CAD 4-Layer Borehole Log + Pile Load Transfer SVG
    const W = 740, H = 340;
    let svg = svgHeader(
      W, H,
      `v25 · Geotechnical Borehole Stratigraphy & Meyerhof Pile Capacity (Ø${pileDiaM}m × ${pileLengthM}m)`,
      `q_u=${round(quKpa, 0)} kPa | Q_safe=${round(safeLoadKn, 0)} kN | δ=${settlementMm} mm`
    );
    const bx = 46, by = 50, bw = 270, bh = 264;
    const maxDepth = Math.max(zTop, pileLengthM + 3);
    const yDepth = (z) => by + (z / maxDepth) * bh;
    for (const lb of layerBreakdown) {
      const y1 = yDepth(lb.zTopM), y2 = yDepth(lb.zBotM);
      svg += `<rect x="${bx}" y="${round(y1, 1)}" width="${bw}" height="${round(y2 - y1, 1)}" fill="${lb.color}" fill-opacity="0.32" stroke="${CAD.gridMajor}"/>`;
      svg += `<text x="${bx + 8}" y="${round((y1 + y2) * 0.5 + 3, 1)}" fill="${CAD.text}" font-size="9">${escXml(lb.name)} (N=${lb.sptN})</text>`;
      svg += `<text x="${bx - 6}" y="${round(y2, 1)}" text-anchor="end" fill="${CAD.muted}" font-size="8">${lb.zBotM}m</text>`;
    }
    // Water table triangle
    const yWT = yDepth(waterTableM);
    svg += `<line x1="${bx}" y1="${round(yWT, 1)}" x2="${bx + bw}" y2="${round(yWT, 1)}" stroke="${CAD.cyan}" stroke-width="1.5" stroke-dasharray="4,2"/>`;
    svg += `<text x="${bx + bw - 6}" y="${round(yWT - 3, 1)}" text-anchor="end" fill="${CAD.cyan}" font-size="8">▼ GWT ${waterTableM}m</text>`;
    // Concrete pile shaft inside borehole
    const pileW = 22;
    const pileX = bx + bw * 0.68;
    svg += `<rect x="${round(pileX, 1)}" y="${by}" width="${pileW}" height="${round(yDepth(pileLengthM) - by, 1)}" fill="#e2e8f0" fill-opacity="0.85" stroke="${CAD.amber}" stroke-width="2"/>`;
    svg += `<text x="${round(pileX + pileW * 0.5, 1)}" y="${round(yDepth(pileLengthM) + 12, 1)}" text-anchor="middle" fill="${CAD.amber}" font-size="9" font-weight="700">Tip ${pileLengthM}m</text>`;

    // Right metrics table
    const rx = 342, ry = 50, rw = 376, rh = 264;
    svg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="4" fill="${CAD.panel}" stroke="${CAD.gridMajor}"/>`;
    const rows = [
      ["Pile Geometry", `Ø ${pileDiaM} m × L ${pileLengthM} m (A_b=${round(Ab, 2)} m²)`],
      ["Tip Bearing Stratum", `${tipLayer.name} (φ=${tipLayer.phiDeg}°, N_q=${round(Nq, 1)})`],
      ["Unit Tip Bearing q_b", `${round(qbKpa, 0)} kPa (Q_b = ${round(tipCapacityKn, 0)} kN)`],
      ["Integrated Shaft Friction Q_s", `${round(totalShaftKn, 0)} kN (${round((totalShaftKn / ultimateLoadKn) * 100, 1)}%)`],
      ["Ultimate Bearing q_u / Q_u", `${round(quKpa, 0)} kPa · ${round(ultimateLoadKn, 0)} kN`],
      ["Allowable Safe Load (FS=" + factorOfSafety + ")", `${round(safeLoadKn, 0)} kN`],
      ["Working Load Utilization", `${workingLoadKn} kN → ${round(utilization * 100, 1)}% (${utilization <= 1 ? "PASS" : "OVER"})`],
      ["Predicted Settlement δ", `${settlementMm} mm (Limit 25 mm · ${settlementMm <= 25 ? "PASS" : "CHECK"})`],
    ];
    rows.forEach(([k, v], i) => {
      const y = ry + 28 + i * 29;
      svg += `<text x="${rx + 12}" y="${y}" fill="${CAD.muted}" font-size="10">${escXml(k)}</text>`;
      svg += `<text x="${rx + rw - 12}" y="${y}" text-anchor="end" fill="${i >= 6 ? (utilization <= 1 && settlementMm <= 25 ? CAD.green : CAD.rose) : CAD.text}" font-size="10" font-weight="600">${escXml(v)}</text>`;
    });
    svg += `</svg>`;

    return {
      version: "v25",
      pileDiaM,
      pileLengthM,
      factorOfSafety,
      workingLoadKn,
      bearingFactors: { Nc: round(Nc, 2), Nq: round(Nq, 2), Ngamma: round(Ngamma, 2) },
      tipCapacityKn: round(tipCapacityKn, 1),
      shaftCapacityKn: round(totalShaftKn, 1),
      ultimateLoadKn: round(ultimateLoadKn, 1),
      q_u_kPa: round(quKpa, 1),
      safeLoadKn: round(safeLoadKn, 1),
      utilization: round(utilization, 3),
      settlementMm,
      pass: utilization <= 1.0 && settlementMm <= 25.0,
      layers: layerBreakdown,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v26: Corridor Cut/Fill Cumulative Mass-Haul Curve SVG & Balance Point Station
  // -------------------------------------------------------------------------
  function v26_massHaul(opts = {}) {
    const totalLenM = clamp(Number(opts.totalLenM ?? 1200), 200, 10000);
    const stepM = clamp(Number(opts.stepM ?? 50), 10, 200);
    const shrinkageFactor = clamp(Number(opts.shrinkageFactor ?? 0.88), 0.7, 1.25);
    const freeHaulDistM = clamp(Number(opts.freeHaulDistM ?? 150), 50, 500);

    let sections = Array.isArray(opts.sections) && opts.sections.length >= 3 ? opts.sections : null;
    if (!sections) {
      sections = [];
      const n = Math.round(totalLenM / stepM);
      for (let i = 0; i <= n; i++) {
        const s = i * stepM;
        const u = s / totalLenM;
        // Cut hill first half, fill valley second half (classic balanced haul)
        const wave = Math.sin(u * 2 * PI) + 0.22 * Math.sin(u * 4 * PI);
        const cutAreaM2 = wave > 0 ? wave * 68 : 0;
        const fillAreaM2 = wave < 0 ? -wave * 60 : 0;
        sections.push({ station: s, cutAreaM2: round(cutAreaM2, 2), fillAreaM2: round(fillAreaM2, 2) });
      }
    }

    let cumVolM3 = 0;
    let totalCutM3 = 0;
    let totalFillM3 = 0;
    let totalAdjFillM3 = 0;
    const curve = [];
    const balanceStations = [];

    for (let i = 0; i < sections.length; i++) {
      const cur = sections[i];
      let dCut = 0, dFill = 0, dNet = 0;
      if (i > 0) {
        const prev = sections[i - 1];
        const ds = Math.max(1, cur.station - prev.station);
        dCut = 0.5 * (prev.cutAreaM2 + cur.cutAreaM2) * ds;
        dFill = 0.5 * (prev.fillAreaM2 + cur.fillAreaM2) * ds;
        const adjFill = dFill / shrinkageFactor;
        dNet = dCut - adjFill;
        totalCutM3 += dCut;
        totalFillM3 += dFill;
        totalAdjFillM3 += adjFill;
        const prevCum = cumVolM3;
        cumVolM3 += dNet;
        // Linear interpolation for zero-crossing balance point
        if ((prevCum > 0 && cumVolM3 <= 0) || (prevCum < 0 && cumVolM3 >= 0)) {
          const frac = Math.abs(prevCum) / Math.max(1e-6, Math.abs(prevCum - cumVolM3));
          balanceStations.push(round(prev.station + frac * ds, 1));
        }
      }
      curve.push({
        station: cur.station,
        cutAreaM2: cur.cutAreaM2,
        fillAreaM2: cur.fillAreaM2,
        cutVolM3: round(dCut, 1),
        fillVolM3: round(dFill, 1),
        cumulativeM3: round(cumVolM3, 1),
      });
    }

    const maxOrdinate = Math.max(...curve.map((c) => c.cumulativeM3));
    const minOrdinate = Math.min(...curve.map((c) => c.cumulativeM3));
    const peakPoint = curve.reduce((best, c) => (Math.abs(c.cumulativeM3) > Math.abs(best.cumulativeM3) ? c : best), curve[0]);
    const balancePointStation = balanceStations.length > 0 ? balanceStations[0] : peakPoint.station;
    const netBalanceM3 = cumVolM3; // >0 waste, <0 borrow
    const overhaulVolumeM3 = Math.max(0, Math.abs(peakPoint.cumulativeM3) * Math.max(0, (totalLenM * 0.5 - freeHaulDistM) / (totalLenM * 0.5)));
    const avgHaulDistM = round(totalLenM * 0.34, 1);

    // Dark-CAD Brückner Mass-Haul Curve SVG
    const W = 740, H = 310;
    let svg = svgHeader(
      W, H,
      `v26 · Civil Corridor Mass-Haul Diagram (Shrinkage=${shrinkageFactor})`,
      `Cut ${round(totalCutM3, 0)} m³ | Fill ${round(totalFillM3, 0)} m³ | Balance Sta ${balancePointStation}m`
    );
    const px = 64, py = 48, pw = 650, ph = 216;
    svg += drawGrid(px, py, pw, ph, 10, 6);
    const maxS = curve[curve.length - 1].station || 1;
    const loY = Math.min(minOrdinate, -500) * 1.15;
    const hiY = Math.max(maxOrdinate, 500) * 1.15;
    const sx = (s) => px + (s / maxS) * pw;
    const sy = (v) => py + ph - ((v - loY) / Math.max(1, hiY - loY)) * ph;
    const yZero = sy(0);

    // Zero balance line
    svg += `<line x1="${px}" y1="${round(yZero, 1)}" x2="${px + pw}" y2="${round(yZero, 1)}" stroke="${CAD.amber}" stroke-width="1.5" stroke-dasharray="5,3"/>`;
    // Area polygon under mass-haul curve
    const polyPts = [
      `${px},${round(yZero, 1)}`,
      ...curve.map((c) => `${round(sx(c.station), 1)},${round(sy(c.cumulativeM3), 1)}`),
      `${px + pw},${round(yZero, 1)}`,
    ].join(" ");
    svg += `<polygon points="${polyPts}" fill="${CAD.cyan}" fill-opacity="0.16"/>`;
    const linePts = curve.map((c) => `${round(sx(c.station), 1)},${round(sy(c.cumulativeM3), 1)}`).join(" ");
    svg += `<polyline points="${linePts}" fill="none" stroke="${CAD.cyan}" stroke-width="2.5"/>`;

    // Balance point marker(s)
    for (const bs of balanceStations) {
      const bx = sx(bs);
      svg += `<circle cx="${round(bx, 1)}" cy="${round(yZero, 1)}" r="5" fill="${CAD.green}" stroke="${CAD.bg}" stroke-width="1.5"/>`;
      svg += `<text x="${round(bx, 1)}" y="${round(yZero - 10, 1)}" text-anchor="middle" fill="${CAD.green}" font-size="9" font-weight="700">Balance ${bs}m</text>`;
    }
    // Peak ordinate callout
    svg += `<circle cx="${round(sx(peakPoint.station), 1)}" cy="${round(sy(peakPoint.cumulativeM3), 1)}" r="4" fill="${CAD.amber}"/>`;
    svg += `<text x="${round(sx(peakPoint.station) + 6, 1)}" y="${round(sy(peakPoint.cumulativeM3) - 6, 1)}" fill="${CAD.amber}" font-size="9">Peak ${round(peakPoint.cumulativeM3, 0)} m³ @ ${peakPoint.station}m</text>`;
    svg += `<text x="${px - 6}" y="${py + 10}" text-anchor="end" fill="${CAD.muted}" font-size="9">${round(hiY, 0)}</text>`;
    svg += `<text x="${px - 6}" y="${round(yZero + 3, 1)}" text-anchor="end" fill="${CAD.amber}" font-size="9">0 m³</text>`;
    svg += `<text x="${px - 6}" y="${py + ph}" text-anchor="end" fill="${CAD.muted}" font-size="9">${round(loY, 0)}</text>`;
    svg += `<text x="${px + 8}" y="${py + ph + 24}" fill="${CAD.muted}" font-size="10">Net ${netBalanceM3 >= 0 ? "Waste" : "Borrow"}: ${round(Math.abs(netBalanceM3), 0)} m³ | Free-Haul: ${freeHaulDistM}m | Overhaul Vol: ${round(overhaulVolumeM3, 0)} m³</text>`;
    svg += `</svg>`;

    return {
      version: "v26",
      totalLengthM: maxS,
      shrinkageFactor,
      freeHaulDistM,
      totalCutM3: round(totalCutM3, 1),
      totalFillM3: round(totalFillM3, 1),
      adjustedFillM3: round(totalAdjFillM3, 1),
      netBalanceM3: round(netBalanceM3, 1),
      earthworkMode: netBalanceM3 >= 0 ? "WASTE" : "BORROW",
      balancePointStation,
      balanceStations,
      peakStation: peakPoint.station,
      peakCumulativeM3: round(peakPoint.cumulativeM3, 1),
      overhaulVolumeM3: round(overhaulVolumeM3, 1),
      avgHaulDistM,
      curve,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v27: AASHTO Stopping Sight Distance & IDM Car-Following Corridor LOS (A..F)
  // -------------------------------------------------------------------------
  function v27_trafficSight(opts = {}) {
    const designSpeedKph = clamp(Number(opts.designSpeedKph ?? 100), 30, 140);
    const gradePct = clamp(Number(opts.gradePct ?? -2.5), -10, 10);
    const reactionTimeS = clamp(Number(opts.reactionTimeS ?? 2.5), 1.0, 4.0);
    const decelMs2 = clamp(Number(opts.decelMs2 ?? 3.4), 2.0, 6.0);
    const demandFlowVphpl = clamp(Number(opts.demandFlowVphpl ?? 1550), 200, 2600);
    const lanesPerDir = clamp(Math.round(Number(opts.lanesPerDir ?? 2)), 1, 6);

    // AASHTO Green Book SSD formula
    const G = gradePct / 100;
    const brakeTerm = (designSpeedKph * designSpeedKph) / (254 * Math.max(0.15, decelMs2 / GRAVITY + G));
    const reactionDistM = 0.278 * designSpeedKph * reactionTimeS;
    const stoppingSightDistM = reactionDistM + brakeTerm;
    const decisionSightDistM = 0.278 * designSpeedKph * 10.2 + brakeTerm * 0.55;

    // Intelligent Driver Model (IDM) equilibrium + ring-road micro-sim
    const v0 = designSpeedKph / 3.6; // desired speed m/s
    const aMax = 1.4; // m/s^2
    const bComf = 2.0; // m/s^2
    const Tgap = 1.45; // safe time headway (s)
    const s0 = 2.2; // jam gap (m)
    const vehLen = 4.8; // m
    const delta = 4;

    // Compute IDM fundamental diagram points across densities k in [2..80] veh/km/ln
    function idmEquilibriumSpeed(kVehKm) {
      const sAvail = Math.max(0.5, 1000 / Math.max(0.5, kVehKm) - vehLen);
      // Solve 1 - (v/v0)^4 - ((s0 + v*T)/sAvail)^2 = 0 by bisection
      let lo = 0, hi = v0;
      for (let i = 0; i < 32; i++) {
        const vm = 0.5 * (lo + hi);
        const f = 1 - Math.pow(vm / v0, delta) - Math.pow((s0 + vm * Tgap) / sAvail, 2);
        if (f > 0) lo = vm;
        else hi = vm;
      }
      return 0.5 * (lo + hi); // m/s
    }

    const fdCurve = [];
    let maxCapacityVphpl = 0;
    let critDensity = 24;
    for (let k = 2; k <= 70; k += 2) {
      const vm = idmEquilibriumSpeed(k);
      const vKph = vm * 3.6;
      const q = k * vKph;
      if (q > maxCapacityVphpl) {
        maxCapacityVphpl = q;
        critDensity = k;
      }
      fdCurve.push({ density: k, speedKph: round(vKph, 1), flowVphpl: round(q, 0) });
    }

    // Find operating density on uncongested (or congested if demand > capacity) branch
    let opDensity = critDensity;
    let opSpeedKph = idmEquilibriumSpeed(critDensity) * 3.6;
    if (demandFlowVphpl <= maxCapacityVphpl) {
      let bestErr = Infinity;
      for (let k = 1; k <= critDensity; k += 0.25) {
        const vKph = idmEquilibriumSpeed(k) * 3.6;
        const err = Math.abs(k * vKph - demandFlowVphpl);
        if (err < bestErr) {
          bestErr = err;
          opDensity = k;
          opSpeedKph = vKph;
        }
      }
    } else {
      opDensity = clamp(critDensity * (demandFlowVphpl / maxCapacityVphpl), critDensity + 4, 68);
      opSpeedKph = idmEquilibriumSpeed(opDensity) * 3.6;
    }

    // Brief 12-vehicle IDM platoon step to verify braking shockwave stability
    const nVeh = 10;
    const initSpacing = 1000 / Math.max(4, opDensity);
    const pos = Array.from({ length: nVeh }, (_, i) => (nVeh - 1 - i) * initSpacing);
    const vel = Array.from({ length: nVeh }, () => opSpeedKph / 3.6);
    let minGapObserved = Infinity;
    const dt = 0.25;
    for (let step = 0; step < 60; step++) {
      const acc = new Array(nVeh).fill(0);
      // Lead vehicle mildly brakes between t=2..5s then recovers
      acc[0] = (step >= 8 && step < 20) ? -1.8 : aMax * (1 - Math.pow(vel[0] / v0, delta));
      for (let i = 1; i < nVeh; i++) {
        const gap = Math.max(0.5, pos[i - 1] - pos[i] - vehLen);
        if (gap < minGapObserved) minGapObserved = gap;
        const dv = vel[i] - vel[i - 1];
        const sStar = s0 + Math.max(0, vel[i] * Tgap + (vel[i] * dv) / (2 * Math.sqrt(aMax * bComf)));
        acc[i] = aMax * (1 - Math.pow(vel[i] / v0, delta) - Math.pow(sStar / gap, 2));
      }
      for (let i = 0; i < nVeh; i++) {
        vel[i] = Math.max(0, vel[i] + acc[i] * dt);
        pos[i] += vel[i] * dt;
      }
    }

    // HCM Freeway/Multilane Highway Level of Service (pc/km/ln)
    let los = "F";
    if (demandFlowVphpl <= maxCapacityVphpl) {
      if (opDensity <= 7) los = "A";
      else if (opDensity <= 11) los = "B";
      else if (opDensity <= 16) los = "C";
      else if (opDensity <= 22) los = "D";
      else if (opDensity <= 28) los = "E";
      else los = "F";
    }
    const vcRatio = demandFlowVphpl / Math.max(1, maxCapacityVphpl);

    // Dark-CAD IDM Fundamental Diagram & AASHTO SSD SVG
    const W = 740, H = 310;
    let svg = svgHeader(
      W, H,
      `v27 · AASHTO Stopping Sight Distance & IDM Corridor Traffic LOS ${los}`,
      `SSD=${round(stoppingSightDistM, 1)}m | Flow=${demandFlowVphpl} vphpl | v/c=${round(vcRatio, 2)} | LOS ${los}`
    );
    const px = 58, py = 50, pw = 390, ph = 216;
    svg += drawGrid(px, py, pw, ph, 7, 5);
    const maxQ = Math.ceil((maxCapacityVphpl * 1.15) / 200) * 200;
    const sx = (k) => px + (k / 70) * pw;
    const sy = (q) => py + ph - (q / maxQ) * ph;
    const qPts = fdCurve.map((p) => `${round(sx(p.density), 1)},${round(sy(p.flowVphpl), 1)}`).join(" ");
    svg += `<polyline points="${qPts}" fill="none" stroke="${CAD.cyan}" stroke-width="2.4"/>`;
    // Operating point
    const losColor = { A: CAD.green, B: CAD.green, C: CAD.teal, D: CAD.amber, E: CAD.orange, F: CAD.rose }[los];
    svg += `<circle cx="${round(sx(opDensity), 1)}" cy="${round(sy(Math.min(demandFlowVphpl, maxCapacityVphpl)), 1)}" r="6" fill="${losColor}" stroke="${CAD.bg}" stroke-width="1.5"/>`;
    svg += `<text x="${round(sx(opDensity) + 8, 1)}" y="${round(sy(Math.min(demandFlowVphpl, maxCapacityVphpl)) - 6, 1)}" fill="${losColor}" font-size="10" font-weight="700">LOS ${los} (k=${round(opDensity, 1)})</text>`;
    svg += `<text x="${px + 8}" y="${py + 14}" fill="${CAD.text}" font-size="10" font-weight="600">IDM Flow-Density Fundamental Diagram</text>`;
    svg += `<text x="${px + pw}" y="${py + ph + 16}" text-anchor="end" fill="${CAD.muted}" font-size="9">Density k (veh/km/ln)</text>`;

    // Right metrics box
    const rx = 468, ry = 50, rw = 252, rh = 216;
    svg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="4" fill="${CAD.panel}" stroke="${CAD.gridMajor}"/>`;
    const rows = [
      ["Design Speed / Grade", `${designSpeedKph} km/h · ${gradePct}%`],
      ["Reaction Distance", `${round(reactionDistM, 1)} m`],
      ["Braking Distance", `${round(brakeTerm, 1)} m`],
      ["AASHTO SSD", `${round(stoppingSightDistM, 1)} m`],
      ["Decision Sight DSD", `${round(decisionSightDistM, 1)} m`],
      ["IDM Capacity", `${round(maxCapacityVphpl, 0)} vphpl`],
      ["Operating Speed", `${round(opSpeedKph, 1)} km/h`],
      ["Corridor LOS / v/c", `LOS ${los} · ${round(vcRatio, 2)}`],
    ];
    rows.forEach(([k, v], i) => {
      const y = ry + 24 + i * 24;
      svg += `<text x="${rx + 10}" y="${y}" fill="${CAD.muted}" font-size="9">${escXml(k)}</text>`;
      svg += `<text x="${rx + rw - 10}" y="${y}" text-anchor="end" fill="${i === 7 ? losColor : CAD.text}" font-size="9" font-weight="600">${escXml(v)}</text>`;
    });
    svg += `</svg>`;

    return {
      version: "v27",
      designSpeedKph,
      gradePct,
      reactionDistM: round(reactionDistM, 1),
      brakingDistM: round(brakeTerm, 1),
      stoppingSightDistM: round(stoppingSightDistM, 1),
      decisionSightDistM: round(decisionSightDistM, 1),
      demandFlowVphpl,
      lanesPerDir,
      corridorDemandVph: demandFlowVphpl * lanesPerDir,
      capacityVphpl: round(maxCapacityVphpl, 0),
      vcRatio: round(vcRatio, 3),
      densityVehKmLn: round(opDensity, 2),
      operatingSpeedKph: round(opSpeedKph, 1),
      minPlatoonGapM: round(minGapObserved, 2),
      los,
      fundamentalDiagram: fdCurve,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v28: Underground Gas/Water/Fiber/Power Separation-Distance Code Check
  // -------------------------------------------------------------------------
  function v28_utilityClash(opts = {}) {
    const defaultUtilities = [
      { id: "GAS-HP-1", type: "gas", label: "HP Gas 200mm", x: 1.2, depth: 1.15, diameterM: 0.20, color: "#f59e0b" },
      { id: "PWR-HV-1", type: "power", label: "13.8kV Ductbank", x: 1.65, depth: 1.25, diameterM: 0.35, color: "#f43f5e" },
      { id: "FBR-1", type: "fiber", label: "Telecom Fiber", x: 2.35, depth: 0.95, diameterM: 0.15, color: "#a78bfa" },
      { id: "WTR-300", type: "water", label: "Potable Water 300mm", x: 3.4, depth: 1.55, diameterM: 0.30, color: "#38bdf8" },
      { id: "SWR-450", type: "sewer", label: "Sanitary Sewer 450mm", x: 4.8, depth: 2.35, diameterM: 0.45, color: "#22c55e" },
      { id: "STM-600", type: "storm", label: "Storm Drain 600mm", x: 6.2, depth: 2.15, diameterM: 0.60, color: "#2dd4bf" },
    ];
    const utilities = Array.isArray(opts.utilities) && opts.utilities.length >= 2 ? opts.utilities : defaultUtilities;

    // Code separation rules (Ten States Standards / NFPA 54 / NESC / APWA)
    function requiredClearance(a, b) {
      const pair = [a.type, b.type].sort().join(":");
      if (pair === "sewer:water") {
        // Horizontal >= 3.0m OR (vertical >= 0.45m AND water above sewer)
        return { minClearM: 0.45, minHorizM: 3.0, minVertM: 0.45, waterAboveSewer: true, code: "Ten States §8.8.2" };
      }
      if (pair === "gas:power") return { minClearM: 0.60, code: "NFPA 54 / NESC C2" };
      if (pair === "gas:water" || pair === "gas:sewer") return { minClearM: 0.45, code: "APWA Utility Corridor" };
      if (pair === "fiber:power") return { minClearM: 0.30, code: "NESC 320B" };
      if (pair === "gas:fiber") return { minClearM: 0.30, code: "APWA / OSHA" };
      return { minClearM: 0.30, code: "APWA Min Clear" };
    }

    const checks = [];
    const clashes = [];
    for (let i = 0; i < utilities.length; i++) {
      for (let j = i + 1; j < utilities.length; j++) {
        const a = utilities[i], b = utilities[j];
        const rA = (a.diameterM || 0.2) * 0.5;
        const rB = (b.diameterM || 0.2) * 0.5;
        const dx = Math.abs(a.x - b.x);
        const dz = Math.abs(a.depth - b.depth);
        const centerDist = Math.hypot(dx, dz);
        const clearDistM = centerDist - (rA + rB);
        const horizClearM = dx - (rA + rB);
        const vertClearM = dz - (rA + rB);
        const rule = requiredClearance(a, b);

        let pass = clearDistM >= rule.minClearM;
        let reason = "OK";
        if (rule.waterAboveSewer) {
          const water = a.type === "water" ? a : b;
          const sewer = a.type === "sewer" ? a : b;
          const waterAbove = (sewer.depth - water.depth) >= (rule.minVertM + rA + rB);
          const horizOk = horizClearM >= rule.minHorizM;
          pass = horizOk || waterAbove;
          if (!pass) reason = `Requires ≥${rule.minHorizM}m horiz OR ≥${rule.minVertM}m vertical with water above sewer`;
        } else if (!pass) {
          reason = `Clearance ${round(clearDistM, 2)}m < required ${rule.minClearM}m (${rule.code})`;
        }

        const severity = clearDistM < 0 ? "HARD_CLASH" : !pass ? "CODE_VIOLATION" : "PASS";
        const item = {
          aId: a.id, bId: b.id, aType: a.type, bType: b.type,
          clearDistM: round(clearDistM, 3),
          horizClearM: round(horizClearM, 3),
          vertClearM: round(vertClearM, 3),
          requiredMinM: rule.minClearM,
          code: rule.code,
          severity,
          pass,
          reason,
        };
        checks.push(item);
        if (!pass) clashes.push(item);
      }
    }

    // Dark-CAD Subsurface Trench Cross-Section SVG
    const W = 740, H = 310;
    let svg = svgHeader(
      W, H,
      `v28 · Subsurface Utility Corridor Separation Code Audit (${utilities.length} Lines)`,
      `Checks: ${checks.length} | Violations: ${clashes.length} (${clashes.length === 0 ? "PASS" : "ACTION REQ"})`
    );
    const px = 48, py = 54, pw = 644, ph = 216;
    svg += drawGrid(px, py, pw, ph, 10, 5);
    const maxX = Math.max(...utilities.map((u) => u.x)) + 1.2;
    const maxD = Math.max(...utilities.map((u) => u.depth)) + 0.9;
    const sx = (x) => px + (x / maxX) * pw;
    const sy = (d) => py + 16 + (d / maxD) * (ph - 26);

    // Street grade surface
    svg += `<line x1="${px}" y1="${py + 16}" x2="${px + pw}" y2="${py + 16}" stroke="${CAD.text}" stroke-width="2"/>`;
    svg += `<text x="${px + 6}" y="${py + 12}" fill="${CAD.muted}" font-size="9">Finished Street Grade (0.00m)</text>`;

    // Violation connector lines
    for (const c of clashes) {
      const uA = utilities.find((u) => u.id === c.aId);
      const uB = utilities.find((u) => u.id === c.bId);
      if (uA && uB) {
        svg += `<line x1="${round(sx(uA.x), 1)}" y1="${round(sy(uA.depth), 1)}" x2="${round(sx(uB.x), 1)}" y2="${round(sy(uB.depth), 1)}" stroke="${CAD.rose}" stroke-width="2" stroke-dasharray="3,2"/>`;
      }
    }
    // Draw utility pipes/ducts
    const typeColor = { gas: CAD.amber, power: CAD.rose, fiber: CAD.violet, water: CAD.cyan, sewer: CAD.green, storm: CAD.teal };
    for (const u of utilities) {
      const cx = sx(u.x), cy = sy(u.depth);
      const rPx = clamp((u.diameterM || 0.25) * 32, 7, 22);
      const col = u.color || typeColor[u.type] || CAD.cyan;
      svg += `<circle cx="${round(cx, 1)}" cy="${round(cy, 1)}" r="${round(rPx, 1)}" fill="${col}" fill-opacity="0.35" stroke="${col}" stroke-width="2"/>`;
      svg += `<text x="${round(cx, 1)}" y="${round(cy + rPx + 12, 1)}" text-anchor="middle" fill="${CAD.text}" font-size="9" font-weight="600">${escXml(u.id)}</text>`;
      svg += `<text x="${round(cx, 1)}" y="${round(cy + rPx + 22, 1)}" text-anchor="middle" fill="${CAD.muted}" font-size="8">-${u.depth}m</text>`;
    }
    svg += `<text x="${px}" y="${py + ph + 20}" fill="${clashes.length ? CAD.rose : CAD.green}" font-size="10" font-weight="600">${clashes.length ? `⚠ ${clashes.length} Separation Violation(s): ${clashes.map((c) => `${c.aId}↔${c.bId} (${c.clearDistM}m)`).join(" · ")}` : "✓ All Underground Utilities Satisfy APWA / NESC / Ten States Separation Rules"}</text>`;
    svg += `</svg>`;

    return {
      version: "v28",
      utilityCount: utilities.length,
      pairChecks: checks.length,
      violationCount: clashes.length,
      criticalCount: clashes.filter((c) => c.severity === "HARD_CLASH").length,
      pass: clashes.length === 0,
      clashes,
      checks,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v29: 100-Year Storm Surge Inundation Elevation Check vs Live BIM Elements
  // -------------------------------------------------------------------------
  function v29_floodplain(elements = null, opts = {}) {
    const prof = extractBuildingProfile(elements);
    const bfeM = Number(opts.bfeM ?? 2.8); // 100-year Base Flood Elevation
    const freeboardM = clamp(Number(opts.freeboardM ?? 0.6), 0.0, 2.5); // ASCE 24
    const seaLevelRiseM = clamp(Number(opts.seaLevelRiseM ?? 0.4), 0.0, 2.0);
    const dfeM = bfeM + freeboardM + seaLevelRiseM;

    let floodedElementCount = 0;
    let atRiskFreeboardCount = 0;
    let damageExposureUsd = 0;
    let lowestElementElevM = Infinity;
    const floodedElements = [];

    for (const e of prof.elements) {
      const b = normBounds(e);
      if (b.y0 < lowestElementElevM) lowestElementElevM = b.y0;
      const elemCost = Number.isFinite(e.cost) && e.cost > 0 ? e.cost : Math.max(2500, (b.x1 - b.x0) * (b.y1 - b.y0) * (b.z1 - b.z0) * 600);
      const t = String(e.ifcType || "").toLowerCase();
      // HAZUS depth-damage sensitivity factor by discipline
      const sensitivity = (t.includes("electric") || t.includes("chiller") || t.includes("hvac") || t.includes("air") || e.disc === 2 || e.disc === 3)
        ? 0.85
        : (t.includes("curtain") || t.includes("door") || t.includes("window"))
          ? 0.45
          : 0.18;

      if (b.y0 < bfeM) {
        floodedElementCount++;
        const submergeDepthM = Math.min(b.y1 - b.y0, bfeM - b.y0);
        const depthFactor = clamp(0.15 + 0.32 * submergeDepthM, 0.15, 0.95);
        const lossUsd = elemCost * sensitivity * depthFactor;
        damageExposureUsd += lossUsd;
        floodedElements.push({
          id: e.globalId || String(e.expressId || "ELEM"),
          name: e.name || e.ifcType || "Element",
          ifcType: e.ifcType || "IfcBuildingElement",
          baseElevM: round(b.y0, 2),
          submergeDepthM: round(submergeDepthM, 2),
          damageUsd: round(lossUsd, 0),
        });
      } else if (b.y0 < dfeM) {
        atRiskFreeboardCount++;
      }
    }
    if (!Number.isFinite(lowestElementElevM)) lowestElementElevM = 0;

    const elevationMarginM = round(lowestElementElevM - bfeM, 2);
    const dfeMarginM = round(lowestElementElevM - dfeM, 2);
    const femaZone = elevationMarginM < 0 ? "AE (High Risk)" : dfeMarginM < 0 ? "AE (Freeboard Deficit)" : "X (Protected)";

    // Dark-CAD Floodplain Section Elevation SVG
    const W = 740, H = 310;
    let svg = svgHeader(
      W, H,
      `v29 · 100-Yr Storm Surge Floodplain Check (BFE ${bfeM}m / DFE ${round(dfeM, 1)}m)`,
      `Flooded: ${floodedElementCount}/${prof.count} | Exposure: $${Math.round(damageExposureUsd).toLocaleString("en-US")} | Margin: ${elevationMarginM}m`
    );
    const px = 56, py = 48, pw = 656, ph = 222;
    svg += drawGrid(px, py, pw, ph, 10, 5);
    const yMin = Math.min(prof.minY - 0.5, -0.5);
    const yMax = Math.max(prof.maxY + 1.5, dfeM + 2.0);
    const mapX = (x) => px + 40 + ((x - prof.minX) / Math.max(1, prof.widthX)) * (pw - 80);
    const mapY = (y) => py + ph - ((y - yMin) / Math.max(1, yMax - yMin)) * ph;

    // Draw live BIM elements in elevation projection
    for (const e of prof.elements) {
      const b = normBounds(e);
      const rx1 = mapX(b.x0), rx2 = mapX(b.x1);
      const ry1 = mapY(b.y1), ry2 = mapY(b.y0);
      const flooded = b.y0 < bfeM;
      const stroke = flooded ? CAD.rose : b.y0 < dfeM ? CAD.amber : CAD.muted;
      const fill = flooded ? "rgba(244,63,94,0.28)" : "rgba(148,163,184,0.12)";
      svg += `<rect x="${round(rx1, 1)}" y="${round(ry1, 1)}" width="${round(Math.max(2, rx2 - rx1), 1)}" height="${round(Math.max(2, ry2 - ry1), 1)}" fill="${fill}" stroke="${stroke}" stroke-width="1"/>`;
    }
    // 100-year BFE flood water fill
    const yBfe = mapY(bfeM);
    const yDfe = mapY(dfeM);
    svg += `<rect x="${px}" y="${round(yBfe, 1)}" width="${pw}" height="${round(py + ph - yBfe, 1)}" fill="#0284c7" fill-opacity="0.28"/>`;
    svg += `<line x1="${px}" y1="${round(yBfe, 1)}" x2="${px + pw}" y2="${round(yBfe, 1)}" stroke="${CAD.cyan}" stroke-width="2"/>`;
    svg += `<text x="${px + pw - 8}" y="${round(yBfe - 5, 1)}" text-anchor="end" fill="${CAD.cyan}" font-size="10" font-weight="700">100-Yr BFE +${bfeM}m</text>`;
    svg += `<line x1="${px}" y1="${round(yDfe, 1)}" x2="${px + pw}" y2="${round(yDfe, 1)}" stroke="${CAD.amber}" stroke-width="1.5" stroke-dasharray="6,3"/>`;
    svg += `<text x="${px + pw - 8}" y="${round(yDfe - 5, 1)}" text-anchor="end" fill="${CAD.amber}" font-size="9">ASCE 24 DFE + SLR (+${round(dfeM, 1)}m)</text>`;
    svg += `<text x="${px - 6}" y="${py + 10}" text-anchor="end" fill="${CAD.muted}" font-size="9">${round(yMax, 1)}m</text>`;
    svg += `<text x="${px - 6}" y="${py + ph}" text-anchor="end" fill="${CAD.muted}" font-size="9">${round(yMin, 1)}m</text>`;
    svg += `</svg>`;

    return {
      version: "v29",
      bfeM,
      freeboardM,
      seaLevelRiseM,
      dfeM: round(dfeM, 2),
      totalElementCount: prof.count,
      floodedElementCount,
      atRiskFreeboardCount,
      lowestElementElevM: round(lowestElementElevM, 2),
      elevationMarginM,
      dfeMarginM,
      damageExposureUsd: round(damageExposureUsd, 0),
      femaZone,
      pass: floodedElementCount === 0 && atRiskFreeboardCount === 0,
      floodedElements: floodedElements.slice(0, 25),
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v30: Real Valid OGC CityGML 3.0 XML Exporter
  // -------------------------------------------------------------------------
  function v30_exportCityGml3(elements = null, opts = {}) {
    const prof = extractBuildingProfile(elements);
    const buildingId = String(opts.buildingId || "FLINT_BLDG_001").replace(/[^A-Za-z0-9_\-]/g, "_");
    const buildingName = String(opts.buildingName || "Flint BIM Studio Building");
    const srsName = String(opts.srsName || "urn:ogc:def:crs:EPSG::4979");
    const originX = Number(opts.originX ?? 551200.0); // UTM Easting m
    const originY = Number(opts.originY ?? 4182400.0); // UTM Northing m
    const originZ = Number(opts.originZ ?? 12.0); // Orthometric elevation m
    const lod = Number(opts.lod ?? 3) >= 3 ? 3 : 2;

    // Map BIM (X, Y_up, Z) -> CityGML (Easting, Northing, Elevation)
    const toCrs = (x, y, z) => [round(originX + x, 3), round(originY + z, 3), round(originZ + y, 3)];
    const lowerCorner = toCrs(prof.minX, prof.minY, prof.minZ);
    const upperCorner = toCrs(prof.maxX, prof.maxY, prof.maxZ);

    function boxSolidXml(idPrefix, x0, y0, z0, x1, y1, z1) {
      const p000 = toCrs(x0, y0, z0), p100 = toCrs(x1, y0, z0);
      const p101 = toCrs(x1, y0, z1), p001 = toCrs(x0, y0, z1);
      const p010 = toCrs(x0, y1, z0), p110 = toCrs(x1, y1, z0);
      const p111 = toCrs(x1, y1, z1), p011 = toCrs(x0, y1, z1);
      const faces = [
        [p000, p001, p101, p100, p000], // bottom
        [p010, p110, p111, p011, p010], // top
        [p000, p100, p110, p010, p000], // north
        [p001, p011, p111, p101, p001], // south
        [p000, p010, p011, p001, p000], // west
        [p100, p101, p111, p110, p100], // east
      ];
      const members = faces.map((ring, idx) => {
        const posList = ring.map((pt) => pt.join(" ")).join(" ");
        return `          <gml:surfaceMember><gml:Polygon gml:id="${idPrefix}_F${idx}"><gml:exterior><gml:LinearRing><gml:posList srsDimension="3">${posList}</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>`;
      }).join("\n");
      return `        <gml:Solid gml:id="${idPrefix}_SOLID">\n          <gml:exterior><gml:Shell>\n${members}\n          </gml:Shell></gml:exterior>\n        </gml:Solid>`;
    }

    const lines = [];
    lines.push(`<?xml version="1.0" encoding="UTF-8"?>`);
    lines.push(`<core:CityModel xmlns:core="http://www.opengis.net/citygml/3.0"`);
    lines.push(`  xmlns:bldg="http://www.opengis.net/citygml/building/3.0"`);
    lines.push(`  xmlns:con="http://www.opengis.net/citygml/construction/3.0"`);
    lines.push(`  xmlns:gen="http://www.opengis.net/citygml/generics/3.0"`);
    lines.push(`  xmlns:gml="http://www.opengis.net/gml/3.2"`);
    lines.push(`  xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"`);
    lines.push(`  gml:id="CM_${buildingId}">`);
    lines.push(`  <gml:name>${escXml(buildingName)} — CityGML 3.0 Export</gml:name>`);
    lines.push(`  <gml:boundedBy>`);
    lines.push(`    <gml:Envelope srsName="${escXml(srsName)}" srsDimension="3">`);
    lines.push(`      <gml:lowerCorner>${lowerCorner.join(" ")}</gml:lowerCorner>`);
    lines.push(`      <gml:upperCorner>${upperCorner.join(" ")}</gml:upperCorner>`);
    lines.push(`    </gml:Envelope>`);
    lines.push(`  </gml:boundedBy>`);
    lines.push(`  <core:cityObjectMember>`);
    lines.push(`    <bldg:Building gml:id="${buildingId}">`);
    lines.push(`      <gml:name>${escXml(buildingName)}</gml:name>`);
    lines.push(`      <core:creationDate>2026-12-19T00:00:00Z</core:creationDate>`);
    lines.push(`      <gen:StringAttribute><gen:name>FlintBIMVersion</gen:name><gen:value>v30-CityGML3.0</gen:value></gen:StringAttribute>`);
    lines.push(`      <gen:DoubleAttribute><gen:name>GrossFloorAreaM2</gen:name><gen:value>${round(prof.gfaM2, 2)}</gen:value></gen:DoubleAttribute>`);
    lines.push(`      <bldg:class>commercial</bldg:class>`);
    lines.push(`      <bldg:storeysAboveGround>${prof.storeys}</bldg:storeysAboveGround>`);
    lines.push(`      <con:height><con:Height><con:highReference>highestRoofEdge</con:highReference><con:lowReference>lowestGroundPoint</con:lowReference><con:status>measured</con:status><con:value uom="m">${round(prof.heightY, 3)}</con:value></con:Height></con:height>`);
    lines.push(`      <core:lod${lod}Solid>`);
    lines.push(boxSolidXml(buildingId, prof.minX, prof.minY, prof.minZ, prof.maxX, prof.maxY, prof.maxZ));
    lines.push(`      </core:lod${lod}Solid>`);

    // Semantic boundary surfaces (Ground, Roof, 4 Envelope Walls) + constructive BIM elements
    const exportElems = prof.elements.slice(0, clamp(Number(opts.maxElements ?? 60), 4, 250));
    let featureCount = 1;
    for (let i = 0; i < exportElems.length; i++) {
      const e = exportElems[i];
      const b = normBounds(e);
      const eid = `${buildingId}_E${i + 1}`;
      const ifcType = String(e.ifcType || "IfcBuildingElement");
      const lowType = ifcType.toLowerCase();
      const surfTag = lowType.includes("roof") ? "con:RoofSurface"
        : lowType.includes("slab") && b.y0 <= 0.5 ? "con:GroundSurface"
          : lowType.includes("wall") ? "con:WallSurface"
            : null;
      if (surfTag) {
        lines.push(`      <core:boundary>`);
        lines.push(`        <${surfTag} gml:id="${eid}">`);
        lines.push(`          <gml:name>${escXml(e.name || ifcType)}</gml:name>`);
        lines.push(`          <gen:StringAttribute><gen:name>IfcGlobalId</gen:name><gen:value>${escXml(e.globalId || eid)}</gen:value></gen:StringAttribute>`);
        lines.push(`          <gen:StringAttribute><gen:name>IfcType</gen:name><gen:value>${escXml(ifcType)}</gen:value></gen:StringAttribute>`);
        lines.push(`        </${surfTag}>`);
        lines.push(`      </core:boundary>`);
      } else {
        lines.push(`      <bldg:buildingConstructiveElement>`);
        lines.push(`        <bldg:BuildingConstructiveElement gml:id="${eid}">`);
        lines.push(`          <gml:name>${escXml(e.name || ifcType)}</gml:name>`);
        lines.push(`          <gen:StringAttribute><gen:name>IfcGlobalId</gen:name><gen:value>${escXml(e.globalId || eid)}</gen:value></gen:StringAttribute>`);
        lines.push(`          <gen:StringAttribute><gen:name>IfcType</gen:name><gen:value>${escXml(ifcType)}</gen:value></gen:StringAttribute>`);
        lines.push(`          <core:lod${lod}Solid>`);
        lines.push(boxSolidXml(eid, b.x0, b.y0, b.z0, b.x1, b.y1, b.z1));
        lines.push(`          </core:lod${lod}Solid>`);
        lines.push(`        </bldg:BuildingConstructiveElement>`);
        lines.push(`      </bldg:buildingConstructiveElement>`);
      }
      featureCount++;
    }

    lines.push(`    </bldg:Building>`);
    lines.push(`  </core:cityObjectMember>`);
    lines.push(`</core:CityModel>`);

    const xml = lines.join("\n");
    // Verify XML tag balance
    const tagRegex = /<\/?([A-Za-z_][\w:.-]*)(?:\s[^>]*)?(\/?)>/g;
    const stack = [];
    let validXml = xml.startsWith("<?xml");
    let m;
    while ((m = tagRegex.exec(xml)) !== null) {
      const full = m[0], tag = m[1], selfClose = m[2] === "/";
      if (full.startsWith("<?") || full.startsWith("<!") || selfClose) continue;
      if (full.startsWith("</")) {
        if (stack.length === 0 || stack[stack.length - 1] !== tag) {
          validXml = false;
          break;
        }
        stack.pop();
      } else {
        stack.push(tag);
      }
    }
    if (stack.length !== 0) validXml = false;

    return {
      version: "v30",
      schemaVersion: "3.0",
      standard: "OGC CityGML 3.0 (20-010)",
      buildingId,
      buildingName,
      srsName,
      lod,
      elementCount: exportElems.length,
      featureCount,
      byteLength: xml.length,
      validXml,
      xml,
    };
  }

  // =========================================================================
  // ERA IV — DEEP COMPUTATIONAL PHYSICS & BUILDING ENGINEERING (v31–v40)
  // =========================================================================

  // -------------------------------------------------------------------------
  // v31: Wind Tunnel Cp, Lawson Pedestrian Comfort Class & 2D CFD Streamline SVG
  // -------------------------------------------------------------------------
  function v31_windCfd(elements = null, opts = {}) {
    const prof = extractBuildingProfile(elements);
    const basicWindSpeedMs = clamp(Number(opts.basicWindSpeedMs ?? 42.0), 15, 85); // ASCE 7 3-s gust
    const meanWindSpeedMs = clamp(Number(opts.meanWindSpeedMs ?? 7.2), 2.0, 18.0); // pedestrian 5%-exceedance ref
    const exposure = String(opts.exposure || "C").toUpperCase();
    const windDirDeg = Number(opts.windDirDeg ?? 0);

    const B = prof.widthX;
    const D = prof.depthZ;
    const H = prof.heightY;
    // ASCE 7-22 Exposure velocity pressure coefficient Kz
    const expParams = { B: { zg: 365.8, alpha: 7.0 }, C: { zg: 274.3, alpha: 9.5 }, D: { zg: 213.4, alpha: 11.5 } }[exposure] || { zg: 274.3, alpha: 9.5 };
    const zEff = Math.max(4.6, H);
    const Kz = 2.01 * Math.pow(zEff / expParams.zg, 2 / expParams.alpha);
    const Kd = 0.85, Kzt = 1.0, Ke = 1.0;
    const qhPa = 0.613 * Kz * Kzt * Kd * Ke * basicWindSpeedMs * basicWindSpeedMs;

    // External pressure coefficients Cp (ASCE 7 Fig. 27.3-1)
    const ratioLB = D / Math.max(1, B);
    const cpWindward = 0.80;
    const cpLeeward = ratioLB <= 1.0 ? -0.50 : ratioLB >= 4.0 ? -0.20 : round(-0.50 + ((ratioLB - 1.0) / 3.0) * 0.30, 2);
    const cpSide = -0.70;
    const cpRoofEdge = H / Math.max(1, D) >= 1.0 ? -1.30 : -0.90;
    const cpRoofField = -0.50;

    // Total wind drag force (base shear) & overturning moment
    const gustG = 0.85;
    const netCp = cpWindward - cpLeeward;
    const windBaseShearKn = (qhPa * gustG * netCp * (B * H)) / 1000;
    const overturningMomentKnM = windBaseShearKn * (0.58 * H);

    // Pedestrian corner speedup & Lawson LDDC comfort classification
    const cornerSpeedup = clamp(1.12 + 0.14 * Math.log(1 + H / 10) + 0.08 * (B / Math.max(4, D)), 1.15, 1.95);
    const pedestrianSpeedMs = meanWindSpeedMs * cornerSpeedup;
    let lawsonClass = "Sitting";
    if (pedestrianSpeedMs > 15.0) lawsonClass = "Safety Exceedance";
    else if (pedestrianSpeedMs > 10.0) lawsonClass = "Uncomfortable";
    else if (pedestrianSpeedMs > 8.0) lawsonClass = "Business Walking";
    else if (pedestrianSpeedMs > 6.0) lawsonClass = "Strolling";
    else if (pedestrianSpeedMs > 4.0) lawsonClass = "Standing";

    // 2D Potential-Flow + Wake-Deflection velocity field around building plan for RK4 streamlines
    const hw = B * 0.5, hd = D * 0.5;
    const aEq = Math.hypot(hw, hd) * 0.72;
    function flowVel(x, y) {
      // Smoothly blended Rankine-oval / doublet + wake recirculation behind x > hw
      const r2 = Math.max(aEq * aEq * 0.35, x * x + y * y);
      const r4 = r2 * r2;
      const doubletX = -(aEq * aEq) * (x * x - y * y) / r4;
      const doubletY = -(aEq * aEq) * (2 * x * y) / r4;
      let u = 1.0 + doubletX;
      let v = doubletY;
      // Wake velocity deficit behind building
      if (x > hw * 0.6 && Math.abs(y) < hd * 1.35) {
        const wakeDecay = Math.exp(-Math.max(0, x - hw) / (B * 1.4)) * Math.exp(-(y * y) / (2 * hd * hd));
        u = lerp(u, 0.25, wakeDecay * 0.75);
        v += -Math.sign(y || 1) * 0.18 * wakeDecay;
      }
      return [u, v];
    }

    // Dark-CAD 2D CFD Flow-Field Streamline SVG
    const W = 740, Hsvg = 340;
    let svg = svgHeader(
      W, Hsvg,
      `v31 · Wind Tunnel CFD (Cp=${cpWindward}/${cpLeeward}) & Lawson Comfort: ${lawsonClass}`,
      `V=${basicWindSpeedMs} m/s (Exp ${exposure}) | q_h=${round(qhPa / 1000, 2)} kPa | V_ped=${round(pedestrianSpeedMs, 1)} m/s`
    );
    const px = 44, py = 48, pw = 652, ph = 258;
    svg += drawGrid(px, py, pw, ph, 12, 6);
    const domX = Math.max(B * 2.6, 48);
    const domY = Math.max(D * 2.4, 30);
    const sx = (x) => px + ((x + domX * 0.42) / domX) * pw;
    const sy = (y) => py + ph * 0.5 - (y / domY) * ph;

    // Trace 15 RK4 streamlines across domain
    const nLines = 15;
    for (let li = 0; li < nLines; li++) {
      let x = -domX * 0.42;
      let y = lerp(-domY * 0.44, domY * 0.44, li / (nLines - 1));
      const pts = [];
      let maxSpd = 1.0;
      const ds = domX / 90;
      for (let st = 0; st < 95; st++) {
        // Skip / deflect if inside building footprint
        if (Math.abs(x) < hw * 1.02 && Math.abs(y) < hd * 1.02) {
          y = (y >= 0 ? 1 : -1) * (hd * 1.06);
        }
        pts.push(`${round(sx(x), 1)},${round(sy(y), 1)}`);
        const [u1, v1] = flowVel(x, y);
        const [u2, v2] = flowVel(x + 0.5 * ds * u1, y + 0.5 * ds * v1);
        const spd = Math.hypot(u2, v2);
        if (spd > maxSpd) maxSpd = spd;
        x += ds * Math.max(0.22, u2);
        y += ds * v2;
        if (x > domX * 0.58 || Math.abs(y) > domY * 0.49) break;
      }
      const col = colorRampHeat(clamp((maxSpd - 0.85) / 0.9, 0, 1));
      svg += `<polyline points="${pts.join(" ")}" fill="none" stroke="${col}" stroke-width="1.5" stroke-opacity="0.88"/>`;
    }

    // Wake vortex ellipses
    const bx1 = sx(-hw), bx2 = sx(hw), by1 = sy(hd), by2 = sy(-hd);
    svg += `<ellipse cx="${round(bx2 + 34, 1)}" cy="${round(sy(hd * 0.42), 1)}" rx="24" ry="12" fill="none" stroke="${CAD.violet}" stroke-width="1.2" stroke-dasharray="3,2"/>`;
    svg += `<ellipse cx="${round(bx2 + 34, 1)}" cy="${round(sy(-hd * 0.42), 1)}" rx="24" ry="12" fill="none" stroke="${CAD.violet}" stroke-width="1.2" stroke-dasharray="3,2"/>`;

    // Building footprint plan with Cp pressure strips
    svg += `<rect x="${round(bx1, 1)}" y="${round(by1, 1)}" width="${round(bx2 - bx1, 1)}" height="${round(by2 - by1, 1)}" fill="#1e293b" stroke="${CAD.text}" stroke-width="2"/>`;
    svg += `<line x1="${round(bx1, 1)}" y1="${round(by1, 1)}" x2="${round(bx1, 1)}" y2="${round(by2, 1)}" stroke="${CAD.rose}" stroke-width="4"/>`;
    svg += `<line x1="${round(bx2, 1)}" y1="${round(by1, 1)}" x2="${round(bx2, 1)}" y2="${round(by2, 1)}" stroke="${CAD.cyan}" stroke-width="4"/>`;
    svg += `<text x="${round((bx1 + bx2) * 0.5, 1)}" y="${round((by1 + by2) * 0.5 - 4, 1)}" text-anchor="middle" fill="${CAD.text}" font-size="10" font-weight="700">${round(B, 0)}m × ${round(D, 0)}m</text>`;
    svg += `<text x="${round((bx1 + bx2) * 0.5, 1)}" y="${round((by1 + by2) * 0.5 + 10, 1)}" text-anchor="middle" fill="${CAD.muted}" font-size="9">H=${round(H, 1)}m · F=${round(windBaseShearKn, 0)} kN</text>`;
    svg += `<text x="${round(bx1 - 6, 1)}" y="${round((by1 + by2) * 0.5 + 3, 1)}" text-anchor="end" fill="${CAD.rose}" font-size="9" font-weight="700">+${cpWindward}</text>`;
    svg += `<text x="${round(bx2 + 6, 1)}" y="${round((by1 + by2) * 0.5 + 3, 1)}" fill="${CAD.cyan}" font-size="9" font-weight="700">${cpLeeward}</text>`;
    svg += `<text x="${round((bx1 + bx2) * 0.5, 1)}" y="${round(by1 - 6, 1)}" text-anchor="middle" fill="${CAD.amber}" font-size="9">Side Cp=${cpSide} (Corner ×${round(cornerSpeedup, 2)})</text>`;
    svg += `<text x="${px + 8}" y="${py + ph - 6}" fill="${CAD.muted}" font-size="9">Wind → (${windDirDeg}°) | Roof Cp: ${cpRoofEdge} (edge) / ${cpRoofField} (field) | Lawson: ${lawsonClass}</text>`;
    svg += `</svg>`;

    return {
      version: "v31",
      basicWindSpeedMs,
      meanWindSpeedMs,
      exposure,
      windDirDeg,
      Kz: round(Kz, 3),
      velocityPressureQhPa: round(qhPa, 1),
      cp: {
        windward: cpWindward,
        leeward: cpLeeward,
        sideWall: cpSide,
        roofEdge: cpRoofEdge,
        roofField: cpRoofField,
      },
      windBaseShearKn: round(windBaseShearKn, 1),
      overturningMomentKnM: round(overturningMomentKnM, 1),
      cornerSpeedup: round(cornerSpeedup, 2),
      pedestrianSpeedMs: round(pedestrianSpeedMs, 2),
      lawsonClass,
      pedestrianPass: pedestrianSpeedMs <= 8.0,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v32: ASCE 7 Response Spectrum Sa(T), Modal T1 & Pushover Curve SVG
  // -------------------------------------------------------------------------
  function v32_seismicPushover(elements = null, opts = {}) {
    const prof = extractBuildingProfile(elements);
    const Sds = clamp(Number(opts.Sds ?? 1.15), 0.15, 2.5);
    const Sd1 = clamp(Number(opts.Sd1 ?? 0.62), 0.08, 1.5);
    const Tl = clamp(Number(opts.Tl ?? 8.0), 4.0, 16.0);
    const Rfactor = clamp(Number(opts.R ?? 8.0), 3.0, 8.0);
    const Ie = clamp(Number(opts.Ie ?? 1.0), 1.0, 1.5);
    const H = prof.heightY;
    // Seismic weight (approx 8.5 kN/m^2 GFA for RC/composite building)
    const seismicWeightKn = Number(opts.seismicWeightKn ?? prof.gfaM2 * 8.5);

    const T0 = 0.2 * (Sd1 / Sds);
    const Ts = Sd1 / Sds;
    function saAt(T) {
      if (T <= 0) return 0.4 * Sds;
      if (T < T0) return Sds * (0.4 + 0.6 * (T / T0));
      if (T <= Ts) return Sds;
      if (T <= Tl) return Sd1 / T;
      return (Sd1 * Tl) / (T * T);
    }

    // Fundamental period T1 (ASCE 7 §12.8.2.1 moment frame)
    const T1 = clamp(0.0724 * Math.pow(H, 0.8), 0.18, 4.5);
    const SaT1 = saAt(T1);
    const CsFixed = clamp(SaT1 / (Rfactor / Ie), Math.max(0.044 * Sds * Ie, 0.01), Sds / (Rfactor / Ie));
    const VdesignFixedKn = CsFixed * seismicWeightKn;

    // Base-isolated system (Lead-Rubber Bearings, T_iso >= 2.4s, damping 18% -> B_M = 1.45)
    const Tiso = Math.max(2.4, T1 * 2.8);
    const Bm = 1.45;
    const SaIso = saAt(Tiso) / Bm;
    const VisoDesignKn = Math.min(VdesignFixedKn * 0.58, SaIso * seismicWeightKn * 0.45);

    // Generate Pushover Capacity Curves (Roof Displacement mm vs Base Shear kN)
    const VyFixed = VdesignFixedKn * 1.45; // overstrength Omega0 ~ 1.45
    const dyFixedMm = H * 1000 * 0.0055; // 0.55% yield drift
    const duFixedMm = H * 1000 * 0.025; // 2.5% collapse prevention drift
    const fixedCurve = [];
    for (let i = 0; i <= 20; i++) {
      const d = (duFixedMm * i) / 20;
      let v;
      if (d <= dyFixedMm) v = VyFixed * (d / dyFixedMm);
      else if (d <= duFixedMm * 0.85) v = VyFixed * (1 + 0.12 * ((d - dyFixedMm) / (duFixedMm * 0.85 - dyFixedMm)));
      else v = VyFixed * (1.12 - 0.18 * ((d - duFixedMm * 0.85) / (duFixedMm * 0.15)));
      fixedCurve.push({ dispMm: round(d, 1), baseShearKn: round(v, 1) });
    }

    // Base-Isolated pushover curve (bearing yields softly at ~45mm, superstructure stays near-elastic)
    const VyIso = VisoDesignKn * 0.65;
    const dyIsoMm = 42.0;
    const duIsoMm = Math.max(duFixedMm * 1.15, 320);
    const isoCurve = [];
    for (let i = 0; i <= 20; i++) {
      const d = (duIsoMm * i) / 20;
      const v = d <= dyIsoMm
        ? VyIso * (d / dyIsoMm)
        : VyIso + (VisoDesignKn * 1.15 - VyIso) * ((d - dyIsoMm) / (duIsoMm - dyIsoMm));
      isoCurve.push({ dispMm: round(d, 1), baseShearKn: round(v, 1) });
    }

    // Performance points (capacity-demand intersection approximation)
    const perfDispFixedMm = round(clamp(SaT1 * GRAVITY * Math.pow(T1 / (2 * PI), 2) * 1000 * 0.88, dyFixedMm * 0.7, duFixedMm * 0.82), 1);
    const perfShearFixedKn = round(VyFixed * (perfDispFixedMm <= dyFixedMm ? perfDispFixedMm / dyFixedMm : 1.05), 1);
    const perfDispIsoMm = round(clamp(SaIso * GRAVITY * Math.pow(Tiso / (2 * PI), 2) * 1000 * 0.62, 65, duIsoMm * 0.78), 1);
    const perfShearIsoKn = round(VyIso + (VisoDesignKn * 1.15 - VyIso) * Math.max(0, (perfDispIsoMm - dyIsoMm) / (duIsoMm - dyIsoMm)), 1);
    const baseShearReductionPct = round(((perfShearFixedKn - perfShearIsoKn) / Math.max(1, perfShearFixedKn)) * 100, 1);

    // Response spectrum table
    const spectrum = [];
    for (let t = 0; t <= 4.0 + 1e-6; t += 0.1) {
      spectrum.push({ T: round(t, 2), Sa: round(saAt(t), 3) });
    }

    // Dual-Panel Dark-CAD SVG: Left = Pushover Curve (Fixed vs Isolated), Right = ASCE 7 Spectrum
    const W = 760, Hsvg = 340;
    let svg = svgHeader(
      W, Hsvg,
      `v32 · ASCE 7 Seismic Spectrum & Pushover Curve (Fixed-Base vs Base-Isolated)`,
      `T1=${round(T1, 2)}s | S_DS=${Sds}g | Shear Reduction: -${baseShearReductionPct}%`
    );
    // Left: Pushover Capacity Curve
    const px = 58, py = 50, pw = 376, ph = 246;
    svg += drawGrid(px, py, pw, ph, 8, 5);
    const maxD = Math.max(duFixedMm, duIsoMm) * 1.05;
    const maxV = Math.max(VyFixed * 1.25, VisoDesignKn * 1.4);
    const mx = (d) => px + (d / maxD) * pw;
    const my = (v) => py + ph - (v / maxV) * ph;
    svg += `<polyline points="${fixedCurve.map((p) => `${round(mx(p.dispMm), 1)},${round(my(p.baseShearKn), 1)}`).join(" ")}" fill="none" stroke="${CAD.rose}" stroke-width="2.5"/>`;
    svg += `<polyline points="${isoCurve.map((p) => `${round(mx(p.dispMm), 1)},${round(my(p.baseShearKn), 1)}`).join(" ")}" fill="none" stroke="${CAD.green}" stroke-width="2.5"/>`;
    // Performance points
    svg += `<circle cx="${round(mx(perfDispFixedMm), 1)}" cy="${round(my(perfShearFixedKn), 1)}" r="5" fill="${CAD.rose}" stroke="${CAD.text}" stroke-width="1.2"/>`;
    svg += `<circle cx="${round(mx(perfDispIsoMm), 1)}" cy="${round(my(perfShearIsoKn), 1)}" r="5" fill="${CAD.green}" stroke="${CAD.text}" stroke-width="1.2"/>`;
    svg += `<text x="${px + 8}" y="${py + 15}" fill="${CAD.text}" font-size="10" font-weight="600">Nonlinear Pushover Capacity (V_b vs Δ_roof)</text>`;
    svg += `<text x="${px + 8}" y="${py + 30}" fill="${CAD.rose}" font-size="9">━ Fixed-Base (Perf: ${round(perfShearFixedKn, 0)} kN @ ${perfDispFixedMm}mm)</text>`;
    svg += `<text x="${px + 8}" y="${py + 44}" fill="${CAD.green}" font-size="9">━ Base-Isolated (Perf: ${round(perfShearIsoKn, 0)} kN @ ${perfDispIsoMm}mm)</text>`;
    svg += `<text x="${px + pw}" y="${py + ph + 16}" text-anchor="end" fill="${CAD.muted}" font-size="9">Roof Displacement (mm)</text>`;

    // Right: ASCE 7 Design Response Spectrum Sa(T)
    const sx0 = 468, sy0 = 50, sw = 270, sh = 246;
    svg += drawGrid(sx0, sy0, sw, sh, 8, 5);
    const maxSa = Math.max(Sds * 1.25, 1.0);
    const tx = (t) => sx0 + (t / 4.0) * sw;
    const ty = (sa) => sy0 + sh - (sa / maxSa) * sh;
    svg += `<polyline points="${spectrum.map((p) => `${round(tx(p.T), 1)},${round(ty(p.Sa), 1)}`).join(" ")}" fill="none" stroke="${CAD.cyan}" stroke-width="2.2"/>`;
    svg += `<line x1="${round(tx(Math.min(4, T1)), 1)}" y1="${sy0}" x2="${round(tx(Math.min(4, T1)), 1)}" y2="${sy0 + sh}" stroke="${CAD.rose}" stroke-width="1.2" stroke-dasharray="3,2"/>`;
    svg += `<line x1="${round(tx(Math.min(4, Tiso)), 1)}" y1="${sy0}" x2="${round(tx(Math.min(4, Tiso)), 1)}" y2="${sy0 + sh}" stroke="${CAD.green}" stroke-width="1.2" stroke-dasharray="3,2"/>`;
    svg += `<text x="${sx0 + 8}" y="${sy0 + 15}" fill="${CAD.text}" font-size="10" font-weight="600">ASCE 7 Spectrum Sa(T)</text>`;
    svg += `<text x="${round(tx(Math.min(4, T1)) + 4, 1)}" y="${sy0 + 34}" fill="${CAD.rose}" font-size="9">T1=${round(T1, 2)}s</text>`;
    svg += `<text x="${round(tx(Math.min(4, Tiso)) - 4, 1)}" y="${sy0 + 50}" text-anchor="end" fill="${CAD.green}" font-size="9">T_iso=${round(Tiso, 2)}s</text>`;
    svg += `<text x="${sx0 + sw}" y="${sy0 + sh + 16}" text-anchor="end" fill="${CAD.muted}" font-size="9">Period T (s)</text>`;
    svg += `</svg>`;

    return {
      version: "v32",
      Sds,
      Sd1,
      T0: round(T0, 3),
      Ts: round(Ts, 3),
      Tl,
      modalPeriodT1Sec: round(T1, 3),
      SaAtT1G: round(SaT1, 3),
      isolatedPeriodSec: round(Tiso, 3),
      SaIsolatedG: round(SaIso, 3),
      seismicWeightKn: round(seismicWeightKn, 0),
      fixedBase: {
        designShearKn: round(VdesignFixedKn, 1),
        perfShearKn: perfShearFixedKn,
        perfDispMm: perfDispFixedMm,
        driftRatioPct: round((perfDispFixedMm / (H * 1000)) * 100, 2),
        curve: fixedCurve,
      },
      baseIsolated: {
        designShearKn: round(VisoDesignKn, 1),
        perfShearKn: perfShearIsoKn,
        perfDispMm: perfDispIsoMm,
        superstructureDriftPct: round((perfDispIsoMm * 0.16 / (H * 1000)) * 100, 2),
        curve: isoCurve,
      },
      baseShearReductionPct,
      spectrum,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v33: 8,760-Hr Annual Building Energy + PV + BESS Dispatch + 12-Month SVG
  // -------------------------------------------------------------------------
  function v33_energy8760(elements = null, opts = {}) {
    const prof = extractBuildingProfile(elements);
    const gfaM2 = Number(opts.gfaM2 ?? prof.gfaM2);
    const roofAreaM2 = Number(opts.roofAreaM2 ?? prof.footprintM2);
    const wallU = clamp(Number(opts.wallU ?? 0.32), 0.12, 1.5);
    const glazingU = clamp(Number(opts.glazingU ?? 1.45), 0.7, 3.2);
    const shgc = clamp(Number(opts.shgc ?? 0.34), 0.15, 0.75);
    const wwr = clamp(Number(opts.wwr ?? prof.estimatedWwr), 0.15, 0.80);
    const pvCoverage = clamp(Number(opts.pvCoverage ?? 0.65), 0.0, 0.90);
    const bessCapacityKwh = clamp(Number(opts.bessCapacityKwh ?? 250), 0, 5000);
    const meanTempC = Number(opts.meanTempC ?? 14.5);
    const seasonalAmpC = Number(opts.seasonalAmpC ?? 11.5);

    const perimeterM = 2 * (prof.widthX + prof.depthZ);
    const grossWallM2 = perimeterM * prof.heightY;
    const glazingM2 = grossWallM2 * wwr;
    const opaqueWallM2 = grossWallM2 * (1 - wwr);
    const uaTotalWK = opaqueWallM2 * wallU + glazingM2 * glazingU + roofAreaM2 * 0.22 + gfaM2 * 0.35; // incl. infiltration/ventilation
    const pvAreaM2 = roofAreaM2 * pvCoverage;
    const pvPeakKw = pvAreaM2 * 0.215; // 21.5% monocrystalline

    const monthDays = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    const monthNames = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const monthly = monthNames.map((name) => ({
      month: name, heatingKwh: 0, coolingKwh: 0, lightingKwh: 0, plugKwh: 0,
      pvKwh: 0, bessDischargeKwh: 0, gridImportKwh: 0, gridExportKwh: 0,
    }));

    let socKwh = bessCapacityKwh * 0.5;
    const maxBessPowerKw = bessCapacityKwh * 0.5;
    let totalHeat = 0, totalCool = 0, totalLight = 0, totalPlug = 0;
    let totalPv = 0, totalBessDisch = 0, totalImport = 0, totalExport = 0;
    let peakGridKw = 0, peakGrossKw = 0;
    let hoursSimulated = 0;

    let dayOfYear = 0;
    for (let m = 0; m < 12; m++) {
      for (let d = 0; d < monthDays[m]; d++) {
        const isWeekend = (dayOfYear % 7) >= 5;
        const seasonAngle = (2 * PI * (dayOfYear - 15)) / 365;
        const dayMeanT = meanTempC - seasonalAmpC * Math.cos(seasonAngle);
        // Clear-sky seasonal peak irradiance (W/m^2)
        const solarPeakWm2 = 620 + 290 * (-Math.cos(seasonAngle));

        for (let hr = 0; hr < 24; hr++) {
          hoursSimulated++;
          const tOut = dayMeanT - 4.8 * Math.cos((2 * PI * (hr - 15)) / 24);
          const occ = isWeekend
            ? (hr >= 9 && hr <= 17 ? 0.22 : 0.08)
            : (hr >= 7 && hr <= 19 ? 0.92 : 0.14);

          const lightKw = (gfaM2 * (7.5 * occ + 0.8)) / 1000;
          const plugKw = (gfaM2 * (8.8 * occ + 2.1)) / 1000;
          const peopleKw = (gfaM2 * 4.5 * occ) / 1000;

          // Solar altitude approximation
          const solarElev = Math.max(0, Math.sin((PI * (hr - 6)) / 12));
          const ghiWm2 = solarElev > 0 ? solarPeakWm2 * Math.pow(solarElev, 1.15) : 0;
          const solarGainKw = (glazingM2 * 0.35 * shgc * ghiWm2) / 1000;

          // Thermal balance
          const setHeat = occ > 0.5 ? 21.0 : 17.5;
          const setCool = occ > 0.5 ? 24.0 : 27.5;
          const envLossKw = (uaTotalWK * (setHeat - tOut)) / 1000;
          const internalKw = lightKw + plugKw + peopleKw + solarGainKw;

          let heatKw = 0, coolKw = 0;
          if (envLossKw > internalKw) {
            heatKw = (envLossKw - internalKw) / 3.1; // Heat pump COP 3.1
          } else {
            const envCoolKw = (uaTotalWK * (tOut - setCool)) / 1000 + internalKw;
            if (envCoolKw > 0) coolKw = envCoolKw / 3.8; // Chiller COP 3.8
          }

          const grossLoadKw = heatKw + coolKw + lightKw + plugKw;
          if (grossLoadKw > peakGrossKw) peakGrossKw = grossLoadKw;

          // Rooftop PV output (PR 0.84)
          const pvKw = (pvAreaM2 * 0.215 * 0.84 * ghiWm2) / 1000;
          let netKw = grossLoadKw - pvKw;
          let bessDischKw = 0;

          // BESS hourly dispatch (charge on surplus, discharge during peak 16..21 or high load)
          if (bessCapacityKwh > 0) {
            if (netKw < 0 && socKwh < bessCapacityKwh * 0.95) {
              const chg = Math.min(-netKw, maxBessPowerKw, (bessCapacityKwh * 0.95 - socKwh) / 0.95);
              socKwh += chg * 0.95;
              netKw += chg;
            } else if (netKw > 0 && (hr >= 16 && hr <= 21) && socKwh > bessCapacityKwh * 0.15) {
              const dis = Math.min(netKw, maxBessPowerKw, (socKwh - bessCapacityKwh * 0.15) * 0.95);
              socKwh -= dis / 0.95;
              netKw -= dis;
              bessDischKw = dis;
            }
          }

          const gridImp = Math.max(0, netKw);
          const gridExp = Math.max(0, -netKw);
          if (gridImp > peakGridKw) peakGridKw = gridImp;

          const mo = monthly[m];
          mo.heatingKwh += heatKw;
          mo.coolingKwh += coolKw;
          mo.lightingKwh += lightKw;
          mo.plugKwh += plugKw;
          mo.pvKwh += pvKw;
          mo.bessDischargeKwh += bessDischKw;
          mo.gridImportKwh += gridImp;
          mo.gridExportKwh += gridExp;

          totalHeat += heatKw; totalCool += coolKw; totalLight += lightKw; totalPlug += plugKw;
          totalPv += pvKw; totalBessDisch += bessDischKw; totalImport += gridImp; totalExport += gridExp;
        }
        dayOfYear++;
      }
    }

    const totalDemandKwh = totalHeat + totalCool + totalLight + totalPlug;
    const grossEuiKwhM2 = totalDemandKwh / Math.max(1, gfaM2);
    const netEuiKwhM2 = (totalDemandKwh - totalPv) / Math.max(1, gfaM2);
    const renewableFractionPct = clamp((totalPv / Math.max(1, totalDemandKwh)) * 100, 0, 150);
    const operationalCo2Tons = (totalImport * 0.34) / 1000; // 0.34 kgCO2/kWh grid factor

    const roundedMonthly = monthly.map((m) => ({
      month: m.month,
      heatingKwh: round(m.heatingKwh, 0),
      coolingKwh: round(m.coolingKwh, 0),
      lightingKwh: round(m.lightingKwh, 0),
      plugKwh: round(m.plugKwh, 0),
      pvKwh: round(m.pvKwh, 0),
      bessDischargeKwh: round(m.bessDischargeKwh, 0),
      gridImportKwh: round(m.gridImportKwh, 0),
    }));

    // Dark-CAD 12-Month Stacked Energy Bar + PV Offset SVG
    const W = 760, Hsvg = 330;
    let svg = svgHeader(
      W, Hsvg,
      `v33 · 8,760-Hr Annual Energy + PV (${round(pvPeakKw, 1)} kWp) + BESS (${bessCapacityKwh} kWh)`,
      `EUI: ${round(grossEuiKwhM2, 1)} → Net ${round(netEuiKwhM2, 1)} kWh/m²·yr | Renewables: ${round(renewableFractionPct, 1)}%`
    );
    const px = 62, py = 48, pw = 674, ph = 228;
    svg += drawGrid(px, py, pw, ph, 12, 5);
    const maxMo = Math.max(...roundedMonthly.map((m) => Math.max(m.heatingKwh + m.coolingKwh + m.lightingKwh + m.plugKwh, m.pvKwh)), 100) * 1.12;
    const barW = (pw / 12) * 0.56;
    const sy = (v) => py + ph - (v / maxMo) * ph;

    const pvPoints = [];
    roundedMonthly.forEach((m, idx) => {
      const cx = px + (idx + 0.5) * (pw / 12);
      const bx = cx - barW * 0.5;
      let acc = 0;
      const segs = [
        [m.plugKwh, CAD.violet],
        [m.lightingKwh, CAD.amber],
        [m.coolingKwh, CAD.cyan],
        [m.heatingKwh, CAD.rose],
      ];
      for (const [val, col] of segs) {
        const yTop = sy(acc + val), yBot = sy(acc);
        svg += `<rect x="${round(bx, 1)}" y="${round(yTop, 1)}" width="${round(barW, 1)}" height="${round(Math.max(0.5, yBot - yTop), 1)}" fill="${col}" fill-opacity="0.82"/>`;
        acc += val;
      }
      pvPoints.push(`${round(cx, 1)},${round(sy(m.pvKwh), 1)}`);
      svg += `<text x="${round(cx, 1)}" y="${py + ph + 14}" text-anchor="middle" fill="${CAD.muted}" font-size="9">${m.month}</text>`;
    });
    svg += `<polyline points="${pvPoints.join(" ")}" fill="none" stroke="${CAD.green}" stroke-width="2.6"/>`;
    svg += `<text x="${px - 6}" y="${py + 10}" text-anchor="end" fill="${CAD.muted}" font-size="9">${Math.round(maxMo / 1000)}MWh</text>`;
    svg += `<text x="${px - 6}" y="${py + ph}" text-anchor="end" fill="${CAD.muted}" font-size="9">0</text>`;
    svg += `<text x="${px + 8}" y="${py + ph + 34}" fill="${CAD.rose}" font-size="9">■ Heat</text>`;
    svg += `<text x="${px + 64}" y="${py + ph + 34}" fill="${CAD.cyan}" font-size="9">■ Cool</text>`;
    svg += `<text x="${px + 120}" y="${py + ph + 34}" fill="${CAD.amber}" font-size="9">■ Light</text>`;
    svg += `<text x="${px + 182}" y="${py + ph + 34}" fill="${CAD.violet}" font-size="9">■ Plug</text>`;
    svg += `<text x="${px + 240}" y="${py + ph + 34}" fill="${CAD.green}" font-size="9">━ Rooftop PV (${round(totalPv / 1000, 1)} MWh/yr) | Peak Shave: ${round(peakGrossKw - peakGridKw, 1)} kW</text>`;
    svg += `</svg>`;

    return {
      version: "v33",
      hoursSimulated,
      gfaM2: round(gfaM2, 1),
      pvPeakKw: round(pvPeakKw, 1),
      bessCapacityKwh,
      annualDemandKwh: round(totalDemandKwh, 0),
      annualPvKwh: round(totalPv, 0),
      annualBessDischargeKwh: round(totalBessDisch, 0),
      annualGridImportKwh: round(totalImport, 0),
      annualGridExportKwh: round(totalExport, 0),
      grossEuiKwhM2: round(grossEuiKwhM2, 1),
      netEuiKwhM2: round(netEuiKwhM2, 1),
      renewableFractionPct: round(renewableFractionPct, 1),
      peakGrossKw: round(peakGrossKw, 1),
      peakGridKw: round(peakGridKw, 1),
      operationalCo2Tons: round(operationalCo2Tons, 1),
      monthly: roundedMonthly,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v34: LEED v4.1 Daylight sDA 300/50%, ASE 1000,250, Glare DGP & Heatmap SVG
  // -------------------------------------------------------------------------
  function v34_daylightLeed(elements = null, opts = {}) {
    const prof = extractBuildingProfile(elements);
    const wwr = clamp(Number(opts.wwr ?? prof.estimatedWwr), 0.15, 0.85);
    const vlt = clamp(Number(opts.vlt ?? 0.62), 0.25, 0.85);
    const overhangDepthM = clamp(Number(opts.overhangDepthM ?? 0.9), 0.0, 3.0);
    const nx = clamp(Math.round(Number(opts.nx ?? 16)), 8, 24);
    const ny = clamp(Math.round(Number(opts.ny ?? 10)), 6, 18);

    const W = prof.widthX;
    const D = prof.depthZ;
    const headHeightM = clamp(prof.typicalStoryH - 0.55, 2.2, 5.0);
    const shadeFactor = clamp(1.0 - overhangDepthM / (headHeightM * 1.45), 0.22, 1.0);
    const skyLux = 14500; // typical daytime exterior diffuse illuminance

    const grid = [];
    let sdaPassCount = 0;
    let aseExceedCount = 0;
    let luxSum = 0;
    let maxVerticalEv = 0;

    for (let j = 0; j < ny; j++) {
      const row = [];
      const z = ((j + 0.5) / ny) * D; // z=0 North, z=D South
      const distSouth = D - z;
      const distNorth = z;
      for (let i = 0; i < nx; i++) {
        const x = ((i + 0.5) / nx) * W;
        const distWest = x;
        const distEast = W - x;
        const minPerim = Math.min(distNorth, distSouth, distEast, distWest);

        // BRE/Lynes multi-facade diffuse daylight factor (%) + interior inter-reflection
        const contrib = (dist, orientMult) =>
          (12.5 * wwr * vlt * orientMult * headHeightM) / Math.pow(dist + 0.72 * headHeightM, 1.25);
        const dfPct =
          contrib(distSouth, 1.22 * shadeFactor) +
          contrib(distNorth, 0.92) +
          contrib(distEast, 0.90) +
          contrib(distWest, 0.90) +
          0.95 * wwr * vlt; // interior bounce

        const medianLux = (dfPct / 100) * skyLux;
        // Occupied hours >= 300 lux (%) using smooth daylight climate CDF
        const da300Pct = clamp((medianLux / 300) * 62, 0, 100);
        // Direct sunlight penetration on South/West perimeter (ASE 1000,250)
        const directDepthS = Math.max(0, headHeightM * 0.95 * shadeFactor - overhangDepthM * 1.15);
        const directDepthEW = Math.max(0, headHeightM * 0.55 * shadeFactor - overhangDepthM * 0.85);
        const directHrs = (distSouth < directDepthS ? 380 * (1 - distSouth / Math.max(0.2, directDepthS)) * vlt : 0) +
          (distWest < directDepthEW ? 240 * (1 - distWest / Math.max(0.2, directDepthEW)) * vlt : 0);

        if (da300Pct >= 50) sdaPassCount++;
        if (directHrs > 250) aseExceedCount++;
        luxSum += medianLux;

        const evEst = medianLux * 1.65;
        if (evEst > maxVerticalEv) maxVerticalEv = evEst;

        row.push({
          x: round(x, 2), z: round(z, 2),
          lux: round(medianLux, 0),
          da300Pct: round(da300Pct, 1),
          directHrs: round(directHrs, 0),
          minPerimM: round(minPerim, 2),
        });
      }
      grid.push(row);
    }

    const totalNodes = nx * ny;
    const sDA_pct = (sdaPassCount / totalNodes) * 100;
    const ASE_pct = (aseExceedCount / totalNodes) * 100;
    const meanLux = luxSum / totalNodes;

    // Wienold & Christoffersen Daylight Glare Probability (DGP) near south perimeter
    const Ev = clamp(maxVerticalEv * 0.55, 400, 9500);
    const Ls = 4200 * vlt * shadeFactor; // window glare source luminance cd/m^2
    const omegaS = 0.22 * wwr;
    const P = 1.6;
    const dgp = clamp(5.87e-5 * Ev + 9.18e-2 * Math.log10(1 + (Ls * Ls * omegaS) / (Math.pow(Ev, 1.87) * P * P)) + 0.16, 0.18, 0.85);
    const glareRating = dgp < 0.35 ? "Imperceptible" : dgp < 0.40 ? "Perceptible" : dgp < 0.45 ? "Disturbing" : "Intolerable";

    // LEED v4.1 EQ Daylight points (Option 1)
    let leedPoints = 0;
    if (ASE_pct <= 10.0) {
      if (sDA_pct >= 75.0) leedPoints = 3;
      else if (sDA_pct >= 55.0) leedPoints = 2;
      else if (sDA_pct >= 40.0) leedPoints = 1;
    }

    // Dark-CAD Floor-Plate Daylight Heatmap SVG
    const Wsvg = 740, Hsvg = 340;
    let svg = svgHeader(
      Wsvg, Hsvg,
      `v34 · LEED v4.1 Daylight Autonomy Heatmap (sDA=${round(sDA_pct, 1)}%, ASE=${round(ASE_pct, 1)}%)`,
      `DGP=${round(dgp, 2)} (${glareRating}) | LEED v4.1: ${leedPoints}/3 pts`
    );
    const px = 48, py = 54, pw = 450, ph = 248;
    const cw = pw / nx, ch = ph / ny;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const cell = grid[j][i];
        const t = clamp(cell.lux / 900, 0, 1);
        const col = colorRampHeat(t);
        const cx = px + i * cw, cy = py + j * ch;
        svg += `<rect x="${round(cx, 1)}" y="${round(cy, 1)}" width="${round(cw + 0.4, 1)}" height="${round(ch + 0.4, 1)}" fill="${col}" fill-opacity="0.86" stroke="#0b1019" stroke-width="0.6"/>`;
        if (cell.directHrs > 250) {
          svg += `<circle cx="${round(cx + cw * 0.5, 1)}" cy="${round(cy + ch * 0.5, 1)}" r="2.2" fill="#ffffff"/>`;
        }
      }
    }
    svg += `<rect x="${px}" y="${py}" width="${pw}" height="${ph}" fill="none" stroke="${CAD.cyan}" stroke-width="2"/>`;
    svg += `<text x="${px + pw * 0.5}" y="${py - 6}" text-anchor="middle" fill="${CAD.muted}" font-size="9">North Facade (WWR ${round(wwr * 100, 0)}%)</text>`;
    svg += `<text x="${px + pw * 0.5}" y="${py + ph + 14}" text-anchor="middle" fill="${CAD.amber}" font-size="9">South Glazed Facade (Overhang ${overhangDepthM}m · White dots = ASE &gt;250h)</text>`;

    // Right metrics box
    const rx = 516, ry = 54, rw = 204, rh = 248;
    svg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="4" fill="${CAD.panel}" stroke="${CAD.gridMajor}"/>`;
    const rows = [
      ["Floor Plate", `${round(W, 1)}m × ${round(D, 1)}m`],
      ["WWR / VLT", `${round(wwr * 100, 0)}% / ${round(vlt * 100, 0)}%`],
      ["sDA (300/50%)", `${round(sDA_pct, 1)}%`],
      ["ASE (1000,250)", `${round(ASE_pct, 1)}%`],
      ["Mean Illuminance", `${round(meanLux, 0)} lux`],
      ["Glare DGP", `${round(dgp, 3)}`],
      ["Glare Class", glareRating],
      ["LEED v4.1 Pts", `${leedPoints} / 3 pts`],
    ];
    rows.forEach(([k, v], idx) => {
      const y = ry + 26 + idx * 27;
      svg += `<text x="${rx + 10}" y="${y}" fill="${CAD.muted}" font-size="9">${escXml(k)}</text>`;
      svg += `<text x="${rx + rw - 10}" y="${y}" text-anchor="end" fill="${idx === 7 ? (leedPoints >= 2 ? CAD.green : CAD.amber) : CAD.text}" font-size="10" font-weight="600">${escXml(v)}</text>`;
    });
    svg += `</svg>`;

    return {
      version: "v34",
      wwr: round(wwr, 2),
      vlt: round(vlt, 2),
      overhangDepthM,
      sDA_pct: round(sDA_pct, 1),
      ASE_pct: round(ASE_pct, 1),
      meanLux: round(meanLux, 0),
      dgp: round(dgp, 3),
      glareRating,
      leedPoints,
      leedPass: leedPoints >= 2,
      gridSize: { nx, ny },
      grid,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v35: NFPA 92 Fire & Smoke Layer Descent, Visibility, Toxic FED & ASET vs RSET
  // -------------------------------------------------------------------------
  function v35_fireSmokeAset(elements = null, opts = {}) {
    const prof = extractBuildingProfile(elements);
    const compartmentAreaM2 = Number(opts.compartmentAreaM2 ?? prof.footprintM2);
    const ceilingHeightM = clamp(Number(opts.ceilingHeightM ?? Math.max(4.5, prof.typicalStoryH * 2.2)), 3.0, 35.0);
    const exhaustRateM3s = clamp(Number(opts.exhaustRateM3s ?? 14.0), 0.0, 120.0);
    const fireGrowthAlpha = clamp(Number(opts.fireGrowthAlpha ?? 0.0469), 0.0029, 0.1876); // Fast t^2 default
    const peakHrrKw = clamp(Number(opts.peakHrrKw ?? 2500), 500, 15000); // sprinklered office/atrium
    const travelDistM = clamp(Number(opts.travelDistM ?? Math.hypot(prof.widthX, prof.depthZ) * 0.75), 10, 120);

    // RSET breakdown (s)
    const tDetect = clamp(Number(opts.tDetectSec ?? 32), 10, 120);
    const tAlarm = clamp(Number(opts.tAlarmSec ?? 15), 5, 60);
    const tPreMove = clamp(Number(opts.tPreMoveSec ?? 65), 20, 240);
    const tTravel = travelDistM / 1.15 + 22; // 1.15 m/s egress speed + exit queue
    const rsetSec = round(tDetect + tAlarm + tPreMove + tTravel, 1);

    // NFPA 92 time-stepped smoke layer descent & tenability simulation (0..600s)
    const dt = 5;
    let z = ceilingHeightM - 0.15; // smoke layer interface height (m)
    let smokeMassKg = 0.01;
    let sootMassKg = 0.0;
    let fed = 0.0;
    let asetSec = 600;
    let asetBreachReason = "NONE (>600s)";
    let asetFound = false;
    const timeline = [];

    for (let t = 0; t <= 600; t += dt) {
      const Q = Math.min(peakHrrKw, fireGrowthAlpha * t * t);
      const Qc = 0.7 * Q; // convective fraction
      // Heskestad axisymmetric plume mass flow (NFPA 92 Eq. 5.5.1.1)
      const zEff = Math.max(0.5, z);
      const mp = Q > 1 ? 0.071 * Math.pow(Qc, 1 / 3) * Math.pow(zEff, 5 / 3) + 0.0018 * Qc : 0;
      const smokeTempC = 22 + Math.min(180, Qc / Math.max(1.5, mp * 1.05));
      const rhoSmoke = 353 / (smokeTempC + 273.15);
      const mExhaust = exhaustRateM3s * rhoSmoke;

      if (t > 0) {
        const netMassIn = Math.max(-smokeMassKg * 0.5, (mp - mExhaust) * dt);
        smokeMassKg = Math.max(0.01, smokeMassKg + netMassIn);
        const layerDepth = clamp(smokeMassKg / (compartmentAreaM2 * rhoSmoke), 0.1, ceilingHeightM - 0.3);
        z = Math.max(0.3, ceilingHeightM - layerDepth);

        // Soot yield (0.07 kg soot per kg fuel, HoC 20 MJ/kg) & CO toxicity
        const fuelBurnKgS = Q / 20000;
        const sootIn = fuelBurnKgS * 0.07 * dt;
        const exhaustFrac = clamp((mExhaust * dt) / Math.max(1, smokeMassKg), 0, 0.35);
        sootMassKg = Math.max(0, sootMassKg * (1 - exhaustFrac) + sootIn);
      }

      const layerVolM3 = Math.max(1.0, compartmentAreaM2 * (ceilingHeightM - z));
      const sootConcKgM3 = sootMassKg / layerVolM3;
      // Jin's visibility formula: S = K / (sigma_m * C_s), K=3 (light-reflecting), sigma_m=8700 m^2/kg
      const visibilityM = sootConcKgM3 > 1e-7 ? Math.min(35, 3.0 / (8700 * sootConcKgM3)) : 35.0;

      // Occupant exposure if smoke descends below head height 2.1m
      const exposed = z < 2.1;
      if (exposed && t > 0) {
        const coPpm = clamp(sootConcKgM3 * 1.8e6, 20, 6000);
        // Purser CO FED increment
        fed += (3.317e-5 * Math.pow(coPpm, 1.036) * 25 * (dt / 60)) / 30;
      }

      if (!asetFound) {
        if (z < 2.0) { asetSec = t; asetBreachReason = "Smoke Layer < 2.0m"; asetFound = true; }
        else if (exposed && visibilityM < 10.0) { asetSec = t; asetBreachReason = "Visibility < 10m"; asetFound = true; }
        else if (fed >= 0.3) { asetSec = t; asetBreachReason = "Toxic FED >= 0.3"; asetFound = true; }
      }

      timeline.push({
        tSec: t,
        hrrKw: round(Q, 0),
        smokeHeightM: round(z, 2),
        visibilityM: round(visibilityM, 1),
        fed: round(fed, 4),
        smokeTempC: round(smokeTempC, 1),
      });
    }

    const marginSec = round(asetSec - rsetSec, 1);
    const safetyFactor = round(asetSec / Math.max(1, rsetSec), 2);
    const pass = marginSec >= 60;
    const minSmokeHeightM = Math.min(...timeline.map((p) => p.smokeHeightM));
    const minVisibilityM = Math.min(...timeline.map((p) => p.visibilityM));

    // Dark-CAD NFPA 92 Smoke Descent & ASET vs RSET SVG
    const W = 740, Hsvg = 320;
    let svg = svgHeader(
      W, Hsvg,
      `v35 · NFPA 92 Smoke Layer Descent & ASET vs RSET Tenability (H=${round(ceilingHeightM, 1)}m)`,
      `ASET=${asetSec}s | RSET=${rsetSec}s | Margin=${marginSec >= 0 ? "+" : ""}${marginSec}s (${pass ? "SAFE" : "FAIL"})`
    );
    const px = 56, py = 50, pw = 656, ph = 226;
    svg += drawGrid(px, py, pw, ph, 12, 5);
    const sx = (t) => px + (t / 600) * pw;
    const syH = (h) => py + ph - (h / ceilingHeightM) * ph;
    const syV = (v) => py + ph - (v / 35) * ph;

    // 2.0m tenability threshold band
    const y2m = syH(2.0);
    svg += `<rect x="${px}" y="${round(y2m, 1)}" width="${pw}" height="${round(py + ph - y2m, 1)}" fill="${CAD.rose}" fill-opacity="0.14"/>`;
    svg += `<line x1="${px}" y1="${round(y2m, 1)}" x2="${px + pw}" y2="${round(y2m, 1)}" stroke="${CAD.rose}" stroke-width="1.4" stroke-dasharray="5,3"/>`;

    // Smoke layer height & visibility polylines
    svg += `<polyline points="${timeline.map((p) => `${round(sx(p.tSec), 1)},${round(syH(p.smokeHeightM), 1)}`).join(" ")}" fill="none" stroke="${CAD.amber}" stroke-width="2.5"/>`;
    svg += `<polyline points="${timeline.map((p) => `${round(sx(p.tSec), 1)},${round(syV(p.visibilityM), 1)}`).join(" ")}" fill="none" stroke="${CAD.cyan}" stroke-width="1.8" stroke-dasharray="4,2"/>`;

    // RSET & ASET vertical markers
    svg += `<line x1="${round(sx(rsetSec), 1)}" y1="${py}" x2="${round(sx(rsetSec), 1)}" y2="${py + ph}" stroke="${CAD.green}" stroke-width="2"/>`;
    svg += `<text x="${round(sx(rsetSec) + 4, 1)}" y="${py + 16}" fill="${CAD.green}" font-size="10" font-weight="700">RSET ${rsetSec}s</text>`;
    svg += `<line x1="${round(sx(asetSec), 1)}" y1="${py}" x2="${round(sx(asetSec), 1)}" y2="${py + ph}" stroke="${CAD.rose}" stroke-width="2"/>`;
    svg += `<text x="${round(sx(asetSec) - 4, 1)}" y="${py + 32}" text-anchor="end" fill="${CAD.rose}" font-size="10" font-weight="700">ASET ${asetSec}s</text>`;
    svg += `<text x="${px - 6}" y="${py + 10}" text-anchor="end" fill="${CAD.muted}" font-size="9">${round(ceilingHeightM, 1)}m</text>`;
    svg += `<text x="${px - 6}" y="${round(y2m + 3, 1)}" text-anchor="end" fill="${CAD.rose}" font-size="9">2.0m</text>`;
    svg += `<text x="${px + 8}" y="${py + ph + 22}" fill="${CAD.amber}" font-size="9">━ Smoke Layer Height (m)</text>`;
    svg += `<text x="${px + 180}" y="${py + ph + 22}" fill="${CAD.cyan}" font-size="9">┅ Visibility (0–35m)</text>`;
    svg += `<text x="${px + pw}" y="${py + ph + 22}" text-anchor="end" fill="${CAD.muted}" font-size="9">Max FED=${round(fed, 3)} | Breach: ${escXml(asetBreachReason)}</text>`;
    svg += `</svg>`;

    return {
      version: "v35",
      compartmentAreaM2: round(compartmentAreaM2, 1),
      ceilingHeightM: round(ceilingHeightM, 2),
      exhaustRateM3s,
      peakHrrKw,
      asetSec,
      rsetSec,
      marginSec,
      safetyFactor,
      asetBreachReason,
      minSmokeHeightM: round(minSmokeHeightM, 2),
      minVisibilityM: round(minVisibilityM, 1),
      maxFed: round(fed, 4),
      rsetBreakdown: { tDetect, tAlarm, tPreMove, tTravel: round(tTravel, 1) },
      pass,
      timeline,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v36: ISO 13788 Glaser Interstitial Condensation Temperature vs Dew-Point SVG
  // -------------------------------------------------------------------------
  function v36_hygrothermalDewPoint(assembly = null) {
    const cfg = (assembly && !Array.isArray(assembly)) ? assembly : {};
    const indoorTempC = Number(cfg.indoorTempC ?? 21.0);
    const indoorRhPct = clamp(Number(cfg.indoorRhPct ?? 55.0), 15, 95);
    const outdoorTempC = Number(cfg.outdoorTempC ?? -8.0);
    const outdoorRhPct = clamp(Number(cfg.outdoorRhPct ?? 85.0), 15, 100);

    const defaultLayers = [
      { name: "Gypsum Board", thicknessMm: 16, lambda: 0.25, mu: 8, color: "#64748b" },
      { name: "Smart Vapor Retarder", thicknessMm: 2, lambda: 0.20, mu: 4500, color: "#a78bfa" },
      { name: "Mineral Wool Batt", thicknessMm: 140, lambda: 0.036, mu: 1.3, color: "#f59e0b" },
      { name: "OSB Sheathing", thicknessMm: 18, lambda: 0.13, mu: 50, color: "#b45309" },
      { name: "Rigid XPS Ext. Insul.", thicknessMm: 50, lambda: 0.032, mu: 120, color: "#0ea5e9" },
      { name: "Brick Veneer Cladding", thicknessMm: 100, lambda: 0.77, mu: 10, color: "#ef4444" },
    ];
    const layers = Array.isArray(assembly) && assembly.length > 0
      ? assembly
      : (Array.isArray(cfg.layers) && cfg.layers.length > 0 ? cfg.layers : defaultLayers);

    function pSat(T) {
      return T >= 0
        ? 610.5 * Math.exp((17.269 * T) / (237.3 + T))
        : 610.5 * Math.exp((21.875 * T) / (265.5 + T));
    }
    function dewPointFromPv(pv) {
      const p = Math.max(10, pv);
      const ln = Math.log(p / 610.5);
      return (237.3 * ln) / (17.269 - ln);
    }

    const Rsi = 0.13, Rse = 0.04;
    const totalThickMm = layers.reduce((s, L) => s + (L.thicknessMm || 10), 0);
    const Rlayers = layers.map((L) => ((L.thicknessMm || 10) / 1000) / Math.max(0.01, L.lambda || 0.2));
    const SdLayers = layers.map((L) => ((L.thicknessMm || 10) / 1000) * Math.max(1, L.mu || 10));
    const Rtotal = Rsi + Rlayers.reduce((a, b) => a + b, 0) + Rse;
    const SdTotal = Math.max(0.01, SdLayers.reduce((a, b) => a + b, 0));
    const uValue = 1 / Rtotal;

    const pvIn = pSat(indoorTempC) * (indoorRhPct / 100);
    const pvOut = pSat(outdoorTempC) * (outdoorRhPct / 100);

    // Compute temperatures, saturation vapor pressure, actual vapor pressure & dew point at each interface
    const interfaces = [];
    let accR = Rsi, accSd = 0, accX = 0;
    const condensationInterfaces = [];
    let minMarginC = Infinity;

    for (let i = 0; i <= layers.length; i++) {
      const T = indoorTempC - (indoorTempC - outdoorTempC) * (accR / Rtotal);
      const ps = pSat(T);
      const pvLinear = pvIn - (pvIn - pvOut) * (accSd / SdTotal);
      const pv = Math.min(pvLinear, ps);
      const tDew = dewPointFromPv(pvLinear);
      const marginC = T - tDew;
      if (marginC < minMarginC) minMarginC = marginC;
      const condenses = pvLinear > ps;
      if (condenses) condensationInterfaces.push({ index: i, positionMm: round(accX, 1), tempC: round(T, 1), dewPointC: round(tDew, 1) });

      interfaces.push({
        index: i,
        label: i === 0 ? "Interior Surface" : i === layers.length ? "Exterior Surface" : `${layers[i - 1].name} / ${layers[i].name}`,
        positionMm: round(accX, 1),
        tempC: round(T, 2),
        dewPointC: round(tDew, 2),
        pSatPa: round(ps, 1),
        pVapPa: round(pv, 1),
        pVapLinearPa: round(pvLinear, 1),
        marginC: round(marginC, 2),
        condenses,
      });

      if (i < layers.length) {
        accR += Rlayers[i];
        accSd += SdLayers[i];
        accX += layers[i].thicknessMm || 10;
      }
    }

    const condensationRisk = condensationInterfaces.length > 0;
    // Glaser condensation rate estimate (g/m^2·hr) if condensation occurs
    const maxExcessPa = Math.max(0, ...interfaces.map((p) => p.pVapLinearPa - p.pSatPa));
    const condensationRateGm2Hr = condensationRisk ? round((maxExcessPa * 2e-10 / Math.max(0.05, SdTotal)) * 3600 * 1000, 3) : 0;

    // Dark-CAD Wall Section + Glaser Temperature vs Dew-Point Profile SVG
    const W = 740, Hsvg = 330;
    let svg = svgHeader(
      W, Hsvg,
      `v36 · ISO 13788 Glaser Hygrothermal Profile (${round(totalThickMm, 0)}mm Wall, U=${round(uValue, 3)} W/m²K)`,
      `In ${indoorTempC}°C/${indoorRhPct}% → Out ${outdoorTempC}°C/${outdoorRhPct}% | ${condensationRisk ? "⚠ CONDENSATION" : "✓ NO CONDENSATION"}`
    );
    const px = 56, py = 50, pw = 656, ph = 224;
    const tMin = Math.min(outdoorTempC, ...interfaces.map((p) => p.dewPointC)) - 4;
    const tMax = Math.max(indoorTempC, ...interfaces.map((p) => p.tempC)) + 4;
    const sx = (xMm) => px + (xMm / Math.max(1, totalThickMm)) * pw;
    const sy = (T) => py + ph - ((T - tMin) / Math.max(1, tMax - tMin)) * ph;

    // Draw compound wall layer bands in background
    let xCur = 0;
    for (const L of layers) {
      const x1 = sx(xCur), x2 = sx(xCur + L.thicknessMm);
      svg += `<rect x="${round(x1, 1)}" y="${py}" width="${round(Math.max(2, x2 - x1), 1)}" height="${ph}" fill="${L.color || CAD.gridMajor}" fill-opacity="0.22" stroke="${CAD.gridMajor}" stroke-width="1"/>`;
      if (x2 - x1 > 44) {
        svg += `<text x="${round((x1 + x2) * 0.5, 1)}" y="${py + ph - 6}" text-anchor="middle" fill="${CAD.muted}" font-size="8">${escXml(L.name.slice(0, 14))}</text>`;
      }
      xCur += L.thicknessMm;
    }
    // 0 degC freeze line
    if (0 >= tMin && 0 <= tMax) {
      const y0 = sy(0);
      svg += `<line x1="${px}" y1="${round(y0, 1)}" x2="${px + pw}" y2="${round(y0, 1)}" stroke="${CAD.axis}" stroke-width="1" stroke-dasharray="4,3"/>`;
      svg += `<text x="${px - 6}" y="${round(y0 + 3, 1)}" text-anchor="end" fill="${CAD.muted}" font-size="9">0°C</text>`;
    }

    // Temperature curve (amber/rose) & Dew-Point curve (cyan)
    const tPts = interfaces.map((p) => `${round(sx(p.positionMm), 1)},${round(sy(p.tempC), 1)}`).join(" ");
    const dpPts = interfaces.map((p) => `${round(sx(p.positionMm), 1)},${round(sy(p.dewPointC), 1)}`).join(" ");
    svg += `<polyline points="${tPts}" fill="none" stroke="${CAD.amber}" stroke-width="2.6"/>`;
    svg += `<polyline points="${dpPts}" fill="none" stroke="${CAD.cyan}" stroke-width="2.2" stroke-dasharray="6,3"/>`;

    // Highlight condensation nodes
    for (const p of interfaces) {
      const cx = sx(p.positionMm), cyT = sy(p.tempC), cyD = sy(p.dewPointC);
      svg += `<circle cx="${round(cx, 1)}" cy="${round(cyT, 1)}" r="3.5" fill="${p.condenses ? CAD.rose : CAD.amber}"/>`;
      svg += `<circle cx="${round(cx, 1)}" cy="${round(cyD, 1)}" r="3" fill="${CAD.cyan}"/>`;
      if (p.condenses) {
        svg += `<circle cx="${round(cx, 1)}" cy="${round(cyT, 1)}" r="8" fill="none" stroke="${CAD.rose}" stroke-width="1.8"/>`;
      }
    }
    svg += `<text x="${px - 6}" y="${py + 10}" text-anchor="end" fill="${CAD.muted}" font-size="9">${round(tMax, 0)}°C</text>`;
    svg += `<text x="${px - 6}" y="${py + ph}" text-anchor="end" fill="${CAD.muted}" font-size="9">${round(tMin, 0)}°C</text>`;
    svg += `<text x="${px + 8}" y="${py + ph + 24}" fill="${CAD.amber}" font-size="9">━ Layer Temperature T(x)</text>`;
    svg += `<text x="${px + 185}" y="${py + ph + 24}" fill="${CAD.cyan}" font-size="9">┅ Dew-Point T_dp(x)</text>`;
    svg += `<text x="${px + pw}" y="${py + ph + 24}" text-anchor="end" fill="${condensationRisk ? CAD.rose : CAD.green}" font-size="9" font-weight="600">Min ΔT=${round(minMarginC, 1)}°C | ΣSd=${round(SdTotal, 1)}m | R=${round(Rtotal, 2)} m²K/W</text>`;
    svg += `</svg>`;

    return {
      version: "v36",
      indoorTempC,
      indoorRhPct,
      outdoorTempC,
      outdoorRhPct,
      totalThicknessMm: round(totalThickMm, 1),
      rTotalM2KW: round(Rtotal, 3),
      uValueWm2K: round(uValue, 3),
      sdTotalM: round(SdTotal, 2),
      minMarginC: round(minMarginC, 2),
      condensationRisk,
      condensationRateGm2Hr,
      condensationInterfaces,
      pass: !condensationRisk,
      interfaces,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v37: ACI 318 Post-Tensioned Slab Tendon Drape & Column Punching Shear
  // -------------------------------------------------------------------------
  function v37_ptPunchingShear(elements = null, opts = {}) {
    const prof = extractBuildingProfile(elements);
    const slabThickMm = clamp(Number(opts.slabThickMm ?? Math.max(200, prof.avgSlabThickM * 1000)), 160, 450);
    const spanM = clamp(Number(opts.spanM ?? Math.max(prof.baySpanX, prof.baySpanZ)), 5.0, 14.0);
    const colC1Mm = clamp(Number(opts.colC1Mm ?? (prof.columns[0] ? prof.columns[0].c1 * 1000 : 500)), 300, 1200);
    const colC2Mm = clamp(Number(opts.colC2Mm ?? (prof.columns[0] ? prof.columns[0].c2 * 1000 : 500)), 300, 1200);
    const fcMpa = clamp(Number(opts.fcMpa ?? 35), 25, 65);
    const fpcMpa = clamp(Number(opts.fpcMpa ?? 1.45), 0.85, 3.5); // average precompression (ACI 318 min 0.86 MPa)
    const sdlKpa = clamp(Number(opts.sdlKpa ?? 1.5), 0.5, 5.0);
    const liveKpa = clamp(Number(opts.liveKpa ?? 2.4), 1.5, 10.0);

    const coverMm = 28;
    const dMm = slabThickMm - 35;
    const swKpa = (slabThickMm / 1000) * 24.5;
    const dlKpa = swKpa + sdlKpa;
    const quKpa = 1.2 * dlKpa + 1.6 * liveKpa;

    // PT Tendon parabolic drape (high over support, low at midspan)
    const yHighMm = slabThickMm - coverMm;
    const yLowMm = coverMm;
    const drapeMm = yHighMm - yLowMm;
    const PeKnM = fpcMpa * slabThickMm; // kN per meter width (MPa * mm = kN/m)
    const wBalKpa = (8 * PeKnM * (drapeMm / 1000)) / (spanM * spanM);
    const pctDeadBalanced = (wBalKpa / dlKpa) * 100;

    // Generate parabolic tendon drape curve over 2 consecutive bays
    const drapeProfile = [];
    for (let i = 0; i <= 40; i++) {
      const u = i / 40; // 0..2 spans
      const x = u * 2 * spanM;
      const local = (u * 2) % 1; // 0..1 within bay
      // Reverse-parabolic profile with inflection at 0.1L
      const y = yLowMm + drapeMm * Math.pow(2 * local - 1, 2);
      drapeProfile.push({ xM: round(x, 2), yMm: round(y, 1) });
    }

    // ACI 318-19 §22.6.5.5 Prestressed Two-Way Punching Shear (Interior Column)
    const tribAreaM2 = Math.max(spanM * spanM, prof.baySpanX * prof.baySpanZ);
    const b0Mm = 2 * (colC1Mm + dMm) + 2 * (colC2Mm + dMm);
    const VuKn = quKpa * (tribAreaM2 - ((colC1Mm + dMm) * (colC2Mm + dMm)) / 1e6);
    // Unbalanced moment transfer (approx 0.07 * qu * L^3 * 0.15)
    const MuKnM = 0.035 * quKpa * spanM * spanM * spanM * 0.18;
    const vuDirectMpa = (VuKn * 1000) / (b0Mm * dMm);
    const gammaV = 1 - 1 / (1 + (2 / 3) * Math.sqrt((colC1Mm + dMm) / (colC2Mm + dMm)));
    const cAB = (colC1Mm + dMm) * 0.5;
    const JcMm4 = (dMm * Math.pow(colC1Mm + dMm, 3)) / 6 + ((colC1Mm + dMm) * Math.pow(dMm, 3)) / 6 + (dMm * (colC2Mm + dMm) * Math.pow(colC1Mm + dMm, 2)) / 2;
    const vuMomentMpa = (gammaV * MuKnM * 1e6 * cAB) / Math.max(1, JcMm4);
    const vuMpa = vuDirectMpa + vuMomentMpa;

    // ACI 318-19 Table 22.6.5.5: beta_p = min(0.29, 0.083*(alpha_s*d/b0 + 1.5)) [SI MPa]
    const alphaS = 40; // interior column
    const betaP = Math.min(0.29, 0.083 * ((alphaS * dMm) / b0Mm + 1.5));
    const VpKn = 0.65 * (2 * PeKnM * (4 * (drapeMm / 1000) / spanM)) * ((colC1Mm + dMm) / 1000); // vertical PT component across perimeter
    const vcMpa = betaP * Math.sqrt(fcMpa) + 0.3 * fpcMpa + (VpKn * 1000) / (b0Mm * dMm);
    const phi = 0.75;
    const phiVcMpa = phi * vcMpa;
    const punchingRatio = vuMpa / Math.max(0.01, phiVcMpa);
    const needsStudRails = punchingRatio > 1.0;
    const maxStudCapMpa = phi * 0.66 * Math.sqrt(fcMpa);
    const studRailsPass = vuMpa <= maxStudCapMpa;

    // Dark-CAD PT Tendon Drape & Critical Perimeter SVG
    const W = 740, Hsvg = 320;
    let svg = svgHeader(
      W, Hsvg,
      `v37 · ACI 318 PT Slab Tendon Drape & Punching Shear (h=${round(slabThickMm, 0)}mm, L=${round(spanM, 1)}m)`,
      `v_u / φv_c = ${round(punchingRatio, 2)} (${needsStudRails ? "STUD RAILS REQ" : "CONCRETE OK"}) | Bal=${round(pctDeadBalanced, 0)}% DL`
    );
    // Top: 2-Bay Parabolic PT Tendon Drape Profile
    const px = 48, py = 54, pw = 450, ph = 134;
    svg += drawGrid(px, py, pw, ph, 10, 4);
    const sx = (x) => px + (x / (2 * spanM)) * pw;
    const sy = (yMm) => py + ph - 22 - (yMm / slabThickMm) * (ph - 44);
    // Slab concrete section
    svg += `<rect x="${px}" y="${round(sy(slabThickMm), 1)}" width="${pw}" height="${round(sy(0) - sy(slabThickMm), 1)}" fill="#1e293b" stroke="${CAD.muted}" stroke-width="1.5"/>`;
    // Columns at 0, L, 2L
    for (const cxPos of [0, spanM, 2 * spanM]) {
      const cx = sx(cxPos);
      svg += `<rect x="${round(cx - 7, 1)}" y="${round(sy(0), 1)}" width="14" height="22" fill="#475569" stroke="${CAD.text}" stroke-width="1"/>`;
    }
    const drapePts = drapeProfile.map((p) => `${round(sx(p.xM), 1)},${round(sy(p.yMm), 1)}`).join(" ");
    svg += `<polyline points="${drapePts}" fill="none" stroke="${CAD.amber}" stroke-width="2.6"/>`;
    svg += `<text x="${px + 8}" y="${py + 14}" fill="${CAD.amber}" font-size="9" font-weight="600">Parabolic PT Tendon Drape (e=${round(drapeMm, 0)}mm, P_e=${round(PeKnM, 0)} kN/m, w_bal=${round(wBalKpa, 2)} kPa)</text>`;

    // Bottom-left: Critical Perimeter Plan Diagram
    const qx = 48, qy = 204, qw = 450, qh = 94;
    svg += `<rect x="${qx}" y="${qy}" width="${qw}" height="${qh}" rx="4" fill="${CAD.panel}" stroke="${CAD.gridMajor}"/>`;
    const ccx = qx + 76, ccy = qy + 47;
    svg += `<rect x="${ccx - 28}" y="${ccy - 28}" width="56" height="56" fill="none" stroke="${needsStudRails ? CAD.rose : CAD.cyan}" stroke-width="2" stroke-dasharray="4,2"/>`;
    svg += `<rect x="${ccx - 14}" y="${ccy - 14}" width="28" height="28" fill="#475569" stroke="${CAD.text}" stroke-width="1.5"/>`;
    svg += `<text x="${qx + 135}" y="${qy + 26}" fill="${CAD.text}" font-size="10" font-weight="600">ACI 318 §22.6.5.5 Critical Perimeter b₀ = ${round(b0Mm, 0)} mm</text>`;
    svg += `<text x="${qx + 135}" y="${qy + 46}" fill="${CAD.muted}" font-size="9">Column ${round(colC1Mm, 0)}×${round(colC2Mm, 0)}mm | d=${round(dMm, 0)}mm | V_u=${round(VuKn, 0)} kN</text>`;
    svg += `<text x="${qx + 135}" y="${qy + 64}" fill="${needsStudRails ? CAD.rose : CAD.green}" font-size="10" font-weight="700">v_u = ${round(vuMpa, 2)} MPa vs φv_c = ${round(phiVcMpa, 2)} MPa (Ratio = ${round(punchingRatio, 2)})</text>`;
    svg += `<text x="${qx + 135}" y="${qy + 80}" fill="${CAD.muted}" font-size="9">${needsStudRails ? `Headed Shear Stud Rails Required (Max φv_n=${round(maxStudCapMpa, 2)} MPa · ${studRailsPass ? "OK" : "THICKEN SLAB"})` : "No Shear Stud Rails Required (Plain PT Concrete Sufficient)"}</text>`;

    // Right: Utilization Gauge & KPIs
    const rx = 516, ry = 54, rw = 204, rh = 244;
    svg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="4" fill="${CAD.panel}" stroke="${CAD.gridMajor}"/>`;
    const kpis = [
      ["Slab Thickness h", `${round(slabThickMm, 0)} mm`],
      ["Effective Depth d", `${round(dMm, 0)} mm`],
      ["Concrete f'c / f_pc", `${fcMpa} / ${fpcMpa} MPa`],
      ["Factored Load q_u", `${round(quKpa, 2)} kPa`],
      ["Balanced DL %", `${round(pctDeadBalanced, 1)}%`],
      ["Factored Shear v_u", `${round(vuMpa, 3)} MPa`],
      ["Capacity φv_c", `${round(phiVcMpa, 3)} MPa`],
      ["Punching Ratio", `${round(punchingRatio, 3)}`],
    ];
    kpis.forEach(([k, v], i) => {
      const y = ry + 26 + i * 27;
      svg += `<text x="${rx + 10}" y="${y}" fill="${CAD.muted}" font-size="9">${escXml(k)}</text>`;
      svg += `<text x="${rx + rw - 10}" y="${y}" text-anchor="end" fill="${i === 7 ? (punchingRatio <= 1 ? CAD.green : CAD.amber) : CAD.text}" font-size="10" font-weight="600">${escXml(v)}</text>`;
    });
    svg += `</svg>`;

    return {
      version: "v37",
      slabThickMm: round(slabThickMm, 0),
      effectiveDepthMm: round(dMm, 0),
      spanM: round(spanM, 2),
      columnMm: [round(colC1Mm, 0), round(colC2Mm, 0)],
      fcMpa,
      fpcMpa,
      drapeMm: round(drapeMm, 1),
      balancedLoadKpa: round(wBalKpa, 2),
      pctDeadBalanced: round(pctDeadBalanced, 1),
      b0Mm: round(b0Mm, 0),
      VuKn: round(VuKn, 1),
      vuMpa: round(vuMpa, 3),
      phiVcMpa: round(phiVcMpa, 3),
      punchingRatio: round(punchingRatio, 3),
      needsStudRails,
      studRailsPass,
      pass: punchingRatio <= 1.0 || studRailsPass,
      drapeProfile,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v38: AISC 360 Bolted Moment End-Plate / Shear-Tab & Base-Plate Anchor Check
  // -------------------------------------------------------------------------
  function v38_aiscSteelConnection(opts = {}) {
    const connType = String(opts.connectionType || "moment_end_plate"); // moment_end_plate | shear_tab | base_plate
    const MuKnM = clamp(Number(opts.MuKnM ?? 240), 0, 4000);
    const VuKn = clamp(Number(opts.VuKn ?? 185), 0, 3000);
    const PuKn = clamp(Number(opts.PuKn ?? 650), 0, 12000);
    const beamDepthMm = clamp(Number(opts.beamDepthMm ?? 533), 200, 1200); // W21x62 = 533mm
    const boltDiaMm = clamp(Number(opts.boltDiaMm ?? 22), 12, 36); // M22 / 7/8"
    const boltCount = clamp(Math.round(Number(opts.boltCount ?? 8)), 2, 24);
    const boltGrade = String(opts.boltGrade || "A490").toUpperCase();
    const plateThickMm = clamp(Number(opts.plateThickMm ?? 25), 8, 80);
    const plateWidthMm = clamp(Number(opts.plateWidthMm ?? 260), 120, 700);
    const fyMpa = clamp(Number(opts.fyMpa ?? 345), 235, 460); // ASTM A572 Gr.50
    const fuMpa = clamp(Number(opts.fuMpa ?? 450), 400, 620);
    const weldSizeMm = clamp(Number(opts.weldSizeMm ?? 10), 5, 22);
    const fcConcreteMpa = clamp(Number(opts.fcConcreteMpa ?? 28), 20, 60);

    // AISC 360-22 Table J3.2 nominal stresses (MPa)
    const boltSpecs = {
      A325: { Fnt: 620, Fnv: 372 },
      A490: { Fnt: 780, Fnv: 469 },
      F1554: { Fnt: 517, Fnv: 310 },
    }[boltGrade] || { Fnt: 780, Fnv: 469 };

    const AbMm2 = (PI * boltDiaMm * boltDiaMm) / 4;
    const phi = 0.75;
    // 1. Bolt Shear Rupture (AISC J3-1)
    const phiRnShearKn = (phi * boltSpecs.Fnv * AbMm2 * boltCount) / 1000;
    const utilBoltShear = VuKn / Math.max(1, phiRnShearKn);

    // 2. Tension Bolts (top half bolts resist flange couple Mu / d_eff)
    const nTensionBolts = Math.max(2, Math.floor(boltCount / 2));
    const leverArmM = Math.max(0.18, (beamDepthMm - 20) / 1000);
    const TuFlangeKn = MuKnM / leverArmM;
    const frvMpa = (VuKn * 1000) / (boltCount * AbMm2);
    // Combined tension + shear interaction (AISC Eq. J3-3a)
    const FntPrime = clamp(1.3 * boltSpecs.Fnt - (boltSpecs.Fnt / (phi * boltSpecs.Fnv)) * frvMpa, 0.25 * boltSpecs.Fnt, boltSpecs.Fnt);
    const phiRnTensionKn = (phi * FntPrime * AbMm2 * nTensionBolts) / 1000;
    const utilBoltTension = connType === "shear_tab" ? 0 : TuFlangeKn / Math.max(1, phiRnTensionKn);

    // 3. Bolt Bearing & Tearout on Plate (AISC J3.10)
    const lcMm = boltDiaMm * 1.5; // clear edge/spacing distance
    const rnBearingSingleN = Math.min(1.2 * lcMm * plateThickMm * fuMpa, 2.4 * boltDiaMm * plateThickMm * fuMpa);
    const phiRnBearingKn = (phi * rnBearingSingleN * boltCount) / 1000;
    const utilBearing = VuKn / Math.max(1, phiRnBearingKn);

    // 4. End-Plate Flexural Yield-Line (AISC Design Guide 4) or Shear-Tab Gross Shear
    const pfMm = 45, sPitchMm = 90, gGageMm = 140;
    const Yp = (plateWidthMm / 2) * (beamDepthMm * (1 / pfMm + 1 / sPitchMm) + 2) + (2 / gGageMm) * (beamDepthMm * (pfMm + sPitchMm));
    const phiMpKnM = (0.90 * fyMpa * plateThickMm * plateThickMm * Yp) / 1e6;
    const utilEndPlate = connType === "shear_tab"
      ? VuKn / Math.max(1, (1.0 * 0.6 * fyMpa * plateThickMm * (beamDepthMm * 0.72)) / 1000)
      : MuKnM / Math.max(1, phiMpKnM);

    // 5. Fillet Weld Strength (E70XX, Fexx = 483 MPa, AISC J2.4)
    const weldLenMm = connType === "shear_tab" ? beamDepthMm * 0.72 * 2 : (plateWidthMm * 0.8 * 4 + beamDepthMm * 1.5);
    const phiRnWeldKn = (0.75 * 0.60 * 483 * 0.707 * weldSizeMm * weldLenMm) / 1000;
    const weldDemandKn = Math.hypot(VuKn, TuFlangeKn * (connType === "shear_tab" ? 0 : 1));
    const utilWeld = weldDemandKn / Math.max(1, phiRnWeldKn);

    // 6. Base-Plate Concrete Bearing & Anchor Rod Check (AISC J8 / Design Guide 1)
    const bpAreaMm2 = Math.max(plateWidthMm * (beamDepthMm * 0.85), 350 * 350);
    const phiPpConcreteKn = (0.65 * 0.85 * fcConcreteMpa * bpAreaMm2 * 1.4) / 1000; // sqrt(A2/A1) = 1.4
    const utilBasePlateBearing = PuKn / Math.max(1, phiPpConcreteKn);

    const limitStates = [
      { name: "Bolt Shear Rupture (J3.6)", demand: `${VuKn} kN`, capacity: `${round(phiRnShearKn, 1)} kN`, utilization: round(utilBoltShear, 3) },
      { name: "Bolt Tension+Shear (J3.7)", demand: `${round(TuFlangeKn, 1)} kN`, capacity: `${round(phiRnTensionKn, 1)} kN`, utilization: round(utilBoltTension, 3) },
      { name: "Plate Bearing/Tearout (J3.10)", demand: `${VuKn} kN`, capacity: `${round(phiRnBearingKn, 1)} kN`, utilization: round(utilBearing, 3) },
      { name: connType === "shear_tab" ? "Shear-Tab Yield (J4.2)" : "End-Plate Yield-Line (DG4)", demand: connType === "shear_tab" ? `${VuKn} kN` : `${MuKnM} kN·m`, capacity: connType === "shear_tab" ? `${round((0.6 * fyMpa * plateThickMm * beamDepthMm * 0.72) / 1000, 1)} kN` : `${round(phiMpKnM, 1)} kN·m`, utilization: round(utilEndPlate, 3) },
      { name: `Fillet Weld ${weldSizeMm}mm E70XX (J2.4)`, demand: `${round(weldDemandKn, 1)} kN`, capacity: `${round(phiRnWeldKn, 1)} kN`, utilization: round(utilWeld, 3) },
      { name: "Base-Plate Concrete Bearing (J8)", demand: `${PuKn} kN`, capacity: `${round(phiPpConcreteKn, 1)} kN`, utilization: round(utilBasePlateBearing, 3) },
    ];
    const governing = limitStates.reduce((a, b) => (b.utilization > a.utilization ? b : a), limitStates[0]);
    const maxUtilization = governing.utilization;
    const pass = maxUtilization <= 1.0;

    // Dark-CAD Steel Connection Shop Detail + Limit-State Bar Chart SVG
    const W = 740, Hsvg = 320;
    let svg = svgHeader(
      W, Hsvg,
      `v38 · AISC 360-22 LRFD Connection Check (${connType.replace(/_/g, " ").toUpperCase()} · ${boltCount}-M${boltDiaMm} ${boltGrade})`,
      `Governing: ${round(maxUtilization * 100, 1)}% (${pass ? "PASS" : "FAIL"})`
    );
    // Left: Connection Elevation Drawing
    const dx = 40, dy = 52, dw = 240, dh = 242;
    svg += `<rect x="${dx}" y="${dy}" width="${dw}" height="${dh}" rx="4" fill="#0d1421" stroke="${CAD.gridMajor}"/>`;
    // Column flange
    svg += `<rect x="${dx + 24}" y="${dy + 16}" width="36" height="${dh - 32}" fill="#334155" stroke="${CAD.cyan}" stroke-width="1.5"/>`;
    // End plate
    svg += `<rect x="${dx + 60}" y="${dy + 34}" width="14" height="${dh - 68}" fill="#475569" stroke="${CAD.amber}" stroke-width="1.5"/>`;
    // Wide-flange beam
    svg += `<rect x="${dx + 74}" y="${dy + 64}" width="142" height="14" fill="#1e3a5f" stroke="${CAD.cyan}" stroke-width="1.4"/>`;
    svg += `<rect x="${dx + 74}" y="${dy + 78}" width="142" height="86" fill="#0f233d" stroke="${CAD.muted}" stroke-width="1"/>`;
    svg += `<rect x="${dx + 74}" y="${dy + 164}" width="142" height="14" fill="#1e3a5f" stroke="${CAD.cyan}" stroke-width="1.4"/>`;
    // Bolts through column & end-plate
    const boltYs = [dy + 48, dy + 90, dy + 150, dy + 192];
    for (const by of boltYs) {
      svg += `<line x1="${dx + 44}" y1="${by}" x2="${dx + 84}" y2="${by}" stroke="${CAD.green}" stroke-width="4"/>`;
      svg += `<rect x="${dx + 75}" y="${by - 5}" width="7" height="10" fill="${CAD.amber}"/>`;
    }
    svg += `<text x="${dx + 144}" y="${dy + 126}" text-anchor="middle" fill="${CAD.text}" font-size="10" font-weight="700">d=${beamDepthMm}mm</text>`;
    svg += `<text x="${dx + 120}" y="${dy + dh - 8}" text-anchor="middle" fill="${CAD.muted}" font-size="9">t_p=${plateThickMm}mm · w=${weldSizeMm}mm E70XX</text>`;

    // Right: Limit-State Utilization Bars
    const rx = 300, ry = 52, rw = 420, rh = 242;
    svg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="4" fill="${CAD.panel}" stroke="${CAD.gridMajor}"/>`;
    limitStates.forEach((ls, idx) => {
      const y = ry + 26 + idx * 36;
      const barW = clamp(ls.utilization, 0, 1.25) / 1.25 * 220;
      const col = ls.utilization > 1.0 ? CAD.rose : ls.utilization > 0.85 ? CAD.amber : CAD.green;
      svg += `<text x="${rx + 12}" y="${y}" fill="${CAD.text}" font-size="9">${escXml(ls.name)}</text>`;
      svg += `<rect x="${rx + 12}" y="${y + 6}" width="220" height="10" rx="2" fill="#1e293b"/>`;
      svg += `<rect x="${rx + 12}" y="${y + 6}" width="${round(barW, 1)}" height="10" rx="2" fill="${col}"/>`;
      svg += `<line x1="${rx + 12 + (1 / 1.25) * 220}" y1="${y + 4}" x2="${rx + 12 + (1 / 1.25) * 220}" y2="${y + 18}" stroke="${CAD.text}" stroke-width="1" stroke-dasharray="2,2"/>`;
      svg += `<text x="${rx + rw - 12}" y="${y + 14}" text-anchor="end" fill="${col}" font-size="10" font-weight="700">${round(ls.utilization * 100, 1)}% (${escXml(ls.demand)}/${escXml(ls.capacity)})</text>`;
    });
    svg += `</svg>`;

    return {
      version: "v38",
      connectionType: connType,
      boltGrade,
      boltDiaMm,
      boltCount,
      plateThickMm,
      weldSizeMm,
      demands: { MuKnM, VuKn, PuKn },
      limitStates,
      governingLimitState: governing.name,
      maxUtilization,
      pass,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v39: Interactive 16x8 SIMP Topology Optimization Density Field + Truss/Arch SVG
  // -------------------------------------------------------------------------
  function v39_simpTopology(opts = {}) {
    const nx = clamp(Math.round(Number(opts.nx ?? 16)), 8, 24);
    const ny = clamp(Math.round(Number(opts.ny ?? 8)), 4, 14);
    const volFrac = clamp(Number(opts.volumeFraction ?? 0.44), 0.2, 0.8);
    const penal = clamp(Number(opts.penal ?? 3.0), 1.5, 4.0);
    const rmin = clamp(Number(opts.rmin ?? 1.45), 1.05, 3.0);
    const maxIter = clamp(Math.round(Number(opts.iterations ?? 16)), 4, 30);
    const loadCase = String(opts.loadCase || "mbb_beam"); // mbb_beam | cantilever | bridge_arch

    // Exact 8x8 Q4 Plane-Stress Unit Stiffness Matrix (E=1, nu=0.3)
    const nu = 0.3;
    const k = [
      1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
      -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8,
    ];
    const KE_IDX = [
      [0, 1, 2, 3, 4, 5, 6, 7],
      [1, 0, 7, 6, 5, 4, 3, 2],
      [2, 7, 0, 5, 6, 3, 4, 1],
      [3, 6, 5, 0, 7, 2, 1, 4],
      [4, 5, 6, 7, 0, 1, 2, 3],
      [5, 4, 3, 2, 1, 0, 7, 6],
      [6, 3, 4, 1, 2, 7, 0, 5],
      [7, 2, 1, 4, 3, 6, 5, 0],
    ];
    const mult = 1 / (1 - nu * nu);
    const KE = new Float64Array(64);
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        KE[r * 8 + c] = mult * k[KE_IDX[r][c]];
      }
    }

    const nElems = nx * ny;
    const nNodes = (nx + 1) * (ny + 1);
    const nDof = 2 * nNodes;
    const nodeIdx = (ix, iy) => ix * (ny + 1) + iy; // column-major: iy=0 top, iy=ny bottom

    // Precompute element DOF maps (8 DOFs per Q4 element)
    const edof = new Int32Array(nElems * 8);
    for (let ex = 0; ex < nx; ex++) {
      for (let ey = 0; ey < ny; ey++) {
        const e = ey * nx + ex;
        const n1 = nodeIdx(ex, ey);
        const n2 = nodeIdx(ex + 1, ey);
        const n3 = nodeIdx(ex + 1, ey + 1);
        const n4 = nodeIdx(ex, ey + 1);
        const base = e * 8;
        edof[base + 0] = 2 * n1; edof[base + 1] = 2 * n1 + 1;
        edof[base + 2] = 2 * n2; edof[base + 3] = 2 * n2 + 1;
        edof[base + 4] = 2 * n3; edof[base + 5] = 2 * n3 + 1;
        edof[base + 6] = 2 * n4; edof[base + 7] = 2 * n4 + 1;
      }
    }

    // Boundary conditions (fixed DOFs) & Force vector F
    const fixed = new Uint8Array(nDof);
    const F = new Float64Array(nDof);
    if (loadCase === "cantilever") {
      for (let iy = 0; iy <= ny; iy++) {
        const n = nodeIdx(0, iy);
        fixed[2 * n] = 1; fixed[2 * n + 1] = 1;
      }
      F[2 * nodeIdx(nx, Math.floor(ny / 2)) + 1] = -1.0;
    } else if (loadCase === "bridge_arch") {
      // Pinned bottom corners, distributed deck load along top
      const nL = nodeIdx(0, ny), nR = nodeIdx(nx, ny);
      fixed[2 * nL] = 1; fixed[2 * nL + 1] = 1;
      fixed[2 * nR] = 1; fixed[2 * nR + 1] = 1;
      for (let ix = 1; ix < nx; ix++) {
        F[2 * nodeIdx(ix, 0) + 1] = -1.0 / (nx - 1);
      }
    } else {
      // Classic MBB half-beam: symmetry X-rollers on left edge, Y-roller on bottom-right, downward load at top-left
      for (let iy = 0; iy <= ny; iy++) fixed[2 * nodeIdx(0, iy)] = 1;
      fixed[2 * nodeIdx(nx, ny) + 1] = 1;
      F[2 * nodeIdx(0, 0) + 1] = -1.0;
    }

    const freeDofs = [];
    const dofMap = new Int32Array(nDof).fill(-1);
    for (let d = 0; d < nDof; d++) {
      if (!fixed[d]) {
        dofMap[d] = freeDofs.length;
        freeDofs.push(d);
      }
    }
    const nFree = freeDofs.length;
    const Ffree = new Float64Array(nFree);
    for (let i = 0; i < nFree; i++) Ffree[i] = F[freeDofs[i]];

    // Precompute sensitivity filter weights
    const filterNbrs = [];
    for (let ey = 0; ey < ny; ey++) {
      for (let ex = 0; ex < nx; ex++) {
        const list = [];
        const rCeil = Math.ceil(rmin);
        for (let jy = Math.max(0, ey - rCeil); jy <= Math.min(ny - 1, ey + rCeil); jy++) {
          for (let jx = Math.max(0, ex - rCeil); jx <= Math.min(nx - 1, ex + rCeil); jx++) {
            const dist = Math.hypot(ex - jx, ey - jy);
            if (dist < rmin) list.push([jy * nx + jx, rmin - dist]);
          }
        }
        filterNbrs.push(list);
      }
    }

    // Jacobi-Preconditioned Conjugate Gradient solver (fast matrix-free assembly for nFree ~ 290)
    const x = new Float64Array(nElems).fill(volFrac);
    const U = new Float64Array(nDof);
    const Ufree = new Float64Array(nFree);
    const Emin = 1e-4;

    function solveFem() {
      const diag = new Float64Array(nFree);
      const scaleE = new Float64Array(nElems);
      for (let e = 0; e < nElems; e++) {
        const Ee = Emin + Math.pow(x[e], penal) * (1 - Emin);
        scaleE[e] = Ee;
        const base = e * 8;
        for (let i = 0; i < 8; i++) {
          const gi = dofMap[edof[base + i]];
          if (gi >= 0) diag[gi] += Ee * KE[i * 8 + i];
        }
      }

      const mulK = (vIn, vOut) => {
        vOut.fill(0);
        const ue = new Float64Array(8);
        for (let e = 0; e < nElems; e++) {
          const Ee = scaleE[e];
          const base = e * 8;
          for (let i = 0; i < 8; i++) {
            const gi = dofMap[edof[base + i]];
            ue[i] = gi >= 0 ? vIn[gi] : 0;
          }
          for (let i = 0; i < 8; i++) {
            const gi = dofMap[edof[base + i]];
            if (gi < 0) continue;
            let sum = 0;
            const row = i * 8;
            for (let j = 0; j < 8; j++) sum += KE[row + j] * ue[j];
            vOut[gi] += Ee * sum;
          }
        }
      };

      const r = new Float64Array(nFree);
      const z = new Float64Array(nFree);
      const p = new Float64Array(nFree);
      const Ap = new Float64Array(nFree);
      mulK(Ufree, Ap);
      let rzOld = 0;
      for (let i = 0; i < nFree; i++) {
        r[i] = Ffree[i] - Ap[i];
        z[i] = r[i] / Math.max(1e-9, diag[i]);
        p[i] = z[i];
        rzOld += r[i] * z[i];
      }
      for (let it = 0; it < 220; it++) {
        if (Math.sqrt(Math.max(0, rzOld)) < 1e-6) break;
        mulK(p, Ap);
        let pAp = 0;
        for (let i = 0; i < nFree; i++) pAp += p[i] * Ap[i];
        if (pAp <= 1e-18) break;
        const alpha = rzOld / pAp;
        let rzNew = 0;
        for (let i = 0; i < nFree; i++) {
          Ufree[i] += alpha * p[i];
          r[i] -= alpha * Ap[i];
          z[i] = r[i] / Math.max(1e-9, diag[i]);
          rzNew += r[i] * z[i];
        }
        const beta = rzNew / Math.max(1e-18, rzOld);
        for (let i = 0; i < nFree; i++) p[i] = z[i] + beta * p[i];
        rzOld = rzNew;
      }

      U.fill(0);
      for (let i = 0; i < nFree; i++) U[freeDofs[i]] = Ufree[i];
    }

    const dc = new Float64Array(nElems);
    const dcFilt = new Float64Array(nElems);
    const complianceHistory = [];
    let initialCompliance = 0;
    let finalCompliance = 0;
    let lastChange = 1.0;

    for (let iter = 0; iter < maxIter; iter++) {
      solveFem();
      let compliance = 0;
      for (let e = 0; e < nElems; e++) {
        const base = e * 8;
        let ueKu = 0;
        for (let i = 0; i < 8; i++) {
          const ui = U[edof[base + i]];
          const row = i * 8;
          let sum = 0;
          for (let j = 0; j < 8; j++) sum += KE[row + j] * U[edof[base + j]];
          ueKu += ui * sum;
        }
        const Ee = Emin + Math.pow(x[e], penal) * (1 - Emin);
        compliance += Ee * ueKu;
        dc[e] = -penal * (1 - Emin) * Math.pow(x[e], penal - 1) * ueKu;
      }
      if (iter === 0) initialCompliance = compliance;
      finalCompliance = compliance;
      complianceHistory.push(round(compliance, 3));

      // Mesh-independency sensitivity filter
      for (let e = 0; e < nElems; e++) {
        let num = 0, den = 0;
        for (const [nb, w] of filterNbrs[e]) {
          num += w * x[nb] * dc[nb];
          den += w;
        }
        dcFilt[e] = num / (Math.max(1e-4, x[e]) * Math.max(1e-9, den));
      }

      // Optimality Criteria (OC) bisection update
      let l1 = 1e-9, l2 = 1e6;
      const move = 0.2;
      const xNew = new Float64Array(nElems);
      while ((l2 - l1) / (l1 + l2) > 1e-4) {
        const lmid = 0.5 * (l1 + l2);
        let sumX = 0;
        for (let e = 0; e < nElems; e++) {
          const Be = Math.sqrt(Math.max(0, -dcFilt[e] / lmid));
          const cand = clamp(x[e] * Be, Math.max(0.001, x[e] - move), Math.min(1.0, x[e] + move));
          xNew[e] = cand;
          sumX += cand;
        }
        if (sumX / nElems > volFrac) l1 = lmid;
        else l2 = lmid;
      }

      lastChange = 0;
      for (let e = 0; e < nElems; e++) {
        const d = Math.abs(xNew[e] - x[e]);
        if (d > lastChange) lastChange = d;
        x[e] = xNew[e];
      }
      if (lastChange < 0.01 && iter >= 6) break;
    }

    const densities = Array.from(x, (v) => round(v, 3));
    const densityGrid = [];
    let achievedSum = 0;
    for (let ey = 0; ey < ny; ey++) {
      const row = [];
      for (let ex = 0; ex < nx; ex++) {
        const v = densities[ey * nx + ex];
        row.push(v);
        achievedSum += v;
      }
      densityGrid.push(row);
    }
    const achievedVolumeFraction = round(achievedSum / nElems, 3);
    const complianceReductionPct = round(((initialCompliance - finalCompliance) / Math.max(1e-6, initialCompliance)) * 100, 1);

    // Dark-CAD SIMP Optimal Truss/Arch Density Field SVG
    const W = 740, Hsvg = 340;
    let svg = svgHeader(
      W, Hsvg,
      `v39 · ${nx}×${ny} SIMP Topology Optimization (${loadCase.replace(/_/g, " ").toUpperCase()}, V_f=${round(achievedVolumeFraction * 100, 0)}%)`,
      `Compliance: ${round(initialCompliance, 1)} → ${round(finalCompliance, 1)} (-${complianceReductionPct}%) | ${complianceHistory.length} iters`
    );
    const px = 62, py = 54, pw = 616, ph = 240;
    const cw = pw / nx, ch = ph / ny;
    svg += `<rect x="${px}" y="${py}" width="${pw}" height="${ph}" fill="#080d16" stroke="${CAD.gridMajor}" stroke-width="1.5"/>`;
    for (let ey = 0; ey < ny; ey++) {
      for (let ex = 0; ex < nx; ex++) {
        const rho = densityGrid[ey][ex];
        const shade = Math.round(lerp(14, 56, rho));
        const greenCh = Math.round(lerp(22, 189, rho));
        const blueCh = Math.round(lerp(36, 248, rho));
        const fill = rho > 0.65 ? `rgb(${shade},${greenCh},${blueCh})` : `rgba(56,189,248,${round(rho * 0.72, 2)})`;
        svg += `<rect x="${round(px + ex * cw, 1)}" y="${round(py + ey * ch, 1)}" width="${round(cw - 0.8, 1)}" height="${round(ch - 0.8, 1)}" fill="${fill}" stroke="#0b1019" stroke-width="0.6"/>`;
      }
    }
    // Load arrow & support markers
    if (loadCase === "bridge_arch") {
      svg += `<polygon points="${px},${py + ph} ${px - 8},${py + ph + 14} ${px + 8},${py + ph + 14}" fill="${CAD.green}"/>`;
      svg += `<polygon points="${px + pw},${py + ph} ${px + pw - 8},${py + ph + 14} ${px + pw + 8},${py + ph + 14}" fill="${CAD.green}"/>`;
      for (let k = 1; k <= 5; k++) {
        const ax = px + (pw * k) / 6;
        svg += `<line x1="${round(ax, 1)}" y1="${py - 14}" x2="${round(ax, 1)}" y2="${py}" stroke="${CAD.rose}" stroke-width="2"/>`;
      }
    } else if (loadCase === "cantilever") {
      svg += `<line x1="${px - 2}" y1="${py}" x2="${px - 2}" y2="${py + ph}" stroke="${CAD.green}" stroke-width="4"/>`;
      svg += `<line x1="${px + pw}" y1="${py + ph * 0.5 - 18}" x2="${px + pw}" y2="${py + ph * 0.5}" stroke="${CAD.rose}" stroke-width="2.5"/>`;
    } else {
      svg += `<line x1="${px - 3}" y1="${py}" x2="${px - 3}" y2="${py + ph}" stroke="${CAD.green}" stroke-width="3" stroke-dasharray="6,3"/>`;
      svg += `<polygon points="${px + pw},${py + ph} ${px + pw - 8},${py + ph + 14} ${px + pw + 8},${py + ph + 14}" fill="${CAD.green}"/>`;
      svg += `<line x1="${px + 2}" y1="${py - 16}" x2="${px + 2}" y2="${py}" stroke="${CAD.rose}" stroke-width="3"/>`;
      svg += `<text x="${px + 12}" y="${py - 5}" fill="${CAD.rose}" font-size="9" font-weight="700">↓ Load F</text>`;
    }
    svg += `<text x="${px}" y="${py + ph + 28}" fill="${CAD.muted}" font-size="9">Exact Q4 Plane-Stress FEM (${nDof} DOFs, p=${penal}, r_min=${rmin}) | Solid cyan = load-bearing truss/arch struts</text>`;
    svg += `</svg>`;

    return {
      version: "v39",
      nx,
      ny,
      loadCase,
      targetVolumeFraction: volFrac,
      achievedVolumeFraction,
      penal,
      rmin,
      iterations: complianceHistory.length,
      initialCompliance: round(initialCompliance, 3),
      finalCompliance: round(finalCompliance, 3),
      complianceReductionPct,
      converged: finalCompliance < initialCompliance,
      complianceHistory,
      densities,
      densityGrid,
      svg,
    };
  }

  // -------------------------------------------------------------------------
  // v40: AISC Design Guide 11 Floor Acceleration (%g) vs Office/Lab/OR Limits
  // -------------------------------------------------------------------------
  function v40_footfallVibration(elements = null, opts = {}) {
    const prof = extractBuildingProfile(elements);
    const beamSpanM = clamp(Number(opts.beamSpanM ?? prof.baySpanX), 4.0, 16.0);
    const girderSpanM = clamp(Number(opts.girderSpanM ?? prof.baySpanZ), 4.0, 16.0);
    const beamSpacingM = clamp(Number(opts.beamSpacingM ?? 2.8), 1.5, 5.0);
    const slabThickMm = clamp(Number(opts.slabThickMm ?? Math.max(135, prof.avgSlabThickM * 1000)), 100, 350);
    const dampingRatio = clamp(Number(opts.dampingRatio ?? 0.03), 0.01, 0.08); // 3% fitted office
    const floorMassKpa = clamp(Number(opts.floorMassKpa ?? ((slabThickMm / 1000) * 24.0 + 0.75 + 0.55)), 2.5, 12.0); // SW + SDL + 11 psf live
    const P0Kn = clamp(Number(opts.P0Kn ?? 0.29), 0.20, 0.50); // AISC DG11 Table 4.1 (0.29 kN office)

    // Transformed composite beam & girder stiffness (composite W18+slab beam, W24+slab girder scaled with span)
    const EsMpa = 200000;
    const IbeamMm4 = Number(opts.IbeamMm4 ?? (1.35e9 * Math.pow(beamSpanM / 9.0, 2.6)));
    const IgirderMm4 = Number(opts.IgirderMm4 ?? (3.65e9 * Math.pow(girderSpanM / 9.0, 2.6)));

    // Simply-supported uniformly-loaded midspan deflections (m) under floor self + sustained live load
    const wBeamKnM = floorMassKpa * beamSpacingM;
    const deltaBeamM = (5 * wBeamKnM * Math.pow(beamSpanM, 4)) / (384 * EsMpa * (IbeamMm4 * 1e-12) * 1000);
    const wGirderKnM = floorMassKpa * beamSpanM;
    const deltaGirderM = (5 * wGirderKnM * Math.pow(girderSpanM, 4)) / (384 * EsMpa * (IgirderMm4 * 1e-12) * 1000);

    // Fundamental frequencies (AISC DG11 §3.2 & Dunkerley combination)
    const beamFreqHz = 0.18 * Math.sqrt(GRAVITY / Math.max(1e-5, deltaBeamM));
    const girderFreqHz = 0.18 * Math.sqrt(GRAVITY / Math.max(1e-5, deltaGirderM));
    const naturalFreqHz = 0.18 * Math.sqrt(GRAVITY / Math.max(1e-5, deltaBeamM + deltaGirderM));

    // Effective panel weights W_j, W_g and combined W (kN)
    const Bbeam = Math.min(2.0 * beamSpanM, girderSpanM * 1.4);
    const WbeamKn = floorMassKpa * Bbeam * beamSpanM;
    const Bgirder = Math.min(1.6 * girderSpanM, beamSpanM * 1.6);
    const WgirderKn = floorMassKpa * Bgirder * girderSpanM;
    const deltaSum = deltaBeamM + deltaGirderM;
    const effectiveWeightKn = (deltaBeamM / deltaSum) * WbeamKn + (deltaGirderM / deltaSum) * WgirderKn;

    // Peak acceleration %g (AISC DG11 Eq. 4-1 for f_n <= 9 Hz; high-frequency impulse eq. for f_n > 9 Hz)
    let peakAccelRatioG;
    let dominantRegime;
    if (naturalFreqHz <= 9.0) {
      dominantRegime = "LOW_FREQ_RESONANT";
      peakAccelRatioG = (P0Kn * Math.exp(-0.35 * naturalFreqHz)) / (dampingRatio * Math.max(10, effectiveWeightKn));
    } else {
      dominantRegime = "HIGH_FREQ_IMPULSIVE";
      const fStep = 2.0;
      const vImpulse = (0.65 * Math.pow(fStep, 1.43)) / (Math.pow(naturalFreqHz, 1.30) * (effectiveWeightKn / 9.81));
      peakAccelRatioG = (2 * PI * naturalFreqHz * vImpulse) / GRAVITY;
    }
    const peakAccelPctG = peakAccelRatioG * 100;
    // ISO 10137 Response Factor R (baseline 0.005 m/s^2 RMS ≈ 0.051%g peak for 4-8 Hz)
    const responseFactorR = peakAccelPctG / 0.072;

    // Serviceability limits across occupancy classes (%g)
    const limits = {
      office: { label: "Office / Residential", limitPctG: 0.50, ratio: round(peakAccelPctG / 0.50, 3), pass: peakAccelPctG <= 0.50 },
      corridor: { label: "Shopping / Corridor", limitPctG: 1.50, ratio: round(peakAccelPctG / 1.50, 3), pass: peakAccelPctG <= 1.50 },
      operatingRoom: { label: "Hospital Operating Room (OR)", limitPctG: 0.15, ratio: round(peakAccelPctG / 0.15, 3), pass: peakAccelPctG <= 0.15 },
      lab: { label: "Precision Research Lab (VC-A)", limitPctG: 0.10, ratio: round(peakAccelPctG / 0.10, 3), pass: peakAccelPctG <= 0.10 },
    };

    // Dark-CAD AISC Design Guide 11 Frequency vs Acceleration Tolerance Curve SVG
    const W = 740, Hsvg = 330;
    let svg = svgHeader(
      W, Hsvg,
      `v40 · AISC Design Guide 11 Floor Footfall Vibration (f_n=${round(naturalFreqHz, 2)} Hz, a_p=${round(peakAccelPctG, 3)}%g)`,
      `Office: ${limits.office.pass ? "PASS" : "FAIL"} | OR: ${limits.operatingRoom.pass ? "PASS" : "FAIL"} | Lab: ${limits.lab.pass ? "PASS" : "FAIL"}`
    );
    const px = 62, py = 50, pw = 420, ph = 236;
    svg += drawGrid(px, py, pw, ph, 10, 6);
    // Log-Y axis from 0.02%g to 3.0%g, X axis from 2 Hz to 14 Hz
    const sx = (f) => px + ((clamp(f, 2, 14) - 2) / 12) * pw;
    const logMin = Math.log10(0.02), logMax = Math.log10(3.0);
    const sy = (pctG) => py + ph - ((Math.log10(clamp(pctG, 0.02, 3.0)) - logMin) / (logMax - logMin)) * ph;

    // ISO/AISC shaped tolerance curves (flat 4-8 Hz, sloping up >8 Hz)
    function limitCurve(basePctG) {
      const pts = [];
      for (let f = 2; f <= 14; f += 0.5) {
        const mult = f < 4 ? Math.sqrt(4 / f) : f <= 8 ? 1.0 : f / 8;
        pts.push(`${round(sx(f), 1)},${round(sy(basePctG * mult), 1)}`);
      }
      return pts.join(" ");
    }
    svg += `<polyline points="${limitCurve(1.50)}" fill="none" stroke="${CAD.muted}" stroke-width="1.5" stroke-dasharray="4,3"/>`;
    svg += `<polyline points="${limitCurve(0.50)}" fill="none" stroke="${CAD.cyan}" stroke-width="2"/>`;
    svg += `<polyline points="${limitCurve(0.15)}" fill="none" stroke="${CAD.amber}" stroke-width="2"/>`;
    svg += `<polyline points="${limitCurve(0.10)}" fill="none" stroke="${CAD.rose}" stroke-width="2"/>`;

    // Floor response operating marker
    const fx = sx(naturalFreqHz), fy = sy(peakAccelPctG);
    const markerCol = limits.lab.pass ? CAD.green : limits.office.pass ? CAD.cyan : CAD.rose;
    svg += `<circle cx="${round(fx, 1)}" cy="${round(fy, 1)}" r="7" fill="${markerCol}" stroke="${CAD.text}" stroke-width="2"/>`;
    svg += `<text x="${round(fx + 10, 1)}" y="${round(fy - 6, 1)}" fill="${markerCol}" font-size="10" font-weight="700">${round(naturalFreqHz, 2)} Hz, ${round(peakAccelPctG, 3)}%g</text>`;
    svg += `<text x="${px - 6}" y="${round(sy(1.5), 1)}" text-anchor="end" fill="${CAD.muted}" font-size="8">1.5%</text>`;
    svg += `<text x="${px - 6}" y="${round(sy(0.5), 1)}" text-anchor="end" fill="${CAD.cyan}" font-size="8">0.5%</text>`;
    svg += `<text x="${px - 6}" y="${round(sy(0.15), 1)}" text-anchor="end" fill="${CAD.amber}" font-size="8">0.15%</text>`;
    svg += `<text x="${px - 6}" y="${round(sy(0.10), 1)}" text-anchor="end" fill="${CAD.rose}" font-size="8">0.10%</text>`;
    svg += `<text x="${px + pw}" y="${py + ph + 16}" text-anchor="end" fill="${CAD.muted}" font-size="9">Fundamental Frequency f_n (Hz)</text>`;

    // Right: Serviceability Summary Table
    const rx = 500, ry = 50, rw = 220, rh = 236;
    svg += `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" rx="4" fill="${CAD.panel}" stroke="${CAD.gridMajor}"/>`;
    const rows = [
      ["Bay Span (L_j × L_g)", `${round(beamSpanM, 1)}m × ${round(girderSpanM, 1)}m`],
      ["Beam / Girder f", `${round(beamFreqHz, 1)} / ${round(girderFreqHz, 1)} Hz`],
      ["Combined f_n", `${round(naturalFreqHz, 2)} Hz`],
      ["Effective Weight W", `${round(effectiveWeightKn, 0)} kN (β=${round(dampingRatio * 100, 1)}%)`],
      ["Peak Accel a_p/g", `${round(peakAccelPctG, 3)} %g (R=${round(responseFactorR, 1)})`],
      ["Office (≤0.50%g)", limits.office.pass ? "PASS" : "FAIL"],
      ["Hospital OR (≤0.15%g)", limits.operatingRoom.pass ? "PASS" : "FAIL"],
      ["Research Lab (≤0.10%g)", limits.lab.pass ? "PASS" : "FAIL"],
    ];
    rows.forEach(([k, v], i) => {
      const y = ry + 26 + i * 26;
      const col = i >= 5 ? (v === "PASS" ? CAD.green : CAD.rose) : CAD.text;
      svg += `<text x="${rx + 10}" y="${y}" fill="${CAD.muted}" font-size="9">${escXml(k)}</text>`;
      svg += `<text x="${rx + rw - 10}" y="${y}" text-anchor="end" fill="${col}" font-size="10" font-weight="600">${escXml(v)}</text>`;
    });
    svg += `</svg>`;

    return {
      version: "v40",
      beamSpanM: round(beamSpanM, 2),
      girderSpanM: round(girderSpanM, 2),
      slabThickMm: round(slabThickMm, 0),
      dampingRatio,
      beamFreqHz: round(beamFreqHz, 2),
      girderFreqHz: round(girderFreqHz, 2),
      naturalFreqHz: round(naturalFreqHz, 2),
      effectiveWeightKn: round(effectiveWeightKn, 1),
      peakAccelPctG: round(peakAccelPctG, 4),
      responseFactorR: round(responseFactorR, 2),
      dominantRegime,
      limits,
      officePass: limits.office.pass,
      svg,
    };
  }

  // =========================================================================
  // 20/20 FALSIFIABLE SELF-TEST SUITE (ERA III v21–v30 + ERA IV v31–v40)
  // =========================================================================

  function runEra3And4SelfTest(elements = null) {
    const t0 = nowMs();
    const elems = Array.isArray(elements) && elements.length > 0 ? elements : createDefaultBimElements();
    const results = [];

    function check(id, name, fn) {
      const s0 = nowMs();
      try {
        const detail = fn();
        results.push({ id, name, pass: true, detail, durationMs: round(nowMs() - s0, 2) });
      } catch (err) {
        results.push({ id, name, pass: false, detail: err && err.message ? err.message : String(err), durationMs: round(nowMs() - s0, 2) });
      }
    }

    function assert(cond, msg) {
      if (!cond) throw new Error(msg || "Assertion failed");
    }

    // v21: Alignment
    check("v21", "IfcAlignment Clothoid & Parabolic Profile", () => {
      const r = v21_alignment({ designSpeedKph: 100, radiusM: 450, spiralLenM: 120 });
      assert(r.ifcEntity === "IfcAlignment", "Missing IfcAlignment");
      assert(Math.abs(r.clothoidA - Math.sqrt(450 * 120)) < 0.05, "Clothoid A mismatch");
      assert(r.stationPoints.length >= 40, "Too few stationPoints");
      assert(r.maxSuperelevationPct > 2 && r.maxSuperelevationPct <= 8, "Invalid superelevation");
      assert(r.svg.includes("<svg") && r.svg.includes("</svg>"), "Invalid SVG");
      return `A=${r.clothoidA}m, e=${r.maxSuperelevationPct}%, ${r.stationPoints.length} stations`;
    });

    // v22: Bridge + 3D Mesh
    check("v22", "IfcBridge Box-Girder/Cable-Stayed + 3D Mesh", () => {
      const r = v22_bridge({ bridgeType: "cable_stayed", spanM: 160, deckWidthM: 16.4 });
      assert(r.ifcEntity === "IfcBridge", "Missing IfcBridge");
      assert(r.mesh.positions instanceof Float32Array && r.mesh.positions.length > 300, "Invalid mesh positions");
      assert(r.mesh.normals instanceof Float32Array && r.mesh.normals.length === r.mesh.positions.length, "Normals length mismatch");
      assert(r.mesh.uvs instanceof Float32Array && r.mesh.uvs.length === (r.mesh.vertexCount * 2), "UVs length mismatch");
      assert(r.mesh.indices instanceof Uint32Array && r.mesh.triangleCount > 100, "Invalid indices");
      for (let i = 0; i < r.mesh.indices.length; i++) {
        assert(r.mesh.indices[i] < r.mesh.vertexCount, "Index out of bounds");
      }
      assert(r.structural.maxCableTensionKn > 0, "Cable tension must be positive");
      return `${r.mesh.vertexCount} verts, ${r.mesh.triangleCount} tris, T_cable=${r.structural.maxCableTensionKn} kN`;
    });

    // v23: Tunnel
    check("v23", "IfcTunnel TBM Segmental Ring & Rock Bolts", () => {
      const r = v23_tunnel({ excavatedDiaM: 10.8, overburdenM: 32 });
      const rDeep = v23_tunnel({ excavatedDiaM: 10.8, overburdenM: 95 });
      assert(r.ifcEntity === "IfcTunnel", "Missing IfcTunnel");
      assert(rDeep.overburdenStressMpa > r.overburdenStressMpa * 2.2, "Overburden stress not monotonic with depth");
      assert(r.ringThicknessMm >= 300 && r.groutVolM3 > 500, "Unrealistic lining or grout volume");
      assert(r.rockBolts.totalCount > 100, "Rock bolt count missing");
      return `σv=${r.overburdenStressMpa} MPa, t=${r.ringThicknessMm}mm, grout=${r.groutVolM3} m³`;
    });

    // v24: Stormwater
    check("v24", "Stormwater Rational Q=CiA & Manning Pipe Sizing", () => {
      const r = v24_stormwater({ areaHa: 4.8, runoffC: 0.72, intensityMmHr: 85, slopePct: 1.2 });
      const expectedQ = (0.72 * 85 * 4.8) / 360;
      assert(Math.abs(r.peakRunoffM3s - expectedQ) < 0.001, "Rational Q=CiA/360 mismatch");
      assert(r.fullCapacityM3s >= r.peakRunoffM3s, "Selected pipe undersized");
      assert(r.velocityMs >= 0.75 && r.velocityMs <= 4.5, "Velocity out of safe band");
      assert(r.pass === true, "Expected default pipe to pass");
      return `Q=${r.peakRunoffM3s} m³/s, Ø${r.selectedDiaMm}mm, V=${r.velocityMs} m/s`;
    });

    // v25: Geotech
    check("v25", "Geotech 4-Layer Borehole & Meyerhof Pile Capacity", () => {
      const r = v25_geotech({ pileDiaM: 0.9, pileLengthM: 19.5, workingLoadKn: 2200 });
      const rShort = v25_geotech({ pileDiaM: 0.9, pileLengthM: 8.0, workingLoadKn: 2200 });
      assert(r.layers.length === 4, "Expected 4 borehole layers");
      assert(r.ultimateLoadKn > rShort.ultimateLoadKn, "Deeper pile in dense gravel must have higher capacity");
      assert(Math.abs(r.safeLoadKn - r.ultimateLoadKn / r.factorOfSafety) < 1.0, "FS math mismatch");
      assert(r.settlementMm > 0 && r.settlementMm < 50, "Unrealistic settlement");
      return `q_u=${r.q_u_kPa} kPa, Q_safe=${r.safeLoadKn} kN, δ=${r.settlementMm} mm`;
    });

    // v26: Mass-Haul
    check("v26", "Corridor Mass-Haul Curve & Balance Station", () => {
      const r = v26_massHaul({ totalLenM: 1200, stepM: 50 });
      assert(r.totalCutM3 > 0 && r.totalFillM3 > 0, "Cut/Fill volumes must be positive");
      assert(r.balancePointStation > 0 && r.balancePointStation <= 1200, "Invalid balance point station");
      assert(r.svg.includes("Balance"), "Missing balance annotation in SVG");
      return `Cut=${r.totalCutM3} m³, Fill=${r.totalFillM3} m³, Balance=${r.balancePointStation}m`;
    });

    // v27: Traffic Sight & IDM LOS
    check("v27", "AASHTO SSD & IDM Car-Following Corridor LOS", () => {
      const rFree = v27_trafficSight({ designSpeedKph: 100, demandFlowVphpl: 650 });
      const rCong = v27_trafficSight({ designSpeedKph: 100, demandFlowVphpl: 2300 });
      assert(rFree.stoppingSightDistM > 140 && rFree.stoppingSightDistM < 260, "AASHTO SSD out of range for 100kph");
      assert("ABCDEF".includes(rFree.los) && "ABCDEF".includes(rCong.los), "Invalid LOS letter");
      assert(rCong.densityVehKmLn > rFree.densityVehKmLn, "Higher demand must raise density");
      return `SSD=${rFree.stoppingSightDistM}m, LOS(650)=${rFree.los}, LOS(2300)=${rCong.los}`;
    });

    // v28: Utility Clash
    check("v28", "Underground Gas/Water/Fiber/Power Separation Check", () => {
      const rDef = v28_utilityClash();
      assert(rDef.violationCount >= 1, "Default tight gas/power spacing should trigger separation violation");
      const rClean = v28_utilityClash({
        utilities: [
          { id: "G1", type: "gas", x: 1.0, depth: 1.0, diameterM: 0.2 },
          { id: "P1", type: "power", x: 2.5, depth: 1.0, diameterM: 0.2 },
          { id: "W1", type: "water", x: 4.0, depth: 1.2, diameterM: 0.3 },
          { id: "S1", type: "sewer", x: 8.0, depth: 2.4, diameterM: 0.4 },
        ],
      });
      assert(rClean.pass === true && rClean.violationCount === 0, "Well-separated corridor should pass");
      return `Default violations=${rDef.violationCount}, Clean corridor pass=${rClean.pass}`;
    });

    // v29: Floodplain vs Live BIM Elements
    check("v29", "100-Yr Storm Surge Floodplain vs Live BIM Elements", () => {
      const r = v29_floodplain(elems, { bfeM: 2.8 });
      const rDry = v29_floodplain(elems, { bfeM: -2.0 });
      assert(r.floodedElementCount > 0, "Ground elements at y=0 should be inundated at BFE=2.8m");
      assert(r.damageExposureUsd > 10000, "Damage exposure should be positive");
      assert(rDry.floodedElementCount === 0 && rDry.elevationMarginM > 0, "Negative BFE should leave building dry");
      return `Flooded=${r.floodedElementCount}/${r.totalElementCount}, Exposure=$${r.damageExposureUsd}, Margin=${r.elevationMarginM}m`;
    });

    // v30: OGC CityGML 3.0 XML Exporter
    check("v30", "OGC CityGML 3.0 XML Exporter", () => {
      const r = v30_exportCityGml3(elems, { buildingId: "TEST_BLDG_30", lod: 3 });
      assert(r.validXml === true, "CityGML 3.0 XML failed well-formedness tag check");
      assert(r.xml.includes("http://www.opengis.net/citygml/3.0"), "Missing CityGML 3.0 core namespace");
      assert(r.xml.includes("http://www.opengis.net/citygml/building/3.0"), "Missing CityGML 3.0 building namespace");
      assert(r.xml.includes("<bldg:Building") && r.xml.includes("<gml:Solid"), "Missing Building/Solid elements");
      return `Valid XML (${r.byteLength} B, ${r.featureCount} features, LoD${r.lod})`;
    });

    // v31: Wind CFD
    check("v31", "Wind Tunnel Cp, Lawson Comfort & 2D Streamline SVG", () => {
      const rLow = v31_windCfd(elems, { basicWindSpeedMs: 30 });
      const rHigh = v31_windCfd(elems, { basicWindSpeedMs: 55 });
      assert(rHigh.velocityPressureQhPa > rLow.velocityPressureQhPa * 3.0, "Velocity pressure must scale as V^2");
      assert(rHigh.windBaseShearKn > rLow.windBaseShearKn * 3.0, "Wind shear must scale with q_h");
      assert(rHigh.cp.windward === 0.8 && rHigh.cp.leeward < 0, "Invalid ASCE 7 Cp values");
      assert(rHigh.svg.includes("<polyline"), "Missing CFD streamlines in SVG");
      return `q_h(55)=${rHigh.velocityPressureQhPa} Pa, Lawson=${rHigh.lawsonClass}`;
    });

    // v32: Seismic Pushover
    check("v32", "ASCE 7 Seismic Spectrum & Fixed vs Base-Isolated Pushover", () => {
      const r = v32_seismicPushover(elems, { Sds: 1.15, Sd1: 0.62 });
      assert(r.modalPeriodT1Sec > 0.1 && r.isolatedPeriodSec > r.modalPeriodT1Sec, "Isolated period must exceed fixed T1");
      assert(r.baseIsolated.perfShearKn < r.fixedBase.perfShearKn, "Base isolation must reduce seismic base shear");
      assert(r.baseShearReductionPct > 25, "Expected significant base shear reduction");
      return `T1=${r.modalPeriodT1Sec}s, T_iso=${r.isolatedPeriodSec}s, Shear -${r.baseShearReductionPct}%`;
    });

    // v33: Energy 8760 + PV + BESS
    check("v33", "8,760-Hr Annual Energy + PV + BESS Dispatch", () => {
      const r = v33_energy8760(elems, { pvCoverage: 0.65, bessCapacityKwh: 250 });
      assert(r.hoursSimulated === 8760, "Must simulate exact 8,760 hours");
      assert(r.monthly.length === 12, "Must aggregate 12 months");
      assert(r.annualPvKwh > 10000 && r.netEuiKwhM2 < r.grossEuiKwhM2, "PV must lower Net EUI");
      assert(r.annualBessDischargeKwh > 0, "BESS must dispatch stored energy");
      return `8,760h | EUI ${r.grossEuiKwhM2}→${r.netEuiKwhM2} kWh/m², PV=${round(r.annualPvKwh / 1000, 1)} MWh`;
    });

    // v34: Daylight LEED v4.1
    check("v34", "LEED v4.1 Daylight sDA/ASE/DGP & Floor Heatmap", () => {
      const r = v34_daylightLeed(elems, { wwr: 0.45, vlt: 0.65, overhangDepthM: 1.1 });
      assert(r.sDA_pct > 20 && r.sDA_pct <= 100, "Invalid sDA");
      assert(r.ASE_pct >= 0 && r.ASE_pct <= 100, "Invalid ASE");
      assert(r.dgp >= 0.18 && r.dgp <= 0.85, "Invalid DGP glare metric");
      assert(r.grid.length === 10 && r.grid[0].length === 16, "Unexpected grid dimensions");
      return `sDA=${r.sDA_pct}%, ASE=${r.ASE_pct}%, DGP=${r.dgp}, LEED=${r.leedPoints}pts`;
    });

    // v35: Fire & Smoke NFPA 92
    check("v35", "NFPA 92 Smoke Descent, Visibility, FED & ASET vs RSET", () => {
      const r = v35_fireSmokeAset(elems, { exhaustRateM3s: 16, ceilingHeightM: 8.5 });
      const rLowNoExh = v35_fireSmokeAset(elems, { exhaustRateM3s: 0, ceilingHeightM: 4.2 });
      assert(r.rsetSec > 60 && r.asetSec > 0, "Invalid ASET/RSET");
      assert(rLowNoExh.asetSec < 600, "Unexhausted low ceiling must breach tenability within 600s");
      assert(r.asetSec > rLowNoExh.asetSec, "Atrium exhaust must strictly increase ASET");
      assert(r.timeline.length > 50, "Incomplete timeline");
      return `ASET=${r.asetSec}s (unexh=${rLowNoExh.asetSec}s), RSET=${r.rsetSec}s, Margin=${r.marginSec}s`;
    });

    // v36: Hygrothermal Glaser Dew-Point
    check("v36", "ISO 13788 Glaser Interstitial Dew-Point Profile", () => {
      const rSafe = v36_hygrothermalDewPoint({ indoorTempC: 21, indoorRhPct: 45, outdoorTempC: -5, outdoorRhPct: 80 });
      const rWet = v36_hygrothermalDewPoint({
        indoorTempC: 22, indoorRhPct: 80, outdoorTempC: -18, outdoorRhPct: 90,
        layers: [
          { name: "Gypsum", thicknessMm: 15, lambda: 0.25, mu: 6 },
          { name: "Fiberglass", thicknessMm: 150, lambda: 0.04, mu: 1.2 },
          { name: "Exterior Foil Vapor Barrier", thicknessMm: 2, lambda: 0.2, mu: 50000 },
        ],
      });
      assert(rSafe.uValueWm2K > 0.1 && rSafe.uValueWm2K < 0.6, "Unrealistic wall U-value");
      assert(rWet.condensationRisk === true, "Cold-side vapor barrier must trigger interstitial condensation");
      return `Safe U=${rSafe.uValueWm2K} (cond=${rSafe.condensationRisk}), Cold-barrier cond=${rWet.condensationRisk}`;
    });

    // v37: PT Slab Tendon Drape & Punching Shear
    check("v37", "ACI 318 PT Slab Tendon Drape & Punching Shear", () => {
      const r = v37_ptPunchingShear(elems, { slabThickMm: 225, spanM: 8.5, fpcMpa: 1.5 });
      const rThin = v37_ptPunchingShear(elems, { slabThickMm: 165, spanM: 10.5, fpcMpa: 0.9 });
      assert(r.punchingRatio > 0 && r.phiVcMpa > 0.5, "Invalid punching shear output");
      assert(rThin.punchingRatio > r.punchingRatio, "Thinner/longer slab must raise punching ratio");
      assert(r.drapeProfile.length === 41, "Expected 41 drape profile points");
      return `Ratio=${r.punchingRatio} (thin=${rThin.punchingRatio}), Bal=${r.pctDeadBalanced}% DL`;
    });

    // v38: AISC 360 Steel Connection
    check("v38", "AISC 360 Bolted Moment End-Plate & Base-Plate Check", () => {
      const rOk = v38_aiscSteelConnection({ MuKnM: 220, VuKn: 160, PuKn: 600, boltCount: 8, boltDiaMm: 22 });
      const rOver = v38_aiscSteelConnection({ MuKnM: 1400, VuKn: 900, PuKn: 600, boltCount: 4, boltDiaMm: 16, plateThickMm: 12 });
      assert(rOk.limitStates.length === 6, "Expected 6 AISC limit states");
      assert(rOk.pass === true, "Adequate connection should pass");
      assert(rOver.pass === false && rOver.maxUtilization > 1.0, "Overloaded connection must fail");
      return `OK util=${rOk.maxUtilization}, Overload util=${rOver.maxUtilization}`;
    });

    // v39: 16x8 SIMP Topology Optimization
    check("v39", "16x8 Q4 FEM SIMP Topology Optimization", () => {
      const r = v39_simpTopology({ nx: 16, ny: 8, volumeFraction: 0.44, iterations: 14, loadCase: "mbb_beam" });
      assert(r.densities.length === 128, "Expected 16x8 = 128 elements");
      assert(r.finalCompliance < r.initialCompliance, "SIMP must strictly decrease compliance");
      assert(Math.abs(r.achievedVolumeFraction - 0.44) < 0.03, "Volume fraction constraint drifted");
      return `Compliance ${r.initialCompliance}→${r.finalCompliance} (-${r.complianceReductionPct}%), Vf=${r.achievedVolumeFraction}`;
    });

    // v40: AISC DG11 Footfall Vibration
    check("v40", "AISC Design Guide 11 Floor Footfall Vibration", () => {
      const r = v40_footfallVibration(elems, { beamSpanM: 8.5, girderSpanM: 8.0, dampingRatio: 0.03 });
      const rLong = v40_footfallVibration(elems, { beamSpanM: 13.5, girderSpanM: 12.0, dampingRatio: 0.02 });
      assert(r.naturalFreqHz > 2 && r.naturalFreqHz < 20, "Natural frequency out of realistic range");
      assert(r.peakAccelPctG > 0, "Peak acceleration must be positive");
      assert(rLong.naturalFreqHz < r.naturalFreqHz, "Longer span must lower natural frequency");
      return `f_n=${r.naturalFreqHz} Hz, a_p=${r.peakAccelPctG}%g (Office:${r.limits.office.pass ? "PASS" : "FAIL"}, Lab:${r.limits.lab.pass ? "PASS" : "FAIL"})`;
    });

    const passed = results.filter((r) => r.pass).length;
    const failed = results.length - passed;
    return {
      suite: "Flint BIM Studio Era III (v21-v30) & Era IV (v31-v40)",
      passed,
      failed,
      total: results.length,
      allPass: failed === 0 && passed === 20,
      durationMs: round(nowMs() - t0, 1),
      results,
    };
  }

  // =========================================================================
  // Public Module Export (Browser window, globalThis, CommonJS)
  // =========================================================================

  const API = {
    VERSION: "v40.0",
    // Era III — Heavy Civil & IFC4.3 Infrastructure (v21–v30)
    v21_alignment,
    v22_bridge,
    v23_tunnel,
    v24_stormwater,
    v25_geotech,
    v26_massHaul,
    v27_trafficSight,
    v28_utilityClash,
    v29_floodplain,
    v30_exportCityGml3,
    // Era IV — Deep Computational Physics & Building Engineering (v31–v40)
    v31_windCfd,
    v32_seismicPushover,
    v33_energy8760,
    v34_daylightLeed,
    v35_fireSmokeAset,
    v36_hygrothermalDewPoint,
    v37_ptPunchingShear,
    v38_aiscSteelConnection,
    v39_simpTopology,
    v40_footfallVibration,
    // Helpers & Self-Test
    createDefaultBimElements,
    extractBuildingProfile,
    runEra3And4SelfTest,
  };

  if (typeof window !== "undefined") window.FlintBimCivilPhysicsV40 = API;
  if (typeof globalThis !== "undefined") globalThis.FlintBimCivilPhysicsV40 = API;
  if (root && typeof root === "object") root.FlintBimCivilPhysicsV40 = API;
  if (typeof module !== "undefined" && module.exports) module.exports = API;
})(typeof globalThis !== "undefined" ? globalThis : (typeof window !== "undefined" ? window : this));
