/*
 * Flint BIM Studio v6.0 — Parametric Revit-Style BIM Authoring Engine
 * (examples/flint_bim/bim_author_revit.js)
 *
 * Zero-dependency browser & Node module providing:
 *   1. Parametric Family & Type Library (`FAMILY_CATALOG` + `FamilyTypeManager`)
 *      - 14 Revit-style parametric Family Types across Wall, Door, Window, Column, Beam, Slab, MEP
 *      - Simultaneous Type-driven propagation across all bound instances & host wall voids
 *   2. Datum Grids & Levels Manager (`DatumManager`)
 *      - Named X-Grids (A–D), Z-Grids (1–3), and Levels (L0..L4, Roof, + dynamic addLevel())
 *      - Magnetic snapPoint() to Wall endpoints, Grid intersections, Wall midpoints & Grid lines
 *      - Revit-style 3D Datum Grid & Level SVG overlay projector (`render3DDatumSvg`)
 *   3. Hosted Door/Window CSG Opening Calculator (`placeHostedOpeningOnWall`)
 *      - Exact normalized (u0, v0, u1, v1) void computation for Pure-Mojo `flint_bim_build_wall_void`
 *      - Hosted Door leaf & Window glazing frame 3D element synthesis
 *   4. Interactive Bidirectional 2D Architectural Plan Editor (`PlanEditor2D`)
 *      - Crisp dark-CAD HTML5 <canvas> Floor Plan with Grid bubbles, dimension strings,
 *        cut-poche walls, 90° Door swing arcs, Window double-glass lines, Columns, Beams, Ducts & Swept Pipes
 *      - Live select/drag, wall sketching, door/window hosting, column/beam/slab/MEP placement
 *   5. Standards-Compliant ISO 10303-21 STEP `.ifc` (IFC4) Round-Trip Exporter (`exportIfcStep`)
 *      - Spatial hierarchy (Project/Site/Building/Storeys), CRS (IFCMAPCONVERSION + IFCPROJECTEDCRS),
 *        IFCEXTRUDEDAREASOLID, IFCSWEPTDISKSOLID, IFCOPENINGELEMENT + IFCRELVOIDSELEMENT + IFCRELFILLSELEMENT,
 *        and IFCPROPERTYSET (FireRating, LoadBearing, Flint_EmbodiedCarbonKg, Flint_CostUSD, Flint_FamilyType).
 */
(function (root) {
  "use strict";

  // =========================================================================
  // 0. Constants, Math & Shared Element Helpers
  // =========================================================================

  const IFC4_ENTITY_BY_CLS = [
    "IFCWALLSTANDARDCASE",    // 0: Wall
    "IFCSLAB",                // 1: Slab
    "IFCCOLUMN",              // 2: Column
    "IFCBEAM",                // 3: Beam
    "IFCCURTAINWALL",         // 4: Curtain Wall
    "IFCDOOR",                // 5: Door
    "IFCWINDOW",              // 6: Window
    "IFCSTAIR",               // 7: Stair
    "IFCDUCTSEGMENT",         // 8: HVAC Duct
    "IFCPIPESEGMENT",         // 9: Pipe
    "IFCCABLECARRIERSEGMENT", // 10: Cable Tray
    "IFCFOOTING",             // 11: Footing
    "IFCROOF",                // 12: Roof
    "IFCUNITARYEQUIPMENT",    // 13: Equipment
  ];

  const IFC_DISPLAY_CLASSES = [
    "IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcCurtainWall",
    "IfcDoor", "IfcWindow", "IfcStair", "IfcDuctSegment", "IfcPipeSegment",
    "IfcCableCarrierSegment", "IfcFooting", "IfcRoof", "IfcUnitaryEquipment",
  ];

  const CLS_UNIT_COST = [420, 360, 1450, 1650, 980, 1100, 920, 880, 620, 740, 520, 310, 480, 1250];
  const CLS_CARBON_M3 = [310, 340, 1420, 1520, 620, 290, 580, 360, 780, 840, 690, 320, 280, 640];

  const FAMILY_CATEGORIES = ["Wall", "Door", "Window", "Column", "Beam", "Slab", "MEP"];

  // Ensure FlintBimIO recognizes IFC4 IFCUNITARYEQUIPMENT for seamless round-trip
  function ensureIfcParserCompatibility() {
    const io = root && root.FlintBimIO;
    if (io && io.CLASS_DEFAULTS && !io.CLASS_DEFAULTS.IFCUNITARYEQUIPMENT) {
      io.CLASS_DEFAULTS.IFCUNITARYEQUIPMENT = {
        disc: 2, cls: 13, shape: 0, rgb: [0.40, 0.56, 0.68],
        alpha: 1.0, rough: 0.40, metal: 0.60, fire: 60, load: 0,
      };
    }
  }
  ensureIfcParserCompatibility();

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function makeGlobalId(seed) {
    if (root && root.FlintBimIO && typeof root.FlintBimIO.makeGlobalId === "function") {
      return root.FlintBimIO.makeGlobalId(seed);
    }
    const chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let v = ((seed | 0) * 2654435761) >>> 0;
    let out = "2Flt";
    for (let i = 0; i < 18; i++) {
      v = ((v * 1664525) + 1013904223) >>> 0;
      out += chars[(v >>> 26) & 63];
    }
    return out;
  }

  function cloneFamily(f) {
    return {
      ...f,
      rgb: Array.isArray(f.rgb) ? [f.rgb[0], f.rgb[1], f.rgb[2]] : [0.75, 0.75, 0.75],
    };
  }

  function getElemBounds(e) {
    const x0 = e.min ? e.min[0] : (Number.isFinite(e.x0) ? e.x0 : 0);
    const y0 = e.min ? e.min[1] : (Number.isFinite(e.y0) ? e.y0 : 0);
    const z0 = e.min ? e.min[2] : (Number.isFinite(e.z0) ? e.z0 : 0);
    const x1 = e.max ? e.max[0] : (Number.isFinite(e.x1) ? e.x1 : x0 + 0.5);
    const y1 = e.max ? e.max[1] : (Number.isFinite(e.y1) ? e.y1 : y0 + 0.5);
    const z1 = e.max ? e.max[2] : (Number.isFinite(e.z1) ? e.z1 : z0 + 0.5);
    return {
      min: [Math.min(x0, x1), Math.min(y0, y1), Math.min(z0, z1)],
      max: [Math.max(x0, x1), Math.max(y0, y1), Math.max(z0, z1)],
    };
  }

  function setElemBounds(e, mn, mx) {
    const x0 = Math.min(mn[0], mx[0]), x1 = Math.max(mn[0], mx[0]);
    const y0 = Math.min(mn[1], mx[1]), y1 = Math.max(mn[1], mx[1]);
    const z0 = Math.min(mn[2], mx[2]), z1 = Math.max(mn[2], mx[2]);
    e.min = [x0, y0, z0];
    e.max = [x1, y1, z1];
    e.x0 = x0; e.y0 = y0; e.z0 = z0;
    e.x1 = x1; e.y1 = y1; e.z1 = z1;
  }

  function computeQto(cls, min, max, sweptSpine) {
    const dx = Math.max(0.01, Math.abs(max[0] - min[0]));
    const dy = Math.max(0.01, Math.abs(max[1] - min[1]));
    const dz = Math.max(0.01, Math.abs(max[2] - min[2]));
    let vol = dx * dy * dz;
    let area = 2 * (dx * dy + dy * dz + dx * dz);
    let len = Math.max(dx, dy, dz);
    if (sweptSpine && sweptSpine.length > 0 && sweptSpine.radius > 0) {
      const rOut = sweptSpine.radius;
      const rIn = sweptSpine.innerRadius || 0;
      vol = Math.PI * Math.max(1e-6, rOut * rOut - rIn * rIn) * sweptSpine.length;
      area = 2 * Math.PI * rOut * sweptSpine.length;
      len = sweptSpine.length;
    }
    const cIdx = clamp(cls | 0, 0, CLS_UNIT_COST.length - 1);
    const cost = Math.max(15.0, vol * CLS_UNIT_COST[cIdx]);
    const carbonKg = Math.max(1.0, vol * CLS_CARBON_M3[cIdx]);
    return { vol, area, len, cost, carbonKg };
  }

  function recomputeElementQto(e) {
    const { min, max } = getElemBounds(e);
    const q = computeQto(e.cls || 0, min, max, e.sweptSpine);
    e.vol = q.vol;
    e.area = q.area;
    e.len = q.len;
    e.cost = q.cost;
    e.carbonKg = q.carbonKg;
    return q;
  }

  function buildSweptSpine(points, radius = 0.12, innerRadius = null) {
    const pts = [];
    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      if (Array.isArray(p) && p.length >= 3) {
        pts.push([Number(p[0]) || 0, Number(p[1]) || 0, Number(p[2]) || 0]);
      } else if (p && typeof p === "object") {
        pts.push([Number(p.x) || 0, Number(p.y) || 0, Number(p.z) || 0]);
      }
    }
    if (pts.length < 2) {
      pts.push([0, 0, 0], [1, 0, 0]);
    }
    const r = Math.max(0.01, Number(radius) || 0.12);
    const rIn = innerRadius !== null && Number.isFinite(innerRadius)
      ? Math.max(0, Math.min(r * 0.95, innerRadius))
      : Number((r * 0.85).toFixed(4));
    const flatPoints = new Float32Array(pts.length * 3);
    let length = 0;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < pts.length; i++) {
      const [x, y, z] = pts[i];
      flatPoints[i * 3 + 0] = x;
      flatPoints[i * 3 + 1] = y;
      flatPoints[i * 3 + 2] = z;
      if (i > 0) {
        length += Math.hypot(x - pts[i - 1][0], y - pts[i - 1][1], z - pts[i - 1][2]);
      }
      if (x - r < minX) minX = x - r;
      if (x + r > maxX) maxX = x + r;
      if (y - r < minY) minY = y - r;
      if (y + r > maxY) maxY = y + r;
      if (z - r < minZ) minZ = z - r;
      if (z + r > maxZ) maxZ = z + r;
    }
    return {
      spine: {
        points: pts,
        flatPoints,
        radius: r,
        innerRadius: rIn,
        pointCount: pts.length,
        length,
      },
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
    };
  }

  function escapeSvg(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function escapeStepString(str) {
    return String(str || "").replace(/'/g, "''").replace(/[\r\n]+/g, " ");
  }

  // =========================================================================
  // 1. Parametric Family & Type Library (`FAMILY_CATALOG` + `FamilyTypeManager`)
  // =========================================================================

  const FAMILY_CATALOG = {
    wall_conc_250: {
      id: "wall_conc_250",
      typeId: "wall_conc_250",
      name: "Concrete Shear Wall 250",
      category: "Wall",
      ifcClass: "IfcWall",
      thickness: 0.25,
      height: 3.8,
      fire: 120,
      load: 1,
      disc: 0,
      cls: 0,
      shape: 0,
      phase: 8,
      rgb: [0.76, 0.74, 0.70],
      alpha: 1.0,
      rough: 0.82,
      metal: 0.0,
    },
    wall_part_150: {
      id: "wall_part_150",
      typeId: "wall_part_150",
      name: "Gypsum Interior Partition 150",
      category: "Wall",
      ifcClass: "IfcWall",
      thickness: 0.15,
      height: 3.8,
      fire: 60,
      load: 0,
      disc: 0,
      cls: 0,
      shape: 0,
      phase: 12,
      rgb: [0.88, 0.87, 0.84],
      alpha: 1.0,
      rough: 0.86,
      metal: 0.0,
    },
    wall_curtain: {
      id: "wall_curtain",
      typeId: "wall_curtain",
      name: "Double Low-E Curtain Wall",
      category: "Wall",
      ifcClass: "IfcCurtainWall",
      thickness: 0.14,
      height: 3.8,
      fire: 60,
      load: 0,
      disc: 0,
      cls: 4,
      shape: 0,
      phase: 14,
      rgb: [0.48, 0.76, 0.94],
      alpha: 0.42,
      rough: 0.08,
      metal: 0.18,
    },
    door_single_900: {
      id: "door_single_900",
      typeId: "door_single_900",
      name: "Hosted Single Flush Door 950",
      category: "Door",
      ifcClass: "IfcDoor",
      width: 0.95,
      height: 2.15,
      sill: 0.0,
      fire: 60,
      load: 0,
      disc: 0,
      cls: 5,
      shape: 0,
      kind: "door",
      phase: 16,
      rgb: [0.58, 0.38, 0.22],
      alpha: 1.0,
      rough: 0.46,
      metal: 0.10,
    },
    door_double_1800: {
      id: "door_double_1800",
      typeId: "door_double_1800",
      name: "Hosted Double Glass Entry 1850",
      category: "Door",
      ifcClass: "IfcDoor",
      width: 1.85,
      height: 2.25,
      sill: 0.0,
      fire: 60,
      load: 0,
      disc: 0,
      cls: 5,
      shape: 0,
      kind: "door",
      phase: 16,
      rgb: [0.36, 0.58, 0.76],
      alpha: 0.65,
      rough: 0.16,
      metal: 0.28,
    },
    win_std_1800: {
      id: "win_std_1800",
      typeId: "win_std_1800",
      name: "Hosted Architectural Window 1800",
      category: "Window",
      ifcClass: "IfcWindow",
      width: 1.80,
      height: 1.50,
      sill: 0.95,
      fire: 0,
      load: 0,
      disc: 0,
      cls: 6,
      shape: 0,
      kind: "window",
      phase: 15,
      rgb: [0.46, 0.80, 0.96],
      alpha: 0.40,
      rough: 0.06,
      metal: 0.14,
    },
    win_ribbon_3200: {
      id: "win_ribbon_3200",
      typeId: "win_ribbon_3200",
      name: "Hosted Wide Ribbon Window 3200",
      category: "Window",
      ifcClass: "IfcWindow",
      width: 3.20,
      height: 1.45,
      sill: 1.00,
      fire: 0,
      load: 0,
      disc: 0,
      cls: 6,
      shape: 0,
      kind: "window",
      phase: 15,
      rgb: [0.42, 0.78, 0.98],
      alpha: 0.38,
      rough: 0.06,
      metal: 0.16,
    },
    col_w14x90: {
      id: "col_w14x90",
      typeId: "col_w14x90",
      name: "Steel Column W14×90",
      category: "Column",
      ifcClass: "IfcColumn",
      width: 0.40,
      depth: 0.40,
      height: 3.8,
      fire: 120,
      load: 1,
      disc: 1,
      cls: 2,
      shape: 0,
      phase: 5,
      rgb: [0.30, 0.44, 0.66],
      alpha: 1.0,
      rough: 0.32,
      metal: 0.85,
    },
    col_rc_500: {
      id: "col_rc_500",
      typeId: "col_rc_500",
      name: "Concrete Column 500×500",
      category: "Column",
      ifcClass: "IfcColumn",
      width: 0.50,
      depth: 0.50,
      height: 3.8,
      fire: 120,
      load: 1,
      disc: 1,
      cls: 2,
      shape: 0,
      phase: 5,
      rgb: [0.68, 0.68, 0.70],
      alpha: 1.0,
      rough: 0.80,
      metal: 0.05,
    },
    col_clt_450: {
      id: "col_clt_450",
      typeId: "col_clt_450",
      name: "Mass Timber Glulam 450",
      category: "Column",
      ifcClass: "IfcColumn",
      width: 0.45,
      depth: 0.45,
      height: 3.8,
      fire: 90,
      load: 1,
      disc: 1,
      cls: 2,
      shape: 0,
      phase: 5,
      rgb: [0.76, 0.56, 0.32],
      alpha: 1.0,
      rough: 0.62,
      metal: 0.02,
    },
    beam_w18x50: {
      id: "beam_w18x50",
      typeId: "beam_w18x50",
      name: "Steel Wide-Flange W18×50",
      category: "Beam",
      ifcClass: "IfcBeam",
      width: 0.32,
      depth: 0.48,
      fire: 120,
      load: 1,
      disc: 1,
      cls: 3,
      shape: 4,
      phase: 6,
      rgb: [0.32, 0.46, 0.68],
      alpha: 1.0,
      rough: 0.30,
      metal: 0.85,
    },
    slab_rc_250: {
      id: "slab_rc_250",
      typeId: "slab_rc_250",
      name: "Reinforced Concrete Deck 250mm",
      category: "Slab",
      ifcClass: "IfcSlab",
      thickness: 0.25,
      fire: 120,
      load: 1,
      disc: 1,
      cls: 1,
      shape: 0,
      phase: 4,
      rgb: [0.66, 0.68, 0.71],
      alpha: 1.0,
      rough: 0.82,
      metal: 0.0,
    },
    duct_hvac_600: {
      id: "duct_hvac_600",
      typeId: "duct_hvac_600",
      name: "HVAC Supply Duct 600×400",
      category: "MEP",
      ifcClass: "IfcDuctSegment",
      width: 0.60,
      height: 0.40,
      elevationOffset: 2.95,
      fire: 60,
      load: 0,
      disc: 2,
      cls: 8,
      shape: 0,
      phase: 17,
      rgb: [0.16, 0.68, 0.96],
      alpha: 1.0,
      rough: 0.34,
      metal: 0.72,
    },
    pipe_cw_200: {
      id: "pipe_cw_200",
      typeId: "pipe_cw_200",
      name: "Chilled Water Bent Pipe Ø200mm",
      category: "MEP",
      ifcClass: "IfcPipeSegment",
      radius: 0.12,
      innerRadius: 0.102,
      elevationOffset: 2.75,
      fire: 60,
      load: 0,
      disc: 3,
      cls: 9,
      shape: 2,
      swept: true,
      phase: 18,
      rgb: [0.18, 0.58, 0.92],
      alpha: 1.0,
      rough: 0.28,
      metal: 0.75,
    },
  };

  const FAMILY_LIST = Object.values(FAMILY_CATALOG);

  class FamilyTypeManager {
    constructor(initialCatalog = FAMILY_CATALOG) {
      this.types = new Map();
      this.instances = new Map(); // elemIdx -> { elemIdx, typeId, hostIdx, openingIdx }
      this._initCatalog(initialCatalog);
    }

    _initCatalog(catalog) {
      this.types.clear();
      const entries = Array.isArray(catalog) ? catalog : Object.values(catalog || {});
      for (const f of entries) {
        if (!f || !f.id) continue;
        this.types.set(f.id, cloneFamily(f));
      }
    }

    resetTypes() {
      this._initCatalog(FAMILY_CATALOG);
    }

    getType(typeId) {
      return this.types.get(typeId) || null;
    }

    listTypes(category = null) {
      const all = Array.from(this.types.values());
      if (!category) return all;
      const catLow = String(category).toLowerCase();
      return all.filter((t) => String(t.category || "").toLowerCase() === catLow);
    }

    listCategories() {
      return FAMILY_CATEGORIES.slice();
    }

    registerType(typeDef) {
      if (!typeDef || !typeDef.id) throw new Error("FamilyTypeManager.registerType: missing id");
      const copy = cloneFamily({ typeId: typeDef.id, ...typeDef });
      this.types.set(copy.id, copy);
      return copy;
    }

    duplicateType(baseTypeId, newTypeId, newName = "", overrides = {}) {
      const base = this.types.get(baseTypeId);
      if (!base) throw new Error(`Unknown base family type: ${baseTypeId}`);
      const dup = cloneFamily({
        ...base,
        ...overrides,
        id: newTypeId,
        typeId: newTypeId,
        name: newName || `${base.name} (Copy)`,
      });
      this.types.set(dup.id, dup);
      return dup;
    }

    bindInstance(elemIdx, typeId, hostIdx = -1, openingIdx = -1) {
      const idx = elemIdx | 0;
      const rec = {
        elemIdx: idx,
        typeId: String(typeId),
        hostIdx: Number.isFinite(hostIdx) ? (hostIdx | 0) : -1,
        openingIdx: Number.isFinite(openingIdx) ? (openingIdx | 0) : -1,
      };
      this.instances.set(idx, rec);
      return rec;
    }

    unbindInstance(elemIdx) {
      return this.instances.delete(elemIdx | 0);
    }

    getInstanceBinding(elemIdx) {
      return this.instances.get(elemIdx | 0) || null;
    }

    getInstancesOfType(typeId) {
      const out = [];
      for (const rec of this.instances.values()) {
        if (rec.typeId === typeId) out.push(rec);
      }
      return out;
    }

    inferTypeForElement(elem) {
      if (!elem) return null;
      if (elem.typeId && this.types.has(elem.typeId)) return elem.typeId;
      const cls = elem.cls | 0;
      if (cls === 0) {
        const { min, max } = getElemBounds(elem);
        const thick = Math.min(max[0] - min[0], max[2] - min[2]);
        return (elem.load || thick >= 0.21) ? "wall_conc_250" : "wall_part_150";
      }
      if (cls === 4) return "wall_curtain";
      if (cls === 5) {
        const { min, max } = getElemBounds(elem);
        const w = Math.max(max[0] - min[0], max[2] - min[2]);
        return w >= 1.45 ? "door_double_1800" : "door_single_900";
      }
      if (cls === 6) {
        const { min, max } = getElemBounds(elem);
        const w = Math.max(max[0] - min[0], max[2] - min[2]);
        return w >= 2.50 ? "win_ribbon_3200" : "win_std_1800";
      }
      if (cls === 2) {
        if ((elem.metal || 0) >= 0.5) return "col_w14x90";
        if (elem.rgb && elem.rgb[0] > 0.70 && elem.rgb[2] < 0.45) return "col_clt_450";
        return "col_rc_500";
      }
      if (cls === 3) return "beam_w18x50";
      if (cls === 1) return "slab_rc_250";
      if (cls === 8) return "duct_hvac_600";
      if (cls === 9) return "pipe_cw_200";
      return null;
    }

    bindAllFromElements(elements) {
      if (!Array.isArray(elements)) return 0;
      let bound = 0;
      for (let i = 0; i < elements.length; i++) {
        const e = elements[i];
        if (!e) continue;
        const idx = Number.isFinite(e.idx) ? (e.idx | 0) : i;
        const tid = e.typeId || this.inferTypeForElement(e);
        if (tid && this.types.has(tid)) {
          e.typeId = tid;
          this.bindInstance(
            idx,
            tid,
            Number.isFinite(e.hostIdx) ? e.hostIdx : -1,
            Number.isFinite(e.openingIdx) ? e.openingIdx : -1,
          );
          bound++;
        }
      }
      return bound;
    }

    /**
     * Updates a Family Type's parameters and propagates dimension, fire, load,
     * material, and hosted-opening changes simultaneously across ALL instances.
     */
    updateTypeParams(typeId, patch, callbacks = {}) {
      const type = this.types.get(typeId);
      if (!type || !patch || typeof patch !== "object") {
        return { ok: false, typeId, affectedIndices: [], hostWallIndices: [], count: 0 };
      }

      // Apply validated patch onto live type definition
      if (typeof patch.name === "string" && patch.name.trim()) type.name = patch.name.trim();
      if (Number.isFinite(patch.thickness)) type.thickness = clamp(Number(patch.thickness), 0.05, 1.5);
      if (Number.isFinite(patch.width)) type.width = clamp(Number(patch.width), 0.10, 12.0);
      if (Number.isFinite(patch.depth)) type.depth = clamp(Number(patch.depth), 0.10, 4.0);
      if (Number.isFinite(patch.height)) type.height = clamp(Number(patch.height), 0.15, 16.0);
      if (Number.isFinite(patch.sill)) type.sill = clamp(Number(patch.sill), 0.0, 4.0);
      if (Number.isFinite(patch.radius)) {
        type.radius = clamp(Number(patch.radius), 0.02, 1.0);
        type.innerRadius = Number((type.radius * 0.85).toFixed(4));
      }
      if (Number.isFinite(patch.fire)) type.fire = clamp(Math.round(Number(patch.fire)), 0, 240);
      if (patch.load !== undefined) type.load = patch.load ? 1 : 0;
      if (Number.isFinite(patch.alpha)) type.alpha = clamp(Number(patch.alpha), 0.08, 1.0);
      if (Number.isFinite(patch.rough)) type.rough = clamp(Number(patch.rough), 0.02, 1.0);
      if (Number.isFinite(patch.metal)) type.metal = clamp(Number(patch.metal), 0.0, 1.0);
      if (Array.isArray(patch.rgb) && patch.rgb.length >= 3) {
        type.rgb = [
          clamp(Number(patch.rgb[0]) || 0, 0, 1),
          clamp(Number(patch.rgb[1]) || 0, 0, 1),
          clamp(Number(patch.rgb[2]) || 0, 0, 1),
        ];
      }

      const elements = typeof callbacks.getElements === "function"
        ? callbacks.getElements()
        : (Array.isArray(callbacks.elements) ? callbacks.elements : null);

      // Collect all bound instances + any elements matching elem.typeId === typeId
      const targetMap = new Map();
      for (const rec of this.instances.values()) {
        if (rec.typeId === typeId) targetMap.set(rec.elemIdx, rec);
      }
      if (Array.isArray(elements)) {
        for (let i = 0; i < elements.length; i++) {
          const e = elements[i];
          if (e && e.typeId === typeId && !targetMap.has(i)) {
            const rec = this.bindInstance(
              i,
              typeId,
              Number.isFinite(e.hostIdx) ? e.hostIdx : -1,
              Number.isFinite(e.openingIdx) ? e.openingIdx : -1,
            );
            targetMap.set(i, rec);
          }
        }
      }

      const affectedIndices = [];
      const hostWallSet = new Set();

      for (const [elemIdx, rec] of targetMap.entries()) {
        const elem = Array.isArray(elements) ? elements[elemIdx] : null;
        if (!elem) {
          affectedIndices.push(elemIdx);
          continue;
        }

        // 1. Propagate scalar & material parameters
        if (patch.fire !== undefined) elem.fire = type.fire;
        if (patch.load !== undefined) elem.load = type.load;
        if (patch.rgb !== undefined) elem.rgb = [type.rgb[0], type.rgb[1], type.rgb[2]];
        if (patch.alpha !== undefined) elem.alpha = type.alpha;
        if (patch.rough !== undefined) elem.rough = type.rough;
        if (patch.metal !== undefined) elem.metal = type.metal;
        elem.typeId = typeId;

        // 2. Propagate parametric 3D geometry dimensions
        const { min, max } = getElemBounds(elem);
        const dx = max[0] - min[0];
        const dy = max[1] - min[1];
        const dz = max[2] - min[2];
        const cx = (min[0] + max[0]) * 0.5;
        const cy = (min[1] + max[1]) * 0.5;
        const cz = (min[2] + max[2]) * 0.5;
        const cls = elem.cls | 0;

        if (cls === 0 || cls === 4) {
          // Wall / Curtain Wall: adjust thickness symmetrically around centerline & height upward
          let x0 = min[0], x1 = max[0], y0 = min[1], y1 = max[1], z0 = min[2], z1 = max[2];
          if (patch.thickness !== undefined) {
            const ht = type.thickness * 0.5;
            if (dx >= dz) { z0 = cz - ht; z1 = cz + ht; }
            else { x0 = cx - ht; x1 = cx + ht; }
          }
          if (patch.height !== undefined) {
            y1 = y0 + type.height;
          }
          setElemBounds(elem, [x0, y0, z0], [x1, y1, z1]);
          // Keep existing CSG openings at their physical height/sill when wall height changes
          if (patch.height !== undefined && Array.isArray(elem.openings) && elem.openings.length > 0) {
            const newV = Math.max(0.2, y1 - y0);
            for (const op of elem.openings) {
              const sillM = Number.isFinite(op.sillM) ? op.sillM : op.v0 * Math.max(0.2, dy);
              const hM = Number.isFinite(op.heightM) ? op.heightM : (op.v1 - op.v0) * Math.max(0.2, dy);
              op.v0 = Number(clamp(sillM / newV, 0.0, 0.96).toFixed(4));
              op.v1 = Number(clamp((sillM + hM) / newV, op.v0 + 0.02, 0.99).toFixed(4));
            }
          }
        } else if (cls === 2) {
          // Column: width (X) × depth (Z) around center, height upward
          const hw = (patch.width !== undefined ? type.width : dx) * 0.5;
          const hd = (patch.depth !== undefined ? type.depth : dz) * 0.5;
          const h = patch.height !== undefined ? type.height : dy;
          setElemBounds(elem, [cx - hw, min[1], cz - hd], [cx + hw, min[1] + h, cz + hd]);
        } else if (cls === 3) {
          // Beam: minor horizontal axis = width, vertical = depth downward from top face
          let x0 = min[0], x1 = max[0], y0 = min[1], y1 = max[1], z0 = min[2], z1 = max[2];
          if (patch.width !== undefined) {
            const hw = type.width * 0.5;
            if (dx >= dz) { z0 = cz - hw; z1 = cz + hw; }
            else { x0 = cx - hw; x1 = cx + hw; }
          }
          if (patch.depth !== undefined) {
            y0 = y1 - type.depth;
          }
          setElemBounds(elem, [x0, y0, z0], [x1, y1, z1]);
        } else if (cls === 1) {
          // Slab: keep top datum fixed, extend thickness downward
          if (patch.thickness !== undefined) {
            setElemBounds(elem, [min[0], max[1] - type.thickness, min[2]], [max[0], max[1], max[2]]);
          }
        } else if (cls === 5 || cls === 6) {
          // Hosted or unhosted Door / Window
          const hostIdx = rec.hostIdx >= 0 ? rec.hostIdx : (Number.isFinite(elem.hostIdx) ? elem.hostIdx : -1);
          const openingIdx = rec.openingIdx >= 0 ? rec.openingIdx : (Number.isFinite(elem.openingIdx) ? elem.openingIdx : -1);
          const hostWall = (hostIdx >= 0 && Array.isArray(elements)) ? elements[hostIdx] : null;
          if (hostWall && Array.isArray(hostWall.openings) && openingIdx >= 0 && hostWall.openings[openingIdx]) {
            const wb = getElemBounds(hostWall);
            const wdx = wb.max[0] - wb.min[0];
            const wdy = wb.max[1] - wb.min[1];
            const wdz = wb.max[2] - wb.min[2];
            const useX = wdx >= wdz;
            const uMin = useX ? wb.min[0] : wb.min[2];
            const uSpan = Math.max(0.2, useX ? wdx : wdz);
            const vMin = wb.min[1];
            const vSpan = Math.max(0.2, wdy);
            const op = hostWall.openings[openingIdx];
            const uMid = uMin + ((op.u0 + op.u1) * 0.5) * uSpan;
            const margin = Math.min(0.18, uSpan * 0.1);
            const openW = Math.min(type.width || 1.0, Math.max(0.35, uSpan - 2 * margin));
            const sill = clamp(type.sill || 0, 0, Math.max(0, vSpan - 0.4));
            const openH = Math.min(type.height || 2.1, Math.max(0.35, vSpan - sill - 0.08));
            const uC = clamp(uMid, uMin + margin + openW * 0.5, uMin + uSpan - margin - openW * 0.5);
            const oU0 = uC - openW * 0.5;
            const oU1 = uC + openW * 0.5;
            const oY0 = vMin + sill;
            const oY1 = vMin + sill + openH;

            op.u0 = Number(clamp((oU0 - uMin) / uSpan, 0.01, 0.99).toFixed(4));
            op.u1 = Number(clamp((oU1 - uMin) / uSpan, 0.01, 0.99).toFixed(4));
            op.v0 = Number(clamp((oY0 - vMin) / vSpan, 0.0, 0.98).toFixed(4));
            op.v1 = Number(clamp((oY1 - vMin) / vSpan, 0.02, 0.99).toFixed(4));
            op.widthM = Number(openW.toFixed(3));
            op.heightM = Number(openH.toFixed(3));
            op.sillM = Number(sill.toFixed(3));

            const thick = useX ? wdz : wdx;
            const wCenter = useX ? (wb.min[2] + wb.max[2]) * 0.5 : (wb.min[0] + wb.max[0]) * 0.5;
            const voidHalfT = Math.max(thick * 0.65, 0.18);
            const leafHalfT = Math.min(Math.max(thick * (cls === 5 ? 0.22 : 0.18), 0.03), thick * 0.44);
            if (useX) {
              op.min = [oU0, oY0, wCenter - voidHalfT];
              op.max = [oU1, oY1, wCenter + voidHalfT];
              setElemBounds(elem, [oU0 + 0.015, oY0 + 0.01, wCenter - leafHalfT], [oU1 - 0.015, oY1 - 0.015, wCenter + leafHalfT]);
            } else {
              op.min = [wCenter - voidHalfT, oY0, oU0];
              op.max = [wCenter + voidHalfT, oY1, oU1];
              setElemBounds(elem, [wCenter - leafHalfT, oY0 + 0.01, oU0 + 0.015], [wCenter + leafHalfT, oY1 - 0.015, oU1 - 0.015]);
            }
            hostWallSet.add(hostIdx);
          } else {
            // Unhosted Door / Window
            let x0 = min[0], x1 = max[0], y0 = min[1], y1 = max[1], z0 = min[2], z1 = max[2];
            if (patch.width !== undefined) {
              const hw = type.width * 0.5;
              if (dx >= dz) { x0 = cx - hw; x1 = cx + hw; }
              else { z0 = cz - hw; z1 = cz + hw; }
            }
            if (patch.height !== undefined) y1 = y0 + type.height;
            setElemBounds(elem, [x0, y0, z0], [x1, y1, z1]);
          }
        } else if (cls === 8) {
          // HVAC Duct
          let x0 = min[0], x1 = max[0], y0 = min[1], y1 = max[1], z0 = min[2], z1 = max[2];
          if (patch.width !== undefined) {
            const hw = type.width * 0.5;
            if (dx >= dz) { z0 = cz - hw; z1 = cz + hw; }
            else { x0 = cx - hw; x1 = cx + hw; }
          }
          if (patch.height !== undefined) {
            const hh = type.height * 0.5;
            y0 = cy - hh; y1 = cy + hh;
          }
          setElemBounds(elem, [x0, y0, z0], [x1, y1, z1]);
        } else if (cls === 9) {
          // Pipe (Swept or Straight)
          if (patch.radius !== undefined) {
            if (elem.sweptSpine && Array.isArray(elem.sweptSpine.points) && elem.sweptSpine.points.length >= 2) {
              const rebuilt = buildSweptSpine(elem.sweptSpine.points, type.radius, type.innerRadius);
              elem.sweptSpine = rebuilt.spine;
              setElemBounds(elem, rebuilt.min, rebuilt.max);
            } else {
              const r = type.radius;
              if (dx >= dz) {
                setElemBounds(elem, [min[0], cy - r, cz - r], [max[0], cy + r, cz + r]);
              } else {
                setElemBounds(elem, [cx - r, cy - r, min[2]], [cx + r, cy + r, max[2]]);
              }
            }
          }
        }

        recomputeElementQto(elem);
        affectedIndices.push(elemIdx);
        if (typeof callbacks.onElementUpdated === "function") {
          callbacks.onElementUpdated(elemIdx, elem, type, patch);
        }
        if (typeof callbacks.onUpdateElement === "function") {
          callbacks.onUpdateElement(elemIdx, elem, type, patch);
        }
      }

      const hostWallIndices = Array.from(hostWallSet);
      for (const hIdx of hostWallIndices) {
        const hw = Array.isArray(elements) ? elements[hIdx] : null;
        if (typeof callbacks.onHostWallUpdated === "function") {
          callbacks.onHostWallUpdated(hIdx, hw, type, patch);
        } else if (typeof callbacks.onElementUpdated === "function" && hw) {
          callbacks.onElementUpdated(hIdx, hw, type, patch);
        }
      }

      const summary = {
        ok: true,
        typeId,
        type: cloneFamily(type),
        patch: { ...patch },
        affectedIndices,
        hostWallIndices,
        count: affectedIndices.length,
      };
      if (typeof callbacks.onBatchComplete === "function") callbacks.onBatchComplete(summary);
      if (typeof callbacks.onCommit === "function") callbacks.onCommit(summary);
      return summary;
    }
  }

  // =========================================================================
  // 2. Datum Grids & Levels Manager (`DatumManager`)
  // =========================================================================

  const DEFAULT_X_GRIDS = [
    { id: "A", label: "A", pos: -12.0 },
    { id: "B", label: "B", pos: -4.0 },
    { id: "C", label: "C", pos: 4.0 },
    { id: "D", label: "D", pos: 12.0 },
  ];

  const DEFAULT_Z_GRIDS = [
    { id: "1", label: "1", pos: -8.0 },
    { id: "2", label: "2", pos: 0.0 },
    { id: "3", label: "3", pos: 8.0 },
  ];

  const DEFAULT_LEVELS = [
    { id: "L0", index: 0, name: "Foundation (L0)", shortName: "L0", elevation: -0.6, height: 0.6 },
    { id: "L1", index: 1, name: "Level 1", shortName: "L1", elevation: 0.0, height: 3.8 },
    { id: "L2", index: 2, name: "Level 2", shortName: "L2", elevation: 3.8, height: 3.8 },
    { id: "L3", index: 3, name: "Level 3", shortName: "L3", elevation: 7.6, height: 3.8 },
    { id: "L4", index: 4, name: "Level 4", shortName: "L4", elevation: 11.4, height: 3.8 },
    { id: "Roof", index: 5, name: "Roof", shortName: "Roof", elevation: 15.2, height: 3.8 },
  ];

  class DatumManager {
    constructor(opts = {}) {
      this.xGrids = (opts.xGrids || DEFAULT_X_GRIDS).map((g) => ({ ...g }));
      this.zGrids = (opts.zGrids || DEFAULT_Z_GRIDS).map((g) => ({ ...g }));
      this.levels = (opts.levels || DEFAULT_LEVELS).map((l, idx) => ({ ...l, index: Number.isFinite(l.index) ? l.index : idx }));
      this.xGrids.sort((a, b) => a.pos - b.pos);
      this.zGrids.sort((a, b) => a.pos - b.pos);
      this.levels.sort((a, b) => a.elevation - b.elevation);
      this._reindexLevels();
    }

    _reindexLevels() {
      for (let i = 0; i < this.levels.length; i++) {
        this.levels[i].index = i;
      }
    }

    getGrids() {
      return {
        xGrids: this.xGrids.map((g) => ({ ...g })),
        zGrids: this.zGrids.map((g) => ({ ...g })),
      };
    }

    getLevels() {
      return this.levels.map((l) => ({ ...l }));
    }

    getLevel(storeyIdx) {
      const idx = clamp(storeyIdx | 0, 0, Math.max(0, this.levels.length - 1));
      return this.levels[idx] || DEFAULT_LEVELS[1];
    }

    getLevelElevation(storeyIdx) {
      return this.getLevel(storeyIdx).elevation;
    }

    getLevelHeight(storeyIdx) {
      const lv = this.getLevel(storeyIdx);
      const next = this.levels[lv.index + 1];
      if (next && next.elevation > lv.elevation + 0.1) {
        return Number((next.elevation - lv.elevation).toFixed(3));
      }
      return lv.height || 3.8;
    }

    getStoreyForElevation(y) {
      let bestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < this.levels.length; i++) {
        const d = Math.abs(y - this.levels[i].elevation);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      return bestIdx;
    }

    addGridX(label, pos) {
      const lbl = label || String.fromCharCode(65 + this.xGrids.length);
      const p = Number(pos);
      const g = { id: lbl, label: lbl, pos: Number.isFinite(p) ? p : (this.xGrids.length ? this.xGrids[this.xGrids.length - 1].pos + 8.0 : 0) };
      this.xGrids.push(g);
      this.xGrids.sort((a, b) => a.pos - b.pos);
      return { ...g };
    }

    addGridZ(label, pos) {
      const lbl = label || String(this.zGrids.length + 1);
      const p = Number(pos);
      const g = { id: lbl, label: lbl, pos: Number.isFinite(p) ? p : (this.zGrids.length ? this.zGrids[this.zGrids.length - 1].pos + 8.0 : 0) };
      this.zGrids.push(g);
      this.zGrids.sort((a, b) => a.pos - b.pos);
      return { ...g };
    }

    /**
     * Dynamically appends a new storey above the top level (e.g. L5 +19.0m, L6 +22.8m).
     */
    addLevel(name = null, storyHeight = 3.8) {
      const h = Math.max(1.5, Number(storyHeight) || 3.8);
      const top = this.levels[this.levels.length - 1];
      const nextElev = Number(((top ? top.elevation : 0) + h).toFixed(3));
      // Count existing numeric L-levels (L0..L4 -> next is L5)
      let maxL = 0;
      for (const lv of this.levels) {
        const m = /^L(\d+)$/i.exec(lv.id || lv.shortName || "");
        if (m) maxL = Math.max(maxL, parseInt(m[1], 10));
      }
      const nextNum = maxL + 1;
      const id = `L${nextNum}`;
      const level = {
        id,
        index: this.levels.length,
        name: name || `Level ${nextNum} (${id})`,
        shortName: id,
        elevation: nextElev,
        height: h,
      };
      this.levels.push(level);
      this._reindexLevels();
      return { ...level };
    }

    /**
     * Magnetic snap to:
     *   1) Existing Wall endpoints on active storey
     *   2) Datum Grid intersections (A-1 .. D-3)
     *   3) Existing Wall midpoints on active storey
     *   4) Single Datum Grid X or Z lines
     */
    snapPoint(x, z, storey = 1, elements = [], snapDist = 0.55) {
      const tol = Math.max(0.05, Number(snapDist) || 0.55);
      const px = Number(x) || 0;
      const pz = Number(z) || 0;

      // 1. Existing Wall Endpoints & Midpoints on active storey
      let bestEnd = null;
      let bestMid = null;
      if (Array.isArray(elements)) {
        for (let i = 0; i < elements.length; i++) {
          const e = elements[i];
          if (!e) continue;
          const cls = e.cls | 0;
          if (cls !== 0 && cls !== 4) continue;
          if (storey !== null && storey !== undefined && (e.storey | 0) !== (storey | 0)) continue;
          const { min, max } = getElemBounds(e);
          const dx = max[0] - min[0];
          const dz = max[2] - min[2];
          const cx = (min[0] + max[0]) * 0.5;
          const cz = (min[2] + max[2]) * 0.5;
          const p0 = dx >= dz ? [min[0], cz] : [cx, min[2]];
          const p1 = dx >= dz ? [max[0], cz] : [cx, max[2]];
          const mid = [cx, cz];
          const tag = `#${e.expressId || i}`;

          for (const ep of [p0, p1]) {
            const d = Math.hypot(px - ep[0], pz - ep[1]);
            if (d <= tol && (!bestEnd || d < bestEnd.dist)) {
              bestEnd = { x: ep[0], z: ep[1], snappedTo: `Wall End ${tag}`, kind: "wall_end", dist: d };
            }
          }
          const dm = Math.hypot(px - mid[0], pz - mid[1]);
          if (dm <= tol * 0.85 && (!bestMid || dm < bestMid.dist)) {
            bestMid = { x: mid[0], z: mid[1], snappedTo: `Wall Mid ${tag}`, kind: "wall_mid", dist: dm };
          }
        }
      }
      if (bestEnd) return bestEnd;

      // 2. Datum Grid Intersections (X-Grid × Z-Grid)
      let bestInter = null;
      for (const xg of this.xGrids) {
        const dx = Math.abs(px - xg.pos);
        if (dx > tol) continue;
        for (const zg of this.zGrids) {
          const d = Math.hypot(px - xg.pos, pz - zg.pos);
          if (d <= tol && (!bestInter || d < bestInter.dist)) {
            bestInter = {
              x: xg.pos,
              z: zg.pos,
              snappedTo: `Grid ${xg.label}-${zg.label}`,
              kind: "grid_intersection",
              dist: d,
            };
          }
        }
      }
      if (bestInter) return bestInter;

      // 3. Wall Midpoint
      if (bestMid) return bestMid;

      // 4. Individual Grid Lines (X and/or Z)
      let nearX = null;
      for (const xg of this.xGrids) {
        const d = Math.abs(px - xg.pos);
        if (d <= tol && (!nearX || d < nearX.dist)) nearX = { grid: xg, dist: d };
      }
      let nearZ = null;
      for (const zg of this.zGrids) {
        const d = Math.abs(pz - zg.pos);
        if (d <= tol && (!nearZ || d < nearZ.dist)) nearZ = { grid: zg, dist: d };
      }
      if (nearX && nearZ) {
        return {
          x: nearX.grid.pos,
          z: nearZ.grid.pos,
          snappedTo: `Grid ${nearX.grid.label}-${nearZ.grid.label}`,
          kind: "grid_intersection",
          dist: Math.hypot(nearX.dist, nearZ.dist),
        };
      }
      if (nearX) {
        return { x: nearX.grid.pos, z: pz, snappedTo: `Grid ${nearX.grid.label}`, kind: "grid_x", dist: nearX.dist };
      }
      if (nearZ) {
        return { x: px, z: nearZ.grid.pos, snappedTo: `Grid ${nearZ.grid.label}`, kind: "grid_z", dist: nearZ.dist };
      }

      return { x: px, z: pz, snappedTo: null, kind: "free", dist: Infinity };
    }

    /**
     * Projects Revit-style Datum Grid Lines, Circular Grid Bubbles (A–D, 1–3),
     * and Level Elevation Tags (+3.80m) onto `#hud-svg`.
     */
    render3DDatumSvg(project3D, w, h, activeStorey = 1, showGrids = true) {
      if (!showGrids || typeof project3D !== "function" || !(w > 0 && h > 0)) return "";
      if (!this.xGrids.length || !this.zGrids.length) return "";

      const yGrid = this.getLevelElevation(activeStorey);
      const xMin = this.xGrids[0].pos;
      const xMax = this.xGrids[this.xGrids.length - 1].pos;
      const zMin = this.zGrids[0].pos;
      const zMax = this.zGrids[this.zGrids.length - 1].pos;
      const ext = 2.6;

      let svg = `<g class="flint-datum-overlay" pointer-events="none">`;

      // Helper to project a 3D line segment with simple subdivision for behind-camera clipping
      const drawLine3D = (a, b, stroke, dash, width, opacity) => {
        const steps = 6;
        let pts = [];
        for (let i = 0; i <= steps; i++) {
          const t = i / steps;
          const p = project3D(
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
            w,
            h,
          );
          if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) {
            pts.push(`${p.x.toFixed(1)},${p.y.toFixed(1)}`);
          } else if (pts.length >= 2) {
            svg += `<polyline points="${pts.join(" ")}" fill="none" stroke="${stroke}" stroke-width="${width}" stroke-dasharray="${dash}" opacity="${opacity}"/>`;
            pts = [];
          } else {
            pts = [];
          }
        }
        if (pts.length >= 2) {
          svg += `<polyline points="${pts.join(" ")}" fill="none" stroke="${stroke}" stroke-width="${width}" stroke-dasharray="${dash}" opacity="${opacity}"/>`;
        }
      };

      const drawBubble = (pt, label, accent = "#38bdf8") => {
        if (!pt || pt.x < -30 || pt.x > w + 30 || pt.y < -30 || pt.y > h + 30) return;
        svg += `<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="10.5" fill="rgba(10,16,28,0.92)" stroke="${accent}" stroke-width="1.5"/>`;
        svg += `<text x="${pt.x.toFixed(1)}" y="${(pt.y + 3.5).toFixed(1)}" text-anchor="middle" fill="#e0f2fe" font-size="10" font-family="ui-monospace,monospace" font-weight="700">${escapeSvg(label)}</text>`;
      };

      // X-Grids (A..D) running along Z
      for (const xg of this.xGrids) {
        drawLine3D([xg.pos, yGrid, zMin - ext], [xg.pos, yGrid, zMax + ext], "#38bdf8", "7 4", 1.1, 0.55);
        const pFar = project3D(xg.pos, yGrid, zMin - ext - 0.65, w, h);
        const pNear = project3D(xg.pos, yGrid, zMax + ext + 0.65, w, h);
        drawBubble(pFar, xg.label, "#38bdf8");
        drawBubble(pNear, xg.label, "#38bdf8");
      }

      // Z-Grids (1..3) running along X
      for (const zg of this.zGrids) {
        drawLine3D([xMin - ext, yGrid, zg.pos], [xMax + ext, yGrid, zg.pos], "#38bdf8", "7 4", 1.1, 0.55);
        const pLeft = project3D(xMin - ext - 0.65, yGrid, zg.pos, w, h);
        const pRight = project3D(xMax + ext + 0.65, yGrid, zg.pos, w, h);
        drawBubble(pLeft, zg.label, "#38bdf8");
        drawBubble(pRight, zg.label, "#38bdf8");
      }

      // Vertical Level Elevation Stack + Revit Elevation Tags (+3.80m)
      const lx = xMax + ext + 1.4;
      const lz = zMin - ext;
      if (this.levels.length >= 2) {
        drawLine3D(
          [lx, this.levels[0].elevation, lz],
          [lx, this.levels[this.levels.length - 1].elevation, lz],
          "#94a3b8", "3 3", 1.0, 0.45,
        );
      }
      for (const lv of this.levels) {
        const isAct = lv.index === (activeStorey | 0);
        const col = isAct ? "#38bdf8" : "#94a3b8";
        drawLine3D([xMax + 0.4, lv.elevation, lz], [lx, lv.elevation, lz], col, isAct ? "5 2" : "3 4", isAct ? 1.4 : 0.9, isAct ? 0.85 : 0.42);
        const pt = project3D(lx, lv.elevation, lz, w, h);
        if (!pt || pt.x < -20 || pt.x > w + 20 || pt.y < -20 || pt.y > h + 20) continue;
        const sign = lv.elevation >= 0 ? "+" : "";
        const tagText = `${lv.shortName || lv.id} ${sign}${lv.elevation.toFixed(2)}m`;
        const boxW = Math.max(66, tagText.length * 6.2 + 12);
        // Revit datum target circle
        svg += `<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="4.5" fill="rgba(10,16,28,0.92)" stroke="${col}" stroke-width="1.3"/>`;
        svg += `<path d="M ${(pt.x - 4.5).toFixed(1)} ${pt.y.toFixed(1)} L ${(pt.x + 4.5).toFixed(1)} ${pt.y.toFixed(1)} M ${pt.x.toFixed(1)} ${(pt.y - 4.5).toFixed(1)} L ${pt.x.toFixed(1)} ${(pt.y + 4.5).toFixed(1)}" stroke="${col}" stroke-width="1"/>`;
        svg += `<rect x="${(pt.x + 8).toFixed(1)}" y="${(pt.y - 9).toFixed(1)}" width="${boxW.toFixed(1)}" height="18" rx="4" fill="${isAct ? "rgba(14,116,144,0.88)" : "rgba(13,18,28,0.84)"}" stroke="${col}" stroke-width="${isAct ? "1.3" : "0.9"}"/>`;
        svg += `<text x="${(pt.x + 14).toFixed(1)}" y="${(pt.y + 3.2).toFixed(1)}" fill="${isAct ? "#f0f9ff" : "#cbd5e1"}" font-size="9.5" font-family="ui-monospace,monospace" font-weight="${isAct ? "700" : "500"}">${escapeSvg(tagText)}</text>`;
      }

      svg += `</g>`;
      return svg;
    }
  }

  // =========================================================================
  // 3. Hosted Door/Window Opening Calculator (`placeHostedOpeningOnWall`)
  // =========================================================================

  /**
   * Computes exact normalized (u0, v0, u1, v1) CSG cutout coordinates on a host wall,
   * attaches the opening to `wall.openings`, and returns the exact 3D AABB + metadata
   * for the hosted Door leaf or Window glazing frame element to push into WASM.
   */
  function placeHostedOpeningOnWall(wall, clickPoint, familyTypeOrId, opts = {}) {
    if (!wall) throw new Error("placeHostedOpeningOnWall: host wall is required");
    const family = typeof familyTypeOrId === "string"
      ? (opts.familyManager?.getType?.(familyTypeOrId) || FAMILY_CATALOG[familyTypeOrId])
      : familyTypeOrId;
    if (!family) throw new Error(`placeHostedOpeningOnWall: unknown family type "${familyTypeOrId}"`);

    const { min, max } = getElemBounds(wall);
    const dx = Math.max(0.02, max[0] - min[0]);
    const dy = Math.max(0.20, max[1] - min[1]);
    const dz = Math.max(0.02, max[2] - min[2]);
    const useX = dx >= dz;
    const uMin = useX ? min[0] : min[2];
    const uMax = useX ? max[0] : max[2];
    const uSpan = Math.max(0.25, uMax - uMin);
    const vMin = min[1];
    const vSpan = dy;
    const thick = useX ? dz : dx;
    const wCenter = useX ? (min[2] + max[2]) * 0.5 : (min[0] + max[0]) * 0.5;

    let px, py, pz;
    if (Array.isArray(clickPoint)) {
      px = Number(clickPoint[0]) || 0;
      py = clickPoint.length >= 3 ? (Number(clickPoint[1]) || vMin) : vMin;
      pz = clickPoint.length >= 3 ? (Number(clickPoint[2]) || 0) : (Number(clickPoint[1]) || 0);
    } else if (clickPoint && typeof clickPoint === "object") {
      px = Number(clickPoint.x) || 0;
      py = Number.isFinite(clickPoint.y) ? Number(clickPoint.y) : vMin;
      pz = Number(clickPoint.z) || 0;
    } else {
      px = (min[0] + max[0]) * 0.5;
      py = vMin;
      pz = (min[2] + max[2]) * 0.5;
    }

    const kind = family.kind || (family.cls === 6 ? "window" : "door");
    const margin = Math.min(0.22, uSpan * 0.10);
    const maxAllowedW = Math.max(0.35, uSpan - 2 * margin);
    const openW = clamp(Number(family.width) || (kind === "window" ? 1.8 : 0.95), 0.35, maxAllowedW);
    const defaultSill = kind === "window" ? 0.95 : 0.0;
    const rawSill = Number.isFinite(family.sill) ? Number(family.sill) : defaultSill;
    const sill = clamp(rawSill, 0.0, Math.max(0.0, vSpan - 0.50));
    const openH = clamp(Number(family.height) || (kind === "window" ? 1.50 : 2.15), 0.35, Math.max(0.35, vSpan - sill - 0.10));

    const uClick = useX ? px : pz;
    let uCenter = clamp(uClick, uMin + margin + openW * 0.5, uMax - margin - openW * 0.5);

    // Avoid overlapping existing openings on this wall when space permits
    const existing = Array.isArray(wall.openings) ? wall.openings : [];
    const pad = 0.14;
    const hasOverlap = (uc) => {
      const a0 = uc - openW * 0.5 - pad;
      const a1 = uc + openW * 0.5 + pad;
      for (const op of existing) {
        const b0 = uMin + op.u0 * uSpan;
        const b1 = uMin + op.u1 * uSpan;
        if (a0 < b1 && a1 > b0) return true;
      }
      return false;
    };
    if (existing.length > 0 && hasOverlap(uCenter)) {
      const loBound = uMin + margin + openW * 0.5;
      const hiBound = uMax - margin - openW * 0.5;
      let bestU = uCenter;
      let bestDist = Infinity;
      const step = 0.20;
      for (let cand = loBound; cand <= hiBound + 1e-4; cand += step) {
        const c = clamp(cand, loBound, hiBound);
        if (!hasOverlap(c)) {
          const d = Math.abs(c - uClick);
          if (d < bestDist) { bestDist = d; bestU = c; }
        }
      }
      if (bestDist < Infinity) uCenter = bestU;
    }

    const oU0 = uCenter - openW * 0.5;
    const oU1 = uCenter + openW * 0.5;
    const oY0 = vMin + sill;
    const oY1 = vMin + sill + openH;

    const u0 = Number(clamp((oU0 - uMin) / uSpan, 0.005, 0.995).toFixed(4));
    const u1 = Number(clamp((oU1 - uMin) / uSpan, 0.005, 0.995).toFixed(4));
    const v0 = Number(clamp((oY0 - vMin) / vSpan, 0.0, 0.985).toFixed(4));
    const v1 = Number(clamp((oY1 - vMin) / vSpan, 0.015, 0.995).toFixed(4));

    const voidHalfT = Math.max(thick * 0.65, 0.18);
    const leafHalfT = Math.min(Math.max(thick * (kind === "door" ? 0.22 : 0.18), 0.03), thick * 0.44);

    const openingMin = useX
      ? [oU0, oY0, wCenter - voidHalfT]
      : [wCenter - voidHalfT, oY0, oU0];
    const openingMax = useX
      ? [oU1, oY1, wCenter + voidHalfT]
      : [wCenter + voidHalfT, oY1, oU1];

    const elemMin = useX
      ? [oU0 + 0.015, oY0 + 0.008, wCenter - leafHalfT]
      : [wCenter - leafHalfT, oY0 + 0.008, oU0 + 0.015];
    const elemMax = useX
      ? [oU1 - 0.015, oY1 - 0.015, wCenter + leafHalfT]
      : [wCenter + leafHalfT, oY1 - 0.015, oU1 - 0.015];

    const seed = (wall.expressId || 1000) * 31 + existing.length * 7 + (kind === "window" ? 500 : 100);
    const openingId = opts.openingId || (80000 + (seed % 19000));
    const openingIdx = existing.length;

    const opening = {
      u0,
      v0,
      u1,
      v1,
      openingId,
      globalId: makeGlobalId(openingId),
      name: `${family.name || (kind === "door" ? "Door" : "Window")}_Opening_${openingIdx + 1}`,
      kind,
      typeId: family.id || family.typeId,
      widthM: Number(openW.toFixed(3)),
      heightM: Number(openH.toFixed(3)),
      sillM: Number(sill.toFixed(3)),
      min: openingMin,
      max: openingMax,
    };

    if (opts.mutateWall !== false) {
      if (!Array.isArray(wall.openings)) wall.openings = [];
      wall.openings.push(opening);
    }

    const nextIdx = Number.isFinite(opts.nextIdx) ? (opts.nextIdx | 0) : -1;
    const expressId = Number.isFinite(opts.nextExpressId) ? (opts.nextExpressId | 0) : (openingId + 1);
    const cls = Number.isFinite(family.cls) ? (family.cls | 0) : (kind === "window" ? 6 : 5);
    const qto = computeQto(cls, elemMin, elemMax, null);

    const hostedElement = {
      idx: nextIdx,
      expressId,
      globalId: makeGlobalId(expressId),
      name: `${family.name || (kind === "door" ? "Hosted Door" : "Hosted Window")} #${expressId}`,
      ifcType: IFC_DISPLAY_CLASSES[cls] || (kind === "window" ? "IfcWindow" : "IfcDoor"),
      storey: wall.storey | 0,
      disc: Number.isFinite(family.disc) ? (family.disc | 0) : 0,
      cls,
      shape: family.shape | 0,
      phase: clamp((wall.phase || 10) + 2, 1, 24),
      fire: Number.isFinite(family.fire) ? (family.fire | 0) : (kind === "door" ? 60 : 0),
      load: 0,
      clashFlag: 0,
      x0: elemMin[0], y0: elemMin[1], z0: elemMin[2],
      x1: elemMax[0], y1: elemMax[1], z1: elemMax[2],
      min: elemMin,
      max: elemMax,
      vol: qto.vol,
      area: qto.area,
      len: qto.len,
      cost: qto.cost,
      carbonKg: qto.carbonKg,
      rgb: Array.isArray(family.rgb) ? [family.rgb[0], family.rgb[1], family.rgb[2]] : [0.58, 0.38, 0.22],
      alpha: Number.isFinite(family.alpha) ? family.alpha : (kind === "window" ? 0.40 : 1.0),
      rough: Number.isFinite(family.rough) ? family.rough : 0.35,
      metal: Number.isFinite(family.metal) ? family.metal : 0.12,
      openings: null,
      typeId: family.id || family.typeId,
      hostIdx: Number.isFinite(wall.idx) ? (wall.idx | 0) : -1,
      hostExpressId: wall.expressId | 0,
      openingIdx,
    };

    if (opts.familyManager && nextIdx >= 0) {
      opts.familyManager.bindInstance(nextIdx, hostedElement.typeId, hostedElement.hostIdx, openingIdx);
    }

    return {
      ok: true,
      opening,
      openingIdx,
      wall,
      hostedElement,
      element: hostedElement,
      useX,
    };
  }

  /**
   * Builds a normalized Flint BIM element from any Family Type and 2D/3D placement geometry.
   */
  function createElementFromFamily(typeOrId, geom, opts = {}) {
    const family = typeof typeOrId === "string"
      ? (opts.familyManager?.getType?.(typeOrId) || FAMILY_CATALOG[typeOrId])
      : typeOrId;
    if (!family) throw new Error(`createElementFromFamily: unknown family "${typeOrId}"`);

    const storey = Number.isFinite(opts.storey) ? (opts.storey | 0) : 1;
    const datum = opts.datumManager || null;
    const baseElev = Number.isFinite(opts.elevation)
      ? Number(opts.elevation)
      : (datum ? datum.getLevelElevation(storey) : (storey <= 0 ? -0.6 : (storey - 1) * 3.8));
    const levelH = datum ? datum.getLevelHeight(storey) : 3.8;
    const nextIdx = Number.isFinite(opts.nextIdx) ? (opts.nextIdx | 0) : 0;
    const expressId = Number.isFinite(opts.nextExpressId) ? (opts.nextExpressId | 0) : (5000 + nextIdx);

    let min, max, sweptSpine = null;

    if (family.swept && Array.isArray(geom?.points) && geom.points.length >= 2) {
      const pipeY = baseElev + (family.elevationOffset ?? 2.75);
      const pts3 = geom.points.map((p) => {
        if (Array.isArray(p)) return p.length >= 3 ? [p[0], p[1], p[2]] : [p[0], pipeY, p[1]];
        return [p.x, Number.isFinite(p.y) ? p.y : pipeY, p.z];
      });
      const built = buildSweptSpine(pts3, family.radius || 0.12, family.innerRadius);
      sweptSpine = built.spine;
      min = built.min;
      max = built.max;
    } else if (family.category === "Wall") {
      const p0 = geom.p0 || [0, 0], p1 = geom.p1 || [4, 0];
      const ax = Array.isArray(p0) ? p0[0] : p0.x;
      const az = Array.isArray(p0) ? p0[1] : p0.z;
      const bx = Array.isArray(p1) ? p1[0] : p1.x;
      const bz = Array.isArray(p1) ? p1[1] : p1.z;
      const t = (family.thickness || 0.25) * 0.5;
      const h = family.height || levelH;
      const dX = Math.abs(bx - ax);
      const dZ = Math.abs(bz - az);
      if (dX >= dZ) {
        const mz = (az + bz) * 0.5;
        min = [Math.min(ax, bx), baseElev, mz - t];
        max = [Math.max(ax, bx), baseElev + h, mz + t];
      } else {
        const mx = (ax + bx) * 0.5;
        min = [mx - t, baseElev, Math.min(az, bz)];
        max = [mx + t, baseElev + h, Math.max(az, bz)];
      }
    } else if (family.category === "Column") {
      const cx = Array.isArray(geom.p) ? geom.p[0] : (geom.x ?? 0);
      const cz = Array.isArray(geom.p) ? geom.p[1] : (geom.z ?? 0);
      const hw = (family.width || 0.45) * 0.5;
      const hd = (family.depth || 0.45) * 0.5;
      const h = family.height || levelH;
      min = [cx - hw, baseElev, cz - hd];
      max = [cx + hw, baseElev + h, cz + hd];
    } else if (family.category === "Beam") {
      const p0 = geom.p0 || [0, 0], p1 = geom.p1 || [4, 0];
      const ax = Array.isArray(p0) ? p0[0] : p0.x;
      const az = Array.isArray(p0) ? p0[1] : p0.z;
      const bx = Array.isArray(p1) ? p1[0] : p1.x;
      const bz = Array.isArray(p1) ? p1[1] : p1.z;
      const hw = (family.width || 0.32) * 0.5;
      const dep = family.depth || 0.48;
      const topY = baseElev + levelH - 0.25;
      if (Math.abs(bx - ax) >= Math.abs(bz - az)) {
        const mz = (az + bz) * 0.5;
        min = [Math.min(ax, bx), topY - dep, mz - hw];
        max = [Math.max(ax, bx), topY, mz + hw];
      } else {
        const mx = (ax + bx) * 0.5;
        min = [mx - hw, topY - dep, Math.min(az, bz)];
        max = [mx + hw, topY, Math.max(az, bz)];
      }
    } else if (family.category === "Slab") {
      const p0 = geom.p0 || [-4, -4], p1 = geom.p1 || [4, 4];
      const ax = Array.isArray(p0) ? p0[0] : p0.x;
      const az = Array.isArray(p0) ? p0[1] : p0.z;
      const bx = Array.isArray(p1) ? p1[0] : p1.x;
      const bz = Array.isArray(p1) ? p1[1] : p1.z;
      const th = family.thickness || 0.25;
      min = [Math.min(ax, bx), baseElev - th, Math.min(az, bz)];
      max = [Math.max(ax, bx), baseElev, Math.max(az, bz)];
    } else if (family.category === "MEP") {
      const p0 = geom.p0 || [0, 0], p1 = geom.p1 || [4, 0];
      const ax = Array.isArray(p0) ? p0[0] : p0.x;
      const az = Array.isArray(p0) ? p0[1] : p0.z;
      const bx = Array.isArray(p1) ? p1[0] : p1.x;
      const bz = Array.isArray(p1) ? p1[1] : p1.z;
      const cy = baseElev + (family.elevationOffset ?? 2.95);
      if (family.swept) {
        const built = buildSweptSpine([[ax, cy, az], [bx, cy, bz]], family.radius || 0.12, family.innerRadius);
        sweptSpine = built.spine;
        min = built.min;
        max = built.max;
      } else {
        const hw = (family.width || 0.60) * 0.5;
        const hh = (family.height || 0.40) * 0.5;
        if (Math.abs(bx - ax) >= Math.abs(bz - az)) {
          const mz = (az + bz) * 0.5;
          min = [Math.min(ax, bx), cy - hh, mz - hw];
          max = [Math.max(ax, bx), cy + hh, mz + hw];
        } else {
          const mx = (ax + bx) * 0.5;
          min = [mx - hw, cy - hh, Math.min(az, bz)];
          max = [mx + hw, cy + hh, Math.max(az, bz)];
        }
      }
    } else {
      min = geom.min || [0, baseElev, 0];
      max = geom.max || [1, baseElev + 2.1, 0.2];
    }

    const qto = computeQto(family.cls | 0, min, max, sweptSpine);
    const elem = {
      idx: nextIdx,
      expressId,
      globalId: makeGlobalId(expressId),
      name: `${family.name} #${expressId}`,
      ifcType: family.ifcClass || IFC_DISPLAY_CLASSES[family.cls | 0] || "IfcBuildingElement",
      storey,
      disc: family.disc | 0,
      cls: family.cls | 0,
      shape: sweptSpine ? 2 : (family.shape | 0),
      phase: clamp(family.phase || (storey * 3 + 4), 1, 24),
      fire: family.fire | 0,
      load: family.load ? 1 : 0,
      clashFlag: 0,
      x0: min[0], y0: min[1], z0: min[2],
      x1: max[0], y1: max[1], z1: max[2],
      min: [min[0], min[1], min[2]],
      max: [max[0], max[1], max[2]],
      vol: qto.vol,
      area: qto.area,
      len: qto.len,
      cost: qto.cost,
      carbonKg: qto.carbonKg,
      rgb: [family.rgb[0], family.rgb[1], family.rgb[2]],
      alpha: Number.isFinite(family.alpha) ? family.alpha : 1.0,
      rough: Number.isFinite(family.rough) ? family.rough : 0.72,
      metal: Number.isFinite(family.metal) ? family.metal : 0.0,
      openings: (family.cls === 0) ? [] : null,
      typeId: family.id || family.typeId,
    };
    if (sweptSpine) elem.sweptSpine = sweptSpine;
    if (opts.familyManager) {
      opts.familyManager.bindInstance(nextIdx, elem.typeId, -1, -1);
    }
    return elem;
  }

  // =========================================================================
  // 4. Interactive Bidirectional 2D Architectural Plan Editor (`PlanEditor2D`)
  // =========================================================================

  const TOOL_DEFAULT_TYPE = {
    wall: "wall_conc_250",
    door: "door_single_900",
    window: "win_std_1800",
    column: "col_w14x90",
    beam: "beam_w18x50",
    slab: "slab_rc_250",
    mep: "pipe_cw_200",
  };

  const TOOL_CATEGORY = {
    wall: "Wall",
    door: "Door",
    window: "Window",
    column: "Column",
    beam: "Beam",
    slab: "Slab",
    mep: "MEP",
  };

  class PlanEditor2D {
    constructor(opts = {}) {
      this.datumManager = opts.datumManager || new DatumManager();
      this.familyManager = opts.familyManager || new FamilyTypeManager();
      this.getElements = typeof opts.getElements === "function" ? opts.getElements : () => [];
      this.getSelectedIdx = typeof opts.getSelectedIdx === "function" ? opts.getSelectedIdx : () => this.selectedIdx;
      this.onSelect = typeof opts.onSelect === "function" ? opts.onSelect : null;
      this.onCreateElement = typeof opts.onCreateElement === "function" ? opts.onCreateElement : null;
      this.onMoveElement = typeof opts.onMoveElement === "function" ? opts.onMoveElement : null;
      this.onPlaceOpening = typeof opts.onPlaceOpening === "function" ? opts.onPlaceOpening : null;
      this.onLevelAdded = typeof opts.onLevelAdded === "function" ? opts.onLevelAdded : null;
      this.onChange = typeof opts.onChange === "function" ? opts.onChange : null;

      this.activeStorey = Number.isFinite(opts.activeStorey) ? (opts.activeStorey | 0) : 1;
      this.tool = opts.tool || "select";
      this.activeTypeId = opts.activeTypeId || "wall_conc_250";
      this.snapEnabled = opts.snapEnabled !== false;
      this.snapDist = Number.isFinite(opts.snapDist) ? opts.snapDist : 0.55;
      this.selectedIdx = -1;
      this.dockMode = opts.dockMode || "split"; // "split" | "modal"
      this.isOpen = false;

      // 2D Camera (world center X, Z and pixels per meter)
      this.cam = { cx: 0, cz: 0, ppm: 24 };

      // Interactive pointer/drafting state
      this.hoverWorld = null;
      this.hoverSnap = null;
      this.hoverWall = null;
      this.dragStart = null;
      this.dragCurrent = null;
      this.dragElemIdx = -1;
      this.dragElemLastWorld = null;
      this.panStart = null;
      this.mepPolyPoints = []; // Multi-bend polyline vertices for swept pipes

      // DOM refs (created lazily in browser)
      this.rootEl = null;
      this.canvas = null;
      this.ctx = null;
      this.statusEl = null;
      this.levelSelectEl = null;
      this.typeSelectEl = null;
      this.toolBtns = new Map();
      this._boundKeyDown = null;
      this._resizeObs = null;
    }

    _nextExpressId() {
      const elems = this.getElements() || [];
      let mx = 6000;
      for (const e of elems) {
        if (e && (e.expressId | 0) >= mx) mx = (e.expressId | 0) + 1;
      }
      return mx;
    }

    setActiveStorey(storeyIdx) {
      const levels = this.datumManager.getLevels();
      this.activeStorey = clamp(storeyIdx | 0, 0, Math.max(0, levels.length - 1));
      if (this.levelSelectEl) this.levelSelectEl.value = String(this.activeStorey);
      this.mepPolyPoints = [];
      this.render();
    }

    setTool(toolName) {
      const valid = ["select", "wall", "door", "window", "column", "beam", "slab", "mep"];
      if (!valid.includes(toolName)) return;
      this.tool = toolName;
      this.dragStart = null;
      this.dragCurrent = null;
      this.mepPolyPoints = [];
      if (TOOL_DEFAULT_TYPE[toolName]) {
        const cur = this.familyManager.getType(this.activeTypeId);
        if (!cur || cur.category !== TOOL_CATEGORY[toolName]) {
          this.activeTypeId = TOOL_DEFAULT_TYPE[toolName];
        }
      }
      this._syncToolbarUi();
      this.render();
    }

    setActiveTypeId(typeId) {
      if (!this.familyManager.getType(typeId)) return;
      this.activeTypeId = typeId;
      if (this.typeSelectEl) this.typeSelectEl.value = typeId;
      this.render();
    }

    setSelectedIdx(idx) {
      this.selectedIdx = Number.isFinite(idx) ? (idx | 0) : -1;
      this.render();
    }

    worldToScreen(wx, wz) {
      const w = this.canvas ? this.canvas.clientWidth || 720 : 720;
      const h = this.canvas ? this.canvas.clientHeight || 480 : 480;
      return {
        x: w * 0.5 + (wx - this.cam.cx) * this.cam.ppm,
        y: h * 0.5 + (wz - this.cam.cz) * this.cam.ppm,
      };
    }

    screenToWorld(sx, sy) {
      const w = this.canvas ? this.canvas.clientWidth || 720 : 720;
      const h = this.canvas ? this.canvas.clientHeight || 480 : 480;
      return {
        x: this.cam.cx + (sx - w * 0.5) / this.cam.ppm,
        z: this.cam.cz + (sy - h * 0.5) / this.cam.ppm,
      };
    }

    fitToView() {
      const { xGrids, zGrids } = this.datumManager.getGrids();
      let minX = xGrids.length ? xGrids[0].pos - 4 : -16;
      let maxX = xGrids.length ? xGrids[xGrids.length - 1].pos + 4 : 16;
      let minZ = zGrids.length ? zGrids[0].pos - 4 : -12;
      let maxZ = zGrids.length ? zGrids[zGrids.length - 1].pos + 4 : 12;
      const elems = this.getElements() || [];
      for (const e of elems) {
        if (!e || (e.storey | 0) !== this.activeStorey) continue;
        const { min, max } = getElemBounds(e);
        if (min[0] - 2 < minX) minX = min[0] - 2;
        if (max[0] + 2 > maxX) maxX = max[0] + 2;
        if (min[2] - 2 < minZ) minZ = min[2] - 2;
        if (max[2] + 2 > maxZ) maxZ = max[2] + 2;
      }
      const w = this.canvas ? Math.max(240, this.canvas.clientWidth) : 720;
      const h = this.canvas ? Math.max(200, this.canvas.clientHeight) : 480;
      this.cam.cx = (minX + maxX) * 0.5;
      this.cam.cz = (minZ + maxZ) * 0.5;
      const spanX = Math.max(6, maxX - minX);
      const spanZ = Math.max(6, maxZ - minZ);
      this.cam.ppm = clamp(Math.min((w - 84) / spanX, (h - 84) / spanZ), 6, 120);
      this.render();
    }

    findNearestWall(wx, wz, maxDist = 0.85) {
      const elems = this.getElements() || [];
      let best = null;
      for (let i = 0; i < elems.length; i++) {
        const e = elems[i];
        if (!e || (e.storey | 0) !== this.activeStorey) continue;
        if ((e.cls | 0) !== 0 && (e.cls | 0) !== 4) continue;
        const { min, max } = getElemBounds(e);
        const cx = clamp(wx, min[0], max[0]);
        const cz = clamp(wz, min[2], max[2]);
        const d = Math.hypot(wx - cx, wz - cz);
        if (d <= maxDist && (!best || d < best.dist)) {
          best = { idx: i, elem: e, dist: d, projX: cx, projZ: cz };
        }
      }
      return best;
    }

    hitTest(wx, wz) {
      const elems = this.getElements() || [];
      // Prefer smaller foreground elements (doors, windows, columns, pipes, ducts, walls) over huge slabs
      const order = [];
      for (let i = 0; i < elems.length; i++) {
        const e = elems[i];
        if (!e || (e.storey | 0) !== this.activeStorey) continue;
        const cls = e.cls | 0;
        const prio = cls === 1 ? 10 : (cls === 0 || cls === 4 ? 5 : 1);
        order.push({ i, e, prio });
      }
      order.sort((a, b) => a.prio - b.prio);

      const pad = Math.max(0.18, 8 / Math.max(10, this.cam.ppm));
      for (const { i, e } of order) {
        if (e.sweptSpine && Array.isArray(e.sweptSpine.points) && e.sweptSpine.points.length >= 2) {
          const pts = e.sweptSpine.points;
          for (let k = 0; k + 1 < pts.length; k++) {
            const ax = pts[k][0], az = pts[k][2], bx = pts[k + 1][0], bz = pts[k + 1][2];
            const vx = bx - ax, vz = bz - az;
            const l2 = vx * vx + vz * vz;
            const t = l2 > 1e-6 ? clamp(((wx - ax) * vx + (wz - az) * vz) / l2, 0, 1) : 0;
            const d = Math.hypot(wx - (ax + vx * t), wz - (az + vz * t));
            if (d <= (e.sweptSpine.radius || 0.12) + pad) return { idx: i, elem: e };
          }
        }
        const { min, max } = getElemBounds(e);
        if (wx >= min[0] - pad && wx <= max[0] + pad && wz >= min[2] - pad && wz <= max[2] + pad) {
          return { idx: i, elem: e };
        }
      }
      return null;
    }

    createWallFromPoints(p0, p1, typeId = this.activeTypeId, storey = this.activeStorey) {
      const elems = this.getElements() || [];
      const fam = this.familyManager.getType(typeId) || this.familyManager.getType("wall_conc_250");
      return createElementFromFamily(fam, { p0, p1 }, {
        storey,
        datumManager: this.datumManager,
        familyManager: this.familyManager,
        nextIdx: elems.length,
        nextExpressId: this._nextExpressId(),
      });
    }

    createSweptPipeFromPoints(pts2d, typeId = "pipe_cw_200", storey = this.activeStorey) {
      const elems = this.getElements() || [];
      const fam = this.familyManager.getType(typeId) || this.familyManager.getType("pipe_cw_200");
      return createElementFromFamily(fam, { points: pts2d }, {
        storey,
        datumManager: this.datumManager,
        familyManager: this.familyManager,
        nextIdx: elems.length,
        nextExpressId: this._nextExpressId(),
      });
    }

    _commitNewElement(elem, meta = {}) {
      if (this.onCreateElement) this.onCreateElement(elem, meta);
      if (this.onChange) this.onChange({ action: "create", elem, ...meta });
      this.render();
    }

    _commitOpeningOnWall(wallHit) {
      const elems = this.getElements() || [];
      const fam = this.familyManager.getType(this.activeTypeId)
        || this.familyManager.getType(this.tool === "window" ? "win_std_1800" : "door_single_900");
      const res = placeHostedOpeningOnWall(
        wallHit.elem,
        { x: wallHit.projX, z: wallHit.projZ },
        fam,
        {
          familyManager: this.familyManager,
          nextIdx: elems.length,
          nextExpressId: this._nextExpressId(),
        },
      );
      if (this.onPlaceOpening) this.onPlaceOpening(wallHit.idx, res);
      else if (this.onCreateElement) this.onCreateElement(res.hostedElement, { hostWallIdx: wallHit.idx, opening: res.opening });
      if (this.onChange) this.onChange({ action: "opening", wallIdx: wallHit.idx, result: res });
      this.render();
      return res;
    }

    _buildUiDom() {
      if (typeof document === "undefined") return null;
      const wrap = document.createElement("div");
      wrap.className = "flint-plan2d-root";
      wrap.style.cssText = [
        "display:flex", "flex-direction:column", "background:#0b111e",
        "border:1px solid rgba(148,163,184,0.28)", "border-radius:12px",
        "overflow:hidden", "box-shadow:0 20px 54px rgba(0,0,0,0.62)",
        "color:#e2e8f0", "font-family:Inter,-apple-system,sans-serif", "font-size:11px",
        "user-select:none",
      ].join(";");

      // Header + Tool Palette
      const bar = document.createElement("div");
      bar.style.cssText = [
        "display:flex", "align-items:center", "gap:5px", "padding:6px 9px",
        "background:#0f172a", "border-bottom:1px solid rgba(148,163,184,0.20)",
        "flex-wrap:wrap",
      ].join(";");

      const title = document.createElement("span");
      title.textContent = "2D PLAN EDITOR";
      title.style.cssText = "font-weight:800;font-size:10px;letter-spacing:0.08em;color:#38bdf8;margin-right:4px;";
      bar.appendChild(title);

      // Level Selector + Add Level
      const lvlSel = document.createElement("select");
      lvlSel.style.cssText = "background:#162238;color:#e2e8f0;border:1px solid rgba(148,163,184,0.3);border-radius:5px;padding:2px 5px;font-size:10px;";
      lvlSel.addEventListener("change", () => this.setActiveStorey(parseInt(lvlSel.value, 10) || 0));
      this.levelSelectEl = lvlSel;
      bar.appendChild(lvlSel);

      const addLvlBtn = document.createElement("button");
      addLvlBtn.textContent = "+Lvl";
      addLvlBtn.title = "Add new parametric Level (+3.80m)";
      addLvlBtn.style.cssText = "cursor:pointer;background:rgba(16,185,129,0.18);color:#a7f3d0;border:1px solid rgba(16,185,129,0.5);border-radius:5px;padding:2px 6px;font-size:10px;font-weight:700;";
      addLvlBtn.addEventListener("click", () => {
        const nl = this.datumManager.addLevel();
        this._populateLevelSelect();
        this.setActiveStorey(nl.index);
        if (this.onLevelAdded) this.onLevelAdded(nl);
        if (this.onChange) this.onChange({ action: "addLevel", level: nl });
      });
      bar.appendChild(addLvlBtn);

      // Tool Buttons
      const tools = [
        ["select", "Select"],
        ["wall", "Wall"],
        ["door", "Door"],
        ["window", "Window"],
        ["column", "Col"],
        ["beam", "Beam"],
        ["slab", "Slab"],
        ["mep", "MEP"],
      ];
      this.toolBtns.clear();
      for (const [id, lbl] of tools) {
        const b = document.createElement("button");
        b.textContent = lbl;
        b.dataset.tool = id;
        b.style.cssText = "cursor:pointer;background:rgba(255,255,255,0.06);color:#cbd5e1;border:1px solid transparent;border-radius:5px;padding:2.5px 6.5px;font-size:10px;font-weight:600;";
        b.addEventListener("click", () => this.setTool(id));
        this.toolBtns.set(id, b);
        bar.appendChild(b);
      }

      // Active Family Type Selector
      const typeSel = document.createElement("select");
      typeSel.style.cssText = "background:#162238;color:#e2e8f0;border:1px solid rgba(56,189,248,0.35);border-radius:5px;padding:2px 5px;font-size:10px;max-width:190px;";
      typeSel.addEventListener("change", () => this.setActiveTypeId(typeSel.value));
      this.typeSelectEl = typeSel;
      bar.appendChild(typeSel);

      const fitBtn = document.createElement("button");
      fitBtn.textContent = "Fit";
      fitBtn.style.cssText = "cursor:pointer;background:rgba(255,255,255,0.06);color:#cbd5e1;border:1px solid rgba(148,163,184,0.25);border-radius:5px;padding:2px 6px;font-size:10px;margin-left:auto;";
      fitBtn.addEventListener("click", () => this.fitToView());
      bar.appendChild(fitBtn);

      const dockBtn = document.createElement("button");
      dockBtn.textContent = "Dock";
      dockBtn.title = "Toggle Split Dock / Modal view";
      dockBtn.style.cssText = "cursor:pointer;background:rgba(255,255,255,0.06);color:#cbd5e1;border:1px solid rgba(148,163,184,0.25);border-radius:5px;padding:2px 6px;font-size:10px;";
      dockBtn.addEventListener("click", () => this.setDockMode(this.dockMode === "split" ? "modal" : "split"));
      bar.appendChild(dockBtn);

      const closeBtn = document.createElement("button");
      closeBtn.textContent = "✕";
      closeBtn.style.cssText = "cursor:pointer;background:rgba(239,68,68,0.22);color:#fecaca;border:1px solid rgba(239,68,68,0.45);border-radius:5px;padding:2px 6px;font-size:10px;font-weight:700;";
      closeBtn.addEventListener("click", () => this.close());
      bar.appendChild(closeBtn);

      wrap.appendChild(bar);

      // Canvas Stage
      const stage = document.createElement("div");
      stage.style.cssText = "position:relative;flex:1;min-height:240px;background:#090f1a;overflow:hidden;";
      const canvas = document.createElement("canvas");
      canvas.style.cssText = "width:100%;height:100%;display:block;cursor:crosshair;";
      stage.appendChild(canvas);
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");

      // Bottom Status Bar
      const status = document.createElement("div");
      status.style.cssText = "display:flex;justify-content:space-between;align-items:center;padding:4px 9px;background:#0d1526;border-top:1px solid rgba(148,163,184,0.18);font-family:ui-monospace,monospace;font-size:9.5px;color:#94a3b8;";
      status.textContent = "Ready — Select/drag elements or sketch Walls, Doors, Windows, Columns, Beams, Slabs & Swept MEP";
      this.statusEl = status;

      wrap.appendChild(stage);
      wrap.appendChild(status);

      this._wireCanvasEvents(canvas);
      this._populateLevelSelect();
      this._syncToolbarUi();
      return wrap;
    }

    _populateLevelSelect() {
      if (!this.levelSelectEl) return;
      this.levelSelectEl.innerHTML = "";
      for (const lv of this.datumManager.getLevels()) {
        const opt = document.createElement("option");
        opt.value = String(lv.index);
        const sign = lv.elevation >= 0 ? "+" : "";
        opt.textContent = `${lv.shortName || lv.id} (${sign}${lv.elevation.toFixed(1)}m)`;
        this.levelSelectEl.appendChild(opt);
      }
      this.levelSelectEl.value = String(this.activeStorey);
    }

    _syncToolbarUi() {
      for (const [id, btn] of this.toolBtns.entries()) {
        const active = id === this.tool;
        btn.style.background = active ? "rgba(56,189,248,0.24)" : "rgba(255,255,255,0.06)";
        btn.style.borderColor = active ? "#38bdf8" : "transparent";
        btn.style.color = active ? "#e0f2fe" : "#cbd5e1";
      }
      if (this.typeSelectEl) {
        const cat = TOOL_CATEGORY[this.tool] || null;
        const list = cat ? this.familyManager.listTypes(cat) : this.familyManager.listTypes();
        this.typeSelectEl.innerHTML = "";
        for (const f of list) {
          const opt = document.createElement("option");
          opt.value = f.id;
          opt.textContent = f.name;
          this.typeSelectEl.appendChild(opt);
        }
        if (list.some((f) => f.id === this.activeTypeId)) {
          this.typeSelectEl.value = this.activeTypeId;
        } else if (list.length > 0) {
          this.activeTypeId = list[0].id;
          this.typeSelectEl.value = this.activeTypeId;
        }
      }
      if (this.canvas) {
        this.canvas.style.cursor = this.tool === "select" ? "default" : "crosshair";
      }
    }

    _getSnappedWorld(sx, sy) {
      const raw = this.screenToWorld(sx, sy);
      if (!this.snapEnabled) {
        return { x: raw.x, z: raw.z, snappedTo: null, kind: "free", dist: Infinity };
      }
      return this.datumManager.snapPoint(raw.x, raw.z, this.activeStorey, this.getElements(), this.snapDist);
    }

    _wireCanvasEvents(canvas) {
      const getLocalPos = (e) => {
        const rect = canvas.getBoundingClientRect();
        return { sx: e.clientX - rect.left, sy: e.clientY - rect.top };
      };

      canvas.addEventListener("contextmenu", (e) => e.preventDefault());

      canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        const { sx, sy } = getLocalPos(e);
        const before = this.screenToWorld(sx, sy);
        const factor = e.deltaY < 0 ? 1.14 : 0.88;
        this.cam.ppm = clamp(this.cam.ppm * factor, 5, 160);
        const after = this.screenToWorld(sx, sy);
        this.cam.cx += before.x - after.x;
        this.cam.cz += before.z - after.z;
        this.render();
      }, { passive: false });

      canvas.addEventListener("pointerdown", (e) => {
        const { sx, sy } = getLocalPos(e);
        if (e.button === 1 || e.button === 2 || e.shiftKey) {
          this.panStart = { sx, sy, cx: this.cam.cx, cz: this.cam.cz };
          canvas.setPointerCapture?.(e.pointerId);
          return;
        }
        const raw = this.screenToWorld(sx, sy);
        const snapped = this._getSnappedWorld(sx, sy);

        if (this.tool === "select") {
          const hit = this.hitTest(raw.x, raw.z);
          if (hit) {
            this.selectedIdx = hit.idx;
            this.dragElemIdx = hit.idx;
            this.dragElemLastWorld = { x: raw.x, z: raw.z };
            if (this.onSelect) this.onSelect(hit.idx, hit.elem);
            canvas.setPointerCapture?.(e.pointerId);
          } else {
            this.selectedIdx = -1;
            if (this.onSelect) this.onSelect(-1, null);
          }
          this.render();
          return;
        }

        if (this.tool === "door" || this.tool === "window") {
          const wh = this.findNearestWall(raw.x, raw.z, 0.95);
          if (wh) this._commitOpeningOnWall(wh);
          return;
        }

        if (this.tool === "column") {
          const fam = this.familyManager.getType(this.activeTypeId) || this.familyManager.getType("col_w14x90");
          const elems = this.getElements() || [];
          const colElem = createElementFromFamily(fam, { x: snapped.x, z: snapped.z }, {
            storey: this.activeStorey,
            datumManager: this.datumManager,
            familyManager: this.familyManager,
            nextIdx: elems.length,
            nextExpressId: this._nextExpressId(),
          });
          this._commitNewElement(colElem, { tool: "column" });
          return;
        }

        if (this.tool === "mep") {
          const fam = this.familyManager.getType(this.activeTypeId);
          if (fam && fam.swept) {
            // Multi-bend swept pipe vertex placement; double-click finishes
            const last = this.mepPolyPoints[this.mepPolyPoints.length - 1];
            if (last && Math.hypot(snapped.x - last[0], snapped.z - last[1]) < 0.12) {
              this._finishSweptPipe();
              return;
            }
            this.mepPolyPoints.push([snapped.x, snapped.z]);
            this.render();
            return;
          }
        }

        // Click-drag tools: wall, beam, slab, rectangular duct
        this.dragStart = { x: snapped.x, z: snapped.z, snappedTo: snapped.snappedTo };
        this.dragCurrent = { x: snapped.x, z: snapped.z, snappedTo: snapped.snappedTo };
        canvas.setPointerCapture?.(e.pointerId);
        this.render();
      });

      canvas.addEventListener("dblclick", () => {
        if (this.tool === "mep" && this.mepPolyPoints.length >= 2) {
          this._finishSweptPipe();
        }
      });

      canvas.addEventListener("pointermove", (e) => {
        const { sx, sy } = getLocalPos(e);
        if (this.panStart) {
          this.cam.cx = this.panStart.cx - (sx - this.panStart.sx) / this.cam.ppm;
          this.cam.cz = this.panStart.cz - (sy - this.panStart.sy) / this.cam.ppm;
          this.render();
          return;
        }
        const raw = this.screenToWorld(sx, sy);
        const snapped = this._getSnappedWorld(sx, sy);
        this.hoverWorld = raw;
        this.hoverSnap = snapped;
        this.hoverWall = (this.tool === "door" || this.tool === "window")
          ? this.findNearestWall(raw.x, raw.z, 0.95)
          : null;

        if (this.dragElemIdx >= 0 && this.dragElemLastWorld) {
          const dx = raw.x - this.dragElemLastWorld.x;
          const dz = raw.z - this.dragElemLastWorld.z;
          if (Math.hypot(dx, dz) > 0.01) {
            this.dragElemLastWorld = { x: raw.x, z: raw.z };
            const elems = this.getElements() || [];
            const elem = elems[this.dragElemIdx];
            if (elem) {
              const { min, max } = getElemBounds(elem);
              setElemBounds(elem, [min[0] + dx, min[1], min[2] + dz], [max[0] + dx, max[1], max[2] + dz]);
              if (elem.sweptSpine && Array.isArray(elem.sweptSpine.points)) {
                const movedPts = elem.sweptSpine.points.map((p) => [p[0] + dx, p[1], p[2] + dz]);
                elem.sweptSpine = buildSweptSpine(movedPts, elem.sweptSpine.radius, elem.sweptSpine.innerRadius).spine;
              }
              if (this.onMoveElement) this.onMoveElement(this.dragElemIdx, dx, 0, dz, elem);
              if (this.onChange) this.onChange({ action: "move", idx: this.dragElemIdx, dx, dy: 0, dz, elem });
            }
          }
          this.render();
          return;
        }

        if (this.dragStart) {
          this.dragCurrent = { x: snapped.x, z: snapped.z, snappedTo: snapped.snappedTo };
        }
        this._updateStatusBar();
        this.render();
      });

      const endPointer = () => {
        if (this.panStart) { this.panStart = null; return; }
        if (this.dragElemIdx >= 0) {
          this.dragElemIdx = -1;
          this.dragElemLastWorld = null;
          this.render();
          return;
        }
        if (this.dragStart && this.dragCurrent) {
          const p0 = [this.dragStart.x, this.dragStart.z];
          const p1 = [this.dragCurrent.x, this.dragCurrent.z];
          const dist = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]);
          this.dragStart = null;
          this.dragCurrent = null;
          if (dist >= 0.35) {
            const elems = this.getElements() || [];
            const fam = this.familyManager.getType(this.activeTypeId)
              || this.familyManager.getType(TOOL_DEFAULT_TYPE[this.tool] || "wall_conc_250");
            const elem = createElementFromFamily(fam, { p0, p1 }, {
              storey: this.activeStorey,
              datumManager: this.datumManager,
              familyManager: this.familyManager,
              nextIdx: elems.length,
              nextExpressId: this._nextExpressId(),
            });
            this._commitNewElement(elem, { tool: this.tool });
          } else {
            this.render();
          }
        }
      };

      canvas.addEventListener("pointerup", endPointer);
      canvas.addEventListener("pointercancel", endPointer);

      this._boundKeyDown = (e) => {
        if (!this.isOpen) return;
        if (e.key === "Escape") {
          this.dragStart = null;
          this.dragCurrent = null;
          this.mepPolyPoints = [];
          this.render();
        } else if (e.key === "Enter" && this.tool === "mep" && this.mepPolyPoints.length >= 2) {
          this._finishSweptPipe();
        }
      };
      if (typeof window !== "undefined") {
        window.addEventListener("keydown", this._boundKeyDown);
      }
    }

    _finishSweptPipe() {
      if (this.mepPolyPoints.length < 2) { this.mepPolyPoints = []; return; }
      const pts = this.mepPolyPoints.slice();
      this.mepPolyPoints = [];
      const elem = this.createSweptPipeFromPoints(pts, this.activeTypeId, this.activeStorey);
      this._commitNewElement(elem, { tool: "mep", swept: true });
    }

    _updateStatusBar() {
      if (!this.statusEl) return;
      const lv = this.datumManager.getLevel(this.activeStorey);
      const pos = this.hoverSnap || this.hoverWorld;
      const coord = pos ? `X:${pos.x.toFixed(2)}m Z:${pos.z.toFixed(2)}m` : "";
      const snapStr = this.hoverSnap && this.hoverSnap.snappedTo ? ` · SNAP: ${this.hoverSnap.snappedTo}` : "";
      const mepHint = (this.tool === "mep" && this.familyManager.getType(this.activeTypeId)?.swept)
        ? ` · Pipe Bends: ${this.mepPolyPoints.length} (dbl-click / Enter to finish)`
        : "";
      this.statusEl.textContent = `${lv.shortName} (${lv.elevation >= 0 ? "+" : ""}${lv.elevation.toFixed(2)}m) · Tool: ${this.tool.toUpperCase()} · ${coord}${snapStr}${mepHint}`;
    }

    mount(container) {
      if (!container || typeof document === "undefined") return this;
      if (!this.rootEl) this.rootEl = this._buildUiDom();
      this.rootEl.style.position = "relative";
      this.rootEl.style.width = "100%";
      this.rootEl.style.height = "100%";
      container.innerHTML = "";
      container.appendChild(this.rootEl);
      this.isOpen = true;
      this._attachResizeObserver();
      this.fitToView();
      return this;
    }

    setDockMode(mode) {
      this.dockMode = mode === "modal" ? "modal" : "split";
      if (!this.rootEl || !this.isOpen) return;
      this._applyFloatingStyle();
      this.render();
    }

    _applyFloatingStyle() {
      if (!this.rootEl) return;
      if (this.dockMode === "modal") {
        Object.assign(this.rootEl.style, {
          position: "fixed", left: "6vw", top: "7vh", width: "88vw", height: "84vh",
          right: "auto", bottom: "auto", zIndex: "65",
        });
      } else {
        Object.assign(this.rootEl.style, {
          position: "fixed", left: "302px", right: "310px", bottom: "58px",
          top: "auto", width: "auto", height: "44vh", zIndex: "45",
        });
      }
    }

    open(mode = null) {
      if (typeof document === "undefined") return this;
      if (mode) this.dockMode = mode;
      if (!this.rootEl) this.rootEl = this._buildUiDom();
      if (!this.rootEl.parentNode) document.body.appendChild(this.rootEl);
      this.rootEl.style.display = "flex";
      this._applyFloatingStyle();
      this.isOpen = true;
      this._populateLevelSelect();
      this._syncToolbarUi();
      this._attachResizeObserver();
      this.fitToView();
      return this;
    }

    close() {
      this.isOpen = false;
      this.dragStart = null;
      this.dragCurrent = null;
      this.mepPolyPoints = [];
      if (this.rootEl) this.rootEl.style.display = "none";
    }

    toggle() {
      if (this.isOpen) this.close();
      else this.open();
      return this.isOpen;
    }

    destroy() {
      this.close();
      if (this._boundKeyDown && typeof window !== "undefined") {
        window.removeEventListener("keydown", this._boundKeyDown);
      }
      if (this._resizeObs) {
        this._resizeObs.disconnect();
        this._resizeObs = null;
      }
      if (this.rootEl && this.rootEl.parentNode) {
        this.rootEl.parentNode.removeChild(this.rootEl);
      }
      this.rootEl = null;
      this.canvas = null;
      this.ctx = null;
    }

    _attachResizeObserver() {
      if (!this.canvas || typeof ResizeObserver === "undefined") return;
      if (this._resizeObs) this._resizeObs.disconnect();
      this._resizeObs = new ResizeObserver(() => this.render());
      this._resizeObs.observe(this.canvas);
    }

    render() {
      if (!this.canvas || !this.ctx) return;
      const dpr = Math.min(2, (typeof window !== "undefined" && window.devicePixelRatio) || 1);
      const w = Math.max(100, this.canvas.clientWidth || 720);
      const h = Math.max(100, this.canvas.clientHeight || 420);
      if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
        this.canvas.width = Math.round(w * dpr);
        this.canvas.height = Math.round(h * dpr);
      }
      const ctx = this.ctx;
      ctx.save();
      ctx.scale(dpr, dpr);

      // Background
      ctx.fillStyle = "#090f1a";
      ctx.fillRect(0, 0, w, h);

      const toS = (wx, wz) => ({
        x: w * 0.5 + (wx - this.cam.cx) * this.cam.ppm,
        y: h * 0.5 + (wz - this.cam.cz) * this.cam.ppm,
      });

      // 1. Subtle 1m Minor CAD Grid
      const tl = this.screenToWorld(0, 0);
      const br = this.screenToWorld(w, h);
      const step = this.cam.ppm < 12 ? 2 : 1;
      ctx.strokeStyle = "rgba(148,163,184,0.07)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let gx = Math.floor(tl.x / step) * step; gx <= Math.ceil(br.x / step) * step; gx += step) {
        const sx = toS(gx, 0).x;
        ctx.moveTo(sx, 0); ctx.lineTo(sx, h);
      }
      for (let gz = Math.floor(tl.z / step) * step; gz <= Math.ceil(br.z / step) * step; gz += step) {
        const sy = toS(0, gz).y;
        ctx.moveTo(0, sy); ctx.lineTo(w, sy);
      }
      ctx.stroke();

      // 2. Datum Grids (A–D, 1–3) + Circular Bubbles + Dimension Strings
      const { xGrids, zGrids } = this.datumManager.getGrids();
      if (xGrids.length && zGrids.length) {
        const gx0 = xGrids[0].pos - 2.4, gx1 = xGrids[xGrids.length - 1].pos + 2.4;
        const gz0 = zGrids[0].pos - 2.4, gz1 = zGrids[zGrids.length - 1].pos + 2.4;

        ctx.save();
        ctx.strokeStyle = "rgba(56,189,248,0.34)";
        ctx.lineWidth = 1;
        ctx.setLineDash([7, 4]);
        for (const xg of xGrids) {
          const a = toS(xg.pos, gz0), b = toS(xg.pos, gz1);
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
        for (const zg of zGrids) {
          const a = toS(gx0, zg.pos), b = toS(gx1, zg.pos);
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
        ctx.setLineDash([]);

        // Grid Bubbles
        const drawBubble = (sx, sy, lbl) => {
          ctx.fillStyle = "#0d1526";
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.4;
          ctx.beginPath(); ctx.arc(sx, sy, 10, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
          ctx.fillStyle = "#e0f2fe";
          ctx.font = "700 9.5px ui-monospace, monospace";
          ctx.textAlign = "center"; ctx.textBaseline = "middle";
          ctx.fillText(lbl, sx, sy + 0.5);
        };
        for (const xg of xGrids) {
          const top = toS(xg.pos, gz0);
          drawBubble(top.x, top.y - 12, xg.label);
        }
        for (const zg of zGrids) {
          const left = toS(gx0, zg.pos);
          drawBubble(left.x - 12, left.y, zg.label);
        }

        // Dimension Strings between adjacent X-Grids (bottom) & Z-Grids (right)
        ctx.strokeStyle = "rgba(148,163,184,0.55)";
        ctx.fillStyle = "#94a3b8";
        ctx.font = "600 9px ui-monospace, monospace";
        ctx.lineWidth = 1;
        for (let i = 0; i + 1 < xGrids.length; i++) {
          const a = toS(xGrids[i].pos, gz1), b = toS(xGrids[i + 1].pos, gz1);
          const yDim = a.y + 12;
          ctx.beginPath();
          ctx.moveTo(a.x, yDim); ctx.lineTo(b.x, yDim);
          ctx.moveTo(a.x - 3, yDim + 3); ctx.lineTo(a.x + 3, yDim - 3);
          ctx.moveTo(b.x - 3, yDim + 3); ctx.lineTo(b.x + 3, yDim - 3);
          ctx.stroke();
          const distM = Math.abs(xGrids[i + 1].pos - xGrids[i].pos);
          ctx.textAlign = "center"; ctx.textBaseline = "bottom";
          ctx.fillText(`${distM.toFixed(2)} m`, (a.x + b.x) * 0.5, yDim - 2);
        }
        for (let i = 0; i + 1 < zGrids.length; i++) {
          const a = toS(gx1, zGrids[i].pos), b = toS(gx1, zGrids[i + 1].pos);
          const xDim = a.x + 14;
          ctx.beginPath();
          ctx.moveTo(xDim, a.y); ctx.lineTo(xDim, b.y);
          ctx.moveTo(xDim - 3, a.y + 3); ctx.lineTo(xDim + 3, a.y - 3);
          ctx.moveTo(xDim - 3, b.y + 3); ctx.lineTo(xDim + 3, b.y - 3);
          ctx.stroke();
          const distM = Math.abs(zGrids[i + 1].pos - zGrids[i].pos);
          ctx.textAlign = "left"; ctx.textBaseline = "middle";
          ctx.fillText(`${distM.toFixed(2)} m`, xDim + 5, (a.y + b.y) * 0.5);
        }
        ctx.restore();
      }

      // 3. Elements on Active Level
      const elems = this.getElements() || [];
      const selIdx = this.getSelectedIdx();

      // Layer pass A: Slabs
      for (let i = 0; i < elems.length; i++) {
        const e = elems[i];
        if (!e || (e.storey | 0) !== this.activeStorey || (e.cls | 0) !== 1) continue;
        const { min, max } = getElemBounds(e);
        const p0 = toS(min[0], min[2]), p1 = toS(max[0], max[2]);
        ctx.fillStyle = "rgba(100,116,139,0.14)";
        ctx.strokeStyle = i === selIdx ? "#38bdf8" : "rgba(148,163,184,0.38)";
        ctx.lineWidth = i === selIdx ? 2 : 1;
        ctx.fillRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
        ctx.strokeRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
      }

      // Layer pass B: Overhead Beams (dashed structural lines)
      for (let i = 0; i < elems.length; i++) {
        const e = elems[i];
        if (!e || (e.storey | 0) !== this.activeStorey || (e.cls | 0) !== 3) continue;
        const { min, max } = getElemBounds(e);
        const p0 = toS(min[0], min[2]), p1 = toS(max[0], max[2]);
        ctx.save();
        ctx.strokeStyle = i === selIdx ? "#38bdf8" : "rgba(96,165,250,0.65)";
        ctx.lineWidth = i === selIdx ? 2 : 1.2;
        ctx.setLineDash([5, 3]);
        ctx.strokeRect(p0.x, p0.y, p1.x - p0.x, p1.y - p0.y);
        ctx.restore();
      }

      // Layer pass C: Walls & Curtain Walls with CSG Door Swings & Window Glazing
      for (let i = 0; i < elems.length; i++) {
        const e = elems[i];
        if (!e || (e.storey | 0) !== this.activeStorey) continue;
        const cls = e.cls | 0;
        if (cls !== 0 && cls !== 4) continue;
        const { min, max } = getElemBounds(e);
        const p0 = toS(min[0], min[2]), p1 = toS(max[0], max[2]);
        const rw = Math.max(2, p1.x - p0.x);
        const rh = Math.max(2, p1.y - p0.y);

        if (cls === 4) {
          ctx.fillStyle = "rgba(56,189,248,0.22)";
          ctx.strokeStyle = i === selIdx ? "#f59e0b" : "#38bdf8";
          ctx.lineWidth = i === selIdx ? 2.2 : 1.4;
          ctx.fillRect(p0.x, p0.y, rw, rh);
          ctx.strokeRect(p0.x, p0.y, rw, rh);
        } else {
          ctx.fillStyle = e.load ? "rgba(186,196,210,0.78)" : "rgba(226,232,240,0.52)";
          ctx.strokeStyle = i === selIdx ? "#38bdf8" : "#f8fafc";
          ctx.lineWidth = i === selIdx ? 2.4 : 1.3;
          ctx.fillRect(p0.x, p0.y, rw, rh);
          ctx.strokeRect(p0.x, p0.y, rw, rh);
        }

        // Draw Architectural Door Swing Arcs & Window Double-Glass Symbols for every CSG Opening
        if (Array.isArray(e.openings) && e.openings.length > 0) {
          const dx = max[0] - min[0], dz = max[2] - min[2];
          const useX = dx >= dz;
          const uMin = useX ? min[0] : min[2];
          const uSpan = useX ? dx : dz;

          for (const op of e.openings) {
            const oU0 = uMin + op.u0 * uSpan;
            const oU1 = uMin + op.u1 * uSpan;
            const opWpx = Math.max(4, (oU1 - oU0) * this.cam.ppm);
            // Clear wall cut-fill at opening span
            ctx.fillStyle = "#090f1a";
            if (useX) {
              const sA = toS(oU0, min[2]), sB = toS(oU1, max[2]);
              ctx.fillRect(sA.x, sA.y - 1, sB.x - sA.x, (sB.y - sA.y) + 2);
              const cy = (sA.y + sB.y) * 0.5;
              if (op.kind === "door") {
                // Jamb ticks + 90° Door Leaf + Quarter-Circle Swing Arc
                ctx.strokeStyle = "#f59e0b";
                ctx.lineWidth = 1.6;
                ctx.beginPath();
                ctx.moveTo(sA.x, sA.y); ctx.lineTo(sA.x, sB.y);
                ctx.moveTo(sB.x, sA.y); ctx.lineTo(sB.x, sB.y);
                ctx.moveTo(sA.x, sB.y); ctx.lineTo(sA.x, sB.y + opWpx);
                ctx.stroke();
                ctx.strokeStyle = "rgba(245,158,11,0.72)";
                ctx.lineWidth = 1.1;
                ctx.setLineDash([4, 3]);
                ctx.beginPath();
                ctx.arc(sA.x, sB.y, opWpx, 0, Math.PI * 0.5);
                ctx.stroke();
                ctx.setLineDash([]);
              } else {
                // Architectural Window Double-Glass Lines
                ctx.strokeStyle = "#38bdf8";
                ctx.lineWidth = 1.3;
                ctx.beginPath();
                ctx.moveTo(sA.x, sA.y); ctx.lineTo(sB.x, sA.y);
                ctx.moveTo(sA.x, sB.y); ctx.lineTo(sB.x, sB.y);
                ctx.moveTo(sA.x, cy - 1.5); ctx.lineTo(sB.x, cy - 1.5);
                ctx.moveTo(sA.x, cy + 1.5); ctx.lineTo(sB.x, cy + 1.5);
                ctx.stroke();
              }
            } else {
              const sA = toS(min[0], oU0), sB = toS(max[0], oU1);
              ctx.fillRect(sA.x - 1, sA.y, (sB.x - sA.x) + 2, sB.y - sA.y);
              const cx = (sA.x + sB.x) * 0.5;
              if (op.kind === "door") {
                ctx.strokeStyle = "#f59e0b";
                ctx.lineWidth = 1.6;
                ctx.beginPath();
                ctx.moveTo(sA.x, sA.y); ctx.lineTo(sB.x, sA.y);
                ctx.moveTo(sA.x, sB.y); ctx.lineTo(sB.x, sB.y);
                ctx.moveTo(sB.x, sA.y); ctx.lineTo(sB.x + opWpx, sA.y);
                ctx.stroke();
                ctx.strokeStyle = "rgba(245,158,11,0.72)";
                ctx.lineWidth = 1.1;
                ctx.setLineDash([4, 3]);
                ctx.beginPath();
                ctx.arc(sB.x, sA.y, opWpx, 0, Math.PI * 0.5);
                ctx.stroke();
                ctx.setLineDash([]);
              } else {
                ctx.strokeStyle = "#38bdf8";
                ctx.lineWidth = 1.3;
                ctx.beginPath();
                ctx.moveTo(sA.x, sA.y); ctx.lineTo(sA.x, sB.y);
                ctx.moveTo(sB.x, sA.y); ctx.lineTo(sB.x, sB.y);
                ctx.moveTo(cx - 1.5, sA.y); ctx.lineTo(cx - 1.5, sB.y);
                ctx.moveTo(cx + 1.5, sA.y); ctx.lineTo(cx + 1.5, sB.y);
                ctx.stroke();
              }
            }
          }
        }
      }

      // Layer pass D: Structural Columns (solid fill + X cross-hatch)
      for (let i = 0; i < elems.length; i++) {
        const e = elems[i];
        if (!e || (e.storey | 0) !== this.activeStorey || (e.cls | 0) !== 2) continue;
        const { min, max } = getElemBounds(e);
        const p0 = toS(min[0], min[2]), p1 = toS(max[0], max[2]);
        const rw = Math.max(5, p1.x - p0.x), rh = Math.max(5, p1.y - p0.y);
        ctx.fillStyle = "rgba(59,130,246,0.45)";
        ctx.strokeStyle = i === selIdx ? "#f59e0b" : "#93c5fd";
        ctx.lineWidth = i === selIdx ? 2.2 : 1.4;
        ctx.fillRect(p0.x, p0.y, rw, rh);
        ctx.strokeRect(p0.x, p0.y, rw, rh);
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y); ctx.lineTo(p0.x + rw, p0.y + rh);
        ctx.moveTo(p0.x + rw, p0.y); ctx.lineTo(p0.x, p0.y + rh);
        ctx.stroke();
      }

      // Layer pass E: MEP Ducts, Cable Trays & Multi-Bend Swept Pipes
      for (let i = 0; i < elems.length; i++) {
        const e = elems[i];
        if (!e || (e.storey | 0) !== this.activeStorey) continue;
        const cls = e.cls | 0;
        if (cls !== 8 && cls !== 9 && cls !== 10) continue;
        if (e.sweptSpine && Array.isArray(e.sweptSpine.points) && e.sweptSpine.points.length >= 2) {
          const pts = e.sweptSpine.points;
          ctx.save();
          ctx.strokeStyle = i === selIdx ? "#f59e0b" : "#38bdf8";
          ctx.lineWidth = Math.max(3, (e.sweptSpine.radius || 0.12) * 2 * this.cam.ppm);
          ctx.lineCap = "round";
          ctx.lineJoin = "round";
          ctx.beginPath();
          for (let k = 0; k < pts.length; k++) {
            const sp = toS(pts[k][0], pts[k][2]);
            if (k === 0) ctx.moveTo(sp.x, sp.y);
            else ctx.lineTo(sp.x, sp.y);
          }
          ctx.stroke();
          // Elbow node dots
          ctx.fillStyle = "#e0f2fe";
          for (const p of pts) {
            const sp = toS(p[0], p[2]);
            ctx.beginPath(); ctx.arc(sp.x, sp.y, 2.8, 0, Math.PI * 2); ctx.fill();
          }
          ctx.restore();
        } else {
          const { min, max } = getElemBounds(e);
          const p0 = toS(min[0], min[2]), p1 = toS(max[0], max[2]);
          ctx.fillStyle = cls === 8 ? "rgba(14,165,233,0.28)" : (cls === 9 ? "rgba(239,68,68,0.34)" : "rgba(168,85,247,0.30)");
          ctx.strokeStyle = i === selIdx ? "#f59e0b" : (cls === 8 ? "#38bdf8" : (cls === 9 ? "#f87171" : "#c084fc"));
          ctx.lineWidth = i === selIdx ? 2 : 1.3;
          ctx.fillRect(p0.x, p0.y, Math.max(3, p1.x - p0.x), Math.max(3, p1.y - p0.y));
          ctx.strokeRect(p0.x, p0.y, Math.max(3, p1.x - p0.x), Math.max(3, p1.y - p0.y));
        }
      }

      // 4. Interactive Rubber-Band Previews
      if (this.dragStart && this.dragCurrent) {
        const a = toS(this.dragStart.x, this.dragStart.z);
        const b = toS(this.dragCurrent.x, this.dragCurrent.z);
        const lenM = Math.hypot(this.dragCurrent.x - this.dragStart.x, this.dragCurrent.z - this.dragStart.z);
        ctx.save();
        ctx.strokeStyle = "#38bdf8";
        ctx.fillStyle = "rgba(56,189,248,0.18)";
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 3]);
        if (this.tool === "slab") {
          ctx.fillRect(Math.min(a.x, b.x), Math.min(a.y, b.y), Math.abs(b.x - a.x), Math.abs(b.y - a.y));
          ctx.strokeRect(Math.min(a.x, b.x), Math.min(a.y, b.y), Math.abs(b.x - a.x), Math.abs(b.y - a.y));
        } else {
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
        ctx.setLineDash([]);
        // Live Length Readout Pill
        const mx = (a.x + b.x) * 0.5, my = (a.y + b.y) * 0.5 - 12;
        const lbl = this.tool === "slab"
          ? `${Math.abs(this.dragCurrent.x - this.dragStart.x).toFixed(2)} × ${Math.abs(this.dragCurrent.z - this.dragStart.z).toFixed(2)} m`
          : `${lenM.toFixed(2)} m`;
        const bw = lbl.length * 6.5 + 14;
        ctx.fillStyle = "rgba(10,16,28,0.92)";
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.2;
        ctx.fillRect(mx - bw * 0.5, my - 10, bw, 18);
        ctx.strokeRect(mx - bw * 0.5, my - 10, bw, 18);
        ctx.fillStyle = "#e0f2fe";
        ctx.font = "700 10px ui-monospace, monospace";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(lbl, mx, my - 1);
        ctx.restore();
      }

      // Multi-Bend Swept Pipe Draft Preview
      if (this.tool === "mep" && this.mepPolyPoints.length > 0) {
        ctx.save();
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 3;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        for (let k = 0; k < this.mepPolyPoints.length; k++) {
          const sp = toS(this.mepPolyPoints[k][0], this.mepPolyPoints[k][1]);
          if (k === 0) ctx.moveTo(sp.x, sp.y); else ctx.lineTo(sp.x, sp.y);
        }
        if (this.hoverSnap) {
          const hp = toS(this.hoverSnap.x, this.hoverSnap.z);
          ctx.lineTo(hp.x, hp.y);
        }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#f59e0b";
        for (const pt of this.mepPolyPoints) {
          const sp = toS(pt[0], pt[1]);
          ctx.beginPath(); ctx.arc(sp.x, sp.y, 4, 0, Math.PI * 2); ctx.fill();
        }
        ctx.restore();
      }

      // Hosted Door/Window Wall Hover Highlight
      if (this.hoverWall && (this.tool === "door" || this.tool === "window")) {
        const hp = toS(this.hoverWall.projX, this.hoverWall.projZ);
        ctx.save();
        ctx.strokeStyle = this.tool === "door" ? "#f59e0b" : "#38bdf8";
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(hp.x, hp.y, 8, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }

      // Magnetic Snap Indicator
      if (this.hoverSnap && this.hoverSnap.snappedTo) {
        const sp = toS(this.hoverSnap.x, this.hoverSnap.z);
        const col = this.hoverSnap.kind === "wall_end" ? "#f59e0b"
          : (this.hoverSnap.kind === "grid_intersection" ? "#10b981" : "#38bdf8");
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(sp.x - 7, sp.y); ctx.lineTo(sp.x + 7, sp.y);
        ctx.moveTo(sp.x, sp.y - 7); ctx.lineTo(sp.x, sp.y + 7);
        ctx.stroke();
        ctx.beginPath(); ctx.arc(sp.x, sp.y, 5, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }

      ctx.restore();
    }
  }

  // =========================================================================
  // 5. Full ISO 10303-21 STEP `.ifc` (IFC4) Round-Trip Exporter (`exportIfcStep`)
  // =========================================================================

  /**
   * Exports Flint BIM elements into a standards-compliant ISO 10303-21 STEP `.ifc` (IFC4)
   * file preserving Project/Site/Building/Storey hierarchy, IFCMAPCONVERSION + IFCPROJECTEDCRS,
   * IFCEXTRUDEDAREASOLID, IFCSWEPTDISKSOLID, IFCOPENINGELEMENT + IFCRELVOIDSELEMENT +
   * IFCRELFILLSELEMENT, and IFCPROPERTYSET (FireRating, LoadBearing, EmbodiedCarbonKg, CostUSD, FamilyType).
   */
  function exportIfcStep(elems, opts = {}) {
    ensureIfcParserCompatibility();
    const list = Array.isArray(elems) ? elems : [];
    const modelName = escapeStepString(opts.modelName || "Flint Meridian HQ");
    const author = escapeStepString(opts.author || "Flint BIM Studio v6.0");
    const org = escapeStepString(opts.organization || "Flint Engine");
    const timestamp = (opts.timestamp || new Date().toISOString()).replace(/\.\d+Z$/, "");

    const crs = {
      epsg: opts.crs?.epsg || "EPSG:32610",
      name: opts.crs?.name || opts.crs?.epsg || "EPSG:32610",
      description: opts.crs?.description || "WGS 84 / UTM Zone 10N",
      geodeticDatum: opts.crs?.geodeticDatum || "WGS84",
      verticalDatum: opts.crs?.verticalDatum || "NAVD88",
      mapProjection: opts.crs?.mapProjection || "TransverseMercator",
      mapZone: opts.crs?.mapZone || "10N",
      eastings: Number.isFinite(opts.crs?.eastings) ? Number(opts.crs.eastings) : 542100.123,
      northings: Number.isFinite(opts.crs?.northings) ? Number(opts.crs.northings) : 4182400.456,
      orthogonalHeight: Number.isFinite(opts.crs?.orthogonalHeight)
        ? Number(opts.crs.orthogonalHeight)
        : (Number.isFinite(opts.crs?.elev) ? Number(opts.crs.elev) : 38.2),
      xAxisAbscissa: Number.isFinite(opts.crs?.xAxisAbscissa) ? Number(opts.crs.xAxisAbscissa) : 1.0,
      xAxisOrdinate: Number.isFinite(opts.crs?.xAxisOrdinate) ? Number(opts.crs.xAxisOrdinate) : 0.0,
      scale: Number.isFinite(opts.crs?.scale) && opts.crs.scale > 0 ? Number(opts.crs.scale) : 1.0,
    };

    const datum = opts.datumManager || new DatumManager(opts.levels ? { levels: opts.levels } : {});
    const familyMgr = opts.familyManager || null;

    const lines = [];
    let nextId = 10;
    const emit = (body) => {
      const id = nextId++;
      lines.push(`#${id}=${body};`);
      return id;
    };
    const fmt = (n) => {
      const v = Number.isFinite(n) ? n : 0;
      const clean = Math.abs(v) < 1e-7 ? 0 : v;
      return clean.toFixed(4);
    };

    // Coordinate conversion: Flint Y-up (x, y, z) -> IFC Z-up (ix, iy, iz) = (x, -z, y)
    const addPt = (ix, iy, iz) => emit(`IFCCARTESIANPOINT((${fmt(ix)},${fmt(iy)},${fmt(iz)}))`);
    const addDir = (dx, dy, dz) => emit(`IFCDIRECTION((${fmt(dx)},${fmt(dy)},${fmt(dz)}))`);
    const addAxis3D = (ix, iy, iz, ax = null, rx = null) => {
      const p = addPt(ix, iy, iz);
      const a = ax ? `#${addDir(ax[0], ax[1], ax[2])}` : "$";
      const r = rx ? `#${addDir(rx[0], rx[1], rx[2])}` : "$";
      return emit(`IFCAXIS2PLACEMENT3D(#${p},${a},${r})`);
    };
    const addPlacement = (parentId, ix, iy, iz) => {
      const a3 = addAxis3D(ix, iy, iz);
      return emit(`IFCLOCALPLACEMENT(${parentId ? `#${parentId}` : "$"},#${a3})`);
    };

    // OwnerHistory + Units + Geometric Context + Georeferencing (IFCPROJECTEDCRS + IFCMAPCONVERSION)
    const person = emit(`IFCPERSON($,'Author','${author}',$,$,$,$,$)`);
    const orgEnt = emit(`IFCORGANIZATION($,'${org}',$,$,$)`);
    const pAndO = emit(`IFCPERSONANDORGANIZATION(#${person},#${orgEnt},$)`);
    const app = emit(`IFCAPPLICATION(#${orgEnt},'6.0','Flint BIM Studio','FlintBIM')`);
    const ownerHist = emit(`IFCOWNERHISTORY(#${pAndO},#${app},$,.ADDED.,$,$,$,${Math.floor(Date.now() / 1000)})`);

    const unitLen = emit("IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)");
    const unitArea = emit("IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.)");
    const unitVol = emit("IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.)");
    const unitAngle = emit("IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.)");
    const unitAssign = emit(`IFCUNITASSIGNMENT((#${unitLen},#${unitArea},#${unitVol},#${unitAngle}))`);

    const wcs = addAxis3D(0, 0, 0);
    const geomCtx = emit(`IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#${wcs},$)`);
    const bodySubCtx = emit(`IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,#${geomCtx},$,.MODEL_VIEW.,$)`);

    const epsgLabel = escapeStepString(crs.epsg);
    const projCrs = emit(
      `IFCPROJECTEDCRS('${epsgLabel}','${escapeStepString(crs.description)}','${escapeStepString(crs.geodeticDatum)}','${escapeStepString(crs.verticalDatum)}','${escapeStepString(crs.mapProjection)}','${escapeStepString(crs.mapZone)}',#${unitLen})`,
    );
    emit(
      `IFCMAPCONVERSION(#${geomCtx},#${projCrs},${crs.eastings.toFixed(4)},${crs.northings.toFixed(4)},${crs.orthogonalHeight.toFixed(4)},${crs.xAxisAbscissa.toFixed(6)},${crs.xAxisOrdinate.toFixed(6)},${crs.scale.toFixed(6)})`,
    );

    // Spatial Hierarchy: Project -> Site -> Building -> Storeys
    const projId = emit(`IFCPROJECT('${makeGlobalId(1)}',#${ownerHist},'${modelName}',$,$,$,$,(#${geomCtx}),#${unitAssign})`);
    const sitePl = addPlacement(0, 0, 0, 0);
    const siteId = emit(`IFCSITE('${makeGlobalId(2)}',#${ownerHist},'Flint Project Site',$,$,#${sitePl},$,$,.ELEMENT.,$,$,${crs.orthogonalHeight.toFixed(3)},$,$)`);
    const bldgPl = addPlacement(sitePl, 0, 0, 0);
    const bldgId = emit(`IFCBUILDING('${makeGlobalId(3)}',#${ownerHist},'${modelName}',$,$,#${bldgPl},$,$,.ELEMENT.,$,$,$)`);

    emit(`IFCRELAGGREGATES('${makeGlobalId(4)}',#${ownerHist},'ProjectToSite',$,#${projId},(#${siteId}))`);
    emit(`IFCRELAGGREGATES('${makeGlobalId(5)}',#${ownerHist},'SiteToBuilding',$,#${siteId},(#${bldgId}))`);

    // Determine all storeys needed (from datum levels + any element storey indices)
    const storeyMap = new Map(); // storeyIdx -> { level, entityId, placementId, elemEntityIds }
    const datumLevels = datum.getLevels();
    for (const lv of datumLevels) {
      const pl = addPlacement(bldgPl, 0, 0, lv.elevation);
      const stId = emit(
        `IFCBUILDINGSTOREY('${makeGlobalId(100 + lv.index)}',#${ownerHist},'${escapeStepString(lv.name)}',$,'${escapeStepString(lv.shortName || lv.id)}',#${pl},$,$,.ELEMENT.,${lv.elevation.toFixed(4)})`,
      );
      storeyMap.set(lv.index, { level: lv, entityId: stId, placementId: pl, elemEntityIds: [] });
    }
    for (const e of list) {
      const st = e ? (e.storey | 0) : 1;
      if (!storeyMap.has(st)) {
        const elev = st <= 0 ? -0.6 : (st - 1) * 3.8;
        const pl = addPlacement(bldgPl, 0, 0, elev);
        const stId = emit(
          `IFCBUILDINGSTOREY('${makeGlobalId(100 + st)}',#${ownerHist},'Level ${st}',$,'L${st}',#${pl},$,$,.ELEMENT.,${elev.toFixed(4)})`,
        );
        storeyMap.set(st, { level: { index: st, elevation: elev, name: `Level ${st}` }, entityId: stId, placementId: pl, elemEntityIds: [] });
      }
    }
    const allStoreyIds = Array.from(storeyMap.values()).map((s) => `#${s.entityId}`).join(",");
    emit(`IFCRELAGGREGATES('${makeGlobalId(6)}',#${ownerHist},'BuildingToStoreys',$,#${bldgId},(${allStoreyIds}))`);

    // Reusable extrusion direction & local origin
    const dirZ = addDir(0, 0, 1);
    const originAxis = addAxis3D(0, 0, 0);

    const addBoxRep = (sx, sy, sz) => {
      const prof = emit(`IFCRECTANGLEPROFILEDEF(.AREA.,$,$,${fmt(Math.max(0.01, sx))},${fmt(Math.max(0.01, sy))})`);
      const solid = emit(`IFCEXTRUDEDAREASOLID(#${prof},#${originAxis},#${dirZ},${fmt(Math.max(0.01, sz))})`);
      const srep = emit(`IFCSHAPEREPRESENTATION(#${bodySubCtx},'Body','SweptSolid',(#${solid}))`);
      return emit(`IFCPRODUCTDEFINITIONSHAPE($,$,(#${srep}))`);
    };

    const addSweptRep = (ptsFlint, storeyElev, radius, innerRadius = 0) => {
      const pRefs = ptsFlint.map((p) => `#${addPt(p[0], -p[2], p[1] - storeyElev)}`).join(",");
      const poly = emit(`IFCPOLYLINE((${pRefs}))`);
      const rOut = Math.max(0.005, Number(radius) || 0.10);
      const inStr = innerRadius > 0 ? fmt(innerRadius) : "$";
      const sw = emit(`IFCSWEPTDISKSOLID(#${poly},${fmt(rOut)},${inStr},$,$)`);
      const srep = emit(`IFCSHAPEREPRESENTATION(#${bodySubCtx},'Body','AdvancedSweptSolid',(#${sw}))`);
      return emit(`IFCPRODUCTDEFINITIONSHAPE($,$,(#${srep}))`);
    };

    // Emit all building elements
    const elemIdxToEntityId = new Map();
    const elemEntityMeta = []; // { idx, elem, entityId, storeyRec }

    for (let i = 0; i < list.length; i++) {
      const e = list[i];
      if (!e) continue;
      const cls = clamp(e.cls | 0, 0, IFC4_ENTITY_BY_CLS.length - 1);
      const ifcEntName = IFC4_ENTITY_BY_CLS[cls] || "IFCWALLSTANDARDCASE";
      const stIdx = e.storey | 0;
      const stRec = storeyMap.get(stIdx) || storeyMap.get(1) || Array.from(storeyMap.values())[0];
      const stElev = stRec.level.elevation;

      const { min, max } = getElemBounds(e);
      const sx = Math.max(0.01, max[0] - min[0]); // Flint X -> IFC X
      const sy = Math.max(0.01, max[2] - min[2]); // Flint Z -> IFC Y span
      const sz = Math.max(0.01, max[1] - min[1]); // Flint Y -> IFC Z
      const cx = (min[0] + max[0]) * 0.5;
      const cz = (min[2] + max[2]) * 0.5;
      const baseY = min[1];

      let placeId, repId;
      const hasSwept = e.sweptSpine && Array.isArray(e.sweptSpine.points) && e.sweptSpine.points.length >= 2;
      if (hasSwept) {
        placeId = addPlacement(stRec.placementId, 0, 0, 0);
        repId = addSweptRep(e.sweptSpine.points, stElev, e.sweptSpine.radius, e.sweptSpine.innerRadius || 0);
      } else {
        // Place at (cx, -cz, baseY - stElev) in storey frame so ifcToFlint recovers exact [min, max]
        placeId = addPlacement(stRec.placementId, cx, -cz, baseY - stElev);
        repId = addBoxRep(sx, sy, sz);
      }

      const guid = escapeStepString(e.globalId || makeGlobalId(e.expressId || (1000 + i)));
      const nm = escapeStepString(e.name || `${IFC_DISPLAY_CLASSES[cls] || "Element"}_${e.expressId || (i + 1)}`);
      const famTypeId = e.typeId || familyMgr?.getInstanceBinding?.(i)?.typeId || "";
      const objType = famTypeId ? `'${escapeStepString(famTypeId)}'` : "$";

      let entityId;
      if (ifcEntName === "IFCDOOR" || ifcEntName === "IFCWINDOW") {
        const wSpan = Math.max(sx, sy);
        entityId = emit(`${ifcEntName}('${guid}',#${ownerHist},'${nm}',$,${objType},#${placeId},#${repId},$,${fmt(sz)},${fmt(wSpan)},$,$,$)`);
      } else if (ifcEntName === "IFCSLAB") {
        entityId = emit(`IFCSLAB('${guid}',#${ownerHist},'${nm}',$,${objType},#${placeId},#${repId},$,.FLOOR.)`);
      } else {
        entityId = emit(`${ifcEntName}('${guid}',#${ownerHist},'${nm}',$,${objType},#${placeId},#${repId},$,.NOTDEFINED.)`);
      }

      elemIdxToEntityId.set(i, entityId);
      stRec.elemEntityIds.push(entityId);
      elemEntityMeta.push({ idx: i, elem: e, entityId, storeyRec: stRec, famTypeId });
    }

    // Spatial Containment Relations (Storey -> Elements)
    for (const stRec of storeyMap.values()) {
      if (stRec.elemEntityIds.length === 0) continue;
      const refs = stRec.elemEntityIds.map((id) => `#${id}`).join(",");
      emit(`IFCRELCONTAINEDINSPATIALSTRUCTURE('${makeGlobalId(nextId)}',#${ownerHist},'StoreyContainment_${stRec.level.index}',$,(${refs}),#${stRec.entityId})`);
    }

    // Emit CSG Wall Openings (IFCOPENINGELEMENT + IFCRELVOIDSELEMENT + IFCRELFILLSELEMENT)
    for (const item of elemEntityMeta) {
      const { idx: wallIdx, elem: wall, entityId: wallEntId, storeyRec } = item;
      if (!Array.isArray(wall.openings) || wall.openings.length === 0) continue;

      const wb = getElemBounds(wall);
      const wdx = Math.max(0.02, wb.max[0] - wb.min[0]);
      const wdy = Math.max(0.10, wb.max[1] - wb.min[1]);
      const wdz = Math.max(0.02, wb.max[2] - wb.min[2]);
      const useX = wdx >= wdz;
      const uMin = useX ? wb.min[0] : wb.min[2];
      const uSpan = useX ? wdx : wdz;
      const stElev = storeyRec.level.elevation;

      for (let oi = 0; oi < wall.openings.length; oi++) {
        const op = wall.openings[oi];
        if (!op) continue;
        let ox0, oy0, oz0, ox1, oy1, oz1;
        if (Array.isArray(op.min) && Array.isArray(op.max)) {
          [ox0, oy0, oz0] = op.min;
          [ox1, oy1, oz1] = op.max;
        } else {
          oy0 = wb.min[1] + clamp(op.v0 || 0, 0, 1) * wdy;
          oy1 = wb.min[1] + clamp(op.v1 || 0.7, 0.01, 1) * wdy;
          const ou0 = uMin + clamp(op.u0 || 0.2, 0, 1) * uSpan;
          const ou1 = uMin + clamp(op.u1 || 0.5, 0.01, 1) * uSpan;
          if (useX) {
            ox0 = ou0; ox1 = ou1;
            oz0 = wb.min[2] - 0.12; oz1 = wb.max[2] + 0.12;
          } else {
            oz0 = ou0; oz1 = ou1;
            ox0 = wb.min[0] - 0.12; ox1 = wb.max[0] + 0.12;
          }
        }
        const osx = Math.max(0.05, Math.abs(ox1 - ox0));
        const osy = Math.max(0.05, Math.abs(oz1 - oz0));
        const osz = Math.max(0.05, Math.abs(oy1 - oy0));
        const ocx = (ox0 + ox1) * 0.5;
        const ocz = (oz0 + oz1) * 0.5;
        const oby = Math.min(oy0, oy1);

        const opl = addPlacement(storeyRec.placementId, ocx, -ocz, oby - stElev);
        const orep = addBoxRep(osx, osy, osz);
        const kindUpper = String(op.kind || "VOID").toUpperCase();
        const opGuid = escapeStepString(op.globalId || makeGlobalId(nextId));
        const opName = escapeStepString(op.name || `Opening_${wallIdx}_${oi + 1}`);
        const openEntId = emit(
          `IFCOPENINGELEMENT('${opGuid}',#${ownerHist},'${opName}',$,'${kindUpper}',#${opl},#${orep},$,.OPENING.)`,
        );
        emit(
          `IFCRELVOIDSELEMENT('${makeGlobalId(nextId)}',#${ownerHist},'Void_${opName}',$,#${wallEntId},#${openEntId})`,
        );

        // Link matching hosted Door or Window filler via IFCRELFILLSELEMENT
        for (const cand of elemEntityMeta) {
          const ce = cand.elem;
          if (!ce || (ce.cls !== 5 && ce.cls !== 6)) continue;
          const explicitMatch = (ce.hostIdx === wallIdx && ce.openingIdx === oi)
            || (ce.hostExpressId && ce.hostExpressId === wall.expressId && ce.openingIdx === oi);
          let geomMatch = false;
          if (!explicitMatch) {
            const cb = getElemBounds(ce);
            const ccx = (cb.min[0] + cb.max[0]) * 0.5;
            const ccy = (cb.min[1] + cb.max[1]) * 0.5;
            const ccz = (cb.min[2] + cb.max[2]) * 0.5;
            geomMatch = ccx >= ox0 - 0.15 && ccx <= ox1 + 0.15
              && ccy >= oy0 - 0.15 && ccy <= oy1 + 0.15
              && ccz >= oz0 - 0.15 && ccz <= oz1 + 0.15;
          }
          if (explicitMatch || geomMatch) {
            emit(
              `IFCRELFILLSELEMENT('${makeGlobalId(nextId)}',#${ownerHist},'Fill_${opName}',$,#${openEntId},#${cand.entityId})`,
            );
            break;
          }
        }
      }
    }

    // Emit IFCPROPERTYSET per element (FireRating, LoadBearing, Flint_EmbodiedCarbonKg, Flint_CostUSD, Flint_FamilyType)
    for (const item of elemEntityMeta) {
      const { elem: e, entityId, famTypeId } = item;
      const q = (Number.isFinite(e.cost) && Number.isFinite(e.carbonKg)) ? e : recomputeElementQto(e);
      const fireVal = Number.isFinite(e.fire) ? (e.fire | 0) : 0;
      const loadBool = e.load ? ".T." : ".F.";
      const carbonKg = Number.isFinite(q.carbonKg) ? Number(q.carbonKg) : 0;
      const costUsd = Number.isFinite(q.cost) ? Number(q.cost) : 0;
      const typeLabel = escapeStepString(famTypeId || IFC_DISPLAY_CLASSES[e.cls | 0] || "Generic");

      const pFire = emit(`IFCPROPERTYSINGLEVALUE('FireRating',$,IFCLABEL('${fireVal} min'),$)`);
      const pLoad = emit(`IFCPROPERTYSINGLEVALUE('LoadBearing',$,IFCBOOLEAN(${loadBool}),$)`);
      const pCarb = emit(`IFCPROPERTYSINGLEVALUE('Flint_EmbodiedCarbonKg',$,IFCREAL(${carbonKg.toFixed(2)}),$)`);
      const pCost = emit(`IFCPROPERTYSINGLEVALUE('Flint_CostUSD',$,IFCREAL(${costUsd.toFixed(2)}),$)`);
      const pType = emit(`IFCPROPERTYSINGLEVALUE('Flint_FamilyType',$,IFCLABEL('${typeLabel}'),$)`);

      const psetId = emit(
        `IFCPROPERTYSET('${makeGlobalId(nextId)}',#${ownerHist},'Pset_FlintBIMCommon',$,(#${pFire},#${pLoad},#${pCarb},#${pCost},#${pType}))`,
      );
      emit(
        `IFCRELDEFINESBYPROPERTIES('${makeGlobalId(nextId)}',#${ownerHist},$,$,(#${entityId}),#${psetId})`,
      );
    }

    const header = [
      "ISO-10303-21;",
      "HEADER;",
      "FILE_DESCRIPTION(('ViewDefinition [ReferenceView_V1.2]'),'2;1');",
      `FILE_NAME('${modelName.replace(/\s+/g, "_")}.ifc','${timestamp}',('${author}'),('${org}'),'Flint BIM Studio v6.0 STEP Exporter','Flint BIM Studio','');`,
      "FILE_SCHEMA(('IFC4'));",
      "ENDSEC;",
      "DATA;",
    ];

    return [...header, ...lines, "ENDSEC;", "END-ISO-10303-21;"].join("\n");
  }

  // =========================================================================
  // 6. Convenience Session Factory & Public Module Export
  // =========================================================================

  function createAuthorSession(opts = {}) {
    const familyManager = new FamilyTypeManager(opts.catalog || FAMILY_CATALOG);
    const datumManager = new DatumManager(opts.datums || {});
    return {
      familyManager,
      datumManager,
      createPlanEditor: (planOpts = {}) => new PlanEditor2D({
        datumManager,
        familyManager,
        ...planOpts,
      }),
      placeHostedOpeningOnWall: (wall, pt, typeOrId, o = {}) =>
        placeHostedOpeningOnWall(wall, pt, typeOrId, { familyManager, ...o }),
      createElementFromFamily: (typeOrId, geom, o = {}) =>
        createElementFromFamily(typeOrId, geom, { familyManager, datumManager, ...o }),
      exportIfcStep: (elems, o = {}) =>
        exportIfcStep(elems, { familyManager, datumManager, ...o }),
    };
  }

  root.FlintBimAuthor = {
    FAMILY_CATALOG,
    FAMILY_LIST,
    FAMILY_CATEGORIES,
    IFC4_ENTITY_BY_CLS,
    FamilyTypeManager,
    DatumManager,
    PlanEditor2D,
    placeHostedOpeningOnWall,
    createElementFromFamily,
    buildSweptSpine,
    exportIfcStep,
    createAuthorSession,
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
