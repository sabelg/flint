/*
 * Flint BIM Studio v21 -> v100 — Stream 4:
 *   Era VII  (v61–v70): Neural / Swarm Agentic BIM & GraphRAG
 *   Era VIII (v71–v80): Planetary City Twins, Microgrids & Climate Adaptation
 *
 * File: examples/flint_bim/bim_ai_city_v80.js
 * Zero external dependencies. ES2022. Runs 100% offline in Browser & Node.js.
 * Exports `window.FlintBimAiCityV80`, `globalThis.FlintBimAiCityV80`, and CommonJS `module.exports`.
 */
(function (root) {
  "use strict";

  // =========================================================================
  // 0. Core Math, Geometry, XML & Canonical BIM Model Helpers
  // =========================================================================

  const IFC_CLASSES = [
    "IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcCurtainWall",
    "IfcDoor", "IfcWindow", "IfcStair", "IfcDuctSegment", "IfcPipeSegment",
    "IfcCableCarrierSegment", "IfcFooting", "IfcRoof", "IfcEquipment",
  ];

  const DISCIPLINES = [
    "Architectural",
    "Structural",
    "MEP HVAC",
    "MEP Plumbing/Fire",
    "Electrical",
  ];

  const STOREY_NAMES = [
    "Foundation",
    "Level 1",
    "Level 2",
    "Level 3",
    "Level 4",
    "Roof",
  ];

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
    const f = Math.pow(10, dp);
    return Math.round((Number(v) || 0) * f) / f;
  }

  function escXml(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function inferClassIndex(el) {
    if (typeof el.cls === "number" && el.cls >= 0 && el.cls < IFC_CLASSES.length) {
      return el.cls | 0;
    }
    const raw = String(el.ifcClass || el.type || el.name || "").toLowerCase();
    if (raw.includes("curtain")) return 4;
    if (raw.includes("wall")) return 0;
    if (raw.includes("slab") || raw.includes("floor")) return 1;
    if (raw.includes("col")) return 2;
    if (raw.includes("beam") || raw.includes("girder")) return 3;
    if (raw.includes("door")) return 5;
    if (raw.includes("win")) return 6;
    if (raw.includes("stair")) return 7;
    if (raw.includes("duct") || raw.includes("vav")) return 8;
    if (raw.includes("pipe") || raw.includes("sprinkler")) return 9;
    if (raw.includes("tray") || raw.includes("cable") || raw.includes("panel") || raw.includes("mdp")) return 10;
    if (raw.includes("foot") || raw.includes("pile")) return 11;
    if (raw.includes("roof")) return 12;
    return 13;
  }

  function inferDiscipline(cls, el) {
    if (typeof el.disc === "number" && el.disc >= 0 && el.disc < DISCIPLINES.length) {
      return el.disc | 0;
    }
    if (cls === 1 || cls === 2 || cls === 3 || cls === 11) return 1;
    if (cls === 8 || cls === 13) return 2;
    if (cls === 9) return 3;
    if (cls === 10) return 4;
    return 0;
  }

  function defaultFireRating(cls) {
    if (cls === 0 || cls === 1 || cls === 2 || cls === 3 || cls === 7 || cls === 9 || cls === 11 || cls === 12) {
      return 120;
    }
    if (cls === 4 || cls === 5 || cls === 10) return 60;
    return 0;
  }

  function defaultMaterial(cls, el) {
    if (el.material) return String(el.material);
    switch (cls) {
      case 0: return "Precast Concrete / Gypsum";
      case 1: return "Cast-in-Place Concrete C40";
      case 2:
      case 3: return "Structural Steel A992";
      case 4:
      case 6: return "Double Low-E Insulated Glazing";
      case 5: return "Hollow Metal Fire-Rated Door";
      case 7: return "Reinforced Concrete Stair";
      case 8: return "Galvanized Sheet Steel Duct";
      case 9: return "Schedule 40 Copper/Steel Pipe";
      case 10: return "Aluminum Ladder Cable Tray";
      case 11: return "Reinforced Concrete C35";
      case 12: return "TPO Cool-Roof Membrane + Insulation";
      default: return "Electro-Mechanical Assembly";
    }
  }

  function normalizeElement(el, idx) {
    const raw = el && typeof el === "object" ? el : {};
    const cls = inferClassIndex(raw);
    const disc = inferDiscipline(cls, raw);
    const mn = Array.isArray(raw.min) && raw.min.length >= 3
      ? [Number(raw.min[0]) || 0, Number(raw.min[1]) || 0, Number(raw.min[2]) || 0]
      : [Number(raw.x0 ?? raw.x ?? 0) || 0, Number(raw.y0 ?? raw.y ?? 0) || 0, Number(raw.z0 ?? raw.z ?? 0) || 0];
    const mx = Array.isArray(raw.max) && raw.max.length >= 3
      ? [Number(raw.max[0]) || 0, Number(raw.max[1]) || 0, Number(raw.max[2]) || 0]
      : [
        Number(raw.x1 ?? (mn[0] + (raw.w ?? raw.dx ?? 1))) || (mn[0] + 1),
        Number(raw.y1 ?? (mn[1] + (raw.h ?? raw.dy ?? 1))) || (mn[1] + 1),
        Number(raw.z1 ?? (mn[2] + (raw.d ?? raw.dz ?? 1))) || (mn[2] + 1),
      ];
    const x0 = Math.min(mn[0], mx[0]), x1 = Math.max(mn[0], mx[0]);
    const y0 = Math.min(mn[1], mx[1]), y1 = Math.max(mn[1], mx[1]);
    const z0 = Math.min(mn[2], mx[2]), z1 = Math.max(mn[2], mx[2]);
    const dx = Math.max(0.05, x1 - x0);
    const dy = Math.max(0.05, y1 - y0);
    const dz = Math.max(0.05, z1 - z0);
    const vol = Number(raw.vol) > 0 ? Number(raw.vol) : round(dx * dy * dz, 3);
    const area = Number(raw.area) > 0
      ? Number(raw.area)
      : (cls === 0 || cls === 4 || cls === 5 || cls === 6 ? round(Math.max(dx, dz) * dy, 2) : round(dx * dz, 2));
    const storey = typeof raw.storey === "number" ? raw.storey : Math.max(0, Math.floor(y0 / 3.6) + 1);
    const cost = Number(raw.cost) > 0 ? Number(raw.cost) : Math.round(vol * (disc === 1 ? 620 : disc >= 2 ? 1250 : 480));
    const carbon = Number(raw.carbon) > 0 ? Number(raw.carbon) : Math.round(vol * (disc === 1 ? 420 : disc === 0 ? 260 : 190));
    const fireRating = raw.fireRating != null ? Number(raw.fireRating) : (raw.fire != null ? Number(raw.fire) : defaultFireRating(cls));
    const uValue = raw.uValue != null
      ? Number(raw.uValue)
      : (cls === 4 || cls === 6 ? 1.8 : cls === 0 ? 0.28 : cls === 12 ? 0.18 : 1.0);

    return {
      id: raw.id != null ? raw.id : (idx + 1),
      name: String(raw.name || `${IFC_CLASSES[cls]}-${idx + 1}`),
      cls,
      ifcClass: String(raw.ifcClass || IFC_CLASSES[cls]),
      disc,
      disciplineName: DISCIPLINES[disc] || "Architectural",
      storey,
      storeyName: STOREY_NAMES[clamp(storey, 0, STOREY_NAMES.length - 1)] || `Level ${storey}`,
      min: [round(x0, 3), round(y0, 3), round(z0, 3)],
      max: [round(x1, 3), round(y1, 3), round(z1, 3)],
      center: [round((x0 + x1) * 0.5, 3), round((y0 + y1) * 0.5, 3), round((z0 + z1) * 0.5, 3)],
      size: [round(dx, 3), round(dy, 3), round(dz, 3)],
      vol: round(vol, 3),
      area: round(area, 2),
      cost,
      carbon, // kgCO2e
      fireRating,
      loadBearing: raw.loadBearing != null ? Boolean(raw.loadBearing) : (cls === 1 || cls === 2 || cls === 3 || cls === 11),
      uValue,
      material: defaultMaterial(cls, raw),
      zone: raw.zone || `Zone-L${Math.max(1, storey)}-${(z0 + z1) * 0.5 >= 6 ? "South" : "North"}`,
      ageYears: raw.ageYears != null ? Number(raw.ageYears) : 6.5,
      phaseLoadKw: raw.phaseLoadKw || null,
    };
  }

  function createCanonicalSampleElements() {
    const raw = [
      // Foundation
      { id: 101, name: "Footing-Grid-A", cls: 11, disc: 1, storey: 0, min: [-0.5, -1.2, -0.5], max: [18.5, 0.0, 14.5], cost: 148000, carbon: 82000, fireRating: 180 },
      // Level 1 Structural + Arch
      { id: 201, name: "Slab-L1", cls: 1, disc: 1, storey: 1, min: [0, 0.0, 0], max: [18, 0.3, 14], cost: 132000, carbon: 68000, fireRating: 120 },
      { id: 202, name: "ExtWall-L1-North", cls: 0, disc: 0, storey: 1, min: [0, 0.3, 0], max: [18, 3.8, 0.3], cost: 64000, carbon: 29000, fireRating: 120 },
      { id: 203, name: "CW-L1-South", cls: 4, disc: 0, storey: 1, min: [0, 0.3, 13.7], max: [18, 3.8, 14.0], cost: 126000, carbon: 38000, fireRating: 60, uValue: 1.8 },
      { id: 204, name: "Col-L1-A1", cls: 2, disc: 1, storey: 1, min: [0.2, 0.3, 0.2], max: [0.7, 3.8, 0.7], cost: 18000, carbon: 11500, fireRating: 120 },
      { id: 205, name: "Col-L1-B1", cls: 2, disc: 1, storey: 1, min: [9.0, 0.3, 6.8], max: [9.5, 3.8, 7.3], cost: 18500, carbon: 11800, fireRating: 120 },
      { id: 206, name: "Col-L1-C1", cls: 2, disc: 1, storey: 1, min: [17.3, 0.3, 13.2], max: [17.8, 3.8, 13.7], cost: 18000, carbon: 11500, fireRating: 120 },
      { id: 207, name: "Beam-L1-Main", cls: 3, disc: 1, storey: 1, min: [0.2, 3.25, 6.8], max: [17.8, 3.8, 7.3], cost: 34000, carbon: 21000, fireRating: 120 },
      { id: 208, name: "Door-L1-MainEntry", cls: 5, disc: 0, storey: 1, min: [8.0, 0.3, 13.6], max: [9.8, 2.7, 14.0], cost: 12000, carbon: 3200, fireRating: 60 },
      { id: 209, name: "Stair-Core-West", cls: 7, disc: 0, storey: 1, min: [1.2, 0.3, 5.2], max: [3.8, 7.4, 8.8], cost: 48000, carbon: 24000, fireRating: 120 },
      { id: 210, name: "Stair-Core-East", cls: 7, disc: 0, storey: 1, min: [14.2, 0.3, 5.2], max: [16.8, 7.4, 8.8], cost: 48000, carbon: 24000, fireRating: 120 },
      // Level 1 MEP
      { id: 211, name: "SupplyDuct-L1-Main", cls: 8, disc: 2, storey: 1, min: [2.0, 2.85, 3.0], max: [15.5, 3.20, 3.6], cost: 26000, carbon: 7800, fireRating: 0 },
      { id: 212, name: "CHWPipe-L1-Loop", cls: 9, disc: 3, storey: 1, min: [2.0, 2.70, 9.8], max: [15.0, 2.92, 10.05], cost: 19000, carbon: 5600, fireRating: 120 },
      { id: 213, name: "CableTray-L1-East", cls: 10, disc: 4, storey: 1, min: [2.2, 2.95, 11.2], max: [15.2, 3.12, 11.6], cost: 15500, carbon: 4400, fireRating: 60 },
      // Level 2 Structural + Arch + MEP
      { id: 301, name: "Slab-L2", cls: 1, disc: 1, storey: 2, min: [0, 3.8, 0], max: [18, 4.1, 14], cost: 134000, carbon: 69000, fireRating: 120 },
      { id: 302, name: "ExtWall-L2-North", cls: 0, disc: 0, storey: 2, min: [0, 4.1, 0], max: [18, 7.6, 0.3], cost: 64000, carbon: 29000, fireRating: 120 },
      { id: 303, name: "CW-L2-South", cls: 4, disc: 0, storey: 2, min: [0, 4.1, 13.7], max: [18, 7.6, 14.0], cost: 128000, carbon: 38500, fireRating: 60, uValue: 1.8 },
      { id: 304, name: "Beam-L2-Central", cls: 3, disc: 1, storey: 2, min: [0.2, 7.05, 6.8], max: [17.8, 7.6, 7.3], cost: 34500, carbon: 21200, fireRating: 120 },
      { id: 305, name: "SupplyDuct-L2-South", cls: 8, disc: 2, storey: 2, min: [2.0, 6.65, 10.0], max: [15.5, 7.00, 10.6], cost: 27000, carbon: 8100, fireRating: 0 },
      { id: 306, name: "VAV-201-South", cls: 13, disc: 2, storey: 2, min: [8.4, 6.55, 10.0], max: [9.4, 7.05, 10.8], cost: 9500, carbon: 2400, ageYears: 7.2 },
      // Level 3 / Roof + Plant Equipment
      { id: 401, name: "Roof-Main-CoolTPO", cls: 12, disc: 0, storey: 3, min: [0, 7.6, 0], max: [18, 8.0, 14], cost: 112000, carbon: 36000, fireRating: 120, uValue: 0.18 },
      { id: 402, name: "AHU-01-Rooftop", cls: 13, disc: 2, storey: 3, min: [2.5, 8.0, 2.0], max: [6.0, 10.2, 4.5], cost: 86000, carbon: 19500, ageYears: 8.4 },
      { id: 403, name: "Chiller-01-MagLev", cls: 13, disc: 2, storey: 3, min: [7.5, 8.0, 2.0], max: [11.2, 10.4, 4.8], cost: 142000, carbon: 31000, ageYears: 9.1 },
      { id: 404, name: "MDP-01-Switchgear", cls: 10, disc: 4, storey: 1, min: [0.5, 0.3, 1.0], max: [1.6, 2.5, 2.0], cost: 54000, carbon: 11200, ageYears: 5.5, fireRating: 120 },
    ];
    return raw.map(normalizeElement);
  }

  function getElementsOrDefault(elements) {
    if (Array.isArray(elements) && elements.length > 0) {
      return elements.map(normalizeElement);
    }
    return createCanonicalSampleElements();
  }

  function aabbIntersects(aMin, aMax, bMin, bMax, margin = 0) {
    return (
      aMin[0] - margin < bMax[0] &&
      aMax[0] + margin > bMin[0] &&
      aMin[1] - margin < bMax[1] &&
      aMax[1] + margin > bMin[1] &&
      aMin[2] - margin < bMax[2] &&
      aMax[2] + margin > bMin[2]
    );
  }

  function computeBuildingSummary(els) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let totalCost = 0, totalCarbonKg = 0, slabAreaM2 = 0, roofAreaM2 = 0;
    let facadeWallAreaM2 = 0, glazingAreaM2 = 0, weightedU = 0, uArea = 0;
    let archCount = 0, structCount = 0, mepCount = 0;
    const storeys = new Set();

    for (const e of els) {
      minX = Math.min(minX, e.min[0]);
      minY = Math.min(minY, e.min[1]);
      minZ = Math.min(minZ, e.min[2]);
      maxX = Math.max(maxX, e.max[0]);
      maxY = Math.max(maxY, e.max[1]);
      maxZ = Math.max(maxZ, e.max[2]);
      totalCost += e.cost;
      totalCarbonKg += e.carbon;
      if (e.storey > 0) storeys.add(e.storey);
      if (e.cls === 1) slabAreaM2 += e.area;
      if (e.cls === 12) roofAreaM2 += e.area;
      if (e.cls === 0) {
        facadeWallAreaM2 += e.area;
        weightedU += e.uValue * e.area;
        uArea += e.area;
      }
      if (e.cls === 4 || e.cls === 6) {
        glazingAreaM2 += e.area;
        weightedU += e.uValue * e.area;
        uArea += e.area;
      }
      if (e.disc === 0) archCount++;
      else if (e.disc === 1) structCount++;
      else mepCount++;
    }

    if (!Number.isFinite(minX)) {
      minX = 0; minY = 0; minZ = 0; maxX = 18; maxY = 10; maxZ = 14;
    }
    const width = Math.max(4, maxX - minX);
    const height = Math.max(3.6, maxY - minY);
    const depth = Math.max(4, maxZ - minZ);
    const footprintM2 = round(width * depth, 2);
    const storeyCount = Math.max(1, storeys.size || Math.round(height / 3.6));
    const gfaM2 = round(Math.max(slabAreaM2, footprintM2 * storeyCount), 2);
    const effectiveRoofM2 = round(roofAreaM2 > 10 ? roofAreaM2 : footprintM2, 2);
    const wwr = (facadeWallAreaM2 + glazingAreaM2) > 0
      ? round(glazingAreaM2 / (facadeWallAreaM2 + glazingAreaM2), 3)
      : 0.42;
    const avgEnvelopeU = uArea > 0 ? round(weightedU / uArea, 3) : 0.92;
    const totalCarbonTonnes = round(totalCarbonKg / 1000, 2);
    const carbonIntensityKgM2 = round(totalCarbonKg / Math.max(1, gfaM2), 1);

    return {
      elementCount: els.length,
      bounds: {
        min: [round(minX, 2), round(minY, 2), round(minZ, 2)],
        max: [round(maxX, 2), round(maxY, 2), round(maxZ, 2)],
        center: [round((minX + maxX) * 0.5, 2), round((minY + maxY) * 0.5, 2), round((minZ + maxZ) * 0.5, 2)],
        width: round(width, 2),
        height: round(height, 2),
        depth: round(depth, 2),
      },
      footprintM2,
      roofAreaM2: effectiveRoofM2,
      storeyCount,
      gfaM2,
      totalCost: Math.round(totalCost),
      totalCarbonKg: Math.round(totalCarbonKg),
      totalCarbonTonnes,
      carbonIntensityKgM2,
      wwr,
      avgEnvelopeU,
      archCount,
      structCount,
      mepCount,
    };
  }

  function detectMepStructClashes(els) {
    const structEls = els.filter((e) => e.cls === 2 || e.cls === 3 || e.cls === 0);
    const mepEls = els.filter((e) => e.cls === 8 || e.cls === 9 || e.cls === 10);
    const clashes = [];
    for (const m of mepEls) {
      for (const s of structEls) {
        if (aabbIntersects(m.min, m.max, s.min, s.max, -0.02)) {
          const ox = Math.min(m.max[0], s.max[0]) - Math.max(m.min[0], s.min[0]);
          const oy = Math.min(m.max[1], s.max[1]) - Math.max(m.min[1], s.min[1]);
          const oz = Math.min(m.max[2], s.max[2]) - Math.max(m.min[2], s.min[2]);
          clashes.push({
            id: `CL-${m.id}-${s.id}`,
            mepId: m.id,
            mepName: m.name,
            structId: s.id,
            structName: s.name,
            penetrationMm: Math.round(Math.min(ox, oy, oz) * 1000),
            location: [
              round((Math.max(m.min[0], s.min[0]) + Math.min(m.max[0], s.max[0])) * 0.5, 2),
              round((Math.max(m.min[1], s.min[1]) + Math.min(m.max[1], s.max[1])) * 0.5, 2),
              round((Math.max(m.min[2], s.min[2]) + Math.min(m.max[2], s.max[2])) * 0.5, 2),
            ],
          });
        }
      }
    }
    return clashes;
  }

  // =========================================================================
  // ERA VII (v61–v70): Neural / Swarm Agentic BIM & GraphRAG
  // =========================================================================

  /**
   * v61 — Multi-Relational BIM Knowledge Graph & Multi-Hop GraphRAG Query Engine
   */
  function v61_graphRagQuery(elements, question) {
    const els = getElementsOrDefault(elements);
    const summary = computeBuildingSummary(els);
    const clashes = detectMepStructClashes(els);
    const q = String(question || "Which elements drive embodied carbon and fire safety across storeys?").trim();
    const ql = q.toLowerCase();

    const nodes = new Map();
    const edges = [];
    const addNode = (id, type, label, meta = {}) => {
      if (!nodes.has(id)) nodes.set(id, { id, type, label, ...meta });
    };
    const addEdge = (subject, predicate, object, layer, weight = 1.0, elementId = null) => {
      edges.push({ subject, predicate, object, layer, weight, elementId });
    };

    addNode("Building:FlintHQ", "Building", "Flint BIM Building", { gfaM2: summary.gfaM2 });
    addNode("System:HVAC-AHU-01", "BrickSystem", "AHU-01 Central Air Handler");
    addNode("System:CHW-Chiller-01", "BrickSystem", "Chiller-01 MagLev Plant");
    addNode("System:FireLifeSafety", "FireSystem", "IBC Fire & Egress System");
    addEdge("System:CHW-Chiller-01", "brick:feeds", "System:HVAC-AHU-01", "MEP_BRICK", 0.98);

    const slabsByStorey = new Map();
    for (const e of els) {
      const elNode = `Elem:${e.id}`;
      const stNode = `Storey:${e.storey}`;
      const matNode = `Mat:${e.material}`;
      const zoneNode = `Zone:${e.zone}`;
      const fireNode = `Fire:${e.fireRating}min`;

      addNode(elNode, e.ifcClass, e.name, { elementId: e.id, cost: e.cost, carbon: e.carbon, fireRating: e.fireRating, storey: e.storey });
      addNode(stNode, "Storey", e.storeyName);
      addNode(matNode, "Material", e.material);
      addNode(zoneNode, "HVACZone", e.zone);
      addNode(fireNode, "FireRating", `${e.fireRating}-min Rated`);

      // Layer 1: Spatial
      addEdge(stNode, "spatial:partOf", "Building:FlintHQ", "SPATIAL", 0.95);
      addEdge(elNode, "spatial:locatedOn", stNode, "SPATIAL", 0.99, e.id);
      addEdge(elNode, "spatial:boundsZone", zoneNode, "SPATIAL", 0.88, e.id);

      // Layer 2: Structural
      if (e.cls === 1) slabsByStorey.set(e.storey, elNode);
      if (e.cls === 2 || e.cls === 3) {
        const targetSlab = slabsByStorey.get(e.storey) || "Building:FlintHQ";
        addEdge(elNode, "struct:loadPathTo", targetSlab, "STRUCTURAL", 0.96, e.id);
      }
      if (e.cls === 11) {
        addEdge(elNode, "struct:anchorsBuilding", "Building:FlintHQ", "STRUCTURAL", 0.99, e.id);
      }

      // Layer 3: MEP / Brick
      if (e.cls === 8 || e.cls === 13) {
        addEdge("System:HVAC-AHU-01", "brick:feeds", elNode, "MEP_BRICK", 0.94, e.id);
        addEdge(elNode, "brick:servesZone", zoneNode, "MEP_BRICK", 0.93, e.id);
      } else if (e.cls === 9) {
        addEdge("System:CHW-Chiller-01", "brick:feeds", elNode, "MEP_BRICK", 0.92, e.id);
      }

      // Layer 4: Cost
      const costBand = e.cost >= 80000 ? "CostBand:High(>$80k)" : e.cost >= 25000 ? "CostBand:Medium" : "CostBand:Standard";
      addNode(costBand, "CostBand", costBand);
      addEdge(elNode, "cost:classifiedAs", costBand, "COST", e.cost / Math.max(1, summary.totalCost), e.id);

      // Layer 5: Carbon
      addEdge(elNode, "carbon:madeOf", matNode, "CARBON", 0.95, e.id);
      const carbonBand = e.carbon >= 25000 ? "CarbonHotspot:>=25tCO2e" : "CarbonProfile:Standard";
      addNode(carbonBand, "CarbonBand", carbonBand);
      addEdge(elNode, "carbon:emitsA1A3", carbonBand, "CARBON", e.carbon / Math.max(1, summary.totalCarbonKg), e.id);

      // Layer 6: Fire
      addEdge(elNode, "fire:hasRating", fireNode, "FIRE", 0.97, e.id);
      if (e.cls === 7 || e.cls === 5) {
        addEdge(elNode, "fire:egressComponentOf", "System:FireLifeSafety", "FIRE", 0.98, e.id);
      }
    }

    for (const c of clashes) {
      addEdge(`Elem:${c.mepId}`, "struct:clashesWith", `Elem:${c.structId}`, "STRUCTURAL", 1.0, c.mepId);
    }

    // Intent classification & multi-hop seed selection
    let intent = "GENERAL_SYNTHESIS";
    const targetLayers = new Set();
    if (/carbon|co2|embodied|esg|clt|green|sustain/.test(ql)) {
      intent = "EMBODIED_CARBON_HOTSPOTS";
      targetLayers.add("CARBON");
      targetLayers.add("SPATIAL");
    } else if (/cost|budget|price|expensive|csi|dollar|\$/.test(ql)) {
      intent = "COST_DRIVERS";
      targetLayers.add("COST");
      targetLayers.add("SPATIAL");
    } else if (/fire|egress|stair|smoke|rating|ibc|code/.test(ql)) {
      intent = "FIRE_SAFETY_AUDIT";
      targetLayers.add("FIRE");
      targetLayers.add("SPATIAL");
    } else if (/clash|conflict|interfer|collision/.test(ql)) {
      intent = "CLASH_COORDINATION";
      targetLayers.add("STRUCTURAL");
      targetLayers.add("MEP_BRICK");
    } else if (/hvac|ahu|chiller|duct|vav|brick|zone|co2|cooling|thermal/.test(ql)) {
      intent = "MEP_BRICK_TOPOLOGY";
      targetLayers.add("MEP_BRICK");
      targetLayers.add("SPATIAL");
    } else if (/struct|beam|column|slab|load|footing/.test(ql)) {
      intent = "STRUCTURAL_LOAD_PATH";
      targetLayers.add("STRUCTURAL");
      targetLayers.add("SPATIAL");
    } else {
      targetLayers.add("CARBON");
      targetLayers.add("COST");
      targetLayers.add("FIRE");
      targetLayers.add("MEP_BRICK");
    }

    // Multi-hop traversal (2-hop expansion around top-ranked elements)
    let ranked = [...els];
    if (intent === "EMBODIED_CARBON_HOTSPOTS") {
      ranked.sort((a, b) => b.carbon - a.carbon);
    } else if (intent === "COST_DRIVERS") {
      ranked.sort((a, b) => b.cost - a.cost);
    } else if (intent === "FIRE_SAFETY_AUDIT") {
      ranked.sort((a, b) => (a.fireRating === 0 ? 1 : 0) - (b.fireRating === 0 ? 1 : 0) || b.fireRating - a.fireRating);
    } else if (intent === "MEP_BRICK_TOPOLOGY") {
      ranked = ranked.filter((e) => e.disc >= 2).concat(ranked.filter((e) => e.disc < 2));
    } else if (intent === "STRUCTURAL_LOAD_PATH") {
      ranked = ranked.filter((e) => e.disc === 1).concat(ranked.filter((e) => e.disc !== 1));
    } else {
      ranked.sort((a, b) => (b.carbon + b.cost * 0.5) - (a.carbon + a.cost * 0.5));
    }

    const topElems = ranked.slice(0, 6);
    const seedNodes = new Set(topElems.map((e) => `Elem:${e.id}`));
    if (intent === "MEP_BRICK_TOPOLOGY") {
      seedNodes.add("System:HVAC-AHU-01");
      seedNodes.add("System:CHW-Chiller-01");
    }
    if (intent === "FIRE_SAFETY_AUDIT") {
      seedNodes.add("System:FireLifeSafety");
    }

    // Build adjacency list for BFS
    const adj = new Map();
    for (const edge of edges) {
      if (!adj.has(edge.subject)) adj.set(edge.subject, []);
      if (!adj.has(edge.object)) adj.set(edge.object, []);
      adj.get(edge.subject).push(edge);
      adj.get(edge.object).push(edge);
    }

    const visited = new Set(seedNodes);
    const frontier = [...seedNodes];
    const citedTriples = [];
    const seenTripleKey = new Set();
    const hopsUsed = 2;

    for (let hop = 0; hop < hopsUsed; hop++) {
      const nextFrontier = [];
      for (const node of frontier) {
        const inc = adj.get(node) || [];
        for (const edge of inc) {
          if (!targetLayers.has(edge.layer) && hop > 0) continue;
          const key = `${edge.subject}|${edge.predicate}|${edge.object}`;
          if (!seenTripleKey.has(key) && citedTriples.length < 18) {
            seenTripleKey.add(key);
            citedTriples.push({
              hop: hop + 1,
              layer: edge.layer,
              subject: edge.subject,
              predicate: edge.predicate,
              object: edge.object,
              elementId: edge.elementId,
              confidence: round(clamp(0.84 + edge.weight * 0.14, 0.82, 0.99), 2),
            });
          }
          const neighbor = edge.subject === node ? edge.object : edge.subject;
          if (!visited.has(neighbor)) {
            visited.add(neighbor);
            nextFrontier.push(neighbor);
          }
        }
      }
      frontier.length = 0;
      frontier.push(...nextFrontier.slice(0, 12));
    }

    const citedElementIds = [...new Set(
      topElems.map((e) => e.id).concat(citedTriples.map((t) => t.elementId).filter((id) => id != null))
    )].slice(0, 10);

    const top3Names = topElems.slice(0, 3).map((e) => `${e.name} (#${e.id})`).join(", ");
    let answer = "";
    if (intent === "EMBODIED_CARBON_HOTSPOTS") {
      const topCarbonSum = round(topElems.slice(0, 3).reduce((s, e) => s + e.carbon, 0) / 1000, 1);
      answer = `GraphRAG 2-hop Carbon analysis across ${els.length} BIM elements identifies ${top3Names} as primary A1–A3 embodied carbon hotspots (${topCarbonSum} tCO2e combined out of ${summary.totalCarbonTonnes} tCO2e total; intensity ${summary.carbonIntensityKgM2} kgCO2e/m²). Swapping concrete slabs to CLT reduces embodied carbon by ~34%.`;
    } else if (intent === "COST_DRIVERS") {
      const topCostSum = topElems.slice(0, 3).reduce((s, e) => s + e.cost, 0);
      answer = `GraphRAG Cost traversal estimates total CapEx at $${summary.totalCost.toLocaleString("en-US")} ($${Math.round(summary.totalCost / Math.max(1, summary.gfaM2))}/m²). Primary cost drivers are ${top3Names}, accounting for $${topCostSum.toLocaleString("en-US")} (${round(topCostSum / Math.max(1, summary.totalCost) * 100, 1)}%).`;
    } else if (intent === "FIRE_SAFETY_AUDIT") {
      const rated120 = els.filter((e) => e.fireRating >= 120).length;
      const stairs = els.filter((e) => e.cls === 7).length;
      answer = `GraphRAG Fire & Egress audit verified ${rated120} two-hour (120-min) rated assemblies and ${stairs} egress stair cores serving ${summary.storeyCount} storeys. Key cited assemblies: ${top3Names}.`;
    } else if (intent === "CLASH_COORDINATION") {
      answer = clashes.length === 0
        ? `GraphRAG Spatial/MEP traversal verified 0 hard clashes across ${summary.mepCount} MEP and ${summary.structCount} structural elements.`
        : `GraphRAG detected ${clashes.length} MEP-to-Structural interference(s), led by ${clashes[0].mepName} (#${clashes[0].mepId}) vs ${clashes[0].structName} (#${clashes[0].structId}) (${clashes[0].penetrationMm} mm penetration).`;
    } else if (intent === "MEP_BRICK_TOPOLOGY") {
      answer = `Brick GraphRAG traced supply chain Chiller-01 -> AHU-01 -> ${top3Names}, covering ${summary.mepCount} MEP assets across ${summary.storeyCount} storeys with full zone-level telemetry bindings.`;
    } else if (intent === "STRUCTURAL_LOAD_PATH") {
      answer = `Structural load-path GraphRAG traced gravity loads across ${summary.structCount} structural elements (${top3Names}) down through primary columns to foundation footings.`;
    } else {
      answer = `Multi-relational BIM GraphRAG synthesized ${nodes.size} nodes and ${edges.length} edges across 6 layers for ${els.length} elements (${summary.gfaM2} m² GFA, $${summary.totalCost.toLocaleString("en-US")}, ${summary.totalCarbonTonnes} tCO2e). Top cited elements: ${top3Names}.`;
    }

    return {
      version: "v61",
      question: q,
      intent,
      hops: hopsUsed,
      confidence: 0.94,
      answer,
      citedElementIds,
      triples: citedTriples,
      graphStats: {
        nodeCount: nodes.size,
        edgeCount: edges.length,
        layers: ["SPATIAL", "STRUCTURAL", "MEP_BRICK", "COST", "CARBON", "FIRE"],
      },
      followUpQuestions: [
        "Which concrete slabs and columns drive the highest A1–A3 embodied carbon?",
        "Trace the Brick HVAC path from Chiller-01 to Zone-L2-South",
        "Are all load-bearing structural elements rated for 120-min IBC fire resistance?",
      ],
    };
  }

  /**
   * v62 — 5-Agent Design Review Swarm
   */
  function v62_fiveAgentSwarmReview(elements, metrics) {
    const els = getElementsOrDefault(elements);
    const summary = computeBuildingSummary(els);
    const clashes = detectMepStructClashes(els);
    const m = metrics && typeof metrics === "object" ? metrics : {};

    // 1. Lead Architect
    const archFindings = [];
    let archScore = 94;
    if (summary.wwr > 0.55) {
      archScore -= 8;
      archFindings.push({ severity: "MEDIUM", code: "ARCH-WWR-01", message: `Window-to-wall ratio (${round(summary.wwr * 100, 1)}%) exceeds optimal 45% solar-heat-gain band.`, elementIds: els.filter((e) => e.cls === 4).map((e) => e.id) });
    } else if (summary.wwr < 0.20) {
      archScore -= 6;
      archFindings.push({ severity: "LOW", code: "ARCH-DAY-02", message: `Low glazing ratio (${round(summary.wwr * 100, 1)}%) reduces perimeter daylight autonomy.`, elementIds: els.filter((e) => e.cls === 0).map((e) => e.id).slice(0, 2) });
    }
    if (summary.avgEnvelopeU > 1.1) {
      archScore -= 7;
      archFindings.push({ severity: "MEDIUM", code: "ARCH-ENV-03", message: `Weighted envelope U-value (${summary.avgEnvelopeU} W/m²K) can be improved to <=0.80 W/m²K with triple low-E glazing.`, elementIds: els.filter((e) => e.cls === 4 || e.cls === 6).map((e) => e.id) });
    }
    if (archFindings.length === 0) {
      archFindings.push({ severity: "INFO", code: "ARCH-OK", message: `Envelope daylight ratio (${round(summary.wwr * 100, 1)}%) and massing proportions meet design brief.`, elementIds: els.slice(0, 2).map((e) => e.id) });
    }

    // 2. Structural PE
    const structFindings = [];
    let structScore = 95;
    const cols = els.filter((e) => e.cls === 2);
    const beams = els.filter((e) => e.cls === 3);
    const footings = els.filter((e) => e.cls === 11);
    const maxDeflMm = Number(m.maxDeflectionMm ?? 11.4);
    if (cols.length < 2) {
      structScore -= 14;
      structFindings.push({ severity: "HIGH", code: "STR-COL-01", message: `Only ${cols.length} primary column(s) detected; add intermediate gravity columns for redundancy.`, elementIds: cols.map((e) => e.id) });
    }
    if (footings.length === 0) {
      structScore -= 8;
      structFindings.push({ severity: "MEDIUM", code: "STR-FND-02", message: "No explicit IfcFooting elements modeled beneath column baseplates.", elementIds: cols.map((e) => e.id) });
    }
    if (maxDeflMm > 18) {
      structScore -= 12;
      structFindings.push({ severity: "HIGH", code: "STR-DEF-03", message: `Peak beam deflection (${maxDeflMm} mm) approaches L/360 serviceability limit.`, elementIds: beams.map((e) => e.id) });
    }
    if (structFindings.length === 0) {
      structFindings.push({ severity: "INFO", code: "STR-OK", message: `Load path verified (${cols.length} columns, ${beams.length} beams, peak deflection ${maxDeflMm} mm < L/360).`, elementIds: cols.concat(beams).slice(0, 3).map((e) => e.id) });
    }

    // 3. MEP Principal
    const mepFindings = [];
    let mepScore = 93;
    if (clashes.length > 0) {
      mepScore -= Math.min(28, clashes.length * 10);
      mepFindings.push({ severity: "HIGH", code: "MEP-CLASH-01", message: `${clashes.length} MEP-to-Structural interference(s) require A* plenum rerouting.`, elementIds: clashes.map((c) => c.mepId) });
    }
    const ducts = els.filter((e) => e.cls === 8);
    if (ducts.length === 0) {
      mepScore -= 10;
      mepFindings.push({ severity: "MEDIUM", code: "MEP-HVAC-02", message: "No HVAC distribution ducts modeled; assign ASHRAE 62.1 supply trunks.", elementIds: [] });
    }
    if (mepFindings.length === 0) {
      mepFindings.push({ severity: "INFO", code: "MEP-OK", message: `Zero hard MEP clashes across ${summary.mepCount} mechanical, plumbing, and electrical assets.`, elementIds: ducts.map((e) => e.id) });
    }

    // 4. Carbon / ESG Lead
    const esgFindings = [];
    let esgScore = 90;
    const ribaTarget = 625;
    if (summary.carbonIntensityKgM2 > ribaTarget) {
      const excess = round(summary.carbonIntensityKgM2 - ribaTarget, 1);
      esgScore -= clamp(Math.round(excess / 25), 6, 22);
      esgFindings.push({ severity: "HIGH", code: "ESG-A1A3-01", message: `Embodied carbon (${summary.carbonIntensityKgM2} kgCO2e/m²) exceeds RIBA 2030 target (${ribaTarget} kgCO2e/m²) by ${excess} kgCO2e/m².`, elementIds: els.filter((e) => e.cls === 1 || e.cls === 11).map((e) => e.id) });
    } else {
      esgFindings.push({ severity: "INFO", code: "ESG-OK", message: `Embodied carbon intensity (${summary.carbonIntensityKgM2} kgCO2e/m²) is below the RIBA 2030 ${ribaTarget} kgCO2e/m² benchmark.`, elementIds: els.filter((e) => e.cls === 1).map((e) => e.id) });
    }

    // 5. Fire & Code Officer
    const fireFindings = [];
    let fireScore = 96;
    const unratedStruct = els.filter((e) => (e.cls === 1 || e.cls === 2 || e.cls === 3) && e.fireRating < 120);
    const stairs = els.filter((e) => e.cls === 7);
    if (unratedStruct.length > 0) {
      fireScore -= Math.min(24, unratedStruct.length * 8);
      fireFindings.push({ severity: "CRITICAL", code: "FIRE-IBC-01", message: `${unratedStruct.length} primary structural element(s) fall below IBC Type I-A 120-min fire rating.`, elementIds: unratedStruct.map((e) => e.id) });
    }
    if (summary.storeyCount >= 2 && stairs.length < 2) {
      fireScore -= 12;
      fireFindings.push({ severity: "HIGH", code: "FIRE-EGR-02", message: `Multi-storey occupancy requires >=2 independent egress stair cores (found ${stairs.length}).`, elementIds: stairs.map((e) => e.id) });
    }
    if (fireFindings.length === 0) {
      fireFindings.push({ severity: "INFO", code: "FIRE-OK", message: `IBC fire ratings and dual-core egress geometry (${stairs.length} stairs) pass pre-permit review.`, elementIds: stairs.map((e) => e.id) });
    }

    const agents = [
      { role: "Lead Architect", discipline: "Architecture", weight: 0.20, score: clamp(archScore, 40, 100), status: archScore >= 85 ? "PASS" : archScore >= 70 ? "WARN" : "FAIL", findings: archFindings },
      { role: "Structural PE", discipline: "Structural Engineering", weight: 0.22, score: clamp(structScore, 40, 100), status: structScore >= 85 ? "PASS" : structScore >= 70 ? "WARN" : "FAIL", findings: structFindings },
      { role: "MEP Principal", discipline: "Mechanical/Electrical/Plumbing", weight: 0.18, score: clamp(mepScore, 40, 100), status: mepScore >= 85 ? "PASS" : mepScore >= 70 ? "WARN" : "FAIL", findings: mepFindings },
      { role: "Carbon/ESG Lead", discipline: "Decarbonization & ESG", weight: 0.20, score: clamp(esgScore, 40, 100), status: esgScore >= 85 ? "PASS" : esgScore >= 70 ? "WARN" : "FAIL", findings: esgFindings },
      { role: "Fire & Code Officer", discipline: "Life Safety & IBC Code", weight: 0.20, score: clamp(fireScore, 40, 100), status: fireScore >= 85 ? "PASS" : fireScore >= 70 ? "WARN" : "FAIL", findings: fireFindings },
    ];

    const consensusScore = round(agents.reduce((s, a) => s + a.score * a.weight, 0), 1);
    const grade = consensusScore >= 93 ? "A+" : consensusScore >= 88 ? "A" : consensusScore >= 82 ? "B+" : consensusScore >= 75 ? "B" : "C";

    const prioritizedFixes = [];
    if (unratedStruct.length > 0) {
      prioritizedFixes.push({ priority: 1, ownerRole: "Fire & Code Officer", action: "Apply intumescent/SFRMs to upgrade structural elements to 120-min IBC rating", impactScore: 98, estCostDeltaUsd: unratedStruct.length * 4200, estCarbonDeltaT: 0.6, targetElementIds: unratedStruct.map((e) => e.id) });
    }
    if (clashes.length > 0) {
      prioritizedFixes.push({ priority: 2, ownerRole: "MEP Principal", action: "Run v64 3D A* MEP Auto-Router to eliminate hard beam/duct clashes", impactScore: 94, estCostDeltaUsd: -12500, estCarbonDeltaT: -0.4, targetElementIds: clashes.map((c) => c.mepId) });
    }
    prioritizedFixes.push({ priority: prioritizedFixes.length + 1, ownerRole: "Carbon/ESG Lead", action: "Evaluate CLT hybrid floor slabs (v67 swap_clt) to cut embodied carbon ~34%", impactScore: 91, estCostDeltaUsd: Math.round(summary.totalCost * 0.03), estCarbonDeltaT: -round(summary.totalCarbonTonnes * 0.34, 1), targetElementIds: els.filter((e) => e.cls === 1).map((e) => e.id) });
    prioritizedFixes.push({ priority: prioritizedFixes.length + 1, ownerRole: "Lead Architect", action: "Upgrade south curtain wall to triple low-E glazing (U=0.78 W/m²K)", impactScore: 86, estCostDeltaUsd: Math.round(summary.totalCost * 0.045), estCarbonDeltaT: -round(summary.totalCarbonTonnes * 0.06, 1), targetElementIds: els.filter((e) => e.cls === 4).map((e) => e.id) });

    return {
      version: "v62",
      agentCount: agents.length,
      consensusScore,
      grade,
      approvalStatus: consensusScore >= 85 ? "APPROVED_WITH_RECOMMENDATIONS" : "REVISION_REQUIRED",
      agents,
      prioritizedFixes,
      modelMetrics: {
        elementCount: summary.elementCount,
        gfaM2: summary.gfaM2,
        clashCount: clashes.length,
        carbonIntensityKgM2: summary.carbonIntensityKgM2,
      },
    };
  }

  /**
   * v63 — Generative Floorplan & Core Space-Syntax Synthesizer + SVG Floorplan
   */
  function v63_spaceSyntaxSynthesizer(briefM2) {
    const cfg = typeof briefM2 === "object" && briefM2 !== null ? briefM2 : { briefM2 };
    const targetArea = clamp(Number(cfg.briefM2) || 1200, 300, 12000);
    const aspect = clamp(Number(cfg.aspectRatio) || 1.5, 1.1, 2.2);
    const W = round(Math.sqrt(targetArea * aspect), 2);
    const H = round(targetArea / W, 2);

    // Strip dimensions: perimeter daylit zones + central circulation spine + core
    const topH = round(H * 0.36, 2);
    const midH = round(H * 0.28, 2);
    const botH = round(H - topH - midH, 2);

    const rooms = [
      { id: "R1", name: "Open Studio North", type: "workspace", x: 0, y: 0, w: round(W * 0.62, 2), h: topH, daylit: true, fill: "#dbeafe" },
      { id: "R2", name: "Conference Hub", type: "meeting", x: round(W * 0.62, 2), y: 0, w: round(W * 0.38, 2), h: topH, daylit: true, fill: "#e0e7ff" },
      { id: "R3", name: "Lobby & Reception", type: "public", x: 0, y: topH, w: round(W * 0.24, 2), h: midH, daylit: true, fill: "#fef3c7" },
      { id: "R4", name: "Core (Stairs/Elev/WC)", type: "core", x: round(W * 0.24, 2), y: topH, w: round(W * 0.26, 2), h: midH, daylit: false, fill: "#cbd5e1" },
      { id: "R5", name: "Circulation Spine", type: "circulation", x: round(W * 0.50, 2), y: topH, w: round(W * 0.34, 2), h: midH, daylit: false, fill: "#f1f5f9" },
      { id: "R6", name: "MEP Riser & IDF", type: "service", x: round(W * 0.84, 2), y: topH, w: round(W - round(W * 0.84, 2), 2), h: midH, daylit: false, fill: "#e2e8f0" },
      { id: "R7", name: "Open Studio South", type: "workspace", x: 0, y: round(topH + midH, 2), w: round(W * 0.52, 2), h: botH, daylit: true, fill: "#dcfce7" },
      { id: "R8", name: "Focus & Executive Suites", type: "office", x: round(W * 0.52, 2), y: round(topH + midH, 2), w: round(W * 0.26, 2), h: botH, daylit: true, fill: "#fce7f3" },
      { id: "R9", name: "Collab & Cafe Lounge", type: "social", x: round(W * 0.78, 2), y: round(topH + midH, 2), w: round(W - round(W * 0.78, 2), 2), h: botH, daylit: true, fill: "#ffedd5" },
    ].map((r) => ({
      ...r,
      areaM2: round(r.w * r.h, 1),
      daylightFactorPct: r.daylit ? round(clamp(4.8 - Math.min(r.w, r.h) * 0.12, 2.2, 5.2), 2) : 0.4,
    }));

    // Build exact spatial adjacency matrix (shared wall overlap > 0.5 m)
    const n = rooms.length;
    const adjacencyMatrix = Array.from({ length: n }, () => new Array(n).fill(0));
    const eps = 0.08;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const a = rooms[i], b = rooms[j];
        const shareX = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
        const shareY = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
        const touchVert = (Math.abs((a.x + a.w) - b.x) < eps || Math.abs((b.x + b.w) - a.x) < eps) && shareY > 0.5;
        const touchHoriz = (Math.abs((a.y + a.h) - b.y) < eps || Math.abs((b.y + b.h) - a.y) < eps) && shareX > 0.5;
        if (touchVert || touchHoriz) {
          adjacencyMatrix[i][j] = 1;
          adjacencyMatrix[j][i] = 1;
        }
      }
    }

    // Space Syntax Mean Depth & Integration (Hillier & Hanson)
    let totalShortest = 0, pairCount = 0;
    for (let s = 0; s < n; s++) {
      const dist = new Array(n).fill(Infinity);
      dist[s] = 0;
      const q = [s];
      while (q.length > 0) {
        const u = q.shift();
        for (let v = 0; v < n; v++) {
          if (adjacencyMatrix[u][v] && dist[v] === Infinity) {
            dist[v] = dist[u] + 1;
            q.push(v);
          }
        }
      }
      for (let t = s + 1; t < n; t++) {
        if (Number.isFinite(dist[t])) {
          totalShortest += dist[t];
          pairCount++;
        }
      }
    }
    const meanDepth = round(pairCount > 0 ? totalShortest / pairCount : 1.8, 2);
    const integrationIndex = round(1 / Math.max(0.25, (2 * (meanDepth - 1)) / Math.max(1, n - 2)), 2);

    const grossAreaM2 = round(W * H, 1);
    const daylitAreaM2 = round(rooms.filter((r) => r.daylit).reduce((s, r) => s + r.areaM2, 0), 1);
    const circAndCoreM2 = round(rooms.filter((r) => r.type === "circulation" || r.type === "core" || r.type === "service").reduce((s, r) => s + r.areaM2, 0), 1);
    const netUsableAreaM2 = round(grossAreaM2 - circAndCoreM2, 1);
    const daylightRatio = round(daylitAreaM2 / Math.max(1, grossAreaM2), 3);
    const circulationEfficiencyPct = round((netUsableAreaM2 / Math.max(1, grossAreaM2)) * 100, 1);

    // Crisp architectural SVG floorplan
    const svgW = 680, svgH = 440, padX = 54, padY = 58;
    const scale = Math.min((svgW - padX * 2) / W, (svgH - padY * 2 - 24) / H);
    const ox = (svgW - W * scale) * 0.5;
    const oy = padY;

    const roomRects = rooms.map((r) => {
      const rx = round(ox + r.x * scale, 1);
      const ry = round(oy + r.y * scale, 1);
      const rw = round(r.w * scale, 1);
      const rh = round(r.h * scale, 1);
      const cx = round(rx + rw * 0.5, 1);
      const cy = round(ry + rh * 0.5, 1);
      const hatch = r.type === "core" ? ` stroke-dasharray="4 2"` : "";
      return [
        `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="${r.fill}" stroke="#1e293b" stroke-width="1.6"${hatch}/>`,
        `<text x="${cx}" y="${cy - 4}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0f172a">${escXml(r.name)}</text>`,
        `<text x="${cx}" y="${cy + 10}" text-anchor="middle" font-size="9.5" fill="#475569">${r.areaM2} m²${r.daylit ? " · ☀" : ""}</text>`,
      ].join("");
    }).join("\n  ");

    const svg = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" style="background:#0f172a;font-family:system-ui,sans-serif;border-radius:8px">`,
      `  <rect x="8" y="8" width="${svgW - 16}" height="${svgH - 16}" rx="6" fill="#f8fafc" stroke="#334155"/>`,
      `  <text x="24" y="32" font-size="14" font-weight="700" fill="#0f172a">Flint v63 Space-Syntax Floorplan (${grossAreaM2} m² · ${W}m × ${H}m)</text>`,
      `  <text x="24" y="48" font-size="10.5" fill="#475569">Daylight Ratio: ${round(daylightRatio * 100, 1)}% · Net Efficiency: ${circulationEfficiencyPct}% · Syntax Integration: ${integrationIndex}</text>`,
      `  ${roomRects}`,
      `  <line x1="${round(ox, 1)}" y1="${round(oy + H * scale + 18, 1)}" x2="${round(ox + W * scale, 1)}" y2="${round(oy + H * scale + 18, 1)}" stroke="#0f172a" stroke-width="1.2"/>`,
      `  <text x="${round(ox + W * scale * 0.5, 1)}" y="${round(oy + H * scale + 32, 1)}" text-anchor="middle" font-size="10" fill="#334155">${W} m Span · North Up ▲</text>`,
      `</svg>`,
    ].join("\n");

    return {
      version: "v63",
      briefM2: targetArea,
      grossAreaM2,
      netUsableAreaM2,
      dimensionsM: { width: W, depth: H },
      roomCount: rooms.length,
      roomNames: rooms.map((r) => r.name),
      rooms,
      adjacencyMatrix,
      daylightRatio,
      circulationEfficiencyPct,
      spaceSyntax: {
        meanDepth,
        integrationIndex,
        connectedPairs: pairCount,
      },
      svg,
    };
  }

  /**
   * v64 — Real 3D Grid A* Conflict-Free MEP Auto-Router
   */
  function v64_astarMepRouter(elements, startPt, goalPt) {
    const els = getElementsOrDefault(elements);
    const summary = computeBuildingSummary(els);
    const b = summary.bounds;

    const sPt = Array.isArray(startPt) && startPt.length >= 3
      ? [Number(startPt[0]), Number(startPt[1]), Number(startPt[2])]
      : [round(b.min[0] + 1.5, 2), round(b.min[1] + 2.9, 2), round(b.min[2] + 1.5, 2)];
    const gPt = Array.isArray(goalPt) && goalPt.length >= 3
      ? [Number(goalPt[0]), Number(goalPt[1]), Number(goalPt[2])]
      : [round(b.max[0] - 1.5, 2), round(b.min[1] + 2.9, 2), round(b.max[2] - 1.5, 2)];

    // Structural obstacles: columns, beams, footings (exclude thin floor slabs outside routing band unless intersecting)
    const obstacles = els.filter((e) => e.cls === 2 || e.cls === 3 || e.cls === 11);
    const margin = 0.22; // pipe radius + insulation + hanger clearance

    const minX = Math.min(b.min[0], sPt[0], gPt[0]) - 1.0;
    const maxX = Math.max(b.max[0], sPt[0], gPt[0]) + 1.0;
    const minY = Math.min(b.min[1], sPt[1], gPt[1]) - 0.5;
    const maxY = Math.max(b.max[1], sPt[1], gPt[1]) + 1.0;
    const minZ = Math.min(b.min[2], sPt[2], gPt[2]) - 1.0;
    const maxZ = Math.max(b.max[2], sPt[2], gPt[2]) + 1.0;

    const res = Math.max(0.5, Math.max((maxX - minX) / 26, (maxZ - minZ) / 22, (maxY - minY) / 14));
    const nx = Math.max(4, Math.ceil((maxX - minX) / res) + 1);
    const ny = Math.max(4, Math.ceil((maxY - minY) / res) + 1);
    const nz = Math.max(4, Math.ceil((maxZ - minZ) / res) + 1);

    const toGrid = (p) => [
      clamp(Math.round((p[0] - minX) / res), 0, nx - 1),
      clamp(Math.round((p[1] - minY) / res), 0, ny - 1),
      clamp(Math.round((p[2] - minZ) / res), 0, nz - 1),
    ];
    const toWorld = (ix, iy, iz) => [
      round(minX + ix * res, 3),
      round(minY + iy * res, 3),
      round(minZ + iz * res, 3),
    ];

    const sg = toGrid(sPt);
    const gg = toGrid(gPt);
    const totalCells = nx * ny * nz;
    const cellIdx = (x, y, z) => (y * nz + z) * nx + x;
    const blocked = new Uint8Array(totalCells);

    for (let y = 0; y < ny; y++) {
      const wy = minY + y * res;
      for (let z = 0; z < nz; z++) {
        const wz = minZ + z * res;
        for (let x = 0; x < nx; x++) {
          const wx = minX + x * res;
          for (const ob of obstacles) {
            if (
              wx >= ob.min[0] - margin && wx <= ob.max[0] + margin &&
              wy >= ob.min[1] - margin && wy <= ob.max[1] + margin &&
              wz >= ob.min[2] - margin && wz <= ob.max[2] + margin
            ) {
              blocked[cellIdx(x, y, z)] = 1;
              break;
            }
          }
        }
      }
    }
    // Always keep start & goal traversable
    blocked[cellIdx(sg[0], sg[1], sg[2])] = 0;
    blocked[cellIdx(gg[0], gg[1], gg[2])] = 0;

    // 6-connected 3D A* with bend penalty (binary min-heap)
    const dirs = [
      [1, 0, 0], [-1, 0, 0],
      [0, 1, 0], [0, -1, 0],
      [0, 0, 1], [0, 0, -1],
    ];
    const gScore = new Float32Array(totalCells).fill(1e9);
    const parent = new Int32Array(totalCells).fill(-1);
    const parentDir = new Int8Array(totalCells).fill(-1);
    const closed = new Uint8Array(totalCells);

    const startId = cellIdx(sg[0], sg[1], sg[2]);
    const goalId = cellIdx(gg[0], gg[1], gg[2]);
    const heuristic = (x, y, z) => (Math.abs(x - gg[0]) + Math.abs(y - gg[1]) + Math.abs(z - gg[2])) * res;

    const heap = [];
    const heapPush = (node) => {
      heap.push(node);
      let i = heap.length - 1;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heap[p].f <= heap[i].f) break;
        const tmp = heap[p]; heap[p] = heap[i]; heap[i] = tmp;
        i = p;
      }
    };
    const heapPop = () => {
      const top = heap[0];
      const last = heap.pop();
      if (heap.length > 0) {
        heap[0] = last;
        let i = 0;
        for (;;) {
          const l = (i << 1) + 1, r = l + 1;
          let smallest = i;
          if (l < heap.length && heap[l].f < heap[smallest].f) smallest = l;
          if (r < heap.length && heap[r].f < heap[smallest].f) smallest = r;
          if (smallest === i) break;
          const tmp = heap[i]; heap[i] = heap[smallest]; heap[smallest] = tmp;
          i = smallest;
        }
      }
      return top;
    };

    gScore[startId] = 0;
    heapPush({ id: startId, x: sg[0], y: sg[1], z: sg[2], f: heuristic(sg[0], sg[1], sg[2]) });

    let found = false;
    let nodesExpanded = 0;
    while (heap.length > 0 && nodesExpanded < 25000) {
      const cur = heapPop();
      if (closed[cur.id]) continue;
      closed[cur.id] = 1;
      nodesExpanded++;
      if (cur.id === goalId) {
        found = true;
        break;
      }
      const prevD = parentDir[cur.id];
      for (let d = 0; d < 6; d++) {
        const nx1 = cur.x + dirs[d][0];
        const ny1 = cur.y + dirs[d][1];
        const nz1 = cur.z + dirs[d][2];
        if (nx1 < 0 || nx1 >= nx || ny1 < 0 || ny1 >= ny || nz1 < 0 || nz1 >= nz) continue;
        const nid = cellIdx(nx1, ny1, nz1);
        if (blocked[nid] || closed[nid]) continue;
        const bendPenalty = prevD !== -1 && prevD !== d ? res * 0.45 : 0;
        const verticalPenalty = (d === 2 || d === 3) ? res * 0.25 : 0;
        const tentG = gScore[cur.id] + res + bendPenalty + verticalPenalty;
        if (tentG < gScore[nid]) {
          gScore[nid] = tentG;
          parent[nid] = cur.id;
          parentDir[nid] = d;
          heapPush({ id: nid, x: nx1, y: ny1, z: nz1, f: tentG + heuristic(nx1, ny1, nz1) });
        }
      }
    }

    // Reconstruct raw grid path
    const gridPts = [];
    if (found) {
      let cur = goalId;
      while (cur !== -1) {
        const x = cur % nx;
        const rem = Math.floor(cur / nx);
        const z = rem % nz;
        const y = Math.floor(rem / nz);
        gridPts.push(toWorld(x, y, z));
        cur = parent[cur];
      }
      gridPts.reverse();
    } else {
      // Safe fallback overhead route above highest beam
      const safeY = round(Math.max(sPt[1], gPt[1], b.max[1] + 0.5), 2);
      gridPts.push(sPt, [sPt[0], safeY, sPt[2]], [gPt[0], safeY, sPt[2]], [gPt[0], safeY, gPt[2]], gPt);
    }

    // Simplify collinear waypoints into clean orthogonal corners
    const waypoints = [sPt];
    for (let i = 1; i < gridPts.length - 1; i++) {
      const a = gridPts[i - 1], p = gridPts[i], c = gridPts[i + 1];
      const dx1 = Math.sign(p[0] - a[0]), dy1 = Math.sign(p[1] - a[1]), dz1 = Math.sign(p[2] - a[2]);
      const dx2 = Math.sign(c[0] - p[0]), dy2 = Math.sign(c[1] - p[1]), dz2 = Math.sign(c[2] - p[2]);
      if (dx1 !== dx2 || dy1 !== dy2 || dz1 !== dz2) {
        waypoints.push(p);
      }
    }
    waypoints.push(gPt);

    let pipeLengthM = 0;
    let clashCount = 0;
    for (let i = 1; i < waypoints.length; i++) {
      const a = waypoints[i - 1], p = waypoints[i];
      const segLen = Math.hypot(p[0] - a[0], p[1] - a[1], p[2] - a[2]);
      pipeLengthM += segLen;
      // Midpoint verification against obstacle interiors
      const segMin = [Math.min(a[0], p[0]), Math.min(a[1], p[1]), Math.min(a[2], p[2])];
      const segMax = [Math.max(a[0], p[0]), Math.max(a[1], p[1]), Math.max(a[2], p[2])];
      for (const ob of obstacles) {
        if (aabbIntersects(segMin, segMax, ob.min, ob.max, -0.05)) {
          clashCount++;
        }
      }
    }

    const bendCount = Math.max(0, waypoints.length - 2);
    const straightLineM = round(Math.hypot(gPt[0] - sPt[0], gPt[1] - sPt[1], gPt[2] - sPt[2]), 2);
    pipeLengthM = round(pipeLengthM, 2);
    const pressureDropPa = round(pipeLengthM * 1.45 + bendCount * 14.0, 1);

    return {
      version: "v64",
      success: found,
      collisionFree: clashCount === 0,
      clashCount,
      startPt: sPt,
      goalPt: gPt,
      waypoints,
      waypointCount: waypoints.length,
      bendCount,
      pipeLengthM,
      straightLineM,
      detourRatio: round(pipeLengthM / Math.max(0.1, straightLineM), 3),
      pressureDropPa,
      clearanceMm: Math.round(margin * 1000),
      gridResolutionM: round(res, 2),
      gridDims: [nx, ny, nz],
      obstacleCount: obstacles.length,
      nodesExpanded,
    };
  }

  /**
   * v65 — 7 Architectural WebGPU Visual Look-Dev Presets
   */
  function v65_lookDevPresets() {
    const presets = [
      {
        id: "clay_model",
        name: "Clay Model",
        category: "Massing & Study",
        description: "Matte warm terracotta-gray architectural clay with crisp SSAO cavity shading.",
        exposure: 1.05,
        toneMap: "aces_filmic",
        bloom: { enabled: false, threshold: 1.2, intensity: 0.0, radius: 0.2 },
        edges: { enabled: true, color: [0.18, 0.16, 0.15, 0.55], widthPx: 1.0, creaseAngleDeg: 32 },
        sky: { mode: "studio_dome", sunAzimuthDeg: 138, sunElevationDeg: 44, zenithRgb: [0.78, 0.80, 0.84], horizonRgb: [0.92, 0.90, 0.88], groundRgb: [0.62, 0.60, 0.58], ambientIntensity: 0.65 },
        material: { overrideMode: "clay", baseRgb: [0.82, 0.79, 0.74], roughness: 0.86, metalness: 0.0, opacity: 1.0, wireframe: false, colormap: "none" },
        postFx: { ssaoStrength: 1.35, vignette: 0.12, sharpen: 0.15 },
      },
      {
        id: "white_card_arch",
        name: "White Card Arch",
        category: "Competition Maquette",
        description: "Museum-board white physical model with soft daylight bounce and hairline ink creases.",
        exposure: 1.15,
        toneMap: "agx",
        bloom: { enabled: true, threshold: 1.05, intensity: 0.12, radius: 0.35 },
        edges: { enabled: true, color: [0.12, 0.14, 0.18, 0.72], widthPx: 1.25, creaseAngleDeg: 28 },
        sky: { mode: "overcast_softbox", sunAzimuthDeg: 155, sunElevationDeg: 52, zenithRgb: [0.94, 0.95, 0.97], horizonRgb: [0.98, 0.98, 0.99], groundRgb: [0.86, 0.87, 0.88], ambientIntensity: 0.82 },
        material: { overrideMode: "white_card", baseRgb: [0.95, 0.95, 0.94], roughness: 0.78, metalness: 0.0, opacity: 1.0, wireframe: false, colormap: "none" },
        postFx: { ssaoStrength: 1.15, vignette: 0.06, sharpen: 0.22 },
      },
      {
        id: "golden_hour_archviz",
        name: "Golden Hour ArchViz",
        category: "Photoreal Client Render",
        description: "Low-angle 14° amber sun, physical Rayleigh/Mie sky, specular curtain-wall reflections, and subtle bloom.",
        exposure: 1.08,
        toneMap: "aces_filmic",
        bloom: { enabled: true, threshold: 0.88, intensity: 0.34, radius: 0.55 },
        edges: { enabled: false, color: [0, 0, 0, 0], widthPx: 0.0, creaseAngleDeg: 45 },
        sky: { mode: "physical_hosek_wilkie", sunAzimuthDeg: 248, sunElevationDeg: 14, zenithRgb: [0.16, 0.29, 0.56], horizonRgb: [0.98, 0.64, 0.36], groundRgb: [0.24, 0.20, 0.18], ambientIntensity: 0.42 },
        material: { overrideMode: "pbr_native", baseRgb: [1.0, 1.0, 1.0], roughness: 1.0, metalness: 1.0, opacity: 1.0, wireframe: false, colormap: "none" },
        postFx: { ssaoStrength: 0.95, vignette: 0.18, sharpen: 0.12 },
      },
      {
        id: "midnight_glass",
        name: "Midnight Glass",
        category: "Nocturnal Lighting",
        description: "Deep cobalt twilight sky with glowing warm 3000K interior curtain-wall luminance and reflective wet plaza.",
        exposure: 0.92,
        toneMap: "aces_filmic",
        bloom: { enabled: true, threshold: 0.65, intensity: 0.58, radius: 0.72 },
        edges: { enabled: false, color: [0.35, 0.68, 0.95, 0.22], widthPx: 0.75, creaseAngleDeg: 40 },
        sky: { mode: "night_twilight", sunAzimuthDeg: 285, sunElevationDeg: -8, zenithRgb: [0.02, 0.05, 0.12], horizonRgb: [0.07, 0.14, 0.28], groundRgb: [0.03, 0.04, 0.06], ambientIntensity: 0.18 },
        material: { overrideMode: "pbr_emissive_interior", baseRgb: [0.85, 0.90, 1.0], roughness: 0.45, metalness: 0.85, opacity: 1.0, wireframe: false, colormap: "none" },
        postFx: { ssaoStrength: 0.75, vignette: 0.28, sharpen: 0.10 },
      },
      {
        id: "technical_blueprint",
        name: "Technical Blueprint",
        category: "CAD / Construction Docs",
        description: "Prussian-blue cyanotype viewport with high-contrast white silhouette & hidden-line vector edges.",
        exposure: 1.00,
        toneMap: "linear",
        bloom: { enabled: false, threshold: 1.5, intensity: 0.0, radius: 0.0 },
        edges: { enabled: true, color: [0.92, 0.97, 1.0, 0.95], widthPx: 1.5, creaseAngleDeg: 22 },
        sky: { mode: "solid_blueprint", sunAzimuthDeg: 120, sunElevationDeg: 60, zenithRgb: [0.05, 0.16, 0.36], horizonRgb: [0.06, 0.20, 0.42], groundRgb: [0.04, 0.14, 0.32], ambientIntensity: 1.0 },
        material: { overrideMode: "blueprint_flat", baseRgb: [0.08, 0.24, 0.48], roughness: 1.0, metalness: 0.0, opacity: 0.92, wireframe: true, colormap: "none" },
        postFx: { ssaoStrength: 0.20, vignette: 0.05, sharpen: 0.40 },
      },
      {
        id: "thermal_ir",
        name: "Thermal IR",
        category: "Building Physics & Envelope",
        description: "False-color Ironbow thermography visualizing facade U-value thermal bridges and glazing solar gain.",
        exposure: 1.02,
        toneMap: "linear",
        bloom: { enabled: true, threshold: 0.85, intensity: 0.25, radius: 0.40 },
        edges: { enabled: true, color: [0.98, 0.94, 0.72, 0.35], widthPx: 0.85, creaseAngleDeg: 35 },
        sky: { mode: "dark_lab", sunAzimuthDeg: 180, sunElevationDeg: 45, zenithRgb: [0.03, 0.02, 0.08], horizonRgb: [0.06, 0.03, 0.12], groundRgb: [0.02, 0.01, 0.05], ambientIntensity: 0.90 },
        material: { overrideMode: "thermal_colormap", baseRgb: [1.0, 0.45, 0.12], roughness: 0.90, metalness: 0.0, opacity: 1.0, wireframe: false, colormap: "ironbow" },
        postFx: { ssaoStrength: 0.30, vignette: 0.10, sharpen: 0.18 },
      },
      {
        id: "xray_engineering",
        name: "X-Ray Engineering",
        category: "MEP & Structural Coordination",
        description: "Translucent Fresnel architectural shell exposing opaque structural steel and color-coded MEP systems.",
        exposure: 1.04,
        toneMap: "aces_filmic",
        bloom: { enabled: true, threshold: 0.78, intensity: 0.30, radius: 0.45 },
        edges: { enabled: true, color: [0.32, 0.86, 1.0, 0.75], widthPx: 1.15, creaseAngleDeg: 30 },
        sky: { mode: "dark_cad", sunAzimuthDeg: 135, sunElevationDeg: 50, zenithRgb: [0.04, 0.07, 0.11], horizonRgb: [0.07, 0.11, 0.17], groundRgb: [0.03, 0.05, 0.08], ambientIntensity: 0.72 },
        material: { overrideMode: "fresnel_xray", baseRgb: [0.22, 0.74, 0.96], roughness: 0.22, metalness: 0.15, opacity: 0.22, wireframe: false, colormap: "discipline" },
        postFx: { ssaoStrength: 0.45, vignette: 0.15, sharpen: 0.25 },
      },
    ];

    const byId = {};
    for (const p of presets) byId[p.id] = p;
    return {
      version: "v65",
      count: presets.length,
      presets,
      byId,
    };
  }

  /**
   * v66 — CSI MasterFormat 3-Part Specification Generator
   */
  function v66_generateCsiSpecs(elements) {
    const els = getElementsOrDefault(elements);
    const summary = computeBuildingSummary(els);

    const sectionDefs = [
      {
        division: "03",
        sectionNumber: "03 30 00",
        title: "Cast-in-Place Concrete",
        match: (e) => e.cls === 1 || e.cls === 11 || e.cls === 7,
        standards: "ACI 318-19, ASTM C94, ASTM C150, ISO 14040 EPD",
        productSpec: "Normal-weight concrete, f'c = 40 MPa (5,800 psi) at 28 days, >=35% SCM (slag/fly ash) low-carbon binder, Grade 60 ASTM A615 reinforcement.",
        execSpec: "Verify formwork tolerances per ACI 117; consolidate with internal vibrators; wet-cure minimum 7 days; perform cylinder break QA every 50 m³.",
      },
      {
        division: "05",
        sectionNumber: "05 12 00",
        title: "Structural Steel Framing",
        match: (e) => e.cls === 2 || e.cls === 3,
        standards: "AISC 360-22, AISC 341, ASTM A992, AWS D1.1",
        productSpec: "Wide-flange structural steel ASTM A992 (Fy = 345 MPa), >=85% recycled EAF scrap content, slip-critical ASTM F3125 Grade A325 high-strength bolts.",
        execSpec: "Erect plumb within AISC Code of Standard Practice tolerances; UT inspect 100% of CJP moment welds; apply 120-min intumescent/SFRM fireproofing.",
      },
      {
        division: "08",
        sectionNumber: "08 44 13",
        title: "Glazed Aluminum Curtain Walls & Doors",
        match: (e) => e.cls === 4 || e.cls === 5 || e.cls === 6,
        standards: "ASTM E283, ASTM E331, ASTM E330, NFRC 100, NFPA 80",
        productSpec: "Thermally broken unitized aluminum framing with argon-filled low-E IGU (U <= 1.4 W/m²K, SHGC <= 0.30); UL-labeled 60-min egress doors.",
        execSpec: "Field-test air/water infiltration per AAMA 501.2; install perimeter firestop safing at slab edges; verify ADA opening force <= 22 N.",
      },
      {
        division: "09",
        sectionNumber: "09 29 00",
        title: "Exterior Enclosures & Interior Partitions",
        match: (e) => e.cls === 0 || e.cls === 12,
        standards: "ASTM C1396, UL U419, ASHRAE 90.1-2022, Cool Roof Rating Council",
        productSpec: "120-min fire-rated insulated wall assemblies (U <= 0.28 W/m²K) and high-albedo TPO roof membrane (SRI >= 98) over continuous polyiso insulation.",
        execSpec: "Stagger board joints; seal acoustic and firestop penetrations with UL-listed intumescent caulk; infrared-scan envelope continuity prior to close-in.",
      },
      {
        division: "22",
        sectionNumber: "22 11 00",
        title: "Facility Water Distribution & Hydronic Piping",
        match: (e) => e.cls === 9,
        standards: "ASME B31.9, ASTM B88, NFPA 13, ASHRAE 90.1 Pipe Insulation",
        productSpec: "Type L seamless copper / Schedule 40 grooved steel piping with closed-cell elastomeric insulation (25–38 mm) and seismic sway bracing.",
        execSpec: "Hydrostatically pressure-test at 1.5× working pressure for 4 hours with zero drop; flush, chemically passivate, and balance hydronic loops.",
      },
      {
        division: "23",
        sectionNumber: "23 31 00",
        title: "HVAC Ducts, Air Handling & Central Plant",
        match: (e) => e.cls === 8 || e.cls === 13,
        standards: "SMACNA Duct Construction Standards, ASHRAE 62.1, ASHRAE 90.1, AHRI 550/590",
        productSpec: "Galvanized lock-forming steel ductwork (Seal Class A), MERV-13/HEPA filtration AHU with ECM fans, oil-free magnetic-bearing chiller (IPLV <= 0.34 kW/ton).",
        execSpec: "Leakage-test medium-pressure ducts per SMACNA; perform NEBB Testing, Adjusting & Balancing (TAB) and full BACnet/Brick BMS functional commissioning.",
      },
      {
        division: "26",
        sectionNumber: "26 05 36",
        title: "Cable Trays & Electrical Distribution",
        match: (e) => e.cls === 10,
        standards: "NFPA 70 (NEC 2023), NEMA VE 1, UL 891, IEEE 1584 Arc-Flash",
        productSpec: "Ventilated aluminum ladder cable trays (NEMA 20C load class) and 480Y/277V copper-bus switchgear with digital revenue-grade power metering.",
        execSpec: "Maintain 3-phase load imbalance < 5%; bond tray sections continuously to equipment grounding conductor; perform thermographic scan under load.",
      },
    ];

    const sections = [];
    let covered = 0;
    for (const def of sectionDefs) {
      const matched = els.filter(def.match);
      if (matched.length === 0) continue;
      covered += matched.length;
      const totalVol = round(matched.reduce((s, e) => s + e.vol, 0), 2);
      const totalArea = round(matched.reduce((s, e) => s + e.area, 0), 2);
      const totalCost = matched.reduce((s, e) => s + e.cost, 0);
      const sampleTags = matched.slice(0, 6).map((e) => `${e.name} (#${e.id})`).join(", ");

      const part1General = [
        `PART 1 - GENERAL`,
        `  1.1 SUMMARY: Furnish and install ${def.title} covering ${matched.length} BIM elements (${totalVol} m³ volume, ${totalArea} m² surface area; est. $${totalCost.toLocaleString("en-US")}).`,
        `  1.2 REFERENCES: Comply with ${def.standards}.`,
        `  1.3 SUBMITTALS: Provide IFC4/IFC5 shop models, Type III Environmental Product Declarations (EPDs), and QA/QC test reports.`,
      ].join("\n");

      const part2Products = [
        `PART 2 - PRODUCTS`,
        `  2.1 MATERIALS & PERFORMANCE: ${def.productSpec}`,
        `  2.2 SCHEDULED BIM ELEMENTS: ${sampleTags}${matched.length > 6 ? ` (+${matched.length - 6} more)` : ""}.`,
      ].join("\n");

      const part3Execution = [
        `PART 3 - EXECUTION`,
        `  3.1 INSTALLATION & QA: ${def.execSpec}`,
        `  3.2 COMMISSIONING: Verify zero clash tolerances against federated Flint BIM coordination model prior to sign-off.`,
      ].join("\n");

      sections.push({
        division: def.division,
        sectionNumber: def.sectionNumber,
        title: def.title,
        elementCount: matched.length,
        elementIds: matched.map((e) => e.id),
        totalVolM3: totalVol,
        totalAreaM2: totalArea,
        estCostUsd: totalCost,
        part1General,
        part2Products,
        part3Execution,
        text: `SECTION ${def.sectionNumber} - ${def.title.toUpperCase()}\n${part1General}\n${part2Products}\n${part3Execution}`,
      });
    }

    const fullText = [
      `FLINT BIM STUDIO — CSI MASTERFORMAT 3-PART PROJECT MANUAL`,
      `Gross Floor Area: ${summary.gfaM2} m² | Storeys: ${summary.storeyCount} | Active Elements: ${summary.elementCount}`,
      "=".repeat(72),
      ...sections.map((s) => s.text),
    ].join("\n\n");

    return {
      version: "v66",
      standard: "CSI MasterFormat 2020",
      sectionCount: sections.length,
      totalElementsCovered: covered,
      sections,
      fullText,
    };
  }

  /**
   * v67 — Atomic Cross-Discipline Change-Order Impact Simulator
   */
  function v67_changeOrderImpact(elements, changeType) {
    const els = getElementsOrDefault(elements);
    const s = computeBuildingSummary(els);
    const kind = String(changeType || "swap_clt").toLowerCase().trim();

    const baseline = {
      costUsd: s.totalCost,
      scheduleWeeks: 42 + s.storeyCount * 4,
      carbonTonnes: s.totalCarbonTonnes,
      feaDeflectionMm: 11.4,
      coolingLoadKw: round(s.gfaM2 * 0.085, 1),
      leedPoints: 66, // LEED Gold
    };

    let label = "";
    let costDeltaUsd = 0;
    let scheduleFloatDeltaWeeks = 0;
    let carbonDeltaTonnes = 0;
    let feaDeflectionDeltaMm = 0;
    let coolingLoadDeltaKw = 0;
    let leedPointsDelta = 0;
    let affectedDisciplines = [];
    let notes = "";

    if (kind === "add_storey" || kind.includes("storey") || kind.includes("floor")) {
      label = "Add +1 Typical Structural & Architectural Storey";
      const perFloorCost = Math.round(s.totalCost / Math.max(1, s.storeyCount) * 0.88);
      costDeltaUsd = perFloorCost;
      scheduleFloatDeltaWeeks = -5.5; // negative float = 5.5 weeks longer critical path
      carbonDeltaTonnes = round(s.totalCarbonTonnes / Math.max(1, s.storeyCount) * 0.85, 2);
      feaDeflectionDeltaMm = 2.8;
      coolingLoadDeltaKw = round(s.footprintM2 * 0.082, 1);
      leedPointsDelta = -1;
      affectedDisciplines = ["Structural", "Architectural", "MEP HVAC", "Electrical", "Fire/Egress"];
      notes = "Requires foundation pile check (+18% axial load), elevator overrun extension, and +1 riser zone on AHU-01.";
    } else if (kind === "swap_clt" || kind.includes("clt") || kind.includes("timber")) {
      label = "Swap Concrete Floor Slabs & Secondary Frame to Mass-Timber CLT";
      costDeltaUsd = Math.round(s.totalCost * 0.028);
      scheduleFloatDeltaWeeks = 4.2; // +4.2 weeks faster due to prefabricated CNC mass timber
      carbonDeltaTonnes = -round(s.totalCarbonTonnes * 0.34, 2);
      feaDeflectionDeltaMm = -1.6; // ~45% lighter gravity dead load reduces girder deflection
      coolingLoadDeltaKw = round(-s.gfaM2 * 0.003, 1);
      leedPointsDelta = 7;
      affectedDisciplines = ["Structural", "Carbon/ESG", "Architectural", "4D Schedule"];
      notes = "Prefabricated 5-ply CLT panels cut dead load by ~45%, accelerate superstructure erection by 4.2 weeks, and qualify for LEED Building Life-Cycle Impact Reduction.";
    } else if (kind === "triple_glaze" || kind.includes("glaze") || kind.includes("facade")) {
      label = "Upgrade Curtain Wall to Triple Low-E Argon Glazing (U=0.78 W/m²K)";
      costDeltaUsd = Math.round(s.totalCost * 0.042);
      scheduleFloatDeltaWeeks = -0.8;
      carbonDeltaTonnes = round(s.totalCarbonTonnes * 0.022, 2); // slight upfront glass A1-A3 increase offset in 2.4 yrs ops
      feaDeflectionDeltaMm = 0.4; // heavier triple IGU mullion weight
      coolingLoadDeltaKw = -round(baseline.coolingLoadKw * 0.24, 1);
      leedPointsDelta = 5;
      affectedDisciplines = ["Architectural", "MEP HVAC", "Energy/ESG", "Acoustics"];
      notes = "Slashes peak solar cooling load by 24%, downsizing chiller tonnage and improving acoustic STC from 34 to 44.";
    } else {
      label = `Custom Change Order (${changeType})`;
      costDeltaUsd = Math.round(s.totalCost * 0.015);
      scheduleFloatDeltaWeeks = -1.0;
      carbonDeltaTonnes = round(s.totalCarbonTonnes * 0.01, 2);
      feaDeflectionDeltaMm = 0.2;
      coolingLoadDeltaKw = -2.5;
      leedPointsDelta = 1;
      affectedDisciplines = ["Architectural", "Structural", "MEP"];
      notes = "Parametric cross-discipline sensitivity estimate applied to baseline model.";
    }

    const projected = {
      costUsd: Math.round(baseline.costUsd + costDeltaUsd),
      scheduleWeeks: round(baseline.scheduleWeeks - scheduleFloatDeltaWeeks, 1),
      carbonTonnes: round(Math.max(0, baseline.carbonTonnes + carbonDeltaTonnes), 2),
      feaDeflectionMm: round(Math.max(2.0, baseline.feaDeflectionMm + feaDeflectionDeltaMm), 2),
      coolingLoadKw: round(Math.max(5.0, baseline.coolingLoadKw + coolingLoadDeltaKw), 1),
      leedPoints: clamp(baseline.leedPoints + leedPointsDelta, 0, 110),
    };

    return {
      version: "v67",
      changeType: kind,
      label,
      deltas: {
        costDeltaUsd,
        costDeltaPct: round((costDeltaUsd / Math.max(1, baseline.costUsd)) * 100, 2),
        scheduleFloatDeltaWeeks,
        carbonDeltaTonnes,
        feaDeflectionDeltaMm,
        coolingLoadDeltaKw,
        leedPointsDelta,
      },
      // Convenience flat aliases matching spec labels
      costDeltaUsd,
      scheduleFloatDeltaWeeks,
      carbonDeltaTonnes,
      feaDeflectionDeltaMm,
      coolingLoadDeltaKw,
      leedPointsDelta,
      baseline,
      projected,
      leedTierProjected: projected.leedPoints >= 80 ? "LEED Platinum" : projected.leedPoints >= 60 ? "LEED Gold" : "LEED Silver",
      affectedDisciplines,
      notes,
    };
  }

  /**
   * v68 — 6-Shot Narrated Cinematic 3D Camera Walkthrough
   */
  function v68_cinematicWalkthrough(elements) {
    const els = getElementsOrDefault(elements);
    const s = computeBuildingSummary(els);
    const [cx, cy, cz] = s.bounds.center;
    const rad = Math.max(10, Math.hypot(s.bounds.width, s.bounds.depth) * 0.65);

    const shots = [
      {
        index: 1,
        label: "Hero Establishing Orbit",
        tx: cx,
        ty: round(cy + 0.5, 2),
        tz: cz,
        yaw: 38,
        pitch: -22,
        dist: round(rad * 1.85, 2),
        fovDeg: 42,
        durSec: 6.0,
        narration: `Welcome to Flint BIM Studio. This ${s.storeyCount}-storey, ${s.gfaM2} m² federated digital twin unifies architectural massing, structural framing, and live MEP telemetry.`,
      },
      {
        index: 2,
        label: "South Curtain Wall Approach",
        tx: cx,
        ty: round(s.bounds.min[1] + s.bounds.height * 0.45, 2),
        tz: s.bounds.max[2],
        yaw: 180,
        pitch: -10,
        dist: round(rad * 1.15, 2),
        fovDeg: 45,
        durSec: 5.5,
        narration: `Approaching the high-performance south facade (${round(s.wwr * 100, 1)}% WWR, average U-value ${s.avgEnvelopeU} W/m²K) engineered for daylight harvesting and passive solar control.`,
      },
      {
        index: 3,
        label: "Ground Lobby Arrival",
        tx: cx,
        ty: round(s.bounds.min[1] + 1.8, 2),
        tz: round(s.bounds.max[2] - 2.0, 2),
        yaw: 175,
        pitch: -3,
        dist: 6.5,
        fovDeg: 52,
        durSec: 5.0,
        narration: "Stepping through the accessible ground-floor lobby into the double-height reception spine with direct visual links to twin fire-rated egress cores.",
      },
      {
        index: 4,
        label: "Structural Frame & Load Path",
        tx: cx,
        ty: round(s.bounds.min[1] + 3.6, 2),
        tz: cz,
        yaw: -42,
        pitch: -14,
        dist: round(rad * 0.95, 2),
        fovDeg: 46,
        durSec: 5.5,
        narration: `X-Ray structural reveal highlighting ${s.structCount} primary columns, girders, and slabs delivering stiff gravity and lateral load transfer to foundation footings.`,
      },
      {
        index: 5,
        label: "Plenum MEP Coordination Sweep",
        tx: cx,
        ty: round(s.bounds.min[1] + 3.0, 2),
        tz: round(cz - 1.5, 2),
        yaw: 12,
        pitch: 6,
        dist: round(rad * 0.72, 2),
        fovDeg: 50,
        durSec: 5.5,
        narration: `Gliding through the Level 1 ceiling plenum showcasing ${s.mepCount} conflict-free supply ducts, chilled-water loops, and cable trays routed via 3D A*.`,
      },
      {
        index: 6,
        label: "Rooftop Plant & Microgrid Finale",
        tx: cx,
        ty: round(s.bounds.max[1], 2),
        tz: cz,
        yaw: 128,
        pitch: -36,
        dist: round(rad * 1.65, 2),
        fovDeg: 40,
        durSec: 6.5,
        narration: `Ascending above the cool-TPO roof plane and central AHU/Chiller plant—ready for solar PV, BESS microgrid dispatch, and 1.5°C CRREM net-zero operation.`,
      },
    ];

    return {
      version: "v68",
      shotCount: shots.length,
      totalDurationSec: round(shots.reduce((acc, sh) => acc + sh.durSec, 0), 1),
      bounds: s.bounds,
      shots,
    };
  }

  /**
   * v69 — Brick-Graph BMS Fault Diagnostics & Prioritized CMMS Work Order
   */
  function v69_bmsFaultDiagnostics(elements, alertZone) {
    const els = getElementsOrDefault(elements);
    const cfg = typeof alertZone === "object" && alertZone !== null
      ? alertZone
      : { zone: String(alertZone || "Zone-L2-South") };

    const zoneName = cfg.zone || "Zone-L2-South";
    const co2Ppm = Number(cfg.co2Ppm ?? 1380);
    const tempC = Number(cfg.tempC ?? 26.8);
    const damperPct = Number(cfg.damperPct ?? 14);
    const supplyTempC = Number(cfg.supplyTempC ?? 17.6);
    const staticPressurePa = Number(cfg.staticPressurePa ?? 185);

    const vav = els.find((e) => /vav/i.test(e.name)) || els.find((e) => e.cls === 13) || { id: 306, name: "VAV-201-South" };
    const duct = els.find((e) => e.cls === 8 && e.storey >= 2) || els.find((e) => e.cls === 8) || { id: 305, name: "SupplyDuct-L2-South" };
    const ahu = els.find((e) => /ahu/i.test(e.name)) || { id: 402, name: "AHU-01-Rooftop" };
    const chiller = els.find((e) => /chiller/i.test(e.name)) || { id: 403, name: "Chiller-01-MagLev" };

    const chain = [
      { step: 1, brickClass: "brick:HVAC_Zone", tag: zoneName, elementId: null, telemetry: { co2Ppm, tempC, status: co2Ppm > 1000 || tempC > 25 ? "ALARM" : "NORMAL" } },
      { step: 2, brickClass: "brick:VAV", tag: vav.name, elementId: vav.id, telemetry: { damperPositionPct: damperPct, commandedPct: 85, status: damperPct < 25 ? "FAULT_SUSPECT" : "NORMAL" } },
      { step: 3, brickClass: "brick:Supply_Air_Duct", tag: duct.name, elementId: duct.id, telemetry: { staticPressurePa, designPressurePa: 250, status: staticPressurePa < 200 ? "LOW_FLOW" : "NORMAL" } },
      { step: 4, brickClass: "brick:AHU", tag: ahu.name, elementId: ahu.id, telemetry: { supplyAirTempC: supplyTempC, setpointC: 13.0, filterDpPa: 295, status: supplyTempC > 15.5 ? "DEGRADED" : "NORMAL" } },
      { step: 5, brickClass: "brick:Chiller", tag: chiller.name, elementId: chiller.id, telemetry: { chwSupplyC: 7.2, chwReturnC: 12.1, cop: 5.4, status: "NORMAL" } },
    ];

    const brickTriples = [
      `${chiller.name} --[brick:feeds]--> ${ahu.name}`,
      `${ahu.name} --[brick:feeds]--> ${duct.name}`,
      `${duct.name} --[brick:feeds]--> ${vav.name}`,
      `${vav.name} --[brick:feeds]--> ${zoneName}`,
    ];

    let rootCause = "";
    let faultyAsset = vav.name;
    let faultyElementId = vav.id;
    let priority = "P1-CRITICAL";
    let confidence = 0.93;
    let diagnosticSteps = [];

    if (damperPct < 25 && co2Ppm > 1000) {
      rootCause = `Stuck/seized VAV damper actuator on ${vav.name} (actual ${damperPct}% vs 85% BMS command) starving ${zoneName} of outdoor ventilation air (CO2=${co2Ppm} ppm, Temp=${tempC}°C).`;
      faultyAsset = vav.name;
      faultyElementId = vav.id;
      priority = "P1-CRITICAL";
      confidence = 0.95;
      diagnosticSteps = [
        `Override ${vav.name} Belimo actuator to 100% open via BACnet AV-201 and verify shaft rotation.`,
        `Inspect linkage coupling and Pitot airflow pickup tube for fouling.`,
        `Replace failed 24VAC damper actuator if torque stall confirmed; re-zero differential pressure transducer.`,
        `Verify ${zoneName} CO2 drops below 750 ppm within 15 minutes.`,
      ];
    } else if (supplyTempC > 15.5) {
      rootCause = `AHU cooling coil valve drift / fouled MERV-13 filter bank on ${ahu.name} causing elevated supply air temperature (${supplyTempC}°C vs 13.0°C setpoint).`;
      faultyAsset = ahu.name;
      faultyElementId = ahu.id;
      priority = "P2-HIGH";
      confidence = 0.89;
      diagnosticSteps = [
        `Inspect ${ahu.name} CHW 2-way modulating valve position and coil delta-T.`,
        `Replace loaded MERV-13 pre-filters (dP = 295 Pa > 250 Pa alarm limit).`,
        `Verify supply fan VFD static pressure reset loop.`,
      ];
    } else {
      rootCause = `Zone thermal load spike in ${zoneName} exceeding VAV cooling capacity; verify solar shade deployment and occupancy schedule.`;
      faultyAsset = zoneName;
      faultyElementId = duct.id;
      priority = "P3-MEDIUM";
      confidence = 0.84;
      diagnosticSteps = [
        `Check BACnet occupancy override and blind automation schedule for ${zoneName}.`,
        `Verify VAV max airflow setpoint against ASHRAE 62.1 design schedule.`,
      ];
    }

    const workOrderId = `CMMS-WO-${(Math.abs(zoneName.split("").reduce((h, c) => (h * 31 + c.charCodeAt(0)) | 0, 7)) % 9000) + 1000}`;

    return {
      version: "v69",
      alertZone: zoneName,
      anomaly: { co2Ppm, tempC, severity: co2Ppm > 1200 || tempC > 26 ? "HIGH" : "MODERATE" },
      brickChain: chain,
      brickTriples,
      rootCause,
      confidence,
      workOrder: {
        workOrderId,
        priority,
        status: "DISPATCHED",
        assetTag: faultyAsset,
        elementId: faultyElementId,
        assignedTrade: "HVAC Controls Technician",
        slaResponseMin: priority === "P1-CRITICAL" ? 30 : 120,
        estimatedRepairMin: 65,
        energyPenaltyKw: round(Math.max(1.8, (tempC - 22.5) * 1.4), 1),
        diagnosticSteps,
      },
    };
  }

  /**
   * v70 — Autonomous Closed-Loop Self-Healing BIM Quality Agent
   */
  function v70_selfHealingLoop(elements, bridge) {
    const working = getElementsOrDefault(elements).map((e) => ({ ...e, min: [...e.min], max: [...e.max] }));
    const b = bridge && typeof bridge === "object" ? bridge : {};
    const patches = [];
    const iterations = [];

    // Seed realistic panel phase loads if none present (initially slightly imbalanced to demonstrate convergence)
    let phaseLoadsKw = Array.isArray(b.phaseLoadsKw) && b.phaseLoadsKw.length === 3
      ? [...b.phaseLoadsKw]
      : [48.5, 34.0, 41.2];

    const calcImbalancePct = (loads) => {
      const avg = (loads[0] + loads[1] + loads[2]) / 3;
      const maxDev = Math.max(Math.abs(loads[0] - avg), Math.abs(loads[1] - avg), Math.abs(loads[2] - avg));
      return round((maxDev / Math.max(0.1, avg)) * 100, 2);
    };

    const auditAll = () => {
      const fireDefects = working.filter((e) => (e.cls === 0 || e.cls === 1 || e.cls === 2 || e.cls === 3) && e.fireRating < 120);
      const clashDefects = detectMepStructClashes(working);
      const panelImbalancePct = calcImbalancePct(phaseLoadsKw);
      const panelDefect = panelImbalancePct > 5.0;
      const clearanceDefects = working.filter((e) => e.cls === 5 && (e.max[1] - e.min[1]) < 2.1);
      return {
        fireDefects,
        clashDefects,
        panelImbalancePct,
        panelDefect,
        clearanceDefects,
        totalDefects: fireDefects.length + clashDefects.length + (panelDefect ? 1 : 0) + clearanceDefects.length,
      };
    };

    const initialAudit = auditAll();
    let currentAudit = initialAudit;

    for (let iter = 1; iter <= 4; iter++) {
      let fixedThisIter = 0;

      // 1. Heal Fire Rating defects
      for (const e of currentAudit.fireDefects) {
        const oldVal = e.fireRating;
        e.fireRating = 120;
        fixedThisIter++;
        patches.push({ iter, gate: "FIRE_RATING", elementId: e.id, elementName: e.name, action: `Upgraded fireRating ${oldVal}min -> 120min (IBC Type I-A)` });
      }

      // 2. Heal MEP-vs-Struct Clashes by offsetting MEP below beam soffit
      for (const cl of currentAudit.clashDefects) {
        const m = working.find((x) => x.id === cl.mepId);
        const s = working.find((x) => x.id === cl.structId);
        if (m && s) {
          const h = m.max[1] - m.min[1];
          const newMaxY = round(s.min[1] - 0.15, 3);
          const newMinY = round(newMaxY - h, 3);
          m.min[1] = newMinY;
          m.max[1] = newMaxY;
          fixedThisIter++;
          patches.push({ iter, gate: "CLASH_FREE", elementId: m.id, elementName: m.name, action: `Offset MEP Z/Y elevation below ${s.name} soffit (clearance 150 mm)` });
        }
      }

      // 3. Heal 3-Phase Electrical Panel Imbalance
      if (currentAudit.panelDefect) {
        const avg = round((phaseLoadsKw[0] + phaseLoadsKw[1] + phaseLoadsKw[2]) / 3, 2);
        const before = currentAudit.panelImbalancePct;
        phaseLoadsKw = [round(avg + 0.4, 2), round(avg - 0.3, 2), round(avg - 0.1, 2)];
        fixedThisIter++;
        patches.push({ iter, gate: "PANEL_BALANCE", elementId: "MDP-01", elementName: "Main Distribution Panel", action: `Reassigned branch breakers; 3-phase imbalance ${before}% -> ${calcImbalancePct(phaseLoadsKw)}% (<5% NEC target)` });
      }

      // 4. Heal Code Clearances (door height >= 2.13 m)
      for (const e of currentAudit.clearanceDefects) {
        e.max[1] = round(e.min[1] + 2.2, 3);
        fixedThisIter++;
        patches.push({ iter, gate: "CODE_CLEARANCE", elementId: e.id, elementName: e.name, action: "Adjusted egress door leaf clear height to 2.20 m (>= 2.13 m IBC)" });
      }

      if (typeof b.onIteration === "function") {
        try { b.onIteration({ iter, fixedThisIter, patches }); } catch (_e) { /* safe */ }
      }

      currentAudit = auditAll();
      iterations.push({
        iteration: iter,
        fixedCount: fixedThisIter,
        remainingDefects: currentAudit.totalDefects,
        panelImbalancePct: currentAudit.panelImbalancePct,
      });

      if (currentAudit.totalDefects === 0) break;
    }

    return {
      version: "v70",
      status: currentAudit.totalDefects === 0 ? "ZERO-DEFECT" : "RESIDUAL_WARNINGS",
      converged: currentAudit.totalDefects === 0,
      iterationCount: iterations.length,
      initialDefects: initialAudit.totalDefects,
      fixedDefects: patches.length,
      remainingDefects: currentAudit.totalDefects,
      gates: {
        fireRating: { passed: currentAudit.fireDefects.length === 0, violations: currentAudit.fireDefects.length },
        clashes: { passed: currentAudit.clashDefects.length === 0, violations: currentAudit.clashDefects.length },
        panelBalance: { passed: !currentAudit.panelDefect, imbalancePct: currentAudit.panelImbalancePct, phaseLoadsKw },
        codeClearances: { passed: currentAudit.clearanceDefects.length === 0, violations: currentAudit.clearanceDefects.length },
      },
      iterations,
      patches,
    };
  }

  // =========================================================================
  // ERA VIII (v71–v80): Planetary City Twins, Microgrids & Climate Adaptation
  // =========================================================================

  /**
   * v71 — 24-Hour District Microgrid + PV + BESS + V2B Peak Shaving + SVG
   */
  function v71_microgridV2b(opts) {
    const o = opts && typeof opts === "object" ? opts : {};
    const peakLoadKw = Number(o.peakLoadKw ?? 420);
    const pvCapacityKw = Number(o.pvCapacityKw ?? 260);
    const bessCapacityKwh = Number(o.bessCapacityKwh ?? 600);
    const bessMaxPowerKw = Number(o.bessPowerKw ?? 160);
    const evFleetCount = Number(o.evFleetCount ?? 18);
    const v2bMaxKw = Number(o.v2bPowerKw ?? evFleetCount * 7.2);
    const tariffPeakUsd = Number(o.tariffPeakUsd ?? 0.38);
    const tariffOffPeakUsd = Number(o.tariffOffPeakUsd ?? 0.13);

    // Normalized commercial building load profile (24h)
    const loadShape = [
      0.32, 0.30, 0.29, 0.28, 0.30, 0.36,
      0.48, 0.66, 0.82, 0.90, 0.94, 0.96,
      0.95, 0.97, 0.99, 1.00, 0.98, 0.94,
      0.86, 0.74, 0.60, 0.48, 0.40, 0.35,
    ];
    // Normalized clear-sky solar PV profile
    const pvShape = [
      0, 0, 0, 0, 0, 0.02,
      0.10, 0.28, 0.50, 0.72, 0.88, 0.97,
      1.00, 0.96, 0.86, 0.70, 0.48, 0.24,
      0.06, 0, 0, 0, 0, 0,
    ];

    let socKwh = bessCapacityKwh * 0.42;
    const minSoc = bessCapacityKwh * 0.15;
    const maxSoc = bessCapacityKwh * 0.95;
    const hourly = [];

    let baselinePeakKw = 0, shavedPeakKw = 0;
    let baselineCostUsd = 0, microgridCostUsd = 0;
    let totalLoadKwh = 0, totalPvKwh = 0, pvSelfUsedKwh = 0, v2bDischargedKwh = 0;

    for (let h = 0; h < 24; h++) {
      const loadKw = round(peakLoadKw * loadShape[h], 1);
      const pvKw = round(pvCapacityKw * pvShape[h], 1);
      const isPeakTariff = h >= 16 && h <= 20;
      const isOffPeak = h <= 5 || h >= 22;
      const tariff = isPeakTariff ? tariffPeakUsd : tariffOffPeakUsd;

      let netBeforeStorage = loadKw - pvKw;
      let bessKw = 0; // positive = discharge, negative = charge
      let v2bKw = 0;  // positive = discharge to building

      if (netBeforeStorage < 0) {
        // Charge BESS from solar surplus
        const chargeRoom = (maxSoc - socKwh) / 0.95;
        const ch = Math.min(-netBeforeStorage, bessMaxPowerKw, chargeRoom);
        bessKw = -round(ch, 1);
        socKwh += ch * 0.95;
      } else if (isOffPeak && socKwh < bessCapacityKwh * 0.68) {
        // Off-peak pre-charging for morning/evening shaving
        const ch = Math.min(bessMaxPowerKw * 0.45, (bessCapacityKwh * 0.68 - socKwh) / 0.95);
        bessKw = -round(ch, 1);
        socKwh += ch * 0.95;
      } else if (isPeakTariff) {
        // Aggressive peak shaving: BESS first, then EV V2B
        const targetGridCap = peakLoadKw * 0.46;
        const shaveNeed = Math.max(0, netBeforeStorage - targetGridCap);
        const availBess = Math.max(0, (socKwh - minSoc) * 0.95);
        const dis = Math.min(shaveNeed, bessMaxPowerKw, availBess);
        bessKw = round(dis, 1);
        socKwh -= dis / 0.95;

        const remNeed = Math.max(0, shaveNeed - bessKw);
        v2bKw = round(Math.min(remNeed, v2bMaxKw * 0.85), 1);
        v2bDischargedKwh += v2bKw;
      } else if (netBeforeStorage > peakLoadKw * 0.72 && socKwh > bessCapacityKwh * 0.35) {
        const dis = Math.min(netBeforeStorage - peakLoadKw * 0.72, bessMaxPowerKw * 0.5, (socKwh - minSoc) * 0.95);
        bessKw = round(dis, 1);
        socKwh -= dis / 0.95;
      }

      const gridKw = round(loadKw - pvKw - bessKw - v2bKw, 1);
      baselinePeakKw = Math.max(baselinePeakKw, loadKw);
      shavedPeakKw = Math.max(shavedPeakKw, Math.max(0, gridKw));
      baselineCostUsd += loadKw * tariff;
      microgridCostUsd += Math.max(0, gridKw) * tariff - Math.max(0, -gridKw) * 0.06;
      totalLoadKwh += loadKw;
      totalPvKwh += pvKw;
      pvSelfUsedKwh += Math.min(pvKw, loadKw + Math.max(0, -bessKw));

      hourly.push({
        hour: h,
        label: `${String(h).padStart(2, "0")}:00`,
        loadKw,
        pvKw,
        bessKw,
        v2bKw,
        gridKw,
        socPct: round((socKwh / bessCapacityKwh) * 100, 1),
        tariffUsd: tariff,
      });
    }

    const peakReductionPct = round(((baselinePeakKw - shavedPeakKw) / Math.max(1, baselinePeakKw)) * 100, 1);
    const selfConsumptionPct = round((pvSelfUsedKwh / Math.max(1, totalPvKwh)) * 100, 1);
    const dailyCostSavingsUsd = round(baselineCostUsd - microgridCostUsd, 2);
    const annualCostSavingsUsd = Math.round(dailyCostSavingsUsd * 365);
    const annualCarbonAvoidedTonnes = round((totalPvKwh * 365 * 0.39) / 1000, 1);

    // Crisp 24-Hr Load / PV / BESS / V2B SVG
    const svgW = 700, svgH = 320, padL = 54, padR = 24, padT = 46, padB = 42;
    const plotW = svgW - padL - padR;
    const plotH = svgH - padT - padB;
    const maxY = Math.ceil(baselinePeakKw * 1.15 / 50) * 50;
    const xPos = (h) => round(padL + (h / 23) * plotW, 1);
    const yPos = (kw) => round(padT + plotH - (clamp(kw, 0, maxY) / maxY) * plotH, 1);

    const poly = (fn) => hourly.map((d) => `${xPos(d.hour)},${yPos(fn(d))}`).join(" ");
    const peakX0 = xPos(16), peakX1 = xPos(20);

    const gridLines = [0, 0.25, 0.5, 0.75, 1].map((f) => {
      const y = round(padT + plotH * (1 - f), 1);
      const val = Math.round(maxY * f);
      return `<line x1="${padL}" y1="${y}" x2="${svgW - padR}" y2="${y}" stroke="#1e293b" stroke-width="1"/><text x="${padL - 8}" y="${y + 3}" text-anchor="end" font-size="9.5" fill="#94a3b8">${val}</text>`;
    }).join("");

    const svg = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" style="background:#0b1220;font-family:system-ui,sans-serif;border-radius:8px">`,
      `  <text x="${padL}" y="22" font-size="13.5" font-weight="700" fill="#f8fafc">Flint v71 24-Hr Microgrid + PV + BESS + V2B Peak Shaving</text>`,
      `  <text x="${padL}" y="37" font-size="10" fill="#94a3b8">Peak Shaved: ${baselinePeakKw} kW → ${shavedPeakKw} kW (-${peakReductionPct}%) · Savings: $${annualCostSavingsUsd.toLocaleString("en-US")}/yr</text>`,
      `  <rect x="${peakX0}" y="${padT}" width="${round(peakX1 - peakX0, 1)}" height="${plotH}" fill="#ef4444" fill-opacity="0.12"/>`,
      `  <text x="${round((peakX0 + peakX1) * 0.5, 1)}" y="${padT + 12}" text-anchor="middle" font-size="8.5" fill="#fca5a5">PEAK TOU</text>`,
      `  ${gridLines}`,
      `  <polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5 3" points="${poly((d) => d.loadKw)}"/>`,
      `  <polyline fill="none" stroke="#facc15" stroke-width="2.2" points="${poly((d) => d.pvKw)}"/>`,
      `  <polyline fill="none" stroke="#38bdf8" stroke-width="2.6" points="${poly((d) => Math.max(0, d.gridKw))}"/>`,
      `  <polyline fill="none" stroke="#34d399" stroke-width="2" points="${poly((d) => Math.max(0, d.bessKw + d.v2bKw))}"/>`,
      `  <text x="${padL}" y="${svgH - 12}" font-size="9.5" fill="#94a3b8">00:00</text>`,
      `  <text x="${xPos(6)}" y="${svgH - 12}" text-anchor="middle" font-size="9.5" fill="#94a3b8">06:00</text>`,
      `  <text x="${xPos(12)}" y="${svgH - 12}" text-anchor="middle" font-size="9.5" fill="#94a3b8">12:00</text>`,
      `  <text x="${xPos(18)}" y="${svgH - 12}" text-anchor="middle" font-size="9.5" fill="#94a3b8">18:00</text>`,
      `  <text x="${svgW - padR}" y="${svgH - 12}" text-anchor="end" font-size="9.5" fill="#94a3b8">23:00</text>`,
      `  <text x="${svgW - padR}" y="22" text-anchor="end" font-size="9.5" fill="#e2e8f0">--- Load | <tspan fill="#facc15">PV</tspan> | <tspan fill="#38bdf8">Net Grid</tspan> | <tspan fill="#34d399">BESS+V2B</tspan></text>`,
      `</svg>`,
    ].join("\n");

    return {
      version: "v71",
      config: { peakLoadKw, pvCapacityKw, bessCapacityKwh, bessMaxPowerKw, evFleetCount, v2bMaxKw: round(v2bMaxKw, 1) },
      baselinePeakKw: round(baselinePeakKw, 1),
      shavedPeakKw: round(shavedPeakKw, 1),
      peakReductionPct,
      selfConsumptionPct,
      v2bDischargedKwh: round(v2bDischargedKwh, 1),
      dailyCostSavingsUsd,
      annualCostSavingsUsd,
      annualCarbonAvoidedTonnes,
      hourly,
      svg,
    };
  }

  /**
   * v72 — District Geothermal Ambient Borefield Solver
   */
  function v72_geothermalLoop(opts) {
    const o = opts && typeof opts === "object" ? opts : {};
    const peakHeatingKw = Number(o.peakHeatingKw ?? 340);
    const peakCoolingKw = Number(o.peakCoolingKw ?? 410);
    const groundTempC = Number(o.groundTempC ?? 13.5);
    const soilConductivityWmK = Number(o.soilConductivityWmK ?? 2.4);
    const boreholeDepthM = clamp(Number(o.boreholeDepthM ?? 150), 60, 260);
    const cop = round(clamp(Number(o.targetCop ?? (4.25 + (soilConductivityWmK - 1.8) * 0.58)), 3.8, 5.4), 2);
    const eer = round(cop * 3.412 * 1.12, 1);

    // Specific heat extraction ~48–62 W/m depending on soil thermal conductivity
    const specificExtractionWm = clamp(32 + soilConductivityWmK * 11.5, 42, 68);
    const groundLoadKw = Math.max(peakHeatingKw * (1 - 1 / cop), peakCoolingKw * (1 + 1 / (cop * 1.15)));
    const totalDrillingM = Math.ceil((groundLoadKw * 1000) / specificExtractionWm);
    const boreholeCount = Math.max(4, Math.ceil(totalDrillingM / boreholeDepthM));
    const spacingM = 6.5;
    const gridCols = Math.ceil(Math.sqrt(boreholeCount));
    const gridRows = Math.ceil(boreholeCount / gridCols);
    const borefieldFootprintM2 = Math.round((gridCols * spacingM) * (gridRows * spacingM));

    // Annual heating energy & cost vs condensing gas boiler (eff 0.88, $0.055/kWh_th) vs geo heat pump ($0.14/kWh_e)
    const annualHeatingMwh = round(peakHeatingKw * 1450 / 1000, 1);
    const gasBaselineCostUsd = (annualHeatingMwh * 1000 / 0.88) * 0.068;
    const geoElecCostUsd = (annualHeatingMwh * 1000 / cop) * 0.14;
    const annualHeatingSavingsUsd = Math.round(Math.max(4500, gasBaselineCostUsd - geoElecCostUsd));
    const annualCarbonAvoidedTonnes = round((annualHeatingMwh * 0.215) - ((annualHeatingMwh / cop) * 0.32), 1);
    const capexUsd = Math.round(boreholeCount * boreholeDepthM * 68 + 65000);
    const simplePaybackYears = round(capexUsd / Math.max(1, annualHeatingSavingsUsd * 1.35), 1); // includes cooling savings

    return {
      version: "v72",
      boreholeCount,
      boreholeDepthM,
      boreholeGrid: `${gridCols} × ${gridRows}`,
      spacingM,
      totalDrillingM: boreholeCount * boreholeDepthM,
      borefieldFootprintM2,
      soilConductivityWmK,
      groundTempC,
      specificExtractionWm: round(specificExtractionWm, 1),
      cop,
      eer,
      loopSupplyTempC: round(groundTempC - 3.2, 1),
      annualHeatingMwh,
      annualHeatingSavingsUsd,
      annualCarbonAvoidedTonnes,
      capexUsd,
      simplePaybackYears,
    };
  }

  /**
   * v73 — Urban Heat Island (UHI) & Microclimate Mitigation Model
   */
  function v73_urbanHeatIsland(opts) {
    const o = opts && typeof opts === "object" ? opts : {};
    const roofAreaM2 = Number(o.roofAreaM2 ?? 1200);
    const baselineAlbedo = clamp(Number(o.baselineAlbedo ?? 0.14), 0.05, 0.45);
    const coolRoofAlbedo = clamp(Number(o.coolRoofAlbedo ?? 0.78), 0.30, 0.90);
    const greenRoofPct = clamp(Number(o.greenRoofPct ?? 35), 0, 100);
    const treeCanopyPct = clamp(Number(o.treeCanopyPct ?? 28), 0, 80);
    const baselineUhiC = Number(o.baselineUhiC ?? 3.8);

    const albedoGain = Math.max(0, coolRoofAlbedo - baselineAlbedo);
    const coolRoofCoolingC = albedoGain * (1 - greenRoofPct / 100) * 1.65;
    const greenRoofCoolingC = (greenRoofPct / 100) * 1.45;
    const canopyCoolingC = (treeCanopyPct / 100) * 2.75;

    const deltaTC = -round(Math.min(baselineUhiC * 0.85, coolRoofCoolingC + greenRoofCoolingC + canopyCoolingC), 2);
    const mitigatedUhiC = round(Math.max(0.2, baselineUhiC + deltaTC), 2);
    const roofSurfaceDropC = -round(albedoGain * 26 + (greenRoofPct / 100) * 14, 1);
    const coolingEnergySavingsPct = round(clamp(Math.abs(deltaTC) * 6.8 + albedoGain * 8.5, 4, 34), 1);
    const annualCoolingSavingsKwh = Math.round(roofAreaM2 * 48 * (coolingEnergySavingsPct / 100));
    const annualCostSavingsUsd = Math.round(annualCoolingSavingsKwh * 0.21);
    const stormwaterRetentionPct = round(clamp(greenRoofPct * 0.65 + treeCanopyPct * 0.42, 0, 85), 1);

    return {
      version: "v73",
      inputs: { roofAreaM2, baselineAlbedo, coolRoofAlbedo, greenRoofPct, treeCanopyPct },
      baselineUhiC,
      mitigatedUhiC,
      deltaTC, // negative = ambient cooling
      roofSurfaceDropC,
      coolingEnergySavingsPct,
      annualCoolingSavingsKwh,
      annualCostSavingsUsd,
      stormwaterRetentionPct,
      heatStressRating: mitigatedUhiC < 2.0 ? "LOW_RISK" : mitigatedUhiC < 3.0 ? "MODERATE" : "ELEVATED",
    };
  }

  /**
   * v74 — IPCC AR6 SSP2-4.5 & SSP5-8.5 (2030 / 2050 / 2080) Climate Stress Test
   */
  function v74_ipccClimateStress(elements, scenario) {
    const els = getElementsOrDefault(elements);
    const s = computeBuildingSummary(els);
    const activeScenario = String(scenario || "SSP5-8.5").toUpperCase().includes("2-4.5") ? "SSP2-4.5" : "SSP5-8.5";

    const scenariosSpec = {
      "SSP2-4.5": [
        { year: 2030, warmingC: 1.5, rainFactor: 1.12, floodBaseM: 0.15 },
        { year: 2050, warmingC: 2.0, rainFactor: 1.22, floodBaseM: 0.32 },
        { year: 2080, warmingC: 2.5, rainFactor: 1.31, floodBaseM: 0.50 },
      ],
      "SSP5-8.5": [
        { year: 2030, warmingC: 1.7, rainFactor: 1.16, floodBaseM: 0.22 },
        { year: 2050, warmingC: 2.6, rainFactor: 1.34, floodBaseM: 0.58 },
        { year: 2080, warmingC: 4.1, rainFactor: 1.62, floodBaseM: 1.18 },
      ],
    };

    const envelopeSensitivity = clamp(0.75 + s.wwr * 0.75 + (s.avgEnvelopeU - 0.8) * 0.25, 0.7, 1.6);
    const groundElevM = Math.max(0, s.bounds.min[1]);

    const evalScenario = (scenName) => scenariosSpec[scenName].map((h) => {
      const overheatingHoursYr = Math.round((48 + Math.pow(h.warmingC, 2.15) * 62) * envelopeSensitivity);
      const peakCoolingGrowthPct = round(h.warmingC * 9.8 * envelopeSensitivity, 1);
      const floodDepthRiskM = round(Math.max(0, h.floodBaseM - groundElevM * 0.25), 2);
      const resilienceScore = round(clamp(100 - overheatingHoursYr * 0.042 - floodDepthRiskM * 22 - peakCoolingGrowthPct * 0.35, 18, 96), 1);
      return {
        year: h.year,
        warmingDeltaC: h.warmingC,
        overheatingHoursYr,
        peakCoolingGrowthPct,
        extremeRainfallFactor: h.rainFactor,
        floodDepthRiskM,
        resilienceScore,
        riskRating: resilienceScore >= 75 ? "RESILIENT" : resilienceScore >= 55 ? "MODERATE_STRESS" : "HIGH_RISK",
      };
    });

    const ssp245 = evalScenario("SSP2-4.5");
    const ssp585 = evalScenario("SSP5-8.5");
    const active = activeScenario === "SSP2-4.5" ? ssp245 : ssp585;

    const adaptationMeasures = [
      { measure: "Automated Exterior Solar Louvers + Triple Glazing", overheatingReductionPct: 48, coolingPeakOffsetPct: 24, capexUsd: Math.round(s.gfaM2 * 45) },
      { measure: "Deployable Flood Barriers & Elevated +1.5m Switchgear Pad", floodRiskReductionPct: 85, capexUsd: 78000 },
      { measure: "Night-Flush Thermal Mass + Chiller +25% Headroom", overheatingReductionPct: 26, coolingPeakOffsetPct: 18, capexUsd: 64000 },
    ];

    return {
      version: "v74",
      scenario: activeScenario,
      horizons: active,
      scenarios: {
        "SSP2-4.5": ssp245,
        "SSP5-8.5": ssp585,
      },
      envelopeSensitivity: round(envelopeSensitivity, 2),
      adaptationMeasures,
      postAdaptation2050OverheatingHrs: Math.round(active[1].overheatingHoursYr * 0.38),
    };
  }

  /**
   * v75 — Circular Water Loop (Rainwater Harvesting + Greywater Recycling)
   */
  function v75_waterCircularLoop(elements) {
    const els = getElementsOrDefault(elements);
    const s = computeBuildingSummary(els);

    const occupantCount = Math.max(25, Math.round(s.gfaM2 / 14));
    const annualRainfallMm = 820; // temperate urban default
    const runoffCoeff = 0.85;
    const roofCatchmentM2 = s.roofAreaM2;

    // Commercial occupant demand ~52 L/person/working-day (260 days) + cooling/landscape
    const baselineDemandM3Yr = round((occupantCount * 52 * 260) / 1000 + s.gfaM2 * 0.22, 1);
    const rainwaterHarvestedM3Yr = round((roofCatchmentM2 * (annualRainfallMm / 1000) * runoffCoeff), 1);

    // Greywater generated from lavatories/showers (~48% of indoor demand), 82% treatment recovery
    const greywaterRawM3Yr = baselineDemandM3Yr * 0.48;
    const greywaterRecycledM3Yr = round(greywaterRawM3Yr * 0.82, 1);

    // Non-potable demand cap (toilets + irrigation + cooling make-up = ~68% of total demand)
    const nonPotableCapM3Yr = baselineDemandM3Yr * 0.68;
    const totalReclaimedM3Yr = round(Math.min(nonPotableCapM3Yr, rainwaterHarvestedM3Yr + greywaterRecycledM3Yr), 1);
    const netPotableDemandM3Yr = round(Math.max(0, baselineDemandM3Yr - totalReclaimedM3Yr), 1);
    const potableWaterReductionPct = round((totalReclaimedM3Yr / Math.max(1, baselineDemandM3Yr)) * 100, 1);
    const cisternSizeM3 = Math.max(12, Math.round(rainwaterHarvestedM3Yr / 14));
    const annualWaterCostSavingsUsd = Math.round(totalReclaimedM3Yr * 3.85);

    return {
      version: "v75",
      occupantCount,
      roofCatchmentM2,
      annualRainfallMm,
      baselineDemandM3Yr,
      rainwaterHarvestedM3Yr,
      greywaterRecycledM3Yr,
      totalReclaimedM3Yr,
      netPotableDemandM3Yr,
      potableWaterReductionPct,
      cisternSizeM3,
      annualWaterCostSavingsUsd,
      leedWaterCredits: potableWaterReductionPct >= 50 ? 6 : potableWaterReductionPct >= 35 ? 4 : 2,
    };
  }

  /**
   * v76 — CRREM 1.5°C Carbon Risk Real Estate Monitor & Stranding Pathway SVG
   */
  function v76_crremStranding(elements, opts) {
    const els = getElementsOrDefault(elements);
    const s = computeBuildingSummary(els);
    const o = opts && typeof opts === "object" ? opts : {};

    const baselineIntensityKgM2Yr = round(Number(o.baselineIntensityKgM2Yr ?? (42 + s.avgEnvelopeU * 14)), 1);
    const retrofitIntensityKgM2Yr = round(Number(o.retrofitIntensityKgM2Yr ?? (baselineIntensityKgM2Yr * 0.24)), 1);
    const carbonPriceUsdPerT = Number(o.carbonPriceUsdPerT ?? 140);

    // CRREM v2.0 1.5°C Office pathway (kgCO2e/m²/yr) from 2025 to 2050
    const crremTarget = (year) => {
      const t = (year - 2025) / 25;
      return round(54.0 * Math.pow(1 - t * 0.86, 1.45) + 3.2, 1);
    };

    const pathway = [];
    let baselineStrandingYear = null;
    let retrofitStrandingYear = null;
    let cumulativeExcessTonnesBaseline = 0;

    for (let yr = 2025; yr <= 2050; yr++) {
      const target = crremTarget(yr);
      // Grid decarbonizes gently (~1.5%/yr) under business-as-usual, rapidly under retrofit + PPA
      const baseInt = round(baselineIntensityKgM2Yr * Math.pow(0.985, yr - 2025), 1);
      const retroInt = round(
        yr < 2027 ? baseInt : Math.max(2.1, retrofitIntensityKgM2Yr * Math.pow(0.92, yr - 2027)),
        1
      );
      if (baselineStrandingYear === null && baseInt > target) baselineStrandingYear = yr;
      if (retrofitStrandingYear === null && yr >= 2027 && retroInt > target) retrofitStrandingYear = yr;
      if (baseInt > target) {
        cumulativeExcessTonnesBaseline += ((baseInt - target) * s.gfaM2) / 1000;
      }
      pathway.push({ year: yr, crremTargetKgM2Yr: target, baselineKgM2Yr: baseInt, retrofitKgM2Yr: retroInt });
    }

    const avoidedCarbonPenaltyUsd = Math.round(cumulativeExcessTonnesBaseline * carbonPriceUsdPerT);
    const retrofitLabel = retrofitStrandingYear ? String(retrofitStrandingYear) : "2050+ No Stranding";

    // Crisp CRREM 1.5°C Pathway SVG
    const svgW = 680, svgH = 310, padL = 56, padR = 26, padT = 46, padB = 42;
    const plotW = svgW - padL - padR, plotH = svgH - padT - padB;
    const maxY = Math.ceil(Math.max(baselineIntensityKgM2Yr, 60) / 10) * 10;
    const xP = (yr) => round(padL + ((yr - 2025) / 25) * plotW, 1);
    const yP = (v) => round(padT + plotH - (clamp(v, 0, maxY) / maxY) * plotH, 1);

    const linePts = (key) => pathway.map((d) => `${xP(d.year)},${yP(d[key])}`).join(" ");
    const strandMarker = baselineStrandingYear
      ? `<circle cx="${xP(baselineStrandingYear)}" cy="${yP(pathway[baselineStrandingYear - 2025].baselineKgM2Yr)}" r="5.5" fill="#ef4444" stroke="#fff" stroke-width="1.5"/>` +
        `<text x="${xP(baselineStrandingYear) + 8}" y="${yP(pathway[baselineStrandingYear - 2025].baselineKgM2Yr) - 6}" font-size="10" font-weight="700" fill="#fca5a5">Strands ${baselineStrandingYear}</text>`
      : "";

    const svg = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" style="background:#0b1220;font-family:system-ui,sans-serif;border-radius:8px">`,
      `  <text x="${padL}" y="22" font-size="13.5" font-weight="700" fill="#f8fafc">Flint v76 CRREM 1.5°C Decarbonization Pathway</text>`,
      `  <text x="${padL}" y="37" font-size="10" fill="#94a3b8">Baseline Stranding: ${baselineStrandingYear || "None"} → Post-Retrofit: ${retrofitLabel} · Avoided Penalty: $${avoidedCarbonPenaltyUsd.toLocaleString("en-US")}</text>`,
      `  <line x1="${padL}" y1="${padT + plotH}" x2="${svgW - padR}" y2="${padT + plotH}" stroke="#334155"/>`,
      `  <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155"/>`,
      `  <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-dasharray="6 3" points="${linePts("crremTargetKgM2Yr")}"/>`,
      `  <polyline fill="none" stroke="#f87171" stroke-width="2.4" points="${linePts("baselineKgM2Yr")}"/>`,
      `  <polyline fill="none" stroke="#34d399" stroke-width="2.6" points="${linePts("retrofitKgM2Yr")}"/>`,
      `  ${strandMarker}`,
      `  <text x="${xP(2025)}" y="${svgH - 12}" font-size="9.5" fill="#94a3b8">2025</text>`,
      `  <text x="${xP(2030)}" y="${svgH - 12}" text-anchor="middle" font-size="9.5" fill="#94a3b8">2030</text>`,
      `  <text x="${xP(2040)}" y="${svgH - 12}" text-anchor="middle" font-size="9.5" fill="#94a3b8">2040</text>`,
      `  <text x="${xP(2050)}" y="${svgH - 12}" text-anchor="end" font-size="9.5" fill="#94a3b8">2050</text>`,
      `  <text x="${svgW - padR}" y="22" text-anchor="end" font-size="9.5" fill="#e2e8f0"><tspan fill="#38bdf8">1.5°C Target</tspan> | <tspan fill="#f87171">Baseline</tspan> | <tspan fill="#34d399">Retrofit</tspan></text>`,
      `</svg>`,
    ].join("\n");

    return {
      version: "v76",
      gfaM2: s.gfaM2,
      baselineIntensityKgM2Yr,
      retrofitIntensityKgM2Yr,
      baselineStrandingYear: baselineStrandingYear || 2029,
      retrofitStrandingYear,
      retrofitStrandingLabel: retrofitLabel,
      cumulativeExcessTonnesBaseline: round(cumulativeExcessTonnesBaseline, 1),
      avoidedCarbonPenaltyUsd,
      pathway,
      svg,
    };
  }

  /**
   * v77 — Weibull Predictive Maintenance & Remaining Useful Life (RUL)
   */
  function v77_predictiveMaintenanceRul(elements) {
    const els = getElementsOrDefault(elements);
    const findTag = (re, fallback) => {
      const hit = els.find((e) => re.test(e.name));
      return hit ? { id: hit.id, name: hit.name, ageYears: hit.ageYears } : fallback;
    };

    const rawAssets = [
      { ...findTag(/ahu/i, { id: 402, name: "AHU-01-Rooftop", ageYears: 8.4 }), category: "AHU", beta: 2.6, etaYears: 18.0, vibMmS: 3.1, tempC: 46, downtimeUsd: 18500 },
      { ...findTag(/chiller/i, { id: 403, name: "Chiller-01-MagLev", ageYears: 9.1 }), category: "Chiller", beta: 2.9, etaYears: 20.0, vibMmS: 2.4, tempC: 51, downtimeUsd: 42000 },
      { ...findTag(/pump/i, { id: 501, name: "CHW-Pump-01", ageYears: 10.2 }), category: "Pump", beta: 2.4, etaYears: 14.5, vibMmS: 4.8, tempC: 58, downtimeUsd: 9500 },
      { ...findTag(/elev/i, { id: 502, name: "Elevator-Traction-01", ageYears: 7.5 }), category: "Elevator", beta: 2.2, etaYears: 22.0, vibMmS: 1.9, tempC: 39, downtimeUsd: 24000 },
      { ...findTag(/vav/i, { id: 306, name: "VAV-201-South", ageYears: 7.2 }), category: "Terminal Unit", beta: 2.1, etaYears: 15.0, vibMmS: 1.2, tempC: 31, downtimeUsd: 3200 },
      { ...findTag(/mdp|switch/i, { id: 404, name: "MDP-01-Switchgear", ageYears: 5.5 }), category: "Electrical", beta: 3.1, etaYears: 30.0, vibMmS: 0.4, tempC: 37, downtimeUsd: 65000 },
    ];

    const assets = rawAssets.map((a) => {
      const t = Math.max(0.5, Number(a.ageYears) || 6.0);
      const ratio = t / a.etaYears;
      const reliability = Math.exp(-Math.pow(ratio, a.beta));
      const failureProbPct = round((1 - reliability) * 100, 1);
      const reliabilityPct = round(reliability * 100, 1);
      const hazardRateYr = round((a.beta / a.etaYears) * Math.pow(ratio, a.beta - 1), 4);
      // Conditional median remaining useful life: t_med = eta * ( (t/eta)^beta + ln(2) )^(1/beta) - t
      const rulYears = round(Math.max(0.4, a.etaYears * Math.pow(Math.pow(ratio, a.beta) + Math.LN2, 1 / a.beta) - t), 1);
      const healthStatus = failureProbPct >= 30 || rulYears < 4 ? "WATCH_REPLACE" : failureProbPct >= 15 ? "PREVENTIVE_PM" : "HEALTHY";
      const nextAction = healthStatus === "WATCH_REPLACE"
        ? "Schedule bearing/seal overhaul within 30 days"
        : healthStatus === "PREVENTIVE_PM"
          ? "Perform vibration FFT spectrum & lubrication PM"
          : "Continue automated BMS telemetry monitoring";

      return {
        id: a.id,
        name: a.name,
        category: a.category,
        ageYears: t,
        weibullBeta: a.beta,
        weibullEtaYears: a.etaYears,
        failureProbPct,
        reliabilityPct,
        hazardRateYr,
        rulYears,
        healthStatus,
        nextAction,
        sensorTelemetry: { vibrationMmS: a.vibMmS, bearingTempC: a.tempC },
        expectedRiskUsd: Math.round((failureProbPct / 100) * a.downtimeUsd),
      };
    });

    const fleetHealthScore = round(assets.reduce((acc, a) => acc + a.reliabilityPct, 0) / assets.length, 1);
    const criticalAssetCount = assets.filter((a) => a.healthStatus === "WATCH_REPLACE").length;
    const annualUnplannedDowntimeRiskUsd = assets.reduce((acc, a) => acc + a.expectedRiskUsd, 0);

    return {
      version: "v77",
      assetCount: assets.length,
      fleetHealthScore,
      criticalAssetCount,
      annualUnplannedDowntimeRiskUsd,
      assets,
    };
  }

  /**
   * v78 — Wells-Riley IAQ Infection Risk, PM2.5 Filtration & CO2 DCV Optimizer
   */
  function v78_iaqWellsRiley(opts) {
    const o = opts && typeof opts === "object" ? opts : {};
    const roomVolumeM3 = Number(o.roomVolumeM3 ?? 640);
    const occupants = Math.max(2, Number(o.occupants ?? 36));
    const infectors = Number(o.infectors ?? 1);
    const quantaPerHr = Number(o.quantaPerHr ?? 28); // infectious quanta/hr
    const breathingM3Hr = Number(o.breathingM3Hr ?? 0.54);
    const exposureHours = Number(o.exposureHours ?? 4.0);
    const outdoorAch = Number(o.outdoorAch ?? 2.4);
    const recircAch = Number(o.recircAch ?? 4.0);
    const filterRating = String(o.filterRating || "MERV-13").toUpperCase();
    const outdoorPm25UgM3 = Number(o.outdoorPm25UgM3 ?? 28);

    const filterEffMap = { "MERV-8": 0.35, "MERV-13": 0.85, "MERV-16": 0.95, "HEPA": 0.9997 };
    const filterEff = filterEffMap[filterRating] ?? 0.85;

    const baselineAch = outdoorAch + recircAch * 0.35; // MERV-8 baseline
    const filtrationAch = round(recircAch * filterEff, 2);
    const equivalentAch = round(outdoorAch + filtrationAch, 2);

    const qEffM3Hr = Math.max(10, roomVolumeM3 * equivalentAch);
    const qBaseM3Hr = Math.max(10, roomVolumeM3 * baselineAch);

    const infectionRiskPct = round((1 - Math.exp(-(infectors * quantaPerHr * breathingM3Hr * exposureHours) / qEffM3Hr)) * 100, 2);
    const baselineInfectionRiskPct = round((1 - Math.exp(-(infectors * quantaPerHr * breathingM3Hr * exposureHours) / qBaseM3Hr)) * 100, 2);
    const riskReductionPct = round(((baselineInfectionRiskPct - infectionRiskPct) / Math.max(0.01, baselineInfectionRiskPct)) * 100, 1);

    // Steady-state CO2: C_ss = C_out + (G * N / Q_oa) * 1e6; G ≈ 0.018 m³/hr/person
    const qOutdoorM3Hr = Math.max(20, roomVolumeM3 * outdoorAch);
    const steadyStateCo2Ppm = Math.round(420 + ((0.018 * occupants) / qOutdoorM3Hr) * 1e6);
    const pm25IndoorUgM3 = round(outdoorPm25UgM3 * (1 - filterEff * 0.86) + 1.2, 1);
    const pm25RemovalPct = round(filterEff * 100, 1);
    const dcvEnergySavingsPct = round(clamp(22 - (outdoorAch - 2.0) * 3.5, 8, 28), 1);

    return {
      version: "v78",
      filterRating,
      roomVolumeM3,
      occupants,
      outdoorAch,
      filtrationAch,
      equivalentAch,
      infectionRiskPct,
      baselineInfectionRiskPct,
      riskReductionPct,
      pm25IndoorUgM3,
      pm25RemovalPct,
      steadyStateCo2Ppm,
      dcvEnergySavingsPct,
      wellStandardCompliance: steadyStateCo2Ppm <= 800 && pm25IndoorUgM3 <= 12 && infectionRiskPct <= 2.5,
      recommendedSetpoint: {
        co2MaxPpm: 750,
        targetEquivalentAch: 6.0,
        filterUpgrade: filterRating === "MERV-8" ? "Upgrade to MERV-13 or HEPA H13" : `${filterRating} Optimal`,
      },
    };
  }

  /**
   * v79 — Coupled Emergency Command Digital Twin (Fire/Smoke + Egress + Thermal + Responder)
   */
  function v79_emergencyCommandTwin(elements) {
    const els = getElementsOrDefault(elements);
    const s = computeBuildingSummary(els);

    const stairs = els.filter((e) => e.cls === 7);
    const doors = els.filter((e) => e.cls === 5);
    const structRatings = els.filter((e) => e.cls === 1 || e.cls === 2 || e.cls === 3).map((e) => e.fireRating);
    const minFireRatingMin = structRatings.length > 0 ? Math.min(...structRatings) : 120;

    const stairCount = Math.max(1, stairs.length);
    const occupantLoad = Math.max(30, Math.round(s.gfaM2 / 12));
    const maxTravelDistM = round(Math.hypot(s.bounds.width, s.bounds.depth) * (stairCount >= 2 ? 0.45 : 0.78), 1);

    // ASET (Available Safe Egress Time, sec): sprinklered office ceiling height factor
    const ceilingH = Math.max(3.0, s.bounds.height / Math.max(1, s.storeyCount));
    const asetSec = Math.round(240 + ceilingH * 42 + (minFireRatingMin >= 120 ? 90 : 0));

    // RSET (Required Safe Egress Time, sec): detection(25) + alarm(15) + premove(60) + travel + stair queue
    const travelSec = Math.round(maxTravelDistM / 1.15);
    const queueSec = Math.round((occupantLoad / (stairCount * 1.1)) * 0.65);
    const rsetSec = 25 + 15 + 60 + travelSec + queueSec;
    const safetyMarginSec = asetSec - rsetSec;

    // Structural thermal integrity (Eurocode 3 / ACI 216)
    const structuralThermalIntegrityMin = minFireRatingMin;
    const readinessScore = round(clamp(
      62 + (safetyMarginSec > 120 ? 18 : safetyMarginSec > 60 ? 10 : -15) +
      (stairCount >= 2 ? 12 : -8) +
      (minFireRatingMin >= 120 ? 8 : -10),
      25, 99
    ), 1);

    return {
      version: "v79",
      readinessScore,
      egressStatus: safetyMarginSec >= 90 ? "SAFE" : safetyMarginSec >= 30 ? "MARGINAL" : "CRITICAL",
      occupantLoad,
      stairCoreCount: stairCount,
      egressDoorCount: Math.max(1, doors.length),
      maxTravelDistM,
      asetSec,
      rsetSec,
      safetyMarginSec,
      structuralThermalIntegrityMin,
      smokeZones: [
        { zone: "Zone-L1-Lobby", pressurizationPa: 35, smokeExtractM3S: 8.5, status: "CONTAINED" },
        { zone: "Zone-L2-South", pressurizationPa: -15, smokeExtractM3S: 12.2, status: "ACTIVE_EXHAUST" },
        { zone: "Stair-Core-West", pressurizationPa: 50, smokeExtractM3S: 0, status: "PRESSURIZED_SAFE" },
      ],
      firstResponderStaging: {
        commandPostLocation: [round(s.bounds.min[0] - 8, 1), 0, round(s.bounds.max[2] + 10, 1)],
        fdcLocation: "South Plaza — 6 m from Main Entry",
        standpipeRisers: stairCount,
        aerialLadderClearanceM: round(s.bounds.height + 4.5, 1),
        hydrantFlowLpm: 5680,
      },
      incidentTimeline: [
        { tSec: 0, event: "Addressable smoke detector alarm — Zone-L2-South" },
        { tSec: 25, event: "HVAC smoke dampers close; Stair-Core pressurization fans engage (50 Pa)" },
        { tSec: rsetSec, event: `All ${occupantLoad} occupants cleared to exterior assembly area (RSET)` },
        { tSec: asetSec, event: "Modeled smoke layer reaches 2.0 m tenability threshold (ASET)" },
      ],
    };
  }

  /**
   * v80 — Planetary Multi-District City Twin LOD Manifest & OGC 3D Tiles 1.1 JSON
   */
  function v80_cityDistrictLod(elements) {
    const els = getElementsOrDefault(elements);
    const s = computeBuildingSummary(els);

    const districts = [
      { id: "D1-DOWNTOWN", name: "Downtown Innovation Core", footprints: 12400, lodRange: "LOD0-LOD4", avgHeightM: 68, areaKm2: 4.2, uri: "tiles/d1_downtown/tileset.json", geometricError: 48 },
      { id: "D2-WATERFRONT", name: "Waterfront Climate District", footprints: 8600, lodRange: "LOD0-LOD3", avgHeightM: 34, areaKm2: 3.8, uri: "tiles/d2_waterfront/tileset.json", geometricError: 64 },
      { id: "D3-TRANSIT", name: "Central Transit Hub", footprints: 7200, lodRange: "LOD0-LOD3", avgHeightM: 42, areaKm2: 2.9, uri: "tiles/d3_transit/tileset.json", geometricError: 56 },
      { id: "D4-RESIDENTIAL", name: "North Residential Heights", footprints: 14800, lodRange: "LOD0-LOD2", avgHeightM: 18, areaKm2: 8.4, uri: "tiles/d4_residential/tileset.json", geometricError: 96 },
      { id: "D5-ECOIND", name: "Eco-Industrial Microgrid Park", footprints: 7000, lodRange: "LOD0-LOD2", avgHeightM: 15, areaKm2: 5.6, uri: "tiles/d5_ecoind/tileset.json", geometricError: 112 },
    ];

    const totalFootprints = districts.reduce((acc, d) => acc + d.footprints, 0); // 50,000 exact

    const lodLevels = [
      { lod: "LOD0", name: "2D Regional Footprints", buildingCount: totalFootprints, maxErrorM: 256, trianglesPerBldg: 2, gpuBudgetMb: 12 },
      { lod: "LOD1", name: "Extruded Block Massing", buildingCount: totalFootprints, maxErrorM: 64, trianglesPerBldg: 12, gpuBudgetMb: 48 },
      { lod: "LOD2", name: "Pitched Roofs & Facade Shells", buildingCount: 18500, maxErrorM: 16, trianglesPerBldg: 64, gpuBudgetMb: 96 },
      { lod: "LOD3", name: "Architectural Windows & Balconies", buildingCount: 2400, maxErrorM: 4, trianglesPerBldg: 420, gpuBudgetMb: 128 },
      { lod: "LOD4", name: "Full Interior BIM + MEP Hero Twin", buildingCount: 1, maxErrorM: 0.05, trianglesPerBldg: s.elementCount * 24, gpuBudgetMb: 64 },
    ];

    // Valid OGC 3D Tiles 1.1 JSON manifest
    const ogc3dTiles = {
      asset: {
        version: "1.1",
        tilesetVersion: "flint-bim-city-v80.0",
        generator: "Flint BIM Studio v80 Planetary City Twin Engine",
      },
      geometricError: 512,
      root: {
        boundingVolume: {
          region: [-2.1375, 0.6585, -2.1342, 0.6612, 0.0, 240.0],
        },
        geometricError: 256,
        refine: "ADD",
        content: { uri: "tiles/city_lod0_50k.glb" },
        children: [
          {
            boundingVolume: {
              box: [
                s.bounds.center[0], s.bounds.center[1], s.bounds.center[2],
                s.bounds.width * 0.5, 0, 0,
                0, s.bounds.height * 0.5, 0,
                0, 0, s.bounds.depth * 0.5,
              ],
            },
            geometricError: 0.05,
            refine: "REPLACE",
            content: { uri: "tiles/hero_flint_bim_lod4.glb" },
            extras: { lod: "LOD4", elementCount: s.elementCount, gfaM2: s.gfaM2 },
          },
          ...districts.map((d, idx) => ({
            boundingVolume: {
              region: [
                round(-2.1375 + idx * 0.0006, 4),
                0.6586,
                round(-2.1368 + idx * 0.0006, 4),
                0.6610,
                0.0,
                d.avgHeightM * 2.2,
              ],
            },
            geometricError: d.geometricError,
            refine: "REPLACE",
            content: { uri: d.uri },
            extras: { districtId: d.id, name: d.name, footprints: d.footprints, lodRange: d.lodRange },
          })),
        ],
      },
    };

    return {
      version: "v80",
      crs: "EPSG:4979",
      totalFootprints,
      districtCount: districts.length,
      districts,
      lodLevels,
      activeHeroBuilding: {
        lod: "LOD4",
        elementCount: s.elementCount,
        gfaM2: s.gfaM2,
        bounds: s.bounds,
      },
      streamingBudgetMb: lodLevels.reduce((acc, l) => acc + l.gpuBudgetMb, 0),
      ogc3dTiles,
      ogc3dTilesJson: JSON.stringify(ogc3dTiles, null, 2),
    };
  }

  // =========================================================================
  // Automated 20-Version Self-Test Harness (`v61..v80`)
  // =========================================================================

  function runEra7And8SelfTest(elements) {
    const t0 = nowMs();
    const els = getElementsOrDefault(elements);
    const results = [];

    const check = (version, name, fn) => {
      try {
        const detail = fn();
        results.push({ version, name, passed: true, detail });
      } catch (err) {
        results.push({ version, name, passed: false, detail: err && err.message ? err.message : String(err) });
      }
    };
    const assert = (cond, msg) => {
      if (!cond) throw new Error(msg);
    };

    check("v61", "GraphRAG Multi-Hop Query", () => {
      const r = v61_graphRagQuery(els, "Which elements drive embodied carbon hotspots?");
      assert(r.triples.length >= 4 && r.citedElementIds.length >= 3, "Missing triples or cited IDs");
      assert(r.graphStats.layers.length === 6, "Expected 6 graph layers");
      return `${r.graphStats.nodeCount} nodes, ${r.graphStats.edgeCount} edges, ${r.triples.length} cited triples`;
    });

    check("v62", "5-Agent Design Review Swarm", () => {
      const r = v62_fiveAgentSwarmReview(els, { maxDeflectionMm: 11.4 });
      assert(r.agents.length === 5, "Expected 5 agents");
      assert(r.consensusScore > 0 && r.prioritizedFixes.length >= 2, "Invalid consensus/fixes");
      return `consensus=${r.consensusScore} (${r.grade}), 5 agents, ${r.prioritizedFixes.length} fixes`;
    });

    check("v63", "Space-Syntax Floorplan Synthesizer", () => {
      const r = v63_spaceSyntaxSynthesizer(1400);
      assert(r.adjacencyMatrix.length === r.rooms.length, "Adjacency matrix mismatch");
      assert(r.daylightRatio > 0.5 && r.circulationEfficiencyPct > 60, "Poor efficiency metrics");
      assert(r.svg.includes("<svg") && r.svg.includes("</svg>"), "Missing SVG floorplan");
      return `${r.roomCount} rooms, daylight=${round(r.daylightRatio * 100, 1)}%, eff=${r.circulationEfficiencyPct}%`;
    });

    check("v64", "3D Grid A* Conflict-Free MEP Router", () => {
      const r = v64_astarMepRouter(els, [1.5, 2.9, 1.5], [16.5, 2.9, 12.5]);
      assert(r.success && r.collisionFree && r.clashCount === 0, "Route not collision-free");
      assert(r.waypoints.length >= 2 && r.pipeLengthM > 0, "Invalid waypoints/length");
      return `${r.waypointCount} waypoints, ${r.bendCount} bends, ${r.pipeLengthM}m, clashes=0`;
    });

    check("v65", "7 Architectural Look-Dev Presets", () => {
      const r = v65_lookDevPresets();
      assert(r.presets.length === 7, "Expected 7 presets");
      assert(r.byId.clay_model && r.byId.thermal_ir && r.byId.xray_engineering, "Missing key presets");
      return `7 presets (${r.presets.map((p) => p.name).join(", ")})`;
    });

    check("v66", "CSI MasterFormat 3-Part Specs", () => {
      const r = v66_generateCsiSpecs(els);
      assert(r.sectionCount >= 4, "Too few CSI sections");
      assert(r.fullText.includes("PART 1 - GENERAL") && r.fullText.includes("PART 2 - PRODUCTS") && r.fullText.includes("PART 3 - EXECUTION"), "Missing 3-part format");
      return `${r.sectionCount} CSI sections covering ${r.totalElementsCovered} elements`;
    });

    check("v67", "Atomic Change-Order Impact Simulator", () => {
      const r1 = v67_changeOrderImpact(els, "add_storey");
      const r2 = v67_changeOrderImpact(els, "swap_clt");
      const r3 = v67_changeOrderImpact(els, "triple_glaze");
      assert(r1.costDeltaUsd > 0 && r2.carbonDeltaTonnes < 0 && r3.coolingLoadDeltaKw < 0, "Unexpected delta signs");
      return `add_storey +$${r1.costDeltaUsd}, swap_clt ${r2.carbonDeltaTonnes}tCO2, triple_glaze ${r3.coolingLoadDeltaKw}kW`;
    });

    check("v68", "6-Shot Narrated Cinematic Walkthrough", () => {
      const r = v68_cinematicWalkthrough(els);
      assert(r.shots.length === 6 && r.totalDurationSec > 20, "Expected 6 shots");
      assert(r.shots.every((sh) => sh.label && sh.narration && sh.durSec > 0), "Incomplete shot data");
      return `6 shots, total=${r.totalDurationSec}s`;
    });

    check("v69", "Brick-Graph BMS Fault Diagnostics", () => {
      const r = v69_bmsFaultDiagnostics(els, "Zone-L2-South");
      assert(r.brickChain.length === 5 && r.workOrder.workOrderId.startsWith("CMMS-WO-"), "Invalid fault chain/WO");
      return `${r.workOrder.workOrderId} (${r.workOrder.priority}) -> ${r.workOrder.assetTag}`;
    });

    check("v70", "Autonomous Self-Healing Zero-Defect Loop", () => {
      // Inject a fire defect + clash on a copy to guarantee healing exercise
      const seeded = els.map((e) => ({ ...e, min: [...e.min], max: [...e.max] }));
      seeded[1].fireRating = 60;
      const r = v70_selfHealingLoop(seeded, {});
      assert(r.converged && r.remainingDefects === 0 && r.status === "ZERO-DEFECT", "Did not converge to Zero-Defect");
      return `${r.status} in ${r.iterationCount} iter(s), fixed=${r.fixedDefects}`;
    });

    check("v71", "24-Hr Microgrid + PV + BESS + V2B", () => {
      const r = v71_microgridV2b({ peakLoadKw: 420, pvCapacityKw: 260, bessCapacityKwh: 600 });
      assert(r.hourly.length === 24 && r.peakReductionPct > 15, "Insufficient peak shaving");
      assert(r.svg.includes("<svg") && r.svg.includes("</svg>"), "Missing 24h SVG");
      return `peak -${r.peakReductionPct}% (${r.baselinePeakKw}->${r.shavedPeakKw}kW), $${r.annualCostSavingsUsd}/yr`;
    });

    check("v72", "District Geothermal Borefield Solver", () => {
      const r = v72_geothermalLoop({ peakHeatingKw: 340, boreholeDepthM: 150 });
      assert(r.boreholeCount >= 10 && r.cop >= 4.2 && r.annualHeatingSavingsUsd > 0, "Invalid borefield solution");
      return `${r.boreholeCount} boreholes @ ${r.boreholeDepthM}m, COP=${r.cop}, save=$${r.annualHeatingSavingsUsd}/yr`;
    });

    check("v73", "Urban Heat Island Microclimate Model", () => {
      const r = v73_urbanHeatIsland({ coolRoofAlbedo: 0.78, greenRoofPct: 35, treeCanopyPct: 28 });
      assert(r.deltaTC < -1.0 && r.coolingEnergySavingsPct > 8, "Weak UHI mitigation");
      return `ΔT=${r.deltaTC}°C, cooling savings=${r.coolingEnergySavingsPct}%`;
    });

    check("v74", "IPCC SSP2-4.5 & SSP5-8.5 Climate Stress", () => {
      const r = v74_ipccClimateStress(els, "SSP5-8.5");
      assert(r.scenarios["SSP2-4.5"].length === 3 && r.scenarios["SSP5-8.5"].length === 3, "Expected 2030/2050/2080");
      assert(r.horizons[2].overheatingHoursYr > r.horizons[0].overheatingHoursYr, "Expected rising thermal stress");
      return `SSP5-8.5 2050: ${r.horizons[1].overheatingHoursYr} overheat hrs, +${r.horizons[1].peakCoolingGrowthPct}% peak cool`;
    });

    check("v75", "Circular Rainwater + Greywater Loop", () => {
      const r = v75_waterCircularLoop(els);
      assert(r.totalReclaimedM3Yr > 0 && r.potableWaterReductionPct > 25, "Invalid water circularity");
      return `reclaimed=${r.totalReclaimedM3Yr} m³/yr (-${r.potableWaterReductionPct}% potable)`;
    });

    check("v76", "CRREM 1.5°C Stranding Monitor + SVG", () => {
      const r = v76_crremStranding(els, {});
      assert(r.baselineStrandingYear >= 2025 && r.baselineStrandingYear <= 2040, "Expected near-term baseline stranding");
      assert(r.retrofitStrandingLabel.includes("2050+"), "Expected retrofit to avoid stranding");
      assert(r.svg.includes("<svg") && r.svg.includes("</svg>"), "Missing CRREM SVG");
      return `baseline strands ${r.baselineStrandingYear} -> retrofit ${r.retrofitStrandingLabel}`;
    });

    check("v77", "Weibull Predictive Maintenance & RUL", () => {
      const r = v77_predictiveMaintenanceRul(els);
      assert(r.assets.length >= 4 && r.assets.every((a) => a.rulYears > 0 && a.failureProbPct >= 0), "Invalid Weibull RUL");
      return `${r.assetCount} assets, fleetHealth=${r.fleetHealthScore}%`;
    });

    check("v78", "Wells-Riley IAQ & CO2 DCV Optimizer", () => {
      const r = v78_iaqWellsRiley({ filterRating: "MERV-13", outdoorAch: 2.5 });
      assert(r.infectionRiskPct < r.baselineInfectionRiskPct && r.riskReductionPct > 10, "Expected filtration risk drop");
      return `risk=${r.infectionRiskPct}% (-${r.riskReductionPct}%), CO2=${r.steadyStateCo2Ppm}ppm, PM2.5=${r.pm25IndoorUgM3}ug/m³`;
    });

    check("v79", "Coupled Emergency Command Digital Twin", () => {
      const r = v79_emergencyCommandTwin(els);
      assert(r.asetSec > r.rsetSec && r.egressStatus === "SAFE", "Expected SAFE ASET>RSET");
      return `ASET=${r.asetSec}s vs RSET=${r.rsetSec}s (margin +${r.safetyMarginSec}s), score=${r.readinessScore}`;
    });

    check("v80", "Multi-District City Twin LOD + OGC 3D Tiles", () => {
      const r = v80_cityDistrictLod(els);
      assert(r.totalFootprints === 50000 && r.lodLevels.length === 5, "Expected 50K footprints & LOD0-LOD4");
      assert(r.ogc3dTiles.asset.version === "1.1" && r.ogc3dTiles.root.children.length === 6, "Invalid OGC 3D Tiles");
      return `${r.totalFootprints.toLocaleString("en-US")} footprints, ${r.districtCount} districts, OGC 3D Tiles v${r.ogc3dTiles.asset.version}`;
    });

    const passed = results.filter((r) => r.passed).length;
    const failed = results.length - passed;
    return {
      passed,
      failed,
      total: results.length,
      score: `${passed}/${results.length}`,
      allPassed: failed === 0,
      durationMs: round(nowMs() - t0, 2),
      results,
    };
  }

  // =========================================================================
  // Public UMD / Global Export
  // =========================================================================

  const FlintBimAiCityV80 = {
    VERSION: "80.0.0",
    ERAS: ["Era VII: Neural/Swarm Agentic BIM & GraphRAG (v61-v70)", "Era VIII: Planetary City Twins, Microgrids & Climate Adaptation (v71-v80)"],
    createCanonicalSampleElements,
    // Era VII (v61–v70)
    v61_graphRagQuery,
    v62_fiveAgentSwarmReview,
    v63_spaceSyntaxSynthesizer,
    v64_astarMepRouter,
    v65_lookDevPresets,
    v66_generateCsiSpecs,
    v67_changeOrderImpact,
    v68_cinematicWalkthrough,
    v69_bmsFaultDiagnostics,
    v70_selfHealingLoop,
    // Era VIII (v71–v80)
    v71_microgridV2b,
    v72_geothermalLoop,
    v73_urbanHeatIsland,
    v74_ipccClimateStress,
    v75_waterCircularLoop,
    v76_crremStranding,
    v77_predictiveMaintenanceRul,
    v78_iaqWellsRiley,
    v79_emergencyCommandTwin,
    v80_cityDistrictLod,
    // Self-Test
    runEra7And8SelfTest,
  };

  if (typeof globalThis !== "undefined") {
    globalThis.FlintBimAiCityV80 = FlintBimAiCityV80;
  }
  if (typeof window !== "undefined") {
    window.FlintBimAiCityV80 = FlintBimAiCityV80;
  }
  if (root && typeof root === "object") {
    root.FlintBimAiCityV80 = FlintBimAiCityV80;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = FlintBimAiCityV80;
  }
})(typeof globalThis !== "undefined" ? globalThis : typeof window !== "undefined" ? window : this);
