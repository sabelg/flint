/*
 * Flint BIM Studio v5.0 — Browser-Local OpenBIM Parser, Exporter, Binary `.flbim` Codec,
 * Web Worker Coordinator & OPFS/IndexedDB Offline Cache (examples/flint_bim/bim_io.js)
 *
 * Zero-server client-side ingestion & streaming for:
 *   1. ISO 10303-21 STEP `.ifc` (IFC2X3 / IFC4 / IFC4X3) with:
 *      - Full 3D IFCLOCALPLACEMENT + IFCAXIS2PLACEMENT3D frame chains & RTE centering
 *      - IFCTRIANGULATEDFACESET -> exact `elem.customMesh` triangle payloads
 *      - IFCFACETEDBREP / IFCPOLYGONALFACESET -> exact outer-loop mesh & tight bounds
 *      - IFCSWEPTDISKSOLID -> `elem.sweptSpine` for Mojo Bishop-frame swept pipe/rebar
 *      - IFCMAPPEDITEM / IFCREPRESENTATIONMAP geometry deduplication (`stats.mappedItemsDeduped`)
 *      - IFCMAPCONVERSION + IFCPROJECTEDCRS geolocation (`parsed.crs`)
 *      - IFCRELVOIDSELEMENT + IFCOPENINGELEMENT + IFCRELFILLSELEMENT -> `elem.openings` CSG voids
 *   2. buildingSMART IFC5 `.ifcx` (ECS JSON)
 *   3. ASCII `.dxf` 2D floorplans -> 3D extruded BIM walls
 *   4. Binary `.splat` 3D Gaussian Splat reality-capture files
 *   5. Zero-Copy Columnar Binary `.flbim` (`FLBM` v1) streaming format + CRC-32 verification
 *   6. Dedicated Web Worker (`bim_worker.js`) with graceful main-thread fallback
 *   7. OPFS (Origin Private File System) + IndexedDB offline cache for < 50 ms repeat loads
 *   8. Built-in canonical buildingSMART STEP `.ifc` sample generator (`buildCanonicalSampleIFC`)
 */
(function (root) {
  "use strict";

  const SCRIPT_DIR_URL = (function () {
    try {
      if (typeof document !== "undefined" && document.currentScript && document.currentScript.src) {
        return new URL("./", document.currentScript.src).href;
      }
    } catch (_e) { /* ignore */ }
    return "";
  })();

  const IFC_CLASSES = [
    "IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcCurtainWall",
    "IfcDoor", "IfcWindow", "IfcStair", "IfcDuctSegment", "IfcPipeSegment",
    "IfcCableCarrierSegment", "IfcFooting", "IfcRoof", "IfcEquipment",
  ];
  const DISCIPLINES = ["Architectural", "Structural", "MEP HVAC", "MEP Plumbing/Fire", "Electrical"];
  const STOREYS = ["Foundation", "Level 1", "Level 2", "Level 3", "Roof"];

  const CLASS_DEFAULTS = {
    IFCWALL:                    { disc: 0, cls: 0, shape: 0, rgb: [0.80, 0.78, 0.74], alpha: 1.0, rough: 0.80, metal: 0.0, fire: 120, load: 1 },
    IFCWALLSTANDARDCASE:        { disc: 0, cls: 0, shape: 0, rgb: [0.80, 0.78, 0.74], alpha: 1.0, rough: 0.80, metal: 0.0, fire: 120, load: 1 },
    IFCWALLELEMENTEDCASE:       { disc: 0, cls: 0, shape: 0, rgb: [0.80, 0.78, 0.74], alpha: 1.0, rough: 0.80, metal: 0.0, fire: 120, load: 1 },
    IFCSLAB:                    { disc: 1, cls: 1, shape: 0, rgb: [0.70, 0.72, 0.75], alpha: 1.0, rough: 0.82, metal: 0.0, fire: 120, load: 1 },
    IFCSLABSTANDARDCASE:        { disc: 1, cls: 1, shape: 0, rgb: [0.70, 0.72, 0.75], alpha: 1.0, rough: 0.82, metal: 0.0, fire: 120, load: 1 },
    IFCCOLUMN:                  { disc: 1, cls: 2, shape: 0, rgb: [0.32, 0.38, 0.46], alpha: 1.0, rough: 0.36, metal: 0.78, fire: 120, load: 1 },
    IFCCOLUMNSTANDARDCASE:      { disc: 1, cls: 2, shape: 0, rgb: [0.32, 0.38, 0.46], alpha: 1.0, rough: 0.36, metal: 0.78, fire: 120, load: 1 },
    IFCBEAM:                    { disc: 1, cls: 3, shape: 4, rgb: [0.28, 0.36, 0.46], alpha: 1.0, rough: 0.32, metal: 0.84, fire: 120, load: 1 },
    IFCBEAMSTANDARDCASE:        { disc: 1, cls: 3, shape: 4, rgb: [0.28, 0.36, 0.46], alpha: 1.0, rough: 0.32, metal: 0.84, fire: 120, load: 1 },
    IFCMEMBER:                  { disc: 1, cls: 3, shape: 4, rgb: [0.34, 0.42, 0.52], alpha: 1.0, rough: 0.34, metal: 0.80, fire: 120, load: 1 },
    IFCPLATE:                   { disc: 1, cls: 1, shape: 0, rgb: [0.58, 0.62, 0.68], alpha: 1.0, rough: 0.40, metal: 0.72, fire: 120, load: 1 },
    IFCREINFORCINGBAR:          { disc: 1, cls: 3, shape: 2, rgb: [0.62, 0.36, 0.24], alpha: 1.0, rough: 0.48, metal: 0.88, fire: 120, load: 1 },
    IFCCURTAINWALL:             { disc: 0, cls: 4, shape: 0, rgb: [0.42, 0.68, 0.82], alpha: 0.28, rough: 0.06, metal: 0.12, fire: 60, load: 0 },
    IFCDOOR:                    { disc: 0, cls: 5, shape: 0, rgb: [0.64, 0.44, 0.26], alpha: 1.0, rough: 0.44, metal: 0.12, fire: 60, load: 0 },
    IFCDOORSTANDARDCASE:        { disc: 0, cls: 5, shape: 0, rgb: [0.64, 0.44, 0.26], alpha: 1.0, rough: 0.44, metal: 0.12, fire: 60, load: 0 },
    IFCWINDOW:                  { disc: 0, cls: 6, shape: 0, rgb: [0.46, 0.72, 0.86], alpha: 0.32, rough: 0.06, metal: 0.12, fire: 0, load: 0 },
    IFCWINDOWSTANDARDCASE:      { disc: 0, cls: 6, shape: 0, rgb: [0.46, 0.72, 0.86], alpha: 0.32, rough: 0.06, metal: 0.12, fire: 0, load: 0 },
    IFCSTAIR:                   { disc: 0, cls: 7, shape: 6, rgb: [0.68, 0.50, 0.34], alpha: 1.0, rough: 0.56, metal: 0.05, fire: 120, load: 1 },
    IFCSTAIRFLIGHT:             { disc: 0, cls: 7, shape: 6, rgb: [0.68, 0.50, 0.34], alpha: 1.0, rough: 0.56, metal: 0.05, fire: 120, load: 1 },
    IFCRAMP:                    { disc: 0, cls: 7, shape: 0, rgb: [0.66, 0.64, 0.60], alpha: 1.0, rough: 0.74, metal: 0.0, fire: 120, load: 1 },
    IFCRAILING:                 { disc: 0, cls: 13, shape: 2, rgb: [0.54, 0.58, 0.64], alpha: 1.0, rough: 0.30, metal: 0.82, fire: 0, load: 0 },
    IFCDUCTSEGMENT:             { disc: 2, cls: 8, shape: 0, rgb: [0.18, 0.64, 0.96], alpha: 1.0, rough: 0.34, metal: 0.72, fire: 0, load: 0 },
    IFCDUCTFITTING:             { disc: 2, cls: 8, shape: 0, rgb: [0.22, 0.60, 0.92], alpha: 1.0, rough: 0.34, metal: 0.72, fire: 0, load: 0 },
    IFCFLOWSEGMENT:             { disc: 2, cls: 8, shape: 2, rgb: [0.18, 0.64, 0.96], alpha: 1.0, rough: 0.34, metal: 0.72, fire: 0, load: 0 },
    IFCPIPESEGMENT:             { disc: 3, cls: 9, shape: 2, rgb: [0.92, 0.24, 0.24], alpha: 1.0, rough: 0.28, metal: 0.68, fire: 120, load: 0 },
    IFCPIPEFITTING:             { disc: 3, cls: 9, shape: 2, rgb: [0.88, 0.28, 0.28], alpha: 1.0, rough: 0.28, metal: 0.68, fire: 120, load: 0 },
    IFCCABLECARRIERSEGMENT:     { disc: 4, cls: 10, shape: 0, rgb: [0.68, 0.34, 0.94], alpha: 1.0, rough: 0.42, metal: 0.55, fire: 60, load: 0 },
    IFCCABLECARRIERFITTING:     { disc: 4, cls: 10, shape: 0, rgb: [0.64, 0.36, 0.90], alpha: 1.0, rough: 0.42, metal: 0.55, fire: 60, load: 0 },
    IFCFOOTING:                 { disc: 1, cls: 11, shape: 0, rgb: [0.48, 0.50, 0.52], alpha: 1.0, rough: 0.90, metal: 0.0, fire: 120, load: 1 },
    IFCPILE:                    { disc: 1, cls: 11, shape: 2, rgb: [0.46, 0.48, 0.50], alpha: 1.0, rough: 0.90, metal: 0.0, fire: 120, load: 1 },
    IFCROOF:                    { disc: 0, cls: 12, shape: 0, rgb: [0.74, 0.44, 0.32], alpha: 1.0, rough: 0.76, metal: 0.0, fire: 120, load: 0 },
    IFCCOVERING:                { disc: 0, cls: 1, shape: 0, rgb: [0.86, 0.85, 0.82], alpha: 1.0, rough: 0.84, metal: 0.0, fire: 60, load: 0 },
    IFCBUILDINGELEMENTPROXY:    { disc: 2, cls: 13, shape: 0, rgb: [0.46, 0.56, 0.66], alpha: 1.0, rough: 0.44, metal: 0.55, fire: 0, load: 0 },
    IFCFURNISHINGELEMENT:       { disc: 0, cls: 13, shape: 0, rgb: [0.68, 0.56, 0.42], alpha: 1.0, rough: 0.64, metal: 0.08, fire: 0, load: 0 },
    IFCFURNITURE:               { disc: 0, cls: 13, shape: 0, rgb: [0.68, 0.56, 0.42], alpha: 1.0, rough: 0.64, metal: 0.08, fire: 0, load: 0 },
    IFCFLOWTERMINAL:            { disc: 2, cls: 13, shape: 0, rgb: [0.42, 0.58, 0.70], alpha: 1.0, rough: 0.36, metal: 0.62, fire: 0, load: 0 },
    IFCAIRTERMINAL:             { disc: 2, cls: 13, shape: 0, rgb: [0.40, 0.62, 0.78], alpha: 1.0, rough: 0.34, metal: 0.68, fire: 0, load: 0 },
    IFCPUMP:                    { disc: 3, cls: 13, shape: 2, rgb: [0.78, 0.30, 0.28], alpha: 1.0, rough: 0.36, metal: 0.72, fire: 60, load: 0 },
    IFCSANITARYTERMINAL:        { disc: 3, cls: 13, shape: 0, rgb: [0.90, 0.92, 0.94], alpha: 1.0, rough: 0.18, metal: 0.05, fire: 0, load: 0 },
    IFCENERGYCONVERSIONDEVICE:  { disc: 2, cls: 13, shape: 0, rgb: [0.38, 0.52, 0.64], alpha: 1.0, rough: 0.38, metal: 0.64, fire: 60, load: 0 },
  };

  // Unit costs (USD/m3) & embodied carbon factors (kgCO2e/m3) per cls index 0..13
  const CLS_UNIT_COST = [420, 360, 1450, 1650, 980, 1100, 920, 880, 620, 740, 520, 310, 480, 1250];
  const CLS_CARBON_M3 = [310, 340, 1420, 1520, 620, 290, 580, 360, 780, 840, 690, 320, 280, 640];

  const nowMs = () => (typeof performance !== "undefined" && performance.now ? performance.now() : Date.now());

  function makeGlobalId(expressId) {
    const chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let v = ((expressId | 0) * 2654435761) >>> 0;
    let out = "2Flt";
    for (let i = 0; i < 18; i++) {
      v = ((v * 1664525) + 1013904223) >>> 0;
      out += chars[(v >>> 26) & 63];
    }
    return out;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function computeQtoScalars(cls, x0, y0, z0, x1, y1, z1, sweptSpine) {
    const dx = Math.max(0.01, Math.abs(x1 - x0));
    const dy = Math.max(0.01, Math.abs(y1 - y0));
    const dz = Math.max(0.01, Math.abs(z1 - z0));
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

  function normalizeElement(e, idx = 0) {
    const x0 = Number.isFinite(e.x0) ? e.x0 : (e.min ? e.min[0] : 0);
    const y0 = Number.isFinite(e.y0) ? e.y0 : (e.min ? e.min[1] : 0);
    const z0 = Number.isFinite(e.z0) ? e.z0 : (e.min ? e.min[2] : 0);
    const x1 = Number.isFinite(e.x1) ? e.x1 : (e.max ? e.max[0] : x0 + 0.5);
    const y1 = Number.isFinite(e.y1) ? e.y1 : (e.max ? e.max[1] : y0 + 0.5);
    const z1 = Number.isFinite(e.z1) ? e.z1 : (e.max ? e.max[2] : z0 + 0.5);
    const mnX = Math.min(x0, x1), mxX = Math.max(x0, x1);
    const mnY = Math.min(y0, y1), mxY = Math.max(y0, y1);
    const mnZ = Math.min(z0, z1), mxZ = Math.max(z0, z1);
    const qto = computeQtoScalars(e.cls || 0, mnX, mnY, mnZ, mxX, mxY, mxZ, e.sweptSpine);
    const expressId = Number.isFinite(e.expressId) ? (e.expressId | 0) : (1000 + idx);
    const rgb = Array.isArray(e.rgb) && e.rgb.length >= 3 ? [e.rgb[0], e.rgb[1], e.rgb[2]] : [0.75, 0.75, 0.75];
    const out = {
      idx: Number.isFinite(e.idx) ? e.idx : idx,
      expressId,
      globalId: (typeof e.globalId === "string" && e.globalId.length > 0) ? e.globalId : makeGlobalId(expressId),
      name: e.name || "",
      ifcType: e.ifcType || IFC_CLASSES[e.cls || 0] || "IfcBuildingElement",
      storey: clamp(e.storey | 0, 0, 4),
      disc: clamp(e.disc | 0, 0, 4),
      cls: clamp(e.cls | 0, 0, IFC_CLASSES.length - 1),
      shape: e.shape | 0,
      phase: clamp((e.phase || 1) | 0, 1, 24),
      fire: Number.isFinite(e.fire) ? (e.fire | 0) : 0,
      load: e.load ? 1 : 0,
      clashFlag: e.clashFlag | 0,
      x0: mnX, y0: mnY, z0: mnZ,
      x1: mxX, y1: mxY, z1: mxZ,
      min: [mnX, mnY, mnZ],
      max: [mxX, mxY, mxZ],
      vol: Number.isFinite(e.vol) ? e.vol : qto.vol,
      area: Number.isFinite(e.area) ? e.area : qto.area,
      len: Number.isFinite(e.len) ? e.len : qto.len,
      cost: Number.isFinite(e.cost) ? e.cost : qto.cost,
      carbonKg: Number.isFinite(e.carbonKg) ? e.carbonKg : qto.carbonKg,
      rgb,
      alpha: Number.isFinite(e.alpha) ? e.alpha : 1.0,
      rough: Number.isFinite(e.rough) ? e.rough : 0.7,
      metal: Number.isFinite(e.metal) ? e.metal : 0.0,
      mappedGeoId: Number.isFinite(e.mappedGeoId) ? (e.mappedGeoId | 0) : 0,
    };
    if (Array.isArray(e.openings)) out.openings = e.openings;
    else if (out.cls === 0) out.openings = [];
    if (e.customMesh) out.customMesh = e.customMesh;
    if (e.sweptSpine) out.sweptSpine = e.sweptSpine;
    return out;
  }

  // ==================================================================
  // 1. ISO 10303-21 STEP Lexer & Math Helpers (Zero-Allocation Core)
  // ==================================================================
  function parseStepEntities(text) {
    const entities = new Map();
    const len = text.length;
    let i = 0;

    while (i < len) {
      // Skip whitespace & block comments
      const ch = text.charCodeAt(i);
      if (ch === 47 && i + 1 < len && text.charCodeAt(i + 1) === 42) {
        const endC = text.indexOf("*/", i + 2);
        i = endC < 0 ? len : endC + 2;
        continue;
      }
      if (ch !== 35) { // '#'
        const nextHash = text.indexOf("#", i + 1);
        if (nextHash < 0) break;
        // Skip comments if '#' was inside a comment
        const nextComment = text.indexOf("/*", i);
        if (nextComment >= 0 && nextComment < nextHash) {
          i = nextComment;
          continue;
        }
        i = nextHash;
        continue;
      }

      // Parse #id
      let j = i + 1;
      let id = 0;
      let digits = 0;
      while (j < len) {
        const d = text.charCodeAt(j) - 48;
        if (d >= 0 && d <= 9) { id = id * 10 + d; digits++; j++; }
        else break;
      }
      if (digits === 0) { i = j + 1; continue; }

      // Skip spaces to '='
      while (j < len && text.charCodeAt(j) <= 32) j++;
      if (j >= len || text.charCodeAt(j) !== 61) { i = j; continue; }
      j++;
      while (j < len && text.charCodeAt(j) <= 32) j++;

      // Parse TYPE name
      const typeStart = j;
      while (j < len) {
        const c = text.charCodeAt(j);
        if ((c >= 65 && c <= 90) || (c >= 97 && c <= 122) || (c >= 48 && c <= 57) || c === 95) j++;
        else break;
      }
      const type = text.slice(typeStart, j).toUpperCase();
      while (j < len && text.charCodeAt(j) <= 32) j++;
      if (j >= len || text.charCodeAt(j) !== 40) { i = j; continue; } // '('

      // Scan balanced (...) to terminating ';' respecting '...' strings
      const rawStart = j + 1;
      let depth = 1;
      let inStr = false;
      j++;
      let closeParen = -1;
      while (j < len) {
        const c = text.charCodeAt(j);
        if (inStr) {
          if (c === 39) {
            if (j + 1 < len && text.charCodeAt(j + 1) === 39) { j += 2; continue; }
            inStr = false;
          }
          j++;
          continue;
        }
        if (c === 39) { inStr = true; j++; continue; }
        if (c === 40) depth++;
        else if (c === 41) {
          depth--;
          if (depth === 0) { closeParen = j; j++; break; }
        }
        j++;
      }
      if (closeParen < 0) break;
      const raw = text.slice(rawStart, closeParen);
      // Advance past ';'
      while (j < len && text.charCodeAt(j) !== 59) j++;
      entities.set(id, { id, type, raw });
      i = j + 1;
    }
    return entities;
  }

  function splitStepArgs(raw) {
    const args = [];
    const len = raw.length;
    let start = 0;
    let depth = 0;
    let inStr = false;
    for (let i = 0; i < len; i++) {
      const c = raw.charCodeAt(i);
      if (inStr) {
        if (c === 39) {
          if (i + 1 < len && raw.charCodeAt(i + 1) === 39) { i++; continue; }
          inStr = false;
        }
        continue;
      }
      if (c === 39) { inStr = true; continue; }
      if (c === 40) depth++;
      else if (c === 41) depth--;
      else if (c === 44 && depth === 0) {
        args.push(raw.slice(start, i).trim());
        start = i + 1;
      }
    }
    if (start <= len) {
      const tail = raw.slice(start).trim();
      if (tail.length > 0 || args.length > 0) args.push(tail);
    }
    return args;
  }

  function unquoteStep(tok) {
    if (!tok) return "";
    const s = tok.trim();
    if (s === "$" || s === "*") return "";
    if (s.length >= 2 && s.charCodeAt(0) === 39 && s.charCodeAt(s.length - 1) === 39) {
      return s.slice(1, -1).replace(/''/g, "'");
    }
    return s;
  }

  function parseStepRef(tok) {
    if (!tok) return 0;
    const m = /#(\d+)/.exec(tok);
    return m ? Number(m[1]) : 0;
  }

  function parseStepNum(tok, fallback = 0) {
    if (!tok) return fallback;
    const s = tok.trim();
    if (s === "$" || s === "*") return fallback;
    const m = /[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?/.exec(s);
    if (!m) return fallback;
    const v = Number(m[0]);
    return Number.isFinite(v) ? v : fallback;
  }

  function getNums(s) {
    if (!s) return [];
    const matches = s.match(/[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?/g);
    return matches ? matches.map(Number) : [];
  }

  function getRefs(s) {
    if (!s) return [];
    const matches = s.match(/#(\d+)/g);
    return matches ? matches.map((r) => Number(r.slice(1))) : [];
  }

  /**
   * Parses nested STEP tuple lists like ((1.0,2.0,3.0),(4.0,5.0,6.0)) into array of number tuples.
   */
  function parseTupleList(str) {
    if (!str) return [];
    const s = str.trim();
    if (s === "$" || s === "*" || s.length < 4) return [];
    const inner = (s.charCodeAt(0) === 40 && s.charCodeAt(s.length - 1) === 41)
      ? s.slice(1, -1)
      : s;
    const out = [];
    const re = /\(([^()]+)\)/g;
    let m;
    while ((m = re.exec(inner)) !== null) {
      const nums = getNums(m[1]);
      if (nums.length > 0) out.push(nums);
    }
    return out;
  }

  // 3D Right-Handed Frame helpers (origin + orthonormal x, y, z basis vectors + scale)
  function identityFrame() {
    return { o: [0, 0, 0], x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1], s: 1.0 };
  }

  function v3Norm(v, fallback) {
    const l = Math.hypot(v[0], v[1], v[2]);
    if (l < 1e-9) return fallback.slice();
    return [v[0] / l, v[1] / l, v[2] / l];
  }

  function v3Cross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }

  function v3Dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function makeFrame(origin, axisZ, refX, scale = 1.0) {
    const z = v3Norm(axisZ || [0, 0, 1], [0, 0, 1]);
    let rx = refX ? v3Norm(refX, [1, 0, 0]) : null;
    if (!rx || Math.abs(v3Dot(rx, z)) > 0.999) {
      rx = Math.abs(z[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    }
    const dot = v3Dot(rx, z);
    const x = v3Norm([rx[0] - z[0] * dot, rx[1] - z[1] * dot, rx[2] - z[2] * dot], [1, 0, 0]);
    const y = v3Norm(v3Cross(z, x), [0, 1, 0]);
    return { o: [origin[0] || 0, origin[1] || 0, origin[2] || 0], x, y, z, s: scale || 1.0 };
  }

  function transformVec(f, v) {
    const sc = f.s || 1.0;
    return [
      (f.x[0] * v[0] + f.y[0] * v[1] + f.z[0] * v[2]) * sc,
      (f.x[1] * v[0] + f.y[1] * v[1] + f.z[1] * v[2]) * sc,
      (f.x[2] * v[0] + f.y[2] * v[1] + f.z[2] * v[2]) * sc,
    ];
  }

  function transformPt(f, p) {
    const tv = transformVec(f, p);
    return [f.o[0] + tv[0], f.o[1] + tv[1], f.o[2] + tv[2]];
  }

  function composeFrames(parent, child) {
    return {
      o: transformPt(parent, child.o),
      x: transformVec(parent, child.x),
      y: transformVec(parent, child.y),
      z: transformVec(parent, child.z),
      s: (parent.s || 1.0) * (child.s || 1.0),
    };
  }

  // Convert IFC Z-up (ix, iy, iz) -> Flint Y-up (x, y, z) = (ix, iz, -iy) (right-handed, det=+1)
  function ifcToFlint(p) {
    return [p[0], p[2], -p[1]];
  }

  function buildCustomMeshFromRaw(vertsFlint, indices, sourceType, scale, cx, cy, cz) {
    const vertCount = vertsFlint.length;
    const triCount = Math.floor(indices.length / 3);
    if (vertCount < 3 || triCount < 1) return null;

    const positions = new Float32Array(vertCount * 3);
    const normals = new Float32Array(vertCount * 3);
    const uvs = new Float32Array(vertCount * 2);
    const idxArr = new Uint32Array(triCount * 3);

    for (let i = 0; i < vertCount; i++) {
      const p = vertsFlint[i];
      const px = p[0] * scale - cx;
      const py = p[1] * scale - cy;
      const pz = p[2] * scale - cz;
      positions[i * 3 + 0] = px;
      positions[i * 3 + 1] = py;
      positions[i * 3 + 2] = pz;
      uvs[i * 2 + 0] = px * 0.5 + pz * 0.5;
      uvs[i * 2 + 1] = py * 0.5;
    }

    for (let t = 0; t < triCount; t++) {
      const a = indices[t * 3 + 0];
      const b = indices[t * 3 + 1];
      const c = indices[t * 3 + 2];
      idxArr[t * 3 + 0] = a;
      idxArr[t * 3 + 1] = b;
      idxArr[t * 3 + 2] = c;
      if (a >= vertCount || b >= vertCount || c >= vertCount) continue;
      const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
      const bx = positions[b * 3], by = positions[b * 3 + 1], bz = positions[b * 3 + 2];
      const ex1 = bx - ax, ey1 = by - ay, ez1 = bz - az;
      const ex2 = positions[c * 3] - ax, ey2 = positions[c * 3 + 1] - ay, ez2 = positions[c * 3 + 2] - az;
      const nx = ey1 * ez2 - ez1 * ey2;
      const ny = ez1 * ex2 - ex1 * ez2;
      const nz = ex1 * ey2 - ey1 * ex2;
      normals[a * 3] += nx; normals[a * 3 + 1] += ny; normals[a * 3 + 2] += nz;
      normals[b * 3] += nx; normals[b * 3 + 1] += ny; normals[b * 3 + 2] += nz;
      normals[c * 3] += nx; normals[c * 3 + 1] += ny; normals[c * 3 + 2] += nz;
    }

    for (let i = 0; i < vertCount; i++) {
      const nx = normals[i * 3], ny = normals[i * 3 + 1], nz = normals[i * 3 + 2];
      const nl = Math.hypot(nx, ny, nz);
      if (nl > 1e-8) {
        normals[i * 3] = nx / nl;
        normals[i * 3 + 1] = ny / nl;
        normals[i * 3 + 2] = nz / nl;
      } else {
        normals[i * 3 + 1] = 1.0;
      }
    }

    return { positions, normals, uvs, indices: idxArr, vertexCount: vertCount, triangleCount: triCount, sourceType };
  }

  // ==================================================================
  // 2. R3 & R4 — Exact IFC4.3 STEP Parser + CSG Voids + CRS + MappedItems
  // ==================================================================
  function parseIFC(text, filename = "model.ifc", options = {}) {
    const t0 = nowMs();
    const maxElements = Number.isFinite(options.maxElements) ? options.maxElements : 8192;
    const onProgress = typeof options.onProgress === "function" ? options.onProgress : null;

    if (onProgress) onProgress({ stage: "tokenize", percent: 15, label: "Tokenizing ISO 10303-21 STEP entities…" });
    const entities = parseStepEntities(text);

    // Caching helpers
    const ptCache = new Map();
    const dirCache = new Map();
    const frameCache = new Map();
    const ptListCache = new Map();
    const mappedGeoCache = new Map();

    const stats = {
      totalEntities: entities.size,
      elementCount: 0,
      triangulatedFaceSets: 0,
      facetedBreps: 0,
      polygonalFaceSets: 0,
      sweptDiskSolids: 0,
      extrudedSolids: 0,
      mappedItemsTotal: 0,
      mappedItemsDeduped: 0,
      uniqueMappedGeos: 0,
      openingsDetected: 0,
      openingsLinked: 0,
    };

    function readPoint(id) {
      if (ptCache.has(id)) return ptCache.get(id);
      const ent = entities.get(id);
      if (!ent || ent.type !== "IFCCARTESIANPOINT") return [0, 0, 0];
      const n = getNums(ent.raw);
      const p = [n[0] || 0, n[1] || 0, n[2] || 0];
      ptCache.set(id, p);
      return p;
    }

    function readDirection(id, fallback) {
      if (dirCache.has(id)) return dirCache.get(id);
      const ent = entities.get(id);
      if (!ent || ent.type !== "IFCDIRECTION") return fallback ? fallback.slice() : [0, 0, 1];
      const n = getNums(ent.raw);
      const d = v3Norm([n[0] || 0, n[1] || 0, n[2] || 0], fallback || [0, 0, 1]);
      dirCache.set(id, d);
      return d;
    }

    function readPointList3D(id) {
      if (ptListCache.has(id)) return ptListCache.get(id);
      const ent = entities.get(id);
      if (!ent || (ent.type !== "IFCCARTESIANPOINTLIST3D" && ent.type !== "IFCCARTESIANPOINTLIST2D")) return [];
      const args = splitStepArgs(ent.raw);
      const tuples = parseTupleList(args[0] || ent.raw);
      const pts = tuples.map((t) => [t[0] || 0, t[1] || 0, t[2] || 0]);
      ptListCache.set(id, pts);
      return pts;
    }

    function resolveFrame(id, depth = 0) {
      if (!id || depth > 24) return identityFrame();
      if (frameCache.has(id)) return frameCache.get(id);
      const ent = entities.get(id);
      if (!ent) return identityFrame();

      let frame = identityFrame();
      if (ent.type === "IFCLOCALPLACEMENT") {
        const args = splitStepArgs(ent.raw);
        const parentRef = parseStepRef(args[0]);
        const relRef = parseStepRef(args[1]);
        const local = relRef ? resolveFrame(relRef, depth + 1) : identityFrame();
        frame = parentRef ? composeFrames(resolveFrame(parentRef, depth + 1), local) : local;
      } else if (ent.type === "IFCAXIS2PLACEMENT3D") {
        const args = splitStepArgs(ent.raw);
        const o = parseStepRef(args[0]) ? readPoint(parseStepRef(args[0])) : [0, 0, 0];
        const z = parseStepRef(args[1]) ? readDirection(parseStepRef(args[1]), [0, 0, 1]) : [0, 0, 1];
        const x = parseStepRef(args[2]) ? readDirection(parseStepRef(args[2]), [1, 0, 0]) : null;
        frame = makeFrame(o, z, x, 1.0);
      } else if (ent.type === "IFCAXIS2PLACEMENT2D") {
        const args = splitStepArgs(ent.raw);
        const o = parseStepRef(args[0]) ? readPoint(parseStepRef(args[0])) : [0, 0, 0];
        const x = parseStepRef(args[1]) ? readDirection(parseStepRef(args[1]), [1, 0, 0]) : [1, 0, 0];
        frame = makeFrame([o[0], o[1], 0], [0, 0, 1], [x[0], x[1], 0], 1.0);
      } else if (
        ent.type === "IFCCARTESIANTRANSFORMATIONOPERATOR3D" ||
        ent.type === "IFCCARTESIANTRANSFORMATIONOPERATOR3DNONUNIFORM" ||
        ent.type === "IFCCARTESIANTRANSFORMATIONOPERATOR2D"
      ) {
        const args = splitStepArgs(ent.raw);
        // (Axis1, Axis2, LocalOrigin, Scale, [Axis3])
        const a1 = parseStepRef(args[0]) ? readDirection(parseStepRef(args[0]), [1, 0, 0]) : [1, 0, 0];
        const o = parseStepRef(args[2]) ? readPoint(parseStepRef(args[2])) : [0, 0, 0];
        const sc = parseStepNum(args[3], 1.0) || 1.0;
        const a3 = parseStepRef(args[4]) ? readDirection(parseStepRef(args[4]), [0, 0, 1]) : [0, 0, 1];
        frame = makeFrame(o, a3, a1, sc);
      }
      frameCache.set(id, frame);
      return frame;
    }

    // Extract CRS & Georeferencing (IFCMAPCONVERSION + IFCPROJECTEDCRS)
    const crs = {
      hasGeoref: false,
      epsg: "LOCAL",
      name: "Local Engineering Grid",
      description: "",
      geodeticDatum: "",
      verticalDatum: "",
      mapProjection: "",
      mapZone: "",
      eastings: 0.0,
      northings: 0.0,
      orthogonalHeight: 0.0,
      xAxisAbscissa: 1.0,
      xAxisOrdinate: 0.0,
      scale: 1.0,
      rteOffset: [0, 0, 0],
      unitScale: 1.0,
    };

    let explicitUnitScale = 0;

    for (const ent of entities.values()) {
      if (ent.type === "IFCPROJECTEDCRS") {
        const args = splitStepArgs(ent.raw);
        const nm = unquoteStep(args[0]);
        if (nm) {
          crs.name = nm;
          crs.epsg = nm.toUpperCase().startsWith("EPSG:") ? nm.toUpperCase() : nm;
        }
        crs.description = unquoteStep(args[1]);
        crs.geodeticDatum = unquoteStep(args[2]);
        crs.verticalDatum = unquoteStep(args[3]);
        crs.mapProjection = unquoteStep(args[4]);
        crs.mapZone = unquoteStep(args[5]);
        crs.hasGeoref = true;
      } else if (ent.type === "IFCMAPCONVERSION") {
        // (SourceCRS, TargetCRS, Eastings, Northings, OrthogonalHeight, XAxisAbscissa, XAxisOrdinate, Scale)
        const args = splitStepArgs(ent.raw);
        const targetRef = parseStepRef(args[1]);
        if (targetRef && entities.has(targetRef)) {
          const tEnt = entities.get(targetRef);
          if (tEnt.type === "IFCPROJECTEDCRS") {
            const tArgs = splitStepArgs(tEnt.raw);
            const nm = unquoteStep(tArgs[0]);
            if (nm) { crs.name = nm; crs.epsg = nm.toUpperCase().startsWith("EPSG:") ? nm.toUpperCase() : nm; }
          }
        }
        crs.eastings = parseStepNum(args[2], 0.0);
        crs.northings = parseStepNum(args[3], 0.0);
        crs.orthogonalHeight = parseStepNum(args[4], 0.0);
        crs.xAxisAbscissa = parseStepNum(args[5], 1.0);
        crs.xAxisOrdinate = parseStepNum(args[6], 0.0);
        crs.scale = parseStepNum(args[7], 1.0) || 1.0;
        crs.hasGeoref = true;
      } else if (ent.type === "IFCSIUNIT") {
        const upper = ent.raw.toUpperCase();
        if (upper.includes(".LENGTHUNIT.") && upper.includes(".METRE.")) {
          if (upper.includes(".MILLI.")) explicitUnitScale = 0.001;
          else if (upper.includes(".CENTI.")) explicitUnitScale = 0.01;
          else if (upper.includes(".DECI.")) explicitUnitScale = 0.1;
          else explicitUnitScale = 1.0;
        }
      }
    }

    // Read curve points for IFCSWEPTDISKSOLID directrix
    function extractCurvePoints(curveId, depth = 0) {
      if (!curveId || depth > 8) return [];
      const ent = entities.get(curveId);
      if (!ent) return [];
      if (ent.type === "IFCPOLYLINE") {
        const pRefs = getRefs(ent.raw);
        return pRefs.map(readPoint);
      }
      if (ent.type === "IFCINDEXEDPOLYCURVE") {
        const args = splitStepArgs(ent.raw);
        const pts = readPointList3D(parseStepRef(args[0]));
        if (!pts.length) return [];
        const segStr = args[1] || "";
        if (!segStr || segStr === "$") return pts;
        const out = [];
        const segRe = /(IFCLINEINDEX|IFCARCINDEX)\s*\(\s*\(([^)]+)\)\s*\)/gi;
        let sm;
        while ((sm = segRe.exec(segStr)) !== null) {
          const indices = getNums(sm[2]);
          for (const idx1 of indices) {
            const p = pts[Math.max(0, Math.min(pts.length - 1, (idx1 | 0) - 1))];
            if (p && (!out.length || out[out.length - 1] !== p)) out.push(p);
          }
        }
        return out.length >= 2 ? out : pts;
      }
      if (ent.type === "IFCCOMPOSITECURVE") {
        const refs = getRefs(ent.raw);
        const out = [];
        for (const r of refs) {
          const seg = entities.get(r);
          if (seg && seg.type === "IFCCOMPOSITECURVESEGMENT") {
            const sArgs = splitStepArgs(seg.raw);
            const sub = extractCurvePoints(parseStepRef(sArgs[2]), depth + 1);
            for (const p of sub) out.push(p);
          }
        }
        return out;
      }
      if (ent.type === "IFCTRIMMEDCURVE") {
        const args = splitStepArgs(ent.raw);
        return extractCurvePoints(parseStepRef(args[0]), depth + 1);
      }
      return [];
    }

    // Geometry extractor returning local-space descriptor:
    //   { kind, ptsLocal?, indices?, spineLocal?, radius?, innerRadius?, boxLocal?, mappedGeoId?, sourceType? }
    function extractGeomItem(itemId, depth = 0) {
      if (!itemId || depth > 12) return null;
      const ent = entities.get(itemId);
      if (!ent) return null;

      // 1. IFCTRIANGULATEDFACESET
      if (ent.type === "IFCTRIANGULATEDFACESET") {
        const args = splitStepArgs(ent.raw);
        const pts = readPointList3D(parseStepRef(args[0]));
        const coordIdxTuples = parseTupleList(args[3]);
        const pnIdx = args[4] && args[4] !== "$" ? getNums(args[4]) : null;
        if (pts.length >= 3 && coordIdxTuples.length >= 1) {
          const indices = [];
          for (const tri of coordIdxTuples) {
            if (tri.length < 3) continue;
            for (let k = 0; k < 3; k++) {
              let idx0 = (tri[k] | 0) - 1;
              if (pnIdx && idx0 >= 0 && idx0 < pnIdx.length) idx0 = (pnIdx[idx0] | 0) - 1;
              indices.push(clamp(idx0, 0, pts.length - 1));
            }
          }
          if (indices.length >= 3) {
            stats.triangulatedFaceSets++;
            return { kind: "mesh", sourceType: "IFCTRIANGULATEDFACESET", ptsLocal: pts, indices };
          }
        }
      }

      // 2. IFCPOLYGONALFACESET
      if (ent.type === "IFCPOLYGONALFACESET") {
        const args = splitStepArgs(ent.raw);
        const pts = readPointList3D(parseStepRef(args[0]));
        const faceRefs = getRefs(args[2] || "");
        const pnIdx = args[3] && args[3] !== "$" ? getNums(args[3]) : null;
        if (pts.length >= 3 && faceRefs.length >= 1) {
          const indices = [];
          for (const fRef of faceRefs) {
            const fEnt = entities.get(fRef);
            if (!fEnt) continue;
            const fArgs = splitStepArgs(fEnt.raw);
            const loopNums = getNums(fArgs[0] || fEnt.raw);
            if (loopNums.length < 3) continue;
            const mapped = loopNums.map((v) => {
              let idx0 = (v | 0) - 1;
              if (pnIdx && idx0 >= 0 && idx0 < pnIdx.length) idx0 = (pnIdx[idx0] | 0) - 1;
              return clamp(idx0, 0, pts.length - 1);
            });
            for (let k = 1; k + 1 < mapped.length; k++) {
              indices.push(mapped[0], mapped[k], mapped[k + 1]);
            }
          }
          if (indices.length >= 3) {
            stats.polygonalFaceSets++;
            return { kind: "mesh", sourceType: "IFCPOLYGONALFACESET", ptsLocal: pts, indices };
          }
        }
      }

      // 3. IFCFACETEDBREP / IFCSHELLBASEDSURFACEMODEL / IFCFACEBASEDSURFACEMODEL
      if (
        ent.type === "IFCFACETEDBREP" ||
        ent.type === "IFCSHELLBASEDSURFACEMODEL" ||
        ent.type === "IFCFACEBASEDSURFACEMODEL"
      ) {
        const shellRefs = getRefs(ent.raw);
        const ptsLocal = [];
        const ptIdToIdx = new Map();
        const indices = [];

        const pushPointRef = (pr) => {
          if (ptIdToIdx.has(pr)) return ptIdToIdx.get(pr);
          const idx = ptsLocal.length;
          ptsLocal.push(readPoint(pr));
          ptIdToIdx.set(pr, idx);
          return idx;
        };

        for (const sRef of shellRefs) {
          const shell = entities.get(sRef);
          if (!shell) continue;
          const faceRefs = getRefs(shell.raw);
          for (const fRef of faceRefs) {
            const face = entities.get(fRef);
            if (!face) continue;
            const boundRefs = getRefs(face.raw);
            for (const bRef of boundRefs) {
              const bound = entities.get(bRef);
              if (!bound) continue;
              // Prefer outer bound; skip inner void loops for simple triangulation
              if (bound.type === "IFCFACEBOUND" && boundRefs.length > 1) continue;
              const bArgs = splitStepArgs(bound.raw);
              const loopRef = parseStepRef(bArgs[0]);
              const sameSense = (bArgs[1] || ".T.").toUpperCase() !== ".F.";
              const loop = entities.get(loopRef);
              if (!loop || loop.type !== "IFCPOLYLOOP") continue;
              const pRefs = getRefs(loop.raw);
              if (pRefs.length < 3) continue;
              const polyIdx = pRefs.map(pushPointRef);
              if (sameSense) {
                for (let k = 1; k + 1 < polyIdx.length; k++) {
                  indices.push(polyIdx[0], polyIdx[k], polyIdx[k + 1]);
                }
              } else {
                for (let k = 1; k + 1 < polyIdx.length; k++) {
                  indices.push(polyIdx[0], polyIdx[k + 1], polyIdx[k]);
                }
              }
            }
          }
        }
        if (ptsLocal.length >= 3 && indices.length >= 3) {
          stats.facetedBreps++;
          return { kind: "mesh", sourceType: "IFCFACETEDBREP", ptsLocal, indices };
        }
      }

      // 4. IFCSWEPTDISKSOLID / IFCSWEPTDISKSOLIDPOLYGONAL
      if (ent.type === "IFCSWEPTDISKSOLID" || ent.type === "IFCSWEPTDISKSOLIDPOLYGONAL") {
        const args = splitStepArgs(ent.raw);
        const spineLocal = extractCurvePoints(parseStepRef(args[0]), depth + 1);
        const radius = Math.abs(parseStepNum(args[1], 0.08)) || 0.08;
        const innerRadius = Math.abs(parseStepNum(args[2], 0.0));
        if (spineLocal.length >= 2) {
          stats.sweptDiskSolids++;
          return { kind: "swept", sourceType: ent.type, spineLocal, radius, innerRadius };
        }
      }

      // 5. IFCMAPPEDITEM -> IFCREPRESENTATIONMAP deduplication
      if (ent.type === "IFCMAPPEDITEM") {
        const args = splitStepArgs(ent.raw);
        const repMapId = parseStepRef(args[0]);
        const targetId = parseStepRef(args[1]);
        const repMap = entities.get(repMapId);
        if (repMap && repMap.type === "IFCREPRESENTATIONMAP") {
          stats.mappedItemsTotal++;
          let cached = mappedGeoCache.get(repMapId);
          if (cached) {
            stats.mappedItemsDeduped++;
          } else {
            const rmArgs = splitStepArgs(repMap.raw);
            const originFrame = parseStepRef(rmArgs[0]) ? resolveFrame(parseStepRef(rmArgs[0]), depth + 1) : identityFrame();
            const mappedRep = extractGeomItem(parseStepRef(rmArgs[1]), depth + 1);
            cached = { originFrame, geom: mappedRep };
            mappedGeoCache.set(repMapId, cached);
            stats.uniqueMappedGeos = mappedGeoCache.size;
          }
          if (cached && cached.geom) {
            const targetFrame = targetId ? resolveFrame(targetId, depth + 1) : identityFrame();
            const mapFrame = composeFrames(targetFrame, cached.originFrame);
            return {
              kind: "mapped",
              mappedGeoId: repMapId,
              mapFrame,
              inner: cached.geom,
            };
          }
        }
      }

      // 6. IFCEXTRUDEDAREASOLID
      if (ent.type === "IFCEXTRUDEDAREASOLID") {
        const args = splitStepArgs(ent.raw);
        const prof = entities.get(parseStepRef(args[0]));
        const posFrame = parseStepRef(args[1]) ? resolveFrame(parseStepRef(args[1]), depth + 1) : identityFrame();
        const extDir = parseStepRef(args[2]) ? readDirection(parseStepRef(args[2]), [0, 0, 1]) : [0, 0, 1];
        const depthVal = Math.max(0.02, Math.abs(parseStepNum(args[3], 3.0)));
        let minPx = -0.5, maxPx = 0.5, minPy = -0.5, maxPy = 0.5;
        let isCircle = false;

        if (prof && prof.type === "IFCRECTANGLEPROFILEDEF") {
          const pArgs = splitStepArgs(prof.raw);
          const sx = Math.abs(parseStepNum(pArgs[3], 2.0)) || 2.0;
          const sy = Math.abs(parseStepNum(pArgs[4], 0.3)) || 0.3;
          const pPos = parseStepRef(pArgs[2]) ? resolveFrame(parseStepRef(pArgs[2]), depth + 1) : identityFrame();
          minPx = pPos.o[0] - sx * 0.5; maxPx = pPos.o[0] + sx * 0.5;
          minPy = pPos.o[1] - sy * 0.5; maxPy = pPos.o[1] + sy * 0.5;
        } else if (prof && (prof.type === "IFCCIRCLEPROFILEDEF" || prof.type === "IFCCIRCLEHOLLOWPROFILEDEF")) {
          const pArgs = splitStepArgs(prof.raw);
          const rad = Math.abs(parseStepNum(pArgs[3], 0.25)) || 0.25;
          const pPos = parseStepRef(pArgs[2]) ? resolveFrame(parseStepRef(pArgs[2]), depth + 1) : identityFrame();
          minPx = pPos.o[0] - rad; maxPx = pPos.o[0] + rad;
          minPy = pPos.o[1] - rad; maxPy = pPos.o[1] + rad;
          isCircle = true;
        } else if (prof && (prof.type === "IFCARBITRARYCLOSEDPROFILEDEF" || prof.type === "IFCARBITRARYPROFILEDEFWITHVOIDS")) {
          const pArgs = splitStepArgs(prof.raw);
          const pts = extractCurvePoints(parseStepRef(pArgs[2]), depth + 1);
          if (pts.length >= 2) {
            minPx = Infinity; maxPx = -Infinity; minPy = Infinity; maxPy = -Infinity;
            for (const p of pts) {
              if (p[0] < minPx) minPx = p[0];
              if (p[0] > maxPx) maxPx = p[0];
              if (p[1] < minPy) minPy = p[1];
              if (p[1] > maxPy) maxPy = p[1];
            }
          }
        } else if (prof && (prof.type === "IFCISHAPEPROFILEDEF" || prof.type === "IFCLSHAPEPROFILEDEF" || prof.type === "IFCTSHAPEPROFILEDEF")) {
          const pArgs = splitStepArgs(prof.raw);
          const sx = Math.abs(parseStepNum(pArgs[3], 0.25)) || 0.25;
          const sy = Math.abs(parseStepNum(pArgs[4], 0.40)) || 0.40;
          minPx = -sx * 0.5; maxPx = sx * 0.5;
          minPy = -sy * 0.5; maxPy = sy * 0.5;
        }

        // Compute 8 corners extruded along extDir * depthVal in posFrame space
        const dx = extDir[0] * depthVal, dy = extDir[1] * depthVal, dz = extDir[2] * depthVal;
        const baseCorners = [
          [minPx, minPy, 0], [maxPx, minPy, 0], [maxPx, maxPy, 0], [minPx, maxPy, 0],
        ];
        const corners = [];
        for (const c of baseCorners) {
          corners.push(transformPt(posFrame, c));
          corners.push(transformPt(posFrame, [c[0] + dx, c[1] + dy, c[2] + dz]));
        }
        stats.extrudedSolids++;
        return { kind: "corners", sourceType: "IFCEXTRUDEDAREASOLID", corners, isCircle };
      }

      // 7. IFCBOUNDINGBOX
      if (ent.type === "IFCBOUNDINGBOX") {
        const args = splitStepArgs(ent.raw);
        const o = parseStepRef(args[0]) ? readPoint(parseStepRef(args[0])) : [0, 0, 0];
        const sx = Math.abs(parseStepNum(args[1], 1.0));
        const sy = Math.abs(parseStepNum(args[2], 1.0));
        const sz = Math.abs(parseStepNum(args[3], 1.0));
        const corners = [
          [o[0], o[1], o[2]],
          [o[0] + sx, o[1] + sy, o[2] + sz],
        ];
        return { kind: "corners", sourceType: "IFCBOUNDINGBOX", corners };
      }

      // 8. IFCBOOLEANCLIPPINGRESULT / IFCBOOLEANRESULT -> follow FirstOperand
      if (ent.type === "IFCBOOLEANCLIPPINGRESULT" || ent.type === "IFCBOOLEANRESULT") {
        const args = splitStepArgs(ent.raw);
        return extractGeomItem(parseStepRef(args[1]), depth + 1);
      }

      // 9. IFCPRODUCTDEFINITIONSHAPE -> prioritize 3D Body representation over 2D Axis/FootPrint
      if (ent.type === "IFCPRODUCTDEFINITIONSHAPE") {
        const args = splitStepArgs(ent.raw);
        const repRefs = getRefs(args[2] || ent.raw);
        const scored = [];
        for (const r of repRefs) {
          const rep = entities.get(r);
          if (!rep) continue;
          const rArgs = splitStepArgs(rep.raw);
          const repIdStr = unquoteStep(rArgs[1]).toUpperCase();
          const repTypeStr = unquoteStep(rArgs[2]).toUpperCase();
          let prio = 5;
          if (repIdStr === "BODY" || repTypeStr.includes("SWEPTSOLID") || repTypeStr.includes("BREP") || repTypeStr.includes("TESSELLATION") || repTypeStr.includes("CSG")) prio = 0;
          else if (repTypeStr.includes("MAPPEDREPRESENTATION")) prio = 1;
          else if (repTypeStr.includes("ADVANCEDSWEPT")) prio = 1;
          else if (repIdStr === "BOX" || repTypeStr === "BOUNDINGBOX") prio = 8;
          else if (repIdStr === "AXIS" || repIdStr === "FOOTPRINT" || repTypeStr.includes("CURVE2D")) prio = 20;
          scored.push({ r, prio });
        }
        scored.sort((a, b) => a.prio - b.prio);
        for (const s of scored) {
          if (s.prio >= 20) continue; // skip pure 2D axis lines
          const res = extractGeomItem(s.r, depth + 1);
          if (res) return res;
        }
        return null;
      }

      // 10. IFCSHAPEREPRESENTATION or generic wrapper
      if (ent.type === "IFCSHAPEREPRESENTATION") {
        const args = splitStepArgs(ent.raw);
        const itemRefs = getRefs(args[3] || ent.raw);
        for (const ir of itemRefs) {
          const res = extractGeomItem(ir, depth + 1);
          if (res) return res;
        }
        return null;
      }

      const refs = getRefs(ent.raw);
      for (const r of refs) {
        const res = extractGeomItem(r, depth + 1);
        if (res) return res;
      }
      return null;
    }

    // Resolve a geometry descriptor into world-space Flint Y-up points/bounds
    function materializeGeomInWorld(geom, objFrame) {
      let curGeom = geom;
      let frame = objFrame;
      let mappedGeoId = 0;
      let guard = 0;
      while (curGeom && curGeom.kind === "mapped" && guard < 8) {
        mappedGeoId = curGeom.mappedGeoId || mappedGeoId;
        frame = composeFrames(frame, curGeom.mapFrame);
        curGeom = curGeom.inner;
        guard++;
      }
      if (!curGeom) return null;

      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
      const expand = (p) => {
        if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
        if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
        if (p[2] < minZ) minZ = p[2]; if (p[2] > maxZ) maxZ = p[2];
      };

      if (curGeom.kind === "mesh") {
        const vertsFlint = new Array(curGeom.ptsLocal.length);
        for (let i = 0; i < curGeom.ptsLocal.length; i++) {
          const wp = ifcToFlint(transformPt(frame, curGeom.ptsLocal[i]));
          vertsFlint[i] = wp;
          expand(wp);
        }
        return {
          x0: minX, y0: minY, z0: minZ, x1: maxX, y1: maxY, z1: maxZ,
          mappedGeoId,
          rawMesh: { vertsFlint, indices: curGeom.indices, sourceType: curGeom.sourceType },
        };
      }

      if (curGeom.kind === "swept") {
        const spineFlint = new Array(curGeom.spineLocal.length);
        const rad = curGeom.radius * (frame.s || 1.0);
        const inRad = (curGeom.innerRadius || 0) * (frame.s || 1.0);
        for (let i = 0; i < curGeom.spineLocal.length; i++) {
          const wp = ifcToFlint(transformPt(frame, curGeom.spineLocal[i]));
          spineFlint[i] = wp;
          expand([wp[0] - rad, wp[1] - rad, wp[2] - rad]);
          expand([wp[0] + rad, wp[1] + rad, wp[2] + rad]);
        }
        return {
          x0: minX, y0: minY, z0: minZ, x1: maxX, y1: maxY, z1: maxZ,
          mappedGeoId,
          rawSwept: { spineFlint, radius: rad, innerRadius: inRad },
        };
      }

      if (curGeom.kind === "corners") {
        for (const c of curGeom.corners) {
          expand(ifcToFlint(transformPt(frame, c)));
        }
        return {
          x0: minX, y0: minY, z0: minZ, x1: maxX, y1: maxY, z1: maxZ,
          mappedGeoId,
          isCircle: curGeom.isCircle,
        };
      }

      return null;
    }

    if (onProgress) onProgress({ stage: "relations", percent: 35, label: "Linking IFCRELVOIDSELEMENT openings & storeys…" });

    // R4: Collect IFCRELVOIDSELEMENT (hostId -> [openingIds]) and IFCRELFILLSELEMENT (openingId -> fillerType)
    const hostToOpenings = new Map();
    const openingFillerKind = new Map();
    for (const ent of entities.values()) {
      if (ent.type === "IFCRELVOIDSELEMENT") {
        const args = splitStepArgs(ent.raw);
        const hostId = parseStepRef(args[4]);
        const openId = parseStepRef(args[5]);
        if (hostId && openId) {
          let list = hostToOpenings.get(hostId);
          if (!list) { list = []; hostToOpenings.set(hostId, list); }
          list.push(openId);
        }
      } else if (ent.type === "IFCRELFILLSELEMENT") {
        const args = splitStepArgs(ent.raw);
        const openId = parseStepRef(args[4]);
        const fillerId = parseStepRef(args[5]);
        const filler = entities.get(fillerId);
        if (openId && filler) {
          if (filler.type.includes("DOOR")) openingFillerKind.set(openId, "door");
          else if (filler.type.includes("WINDOW")) openingFillerKind.set(openId, "window");
          else openingFillerKind.set(openId, "void");
        }
      }
    }

    // Parse IFCOPENINGELEMENT world-space bounds
    const openingsMap = new Map();
    for (const ent of entities.values()) {
      if (ent.type !== "IFCOPENINGELEMENT") continue;
      const args = splitStepArgs(ent.raw);
      const globalId = unquoteStep(args[0]) || makeGlobalId(ent.id);
      const name = unquoteStep(args[2]);
      const objType = unquoteStep(args[4]);
      const placeRef = parseStepRef(args[5]);
      const repRef = parseStepRef(args[6]);
      const frame = placeRef ? resolveFrame(placeRef) : identityFrame();
      const geom = repRef ? extractGeomItem(repRef) : null;
      const mat = geom ? materializeGeomInWorld(geom, frame) : null;
      if (!mat) continue;
      let kind = openingFillerKind.get(ent.id) || "void";
      const hint = `${name} ${objType}`.toUpperCase();
      if (kind === "void") {
        if (hint.includes("DOOR")) kind = "door";
        else if (hint.includes("WIN")) kind = "window";
      }
      openingsMap.set(ent.id, {
        openingId: ent.id,
        globalId,
        name,
        kind,
        x0: mat.x0, y0: mat.y0, z0: mat.z0,
        x1: mat.x1, y1: mat.y1, z1: mat.z1,
      });
      stats.openingsDetected++;
    }

    if (onProgress) onProgress({ stage: "geometry", percent: 55, label: "Extracting IFC4.3 B-Rep, meshes & swept spines…" });

    // Extract all building elements
    const rawElems = [];
    for (const ent of entities.values()) {
      const spec = CLASS_DEFAULTS[ent.type];
      if (!spec) continue;
      const args = splitStepArgs(ent.raw);
      const globalId = unquoteStep(args[0]) || makeGlobalId(ent.id);
      const name = unquoteStep(args[2]);
      // Standard IfcProduct attribute positions:
      // 0:GlobalId, 1:OwnerHistory, 2:Name, 3:Description, 4:ObjectType, 5:ObjectPlacement, 6:Representation
      const placeRef = parseStepRef(args[5]);
      const repRef = parseStepRef(args[6]);
      // Fallback for compact v2-style synthetic lines that omitted intermediate '$' slots
      const fallbackRefs = (!placeRef && !repRef) ? getRefs(ent.raw) : null;
      const resolvedPlaceRef = placeRef || (fallbackRefs && fallbackRefs.length >= 2 ? fallbackRefs[1] : 0);
      const resolvedRepRef = repRef || (fallbackRefs && fallbackRefs.length >= 3 ? fallbackRefs[2] : 0);

      const frame = resolvedPlaceRef ? resolveFrame(resolvedPlaceRef) : identityFrame();
      const geom = resolvedRepRef ? extractGeomItem(resolvedRepRef) : null;
      const mat = geom ? materializeGeomInWorld(geom, frame) : null;

      let x0, y0, z0, x1, y1, z1;
      if (mat && Number.isFinite(mat.x0)) {
        x0 = mat.x0; y0 = mat.y0; z0 = mat.z0;
        x1 = mat.x1; y1 = mat.y1; z1 = mat.z1;
      } else {
        const pF = ifcToFlint(frame.o);
        const sx = spec.cls === 1 ? 6.0 : spec.cls === 2 ? 0.5 : 3.0;
        const sy = spec.cls === 1 ? 6.0 : spec.cls === 2 ? 0.5 : 0.35;
        const sz = spec.cls === 1 ? 0.3 : 3.2;
        x0 = pF[0] - sx * 0.5; x1 = pF[0] + sx * 0.5;
        y0 = pF[1]; y1 = pF[1] + sz;
        z0 = pF[2] - sy * 0.5; z1 = pF[2] + sy * 0.5;
      }

      rawElems.push({
        expressId: ent.id,
        globalId,
        name,
        ifcType: ent.type,
        spec,
        shape: mat && mat.rawSwept ? 2 : (mat && mat.isCircle ? 2 : spec.shape),
        x0, y0, z0, x1, y1, z1,
        mappedGeoId: mat ? (mat.mappedGeoId || 0) : 0,
        rawMesh: mat ? mat.rawMesh : null,
        rawSwept: mat ? mat.rawSwept : null,
      });
      if (rawElems.length >= maxElements) break;
    }

    if (!rawElems.length) {
      return {
        elems: [], elements: [], crs, stats,
        openingsCount: 0, mappedItemsDeduped: 0,
        filename, format: "ifc", parseMs: nowMs() - t0,
      };
    }

    // Automatic mm->m scaling + Relative-to-Eye (RTE) Floating-Origin centering
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const e of rawElems) {
      if (e.x0 < minX) minX = e.x0; if (e.x1 > maxX) maxX = e.x1;
      if (e.y0 < minY) minY = e.y0; if (e.y1 > maxY) maxY = e.y1;
      if (e.z0 < minZ) minZ = e.z0; if (e.z1 > maxZ) maxZ = e.z1;
    }
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
    const scale = explicitUnitScale > 0 ? explicitUnitScale : (span > 250 ? 0.001 : 1.0);
    const cx = (minX + maxX) * 0.5 * scale;
    const cy = minY * scale;
    const cz = (minZ + maxZ) * 0.5 * scale;

    crs.rteOffset = [cx, cy, cz];
    crs.unitScale = scale;

    if (onProgress) onProgress({ stage: "finalize", percent: 80, label: "Applying RTE centering & projecting CSG openings…" });

    const elems = rawElems.map((e, i) => {
      const x0 = e.x0 * scale - cx, x1 = e.x1 * scale - cx;
      const y0 = e.y0 * scale - cy, y1 = e.y1 * scale - cy;
      const z0 = e.z0 * scale - cz, z1 = e.z1 * scale - cz;
      const storey = clamp(Math.floor((y0 + 0.5) / 3.8) + 1, 0, 4);
      const phase = clamp(storey * 4 + e.spec.disc * 2 + (i % 3), 1, 24);

      let customMesh = null;
      if (e.rawMesh) {
        customMesh = buildCustomMeshFromRaw(
          e.rawMesh.vertsFlint, e.rawMesh.indices, e.rawMesh.sourceType, scale, cx, cy, cz
        );
      }

      let sweptSpine = null;
      if (e.rawSwept && e.rawSwept.spineFlint.length >= 2) {
        const pts = [];
        const flat = new Float32Array(e.rawSwept.spineFlint.length * 3);
        let arcLen = 0;
        for (let k = 0; k < e.rawSwept.spineFlint.length; k++) {
          const sp = e.rawSwept.spineFlint[k];
          const px = sp[0] * scale - cx;
          const py = sp[1] * scale - cy;
          const pz = sp[2] * scale - cz;
          pts.push([px, py, pz]);
          flat[k * 3 + 0] = px;
          flat[k * 3 + 1] = py;
          flat[k * 3 + 2] = pz;
          if (k > 0) {
            const prev = pts[k - 1];
            arcLen += Math.hypot(px - prev[0], py - prev[1], pz - prev[2]);
          }
        }
        sweptSpine = {
          points: pts,
          flatPoints: flat,
          radius: Math.max(0.005, e.rawSwept.radius * scale),
          innerRadius: Math.max(0.0, e.rawSwept.innerRadius * scale),
          pointCount: pts.length,
          length: arcLen,
        };
      }

      // Project linked IFCRELVOIDSELEMENT openings onto wall local (u, v) coordinates
      const linkedOpenIds = hostToOpenings.get(e.expressId);
      let openings = e.spec.cls === 0 ? [] : undefined;
      if (linkedOpenIds && linkedOpenIds.length > 0) {
        openings = [];
        const spanX = Math.max(1e-4, x1 - x0);
        const spanY = Math.max(1e-4, y1 - y0);
        const spanZ = Math.max(1e-4, z1 - z0);
        const useX = spanX >= spanZ;
        const wMinU = useX ? x0 : z0;
        const wSpanU = useX ? spanX : spanZ;

        for (const oid of linkedOpenIds) {
          const op = openingsMap.get(oid);
          if (!op) continue;
          const ox0 = op.x0 * scale - cx, ox1 = op.x1 * scale - cx;
          const oy0 = op.y0 * scale - cy, oy1 = op.y1 * scale - cy;
          const oz0 = op.z0 * scale - cz, oz1 = op.z1 * scale - cz;
          const oMinU = useX ? ox0 : oz0;
          const oMaxU = useX ? ox1 : oz1;
          const u0 = clamp((oMinU - wMinU) / wSpanU, 0.0, 1.0);
          const u1 = clamp((oMaxU - wMinU) / wSpanU, 0.0, 1.0);
          const v0 = clamp((oy0 - y0) / spanY, 0.0, 1.0);
          const v1 = clamp((oy1 - y0) / spanY, 0.0, 1.0);
          if (u1 > u0 + 0.005 && v1 > v0 + 0.005) {
            openings.push({
              u0: Number(u0.toFixed(4)),
              v0: Number(v0.toFixed(4)),
              u1: Number(u1.toFixed(4)),
              v1: Number(v1.toFixed(4)),
              openingId: op.openingId,
              globalId: op.globalId,
              kind: op.kind,
              widthM: Number((oMaxU - oMinU).toFixed(3)),
              heightM: Number((oy1 - oy0).toFixed(3)),
              sillM: Number(Math.max(0, oy0 - y0).toFixed(3)),
              min: [ox0, oy0, oz0],
              max: [ox1, oy1, oz1],
            });
            stats.openingsLinked++;
          }
        }
      }

      return normalizeElement({
        idx: i,
        expressId: e.expressId,
        globalId: e.globalId,
        name: e.name,
        ifcType: e.ifcType,
        storey,
        disc: e.spec.disc,
        cls: e.spec.cls,
        shape: e.shape,
        phase,
        fire: e.spec.fire,
        load: e.spec.load,
        x0, y0, z0, x1, y1, z1,
        rgb: e.spec.rgb,
        alpha: e.spec.alpha,
        rough: e.spec.rough,
        metal: e.spec.metal,
        mappedGeoId: e.mappedGeoId,
        openings,
        customMesh,
        sweptSpine,
      }, i);
    });

    stats.elementCount = elems.length;
    const parseMs = nowMs() - t0;

    // Attach metadata onto elems array for v2 callers using parseIfcStepText()
    elems.crs = crs;
    elems.stats = stats;
    elems.openingsCount = stats.openingsLinked;

    return {
      elems,
      elements: elems,
      crs,
      stats,
      openingsCount: stats.openingsLinked,
      mappedItemsDeduped: stats.mappedItemsDeduped,
      filename,
      format: "ifc",
      parseMs,
    };
  }

  /**
   * Backward-compatible v2 API: returns the Array of parsed IFC elements.
   */
  function parseIfcStepText(text) {
    return parseIFC(text).elems;
  }

  // ==================================================================
  // 3. IFC5 `.ifcx`, ASCII `.dxf`, and Binary `.splat` Parsers
  // ==================================================================
  function parseIFCX(text, filename = "model.ifcx") {
    const t0 = nowMs();
    const doc = typeof text === "string" ? JSON.parse(text) : text;
    const nodes = Array.isArray(doc.data) ? doc.data : (Array.isArray(doc.elements) ? doc.elements : []);
    const out = [];
    for (let i = 0; i < nodes.length && out.length < 8192; i++) {
      const n = nodes[i];
      const attrs = n.attributes || n.components || n;
      const clsName = String(attrs["bsi::ifc::class"] || attrs.ifcClass || "IfcWall").toUpperCase();
      const spec = CLASS_DEFAULTS[clsName] || CLASS_DEFAULTS.IFCWALL;
      const bb = attrs["flint::bim::aabb"] || attrs["usd::geom::bbox"] || attrs.aabb;
      if (!bb || !bb.min || !bb.max) continue;
      out.push(normalizeElement({
        idx: out.length,
        expressId: Number(attrs.expressId || (2001 + i)),
        globalId: attrs.globalId || undefined,
        name: attrs.name || n.path || "",
        storey: clamp(Number(attrs.storey ?? Math.floor((bb.min[1] + 0.5) / 4) + 1), 0, 4),
        disc: Number.isFinite(attrs.discipline) ? attrs.discipline : spec.disc,
        cls: Number.isFinite(attrs.cls) ? attrs.cls : spec.cls,
        shape: Number.isFinite(attrs.shape) ? attrs.shape : spec.shape,
        phase: clamp(Number(attrs.phaseWeek || 12), 1, 24),
        fire: Number(attrs["bsi::ifc::prop::FireRating"] ?? spec.fire),
        load: Number(attrs["bsi::ifc::prop::LoadBearing"] ?? spec.load),
        x0: bb.min[0], y0: bb.min[1], z0: bb.min[2],
        x1: bb.max[0], y1: bb.max[1], z1: bb.max[2],
        rgb: attrs.color || spec.rgb,
        alpha: Number.isFinite(attrs.opacity) ? attrs.opacity : spec.alpha,
        rough: spec.rough,
        metal: spec.metal,
        openings: Array.isArray(attrs["flint::bim::openings"]) ? attrs["flint::bim::openings"] : undefined,
        sweptSpine: attrs["flint::bim::sweptSpine"] || undefined,
      }, out.length));
    }
    const crs = (doc.header && doc.header.crs) ? doc.header.crs : {
      hasGeoref: false, epsg: "LOCAL", eastings: 0, northings: 0, orthogonalHeight: 0, scale: 1.0,
    };
    return {
      elems: out, elements: out, crs,
      stats: { elementCount: out.length, mappedItemsDeduped: 0, openingsLinked: 0 },
      filename, format: "ifcx", parseMs: nowMs() - t0,
    };
  }

  function parseIfcxJsonText(text) {
    return parseIFCX(text).elems;
  }

  function parseDXF(text, filename = "floorplan.dxf") {
    const t0 = nowMs();
    const lines = text.split(/\r?\n/);
    const segs = [];
    for (let i = 0; i < lines.length - 1; i++) {
      if (lines[i].trim().toUpperCase() === "LINE") {
        let x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        for (let k = i + 1; k < Math.min(lines.length - 1, i + 40); k += 2) {
          const code = lines[k].trim();
          const val = parseFloat(lines[k + 1]);
          if (code === "0") break;
          if (code === "10") x1 = val;
          else if (code === "20") y1 = val;
          else if (code === "11") x2 = val;
          else if (code === "21") y2 = val;
        }
        if (Math.hypot(x2 - x1, y2 - y1) > 0.05) segs.push([x1, y1, x2, y2]);
      }
    }
    if (!segs.length) {
      return {
        elems: [], elements: [],
        crs: { hasGeoref: false, epsg: "LOCAL", eastings: 0, northings: 0, orthogonalHeight: 0, scale: 1.0 },
        stats: { elementCount: 0, mappedItemsDeduped: 0, openingsLinked: 0 },
        filename, format: "dxf", parseMs: nowMs() - t0,
      };
    }
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [a, b, c, d] of segs) {
      minX = Math.min(minX, a, c); maxX = Math.max(maxX, a, c);
      minY = Math.min(minY, b, d); maxY = Math.max(maxY, b, d);
    }
    const span = Math.max(maxX - minX, maxY - minY);
    const s = span > 200 ? 0.001 : 1.0;
    const cx = (minX + maxX) * 0.5 * s, cy = (minY + maxY) * 0.5 * s;
    const out = [normalizeElement({
      idx: 0, expressId: 3000, storey: 0, disc: 1, cls: 1, shape: 0, phase: 2, fire: 120, load: 1,
      x0: (minX * s - cx) - 0.6, y0: -0.35, z0: (minY * s - cy) - 0.6,
      x1: (maxX * s - cx) + 0.6, y1: 0.0, z1: (maxY * s - cy) + 0.6,
      rgb: [0.68, 0.70, 0.74], alpha: 1.0, rough: 0.84, metal: 0.0,
    }, 0)];
    segs.slice(0, 2000).forEach(([a, b, c, d], idx) => {
      const ax = a * s - cx, az = b * s - cy, bx = c * s - cx, bz = d * s - cy;
      const thick = 0.24;
      out.push(normalizeElement({
        idx: idx + 1, expressId: 3001 + idx, storey: 1, disc: 0, cls: 0, shape: 0,
        phase: 8 + (idx % 8), fire: 120, load: 1,
        x0: Math.min(ax, bx) - thick * 0.5, y0: 0.0, z0: Math.min(az, bz) - thick * 0.5,
        x1: Math.max(ax, bx) + thick * 0.5, y1: 3.4, z1: Math.max(az, bz) + thick * 0.5,
        rgb: [0.82, 0.80, 0.76], alpha: 1.0, rough: 0.80, metal: 0.0,
      }, idx + 1));
    });
    return {
      elems: out, elements: out,
      crs: { hasGeoref: false, epsg: "LOCAL", eastings: 0, northings: 0, orthogonalHeight: 0, scale: 1.0, rteOffset: [cx, 0, cy], unitScale: s },
      stats: { elementCount: out.length, mappedItemsDeduped: 0, openingsLinked: 0 },
      filename, format: "dxf", parseMs: nowMs() - t0,
    };
  }

  function parseDxfText(text) {
    return parseDXF(text).elems;
  }

  /**
   * Parses binary `.splat` (32 bytes/splat) into Flint 3DGS Float32Array (16 floats/splat).
   */
  function parseSplat(arrayBuffer, maxCount = 24000) {
    const ab = arrayBuffer instanceof ArrayBuffer
      ? arrayBuffer
      : (arrayBuffer && arrayBuffer.buffer ? arrayBuffer.buffer.slice(arrayBuffer.byteOffset, arrayBuffer.byteOffset + arrayBuffer.byteLength) : new ArrayBuffer(0));
    const count = Math.min(maxCount, Math.floor(ab.byteLength / 32));
    const f32 = new Float32Array(ab, 0, count * 8);
    const u8 = new Uint8Array(ab, 0, count * 32);
    const out = new Float32Array(count * 16);
    const invSh = 3.5449077;
    for (let i = 0; i < count; i++) {
      const fb = i * 8, ub = i * 32, ob = i * 16;
      out[ob + 0] = f32[fb + 0];
      out[ob + 1] = f32[fb + 1];
      out[ob + 2] = f32[fb + 2];
      out[ob + 3] = (u8[ub + 27] || 200) / 255.0;
      const sx = clamp(f32[fb + 3] || 0.08, 0.01, 2.0);
      const sy = clamp(f32[fb + 4] || 0.08, 0.01, 2.0);
      const sz = clamp(f32[fb + 5] || 0.08, 0.01, 2.0);
      out[ob + 4] = sx * sx; out[ob + 5] = 0; out[ob + 6] = 0; out[ob + 7] = sy * sy;
      out[ob + 8] = 0; out[ob + 9] = sz * sz; out[ob + 10] = 0; out[ob + 11] = 0;
      out[ob + 12] = ((u8[ub + 24] / 255.0) - 0.5) * invSh;
      out[ob + 13] = ((u8[ub + 25] / 255.0) - 0.5) * invSh;
      out[ob + 14] = ((u8[ub + 26] / 255.0) - 0.5) * invSh;
      out[ob + 15] = 0;
    }
    return { data: out, count };
  }

  // ==================================================================
  // 4. R4 — Canonical buildingSMART ISO 10303-21 STEP Sample Generator
  // ==================================================================
  const CANONICAL_SAMPLE_PRESETS = [
    "AC20-FZK-Haus (CSG Voids)",
    "Duplex_A (Federated MEP)",
    "Bent Rebar & Pipe Gallery (SweptDiskSolid)",
  ];

  function buildCanonicalSampleIFC(presetName = "AC20-FZK-Haus (CSG Voids)") {
    const key = String(presetName || "").toLowerCase();
    const lines = [];
    let nextId = 10;
    const emit = (body) => {
      const id = nextId++;
      lines.push(`#${id}=${body};`);
      return id;
    };

    const header = (name, desc) => [
      "ISO-10303-21;",
      "HEADER;",
      `FILE_DESCRIPTION(('ViewDefinition [ReferenceView_V1.2]','${desc}'),'2;1');`,
      `FILE_NAME('${name}.ifc','2026-01-01T12:00:00',('Flint BIM Studio'),('Flint Engine v5'),'Flint STEP Emitter 5.0','Flint BIM Studio','');`,
      "FILE_SCHEMA(('IFC4X3_ADD2'));",
      "ENDSEC;",
      "DATA;",
    ];

    const addPt = (x, y, z) => emit(`IFCCARTESIANPOINT((${x.toFixed(4)},${y.toFixed(4)},${z.toFixed(4)}))`);
    const addDir = (x, y, z) => emit(`IFCDIRECTION((${x.toFixed(4)},${y.toFixed(4)},${z.toFixed(4)}))`);
    const addAxis3D = (x, y, z, ax = null, rx = null) => {
      const p = addPt(x, y, z);
      const a = ax ? `#${addDir(ax[0], ax[1], ax[2])}` : "$";
      const r = rx ? `#${addDir(rx[0], rx[1], rx[2])}` : "$";
      return emit(`IFCAXIS2PLACEMENT3D(#${p},${a},${r})`);
    };
    const addPlacement = (parent, x, y, z, ax = null, rx = null) => {
      const a3 = addAxis3D(x, y, z, ax, rx);
      return emit(`IFCLOCALPLACEMENT(${parent ? `#${parent}` : "$"},#${a3})`);
    };

    const addBoxRep = (ctx, sx, sy, sz) => {
      const prof = emit(`IFCRECTANGLEPROFILEDEF(.AREA.,$,$,${sx.toFixed(4)},${sy.toFixed(4)})`);
      const pos = addAxis3D(0, 0, 0);
      const dir = addDir(0, 0, 1);
      const solid = emit(`IFCEXTRUDEDAREASOLID(#${prof},#${pos},#${dir},${sz.toFixed(4)})`);
      const srep = emit(`IFCSHAPEREPRESENTATION(#${ctx},'Body','SweptSolid',(#${solid}))`);
      return emit(`IFCPRODUCTDEFINITIONSHAPE($,$,(#${srep}))`);
    };

    const addTriMeshRep = (ctx, pts, tris) => {
      const ptStr = pts.map((p) => `(${p[0].toFixed(4)},${p[1].toFixed(4)},${p[2].toFixed(4)})`).join(",");
      const triStr = tris.map((t) => `(${t[0]},${t[1]},${t[2]})`).join(",");
      const pl = emit(`IFCCARTESIANPOINTLIST3D((${ptStr}))`);
      const tfs = emit(`IFCTRIANGULATEDFACESET(#${pl},$,.T.,(${triStr}),$)`);
      const srep = emit(`IFCSHAPEREPRESENTATION(#${ctx},'Body','Tessellation',(#${tfs}))`);
      return emit(`IFCPRODUCTDEFINITIONSHAPE($,$,(#${srep}))`);
    };

    const addSweptRep = (ctx, pts, radius, innerRadius = 0) => {
      const pRefs = pts.map((p) => `#${addPt(p[0], p[1], p[2])}`).join(",");
      const poly = emit(`IFCPOLYLINE((${pRefs}))`);
      const inStr = innerRadius > 0 ? innerRadius.toFixed(4) : "$";
      const sw = emit(`IFCSWEPTDISKSOLID(#${poly},${radius.toFixed(4)},${inStr},$,$)`);
      const srep = emit(`IFCSHAPEREPRESENTATION(#${ctx},'Body','AdvancedSweptSolid',(#${sw}))`);
      return emit(`IFCPRODUCTDEFINITIONSHAPE($,$,(#${srep}))`);
    };

    const addFacetedBrepRep = (ctx, sx, sy, sz) => {
      const hx = sx * 0.5, hy = sy * 0.5;
      const p = [
        addPt(-hx, -hy, 0), addPt(hx, -hy, 0), addPt(hx, hy, 0), addPt(-hx, hy, 0),
        addPt(-hx, -hy, sz), addPt(hx, -hy, sz), addPt(hx, hy, sz), addPt(-hx, hy, sz),
      ];
      const mkFace = (idxs) => {
        const loop = emit(`IFCPOLYLOOP((${idxs.map((k) => `#${p[k]}`).join(",")}))`);
        const bnd = emit(`IFCFACEOUTERBOUND(#${loop},.T.)`);
        return emit(`IFCFACE((#${bnd}))`);
      };
      const faces = [
        mkFace([0, 3, 2, 1]), mkFace([4, 5, 6, 7]),
        mkFace([0, 1, 5, 4]), mkFace([2, 3, 7, 6]),
        mkFace([1, 2, 6, 5]), mkFace([3, 0, 4, 7]),
      ];
      const shell = emit(`IFCCLOSEDSHELL((${faces.map((f) => `#${f}`).join(",")}))`);
      const brep = emit(`IFCFACETEDBREP(#${shell})`);
      const srep = emit(`IFCSHAPEREPRESENTATION(#${ctx},'Body','Brep',(#${brep}))`);
      return emit(`IFCPRODUCTDEFINITIONSHAPE($,$,(#${srep}))`);
    };

    const addMappedBoxTemplate = (ctx, sx, sy, sz) => {
      const prof = emit(`IFCRECTANGLEPROFILEDEF(.AREA.,$,$,${sx.toFixed(4)},${sy.toFixed(4)})`);
      const pos = addAxis3D(0, 0, 0);
      const dir = addDir(0, 0, 1);
      const solid = emit(`IFCEXTRUDEDAREASOLID(#${prof},#${pos},#${dir},${sz.toFixed(4)})`);
      const srep = emit(`IFCSHAPEREPRESENTATION(#${ctx},'Body','SweptSolid',(#${solid}))`);
      const origin = addAxis3D(0, 0, 0);
      return emit(`IFCREPRESENTATIONMAP(#${origin},#${srep})`);
    };

    const addMappedInstanceRep = (ctx, repMapId, tx = 0, ty = 0, tz = 0) => {
      const o = addPt(tx, ty, tz);
      const op = emit(`IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,#${o},1.0,$)`);
      const mi = emit(`IFCMAPPEDITEM(#${repMapId},#${op})`);
      const srep = emit(`IFCSHAPEREPRESENTATION(#${ctx},'Body','MappedRepresentation',(#${mi}))`);
      return emit(`IFCPRODUCTDEFINITIONSHAPE($,$,(#${srep}))`);
    };

    const addOpening = (ctx, parentPl, hostId, name, kind, x, y, z, sx, sy, sz) => {
      const opl = addPlacement(parentPl, x, y, z);
      const orep = addBoxRep(ctx, sx, sy, sz);
      const openId = emit(`IFCOPENINGELEMENT('${makeGlobalId(nextId)}',$,'${name}',$,'${kind}',#${opl},#${orep},$,.OPENING.)`);
      emit(`IFCRELVOIDSELEMENT('${makeGlobalId(nextId)}',$,'Void_${name}',$,#${hostId},#${openId})`);
      // Add matching Door or Window filler for realistic BIM hierarchy
      if (kind === "DOOR") {
        const fpl = addPlacement(parentPl, x, y, z);
        const frep = addBoxRep(ctx, sx * 0.96, sy * 0.35, sz * 0.98);
        const doorId = emit(`IFCDOOR('${makeGlobalId(nextId)}',$,'${name}_Door',$,'Door',#${fpl},#${frep},$,${sz.toFixed(2)},${sx.toFixed(2)})`);
        emit(`IFCRELFILLSELEMENT('${makeGlobalId(nextId)}',$,'Fill_${name}',$,#${openId},#${doorId})`);
      } else if (kind === "WINDOW") {
        const fpl = addPlacement(parentPl, x, y, z);
        const frep = addBoxRep(ctx, sx * 0.96, sy * 0.30, sz * 0.96);
        const winId = emit(`IFCWINDOW('${makeGlobalId(nextId)}',$,'${name}_Window',$,'Window',#${fpl},#${frep},$,${sz.toFixed(2)},${sx.toFixed(2)})`);
        emit(`IFCRELFILLSELEMENT('${makeGlobalId(nextId)}',$,'Fill_${name}',$,#${openId},#${winId})`);
      }
      return openId;
    };

    // Common project + units + geometric context setup
    const setupProject = (projName, epsg, datum, east, north, elev) => {
      const unitM = emit("IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)");
      const unitA = emit("IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.)");
      const unitV = emit("IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.)");
      const ua = emit(`IFCUNITASSIGNMENT((#${unitM},#${unitA},#${unitV}))`);
      const wcs = addAxis3D(0, 0, 0);
      const ctx = emit(`IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#${wcs},$)`);
      const projCrs = emit(`IFCPROJECTEDCRS('${epsg}','${projName} CRS','${datum}','EVRF2007','UTM','32N',#${unitM})`);
      emit(`IFCMAPCONVERSION(#${ctx},#${projCrs},${east.toFixed(3)},${north.toFixed(3)},${elev.toFixed(3)},1.0,0.0,1.0)`);
      emit(`IFCPROJECT('${makeGlobalId(1)}',$,'${projName}',$,$,$,$,(#${ctx}),#${ua})`);
      const sitePl = addPlacement(0, 0, 0, 0);
      return { ctx, sitePl };
    };

    if (key.includes("duplex")) {
      // Preset 2: Duplex_A (Federated MEP)
      const hdr = header("Duplex_A_Federated_MEP", "buildingSMART Duplex_A Multi-Discipline Federated Arch+Struct+MEP");
      const { ctx, sitePl } = setupProject("Duplex_A (Federated MEP)", "EPSG:32617", "WGS84", 583420.0, 4512340.0, 18.5);
      const l1Pl = addPlacement(sitePl, 0, 0, 0);
      const l2Pl = addPlacement(sitePl, 0, 0, 3.6);

      // Foundation + Level 1 & Level 2 Slabs
      emit(`IFCFOOTING('${makeGlobalId(nextId)}',$,'Strip_Footing',$,$,#${addPlacement(sitePl, 0, 0, -0.6)},#${addBoxRep(ctx, 14.4, 9.4, 0.45)},$)`);
      emit(`IFCSLAB('${makeGlobalId(nextId)}',$,'L1_GroundSlab',$,$,#${addPlacement(l1Pl, 0, 0, -0.25)},#${addBoxRep(ctx, 14.0, 9.0, 0.25)},$,.BASESLAB.)`);
      emit(`IFCSLAB('${makeGlobalId(nextId)}',$,'L2_FloorSlab',$,$,#${addPlacement(l2Pl, 0, 0, -0.25)},#${addBoxRep(ctx, 14.0, 9.0, 0.25)},$,.FLOOR.)`);
      emit(`IFCSLAB('${makeGlobalId(nextId)}',$,'Roof_Deck',$,$,#${addPlacement(sitePl, 0, 0, 7.1)},#${addBoxRep(ctx, 14.2, 9.2, 0.28)},$,.ROOF.)`);

      // Instanced structural columns via IFCREPRESENTATIONMAP + IFCMAPPEDITEM (6 instances -> 5 deduped)
      const colMap = addMappedBoxTemplate(ctx, 0.40, 0.40, 7.1);
      for (const cx of [-6.4, 0.0, 6.4]) {
        for (const cy of [-4.0, 4.0]) {
          emit(`IFCCOLUMN('${makeGlobalId(nextId)}',$,'Col_${cx}_${cy}',$,$,#${addPlacement(l1Pl, cx, cy, 0)},#${addMappedInstanceRep(ctx, colMap)},$)`);
        }
      }

      // Structural steel beams
      emit(`IFCBEAM('${makeGlobalId(nextId)}',$,'L2_MainBeam_N',$,$,#${addPlacement(l2Pl, 0, 4.0, -0.65)},#${addBoxRep(ctx, 13.0, 0.30, 0.42)},$)`);
      emit(`IFCBEAM('${makeGlobalId(nextId)}',$,'L2_MainBeam_C',$,$,#${addPlacement(l2Pl, 0, 0.0, -0.65)},#${addBoxRep(ctx, 13.0, 0.30, 0.42)},$)`);
      emit(`IFCBEAM('${makeGlobalId(nextId)}',$,'L2_MainBeam_S',$,$,#${addPlacement(l2Pl, 0, -4.0, -0.65)},#${addBoxRep(ctx, 13.0, 0.30, 0.42)},$)`);

      // Exterior walls with CSG openings
      const wSouth = emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'ExtWall_South_L1',$,$,#${addPlacement(l1Pl, 0, -4.35, 0)},#${addBoxRep(ctx, 13.6, 0.28, 3.35)},$)`);
      addOpening(ctx, l1Pl, wSouth, "EntryDoor_A", "DOOR", -3.2, -4.35, 0.0, 1.1, 0.45, 2.25);
      addOpening(ctx, l1Pl, wSouth, "EntryDoor_B", "DOOR", 3.2, -4.35, 0.0, 1.1, 0.45, 2.25);
      addOpening(ctx, l1Pl, wSouth, "LivingWin_A", "WINDOW", -5.2, -4.35, 0.95, 1.8, 0.45, 1.5);
      addOpening(ctx, l1Pl, wSouth, "LivingWin_B", "WINDOW", 5.2, -4.35, 0.95, 1.8, 0.45, 1.5);

      const wNorth = emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'ExtWall_North_L1',$,$,#${addPlacement(l1Pl, 0, 4.35, 0)},#${addBoxRep(ctx, 13.6, 0.28, 3.35)},$)`);
      addOpening(ctx, l1Pl, wNorth, "PatioWin_A", "WINDOW", -3.0, 4.35, 0.95, 2.4, 0.45, 1.6);
      addOpening(ctx, l1Pl, wNorth, "PatioWin_B", "WINDOW", 3.0, 4.35, 0.95, 2.4, 0.45, 1.6);

      // Party wall dividing Duplex A / Duplex B
      emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'PartyWall_Core',$,$,#${addPlacement(l1Pl, 0, 0, 0)},#${addBoxRep(ctx, 0.30, 8.6, 7.0)},$)`);
      emit(`IFCSTAIR('${makeGlobalId(nextId)}',$,'Stair_UnitA',$,$,#${addPlacement(l1Pl, -1.6, 1.2, 0)},#${addBoxRep(ctx, 1.2, 3.2, 3.4)},$)`);

      // MEP HVAC Ducts (including intentional beam clash for coordination test)
      emit(`IFCDUCTSEGMENT('${makeGlobalId(nextId)}',$,'HVAC_SupplyMain_L1',$,$,#${addPlacement(l1Pl, 0, 0.0, 2.85)},#${addBoxRep(ctx, 11.2, 0.55, 0.38)},$)`);
      emit(`IFCDUCTSEGMENT('${makeGlobalId(nextId)}',$,'HVAC_Branch_N',$,$,#${addPlacement(l1Pl, -3.5, 2.0, 2.85)},#${addBoxRep(ctx, 0.40, 3.8, 0.32)},$)`);
      emit(`IFCCABLECARRIERSEGMENT('${makeGlobalId(nextId)}',$,'Elec_Tray_Main',$,$,#${addPlacement(l1Pl, 0, -1.8, 2.95)},#${addBoxRep(ctx, 11.4, 0.32, 0.14)},$)`);

      // MEP Plumbing & Fire SweptDiskSolid bent pipes
      emit(`IFCPIPESEGMENT('${makeGlobalId(nextId)}',$,'FireMain_Swept',$,$,#${l1Pl},#${addSweptRep(ctx, [
        [-5.8, -3.2, 0.2], [-5.8, -3.2, 2.75], [-5.8, 3.2, 2.75], [5.8, 3.2, 2.75], [5.8, 3.2, 6.2],
      ], 0.095, 0.082)},$)`);
      emit(`IFCPIPESEGMENT('${makeGlobalId(nextId)}',$,'DomesticWater_Riser',$,$,#${l1Pl},#${addSweptRep(ctx, [
        [0.45, -2.4, 0.1], [0.45, -2.4, 6.3], [4.6, -2.4, 6.3], [4.6, 2.4, 6.3],
      ], 0.065, 0.055)},$)`);

      // Rooftop Mechanical AHU using IFCFACETEDBREP
      emit(`IFCBUILDINGELEMENTPROXY('${makeGlobalId(nextId)}',$,'Rooftop_AHU_Brep',$,'AHU',#${addPlacement(sitePl, -3.4, 0.5, 7.38)},#${addFacetedBrepRep(ctx, 2.4, 1.6, 1.35)},$)`);

      return [...hdr, ...lines, "ENDSEC;", "END-ISO-10303-21;"].join("\n");
    }

    if (key.includes("rebar") || key.includes("pipe") || key.includes("swept") || key.includes("gallery")) {
      // Preset 3: Bent Rebar & Pipe Gallery (SweptDiskSolid)
      const hdr = header("Bent_Rebar_Pipe_Gallery", "IFC4X3 SweptDiskSolid Bishop-Frame Utility Gallery & Bent Rebar");
      const { ctx, sitePl } = setupProject("Bent Rebar & Pipe Gallery", "EPSG:27700", "OSGB36", 530125.0, 181420.0, 14.2);

      // Gallery Concrete Floor & Walls with Service Hatch CSG Openings
      emit(`IFCSLAB('${makeGlobalId(nextId)}',$,'Gallery_InvertSlab',$,$,#${addPlacement(sitePl, 0, 0, -0.40)},#${addBoxRep(ctx, 18.0, 6.4, 0.40)},$,.BASESLAB.)`);
      const wL = emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'Gallery_Wall_North',$,$,#${addPlacement(sitePl, 0, 2.95, 0)},#${addBoxRep(ctx, 18.0, 0.35, 3.8)},$)`);
      addOpening(ctx, sitePl, wL, "ServiceHatch_01", "DOOR", -4.5, 2.95, 0.0, 1.4, 0.55, 2.2);
      addOpening(ctx, sitePl, wL, "InspectionPort_02", "WINDOW", 4.0, 2.95, 1.2, 2.0, 0.55, 1.2);
      emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'Gallery_Wall_South',$,$,#${addPlacement(sitePl, 0, -2.95, 0)},#${addBoxRep(ctx, 18.0, 0.35, 3.8)},$)`);

      // Vaulted Ceiling via IFCTRIANGULATEDFACESET
      const vaultPts = [
        [-9.0, -3.1, 3.8], [9.0, -3.1, 3.8], [9.0, -1.5, 4.45], [-9.0, -1.5, 4.45],
        [-9.0, 1.5, 4.45], [9.0, 1.5, 4.45], [9.0, 3.1, 3.8], [-9.0, 3.1, 3.8],
      ];
      const vaultTris = [[1, 2, 3], [1, 3, 4], [4, 3, 6], [4, 6, 5], [5, 6, 7], [5, 7, 8]];
      emit(`IFCROOF('${makeGlobalId(nextId)}',$,'Gallery_VaultRoof',$,$,#${sitePl},#${addTriMeshRep(ctx, vaultPts, vaultTris)},$)`);

      // Multi-bend 3D SweptDiskSolid Utility Pipes
      emit(`IFCPIPESEGMENT('${makeGlobalId(nextId)}',$,'ChilledWater_Header',$,$,#${sitePl},#${addSweptRep(ctx, [
        [-8.4, -1.6, 2.8], [-3.0, -1.6, 2.8], [-1.8, -0.4, 2.8], [3.5, -0.4, 2.8], [4.5, -0.4, 1.4], [8.4, -0.4, 1.4],
      ], 0.16, 0.14)},$)`);
      emit(`IFCPIPESEGMENT('${makeGlobalId(nextId)}',$,'FireSuppression_Main',$,$,#${sitePl},#${addSweptRep(ctx, [
        [-8.4, 1.4, 3.1], [0.0, 1.4, 3.1], [1.2, 1.4, 2.2], [8.4, 1.4, 2.2],
      ], 0.12, 0.105)},$)`);
      emit(`IFCPIPESEGMENT('${makeGlobalId(nextId)}',$,'Steam_ExpansionLoop',$,$,#${sitePl},#${addSweptRep(ctx, [
        [-8.4, 0.2, 1.6], [-2.5, 0.2, 1.6], [-2.5, 1.8, 1.6], [2.5, 1.8, 1.6], [2.5, 0.2, 1.6], [8.4, 0.2, 1.6],
      ], 0.11, 0.095)},$)`);

      // Bent Rebar U-Stirrups & L-Bars using IFCSWEPTDISKSOLID + IFCMAPPEDITEM deduplication
      const stirrupPts = [[-0.25, -0.25, 0.0], [0.25, -0.25, 0.0], [0.25, 0.25, 0.0], [0.25, 0.25, 3.2], [-0.25, 0.25, 3.2], [-0.25, -0.25, 0.0]];
      const sPoly = emit(`IFCPOLYLINE((${stirrupPts.map((p) => `#${addPt(p[0], p[1], p[2])}`).join(",")}))`);
      const sSolid = emit(`IFCSWEPTDISKSOLID(#${sPoly},0.024,$,$,$)`);
      const sRep = emit(`IFCSHAPEREPRESENTATION(#${ctx},'Body','AdvancedSweptSolid',(#${sSolid}))`);
      const stirrupMap = emit(`IFCREPRESENTATIONMAP(#${addAxis3D(0, 0, 0)},#${sRep})`);
      for (let rx = -7.0; rx <= 7.0; rx += 2.0) {
        emit(`IFCREINFORCINGBAR('${makeGlobalId(nextId)}',$,'Stirrup_X_${rx}',$,$,#${addPlacement(sitePl, rx, -2.2, 0.15)},#${addMappedInstanceRep(ctx, stirrupMap)},$)`);
      }

      // Cable tray + Duct
      emit(`IFCDUCTSEGMENT('${makeGlobalId(nextId)}',$,'Tunnel_ExhaustDuct',$,$,#${addPlacement(sitePl, 0, 0.0, 3.45)},#${addBoxRep(ctx, 17.2, 0.72, 0.45)},$)`);
      emit(`IFCCABLECARRIERSEGMENT('${makeGlobalId(nextId)}',$,'HV_CableTray',$,$,#${addPlacement(sitePl, 0, 2.2, 2.6)},#${addBoxRep(ctx, 17.2, 0.36, 0.12)},$)`);

      return [...hdr, ...lines, "ENDSEC;", "END-ISO-10303-21;"].join("\n");
    }

    // Default Preset 1: AC20-FZK-Haus (CSG Voids)
    const hdr = header("AC20-FZK-Haus_CSG", "buildingSMART AC20-FZK-Haus Reference Model with CSG Voids & Triangulated Gable Roof");
    const { ctx, sitePl } = setupProject("AC20-FZK-Haus (CSG Voids)", "EPSG:25832", "ETRS89", 458120.5, 5438910.25, 112.4);
    const l1Pl = addPlacement(sitePl, 0, 0, 0);
    const l2Pl = addPlacement(sitePl, 0, 0, 3.1);

    // Base Slab & Upper Floor Slab
    emit(`IFCSLAB('${makeGlobalId(nextId)}',$,'Erdgeschoss_Bodenplatte',$,$,#${addPlacement(l1Pl, 0, 0, -0.30)},#${addBoxRep(ctx, 12.2, 10.2, 0.30)},$,.BASESLAB.)`);
    emit(`IFCSLAB('${makeGlobalId(nextId)}',$,'Obergeschoss_Decke',$,$,#${addPlacement(l2Pl, 0, 0, -0.24)},#${addBoxRep(ctx, 12.0, 10.0, 0.24)},$,.FLOOR.)`);

    // 4 Exterior Walls with real IFCRELVOIDSELEMENT CSG openings (doors & windows)
    const wSouth = emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'Aussenwand_Sued',$,$,#${addPlacement(l1Pl, 0, -4.85, 0)},#${addBoxRep(ctx, 12.0, 0.30, 5.8)},$)`);
    addOpening(ctx, l1Pl, wSouth, "Haustuer_EG", "DOOR", -1.2, -4.85, 0.0, 1.25, 0.50, 2.25);
    addOpening(ctx, l1Pl, wSouth, "Fenster_EG_SW", "WINDOW", -4.0, -4.85, 0.90, 2.0, 0.50, 1.45);
    addOpening(ctx, l1Pl, wSouth, "Fenster_EG_SE", "WINDOW", 3.4, -4.85, 0.90, 2.6, 0.50, 1.45);
    addOpening(ctx, l1Pl, wSouth, "Fenster_OG_S1", "WINDOW", -3.4, -4.85, 3.95, 1.8, 0.50, 1.35);
    addOpening(ctx, l1Pl, wSouth, "Fenster_OG_S2", "WINDOW", 3.4, -4.85, 3.95, 1.8, 0.50, 1.35);

    const wNorth = emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'Aussenwand_Nord',$,$,#${addPlacement(l1Pl, 0, 4.85, 0)},#${addBoxRep(ctx, 12.0, 0.30, 5.8)},$)`);
    addOpening(ctx, l1Pl, wNorth, "Terrassentuer_N", "DOOR", 0.0, 4.85, 0.0, 2.4, 0.50, 2.30);
    addOpening(ctx, l1Pl, wNorth, "Fenster_OG_N", "WINDOW", 0.0, 4.85, 3.95, 2.4, 0.50, 1.35);

    const wWest = emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'Aussenwand_West',$,$,#${addPlacement(l1Pl, -5.85, 0, 0)},#${addBoxRep(ctx, 0.30, 9.4, 5.8)},$)`);
    addOpening(ctx, l1Pl, wWest, "Fenster_West_EG", "WINDOW", -5.85, 0.0, 0.95, 0.50, 2.2, 1.40);

    const wEast = emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'Aussenwand_Ost',$,$,#${addPlacement(l1Pl, 5.85, 0, 0)},#${addBoxRep(ctx, 0.30, 9.4, 5.8)},$)`);
    addOpening(ctx, l1Pl, wEast, "Fenster_Ost_EG", "WINDOW", 5.85, 0.0, 0.95, 0.50, 2.2, 1.40);

    // Interior partition wall with interior door CSG void
    const wInt = emit(`IFCWALLSTANDARDCASE('${makeGlobalId(nextId)}',$,'Innenwand_Flur',$,$,#${addPlacement(l1Pl, 0.4, 0.0, 0)},#${addBoxRep(ctx, 0.20, 9.2, 2.86)},$)`);
    addOpening(ctx, l1Pl, wInt, "Innentuer_01", "DOOR", 0.4, -1.8, 0.0, 0.40, 1.0, 2.15);

    // Instanced timber roof purlins / columns via IFCMAPPEDITEM deduplication
    const postMap = addMappedBoxTemplate(ctx, 0.24, 0.24, 2.86);
    for (const px of [-2.8, 2.8]) {
      for (const py of [-2.0, 2.0]) {
        emit(`IFCCOLUMN('${makeGlobalId(nextId)}',$,'TimberPost_${px}_${py}',$,$,#${addPlacement(l1Pl, px, py, 0)},#${addMappedInstanceRep(ctx, postMap)},$)`);
      }
    }

    // Exact Gable Roof via IFCTRIANGULATEDFACESET
    const roofPts = [
      [-6.5, -5.4, 5.75], [6.5, -5.4, 5.75], [6.5, 0.0, 8.35], [-6.5, 0.0, 8.35],
      [6.5, 5.4, 5.75], [-6.5, 5.4, 5.75],
    ];
    const roofTris = [
      [1, 2, 3], [1, 3, 4], // South slope
      [4, 3, 5], [4, 5, 6], // North slope
      [1, 4, 6],            // West gable
      [2, 5, 3],            // East gable
    ];
    emit(`IFCROOF('${makeGlobalId(nextId)}',$,'Satteldach_TFS',$,$,#${sitePl},#${addTriMeshRep(ctx, roofPts, roofTris)},$)`);

    // Stair + Heating Pipe via IFCSWEPTDISKSOLID
    emit(`IFCSTAIR('${makeGlobalId(nextId)}',$,'Holztreppe_EG_OG',$,$,#${addPlacement(l1Pl, -2.4, 2.2, 0)},#${addBoxRep(ctx, 1.2, 3.0, 3.1)},$)`);
    emit(`IFCPIPESEGMENT('${makeGlobalId(nextId)}',$,'Heizungsleitung_Swept',$,$,#${l1Pl},#${addSweptRep(ctx, [
      [4.2, -3.5, 0.2], [4.2, -3.5, 2.65], [4.2, 3.5, 2.65], [-3.8, 3.5, 2.65],
    ], 0.06, 0.05)},$)`);

    return [...hdr, ...lines, "ENDSEC;", "END-ISO-10303-21;"].join("\n");
  }

  // ==================================================================
  // 5. R7 — Zero-Copy Binary `.flbim` Streaming Format (`FLBM` v1)
  // ==================================================================
  const FLBIM_MAGIC = 0x4d424c46; // "FLBM" in LE
  const FLBIM_VERSION = 1;
  const FLBIM_HEADER_BYTES = 64;

  let _crcTable = null;
  function crc32(bytes, offset = 0, length = bytes.length - offset) {
    if (!_crcTable) {
      _crcTable = new Uint32Array(256);
      for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) {
          c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        }
        _crcTable[n] = c >>> 0;
      }
    }
    let c = 0xffffffff;
    const end = offset + length;
    for (let i = offset; i < end; i++) {
      c = _crcTable[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    }
    return (c ^ 0xffffffff) >>> 0;
  }

  const _textEnc = typeof TextEncoder !== "undefined" ? new TextEncoder() : null;
  const _textDec = typeof TextDecoder !== "undefined" ? new TextDecoder() : null;

  function utf8Encode(str) {
    if (_textEnc) return _textEnc.encode(str);
    const out = new Uint8Array(str.length);
    for (let i = 0; i < str.length; i++) out[i] = str.charCodeAt(i) & 0xff;
    return out;
  }

  function utf8Decode(bytes) {
    if (_textDec) return _textDec.decode(bytes);
    let out = "";
    for (let i = 0; i < bytes.length; i++) out += String.fromCharCode(bytes[i]);
    return out;
  }

  /**
   * Encodes BIM elements + CRS + metadata into a zero-copy columnar binary `.flbim` buffer.
   *
   * 64-byte Header (Little Endian):
   *   0..3   u32  Magic 0x4D424C46 ("FLBM")
   *   4..7   u32  version = 1
   *   8..11  u32  elemCount (N)
   *   12..15 u32  mappedGeoCount
   *   16..19 u32  crc32 (IEEE 802.3 over payload bytes [64..end])
   *   20..23 u32  flags (bit0: carbon, bit1: georef, bit2: extendedGeom)
   *   24..31 f64  crsEastings
   *   32..39 f64  crsNorthings
   *   40..47 f64  crsElev (orthogonalHeight)
   *   48..51 u32  metaOffset    (64)
   *   52..55 u32  floatOffset   (64 + N*48)
   *   56..59 u32  carbonOffset  (floatOffset + N*64)
   *   60..63 u32  stringsOffset (carbonOffset + N*4)
   */
  function encodeFlbim(elems, crs = null, meta = null) {
    const arr = Array.isArray(elems) ? elems : [];
    const n = arr.length;
    const norm = arr.map((e, i) => normalizeElement(e, i));

    const metaOffset = FLBIM_HEADER_BYTES;
    const metaBytes = n * 12 * 4;
    const floatOffset = metaOffset + metaBytes;
    const floatBytes = n * 16 * 4;
    const carbonOffset = floatOffset + floatBytes;
    const carbonBytes = n * 4;
    const stringsOffset = carbonOffset + carbonBytes;

    const mappedSet = new Set();
    const openingsByIdx = {};
    const spinesByIdx = {};
    const meshesByIdx = {};
    const stringsByIdx = {};
    let hasExtendedGeom = false;

    for (let i = 0; i < n; i++) {
      const e = norm[i];
      if (e.mappedGeoId) mappedSet.add(e.mappedGeoId);
      if (e.name || e.ifcType || e.globalId) {
        stringsByIdx[i] = { g: e.globalId, n: e.name || "", t: e.ifcType || "" };
      }
      if (Array.isArray(e.openings) && e.openings.length > 0) {
        openingsByIdx[i] = e.openings;
        hasExtendedGeom = true;
      }
      if (e.sweptSpine && Array.isArray(e.sweptSpine.points) && e.sweptSpine.points.length >= 2) {
        spinesByIdx[i] = {
          points: e.sweptSpine.points,
          radius: e.sweptSpine.radius,
          innerRadius: e.sweptSpine.innerRadius || 0,
          length: e.sweptSpine.length || 0,
        };
        hasExtendedGeom = true;
      }
      if (e.customMesh && e.customMesh.positions && e.customMesh.indices) {
        meshesByIdx[i] = {
          sourceType: e.customMesh.sourceType || "IFCTRIANGULATEDFACESET",
          positions: Array.from(e.customMesh.positions),
          normals: e.customMesh.normals ? Array.from(e.customMesh.normals) : [],
          uvs: e.customMesh.uvs ? Array.from(e.customMesh.uvs) : [],
          indices: Array.from(e.customMesh.indices),
        };
        hasExtendedGeom = true;
      }
    }

    const crsObj = Object.assign({
      hasGeoref: false,
      epsg: "LOCAL",
      name: "Local Engineering Grid",
      eastings: 0.0,
      northings: 0.0,
      orthogonalHeight: 0.0,
      xAxisAbscissa: 1.0,
      xAxisOrdinate: 0.0,
      scale: 1.0,
      rteOffset: [0, 0, 0],
      unitScale: 1.0,
    }, crs || {});

    const jsonPayload = JSON.stringify({
      crs: crsObj,
      meta: meta || {},
      strings: stringsByIdx,
      openings: openingsByIdx,
      sweptSpines: spinesByIdx,
      customMeshes: meshesByIdx,
    });
    const jsonBytes = utf8Encode(jsonPayload);
    const totalBytes = stringsOffset + jsonBytes.byteLength;

    const ab = new ArrayBuffer(totalBytes);
    const u8 = new Uint8Array(ab);
    const dv = new DataView(ab);

    const metaView = new Int32Array(ab, metaOffset, n * 12);
    const floatView = new Float32Array(ab, floatOffset, n * 16);
    const carbonView = new Float32Array(ab, carbonOffset, n);

    for (let i = 0; i < n; i++) {
      const e = norm[i];
      const mo = i * 12;
      const fo = i * 16;
      const gFlags = (e.customMesh ? 1 : 0) | (e.sweptSpine ? 2 : 0) | ((e.openings && e.openings.length) ? 4 : 0);

      metaView[mo + 0] = e.expressId | 0;
      metaView[mo + 1] = e.storey | 0;
      metaView[mo + 2] = e.disc | 0;
      metaView[mo + 3] = e.cls | 0;
      metaView[mo + 4] = e.shape | 0;
      metaView[mo + 5] = e.phase | 0;
      metaView[mo + 6] = e.fire | 0;
      metaView[mo + 7] = e.load | 0;
      metaView[mo + 8] = e.clashFlag | 0;
      metaView[mo + 9] = e.openings ? e.openings.length : 0;
      metaView[mo + 10] = e.mappedGeoId | 0;
      metaView[mo + 11] = gFlags;

      floatView[fo + 0] = e.x0;
      floatView[fo + 1] = e.y0;
      floatView[fo + 2] = e.z0;
      floatView[fo + 3] = e.x1;
      floatView[fo + 4] = e.y1;
      floatView[fo + 5] = e.z1;
      floatView[fo + 6] = e.vol;
      floatView[fo + 7] = e.area;
      floatView[fo + 8] = e.len;
      floatView[fo + 9] = e.cost;
      floatView[fo + 10] = e.rgb[0];
      floatView[fo + 11] = e.rgb[1];
      floatView[fo + 12] = e.rgb[2];
      floatView[fo + 13] = e.alpha;
      floatView[fo + 14] = e.rough;
      floatView[fo + 15] = e.metal;

      carbonView[i] = e.carbonKg;
    }

    u8.set(jsonBytes, stringsOffset);

    const payloadCrc = crc32(u8, FLBIM_HEADER_BYTES, totalBytes - FLBIM_HEADER_BYTES);
    const headerFlags = 1 | (crsObj.hasGeoref ? 2 : 0) | (hasExtendedGeom ? 4 : 0);

    dv.setUint32(0, FLBIM_MAGIC, true);
    dv.setUint32(4, FLBIM_VERSION, true);
    dv.setUint32(8, n >>> 0, true);
    dv.setUint32(12, mappedSet.size >>> 0, true);
    dv.setUint32(16, payloadCrc >>> 0, true);
    dv.setUint32(20, headerFlags >>> 0, true);
    dv.setFloat64(24, Number(crsObj.eastings) || 0.0, true);
    dv.setFloat64(32, Number(crsObj.northings) || 0.0, true);
    dv.setFloat64(40, Number(crsObj.orthogonalHeight) || 0.0, true);
    dv.setUint32(48, metaOffset >>> 0, true);
    dv.setUint32(52, floatOffset >>> 0, true);
    dv.setUint32(56, carbonOffset >>> 0, true);
    dv.setUint32(60, stringsOffset >>> 0, true);

    return u8;
  }

  /**
   * Decodes a `.flbim` binary buffer with zero-copy TypedArray slab views and CRC-32 validation.
   */
  function decodeFlbim(arrayBuffer) {
    const t0 = nowMs();
    let ab, baseOffset, byteLength;
    if (arrayBuffer instanceof ArrayBuffer) {
      ab = arrayBuffer; baseOffset = 0; byteLength = ab.byteLength;
    } else if (ArrayBuffer.isView(arrayBuffer)) {
      ab = arrayBuffer.buffer; baseOffset = arrayBuffer.byteOffset; byteLength = arrayBuffer.byteLength;
      // Ensure 8-byte alignment for zero-copy Float64/Float32/Int32 views
      if ((baseOffset & 7) !== 0) {
        ab = ab.slice(baseOffset, baseOffset + byteLength);
        baseOffset = 0;
      }
    } else {
      throw new Error("decodeFlbim: expected ArrayBuffer or TypedArray");
    }

    if (byteLength < FLBIM_HEADER_BYTES) {
      throw new Error(`decodeFlbim: buffer too small (${byteLength} bytes)`);
    }

    const dv = new DataView(ab, baseOffset, byteLength);
    const u8 = new Uint8Array(ab, baseOffset, byteLength);
    const magic = dv.getUint32(0, true);
    if (magic !== FLBIM_MAGIC) {
      throw new Error(`decodeFlbim: invalid magic 0x${magic.toString(16)} (expected 0x4d424c46)`);
    }
    const version = dv.getUint32(4, true);
    if (version !== FLBIM_VERSION) {
      throw new Error(`decodeFlbim: unsupported version ${version}`);
    }

    const elemCount = dv.getUint32(8, true);
    const mappedGeoCount = dv.getUint32(12, true);
    const storedCrc = dv.getUint32(16, true);
    const flags = dv.getUint32(20, true);
    const crsEastings = dv.getFloat64(24, true);
    const crsNorthings = dv.getFloat64(32, true);
    const crsElev = dv.getFloat64(40, true);
    const metaOffset = dv.getUint32(48, true);
    const floatOffset = dv.getUint32(52, true);
    const carbonOffset = dv.getUint32(56, true);
    const stringsOffset = dv.getUint32(60, true);

    const computedCrc = crc32(u8, FLBIM_HEADER_BYTES, byteLength - FLBIM_HEADER_BYTES);
    const crcValid = computedCrc === storedCrc;

    // Zero-copy columnar views directly over the ArrayBuffer
    const metaView = new Int32Array(ab, baseOffset + metaOffset, elemCount * 12);
    const floatView = new Float32Array(ab, baseOffset + floatOffset, elemCount * 16);
    const carbonView = new Float32Array(ab, baseOffset + carbonOffset, elemCount);

    let extra = {};
    if (stringsOffset < byteLength) {
      const jsonStr = utf8Decode(new Uint8Array(ab, baseOffset + stringsOffset, byteLength - stringsOffset));
      if (jsonStr && jsonStr.length > 0) {
        extra = JSON.parse(jsonStr);
      }
    }

    const crs = Object.assign({
      hasGeoref: Boolean(flags & 2),
      epsg: "LOCAL",
      eastings: crsEastings,
      northings: crsNorthings,
      orthogonalHeight: crsElev,
      scale: 1.0,
    }, extra.crs || {});
    crs.eastings = crsEastings;
    crs.northings = crsNorthings;
    crs.orthogonalHeight = crsElev;

    const stringsByIdx = extra.strings || {};
    const openingsByIdx = extra.openings || {};
    const spinesByIdx = extra.sweptSpines || {};
    const meshesByIdx = extra.customMeshes || {};

    const elems = new Array(elemCount);
    for (let i = 0; i < elemCount; i++) {
      const mo = i * 12;
      const fo = i * 16;
      const expressId = metaView[mo + 0];
      const strInfo = stringsByIdx[i];
      const x0 = floatView[fo + 0], y0 = floatView[fo + 1], z0 = floatView[fo + 2];
      const x1 = floatView[fo + 3], y1 = floatView[fo + 4], z1 = floatView[fo + 5];
      const cls = metaView[mo + 3];

      const elem = {
        idx: i,
        expressId,
        globalId: (strInfo && strInfo.g) ? strInfo.g : makeGlobalId(expressId),
        name: (strInfo && strInfo.n) ? strInfo.n : "",
        ifcType: (strInfo && strInfo.t) ? strInfo.t : (IFC_CLASSES[cls] || "IfcBuildingElement"),
        storey: metaView[mo + 1],
        disc: metaView[mo + 2],
        cls,
        shape: metaView[mo + 4],
        phase: metaView[mo + 5],
        fire: metaView[mo + 6],
        load: metaView[mo + 7],
        clashFlag: metaView[mo + 8],
        mappedGeoId: metaView[mo + 10],
        x0, y0, z0, x1, y1, z1,
        min: [x0, y0, z0],
        max: [x1, y1, z1],
        vol: floatView[fo + 6],
        area: floatView[fo + 7],
        len: floatView[fo + 8],
        cost: floatView[fo + 9],
        rgb: [floatView[fo + 10], floatView[fo + 11], floatView[fo + 12]],
        alpha: floatView[fo + 13],
        rough: floatView[fo + 14],
        metal: floatView[fo + 15],
        carbonKg: carbonView[i],
      };

      if (openingsByIdx[i]) elem.openings = openingsByIdx[i];
      else if (cls === 0) elem.openings = [];

      if (spinesByIdx[i]) {
        const sp = spinesByIdx[i];
        const flat = new Float32Array(sp.points.length * 3);
        for (let k = 0; k < sp.points.length; k++) {
          flat[k * 3 + 0] = sp.points[k][0];
          flat[k * 3 + 1] = sp.points[k][1];
          flat[k * 3 + 2] = sp.points[k][2];
        }
        elem.sweptSpine = {
          points: sp.points,
          flatPoints: flat,
          radius: sp.radius,
          innerRadius: sp.innerRadius || 0,
          pointCount: sp.points.length,
          length: sp.length || 0,
        };
      }

      if (meshesByIdx[i]) {
        const m = meshesByIdx[i];
        const positions = new Float32Array(m.positions);
        const normals = new Float32Array(m.normals);
        const uvs = new Float32Array(m.uvs);
        const indices = new Uint32Array(m.indices);
        elem.customMesh = {
          sourceType: m.sourceType || "IFCTRIANGULATEDFACESET",
          positions, normals, uvs, indices,
          vertexCount: Math.floor(positions.length / 3),
          triangleCount: Math.floor(indices.length / 3),
        };
      }

      elems[i] = elem;
    }

    return {
      elems,
      elements: elems,
      crs,
      meta: extra.meta || {},
      slabs: { meta: metaView, floats: floatView, carbon: carbonView },
      header: {
        magic, version, elemCount, mappedGeoCount, crc32: storedCrc, flags,
        crsEastings, crsNorthings, crsElev, metaOffset, floatOffset, carbonOffset, stringsOffset,
      },
      decodeMs: nowMs() - t0,
      bytes: byteLength,
      crcValid,
    };
  }

  // ==================================================================
  // 6. R7 — OPFS (Origin Private File System) + IndexedDB Offline Cache
  // ==================================================================
  const OPFS_DIR_NAME = "flint_bim_flbim_cache";
  const OPFS_MANIFEST_FILE = "manifest.json";
  const IDB_DB_NAME = "flint_bim_offline_cache_v1";
  const IDB_STORE_NAME = "flbim_models";
  const _memCache = new Map();

  function sanitizeCacheKey(key) {
    return String(key || "default").replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 120) + ".flbim";
  }

  function toUint8Array(data) {
    if (data instanceof Uint8Array) return data;
    if (data instanceof ArrayBuffer) return new Uint8Array(data);
    if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    throw new Error("Expected Uint8Array or ArrayBuffer for flbimBytes");
  }

  async function getOpfsDir() {
    if (typeof navigator === "undefined" || !navigator.storage || typeof navigator.storage.getDirectory !== "function") {
      return null;
    }
    try {
      const rootDir = await navigator.storage.getDirectory();
      return await rootDir.getDirectoryHandle(OPFS_DIR_NAME, { create: true });
    } catch (_e) {
      return null;
    }
  }

  async function readOpfsManifest(dir) {
    try {
      const fh = await dir.getFileHandle(OPFS_MANIFEST_FILE);
      const file = await fh.getFile();
      return JSON.parse(await file.text()) || {};
    } catch (_e) {
      return {};
    }
  }

  async function writeOpfsManifest(dir, manifest) {
    try {
      const fh = await dir.getFileHandle(OPFS_MANIFEST_FILE, { create: true });
      const wr = await fh.createWritable();
      await wr.write(JSON.stringify(manifest));
      await wr.close();
    } catch (_e) { /* ignore */ }
  }

  function openIdb() {
    return new Promise((resolve, reject) => {
      if (typeof indexedDB === "undefined") { resolve(null); return; }
      try {
        const req = indexedDB.open(IDB_DB_NAME, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(IDB_STORE_NAME)) {
            db.createObjectStore(IDB_STORE_NAME, { keyPath: "key" });
          }
        };
        req.onsuccess = () => resolve(req.result);
        req.onerror = () => reject(req.error);
      } catch (err) {
        reject(err);
      }
    });
  }

  async function saveFlbimCache(key, flbimBytes) {
    const t0 = nowMs();
    const bytes = toUint8Array(flbimBytes);
    const k = String(key || "default");
    const updatedAt = Date.now();

    // Tier 1: OPFS
    const opfsDir = await getOpfsDir();
    if (opfsDir) {
      try {
        const fname = sanitizeCacheKey(k);
        const fh = await opfsDir.getFileHandle(fname, { create: true });
        const wr = await fh.createWritable();
        await wr.write(bytes);
        await wr.close();
        const manifest = await readOpfsManifest(opfsDir);
        manifest[k] = { key: k, file: fname, bytes: bytes.byteLength, updatedAt };
        await writeOpfsManifest(opfsDir, manifest);
        return { key: k, backend: "opfs", bytes: bytes.byteLength, savedMs: nowMs() - t0 };
      } catch (_e) { /* fallback to IDB */ }
    }

    // Tier 2: IndexedDB
    try {
      const db = await openIdb();
      if (db) {
        await new Promise((resolve, reject) => {
          const tx = db.transaction(IDB_STORE_NAME, "readwrite");
          tx.objectStore(IDB_STORE_NAME).put({
            key: k,
            bytes: bytes.slice(),
            byteLength: bytes.byteLength,
            updatedAt,
          });
          tx.oncomplete = () => resolve();
          tx.onerror = () => reject(tx.error);
        });
        db.close();
        return { key: k, backend: "idb", bytes: bytes.byteLength, savedMs: nowMs() - t0 };
      }
    } catch (_e) { /* fallback to memory */ }

    // Tier 3: In-memory cache
    _memCache.set(k, { key: k, bytes: bytes.slice(), byteLength: bytes.byteLength, updatedAt });
    return { key: k, backend: "memory", bytes: bytes.byteLength, savedMs: nowMs() - t0 };
  }

  async function loadFlbimCache(key) {
    const t0 = nowMs();
    const k = String(key || "default");

    // Tier 1: OPFS
    const opfsDir = await getOpfsDir();
    if (opfsDir) {
      try {
        const fname = sanitizeCacheKey(k);
        const fh = await opfsDir.getFileHandle(fname);
        const file = await fh.getFile();
        const ab = await file.arrayBuffer();
        const out = new Uint8Array(ab);
        out.cacheBackend = "opfs";
        out.loadMs = nowMs() - t0;
        return out;
      } catch (_e) { /* not found or unavailable; try IDB */ }
    }

    // Tier 2: IndexedDB
    try {
      const db = await openIdb();
      if (db) {
        const rec = await new Promise((resolve, reject) => {
          const tx = db.transaction(IDB_STORE_NAME, "readonly");
          const req = tx.objectStore(IDB_STORE_NAME).get(k);
          req.onsuccess = () => resolve(req.result || null);
          req.onerror = () => reject(req.error);
        });
        db.close();
        if (rec && rec.bytes) {
          const out = toUint8Array(rec.bytes);
          out.cacheBackend = "idb";
          out.loadMs = nowMs() - t0;
          return out;
        }
      }
    } catch (_e) { /* fallback to memory */ }

    // Tier 3: Memory
    const mem = _memCache.get(k);
    if (mem && mem.bytes) {
      const out = mem.bytes.slice();
      out.cacheBackend = "memory";
      out.loadMs = nowMs() - t0;
      return out;
    }
    return null;
  }

  async function listFlbimCache() {
    const entries = new Map();

    const opfsDir = await getOpfsDir();
    if (opfsDir) {
      try {
        const manifest = await readOpfsManifest(opfsDir);
        for (const [k, info] of Object.entries(manifest)) {
          entries.set(k, {
            key: k,
            bytes: info.bytes || 0,
            updatedAt: info.updatedAt || 0,
            backend: "opfs",
          });
        }
      } catch (_e) { /* ignore */ }
    }

    try {
      const db = await openIdb();
      if (db) {
        const recs = await new Promise((resolve, reject) => {
          const tx = db.transaction(IDB_STORE_NAME, "readonly");
          const req = tx.objectStore(IDB_STORE_NAME).getAll();
          req.onsuccess = () => resolve(req.result || []);
          req.onerror = () => reject(req.error);
        });
        db.close();
        for (const r of recs) {
          if (!entries.has(r.key)) {
            entries.set(r.key, {
              key: r.key,
              bytes: r.byteLength || (r.bytes ? r.bytes.byteLength : 0),
              updatedAt: r.updatedAt || 0,
              backend: "idb",
            });
          }
        }
      }
    } catch (_e) { /* ignore */ }

    for (const [k, v] of _memCache.entries()) {
      if (!entries.has(k)) {
        entries.set(k, { key: k, bytes: v.byteLength, updatedAt: v.updatedAt, backend: "memory" });
      }
    }

    return Array.from(entries.values()).sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
  }

  async function clearFlbimCache(key = null) {
    let removed = 0;

    const opfsDir = await getOpfsDir();
    if (opfsDir) {
      try {
        const manifest = await readOpfsManifest(opfsDir);
        if (key !== null && key !== undefined) {
          const k = String(key);
          try { await opfsDir.removeEntry(sanitizeCacheKey(k)); removed++; } catch (_e) { /* ignore */ }
          delete manifest[k];
          await writeOpfsManifest(opfsDir, manifest);
        } else {
          for (const info of Object.values(manifest)) {
            try { await opfsDir.removeEntry(info.file); removed++; } catch (_e) { /* ignore */ }
          }
          await writeOpfsManifest(opfsDir, {});
        }
      } catch (_e) { /* ignore */ }
    }

    try {
      const db = await openIdb();
      if (db) {
        await new Promise((resolve, reject) => {
          const tx = db.transaction(IDB_STORE_NAME, "readwrite");
          const store = tx.objectStore(IDB_STORE_NAME);
          if (key !== null && key !== undefined) store.delete(String(key));
          else store.clear();
          tx.oncomplete = () => resolve();
          tx.onerror = () => reject(tx.error);
        });
        db.close();
        removed++;
      }
    } catch (_e) { /* ignore */ }

    if (key !== null && key !== undefined) {
      if (_memCache.delete(String(key))) removed++;
    } else {
      removed += _memCache.size;
      _memCache.clear();
    }
    return { cleared: true, removed };
  }

  // ==================================================================
  // 7. R7 — Dedicated Web Worker Bridge (`parseInWorker`) + Fallback
  // ==================================================================
  let _worker = null;
  let _workerBroken = false;
  let _workerJobId = 1;
  const _workerJobs = new Map();

  function canUseWorker() {
    if (_workerBroken) return false;
    if (typeof Worker === "undefined") return false;
    try {
      if (typeof location !== "undefined" && location.protocol === "file:") return false;
    } catch (_e) { /* ignore */ }
    return true;
  }

  function ensureWorker() {
    if (!canUseWorker()) return null;
    if (_worker) return _worker;
    try {
      const url = SCRIPT_DIR_URL ? new URL("bim_worker.js", SCRIPT_DIR_URL).href : "./bim_worker.js";
      const w = new Worker(url);
      w.onmessage = (ev) => {
        const msg = ev.data || {};
        const job = _workerJobs.get(msg.id);
        if (!job) return;
        if (msg.type === "progress") {
          if (job.onProgress) job.onProgress(msg);
          return;
        }
        _workerJobs.delete(msg.id);
        if (msg.type === "error") {
          job.reject(new Error(msg.message || "Worker parse failed"));
        } else {
          job.resolve(msg);
        }
      };
      w.onerror = (err) => {
        _workerBroken = true;
        _worker = null;
        for (const [id, job] of _workerJobs.entries()) {
          _workerJobs.delete(id);
          job.reject(new Error(err?.message || "Worker runtime error"));
        }
      };
      _worker = w;
      return w;
    } catch (_e) {
      _workerBroken = true;
      return null;
    }
  }

  function terminateWorker() {
    if (_worker) {
      _worker.terminate();
      _worker = null;
    }
    _workerJobs.clear();
  }

  function detectFormat(filename, rawBytes) {
    const low = String(filename || "").toLowerCase();
    if (low.endsWith(".flbim")) return "flbim";
    if (low.endsWith(".ifc")) return "ifc";
    if (low.endsWith(".ifcx") || low.endsWith(".json")) return "ifcx";
    if (low.endsWith(".dxf")) return "dxf";
    if (low.endsWith(".splat")) return "splat";
    if (rawBytes && rawBytes.byteLength >= 4) {
      const dv = new DataView(rawBytes.buffer, rawBytes.byteOffset, 4);
      if (dv.getUint32(0, true) === FLBIM_MAGIC) return "flbim";
    }
    return "ifc";
  }

  async function readInputPayload(fileOrText, filename) {
    if (typeof fileOrText === "string") {
      return { text: fileOrText, buffer: null, filename: filename || "model.ifc" };
    }
    if (fileOrText instanceof ArrayBuffer) {
      return { text: null, buffer: fileOrText, filename: filename || "model.flbim" };
    }
    if (ArrayBuffer.isView(fileOrText)) {
      const ab = fileOrText.buffer.slice(fileOrText.byteOffset, fileOrText.byteOffset + fileOrText.byteLength);
      return { text: null, buffer: ab, filename: filename || "model.flbim" };
    }
    if (fileOrText && typeof fileOrText.arrayBuffer === "function") {
      const ab = await fileOrText.arrayBuffer();
      return { text: null, buffer: ab, filename: filename || fileOrText.name || "model.ifc" };
    }
    throw new Error("parseInWorker: unsupported input (expected File, Blob, ArrayBuffer, Uint8Array, or string)");
  }

  function parseOnMainThread(payload, format, onProgress) {
    const t0 = nowMs();
    if (onProgress) onProgress({ stage: "fallback", percent: 10, label: `Parsing ${payload.filename} on main thread…` });
    if (format === "flbim") {
      const ab = payload.buffer || utf8Encode(payload.text || "").buffer;
      const dec = decodeFlbim(ab);
      if (onProgress) onProgress({ stage: "done", percent: 100, label: `Restored ${dec.elems.length} elements from .flbim` });
      return {
        elems: dec.elems, elements: dec.elems, crs: dec.crs, stats: dec.meta.stats || { elementCount: dec.elems.length },
        slabs: dec.slabs, crcValid: dec.crcValid, format: "flbim", filename: payload.filename,
        flbimBytes: new Uint8Array(ab), parseMs: nowMs() - t0, workerUsed: false, fromCache: false,
      };
    }
    if (format === "splat") {
      const ab = payload.buffer || new ArrayBuffer(0);
      const sp = parseSplat(ab);
      if (onProgress) onProgress({ stage: "done", percent: 100, label: `Loaded ${sp.count} 3DGS splats` });
      return {
        splats: sp, elems: [], elements: [], crs: null, stats: { splatCount: sp.count },
        format: "splat", filename: payload.filename, parseMs: nowMs() - t0, workerUsed: false, fromCache: false,
      };
    }
    const text = payload.text !== null ? payload.text : utf8Decode(new Uint8Array(payload.buffer));
    let res;
    if (format === "ifcx") res = parseIFCX(text, payload.filename);
    else if (format === "dxf") res = parseDXF(text, payload.filename);
    else res = parseIFC(text, payload.filename, { onProgress });

    if (onProgress) onProgress({ stage: "encode", percent: 90, label: "Packing zero-copy .flbim stream…" });
    const flbimBytes = encodeFlbim(res.elems, res.crs, {
      modelName: payload.filename,
      sourceFormat: format,
      stats: res.stats,
    });
    if (onProgress) onProgress({ stage: "done", percent: 100, label: `Parsed ${res.elems.length} elements` });
    return {
      ...res,
      flbimBytes,
      parseMs: nowMs() - t0,
      workerUsed: false,
      fromCache: false,
    };
  }

  /**
   * Parses `.ifc`, `.ifcx`, `.dxf`, `.flbim`, or `.splat` off the main thread in `bim_worker.js`
   * using transferable ArrayBuffers and progressive chunk updates.
   * Automatically falls back to main-thread execution on `file://` or restricted Worker origins.
   */
  async function parseInWorker(fileOrText, filename = "", onProgress = null, options = {}) {
    const t0 = nowMs();
    const payload = await readInputPayload(fileOrText, filename);
    const fmt = detectFormat(payload.filename, payload.buffer ? new Uint8Array(payload.buffer) : null);

    // Optional OPFS / IDB cache fast-path
    if (options && options.cacheKey && options.useCache !== false) {
      const cached = await loadFlbimCache(options.cacheKey);
      if (cached) {
        if (onProgress) onProgress({ stage: "cache", percent: 50, label: `Restoring ${payload.filename} from ${cached.cacheBackend.toUpperCase()} cache…` });
        const dec = decodeFlbim(cached);
        if (dec.crcValid) {
          if (onProgress) onProgress({ stage: "done", percent: 100, label: `Restored ${dec.elems.length} elements in ${(nowMs() - t0).toFixed(1)} ms` });
          return {
            elems: dec.elems, elements: dec.elems, crs: dec.crs,
            stats: dec.meta.stats || { elementCount: dec.elems.length },
            slabs: dec.slabs, crcValid: true, format: "flbim", filename: payload.filename,
            flbimBytes: cached, parseMs: nowMs() - t0, workerUsed: false, fromCache: true,
            cacheBackend: cached.cacheBackend,
          };
        }
      }
    }

    const worker = (options && options.forceMainThread) ? null : ensureWorker();
    if (!worker) {
      const res = parseOnMainThread(payload, fmt, onProgress);
      if (options && options.cacheKey && res.flbimBytes) {
        saveFlbimCache(options.cacheKey, res.flbimBytes).catch(() => {});
      }
      return res;
    }

    try {
      const id = _workerJobId++;
      // Transfer ArrayBuffer to worker with zero copy
      let sendBuf = payload.buffer;
      if (!sendBuf && payload.text !== null) {
        sendBuf = utf8Encode(payload.text).buffer;
      }
      const transferBuf = sendBuf.slice(0);
      const reply = await new Promise((resolve, reject) => {
        _workerJobs.set(id, { resolve, reject, onProgress });
        worker.postMessage({
          id,
          cmd: "parse",
          filename: payload.filename,
          format: fmt,
          buffer: transferBuf,
        }, [transferBuf]);
      });

      if (reply.format === "splat") {
        return {
          splats: { data: new Float32Array(reply.splatBuffer), count: reply.splatCount },
          elems: [], elements: [], crs: null, stats: { splatCount: reply.splatCount },
          format: "splat", filename: payload.filename, parseMs: nowMs() - t0, workerUsed: true, fromCache: false,
        };
      }

      // Zero-copy decode of the transferred .flbim buffer returned by worker
      const flbimBytes = new Uint8Array(reply.flbimBuffer);
      const dec = decodeFlbim(flbimBytes);
      if (options && options.cacheKey) {
        saveFlbimCache(options.cacheKey, flbimBytes).catch(() => {});
      }
      return {
        elems: dec.elems,
        elements: dec.elems,
        crs: dec.crs,
        stats: reply.stats || dec.meta.stats || { elementCount: dec.elems.length },
        openingsCount: (reply.stats && reply.stats.openingsLinked) || 0,
        mappedItemsDeduped: (reply.stats && reply.stats.mappedItemsDeduped) || 0,
        slabs: dec.slabs,
        crcValid: dec.crcValid,
        format: reply.format || fmt,
        filename: payload.filename,
        flbimBytes,
        parseMs: nowMs() - t0,
        workerUsed: true,
        fromCache: false,
      };
    } catch (_err) {
      // Seamless fallback if worker failed (e.g., CORS / CSP / file://)
      _workerBroken = true;
      const res = parseOnMainThread(payload, fmt, onProgress);
      if (options && options.cacheKey && res.flbimBytes) {
        saveFlbimCache(options.cacheKey, res.flbimBytes).catch(() => {});
      }
      return res;
    }
  }

  // ==================================================================
  // 8. Standards-Compliant Exporters (QTO CSV, IFC5 `.ifcx`, BCF 3.0)
  // ==================================================================
  function exportQtoCsv(elements) {
    const header = "ExpressID,GlobalId,IFC_Class,Storey,Discipline,PhaseWeek,FireRatingMin,LoadBearing,Volume_m3,Area_m2,Length_m,Cost_USD,ClashStatus";
    const rows = elements.map((raw, i) => {
      const e = Number.isFinite(raw.vol) ? raw : normalizeElement(raw, i);
      return [
        `#${e.expressId}`, e.globalId, IFC_CLASSES[e.cls] || "IfcBuildingElement",
        STOREYS[e.storey] || `Level ${e.storey}`, DISCIPLINES[e.disc] || "General",
        e.phase, e.fire, e.load ? "TRUE" : "FALSE",
        e.vol.toFixed(3), e.area.toFixed(2), e.len.toFixed(2), e.cost.toFixed(2),
        e.clashFlag === 2 ? "HARD_CLASH" : e.clashFlag === 1 ? "CLEARANCE" : "OK",
      ].join(",");
    });
    return [header, ...rows].join("\n");
  }

  function exportIfcxJson(elements, modelName = "Flint Meridian HQ", crs = null) {
    return JSON.stringify({
      header: {
        id: "flint-bim-ifcx-v1",
        ifcxVersion: "ifcx_alpha_0.5",
        author: "Flint Engine v5 (Pure-Mojo WASM + WebGPU)",
        modelName,
        crs: crs || undefined,
        timestamp: new Date().toISOString(),
      },
      data: elements.map((raw, i) => {
        const e = Number.isFinite(raw.vol) && raw.min ? raw : normalizeElement(raw, i);
        const attrs = {
          expressId: e.expressId,
          globalId: e.globalId,
          "bsi::ifc::class": IFC_CLASSES[e.cls] || "IfcBuildingElement",
          storey: e.storey,
          discipline: e.disc,
          cls: e.cls,
          shape: e.shape,
          phaseWeek: e.phase,
          "bsi::ifc::prop::FireRating": e.fire,
          "bsi::ifc::prop::LoadBearing": Boolean(e.load),
          "bsi::ifc::qto::NetVolume": Number(e.vol.toFixed(4)),
          "bsi::ifc::qto::GrossArea": Number(e.area.toFixed(4)),
          "flint::bim::costUsd": Number(e.cost.toFixed(2)),
          "flint::bim::aabb": { min: e.min, max: e.max },
          color: e.rgb,
          opacity: e.alpha,
        };
        if (Array.isArray(e.openings) && e.openings.length > 0) {
          attrs["flint::bim::openings"] = e.openings;
        }
        if (e.sweptSpine) {
          attrs["flint::bim::sweptSpine"] = {
            points: e.sweptSpine.points,
            radius: e.sweptSpine.radius,
            innerRadius: e.sweptSpine.innerRadius || 0,
            length: e.sweptSpine.length || 0,
          };
        }
        return {
          path: `/${STOREYS[e.storey] || "Level"}/${IFC_CLASSES[e.cls]}_${e.expressId}`,
          attributes: attrs,
        };
      }),
    }, null, 2);
  }

  function exportBcfJson(clashes, elements) {
    return JSON.stringify({
      bcfVersion: "3.0",
      generator: "Flint BIM Studio (Pure-Mojo WASM Clash Engine)",
      generatedAt: new Date().toISOString(),
      topics: clashes.map((c, idx) => {
        const a = elements[c.elemA];
        const b = elements[c.elemB];
        return {
          guid: makeGlobalId(9000 + idx),
          topicType: c.severity === 2 ? "HardClash" : "ClearanceClash",
          priority: c.severity === 2 ? "Critical" : "Warning",
          title: `${c.severity === 2 ? "HARD CLASH" : "CLEARANCE"}: ${IFC_CLASSES[a.cls]} #${a.expressId} vs ${IFC_CLASSES[b.cls]} #${b.expressId}`,
          description: c.severity === 2
            ? `Solid volume overlap of ${(c.overlapM3 * 1000).toFixed(1)} L between ${DISCIPLINES[a.disc]} and ${DISCIPLINES[b.disc]} on ${STOREYS[a.storey]}.`
            : `Clearance violation of ${c.gapMm.toFixed(1)} mm between ${DISCIPLINES[a.disc]} and ${DISCIPLINES[b.disc]} on ${STOREYS[a.storey]}.`,
          components: [
            { ifcGuid: a.globalId, expressId: a.expressId, class: IFC_CLASSES[a.cls], discipline: DISCIPLINES[a.disc] },
            { ifcGuid: b.globalId, expressId: b.expressId, class: IFC_CLASSES[b.cls], discipline: DISCIPLINES[b.disc] },
          ],
          viewpoint: {
            target: [Number(c.cx.toFixed(3)), Number(c.cy.toFixed(3)), Number(c.cz.toFixed(3))],
            cameraPosition: [Number((c.cx + 4.5).toFixed(3)), Number((c.cy + 2.2).toFixed(3)), Number((c.cz + 4.5).toFixed(3))],
          },
        };
      }),
    }, null, 2);
  }

  root.FlintBimIO = {
    // Constants & Utilities
    IFC_CLASSES,
    DISCIPLINES,
    STOREYS,
    CLASS_DEFAULTS,
    CANONICAL_SAMPLE_PRESETS,
    FLBIM_MAGIC,
    FLBIM_VERSION,
    FLBIM_HEADER_BYTES,
    makeGlobalId,
    crc32,

    // v2 Backward-Compatible Parsers & Exporters
    parseIfcStepText,
    parseIfcxJsonText,
    parseDxfText,
    exportQtoCsv,
    exportIfcxJson,
    exportBcfJson,

    // v5 Canonical Aliases & Expanded IFC4.3 / CSG Parsers
    parseIFC,
    parseIFCX,
    parseDXF,
    parseSplat,
    exportIFCX: exportIfcxJson,
    exportQtoCSV: exportQtoCsv,
    exportBCF: exportBcfJson,

    // R4 Canonical buildingSMART STEP Sample Generator
    buildCanonicalSampleIFC,

    // R7 Zero-Copy Binary `.flbim` Codec
    encodeFlbim,
    decodeFlbim,

    // R7 Web Worker Off-Thread Parser
    parseInWorker,
    terminateWorker,

    // R7 OPFS + IndexedDB Offline Cache
    saveFlbimCache,
    loadFlbimCache,
    listFlbimCache,
    clearFlbimCache,
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
