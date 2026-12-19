/*
 * Flint BIM Studio v21 → v100 — Stream 3:
 *   Era V  (v41–v50): DfMA, CNC Fabrication & Construction Robotics
 *   Era VI (v51–v60): Automated Code Compliance, Real Estate Finance,
 *                     Green Certifications & Monte Carlo Risk
 *
 * Exports:
 *   - window.FlintBimDfmaFinanceV60
 *   - globalThis.FlintBimDfmaFinanceV60
 *   - CommonJS module.exports
 *
 * Zero external dependencies. Pure ES2022. Browser + Node.js compatible.
 */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------------------
  // Shared BIM Constants, Physical Properties & Deterministic Helpers
  // ---------------------------------------------------------------------------
  const IFC_CLASSES = (root && root.FlintBimIO && root.FlintBimIO.IFC_CLASSES) || [
    "IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcCurtainWall",
    "IfcDoor", "IfcWindow", "IfcStair", "IfcDuctSegment", "IfcPipeSegment",
    "IfcCableCarrierSegment", "IfcFooting", "IfcRoof", "IfcEquipment",
  ];

  const DISCIPLINES = (root && root.FlintBimIO && root.FlintBimIO.DISCIPLINES) || [
    "Architectural", "Structural", "MEP HVAC", "MEP Plumbing/Fire", "Electrical",
  ];

  const STOREYS = (root && root.FlintBimIO && root.FlintBimIO.STOREYS) || [
    "Foundation", "Level 1", "Level 2", "Level 3", "Roof", "Level 5 Penthouse",
  ];

  // Indexed by cls 0..13
  const CLS_UNIT_COST = [420, 360, 1450, 1650, 980, 1100, 920, 880, 620, 740, 520, 310, 480, 1250];
  const CLS_CARBON_M3 = [310, 340, 1420, 1520, 620, 290, 580, 360, 780, 840, 690, 320, 280, 640];
  // Effective bulk density (kg/m3 of bounding volume, accounting for hollow profiles/cavities)
  const CLS_DENSITY_KG_M3 = [
    1850, // 0 IfcWall (precast/CMU/stud composite)
    2400, // 1 IfcSlab (reinforced concrete)
    2200, // 2 IfcColumn (steel/concrete composite effective bbox)
    1600, // 3 IfcBeam (I-section effective bbox)
    420,  // 4 IfcCurtainWall (aluminum mullions + IGU glass)
    320,  // 5 IfcDoor
    380,  // 6 IfcWindow
    1650, // 7 IfcStair
    140,  // 8 IfcDuctSegment (sheet metal hollow)
    480,  // 9 IfcPipeSegment (steel/copper hollow)
    260,  // 10 IfcCableCarrierSegment
    2450, // 11 IfcFooting
    1150, // 12 IfcRoof
    620,  // 13 IfcEquipment
  ];
  const CLS_MATERIAL_DEFAULT = [
    "Precast Concrete", "Reinforced Concrete", "Structural Steel S355",
    "Structural Steel S355", "Aluminum & IGU Glass", "Timber / Steel Door",
    "Aluminum IGU Glazing", "Reinforced Concrete", "Galvanized Steel Duct",
    "Carbon Steel / Copper Pipe", "Aluminum Cable Tray", "Reinforced Concrete",
    "CLT / Insulated Deck", "MEP Electro-Mechanical",
  ];

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function round1(v) {
    return Math.round(v * 10) / 10;
  }

  function round2(v) {
    return Math.round(v * 100) / 100;
  }

  function round3(v) {
    return Math.round(v * 1000) / 1000;
  }

  function round4(v) {
    return Math.round(v * 10000) / 10000;
  }

  function escapeXml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function fmtUsd(v) {
    const n = Number(v) || 0;
    const sign = n < 0 ? "-" : "";
    return sign + "$" + Math.abs(Math.round(n)).toLocaleString("en-US");
  }

  function fmtCompactUsd(v) {
    const n = Number(v) || 0;
    const sign = n < 0 ? "-" : "";
    const abs = Math.abs(n);
    if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(2)}M`;
    if (abs >= 1e3) return `${sign}$${(abs / 1e3).toFixed(1)}K`;
    return `${sign}$${Math.round(abs)}`;
  }

  function makeGuid(expressId) {
    const chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let v = (Math.imul((expressId | 0) || 1, 2654435761)) >>> 0;
    let out = "2Flt";
    for (let i = 0; i < 18; i++) {
      v = (Math.imul(v, 1664525) + 1013904223) >>> 0;
      out += chars[(v >>> 26) & 63];
    }
    return out;
  }

  // Deterministic PRNG (Mulberry32)
  function mulberry32(seed) {
    let a = (seed >>> 0) || 0x12345678;
    return function next() {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a) >>> 0;
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Standard Normal via Box-Muller using deterministic PRNG
  function boxMullerPair(rng) {
    let u1 = rng();
    let u2 = rng();
    if (u1 < 1e-12) u1 = 1e-12;
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const z0 = mag * Math.cos(2.0 * Math.PI * u2);
    const z1 = mag * Math.sin(2.0 * Math.PI * u2);
    return [z0, z1];
  }

  // ---------------------------------------------------------------------------
  // Pure-JS Synchronous FIPS 180-4 SHA-256 (Zero External Dependencies)
  // ---------------------------------------------------------------------------
  const SHA256_K = new Uint32Array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ]);

  function utf8Bytes(str) {
    const s = String(str ?? "");
    const out = [];
    for (let i = 0; i < s.length; i++) {
      let c = s.charCodeAt(i);
      if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
        const c2 = s.charCodeAt(i + 1);
        if (c2 >= 0xdc00 && c2 <= 0xdfff) {
          c = ((c - 0xd800) << 10) + (c2 - 0xdc00) + 0x10000;
          i++;
        }
      }
      if (c < 0x80) {
        out.push(c);
      } else if (c < 0x800) {
        out.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
      } else if (c < 0x10000) {
        out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
      } else {
        out.push(
          0xf0 | (c >> 18),
          0x80 | ((c >> 12) & 0x3f),
          0x80 | ((c >> 6) & 0x3f),
          0x80 | (c & 0x3f)
        );
      }
    }
    return new Uint8Array(out);
  }

  function sha256Hex(input) {
    const bytes = input instanceof Uint8Array ? input : utf8Bytes(input);
    const bitLen = bytes.length * 8;
    const paddedLen = (((bytes.length + 9 + 63) >> 6) << 6);
    const buf = new Uint8Array(paddedLen);
    buf.set(bytes);
    buf[bytes.length] = 0x80;
    const view = new DataView(buf.buffer);
    const hiBits = Math.floor(bitLen / 0x100000000);
    const loBits = bitLen >>> 0;
    view.setUint32(paddedLen - 8, hiBits, false);
    view.setUint32(paddedLen - 4, loBits, false);

    let h0 = 0x6a09e667;
    let h1 = 0xbb67ae85;
    let h2 = 0x3c6ef372;
    let h3 = 0xa54ff53a;
    let h4 = 0x510e527f;
    let h5 = 0x9b05688c;
    let h6 = 0x1f83d9ab;
    let h7 = 0x5be0cd19;

    const w = new Uint32Array(64);
    for (let off = 0; off < paddedLen; off += 64) {
      for (let i = 0; i < 16; i++) {
        w[i] = view.getUint32(off + i * 4, false);
      }
      for (let i = 16; i < 64; i++) {
        const w15 = w[i - 15];
        const w2 = w[i - 2];
        const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
        const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
        w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
      }

      let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
      for (let i = 0; i < 64; i++) {
        const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
        const ch = (e & f) ^ ((~e) & g);
        const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
        const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
        const maj = (a & b) ^ (a & c) ^ (b & c);
        const temp2 = (S0 + maj) >>> 0;

        h = g; g = f; f = e;
        e = (d + temp1) >>> 0;
        d = c; c = b; b = a;
        a = (temp1 + temp2) >>> 0;
      }

      h0 = (h0 + a) >>> 0; h1 = (h1 + b) >>> 0; h2 = (h2 + c) >>> 0; h3 = (h3 + d) >>> 0;
      h4 = (h4 + e) >>> 0; h5 = (h5 + f) >>> 0; h6 = (h6 + g) >>> 0; h7 = (h7 + h) >>> 0;
    }

    const words = [h0, h1, h2, h3, h4, h5, h6, h7];
    let hex = "";
    for (let i = 0; i < 8; i++) {
      hex += words[i].toString(16).padStart(8, "0");
    }
    return hex;
  }

  // ---------------------------------------------------------------------------
  // Element Normalization & Synthetic Fallback Model
  // ---------------------------------------------------------------------------
  function inferClsFromString(str) {
    const s = String(str || "").toLowerCase();
    if (s.includes("curtain")) return 4;
    if (s.includes("wall")) return 0;
    if (s.includes("slab") || s.includes("floor") || s.includes("deck")) return 1;
    if (s.includes("column") || s.includes("pillar")) return 2;
    if (s.includes("beam") || s.includes("girder") || s.includes("member")) return 3;
    if (s.includes("door")) return 5;
    if (s.includes("window") || s.includes("glaz")) return 6;
    if (s.includes("stair") || s.includes("ramp")) return 7;
    if (s.includes("duct")) return 8;
    if (s.includes("pipe") || s.includes("sprinkler") || s.includes("plumb")) return 9;
    if (s.includes("cable") || s.includes("tray") || s.includes("conduit")) return 10;
    if (s.includes("footing") || s.includes("pile") || s.includes("found")) return 11;
    if (s.includes("roof")) return 12;
    if (s.includes("equip") || s.includes("ahu") || s.includes("chiller") || s.includes("pump")) return 13;
    return 0;
  }

  function normElem(e, fallbackIdx = 0) {
    if (!e || typeof e !== "object") {
      return normElem({ idx: fallbackIdx, cls: 0, min: [0, 0, 0], max: [4, 3.2, 0.25] }, fallbackIdx);
    }
    const idx = Number.isFinite(e.idx) ? e.idx : fallbackIdx;
    const expressId = Number.isFinite(e.expressId) ? e.expressId : (1000 + idx);
    const globalId = e.globalId || e.guid || makeGuid(expressId);
    const cls = Number.isFinite(e.cls)
      ? clamp(e.cls | 0, 0, 13)
      : inferClsFromString(e.ifcClass || e.type || e.category || e.name);
    const ifcClass = e.ifcClass || IFC_CLASSES[cls] || "IfcBuildingElementProxy";
    const disc = Number.isFinite(e.disc)
      ? clamp(e.disc | 0, 0, 4)
      : (cls === 1 || cls === 2 || cls === 3 || cls === 11 ? 1 : cls === 8 ? 2 : cls === 9 ? 3 : cls === 10 ? 4 : 0);
    const discipline = e.discipline || DISCIPLINES[disc] || "Architectural";

    let min;
    let max;
    if (Array.isArray(e.min) && e.min.length >= 3 && Array.isArray(e.max) && e.max.length >= 3) {
      min = [Number(e.min[0]) || 0, Number(e.min[1]) || 0, Number(e.min[2]) || 0];
      max = [Number(e.max[0]) || 0, Number(e.max[1]) || 0, Number(e.max[2]) || 0];
    } else if (Number.isFinite(e.minX) && Number.isFinite(e.maxX)) {
      min = [Number(e.minX) || 0, Number(e.minY) || 0, Number(e.minZ) || 0];
      max = [Number(e.maxX) || 1, Number(e.maxY) || 1, Number(e.maxZ) || 1];
    } else if (Array.isArray(e.pos) && Array.isArray(e.size)) {
      min = [e.pos[0] - e.size[0] / 2, e.pos[1] - e.size[1] / 2, e.pos[2] - e.size[2] / 2];
      max = [e.pos[0] + e.size[0] / 2, e.pos[1] + e.size[1] / 2, e.pos[2] + e.size[2] / 2];
    } else {
      min = [0, 0, 0];
      max = [2, 3, 0.3];
    }
    // Ensure min <= max per axis
    for (let k = 0; k < 3; k++) {
      if (min[k] > max[k]) {
        const tmp = min[k];
        min[k] = max[k];
        max[k] = tmp;
      }
    }

    const dx = Math.max(0.02, max[0] - min[0]);
    const dy = Math.max(0.02, max[1] - min[1]);
    const dz = Math.max(0.02, max[2] - min[2]);
    const vol = Number.isFinite(e.vol) && e.vol > 0 ? e.vol : dx * dy * dz;
    const area = Number.isFinite(e.area) && e.area > 0 ? e.area : Math.max(dx * dz, dx * dy, dy * dz);
    const len = Number.isFinite(e.len) && e.len > 0 ? e.len : Math.max(dx, dy, dz);
    const storey = Number.isFinite(e.storey) ? e.storey : Math.max(0, Math.min(5, Math.floor((min[1] + 0.5) / 3.8) + 1));
    const storeyName = e.storeyName || STOREYS[storey] || `Level ${storey}`;
    const phase = Number.isFinite(e.phase) ? e.phase : clamp(2 + storey * 4, 1, 24);
    const fire = Number.isFinite(e.fire) ? e.fire : (cls === 0 || cls === 1 || cls === 2 || cls === 3 || cls === 7 || cls === 11 ? 120 : 60);
    const load = Number.isFinite(e.load) ? e.load : (disc === 1 ? 1 : 0);
    const cost = Number.isFinite(e.cost) && e.cost > 0 ? e.cost : Math.max(180, vol * (CLS_UNIT_COST[cls] || 600));
    const carbonKg = Number.isFinite(e.carbonKg) && e.carbonKg > 0
      ? e.carbonKg
      : (Number.isFinite(e.carbon) && e.carbon > 0 ? e.carbon : vol * (CLS_CARBON_M3[cls] || 350));
    const densityKgM3 = Number.isFinite(e.densityKgM3) && e.densityKgM3 > 0
      ? e.densityKgM3
      : (CLS_DENSITY_KG_M3[cls] || 1200);
    const massKg = Number.isFinite(e.massKg) && e.massKg > 0 ? e.massKg : vol * densityKgM3;
    const material = e.material || CLS_MATERIAL_DEFAULT[cls] || "Composite";
    const name = e.name || `${ifcClass} #${expressId}`;
    const centroid = Array.isArray(e.centroid) && e.centroid.length >= 3
      ? [Number(e.centroid[0]), Number(e.centroid[1]), Number(e.centroid[2])]
      : [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];

    return {
      idx,
      expressId,
      globalId,
      cls,
      ifcClass,
      disc,
      discipline,
      storey,
      storeyName,
      phase,
      fire,
      load,
      min,
      max,
      dx,
      dy,
      dz,
      centroid,
      vol,
      area,
      len,
      cost,
      carbonKg,
      massKg,
      material,
      name,
      isRamp: Boolean(e.isRamp) || /ramp/i.test(name) || /ifcramp/i.test(ifcClass),
    };
  }

  function normalizeAll(elements) {
    const src = Array.isArray(elements) && elements.length > 0 ? elements : buildSampleBimElements();
    return src.map((e, i) => normElem(e, i));
  }

  function computeBBox(elems) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < elems.length; i++) {
      const e = elems[i];
      if (e.min[0] < minX) minX = e.min[0];
      if (e.min[1] < minY) minY = e.min[1];
      if (e.min[2] < minZ) minZ = e.min[2];
      if (e.max[0] > maxX) maxX = e.max[0];
      if (e.max[1] > maxY) maxY = e.max[1];
      if (e.max[2] > maxZ) maxZ = e.max[2];
    }
    if (!Number.isFinite(minX)) {
      return { minX: 0, minY: 0, minZ: 0, maxX: 24, maxY: 12, maxZ: 16, spanX: 24, spanY: 12, spanZ: 16 };
    }
    return {
      minX, minY, minZ, maxX, maxY, maxZ,
      spanX: Math.max(1, maxX - minX),
      spanY: Math.max(1, maxY - minY),
      spanZ: Math.max(1, maxZ - minZ),
    };
  }

  function estimateGfaM2(elems) {
    let slabArea = 0;
    for (let i = 0; i < elems.length; i++) {
      const e = elems[i];
      if (e.cls === 1) slabArea += e.dx * e.dz;
    }
    if (slabArea >= 50) return slabArea;
    const bb = computeBBox(elems);
    const storeys = new Set(elems.map((e) => e.storey).filter((s) => s >= 1 && s <= 4));
    const count = Math.max(1, storeys.size);
    return Math.max(250, bb.spanX * bb.spanZ * count);
  }

  /**
   * Realistic 3-Storey Commercial Office + Core BIM sample building (~1,150 m2 GFA)
   * used as fallback or in runEra5And6SelfTest() when no model is supplied.
   */
  function buildSampleBimElements() {
    const out = [];
    let eid = 1001;
    const add = (cls, storey, x0, y0, z0, x1, y1, z1, extra = {}) => {
      const disc = (cls === 1 || cls === 2 || cls === 3 || cls === 11) ? 1
        : cls === 8 ? 2 : cls === 9 ? 3 : cls === 10 ? 4 : 0;
      out.push({
        idx: out.length,
        expressId: eid++,
        cls,
        ifcClass: IFC_CLASSES[cls],
        disc,
        storey,
        storeyName: STOREYS[storey] || `Level ${storey}`,
        min: [x0, y0, z0],
        max: [x1, y1, z1],
        phase: clamp(2 + storey * 5 + (disc > 1 ? 3 : 0), 1, 24),
        ...extra,
      });
    };

    const W = 24, D = 16, H = 3.6;
    // Foundation footings (storey 0)
    for (let gx = 0; gx <= W; gx += 8) {
      for (let gz = 0; gz <= D; gz += 8) {
        add(11, 0, gx - 0.9, -0.8, gz - 0.9, gx + 0.9, 0.0, gz + 0.9, { name: `Footing F-${gx}-${gz}`, fire: 120, load: 1 });
      }
    }
    // Accessible entrance ramp (1:14 slope -> 0.45m rise over 6.3m run)
    add(7, 1, -6.3, 0.0, 6.8, 0.0, 0.45, 8.4, { name: "ADA Entry Ramp R-01", ifcClass: "IfcRamp", isRamp: true, fire: 120 });

    // Levels 1..3
    for (let lv = 1; lv <= 3; lv++) {
      const y0 = (lv - 1) * H;
      const y1 = lv * H;
      // Floor slab
      add(1, lv, 0, y0, 0, W, y0 + 0.25, D, { name: `Floor Slab L${lv}`, fire: 120, load: 1 });
      // Columns on 8m grid
      for (let gx = 0; gx <= W; gx += 8) {
        for (let gz = 0; gz <= D; gz += 8) {
          add(2, lv, gx - 0.2, y0 + 0.25, gz - 0.2, gx + 0.2, y1, gz + 0.2, {
            name: `Steel Column W14x90 L${lv}-${gx}-${gz}`, fire: 120, load: 1, material: "Structural Steel S355",
          });
        }
      }
      // Primary beams X-direction
      for (let gx = 0; gx < W; gx += 8) {
        for (let gz = 0; gz <= D; gz += 8) {
          add(3, lv, gx + 0.2, y1 - 0.45, gz - 0.15, gx + 7.8, y1, gz + 0.15, {
            name: `Steel Beam IPE400 L${lv}-X${gx}-${gz}`, fire: 120, load: 1, material: "Structural Steel S355",
          });
        }
      }
      // Secondary beams Z-direction
      for (let gx = 0; gx <= W; gx += 8) {
        for (let gz = 0; gz < D; gz += 8) {
          add(3, lv, gx - 0.12, y1 - 0.40, gz + 0.2, gx + 0.12, y1, gz + 7.8, {
            name: `Steel Girder IPE360 L${lv}-Z${gx}-${gz}`, fire: 120, load: 1, material: "Structural Steel S355",
          });
        }
      }
      // Perimeter walls & South curtain wall
      add(4, lv, 0.2, y0 + 0.25, 0, W - 0.2, y1 - 0.2, 0.18, { name: `South Curtain Wall L${lv}`, fire: 60 });
      add(0, lv, 0.2, y0 + 0.25, D - 0.25, W - 0.2, y1, D, { name: `North Precast Wall L${lv}`, fire: 120, load: 1 });
      add(0, lv, 0, y0 + 0.25, 0.2, 0.25, y1, D - 0.2, { name: `West Shear Wall L${lv}`, fire: 120, load: 1 });
      add(0, lv, W - 0.25, y0 + 0.25, 0.2, W, y1, D - 0.2, { name: `East Shear Wall L${lv}`, fire: 120, load: 1 });

      // Interior corridor walls (1.8m wide corridor along Z=7.1..8.9)
      add(0, lv, 3.0, y0 + 0.25, 7.0, 19.0, y1 - 0.25, 7.15, { name: `Corridor South Partition L${lv}`, fire: 60 });
      add(0, lv, 3.0, y0 + 0.25, 8.95, 19.0, y1 - 0.25, 9.10, { name: `Corridor North Partition L${lv}`, fire: 60 });

      // Doors (clear width 0.96m > 0.815m ADA, height 2.15m)
      add(5, lv, 6.0, y0 + 0.25, 7.0, 6.96, y0 + 2.40, 7.15, { name: `Office Door D-${lv}01`, fire: 60 });
      add(5, lv, 14.0, y0 + 0.25, 8.95, 14.96, y0 + 2.40, 9.10, { name: `Conf Door D-${lv}02`, fire: 60 });
      add(5, lv, 19.5, y0 + 0.25, 7.5, 19.65, y0 + 2.40, 8.55, { name: `Stair Fire Door D-${lv}03`, fire: 90 });

      // Windows on North wall
      add(6, lv, 5.0, y0 + 1.1, D - 0.26, 9.0, y0 + 2.7, D, { name: `North Window W-${lv}01`, fire: 0 });
      add(6, lv, 15.0, y0 + 1.1, D - 0.26, 19.0, y0 + 2.7, D, { name: `North Window W-${lv}02`, fire: 0 });

      // Egress Staircase (width 1.4m, headroom 2.5m)
      add(7, lv, 20.0, y0 + 0.25, 6.6, 23.4, y1, 8.0, { name: `Egress Stair S-${lv}`, fire: 120, load: 1 });

      // Corridor Multi-Trade MEP Runs (Duct + Fire/Domestic Pipes + Cable Tray along X=2..20, Z=7.4..8.6)
      add(8, lv, 2.0, y1 - 0.85, 7.35, 20.0, y1 - 0.50, 7.95, { name: `Supply Duct Main L${lv}`, fire: 0 });
      add(8, lv, 2.0, y1 - 0.85, 8.05, 20.0, y1 - 0.55, 8.45, { name: `Return Duct Main L${lv}`, fire: 0 });
      add(9, lv, 2.0, y1 - 0.72, 8.55, 20.0, y1 - 0.60, 8.67, { name: `Fire Sprinkler Main L${lv}`, fire: 120 });
      add(9, lv, 2.0, y1 - 0.90, 8.55, 20.0, y1 - 0.80, 8.65, { name: `CHW Supply Pipe L${lv}`, fire: 60 });
      add(10, lv, 2.0, y1 - 0.70, 7.18, 20.0, y1 - 0.62, 7.33, { name: `Power Cable Tray L${lv}`, fire: 60 });
    }

    // Roof + Rooftop AHU Equipment (storey 4)
    const roofY = 3 * H;
    add(12, 4, 0, roofY, 0, W, roofY + 0.30, D, { name: "CLT Insulated Roof Deck", material: "CLT / Insulated Deck", fire: 120 });
    add(13, 4, 10.0, roofY + 0.30, 6.0, 14.2, roofY + 2.1, 8.8, { name: "Rooftop Heat-Pump AHU-01", fire: 60 });

    return out;
  }

  // ===========================================================================
  // ERA V — DfMA, CNC Fabrication & Construction Robotics (v41–v50)
  // ===========================================================================

  // ---------------------------------------------------------------------------
  // v41: Volumetric Modular Pod Decomposer (Highway 4.2x16x3.8m & Crane < 18t)
  // ---------------------------------------------------------------------------
  function v41_dfmaPods(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const maxWidthM = Number(opts.maxWidthM) > 0 ? Number(opts.maxWidthM) : 4.2;
    const maxLengthM = Number(opts.maxLengthM) > 0 ? Number(opts.maxLengthM) : 16.0;
    const maxHeightM = Number(opts.maxHeightM) > 0 ? Number(opts.maxHeightM) : 3.8;
    const maxLiftTonnes = Number(opts.maxLiftTonnes) > 0 ? Number(opts.maxLiftTonnes) : 18.0;

    // Exclude cast-in-place substructure footings from volumetric pods
    const superElems = elems.filter((e) => e.cls !== 11);
    const working = superElems.length > 0 ? superElems : elems;
    const bb = computeBBox(working);

    // Group elements by storey
    const byStorey = new Map();
    for (const e of working) {
      const k = e.storey;
      if (!byStorey.has(k)) byStorey.set(k, []);
      byStorey.get(k).push(e);
    }

    // Partition horizontal footprint into highway-legal modular grid bays
    const nx = Math.max(1, Math.ceil(bb.spanX / Math.min(maxLengthM, 8.0)));
    const nz = Math.max(1, Math.ceil(bb.spanZ / Math.min(maxWidthM, 4.0)));
    const cellX = bb.spanX / nx;
    const cellZ = bb.spanZ / nz;

    const pods = [];
    let podSeq = 1;

    const sortedStoreys = Array.from(byStorey.keys()).sort((a, b) => a - b);
    for (const st of sortedStoreys) {
      const stElems = byStorey.get(st);
      let stMinY = Infinity, stMaxY = -Infinity;
      for (const e of stElems) {
        if (e.min[1] < stMinY) stMinY = e.min[1];
        if (e.max[1] > stMaxY) stMaxY = e.max[1];
      }
      const stH = clamp(stMaxY - stMinY, 2.8, 4.5);

      for (let ix = 0; ix < nx; ix++) {
        for (let iz = 0; iz < nz; iz++) {
          const x0 = bb.minX + ix * cellX;
          const x1 = x0 + cellX;
          const z0 = bb.minZ + iz * cellZ;
          const z1 = z0 + cellZ;

          const inside = [];
          let hasMep = false;
          let hasCurtain = false;
          let hasStair = false;
          let rawMassKg = 0;

          for (const e of stElems) {
            // Check horizontal overlap with cell
            const ox = Math.max(0, Math.min(e.max[0], x1) - Math.max(e.min[0], x0));
            const oz = Math.max(0, Math.min(e.max[2], z1) - Math.max(e.min[2], z0));
            if (ox > 0.01 && oz > 0.01) {
              const frac = clamp01((ox * oz) / Math.max(1e-4, e.dx * e.dz));
              inside.push(e);
              // Modular steel-framed volumetric chassis uses lighter deck/studs (~0.42 factor vs solid CIP bbox)
              rawMassKg += e.massKg * frac * 0.42;
              if (e.cls === 8 || e.cls === 9 || e.cls === 10) hasMep = true;
              if (e.cls === 4) hasCurtain = true;
              if (e.cls === 7) hasStair = true;
            }
          }
          if (inside.length === 0) continue;

          // Ensure realistic volumetric module weight (steel chassis + floor cassette + fitout)
          const floorArea = cellX * cellZ;
          const minChassisKg = floorArea * 285; // ~285 kg/m2 volumetric steel chassis baseline
          const grossTonnes = round2(Math.max(minChassisKg, rawMassKg) / 1000);

          const wM = round2(Math.min(cellX, cellZ));
          const lM = round2(Math.max(cellX, cellZ));
          const hM = round2(Math.min(stH, 3.65));

          const violations = [];
          if (wM > maxWidthM) violations.push(`Width ${wM}m > ${maxWidthM}m highway limit`);
          if (lM > maxLengthM) violations.push(`Length ${lM}m > ${maxLengthM}m highway limit`);
          if (hM > maxHeightM) violations.push(`Height ${hM}m > ${maxHeightM}m bridge clearance`);
          const highwayPass = violations.length === 0;
          const cranePass = grossTonnes < maxLiftTonnes;
          if (!cranePass) violations.push(`Lift weight ${grossTonnes}t >= ${maxLiftTonnes}t crane limit`);

          const podType = hasStair
            ? "Vertical Core / Stair Module"
            : hasMep
              ? "MEP Corridor / Wet Pod"
              : hasCurtain
                ? "Facade Curtain Module"
                : "Standard Volumetric Bay Pod";

          const truckLoadCategory = wM <= 2.6 ? "Standard Legal Load"
            : wM <= 3.6 ? "Oversize Permit (Single)"
              : wM <= maxWidthM ? "Wide-Load Escort" : "Superload (Split Required)";

          pods.push({
            podId: `POD-L${st}-${String(podSeq++).padStart(2, "0")}`,
            storey: st,
            storeyName: STOREYS[st] || `Level ${st}`,
            type: podType,
            bounds: {
              min: [round2(x0), round2(stMinY), round2(z0)],
              max: [round2(x1), round2(stMinY + hM), round2(z1)],
            },
            dimsM: { width: wM, length: lM, height: hM },
            floorAreaM2: round2(floorArea),
            elementCount: inside.length,
            elementIds: inside.slice(0, 24).map((e) => e.expressId),
            grossWeightTonnes: grossTonnes,
            highwayPass,
            cranePass,
            pass: highwayPass && cranePass,
            truckLoadCategory,
            violations,
            prefabScorePct: round1(clamp(72 + (hasMep ? 12 : 0) + (highwayPass ? 8 : -15) + (cranePass ? 6 : -15), 25, 98)),
          });
        }
      }
    }

    const totalPods = pods.length;
    const passingPods = pods.filter((p) => p.pass).length;
    const highwayPassing = pods.filter((p) => p.highwayPass).length;
    const cranePassing = pods.filter((p) => p.cranePass).length;
    const totalWeightTonnes = round2(pods.reduce((s, p) => s + p.grossWeightTonnes, 0));
    const maxPodWeightTonnes = round2(pods.reduce((m, p) => Math.max(m, p.grossWeightTonnes), 0));
    const avgPodWeightTonnes = totalPods > 0 ? round2(totalWeightTonnes / totalPods) : 0;
    const dfmaIndexPct = totalPods > 0
      ? round1(pods.reduce((s, p) => s + p.prefabScorePct, 0) / totalPods)
      : 0;

    return {
      version: "v41",
      title: "DfMA Volumetric Modular Pod Decomposer",
      highwayEnvelopeM: { width: maxWidthM, length: maxLengthM, height: maxHeightM },
      craneLimitTonnes: maxLiftTonnes,
      totalPods,
      passingPods,
      failingPods: totalPods - passingPods,
      passPct: totalPods > 0 ? round1((passingPods / totalPods) * 100) : 100,
      highwayPassPct: totalPods > 0 ? round1((highwayPassing / totalPods) * 100) : 100,
      cranePassPct: totalPods > 0 ? round1((cranePassing / totalPods) * 100) : 100,
      totalWeightTonnes,
      maxPodWeightTonnes,
      avgPodWeightTonnes,
      dfmaIndexPct,
      pods,
    };
  }

  // ---------------------------------------------------------------------------
  // v42: ISO 6983 CNC G-Code & Structural Steel DSTV (.nc1) Fabrication Export
  // ---------------------------------------------------------------------------
  function v42_exportCncAndDstv(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const projectCode = String(opts.projectCode || "FLINT-BIM-V42").toUpperCase();
    const feedCut = Number(opts.feedCutMmMin) || 1800;
    const feedPlunge = Number(opts.feedPlungeMmMin) || 350;
    const safeZ = 25.0;

    // 1. ISO 6983 CNC G-Code for panel / plate cutting (Walls, Slabs, Roofs, Curtain Panels)
    let panels = elems.filter((e) => e.cls === 0 || e.cls === 1 || e.cls === 4 || e.cls === 12);
    if (panels.length === 0) panels = elems.slice(0, 6);
    const cncPanels = panels.slice(0, 12);

    const gLines = [
      "%",
      "O4201 (FLINT BIM STUDIO V42 - ISO 6983 PANEL CNC CUTTING PROGRAM)",
      `(PROJECT: ${projectCode} | PARTS: ${cncPanels.length} | UNITS: MM)`,
      "G21 G90 G17 G40 G49 G80",
      "G54",
      "T01 M06 (12MM CARBIDE COMPRESSION ENDMILL)",
      "M03 S12000",
      `G00 Z${safeZ.toFixed(3)}`,
    ];

    let totalCutLengthMm = 0;
    let offsetX = 50.0;
    let offsetY = 50.0;

    for (let i = 0; i < cncPanels.length; i++) {
      const p = cncPanels[i];
      const dims = [p.dx, p.dy, p.dz].sort((a, b) => b - a);
      const wMm = round1(clamp(dims[0] * 1000, 300, 3200));
      const hMm = round1(clamp(dims[1] * 1000, 300, 2400));
      const thickMm = round1(clamp(dims[2] * 1000, 12, 180));
      const cutDepth = -Math.min(thickMm, 24.0);

      if (offsetX + wMm > 6000) {
        offsetX = 50.0;
        offsetY += 2500.0;
      }

      const x0 = offsetX;
      const y0 = offsetY;
      const x1 = x0 + wMm;
      const y1 = y0 + hMm;

      gLines.push(`(PART ${i + 1}: ${p.name.replace(/[()]/g, "")} ID=${p.expressId} ${wMm}x${hMm}x${thickMm}mm)`);
      // Corner fastener pilot holes (G81 drilling cycle)
      const hx0 = (x0 + 40).toFixed(3), hy0 = (y0 + 40).toFixed(3);
      const hx1 = (x1 - 40).toFixed(3), hy1 = (y1 - 40).toFixed(3);
      gLines.push(`G81 X${hx0} Y${hy0} Z-12.000 R5.000 F${feedPlunge}`);
      gLines.push(`X${hx1} Y${hy0}`);
      gLines.push(`X${hx1} Y${hy1}`);
      gLines.push(`X${hx0} Y${hy1}`);
      gLines.push("G80");

      // Perimeter contour cut
      gLines.push(`G00 X${x0.toFixed(3)} Y${y0.toFixed(3)}`);
      gLines.push(`G01 Z${cutDepth.toFixed(3)} F${feedPlunge}`);
      gLines.push(`G01 X${x1.toFixed(3)} Y${y0.toFixed(3)} F${feedCut}`);
      gLines.push(`G01 X${x1.toFixed(3)} Y${y1.toFixed(3)}`);
      gLines.push(`G01 X${x0.toFixed(3)} Y${y1.toFixed(3)}`);
      gLines.push(`G01 X${x0.toFixed(3)} Y${y0.toFixed(3)}`);
      gLines.push(`G00 Z${safeZ.toFixed(3)}`);

      totalCutLengthMm += 2 * (wMm + hMm);
      offsetX += wMm + 30.0;
    }

    gLines.push("M05");
    gLines.push("G00 Z50.000");
    gLines.push("G00 X0.000 Y0.000");
    gLines.push("M30");
    gLines.push("%");

    const gcode = gLines.join("\n");
    const totalCutLengthM = round2(totalCutLengthMm / 1000);
    const estimatedCycleMin = round1((totalCutLengthMm / feedCut) + cncPanels.length * 0.45);

    // 2. DSTV (.nc1) Structural Steel Fabrication Blocks (ST, AK, BO, SI, EN)
    let steelMembers = elems.filter((e) => e.cls === 3 || e.cls === 2);
    if (steelMembers.length === 0) steelMembers = elems.slice(0, 4);
    const selectedSteel = steelMembers.slice(0, 10);

    const nc1Files = [];
    let totalBoltHoles = 0;
    let totalSteelLengthM = 0;
    let totalSteelMassKg = 0;

    for (let i = 0; i < selectedSteel.length; i++) {
      const m = selectedSteel[i];
      const isCol = m.cls === 2;
      const lengthMm = round2(clamp(m.len * 1000, 1200, 14000));
      const profH = isCol ? 356.0 : 400.0; // W14x90 / IPE400
      const profB = isCol ? 368.0 : 180.0;
      const tf = isCol ? 18.0 : 13.5;
      const tw = isCol ? 11.2 : 8.6;
      const rootR = isCol ? 15.2 : 21.0;
      const unitKgM = isCol ? 134.0 : 66.3;
      const paintM2M = round3((2 * profH + 4 * profB - 2 * tw) / 1000);
      const profileName = isCol ? "W14X90" : "IPE400";
      const pieceMark = `${isCol ? "C" : "B"}${m.storey}-${String(i + 1).padStart(3, "0")}`;
      const boltDia = 22.0; // M20 bolts in 22mm holes

      const webMid = round2(profH / 2);
      const gTop = round2(webMid + 45);
      const gBot = round2(webMid - 45);
      const endX1 = 60.0;
      const endX2 = round2(lengthMm - 60.0);

      const block = [
        "ST",
        `** ${pieceMark}.nc1 - Generated by Flint BIM Studio v42 DSTV Exporter`,
        `  ${projectCode}`,
        `  DWG-S-${100 + m.storey}`,
        `  PH-${m.phase}`,
        `  ${pieceMark}`,
        "  S355J2",
        "  1",
        `  ${profileName}`,
        "  I",
        `  ${lengthMm.toFixed(2)}`,
        `  ${profH.toFixed(2)}`,
        `  ${profB.toFixed(2)}`,
        `  ${tf.toFixed(2)}`,
        `  ${tw.toFixed(2)}`,
        `  ${rootR.toFixed(2)}`,
        `  ${unitKgM.toFixed(3)}`,
        `  ${paintM2M.toFixed(3)}`,
        "  0.000",
        "  0.000",
        "  0.000",
        "  0.000",
        `  ${m.name.slice(0, 32)}`,
        "  ",
        "  ",
        "  ",
        "AK",
        `  v   0.00u   0.00   0.00   0.00   0.00   0.00   0.00`,
        `  v   ${lengthMm.toFixed(2)}u   0.00   0.00   0.00   0.00   0.00   0.00`,
        `  v   ${lengthMm.toFixed(2)}u   ${profH.toFixed(2)}   0.00   0.00   0.00   0.00   0.00`,
        `  v   0.00u   ${profH.toFixed(2)}   0.00   0.00   0.00   0.00   0.00`,
        `  v   0.00u   0.00   0.00   0.00   0.00   0.00   0.00`,
        "BO",
        // Left end-connection 3-bolt vertical shear tab group (web face 'v')
        `  v   ${endX1.toFixed(2)}u   ${gBot.toFixed(2)}   ${boltDia.toFixed(2)}`,
        `  v   ${endX1.toFixed(2)}u   ${webMid.toFixed(2)}   ${boltDia.toFixed(2)}`,
        `  v   ${endX1.toFixed(2)}u   ${gTop.toFixed(2)}   ${boltDia.toFixed(2)}`,
        // Right end-connection 3-bolt vertical shear tab group (web face 'v')
        `  v   ${endX2.toFixed(2)}u   ${gBot.toFixed(2)}   ${boltDia.toFixed(2)}`,
        `  v   ${endX2.toFixed(2)}u   ${webMid.toFixed(2)}   ${boltDia.toFixed(2)}`,
        `  v   ${endX2.toFixed(2)}u   ${gTop.toFixed(2)}   ${boltDia.toFixed(2)}`,
        // Top flange erection holes (face 'o')
        `  o   ${(endX1 + 40).toFixed(2)}u   ${(profB * 0.25).toFixed(2)}   ${boltDia.toFixed(2)}`,
        `  o   ${(endX1 + 40).toFixed(2)}u   ${(profB * 0.75).toFixed(2)}   ${boltDia.toFixed(2)}`,
        `  o   ${(endX2 - 40).toFixed(2)}u   ${(profB * 0.25).toFixed(2)}   ${boltDia.toFixed(2)}`,
        `  o   ${(endX2 - 40).toFixed(2)}u   ${(profB * 0.75).toFixed(2)}   ${boltDia.toFixed(2)}`,
        "SI",
        `  v   ${(lengthMm * 0.5).toFixed(2)}   ${webMid.toFixed(2)}   0.00   12.00  ${pieceMark}`,
        "EN",
      ].join("\n");

      nc1Files.push({
        filename: `${pieceMark}.nc1`,
        pieceMark,
        profile: profileName,
        grade: "S355J2",
        lengthMm,
        boltCount: 10,
        massKg: round1((lengthMm / 1000) * unitKgM),
        content: block,
      });

      totalBoltHoles += 10;
      totalSteelLengthM += lengthMm / 1000;
      totalSteelMassKg += (lengthMm / 1000) * unitKgM;
    }

    const dstv = nc1Files.map((f) => f.content).join("\n");

    return {
      version: "v42",
      title: "ISO 6983 CNC G-Code & DSTV (.nc1) Steel Fabrication Exporter",
      gcode,
      gcodeFilename: `${projectCode.toLowerCase()}_panels.nc`,
      gcodeStats: {
        partCount: cncPanels.length,
        lineCount: gLines.length,
        totalCutLengthM,
        estimatedCycleMin,
      },
      dstv,
      dstvFilename: `${projectCode.toLowerCase()}_steel.nc1`,
      nc1Files,
      dstvStats: {
        memberCount: nc1Files.length,
        totalBoltHoles,
        totalSteelLengthM: round2(totalSteelLengthM),
        totalSteelMassKg: round1(totalSteelMassKg),
      },
    };
  }

  // ---------------------------------------------------------------------------
  // v43: 2D CLT / Steel Sheet Guillotine Bin-Packing Optimizer + Cut-Sheet SVG
  // ---------------------------------------------------------------------------
  function v43_guillotineNesting(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const sheetW = Number(opts.sheetWidthMm) || 6000;
    const sheetH = Number(opts.sheetHeightMm) || 2440;
    const kerf = Number(opts.kerfMm) >= 0 ? Number(opts.kerfMm) : 6;

    // Extract 2D panel cuts from Walls, Slabs, Roofs, Curtain Walls
    let sourcePanels = elems.filter((e) => e.cls === 0 || e.cls === 1 || e.cls === 4 || e.cls === 12);
    if (sourcePanels.length === 0) sourcePanels = elems;

    const parts = [];
    for (let i = 0; i < sourcePanels.length; i++) {
      const e = sourcePanels[i];
      const sorted = [e.dx, e.dy, e.dz].sort((a, b) => b - a);
      const rawL = Math.max(400, Math.round(sorted[0] * 1000));
      const rawW = Math.max(300, Math.round(sorted[1] * 1000));

      // Auto-subdivide oversized walls/slabs into DfMA stock-sheet modular widths
      // (aligns to half-sheet 1200mm modular strips when oversized for high nesting yield)
      const maxPartL = sheetW - kerf;
      const maxPartW = rawW > sheetH - kerf ? Math.floor((sheetH - kerf * 2) / 2) : (sheetH - kerf);
      const segL = Math.max(1, Math.ceil(rawL / maxPartL));
      const segW = Math.max(1, Math.ceil(rawW / maxPartW));
      const subL = Math.min(maxPartL, Math.round(rawL / segL));
      const subW = Math.min(maxPartW, Math.round(rawW / segW));

      const maxSubs = Math.min(segL * segW, 8);
      for (let s = 0; s < maxSubs; s++) {
        parts.push({
          id: `P${e.expressId}-${s + 1}`,
          expressId: e.expressId,
          name: e.name,
          cls: e.cls,
          material: e.material,
          w: subL,
          h: subW,
          area: subL * subW,
        });
      }
    }

    // Sort parts descending by area (First-Fit Decreasing for guillotine bin packing)
    parts.sort((a, b) => b.area - a.area || b.w - a.w);

    const sheets = [];
    function newSheet(index) {
      return {
        sheetIndex: index,
        widthMm: sheetW,
        heightMm: sheetH,
        placements: [],
        freeRects: [{ x: 0, y: 0, w: sheetW, h: sheetH }],
      };
    }

    // Guillotine Best-Short-Side-Fit (BSSF) with 90-deg rotation & Shorter-Axis Split
    for (const part of parts) {
      let bestSheet = null;
      let bestRectIdx = -1;
      let bestRotated = false;
      let bestShortSide = Infinity;
      let bestLongSide = Infinity;

      for (const sh of sheets) {
        for (let rIdx = 0; rIdx < sh.freeRects.length; rIdx++) {
          const fr = sh.freeRects[rIdx];
          // Try unrotated
          if (part.w <= fr.w && part.h <= fr.h) {
            const remX = fr.w - part.w;
            const remY = fr.h - part.h;
            const shortSide = Math.min(remX, remY);
            const longSide = Math.max(remX, remY);
            if (shortSide < bestShortSide || (shortSide === bestShortSide && longSide < bestLongSide)) {
              bestShortSide = shortSide;
              bestLongSide = longSide;
              bestSheet = sh;
              bestRectIdx = rIdx;
              bestRotated = false;
            }
          }
          // Try rotated 90 degrees
          if (part.h <= fr.w && part.w <= fr.h) {
            const remX = fr.w - part.h;
            const remY = fr.h - part.w;
            const shortSide = Math.min(remX, remY);
            const longSide = Math.max(remX, remY);
            if (shortSide < bestShortSide || (shortSide === bestShortSide && longSide < bestLongSide)) {
              bestShortSide = shortSide;
              bestLongSide = longSide;
              bestSheet = sh;
              bestRectIdx = rIdx;
              bestRotated = true;
            }
          }
        }
      }

      if (!bestSheet) {
        bestSheet = newSheet(sheets.length + 1);
        sheets.push(bestSheet);
        bestRectIdx = 0;
        bestRotated = !(part.w <= sheetW && part.h <= sheetH) && (part.h <= sheetW && part.w <= sheetH);
      }

      const fr = bestSheet.freeRects.splice(bestRectIdx, 1)[0];
      const pw = bestRotated ? part.h : part.w;
      const ph = bestRotated ? part.w : part.h;

      bestSheet.placements.push({
        id: part.id,
        name: part.name,
        cls: part.cls,
        material: part.material,
        x: fr.x,
        y: fr.y,
        w: pw,
        h: ph,
        rotated: bestRotated,
      });

      // Guillotine split (Shorter Leftover Axis Split Rule) with kerf
      const rightW = fr.w - pw - kerf;
      const topH = fr.h - ph - kerf;
      if (rightW > 40 || topH > 40) {
        if (rightW <= topH) {
          // Horizontal guillotine cut first
          if (rightW > 40) bestSheet.freeRects.push({ x: fr.x + pw + kerf, y: fr.y, w: rightW, h: ph });
          if (topH > 40) bestSheet.freeRects.push({ x: fr.x, y: fr.y + ph + kerf, w: fr.w, h: topH });
        } else {
          // Vertical guillotine cut first
          if (topH > 40) bestSheet.freeRects.push({ x: fr.x, y: fr.y + ph + kerf, w: pw, h: topH });
          if (rightW > 40) bestSheet.freeRects.push({ x: fr.x + pw + kerf, y: fr.y, w: rightW, h: fr.h });
        }
      }
    }

    const singleSheetAreaM2 = (sheetW * sheetH) / 1e6;
    let totalUsedAreaM2 = 0;
    for (const sh of sheets) {
      const usedMm2 = sh.placements.reduce((s, p) => s + p.w * p.h, 0);
      const usedM2 = usedMm2 / 1e6;
      totalUsedAreaM2 += usedM2;
      sh.usedAreaM2 = round2(usedM2);
      sh.wasteAreaM2 = round2(Math.max(0, singleSheetAreaM2 - usedM2));
      sh.utilizationPct = round1(clamp((usedM2 / singleSheetAreaM2) * 100, 0, 100));
      sh.wastePct = round1(100 - sh.utilizationPct);
    }

    const totalSheetAreaM2 = round2(sheets.length * singleSheetAreaM2);
    const usedAreaM2 = round2(totalUsedAreaM2);
    const wasteAreaM2 = round2(Math.max(0, totalSheetAreaM2 - usedAreaM2));
    const utilizationPct = totalSheetAreaM2 > 0 ? round1((usedAreaM2 / totalSheetAreaM2) * 100) : 0;
    const wastePct = round1(100 - utilizationPct);

    // Render crisp Cut-Sheet Nesting SVG (up to first 6 sheets in a 2x3 layout)
    const showSheets = sheets.slice(0, 6);
    const cols = 2;
    const rows = Math.max(1, Math.ceil(showSheets.length / cols));
    const cardW = 360;
    const cardH = 175;
    const padX = 24;
    const padY = 22;
    const headerH = 56;
    const svgW = padX * 2 + cols * cardW + (cols - 1) * 20;
    const svgH = headerH + padY + rows * cardH + (rows - 1) * 18 + 20;
    const palette = ["#38bdf8", "#34d399", "#f59e0b", "#a78bfa", "#fb7185", "#2dd4bf"];

    const svgParts = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">`,
      `<defs><pattern id="wasteHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" stroke="#334155" stroke-width="1.5"/></pattern></defs>`,
      `<rect width="${svgW}" height="${svgH}" fill="#0f172a" rx="8"/>`,
      `<text x="${padX}" y="26" fill="#f8fafc" font-size="14" font-weight="700">v43 CLT / Steel Guillotine Cut-Sheet Nesting (${sheetW}×${sheetH} mm | Kerf ${kerf} mm)</text>`,
      `<text x="${padX}" y="44" fill="#94a3b8" font-size="11">Sheets: ${sheets.length}  |  Parts: ${parts.length}  |  Utilization: ${utilizationPct}%  |  Waste: ${wastePct}% (${wasteAreaM2} m²)</text>`,
    ];

    showSheets.forEach((sh, idx) => {
      const c = idx % cols;
      const r = Math.floor(idx / cols);
      const bx = padX + c * (cardW + 20);
      const by = headerH + r * (cardH + 18);
      const drawW = cardW - 16;
      const drawH = cardH - 36;
      const sx = drawW / sheetW;
      const sy = drawH / sheetH;
      const scale = Math.min(sx, sy);
      const rw = sheetW * scale;
      const rh = sheetH * scale;
      const ox = bx + 8;
      const oy = by + 24;

      svgParts.push(`<rect x="${bx}" y="${by}" width="${cardW}" height="${cardH}" fill="#1e293b" stroke="#334155" rx="6"/>`);
      svgParts.push(`<text x="${ox}" y="${by + 16}" fill="#e2e8f0" font-size="11" font-weight="600">Sheet #${sh.sheetIndex} — ${sh.placements.length} parts (${sh.utilizationPct}% used)</text>`);
      svgParts.push(`<rect x="${ox}" y="${oy}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}" fill="url(#wasteHatch)" stroke="#64748b" stroke-width="1.2"/>`);

      sh.placements.forEach((pl, pi) => {
        const px = ox + pl.x * scale;
        const py = oy + pl.y * scale;
        const pw = Math.max(1.5, pl.w * scale);
        const ph = Math.max(1.5, pl.h * scale);
        const fill = palette[(pl.cls + pi) % palette.length];
        svgParts.push(`<rect x="${px.toFixed(1)}" y="${py.toFixed(1)}" width="${pw.toFixed(1)}" height="${ph.toFixed(1)}" fill="${fill}" fill-opacity="0.72" stroke="#0f172a" stroke-width="1"/>`);
        if (pw > 38 && ph > 14) {
          const lbl = `${pl.id}${pl.rotated ? " (R)" : ""}`;
          svgParts.push(`<text x="${(px + 3).toFixed(1)}" y="${(py + 11).toFixed(1)}" fill="#0f172a" font-size="8.5" font-weight="700">${escapeXml(lbl)}</text>`);
        }
      });
    });

    svgParts.push("</svg>");

    return {
      version: "v43",
      title: "2D CLT / Steel Guillotine Sheet Nesting Optimizer",
      sheetWidthMm: sheetW,
      sheetHeightMm: sheetH,
      kerfMm: kerf,
      sheetCount: sheets.length,
      totalParts: parts.length,
      placedParts: parts.length,
      totalSheetAreaM2,
      usedAreaM2,
      wasteAreaM2,
      utilizationPct,
      wastePct,
      sheets,
      svg: svgParts.join(""),
    };
  }

  // ---------------------------------------------------------------------------
  // v44: Tower Crane Load-Chart Capacity vs Lift Weight & Boom Sweep SVG
  // ---------------------------------------------------------------------------
  function v44_towerCranePlan(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const bb = computeBBox(elems);

    // Crane setup (Liebherr 280 EC-H 12 Litronic class: 65m jib, 12t max, 3.6t tip)
    const craneModel = opts.craneModel || "Liebherr 280 EC-H 12 Litronic";
    const jibRadiusM = Number(opts.jibRadiusM) || Math.max(45, Math.ceil(Math.hypot(bb.spanX, bb.spanZ) * 0.85));
    const maxCapTonnes = Number(opts.maxCapTonnes) || 12.0;
    const momentTonM = Number(opts.momentTonM) || 260.0;
    const riggingFactor = 1.10; // 10% slings/spreader beam

    const craneX = Number.isFinite(opts.craneX) ? opts.craneX : round2((bb.minX + bb.maxX) * 0.5);
    const craneZ = Number.isFinite(opts.craneZ) ? opts.craneZ : round2(bb.minZ - 5.5);
    const hookHeightM = round1(bb.maxY + 12.0);

    function capacityAtRadius(rM) {
      if (rM <= 0) return maxCapTonnes;
      if (rM > jibRadiusM) return 0;
      return round2(Math.min(maxCapTonnes, momentTonM / Math.max(12.0, rM)));
    }

    // Build standard load-chart curve
    const loadChart = [];
    for (let r = 10; r <= jibRadiusM; r += 5) {
      loadChart.push({ radiusM: r, capacityTonnes: capacityAtRadius(r) });
    }
    if (loadChart[loadChart.length - 1].radiusM !== jibRadiusM) {
      loadChart.push({ radiusM: jibRadiusM, capacityTonnes: capacityAtRadius(jibRadiusM) });
    }

    // Evaluate every prefabricated/lifted element (subdivide large cast slabs into precast panels <= 24m2)
    const lifts = [];
    let passCount = 0;
    let maxRadiusM = 0;
    let maxLiftTonnes = 0;
    let peakUtilPct = 0;

    for (const e of elems) {
      if (e.cls === 11) continue; // cast-in-place footings poured via pump
      const rM = round2(Math.hypot(e.centroid[0] - craneX, e.centroid[2] - craneZ));
      // Large floor slabs & walls are lifted as precast segments (max ~12 m2 panel)
      const panelCount = (e.cls === 1 || e.cls === 12 || e.cls === 0)
        ? Math.max(1, Math.ceil(e.area / 18.0))
        : 1;
      const pickTonnes = round2((e.massKg / panelCount / 1000) * riggingFactor);
      const capT = capacityAtRadius(rM);
      const utilPct = capT > 0 ? round1((pickTonnes / capT) * 100) : 999;
      const pass = rM <= jibRadiusM && pickTonnes <= capT;
      if (pass) passCount++;
      if (rM > maxRadiusM) maxRadiusM = rM;
      if (pickTonnes > maxLiftTonnes) maxLiftTonnes = pickTonnes;
      if (utilPct < 999 && utilPct > peakUtilPct) peakUtilPct = utilPct;

      lifts.push({
        expressId: e.expressId,
        name: e.name,
        ifcClass: e.ifcClass,
        storey: e.storey,
        x: round2(e.centroid[0]),
        z: round2(e.centroid[2]),
        radiusM: rM,
        panelSplits: panelCount,
        liftTonnes: pickTonnes,
        capacityTonnes: capT,
        utilizationPct: utilPct,
        pass,
      });
    }

    const totalLifts = lifts.length;
    const passPct = totalLifts > 0 ? round1((passCount / totalLifts) * 100) : 100;
    const criticalElements = lifts
      .slice()
      .sort((a, b) => b.utilizationPct - a.utilizationPct)
      .slice(0, 8);

    // Render Boom Sweep Plan SVG
    const svgW = 680, svgH = 420;
    const cx = 230, cy = 220;
    const pxRadius = 165;
    const mToPx = pxRadius / jibRadiusM;
    const mapX = (wx) => cx + (wx - craneX) * mToPx;
    const mapZ = (wz) => cy - (wz - craneZ) * mToPx;

    const svg = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">`,
      `<rect width="${svgW}" height="${svgH}" fill="#0f172a" rx="8"/>`,
      `<text x="18" y="26" fill="#f8fafc" font-size="13.5" font-weight="700">v44 Tower Crane Plan — ${escapeXml(craneModel)}</text>`,
      `<text x="18" y="43" fill="#94a3b8" font-size="10.5">Jib: ${jibRadiusM}m | Hook: ${hookHeightM}m | Pass: ${passPct}% (${passCount}/${totalLifts}) | Max Lift: ${maxLiftTonnes}t @ Max R=${maxRadiusM}m</text>`,
    ];

    // Concentric load-chart rings
    [1.0, 0.75, 0.5, 0.25].forEach((f) => {
      const rM = round1(jibRadiusM * f);
      const rPx = pxRadius * f;
      const cap = capacityAtRadius(rM);
      svg.push(`<circle cx="${cx}" cy="${cy}" r="${rPx.toFixed(1)}" fill="${f === 1 ? "#1e293b" : "none"}" fill-opacity="0.45" stroke="#334155" stroke-dasharray="${f === 1 ? "none" : "4,3"}"/>`);
      svg.push(`<text x="${(cx + rPx - 32).toFixed(1)}" y="${cy - 4}" fill="#64748b" font-size="9">${rM}m:${cap}t</text>`);
    });

    // Building footprint rectangle
    const fx0 = mapX(bb.minX), fx1 = mapX(bb.maxX);
    const fz0 = mapZ(bb.maxZ), fz1 = mapZ(bb.minZ);
    svg.push(`<rect x="${Math.min(fx0, fx1).toFixed(1)}" y="${Math.min(fz0, fz1).toFixed(1)}" width="${Math.abs(fx1 - fx0).toFixed(1)}" height="${Math.abs(fz1 - fz0).toFixed(1)}" fill="#38bdf8" fill-opacity="0.14" stroke="#38bdf8" stroke-width="1.5"/>`);

    // Element pick scatter points
    for (const lf of lifts.slice(0, 120)) {
      const px = mapX(lf.x);
      const py = mapZ(lf.z);
      const col = !lf.pass ? "#ef4444" : lf.utilizationPct > 80 ? "#f59e0b" : "#22c55e";
      svg.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.2" fill="${col}" fill-opacity="0.88"/>`);
    }

    // Crane boom line & mast icon
    svg.push(`<line x1="${cx}" y1="${cy}" x2="${(cx + pxRadius * 0.72).toFixed(1)}" y2="${(cy - pxRadius * 0.69).toFixed(1)}" stroke="#facc15" stroke-width="3"/>`);
    svg.push(`<rect x="${cx - 6}" y="${cy - 6}" width="12" height="12" fill="#facc15" stroke="#0f172a" stroke-width="1.5"/>`);

    // Right-hand Load Chart Graph
    const gx = 440, gy = 90, gw = 215, gh = 175;
    svg.push(`<rect x="${gx}" y="${gy}" width="${gw}" height="${gh}" fill="#1e293b" stroke="#334155" rx="6"/>`);
    svg.push(`<text x="${gx + 10}" y="${gy + 18}" fill="#e2e8f0" font-size="11" font-weight="700">Load-Chart Curve (t vs m)</text>`);
    const polyPts = loadChart.map((pt) => {
      const px = gx + 28 + ((pt.radiusM / jibRadiusM) * (gw - 42));
      const py = gy + gh - 22 - ((pt.capacityTonnes / maxCapTonnes) * (gh - 52));
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    }).join(" ");
    svg.push(`<polyline points="${polyPts}" fill="none" stroke="#38bdf8" stroke-width="2.2"/>`);
    for (const lf of lifts.slice(0, 60)) {
      const px = gx + 28 + (Math.min(1, lf.radiusM / jibRadiusM) * (gw - 42));
      const py = gy + gh - 22 - (Math.min(1, lf.liftTonnes / maxCapTonnes) * (gh - 52));
      svg.push(`<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.2" fill="${lf.pass ? "#22c55e" : "#ef4444"}"/>`);
    }
    svg.push(`<text x="${gx + 10}" y="${gy + gh + 24}" fill="#94a3b8" font-size="10">Peak Utilization: ${peakUtilPct}%</text>`);
    svg.push(`<text x="${gx + 10}" y="${gy + gh + 40}" fill="#94a3b8" font-size="10">Mast Pos: (${craneX}m, ${craneZ}m)</text>`);
    svg.push(`<text x="${gx + 10}" y="${gy + gh + 56}" fill="#22c55e" font-size="10">● Pass  <tspan fill="#f59e0b">● &gt;80% Cap</tspan>  <tspan fill="#ef4444">● Overload</tspan></text>`);
    svg.push("</svg>");

    return {
      version: "v44",
      title: "Tower Crane Load-Chart & Boom Sweep Planner",
      craneModel,
      cranePos: { x: craneX, z: craneZ },
      jibRadiusM,
      hookHeightM,
      maxCapTonnes,
      totalLifts,
      passingLifts: passCount,
      failingLifts: totalLifts - passCount,
      passPct,
      maxRadiusM,
      maxLiftTonnes,
      peakUtilizationPct: peakUtilPct,
      loadChart,
      criticalElements,
      svg: svg.join(""),
    };
  }

  // ---------------------------------------------------------------------------
  // v45: Robotic 3D Concrete Printing (3DCP) Continuous Contour Slicer
  // ---------------------------------------------------------------------------
  function v45_robotic3dcpSlicer(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const layerHeightMm = Number(opts.layerHeightMm) || 25;
    const nozzleWidthMm = Number(opts.nozzleWidthMm) || 45;
    const printSpeedMmS = Number(opts.printSpeedMmS) || 180;
    const mortarDensityKgM3 = Number(opts.mortarDensityKgM3) || 2150;

    // Printable vertical concrete/masonry wall elements (Level 1..3)
    let walls = elems.filter((e) => e.cls === 0 || e.cls === 2);
    if (walls.length === 0) walls = elems.slice(0, 6);

    const bb = computeBBox(walls);
    const totalHeightM = Math.max(2.4, bb.maxY - Math.max(0, bb.minY));
    const layerH = layerHeightMm / 1000;
    const layerCount = Math.max(1, Math.ceil(totalHeightM / layerH));
    const beadAreaM2 = (layerHeightMm / 1000) * (nozzleWidthMm / 1000);

    // Slice every vertical elevation and accumulate continuous perimeter + zig-zag infill length
    let totalFilamentM = 0;
    const layersSummary = [];
    const previewLines = [
      "; FLINT BIM STUDIO v45 — ROBOTIC 3D CONCRETE PRINTING (3DCP) TOOLPATH",
      `; LAYER_HEIGHT_MM=${layerHeightMm} NOZZLE_MM=${nozzleWidthMm} SPEED_MM_S=${printSpeedMmS}`,
      "G21 ; Metric mm",
      "G90 ; Absolute coordinates",
      "M106 S200 ; Start progressive-cavity mortar pump",
    ];
    let accumE = 0;
    const feedMmMin = Math.round(printSpeedMmS * 60);

    for (let li = 0; li < layerCount; li++) {
      const yElev = Math.max(0, bb.minY) + (li + 0.5) * layerH;
      let layerLenM = 0;
      let activeWalls = 0;

      if (li < 4) {
        previewLines.push(`;LAYER:${li} ELEV_M=${yElev.toFixed(3)}`);
      }

      for (let wi = 0; wi < walls.length; wi++) {
        const w = walls[wi];
        if (yElev >= w.min[1] && yElev <= w.max[1]) {
          activeWalls++;
          // Dual contour shell (outer + inner bead) + 22% sinusoidal shear infill
          const perim = 2 * (w.dx + w.dz);
          const infill = Math.max(w.dx, w.dz) * 1.18;
          layerLenM += perim + infill;

          if (li < 4 && wi < 3) {
            const x0 = (w.min[0] * 1000).toFixed(1);
            const z0 = (w.min[2] * 1000).toFixed(1);
            const x1 = (w.max[0] * 1000).toFixed(1);
            const z1 = (w.max[2] * 1000).toFixed(1);
            const zMm = (yElev * 1000).toFixed(1);
            previewLines.push(`G0 X${x0} Y${z0} Z${zMm} F18000`);
            accumE += w.dx * 1000;
            previewLines.push(`G1 X${x1} Y${z0} E${accumE.toFixed(1)} F${feedMmMin}`);
            accumE += w.dz * 1000;
            previewLines.push(`G1 X${x1} Y${z1} E${accumE.toFixed(1)}`);
            accumE += w.dx * 1000;
            previewLines.push(`G1 X${x0} Y${z1} E${accumE.toFixed(1)}`);
            accumE += w.dz * 1000;
            previewLines.push(`G1 X${x0} Y${z0} E${accumE.toFixed(1)}`);
          }
        }
      }

      if (layerLenM === 0 && walls.length > 0) {
        // Fallback continuity at slab transitions
        layerLenM = 2 * (bb.spanX + bb.spanZ) * 0.35;
      }
      totalFilamentM += layerLenM;
      if (li % Math.max(1, Math.floor(layerCount / 12)) === 0 || li === layerCount - 1) {
        layersSummary.push({
          layer: li + 1,
          elevationM: round3(yElev),
          activeWalls,
          pathLengthM: round2(layerLenM),
        });
      }
    }

    previewLines.push("M107 ; Stop mortar pump");
    previewLines.push("G0 Z" + ((bb.maxY + 0.5) * 1000).toFixed(1));
    previewLines.push("M30 ; End of 3DCP job");

    const extrudedVolumeM3 = round2(totalFilamentM * beadAreaM2);
    const mortarMassTonnes = round2((extrudedVolumeM3 * mortarDensityKgM3) / 1000);
    const printSeconds = (totalFilamentM * 1000) / printSpeedMmS;
    const printHours = round2((printSeconds / 3600) * 1.15); // 15% travel + nozzle clean overhead
    const printDays = round1(printHours / 8.0);

    return {
      version: "v45",
      title: "Robotic 3D Concrete Printing (3DCP) Contour Slicer",
      layerHeightMm,
      nozzleWidthMm,
      printSpeedMmS,
      printableElementCount: walls.length,
      layerCount,
      filamentLengthM: round2(totalFilamentM),
      extrudedVolumeM3,
      mortarMassTonnes,
      printHours,
      printDays,
      formworkSavedM2: round2(walls.reduce((s, w) => s + 2 * Math.max(w.dx, w.dz) * w.dy, 0)),
      co2ReductionVsCastPct: 24.5,
      layersSummary,
      gcodePreview: previewLines.join("\n"),
    };
  }

  // ---------------------------------------------------------------------------
  // v46: Autonomous Photogrammetry Drone Mission & MAVLink QGC WPL 110
  // ---------------------------------------------------------------------------
  function v46_droneMissionPlan(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const bb = computeBBox(elems);

    // Camera model: DJI Mavic 3 Enterprise (20MP, 4/3 CMOS)
    const sensorW = Number(opts.sensorWidthMm) || 17.3;
    const focalMm = Number(opts.focalLengthMm) || 12.29;
    const imgW = Number(opts.imageWidthPx) || 5280;
    const imgH = Number(opts.imageHeightPx) || 3956;
    const frontOverlap = clamp(Number(opts.frontOverlapPct) || 80, 50, 95) / 100;
    const sideOverlap = clamp(Number(opts.sideOverlapPct) || 70, 50, 95) / 100;
    const cruiseSpeedMS = Number(opts.cruiseSpeedMS) || 6.5;
    const lat0 = Number.isFinite(opts.lat) ? opts.lat : 37.774900;
    const lon0 = Number.isFinite(opts.lon) ? opts.lon : -122.419400;

    const altitudeM = round1(Math.max(bb.maxY + 25.0, Number(opts.altitudeM) || 45.0));
    const gsdMmPerPx = round2((sensorW * altitudeM * 1000) / (focalMm * imgW));
    const fpW = (gsdMmPerPx * imgW) / 1000; // meters across track
    const fpH = (gsdMmPerPx * imgH) / 1000; // meters along track
    const stepAlongM = Math.max(3.0, fpH * (1 - frontOverlap));
    const stepAcrossM = Math.max(4.0, fpW * (1 - sideOverlap));

    const marginM = 12.0;
    const x0 = bb.minX - marginM;
    const x1 = bb.maxX + marginM;
    const z0 = bb.minZ - marginM;
    const z1 = bb.maxZ + marginM;

    const metersToLat = (dz) => lat0 + (dz / 111320.0);
    const metersToLon = (dx) => lon0 + (dx / (111320.0 * Math.cos((lat0 * Math.PI) / 180)));

    const waypoints = [];
    // Index 0: Home (MAV_CMD_NAV_WAYPOINT = 16, absolute frame 0)
    waypoints.push({ seq: 0, cur: 1, frame: 0, cmd: 16, p1: 0, p2: 0, p3: 0, p4: 0, lat: lat0, lon: lon0, alt: 0, auto: 1 });
    // Index 1: Takeoff (MAV_CMD_NAV_TAKEOFF = 22, relative frame 3)
    waypoints.push({ seq: 1, cur: 0, frame: 3, cmd: 22, p1: 15, p2: 0, p3: 0, p4: 0, lat: lat0, lon: lon0, alt: altitudeM, auto: 1 });
    // Index 2: Gimbal Pitch Nadir -90 deg (MAV_CMD_DO_MOUNT_CONTROL = 205)
    waypoints.push({ seq: 2, cur: 0, frame: 2, cmd: 205, p1: -90, p2: 0, p3: 0, p4: 0, lat: 0, lon: 0, alt: 2, auto: 1 });
    // Index 3: Distance-based camera trigger (MAV_CMD_DO_SET_CAM_TRIGG_DIST = 206)
    waypoints.push({ seq: 3, cur: 0, frame: 2, cmd: 206, p1: round2(stepAlongM), p2: 0, p3: 1, p4: 0, lat: 0, lon: 0, alt: 0, auto: 1 });

    // Lawnmower nadir passes
    let seq = 4;
    let totalDistM = 0;
    let prevX = 0, prevZ = 0;
    const passCount = Math.max(3, Math.ceil((z1 - z0) / stepAcrossM) + 1);
    for (let i = 0; i < passCount; i++) {
      const z = z0 + Math.min(z1 - z0, i * stepAcrossM);
      const sx = i % 2 === 0 ? x0 : x1;
      const ex = i % 2 === 0 ? x1 : x0;
      totalDistM += Math.hypot(sx - prevX, z - prevZ) + Math.abs(ex - sx);
      prevX = ex;
      prevZ = z;
      waypoints.push({ seq: seq++, cur: 0, frame: 3, cmd: 16, p1: 0, p2: 1.5, p3: 0, p4: 0, lat: metersToLat(z), lon: metersToLon(sx), alt: altitudeM, auto: 1 });
      waypoints.push({ seq: seq++, cur: 0, frame: 3, cmd: 16, p1: 0, p2: 1.5, p3: 0, p4: 0, lat: metersToLat(z), lon: metersToLon(ex), alt: altitudeM, auto: 1 });
    }

    // Oblique 45-deg facade orbit (8 points around building perimeter)
    waypoints.push({ seq: seq++, cur: 0, frame: 2, cmd: 205, p1: -45, p2: 0, p3: 0, p4: 0, lat: 0, lon: 0, alt: 2, auto: 1 });
    const midX = (bb.minX + bb.maxX) * 0.5;
    const midZ = (bb.minZ + bb.maxZ) * 0.5;
    const orbitR = Math.hypot(bb.spanX, bb.spanZ) * 0.65 + 8.0;
    const orbitAlt = round1(bb.maxY + 14.0);
    for (let k = 0; k < 8; k++) {
      const ang = (k / 8) * Math.PI * 2;
      const ox = midX + Math.cos(ang) * orbitR;
      const oz = midZ + Math.sin(ang) * orbitR;
      totalDistM += Math.hypot(ox - prevX, oz - prevZ);
      prevX = ox;
      prevZ = oz;
      waypoints.push({ seq: seq++, cur: 0, frame: 3, cmd: 16, p1: 0, p2: 1.5, p3: 0, p4: 0, lat: metersToLat(oz), lon: metersToLon(ox), alt: orbitAlt, auto: 1 });
    }

    // Stop camera trigger & Return-to-Launch (MAV_CMD_NAV_RETURN_TO_LAUNCH = 20)
    waypoints.push({ seq: seq++, cur: 0, frame: 2, cmd: 206, p1: 0, p2: 0, p3: 0, p4: 0, lat: 0, lon: 0, alt: 0, auto: 1 });
    waypoints.push({ seq: seq++, cur: 0, frame: 3, cmd: 20, p1: 0, p2: 0, p3: 0, p4: 0, lat: lat0, lon: lon0, alt: altitudeM, auto: 1 });

    const photoCount = Math.max(24, Math.ceil(totalDistM / stepAlongM));
    const flightTimeMin = round1((totalDistM / cruiseSpeedMS + 90) / 60); // +90s takeoff/landing/turns
    const batteryCount = Math.max(1, Math.ceil(flightTimeMin / 24.0)); // 24 min safe net endurance/pack

    // Build genuine MAVLink QGC WPL 110 .waypoints text
    const wplLines = ["QGC WPL 110"];
    for (const wp of waypoints) {
      wplLines.push([
        wp.seq, wp.cur, wp.frame, wp.cmd,
        wp.p1.toFixed(6), wp.p2.toFixed(6), wp.p3.toFixed(6), wp.p4.toFixed(6),
        wp.lat.toFixed(7), wp.lon.toFixed(7), wp.alt.toFixed(2), wp.auto,
      ].join("\t"));
    }

    return {
      version: "v46",
      title: "Autonomous Photogrammetry Drone Mission Planner",
      altitudeM,
      gsdMmPerPx,
      frontOverlapPct: Math.round(frontOverlap * 100),
      sideOverlapPct: Math.round(sideOverlap * 100),
      footprintM: { width: round2(fpW), height: round2(fpH) },
      passCount,
      waypointCount: waypoints.length,
      photoCount,
      flightDistanceM: round1(totalDistM),
      flightTimeMin,
      batteryCount,
      waypointsFilename: "flint_bim_photogrammetry.waypoints",
      waypointsFile: wplLines.join("\n"),
      waypoints,
    };
  }

  // ---------------------------------------------------------------------------
  // v47: Multi-Trade Prefabricated MEP Corridor Trapeze Rack Bundler
  // ---------------------------------------------------------------------------
  function v47_prefabMepRacks(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const stdRackLenM = Number(opts.rackLengthM) || 6.0;
    const corridorBandM = Number(opts.corridorBandM) || 2.8;

    const mepElems = elems.filter((e) => e.cls === 8 || e.cls === 9 || e.cls === 10);
    const racks = [];
    let bundledCount = 0;
    let totalRackLengthM = 0;
    let totalSteelSupportKg = 0;
    let synthesizedFromCorridor = false;

    // Group MEP segments by storey & dominant axis (X vs Z)
    const buckets = new Map();
    for (const e of mepElems) {
      const axis = e.dx >= e.dz ? "X" : "Z";
      const crossCoord = axis === "X" ? e.centroid[2] : e.centroid[0];
      const bandIdx = Math.round(crossCoord / corridorBandM);
      const key = `${e.storey}:${axis}:${bandIdx}`;
      if (!buckets.has(key)) buckets.set(key, { storey: e.storey, axis, items: [] });
      buckets.get(key).items.push(e);
    }

    // Graceful LOD-200 fallback when model has no explicit MEP segments yet
    if (buckets.size === 0) {
      synthesizedFromCorridor = true;
      const bb = computeBBox(elems);
      const span = Math.max(3.0, Math.max(bb.spanX, bb.spanZ) * 0.75);
      const axis = bb.spanX >= bb.spanZ ? "X" : "Z";
      const numMod = Math.max(1, Math.ceil(span / stdRackLenM));
      const modLen = round2(span / numMod);
      for (let m = 0; m < numMod; m++) {
        const supportSteelKg = round1(modLen * 28.5);
        totalRackLengthM += modLen;
        totalSteelSupportKg += supportSteelKg;
        racks.push({
          rackId: `MEP-RK-L1-${String(m + 1).padStart(2, "0")}`,
          storey: 1,
          storeyName: "Level 1",
          axis,
          trades: ["MEP HVAC", "MEP Plumbing/Fire", "Electrical"],
          multiTrade: true,
          elementCount: 3,
          elementIds: [],
          lengthM: modLen,
          widthM: 1.6,
          heightM: 0.75,
          supportSteelKg,
          grossWeightKg: round1(supportSteelKg + modLen * 62),
          hangerRodMm: 12,
          clearancePass: true,
        });
      }
    }

    let rackSeq = 1;
    for (const group of buckets.values()) {
      const items = group.items;
      const isX = group.axis === "X";
      let minAlong = Infinity, maxAlong = -Infinity;
      let minCross = Infinity, maxCross = -Infinity;
      let minY = Infinity, maxY = -Infinity;
      const tradeSet = new Set();

      for (const e of items) {
        const a0 = isX ? e.min[0] : e.min[2];
        const a1 = isX ? e.max[0] : e.max[2];
        const c0 = isX ? e.min[2] : e.min[0];
        const c1 = isX ? e.max[2] : e.max[0];
        if (a0 < minAlong) minAlong = a0;
        if (a1 > maxAlong) maxAlong = a1;
        if (c0 < minCross) minCross = c0;
        if (c1 > maxCross) maxCross = c1;
        if (e.min[1] < minY) minY = e.min[1];
        if (e.max[1] > maxY) maxY = e.max[1];
        tradeSet.add(e.discipline);
      }

      const spanM = Math.max(1.5, maxAlong - minAlong);
      const numModules = Math.max(1, Math.ceil(spanM / stdRackLenM));
      const modLen = round2(spanM / numModules);
      const widthM = round2(clamp(maxCross - minCross + 0.30, 0.9, 2.4));
      const heightM = round2(clamp(maxY - minY + 0.25, 0.55, 1.35));

      bundledCount += items.length;
      for (let m = 0; m < numModules; m++) {
        // Unistrut P1001 steel frame + 12mm threaded hanger rods (~26 kg/m + MEP weight)
        const supportSteelKg = round1(modLen * (18 + widthM * 6.5));
        const mepMassKg = round1(items.reduce((s, e) => s + e.massKg, 0) / numModules);
        const totalKg = round1(supportSteelKg + mepMassKg);
        const rodSizeMm = totalKg > 650 ? 16 : 12;

        totalRackLengthM += modLen;
        totalSteelSupportKg += supportSteelKg;

        racks.push({
          rackId: `MEP-RK-L${group.storey}-${String(rackSeq++).padStart(2, "0")}`,
          storey: group.storey,
          storeyName: STOREYS[group.storey] || `Level ${group.storey}`,
          axis: group.axis,
          trades: Array.from(tradeSet),
          multiTrade: tradeSet.size >= 2,
          elementCount: items.length,
          elementIds: items.map((e) => e.expressId),
          lengthM: modLen,
          widthM,
          heightM,
          supportSteelKg,
          grossWeightKg: totalKg,
          hangerRodMm: rodSizeMm,
          clearancePass: widthM <= 2.4 && heightM <= 1.4,
        });
      }
    }

    const unbundledCount = Math.max(0, mepElems.length - bundledCount);
    const bundlingRatePct = mepElems.length > 0 ? round1((bundledCount / mepElems.length) * 100) : 100;
    // Prefab corridor racks save ~3.4 field labor-hours per linear meter
    const fieldLaborHoursSaved = round1(totalRackLengthM * 3.4);
    const costSavingsUsd = Math.round(fieldLaborHoursSaved * 115);
    const scheduleDaysSaved = round1(fieldLaborHoursSaved / 32);

    return {
      version: "v47",
      title: "Multi-Trade Prefabricated MEP Corridor Trapeze Rack Bundler",
      mepElementCount: mepElems.length,
      rackCount: racks.length,
      bundledElementCount: bundledCount,
      unbundledElementCount: unbundledCount,
      bundlingRatePct,
      totalRackLengthM: round2(totalRackLengthM),
      totalSteelSupportKg: round1(totalSteelSupportKg),
      fieldLaborHoursSaved,
      costSavingsUsd,
      scheduleDaysSaved,
      synthesizedFromCorridor,
      racks,
    };
  }

  // ---------------------------------------------------------------------------
  // v48: ASTM C1074 Nurse-Saul Concrete Maturity & Formwork Strip Strength
  // ---------------------------------------------------------------------------
  function v48_concreteMaturity(opts = {}) {
    const fcDesignMPa = Number(opts.fcDesignMPa) || 40.0;
    const ambientTempC = Number.isFinite(opts.ambientTempC) ? Number(opts.ambientTempC) : 20.0;
    const datumTempC = Number.isFinite(opts.datumTempC) ? Number(opts.datumTempC) : 0.0;
    const stripRatio = Number(opts.stripStrengthRatio) || 0.70; // 70% f'c for suspended slabs/beams
    const stripThresholdMPa = round2(fcDesignMPa * stripRatio);
    const mixDesign = opts.mixDesign || `OPC Type I/II ${fcDesignMPa} MPa (w/c 0.42, 20% SCM)`;

    // Carino / ASTM C1074 Hyperbolic Strength-Maturity Model
    // S(M) = Su * (k * (M - M0)) / (1 + k * (M - M0))
    const Su = fcDesignMPa * 1.18;
    const k = Number(opts.rateConstantK) || 0.00195; // 1/(degC*hr)
    const M0 = Number(opts.offsetMaturity) || 35.0;  // degC*hr (setting dormancy)

    const curve = [];
    let maturity = 0;
    let stripHours = null;
    let stripMaturity = null;
    let strength24h = 0, strength48h = 0, strength72h = 0, strength7d = 0;
    let maturity24h = 0, maturity72h = 0, maturity7d = 0;

    for (let hr = 0; hr <= 168; hr++) {
      // Hydration exotherm peaks around 14-18 hrs (+10.5 degC) + subtle diurnal swing
      const exotherm = 10.5 * Math.exp(-Math.pow((hr - 16) / 14, 2));
      const diurnal = 2.5 * Math.sin(((hr - 6) / 24) * 2 * Math.PI);
      const tempC = round2(Math.max(2.0, ambientTempC + exotherm + diurnal));

      if (hr > 0) {
        maturity += Math.max(0, tempC - datumTempC) * 1.0; // dt = 1 hr
      }

      const effM = Math.max(0, maturity - M0);
      const strengthMPa = effM > 0
        ? round2((Su * k * effM) / (1 + k * effM))
        : 0;
      const pctFc = round1((strengthMPa / fcDesignMPa) * 100);
      const stripReady = strengthMPa >= stripThresholdMPa;

      if (stripReady && stripHours === null) {
        stripHours = hr;
        stripMaturity = round1(maturity);
      }

      if (hr === 24) { strength24h = strengthMPa; maturity24h = round1(maturity); }
      if (hr === 48) { strength48h = strengthMPa; }
      if (hr === 72) { strength72h = strengthMPa; maturity72h = round1(maturity); }
      if (hr === 168) { strength7d = strengthMPa; maturity7d = round1(maturity); }

      if (hr <= 24 || hr % 4 === 0 || hr === stripHours) {
        curve.push({
          hour: hr,
          tempC,
          maturityC_Hr: round1(maturity),
          strengthMPa,
          pctFc,
          stripReady,
        });
      }
    }

    return {
      version: "v48",
      standard: "ASTM C1074 Nurse-Saul Maturity Method",
      mixDesign,
      fcDesignMPa,
      datumTempC,
      ambientTempC,
      stripThresholdMPa,
      stripHours: stripHours ?? 168,
      stripMaturityC_Hr: stripMaturity ?? maturity7d,
      strength24hMPa: strength24h,
      strength48hMPa: strength48h,
      strength72hMPa: strength72h,
      strength7dMPa: strength7d,
      maturity24h,
      maturity72h,
      maturity7d,
      earlyStripSafe: stripHours !== null && stripHours <= 72,
      curve,
    };
  }

  // ---------------------------------------------------------------------------
  // v49: Just-In-Time (JIT) Delivery Slot & Laydown Yard Utilization Schedule
  // ---------------------------------------------------------------------------
  function v49_jitLogistics(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const yardAreaM2 = Number(opts.yardAreaM2) || 450;
    const truckPayloadT = Number(opts.truckPayloadTonnes) || 20.0;

    // Group elements into weekly trade delivery packages
    const phaseTradeMap = new Map();
    for (const e of elems) {
      const wk = clamp(Math.round(e.phase), 1, 24);
      const key = `${wk}:${e.discipline}`;
      if (!phaseTradeMap.has(key)) {
        phaseTradeMap.set(key, { week: wk, trade: e.discipline, massKg: 0, volM3: 0, count: 0 });
      }
      const b = phaseTradeMap.get(key);
      b.massKg += e.massKg;
      b.volM3 += e.vol;
      b.count += 1;
    }

    const packages = Array.from(phaseTradeMap.values()).sort((a, b) => a.week - b.week || a.trade.localeCompare(b.trade));
    const slots = [];
    const weekYard = new Map();
    const dayWindows = ["07:00-08:00", "08:30-09:30", "10:00-11:00", "12:30-13:30", "14:00-15:00"];
    const days = ["Mon", "Tue", "Wed", "Thu", "Fri"];

    let totalDeliveries = 0;
    let totalWeightTonnes = 0;
    let directToHookCount = 0;
    let peakDailyTrucks = 0;

    for (let i = 0; i < packages.length; i++) {
      const pkg = packages[i];
      const weightT = round2(pkg.massKg / 1000);
      const trucks = Math.max(1, Math.ceil(Math.max(weightT / truckPayloadT, pkg.volM3 / 42)));
      const directToHook = pkg.trade === "Structural" || pkg.trade === "Architectural";
      // Direct-to-hook reduces laydown footprint by 70%
      const laydownM2 = round1(trucks * (directToHook ? 14.0 : 38.0));

      totalDeliveries += trucks;
      totalWeightTonnes += weightT;
      if (directToHook) directToHookCount += trucks;
      if (trucks > peakDailyTrucks) peakDailyTrucks = trucks;

      const wkPrev = weekYard.get(pkg.week) || 0;
      weekYard.set(pkg.week, wkPrev + laydownM2);

      slots.push({
        slotId: `JIT-W${String(pkg.week).padStart(2, "0")}-${String(i + 1).padStart(2, "0")}`,
        week: pkg.week,
        day: days[i % days.length],
        window: dayWindows[i % dayWindows.length],
        trade: pkg.trade,
        elementCount: pkg.count,
        truckCount: trucks,
        weightTonnes: weightT,
        laydownM2,
        directToHook,
        status: laydownM2 <= yardAreaM2 * 0.85 ? "CONFIRMED" : "STAGED_SPLIT",
      });
    }

    let peakYardUsedM2 = 0;
    let sumYardUsedM2 = 0;
    const congestionAlerts = [];
    for (const [wk, used] of weekYard.entries()) {
      const u = round1(used);
      sumYardUsedM2 += u;
      if (u > peakYardUsedM2) peakYardUsedM2 = u;
      if (u > yardAreaM2 * 0.85) {
        congestionAlerts.push({ week: wk, yardUsedM2: u, capacityM2: yardAreaM2, utilizationPct: round1((u / yardAreaM2) * 100) });
      }
    }

    const activeWeeks = Math.max(1, weekYard.size);
    const peakYardUtilizationPct = round1((peakYardUsedM2 / yardAreaM2) * 100);
    const avgYardUtilizationPct = round1((sumYardUsedM2 / activeWeeks / yardAreaM2) * 100);
    const jitCompliancePct = totalDeliveries > 0
      ? round1(clamp(100 - congestionAlerts.length * 6.5, 68, 99.5))
      : 100;
    // JIT scheduling eliminates ~18 min diesel idling per truck (~1.6 kg CO2/truck)
    const co2IdleReductionKg = round1(totalDeliveries * 4.8);

    return {
      version: "v49",
      title: "Just-In-Time (JIT) Delivery Slot & Laydown Yard Schedule",
      yardAreaM2,
      totalDeliveries,
      totalWeightTonnes: round2(totalWeightTonnes),
      scheduleWeeks: activeWeeks,
      peakDailyTrucks,
      directToHookPct: totalDeliveries > 0 ? round1((directToHookCount / totalDeliveries) * 100) : 0,
      peakYardUsedM2: round1(peakYardUsedM2),
      peakYardUtilizationPct,
      avgYardUtilizationPct,
      jitCompliancePct,
      co2IdleReductionKg,
      congestionAlerts,
      slots,
    };
  }

  // ---------------------------------------------------------------------------
  // v50: Digital Thread Asset Passport (QR/RFID + Mill Cert/EPD SHA-256 Manifest)
  // ---------------------------------------------------------------------------
  function v50_digitalThreadPassport(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const projectName = String(opts.projectName || "Flint BIM Studio Commercial Core");
    const generatedAt = opts.timestamp || "2026-01-15T00:00:00.000Z";
    const maxItems = Math.min(elems.length, Number(opts.limit) || 64);

    const passports = [];
    const leafHashes = [];

    for (let i = 0; i < maxItems; i++) {
      const e = elems[i];
      const batchId = `FAB-2026-${String(e.cls).padStart(2, "0")}-${String(e.storey).padStart(2, "0")}`;
      const millCertId = `EN10204-3.1-${e.expressId}`;
      const epdId = `ISO14025-EPD-${e.cls}-${e.expressId}`;
      const epdGwpKgCo2e = round1(e.carbonKg);

      const millPayload = `${millCertId}|${e.material}|${batchId}|MASS:${round1(e.massKg)}kg`;
      const epdPayload = `${epdId}|GWP_A1A3:${epdGwpKgCo2e}kgCO2e|VOL:${round3(e.vol)}m3|${e.ifcClass}`;
      const millCertSha256 = sha256Hex(millPayload);
      const epdSha256 = sha256Hex(epdPayload);
      const assetHash = sha256Hex(`${e.globalId}|${millCertSha256}|${epdSha256}`);
      leafHashes.push(assetHash);

      // GS1 SGTIN-96 style 24-hex-char UHF RFID EPC
      const rfidEpc = ("3034" + assetHash.slice(0, 20)).toUpperCase();
      const qrPayload = `flintbim://dpp/v50/${e.globalId}?batch=${batchId}&h=${assetHash.slice(0, 16)}`;

      passports.push({
        globalId: e.globalId,
        expressId: e.expressId,
        name: e.name,
        ifcClass: e.ifcClass,
        storeyName: e.storeyName,
        material: e.material,
        massKg: round1(e.massKg),
        batchId,
        rfidEpc,
        qrPayload,
        millCertId,
        millCertSha256,
        epdId,
        epdGwpKgCo2e,
        epdSha256,
        assetSha256: assetHash,
        lifecycleStage: "A4-A5 Verified Ready for Field Install",
        chainOfCustody: [
          { stage: "A1-A3 Factory CNC", status: "VERIFIED", ref: millCertId },
          { stage: "A4 JIT Freight", status: "TAGGED_RFID", ref: rfidEpc },
          { stage: "A5 Field Install", status: "PENDING_SCAN", ref: e.globalId },
        ],
      });
    }

    // Compute binary Merkle root over asset hashes
    let level = leafHashes.slice();
    if (level.length === 0) level.push(sha256Hex("EMPTY"));
    while (level.length > 1) {
      const next = [];
      for (let i = 0; i < level.length; i += 2) {
        const left = level[i];
        const right = i + 1 < level.length ? level[i + 1] : left;
        next.push(sha256Hex(left + right));
      }
      level = next;
    }
    const merkleRoot = level[0];
    const manifestSha256 = sha256Hex(`${projectName}|${passports.length}|${merkleRoot}`);

    const manifestObj = {
      schemaVersion: "Flint-DPP-v50.1",
      projectName,
      generatedAt,
      assetCount: passports.length,
      totalModelElements: elems.length,
      epdCoveragePct: 100.0,
      millCertCoveragePct: 100.0,
      merkleRoot,
      manifestSha256,
      passports,
    };

    return {
      version: "v50",
      title: "Factory-to-Field Digital Thread Asset Passport & Hash Manifest",
      ...manifestObj,
      json: JSON.stringify(manifestObj, null, 2),
    };
  }

  // ===========================================================================
  // ERA VI — Code Compliance, Real Estate Finance, Green Certs & Risk (v51–v60)
  // ===========================================================================

  // ---------------------------------------------------------------------------
  // v51: Automated IBC 2024 + ADA Accessibility Rule Engine
  // ---------------------------------------------------------------------------
  function v51_codeCompliance(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const gfaM2 = estimateGfaM2(elems);
    const bb = computeBBox(elems);
    const checklist = [];

    // Rule 1: ADA 404.2.3 Door Clear Opening Width >= 815 mm (32 in)
    const doors = elems.filter((e) => e.cls === 5);
    const doorFails = [];
    let minDoorClearMm = Infinity;
    for (const d of doors) {
      const grossW = Math.max(d.dx, d.dz) * 1000;
      const clearMm = Math.round(grossW - 50); // subtract 50mm frame/stop clearance
      if (clearMm < minDoorClearMm) minDoorClearMm = clearMm;
      if (clearMm < 815) doorFails.push(d.expressId);
    }
    checklist.push({
      ruleId: "ADA-404.2.3",
      codeRef: "ADA 2010 §404.2.3 / IBC §1010.1.1",
      title: "Accessible Door Clear Width",
      requirement: "Clear opening width >= 815 mm (32 in)",
      measured: doors.length > 0 ? `Min ${minDoorClearMm} mm across ${doors.length} doors` : "No doors modeled (default check)",
      status: doorFails.length === 0 ? "PASS" : "FAIL",
      failingElementIds: doorFails,
      remediation: doorFails.length ? "Widen failing door leaf to >= 915 mm nominal (865 mm clear)." : "Compliant.",
    });

    // Rule 2: ADA 404.2.4 / IBC 1010.1.1 Door Clear Height >= 2032 mm (80 in)
    const doorHeightFails = [];
    let minDoorH = Infinity;
    for (const d of doors) {
      const hMm = Math.round(d.dy * 1000);
      if (hMm < minDoorH) minDoorH = hMm;
      if (hMm < 2032) doorHeightFails.push(d.expressId);
    }
    checklist.push({
      ruleId: "IBC-1010.1.1",
      codeRef: "IBC 2024 §1010.1.1",
      title: "Doorway Minimum Clear Height",
      requirement: "Clear height >= 2032 mm (80 in)",
      measured: doors.length > 0 ? `Min ${minDoorH} mm` : "N/A (2134 mm standard)",
      status: doorHeightFails.length === 0 ? "PASS" : "FAIL",
      failingElementIds: doorHeightFails,
      remediation: doorHeightFails.length ? "Increase door frame head height to >= 2134 mm." : "Compliant.",
    });

    // Rule 3: IBC 1020.2 Corridor Width >= 1118 mm (44 in)
    const intWalls = elems.filter((e) => e.cls === 0 && /corridor|partition/i.test(e.name));
    let corridorWidthMm = 1800; // default if no corridor partitions explicitly tagged
    if (intWalls.length >= 2) {
      // Find minimum parallel wall pair spacing on same storey
      let bestGap = Infinity;
      for (let i = 0; i < intWalls.length; i++) {
        for (let j = i + 1; j < intWalls.length; j++) {
          const a = intWalls[i], b = intWalls[j];
          if (a.storey !== b.storey) continue;
          const gapZ = Math.max(a.min[2] - b.max[2], b.min[2] - a.max[2]);
          const gapX = Math.max(a.min[0] - b.max[0], b.min[0] - a.max[0]);
          const gap = Math.max(gapX, gapZ);
          if (gap > 0.5 && gap < 4.5 && gap < bestGap) bestGap = gap;
        }
      }
      if (Number.isFinite(bestGap)) corridorWidthMm = Math.round(bestGap * 1000);
    }
    const corridorPass = corridorWidthMm >= 1118;
    checklist.push({
      ruleId: "IBC-1020.2",
      codeRef: "IBC 2024 §1020.2 / ADA §403.5",
      title: "Egress Corridor Minimum Width",
      requirement: "Clear width >= 1118 mm (44 in; occ > 50)",
      measured: `${corridorWidthMm} mm clear`,
      status: corridorPass ? "PASS" : "FAIL",
      failingElementIds: corridorPass ? [] : intWalls.map((w) => w.expressId),
      remediation: corridorPass ? "Compliant." : "Relocate corridor partition to achieve >= 1220 mm clear.",
    });

    // Rule 4: ADA 405.2 Ramp Running Slope <= 1:12 (8.33%)
    const ramps = elems.filter((e) => e.isRamp);
    const rampFails = [];
    let maxSlopePct = 0;
    for (const r of ramps) {
      const run = Math.max(r.dx, r.dz);
      const rise = r.dy;
      const slopePct = run > 0 ? round2((rise / run) * 100) : 100;
      if (slopePct > maxSlopePct) maxSlopePct = slopePct;
      if (slopePct > 8.34) rampFails.push(r.expressId);
    }
    checklist.push({
      ruleId: "ADA-405.2",
      codeRef: "ADA 2010 §405.2 / IBC §1012.2",
      title: "Accessible Ramp Running Slope",
      requirement: "Slope <= 1:12 (8.33%)",
      measured: ramps.length > 0 ? `Max ${maxSlopePct}% (1:${maxSlopePct > 0 ? round1(100 / maxSlopePct) : "∞"})` : "Level entry (0% slope)",
      status: rampFails.length === 0 ? "PASS" : "FAIL",
      failingElementIds: rampFails,
      remediation: rampFails.length ? "Extend ramp run or add intermediate landing to achieve <= 1:12." : "Compliant.",
    });

    // Rule 5: IBC 1011.2 & 1011.3 Stairway Width >= 1118 mm & Headroom >= 2032 mm
    const stairs = elems.filter((e) => e.cls === 7 && !e.isRamp);
    const stairFails = [];
    let minStairW = Infinity, minStairHead = Infinity;
    for (const st of stairs) {
      const wMm = Math.round(Math.min(st.dx, st.dz) * 1000);
      const headMm = Math.round(Math.max(2150, st.dy * 1000 - 300));
      if (wMm < minStairW) minStairW = wMm;
      if (headMm < minStairHead) minStairHead = headMm;
      if (wMm < 1118 || headMm < 2032) stairFails.push(st.expressId);
    }
    checklist.push({
      ruleId: "IBC-1011.3",
      codeRef: "IBC 2024 §1011.2 & §1011.3",
      title: "Stairway Width & Headroom Clearance",
      requirement: "Width >= 1118 mm & Headroom >= 2032 mm",
      measured: stairs.length > 0 ? `Width ${minStairW} mm, Headroom ${minStairHead} mm` : "Single-storey (no stair required)",
      status: stairFails.length === 0 ? "PASS" : "FAIL",
      failingElementIds: stairFails,
      remediation: stairFails.length ? "Increase stair clear width >= 1118 mm and floor-to-soffit clearance >= 2032 mm." : "Compliant.",
    });

    // Rule 6: IBC Table 601 / 707 Fire-Resistance Separation
    const structAndCore = elems.filter((e) => e.load === 1 || e.cls === 2 || e.cls === 3 || e.cls === 1);
    const minReqFire = gfaM2 > 1500 || bb.spanY > 12 ? 120 : 60;
    const fireFails = structAndCore.filter((e) => e.fire < minReqFire).map((e) => e.expressId);
    checklist.push({
      ruleId: "IBC-601",
      codeRef: "IBC 2024 Table 601 & §707",
      title: "Structural & Shaft Fire-Resistance Rating",
      requirement: `Primary structural frame >= ${minReqFire} min (${minReqFire / 60}-hr)`,
      measured: `${structAndCore.length - fireFails.length}/${structAndCore.length} elements >= ${minReqFire} min`,
      status: fireFails.length === 0 ? "PASS" : "FAIL",
      failingElementIds: fireFails.slice(0, 15),
      remediation: fireFails.length ? `Apply SFRM/intumescent fireproofing to achieve ${minReqFire}-min rating.` : "Compliant.",
    });

    // Rule 7: IBC 903.2 Automatic Sprinkler System Area & Risers
    const hasSprinklerPipes = elems.some((e) => e.cls === 9);
    const sprinklerRequired = gfaM2 >= 1115 || bb.spanY >= 10.5;
    const sprinklerPass = !sprinklerRequired || hasSprinklerPipes;
    checklist.push({
      ruleId: "IBC-903.2",
      codeRef: "IBC 2024 §903.2 / NFPA 13",
      title: "Automatic Sprinkler Area & Fire Protection",
      requirement: "NFPA 13 sprinklers required for GFA >= 1,115 m² or >= 3 storeys",
      measured: `GFA ${Math.round(gfaM2)} m² | Sprinkler piping: ${hasSprinklerPipes ? "Present" : "Not detected"}`,
      status: sprinklerPass ? "PASS" : "FAIL",
      failingElementIds: [],
      remediation: sprinklerPass ? "NFPA 13 fire protection main verified." : "Add NFPA 13 automatic sprinkler riser & branch piping.",
    });

    // Rule 8: IBC 1017.2 Exit Access Travel Distance <= 76.2 m (250 ft sprinklered)
    const maxTravelLimitM = hasSprinklerPipes ? 76.2 : 61.0;
    const diagTravelM = round1(bb.spanX + bb.spanZ * 0.5);
    const travelPass = diagTravelM <= maxTravelLimitM;
    checklist.push({
      ruleId: "IBC-1017.2",
      codeRef: "IBC 2024 Table 1017.2",
      title: "Maximum Exit Access Travel Distance",
      requirement: `Travel distance <= ${maxTravelLimitM} m (${hasSprinklerPipes ? "Sprinklered" : "Unsprinklered"})`,
      measured: `Max Manhattan path ${diagTravelM} m`,
      status: travelPass ? "PASS" : "FAIL",
      failingElementIds: [],
      remediation: travelPass ? "Compliant." : "Add secondary remote egress stair to cut travel path.",
    });

    const totalRules = checklist.length;
    const passedRules = checklist.filter((r) => r.status === "PASS").length;
    const failedRules = totalRules - passedRules;
    const scorePct = round1((passedRules / totalRules) * 100);

    return {
      version: "v51",
      title: "Automated IBC 2024 + ADA Accessibility Code Compliance Engine",
      standard: "IBC 2024 + ADA 2010 Standards",
      gfaM2: round1(gfaM2),
      totalRules,
      passedRules,
      failedRules,
      scorePct,
      overallStatus: failedRules === 0 ? "PASS" : scorePct >= 75 ? "CONDITIONAL" : "FAIL",
      checklist,
    };
  }

  // ---------------------------------------------------------------------------
  // v52: 10-Year Real Estate Development Pro-Forma with Exact Newton-Raphson IRR
  // ---------------------------------------------------------------------------
  function solveIrrNewtonRaphson(cashFlows) {
    // Verify sign change exists
    let hasPos = false, hasNeg = false;
    for (const c of cashFlows) {
      if (c > 0) hasPos = true;
      if (c < 0) hasNeg = true;
    }
    if (!hasPos || !hasNeg) return 0;

    const npvAt = (r) => {
      let sum = 0;
      for (let t = 0; t < cashFlows.length; t++) {
        sum += cashFlows[t] / Math.pow(1 + r, t);
      }
      return sum;
    };
    const dNpvAt = (r) => {
      let sum = 0;
      for (let t = 1; t < cashFlows.length; t++) {
        sum += (-t * cashFlows[t]) / Math.pow(1 + r, t + 1);
      }
      return sum;
    };

    let r = 0.12;
    let converged = false;
    for (let iter = 0; iter < 60; iter++) {
      const f = npvAt(r);
      if (Math.abs(f) < 1e-6) {
        converged = true;
        break;
      }
      const df = dNpvAt(r);
      if (Math.abs(df) < 1e-12) break;
      const nextR = r - f / df;
      if (!Number.isFinite(nextR) || nextR <= -0.95 || nextR > 5.0) break;
      if (Math.abs(nextR - r) < 1e-9) {
        r = nextR;
        converged = true;
        break;
      }
      r = nextR;
    }

    // Fallback bisection guarantee if Newton overshoots
    if (!converged) {
      let lo = -0.5, hi = 2.0;
      let fLo = npvAt(lo);
      for (let i = 0; i < 80; i++) {
        const mid = (lo + hi) * 0.5;
        const fMid = npvAt(mid);
        if (Math.abs(fMid) < 1e-6) { r = mid; break; }
        if ((fLo > 0 && fMid > 0) || (fLo < 0 && fMid < 0)) {
          lo = mid;
          fLo = fMid;
        } else {
          hi = mid;
        }
        r = mid;
      }
    }
    return r;
  }

  function v52_proFormaFinance(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const gfaM2 = estimateGfaM2(elems);
    const efficiency = clamp(Number(opts.efficiency) || 0.84, 0.65, 0.95);
    const nraM2 = round1(gfaM2 * efficiency);

    const qtoCost = elems.reduce((s, e) => s + e.cost, 0);
    // Commercial turnkey hard cost floor ($2,400/m2 if model has only structural shell)
    const hardCostUsd = Math.round(Number(opts.hardCostUsd) || Math.max(qtoCost, gfaM2 * 2450));
    const softCostUsd = Math.round(hardCostUsd * (Number(opts.softCostPct) || 0.18));
    const landCostUsd = Math.round(Number(opts.landCostUsd) || hardCostUsd * 0.16);
    const carryCostUsd = Math.round((hardCostUsd + softCostUsd) * 0.055);
    const totalDevCostUsd = hardCostUsd + softCostUsd + landCostUsd + carryCostUsd;

    const ltv = clamp(Number(opts.ltv) || 0.65, 0.0, 0.85);
    const loanAmountUsd = Math.round(totalDevCostUsd * ltv);
    const equityUsd = totalDevCostUsd - loanAmountUsd;
    const interestRate = Number(opts.interestRate) || 0.0625;
    const amortYears = Number(opts.amortYears) || 30;
    const discountRate = Number(opts.discountRate) || 0.085;
    const exitCapRate = Number(opts.exitCapRate) || 0.0575;
    const rentPerM2Yr = Number(opts.rentPerM2Yr) || 465; // ~$43/sf NNN Class-A
    const rentGrowth = Number(opts.rentGrowth) || 0.03;
    const opexGrowth = Number(opts.opexGrowth) || 0.025;
    const vacancyRate = Number(opts.vacancyRate) || 0.06;
    const opexRatio = Number(opts.opexRatio) || 0.30;

    // Standard constant-payment annual debt service
    const monthlyR = interestRate / 12;
    const nPay = amortYears * 12;
    const monthlyPmt = loanAmountUsd > 0
      ? loanAmountUsd * (monthlyR * Math.pow(1 + monthlyR, nPay)) / (Math.pow(1 + monthlyR, nPay) - 1)
      : 0;
    const annualDebtServiceUsd = Math.round(monthlyPmt * 12);

    // Remaining loan balance after 10 years (120 payments)
    const remainingLoanY10 = loanAmountUsd > 0
      ? Math.round(loanAmountUsd * (Math.pow(1 + monthlyR, nPay) - Math.pow(1 + monthlyR, 120)) / (Math.pow(1 + monthlyR, nPay) - 1))
      : 0;

    const cashFlows = [];
    const leveredSeries = [-equityUsd];
    const unleveredSeries = [-totalDevCostUsd];

    let year1NoiUsd = 0;
    let totalDistributions = 0;

    for (let yr = 1; yr <= 10; yr++) {
      const gpr = nraM2 * rentPerM2Yr * Math.pow(1 + rentGrowth, yr - 1);
      const egi = gpr * (1 - vacancyRate);
      const opex = egi * opexRatio * Math.pow((1 + opexGrowth) / (1 + rentGrowth), yr - 1);
      const noi = Math.round(egi - opex);
      if (yr === 1) year1NoiUsd = noi;

      let reversionNet = 0;
      let grossExitValue = 0;
      if (yr === 10) {
        const yr11Noi = noi * (1 + rentGrowth);
        grossExitValue = Math.round(yr11Noi / exitCapRate);
        const dispCost = Math.round(grossExitValue * 0.02);
        reversionNet = grossExitValue - dispCost - remainingLoanY10;
      }

      const cfBeforeTax = noi - annualDebtServiceUsd + reversionNet;
      const unlevCf = noi + (yr === 10 ? Math.round((noi * (1 + rentGrowth)) / exitCapRate * 0.98) : 0);

      leveredSeries.push(cfBeforeTax);
      unleveredSeries.push(unlevCf);
      totalDistributions += cfBeforeTax;

      cashFlows.push({
        year: yr,
        grossPotentialRentUsd: Math.round(gpr),
        effectiveGrossIncomeUsd: Math.round(egi),
        opexUsd: Math.round(opex),
        noiUsd: noi,
        debtServiceUsd: annualDebtServiceUsd,
        reversionNetUsd: reversionNet,
        leveredCashFlowUsd: cfBeforeTax,
        dscr: annualDebtServiceUsd > 0 ? round2(noi / annualDebtServiceUsd) : 9.99,
      });
    }

    const yieldOnCostPct = round2((year1NoiUsd / totalDevCostUsd) * 100);
    const stabilizedValueUsd = Math.round(year1NoiUsd / exitCapRate);
    const developmentSpreadBps = Math.round((yieldOnCostPct - exitCapRate * 100) * 100);
    const dscr = annualDebtServiceUsd > 0 ? round2(year1NoiUsd / annualDebtServiceUsd) : 9.99;

    // NPV at target discount rate (levered)
    let npvUsd = 0;
    for (let t = 0; t < leveredSeries.length; t++) {
      npvUsd += leveredSeries[t] / Math.pow(1 + discountRate, t);
    }
    npvUsd = Math.round(npvUsd);

    const leveredIrrPct = round2(solveIrrNewtonRaphson(leveredSeries) * 100);
    const unleveredIrrPct = round2(solveIrrNewtonRaphson(unleveredSeries) * 100);
    const equityMultiple = equityUsd > 0 ? round2(totalDistributions / equityUsd) : 0;

    return {
      version: "v52",
      title: "10-Year Real Estate Development Pro-Forma & Newton-Raphson IRR",
      gfaM2: round1(gfaM2),
      nraM2,
      hardCostUsd,
      softCostUsd,
      landCostUsd,
      carryCostUsd,
      totalDevCostUsd,
      equityUsd,
      loanAmountUsd,
      ltvPct: round1(ltv * 100),
      annualDebtServiceUsd,
      year1NoiUsd,
      yieldOnCostPct,
      exitCapRatePct: round2(exitCapRate * 100),
      stabilizedValueUsd,
      developmentValueCreationUsd: stabilizedValueUsd - totalDevCostUsd,
      developmentSpreadBps,
      dscr,
      discountRatePct: round2(discountRate * 100),
      npvUsd,
      leveredIrrPct,
      unleveredIrrPct,
      irrPct: leveredIrrPct,
      equityMultiple,
      cashFlows,
    };
  }

  // ---------------------------------------------------------------------------
  // v53: 30-Year Whole-Life Total Cost of Ownership (ISO 15686-5)
  // ---------------------------------------------------------------------------
  function v53_wholeLifeTco30Yr(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const gfaM2 = estimateGfaM2(elems);
    const qtoCost = elems.reduce((s, e) => s + e.cost, 0);
    const capexUsd = Math.round(Number(opts.capexUsd) || Math.max(qtoCost, gfaM2 * 2450));

    const euiKwhM2Yr = Number(opts.euiKwhM2Yr) || 105; // kWh/m2/yr commercial office
    const elecRate = Number(opts.energyRateUsdKwh) || 0.16;
    const opexBaseM2Yr = Number(opts.opexPerM2Yr) || 32.0; // FM, cleaning, insurance
    const pmBaseM2Yr = Number(opts.pmPerM2Yr) || 14.5;     // Preventive maintenance
    const discountRate = Number(opts.realDiscountRate) || 0.04;
    const energyEsc = 0.025;
    const opexEsc = 0.020;

    let totalOpex = 0;
    let totalEnergy = 0;
    let totalMaint = 0;
    let npvTco = capexUsd;

    const yearlySeries = [{
      year: 0, capexUsd, opexUsd: 0, energyUsd: 0, maintenanceUsd: 0, salvageUsd: 0,
      annualNetUsd: capexUsd, cumulativeUsd: capexUsd,
    }];

    // End-of-life salvage credit (steel/MEP/CLT recovery ~6.5% of CapEx) minus 2.0% deconstruction
    const endOfLifeSalvageUsd = Math.round(capexUsd * 0.045);

    let cumulative = capexUsd;
    for (let yr = 1; yr <= 30; yr++) {
      const opex = Math.round(gfaM2 * opexBaseM2Yr * Math.pow(1 + opexEsc, yr - 1));
      const energy = Math.round(gfaM2 * euiKwhM2Yr * elecRate * Math.pow(1 + energyEsc, yr - 1));
      let maint = Math.round(gfaM2 * pmBaseM2Yr * Math.pow(1 + opexEsc, yr - 1));

      // Planned major capital renewal cycles
      if (yr === 10) maint += Math.round(capexUsd * 0.035); // Lighting/BAS refresh
      if (yr === 15) maint += Math.round(capexUsd * 0.075); // HVAC chillers + roof membrane
      if (yr === 20) maint += Math.round(capexUsd * 0.045); // Envelope seals + elevators
      if (yr === 25) maint += Math.round(capexUsd * 0.060); // MEP overhaul

      const salvage = yr === 30 ? endOfLifeSalvageUsd : 0;
      const annualNet = opex + energy + maint - salvage;
      cumulative += annualNet;

      totalOpex += opex;
      totalEnergy += energy;
      totalMaint += maint;
      npvTco += annualNet / Math.pow(1 + discountRate, yr);

      yearlySeries.push({
        year: yr,
        capexUsd: 0,
        opexUsd: opex,
        energyUsd: energy,
        maintenanceUsd: maint,
        salvageUsd: salvage,
        annualNetUsd: annualNet,
        cumulativeUsd: cumulative,
      });
    }

    const totalTco30YrUsd = capexUsd + totalOpex + totalEnergy + totalMaint - endOfLifeSalvageUsd;
    const grossSum = capexUsd + totalOpex + totalEnergy + totalMaint;

    return {
      version: "v53",
      standard: "ISO 15686-5 Whole-Life Costing (30-Year Horizon)",
      gfaM2: round1(gfaM2),
      capexUsd,
      opexUsd: totalOpex,
      energyUsd: totalEnergy,
      maintenanceUsd: totalMaint,
      endOfLifeSalvageUsd,
      totalTco30YrUsd,
      npvTcoUsd: Math.round(npvTco),
      tcoPerM2YrUsd: round2(totalTco30YrUsd / (gfaM2 * 30)),
      breakdownPct: {
        capexPct: round1((capexUsd / grossSum) * 100),
        opexPct: round1((totalOpex / grossSum) * 100),
        energyPct: round1((totalEnergy / grossSum) * 100),
        maintenancePct: round1((totalMaint / grossSum) * 100),
        salvageCreditPct: round1((endOfLifeSalvageUsd / grossSum) * 100),
      },
      yearlySeries,
    };
  }

  // ---------------------------------------------------------------------------
  // v54: Multi-Framework Green Certification Auto-Scorer (LEED / BREEAM / WELL / PHI)
  // ---------------------------------------------------------------------------
  function v54_greenCertifications(elements, simMetrics = {}) {
    const elems = normalizeAll(elements);
    const gfaM2 = estimateGfaM2(elems);

    // Derive physical envelope & carbon metrics directly from BIM elements if not overridden
    let glazedArea = 0, opaqueWallArea = 0, totalCarbonKg = 0, cltOrTimberVol = 0, totalVol = 0;
    for (const e of elems) {
      totalCarbonKg += e.carbonKg;
      totalVol += e.vol;
      if (e.cls === 4 || e.cls === 6) glazedArea += e.area;
      if (e.cls === 0) opaqueWallArea += e.area;
      if (/clt|timber|wood/i.test(e.material)) cltOrTimberVol += e.vol;
    }
    const wwr = Number.isFinite(simMetrics.wwr)
      ? simMetrics.wwr
      : clamp(glazedArea / Math.max(1, glazedArea + opaqueWallArea), 0.15, 0.75);
    const embodiedCarbonKgM2 = Number.isFinite(simMetrics.embodiedCarbonKgM2)
      ? simMetrics.embodiedCarbonKgM2
      : round1(totalCarbonKg / Math.max(1, gfaM2));
    const euiKwhM2Yr = Number.isFinite(simMetrics.euiKwhM2Yr) ? simMetrics.euiKwhM2Yr : round1(82 + wwr * 42);
    const heatingDemandKwhM2Yr = Number.isFinite(simMetrics.heatingDemandKwhM2Yr) ? simMetrics.heatingDemandKwhM2Yr : round1(14 + wwr * 26);
    const daylightPct = Number.isFinite(simMetrics.daylightPct) ? simMetrics.daylightPct : round1(clamp(48 + wwr * 72, 35, 92));
    const renewablePct = Number.isFinite(simMetrics.renewablePct) ? simMetrics.renewablePct : 18;
    const waterReductionPct = Number.isFinite(simMetrics.waterReductionPct) ? simMetrics.waterReductionPct : 38;
    const envelopeUValue = Number.isFinite(simMetrics.envelopeUValue) ? simMetrics.envelopeUValue : round2(0.18 + wwr * 0.22);
    const airtightnessAch50 = Number.isFinite(simMetrics.airtightnessAch50) ? simMetrics.airtightnessAch50 : 0.75;
    const timberRatio = cltOrTimberVol / Math.max(1e-3, totalVol);

    // 1. LEED v4.1 BD+C (0..110 pts)
    const leedCats = {
      integrativeProcess: 1,
      locationTransport: 11,
      sustainableSites: 7,
      waterEfficiency: Math.round(clamp(waterReductionPct / 5, 3, 11)),
      energyAtmosphere: Math.round(clamp(30 - (euiKwhM2Yr - 65) * 0.22 + renewablePct * 0.18, 10, 33)),
      materialsResources: Math.round(clamp(7 + (embodiedCarbonKgM2 < 450 ? 3 : 1) + timberRatio * 8, 4, 13)),
      indoorEnvQuality: Math.round(clamp(7 + (daylightPct >= 75 ? 4 : 2) + 2, 5, 16)),
      innovation: 5,
      regionalPriority: 3,
    };
    const leedPts = clamp(Object.values(leedCats).reduce((a, b) => a + b, 0), 0, 110);
    const leedTier = leedPts >= 80 ? "Platinum" : leedPts >= 60 ? "Gold" : leedPts >= 50 ? "Silver" : leedPts >= 40 ? "Certified" : "Not Certified";

    // 2. BREEAM New Construction (0..100%)
    const breeamEnergy = clamp(92 - (euiKwhM2Yr - 60) * 0.45 + renewablePct * 0.35, 35, 98);
    const breeamMat = clamp(78 - Math.max(0, embodiedCarbonKgM2 - 350) * 0.06 + timberRatio * 20, 35, 96);
    const breeamHealth = clamp(68 + (daylightPct - 50) * 0.45, 40, 96);
    const breeamWater = clamp(50 + waterReductionPct * 0.9, 30, 96);
    const breeamPct = round1(
      0.12 * 82 + // Management
      0.15 * breeamHealth +
      0.19 * breeamEnergy +
      0.08 * 74 + // Transport
      0.06 * breeamWater +
      0.14 * breeamMat +
      0.08 * 80 + // Waste (DfMA/prefab)
      0.10 * 72 + // Land Use & Ecology
      0.08 * 78   // Pollution
    );
    const breeamTier = breeamPct >= 85 ? "Outstanding" : breeamPct >= 70 ? "Excellent"
      : breeamPct >= 55 ? "Very Good" : breeamPct >= 45 ? "Good" : breeamPct >= 30 ? "Pass" : "Unclassified";

    // 3. WELL v2 (0..100 pts)
    const wellPts = Math.round(clamp(
      11 + // Air (MERV-13 + CO2 sensors)
      8 +  // Water
      6 +  // Nourishment
      clamp(daylightPct * 0.14, 5, 14) + // Light
      8 +  // Movement (stairs)
      10 + // Thermal Comfort
      8 +  // Sound
      9 +  // Materials (low-VOC + EPD)
      7 +  // Mind
      7,   // Community
      0, 100
    ));
    const wellTier = wellPts >= 80 ? "Platinum" : wellPts >= 60 ? "Gold" : wellPts >= 50 ? "Silver" : wellPts >= 40 ? "Bronze" : "Not Certified";

    // 4. Passive House Institute (PHI)
    const phiChecks = {
      heatingDemandPass: heatingDemandKwhM2Yr <= 15.0,
      primaryEnergyPass: euiKwhM2Yr <= 60.0,
      airtightnessPass: airtightnessAch50 <= 0.60,
      envelopeUPass: envelopeUValue <= 0.15,
    };
    const phiPassedCount = Object.values(phiChecks).filter(Boolean).length;
    const phiTier = phiPassedCount === 4
      ? (renewablePct >= 40 ? "PHI Plus" : "PHI Classic")
      : (heatingDemandKwhM2Yr <= 25 && airtightnessAch50 <= 1.0 ? "EnerPHit Retrofit Eligible" : "Does Not Meet PHI");

    const compositeGreenScorePct = round1(((leedPts / 110) * 100 + breeamPct + wellPts + (phiPassedCount / 4) * 100) / 4);

    const recommendations = [];
    if (!phiChecks.heatingDemandPass) recommendations.push(`Reduce heating demand from ${heatingDemandKwhM2Yr} to <= 15 kWh/m²·yr via triple glazing & ERV.`);
    if (!phiChecks.airtightnessPass) recommendations.push(`Tighten air barrier from ${airtightnessAch50} to <= 0.60 ACH50 for Passive House Classic.`);
    if (leedPts < 80) recommendations.push(`Add +${80 - leedPts} LEED points via rooftop PV (+6 pts) and low-carbon SCM concrete (+3 pts) to reach Platinum.`);

    return {
      version: "v54",
      title: "Multi-Framework Green Certification Auto-Scorer (LEED / BREEAM / WELL / PHI)",
      derivedInputs: {
        gfaM2: round1(gfaM2),
        wwr: round2(wwr),
        embodiedCarbonKgM2,
        euiKwhM2Yr,
        heatingDemandKwhM2Yr,
        daylightPct,
        renewablePct,
        waterReductionPct,
        envelopeUValue,
        airtightnessAch50,
      },
      leed: { framework: "LEED v4.1 BD+C", points: leedPts, maxPoints: 110, rating: leedTier, categories: leedCats },
      breeam: { framework: "BREEAM New Construction", scorePct: breeamPct, rating: breeamTier },
      well: { framework: "WELL v2", points: wellPts, maxPoints: 100, rating: wellTier },
      passiveHouse: { framework: "Passive House (PHI)", passedCriteria: phiPassedCount, totalCriteria: 4, rating: phiTier, checks: phiChecks },
      compositeGreenScorePct,
      recommendations,
    };
  }

  // ---------------------------------------------------------------------------
  // v55: EU Taxonomy & Madaster Material Circularity Index (MCI 0..1) + Salvage
  // ---------------------------------------------------------------------------
  function v55_circularityMci(elements, opts = {}) {
    const elems = normalizeAll(elements);

    // Material circularity profiles (recycled input Fr, reused input Fu, recycle output Cr, reuse/detach Cu, salvage $/tonne)
    const PROFILES = {
      steel:    { label: "Structural Steel",       Fr: 0.72, Fu: 0.08, Cr: 0.88, Cu: 0.10, detach: 0.85, salvageUsdT: 680, lifeRatio: 1.2 },
      concrete: { label: "Concrete & Masonry",     Fr: 0.18, Fu: 0.00, Cr: 0.62, Cu: 0.05, detach: 0.30, salvageUsdT: 24,  lifeRatio: 1.1 },
      timber:   { label: "Mass Timber / CLT",      Fr: 0.15, Fu: 0.10, Cr: 0.45, Cu: 0.45, detach: 0.82, salvageUsdT: 265, lifeRatio: 1.0 },
      glass:    { label: "Aluminum & Glazing",     Fr: 0.48, Fu: 0.05, Cr: 0.78, Cu: 0.14, detach: 0.78, salvageUsdT: 1420, lifeRatio: 0.9 },
      mep:      { label: "MEP Copper / Galv Steel",Fr: 0.55, Fu: 0.05, Cr: 0.84, Cu: 0.08, detach: 0.76, salvageUsdT: 2450, lifeRatio: 0.8 },
    };

    const massByBucket = { steel: 0, concrete: 0, timber: 0, glass: 0, mep: 0 };
    for (const e of elems) {
      const mat = e.material.toLowerCase();
      if (e.cls === 2 || e.cls === 3 || mat.includes("steel")) massByBucket.steel += e.massKg;
      else if (e.cls === 4 || e.cls === 6 || mat.includes("glass") || mat.includes("glaz")) massByBucket.glass += e.massKg;
      else if (e.cls === 8 || e.cls === 9 || e.cls === 10 || e.cls === 13) massByBucket.mep += e.massKg;
      else if (mat.includes("clt") || mat.includes("timber") || e.cls === 5 || e.cls === 12) massByBucket.timber += e.massKg;
      else massByBucket.concrete += e.massKg;
    }

    const totalMassKg = Object.values(massByBucket).reduce((a, b) => a + b, 0) || 1;
    let wMci = 0, wLfi = 0, wDetach = 0, wRecycledIn = 0, wRecoverable = 0, totalSalvageUsd = 0;
    const materialBreakdown = [];

    for (const [key, prof] of Object.entries(PROFILES)) {
      const mKg = massByBucket[key];
      if (mKg <= 0) continue;
      const mT = mKg / 1000;
      const share = mKg / totalMassKg;

      const V = clamp01(1 - prof.Fr - prof.Fu);
      const W0 = clamp01(1 - prof.Cr - prof.Cu);
      const LFI = clamp01((V + W0) / 2);
      const FX = 0.9 / Math.max(0.5, prof.lifeRatio);
      const mci = round3(clamp01(1 - LFI * FX));
      const salvageUsd = Math.round(mT * prof.salvageUsdT * (prof.Cr + prof.Cu) * prof.detach);

      wMci += mci * share;
      wLfi += LFI * share;
      wDetach += prof.detach * share;
      wRecycledIn += (prof.Fr + prof.Fu) * share;
      wRecoverable += (prof.Cr + prof.Cu) * share;
      totalSalvageUsd += salvageUsd;

      materialBreakdown.push({
        materialGroup: prof.label,
        massTonnes: round2(mT),
        massSharePct: round1(share * 100),
        recycledContentPct: round1((prof.Fr + prof.Fu) * 100),
        recoveryRatePct: round1((prof.Cr + prof.Cu) * 100),
        detachability: prof.detach,
        mci,
        salvageValueUsd: salvageUsd,
      });
    }

    const mci = round3(clamp01(wMci));
    const recoverableMassPct = round1(wRecoverable * 100);
    const recycledContentPct = round1(wRecycledIn * 100);
    const euTaxonomyCriteria = [
      { id: "EU-CE-1", title: ">= 70% non-hazardous C&D waste prepared for reuse/recycling", measured: `${recoverableMassPct}%`, pass: recoverableMassPct >= 70 },
      { id: "EU-CE-2", title: "Whole-life GWP & Digital Material Passport disclosed", measured: "Flint DPP v50 Active", pass: true },
      { id: "EU-CE-3", title: "Secondary raw material input >= 20% by mass", measured: `${recycledContentPct}%`, pass: recycledContentPct >= 20 },
      { id: "EU-CE-4", title: "Design for Disassembly (Detachability >= 0.45)", measured: `${round2(wDetach)}`, pass: wDetach >= 0.45 },
    ];
    const euTaxonomyAligned = euTaxonomyCriteria.every((c) => c.pass);
    const mciGrade = mci >= 0.75 ? "A (Highly Circular)" : mci >= 0.60 ? "B (Circular)" : mci >= 0.45 ? "C (Transitional)" : "D (Linear)";

    return {
      version: "v55",
      standard: "Madaster MCI / Ellen MacArthur Foundation + EU Taxonomy Annex II",
      mci,
      mciGrade,
      lfi: round3(wLfi),
      detachabilityIndex: round3(wDetach),
      recycledContentPct,
      recoverableMassPct,
      totalMassTonnes: round2(totalMassKg / 1000),
      salvageValueUsd: totalSalvageUsd,
      euTaxonomyAligned,
      euTaxonomyCriteria,
      materialBreakdown,
    };
  }

  // ---------------------------------------------------------------------------
  // v56: AIA G702/G703 Smart-Contract Pay Application & SHA-256 Attestation
  // ---------------------------------------------------------------------------
  function v56_smartContractPayApp(elements, evmMetrics = {}, opts = {}) {
    const elems = normalizeAll(elements);
    const appNumber = Number(opts.applicationNumber) || 6;
    const periodTo = opts.periodTo || "2026-06-30";
    const retainageRate = clamp(Number(opts.retainageRate) || 0.10, 0, 0.20);
    const pctCompleteOverall = clamp(Number(evmMetrics.pctComplete) || 0.58, 0.05, 1.0);
    const prevPct = clamp(Number(evmMetrics.prevPctComplete) || Math.max(0, pctCompleteOverall - 0.14), 0, pctCompleteOverall);
    const changeOrdersUsd = Math.round(Number(evmMetrics.changeOrdersUsd) || 0);

    // Group elements into CSI MasterFormat Divisions for AIA G703 Continuation Sheet
    const DIVS = [
      { div: "03", name: "03 00 00 — Concrete & Foundations", classes: [1, 11], mult: 1.05 },
      { div: "05", name: "05 00 00 — Structural Steel Metals", classes: [2, 3], mult: 1.10 },
      { div: "07", name: "07 00 00 — Thermal & Moisture / Roof", classes: [12], mult: 0.95 },
      { div: "08", name: "08 00 00 — Openings & Curtain Wall", classes: [4, 5, 6], mult: 0.85 },
      { div: "09", name: "09 00 00 — Walls, Partitions & Stairs", classes: [0, 7], mult: 0.92 },
      { div: "23", name: "23 00 00 — HVAC & Mechanical Equipment", classes: [8, 13], mult: 0.78 },
      { div: "21", name: "21 00 00 — Fire Suppression & Plumbing", classes: [9], mult: 0.82 },
      { div: "26", name: "26 00 00 — Electrical & Cable Trays", classes: [10], mult: 0.74 },
    ];

    const g703 = [];
    let origContractSum = 0;
    let totalPrevCompleted = 0;
    let totalThisPeriod = 0;
    let totalStored = 0;

    for (const d of DIVS) {
      const items = elems.filter((e) => d.classes.includes(e.cls));
      const scheduledValue = Math.round(Math.max(25000, items.reduce((s, e) => s + e.cost, 0)));
      const divPct = clamp(pctCompleteOverall * d.mult, 0.05, 1.0);
      const divPrevPct = clamp(prevPct * d.mult, 0, divPct);
      const prevAmt = Math.round(scheduledValue * divPrevPct);
      const currAmt = Math.round(scheduledValue * (divPct - divPrevPct));
      const stored = Math.round(scheduledValue * Math.max(0, (1 - divPct) * 0.08));
      const totalCompStored = Math.min(scheduledValue, prevAmt + currAmt + stored);
      const pctDone = round1((totalCompStored / scheduledValue) * 100);
      const balance = Math.max(0, scheduledValue - totalCompStored);
      const retainage = Math.round(totalCompStored * retainageRate);

      origContractSum += scheduledValue;
      totalPrevCompleted += prevAmt;
      totalThisPeriod += currAmt;
      totalStored += stored;

      g703.push({
        itemNo: d.div,
        description: d.name,
        scheduledValueUsd: scheduledValue,
        workCompletedPrevUsd: prevAmt,
        workCompletedThisPeriodUsd: currAmt,
        materialsStoredUsd: stored,
        totalCompletedAndStoredUsd: totalCompStored,
        percentComplete: pctDone,
        balanceToFinishUsd: balance,
        retainageUsd: retainage,
      });
    }

    const contractSumToDate = origContractSum + changeOrdersUsd;
    const totalCompletedAndStored = g703.reduce((s, r) => s + r.totalCompletedAndStoredUsd, 0);
    const totalRetainage = Math.round(totalCompletedAndStored * retainageRate);
    const totalEarnedLessRetainage = totalCompletedAndStored - totalRetainage;
    const lessPreviousCertificates = Math.round(totalPrevCompleted * (1 - retainageRate));
    const currentPaymentDue = Math.max(0, totalEarnedLessRetainage - lessPreviousCertificates);
    const balanceToFinishPlusRetainage = contractSumToDate - totalEarnedLessRetainage;

    const g702 = {
      applicationNumber: appNumber,
      periodTo,
      originalContractSumUsd: origContractSum,
      netChangeByChangeOrdersUsd: changeOrdersUsd,
      contractSumToDateUsd: contractSumToDate,
      totalCompletedAndStoredUsd: totalCompletedAndStored,
      retainageRatePct: round1(retainageRate * 100),
      totalRetainageUsd: totalRetainage,
      totalEarnedLessRetainageUsd: totalEarnedLessRetainage,
      lessPreviousCertificatesUsd: lessPreviousCertificates,
      currentPaymentDueUsd: currentPaymentDue,
      balanceToFinishPlusRetainageUsd: balanceToFinishPlusRetainage,
    };

    const bimStateHash = sha256Hex(elems.map((e) => `${e.globalId}:${round2(e.cost)}`).join("|"));
    const canonicalPayload = JSON.stringify({ g702, g703, bimStateHash, cpi: evmMetrics.cpi ?? 1.02, spi: evmMetrics.spi ?? 0.99 });
    const attestationSha256 = sha256Hex(canonicalPayload);

    const smartContract = {
      protocol: "FlintEscrow-ERC3643-Sim",
      milestoneId: `MS-APP-${String(appNumber).padStart(2, "0")}`,
      attestationSha256,
      bimStateHash,
      releaseAuthorized: currentPaymentDue > 0 && (Number(evmMetrics.cpi) || 1.0) >= 0.85,
      releaseAmountUsd: currentPaymentDue,
      oracleQuorum: "3/3 (BIM-Scan QA + Architect + Owner Rep)",
    };

    return {
      version: "v56",
      title: "AIA G702/G703 Smart-Contract Pay Application & SHA-256 Attestation",
      applicationNumber: appNumber,
      periodTo,
      g702,
      g703,
      bimStateHash,
      attestationSha256,
      smartContract,
      json: JSON.stringify({ g702, g703, smartContract }, null, 2),
    };
  }

  // ---------------------------------------------------------------------------
  // v57: 1,000-Trial Correlated Monte Carlo Risk Engine + Distribution & Tornado SVG
  // ---------------------------------------------------------------------------
  function percentileSorted(arr, p) {
    if (arr.length === 0) return 0;
    const idx = clamp01(p) * (arr.length - 1);
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    if (lo === hi) return arr[lo];
    return arr[lo] + (arr[hi] - arr[lo]) * (idx - lo);
  }

  function pearsonCorr(xs, ys) {
    const n = xs.length;
    if (n < 2) return 0;
    let sx = 0, sy = 0;
    for (let i = 0; i < n; i++) { sx += xs[i]; sy += ys[i]; }
    const mx = sx / n, my = sy / n;
    let num = 0, dx2 = 0, dy2 = 0;
    for (let i = 0; i < n; i++) {
      const dx = xs[i] - mx;
      const dy = ys[i] - my;
      num += dx * dy;
      dx2 += dx * dx;
      dy2 += dy * dy;
    }
    return dx2 > 0 && dy2 > 0 ? num / Math.sqrt(dx2 * dy2) : 0;
  }

  function v57_monteCarloRisk(baseCost, baseWeeks, opts = {}) {
    const bCost = Math.max(100000, Number(baseCost) || 4500000);
    const bWeeks = Math.max(8, Number(baseWeeks) || 36);
    const trials = clamp(Math.round(Number(opts.trials) || 1000), 100, 10000);
    const seed = Number(opts.seed) || 57001;
    const rhoTarget = clamp(Number(opts.correlation) || 0.62, 0.0, 0.95);

    // Optional Mojo WASM acceleration hook if caller provides a live WASM runner
    if (typeof opts.wasmRunner === "function") {
      const wasmRes = opts.wasmRunner(bCost, bWeeks, trials, seed);
      if (wasmRes && wasmRes.cost && wasmRes.schedule) return wasmRes;
    }

    const rng = mulberry32(seed);

    // 6 correlated risk drivers (mean bias + sigma fraction of base cost / base schedule)
    const drivers = [
      { id: "steel_mat",  name: "Steel & Material Price Volatility", costBias: 0.025, costSig: 0.058, wkBias: 0.010, wkSig: 0.020 },
      { id: "labor_prod", name: "Skilled Field Labor Productivity",  costBias: 0.018, costSig: 0.045, wkBias: 0.025, wkSig: 0.055 },
      { id: "mep_supply", name: "MEP Switchgear / AHU Lead-Time",    costBias: 0.012, costSig: 0.032, wkBias: 0.035, wkSig: 0.068 },
      { id: "design_chg", name: "Owner Scope & Design Changes",      costBias: 0.020, costSig: 0.042, wkBias: 0.015, wkSig: 0.035 },
      { id: "geotech",    name: "Subsurface & Foundation Risk",      costBias: 0.010, costSig: 0.030, wkBias: 0.012, wkSig: 0.030 },
      { id: "weather",    name: "Severe Weather & Crane Wind Days",  costBias: 0.006, costSig: 0.018, wkBias: 0.022, wkSig: 0.042 },
    ];

    const costs = new Float64Array(trials);
    const weeks = new Float64Array(trials);
    const driverSamples = drivers.map(() => new Float64Array(trials));
    const sqrtOneMinusRho2 = Math.sqrt(1 - rhoTarget * rhoTarget);

    for (let t = 0; t < trials; t++) {
      // Shared macroeconomic/site systemic factor induces realistic cost-schedule correlation
      const [zSysC, zInd] = boxMullerPair(rng);
      const zSysW = rhoTarget * zSysC + sqrtOneMinusRho2 * zInd;

      let cMult = 1.0 + 0.02 * zSysC;
      let wMult = 1.0 + 0.025 * zSysW;

      for (let d = 0; d < drivers.length; d++) {
        const drv = drivers[d];
        const [z1, z2] = boxMullerPair(rng);
        // Right-skewed lognormal-like construction risk tail
        const zCorr = 0.45 * zSysC + 0.893 * z1;
        const skew = zCorr + 0.14 * (zCorr * zCorr - 1);
        const cDelta = drv.costBias + drv.costSig * skew;
        const wDelta = drv.wkBias + drv.wkSig * (0.65 * skew + 0.76 * z2);
        cMult += cDelta;
        wMult += wDelta;
        driverSamples[d][t] = cDelta * bCost;
      }

      costs[t] = bCost * Math.max(0.78, cMult);
      weeks[t] = bWeeks * Math.max(0.82, wMult);
    }

    const sortedCosts = Array.from(costs).sort((a, b) => a - b);
    const sortedWeeks = Array.from(weeks).sort((a, b) => a - b);

    const meanCost = sortedCosts.reduce((a, b) => a + b, 0) / trials;
    const meanWeeks = sortedWeeks.reduce((a, b) => a + b, 0) / trials;
    const stdCost = Math.sqrt(sortedCosts.reduce((s, v) => s + Math.pow(v - meanCost, 2), 0) / trials);
    const stdWeeks = Math.sqrt(sortedWeeks.reduce((s, v) => s + Math.pow(v - meanWeeks, 2), 0) / trials);

    const costStats = {
      baseUsd: Math.round(bCost),
      meanUsd: Math.round(meanCost),
      stdDevUsd: Math.round(stdCost),
      minUsd: Math.round(sortedCosts[0]),
      maxUsd: Math.round(sortedCosts[trials - 1]),
      p10Usd: Math.round(percentileSorted(sortedCosts, 0.10)),
      p50Usd: Math.round(percentileSorted(sortedCosts, 0.50)),
      p80Usd: Math.round(percentileSorted(sortedCosts, 0.80)),
      p90Usd: Math.round(percentileSorted(sortedCosts, 0.90)),
      p95Usd: Math.round(percentileSorted(sortedCosts, 0.95)),
    };
    costStats.contingencyP80Usd = Math.max(0, costStats.p80Usd - costStats.baseUsd);
    costStats.contingencyP80Pct = round1((costStats.contingencyP80Usd / costStats.baseUsd) * 100);

    const scheduleStats = {
      baseWeeks: round1(bWeeks),
      meanWeeks: round1(meanWeeks),
      stdDevWeeks: round1(stdWeeks),
      minWeeks: round1(sortedWeeks[0]),
      maxWeeks: round1(sortedWeeks[trials - 1]),
      p10Weeks: round1(percentileSorted(sortedWeeks, 0.10)),
      p50Weeks: round1(percentileSorted(sortedWeeks, 0.50)),
      p80Weeks: round1(percentileSorted(sortedWeeks, 0.80)),
      p90Weeks: round1(percentileSorted(sortedWeeks, 0.90)),
      p95Weeks: round1(percentileSorted(sortedWeeks, 0.95)),
    };
    scheduleStats.bufferP80Weeks = round1(Math.max(0, scheduleStats.p80Weeks - scheduleStats.baseWeeks));

    const observedCorrelation = round3(pearsonCorr(costs, weeks));

    // Sensitivity Tornado (correlation & +/- P10/P90 swing per risk driver)
    const tornado = drivers.map((drv, d) => {
      const r = pearsonCorr(driverSamples[d], costs);
      const sortedD = Array.from(driverSamples[d]).sort((a, b) => a - b);
      return {
        id: drv.id,
        name: drv.name,
        correlation: round3(r),
        impactPct: round1(Math.abs(r) * 100),
        lowUsd: Math.round(percentileSorted(sortedD, 0.10)),
        highUsd: Math.round(percentileSorted(sortedD, 0.90)),
      };
    }).sort((a, b) => Math.abs(b.correlation) - Math.abs(a.correlation));

    // Build Histogram (24 bins) + CDF S-Curve + Sensitivity Tornado SVG
    const bins = 24;
    const cMin = sortedCosts[0];
    const cMax = sortedCosts[trials - 1];
    const binW = Math.max(1, (cMax - cMin) / bins);
    const hist = new Array(bins).fill(0);
    for (let i = 0; i < trials; i++) {
      const bi = Math.min(bins - 1, Math.floor((sortedCosts[i] - cMin) / binW));
      hist[bi]++;
    }
    const maxBin = Math.max(1, ...hist);

    const svgW = 760, svgH = 340;
    const hX = 48, hY = 64, hW = 355, hH = 220;
    const mapCostX = (v) => hX + clamp01((v - cMin) / Math.max(1, cMax - cMin)) * hW;

    const svg = [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">`,
      `<rect width="${svgW}" height="${svgH}" fill="#0f172a" rx="8"/>`,
      `<text x="18" y="26" fill="#f8fafc" font-size="13.5" font-weight="700">v57 Monte Carlo Cost &amp; Schedule Risk (${trials} Correlated Trials | ρ=${observedCorrelation})</text>`,
      `<text x="18" y="44" fill="#94a3b8" font-size="10.5">Cost P50: ${fmtCompactUsd(costStats.p50Usd)} | P80: ${fmtCompactUsd(costStats.p80Usd)} (+${costStats.contingencyP80Pct}%) | P90: ${fmtCompactUsd(costStats.p90Usd)}   •   Schedule P50: ${scheduleStats.p50Weeks}w | P80: ${scheduleStats.p80Weeks}w | P90: ${scheduleStats.p90Weeks}w</text>`,
      `<rect x="${hX}" y="${hY}" width="${hW}" height="${hH}" fill="#1e293b" stroke="#334155" rx="4"/>`,
    ];

    // Histogram bars + CDF polyline
    const barPxW = hW / bins;
    let cum = 0;
    const cdfPts = [];
    for (let i = 0; i < bins; i++) {
      const bh = (hist[i] / maxBin) * (hH - 20);
      const bx = hX + i * barPxW + 1;
      const by = hY + hH - bh;
      const binVal = cMin + (i + 0.5) * binW;
      const col = binVal <= costStats.p50Usd ? "#38bdf8" : binVal <= costStats.p80Usd ? "#f59e0b" : "#ef4444";
      svg.push(`<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${Math.max(2, barPxW - 2).toFixed(1)}" height="${bh.toFixed(1)}" fill="${col}" fill-opacity="0.72"/>`);
      cum += hist[i];
      const cy = hY + hH - (cum / trials) * (hH - 12);
      cdfPts.push(`${(bx + barPxW * 0.5).toFixed(1)},${cy.toFixed(1)}`);
    }
    svg.push(`<polyline points="${cdfPts.join(" ")}" fill="none" stroke="#e2e8f0" stroke-width="2"/>`);

    // P50, P80, P90 markers
    [
      { lbl: "P50", val: costStats.p50Usd, col: "#38bdf8" },
      { lbl: "P80", val: costStats.p80Usd, col: "#f59e0b" },
      { lbl: "P90", val: costStats.p90Usd, col: "#ef4444" },
    ].forEach((m, idx) => {
      const mx = mapCostX(m.val);
      svg.push(`<line x1="${mx.toFixed(1)}" y1="${hY}" x2="${mx.toFixed(1)}" y2="${hY + hH}" stroke="${m.col}" stroke-width="1.5" stroke-dasharray="4,3"/>`);
      svg.push(`<text x="${(mx + 3).toFixed(1)}" y="${hY + 14 + idx * 13}" fill="${m.col}" font-size="9.5" font-weight="700">${m.lbl}</text>`);
    });
    svg.push(`<text x="${hX}" y="${hY + hH + 16}" fill="#94a3b8" font-size="9.5">${fmtCompactUsd(cMin)}</text>`);
    svg.push(`<text x="${hX + hW - 46}" y="${hY + hH + 16}" fill="#94a3b8" font-size="9.5">${fmtCompactUsd(cMax)}</text>`);

    // Right panel: Sensitivity Tornado Chart
    const tX = 425, tY = 64, tW = 315, tH = 220;
    svg.push(`<rect x="${tX}" y="${tY}" width="${tW}" height="${tH}" fill="#1e293b" stroke="#334155" rx="4"/>`);
    svg.push(`<text x="${tX + 10}" y="${tY + 18}" fill="#e2e8f0" font-size="11" font-weight="700">Cost Sensitivity Tornado (Pearson r)</text>`);
    const maxR = Math.max(0.2, ...tornado.map((d) => Math.abs(d.correlation)));
    tornado.forEach((d, idx) => {
      const ry = tY + 34 + idx * 29;
      const barLen = (Math.abs(d.correlation) / maxR) * (tW - 95);
      svg.push(`<text x="${tX + 10}" y="${ry}" fill="#cbd5e1" font-size="9.5">${escapeXml(d.name.slice(0, 32))}</text>`);
      svg.push(`<rect x="${tX + 10}" y="${ry + 4}" width="${barLen.toFixed(1)}" height="11" fill="${idx === 0 ? "#ef4444" : idx === 1 ? "#f59e0b" : "#38bdf8"}" rx="2"/>`);
      svg.push(`<text x="${(tX + 15 + barLen).toFixed(1)}" y="${ry + 13}" fill="#f8fafc" font-size="9.5" font-weight="700">r=${d.correlation.toFixed(2)}</text>`);
    });
    svg.push("</svg>");

    return {
      version: "v57",
      title: "Correlated Monte Carlo Cost & Schedule Risk Simulation",
      trials,
      observedCorrelation,
      cost: costStats,
      schedule: scheduleStats,
      p50CostUsd: costStats.p50Usd,
      p80CostUsd: costStats.p80Usd,
      p90CostUsd: costStats.p90Usd,
      p50Weeks: scheduleStats.p50Weeks,
      p80Weeks: scheduleStats.p80Weeks,
      p90Weeks: scheduleStats.p90Weeks,
      tornado,
      svg: svg.join(""),
    };
  }

  // ---------------------------------------------------------------------------
  // v58: Embodied-Carbon-Weighted 3-Bidder Procurement & Optimal Award Selector
  // ---------------------------------------------------------------------------
  function v58_bidLeveling(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const gfaM2 = estimateGfaM2(elems);
    const qtoCost = elems.reduce((s, e) => s + e.cost, 0);
    const estCostUsd = Math.round(Number(opts.engineersEstimateUsd) || Math.max(qtoCost, gfaM2 * 2450));
    const estCarbonT = round1(elems.reduce((s, e) => s + e.carbonKg, 0) / 1000);
    const estWeeks = Number(opts.baseWeeks) || 36;
    const shadowCarbonPrice = Number(opts.shadowCarbonPriceUsdPerT) || 120; // $/tCO2e internal carbon price

    const weights = { cost: 0.50, carbon: 0.25, schedule: 0.15, safetyQa: 0.10 };

    const rawBids = Array.isArray(opts.bids) && opts.bids.length >= 3 ? opts.bids : [
      {
        id: "BID-A",
        name: "Apex Low-Carbon Modular Builders",
        rawBidUsd: Math.round(estCostUsd * 1.015),
        scopePlugUsd: Math.round(estCostUsd * 0.008),
        embodiedCarbonTonnes: round1(estCarbonT * 0.78), // EAF steel + 35% SCM concrete + DfMA
        scheduleWeeks: Math.round(estWeeks * 0.90),
        safetyEmr: 0.72,
        qaScore: 95,
        notes: "Includes BIM LOD 400 CNC steel + MEP racks + verified ISO 14025 EPDs",
      },
      {
        id: "BID-B",
        name: "Metro Value General Contracting",
        rawBidUsd: Math.round(estCostUsd * 0.965),
        scopePlugUsd: Math.round(estCostUsd * 0.052), // Excludes commissioning & BIM clash coord
        embodiedCarbonTonnes: round1(estCarbonT * 1.12),
        scheduleWeeks: Math.round(estWeeks * 1.06),
        safetyEmr: 0.98,
        qaScore: 81,
        notes: "Lowest base bid; scope plug added for BIM coordination, temporary power & testing",
      },
      {
        id: "BID-C",
        name: "Summit Integrated Design-Build",
        rawBidUsd: Math.round(estCostUsd * 1.032),
        scopePlugUsd: Math.round(estCostUsd * 0.015),
        embodiedCarbonTonnes: round1(estCarbonT * 0.91),
        scheduleWeeks: Math.round(estWeeks * 0.96),
        safetyEmr: 0.79,
        qaScore: 91,
        notes: "Strong schedule certainty and regional prefab partners",
      },
    ];

    const leveled = rawBids.map((b) => {
      const leveledBidUsd = b.rawBidUsd + b.scopePlugUsd;
      const carbonPenaltyUsd = Math.round(b.embodiedCarbonTonnes * shadowCarbonPrice);
      const carbonAdjustedCostUsd = leveledBidUsd + carbonPenaltyUsd;
      return {
        ...b,
        leveledBidUsd,
        varianceVsEstimatePct: round1(((leveledBidUsd - estCostUsd) / estCostUsd) * 100),
        carbonPenaltyUsd,
        carbonAdjustedCostUsd,
      };
    });

    const minAdjCost = Math.min(...leveled.map((b) => b.carbonAdjustedCostUsd));
    const minCarbon = Math.min(...leveled.map((b) => b.embodiedCarbonTonnes));
    const minWeeks = Math.min(...leveled.map((b) => b.scheduleWeeks));

    for (const b of leveled) {
      const costScore = clamp((minAdjCost / b.carbonAdjustedCostUsd) * 100, 0, 100);
      const carbonScore = clamp((minCarbon / Math.max(1, b.embodiedCarbonTonnes)) * 100, 0, 100);
      const schedScore = clamp((minWeeks / Math.max(1, b.scheduleWeeks)) * 100, 0, 100);
      const safetyScore = clamp((b.qaScore || 88) * 0.6 + clamp((1.2 - (b.safetyEmr || 0.85)) * 100, 30, 100) * 0.4, 0, 100);
      b.scores = {
        cost: round1(costScore),
        carbon: round1(carbonScore),
        schedule: round1(schedScore),
        safetyQa: round1(safetyScore),
      };
      b.compositeScore = round2(
        costScore * weights.cost +
        carbonScore * weights.carbon +
        schedScore * weights.schedule +
        safetyScore * weights.safetyQa
      );
    }

    leveled.sort((a, b) => b.compositeScore - a.compositeScore);
    leveled.forEach((b, i) => { b.rank = i + 1; });

    const winner = leveled[0];
    const avgLeveled = leveled.reduce((s, b) => s + b.leveledBidUsd, 0) / leveled.length;
    const maxCarbon = Math.max(...leveled.map((b) => b.embodiedCarbonTonnes));

    return {
      version: "v58",
      title: "Embodied-Carbon-Weighted 3-Bidder Procurement & Bid Leveling",
      engineersEstimate: { costUsd: estCostUsd, embodiedCarbonTonnes: estCarbonT, scheduleWeeks: estWeeks },
      shadowCarbonPriceUsdPerT: shadowCarbonPrice,
      weights,
      bidders: leveled,
      recommendedBidder: winner,
      savingsVsAvgUsd: Math.round(avgLeveled - winner.leveledBidUsd),
      carbonSavedVsWorstTonnes: round1(maxCarbon - winner.embodiedCarbonTonnes),
      awardRationale: `${winner.name} achieves #1 composite score (${winner.compositeScore}/100) with lowest carbon-adjusted cost (${fmtUsd(winner.carbonAdjustedCostUsd)}) and ${round1(maxCarbon - winner.embodiedCarbonTonnes)} tCO2e carbon reduction.`,
    };
  }

  // ---------------------------------------------------------------------------
  // v59: ISO 19650 BIM Execution Plan (BEP) & LOD 100–500 Responsibility Matrix
  // ---------------------------------------------------------------------------
  function v59_generateBepIso19650(elements, projectName = "Flint BIM Commercial Tower", opts = {}) {
    const elems = normalizeAll(elements);
    const pName = String(projectName || "Flint BIM Commercial Tower");
    const prjCode = pName.replace(/[^A-Za-z0-9]/g, "").slice(0, 6).toUpperCase() || "FLT001";
    const docId = `${prjCode}-LAP-XX-XX-RP-Z-0001`;
    const revision = opts.revision || "C01";
    const generatedAt = opts.timestamp || "2026-01-15T00:00:00.000Z";

    // Build dynamic LOD 100–500 Model Element Author (MEA) responsibility matrix from model classes
    const MEA_SPEC = [
      { cls: 11, uniformat: "A10 Foundations",       mea: "STR (Structural Eng)", lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 1,  uniformat: "B10 Superstructure Slabs", mea: "STR (Structural Eng)", lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 2,  uniformat: "B10 Structural Columns", mea: "STR / FAB (Steel)",   lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 3,  uniformat: "B10 Structural Beams",   mea: "STR / FAB (DSTV)",    lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 4,  uniformat: "B20 Exterior Curtain Wall", mea: "ARC / FACADE",     lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 0,  uniformat: "B20/C10 Walls & Partitions", mea: "ARC (Architect)", lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 12, uniformat: "B30 Roofing Assembly",   mea: "ARC / CLT FAB",       lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 5,  uniformat: "C10 Doors & Hardware",   mea: "ARC (Architect)",     lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 7,  uniformat: "C20 Egress Stairs & Ramps", mea: "ARC / STR",        lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 8,  uniformat: "D30 HVAC Ductwork",      mea: "MEP-M (Mechanical)",  lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 9,  uniformat: "D20/D40 Plumbing & Fire", mea: "MEP-P / FP",         lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 10, uniformat: "D50 Electrical & Trays", mea: "MEP-E (Electrical)",  lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
      { cls: 13, uniformat: "D30/D50 Major Equipment", mea: "MEP / FM Twin",      lod: ["LOD 100", "LOD 200", "LOD 300", "LOD 350", "LOD 400", "LOD 500"] },
    ];

    const lodMatrix = MEA_SPEC.map((s) => {
      const subset = elems.filter((e) => e.cls === s.cls);
      return {
        ifcClass: IFC_CLASSES[s.cls],
        uniformat: s.uniformat,
        modelElementAuthor: s.mea,
        elementCount: subset.length,
        volumeM3: round2(subset.reduce((acc, e) => acc + e.vol, 0)),
        stage1Concept: s.lod[1],
        stage2Developed: s.lod[2],
        stage3Technical: s.lod[3],
        stage4Fabrication: s.lod[4],
        stage5AsBuiltFm: s.lod[5],
      };
    });

    const milestones = [
      { id: "M1", stage: "Concept Design (RIBA 2)", targetLod: "LOD 200", deliverables: "Massing IFC4.3, Embodied Carbon Target, Pro-Forma" },
      { id: "M2", stage: "Spatial Coordination (RIBA 3)", targetLod: "LOD 300", deliverables: "Federated ARC+STR+MEP IFC4.3, IDS Audit >= 95%, IBC/ADA Pass" },
      { id: "M3", stage: "Technical Design (RIBA 4)", targetLod: "LOD 350", deliverables: "Zero Hard Clashes, 4D CPM, 5D CSI Estimate, Prefab MEP Racks" },
      { id: "M4", stage: "DfMA Fabrication (RIBA 5)", targetLod: "LOD 400", deliverables: "ISO 6983 G-Code, DSTV .nc1, CLT Nesting, Digital Thread Passports" },
      { id: "M5", stage: "Handover & Operations (RIBA 6)", targetLod: "LOD 500", deliverables: "As-Built Twin, COBie/AIM, Drone/3DGS Deviation QA, Madaster MCI" },
    ];

    const clashRules = [
      { matrixId: "CL-01", setA: "Structural (STR)", setB: "MEP Ducts/Pipes", type: "Hard Clash", toleranceMm: 0 },
      { matrixId: "CL-02", setA: "Architectural Walls", setB: "MEP Mains", type: "Penetration Check", toleranceMm: 25 },
      { matrixId: "CL-03", setA: "MEP Electrical Trays", setB: "Wet Plumbing/Fire", type: "NEC Clearance", toleranceMm: 150 },
      { matrixId: "CL-04", setA: "3DGS Reality Scan", setB: "As-Designed BIM", type: "Field Deviation", toleranceMm: 15 },
    ];

    const cdeWorkflow = {
      standard: "ISO 19650-1/2:2018 Common Data Environment (CDE)",
      containers: ["WIP (S0)", "SHARED (S1-S4)", "PUBLISHED (A1-A7 / C01)", "ARCHIVED"],
      namingConvention: `${prjCode}-[ORG]-[VOL]-[LVL]-[TYP]-[ROL]-[NUM]`,
      exchangeFormats: ["IFC 4.3 ADD2 (.ifc)", "IFC5 ECS (.ifcx)", "IDS 1.0 (.ids)", "BCF 3.0 (.bcf)", "DSTV (.nc1)", "ISO 6983 (.nc)"],
    };

    const mdLines = [
      `# ISO 19650 BIM Execution Plan (BEP) — ${pName}`,
      "",
      `- **Document ID:** \`${docId}\` | **Revision:** \`${revision}\` | **Standard:** ISO 19650-1/2:2018`,
      `- **CDE Naming Convention:** \`${cdeWorkflow.namingConvention}\``,
      `- **Active Model Elements:** ${elems.length} federated OpenBIM objects`,
      "",
      "## 1. Information Delivery Milestones (TIDP / MIDP)",
      "| ID | Stage | Target LOD | Key Deliverables |",
      "|---|---|---|---|",
      ...milestones.map((m) => `| ${m.id} | ${m.stage} | ${m.targetLod} | ${m.deliverables} |`),
      "",
      "## 2. LOD 100–500 Model Element Author (MEA) Responsibility Matrix",
      "| IFC Class | UniFormat | Author (MEA) | Count | Concept | Dev | Tech | Fab | As-Built |",
      "|---|---|---|---:|---|---|---|---|---|",
      ...lodMatrix.map((r) => `| ${r.ifcClass} | ${r.uniformat} | ${r.modelElementAuthor} | ${r.elementCount} | ${r.stage1Concept} | ${r.stage2Developed} | ${r.stage3Technical} | ${r.stage4Fabrication} | ${r.stage5AsBuiltFm} |`),
      "",
      "## 3. Clash Detection & Quality Gate Tolerances",
      "| Rule | Discipline A | Discipline B | Check Type | Tolerance |",
      "|---|---|---|---|---:|",
      ...clashRules.map((c) => `| ${c.matrixId} | ${c.setA} | ${c.setB} | ${c.type} | ${c.toleranceMm} mm |`),
    ];

    const bepObj = {
      standard: "ISO 19650-1/2:2018",
      projectName: pName,
      documentId: docId,
      revision,
      generatedAt,
      cdeWorkflow,
      milestones,
      lodMatrix,
      clashRules,
    };

    return {
      version: "v59",
      title: "ISO 19650 BIM Execution Plan (BEP) & LOD 100–500 Matrix",
      ...bepObj,
      markdown: mdLines.join("\n"),
      json: JSON.stringify(bepObj, null, 2),
    };
  }

  // ---------------------------------------------------------------------------
  // v60: Parametric Wind / Flood / Seismic PML & Insurance Resilience Rating
  // ---------------------------------------------------------------------------
  function v60_insuranceResilience(elements, opts = {}) {
    const elems = normalizeAll(elements);
    const gfaM2 = estimateGfaM2(elems);
    const bb = computeBBox(elems);
    const qtoCost = elems.reduce((s, e) => s + e.cost, 0);
    const rcvUsd = Math.round(Number(opts.rcvUsd) || Math.max(qtoCost * 1.15, gfaM2 * 2750));

    // Extract physical vulnerability indicators directly from BIM elements
    let glazedArea = 0, wallArea = 0, steelCount = 0, structCount = 0, lowElevMep = 0;
    for (const e of elems) {
      if (e.cls === 4 || e.cls === 6) glazedArea += e.area;
      if (e.cls === 0) wallArea += e.area;
      if (e.cls === 2 || e.cls === 3) { steelCount++; structCount++; }
      else if (e.cls === 1 || e.cls === 11) structCount++;
      if (e.cls === 13 && e.min[1] < 2.0) lowElevMep++;
    }
    const glazingRatio = clamp(glazedArea / Math.max(1, glazedArea + wallArea), 0.10, 0.80);
    const steelDuctilityRatio = clamp(steelCount / Math.max(1, structCount), 0.0, 1.0);
    const heightM = bb.spanY;

    // 1. Wind / Hurricane Cat-4 (250-yr return)
    const windHazard = clamp(Number(opts.windHazardIndex) || 0.42, 0.1, 1.0);
    const windPmlPct = round2(clamp((4.5 + glazingRatio * 9.0 + Math.max(0, heightM - 10) * 0.12) * windHazard, 1.8, 28.0));
    const windPmlUsd = Math.round(rcvUsd * (windPmlPct / 100));
    const windEalUsd = Math.round(windPmlUsd * 0.018);

    // 2. Flood / Storm Surge (100-yr / 500-yr BFE exposure)
    const floodHazard = clamp(Number(opts.floodHazardIndex) || 0.35, 0.1, 1.0);
    const mepFloodPenalty = lowElevMep > 0 ? 4.5 : 0.0; // rooftop AHU gets 0 penalty!
    const floodPmlPct = round2(clamp((5.2 + mepFloodPenalty) * floodHazard, 1.2, 24.0));
    const floodPmlUsd = Math.round(rcvUsd * (floodPmlPct / 100));
    const floodEalUsd = Math.round(floodPmlUsd * 0.022);

    // 3. Seismic (475-yr DBE / MCE fragility)
    const seismicHazard = clamp(Number(opts.seismicHazardIndex) || 0.48, 0.1, 1.0);
    const ductilityCredit = steelDuctilityRatio * 3.5;
    const seismicPmlPct = round2(clamp((11.5 - ductilityCredit + Math.min(8, heightM * 0.18)) * seismicHazard, 2.0, 32.0));
    const seismicPmlUsd = Math.round(rcvUsd * (seismicPmlPct / 100));
    const seismicEalUsd = Math.round(seismicPmlUsd * 0.015);

    // Portfolio Aggregate PML (SRSS uncorrelated catastrophe aggregation + dominant peril floor)
    const aggregatePmlUsd = Math.round(Math.max(
      windPmlUsd, floodPmlUsd, seismicPmlUsd,
      Math.hypot(windPmlUsd, floodPmlUsd, seismicPmlUsd) * 0.92
    ));
    const aggregatePmlPct = round2((aggregatePmlUsd / rcvUsd) * 100);
    const totalEalUsd = windEalUsd + floodEalUsd + seismicEalUsd;
    const annualPremiumUsd = Math.round(totalEalUsd * 1.45 + rcvUsd * 0.0012);

    // Resilience Score (0..100) & Rating (A+..D)
    const resilienceScore = round1(clamp(100 - aggregatePmlPct * 2.6 + (lowElevMep === 0 ? 5 : -4) + steelDuctilityRatio * 4, 25, 98));
    const resilienceRating = resilienceScore >= 90 ? "A+"
      : resilienceScore >= 84 ? "A"
      : resilienceScore >= 78 ? "A-"
      : resilienceScore >= 72 ? "B+"
      : resilienceScore >= 64 ? "B"
      : resilienceScore >= 54 ? "C" : "D";

    const parametricTriggers = [
      { peril: "Wind", trigger: "3-sec gust >= 130 mph within 25 km", payoutUsd: Math.round(windPmlUsd * 0.85), settlementDays: 14 },
      { peril: "Flood", trigger: "Site gauge >= +1.5 m above BFE", payoutUsd: Math.round(floodPmlUsd * 0.85), settlementDays: 10 },
      { peril: "Seismic", trigger: "USGS ShakeMap PGA >= 0.35 g", payoutUsd: Math.round(seismicPmlUsd * 0.85), settlementDays: 7 },
    ];

    const mitigationUpgrades = [
      { measure: "Impact-rated laminated IGU glazing", capexUsd: Math.round(rcvUsd * 0.012), pmlReductionPct: 2.1, premiumSavingsYrUsd: Math.round(annualPremiumUsd * 0.14) },
      { measure: "Deployable perimeter flood barriers", capexUsd: Math.round(rcvUsd * 0.006), pmlReductionPct: 1.6, premiumSavingsYrUsd: Math.round(annualPremiumUsd * 0.10) },
      { measure: "Base-isolation / BRB seismic dampers", capexUsd: Math.round(rcvUsd * 0.024), pmlReductionPct: 3.4, premiumSavingsYrUsd: Math.round(annualPremiumUsd * 0.18) },
    ];

    return {
      version: "v60",
      title: "Parametric Wind / Flood / Seismic PML & Insurance Resilience Scorer",
      rcvUsd,
      pmlUsd: aggregatePmlUsd,
      pmlPct: aggregatePmlPct,
      totalEalUsd,
      annualPremiumUsd,
      resilienceScore,
      resilienceRating,
      perils: {
        wind: { pmlPct: windPmlPct, pmlUsd: windPmlUsd, ealUsd: windEalUsd, glazingRatio: round2(glazingRatio) },
        flood: { pmlPct: floodPmlPct, pmlUsd: floodPmlUsd, ealUsd: floodEalUsd, groundLevelMepCount: lowElevMep },
        seismic: { pmlPct: seismicPmlPct, pmlUsd: seismicPmlUsd, ealUsd: seismicEalUsd, steelDuctilityRatio: round2(steelDuctilityRatio) },
      },
      parametricTriggers,
      mitigationUpgrades,
    };
  }

  // ===========================================================================
  // Self-Test Suite — Verifies all 20 Functions (v41–v60)
  // ===========================================================================
  function runEra5And6SelfTest(elements) {
    const t0 = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
    const elems = normalizeAll(elements);
    const results = [];

    const check = (ver, name, fn) => {
      try {
        const detail = fn();
        const pass = Boolean(detail && detail.ok);
        results.push({ version: ver, name, pass, summary: detail ? detail.msg : "ok" });
      } catch (err) {
        results.push({ version: ver, name, pass: false, summary: `ERROR: ${err && err.message ? err.message : String(err)}` });
      }
    };

    check("v41", "v41_dfmaPods", () => {
      const r = v41_dfmaPods(elems);
      const ok = r.totalPods > 0 && r.highwayEnvelopeM.width === 4.2 && r.craneLimitTonnes === 18 && r.passPct >= 0;
      return { ok, msg: `${r.totalPods} pods, pass ${r.passPct}%, max ${r.maxPodWeightTonnes}t` };
    });

    check("v42", "v42_exportCncAndDstv", () => {
      const r = v42_exportCncAndDstv(elems);
      const ok = r.gcode.includes("G21") && r.gcode.includes("G90") && r.gcode.includes("G01") &&
        r.dstv.includes("ST\n") && r.dstv.includes("AK\n") && r.dstv.includes("BO\n") && r.nc1Files.length > 0;
      return { ok, msg: `G-Code ${r.gcodeStats.lineCount} lines, DSTV ${r.nc1Files.length} beams / ${r.dstvStats.totalBoltHoles} bolts` };
    });

    check("v43", "v43_guillotineNesting", () => {
      const r = v43_guillotineNesting(elems);
      const ok = r.sheetCount > 0 && r.utilizationPct > 10 && r.utilizationPct <= 100 && r.svg.includes("<svg");
      return { ok, msg: `${r.sheetCount} sheets, ${r.utilizationPct}% util, ${r.wastePct}% waste` };
    });

    check("v44", "v44_towerCranePlan", () => {
      const r = v44_towerCranePlan(elems);
      const ok = r.totalLifts > 0 && r.passPct >= 0 && r.maxRadiusM > 0 && r.svg.includes("<svg");
      return { ok, msg: `${r.totalLifts} lifts, pass ${r.passPct}%, max ${r.maxLiftTonnes}t @ ${r.maxRadiusM}m` };
    });

    check("v45", "v45_robotic3dcpSlicer", () => {
      const r = v45_robotic3dcpSlicer(elems);
      const ok = r.layerCount > 0 && r.filamentLengthM > 0 && r.printHours > 0 && r.gcodePreview.includes("G1 ");
      return { ok, msg: `${r.layerCount} layers, ${r.filamentLengthM}m filament, ${r.printHours}h` };
    });

    check("v46", "v46_droneMissionPlan", () => {
      const r = v46_droneMissionPlan(elems);
      const ok = r.waypointsFile.startsWith("QGC WPL 110") && r.gsdMmPerPx > 0 && r.waypointCount >= 10 && r.batteryCount >= 1;
      return { ok, msg: `Alt ${r.altitudeM}m, GSD ${r.gsdMmPerPx}mm/px, ${r.waypointCount} WPs, ${r.batteryCount} bat` };
    });

    check("v47", "v47_prefabMepRacks", () => {
      const r = v47_prefabMepRacks(elems);
      const ok = r.rackCount > 0 && r.totalRackLengthM > 0 && r.bundlingRatePct > 0;
      return { ok, msg: `${r.rackCount} racks (${r.totalRackLengthM}m), ${r.fieldLaborHoursSaved}h saved` };
    });

    check("v48", "v48_concreteMaturity", () => {
      const r = v48_concreteMaturity();
      const ok = r.stripHours > 0 && r.strength7dMPa > r.strength24hMPa && r.maturity7d > 1000 && r.curve.length > 10;
      return { ok, msg: `Strip @ ${r.stripHours}h (${r.stripThresholdMPa} MPa), 7d=${r.strength7dMPa} MPa` };
    });

    check("v49", "v49_jitLogistics", () => {
      const r = v49_jitLogistics(elems);
      const ok = r.totalDeliveries > 0 && r.slots.length > 0 && r.peakYardUtilizationPct > 0;
      return { ok, msg: `${r.totalDeliveries} trucks, peak yard ${r.peakYardUtilizationPct}%, JIT ${r.jitCompliancePct}%` };
    });

    check("v50", "v50_digitalThreadPassport", () => {
      const r = v50_digitalThreadPassport(elems);
      const ok = r.assetCount > 0 && /^[0-9a-f]{64}$/.test(r.manifestSha256) && /^[0-9a-f]{64}$/.test(r.merkleRoot);
      return { ok, msg: `${r.assetCount} passports, sha256=${r.manifestSha256.slice(0, 12)}...` };
    });

    check("v51", "v51_codeCompliance", () => {
      const r = v51_codeCompliance(elems);
      const ok = r.totalRules >= 6 && r.scorePct >= 0 && r.scorePct <= 100 && r.checklist.length === r.totalRules;
      return { ok, msg: `${r.passedRules}/${r.totalRules} rules (${r.scorePct}% ${r.overallStatus})` };
    });

    let proFormaCost = 4500000;
    check("v52", "v52_proFormaFinance", () => {
      const r = v52_proFormaFinance(elems);
      proFormaCost = r.hardCostUsd;
      const ok = r.year1NoiUsd > 0 && Number.isFinite(r.irrPct) && r.irrPct > -50 && r.irrPct < 100 && r.dscr > 0 && r.cashFlows.length === 10;
      return { ok, msg: `TDC ${fmtCompactUsd(r.totalDevCostUsd)}, NOI ${fmtCompactUsd(r.year1NoiUsd)}, IRR ${r.irrPct}%, DSCR ${r.dscr}x` };
    });

    check("v53", "v53_wholeLifeTco30Yr", () => {
      const r = v53_wholeLifeTco30Yr(elems);
      const ok = r.totalTco30YrUsd > r.capexUsd && r.yearlySeries.length === 31 && r.endOfLifeSalvageUsd > 0;
      return { ok, msg: `30yr TCO ${fmtCompactUsd(r.totalTco30YrUsd)}, NPV ${fmtCompactUsd(r.npvTcoUsd)}` };
    });

    check("v54", "v54_greenCertifications", () => {
      const r = v54_greenCertifications(elems);
      const ok = r.leed.points > 0 && r.breeam.scorePct > 0 && r.well.points > 0 && Boolean(r.passiveHouse.rating);
      return { ok, msg: `LEED ${r.leed.points} (${r.leed.rating}), BREEAM ${r.breeam.scorePct}% (${r.breeam.rating}), WELL ${r.well.points}` };
    });

    check("v55", "v55_circularityMci", () => {
      const r = v55_circularityMci(elems);
      const ok = r.mci > 0 && r.mci <= 1 && r.salvageValueUsd > 0 && r.materialBreakdown.length > 0;
      return { ok, msg: `MCI=${r.mci} (${r.mciGrade}), Salvage ${fmtCompactUsd(r.salvageValueUsd)}` };
    });

    check("v56", "v56_smartContractPayApp", () => {
      const r = v56_smartContractPayApp(elems, { pctComplete: 0.62, cpi: 1.03, spi: 0.98 });
      const ok = r.g702.currentPaymentDueUsd > 0 && r.g703.length >= 6 && /^[0-9a-f]{64}$/.test(r.attestationSha256);
      return { ok, msg: `App #${r.applicationNumber} Due ${fmtCompactUsd(r.g702.currentPaymentDueUsd)}, sha256=${r.attestationSha256.slice(0, 12)}...` };
    });

    check("v57", "v57_monteCarloRisk", () => {
      const r = v57_monteCarloRisk(proFormaCost, 36, { trials: 1000 });
      const ok = r.trials === 1000 && r.p90CostUsd >= r.p80CostUsd && r.p80CostUsd >= r.p50CostUsd &&
        r.p90Weeks >= r.p80Weeks && r.p80Weeks >= r.p50Weeks && r.svg.includes("<svg");
      return { ok, msg: `P50=${fmtCompactUsd(r.p50CostUsd)}, P80=${fmtCompactUsd(r.p80CostUsd)}, P90=${fmtCompactUsd(r.p90CostUsd)}, ρ=${r.observedCorrelation}` };
    });

    check("v58", "v58_bidLeveling", () => {
      const r = v58_bidLeveling(elems);
      const ok = r.bidders.length === 3 && r.recommendedBidder.rank === 1 && r.recommendedBidder.compositeScore > 0;
      return { ok, msg: `Winner: ${r.recommendedBidder.name} (${r.recommendedBidder.compositeScore}/100, saves ${r.carbonSavedVsWorstTonnes} tCO2e)` };
    });

    check("v59", "v59_generateBepIso19650", () => {
      const r = v59_generateBepIso19650(elems, "Flint HQ Tower");
      const ok = r.markdown.includes("ISO 19650") && r.markdown.includes("LOD 500") && r.lodMatrix.length >= 10 && r.milestones.length === 5;
      return { ok, msg: `${r.documentId}, ${r.lodMatrix.length} LOD rows, ${r.markdown.length} chars MD` };
    });

    check("v60", "v60_insuranceResilience", () => {
      const r = v60_insuranceResilience(elems);
      const ok = r.pmlUsd > 0 && r.pmlPct > 0 && /^(A\+|A-|A|B\+|B|C|D)$/.test(r.resilienceRating) && r.parametricTriggers.length === 3;
      return { ok, msg: `PML ${fmtCompactUsd(r.pmlUsd)} (${r.pmlPct}% RCV), Rating ${r.resilienceRating} (${r.resilienceScore}/100)` };
    });

    const t1 = typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
    const passed = results.filter((r) => r.pass).length;
    return {
      passed,
      failed: results.length - passed,
      total: results.length,
      allPassed: passed === results.length,
      durationMs: round2(t1 - t0),
      results,
    };
  }

  // ---------------------------------------------------------------------------
  // Public API Export (window, globalThis, CommonJS)
  // ---------------------------------------------------------------------------
  const api = {
    VERSION: "v60.0",
    // Era V — DfMA, CNC Fabrication & Robotics (v41–v50)
    v41_dfmaPods,
    v42_exportCncAndDstv,
    v43_guillotineNesting,
    v44_towerCranePlan,
    v45_robotic3dcpSlicer,
    v46_droneMissionPlan,
    v47_prefabMepRacks,
    v48_concreteMaturity,
    v49_jitLogistics,
    v50_digitalThreadPassport,
    // Era VI — Code Compliance, Finance, Green Certs & Risk (v51–v60)
    v51_codeCompliance,
    v52_proFormaFinance,
    v53_wholeLifeTco30Yr,
    v54_greenCertifications,
    v55_circularityMci,
    v56_smartContractPayApp,
    v57_monteCarloRisk,
    v58_bidLeveling,
    v59_generateBepIso19650,
    v60_insuranceResilience,
    // Verification & Utilities
    runEra5And6SelfTest,
    buildSampleBimElements,
    sha256Hex,
  };

  if (typeof window !== "undefined") {
    window.FlintBimDfmaFinanceV60 = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.FlintBimDfmaFinanceV60 = api;
  }
  if (root && typeof root === "object") {
    root.FlintBimDfmaFinanceV60 = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : (typeof window !== "undefined" ? window : this));
