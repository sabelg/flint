/*
 * Flint BIM Studio — Browser-Local OpenBIM Parser & Exporter (examples/flint_bim/bim_io.js)
 * Zero-server client-side ingestion for:
 *   1. ISO 10303-21 STEP `.ifc` (IFC2X3 / IFC4 / IFC4X3) with Relative-to-Eye (RTE) centering
 *   2. buildingSMART IFC5 `.ifcx` (ECS JSON)
 *   3. ASCII `.dxf` 2D floorplan -> 3D extruded BIM walls
 * And standards-compliant export for:
 *   - 5D Quantity Takeoff (QTO) CSV
 *   - buildingSMART IFC5 (`.ifcx`) ECS JSON
 *   - BCF 3.0 Clash Coordination Issues JSON
 */
(function (root) {
  "use strict";

  const IFC_CLASSES = [
    "IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcCurtainWall",
    "IfcDoor", "IfcWindow", "IfcStair", "IfcDuctSegment", "IfcPipeSegment",
    "IfcCableCarrierSegment", "IfcFooting", "IfcRoof", "IfcEquipment",
  ];
  const DISCIPLINES = ["Architectural", "Structural", "MEP HVAC", "MEP Plumbing/Fire", "Electrical"];
  const STOREYS = ["Foundation", "Level 1", "Level 2", "Level 3", "Roof"];

  const CLASS_DEFAULTS = {
    IFCWALL:                 { disc: 0, cls: 0, shape: 0, rgb: [0.80, 0.78, 0.74], alpha: 1.0, rough: 0.80, metal: 0.0, fire: 120, load: 1 },
    IFCWALLSTANDARDCASE:     { disc: 0, cls: 0, shape: 0, rgb: [0.80, 0.78, 0.74], alpha: 1.0, rough: 0.80, metal: 0.0, fire: 120, load: 1 },
    IFCSLAB:                 { disc: 1, cls: 1, shape: 0, rgb: [0.70, 0.72, 0.75], alpha: 1.0, rough: 0.82, metal: 0.0, fire: 120, load: 1 },
    IFCCOLUMN:               { disc: 1, cls: 2, shape: 0, rgb: [0.32, 0.38, 0.46], alpha: 1.0, rough: 0.36, metal: 0.78, fire: 120, load: 1 },
    IFCBEAM:                 { disc: 1, cls: 3, shape: 4, rgb: [0.28, 0.36, 0.46], alpha: 1.0, rough: 0.32, metal: 0.84, fire: 120, load: 1 },
    IFCCURTAINWALL:          { disc: 0, cls: 4, shape: 0, rgb: [0.42, 0.68, 0.82], alpha: 0.28, rough: 0.06, metal: 0.12, fire: 60, load: 0 },
    IFCDOOR:                 { disc: 0, cls: 5, shape: 0, rgb: [0.64, 0.44, 0.26], alpha: 1.0, rough: 0.44, metal: 0.12, fire: 60, load: 0 },
    IFCWINDOW:               { disc: 0, cls: 6, shape: 0, rgb: [0.46, 0.72, 0.86], alpha: 0.32, rough: 0.06, metal: 0.12, fire: 0, load: 0 },
    IFCSTAIR:                { disc: 0, cls: 7, shape: 6, rgb: [0.68, 0.50, 0.34], alpha: 1.0, rough: 0.56, metal: 0.05, fire: 120, load: 1 },
    IFCDUCTSEGMENT:          { disc: 2, cls: 8, shape: 0, rgb: [0.18, 0.64, 0.96], alpha: 1.0, rough: 0.34, metal: 0.72, fire: 0, load: 0 },
    IFCFLOWSEGMENT:          { disc: 2, cls: 8, shape: 2, rgb: [0.18, 0.64, 0.96], alpha: 1.0, rough: 0.34, metal: 0.72, fire: 0, load: 0 },
    IFCPIPESEGMENT:          { disc: 3, cls: 9, shape: 2, rgb: [0.92, 0.24, 0.24], alpha: 1.0, rough: 0.28, metal: 0.68, fire: 120, load: 0 },
    IFCCABLECARRIERSEGMENT:  { disc: 4, cls: 10, shape: 0, rgb: [0.68, 0.34, 0.94], alpha: 1.0, rough: 0.42, metal: 0.55, fire: 60, load: 0 },
    IFCFOOTING:              { disc: 1, cls: 11, shape: 0, rgb: [0.48, 0.50, 0.52], alpha: 1.0, rough: 0.90, metal: 0.0, fire: 120, load: 1 },
    IFCROOF:                 { disc: 0, cls: 12, shape: 0, rgb: [0.74, 0.44, 0.32], alpha: 1.0, rough: 0.76, metal: 0.0, fire: 120, load: 0 },
    IFCBUILDINGELEMENTPROXY: { disc: 2, cls: 13, shape: 0, rgb: [0.46, 0.56, 0.66], alpha: 1.0, rough: 0.44, metal: 0.55, fire: 0, load: 0 },
  };

  function makeGlobalId(expressId) {
    const chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let v = (expressId * 2654435761) >>> 0;
    let out = "2Flt";
    for (let i = 0; i < 18; i++) {
      v = ((v * 1664525) + 1013904223) >>> 0;
      out += chars[(v >>> 26) & 63];
    }
    return out;
  }

  /**
   * Parses ISO 10303-21 STEP `.ifc` text locally in browser memory, resolving
   * IFCLOCALPLACEMENT chains, IFCEXTRUDEDAREASOLID, IFCRECTANGLEPROFILEDEF, IFCCIRCLEPROFILEDEF,
   * and IFCPOLYLINE with automatic Relative-to-Eye (RTE) floating-origin centering.
   */
  function parseIfcStepText(text) {
    const entities = new Map();
    const re = /#(\d+)\s*=\s*([A-Z0-9_]+)\s*\(([^;]*)\)\s*;/g;
    let m;
    while ((m = re.exec(text)) !== null) {
      entities.set(Number(m[1]), { id: Number(m[1]), type: m[2].toUpperCase(), raw: m[3] });
    }
    const getNums = (s) => (s.match(/[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?/g) || []).map(Number);
    const getRefs = (s) => (s.match(/#(\d+)/g) || []).map((r) => Number(r.slice(1)));

    const ptCache = new Map();
    function readPoint(id) {
      if (ptCache.has(id)) return ptCache.get(id);
      const ent = entities.get(id);
      if (!ent || ent.type !== "IFCCARTESIANPOINT") return [0, 0, 0];
      const n = getNums(ent.raw);
      const p = [n[0] || 0, n[1] || 0, n[2] || 0];
      ptCache.set(id, p);
      return p;
    }

    function resolvePlacement(id, depth = 0) {
      if (!id || depth > 8) return [0, 0, 0];
      const ent = entities.get(id);
      if (!ent) return [0, 0, 0];
      if (ent.type === "IFCLOCALPLACEMENT") {
        const refs = getRefs(ent.raw);
        let base = [0, 0, 0], local = [0, 0, 0];
        if (refs.length === 1) {
          local = resolvePlacement(refs[0], depth + 1);
        } else if (refs.length >= 2) {
          base = resolvePlacement(refs[0], depth + 1);
          local = resolvePlacement(refs[1], depth + 1);
        }
        return [base[0] + local[0], base[1] + local[1], base[2] + local[2]];
      }
      if (ent.type === "IFCAXIS2PLACEMENT3D" || ent.type === "IFCAXIS2PLACEMENT2D") {
        const refs = getRefs(ent.raw);
        return refs.length ? readPoint(refs[0]) : [0, 0, 0];
      }
      return [0, 0, 0];
    }

    function extractSolidSize(repId, depth = 0) {
      if (!repId || depth > 7) return null;
      const ent = entities.get(repId);
      if (!ent) return null;
      if (ent.type === "IFCEXTRUDEDAREASOLID") {
        const refs = getRefs(ent.raw);
        const nums = getNums(ent.raw);
        const depthVal = Math.abs(nums[nums.length - 1] || 3.0);
        const prof = refs.length ? entities.get(refs[0]) : null;
        const loc = refs.length >= 2 ? resolvePlacement(refs[1], depth + 1) : [0, 0, 0];
        let sx = 1.0, sy = 1.0;
        if (prof && prof.type === "IFCRECTANGLEPROFILEDEF") {
          const pn = getNums(prof.raw);
          sx = Math.abs(pn[pn.length - 2] || 2.0);
          sy = Math.abs(pn[pn.length - 1] || 0.3);
        } else if (prof && prof.type === "IFCCIRCLEPROFILEDEF") {
          const pn = getNums(prof.raw);
          const rad = Math.abs(pn[pn.length - 1] || 0.25);
          sx = rad * 2; sy = rad * 2;
        } else if (prof && prof.type === "IFCARBITRARYCLOSEDPROFILEDEF") {
          const prefs = getRefs(prof.raw);
          const pl = prefs.length ? entities.get(prefs[0]) : null;
          if (pl && pl.type === "IFCPOLYLINE") {
            const pRefs = getRefs(pl.raw);
            let mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity;
            for (const pr of pRefs) {
              const p = readPoint(pr);
              mnx = Math.min(mnx, p[0]); mxx = Math.max(mxx, p[0]);
              mny = Math.min(mny, p[1]); mxy = Math.max(mxy, p[1]);
            }
            if (Number.isFinite(mnx)) { sx = Math.max(0.15, mxx - mnx); sy = Math.max(0.15, mxy - mny); }
          }
        }
        return { sx, sy, sz: Math.max(0.15, depthVal), off: loc };
      }
      if (ent.type === "IFCBOUNDINGBOX") {
        const refs = getRefs(ent.raw);
        const nums = getNums(ent.raw);
        const loc = refs.length ? readPoint(refs[0]) : [0, 0, 0];
        const sx = Math.abs(nums[nums.length - 3] || 1.0);
        const sy = Math.abs(nums[nums.length - 2] || 1.0);
        const sz = Math.abs(nums[nums.length - 1] || 1.0);
        return { sx, sy, sz, off: loc };
      }
      const refs = getRefs(ent.raw);
      for (const r of refs) {
        const res = extractSolidSize(r, depth + 1);
        if (res) return res;
      }
      return null;
    }

    const rawElems = [];
    for (const ent of entities.values()) {
      const spec = CLASS_DEFAULTS[ent.type];
      if (!spec) continue;
      const refs = getRefs(ent.raw);
      const pos = refs.length >= 2 ? resolvePlacement(refs[1]) : [0, 0, 0];
      const solid = refs.length >= 3 ? extractSolidSize(refs[2]) : null;
      const sx = solid ? solid.sx : (spec.cls === 1 ? 6.0 : spec.cls === 2 ? 0.5 : 3.0);
      const sy = solid ? solid.sy : (spec.cls === 1 ? 6.0 : spec.cls === 2 ? 0.5 : 0.35);
      const sz = solid ? solid.sz : (spec.cls === 1 ? 0.3 : 3.2);
      const ox = pos[0] + (solid ? solid.off[0] : 0);
      const oy = pos[1] + (solid ? solid.off[1] : 0);
      const oz = pos[2] + (solid ? solid.off[2] : 0);
      // IFC uses Z-up; convert to Flint Y-up (X, Z, -Y)
      const x0 = ox - sx * 0.5, x1 = ox + sx * 0.5;
      const y0 = oz, y1 = oz + sz;
      const z0 = -(oy + sy * 0.5), z1 = -(oy - sy * 0.5);
      // Auto-detect mm vs meters if coordinates exceed 250
      rawElems.push({
        expressId: ent.id, spec, x0, y0, z0, x1, y1, z1,
      });
      if (rawElems.length >= 360) break;
    }

    if (!rawElems.length) return [];

    // Automatic mm->m scaling + Relative-to-Eye (RTE) Floating-Origin centering!
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const e of rawElems) {
      minX = Math.min(minX, e.x0); maxX = Math.max(maxX, e.x1);
      minY = Math.min(minY, e.y0); maxY = Math.max(maxY, e.y1);
      minZ = Math.min(minZ, e.z0); maxZ = Math.max(maxZ, e.z1);
    }
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
    const scale = span > 250 ? 0.001 : 1.0;
    const cx = (minX + maxX) * 0.5 * scale;
    const cy = minY * scale;
    const cz = (minZ + maxZ) * 0.5 * scale;

    return rawElems.map((e, i) => {
      const x0 = e.x0 * scale - cx, x1 = e.x1 * scale - cx;
      const y0 = e.y0 * scale - cy, y1 = e.y1 * scale - cy;
      const z0 = e.z0 * scale - cz, z1 = e.z1 * scale - cz;
      const storey = Math.max(0, Math.min(4, Math.floor((y0 + 0.5) / 3.8) + 1));
      const phase = Math.max(1, Math.min(24, storey * 4 + e.spec.disc * 2 + (i % 3)));
      return {
        expressId: e.expressId, storey,
        disc: e.spec.disc, cls: e.spec.cls, shape: e.spec.shape,
        phase, fire: e.spec.fire, load: e.spec.load,
        x0, y0, z0, x1, y1, z1,
        rgb: e.spec.rgb, alpha: e.spec.alpha, rough: e.spec.rough, metal: e.spec.metal,
      };
    });
  }

  /**
   * Parses buildingSMART IFC5 `.ifcx` ECS JSON locally in the browser.
   */
  function parseIfcxJsonText(text) {
    const doc = JSON.parse(text);
    const nodes = Array.isArray(doc.data) ? doc.data : (Array.isArray(doc.elements) ? doc.elements : []);
    const out = [];
    for (let i = 0; i < nodes.length && out.length < 360; i++) {
      const n = nodes[i];
      const attrs = n.attributes || n.components || n;
      const clsName = String(attrs["bsi::ifc::class"] || attrs.ifcClass || "IfcWall").toUpperCase();
      const spec = CLASS_DEFAULTS[clsName] || CLASS_DEFAULTS.IFCWALL;
      const bb = attrs["flint::bim::aabb"] || attrs["usd::geom::bbox"] || attrs.aabb;
      if (!bb || !bb.min || !bb.max) continue;
      out.push({
        expressId: Number(attrs.expressId || (2001 + i)),
        storey: Math.max(0, Math.min(4, Number(attrs.storey ?? Math.floor((bb.min[1] + 0.5) / 4) + 1))),
        disc: Number.isFinite(attrs.discipline) ? attrs.discipline : spec.disc,
        cls: Number.isFinite(attrs.cls) ? attrs.cls : spec.cls,
        shape: Number.isFinite(attrs.shape) ? attrs.shape : spec.shape,
        phase: Math.max(1, Math.min(24, Number(attrs.phaseWeek || 12))),
        fire: Number(attrs["bsi::ifc::prop::FireRating"] || spec.fire),
        load: Number(attrs["bsi::ifc::prop::LoadBearing"] ?? spec.load),
        x0: bb.min[0], y0: bb.min[1], z0: bb.min[2],
        x1: bb.max[0], y1: bb.max[1], z1: bb.max[2],
        rgb: attrs.color || spec.rgb,
        alpha: Number.isFinite(attrs.opacity) ? attrs.opacity : spec.alpha,
        rough: spec.rough, metal: spec.metal,
      });
    }
    return out;
  }

  /**
   * Parses ASCII `.dxf` LINE entities and extrudes 2D wall footprints into 3D BIM elements.
   */
  function parseDxfText(text) {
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
    if (!segs.length) return [];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [a, b, c, d] of segs) {
      minX = Math.min(minX, a, c); maxX = Math.max(maxX, a, c);
      minY = Math.min(minY, b, d); maxY = Math.max(maxY, b, d);
    }
    const span = Math.max(maxX - minX, maxY - minY);
    const s = span > 200 ? 0.001 : 1.0;
    const cx = (minX + maxX) * 0.5 * s, cy = (minY + maxY) * 0.5 * s;
    const out = [{
      expressId: 3000, storey: 0, disc: 1, cls: 1, shape: 0, phase: 2, fire: 120, load: 1,
      x0: (minX * s - cx) - 0.6, y0: -0.35, z0: (minY * s - cy) - 0.6,
      x1: (maxX * s - cx) + 0.6, y1: 0.0, z1: (maxY * s - cy) + 0.6,
      rgb: [0.68, 0.70, 0.74], alpha: 1.0, rough: 0.84, metal: 0.0,
    }];
    segs.slice(0, 320).forEach(([a, b, c, d], idx) => {
      const ax = a * s - cx, az = b * s - cy, bx = c * s - cx, bz = d * s - cy;
      const thick = 0.24;
      out.push({
        expressId: 3001 + idx, storey: 1, disc: 0, cls: 0, shape: 0, phase: 8 + (idx % 8), fire: 120, load: 1,
        x0: Math.min(ax, bx) - thick * 0.5, y0: 0.0, z0: Math.min(az, bz) - thick * 0.5,
        x1: Math.max(ax, bx) + thick * 0.5, y1: 3.4, z1: Math.max(az, bz) + thick * 0.5,
        rgb: [0.82, 0.80, 0.76], alpha: 1.0, rough: 0.80, metal: 0.0,
      });
    });
    return out;
  }

  function exportQtoCsv(elements) {
    const header = "ExpressID,GlobalId,IFC_Class,Storey,Discipline,PhaseWeek,FireRatingMin,LoadBearing,Volume_m3,Area_m2,Length_m,Cost_USD,ClashStatus";
    const rows = elements.map((e) => [
      `#${e.expressId}`, e.globalId, IFC_CLASSES[e.cls] || "IfcBuildingElement",
      STOREYS[e.storey] || `Level ${e.storey}`, DISCIPLINES[e.disc] || "General",
      e.phase, e.fire, e.load ? "TRUE" : "FALSE",
      e.vol.toFixed(3), e.area.toFixed(2), e.len.toFixed(2), e.cost.toFixed(2),
      e.clashFlag === 2 ? "HARD_CLASH" : e.clashFlag === 1 ? "CLEARANCE" : "OK",
    ].join(","));
    return [header, ...rows].join("\n");
  }

  function exportIfcxJson(elements, modelName = "Flint Meridian HQ") {
    return JSON.stringify({
      header: {
        id: "flint-bim-ifcx-v1",
        ifcxVersion: "ifcx_alpha_0.5",
        author: "Flint Engine v5 (Pure-Mojo WASM + WebGPU)",
        modelName,
        timestamp: new Date().toISOString(),
      },
      data: elements.map((e) => ({
        path: `/${STOREYS[e.storey] || "Level"}/${IFC_CLASSES[e.cls]}_${e.expressId}`,
        attributes: {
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
        },
      })),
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
    IFC_CLASSES, DISCIPLINES, STOREYS, makeGlobalId,
    parseIfcStepText, parseIfcxJsonText, parseDxfText,
    exportQtoCsv, exportIfcxJson, exportBcfJson,
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
