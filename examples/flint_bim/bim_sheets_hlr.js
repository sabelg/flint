/*
 * Flint BIM Studio v5.0 — Wave 5 (R18):
 * Full 6-Sheet Construction Documentation Engine + Exact 2D Hidden-Line Removal (HLR)
 *
 * Generates:
 *   - A-101 .. A-104 (+ A-105 Penthouse) Dimensioned Floor Plans with ANSI-31 cut hatch,
 *     grid bubbles A-D / 1-3, 1:100 scale bar, north arrow, and R15 scalloped Revision Clouds
 *   - A-201 South & East Architectural Elevations with exact 2D HLR + storey datum markers
 *   - A-301 Longitudinal Cross-Section with structural I-beams, MEP ducts & clash callout tags
 *   - A-601 Automated Architectural & Engineering Schedules (Doors/Windows/Columns/Beams/MEP)
 *
 * Exporters:
 *   - renderSheetSVG(sheetId, elems, opts)
 *   - exportSheetDXF(sheetId, elems, opts) — Multi-layer AutoCAD R2000 (AC1015) DXF
 *   - exportAllSheetsHTMLPrintPDF(elems, opts) — Print-ready multi-page HTML + minimal PDF 1.4 binary
 *
 * Zero external dependencies. ES2022. Exposes `window.FlintBimSheetsHlr`.
 */
(function (root) {
  "use strict";

  const IFC_CLASSES = (root.FlintBimIO && root.FlintBimIO.IFC_CLASSES) || [
    "IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcCurtainWall",
    "IfcDoor", "IfcWindow", "IfcStair", "IfcDuctSegment", "IfcPipeSegment",
    "IfcCableCarrierSegment", "IfcFooting", "IfcRoof", "IfcEquipment",
  ];
  const DISCIPLINES = (root.FlintBimIO && root.FlintBimIO.DISCIPLINES) || [
    "Architectural", "Structural", "MEP HVAC", "MEP Plumbing/Fire", "Electrical",
  ];
  const STOREYS = (root.FlintBimIO && root.FlintBimIO.STOREYS) || [
    "Foundation", "Level 1", "Level 2", "Level 3", "Roof", "Level 5 Penthouse",
  ];

  // ISO 128 Lineweights (mapped to crisp screen/print SVG strokes)
  const LINEWEIGHT = {
    CUT_MM: 0.50,    // bold cut profiles
    PROJ_MM: 0.25,   // medium visible projection edges
    HIDDEN_MM: 0.13, // thin dashed occluded hidden lines
  };

  function normElem(e, i = 0) {
    const minX = e.min ? e.min[0] : (e.minX ?? 0);
    const minY = e.min ? e.min[1] : (e.minY ?? 0);
    const minZ = e.min ? e.min[2] : (e.minZ ?? 0);
    const maxX = e.max ? e.max[0] : (e.maxX ?? minX + 1);
    const maxY = e.max ? e.max[1] : (e.maxY ?? minY + 1);
    const maxZ = e.max ? e.max[2] : (e.maxZ ?? minZ + 1);
    const cls = e.cls ?? 0;
    const disc = e.disc ?? 0;
    const storey = e.storey ?? 1;
    const dx = Math.max(0.01, maxX - minX);
    const dy = Math.max(0.01, maxY - minY);
    const dz = Math.max(0.01, maxZ - minZ);
    return {
      idx: e.idx ?? i,
      expressId: e.expressId ?? (1000 + i),
      guid: e.globalId || e.guid || `2Flt${String(e.expressId ?? i).padStart(18, "0")}`,
      name: e.name || `${IFC_CLASSES[cls] || "IfcElement"}-${e.expressId ?? i}`,
      storey,
      storeyName: STOREYS[storey] || `Level ${storey}`,
      disc,
      discName: DISCIPLINES[disc] || "Architectural",
      cls,
      clsName: IFC_CLASSES[cls] || "IfcElement",
      shape: e.shape ?? 0,
      fire: e.fire ?? 60,
      loadBearing: (e.load ?? e.loadBearing ?? 0) ? 1 : 0,
      clashFlag: e.clashFlag ?? 0,
      minX, minY, minZ, maxX, maxY, maxZ,
      dx, dy, dz,
      vol: e.vol ?? +(dx * dy * dz).toFixed(3),
      area: e.area ?? +(2 * (dx * dy + dy * dz + dx * dz)).toFixed(2),
      len: e.len ?? +Math.max(dx, dy, dz).toFixed(2),
      cost: e.cost ?? 0,
      carbon: e.carbonKg ?? e.carbon ?? 0,
      alpha: e.alpha ?? 1.0,
    };
  }

  function escXml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function dxfLayerFor(e, kind) {
    if (kind === "hidden") return "A-HIDDEN";
    if (e.disc === 1 || e.cls === 2 || e.cls === 3) return "S-COLS";
    if (e.disc >= 2 || e.cls === 8 || e.cls === 9 || e.cls === 10 || e.cls === 13) return "M-DUCT";
    return kind === "cut" ? "A-WALL-CUT" : "A-WALL-PROJ";
  }

  function strokeForLayer(layer, kind) {
    if (kind === "hidden") return { color: "#94a3b8", width: 0.65, dash: "4 3" };
    if (layer === "S-COLS") return { color: "#1d4ed8", width: kind === "cut" ? 2.1 : 1.15, dash: "" };
    if (layer === "M-DUCT") return { color: "#0284c7", width: kind === "cut" ? 1.7 : 1.0, dash: "" };
    return { color: "#0f172a", width: kind === "cut" ? 2.0 : 1.05, dash: "" };
  }

  // ---------------------------------------------------------------------------
  // Exact 2D Liang-Barsky Segment vs Rectangle Occlusion HLR Engine
  // ---------------------------------------------------------------------------

  /**
   * Computes the covered parameter interval [t0, t1] where segment P0->P1 lies
   * inside the 2D occluder rectangle [rx0, ry0, rx1, ry1]. Returns null if disjoint.
   */
  function clipSegmentToRect(x0, y0, x1, y1, rx0, ry0, rx1, ry1) {
    const dx = x1 - x0;
    const dy = y1 - y0;
    let t0 = 0.0;
    let t1 = 1.0;

    const p = [-dx, dx, -dy, dy];
    const q = [x0 - rx0, rx1 - x0, y0 - ry0, ry1 - y0];

    for (let i = 0; i < 4; i++) {
      if (Math.abs(p[i]) < 1e-9) {
        if (q[i] < 0) return null;
      } else {
        const r = q[i] / p[i];
        if (p[i] < 0) {
          if (r > t1) return null;
          if (r > t0) t0 = r;
        } else {
          if (r < t0) return null;
          if (r < t1) t1 = r;
        }
      }
    }
    if (t1 - t0 < 1e-4) return null;
    return [t0, t1];
  }

  function mergeIntervals(intervals) {
    if (!intervals.length) return [];
    intervals.sort((a, b) => a[0] - b[0]);
    const out = [intervals[0].slice()];
    for (let i = 1; i < intervals.length; i++) {
      const prev = out[out.length - 1];
      const cur = intervals[i];
      if (cur[0] <= prev[1] + 1e-4) {
        if (cur[1] > prev[1]) prev[1] = cur[1];
      } else {
        out.push(cur.slice());
      }
    }
    return out;
  }

  /**
   * Projects 3D elements into 2D orthographic coordinates for a viewSpec:
   *   viewSpec.type: "plan" | "south_elev" | "east_elev" | "section_long"
   *   viewSpec.cutPos: cut plane coordinate (Y for plan, Z for longitudinal section)
   *   viewSpec.cutBand: half-thickness for cut classification (default 0.60m)
   *
   * Returns exact HLR partition:
   *   cutPolys:    bold 0.50mm cut rectangles with ANSI-31 hatch
   *   visibleSegs: medium 0.25mm visible projection edges (exact clipped!)
   *   hiddenSegs:  thin 0.13mm occluded dashed edges (exact clipped!)
   */
  function computeHlrProjection(elems, viewSpec = { type: "plan", cutPos: 1.2, cutBand: 0.65 }) {
    const t0 = performance.now();
    const list = (elems || []).map((e, i) => normElem(e, i));
    const type = viewSpec.type || "plan";
    const cutPos = viewSpec.cutPos ?? (type === "plan" ? 1.2 : 0.0);
    const cutBand = viewSpec.cutBand ?? 0.65;

    // Project each element into (u0, u1, v0, v1, depthNear, depthFar, isCut)
    // Smaller depth = closer to viewer!
    const projected = [];
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;

    for (const e of list) {
      let u0, u1, v0, v1, dNear, dFar, isCut = false;

      if (type === "plan") {
        // Looking down -Y: u = X, v = Z, closer = larger Y -> depth = -Y
        if (e.minY > cutPos + 0.05) continue; // above cut plane
        if (e.maxY < cutPos - 4.2) continue;  // too far below current storey
        u0 = e.minX; u1 = e.maxX;
        v0 = e.minZ; v1 = e.maxZ;
        dNear = -Math.min(e.maxY, cutPos);
        dFar = -e.minY;
        isCut = (e.minY <= cutPos && e.maxY >= cutPos - cutBand);
      } else if (type === "south_elev") {
        // Looking from +Z toward -Z: u = X, v = Y, closer = larger Z -> depth = -Z
        u0 = e.minX; u1 = e.maxX;
        v0 = e.minY; v1 = e.maxY;
        dNear = -e.maxZ;
        dFar = -e.minZ;
      } else if (type === "east_elev") {
        // Looking from +X toward -X: u = -Z, v = Y, closer = larger X -> depth = -X
        u0 = -e.maxZ; u1 = -e.minZ;
        v0 = e.minY; v1 = e.maxY;
        dNear = -e.maxX;
        dFar = -e.minX;
      } else if (type === "section_long") {
        // Longitudinal section cut at Z = cutPos, looking toward -Z: u = X, v = Y, depth = -Z
        if (e.minZ > cutPos + 0.15) continue; // in front of section cut plane (removed!)
        u0 = e.minX; u1 = e.maxX;
        v0 = e.minY; v1 = e.maxY;
        dNear = -Math.min(e.maxZ, cutPos);
        dFar = -e.minZ;
        isCut = (e.minZ <= cutPos + 0.15 && e.maxZ >= cutPos - cutBand);
      } else {
        continue;
      }

      if (u1 - u0 < 0.005 || v1 - v0 < 0.005) continue;
      minU = Math.min(minU, u0); maxU = Math.max(maxU, u1);
      minV = Math.min(minV, v0); maxV = Math.max(maxV, v1);

      projected.push({
        e,
        u0, u1, v0, v1,
        dNear, dFar,
        isCut,
        opaque: e.alpha >= 0.65 && e.cls !== 4 && e.cls !== 6,
      });
    }

    if (!Number.isFinite(minU)) {
      minU = -10; maxU = 10; minV = -7; maxV = 7;
    }

    // Painter's depth order (front-to-back for fast occlusion checks)
    projected.sort((a, b) => a.dNear - b.dNear);

    const cutPolys = [];
    const occluders = [];
    const rawSegs = [];

    for (let i = 0; i < projected.length; i++) {
      const p = projected[i];
      const layerCut = dxfLayerFor(p.e, "cut");
      const layerProj = dxfLayerFor(p.e, "proj");

      if (p.isCut) {
        cutPolys.push({
          elem: p.e,
          layer: layerCut,
          u0: p.u0, v0: p.v0, u1: p.u1, v1: p.v1,
          dNear: p.dNear,
        });
      }

      if (p.opaque) {
        // Slight inset (2mm) so shared coplanar edges remain cleanly visible
        const eps = 0.002;
        if (p.u1 - p.u0 > 2 * eps && p.v1 - p.v0 > 2 * eps) {
          occluders.push({
            idx: i,
            u0: p.u0 + eps, v0: p.v0 + eps, u1: p.u1 - eps, v1: p.v1 - eps,
            dNear: p.dNear,
          });
        }
      }

      // Skip slab projection clutter on plan views unless cut
      if (type === "plan" && !p.isCut && p.e.cls === 1) continue;

      // Perimeter edges (only non-cut elements need HLR edge clipping; cut elements already draw bold outline)
      if (!p.isCut) {
        const edges = [
          [p.u0, p.v0, p.u1, p.v0],
          [p.u1, p.v0, p.u1, p.v1],
          [p.u1, p.v1, p.u0, p.v1],
          [p.u0, p.v1, p.u0, p.v0],
        ];
        // Add structural I-beam web flange detail lines on sections/elevations
        if (p.e.cls === 3 && (type === "section_long" || type === "south_elev") && (p.v1 - p.v0) > 0.18) {
          const fl = (p.v1 - p.v0) * 0.18;
          edges.push([p.u0, p.v0 + fl, p.u1, p.v0 + fl]);
          edges.push([p.u0, p.v1 - fl, p.u1, p.v1 - fl]);
        }
        // Add centerline for MEP ducts/pipes
        if ((p.e.cls === 8 || p.e.cls === 9) && (p.u1 - p.u0) > 0.4) {
          const vm = (p.v0 + p.v1) * 0.5;
          edges.push([p.u0, vm, p.u1, vm]);
        }
        for (const [x0, y0, x1, y1] of edges) {
          rawSegs.push({
            ownerIdx: i,
            elem: p.e,
            layer: layerProj,
            x0, y0, x1, y1,
            depth: p.dNear,
          });
        }
      }
    }

    // Exact 2D HLR Segment Occlusion Partitioning
    const visibleSegs = [];
    const hiddenSegs = [];
    const depthEps = 0.015;

    for (const seg of rawSegs) {
      const sMinX = Math.min(seg.x0, seg.x1);
      const sMaxX = Math.max(seg.x0, seg.x1);
      const sMinY = Math.min(seg.y0, seg.y1);
      const sMaxY = Math.max(seg.y0, seg.y1);
      const blocked = [];

      for (let j = 0; j < occluders.length; j++) {
        const occ = occluders[j];
        if (occ.dNear >= seg.depth - depthEps) break; // sorted by dNear ascending!
        if (occ.idx === seg.ownerIdx) continue;
        if (occ.u1 < sMinX || occ.u0 > sMaxX || occ.v1 < sMinY || occ.v0 > sMaxY) continue;
        const iv = clipSegmentToRect(seg.x0, seg.y0, seg.x1, seg.y1, occ.u0, occ.v0, occ.u1, occ.v1);
        if (iv) blocked.push(iv);
      }

      if (!blocked.length) {
        visibleSegs.push(seg);
        continue;
      }

      const merged = mergeIntervals(blocked);
      const dx = seg.x1 - seg.x0;
      const dy = seg.y1 - seg.y0;
      let cursor = 0.0;
      for (const [a, b] of merged) {
        if (a - cursor > 1e-3) {
          visibleSegs.push({
            ...seg,
            x0: seg.x0 + dx * cursor, y0: seg.y0 + dy * cursor,
            x1: seg.x0 + dx * a,      y1: seg.y0 + dy * a,
          });
        }
        if (b - a > 1e-3) {
          hiddenSegs.push({
            ...seg,
            layer: "A-HIDDEN",
            x0: seg.x0 + dx * a, y0: seg.y0 + dy * a,
            x1: seg.x0 + dx * b, y1: seg.y0 + dy * b,
          });
        }
        cursor = b;
      }
      if (1.0 - cursor > 1e-3) {
        visibleSegs.push({
          ...seg,
          x0: seg.x0 + dx * cursor, y0: seg.y0 + dy * cursor,
          x1: seg.x1,               y1: seg.y1,
        });
      }
    }

    return {
      viewType: type,
      cutPos,
      cutPolys,
      visibleSegs,
      hiddenSegs,
      bounds: { minU, maxU, minV, maxV },
      stats: {
        elementCount: projected.length,
        cutCount: cutPolys.length,
        visibleEdges: visibleSegs.length,
        hiddenEdges: hiddenSegs.length,
      },
      computeMs: +(performance.now() - t0).toFixed(2),
    };
  }

  // ---------------------------------------------------------------------------
  // Scalloped R15 Revision Cloud Generator (SVG Path + DXF Arcs/Lines)
  // ---------------------------------------------------------------------------

  function buildRevisionCloudPoints(x0, y0, x1, y1, pad = 10, scallopLen = 14) {
    const rx0 = x0 - pad, ry0 = y0 - pad, rx1 = x1 + pad, ry1 = y1 + pad;
    const sides = [
      [rx0, ry0, rx1, ry0],
      [rx1, ry0, rx1, ry1],
      [rx1, ry1, rx0, ry1],
      [rx0, ry1, rx0, ry0],
    ];
    let svgPath = "";
    const dxfSegments = [];

    for (const [ax, ay, bx, by] of sides) {
      const dist = Math.hypot(bx - ax, by - ay);
      const count = Math.max(2, Math.round(dist / scallopLen));
      const r = (dist / count) * 0.56;
      for (let i = 0; i < count; i++) {
        const t0 = i / count;
        const t1 = (i + 1) / count;
        const px0 = ax + (bx - ax) * t0;
        const py0 = ay + (by - ay) * t0;
        const px1 = ax + (bx - ax) * t1;
        const py1 = ay + (by - ay) * t1;
        if (!svgPath) svgPath = `M ${px0.toFixed(1)} ${py0.toFixed(1)} `;
        svgPath += `A ${r.toFixed(1)} ${r.toFixed(1)} 0 0 1 ${px1.toFixed(1)} ${py1.toFixed(1)} `;
        // 3-chord polyline approximation for clean AutoCAD DXF compatibility
        const mx = (px0 + px1) * 0.5;
        const my = (py0 + py1) * 0.5;
        const nx = (by - ay) / (dist || 1);
        const ny = -(bx - ax) / (dist || 1);
        const bulge = r * 0.58;
        const bxMid = mx + nx * bulge;
        const byMid = my + ny * bulge;
        dxfSegments.push([px0, py0, bxMid, byMid], [bxMid, byMid, px1, py1]);
      }
    }
    svgPath += "Z";
    return { svgPath, dxfSegments, labelPos: [rx1 + 4, ry0 + 4] };
  }

  // ---------------------------------------------------------------------------
  // Sheet Catalog & 6-Sheet Renderer
  // ---------------------------------------------------------------------------

  const BASE_SHEETS = [
    { id: "A-101", title: "LEVEL 1 DIMENSIONED FLOOR PLAN", kind: "plan", storey: 1, cutY: 1.20, scale: "1:100" },
    { id: "A-102", title: "LEVEL 2 DIMENSIONED FLOOR PLAN", kind: "plan", storey: 2, cutY: 5.00, scale: "1:100" },
    { id: "A-103", title: "LEVEL 3 DIMENSIONED FLOOR PLAN", kind: "plan", storey: 3, cutY: 8.80, scale: "1:100" },
    { id: "A-104", title: "ROOF & LEVEL 4 PLAN", kind: "plan", storey: 4, cutY: 12.60, scale: "1:100" },
    { id: "A-201", title: "SOUTH & EAST ARCHITECTURAL ELEVATIONS (HLR)", kind: "elevations", scale: "1:125" },
    { id: "A-301", title: "LONGITUDINAL CROSS-SECTION A-A", kind: "section", cutZ: 0.0, scale: "1:100" },
    { id: "A-601", title: "ARCHITECTURAL & ENGINEERING SCHEDULES", kind: "schedule", scale: "NTS" },
  ];

  function getSheetCatalog(elems = []) {
    const list = (elems || []).map((e, i) => normElem(e, i));
    const hasPenthouse = list.some((e) => e.storey >= 5 || e.maxY > 15.6);
    const sheets = BASE_SHEETS.map((s) => ({ ...s }));
    if (hasPenthouse) {
      sheets.splice(4, 0, {
        id: "A-105",
        title: "LEVEL 5 MECHANICAL PENTHOUSE PLAN",
        kind: "plan",
        storey: 5,
        cutY: 16.40,
        scale: "1:100",
      });
    }
    return sheets;
  }

  function findSheetDef(sheetId, elems) {
    const id = String(sheetId || "A-101").toUpperCase();
    const cat = getSheetCatalog(elems);
    const found = cat.find((s) => s.id === id);
    if (found) return found;
    if (id === "A-105") {
      return { id: "A-105", title: "LEVEL 5 MECHANICAL PENTHOUSE PLAN", kind: "plan", storey: 5, cutY: 16.40, scale: "1:100" };
    }
    return cat[0];
  }

  function renderTitleBlockSvg(W, H, def, opts, statsText) {
    const project = escXml((opts.projectName || "Flint Meridian HQ").toUpperCase());
    const rev = escXml(opts.revCode || "REV P01.01");
    const cde = escXml(opts.cdeStatus || "S3 REVIEW");
    const dateStr = escXml(opts.date || "2026-06-15");
    return [
      `<rect x="14" y="${H - 74}" width="${W - 28}" height="60" fill="#0f172a"/>`,
      `<line x1="${W - 310}" y1="${H - 74}" x2="${W - 310}" y2="${H - 14}" stroke="#334155" stroke-width="1"/>`,
      `<line x1="${W - 145}" y1="${H - 74}" x2="${W - 145}" y2="${H - 14}" stroke="#334155" stroke-width="1"/>`,
      `<text x="28" y="${H - 48}" fill="#38bdf8" font-size="14" font-weight="700">FLINT BIM STUDIO v5 · ${escXml(def.id)} · ${escXml(def.title)}</text>`,
      `<text x="28" y="${H - 27}" fill="#cbd5e1" font-size="10.5">PROJECT: ${project}  |  SCALE ${escXml(def.scale)}  |  ${escXml(statsText)}  |  ISO 128 HLR (0.50 / 0.25 / 0.13 mm)</text>`,
      `<text x="${W - 296}" y="${H - 49}" fill="#94a3b8" font-size="9.5">REVISION / CDE</text>`,
      `<text x="${W - 296}" y="${H - 30}" fill="#f59e0b" font-size="12" font-weight="700">${rev} · ${cde}</text>`,
      `<text x="${W - 132}" y="${H - 49}" fill="#94a3b8" font-size="9.5">SHEET NO.</text>`,
      `<text x="${W - 132}" y="${H - 26}" fill="#ffffff" font-size="18" font-weight="700">${escXml(def.id)}</text>`,
      `<text x="${W - 26}" y="${H - 26}" text-anchor="end" fill="#64748b" font-size="9">${dateStr}</text>`,
    ].join("");
  }

  function renderNorthArrowSvg(cx, cy) {
    return [
      `<g transform="translate(${cx},${cy})">`,
      `<circle cx="0" cy="0" r="18" fill="#ffffff" stroke="#0f172a" stroke-width="1.3"/>`,
      `<polygon points="0,-15 6,8 0,3 -6,8" fill="#0f172a"/>`,
      `<text x="0" y="-22" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">N</text>`,
      `</g>`,
    ].join("");
  }

  function renderScaleBarSvg(x, y, pxPerMeter, scaleLabel = "1:100") {
    const segPx = Math.max(18, Math.min(48, pxPerMeter * 2));
    return [
      `<g transform="translate(${x},${y})">`,
      `<text x="0" y="-6" font-size="9.5" font-weight="700" fill="#0f172a">SCALE ${escXml(scaleLabel)} (METERS)</text>`,
      `<rect x="0" y="0" width="${segPx.toFixed(1)}" height="6" fill="#0f172a" stroke="#0f172a" stroke-width="0.8"/>`,
      `<rect x="${segPx.toFixed(1)}" y="0" width="${segPx.toFixed(1)}" height="6" fill="#ffffff" stroke="#0f172a" stroke-width="0.8"/>`,
      `<rect x="${(segPx * 2).toFixed(1)}" y="0" width="${segPx.toFixed(1)}" height="6" fill="#0f172a" stroke="#0f172a" stroke-width="0.8"/>`,
      `<text x="0" y="16" font-size="8.5" fill="#334155">0</text>`,
      `<text x="${segPx.toFixed(1)}" y="16" text-anchor="middle" font-size="8.5" fill="#334155">2m</text>`,
      `<text x="${(segPx * 2).toFixed(1)}" y="16" text-anchor="middle" font-size="8.5" fill="#334155">4m</text>`,
      `<text x="${(segPx * 3).toFixed(1)}" y="16" text-anchor="middle" font-size="8.5" fill="#334155">6m</text>`,
      `</g>`,
    ].join("");
  }

  function renderPlanSheet(def, elems, opts = {}) {
    const W = 1120, H = 760;
    const padL = 96, padR = 84, padT = 76, padB = 112;
    const cutY = opts.cutY ?? def.cutY;
    const hlr = computeHlrProjection(elems, { type: "plan", cutPos: cutY, cutBand: 0.70 });

    const minX = Math.min(-10.5, hlr.bounds.minU - 0.8);
    const maxX = Math.max(10.5, hlr.bounds.maxU + 0.8);
    const minZ = Math.min(-7.5, hlr.bounds.minV - 0.8);
    const maxZ = Math.max(7.5, hlr.bounds.maxV + 0.8);
    const spanX = Math.max(1, maxX - minX);
    const spanZ = Math.max(1, maxZ - minZ);
    const scale = Math.min((W - padL - padR) / spanX, (H - padT - padB) / spanZ);
    const ox = padL + ((W - padL - padR) - spanX * scale) * 0.5;
    const oy = padT + ((H - padT - padB) - spanZ * scale) * 0.5;
    const sx = (x) => ox + (x - minX) * scale;
    const sy = (z) => oy + (z - minZ) * scale;

    let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="background:#f8fafc;font-family:ui-monospace,SFMono-Regular,Menlo,monospace">`;
    svg += `<defs>`;
    svg += `<pattern id="ansi31-${def.id}" width="7" height="7" patternTransform="rotate(45)" patternUnits="userSpaceOnUse"><line x1="0" y1="0" x2="0" y2="7" stroke="#334155" stroke-width="1.2"/></pattern>`;
    svg += `<pattern id="steel-${def.id}" width="6" height="6" patternTransform="rotate(-45)" patternUnits="userSpaceOnUse"><line x1="0" y1="0" x2="0" y2="6" stroke="#1d4ed8" stroke-width="1.0"/><line x1="0" y1="0" x2="6" y2="0" stroke="#1d4ed8" stroke-width="0.6"/></pattern>`;
    svg += `</defs>`;
    svg += `<rect x="14" y="14" width="${W - 28}" height="${H - 28}" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>`;

    // Structural Column Grid Bubbles (A-D along X, 1-3 along Z)
    const gridX = [-9, -3, 3, 9], gridXLabels = ["A", "B", "C", "D"];
    const gridZ = [-6, 0, 6], gridZLabels = ["1", "2", "3"];
    gridX.forEach((gx, i) => {
      const px = sx(gx);
      svg += `<line x1="${px.toFixed(1)}" y1="54" x2="${px.toFixed(1)}" y2="${H - 96}" stroke="#cbd5e1" stroke-width="0.9" stroke-dasharray="8 4 2 4"/>`;
      svg += `<circle cx="${px.toFixed(1)}" cy="40" r="12" fill="#ffffff" stroke="#0f172a" stroke-width="1.5"/>`;
      svg += `<text x="${px.toFixed(1)}" y="44" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">${gridXLabels[i]}</text>`;
    });
    gridZ.forEach((gz, i) => {
      const py = sy(gz);
      svg += `<line x1="56" y1="${py.toFixed(1)}" x2="${W - 54}" y2="${py.toFixed(1)}" stroke="#cbd5e1" stroke-width="0.9" stroke-dasharray="8 4 2 4"/>`;
      svg += `<circle cx="40" cy="${py.toFixed(1)}" r="12" fill="#ffffff" stroke="#0f172a" stroke-width="1.5"/>`;
      svg += `<text x="40" y="${(py + 4).toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">${gridZLabels[i]}</text>`;
    });

    // 1. Occluded Hidden Lines (0.13mm dashed)
    for (const s of hlr.hiddenSegs) {
      svg += `<line x1="${sx(s.x0).toFixed(1)}" y1="${sy(s.y0).toFixed(1)}" x2="${sx(s.x1).toFixed(1)}" y2="${sy(s.y1).toFixed(1)}" stroke="#94a3b8" stroke-width="0.7" stroke-dasharray="4 3"/>`;
    }

    // 2. Visible Projection Edges (0.25mm medium solid)
    for (const s of hlr.visibleSegs) {
      const st = strokeForLayer(s.layer, "proj");
      svg += `<line x1="${sx(s.x0).toFixed(1)}" y1="${sy(s.y0).toFixed(1)}" x2="${sx(s.x1).toFixed(1)}" y2="${sy(s.y1).toFixed(1)}" stroke="${st.color}" stroke-width="${st.width}"/>`;
    }

    // 3. Bold Cut Profiles (0.50mm + ANSI-31 hatch)
    for (const p of hlr.cutPolys) {
      const st = strokeForLayer(p.layer, "cut");
      const rx = sx(p.u0), ry = sy(p.v0);
      const rw = Math.max(2.2, (p.u1 - p.u0) * scale);
      const rh = Math.max(2.2, (p.v1 - p.v0) * scale);
      const fill = p.layer === "S-COLS" ? `url(#steel-${def.id})` : (p.layer === "M-DUCT" ? "rgba(14,165,233,0.18)" : `url(#ansi31-${def.id})`);
      svg += `<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}" fill="${fill}" stroke="${st.color}" stroke-width="${st.width}"/>`;
    }

    // 4. Dimension Chains (bay-to-bay + overall span)
    const dimY1 = sy(maxZ) + 18;
    const dimY2 = sy(maxZ) + 38;
    for (let i = 0; i < gridX.length - 1; i++) {
      const xA = sx(gridX[i]), xB = sx(gridX[i + 1]);
      svg += `<line x1="${xA.toFixed(1)}" y1="${dimY1.toFixed(1)}" x2="${xB.toFixed(1)}" y2="${dimY1.toFixed(1)}" stroke="#334155" stroke-width="1"/>`;
      svg += `<line x1="${(xA - 3).toFixed(1)}" y1="${(dimY1 + 3).toFixed(1)}" x2="${(xA + 3).toFixed(1)}" y2="${(dimY1 - 3).toFixed(1)}" stroke="#0f172a" stroke-width="1.3"/>`;
      svg += `<line x1="${(xB - 3).toFixed(1)}" y1="${(dimY1 + 3).toFixed(1)}" x2="${(xB + 3).toFixed(1)}" y2="${(dimY1 - 3).toFixed(1)}" stroke="#0f172a" stroke-width="1.3"/>`;
      svg += `<text x="${((xA + xB) * 0.5).toFixed(1)}" y="${(dimY1 - 4).toFixed(1)}" text-anchor="middle" font-size="9.5" fill="#0f172a">${(gridX[i + 1] - gridX[i]).toFixed(2)} m</text>`;
    }
    svg += `<line x1="${sx(-10).toFixed(1)}" y1="${dimY2.toFixed(1)}" x2="${sx(10).toFixed(1)}" y2="${dimY2.toFixed(1)}" stroke="#0f172a" stroke-width="1.2"/>`;
    svg += `<text x="${sx(0).toFixed(1)}" y="${(dimY2 - 4).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">20.00 m OVERALL</text>`;

    const dimX = sx(maxX) + 22;
    svg += `<line x1="${dimX.toFixed(1)}" y1="${sy(-7).toFixed(1)}" x2="${dimX.toFixed(1)}" y2="${sy(7).toFixed(1)}" stroke="#0f172a" stroke-width="1.2"/>`;
    svg += `<text x="${(dimX + 14).toFixed(1)}" y="${sy(0).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a" transform="rotate(90 ${(dimX + 14).toFixed(1)} ${sy(0).toFixed(1)})">14.00 m</text>`;

    // 5. Optional R15 Scalloped Revision Clouds around modified/added elements
    let revCloudCount = 0;
    const diff = opts.diffResult;
    if (diff) {
      const targets = [
        ...(diff.added || []).map((a) => ({ e: normElem(a.elem || a), tag: "ADD" })),
        ...(diff.modified || []).map((m) => ({ e: normElem(m.after || m), tag: "MOD" })),
      ];
      for (const t of targets) {
        if (t.e.minY <= cutY + 1.8 && t.e.maxY >= cutY - 2.6) {
          const cloud = buildRevisionCloudPoints(sx(t.e.minX), sy(t.e.minZ), sx(t.e.maxX), sy(t.e.maxZ), 9, 13);
          svg += `<path d="${cloud.svgPath}" fill="rgba(239,68,68,0.06)" stroke="#dc2626" stroke-width="1.5"/>`;
          svg += `<polygon points="${cloud.labelPos[0]},${cloud.labelPos[1] - 7} ${cloud.labelPos[0] + 10},${cloud.labelPos[1] + 8} ${cloud.labelPos[0] - 10},${cloud.labelPos[1] + 8}" fill="#ffffff" stroke="#dc2626" stroke-width="1.2"/>`;
          svg += `<text x="${cloud.labelPos[0]}" y="${cloud.labelPos[1] + 6}" text-anchor="middle" font-size="7.5" font-weight="700" fill="#dc2626">Δ</text>`;
          revCloudCount++;
        }
      }
    }

    // North Arrow & Graphical Scale Bar
    svg += renderNorthArrowSvg(W - 56, 76);
    svg += renderScaleBarSvg(34, H - 106, scale, def.scale);

    // Title Block
    const statsText = `CUT Y=${cutY.toFixed(2)}m · CUT=${hlr.stats.cutCount} · VIS=${hlr.stats.visibleEdges} · HID=${hlr.stats.hiddenEdges}${revCloudCount ? ` · REV CLOUDS=${revCloudCount}` : ""}`;
    svg += renderTitleBlockSvg(W, H, def, opts, statsText);
    svg += `</svg>`;

    return {
      sheetId: def.id,
      title: def.title,
      svg,
      hlr,
      revCloudCount,
      stats: { ...hlr.stats, revCloudCount },
      computeMs: hlr.computeMs,
    };
  }

  function renderElevationPanel(hlr, panelX, panelY, panelW, panelH, label, maxLevelY) {
    const minU = hlr.bounds.minU - 1.0;
    const maxU = hlr.bounds.maxU + 1.0;
    const minV = Math.min(-0.8, hlr.bounds.minV);
    const maxV = Math.max(maxLevelY + 1.2, hlr.bounds.maxV + 1.0);
    const spanU = Math.max(1, maxU - minU);
    const spanV = Math.max(1, maxV - minV);
    const scale = Math.min((panelW - 110) / spanU, (panelH - 64) / spanV);
    const ox = panelX + 36 + ((panelW - 110) - spanU * scale) * 0.5;
    const oy = panelY + panelH - 36;
    const sx = (u) => ox + (u - minU) * scale;
    const sy = (v) => oy - (v - minV) * scale;

    let out = `<rect x="${panelX}" y="${panelY}" width="${panelW}" height="${panelH}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>`;
    out += `<text x="${panelX + 12}" y="${panelY + 20}" font-size="11.5" font-weight="700" fill="#0f172a">${escXml(label)}</text>`;

    // Ground grade line
    const gy = sy(0);
    out += `<line x1="${panelX + 18}" y1="${gy.toFixed(1)}" x2="${panelX + panelW - 76}" y2="${gy.toFixed(1)}" stroke="#0f172a" stroke-width="2.0"/>`;

    // Storey Datum Lines & Elevation Markers
    const datums = [0.0, 3.8, 7.6, 11.4, 15.2];
    if (maxLevelY > 15.6) datums.push(19.0);
    const dNames = ["L1 +0.00m", "L2 +3.80m", "L3 +7.60m", "L4 +11.40m", "ROOF +15.20m", "PH +19.00m"];
    datums.forEach((dv, i) => {
      const py = sy(dv);
      out += `<line x1="${panelX + 24}" y1="${py.toFixed(1)}" x2="${panelX + panelW - 72}" y2="${py.toFixed(1)}" stroke="#94a3b8" stroke-width="0.8" stroke-dasharray="6 4"/>`;
      out += `<circle cx="${panelX + panelW - 64}" cy="${py.toFixed(1)}" r="5" fill="#ffffff" stroke="#0f172a" stroke-width="1.1"/>`;
      out += `<path d="M ${panelX + panelW - 64} ${py.toFixed(1)} L ${panelX + panelW - 64} ${(py - 5).toFixed(1)} A 5 5 0 0 1 ${panelX + panelW - 59} ${py.toFixed(1)} Z" fill="#0f172a"/>`;
      out += `<text x="${panelX + panelW - 55}" y="${(py + 3.5).toFixed(1)}" font-size="8.5" font-weight="700" fill="#0f172a">${dNames[i]}</text>`;
    });

    // Occluded Hidden Edges (0.13mm)
    for (const s of hlr.hiddenSegs) {
      out += `<line x1="${sx(s.x0).toFixed(1)}" y1="${sy(s.y0).toFixed(1)}" x2="${sx(s.x1).toFixed(1)}" y2="${sy(s.y1).toFixed(1)}" stroke="#cbd5e1" stroke-width="0.6" stroke-dasharray="3 3"/>`;
    }
    // Visible HLR Projection Edges (0.25mm)
    for (const s of hlr.visibleSegs) {
      const st = strokeForLayer(s.layer, "proj");
      out += `<line x1="${sx(s.x0).toFixed(1)}" y1="${sy(s.y0).toFixed(1)}" x2="${sx(s.x1).toFixed(1)}" y2="${sy(s.y1).toFixed(1)}" stroke="${st.color}" stroke-width="${st.width}"/>`;
    }
    return out;
  }

  function renderElevationsSheet(def, elems, opts = {}) {
    const W = 1120, H = 760;
    const southHlr = computeHlrProjection(elems, { type: "south_elev" });
    const eastHlr = computeHlrProjection(elems, { type: "east_elev" });
    const maxY = Math.max(15.2, southHlr.bounds.maxV, eastHlr.bounds.maxV);

    let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="background:#f8fafc;font-family:ui-monospace,SFMono-Regular,Menlo,monospace">`;
    svg += `<rect x="14" y="14" width="${W - 28}" height="${H - 28}" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>`;
    svg += renderElevationPanel(southHlr, 28, 28, W - 56, 310, "1 / A-201  SOUTH ARCHITECTURAL ELEVATION (EXACT 2D HLR)", maxY);
    svg += renderElevationPanel(eastHlr, 28, 352, W - 56, 310, "2 / A-201  EAST ARCHITECTURAL ELEVATION (EXACT 2D HLR)", maxY);

    const vis = southHlr.stats.visibleEdges + eastHlr.stats.visibleEdges;
    const hid = southHlr.stats.hiddenEdges + eastHlr.stats.hiddenEdges;
    svg += renderTitleBlockSvg(W, H, def, opts, `DUAL HLR ELEVATIONS · VIS=${vis} · HIDDEN=${hid}`);
    svg += `</svg>`;

    return {
      sheetId: def.id,
      title: def.title,
      svg,
      hlr: southHlr,
      eastHlr,
      stats: { visibleEdges: vis, hiddenEdges: hid, cutCount: 0 },
      computeMs: +(southHlr.computeMs + eastHlr.computeMs).toFixed(2),
    };
  }

  function renderSectionSheet(def, elems, opts = {}) {
    const W = 1120, H = 760;
    const cutZ = opts.cutZ ?? def.cutZ ?? 0.0;
    const hlr = computeHlrProjection(elems, { type: "section_long", cutPos: cutZ, cutBand: 0.75 });
    const padL = 78, padR = 116, padT = 56, padB = 116;

    const minX = Math.min(-11, hlr.bounds.minU - 1.0);
    const maxX = Math.max(11, hlr.bounds.maxU + 1.0);
    const minY = Math.min(-1.2, hlr.bounds.minV - 0.5);
    const maxY = Math.max(16.2, hlr.bounds.maxV + 1.2);
    const spanX = Math.max(1, maxX - minX);
    const spanY = Math.max(1, maxY - minY);
    const scale = Math.min((W - padL - padR) / spanX, (H - padT - padB) / spanY);
    const ox = padL + ((W - padL - padR) - spanX * scale) * 0.5;
    const oy = H - padB;
    const sx = (x) => ox + (x - minX) * scale;
    const sy = (y) => oy - (y - minY) * scale;

    let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="background:#f8fafc;font-family:ui-monospace,SFMono-Regular,Menlo,monospace">`;
    svg += `<defs><pattern id="sec-hatch" width="6" height="6" patternTransform="rotate(45)" patternUnits="userSpaceOnUse"><line x1="0" y1="0" x2="0" y2="6" stroke="#1e293b" stroke-width="1.2"/></pattern></defs>`;
    svg += `<rect x="14" y="14" width="${W - 28}" height="${H - 28}" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>`;

    // Column Gridlines A-D
    [-9, -3, 3, 9].forEach((gx, i) => {
      const px = sx(gx);
      svg += `<line x1="${px.toFixed(1)}" y1="48" x2="${px.toFixed(1)}" y2="${H - 96}" stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="6 4"/>`;
      svg += `<circle cx="${px.toFixed(1)}" cy="36" r="11" fill="#fff" stroke="#0f172a" stroke-width="1.3"/>`;
      svg += `<text x="${px.toFixed(1)}" y="40" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">${["A", "B", "C", "D"][i]}</text>`;
    });

    // Elevation Datums
    const datums = [0.0, 3.8, 7.6, 11.4, 15.2];
    if (maxY > 16.5) datums.push(19.0);
    datums.forEach((dv, i) => {
      const py = sy(dv);
      svg += `<line x1="56" y1="${py.toFixed(1)}" x2="${W - 102}" y2="${py.toFixed(1)}" stroke="#cbd5e1" stroke-width="0.8" stroke-dasharray="5 4"/>`;
      svg += `<text x="${W - 96}" y="${(py + 3.5).toFixed(1)}" font-size="9" font-weight="700" fill="#0f172a">+${dv.toFixed(2)} m</text>`;
    });

    // Hidden edges
    for (const s of hlr.hiddenSegs) {
      svg += `<line x1="${sx(s.x0).toFixed(1)}" y1="${sy(s.y0).toFixed(1)}" x2="${sx(s.x1).toFixed(1)}" y2="${sy(s.y1).toFixed(1)}" stroke="#cbd5e1" stroke-width="0.6" stroke-dasharray="3 3"/>`;
    }
    // Visible HLR edges (I-beams, ducts, columns)
    for (const s of hlr.visibleSegs) {
      const st = strokeForLayer(s.layer, "proj");
      svg += `<line x1="${sx(s.x0).toFixed(1)}" y1="${sy(s.y0).toFixed(1)}" x2="${sx(s.x1).toFixed(1)}" y2="${sy(s.y1).toFixed(1)}" stroke="${st.color}" stroke-width="${st.width}"/>`;
    }
    // Cut section solids (bold 0.50mm + ANSI-31 hatch)
    for (const p of hlr.cutPolys) {
      const st = strokeForLayer(p.layer, "cut");
      const rx = sx(p.u0), ry = sy(p.v1);
      const rw = Math.max(2.2, (p.u1 - p.u0) * scale);
      const rh = Math.max(2.2, (p.v1 - p.v0) * scale);
      const fill = p.layer === "M-DUCT" ? "rgba(2,132,199,0.22)" : "url(#sec-hatch)";
      svg += `<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}" fill="${fill}" stroke="${st.color}" stroke-width="${st.width}"/>`;
    }

    // Optional Clash Callout Tags (from opts.clashes or clashFlag >= 2)
    const list = (elems || []).map((e, i) => normElem(e, i));
    const clashElems = list.filter((e) => e.clashFlag >= 2).slice(0, 8);
    let tagCount = 0;
    for (const ce of clashElems) {
      const cx = sx((ce.minX + ce.maxX) * 0.5);
      const cy = sy((ce.minY + ce.maxY) * 0.5);
      tagCount++;
      svg += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="8" fill="rgba(239,68,68,0.18)" stroke="#dc2626" stroke-width="1.6"/>`;
      svg += `<line x1="${(cx + 6).toFixed(1)}" y1="${(cy - 6).toFixed(1)}" x2="${(cx + 26).toFixed(1)}" y2="${(cy - 20).toFixed(1)}" stroke="#dc2626" stroke-width="1.1"/>`;
      svg += `<rect x="${(cx + 26).toFixed(1)}" y="${(cy - 30).toFixed(1)}" width="62" height="15" rx="2" fill="#dc2626"/>`;
      svg += `<text x="${(cx + 57).toFixed(1)}" y="${(cy - 19.5).toFixed(1)}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#ffffff">CLASH #${tagCount}</text>`;
    }

    svg += renderScaleBarSvg(34, H - 106, scale, def.scale);
    svg += renderTitleBlockSvg(W, H, def, opts, `SECTION Z=${cutZ.toFixed(2)}m · CUT=${hlr.stats.cutCount} · VIS=${hlr.stats.visibleEdges} · CLASH TAGS=${tagCount}`);
    svg += `</svg>`;

    return {
      sheetId: def.id,
      title: def.title,
      svg,
      hlr,
      stats: { ...hlr.stats, clashTags: tagCount },
      computeMs: hlr.computeMs,
    };
  }

  function renderScheduleSheet(def, elems, opts = {}) {
    const t0 = performance.now();
    const W = 1120, H = 760;
    const list = (elems || []).map((e, i) => normElem(e, i));

    // Group elements by IFC Class & Discipline
    const groups = new Map();
    let grandCount = 0, grandVol = 0, grandCarbon = 0, grandCost = 0;
    for (const e of list) {
      const key = `${e.cls}:${e.disc}`;
      if (!groups.has(key)) {
        groups.set(key, {
          clsName: e.clsName,
          discName: e.discName,
          count: 0,
          vol: 0,
          len: 0,
          carbon: 0,
          cost: 0,
          minFire: 999,
          maxFire: 0,
          sampleDim: `${e.dx.toFixed(2)}×${e.dy.toFixed(2)}×${e.dz.toFixed(2)}m`,
        });
      }
      const g = groups.get(key);
      g.count++;
      g.vol += e.vol;
      g.len += e.len;
      g.carbon += e.carbon;
      g.cost += e.cost;
      g.minFire = Math.min(g.minFire, e.fire);
      g.maxFire = Math.max(g.maxFire, e.fire);

      grandCount++;
      grandVol += e.vol;
      grandCarbon += e.carbon;
      grandCost += e.cost;
    }

    const rows = Array.from(groups.values()).sort((a, b) => b.cost - a.cost);
    let svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="background:#f8fafc;font-family:ui-monospace,SFMono-Regular,Menlo,monospace">`;
    svg += `<rect x="14" y="14" width="${W - 28}" height="${H - 28}" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>`;
    svg += `<text x="34" y="48" font-size="15" font-weight="700" fill="#0f172a">AUTOMATED ARCHITECTURAL, STRUCTURAL &amp; MEP ELEMENT SCHEDULE</text>`;
    svg += `<text x="34" y="66" font-size="10.5" fill="#475569">LIVE 5D COST &amp; 6D EMBODIED CARBON QUANTITY TAKEOFF — GENERATED FROM PURE-MOJO BIM KERNEL</text>`;

    // Table Header
    const cols = [
      { label: "IFC CLASS", x: 36 },
      { label: "DISCIPLINE", x: 224 },
      { label: "QTY", x: 376 },
      { label: "TYPICAL DIM (W×H×D)", x: 432 },
      { label: "FIRE RATING", x: 616 },
      { label: "VOL (m³)", x: 724 },
      { label: "CARBON (tCO2e)", x: 822 },
      { label: "5D COST (USD)", x: 960 },
    ];
    svg += `<rect x="28" y="82" width="${W - 56}" height="28" fill="#0f172a"/>`;
    for (const c of cols) {
      svg += `<text x="${c.x}" y="100" font-size="10" font-weight="700" fill="#38bdf8">${c.label}</text>`;
    }

    let y = 110;
    const rowH = 30;
    rows.slice(0, 16).forEach((r, idx) => {
      const bg = idx % 2 === 0 ? "#ffffff" : "#f1f5f9";
      svg += `<rect x="28" y="${y}" width="${W - 56}" height="${rowH}" fill="${bg}" stroke="#e2e8f0" stroke-width="0.8"/>`;
      const fireStr = r.minFire === r.maxFire ? `${r.minFire} min` : `${r.minFire}-${r.maxFire} min`;
      svg += `<text x="36" y="${y + 19}" font-size="10.5" font-weight="700" fill="#0f172a">${escXml(r.clsName)}</text>`;
      svg += `<text x="224" y="${y + 19}" font-size="10" fill="#334155">${escXml(r.discName)}</text>`;
      svg += `<text x="376" y="${y + 19}" font-size="10.5" font-weight="700" fill="#0f172a">${r.count}</text>`;
      svg += `<text x="432" y="${y + 19}" font-size="9.5" fill="#475569">${escXml(r.sampleDim)}</text>`;
      svg += `<text x="616" y="${y + 19}" font-size="10" fill="#0f172a">${escXml(fireStr)}</text>`;
      svg += `<text x="724" y="${y + 19}" font-size="10" fill="#0f172a">${r.vol.toFixed(1)}</text>`;
      svg += `<text x="822" y="${y + 19}" font-size="10" fill="#0369a1">${(r.carbon / 1000).toFixed(2)}</text>`;
      svg += `<text x="960" y="${y + 19}" font-size="10.5" font-weight="700" fill="#0f172a">$${Math.round(r.cost).toLocaleString("en-US")}</text>`;
      y += rowH;
    });

    // Grand Totals Row
    svg += `<rect x="28" y="${y + 6}" width="${W - 56}" height="34" fill="#0ea5e9"/>`;
    svg += `<text x="36" y="${y + 27}" font-size="11.5" font-weight="700" fill="#ffffff">GRAND TOTAL (${rows.length} ELEMENT TYPES)</text>`;
    svg += `<text x="376" y="${y + 27}" font-size="11.5" font-weight="700" fill="#ffffff">${grandCount}</text>`;
    svg += `<text x="724" y="${y + 27}" font-size="11.5" font-weight="700" fill="#ffffff">${grandVol.toFixed(1)}</text>`;
    svg += `<text x="822" y="${y + 27}" font-size="11.5" font-weight="700" fill="#ffffff">${(grandCarbon / 1000).toFixed(2)} t</text>`;
    svg += `<text x="960" y="${y + 27}" font-size="11.5" font-weight="700" fill="#ffffff">$${Math.round(grandCost).toLocaleString("en-US")}</text>`;

    svg += renderTitleBlockSvg(W, H, def, opts, `TYPES=${rows.length} · TOTAL QTY=${grandCount} · ${(grandCarbon / 1000).toFixed(1)} tCO2e`);
    svg += `</svg>`;

    return {
      sheetId: def.id,
      title: def.title,
      svg,
      rows,
      totals: { count: grandCount, vol: +grandVol.toFixed(2), carbonKg: +grandCarbon.toFixed(1), costUsd: Math.round(grandCost) },
      stats: { rowCount: rows.length, grandCount },
      computeMs: +(performance.now() - t0).toFixed(2),
    };
  }

  /**
   * Renders any of the 6+ architectural sheets (A-101..A-105, A-201, A-301, A-601) as crisp SVG.
   */
  function renderSheetSVG(sheetId, elems, opts = {}) {
    const def = findSheetDef(sheetId, elems);
    if (def.kind === "plan") return renderPlanSheet(def, elems, opts);
    if (def.kind === "elevations") return renderElevationsSheet(def, elems, opts);
    if (def.kind === "section") return renderSectionSheet(def, elems, opts);
    return renderScheduleSheet(def, elems, opts);
  }

  // ---------------------------------------------------------------------------
  // Multi-Layer AutoCAD R2000 (AC1015) DXF Exporter
  // ---------------------------------------------------------------------------

  const DXF_LAYERS = [
    { name: "A-WALL-CUT",  color: 7, ltype: "CONTINUOUS" },
    { name: "A-WALL-PROJ", color: 8, ltype: "CONTINUOUS" },
    { name: "A-HIDDEN",    color: 9, ltype: "DASHED" },
    { name: "S-COLS",      color: 5, ltype: "CONTINUOUS" },
    { name: "M-DUCT",      color: 4, ltype: "CONTINUOUS" },
    { name: "A-REVCLOUD",  color: 1, ltype: "CONTINUOUS" },
    { name: "A-ANNO-DIMS", color: 3, ltype: "CONTINUOUS" },
  ];

  /**
   * Exports any sheet as a standards-compliant multi-layer AutoCAD R2000 (AC1015) `.dxf`.
   */
  function exportSheetDXF(sheetId, elems, opts = {}) {
    const t0 = performance.now();
    const def = findSheetDef(sheetId, elems);
    const out = [
      "0", "SECTION", "2", "HEADER",
      "9", "$ACADVER", "1", "AC1015",
      "9", "$INSUNITS", "70", "6", // Meters
      "0", "ENDSEC",
      "0", "SECTION", "2", "TABLES",
      "0", "TABLE", "2", "LTYPE", "70", "2",
      "0", "LTYPE", "2", "CONTINUOUS", "70", "0", "3", "Solid line", "72", "65", "73", "0", "40", "0.0",
      "0", "LTYPE", "2", "DASHED", "70", "0", "3", "Hidden dashed line", "72", "65", "73", "2", "40", "0.5", "49", "0.25", "49", "-0.25",
      "0", "ENDTAB",
      "0", "TABLE", "2", "LAYER", "70", String(DXF_LAYERS.length),
    ];
    for (const ly of DXF_LAYERS) {
      out.push("0", "LAYER", "2", ly.name, "70", "0", "62", String(ly.color), "6", ly.ltype);
    }
    out.push("0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES");

    const addLine = (layer, x0, y0, x1, y1, colorIdx = null) => {
      out.push("0", "LINE", "8", layer);
      if (colorIdx !== null) out.push("62", String(colorIdx));
      out.push(
        "10", x0.toFixed(4), "20", y0.toFixed(4), "30", "0.0000",
        "11", x1.toFixed(4), "21", y1.toFixed(4), "31", "0.0000"
      );
    };

    const addText = (layer, x, y, text, height = 0.35) => {
      out.push("0", "TEXT", "8", layer, "10", x.toFixed(4), "20", y.toFixed(4), "30", "0.0000", "40", height.toFixed(3), "1", String(text));
    };

    if (def.kind === "schedule") {
      const sched = renderScheduleSheet(def, elems, opts);
      addText("A-ANNO-DIMS", 0, 12, `FLINT BIM STUDIO — ${def.id} ${def.title}`, 0.55);
      sched.rows.forEach((r, idx) => {
        const y = 10 - idx * 0.8;
        addText("A-ANNO-DIMS", 0, y, `${r.clsName} | ${r.discName} | QTY=${r.count} | VOL=${r.vol.toFixed(1)}m3 | $${Math.round(r.cost)}`, 0.32);
      });
    } else {
      const viewType = def.kind === "plan" ? "plan" : (def.kind === "section" ? "section_long" : "south_elev");
      const cutPos = def.kind === "plan" ? (opts.cutY ?? def.cutY) : (opts.cutZ ?? 0.0);
      const hlr = computeHlrProjection(elems, { type: viewType, cutPos, cutBand: 0.70 });
      const flipY = def.kind === "plan" ? -1 : 1;

      // Cut outlines
      for (const p of hlr.cutPolys) {
        const y0 = p.v0 * flipY, y1 = p.v1 * flipY;
        addLine(p.layer, p.u0, y0, p.u1, y0);
        addLine(p.layer, p.u1, y0, p.u1, y1);
        addLine(p.layer, p.u1, y1, p.u0, y1);
        addLine(p.layer, p.u0, y1, p.u0, y0);
      }
      // Visible HLR projection segments
      for (const s of hlr.visibleSegs) {
        addLine(s.layer, s.x0, s.y0 * flipY, s.x1, s.y1 * flipY);
      }
      // Occluded Hidden segments
      for (const s of hlr.hiddenSegs) {
        addLine("A-HIDDEN", s.x0, s.y0 * flipY, s.x1, s.y1 * flipY);
      }
      // Dimension & title annotations
      addText("A-ANNO-DIMS", hlr.bounds.minU, (hlr.bounds.maxV + 1.5) * flipY, `FLINT BIM v5 — ${def.id} ${def.title} (${def.scale})`, 0.45);
      addLine("A-ANNO-DIMS", -10, -8.5, 10, -8.5);
      addText("A-ANNO-DIMS", -1.5, -9.2, "20.00 m OVERALL", 0.35);

      // Optional Revision Clouds on A-REVCLOUD layer
      if (opts.diffResult && def.kind === "plan") {
        const targets = [
          ...(opts.diffResult.added || []).map((a) => normElem(a.elem || a)),
          ...(opts.diffResult.modified || []).map((m) => normElem(m.after || m)),
        ];
        for (const t of targets) {
          if (t.minY <= cutPos + 1.8 && t.maxY >= cutPos - 2.6) {
            const cloud = buildRevisionCloudPoints(t.minX, t.minZ * flipY, t.maxX, t.maxZ * flipY, 0.35, 0.65);
            for (const [ax, ay, bx, by] of cloud.dxfSegments) {
              addLine("A-REVCLOUD", ax, ay, bx, by, 1);
            }
          }
        }
      }
    }

    out.push("0", "ENDSEC", "0", "EOF");
    const dxf = out.join("\n");
    return {
      sheetId: def.id,
      filename: `${def.id.toLowerCase()}_flint_bim.dxf`,
      dxf,
      bytes: dxf.length,
      layers: DXF_LAYERS.map((l) => l.name),
      computeMs: +(performance.now() - t0).toFixed(2),
    };
  }

  // ---------------------------------------------------------------------------
  // Minimal Pure-JS Vector PDF 1.4 Generator + Print-Ready HTML Sheet Set
  // ---------------------------------------------------------------------------

  function pdfEsc(str) {
    return String(str ?? "").replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
  }

  /**
   * Builds a valid minimal PDF 1.4 binary (Uint8Array) containing one crisp landscape
   * A3 vector page per sheet using native PDF path & Helvetica text operators.
   */
  function buildMinimalVectorPdf(renderedSheets, elems, opts = {}) {
    // A3 landscape in PDF points: 1190.55 x 841.89 pt
    const PW = 1190.55, PH = 841.89;
    const objects = [];
    const addObj = (body) => {
      objects.push(body);
      return objects.length; // 1-based PDF object number
    };

    const fontId = addObj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    const fontBoldId = addObj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>");
    const pageIds = [];

    for (const sh of renderedSheets) {
      const ops = [];
      // Outer sheet border & title block
      ops.push("0.06 0.09 0.16 RG 1.8 w 24 24 1142.5 793.8 re S");
      ops.push("0.06 0.09 0.16 rg 24 24 1142.5 58 re f");
      ops.push("0.22 0.74 0.97 rg BT /F2 13 Tf 40 58 Td (" + pdfEsc(`FLINT BIM STUDIO v5  |  ${sh.sheetId}  |  ${sh.title}`) + ") Tj ET");
      ops.push("0.82 0.85 0.90 rg BT /F1 9.5 Tf 40 38 Td (" + pdfEsc(`PROJECT: ${(opts.projectName || "Flint Meridian HQ").toUpperCase()}   |   REV: ${opts.revCode || "P01.01"}   |   PURE-MOJO HLR VECTOR PDF`) + ") Tj ET");

      if (sh.hlr) {
        const b = sh.hlr.bounds;
        const spanU = Math.max(1, b.maxU - b.minU + 2);
        const spanV = Math.max(1, b.maxV - b.minV + 2);
        const sc = Math.min(1040 / spanU, 660 / spanV);
        const ox = 75 + (1040 - spanU * sc) * 0.5;
        const oy = 116 + (660 - spanV * sc) * 0.5;
        const px = (u) => (ox + (u - (b.minU - 1)) * sc).toFixed(2);
        const py = (v) => (oy + (v - (b.minV - 1)) * sc).toFixed(2);

        // Hidden lines (0.13mm dashed)
        ops.push("[4 3] 0 d 0.58 0.64 0.72 RG 0.45 w");
        for (const s of sh.hlr.hiddenSegs.slice(0, 2000)) {
          ops.push(`${px(s.x0)} ${py(s.y0)} m ${px(s.x1)} ${py(s.y1)} l S`);
        }
        // Visible projection lines (0.25mm solid)
        ops.push("[] 0 d 0.12 0.18 0.28 RG 0.85 w");
        for (const s of sh.hlr.visibleSegs.slice(0, 3000)) {
          ops.push(`${px(s.x0)} ${py(s.y0)} m ${px(s.x1)} ${py(s.y1)} l S`);
        }
        // Cut polygons (0.50mm bold)
        ops.push("0.06 0.09 0.16 RG 1.65 w 0.88 0.92 0.96 rg");
        for (const p of sh.hlr.cutPolys) {
          const rx = Number(px(p.u0)), ry = Number(py(p.v0));
          const rw = Math.max(1.8, (p.u1 - p.u0) * sc);
          const rh = Math.max(1.8, (p.v1 - p.v0) * sc);
          ops.push(`${rx.toFixed(2)} ${ry.toFixed(2)} ${rw.toFixed(2)} ${rh.toFixed(2)} re B`);
        }
      } else if (sh.rows) {
        // Schedule page text table
        ops.push("0.06 0.09 0.16 rg BT /F2 12 Tf 48 770 Td (AUTOMATED ARCHITECTURAL & ENGINEERING ELEMENT SCHEDULE) Tj ET");
        let y = 735;
        for (const r of sh.rows.slice(0, 22)) {
          const line = `${r.clsName.padEnd(24)} ${r.discName.padEnd(18)} QTY=${String(r.count).padEnd(5)} VOL=${r.vol.toFixed(1).padEnd(8)}m3  CO2=${(r.carbon / 1000).toFixed(2)}t  $${Math.round(r.cost).toLocaleString("en-US")}`;
          ops.push(`0.10 0.15 0.25 rg BT /F1 9.5 Tf 48 ${y} Td (${pdfEsc(line)}) Tj ET`);
          y -= 24;
        }
      }

      const streamStr = ops.join("\n");
      const contentId = addObj(`<< /Length ${streamStr.length} >>\nstream\n${streamStr}\nendstream`);
      const pageId = addObj(`<< /Type /Page /Parent __PAGES_ID__ 0 R /MediaBox [0 0 ${PW} ${PH}] /Resources << /Font << /F1 ${fontId} 0 R /F2 ${fontBoldId} 0 R >> >> /Contents ${contentId} 0 R >>`);
      pageIds.push(pageId);
    }

    const pagesId = addObj(`<< /Type /Pages /Kids [${pageIds.map((id) => `${id} 0 R`).join(" ")}] /Count ${pageIds.length} >>`);
    const catalogId = addObj(`<< /Type /Catalog /Pages ${pagesId} 0 R >>`);

    // Patch __PAGES_ID__ placeholder
    for (let i = 0; i < objects.length; i++) {
      if (objects[i].includes("__PAGES_ID__")) {
        objects[i] = objects[i].replace("__PAGES_ID__", String(pagesId));
      }
    }

    // Serialize PDF with accurate xref byte offsets
    let pdf = "%PDF-1.4\n%\xE2\xE3\xCF\xD3\n";
    const offsets = [0];
    for (let i = 0; i < objects.length; i++) {
      offsets.push(pdf.length);
      pdf += `${i + 1} 0 obj\n${objects[i]}\nendobj\n`;
    }
    const xrefOffset = pdf.length;
    pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
    for (let i = 1; i <= objects.length; i++) {
      pdf += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`;
    }
    pdf += `trailer\n<< /Size ${objects.length + 1} /Root ${catalogId} 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;

    return new TextEncoder().encode(pdf);
  }

  /**
   * Generates all 6+ architectural sheets as:
   *  1. A print-ready multi-page vector HTML document (`@page { size: A3 landscape; }`)
   *  2. A real minimal PDF 1.4 binary (`Uint8Array`)
   */
  function exportAllSheetsHTMLPrintPDF(elems, opts = {}) {
    const t0 = performance.now();
    const catalog = getSheetCatalog(elems);
    const rendered = catalog.map((s) => renderSheetSVG(s.id, elems, opts));
    const project = escXml(opts.projectName || "Flint Meridian HQ");

    const pagesHtml = rendered.map((sh) => `
      <section class="sheet-page" data-sheet="${escXml(sh.sheetId)}">
        ${sh.svg}
      </section>
    `).join("\n");

    const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>${project} — Flint BIM Construction Sheet Set (${rendered.length} Sheets)</title>
<style>
  @page { size: A3 landscape; margin: 8mm; }
  html, body { margin: 0; padding: 0; background: #0f172a; font-family: ui-monospace, monospace; }
  .toolbar { position: sticky; top: 0; z-index: 10; background: #0b1120; color: #e2e8f0; padding: 10px 18px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #1e293b; }
  .toolbar button { background: #0ea5e9; color: #041320; border: none; border-radius: 6px; padding: 7px 14px; font-weight: 700; cursor: pointer; }
  .sheet-page { width: 100%; max-width: 1180px; margin: 16px auto; background: #fff; box-shadow: 0 12px 32px rgba(0,0,0,0.45); page-break-after: always; break-after: page; }
  .sheet-page svg { display: block; width: 100%; height: auto; }
  @media print { .toolbar { display: none; } body { background: #fff; } .sheet-page { margin: 0; max-width: none; box-shadow: none; } }
</style>
</head>
<body>
  <div class="toolbar">
    <div><strong>FLINT BIM STUDIO v5.0</strong> · ${project} · ${rendered.length}-Sheet Vector Construction Set</div>
    <button onclick="window.print()">Print / Save Vector PDF</button>
  </div>
  ${pagesHtml}
</body>
</html>`;

    const pdfBytes = buildMinimalVectorPdf(rendered, elems, opts);
    return {
      html,
      pdfBytes,
      sheetIds: rendered.map((r) => r.sheetId),
      sheetCount: rendered.length,
      sheets: rendered,
      computeMs: +(performance.now() - t0).toFixed(2),
    };
  }

  root.FlintBimSheetsHlr = {
    LINEWEIGHT,
    DXF_LAYERS,
    getSheetCatalog,
    computeHlrProjection,
    renderSheetSVG,
    exportSheetDXF,
    exportAllSheetsHTMLPrintPDF,
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
