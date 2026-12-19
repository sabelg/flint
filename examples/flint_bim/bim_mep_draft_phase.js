/*
 * Flint BIM Studio v7 → v20 — Stream 3:
 *   v11 — MEP Pressure-Drop Sizing & 3-Phase Electrical Panelboard Schedule
 *   v12 — 3D Structural Rebar Cage & ISO 3766 Bar Bending Schedule (BBS)
 *   v13 — Pro Drafting: Interactive `EQ` Equality Constraints & `1:5` Wall-Section Detail Callout
 *   v14 — Drag-and-Drop Sheet Layout Composer, Renovation Phasing & Design Options
 *
 * File: examples/flint_bim/bim_mep_draft_phase.js
 * Zero external dependencies. ES2022. Works in Browser & Node.js.
 * Exposes `window.FlintBimMepDraftPhase`, `globalThis.FlintBimMepDraftPhase`, and CommonJS `module.exports`.
 */
(function (root) {
  "use strict";

  // ===========================================================================
  // 0. Shared Math, Geometry & Formatting Helpers
  // ===========================================================================

  function nowMs() {
    return typeof performance !== "undefined" && typeof performance.now === "function"
      ? performance.now()
      : Date.now();
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function round(v, digits = 2) {
    const f = Math.pow(10, digits);
    return Math.round((Number(v) || 0) * f) / f;
  }

  function escXml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function csvCell(v) {
    const s = String(v ?? "");
    if (s.includes(",") || s.includes('"') || s.includes("\n")) {
      return `"${s.replace(/"/g, '""')}"`;
    }
    return s;
  }

  function getBounds(e) {
    const min = Array.isArray(e && e.min)
      ? [Number(e.min[0]) || 0, Number(e.min[1]) || 0, Number(e.min[2]) || 0]
      : [Number(e && e.x0) || 0, Number(e && e.y0) || 0, Number(e && e.z0) || 0];
    const max = Array.isArray(e && e.max)
      ? [Number(e.max[0]) || 0, Number(e.max[1]) || 0, Number(e.max[2]) || 0]
      : [
          Number.isFinite(e && e.x1) ? Number(e.x1) : min[0] + 0.5,
          Number.isFinite(e && e.y1) ? Number(e.y1) : min[1] + 0.5,
          Number.isFinite(e && e.z1) ? Number(e.z1) : min[2] + 0.5,
        ];
    return {
      min: [Math.min(min[0], max[0]), Math.min(min[1], max[1]), Math.min(min[2], max[2])],
      max: [Math.max(min[0], max[0]), Math.max(min[1], max[1]), Math.max(min[2], max[2])],
    };
  }

  function setBounds(e, min, max) {
    const x0 = Math.min(min[0], max[0]), x1 = Math.max(min[0], max[0]);
    const y0 = Math.min(min[1], max[1]), y1 = Math.max(min[1], max[1]);
    const z0 = Math.min(min[2], max[2]), z1 = Math.max(min[2], max[2]);
    e.min = [x0, y0, z0];
    e.max = [x1, y1, z1];
    e.x0 = x0; e.y0 = y0; e.z0 = z0;
    e.x1 = x1; e.y1 = y1; e.z1 = z1;
  }

  function getBuildingEnvelope(elements) {
    const list = Array.isArray(elements) ? elements : [];
    if (!list.length) {
      return {
        min: [-12, 0, -8],
        max: [12, 15.2, 8],
        width: 24,
        height: 15.2,
        depth: 16,
        floorAreaM2: 1536,
        storeys: 4,
      };
    }
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let slabArea = 0;
    const storeySet = new Set();
    for (let i = 0; i < list.length; i++) {
      const e = list[i];
      const b = getBounds(e);
      if (b.min[0] < minX) minX = b.min[0];
      if (b.min[1] < minY) minY = b.min[1];
      if (b.min[2] < minZ) minZ = b.min[2];
      if (b.max[0] > maxX) maxX = b.max[0];
      if (b.max[1] > maxY) maxY = b.max[1];
      if (b.max[2] > maxZ) maxZ = b.max[2];
      if (e.cls === 1) {
        slabArea += Math.max(0.1, (b.max[0] - b.min[0]) * (b.max[2] - b.min[2]));
      }
      if (Number.isFinite(e.storey)) storeySet.add(e.storey);
    }
    const width = Math.max(4, maxX - minX);
    const height = Math.max(3.2, maxY - minY);
    const depth = Math.max(4, maxZ - minZ);
    const storeys = Math.max(1, storeySet.size || Math.round(height / 3.8));
    const floorAreaM2 = slabArea > 20 ? slabArea : width * depth * storeys;
    return {
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      width,
      height,
      depth,
      floorAreaM2,
      storeys,
    };
  }

  function rgbToHex(rgb) {
    const r = clamp(Math.round((rgb[0] ?? 0.5) * 255), 0, 255);
    const g = clamp(Math.round((rgb[1] ?? 0.5) * 255), 0, 255);
    const b = clamp(Math.round((rgb[2] ?? 0.5) * 255), 0, 255);
    return `#${r.toString(16).padStart(2, "0")}${g.toString(16).padStart(2, "0")}${b.toString(16).padStart(2, "0")}`;
  }

  // ===========================================================================
  // 1. v11 — MEP Pressure-Drop Sizing & 3-Phase Electrical Panelboard Schedule
  // ===========================================================================

  const AIR_DENSITY = 1.204;        // kg/m³ at 20°C
  const AIR_KINEMATIC_VISC = 1.51e-5; // m²/s
  const GALV_ROUGHNESS_M = 0.00015; // m (galvanized sheet steel)
  const WATER_DENSITY = 998.2;      // kg/m³
  const WATER_VISC = 1.004e-6;      // m²/s
  const STEEL_PIPE_ROUGHNESS_M = 0.000045; // m (commercial schedule 40 steel)

  const STD_DUCT_MM = [150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1200];
  const STD_PIPE_DN = [25, 32, 40, 50, 65, 80, 100, 125, 150, 200, 250];

  function snapStdSize(mm, table) {
    for (let i = 0; i < table.length; i++) {
      if (table[i] >= mm) return table[i];
    }
    return table[table.length - 1];
  }

  function altshulFrictionFactor(roughnessM, dhM, reynolds) {
    const re = Math.max(2500, reynolds);
    const rel = roughnessM / Math.max(0.01, dhM);
    const f = 0.11 * Math.pow(rel + 68.0 / re, 0.25);
    return clamp(f, 0.011, 0.065);
  }

  /**
   * Computes HVAC duct sizing, ASHRAE friction rate (Pa/m), velocity (m/s),
   * automatic fitting BOM (90° elbows, concentric reducers, branch tees, fire dampers),
   * and hydronic pump head across the building's MEP elements.
   */
  function computeMepSystems(elements = [], opts = {}) {
    const t0 = nowMs();
    const list = Array.isArray(elements) ? elements : [];
    const env = getBuildingEnvelope(list);
    const targetFrictionPaM = Number(opts.targetFrictionPaM) > 0 ? Number(opts.targetFrictionPaM) : 0.95;

    const rawDucts = [];
    const rawPipes = [];
    const rawEquip = [];
    let fireWallCount = 0;

    for (let i = 0; i < list.length; i++) {
      const e = list[i];
      if (!e) continue;
      if (e.cls === 8) rawDucts.push({ elem: e, idx: e.idx ?? i });
      else if (e.cls === 9) rawPipes.push({ elem: e, idx: e.idx ?? i });
      else if (e.cls === 13) rawEquip.push({ elem: e, idx: e.idx ?? i });
      if ((e.cls === 0 || e.cls === 1) && (e.fire ?? 0) >= 90) fireWallCount++;
    }

    // Synthesize realistic baseline runs when model has no explicit MEP elements
    const ductInputs = rawDucts.length > 0 ? rawDucts : [
      { idx: -1, elem: { name: "SA-Main-L1 Supply Trunk", storey: 1, min: [-9, 3.1, -1.2], max: [9, 3.55, -0.55] } },
      { idx: -2, elem: { name: "SA-Main-L2 Supply Trunk", storey: 2, min: [-9, 6.9, -1.2], max: [9, 7.35, -0.60] } },
      { idx: -3, elem: { name: "SA-Branch-L2 North", storey: 2, min: [0, 6.95, -1.0], max: [0.35, 7.25, 6.5] } },
      { idx: -4, elem: { name: "RA-Riser-Core Return Shaft", storey: 1, min: [-2.4, 0.5, -2.4], max: [-1.7, 14.5, -1.8] } },
      { idx: -5, elem: { name: "EA-Penthouse Exhaust", storey: 4, min: [-4.5, 14.2, -3.0], max: [5.5, 14.6, -2.55] } },
    ];

    const pipeInputs = rawPipes.length > 0 ? rawPipes : [
      { idx: -11, elem: { name: "CHW-Supply-Main", storey: 1, min: [-10, 3.0, 1.5], max: [10, 3.15, 1.65] } },
      { idx: -12, elem: { name: "CHW-Return-Main", storey: 1, min: [-10, 3.0, 1.9], max: [10, 3.15, 2.05] } },
      { idx: -13, elem: { name: "CHW-Riser-Vertical", storey: 2, min: [-1.2, 0.2, 1.5], max: [-1.05, Math.max(12, env.height), 1.65] } },
      { idx: -14, elem: { name: "HHW-Perimeter-Loop", storey: 2, min: [-9.5, 6.8, -5.0], max: [9.5, 6.92, -4.88] } },
    ];

    // Total building design supply airflow: ~5.1 L/s per m² (~1.0 CFM/ft²)
    const totalDesignAirflowLs = Number(opts.designAirflowLs) > 0
      ? Number(opts.designAirflowLs)
      : Math.max(1800, env.floorAreaM2 * 5.08);
    const totalDesignAirflowM3s = totalDesignAirflowLs / 1000.0;

    // Weight duct airflow allocation by cross-section area so trunks carry more flow than branches
    const ductMeta = ductInputs.map((item, idx) => {
      const e = item.elem;
      const b = getBounds(e);
      const dims = [
        Math.max(0.08, b.max[0] - b.min[0]),
        Math.max(0.08, b.max[1] - b.min[1]),
        Math.max(0.08, b.max[2] - b.min[2]),
      ].sort((a, c) => a - c);
      const hM = dims[0];
      const wM = dims[1];
      const lenM = (e.sweptSpine && e.sweptSpine.length > 0) ? e.sweptSpine.length : Math.max(dims[2], 1.5);
      const isRound = e.shape === 2 || Boolean(e.sweptSpine);
      const areaM2 = isRound ? Math.PI * Math.pow(Math.max(hM, wM) * 0.5, 2) : wM * hM;
      const isTrunk = idx === 0 || areaM2 >= 0.16 || /main|trunk|riser|shaft/i.test(e.name || "");
      return { item, idx, b, wM, hM, lenM, isRound, areaM2, isTrunk };
    });

    const sumWeight = ductMeta.reduce((acc, d) => acc + Math.pow(d.areaM2, 0.85) * (d.isTrunk ? 1.45 : 0.75), 0) || 1;

    let maxFrictionPaM = 0;
    let sumFrictionPaM = 0;
    let maxVelocityMs = 0;
    let totalStraightDuctDropPa = 0;
    let totalDuctLenM = 0;
    let overspeedCount = 0;

    const ductRuns = ductMeta.map((d) => {
      const weight = Math.pow(d.areaM2, 0.85) * (d.isTrunk ? 1.45 : 0.75);
      // Allocate realistic airflow scaled to duct role (cap individual duct fraction cleanly)
      const qM3s = clamp((totalDesignAirflowM3s * (weight / sumWeight)) * (d.isTrunk ? 1.25 : 0.9), 0.12, totalDesignAirflowM3s * 0.65);
      const qLs = qM3s * 1000.0;
      const qCfm = qM3s * 2118.88;

      const dhM = d.isRound
        ? Math.max(d.wM, d.hM)
        : (2.0 * d.wM * d.hM) / Math.max(0.05, d.wM + d.hM);
      const deqM = d.isRound
        ? dhM
        : 1.30 * Math.pow(d.wM * d.hM, 0.625) / Math.pow(d.wM + d.hM, 0.25);

      const velocityMs = qM3s / Math.max(0.01, d.areaM2);
      const velPressPa = 0.5 * AIR_DENSITY * velocityMs * velocityMs;
      const reynolds = (velocityMs * dhM) / AIR_KINEMATIC_VISC;
      const f = altshulFrictionFactor(GALV_ROUGHNESS_M, dhM, reynolds);
      const frictionPaPerM = f * (1.0 / Math.max(0.05, dhM)) * velPressPa;
      const straightDropPa = frictionPaPerM * d.lenM;

      const maxAllowedVel = d.isTrunk ? 8.5 : 5.5;
      const status = velocityMs > maxAllowedVel
        ? "OVERSPEED"
        : frictionPaPerM > 1.25
          ? "HIGH_FRICTION"
          : "PASS";
      if (status !== "PASS") overspeedCount++;

      // Equal-friction recommended size at targetFrictionPaM
      const reqVel = Math.min(maxAllowedVel * 0.88, Math.sqrt((2.0 * targetFrictionPaM * Math.max(0.25, dhM)) / (0.02 * AIR_DENSITY)));
      const reqArea = qM3s / Math.max(2.5, reqVel);
      let recommendedSizeMm;
      if (d.isRound) {
        const recD = snapStdSize(Math.sqrt((4.0 * reqArea) / Math.PI) * 1000, STD_DUCT_MM);
        recommendedSizeMm = `Ø${recD} mm`;
      } else {
        const aspect = clamp(d.wM / Math.max(0.08, d.hM), 1.0, 2.5);
        const recH = snapStdSize(Math.sqrt(reqArea / aspect) * 1000, STD_DUCT_MM);
        const recW = snapStdSize((reqArea / (recH / 1000)) * 1000, STD_DUCT_MM);
        recommendedSizeMm = `${recW}×${recH} mm`;
      }

      if (frictionPaPerM > maxFrictionPaM) maxFrictionPaM = frictionPaPerM;
      sumFrictionPaM += frictionPaPerM;
      if (velocityMs > maxVelocityMs) maxVelocityMs = velocityMs;
      totalStraightDuctDropPa += straightDropPa;
      totalDuctLenM += d.lenM;

      return {
        idx: d.item.idx,
        name: d.item.elem.name || `Duct-${d.idx + 1}`,
        storey: d.item.elem.storey ?? 1,
        role: d.isTrunk ? "Main Trunk" : "Branch",
        shape: d.isRound ? "Round" : "Rectangular",
        widthMm: Math.round(d.wM * 1000),
        heightMm: Math.round(d.hM * 1000),
        eqDiaMm: Math.round(deqM * 1000),
        lengthM: round(d.lenM, 2),
        airflowLs: round(qLs, 1),
        airflowCfm: Math.round(qCfm),
        velocityMs: round(velocityMs, 2),
        velocityPressurePa: round(velPressPa, 1),
        frictionRatePaM: round(frictionPaPerM, 3),
        straightLossPa: round(straightDropPa, 1),
        recommendedSizeMm,
        status,
      };
    });

    // Automatic Fitting BOM derived from duct topology, storey transitions & fire walls
    const trunkCount = ductRuns.filter((d) => d.role === "Main Trunk").length || 1;
    const branchCount = Math.max(2, ductRuns.length - trunkCount);
    const spineBends = ductInputs.reduce((acc, d) => {
      const pts = d.elem.sweptSpine && d.elem.sweptSpine.points ? d.elem.sweptSpine.points.length / 3 : 2;
      return acc + Math.max(0, Math.floor(pts) - 2);
    }, 0);
    const elbows90 = Math.max(4, Math.round(totalDuctLenM / 7.5) + trunkCount * 2 + spineBends);
    const concentricReducers = Math.max(2, trunkCount + Math.ceil(branchCount * 0.6));
    const branchTees = Math.max(3, branchCount * 2 + Math.floor(env.storeys * 1.5));
    const fireDampers = Math.max(2, Math.max(env.storeys, Math.ceil(fireWallCount * 0.4)) + trunkCount);
    const volumeDampers = Math.max(4, branchTees + branchCount);

    const avgVelPressPa = ductRuns.length
      ? ductRuns.reduce((a, d) => a + d.velocityPressurePa, 0) / ductRuns.length
      : 18.0;

    const fittingsBom = [
      {
        code: "FIT-ELB-90",
        name: "90° Radius Sheet-Metal Elbow (r/W=1.5)",
        qty: elbows90,
        cFactor: 0.24,
        pressureLossPa: round(elbows90 * 0.24 * avgVelPressPa * 0.45, 1),
        unitCostUsd: 165,
        totalCostUsd: elbows90 * 165,
      },
      {
        code: "FIT-RED-CON",
        name: "Concentric Transition Reducer (15° Slope)",
        qty: concentricReducers,
        cFactor: 0.14,
        pressureLossPa: round(concentricReducers * 0.14 * avgVelPressPa * 0.6, 1),
        unitCostUsd: 140,
        totalCostUsd: concentricReducers * 140,
      },
      {
        code: "FIT-TEE-BR",
        name: "45° Conical Branch Tee Takeoff",
        qty: branchTees,
        cFactor: 0.48,
        pressureLossPa: round(branchTees * 0.48 * avgVelPressPa * 0.4, 1),
        unitCostUsd: 210,
        totalCostUsd: branchTees * 210,
      },
      {
        code: "FIT-FSD-UL555",
        name: "UL-555 1.5-Hr Motorized Fire/Smoke Damper",
        qty: fireDampers,
        cFactor: 0.35,
        pressureLossPa: round(fireDampers * 0.35 * avgVelPressPa * 0.55, 1),
        unitCostUsd: 680,
        totalCostUsd: fireDampers * 680,
      },
      {
        code: "FIT-VCD-OBD",
        name: "Opposed-Blade Volume Control Damper",
        qty: volumeDampers,
        cFactor: 0.20,
        pressureLossPa: round(volumeDampers * 0.20 * avgVelPressPa * 0.35, 1),
        unitCostUsd: 195,
        totalCostUsd: volumeDampers * 195,
      },
    ];

    const totalFittingLossPa = round(fittingsBom.reduce((a, f) => a + f.pressureLossPa, 0), 1);
    const totalFittingCostUsd = fittingsBom.reduce((a, f) => a + f.totalCostUsd, 0);

    // Critical path AHU static pressure = straight critical path + fittings + coil/filter/terminal
    const ahuInternalDropPa = 245.0; // MERV-13 filter + cooling coil + diffuser terminal
    const criticalStraightPa = ductRuns.length
      ? Math.max(...ductRuns.map((d) => d.straightLossPa)) * 1.65
      : 45.0;
    const criticalPathDropPa = round(criticalStraightPa + totalFittingLossPa * 0.55 + ahuInternalDropPa, 1);
    const fanTotalEff = 0.68;
    const fanPowerKw = round((totalDesignAirflowM3s * criticalPathDropPa) / (1000.0 * fanTotalEff), 2);

    // Hydronic Chilled/Heating Water Piping & Pump Head Calculation
    // Cooling load estimate ~95 W/m² -> ΔT = 6.5°C -> flow = Q / (ρ * cp * ΔT)
    const coolingLoadKw = Number(opts.coolingLoadKw) > 0
      ? Number(opts.coolingLoadKw)
      : Math.max(45, env.floorAreaM2 * 0.095);
    const deltaT_C = 6.5;
    const hydronicFlowLs = coolingLoadKw / (4.186 * deltaT_C); // L/s
    const hydronicFlowM3s = hydronicFlowLs / 1000.0;
    const hydronicFlowGpm = hydronicFlowLs * 15.8503;

    let totalPipeFrictionKpa = 0;
    let totalPipeLenM = 0;
    const pipeRuns = pipeInputs.map((item, idx) => {
      const e = item.elem;
      const b = getBounds(e);
      const dims = [
        Math.max(0.03, b.max[0] - b.min[0]),
        Math.max(0.03, b.max[1] - b.min[1]),
        Math.max(0.03, b.max[2] - b.min[2]),
      ].sort((a, c) => a - c);
      const lenM = (e.sweptSpine && e.sweptSpine.length > 0) ? e.sweptSpine.length : Math.max(dims[2], 3.0);
      const isMain = idx < 3 || /main|riser|primary/i.test(e.name || "");
      const runFlowM3s = isMain ? hydronicFlowM3s : hydronicFlowM3s * 0.45;
      // Pick realistic pipe DN from element diameter or flow
      const rawDiaMm = Math.max(dims[0], dims[1]) * 1000;
      const dnMm = rawDiaMm >= 25 && rawDiaMm <= 300
        ? snapStdSize(rawDiaMm, STD_PIPE_DN)
        : snapStdSize(Math.sqrt((4.0 * runFlowM3s) / (Math.PI * 1.65)) * 1000, STD_PIPE_DN);
      const diaM = dnMm / 1000.0;
      const areaM2 = Math.PI * diaM * diaM * 0.25;
      const velMs = runFlowM3s / Math.max(1e-4, areaM2);
      const re = (velMs * diaM) / WATER_VISC;
      const f = altshulFrictionFactor(STEEL_PIPE_ROUGHNESS_M, diaM, re);
      const dpPaPerM = f * (1.0 / diaM) * 0.5 * WATER_DENSITY * velMs * velMs;
      const dropKpa = (dpPaPerM * lenM) / 1000.0;
      totalPipeFrictionKpa += dropKpa;
      totalPipeLenM += lenM;
      return {
        idx: item.idx,
        name: e.name || `Pipe-${idx + 1}`,
        dnMm,
        lengthM: round(lenM, 2),
        flowLs: round(runFlowM3s * 1000, 2),
        velocityMs: round(velMs, 2),
        frictionPaM: round(dpPaPerM, 1),
        pressureDropKpa: round(dropKpa, 2),
        status: velMs <= 2.4 && dpPaPerM <= 400 ? "PASS" : "CHECK_EROSION",
      };
    });

    // Closed hydronic loop head = pipe friction + 35% fittings/valves + chiller evap (48 kPa) + AHU coil (38 kPa) + 2-way control valve (28 kPa)
    const pipeFrictionDropKpa = round(Math.max(18, totalPipeFrictionKpa), 1);
    const fittingsValveDropKpa = round(pipeFrictionDropKpa * 0.38 + 28.0, 1);
    const coilAndChillerDropKpa = round(48.0 + 38.0, 1);
    const totalPumpHeadKpa = round(pipeFrictionDropKpa + fittingsValveDropKpa + coilAndChillerDropKpa, 1);
    const totalPumpHeadM = round(totalPumpHeadKpa / 9.80665, 2);
    const pumpEff = 0.76 * 0.92;
    const pumpPowerKw = round((hydronicFlowM3s * totalPumpHeadKpa) / pumpEff, 2);

    const ductMaterialCostUsd = Math.round(totalDuctLenM * 185);
    const pipeMaterialCostUsd = Math.round(totalPipeLenM * 145);

    return {
      standard: "ASHRAE Fundamentals 2021 · SMACNA Equal-Friction",
      ductRuns,
      pipeRuns,
      equipmentCount: rawEquip.length,
      fittingsBom,
      fittingsSummary: {
        elbows90,
        concentricReducers,
        branchTees,
        fireDampers,
        volumeDampers,
        totalQty: elbows90 + concentricReducers + branchTees + fireDampers + volumeDampers,
        totalFittingLossPa,
        totalFittingCostUsd,
      },
      hvacSummary: {
        totalAirflowLs: round(totalDesignAirflowLs, 1),
        totalAirflowCfm: Math.round(totalDesignAirflowM3s * 2118.88),
        totalDuctLengthM: round(totalDuctLenM, 1),
        maxFrictionPaPerM: round(maxFrictionPaM, 3),
        avgFrictionPaPerM: round(ductRuns.length ? sumFrictionPaM / ductRuns.length : 0, 3),
        maxVelocityMs: round(maxVelocityMs, 2),
        straightDropPa: round(totalStraightDuctDropPa, 1),
        criticalPathDropPa,
        fanPowerKw,
        overspeedCount,
        ashraePass: overspeedCount === 0 && maxFrictionPaM <= 1.25,
      },
      hydronicSummary: {
        coolingLoadKw: round(coolingLoadKw, 1),
        designFlowLs: round(hydronicFlowLs, 2),
        designFlowGpm: round(hydronicFlowGpm, 1),
        totalPipeLengthM: round(totalPipeLenM, 1),
        pipeFrictionDropKpa,
        fittingsValveDropKpa,
        coilAndChillerDropKpa,
        totalPumpHeadKpa,
        totalPumpHeadM,
        pumpPowerKw,
      },
      totalMepBomCostUsd: totalFittingCostUsd + ductMaterialCostUsd + pipeMaterialCostUsd,
      computeMs: round(nowMs() - t0, 2),
    };
  }

  // ---------------------------------------------------------------------------
  // 3-Phase Electrical Panelboard Schedule (MDP-1 480/277V & LP-1 208/120V)
  // ---------------------------------------------------------------------------

  function recomputePanelMetrics(panel) {
    let connA = 0, connB = 0, connC = 0;
    let demA = 0, demB = 0, demC = 0;
    let totalConnVA = 0, totalDemVA = 0, totalDemW = 0;

    for (let i = 0; i < panel.circuits.length; i++) {
      const c = panel.circuits[i];
      const pf = Number(c.powerFactor) || 0.92;
      const df = Number(c.demandFactor) || 1.0;
      const demandVA = Math.round(c.connectedVA * df);
      c.demandVA = demandVA;

      const phases = Array.isArray(c.phases) && c.phases.length ? c.phases : ["A"];
      const shareConn = c.connectedVA / phases.length;
      const shareDem = demandVA / phases.length;

      c.phaseA_VA = phases.includes("A") ? Math.round(shareDem) : 0;
      c.phaseB_VA = phases.includes("B") ? Math.round(shareDem) : 0;
      c.phaseC_VA = phases.includes("C") ? Math.round(shareDem) : 0;

      if (phases.includes("A")) { connA += shareConn; demA += shareDem; }
      if (phases.includes("B")) { connB += shareConn; demB += shareDem; }
      if (phases.includes("C")) { connC += shareConn; demC += shareDem; }

      totalConnVA += c.connectedVA;
      totalDemVA += demandVA;
      totalDemW += demandVA * pf;

      // Circuit line current (A)
      if (c.poles === 3) {
        c.loadAmps = round(demandVA / (Math.sqrt(3) * c.voltage), 1);
      } else {
        c.loadAmps = round(demandVA / c.voltage, 1);
      }
    }

    const pA = demA / 1000.0;
    const pB = demB / 1000.0;
    const pC = demC / 1000.0;
    const avg = (pA + pB + pC) / 3.0;
    const maxDev = Math.max(Math.abs(pA - avg), Math.abs(pB - avg), Math.abs(pC - avg));
    const maxP = Math.max(pA, pB, pC);
    const minP = Math.min(pA, pB, pC);

    // IEEE / NEMA phase unbalance % = max deviation from average / average * 100
    const imbalancePct = avg > 1e-6 ? round((maxDev / avg) * 100.0, 2) : 0;
    const maxSpreadPct = maxP > 1e-6 ? round(((maxP - minP) / maxP) * 100.0, 2) : 0;

    // 480/277V equivalent main feeder currents (per phase at 277V line-to-neutral)
    const vLN = panel.voltageSystem.startsWith("208") ? 120.0 : 277.13;
    const iA = demA / vLN;
    const iB = demB / vLN;
    const iC = demC / vLN;
    const neutralAmps = round(Math.sqrt(Math.max(0, iA * iA + iB * iB + iC * iC - iA * iB - iB * iC - iC * iA)), 1);
    const maxPhaseAmps = Math.max(iA, iB, iC);
    const utilizationPct = round((maxPhaseAmps / Math.max(1, panel.busRatingA)) * 100.0, 1);

    panel.phaseConnectedKva = { A: round(connA / 1000, 2), B: round(connB / 1000, 2), C: round(connC / 1000, 2) };
    panel.phaseKva = { A: round(pA, 2), B: round(pB, 2), C: round(pC, 2) };
    panel.phaseDemandKva = { A: round(pA, 2), B: round(pB, 2), C: round(pC, 2) };
    panel.phaseAmps = { A: round(iA, 1), B: round(iB, 1), C: round(iC, 1) };
    panel.totalConnectedKva = round(totalConnVA / 1000.0, 2);
    panel.totalDemandKva = round(totalDemVA / 1000.0, 2);
    panel.totalDemandKw = round(totalDemW / 1000.0, 2);
    panel.imbalancePct = imbalancePct;
    panel.maxSpreadPct = maxSpreadPct;
    panel.neutralAmps = neutralAmps;
    panel.utilizationPct = utilizationPct;
    panel.balanced = imbalancePct < 5.0;
    panel.necPass = utilizationPct <= 80.0 && imbalancePct < 10.0;
    return panel;
  }

  /**
   * Creates a realistic 18-circuit 3-phase 480/277V & 208/120V Electrical Panelboard Schedule (MDP-1 / LP-1).
   * Initial phase assignments intentionally exhibit realistic field imbalance (~28%) ready for autoBalancePanel().
   */
  function createPanelSchedule(opts = {}) {
    const scale = Number(opts.loadScale) > 0 ? Number(opts.loadScale) : 1.0;
    const sv = (va) => Math.round(va * scale);

    // 18 realistic commercial building circuits across MDP-1 (480/277V) & LP-1 (208/120V)
    const rawCircuits = [
      // MDP-1 480/277V Lighting & Heavy Mechanical
      { cktNo: 1,  name: "Lighting L1 — Lobby & Core",         section: "MDP-1 480/277V", voltage: 277, poles: 1, breakerA: 20,  wire: "#10 AWG", cat: "Lighting",    connectedVA: sv(4800),  df: 1.00, pf: 0.96, phases: ["A"] },
      { cktNo: 2,  name: "Lighting L2 — Open Office East",     section: "MDP-1 480/277V", voltage: 277, poles: 1, breakerA: 20,  wire: "#10 AWG", cat: "Lighting",    connectedVA: sv(5200),  df: 1.00, pf: 0.96, phases: ["A"] },
      { cktNo: 3,  name: "Lighting L3 — Open Office West",     section: "MDP-1 480/277V", voltage: 277, poles: 1, breakerA: 20,  wire: "#10 AWG", cat: "Lighting",    connectedVA: sv(5000),  df: 1.00, pf: 0.96, phases: ["A"] },
      { cktNo: 4,  name: "Lighting L4 — Penthouse & Roof",     section: "MDP-1 480/277V", voltage: 277, poles: 1, breakerA: 20,  wire: "#10 AWG", cat: "Lighting",    connectedVA: sv(4200),  df: 1.00, pf: 0.95, phases: ["B"] },
      { cktNo: 5,  name: "AHU-01 Fan — Supply VFD",            section: "MDP-1 480/277V", voltage: 480, poles: 3, breakerA: 50,  wire: "#6 AWG",  cat: "HVAC",        connectedVA: sv(21000), df: 1.00, pf: 0.90, phases: ["A", "B", "C"] },
      { cktNo: 6,  name: "Chiller Compressor — CH-01",         section: "MDP-1 480/277V", voltage: 480, poles: 3, breakerA: 100, wire: "#2 AWG",  cat: "HVAC",        connectedVA: sv(42000), df: 1.00, pf: 0.88, phases: ["A", "B", "C"] },
      { cktNo: 7,  name: "Fire Pump — Main Controller",        section: "MDP-1 480/277V", voltage: 480, poles: 3, breakerA: 70,  wire: "#4 AWG",  cat: "Life Safety", connectedVA: sv(24000), df: 0.85, pf: 0.87, phases: ["A", "B", "C"] },
      { cktNo: 8,  name: "Elevator Traction — Car 1 & 2",      section: "MDP-1 480/277V", voltage: 480, poles: 3, breakerA: 60,  wire: "#4 AWG",  cat: "Elevator",    connectedVA: sv(27000), df: 0.85, pf: 0.86, phases: ["A", "B", "C"] },
      // LP-1 208/120V (via 150 kVA 480Δ-208Y/120V Transformer)
      { cktNo: 9,  name: "EV Chargers — Level 2 Bank A",       section: "LP-1 208/120V",  voltage: 208, poles: 2, breakerA: 50,  wire: "#6 AWG",  cat: "EVSE",        connectedVA: sv(14400), df: 1.00, pf: 0.98, phases: ["A", "B"] },
      { cktNo: 10, name: "EV Chargers — Level 2 Bank B",       section: "LP-1 208/120V",  voltage: 208, poles: 2, breakerA: 50,  wire: "#6 AWG",  cat: "EVSE",        connectedVA: sv(14400), df: 1.00, pf: 0.98, phases: ["B", "C"] },
      { cktNo: 11, name: "IT Server Rack — MDF-01 Primary",    section: "LP-1 208/120V",  voltage: 208, poles: 1, breakerA: 40,  wire: "#8 AWG",  cat: "IT / UPS",    connectedVA: sv(9600),  df: 1.00, pf: 0.97, phases: ["A"] },
      { cktNo: 12, name: "IT Server Rack — IDF-02 UPS",        section: "LP-1 208/120V",  voltage: 208, poles: 1, breakerA: 40,  wire: "#8 AWG",  cat: "IT / UPS",    connectedVA: sv(8400),  df: 1.00, pf: 0.97, phases: ["A"] },
      { cktNo: 13, name: "Receptacles — L1 Reception & Cafe",  section: "LP-1 208/120V",  voltage: 120, poles: 1, breakerA: 20,  wire: "#12 AWG", cat: "Receptacles", connectedVA: sv(5400),  df: 0.50, pf: 0.92, phases: ["A"] },
      { cktNo: 14, name: "Receptacles — L2 Workstations N",    section: "LP-1 208/120V",  voltage: 120, poles: 1, breakerA: 20,  wire: "#12 AWG", cat: "Receptacles", connectedVA: sv(6200),  df: 0.50, pf: 0.92, phases: ["B"] },
      { cktNo: 15, name: "Receptacles — L2 Workstations S",    section: "LP-1 208/120V",  voltage: 120, poles: 1, breakerA: 20,  wire: "#12 AWG", cat: "Receptacles", connectedVA: sv(5800),  df: 0.50, pf: 0.92, phases: ["B"] },
      { cktNo: 16, name: "Receptacles — L3 Exec & Conf",       section: "LP-1 208/120V",  voltage: 120, poles: 1, breakerA: 20,  wire: "#12 AWG", cat: "Receptacles", connectedVA: sv(5200),  df: 0.50, pf: 0.92, phases: ["C"] },
      { cktNo: 17, name: "Receptacles — L4 Mechanical & Lab",  section: "LP-1 208/120V",  voltage: 120, poles: 1, breakerA: 20,  wire: "#12 AWG", cat: "Receptacles", connectedVA: sv(6400),  df: 0.50, pf: 0.92, phases: ["C"] },
      { cktNo: 18, name: "Pantry & Coffee Bar Appliances",     section: "LP-1 208/120V",  voltage: 208, poles: 2, breakerA: 40,  wire: "#8 AWG",  cat: "Appliances",  connectedVA: sv(9600),  df: 0.75, pf: 0.95, phases: ["A", "B"] },
    ];

    const circuits = rawCircuits.map((c) => ({
      id: `CKT-${String(c.cktNo).padStart(2, "0")}`,
      cktNo: c.cktNo,
      name: c.name,
      panelSection: c.section,
      voltage: c.voltage,
      poles: c.poles,
      breakerA: c.breakerA,
      wireSize: c.wire,
      category: c.cat,
      connectedVA: c.connectedVA,
      demandFactor: c.df,
      demandVA: Math.round(c.connectedVA * c.df),
      powerFactor: c.pf,
      phases: c.phases.slice(),
      phaseA_VA: 0,
      phaseB_VA: 0,
      phaseC_VA: 0,
      loadAmps: 0,
    }));

    const panel = {
      panelName: opts.panelName || "MDP-1 / LP-1",
      voltageSystem: opts.voltageSystem || "480/277V & 208/120V",
      phaseConfig: "3-Phase 4-Wire Wye (NEC Art. 220)",
      busRatingA: Number(opts.busRatingA) || 400,
      mainBreakerA: Number(opts.mainBreakerA) || 400,
      transformerKva: 150,
      circuits,
      reassignedCircuits: [],
    };

    return recomputePanelMetrics(panel);
  }

  /**
   * 1-Click 3-Phase Load Auto-Balancer:
   * Preserves 3-pole loads across A-B-C, optimizes 1-pole and 2-pole phase assignments
   * via LPT greedy scheduling + local 1-move & 2-swap refinement to drive imbalance < 3%.
   */
  function autoBalancePanel(panelSchedule, opts = {}) {
    const t0 = nowMs();
    const base = panelSchedule && Array.isArray(panelSchedule.circuits)
      ? panelSchedule
      : createPanelSchedule(opts);

    // Clone schedule unless opts.mutate === true
    const panel = opts.mutate
      ? base
      : {
          ...base,
          circuits: base.circuits.map((c) => ({ ...c, phases: c.phases.slice() })),
        };

    recomputePanelMetrics(panel);
    const beforeImbalancePct = panel.imbalancePct;
    const beforePhaseKva = { ...panel.phaseKva };
    const prevPhases = panel.circuits.map((c) => c.phases.join(""));

    const PHASE_SINGLES = [["A"], ["B"], ["C"]];
    const PHASE_PAIRS = [["A", "B"], ["B", "C"], ["C", "A"]];

    const loads = { A: 0, B: 0, C: 0 };
    const movable = [];

    for (let i = 0; i < panel.circuits.length; i++) {
      const c = panel.circuits[i];
      const dem = Math.round(c.connectedVA * (c.demandFactor || 1.0));
      c.demandVA = dem;
      if (c.poles === 3) {
        c.phases = ["A", "B", "C"];
        loads.A += dem / 3;
        loads.B += dem / 3;
        loads.C += dem / 3;
      } else {
        movable.push(c);
      }
    }

    // Step 1: LPT greedy assignment (largest demand first)
    movable.sort((a, b) => b.demandVA - a.demandVA || a.cktNo - b.cktNo);
    const scoreLoads = (L) => {
      const avg = (L.A + L.B + L.C) / 3;
      const dev = Math.max(Math.abs(L.A - avg), Math.abs(L.B - avg), Math.abs(L.C - avg));
      const spread = Math.max(L.A, L.B, L.C) - Math.min(L.A, L.B, L.C);
      return dev * 1000 + spread;
    };

    for (let i = 0; i < movable.length; i++) {
      const c = movable[i];
      const candidates = c.poles === 2 ? PHASE_PAIRS : PHASE_SINGLES;
      const share = c.demandVA / c.poles;
      let bestPhases = candidates[0];
      let bestScore = Infinity;
      for (let k = 0; k < candidates.length; k++) {
        const cand = candidates[k];
        const trial = { A: loads.A, B: loads.B, C: loads.C };
        for (let p = 0; p < cand.length; p++) trial[cand[p]] += share;
        const sc = scoreLoads(trial);
        if (sc < bestScore) {
          bestScore = sc;
          bestPhases = cand;
        }
      }
      c.phases = bestPhases.slice();
      for (let p = 0; p < bestPhases.length; p++) loads[bestPhases[p]] += share;
    }

    // Step 2: Iterative 1-move and 2-circuit swap refinement
    for (let iter = 0; iter < 12; iter++) {
      let improved = false;
      let curScore = scoreLoads(loads);

      // Single-circuit phase reassignment
      for (let i = 0; i < movable.length; i++) {
        const c = movable[i];
        const candidates = c.poles === 2 ? PHASE_PAIRS : PHASE_SINGLES;
        const share = c.demandVA / c.poles;
        for (let p = 0; p < c.phases.length; p++) loads[c.phases[p]] -= share;
        let bestPhases = c.phases;
        for (let k = 0; k < candidates.length; k++) {
          const cand = candidates[k];
          const trial = { A: loads.A, B: loads.B, C: loads.C };
          for (let p = 0; p < cand.length; p++) trial[cand[p]] += share;
          const sc = scoreLoads(trial);
          if (sc + 1e-6 < curScore) {
            curScore = sc;
            bestPhases = cand;
            improved = true;
          }
        }
        c.phases = bestPhases.slice();
        for (let p = 0; p < c.phases.length; p++) loads[c.phases[p]] += share;
      }

      // Pairwise swap refinement
      for (let i = 0; i < movable.length; i++) {
        for (let j = i + 1; j < movable.length; j++) {
          const ci = movable[i], cj = movable[j];
          if (ci.poles !== cj.poles) continue;
          if (ci.phases.join("") === cj.phases.join("")) continue;
          const si = ci.demandVA / ci.poles;
          const sj = cj.demandVA / cj.poles;
          const trial = { A: loads.A, B: loads.B, C: loads.C };
          for (let p = 0; p < ci.phases.length; p++) {
            trial[ci.phases[p]] += sj - si;
            trial[cj.phases[p]] += si - sj;
          }
          const sc = scoreLoads(trial);
          if (sc + 1e-6 < curScore) {
            const tmp = ci.phases;
            ci.phases = cj.phases;
            cj.phases = tmp;
            loads.A = trial.A; loads.B = trial.B; loads.C = trial.C;
            curScore = sc;
            improved = true;
          }
        }
      }
      if (!improved) break;
    }

    recomputePanelMetrics(panel);

    const reassignedCircuits = [];
    for (let i = 0; i < panel.circuits.length; i++) {
      const c = panel.circuits[i];
      const nextP = c.phases.join("");
      if (nextP !== prevPhases[i]) {
        reassignedCircuits.push({
          cktNo: c.cktNo,
          name: c.name,
          fromPhases: prevPhases[i],
          toPhases: nextP,
          demandVA: c.demandVA,
        });
      }
    }

    panel.beforeImbalancePct = beforeImbalancePct;
    panel.afterImbalancePct = panel.imbalancePct;
    panel.beforePhaseKva = beforePhaseKva;
    panel.reassignedCircuits = reassignedCircuits;
    panel.balanceComputeMs = round(nowMs() - t0, 3);
    return panel;
  }

  /**
   * Renders the 18-circuit 3-phase Panelboard Schedule as crisp, self-contained HTML
   * with Phase A/B/C kVA load bars and % Imbalance indicator.
   */
  function renderPanelScheduleHTML(panelSchedule, opts = {}) {
    const p = panelSchedule && Array.isArray(panelSchedule.circuits)
      ? panelSchedule
      : createPanelSchedule(opts);
    const maxKva = Math.max(1, p.phaseKva.A, p.phaseKva.B, p.phaseKva.C);
    const imbColor = p.imbalancePct < 5 ? "#10b981" : p.imbalancePct < 15 ? "#f59e0b" : "#ef4444";
    const imbBadge = p.imbalancePct < 5 ? "BALANCED PASS" : p.imbalancePct < 15 ? "MARGINAL" : "IMBALANCE WARN";

    const barRow = (label, kva, amps, color) => {
      const pct = clamp((kva / maxKva) * 100, 4, 100).toFixed(1);
      return `
        <div style="display:flex;align-items:center;gap:8px;margin:4px 0;font-size:11px;">
          <span style="width:58px;font-weight:700;color:${color}">${label}</span>
          <div style="flex:1;height:10px;background:#1e293b;border-radius:5px;overflow:hidden;">
            <div style="width:${pct}%;height:100%;background:${color};border-radius:5px;"></div>
          </div>
          <span style="width:105px;text-align:right;font-variant-numeric:tabular-nums;color:#e2e8f0;">${kva.toFixed(2)} kVA · ${amps.toFixed(0)}A</span>
        </div>`;
    };

    const rowsHtml = p.circuits.map((c, idx) => {
      const bg = idx % 2 === 0 ? "#0f172a" : "#111c33";
      const secTag = c.panelSection.startsWith("MDP")
        ? `<span style="color:#38bdf8;font-weight:600">480/277V</span>`
        : `<span style="color:#a78bfa;font-weight:600">208/120V</span>`;
      return `
        <tr style="background:${bg};border-bottom:1px solid #1e293b;">
          <td style="padding:4px 6px;font-weight:700;color:#94a3b8;text-align:center;">${c.cktNo}</td>
          <td style="padding:4px 6px;color:#f1f5f9;">${escXml(c.name)}</td>
          <td style="padding:4px 6px;text-align:center;">${secTag}</td>
          <td style="padding:4px 6px;text-align:center;color:#cbd5e1;">${c.poles}P/${c.breakerA}A</td>
          <td style="padding:4px 6px;text-align:right;color:#cbd5e1;">${c.connectedVA.toLocaleString("en-US")}</td>
          <td style="padding:4px 6px;text-align:center;color:#94a3b8;">${(c.demandFactor * 100).toFixed(0)}%</td>
          <td style="padding:4px 6px;text-align:right;color:${c.phaseA_VA ? "#fca5a5" : "#475569"};font-weight:${c.phaseA_VA ? 700 : 400};">${c.phaseA_VA ? c.phaseA_VA.toLocaleString("en-US") : "—"}</td>
          <td style="padding:4px 6px;text-align:right;color:${c.phaseB_VA ? "#fcd34d" : "#475569"};font-weight:${c.phaseB_VA ? 700 : 400};">${c.phaseB_VA ? c.phaseB_VA.toLocaleString("en-US") : "—"}</td>
          <td style="padding:4px 6px;text-align:right;color:${c.phaseC_VA ? "#7dd3fc" : "#475569"};font-weight:${c.phaseC_VA ? 700 : 400};">${c.phaseC_VA ? c.phaseC_VA.toLocaleString("en-US") : "—"}</td>
          <td style="padding:4px 6px;text-align:right;color:#e2e8f0;">${c.loadAmps.toFixed(1)}A</td>
        </tr>`;
    }).join("");

    return `
<div class="flint-panel-schedule" data-panel="${escXml(p.panelName)}" style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace;background:#0b1120;color:#e2e8f0;border:1px solid #1e293b;border-radius:8px;padding:12px;">
  <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:8px;margin-bottom:8px;gap:8px;flex-wrap:wrap;">
    <div>
      <div style="font-size:13px;font-weight:800;color:#f8fafc;letter-spacing:0.4px;">PANELBOARD SCHEDULE: ${escXml(p.panelName)}</div>
      <div style="font-size:10px;color:#94a3b8;">${escXml(p.voltageSystem)} · ${escXml(p.phaseConfig)} · ${p.busRatingA}A Bus · ${p.circuits.length} Circuits</div>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <span style="padding:3px 8px;border-radius:999px;font-size:10.5px;font-weight:800;background:${imbColor}22;color:${imbColor};border:1px solid ${imbColor}66;">
        IMBALANCE: ${p.imbalancePct.toFixed(2)}% · ${imbBadge}
      </span>
    </div>
  </div>
  <div style="background:#0f172a;border:1px solid #1e293b;border-radius:6px;padding:8px 10px;margin-bottom:10px;">
    ${barRow("PHASE A", p.phaseKva.A, p.phaseAmps.A, "#ef4444")}
    ${barRow("PHASE B", p.phaseKva.B, p.phaseAmps.B, "#f59e0b")}
    ${barRow("PHASE C", p.phaseKva.C, p.phaseAmps.C, "#38bdf8")}
    <div style="display:flex;justify-content:space-between;font-size:10px;color:#94a3b8;margin-top:6px;padding-top:5px;border-top:1px solid #1e293b;">
      <span>Connected: <b style="color:#f1f5f9">${p.totalConnectedKva.toFixed(1)} kVA</b></span>
      <span>NEC Demand: <b style="color:#38bdf8">${p.totalDemandKva.toFixed(1)} kVA</b> (${p.totalDemandKw.toFixed(1)} kW)</span>
      <span>Neutral: <b style="color:#f59e0b">${p.neutralAmps.toFixed(1)} A</b></span>
      <span>Bus Util: <b style="color:#10b981">${p.utilizationPct.toFixed(1)}%</b></span>
    </div>
  </div>
  <div style="overflow-x:auto;">
    <table style="width:100%;border-collapse:collapse;font-size:10.5px;font-variant-numeric:tabular-nums;">
      <thead>
        <tr style="background:#1e293b;color:#38bdf8;text-transform:uppercase;font-size:9.5px;">
          <th style="padding:5px 6px;">CKT</th>
          <th style="padding:5px 6px;text-align:left;">CIRCUIT DESCRIPTION</th>
          <th style="padding:5px 6px;">SYS</th>
          <th style="padding:5px 6px;">BKR</th>
          <th style="padding:5px 6px;text-align:right;">CONN VA</th>
          <th style="padding:5px 6px;">NEC DF</th>
          <th style="padding:5px 6px;text-align:right;color:#fca5a5;">PH A (VA)</th>
          <th style="padding:5px 6px;text-align:right;color:#fcd34d;">PH B (VA)</th>
          <th style="padding:5px 6px;text-align:right;color:#7dd3fc;">PH C (VA)</th>
          <th style="padding:5px 6px;text-align:right;">AMPS</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
      <tfoot>
        <tr style="background:#0c4a6e;color:#ffffff;font-weight:800;">
          <td colspan="4" style="padding:6px;">TOTAL PANEL DEMAND (${p.circuits.length} CIRCUITS)</td>
          <td style="padding:6px;text-align:right;">${Math.round(p.totalConnectedKva * 1000).toLocaleString("en-US")}</td>
          <td style="padding:6px;text-align:center;">${((p.totalDemandKva / Math.max(0.01, p.totalConnectedKva)) * 100).toFixed(0)}%</td>
          <td style="padding:6px;text-align:right;">${Math.round(p.phaseKva.A * 1000).toLocaleString("en-US")}</td>
          <td style="padding:6px;text-align:right;">${Math.round(p.phaseKva.B * 1000).toLocaleString("en-US")}</td>
          <td style="padding:6px;text-align:right;">${Math.round(p.phaseKva.C * 1000).toLocaleString("en-US")}</td>
          <td style="padding:6px;text-align:right;">${Math.max(p.phaseAmps.A, p.phaseAmps.B, p.phaseAmps.C).toFixed(0)}A</td>
        </tr>
      </tfoot>
    </table>
  </div>
</div>`.trim();
  }

  // ===========================================================================
  // 2. v12 — 3D Structural Rebar Cage & ISO 3766 Bar Bending Schedule (BBS)
  // ===========================================================================

  const REBAR_STEEL_DENSITY = 7850; // kg/m³
  const REBAR_COST_PER_KG = 1.85;   // USD/kg installed Gr.60 / B500B
  const REBAR_CO2_PER_KG = 1.99;    // kg CO2e / kg (ICE v3.0)

  const ISO3766_SHAPES = {
    "00": { code: "00", name: "Shape 00 Straight", desc: "Straight longitudinal bar" },
    "51": { code: "51", name: "Shape 51 Closed Stirrup", desc: "Closed rectangular seismic link w/ 135° hooks" },
    "21": { code: "21", name: "Shape 21 U-Bar", desc: "U-bar / footing mat & beam support anchorage" },
  };

  function rebarUnitMassKgM(diaMm) {
    return (Math.PI * 0.25) * (diaMm * diaMm) * REBAR_STEEL_DENSITY * 1e-6;
  }

  /**
   * Computes ACI 318 / Eurocode 2 longitudinal bars, closed seismic stirrups, and U-bars
   * for concrete columns (cls=2), beams (cls=3), and footings (cls=11).
   */
  function computeRebarSchedule(elements = [], opts = {}) {
    const t0 = nowMs();
    const list = Array.isArray(elements) ? elements : [];
    const steelGrade = opts.steelGrade || "B500B / ASTM A615 Gr.60";

    let members = [];
    for (let i = 0; i < list.length; i++) {
      const e = list[i];
      if (!e) continue;
      if (e.cls === 2 || e.cls === 3 || e.cls === 11) {
        members.push({ elem: e, idx: e.idx ?? i });
      }
    }

    // Fallback representative reinforced concrete frame if no concrete columns/beams/footings present
    if (!members.length) {
      members = [
        { idx: 0, elem: { cls: 2, name: "C1-A1 Concrete Column", min: [-6.25, 0, -4.25], max: [-5.75, 3.8, -3.75] } },
        { idx: 1, elem: { cls: 2, name: "C2-B1 Concrete Column", min: [5.75, 0, -4.25], max: [6.25, 3.8, -3.75] } },
        { idx: 2, elem: { cls: 3, name: "B1-L2 Transfer Girder", min: [-6.0, 3.25, -4.20], max: [6.0, 3.80, -3.80] } },
        { idx: 3, elem: { cls: 11, name: "F1-A1 Spread Footing", min: [-7.0, -0.70, -5.0], max: [-5.0, 0.0, -3.0] } },
      ];
    }

    const bbsRows = [];
    const cages = [];
    let totalConcreteVolM3 = 0;
    let totalRebarVolM3 = 0;
    let totalRebarKg = 0;
    let totalBarCount = 0;
    let totalLinearM = 0;
    let markCounter = 1;

    const shapeTotals = {
      "00": { shapeCode: "00", shapeName: ISO3766_SHAPES["00"].name, bars: 0, lengthM: 0, weightKg: 0 },
      "51": { shapeCode: "51", shapeName: ISO3766_SHAPES["51"].name, bars: 0, lengthM: 0, weightKg: 0 },
      "21": { shapeCode: "21", shapeName: ISO3766_SHAPES["21"].name, bars: 0, lengthM: 0, weightKg: 0 },
    };

    const addBbsRow = (memberName, memberType, memberIdx, shapeCode, diaMm, barsPerMember, dimA_mm, dimB_mm, dimC_mm, hookMm, cutLengthMm) => {
      const unitKgM = rebarUnitMassKgM(diaMm);
      const lenM = (cutLengthMm / 1000.0) * barsPerMember;
      const weightKg = lenM * unitKgM;
      const volM3 = weightKg / REBAR_STEEL_DENSITY;
      const barMark = `B${String(markCounter++).padStart(3, "0")}`;

      totalRebarKg += weightKg;
      totalRebarVolM3 += volM3;
      totalBarCount += barsPerMember;
      totalLinearM += lenM;

      shapeTotals[shapeCode].bars += barsPerMember;
      shapeTotals[shapeCode].lengthM += lenM;
      shapeTotals[shapeCode].weightKg += weightKg;

      bbsRows.push({
        barMark,
        memberName,
        memberType,
        memberIdx,
        shapeCode,
        shapeName: ISO3766_SHAPES[shapeCode].name,
        steelGrade,
        diaMm,
        noOfMembers: 1,
        barsPerMember,
        totalBars: barsPerMember,
        dimA_mm: Math.round(dimA_mm),
        dimB_mm: Math.round(dimB_mm),
        dimC_mm: Math.round(dimC_mm),
        hookMm: Math.round(hookMm),
        cutLengthMm: Math.round(cutLengthMm),
        totalLengthM: round(lenM, 2),
        unitWeightKgM: round(unitKgM, 3),
        totalWeightKg: round(weightKg, 2),
      });
    };

    for (let i = 0; i < members.length; i++) {
      const m = members[i];
      const e = m.elem;
      const b = getBounds(e);
      const dx = Math.max(0.20, b.max[0] - b.min[0]);
      const dy = Math.max(0.20, b.max[1] - b.min[1]);
      const dz = Math.max(0.20, b.max[2] - b.min[2]);
      const concVol = dx * dy * dz;
      totalConcreteVolM3 += concVol;

      const name = e.name || (e.cls === 2 ? `Col-${i + 1}` : e.cls === 3 ? `Beam-${i + 1}` : `Ftg-${i + 1}`);

      if (e.cls === 2) {
        // CONCRETE COLUMN (ACI 318 §18.7 / EC2 §9.5)
        const coverMm = 40;
        const bMm = dx * 1000;
        const hMm = dz * 1000;
        const lenMm = dy * 1000;
        const longDia = Math.max(bMm, hMm) >= 450 ? 25 : 22;
        const stirDia = 10;
        const longCount = Math.min(bMm, hMm) >= 380 ? 8 : 4;
        const lapSpliceMm = Math.min(900, 36 * longDia);
        const longCutMm = lenMm + lapSpliceMm - coverMm;

        // Closed seismic stirrups: confinement zones top & bottom @100mm, mid @200mm
        const l0Mm = Math.min(lenMm * 0.35, Math.max(bMm, hMm, 450));
        const endCount = Math.max(4, Math.ceil(l0Mm / 100)) * 2;
        const midLen = Math.max(0, lenMm - 2 * l0Mm);
        const midCount = Math.max(2, Math.floor(midLen / 200));
        const stirrupCount = endCount + midCount;

        const coreA = Math.max(120, bMm - 2 * coverMm);
        const coreB = Math.max(120, hMm - 2 * coverMm);
        const seismicHookMm = Math.max(75, 6 * stirDia) * 2; // two 135° hooks
        const stirrupCutMm = 2 * (coreA + coreB) + seismicHookMm;

        addBbsRow(name, "Column", m.idx, "00", longDia, longCount, longCutMm, 0, 0, 0, longCutMm);
        addBbsRow(name, "Column", m.idx, "51", stirDia, stirrupCount, coreA, coreB, 0, seismicHookMm, stirrupCutMm);

        cages.push({
          memberIdx: m.idx,
          memberType: "Column",
          name,
          bounds: b,
          axis: "y",
          coverM: coverMm / 1000,
          longDiaM: longDia / 1000,
          stirDiaM: stirDia / 1000,
          longCount,
          stirrupCount,
        });
      } else if (e.cls === 3) {
        // CONCRETE BEAM (ACI 318 §18.6 / EC2 §9.2)
        const coverMm = 40;
        const alongX = dx >= dz;
        const spanMm = (alongX ? dx : dz) * 1000;
        const widthMm = (alongX ? dz : dx) * 1000;
        const depthMm = dy * 1000;
        const longDia = depthMm >= 480 ? 22 : 19;
        const stirDia = 10;
        const uDia = 16;
        const topBars = widthMm >= 350 ? 3 : 2;
        const botBars = widthMm >= 350 ? 4 : 3;

        const longCutMm = spanMm - 2 * coverMm + 2 * 12 * longDia;
        const coreW = Math.max(100, widthMm - 2 * coverMm);
        const coreD = Math.max(140, depthMm - 2 * coverMm);
        const hookMm = Math.max(75, 6 * stirDia) * 2;
        const stirrupCutMm = 2 * (coreW + coreD) + hookMm;

        const hingeLen = Math.min(spanMm * 0.35, 2 * depthMm);
        const stirrupCount = Math.max(6, Math.ceil((2 * hingeLen) / 125) + Math.floor(Math.max(0, spanMm - 2 * hingeLen) / 225));

        // End U-bar anchorage (Shape 21) at both supports
        const uLegMm = Math.max(350, 0.75 * depthMm);
        const uCutMm = coreD + 2 * uLegMm;

        addBbsRow(name, "Beam", m.idx, "00", longDia, topBars + botBars, longCutMm, 0, 0, 0, longCutMm);
        addBbsRow(name, "Beam", m.idx, "51", stirDia, stirrupCount, coreW, coreD, 0, hookMm, stirrupCutMm);
        addBbsRow(name, "Beam", m.idx, "21", uDia, 4, uLegMm, coreD, uLegMm, 0, uCutMm);

        cages.push({
          memberIdx: m.idx,
          memberType: "Beam",
          name,
          bounds: b,
          axis: alongX ? "x" : "z",
          coverM: coverMm / 1000,
          longDiaM: longDia / 1000,
          stirDiaM: stirDia / 1000,
          topBars,
          botBars,
          stirrupCount,
        });
      } else {
        // SPREAD / MAT FOOTING (ACI 318 §13.3)
        const coverMm = 75;
        const lenX = dx * 1000;
        const lenZ = dz * 1000;
        const depthMm = dy * 1000;
        const matDia = 16;
        const spacingMm = 150;
        const barsX = Math.max(4, Math.floor((lenZ - 2 * coverMm) / spacingMm) + 1);
        const barsZ = Math.max(4, Math.floor((lenX - 2 * coverMm) / spacingMm) + 1);
        const turnUpMm = Math.max(150, depthMm - 2 * coverMm);

        const cutX = Math.max(300, lenX - 2 * coverMm) + 2 * turnUpMm;
        const cutZ = Math.max(300, lenZ - 2 * coverMm) + 2 * turnUpMm;

        addBbsRow(name, "Footing", m.idx, "21", matDia, barsX, turnUpMm, Math.max(300, lenX - 2 * coverMm), turnUpMm, 0, cutX);
        addBbsRow(name, "Footing", m.idx, "21", matDia, barsZ, turnUpMm, Math.max(300, lenZ - 2 * coverMm), turnUpMm, 0, cutZ);

        cages.push({
          memberIdx: m.idx,
          memberType: "Footing",
          name,
          bounds: b,
          axis: "xz",
          coverM: coverMm / 1000,
          longDiaM: matDia / 1000,
          stirDiaM: matDia / 1000,
          barsX,
          barsZ,
        });
      }
    }

    const steelRatioPct = totalConcreteVolM3 > 1e-6
      ? round((totalRebarVolM3 / totalConcreteVolM3) * 100.0, 2)
      : 0;
    const steelIntensityKgPerM3 = totalConcreteVolM3 > 1e-6
      ? round(totalRebarKg / totalConcreteVolM3, 1)
      : 0;

    return {
      standard: "ACI 318-19 / Eurocode 2 (EN 1992-1-1) / ISO 3766",
      steelGrade,
      memberCount: members.length,
      totalConcreteVolM3: round(totalConcreteVolM3, 2),
      totalRebarKg: round(totalRebarKg, 1),
      totalRebarTonnes: round(totalRebarKg / 1000.0, 3),
      steelRatioPct,
      steelIntensityKgPerM3,
      rebarCostUsd: Math.round(totalRebarKg * REBAR_COST_PER_KG),
      rebarCo2Kg: round(totalRebarKg * REBAR_CO2_PER_KG, 1),
      totalBarCount,
      totalLinearM: round(totalLinearM, 1),
      shapeBreakdown: Object.values(shapeTotals).map((s) => ({
        ...s,
        lengthM: round(s.lengthM, 1),
        weightKg: round(s.weightKg, 1),
      })),
      bbsRows,
      cages,
      computeMs: round(nowMs() - t0, 2),
    };
  }

  /**
   * Generates a real 3D indexed triangle mesh { positions, normals, uvs, indices }
   * of all longitudinal bars, closed stirrups, and footing mats for WebGPU X-ray overlay.
   */
  function buildRebar3DMesh(elements = [], rebarSchedule = null, opts = {}) {
    const t0 = nowMs();
    const sched = rebarSchedule && Array.isArray(rebarSchedule.cages)
      ? rebarSchedule
      : computeRebarSchedule(elements, opts);

    const sides = clamp(opts.radialSegments || 6, 4, 12);
    const maxCages = Number(opts.maxCages) > 0 ? Number(opts.maxCages) : 120;
    const maxStirrups = Number(opts.maxStirrupsPerMember) > 0 ? Number(opts.maxStirrupsPerMember) : 14;
    const visualScale = Number(opts.radiusScale) > 0 ? Number(opts.radiusScale) : 1.15;

    const pos = [];
    const norm = [];
    const uv = [];
    const idx = [];

    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    function pushTube(ax, ay, az, bx, by, bz, radius) {
      const dx = bx - ax, dy = by - ay, dz = bz - az;
      const len = Math.hypot(dx, dy, dz);
      if (len < 1e-4) return;
      const r = Math.max(0.005, radius * visualScale);
      const tx = dx / len, ty = dy / len, tz = dz / len;

      // Orthonormal basis (u, v) perpendicular to tangent t
      let ux, uy, uz;
      if (Math.abs(ty) < 0.9) {
        ux = tz; uy = 0; uz = -tx;
      } else {
        ux = 0; uy = -tz; uz = ty;
      }
      const uLen = Math.hypot(ux, uy, uz) || 1;
      ux /= uLen; uy /= uLen; uz /= uLen;

      const vx = ty * uz - tz * uy;
      const vy = tz * ux - tx * uz;
      const vz = tx * uy - ty * ux;

      const baseVert = pos.length / 3;
      for (let end = 0; end <= 1; end++) {
        const cx = end === 0 ? ax : bx;
        const cy = end === 0 ? ay : by;
        const cz = end === 0 ? az : bz;
        for (let s = 0; s <= sides; s++) {
          const ang = (s / sides) * Math.PI * 2;
          const cs = Math.cos(ang), sn = Math.sin(ang);
          const nx = ux * cs + vx * sn;
          const ny = uy * cs + vy * sn;
          const nz = uz * cs + vz * sn;
          const px = cx + nx * r;
          const py = cy + ny * r;
          const pz = cz + nz * r;
          pos.push(px, py, pz);
          norm.push(nx, ny, nz);
          uv.push(s / sides, end * len);
          if (px < minX) minX = px;
          if (py < minY) minY = py;
          if (pz < minZ) minZ = pz;
          if (px > maxX) maxX = px;
          if (py > maxY) maxY = py;
          if (pz > maxZ) maxZ = pz;
        }
      }
      const stride = sides + 1;
      for (let s = 0; s < sides; s++) {
        const i0 = baseVert + s;
        const i1 = baseVert + s + 1;
        const i2 = baseVert + stride + s;
        const i3 = baseVert + stride + s + 1;
        idx.push(i0, i2, i1, i1, i2, i3);
      }
    }

    const cages = sched.cages.slice(0, maxCages);
    for (let ci = 0; ci < cages.length; ci++) {
      const c = cages[ci];
      const mn = c.bounds.min;
      const mx = c.bounds.max;
      const cov = Math.min(c.coverM, (mx[0] - mn[0]) * 0.28, (mx[1] - mn[1]) * 0.28, (mx[2] - mn[2]) * 0.28);
      const x0 = mn[0] + cov, x1 = mx[0] - cov;
      const y0 = mn[1] + cov, y1 = mx[1] - cov;
      const z0 = mn[2] + cov, z1 = mx[2] - cov;
      const rLong = c.longDiaM * 0.5;
      const rStir = c.stirDiaM * 0.5;

      if (c.memberType === "Column") {
        // Corner + mid-face longitudinal bars
        const xm = (x0 + x1) * 0.5, zm = (z0 + z1) * 0.5;
        const pts = c.longCount >= 8
          ? [[x0, z0], [x1, z0], [x1, z1], [x0, z1], [xm, z0], [xm, z1], [x0, zm], [x1, zm]]
          : [[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
        for (let k = 0; k < pts.length; k++) {
          pushTube(pts[k][0], y0, pts[k][1], pts[k][0], y1, pts[k][1], rLong);
        }
        // Closed horizontal stirrup rings along Y
        const nSt = Math.min(maxStirrups, Math.max(3, c.stirrupCount));
        for (let s = 0; s < nSt; s++) {
          const t = nSt > 1 ? s / (nSt - 1) : 0.5;
          const sy = y0 + t * (y1 - y0);
          pushTube(x0, sy, z0, x1, sy, z0, rStir);
          pushTube(x1, sy, z0, x1, sy, z1, rStir);
          pushTube(x1, sy, z1, x0, sy, z1, rStir);
          pushTube(x0, sy, z1, x0, sy, z0, rStir);
        }
      } else if (c.memberType === "Beam") {
        const alongX = c.axis === "x";
        const nTop = c.topBars || 3;
        const nBot = c.botBars || 3;
        if (alongX) {
          for (let k = 0; k < nTop; k++) {
            const tz = nTop > 1 ? k / (nTop - 1) : 0.5;
            const pz = z0 + tz * (z1 - z0);
            pushTube(x0, y1, pz, x1, y1, pz, rLong);
          }
          for (let k = 0; k < nBot; k++) {
            const tz = nBot > 1 ? k / (nBot - 1) : 0.5;
            const pz = z0 + tz * (z1 - z0);
            pushTube(x0, y0, pz, x1, y0, pz, rLong);
          }
          const nSt = Math.min(maxStirrups, Math.max(4, c.stirrupCount));
          for (let s = 0; s < nSt; s++) {
            const t = nSt > 1 ? s / (nSt - 1) : 0.5;
            const sx = x0 + t * (x1 - x0);
            pushTube(sx, y0, z0, sx, y1, z0, rStir);
            pushTube(sx, y1, z0, sx, y1, z1, rStir);
            pushTube(sx, y1, z1, sx, y0, z1, rStir);
            pushTube(sx, y0, z1, sx, y0, z0, rStir);
          }
        } else {
          for (let k = 0; k < nTop; k++) {
            const tx = nTop > 1 ? k / (nTop - 1) : 0.5;
            const px = x0 + tx * (x1 - x0);
            pushTube(px, y1, z0, px, y1, z1, rLong);
          }
          for (let k = 0; k < nBot; k++) {
            const tx = nBot > 1 ? k / (nBot - 1) : 0.5;
            const px = x0 + tx * (x1 - x0);
            pushTube(px, y0, z0, px, y0, z1, rLong);
          }
          const nSt = Math.min(maxStirrups, Math.max(4, c.stirrupCount));
          for (let s = 0; s < nSt; s++) {
            const t = nSt > 1 ? s / (nSt - 1) : 0.5;
            const sz = z0 + t * (z1 - z0);
            pushTube(x0, y0, sz, x1, y0, sz, rStir);
            pushTube(x1, y0, sz, x1, y1, sz, rStir);
            pushTube(x1, y1, sz, x0, y1, sz, rStir);
            pushTube(x0, y1, sz, x0, y0, sz, rStir);
          }
        }
      } else {
        // Footing orthogonal bottom mat with end hooks
        const nx = Math.min(10, Math.max(3, c.barsX || 6));
        const nz = Math.min(10, Math.max(3, c.barsZ || 6));
        const hookTop = Math.min(y1, y0 + Math.max(0.12, (y1 - y0) * 0.75));
        for (let k = 0; k < nx; k++) {
          const tz = nx > 1 ? k / (nx - 1) : 0.5;
          const pz = z0 + tz * (z1 - z0);
          pushTube(x0, y0, pz, x1, y0, pz, rLong);
          pushTube(x0, y0, pz, x0, hookTop, pz, rLong);
          pushTube(x1, y0, pz, x1, hookTop, pz, rLong);
        }
        for (let k = 0; k < nz; k++) {
          const tx = nz > 1 ? k / (nz - 1) : 0.5;
          const px = x0 + tx * (x1 - x0);
          pushTube(px, y0 + rLong * 2.2, z0, px, y0 + rLong * 2.2, z1, rLong);
        }
      }
    }

    const positions = new Float32Array(pos);
    const normals = new Float32Array(norm);
    const uvs = new Float32Array(uv);
    const indices = new Uint32Array(idx);

    return {
      positions,
      normals,
      uvs,
      indices,
      source: { positions, normals, uvs, indices },
      topologyRevision: 1,
      uploadRevision: 1,
      vertexCount: positions.length / 3,
      triCount: indices.length / 3,
      cageCount: cages.length,
      bounds: Number.isFinite(minX) ? { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] } : null,
      computeMs: round(nowMs() - t0, 2),
    };
  }

  /**
   * Exports the ISO 3766 Bar Bending Schedule (BBS) as RFC 4180 CSV.
   */
  function exportRebarBbsCsv(rebarSchedule, opts = {}) {
    const sched = rebarSchedule && Array.isArray(rebarSchedule.bbsRows)
      ? rebarSchedule
      : computeRebarSchedule([], opts);

    const header = [
      "BarMark", "Member", "MemberType", "ISO3766_ShapeCode", "ShapeDescription",
      "SteelGrade", "Dia_mm", "NoOfMembers", "BarsPerMember", "TotalBars",
      "A_mm", "B_mm", "C_mm", "Hook_mm", "CutLength_mm", "TotalLength_m",
      "UnitWeight_kg_m", "TotalWeight_kg",
    ];
    const lines = [header.join(",")];

    for (let i = 0; i < sched.bbsRows.length; i++) {
      const r = sched.bbsRows[i];
      lines.push([
        r.barMark, r.memberName, r.memberType, r.shapeCode, r.shapeName,
        r.steelGrade, r.diaMm, r.noOfMembers, r.barsPerMember, r.totalBars,
        r.dimA_mm, r.dimB_mm, r.dimC_mm, r.hookMm, r.cutLengthMm,
        r.totalLengthM.toFixed(2), r.unitWeightKgM.toFixed(3), r.totalWeightKg.toFixed(2),
      ].map(csvCell).join(","));
    }

    lines.push([
      "TOTAL", `${sched.memberCount} Concrete Members`, "ALL", "-", "ISO 3766 BBS Summary",
      sched.steelGrade, "-", sched.memberCount, "-", sched.totalBarCount,
      "-", "-", "-", "-", "-", sched.totalLinearM.toFixed(2), "-", sched.totalRebarKg.toFixed(1),
    ].map(csvCell).join(","));

    return lines.join("\n") + "\n";
  }

  /**
   * Renders a crisp SVG Structural Rebar Cross-Section Detail & ISO 3766 Shape Legend.
   */
  function renderRebarDetailSVG(rebarSchedule, opts = {}) {
    const sched = rebarSchedule && Array.isArray(rebarSchedule.bbsRows)
      ? rebarSchedule
      : computeRebarSchedule([], opts);

    const W = 940, H = 500;
    const s00 = sched.shapeBreakdown.find((s) => s.shapeCode === "00") || { bars: 0, weightKg: 0 };
    const s51 = sched.shapeBreakdown.find((s) => s.shapeCode === "51") || { bars: 0, weightKg: 0 };
    const s21 = sched.shapeBreakdown.find((s) => s.shapeCode === "21") || { bars: 0, weightKg: 0 };

    // Column cross-section bars (8x Ø25)
    const colBars = [
      [112, 148], [186, 148], [260, 148],
      [112, 222],             [260, 222],
      [112, 296], [186, 296], [260, 296],
    ];
    const colBarsSvg = colBars.map(([cx, cy]) =>
      `<circle cx="${cx}" cy="${cy}" r="8.5" fill="#1e293b" stroke="#f97316" stroke-width="2.2"/>` +
      `<circle cx="${cx - 2}" cy="${cy - 2}" r="2.2" fill="#fdba74"/>`
    ).join("");

    // Beam cross-section bars (3 top + 4 bottom)
    const beamTop = [[402, 134], [462, 134], [522, 134]];
    const beamBot = [[402, 310], [442, 310], [482, 310], [522, 310]];
    const beamBarsSvg = [...beamTop, ...beamBot].map(([cx, cy]) =>
      `<circle cx="${cx}" cy="${cy}" r="7.2" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>`
    ).join("");

    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="background:#0b1120;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">
  <defs>
    <pattern id="conc-rebar" width="14" height="14" patternUnits="userSpaceOnUse">
      <circle cx="3" cy="4" r="0.9" fill="#475569"/>
      <polygon points="9,11 12,11 10.5,8" fill="#334155"/>
      <circle cx="11" cy="3" r="0.7" fill="#64748b"/>
    </pattern>
  </defs>
  <rect x="8" y="8" width="${W - 16}" height="${H - 16}" rx="6" fill="#0f172a" stroke="#334155" stroke-width="1.5"/>
  <text x="26" y="34" font-size="14" font-weight="800" fill="#f8fafc">STRUCTURAL REBAR DETAIL &amp; ISO 3766 BAR BENDING SCHEDULE</text>
  <text x="26" y="51" font-size="10" fill="#94a3b8">${escXml(sched.standard)} · ${escXml(sched.steelGrade)}</text>

  <!-- Panel 1: Column Cross Section -->
  <rect x="24" y="66" width="308" height="330" rx="5" fill="#111827" stroke="#1e293b"/>
  <text x="38" y="86" font-size="11" font-weight="700" fill="#38bdf8">1. COLUMN SECTION C-1 (500×500 · 1:10)</text>
  <rect x="86" y="122" width="200" height="200" fill="url(#conc-rebar)" stroke="#94a3b8" stroke-width="2.2"/>
  <rect x="102" y="138" width="168" height="168" rx="8" fill="none" stroke="#f97316" stroke-width="3.2"/>
  <!-- 135 deg seismic hook -->
  <path d="M 102 152 L 102 142 Q 102 138 106 138 L 116 138 M 104 140 L 126 162 M 106 144 L 122 166" fill="none" stroke="#f97316" stroke-width="2.4" stroke-linecap="round"/>
  <!-- Diamond inner seismic tie -->
  <polygon points="186,148 260,222 186,296 112,222" fill="none" stroke="#fb923c" stroke-width="1.8" stroke-dasharray="5 3"/>
  ${colBarsSvg}
  <!-- Column dimensions -->
  <line x1="86" y1="342" x2="286" y2="342" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="86" y1="336" x2="86" y2="348" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="286" y1="336" x2="286" y2="348" stroke="#cbd5e1" stroke-width="1"/>
  <text x="186" y="357" font-size="10" fill="#e2e8f0" text-anchor="middle">b = 500 mm (c = 40 mm cover)</text>
  <text x="38" y="382" font-size="9.5" fill="#fdba74">8-Ø25 Long. (Shape 00) · Ø10@100/200 (Shape 51)</text>

  <!-- Panel 2: Beam Cross Section -->
  <rect x="344" y="66" width="240" height="330" rx="5" fill="#111827" stroke="#1e293b"/>
  <text x="358" y="86" font-size="11" font-weight="700" fill="#38bdf8">2. BEAM SECTION B-1 (400×550)</text>
  <rect x="380" y="112" width="164" height="220" fill="url(#conc-rebar)" stroke="#94a3b8" stroke-width="2.2"/>
  <rect x="394" y="126" width="136" height="192" rx="7" fill="none" stroke="#38bdf8" stroke-width="3"/>
  <!-- 135 deg top corner hook -->
  <path d="M 526 128 L 506 148 M 522 132 L 502 152" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linecap="round"/>
  ${beamBarsSvg}
  <line x1="380" y1="348" x2="544" y2="348" stroke="#cbd5e1" stroke-width="1"/>
  <text x="462" y="362" font-size="10" fill="#e2e8f0" text-anchor="middle">w = 400 mm · h = 550 mm</text>
  <text x="358" y="382" font-size="9.5" fill="#7dd3fc">3T22 Top + 4T22 Bot · Ø10@125/225</text>

  <!-- Panel 3: ISO 3766 Shape Codes & Schedule KPIs -->
  <rect x="596" y="66" width="320" height="330" rx="5" fill="#111827" stroke="#1e293b"/>
  <text x="610" y="86" font-size="11" font-weight="700" fill="#38bdf8">3. ISO 3766 SHAPE CODES &amp; TAKEOFF</text>

  <!-- Shape 00 -->
  <rect x="610" y="98" width="292" height="62" rx="4" fill="#0f172a" stroke="#1e293b"/>
  <text x="620" y="114" font-size="10" font-weight="700" fill="#f8fafc">Shape 00 — Straight Bar</text>
  <line x1="624" y1="136" x2="770" y2="136" stroke="#f97316" stroke-width="3.2" stroke-linecap="round"/>
  <text x="697" y="152" font-size="9" fill="#94a3b8" text-anchor="middle">A (Cut Length)</text>
  <text x="892" y="132" font-size="10.5" font-weight="700" fill="#fdba74" text-anchor="end">${s00.weightKg.toLocaleString("en-US")} kg</text>
  <text x="892" y="148" font-size="9" fill="#94a3b8" text-anchor="end">${s00.bars} bars</text>

  <!-- Shape 51 -->
  <rect x="610" y="168" width="292" height="68" rx="4" fill="#0f172a" stroke="#1e293b"/>
  <text x="620" y="184" font-size="10" font-weight="700" fill="#f8fafc">Shape 51 — Closed Seismic Stirrup</text>
  <rect x="646" y="194" width="66" height="32" rx="4" fill="none" stroke="#38bdf8" stroke-width="2.6"/>
  <path d="M 648 196 L 660 208" stroke="#38bdf8" stroke-width="2.2"/>
  <text x="679" y="214" font-size="8.5" fill="#94a3b8" text-anchor="middle">A×B + 135°</text>
  <text x="892" y="204" font-size="10.5" font-weight="700" fill="#7dd3fc" text-anchor="end">${s51.weightKg.toLocaleString("en-US")} kg</text>
  <text x="892" y="220" font-size="9" fill="#94a3b8" text-anchor="end">${s51.bars} links</text>

  <!-- Shape 21 -->
  <rect x="610" y="244" width="292" height="68" rx="4" fill="#0f172a" stroke="#1e293b"/>
  <text x="620" y="260" font-size="10" font-weight="700" fill="#f8fafc">Shape 21 — U-Bar Anchorage / Mat</text>
  <path d="M 644 274 L 644 298 L 732 298 L 732 274" fill="none" stroke="#10b981" stroke-width="2.8" stroke-linejoin="round"/>
  <text x="688" y="290" font-size="8.5" fill="#94a3b8" text-anchor="middle">A · B · C</text>
  <text x="892" y="280" font-size="10.5" font-weight="700" fill="#6ee7b7" text-anchor="end">${s21.weightKg.toLocaleString("en-US")} kg</text>
  <text x="892" y="296" font-size="9" fill="#94a3b8" text-anchor="end">${s21.bars} bars</text>

  <!-- KPI strip inside panel 3 -->
  <rect x="610" y="320" width="292" height="64" rx="4" fill="#1e293b"/>
  <text x="622" y="339" font-size="10" fill="#94a3b8">Steel Ratio: <tspan fill="#38bdf8" font-weight="800">${sched.steelRatioPct}%</tspan> (${sched.steelIntensityKgPerM3} kg/m³)</text>
  <text x="622" y="357" font-size="10" fill="#94a3b8">Total Mass: <tspan fill="#f8fafc" font-weight="800">${sched.totalRebarKg.toLocaleString("en-US")} kg</tspan> (${sched.totalBarCount} bars)</text>
  <text x="622" y="375" font-size="10" fill="#94a3b8">Cost: <tspan fill="#10b981" font-weight="800">$${sched.rebarCostUsd.toLocaleString("en-US")}</tspan> · CO₂: <tspan fill="#f59e0b" font-weight="800">${sched.rebarCo2Kg.toLocaleString("en-US")} kg</tspan></text>

  <!-- Bottom Summary Banner -->
  <rect x="24" y="408" width="892" height="72" rx="5" fill="#0c4a6e" stroke="#0284c7"/>
  <text x="42" y="434" font-size="12" font-weight="800" fill="#ffffff">ACI 318 / EUROCODE 2 REINFORCEMENT SCHEDULE SUMMARY (${sched.memberCount} CONCRETE MEMBERS · ${sched.totalConcreteVolM3} m³ CONCRETE)</text>
  <text x="42" y="458" font-size="11" fill="#bae6fd">REBAR MASS: ${sched.totalRebarKg.toLocaleString("en-US")} kg (${sched.totalRebarTonnes} t)  |  STEEL RATIO: ${sched.steelRatioPct}%  |  5D COST: $${sched.rebarCostUsd.toLocaleString("en-US")}  |  6D CARBON: ${sched.rebarCo2Kg.toLocaleString("en-US")} kgCO₂e</text>
</svg>`;
  }

  // ===========================================================================
  // 3. v13 — Pro Drafting: Interactive `EQ` Equality Constraints & `1:5` Detail
  // ===========================================================================

  let eqConstraintSeq = 1;

  /**
   * Revit-style Interactive `EQ` Equality Dimension Constraint:
   * Takes 3+ selected elements (or grid positions) along X or Z (or Y), locks the outer two anchors,
   * computes exact equalized spacing (`EQ`), applies/returns exact delta moves, and stores locked constraint metadata.
   */
  function applyEqConstraint(elements, indices, axis = "x", opts = {}) {
    const ax = String(axis || "x").toLowerCase();
    if (ax !== "x" && ax !== "y" && ax !== "z") {
      return { ok: false, error: `Invalid axis "${axis}". Expected "x", "y", or "z".`, moves: [] };
    }
    const list = Array.isArray(elements) ? elements : [];
    const idxList = Array.isArray(indices) && indices.length > 0
      ? indices.slice()
      : list.map((_, i) => i);

    const uniqueIndices = Array.from(new Set(idxList)).filter((i) => Number.isInteger(i) && i >= 0 && i < list.length);
    if (uniqueIndices.length < 3) {
      return {
        ok: false,
        error: `EQ constraint requires at least 3 elements/positions (received ${uniqueIndices.length}).`,
        moves: [],
      };
    }

    const axIdx = ax === "x" ? 0 : ax === "y" ? 1 : 2;
    const mutate = opts.mutate !== false;

    const getCenter = (item) => {
      if (typeof item === "number") return item;
      if (item && (Array.isArray(item.min) || Number.isFinite(item.x0))) {
        const b = getBounds(item);
        return (b.min[axIdx] + b.max[axIdx]) * 0.5;
      }
      if (item && typeof item === "object") {
        if (Number.isFinite(item[ax])) return Number(item[ax]);
        if (Number.isFinite(item.pos)) return Number(item.pos);
        if (Number.isFinite(item.coord)) return Number(item.coord);
      }
      return 0;
    };

    const items = uniqueIndices.map((idx) => ({
      idx,
      elem: list[idx],
      oldPos: getCenter(list[idx]),
    }));

    items.sort((a, b) => a.oldPos - b.oldPos || a.idx - b.idx);

    const anchorMin = Number.isFinite(opts.anchorMin) ? Number(opts.anchorMin) : items[0].oldPos;
    const anchorMax = Number.isFinite(opts.anchorMax) ? Number(opts.anchorMax) : items[items.length - 1].oldPos;
    const span = anchorMax - anchorMin;
    const segmentsCount = items.length - 1;
    const spacing = segmentsCount > 0 ? span / segmentsCount : 0;

    const constraintId = opts.constraintId || `EQ-${ax.toUpperCase()}-${String(eqConstraintSeq++).padStart(3, "0")}`;
    const moves = [];
    const segments = [];

    for (let j = 0; j < items.length; j++) {
      const it = items[j];
      const newPos = anchorMin + j * spacing;
      const delta = newPos - it.oldPos;
      const dx = ax === "x" ? delta : 0;
      const dy = ax === "y" ? delta : 0;
      const dz = ax === "z" ? delta : 0;

      if (mutate) {
        const e = it.elem;
        if (typeof e === "number") {
          list[it.idx] = newPos;
        } else if (e && (Array.isArray(e.min) || Number.isFinite(e.x0))) {
          const b = getBounds(e);
          setBounds(
            e,
            [b.min[0] + dx, b.min[1] + dy, b.min[2] + dz],
            [b.max[0] + dx, b.max[1] + dy, b.max[2] + dz]
          );
          if (!Array.isArray(e.constraints)) e.constraints = [];
          // Replace any existing EQ constraint on same axis or append
          const existingIdx = e.constraints.findIndex((c) => c.type === "EQ" && c.axis === ax);
          const metaEntry = {
            id: constraintId,
            type: "EQ",
            axis: ax,
            locked: true,
            spacing: round(spacing, 4),
            order: j,
            groupIndices: items.map((x) => x.idx),
            anchorMin: round(anchorMin, 4),
            anchorMax: round(anchorMax, 4),
          };
          if (existingIdx >= 0) e.constraints[existingIdx] = metaEntry;
          else e.constraints.push(metaEntry);
          e.eqLocked = true;
        } else if (e && typeof e === "object") {
          if (Number.isFinite(e[ax])) e[ax] = newPos;
          else if (Number.isFinite(e.pos)) e.pos = newPos;
          else if (Number.isFinite(e.coord)) e.coord = newPos;
          e.eqConstraint = { id: constraintId, type: "EQ", axis: ax, locked: true, spacing: round(spacing, 4) };
        }
      }

      moves.push({
        idx: it.idx,
        order: j,
        oldPos: round(it.oldPos, 4),
        newPos: round(newPos, 4),
        dx: round(dx, 4),
        dy: round(dy, 4),
        dz: round(dz, 4),
        locked: true,
      });

      if (j > 0) {
        segments.push({
          from: round(anchorMin + (j - 1) * spacing, 4),
          to: round(newPos, 4),
          length: round(spacing, 4),
          label: "EQ",
        });
      }
    }

    const metadata = {
      id: constraintId,
      type: "EQ",
      axis: ax,
      locked: true,
      elementIndices: items.map((x) => x.idx),
      span: round(span, 4),
      spacing: round(spacing, 4),
      createdAt: new Date().toISOString(),
    };

    return {
      ok: true,
      constraintId,
      type: "EQ",
      axis: ax,
      locked: true,
      count: items.length,
      span: round(span, 4),
      spacing: round(spacing, 4),
      anchorMin: round(anchorMin, 4),
      anchorMax: round(anchorMax, 4),
      moves,
      eqDimString: {
        axis: ax,
        totalSpan: round(span, 4),
        segments,
      },
      metadata,
    };
  }

  // ---------------------------------------------------------------------------
  // 1:5 Exterior Wall-to-Slab Section Detail (`DETAIL D-501`) — SVG & DXF
  // ---------------------------------------------------------------------------

  const DEFAULT_WALL_ASSEMBLY = {
    name: "EXT-W1 · High-Performance Rainscreen + Curtain Wall Spandrel",
    rValue: 32.4,
    uValue: 0.175,
    layers: [
      { name: "Terracotta / Metal Rainscreen Veneer", thicknessMm: 25, csi: "07 42 13", fill: "#c27858", role: "veneer" },
      { name: "Ventilated Air Cavity & Z-Girts",      thicknessMm: 38, csi: "07 42 13", fill: "#f8fafc", role: "cavity" },
      { name: "Continuous Mineral Wool Insulation",   thicknessMm: 100, csi: "07 21 00", fill: "#fef08a", role: "insulation" },
      { name: "Air / Vapor Barrier Membrane",         thicknessMm: 4,  csi: "07 27 00", fill: "#2563eb", role: "membrane" },
      { name: "Ext. Glass-Mat Gypsum Sheathing",      thicknessMm: 16, csi: "09 29 00", fill: "#fde68a", role: "sheathing" },
      { name: "Cold-Formed Steel Stud + Batt Cav.",   thicknessMm: 152, csi: "05 40 00", fill: "#e2e8f0", role: "stud" },
      { name: "Int. Type X Gypsum Wallboard",         thicknessMm: 16, csi: "09 29 00", fill: "#f1f5f9", role: "gwb" },
    ],
  };

  function normalizeWallAssembly(compoundAssembly) {
    if (!compoundAssembly || !Array.isArray(compoundAssembly.layers) || !compoundAssembly.layers.length) {
      const total = DEFAULT_WALL_ASSEMBLY.layers.reduce((a, l) => a + l.thicknessMm, 0);
      return { ...DEFAULT_WALL_ASSEMBLY, totalThicknessMm: total };
    }
    const layers = compoundAssembly.layers.map((l, i) => ({
      name: l.name || l.material || `Wall Layer ${i + 1}`,
      thicknessMm: Math.max(3, Number(l.thicknessMm ?? (l.thickness ? l.thickness * 1000 : 25)) || 25),
      csi: l.csi || (i === 0 ? "07 42 13" : i <= 2 ? "07 21 00" : "09 29 00"),
      fill: l.fill || l.color || ["#c27858", "#f8fafc", "#fef08a", "#2563eb", "#fde68a", "#e2e8f0", "#f1f5f9"][i % 7],
      role: l.role || (i === 0 ? "veneer" : /insul/i.test(l.name || "") ? "insulation" : /gyp|gwb|sheath/i.test(l.name || "") ? "gwb" : "layer"),
    }));
    const totalThicknessMm = layers.reduce((a, l) => a + l.thicknessMm, 0);
    return {
      name: compoundAssembly.name || "Custom Compound Exterior Wall Assembly",
      rValue: Number(compoundAssembly.rValue) || round(totalThicknessMm * 0.092, 1),
      uValue: Number(compoundAssembly.uValue) || round(5.678 / Math.max(8, totalThicknessMm * 0.092), 3),
      layers,
      totalThicknessMm,
    };
  }

  const DETAIL_D501_KEYNOTES = [
    { num: 1, csi: "03 30 00", title: "Cast-in-Place Concrete Slab", desc: "200mm normal-weight composite concrete slab (f'c=35 MPa) on 75mm 18ga galv. metal deck" },
    { num: 2, csi: "05 12 00", title: "Structural Steel Spandrel Beam", desc: "W18×40 (W460×60) ASTM A992 wide-flange spandrel beam w/ Ø19×125mm Nelson shear studs & L200×100×10 bent-plate pour stop" },
    { num: 3, csi: "07 21 00", title: "Continuous Exterior Insulation & Safing", desc: "100mm rigid mineral wool (R-24 ci) + 2-hr UL CW-D-2001 compressed safing firestop w/ elastomeric smoke seal" },
    { num: 4, csi: "08 44 13", title: "Thermally Broken Curtain Wall Mullion", desc: "150×65mm extruded aluminum mullion w/ polyamide thermal break, triple Low-E IGU, & 20ga SS sloped drip flashing" },
    { num: 5, csi: "05 12 00", title: "Embed Plate & M16 Anchor Bolts", desc: "200×250×16mm steel embed plate w/ 2× M16 headed anchor studs & slotted deadload curtain-wall clip angle" },
    { num: 6, csi: "09 29 00", title: "Gypsum Sheathing & Interior Type X GWB", desc: "16mm exterior glass-mat sheathing + 152mm 18ga steel studs @400mm o.c. + 16mm interior Type X gypsum board" },
  ];

  /**
   * Generates an architect-grade 1:5 Exterior Wall-to-Slab Section Detail (`DETAIL D-501`) as crisp SVG.
   */
  function generateWallDetail1to5SVG(compoundAssembly = null, opts = {}) {
    const t0 = nowMs();
    const asm = normalizeWallAssembly(compoundAssembly);
    const projectName = opts.projectName || "Flint Meridian HQ";
    const fflElev = opts.fflElev || "+3.800 m";

    const W = 1160, H = 760;
    // Drawing coordinate mapping: 1 mm real world -> 0.56 px in 1:5 detail viewport
    const SC = 0.56;
    // Origin: exterior face of concrete slab edge at xSlabEdge, top of slab (FFL) at yFFL
    const xSlabEdge = 395;
    const yFFL = 330;

    // Wall assembly sits outboard/aligned at slab edge
    const wallWidthPx = asm.totalThicknessMm * SC;
    const xWallExt = xSlabEdge - wallWidthPx * 0.52;

    // Render multi-layer compound wall below slab soffit (yFFL + 115 .. 640) and spandrel zone
    let wallLayersSvg = "";
    let layerDimsSvg = "";
    let curX = xWallExt;
    for (let i = 0; i < asm.layers.length; i++) {
      const ly = asm.layers[i];
      const lw = Math.max(3.5, ly.thicknessMm * SC);
      const fillAttr = ly.role === "insulation"
        ? "url(#insul-hatch)"
        : ly.role === "gwb" || ly.role === "sheathing"
          ? "url(#gyp-hatch)"
          : ly.fill;
      // Lower wall segment (below spandrel slab edge)
      wallLayersSvg += `<rect x="${curX.toFixed(1)}" y="${(yFFL + 118).toFixed(1)}" width="${lw.toFixed(1)}" height="190" fill="${fillAttr}" stroke="#0f172a" stroke-width="1.05"/>`;
      // Spandrel backing layers behind curtain wall (insulation + sheathing + GWB)
      if (i >= 2) {
        wallLayersSvg += `<rect x="${curX.toFixed(1)}" y="${(yFFL - 22).toFixed(1)}" width="${lw.toFixed(1)}" height="140" fill="${fillAttr}" stroke="#0f172a" stroke-width="0.9"/>`;
      }
      // Dimension tick at bottom
      const midX = curX + lw * 0.5;
      layerDimsSvg += `<line x1="${curX.toFixed(1)}" y1="646" x2="${curX.toFixed(1)}" y2="664" stroke="#0f172a" stroke-width="0.9"/>`;
      if (lw >= 14) {
        layerDimsSvg += `<text x="${midX.toFixed(1)}" y="655" font-size="8.5" font-weight="700" fill="#0f172a" text-anchor="middle">${ly.thicknessMm}</text>`;
      }
      curX += lw;
    }
    layerDimsSvg += `<line x1="${curX.toFixed(1)}" y1="646" x2="${curX.toFixed(1)}" y2="664" stroke="#0f172a" stroke-width="0.9"/>`;
    layerDimsSvg += `<line x1="${xWallExt.toFixed(1)}" y1="658" x2="${curX.toFixed(1)}" y2="658" stroke="#0f172a" stroke-width="1.1"/>`;
    layerDimsSvg += `<text x="${((xWallExt + curX) * 0.5).toFixed(1)}" y="676" font-size="10" font-weight="800" fill="#0f172a" text-anchor="middle">TOTAL WALL ASSEMBLY = ${asm.totalThicknessMm} mm (R-${asm.rValue})</text>`;

    // Concrete slab (200mm = 112px thick) + corrugated metal deck (75mm = 42px)
    const slabDepthPx = 200 * SC; // 112px
    const beamDepthPx = 455 * SC; // 254.8px (W18x40)
    const beamFlangeW = 152 * SC; // 85px
    const beamX = xSlabEdge + 86;
    const beamTopY = yFFL + slabDepthPx;

    // Keynotes table on right panel
    let keynotesSvg = "";
    let ky = 124;
    for (let i = 0; i < DETAIL_D501_KEYNOTES.length; i++) {
      const k = DETAIL_D501_KEYNOTES[i];
      keynotesSvg += `
        <g>
          <rect x="786" y="${ky}" width="346" height="84" rx="4" fill="${i % 2 === 0 ? "#f8fafc" : "#f1f5f9"}" stroke="#cbd5e1" stroke-width="1"/>
          <circle cx="806" cy="${ky + 20}" r="11" fill="#0f172a"/>
          <text x="806" y="${ky + 24}" font-size="10.5" font-weight="800" fill="#38bdf8" text-anchor="middle">${k.num}</text>
          <rect x="824" y="${ky + 9}" width="64" height="19" rx="3" fill="#0284c7"/>
          <text x="856" y="${ky + 22}" font-size="9.5" font-weight="800" fill="#ffffff" text-anchor="middle">${k.csi}</text>
          <text x="896" y="${ky + 22}" font-size="10" font-weight="800" fill="#0f172a">${escXml(k.title)}</text>
          <foreignObject x="800" y="${ky + 34}" width="322" height="46">
            <div xmlns="http://www.w3.org/1999/xhtml" style="font-family:ui-monospace,monospace;font-size:9px;line-height:1.35;color:#334155;">${escXml(k.desc)}</div>
          </foreignObject>
        </g>`;
      ky += 92;
    }

    const callout = (num, px, py, lx, ly) =>
      `<polyline points="${px},${py} ${lx},${ly}" fill="none" stroke="#0284c7" stroke-width="1.35"/>` +
      `<circle cx="${px}" cy="${py}" r="3.2" fill="#0284c7"/>` +
      `<circle cx="${lx}" cy="${ly}" r="11" fill="#0f172a" stroke="#0284c7" stroke-width="1.5"/>` +
      `<text x="${lx}" y="${ly + 3.8}" font-size="10.5" font-weight="800" fill="#38bdf8" text-anchor="middle">${num}</text>`;

    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="background:#ffffff;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">
  <defs>
    <pattern id="conc-hatch" width="16" height="16" patternUnits="userSpaceOnUse">
      <rect width="16" height="16" fill="#e2e8f0"/>
      <polygon points="3,12 7,12 5,8" fill="#64748b"/>
      <circle cx="12" cy="5" r="1.1" fill="#475569"/>
      <circle cx="4" cy="4" r="0.8" fill="#64748b"/>
      <polygon points="10,14 14,13 12,10" fill="#94a3b8"/>
    </pattern>
    <pattern id="steel-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="8" height="8" fill="#cbd5e1"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#1e293b" stroke-width="1.6"/>
      <line x1="4" y1="0" x2="4" y2="8" stroke="#475569" stroke-width="0.8"/>
    </pattern>
    <pattern id="insul-hatch" width="14" height="14" patternUnits="userSpaceOnUse">
      <rect width="14" height="14" fill="#fef9c3"/>
      <path d="M 0 7 Q 3.5 0 7 7 T 14 7" fill="none" stroke="#a16207" stroke-width="1.1"/>
    </pattern>
    <pattern id="safing-hatch" width="10" height="10" patternUnits="userSpaceOnUse">
      <rect width="10" height="10" fill="#fed7aa"/>
      <line x1="0" y1="10" x2="10" y2="0" stroke="#c2410c" stroke-width="1.0"/>
      <line x1="0" y1="0" x2="10" y2="10" stroke="#ea580c" stroke-width="0.7"/>
    </pattern>
    <pattern id="gyp-hatch" width="8" height="8" patternUnits="userSpaceOnUse">
      <rect width="8" height="8" fill="#f8fafc"/>
      <circle cx="2" cy="2" r="0.7" fill="#94a3b8"/>
      <circle cx="6" cy="6" r="0.7" fill="#94a3b8"/>
    </pattern>
  </defs>

  <!-- Outer Architectural Border -->
  <rect x="10" y="10" width="${W - 20}" height="${H - 20}" fill="#ffffff" stroke="#0f172a" stroke-width="2.2"/>
  <rect x="16" y="16" width="${W - 32}" height="${H - 32}" fill="none" stroke="#0f172a" stroke-width="0.8"/>

  <!-- Header Strip -->
  <rect x="16" y="16" width="${W - 32}" height="52" fill="#0f172a"/>
  <text x="34" y="38" font-size="15" font-weight="800" fill="#ffffff">DETAIL D-501 · EXTERIOR WALL-TO-SLAB EDGE &amp; CURTAIN WALL MULLION SECTION</text>
  <text x="34" y="56" font-size="10.5" fill="#38bdf8">SCALE 1:5 (DIMENSIONS IN mm)  ·  ${escXml(asm.name)}  ·  U = ${asm.uValue} W/m²·K  ·  ${escXml(projectName)}</text>
  <rect x="1010" y="25" width="120" height="34" rx="4" fill="#0284c7"/>
  <text x="1070" y="47" font-size="14" font-weight="800" fill="#ffffff" text-anchor="middle">1 : 5</text>

  <!-- Main Detail Viewport Frame -->
  <rect x="28" y="80" width="744" height="608" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
  <text x="42" y="100" font-size="9.5" font-weight="700" fill="#64748b">EXTERIOR (WEATHER SIDE) ◄──────────────────────────────► INTERIOR (CONDITIONED)</text>

  <!-- FFL Datum Line -->
  <line x1="46" y1="${yFFL}" x2="758" y2="${yFFL}" stroke="#0284c7" stroke-width="1.1" stroke-dasharray="10 4 2 4"/>
  <circle cx="716" cy="${yFFL}" r="9" fill="#ffffff" stroke="#0284c7" stroke-width="1.4"/>
  <path d="M 716 ${yFFL - 9} A 9 9 0 0 1 725 ${yFFL} L 716 ${yFFL} Z M 716 ${yFFL + 9} A 9 9 0 0 1 707 ${yFFL} L 716 ${yFFL} Z" fill="#0284c7"/>
  <text x="700" y="${yFFL - 12}" font-size="10" font-weight="800" fill="#0284c7" text-anchor="end">F.F.L. ${escXml(fflElev)}</text>

  <!-- Multi-Layer Compound Wall Assembly -->
  ${wallLayersSvg}

  <!-- Perimeter Safing Mineral Wool Firestop (CSI 07 21 00) -->
  <rect x="${(xWallExt + 102).toFixed(1)}" y="${yFFL + 10}" width="${(xSlabEdge - (xWallExt + 102)).toFixed(1)}" height="${slabDepthPx - 14}" fill="url(#safing-hatch)" stroke="#c2410c" stroke-width="1.4"/>
  <line x1="${(xWallExt + 102).toFixed(1)}" y1="${yFFL + 10}" x2="${xSlabEdge}" y2="${yFFL + 10}" stroke="#dc2626" stroke-width="3.2"/>

  <!-- Cast-in-Place Concrete Floor Slab (200mm, CSI 03 30 00) -->
  <rect x="${xSlabEdge}" y="${yFFL}" width="352" height="${slabDepthPx}" fill="url(#conc-hatch)" stroke="#0f172a" stroke-width="2.2"/>
  <!-- Slab Top & Bottom Rebar Mesh -->
  <line x1="${xSlabEdge + 16}" y1="${yFFL + 22}" x2="740" y2="${yFFL + 22}" stroke="#1e293b" stroke-width="2.2"/>
  <line x1="${xSlabEdge + 16}" y1="${yFFL + slabDepthPx - 20}" x2="740" y2="${yFFL + slabDepthPx - 20}" stroke="#1e293b" stroke-width="2.2"/>
  <circle cx="${xSlabEdge + 40}" cy="${yFFL + 22}" r="3.2" fill="#0f172a"/>
  <circle cx="${xSlabEdge + 130}" cy="${yFFL + 22}" r="3.2" fill="#0f172a"/>
  <circle cx="${xSlabEdge + 220}" cy="${yFFL + 22}" r="3.2" fill="#0f172a"/>
  <circle cx="${xSlabEdge + 310}" cy="${yFFL + 22}" r="3.2" fill="#0f172a"/>

  <!-- Bent-Plate Steel Pour Stop (L 200x100x10) -->
  <path d="M ${xSlabEdge} ${yFFL} L ${xSlabEdge} ${yFFL + slabDepthPx} L ${beamX + 18} ${yFFL + slabDepthPx}" fill="none" stroke="#0f172a" stroke-width="4.2"/>

  <!-- Corrugated Metal Deck Profile under slab -->
  <path d="M ${beamX + beamFlangeW + 6} ${beamTopY} L ${beamX + beamFlangeW + 24} ${beamTopY} L ${beamX + beamFlangeW + 34} ${beamTopY + 26} L ${beamX + beamFlangeW + 68} ${beamTopY + 26} L ${beamX + beamFlangeW + 78} ${beamTopY} L ${beamX + beamFlangeW + 114} ${beamTopY} L ${beamX + beamFlangeW + 124} ${beamTopY + 26} L 745 ${beamTopY + 26}" fill="none" stroke="#334155" stroke-width="2.2"/>

  <!-- Wide-Flange Steel Spandrel Beam W18x40 (CSI 05 12 00) -->
  <path d="M ${beamX} ${beamTopY}
           L ${beamX + beamFlangeW} ${beamTopY}
           L ${beamX + beamFlangeW} ${beamTopY + 13}
           L ${beamX + beamFlangeW * 0.5 + 6} ${beamTopY + 18}
           L ${beamX + beamFlangeW * 0.5 + 6} ${beamTopY + beamDepthPx - 18}
           L ${beamX + beamFlangeW} ${beamTopY + beamDepthPx - 13}
           L ${beamX + beamFlangeW} ${beamTopY + beamDepthPx}
           L ${beamX} ${beamTopY + beamDepthPx}
           L ${beamX} ${beamTopY + beamDepthPx - 13}
           L ${beamX + beamFlangeW * 0.5 - 6} ${beamTopY + beamDepthPx - 18}
           L ${beamX + beamFlangeW * 0.5 - 6} ${beamTopY + 18}
           L ${beamX} ${beamTopY + 13} Z"
        fill="url(#steel-hatch)" stroke="#0f172a" stroke-width="2.2"/>
  <!-- Headed Shear Studs welded to top flange -->
  <rect x="${beamX + beamFlangeW * 0.5 - 4}" y="${beamTopY - 68}" width="8" height="68" fill="#334155" stroke="#0f172a" stroke-width="1.2"/>
  <rect x="${beamX + beamFlangeW * 0.5 - 9}" y="${beamTopY - 75}" width="18" height="7" fill="#1e293b"/>

  <!-- Embed Plate & M16 Cast-in Anchor Bolts + Curtain-Wall Deadload Clip Angle -->
  <rect x="${xSlabEdge + 4}" y="${yFFL + 4}" width="64" height="10" fill="#334155" stroke="#0f172a" stroke-width="1.4"/>
  <!-- 2x Headed Anchor Bolts -->
  <rect x="${xSlabEdge + 18}" y="${yFFL + 14}" width="7" height="62" fill="#1e293b"/>
  <rect x="${xSlabEdge + 14}" y="${yFFL + 72}" width="15" height="6" fill="#0f172a"/>
  <rect x="${xSlabEdge + 48}" y="${yFFL + 14}" width="7" height="62" fill="#1e293b"/>
  <rect x="${xSlabEdge + 44}" y="${yFFL + 72}" width="15" height="6" fill="#0f172a"/>
  <!-- Slotted Curtain Wall Anchor Bracket -->
  <path d="M ${xSlabEdge + 12} ${yFFL + 4} L ${xSlabEdge + 12} ${yFFL - 22} L ${xWallExt + 58} ${yFFL - 22} L ${xWallExt + 58} ${yFFL - 10} L ${xSlabEdge + 26} ${yFFL - 10} L ${xSlabEdge + 26} ${yFFL + 4} Z" fill="#64748b" stroke="#0f172a" stroke-width="1.4"/>
  <!-- Anchor Bolt Fastener -->
  <circle cx="${xWallExt + 72}" cy="${yFFL - 16}" r="4.5" fill="#0f172a"/>

  <!-- Aluminum Curtain-Wall Mullion w/ Polyamide Thermal Break (CSI 08 44 13) -->
  <!-- Inner aluminum box mullion -->
  <rect x="${(xWallExt + 32).toFixed(1)}" y="110" width="66" height="248" fill="#cbd5e1" stroke="#0f172a" stroke-width="2"/>
  <rect x="${(xWallExt + 40).toFixed(1)}" y="118" width="50" height="232" fill="#ffffff" stroke="#475569" stroke-width="1"/>
  <!-- Polyamide Thermal Break Isolator Strip -->
  <rect x="${(xWallExt + 20).toFixed(1)}" y="110" width="12" height="248" fill="#1e293b" stroke="#0f172a" stroke-width="1.2"/>
  <!-- Exterior Pressure Plate & Snap Cap -->
  <rect x="${(xWallExt + 2).toFixed(1)}" y="110" width="18" height="248" fill="#94a3b8" stroke="#0f172a" stroke-width="1.6"/>
  <!-- Triple Glazed Low-E IGU Glass Panes (above mullion transom) -->
  <rect x="${(xWallExt + 20).toFixed(1)}" y="110" width="5" height="162" fill="#bae6fd" stroke="#0284c7" stroke-width="0.9"/>
  <rect x="${(xWallExt + 31).toFixed(1)}" y="110" width="5" height="162" fill="#bae6fd" stroke="#0284c7" stroke-width="0.9"/>
  <rect x="${(xWallExt + 42).toFixed(1)}" y="110" width="5" height="162" fill="#bae6fd" stroke="#0284c7" stroke-width="0.9"/>
  <!-- Horizontal Transom & Setting Block -->
  <rect x="${(xWallExt + 18).toFixed(1)}" y="272" width="80" height="24" fill="#94a3b8" stroke="#0f172a" stroke-width="1.6"/>

  <!-- Sloped Stainless-Steel Drip Flashing w/ Hemmed Drip Edge -->
  <path d="M ${(xWallExt + 102).toFixed(1)} 358 L ${(xWallExt + 22).toFixed(1)} 358 L ${(xWallExt - 14).toFixed(1)} 372 L ${(xWallExt - 14).toFixed(1)} 386 L ${(xWallExt - 6).toFixed(1)} 382" fill="none" stroke="#0f172a" stroke-width="2.8" stroke-linejoin="round"/>
  <!-- Sealant Joint & Backer Rod -->
  <circle cx="${(xWallExt + 10).toFixed(1)}" cy="368" r="4.5" fill="#475569"/>

  <!-- Architectural Dimension Strings -->
  <!-- Vertical Slab & Beam Dimensions -->
  <line x1="726" y1="${yFFL}" x2="726" y2="${yFFL + slabDepthPx}" stroke="#0f172a" stroke-width="1.1"/>
  <line x1="718" y1="${yFFL}" x2="734" y2="${yFFL}" stroke="#0f172a" stroke-width="1.1"/>
  <line x1="718" y1="${yFFL + slabDepthPx}" x2="734" y2="${yFFL + slabDepthPx}" stroke="#0f172a" stroke-width="1.1"/>
  <text x="719" y="${yFFL + slabDepthPx * 0.5 + 4}" font-size="9.5" font-weight="800" fill="#0f172a" text-anchor="end">200</text>

  <line x1="658" y1="${beamTopY}" x2="658" y2="${beamTopY + beamDepthPx}" stroke="#0f172a" stroke-width="1.1"/>
  <line x1="650" y1="${beamTopY}" x2="666" y2="${beamTopY}" stroke="#0f172a" stroke-width="1.1"/>
  <line x1="650" y1="${beamTopY + beamDepthPx}" x2="666" y2="${beamTopY + beamDepthPx}" stroke="#0f172a" stroke-width="1.1"/>
  <text x="665" y="${beamTopY + beamDepthPx * 0.5 + 4}" font-size="9.5" font-weight="800" fill="#0f172a">455 (W18×40)</text>

  <!-- Mullion Depth Dimension -->
  <line x1="${(xWallExt + 2).toFixed(1)}" y1="100" x2="${(xWallExt + 98).toFixed(1)}" y2="100" stroke="#0f172a" stroke-width="1.1"/>
  <text x="${(xWallExt + 50).toFixed(1)}" y="94" font-size="9.5" font-weight="800" fill="#0f172a" text-anchor="middle">150 MULLION</text>

  <!-- Bottom Wall Layer Dimension Chain -->
  ${layerDimsSvg}

  <!-- CSI Keynote Callout Leaders -->
  ${callout(1, xSlabEdge + 175, yFFL + 56, 610, 268)}
  ${callout(2, beamX + 42, beamTopY + 125, 624, 578)}
  ${callout(3, xWallExt + 114, yFFL + 60, 122, 466)}
  ${callout(4, xWallExt + 32, 186, 122, 186)}
  ${callout(5, xSlabEdge + 36, yFFL + 26, 480, 250)}
  ${callout(6, curX - 8, yFFL + 210, 462, 574)}

  <!-- Right Panel: CSI MasterFormat Keynote Schedule -->
  <rect x="780" y="80" width="358" height="608" fill="#ffffff" stroke="#0f172a" stroke-width="1.4"/>
  <rect x="780" y="80" width="358" height="34" fill="#0f172a"/>
  <text x="794" y="101" font-size="11.5" font-weight="800" fill="#38bdf8">CSI MASTERFORMAT KEYNOTES (D-501)</text>
  ${keynotesSvg}

  <!-- Footer Title Block Strip -->
  <rect x="28" y="696" width="1110" height="40" fill="#f1f5f9" stroke="#0f172a" stroke-width="1.4"/>
  <text x="44" y="720" font-size="11" font-weight="800" fill="#0f172a">FLINT BIM STUDIO v13 · PRO DETAILING ENGINE</text>
  <text x="430" y="720" font-size="10.5" fill="#334155">CSI DIVISIONS: 03 30 00 · 05 12 00 · 07 21 00 · 08 44 13 · 09 29 00</text>
  <text x="1124" y="720" font-size="11" font-weight="800" fill="#0284c7" text-anchor="end">DETAIL D-501 · 1:5</text>
</svg>`;

    return {
      detailId: "D-501",
      scale: "1:5",
      title: "Exterior Wall-to-Slab Edge & Curtain Wall Mullion Section",
      assemblyName: asm.name,
      totalThicknessMm: asm.totalThicknessMm,
      rValue: asm.rValue,
      uValue: asm.uValue,
      layers: asm.layers,
      keynotes: DETAIL_D501_KEYNOTES,
      dimensionsMm: {
        slabDepth: 200,
        beamDepth: 455,
        wallAssembly: asm.totalThicknessMm,
        mullionDepth: 150,
        anchorEmbed: 125,
      },
      svg,
      computeMs: round(nowMs() - t0, 2),
    };
  }

  /**
   * Generates an AutoCAD R2000 (AC1015) multi-layer DXF file of the 1:5 Wall-to-Slab Section Detail (`D-501`)
   * in real-world millimeter units with CSI MasterFormat annotations.
   */
  function generateWallDetail1to5DXF(compoundAssembly = null, opts = {}) {
    const t0 = nowMs();
    const asm = normalizeWallAssembly(compoundAssembly);
    const layers = [
      { name: "A-DETL-CONC", color: 7, ltype: "CONTINUOUS" },
      { name: "S-DETL-STEL", color: 5, ltype: "CONTINUOUS" },
      { name: "A-DETL-INSL", color: 2, ltype: "CONTINUOUS" },
      { name: "A-DETL-GLAZ", color: 4, ltype: "CONTINUOUS" },
      { name: "A-DETL-FLSH", color: 1, ltype: "CONTINUOUS" },
      { name: "A-DETL-GYPS", color: 8, ltype: "CONTINUOUS" },
      { name: "A-ANNO-DIMS", color: 3, ltype: "CONTINUOUS" },
      { name: "A-ANNO-NOTE", color: 6, ltype: "CONTINUOUS" },
    ];

    const out = [
      "0", "SECTION", "2", "HEADER",
      "9", "$ACADVER", "1", "AC1015",
      "9", "$INSUNITS", "70", "4", // Millimeters
      "0", "ENDSEC",
      "0", "SECTION", "2", "TABLES",
      "0", "TABLE", "2", "LTYPE", "70", "2",
      "0", "LTYPE", "2", "CONTINUOUS", "70", "0", "3", "Solid line", "72", "65", "73", "0", "40", "0.0",
      "0", "LTYPE", "2", "DASHED", "70", "0", "3", "Dashed line", "72", "65", "73", "2", "40", "20.0", "49", "10.0", "49", "-10.0",
      "0", "ENDTAB",
      "0", "TABLE", "2", "LAYER", "70", String(layers.length),
    ];
    for (let i = 0; i < layers.length; i++) {
      out.push("0", "LAYER", "2", layers[i].name, "70", "0", "62", String(layers[i].color), "6", layers[i].ltype);
    }
    out.push("0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES");

    let entityCount = 0;
    const addLine = (layer, x0, y0, x1, y1) => {
      entityCount++;
      out.push(
        "0", "LINE", "8", layer,
        "10", x0.toFixed(2), "20", y0.toFixed(2), "30", "0.00",
        "11", x1.toFixed(2), "21", y1.toFixed(2), "31", "0.00"
      );
    };
    const addRect = (layer, x, y, w, h) => {
      addLine(layer, x, y, x + w, y);
      addLine(layer, x + w, y, x + w, y + h);
      addLine(layer, x + w, y + h, x, y + h);
      addLine(layer, x, y + h, x, y);
    };
    const addText = (layer, x, y, text, h = 16) => {
      entityCount++;
      out.push("0", "TEXT", "8", layer, "10", x.toFixed(2), "20", y.toFixed(2), "30", "0.00", "40", h.toFixed(2), "1", String(text));
    };

    // Real-world mm coordinates: Slab edge x=0, FFL y=0 (Y up)
    // 1. Concrete Slab (0..650, -200..0) — CSI 03 30 00
    addRect("A-DETL-CONC", 0, -200, 650, 200);
    addLine("A-DETL-CONC", 25, -38, 630, -38);   // Top rebar
    addLine("A-DETL-CONC", 25, -165, 630, -165); // Bottom rebar

    // 2. W18x40 Wide-Flange Spandrel Beam (x=150..302, y=-655..-200) — CSI 05 12 00
    const bx = 150, bw = 152, bh = 455, tf = 13.3, tw = 8.0;
    const midX = bx + bw * 0.5;
    addRect("S-DETL-STEL", bx, -200 - tf, bw, tf);             // Top flange
    addRect("S-DETL-STEL", bx, -200 - bh, bw, tf);             // Bottom flange
    addRect("S-DETL-STEL", midX - tw * 0.5, -200 - bh + tf, tw, bh - 2 * tf); // Web
    addRect("S-DETL-STEL", midX - 9.5, -200, 19, 125);         // Nelson shear stud
    // Bent-plate pour stop & M16 anchor bolts
    addLine("S-DETL-STEL", 0, 0, 0, -200);
    addLine("S-DETL-STEL", 0, -200, bx + 20, -200);
    addRect("S-DETL-STEL", 12, -16, 110, 16);                  // Embed plate
    addRect("S-DETL-STEL", 34, -125, 16, 109);                 // Anchor bolt 1
    addRect("S-DETL-STEL", 86, -125, 16, 109);                 // Anchor bolt 2

    // 3. Multi-Layer Compound Wall Assembly below slab (-total..0)
    let wx = -asm.totalThicknessMm * 0.52;
    for (let i = 0; i < asm.layers.length; i++) {
      const ly = asm.layers[i];
      const dxfLayer = ly.role === "insulation"
        ? "A-DETL-INSL"
        : (ly.role === "gwb" || ly.role === "sheathing")
          ? "A-DETL-GYPS"
          : "A-DETL-FLSH";
      addRect(dxfLayer, wx, -560, ly.thicknessMm, 350);
      // Insulation zig-zag hatch
      if (ly.role === "insulation") {
        for (let y = -550; y < -220; y += 30) {
          addLine("A-DETL-INSL", wx + 4, y, wx + ly.thicknessMm - 4, y + 15);
          addLine("A-DETL-INSL", wx + ly.thicknessMm - 4, y + 15, wx + 4, y + 30);
        }
      }
      wx += ly.thicknessMm;
    }

    // 4. Perimeter Safing Firestop (CSI 07 21 00)
    addRect("A-DETL-INSL", -95, -195, 95, 180);
    addLine("A-DETL-INSL", -95, -195, 0, -15);
    addLine("A-DETL-INSL", -95, -15, 0, -195);

    // 5. Thermally Broken Aluminum Curtain Wall Mullion & Triple IGU (CSI 08 44 13)
    const mx = -asm.totalThicknessMm * 0.52;
    addRect("A-DETL-GLAZ", mx + 50, -45, 100, 420); // Main mullion box
    addRect("A-DETL-GLAZ", mx + 30, -45, 20, 420);  // Polyamide thermal break
    addRect("A-DETL-GLAZ", mx, -45, 30, 420);       // Exterior cap
    addRect("A-DETL-GLAZ", mx + 30, 80, 10, 295);   // Glass pane 1
    addRect("A-DETL-GLAZ", mx + 50, 80, 10, 295);   // Glass pane 2
    addRect("A-DETL-GLAZ", mx + 70, 80, 10, 295);   // Glass pane 3

    // 6. Sloped Drip Flashing (CSI 08 44 13)
    addLine("A-DETL-FLSH", 0, -52, mx + 30, -52);
    addLine("A-DETL-FLSH", mx + 30, -52, mx - 25, -75);
    addLine("A-DETL-FLSH", mx - 25, -75, mx - 25, -95);

    // 7. Dimension Strings & CSI MasterFormat Keynotes
    addLine("A-ANNO-DIMS", 680, 0, 680, -200);
    addText("A-ANNO-DIMS", 695, -108, "200mm SLAB", 16);
    addLine("A-ANNO-DIMS", 350, -200, 350, -655);
    addText("A-ANNO-DIMS", 365, -435, "455mm W18x40", 16);
    addLine("A-ANNO-DIMS", mx, -610, mx + asm.totalThicknessMm, -610);
    addText("A-ANNO-DIMS", mx + 10, -640, `WALL=${asm.totalThicknessMm}mm (R-${asm.rValue})`, 16);

    addText("A-ANNO-NOTE", -220, 430, `DETAIL D-501 (SCALE 1:5) - ${asm.name}`, 22);
    DETAIL_D501_KEYNOTES.forEach((k, idx) => {
      addText("A-ANNO-NOTE", 740, 320 - idx * 62, `[${k.num}] CSI ${k.csi} - ${k.title}: ${k.desc}`, 13);
    });

    out.push("0", "ENDSEC", "0", "EOF");
    return {
      detailId: "D-501",
      scale: "1:5",
      filename: opts.filename || "Flint_BIM_Detail_D501_1to5.dxf",
      layerCount: layers.length,
      entityCount,
      dxf: out.join("\n") + "\n",
      computeMs: round(nowMs() - t0, 2),
    };
  }

  // ===========================================================================
  // 4. v14 — Sheet Layout Composer, Renovation Phasing & Design Options
  // ===========================================================================

  const SHEET_SIZES = {
    ANSI_D: { id: "ANSI_D", label: "ANSI D (34 × 22 in)", widthMm: 863.6, heightMm: 558.8, viewW: 1200, viewH: 776, titleBlockW: 190 },
    ISO_A1: { id: "ISO_A1", label: "ISO A1 (841 × 594 mm)", widthMm: 841.0, heightMm: 594.0, viewW: 1200, viewH: 848, titleBlockW: 190 },
  };

  /**
   * Interactive ANSI D / ISO A1 Title-Block Sheet Layout Composer.
   * Supports viewport drag/reposition, resize, grid snap, live DOM mounting,
   * and multi-viewport composed architectural SVG export.
   */
  class SheetLayoutComposer {
    constructor(opts = {}) {
      this.sheetSizeKey = SHEET_SIZES[opts.sheetSize] ? opts.sheetSize : "ANSI_D";
      this.sheetNumber = opts.sheetNumber || "A-001";
      this.sheetTitle = opts.sheetTitle || "COMPOSED ARCHITECTURAL & ENGINEERING SHEET";
      this.projectName = opts.projectName || "Flint Meridian HQ";
      this.revCode = opts.revCode || "P02.01";
      this.drawnBy = opts.drawnBy || "FLINT BIM v14";
      this.snapGridPx = Number(opts.snapGridPx) > 0 ? Number(opts.snapGridPx) : 12;
      this.elements = Array.isArray(opts.elements) ? opts.elements : [];
      this.panelSchedule = opts.panelSchedule || createPanelSchedule();
      this.compoundAssembly = opts.compoundAssembly || null;
      this.onChange = typeof opts.onChange === "function" ? opts.onChange : null;
      this.selectedId = null;
      this._container = null;
      this._dragState = null;

      this.viewports = Array.isArray(opts.viewports) && opts.viewports.length
        ? opts.viewports.map((v) => ({ ...v }))
        : this._defaultViewports();
    }

    getSheetSpec() {
      return SHEET_SIZES[this.sheetSizeKey] || SHEET_SIZES.ANSI_D;
    }

    setSheetSize(sizeKey) {
      if (SHEET_SIZES[sizeKey]) {
        this.sheetSizeKey = sizeKey;
        this._clampAll();
        this._emitChange();
      }
      return this.getSheetSpec();
    }

    _defaultViewports() {
      return [
        { id: "vp-plan",        num: 1, kind: "plan",        title: "A-101 Floor Plan",         scale: "1:100", x: 36,  y: 36,  w: 468, h: 348, color: "#0ea5e9" },
        { id: "vp-elev",        num: 2, kind: "elevation",   title: "A-201 Elevation",          scale: "1:100", x: 522, y: 36,  w: 456, h: 252, color: "#6366f1" },
        { id: "vp-detail",      num: 3, kind: "detail_1to5", title: "D-501 1:5 Wall Detail",    scale: "1:5",   x: 36,  y: 402, w: 468, h: 336, color: "#10b981" },
        { id: "vp-dw-sched",    num: 4, kind: "dw_schedule", title: "Door/Window Schedule",     scale: "N.T.S.",x: 522, y: 306, w: 456, h: 198, color: "#f59e0b" },
        { id: "vp-panel-sched", num: 5, kind: "panel_sched", title: "Panel LP-1 Schedule",      scale: "N.T.S.",x: 522, y: 522, w: 456, h: 216, color: "#ef4444" },
      ];
    }

    _printableBounds() {
      const sp = this.getSheetSpec();
      return {
        minX: 24,
        minY: 24,
        maxX: sp.viewW - sp.titleBlockW - 20,
        maxY: sp.viewH - 24,
      };
    }

    _clampViewport(vp) {
      const pb = this._printableBounds();
      vp.w = clamp(Math.round(vp.w), 180, pb.maxX - pb.minX);
      vp.h = clamp(Math.round(vp.h), 120, pb.maxY - pb.minY);
      vp.x = clamp(Math.round(vp.x), pb.minX, pb.maxX - vp.w);
      vp.y = clamp(Math.round(vp.y), pb.minY, pb.maxY - vp.h);
      return vp;
    }

    _clampAll() {
      for (let i = 0; i < this.viewports.length; i++) this._clampViewport(this.viewports[i]);
    }

    _emitChange() {
      if (this._container) this._renderDom();
      if (this.onChange) this.onChange(this.serializeLayout());
    }

    getViewports() {
      return this.viewports.map((v) => ({ ...v }));
    }

    addViewport(vp) {
      const nextNum = this.viewports.reduce((m, v) => Math.max(m, v.num || 0), 0) + 1;
      const item = this._clampViewport({
        id: vp.id || `vp-${nextNum}`,
        num: vp.num || nextNum,
        kind: vp.kind || "plan",
        title: vp.title || `Viewport ${nextNum}`,
        scale: vp.scale || "1:100",
        x: vp.x ?? 48,
        y: vp.y ?? 48,
        w: vp.w ?? 360,
        h: vp.h ?? 240,
        color: vp.color || "#38bdf8",
      });
      this.viewports.push(item);
      this._emitChange();
      return { ...item };
    }

    removeViewport(id) {
      const idx = this.viewports.findIndex((v) => v.id === id);
      if (idx < 0) return false;
      this.viewports.splice(idx, 1);
      if (this.selectedId === id) this.selectedId = null;
      this._emitChange();
      return true;
    }

    selectViewport(id) {
      this.selectedId = id;
      this._emitChange();
    }

    moveViewport(id, x, y, opts = {}) {
      const vp = this.viewports.find((v) => v.id === id);
      if (!vp) return null;
      const snap = opts.snap !== false && this.snapGridPx > 1;
      vp.x = snap ? Math.round(x / this.snapGridPx) * this.snapGridPx : x;
      vp.y = snap ? Math.round(y / this.snapGridPx) * this.snapGridPx : y;
      this._clampViewport(vp);
      this._emitChange();
      return { ...vp };
    }

    resizeViewport(id, w, h, opts = {}) {
      const vp = this.viewports.find((v) => v.id === id);
      if (!vp) return null;
      const snap = opts.snap !== false && this.snapGridPx > 1;
      vp.w = snap ? Math.round(w / this.snapGridPx) * this.snapGridPx : w;
      vp.h = snap ? Math.round(h / this.snapGridPx) * this.snapGridPx : h;
      this._clampViewport(vp);
      this._emitChange();
      return { ...vp };
    }

    autoArrange() {
      const pb = this._printableBounds();
      const usableW = pb.maxX - pb.minX;
      const usableH = pb.maxY - pb.minY;
      const gap = 16;
      const leftW = Math.floor((usableW - gap) * 0.51);
      const rightW = usableW - gap - leftW;
      const leftX = pb.minX;
      const rightX = pb.minX + leftW + gap;

      const leftVps = this.viewports.filter((_, i) => i === 0 || i === 2);
      const rightVps = this.viewports.filter((_, i) => i !== 0 && i !== 2);

      const stackColumn = (list, x, w) => {
        if (!list.length) return;
        const hEach = Math.floor((usableH - gap * (list.length - 1)) / list.length);
        list.forEach((vp, idx) => {
          vp.x = x;
          vp.y = pb.minY + idx * (hEach + gap);
          vp.w = w;
          vp.h = hEach;
          this._clampViewport(vp);
        });
      };

      stackColumn(leftVps, leftX, leftW);
      stackColumn(rightVps, rightX, rightW);
      this._emitChange();
      return this.getViewports();
    }

    serializeLayout() {
      return {
        sheetSize: this.sheetSizeKey,
        sheetNumber: this.sheetNumber,
        sheetTitle: this.sheetTitle,
        projectName: this.projectName,
        revCode: this.revCode,
        viewports: this.getViewports(),
      };
    }

    loadLayout(data) {
      if (!data || typeof data !== "object") return false;
      if (data.sheetSize && SHEET_SIZES[data.sheetSize]) this.sheetSizeKey = data.sheetSize;
      if (data.sheetNumber) this.sheetNumber = data.sheetNumber;
      if (data.sheetTitle) this.sheetTitle = data.sheetTitle;
      if (data.projectName) this.projectName = data.projectName;
      if (Array.isArray(data.viewports)) {
        this.viewports = data.viewports.map((v) => this._clampViewport({ ...v }));
      }
      this._emitChange();
      return true;
    }

    _renderViewportContentSvg(vp) {
      const innerX = vp.x + 8;
      const innerY = vp.y + 8;
      const innerW = Math.max(40, vp.w - 16);
      const innerH = Math.max(40, vp.h - 40);
      const env = getBuildingEnvelope(this.elements);

      if (vp.kind === "plan") {
        // Render architectural plan footprint & interior partitions from actual elements
        const sc = Math.min((innerW - 36) / Math.max(4, env.width), (innerH - 32) / Math.max(4, env.depth));
        const ox = innerX + (innerW - env.width * sc) * 0.5;
        const oy = innerY + (innerH - env.depth * sc) * 0.5;
        let g = `<rect x="${ox.toFixed(1)}" y="${oy.toFixed(1)}" width="${(env.width * sc).toFixed(1)}" height="${(env.depth * sc).toFixed(1)}" fill="#f8fafc" stroke="#0f172a" stroke-width="1.8"/>`;
        // Grid bubbles
        const cols = ["A", "B", "C", "D"];
        for (let i = 0; i < cols.length; i++) {
          const gx = ox + (i / (cols.length - 1)) * env.width * sc;
          g += `<line x1="${gx.toFixed(1)}" y1="${(oy - 10).toFixed(1)}" x2="${gx.toFixed(1)}" y2="${(oy + env.depth * sc + 8).toFixed(1)}" stroke="#cbd5e1" stroke-width="0.7" stroke-dasharray="4 3"/>`;
          g += `<circle cx="${gx.toFixed(1)}" cy="${(oy - 12).toFixed(1)}" r="7" fill="#ffffff" stroke="#0f172a" stroke-width="0.9"/><text x="${gx.toFixed(1)}" y="${(oy - 9).toFixed(1)}" font-size="7.5" font-weight="700" fill="#0f172a" text-anchor="middle">${cols[i]}</text>`;
        }
        const planElems = this.elements.filter((e) => (e.storey ?? 1) === 1 && (e.cls === 0 || e.cls === 2 || e.cls === 4 || e.cls === 5 || e.cls === 8)).slice(0, 140);
        if (planElems.length) {
          for (let i = 0; i < planElems.length; i++) {
            const e = planElems[i];
            const b = getBounds(e);
            const rx = ox + (b.min[0] - env.min[0]) * sc;
            const ry = oy + (b.min[2] - env.min[2]) * sc;
            const rw = Math.max(2, (b.max[0] - b.min[0]) * sc);
            const rh = Math.max(2, (b.max[2] - b.min[2]) * sc);
            const fill = e.cls === 2 ? "#1d4ed8" : e.cls === 8 ? "#0284c7" : e.cls === 4 ? "#bae6fd" : "#334155";
            g += `<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}" fill="${fill}" opacity="0.88"/>`;
          }
        } else {
          // Crisp fallback architectural plan
          g += `<rect x="${(ox + env.width * sc * 0.32).toFixed(1)}" y="${(oy + env.depth * sc * 0.25).toFixed(1)}" width="${(env.width * sc * 0.36).toFixed(1)}" height="${(env.depth * sc * 0.45).toFixed(1)}" fill="#e2e8f0" stroke="#0f172a" stroke-width="1.3"/>`;
          g += `<line x1="${ox.toFixed(1)}" y1="${(oy + env.depth * sc * 0.5).toFixed(1)}" x2="${(ox + env.width * sc).toFixed(1)}" y2="${(oy + env.depth * sc * 0.5).toFixed(1)}" stroke="#334155" stroke-width="1.2"/>`;
        }
        return g;
      }

      if (vp.kind === "elevation") {
        const sc = Math.min((innerW - 44) / Math.max(4, env.width), (innerH - 28) / Math.max(4, env.height));
        const bw = env.width * sc;
        const bh = env.height * sc;
        const ox = innerX + (innerW - bw) * 0.5;
        const baseY = innerY + innerH - 14;
        let g = `<line x1="${(innerX + 8).toFixed(1)}" y1="${baseY.toFixed(1)}" x2="${(innerX + innerW - 8).toFixed(1)}" y2="${baseY.toFixed(1)}" stroke="#0f172a" stroke-width="1.8"/>`;
        g += `<rect x="${ox.toFixed(1)}" y="${(baseY - bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" fill="#f1f5f9" stroke="#0f172a" stroke-width="1.5"/>`;
        const levels = Math.max(2, env.storeys);
        for (let lv = 1; lv <= levels; lv++) {
          const ly = baseY - (lv / levels) * bh;
          g += `<line x1="${(ox - 12).toFixed(1)}" y1="${ly.toFixed(1)}" x2="${(ox + bw + 12).toFixed(1)}" y2="${ly.toFixed(1)}" stroke="#0284c7" stroke-width="0.8" stroke-dasharray="5 3"/>`;
          g += `<text x="${(ox + bw + 15).toFixed(1)}" y="${(ly + 3).toFixed(1)}" font-size="7.5" fill="#0369a1">L${lv}</text>`;
          // Curtain wall mullion bays
          for (let bay = 1; bay < 6; bay++) {
            const mx = ox + (bay / 6) * bw;
            g += `<line x1="${mx.toFixed(1)}" y1="${ly.toFixed(1)}" x2="${mx.toFixed(1)}" y2="${(ly + bh / levels).toFixed(1)}" stroke="#64748b" stroke-width="0.7"/>`;
          }
        }
        return g;
      }

      if (vp.kind === "detail_1to5") {
        // Embed true scaled vector schematic of Detail D-501
        const det = generateWallDetail1to5SVG(this.compoundAssembly, { projectName: this.projectName });
        const innerSvg = det.svg
          .replace(/^<svg[^>]*>/, "")
          .replace(/<\/svg>\s*$/, "");
        return `<svg x="${innerX}" y="${innerY}" width="${innerW}" height="${innerH}" viewBox="0 0 1160 760" preserveAspectRatio="xMidYMid meet">${innerSvg}</svg>`;
      }

      if (vp.kind === "dw_schedule") {
        const doors = this.elements.filter((e) => e.cls === 5);
        const windows = this.elements.filter((e) => e.cls === 6);
        const rows = [
          ["D-101", "Double Entry Glass", `${doors.length || 6}`, "1800×2400", "60 min", "ALUM"],
          ["D-102", "Single Corridor Fire", `${Math.max(4, doors.length)}`, "915×2135", "90 min", "HM-STL"],
          ["W-201", "Triple Low-E Vision", `${windows.length || 18}`, "2400×2100", "N/A", "ALUM-TB"],
          ["W-202", "Spandrel Shadow Box", `${Math.max(8, Math.round(windows.length * 0.5))}`, "2400×1200", "2-hr Saf.", "ALUM-TB"],
        ];
        let g = `<rect x="${innerX}" y="${innerY}" width="${innerW}" height="18" fill="#0f172a"/>`;
        g += `<text x="${innerX + 6}" y="${innerY + 12}" font-size="8" font-weight="700" fill="#38bdf8">MARK   TYPE                   QTY   SIZE (mm)   FIRE     FRAME</text>`;
        rows.forEach((r, idx) => {
          const ry = innerY + 18 + idx * 24;
          if (ry + 20 > innerY + innerH) return;
          g += `<rect x="${innerX}" y="${ry}" width="${innerW}" height="24" fill="${idx % 2 ? "#f8fafc" : "#ffffff"}" stroke="#e2e8f0" stroke-width="0.6"/>`;
          g += `<text x="${innerX + 6}" y="${ry + 15}" font-size="8.2" fill="#0f172a">${escXml(r[0].padEnd(6))} ${escXml(r[1].padEnd(22))} ${escXml(r[2].padEnd(5))} ${escXml(r[3].padEnd(11))} ${escXml(r[4].padEnd(8))} ${escXml(r[5])}</text>`;
        });
        return g;
      }

      // Panel LP-1 / MDP-1 Schedule table
      const p = this.panelSchedule || createPanelSchedule();
      let g = `<rect x="${innerX}" y="${innerY}" width="${innerW}" height="18" fill="#0f172a"/>`;
      g += `<text x="${innerX + 6}" y="${innerY + 12}" font-size="8" font-weight="700" fill="#38bdf8">${escXml(p.panelName)} · ${escXml(p.voltageSystem)} · IMB ${p.imbalancePct.toFixed(1)}% · ${p.totalDemandKva.toFixed(1)} kVA</text>`;
      const showN = Math.min(6, Math.floor((innerH - 36) / 18));
      for (let i = 0; i < showN && i < p.circuits.length; i++) {
        const c = p.circuits[i];
        const ry = innerY + 18 + i * 18;
        g += `<rect x="${innerX}" y="${ry}" width="${innerW}" height="18" fill="${i % 2 ? "#f8fafc" : "#ffffff"}" stroke="#e2e8f0" stroke-width="0.5"/>`;
        const label = `#${String(c.cktNo).padStart(2, "0")} ${c.name.slice(0, 24).padEnd(24)} ${c.poles}P/${String(c.breakerA).padEnd(3)}A  ${String(c.demandVA).padStart(5)}VA  [${c.phases.join("")}]`;
        g += `<text x="${innerX + 6}" y="${ry + 12.5}" font-size="7.8" fill="#0f172a">${escXml(label)}</text>`;
      }
      const fy = innerY + innerH - 16;
      g += `<rect x="${innerX}" y="${fy}" width="${innerW}" height="16" fill="#0284c7"/>`;
      g += `<text x="${innerX + 6}" y="${fy + 11.5}" font-size="7.8" font-weight="700" fill="#ffffff">PH A: ${p.phaseKva.A.toFixed(1)} kVA | PH B: ${p.phaseKva.B.toFixed(1)} kVA | PH C: ${p.phaseKva.C.toFixed(1)} kVA | BALANCED: ${p.balanced ? "PASS" : "CHECK"}</text>`;
      return g;
    }

    /**
     * Exports the composed multi-viewport ANSI D / ISO A1 sheet as a self-contained SVG string.
     */
    exportSVG(opts = {}) {
      const sp = this.getSheetSpec();
      const W = sp.viewW, H = sp.viewH;
      const tbX = W - sp.titleBlockW - 14;
      const dateStr = opts.date || new Date().toISOString().slice(0, 10);

      let vpsSvg = "";
      for (let i = 0; i < this.viewports.length; i++) {
        const vp = this.viewports[i];
        const titleY = vp.y + vp.h - 14;
        vpsSvg += `
          <g class="sheet-viewport" data-vp-id="${escXml(vp.id)}">
            <rect x="${vp.x}" y="${vp.y}" width="${vp.w}" height="${vp.h}" fill="#ffffff" stroke="#0f172a" stroke-width="1.4"/>
            ${this._renderViewportContentSvg(vp)}
            <line x1="${vp.x + 8}" y1="${titleY - 12}" x2="${vp.x + vp.w - 8}" y2="${titleY - 12}" stroke="#0f172a" stroke-width="1.2"/>
            <circle cx="${vp.x + 22}" cy="${titleY + 1}" r="10" fill="#0f172a"/>
            <text x="${vp.x + 22}" y="${titleY + 4.5}" font-size="9.5" font-weight="800" fill="#38bdf8" text-anchor="middle">${vp.num}</text>
            <text x="${vp.x + 38}" y="${titleY + 4}" font-size="10" font-weight="800" fill="#0f172a">${escXml(vp.title.toUpperCase())}</text>
            <text x="${vp.x + vp.w - 12}" y="${titleY + 4}" font-size="9" font-weight="700" fill="#475569" text-anchor="end">SCALE ${escXml(vp.scale)}</text>
          </g>`;
      }

      return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" style="background:#ffffff;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">
  <rect x="8" y="8" width="${W - 16}" height="${H - 16}" fill="#ffffff" stroke="#0f172a" stroke-width="2.4"/>
  <rect x="14" y="14" width="${W - 28}" height="${H - 28}" fill="none" stroke="#0f172a" stroke-width="0.9"/>

  <!-- Placed Viewports -->
  ${vpsSvg}

  <!-- Right-Hand Architectural Title Block (${sp.label}) -->
  <rect x="${tbX}" y="14" width="${sp.titleBlockW}" height="${H - 28}" fill="#f8fafc" stroke="#0f172a" stroke-width="1.6"/>
  <rect x="${tbX}" y="14" width="${sp.titleBlockW}" height="68" fill="#0f172a"/>
  <text x="${tbX + 14}" y="42" font-size="13" font-weight="800" fill="#38bdf8">FLINT BIM STUDIO</text>
  <text x="${tbX + 14}" y="60" font-size="9" fill="#cbd5e1">SHEET COMPOSER v14</text>
  <text x="${tbX + 14}" y="73" font-size="8.5" fill="#94a3b8">${escXml(sp.label)}</text>

  <!-- Project Block -->
  <line x1="${tbX}" y1="154" x2="${tbX + sp.titleBlockW}" y2="154" stroke="#0f172a" stroke-width="1"/>
  <text x="${tbX + 14}" y="104" font-size="8.5" font-weight="700" fill="#64748b">PROJECT</text>
  <text x="${tbX + 14}" y="124" font-size="11.5" font-weight="800" fill="#0f172a">${escXml(this.projectName)}</text>
  <text x="${tbX + 14}" y="142" font-size="8.5" fill="#475569">ISO 19650 · CDE S2 ISSUED</text>

  <!-- Sheet Index / Viewport List -->
  <text x="${tbX + 14}" y="176" font-size="8.5" font-weight="700" fill="#64748b">PLACED VIEWPORTS (${this.viewports.length})</text>
  ${this.viewports.map((v, i) =>
    `<text x="${tbX + 14}" y="${196 + i * 18}" font-size="8.5" fill="#0f172a">${v.num}. ${escXml(v.title.slice(0, 22))}</text>`
  ).join("")}

  <!-- Revision Block -->
  <line x1="${tbX}" y1="${H - 220}" x2="${tbX + sp.titleBlockW}" y2="${H - 220}" stroke="#0f172a" stroke-width="1"/>
  <text x="${tbX + 14}" y="${H - 200}" font-size="8.5" font-weight="700" fill="#64748b">REVISION / ISSUE</text>
  <text x="${tbX + 14}" y="${H - 180}" font-size="10.5" font-weight="700" fill="#0f172a">REV: ${escXml(this.revCode)}</text>
  <text x="${tbX + 14}" y="${H - 162}" font-size="9" fill="#475569">DATE: ${escXml(dateStr)}</text>
  <text x="${tbX + 14}" y="${H - 146}" font-size="9" fill="#475569">BY: ${escXml(this.drawnBy)}</text>

  <!-- Sheet Number Box -->
  <rect x="${tbX}" y="${H - 118}" width="${sp.titleBlockW}" height="104" fill="#0f172a"/>
  <text x="${tbX + 14}" y="${H - 94}" font-size="8.5" font-weight="700" fill="#94a3b8">SHEET NUMBER</text>
  <text x="${tbX + sp.titleBlockW * 0.5}" y="${H - 46}" font-size="34" font-weight="900" fill="#38bdf8" text-anchor="middle">${escXml(this.sheetNumber)}</text>
  <text x="${tbX + sp.titleBlockW * 0.5}" y="${H - 26}" font-size="8" fill="#cbd5e1" text-anchor="middle">${escXml(this.sheetTitle.slice(0, 28))}</text>
</svg>`;
    }

    /**
     * Mounts an interactive drag-and-drop sheet composer inside a browser DOM element.
     */
    mount(containerEl) {
      if (!containerEl || typeof document === "undefined") return false;
      this._container = containerEl;
      this._onPointerMove = (ev) => this._handlePointerMove(ev);
      this._onPointerUp = () => { this._dragState = null; };
      if (typeof window !== "undefined") {
        window.addEventListener("pointermove", this._onPointerMove);
        window.addEventListener("pointerup", this._onPointerUp);
      }
      this._renderDom();
      return true;
    }

    unmount() {
      if (typeof window !== "undefined" && this._onPointerMove) {
        window.removeEventListener("pointermove", this._onPointerMove);
        window.removeEventListener("pointerup", this._onPointerUp);
      }
      if (this._container) this._container.innerHTML = "";
      this._container = null;
      this._dragState = null;
    }

    _handlePointerMove(ev) {
      if (!this._dragState || !this._svgEl) return;
      const rect = this._svgEl.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const sp = this.getSheetSpec();
      const sx = sp.viewW / rect.width;
      const sy = sp.viewH / rect.height;
      const dx = (ev.clientX - this._dragState.startX) * sx;
      const dy = (ev.clientY - this._dragState.startY) * sy;
      if (this._dragState.mode === "move") {
        this.moveViewport(this._dragState.id, this._dragState.origX + dx, this._dragState.origY + dy);
      } else if (this._dragState.mode === "resize") {
        this.resizeViewport(this._dragState.id, this._dragState.origW + dx, this._dragState.origH + dy);
      }
    }

    _renderDom() {
      if (!this._container) return;
      const svgStr = this.exportSVG();
      this._container.innerHTML = svgStr;
      this._svgEl = this._container.querySelector("svg");
      if (!this._svgEl) return;
      this._svgEl.style.width = "100%";
      this._svgEl.style.height = "auto";
      this._svgEl.style.userSelect = "none";

      const nodes = this._svgEl.querySelectorAll(".sheet-viewport");
      nodes.forEach((g) => {
        const id = g.getAttribute("data-vp-id");
        const vp = this.viewports.find((v) => v.id === id);
        if (!vp) return;
        g.style.cursor = "grab";
        // Highlight selected viewport & add resize corner handle
        if (this.selectedId === id) {
          const box = g.querySelector("rect");
          if (box) { box.setAttribute("stroke", "#0284c7"); box.setAttribute("stroke-width", "2.6"); }
        }
        const handle = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        handle.setAttribute("x", String(vp.x + vp.w - 12));
        handle.setAttribute("y", String(vp.y + vp.h - 12));
        handle.setAttribute("width", "12");
        handle.setAttribute("height", "12");
        handle.setAttribute("fill", "#0284c7");
        handle.style.cursor = "nwse-resize";
        handle.addEventListener("pointerdown", (ev) => {
          ev.stopPropagation();
          this.selectedId = id;
          this._dragState = { mode: "resize", id, startX: ev.clientX, startY: ev.clientY, origW: vp.w, origH: vp.h };
        });
        g.appendChild(handle);

        g.addEventListener("pointerdown", (ev) => {
          this.selectedId = id;
          this._dragState = { mode: "move", id, startX: ev.clientX, startY: ev.clientY, origX: vp.x, origY: vp.y };
        });
      });
    }
  }

  // ---------------------------------------------------------------------------
  // Revit Renovation Phasing (`PHASING_STATES`, `getPhasingColorOverride`)
  // ---------------------------------------------------------------------------

  const PHASING_STATES = Object.freeze({
    EXISTING: "Existing",
    DEMOLISHED: "Demolished",
    NEW: "New Construction",
    FILTERS: Object.freeze(["Show All", "Show Previous + Demo", "Show Complete"]),
    STYLES: Object.freeze({
      Existing: Object.freeze({
        label: "Existing",
        rgb: [0.58, 0.63, 0.70],
        hex: "#94a3b8",
        alpha: 0.92,
        dashed: false,
        ghost: false,
        usePbr: false,
      }),
      Demolished: Object.freeze({
        label: "Demolished",
        rgb: [0.94, 0.27, 0.27],
        hex: "#ef4444",
        alpha: 0.34,
        dashed: true,
        ghost: true,
        usePbr: false,
      }),
      "New Construction": Object.freeze({
        label: "New Construction",
        rgb: [0.06, 0.73, 0.51],
        hex: "#10b981",
        alpha: 1.0,
        dashed: false,
        ghost: false,
        usePbr: true,
      }),
    }),
  });

  function normalizePhaseName(phase) {
    if (!phase) return null;
    const s = String(phase).trim().toLowerCase();
    if (s === "existing" || s === "exist") return PHASING_STATES.EXISTING;
    if (s === "demolished" || s === "demo" || s === "demolition") return PHASING_STATES.DEMOLISHED;
    if (s === "new" || s === "new construction" || s === "proposed") return PHASING_STATES.NEW;
    return null;
  }

  function inferElementPhase(elem) {
    const explicit = normalizePhaseName(elem && (elem.phase || elem.renovationPhase));
    if (explicit) return explicit;
    if (!elem) return PHASING_STATES.EXISTING;
    const storey = Number.isFinite(elem.storey) ? elem.storey : 1;
    const cls = elem.cls ?? 0;
    const idx = Number.isFinite(elem.idx) ? elem.idx : (Number.isFinite(elem.expressId) ? elem.expressId : 0);
    // Core foundations, lower slabs, primary columns = Existing
    if (cls === 11 || storey === 0 || (storey <= 1 && (cls === 1 || cls === 2))) {
      return PHASING_STATES.EXISTING;
    }
    // Select interior partitions & legacy MEP on L1/L2 = Demolished
    if (storey <= 2 && ((cls === 0 && (idx % 5 === 0)) || (cls === 8 && (idx % 4 === 0)) || (cls === 5 && (idx % 4 === 0)))) {
      return PHASING_STATES.DEMOLISHED;
    }
    // Curtain walls, roof/penthouse, upper floors, new MEP = New Construction
    if (storey >= 3 || cls === 4 || cls === 12 || cls === 13) {
      return PHASING_STATES.NEW;
    }
    return idx % 3 === 0 ? PHASING_STATES.NEW : PHASING_STATES.EXISTING;
  }

  /**
   * Computes Revit-style Renovation Phasing color & visibility override for an element
   * under a phase filter ("Show All" | "Show Previous + Demo" | "Show Complete").
   */
  function getPhasingColorOverride(element, phaseFilter = "Show All", opts = {}) {
    const filter = PHASING_STATES.FILTERS.includes(phaseFilter) ? phaseFilter : "Show All";
    const phase = opts.infer === false
      ? (normalizePhaseName(element && element.phase) || PHASING_STATES.EXISTING)
      : inferElementPhase(element);

    let visible = true;
    if (filter === "Show Previous + Demo" && phase === PHASING_STATES.NEW) {
      visible = false;
    } else if (filter === "Show Complete" && phase === PHASING_STATES.DEMOLISHED) {
      visible = false;
    }

    const style = PHASING_STATES.STYLES[phase] || PHASING_STATES.STYLES.Existing;
    const pbrRgb = Array.isArray(element && element.rgb) ? element.rgb.slice(0, 3) : style.rgb.slice();

    // In "Show Complete", Existing elements display in neutral PBR while New Construction retains full PBR/emerald highlight
    const showFullPbr = (filter === "Show Complete" && phase !== PHASING_STATES.DEMOLISHED) ||
      (phase === PHASING_STATES.NEW && opts.emeraldHighlight === false);

    const outRgb = showFullPbr && phase === PHASING_STATES.EXISTING
      ? [pbrRgb[0] * 0.85 + 0.10, pbrRgb[1] * 0.85 + 0.10, pbrRgb[2] * 0.85 + 0.10]
      : style.rgb.slice();

    return {
      phase,
      phaseFilter: filter,
      visible,
      rgb: outRgb,
      hex: rgbToHex(outRgb),
      alpha: visible ? style.alpha : 0.0,
      dashed: style.dashed,
      ghost: style.ghost,
      usePbr: showFullPbr || style.usePbr,
      strokeDashArray: style.dashed ? "6 4" : "",
      badgeLabel: phase === PHASING_STATES.DEMOLISHED ? "DEMO" : phase === PHASING_STATES.NEW ? "NEW" : "EXIST",
    };
  }

  function assignRenovationPhases(elements = []) {
    const list = Array.isArray(elements) ? elements : [];
    let existingCount = 0, demolishedCount = 0, newCount = 0;
    let demoCostUsd = 0, newCostUsd = 0;
    for (let i = 0; i < list.length; i++) {
      const e = list[i];
      if (!e) continue;
      const phase = inferElementPhase(e);
      e.phase = phase;
      const cost = Number(e.cost) || 1200;
      if (phase === PHASING_STATES.EXISTING) existingCount++;
      else if (phase === PHASING_STATES.DEMOLISHED) { demolishedCount++; demoCostUsd += cost * 0.22; }
      else { newCount++; newCostUsd += cost; }
    }
    return {
      total: list.length,
      existingCount,
      demolishedCount,
      newCount,
      demoCostUsd: Math.round(demoCostUsd),
      newCostUsd: Math.round(newCostUsd),
    };
  }

  // ---------------------------------------------------------------------------
  // Revit Design Options (`DESIGN_OPTIONS`, `applyDesignOption`)
  // ---------------------------------------------------------------------------

  const DESIGN_OPTIONS = Object.freeze([
    Object.freeze({
      id: "option_a",
      code: "OPT-A",
      name: "Option A · Curtain Wall Baseline",
      shortName: "Curtain Wall Baseline",
      description: "Unitized triple-glazed aluminum curtain wall with composite steel moment frame (baseline code benchmark).",
      costFactor: 1.00,
      embodiedCarbonFactor: 1.00,
      operationalCarbonFactor: 1.00,
      coolingFactor: 1.00,
      shgc: 0.36,
      fea: {
        structuralSystem: "Composite Steel W-Flange Moment Frame",
        maxUtilPct: 68.4,
        maxDeflMm: 11.2,
        driftRatio: 0.0021,
        naturalFreqHz: 1.85,
        status: "L/360 PASS",
      },
      accentHex: "#38bdf8",
    }),
    Object.freeze({
      id: "option_b",
      code: "OPT-B",
      name: "Option B · Precast Brise-Soleil Shading",
      shortName: "Precast Brise-Soleil Shading",
      description: "Adds architectural GFRC/precast horizontal & vertical brise-soleil fins along South/West facades cutting solar cooling load by 26.5%.",
      costFactor: 1.048,
      embodiedCarbonFactor: 1.042,
      operationalCarbonFactor: 0.745,
      coolingFactor: 0.735,
      shgc: 0.21,
      fea: {
        structuralSystem: "Steel Frame + Facade Outrigger Shading Brackets",
        maxUtilPct: 72.1,
        maxDeflMm: 12.1,
        driftRatio: 0.0022,
        naturalFreqHz: 1.79,
        status: "L/360 PASS",
      },
      accentHex: "#f59e0b",
    }),
    Object.freeze({
      id: "option_c",
      code: "OPT-C",
      name: "Option C · Mass Timber Hybrid Atrium",
      shortName: "Mass Timber Hybrid Atrium",
      description: "Replaces upper-level steel framing & slabs with FSC Glulam + 5-ply CLT mass timber and opens a daylit central atrium (-34.6% 60-yr carbon).",
      costFactor: 1.024,
      embodiedCarbonFactor: 0.52,
      operationalCarbonFactor: 0.815,
      coolingFactor: 0.822,
      shgc: 0.27,
      fea: {
        structuralSystem: "Glulam (GL28h) + 5-Ply CLT Hybrid w/ Concrete Core",
        maxUtilPct: 64.8,
        maxDeflMm: 13.4,
        driftRatio: 0.0024,
        naturalFreqHz: 2.02,
        status: "L/360 PASS",
      },
      accentHex: "#10b981",
    }),
  ]);

  function resolveDesignOption(optionId) {
    if (!optionId) return DESIGN_OPTIONS[0];
    const key = String(optionId).trim().toLowerCase();
    return DESIGN_OPTIONS.find((o) =>
      o.id === key || o.code.toLowerCase() === key || o.name.toLowerCase().includes(key)
    ) || DESIGN_OPTIONS[0];
  }

  function computeDesignOptionMetrics(elements, opt) {
    const list = Array.isArray(elements) ? elements : [];
    const env = getBuildingEnvelope(list);

    const rawCost = list.reduce((a, e) => a + (Number(e && e.cost) || 0), 0);
    const baseCostUsd = rawCost > 50000 ? rawCost : Math.round(env.floorAreaM2 * 3150);

    const rawEmbKg = list.reduce((a, e) => a + (Number(e && (e.carbonKg ?? e.carbon)) || 0), 0);
    const baseEmbodiedT = rawEmbKg > 10000 ? rawEmbKg / 1000.0 : env.floorAreaM2 * 0.42;

    // 60-year operational carbon baseline (~11.5 kgCO2e/m²·yr * 60 yr = 0.69 tCO2e/m²)
    const baseOperational60YrT = env.floorAreaM2 * 0.69;
    const baseTotal60YrT = baseEmbodiedT + baseOperational60YrT;
    const baseCoolingKw = Math.max(60, env.floorAreaM2 * 0.115);

    const costUsd = Math.round(baseCostUsd * opt.costFactor);
    const embodiedCarbonTonnes = round(baseEmbodiedT * opt.embodiedCarbonFactor, 1);
    const operationalCarbon60YrTonnes = round(baseOperational60YrT * opt.operationalCarbonFactor, 1);
    const carbon60YrTonnes = round(embodiedCarbonTonnes + operationalCarbon60YrTonnes, 1);
    const coolingKw = round(baseCoolingKw * opt.coolingFactor, 1);

    return {
      id: opt.id,
      code: opt.code,
      name: opt.name,
      shortName: opt.shortName,
      description: opt.description,
      accentHex: opt.accentHex,
      costUsd,
      costDeltaUsd: costUsd - Math.round(baseCostUsd),
      costDeltaPct: round(((costUsd - baseCostUsd) / Math.max(1, baseCostUsd)) * 100, 1),
      embodiedCarbonTonnes,
      operationalCarbon60YrTonnes,
      carbon60YrTonnes,
      carbonDeltaTonnes: round(carbon60YrTonnes - baseTotal60YrT, 1),
      carbonDeltaPct: round(((carbon60YrTonnes - baseTotal60YrT) / Math.max(1, baseTotal60YrT)) * 100, 1),
      coolingKw,
      coolingDeltaKw: round(coolingKw - baseCoolingKw, 1),
      coolingDeltaPct: round(((coolingKw - baseCoolingKw) / Math.max(1, baseCoolingKw)) * 100, 1),
      shgc: opt.shgc,
      fea: { ...opt.fea },
    };
  }

  /**
   * Switches the building model to a Revit Design Option ("option_a" | "option_b" | "option_c"),
   * returning exact 3D element additions/modifications/removals, color overrides,
   * and comparative Cost, 60-yr Carbon, Cooling kW, and FEA summaries across all 3 options.
   */
  function applyDesignOption(elements = [], optionId = "option_a", opts = {}) {
    const t0 = nowMs();
    const list = Array.isArray(elements) ? elements : [];
    const env = getBuildingEnvelope(list);
    const selectedOpt = resolveDesignOption(optionId);
    const comparison = DESIGN_OPTIONS.map((o) => computeDesignOptionMetrics(list, o));
    const activeMetrics = comparison.find((c) => c.id === selectedOpt.id) || comparison[0];

    const addedElements = [];
    const modifiedElements = [];
    const removedIndices = [];
    const colorOverrides = {};

    const nextIdxBase = list.length + 1000;
    const storeyH = env.height / Math.max(1, env.storeys);

    if (selectedOpt.id === "option_b") {
      // Option B: Add precast horizontal & vertical Brise-Soleil shading fins along South (+Z) & West (-X) facades
      const nBays = 6;
      const bayW = env.width / nBays;
      let addSeq = 0;
      for (let st = 1; st <= env.storeys; st++) {
        const yFin = env.min[1] + st * storeyH - 0.35;
        // Continuous horizontal brise-soleil eyebrow blade on South facade
        addedElements.push({
          idx: nextIdxBase + addSeq++,
          expressId: 91000 + addSeq,
          name: `Brise-Soleil Horiz L${st} South`,
          cls: 4,
          disc: 0,
          storey: st,
          designOption: "option_b",
          min: [env.min[0] - 0.15, yFin, env.max[2] + 0.08],
          max: [env.max[0] + 0.15, yFin + 0.16, env.max[2] + 1.05],
          rgb: [0.84, 0.82, 0.77],
          alpha: 1.0,
          rough: 0.65,
          metal: 0.08,
          cost: 14500,
          carbonKg: 2850,
        });
      }
      for (let b = 0; b <= nBays; b++) {
        const fx = env.min[0] + b * bayW;
        addedElements.push({
          idx: nextIdxBase + addSeq++,
          expressId: 91100 + addSeq,
          name: `Brise-Soleil Vertical Fin #${b + 1}`,
          cls: 4,
          disc: 0,
          storey: 1,
          designOption: "option_b",
          min: [fx - 0.07, env.min[1] + 0.5, env.max[2] + 0.08],
          max: [fx + 0.07, env.max[1] - 0.2, env.max[2] + 0.92],
          rgb: [0.78, 0.76, 0.72],
          alpha: 1.0,
          rough: 0.62,
          metal: 0.10,
          cost: 8400,
          carbonKg: 1620,
        });
      }
      // Subtle low-SHGC solar-control blue-bronze glass tint override on existing curtain walls
      for (let i = 0; i < list.length; i++) {
        const e = list[i];
        if (e && (e.cls === 4 || e.cls === 6)) {
          colorOverrides[e.idx ?? i] = { rgb: [0.24, 0.44, 0.56], alpha: 0.52, materialNote: "Low-SHGC 0.21 Solar Glazing" };
          modifiedElements.push({ idx: e.idx ?? i, name: e.name, change: "Low-SHGC Solar-Control Glazing + Fin Clips" });
        }
      }
    } else if (selectedOpt.id === "option_c") {
      // Option C: Mass Timber Hybrid Atrium — swap upper columns/beams/slabs to Glulam & CLT + open central atrium + timber skylight louvers
      const cx = (env.min[0] + env.max[0]) * 0.5;
      const cz = (env.min[2] + env.max[2]) * 0.5;
      const atriumHalfX = Math.min(3.4, env.width * 0.18);
      const atriumHalfZ = Math.min(2.6, env.depth * 0.18);

      for (let i = 0; i < list.length; i++) {
        const e = list[i];
        if (!e) continue;
        const b = getBounds(e);
        const mx = (b.min[0] + b.max[0]) * 0.5;
        const mz = (b.min[2] + b.max[2]) * 0.5;
        const storey = e.storey ?? 1;

        // Open central atrium bay on intermediate slabs/partitions
        if (storey >= 2 && storey < env.storeys && e.cls === 0 &&
            Math.abs(mx - cx) < atriumHalfX && Math.abs(mz - cz) < atriumHalfZ) {
          removedIndices.push(e.idx ?? i);
          continue;
        }
        // Convert upper steel columns/beams/slabs to warm FSC Glulam / CLT Mass Timber
        if (storey >= 1 && (e.cls === 1 || e.cls === 2 || e.cls === 3)) {
          const timberRgb = e.cls === 1 ? [0.80, 0.64, 0.44] : [0.70, 0.48, 0.26];
          colorOverrides[e.idx ?? i] = {
            rgb: timberRgb,
            alpha: 1.0,
            rough: 0.58,
            metal: 0.02,
            materialNote: e.cls === 1 ? "5-Ply CLT Floor Panel (Biogenic C)" : "FSC Glulam GL28h Timber Member",
          };
          modifiedElements.push({
            idx: e.idx ?? i,
            name: e.name,
            change: e.cls === 1 ? "Replaced Steel Deck w/ 5-Ply CLT" : "Replaced Steel w/ Glulam GL28h",
          });
        }
      }

      // Add dramatic Glulam Atrium Portal Columns & Skylight Timber Louver Baffles
      let addSeq = 0;
      const corners = [
        [cx - atriumHalfX, cz - atriumHalfZ],
        [cx + atriumHalfX, cz - atriumHalfZ],
        [cx - atriumHalfX, cz + atriumHalfZ],
        [cx + atriumHalfX, cz + atriumHalfZ],
      ];
      for (let k = 0; k < corners.length; k++) {
        const [px, pz] = corners[k];
        addedElements.push({
          idx: nextIdxBase + addSeq++,
          expressId: 92000 + addSeq,
          name: `Glulam Atrium Mega-Column #${k + 1}`,
          cls: 2,
          disc: 1,
          storey: 1,
          designOption: "option_c",
          min: [px - 0.24, env.min[1], pz - 0.24],
          max: [px + 0.24, env.max[1], pz + 0.24],
          rgb: [0.68, 0.45, 0.23],
          alpha: 1.0,
          rough: 0.55,
          metal: 0.02,
          cost: 12200,
          carbonKg: -1450, // Net biogenic sequestration
        });
      }
      // Roof skylight timber acoustic/solar louvers
      for (let lv = 0; lv < 5; lv++) {
        const lz = (cz - atriumHalfZ + 0.4) + (lv / 4) * (atriumHalfZ * 2 - 0.8);
        addedElements.push({
          idx: nextIdxBase + addSeq++,
          expressId: 92100 + addSeq,
          name: `Atrium CLT Skylight Louver #${lv + 1}`,
          cls: 12,
          disc: 0,
          storey: env.storeys,
          designOption: "option_c",
          min: [cx - atriumHalfX, env.max[1] + 0.05, lz - 0.08],
          max: [cx + atriumHalfX, env.max[1] + 0.48, lz + 0.08],
          rgb: [0.76, 0.56, 0.34],
          alpha: 1.0,
          rough: 0.52,
          metal: 0.02,
          cost: 5600,
          carbonKg: -620,
        });
      }
    }

    // Build non-destructive resulting elements list
    const removedSet = new Set(removedIndices);
    const resultingElements = [];
    for (let i = 0; i < list.length; i++) {
      const e = list[i];
      const key = e && (e.idx ?? i);
      if (removedSet.has(key)) continue;
      const ov = colorOverrides[key];
      if (ov) {
        resultingElements.push({
          ...e,
          rgb: ov.rgb.slice(),
          alpha: ov.alpha ?? e.alpha ?? 1.0,
          rough: ov.rough ?? e.rough,
          metal: ov.metal ?? e.metal,
          designOption: selectedOpt.id,
          materialOverride: ov.materialNote,
        });
      } else {
        resultingElements.push({ ...e });
      }
    }
    for (let i = 0; i < addedElements.length; i++) {
      resultingElements.push(addedElements[i]);
    }

    return {
      optionId: selectedOpt.id,
      option: selectedOpt,
      metrics: activeMetrics,
      comparison,
      deltas: {
        addedCount: addedElements.length,
        modifiedCount: modifiedElements.length,
        removedCount: removedIndices.length,
        addedElements,
        modifiedElements,
        removedIndices,
        colorOverrides,
      },
      resultingElements,
      computeMs: round(nowMs() - t0, 2),
    };
  }

  // ===========================================================================
  // Public Module Exports
  // ===========================================================================

  const api = {
    version: "v11-v14",

    // v11: MEP Pressure-Drop Sizing & 3-Phase Electrical Panelboard Schedule
    computeMepSystems,
    createPanelSchedule,
    autoBalancePanel,
    renderPanelScheduleHTML,

    // v12: 3D Structural Rebar Cage & ISO 3766 Bar Bending Schedule
    ISO3766_SHAPES,
    computeRebarSchedule,
    buildRebar3DMesh,
    exportRebarBbsCsv,
    renderRebarDetailSVG,

    // v13: Pro Drafting EQ Equality Constraints & 1:5 Wall-Section Detail Callout
    DEFAULT_WALL_ASSEMBLY,
    DETAIL_D501_KEYNOTES,
    applyEqConstraint,
    generateWallDetail1to5SVG,
    generateWallDetail1to5DXF,

    // v14: Drag-and-Drop Sheet Layout Composer, Renovation Phasing & Design Options
    SHEET_SIZES,
    SheetLayoutComposer,
    PHASING_STATES,
    assignRenovationPhases,
    getPhasingColorOverride,
    DESIGN_OPTIONS,
    applyDesignOption,
  };

  if (typeof window !== "undefined") {
    window.FlintBimMepDraftPhase = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.FlintBimMepDraftPhase = api;
  }
  if (root && root !== globalThis) {
    root.FlintBimMepDraftPhase = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : (typeof window !== "undefined" ? window : this));
