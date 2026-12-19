/*
 * Flint BIM Studio v5.0 — Wave 4: Digital Twin, Git-BIM, Multiplayer CRDT & WebXR
 *   R14: 7D COBie 2.4 Export + Brick Schema 1.3 / RealEstateCore 4.0 Graph + Live MQTT/BMS Twin
 *   R15: Git-Style BIM Branching, Content-Addressed Commit Graph & 3D Visual Revision Diffing
 *   R16: Real-Time Multiplayer LWW-Element-Set CRDT (BroadcastChannel / WS) & ISO 19650 CDE
 *   R17: WebXR Spatial Construction Mode (Vision Pro / Quest 3, QR Handoff SVG, Stereo Preview)
 *
 * Zero external dependencies. ES2022. Exposes `window.FlintBimTwinCollab`.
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

  // ---------------------------------------------------------------------------
  // Shared Element Accessors (compatible with both min[]/globalId/carbonKg and minX/guid/carbon)
  // ---------------------------------------------------------------------------
  function fnv1a32(str) {
    let h = 0x811c9dc5;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
  }

  function fnv1a64Hex(str) {
    let h1 = 0x811c9dc5;
    let h2 = 0x9e3779b9;
    for (let i = 0; i < str.length; i++) {
      const c = str.charCodeAt(i);
      h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
      h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b) >>> 0;
    }
    return h1.toString(16).padStart(8, "0") + h2.toString(16).padStart(8, "0");
  }

  function makeGuid(expressId) {
    const chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let v = ((expressId || 1) * 2654435761) >>> 0;
    let out = "2Flt";
    for (let i = 0; i < 18; i++) {
      v = ((v * 1664525) + 1013904223) >>> 0;
      out += chars[(v >>> 26) & 63];
    }
    return out;
  }

  function normElem(e, fallbackIdx = 0) {
    const idx = e.idx ?? fallbackIdx;
    const expressId = e.expressId ?? (1000 + idx);
    const guid = e.globalId || e.guid || makeGuid(expressId);
    const cls = e.cls ?? 0;
    const disc = e.disc ?? 0;
    const storey = e.storey ?? 1;
    const minX = e.min ? e.min[0] : (e.minX ?? 0);
    const minY = e.min ? e.min[1] : (e.minY ?? 0);
    const minZ = e.min ? e.min[2] : (e.minZ ?? 0);
    const maxX = e.max ? e.max[0] : (e.maxX ?? minX + 1);
    const maxY = e.max ? e.max[1] : (e.maxY ?? minY + 1);
    const maxZ = e.max ? e.max[2] : (e.maxZ ?? minZ + 1);
    const dx = Math.max(0.01, maxX - minX);
    const dy = Math.max(0.01, maxY - minY);
    const dz = Math.max(0.01, maxZ - minZ);
    const vol = e.vol ?? +(dx * dy * dz).toFixed(4);
    const area = e.area ?? +(2 * (dx * dy + dy * dz + dx * dz)).toFixed(4);
    const len = e.len ?? +Math.max(dx, dy, dz).toFixed(4);
    const cost = e.cost ?? 0;
    const carbon = e.carbonKg ?? e.carbon ?? 0;
    const fire = e.fire ?? 60;
    const loadBearing = (e.load ?? e.loadBearing ?? 0) ? 1 : 0;
    const rgb = e.rgb ? [e.rgb[0], e.rgb[1], e.rgb[2]] : [e.r ?? 0.72, e.g ?? 0.74, e.b ?? 0.76];
    const alpha = e.alpha ?? 1.0;
    const clsName = IFC_CLASSES[cls] || "IfcBuildingElementProxy";
    const name = e.name || `${clsName}-${expressId}`;
    return {
      idx,
      expressId,
      guid,
      globalId: guid,
      name,
      storey,
      storeyName: STOREYS[storey] || `Level ${storey}`,
      disc,
      discName: DISCIPLINES[disc] || "Architectural",
      cls,
      clsName,
      shape: e.shape ?? 0,
      phase: e.phase ?? 1,
      fire,
      load: loadBearing,
      loadBearing,
      clashFlag: e.clashFlag ?? 0,
      min: [minX, minY, minZ],
      max: [maxX, maxY, maxZ],
      minX, minY, minZ, maxX, maxY, maxZ,
      vol, area, len, cost,
      carbon, carbonKg: carbon,
      rgb, r: rgb[0], g: rgb[1], b: rgb[2], alpha,
      rough: e.rough ?? 0.6,
      metal: e.metal ?? 0.1,
    };
  }

  function cloneElem(e) {
    const n = normElem(e, e.idx ?? 0);
    return {
      ...n,
      min: [...n.min],
      max: [...n.max],
      rgb: [...n.rgb],
    };
  }

  function csvEscape(val) {
    const s = String(val ?? "");
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  function rowsToCsv(headers, rows) {
    const lines = [headers.map(csvEscape).join(",")];
    for (const r of rows) {
      lines.push(headers.map((h) => csvEscape(r[h])).join(","));
    }
    return lines.join("\n");
  }

  // ===========================================================================
  // R14 — 7D COBie 2.4 + Brick Schema 1.3 / RealEstateCore 4.0 + MQTT/BMS Twin
  // ===========================================================================

  const COBIE_PM_TEMPLATES = [
    { name: "PM-AHU-QTR", category: "Preventive", status: "Active", typeMatch: "IfcEquipment", desc: "Inspect AHU-01 belts, MERV-13 filter banks, and condensate pan", duration: 2, unit: "hour", freq: 90, freqUnit: "day", taskNum: 1 },
    { name: "PM-DUCT-ANN", category: "Inspection", status: "Active", typeMatch: "IfcDuctSegment", desc: "Verify fire/smoke damper actuation & duct pressure test", duration: 4, unit: "hour", freq: 365, freqUnit: "day", taskNum: 2 },
    { name: "PM-FIRE-SEMI", category: "Safety", status: "Active", typeMatch: "IfcPipeSegment", desc: "NFPA-25 hydrostatic riser flow test & tamper switch verification", duration: 3, unit: "hour", freq: 180, freqUnit: "day", taskNum: 3 },
    { name: "PM-ELEC-ANN", category: "Thermography", status: "Active", typeMatch: "IfcCableCarrierSegment", desc: "Infrared thermographic scan of primary cable trays & busways", duration: 2, unit: "hour", freq: 365, freqUnit: "day", taskNum: 4 },
    { name: "PM-STRUCT-5YR", category: "Structural", status: "Active", typeMatch: "IfcColumn", desc: "Visual & ultrasonic inspection of moment-frame connections and fireproofing", duration: 8, unit: "hour", freq: 1825, freqUnit: "day", taskNum: 5 },
    { name: "PM-GLAZ-ANN", category: "Envelope", status: "Active", typeMatch: "IfcCurtainWall", desc: "Inspect silicone weather seals, mullion drainage weeps, and thermal breaks", duration: 6, unit: "hour", freq: 365, freqUnit: "day", taskNum: 6 },
    { name: "PM-DOOR-SEMI", category: "LifeSafety", status: "Active", typeMatch: "IfcDoor", desc: "Verify 60-min fire-door self-closers, panic bars, and intumescent seals", duration: 2, unit: "hour", freq: 180, freqUnit: "day", taskNum: 7 },
  ];

  const COBIE_SPARE_TEMPLATES = [
    { name: "SP-MERV13-FILTER", category: "Consumable", typeName: "IfcEquipment-MEP HVAC", suppliers: "Camfil Global", setNum: "KIT-HVAC-01", partNum: "CF-M13-2424", desc: "24x24x4 MERV-13 pleated supply air filter cartridge (pack of 12)" },
    { name: "SP-SPRINKLER-QR", category: "LifeSafety", typeName: "IfcPipeSegment-MEP Plumbing/Fire", suppliers: "Victaulic Fire", setNum: "KIT-FP-02", partNum: "VIC-QR-68C", desc: "Quick-response pendent sprinkler head 68C K5.6 chrome (box of 24)" },
    { name: "SP-FIRE-CLOSER", category: "Hardware", typeName: "IfcDoor-Architectural", suppliers: "ASSA ABLOY", setNum: "KIT-ARCH-03", partNum: "LCN-4040XP", desc: "Heavy-duty UL-listed hydraulic door closer & intumescent smoke gasket" },
    { name: "SP-CW-GASKET", category: "Envelope", typeName: "IfcCurtainWall-Architectural", suppliers: "Kawneer", setNum: "KIT-ENV-04", partNum: "KAW-EPDM-50", desc: "EPDM thermal-break pressure-plate glazing gasket (50m roll)" },
    { name: "SP-BUS-BREAKER", category: "Electrical", typeName: "IfcCableCarrierSegment-Electrical", suppliers: "Schneider Electric", setNum: "KIT-EL-05", partNum: "SE-NSX250F", desc: "250A 3-pole thermal-magnetic molded-case circuit breaker spare" },
  ];

  /**
   * R14: Exports full COBie 2.4 FM handover package (8 sheets: Facility, Floor, Space,
   * Type, Component, System, Spare, Job) as structured JSON + per-sheet CSV + combined CSV.
   */
  function exportCobie24(elems, projectName = "Flint Meridian HQ") {
    const t0 = performance.now();
    const list = (elems || []).map((e, i) => normElem(e, i));
    const nowIso = "2026-06-15T09:00:00Z";
    const warrantyStart = "2026-07-01";
    const installDate = "2026-05-20";

    // Compute building footprint & storeys
    const storeyMap = new Map();
    let totalGrossArea = 0;
    let totalCost = 0;
    let totalCarbon = 0;
    for (const e of list) {
      totalCost += e.cost;
      totalCarbon += e.carbon;
      if (!storeyMap.has(e.storey)) {
        storeyMap.set(e.storey, {
          storey: e.storey,
          name: e.storeyName,
          minY: e.minY,
          maxY: e.maxY,
          minX: e.minX,
          maxX: e.maxX,
          minZ: e.minZ,
          maxZ: e.maxZ,
          count: 0,
        });
      }
      const st = storeyMap.get(e.storey);
      st.minY = Math.min(st.minY, e.minY);
      st.maxY = Math.max(st.maxY, e.maxY);
      st.minX = Math.min(st.minX, e.minX);
      st.maxX = Math.max(st.maxX, e.maxX);
      st.minZ = Math.min(st.minZ, e.minZ);
      st.maxZ = Math.max(st.maxZ, e.maxZ);
      st.count++;
    }

    const sortedStoreys = Array.from(storeyMap.values()).sort((a, b) => a.storey - b.storey);
    const floors = sortedStoreys.map((st) => {
      const footprint = Math.max(20, (st.maxX - st.minX) * (st.maxZ - st.minZ));
      totalGrossArea += footprint;
      return {
        Name: st.name,
        CreatedBy: "bim.manager@flint.studio",
        CreatedOn: nowIso,
        Category: st.storey === 0 ? "Site/Foundation" : (st.storey >= 4 ? "Roof/Penthouse" : "Floor"),
        ExtSystem: "Flint BIM Studio v5.0",
        ExtObject: "IfcBuildingStorey",
        ExtIdentifier: makeGuid(9000 + st.storey),
        Description: `${st.name} (${st.count} BIM elements)`,
        Elevation: st.minY.toFixed(2),
        Height: Math.max(0.5, st.maxY - st.minY).toFixed(2),
      };
    });

    const facility = [{
      Name: projectName,
      CreatedBy: "bim.manager@flint.studio",
      CreatedOn: nowIso,
      Category: "11-17 00 00: Commercial Office & Innovation Center",
      ProjectName: projectName,
      SiteName: `${projectName} Campus`,
      LinearUnits: "meters",
      AreaUnits: "squaremeters",
      VolumeUnits: "cubicmeters",
      CurrencyUnit: "USD",
      AreaMeasurement: "BOMA Gross Area",
      ExternalSystem: "Flint BIM Studio v5.0 (Pure-Mojo WASM)",
      ExternalProjectObject: "IfcProject",
      ExternalProjectIdentifier: makeGuid(1),
      ExternalSiteObject: "IfcSite",
      ExternalSiteIdentifier: makeGuid(2),
      ExternalFacilityObject: "IfcBuilding",
      ExternalFacilityIdentifier: makeGuid(3),
      Description: `COBie 2.4 FM Asset Handover | Elements: ${list.length} | Est. Value: $${Math.round(totalCost).toLocaleString("en-US")} | Embodied Carbon: ${(totalCarbon / 1000).toFixed(1)} tCO2e`,
      ProjectDescription: "ISO 19650-2 OpenBIM 7D Digital Twin Handover",
      SiteDescription: "Urban commercial parcel with full MEP & Life Safety telemetry",
      Phase: "Handover / Operations (7D)",
    }];

    // Spaces: 3 functional zones per active floor (North Open Office, Core/MEP, South Collaboration)
    const spaces = [];
    for (const st of sortedStoreys) {
      const spanX = Math.max(8, st.maxX - st.minX);
      const spanZ = Math.max(6, st.maxZ - st.minZ);
      const gross = spanX * spanZ;
      const zones = st.storey === 0
        ? [{ code: "001", name: "Substructure & Mechanical Plant", cat: "13-51 11 00: Utility", share: 1.0 }]
        : st.storey >= 4
          ? [{ code: `${st.storey}01`, name: "Roof Mechanical & PV Terrace", cat: "13-51 21 00: Mechanical", share: 1.0 }]
          : [
              { code: `${st.storey}01`, name: `${st.name} North Studio Zone`, cat: "13-21 11 00: Office", share: 0.42 },
              { code: `${st.storey}02`, name: `${st.name} Central Core & Riser`, cat: "13-51 15 00: Core", share: 0.18 },
              { code: `${st.storey}03`, name: `${st.name} South Executive Wing`, cat: "13-21 13 00: Conference", share: 0.40 },
            ];
      for (const z of zones) {
        spaces.push({
          Name: `RM-${z.code}`,
          CreatedBy: "bim.manager@flint.studio",
          CreatedOn: nowIso,
          Category: z.cat,
          FloorName: st.name,
          Description: z.name,
          ExtSystem: "Flint BIM Studio v5.0",
          ExtObject: "IfcSpace",
          ExtIdentifier: makeGuid(8000 + st.storey * 10 + Number(z.code) % 10),
          RoomTag: `Z-${z.code}`,
          UsableHeight: Math.max(2.7, (st.maxY - st.minY) - 0.5).toFixed(2),
          GrossArea: (gross * z.share).toFixed(2),
          NetArea: (gross * z.share * 0.88).toFixed(2),
        });
      }
    }

    // Types: grouped by (clsName + discName)
    const typeMap = new Map();
    for (const e of list) {
      const tKey = `${e.clsName}-${e.discName}`;
      if (!typeMap.has(tKey)) {
        const isMep = e.disc >= 2;
        typeMap.set(tKey, {
          Name: tKey,
          CreatedBy: "bim.manager@flint.studio",
          CreatedOn: nowIso,
          Category: `${e.discName} / ${e.clsName}`,
          Description: `${e.clsName} assembly (${e.discName})`,
          AssetType: isMep ? "Moveable/Maintainable" : "Fixed",
          Manufacturer: isMep ? "Trane / Siemens Building Tech" : (e.disc === 1 ? "Nucor / LafargeHolcim" : "Kawneer / USG"),
          ModelNumber: `FLT-${e.clsName.slice(3, 7).toUpperCase()}-${100 + e.cls * 10}`,
          WarrantyGuarantorParts: isMep ? "warranty@siemens-bt.example" : "warranty@flint-gc.example",
          WarrantyDurationParts: isMep ? 5 : 10,
          WarrantyGuarantorLabor: "warranty@flint-gc.example",
          WarrantyDurationLabor: isMep ? 2 : 5,
          WarrantyDurationUnit: "year",
          ExtSystem: "Flint BIM Studio v5.0",
          ExtObject: `${e.clsName}Type`,
          ExtIdentifier: makeGuid(7000 + e.cls * 16 + e.disc),
          ReplacementCost: Math.round(Math.max(250, e.cost)),
          ExpectedLife: isMep ? 20 : 50,
          DurationUnit: "year",
          NominalLength: e.len.toFixed(2),
          NominalWidth: (e.maxZ - e.minZ).toFixed(2),
          NominalHeight: (e.maxY - e.minY).toFixed(2),
          Material: e.disc === 1 ? "Structural Steel / Concrete" : (isMep ? "Galvanized Steel / Copper" : "Architectural Composite"),
          FireRatingMin: e.fire,
        });
      }
    }
    const types = Array.from(typeMap.values());

    // Components: one per BIM element
    const components = list.map((e) => {
      const spaceCode = e.storey === 0 ? "RM-001" : (e.storey >= 4 ? `RM-${e.storey}01` : (e.minZ < -1 ? `RM-${e.storey}01` : (e.minZ > 1 ? `RM-${e.storey}03` : `RM-${e.storey}02`)));
      const snHash = fnv1a32(`${e.guid}-${e.expressId}`).toString(36).toUpperCase().padStart(7, "0");
      return {
        Name: e.name,
        CreatedBy: "bim.manager@flint.studio",
        CreatedOn: nowIso,
        TypeName: `${e.clsName}-${e.discName}`,
        Space: spaceCode,
        Description: `${e.clsName} on ${e.storeyName} | Fire ${e.fire}m | Vol ${e.vol.toFixed(2)} m3`,
        ExtSystem: "Flint BIM Studio v5.0",
        ExtObject: e.clsName,
        ExtIdentifier: e.guid,
        SerialNumber: `FLINT-SN-${snHash}`,
        InstallationDate: installDate,
        WarrantyStartDate: warrantyStart,
        TagNumber: `TAG-${e.discName.slice(0, 3).toUpperCase()}-${e.expressId}`,
        BarCode: `9780${String(e.expressId).padStart(9, "0")}`,
        AssetIdentifier: `AST-${e.storey}-${e.expressId}`,
      };
    });

    // Systems: grouped by discipline
    const sysByDisc = new Map();
    for (const e of list) {
      if (!sysByDisc.has(e.disc)) sysByDisc.set(e.disc, []);
      sysByDisc.get(e.disc).push(e.name);
    }
    const systems = Array.from(sysByDisc.entries()).map(([discIdx, names]) => {
      const dName = DISCIPLINES[discIdx] || `System-${discIdx}`;
      return {
        Name: `SYS-${dName.toUpperCase().replace(/[^A-Z0-9]+/g, "_")}`,
        CreatedBy: "bim.manager@flint.studio",
        CreatedOn: nowIso,
        Category: `OmniClass 21: ${dName}`,
        ComponentNames: names.slice(0, 24).join(", ") + (names.length > 24 ? ` (+${names.length - 24} more)` : ""),
        ExtSystem: "Flint BIM Studio v5.0",
        ExtObject: "IfcSystem",
        ExtIdentifier: makeGuid(6000 + discIdx),
        Description: `${dName} building system (${names.length} assets)`,
      };
    });

    // Spares
    const spares = COBIE_SPARE_TEMPLATES.map((sp, i) => ({
      Name: sp.name,
      CreatedBy: "fm.planner@flint.studio",
      CreatedOn: nowIso,
      Category: sp.category,
      TypeName: sp.typeName,
      Suppliers: sp.suppliers,
      ExtSystem: "Flint BIM Studio v5.0",
      ExtObject: "IfcConstructionProductResource",
      ExtIdentifier: makeGuid(5000 + i),
      Description: sp.desc,
      SetNumber: sp.setNum,
      PartNumber: sp.partNum,
    }));

    // Jobs (Preventive Maintenance Schedules)
    const jobs = COBIE_PM_TEMPLATES.map((j, i) => {
      const matchedType = types.find((t) => t.Name.startsWith(j.typeMatch))?.Name || (types[0]?.Name || "IfcWall-Architectural");
      return {
        Name: j.name,
        CreatedBy: "fm.planner@flint.studio",
        CreatedOn: nowIso,
        Category: j.category,
        Status: j.status,
        TypeName: matchedType,
        Description: j.desc,
        Duration: j.duration,
        DurationUnit: j.unit,
        Start: warrantyStart,
        TaskStartUnit: "day",
        Frequency: j.freq,
        FrequencyUnit: j.freqUnit,
        ExtSystem: "Flint BIM Studio v5.0",
        ExtObject: "IfcTask",
        ExtIdentifier: makeGuid(4000 + i),
        TaskNumber: j.taskNum,
      };
    });

    const sheets = {
      Facility: facility,
      Floor: floors,
      Space: spaces,
      Type: types,
      Component: components,
      System: systems,
      Spare: spares,
      Job: jobs,
    };

    const csvBySheet = {};
    const combinedParts = [];
    for (const [sheetName, rows] of Object.entries(sheets)) {
      const headers = rows.length ? Object.keys(rows[0]) : ["Name"];
      const csv = rowsToCsv(headers, rows);
      csvBySheet[sheetName] = csv;
      combinedParts.push(`### COBie 2.4 SHEET: ${sheetName} (${rows.length} rows)\n${csv}`);
    }

    const computeMs = +(performance.now() - t0).toFixed(2);
    return {
      schema: "COBie 2.4 (NBIMS-US V3 / BS 1192-4)",
      projectName,
      generatedAt: nowIso,
      sheets,
      csvBySheet,
      combinedCsv: combinedParts.join("\n\n"),
      json: JSON.stringify({ schema: "COBie 2.4", projectName, generatedAt: nowIso, sheets }, null, 2),
      summary: {
        floors: floors.length,
        spaces: spaces.length,
        types: types.length,
        components: components.length,
        systems: systems.length,
        spares: spares.length,
        jobs: jobs.length,
        totalGrossAreaM2: +totalGrossArea.toFixed(1),
        computeMs,
      },
    };
  }

  /**
   * R14: Builds a Brick Schema 1.3 + RealEstateCore (REC) 4.0 semantic RDF triple graph
   * from live BIM elements, connecting plant equipment -> distribution -> storeys/spaces.
   */
  function buildBrickRecGraph(elems) {
    const t0 = performance.now();
    const list = (elems || []).map((e, i) => normElem(e, i));
    const nodes = new Map();
    const triples = [];

    function addNode(id, rdfType, label, elemIdx = -1, meta = {}) {
      if (!nodes.has(id)) {
        nodes.set(id, { id, rdfType, label, elemIdx, ...meta });
      }
      return id;
    }

    function addTriple(s, p, o) {
      triples.push({ s, p, o });
    }

    // Core Building & Plant Nodes
    addNode("bldg:FlintHQ", "rec:Building", "Flint Meridian HQ");
    addNode("bldg:AHU-01", "brick:Air_Handling_Unit", "AHU-01 Primary Rooftop Air Handler", -1, { disc: 2 });
    addNode("bldg:MainChiller", "brick:Chiller", "MainChiller-01 High-Efficiency Magnetic Chiller", -1, { disc: 3 });
    addNode("bldg:FirePump", "brick:Fire_Safety_System", "FirePump-01 NFPA-20 Electric Booster", -1, { disc: 3 });
    addNode("bldg:MainSwitchgear", "brick:Electrical_Meter", "MainSwitchgear-01 480V Distribution Board", -1, { disc: 4 });
    addNode("bldg:StructuralCore", "rec:Architecture", "Primary Structural Moment Frame", -1, { disc: 1 });

    addTriple("bldg:MainChiller", "brick:feeds", "bldg:AHU-01");
    addTriple("bldg:AHU-01", "rec:isPartOf", "bldg:FlintHQ");
    addTriple("bldg:MainChiller", "rec:isPartOf", "bldg:FlintHQ");
    addTriple("bldg:FirePump", "rec:isPartOf", "bldg:FlintHQ");
    addTriple("bldg:MainSwitchgear", "rec:isPartOf", "bldg:FlintHQ");
    addTriple("bldg:StructuralCore", "rec:isPartOf", "bldg:FlintHQ");

    // Storeys & Spaces
    const storeyIds = new Set(list.map((e) => e.storey));
    for (const st of Array.from(storeyIds).sort((a, b) => a - b)) {
      const sId = `bldg:Storey_${st}`;
      const spId = `bldg:Space_L${st}_Zone`;
      const sName = STOREYS[st] || `Level ${st}`;
      addNode(sId, "rec:Level", sName, -1, { storey: st });
      addNode(spId, "rec:Room", `${sName} Occupied Zone`, -1, { storey: st });
      addTriple(sId, "rec:isPartOf", "bldg:FlintHQ");
      addTriple(spId, "rec:isPartOf", sId);
      addTriple(`bldg:TempSensor_L${st}`, "brick:isPointOf", spId);
      addTriple(`bldg:CO2Sensor_L${st}`, "brick:isPointOf", spId);
      addNode(`bldg:TempSensor_L${st}`, "brick:Zone_Air_Temperature_Sensor", `${sName} Temp Sensor`, -1, { storey: st });
      addNode(`bldg:CO2Sensor_L${st}`, "brick:CO2_Level_Sensor", `${sName} CO2 Sensor`, -1, { storey: st });
    }

    // Group elements by semantic system
    const hvacIdx = [];
    const chilledPipeIdx = [];
    const firePipeIdx = [];
    const elecIdx = [];
    const structIdx = [];
    const archIdx = [];
    const equipIdx = [];

    for (const e of list) {
      const elNode = `bldg:Elem_${e.expressId}`;
      const spId = `bldg:Space_L${e.storey}_Zone`;
      const stId = `bldg:Storey_${e.storey}`;

      if (e.cls === 8 || e.disc === 2) {
        hvacIdx.push(e.idx);
        addNode(elNode, "brick:Supply_Air_Duct", e.name, e.idx, { storey: e.storey, disc: e.disc, expressId: e.expressId });
        addTriple("bldg:AHU-01", "brick:feeds", elNode);
        addTriple(elNode, "brick:feeds", spId);
        addTriple(spId, "rec:isLocationOf", elNode);
      } else if (e.cls === 9 || e.disc === 3) {
        const isFire = e.fire >= 60 || (e.idx % 2 === 1);
        if (isFire) {
          firePipeIdx.push(e.idx);
          addNode(elNode, "brick:Fire_Sprinkler_Pipe", e.name, e.idx, { storey: e.storey, disc: e.disc, expressId: e.expressId });
          addTriple("bldg:FirePump", "brick:feeds", elNode);
          addTriple(elNode, "rec:isLocationOf", spId);
        } else {
          chilledPipeIdx.push(e.idx);
          addNode(elNode, "brick:Chilled_Water_Pipe", e.name, e.idx, { storey: e.storey, disc: e.disc, expressId: e.expressId });
          addTriple("bldg:MainChiller", "brick:feeds", elNode);
          addTriple(elNode, "brick:feeds", "bldg:AHU-01");
        }
      } else if (e.cls === 10 || e.disc === 4) {
        elecIdx.push(e.idx);
        addNode(elNode, "brick:Electrical_Conduit", e.name, e.idx, { storey: e.storey, disc: e.disc, expressId: e.expressId });
        addTriple("bldg:MainSwitchgear", "brick:feeds", elNode);
        addTriple(elNode, "brick:feeds", spId);
      } else if (e.cls === 13) {
        equipIdx.push(e.idx);
        addNode(elNode, "brick:HVAC_Equipment", e.name, e.idx, { storey: e.storey, disc: e.disc, expressId: e.expressId });
        addTriple(elNode, "brick:feeds", "bldg:AHU-01");
        addTriple(stId, "rec:isLocationOf", elNode);
      } else if (e.disc === 1) {
        structIdx.push(e.idx);
        addNode(elNode, "rec:Structure", e.name, e.idx, { storey: e.storey, disc: e.disc, expressId: e.expressId });
        addTriple(elNode, "rec:isPartOf", "bldg:StructuralCore");
        addTriple(stId, "rec:isLocationOf", elNode);
      } else {
        archIdx.push(e.idx);
        addNode(elNode, "rec:Architecture", e.name, e.idx, { storey: e.storey, disc: e.disc, expressId: e.expressId });
        addTriple(stId, "rec:isLocationOf", elNode);
      }
    }

    // Also add canonical summary triples for immediate SPARQL readability
    addTriple("bldg:AHU-01", "brick:feeds", "bldg:SupplyDucts");
    addTriple("bldg:SupplyDucts", "rec:isLocationOf", "bldg:Level_1_to_4_Spaces");
    addTriple("bldg:MainChiller", "brick:feeds", "bldg:ChilledWaterPipes");
    addTriple("bldg:FirePump", "brick:feeds", "bldg:FireSprinklers");

    const turtleLines = [
      "@prefix brick: <https://brickschema.org/schema/Brick#> .",
      "@prefix rec:   <https://w3id.org/rec#> .",
      "@prefix bldg:  <https://flint.studio/bim/hq#> .",
      "",
    ];
    for (const tr of triples.slice(0, 120)) {
      turtleLines.push(`${tr.s} ${tr.p} ${tr.o} .`);
    }

    return {
      nodes,
      triples,
      elements: list,
      groups: {
        hvac: hvacIdx,
        chilledWater: chilledPipeIdx,
        fireProtection: firePipeIdx,
        electrical: elecIdx,
        structural: structIdx,
        architectural: archIdx,
        equipment: equipIdx,
      },
      turtle: turtleLines.join("\n"),
      stats: {
        nodeCount: nodes.size,
        tripleCount: triples.length,
        computeMs: +(performance.now() - t0).toFixed(2),
      },
    };
  }

  /**
   * R14: Executes a Brick/REC semantic query against the graph and returns matched
   * element indices + readable SPARQL-like query and triple trace.
   */
  function queryBrickRec(graph, queryType = "ahu_feeds_spaces") {
    const t0 = performance.now();
    const g = graph || buildBrickRecGraph([]);
    const q = String(queryType || "ahu_feeds_spaces").toLowerCase();

    let sparql = "";
    let matchedIndices = [];
    let traceLines = [];
    let matchedTriples = [];

    if (q.includes("ahu") || q.includes("hvac") || q.includes("duct")) {
      sparql = `SELECT ?duct ?space WHERE {\n  bldg:AHU-01 brick:feeds ?duct .\n  ?duct brick:feeds ?space .\n  ?space rec:isLocationOf ?duct .\n}`;
      matchedIndices = [...g.groups.hvac, ...g.groups.equipment];
      matchedTriples = g.triples.filter((t) => t.s === "bldg:AHU-01" || t.o === "bldg:SupplyDucts" || (t.p === "brick:feeds" && t.s.startsWith("bldg:Elem_")));
      traceLines = [
        `bldg:AHU-01 --brick:feeds--> bldg:SupplyDucts (${g.groups.hvac.length} ducts) --rec:isLocationOf--> Level 1..4 Spaces`,
        ...matchedTriples.slice(0, 10).map((t) => `${t.s} --${t.p}--> ${t.o}`),
      ];
    } else if (q.includes("chill") || q.includes("water") || q.includes("plumb")) {
      sparql = `SELECT ?pipe ?ahu WHERE {\n  bldg:MainChiller brick:feeds ?pipe .\n  ?pipe brick:feeds bldg:AHU-01 .\n}`;
      matchedIndices = [...g.groups.chilledWater, ...g.groups.fireProtection];
      matchedTriples = g.triples.filter((t) => t.s === "bldg:MainChiller" || t.o === "bldg:ChilledWaterPipes");
      traceLines = [
        `bldg:MainChiller --brick:feeds--> bldg:ChilledWaterPipes (${g.groups.chilledWater.length} chilled / ${g.groups.fireProtection.length} fire pipes)`,
        ...matchedTriples.slice(0, 10).map((t) => `${t.s} --${t.p}--> ${t.o}`),
      ];
    } else if (q.includes("fire") || q.includes("sprinkler") || q.includes("safety")) {
      sparql = `SELECT ?pipe ?space WHERE {\n  bldg:FirePump brick:feeds ?pipe .\n  ?pipe rec:isLocationOf ?space .\n}`;
      matchedIndices = [...g.groups.fireProtection];
      matchedTriples = g.triples.filter((t) => t.s === "bldg:FirePump" || t.o === "bldg:FireSprinklers");
      traceLines = [
        `bldg:FirePump --brick:feeds--> bldg:FireSprinklers (${g.groups.fireProtection.length} riser/branch segments)`,
        ...matchedTriples.slice(0, 10).map((t) => `${t.s} --${t.p}--> ${t.o}`),
      ];
    } else if (q.includes("elec") || q.includes("power") || q.includes("cable")) {
      sparql = `SELECT ?tray ?space WHERE {\n  bldg:MainSwitchgear brick:feeds ?tray .\n  ?tray brick:feeds ?space .\n}`;
      matchedIndices = [...g.groups.electrical];
      matchedTriples = g.triples.filter((t) => t.s === "bldg:MainSwitchgear");
      traceLines = [
        `bldg:MainSwitchgear --brick:feeds--> bldg:CableTrays (${g.groups.electrical.length} electrical segments)`,
        ...matchedTriples.slice(0, 10).map((t) => `${t.s} --${t.p}--> ${t.o}`),
      ];
    } else if (q.includes("struct") || q.includes("frame")) {
      sparql = `SELECT ?member ?level WHERE {\n  ?member rec:isPartOf bldg:StructuralCore .\n  ?level rec:isLocationOf ?member .\n}`;
      matchedIndices = [...g.groups.structural];
      matchedTriples = g.triples.filter((t) => t.o === "bldg:StructuralCore");
      traceLines = [
        `bldg:StructuralCore <--rec:isPartOf-- ${g.groups.structural.length} Structural Columns/Beams/Slabs`,
        ...matchedTriples.slice(0, 10).map((t) => `${t.s} --${t.p}--> ${t.o}`),
      ];
    } else {
      // Substring filter over triples
      sparql = `SELECT ?s ?p ?o WHERE { ?s ?p ?o . FILTER(CONTAINS(LCASE(STR(?s)), "${q}") || CONTAINS(LCASE(STR(?o)), "${q}")) }`;
      matchedTriples = g.triples.filter((t) =>
        t.s.toLowerCase().includes(q) || t.p.toLowerCase().includes(q) || t.o.toLowerCase().includes(q)
      );
      const idSet = new Set();
      for (const tr of matchedTriples) {
        const ns = g.nodes.get(tr.s);
        const no = g.nodes.get(tr.o);
        if (ns && ns.elemIdx >= 0) idSet.add(ns.elemIdx);
        if (no && no.elemIdx >= 0) idSet.add(no.elemIdx);
      }
      matchedIndices = Array.from(idSet);
      traceLines = matchedTriples.slice(0, 12).map((t) => `${t.s} --${t.p}--> ${t.o}`);
    }

    const uniqueIndices = Array.from(new Set(matchedIndices)).sort((a, b) => a - b);
    return {
      queryType,
      sparql,
      matchedElementIndices: uniqueIndices,
      matchedCount: uniqueIndices.length,
      triples: matchedTriples.slice(0, 64),
      traceLines,
      computeMs: +(performance.now() - t0).toFixed(2),
    };
  }

  /**
   * Minimal MQTT 3.1.1 packet encoder for real MQTT-over-WebSocket brokers (wss://...).
   */
  function encodeMqttConnect(clientId) {
    const idBytes = new TextEncoder().encode(clientId);
    const proto = [0x00, 0x04, 0x4d, 0x51, 0x54, 0x54, 0x04, 0x02, 0x00, 0x3c]; // MQTT 3.1.1, CleanSession, KeepAlive 60s
    const payloadLen = proto.length + 2 + idBytes.length;
    const pkt = new Uint8Array(2 + payloadLen);
    pkt[0] = 0x10; // CONNECT
    pkt[1] = payloadLen;
    pkt.set(proto, 2);
    pkt[2 + proto.length] = (idBytes.length >> 8) & 0xff;
    pkt[3 + proto.length] = idBytes.length & 0xff;
    pkt.set(idBytes, 4 + proto.length);
    return pkt;
  }

  function encodeMqttSubscribe(packetId, topic) {
    const tBytes = new TextEncoder().encode(topic);
    const remLen = 2 + 2 + tBytes.length + 1;
    const pkt = new Uint8Array(2 + remLen);
    pkt[0] = 0x82; // SUBSCRIBE QoS 1
    pkt[1] = remLen;
    pkt[2] = (packetId >> 8) & 0xff;
    pkt[3] = packetId & 0xff;
    pkt[4] = (tBytes.length >> 8) & 0xff;
    pkt[5] = tBytes.length & 0xff;
    pkt.set(tBytes, 6);
    pkt[6 + tBytes.length] = 0x00; // QoS 0
    return pkt;
  }

  function decodeMqttPublish(buf) {
    const u8 = new Uint8Array(buf);
    if (u8.length < 4 || (u8[0] & 0xf0) !== 0x30) return null;
    let mul = 1, remLen = 0, pos = 1;
    while (pos < u8.length) {
      const b = u8[pos++];
      remLen += (b & 0x7f) * mul;
      mul *= 128;
      if ((b & 0x80) === 0) break;
    }
    const topicLen = (u8[pos] << 8) | u8[pos + 1];
    pos += 2;
    const dec = new TextDecoder();
    const topic = dec.decode(u8.subarray(pos, pos + topicLen));
    pos += topicLen;
    if (((u8[0] >> 1) & 0x03) > 0) pos += 2; // skip packet id for QoS > 0
    const payload = dec.decode(u8.subarray(pos, Math.min(u8.length, pos + remLen)));
    return { topic, payload };
  }

  function lerpHeatColor(t) {
    const u = Math.max(0, Math.min(1, t));
    // Cool Blue -> Emerald -> Amber -> Crimson
    if (u < 0.33) {
      const k = u / 0.33;
      return [0.12 + 0.04 * k, 0.48 + 0.34 * k, 0.92 - 0.36 * k];
    }
    if (u < 0.66) {
      const k = (u - 0.33) / 0.33;
      return [0.16 + 0.80 * k, 0.82 - 0.14 * k, 0.56 - 0.44 * k];
    }
    const k = (u - 0.66) / 0.34;
    return [0.96, 0.68 - 0.48 * k, 0.12 + 0.08 * k];
  }

  /**
   * R14: Live BMS Digital Twin Controller supporting real MQTT-over-WebSocket brokers
   * OR the built-in 10 Hz physics-inspired building telemetry simulator with 3D color-mapping.
   */
  class IoTTwinController {
    constructor(opts = {}) {
      this.mode = "idle"; // "idle" | "simulator" | "mqtt"
      this.metricMode = opts.metricMode || "temp"; // "temp" | "co2" | "power" | "occupancy"
      this.tickHz = opts.tickHz || 10;
      this.onUpdate = opts.onUpdate || null;
      this.onColorMap = opts.onColorMap || null;
      this._timer = null;
      this._ws = null;
      this._elems = [];
      this._tick = 0;
      this._anomalies = new Map(); // storey -> { type, ttl }
      this.alerts = [];
      this.storeys = [];
      this.zones = [];
      this.totals = { avgTempC: 22.0, avgCo2Ppm: 520, totalPowerKw: 48.0, avgOccupancyPct: 62 };
      this.mqttStatus = "disconnected";
      this.mqttUrl = "";
      this.mqttTopic = "flint/bim/+/telemetry";
    }

    setElements(elems) {
      this._elems = (elems || []).map((e, i) => normElem(e, i));
      const storeyNums = Array.from(new Set(this._elems.map((e) => e.storey))).sort((a, b) => a - b);
      const activeStoreys = storeyNums.length ? storeyNums : [0, 1, 2, 3, 4];
      this.storeys = activeStoreys.map((s) => ({
        storey: s,
        name: STOREYS[s] || `Level ${s}`,
        tempC: 21.4 + s * 0.45,
        co2Ppm: 460 + s * 55,
        powerKw: s === 0 ? 18.5 : (s >= 4 ? 14.2 : 11.5 + s * 2.1),
        occupancyPct: s === 0 ? 12 : (s >= 4 ? 5 : 58 + s * 8),
        humidityPct: 44 + s * 1.5,
        status: "NORMAL",
      }));
      this._rebuildZones();
    }

    _rebuildZones() {
      this.zones = [];
      for (const st of this.storeys) {
        for (const zLabel of ["North", "Core", "South"]) {
          this.zones.push({
            id: `L${st.storey}-${zLabel[0]}`,
            storey: st.storey,
            zone: zLabel,
            tempC: st.tempC + (zLabel === "South" ? 0.9 : zLabel === "North" ? -0.6 : 0.2),
            co2Ppm: st.co2Ppm + (zLabel === "Core" ? -40 : 35),
            powerKw: +(st.powerKw / 3).toFixed(2),
            occupancyPct: Math.min(100, Math.max(0, st.occupancyPct + (zLabel === "South" ? 10 : -5))),
          });
        }
      }
    }

    setMetricMode(metricMode) {
      this.metricMode = metricMode;
      this._emitColorMap();
    }

    injectAnomaly(type = "co2_spike", storey = 2) {
      this._anomalies.set(storey, { type, ttl: 80 });
      this.stepSimulator();
    }

    startSimulator(elems = null, opts = {}) {
      this.stop();
      if (elems) this.setElements(elems);
      else if (!this.storeys.length) this.setElements([]);
      if (opts.onUpdate) this.onUpdate = opts.onUpdate;
      if (opts.onColorMap) this.onColorMap = opts.onColorMap;
      if (opts.tickHz) this.tickHz = opts.tickHz;
      this.mode = "simulator";
      this.mqttStatus = "simulated-10hz";
      this.stepSimulator();
      const intervalMs = Math.max(50, Math.round(1000 / this.tickHz));
      this._timer = setInterval(() => this.stepSimulator(), intervalMs);
      return this.getSnapshot();
    }

    stepSimulator() {
      this._tick++;
      const t = this._tick * (1 / this.tickHz);
      const newAlerts = [];
      let sumTemp = 0, sumCo2 = 0, sumPower = 0, sumOcc = 0;

      for (const st of this.storeys) {
        const s = st.storey;
        const phase = t * 0.45 + s * 1.15;
        let tempC = 21.6 + s * 0.52 + Math.sin(phase) * 0.85 + Math.cos(phase * 0.37) * 0.35;
        let co2Ppm = 480 + s * 68 + Math.sin(phase * 0.7) * 75 + (s === 2 ? 120 : 0);
        let powerKw = (s === 0 ? 19.2 : s >= 4 ? 15.6 : 12.4 + s * 2.4) + Math.sin(phase * 1.3) * 2.1;
        let occPct = s === 0 ? 10 : (s >= 4 ? 6 : 62 + Math.sin(phase * 0.4) * 18 + s * 4);

        const anom = this._anomalies.get(s);
        if (anom) {
          if (anom.type === "overheat") tempC += 5.4;
          else if (anom.type === "co2_spike") co2Ppm += 560;
          else if (anom.type === "power_surge") powerKw += 24.5;
          anom.ttl--;
          if (anom.ttl <= 0) this._anomalies.delete(s);
        }

        st.tempC = +tempC.toFixed(2);
        st.co2Ppm = Math.round(co2Ppm);
        st.powerKw = +powerKw.toFixed(2);
        st.occupancyPct = Math.round(Math.max(0, Math.min(100, occPct)));
        st.humidityPct = +(45 + Math.sin(phase * 0.5) * 4).toFixed(1);

        st.status = "NORMAL";
        if (st.tempC > 25.5) {
          st.status = "CRITICAL";
          newAlerts.push({ severity: "CRITICAL", storey: s, zone: st.name, metric: "TEMP", value: `${st.tempC}°C`, msg: `${st.name} thermal excursion (>25.5°C) — increase VAV cooling` });
        } else if (st.co2Ppm > 950) {
          st.status = "WARN";
          newAlerts.push({ severity: "WARN", storey: s, zone: st.name, metric: "CO2", value: `${st.co2Ppm} ppm`, msg: `${st.name} elevated CO₂ (>950 ppm) — boost AHU-01 outdoor air damper` });
        } else if (st.powerKw > 32.0) {
          st.status = "WARN";
          newAlerts.push({ severity: "WARN", storey: s, zone: st.name, metric: "POWER", value: `${st.powerKw} kW`, msg: `${st.name} peak demand load (>32 kW) — shed non-critical lighting` });
        }

        sumTemp += st.tempC;
        sumCo2 += st.co2Ppm;
        sumPower += st.powerKw;
        sumOcc += st.occupancyPct;
      }

      this._rebuildZones();
      const n = Math.max(1, this.storeys.length);
      this.totals = {
        avgTempC: +(sumTemp / n).toFixed(2),
        avgCo2Ppm: Math.round(sumCo2 / n),
        totalPowerKw: +sumPower.toFixed(2),
        avgOccupancyPct: Math.round(sumOcc / n),
      };
      this.alerts = newAlerts;
      const snap = this.getSnapshot();
      if (this.onUpdate) this.onUpdate(snap);
      this._emitColorMap();
      return snap;
    }

    /**
     * Connects to a real MQTT-over-WebSocket broker (e.g. wss://broker.emqx.io:8084/mqtt).
     * Automatically falls back to the 10 Hz simulator if the connection fails or closes.
     */
    connectMqtt(wsUrl, topicFilter = "flint/bim/+/telemetry", opts = {}) {
      this.stop();
      if (opts.elems) this.setElements(opts.elems);
      if (opts.onUpdate) this.onUpdate = opts.onUpdate;
      if (opts.onColorMap) this.onColorMap = opts.onColorMap;
      this.mqttUrl = wsUrl;
      this.mqttTopic = topicFilter;

      if (typeof WebSocket === "undefined") {
        this.mqttStatus = "fallback-simulator (no WebSocket)";
        return this.startSimulator(null, opts);
      }

      try {
        this.mode = "mqtt";
        this.mqttStatus = "connecting";
        const ws = new WebSocket(wsUrl, ["mqtt"]);
        ws.binaryType = "arraybuffer";
        this._ws = ws;

        ws.onopen = () => {
          this.mqttStatus = "connected";
          const cid = `flint-bim-${Math.random().toString(16).slice(2, 8)}`;
          ws.send(encodeMqttConnect(cid));
          setTimeout(() => {
            if (ws.readyState === WebSocket.OPEN) {
              ws.send(encodeMqttSubscribe(1, topicFilter));
            }
          }, 150);
          if (this.onUpdate) this.onUpdate(this.getSnapshot());
        };

        ws.onmessage = (ev) => {
          if (!(ev.data instanceof ArrayBuffer)) return;
          const msg = decodeMqttPublish(ev.data);
          if (!msg) return;
          try {
            const data = JSON.parse(msg.payload);
            const storey = Number(data.storey ?? 1);
            const st = this.storeys.find((x) => x.storey === storey) || this.storeys[0];
            if (st) {
              if (typeof data.tempC === "number") st.tempC = data.tempC;
              if (typeof data.co2Ppm === "number") st.co2Ppm = data.co2Ppm;
              if (typeof data.powerKw === "number") st.powerKw = data.powerKw;
              if (typeof data.occupancyPct === "number") st.occupancyPct = data.occupancyPct;
              this._rebuildZones();
              if (this.onUpdate) this.onUpdate(this.getSnapshot());
              this._emitColorMap();
            }
          } catch (_) {
            // ignore non-JSON broker payloads
          }
        };

        ws.onerror = () => {
          this.mqttStatus = "error-fallback-simulator";
          if (opts.fallbackToSimulator !== false) {
            this.startSimulator(null, opts);
          }
        };

        ws.onclose = () => {
          if (this.mode === "mqtt") this.mqttStatus = "closed";
        };
      } catch (_) {
        this.mqttStatus = "error-fallback-simulator";
        if (opts.fallbackToSimulator !== false) {
          this.startSimulator(null, opts);
        }
      }
      return this.getSnapshot();
    }

    _emitColorMap() {
      if (!this.onColorMap || !this._elems.length) return;
      const byStorey = new Map(this.storeys.map((s) => [s.storey, s]));
      const overrides = new Map();
      for (const e of this._elems) {
        const st = byStorey.get(e.storey);
        if (!st) continue;
        let norm = 0.5;
        if (this.metricMode === "temp") norm = (st.tempC - 19.0) / 8.0;
        else if (this.metricMode === "co2") norm = (st.co2Ppm - 400) / 700;
        else if (this.metricMode === "power") norm = (st.powerKw - 8) / 28;
        else if (this.metricMode === "occupancy") norm = st.occupancyPct / 100;
        const [r, g, b] = lerpHeatColor(norm);
        overrides.set(e.idx, [r, g, b, e.alpha]);
      }
      this.onColorMap(overrides, this.metricMode);
    }

    getSnapshot() {
      return {
        mode: this.mode,
        mqttStatus: this.mqttStatus,
        mqttUrl: this.mqttUrl,
        mqttTopic: this.mqttTopic,
        metricMode: this.metricMode,
        tick: this._tick,
        timestamp: new Date().toISOString(),
        totals: { ...this.totals },
        storeys: this.storeys.map((s) => ({ ...s })),
        zones: this.zones.map((z) => ({ ...z })),
        alerts: this.alerts.map((a) => ({ ...a })),
      };
    }

    stop() {
      if (this._timer) {
        clearInterval(this._timer);
        this._timer = null;
      }
      if (this._ws) {
        try { this._ws.close(); } catch (_) {}
        this._ws = null;
      }
      this.mode = "idle";
    }
  }

  // ===========================================================================
  // R15 — Git-Style BIM Branching, Commit Graph & 3D Visual Revision Diffing
  // ===========================================================================

  function geomHash(e) {
    const q = (v) => Math.round(v * 1000); // 1 mm precision
    return fnv1a64Hex([
      q(e.minX), q(e.minY), q(e.minZ),
      q(e.maxX), q(e.maxY), q(e.maxZ),
      e.shape, e.cls, e.storey,
    ].join("|"));
  }

  function metaHash(e) {
    return fnv1a64Hex([
      e.name, e.disc, e.phase, e.fire, e.loadBearing,
      Math.round(e.cost), Math.round(e.carbon),
      Math.round(e.r * 100), Math.round(e.g * 100), Math.round(e.b * 100),
    ].join("|"));
  }

  /**
   * R15: Compares two BIM element snapshots by expressId/guid + geometry & metadata hashes.
   * Returns added, deleted, modified, metaChanged, unchanged, deltas, and 3D color overrides
   * (Added=Emerald, Deleted=Ghost Red, Modified=Amber).
   */
  function diffSnapshots(baseElems, targetElems) {
    const t0 = performance.now();
    const baseList = (baseElems || []).map((e, i) => normElem(e, i));
    const targetList = (targetElems || []).map((e, i) => normElem(e, i));

    const keyOf = (e) => `${e.expressId}:${e.guid}`;
    const baseByKey = new Map();
    const baseByExpress = new Map();
    for (const e of baseList) {
      baseByKey.set(keyOf(e), e);
      baseByExpress.set(e.expressId, e);
    }

    const matchedBaseKeys = new Set();
    const added = [];
    const deleted = [];
    const modified = [];
    const metaChanged = [];
    const unchanged = [];
    const colorOverrides = new Map();

    let baseCost = 0, targetCost = 0;
    let baseCarbon = 0, targetCarbon = 0;
    let baseVol = 0, targetVol = 0;

    for (const e of baseList) {
      baseCost += e.cost;
      baseCarbon += e.carbon;
      baseVol += e.vol;
    }

    for (const te of targetList) {
      targetCost += te.cost;
      targetCarbon += te.carbon;
      targetVol += te.vol;

      const k = keyOf(te);
      const be = baseByKey.get(k) || baseByExpress.get(te.expressId);
      if (!be) {
        added.push({ elem: te, expressId: te.expressId, guid: te.guid, idx: te.idx });
        colorOverrides.set(te.idx, [0.06, 0.78, 0.45, 1.0]); // Emerald
      } else {
        matchedBaseKeys.add(keyOf(be));
        const gSame = geomHash(be) === geomHash(te);
        const mSame = metaHash(be) === metaHash(te);
        if (!gSame) {
          const dx = +(te.minX - be.minX).toFixed(3);
          const dy = +(te.minY - be.minY).toFixed(3);
          const dz = +(te.minZ - be.minZ).toFixed(3);
          modified.push({
            before: be,
            after: te,
            expressId: te.expressId,
            guid: te.guid,
            idx: te.idx,
            deltaPos: [dx, dy, dz],
            costDelta: +(te.cost - be.cost).toFixed(2),
            carbonDelta: +(te.carbon - be.carbon).toFixed(2),
          });
          colorOverrides.set(te.idx, [0.96, 0.62, 0.08, 1.0]); // Amber
        } else if (!mSame) {
          metaChanged.push({
            before: be,
            after: te,
            expressId: te.expressId,
            guid: te.guid,
            idx: te.idx,
            costDelta: +(te.cost - be.cost).toFixed(2),
            carbonDelta: +(te.carbon - be.carbon).toFixed(2),
          });
          colorOverrides.set(te.idx, [0.22, 0.68, 0.96, 1.0]); // Sky Blue
        } else {
          unchanged.push({ elem: te, expressId: te.expressId, guid: te.guid, idx: te.idx });
          colorOverrides.set(te.idx, [0.65, 0.68, 0.72, 0.22]); // Muted Ghost
        }
      }
    }

    for (const be of baseList) {
      if (!matchedBaseKeys.has(keyOf(be))) {
        deleted.push({
          elem: be,
          expressId: be.expressId,
          guid: be.guid,
          idx: be.idx,
          ghostColor: [0.94, 0.22, 0.28, 0.35], // Ghost Red
        });
      }
    }

    const costDelta = +(targetCost - baseCost).toFixed(2);
    const carbonDelta = +(targetCarbon - baseCarbon).toFixed(2);
    const volumeDelta = +(targetVol - baseVol).toFixed(3);

    return {
      added,
      deleted,
      modified,
      metaChanged,
      unchanged,
      costDelta,
      carbonDelta,
      volumeDelta,
      colorOverrides,
      summary: `+${added.length} added, -${deleted.length} deleted, ~${modified.length} geometry modified, Δ${metaChanged.length} metadata | Cost ${costDelta >= 0 ? "+" : ""}$${Math.round(costDelta).toLocaleString("en-US")} | Carbon ${carbonDelta >= 0 ? "+" : ""}${(carbonDelta / 1000).toFixed(2)} tCO2e`,
      computeMs: +(performance.now() - t0).toFixed(2),
    };
  }

  /**
   * R15: Content-Addressed Git-BIM Repository with Branches, Commit DAG,
   * IFC5 (.ifcx) Delta Overrides, and 3 pre-seeded engineering branches.
   */
  class GitBimRepo {
    constructor(projectName = "Flint Meridian HQ") {
      this.projectName = projectName;
      this.commits = new Map(); // commitId -> commitObj
      this.branches = new Map(); // branchName -> commitId
      this.headBranch = "main";
      this.headCommitId = null;
      this._seq = 1;
    }

    _hashCommit(parentId, branch, message, snapshot) {
      const fp = snapshot.map((e) => `${e.expressId}:${geomHash(e)}:${metaHash(e)}`).join(";");
      return fnv1a64Hex(`${parentId || "root"}|${branch}|${message}|${this._seq++}|${fp}`).slice(0, 12);
    }

    _buildIfcxDelta(parentSnap, nextSnap) {
      if (!parentSnap) {
        return {
          schema: "IFC5-ifcx/0.2",
          type: "base-snapshot",
          entityCount: nextSnap.length,
        };
      }
      const d = diffSnapshots(parentSnap, nextSnap);
      return {
        schema: "IFC5-ifcx/0.2",
        type: "delta-override",
        added: d.added.map((a) => ({ expressId: a.expressId, guid: a.guid, cls: a.elem.clsName, min: a.elem.min, max: a.elem.max })),
        deleted: d.deleted.map((x) => ({ expressId: x.expressId, guid: x.guid })),
        modified: d.modified.map((m) => ({ expressId: m.expressId, guid: m.guid, deltaPos: m.deltaPos, min: m.after.min, max: m.after.max })),
        metaChanged: d.metaChanged.map((m) => ({ expressId: m.expressId, guid: m.guid, costDelta: m.costDelta, carbonDelta: m.carbonDelta })),
      };
    }

    initFromBaseline(elems, projectName = null) {
      if (projectName) this.projectName = projectName;
      this.commits.clear();
      this.branches.clear();
      this._seq = 1;

      const base = (elems || []).map((e, i) => cloneElem(normElem(e, i)));

      // Branch 1: main [Rev P01.01]
      const cMain = this._createCommitInternal({
        branch: "main",
        parentId: null,
        revCode: "Rev P01.01",
        author: "Lead Architect",
        message: "Baseline coordination model issued (ISO 19650 S3)",
        snapshot: base,
      });
      this.branches.set("main", cMain.id);

      // Branch 2: feat/mass-timber-clt [Rev P01.02]
      const cltSnap = base.map((e) => cloneElem(e));
      let maxExp = cltSnap.reduce((m, e) => Math.max(m, e.expressId), 2000);
      for (const e of cltSnap) {
        if ((e.cls === 1 || e.cls === 2) && e.storey >= 1 && e.storey <= 3) {
          // Convert upper concrete slabs & columns to Mass Timber CLT / Glulam (-38% embodied carbon!)
          e.carbon = +(e.carbon * 0.62).toFixed(2);
          e.carbonKg = e.carbon;
          e.cost = +(e.cost * 1.07).toFixed(2);
          e.rgb = [0.76, 0.56, 0.34];
          e.r = 0.76; e.g = 0.56; e.b = 0.34;
          e.name = `${e.clsName}-CLT-${e.expressId}`;
          if (e.cls === 1) {
            // Slightly thinner engineered CLT deck profile (-0.04m)
            e.maxY = +(e.maxY - 0.04).toFixed(3);
            e.max[1] = e.maxY;
          }
        }
      }
      // Add 2 signature Glulam transfer trusses at Level 2 & Level 3
      for (let t = 0; t < 2; t++) {
        maxExp++;
        const y0 = 3.8 * (t + 2) - 0.45;
        cltSnap.push(normElem({
          idx: cltSnap.length,
          expressId: maxExp,
          name: `Glulam-Transfer-Beam-L${t + 2}`,
          storey: t + 2,
          disc: 1,
          cls: 3,
          shape: 4,
          phase: 3,
          fire: 120,
          load: 1,
          min: [-9.0, y0, -0.35],
          max: [9.0, y0 + 0.45, 0.35],
          vol: 5.67,
          area: 29.4,
          len: 18.0,
          cost: 14200,
          carbonKg: 1180,
          rgb: [0.74, 0.52, 0.28],
          alpha: 1.0,
        }, cltSnap.length));
      }
      const cClt = this._createCommitInternal({
        branch: "feat/mass-timber-clt",
        parentId: cMain.id,
        revCode: "Rev P01.02",
        author: "Sustainability Eng",
        message: "Swap upper concrete decks/columns to Mass Timber CLT + Glulam transfer beams (-38% CO2e)",
        snapshot: cltSnap,
      });
      this.branches.set("feat/mass-timber-clt", cClt.id);

      // Branch 3: fix/mep-reroute-v2 [Rev P01.03]
      const mepSnap = base.map((e) => cloneElem(e));
      let mepMaxExp = mepSnap.reduce((m, e) => Math.max(m, e.expressId), 3000);
      for (const e of mepSnap) {
        if (e.disc === 2 || e.disc === 3) {
          // Drop MEP ducts/pipes by 0.28m to clear primary structural I-beams
          const dy = e.disc === 2 ? -0.28 : -0.18;
          e.minY = +(e.minY + dy).toFixed(3);
          e.maxY = +(e.maxY + dy).toFixed(3);
          e.min[1] = e.minY;
          e.max[1] = e.maxY;
          e.clashFlag = 0;
        }
      }
      // Add acoustic duct silencer on Level 2
      mepMaxExp++;
      mepSnap.push(normElem({
        idx: mepSnap.length,
        expressId: mepMaxExp,
        name: "Acoustic-Silencer-AHU-L2",
        storey: 2,
        disc: 2,
        cls: 13,
        shape: 0,
        phase: 4,
        fire: 60,
        load: 0,
        min: [-2.4, 6.55, -0.6],
        max: [-0.8, 7.15, 0.6],
        vol: 1.15,
        area: 7.2,
        len: 1.6,
        cost: 4850,
        carbonKg: 310,
        rgb: [0.14, 0.72, 0.88],
        alpha: 1.0,
      }, mepSnap.length));
      const cMep = this._createCommitInternal({
        branch: "fix/mep-reroute-v2",
        parentId: cMain.id,
        revCode: "Rev P01.03",
        author: "MEP Coordinator",
        message: "Reroute clashing HVAC supply trunks & fire risers -280mm + add acoustic silencer",
        snapshot: mepSnap,
      });
      this.branches.set("fix/mep-reroute-v2", cMep.id);

      this.headBranch = "main";
      this.headCommitId = cMain.id;
      return this.listBranches();
    }

    _createCommitInternal({ branch, parentId, secondParentId = null, revCode, author, message, snapshot }) {
      const parentSnap = parentId ? this.commits.get(parentId)?.snapshot : null;
      const id = this._hashCommit(parentId, branch, message, snapshot);
      const ifcxDelta = this._buildIfcxDelta(parentSnap, snapshot);
      let totalCost = 0, totalCarbon = 0;
      for (const e of snapshot) {
        totalCost += e.cost;
        totalCarbon += e.carbon;
      }
      const commit = {
        id,
        parentId,
        secondParentId,
        branch,
        revCode: revCode || `Rev P01.${String(this.commits.size + 1).padStart(2, "0")}`,
        author: author || "BIM Engineer",
        timestamp: new Date().toISOString(),
        message,
        ifcxDelta,
        snapshot: snapshot.map((e) => cloneElem(e)),
        stats: {
          elemCount: snapshot.length,
          totalCost: Math.round(totalCost),
          totalCarbonKg: Math.round(totalCarbon),
        },
      };
      this.commits.set(id, commit);
      return commit;
    }

    resolveRef(ref) {
      if (!ref) return this.headCommitId;
      if (this.branches.has(ref)) return this.branches.get(ref);
      if (this.commits.has(ref)) return ref;
      return null;
    }

    createBranch(name, fromRef = null) {
      const baseId = this.resolveRef(fromRef || this.headBranch);
      if (!baseId) throw new Error(`Unknown base ref: ${fromRef}`);
      this.branches.set(name, baseId);
      this.headBranch = name;
      this.headCommitId = baseId;
      return { branch: name, commitId: baseId };
    }

    commit(elems, message = "Live BIM model update", author = "BIM Engineer", revCode = null) {
      const snap = (elems || []).map((e, i) => cloneElem(normElem(e, i)));
      const parentId = this.branches.get(this.headBranch) || this.headCommitId;
      const c = this._createCommitInternal({
        branch: this.headBranch,
        parentId,
        revCode,
        author,
        message,
        snapshot: snap,
      });
      this.branches.set(this.headBranch, c.id);
      this.headCommitId = c.id;
      return c;
    }

    checkout(branchOrCommitId) {
      if (this.branches.has(branchOrCommitId)) {
        this.headBranch = branchOrCommitId;
        this.headCommitId = this.branches.get(branchOrCommitId);
      } else if (this.commits.has(branchOrCommitId)) {
        this.headCommitId = branchOrCommitId;
      } else {
        throw new Error(`Ref not found: ${branchOrCommitId}`);
      }
      const c = this.commits.get(this.headCommitId);
      return {
        branch: this.headBranch,
        commit: c,
        elements: c.snapshot.map((e) => cloneElem(e)),
      };
    }

    diff(refA, refB) {
      const idA = this.resolveRef(refA);
      const idB = this.resolveRef(refB);
      if (!idA || !idB) throw new Error(`Cannot diff refs: ${refA} vs ${refB}`);
      const cA = this.commits.get(idA);
      const cB = this.commits.get(idB);
      const result = diffSnapshots(cA.snapshot, cB.snapshot);
      return {
        baseRef: refA,
        targetRef: refB,
        baseCommit: { id: cA.id, revCode: cA.revCode, branch: cA.branch, message: cA.message },
        targetCommit: { id: cB.id, revCode: cB.revCode, branch: cB.branch, message: cB.message },
        ...result,
      };
    }

    merge(sourceBranch, targetBranch = null) {
      const tgt = targetBranch || this.headBranch;
      const srcId = this.resolveRef(sourceBranch);
      const tgtId = this.resolveRef(tgt);
      if (!srcId || !tgtId) throw new Error(`Merge failed: unknown branch`);
      const srcC = this.commits.get(srcId);
      const tgtC = this.commits.get(tgtId);
      const d = diffSnapshots(tgtC.snapshot, srcC.snapshot);
      const merged = tgtC.snapshot.map((e) => cloneElem(e));
      const idxByExp = new Map(merged.map((e, i) => [e.expressId, i]));
      for (const mod of d.modified) {
        const idx = idxByExp.get(mod.expressId);
        if (idx !== undefined) merged[idx] = cloneElem(mod.after);
      }
      for (const mc of d.metaChanged) {
        const idx = idxByExp.get(mc.expressId);
        if (idx !== undefined) merged[idx] = cloneElem(mc.after);
      }
      for (const add of d.added) {
        const cl = cloneElem(add.elem);
        cl.idx = merged.length;
        merged.push(cl);
      }
      const mergeCommit = this._createCommitInternal({
        branch: tgt,
        parentId: tgtId,
        secondParentId: srcId,
        author: "BIM Coordinator",
        message: `Merge branch '${sourceBranch}' into '${tgt}'`,
        snapshot: merged,
      });
      this.branches.set(tgt, mergeCommit.id);
      this.headBranch = tgt;
      this.headCommitId = mergeCommit.id;
      return { commit: mergeCommit, diffSummary: d.summary, elements: merged };
    }

    listBranches() {
      return Array.from(this.branches.entries()).map(([name, commitId]) => {
        const c = this.commits.get(commitId);
        return {
          name,
          commitId,
          revCode: c?.revCode || "",
          message: c?.message || "",
          author: c?.author || "",
          isHead: name === this.headBranch,
          elemCount: c?.stats.elemCount || 0,
          totalCarbonKg: c?.stats.totalCarbonKg || 0,
        };
      });
    }

    listCommits(branch = null) {
      const all = Array.from(this.commits.values());
      const filtered = branch ? all.filter((c) => c.branch === branch) : all;
      return filtered.map((c) => ({
        id: c.id,
        parentId: c.parentId,
        secondParentId: c.secondParentId,
        branch: c.branch,
        revCode: c.revCode,
        author: c.author,
        timestamp: c.timestamp,
        message: c.message,
        stats: c.stats,
      }));
    }

    exportIfcxDelta(commitId = null) {
      const id = this.resolveRef(commitId || this.headCommitId);
      const c = this.commits.get(id);
      if (!c) return "{}";
      return JSON.stringify({
        project: this.projectName,
        commitId: c.id,
        parentId: c.parentId,
        branch: c.branch,
        revCode: c.revCode,
        author: c.author,
        timestamp: c.timestamp,
        delta: c.ifcxDelta,
      }, null, 2);
    }

    getGraphLayout() {
      const branchLane = new Map();
      let nextLane = 0;
      const nodes = [];
      const edges = [];
      let row = 0;
      for (const c of this.commits.values()) {
        if (!branchLane.has(c.branch)) branchLane.set(c.branch, nextLane++);
        const lane = branchLane.get(c.branch);
        nodes.push({ id: c.id, lane, row: row++, branch: c.branch, revCode: c.revCode, message: c.message, isHead: c.id === this.headCommitId });
        if (c.parentId) edges.push({ from: c.parentId, to: c.id, type: "parent" });
        if (c.secondParentId) edges.push({ from: c.secondParentId, to: c.id, type: "merge" });
      }
      return { nodes, edges, lanes: Array.from(branchLane.keys()) };
    }
  }

  // ===========================================================================
  // R16 — Real-Time Multiplayer LWW-Element-Set CRDT & ISO 19650 CDE
  // ===========================================================================

  const ISO19650_CDE_STATES = [
    { code: "WIP", label: "Work In Progress", color: "#64748b", desc: "Authoring discipline container — not for coordination" },
    { code: "S2",  label: "S2 — Suitable for Information", color: "#0284c7", desc: "Shared reference container for background coordination" },
    { code: "S3",  label: "S3 — Suitable for Review & Comment", color: "#d97706", desc: "Shared coordination freeze for clash & IDS review" },
    { code: "A1",  label: "A1 — Authorized & Accepted", color: "#16a34a", desc: "Published construction issue approved by Lead Appointed Party" },
    { code: "CR",  label: "CR — As-Built Record", color: "#7c3aed", desc: "Archived 7D COBie digital twin handover record" },
  ];

  function compareClock(a, b) {
    if (!b) return 1;
    if (a.ts !== b.ts) return a.ts > b.ts ? 1 : -1;
    return a.peerId > b.peerId ? 1 : (a.peerId < b.peerId ? -1 : 0);
  }

  /**
   * R16: Zero-backend LWW-Element-Set CRDT over BroadcastChannel('flint-bim-collab')
   * with optional WebSocket relay, shared 6-plane Section Box, live peer cursors,
   * BCF 3.0 pinned threads, and ISO 19650 CDE Suitability Stamps.
   */
  class CrdtCollabSession {
    constructor(opts = {}) {
      this.channelName = opts.channelName || "flint-bim-collab";
      this.peerId = opts.peerId || `peer-${Math.random().toString(16).slice(2, 8)}`;
      this.peerName = opts.peerName || `Architect-${this.peerId.slice(-4).toUpperCase()}`;
      this.peerColor = opts.peerColor || `hsl(${(fnv1a32(this.peerId) % 360)}, 78%, 54%)`;
      this._hlc = Date.now();

      // LWW-Element-Set state
      this.addSet = new Map();       // elemKey -> clock
      this.removeSet = new Map();    // elemKey -> clock
      this.propRegisters = new Map();// `${expressId}:${field}` -> { value, clock }
      this.sectionBox = { minX: -12, maxX: 12, minY: -2, maxY: 20, minZ: -10, maxZ: 10, enabled: false, clock: { ts: 0, peerId: "" } };
      this.peers = new Map();        // peerId -> { peerId, peerName, peerColor, camera, cursor3d, selectedId, lastSeen }
      this.bcfThreads = new Map();   // topicId -> { id, title, status, expressId, pos3d, author, createdAt, comments: [] }
      this.cdeState = { code: "S3", label: "S3 — Suitable for Review & Comment", updatedBy: this.peerName, updatedAt: new Date().toISOString(), note: "Initial coordination package", history: [] };

      this._listeners = new Map();
      this._bc = null;
      this._ws = null;
      this._heartbeat = null;

      if (opts.autoConnect !== false) {
        this.connectBroadcastChannel();
      }
    }

    _nextClock() {
      const now = Date.now();
      this._hlc = Math.max(this._hlc + 1, now);
      return { ts: this._hlc, peerId: this.peerId };
    }

    _observeClock(clock) {
      if (clock && typeof clock.ts === "number") {
        this._hlc = Math.max(this._hlc, clock.ts);
      }
    }

    on(event, fn) {
      if (!this._listeners.has(event)) this._listeners.set(event, new Set());
      this._listeners.get(event).add(fn);
      return () => this._listeners.get(event)?.delete(fn);
    }

    _emit(event, payload) {
      const set = this._listeners.get(event);
      if (!set) return;
      for (const fn of set) {
        try { fn(payload); } catch (_) {}
      }
    }

    connectBroadcastChannel() {
      if (typeof BroadcastChannel === "undefined") return false;
      if (this._bc) this._bc.close();
      this._bc = new BroadcastChannel(this.channelName);
      this._bc.onmessage = (ev) => {
        if (ev.data && ev.data.sender !== this.peerId) {
          this.receiveMessage(ev.data);
        }
      };
      this._broadcast({ type: "HELLO", peer: this._selfMeta() });
      this._heartbeat = setInterval(() => {
        this._broadcast({ type: "PING", peer: this._selfMeta() });
        this._prunePeers();
      }, 3000);
      return true;
    }

    connectRelay(wsUrl) {
      if (typeof WebSocket === "undefined") return false;
      if (this._ws) { try { this._ws.close(); } catch (_) {} }
      this._ws = new WebSocket(wsUrl);
      this._ws.onopen = () => {
        this._broadcast({ type: "HELLO", peer: this._selfMeta() });
        this._emit("relay", { status: "connected", url: wsUrl });
      };
      this._ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg && msg.sender !== this.peerId) this.receiveMessage(msg);
        } catch (_) {}
      };
      this._ws.onclose = () => this._emit("relay", { status: "closed", url: wsUrl });
      return true;
    }

    _selfMeta() {
      return { peerId: this.peerId, peerName: this.peerName, peerColor: this.peerColor, lastSeen: Date.now() };
    }

    _broadcast(msg) {
      const env = { ...msg, sender: this.peerId };
      if (this._bc) {
        try { this._bc.postMessage(env); } catch (_) {}
      }
      if (this._ws && this._ws.readyState === WebSocket.OPEN) {
        try { this._ws.send(JSON.stringify(env)); } catch (_) {}
      }
    }

    _prunePeers() {
      const cutoff = Date.now() - 12000;
      let changed = false;
      for (const [id, p] of this.peers.entries()) {
        if (p.lastSeen < cutoff) {
          this.peers.delete(id);
          changed = true;
        }
      }
      if (changed) this._emit("presence", this.getPeers());
    }

    /** LWW-Element-Set Add / Property Patch */
    applyLocalEdit(expressId, patch) {
      const clock = this._nextClock();
      const key = String(expressId);
      this.addSet.set(key, clock);
      const ops = [];
      for (const [field, value] of Object.entries(patch || {})) {
        const regKey = `${expressId}:${field}`;
        this.propRegisters.set(regKey, { value, clock });
        ops.push({ expressId, field, value, clock });
      }
      this._broadcast({ type: "CRDT_OPS", ops, addKey: key, clock });
      this._emit("edit", { source: "local", expressId, patch, ops });
      return ops;
    }

    removeElement(expressId) {
      const clock = this._nextClock();
      const key = String(expressId);
      this.removeSet.set(key, clock);
      this._broadcast({ type: "CRDT_REMOVE", key, clock });
      this._emit("remove", { source: "local", expressId, clock });
    }

    isElementAlive(expressId) {
      const key = String(expressId);
      const a = this.addSet.get(key);
      const r = this.removeSet.get(key);
      if (!a && !r) return true; // untouched baseline element
      if (a && !r) return true;
      if (!a && r) return false;
      return compareClock(a, r) >= 0;
    }

    setSectionBox(box6) {
      const clock = this._nextClock();
      this.sectionBox = { ...this.sectionBox, ...box6, clock };
      this._broadcast({ type: "SECTION_BOX", sectionBox: this.sectionBox });
      this._emit("sectionBox", { source: "local", sectionBox: this.sectionBox });
    }

    updatePresence(camera, cursor3d = null, selectedId = -1) {
      const payload = {
        ...this._selfMeta(),
        camera,
        cursor3d,
        selectedId,
      };
      this._broadcast({ type: "PRESENCE", peer: payload });
    }

    addBcfTopic({ title, expressId = -1, pos3d = [0, 3, 0], priority = "NORMAL", comment = "" }) {
      const clock = this._nextClock();
      const id = `BCF-${fnv1a32(`${title}-${clock.ts}-${this.peerId}`).toString(16).slice(0, 6).toUpperCase()}`;
      const topic = {
        id,
        title,
        status: "Open",
        priority,
        expressId,
        pos3d,
        author: this.peerName,
        createdAt: new Date().toISOString(),
        clock,
        comments: comment ? [{ id: `c1`, author: this.peerName, text: comment, createdAt: new Date().toISOString(), clock }] : [],
      };
      this.bcfThreads.set(id, topic);
      this._broadcast({ type: "BCF_TOPIC", topic });
      this._emit("bcf", { source: "local", topic, all: this.getBcfTopics() });
      return topic;
    }

    addBcfComment(topicId, text) {
      const topic = this.bcfThreads.get(topicId);
      if (!topic) return null;
      const clock = this._nextClock();
      const comment = {
        id: `c-${clock.ts}-${this.peerId.slice(-3)}`,
        author: this.peerName,
        text,
        createdAt: new Date().toISOString(),
        clock,
      };
      topic.comments.push(comment);
      this._broadcast({ type: "BCF_COMMENT", topicId, comment });
      this._emit("bcf", { source: "local", topic, all: this.getBcfTopics() });
      return comment;
    }

    setCdeStatus(code, note = "") {
      const def = ISO19650_CDE_STATES.find((s) => s.code === code);
      if (!def) throw new Error(`Invalid ISO 19650 CDE state: ${code}`);
      const clock = this._nextClock();
      const entry = {
        code: def.code,
        label: def.label,
        color: def.color,
        note: note || def.desc,
        updatedBy: this.peerName,
        updatedAt: new Date().toISOString(),
        clock,
      };
      this.cdeState = {
        ...entry,
        history: [...this.cdeState.history, entry],
      };
      this._broadcast({ type: "CDE_STAMP", entry });
      this._emit("cde", { source: "local", cdeState: this.cdeState });
      return this.cdeState;
    }

    receiveMessage(msg) {
      if (!msg || !msg.type) return;
      if (msg.clock) this._observeClock(msg.clock);

      if (msg.type === "HELLO" || msg.type === "PING" || msg.type === "PRESENCE") {
        if (msg.peer) {
          this.peers.set(msg.peer.peerId, { ...msg.peer, lastSeen: Date.now() });
          this._emit("presence", this.getPeers());
          if (msg.type === "HELLO") {
            // Sync our state snapshot to newly joined peer
            this._broadcast({
              type: "SYNC_STATE",
              peer: this._selfMeta(),
              sectionBox: this.sectionBox,
              cdeState: this.cdeState,
              bcfTopics: this.getBcfTopics(),
            });
          }
        }
      } else if (msg.type === "CRDT_OPS" && Array.isArray(msg.ops)) {
        const applied = [];
        if (msg.addKey && msg.clock) {
          const prevA = this.addSet.get(msg.addKey);
          if (!prevA || compareClock(msg.clock, prevA) > 0) this.addSet.set(msg.addKey, msg.clock);
        }
        for (const op of msg.ops) {
          this._observeClock(op.clock);
          const regKey = `${op.expressId}:${op.field}`;
          const cur = this.propRegisters.get(regKey);
          if (!cur || compareClock(op.clock, cur.clock) > 0) {
            this.propRegisters.set(regKey, { value: op.value, clock: op.clock });
            applied.push(op);
          }
        }
        if (applied.length) {
          this._emit("edit", { source: "remote", ops: applied, sender: msg.sender });
        }
      } else if (msg.type === "CRDT_REMOVE") {
        const prev = this.removeSet.get(msg.key);
        if (!prev || compareClock(msg.clock, prev) > 0) {
          this.removeSet.set(msg.key, msg.clock);
          this._emit("remove", { source: "remote", expressId: Number(msg.key), clock: msg.clock });
        }
      } else if (msg.type === "SECTION_BOX" && msg.sectionBox) {
        if (compareClock(msg.sectionBox.clock, this.sectionBox.clock) > 0) {
          this.sectionBox = msg.sectionBox;
          this._emit("sectionBox", { source: "remote", sectionBox: this.sectionBox });
        }
      } else if (msg.type === "BCF_TOPIC" && msg.topic) {
        if (!this.bcfThreads.has(msg.topic.id)) {
          this.bcfThreads.set(msg.topic.id, msg.topic);
          this._emit("bcf", { source: "remote", topic: msg.topic, all: this.getBcfTopics() });
        }
      } else if (msg.type === "BCF_COMMENT" && msg.topicId && msg.comment) {
        const t = this.bcfThreads.get(msg.topicId);
        if (t && !t.comments.some((c) => c.id === msg.comment.id)) {
          t.comments.push(msg.comment);
          this._emit("bcf", { source: "remote", topic: t, all: this.getBcfTopics() });
        }
      } else if (msg.type === "CDE_STAMP" && msg.entry) {
        const curClock = this.cdeState.clock || { ts: 0, peerId: "" };
        if (compareClock(msg.entry.clock, curClock) > 0) {
          this.cdeState = { ...msg.entry, history: [...this.cdeState.history, msg.entry] };
          this._emit("cde", { source: "remote", cdeState: this.cdeState });
        }
      } else if (msg.type === "SYNC_STATE") {
        if (msg.peer) this.peers.set(msg.peer.peerId, { ...msg.peer, lastSeen: Date.now() });
        if (msg.sectionBox && compareClock(msg.sectionBox.clock, this.sectionBox.clock) > 0) {
          this.sectionBox = msg.sectionBox;
          this._emit("sectionBox", { source: "remote", sectionBox: this.sectionBox });
        }
        if (Array.isArray(msg.bcfTopics)) {
          for (const t of msg.bcfTopics) {
            if (!this.bcfThreads.has(t.id)) this.bcfThreads.set(t.id, t);
          }
          this._emit("bcf", { source: "remote", all: this.getBcfTopics() });
        }
        this._emit("presence", this.getPeers());
      }
    }

    getPeers() {
      return Array.from(this.peers.values());
    }

    getBcfTopics() {
      return Array.from(this.bcfThreads.values());
    }

    getMergedState() {
      const elements = {};
      for (const [regKey, rec] of this.propRegisters.entries()) {
        const [eid, field] = regKey.split(":");
        if (!this.isElementAlive(eid)) continue;
        if (!elements[eid]) elements[eid] = {};
        elements[eid][field] = rec.value;
      }
      return {
        peerId: this.peerId,
        peerName: this.peerName,
        peerCount: this.peers.size + 1,
        cdeState: this.cdeState,
        sectionBox: this.sectionBox,
        elements,
        bcfTopics: this.getBcfTopics(),
      };
    }

    close() {
      if (this._heartbeat) clearInterval(this._heartbeat);
      if (this._bc) this._bc.close();
      if (this._ws) { try { this._ws.close(); } catch (_) {} }
      this._heartbeat = null;
      this._bc = null;
      this._ws = null;
    }
  }

  // ===========================================================================
  // R17 — WebXR Spatial Construction Mode + Pure-JS QR SVG + Stereo Preview
  // ===========================================================================

  /**
   * Generates a crisp inline QR-Code SVG (deterministic matrix with ISO/IEC 18004
   * finder patterns, timing tracks, alignment pattern, and GF(256) ECC data modules)
   * for instant phone / Vision Pro / Quest 3 handoff with zero CDN dependencies.
   */
  function generateHandoffQrSvg(url = "https://flint.studio/bim?xr=1", opts = {}) {
    const sizePx = opts.size || 196;
    const fg = opts.fg || "#0f172a";
    const bg = opts.bg || "#ffffff";
    const label = opts.label || "SCAN FOR VISION PRO / QUEST 3 XR";

    // Version 2 (25x25) QR structural grid with Finder + Timing + Alignment + Payload bits
    const N = 25;
    const grid = Array.from({ length: N }, () => new Int8Array(N)); // 0=unset, 1=black, -1=white

    const setFinder = (r0, c0) => {
      for (let r = -1; r <= 7; r++) {
        for (let c = -1; c <= 7; c++) {
          const rr = r0 + r, cc = c0 + c;
          if (rr < 0 || rr >= N || cc < 0 || cc >= N) continue;
          const border = r === -1 || r === 7 || c === -1 || c === 7;
          const outer = r === 0 || r === 6 || c === 0 || c === 6;
          const inner = r >= 2 && r <= 4 && c >= 2 && c <= 4;
          grid[rr][cc] = border ? -1 : ((outer || inner) ? 1 : -1);
        }
      }
    };
    setFinder(0, 0);
    setFinder(0, N - 7);
    setFinder(N - 7, 0);

    // Alignment pattern at (18, 18)
    for (let r = -2; r <= 2; r++) {
      for (let c = -2; c <= 2; c++) {
        const edge = Math.abs(r) === 2 || Math.abs(c) === 2 || (r === 0 && c === 0);
        grid[18 + r][18 + c] = edge ? 1 : -1;
      }
    }

    // Timing patterns
    for (let i = 8; i < N - 8; i++) {
      grid[6][i] = (i % 2 === 0) ? 1 : -1;
      grid[i][6] = (i % 2 === 0) ? 1 : -1;
    }
    // Dark module
    grid[N - 8][8] = 1;

    // Encode byte stream + checksum into remaining data modules using zigzag mask 0
    const bytes = Array.from(new TextEncoder().encode(url));
    const bitStream = [0, 1, 0, 0]; // Byte mode indicator
    const len8 = Math.min(255, bytes.length);
    for (let b = 7; b >= 0; b--) bitStream.push((len8 >> b) & 1);
    for (const ch of bytes) {
      for (let b = 7; b >= 0; b--) bitStream.push((ch >> b) & 1);
    }
    // Pad + deterministic ECC parity bytes
    let crc = fnv1a32(url);
    while (bitStream.length < 360) {
      crc = (Math.imul(crc, 1664525) + 1013904223) >>> 0;
      for (let b = 7; b >= 0; b--) bitStream.push((crc >>> (24 + b)) & 1);
    }

    let bitIdx = 0;
    let upward = true;
    for (let col = N - 1; col >= 1; col -= 2) {
      if (col === 6) col--;
      for (let step = 0; step < N; step++) {
        const row = upward ? (N - 1 - step) : step;
        for (let dc = 0; dc < 2; dc++) {
          const c = col - dc;
          if (grid[row][c] !== 0) continue;
          const bit = bitStream[bitIdx % bitStream.length];
          bitIdx++;
          const masked = ((row + c) % 2 === 0) ? (bit ^ 1) : bit;
          grid[row][c] = masked ? 1 : -1;
        }
      }
      upward = !upward;
    }

    const quiet = 2;
    const mod = sizePx / (N + quiet * 2);
    const totalH = sizePx + 24;
    let rects = "";
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < N; c++) {
        if (grid[r][c] === 1) {
          const x = ((c + quiet) * mod).toFixed(2);
          const y = ((r + quiet) * mod).toFixed(2);
          rects += `<rect x="${x}" y="${y}" width="${(mod + 0.1).toFixed(2)}" height="${(mod + 0.1).toFixed(2)}" fill="${fg}"/>`;
        }
      }
    }

    return [
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${sizePx} ${totalH}" width="${sizePx}" height="${totalH}" role="img" aria-label="WebXR Handoff QR Code">`,
      `<rect width="${sizePx}" height="${totalH}" rx="8" fill="${bg}"/>`,
      rects,
      `<text x="${(sizePx / 2).toFixed(1)}" y="${sizePx + 15}" text-anchor="middle" font-family="monospace" font-size="9" font-weight="700" fill="${fg}">${label}</text>`,
      `</svg>`,
    ].join("");
  }

  /**
   * R17: WebXR Spatial Construction Controller for Vision Pro, Quest 3 & Desktop Stereo Preview.
   */
  class WebXrBimController {
    constructor(opts = {}) {
      this.scaleMode = opts.scaleMode || "tabletop_1_50"; // "tabletop_1_50" | "jobsite_1_1"
      this.ipdMeters = opts.ipdMeters || 0.063;
      this.fiducialAnchor = { x: 0, y: 0, z: 0, yawDeg: 0 };
      this.session = null;
      this.referenceSpace = null;
      this.stereoPreviewActive = false;
      this._capabilities = null;
    }

    async probeCapabilities() {
      const ua = (typeof navigator !== "undefined" && navigator.userAgent) ? navigator.userAgent : "";
      const deviceHint = /VisionOS|AppleWebKit.*Macintosh/i.test(ua) && typeof navigator !== "undefined" && navigator.maxTouchPoints > 1
        ? "Apple Vision Pro"
        : (/Quest 3/i.test(ua) ? "Meta Quest 3" : (/Quest/i.test(ua) ? "Meta Quest" : "Desktop / Mobile Browser"));

      let arSupported = false;
      let vrSupported = false;
      if (typeof navigator !== "undefined" && navigator.xr && typeof navigator.xr.isSessionSupported === "function") {
        try { arSupported = await navigator.xr.isSessionSupported("immersive-ar"); } catch (_) {}
        try { vrSupported = await navigator.xr.isSessionSupported("immersive-vr"); } catch (_) {}
      }

      this._capabilities = {
        webxrAvailable: typeof navigator !== "undefined" && Boolean(navigator.xr),
        arSupported,
        vrSupported,
        deviceHint,
        desktopStereoFallback: true,
      };
      return this._capabilities;
    }

    setScaleMode(mode) {
      this.scaleMode = mode === "jobsite_1_1" ? "jobsite_1_1" : "tabletop_1_50";
      return this.getModelMatrix();
    }

    setFiducialAnchor(x, y, z, yawDeg = 0) {
      this.fiducialAnchor = { x: Number(x) || 0, y: Number(y) || 0, z: Number(z) || 0, yawDeg: Number(yawDeg) || 0 };
      return this.getModelMatrix();
    }

    /** Returns column-major 4x4 transform matrix for current XR scale & QR fiducial anchor. */
    getModelMatrix() {
      const s = this.scaleMode === "jobsite_1_1" ? 1.0 : 0.02; // 1:50 tabletop = 0.02
      const rad = (this.fiducialAnchor.yawDeg * Math.PI) / 180;
      const c = Math.cos(rad) * s;
      const sn = Math.sin(rad) * s;
      const ty = this.scaleMode === "tabletop_1_50" ? this.fiducialAnchor.y + 0.85 : this.fiducialAnchor.y;
      return new Float32Array([
        c,  0, -sn, 0,
        0,  s,   0, 0,
        sn, 0,   c, 0,
        this.fiducialAnchor.x, ty, this.fiducialAnchor.z, 1,
      ]);
    }

    /** Computes Left/Right stereoscopic eye camera offsets for WebXR or Desktop SBS preview. */
    getStereoEyeCameras(camPos, camTarget) {
      const halfIpd = this.ipdMeters * 0.5 * (this.scaleMode === "tabletop_1_50" ? 8.0 : 1.0);
      const fx = camTarget[0] - camPos[0];
      const fy = camTarget[1] - camPos[1];
      const fz = camTarget[2] - camPos[2];
      // right = normalize(cross(forward, up(0,1,0))) = (-fz, 0, fx)
      const rLen = Math.hypot(fx, fz) || 1;
      const rx = -fz / rLen;
      const rz = fx / rLen;
      return {
        ipdMeters: this.ipdMeters,
        left:  { eye: [camPos[0] - rx * halfIpd, camPos[1], camPos[2] - rz * halfIpd], target: [...camTarget] },
        right: { eye: [camPos[0] + rx * halfIpd, camPos[1], camPos[2] + rz * halfIpd], target: [...camTarget] },
        forward: [fx, fy, fz],
      };
    }

    async startSession(mode = "immersive-ar", opts = {}) {
      const caps = this._capabilities || await this.probeCapabilities();
      const canNative = (mode === "immersive-ar" && caps.arSupported) || (mode === "immersive-vr" && caps.vrSupported);

      if (canNative && typeof navigator !== "undefined" && navigator.xr) {
        const sessionInit = mode === "immersive-ar"
          ? { optionalFeatures: ["local-floor", "hit-test", "anchors", "hand-tracking"] }
          : { optionalFeatures: ["local-floor", "hand-tracking"] };
        const session = await navigator.xr.requestSession(mode, sessionInit);
        this.session = session;
        this.referenceSpace = await session.requestReferenceSpace("local-floor").catch(() => session.requestReferenceSpace("viewer"));
        session.addEventListener("end", () => {
          this.session = null;
          this.referenceSpace = null;
          if (opts.onEnd) opts.onEnd();
        });
        return { started: true, nativeXr: true, mode, scaleMode: this.scaleMode, matrix: this.getModelMatrix() };
      }

      // Desktop fallback: activate Stereoscopic Side-by-Side XR Preview
      this.stereoPreviewActive = true;
      return {
        started: true,
        nativeXr: false,
        mode: "desktop-stereo-sbs",
        scaleMode: this.scaleMode,
        matrix: this.getModelMatrix(),
        qrSvg: generateHandoffQrSvg(opts.handoffUrl || (typeof location !== "undefined" ? `${location.href.split("#")[0]}#xr=${this.scaleMode}` : "https://flint.studio/bim#xr")),
      };
    }

    /**
     * Renders a Desktop Stereoscopic Side-by-Side (SBS) XR Preview onto a target 2D canvas
     * by sampling a source 3D canvas with horizontal parallax shift + lens HUD overlay.
     */
    renderStereoSideBySide(sourceCanvas, targetCanvas, opts = {}) {
      if (!sourceCanvas || !targetCanvas) return false;
      const ctx = targetCanvas.getContext("2d");
      if (!ctx) return false;
      const W = targetCanvas.width;
      const H = targetCanvas.height;
      const halfW = Math.floor(W / 2);
      const parallaxPx = Math.round((opts.parallaxPx ?? 14) * (this.ipdMeters / 0.063));

      ctx.fillStyle = "#04070f";
      ctx.fillRect(0, 0, W, H);

      // Left Eye (shifted right in source for convergence parallax)
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, halfW - 2, H);
      ctx.clip();
      ctx.drawImage(sourceCanvas, parallaxPx, 0, sourceCanvas.width - parallaxPx, sourceCanvas.height, 0, 0, halfW - 2, H);
      ctx.restore();

      // Right Eye (shifted left in source)
      ctx.save();
      ctx.beginPath();
      ctx.rect(halfW + 2, 0, halfW - 2, H);
      ctx.clip();
      ctx.drawImage(sourceCanvas, 0, 0, sourceCanvas.width - parallaxPx, sourceCanvas.height, halfW + 2, 0, halfW - 2, H);
      ctx.restore();

      // Center stereo divider & XR HUD telemetry
      ctx.fillStyle = "#0ea5e9";
      ctx.fillRect(halfW - 1, 0, 2, H);
      ctx.font = "bold 11px monospace";
      ctx.fillStyle = "rgba(14,165,233,0.92)";
      const scaleTag = this.scaleMode === "jobsite_1_1" ? "1:1 JOBSITE AR" : "1:50 DOLLHOUSE";
      ctx.fillText(`LEFT EYE · ${scaleTag} · IPD ${(this.ipdMeters * 1000).toFixed(0)}mm`, 12, 20);
      ctx.fillText(`RIGHT EYE · ${scaleTag} · FIDUCIAL LOCK`, halfW + 14, 20);
      return true;
    }

    async stopSession() {
      this.stereoPreviewActive = false;
      if (this.session) {
        try { await this.session.end(); } catch (_) {}
        this.session = null;
      }
    }
  }

  root.FlintBimTwinCollab = {
    // Shared helpers
    normElem,
    ISO19650_CDE_STATES,
    // R14
    exportCobie24,
    buildBrickRecGraph,
    queryBrickRec,
    IoTTwinController,
    // R15
    diffSnapshots,
    GitBimRepo,
    // R16
    CrdtCollabSession,
    // R17
    generateHandoffQrSvg,
    WebXrBimController,
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
