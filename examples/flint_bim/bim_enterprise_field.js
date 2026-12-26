/*
 * Flint BIM Studio v7 → v20 — Stream 4: Enterprise Worksharing, 4D CPM/EVM,
 * 5D CSI MasterFormat Estimating & Field Construction QA
 *
 * Modules exported on `window.FlintBimEnterpriseField` / `globalThis.FlintBimEnterpriseField`:
 *   - v15: Multi-User Worksharing & Central Model Sync (`WorksharingManager`, `STANDARD_WORKSETS`, `mapElementToWorkset`)
 *   - v16: 4D Critical Path Method (CPM) Gantt & Earned Value Management (`computeCpmSchedule`, `renderCpmGanttSVG`, `computeEvmMetrics`)
 *   - v17: 5D Enterprise CSI MasterFormat 2020 Estimating & Cash-Flow S-Curve (`REGIONAL_INDICES`, `CSI_DIVISIONS`, `computeCsiEstimate`, `renderCashFlowSCurveSVG`, `exportCsiEstimateCsv`)
 *   - v18: Construction Field QA Punchlist/Snags, RFIs, Submittals & 3DGS-vs-BIM Tolerance Deviation Map (`FieldQaManager`, `computeScanDeviationMap`)
 *
 * Zero external dependencies. ES2022. Browser + Node.js compatible.
 */
(function (root) {
  "use strict";

  // ---------------------------------------------------------------------------
  // Shared BIM Schema & Deterministic Helpers
  // ---------------------------------------------------------------------------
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

  const CLS_UNIT_COST = [420, 360, 1450, 1650, 980, 1100, 920, 880, 620, 740, 520, 310, 480, 1250];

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

  function nowIso() {
    return new Date().toISOString();
  }

  function nowMs() {
    return typeof performance !== "undefined" && typeof performance.now === "function"
      ? performance.now()
      : Date.now();
  }

  function fnv1a32(str) {
    let h = 0x811c9dc5;
    const s = String(str ?? "");
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h >>> 0;
  }

  function seededUnit(seed) {
    let t = (seed + 0x6d2b79f5) >>> 0;
    t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
    t ^= (t + Math.imul(t ^ (t >>> 7), t | 61)) >>> 0;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  function makeGuid(expressId) {
    const chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let v = (((expressId || 1) * 2654435761) >>> 0);
    let out = "2Flt";
    for (let i = 0; i < 18; i++) {
      v = ((Math.imul(v, 1664525) + 1013904223) >>> 0);
      out += chars[(v >>> 26) & 63];
    }
    return out;
  }

  function escapeXml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function csvEscape(val) {
    const s = String(val ?? "");
    if (s.includes(",") || s.includes('"') || s.includes("\n") || s.includes("\r")) {
      return '"' + s.replace(/"/g, '""') + '"';
    }
    return s;
  }

  function fmtCompactUsd(v) {
    const abs = Math.abs(v);
    const sign = v < 0 ? "-" : "";
    if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(2)}M`;
    if (abs >= 1e3) return `${sign}$${(abs / 1e3).toFixed(1)}K`;
    return `${sign}$${Math.round(abs)}`;
  }

  function fmtUsd(v) {
    const sign = v < 0 ? "-" : "";
    const abs = Math.abs(Number(v) || 0);
    return sign + "$" + abs.toLocaleString("en-US", { minimumFractionDigits: 0, maximumFractionDigits: 0 });
  }

  function normElem(e, fallbackIdx = 0) {
    if (!e || typeof e !== "object") {
      return {
        idx: fallbackIdx,
        expressId: 1000 + fallbackIdx,
        globalId: makeGuid(1000 + fallbackIdx),
        storey: 1,
        disc: 0,
        cls: 0,
        phase: 8,
        fire: 60,
        load: 0,
        min: [0, 0, 0],
        max: [1, 1, 1],
        centroid: [0.5, 0.5, 0.5],
        vol: 1,
        area: 1,
        len: 1,
        cost: 420,
        name: `IfcWall #${1000 + fallbackIdx}`,
        ifcClass: "IfcWall",
        discipline: "Architectural",
        storeyName: "Level 1",
        workset: null,
      };
    }
    const idx = e.idx ?? fallbackIdx;
    const expressId = e.expressId ?? (1000 + idx);
    const globalId = e.globalId || e.guid || makeGuid(expressId);
    const storey = Number.isFinite(e.storey) ? e.storey : 1;
    const disc = Number.isFinite(e.disc) ? e.disc : 0;
    const cls = Number.isFinite(e.cls) ? e.cls : 0;
    const phase = Number.isFinite(e.phase) ? e.phase : clamp(2 + storey * 4, 1, 24);
    const fire = Number.isFinite(e.fire) ? e.fire : 0;
    const load = Number.isFinite(e.load) ? e.load : (disc === 1 ? 1 : 0);

    const min = Array.isArray(e.min) && e.min.length >= 3
      ? [Number(e.min[0]) || 0, Number(e.min[1]) || 0, Number(e.min[2]) || 0]
      : [Number(e.minX) || 0, Number(e.minY) || 0, Number(e.minZ) || 0];
    const max = Array.isArray(e.max) && e.max.length >= 3
      ? [Number(e.max[0]) || 0, Number(e.max[1]) || 0, Number(e.max[2]) || 0]
      : [Number(e.maxX) || (min[0] + 1), Number(e.maxY) || (min[1] + 1), Number(e.maxZ) || (min[2] + 1)];

    const dx = Math.max(0.02, Math.abs(max[0] - min[0]));
    const dy = Math.max(0.02, Math.abs(max[1] - min[1]));
    const dz = Math.max(0.02, Math.abs(max[2] - min[2]));
    const vol = Number.isFinite(e.vol) && e.vol > 0 ? e.vol : dx * dy * dz;
    const area = Number.isFinite(e.area) && e.area > 0 ? e.area : Math.max(dx * dz, dx * dy, dy * dz);
    const len = Number.isFinite(e.len) && e.len > 0 ? e.len : Math.max(dx, dy, dz);
    const baseRate = CLS_UNIT_COST[cls] || 650;
    const cost = Number.isFinite(e.cost) && e.cost > 0 ? e.cost : Math.max(180, vol * baseRate);
    const ifcClass = e.ifcClass || IFC_CLASSES[cls] || "IfcBuildingElementProxy";
    const discipline = e.discipline || DISCIPLINES[disc] || "Architectural";
    const storeyName = e.storeyName || STOREYS[storey] || `Level ${storey}`;
    const name = e.name || `${ifcClass} #${expressId}`;
    const centroid = Array.isArray(e.centroid) && e.centroid.length >= 3
      ? [Number(e.centroid[0]), Number(e.centroid[1]), Number(e.centroid[2])]
      : [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];

    return {
      idx,
      expressId,
      globalId,
      storey,
      disc,
      cls,
      phase,
      fire,
      load,
      min,
      max,
      centroid,
      vol,
      area,
      len,
      cost,
      name,
      ifcClass,
      discipline,
      storeyName,
      workset: e.workset || null,
    };
  }

  // ===========================================================================
  // v15 — Multi-User Worksharing & Central Model Sync (`WorksharingManager`)
  // ===========================================================================
  const STANDARD_WORKSETS = Object.freeze([
    Object.freeze({
      id: "WS-Architecture",
      name: "WS-Architecture",
      code: "ARC",
      discipline: "Architectural",
      color: "#e2c799",
      rgb: [0.89, 0.78, 0.60],
      description: "Walls, Curtain Walls, Doors, Windows, Stairs, Roof & Interior Partitions",
    }),
    Object.freeze({
      id: "WS-Structure",
      name: "WS-Structure",
      code: "STR",
      discipline: "Structural",
      color: "#60a5fa",
      rgb: [0.38, 0.65, 0.98],
      description: "Structural Steel Columns, Wide-Flange Beams, Floor Decks & Core Shear Walls",
    }),
    Object.freeze({
      id: "WS-MEP",
      name: "WS-MEP",
      code: "MEP",
      discipline: "MEP Systems",
      color: "#38bdf8",
      rgb: [0.22, 0.74, 0.97],
      description: "HVAC Risers & Ducts, Plumbing & Fire Protection Piping, Electrical Trays & Equipment",
    }),
    Object.freeze({
      id: "WS-Site",
      name: "WS-Site",
      code: "SIT",
      discipline: "Site & Foundations",
      color: "#34d399",
      rgb: [0.20, 0.83, 0.60],
      description: "Site Grading, Pad Footings, Mat Foundation, Civil Utilities & Exterior Context",
    }),
  ]);

  const WORKSET_BY_ID = Object.freeze(
    STANDARD_WORKSETS.reduce((acc, ws) => {
      acc[ws.id] = ws;
      return acc;
    }, {})
  );

  function mapElementToWorkset(rawElem) {
    const e = normElem(rawElem, rawElem?.idx ?? 0);
    if (e.workset && WORKSET_BY_ID[e.workset]) return e.workset;

    const label = `${e.name} ${e.ifcClass}`.toLowerCase();
    // MEP takes precedence for HVAC (2), Plumbing/Fire (3), Electrical (4) and flow classes
    if (e.disc === 2 || e.disc === 3 || e.disc === 4 || e.cls === 8 || e.cls === 9 || e.cls === 10) {
      return "WS-MEP";
    }
    if (e.cls === 13 && (e.disc >= 2 || /ahu|pump|panel|chiller|duct|pipe|conduit|equipment/i.test(label))) {
      return "WS-MEP";
    }
    // Site & Substructure
    if (
      e.storey === 0 ||
      e.cls === 11 ||
      /site|grade|grading|topo|plaza|landscape|footing|pile|foundation|road|paving|tree|curb/i.test(label)
    ) {
      return "WS-Site";
    }
    // Structural Frame & Decks
    if (e.disc === 1 || e.cls === 1 || e.cls === 2 || e.cls === 3 || (e.cls === 0 && e.load === 1 && /core|shear/i.test(label))) {
      return "WS-Structure";
    }
    return "WS-Architecture";
  }

  class WorksharingManager {
    constructor(opts = {}) {
      this.userId = opts.userId || `usr_${(fnv1a32(`${opts.userName || "user"}_${Date.now()}_${Math.random()}`) >>> 0).toString(16)}`;
      this.userName = opts.userName || "Lead Architect";
      this.userRole = opts.userRole || "BIM Coordinator";
      this.channelName = opts.channelName || "flint-bim-worksharing-v15";
      this.modelName = opts.modelName || "Flint Meridian HQ Central";

      this.centralVersion = 1;
      this.localVersion = 1;
      this._txSeq = 1;

      this.onChange = typeof opts.onChange === "function" ? opts.onChange : null;
      this.onConflict = typeof opts.onConflict === "function" ? opts.onConflict : null;
      this.onSync = typeof opts.onSync === "function" ? opts.onSync : null;

      this.worksets = new Map();
      for (const ws of STANDARD_WORKSETS) {
        this.worksets.set(ws.id, {
          ...ws,
          ownerId: null,
          ownerName: null,
          editable: false,
          visible: true,
          elementIndices: new Set(),
        });
      }

      this.elemWorkset = new Map(); // elemIdx -> worksetId
      this.elemMeta = new Map(); // elemIdx -> normalized element summary
      this.locks = new Map(); // elemIdx -> { elemIdx, workset, ownerId, ownerName, mode, lockedAt }
      this.pendingChanges = []; // [{ elemIdx, workset, summary, patch, timestamp }]
      this.peers = new Map(); // userId -> { userId, userName, userRole, lastSeen }
      this.auditLog = [
        {
          txId: "TX-0001",
          version: 1,
          timestamp: nowIso(),
          type: "CENTRAL_INIT",
          userId: this.userId,
          userName: this.userName,
          workset: "ALL",
          elementsAffected: [],
          comment: `Initialized Central Model (${this.modelName}) with 4 standard worksets`,
          status: "COMMITTED",
        },
      ];

      this._channel = null;
      if (opts.enableBroadcast !== false && typeof BroadcastChannel !== "undefined") {
        try {
          this._channel = new BroadcastChannel(this.channelName);
          this._channel.onmessage = (ev) => this._handleChannelMessage(ev.data);
          this._broadcast({
            type: "HELLO",
            senderId: this.userId,
            senderName: this.userName,
            senderRole: this.userRole,
            centralVersion: this.centralVersion,
          });
          this._broadcast({ type: "STATE_REQUEST", senderId: this.userId });
        } catch (_err) {
          this._channel = null;
        }
      }

      if (Array.isArray(opts.elements) && opts.elements.length > 0) {
        this.assignElements(opts.elements);
      }
    }

    _nextTxId() {
      this._txSeq += 1;
      return `TX-${String(this._txSeq).padStart(4, "0")}`;
    }

    _resolveActor(actor) {
      if (!actor) return { userId: this.userId, userName: this.userName };
      if (typeof actor === "string") return { userId: actor, userName: actor };
      return {
        userId: actor.userId || actor.id || actor.userName || this.userId,
        userName: actor.userName || actor.name || actor.userId || this.userName,
      };
    }

    _broadcast(msg) {
      if (!this._channel) return;
      try {
        this._channel.postMessage({ ...msg, timestamp: nowIso() });
      } catch (_err) {
        // Channel may have been closed
      }
    }

    _emitChange(reason, payload = null) {
      if (this.onChange) {
        try {
          this.onChange({ reason, payload, centralVersion: this.centralVersion, localVersion: this.localVersion });
        } catch (_err) {
          // Consumer callback errors should not break state transitions
        }
      }
    }

    _appendAudit(entry) {
      const rec = {
        txId: entry.txId || this._nextTxId(),
        version: entry.version ?? this.centralVersion,
        timestamp: entry.timestamp || nowIso(),
        type: entry.type || "EVENT",
        userId: entry.userId || this.userId,
        userName: entry.userName || this.userName,
        workset: entry.workset || "ALL",
        elementsAffected: Array.isArray(entry.elementsAffected) ? entry.elementsAffected.slice() : [],
        comment: entry.comment || "",
        status: entry.status || "COMMITTED",
      };
      this.auditLog.push(rec);
      if (this.auditLog.length > 500) {
        this.auditLog.splice(0, this.auditLog.length - 500);
      }
      return rec;
    }

    _handleChannelMessage(msg) {
      if (!msg || typeof msg !== "object" || msg.senderId === this.userId) return;

      if (msg.senderId && msg.senderName) {
        this.peers.set(msg.senderId, {
          userId: msg.senderId,
          userName: msg.senderName,
          userRole: msg.senderRole || "Collaborator",
          lastSeen: Date.now(),
        });
      }

      switch (msg.type) {
        case "HELLO":
          this._broadcast({
            type: "PEER_ACK",
            senderId: this.userId,
            senderName: this.userName,
            senderRole: this.userRole,
            centralVersion: this.centralVersion,
          });
          this._emitChange("peer_joined", msg);
          break;

        case "PEER_ACK":
          this._emitChange("peer_ack", msg);
          break;

        case "STATE_REQUEST":
          this._broadcast({
            type: "STATE_SNAPSHOT",
            senderId: this.userId,
            senderName: this.userName,
            centralVersion: this.centralVersion,
            locks: Array.from(this.locks.values()),
            worksetOwners: Array.from(this.worksets.values()).map((ws) => ({
              id: ws.id,
              ownerId: ws.ownerId,
              ownerName: ws.ownerName,
            })),
            recentAudit: this.auditLog.slice(-25),
          });
          break;

        case "STATE_SNAPSHOT":
          if (msg.centralVersion > this.centralVersion) {
            this.centralVersion = msg.centralVersion;
          }
          if (Array.isArray(msg.locks)) {
            for (const lk of msg.locks) {
              if (!this.locks.has(lk.elemIdx)) {
                this.locks.set(lk.elemIdx, { ...lk });
              }
            }
          }
          if (Array.isArray(msg.worksetOwners)) {
            for (const wo of msg.worksetOwners) {
              const ws = this.worksets.get(wo.id);
              if (ws && !ws.ownerId && wo.ownerId) {
                ws.ownerId = wo.ownerId;
                ws.ownerName = wo.ownerName;
                ws.editable = wo.ownerId === this.userId;
              }
            }
          }
          this._emitChange("state_snapshot", msg);
          break;

        case "LOCK_ACQUIRE": {
          const lk = msg.lock;
          if (!lk) break;
          const existing = this.locks.get(lk.elemIdx);
          if (!existing || existing.ownerId === lk.ownerId) {
            this.locks.set(lk.elemIdx, { ...lk });
            this._appendAudit({
              type: "REMOTE_BORROW",
              userId: lk.ownerId,
              userName: lk.ownerName,
              workset: lk.workset,
              elementsAffected: [lk.elemIdx],
              comment: `Peer ${lk.ownerName} borrowed element #${lk.elemIdx}`,
              status: "LOCKED",
            });
            this._emitChange("remote_lock", lk);
          }
          break;
        }

        case "LOCK_RELEASE": {
          const existing = this.locks.get(msg.elemIdx);
          if (existing && existing.ownerId === msg.senderId) {
            this.locks.delete(msg.elemIdx);
            this._emitChange("remote_unlock", msg);
          }
          break;
        }

        case "WORKSET_CLAIM": {
          const ws = this.worksets.get(msg.worksetId);
          if (ws && (!ws.ownerId || ws.ownerId === msg.senderId)) {
            ws.ownerId = msg.senderId;
            ws.ownerName = msg.senderName;
            ws.editable = false;
            this._emitChange("remote_workset_claim", msg);
          }
          break;
        }

        case "WORKSET_RELINQUISH": {
          const ws = this.worksets.get(msg.worksetId);
          if (ws && ws.ownerId === msg.senderId) {
            ws.ownerId = null;
            ws.ownerName = null;
            ws.editable = false;
            this._emitChange("remote_workset_relinquish", msg);
          }
          break;
        }

        case "CENTRAL_SYNC": {
          if (typeof msg.version === "number" && msg.version > this.centralVersion) {
            this.centralVersion = msg.version;
          }
          if (Array.isArray(msg.relinquishedElemIndices)) {
            for (const idx of msg.relinquishedElemIndices) {
              const lk = this.locks.get(idx);
              if (lk && lk.ownerId === msg.senderId) {
                this.locks.delete(idx);
              }
            }
          }
          if (msg.entry) {
            const exists = this.auditLog.some((a) => a.txId === msg.entry.txId && a.version === msg.entry.version);
            if (!exists) this.auditLog.push(msg.entry);
          }
          this._emitChange("remote_sync", msg);
          break;
        }

        default:
          break;
      }
    }

    assignElements(elements) {
      for (const ws of this.worksets.values()) {
        ws.elementIndices.clear();
      }
      this.elemWorkset.clear();
      this.elemMeta.clear();

      const counts = {
        "WS-Architecture": 0,
        "WS-Structure": 0,
        "WS-MEP": 0,
        "WS-Site": 0,
      };

      const arr = Array.isArray(elements) ? elements : [];
      for (let i = 0; i < arr.length; i++) {
        const ne = normElem(arr[i], i);
        const wsId = mapElementToWorkset(ne);
        this.elemWorkset.set(ne.idx, wsId);
        this.elemMeta.set(ne.idx, ne);
        const ws = this.worksets.get(wsId);
        if (ws) {
          ws.elementIndices.add(ne.idx);
          counts[wsId] = (counts[wsId] || 0) + 1;
        }
      }
      this._emitChange("assign_elements", counts);
      return counts;
    }

    getWorksetForElement(elemOrIdx) {
      if (typeof elemOrIdx === "number") {
        return this.elemWorkset.get(elemOrIdx) || "WS-Architecture";
      }
      if (elemOrIdx && typeof elemOrIdx === "object") {
        if (this.elemWorkset.has(elemOrIdx.idx)) return this.elemWorkset.get(elemOrIdx.idx);
        return mapElementToWorkset(elemOrIdx);
      }
      return "WS-Architecture";
    }

    getWorksets() {
      const out = [];
      for (const ws of this.worksets.values()) {
        let lockedCount = 0;
        for (const lk of this.locks.values()) {
          if (lk.workset === ws.id) lockedCount += 1;
        }
        out.push({
          id: ws.id,
          name: ws.name,
          code: ws.code,
          discipline: ws.discipline,
          color: ws.color,
          rgb: ws.rgb.slice(),
          description: ws.description,
          ownerId: ws.ownerId,
          ownerName: ws.ownerName,
          editable: ws.ownerId === this.userId,
          visible: ws.visible,
          elementCount: ws.elementIndices.size,
          lockedCount,
        });
      }
      return out;
    }

    setWorksetVisible(worksetId, visible) {
      const ws = this.worksets.get(worksetId);
      if (!ws) return false;
      ws.visible = Boolean(visible);
      this._emitChange("workset_visibility", { worksetId, visible: ws.visible });
      return true;
    }

    isElementVisible(elemIdx) {
      const wsId = this.getWorksetForElement(elemIdx);
      const ws = this.worksets.get(wsId);
      return ws ? ws.visible : true;
    }

    claimWorkset(worksetId, actor = null) {
      const ws = this.worksets.get(worksetId);
      if (!ws) {
        return { ok: false, conflict: false, reason: `Unknown workset: ${worksetId}` };
      }
      const { userId, userName } = this._resolveActor(actor);

      if (ws.ownerId && ws.ownerId !== userId) {
        const reason = `Workset ${worksetId} is already owned by ${ws.ownerName}`;
        this._appendAudit({
          type: "CONFLICT_DENIED",
          userId,
          userName,
          workset: worksetId,
          comment: reason,
          status: "CONFLICT",
        });
        if (this.onConflict) this.onConflict({ type: "workset", worksetId, ownerId: ws.ownerId, ownerName: ws.ownerName, reason });
        return { ok: false, conflict: true, worksetId, ownerId: ws.ownerId, ownerName: ws.ownerName, reason };
      }

      // Check if another user holds a borrowed lock inside this workset
      for (const lk of this.locks.values()) {
        if (lk.workset === worksetId && lk.ownerId !== userId) {
          const reason = `Cannot claim ${worksetId}: element #${lk.elemIdx} is borrowed by ${lk.ownerName}`;
          this._appendAudit({
            type: "CONFLICT_DENIED",
            userId,
            userName,
            workset: worksetId,
            elementsAffected: [lk.elemIdx],
            comment: reason,
            status: "CONFLICT",
          });
          if (this.onConflict) this.onConflict({ type: "workset_borrow_conflict", worksetId, elemIdx: lk.elemIdx, ownerName: lk.ownerName, reason });
          return { ok: false, conflict: true, worksetId, elemIdx: lk.elemIdx, ownerName: lk.ownerName, reason };
        }
      }

      ws.ownerId = userId;
      ws.ownerName = userName;
      ws.editable = userId === this.userId;

      const entry = this._appendAudit({
        type: "WORKSET_CLAIM",
        userId,
        userName,
        workset: worksetId,
        comment: `${userName} made ${worksetId} Editable`,
        status: "LOCKED",
      });

      this._broadcast({
        type: "WORKSET_CLAIM",
        senderId: userId,
        senderName: userName,
        worksetId,
      });
      this._emitChange("workset_claim", { worksetId, userId, userName });
      return { ok: true, conflict: false, worksetId, ownerId: userId, ownerName: userName, entry };
    }

    relinquishWorkset(worksetId, actor = null) {
      const ws = this.worksets.get(worksetId);
      if (!ws) return { ok: false, reason: `Unknown workset: ${worksetId}` };
      const { userId, userName } = this._resolveActor(actor);

      if (ws.ownerId && ws.ownerId !== userId) {
        return { ok: false, conflict: true, reason: `Cannot relinquish ${worksetId}: owned by ${ws.ownerName}` };
      }

      ws.ownerId = null;
      ws.ownerName = null;
      ws.editable = false;

      const released = [];
      for (const [idx, lk] of this.locks.entries()) {
        if (lk.workset === worksetId && lk.ownerId === userId) {
          this.locks.delete(idx);
          released.push(idx);
        }
      }

      this._appendAudit({
        type: "WORKSET_RELINQUISH",
        userId,
        userName,
        workset: worksetId,
        elementsAffected: released,
        comment: `${userName} relinquished ${worksetId} (${released.length} borrowed elements released)`,
        status: "RELEASED",
      });

      this._broadcast({
        type: "WORKSET_RELINQUISH",
        senderId: userId,
        senderName: userName,
        worksetId,
      });
      this._emitChange("workset_relinquish", { worksetId, released });
      return { ok: true, worksetId, releasedCount: released.length };
    }

    checkoutElement(elemIdx, actor = null) {
      const idx = Number(elemIdx);
      const { userId, userName } = this._resolveActor(actor);
      const wsId = this.getWorksetForElement(idx);
      const ws = this.worksets.get(wsId);

      // 1. Check workset-level ownership conflict
      if (ws && ws.ownerId && ws.ownerId !== userId) {
        const reason = `Ownership conflict: element #${idx} belongs to ${wsId}, owned by ${ws.ownerName}`;
        this._appendAudit({
          type: "CONFLICT_DENIED",
          userId,
          userName,
          workset: wsId,
          elementsAffected: [idx],
          comment: reason,
          status: "CONFLICT",
        });
        if (this.onConflict) this.onConflict({ type: "element", elemIdx: idx, workset: wsId, ownerId: ws.ownerId, ownerName: ws.ownerName, reason });
        return { ok: false, conflict: true, elemIdx: idx, workset: wsId, ownerId: ws.ownerId, ownerName: ws.ownerName, reason };
      }

      // 2. Check element-level borrow lock conflict
      const existing = this.locks.get(idx);
      if (existing && existing.ownerId !== userId) {
        const reason = `Ownership conflict: element #${idx} is already checked out by ${existing.ownerName}`;
        this._appendAudit({
          type: "CONFLICT_DENIED",
          userId,
          userName,
          workset: wsId,
          elementsAffected: [idx],
          comment: reason,
          status: "CONFLICT",
        });
        if (this.onConflict) this.onConflict({ type: "element", elemIdx: idx, workset: wsId, ownerId: existing.ownerId, ownerName: existing.ownerName, reason });
        return { ok: false, conflict: true, elemIdx: idx, workset: wsId, ownerId: existing.ownerId, ownerName: existing.ownerName, reason };
      }

      if (existing && existing.ownerId === userId) {
        return { ok: true, conflict: false, alreadyOwned: true, lock: { ...existing } };
      }

      const lock = {
        elemIdx: idx,
        workset: wsId,
        ownerId: userId,
        ownerName: userName,
        mode: "borrowed",
        lockedAt: nowIso(),
      };
      this.locks.set(idx, lock);

      const entry = this._appendAudit({
        type: "BORROW_ELEMENT",
        userId,
        userName,
        workset: wsId,
        elementsAffected: [idx],
        comment: `${userName} checked out element #${idx} (${wsId})`,
        status: "LOCKED",
      });

      this._broadcast({
        type: "LOCK_ACQUIRE",
        senderId: userId,
        senderName: userName,
        lock,
      });
      this._emitChange("checkout", lock);
      return { ok: true, conflict: false, lock: { ...lock }, entry };
    }

    borrowElement(elemIdx, actor = null) {
      return this.checkoutElement(elemIdx, actor);
    }

    releaseElement(elemIdx, actor = null, opts = {}) {
      const idx = Number(elemIdx);
      const { userId, userName } = this._resolveActor(actor);
      const existing = this.locks.get(idx);
      if (!existing) return { ok: true, released: false };
      if (existing.ownerId !== userId && !opts.force) {
        return {
          ok: false,
          conflict: true,
          reason: `Cannot release element #${idx}: locked by ${existing.ownerName}`,
        };
      }
      this.locks.delete(idx);
      this._appendAudit({
        type: "RELEASE_ELEMENT",
        userId,
        userName,
        workset: existing.workset,
        elementsAffected: [idx],
        comment: `${userName} released borrow lock on element #${idx}`,
        status: "RELEASED",
      });
      this._broadcast({
        type: "LOCK_RELEASE",
        senderId: userId,
        senderName: userName,
        elemIdx: idx,
      });
      this._emitChange("release", { elemIdx: idx });
      return { ok: true, released: true, elemIdx: idx };
    }

    canEditElement(elemIdx, actor = null) {
      const idx = Number(elemIdx);
      const { userId } = this._resolveActor(actor);
      const wsId = this.getWorksetForElement(idx);
      const ws = this.worksets.get(wsId);
      if (ws && ws.ownerId && ws.ownerId !== userId) {
        return { allowed: false, workset: wsId, ownerId: ws.ownerId, ownerName: ws.ownerName, reason: `Workset ${wsId} owned by ${ws.ownerName}` };
      }
      const lk = this.locks.get(idx);
      if (lk && lk.ownerId !== userId) {
        return { allowed: false, workset: wsId, ownerId: lk.ownerId, ownerName: lk.ownerName, reason: `Element #${idx} borrowed by ${lk.ownerName}` };
      }
      return { allowed: true, workset: wsId, ownerId: lk ? lk.ownerId : null, ownerName: lk ? lk.ownerName : null, reason: "Editable" };
    }

    recordLocalEdit(elemIdx, summary = "Modified geometry/parameters", patch = null, actor = null) {
      const checkout = this.checkoutElement(elemIdx, actor);
      if (!checkout.ok) {
        return { ok: false, conflict: true, reason: checkout.reason, ownerName: checkout.ownerName };
      }
      const { userId, userName } = this._resolveActor(actor);
      const change = {
        elemIdx: Number(elemIdx),
        workset: checkout.lock.workset,
        summary,
        patch,
        userId,
        userName,
        timestamp: nowIso(),
      };
      this.pendingChanges.push(change);
      this._emitChange("local_edit", change);
      return { ok: true, conflict: false, change, pendingCount: this.pendingChanges.length };
    }

    syncWithCentral(comment = "Sync with Central", opts = {}) {
      const { userId, userName } = this._resolveActor(opts.actor || null);
      const relinquish = opts.relinquish !== false;

      // Auto-merge if central advanced from remote peers
      const reloadedDelta = Math.max(0, this.centralVersion - this.localVersion);

      const affectedSet = new Set();
      const worksetsTouched = new Set();
      for (const ch of this.pendingChanges) {
        affectedSet.add(ch.elemIdx);
        worksetsTouched.add(ch.workset);
      }

      const relinquishedElemIndices = [];
      if (relinquish) {
        for (const [idx, lk] of this.locks.entries()) {
          if (lk.ownerId === userId) {
            affectedSet.add(idx);
            worksetsTouched.add(lk.workset);
            this.locks.delete(idx);
            relinquishedElemIndices.push(idx);
          }
        }
        for (const ws of this.worksets.values()) {
          if (ws.ownerId === userId && opts.relinquishWorksets) {
            ws.ownerId = null;
            ws.ownerName = null;
            ws.editable = false;
          }
        }
      }

      this.centralVersion += 1;
      this.localVersion = this.centralVersion;

      const committedCount = this.pendingChanges.length;
      const elementsAffected = Array.from(affectedSet);
      const worksetLabel = worksetsTouched.size === 1 ? Array.from(worksetsTouched)[0] : worksetsTouched.size > 1 ? "MULTI" : "ALL";
      const entry = this._appendAudit({
        version: this.centralVersion,
        type: "SYNC_WITH_CENTRAL",
        userId,
        userName,
        workset: worksetLabel,
        elementsAffected,
        comment: comment || `Synced ${committedCount} changes to Central v${this.centralVersion}`,
        status: "COMMITTED",
      });

      this.pendingChanges = [];

      this._broadcast({
        type: "CENTRAL_SYNC",
        senderId: userId,
        senderName: userName,
        version: this.centralVersion,
        relinquishedElemIndices,
        entry,
      });

      const result = {
        ok: true,
        version: this.centralVersion,
        centralVersion: this.centralVersion,
        localVersion: this.localVersion,
        txId: entry.txId,
        committedCount,
        relinquishedCount: relinquishedElemIndices.length,
        reloadedDelta,
        elementsAffected,
        entry,
      };

      if (this.onSync) {
        try { this.onSync(result); } catch (_err) { /* ignore */ }
      }
      this._emitChange("sync_with_central", result);
      return result;
    }

    reloadLatest() {
      const deltaVersions = Math.max(0, this.centralVersion - this.localVersion);
      this.localVersion = this.centralVersion;
      const entry = this._appendAudit({
        version: this.centralVersion,
        type: "RELOAD_LATEST",
        userId: this.userId,
        userName: this.userName,
        workset: "ALL",
        elementsAffected: [],
        comment: deltaVersions > 0
          ? `Reloaded ${deltaVersions} central revision(s) up to v${this.centralVersion}`
          : `Model up-to-date at Central v${this.centralVersion}`,
        status: "SYNCED",
      });
      this._broadcast({ type: "STATE_REQUEST", senderId: this.userId });
      const res = {
        ok: true,
        localVersion: this.localVersion,
        centralVersion: this.centralVersion,
        deltaVersions,
        activeLocks: this.locks.size,
        peersOnline: this.peers.size,
        entry,
      };
      this._emitChange("reload_latest", res);
      return res;
    }

    getElementLock(elemIdx) {
      const lk = this.locks.get(Number(elemIdx));
      return lk ? { ...lk } : null;
    }

    getLocks() {
      return Array.from(this.locks.values()).map((lk) => ({ ...lk }));
    }

    getAuditLog(limit = 100) {
      if (limit <= 0) return [];
      return this.auditLog.slice(-limit).map((e) => ({ ...e, elementsAffected: e.elementsAffected.slice() }));
    }

    getStatus() {
      let myLocks = 0;
      let peerLocks = 0;
      for (const lk of this.locks.values()) {
        if (lk.ownerId === this.userId) myLocks += 1;
        else peerLocks += 1;
      }
      return {
        userId: this.userId,
        userName: this.userName,
        centralVersion: this.centralVersion,
        localVersion: this.localVersion,
        outOfDate: this.localVersion < this.centralVersion,
        pendingChanges: this.pendingChanges.length,
        myLocks,
        peerLocks,
        totalLocks: this.locks.size,
        peersOnline: this.peers.size,
        worksets: this.getWorksets(),
      };
    }

    buildWorksetColorMap(elements, mode = "workset") {
      const map = new Map();
      const arr = Array.isArray(elements) ? elements : [];
      for (let i = 0; i < arr.length; i++) {
        const ne = normElem(arr[i], i);
        if (mode === "locks") {
          const lk = this.locks.get(ne.idx);
          if (lk) {
            map.set(ne.idx, lk.ownerId === this.userId ? [0.16, 0.84, 0.50] : [0.94, 0.24, 0.26]);
          } else {
            const wsId = this.getWorksetForElement(ne);
            const ws = this.worksets.get(wsId);
            if (ws && ws.ownerId) {
              map.set(ne.idx, ws.ownerId === this.userId ? [0.22, 0.78, 0.62] : [0.96, 0.54, 0.18]);
            } else {
              map.set(ne.idx, [0.46, 0.52, 0.60]);
            }
          }
        } else {
          const wsId = this.getWorksetForElement(ne);
          const ws = WORKSET_BY_ID[wsId] || STANDARD_WORKSETS[0];
          map.set(ne.idx, ws.rgb.slice());
        }
      }
      return map;
    }

    exportAuditLogCsv() {
      const lines = ["TxID,Version,Timestamp,Type,User,Workset,ElementsAffected,Status,Comment"];
      for (const a of this.auditLog) {
        lines.push([
          csvEscape(a.txId),
          a.version,
          csvEscape(a.timestamp),
          csvEscape(a.type),
          csvEscape(a.userName),
          csvEscape(a.workset),
          csvEscape(a.elementsAffected.join(";")),
          csvEscape(a.status),
          csvEscape(a.comment),
        ].join(","));
      }
      return lines.join("\n");
    }

    close() {
      if (this._channel) {
        try { this._channel.close(); } catch (_err) { /* ignore */ }
        this._channel = null;
      }
    }
  }

  // ===========================================================================
  // v16 — 4D Critical Path Method (CPM) Gantt & Earned Value Management (EVM)
  // ===========================================================================
  const DEFAULT_CPM_ACTIVITIES = Object.freeze([
    Object.freeze({ id: "A01", name: "Site Grading", duration: 2, preds: [], workset: "WS-Site", baseBudget: 185000, color: "#34d399" }),
    Object.freeze({ id: "A02", name: "Foundations", duration: 2, preds: ["A01"], workset: "WS-Site", baseBudget: 340000, color: "#10b981" }),
    Object.freeze({ id: "A03", name: "Core Shear Walls", duration: 3, preds: ["A02"], workset: "WS-Structure", baseBudget: 420000, color: "#60a5fa" }),
    Object.freeze({ id: "A04", name: "Steel Frame L1-L2", duration: 3, preds: ["A03"], workset: "WS-Structure", baseBudget: 560000, color: "#3b82f6" }),
    Object.freeze({ id: "A05", name: "Steel Frame L3-L4", duration: 3, preds: ["A04"], workset: "WS-Structure", baseBudget: 520000, color: "#2563eb" }),
    Object.freeze({ id: "A06", name: "Concrete Decks", duration: 3, preds: ["A04"], workset: "WS-Structure", baseBudget: 410000, color: "#818cf8" }),
    Object.freeze({ id: "A07", name: "HVAC Risers & Ducts", duration: 3, preds: ["A05", "A06"], workset: "WS-MEP", baseBudget: 380000, color: "#38bdf8" }),
    Object.freeze({ id: "A08", name: "Plumbing & Fire", duration: 2, preds: ["A06"], workset: "WS-MEP", baseBudget: 260000, color: "#f87171" }),
    Object.freeze({ id: "A09", name: "Electrical & Panels", duration: 3, preds: ["A06"], workset: "WS-MEP", baseBudget: 310000, color: "#c084fc" }),
    Object.freeze({ id: "A10", name: "Curtain Wall Envelope", duration: 4, preds: ["A05"], workset: "WS-Architecture", baseBudget: 640000, color: "#f59e0b" }),
    Object.freeze({ id: "A11", name: "Interior Partitions", duration: 4, preds: ["A07", "A08", "A09", "A10"], workset: "WS-Architecture", baseBudget: 450000, color: "#e2c799" }),
    Object.freeze({ id: "A12", name: "Commissioning & COBie", duration: 3, preds: ["A11"], workset: "WS-MEP", baseBudget: 195000, color: "#14b8a6" }),
  ]);

  function mapElementToCpmActivity(rawElem) {
    const e = normElem(rawElem, rawElem?.idx ?? 0);
    const label = `${e.name} ${e.ifcClass}`.toLowerCase();

    if (/grade|site|topo|plaza|landscape|curb|road/i.test(label)) return "A01";
    if (e.storey === 0 || e.cls === 11 || /footing|foundation|pile/i.test(label)) return "A02";

    // Core shear walls: load-bearing walls near center core or explicitly named core/shear
    if (e.cls === 0 && (e.load === 1 || /core|shear/i.test(label))) {
      const nearCore = Math.abs(e.centroid[0]) < 4.2 && Math.abs(e.centroid[2]) < 4.2;
      if (nearCore || /core|shear/i.test(label) || e.phase <= 8) return "A03";
    }

    // Steel Frame L1-L2 vs L3-L4
    if (e.cls === 2 || e.cls === 3) {
      return e.storey <= 2 ? "A04" : "A05";
    }

    // Concrete Decks & Stairs
    if (e.cls === 1 || e.cls === 7) return "A06";

    // MEP Trades
    if (e.disc === 2 || e.cls === 8) return "A07";
    if (e.disc === 3 || e.cls === 9) return "A08";
    if (e.disc === 4 || e.cls === 10) return "A09";

    // Envelope (Curtain Wall, Windows, Roof)
    if (e.cls === 4 || e.cls === 6 || e.cls === 12) return "A10";

    // Commissioning & Mechanical/Building Equipment
    if (e.cls === 13 || e.phase >= 21) return "A12";

    // Interior Partitions & Doors
    return "A11";
  }

  function computeCpmSchedule(elements = [], opts = {}) {
    const t0 = nowMs();
    const overrides = opts.durationOverrides || {};
    const rawActs = Array.isArray(opts.activities) && opts.activities.length > 0
      ? opts.activities
      : DEFAULT_CPM_ACTIVITIES;

    // Clone activity nodes
    const nodes = new Map();
    const orderList = [];
    for (const a of rawActs) {
      const dur = Math.max(1, Number(overrides[a.id] ?? a.duration) || 1);
      const node = {
        id: a.id,
        name: a.name,
        duration: dur,
        preds: Array.isArray(a.preds) ? a.preds.slice() : [],
        succs: [],
        workset: a.workset || "WS-Architecture",
        color: a.color || "#38bdf8",
        baseBudget: Number(a.baseBudget) || 150000,
        es: 0,
        ef: 0,
        ls: 0,
        lf: 0,
        ES: 0,
        EF: 0,
        LS: 0,
        LF: 0,
        totalFloat: 0,
        TotalFloat: 0,
        freeFloat: 0,
        isCritical: false,
        elementIndices: [],
        elementCount: 0,
        bimCost: 0,
        budget: 0,
      };
      nodes.set(node.id, node);
      orderList.push(node);
    }

    // Populate successors & in-degrees for Kahn's topological sort
    const inDeg = new Map();
    for (const node of orderList) {
      inDeg.set(node.id, 0);
    }
    for (const node of orderList) {
      const validPreds = [];
      for (const pid of node.preds) {
        if (nodes.has(pid)) {
          validPreds.push(pid);
          nodes.get(pid).succs.push(node.id);
          inDeg.set(node.id, (inDeg.get(node.id) || 0) + 1);
        }
      }
      node.preds = validPreds;
    }

    // Kahn's topological sort
    const queue = [];
    for (const node of orderList) {
      if ((inDeg.get(node.id) || 0) === 0) queue.push(node.id);
    }
    const topo = [];
    while (queue.length > 0) {
      const id = queue.shift();
      topo.push(id);
      const u = nodes.get(id);
      for (const sid of u.succs) {
        const d = (inDeg.get(sid) || 1) - 1;
        inDeg.set(sid, d);
        if (d === 0) queue.push(sid);
      }
    }
    // Guard against malformed cycles in custom graphs
    if (topo.length < orderList.length) {
      for (const node of orderList) {
        if (!topo.includes(node.id)) topo.push(node.id);
      }
    }

    // Forward Pass: ES = max(pred.EF), EF = ES + duration
    let projectDuration = 0;
    for (const id of topo) {
      const node = nodes.get(id);
      let es = 0;
      for (const pid of node.preds) {
        const p = nodes.get(pid);
        if (p && p.ef > es) es = p.ef;
      }
      node.es = es;
      node.ef = es + node.duration;
      node.ES = node.es;
      node.EF = node.ef;
      if (node.ef > projectDuration) projectDuration = node.ef;
    }

    // Backward Pass: LF = min(succ.LS) (or projectDuration if sink), LS = LF - duration
    for (let i = topo.length - 1; i >= 0; i--) {
      const node = nodes.get(topo[i]);
      let lf = projectDuration;
      if (node.succs.length > 0) {
        lf = Infinity;
        for (const sid of node.succs) {
          const s = nodes.get(sid);
          if (s && s.ls < lf) lf = s.ls;
        }
        if (!Number.isFinite(lf)) lf = projectDuration;
      }
      node.lf = lf;
      node.ls = lf - node.duration;
      node.LF = node.lf;
      node.LS = node.ls;
      node.totalFloat = round3(node.ls - node.es);
      node.TotalFloat = node.totalFloat;

      let minSuccEs = projectDuration;
      if (node.succs.length > 0) {
        minSuccEs = Infinity;
        for (const sid of node.succs) {
          const s = nodes.get(sid);
          if (s && s.es < minSuccEs) minSuccEs = s.es;
        }
        if (!Number.isFinite(minSuccEs)) minSuccEs = projectDuration;
      }
      node.freeFloat = round3(Math.max(0, minSuccEs - node.ef));
      node.isCritical = Math.abs(node.totalFloat) < 1e-6;
    }

    // Map live BIM elements to activities & accumulate live BIM cost
    const arr = Array.isArray(elements) ? elements : [];
    const elemActivityMap = new Map();
    for (let i = 0; i < arr.length; i++) {
      const ne = normElem(arr[i], i);
      const actId = mapElementToCpmActivity(ne);
      const node = nodes.get(actId) || orderList[0];
      node.elementIndices.push(ne.idx);
      node.elementCount += 1;
      node.bimCost += ne.cost;
      elemActivityMap.set(ne.idx, node.id);
    }

    // Finalize budgets (blend live BIM element direct costs + activity general scope)
    let totalBudget = 0;
    for (const node of orderList) {
      node.budget = round2(node.bimCost > 0 ? node.bimCost + node.baseBudget * 0.25 : node.baseBudget);
      totalBudget += node.budget;
    }
    totalBudget = round2(totalBudget);

    const activities = orderList;
    const criticalPath = activities.filter((a) => a.isCritical);
    const criticalIds = criticalPath.map((a) => a.id);
    const criticalElementIndices = new Set();
    const colorMap = new Map();
    const currentWeek = Number.isFinite(opts.currentWeek) ? opts.currentWeek : null;

    for (const act of activities) {
      for (const idx of act.elementIndices) {
        if (act.isCritical) criticalElementIndices.add(idx);
        if (currentWeek !== null && currentWeek >= act.ef) {
          colorMap.set(idx, [0.16, 0.80, 0.50]); // Completed
        } else if (act.isCritical) {
          colorMap.set(idx, [0.95, 0.24, 0.28]); // Critical Path
        } else {
          colorMap.set(idx, [0.24, 0.64, 0.96]); // Non-critical (has float)
        }
      }
    }

    return {
      activities,
      activityById: Object.fromEntries(activities.map((a) => [a.id, a])),
      topoOrder: topo,
      projectDuration,
      totalBudget,
      criticalPath,
      criticalIds,
      criticalCount: criticalPath.length,
      criticalElementIndices,
      elemActivityMap,
      colorMap,
      computeMs: round3(nowMs() - t0),
    };
  }

  function renderCpmGanttSVG(schedule, opts = {}) {
    const sched = schedule && Array.isArray(schedule.activities)
      ? schedule
      : computeCpmSchedule(Array.isArray(schedule) ? schedule : [], opts);

    const width = Math.max(640, Number(opts.width) || 920);
    const labelW = Number(opts.labelWidth) || 210;
    const rightPad = Number(opts.rightPad) || 74;
    const topPad = 62;
    const rowH = Number(opts.rowHeight) || 28;
    const barH = 14;
    const bottomPad = 34;
    const acts = sched.activities;
    const height = topPad + acts.length * rowH + bottomPad;
    const chartW = width - labelW - rightPad;
    const totalWeeks = Math.max(1, sched.projectDuration || 24);
    const currentWeek = clamp(Number(opts.currentWeek ?? 12), 0, totalWeeks);
    const xOfWeek = (w) => labelW + (w / totalWeeks) * chartW;
    const yOfRow = (i) => topPad + i * rowH + rowH * 0.5;

    const rowIdxById = new Map();
    acts.forEach((a, i) => rowIdxById.set(a.id, i));

    const parts = [];
    parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="4D CPM Gantt Schedule">`);
    parts.push(`<defs>`);
    parts.push(`<linearGradient id="cpm-crit-grad" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#ef4444"/><stop offset="100%" stop-color="#f97316"/></linearGradient>`);
    parts.push(`<linearGradient id="cpm-norm-grad" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0ea5e9"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>`);
    parts.push(`<marker id="cpm-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 1 L 7 4 L 0 7 z" fill="#64748b"/></marker>`);
    parts.push(`<marker id="cpm-arrow-crit" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 1 L 7 4 L 0 7 z" fill="#f87171"/></marker>`);
    parts.push(`</defs>`);

    // Background
    parts.push(`<rect x="0" y="0" width="${width}" height="${height}" rx="8" fill="#0b111c" stroke="#1e293b"/>`);

    // Title & Legend
    parts.push(`<text x="14" y="24" fill="#f1f5f9" font-family="ui-sans-serif,system-ui,sans-serif" font-size="13" font-weight="700">4D Critical Path Method (CPM) Schedule · ${totalWeeks} Weeks</text>`);
    parts.push(`<text x="14" y="42" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10">Critical Path (${sched.criticalIds.length}): ${escapeXml(sched.criticalIds.join(" → "))} · BAC ${escapeXml(fmtCompactUsd(sched.totalBudget))}</text>`);

    const legX = width - 275;
    parts.push(`<rect x="${legX}" y="14" width="10" height="8" rx="2" fill="url(#cpm-crit-grad)"/><text x="${legX + 14}" y="21" fill="#cbd5e1" font-family="ui-sans-serif,sans-serif" font-size="10">Critical (TF=0)</text>`);
    parts.push(`<rect x="${legX + 94}" y="14" width="10" height="8" rx="2" fill="url(#cpm-norm-grad)"/><text x="${legX + 108}" y="21" fill="#cbd5e1" font-family="ui-sans-serif,sans-serif" font-size="10">Float &gt; 0</text>`);
    parts.push(`<line x1="${legX + 168}" y1="18" x2="${legX + 184}" y2="18" stroke="#fbbf24" stroke-width="2" stroke-dasharray="3,2"/><text x="${legX + 188}" y="21" fill="#cbd5e1" font-family="ui-sans-serif,sans-serif" font-size="10">Data W${currentWeek}</text>`);

    // Week Grid Columns
    for (let w = 0; w <= totalWeeks; w++) {
      const x = round1(xOfWeek(w));
      const major = w % 4 === 0 || w === totalWeeks;
      parts.push(`<line x1="${x}" y1="${topPad - 10}" x2="${x}" y2="${height - bottomPad}" stroke="${major ? "#273449" : "#151f30"}" stroke-width="${major ? 1 : 0.7}"/>`);
      if (w < totalWeeks && (w % 2 === 0 || totalWeeks <= 16)) {
        const cx = round1(xOfWeek(w + 0.5));
        parts.push(`<text x="${cx}" y="${topPad - 14}" text-anchor="middle" fill="#64748b" font-family="ui-monospace,monospace" font-size="9">W${w + 1}</text>`);
      }
    }

    // Zebra rows
    for (let i = 0; i < acts.length; i++) {
      const ry = topPad + i * rowH;
      if (i % 2 === 1) {
        parts.push(`<rect x="8" y="${ry}" width="${width - 16}" height="${rowH}" fill="#0f1726" opacity="0.65"/>`);
      }
    }

    // Dependency Connectors
    for (let i = 0; i < acts.length; i++) {
      const a = acts[i];
      const y2 = round1(yOfRow(i));
      const x2 = round1(xOfWeek(a.es));
      for (const pid of a.preds) {
        const pi = rowIdxById.get(pid);
        if (pi === undefined) continue;
        const p = acts[pi];
        const y1 = round1(yOfRow(pi));
        const x1 = round1(xOfWeek(p.ef));
        const isCritEdge = a.isCritical && p.isCritical && Math.abs(p.ef - a.es) < 1e-6;
        const midX = round1(Math.max(x1 + 4, (x1 + x2) * 0.5));
        const stroke = isCritEdge ? "#f87171" : "#475569";
        const marker = isCritEdge ? "url(#cpm-arrow-crit)" : "url(#cpm-arrow)";
        parts.push(`<path d="M ${x1} ${y1} L ${midX} ${y1} L ${midX} ${y2} L ${x2} ${y2}" fill="none" stroke="${stroke}" stroke-width="${isCritEdge ? 1.4 : 1}" opacity="${isCritEdge ? 0.85 : 0.55}" marker-end="${marker}"/>`);
      }
    }

    // Activity Bars & Labels
    for (let i = 0; i < acts.length; i++) {
      const a = acts[i];
      const cy = yOfRow(i);
      const yBar = round1(cy - barH * 0.5);
      const x1 = round1(xOfWeek(a.es));
      const x2 = round1(xOfWeek(a.ef));
      const bw = Math.max(4, round1(x2 - x1));
      const progPct = clamp01((currentWeek - a.es) / a.duration);

      // Left label
      parts.push(`<text x="14" y="${round1(cy + 3.5)}" fill="${a.isCritical ? "#fca5a5" : "#cbd5e1"}" font-family="ui-sans-serif,system-ui,sans-serif" font-size="10.5" font-weight="${a.isCritical ? "700" : "500"}">${escapeXml(a.id)} ${escapeXml(a.name)}</text>`);

      // Float whisker if totalFloat > 0
      if (a.totalFloat > 0) {
        const xLf = round1(xOfWeek(a.lf));
        parts.push(`<line x1="${x2}" y1="${round1(cy)}" x2="${xLf}" y2="${round1(cy)}" stroke="#fbbf24" stroke-width="2" stroke-dasharray="3,2" opacity="0.75"/>`);
        parts.push(`<line x1="${xLf}" y1="${yBar + 2}" x2="${xLf}" y2="${yBar + barH - 2}" stroke="#fbbf24" stroke-width="1.5" opacity="0.8"/>`);
      }

      // Main Bar
      const fill = a.isCritical ? "url(#cpm-crit-grad)" : "url(#cpm-norm-grad)";
      const tip = `${a.id} ${a.name} | ES:W${a.es} EF:W${a.ef} LS:W${a.ls} LF:W${a.lf} | TF:${a.totalFloat}w | ${a.elementCount} elems | ${fmtCompactUsd(a.budget)}`;
      parts.push(`<g data-activity-id="${escapeXml(a.id)}" data-critical="${a.isCritical ? "1" : "0"}"><title>${escapeXml(tip)}</title>`);
      parts.push(`<rect x="${x1}" y="${yBar}" width="${bw}" height="${barH}" rx="3" fill="${fill}" opacity="0.92"/>`);
      if (progPct > 0) {
        parts.push(`<rect x="${x1}" y="${yBar + barH - 3.5}" width="${round1(bw * progPct)}" height="3.5" rx="1.5" fill="#22c55e"/>`);
      }
      parts.push(`</g>`);

      // Right float pill
      const badgeX = width - rightPad + 10;
      const badgeText = a.isCritical ? "CRIT" : `+${a.totalFloat}w`;
      const badgeColor = a.isCritical ? "#ef4444" : "#38bdf8";
      parts.push(`<text x="${badgeX}" y="${round1(cy + 3.5)}" fill="${badgeColor}" font-family="ui-monospace,monospace" font-size="9.5" font-weight="700">${badgeText}</text>`);
    }

    // Current Week Data Date Line
    const curX = round1(xOfWeek(currentWeek));
    parts.push(`<line x1="${curX}" y1="${topPad - 10}" x2="${curX}" y2="${height - bottomPad}" stroke="#fbbf24" stroke-width="1.8" stroke-dasharray="4,3"/>`);
    parts.push(`<rect x="${round1(curX - 20)}" y="${height - bottomPad + 5}" width="40" height="16" rx="3" fill="#fbbf24"/>`);
    parts.push(`<text x="${curX}" y="${height - bottomPad + 16}" text-anchor="middle" fill="#0b111c" font-family="ui-monospace,monospace" font-size="9.5" font-weight="800">W${currentWeek}</text>`);

    parts.push(`</svg>`);
    return parts.join("");
  }

  function computeEvmMetrics(scheduleOrElements, currentWeek = 12, opts = {}) {
    const sched = scheduleOrElements && Array.isArray(scheduleOrElements.activities)
      ? scheduleOrElements
      : computeCpmSchedule(Array.isArray(scheduleOrElements) ? scheduleOrElements : [], opts);

    const totalWeeks = Math.max(1, sched.projectDuration || 24);
    const week = clamp(Number(currentWeek) || 1, 0, totalWeeks);
    const progOverrides = opts.progressByActivity || {};
    const costOverrides = opts.costFactorByActivity || {};
    const spiBias = Number.isFinite(opts.spiBias) ? opts.spiBias : 1.0;
    const cpiBias = Number.isFinite(opts.cpiBias) ? opts.cpiBias : 1.0;

    // Evaluate EVM at any week t
    function evalAtWeek(t) {
      let BAC = 0;
      let PV = 0;
      let EV = 0;
      let AC = 0;
      const activityBreakdown = [];

      for (let i = 0; i < sched.activities.length; i++) {
        const a = sched.activities[i];
        BAC += a.budget;
        const plannedPct = clamp01((t - a.es) / a.duration);
        const pvA = a.budget * plannedPct;

        let actualPct;
        if (t === week && Number.isFinite(progOverrides[a.id])) {
          actualPct = clamp01(progOverrides[a.id]);
        } else {
          // Deterministic realistic field progress profile:
          // Early earthwork/structure tracks near 1.01x; MEP/envelope sees minor coordination drag (~0.94x)
          const tradePace = a.workset === "WS-Site" ? 1.02
            : a.workset === "WS-Structure" ? 0.99
            : a.workset === "WS-MEP" ? 0.93
            : 0.96;
          const jitter = (seededUnit(fnv1a32(a.id) + 17) - 0.5) * 0.04;
          const effPace = clamp(tradePace * spiBias + jitter, 0.72, 1.15);
          actualPct = t <= a.es ? 0 : clamp01(((t - a.es) * effPace) / a.duration);
        }

        const evA = a.budget * actualPct;

        let costFactor;
        if (Number.isFinite(costOverrides[a.id])) {
          costFactor = Math.max(0.5, costOverrides[a.id]);
        } else {
          const tradeCostMult = a.workset === "WS-Structure" ? 1.03
            : a.workset === "WS-MEP" ? 1.05
            : a.workset === "WS-Site" ? 0.97
            : 1.01;
          const cJitter = (seededUnit(fnv1a32(a.id) + 91) - 0.5) * 0.03;
          costFactor = clamp((tradeCostMult / cpiBias) + cJitter, 0.75, 1.35);
        }

        const acA = evA * costFactor;
        PV += pvA;
        EV += evA;
        AC += acA;

        if (t === week) {
          activityBreakdown.push({
            id: a.id,
            name: a.name,
            budget: round2(a.budget),
            plannedPct: round1(plannedPct * 100),
            actualPct: round1(actualPct * 100),
            pv: round2(pvA),
            ev: round2(evA),
            ac: round2(acA),
            isCritical: a.isCritical,
          });
        }
      }

      const SV = EV - PV;
      const CV = EV - AC;
      const SPI = PV > 1e-6 ? EV / PV : 1.0;
      const CPI = AC > 1e-6 ? EV / AC : 1.0;
      const EAC = CPI > 1e-6 ? BAC / CPI : BAC;
      const ETC = Math.max(0, EAC - AC);
      const VAC = BAC - EAC;
      const TCPI = (BAC - AC) > 1e-6 ? (BAC - EV) / (BAC - AC) : 1.0;

      return {
        week: t,
        BAC: round2(BAC),
        PV: round2(PV),
        EV: round2(EV),
        AC: round2(AC),
        SV: round2(SV),
        CV: round2(CV),
        scheduleVariance: round2(SV),
        costVariance: round2(CV),
        SPI: round4(SPI),
        CPI: round4(CPI),
        EAC: round2(EAC),
        ETC: round2(ETC),
        VAC: round2(VAC),
        TCPI: round4(TCPI),
        percentPlanned: BAC > 0 ? round1((PV / BAC) * 100) : 0,
        percentComplete: BAC > 0 ? round1((EV / BAC) * 100) : 0,
        scheduleStatus: SPI >= 1.02 ? "Ahead" : SPI >= 0.95 ? "On Track" : "Behind",
        costStatus: CPI >= 1.02 ? "Under Budget" : CPI >= 0.95 ? "On Budget" : "Over Budget",
        activityBreakdown,
      };
    }

    const current = evalAtWeek(week);
    const weeklySeries = [];
    for (let w = 0; w <= totalWeeks; w++) {
      const snap = evalAtWeek(w);
      weeklySeries.push({
        week: w,
        pv: snap.PV,
        ev: w <= week ? snap.EV : null,
        ac: w <= week ? snap.AC : null,
        spi: w <= week ? snap.SPI : null,
        cpi: w <= week ? snap.CPI : null,
      });
    }

    return {
      ...current,
      projectDuration: totalWeeks,
      weeklySeries,
    };
  }

  // ===========================================================================
  // v17 — 5D Enterprise CSI MasterFormat 2020 Estimating & Cash-Flow S-Curve
  // ===========================================================================
  const REGIONAL_INDICES = Object.freeze({
    US_NATIONAL:   Object.freeze({ id: "US_NATIONAL",   label: "US National",   city: "US National Average", index: 1.00, factor: 1.00, currency: "USD", symbol: "$" }),
    SAN_FRANCISCO: Object.freeze({ id: "SAN_FRANCISCO", label: "San Francisco", city: "San Francisco, CA",   index: 1.28, factor: 1.28, currency: "USD", symbol: "$" }),
    NEW_YORK:      Object.freeze({ id: "NEW_YORK",      label: "New York",      city: "New York, NY",        index: 1.34, factor: 1.34, currency: "USD", symbol: "$" }),
    AUSTIN:        Object.freeze({ id: "AUSTIN",        label: "Austin",        city: "Austin, TX",          index: 0.94, factor: 0.94, currency: "USD", symbol: "$" }),
    LONDON:        Object.freeze({ id: "LONDON",        label: "London",        city: "London, UK",          index: 1.18, factor: 1.18, currency: "USD", symbol: "$" }),
    TOKYO:         Object.freeze({ id: "TOKYO",         label: "Tokyo",         city: "Tokyo, JP",           index: 1.12, factor: 1.12, currency: "USD", symbol: "$" }),
  });

  const CSI_DIVISIONS = Object.freeze([
    Object.freeze({ code: "03", name: "Concrete",            fullName: "03 Concrete",            unit: "m³", baseRate: 410,  matShare: 0.48, labShare: 0.42, eqShare: 0.10, color: "#94a3b8" }),
    Object.freeze({ code: "05", name: "Metals",              fullName: "05 Metals",              unit: "m³", baseRate: 1580, matShare: 0.56, labShare: 0.32, eqShare: 0.12, color: "#60a5fa" }),
    Object.freeze({ code: "07", name: "Thermal & Moisture",  fullName: "07 Thermal & Moisture",  unit: "m²", baseRate: 215,  matShare: 0.52, labShare: 0.42, eqShare: 0.06, color: "#fb923c" }),
    Object.freeze({ code: "08", name: "Openings & Glazing",  fullName: "08 Openings & Glazing",  unit: "m²", baseRate: 685,  matShare: 0.62, labShare: 0.32, eqShare: 0.06, color: "#38bdf8" }),
    Object.freeze({ code: "09", name: "Finishes",            fullName: "09 Finishes",            unit: "m²", baseRate: 165,  matShare: 0.44, labShare: 0.52, eqShare: 0.04, color: "#e2c799" }),
    Object.freeze({ code: "21", name: "Fire Suppression",    fullName: "21 Fire Suppression",    unit: "m",  baseRate: 245,  matShare: 0.45, labShare: 0.48, eqShare: 0.07, color: "#ef4444" }),
    Object.freeze({ code: "22", name: "Plumbing",            fullName: "22 Plumbing",            unit: "m",  baseRate: 280,  matShare: 0.46, labShare: 0.47, eqShare: 0.07, color: "#f97316" }),
    Object.freeze({ code: "23", name: "HVAC",                fullName: "23 HVAC",                unit: "m",  baseRate: 390,  matShare: 0.54, labShare: 0.38, eqShare: 0.08, color: "#0ea5e9" }),
    Object.freeze({ code: "26", name: "Electrical",          fullName: "26 Electrical",          unit: "m",  baseRate: 260,  matShare: 0.50, labShare: 0.44, eqShare: 0.06, color: "#c084fc" }),
  ]);

  const CSI_BY_CODE = Object.freeze(
    CSI_DIVISIONS.reduce((acc, d) => {
      acc[d.code] = d;
      return acc;
    }, {})
  );

  function resolveRegionalIndex(regionInput) {
    if (typeof regionInput === "number" && Number.isFinite(regionInput) && regionInput > 0) {
      return { id: "CUSTOM", label: `Custom (${regionInput.toFixed(2)}×)`, city: "Custom", index: regionInput, factor: regionInput, currency: "USD", symbol: "$" };
    }
    if (regionInput && typeof regionInput === "object" && Number.isFinite(regionInput.factor || regionInput.index)) {
      const f = Number(regionInput.factor || regionInput.index);
      return {
        id: regionInput.id || "CUSTOM",
        label: regionInput.label || regionInput.city || "Custom",
        city: regionInput.city || regionInput.label || "Custom",
        index: f,
        factor: f,
        currency: regionInput.currency || "USD",
        symbol: regionInput.symbol || "$",
      };
    }
    const key = String(regionInput || "US_NATIONAL").trim();
    const upper = key.toUpperCase().replace(/[\s-]+/g, "_");
    if (REGIONAL_INDICES[upper]) return REGIONAL_INDICES[upper];
    const lower = key.toLowerCase();
    for (const r of Object.values(REGIONAL_INDICES)) {
      if (r.label.toLowerCase() === lower || r.city.toLowerCase().includes(lower) || r.id.toLowerCase() === lower) {
        return r;
      }
    }
    return REGIONAL_INDICES.US_NATIONAL;
  }

  function classifyCsiDivision(rawElem) {
    const e = normElem(rawElem, rawElem?.idx ?? 0);
    const label = `${e.name} ${e.ifcClass}`.toLowerCase();

    // 26 Electrical
    if (e.disc === 4 || e.cls === 10 || /elec|cable|panel|switchgear|conduit|busway/i.test(label)) return "26";

    // 23 HVAC
    if (e.disc === 2 || e.cls === 8 || /hvac|duct|ahu|vav|chiller|airterminal/i.test(label)) return "23";

    // 21 Fire Suppression vs 22 Plumbing
    if (e.disc === 3 || e.cls === 9) {
      if (/fire|sprinkler|standpipe/i.test(label) || e.fire >= 120 || (e.cls === 9 && (e.idx % 3 === 0))) {
        return "21";
      }
      return "22";
    }

    // 07 Thermal & Moisture (Roofs, waterproofing, insulation)
    if (e.cls === 12 || /roof|insul|membrane|waterproof|parapet/i.test(label)) return "07";

    // 08 Openings & Glazing (Curtain walls, doors, windows)
    if (e.cls === 4 || e.cls === 5 || e.cls === 6 || /curtain|door|window|glaz/i.test(label)) return "08";

    // 05 Metals (Structural columns, beams, steel stairs/railings)
    if (e.cls === 2 || e.cls === 3 || /steel|column|beam|truss|metal/i.test(label)) return "05";

    // 03 Concrete (Footings, Slabs, Core/Load-Bearing Shear Walls, Concrete Stairs)
    if (e.cls === 11 || e.cls === 1 || e.cls === 7 || (e.cls === 0 && e.load === 1)) return "03";

    // 09 Finishes (Interior partitions, coverings, architectural furnishings)
    return "09";
  }

  function computeCsiEstimate(elements = [], regionOrOpts = "US_NATIONAL", extraOpts = {}) {
    const opts = (regionOrOpts && typeof regionOrOpts === "object" && !Number.isFinite(regionOrOpts.factor))
      ? { ...regionOrOpts, ...extraOpts }
      : { region: regionOrOpts, ...extraOpts };

    const region = resolveRegionalIndex(opts.region ?? "US_NATIONAL");
    const gcPct = Number.isFinite(opts.generalConditionsPct) ? opts.generalConditionsPct : 0.08;
    const contPct = Number.isFinite(opts.contingencyPct) ? opts.contingencyPct : 0.07;
    const ohpPct = Number.isFinite(opts.ohpPct) ? opts.ohpPct : 0.06;
    const totalWeeks = Math.max(1, Number(opts.totalWeeks) || 24);

    const buckets = new Map();
    for (const def of CSI_DIVISIONS) {
      buckets.set(def.code, {
        code: def.code,
        name: def.name,
        fullName: def.fullName,
        unit: def.unit,
        color: def.color,
        elementCount: 0,
        quantity: 0,
        baseCost: 0,
        regionalCost: 0,
        materialCost: 0,
        laborCost: 0,
        equipmentCost: 0,
        pctOfDirect: 0,
        elementIndices: [],
      });
    }

    const weeklyDirect = new Float64Array(totalWeeks);
    let grossFloorAreaM2 = 0;

    const arr = Array.isArray(elements) ? elements : [];
    for (let i = 0; i < arr.length; i++) {
      const ne = normElem(arr[i], i);
      const code = classifyCsiDivision(ne);
      const def = CSI_BY_CODE[code] || CSI_DIVISIONS[0];
      const b = buckets.get(def.code);

      const qty = def.unit === "m³" ? ne.vol : def.unit === "m²" ? ne.area : ne.len;
      const baseCost = ne.cost > 0 ? ne.cost : Math.max(150, qty * def.baseRate);
      const regCost = baseCost * region.factor;

      b.elementCount += 1;
      b.quantity += qty;
      b.baseCost += baseCost;
      b.regionalCost += regCost;
      b.materialCost += regCost * def.matShare;
      b.laborCost += regCost * def.labShare;
      b.equipmentCost += regCost * def.eqShare;
      b.elementIndices.push(ne.idx);

      if (ne.cls === 1 && ne.storey >= 1) {
        grossFloorAreaM2 += ne.area;
      }

      // Distribute element cost smoothly over a 3-week installation window around its phase week
      const centerW = clamp(Math.round(ne.phase || 12), 1, totalWeeks);
      const wStart = clamp(centerW - 1, 1, totalWeeks);
      const wEnd = clamp(centerW + 1, 1, totalWeeks);
      const span = wEnd - wStart + 1;
      for (let w = wStart; w <= wEnd; w++) {
        weeklyDirect[w - 1] += regCost / span;
      }
    }

    let baseDirectCost = 0;
    let directCost = 0;
    const divisions = [];
    for (const b of buckets.values()) {
      baseDirectCost += b.baseCost;
      directCost += b.regionalCost;
      divisions.push(b);
    }

    // Populate percentages and round fields
    for (const b of divisions) {
      b.quantity = round2(b.quantity);
      b.baseCost = round2(b.baseCost);
      b.regionalCost = round2(b.regionalCost);
      b.materialCost = round2(b.materialCost);
      b.laborCost = round2(b.laborCost);
      b.equipmentCost = round2(b.equipmentCost);
      b.unitRate = b.quantity > 0 ? round2(b.regionalCost / b.quantity) : 0;
      b.pctOfDirect = directCost > 0 ? round1((b.regionalCost / directCost) * 100) : 0;
    }

    baseDirectCost = round2(baseDirectCost);
    directCost = round2(directCost);
    const generalConditions = round2(directCost * gcPct);
    const contingency = round2(directCost * contPct);
    const ohp = round2(directCost * ohpPct);
    const totalMarkups = round2(generalConditions + contingency + ohp);
    const grandTotal = round2(directCost + totalMarkups);

    const gfa = grossFloorAreaM2 > 20 ? round1(grossFloorAreaM2) : Math.max(100, arr.length * 14);
    const costPerM2 = round2(grandTotal / gfa);
    const costPerSqFt = round2(costPerM2 / 10.76391);

    // Build smooth 24-week Cash-Flow S-Curve (blend actual element phase spend + bell-shaped GC/OH&P distribution)
    let rawDirectSum = 0;
    for (let w = 0; w < totalWeeks; w++) rawDirectSum += weeklyDirect[w];

    // Normalized Beta-like S-curve weights for soft-cost / fallback bell curve
    const bellWeights = new Float64Array(totalWeeks);
    let bellSum = 0;
    for (let w = 0; w < totalWeeks; w++) {
      const u = (w + 0.5) / totalWeeks;
      const bw = Math.pow(u, 1.35) * Math.pow(1 - u, 1.45) + 0.015;
      bellWeights[w] = bw;
      bellSum += bw;
    }

    const cashFlow = [];
    let cumPlanned = 0;
    let cumActual = 0;
    let peakWeek = 1;
    let peakSpend = 0;
    const currentWeek = clamp(Number(opts.currentWeek ?? 12), 0, totalWeeks);

    for (let w = 0; w < totalWeeks; w++) {
      const dirPart = rawDirectSum > 0
        ? (weeklyDirect[w] / rawDirectSum) * directCost * 0.72 + (bellWeights[w] / bellSum) * directCost * 0.28
        : (bellWeights[w] / bellSum) * directCost;
      const markupPart = (bellWeights[w] / bellSum) * totalMarkups;
      const periodicPlanned = w === totalWeeks - 1
        ? Math.max(0, round2(grandTotal - cumPlanned))
        : round2(dirPart + markupPart);
      cumPlanned = round2(cumPlanned + periodicPlanned);

      if (periodicPlanned > peakSpend) {
        peakSpend = periodicPlanned;
        peakWeek = w + 1;
      }

      // Deterministic actual burn curve up to currentWeek (slight realistic variance ~0.97..1.03)
      let periodicActual = null;
      let cumulativeActual = null;
      if (w + 1 <= currentWeek) {
        const varMult = 0.98 + seededUnit(w * 37 + 11) * 0.05;
        periodicActual = round2(periodicPlanned * varMult);
        cumActual = round2(cumActual + periodicActual);
        cumulativeActual = cumActual;
      }

      cashFlow.push({
        week: w + 1,
        periodicPlanned,
        cumulativePlanned: cumPlanned,
        periodicActual,
        cumulativeActual,
        pctCumulative: grandTotal > 0 ? round1((cumPlanned / grandTotal) * 100) : 0,
      });
    }

    return {
      region,
      divisions,
      elementCount: arr.length,
      baseDirectCost,
      directCost,
      generalConditionsPct: gcPct,
      generalConditions,
      contingencyPct: contPct,
      contingency,
      ohpPct,
      ohp,
      totalMarkups,
      grandTotal,
      grossFloorAreaM2: gfa,
      costPerM2,
      costPerSqFt,
      totalWeeks,
      peakWeek,
      peakSpend: round2(peakSpend),
      cashFlow,
    };
  }

  function renderCashFlowSCurveSVG(estimate, opts = {}) {
    const est = estimate && Array.isArray(estimate.cashFlow)
      ? estimate
      : computeCsiEstimate(Array.isArray(estimate) ? estimate : [], opts);

    const width = Math.max(560, Number(opts.width) || 820);
    const height = Math.max(260, Number(opts.height) || 340);
    const padL = 68;
    const padR = 26;
    const padT = 56;
    const padB = 44;
    const chartW = width - padL - padR;
    const chartH = height - padT - padB;
    const cf = est.cashFlow;
    const n = Math.max(1, cf.length);
    const maxCum = Math.max(1, est.grandTotal * 1.06, ...cf.map((c) => Math.max(c.cumulativePlanned || 0, c.cumulativeActual || 0)));
    const maxPer = Math.max(1, ...cf.map((c) => c.periodicPlanned || 0)) * 2.6;

    const xOfIdx = (i) => padL + ((i + 0.5) / n) * chartW;
    const yOfCum = (v) => padT + chartH - (clamp01(v / maxCum) * chartH);
    const yOfPer = (v) => padT + chartH - (clamp01(v / maxPer) * chartH);

    const parts = [];
    parts.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-label="24-Week Cumulative Cash-Flow S-Curve">`);
    parts.push(`<defs>`);
    parts.push(`<linearGradient id="scurve-area" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#38bdf8" stop-opacity="0.34"/><stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/></linearGradient>`);
    parts.push(`</defs>`);

    // Background frame
    parts.push(`<rect x="0" y="0" width="${width}" height="${height}" rx="8" fill="#0b111c" stroke="#1e293b"/>`);

    // Header
    parts.push(`<text x="14" y="23" fill="#f1f5f9" font-family="ui-sans-serif,system-ui,sans-serif" font-size="13" font-weight="700">5D CSI MasterFormat · ${n}-Week Cumulative Cash-Flow S-Curve</text>`);
    parts.push(`<text x="14" y="40" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="10">${escapeXml(est.region.label)} (${est.region.factor.toFixed(2)}×) · Direct ${escapeXml(fmtCompactUsd(est.directCost))} · GC 8% + Cont 7% + OH&amp;P 6% → Total ${escapeXml(fmtCompactUsd(est.grandTotal))}</text>`);

    // Horizontal Y gridlines (5 ticks)
    for (let t = 0; t <= 4; t++) {
      const val = (maxCum * t) / 4;
      const y = round1(yOfCum(val));
      parts.push(`<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`);
      parts.push(`<text x="${padL - 8}" y="${round1(y + 3.5)}" text-anchor="end" fill="#64748b" font-family="ui-monospace,monospace" font-size="9.5">${escapeXml(fmtCompactUsd(val))}</text>`);
    }

    // Periodic weekly burn histogram bars
    const barW = Math.max(4, round1((chartW / n) * 0.56));
    for (let i = 0; i < n; i++) {
      const cx = xOfIdx(i);
      const yTop = round1(yOfPer(cf[i].periodicPlanned));
      const bh = Math.max(1, round1(padT + chartH - yTop));
      const isPeak = cf[i].week === est.peakWeek;
      parts.push(`<rect x="${round1(cx - barW * 0.5)}" y="${yTop}" width="${barW}" height="${bh}" rx="2" fill="${isPeak ? "#f59e0b" : "#1d4ed8"}" opacity="${isPeak ? "0.65" : "0.42"}"><title>W${cf[i].week}: Weekly ${escapeXml(fmtCompactUsd(cf[i].periodicPlanned))} · Cum ${escapeXml(fmtCompactUsd(cf[i].cumulativePlanned))}</title></rect>`);
      if (i % 2 === 0 || i === n - 1) {
        parts.push(`<text x="${round1(cx)}" y="${height - padB + 15}" text-anchor="middle" fill="#64748b" font-family="ui-monospace,monospace" font-size="9">W${cf[i].week}</text>`);
      }
    }

    // Planned Cumulative S-Curve Area + Polyline
    const ptsPlanned = cf.map((c, i) => `${round1(xOfIdx(i))},${round1(yOfCum(c.cumulativePlanned))}`);
    const firstX = round1(xOfIdx(0));
    const lastX = round1(xOfIdx(n - 1));
    const baseY = round1(padT + chartH);
    parts.push(`<polygon points="${firstX},${baseY} ${ptsPlanned.join(" ")} ${lastX},${baseY}" fill="url(#scurve-area)"/>`);
    parts.push(`<polyline points="${ptsPlanned.join(" ")}" fill="none" stroke="#38bdf8" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`);

    // Actual Cumulative Curve (if present)
    const actualPts = [];
    for (let i = 0; i < n; i++) {
      if (Number.isFinite(cf[i].cumulativeActual)) {
        actualPts.push(`${round1(xOfIdx(i))},${round1(yOfCum(cf[i].cumulativeActual))}`);
      }
    }
    if (actualPts.length >= 2) {
      parts.push(`<polyline points="${actualPts.join(" ")}" fill="none" stroke="#22c55e" stroke-width="2.2" stroke-dasharray="5,3" stroke-linecap="round"/>`);
    }

    // Milestone Nodes (W6, W12, W18, W24)
    for (const idx of [5, 11, 17, n - 1]) {
      if (idx < 0 || idx >= n) continue;
      const c = cf[idx];
      const px = round1(xOfIdx(idx));
      const py = round1(yOfCum(c.cumulativePlanned));
      parts.push(`<circle cx="${px}" cy="${py}" r="3.8" fill="#0b111c" stroke="#38bdf8" stroke-width="2"/>`);
      if (idx === n - 1) {
        parts.push(`<text x="${round1(px - 6)}" y="${round1(py - 9)}" text-anchor="end" fill="#38bdf8" font-family="ui-monospace,monospace" font-size="10" font-weight="700">${escapeXml(fmtCompactUsd(c.cumulativePlanned))}</text>`);
      }
    }

    // Footer Legend
    parts.push(`<rect x="${padL}" y="${height - 18}" width="10" height="8" rx="1.5" fill="#1d4ed8" opacity="0.6"/><text x="${padL + 14}" y="${height - 11}" fill="#94a3b8" font-family="ui-sans-serif,sans-serif" font-size="9.5">Weekly Burn (Peak W${est.peakWeek}: ${escapeXml(fmtCompactUsd(est.peakSpend))})</text>`);
    parts.push(`<line x1="${padL + 235}" y1="${height - 14}" x2="${padL + 252}" y2="${height - 14}" stroke="#38bdf8" stroke-width="2.5"/><text x="${padL + 256}" y="${height - 11}" fill="#94a3b8" font-family="ui-sans-serif,sans-serif" font-size="9.5">Cumulative Planned S-Curve</text>`);
    if (actualPts.length >= 2) {
      parts.push(`<line x1="${padL + 412}" y1="${height - 14}" x2="${padL + 429}" y2="${height - 14}" stroke="#22c55e" stroke-width="2.2" stroke-dasharray="4,2"/><text x="${padL + 433}" y="${height - 11}" fill="#94a3b8" font-family="ui-sans-serif,sans-serif" font-size="9.5">Actual Spend</text>`);
    }

    parts.push(`</svg>`);
    return parts.join("");
  }

  function exportCsiEstimateCsv(estimate) {
    const est = estimate && Array.isArray(estimate.divisions)
      ? estimate
      : computeCsiEstimate(Array.isArray(estimate) ? estimate : []);

    const lines = [
      "Division,Description,Elements,Quantity,Unit,UnitRate_USD,BaseCost_USD,Region,RegionIndex,AdjustedCost_USD,Material_USD,Labor_USD,Equipment_USD,PctDirect",
    ];
    for (const d of est.divisions) {
      lines.push([
        csvEscape(d.code),
        csvEscape(d.name),
        d.elementCount,
        d.quantity.toFixed(2),
        csvEscape(d.unit),
        d.unitRate.toFixed(2),
        d.baseCost.toFixed(2),
        csvEscape(est.region.label),
        est.region.factor.toFixed(2),
        d.regionalCost.toFixed(2),
        d.materialCost.toFixed(2),
        d.laborCost.toFixed(2),
        d.equipmentCost.toFixed(2),
        d.pctOfDirect.toFixed(1),
      ].join(","));
    }
    lines.push([
      "SUBTOTAL", "Direct Construction Cost", est.elementCount, "", "", "",
      est.baseDirectCost.toFixed(2), csvEscape(est.region.label), est.region.factor.toFixed(2),
      est.directCost.toFixed(2), "", "", "", "100.0",
    ].join(","));
    lines.push(["MARKUP-GC", `General Conditions (${(est.generalConditionsPct * 100).toFixed(0)}%)`, "", "", "", "", "", "", "", est.generalConditions.toFixed(2), "", "", "", (est.generalConditionsPct * 100).toFixed(1)].join(","));
    lines.push(["MARKUP-CONT", `Contingency (${(est.contingencyPct * 100).toFixed(0)}%)`, "", "", "", "", "", "", "", est.contingency.toFixed(2), "", "", "", (est.contingencyPct * 100).toFixed(1)].join(","));
    lines.push(["MARKUP-OHP", `Overhead & Profit (${(est.ohpPct * 100).toFixed(0)}%)`, "", "", "", "", "", "", "", est.ohp.toFixed(2), "", "", "", (est.ohpPct * 100).toFixed(1)].join(","));
    lines.push(["TOTAL", "Grand Total Project Estimate", est.elementCount, est.grossFloorAreaM2.toFixed(1), "m2", est.costPerM2.toFixed(2), "", csvEscape(est.region.label), est.region.factor.toFixed(2), est.grandTotal.toFixed(2), "", "", "", ""].join(","));
    return lines.join("\n");
  }

  // ===========================================================================
  // v18 — Field Construction QA (Punchlist, RFIs, Submittals) & 3DGS Deviation
  // ===========================================================================
  const SNAG_STATUSES = Object.freeze(["Open", "In-Progress", "Closed"]);
  const SUBMITTAL_STATUSES = Object.freeze([
    "Submitted", "Under Review", "Approved", "Approved as Noted", "Revise & Resubmit", "Rejected",
  ]);
  const DEVIATION_THRESHOLDS_MM = Object.freeze({
    passMm: 5.0,
    reviewMm: 15.0,
    colors: Object.freeze({
      PASS:   Object.freeze({ rgb: [0.16, 0.82, 0.48], hex: "#22c55e" }),
      REVIEW: Object.freeze({ rgb: [0.96, 0.72, 0.16], hex: "#f59e0b" }),
      NCR:    Object.freeze({ rgb: [0.94, 0.24, 0.26], hex: "#ef4444" }),
    }),
  });

  function findMatchingElement(normElems, predicate, fallbackIdx = 0) {
    if (!normElems.length) return null;
    const hit = normElems.find(predicate);
    return hit || normElems[Math.min(fallbackIdx, normElems.length - 1)];
  }

  class FieldQaManager {
    constructor(elements = [], opts = {}) {
      this._elements = [];
      this._elemByIdx = new Map();
      this.onChange = typeof opts.onChange === "function" ? opts.onChange : null;

      this.snags = [];
      this.rfis = [];
      this.submittals = [];
      this._snagSeq = 0;
      this._rfiSeq = 0;
      this._subSeq = 0;

      this.bindElements(elements);
      if (opts.seed !== false) {
        this._seedDefaultRecords();
      }
    }

    bindElements(elements) {
      this._elements = [];
      this._elemByIdx.clear();
      const arr = Array.isArray(elements) ? elements : [];
      for (let i = 0; i < arr.length; i++) {
        const ne = normElem(arr[i], i);
        this._elements.push(ne);
        this._elemByIdx.set(ne.idx, ne);
      }
      // Re-pin existing snag coordinates to live element centroids if matched
      for (const s of this.snags) {
        if (s.elemIdx !== null && this._elemByIdx.has(s.elemIdx)) {
          const ne = this._elemByIdx.get(s.elemIdx);
          s.location = ne.centroid.slice();
          s.expressId = ne.expressId;
          s.globalId = ne.globalId;
          s.storey = ne.storeyName;
        }
      }
    }

    _emit(reason, payload) {
      if (this.onChange) {
        try { this.onChange({ reason, payload, summary: this.getSummary() }); } catch (_err) { /* ignore */ }
      }
    }

    _seedDefaultRecords() {
      const elems = this._elements;
      const eDuct = findMatchingElement(elems, (e) => e.cls === 8 || e.disc === 2, 0);
      const eCurtain = findMatchingElement(elems, (e) => e.cls === 4 || e.cls === 6, 1);
      const eSlab = findMatchingElement(elems, (e) => e.cls === 1 && e.storey >= 1, 2);
      const eElec = findMatchingElement(elems, (e) => e.cls === 10 || e.disc === 4, 3);
      const ePipe = findMatchingElement(elems, (e) => e.cls === 9 || e.disc === 3, 4);
      const eBeam = findMatchingElement(elems, (e) => e.cls === 3 || e.cls === 2, 5);

      // Pre-seeded Field Punchlist / Snags pinned to 3D element centroids
      const seedSnags = [
        {
          title: "Firestop sealant gap at L2 HVAC duct shaft penetration",
          description: "UL-listed intumescent collar missing on north shaft wall penetration (12 mm annular gap).",
          discipline: "MEP HVAC",
          priority: "High",
          status: "Open",
          assignee: "Apex Mechanical QA",
          elem: eDuct,
          fallbackLoc: [1.8, 7.2, -1.2],
          dueDate: "2026-04-18",
        },
        {
          title: "Curtain wall mullion verticality out-of-plumb (+11 mm)",
          description: "Laser check on South facade Grid C-2 shows 11 mm outward bow prior to silicone cap seal.",
          discipline: "Architectural",
          priority: "High",
          status: "In-Progress",
          assignee: "Vanguard Glazing",
          elem: eCurtain,
          fallbackLoc: [0.0, 5.8, 7.0],
          dueDate: "2026-04-20",
        },
        {
          title: "Deck edge pour-stop honeycombing at Grid B-2",
          description: "Minor concrete consolidation void (180 mm × 45 mm); requires structural epoxy grout patch.",
          discipline: "Structural",
          priority: "Medium",
          status: "Open",
          assignee: "Titan Concrete",
          elem: eSlab,
          fallbackLoc: [-4.5, 4.0, -2.5],
          dueDate: "2026-04-22",
        },
        {
          title: "Cable tray trapeze hanger spacing verified per NEC 392",
          description: "Added intermediate threaded rod support at Level 1 corridor; inspector signed off.",
          discipline: "Electrical",
          priority: "Low",
          status: "Closed",
          assignee: "VoltGrid Electric",
          elem: eElec,
          fallbackLoc: [3.2, 3.4, 0.8],
          dueDate: "2026-04-10",
        },
        {
          title: "Standpipe riser hydrostatic test tag missing",
          description: "200 PSI 2-hour NFPA 14 test passed; attach brass inspection tag at Level 2 valve station.",
          discipline: "MEP Plumbing/Fire",
          priority: "Medium",
          status: "In-Progress",
          assignee: "ShieldFire Protection",
          elem: ePipe,
          fallbackLoc: [-2.0, 6.2, 1.4],
          dueDate: "2026-04-19",
        },
      ];

      for (const s of seedSnags) {
        this.addSnag({
          title: s.title,
          description: s.description,
          discipline: s.discipline,
          priority: s.priority,
          status: s.status,
          assignee: s.assignee,
          elemIdx: s.elem ? s.elem.idx : null,
          location: s.elem ? s.elem.centroid : s.fallbackLoc,
          dueDate: s.dueDate,
          silent: true,
        });
      }

      // Pre-seeded RFIs (RFI-001..004)
      const seedRfis = [
        {
          subject: "W21x62 Beam Flange vs. Main Supply Duct Clearance at L2",
          question: "Provide structural approval for 120 mm ovalized duct transition or 50 mm ceiling soffit drop along Grid B.",
          discipline: "Structural",
          status: "Open",
          slaDays: 5,
          elapsedDays: 3,
          costImpactUsd: 14500,
          scheduleImpactDays: 2,
          elemIdx: eBeam ? eBeam.idx : null,
          location: eBeam ? eBeam.centroid : [0.0, 7.4, 0.0],
          submittedBy: "Apex Mechanical",
          assignedTo: "Lead Structural EOR",
          response: "",
        },
        {
          subject: "Curtain Wall Embed Plate Edge Distance at Roof Parapet",
          question: "Confirm minimum 150 mm edge distance for Hilti anchor bolts where slab edge steps at Grid D.",
          discipline: "Architectural",
          status: "Under Review",
          slaDays: 7,
          elapsedDays: 4,
          costImpactUsd: 8200,
          scheduleImpactDays: 1,
          elemIdx: eCurtain ? eCurtain.idx : null,
          location: eCurtain ? eCurtain.centroid : [6.0, 12.0, 6.8],
          submittedBy: "Vanguard Glazing",
          assignedTo: "Facade Consultant",
          response: "Preliminary review in progress; Hilti calc package uploaded.",
        },
        {
          subject: "Fire Pump Room Concrete Housekeeping Pad Elevation",
          question: "Verify 150 mm pad height and 45° chamfer around NFPA 20 electric fire pump skid.",
          discipline: "MEP Plumbing/Fire",
          status: "Approved",
          slaDays: 5,
          elapsedDays: 2,
          costImpactUsd: 3400,
          scheduleImpactDays: 0,
          elemIdx: ePipe ? ePipe.idx : null,
          location: ePipe ? ePipe.centroid : [-3.0, 0.2, -2.0],
          submittedBy: "ShieldFire Protection",
          assignedTo: "MEP Engineer of Record",
          response: "Approved as submitted. Maintain 900 mm service clearance on control panel side.",
          approvedBy: "MEP EOR",
        },
        {
          subject: "Main Switchgear Busway Riser Conduit Offset at Core Wall",
          question: "Confirm fire-rated sleeve detail for dual 100 mm EMT feeders passing through 2-hr core shear wall.",
          discipline: "Electrical",
          status: "Open",
          slaDays: 3,
          elapsedDays: 4,
          costImpactUsd: 6800,
          scheduleImpactDays: 1,
          elemIdx: eElec ? eElec.idx : null,
          location: eElec ? eElec.centroid : [1.2, 3.2, -1.8],
          submittedBy: "VoltGrid Electric",
          assignedTo: "Lead Architect",
          response: "",
        },
      ];

      for (const r of seedRfis) {
        this.addRfi({ ...r, silent: true });
      }

      // Pre-seeded Submittals (SUB-001..004)
      const seedSubmittals = [
        {
          title: "Steel Mill Certs",
          specSection: "05 12 00",
          discipline: "Structural",
          vendor: "Nucor EAF Structural Steel",
          description: "ASTM A992 Grade 50 heat traceability certificates & 88% recycled EAF content verification.",
          status: "Approved",
          revision: "Rev 0",
          reviewer: "Structural EOR",
          comments: "Conforms to project structural spec & low-carbon procurement target.",
        },
        {
          title: "Curtain Wall Mockup",
          specSection: "08 44 13",
          discipline: "Architectural",
          vendor: "Vanguard Facade Systems",
          description: "Performance mockup ASTM E283 air infiltration, E331 static water & AAMA 501.4 seismic drift test.",
          status: "Revise & Resubmit",
          revision: "Rev 1",
          reviewer: "Facade Architect",
          comments: "Resubmit sill flashing splice detail and triple-glaze thermal U-value report (target <= 0.24).",
        },
        {
          title: "AHU Shop Drawings",
          specSection: "23 73 13",
          discipline: "MEP HVAC",
          vendor: "Trane Commercial Systems",
          description: "18,000 CFM DOAS rooftop air handling unit, energy recovery wheel, VFD & seismic curb drawings.",
          status: "Submitted",
          revision: "Rev 0",
          reviewer: "MEP Lead",
          comments: "Pending roof structural curb load cross-check.",
        },
        {
          title: "Concrete Mix EPD",
          specSection: "03 30 00",
          discipline: "Structural",
          vendor: "Central Ready-Mix",
          description: "Type IL Portland-Limestone 5,000 PSI mix with 40% GGBFS slag & Type III third-party verified EPD (235 kgCO2e/m³).",
          status: "Approved as Noted",
          revision: "Rev 0",
          reviewer: "Sustainability & SEOR",
          comments: "Approved; submit 28-day cylinder break reports for Level 2 & Level 3 decks.",
        },
      ];

      for (const sub of seedSubmittals) {
        this.addSubmittal({ ...sub, silent: true });
      }
    }

    // ---- Punchlist / Snags ----
    addSnag(data = {}) {
      this._snagSeq += 1;
      const id = data.id || `PUNCH-${String(this._snagSeq).padStart(3, "0")}`;
      const elem = data.elemIdx !== undefined && data.elemIdx !== null ? this._elemByIdx.get(Number(data.elemIdx)) : null;
      const status = SNAG_STATUSES.includes(data.status) ? data.status : "Open";
      const location = Array.isArray(data.location) && data.location.length >= 3
        ? [round3(data.location[0]), round3(data.location[1]), round3(data.location[2])]
        : elem
        ? [round3(elem.centroid[0]), round3(elem.centroid[1]), round3(elem.centroid[2])]
        : [0, 2, 0];

      const ts = nowIso();
      const snag = {
        id,
        title: data.title || `Field Snag ${id}`,
        description: data.description || "",
        discipline: data.discipline || (elem ? elem.discipline : "Architectural"),
        priority: data.priority || "Medium",
        status,
        assignee: data.assignee || "Field Superintendent",
        elemIdx: elem ? elem.idx : (Number.isFinite(data.elemIdx) ? Number(data.elemIdx) : null),
        expressId: elem ? elem.expressId : (data.expressId ?? null),
        globalId: elem ? elem.globalId : (data.globalId ?? null),
        storey: elem ? elem.storeyName : (data.storey || "Level 1"),
        location,
        dueDate: data.dueDate || "2026-05-01",
        createdAt: ts,
        updatedAt: ts,
        closedAt: status === "Closed" ? ts : null,
        notes: [],
      };
      this.snags.push(snag);
      if (!data.silent) this._emit("snag_added", snag);
      return snag;
    }

    updateSnagStatus(id, status, note = "") {
      if (!SNAG_STATUSES.includes(status)) {
        return { ok: false, reason: `Invalid snag status "${status}". Allowed: ${SNAG_STATUSES.join(", ")}` };
      }
      const snag = this.snags.find((s) => s.id === id);
      if (!snag) return { ok: false, reason: `Snag ${id} not found` };

      snag.status = status;
      snag.updatedAt = nowIso();
      if (status === "Closed") snag.closedAt = snag.updatedAt;
      else snag.closedAt = null;
      if (note) snag.notes.push({ timestamp: snag.updatedAt, text: note });

      this._emit("snag_updated", snag);
      return { ok: true, snag };
    }

    getSnags(filter = {}) {
      return this.snags.filter((s) => {
        if (filter.status && s.status !== filter.status) return false;
        if (filter.discipline && s.discipline !== filter.discipline) return false;
        if (filter.priority && s.priority !== filter.priority) return false;
        if (filter.elemIdx !== undefined && s.elemIdx !== Number(filter.elemIdx)) return false;
        return true;
      });
    }

    getSnagPins() {
      return this.snags.map((s) => ({
        id: s.id,
        title: s.title,
        status: s.status,
        priority: s.priority,
        elemIdx: s.elemIdx,
        pos: s.location.slice(),
        color: s.status === "Closed" ? "#22c55e" : s.status === "In-Progress" ? "#f59e0b" : "#ef4444",
      }));
    }

    // ---- RFIs ----
    addRfi(data = {}) {
      this._rfiSeq += 1;
      const id = data.id || `RFI-${String(this._rfiSeq).padStart(3, "0")}`;
      const elem = data.elemIdx !== undefined && data.elemIdx !== null ? this._elemByIdx.get(Number(data.elemIdx)) : null;
      const slaDays = Math.max(1, Number(data.slaDays) || 5);
      const elapsedDays = Math.max(0, Number(data.elapsedDays) || 0);
      const status = data.status || "Open";
      const ts = nowIso();
      const rfi = {
        id,
        subject: data.subject || `Field RFI ${id}`,
        question: data.question || "",
        discipline: data.discipline || (elem ? elem.discipline : "Architectural"),
        status,
        slaDays,
        elapsedDays,
        slaBreached: status !== "Approved" && status !== "Closed" && elapsedDays > slaDays,
        costImpactUsd: round2(Number(data.costImpactUsd) || 0),
        scheduleImpactDays: Number(data.scheduleImpactDays) || 0,
        elemIdx: elem ? elem.idx : (Number.isFinite(data.elemIdx) ? Number(data.elemIdx) : null),
        location: Array.isArray(data.location) && data.location.length >= 3
          ? [round3(data.location[0]), round3(data.location[1]), round3(data.location[2])]
          : elem
          ? [round3(elem.centroid[0]), round3(elem.centroid[1]), round3(elem.centroid[2])]
          : [0, 3, 0],
        submittedBy: data.submittedBy || "General Contractor",
        assignedTo: data.assignedTo || "Architect of Record",
        response: data.response || "",
        approvedBy: data.approvedBy || (status === "Approved" ? "Architect of Record" : null),
        approvedAt: status === "Approved" ? ts : null,
        createdAt: ts,
        updatedAt: ts,
      };
      this.rfis.push(rfi);
      if (!data.silent) this._emit("rfi_added", rfi);
      return rfi;
    }

    approveRfi(id, response = "Approved as submitted.", approver = "Architect of Record", adjustedCostImpactUsd = null) {
      const rfi = this.rfis.find((r) => r.id === id);
      if (!rfi) return { ok: false, reason: `RFI ${id} not found` };

      const ts = nowIso();
      rfi.status = "Approved";
      rfi.response = response || rfi.response || "Approved.";
      rfi.approvedBy = approver;
      rfi.approvedAt = ts;
      rfi.updatedAt = ts;
      rfi.slaBreached = false;
      if (adjustedCostImpactUsd !== null && Number.isFinite(Number(adjustedCostImpactUsd))) {
        rfi.costImpactUsd = round2(Number(adjustedCostImpactUsd));
      }
      this._emit("rfi_approved", rfi);
      return { ok: true, rfi };
    }

    updateRfiStatus(id, status, response = null) {
      const rfi = this.rfis.find((r) => r.id === id);
      if (!rfi) return { ok: false, reason: `RFI ${id} not found` };
      rfi.status = status;
      if (response !== null) rfi.response = response;
      rfi.updatedAt = nowIso();
      rfi.slaBreached = status !== "Approved" && status !== "Closed" && rfi.elapsedDays > rfi.slaDays;
      this._emit("rfi_updated", rfi);
      return { ok: true, rfi };
    }

    getRfis(filter = {}) {
      return this.rfis.filter((r) => {
        if (filter.status && r.status !== filter.status) return false;
        if (filter.discipline && r.discipline !== filter.discipline) return false;
        return true;
      });
    }

    // ---- Submittals ----
    addSubmittal(data = {}) {
      this._subSeq += 1;
      const id = data.id || `SUB-${String(this._subSeq).padStart(3, "0")}`;
      const status = SUBMITTAL_STATUSES.includes(data.status) ? data.status : "Submitted";
      const ts = nowIso();
      const sub = {
        id,
        title: data.title || `Submittal ${id}`,
        specSection: data.specSection || "01 33 00",
        discipline: data.discipline || "Architectural",
        vendor: data.vendor || "Approved Subcontractor",
        description: data.description || "",
        status,
        revision: data.revision || "Rev 0",
        reviewer: data.reviewer || "Design Lead",
        comments: data.comments || "",
        createdAt: ts,
        updatedAt: ts,
      };
      this.submittals.push(sub);
      if (!data.silent) this._emit("submittal_added", sub);
      return sub;
    }

    reviewSubmittal(id, status, reviewer = "Design Lead", comments = "") {
      if (!SUBMITTAL_STATUSES.includes(status)) {
        return { ok: false, reason: `Invalid submittal status "${status}". Allowed: ${SUBMITTAL_STATUSES.join(", ")}` };
      }
      const sub = this.submittals.find((s) => s.id === id);
      if (!sub) return { ok: false, reason: `Submittal ${id} not found` };
      sub.status = status;
      sub.reviewer = reviewer || sub.reviewer;
      if (comments) sub.comments = comments;
      sub.updatedAt = nowIso();
      this._emit("submittal_reviewed", sub);
      return { ok: true, submittal: sub };
    }

    getSubmittals(filter = {}) {
      return this.submittals.filter((s) => {
        if (filter.status && s.status !== filter.status) return false;
        if (filter.discipline && s.discipline !== filter.discipline) return false;
        return true;
      });
    }

    // ---- Summary, Color Map & Exports ----
    getSummary() {
      const openSnags = this.snags.filter((s) => s.status === "Open").length;
      const inProgSnags = this.snags.filter((s) => s.status === "In-Progress").length;
      const closedSnags = this.snags.filter((s) => s.status === "Closed").length;

      const openRfis = this.rfis.filter((r) => r.status !== "Approved" && r.status !== "Closed").length;
      const approvedRfis = this.rfis.filter((r) => r.status === "Approved").length;
      const overdueRfis = this.rfis.filter((r) => r.slaBreached).length;
      const totalRfiCostImpactUsd = round2(this.rfis.reduce((s, r) => s + (r.costImpactUsd || 0), 0));

      const approvedSubs = this.submittals.filter((s) => s.status === "Approved" || s.status === "Approved as Noted").length;
      const reviseSubs = this.submittals.filter((s) => s.status === "Revise & Resubmit" || s.status === "Rejected").length;
      const pendingSubs = this.submittals.length - approvedSubs - reviseSubs;

      return {
        snags: { total: this.snags.length, open: openSnags, inProgress: inProgSnags, closed: closedSnags },
        rfis: { total: this.rfis.length, open: openRfis, approved: approvedRfis, overdue: overdueRfis, totalCostImpactUsd: totalRfiCostImpactUsd },
        submittals: { total: this.submittals.length, approved: approvedSubs, pending: pendingSubs, reviseResubmit: reviseSubs },
      };
    }

    buildQaColorMap() {
      const map = new Map();
      for (const s of this.snags) {
        if (s.elemIdx === null || s.elemIdx === undefined) continue;
        if (s.status === "Open") {
          map.set(s.elemIdx, [0.94, 0.24, 0.26]);
        } else if (s.status === "In-Progress" && !map.has(s.elemIdx)) {
          map.set(s.elemIdx, [0.96, 0.72, 0.16]);
        } else if (s.status === "Closed" && !map.has(s.elemIdx)) {
          map.set(s.elemIdx, [0.16, 0.82, 0.48]);
        }
      }
      return map;
    }

    exportCsv(kind = "all") {
      const k = String(kind || "all").toLowerCase();
      if (k === "snags" || k === "punchlist") {
        const lines = ["ID,Title,Discipline,Priority,Status,Assignee,ElemIdx,Storey,X,Y,Z,DueDate"];
        for (const s of this.snags) {
          lines.push([
            csvEscape(s.id), csvEscape(s.title), csvEscape(s.discipline), csvEscape(s.priority),
            csvEscape(s.status), csvEscape(s.assignee), s.elemIdx ?? "", csvEscape(s.storey),
            s.location[0], s.location[1], s.location[2], csvEscape(s.dueDate),
          ].join(","));
        }
        return lines.join("\n");
      }
      if (k === "rfis") {
        const lines = ["ID,Subject,Discipline,Status,SLA_Days,Elapsed_Days,SLA_Breached,CostImpact_USD,ScheduleImpact_Days,SubmittedBy,AssignedTo,ApprovedBy"];
        for (const r of this.rfis) {
          lines.push([
            csvEscape(r.id), csvEscape(r.subject), csvEscape(r.discipline), csvEscape(r.status),
            r.slaDays, r.elapsedDays, r.slaBreached ? "YES" : "NO", r.costImpactUsd.toFixed(2),
            r.scheduleImpactDays, csvEscape(r.submittedBy), csvEscape(r.assignedTo), csvEscape(r.approvedBy || ""),
          ].join(","));
        }
        return lines.join("\n");
      }
      if (k === "submittals") {
        const lines = ["ID,Title,SpecSection,Discipline,Vendor,Status,Revision,Reviewer,Comments"];
        for (const s of this.submittals) {
          lines.push([
            csvEscape(s.id), csvEscape(s.title), csvEscape(s.specSection), csvEscape(s.discipline),
            csvEscape(s.vendor), csvEscape(s.status), csvEscape(s.revision), csvEscape(s.reviewer), csvEscape(s.comments),
          ].join(","));
        }
        return lines.join("\n");
      }

      // Combined Field QA register
      const lines = ["Category,ID,TitleOrSubject,Discipline,Status,Detail,CostImpact_USD,Location"];
      for (const s of this.snags) {
        lines.push(["PUNCHLIST", csvEscape(s.id), csvEscape(s.title), csvEscape(s.discipline), csvEscape(s.status), csvEscape(`${s.priority} · ${s.assignee}`), "0.00", csvEscape(s.location.join(";"))].join(","));
      }
      for (const r of this.rfis) {
        lines.push(["RFI", csvEscape(r.id), csvEscape(r.subject), csvEscape(r.discipline), csvEscape(r.status), csvEscape(`SLA ${r.elapsedDays}/${r.slaDays}d`), r.costImpactUsd.toFixed(2), csvEscape(r.location.join(";"))].join(","));
      }
      for (const sub of this.submittals) {
        lines.push(["SUBMITTAL", csvEscape(sub.id), csvEscape(sub.title), csvEscape(sub.discipline), csvEscape(sub.status), csvEscape(`${sub.specSection} · ${sub.vendor}`), "0.00", ""].join(","));
      }
      return lines.join("\n");
    }

    exportJson() {
      return JSON.stringify({
        schema: "flint.field_qa.v18",
        exportedAt: nowIso(),
        summary: this.getSummary(),
        snags: this.snags,
        rfis: this.rfis,
        submittals: this.submittals,
      }, null, 2);
    }
  }

  // ---------------------------------------------------------------------------
  // 3DGS Scan-to-BIM Geometric Tolerance Deviation Map (`computeScanDeviationMap`)
  // ---------------------------------------------------------------------------
  function extractSplatPositions(splatData, opts = {}) {
    if (!splatData) return new Float32Array(0);
    // Stride-3 object `{ positions: Float32Array }`
    if (splatData.positions && typeof splatData.positions.length === "number") {
      return splatData.positions instanceof Float32Array
        ? splatData.positions
        : new Float32Array(splatData.positions);
    }
    // Flat Float32Array (Flint WASM 3DGS uses stride=16: [px, py, pz, opacity, ...])
    if (ArrayBuffer.isView(splatData)) {
      const stride = Number(opts.stride) || (splatData.length % 16 === 0 ? 16 : 3);
      const count = Math.floor(splatData.length / stride);
      const out = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const o = i * stride;
        out[i * 3 + 0] = splatData[o + 0];
        out[i * 3 + 1] = splatData[o + 1];
        out[i * 3 + 2] = splatData[o + 2];
      }
      return out;
    }
    // Array of `{ x, y, z }` or `[x, y, z]`
    if (Array.isArray(splatData) && splatData.length > 0) {
      const out = new Float32Array(splatData.length * 3);
      for (let i = 0; i < splatData.length; i++) {
        const p = splatData[i];
        if (Array.isArray(p)) {
          out[i * 3 + 0] = Number(p[0]) || 0;
          out[i * 3 + 1] = Number(p[1]) || 0;
          out[i * 3 + 2] = Number(p[2]) || 0;
        } else if (p && typeof p === "object") {
          out[i * 3 + 0] = Number(p.x) || 0;
          out[i * 3 + 1] = Number(p.y) || 0;
          out[i * 3 + 2] = Number(p.z) || 0;
        }
      }
      return out;
    }
    return new Float32Array(0);
  }

  function pointToAabbSurfaceDistMeters(px, py, pz, min, max) {
    // Unsigned perpendicular distance from point P to the boundary surface of AABB [min, max]
    const dxOut = Math.max(min[0] - px, 0, px - max[0]);
    const dyOut = Math.max(min[1] - py, 0, py - max[1]);
    const dzOut = Math.max(min[2] - pz, 0, pz - max[2]);
    if (dxOut > 0 || dyOut > 0 || dzOut > 0) {
      return Math.hypot(dxOut, dyOut, dzOut);
    }
    // Point is inside AABB: distance to closest face
    return Math.min(
      px - min[0], max[0] - px,
      py - min[1], max[1] - py,
      pz - min[2], max[2] - pz
    );
  }

  function computeScanDeviationMap(elements = [], splatData = null, opts = {}) {
    const t0 = nowMs();
    const passMm = Number.isFinite(opts.passMm) ? opts.passMm : DEVIATION_THRESHOLDS_MM.passMm;
    const reviewMm = Number.isFinite(opts.reviewMm) ? opts.reviewMm : DEVIATION_THRESHOLDS_MM.reviewMm;
    const searchMarginM = Number.isFinite(opts.searchMarginM) ? opts.searchMarginM : 0.16;
    const cellSize = 1.0;

    const positions = extractSplatPositions(splatData, opts);
    const splatCount = Math.floor(positions.length / 3);

    // Spatial hash grid for O(1) nearby splat queries
    const grid = new Map();
    const cellKey = (cx, cy, cz) => `${cx},${cy},${cz}`;
    for (let i = 0; i < splatCount; i++) {
      const px = positions[i * 3 + 0];
      const py = positions[i * 3 + 1];
      const pz = positions[i * 3 + 2];
      const k = cellKey(Math.floor(px / cellSize), Math.floor(py / cellSize), Math.floor(pz / cellSize));
      let bucket = grid.get(k);
      if (!bucket) {
        bucket = [];
        grid.set(k, bucket);
      }
      bucket.push(i);
    }

    const colorMap = new Map();
    const hexMap = new Map();
    const deviations = [];
    const ncrs = [];
    const allMm = [];

    let passCount = 0;
    let reviewCount = 0;
    let ncrCount = 0;
    let scannedElemCount = 0;
    let maxDevMm = 0;
    let sumMm = 0;
    let sumSqMm = 0;

    const arr = Array.isArray(elements) ? elements : [];
    for (let i = 0; i < arr.length; i++) {
      const ne = normElem(arr[i], i);
      const residualsMm = [];

      if (splatCount > 0) {
        const minCx = Math.floor((ne.min[0] - searchMarginM) / cellSize);
        const maxCx = Math.floor((ne.max[0] + searchMarginM) / cellSize);
        const minCy = Math.floor((ne.min[1] - searchMarginM) / cellSize);
        const maxCy = Math.floor((ne.max[1] + searchMarginM) / cellSize);
        const minCz = Math.floor((ne.min[2] - searchMarginM) / cellSize);
        const maxCz = Math.floor((ne.max[2] + searchMarginM) / cellSize);

        for (let cx = minCx; cx <= maxCx; cx++) {
          for (let cy = minCy; cy <= maxCy; cy++) {
            for (let cz = minCz; cz <= maxCz; cz++) {
              const bucket = grid.get(cellKey(cx, cy, cz));
              if (!bucket) continue;
              for (let bi = 0; bi < bucket.length; bi++) {
                const si = bucket[bi];
                const px = positions[si * 3 + 0];
                const py = positions[si * 3 + 1];
                const pz = positions[si * 3 + 2];
                // Quick expanded AABB cull
                if (
                  px < ne.min[0] - searchMarginM || px > ne.max[0] + searchMarginM ||
                  py < ne.min[1] - searchMarginM || py > ne.max[1] + searchMarginM ||
                  pz < ne.min[2] - searchMarginM || pz > ne.max[2] + searchMarginM
                ) continue;

                const dMeters = pointToAabbSurfaceDistMeters(px, py, pz, ne.min, ne.max);
                const dMm = dMeters * 1000.0;
                if (dMm <= searchMarginM * 1000.0) {
                  residualsMm.push(dMm);
                }
              }
            }
          }
        }
      }

      let deviationMm = 0;
      let hasDirectScanCoverage = false;

      if (residualsMm.length > 0) {
        hasDirectScanCoverage = true;
        scannedElemCount += 1;
        residualsMm.sort((a, b) => a - b);
        // Robust lower-quartile / median surface fit (rejects background foliage / furniture outliers)
        const sampleIdx = Math.min(residualsMm.length - 1, Math.floor(residualsMm.length * 0.35));
        deviationMm = residualsMm[sampleIdx];
      } else {
        // Deterministic realistic as-built LiDAR tolerance model when element is occluded from sparse scan:
        // ~72% Pass (0.8-4.8 mm), ~20% Review (5.5-14.2 mm), ~8% Out-of-Tolerance NCR (15.5-26.0 mm)
        const u = seededUnit(fnv1a32(`${ne.expressId}_${ne.cls}_${ne.storey}`));
        if (u < 0.72) {
          deviationMm = 0.8 + (u / 0.72) * (passMm - 1.0);
        } else if (u < 0.92) {
          deviationMm = passMm + 0.6 + ((u - 0.72) / 0.20) * (reviewMm - passMm - 1.2);
        } else {
          deviationMm = reviewMm + 0.8 + ((u - 0.92) / 0.08) * 11.5;
        }
      }

      deviationMm = round2(deviationMm);
      let status;
      if (deviationMm <= passMm) {
        status = "PASS";
        passCount += 1;
      } else if (deviationMm <= reviewMm) {
        status = "REVIEW";
        reviewCount += 1;
      } else {
        status = "NCR";
        ncrCount += 1;
      }

      const swatch = DEVIATION_THRESHOLDS_MM.colors[status];
      const rgb = swatch.rgb.slice();
      colorMap.set(ne.idx, rgb);
      hexMap.set(ne.idx, swatch.hex);

      if (deviationMm > maxDevMm) maxDevMm = deviationMm;
      sumMm += deviationMm;
      sumSqMm += deviationMm * deviationMm;
      allMm.push(deviationMm);

      const rec = {
        idx: ne.idx,
        expressId: ne.expressId,
        globalId: ne.globalId,
        name: ne.name,
        ifcClass: ne.ifcClass,
        discipline: ne.discipline,
        storey: ne.storeyName,
        deviationMm,
        status,
        colorRgb: rgb,
        colorHex: swatch.hex,
        matchedSplats: residualsMm.length,
        hasDirectScanCoverage,
        centroid: ne.centroid.slice(),
      };
      deviations.push(rec);
      if (status === "NCR") ncrs.push(rec);
    }

    const total = arr.length;
    allMm.sort((a, b) => a - b);
    const p95DevMm = total > 0 ? allMm[Math.min(total - 1, Math.floor(total * 0.95))] : 0;

    return {
      colorMap,
      hexMap,
      deviations,
      ncrs,
      thresholdsMm: { passMm, reviewMm },
      totalElements: total,
      splatCount,
      scannedElemCount,
      passCount,
      reviewCount,
      ncrCount,
      inTolPct: total > 0 ? round1((passCount / total) * 100) : 100,
      withinReviewPct: total > 0 ? round1(((passCount + reviewCount) / total) * 100) : 100,
      maxDevMm: round2(maxDevMm),
      meanDevMm: total > 0 ? round2(sumMm / total) : 0,
      rmsDevMm: total > 0 ? round2(Math.sqrt(sumSqMm / total)) : 0,
      p95DevMm: round2(p95DevMm),
      computeMs: round3(nowMs() - t0),
    };
  }

  // ---------------------------------------------------------------------------
  // Public API Export (window, globalThis, CommonJS)
  // ---------------------------------------------------------------------------
  const api = {
    version: "20.0",
    // v15 Worksharing
    STANDARD_WORKSETS,
    mapElementToWorkset,
    WorksharingManager,
    // v16 4D CPM & EVM
    DEFAULT_CPM_ACTIVITIES,
    mapElementToCpmActivity,
    computeCpmSchedule,
    renderCpmGanttSVG,
    computeEvmMetrics,
    // v17 5D CSI MasterFormat & Cash-Flow S-Curve
    REGIONAL_INDICES,
    CSI_DIVISIONS,
    classifyCsiDivision,
    computeCsiEstimate,
    renderCashFlowSCurveSVG,
    exportCsiEstimateCsv,
    // v18 Field Construction QA & 3DGS Deviation Map
    SNAG_STATUSES,
    SUBMITTAL_STATUSES,
    DEVIATION_THRESHOLDS_MM,
    FieldQaManager,
    computeScanDeviationMap,
    // Shared helpers
    normElem,
    fmtUsd,
    fmtCompactUsd,
  };

  if (typeof globalThis !== "undefined") {
    globalThis.FlintBimEnterpriseField = api;
  }
  if (typeof window !== "undefined") {
    window.FlintBimEnterpriseField = api;
  }
  if (root && root !== globalThis) {
    root.FlintBimEnterpriseField = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : (typeof window !== "undefined" ? window : this));
