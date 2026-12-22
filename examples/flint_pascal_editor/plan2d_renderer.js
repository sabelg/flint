// Flint Pascal Architectural 2D Floor Plan Drafting Canvas (Synced Live with Mojo WASM & WebGPU 3D)
// Renders crisp blueprint drafting grids, room zone tints, solid architectural wall poché,
// CAD door swing arcs, triple-line window glazing symbols, interior furniture symbols, and m² pills.

export class FlintPlan2DRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.theme = "studio"; // "studio" (white drafting paper) | "dark" (CAD blueprint)
    this.panX = 0;         // world X at center
    this.panZ = 0;         // world Z at center
    this.scale = 34;       // pixels per meter
    this.previewWall = null;
  }

  fitBounds(nodes) {
    let minX = 1e9, maxX = -1e9, minZ = 1e9, maxZ = -1e9;
    let count = 0;
    for (const n of nodes) {
      if (!n.alive || n.kind === "scan" || n.kind === "tree") continue;
      const hx = Math.max(n.sx, n.sz) * 0.55;
      minX = Math.min(minX, n.x - hx); maxX = Math.max(maxX, n.x + hx);
      minZ = Math.min(minZ, n.z - hx); maxZ = Math.max(maxZ, n.z + hx);
      count++;
    }
    if (count === 0) return;
    this.panX = (minX + maxX) * 0.5;
    this.panZ = (minZ + maxZ) * 0.5;
    const spanX = Math.max(maxX - minX + 3.2, 6);
    const spanZ = Math.max(maxZ - minZ + 3.2, 6);
    const cw = Math.max(200, this.canvas.clientWidth);
    const ch = Math.max(200, this.canvas.clientHeight);
    this.scale = Math.max(14, Math.min(68, Math.min(cw / spanX, ch / spanZ)));
  }

  worldToScreen(wx, wz) {
    const cw = this.canvas.clientWidth || 1;
    const ch = this.canvas.clientHeight || 1;
    return [
      cw * 0.5 + (wx - this.panX) * this.scale,
      ch * 0.5 + (wz - this.panZ) * this.scale,
    ];
  }

  screenToWorld(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    return [
      this.panX + (sx - rect.width * 0.5) / this.scale,
      this.panZ + (sy - rect.height * 0.5) / this.scale,
    ];
  }

  render(nodes, rooms, selectedId, renderMode = 0, showScan = false, scanXyz = null, scanCount = 0) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.max(1, this.canvas.clientWidth);
    const ch = Math.max(1, this.canvas.clientHeight);
    const pw = Math.floor(cw * dpr), ph = Math.floor(ch * dpr);
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw; this.canvas.height = ph;
    }

    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);

    const isLight = this.theme === "studio";
    ctx.fillStyle = isLight ? "#f8fafc" : "#0b111c";
    ctx.fillRect(0, 0, cw, ch);

    // 1. Crisp architectural drafting grid (0.5m minor, 1.0m major)
    const minWX = Math.floor(this.panX - cw / (2 * this.scale)) - 1;
    const maxWX = Math.ceil(this.panX + cw / (2 * this.scale)) + 1;
    const minWZ = Math.floor(this.panZ - ch / (2 * this.scale)) - 1;
    const maxWZ = Math.ceil(this.panZ + ch / (2 * this.scale)) + 1;

    ctx.lineWidth = 1;
    for (let x = minWX; x <= maxWX; x += 0.5) {
      const major = Math.abs(x - Math.round(x)) < 1e-4;
      const [px] = this.worldToScreen(x, 0);
      ctx.strokeStyle = isLight
        ? (major ? "rgba(148,163,184,0.28)" : "rgba(148,163,184,0.12)")
        : (major ? "rgba(56,189,248,0.14)" : "rgba(56,189,248,0.05)");
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, ch); ctx.stroke();
    }
    for (let z = minWZ; z <= maxWZ; z += 0.5) {
      const major = Math.abs(z - Math.round(z)) < 1e-4;
      const [, py] = this.worldToScreen(0, z);
      ctx.strokeStyle = isLight
        ? (major ? "rgba(148,163,184,0.28)" : "rgba(148,163,184,0.12)")
        : (major ? "rgba(56,189,248,0.14)" : "rgba(56,189,248,0.05)");
      ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(cw, py); ctx.stroke();
    }

    const active = nodes.filter((n) => n.alive);
    const provColor = (p) =>
      p === "measured" ? "#06b6d4" : p === "inferred" ? "#f59e0b" : p === "proposed" ? "#10b981" : "#a855f7";

    // Helper: draw oriented rect in world coordinates
    const drawRect = (n, fill, stroke = null, lw = 1) => {
      const [sx, sy] = this.worldToScreen(n.x, n.z);
      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(n.yaw);
      const w = n.sx * this.scale, h = n.sz * this.scale;
      if (fill) { ctx.fillStyle = fill; ctx.fillRect(-w * 0.5, -h * 0.5, w, h); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.strokeRect(-w * 0.5, -h * 0.5, w, h); }
      ctx.restore();
    };

    // 2. Optional Lakeside Water Backdrop + Foundation Slab & Floor Finish Zones
    if (this.hasLake) {
      const [, ly] = this.worldToScreen(0, 2.7);
      ctx.fillStyle = isLight ? "rgba(14,116,144,0.16)" : "rgba(14,165,233,0.16)";
      ctx.fillRect(0, ly, cw, Math.max(0, ch - ly));
      ctx.strokeStyle = isLight ? "rgba(14,116,144,0.45)" : "rgba(56,189,248,0.45)";
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(0, ly); ctx.lineTo(cw, ly); ctx.stroke();
    }
    for (const n of active) {
      if (n.kind === "slab") {
        drawRect(n, isLight ? "#e2e8f0" : "#1e293b", isLight ? "#94a3b8" : "#334155", 1);
      } else if (n.kind === "deck") {
        drawRect(n, isLight ? "#e5d5c0" : "#44382c", isLight ? "#a68b6c" : "#78624c", 1.2);
      }
    }
    for (const n of active) {
      if (n.kind === "floor_wood") {
        drawRect(n, isLight ? "#f4ead5" : "rgba(180,145,95,0.22)", isLight ? "#e2d4b7" : "#475569", 1);
      } else if (n.kind === "floor_tile") {
        drawRect(n, isLight ? "#e4edf5" : "rgba(90,140,180,0.22)", isLight ? "#cbd5e1" : "#475569", 1);
      }
    }

    // 3. Optional Measured Scan Cloud Projection in 2D
    if (showScan && scanXyz && scanCount > 0) {
      ctx.fillStyle = isLight ? "rgba(6,182,212,0.45)" : "rgba(56,189,248,0.55)";
      const step = Math.max(1, Math.floor(scanCount / 1800));
      for (let i = 0; i < scanCount; i += step) {
        const y = scanXyz[i * 3 + 1];
        if (y < 0.25 || y > 2.6) continue;
        const [px, py] = this.worldToScreen(scanXyz[i * 3], scanXyz[i * 3 + 2]);
        ctx.fillRect(px - 1, py - 1, 2.2, 2.2);
      }
    }

    // 4. Furniture, Stairs, MEP & Landscape Footprints
    for (const n of active) {
      const isSel = n.id === selectedId;
      const stroke = isSel ? "#0284c7" : (isLight ? "#64748b" : "#94a3b8");
      if (n.kind === "bed") {
        const [sx, sy] = this.worldToScreen(n.x, n.z);
        ctx.save(); ctx.translate(sx, sy); ctx.rotate(n.yaw);
        const w = n.sx * this.scale, h = n.sz * this.scale;
        ctx.fillStyle = isLight ? "#fef9c3" : "#334155";
        ctx.strokeStyle = stroke; ctx.lineWidth = isSel ? 2 : 1;
        ctx.fillRect(-w * 0.5, -h * 0.5, w, h); ctx.strokeRect(-w * 0.5, -h * 0.5, w, h);
        // Pillows
        ctx.fillStyle = isLight ? "#ffffff" : "#475569";
        ctx.fillRect(-w * 0.44, -h * 0.42, w * 0.22, h * 0.36); ctx.strokeRect(-w * 0.44, -h * 0.42, w * 0.22, h * 0.36);
        ctx.fillRect(-w * 0.44, h * 0.06, w * 0.22, h * 0.36); ctx.strokeRect(-w * 0.44, h * 0.06, w * 0.22, h * 0.36);
        // Duvet line
        ctx.beginPath(); ctx.moveTo(-w * 0.14, -h * 0.5); ctx.lineTo(-w * 0.14, h * 0.5); ctx.stroke();
        ctx.restore();
      } else if (n.kind === "sofa") {
        const [sx, sy] = this.worldToScreen(n.x, n.z);
        ctx.save(); ctx.translate(sx, sy); ctx.rotate(n.yaw);
        const w = n.sx * this.scale, h = n.sz * this.scale;
        ctx.fillStyle = isLight ? "#ede3cf" : "#334155";
        ctx.strokeStyle = stroke; ctx.lineWidth = isSel ? 2 : 1;
        ctx.fillRect(-w * 0.5, -h * 0.5, w, h); ctx.strokeRect(-w * 0.5, -h * 0.5, w, h);
        ctx.strokeRect(-w * 0.5, -h * 0.5, w, h * 0.28);
        ctx.restore();
      } else if (n.kind === "table" || n.kind === "counter") {
        drawRect(n, isLight ? "#f1e6d2" : "#334155", stroke, isSel ? 2 : 1);
      } else if (n.kind === "bath") {
        const [sx, sy] = this.worldToScreen(n.x, n.z);
        ctx.save(); ctx.translate(sx, sy); ctx.rotate(n.yaw);
        const w = n.sx * this.scale, h = n.sz * this.scale;
        ctx.fillStyle = isLight ? "#ffffff" : "#1e293b";
        ctx.strokeStyle = stroke; ctx.lineWidth = isSel ? 2 : 1.2;
        ctx.fillRect(-w * 0.5, -h * 0.5, w, h); ctx.strokeRect(-w * 0.5, -h * 0.5, w, h);
        ctx.beginPath(); ctx.ellipse(0, 0, w * 0.38, h * 0.34, 0, 0, Math.PI * 2);
        ctx.fillStyle = isLight ? "#dbeafe" : "#0ea5e9"; ctx.fill(); ctx.stroke();
        ctx.restore();
      } else if (n.kind === "stair") {
        const [sx, sy] = this.worldToScreen(n.x, n.z);
        ctx.save(); ctx.translate(sx, sy); ctx.rotate(n.yaw);
        const w = n.sx * this.scale, h = n.sz * this.scale;
        ctx.fillStyle = isLight ? "#f5e6cc" : "#334155";
        ctx.strokeStyle = stroke; ctx.lineWidth = 1.2;
        ctx.fillRect(-w * 0.5, -h * 0.5, w, h); ctx.strokeRect(-w * 0.5, -h * 0.5, w, h);
        const steps = 10;
        for (let k = 1; k < steps; k++) {
          const x = -w * 0.5 + (k / steps) * w;
          ctx.beginPath(); ctx.moveTo(x, -h * 0.5); ctx.lineTo(x, h * 0.5); ctx.stroke();
        }
        // Up arrow
        ctx.beginPath(); ctx.moveTo(-w * 0.35, 0); ctx.lineTo(w * 0.35, 0);
        ctx.lineTo(w * 0.22, -h * 0.16); ctx.moveTo(w * 0.35, 0); ctx.lineTo(w * 0.22, h * 0.16); ctx.stroke();
        ctx.restore();
      } else if (n.kind === "duct_segment" || n.kind === "pipe_segment") {
        const c = n.kind === "duct_segment" ? "rgba(56,189,248,0.55)" : "rgba(249,115,22,0.65)";
        drawRect(n, c, isSel ? "#eab308" : c, 1.5);
      } else if (n.kind === "tree" || n.kind === "birch") {
        const [sx, sy] = this.worldToScreen(n.x, n.z);
        const r = Math.max(n.sx, n.sz) * 0.48 * this.scale;
        ctx.beginPath(); ctx.arc(sx, sy, r, 0, Math.PI * 2);
        const isBirch = n.kind === "birch";
        ctx.fillStyle = isBirch
          ? (isLight ? "rgba(217,158,42,0.24)" : "rgba(245,158,11,0.20)")
          : (isLight ? "rgba(74,138,72,0.22)" : "rgba(52,211,153,0.18)");
        ctx.fill();
        ctx.strokeStyle = isBirch
          ? (isLight ? "rgba(180,120,25,0.58)" : "rgba(251,191,36,0.55)")
          : (isLight ? "rgba(52,110,50,0.55)" : "rgba(52,211,153,0.5)");
        ctx.lineWidth = 1.2; ctx.stroke();
        ctx.beginPath(); ctx.arc(sx, sy, 2.5, 0, Math.PI * 2); ctx.fillStyle = isBirch ? "#d4d4d8" : "#5c4033"; ctx.fill();
      } else if (n.kind === "boulder") {
        const [sx, sy] = this.worldToScreen(n.x, n.z);
        const rx = n.sx * 0.48 * this.scale, ry = n.sz * 0.48 * this.scale;
        ctx.beginPath(); ctx.ellipse(sx, sy, rx, ry, n.yaw, 0, Math.PI * 2);
        ctx.fillStyle = isLight ? "#94a3b8" : "#475569"; ctx.fill();
        ctx.strokeStyle = isLight ? "#475569" : "#94a3b8"; ctx.lineWidth = 1; ctx.stroke();
      } else if (n.kind === "stove") {
        drawRect(n, "#334155", "#0f172a", 1.2);
      } else if (n.kind === "canopy") {
        drawRect(n, isLight ? "rgba(34,84,61,0.18)" : "rgba(52,211,153,0.18)", "#22543d", 1);
      }
    }

    // 5. Architectural Wall Poché (solid dark cut walls, colored by provenance in Provenance mode)
    for (const n of active) {
      if (n.kind !== "wall" && n.kind !== "column") continue;
      const isSel = n.id === selectedId;
      let fill = isLight ? "#2c3440" : "#cbd5e1";
      if (renderMode === 1) fill = provColor(n.provenance);
      if (isSel) fill = "#0284c7";
      drawRect(n, fill, isLight ? "#0f172a" : "#f8fafc", isSel ? 2.2 : 1);
    }

    // 6. Architectural CAD Openings (clear wall poché + draw door swing arcs & window glazing breaks!)
    for (const n of active) {
      if (n.kind !== "door" && n.kind !== "window") continue;
      const [sx, sy] = this.worldToScreen(n.x, n.z);
      const isSel = n.id === selectedId;
      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(n.yaw);
      const w = n.sx * this.scale;
      const th = Math.max(n.sz * this.scale + 2, 7);
      // Erase wall cut cleanly behind opening
      ctx.fillStyle = isLight ? "#f8fafc" : "#0b111c";
      ctx.fillRect(-w * 0.5, -th * 0.5, w, th);

      if (n.kind === "window") {
        // Architectural triple-line window glazing symbol
        ctx.strokeStyle = isSel ? "#0284c7" : (isLight ? "#0284c7" : "#38bdf8");
        ctx.lineWidth = isSel ? 2.2 : 1.4;
        ctx.strokeRect(-w * 0.5, -th * 0.42, w, th * 0.84);
        ctx.beginPath(); ctx.moveTo(-w * 0.5, 0); ctx.lineTo(w * 0.5, 0); ctx.stroke();
      } else {
        // Architectural 90-degree door swing arc + leaf
        ctx.strokeStyle = isSel ? "#0284c7" : (isLight ? "#334155" : "#e2e8f0");
        ctx.lineWidth = isSel ? 2.2 : 1.5;
        ctx.beginPath();
        ctx.moveTo(-w * 0.5, 0);
        ctx.lineTo(-w * 0.5, w);
        ctx.stroke();
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.arc(-w * 0.5, 0, w, 0, Math.PI * 0.5);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();
    }

    // 7. Interactive Wall Draw Preview in 2D
    if (this.previewWall) {
      const [x0, y0] = this.worldToScreen(this.previewWall[0][0], this.previewWall[0][1]);
      const [x1, y1] = this.worldToScreen(this.previewWall[1][0], this.previewWall[1][1]);
      ctx.strokeStyle = "#10b981"; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      const len = Math.hypot(this.previewWall[1][0] - this.previewWall[0][0], this.previewWall[1][1] - this.previewWall[0][1]);
      ctx.fillStyle = "#0f172a"; ctx.fillRect((x0 + x1) * 0.5 - 26, (y0 + y1) * 0.5 - 22, 52, 18);
      ctx.fillStyle = "#34d399"; ctx.font = "600 11px Inter, system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText(`${len.toFixed(2)} m`, (x0 + x1) * 0.5, (y0 + y1) * 0.5 - 9);
    }

    // 8. Floating Pascal-Style Dark Room Area Pills (`Main bedroom 15.8 m²`)
    ctx.font = "600 10.5px Inter, system-ui, sans-serif";
    ctx.textBaseline = "middle";
    for (const r of rooms) {
      const [rx, ry] = this.worldToScreen(r.x, r.z);
      const label = `${r.name}  ${r.area_m2.toFixed(1)} m²`;
      const tw = ctx.measureText(label).width;
      const pwPill = tw + 22, phPill = 21;
      ctx.fillStyle = "rgba(24, 28, 36, 0.88)";
      ctx.beginPath();
      ctx.roundRect(rx - pwPill * 0.5, ry - phPill * 0.5, pwPill, phPill, 5);
      ctx.fill();
      // Zone color dot
      ctx.fillStyle = r.color || "#38bdf8";
      ctx.beginPath(); ctx.arc(rx - pwPill * 0.5 + 9, ry, 3, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#f8fafc";
      ctx.textAlign = "left";
      ctx.fillText(label, rx - pwPill * 0.5 + 16, ry + 0.5);
    }

    ctx.restore();
  }
}
