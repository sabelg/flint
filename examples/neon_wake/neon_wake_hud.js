// Flint Neon Wake — Tactical Fighter HUD + Circular Minimap + WebAudio Synth
// Reads zero-copy telemetry & radar buffers directly from Pure-Mojo `neon_wake.wasm` memory!

export const PILOT_ROSTER = Object.freeze([
  { callsign: "FLINT-1", color: [0.10, 0.92, 1.00], hex: "#19ebff" },
  { callsign: "VECTOR",  color: [1.00, 0.50, 0.08], hex: "#ff8014" },
  { callsign: "ORBIT",   color: [0.68, 0.26, 1.00], hex: "#ad42ff" },
  { callsign: "KITE",    color: [0.16, 1.00, 0.48], hex: "#29ff7a" },
  { callsign: "AXIOM",   color: [1.00, 0.16, 0.58], hex: "#ff2994" },
  { callsign: "ECHO",    color: [1.00, 0.86, 0.16], hex: "#ffdb29" },
  { callsign: "VEGA",    color: [0.18, 0.65, 1.00], hex: "#2ea6ff" },
  { callsign: "NOVA",    color: [1.00, 0.24, 0.22], hex: "#ff3d38" },
  { callsign: "PULSE",   color: [0.42, 1.00, 0.92], hex: "#6bffe8" },
  { callsign: "APEX",    color: [0.94, 0.34, 1.00], hex: "#f057ff" },
  { callsign: "LYRA",    color: [0.76, 1.00, 0.18], hex: "#c2ff2e" },
  { callsign: "ZERO",    color: [1.00, 0.68, 0.32], hex: "#ffad52" },
]);

function projectPoint(vp, x, y, z, width, height) {
  const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
  const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
  const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
  const inFront = cw > 0.2;
  const invW = 1.0 / (Math.abs(cw) > 1e-4 ? cw : 1e-4);
  const ndcX = cx * invW;
  const ndcY = cy * invW;
  return {
    x: (ndcX * 0.5 + 0.5) * width,
    y: (0.5 - ndcY * 0.5) * height,
    inFront,
    onScreen: inFront && Math.abs(ndcX) <= 0.96 && Math.abs(ndcY) <= 0.94,
  };
}

export class NeonWakeAudio {
  constructor() {
    this.ctx = null;
    this.muted = false;
    this.started = false;
    this.engineOsc = null;
    this.engineSub = null;
    this.engineGain = null;
  }

  unlock() {
    if (this.started || typeof AudioContext === "undefined") return;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      const osc1 = this.ctx.createOscillator();
      const osc2 = this.ctx.createOscillator();
      const filter = this.ctx.createBiquadFilter();
      const gain = this.ctx.createGain();
      osc1.type = "sawtooth";
      osc2.type = "triangle";
      osc1.frequency.value = 68;
      osc2.frequency.value = 136;
      filter.type = "lowpass";
      filter.frequency.value = 320;
      gain.gain.value = 0.0;
      osc1.connect(filter);
      osc2.connect(filter);
      filter.connect(gain);
      gain.connect(this.ctx.destination);
      osc1.start();
      osc2.start();
      this.engineOsc = osc1;
      this.engineSub = osc2;
      this.engineFilter = filter;
      this.engineGain = gain;
      this.started = true;
    } catch {
      // Headless environment
    }
  }

  updateEngine(speedRatio, boosting, alive) {
    if (!this.started || !this.ctx) return;
    const now = this.ctx.currentTime;
    const targetGain = (this.muted || !alive) ? 0.0 : (boosting ? 0.055 : 0.032);
    const freq = 58 + speedRatio * 55 + (boosting ? 34 : 0);
    this.engineGain.gain.setTargetAtTime(targetGain, now, 0.08);
    this.engineOsc.frequency.setTargetAtTime(freq, now, 0.06);
    this.engineSub.frequency.setTargetAtTime(freq * 2.01, now, 0.06);
    this.engineFilter.frequency.setTargetAtTime(boosting ? 680 : 320, now, 0.08);
  }

  playShield() {
    if (!this.started || this.muted || !this.ctx) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(340, now);
    osc.frequency.exponentialRampToValueAtTime(880, now + 0.16);
    osc.frequency.exponentialRampToValueAtTime(520, now + 0.45);
    g.gain.setValueAtTime(0.08, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.48);
    osc.connect(g); g.connect(this.ctx.destination);
    osc.start(now); osc.stop(now + 0.5);
  }

  playKill(isLocalKill) {
    if (!this.started || this.muted || !this.ctx) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = isLocalKill ? "triangle" : "sawtooth";
    osc.frequency.setValueAtTime(isLocalKill ? 520 : 180, now);
    osc.frequency.exponentialRampToValueAtTime(isLocalKill ? 1040 : 42, now + 0.28);
    g.gain.setValueAtTime(isLocalKill ? 0.10 : 0.07, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.30);
    osc.connect(g); g.connect(this.ctx.destination);
    osc.start(now); osc.stop(now + 0.32);
  }
}

export class NeonWakeHUD {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d", { willReadFrequently: true });
    this.width = 1280;
    this.height = 720;
    this.dpr = 1;
    this.flashAlpha = 0;
    this.flashColor = "#ff3b5c";
    this.bannerText = "";
    this.bannerTimer = 0;
  }

  resize(width, height, dpr = 1) {
    this.width = width;
    this.height = height;
    this.dpr = Math.min(2, dpr || 1);
    const pw = Math.round(width * this.dpr);
    const ph = Math.round(height * this.dpr);
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }
  }

  triggerFlash(color, text = "") {
    this.flashColor = color;
    this.flashAlpha = 0.36;
    if (text) {
      this.bannerText = text;
      this.bannerTimer = 1.8;
    }
  }

  render(wasmViews, viewProj, telemetry, dt) {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const ph = wasmViews.pilotHud;
    const p0 = {
      alive: ph[0] > 0.5,
      x: ph[1], y: ph[2], z: ph[3],
      yaw: ph[4], pitch: ph[5], roll: ph[6],
      kmh: Math.round(ph[7]),
      hull: ph[8], energy: ph[9],
      boosting: ph[10] > 0.5,
      shieldTimer: ph[11],
      kills: Math.round(ph[12]),
      deaths: Math.round(ph[13]),
      nearHazardDist: ph[14],
      respawnTimer: ph[15],
    };

    if (this.flashAlpha > 0) {
      ctx.fillStyle = this.flashColor;
      ctx.globalAlpha = this.flashAlpha;
      ctx.fillRect(0, 0, w, h);
      ctx.globalAlpha = 1;
      this.flashAlpha = Math.max(0, this.flashAlpha - dt * 1.4);
    }

    this._drawVignette(ctx, w, h, p0);
    this._drawRivalBrackets(ctx, wasmViews, p0, viewProj, w, h);
    this._drawCompass(ctx, w, p0);
    this._drawCenterReticle(ctx, w, h, p0);
    this._drawFlightGauges(ctx, w, h, p0);
    this._drawTopRightFeed(ctx, w, wasmViews, p0, telemetry);
    this._drawBottomCluster(ctx, w, h, wasmViews, p0);

    if (!p0.alive) {
      ctx.textAlign = "center";
      ctx.font = "700 22px 'JetBrains Mono', 'Fira Code', monospace";
      ctx.fillStyle = "#ff4d6d";
      ctx.shadowColor = "rgba(255,77,109,0.8)";
      ctx.shadowBlur = 16;
      ctx.fillText("WAKE IMPACT — HULL BREACHED", w * 0.5, h * 0.42);
      ctx.font = "600 13px 'JetBrains Mono', monospace";
      ctx.fillStyle = "#c8f6ff";
      ctx.shadowBlur = 6;
      ctx.fillText(`REDEPLOYING IN ${Math.max(0, p0.respawnTimer).toFixed(1)}S`, w * 0.5, h * 0.42 + 26);
      ctx.shadowBlur = 0;
    } else if (this.bannerTimer > 0) {
      this.bannerTimer = Math.max(0, this.bannerTimer - dt);
      ctx.textAlign = "center";
      ctx.globalAlpha = Math.min(1, this.bannerTimer * 1.6);
      ctx.font = "700 16px 'JetBrains Mono', monospace";
      ctx.fillStyle = "#3bf5ff";
      ctx.shadowColor = "rgba(59,245,255,0.85)";
      ctx.shadowBlur = 12;
      ctx.fillText(this.bannerText, w * 0.5, h * 0.25);
      ctx.shadowBlur = 0;
      ctx.globalAlpha = 1;
    }

    ctx.restore();
  }

  _drawVignette(ctx, w, h, p0) {
    const vGrad = ctx.createRadialGradient(w * 0.5, h * 0.5, h * 0.34, w * 0.5, h * 0.5, h * 0.85);
    vGrad.addColorStop(0, "rgba(0, 0, 0, 0)");
    vGrad.addColorStop(1, "rgba(1, 10, 16, 0.44)");
    ctx.fillStyle = vGrad;
    ctx.fillRect(0, 0, w, h);

    if (p0.boosting && p0.alive) {
      const t = performance.now() * 0.008;
      ctx.save();
      ctx.strokeStyle = "rgba(110, 245, 255, 0.22)";
      ctx.lineWidth = 1.1;
      for (let i = 0; i < 22; i++) {
        const a = (i / 22) * Math.PI * 2 + Math.sin(i * 3.7) * 0.08;
        const phase = (t + i * 0.37) % 1.0;
        const r0 = Math.min(w, h) * (0.42 + phase * 0.16);
        const r1 = r0 + 48 + phase * 64;
        ctx.beginPath();
        ctx.moveTo(w * 0.5 + Math.cos(a) * r0, h * 0.5 + Math.sin(a) * r0);
        ctx.lineTo(w * 0.5 + Math.cos(a) * r1, h * 0.5 + Math.sin(a) * r1);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  _drawCompass(ctx, w, p0) {
    const cx = w * 0.5;
    const y = 26;
    const tapeW = 260;
    let deg = ((-p0.yaw * 180) / Math.PI + 360) % 360;
    if (deg < 0) deg += 360;

    ctx.save();
    ctx.beginPath();
    ctx.rect(cx - tapeW * 0.5, y - 14, tapeW, 30);
    ctx.clip();

    const pxPerDeg = 2.6;
    const cardinals = { 0: "N", 45: "NE", 90: "E", 135: "SE", 180: "S", 225: "SW", 270: "W", 315: "NW" };
    const startDeg = Math.floor(deg - 60);
    const endDeg = Math.ceil(deg + 60);

    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    for (let d = startDeg; d <= endDeg; d++) {
      if (d % 5 !== 0) continue;
      const wrapped = ((d % 360) + 360) % 360;
      const x = cx + (d - deg) * pxPerDeg;
      const isMajor = wrapped % 15 === 0;
      ctx.strokeStyle = isMajor ? "rgba(130, 238, 255, 0.75)" : "rgba(130, 238, 255, 0.32)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, y + (isMajor ? -2 : 2));
      ctx.lineTo(x, y + 7);
      ctx.stroke();
      if (cardinals[wrapped]) {
        ctx.fillStyle = wrapped % 90 === 0 ? "#5ff7ff" : "rgba(180, 244, 255, 0.72)";
        ctx.fillText(cardinals[wrapped], x, y - 5);
      }
    }
    ctx.restore();

    const hdgStr = String(Math.round(deg) % 360).padStart(3, "0");
    ctx.fillStyle = "rgba(4, 18, 28, 0.78)";
    ctx.strokeStyle = "rgba(62, 235, 255, 0.65)";
    ctx.lineWidth = 1;
    ctx.fillRect(cx - 22, y + 11, 44, 18);
    ctx.strokeRect(cx - 22, y + 11, 44, 18);
    ctx.fillStyle = "#e6fcff";
    ctx.font = "700 11px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.fillText(hdgStr, cx, y + 24);

    ctx.fillStyle = "#3bf5ff";
    ctx.beginPath();
    ctx.moveTo(cx, y + 10);
    ctx.lineTo(cx - 4, y + 5);
    ctx.lineTo(cx + 4, y + 5);
    ctx.closePath();
    ctx.fill();
  }

  _drawCenterReticle(ctx, w, h, p0) {
    const cx = w * 0.5;
    const cy = h * 0.5;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-p0.roll * 0.55);
    ctx.strokeStyle = "rgba(85, 240, 255, 0.42)";
    ctx.lineWidth = 1.25;
    const pitchY = p0.pitch * 95;
    ctx.beginPath();
    ctx.moveTo(-64, pitchY); ctx.lineTo(-28, pitchY);
    ctx.moveTo(28, pitchY); ctx.lineTo(64, pitchY);
    ctx.moveTo(-28, pitchY); ctx.lineTo(-28, pitchY + 6);
    ctx.moveTo(28, pitchY); ctx.lineTo(28, pitchY + 6);
    ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = "rgba(185, 248, 255, 0.72)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.arc(cx, cy, 16, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = "rgba(120, 242, 255, 0.55)";
    ctx.beginPath();
    ctx.moveTo(cx - 26, cy); ctx.lineTo(cx - 19, cy);
    ctx.moveTo(cx + 19, cy); ctx.lineTo(cx + 26, cy);
    ctx.moveTo(cx, cy - 26); ctx.lineTo(cx, cy - 19);
    ctx.moveTo(cx, cy + 19); ctx.lineTo(cx, cy + 26);
    ctx.stroke();

    ctx.fillStyle = "#e6ffff";
    ctx.shadowColor = "rgba(95, 248, 255, 0.9)";
    ctx.shadowBlur = 10;
    ctx.beginPath();
    ctx.arc(cx, cy, 2.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;

    if (p0.shieldTimer > 0 && p0.alive) {
      const sy = cy - 48;
      ctx.font = "700 11px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = "#ff5b57";
      ctx.shadowColor = "rgba(255, 72, 66, 0.65)";
      ctx.shadowBlur = 8;
      ctx.fillText(`SHIELD  ${p0.shieldTimer.toFixed(1)} s`, cx, sy);
      ctx.shadowBlur = 0;
      ctx.fillStyle = "rgba(255, 91, 87, 0.72)";
      ctx.fillRect(cx - 32, sy + 6, 64 * Math.min(1, p0.shieldTimer / 1.35), 2);
    } else if (p0.nearHazardDist < 22.0 && p0.alive) {
      const sy = cy - 48;
      ctx.font = "700 11px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = "#ff6368";
      ctx.fillText("WAKE PROXIMITY  [E]", cx, sy);
    }
  }

  _drawFlightGauges(ctx, w, h, p0) {
    const cy = h * 0.5;
    const alt = Math.max(0, Math.round(p0.y));

    const lx = Math.max(120, w * 0.28);
    ctx.save();
    ctx.textAlign = "right";
    ctx.font = "600 9px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(155, 232, 245, 0.72)";
    ctx.fillText("KM/H", lx, cy - 16);
    ctx.font = "700 22px 'JetBrains Mono', monospace";
    ctx.fillStyle = p0.boosting ? "#e8feff" : "#d0f6ff";
    ctx.shadowColor = p0.boosting ? "rgba(72,245,255,0.65)" : "rgba(0,0,0,0.4)";
    ctx.shadowBlur = p0.boosting ? 10 : 3;
    ctx.fillText(String(p0.kmh), lx, cy + 8);
    ctx.shadowBlur = 0;
    if (p0.boosting) {
      ctx.font = "700 9px 'JetBrains Mono', monospace";
      ctx.fillStyle = "#5ef7ff";
      ctx.fillText("BOOST", lx, cy + 23);
    }
    ctx.restore();

    const rx = Math.min(w - 120, w * 0.72);
    ctx.save();
    ctx.textAlign = "left";
    ctx.font = "600 9px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(155, 232, 245, 0.72)";
    ctx.fillText("ALT M", rx, cy - 16);
    ctx.font = "700 22px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#e8feff";
    ctx.fillText(String(alt).padStart(3, "0"), rx, cy + 8);
    ctx.restore();
  }

  _drawRivalBrackets(ctx, wasmViews, p0, viewProj, w, h) {
    const ph = wasmViews.pilotHud;
    const names = wasmViews.callsigns;
    ctx.save();
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    for (let i = 1; i < 12; i++) {
      const o = i * 16;
      if (ph[o] < 0.5) continue;
      const rx = ph[o + 1], ry = ph[o + 2], rz = ph[o + 3];
      const dist = Math.hypot(rx - p0.x, ry - p0.y, rz - p0.z);
      if (dist > 560) continue;
      const hex = PILOT_ROSTER[i].hex;
      const pr = projectPoint(viewProj, rx, ry + 1.5, rz, w, h);

      if (pr.onScreen) {
        const s = dist < 140 ? 11 : 8;
        ctx.strokeStyle = hex;
        ctx.lineWidth = 1.4;
        const x = pr.x, y = pr.y;
        ctx.beginPath();
        ctx.moveTo(x - s, y - s + 4); ctx.lineTo(x - s, y - s); ctx.lineTo(x - s + 4, y - s);
        ctx.moveTo(x + s - 4, y - s); ctx.lineTo(x + s, y - s); ctx.lineTo(x + s, y - s + 4);
        ctx.moveTo(x - s, y + s - 4); ctx.lineTo(x - s, y + s); ctx.lineTo(x - s + 4, y + s);
        ctx.moveTo(x + s - 4, y + s); ctx.lineTo(x + s, y + s); ctx.lineTo(x + s, y + s - 4);
        ctx.stroke();

        ctx.textAlign = "left";
        ctx.fillStyle = hex;
        ctx.fillText(names[i] || PILOT_ROSTER[i].callsign, x + s + 5, y - 1);
        ctx.fillStyle = "rgba(218, 248, 255, 0.82)";
        ctx.fillText(`${Math.round(dist)} M`, x + s + 5, y + 10);
      } else if (dist < 280) {
        let dx = pr.x - w * 0.5;
        let dy = pr.y - h * 0.5;
        if (!pr.inFront) { dx = -dx; dy = -dy; }
        const ang = Math.atan2(dy, dx);
        const ex = w * 0.5 + Math.cos(ang) * (w * 0.44);
        const ey = h * 0.5 + Math.sin(ang) * (h * 0.41);
        ctx.save();
        ctx.translate(ex, ey);
        ctx.rotate(ang);
        ctx.fillStyle = hex;
        ctx.globalAlpha = 0.72;
        ctx.beginPath();
        ctx.moveTo(7, 0);
        ctx.lineTo(-4, -4);
        ctx.lineTo(-2, 0);
        ctx.lineTo(-4, 4);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
    }
    ctx.restore();
  }

  _drawTopRightFeed(ctx, w, wasmViews, p0, telemetry) {
    const rx = w - 20;
    const names = wasmViews.callsigns;
    ctx.save();
    ctx.textAlign = "right";

    const aliveCount = Math.round(wasmViews.cameraBuf[31] || 12);
    ctx.font = "700 13px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#e8fdff";
    ctx.fillText(`${aliveCount}/12`, rx, 26);

    ctx.font = "600 11px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#5ff7ff";
    ctx.fillText(`${p0.kills} K   ${p0.deaths} D`, rx, 44);

    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = telemetry.wsConnected ? "#29ff7a" : "rgba(130, 232, 250, 0.72)";
    const netLabel = telemetry.wsConnected ? `LIVE WS · ${telemetry.wsPlayerCount} HUMANS` : "12-PILOT ARENA";
    ctx.fillText(netLabel, rx, 60);

    let ky = 82;
    ctx.font = "600 11px 'JetBrains Mono', monospace";
    const kf = wasmViews.killFeed;
    const kfCount = Math.min(4, telemetry.killFeedCount || 0);
    for (let i = 0; i < kfCount; i++) {
      const ki = kf[i * 4];
      const vi = kf[i * 4 + 1];
      const rsn = kf[i * 4 + 2];
      const killerName = ki >= 0 && ki < 12 ? (names[ki] || PILOT_ROSTER[ki].callsign) : (rsn === 1 ? "TOWER" : "SELF");
      const victimName = vi >= 0 && vi < 12 ? (names[vi] || PILOT_ROSTER[vi].callsign) : "PILOT";
      const killerHex = ki >= 0 && ki < 12 ? PILOT_ROSTER[ki].hex : "#ff4f6d";
      const text = `${killerName}  >  ${victimName}`;
      ctx.fillStyle = "rgba(4, 16, 26, 0.62)";
      const tw = ctx.measureText(text).width + 14;
      ctx.fillRect(rx - tw, ky - 12, tw, 17);
      ctx.fillStyle = killerHex;
      ctx.fillText(text, rx - 7, ky);
      ky += 21;
    }

    // Top-left Flint Engine v5 Pure-Mojo WASM + WebGPU v37 telemetry badge
    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(4, 16, 26, 0.74)";
    ctx.strokeStyle = "rgba(56, 236, 255, 0.48)";
    ctx.lineWidth = 1;
    ctx.fillRect(18, 16, 306, 40);
    ctx.strokeRect(18, 16, 306, 40);
    ctx.font = "700 11px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#3bf5ff";
    ctx.fillText(`FLINT v5 · MOJO WASM (${telemetry.wasmKb} KB) + WEBGPU`, 28, 32);
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(210, 248, 255, 0.85)";
    const gpuStr = Number.isFinite(telemetry.gpuMs) ? `${telemetry.gpuMs.toFixed(2)} ms GPU` : `${telemetry.cpuMs.toFixed(2)} ms CPU`;
    ctx.fillText(`${Math.round(telemetry.fps)} FPS · ${gpuStr} · ${telemetry.mojoMs.toFixed(2)} ms MOJO`, 28, 48);

    ctx.restore();
  }

  _drawBottomCluster(ctx, w, h, wasmViews, p0) {
    const cx = w * 0.5;
    const radarR = 54;
    const radarY = h - radarR - 18;
    const barW = 136;
    const barH = 8;
    const hullX = cx - radarR - 22 - barW;
    const barY = radarY + 10;

    ctx.save();
    ctx.font = "700 11px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(130, 235, 255, 0.75)";
    ctx.fillText("HULL", hullX, barY - 6);
    ctx.textAlign = "right";
    ctx.fillStyle = "#e6fcff";
    ctx.fillText(String(Math.round(p0.hull)), hullX + barW, barY - 6);

    ctx.fillStyle = "rgba(10, 34, 48, 0.75)";
    ctx.fillRect(hullX, barY, barW, barH);
    ctx.fillStyle = p0.hull > 35 ? "#2ef2ff" : "#ff4566";
    ctx.fillRect(hullX, barY, barW * (p0.hull / 100), barH);
    ctx.strokeStyle = "rgba(80, 235, 255, 0.45)";
    ctx.lineWidth = 1;
    ctx.strokeRect(hullX, barY, barW, barH);

    const enX = cx + radarR + 22;
    ctx.textAlign = "left";
    ctx.fillStyle = "#e6fcff";
    ctx.fillText(String(Math.round(p0.energy)), enX, barY - 6);
    ctx.textAlign = "right";
    ctx.fillStyle = "rgba(255, 198, 92, 0.85)";
    ctx.fillText("ENERGY", enX + barW, barY - 6);

    ctx.fillStyle = "rgba(28, 22, 10, 0.75)";
    ctx.fillRect(enX, barY, barW, barH);
    ctx.fillStyle = p0.energy >= 36 ? "#ffbe3b" : "#ff6b35";
    ctx.fillRect(enX, barY, barW * (p0.energy / 100), barH);
    ctx.strokeStyle = "rgba(255, 196, 86, 0.5)";
    ctx.strokeRect(enX, barY, barW, barH);

    ctx.textAlign = "left";
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(165, 232, 245, 0.62)";
    ctx.fillText("WASD/MOUSE STEER · SHIFT BOOST · E/RMB SHIELD · C CAM · P AI", 18, h - 14);

    // Circular Tactical Radar Minimap driven directly from Mojo WASM memory
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, radarY, radarR, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(3, 15, 24, 0.82)";
    ctx.fill();
    ctx.strokeStyle = "rgba(62, 238, 255, 0.65)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.clip();

    ctx.strokeStyle = "rgba(62, 238, 255, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, radarY, radarR * 0.5, 0, Math.PI * 2);
    ctx.moveTo(cx - radarR, radarY); ctx.lineTo(cx + radarR, radarY);
    ctx.moveTo(cx, radarY - radarR); ctx.lineTo(cx, radarY + radarR);
    ctx.stroke();

    const scale = radarR / 440.0;
    const cosY = Math.cos(p0.yaw);
    const sinY = Math.sin(p0.yaw);
    const toRadar = (wx, wz) => {
      const dx = wx - p0.x;
      const dz = wz - p0.z;
      return [
        cx - (dx * cosY - dz * sinY) * scale,
        radarY - (dx * sinY + dz * cosY) * scale,
      ];
    };

    const rb = wasmViews.radarBuildings;
    const nb = wasmViews.buildingCount;
    ctx.fillStyle = "rgba(50, 175, 205, 0.22)";
    for (let i = 0; i < nb; i++) {
      const o = i * 4;
      const [bx, by] = toRadar(rb[o], rb[o + 1]);
      if (Math.hypot(bx - cx, by - radarY) > radarR + 6) continue;
      const bw = Math.max(2.5, rb[o + 2] * scale);
      ctx.fillRect(bx - bw * 0.5, by - bw * 0.5, bw, bw);
    }

    const rt = wasmViews.radarTrails;
    const rtc = wasmViews.radarTrailCounts;
    ctx.lineWidth = 1.4;
    for (let i = 0; i < 12; i++) {
      const cnt = rtc[i];
      if (cnt < 2) continue;
      const base = i * 96 * 2;
      ctx.strokeStyle = PILOT_ROSTER[i].hex;
      ctx.globalAlpha = i === 0 ? 0.85 : 0.62;
      ctx.beginPath();
      for (let k = 0; k < cnt; k += 3) {
        const [tx, ty] = toRadar(rt[base + k * 2], rt[base + k * 2 + 1]);
        if (k === 0) ctx.moveTo(tx, ty);
        else ctx.lineTo(tx, ty);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    const ph = wasmViews.pilotHud;
    for (let i = 1; i < 12; i++) {
      const o = i * 16;
      if (ph[o] < 0.5) continue;
      const [rx2, ry2] = toRadar(ph[o + 1], ph[o + 3]);
      if (Math.hypot(rx2 - cx, ry2 - radarY) > radarR - 3) continue;
      ctx.fillStyle = PILOT_ROSTER[i].hex;
      ctx.beginPath();
      ctx.arc(rx2, ry2, 2.7, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.moveTo(cx, radarY - 5);
    ctx.lineTo(cx - 3.5, radarY + 4);
    ctx.lineTo(cx + 3.5, radarY + 4);
    ctx.closePath();
    ctx.fill();

    ctx.restore();
    ctx.restore();
  }
}
