// Flint Neon Wake — Tactical Fighter HUD + Circular Minimap + WebAudio Synth
// Draws crisp HiDPI 2D vector telemetry overlaid on Flint Engine v5's WebGPU canvas.

import { projectPoint } from "./neon_wake_geometry.js";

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
      // AudioContext unavailable in headless environment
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
    // Software-backed 2D context avoids ANGLE/Vulkan Skia-2D compositing glitches
    // while keeping crisp vector HUD rendering at < 0.2 ms/frame on every GPU/driver.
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

  render(sim, viewProj, telemetry, dt) {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const p0 = sim.pilots[0];
    if (this.flashAlpha > 0) {
      ctx.fillStyle = this.flashColor;
      ctx.globalAlpha = this.flashAlpha;
      ctx.fillRect(0, 0, w, h);
      ctx.globalAlpha = 1;
      this.flashAlpha = Math.max(0, this.flashAlpha - dt * 1.4);
    }

    // 1. Subtle tactical vignette frame
    this._drawVignette(ctx, w, h, p0);

    // 2. 3D-Projected Rival Callout Brackets (VECTOR 134 M, ORBIT 136 M...)
    this._drawRivalBrackets(ctx, sim, p0, viewProj, w, h);

    // 3. Top Heading Compass Tape (000)
    this._drawCompass(ctx, w, p0);

    // 4. Center Tactical Reticle, Pitch Horizon & Shield Countdown
    this._drawCenterReticle(ctx, w, h, p0, sim);

    // 5. Left Speed Gauge (KM/H 1065 BOOST) & Right Altitude Gauge (ALT M 016)
    this._drawFlightGauges(ctx, w, h, sim, p0);

    // 6. Top-Right Lobby Counter (12/12), K/D, Kill Feed & Flint v37 GPU Badge
    this._drawTopRightFeed(ctx, w, sim, p0, telemetry);

    // 7. Bottom Instrumentation: HULL 100 | Circular Radar Minimap | 79 ENERGY
    this._drawBottomCluster(ctx, w, h, sim, p0);

    // 8. Respawn / Takedown Banner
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
    // Boost radial speedlines tint
    if (p0.boosting && p0.alive) {
      const grad = ctx.createRadialGradient(w * 0.5, h * 0.5, h * 0.26, w * 0.5, h * 0.5, h * 0.72);
      grad.addColorStop(0, "rgba(0, 235, 255, 0)");
      grad.addColorStop(1, "rgba(0, 210, 255, 0.14)");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
    }
    // Phase shield golden-cyan rim glow
    if (p0.shieldTimer > 0 && p0.alive) {
      ctx.strokeStyle = "rgba(64, 245, 255, 0.35)";
      ctx.lineWidth = 4;
      ctx.strokeRect(2, 2, w - 4, h - 4);
    }
  }

  _drawCompass(ctx, w, p0) {
    const cx = w * 0.5;
    const y = 26;
    const tapeW = 260;
    let deg = ((-p0.yaw * 180) / Math.PI + 360) % 360;
    if (deg < 0) deg += 360;

    ctx.save();
    // Clip tape region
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

    // Heading numeric readout box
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

    // Center downward pointer
    ctx.fillStyle = "#3bf5ff";
    ctx.beginPath();
    ctx.moveTo(cx, y + 10);
    ctx.lineTo(cx - 4, y + 5);
    ctx.lineTo(cx + 4, y + 5);
    ctx.closePath();
    ctx.fill();
  }

  _drawCenterReticle(ctx, w, h, p0, sim) {
    const cx = w * 0.5;
    const cy = h * 0.5;

    ctx.save();
    ctx.translate(cx, cy);
    // Subtle bank-tilted artificial horizon ticks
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

    // Fixed center aiming chevron & tactical ring
    ctx.strokeStyle = "rgba(92, 245, 255, 0.65)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, 18, -Math.PI * 0.25, Math.PI * 0.25);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, 18, Math.PI * 0.75, Math.PI * 1.25);
    ctx.stroke();

    ctx.fillStyle = "#6bf8ff";
    ctx.beginPath();
    ctx.arc(cx, cy, 2.0, 0, Math.PI * 2);
    ctx.fill();

    // Phase Shield active countdown (`SHIELD 0.9 s`)
    if (p0.shieldTimer > 0 && p0.alive) {
      const sy = cy - 42;
      ctx.font = "700 11px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = "rgba(6, 28, 38, 0.72)";
      ctx.strokeStyle = "rgba(74, 246, 255, 0.85)";
      ctx.lineWidth = 1;
      ctx.fillRect(cx - 48, sy - 11, 96, 18);
      ctx.strokeRect(cx - 48, sy - 11, 96, 18);
      ctx.fillStyle = "#7cf9ff";
      ctx.fillText(`SHIELD ${p0.shieldTimer.toFixed(1)} s`, cx, sy + 2);
    } else if (p0.nearHazardDist < 20.0 && p0.alive) {
      const sy = cy - 42;
      ctx.font = "700 11px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = "rgba(55, 6, 16, 0.8)";
      ctx.strokeStyle = "#ff4566";
      ctx.fillRect(cx - 64, sy - 11, 128, 18);
      ctx.strokeRect(cx - 64, sy - 11, 128, 18);
      ctx.fillStyle = "#ff6b86";
      ctx.fillText("WAKE PROXIMITY [E]", cx, sy + 2);
    }
  }

  _drawFlightGauges(ctx, w, h, sim, p0) {
    const cy = h * 0.5;
    const kmh = sim.getSpeedKmh(p0);
    const alt = Math.max(0, Math.round(p0.y));

    // Left: Speed (KM/H)
    const lx = Math.max(44, w * 0.08);
    ctx.save();
    ctx.textAlign = "left";
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(128, 228, 248, 0.72)";
    ctx.fillText("KM/H", lx, cy - 18);
    ctx.font = "700 28px 'JetBrains Mono', monospace";
    ctx.fillStyle = p0.boosting ? "#59fbff" : "#e2faff";
    ctx.shadowColor = p0.boosting ? "rgba(64,245,255,0.75)" : "rgba(0,0,0,0.4)";
    ctx.shadowBlur = p0.boosting ? 14 : 4;
    ctx.fillText(String(kmh), lx, cy + 12);
    ctx.shadowBlur = 0;

    if (p0.boosting) {
      ctx.fillStyle = "rgba(18, 224, 255, 0.22)";
      ctx.strokeStyle = "#3bf5ff";
      ctx.lineWidth = 1;
      ctx.fillRect(lx, cy + 20, 56, 16);
      ctx.strokeRect(lx, cy + 20, 56, 16);
      ctx.font = "700 10px 'JetBrains Mono', monospace";
      ctx.fillStyle = "#7cfaff";
      ctx.fillText("BOOST", lx + 11, cy + 31);
    }

    // Vertical speed tick bar
    const spdNorm = Math.min(1, Math.max(0, (p0.speed - 50) / 76));
    ctx.fillStyle = "rgba(80, 220, 255, 0.16)";
    ctx.fillRect(lx - 12, cy - 52, 4, 104);
    ctx.fillStyle = p0.boosting ? "#3bf5ff" : "#80e8ff";
    ctx.fillRect(lx - 12, cy + 52 - spdNorm * 104, 4, spdNorm * 104);
    ctx.restore();

    // Right: Altitude (ALT M)
    const rx = Math.min(w - 44, w * 0.92);
    ctx.save();
    ctx.textAlign = "right";
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(128, 228, 248, 0.72)";
    ctx.fillText("ALT M", rx, cy - 18);
    ctx.font = "700 28px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#e2faff";
    ctx.fillText(String(alt).padStart(3, "0"), rx, cy + 12);

    const altNorm = Math.min(1, Math.max(0, p0.y / 165));
    ctx.fillStyle = "rgba(80, 220, 255, 0.16)";
    ctx.fillRect(rx + 8, cy - 52, 4, 104);
    ctx.fillStyle = "#78ecff";
    ctx.fillRect(rx + 8, cy + 52 - altNorm * 104, 4, altNorm * 104);
    ctx.restore();
  }

  _drawRivalBrackets(ctx, sim, p0, viewProj, w, h) {
    ctx.save();
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    for (let i = 1; i < sim.pilots.length; i++) {
      const r = sim.pilots[i];
      if (!r.alive) continue;
      const dist = Math.hypot(r.x - p0.x, r.y - p0.y, r.z - p0.z);
      if (dist > 560) continue;
      const pr = projectPoint(viewProj, r.x, r.y + 1.5, r.z, w, h);

      if (pr.onScreen) {
        const s = dist < 140 ? 11 : 8;
        ctx.strokeStyle = r.hex;
        ctx.lineWidth = 1.4;
        // 4 subtle corner bracket ticks
        const x = pr.x, y = pr.y;
        ctx.beginPath();
        ctx.moveTo(x - s, y - s + 4); ctx.lineTo(x - s, y - s); ctx.lineTo(x - s + 4, y - s);
        ctx.moveTo(x + s - 4, y - s); ctx.lineTo(x + s, y - s); ctx.lineTo(x + s, y - s + 4);
        ctx.moveTo(x - s, y + s - 4); ctx.lineTo(x - s, y + s); ctx.lineTo(x - s + 4, y + s);
        ctx.moveTo(x + s - 4, y + s); ctx.lineTo(x + s, y + s); ctx.lineTo(x + s, y + s - 4);
        ctx.stroke();

        ctx.textAlign = "left";
        ctx.fillStyle = r.hex;
        ctx.fillText(`${r.callsign}`, x + s + 5, y - 1);
        ctx.fillStyle = "rgba(218, 248, 255, 0.82)";
        ctx.fillText(`${Math.round(dist)} M`, x + s + 5, y + 10);
      } else if (dist < 280) {
        // Off-screen directional edge chevron
        let dx = pr.x - w * 0.5;
        let dy = pr.y - h * 0.5;
        if (!pr.inFront) { dx = -dx; dy = -dy; }
        const ang = Math.atan2(dy, dx);
        const ex = w * 0.5 + Math.cos(ang) * (w * 0.44);
        const ey = h * 0.5 + Math.sin(ang) * (h * 0.41);
        ctx.save();
        ctx.translate(ex, ey);
        ctx.rotate(ang);
        ctx.fillStyle = r.hex;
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

  _drawTopRightFeed(ctx, w, sim, p0, telemetry) {
    const rx = w - 20;
    ctx.save();
    ctx.textAlign = "right";

    // Lobby & K/D header
    ctx.font = "700 13px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#e8fdff";
    const aliveCount = sim.pilots.filter((p) => p.alive).length;
    ctx.fillText(`${aliveCount}/12`, rx, 26);

    ctx.font = "600 11px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#5ff7ff";
    ctx.fillText(`${p0.kills} K   ${p0.deaths} D`, rx, 44);

    // Live multiplayer / solo status pill
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = sim.wsConnected ? "#29ff7a" : "rgba(130, 232, 250, 0.72)";
    const netLabel = sim.wsConnected ? `LIVE WS · ${sim.wsPlayerCount} HUMANS` : "12-PILOT ARENA";
    ctx.fillText(netLabel, rx, 60);

    // Kill feed
    let ky = 82;
    ctx.font = "600 11px 'JetBrains Mono', monospace";
    for (let i = 0; i < Math.min(4, sim.killFeed.length); i++) {
      const ev = sim.killFeed[i];
      const text = `${ev.killer}  >  ${ev.victim}`;
      ctx.fillStyle = "rgba(4, 16, 26, 0.62)";
      const tw = ctx.measureText(text).width + 14;
      ctx.fillRect(rx - tw, ky - 12, tw, 17);
      ctx.fillStyle = ev.killerHex || "#5ff7ff";
      ctx.fillText(text, rx - 7, ky);
      ky += 21;
    }

    // Top-left Flint Engine v5 WebGPU v37 live telemetry badge
    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(4, 16, 26, 0.72)";
    ctx.strokeStyle = "rgba(56, 236, 255, 0.45)";
    ctx.lineWidth = 1;
    ctx.fillRect(18, 16, 272, 40);
    ctx.strokeRect(18, 16, 272, 40);
    ctx.font = "700 11px 'JetBrains Mono', monospace";
    ctx.fillStyle = "#3bf5ff";
    ctx.fillText("FLINT ENGINE v5 · WEBGPU v37", 28, 32);
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(210, 248, 255, 0.85)";
    const gpuStr = Number.isFinite(telemetry.gpuMs) ? `${telemetry.gpuMs.toFixed(2)} ms GPU` : `${telemetry.cpuMs.toFixed(2)} ms CPU`;
    ctx.fillText(`${Math.round(telemetry.fps)} FPS · ${gpuStr} · ${telemetry.lights} LIGHTS`, 28, 48);

    ctx.restore();
  }

  _drawBottomCluster(ctx, w, h, sim, p0) {
    const cx = w * 0.5;
    const radarR = 54;
    const radarY = h - radarR - 18;

    // 1. Left Bar: HULL 100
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

    // 2. Right Bar: ENERGY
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

    // Controls micro-legend bottom left
    ctx.textAlign = "left";
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillStyle = "rgba(165, 232, 245, 0.62)";
    ctx.fillText("WASD/MOUSE STEER · SHIFT BOOST · E/RMB SHIELD · C CAM · P AI", 18, h - 14);

    // 3. Center Circular Tactical Radar Minimap
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, radarY, radarR, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(3, 15, 24, 0.82)";
    ctx.fill();
    ctx.strokeStyle = "rgba(62, 238, 255, 0.65)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.clip();

    // Concentric range rings & crosshairs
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
      // Rotate so player's forward (+Z local) points UP on the radar!
      const rx = -(dx * cosY - dz * sinY) * scale;
      const ry = -(dx * sinY + dz * cosY) * scale;
      return [cx + rx, radarY + ry];
    };

    // Skyscrapers on radar
    ctx.fillStyle = "rgba(50, 175, 205, 0.22)";
    for (let i = 0; i < sim.cityLayout.buildings.length; i++) {
      const b = sim.cityLayout.buildings[i];
      const [bx, by] = toRadar(b.x, b.z);
      if (Math.hypot(bx - cx, by - radarY) > radarR + 6) continue;
      const bw = Math.max(2.5, b.w * scale);
      ctx.fillRect(bx - bw * 0.5, by - bw * 0.5, bw, bw);
    }

    // Light-wake trails on radar
    ctx.lineWidth = 1.4;
    for (let i = 0; i < sim.pilots.length; i++) {
      const p = sim.pilots[i];
      if (p.trail.length < 2) continue;
      ctx.strokeStyle = p.hex;
      ctx.globalAlpha = i === 0 ? 0.85 : 0.62;
      ctx.beginPath();
      for (let k = 0; k < p.trail.length; k += 3) {
        const [tx, ty] = toRadar(p.trail[k].x, p.trail[k].z);
        if (k === 0) ctx.moveTo(tx, ty);
        else ctx.lineTo(tx, ty);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Rival blips
    for (let i = 1; i < sim.pilots.length; i++) {
      const r = sim.pilots[i];
      if (!r.alive) continue;
      const [rx2, ry2] = toRadar(r.x, r.z);
      if (Math.hypot(rx2 - cx, ry2 - radarY) > radarR - 3) continue;
      ctx.fillStyle = r.hex;
      ctx.beginPath();
      ctx.arc(rx2, ry2, 2.7, 0, Math.PI * 2);
      ctx.fill();
    }

    // Player center chevron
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
