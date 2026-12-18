// Flint Neon Wake — 12-Pilot Real-Time TRON Light-Ribbon Flight & Combat Simulation
// Supports both 12-pilot local arena (Player + 11 AI Aces) and real-time WebSocket multiplayer!

import { ARENA_HALF_SIZE, MAX_TRAIL_SAMPLES, mulberry32 } from "./neon_wake_geometry.js";

export const PILOT_ROSTER = Object.freeze([
  { callsign: "FLINT-1", color: [0.10, 0.92, 1.00], hex: "#19ebff" }, // Electric Cyan (Local Player)
  { callsign: "VECTOR",  color: [1.00, 0.50, 0.08], hex: "#ff8014" }, // Solar Orange
  { callsign: "ORBIT",   color: [0.68, 0.26, 1.00], hex: "#ad42ff" }, // Neon Violet
  { callsign: "KITE",    color: [0.16, 1.00, 0.48], hex: "#29ff7a" }, // Cyber Emerald
  { callsign: "AXIOM",   color: [1.00, 0.16, 0.58], hex: "#ff2994" }, // Hot Magenta
  { callsign: "ECHO",    color: [1.00, 0.86, 0.16], hex: "#ffdb29" }, // Orbital Gold
  { callsign: "VEGA",    color: [0.18, 0.65, 1.00], hex: "#2ea6ff" }, // Cobalt Pulse
  { callsign: "NOVA",    color: [1.00, 0.24, 0.22], hex: "#ff3d38" }, // Crimson Flare
  { callsign: "PULSE",   color: [0.42, 1.00, 0.92], hex: "#6bffe8" }, // Ice Mint
  { callsign: "APEX",    color: [0.94, 0.34, 1.00], hex: "#f057ff" }, // Orchid Plasma
  { callsign: "LYRA",    color: [0.76, 1.00, 0.18], hex: "#c2ff2e" }, // Acid Lime
  { callsign: "ZERO",    color: [1.00, 0.68, 0.32], hex: "#ffad52" }, // Amber Glow
]);

const BASE_SPEED = 78.0;     // m/s (~780 KM/H arcade display scale)
const BOOST_SPEED = 122.0;   // m/s (~1220 KM/H)
const MIN_SPEED = 56.0;
const SPEED_TO_KMH = 10.0;
const TRAIL_SAMPLE_DIST = 4.2;
const RIBBON_HIT_RADIUS = 4.6;
const RIBBON_HALF_H = 5.4;
const SHIELD_DURATION = 1.35;
const SHIELD_ENERGY_COST = 36.0;
const RESPAWN_TIME = 2.4;

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function wrapAngle(a) {
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export function computeJetBasis(yaw, pitch, roll) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cr = Math.cos(roll), sr = Math.sin(roll);

  // Forward (+Z local)
  const fx = sy * cp;
  const fy = sp;
  const fz = cy * cp;

  // Flat right (+X local before roll)
  const r0x = cy, r0y = 0, r0z = -sy;
  // Pitch-adjusted up (+Y local before roll)
  const u0x = -sy * sp, u0y = cp, u0z = -cy * sp;

  // Apply bank roll around forward axis
  const rx = r0x * cr + u0x * sr;
  const ry = r0y * cr + u0y * sr;
  const rz = r0z * cr + u0z * sr;

  const ux = u0x * cr - r0x * sr;
  const uy = u0y * cr - r0y * sr;
  const uz = u0z * cr - r0z * sr;

  return {
    forward: [fx, fy, fz],
    right: [rx, ry, rz],
    up: [ux, uy, uz],
  };
}

function distSqPointToSegment(px, py, pz, ax, ay, az, bx, by, bz) {
  const vx = bx - ax, vy = by - ay, vz = bz - az;
  const wx = px - ax, wy = py - ay, wz = pz - az;
  const lenSq = vx * vx + vy * vy + vz * vz;
  let t = lenSq > 1e-6 ? (wx * vx + wy * vy + wz * vz) / lenSq : 0.0;
  t = clamp(t, 0.0, 1.0);
  const dx = px - (ax + vx * t);
  const dy = py - (ay + vy * t);
  const dz = pz - (az + vz * t);
  return dx * dx + dy * dy + dz * dz;
}

export class NeonWakeSimulation {
  constructor(cityLayout, options = {}) {
    this.cityLayout = cityLayout;
    this.demoAutopilot = Boolean(options.demoAutopilot);
    this.rng = mulberry32(options.seed || 77123);
    this.time = 0.0;
    this.pilots = [];
    this.killFeed = [];
    this.explosions = [];
    this.localId = 0;
    this.cameraMode = 0; // 0: Dynamic Chase, 1: Tight Combat, 2: Wide Cinematic
    this.ws = null;
    this.wsConnected = false;
    this.wsPlayerCount = 1;
    this.lastWsSend = 0;
    this.onEvent = options.onEvent || (() => {});

    this.input = {
      yawInput: 0,
      pitchInput: 0,
      boost: false,
      brake: false,
      shieldPressed: false,
    };

    // Spawn 12 pilots around the central dogfight plaza facing into dramatic sweeping arcs!
    for (let i = 0; i < 12; i++) {
      const spec = PILOT_ROSTER[i];
      const pilot = this._createPilot(i, spec);
      this.pilots.push(pilot);
    }

    // Pre-seed graceful initial light-wake ribbons so frame 1 is immediately electric!
    this._prewarmArena(1.9);
  }

  _createPilot(id, spec) {
    const angle = (id / 12) * Math.PI * 2;
    const radius = id === 0 ? 115.0 : 105.0 + (id % 3) * 58.0;
    // Player 0 starts low and sleek down the grand central canyon boulevard!
    // VECTOR (orange) swoops in from upper-left & ORBIT (violet) sweeps down from upper-right!
    let x, y, z, yaw, pitch = 0.0;
    if (id === 0) {
      x = 0.0; y = 9.5; z = 390.0; yaw = Math.PI;
    } else if (id === 1) {
      // VECTOR (fiery orange) diving gracefully across left canyon toward center
      x = -68.0; y = 66.0; z = 195.0; yaw = Math.PI * 0.80; pitch = -0.22;
    } else if (id === 2) {
      // ORBIT (electric violet) carving sweeping arc down from upper-right canyon
      x = 72.0; y = 72.0; z = 175.0; yaw = -Math.PI * 0.82; pitch = -0.24;
    } else if (id === 3) {
      x = -52.0; y = 42.0; z = 25.0; yaw = Math.PI * 0.68;
    } else if (id === 4) {
      x = 56.0; y = 34.0; z = -30.0; yaw = -Math.PI * 0.76;
    } else if (id === 5) {
      x = -34.0; y = 28.0; z = 85.0; yaw = Math.PI * 0.92;
    } else {
      x = Math.cos(angle) * radius;
      z = Math.sin(angle) * radius - 55.0;
      y = 20.0 + (id % 4) * 14.0;
      yaw = wrapAngle(angle + Math.PI * 0.62);
    }

    return {
      id,
      callsign: spec.callsign,
      color: spec.color,
      hex: spec.hex,
      isLocal: id === 0,
      isRemoteHuman: false,
      alive: true,
      respawnTimer: 0.0,
      x, y, z,
      yaw,
      pitch,
      roll: id === 1 ? 0.62 : (id === 2 ? -0.62 : 0.0),
      speed: id === 0 ? 104.0 : BASE_SPEED + (id % 4) * 6.0,
      hull: 100.0,
      energy: 86.0,
      boosting: id === 0,
      shieldTimer: id === 0 ? 1.1 : 0.0,
      invulnTimer: 1.5,
      kills: 0,
      deaths: 0,
      nearHazardDist: 999.0,
      trail: [],
      lastTrailPos: [x, y, z],
      // AI state
      aiTargetId: (id + 3) % 12,
      aiTurnBias: (id % 2 === 0 ? 1 : -1) * (0.38 + (id % 5) * 0.12),
      aiAltTarget: 14.0 + (id % 5) * 10.5,
      aiTimer: 1.0 + (id % 4) * 0.8,
      // Remote interpolation target
      netTarget: null,
    };
  }

  _prewarmArena(seconds) {
    const dt = 1 / 60;
    const steps = Math.round(seconds / dt);
    const savedDemo = this.demoAutopilot;
    this.demoAutopilot = true;
    for (let s = 0; s < steps; s++) {
      this.step(dt, true);
    }
    this.demoAutopilot = savedDemo;
    // Ensure local player starts crisp & ready with active shield telemetry & clear view
    const p0 = this.pilots[0];
    p0.alive = true;
    p0.hull = 100;
    p0.energy = 82;
    p0.shieldTimer = 0.85;
    p0.invulnTimer = 1.2;
    // Seed 2 lively initial kill-feed events for authentic arcade energy
    this.killFeed = [
      { killer: "KITE", victim: "AXIOM", killerHex: PILOT_ROSTER[3].hex, victimHex: PILOT_ROSTER[4].hex, time: this.time },
      { killer: "ECHO", victim: "VEGA", killerHex: PILOT_ROSTER[5].hex, victimHex: PILOT_ROSTER[6].hex, time: this.time },
    ];
    this.pilots[3].kills = 1; this.pilots[4].deaths = 1;
    this.pilots[5].kills = 1; this.pilots[6].deaths = 1;
  }

  connectWebSocket(url) {
    if (!url || typeof WebSocket === "undefined") return;
    try {
      const ws = new WebSocket(url);
      this.ws = ws;
      ws.addEventListener("open", () => {
        this.wsConnected = true;
        ws.send(JSON.stringify({ type: "hello", callsign: this.pilots[0].callsign }));
      });
      ws.addEventListener("close", () => {
        this.wsConnected = false;
        this.wsPlayerCount = 1;
        for (const p of this.pilots) p.isRemoteHuman = false;
      });
      ws.addEventListener("error", () => {
        this.wsConnected = false;
      });
      ws.addEventListener("message", (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "welcome") {
            this.wsPlayerCount = msg.humans || 1;
          } else if (msg.type === "snapshot" && Array.isArray(msg.players)) {
            this.wsPlayerCount = msg.humans || 1;
            const seenSlots = new Set();
            for (const rp of msg.players) {
              if (rp.slot === msg.yourSlot) continue;
              const slot = clamp(rp.slot | 0, 1, 11);
              seenSlots.add(slot);
              const pilot = this.pilots[slot];
              pilot.isRemoteHuman = true;
              pilot.callsign = rp.callsign || pilot.callsign;
              pilot.netTarget = rp;
            }
            for (let i = 1; i < this.pilots.length; i++) {
              if (!seenSlots.has(i)) {
                this.pilots[i].isRemoteHuman = false;
                this.pilots[i].netTarget = null;
              }
            }
          }
        } catch {
          // ignore malformed frames
        }
      });
    } catch {
      this.wsConnected = false;
    }
  }

  triggerShield() {
    this.input.shieldPressed = true;
  }

  forceRespawnLocal() {
    const p = this.pilots[0];
    this._respawnPilot(p);
  }

  _respawnPilot(p) {
    const a = this.rng() * Math.PI * 2;
    const r = 120.0 + this.rng() * 190.0;
    p.x = Math.cos(a) * r;
    p.z = Math.sin(a) * r;
    p.y = 22.0 + this.rng() * 28.0;
    p.yaw = wrapAngle(a + Math.PI * 0.75);
    p.pitch = 0.0;
    p.roll = 0.0;
    p.speed = BASE_SPEED;
    p.hull = 100.0;
    p.energy = 100.0;
    p.alive = true;
    p.respawnTimer = 0.0;
    p.shieldTimer = 1.4;
    p.invulnTimer = 2.0;
    p.trail = [];
    p.lastTrailPos = [p.x, p.y, p.z];
  }

  _killPilot(victim, killer, reason) {
    if (!victim.alive) return;
    victim.alive = false;
    victim.hull = 0;
    victim.deaths += 1;
    victim.respawnTimer = RESPAWN_TIME;

    if (killer && killer.id !== victim.id) {
      killer.kills += 1;
      this.killFeed.unshift({
        killer: killer.callsign,
        victim: victim.callsign,
        killerHex: killer.hex,
        victimHex: victim.hex,
        time: this.time,
      });
    } else {
      this.killFeed.unshift({
        killer: reason || "GRID",
        victim: victim.callsign,
        killerHex: "#ff4f6d",
        victimHex: victim.hex,
        time: this.time,
      });
    }
    if (this.killFeed.length > 5) this.killFeed.length = 5;

    this.explosions.push({
      x: victim.x,
      y: victim.y,
      z: victim.z,
      color: victim.color,
      age: 0.0,
      maxAge: 0.85,
    });
    this.onEvent({ type: "kill", victim, killer });
  }

  _computeAiControls(p, dt) {
    p.aiTimer -= dt;
    if (p.aiTimer <= 0) {
      p.aiTimer = 1.8 + this.rng() * 2.4;
      p.aiTargetId = Math.floor(this.rng() * this.pilots.length);
      if (p.aiTargetId === p.id) p.aiTargetId = (p.id + 1) % this.pilots.length;
      p.aiAltTarget = 11.0 + this.rng() * 44.0;
      p.aiTurnBias = (this.rng() < 0.5 ? -1 : 1) * (0.25 + this.rng() * 0.45);
    }

    const basis = computeJetBasis(p.yaw, p.pitch, 0);
    const fx = basis.forward[0], fz = basis.forward[2];

    let steerYaw = p.aiTurnBias * 0.25;
    let steerPitch = clamp((p.aiAltTarget - p.y) * 0.045, -0.75, 0.75);
    let wantBoost = false;
    let wantShield = false;

    // 1. Arena boundary turn-back
    const margin = ARENA_HALF_SIZE - 135.0;
    if (Math.abs(p.x) > margin || Math.abs(p.z) > margin) {
      const toCenterYaw = Math.atan2(-p.x, -p.z);
      const diff = wrapAngle(toCenterYaw - p.yaw);
      steerYaw = clamp(diff * 2.2, -1.0, 1.0);
    } else {
      // 2. Chase & intercept a rival jet to slice across their nose!
      const tgt = this.pilots[p.aiTargetId];
      if (tgt && tgt.alive) {
        const leadX = tgt.x + Math.sin(tgt.yaw) * 42.0;
        const leadZ = tgt.z + Math.cos(tgt.yaw) * 42.0;
        const desiredYaw = Math.atan2(leadX - p.x, leadZ - p.z);
        const diff = wrapAngle(desiredYaw - p.yaw);
        steerYaw = clamp(diff * 1.45, -1.0, 1.0);
        steerPitch = clamp((tgt.y + 4.0 - p.y) * 0.04, -0.7, 0.7);
        const dist = Math.hypot(leadX - p.x, leadZ - p.z);
        if (dist > 70 && dist < 210 && p.energy > 45) wantBoost = true;
      }
    }

    // 3. Look-ahead building avoidance (check both 42m near & 88m far)
    let avoided = false;
    for (const lookDist of [42.0, 88.0]) {
      if (avoided) break;
      const lx = p.x + fx * lookDist;
      const lz = p.z + fz * lookDist;
      for (let i = 0; i < this.cityLayout.buildings.length; i++) {
        const b = this.cityLayout.buildings[i];
        if (p.y > b.h + 10.0) continue;
        const dx = lx - b.x, dz = lz - b.z;
        const padX = b.w * 0.5 + 26.0;
        const padZ = b.d * 0.5 + 26.0;
        if (Math.abs(dx) < padX && Math.abs(dz) < padZ) {
          const side = (b.x - p.x) * (-fz) + (b.z - p.z) * fx;
          steerYaw = side >= 0 ? -1.0 : 1.0;
          steerPitch = Math.max(steerPitch, 0.55);
          avoided = true;
          break;
        }
      }
    }

    // 4. Reactive Phase Shield if close to an enemy ribbon!
    if (p.nearHazardDist < 16.0 && p.shieldTimer <= 0 && p.energy >= SHIELD_ENERGY_COST) {
      wantShield = true;
    }

    // Keep demo autopilot player roaring low and fast down the grand central neon canyon!
    if (p.isLocal && this.demoAutopilot) {
      const sweepX = Math.sin(this.time * 0.55) * 16.0;
      const goalX = sweepX;
      const goalZ = p.z > -380.0 ? p.z - 180.0 : 340.0;
      const goalY = 8.5 + Math.sin(this.time * 0.7) * 2.5;
      const desiredYaw = Math.atan2(goalX - p.x, goalZ - p.z);
      steerYaw = clamp(wrapAngle(desiredYaw - p.yaw) * 1.4, -0.55, 0.55);
      steerPitch = clamp((goalY - p.y) * 0.08, -0.32, 0.32);
      wantBoost = (Math.sin(this.time * 0.8) > -0.65) && p.energy > 18;
      // Still avoid buildings cleanly (near + far look-ahead)
      for (const dCheck of [45.0, 90.0]) {
        const clx = p.x + fx * dCheck, clz = p.z + fz * dCheck;
        for (let i = 0; i < this.cityLayout.buildings.length; i++) {
          const b = this.cityLayout.buildings[i];
          if (p.y > b.h + 10.0) continue;
          if (Math.abs(clx - b.x) < b.w * 0.5 + 28 && Math.abs(clz - b.z) < b.d * 0.5 + 28) {
            const side = (b.x - p.x) * (-fz) + (b.z - p.z) * fx;
            steerYaw = side >= 0 ? -1.0 : 1.0;
            steerPitch = 0.5;
            break;
          }
        }
      }
    }

    return { yawInput: steerYaw, pitchInput: steerPitch, boost: wantBoost, brake: false, shield: wantShield };
  }

  step(dt, isPrewarm = false) {
    const safeDt = Math.min(dt, 0.05);
    this.time += safeDt;

    // Update active explosions
    for (let i = this.explosions.length - 1; i >= 0; i--) {
      this.explosions[i].age += safeDt;
      if (this.explosions[i].age >= this.explosions[i].maxAge) {
        this.explosions.splice(i, 1);
      }
    }

    // 1. Update each pilot's flight physics & light-wake trail
    for (let i = 0; i < this.pilots.length; i++) {
      const p = this.pilots[i];
      if (!p.alive) {
        p.respawnTimer -= safeDt;
        // Slowly dissolve dead trail
        if (p.trail.length > 0 && Math.floor(this.time * 30) !== Math.floor((this.time - safeDt) * 30)) {
          p.trail.shift();
        }
        if (p.respawnTimer <= 0) this._respawnPilot(p);
        continue;
      }

      if (p.shieldTimer > 0) p.shieldTimer = Math.max(0, p.shieldTimer - safeDt);
      if (p.invulnTimer > 0) p.invulnTimer = Math.max(0, p.invulnTimer - safeDt);

      // Remote human player smooth interpolation
      if (p.isRemoteHuman && p.netTarget) {
        const nt = p.netTarget;
        const lerp = 1.0 - Math.exp(-safeDt * 14.0);
        p.x += (nt.x - p.x) * lerp;
        p.y += (nt.y - p.y) * lerp;
        p.z += (nt.z - p.z) * lerp;
        p.yaw = wrapAngle(p.yaw + wrapAngle(nt.yaw - p.yaw) * lerp);
        p.pitch += (nt.pitch - p.pitch) * lerp;
        p.roll += (nt.roll - p.roll) * lerp;
        p.speed += ((nt.speed || BASE_SPEED) - p.speed) * lerp;
        p.boosting = Boolean(nt.boosting);
        p.shieldTimer = nt.shield ? Math.max(p.shieldTimer, 0.25) : 0;
      } else {
        const ctrl = (p.isLocal && !this.demoAutopilot)
          ? {
              yawInput: this.input.yawInput,
              pitchInput: this.input.pitchInput,
              boost: this.input.boost,
              brake: this.input.brake,
              shield: this.input.shieldPressed,
            }
          : this._computeAiControls(p, safeDt);

        if (p.isLocal) this.input.shieldPressed = false;

        // Phase Shield activation
        if (ctrl.shield && p.shieldTimer <= 0 && p.energy >= SHIELD_ENERGY_COST) {
          p.shieldTimer = SHIELD_DURATION;
          p.energy -= SHIELD_ENERGY_COST;
          if (p.isLocal && !isPrewarm) this.onEvent({ type: "shield" });
        }

        // Boost & Energy economy
        const canBoost = ctrl.boost && p.energy > 3.0;
        p.boosting = canBoost;
        if (canBoost) {
          p.energy = Math.max(0, p.energy - 24.0 * safeDt);
        } else {
          p.energy = Math.min(100, p.energy + 16.5 * safeDt);
        }

        const targetSpeed = canBoost ? BOOST_SPEED : (ctrl.brake ? MIN_SPEED : BASE_SPEED);
        p.speed += (targetSpeed - p.speed) * Math.min(1.0, safeDt * 5.2);

        // Agile arcade fighter steering + dramatic bank-into-turn roll!
        const turnRate = canBoost ? 1.55 : 1.95;
        p.yaw = wrapAngle(p.yaw - ctrl.yawInput * turnRate * safeDt);
        const targetPitch = clamp(p.pitch + ctrl.pitchInput * 1.45 * safeDt, -0.68, 0.72);
        // Gentle auto-level pitch when stick neutral
        p.pitch = Math.abs(ctrl.pitchInput) < 0.05
          ? targetPitch * Math.exp(-safeDt * 1.8)
          : targetPitch;

        const targetRoll = clamp(ctrl.yawInput * 0.92, -1.05, 1.05);
        p.roll += (targetRoll - p.roll) * Math.min(1.0, safeDt * 8.0);

        const basis = computeJetBasis(p.yaw, p.pitch, p.roll);
        p.x += basis.forward[0] * p.speed * safeDt;
        p.y += basis.forward[1] * p.speed * safeDt;
        p.z += basis.forward[2] * p.speed * safeDt;

        // Soft floor & ceiling envelope
        if (p.y < 5.5) {
          p.y = 5.5;
          if (p.pitch < 0) p.pitch *= 0.4;
        } else if (p.y > 165.0) {
          p.y = 165.0;
          if (p.pitch > 0) p.pitch *= 0.4;
        }

        // Smooth holographic arena perimeter deflection
        const lim = ARENA_HALF_SIZE - 18.0;
        if (p.x > lim) { p.x = lim; p.yaw = wrapAngle(p.yaw + 0.35); }
        if (p.x < -lim) { p.x = -lim; p.yaw = wrapAngle(p.yaw - 0.35); }
        if (p.z > lim) { p.z = lim; p.yaw = wrapAngle(p.yaw + 0.35); }
        if (p.z < -lim) { p.z = -lim; p.yaw = wrapAngle(p.yaw - 0.35); }
      }

      // Append 3D banked light-wake sample cleanly behind twin afterburners
      const basis = computeJetBasis(p.yaw, p.pitch, p.roll);
      const backDist = p.isLocal ? 4.35 : 5.6;
      const tailX = p.x - basis.forward[0] * backDist;
      const tailY = p.y - basis.forward[1] * backDist;
      const tailZ = p.z - basis.forward[2] * backDist;
      const ddx = tailX - p.lastTrailPos[0];
      const ddy = tailY - p.lastTrailPos[1];
      const ddz = tailZ - p.lastTrailPos[2];
      const dist = Math.hypot(ddx, ddy, ddz);

      if (p.trail.length === 0 || dist >= TRAIL_SAMPLE_DIST) {
        p.trail.push({
          x: tailX, y: tailY, z: tailZ,
          ux: basis.up[0], uy: basis.up[1], uz: basis.up[2],
          rx: basis.right[0], ry: basis.right[1], rz: basis.right[2],
          halfH: RIBBON_HALF_H,
        });
        p.lastTrailPos = [tailX, tailY, tailZ];
        if (p.trail.length > MAX_TRAIL_SAMPLES) {
          p.trail.shift();
        }
      } else if (p.trail.length > 0) {
        // Keep newest sample glued tightly to the jet tail every frame for zero visual gap!
        const tip = p.trail[p.trail.length - 1];
        tip.x = tailX; tip.y = tailY; tip.z = tailZ;
        tip.ux = basis.up[0]; tip.uy = basis.up[1]; tip.uz = basis.up[2];
        tip.rx = basis.right[0]; tip.ry = basis.right[1]; tip.rz = basis.right[2];
      }
    }

    // 2. Collision Detection (Light-Wake Ribbons & Buildings)
    if (!isPrewarm) {
      this._resolveCollisions();
    }

    // 3. Send local pilot state to WebSocket multiplayer server at 30 Hz
    if (this.wsConnected && this.ws && this.ws.readyState === 1 && (this.time - this.lastWsSend) >= 1 / 30) {
      this.lastWsSend = this.time;
      const p0 = this.pilots[0];
      this.ws.send(JSON.stringify({
        type: "state",
        x: Math.round(p0.x * 100) / 100,
        y: Math.round(p0.y * 100) / 100,
        z: Math.round(p0.z * 100) / 100,
        yaw: Math.round(p0.yaw * 1000) / 1000,
        pitch: Math.round(p0.pitch * 1000) / 1000,
        roll: Math.round(p0.roll * 1000) / 1000,
        speed: Math.round(p0.speed * 10) / 10,
        boosting: p0.boosting,
        shield: p0.shieldTimer > 0,
      }));
    }
  }

  _resolveCollisions() {
    const hitR2 = RIBBON_HIT_RADIUS * RIBBON_HIT_RADIUS;

    for (let i = 0; i < this.pilots.length; i++) {
      const p = this.pilots[i];
      if (!p.alive) continue;
      p.nearHazardDist = 999.0;
      const shielded = p.shieldTimer > 0 || p.invulnTimer > 0;

      // Building AABB collision (skips if Phase Shield active!)
      for (let bIdx = 0; bIdx < this.cityLayout.buildings.length; bIdx++) {
        const b = this.cityLayout.buildings[bIdx];
        if (p.y > b.h + 1.5) continue;
        const hw = b.w * 0.5 + 2.2;
        const hd = b.d * 0.5 + 2.2;
        if (Math.abs(p.x - b.x) < hw && Math.abs(p.z - b.z) < hd) {
          if (shielded) {
            // Deflect harmlessly off building when shielded!
            const pushX = p.x >= b.x ? hw + 2.5 : -(hw + 2.5);
            const pushZ = p.z >= b.z ? hd + 2.5 : -(hd + 2.5);
            if (Math.abs(p.x - b.x) > Math.abs(p.z - b.z)) p.x = b.x + pushX;
            else p.z = b.z + pushZ;
          } else {
            this._killPilot(p, null, "TOWER");
            break;
          }
        }
      }
      if (!p.alive) continue;

      // Ribbon collision against all 12 jets' light-wakes
      for (let j = 0; j < this.pilots.length; j++) {
        const owner = this.pilots[j];
        const tr = owner.trail;
        const maxIdx = owner.id === p.id ? tr.length - 10 : tr.length - 2;
        if (maxIdx < 1) continue;

        for (let k = 0; k < maxIdx; k += 2) {
          const a = tr[k];
          const b = tr[Math.min(maxIdx, k + 2)];
          // Quick vertical & bounding check
          if (Math.abs(p.y - a.y) > 9.0 && Math.abs(p.y - b.y) > 9.0) continue;
          const d2 = distSqPointToSegment(p.x, p.y, p.z, a.x, a.y, a.z, b.x, b.y, b.z);
          if (d2 < p.nearHazardDist * p.nearHazardDist) {
            p.nearHazardDist = Math.sqrt(d2);
          }
          if (d2 < hitR2 && !shielded) {
            if (owner.id !== p.id) {
              this._killPilot(p, owner, "WAKE");
            } else {
              this._killPilot(p, null, "SELF");
            }
            break;
          }
        }
        if (!p.alive) break;
      }
    }
  }

  getSpeedKmh(p) {
    return Math.round(p.speed * SPEED_TO_KMH);
  }
}
