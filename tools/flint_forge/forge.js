// Flint Engine v5 — Zero-Backend Interactive Browser Gallery & `#remix=` Playground (`tools/flint_forge/forge.js`).
// Zero npm / zero Three.js / zero COOP-COEP / zero cloud backend.
// Supports live client-side `pcg_runtime.wasm` procedural world cooking, `#remix=` URL sharing,
// `.flrp` V1/V4 `#ghost=` race playback & split timing, 30-second 3D DVR scrub + "Fork Here",
// and `<flint-stage>` live WebGPU embeds.

const FORGE_BIOME_NAMES = Object.freeze(["Fjord", "Canyon", "Meadow", "Volcanic"]);
const FORGE_LOOK_PRESETS = Object.freeze(["natural", "painterly_ink", "twilight_amber", "frost_slate"]);

const FORGE_DEFAULT_REMIX = Object.freeze({
  v: 2,
  seed: 1337,
  grid_res: 32,
  world_size: 64,
  height_scale: 14.0,
  erosion_iters: 256,
  erosion_strength: 0.45,
  river_meander: 0.35,
  river_width: 4.5,
  river_depth: 3.2,
  road_width: 2.6,
  rock_count: 10,
  arch_count: 2,
  scatter_density: 0.65,
  biome_id: 0,
  water_level: 1.6,
  wind_strength: 0.45,
  look: "natural",
  rain_intensity: 0.15,
  cycles_cps: 0.55,
});

const FORGE_PRESETS = Object.freeze([
  {
    id: "fjord-sanctuary",
    title: "Fjord Sanctuary",
    summary: "Hydraulic-eroded mossy ridges, winding meltwater fjord, stone arches, and pine scatter.",
    params: { ...FORGE_DEFAULT_REMIX, seed: 1337, biome_id: 0, height_scale: 15.5, erosion_strength: 0.55, river_meander: 0.42, arch_count: 3, look: "natural" },
  },
  {
    id: "redstone-canyon",
    title: "Redstone Canyon",
    summary: "Stratified desert mesas carved by a deep river gorge and weathered arch bridges.",
    params: { ...FORGE_DEFAULT_REMIX, seed: 4209, biome_id: 1, height_scale: 19.0, erosion_strength: 0.38, river_meander: 0.58, rock_count: 16, arch_count: 4, scatter_density: 0.35, look: "twilight_amber" },
  },
  {
    id: "sunlit-meadow",
    title: "Sunlit Meadow",
    summary: "Gentle pastoral hills, broad gravel lane, lush foliage scatter, and painterly crease-ink.",
    params: { ...FORGE_DEFAULT_REMIX, seed: 7741, biome_id: 2, height_scale: 9.0, erosion_strength: 0.30, river_meander: 0.25, scatter_density: 0.90, wind_strength: 0.65, look: "painterly_ink" },
  },
  {
    id: "obsidian-caldera",
    title: "Obsidian Caldera",
    summary: "Volcanic crater rim, basalt boulder fields, stormy gusts, and ember-lit frost slate.",
    params: { ...FORGE_DEFAULT_REMIX, seed: 9001, biome_id: 3, height_scale: 22.0, erosion_strength: 0.65, river_width: 2.5, rock_count: 20, arch_count: 2, rain_intensity: 0.6, look: "frost_slate" },
  },
]);

const FORGE_CATALOG = Object.freeze([
  {
    id: "maroon-glade",
    title: "Maroon's Glade",
    href: "../../examples/art_gallery/maroon-glade.html",
    thumb: "../../examples/art_gallery/thumbs/maroon-glade.webp",
    tag: "Adventure · Remixable",
    summary: "Lower the timber bridge with a trail stone or a 3D prop scanned on your phone.",
    room: "K7M-4QP",
  },
  {
    id: "dust-run",
    title: "Dust Run",
    href: "../../examples/art_gallery/dust-run.html",
    thumb: "../../examples/art_gallery/thumbs/dust-run.webp",
    tag: "6-DOF Rally · #ghost= Time Trial",
    summary: "Drive the Coldwater Ridge gravel stage and race #ghost= split timers.",
    room: "R4L-9VY",
  },
  {
    id: "saltline",
    title: "Saltline",
    href: "../../examples/art_gallery/saltline.html",
    thumb: "../../examples/art_gallery/thumbs/saltline.webp",
    tag: "Hovercraft · 200-Spectator Cinema",
    summary: "Race three rival pilots across a flooded salt quarry with live DVR replay.",
    room: "S8T-2NM",
  },
  {
    id: "bellkeepers-coast",
    title: "The Bellkeeper's Coast",
    href: "../../examples/art_gallery/bellkeepers-coast.html",
    thumb: "../../examples/art_gallery/thumbs/bellkeepers-coast.webp",
    tag: "Spatial FOA Audio · Tide World",
    summary: "Row to the lighthouse and ring the harbor bells as the tide shifts.",
    room: "B3L-7HC",
  },
]);

function _b64urlEncodeBytes(bytes) {
  let b64;
  if (typeof Buffer !== "undefined") {
    b64 = Buffer.from(bytes).toString("base64");
  } else {
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    b64 = btoa(bin);
  }
  return b64.replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function _b64urlDecodeBytes(token) {
  const std = String(token || "").trim().replace(/-/g, "+").replace(/_/g, "/");
  const padded = std + "=".repeat((4 - (std.length % 4)) % 4);
  if (typeof Buffer !== "undefined") {
    return new Uint8Array(Buffer.from(padded, "base64"));
  }
  const bin = atob(padded);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function _utf8Encode(str) {
  if (typeof TextEncoder !== "undefined") return new TextEncoder().encode(str);
  return new Uint8Array(Buffer.from(str, "utf8"));
}

function _utf8Decode(bytes) {
  if (typeof TextDecoder !== "undefined") return new TextDecoder("utf-8").decode(bytes);
  return Buffer.from(bytes).toString("utf8");
}

function encodeForgeRemixHash(params) {
  const merged = { ...FORGE_DEFAULT_REMIX, ...(params || {}), v: 2 };
  const ordered = {};
  for (const k of Object.keys(merged).sort()) ordered[k] = merged[k];
  return _b64urlEncodeBytes(_utf8Encode(JSON.stringify(ordered)));
}

function _extractHashParam(hashStr, key) {
  let raw = String(hashStr || "").trim();
  if (raw.startsWith("#")) raw = raw.slice(1);
  if (!raw) return "";
  const prefix = key + "=";
  if (raw.includes(prefix)) {
    for (const part of raw.split("&")) {
      if (part.startsWith(prefix)) return part.slice(prefix.length);
    }
  }
  return raw;
}

function decodeForgeRemixHash(hashStr) {
  const tok = _extractHashParam(hashStr, "remix");
  if (!tok) return { ...FORGE_DEFAULT_REMIX };
  const parsed = JSON.parse(_utf8Decode(_b64urlDecodeBytes(tok)));
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Invalid #remix= JSON object");
  }
  return { ...FORGE_DEFAULT_REMIX, ...parsed };
}

function _readFlrpSamples(dv, offset, count, quantized) {
  const samples = [];
  let cur = offset;
  if (quantized) {
    let accMs = 0;
    for (let i = 0; i < count; i++) {
      if (cur + 10 > dv.byteLength) throw new Error("Truncated quantized FLRP ghost samples");
      const dtMs = dv.getUint16(cur, true);
      const qx = dv.getInt16(cur + 2, true);
      const qy = dv.getInt16(cur + 4, true);
      const qz = dv.getInt16(cur + 6, true);
      const qyaw = dv.getInt16(cur + 8, true);
      cur += 10;
      accMs += dtMs;
      samples.push({ t: accMs / 1000.0, x: qx / 256.0, y: qy / 256.0, z: qz / 256.0, yaw: qyaw / 4096.0 });
    }
  } else {
    for (let i = 0; i < count; i++) {
      if (cur + 20 > dv.byteLength) throw new Error("Truncated float FLRP ghost samples");
      samples.push({
        t: dv.getFloat32(cur, true),
        x: dv.getFloat32(cur + 4, true),
        y: dv.getFloat32(cur + 8, true),
        z: dv.getFloat32(cur + 12, true),
        yaw: dv.getFloat32(cur + 16, true),
      });
      cur += 20;
    }
  }
  return { samples, offset: cur };
}

function decodeFlrpGhostBytes(bytes) {
  if (!bytes || bytes.length === 0) throw new Error("Empty FLRP ghost payload");
  // Check JSON envelope
  let first = 0;
  while (first < bytes.length && (bytes[first] === 32 || bytes[first] === 9 || bytes[first] === 10 || bytes[first] === 13)) first++;
  if (first < bytes.length && bytes[first] === 123) {
    const obj = JSON.parse(_utf8Decode(bytes));
    const tracks = (obj.tracks || [{ name: "ghost", samples: obj.samples || [] }]).map((tr, i) => ({
      name: tr.name || ("ghost_" + i),
      fps: obj.fps || 10,
      seed: obj.seed || 0,
      samples: (tr.samples || []).map((r) => ({ t: Number(r[0]), x: Number(r[1]), y: Number(r[2]), z: Number(r[3]), yaw: Number(r[4]) })),
    }));
    return { version: obj.version || 4, fps: obj.fps || 10, seed: obj.seed || 0, tracks };
  }
  if (bytes.length < 16) throw new Error("FLRP binary payload too short");
  if (bytes[0] !== 0x46 || bytes[1] !== 0x4C || bytes[2] !== 0x52 || bytes[3] !== 0x50) {
    throw new Error("Invalid FLRP magic header");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint16(4, true);
  const flags = dv.getUint16(6, true);
  const fps = Math.max(1, dv.getUint16(8, true));
  const count = dv.getUint16(10, true);
  const seed = dv.getUint32(12, true);
  const quantized = (flags & 1) !== 0;
  let cur = 16;

  if (version === 1) {
    const res = _readFlrpSamples(dv, cur, count, quantized);
    return { version, fps, seed, tracks: [{ name: "ghost", fps, seed, samples: res.samples }] };
  }
  if (version === 4) {
    const tracks = [];
    for (let ti = 0; ti < count; ti++) {
      if (cur + 4 > dv.byteLength) throw new Error("Truncated FLRP v4 track header");
      const nameLen = dv.getUint16(cur, true);
      const sampleCount = dv.getUint16(cur + 2, true);
      cur += 4;
      const name = nameLen > 0 ? _utf8Decode(bytes.subarray(cur, cur + nameLen)) : ("ghost_" + ti);
      cur += nameLen;
      const res = _readFlrpSamples(dv, cur, sampleCount, quantized);
      cur = res.offset;
      tracks.push({ name, fps, seed, samples: res.samples });
    }
    return { version, fps, seed, tracks };
  }
  throw new Error("Unsupported FLRP version: " + version);
}

function decodeFlrpGhostHash(hashStr) {
  let tok = _extractHashParam(hashStr, "ghost");
  if (!tok) throw new Error("Empty #ghost= token");
  if (tok.startsWith("r.")) tok = tok.slice(2);
  else if (tok.startsWith("z.")) throw new Error("Compressed z. ghost requires async DecompressionStream");
  return decodeFlrpGhostBytes(_b64urlDecodeBytes(tok));
}

function encodeSampleGhostHash(seed = 1337) {
  // Generates a compact valid binary `.flrp` V4 two-racer ghost clip (`r.<b64url>`) for instant demo racing
  const fps = 10;
  const nSamples = 24;
  const tracks = [
    { name: "challenger", phase: 0.0, radius: 14.0 },
    { name: "rival", phase: 0.45, radius: 11.5 },
  ];
  const parts = [];
  const hdr = new Uint8Array(16);
  const hdv = new DataView(hdr.buffer);
  hdr[0] = 0x46; hdr[1] = 0x4C; hdr[2] = 0x52; hdr[3] = 0x50; // FLRP
  hdv.setUint16(4, 4, true); // v4
  hdv.setUint16(6, 3, true); // quantized | track names
  hdv.setUint16(8, fps, true);
  hdv.setUint16(10, tracks.length, true);
  hdv.setUint32(12, seed >>> 0, true);
  parts.push(hdr);

  for (const tr of tracks) {
    const nb = _utf8Encode(tr.name);
    const th = new Uint8Array(4 + nb.length + nSamples * 10);
    const tdv = new DataView(th.buffer);
    tdv.setUint16(0, nb.length, true);
    tdv.setUint16(2, nSamples, true);
    th.set(nb, 4);
    let cur = 4 + nb.length;
    for (let i = 0; i < nSamples; i++) {
      const ang = (i / nSamples) * Math.PI * 2 + tr.phase;
      const x = Math.cos(ang) * tr.radius;
      const z = Math.sin(ang) * tr.radius;
      const y = 2.0 + Math.sin(ang * 2.0) * 1.2;
      const yaw = Math.atan2(Math.cos(ang), -Math.sin(ang));
      tdv.setUint16(cur, i === 0 ? 0 : 100, true);
      tdv.setInt16(cur + 2, Math.round(x * 256), true);
      tdv.setInt16(cur + 4, Math.round(y * 256), true);
      tdv.setInt16(cur + 6, Math.round(z * 256), true);
      tdv.setInt16(cur + 8, Math.round(yaw * 4096), true);
      cur += 10;
    }
    parts.push(th);
  }
  const total = parts.reduce((a, b) => a + b.length, 0);
  const full = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { full.set(p, off); off += p.length; }
  return "r." + _b64urlEncodeBytes(full);
}

function sampleGhostAt(track, timeSec) {
  const s = track?.samples || [];
  if (s.length === 0) return { t: 0, x: 0, y: 0, z: 0, yaw: 0 };
  if (s.length === 1) return { ...s[0] };
  const dur = Math.max(0.001, s[s.length - 1].t);
  let t = ((timeSec % dur) + dur) % dur;
  let lo = 0, hi = s.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (s[mid].t <= t) lo = mid; else hi = mid;
  }
  const a = s[lo], b = s[Math.min(s.length - 1, lo + 1)];
  const u = Math.max(0, Math.min(1, (t - a.t) / Math.max(1e-5, b.t - a.t)));
  const dyaw = Math.atan2(Math.sin(b.yaw - a.yaw), Math.cos(b.yaw - a.yaw));
  return {
    t,
    x: a.x + (b.x - a.x) * u,
    y: a.y + (b.y - a.y) * u,
    z: a.z + (b.z - a.z) * u,
    yaw: a.yaw + dyaw * u,
  };
}

function createDvrCinemaController(opts = {}) {
  const tickHz = Math.max(1, opts.tickHz ?? 20);
  const windowSec = Math.max(5, opts.windowSec ?? 30);
  const maxTicks = tickHz * windowSec;
  let liveTick = opts.initialTick ?? maxTicks;
  let cursorTick = liveTick;
  let isLive = true;
  let speed = 1.0;

  return {
    tickHz,
    windowSec,
    maxTicks,
    advanceLive(deltaTicks = 1) {
      liveTick += Math.max(0, deltaTicks);
      if (isLive) cursorTick = liveTick;
      else cursorTick = Math.min(liveTick, Math.max(Math.max(0, liveTick - maxTicks), cursorTick + deltaTicks * speed));
      return this.getState();
    },
    seek(tick) {
      const minTick = Math.max(0, liveTick - maxTicks);
      cursorTick = Math.max(minTick, Math.min(liveTick, Math.round(tick)));
      isLive = cursorTick >= liveTick;
      return this.getState();
    },
    rewind(secondsBack) {
      return this.seek(liveTick - Math.round(Math.max(0, Math.min(windowSec, secondsBack)) * tickHz));
    },
    setSpeed(s) {
      speed = Math.max(0, Math.min(4, Number(s) || 0));
      return this.getState();
    },
    jumpLive() {
      isLive = true;
      cursorTick = liveTick;
      speed = 1.0;
      return this.getState();
    },
    forkHere(remixParams) {
      const forked = {
        ...FORGE_DEFAULT_REMIX,
        ...(remixParams || {}),
        fork_tick: Math.round(cursorTick),
        fork_from_live: liveTick,
      };
      const hash = "#remix=" + encodeForgeRemixHash(forked);
      return { tick: Math.round(cursorTick), remixHash: hash, params: forked };
    },
    getState() {
      const minTick = Math.max(0, liveTick - maxTicks);
      return {
        liveTick,
        minTick,
        cursorTick: Math.round(cursorTick),
        behindSec: Math.max(0, (liveTick - cursorTick) / tickHz),
        isLive,
        speed,
      };
    },
  };
}

function buildFlintStageEmbedSnippet(item, remixHash = "", ghostHash = "") {
  const attrs = [
    `src="${item.href}"`,
    'backend="webgpu"',
    item.room ? `room="${item.room}"` : "",
    remixHash ? `remix="${remixHash}"` : 'remix=""',
    ghostHash ? `ghost="${ghostHash}"` : "",
    "pause-offscreen",
  ].filter(Boolean);
  return `<script type="module" src="flint-viewer.mjs"></script>\n<flint-stage ${attrs.join(" ")} style="width:100%;aspect-ratio:16/9"></flint-stage>`;
}

// Deterministic fallback JS preview when pcg_runtime.wasm isn't served over HTTP (e.g. file://)
function cookPreviewTerrain(params) {
  const p = { ...FORGE_DEFAULT_REMIX, ...(params || {}) };
  const res = Math.max(12, Math.min(36, Math.round(p.grid_res || 24)));
  const ws = p.world_size || 64;
  const half = ws * 0.5;
  const seed = (p.seed || 1337) >>> 0;
  const heights = new Float32Array(res * res);
  const hash = (ix, iz) => {
    let h = ((ix * 374761393) ^ (iz * 668265263) ^ seed) >>> 0;
    h = Math.imul(h ^ (h >>> 16), 0x7feb352d) >>> 0;
    h = Math.imul(h ^ (h >>> 15), 0x846ca68b) >>> 0;
    return ((h ^ (h >>> 16)) & 0x00ffffff) / 16777216.0;
  };
  const noise = (x, z) => {
    const ix = Math.floor(x), iz = Math.floor(z);
    const tx = x - ix, tz = z - iz;
    const ux = tx * tx * (3 - 2 * tx), uz = tz * tz * (3 - 2 * tz);
    const a = hash(ix, iz) + (hash(ix + 1, iz) - hash(ix, iz)) * ux;
    const b = hash(ix, iz + 1) + (hash(ix + 1, iz + 1) - hash(ix, iz + 1)) * ux;
    return a + (b - a) * uz;
  };
  for (let gz = 0; gz < res; gz++) {
    const wz = -half + (gz / (res - 1)) * ws;
    const riverX = Math.sin((wz / ws) * Math.PI * 2.0 + (seed % 7)) * (p.river_meander || 0.35) * half * 0.6;
    for (let gx = 0; gx < res; gx++) {
      const wx = -half + (gx / (res - 1)) * ws;
      const f = noise(wx * 0.06 + 3.1, wz * 0.06 - 1.7) * 0.65 + noise(wx * 0.14 - 2.3, wz * 0.14 + 4.1) * 0.35;
      const distR = Math.abs(wx - riverX);
      const carve = distR < (p.river_width || 4.5) ? (1 - distR / (p.river_width || 4.5)) * (p.river_depth || 3.2) : 0;
      const erode = 1 - (p.erosion_strength || 0.45) * 0.18;
      heights[gz * res + gx] = f * (p.height_scale || 14) * erode - carve;
    }
  }
  return { res, worldSize: ws, heights, vertexCount: res * res, triCount: (res - 1) * (res - 1) * 2 };
}

function initFlintForgeBrowser() {
  if (typeof document === "undefined" || typeof window === "undefined") return null;
  let state = { ...FORGE_DEFAULT_REMIX };
  try {
    if (window.location.hash && window.location.hash.includes("remix=")) {
      state = decodeForgeRemixHash(window.location.hash);
    }
  } catch (_) {}

  let ghostData = null;
  let ghostHash = "";
  try {
    if (window.location.hash && window.location.hash.includes("ghost=")) {
      ghostHash = _extractHashParam(window.location.hash, "ghost");
      ghostData = decodeFlrpGhostHash(window.location.hash);
    }
  } catch (_) {}

  const dvr = createDvrCinemaController({ tickHz: 20, windowSec: 30, initialTick: 600 });
  let pcgWasm = null;
  let cookedData = null;
  let orbitYaw = 0.65;
  let animTime = 0;

  const canvas = document.getElementById("forge-canvas");
  const ctx = canvas ? canvas.getContext("2d") : null;
  const statusEl = document.getElementById("forge-status");
  const hashOutEl = document.getElementById("forge-hash-out");
  const ghostStatusEl = document.getElementById("forge-ghost-status");
  const dvrLabelEl = document.getElementById("forge-dvr-label");
  const dvrRangeEl = document.getElementById("forge-dvr-range");
  const embedCodeEl = document.getElementById("forge-embed-code");

  function syncUrlHash() {
    const rHash = encodeForgeRemixHash(state);
    const fullHash = ghostHash ? `#remix=${rHash}&ghost=${ghostHash}` : `#remix=${rHash}`;
    if (hashOutEl) hashOutEl.value = fullHash;
    try { window.history.replaceState(null, "", fullHash); } catch (_) {}
    if (embedCodeEl) embedCodeEl.textContent = buildFlintStageEmbedSnippet(FORGE_CATALOG[0], rHash, ghostHash);
    return fullHash;
  }

  function recook() {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (pcgWasm) {
      cookedData = { mode: "wasm", result: pcgWasm.cook(state) };
    } else {
      cookedData = { mode: "preview", result: cookPreviewTerrain(state) };
    }
    const ms = ((typeof performance !== "undefined" ? performance.now() : Date.now()) - t0).toFixed(1);
    if (statusEl) {
      const r = cookedData.result;
      statusEl.textContent =
        `${cookedData.mode === "wasm" ? "pcg_runtime.wasm" : "Client Preview"} · ` +
        `${FORGE_BIOME_NAMES[state.biome_id] || "Fjord"} · ${r.vertexCount} verts · ${r.triCount} tris · ` +
        `${r.instanceCount ?? 0} scatter · ${ms} ms`;
    }
    syncUrlHash();
  }

  function renderFrame() {
    if (ctx && canvas && cookedData) {
      const w = canvas.width, h = canvas.height;
      const bgColors = ["#0d1822", "#1e1310", "#121f18", "#161119"];
      ctx.fillStyle = bgColors[state.biome_id % 4];
      ctx.fillRect(0, 0, w, h);

      const cosY = Math.cos(orbitYaw), sinY = Math.sin(orbitYaw);
      const scale = Math.min(w, h) / 62;
      const project = (x, y, z) => {
        const rx = x * cosY - z * sinY;
        const rz = x * sinY + z * cosY;
        return [w * 0.5 + rx * scale, h * 0.62 - y * scale * 1.15 + rz * scale * 0.48];
      };

      if (cookedData.mode === "wasm") {
        const verts = cookedData.result.vertices;
        const nV = cookedData.result.vertexCount;
        const step = Math.max(1, Math.floor(nV / 1600));
        for (let i = 0; i < nV; i += step) {
          const b = i * 12;
          const [sx, sy] = project(verts[b], verts[b + 1], verts[b + 2]);
          const r = Math.round(Math.min(1, Math.max(0, verts[b + 8])) * 255);
          const g = Math.round(Math.min(1, Math.max(0, verts[b + 9])) * 255);
          const bl = Math.round(Math.min(1, Math.max(0, verts[b + 10])) * 255);
          ctx.fillStyle = `rgb(${r},${g},${bl})`;
          ctx.fillRect(sx - 1.5, sy - 1.5, 3, 3);
        }
      } else {
        const { res, worldSize, heights } = cookedData.result;
        const half = worldSize * 0.5;
        ctx.strokeStyle = state.look === "painterly_ink" ? "rgba(251,203,128,0.55)" : "rgba(130,210,190,0.45)";
        ctx.lineWidth = 1;
        for (let gz = 0; gz < res; gz++) {
          ctx.beginPath();
          for (let gx = 0; gx < res; gx++) {
            const wx = -half + (gx / (res - 1)) * worldSize;
            const wz = -half + (gz / (res - 1)) * worldSize;
            const [sx, sy] = project(wx, heights[gz * res + gx], wz);
            if (gx === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }
          ctx.stroke();
        }
      }

      // Draw active `#ghost=` racers over the procedural world
      if (ghostData && ghostData.tracks) {
        const dvrSt = dvr.getState();
        const tPlay = dvrSt.cursorTick / dvr.tickHz;
        const colors = ["#fbcb80", "#68e1fd", "#ff7eb6", "#9dff8a"];
        ghostData.tracks.forEach((tr, ti) => {
          const pose = sampleGhostAt(tr, tPlay);
          const [gx, gy] = project(pose.x, pose.y + 1.0, pose.z);
          ctx.fillStyle = colors[ti % colors.length];
          ctx.beginPath();
          ctx.arc(gx, gy, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#faf1dc";
          ctx.font = "11px monospace";
          ctx.fillText(tr.name, gx + 8, gy + 3);
        });
      }
    }
    orbitYaw += 0.004 * (0.3 + (state.wind_strength || 0.4));
    animTime += 1 / 60;
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(renderFrame);
  }

  // Bind sliders
  const bindings = [
    ["ctrl-seed", "seed", Number],
    ["ctrl-biome", "biome_id", Number],
    ["ctrl-height", "height_scale", Number],
    ["ctrl-erosion", "erosion_strength", Number],
    ["ctrl-meander", "river_meander", Number],
    ["ctrl-rocks", "rock_count", Number],
    ["ctrl-arches", "arch_count", Number],
    ["ctrl-scatter", "scatter_density", Number],
    ["ctrl-wind", "wind_strength", Number],
    ["ctrl-look", "look", String],
  ];
  for (const [id, key, cast] of bindings) {
    const el = document.getElementById(id);
    if (!el) continue;
    el.value = String(state[key]);
    el.addEventListener("input", () => {
      state[key] = cast(el.value);
      recook();
    });
  }

  // Bind presets
  const presetBox = document.getElementById("forge-presets");
  if (presetBox) {
    presetBox.innerHTML = "";
    for (const p of FORGE_PRESETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.textContent = p.title;
      btn.title = p.summary;
      btn.addEventListener("click", () => {
        state = { ...FORGE_DEFAULT_REMIX, ...p.params };
        for (const [id, key] of bindings) {
          const el = document.getElementById(id);
          if (el) el.value = String(state[key]);
        }
        recook();
      });
      presetBox.appendChild(btn);
    }
  }

  // Bind `#ghost=` loader + DVR controls
  const btnLoadGhost = document.getElementById("btn-load-demo-ghost");
  if (btnLoadGhost) {
    btnLoadGhost.addEventListener("click", () => {
      ghostHash = encodeSampleGhostHash(state.seed);
      ghostData = decodeFlrpGhostHash(ghostHash);
      if (ghostStatusEl) ghostStatusEl.textContent = `Loaded ${ghostData.tracks.length} tracks (.flrp v${ghostData.version})`;
      syncUrlHash();
    });
  }
  const btnFork = document.getElementById("btn-fork-here");
  if (btnFork) {
    btnFork.addEventListener("click", () => {
      const forked = dvr.forkHere(state);
      if (hashOutEl) hashOutEl.value = forked.remixHash;
      if (dvrLabelEl) dvrLabelEl.textContent = `Forked alternate timeline @ tick ${forked.tick}`;
    });
  }
  if (dvrRangeEl) {
    dvrRangeEl.addEventListener("input", () => {
      const st = dvr.rewind(30 - Number(dvrRangeEl.value));
      if (dvrLabelEl) dvrLabelEl.textContent = st.isLive ? "LIVE" : `DVR -${st.behindSec.toFixed(1)}s (tick ${st.cursorTick})`;
    });
  }

  // Render `<flint-stage>` showcase cards
  const grid = document.getElementById("forge-gallery-grid");
  if (grid) {
    grid.innerHTML = FORGE_CATALOG.map((item) => `
      <article class="forge-card">
        <a href="${item.href}">
          <div class="card-tag">${item.tag}</div>
          <h3>${item.title}</h3>
          <p>${item.summary}</p>
        </a>
        <div class="card-meta">Room <code>${item.room}</code> · WebGPU Tier-1</div>
      </article>
    `).join("");
  }

  // Optional live fetch of `pcg_runtime.wasm` if hosted alongside Flint Forge
  if (typeof fetch === "function" && typeof globalThis.loadFlintPcgWasm === "function") {
    fetch("./pcg_runtime.wasm")
      .then((r) => (r.ok ? r.arrayBuffer() : null))
      .then((ab) => (ab ? globalThis.loadFlintPcgWasm(ab, { seed: state.seed }) : null))
      .then((bridge) => {
        if (bridge) {
          pcgWasm = bridge;
          recook();
        }
      })
      .catch(() => {});
  }

  recook();
  renderFrame();
  return { getState: () => ({ ...state }), recook, dvr };
}

const FlintForge = {
  FORGE_BIOME_NAMES,
  FORGE_LOOK_PRESETS,
  FORGE_DEFAULT_REMIX,
  FORGE_PRESETS,
  FORGE_CATALOG,
  encodeForgeRemixHash,
  decodeForgeRemixHash,
  decodeFlrpGhostBytes,
  decodeFlrpGhostHash,
  encodeSampleGhostHash,
  sampleGhostAt,
  createDvrCinemaController,
  buildFlintStageEmbedSnippet,
  cookPreviewTerrain,
  initFlintForgeBrowser,
};

if (typeof globalThis !== "undefined") globalThis.FlintForge = FlintForge;
if (typeof module !== "undefined" && module.exports) module.exports = FlintForge;
if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initFlintForgeBrowser);
  } else {
    initFlintForgeBrowser();
  }
}
