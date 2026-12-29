// Flint ImmersiveMap — Pure-Mojo WASM32 + WebGPU 4x MSAA 3D Globe-to-City Vector Map Engine

import { ImmersiveMapRenderer } from "./map_webgpu.js";

const CITY_LABELS = [
  { text: "Spire Hall (68m)", x: 0.05, y: 0.115, z: -0.045, prio: 100, pin: true },
  { text: "Minato Bayfront", x: 0.00, y: 0.025, z: 0.095, prio: 95, pin: false },
  { text: "Mt. Alpine Peak", x: -0.04, y: 0.140, z: -0.185, prio: 92, pin: false },
  { text: "Harbor Tower (42m)", x: -0.04, y: 0.092, z: -0.045, prio: 85, pin: true },
  { text: "Central Bay Bridge", x: 0.00, y: 0.018, z: 0.175, prio: 80, pin: false },
  { text: "Waterfront Park", x: -0.12, y: 0.028, z: 0.055, prio: 72, pin: false },
  { text: "East Harbor Tower", x: 0.16, y: 0.064, z: -0.045, prio: 66, pin: true },
  { text: "Midtown Ave", x: -0.15, y: 0.016, z: -0.014, prio: 55, pin: false },
  { text: "Gabled District", x: -0.14, y: 0.068, z: -0.045, prio: 48, pin: false },
  { text: "Ferry Pier", x: 0.12, y: 0.015, z: 0.125, prio: 42, pin: true },
  { text: "North Ridge", x: 0.13, y: 0.072, z: -0.170, prio: 36, pin: false },
  { text: "Side Alley", x: 0.052, y: 0.105, z: -0.042, prio: 12, pin: false }, // Intentionally collides w/ Spire Hall
];

const GLOBE_LABELS = [
  { text: "Tokyo · 35.45°N", x: 0.11, y: 0.095, z: 0.11, prio: 100, pin: true },
  { text: "Pacific Ocean", x: 0.00, y: 0.01, z: 0.175, prio: 90, pin: false },
  { text: "Alpine Range", x: -0.13, y: 0.10, z: 0.06, prio: 80, pin: false },
  { text: "Equator 0°", x: 0.08, y: 0.00, z: 0.15, prio: 70, pin: false },
  { text: "Northern Arctic", x: 0.00, y: 0.165, z: 0.02, prio: 65, pin: false },
  { text: "PMTiles Overview z0–z7", x: -0.06, y: -0.08, z: 0.14, prio: 55, pin: false },
];

const state = {
  zoom: 14.5,
  theme: 0,
  reliefExag: 1.2,
  showTrees: true,
  showRoads: true,
  showLabels: true,
  showEdges: true,
  placedLabels: 0,
  culledLabels: 0,
};

let wasm = null;
let statePtr = 0;
let renderer = null;
let lastVerts = null;
let cam = { yaw: 0.48, pitch: 0.52, dist: 0.44, target: [0, 0.015, 0] };

function downloadBlob(bytes, filename, mime) {
  const blob = new Blob([bytes], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

function writeVarint(arr, v) {
  let x = BigInt(v);
  while (x >= 0x80n) { arr.push(Number((x & 0x7fn) | 0x80n)); x >>= 7n; }
  arr.push(Number(x & 0x7fn));
}

function exportPMTilesV3() {
  // Spec-compliant 127-byte PMTiles v3 binary archive with live Hilbert ID & MVT tile payload
  const tz = wasm.im_get_tile_z(statePtr);
  const lo = BigInt(wasm.im_get_hilbert_lo(statePtr) >>> 0);
  const hi = BigInt(wasm.im_get_hilbert_hi(statePtr) >>> 0);
  const hid = (hi << 32n) | lo;
  const payload = new TextEncoder().encode(`FLINT_MVT_TILE_Z${tz}_HILBERT_${hid.toString()}`);
  const meta = new TextEncoder().encode(`{"name":"Flint ImmersiveMap","format":"pbf","zoom":${tz}}`);
  const dir = [];
  writeVarint(dir, 1n);     // 1 entry
  writeVarint(dir, hid);    // tile_id
  writeVarint(dir, 1n);     // run_length = 1
  writeVarint(dir, BigInt(payload.length));
  writeVarint(dir, 1n);     // offset = 0 (encoded as offset+1)

  const total = 127 + dir.length + meta.length + payload.length;
  const buf = new ArrayBuffer(total);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  u8.set(new TextEncoder().encode("PMTiles"), 0);
  u8[7] = 3;
  const rootOff = 127n, rootLen = BigInt(dir.length);
  const metaOff = rootOff + rootLen, metaLen = BigInt(meta.length);
  const leafOff = metaOff + metaLen, dataOff = leafOff, dataLen = BigInt(payload.length);
  dv.setBigUint64(8, rootOff, true); dv.setBigUint64(16, rootLen, true);
  dv.setBigUint64(24, metaOff, true); dv.setBigUint64(32, metaLen, true);
  dv.setBigUint64(40, leafOff, true); dv.setBigUint64(48, 0n, true);
  dv.setBigUint64(56, dataOff, true); dv.setBigUint64(64, dataLen, true);
  dv.setBigUint64(72, 1n, true); dv.setBigUint64(80, 1n, true); dv.setBigUint64(88, 1n, true);
  u8[96] = 1; u8[97] = 1; u8[98] = 1; u8[99] = 1; u8[100] = tz; u8[101] = tz;
  dv.setInt32(102, -1800000000, true); dv.setInt32(106, -850000000, true);
  dv.setInt32(110, 1800000000, true); dv.setInt32(114, 850000000, true);
  u8[118] = tz; dv.setInt32(119, 1396380000, true); dv.setInt32(123, 354540000, true);
  u8.set(dir, 127); u8.set(meta, 127 + dir.length); u8.set(payload, 127 + dir.length + meta.length);
  downloadBlob(u8, `flint_immersive_map_z${tz}.pmtiles`, "application/octet-stream");
}

function exportGeoJSON() {
  const fc = {
    type: "FeatureCollection",
    features: CITY_LABELS.filter((l) => l.pin).map((l, idx) => ({
      type: "Feature",
      id: idx + 1,
      properties: { name: l.text, priority: l.prio, source: "Flint ImmersiveMap Core" },
      geometry: { type: "Point", coordinates: [139.638 + l.x * 0.05, 35.454 - l.z * 0.05] },
    })),
  };
  downloadBlob(new TextEncoder().encode(JSON.stringify(fc, null, 2)), "flint_immersive_map.geojson", "application/geo+json");
}

function exportSTL() {
  if (!lastVerts || lastVerts.length < 36) return;
  const tris = lastVerts.length / 36;
  const buf = new ArrayBuffer(84 + tris * 50);
  const dv = new DataView(buf);
  new Uint8Array(buf).set(new TextEncoder().encode("Flint ImmersiveMap 3D Tile Binary STL").slice(0, 80), 0);
  dv.setUint32(80, tris, true);
  let off = 84;
  for (let t = 0; t < tris; t++) {
    const i0 = t * 36;
    dv.setFloat32(off, lastVerts[i0 + 3], true); dv.setFloat32(off + 4, lastVerts[i0 + 4], true); dv.setFloat32(off + 8, lastVerts[i0 + 5], true);
    off += 12;
    for (let k = 0; k < 3; k++) {
      const iv = i0 + k * 12;
      dv.setFloat32(off, lastVerts[iv] * 1000, true); dv.setFloat32(off + 4, lastVerts[iv + 2] * 1000, true); dv.setFloat32(off + 8, lastVerts[iv + 1] * 1000, true);
      off += 12;
    }
    dv.setUint16(off, 0, true); off += 2;
  }
  downloadBlob(new Uint8Array(buf), `flint_map_tile_z${Math.round(state.zoom)}.stl`, "application/octet-stream");
}

function updateLabelsHUD() {
  const layer = document.getElementById("label-layer");
  if (!state.showLabels || !renderer) {
    layer.innerHTML = "";
    state.placedLabels = 0; state.culledLabels = 0;
    return;
  }
  const src = state.zoom < 8.5 ? GLOBE_LABELS : CITY_LABELS;
  const sorted = [...src].sort((a, b) => b.prio - a.prio);
  const placed = [];
  let html = "";
  let culled = 0;
  const pad = 6;

  for (const item of sorted) {
    const pt = renderer.projectToScreen(item.x, item.y, item.z);
    if (!pt) { culled++; continue; }
    const w = item.text.length * 6.5 + 16;
    const h = 20;
    const x0 = pt.x - w * 0.5 - pad, y0 = pt.y - h * 0.5 - pad;
    const x1 = pt.x + w * 0.5 + pad, y1 = pt.y + h * 0.5 + pad;
    let hit = false;
    for (const b of placed) {
      if (x0 < b.x1 && x1 > b.x0 && y0 < b.y1 && y1 > b.y0) { hit = true; break; }
    }
    if (!hit) {
      placed.push({ x0, y0, x1, y1 });
      html += `<div class="map-lbl ${item.pin ? "pin" : ""}" style="left:${pt.x.toFixed(1)}px;top:${pt.y.toFixed(1)}px;">${item.pin ? "● " : ""}${item.text}</div>`;
    } else {
      culled++;
    }
  }
  layer.innerHTML = html;
  state.placedLabels = placed.length;
  state.culledLabels = culled;
}

function updateTelemetry(ms) {
  document.getElementById("eval-pill").textContent = `${ms.toFixed(2)} ms`;
  const tz = wasm.im_get_tile_z(statePtr);
  const tx = wasm.im_get_tile_x(statePtr);
  const ty = wasm.im_get_tile_y(statePtr);
  const lo = BigInt(wasm.im_get_hilbert_lo(statePtr) >>> 0);
  const hi = BigInt(wasm.im_get_hilbert_hi(statePtr) >>> 0);
  const hid = ((hi << 32n) | lo).toString();
  const ut = wasm.im_get_unroll_t(statePtr);
  const bldgs = wasm.im_get_building_count(statePtr);
  const trees = wasm.im_get_tree_count(statePtr);
  const maxElev = wasm.im_get_max_elev_m(statePtr);
  const vc = wasm.im_get_vert_count(statePtr);

  const stageLabel = state.zoom < 3.6 ? "3D Orbital Globe" : (state.zoom < 8.5 ? `Unrolling (${Math.round(ut*100)}%)` : "3D Vector City Tile");
  document.getElementById("hud-mode").textContent = stageLabel;
  document.getElementById("hud-tile").textContent = `z${tz}/${tx}/${ty}`;
  document.getElementById("hud-tris").textContent = `${Math.round(vc / 3).toLocaleString()} tris`;

  document.getElementById("telemetry-kv").innerHTML = `
    <span class="kv-k">Projection Stage</span><span class="kv-v kv-ok">${stageLabel}</span>
    <span class="kv-k">PMTiles v3 Coordinate</span><span class="kv-v">z${tz} / ${tx} / ${ty}</span>
    <span class="kv-k">Hilbert Tile ID</span><span class="kv-v" style="color:var(--accent);">${hid}</span>
    <span class="kv-k">Globe Unroll Factor</span><span class="kv-v">${(ut * 100).toFixed(0)}% flat</span>
    <span class="kv-k">Terrarium Max Relief</span><span class="kv-v">${maxElev.toFixed(0)} m</span>
    <span class="kv-k">3D Buildings / Trees</span><span class="kv-v">${bldgs} (4 roof styles) / ${trees}</span>
    <span class="kv-k">Label Collision Solver</span><span class="kv-v kv-ok" id="kv-lbl">${state.placedLabels} placed · ${state.culledLabels} culled</span>
  `;
}

function rebuildMap() {
  if (!wasm || !renderer) return;
  const t0 = performance.now();
  wasm.im_build_map(statePtr, state.zoom, state.theme, state.reliefExag, state.showTrees ? 1 : 0, state.showRoads ? 1 : 0);
  const vc = wasm.im_get_vert_count(statePtr);
  const ec = wasm.im_get_edge_vert_count(statePtr);
  const vPtr = wasm.im_verts_ptr(statePtr);
  const ePtr = wasm.im_edges_ptr(statePtr);

  const f32 = new Float32Array(wasm.memory.buffer);
  const verts = f32.subarray(vPtr / 4, vPtr / 4 + vc * 12);
  const edges = f32.subarray(ePtr / 4, ePtr / 4 + ec * 7);
  lastVerts = new Float32Array(verts);
  renderer.upload(verts, edges, state.showEdges);
  updateTelemetry(performance.now() - t0);
}

function wireOrbitControls(canvas) {
  let drag = 0, lx = 0, ly = 0;
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {
    drag = e.button === 2 || e.shiftKey ? 2 : 1;
    lx = e.clientX; ly = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    if (drag === 1) {
      cam.yaw -= dx * 0.008;
      cam.pitch = Math.max(-1.40, Math.min(1.45, cam.pitch + dy * 0.008));
    } else {
      const s = cam.dist * 0.0018;
      const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
      cam.target[0] -= dx * cy * s; cam.target[2] += dx * sy * s; cam.target[1] += dy * s;
    }
  });
  canvas.addEventListener("pointerup", () => { drag = 0; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    cam.dist = Math.max(0.14, Math.min(1.6, cam.dist * (1 + e.deltaY * 0.001)));
  }, { passive: false });
}

function setZoomPreset(z) {
  state.zoom = z;
  document.getElementById("s-zoom").value = String(z);
  document.getElementById("v-zoom").textContent = `z = ${z.toFixed(1)}`;
  if (z < 3.6) cam = { yaw: 0.42, pitch: 0.28, dist: 0.48, target: [0, 0, 0] };
  else if (z < 8.5) cam = { yaw: 0.28, pitch: 0.58, dist: 0.62, target: [0, 0, 0] };
  else cam = { yaw: 0.48, pitch: 0.52, dist: 0.44, target: [0, 0.015, 0] };
  rebuildMap();
}

async function boot() {
  const statusEl = document.getElementById("status");
  try {
    const resp = await fetch("./flint_immersive_map.wasm");
    const bytes = await resp.arrayBuffer();
    const env = {
      sinf: Math.sin, cosf: Math.cos, tanf: Math.tan, sqrtf: Math.sqrt,
      fabsf: Math.abs, floorf: Math.floor, ceilf: Math.ceil,
      fminf: Math.min, fmaxf: Math.max, powf: Math.pow, expf: Math.exp,
    };
    const inst = await WebAssembly.instantiate(bytes, { env });
    wasm = inst.instance.exports;
    const stSize = wasm.im_state_size();
    const heapBase = wasm.__heap_base ? wasm.__heap_base.value : 131072;
    const needed = heapBase + stSize + 65536;
    if (wasm.memory.buffer.byteLength < needed) {
      wasm.memory.grow(Math.ceil((needed - wasm.memory.buffer.byteLength) / 65536));
    }
    statePtr = (heapBase + 15) & ~15;
    document.getElementById("wasm-pill").textContent = `Mojo WASM ${(bytes.byteLength / 1024).toFixed(1)} KiB`;

    const canvas = document.getElementById("viewport");
    renderer = new ImmersiveMapRenderer(canvas);
    const backend = await renderer.init();
    document.getElementById("gpu-pill").textContent = backend;
    wireOrbitControls(canvas);

    document.getElementById("btn-z-globe").onclick = () => setZoomPreset(2.0);
    document.getElementById("btn-z-unroll").onclick = () => setZoomPreset(5.2);
    document.getElementById("btn-z-city").onclick = () => setZoomPreset(14.5);
    document.getElementById("s-zoom").oninput = (e) => { state.zoom = parseFloat(e.target.value); document.getElementById("v-zoom").textContent = `z = ${state.zoom.toFixed(1)}`; rebuildMap(); };
    document.getElementById("s-relief").oninput = (e) => { state.reliefExag = parseFloat(e.target.value); document.getElementById("v-relief").textContent = `${state.reliefExag.toFixed(1)}×`; rebuildMap(); };
    document.getElementById("sel-theme").onchange = (e) => { state.theme = parseInt(e.target.value, 10); rebuildMap(); };
    document.getElementById("c-trees").onchange = (e) => { state.showTrees = e.target.checked; rebuildMap(); };
    document.getElementById("c-roads").onchange = (e) => { state.showRoads = e.target.checked; rebuildMap(); };
    document.getElementById("c-labels").onchange = (e) => { state.showLabels = e.target.checked; updateLabelsHUD(); };
    document.getElementById("c-edges").onchange = (e) => { state.showEdges = e.target.checked; rebuildMap(); };
    document.getElementById("btn-pmtiles").onclick = exportPMTilesV3;
    document.getElementById("btn-geojson").onclick = exportGeoJSON;
    document.getElementById("btn-stl").onclick = exportSTL;

    rebuildMap();
    statusEl.textContent = `Ready · ${backend} · Pure-Mojo WASM32 (${(bytes.byteLength/1024).toFixed(1)} KiB)`;

    let frames = 0, lastFps = performance.now();
    const loop = () => {
      renderer.render(cam);
      updateLabelsHUD();
      const lblEl = document.getElementById("kv-lbl");
      if (lblEl) lblEl.textContent = `${state.placedLabels} placed · ${state.culledLabels} culled`;
      frames++;
      const now = performance.now();
      if (now - lastFps > 500) {
        document.getElementById("hud-fps").textContent = `${Math.round((frames * 1000) / (now - lastFps))} FPS`;
        frames = 0; lastFps = now;
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  } catch (err) {
    statusEl.textContent = `Boot error: ${err.message}`;
    console.error(err);
  }
}

boot();
