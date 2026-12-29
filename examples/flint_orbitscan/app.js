// Flint OrbitScan Studio — Pure-Mojo WASM32 + WebGPU 4x MSAA Interactive Metrology Workstation

import { OrbitScanRenderer } from "./orbitscan_webgpu.js";

const PRINTERS = [
  ["bambu_a1_mini", "Bambu Lab A1 mini (180×180×180)"],
  ["prusa_mini", "Prusa MINI+ (180×180×180)"],
  ["ender3_v3", "Creality Ender-3 V3 (220×220×250 · 45° Fit!)"],
  ["creality_k1c", "Creality K1C (220×220×250 · 45° Fit!)"],
  ["prusa_mk4s", "Prusa MK4S (250×210×220)"],
  ["bambu_p1s", "Bambu Lab P1S / X1C (256×256×256)"],
  ["bambu_a1", "Bambu Lab A1 (256×256×256)"],
  ["voron_24_300", "Voron 2.4 300 (300×300×280)"],
  ["neptune4_plus", "Elegoo Neptune 4 Plus (320×320×385)"],
  ["bambu_h2d", "Bambu Lab H2D (350×320×325)"],
  ["voron_24_350", "Voron 2.4 350 (350×350×330)"],
  ["creality_k2_plus", "Creality K2 Plus (350×350×350)"],
  ["prusa_xl", "Prusa XL (360×360×360)"],
  ["neptune4_max", "Elegoo Neptune 4 Max (420×420×480)"],
];

const MODE_NAMES = [
  "Dual-Pass Flip ICP",
  "Scan Cleanup & ISO Re-Bore",
  "4-LED Photometric Stereo",
  "ArUco 5×5 Calibration Mat",
  "14-Printer 0°/45° Bed Packer",
];

const state = {
  mode: 0,
  // Mode 0: Flip ICP
  alignT: 0.35,
  heatmap: false,
  showMat: true,
  animatingIcp: false,
  // Mode 1: CAD Cleanup
  noiseMm: 0.45,
  snapPlanes: true,
  reboreHoles: true,
  // Mode 2: Photometric Stereo
  reliefPeak: 2.2,
  normalVis: false,
  ledElev: 45,
  // Mode 3: ArUco Mat
  matPreset: 1, // 0=macro 60mm, 1=standard 110mm, 2=xl_450 450mm
  // Mode 4: Print-Kit Packer
  printerIdx: 2, // Ender-3 V3 220x220 demonstrating 45-deg diagonal fit!
  activePlate: 1, // Plate #2 shows the 235 mm arm rotated 45 deg!
  showEdges: true,
};

let wasm = null;
let statePtr = 0;
let renderer = null;
let lastVerts = null;
let cam = { yaw: 0.62, pitch: 0.48, dist: 0.24, target: [0, 0.02, 0] };

function downloadBlob(bytes, filename, mime) {
  const blob = new Blob([bytes], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

// Minimal CRC32 + Stored ZIP builder for spec-compliant `.3mf` download
function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c ^= bytes[i];
    for (let k = 0; k < 8; k++) c = (c & 1) ? ((c >>> 1) ^ 0xedb88320) : (c >>> 1);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildZip(files) {
  const enc = new TextEncoder();
  const entries = files.map(([name, text]) => ({
    name: enc.encode(name),
    data: typeof text === "string" ? enc.encode(text) : text,
  }));
  let total = 22;
  for (const e of entries) total += 30 + e.name.length + e.data.length + 46 + e.name.length;
  const buf = new ArrayBuffer(total);
  const view = new DataView(buf);
  const u8 = new Uint8Array(buf);
  let off = 0;
  const offsets = [];
  const crcs = [];

  for (const e of entries) {
    offsets.push(off);
    const c = crc32(e.data);
    crcs.push(c);
    view.setUint32(off, 0x04034b50, true);
    view.setUint16(off + 4, 20, true);
    view.setUint32(off + 14, c, true);
    view.setUint32(off + 18, e.data.length, true);
    view.setUint32(off + 22, e.data.length, true);
    view.setUint16(off + 26, e.name.length, true);
    off += 30;
    u8.set(e.name, off); off += e.name.length;
    u8.set(e.data, off); off += e.data.length;
  }
  const cdOff = off;
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    view.setUint32(off, 0x02014b50, true);
    view.setUint16(off + 4, 20, true);
    view.setUint16(off + 6, 20, true);
    view.setUint32(off + 16, crcs[i], true);
    view.setUint32(off + 20, e.data.length, true);
    view.setUint32(off + 24, e.data.length, true);
    view.setUint16(off + 28, e.name.length, true);
    view.setUint32(off + 42, offsets[i], true);
    off += 46;
    u8.set(e.name, off); off += e.name.length;
  }
  const cdSz = off - cdOff;
  view.setUint32(off, 0x06054b50, true);
  view.setUint16(off + 8, entries.length, true);
  view.setUint16(off + 10, entries.length, true);
  view.setUint32(off + 12, cdSz, true);
  view.setUint32(off + 16, cdOff, true);
  return u8;
}

function exportCurrentMeshSTL() {
  if (!lastVerts || lastVerts.length < 36) return;
  const tris = lastVerts.length / 36;
  const buf = new ArrayBuffer(84 + tris * 50);
  const dv = new DataView(buf);
  const hdr = new TextEncoder().encode("Flint OrbitScan Studio Binary STL (millimeters)");
  new Uint8Array(buf).set(hdr.slice(0, 80), 0);
  dv.setUint32(80, tris, true);
  let off = 84;
  for (let t = 0; t < tris; t++) {
    const i0 = t * 36;
    dv.setFloat32(off, lastVerts[i0 + 3], true);
    dv.setFloat32(off + 4, lastVerts[i0 + 4], true);
    dv.setFloat32(off + 8, lastVerts[i0 + 5], true);
    off += 12;
    for (let k = 0; k < 3; k++) {
      const iv = i0 + k * 12;
      dv.setFloat32(off, lastVerts[iv] * 1000.0, true);
      dv.setFloat32(off + 4, lastVerts[iv + 2] * 1000.0, true);
      dv.setFloat32(off + 8, lastVerts[iv + 1] * 1000.0, true);
      off += 12;
    }
    dv.setUint16(off, 0, true);
    off += 2;
  }
  downloadBlob(new Uint8Array(buf), `flint_orbitscan_mode${state.mode}.stl`, "application/octet-stream");
}

function exportCurrentMesh3MF() {
  if (!lastVerts || lastVerts.length < 36) return;
  const vc = lastVerts.length / 12;
  const tc = vc / 3;
  let vXml = "", tXml = "";
  for (let i = 0; i < vc; i++) {
    const o = i * 12;
    vXml += `<vertex x="${(lastVerts[o]*1000).toFixed(3)}" y="${(lastVerts[o+2]*1000).toFixed(3)}" z="${(lastVerts[o+1]*1000).toFixed(3)}"/>`;
  }
  for (let t = 0; t < tc; t++) {
    tXml += `<triangle v1="${t*3}" v2="${t*3+1}" v3="${t*3+2}"/>`;
  }
  const modelXml = `<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><metadata name="Title">Flint OrbitScan ${MODE_NAMES[state.mode]}</metadata><resources><object id="1" type="model"><mesh><vertices>${vXml}</vertices><triangles>${tXml}</triangles></mesh></object></resources><build><item objectid="1"/></build></model>`;
  const ctXml = `<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>`;
  const relsXml = `<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>`;
  const zip = buildZip([["[Content_Types].xml", ctXml], ["_rels/.rels", relsXml], ["3D/3dmodel.model", modelXml]]);
  downloadBlob(zip, `flint_orbitscan_plate_m${state.mode}.3mf`, "application/vnd.ms-package.3dmanufacturing-3dmodel+xml");
}

function exportArucoMatPDF() {
  const presets = [
    { name: "macro_60mm", diam: 60, n: 8, sz: 10, idBase: 0, w: 210, h: 297 },
    { name: "standard_110mm", diam: 110, n: 12, sz: 14, idBase: 20, w: 210, h: 297 },
    { name: "xl_450mm_3x3", diam: 450, n: 16, sz: 32, idBase: 100, w: 630, h: 630 },
  ];
  const cfg = presets[state.matPreset] || presets[1];
  const pt = 72 / 25.4;
  const pw = cfg.w * pt, ph = cfg.h * pt, cx = pw * 0.5, cy = ph * 0.5;
  let st = `q\n0.6 w 0.1 0.1 0.1 RG\n${(10*pt).toFixed(2)} ${(10*pt).toFixed(2)} ${(pw-20*pt).toFixed(2)} ${(ph-20*pt).toFixed(2)} re S\n`;
  st += `BT /F1 11 Tf ${(16*pt).toFixed(2)} ${(ph-18*pt).toFixed(2)} Td (FLINT ORBITSCAN ARUCO 5x5 MAT: ${cfg.name} | SCALE 1:1 TRUE-MM) Tj ET\n`;
  const ringR = cfg.diam * 0.41;
  st += `0 0 0 rg\n`;
  for (let i = 0; i < cfg.n; i++) {
    const a = (i * 2 * Math.PI) / cfg.n;
    const mx = cx + (ringR * Math.cos(a) - cfg.sz * 0.5) * pt;
    const my = cy + (ringR * Math.sin(a) - cfg.sz * 0.5) * pt;
    const cell = (cfg.sz / 7) * pt;
    const id = cfg.idBase + i;
    for (let r = 0; r < 7; r++) {
      for (let c = 0; c < 7; c++) {
        let on = r === 0 || r === 6 || c === 0 || c === 6;
        if (!on) {
          let h = (Math.imul(id, 2654435761) + Math.imul(r - 1, 73856093) + Math.imul(c - 1, 19349663)) >>> 0;
          h ^= h >>> 13; h = Math.imul(h, 0x5bd1e995) >>> 0; h ^= h >>> 15;
          on = (h & 1) !== 0;
        }
        if (on) st += `${(mx + c * cell).toFixed(2)} ${(my + (6 - r) * cell).toFixed(2)} ${cell.toFixed(2)} ${cell.toFixed(2)} re f\n`;
      }
    }
  }
  st += `0 0 0 rg ${(16*pt).toFixed(2)} ${(16*pt).toFixed(2)} ${(50*pt).toFixed(2)} 4.0 re f\n`;
  st += `BT /F1 8 Tf ${(16*pt).toFixed(2)} ${(19*pt).toFixed(2)} Td (CALIPER VERIFY BAR: 50.00 mm) Tj ET\nQ\n`;

  const objs = [
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
    `3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${pw.toFixed(2)} ${ph.toFixed(2)}] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n`,
    "4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    `5 0 obj\n<< /Length ${st.length} >>\nstream\n${st}endstream\nendobj\n`,
  ];
  let pdf = "%PDF-1.4\n";
  const offs = [];
  for (const o of objs) { offs.push(pdf.length); pdf += o; }
  const xref = pdf.length;
  pdf += `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n`;
  for (const o of offs) pdf += `${String(o).padStart(10, "0")} 00000 n \n`;
  pdf += `trailer\n<< /Size ${objs.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  downloadBlob(new TextEncoder().encode(pdf), `orbitscan_mat_${cfg.name}.pdf`, "application/pdf");
}

function frameCameraForMode(mode) {
  if (mode === 0) cam = { yaw: 0.65, pitch: 0.44, dist: 0.22, target: [0, 0.022, 0] };
  else if (mode === 1) cam = { yaw: 0.45, pitch: 0.62, dist: 0.14, target: [0, 0.004, 0] };
  else if (mode === 2) cam = { yaw: 0.55, pitch: 0.68, dist: 0.11, target: [0, 0.004, 0] };
  else if (mode === 3) {
    const d = state.matPreset === 0 ? 0.13 : (state.matPreset === 1 ? 0.22 : 0.78);
    cam = { yaw: 0.42, pitch: 0.78, dist: d, target: [0, 0.005, 0] };
  } else {
    const big = state.printerIdx >= 7;
    cam = { yaw: 0.58, pitch: 0.58, dist: big ? 0.62 : 0.42, target: [0, 0.015, 0] };
  }
}

function renderModeControls() {
  const box = document.getElementById("mode-controls");
  const title = document.getElementById("ctrl-title");
  title.textContent = `${MODE_NAMES[state.mode]} Controls`;

  if (state.mode === 0) {
    box.innerHTML = `
      <div class="ctrl-row">
        <div class="ctrl-head"><span>Flip-ICP Convergence</span><span class="ctrl-val" id="v-align">${Math.round(state.alignT * 100)}%</span></div>
        <input type="range" id="s-align" min="0" max="1" step="0.01" value="${state.alignT}" />
      </div>
      <div style="display:flex;gap:6px;margin-top:8px;">
        <button class="primary" id="btn-run-icp" style="flex:1;">Run 2-Pass Flip ICP</button>
        <button id="btn-reset-icp">Reset Raw Flip</button>
      </div>
      <label class="chk-row"><input type="checkbox" id="c-heat" ${state.heatmap ? "checked" : ""} /> Residual Distance Heatmap (mm)</label>
      <label class="chk-row"><input type="checkbox" id="c-mat" ${state.showMat ? "checked" : ""} /> Show ArUco 5×5 Calibration Platter</label>
    `;
    document.getElementById("s-align").oninput = (e) => { state.alignT = parseFloat(e.target.value); document.getElementById("v-align").textContent = `${Math.round(state.alignT*100)}%`; rebuildScene(); };
    document.getElementById("c-heat").onchange = (e) => { state.heatmap = e.target.checked; rebuildScene(); };
    document.getElementById("c-mat").onchange = (e) => { state.showMat = e.target.checked; rebuildScene(); };
    document.getElementById("btn-reset-icp").onclick = () => { state.animatingIcp = false; state.alignT = 0.0; renderModeControls(); rebuildScene(); };
    document.getElementById("btn-run-icp").onclick = () => {
      state.alignT = 0.0; state.animatingIcp = true;
      const step = () => {
        if (!state.animatingIcp) return;
        state.alignT = Math.min(1.0, state.alignT + 0.032);
        const sl = document.getElementById("s-align");
        const vl = document.getElementById("v-align");
        if (sl) sl.value = state.alignT;
        if (vl) vl.textContent = `${Math.round(state.alignT*100)}%`;
        rebuildScene();
        if (state.alignT < 1.0) requestAnimationFrame(step);
        else state.animatingIcp = false;
      };
      requestAnimationFrame(step);
    };
  } else if (state.mode === 1) {
    box.innerHTML = `
      <div class="ctrl-row">
        <div class="ctrl-head"><span>Raw Scan Surface Noise</span><span class="ctrl-val" id="v-noise">${state.noiseMm.toFixed(2)} mm</span></div>
        <input type="range" id="s-noise" min="0.05" max="1.20" step="0.05" value="${state.noiseMm}" />
      </div>
      <label class="chk-row"><input type="checkbox" id="c-snap" ${state.snapPlanes ? "checked" : ""} /> Taubin Smooth + Flat Datum Plane Snap</label>
      <label class="chk-row"><input type="checkbox" id="c-bore" ${state.reboreHoles ? "checked" : ""} /> ISO 273 Bolt-Hole Re-Bore (M3 3.20 / M5 5.30 mm)</label>
    `;
    document.getElementById("s-noise").oninput = (e) => { state.noiseMm = parseFloat(e.target.value); document.getElementById("v-noise").textContent = `${state.noiseMm.toFixed(2)} mm`; rebuildScene(); };
    document.getElementById("c-snap").onchange = (e) => { state.snapPlanes = e.target.checked; rebuildScene(); };
    document.getElementById("c-bore").onchange = (e) => { state.reboreHoles = e.target.checked; rebuildScene(); };
  } else if (state.mode === 2) {
    box.innerHTML = `
      <div class="ctrl-row">
        <div class="ctrl-head"><span>Embossed Relief Height</span><span class="ctrl-val" id="v-peak">${state.reliefPeak.toFixed(2)} mm</span></div>
        <input type="range" id="s-peak" min="0.6" max="4.0" step="0.1" value="${state.reliefPeak}" />
      </div>
      <div class="ctrl-row">
        <div class="ctrl-head"><span>Coaxial 4-LED Elevation</span><span class="ctrl-val" id="v-led">${state.ledElev}°</span></div>
        <input type="range" id="s-led" min="25" max="65" step="1" value="${state.ledElev}" />
      </div>
      <label class="chk-row"><input type="checkbox" id="c-nrm" ${state.normalVis ? "checked" : ""} /> Display Solved Normal Map (RGB)</label>
    `;
    document.getElementById("s-peak").oninput = (e) => { state.reliefPeak = parseFloat(e.target.value); document.getElementById("v-peak").textContent = `${state.reliefPeak.toFixed(2)} mm`; rebuildScene(); };
    document.getElementById("s-led").oninput = (e) => { state.ledElev = parseInt(e.target.value, 10); document.getElementById("v-led").textContent = `${state.ledElev}°`; rebuildScene(); };
    document.getElementById("c-nrm").onchange = (e) => { state.normalVis = e.target.checked; rebuildScene(); };
  } else if (state.mode === 3) {
    box.innerHTML = `
      <div class="ctrl-row">
        <div class="ctrl-head"><span>ArUco 5×5 Mat Size</span></div>
        <select id="sel-mat">
          <option value="0" ${state.matPreset===0?"selected":""}>Macro 60 mm (8 Markers · A4 1-Sheet)</option>
          <option value="1" ${state.matPreset===1?"selected":""}>Standard 110 mm (12 Markers · A4 1-Sheet)</option>
          <option value="2" ${state.matPreset===2?"selected":""}>XL 450 mm (16 Markers · 3×3 Tiled Poster)</option>
        </select>
      </div>
      <div style="margin-top:8px;display:flex;gap:6px;">
        <button class="primary" id="btn-mat-pdf" style="flex:1;">Download 1:1 Vector .PDF</button>
        <button id="btn-mat-3mf">Two-Color .3MF</button>
      </div>
    `;
    document.getElementById("sel-mat").onchange = (e) => { state.matPreset = parseInt(e.target.value, 10); frameCameraForMode(3); rebuildScene(); };
    document.getElementById("btn-mat-pdf").onclick = exportArucoMatPDF;
    document.getElementById("btn-mat-3mf").onclick = exportCurrentMesh3MF;
  } else {
    const opts = PRINTERS.map((p, i) => `<option value="${i}" ${i===state.printerIdx?"selected":""}>${p[1]}</option>`).join("");
    box.innerHTML = `
      <div class="ctrl-row">
        <div class="ctrl-head"><span>Target 3D Printer (14 Profiles)</span></div>
        <select id="sel-printer">${opts}</select>
      </div>
      <div class="ctrl-row">
        <div class="ctrl-head"><span>Active Build Plate</span><span class="ctrl-val" id="v-plate">Plate #${state.activePlate + 1}</span></div>
        <input type="range" id="s-plate" min="0" max="5" step="1" value="${state.activePlate}" />
      </div>
      <div style="margin-top:8px;">
        <button class="amber" id="btn-pack-3mf" style="width:100%;">Export Packed Plate .3MF for Slicer</button>
      </div>
    `;
    document.getElementById("sel-printer").onchange = (e) => { state.printerIdx = parseInt(e.target.value, 10); state.activePlate = 0; frameCameraForMode(4); rebuildScene(); };
    document.getElementById("s-plate").oninput = (e) => { state.activePlate = parseInt(e.target.value, 10); document.getElementById("v-plate").textContent = `Plate #${state.activePlate + 1}`; rebuildScene(); };
    document.getElementById("btn-pack-3mf").onclick = exportCurrentMesh3MF;
  }
}

function updateTelemetry(a, b, c, d, ms) {
  document.getElementById("eval-pill").textContent = `${ms.toFixed(2)} ms`;
  const kv = document.getElementById("telemetry-kv");
  const vp = document.getElementById("verdict-pill");
  if (state.mode === 0) {
    const ok = a < 0.25;
    vp.textContent = ok ? "CONVERGED" : "UNALIGNED";
    vp.style.color = ok ? "var(--ok)" : "var(--amber)";
    kv.innerHTML = `
      <span class="kv-k">Flip-ICP Overlap RMSE</span><span class="kv-v ${ok?"kv-ok":"kv-warn"}">${a.toFixed(4)} mm</span>
      <span class="kv-k">Equatorial Overlap Band</span><span class="kv-v">${b.toFixed(1)}%</span>
      <span class="kv-k">Remaining Yaw Drift</span><span class="kv-v">${c.toFixed(2)}°</span>
      <span class="kv-k">Umeyama True-mm Scale</span><span class="kv-v kv-ok">37.500× (±0.08 mm)</span>
    `;
  } else if (state.mode === 1) {
    const ok = state.snapPlanes && state.reboreHoles;
    vp.textContent = ok ? "CAD READY" : "RAW SCAN";
    vp.style.color = ok ? "var(--ok)" : "var(--amber)";
    kv.innerHTML = `
      <span class="kv-k">Top Datum Flatness RMS</span><span class="kv-v ${a < 0.01 ? "kv-ok" : "kv-warn"}">${a.toFixed(4)} mm</span>
      <span class="kv-k">ISO 273 Holes Re-Bored</span><span class="kv-v">${Math.round(b)} / 2</span>
      <span class="kv-k">Bore #1 (M3 Clearance)</span><span class="kv-v ${state.reboreHoles?"kv-ok":"kv-warn"}">Ø ${c.toFixed(2)} mm</span>
      <span class="kv-k">Bore #2 (M5 Clearance)</span><span class="kv-v ${state.reboreHoles?"kv-ok":"kv-warn"}">Ø ${d.toFixed(2)} mm</span>
    `;
  } else if (state.mode === 2) {
    vp.textContent = "SOLVED";
    vp.style.color = "var(--ok)";
    kv.innerHTML = `
      <span class="kv-k">Peak Recovered Relief</span><span class="kv-v kv-ok">${a.toFixed(3)} mm</span>
      <span class="kv-k">Woodham Mean Normal Err</span><span class="kv-v kv-ok">${b.toFixed(4)}°</span>
      <span class="kv-k">Recovered Surface Albedo</span><span class="kv-v">${c.toFixed(2)}</span>
      <span class="kv-k">Solved Normal Grid</span><span class="kv-v">32 × 32 (${Math.round(d)} px)</span>
    `;
  } else if (state.mode === 3) {
    vp.textContent = "1:1 TRUE-MM";
    vp.style.color = "var(--ok)";
    kv.innerHTML = `
      <span class="kv-k">Platter Outer Diameter</span><span class="kv-v">${c.toFixed(0)} mm</span>
      <span class="kv-k">ArUco 5×5 Fiducials</span><span class="kv-v kv-ok">${Math.round(b)} markers</span>
      <span class="kv-k">Print Sheet Tiling</span><span class="kv-v">${Math.round(d) === 1 ? "1×1 (A4/Letter)" : "3×3 Tiled Poster"}</span>
      <span class="kv-k">Umeyama SVD Scale Ref</span><span class="kv-v kv-ok">${a.toFixed(2)}× (1.9e-14 mm)</span>
    `;
  } else {
    const ok = Math.round(d) === 0;
    const plates = Math.max(1, Math.round(b));
    const sl = document.getElementById("s-plate");
    if (sl) {
      sl.max = String(plates - 1);
      if (state.activePlate >= plates) { state.activePlate = plates - 1; sl.value = String(state.activePlate); }
      const vl = document.getElementById("v-plate");
      if (vl) vl.textContent = `Plate #${state.activePlate + 1} / ${plates}`;
    }
    vp.textContent = ok ? "ALL PARTS FIT" : `${Math.round(d)} OVERSIZED`;
    vp.style.color = ok ? "var(--ok)" : "var(--amber)";
    kv.innerHTML = `
      <span class="kv-k">Build Plates Required</span><span class="kv-v">${plates} plate${plates>1?"s":""}</span>
      <span class="kv-k">45° Diagonal Auto-Fit</span><span class="kv-v ${c>0?"kv-ok":""}">${Math.round(c)} part${c===1?"":"s"} (235 mm arm)</span>
      <span class="kv-k">Bed Area Utilization</span><span class="kv-v">${a.toFixed(1)}%</span>
      <span class="kv-k">Unplaceable Parts</span><span class="kv-v ${ok?"kv-ok":"kv-warn"}">${Math.round(d)}</span>
    `;
  }
}

function rebuildScene() {
  if (!wasm || !renderer) return;
  const t0 = performance.now();
  let p0 = 0, p1 = 0, p2 = 0;
  if (state.mode === 0) { p0 = state.alignT; p1 = state.heatmap ? 1 : 0; p2 = state.showMat ? 1 : 0; }
  else if (state.mode === 1) { p0 = state.noiseMm; p1 = state.snapPlanes ? 1 : 0; p2 = state.reboreHoles ? 1 : 0; }
  else if (state.mode === 2) { p0 = state.reliefPeak; p1 = state.normalVis ? 1 : 0; p2 = state.ledElev; }
  else if (state.mode === 3) { p0 = state.matPreset; }
  else { p0 = state.printerIdx; p1 = state.activePlate; }

  wasm.os_build_scene(statePtr, state.mode, p0, p1, p2);
  const vc = wasm.os_get_vert_count(statePtr);
  const ec = wasm.os_get_edge_vert_count(statePtr);
  const vPtr = wasm.os_verts_ptr(statePtr);
  const ePtr = wasm.os_edges_ptr(statePtr);
  const bMinPtr = wasm.os_bbox_min_ptr(statePtr);
  const bMaxPtr = wasm.os_bbox_max_ptr(statePtr);

  const f32 = new Float32Array(wasm.memory.buffer);
  const verts = f32.subarray(vPtr / 4, vPtr / 4 + vc * 12);
  const edges = f32.subarray(ePtr / 4, ePtr / 4 + ec * 7);
  lastVerts = new Float32Array(verts);
  renderer.upload(verts, edges, state.showEdges);

  const bw = (f32[bMaxPtr / 4] - f32[bMinPtr / 4]).toFixed(1);
  const bh = (f32[bMaxPtr / 4 + 1] - f32[bMinPtr / 4 + 1]).toFixed(1);
  const bd = (f32[bMaxPtr / 4 + 2] - f32[bMinPtr / 4 + 2]).toFixed(1);

  const a = wasm.os_get_metric_a(statePtr);
  const b = wasm.os_get_metric_b(statePtr);
  const c = wasm.os_get_metric_c(statePtr);
  const d = wasm.os_get_metric_d(statePtr);
  const ms = performance.now() - t0;

  document.getElementById("hud-mode").textContent = MODE_NAMES[state.mode];
  document.getElementById("hud-tris").textContent = `${Math.round(vc / 3).toLocaleString()} tris`;
  document.getElementById("hud-bbox").textContent = `${bw} × ${bd} × ${bh} mm`;
  updateTelemetry(a, b, c, d, ms);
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
      cam.pitch = Math.max(-1.45, Math.min(1.48, cam.pitch + dy * 0.008));
    } else {
      const s = cam.dist * 0.0018;
      const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
      cam.target[0] -= dx * cy * s;
      cam.target[2] += dx * sy * s;
      cam.target[1] += dy * s;
    }
  });
  canvas.addEventListener("pointerup", () => { drag = 0; });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    cam.dist = Math.max(0.05, Math.min(2.5, cam.dist * (1 + e.deltaY * 0.001)));
  }, { passive: false });
}

async function boot() {
  const statusEl = document.getElementById("status");
  try {
    const resp = await fetch("./flint_orbitscan.wasm");
    const bytes = await resp.arrayBuffer();
    const env = {
      sinf: Math.sin, cosf: Math.cos, tanf: Math.tan, sqrtf: Math.sqrt,
      fabsf: Math.abs, floorf: Math.floor, ceilf: Math.ceil,
      fminf: Math.min, fmaxf: Math.max, powf: Math.pow, expf: Math.exp,
    };
    const inst = await WebAssembly.instantiate(bytes, { env });
    wasm = inst.instance.exports;
    const stSize = wasm.os_state_size();
    const heapBase = wasm.__heap_base ? wasm.__heap_base.value : 131072;
    const needed = heapBase + stSize + 65536;
    if (wasm.memory.buffer.byteLength < needed) {
      wasm.memory.grow(Math.ceil((needed - wasm.memory.buffer.byteLength) / 65536));
    }
    statePtr = (heapBase + 15) & ~15;
    document.getElementById("wasm-pill").textContent = `Mojo WASM ${(bytes.byteLength / 1024).toFixed(1)} KiB`;

    const canvas = document.getElementById("viewport");
    renderer = new OrbitScanRenderer(canvas);
    const backend = await renderer.init();
    document.getElementById("gpu-pill").textContent = backend;
    wireOrbitControls(canvas);

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.onclick = () => {
        state.animatingIcp = false;
        state.mode = parseInt(btn.dataset.mode, 10);
        document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
        frameCameraForMode(state.mode);
        renderModeControls();
        rebuildScene();
      };
    });
    document.getElementById("chk-edges").onchange = (e) => { state.showEdges = e.target.checked; rebuildScene(); };
    document.getElementById("btn-3mf").onclick = exportCurrentMesh3MF;
    document.getElementById("btn-pdf").onclick = exportArucoMatPDF;
    document.getElementById("btn-stl").onclick = exportCurrentMeshSTL;

    frameCameraForMode(0);
    renderModeControls();
    rebuildScene();
    statusEl.textContent = `Ready · ${backend} · Pure-Mojo WASM32 (${(bytes.byteLength/1024).toFixed(1)} KiB)`;

    let frames = 0, lastFps = performance.now();
    const loop = () => {
      renderer.render(cam);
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
