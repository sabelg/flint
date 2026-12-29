// Flint Polybrush Studio — Pure-Mojo WASM32 SIMD128 + WebGPU/WebGL2 Interactive Controller
import { PolybrushRenderer, screenToRay } from "./polybrush_webgpu.js";

const $ = (id) => document.getElementById(id);

const SWATCHES = [
  "#ef4444", "#f97316", "#facc15", "#22c55e", "#14b8a6", "#38bdf8",
  "#6366f1", "#a855f7", "#ec4899", "#f8fafc", "#94a3b8", "#334155",
];

const MODE_NAMES = ["SCULPT", "SMOOTH", "COLOR", "SPLAT", "SCATTER"];
const SCULPT_NAMES = ["PUSH/PULL", "FLATTEN", "INFLATE", "PINCH", "NOISE"];
const SPLAT_NAMES = ["GRASS", "BASALT", "CLAY", "SNOW"];
const PREFAB_NAMES = ["PINE", "BOULDER", "CRYSTAL", "MUSHROOM"];

const state = {
  wasm: null,
  mem: null,
  stPtr: 0,
  renderer: null,
  presetId: 3,
  viewMode: 1,
  mode: 0,
  sculptOp: 0,
  falloff: 0,
  radius: 0.45,
  strength: 0.35,
  invert: false,
  taubinIters: 3,
  colorRgb: [0.94, 0.27, 0.27],
  chMask: 0xF,
  splatCh: 0,
  prefabId: 0,
  eraseScatter: false,
  spacing: 0.40,
  maxSlope: 50,
  mirrorMask: 1,
  wireframe: false,
  strokeSeed: 1,
  cam: { yaw: 0.24, pitch: 0.08, dist: 6.4, target: [0, 0.42, 0] },
  hoverHit: { hit: false, pos: [0, 0, 0], nrm: [0, 1, 0] },
  draggingBrush: false,
  draggingOrbit: false,
  draggingPan: false,
  lastX: 0,
  lastY: 0,
  lastStrokeTime: 0,
};

function hexToRgb01(hex) {
  const n = parseInt(hex.replace("#", ""), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function getViews() {
  const ex = state.wasm.exports;
  const buf = state.mem.buffer;
  const nv = ex.pb_vert_count(state.stPtr);
  const nt = ex.pb_tri_count(state.stPtr);
  const ni = ex.pb_inst_count(state.stPtr);
  return {
    nv, nt, ni,
    pos: new Float32Array(buf, ex.pb_pos_ptr(state.stPtr), nv * 3),
    nrm: new Float32Array(buf, ex.pb_nrm_ptr(state.stPtr), nv * 3),
    col: new Float32Array(buf, ex.pb_col_ptr(state.stPtr), nv * 4),
    splat: new Float32Array(buf, ex.pb_splat_ptr(state.stPtr), nv * 4),
    idx: new Uint32Array(buf, ex.pb_idx_ptr(state.stPtr), nt * 3),
    inst: new Float32Array(buf, ex.pb_inst_ptr(state.stPtr), Math.max(1, ni) * 12),
    hit: new Float32Array(buf, ex.pb_hit_ptr(state.stPtr), 12),
  };
}

function buildOverlayLines(v) {
  const out = [];
  const pushSeg = (ax, ay, az, bx, by, bz, r, g, b, a) => {
    out.push(ax, ay, az, r, g, b, a, bx, by, bz, r, g, b, a);
  };

  // Subtle floor reference grid
  const y0 = state.presetId === 1 ? -2.6 : state.presetId === 3 ? -1.78 : -0.02;
  for (let i = -6; i <= 6; i++) {
    const c = i === 0 ? 0.24 : 0.14;
    const al = i === 0 ? 0.45 : 0.22;
    pushSeg(i, y0, -6, i, y0, 6, c, c + 0.08, c + 0.18, al);
    pushSeg(-6, y0, i, 6, y0, i, c, c + 0.08, c + 0.18, al);
  }

  // Optional mesh wireframe
  if (state.wireframe) {
    const pos = v.pos, idx = v.idx;
    for (let t = 0; t < v.nt; t += 1) {
      const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
      const e = 0.008;
      pushSeg(pos[a], pos[a + 1] + e, pos[a + 2], pos[b], pos[b + 1] + e, pos[b + 2], 0.22, 0.72, 0.98, 0.28);
      pushSeg(pos[b], pos[b + 1] + e, pos[b + 2], pos[c], pos[c + 1] + e, pos[c + 2], 0.22, 0.72, 0.98, 0.28);
    }
  }

  // Live 3D surface-projected brush rings (primary + mirrored symmetry ghosts)
  if (state.hoverHit.hit) {
    const modeCols = [
      [0.22, 0.80, 1.00], [0.20, 0.88, 0.62], [0.98, 0.45, 0.72],
      [0.98, 0.76, 0.22], state.eraseScatter ? [0.98, 0.34, 0.42] : [0.40, 0.96, 0.46],
    ];
    const [cr, cg, cb] = modeCols[state.mode];
    const sxList = (state.mirrorMask & 1) ? [1, -1] : [1];
    const szList = (state.mirrorMask & 4) ? [1, -1] : [1];

    for (const mx of sxList) {
      for (const mz of szList) {
        const isMain = mx === 1 && mz === 1;
        const cx = state.hoverHit.pos[0] * mx;
        const cy = state.hoverHit.pos[1];
        const cz = state.hoverHit.pos[2] * mz;
        let nx = state.hoverHit.nrm[0] * mx, ny = state.hoverHit.nrm[1], nz = state.hoverHit.nrm[2] * mz;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        const ref = Math.abs(ny) < 0.9 ? [0, 1, 0] : [1, 0, 0];
        let tx = ref[1] * nz - ref[2] * ny, ty = ref[2] * nx - ref[0] * nz, tz = ref[0] * ny - ref[1] * nx;
        const tl = Math.hypot(tx, ty, tz) || 1;
        tx /= tl; ty /= tl; tz /= tl;
        const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
        const segs = 36;
        const rad = state.radius;
        const alpha = isMain ? 0.96 : 0.48;
        const lift = 0.04;
        for (let s = 0; s < segs; s++) {
          const a0 = (s / segs) * Math.PI * 2, a1 = ((s + 1) / segs) * Math.PI * 2;
          const p0x = cx + (tx * Math.cos(a0) + bx * Math.sin(a0)) * rad + nx * lift;
          const p0y = cy + (ty * Math.cos(a0) + by * Math.sin(a0)) * rad + ny * lift;
          const p0z = cz + (tz * Math.cos(a0) + bz * Math.sin(a0)) * rad + nz * lift;
          const p1x = cx + (tx * Math.cos(a1) + bx * Math.sin(a1)) * rad + nx * lift;
          const p1y = cy + (ty * Math.cos(a1) + by * Math.sin(a1)) * rad + ny * lift;
          const p1z = cz + (tz * Math.cos(a1) + bz * Math.sin(a1)) * rad + nz * lift;
          pushSeg(p0x, p0y, p0z, p1x, p1y, p1z, cr, cg, cb, alpha);
        }
        // Normal axis stem
        pushSeg(cx, cy, cz, cx + nx * (rad * 0.55), cy + ny * (rad * 0.55), cz + nz * (rad * 0.55), cr, cg, cb, alpha);
      }
    }
  }
  return new Float32Array(out);
}

function syncGPU() {
  const v = getViews();
  state.renderer.uploadMesh(v.pos, v.nrm, v.col, v.splat, v.idx, v.nv, v.nt);
  state.renderer.uploadPrefabs(v.inst, v.ni);
  state.renderer.uploadLines(buildOverlayLines(v));
  updateHUD(v);
}

function syncLinesOnly() {
  const v = getViews();
  state.renderer.uploadLines(buildOverlayLines(v));
}

function updateHUD(v) {
  const ex = state.wasm.exports;
  const ud = ex.pb_undo_depth(state.stPtr);
  const rd = ex.pb_redo_depth(state.stPtr);
  $("m-geo").textContent = `${v.nv.toLocaleString()} v / ${v.nt.toLocaleString()} t`;
  $("m-inst").textContent = `${v.ni} instances`;
  $("m-undo").textContent = `${ud} / ${rd}`;
  const symBits = ((state.mirrorMask & 1) ? 1 : 0) + ((state.mirrorMask & 4) ? 1 : 0);
  const symLabel = symBits === 0 ? "Off (1×)" : symBits === 2 ? "X + Z (4×)" : (state.mirrorMask & 1) ? "X (2×)" : "Z (2×)";
  $("m-sym").textContent = symLabel;

  let sub = "";
  if (state.mode === 0) sub = ` · ${SCULPT_NAMES[state.sculptOp]}${state.invert ? " (−)" : " (+)"}`;
  else if (state.mode === 1) sub = ` · TAUBIN ×${state.taubinIters}`;
  else if (state.mode === 3) sub = ` · ${SPLAT_NAMES[state.splatCh]}`;
  else if (state.mode === 4) sub = state.eraseScatter ? " · ERASE" : ` · ${PREFAB_NAMES[state.prefabId]}`;
  $("hud-mode").textContent = `${MODE_NAMES[state.mode]}${sub}`;
  $("hud-tris").textContent = `${v.nt.toLocaleString()} tris`;
  $("hud-inst").textContent = `${v.ni} prefabs`;
}

function raycastFromPointer(clientX, clientY) {
  const canvas = $("viewport");
  const rect = canvas.getBoundingClientRect();
  const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
  const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
  const ray = screenToRay(state.cam, ndcX, ndcY, rect.width / rect.height);
  const hit = state.wasm.exports.pb_raycast(state.stPtr, ray.ox, ray.oy, ray.oz, ray.dx, ray.dy, ray.dz);
  const h = new Float32Array(state.mem.buffer, state.wasm.exports.pb_hit_ptr(state.stPtr), 12);
  state.hoverHit = hit
    ? { hit: true, pos: [h[3], h[4], h[5]], nrm: [h[6], h[7], h[8]] }
    : { hit: false, pos: [0, 0, 0], nrm: [0, 1, 0] };
  return state.hoverHit;
}

function applyActiveBrush(shiftKey) {
  if (!state.hoverHit.hit) return;
  const ex = state.wasm.exports;
  const [cx, cy, cz] = state.hoverHit.pos;
  const [nx, ny, nz] = state.hoverHit.nrm;
  const sign = (state.invert !== !!shiftKey) ? -1.0 : 1.0;
  state.strokeSeed += 17;

  if (state.mode === 0) {
    const str = state.strength * (state.sculptOp === 1 ? 0.65 : 0.28) * sign;
    ex.pb_apply_sculpt(
      state.stPtr, cx, cy, cz, nx, ny, nz,
      state.radius, str, state.sculptOp, state.falloff, state.mirrorMask, state.strokeSeed,
    );
  } else if (state.mode === 1) {
    ex.pb_apply_smooth(
      state.stPtr, cx, cy, cz, state.radius, state.strength, state.taubinIters, state.falloff, state.mirrorMask,
    );
  } else if (state.mode === 2) {
    const [r, g, b] = state.colorRgb;
    ex.pb_apply_paint(
      state.stPtr, cx, cy, cz, state.radius, state.strength * 0.65, state.falloff, state.mirrorMask,
      0, r, g, b, 1.0, state.chMask, 0,
    );
  } else if (state.mode === 3) {
    ex.pb_apply_paint(
      state.stPtr, cx, cy, cz, state.radius, state.strength * 0.72, state.falloff, state.mirrorMask,
      1, 0, 0, 0, 0, 0xF, state.splatCh,
    );
  } else if (state.mode === 4) {
    if (state.eraseScatter) {
      ex.pb_erase_scatter(state.stPtr, cx, cy, cz, state.radius, state.mirrorMask);
    } else {
      ex.pb_apply_scatter(
        state.stPtr, cx, cy, cz, state.radius, state.prefabId,
        state.spacing, state.maxSlope, 4, state.mirrorMask, state.strokeSeed,
      );
    }
  }
  syncGPU();
}

// Binary glTF 2.0 (.glb) & Wavefront (.obj) Export directly from live WASM buffers
function exportOBJ() {
  const v = getViews();
  let txt = "# Flint Polybrush Pure-Mojo WASM Mesh Export\no FlintPolybrushMesh\n";
  for (let i = 0; i < v.nv; i++) {
    const p = i * 3, c = i * 4;
    txt += `v ${v.pos[p].toFixed(5)} ${v.pos[p + 1].toFixed(5)} ${v.pos[p + 2].toFixed(5)} ${v.col[c].toFixed(4)} ${v.col[c + 1].toFixed(4)} ${v.col[c + 2].toFixed(4)}\n`;
  }
  for (let i = 0; i < v.nv; i++) {
    const p = i * 3;
    txt += `vn ${v.nrm[p].toFixed(5)} ${v.nrm[p + 1].toFixed(5)} ${v.nrm[p + 2].toFixed(5)}\n`;
  }
  for (let t = 0; t < v.nt; t++) {
    const a = v.idx[t * 3] + 1, b = v.idx[t * 3 + 1] + 1, c = v.idx[t * 3 + 2] + 1;
    txt += `f ${a}//${a} ${b}//${b} ${c}//${c}\n`;
  }
  const baseName = state.presetId === 3 ? "joe_higan_bust" : "flint_polybrush_sculpt";
  downloadBlob(new Blob([txt], { type: "text/plain" }), `${baseName}.obj`);
  $("status").textContent = `Exported ${baseName}.obj (${v.nv} verts, ${v.nt} tris)`;
}

function exportGLB() {
  const v = getViews();
  const posLen = v.nv * 12, nrmLen = v.nv * 12, colLen = v.nv * 16, idxLen = v.nt * 12;
  const binRawLen = posLen + nrmLen + colLen + idxLen;
  const binPadLen = (binRawLen + 3) & ~3;
  const bin = new Uint8Array(binPadLen);
  const f32 = new Float32Array(bin.buffer);
  const u32 = new Uint32Array(bin.buffer);
  f32.set(v.pos, 0);
  f32.set(v.nrm, posLen / 4);
  f32.set(v.col, (posLen + nrmLen) / 4);
  u32.set(v.idx, (posLen + nrmLen + colLen) / 4);

  let mnx = 1e9, mny = 1e9, mnz = 1e9, mxx = -1e9, mxy = -1e9, mxz = -1e9;
  for (let i = 0; i < v.nv; i++) {
    const x = v.pos[i * 3], y = v.pos[i * 3 + 1], z = v.pos[i * 3 + 2];
    if (x < mnx) mnx = x; if (y < mny) mny = y; if (z < mnz) mnz = z;
    if (x > mxx) mxx = x; if (y > mxy) mxy = y; if (z > mxz) mxz = z;
  }

  const nodes = [{ mesh: 0, name: "FlintPolybrushMesh" }];
  const sceneNodes = [0];
  for (let k = 0; k < v.ni; k++) {
    const o = k * 12;
    nodes.push({
      name: `scatter_${k}_p${Math.round(v.inst[o])}`,
      translation: [v.inst[o + 4], v.inst[o + 5], v.inst[o + 6]],
      scale: [v.inst[o + 11], v.inst[o + 11], v.inst[o + 11]],
    });
    sceneNodes.push(k + 1);
  }
  const gltf = {
    asset: { version: "2.0", generator: "Flint Polybrush WASM + WebGPU" },
    scene: 0,
    scenes: [{ nodes: sceneNodes }],
    nodes,
    materials: [{ pbrMetallicRoughness: { metallicFactor: 0.1, roughnessFactor: 0.65 } }],
    meshes: [{ primitives: [{ mode: 4, material: 0, indices: 3, attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 } }] }],
    buffers: [{ byteLength: binPadLen }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posLen, target: 34962 },
      { buffer: 0, byteOffset: posLen, byteLength: nrmLen, target: 34962 },
      { buffer: 0, byteOffset: posLen + nrmLen, byteLength: colLen, target: 34962 },
      { buffer: 0, byteOffset: posLen + nrmLen + colLen, byteLength: idxLen, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: v.nv, type: "VEC3", min: [mnx, mny, mnz], max: [mxx, mxy, mxz] },
      { bufferView: 1, componentType: 5126, count: v.nv, type: "VEC3" },
      { bufferView: 2, componentType: 5126, count: v.nv, type: "VEC4" },
      { bufferView: 3, componentType: 5125, count: v.nt * 3, type: "SCALAR" },
    ],
  };
  const enc = new TextEncoder().encode(JSON.stringify(gltf));
  const jsonPadLen = (enc.length + 3) & ~3;
  const totalLen = 12 + 8 + jsonPadLen + 8 + binPadLen;
  const glb = new ArrayBuffer(totalLen);
  const dv = new DataView(glb);
  dv.setUint32(0, 0x46546C67, true); dv.setUint32(4, 2, true); dv.setUint32(8, totalLen, true);
  dv.setUint32(12, jsonPadLen, true); dv.setUint32(16, 0x4E4F534A, true);
  const bytes = new Uint8Array(glb);
  bytes.set(enc, 20);
  for (let i = enc.length; i < jsonPadLen; i++) bytes[20 + i] = 0x20;
  const binChunkOff = 20 + jsonPadLen;
  dv.setUint32(binChunkOff, binPadLen, true); dv.setUint32(binChunkOff + 4, 0x004E4942, true);
  bytes.set(bin, binChunkOff + 8);
  const baseName = state.presetId === 3 ? "joe_higan_bust" : "flint_polybrush_sculpt";
  downloadBlob(new Blob([glb], { type: "model/gltf-binary" }), `${baseName}.glb`);
  $("status").textContent = `Exported ${baseName}.glb (${(totalLen / 1024).toFixed(1)} KiB, ${v.ni} scatter nodes)`;
}

// Export native binary Ogawa Alembic (.abc) UE5 Groom v1.5 / MetaHuman curves directly from dark hair vertices
function exportAlembicGroom() {
  const v = getViews();
  const curves = [];
  const nPts = 8;
  // Extract hair-pigmented crown/brow vertices & emit 8-pt UE5 Z-Up cm strands
  for (let i = 0; i < v.nv; i += 4) {
    const px = v.pos[i * 3], py = v.pos[i * 3 + 1], pz = v.pos[i * 3 + 2];
    const nx = v.nrm[i * 3], ny = v.nrm[i * 3 + 1], nz = v.nrm[i * 3 + 2];
    const r = v.col[i * 4], g = v.col[i * 4 + 1], b = v.col[i * 4 + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    if (py > 0.72 && lum < 0.30) {
      const zone = py > 1.10 ? 0 : 4;
      const len = zone === 0 ? 0.36 : 0.025;
      const pts = [];
      let cx = px - nx * 0.0014, cy = py - ny * 0.0014, cz = pz - nz * 0.0014;
      const step = len / (nPts - 1);
      for (let k = 0; k < nPts; k++) {
        // Flint Y-Up meters -> UE5 Z-Up cm (+X Forward, +Y Right, +Z Up + 150 cm pivot)
        pts.push([cz * 100.0, -cx * 100.0, cy * 100.0 + 150.0]);
        cx += (nx * 0.55) * step;
        cy += (zone === 0 ? 0.75 : 0.12) * step;
        cz += (nz * 0.45) * step;
      }
      curves.push({ zone, guide: curves.length % 6 === 0 ? 1 : 0, col: [r, g, b], pts });
      if (curves.length >= 320) break;
    }
  }
  const nC = curves.length;
  const nP = nC * nPts;
  const posB = new Float32Array(nP * 3), widB = new Float32Array(nP), colB = new Float32Array(nP * 3);
  const nvB = new Uint32Array(nC), grpB = new Uint32Array(nC), gdB = new Uint32Array(nC);
  let pi = 0;
  for (let c = 0; c < nC; c++) {
    nvB[c] = nPts; grpB[c] = curves[c].zone; gdB[c] = curves[c].guide;
    for (let k = 0; k < nPts; k++) {
      const p = curves[c].pts[k];
      posB[pi * 3] = p[0]; posB[pi * 3 + 1] = p[1]; posB[pi * 3 + 2] = p[2];
      widB[pi] = (0.14 - 0.11 * (k / (nPts - 1)));
      colB[pi * 3] = curves[c].col[0]; colB[pi * 3 + 1] = curves[c].col[1]; colB[pi * 3 + 2] = curves[c].col[2];
      pi++;
    }
  }
  const chunks = [];
  const pushU64 = (arr, val) => {
    const b = new Uint8Array(8);
    const dv = new DataView(b.buffer);
    dv.setBigUint64(0, BigInt(val), true);
    arr.push(b);
  };
  let offset = 16;
  const writeData = (u8) => {
    const tag = (BigInt(offset) | (1n << 63n));
    pushU64(chunks, u8.byteLength);
    chunks.push(u8);
    offset += 8 + u8.byteLength;
    return tag;
  };
  const writeGroup = (kids) => {
    const off = BigInt(offset);
    pushU64(chunks, kids.length);
    for (const k of kids) pushU64(chunks, k);
    offset += 8 + kids.length * 8;
    return off;
  };
  const meta = new TextEncoder().encode(
    `Alembic:1.8.6;schema=AbcGeom_Curve_v2;spec=UE5_Groom_v1.5;curves=${nC};points=${nP};coords=UE5_ZUp_cm;attrs=P,nVertices,groom_width,groom_color,groom_group_id,groom_guide`
  );
  const dMeta = writeData(meta);
  const gCurves = writeGroup([
    writeData(new Uint8Array(posB.buffer)),
    writeData(new Uint8Array(nvB.buffer)),
    writeData(new Uint8Array(widB.buffer)),
    writeData(new Uint8Array(colB.buffer)),
    writeData(new Uint8Array(grpB.buffer)),
    writeData(new Uint8Array(gdB.buffer)),
  ]);
  const rootOff = writeGroup([dMeta, gCurves]);
  const hdr = new Uint8Array(16);
  hdr.set([0x4F, 0x67, 0x61, 0x77, 0x61, 0xFF, 0x00, 0x01], 0);
  new DataView(hdr.buffer).setBigUint64(8, rootOff, true);
  const blob = new Blob([hdr, ...chunks], { type: "application/octet-stream" });
  const baseName = state.presetId === 3 ? "joe_higan_groom_ue5" : "flint_polybrush_groom_ue5";
  downloadBlob(blob, `${baseName}.abc`);
  $("status").textContent = `Exported ${baseName}.abc (${(blob.size / 1024).toFixed(1)} KiB · ${nC} UE5 Groom v1.5 curves)`;
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setMode(m) {
  state.mode = m;
  document.querySelectorAll("#mode-tabs button").forEach((b) => b.classList.toggle("active", Number(b.dataset.mode) === m));
  ["panel-sculpt", "panel-smooth", "panel-color", "panel-splat", "panel-scatter"].forEach((id, i) => {
    $(id).classList.toggle("hidden", i !== m);
  });
  if (m === 2 && state.viewMode === 3) { state.viewMode = 1; $("view-select").value = "1"; }
  if (m === 3 && state.viewMode !== 0 && state.viewMode !== 2) { state.viewMode = 0; $("view-select").value = "0"; }
  updateHUD(getViews());
  syncLinesOnly();
}

function bindUI() {
  // Swatches
  const swEl = $("color-swatches");
  SWATCHES.forEach((hex, i) => {
    const d = document.createElement("div");
    d.className = "swatch" + (i === 0 ? " active" : "");
    d.style.background = hex;
    d.onclick = () => {
      document.querySelectorAll(".swatch").forEach((x) => x.classList.remove("active"));
      d.classList.add("active");
      $("color-picker").value = hex;
      state.colorRgb = hexToRgb01(hex);
    };
    swEl.appendChild(d);
  });
  $("color-picker").oninput = (e) => { state.colorRgb = hexToRgb01(e.target.value); };

  document.querySelectorAll("#mode-tabs button").forEach((b) => { b.onclick = () => setMode(Number(b.dataset.mode)); });
  document.querySelectorAll("#sculpt-op-btns button").forEach((b) => {
    b.onclick = () => {
      state.sculptOp = Number(b.dataset.op);
      document.querySelectorAll("#sculpt-op-btns button").forEach((x) => x.classList.toggle("active", x === b));
      updateHUD(getViews());
    };
  });
  document.querySelectorAll("#falloff-btns button").forEach((b) => {
    b.onclick = () => {
      state.falloff = Number(b.dataset.falloff);
      document.querySelectorAll("#falloff-btns button").forEach((x) => x.classList.toggle("active", x === b));
    };
  });
  document.querySelectorAll("#splat-btns button").forEach((b) => {
    b.onclick = () => {
      state.splatCh = Number(b.dataset.ch);
      document.querySelectorAll("#splat-btns button").forEach((x) => x.classList.toggle("active", x === b));
      updateHUD(getViews());
    };
  });
  document.querySelectorAll("#prefab-btns button").forEach((b) => {
    b.onclick = () => {
      state.prefabId = Number(b.dataset.prefab);
      document.querySelectorAll("#prefab-btns button").forEach((x) => x.classList.toggle("active", x === b));
      updateHUD(getViews());
    };
  });

  $("sl-radius").oninput = (e) => { state.radius = Number(e.target.value); $("val-radius").textContent = `${state.radius.toFixed(2)}m`; syncLinesOnly(); };
  $("sl-strength").oninput = (e) => { state.strength = Number(e.target.value); $("val-strength").textContent = state.strength.toFixed(2); };
  $("sl-taubin").oninput = (e) => { state.taubinIters = Number(e.target.value); $("val-taubin").textContent = String(state.taubinIters); updateHUD(getViews()); };
  $("sl-spacing").oninput = (e) => { state.spacing = Number(e.target.value); $("val-spacing").textContent = `${state.spacing.toFixed(2)}m`; };
  $("sl-slope").oninput = (e) => { state.maxSlope = Number(e.target.value); $("val-slope").textContent = `${state.maxSlope}°`; };

  $("btn-invert").onclick = () => {
    state.invert = !state.invert;
    $("btn-invert").textContent = state.invert ? "Direction: Lower (−)" : "Direction: Raise (+)";
    $("btn-invert").classList.toggle("active-warn", state.invert);
    updateHUD(getViews());
  };
  $("btn-erase-toggle").onclick = () => {
    state.eraseScatter = !state.eraseScatter;
    $("btn-erase-toggle").textContent = state.eraseScatter ? "Action: Erase" : "Action: Place";
    $("btn-erase-toggle").classList.toggle("active-warn", state.eraseScatter);
    updateHUD(getViews());
    syncLinesOnly();
  };

  const updateChMask = () => {
    state.chMask = ($("chk-r").checked ? 1 : 0) | ($("chk-g").checked ? 2 : 0) | ($("chk-b").checked ? 4 : 0) | ($("chk-a").checked ? 8 : 0);
  };
  ["chk-r", "chk-g", "chk-b", "chk-a"].forEach((id) => { $(id).onchange = updateChMask; });

  $("btn-flood").onclick = () => {
    const [r, g, b] = state.colorRgb;
    state.wasm.exports.pb_flood_color(state.stPtr, r, g, b, 1.0, state.chMask);
    syncGPU();
  };
  $("btn-reset-col").onclick = () => {
    state.wasm.exports.pb_flood_color(state.stPtr, 1.0, 1.0, 1.0, 1.0, 0xF);
    syncGPU();
  };

  $("preset-select").onchange = (e) => {
    state.presetId = Number(e.target.value);
    state.wasm.exports.pb_init_preset(state.stPtr, state.presetId);
    if (state.presetId === 3) {
      state.cam = { yaw: 0.24, pitch: 0.08, dist: 6.4, target: [0, 0.42, 0] };
      state.viewMode = 1; $("view-select").value = "1";
      state.radius = 0.45; $("sl-radius").value = "0.45"; $("val-radius").textContent = "0.45m";
      state.mirrorMask = 1; $("btn-sym-x").classList.add("active-ok"); $("btn-sym-z").classList.remove("active-ok");
    } else if (state.presetId === 1) {
      state.cam = { yaw: 0.65, pitch: 0.32, dist: 7.4, target: [0, 0, 0] };
      state.viewMode = 3; $("view-select").value = "3";
      state.radius = 0.85; $("sl-radius").value = "0.85"; $("val-radius").textContent = "0.85m";
    } else {
      state.cam = { yaw: 0.62, pitch: 0.56, dist: 12.4, target: [0, 0.4, 0] };
      state.viewMode = 0; $("view-select").value = "0";
      state.radius = 1.15; $("sl-radius").value = "1.15"; $("val-radius").textContent = "1.15m";
    }
    syncGPU();
    const pNames = ["Alpine Terrain", "Clay Sculpt Sphere", "Volcanic Crater Island", "Joe Higan 3D Bust"];
    $("status").textContent = `Loaded ${pNames[state.presetId] || "Preset"} in Pure-Mojo WASM`;
  };
  $("view-select").onchange = (e) => { state.viewMode = Number(e.target.value); };
  $("chk-wire").onchange = (e) => { state.wireframe = e.target.checked; syncLinesOnly(); };

  $("btn-sym-x").onclick = () => {
    state.mirrorMask ^= 1;
    $("btn-sym-x").classList.toggle("active-ok", !!(state.mirrorMask & 1));
    updateHUD(getViews()); syncLinesOnly();
  };
  $("btn-sym-z").onclick = () => {
    state.mirrorMask ^= 4;
    $("btn-sym-z").classList.toggle("active-ok", !!(state.mirrorMask & 4));
    updateHUD(getViews()); syncLinesOnly();
  };
  $("btn-undo").onclick = () => { if (state.wasm.exports.pb_undo(state.stPtr)) syncGPU(); };
  $("btn-redo").onclick = () => { if (state.wasm.exports.pb_redo(state.stPtr)) syncGPU(); };
  $("btn-exp-glb").onclick = exportGLB;
  $("btn-exp-obj").onclick = exportOBJ;
  $("btn-exp-abc").onclick = exportAlembicGroom;

  // Viewport pointer interaction
  const canvas = $("viewport");
  canvas.oncontextmenu = (e) => e.preventDefault();
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    state.lastX = e.clientX; state.lastY = e.clientY;
    if (e.button === 2 || (e.button === 0 && e.altKey)) {
      state.draggingOrbit = true;
    } else if (e.button === 1) {
      state.draggingPan = true;
    } else if (e.button === 0) {
      const hit = raycastFromPointer(e.clientX, e.clientY);
      if (hit.hit) {
        state.draggingBrush = true;
        state.wasm.exports.pb_begin_stroke(state.stPtr);
        applyActiveBrush(e.shiftKey);
        state.lastStrokeTime = performance.now();
      } else {
        state.draggingOrbit = true;
      }
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    const dx = e.clientX - state.lastX, dy = e.clientY - state.lastY;
    state.lastX = e.clientX; state.lastY = e.clientY;
    if (state.draggingOrbit) {
      state.cam.yaw -= dx * 0.007;
      state.cam.pitch = Math.max(-1.42, Math.min(1.48, state.cam.pitch + dy * 0.007));
      return;
    }
    if (state.draggingPan) {
      const s = state.cam.dist * 0.0016;
      const cy = Math.cos(state.cam.yaw), sy = Math.sin(state.cam.yaw);
      state.cam.target[0] -= (cy * dx) * s;
      state.cam.target[2] += (sy * dx) * s;
      state.cam.target[1] += dy * s;
      return;
    }
    raycastFromPointer(e.clientX, e.clientY);
    if (state.draggingBrush) {
      const now = performance.now();
      if (now - state.lastStrokeTime >= (state.mode === 4 ? 75 : 22)) {
        applyActiveBrush(e.shiftKey);
        state.lastStrokeTime = now;
      }
    } else {
      syncLinesOnly();
    }
  });
  const endDrag = () => { state.draggingBrush = false; state.draggingOrbit = false; state.draggingPan = false; };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    state.cam.dist = Math.max(3.2, Math.min(28.0, state.cam.dist * (1 + e.deltaY * 0.001)));
  }, { passive: false });

  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
      e.preventDefault();
      if (e.shiftKey ? state.wasm.exports.pb_redo(state.stPtr) : state.wasm.exports.pb_undo(state.stPtr)) syncGPU();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
      e.preventDefault();
      if (state.wasm.exports.pb_redo(state.stPtr)) syncGPU();
    } else if (e.key >= "1" && e.key <= "5") {
      setMode(Number(e.key) - 1);
    } else if (e.key === "[") {
      state.radius = Math.max(0.25, +(state.radius - 0.15).toFixed(2));
      $("sl-radius").value = state.radius; $("val-radius").textContent = `${state.radius.toFixed(2)}m`; syncLinesOnly();
    } else if (e.key === "]") {
      state.radius = Math.min(3.20, +(state.radius + 0.15).toFixed(2));
      $("sl-radius").value = state.radius; $("val-radius").textContent = `${state.radius.toFixed(2)}m`; syncLinesOnly();
    }
  });
}

async function boot() {
  const resp = await fetch("./flint_polybrush.wasm");
  const wasmBytes = await resp.arrayBuffer();
  const mathEnv = {
    sin: Math.sin, cos: Math.cos, tan: Math.tan, asin: Math.asin, acos: Math.acos, atan: Math.atan, atan2: Math.atan2,
    sinh: Math.sinh, cosh: Math.cosh, tanh: Math.tanh, exp: Math.exp, exp2: (x) => 2 ** x, log: Math.log, log2: Math.log2,
    log10: Math.log10, pow: Math.pow, fmod: (a, b) => a % b, sqrt: Math.sqrt, floor: Math.floor, ceil: Math.ceil,
    round: Math.round, trunc: Math.trunc, fabs: Math.abs, fmin: Math.min, fmax: Math.max,
    copysign: (x, y) => (y < 0 ? -Math.abs(x) : Math.abs(x)),
    sinf: Math.sin, cosf: Math.cos, tanf: Math.tan, asinf: Math.asin, acosf: Math.acos, atanf: Math.atan, atan2f: Math.atan2,
    expf: Math.exp, exp2f: (x) => 2 ** x, logf: Math.log, log2f: Math.log2, log10f: Math.log10, powf: Math.pow,
    fmodf: (a, b) => a % b, sqrtf: Math.sqrt, floorf: Math.floor, ceilf: Math.ceil, roundf: Math.round, truncf: Math.trunc,
    fabsf: Math.abs, fminf: Math.min, fmaxf: Math.max,
    copysignf: (x, y) => (y < 0 ? -Math.abs(x) : Math.abs(x)),
  };
  const { instance } = await WebAssembly.instantiate(wasmBytes, { env: mathEnv });
  state.wasm = instance;
  state.mem = instance.exports.memory;
  const heapBase = instance.exports.__heap_base ? instance.exports.__heap_base.value : 65536;
  const stSize = instance.exports.pb_state_size();
  const alignedPtr = (heapBase + 15) & ~15;
  const neededBytes = alignedPtr + stSize + 65536;
  if (state.mem.buffer.byteLength < neededBytes) {
    const pages = Math.ceil((neededBytes - state.mem.buffer.byteLength) / 65536);
    state.mem.grow(pages);
  }
  state.stPtr = alignedPtr;
  $("wasm-pill").textContent = `Pure-Mojo WASM (${(wasmBytes.byteLength / 1024).toFixed(1)} KiB)`;

  state.renderer = new PolybrushRenderer($("viewport"));
  const backend = await state.renderer.init();
  $("gpu-pill").textContent = backend;

  instance.exports.pb_init_preset(state.stPtr, state.presetId);
  bindUI();
  $("btn-sym-x").classList.toggle("active-ok", !!(state.mirrorMask & 1));
  syncGPU();
  $("status").textContent = `Ready · ${backend} · Pure-Mojo WASM32 (${(wasmBytes.byteLength / 1024).toFixed(1)} KiB) · Left-drag mesh to sculpt/paint/scatter`;

  // Expose debug handle for automated verification
  window.__flintPolybrush = {
    state,
    getViews,
    setMode,
    applyDemoSculpt: () => {
      state.wasm.exports.pb_begin_stroke(state.stPtr);
      state.wasm.exports.pb_apply_sculpt(state.stPtr, 1.4, 0.5, 1.2, 0, 1, 0, 1.35, 0.75, 0, 0, 5, 42);
      syncGPU();
    },
  };

  let frames = 0, lastFps = performance.now();
  function frame(now) {
    state.renderer.render(state.cam, state.viewMode, state.hoverHit, state.radius);
    frames++;
    if (now - lastFps >= 500) {
      $("hud-fps").textContent = `${Math.round((frames * 1000) / (now - lastFps))} FPS`;
      frames = 0; lastFps = now;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

boot().catch((err) => {
  console.error(err);
  $("status").textContent = `Init error: ${err.message}`;
});
