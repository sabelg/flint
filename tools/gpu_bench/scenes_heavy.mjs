// Deterministic heavy procedural PBR benchmark scenes shared identically between
// Flint WebGPU (`flint_harness.mjs`) and Stock Three.js r187 (`three_stock_harness.mjs`).
//
// Zero-cheat guarantees:
// - Both renderers consume the exact same Float32Array positions/normals/uvs and Uint32Array indices.
// - Both renderers consume the exact same column-major TRS model matrices, PBR parameters,
//   directional sun vector, dynamic point/spot lights, camera eye/target/fovY/near/far,
//   shadow map resolution (1024x1024), and bloom/exposure settings.
// - Static geometry + dynamic camera/light motion ensures neither engine can skip shadow or main work.

export const BENCH_VIEWPORT = Object.freeze({ width: 1280, height: 720 });
export const BENCH_SHADOW_SIZE = 1024;
export const BENCH_SHADOW_EXTENT = 28.0;

export const TIER_LIST = Object.freeze([
  "tier1",
  "tier2",
  "tier3_32",
  "tier3_64",
  "tier3_128",
  "tier4",
]);

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rng() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function composeTrsColumnMajor(px, py, pz, rx, ry, rz, sx, sy, sz) {
  const cx = Math.cos(rx), sxr = Math.sin(rx);
  const cy = Math.cos(ry), syr = Math.sin(ry);
  const cz = Math.cos(rz), szr = Math.sin(rz);
  // Z * Y * X Euler rotation
  const m00 = cy * cz;
  const m01 = cz * sxr * syr - cx * szr;
  const m02 = cx * cz * syr + sxr * szr;
  const m10 = cy * szr;
  const m11 = cx * cz + sxr * syr * szr;
  const m12 = cx * syr * szr - cz * sxr;
  const m20 = -syr;
  const m21 = cy * sxr;
  const m22 = cx * cy;
  return new Float32Array([
    m00 * sx, m10 * sx, m20 * sx, 0,
    m01 * sy, m11 * sy, m21 * sy, 0,
    m02 * sz, m12 * sz, m22 * sz, 0,
    px, py, pz, 1,
  ]);
}

export function computeCameraBasis(eye, target, worldUp = [0, 1, 0]) {
  let fx = target[0] - eye[0];
  let fy = target[1] - eye[1];
  let fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1.0;
  fx /= fl; fy /= fl; fz /= fl;

  let rx = fy * worldUp[2] - fz * worldUp[1];
  let ry = fz * worldUp[0] - fx * worldUp[2];
  let rz = fx * worldUp[1] - fy * worldUp[0];
  const rl = Math.hypot(rx, ry, rz) || 1.0;
  rx /= rl; ry /= rl; rz /= rl;

  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;
  return {
    forward: [fx, fy, fz],
    right: [rx, ry, rz],
    up: [ux, uy, uz],
  };
}

export function buildWebGPUViewProj(out, eye, target, fovYDeg, aspect, nearP, farP) {
  const { forward, right, up } = computeCameraBasis(eye, target);
  const tanHalf = Math.tan((fovYDeg * Math.PI) / 360.0);
  const sx = 1.0 / (tanHalf * aspect);
  const sy = 1.0 / tanHalf;
  const dotR = -(eye[0] * right[0] + eye[1] * right[1] + eye[2] * right[2]);
  const dotU = -(eye[0] * up[0] + eye[1] * up[1] + eye[2] * up[2]);
  const dotF = -(eye[0] * forward[0] + eye[1] * forward[1] + eye[2] * forward[2]);
  const n = Math.max(0.01, nearP);
  const f = Math.max(n + 1.0, farP);
  const zA = f / (f - n);
  const zB = (-n * f) / (f - n);
  out[0] = right[0] * sx; out[1] = up[0] * sy; out[2] = forward[0] * zA; out[3] = forward[0];
  out[4] = right[1] * sx; out[5] = up[1] * sy; out[6] = forward[1] * zA; out[7] = forward[1];
  out[8] = right[2] * sx; out[9] = up[2] * sy; out[10] = forward[2] * zA; out[11] = forward[2];
  out[12] = dotR * sx;    out[13] = dotU * sy; out[14] = dotF * zA + zB; out[15] = dotF;
  return { viewProj: out, forward, right, up, tanHalf };
}

function finalizeGeometry(positions, normals, uvs, indices) {
  return {
    positions: positions instanceof Float32Array ? positions : new Float32Array(positions),
    normals: normals instanceof Float32Array ? normals : new Float32Array(normals),
    uvs: uvs instanceof Float32Array ? uvs : new Float32Array(uvs),
    indices: indices instanceof Uint32Array ? indices : new Uint32Array(indices),
    triangleCount: Math.floor(indices.length / 3),
    vertexCount: Math.floor(positions.length / 3),
  };
}

function makeSubdividedBox(sx, sy, sz, seg = 2) {
  const pos = [], norm = [], uv = [], idx = [];
  const faces = [
    { n: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0], d: sz * 0.5, su: sx, sv: sy },
    { n: [0, 0, -1], u: [-1, 0, 0], v: [0, 1, 0], d: sz * 0.5, su: sx, sv: sy },
    { n: [1, 0, 0], u: [0, 0, -1], v: [0, 1, 0], d: sx * 0.5, su: sz, sv: sy },
    { n: [-1, 0, 0], u: [0, 0, 1], v: [0, 1, 0], d: sx * 0.5, su: sz, sv: sy },
    { n: [0, 1, 0], u: [1, 0, 0], v: [0, 0, -1], d: sy * 0.5, su: sx, sv: sz },
    { n: [0, -1, 0], u: [1, 0, 0], v: [0, 0, 1], d: sy * 0.5, su: sx, sv: sz },
  ];
  const n = Math.max(1, seg | 0);
  for (const f of faces) {
    const base = pos.length / 3;
    for (let j = 0; j <= n; j++) {
      const vt = j / n;
      const vv = (vt - 0.5) * f.sv;
      for (let i = 0; i <= n; i++) {
        const ut = i / n;
        const uu = (ut - 0.5) * f.su;
        pos.push(
          f.n[0] * f.d + f.u[0] * uu + f.v[0] * vv,
          f.n[1] * f.d + f.u[1] * uu + f.v[1] * vv,
          f.n[2] * f.d + f.u[2] * uu + f.v[2] * vv,
        );
        norm.push(f.n[0], f.n[1], f.n[2]);
        uv.push(ut, vt);
      }
    }
    const row = n + 1;
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const a = base + j * row + i;
        const b = a + 1;
        const c = a + row;
        const d = c + 1;
        idx.push(a, b, d, a, d, c);
      }
    }
  }
  return finalizeGeometry(pos, norm, uv, idx);
}

function makeFlutedColumn(radialSegs, heightSegs, radiusTop, radiusBot, height, flutes = 8, fluteAmp = 0.08) {
  const pos = [], norm = [], uv = [], idx = [];
  const halfH = height * 0.5;
  for (let y = 0; y <= heightSegs; y++) {
    const v = y / heightSegs;
    const py = -halfH + v * height;
    // Slight entasis + capital/base flare
    const flare = (v < 0.1 || v > 0.9) ? 1.18 : (1.0 + 0.05 * Math.sin(v * Math.PI));
    const baseR = (radiusBot + (radiusTop - radiusBot) * v) * flare;
    for (let x = 0; x <= radialSegs; x++) {
      const u = x / radialSegs;
      const theta = u * Math.PI * 2;
      const flute = flutes > 0 && v > 0.1 && v < 0.9 ? (1.0 + fluteAmp * Math.cos(theta * flutes)) : 1.0;
      const r = baseR * flute;
      const cs = Math.cos(theta);
      const sn = Math.sin(theta);
      pos.push(r * cs, py, r * sn);
      // Approximate normal with flute perturbation
      const dr = flutes > 0 && v > 0.1 && v < 0.9 ? -fluteAmp * flutes * Math.sin(theta * flutes) : 0;
      let nx = cs + sn * dr * 0.25;
      let nz = sn - cs * dr * 0.25;
      const nl = Math.hypot(nx, nz) || 1;
      norm.push(nx / nl, 0, nz / nl);
      uv.push(u, v);
    }
  }
  const stride = radialSegs + 1;
  for (let y = 0; y < heightSegs; y++) {
    for (let x = 0; x < radialSegs; x++) {
      const a = y * stride + x;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      // Outward CCW around +Y
      idx.push(a, c, d, a, d, b);
    }
  }
  // Top and bottom caps
  for (const isTop of [true, false]) {
    const cy = isTop ? halfH : -halfH;
    const ny = isTop ? 1 : -1;
    const capR = (isTop ? radiusTop : radiusBot) * 1.18;
    const centerIdx = pos.length / 3;
    pos.push(0, cy, 0);
    norm.push(0, ny, 0);
    uv.push(0.5, 0.5);
    const ringStart = pos.length / 3;
    for (let x = 0; x <= radialSegs; x++) {
      const u = x / radialSegs;
      const theta = u * Math.PI * 2;
      pos.push(capR * Math.cos(theta), cy, capR * Math.sin(theta));
      norm.push(0, ny, 0);
      uv.push(0.5 + 0.5 * Math.cos(theta), 0.5 + 0.5 * Math.sin(theta));
    }
    for (let x = 0; x < radialSegs; x++) {
      if (isTop) idx.push(centerIdx, ringStart + x + 1, ringStart + x);
      else idx.push(centerIdx, ringStart + x, ringStart + x + 1);
    }
  }
  return finalizeGeometry(pos, norm, uv, idx);
}

function makeSculptedSphere(wSeg, hSeg, radius, bumpAmp = 0.08, bumpFreq = 4) {
  const pos = [], norm = [], uv = [], idx = [];
  for (let y = 0; y <= hSeg; y++) {
    const v = y / hSeg;
    const phi = v * Math.PI;
    const sp = Math.sin(phi);
    const cp = Math.cos(phi);
    for (let x = 0; x <= wSeg; x++) {
      const u = x / wSeg;
      const theta = u * Math.PI * 2;
      const st = Math.sin(theta);
      const ct = Math.cos(theta);
      const bump = 1.0 + bumpAmp * Math.sin(theta * bumpFreq) * Math.sin(phi * bumpFreq);
      const r = radius * bump;
      const px = r * sp * ct;
      const py = r * cp;
      const pz = r * sp * st;
      pos.push(px, py, pz);
      const len = Math.hypot(px, py, pz) || 1;
      norm.push(px / len, py / len, pz / len);
      uv.push(u, v);
    }
  }
  const stride = wSeg + 1;
  for (let y = 0; y < hSeg; y++) {
    for (let x = 0; x < wSeg; x++) {
      const a = y * stride + x;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      if (y !== 0) idx.push(a, b, d);
      if (y !== hSeg - 1) idx.push(a, d, c);
    }
  }
  return finalizeGeometry(pos, norm, uv, idx);
}

function makeTorusKnot(tubularSegs, radialSegs, p = 2, q = 3, radius = 0.85, tube = 0.24) {
  const pos = [], norm = [], uv = [], idx = [];
  function knotPoint(u) {
    const cu = Math.cos(u), su = Math.sin(u);
    const quOverP = (q / p) * u;
    const cs = Math.cos(quOverP);
    return [
      radius * (2 + cs) * 0.5 * cu,
      radius * (2 + cs) * 0.5 * su,
      radius * Math.sin(quOverP) * 0.5,
    ];
  }
  for (let i = 0; i <= tubularSegs; i++) {
    const u = (i / tubularSegs) * p * Math.PI * 2;
    const p1 = knotPoint(u);
    const p2 = knotPoint(u + 0.01);
    let tx = p2[0] - p1[0], ty = p2[1] - p1[1], tz = p2[2] - p1[2];
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;
    let nx = p1[0], ny = p1[1], nz = p1[2];
    // Gram-Schmidt orthogonalize N against T
    const dnt = nx * tx + ny * ty + nz * tz;
    nx -= dnt * tx; ny -= dnt * ty; nz -= dnt * tz;
    let nl = Math.hypot(nx, ny, nz);
    if (nl < 1e-4) { nx = 0; ny = 1; nz = 0; nl = 1; }
    nx /= nl; ny /= nl; nz /= nl;
    const bx = ty * nz - tz * ny;
    const by = tz * nx - tx * nz;
    const bz = tx * ny - ty * nx;
    for (let j = 0; j <= radialSegs; j++) {
      const v = (j / radialSegs) * Math.PI * 2;
      const cv = -Math.cos(v);
      const sv = Math.sin(v);
      const vx = cv * nx + sv * bx;
      const vy = cv * ny + sv * by;
      const vz = cv * nz + sv * bz;
      pos.push(p1[0] + tube * vx, p1[1] + tube * vy, p1[2] + tube * vz);
      norm.push(vx, vy, vz);
      uv.push(i / tubularSegs, j / radialSegs);
    }
  }
  const stride = radialSegs + 1;
  for (let i = 0; i < tubularSegs; i++) {
    for (let j = 0; j < radialSegs; j++) {
      const a = i * stride + j;
      const b = a + stride;
      const c = b + 1;
      const d = a + 1;
      idx.push(a, b, d, b, c, d);
    }
  }
  return finalizeGeometry(pos, norm, uv, idx);
}

function makeArchPanel(archSegs, width, height, depth) {
  // Architectural vaulted arch header + side piers (thick occluder baffle)
  const pos = [], norm = [], uv = [], idx = [];
  const halfW = width * 0.5;
  const halfD = depth * 0.5;
  const springY = height * 0.45;
  const outerH = height;
  const innerR = width * 0.34;

  function addQuad(p0, p1, p2, p3, n) {
    const base = pos.length / 3;
    pos.push(...p0, ...p1, ...p2, ...p3);
    norm.push(...n, ...n, ...n, ...n);
    uv.push(0, 0, 1, 0, 1, 1, 0, 1);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  for (let i = 0; i < archSegs; i++) {
    const t0 = i / archSegs;
    const t1 = (i + 1) / archSegs;
    const a0 = Math.PI * (1 - t0);
    const a1 = Math.PI * (1 - t1);
    const ix0 = Math.cos(a0) * innerR, iy0 = springY + Math.sin(a0) * innerR;
    const ix1 = Math.cos(a1) * innerR, iy1 = springY + Math.sin(a1) * innerR;
    const ox0 = -halfW + t0 * width, oy0 = outerH;
    const ox1 = -halfW + t1 * width, oy1 = outerH;
    // Front face (+Z)
    addQuad([ix0, iy0, halfD], [ix1, iy1, halfD], [ox1, oy1, halfD], [ox0, oy0, halfD], [0, 0, 1]);
    // Back face (-Z)
    addQuad([ix1, iy1, -halfD], [ix0, iy0, -halfD], [ox0, oy0, -halfD], [ox1, oy1, -halfD], [0, 0, -1]);
    // Inner soffit
    const snx = -Math.cos((a0 + a1) * 0.5), sny = -Math.sin((a0 + a1) * 0.5);
    addQuad([ix0, iy0, -halfD], [ix1, iy1, -halfD], [ix1, iy1, halfD], [ix0, iy0, halfD], [snx, sny, 0]);
    // Top face (+Y)
    addQuad([ox0, oy0, halfD], [ox1, oy1, halfD], [ox1, oy1, -halfD], [ox0, oy0, -halfD], [0, 1, 0]);
  }
  // Left & right piers from y=0..springY
  for (const side of [-1, 1]) {
    const x0 = side < 0 ? -halfW : innerR;
    const x1 = side < 0 ? -innerR : halfW;
    addQuad([x0, 0, halfD], [x1, 0, halfD], [x1, springY, halfD], [x0, springY, halfD], [0, 0, 1]);
    addQuad([x1, 0, -halfD], [x0, 0, -halfD], [x0, springY, -halfD], [x1, springY, -halfD], [0, 0, -1]);
    addQuad([x1, 0, halfD], [x1, 0, -halfD], [x1, springY, -halfD], [x1, springY, halfD], [1, 0, 0]);
    addQuad([x0, 0, -halfD], [x0, 0, halfD], [x0, springY, halfD], [x0, springY, -halfD], [-1, 0, 0]);
  }
  return finalizeGeometry(pos, norm, uv, idx);
}

const MATERIAL_PALETTE = [
  { color: [0.84, 0.80, 0.74], roughness: 0.78, metallic: 0.0, coat: 0.0, emission: [0, 0, 0] }, // warm travertine
  { color: [0.22, 0.24, 0.28], roughness: 0.65, metallic: 0.05, coat: 0.0, emission: [0, 0, 0] }, // dark basalt
  { color: [0.76, 0.56, 0.28], roughness: 0.26, metallic: 0.92, coat: 0.0, emission: [0, 0, 0] }, // brushed brass
  { color: [0.68, 0.34, 0.24], roughness: 0.62, metallic: 0.0, coat: 0.15, emission: [0, 0, 0] }, // terracotta glaze
  { color: [0.66, 0.70, 0.76], roughness: 0.22, metallic: 0.95, coat: 0.0, emission: [0, 0, 0] }, // architectural steel
  { color: [0.16, 0.36, 0.42], roughness: 0.28, metallic: 0.10, coat: 0.65, emission: [0, 0, 0] }, // teal ceramic
  { color: [0.54, 0.38, 0.26], roughness: 0.52, metallic: 0.0, coat: 0.20, emission: [0, 0, 0] }, // walnut timber
  { color: [0.86, 0.64, 0.52], roughness: 0.24, metallic: 0.88, coat: 0.0, emission: [0, 0, 0] }, // rose bronze
  { color: [0.88, 0.88, 0.86], roughness: 0.36, metallic: 0.0, coat: 0.45, emission: [0, 0, 0] }, // carrara marble
  { color: [0.18, 0.22, 0.20], roughness: 0.44, metallic: 0.30, coat: 0.25, emission: [0, 0, 0] }, // patinated slate
];

function sampleMaterial(rng, allowEmissive = false) {
  const base = MATERIAL_PALETTE[Math.floor(rng() * MATERIAL_PALETTE.length)];
  const jitter = () => (rng() - 0.5) * 0.12;
  const color = [
    Math.min(1, Math.max(0.05, base.color[0] + jitter())),
    Math.min(1, Math.max(0.05, base.color[1] + jitter())),
    Math.min(1, Math.max(0.05, base.color[2] + jitter())),
  ];
  const roughness = Math.min(0.95, Math.max(0.08, base.roughness + (rng() - 0.5) * 0.14));
  const metallic = Math.min(1.0, Math.max(0.0, base.metallic + (rng() - 0.5) * 0.08));
  let emission = [0, 0, 0];
  if (allowEmissive && rng() < 0.14) {
    const huePick = rng();
    if (huePick < 0.4) emission = [2.4, 1.5, 0.55];
    else if (huePick < 0.75) emission = [0.45, 1.65, 2.5];
    else emission = [2.2, 0.55, 1.1];
  }
  return { color, roughness, metallic, coat: base.coat, emission };
}

function buildTier1Scene() {
  const rng = mulberry32(133701);
  const meshes = [
    makeSubdividedBox(1, 1, 1, 4),                      // 0: 192 tris (floor/walls/pedestals)
    makeFlutedColumn(24, 10, 0.34, 0.40, 4.4, 10, 0.07), // 1: 528 tris (gallery columns)
    makeTorusKnot(52, 16, 2, 3, 0.62, 0.18),            // 2: 1664 tris (hero sculptures)
    makeSculptedSphere(34, 22, 0.64, 0.10, 5),          // 3: 1428 tris (organic sculptures)
    makeArchPanel(28, 5.2, 5.8, 0.55),                  // 4: 240 tris (gallery arches)
    makeFlutedColumn(20, 8, 0.18, 0.42, 1.15, 6, 0.10), // 5: 360 tris (urns/luminaires)
  ];

  const draws = [];
  const addDraw = (meshId, px, py, pz, rx, ry, rz, sx, sy, sz, mat) => {
    draws.push({
      meshId,
      matrix: composeTrsColumnMajor(px, py, pz, rx, ry, rz, sx, sy, sz),
      ...mat,
    });
  };

  // 16 architectural shell pieces (floor tiles, side walls, ceiling ribs)
  for (let i = 0; i < 8; i++) {
    const z = 6 - i * 4.5;
    addDraw(0, 0, -0.25, z, 0, 0, 0, 22, 0.5, 4.5, {
      color: [0.24 + (i % 2) * 0.04, 0.25, 0.27], roughness: 0.48, metallic: 0.06, coat: 0.15, emission: [0, 0, 0],
    });
  }
  for (let i = 0; i < 8; i++) {
    const z = 4 - i * 4.5;
    addDraw(4, 0, 0, z, 0, 0, 0, 3.2, 1.15, 1.2, {
      color: [0.78, 0.75, 0.70], roughness: 0.74, metallic: 0.0, coat: 0.0, emission: [0, 0, 0],
    });
  }

  // 48 fluted columns flanking the gallery nave
  for (let i = 0; i < 48; i++) {
    const side = (i % 2 === 0) ? -1 : 1;
    const row = Math.floor(i / 2);
    const lane = row % 2;
    const z = 8 - Math.floor(row / 2) * 2.9;
    const x = side * (4.4 + lane * 3.1);
    const mat = sampleMaterial(rng, false);
    addDraw(1, x, 2.2, z, 0, rng() * 0.4, 0, 1.0, 1.0 + (i % 3) * 0.08, 1.0, mat);
  }

  // 64 sculpted gallery hero artworks (alternating torus knots & bumped orbs)
  for (let i = 0; i < 64; i++) {
    const col = i % 8;
    const row = Math.floor(i / 8);
    const x = (col - 3.5) * 2.4 + (rng() - 0.5) * 0.35;
    const z = 4.0 - row * 3.8 + (rng() - 0.5) * 0.45;
    const y = 1.45 + (i % 3) * 0.35;
    const meshId = (i % 2 === 0) ? 2 : 3;
    const mat = sampleMaterial(rng, true);
    const s = 0.72 + rng() * 0.48;
    addDraw(meshId, x, y, z, rng() * 1.4, rng() * 6.28, rng() * 0.5, s, s, s, mat);
  }

  // 64 plinth pedestals under artworks
  for (let i = 0; i < 64; i++) {
    const col = i % 8;
    const row = Math.floor(i / 8);
    const x = (col - 3.5) * 2.4;
    const z = 4.0 - row * 3.8;
    const h = 0.85 + (i % 3) * 0.35;
    const mat = sampleMaterial(rng, false);
    addDraw(0, x, h * 0.5, z, 0, (i % 4) * 0.15, 0, 0.92, h, 0.92, mat);
  }

  // 64 sculpted urns / hanging luminaires (total draws = 16 + 48 + 64 + 64 + 64 = 256!)
  for (let i = 0; i < 64; i++) {
    const col = i % 8;
    const row = Math.floor(i / 8);
    const x = (col - 3.5) * 2.45;
    const z = 2.5 - row * 3.8;
    const isHanging = i % 2 === 0;
    const y = isHanging ? 4.85 : 0.65;
    const mat = isHanging
      ? { color: [0.95, 0.88, 0.72], roughness: 0.25, metallic: 0.5, coat: 0.0, emission: [2.2, 1.6, 0.8] }
      : sampleMaterial(rng, true);
    addDraw(5, x, y, z, isHanging ? Math.PI : 0, rng() * 6.28, 0, 0.9, 0.9, 0.9, mat);
  }

  const lights = [];
  for (let i = 0; i < 6; i++) {
    const side = (i % 2 === 0) ? -1 : 1;
    lights.push({
      type: "point",
      basePos: [side * 4.2, 3.8, 2.0 - i * 4.5],
      color: i % 2 === 0 ? [1.0, 0.84, 0.62] : [0.68, 0.84, 1.0],
      intensity: 4.2,
      radius: 11.0,
      phase: i * 1.1,
      amp: [0.6, 0.25, 0.4],
    });
  }

  return {
    id: "tier1",
    name: "Tier 1: Gallery Hero + Multi-Mesh (256 PBR Meshes, ~150k Tris)",
    meshes,
    draws,
    instancedGroups: [],
    lights,
    camera: {
      baseEye: [0.0, 3.1, 11.2],
      baseTarget: [0.0, 2.0, -8.0],
      orbitX: 2.2,
      orbitY: 0.35,
      orbitZ: 0.8,
      fovY: 55,
      near: 0.2,
      far: 200,
    },
    sunBase: [0.42, 0.86, 0.30],
    sunColor: [2.6, 2.45, 2.2],
    skyZenith: [0.07, 0.11, 0.19],
    skyHorizon: [0.18, 0.22, 0.28],
    exposure: 1.05,
    bloomStrength: 0.25,
    bloomThreshold: 1.0,
    bloomRadius: 0.4,
  };
}

function buildTier2Scene() {
  // Heavy Geometry & Overdraw Crusher:
  // ~1.18M triangles across 1,600 overlapping occluded opaque meshes (960 unique draws +
  // 8 instanced groups x 80 instances = 968 draw items <= 1024 so even baseline e96002e
  // renders 100% of every triangle without truncation!) arranged in deep layered architectural
  // occlusion bays producing 4x-6x depth complexity along the camera view ray.
  const rng = mulberry32(233702);
  const meshes = [
    makeArchPanel(32, 9.6, 6.4, 0.85),                // 0: 272 tris (thick corridor occlusion baffles)
    makeTorusKnot(46, 14, 2, 3, 0.72, 0.22),          // 1: 1288 tris (dense occluded hero sculptures)
    makeSculptedSphere(32, 20, 0.76, 0.12, 6),        // 2: 1216 tris (layered carved reliefs/orbs)
    makeFlutedColumn(28, 16, 0.44, 0.50, 5.8, 12, 0.08), // 3: ~952 tris (heavy fluted columns)
    makeSubdividedBox(1, 1, 1, 4),                    // 4: 192 tris (corridor walls, ceilings, slabs)
    makeSculptedSphere(12, 10, 0.38, 0.08, 4),        // 5: 216 tris (instanced architectural medallions)
  ];

  const draws = [];
  const addDraw = (meshId, px, py, pz, rx, ry, rz, sx, sy, sz, mat) => {
    draws.push({
      meshId,
      matrix: composeTrsColumnMajor(px, py, pz, rx, ry, rz, sx, sy, sz),
      ...mat,
    });
  };

  // 10 deep occlusion layers along -Z from z = +3 down to z = -24 (creates 4x-6x overdraw)
  const layers = 10;
  // Layer 0..9: floor/ceiling/side slabs + thick arch baffles + central occlusion screens (80 meshes)
  for (let l = 0; l < layers; l++) {
    const z = 3.0 - l * 3.0;
    addDraw(4, 0, -0.3, z, 0, 0, 0, 14.0, 0.6, 3.2, sampleMaterial(rng, false));
    addDraw(4, 0, 6.7, z, 0, 0, 0, 14.0, 0.6, 3.2, sampleMaterial(rng, false));
    addDraw(4, -6.8, 3.2, z, 0, 0, 0, 0.7, 6.8, 3.2, sampleMaterial(rng, false));
    addDraw(4, 6.8, 3.2, z, 0, 0, 0, 0.7, 6.8, 3.2, sampleMaterial(rng, false));
    addDraw(0, 0, 0, z, 0, 0, 0, 1.35, 1.0, 1.0, sampleMaterial(rng, false));
    // Overlapping partial occlusion walls staggered left/right/center per layer
    const screenX = (l % 3 - 1) * 2.1;
    addDraw(4, screenX, 2.3, z - 0.75, 0, (l % 2 ? 0.08 : -0.08), 0, 3.6, 4.4, 0.45, sampleMaterial(rng, false));
    addDraw(3, -3.4, 2.9, z - 0.5, 0, 0, 0, 1.05, 1.0, 1.05, sampleMaterial(rng, false));
    addDraw(3, 3.4, 2.9, z - 0.5, 0, 0, 0, 1.05, 1.0, 1.05, sampleMaterial(rng, false));
  }

  // 880 dense overlapping sculpted objects packed across the 10 depth bays (total unique draws = 960)
  // Intentionally interleaved in mixed depth order (realistic unsorted world submission).
  for (let i = 0; i < 880; i++) {
    const layer = (i * 7 + 3) % layers; // deterministic scrambled depth order
    const z = 3.2 - layer * 3.0 - rng() * 2.5;
    const x = (rng() - 0.5) * 11.2;
    const y = 0.6 + rng() * 5.2;
    const pick = i % 3;
    const meshId = pick === 0 ? 1 : (pick === 1 ? 2 : 3);
    const sx = meshId === 3 ? 0.52 : (0.68 + rng() * 0.52);
    const sy = meshId === 3 ? 0.48 : sx;
    const sz = sx;
    const mat = sampleMaterial(rng, true);
    addDraw(meshId, x, y, z, rng() * 3.14, rng() * 6.28, rng() * 3.14, sx, sy, sz, mat);
  }

  // 8 instanced prop groups (8 x 80 = 640 identical decorative medallions -> 8 draw calls via
  // THREE.InstancedMesh in Three.js and isInstancedBatch in Flint). Total meshes = 1,600!
  const instancedGroups = [];
  for (let g = 0; g < 8; g++) {
    const count = 80;
    const matrices = new Float32Array(count * 16);
    for (let k = 0; k < count; k++) {
      const layer = k % layers;
      const z = 2.6 - layer * 3.0 - (g % 2) * 0.9;
      const x = ((k * 13 + g * 5) % 11 - 5) * 1.15;
      const y = 0.55 + ((k + g) % 6) * 0.95;
      const s = 0.55 + (k % 4) * 0.14;
      const m = composeTrsColumnMajor(x, y, z, k * 0.3, g * 0.7, 0, s, s, s);
      matrices.set(m, k * 16);
    }
    instancedGroups.push({
      meshId: 5,
      count,
      matrices,
      ...sampleMaterial(rng, false),
    });
  }

  const lights = [];
  for (let i = 0; i < 4; i++) {
    lights.push({
      type: "point",
      basePos: [(i % 2 === 0 ? -2.8 : 2.8), 4.6, 1.0 - i * 7.0],
      color: i % 2 === 0 ? [1.0, 0.82, 0.58] : [0.64, 0.82, 1.0],
      intensity: 4.5,
      radius: 12.0,
      phase: i * 1.5,
      amp: [0.5, 0.2, 0.5],
    });
  }

  return {
    id: "tier2",
    name: "Tier 2: Heavy Geometry & Overdraw Crusher (1,600 Meshes, ~1.18M Tris, 4-6x Depth)",
    meshes,
    draws,
    instancedGroups,
    lights,
    camera: {
      baseEye: [0.0, 2.85, 8.8],
      baseTarget: [0.0, 2.65, -14.0],
      orbitX: 1.4,
      orbitY: 0.28,
      orbitZ: 0.9,
      fovY: 55,
      near: 0.2,
      far: 200,
    },
    sunBase: [0.35, 0.88, 0.32],
    sunColor: [2.5, 2.38, 2.15],
    skyZenith: [0.05, 0.08, 0.14],
    skyHorizon: [0.15, 0.18, 0.24],
    exposure: 1.05,
    bloomStrength: 0.22,
    bloomThreshold: 1.0,
    bloomRadius: 0.38,
  };
}

function buildTier3Scene(lightCount) {
  // Dynamic Lighting Stress: 32, 64, or 128 active animated point + spot lights
  // illuminating a ~250k-triangle glossy/rough PBR architectural hall.
  const rng = mulberry32(333700 + lightCount);
  const meshes = [
    makeSubdividedBox(1, 1, 1, 4),                    // 0: 192 tris (polished floor, walls, vaults)
    makeFlutedColumn(28, 14, 0.42, 0.48, 5.4, 12, 0.07), // 1: 840 tris (reflective columns)
    makeTorusKnot(48, 16, 2, 3, 0.72, 0.20),          // 2: 1536 tris (specular sculptures)
    makeSculptedSphere(32, 20, 0.74, 0.09, 5),        // 3: 1216 tris (metallic/ceramic orbs)
    makeArchPanel(28, 8.6, 6.2, 0.65),                // 4: 240 tris (hall arches)
  ];

  const draws = [];
  const addDraw = (meshId, px, py, pz, rx, ry, rz, sx, sy, sz, mat) => {
    draws.push({
      meshId,
      matrix: composeTrsColumnMajor(px, py, pz, rx, ry, rz, sx, sy, sz),
      ...mat,
    });
  };

  // Architectural hall shell (24 meshes)
  for (let i = 0; i < 12; i++) {
    const z = 8.0 - i * 3.4;
    addDraw(0, 0, -0.25, z, 0, 0, 0, 20.0, 0.5, 3.4, {
      color: [0.22, 0.23, 0.26], roughness: 0.28, metallic: 0.15, coat: 0.35, emission: [0, 0, 0],
    });
    addDraw(4, 0, 0, z, 0, 0, 0, 2.2, 1.05, 1.0, {
      color: [0.58, 0.56, 0.54], roughness: 0.55, metallic: 0.12, coat: 0.0, emission: [0, 0, 0],
    });
  }

  // 48 fluted columns (48 * 840 = ~40k tris)
  for (let i = 0; i < 48; i++) {
    const side = (i % 2 === 0) ? -1 : 1;
    const row = Math.floor(i / 2);
    const x = side * (4.2 + (row % 2) * 3.4);
    const z = 7.5 - Math.floor(row / 2) * 3.2;
    const mat = sampleMaterial(rng, false);
    mat.roughness = Math.max(0.14, mat.roughness * 0.75); // glossy highlights under dynamic lights
    addDraw(1, x, 2.7, z, 0, rng() * 0.5, 0, 1.0, 1.0, 1.0, mat);
  }

  // 168 sculpted specular/matte PBR objects (~210k tris -> total ~255k tris across 240 meshes!)
  for (let i = 0; i < 168; i++) {
    const col = i % 7;
    const row = Math.floor(i / 7);
    const x = (col - 3) * 2.55 + (rng() - 0.5) * 0.45;
    const z = 6.5 - row * 1.65 + (rng() - 0.5) * 0.35;
    const y = 0.85 + (i % 4) * 0.85;
    const meshId = (i % 2 === 0) ? 2 : 3;
    const mat = sampleMaterial(rng, false);
    if (i % 3 === 0) {
      mat.metallic = 0.88;
      mat.roughness = 0.18 + rng() * 0.16;
    }
    const s = 0.65 + rng() * 0.42;
    addDraw(meshId, x, y, z, rng() * 2.0, rng() * 6.28, rng() * 1.0, s, s, s, mat);
  }

  // Active dynamic point (~75%) and spot (~25%) lights illuminating the hall
  const lights = [];
  const palette = [
    [1.0, 0.48, 0.22],
    [0.25, 0.76, 1.0],
    [1.0, 0.86, 0.42],
    [0.95, 0.32, 0.74],
    [0.36, 1.0, 0.62],
    [0.68, 0.48, 1.0],
  ];
  for (let i = 0; i < lightCount; i++) {
    const isSpot = (i % 4 === 3);
    const t = i / Math.max(1, lightCount);
    const col = palette[i % palette.length];
    const x = (rng() - 0.5) * 16.0;
    const y = isSpot ? (4.6 + rng() * 1.4) : (1.1 + rng() * 3.8);
    const z = 6.0 - t * 34.0 + (rng() - 0.5) * 2.2;
    lights.push({
      type: isSpot ? "spot" : "point",
      basePos: [x, y, z],
      dir: isSpot ? [(rng() - 0.5) * 0.35, -1.0, (rng() - 0.5) * 0.35] : [0, -1, 0],
      innerCos: 0.88,
      outerCos: 0.72,
      color: col,
      intensity: isSpot ? 4.8 : 3.2,
      radius: isSpot ? 11.5 : 8.5,
      phase: rng() * Math.PI * 2,
      amp: [0.85, 0.45, 0.85],
    });
  }

  return {
    id: `tier3_${lightCount}`,
    name: `Tier 3 (${lightCount} Lights): Dynamic Lighting Stress (${lightCount} Point/Spot Lights, ~255k Tris)`,
    meshes,
    draws,
    instancedGroups: [],
    lights,
    camera: {
      baseEye: [0.0, 3.2, 11.5],
      baseTarget: [0.0, 2.0, -10.0],
      orbitX: 2.0,
      orbitY: 0.3,
      orbitZ: 0.75,
      fovY: 55,
      near: 0.2,
      far: 200,
    },
    sunBase: [0.25, 0.90, 0.35],
    sunColor: [0.65, 0.70, 0.85], // subdued key sun so dynamic lights dominate
    skyZenith: [0.03, 0.05, 0.10],
    skyHorizon: [0.08, 0.10, 0.16],
    exposure: 1.0,
    bloomStrength: 0.28,
    bloomThreshold: 0.95,
    bloomRadius: 0.42,
  };
}

function buildTier4Scene() {
  // Mega-Overdraw Stress Test:
  // 16 deep vaulted occlusion bays from z = +4 .. -44 producing 8x-12x depth complexity
  // along the camera view ray:
  // - 2,400 unique opaque PBR draws (128 structural bay/occluder meshes + 2,272 dense
  //   overlapping sculpted meshes in deterministic scrambled depth order)
  // - 16 instanced prop groups x 100 instances = 1,600 instanced props
  // - 4,000 total mesh instances, ~3.20M triangles, 8 dynamic lights, 1024^2 shadow map.
  const rng = mulberry32(433704);
  const meshes = [
    makeArchPanel(32, 9.6, 6.4, 0.85),                    // 0: 272 tris (vaulted arch occlusion baffles)
    makeTorusKnot(48, 14, 2, 3, 0.74, 0.22),              // 1: 1344 tris (dense occluded hero sculptures)
    makeSculptedSphere(32, 21, 0.78, 0.12, 6),            // 2: 1280 tris (layered carved reliefs/orbs)
    makeFlutedColumn(30, 16, 0.44, 0.50, 5.8, 12, 0.08),  // 3: 1020 tris (heavy fluted columns)
    makeSubdividedBox(1, 1, 1, 4),                        // 4: 192 tris (corridor slabs & occlusion screens)
    makeSculptedSphere(12, 11, 0.40, 0.08, 4),            // 5: 240 tris (instanced architectural medallions)
  ];

  const draws = [];
  const addDraw = (meshId, px, py, pz, rx, ry, rz, sx, sy, sz, mat) => {
    draws.push({
      meshId,
      matrix: composeTrsColumnMajor(px, py, pz, rx, ry, rz, sx, sy, sz),
      ...mat,
    });
  };

  // 16 deep vaulted occlusion bays along -Z from z = +4.0 down to z = -44.0 (step = 3.2m)
  // 16 bays x 8 structural/occluder pieces = 128 unique draws
  const bays = 16;
  for (let b = 0; b < bays; b++) {
    const z = 4.0 - b * 3.2;
    addDraw(4, 0, -0.3, z, 0, 0, 0, 14.4, 0.6, 3.4, sampleMaterial(rng, false));
    addDraw(4, 0, 6.7, z, 0, 0, 0, 14.4, 0.6, 3.4, sampleMaterial(rng, false));
    addDraw(4, -7.0, 3.2, z, 0, 0, 0, 0.7, 6.8, 3.4, sampleMaterial(rng, false));
    addDraw(4, 7.0, 3.2, z, 0, 0, 0, 0.7, 6.8, 3.4, sampleMaterial(rng, false));
    addDraw(0, 0, 0, z, 0, 0, 0, 1.38, 1.0, 1.0, sampleMaterial(rng, false));
    // Staggered overlapping partial occlusion baffles to sustain 8x-12x overdraw depth
    const screenX = ((b % 3) - 1) * 2.15;
    addDraw(4, screenX, 2.4, z - 0.85, 0, (b % 2 ? 0.09 : -0.09), 0, 3.8, 4.6, 0.45, sampleMaterial(rng, false));
    addDraw(3, -3.5, 2.9, z - 0.55, 0, 0, 0, 1.05, 1.0, 1.05, sampleMaterial(rng, false));
    addDraw(3, 3.5, 2.9, z - 0.55, 0, 0, 0, 1.05, 1.0, 1.05, sampleMaterial(rng, false));
  }

  // 2,272 dense overlapping sculpted PBR objects scrambled across all 16 bays
  // Total unique opaque PBR draws = 128 + 2,272 = 2,400!
  for (let i = 0; i < 2272; i++) {
    const bay = (i * 11 + 5) % bays; // coprime stride -> deterministic scrambled depth order
    const z = 4.2 - bay * 3.2 - rng() * 2.8;
    const x = (rng() - 0.5) * 11.4;
    const y = 0.55 + rng() * 5.3;
    const pick = i % 3;
    const meshId = pick === 0 ? 1 : (pick === 1 ? 2 : 3);
    const sx = meshId === 3 ? 0.52 : (0.68 + rng() * 0.50);
    const sy = meshId === 3 ? 0.48 : sx;
    const sz = sx;
    const mat = sampleMaterial(rng, true);
    addDraw(meshId, x, y, z, rng() * 3.14, rng() * 6.28, rng() * 3.14, sx, sy, sz, mat);
  }

  // 16 instanced prop groups x 100 instances = 1,600 instanced props -> 4,000 total mesh instances!
  const instancedGroups = [];
  for (let g = 0; g < 16; g++) {
    const count = 100;
    const matrices = new Float32Array(count * 16);
    for (let k = 0; k < count; k++) {
      const bay = (k * 5 + g) % bays;
      const z = 3.6 - bay * 3.2 - (g % 2) * 1.1;
      const x = (((k * 13 + g * 7) % 11) - 5) * 1.15;
      const y = 0.55 + ((k + g) % 6) * 0.96;
      const s = 0.55 + (k % 4) * 0.14;
      const m = composeTrsColumnMajor(x, y, z, k * 0.27, g * 0.53, 0, s, s, s);
      matrices.set(m, k * 16);
    }
    instancedGroups.push({
      meshId: 5,
      count,
      matrices,
      ...sampleMaterial(rng, false),
    });
  }

  // 8 dynamic lights distributed through the 16 vaulted bays
  const lights = [];
  for (let i = 0; i < 8; i++) {
    const isSpot = (i % 4 === 3);
    lights.push({
      type: isSpot ? "spot" : "point",
      basePos: [(i % 2 === 0 ? -2.9 : 2.9), isSpot ? 5.2 : 4.4, 2.0 - i * 6.0],
      dir: isSpot ? [(i % 2 === 0 ? 0.15 : -0.15), -1.0, -0.15] : [0, -1, 0],
      innerCos: 0.88,
      outerCos: 0.72,
      color: i % 2 === 0 ? [1.0, 0.82, 0.58] : [0.64, 0.84, 1.0],
      intensity: isSpot ? 5.2 : 4.4,
      radius: 13.0,
      phase: i * 1.15,
      amp: [0.55, 0.22, 0.55],
    });
  }

  return {
    id: "tier4",
    name: "Tier 4: Mega-Overdraw Vault (4,000 Instances, ~3.20M Tris, 8-12x Depth, 8 Lights)",
    meshes,
    draws,
    instancedGroups,
    lights,
    camera: {
      baseEye: [0.0, 2.9, 9.8],
      baseTarget: [0.0, 2.7, -26.0],
      orbitX: 1.5,
      orbitY: 0.28,
      orbitZ: 0.95,
      fovY: 55,
      near: 0.2,
      far: 240,
    },
    sunBase: [0.35, 0.88, 0.32],
    sunColor: [2.5, 2.38, 2.15],
    skyZenith: [0.05, 0.08, 0.14],
    skyHorizon: [0.15, 0.18, 0.24],
    exposure: 1.05,
    bloomStrength: 0.22,
    bloomThreshold: 1.0,
    bloomRadius: 0.38,
  };
}

export function buildHeavyScene(tierId) {
  let scene;
  if (tierId === "tier1") scene = buildTier1Scene();
  else if (tierId === "tier2") scene = buildTier2Scene();
  else if (tierId === "tier3_32") scene = buildTier3Scene(32);
  else if (tierId === "tier3_64") scene = buildTier3Scene(64);
  else if (tierId === "tier3_128") scene = buildTier3Scene(128);
  else if (tierId === "tier4") scene = buildTier4Scene();
  else throw new Error(`Unknown benchmark tier: ${tierId}`);

  // Compute exact scene geometry totals for auditability
  let totalTriangles = 0;
  let totalInstances = 0;
  for (const d of scene.draws) {
    totalTriangles += scene.meshes[d.meshId].triangleCount;
    totalInstances += 1;
  }
  for (const g of scene.instancedGroups) {
    totalTriangles += scene.meshes[g.meshId].triangleCount * g.count;
    totalInstances += g.count;
  }
  scene.summary = {
    tierId: scene.id,
    name: scene.name,
    uniqueGeometries: scene.meshes.length,
    drawItems: scene.draws.length + scene.instancedGroups.length,
    uniqueMeshDraws: scene.draws.length,
    instancedGroups: scene.instancedGroups.length,
    totalMeshInstances: totalInstances,
    totalTriangles,
    requestedLights: scene.lights.length,
    shadowSize: BENCH_SHADOW_SIZE,
    bloomStrength: scene.bloomStrength,
  };
  return scene;
}

export function evaluateFramePose(scene, frameIndex, totalFrames) {
  const t = totalFrames > 1 ? frameIndex / totalFrames : 0;
  const ang = t * Math.PI * 2;
  const cam = scene.camera;
  const eye = [
    cam.baseEye[0] + Math.sin(ang) * cam.orbitX,
    cam.baseEye[1] + Math.sin(ang * 2.0) * cam.orbitY,
    cam.baseEye[2] + (Math.cos(ang) - 1.0) * cam.orbitZ,
  ];
  const target = [
    cam.baseTarget[0] + Math.sin(ang * 0.5) * 0.6,
    cam.baseTarget[1],
    cam.baseTarget[2],
  ];
  // Subtle sun angle drift each frame so shadow frustum & light direction are genuinely dynamic
  const sunYaw = Math.sin(ang) * 0.08 + frameIndex * 0.0012;
  const cs = Math.cos(sunYaw), sn = Math.sin(sunYaw);
  const sb = scene.sunBase;
  const sunDir = [
    sb[0] * cs - sb[2] * sn,
    sb[1],
    sb[0] * sn + sb[2] * cs,
  ];
  const sl = Math.hypot(sunDir[0], sunDir[1], sunDir[2]) || 1;
  sunDir[0] /= sl; sunDir[1] /= sl; sunDir[2] /= sl;

  return { eye, target, sunDir, timeSec: frameIndex / 60.0 };
}

export function packFlintLights(scene, timeSec, outBuffer) {
  const n = scene.lights.length;
  const buf = outBuffer && outBuffer.length >= n * 16 ? outBuffer : new Float32Array(n * 16);
  for (let i = 0; i < n; i++) {
    const l = scene.lights[i];
    const p = i * 16;
    const ph = l.phase + timeSec * 1.4;
    const x = l.basePos[0] + Math.sin(ph) * l.amp[0];
    const y = l.basePos[1] + Math.cos(ph * 1.3) * l.amp[1];
    const z = l.basePos[2] + Math.cos(ph * 0.8) * l.amp[2];
    buf[p + 0] = x;
    buf[p + 1] = y;
    buf[p + 2] = z;
    buf[p + 3] = l.radius;
    buf[p + 4] = l.color[0];
    buf[p + 5] = l.color[1];
    buf[p + 6] = l.color[2];
    buf[p + 7] = l.intensity;
    if (l.type === "spot") {
      const dx = l.dir[0], dy = l.dir[1], dz = l.dir[2];
      const dl = Math.hypot(dx, dy, dz) || 1;
      buf[p + 8] = dx / dl;
      buf[p + 9] = dy / dl;
      buf[p + 10] = dz / dl;
      buf[p + 11] = 1.0;
      buf[p + 12] = l.innerCos;
      buf[p + 13] = l.outerCos;
      buf[p + 14] = 0.0;
      buf[p + 15] = 0.0;
    } else {
      buf[p + 8] = 0; buf[p + 9] = -1; buf[p + 10] = 0; buf[p + 11] = 0;
      buf[p + 12] = 0; buf[p + 13] = 0; buf[p + 14] = 0; buf[p + 15] = 0;
    }
  }
  return buf;
}

export function packSkyRgbU32(rgb) {
  // Flint's `_unpackSkyRgb` applies gamma-2.0 (`(c/255)^2`) to recover linear sky radiance,
  // so encode linear sky RGB with `sqrt` to match Three.js's linear sky/hemisphere color.
  const r = Math.max(0, Math.min(255, Math.round(Math.sqrt(Math.max(0, rgb[0])) * 255)));
  const g = Math.max(0, Math.min(255, Math.round(Math.sqrt(Math.max(0, rgb[1])) * 255)));
  const b = Math.max(0, Math.min(255, Math.round(Math.sqrt(Math.max(0, rgb[2])) * 255)));
  return ((0xff << 24) | (r << 16) | (g << 8) | b) >>> 0;
}

export function computeStats(samples) {
  if (!samples || samples.length === 0) {
    return { count: 0, median: null, mean: null, p90: null, p10: null, iqr: null, min: null, max: null };
  }
  const s = Array.from(samples).filter(Number.isFinite).sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) {
    return { count: 0, median: null, mean: null, p90: null, p10: null, iqr: null, min: null, max: null };
  }
  const pct = (p) => {
    const idx = (n - 1) * p;
    const lo = Math.floor(idx);
    const hi = Math.min(n - 1, Math.ceil(idx));
    return s[lo] + (s[hi] - s[lo]) * (idx - lo);
  };
  let sum = 0;
  for (let i = 0; i < n; i++) sum += s[i];
  const q25 = pct(0.25);
  const q75 = pct(0.75);
  return {
    count: n,
    median: pct(0.5),
    mean: sum / n,
    p10: pct(0.1),
    p90: pct(0.9),
    iqr: q75 - q25,
    min: s[0],
    max: s[n - 1],
  };
}
