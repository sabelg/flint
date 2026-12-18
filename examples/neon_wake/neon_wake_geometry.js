// Flint Neon Wake v2 — TRON: Legacy / Blade Runner 2049 Procedural 3D Geometry
// Powered by Flint Engine v5 WebGPU v37 (zero Three.js, zero external dependencies).
// Features:
//  - Sleek gull-wing needle-nose TRON interceptor with razor-thin glowing trim
//  - Cohesive obsidian + cyan-teal megacity canyon with vertical pinstripe mullions,
//    dense distant skyline silhouettes, sweeping curved sky-viaduct & overhead orbital arch
//  - Wide sweeping translucent 3D energy-curtain wakes + blazing twin parallel engine ribbons

export const ARENA_HALF_SIZE = 740.0;
export const MAX_TRAIL_SAMPLES = 96;

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function rng() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class MeshBuilder {
  constructor() {
    this.pos = [];
    this.norm = [];
    this.uv = [];
    this.idx = [];
  }

  addTri(a, b, c, nx, ny, nz, ua = [0, 0], ub = [1, 0], uc = [0, 1]) {
    const base = this.pos.length / 3;
    if (nx === undefined) {
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      nx = uy * vz - uz * vy;
      ny = uz * vx - ux * vz;
      nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1.0;
      nx /= len; ny /= len; nz /= len;
    }
    this.pos.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
    this.norm.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
    this.uv.push(ua[0], ua[1], ub[0], ub[1], uc[0], uc[1]);
    this.idx.push(base, base + 1, base + 2);
  }

  addQuad(a, b, c, d, nx, ny, nz) {
    const base = this.pos.length / 3;
    if (nx === undefined) {
      const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
      const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
      nx = uy * vz - uz * vy;
      ny = uz * vx - ux * vz;
      nz = ux * vy - uy * vx;
      const len = Math.hypot(nx, ny, nz) || 1.0;
      nx /= len; ny /= len; nz /= len;
    }
    this.pos.push(
      a[0], a[1], a[2],
      b[0], b[1], b[2],
      c[0], c[1], c[2],
      d[0], d[1], d[2],
    );
    this.norm.push(nx, ny, nz, nx, ny, nz, nx, ny, nz, nx, ny, nz);
    this.uv.push(0, 0, 1, 0, 1, 1, 0, 1);
    this.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  addBox(cx, cy, cz, sx, sy, sz) {
    const hx = sx * 0.5, hy = sy * 0.5, hz = sz * 0.5;
    const x0 = cx - hx, x1 = cx + hx;
    const y0 = cy - hy, y1 = cy + hy;
    const z0 = cz - hz, z1 = cz + hz;
    this.addQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], 0, 0, 1);
    this.addQuad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], 0, 0, -1);
    this.addQuad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], 1, 0, 0);
    this.addQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], -1, 0, 0);
    this.addQuad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], 0, 1, 0);
    this.addQuad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], 0, -1, 0);
  }

  addBeam(p0, p1, radius) {
    const dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-4) return;
    const fx = dx / len, fy = dy / len, fz = dz / len;
    const ref = Math.abs(fy) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    let rx = fy * ref[2] - fz * ref[1];
    let ry = fz * ref[0] - fx * ref[2];
    let rz = fx * ref[1] - fy * ref[0];
    const rl = Math.hypot(rx, ry, rz) || 1.0;
    rx /= rl; ry /= rl; rz /= rl;
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    const dirs = [
      [rx, ry, rz],
      [ux, uy, uz],
      [-rx, -ry, -rz],
      [-ux, -uy, -uz],
    ];
    const r0 = dirs.map((d) => [p0[0] + d[0] * radius, p0[1] + d[1] * radius, p0[2] + d[2] * radius]);
    const r1 = dirs.map((d) => [p1[0] + d[0] * radius, p1[1] + d[1] * radius, p1[2] + d[2] * radius]);
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) & 3;
      this.addQuad(r0[i], r0[j], r1[j], r1[i]);
    }
  }

  addTorus(cx, cy, cz, majorR, minorR, majorSegs, minorSegs, tiltX = 0.0, tiltZ = 0.0) {
    const base = this.pos.length / 3;
    const ctx = Math.cos(tiltX), stx = Math.sin(tiltX);
    const ctz = Math.cos(tiltZ), stz = Math.sin(tiltZ);
    const xform = (x, y, z) => {
      const y1 = y * ctx - z * stx;
      const z1 = y * stx + z * ctx;
      const x2 = x * ctz - y1 * stz;
      const y2 = x * stz + y1 * ctz;
      return [x2, y2, z1];
    };
    for (let i = 0; i <= majorSegs; i++) {
      const u = (i / majorSegs) * Math.PI * 2;
      const cu = Math.cos(u), su = Math.sin(u);
      for (let j = 0; j <= minorSegs; j++) {
        const v = (j / minorSegs) * Math.PI * 2;
        const cv = Math.cos(v), sv = Math.sin(v);
        const r = majorR + minorR * cv;
        const p = xform(r * cu, minorR * sv, r * su);
        const n = xform(cv * cu, sv, cv * su);
        this.pos.push(cx + p[0], cy + p[1], cz + p[2]);
        this.norm.push(n[0], n[1], n[2]);
        this.uv.push(i / majorSegs, j / minorSegs);
      }
    }
    const stride = minorSegs + 1;
    for (let i = 0; i < majorSegs; i++) {
      for (let j = 0; j < minorSegs; j++) {
        const a = base + i * stride + j;
        const b = a + stride;
        const c = b + 1;
        const d = a + 1;
        this.idx.push(a, b, c, a, c, d);
      }
    }
  }

  addConeZ(cx, cy, zTip, zBase, radius, segs = 10) {
    const base = this.pos.length / 3;
    const dz = zBase - zTip;
    const slope = radius / (Math.abs(dz) || 1);
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      const nl = Math.hypot(ca, sa, slope) || 1;
      const nx = ca / nl, ny = sa / nl, nz = (dz >= 0 ? -slope : slope) / nl;
      this.pos.push(cx, cy, zTip);
      this.norm.push(nx, ny, nz);
      this.uv.push(i / segs, 0);
      this.pos.push(cx + ca * radius, cy + sa * radius, zBase);
      this.norm.push(nx, ny, nz);
      this.uv.push(i / segs, 1);
    }
    for (let i = 0; i < segs; i++) {
      const t0 = base + i * 2;
      const b0 = t0 + 1;
      const b1 = t0 + 3;
      if (dz >= 0) this.idx.push(t0, b1, b0);
      else this.idx.push(t0, b0, b1);
    }
  }

  build() {
    return {
      source: {
        positions: new Float32Array(this.pos),
        normals: new Float32Array(this.norm),
        uvs: new Float32Array(this.uv),
        indices: new Uint32Array(this.idx),
      },
      topologyRevision: 1,
      uploadRevision: 1,
    };
  }
}

// ============================================================================
// 1. Sleek Gull-Wing Needle-Nose TRON Interceptor (forward = +Z, up = +Y)
// ============================================================================
export function buildFighterJetMeshes() {
  const body = new MeshBuilder();
  const trim = new MeshBuilder();
  const canopy = new MeshBuilder();
  const thrusters = new MeshBuilder();

  // Ultra-sleek stealth needle-nose fuselage (z = +6.4 down to z = -3.8)
  const nose = [0, -0.02, 6.4];
  const r1 = [
    [0.0, 0.36, 3.1], [0.62, 0.04, 3.1], [0.44, -0.22, 3.1],
    [-0.44, -0.22, 3.1], [-0.62, 0.04, 3.1],
  ];
  const r2 = [
    [0.0, 0.68, 0.2], [1.28, 0.12, 0.2], [0.92, -0.32, 0.2],
    [-0.92, -0.32, 0.2], [-1.28, 0.12, 0.2],
  ];
  const r3 = [
    [0.0, 0.44, -3.5], [1.35, 0.08, -3.5], [1.15, -0.28, -3.5],
    [-1.15, -0.28, -3.5], [-1.35, 0.08, -3.5],
  ];
  const tailC = [0, 0.06, -3.65];

  for (let i = 0; i < 5; i++) {
    const j = (i + 1) % 5;
    body.addTri(nose, r1[j], r1[i]);
    body.addQuad(r1[i], r1[j], r2[j], r2[i]);
    body.addQuad(r2[i], r2[j], r3[j], r3[i]);
    body.addTri(tailC, r3[i], r3[j]);
  }

  // Sculpted Gull-Wing / Twin-Notch Delta Wings (signature Vector Wake silhouette!)
  for (const s of [-1, 1]) {
    // Inner main delta wing (sweeps steeply back from chine)
    const iF = [s * 0.95, 0.06, 1.85];
    const iB = [s * 1.25, 0.05, -2.95];
    const mF = [s * 3.15, -0.18, -1.05];
    const mB = [s * 2.85, -0.18, -2.65];
    // Outer sleek swept wingblade (notched slightly back & angled!)
    const oF = [s * 5.75, -0.06, -2.65];
    const oB = [s * 5.25, -0.06, -3.55];

    const addWingPanel = (a, b, c, d, thk) => {
      const ab = [a[0], a[1] - thk, a[2]];
      const bb = [b[0], b[1] - thk, b[2]];
      const cb = [c[0], c[1] - thk, c[2]];
      const db = [d[0], d[1] - thk, d[2]];
      if (s > 0) {
        body.addQuad(a, b, c, d);
        body.addQuad(db, cb, bb, ab);
        body.addQuad(a, ab, bb, b);
        body.addQuad(c, cb, db, d);
        body.addQuad(b, bb, cb, c);
      } else {
        body.addQuad(d, c, b, a);
        body.addQuad(ab, bb, cb, db);
        body.addQuad(b, bb, ab, a);
        body.addQuad(d, db, cb, c);
        body.addQuad(c, cb, bb, b);
      }
    };
    addWingPanel(iF, mF, mB, iB, 0.16);
    addWingPanel(mF, oF, oB, mB, 0.10);

    // Twin canted stealth vertical tailfins
    const fBF = [s * 0.92, 0.22, -1.35];
    const fBB = [s * 1.05, 0.18, -3.65];
    const fTF = [s * 1.85, 1.48, -2.75];
    const fTB = [s * 1.92, 1.32, -3.85];
    const tOff = s * 0.06;
    const fBF2 = [fBF[0] - tOff, fBF[1], fBF[2]];
    const fBB2 = [fBB[0] - tOff, fBB[1], fBB[2]];
    const fTF2 = [fTF[0] - tOff, fTF[1], fTF[2]];
    const fTB2 = [fTB[0] - tOff, fTB[1], fTB[2]];
    if (s > 0) {
      body.addQuad(fBF, fTF, fTB, fBB);
      body.addQuad(fBB2, fTB2, fTF2, fBF2);
      body.addQuad(fBF, fBF2, fTF2, fTF);
      body.addQuad(fTF, fTF2, fTB2, fTB);
    } else {
      body.addQuad(fBB, fTB, fTF, fBF);
      body.addQuad(fBF2, fTF2, fTB2, fBB2);
      body.addQuad(fTF, fTF2, fBF2, fBF);
      body.addQuad(fTB, fTB2, fTF2, fTF);
    }

    // Twin wide rectangular ion thruster housings (spaced at x = ±0.98m for iconic twin wakes!)
    body.addBox(s * 0.98, 0.0, -3.25, 0.72, 0.42, 1.65);

    // Razor-sharp glowing neon wireframe outline trim (ultra crisp 0.042m!)
    trim.addBeam([0, 0.02, 6.35], [s * 0.64, 0.08, 3.1], 0.040);
    trim.addBeam([s * 0.64, 0.08, 3.1], [s * 0.96, 0.10, 1.85], 0.042);
    trim.addBeam([s * 0.96, 0.10, 1.85], [s * 3.18, -0.15, -1.05], 0.045);
    trim.addBeam([s * 3.18, -0.15, -1.05], [s * 5.78, -0.03, -2.65], 0.045);
    trim.addBeam([s * 5.78, -0.03, -2.65], [s * 5.26, -0.03, -3.56], 0.042);
    trim.addBeam([s * 5.26, -0.03, -3.56], [s * 2.86, -0.15, -2.66], 0.040);
    trim.addBeam([s * 2.86, -0.15, -2.66], [s * 1.28, 0.08, -2.96], 0.040);
    // Tailfin glowing edges
    trim.addBeam(fBF, fTF, 0.038);
    trim.addBeam(fTF, fTB, 0.038);
    // Thruster nozzle rim glow
    trim.addBox(s * 0.98, 0.0, -4.08, 0.64, 0.30, 0.08);

    // Blazing twin white-hot thruster nozzle cores
    thrusters.addConeZ(s * 0.98, 0.0, -5.55, -4.02, 0.28, 10);
  }

  // Sleek dorsal spine neon pinstripe
  trim.addBeam([0, 0.72, 0.2], [0, 0.48, -3.55], 0.036);

  // Dark sleek cockpit canopy
  const cNose = [0, 0.38, 3.1];
  const cMid = [[0, 0.88, 1.15], [0.50, 0.48, 1.15], [-0.50, 0.48, 1.15]];
  const cBack = [0, 0.68, -0.65];
  canopy.addTri(cNose, cMid[1], cMid[0]);
  canopy.addTri(cNose, cMid[0], cMid[2]);
  canopy.addTri(cBack, cMid[0], cMid[1]);
  canopy.addTri(cBack, cMid[2], cMid[0]);
  canopy.addQuad(cNose, cMid[2], cBack, cMid[1]);

  // Sleek ultra-fine holographic Phase Shield halo (keeps gull-wing fighter silhouette crystal-clear!)
  const shield = new MeshBuilder();
  shield.addTorus(0, 0.05, 0.2, 6.7, 0.048, 40, 6, 0.0, 0.0);
  shield.addTorus(0, 0.05, 0.2, 6.7, 0.048, 40, 6, Math.PI * 0.5, 0.0);

  const shockRing = new MeshBuilder();
  shockRing.addTorus(0, 0, 0, 1.0, 0.10, 28, 8, 0, 0);

  return {
    jetBody: body.build(),
    jetTrim: trim.build(),
    jetCanopy: canopy.build(),
    jetThrusters: thrusters.build(),
    shieldShell: shield.build(),
    shockRing: shockRing.build(),
  };
}

// ============================================================================
// 2. Cohesive TRON: Legacy Megacity Canyon + Curved Sky-Viaduct + Skyline Mist
// ============================================================================
export function generateCityLayout(seed = 50537) {
  const rng = mulberry32(seed);
  const buildings = [];
  const beacons = [];

  // Inner dense canyon towers flanking an EPIC wide central boulevard (|x| > 82m)
  // Plus outer skyline silhouettes reaching out to ±700m for Blade Runner depth!
  const cell = 104.0;
  for (let gx = -6; gx <= 6; gx++) {
    for (let gz = -6; gz <= 6; gz++) {
      // Keep the grand central North-South canyon & East-West boulevard wide open!
      if (gx === 0 && Math.abs(gz) <= 5) continue;
      if (gz === 0 && Math.abs(gx) <= 2) continue;

      const cx = gx * cell + (rng() - 0.5) * 18.0;
      const cz = gz * cell + (rng() - 0.5) * 18.0;
      const dist = Math.hypot(cx, cz);
      if (dist > ARENA_HALF_SIZE - 25.0) continue;
      if (Math.abs(cx) < 82.0 && Math.abs(cz) < 420.0) continue;
      if (rng() < 0.16) continue;

      const isCanyonWall = Math.abs(gx) === 1;
      const w = isCanyonWall ? (34.0 + rng() * 24.0) : (28.0 + rng() * 40.0);
      const d = isCanyonWall ? (36.0 + rng() * 28.0) : (28.0 + rng() * 40.0);
      // Towering monumental vertical scale (110m..290m along the canyon!)
      const h = isCanyonWall
        ? (135.0 + rng() * 145.0)
        : (68.0 + rng() * 175.0) * Math.min(1.25, 0.72 + dist / 520.0);

      buildings.push({
        x: cx,
        z: cz,
        w,
        d,
        h,
        isCanyonWall,
        tierH: h > 155 ? h * 0.68 : 0,
        mullions: isCanyonWall ? (4 + Math.floor(rng() * 4)) : (2 + Math.floor(rng() * 3)),
        hasSpire: rng() < 0.35,
      });
    }
  }

  // Monumental central horizon spire tower far down the boulevard (z = -560)
  buildings.push({
    x: 0, z: -560, w: 38, d: 38, h: 320,
    isCanyonWall: true, tierH: 210, mullions: 6, hasSpire: true,
  });

  // 8 subtle cool cyan-teal boulevard canyon lights
  for (let i = 0; i < 8; i++) {
    const zPos = 240.0 - i * 95.0;
    const xPos = (i % 2 === 0 ? -1 : 1) * 58.0;
    beacons.push({
      pos: [xPos, 24.0, zPos],
      color: [0.12, 0.88, 1.0],
      radius: 175.0,
      intensity: 4.5,
    });
  }

  return { buildings, bridges: [], beacons };
}

export function buildCityMeshes(layout) {
  const floor = new MeshBuilder();
  const runwayLines = new MeshBuilder();
  const solids = new MeshBuilder();
  const cyanPinstripes = new MeshBuilder();
  const iceAccents = new MeshBuilder();
  const orbitalArch = new MeshBuilder();

  // 1. Sleek wet dark obsidian floor extending far into the cyan mist
  const gHalf = ARENA_HALF_SIZE + 260.0;
  floor.addBox(0, -1.0, 0, gHalf * 2, 2.0, gHalf * 2);

  // 2. Clean long perspective speed-lanes (Vector Wake highway aesthetic — NO busy checkerboard!)
  const laneXs = [-260, -160, -80, -42, -18, 0, 18, 42, 80, 160, 260];
  for (const lx of laneXs) {
    const isMajor = Math.abs(lx) === 42 || Math.abs(lx) === 80 || lx === 0;
    const lw = isMajor ? 0.32 : 0.16;
    runwayLines.addBox(lx, 0.04, 0, lw, 0.05, ARENA_HALF_SIZE * 2.1);
  }
  // Sparse wide cross-horizon lines every 120m (keeps floor sleek & uncluttered!)
  for (let lz = -ARENA_HALF_SIZE; lz <= ARENA_HALF_SIZE; lz += 120.0) {
    runwayLines.addBox(0, 0.04, lz, ARENA_HALF_SIZE * 2.0, 0.05, 0.22);
  }

  // 3. Monumental Skyscrapers with razor-thin vertical architectural mullions & glowing roof rims
  for (const b of layout.buildings) {
    const hw = b.w * 0.5, hd = b.d * 0.5;
    const mainH = b.tierH > 0 ? b.tierH : b.h;
    solids.addBox(b.x, mainH * 0.5, b.z, b.w, mainH, b.d);

    if (b.tierH > 0) {
      const uw = b.w * 0.64, ud = b.d * 0.64;
      const uh = b.h - b.tierH;
      solids.addBox(b.x, b.tierH + uh * 0.5, b.z, uw, uh, ud);
      // Thin luminous upper roof rim
      const uhw = uw * 0.5 + 0.08, uhd = ud * 0.5 + 0.08;
      iceAccents.addBox(b.x, b.h + 0.1, b.z + uhd, uw + 0.15, 0.24, 0.18);
      iceAccents.addBox(b.x, b.h + 0.1, b.z - uhd, uw + 0.15, 0.24, 0.18);
      iceAccents.addBox(b.x + uhw, b.h + 0.1, b.z, 0.18, 0.24, ud + 0.15);
      iceAccents.addBox(b.x - uhw, b.h + 0.1, b.z, 0.18, 0.24, ud + 0.15);
    }

    // Razor-thin vertical architectural pinstripes on faces (iconic Vector Wake glassy towers!)
    const ox = hw + 0.09, oz = hd + 0.09;
    const mCount = b.mullions;
    for (let m = 0; m < mCount; m++) {
      const frac = mCount === 1 ? 0.0 : (m / (mCount - 1) - 0.5) * 0.88;
      const mx = b.x + frac * b.w;
      const mz = b.z + frac * b.d;
      const stripW = 0.14;
      // Front/back (+Z/-Z) vertical light pinstripes
      cyanPinstripes.addBox(mx, mainH * 0.5, b.z + oz, stripW, mainH, 0.12);
      cyanPinstripes.addBox(mx, mainH * 0.5, b.z - oz, stripW, mainH, 0.12);
      // Left/right (+X/-X) vertical light pinstripes facing into the central canyon!
      cyanPinstripes.addBox(b.x + ox, mainH * 0.5, mz, 0.12, mainH, stripW);
      cyanPinstripes.addBox(b.x - ox, mainH * 0.5, mz, 0.12, mainH, stripW);
    }

    // Subtle crisp rooftop crown perimeter
    cyanPinstripes.addBox(b.x, mainH + 0.08, b.z + oz, b.w + 0.2, 0.22, 0.18);
    cyanPinstripes.addBox(b.x, mainH + 0.08, b.z - oz, b.w + 0.2, 0.22, 0.18);
    cyanPinstripes.addBox(b.x + ox, mainH + 0.08, b.z, 0.18, 0.22, b.d + 0.2);
    cyanPinstripes.addBox(b.x - ox, mainH + 0.08, b.z, 0.18, 0.22, b.d + 0.2);

    // Subtle horizontal accent cornice lines (2 per tall canyon tower)
    if (b.isCanyonWall) {
      for (const fracY of [0.34, 0.68]) {
        const yBand = mainH * fracY;
        iceAccents.addBox(b.x + ox, yBand, b.z, 0.14, 0.20, b.d * 0.94);
        iceAccents.addBox(b.x - ox, yBand, b.z, 0.14, 0.20, b.d * 0.94);
        iceAccents.addBox(b.x, yBand, b.z + oz, b.w * 0.94, 0.20, 0.14);
      }
    }

    if (b.hasSpire) {
      const spH = 38.0;
      solids.addBox(b.x, b.h + spH * 0.5, b.z, 0.9, spH, 0.9);
      iceAccents.addBox(b.x, b.h + spH + 0.8, b.z, 1.3, 1.3, 1.3);
    }
  }

  // 4. Sweeping Curved Elevated Sky-Viaducts arching across the canyon (iconic Vector Wake bridge!)
  const viaductSegs = 28;
  for (const vSpec of [
    { zCenter: -60, radius: 340, yBase: 58, arcStart: -0.78, arcEnd: 0.78 },
    { zCenter: -280, radius: 390, yBase: 86, arcStart: -0.75, arcEnd: 0.75 },
  ]) {
    let prevP = null;
    for (let i = 0; i <= viaductSegs; i++) {
      const t = i / viaductSegs;
      const a = vSpec.arcStart + (vSpec.arcEnd - vSpec.arcStart) * t;
      const px = Math.sin(a) * vSpec.radius;
      const pz = vSpec.zCenter - (1.0 - Math.cos(a)) * vSpec.radius * 0.55;
      const py = vSpec.yBase + Math.cos(a * 1.4) * 12.0;
      const curP = [px, py, pz];
      if (prevP) {
        // Dark structural deck beam
        solids.addBeam(prevP, curP, 2.4);
        // Illuminated underside cyan guide rail + cool white top rail
        cyanPinstripes.addBeam([prevP[0], prevP[1] - 2.6, prevP[2]], [curP[0], curP[1] - 2.6, curP[2]], 0.26);
        iceAccents.addBeam([prevP[0], prevP[1] + 2.5, prevP[2]], [curP[0], curP[1] + 2.5, curP[2]], 0.18);
      }
      // Slender support pylons outside the central flight corridor
      if (i % 7 === 0 && Math.abs(px) > 85) {
        solids.addBox(px, py * 0.5, pz, 4.2, py, 4.2);
        cyanPinstripes.addBox(px, py * 0.5, pz + 2.2, 0.22, py, 0.22);
      }
      prevP = curP;
    }
  }

  // 5. Monumental Overhead Orbital Ring Arch high above the central megaspire
  orbitalArch.addTorus(0, 178, -320, 142.0, 2.2, 64, 8, 0.18, 0.0);
  orbitalArch.addTorus(0, 178, -320, 118.0, 0.9, 56, 6, 0.18, 0.0);

  return {
    cityFloor: floor.build(),
    cityGrid: runwayLines.build(),
    cityBuildings: solids.build(),
    cityCyanTrim: cyanPinstripes.build(),
    cityIceTrim: iceAccents.build(),
    orbitalArch: orbitalArch.build(),
  };
}

// ============================================================================
// 3. Dynamic 3D Translucent Energy-Curtain Wake Ribbon (Zero-GC Mutable GPU)
// ============================================================================
// 6 vertices per sample: razor-bright luminous outer edges + silky translucent
// glowing energy curtain with subtle inner scan-band shimmer!
export function createRibbonMeshPool(maxSamples = MAX_TRAIL_SAMPLES) {
  const vPerSample = 4;
  const vCount = maxSamples * vPerSample;
  const quadRows = 3;
  const segs = maxSamples - 1;
  const idxCount = segs * quadRows * 6;

  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  const colors = new Uint8Array(vCount * 4);
  const indices = new Uint32Array(idxCount);

  let ptr = 0;
  for (let s = 0; s < segs; s++) {
    const a = s * vPerSample;
    const b = (s + 1) * vPerSample;
    for (let r = 0; r < quadRows; r++) {
      const a0 = a + r, a1 = a + r + 1;
      const b0 = b + r, b1 = b + r + 1;
      indices[ptr++] = a0; indices[ptr++] = b0; indices[ptr++] = b1;
      indices[ptr++] = a0; indices[ptr++] = b1; indices[ptr++] = a1;
    }
  }
  for (let i = 0; i < vCount; i++) {
    normals[i * 3 + 1] = 1.0;
    uvs[i * 2] = Math.floor(i / vPerSample) / Math.max(1, segs);
    uvs[i * 2 + 1] = (i % vPerSample) / (vPerSample - 1);
  }

  return {
    source: { positions, normals, uvs, colors, indices },
    mutable: true,
    topologyRevision: 1,
    uploadRevision: 1,
    maxSamples,
  };
}

/**
 * Updates a wide sweeping translucent 3D energy curtain (like VECTOR's fiery orange
 * and ORBIT's violet banked silk ribbons!).
 */
export function updateRibbonMeshInPlace(mesh, trail, rgb) {
  const { positions, normals, colors } = mesh.source;
  const maxS = mesh.maxSamples;
  const count = trail.length;

  if (count < 2) {
    positions.fill(0);
    colors.fill(0);
    mesh.uploadRevision++;
    return false;
  }

  const r = rgb[0], g = rgb[1], b = rgb[2];
  // Outer bright edge rails + silky 34% translucent energy interior!
  const hFrac = [1.0, 0.84, -0.84, -1.0];
  const rowAlpha = [255, 86, 86, 255];
  const rowBright = [1.45, 0.85, 0.85, 1.45];

  for (let s = 0; s < maxS; s++) {
    const si = s < count ? s : count - 1;
    const pt = trail[si];
    const ageFrac = count > 1 ? si / (count - 1) : 1.0;
    const tailFade = Math.min(1.0, ageFrac * 3.2);
    const fromTip = (count - 1) - si;
    const nozzleTaper = fromTip === 0 ? 0.16 : (fromTip === 1 ? 0.56 : (fromTip === 2 ? 0.86 : 1.0));
    const widthScale = (0.35 + 0.65 * Math.pow(ageFrac, 0.38)) * nozzleTaper;
    const hh = (pt.halfH || 4.8) * widthScale;

    const prev = trail[Math.max(0, si - 1)];
    const next = trail[Math.min(count - 1, si + 1)];
    const tx = next.x - prev.x, ty = next.y - prev.y, tz = next.z - prev.z;
    let nx = ty * pt.uz - tz * pt.uy;
    let ny = tz * pt.ux - tx * pt.uz;
    let nz = tx * pt.uy - ty * pt.ux;
    const nl = Math.hypot(nx, ny, nz) || 1.0;
    nx /= nl; ny /= nl; nz /= nl;

    const collapsed = s >= count;
    const baseV = s * 4;
    for (let k = 0; k < 4; k++) {
      const vi = baseV + k;
      const p3 = vi * 3;
      const c4 = vi * 4;
      const off = hFrac[k] * hh;
      positions[p3 + 0] = pt.x + pt.ux * off;
      positions[p3 + 1] = pt.y + pt.uy * off;
      positions[p3 + 2] = pt.z + pt.uz * off;
      normals[p3 + 0] = nx;
      normals[p3 + 1] = ny;
      normals[p3 + 2] = nz;
      const br = rowBright[k];
      // White-hot edge core tint on outermost rails
      const edgeWhite = (k === 0 || k === 3) ? 0.35 : 0.0;
      colors[c4 + 0] = Math.min(255, Math.round(Math.min(1.0, r * br + edgeWhite) * 255));
      colors[c4 + 1] = Math.min(255, Math.round(Math.min(1.0, g * br + edgeWhite) * 255));
      colors[c4 + 2] = Math.min(255, Math.round(Math.min(1.0, b * br + edgeWhite) * 255));
      colors[c4 + 3] = collapsed ? 0 : Math.min(255, Math.round(rowAlpha[k] * tailFade));
    }
  }
  mesh.uploadRevision++;
  return true;
}

// ============================================================================
// 4. Twin Blazing Parallel Engine-Wake Ribbons (Signature Player Jet Trail!)
// ============================================================================
// Renders TWO parallel flat-banked white-hot cyan light sheets streaming directly
// out of the left & right ion thrusters (x = ±0.98m) right behind the jet!
export function createTwinEngineWakePool(maxSamples = 40) {
  const vPerSample = 4; // Left strip (0,1) + Right strip (2,3)
  const vCount = maxSamples * vPerSample;
  const segs = maxSamples - 1;
  const idxCount = segs * 2 * 6; // 2 parallel strips per segment

  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  const colors = new Uint8Array(vCount * 4);
  const indices = new Uint32Array(idxCount);

  let ptr = 0;
  for (let s = 0; s < segs; s++) {
    const a = s * 4;
    const b = (s + 1) * 4;
    // Left beam quad (0-1)
    indices[ptr++] = a + 0; indices[ptr++] = b + 0; indices[ptr++] = b + 1;
    indices[ptr++] = a + 0; indices[ptr++] = b + 1; indices[ptr++] = a + 1;
    // Right beam quad (2-3)
    indices[ptr++] = a + 2; indices[ptr++] = b + 2; indices[ptr++] = b + 3;
    indices[ptr++] = a + 2; indices[ptr++] = b + 3; indices[ptr++] = a + 3;
  }
  for (let i = 0; i < vCount; i++) {
    normals[i * 3 + 1] = 1.0;
    uvs[i * 2] = Math.floor(i / 4) / Math.max(1, segs);
    uvs[i * 2 + 1] = i % 2;
  }
  return {
    source: { positions, normals, uvs, colors, indices },
    mutable: true,
    topologyRevision: 1,
    uploadRevision: 1,
    maxSamples,
  };
}

export function updateTwinEngineWakeInPlace(mesh, trail, rgb, boosting) {
  const { positions, normals, colors } = mesh.source;
  const maxS = mesh.maxSamples;
  const total = trail.length;
  if (total < 2) {
    positions.fill(0);
    colors.fill(0);
    mesh.uploadRevision++;
    return false;
  }

  // Use the most recent `maxS` samples of the trail for blazing twin engine wakes!
  const startIdx = Math.max(0, total - maxS);
  const count = total - startIdx;
  const sep = 1.02; // Twin engine spacing (±1.02m along jet right vector)
  const halfW = boosting ? 0.52 : 0.36;

  for (let s = 0; s < maxS; s++) {
    const si = s < count ? (startIdx + s) : (total - 1);
    const pt = trail[si];
    const ageFrac = count > 1 ? s / (count - 1) : 1.0;
    const fade = Math.pow(ageFrac, 1.35);
    const collapsed = s >= count;

    // Cross-offsets along jet's banked `right` vector: left beam [-sep-w, -sep+w], right [+sep-w, +sep+w]
    const offsets = [-sep - halfW, -sep + halfW, sep - halfW, sep + halfW];
    const rx = pt.rx ?? 1, ry = pt.ry ?? 0, rz = pt.rz ?? 0;
    const ux = pt.ux ?? 0, uy = pt.uy ?? 1, uz = pt.uz ?? 0;

    const baseV = s * 4;
    for (let k = 0; k < 4; k++) {
      const vi = baseV + k;
      const p3 = vi * 3;
      const c4 = vi * 4;
      const o = offsets[k];
      positions[p3 + 0] = pt.x + rx * o;
      positions[p3 + 1] = pt.y + ry * o;
      positions[p3 + 2] = pt.z + rz * o;
      normals[p3 + 0] = ux;
      normals[p3 + 1] = uy;
      normals[p3 + 2] = uz;
      // Blazing white-hot cyan core fading smoothly behind the camera!
      colors[c4 + 0] = Math.min(255, Math.round((rgb[0] * 0.55 + 0.45) * 255));
      colors[c4 + 1] = Math.min(255, Math.round((rgb[1] * 0.65 + 0.35) * 255));
      colors[c4 + 2] = Math.min(255, Math.round((rgb[2] * 0.65 + 0.35) * 255));
      colors[c4 + 3] = collapsed ? 0 : Math.min(255, Math.round(248 * fade));
    }
  }
  mesh.uploadRevision++;
  return true;
}

// ============================================================================
// 5. Math Helpers (WebGPU Column-Major Matrices & Camera Projection)
// ============================================================================
export function writeBasisMatrix(out, px, py, pz, right, up, forward, sx = 1, sy = 1, sz = 1) {
  out[0] = right[0] * sx;   out[1] = right[1] * sx;   out[2] = right[2] * sx;   out[3] = 0;
  out[4] = up[0] * sy;      out[5] = up[1] * sy;      out[6] = up[2] * sy;      out[7] = 0;
  out[8] = forward[0] * sz; out[9] = forward[1] * sz; out[10] = forward[2] * sz; out[11] = 0;
  out[12] = px;             out[13] = py;             out[14] = pz;             out[15] = 1;
  return out;
}

export function buildWebGPUViewProj(out, eye, target, fovYDeg, aspect, nearP, farP, upHint = [0, 1, 0]) {
  let fx = target[0] - eye[0];
  let fy = target[1] - eye[1];
  let fz = target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1.0;
  fx /= fl; fy /= fl; fz /= fl;

  let rx = fy * upHint[2] - fz * upHint[1];
  let ry = fz * upHint[0] - fx * upHint[2];
  let rz = fx * upHint[1] - fy * upHint[0];
  const rl = Math.hypot(rx, ry, rz) || 1.0;
  rx /= rl; ry /= rl; rz /= rl;

  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;

  const tanHalf = Math.tan((fovYDeg * Math.PI) / 360.0);
  const sx = 1.0 / (tanHalf * aspect);
  const sy = 1.0 / tanHalf;
  const dotR = -(eye[0] * rx + eye[1] * ry + eye[2] * rz);
  const dotU = -(eye[0] * ux + eye[1] * uy + eye[2] * uz);
  const dotF = -(eye[0] * fx + eye[1] * fy + eye[2] * fz);
  const n = Math.max(0.1, nearP);
  const f = Math.max(n + 10.0, farP);
  const zA = f / (f - n);
  const zB = (-n * f) / (f - n);

  out[0] = rx * sx; out[1] = ux * sy; out[2] = fx * zA; out[3] = fx;
  out[4] = ry * sx; out[5] = uy * sy; out[6] = fy * zA; out[7] = fy;
  out[8] = rz * sx; out[9] = uz * sy; out[10] = fz * zA; out[11] = fz;
  out[12] = dotR * sx; out[13] = dotU * sy; out[14] = dotF * zA + zB; out[15] = dotF;
  return { viewProj: out, forward: [fx, fy, fz], right: [rx, ry, rz], up: [ux, uy, uz], tanHalf };
}

export function projectPoint(vp, x, y, z, width, height) {
  const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
  const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
  const cz = vp[2] * x + vp[6] * y + vp[10] * z + vp[14];
  const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
  const inFront = cw > 0.2;
  const invW = 1.0 / (Math.abs(cw) > 1e-4 ? cw : 1e-4);
  const ndcX = cx * invW;
  const ndcY = cy * invW;
  return {
    x: (ndcX * 0.5 + 0.5) * width,
    y: (0.5 - ndcY * 0.5) * height,
    ndcX,
    ndcY,
    depth: cz * invW,
    inFront,
    onScreen: inFront && Math.abs(ndcX) <= 0.96 && Math.abs(ndcY) <= 0.94,
  };
}

export function packSkyRgbU32(rgb) {
  const r = Math.max(0, Math.min(255, Math.round(Math.sqrt(Math.max(0, rgb[0])) * 255)));
  const g = Math.max(0, Math.min(255, Math.round(Math.sqrt(Math.max(0, rgb[1])) * 255)));
  const b = Math.max(0, Math.min(255, Math.round(Math.sqrt(Math.max(0, rgb[2])) * 255)));
  return ((0xff << 24) | (r << 16) | (g << 8) | b) >>> 0;
}
