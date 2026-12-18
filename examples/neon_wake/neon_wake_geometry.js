// Flint Neon Wake — Procedural 3D Geometry Builders for Flint WebGPU v37
// Zero external dependencies. All solid closed meshes use `doubleSided: false`
// (CCW outward winding) for Early-Z / Hi-Z culling; 3D banked light-wake ribbons
// use pre-allocated `mutable: true` typed buffers for zero-GC GPU streaming.

export const ARENA_HALF_SIZE = 620.0;
export const MAX_TRAIL_SAMPLES = 90;

// Deterministic PRNG shared with server/native city layout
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
    // +Z
    this.addQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], 0, 0, 1);
    // -Z
    this.addQuad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], 0, 0, -1);
    // +X
    this.addQuad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], 1, 0, 0);
    // -X
    this.addQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], -1, 0, 0);
    // +Y
    this.addQuad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], 0, 1, 0);
    // -Y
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
      // Rotate around X then Z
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
        const lx = r * cu;
        const ly = minorR * sv;
        const lz = r * su;
        const p = xform(lx, ly, lz);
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

  addSphere(cx, cy, cz, radius, stacks = 12, slices = 20) {
    const base = this.pos.length / 3;
    for (let i = 0; i <= stacks; i++) {
      const v = i / stacks;
      const phi = v * Math.PI;
      const sp = Math.sin(phi), cp = Math.cos(phi);
      for (let j = 0; j <= slices; j++) {
        const u = j / slices;
        const theta = u * Math.PI * 2;
        const nx = sp * Math.cos(theta);
        const ny = cp;
        const nz = sp * Math.sin(theta);
        this.pos.push(cx + nx * radius, cy + ny * radius, cz + nz * radius);
        this.norm.push(nx, ny, nz);
        this.uv.push(u, v);
      }
    }
    const row = slices + 1;
    for (let i = 0; i < stacks; i++) {
      for (let j = 0; j < slices; j++) {
        const a = base + i * row + j;
        const b = a + row;
        const c = b + 1;
        const d = a + 1;
        this.idx.push(a, d, c, a, c, b);
      }
    }
  }

  addConeZ(cx, cy, zTip, zBase, radius, segs = 12) {
    const base = this.pos.length / 3;
    const dz = zBase - zTip;
    const slope = radius / (Math.abs(dz) || 1);
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      const nl = Math.hypot(ca, sa, slope) || 1;
      const nx = ca / nl, ny = sa / nl, nz = (dz >= 0 ? -slope : slope) / nl;
      // Tip vertex
      this.pos.push(cx, cy, zTip);
      this.norm.push(nx, ny, nz);
      this.uv.push(i / segs, 0);
      // Base vertex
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
// 1. Sleek TRON Fighter Jet (forward = +Z, up = +Y, right = +X)
// ============================================================================
export function buildFighterJetMeshes() {
  const body = new MeshBuilder();
  const trim = new MeshBuilder();
  const canopy = new MeshBuilder();
  const thrusters = new MeshBuilder();

  // Central stealth chine fuselage (tapered hexagonal prism from nose z=+5.6 to tail z=-4.2)
  const nose = [0, -0.05, 5.8];
  const ring1 = [ // z = 2.6
    [0.0, 0.45, 2.6], [0.72, 0.08, 2.6], [0.55, -0.28, 2.6],
    [-0.55, -0.28, 2.6], [-0.72, 0.08, 2.6],
  ];
  const ring2 = [ // z = -0.4 (mid fuselage)
    [0.0, 0.72, -0.4], [1.18, 0.14, -0.4], [0.85, -0.36, -0.4],
    [-0.85, -0.36, -0.4], [-1.18, 0.14, -0.4],
  ];
  const ring3 = [ // z = -4.0 (engine bay)
    [0.0, 0.52, -4.0], [1.10, 0.12, -4.0], [0.95, -0.32, -4.0],
    [-0.95, -0.32, -4.0], [-1.10, 0.12, -4.0],
  ];
  const tailCenter = [0, 0.08, -4.1];

  // Nose cap
  for (let i = 0; i < 5; i++) {
    const j = (i + 1) % 5;
    body.addTri(nose, ring1[j], ring1[i]);
  }
  // Ring1 -> Ring2 -> Ring3
  for (let i = 0; i < 5; i++) {
    const j = (i + 1) % 5;
    body.addQuad(ring1[i], ring1[j], ring2[j], ring2[i]);
    body.addQuad(ring2[i], ring2[j], ring3[j], ring3[i]);
    body.addTri(tailCenter, ring3[i], ring3[j]);
  }

  // Swept delta wings (left & right, symmetric)
  for (const s of [-1, 1]) {
    const rootFront = [s * 0.92, 0.06, 1.3];
    const rootBack = [s * 1.05, 0.06, -3.5];
    const tipFront = [s * 5.2, -0.14, -1.9];
    const tipBack = [s * 4.85, -0.14, -3.25];
    const rootFrontB = [s * 0.85, -0.22, 1.3];
    const rootBackB = [s * 0.95, -0.20, -3.5];
    const tipFrontB = [s * 5.2, -0.24, -1.9];
    const tipBackB = [s * 4.85, -0.24, -3.25];

    if (s > 0) {
      body.addQuad(rootFront, tipFront, tipBack, rootBack); // top
      body.addQuad(rootBackB, tipBackB, tipFrontB, rootFrontB); // bottom
      body.addQuad(rootFront, rootFrontB, tipFrontB, tipFront); // leading edge
      body.addQuad(tipBack, tipBackB, rootBackB, rootBack); // trailing edge
      body.addQuad(tipFront, tipFrontB, tipBackB, tipBack); // tip
    } else {
      body.addQuad(rootBack, tipBack, tipFront, rootFront); // top
      body.addQuad(rootFrontB, tipFrontB, tipBackB, rootBackB); // bottom
      body.addQuad(tipFront, tipFrontB, rootFrontB, rootFront); // leading edge
      body.addQuad(rootBack, rootBackB, tipBackB, tipBack); // trailing edge
      body.addQuad(tipBack, tipBackB, tipFrontB, tipFront); // tip
    }

    // Twin canted vertical tail stabilizers (sleek stealth angle)
    const finBaseF = [s * 0.82, 0.28, -1.65];
    const finBaseB = [s * 0.92, 0.24, -3.95];
    const finTopF = [s * 1.62, 1.65, -2.95];
    const finTopB = [s * 1.70, 1.52, -4.15];
    const off = s * 0.08;
    const finBaseF2 = [finBaseF[0] - off, finBaseF[1], finBaseF[2]];
    const finBaseB2 = [finBaseB[0] - off, finBaseB[1], finBaseB[2]];
    const finTopF2 = [finTopF[0] - off, finTopF[1], finTopF[2]];
    const finTopB2 = [finTopB[0] - off, finTopB[1], finTopB[2]];
    if (s > 0) {
      body.addQuad(finBaseF, finTopF, finTopB, finBaseB);
      body.addQuad(finBaseB2, finTopB2, finTopF2, finBaseF2);
      body.addQuad(finBaseF, finBaseF2, finTopF2, finTopF);
      body.addQuad(finTopF, finTopF2, finTopB2, finTopB);
    } else {
      body.addQuad(finBaseB, finTopB, finTopF, finBaseF);
      body.addQuad(finBaseF2, finTopF2, finTopB2, finBaseB2);
      body.addQuad(finTopF, finTopF2, finBaseF2, finBaseF);
      body.addQuad(finTopB, finTopB2, finTopF2, finTopF);
    }

    // Twin engine nacelles
    body.addBox(s * 0.56, 0.02, -3.55, 0.62, 0.52, 1.6);

    // Neon trim rails (bright glowing TRON strips on wings, chine, and tailfins!)
    trim.addBeam([s * 0.92, 0.09, 1.35], [s * 5.22, -0.15, -1.90], 0.065);
    trim.addBeam([s * 5.22, -0.15, -1.90], [s * 4.88, -0.15, -3.28], 0.065);
    trim.addBeam([s * 4.88, -0.15, -3.28], [s * 1.08, 0.09, -3.55], 0.055);
    trim.addBeam([s * 0.72, 0.14, 2.55], [0, 0.02, 5.75], 0.05);
    trim.addBeam([s * 1.60, 1.65, -2.95], [s * 1.68, 1.52, -4.15], 0.055);
    trim.addBeam([s * 0.82, 0.30, -1.65], [s * 1.60, 1.65, -2.95], 0.05);

    // Twin glowing thruster exhaust cones (separate mesh so they pulse with Boost!)
    thrusters.addConeZ(s * 0.56, 0.02, -5.85, -4.15, 0.28, 10);
    thrusters.addBox(s * 0.56, 0.02, -4.22, 0.44, 0.36, 0.18);
  }

  // Dorsal spine glowing strip
  trim.addBeam([0, 0.76, -0.35], [0, 0.58, -3.95], 0.055);

  // Glass cockpit canopy
  const cNose = [0, 0.46, 2.75];
  const cMid = [
    [0, 0.96, 0.95], [0.56, 0.54, 0.95], [-0.56, 0.54, 0.95],
  ];
  const cBack = [0, 0.72, -0.75];
  canopy.addTri(cNose, cMid[1], cMid[0]);
  canopy.addTri(cNose, cMid[0], cMid[2]);
  canopy.addTri(cBack, cMid[0], cMid[1]);
  canopy.addTri(cBack, cMid[2], cMid[0]);
  canopy.addQuad(cNose, cMid[2], cBack, cMid[1]);

  // Phase Shield sleek 3-axis holographic plasma rings (never blocks jet silhouette!)
  const shield = new MeshBuilder();
  shield.addTorus(0, 0.05, 0.2, 5.8, 0.085, 36, 6, 0.0, 0.0);
  shield.addTorus(0, 0.05, 0.2, 5.8, 0.085, 36, 6, Math.PI * 0.5, 0.0);
  shield.addTorus(0, 0.05, 0.2, 5.8, 0.085, 36, 6, Math.PI * 0.25, Math.PI * 0.5);

  // Explosion shockwave ring
  const shockRing = new MeshBuilder();
  shockRing.addTorus(0, 0, 0, 1.0, 0.12, 28, 8, 0, 0);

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
// 2. Cyber-Neon Cityscape Arena + Orbital Golden Halo
// ============================================================================
export function generateCityLayout(seed = 50537) {
  const rng = mulberry32(seed);
  const buildings = [];
  const bridges = [];
  const beacons = [];

  // Grid blocks around an open central dogfight plaza (radius ~115m)
  const cell = 118.0;
  for (let gx = -5; gx <= 5; gx++) {
    for (let gz = -5; gz <= 5; gz++) {
      const cx = gx * cell + (rng() - 0.5) * 20.0;
      const cz = gz * cell + (rng() - 0.5) * 20.0;
      const dist = Math.hypot(cx, cz);
      // Leave central plaza + 4 clean cardinal runway avenues open for high-speed passes
      if (dist < 115.0) continue;
      if (Math.abs(gx) === 0 && Math.abs(gz) <= 2) continue;
      if (Math.abs(gz) === 0 && Math.abs(gx) <= 2) continue;
      if (dist > ARENA_HALF_SIZE - 45.0) continue;
      if (rng() < 0.24) continue;

      const w = 26.0 + rng() * 34.0;
      const d = 26.0 + rng() * 34.0;
      const ringFactor = Math.min(1.35, 0.65 + dist / 480.0);
      const h = (52.0 + rng() * 145.0) * ringFactor;
      const hasSpire = rng() < 0.42;
      const accentGold = rng() < 0.22;
      const accentMagenta = !accentGold && rng() < 0.24;
      buildings.push({
        x: cx, z: cz, w, d, h,
        hasSpire,
        tierH: h > 110 ? h * 0.72 : 0,
        accent: accentGold ? 1 : (accentMagenta ? 2 : 0),
      });
    }
  }

  // Elevated sky-bridges spanning cardinal avenues so pilots weave above/below!
  const bridgeSpecs = [
    { x: 0, y: 34, z: -175, sx: 118, sy: 3.4, sz: 11 },
    { x: 0, y: 52, z: 180, sx: 122, sy: 3.6, sz: 11 },
    { x: -180, y: 38, z: 0, sx: 11, sy: 3.4, sz: 118 },
    { x: 180, y: 46, z: 0, sx: 11, sy: 3.6, sz: 120 },
    { x: 0, y: 68, z: -355, sx: 130, sy: 4.0, sz: 12 },
    { x: 0, y: 42, z: 355, sx: 130, sy: 3.6, sz: 12 },
  ];
  for (const b of bridgeSpecs) bridges.push(b);

  // City plaza & avenue dynamic neon light anchors
  const plazaR = 95.0;
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    beacons.push({
      pos: [Math.cos(a) * plazaR, 14.0, Math.sin(a) * plazaR],
      color: i % 2 === 0 ? [0.1, 0.92, 1.0] : [1.0, 0.58, 0.14],
      radius: 165.0,
      intensity: 4.2,
    });
  }

  return { buildings, bridges, beacons };
}

export function buildCityMeshes(layout) {
  const floor = new MeshBuilder();
  const gridCyan = new MeshBuilder();
  const solids = new MeshBuilder();
  const cyanTrim = new MeshBuilder();
  const warmTrim = new MeshBuilder();
  const magentaTrim = new MeshBuilder();
  const haloGold = new MeshBuilder();

  // 1. Dark reflective obsidian arena ground plane (subdivided slightly for clean fog/lighting)
  const gHalf = ARENA_HALF_SIZE + 140.0;
  floor.addBox(0, -1.0, 0, gHalf * 2, 2.0, gHalf * 2);

  // 2. Glowing neon street grid lines on y = 0.08
  const gridStep = 40.0;
  const gridHalf = ARENA_HALF_SIZE;
  const lineW = 0.42;
  for (let p = -gridHalf; p <= gridHalf; p += gridStep) {
    const major = Math.abs(Math.round(p / gridStep)) % 3 === 0;
    const lw = major ? 0.85 : lineW;
    gridCyan.addBox(p, 0.08, 0, lw, 0.12, gridHalf * 2);
    gridCyan.addBox(0, 0.08, p, gridHalf * 2, 0.12, lw);
  }

  // Central dogfight plaza luminous octagon ring on the floor
  const octR = 88.0;
  for (let i = 0; i < 16; i++) {
    const a0 = (i / 16) * Math.PI * 2;
    const a1 = ((i + 1) / 16) * Math.PI * 2;
    gridCyan.addBeam(
      [Math.cos(a0) * octR, 0.25, Math.sin(a0) * octR],
      [Math.cos(a1) * octR, 0.25, Math.sin(a1) * octR],
      0.7,
    );
  }

  // 3. Skyscrapers + vertical neon corner edges + rooftop crowns + illuminated window bands
  for (const b of layout.buildings) {
    const hw = b.w * 0.5, hd = b.d * 0.5;
    if (b.tierH > 0) {
      // Lower wide podium + upper stepped tower
      solids.addBox(b.x, b.tierH * 0.5, b.z, b.w, b.tierH, b.d);
      const uw = b.w * 0.68, ud = b.d * 0.68;
      const uh = b.h - b.tierH;
      solids.addBox(b.x, b.tierH + uh * 0.5, b.z, uw, uh, ud);
      // Crown neon frame at top of upper tower
      const trimTarget = b.accent === 1 ? warmTrim : (b.accent === 2 ? magentaTrim : cyanTrim);
      const uhw = uw * 0.5 + 0.18, uhd = ud * 0.5 + 0.18;
      trimTarget.addBox(b.x, b.h + 0.15, b.z + uhd, uw + 0.4, 0.55, 0.45);
      trimTarget.addBox(b.x, b.h + 0.15, b.z - uhd, uw + 0.4, 0.55, 0.45);
      trimTarget.addBox(b.x + uhw, b.h + 0.15, b.z, 0.45, 0.55, ud + 0.4);
      trimTarget.addBox(b.x - uhw, b.h + 0.15, b.z, 0.45, 0.55, ud + 0.4);
    } else {
      solids.addBox(b.x, b.h * 0.5, b.z, b.w, b.h, b.d);
    }

    // 4 crisp cyan vertical corner rails
    const railH = b.tierH > 0 ? b.tierH : b.h;
    const ox = hw + 0.12, oz = hd + 0.12;
    cyanTrim.addBox(b.x + ox, railH * 0.5, b.z + oz, 0.45, railH, 0.45);
    cyanTrim.addBox(b.x - ox, railH * 0.5, b.z + oz, 0.45, railH, 0.45);
    cyanTrim.addBox(b.x + ox, railH * 0.5, b.z - oz, 0.45, railH, 0.45);
    cyanTrim.addBox(b.x - ox, railH * 0.5, b.z - oz, 0.45, railH, 0.45);

    // Rooftop perimeter frame
    cyanTrim.addBox(b.x, railH + 0.1, b.z + oz, b.w + 0.4, 0.55, 0.45);
    cyanTrim.addBox(b.x, railH + 0.1, b.z - oz, b.w + 0.4, 0.55, 0.45);
    cyanTrim.addBox(b.x + ox, railH + 0.1, b.z, 0.45, 0.55, b.d + 0.4);
    cyanTrim.addBox(b.x - ox, railH + 0.1, b.z, 0.45, 0.55, b.d + 0.4);

    // Horizontal neon architectural floor bands every ~28m
    const bandTarget = b.accent === 1 ? warmTrim : (b.accent === 2 ? magentaTrim : cyanTrim);
    for (let y = 22.0; y < railH - 8.0; y += 28.0) {
      bandTarget.addBox(b.x, y, b.z + oz, b.w * 0.84, 0.42, 0.35);
      bandTarget.addBox(b.x, y, b.z - oz, b.w * 0.84, 0.42, 0.35);
      bandTarget.addBox(b.x + ox, y, b.z, 0.35, 0.42, b.d * 0.84);
      bandTarget.addBox(b.x - ox, y, b.z, 0.35, 0.42, b.d * 0.84);
    }

    if (b.hasSpire) {
      const spH = 26.0;
      solids.addBox(b.x, b.h + spH * 0.5, b.z, 1.4, spH, 1.4);
      warmTrim.addBox(b.x, b.h + spH + 1.2, b.z, 2.2, 2.2, 2.2);
    }
  }

  // 4. Elevated Sky-Bridges spanning avenues
  for (const br of layout.bridges) {
    solids.addBox(br.x, br.y, br.z, br.sx, br.sy, br.sz);
    // Glowing under-deck and top-deck rails
    if (br.sx > br.sz) {
      cyanTrim.addBox(br.x, br.y - br.sy * 0.5 - 0.15, br.z + br.sz * 0.5, br.sx, 0.48, 0.45);
      cyanTrim.addBox(br.x, br.y - br.sy * 0.5 - 0.15, br.z - br.sz * 0.5, br.sx, 0.48, 0.45);
      warmTrim.addBox(br.x, br.y + br.sy * 0.5 + 0.2, br.z + br.sz * 0.5, br.sx, 0.45, 0.42);
      warmTrim.addBox(br.x, br.y + br.sy * 0.5 + 0.2, br.z - br.sz * 0.5, br.sx, 0.45, 0.42);
      // Support pylons on either side
      solids.addBox(br.x - br.sx * 0.46, br.y * 0.5, br.z, 6.0, br.y, 6.0);
      solids.addBox(br.x + br.sx * 0.46, br.y * 0.5, br.z, 6.0, br.y, 6.0);
    } else {
      cyanTrim.addBox(br.x + br.sx * 0.5, br.y - br.sy * 0.5 - 0.15, br.z, 0.45, 0.48, br.sz);
      cyanTrim.addBox(br.x - br.sx * 0.5, br.y - br.sy * 0.5 - 0.15, br.z, 0.45, 0.48, br.sz);
      warmTrim.addBox(br.x + br.sx * 0.5, br.y + br.sy * 0.5 + 0.2, br.z, 0.42, 0.45, br.sz);
      warmTrim.addBox(br.x - br.sx * 0.5, br.y + br.sy * 0.5 + 0.2, br.z, 0.42, 0.45, br.sz);
      solids.addBox(br.x, br.y * 0.5, br.z - br.sz * 0.46, 6.0, br.y, 6.0);
      solids.addBox(br.x, br.y * 0.5, br.z + br.sz * 0.46, 6.0, br.y, 6.0);
    }
  }

  // 5. Arena Perimeter Holographic Boundary Pylons
  const perimStep = 95.0;
  for (let p = -ARENA_HALF_SIZE; p <= ARENA_HALF_SIZE; p += perimStep) {
    cyanTrim.addBox(p, 75, -ARENA_HALF_SIZE, 1.1, 150, 1.1);
    cyanTrim.addBox(p, 75, ARENA_HALF_SIZE, 1.1, 150, 1.1);
    cyanTrim.addBox(-ARENA_HALF_SIZE, 75, p, 1.1, 150, 1.1);
    cyanTrim.addBox(ARENA_HALF_SIZE, 75, p, 1.1, 150, 1.1);
  }
  // Perimeter upper horizon beam
  magentaTrim.addBox(0, 148, -ARENA_HALF_SIZE, ARENA_HALF_SIZE * 2, 1.2, 1.2);
  magentaTrim.addBox(0, 148, ARENA_HALF_SIZE, ARENA_HALF_SIZE * 2, 1.2, 1.2);
  magentaTrim.addBox(-ARENA_HALF_SIZE, 148, 0, 1.2, 1.2, ARENA_HALF_SIZE * 2);
  magentaTrim.addBox(ARENA_HALF_SIZE, 148, 0, 1.2, 1.2, ARENA_HALF_SIZE * 2);

  // 6. Iconic Floating Golden Orbital Halo Ring in the night sky!
  // Positioned right above the grand central cyber-canyon horizon!
  haloGold.addTorus(0, 118, -420, 96.0, 4.8, 64, 10, 1.22, 0.12);
  haloGold.addTorus(0, 118, -420, 68.0, 2.2, 56, 8, -0.82, -0.18);
  haloGold.addSphere(0, 118, -420, 15.0, 14, 24);

  return {
    cityFloor: floor.build(),
    cityGrid: gridCyan.build(),
    cityBuildings: solids.build(),
    cityCyanTrim: cyanTrim.build(),
    cityWarmTrim: warmTrim.build(),
    cityMagentaTrim: magentaTrim.build(),
    orbitalHalo: haloGold.build(),
  };
}

// ============================================================================
// 3. Dynamic 3D Banked Light-Wake Ribbon Mesh (Zero-GC Mutable GPU Buffer!)
// ============================================================================
// Each ribbon sample produces 4 vertices across the ribbon height:
//   0: Top luminous core edge
//   1: Upper translucent wall
//   2: Lower translucent wall
//   3: Bottom luminous core edge
// This gives razor-sharp neon top/bottom rails AND a glowing translucent center
// curtain that gracefully fades out along the tail!
export function createRibbonMeshPool(maxSamples = MAX_TRAIL_SAMPLES) {
  const vPerSample = 4;
  const vCount = maxSamples * vPerSample;
  const quadRows = 3; // (0-1), (1-2), (2-3)
  const segs = maxSamples - 1;
  const idxCount = segs * quadRows * 6;

  const positions = new Float32Array(vCount * 3);
  const normals = new Float32Array(vCount * 3);
  const uvs = new Float32Array(vCount * 2);
  // Flint sketch_webgpu.js packs vertex colors as 0..255 Uint8 RGBA!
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
 * Updates a jet's pre-allocated 3D banked light-wake ribbon in-place.
 * `trail` is an array of `{ x, y, z, ux, uy, uz, halfH }` ordered oldest -> newest.
 */
export function updateRibbonMeshInPlace(mesh, trail, rgb) {
  const { positions, normals, colors } = mesh.source;
  const maxS = mesh.maxSamples;
  const count = trail.length;

  if (count < 2) {
    // Collapse degenerate vertices at origin with zero alpha
    positions.fill(0);
    colors.fill(0);
    mesh.uploadRevision++;
    return false;
  }

  const r = rgb[0], g = rgb[1], b = rgb[2];
  // Cross-section offsets relative to halfH: [+1.0, +0.76, -0.76, -1.0]
  const hFrac = [1.0, 0.76, -0.76, -1.0];
  // Razor-sharp luminous top/bottom rails + glowing translucent curtain wall (0..255)
  const rowAlpha = [252, 148, 148, 252];
  const rowBright = [1.35, 0.92, 0.92, 1.35];

  for (let s = 0; s < maxS; s++) {
    // Clamp samples past `count - 1` onto the newest point so unused trailing tris are zero-area
    const si = s < count ? s : count - 1;
    const pt = trail[si];
    const ageFrac = count > 1 ? si / (count - 1) : 1.0; // 0 = oldest tail, 1 = jet tail
    // Smooth fade-in at oldest tail end + sleek engine-nozzle taper right behind twin afterburners
    const tailFade = Math.min(1.0, ageFrac * 3.6);
    const fromTip = (count - 1) - si;
    const nozzleTaper = fromTip === 0 ? 0.14 : (fromTip === 1 ? 0.48 : (fromTip === 2 ? 0.80 : 1.0));
    const widthScale = (0.30 + 0.70 * Math.pow(ageFrac, 0.42)) * nozzleTaper;
    const hh = (pt.halfH || 3.1) * widthScale;

    // Approximate ribbon normal perpendicular to tangent & banked up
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
      colors[c4 + 0] = Math.min(255, Math.round(Math.min(1.0, r * br) * 255));
      colors[c4 + 1] = Math.min(255, Math.round(Math.min(1.0, g * br) * 255));
      colors[c4 + 2] = Math.min(255, Math.round(Math.min(1.0, b * br) * 255));
      colors[c4 + 3] = collapsed ? 0 : Math.min(255, Math.round(rowAlpha[k] * tailFade));
    }
  }
  mesh.uploadRevision++;
  return true;
}

// ============================================================================
// 4. Math Helpers (WebGPU Column-Major Matrices & Camera Projection)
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
