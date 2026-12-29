// Flint ThreadFit — Strict WebGPU 4x MSAA Anisotropic Cloth PBR, Gold Cut-Edge & Mannequin Renderer
// Zero external dependencies (no Three.js / WebGL2 wrappers).

const CLOTH_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  camPos   : vec4<f32>, // xyz, simTime
  flags    : vec4<f32>, // mode (0=cut,1=layers), printOn, sleepMapOn, pad
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct ClothIn {
  @location(0) pos      : vec3<f32>,
  @location(1) nrm      : vec3<f32>,
  @location(2) uv       : vec2<f32>,
  @location(3) clothInf : vec4<f32>, // layerId, cutGlow, sleepF, fabricId
};

struct ClothOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNrm : vec3<f32>,
  @location(2) uv       : vec2<f32>,
  @location(3) clothInf : vec4<f32>,
};

@vertex
fn vsMain(in : ClothIn) -> ClothOut {
  var out : ClothOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.pos, 1.0);
  out.worldPos = in.pos;
  out.worldNrm = in.nrm;
  out.uv = in.uv;
  out.clothInf = in.clothInf;
  return out;
}

fn fabricAlbedo(fid : i32, uv : vec2<f32>, printOn : f32) -> vec4<f32> {
  // Returns rgb + sheenStrength
  var base = vec3<f32>(0.85, 0.84, 0.80);
  var sheen : f32 = 0.25;

  let warp = sin(uv.x * 260.0) * 0.5 + 0.5;
  let weft = sin(uv.y * 260.0) * 0.5 + 0.5;
  let weave = (warp * 0.5 + weft * 0.5) - 0.5;
  let twill = sin((uv.x + uv.y) * 210.0) * 0.5 + 0.5;
  let diamond = abs(fract((uv.x + uv.y) * 7.0) - 0.5) + abs(fract((uv.x - uv.y) * 7.0) - 0.5);
  let stitch = smoothstep(0.46, 0.50, diamond);

  if (fid == 0) {
    // 0: Gauze (airy sheer warm ivory open mesh)
    base = vec3<f32>(0.92, 0.90, 0.84) + vec3<f32>(weave * 0.14);
    sheen = 0.42;
  } else if (fid == 1) {
    // 1: Silk (luminous champagne pearl satin)
    base = vec3<f32>(0.88, 0.80, 0.72) + vec3<f32>(weave * 0.03);
    sheen = 0.88;
  } else if (fid == 2) {
    // 2: Cotton (editorial coastal indigo-cream shirting)
    base = vec3<f32>(0.82, 0.85, 0.88) + vec3<f32>(weave * 0.05);
    sheen = 0.24;
  } else if (fid == 3) {
    // 3: Hemp (textured natural linen/hemp slub)
    let slub = sin(uv.y * 75.0 + sin(uv.x * 18.0)) * 0.045;
    base = vec3<f32>(0.74, 0.67, 0.55) + vec3<f32>(weave * 0.09 + slub);
    sheen = 0.14;
  } else if (fid == 4) {
    // 4: Denim (deep selvedge indigo twill)
    base = vec3<f32>(0.15, 0.24, 0.42) + vec3<f32>(twill * 0.08);
    sheen = 0.18;
  } else if (fid == 5) {
    // 5: Winter Wear (structured charcoal herringbone wool)
    let herr = sin((uv.x * 120.0) + select(-1.0, 1.0, fract(uv.y * 18.0) > 0.5) * uv.y * 120.0);
    base = vec3<f32>(0.24, 0.26, 0.30) + vec3<f32>(herr * 0.035);
    sheen = 0.34;
  } else if (fid == 6) {
    // 6: Sheet (crisp alabaster percale)
    base = vec3<f32>(0.93, 0.94, 0.96) + vec3<f32>(weave * 0.025);
    sheen = 0.30;
  } else if (fid == 7) {
    // 7: Light Quilt (sage quilted diamond loft)
    base = vec3<f32>(0.44, 0.58, 0.50) * (1.0 - stitch * 0.22) + vec3<f32>(weave * 0.03);
    sheen = 0.22;
  } else {
    // 8: Heavy Quilt (deep burgundy padded baffle)
    base = vec3<f32>(0.48, 0.17, 0.22) * (1.0 - stitch * 0.26) + vec3<f32>(weave * 0.03);
    sheen = 0.28;
  }

  // Optional atelier textile motif print (ThreadFit art.js style geometric/botanical repeat)
  if (printOn > 0.5) {
    let gu = fract(uv.x * 6.0) - 0.5;
    let gv = fract(uv.y * 5.0) - 0.5;
    let r = sqrt(gu * gu + gv * gv);
    let ang = atan2(gv, gu);
    let petal = smoothstep(0.32, 0.27, r + 0.06 * cos(ang * 6.0));
    let ring = smoothstep(0.035, 0.015, abs(r - 0.39));
    let motif = clamp(petal * 0.42 + ring * 0.55, 0.0, 1.0);
    let ink = select(vec3<f32>(0.14, 0.26, 0.44), vec3<f32>(0.94, 0.85, 0.64), fid == 4 || fid == 5 || fid == 8);
    base = mix(base, ink, motif * 0.68);
  }
  return vec4<f32>(base, sheen);
}

@fragment
fn fsMain(in : ClothOut, @builtin(front_facing) isFront : bool) -> @location(0) vec4<f32> {
  var N = normalize(in.worldNrm);
  if (!isFront) {
    N = -N;
  }
  let V = normalize(uFrame.camPos.xyz - in.worldPos);
  let L1 = normalize(vec3<f32>(0.48, 0.78, 0.65));
  let L2 = normalize(vec3<f32>(-0.65, 0.35, -0.50));

  let mode = uFrame.flags.x;
  let layerId = i32(round(in.clothInf.x));
  let cutGlow = in.clothInf.y;
  let sleepF = in.clothInf.z;
  let fid = i32(round(in.clothInf.w));

  var col = vec3<f32>(0.8, 0.8, 0.8);
  var sheen : f32 = 0.30;

  if (mode < 0.5) {
    let mat = fabricAlbedo(fid, in.uv, uFrame.flags.y);
    col = mat.rgb;
    sheen = mat.a;
  } else {
    // Mode 1: Ordered Multi-Layer Garment Atelier Palette
    let warp = sin(in.uv.x * 220.0) * 0.03;
    let weft = sin(in.uv.y * 220.0) * 0.03;
    if (layerId == 0) {
      // Inner Pleated Skirt: deep navy-indigo wool
      let pleat = sin(in.uv.x * 75.398) * 0.06;
      col = vec3<f32>(0.14, 0.20, 0.36) + vec3<f32>(pleat + warp);
      sheen = 0.28;
    } else if (layerId == 1) {
      // Outer Flowing Tailored Coat: warm camel / terracotta herringbone
      let hem = smoothstep(0.92, 0.96, in.uv.y);
      col = mix(vec3<f32>(0.76, 0.44, 0.26), vec3<f32>(0.55, 0.28, 0.16), hem) + vec3<f32>(warp + weft);
      sheen = 0.42;
    } else {
      // Flowing Silk Waist Sash: crimson-gold lustrous silk
      let edgeGold = smoothstep(0.36, 0.48, abs(in.uv.x - 0.5));
      col = mix(vec3<f32>(0.82, 0.18, 0.26), vec3<f32>(0.96, 0.78, 0.34), edgeGold * 0.85);
      sheen = 0.85;
    }
  }

  // Subtle back-side darkening for depth clarity
  if (!isFront) {
    col = col * 0.86;
  }

  // Micro-weave wrap diffuse + Charlie grazing fabric sheen
  let ndl1 = max(dot(N, L1), 0.0);
  let ndl2 = max(dot(N, L2), 0.0);
  let wrap1 = clamp((dot(N, L1) + 0.35) / 1.35, 0.0, 1.0);
  let H1 = normalize(L1 + V);
  let ndv = max(dot(N, V), 0.0);
  let graz = pow(1.0 - ndv, 3.2) * sheen;
  let spec = pow(max(dot(N, H1), 0.0), 28.0) * sheen * 0.45;

  let ambient = vec3<f32>(0.18, 0.21, 0.26);
  var lit = col * (ambient + vec3<f32>(0.96, 0.93, 0.88) * wrap1 * 0.85 + vec3<f32>(0.36, 0.48, 0.65) * ndl2 * 0.42)
          + vec3<f32>(1.0, 0.96, 0.90) * (graz * 0.38 + spec);

  // Subtle gold sheen right along freshly cut seams
  if (cutGlow > 0.15) {
    lit = mix(lit, vec3<f32>(0.98, 0.80, 0.28), cutGlow * 0.26);
  }

  // Optional Local Sleep heatmap overlay (cyan = sleeping / skipped, coral = active)
  if (uFrame.flags.z > 0.5) {
    let sleepTint = select(vec3<f32>(0.96, 0.42, 0.24), vec3<f32>(0.18, 0.78, 0.88), sleepF > 0.5);
    lit = mix(lit, sleepTint, 0.52);
  }

  // ACES-like gentle filimic curve
  let outCol = lit / (lit + vec3<f32>(0.38));
  return vec4<f32>(pow(clamp(outCol * 1.25, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.95)), 1.0);
}
`;

const STUDIO_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  camPos   : vec4<f32>,
  flags    : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct SolidIn {
  @location(0) pos : vec3<f32>,
  @location(1) nrm : vec3<f32>,
  @location(2) col : vec4<f32>,
};

struct SolidOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNrm : vec3<f32>,
  @location(2) col      : vec4<f32>,
};

@vertex
fn vsMain(in : SolidIn) -> SolidOut {
  var out : SolidOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.pos, 1.0);
  out.worldPos = in.pos;
  out.worldNrm = in.nrm;
  out.col = in.col;
  return out;
}

@fragment
fn fsMain(in : SolidOut) -> @location(0) vec4<f32> {
  let N = normalize(in.worldNrm);
  let L1 = normalize(vec3<f32>(0.45, 0.82, 0.60));
  let V = normalize(uFrame.camPos.xyz - in.worldPos);
  let diff = max(dot(N, L1), 0.0);
  let H = normalize(L1 + V);
  let spec = pow(max(dot(N, H), 0.0), 36.0) * 0.25;

  var base = in.col.rgb;
  // Subtle wood grain on tailor worktable or runway lanes on studio floor
  if (in.col.a > 1.5 && in.col.a < 2.5) {
    let grain = sin(in.worldPos.x * 16.0 + sin(in.worldPos.z * 3.5) * 1.6) * 0.035;
    let tick = smoothstep(0.015, 0.0, abs(fract(in.worldPos.x * 4.0) - 0.5)) * smoothstep(0.55, 0.72, in.worldPos.z);
    base = base + vec3<f32>(grain) + vec3<f32>(0.32, 0.25, 0.12) * tick;
  } else if (in.col.a > 2.5) {
    let scrollZ = in.worldPos.z - uFrame.camPos.w * 2.2;
    let gx = smoothstep(0.025, 0.0, abs(fract(in.worldPos.x * 1.2) - 0.5));
    let gz = smoothstep(0.025, 0.0, abs(fract(scrollZ * 0.8) - 0.5));
    let fade = clamp(1.0 - length(in.worldPos.xz) * 0.16, 0.0, 1.0);
    base = base + vec3<f32>(0.10, 0.18, 0.26) * max(gx, gz) * fade;
  }

  let lit = base * (0.28 + 0.78 * diff) + vec3<f32>(spec);
  return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

const LINE_WGSL = /* wgsl */ `
struct FrameUniforms {
  viewProj : mat4x4<f32>,
  camPos   : vec4<f32>,
  flags    : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uFrame : FrameUniforms;

struct LineIn {
  @location(0) pos : vec3<f32>,
  @location(1) col : vec4<f32>,
};

struct LineOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) col : vec4<f32>,
};

@vertex
fn vsMain(in : LineIn) -> LineOut {
  var out : LineOut;
  out.clipPos = uFrame.viewProj * vec4<f32>(in.pos, 1.0);
  out.col = in.col;
  return out;
}

@fragment
fn fsMain(in : LineOut) -> @location(0) vec4<f32> {
  return in.col;
}
`;

function mat4Perspective(fovyRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovyRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1.0;
  out[14] = far * near * nf;
  return out;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1.0;
  zx /= len; zy /= len; zz /= len;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1.0;
  xx /= len; xy /= len; xz /= len;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const out = new Float32Array(16);
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4 + 0], b1 = b[col * 4 + 1], b2 = b[col * 4 + 2], b3 = b[col * 4 + 3];
    out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function mat4Invert(m) {
  const inv = new Float32Array(16);
  inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
  inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
  inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
  inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
  inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
  inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
  inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
  inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
  inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
  inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
  inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
  inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
  inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
  inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
  inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
  inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
  let det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
  if (Math.abs(det) < 1e-8) return inv;
  det = 1.0 / det;
  for (let i = 0; i < 16; i++) inv[i] *= det;
  return inv;
}

function pushBox(out, cx, cy, cz, hx, hy, hz, r, g, b, a) {
  const faces = [
    [[0, 1, 0], [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]]],
    [[0, -1, 0], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]]],
    [[0, 0, 1], [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]],
    [[0, 0, -1], [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]]],
    [[1, 0, 0], [[1, -1, 1], [1, -1, -1], [1, 1, -1], [1, 1, 1]]],
    [[-1, 0, 0], [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]]],
  ];
  for (const [n, q] of faces) {
    const p = q.map((v) => [cx + v[0] * hx, cy + v[1] * hy, cz + v[2] * hz]);
    const idx = [0, 1, 2, 0, 2, 3];
    for (const k of idx) {
      out.push(p[k][0], p[k][1], p[k][2], n[0], n[1], n[2], r, g, b, a);
    }
  }
}

function pushCapsule(out, ax, ay, az, bx, by, bz, rad, r, g, b, a) {
  let ux = bx - ax, uy = by - ay, uz = bz - az;
  let len = Math.hypot(ux, uy, uz);
  if (len < 1e-4) { ux = 0; uy = 1; uz = 0; len = 0.001; } else { ux /= len; uy /= len; uz /= len; }
  const ref = Math.abs(uy) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let vx = uy * ref[2] - uz * ref[1], vy = uz * ref[0] - ux * ref[2], vz = ux * ref[1] - uy * ref[0];
  let vl = Math.hypot(vx, vy, vz) || 1;
  vx /= vl; vy /= vl; vz /= vl;
  const wx = uy * vz - uz * vy, wy = uz * vx - ux * vz, wz = ux * vy - uy * vx;

  const segs = 12;
  const ringPt = (ox, oy, oz, ang, rr, capShift) => {
    const ca = Math.cos(ang), sa = Math.sin(ang);
    const nx = vx * ca + wx * sa;
    const ny = vy * ca + wy * sa;
    const nz = vz * ca + wz * sa;
    return [
      ox + nx * rr + ux * capShift,
      oy + ny * rr + uy * capShift,
      oz + nz * rr + uz * capShift,
      nx, ny, nz,
    ];
  };

  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI * 2;
    const a1 = ((i + 1) / segs) * Math.PI * 2;
    const p0 = ringPt(ax, ay, az, a0, rad, 0);
    const p1 = ringPt(ax, ay, az, a1, rad, 0);
    const p2 = ringPt(bx, by, bz, a1, rad, 0);
    const p3 = ringPt(bx, by, bz, a0, rad, 0);
    for (const v of [p0, p1, p2, p0, p2, p3]) {
      out.push(v[0], v[1], v[2], v[3], v[4], v[5], r, g, b, a);
    }
    // End domes
    const topC = [bx + ux * rad, by + uy * rad, bz + uz * rad, ux, uy, uz];
    const botC = [ax - ux * rad, ay - uy * rad, az - uz * rad, -ux, -uy, -uz];
    for (const v of [p3, p2, topC]) out.push(v[0], v[1], v[2], v[3], v[4], v[5], r, g, b, a);
    for (const v of [p1, p0, botC]) out.push(v[0], v[1], v[2], v[3], v[4], v[5], r, g, b, a);
  }
}

export class ThreadFitRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.device = null;
    this.context = null;
    this.format = "bgra8unorm";
    this.sampleCount = 4;

    this.uniformBuffer = null;
    this.bindGroup = null;
    this.clothPipeline = null;
    this.studioPipeline = null;
    this.linePipeline = null;

    this.msaaTex = null;
    this.depthTex = null;
    this.texW = 0;
    this.texH = 0;

    this.clothVertBuf = null;
    this.clothIdxBuf = null;
    this.clothIdxCount = 0;

    this.cutLineBuf = null;
    this.cutLineVerts = 0;

    this.wireLineBuf = null;
    this.wireLineVerts = 0;

    this.slashLineBuf = null;
    this.slashLineVerts = 0;

    this.cutEnvBuf = null;
    this.cutEnvVerts = 0;

    this.runEnvBuf = null;
    this.runEnvVerts = 0;

    this.mannequinBuf = null;
    this.mannequinVerts = 0;

    // Camera state
    this.yaw = 0.08;
    this.pitch = 0.14;
    this.distance = 4.35;
    this.target = [0.0, 0.20, 0.0];
    this.mode = 0;
    this.printOn = true;
    this.showWire = false;
    this.showSleepMap = false;
    this.showForm = true;

    this.lastVP = new Float32Array(16);
    this.lastInvVP = new Float32Array(16);
    this.simTime = 0;
    this.fps = 60;
    this._frames = 0;
    this._lastFpsTs = performance.now();
    this.gpuErrors = [];
  }

  async init() {
    if (!navigator.gpu) throw new Error("WebGPU is not supported in this browser.");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("Failed to acquire a WebGPU adapter.");
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (ev) => {
      const msg = ev.error ? ev.error.message : String(ev);
      this.gpuErrors.push(msg);
      console.error("[Flint ThreadFit WebGPU Error]", msg);
    });

    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: "opaque",
    });

    this.uniformBuffer = this.device.createBuffer({
      size: 96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const bgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      ],
    });
    this.bindGroup = this.device.createBindGroup({
      layout: bgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const clothMod = await this._compile("cloth", CLOTH_WGSL);
    const studioMod = await this._compile("studio", STUDIO_WGSL);
    const lineMod = await this._compile("line", LINE_WGSL);

    this.clothPipeline = this.device.createRenderPipeline({
      layout,
      vertex: {
        module: clothMod,
        entryPoint: "vsMain",
        buffers: [
          {
            arrayStride: 48,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32x2" },
              { shaderLocation: 3, offset: 32, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: {
        module: clothMod,
        entryPoint: "fsMain",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: this.sampleCount },
    });

    this.studioPipeline = this.device.createRenderPipeline({
      layout,
      vertex: {
        module: studioMod,
        entryPoint: "vsMain",
        buffers: [
          {
            arrayStride: 40,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: {
        module: studioMod,
        entryPoint: "fsMain",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list", cullMode: "back" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: this.sampleCount },
    });

    this.linePipeline = this.device.createRenderPipeline({
      layout,
      vertex: {
        module: lineMod,
        entryPoint: "vsMain",
        buffers: [
          {
            arrayStride: 28,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: {
        module: lineMod,
        entryPoint: "fsMain",
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: this.sampleCount },
    });

    // Allocate reusable dynamic buffers
    this.clothVertBuf = this.device.createBuffer({ size: 800 * 48, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.clothIdxBuf = this.device.createBuffer({ size: 1400 * 3 * 4, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    this.cutLineBuf = this.device.createBuffer({ size: 1024 * 2 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.wireLineBuf = this.device.createBuffer({ size: 3400 * 2 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.slashLineBuf = this.device.createBuffer({ size: 64 * 2 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.mannequinBuf = this.device.createBuffer({ size: 16 * 12 * 12 * 40, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });

    this._buildStaticEnvs();
    this._ensureSize();
  }

  async _compile(label, code) {
    const mod = this.device.createShaderModule({ label, code });
    const info = await mod.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === "error") {
        const msg = `WGSL(${label}:${m.lineNum}:${m.linePos}): ${m.message}`;
        this.gpuErrors.push(msg);
        throw new Error(msg);
      }
    }
    return mod;
  }

  _buildStaticEnvs() {
    // Mode 0: Oak tailor worktable + hanging brass rod + 5 brass pinch clips
    const cutV = [];
    // Oak tabletop (alpha = 2.0 enables wood grain & brass ruler ticks in shader)
    pushBox(cutV, 0.0, -0.90, 0.0, 2.25, 0.06, 0.95, 0.34, 0.24, 0.16, 2.0);
    // Steel rail overhead
    pushBox(cutV, 0.0, 1.24, 0.0, 1.48, 0.022, 0.022, 0.45, 0.50, 0.56, 1.0);
    // 5 brass pinch clips matching pinned cloth columns
    const clipXs = [-1.18, -0.62, 0.0, 0.62, 1.18];
    for (const cx of clipXs) {
      pushBox(cutV, cx, 1.19, 0.0, 0.042, 0.048, 0.036, 0.84, 0.66, 0.26, 1.0);
    }
    const cutArr = new Float32Array(cutV);
    this.cutEnvBuf = this.device.createBuffer({ size: cutArr.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.cutEnvBuf, 0, cutArr);
    this.cutEnvVerts = cutV.length / 10;

    // Mode 1: Dark runway studio floor (alpha = 3.0 enables moving wind-tunnel grid lines)
    const runV = [];
    pushBox(runV, 0.0, -0.04, 0.0, 5.5, 0.04, 5.5, 0.09, 0.12, 0.17, 3.0);
    const runArr = new Float32Array(runV);
    this.runEnvBuf = this.device.createBuffer({ size: runArr.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.runEnvBuf, 0, runArr);
    this.runEnvVerts = runV.length / 10;
  }

  _ensureSize() {
    if (!this.device) return false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (w === this.texW && h === this.texH && this.msaaTex && this.depthTex) return true;
    this.canvas.width = w;
    this.canvas.height = h;
    this.texW = w;
    this.texH = h;
    if (this.msaaTex) this.msaaTex.destroy();
    if (this.depthTex) this.depthTex.destroy();
    this.msaaTex = this.device.createTexture({
      size: [w, h], sampleCount: this.sampleCount, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthTex = this.device.createTexture({
      size: [w, h], sampleCount: this.sampleCount, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    return true;
  }

  setModeCamera(mode) {
    this.mode = mode;
    if (mode === 0) {
      this.yaw = 0.06;
      this.pitch = 0.12;
      this.distance = 4.35;
      this.target = [0.0, 0.20, 0.0];
    } else {
      this.yaw = 0.72;
      this.pitch = 0.20;
      this.distance = 2.65;
      this.target = [0.0, 0.82, -0.05];
    }
  }

  screenToPlaneZ0(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const nx = ((clientX - rect.left) / Math.max(1, rect.width)) * 2.0 - 1.0;
    const ny = 1.0 - ((clientY - rect.top) / Math.max(1, rect.height)) * 2.0;

    const unproj = (ndcZ) => {
      const m = this.lastInvVP;
      const x = m[0] * nx + m[4] * ny + m[8] * ndcZ + m[12];
      const y = m[1] * nx + m[5] * ny + m[9] * ndcZ + m[13];
      const z = m[2] * nx + m[6] * ny + m[10] * ndcZ + m[14];
      const w = m[3] * nx + m[7] * ny + m[11] * ndcZ + m[15] || 1.0;
      return [x / w, y / w, z / w];
    };
    const p0 = unproj(0.0);
    const p1 = unproj(1.0);
    const dz = p1[2] - p0[2];
    const t = Math.abs(dz) > 1e-6 ? -p0[2] / dz : 0.0;
    return [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, 0.0];
  }

  uploadCloth(vertsF32, vertCount, indicesU32, idxCount, cutLinesF32, cutSegs, wireLinesF32, wireSegs, capsulesF32, capCount) {
    if (!this.device) return;
    if (vertCount > 0) {
      this.device.queue.writeBuffer(this.clothVertBuf, 0, vertsF32.buffer, vertsF32.byteOffset, vertCount * 48);
    }
    this.clothIdxCount = idxCount;
    if (idxCount > 0) {
      this.device.queue.writeBuffer(this.clothIdxBuf, 0, indicesU32.buffer, indicesU32.byteOffset, idxCount * 4);
    }

    // Gold cut-edge segments
    this.cutLineVerts = cutSegs * 2;
    if (cutSegs > 0) {
      const packed = new Float32Array(cutSegs * 2 * 7);
      for (let i = 0; i < cutSegs; i++) {
        const s = i * 6;
        const d = i * 14;
        packed[d + 0] = cutLinesF32[s + 0]; packed[d + 1] = cutLinesF32[s + 1]; packed[d + 2] = cutLinesF32[s + 2] + 0.004;
        packed[d + 3] = 1.0; packed[d + 4] = 0.82; packed[d + 5] = 0.22; packed[d + 6] = 1.0;
        packed[d + 7] = cutLinesF32[s + 3]; packed[d + 8] = cutLinesF32[s + 4]; packed[d + 9] = cutLinesF32[s + 5] + 0.004;
        packed[d + 10] = 1.0; packed[d + 11] = 0.82; packed[d + 12] = 0.22; packed[d + 13] = 1.0;
      }
      this.device.queue.writeBuffer(this.cutLineBuf, 0, packed);
    }

    // Optional physics mesh wireframe
    this.wireLineVerts = this.showWire ? wireSegs * 2 : 0;
    if (this.showWire && wireSegs > 0) {
      const packed = new Float32Array(wireSegs * 2 * 7);
      for (let i = 0; i < wireSegs; i++) {
        const s = i * 6;
        const d = i * 14;
        packed[d + 0] = wireLinesF32[s + 0]; packed[d + 1] = wireLinesF32[s + 1]; packed[d + 2] = wireLinesF32[s + 2] + 0.002;
        packed[d + 3] = 0.55; packed[d + 4] = 0.88; packed[d + 5] = 1.0; packed[d + 6] = 0.34;
        packed[d + 7] = wireLinesF32[s + 3]; packed[d + 8] = wireLinesF32[s + 4]; packed[d + 9] = wireLinesF32[s + 5] + 0.002;
        packed[d + 10] = 0.55; packed[d + 11] = 0.88; packed[d + 12] = 1.0; packed[d + 13] = 0.34;
      }
      this.device.queue.writeBuffer(this.wireLineBuf, 0, packed);
    }

    // Articulated mannequin capsules (Mode 1)
    if (this.mode === 1 && this.showForm && capCount > 0) {
      const mVerts = [];
      for (let c = 0; c < capCount; c++) {
        const o = c * 8;
        const part = capsulesF32[o + 7];
        let col = [0.78, 0.72, 0.64];
        if (part === 2.0) col = [0.84, 0.68, 0.30]; // brass dressmaker neck stud
        else if (part === 3.0) col = [0.22, 0.25, 0.32]; // articulated limbs
        else if (part === 4.0) col = [0.12, 0.14, 0.18]; // shoes
        pushCapsule(
          mVerts,
          capsulesF32[o + 0], capsulesF32[o + 1], capsulesF32[o + 2],
          capsulesF32[o + 4], capsulesF32[o + 5], capsulesF32[o + 6],
          capsulesF32[o + 3] * 0.96,
          col[0], col[1], col[2], 1.0
        );
      }
      const arr = new Float32Array(mVerts);
      this.device.queue.writeBuffer(this.mannequinBuf, 0, arr);
      this.mannequinVerts = mVerts.length / 10;
    } else {
      this.mannequinVerts = 0;
    }
  }

  uploadSlashTrail(points) {
    if (!this.device || !points || points.length < 2) {
      this.slashLineVerts = 0;
      return;
    }
    const segs = Math.min(63, points.length - 1);
    const data = new Float32Array(segs * 2 * 7);
    for (let i = 0; i < segs; i++) {
      const a = points[i], b = points[i + 1];
      const d = i * 14;
      data[d + 0] = a[0]; data[d + 1] = a[1]; data[d + 2] = 0.08;
      data[d + 3] = 1.0; data[d + 4] = 0.88; data[d + 5] = 0.35; data[d + 6] = 0.95;
      data[d + 7] = b[0]; data[d + 8] = b[1]; data[d + 9] = 0.08;
      data[d + 10] = 1.0; data[d + 11] = 0.62; data[d + 12] = 0.18; data[d + 13] = 0.95;
    }
    this.device.queue.writeBuffer(this.slashLineBuf, 0, data);
    this.slashLineVerts = segs * 2;
  }

  renderFrame(simTime) {
    if (!this.device || !this.context) return;
    this.simTime = simTime;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    this._ensureSize();

    const now = performance.now();
    this._frames++;
    if (now - this._lastFpsTs >= 500) {
      this.fps = Math.round((this._frames * 1000) / (now - this._lastFpsTs));
      this._frames = 0;
      this._lastFpsTs = now;
    }

    const eye = [
      this.target[0] + Math.sin(this.yaw) * Math.cos(this.pitch) * this.distance,
      this.target[1] + Math.sin(this.pitch) * this.distance,
      this.target[2] + Math.cos(this.yaw) * Math.cos(this.pitch) * this.distance,
    ];
    const proj = mat4Perspective((42 * Math.PI) / 180, this.texW / Math.max(1, this.texH), 0.1, 60.0);
    const view = mat4LookAt(eye, this.target, [0, 1, 0]);
    const vp = mat4Mul(proj, view);
    this.lastVP = vp;
    this.lastInvVP = mat4Invert(vp);

    const u = new Float32Array(24);
    u.set(vp, 0);
    u[16] = eye[0]; u[17] = eye[1]; u[18] = eye[2]; u[19] = simTime;
    u[20] = this.mode;
    u[21] = this.printOn ? 1.0 : 0.0;
    u[22] = this.showSleepMap ? 1.0 : 0.0;
    u[23] = 0.0;
    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: this.msaaTex.createView(),
          resolveTarget: this.context.getCurrentTexture().createView(),
          clearValue: this.mode === 0
            ? { r: 0.055, g: 0.068, b: 0.092, a: 1.0 }
            : { r: 0.045, g: 0.060, b: 0.088, a: 1.0 },
          loadOp: "clear",
          storeOp: "discard",
        },
      ],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });

    pass.setBindGroup(0, this.bindGroup);

    // 1. Studio environment (Tailor worktable + brass clips OR wind-tunnel runway)
    pass.setPipeline(this.studioPipeline);
    if (this.mode === 0) {
      pass.setVertexBuffer(0, this.cutEnvBuf);
      pass.draw(this.cutEnvVerts);
    } else {
      pass.setVertexBuffer(0, this.runEnvBuf);
      pass.draw(this.runEnvVerts);
      if (this.mannequinVerts > 0) {
        pass.setVertexBuffer(0, this.mannequinBuf);
        pass.draw(this.mannequinVerts);
      }
    }

    // 2. Cloth / Multi-layer garments
    if (this.clothIdxCount > 0) {
      pass.setPipeline(this.clothPipeline);
      pass.setVertexBuffer(0, this.clothVertBuf);
      pass.setIndexBuffer(this.clothIdxBuf, "uint32");
      pass.drawIndexed(this.clothIdxCount);
    }

    // 3. Optional Physics Wireframe, Gold Cut Edges, & Live Blade Slash Trail
    pass.setPipeline(this.linePipeline);
    if (this.wireLineVerts > 0) {
      pass.setVertexBuffer(0, this.wireLineBuf);
      pass.draw(this.wireLineVerts);
    }
    if (this.cutLineVerts > 0) {
      pass.setVertexBuffer(0, this.cutLineBuf);
      pass.draw(this.cutLineVerts);
    }
    if (this.slashLineVerts > 0) {
      pass.setVertexBuffer(0, this.slashLineBuf);
      pass.draw(this.slashLineVerts);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
