// Flint Animator — Math Library & Stylized 19-Bone Kunoichi Ninja + Katana Rig
// Pure ES module, zero external dependencies.

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

// ============================================================================
// Vector3 Math
// ============================================================================

export function v3(x = 0, y = 0, z = 0) {
  return [x, y, z];
}

export function v3Add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function v3Sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function v3Scale(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function v3Dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function v3Len(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

export function v3Norm(a) {
  const len = Math.hypot(a[0], a[1], a[2]);
  if (len < 1e-9) return [0, 0, 0];
  const inv = 1 / len;
  return [a[0] * inv, a[1] * inv, a[2] * inv];
}

export function v3Lerp(a, b, t) {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

export function v3Dist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

// ============================================================================
// Quaternion Math ([x, y, z, w], unit-length Hamilton convention)
// ============================================================================

export function qId() {
  return [0, 0, 0, 1];
}

export function qNorm(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len < 1e-9) return [0, 0, 0, 1];
  const inv = 1 / len;
  return [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
}

export function qConj(q) {
  return [-q[0], -q[1], -q[2], q[3]];
}

export function qMul(a, b) {
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}

export function qRotVec(q, v) {
  const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const vx = v[0], vy = v[1], vz = v[2];
  // t = 2 * cross(q.xyz, v)
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  // v' = v + qw * t + cross(q.xyz, t)
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

export function qSlerp(a, b, t) {
  let bx = b[0], by = b[1], bz = b[2], bw = b[3];
  let dot = a[0] * bx + a[1] * by + a[2] * bz + a[3] * bw;
  if (dot < 0) {
    dot = -dot;
    bx = -bx; by = -by; bz = -bz; bw = -bw;
  }
  if (dot > 0.9995) {
    return qNorm([
      a[0] + (bx - a[0]) * t,
      a[1] + (by - a[1]) * t,
      a[2] + (bz - a[2]) * t,
      a[3] + (bw - a[3]) * t,
    ]);
  }
  const theta = Math.acos(Math.min(1, Math.max(-1, dot)));
  const sinTheta = Math.sin(theta);
  const s0 = Math.sin((1 - t) * theta) / sinTheta;
  const s1 = Math.sin(t * theta) / sinTheta;
  return qNorm([
    a[0] * s0 + bx * s1,
    a[1] * s0 + by * s1,
    a[2] * s0 + bz * s1,
    a[3] * s0 + bw * s1,
  ]);
}

export function qFromAxisAngle(axis, rad) {
  const n = v3Norm(axis);
  if (n[0] === 0 && n[1] === 0 && n[2] === 0) return [0, 0, 0, 1];
  const half = rad * 0.5;
  const s = Math.sin(half);
  return [n[0] * s, n[1] * s, n[2] * s, Math.cos(half)];
}

// Intrinsic Y-X-Z (Yaw -> Pitch -> Roll) in degrees
export function qFromEulerPYR(pitchDeg, yawDeg, rollDeg) {
  const hp = pitchDeg * DEG2RAD * 0.5;
  const hy = yawDeg * DEG2RAD * 0.5;
  const hr = rollDeg * DEG2RAD * 0.5;
  const cp = Math.cos(hp), sp = Math.sin(hp);
  const cy = Math.cos(hy), sy = Math.sin(hy);
  const cr = Math.cos(hr), sr = Math.sin(hr);
  // qY(yaw) * qX(pitch) * qZ(roll)
  return qNorm([
    cy * sp * cr + sy * cp * sr,
    sy * cp * cr - cy * sp * sr,
    cy * cp * sr - sy * sp * cr,
    cy * cp * cr + sy * sp * sr,
  ]);
}

export function qToEulerPYR(q) {
  const u = qNorm(q);
  const x = u[0], y = u[1], z = u[2], w = u[3];
  // R = Ry(yaw) * Rx(pitch) * Rz(roll)
  const r12 = 2 * (y * z - x * w); // -sin(pitch)
  const sp = Math.max(-1, Math.min(1, -r12));
  const pitch = Math.asin(sp);
  let yaw, roll;
  if (Math.abs(Math.cos(pitch)) > 1e-5) {
    const r02 = 2 * (x * z + y * w);
    const r22 = 1 - 2 * (x * x + y * y);
    const r10 = 2 * (x * y + z * w);
    const r11 = 1 - 2 * (x * x + z * z);
    yaw = Math.atan2(r02, r22);
    roll = Math.atan2(r10, r11);
  } else {
    const r20 = 2 * (x * z - y * w);
    const r00 = 1 - 2 * (y * y + z * z);
    yaw = Math.atan2(-r20, r00);
    roll = 0;
  }
  return [pitch * RAD2DEG, yaw * RAD2DEG, roll * RAD2DEG];
}

// Orthonormal columns x, y, z -> unit quaternion
export function qFromBasis(x, y, z) {
  const m00 = x[0], m01 = y[0], m02 = z[0];
  const m10 = x[1], m11 = y[1], m12 = z[1];
  const m20 = x[2], m21 = y[2], m22 = z[2];
  const tr = m00 + m11 + m22;
  let qx, qy, qz, qw;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    qw = 0.25 * s;
    qx = (m21 - m12) / s;
    qy = (m02 - m20) / s;
    qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  return qNorm([qx, qy, qz, qw]);
}

// ============================================================================
// Matrix4 Math (Column-major Float32Array(16) for WebGPU / glTF)
// ============================================================================

export function m4Identity() {
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
  return m;
}

export function m4Mul(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const b0 = b[col * 4 + 0];
    const b1 = b[col * 4 + 1];
    const b2 = b[col * 4 + 2];
    const b3 = b[col * 4 + 3];
    out[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
    out[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
    out[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

// WebGPU right-handed perspective with NDC depth [0, 1]
export function m4Perspective(fovYRad, aspect, near, far) {
  const out = new Float32Array(16);
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const invNF = 1.0 / (near - far);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * invNF;
  out[11] = -1.0;
  out[14] = near * far * invNF;
  return out;
}

export function m4LookAt(eye, target, up = [0, 1, 0]) {
  const z = v3Norm(v3Sub(eye, target));
  let x = v3Cross(up, z);
  if (v3Len(x) < 1e-6) {
    x = v3Cross([1, 0, 0], z);
  }
  x = v3Norm(x);
  const y = v3Cross(z, x);
  const out = new Float32Array(16);
  out[0] = x[0]; out[1] = y[0]; out[2]  = z[0]; out[3]  = 0;
  out[4] = x[1]; out[5] = y[1]; out[6]  = z[1]; out[7]  = 0;
  out[8] = x[2]; out[9] = y[2]; out[10] = z[2]; out[11] = 0;
  out[12] = -v3Dot(x, eye);
  out[13] = -v3Dot(y, eye);
  out[14] = -v3Dot(z, eye);
  out[15] = 1;
  return out;
}

export function m4FromTRS(p, q, s = [1, 1, 1]) {
  const sx = Array.isArray(s) ? s[0] : s;
  const sy = Array.isArray(s) ? s[1] : s;
  const sz = Array.isArray(s) ? s[2] : s;
  const x = q[0], y = q[1], z = q[2], w = q[3];
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  const out = new Float32Array(16);
  out[0]  = (1 - (yy + zz)) * sx;
  out[1]  = (xy + wz) * sx;
  out[2]  = (xz - wy) * sx;
  out[3]  = 0;
  out[4]  = (xy - wz) * sy;
  out[5]  = (1 - (xx + zz)) * sy;
  out[6]  = (yz + wx) * sy;
  out[7]  = 0;
  out[8]  = (xz + wy) * sz;
  out[9]  = (yz - wx) * sz;
  out[10] = (1 - (xx + yy)) * sz;
  out[11] = 0;
  out[12] = p[0];
  out[13] = p[1];
  out[14] = p[2];
  out[15] = 1;
  return out;
}

// ============================================================================
// Procedural Mesh Builder Helpers
// ============================================================================

function hexToRgb(hex) {
  const n = typeof hex === 'string' ? parseInt(hex.replace('#', ''), 16) : hex;
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function tintColor(rgb, factor) {
  return [
    Math.min(1, Math.max(0, rgb[0] * factor)),
    Math.min(1, Math.max(0, rgb[1] * factor)),
    Math.min(1, Math.max(0, rgb[2] * factor)),
  ];
}

class MeshBuilder {
  constructor() {
    this.pos = [];
    this.nrm = [];
    this.col = [];
    this.idx = [];
  }

  addVertex(p, n, c) {
    const i = this.pos.length / 3;
    this.pos.push(p[0], p[1], p[2]);
    this.nrm.push(n[0], n[1], n[2]);
    this.col.push(c[0], c[1], c[2]);
    return i;
  }

  addTri(a, b, c) {
    this.idx.push(a, b, c);
  }

  addQuad(a, b, c, d) {
    this.idx.push(a, b, c, a, c, d);
  }

  // Flat-shaded triangle (computes crisp face normal)
  addFlatTri(p0, p1, p2, c) {
    const n = v3Norm(v3Cross(v3Sub(p1, p0), v3Sub(p2, p0)));
    const a = this.addVertex(p0, n, c);
    const b = this.addVertex(p1, n, c);
    const d = this.addVertex(p2, n, c);
    this.addTri(a, b, d);
  }

  addFlatQuad(p0, p1, p2, p3, c) {
    const n = v3Norm(v3Cross(v3Sub(p1, p0), v3Sub(p2, p0)));
    const a = this.addVertex(p0, n, c);
    const b = this.addVertex(p1, n, c);
    const d = this.addVertex(p2, n, c);
    const e = this.addVertex(p3, n, c);
    this.addQuad(a, b, d, e);
  }

  build(meta = {}) {
    return {
      ...meta,
      positions: new Float32Array(this.pos),
      normals: new Float32Array(this.nrm),
      colors: new Float32Array(this.col),
      indices: new Uint32Array(this.idx),
    };
  }
}

function makeOrthoFrame(axis) {
  const up = v3Norm(axis);
  const ref = Math.abs(up[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1];
  const right = v3Norm(v3Cross(ref, up));
  const fwd = v3Cross(up, right);
  return { right, up, fwd };
}

// Smooth tapered capsule between p0 and p1 with radii r0 -> r1 and optional elliptical squash [sx, sz]
function addTaperedCapsule(mb, p0, p1, r0, r1, color, segs = 14, rings = 4, squash = [1, 1]) {
  const d = v3Sub(p1, p0);
  const len = v3Len(d);
  if (len < 1e-5) return;
  const { right, up, fwd } = makeOrthoFrame(d);
  const [sx, sz] = squash;

  // Profile stations from bottom cap -> body -> top cap
  const stations = [];
  // Bottom hemisphere
  for (let i = 0; i <= rings; i++) {
    const phi = -Math.PI * 0.5 + (Math.PI * 0.5) * (i / rings);
    const y = Math.sin(phi) * r0;
    const r = Math.cos(phi) * r0;
    stations.push({ t: 0, capOffset: y, r, ny: Math.sin(phi), nr: Math.cos(phi) });
  }
  // Mid body rings for clean shading
  const bodySteps = 3;
  for (let i = 1; i < bodySteps; i++) {
    const t = i / bodySteps;
    const r = r0 + (r1 - r0) * t;
    const slope = (r0 - r1) / len;
    const nLen = Math.hypot(1, slope);
    stations.push({ t, capOffset: 0, r, ny: slope / nLen, nr: 1 / nLen });
  }
  // Top hemisphere
  for (let i = 0; i <= rings; i++) {
    const phi = (Math.PI * 0.5) * (i / rings);
    const y = Math.sin(phi) * r1;
    const r = Math.cos(phi) * r1;
    stations.push({ t: 1, capOffset: y, r, ny: Math.sin(phi), nr: Math.cos(phi) });
  }

  const ringStarts = [];
  for (let s = 0; s < stations.length; s++) {
    const st = stations[s];
    const center = v3Add(v3Lerp(p0, p1, st.t), v3Scale(up, st.capOffset));
    const startIdx = mb.pos.length / 3;
    ringStarts.push(startIdx);
    const shade = 0.92 + 0.10 * st.t;
    const col = tintColor(color, shade);
    for (let j = 0; j <= segs; j++) {
      const a = (j / segs) * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      const localOffset = v3Add(
        v3Scale(right, ca * st.r * sx),
        v3Scale(fwd, sa * st.r * sz)
      );
      const p = v3Add(center, localOffset);
      const n = v3Norm(v3Add(
        v3Add(v3Scale(right, ca * st.nr / sx), v3Scale(fwd, sa * st.nr / sz)),
        v3Scale(up, st.ny)
      ));
      mb.addVertex(p, n, col);
    }
  }

  const stride = segs + 1;
  for (let s = 0; s < stations.length - 1; s++) {
    const a0 = ringStarts[s];
    const b0 = ringStarts[s + 1];
    for (let j = 0; j < segs; j++) {
      // Outward CCW winding around +up axis: (right x fwd = -up), wait:
      // right = cross(ref, up), fwd = cross(up, right) => right x fwd = up!
      // At a=0 (right), a+da goes toward fwd. Edge (j+1 - j) is +fwd, edge (s+1 - s) is +up.
      // cross(+fwd, +up) = +right (outward!). So tri (a0+j, a0+j+1, b0+j+1) is outward CCW!
      mb.addQuad(a0 + j, a0 + j + 1, b0 + j + 1, b0 + j);
    }
  }
}

// Crisp bevelled armor box / plate (chamfered octagonal prism + tapered caps)
function addBeveledBox(mb, center, halfExt, rotQ, color, bevel = 0.008) {
  const [hx, hy, hz] = halfExt;
  const bx = Math.min(bevel, hx * 0.35);
  const by = Math.min(bevel, hy * 0.35);
  const bz = Math.min(bevel, hz * 0.35);

  const xf = (x, y, z) => v3Add(center, qRotVec(rotQ, [x, y, z]));
  const faceCol = (f) => tintColor(color, f);

  // 8 outer corners of inner box expanded on 6 faces + bevel strips
  const ix = hx - bx, iy = hy - by, iz = hz - bz;

  // Main 6 faces (inset by bevel)
  // +Z front
  const f0 = xf(-ix, -iy, hz), f1 = xf(ix, -iy, hz), f2 = xf(ix, iy, hz), f3 = xf(-ix, iy, hz);
  // -Z back
  const b0 = xf(ix, -iy, -hz), b1 = xf(-ix, -iy, -hz), b2 = xf(-ix, iy, -hz), b3 = xf(ix, iy, -hz);
  // +X left
  const l0 = xf(hx, -iy, iz), l1 = xf(hx, -iy, -iz), l2 = xf(hx, iy, -iz), l3 = xf(hx, iy, iz);
  // -X right
  const r0 = xf(-hx, -iy, -iz), r1 = xf(-hx, -iy, iz), r2 = xf(-hx, iy, iz), r3 = xf(-hx, iy, -iz);
  // +Y top
  const t0 = xf(-ix, hy, iz), t1 = xf(ix, hy, iz), t2 = xf(ix, hy, -iz), t3 = xf(-ix, hy, -iz);
  // -Y bottom
  const d0 = xf(-ix, -hy, -iz), d1 = xf(ix, -hy, -iz), d2 = xf(ix, -hy, iz), d3 = xf(-ix, -hy, iz);

  mb.addFlatQuad(f0, f1, f2, f3, faceCol(1.04));
  mb.addFlatQuad(b0, b1, b2, b3, faceCol(0.92));
  mb.addFlatQuad(l0, l1, l2, l3, faceCol(0.98));
  mb.addFlatQuad(r0, r1, r2, r3, faceCol(0.98));
  mb.addFlatQuad(t0, t1, t2, t3, faceCol(1.08));
  mb.addFlatQuad(d0, d1, d2, d3, faceCol(0.84));

  // 12 bevel edge quads
  const bevCol = faceCol(0.96);
  // Vertical edges
  mb.addFlatQuad(f1, l0, l3, f2, bevCol);
  mb.addFlatQuad(l1, b0, b3, l2, bevCol);
  mb.addFlatQuad(b1, r0, r3, b2, bevCol);
  mb.addFlatQuad(r1, f0, f3, r2, bevCol);
  // Top edges
  mb.addFlatQuad(f3, f2, t1, t0, faceCol(1.06));
  mb.addFlatQuad(l3, l2, t2, t1, faceCol(1.02));
  mb.addFlatQuad(b3, b2, t3, t2, faceCol(0.96));
  mb.addFlatQuad(r3, r2, t0, t3, faceCol(1.02));
  // Bottom edges
  mb.addFlatQuad(d3, d2, f1, f0, faceCol(0.88));
  mb.addFlatQuad(d2, d1, l1, l0, faceCol(0.86));
  mb.addFlatQuad(d1, d0, b1, b0, faceCol(0.84));
  mb.addFlatQuad(d0, d3, r1, r0, faceCol(0.86));

  // 8 corner bevel triangles
  mb.addFlatTri(f2, l3, t1, bevCol);
  mb.addFlatTri(l2, b3, t2, bevCol);
  mb.addFlatTri(b2, r3, t3, bevCol);
  mb.addFlatTri(r2, f3, t0, bevCol);
  mb.addFlatTri(f1, d2, l0, bevCol);
  mb.addFlatTri(l1, d1, b0, bevCol);
  mb.addFlatTri(b1, d0, r0, bevCol);
  mb.addFlatTri(r1, d3, f0, bevCol);
}

// Smooth UV ellipsoid / sphere
function addEllipsoid(mb, center, radii, rotQ, color, segs = 18, stacks = 12) {
  const [rx, ry, rz] = radii;
  const start = mb.pos.length / 3;
  for (let i = 0; i <= stacks; i++) {
    const phi = -Math.PI * 0.5 + Math.PI * (i / stacks);
    const cp = Math.cos(phi), sp = Math.sin(phi);
    const shade = 0.90 + 0.14 * ((sp + 1) * 0.5);
    const col = tintColor(color, shade);
    for (let j = 0; j <= segs; j++) {
      const th = (j / segs) * Math.PI * 2;
      const ct = Math.cos(th), st = Math.sin(th);
      const lp = [cp * ct * rx, sp * ry, cp * st * rz];
      const ln = v3Norm([cp * ct / rx, sp / ry, cp * st / rz]);
      mb.addVertex(v3Add(center, qRotVec(rotQ, lp)), qRotVec(rotQ, ln), col);
    }
  }
  const stride = segs + 1;
  for (let i = 0; i < stacks; i++) {
    for (let j = 0; j < segs; j++) {
      const a = start + i * stride + j;
      const b = a + 1;
      const c = start + (i + 1) * stride + j + 1;
      const d = start + (i + 1) * stride + j;
      // Note: theta goes +X -> +Z, phi goes -Y -> +Y. cross(dTh, dPhi) = cross(+Z, +Y) = -X (inward), so reverse winding:
      mb.addQuad(a, d, c, b);
    }
  }
}

// Curved flowing ribbon with thickness (for scarf tails & obi sash ribbons)
function addFlowRibbon(mb, spinePts, widths, thick, colorTop, colorEdge) {
  const n = spinePts.length;
  if (n < 2) return;
  const rings = [];
  for (let i = 0; i < n; i++) {
    const p = spinePts[i];
    const tangent = i === 0
      ? v3Norm(v3Sub(spinePts[1], spinePts[0]))
      : i === n - 1
      ? v3Norm(v3Sub(spinePts[n - 1], spinePts[n - 2]))
      : v3Norm(v3Sub(spinePts[i + 1], spinePts[i - 1]));
    const right = v3Norm(v3Cross([0, 1, 0], tangent));
    const rVec = v3Len(right) > 1e-4 ? right : [1, 0, 0];
    const up = v3Norm(v3Cross(tangent, rVec));
    const hw = widths[i] * 0.5;
    const ht = thick * 0.5;
    rings.push({
      tl: v3Add(v3Add(p, v3Scale(rVec, -hw)), v3Scale(up, ht)),
      tr: v3Add(v3Add(p, v3Scale(rVec,  hw)), v3Scale(up, ht)),
      br: v3Add(v3Add(p, v3Scale(rVec,  hw)), v3Scale(up, -ht)),
      bl: v3Add(v3Add(p, v3Scale(rVec, -hw)), v3Scale(up, -ht)),
    });
  }
  for (let i = 0; i < n - 1; i++) {
    const a = rings[i], b = rings[i + 1];
    const t = i / (n - 1);
    const cTop = tintColor(colorTop, 1.05 - 0.14 * t);
    const cBot = tintColor(colorEdge, 0.85 - 0.1 * t);
    // Top face (+up, outward CCW)
    mb.addFlatQuad(a.tl, b.tl, b.tr, a.tr, cTop);
    // Bottom face (-up, outward CCW)
    mb.addFlatQuad(a.br, b.br, b.bl, a.bl, cBot);
    // Right edge (+right, outward CCW)
    mb.addFlatQuad(a.tr, b.tr, b.br, a.br, colorEdge);
    // Left edge (-right, outward CCW)
    mb.addFlatQuad(a.bl, b.bl, b.tl, a.tl, colorEdge);
  }
  // End caps (outward CCW)
  const first = rings[0];
  mb.addFlatQuad(first.tl, first.tr, first.br, first.bl, colorEdge);
  const last = rings[n - 1];
  mb.addFlatQuad(last.bl, last.br, last.tr, last.tl, colorEdge);
}

// ============================================================================
// Stylized Kunoichi Ninja + Katana Mesh Generator
// ============================================================================

export const KATANA_TIP_LOCAL = [0, 0.032, 0.96];

export function buildNinjaPartsMeshData(rig) {
  // Signature palette from design spec
  const SUIT_DARK  = hexToRgb('#1d2233'); // Dark indigo/charcoal shinobi suit
  const SUIT_DEEP  = hexToRgb('#141826'); // Deeper inner fabric / joints
  const CRIMSON    = hexToRgb('#e63956'); // Crimson obi sash & flowing scarf
  const CRIMSON_DK = hexToRgb('#a81f38'); // Darker crimson underside / shadow
  const ARMOR      = hexToRgb('#3a445d'); // Slate armor plates
  const ARMOR_HI   = hexToRgb('#505e7e'); // Highlighted slate edge armor
  const SKIN       = hexToRgb('#f2c9a8'); // Warm skin
  const HAIR       = hexToRgb('#171a28'); // Jet indigo kunoichi ponytail
  const STEEL      = hexToRgb('#e6edf5'); // Brushed steel blade / forehead plate
  const STEEL_EDGE = hexToRgb('#ffffff'); // Razor edge gleam
  const GOLD       = hexToRgb('#eab308'); // Gold tsuba / clasps
  const VISOR_CYAN = hexToRgb('#22e8ff'); // Glowing cyan visor / shinobi eyes
  const WRAP_BAND  = hexToRgb('#272e44'); // Shin & forearm bindings

  const parts = [];
  const pushPart = (boneIdx, mb, roughness, metallic, emissive = 0) => {
    if (mb.idx.length === 0) return;
    parts.push(mb.build({ boneIdx, roughness, metallic, emissive }));
  };

  // --- Bone 0: Hips (pelvis + crimson obi sash + armored tassets + gold clasp) ---
  {
    const cloth = new MeshBuilder();
    addTaperedCapsule(cloth, [0, -0.04, 0], [0, 0.13, 0], 0.125, 0.112, SUIT_DARK, 16, 4, [1.12, 0.86]);
    // Front & back stylized ninja loincloth panels
    addBeveledBox(cloth, [0, -0.10, 0.095], [0.068, 0.115, 0.012], qFromEulerPYR(-10, 0, 0), SUIT_DEEP, 0.004);
    addBeveledBox(cloth, [0, -0.11, -0.095], [0.075, 0.125, 0.012], qFromEulerPYR(12, 0, 0), SUIT_DEEP, 0.004);
    pushPart(0, cloth, 0.72, 0.05, 0);

    // Crimson Obi Sash + trailing side knot
    const obi = new MeshBuilder();
    addTaperedCapsule(obi, [0, 0.05, 0], [0, 0.145, 0], 0.126, 0.118, CRIMSON, 18, 3, [1.16, 0.92]);
    // Obi knot & twin draped tails on left hip
    addEllipsoid(obi, [0.135, 0.085, 0.03], [0.036, 0.032, 0.036], qId(), CRIMSON, 10, 8);
    addFlowRibbon(obi, [
      [0.14, 0.07, 0.03], [0.17, -0.03, 0.01], [0.19, -0.14, -0.03], [0.20, -0.23, -0.06],
    ], [0.042, 0.048, 0.044, 0.018], 0.008, CRIMSON, CRIMSON_DK);
    addFlowRibbon(obi, [
      [0.13, 0.06, 0.05], [0.15, -0.05, 0.06], [0.16, -0.15, 0.04], [0.15, -0.21, 0.02],
    ], [0.036, 0.040, 0.035, 0.014], 0.007, CRIMSON, CRIMSON_DK);
    pushPart(0, obi, 0.56, 0.05, 0);

    // Armored hip tassets + gold buckle
    const armor = new MeshBuilder();
    addBeveledBox(armor, [0.135, -0.03, 0.0], [0.016, 0.082, 0.068], qFromEulerPYR(0, 0, -16), ARMOR, 0.006);
    addBeveledBox(armor, [-0.135, -0.03, 0.0], [0.016, 0.082, 0.068], qFromEulerPYR(0, 0, 16), ARMOR, 0.006);
    pushPart(0, armor, 0.34, 0.76, 0);

    const gold = new MeshBuilder();
    addBeveledBox(gold, [0, 0.095, 0.112], [0.034, 0.024, 0.012], qId(), GOLD, 0.004);
    pushPart(0, gold, 0.24, 0.92, 0);
  }

  // --- Bone 1: Spine (athletic waist taper + sash wrap + back scabbard clasp) ---
  {
    const mb = new MeshBuilder();
    addTaperedCapsule(mb, [0, -0.02, 0], [0, 0.18, 0], 0.104, 0.122, SUIT_DARK, 16, 4, [1.10, 0.84]);
    // Diagonal leather sword harness strap
    addBeveledBox(mb, [0, 0.08, -0.095], [0.024, 0.14, 0.012], qFromEulerPYR(0, 0, -28), SUIT_DEEP, 0.003);
    addBeveledBox(mb, [0, 0.08, 0.095], [0.022, 0.13, 0.010], qFromEulerPYR(0, 0, 28), CRIMSON, 0.003);
    pushPart(1, mb, 0.70, 0.06, 0);
  }

  // --- Bone 2: Chest (sculpted torso + slate breastplate + crossed shinobi collar) ---
  {
    const cloth = new MeshBuilder();
    addTaperedCapsule(cloth, [0, -0.01, 0], [0, 0.16, 0], 0.122, 0.132, SUIT_DARK, 16, 4, [1.20, 0.85]);
    // Broadened shoulder yoke
    addTaperedCapsule(cloth, [-0.155, 0.12, 0], [0.155, 0.12, 0], 0.056, 0.056, SUIT_DEEP, 12, 3, [1.0, 0.92]);
    // Crimson crossed chest trim
    addBeveledBox(cloth, [0.045, 0.09, 0.098], [0.020, 0.088, 0.012], qFromEulerPYR(-10, -8, -26), CRIMSON, 0.004);
    addBeveledBox(cloth, [-0.045, 0.09, 0.098], [0.020, 0.088, 0.012], qFromEulerPYR(-10, 8, 26), CRIMSON, 0.004);
    pushPart(2, cloth, 0.68, 0.05, 0);

    // Slate armored chest cuirass + back plate
    const armor = new MeshBuilder();
    addBeveledBox(armor, [0, 0.082, 0.082], [0.112, 0.072, 0.044], qFromEulerPYR(-6, 0, 0), ARMOR, 0.012);
    addBeveledBox(armor, [0, 0.088, -0.078], [0.105, 0.078, 0.036], qFromEulerPYR(6, 0, 0), ARMOR, 0.010);
    // Upper collar armor plates
    addBeveledBox(armor, [0.09, 0.148, 0.015], [0.048, 0.018, 0.062], qFromEulerPYR(0, 0, -14), ARMOR_HI, 0.005);
    addBeveledBox(armor, [-0.09, 0.148, 0.015], [0.048, 0.018, 0.062], qFromEulerPYR(0, 0, 14), ARMOR_HI, 0.005);
    pushPart(2, armor, 0.32, 0.80, 0);

    // Glowing cyan chest emblem core (subtle cyberpunk-kunoichi accent)
    const glow = new MeshBuilder();
    addBeveledBox(glow, [0, 0.085, 0.125], [0.020, 0.020, 0.006], qFromEulerPYR(0, 0, 45), VISOR_CYAN, 0.002);
    pushPart(2, glow, 0.18, 0.1, 1.3);
  }

  // --- Bone 3: Neck (neck + tall crimson ninja scarf collar wrap) ---
  {
    const neckMb = new MeshBuilder();
    addTaperedCapsule(neckMb, [0, -0.01, 0], [0, 0.08, 0.005], 0.052, 0.046, SKIN, 12, 3);
    pushPart(3, neckMb, 0.62, 0.02, 0);

    const collar = new MeshBuilder();
    addTaperedCapsule(collar, [0, -0.015, -0.005], [0, 0.052, 0.0], 0.082, 0.076, CRIMSON, 16, 3, [1.08, 1.05]);
    // Thick scarf knot at back of neck
    addEllipsoid(collar, [0, 0.018, -0.082], [0.042, 0.032, 0.034], qId(), CRIMSON, 10, 8);
    pushPart(3, collar, 0.56, 0.04, 0.04);
  }

  // --- Bone 4: Head (stylized anime kunoichi head, face mask, high ponytail, forehead plate & glowing cyan visor/eyes) ---
  {
    // Warm skin face upper section
    const skin = new MeshBuilder();
    addEllipsoid(skin, [0, 0.082, 0.012], [0.084, 0.098, 0.088], qId(), SKIN, 18, 12);
    pushPart(4, skin, 0.58, 0.02, 0);

    // Shinobi lower face mask + dark hood/hair + sleek high ponytail
    const cowl = new MeshBuilder();
    // Lower face shinobi mask
    addEllipsoid(cowl, [0, 0.046, 0.022], [0.086, 0.056, 0.086], qFromEulerPYR(6, 0, 0), SUIT_DARK, 16, 10);
    // Hair crown / ninja hood cap
    addEllipsoid(cowl, [0, 0.118, -0.008], [0.092, 0.078, 0.096], qFromEulerPYR(-10, 0, 0), HAIR, 16, 10);
    // Sharp anime side bangs framing face
    addBeveledBox(cowl, [0.076, 0.074, 0.052], [0.016, 0.052, 0.024], qFromEulerPYR(8, 20, -10), HAIR, 0.005);
    addBeveledBox(cowl, [-0.076, 0.074, 0.052], [0.016, 0.052, 0.024], qFromEulerPYR(8, -20, 10), HAIR, 0.005);
    // High swept kunoichi ponytail
    addTaperedCapsule(cowl, [0, 0.155, -0.075], [0, 0.195, -0.155], 0.044, 0.036, HAIR, 12, 3);
    addTaperedCapsule(cowl, [0, 0.190, -0.150], [0, 0.075, -0.225], 0.038, 0.012, HAIR, 12, 3);
    // Crimson hair tie + headband wrap
    addTaperedCapsule(cowl, [0, 0.122, -0.002], [0, 0.146, 0.004], 0.093, 0.091, CRIMSON, 18, 2, [1.0, 1.04]);
    addEllipsoid(cowl, [0, 0.152, -0.078], [0.046, 0.024, 0.026], qFromEulerPYR(-28, 0, 0), CRIMSON, 10, 6);
    pushPart(4, cowl, 0.62, 0.06, 0);

    // Brushed steel forehead protector plate
    const plate = new MeshBuilder();
    addBeveledBox(plate, [0, 0.134, 0.094], [0.054, 0.020, 0.010], qFromEulerPYR(-6, 0, 0), STEEL, 0.004);
    pushPart(4, plate, 0.22, 0.90, 0);

    // Glowing cyan visor / fierce kunoichi eyes
    const visor = new MeshBuilder();
    // Sleek angled twin glowing eyes + cyber-shinobi visor accent
    addBeveledBox(visor, [0.032, 0.094, 0.092], [0.022, 0.009, 0.008], qFromEulerPYR(0, 14, -8), VISOR_CYAN, 0.003);
    addBeveledBox(visor, [-0.032, 0.094, 0.092], [0.022, 0.009, 0.008], qFromEulerPYR(0, -14, 8), VISOR_CYAN, 0.003);
    pushPart(4, visor, 0.12, 0.15, 1.85);
  }

  // --- Bone 5: Scarf1 (upper twin crimson scarf tails streaming from neck) ---
  {
    const mb = new MeshBuilder();
    // Primary longer left tail
    addFlowRibbon(mb, [
      [0.015, 0.00, 0.00],
      [0.035, -0.035, -0.08],
      [0.045, -0.09, -0.16],
      [0.038, -0.14, -0.23],
    ], [0.056, 0.064, 0.068, 0.062], 0.009, CRIMSON, CRIMSON_DK);
    // Secondary shorter right tail
    addFlowRibbon(mb, [
      [-0.015, 0.00, 0.00],
      [-0.042, -0.045, -0.075],
      [-0.058, -0.105, -0.15],
      [-0.052, -0.155, -0.22],
    ], [0.046, 0.054, 0.056, 0.050], 0.008, CRIMSON, CRIMSON_DK);
    pushPart(5, mb, 0.54, 0.04, 0.08);
  }

  // --- Bone 6: Scarf2 (trailing lower twin scarf tips with sharp V-notched ends) ---
  {
    const mb = new MeshBuilder();
    addFlowRibbon(mb, [
      [0.038, 0.00, 0.00],
      [0.048, -0.05, -0.10],
      [0.062, -0.11, -0.20],
      [0.055, -0.16, -0.30],
    ], [0.062, 0.066, 0.054, 0.010], 0.008, CRIMSON, CRIMSON_DK);
    addFlowRibbon(mb, [
      [-0.052, -0.01, 0.01],
      [-0.068, -0.06, -0.09],
      [-0.076, -0.12, -0.18],
      [-0.064, -0.15, -0.25],
    ], [0.050, 0.052, 0.040, 0.008], 0.007, CRIMSON, CRIMSON_DK);
    pushPart(6, mb, 0.54, 0.04, 0.08);
  }

  // --- Arms (Bones 7/8/9 Left, 10/11/12 Right) ---
  for (const side of [1, -1]) {
    const upperIdx = side > 0 ? 7 : 10;
    const lowerIdx = side > 0 ? 8 : 11;
    const handIdx  = side > 0 ? 9 : 12;

    const lowerOff = rig.bones[lowerIdx].restLocalP;
    const handOff  = rig.bones[handIdx].restLocalP;

    // Upper Arm: fitted sleeve + dramatic bevelled ninja shoulder pauldron (sode)
    {
      const cloth = new MeshBuilder();
      addTaperedCapsule(cloth, [0, 0, 0], lowerOff, 0.046, 0.038, SUIT_DARK, 12, 3);
      // Crimson bicep tie
      const midU = v3Scale(lowerOff, 0.55);
      const midU2 = v3Scale(lowerOff, 0.72);
      addTaperedCapsule(cloth, midU, midU2, 0.043, 0.041, CRIMSON, 12, 2);
      pushPart(upperIdx, cloth, 0.70, 0.05, 0);

      const armor = new MeshBuilder();
      // Angular layered shoulder guard
      const pQ = qFromEulerPYR(0, 0, side * -26);
      addBeveledBox(armor, [side * 0.032, 0.018, 0], [0.052, 0.022, 0.058], pQ, ARMOR, 0.006);
      addBeveledBox(armor, [side * 0.052, -0.024, 0], [0.042, 0.018, 0.050], qFromEulerPYR(0, 0, side * -42), ARMOR_HI, 0.005);
      pushPart(upperIdx, armor, 0.30, 0.82, 0);
    }

    // Lower Arm: tapered forearm + armored shinobi kote bracer + crimson laces
    {
      const cloth = new MeshBuilder();
      addTaperedCapsule(cloth, [0, 0, 0], handOff, 0.038, 0.028, WRAP_BAND, 12, 3);
      // Crimson wrist band
      addTaperedCapsule(cloth, v3Scale(handOff, 0.76), v3Scale(handOff, 0.94), 0.034, 0.031, CRIMSON, 12, 2);
      pushPart(lowerIdx, cloth, 0.68, 0.06, 0);

      const armor = new MeshBuilder();
      const midF = v3Scale(handOff, 0.52);
      const fDir = v3Norm(handOff);
      const fQ = qFromAxisAngle([0, 0, 1], side * 0.22);
      // Outer armored bracer guard
      addBeveledBox(armor, v3Add(midF, [side * 0.022, 0, -0.006]), [0.014, 0.088, 0.034], fQ, ARMOR, 0.005);
      // Subtle cyan tech accent strip on bracer
      pushPart(lowerIdx, armor, 0.30, 0.82, 0);
      void fDir;
    }

    // Hand: fingerless shinobi glove + armored knuckle plate + skin fingers
    {
      const glove = new MeshBuilder();
      addBeveledBox(glove, [side * 0.008, -0.038, 0.006], [0.020, 0.036, 0.032], qId(), SUIT_DEEP, 0.006);
      pushPart(handIdx, glove, 0.65, 0.08, 0);

      const plate = new MeshBuilder();
      addBeveledBox(plate, [side * 0.024, -0.038, 0.008], [0.008, 0.024, 0.026], qId(), ARMOR_HI, 0.003);
      pushPart(handIdx, plate, 0.28, 0.84, 0);

      const skin = new MeshBuilder();
      addTaperedCapsule(skin, [side * 0.006, -0.068, 0.010], [side * 0.002, -0.105, 0.018], 0.018, 0.012, SKIN, 10, 2, [0.75, 1.25]);
      // Thumb
      addTaperedCapsule(skin, [side * -0.012, -0.036, 0.026], [side * -0.016, -0.066, 0.044], 0.011, 0.008, SKIN, 8, 2);
      pushPart(handIdx, skin, 0.58, 0.02, 0);
    }
  }

  // --- Legs (Bones 13/14/15 Left, 16/17/18 Right) ---
  for (const side of [1, -1]) {
    const thighIdx = side > 0 ? 13 : 16;
    const shinIdx  = side > 0 ? 14 : 17;
    const footIdx  = side > 0 ? 15 : 18;

    const shinOff = rig.bones[shinIdx].restLocalP;
    const footOff = rig.bones[footIdx].restLocalP;

    // Upper Leg: athletic shinobi thigh + kunai holster strap on right thigh
    {
      const cloth = new MeshBuilder();
      addTaperedCapsule(cloth, [0, 0.01, 0], shinOff, 0.078, 0.055, SUIT_DARK, 14, 3, [0.95, 1.05]);
      // Crimson leg strap band
      addTaperedCapsule(cloth, v3Scale(shinOff, 0.36), v3Scale(shinOff, 0.48), 0.072, 0.069, CRIMSON, 14, 2);
      pushPart(thighIdx, cloth, 0.72, 0.05, 0);

      // Thigh armor plate + kunai pouch on right leg
      const armor = new MeshBuilder();
      const midT = v3Scale(shinOff, 0.44);
      addBeveledBox(armor, v3Add(midT, [side * 0.058, 0, 0.008]), [0.014, 0.068, 0.042], qId(), ARMOR, 0.005);
      // Knee guard cap
      addBeveledBox(armor, v3Add(shinOff, [0, 0.012, 0.052]), [0.036, 0.038, 0.020], qFromEulerPYR(-10, 0, 0), ARMOR_HI, 0.006);
      pushPart(thighIdx, armor, 0.32, 0.80, 0);
    }

    // Lower Leg: wrapped shin (kyahan) + armored greave
    {
      const cloth = new MeshBuilder();
      addTaperedCapsule(cloth, [0, 0, 0], footOff, 0.055, 0.038, WRAP_BAND, 14, 3, [0.94, 1.04]);
      // Twin crimson calf tie straps
      addTaperedCapsule(cloth, v3Scale(footOff, 0.24), v3Scale(footOff, 0.33), 0.055, 0.052, CRIMSON, 14, 2);
      addTaperedCapsule(cloth, v3Scale(footOff, 0.68), v3Scale(footOff, 0.77), 0.046, 0.044, CRIMSON, 14, 2);
      pushPart(shinIdx, cloth, 0.68, 0.06, 0);

      const armor = new MeshBuilder();
      const midS = v3Scale(footOff, 0.50);
      addBeveledBox(armor, v3Add(midS, [0, 0, 0.044]), [0.034, 0.135, 0.018], qFromEulerPYR(4, 0, 0), ARMOR, 0.006);
      pushPart(shinIdx, armor, 0.30, 0.82, 0);
    }

    // Foot: tabi ninja boot resting FLUSH on y = 0.0 (ankle bone is at y = 0.06, so sole bottom is at local y = -0.06!)
    {
      const boot = new MeshBuilder();
      // Main ankle-to-instep block (bottom at y = -0.058)
      addBeveledBox(boot, [0, -0.025, 0.022], [0.042, 0.033, 0.078], qId(), SUIT_DEEP, 0.008);
      // Forward split-toe tabi toe box (bottom at y = -0.058)
      addBeveledBox(boot, [side * 0.018, -0.036, 0.116], [0.018, 0.022, 0.038], qId(), SUIT_DARK, 0.006);
      addBeveledBox(boot, [side * -0.016, -0.036, 0.114], [0.020, 0.022, 0.036], qId(), SUIT_DARK, 0.006);
      // Flat rubberized sole touching exact y = -0.060 (world y = 0.000!)
      addBeveledBox(boot, [0, -0.054, 0.046], [0.044, 0.006, 0.106], qId(), [0.07, 0.08, 0.11], 0.002);
      // Crimson ankle wrap
      addTaperedCapsule(boot, [0, 0.015, 0], [0, -0.010, 0.004], 0.044, 0.046, CRIMSON, 12, 2);
      pushPart(footIdx, boot, 0.64, 0.08, 0);

      const toeArmor = new MeshBuilder();
      addBeveledBox(toeArmor, [0, -0.018, 0.072], [0.036, 0.014, 0.032], qFromEulerPYR(22, 0, 0), ARMOR_HI, 0.004);
      pushPart(footIdx, toeArmor, 0.30, 0.80, 0);
    }
  }

  // --- Detailed Katana Sword (origin at grip center, curved blade extending to KATANA_TIP_LOCAL [0, 0.032, 0.96]) ---
  const katanaMb = new MeshBuilder();
  {
    const HILT_DARK = hexToRgb('#161a28');
    // Kashira (gold pommel cap)
    addBeveledBox(katanaMb, [0, 0, -0.225], [0.016, 0.020, 0.012], qId(), GOLD, 0.003);
    // Tsuka (wrapped dark hilt with crimson diamond ito accents)
    addTaperedCapsule(katanaMb, [0, 0, -0.215], [0, 0, 0.055], 0.015, 0.017, HILT_DARK, 12, 2, [0.82, 1.18]);
    for (let i = 0; i < 7; i++) {
      const z = -0.185 + i * 0.035;
      addBeveledBox(katanaMb, [0, 0, z], [0.015, 0.010, 0.009], qFromEulerPYR(45, 0, 0), CRIMSON, 0.002);
    }
    // Tsuba (ornate bevelled octagonal gold handguard)
    addBeveledBox(katanaMb, [0, 0, 0.064], [0.038, 0.044, 0.006], qId(), GOLD, 0.008);
    addBeveledBox(katanaMb, [0, 0, 0.064], [0.034, 0.038, 0.007], qFromEulerPYR(0, 0, 45), GOLD, 0.006);
    // Habaki (gold blade collar)
    addBeveledBox(katanaMb, [0, 0.001, 0.084], [0.009, 0.018, 0.016], qId(), GOLD, 0.002);

    // Curved gleaming steel katana blade (z = 0.095 -> 0.96, sori curve up to +0.032 in Y)
    const segs = 16;
    const zStart = 0.095;
    const zTipStart = 0.87;
    const zEnd = KATANA_TIP_LOCAL[2]; // 0.96
    const maxSori = KATANA_TIP_LOCAL[1]; // 0.032

    const bladeRings = [];
    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const z = zStart + (zTipStart - zStart) * t;
      const yCurve = maxSori * (t * t) * 0.86;
      const halfH = 0.0175 * (1 - 0.16 * t); // tapers slightly toward kissaki
      const halfW = 0.0046 * (1 - 0.25 * t);
      bladeRings.push({
        spine: [0, yCurve - halfH, z],        // Mune (blunt back edge, slightly lower)
        left:  [halfW, yCurve - halfH * 0.2, z],
        right: [-halfW, yCurve - halfH * 0.2, z],
        edge:  [0, yCurve + halfH, z],        // Ha (gleaming sharp cutting edge, curving up!)
      });
    }

    const bladeSideCol = tintColor(STEEL, 0.94);
    const bladeBevelCol = STEEL_EDGE;
    const spineCol = tintColor(STEEL, 0.78);

    for (let i = 0; i < segs; i++) {
      const a = bladeRings[i], b = bladeRings[i + 1];
      // Upper sharp bevels (edge -> side)
      katanaMb.addFlatQuad(a.edge, b.edge, b.left, a.left, bladeBevelCol);
      katanaMb.addFlatQuad(a.right, b.right, b.edge, a.edge, bladeBevelCol);
      // Lower fuller / flat sides (side -> spine)
      katanaMb.addFlatQuad(a.left, b.left, b.spine, a.spine, bladeSideCol);
      katanaMb.addFlatQuad(a.spine, b.spine, b.right, a.right, spineCol);
    }

    // Kissaki (razor-sharp angled katana tip to exact KATANA_TIP_LOCAL)
    const last = bladeRings[segs];
    const tip = [...KATANA_TIP_LOCAL];
    katanaMb.addFlatTri(last.edge, tip, last.left, bladeBevelCol);
    katanaMb.addFlatTri(last.right, tip, last.edge, bladeBevelCol);
    katanaMb.addFlatTri(last.left, tip, last.spine, bladeSideCol);
    katanaMb.addFlatTri(last.spine, tip, last.right, spineCol);
  }

  const katana = katanaMb.build({
    roughness: 0.20,
    metallic: 0.88,
    emissive: 0.06,
  });

  return { parts, katana };
}

// ============================================================================
// 19-Bone Stylized Ninja Rig Factory
// ============================================================================

export function createNinjaRig() {
  // Character faces +Z, up +Y, character Left is +X, character Right is -X.
  // Hips at y = 0.92, shoulder width = 0.36 m, arm length = 0.56 m (0.28 + 0.28),
  // leg length = 0.86 m (0.43 + 0.43), foot ankle at y = 0.06 with boot sole resting on y = 0.0.
  const defs = [
    { name: 'hips',          parent: -1, p: [ 0.000,  0.920,  0.000], length: 0.14 },
    { name: 'spine',         parent:  0, p: [ 0.000,  0.140,  0.000], length: 0.18 },
    { name: 'chest',         parent:  1, p: [ 0.000,  0.180,  0.000], length: 0.16 },
    { name: 'neck',          parent:  2, p: [ 0.000,  0.160,  0.000], length: 0.08 },
    { name: 'head',          parent:  3, p: [ 0.000,  0.080,  0.008], length: 0.17 },
    { name: 'scarf1',        parent:  3, p: [ 0.000,  0.015, -0.085], length: 0.26 },
    { name: 'scarf2',        parent:  5, p: [ 0.000, -0.140, -0.220], length: 0.32 },
    // Left arm (+X): shoulder width 0.36 m (+0.18 / -0.18), upper 0.28 m, lower 0.28 m = 0.56 m
    { name: 'leftUpperArm',  parent:  2, p: [ 0.180,  0.120,  0.000], length: 0.28 },
    { name: 'leftLowerArm',  parent:  7, p: [ 0.105, -0.258, -0.024], length: 0.28 },
    { name: 'leftHand',      parent:  8, p: [ 0.058, -0.273,  0.024], length: 0.11 },
    // Right arm (-X)
    { name: 'rightUpperArm', parent:  2, p: [-0.180,  0.120,  0.000], length: 0.28 },
    { name: 'rightLowerArm', parent: 10, p: [-0.105, -0.258, -0.024], length: 0.28 },
    { name: 'rightHand',     parent: 11, p: [-0.058, -0.273,  0.024], length: 0.11 },
    // Left leg (+X): upper 0.43 m, lower 0.43 m = 0.86 m; ankle at y = 0.06 -> boot sole at y = 0.0
    { name: 'leftUpperLeg',  parent:  0, p: [ 0.100,  0.000,  0.000], length: 0.43 },
    { name: 'leftLowerLeg',  parent: 13, p: [ 0.000, -0.430,  0.012], length: 0.43 },
    { name: 'leftFoot',      parent: 14, p: [ 0.000, -0.430, -0.012], length: 0.16 },
    // Right leg (-X)
    { name: 'rightUpperLeg', parent:  0, p: [-0.100,  0.000,  0.000], length: 0.43 },
    { name: 'rightLowerLeg', parent: 16, p: [ 0.000, -0.430,  0.012], length: 0.43 },
    { name: 'rightFoot',     parent: 17, p: [ 0.000, -0.430, -0.012], length: 0.16 },
  ];

  const bones = [];
  const boneIndex = {};

  for (let i = 0; i < defs.length; i++) {
    const d = defs[i];
    const restLocalP = [d.p[0], d.p[1], d.p[2]];
    const restLocalQ = [0, 0, 0, 1];
    let restWorldP, restWorldQ;
    if (d.parent < 0) {
      restWorldP = [...restLocalP];
      restWorldQ = [...restLocalQ];
    } else {
      const pBone = bones[d.parent];
      restWorldP = v3Add(pBone.restWorldP, qRotVec(pBone.restWorldQ, restLocalP));
      restWorldQ = qNorm(qMul(pBone.restWorldQ, restLocalQ));
    }
    bones.push({
      id: i,
      name: d.name,
      parent: d.parent,
      restLocalP,
      restLocalQ,
      restWorldP,
      restWorldQ,
      length: d.length,
    });
    boneIndex[d.name] = i;
  }

  const limbs = {
    leftArm:  { id: 'leftArm',  label: 'L Hand', upper: 7,  middle: 8,  end: 9,  hint: [ 0.3, -0.2, -1] },
    rightArm: { id: 'rightArm', label: 'R Hand', upper: 10, middle: 11, end: 12, hint: [-0.3, -0.2, -1] },
    leftLeg:  { id: 'leftLeg',  label: 'L Foot', upper: 13, middle: 14, end: 15, hint: [ 0,    0,    1] },
    rightLeg: { id: 'rightLeg', label: 'R Foot', upper: 16, middle: 17, end: 18, hint: [ 0,    0,    1] },
  };

  const rig = {
    bones,
    boneIndex,
    limbs,
    propMesh: null,
    bodyParts: null,
    height: 1.65,
  };

  const meshData = buildNinjaPartsMeshData(rig);
  rig.bodyParts = meshData.parts;
  rig.propMesh = meshData.katana;

  return rig;
}

// ============================================================================
// Multi-Ecosystem Auto-Rig Bone Slot Detector
// Supports: Mixamo, Rigify, Unreal, VRoid, 3ds Max Biped, VRM, Flint
// ============================================================================

const SLOT_TO_BONE_IDX = {
  hips: 0, spine: 1, chest: 2, neck: 3, head: 4, scarf1: 5, scarf2: 6,
  leftUpperArm: 7, leftLowerArm: 8, leftHand: 9,
  rightUpperArm: 10, rightLowerArm: 11, rightHand: 12,
  leftUpperLeg: 13, leftLowerLeg: 14, leftFoot: 15,
  rightUpperLeg: 16, rightLowerLeg: 17, rightFoot: 18,
};

export function detectEcosystemSlot(boneName) {
  const raw = String(boneName || '').trim();
  const low = raw.toLowerCase();

  let ecosystem = 'Standard';
  if (/^mixamorig/i.test(raw)) ecosystem = 'Mixamo';
  else if (/^(def-|org-|mch-|fk-|ik-)/i.test(raw) || /\.(l|r)$/i.test(raw)) ecosystem = 'Rigify';
  else if (/^j_bip_|^normalized_j_bip_/i.test(raw)) ecosystem = 'VRoid';
  else if (/^bip\d+/i.test(raw)) ecosystem = '3ds Max Biped';
  else if (/_(l|r)$|^(pelvis|spine_0\d|upperarm_|lowerarm_|thigh_|calf_)/i.test(raw)) ecosystem = 'Unreal';
  else if (Object.prototype.hasOwnProperty.call(SLOT_TO_BONE_IDX, raw)) ecosystem = 'VRM';

  // Detect side
  let side = '';
  if (/(^|[_\-.\s:])(l|left)([_\-.\s:]|$)/i.test(raw) || /^left/i.test(raw) || /[_\-.]l$/i.test(raw) || /mixamorig\d*:?left/i.test(raw) || /j_bip_l_/i.test(raw)) {
    side = 'left';
  } else if (/(^|[_\-.\s:])(r|right)([_\-.\s:]|$)/i.test(raw) || /^right/i.test(raw) || /[_\-.]r$/i.test(raw) || /mixamorig\d*:?right/i.test(raw) || /j_bip_r_/i.test(raw)) {
    side = 'right';
  }

  // Strip ecosystem prefixes for canonical token matching
  const clean = low
    .replace(/^mixamorig\d*:?/i, '')
    .replace(/^(normalized_)?j_bip_[clr]_/i, '')
    .replace(/^bip\d+[\s_]+([lr][\s_]+)?/i, '')
    .replace(/^(def-|org-|mch-)/i, '')
    .replace(/[._-](l|r)$/i, '')
    .replace(/^(left|right)[_\s-]?/i, '')
    .replace(/[\s_-]+/g, '');

  let slot = null;
  if (/^(hips?|pelvis|root|cog)$/.test(clean)) {
    slot = 'hips';
  } else if (/^(chest|upperchest|spine2|spine02|spine03|spine3|torso|ribcage)$/.test(clean)) {
    slot = 'chest';
  } else if (/^(spine|spine01|spine1|waist|abdomen)$/.test(clean)) {
    slot = 'spine';
  } else if (/^neck/.test(clean)) {
    slot = 'neck';
  } else if (/^head/.test(clean)) {
    slot = 'head';
  } else if (/^scarf1/.test(clean)) {
    slot = 'scarf1';
  } else if (/^scarf2/.test(clean)) {
    slot = 'scarf2';
  } else if (side && /^(upperarm|arm|shoulder|humerus)$/.test(clean)) {
    slot = side + 'UpperArm';
  } else if (side && /^(lowerarm|forearm|elbow|radius)$/.test(clean)) {
    slot = side + 'LowerArm';
  } else if (side && /^(hand|wrist|palm)$/.test(clean)) {
    slot = side + 'Hand';
  } else if (side && /^(upperleg|upleg|thigh|femur|hip)$/.test(clean)) {
    slot = side + 'UpperLeg';
  } else if (side && /^(lowerleg|leg|shin|calf|knee|tibia)$/.test(clean)) {
    slot = side + 'LowerLeg';
  } else if (side && /^(foot|ankle|toebase)$/.test(clean)) {
    slot = side + 'Foot';
  }

  const boneIdx = slot && Object.prototype.hasOwnProperty.call(SLOT_TO_BONE_IDX, slot)
    ? SLOT_TO_BONE_IDX[slot]
    : -1;

  return {
    ecosystem,
    slot,
    boneIdx,
    confidence: slot ? 1.0 : 0.0,
    toString() {
      return slot ? `${ecosystem}:${slot}` : `${ecosystem}:unmapped`;
    },
  };
}
