// Flint Uspace — Architectural Living-Room Stream & Metric Depth/RGB Raycaster
// 100% Pure ES Module, zero external dependencies.
// Right-handed Y-up WebGPU world coordinates [x, y, z] in meters.
// Room dimensions: 6.4m (X: -3.2..3.2) x 5.6m (Z: -2.8..2.8) x 2.8m (Y: 0.0..2.8).

// ============================================================================
// Vector & Matrix Math Helpers (Column-Major Float32Array(16) for WebGPU)
// ============================================================================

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
  if (len < 1e-12) return [0, 0, 0];
  const inv = 1 / len;
  return [a[0] * inv, a[1] * inv, a[2] * inv];
}

export function v3Dist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function m4Identity() {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

export function m4Mul(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    const c4 = col * 4;
    const b0 = b[c4];
    const b1 = b[c4 + 1];
    const b2 = b[c4 + 2];
    const b3 = b[c4 + 3];
    out[c4] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

// WebGPU right-handed perspective projection with clip Z in [0, 1]
export function m4Perspective(fovYRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = far * nf;
  m[11] = -1;
  m[14] = far * near * nf;
  return m;
}

// Right-handed lookAt view matrix (world -> camera view, camera looks down -Z)
export function m4LookAt(eye, target, up) {
  const zAxis = v3Norm(v3Sub(eye, target)); // camera back (+Z)
  const xAxis = v3Norm(v3Cross(up, zAxis)); // camera right (+X)
  const yAxis = v3Cross(zAxis, xAxis);      // camera up (+Y)

  const m = new Float32Array(16);
  m[0] = xAxis[0]; m[4] = xAxis[1]; m[8] = xAxis[2];  m[12] = -v3Dot(xAxis, eye);
  m[1] = yAxis[0]; m[5] = yAxis[1]; m[9] = yAxis[2];  m[13] = -v3Dot(yAxis, eye);
  m[2] = zAxis[0]; m[6] = zAxis[1]; m[10] = zAxis[2]; m[14] = -v3Dot(zAxis, eye);
  m[3] = 0;        m[7] = 0;        m[11] = 0;        m[15] = 1;
  return m;
}

// Fast exact inverse for rigid-body SE(3) matrix [R t; 0 1]
export function m4InvertRigid(m) {
  const out = new Float32Array(16);
  // R^T
  out[0] = m[0]; out[4] = m[1]; out[8] = m[2];
  out[1] = m[4]; out[5] = m[5]; out[9] = m[6];
  out[2] = m[8]; out[6] = m[9]; out[10] = m[10];

  const tx = m[12];
  const ty = m[13];
  const tz = m[14];
  out[12] = -(out[0] * tx + out[4] * ty + out[8] * tz);
  out[13] = -(out[1] * tx + out[5] * ty + out[9] * tz);
  out[14] = -(out[2] * tx + out[6] * ty + out[10] * tz);
  out[15] = 1;
  return out;
}

// Upper-left 3x3 proper rotation of column-major mat4 -> unit quaternion [qx, qy, qz, qw]
export function mat4ToQuat(m) {
  const m00 = m[0], m01 = m[4], m02 = m[8];
  const m10 = m[1], m11 = m[5], m12 = m[9];
  const m20 = m[2], m21 = m[6], m22 = m[10];

  const trace = m00 + m11 + m22;
  let qx, qy, qz, qw;

  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1.0);
    qw = 0.25 / s;
    qx = (m21 - m12) * s;
    qy = (m02 - m20) * s;
    qz = (m10 - m01) * s;
  } else if (m00 > m11 && m00 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m00 - m11 - m22);
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = 2.0 * Math.sqrt(1.0 + m11 - m00 - m22);
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = 2.0 * Math.sqrt(1.0 + m22 - m00 - m11);
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }

  const len = Math.hypot(qx, qy, qz, qw) || 1;
  return [qx / len, qy / len, qz / len, qw / len];
}

// ============================================================================
// Stream Config & Studio Loft Architectural Scene Definition
// ============================================================================

export const STREAM_CONFIG = {
  totalFrames: 24,
  fps: 1.0,
  width: 80,
  height: 60,
  fovYDeg: 58,
  minDepth: 0.35,
  maxDepth: 6.8,
};

const ROOM_HALF_X = 3.2; // 6.4m wide
const ROOM_HALF_Z = 2.8; // 5.6m deep
const ROOM_HEIGHT = 2.8; // 2.8m ceiling

function makeObjectSpec(id, key, name, center, size, color, hex, aliases) {
  const min = [
    center[0] - size[0] * 0.5,
    center[1] - size[1] * 0.5,
    center[2] - size[2] * 0.5,
  ];
  const max = [
    center[0] + size[0] * 0.5,
    center[1] + size[1] * 0.5,
    center[2] + size[2] * 0.5,
  ];
  return { id, key, name, center, size, min, max, color, hex, aliases };
}

export const ROOM_OBJECTS = [
  makeObjectSpec(
    1,
    'sofa',
    'Modern Indigo Sofa',
    [-0.35, 0.41, -1.75],
    [2.20, 0.82, 0.92],
    [0.19, 0.31, 0.56],
    '#304f8f',
    ['sofa', 'couch', 'indigo sofa', 'modern indigo sofa', 'settee']
  ),
  makeObjectSpec(
    2,
    'coffee_table',
    'Walnut Coffee Table',
    [-0.30, 0.22, -0.35],
    [1.15, 0.44, 0.65],
    [0.52, 0.34, 0.20],
    '#855733',
    ['coffee table', 'table', 'walnut coffee table', 'walnut table']
  ),
  makeObjectSpec(
    3,
    'armchair',
    'Terracotta Lounge Chair',
    [1.85, 0.43, 0.42],
    [0.84, 0.86, 0.84],
    [0.78, 0.37, 0.23],
    '#c75e3b',
    ['armchair', 'chair', 'lounge chair', 'terracotta', 'terracotta lounge chair']
  ),
  makeObjectSpec(
    4,
    'bookshelf',
    'Tall Birch Bookshelf',
    [-2.25, 0.96, 1.25],
    [1.30, 1.92, 0.38],
    [0.84, 0.72, 0.54],
    '#d6b88a',
    ['bookshelf', 'bookcase', 'shelf', 'birch bookshelf', 'tall birch bookshelf']
  ),
  makeObjectSpec(
    5,
    'lamp',
    'Brass Arc Floor Lamp',
    [-2.45, 0.86, 0.05],
    [0.46, 1.72, 0.46],
    [0.86, 0.69, 0.31],
    '#dbb04f',
    ['lamp', 'floor lamp', 'brass lamp', 'arc lamp', 'brass arc floor lamp', 'light']
  ),
  makeObjectSpec(
    6,
    'console',
    'Media Console & Display',
    [2.05, 0.28, 1.65],
    [1.60, 0.56, 0.44],
    [0.16, 0.78, 0.86],
    '#29c7db',
    ['console', 'media console', 'credenza', 'display', 'tv', 'art frame', 'media console & display']
  ),
];

// Material pattern IDs for crisp procedural surface texturing
const MAT_PLAIN = 0;
const MAT_FABRIC_INDIGO = 1;
const MAT_WOOD_WALNUT = 2;
const MAT_FABRIC_TERRA = 3;
const MAT_WOOD_BIRCH = 4;
const MAT_BOOKS = 5;
const MAT_BRASS = 6;
const MAT_LAMP_SHADE = 7;
const MAT_CHARCOAL_FLUTED = 8;
const MAT_CYAN_DISPLAY = 9;
const MAT_RUG = 10;
const MAT_PILLOW_OCHRE = 11;
const MAT_PILLOW_CREAM = 12;
const MAT_STEEL = 13;
const MAT_MARBLE = 14;

function buildCompoundGeometry() {
  // Each object group has an outer AABB for fast ray rejection + detailed sub-parts.
  // Part format: [minX, minY, minZ, maxX, maxY, maxZ, r, g, b, matId, emissive]
  const groups = [];

  function addGroup(obj, parts) {
    groups.push({
      objId: obj.id,
      minX: obj.min[0], minY: obj.min[1], minZ: obj.min[2],
      maxX: obj.max[0], maxY: obj.max[1], maxZ: obj.max[2],
      parts,
    });
  }

  // 1. Modern Indigo Sofa [-1.45..0.75, 0..0.82, -2.21..-1.29]
  {
    const o = ROOM_OBJECTS[0];
    const [x0, , z0] = o.min;
    const [x1, , z1] = o.max;
    const parts = [
      // Tapered walnut plinth legs
      [x0 + 0.08, 0.00, z0 + 0.08, x0 + 0.16, 0.11, z0 + 0.16, 0.26, 0.17, 0.11, MAT_WOOD_WALNUT, 0],
      [x1 - 0.16, 0.00, z0 + 0.08, x1 - 0.08, 0.11, z0 + 0.16, 0.26, 0.17, 0.11, MAT_WOOD_WALNUT, 0],
      [x0 + 0.08, 0.00, z1 - 0.16, x0 + 0.16, 0.11, z1 - 0.08, 0.26, 0.17, 0.11, MAT_WOOD_WALNUT, 0],
      [x1 - 0.16, 0.00, z1 - 0.16, x1 - 0.08, 0.11, z1 - 0.08, 0.26, 0.17, 0.11, MAT_WOOD_WALNUT, 0],
      // Lower walnut rail
      [x0 + 0.04, 0.11, z0 + 0.04, x1 - 0.04, 0.17, z1 - 0.04, 0.30, 0.20, 0.13, MAT_WOOD_WALNUT, 0],
      // Deep indigo seat deck
      [x0, 0.17, z0, x1, 0.31, z1, 0.13, 0.21, 0.40, MAT_FABRIC_INDIGO, 0],
      // Three plush seat cushions
      [x0 + 0.18, 0.31, z0 + 0.24, x0 + 0.78, 0.44, z1, 0.17, 0.27, 0.50, MAT_FABRIC_INDIGO, 0],
      [x0 + 0.80, 0.31, z0 + 0.24, x0 + 1.40, 0.44, z1, 0.18, 0.28, 0.52, MAT_FABRIC_INDIGO, 0],
      [x0 + 1.42, 0.31, z0 + 0.24, x1 - 0.18, 0.44, z1, 0.17, 0.27, 0.50, MAT_FABRIC_INDIGO, 0],
      // Backrest frame & upper cushions
      [x0, 0.31, z0, x1, 0.82, z0 + 0.24, 0.14, 0.23, 0.43, MAT_FABRIC_INDIGO, 0],
      [x0 + 0.18, 0.44, z0 + 0.22, x0 + 0.78, 0.79, z0 + 0.34, 0.19, 0.30, 0.54, MAT_FABRIC_INDIGO, 0],
      [x0 + 0.80, 0.44, z0 + 0.22, x0 + 1.40, 0.79, z0 + 0.34, 0.19, 0.31, 0.55, MAT_FABRIC_INDIGO, 0],
      [x0 + 1.42, 0.44, z0 + 0.22, x1 - 0.18, 0.79, z0 + 0.34, 0.19, 0.30, 0.54, MAT_FABRIC_INDIGO, 0],
      // Left & right track armrests
      [x0, 0.31, z0, x0 + 0.18, 0.64, z1, 0.15, 0.24, 0.45, MAT_FABRIC_INDIGO, 0],
      [x1 - 0.18, 0.31, z0, x1, 0.64, z1, 0.15, 0.24, 0.45, MAT_FABRIC_INDIGO, 0],
      // Warm ochre & cream accent throw cushions
      [x0 + 0.20, 0.44, z0 + 0.33, x0 + 0.50, 0.73, z0 + 0.50, 0.85, 0.60, 0.22, MAT_PILLOW_OCHRE, 0],
      [x1 - 0.50, 0.44, z0 + 0.33, x1 - 0.20, 0.72, z0 + 0.50, 0.90, 0.86, 0.78, MAT_PILLOW_CREAM, 0],
    ];
    addGroup(o, parts);
  }

  // 2. Walnut Coffee Table [-0.875..0.275, 0..0.44, -0.675..-0.025]
  {
    const o = ROOM_OBJECTS[1];
    const [x0, , z0] = o.min;
    const [x1, , z1] = o.max;
    const parts = [
      // 4 dark matte steel legs + perimeter rails
      [x0 + 0.04, 0.00, z0 + 0.04, x0 + 0.08, 0.36, z0 + 0.08, 0.14, 0.15, 0.17, MAT_STEEL, 0],
      [x1 - 0.08, 0.00, z0 + 0.04, x1 - 0.04, 0.36, z0 + 0.08, 0.14, 0.15, 0.17, MAT_STEEL, 0],
      [x0 + 0.04, 0.00, z1 - 0.08, x0 + 0.08, 0.36, z1 - 0.04, 0.14, 0.15, 0.17, MAT_STEEL, 0],
      [x1 - 0.08, 0.00, z1 - 0.08, x1 - 0.04, 0.36, z1 - 0.04, 0.14, 0.15, 0.17, MAT_STEEL, 0],
      // Lower steel cross-bars & walnut shelf
      [x0 + 0.06, 0.12, z0 + 0.06, x1 - 0.06, 0.15, z1 - 0.06, 0.42, 0.27, 0.16, MAT_WOOD_WALNUT, 0],
      // Rich walnut tabletop
      [x0, 0.36, z0, x1, 0.42, z1, 0.52, 0.33, 0.19, MAT_WOOD_WALNUT, 0],
      // Minimalist art book & travertine tray on top (within y <= 0.44)
      [x0 + 0.14, 0.42, z0 + 0.14, x0 + 0.46, 0.44, z0 + 0.40, 0.88, 0.85, 0.80, MAT_PLAIN, 0],
      [x1 - 0.36, 0.42, z1 - 0.34, x1 - 0.14, 0.44, z1 - 0.12, 0.20, 0.46, 0.50, MAT_PLAIN, 0],
    ];
    addGroup(o, parts);
  }

  // 3. Terracotta Lounge Chair [1.43..2.27, 0..0.86, 0.00..0.84]
  {
    const o = ROOM_OBJECTS[2];
    const [x0, , z0] = o.min;
    const [x1, , z1] = o.max;
    const parts = [
      // Walnut legs
      [x0 + 0.07, 0.00, z0 + 0.07, x0 + 0.13, 0.17, z0 + 0.13, 0.30, 0.19, 0.12, MAT_WOOD_WALNUT, 0],
      [x1 - 0.13, 0.00, z0 + 0.07, x1 - 0.07, 0.17, z0 + 0.13, 0.30, 0.19, 0.12, MAT_WOOD_WALNUT, 0],
      [x0 + 0.07, 0.00, z1 - 0.13, x0 + 0.13, 0.17, z1 - 0.07, 0.30, 0.19, 0.12, MAT_WOOD_WALNUT, 0],
      [x1 - 0.13, 0.00, z1 - 0.13, x1 - 0.07, 0.17, z1 - 0.07, 0.30, 0.19, 0.12, MAT_WOOD_WALNUT, 0],
      // Seat base & deep terracotta cushion
      [x0, 0.17, z0, x1, 0.32, z1, 0.68, 0.30, 0.18, MAT_FABRIC_TERRA, 0],
      [x0 + 0.06, 0.32, z0 + 0.12, x1 - 0.14, 0.45, z1 - 0.12, 0.78, 0.36, 0.22, MAT_FABRIC_TERRA, 0],
      // High backrest on +X side (facing inward toward room center -X)
      [x1 - 0.20, 0.32, z0, x1, 0.86, z1, 0.72, 0.32, 0.19, MAT_FABRIC_TERRA, 0],
      [x1 - 0.28, 0.45, z0 + 0.10, x1 - 0.18, 0.82, z1 - 0.10, 0.80, 0.38, 0.24, MAT_FABRIC_TERRA, 0],
      // Sculpted side arms (at z0 and z1)
      [x0 + 0.04, 0.32, z0, x1, 0.62, z0 + 0.13, 0.74, 0.34, 0.20, MAT_FABRIC_TERRA, 0],
      [x0 + 0.04, 0.32, z1 - 0.13, x1, 0.62, z1, 0.74, 0.34, 0.20, MAT_FABRIC_TERRA, 0],
      // Cream lumbar pillow
      [x1 - 0.36, 0.45, z0 + 0.20, x1 - 0.26, 0.68, z1 - 0.20, 0.91, 0.87, 0.80, MAT_PILLOW_CREAM, 0],
    ];
    addGroup(o, parts);
  }

  // 4. Tall Birch Bookshelf [-2.90..-1.60, 0..1.92, 1.06..1.44]
  {
    const o = ROOM_OBJECTS[3];
    const [x0, , z0] = o.min;
    const [x1, , z1] = o.max;
    const parts = [
      // Left, right, center-divider & back birch panels
      [x0, 0.00, z0, x0 + 0.045, 1.92, z1, 0.84, 0.73, 0.56, MAT_WOOD_BIRCH, 0],
      [x1 - 0.045, 0.00, z0, x1, 1.92, z1, 0.84, 0.73, 0.56, MAT_WOOD_BIRCH, 0],
      [x0 + 0.63, 0.06, z0 + 0.02, x0 + 0.665, 1.88, z1 - 0.02, 0.80, 0.69, 0.52, MAT_WOOD_BIRCH, 0],
      [x0, 0.00, z1 - 0.03, x1, 1.92, z1, 0.76, 0.65, 0.49, MAT_WOOD_BIRCH, 0],
      // 6 horizontal birch shelves (base + 4 mid + top)
      [x0, 0.00, z0, x1, 0.06, z1, 0.82, 0.71, 0.54, MAT_WOOD_BIRCH, 0],
      [x0, 0.39, z0, x1, 0.43, z1, 0.85, 0.74, 0.57, MAT_WOOD_BIRCH, 0],
      [x0, 0.76, z0, x1, 0.80, z1, 0.85, 0.74, 0.57, MAT_WOOD_BIRCH, 0],
      [x0, 1.13, z0, x1, 1.17, z1, 0.85, 0.74, 0.57, MAT_WOOD_BIRCH, 0],
      [x0, 1.50, z0, x1, 1.54, z1, 0.85, 0.74, 0.57, MAT_WOOD_BIRCH, 0],
      [x0, 1.875, z0, x1, 1.92, z1, 0.85, 0.74, 0.57, MAT_WOOD_BIRCH, 0],
      // Curated colorful book rows on shelves (facing -Z toward room)
      [x0 + 0.07, 0.06, z0 + 0.05, x0 + 0.58, 0.33, z1 - 0.04, 0.30, 0.46, 0.64, MAT_BOOKS, 0],
      [x0 + 0.70, 0.06, z0 + 0.05, x1 - 0.12, 0.31, z1 - 0.04, 0.72, 0.34, 0.25, MAT_BOOKS, 0],
      [x0 + 0.08, 0.43, z0 + 0.05, x0 + 0.54, 0.70, z1 - 0.04, 0.82, 0.62, 0.26, MAT_BOOKS, 0],
      [x0 + 0.72, 0.43, z0 + 0.06, x1 - 0.08, 0.68, z1 - 0.04, 0.25, 0.52, 0.44, MAT_BOOKS, 0],
      [x0 + 0.09, 0.80, z0 + 0.05, x0 + 0.60, 1.07, z1 - 0.04, 0.68, 0.24, 0.32, MAT_BOOKS, 0],
      [x0 + 0.72, 0.80, z0 + 0.06, x1 - 0.24, 1.04, z1 - 0.04, 0.22, 0.35, 0.58, MAT_BOOKS, 0],
      [x0 + 0.12, 1.17, z0 + 0.05, x0 + 0.56, 1.44, z1 - 0.04, 0.78, 0.48, 0.24, MAT_BOOKS, 0],
      [x0 + 0.70, 1.17, z0 + 0.05, x1 - 0.10, 1.43, z1 - 0.04, 0.38, 0.56, 0.42, MAT_BOOKS, 0],
      [x0 + 0.08, 1.54, z0 + 0.05, x0 + 0.52, 1.81, z1 - 0.04, 0.24, 0.48, 0.66, MAT_BOOKS, 0],
      [x0 + 0.78, 1.54, z0 + 0.08, x1 - 0.18, 1.77, z1 - 0.06, 0.86, 0.82, 0.76, MAT_PLAIN, 0],
    ];
    addGroup(o, parts);
  }

  // 5. Brass Arc Floor Lamp [-2.68..-2.22, 0..1.72, -0.18..0.28]
  {
    const o = ROOM_OBJECTS[4];
    const [cx, , cz] = o.center;
    const [x0, , z0] = o.min;
    const [x1, , z1] = o.max;
    const parts = [
      // Heavy dark marble base plinth
      [cx - 0.18, 0.00, cz - 0.18, cx + 0.18, 0.07, cz + 0.18, 0.16, 0.17, 0.19, MAT_MARBLE, 0],
      [cx - 0.13, 0.07, cz - 0.13, cx + 0.13, 0.11, cz + 0.13, 0.84, 0.68, 0.32, MAT_BRASS, 0],
      // Brushed brass vertical stem (slightly back at x0+0.07)
      [x0 + 0.05, 0.11, cz - 0.035, x0 + 0.12, 1.54, cz + 0.035, 0.86, 0.70, 0.34, MAT_BRASS, 0],
      // Curved-stepped upper brass arc reaching inward (+X)
      [x0 + 0.07, 1.54, cz - 0.035, cx + 0.02, 1.66, cz + 0.035, 0.88, 0.72, 0.36, MAT_BRASS, 0],
      [cx - 0.02, 1.64, cz - 0.035, x1 - 0.10, 1.72, cz + 0.035, 0.90, 0.74, 0.38, MAT_BRASS, 0],
      // Brass cap collar above shade
      [cx - 0.03, 1.60, cz - 0.08, x1 - 0.06, 1.66, cz + 0.08, 0.86, 0.69, 0.32, MAT_BRASS, 0],
      // Warm glowing frosted amber-linen shade
      [cx - 0.10, 1.32, z0 + 0.04, x1, 1.60, z1 - 0.04, 1.00, 0.91, 0.70, MAT_LAMP_SHADE, 0.55],
    ];
    addGroup(o, parts);
  }

  // 6. Media Console & Display [1.25..2.85, 0..0.56, 1.43..1.87]
  {
    const o = ROOM_OBJECTS[5];
    const [x0, , z0] = o.min;
    const [x1, , z1] = o.max;
    const parts = [
      // 4 dark steel hairpin/block legs
      [x0 + 0.08, 0.00, z0 + 0.06, x0 + 0.13, 0.12, z0 + 0.11, 0.13, 0.14, 0.16, MAT_STEEL, 0],
      [x1 - 0.13, 0.00, z0 + 0.06, x1 - 0.08, 0.12, z0 + 0.11, 0.13, 0.14, 0.16, MAT_STEEL, 0],
      [x0 + 0.08, 0.00, z1 - 0.11, x0 + 0.13, 0.12, z1 - 0.06, 0.13, 0.14, 0.16, MAT_STEEL, 0],
      [x1 - 0.13, 0.00, z1 - 0.11, x1 - 0.08, 0.12, z1 - 0.06, 0.13, 0.14, 0.16, MAT_STEEL, 0],
      // Matte fluted charcoal credenza cabinet body (full height flanks + solid core)
      [x0, 0.12, z0 + 0.03, x1, 0.52, z1, 0.19, 0.21, 0.24, MAT_CHARCOAL_FLUTED, 0],
      // Slim matte slate top deck up to 0.56m
      [x0, 0.52, z0 + 0.01, x1, 0.56, z1, 0.26, 0.24, 0.23, MAT_STEEL, 0],
      // Glowing cyan art display frame integrated across front showcase face
      [x0 + 0.16, 0.18, z0, x1 - 0.16, 0.54, z0 + 0.04, 0.10, 0.86, 0.96, MAT_CYAN_DISPLAY, 0.68],
    ];
    addGroup(o, parts);
  }

  // Architectural room extras (objId = 0): area rug + glowing cyan wall art frame above console + skylight beams
  const archParts = [
    // Woven oatmeal area rug under coffee table & sofa front
    [-1.75, 0.00, -1.60, 1.10, 0.015, 0.55, 0.76, 0.72, 0.64, MAT_RUG, 0],
    // Subtle dark steel skylight ceiling beams
    [-1.60, 2.70, -1.30, -1.50, 2.80, 0.90, 0.16, 0.17, 0.20, MAT_STEEL, 0],
    [1.50, 2.70, -1.30, 1.60, 2.80, 0.90, 0.16, 0.17, 0.20, MAT_STEEL, 0],
    [-1.60, 2.70, -1.30, 1.60, 2.80, -1.20, 0.16, 0.17, 0.20, MAT_STEEL, 0],
    [-1.60, 2.70, 0.80, 1.60, 2.80, 0.90, 0.16, 0.17, 0.20, MAT_STEEL, 0],
    // Framed modern gallery canvas on back wall above sofa
    [-1.15, 1.25, -2.795, 0.45, 2.05, -2.75, 0.24, 0.42, 0.58, MAT_CYAN_DISPLAY, 0.10],
  ];

  return { groups, archParts };
}

const SCENE_GEOM = buildCompoundGeometry();

// ============================================================================
// Fast Deterministic PRNG & Ray-Box Intersection
// ============================================================================

function hashFloat(a, b, c) {
  let h = (a * 374761393 + b * 668265263 + c * 2147483647) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h >>> 0) / 4294967296;
}

// Returns hit t > 1e-4 or -1; writes face normal into normOut[0..2]
function intersectAABB(ox, oy, oz, invDx, invDy, invDz, minX, minY, minZ, maxX, maxY, maxZ, tMax, normOut) {
  let tx1 = (minX - ox) * invDx;
  let tx2 = (maxX - ox) * invDx;
  let tmin = tx1 < tx2 ? tx1 : tx2;
  let tmax = tx1 < tx2 ? tx2 : tx1;
  let hitAxis = 0;
  let hitSign = tx1 < tx2 ? -1 : 1;

  let ty1 = (minY - oy) * invDy;
  let ty2 = (maxY - oy) * invDy;
  let tymin = ty1 < ty2 ? ty1 : ty2;
  let tymax = ty1 < ty2 ? ty2 : ty1;
  if (tymin > tmin) {
    tmin = tymin;
    hitAxis = 1;
    hitSign = ty1 < ty2 ? -1 : 1;
  }
  if (tymax < tmax) tmax = tymax;

  if (tmax < tmin || tmin > tMax) return -1;

  let tz1 = (minZ - oz) * invDz;
  let tz2 = (maxZ - oz) * invDz;
  let tzmin = tz1 < tz2 ? tz1 : tz2;
  let tzmax = tz1 < tz2 ? tz2 : tz1;
  if (tzmin > tmin) {
    tmin = tzmin;
    hitAxis = 2;
    hitSign = tz1 < tz2 ? -1 : 1;
  }
  if (tzmax < tmax) tmax = tzmax;

  if (tmax < tmin || tmin <= 1e-4 || tmin >= tMax) return -1;

  if (normOut) {
    normOut[0] = hitAxis === 0 ? hitSign : 0;
    normOut[1] = hitAxis === 1 ? hitSign : 0;
    normOut[2] = hitAxis === 2 ? hitSign : 0;
  }
  return tmin;
}

function intersectAABBTest(ox, oy, oz, invDx, invDy, invDz, minX, minY, minZ, maxX, maxY, maxZ, tMax) {
  const tx1 = (minX - ox) * invDx;
  const tx2 = (maxX - ox) * invDx;
  let tmin = tx1 < tx2 ? tx1 : tx2;
  let tmax = tx1 < tx2 ? tx2 : tx1;

  const ty1 = (minY - oy) * invDy;
  const ty2 = (maxY - oy) * invDy;
  const tymin = ty1 < ty2 ? ty1 : ty2;
  const tymax = ty1 < ty2 ? ty2 : ty1;
  if (tymin > tmin) tmin = tymin;
  if (tymax < tmax) tmax = tymax;
  if (tmax < tmin || tmin > tMax) return false;

  const tz1 = (minZ - oz) * invDz;
  const tz2 = (maxZ - oz) * invDz;
  const tzmin = tz1 < tz2 ? tz1 : tz2;
  const tzmax = tz1 < tz2 ? tz2 : tz1;
  if (tzmin > tmin) tmin = tzmin;
  if (tzmax < tmax) tmax = tzmax;
  return tmax >= tmin && tmax > 1e-4 && tmin < tMax;
}

// ============================================================================
// Procedural Surface Shading (Architectural Loft Quality)
// ============================================================================

const KEY_L = v3Norm([0.28, 0.90, 0.33]);
const FILL_L = v3Norm([-0.62, 0.42, 0.66]);
const LAMP_POS = [-2.40, 1.46, 0.05];
const CONSOLE_GLOW_POS = [2.05, 0.38, 1.40];

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function shadeSurface(px, py, pz, nx, ny, nz, baseR, baseG, baseB, matId, emissive, outRgb) {
  let r = baseR;
  let g = baseG;
  let b = baseB;

  // Procedural material variation
  if (matId === MAT_FABRIC_INDIGO || matId === MAT_FABRIC_TERRA) {
    const weave = 0.94 + 0.06 * Math.sin(px * 48 + pz * 48) * Math.cos(py * 52);
    r *= weave; g *= weave; b *= weave;
  } else if (matId === MAT_WOOD_WALNUT || matId === MAT_WOOD_BIRCH) {
    const grain = 0.91 + 0.09 * Math.sin(px * 26 + Math.sin(pz * 9) * 2.2 + py * 14);
    r *= grain; g *= grain; b *= grain;
  } else if (matId === MAT_BOOKS) {
    // Colorful vertical book spines along X
    const slot = Math.floor((px + 10.0) * 18.0) + Math.floor(py * 4.0) * 7;
    const h = hashFloat(slot, 13, 29);
    if (h < 0.16) { r = 0.16; g = 0.34; b = 0.58; }
    else if (h < 0.32) { r = 0.76; g = 0.29; b = 0.21; }
    else if (h < 0.48) { r = 0.85; g = 0.67; b = 0.25; }
    else if (h < 0.64) { r = 0.24; g = 0.50; b = 0.40; }
    else if (h < 0.80) { r = 0.88; g = 0.84; b = 0.75; }
    else { r = 0.54; g = 0.20; b = 0.28; }
    const seam = Math.abs(((px + 10.0) * 18.0) % 1.0 - 0.5) > 0.43 ? 0.65 : 1.0;
    r *= seam; g *= seam; b *= seam;
  } else if (matId === MAT_CHARCOAL_FLUTED) {
    const flute = 0.86 + 0.14 * Math.sin(px * 110);
    r *= flute; g *= flute; b *= flute;
  } else if (matId === MAT_CYAN_DISPLAY) {
    const wave = 0.5 + 0.5 * Math.sin(px * 6.5 + py * 10.0);
    r = 0.08 + 0.18 * wave;
    g = 0.68 + 0.26 * (1 - wave * 0.5);
    b = 0.86 + 0.14 * wave;
  } else if (matId === MAT_RUG) {
    const border = (Math.abs(px + 0.325) > 1.24 || Math.abs(pz + 0.525) > 0.90) ? 0.84 : 1.0;
    const weave = 0.95 + 0.05 * Math.sin(px * 60) * Math.sin(pz * 60);
    r *= border * weave; g *= border * weave; b *= border * weave;
  } else if (matId === MAT_BRASS) {
    const sheen = 0.90 + 0.14 * Math.abs(Math.sin(py * 12 + px * 15));
    r *= sheen; g *= sheen; b *= sheen;
  }

  // Directional key + cool fill + warm ambient
  const ndlKey = Math.max(0, nx * KEY_L[0] + ny * KEY_L[1] + nz * KEY_L[2]);
  const ndlFill = Math.max(0, nx * FILL_L[0] + ny * FILL_L[1] + nz * FILL_L[2]);

  // Subtle floor & wall-corner ambient occlusion
  const aoFloor = py < 0.22 ? 0.80 + 0.20 * (py / 0.22) : 1.0;
  const distWallX = ROOM_HALF_X - Math.abs(px);
  const distWallZ = ROOM_HALF_Z - Math.abs(pz);
  const wallProx = Math.min(distWallX, distWallZ);
  const aoCorner = wallProx < 0.25 ? 0.86 + 0.14 * (wallProx / 0.25) : 1.0;
  const ao = aoFloor * aoCorner;

  // Local warm point light from brass arc lamp
  const ldx = LAMP_POS[0] - px;
  const ldy = LAMP_POS[1] - py;
  const ldz = LAMP_POS[2] - pz;
  const lDist2 = ldx * ldx + ldy * ldy + ldz * ldz + 0.35;
  const lInv = 1 / Math.sqrt(lDist2);
  const lNdl = Math.max(0, (nx * ldx + ny * ldy + nz * ldz) * lInv);
  const lampBoost = (0.52 * lNdl) / lDist2;

  // Local subtle cyan spill from media console display
  const cdx = CONSOLE_GLOW_POS[0] - px;
  const cdy = CONSOLE_GLOW_POS[1] - py;
  const cdz = CONSOLE_GLOW_POS[2] - pz;
  const cDist2 = cdx * cdx + cdy * cdy + cdz * cdz + 0.40;
  const cInv = 1 / Math.sqrt(cDist2);
  const cNdl = Math.max(0, (nx * cdx + ny * cdy + nz * cdz) * cInv);
  const cyanBoost = (0.34 * cNdl) / cDist2;

  const ambR = 0.34 * ao;
  const ambG = 0.35 * ao;
  const ambB = 0.38 * ao;

  const litR = r * (ambR + 0.62 * ndlKey + 0.18 * ndlFill + lampBoost * 1.05 + cyanBoost * 0.12) + r * emissive;
  const litG = g * (ambG + 0.60 * ndlKey + 0.20 * ndlFill + lampBoost * 0.86 + cyanBoost * 0.88) + g * emissive;
  const litB = b * (ambB + 0.56 * ndlKey + 0.24 * ndlFill + lampBoost * 0.52 + cyanBoost * 1.00) + b * emissive;

  // Gentle filmic gamma lift
  outRgb[0] = Math.round(clamp01(litR) * 255);
  outRgb[1] = Math.round(clamp01(litG) * 255);
  outRgb[2] = Math.round(clamp01(litB) * 255);
}

// ============================================================================
// Smooth Handheld 24-Frame Architectural Walkthrough Trajectory
// ============================================================================
// Phase 1 (Frames 0..6): Facing sofa & coffee table (lamp, bookshelf, armchair, console outside view)
// Phase 2 (Frames 7..13): Panning right to reveal armchair & media console
// Phase 3 (Frames 14..23): Walking forward & turning left to reveal brass lamp & birch bookshelf

const KEYFRAMES = [
  { t: 0,  pos: [-0.30, 1.46,  2.05], look: [-0.35, 0.52, -1.45] },
  { t: 4,  pos: [-0.22, 1.48,  1.72], look: [-0.28, 0.50, -1.30] },
  { t: 7,  pos: [-0.14, 1.47,  1.38], look: [ 1.15, 0.52,  0.30] },
  { t: 10, pos: [-0.04, 1.45,  1.05], look: [ 1.95, 0.44,  0.95] },
  { t: 13, pos: [ 0.08, 1.46,  0.68], look: [ 1.85, 0.48,  0.95] },
  { t: 15, pos: [ 0.14, 1.45,  0.32], look: [-0.95, 0.72, -0.45] },
  { t: 18, pos: [ 0.10, 1.46,  0.32], look: [-2.38, 0.88,  0.42] },
  { t: 21, pos: [-0.02, 1.47,  0.52], look: [-2.32, 0.94,  0.86] },
  { t: 23, pos: [-0.10, 1.46,  0.62], look: [-2.28, 0.96,  1.05] },
];

function smoothstep(x) {
  const c = x < 0 ? 0 : x > 1 ? 1 : x;
  return c * c * (3 - 2 * c);
}

function sampleTrajectory(index) {
  const clamped = Math.max(0, Math.min(STREAM_CONFIG.totalFrames - 1, index));
  let seg = 0;
  while (seg < KEYFRAMES.length - 2 && clamped > KEYFRAMES[seg + 1].t) {
    seg++;
  }
  const k0 = KEYFRAMES[seg];
  const k1 = KEYFRAMES[seg + 1];
  const span = Math.max(1e-6, k1.t - k0.t);
  const u = smoothstep((clamped - k0.t) / span);

  // Subtle handheld breathing micro-sway
  const swayY = 0.015 * Math.sin(clamped * 0.95);
  const swayX = 0.012 * Math.cos(clamped * 0.65);

  const camPos = [
    k0.pos[0] + (k1.pos[0] - k0.pos[0]) * u + swayX,
    k0.pos[1] + (k1.pos[1] - k0.pos[1]) * u + swayY,
    k0.pos[2] + (k1.pos[2] - k0.pos[2]) * u,
  ];
  const target = [
    k0.look[0] + (k1.look[0] - k0.look[0]) * u,
    k0.look[1] + (k1.look[1] - k0.look[1]) * u,
    k0.look[2] + (k1.look[2] - k0.look[2]) * u,
  ];

  // Build clean OpenCV-style camera pose converted to right-handed Y-up WebGPU c2w
  const view = m4LookAt(camPos, target, [0, 1, 0]);
  const c2w = m4InvertRigid(view);
  const camRight = [c2w[0], c2w[1], c2w[2]];
  const camUp = [c2w[4], c2w[5], c2w[6]];
  const camFwd = [-c2w[8], -c2w[9], -c2w[10]];

  return { camPos, target, c2w, camRight, camUp, camFwd };
}

// ============================================================================
// Raycaster & Stream Generator
// ============================================================================

export function createStreamGenerator() {
  const { totalFrames, width, height, fovYDeg } = STREAM_CONFIG;
  const fovYRad = (fovYDeg * Math.PI) / 180;
  const fy = (height * 0.5) / Math.tan(fovYRad * 0.5);
  const fx = fy; // square pixels
  const cx = width * 0.5;
  const cy = height * 0.5;
  const intrinsics = { fx, fy, cx, cy, width, height };

  const frameCache = new Array(totalFrames).fill(null);
  const tmpNorm = [0, 0, 0];
  const tmpRgb = [0, 0, 0];

  function raycastRoomShell(ox, oy, oz, dx, dy, dz, tBest, outHit) {
    let bestT = tBest;
    let hitType = -1; // 0=floor, 1=ceiling, 2=left, 3=right, 4=back, 5=front
    let nx = 0, ny = 0, nz = 0;

    if (dy < -1e-6) {
      const t = (0.0 - oy) / dy;
      if (t > 1e-4 && t < bestT) {
        const x = ox + dx * t;
        const z = oz + dz * t;
        if (x >= -ROOM_HALF_X - 1e-3 && x <= ROOM_HALF_X + 1e-3 && z >= -ROOM_HALF_Z - 1e-3 && z <= ROOM_HALF_Z + 1e-3) {
          bestT = t; hitType = 0; nx = 0; ny = 1; nz = 0;
        }
      }
    } else if (dy > 1e-6) {
      const t = (ROOM_HEIGHT - oy) / dy;
      if (t > 1e-4 && t < bestT) {
        const x = ox + dx * t;
        const z = oz + dz * t;
        if (x >= -ROOM_HALF_X - 1e-3 && x <= ROOM_HALF_X + 1e-3 && z >= -ROOM_HALF_Z - 1e-3 && z <= ROOM_HALF_Z + 1e-3) {
          bestT = t; hitType = 1; nx = 0; ny = -1; nz = 0;
        }
      }
    }

    if (dx < -1e-6) {
      const t = (-ROOM_HALF_X - ox) / dx;
      if (t > 1e-4 && t < bestT) {
        const y = oy + dy * t;
        const z = oz + dz * t;
        if (y >= -1e-3 && y <= ROOM_HEIGHT + 1e-3 && z >= -ROOM_HALF_Z - 1e-3 && z <= ROOM_HALF_Z + 1e-3) {
          bestT = t; hitType = 2; nx = 1; ny = 0; nz = 0;
        }
      }
    } else if (dx > 1e-6) {
      const t = (ROOM_HALF_X - ox) / dx;
      if (t > 1e-4 && t < bestT) {
        const y = oy + dy * t;
        const z = oz + dz * t;
        if (y >= -1e-3 && y <= ROOM_HEIGHT + 1e-3 && z >= -ROOM_HALF_Z - 1e-3 && z <= ROOM_HALF_Z + 1e-3) {
          bestT = t; hitType = 3; nx = -1; ny = 0; nz = 0;
        }
      }
    }

    if (dz < -1e-6) {
      const t = (-ROOM_HALF_Z - oz) / dz;
      if (t > 1e-4 && t < bestT) {
        const x = ox + dx * t;
        const y = oy + dy * t;
        if (x >= -ROOM_HALF_X - 1e-3 && x <= ROOM_HALF_X + 1e-3 && y >= -1e-3 && y <= ROOM_HEIGHT + 1e-3) {
          bestT = t; hitType = 4; nx = 0; ny = 0; nz = 1;
        }
      }
    } else if (dz > 1e-6) {
      const t = (ROOM_HALF_Z - oz) / dz;
      if (t > 1e-4 && t < bestT) {
        const x = ox + dx * t;
        const y = oy + dy * t;
        if (x >= -ROOM_HALF_X - 1e-3 && x <= ROOM_HALF_X + 1e-3 && y >= -1e-3 && y <= ROOM_HEIGHT + 1e-3) {
          bestT = t; hitType = 5; nx = 0; ny = 0; nz = -1;
        }
      }
    }

    if (hitType < 0) return -1;

    const px = ox + dx * bestT;
    const py = oy + dy * bestT;
    const pz = oz + dz * bestT;
    let r = 0.78, g = 0.76, b = 0.72, em = 0;

    if (hitType === 0) {
      // Warm dark herringbone slate floor
      const ux = (px + 4.0) * 2.2;
      const uz = (pz + 4.0) * 2.2;
      const cell = (Math.floor(ux) + Math.floor(uz)) & 1;
      const plank = cell === 0 ? Math.floor(ux * 3.0) : Math.floor(uz * 3.0);
      const tone = 0.86 + 0.14 * hashFloat(plank, cell, 7);
      const groutX = Math.abs(ux - Math.round(ux)) < 0.025;
      const groutZ = Math.abs(uz - Math.round(uz)) < 0.025;
      const grout = groutX || groutZ ? 0.72 : 1.0;
      r = 0.24 * tone * grout;
      g = 0.22 * tone * grout;
      b = 0.21 * tone * grout;
    } else if (hitType === 1) {
      // Ceiling with bright recessed architectural skylight coffer
      if (px > -1.50 && px < 1.50 && pz > -1.20 && pz < 0.80) {
        r = 0.84; g = 0.91; b = 0.98; em = 0.45;
      } else {
        r = 0.84; g = 0.82; b = 0.78;
      }
    } else {
      // Architectural gallery plaster walls + dark oak baseboard trim
      if (py < 0.12) {
        r = 0.24; g = 0.18; b = 0.14;
      } else {
        const panelSeam = hitType >= 4
          ? Math.abs(((px + 3.2) / 1.6) - Math.round((px + 3.2) / 1.6)) < 0.015
          : Math.abs(((pz + 2.8) / 1.4) - Math.round((pz + 2.8) / 1.4)) < 0.015;
        const pFactor = panelSeam ? 0.91 : 1.0;
        const plaster = 0.98 + 0.02 * Math.sin(px * 9 + py * 11 + pz * 7);
        // Subtle warm architectural accent on back wall
        if (hitType === 4) {
          r = 0.77 * pFactor * plaster;
          g = 0.75 * pFactor * plaster;
          b = 0.71 * pFactor * plaster;
        } else {
          r = 0.82 * pFactor * plaster;
          g = 0.80 * pFactor * plaster;
          b = 0.76 * pFactor * plaster;
        }
      }
    }

    outHit.t = bestT;
    outHit.nx = nx; outHit.ny = ny; outHit.nz = nz;
    outHit.r = r; outHit.g = g; outHit.b = b;
    outHit.matId = MAT_PLAIN;
    outHit.emissive = em;
    outHit.objId = 0;
    return bestT;
  }

  function renderFrame(index) {
    const pose = sampleTrajectory(index);
    const { camPos, c2w, camRight, camUp, camFwd } = pose;
    const ox = camPos[0], oy = camPos[1], oz = camPos[2];
    const rx = camRight[0], ry = camRight[1], rz = camRight[2];
    const ux = camUp[0], uy = camUp[1], uz = camUp[2];
    const fxv = camFwd[0], fyv = camFwd[1], fzv = camFwd[2];

    const numPixels = width * height;
    const rgb = new Uint8Array(numPixels * 3);
    const rawDepth = new Float32Array(numPixels);
    const depth = new Float32Array(numPixels);
    const objectIds = new Int16Array(numPixels);

    const groups = SCENE_GEOM.groups;
    const archParts = SCENE_GEOM.archParts;
    const nGroups = groups.length;
    const nArch = archParts.length;
    const hit = { t: 0, nx: 0, ny: 0, nz: 0, r: 0, g: 0, b: 0, matId: 0, emissive: 0, objId: 0 };

    for (let v = 0; v < height; v++) {
      const ndcY = (cy - (v + 0.5)) / fy;
      const rowOff = v * width;
      for (let u = 0; u < width; u++) {
        const ndcX = (u + 0.5 - cx) / fx;
        // Ray direction in world space (before normalizing: dot(dir, camFwd) == 1.0!)
        // Using unit ray dir means metric Z-depth along optical axis = tHit * dot(rayDir, camFwd).
        const rdx = rx * ndcX + ux * ndcY + fxv;
        const rdy = ry * ndcX + uy * ndcY + fyv;
        const rdz = rz * ndcX + uz * ndcY + fzv;
        const invLen = 1.0 / Math.hypot(rdx, rdy, rdz);
        const dx = rdx * invLen;
        const dy = rdy * invLen;
        const dz = rdz * invLen;
        const invDx = Math.abs(dx) > 1e-8 ? 1.0 / dx : 1e8;
        const invDy = Math.abs(dy) > 1e-8 ? 1.0 / dy : 1e8;
        const invDz = Math.abs(dz) > 1e-8 ? 1.0 / dz : 1e8;

        let bestT = 20.0;
        let hitAny = false;

        // 1. Test architectural room shell first (provides upper bound bestT)
        const tRoom = raycastRoomShell(ox, oy, oz, dx, dy, dz, bestT, hit);
        if (tRoom > 0) {
          bestT = tRoom;
          hitAny = true;
        }

        // 2. Test architectural extras (rug, beams, wall art)
        for (let a = 0; a < nArch; a++) {
          const p = archParts[a];
          const t = intersectAABB(ox, oy, oz, invDx, invDy, invDz, p[0], p[1], p[2], p[3], p[4], p[5], bestT, tmpNorm);
          if (t > 0) {
            bestT = t;
            hitAny = true;
            hit.nx = tmpNorm[0]; hit.ny = tmpNorm[1]; hit.nz = tmpNorm[2];
            hit.r = p[6]; hit.g = p[7]; hit.b = p[8];
            hit.matId = p[9]; hit.emissive = p[10]; hit.objId = 0;
          }
        }

        // 3. Test 6 furniture object groups with outer AABB early rejection
        for (let g = 0; g < nGroups; g++) {
          const grp = groups[g];
          if (!intersectAABBTest(ox, oy, oz, invDx, invDy, invDz, grp.minX, grp.minY, grp.minZ, grp.maxX, grp.maxY, grp.maxZ, bestT)) {
            continue;
          }
          const parts = grp.parts;
          for (let j = 0; j < parts.length; j++) {
            const p = parts[j];
            const t = intersectAABB(ox, oy, oz, invDx, invDy, invDz, p[0], p[1], p[2], p[3], p[4], p[5], bestT, tmpNorm);
            if (t > 0) {
              bestT = t;
              hitAny = true;
              hit.nx = tmpNorm[0]; hit.ny = tmpNorm[1]; hit.nz = tmpNorm[2];
              hit.r = p[6]; hit.g = p[7]; hit.b = p[8];
              hit.matId = p[9]; hit.emissive = p[10]; hit.objId = grp.objId;
            }
          }
        }

        const idx = rowOff + u;
        const p3 = idx * 3;
        if (hitAny) {
          const px = ox + dx * bestT;
          const py = oy + dy * bestT;
          const pz = oz + dz * bestT;
          // Project ray distance onto camera optical axis (true pinhole Z depth)
          const cosTheta = dx * fxv + dy * fyv + dz * fzv;
          const zMetric = bestT * cosTheta;

          rawDepth[idx] = zMetric;
          objectIds[idx] = hit.objId;

          shadeSurface(px, py, pz, hit.nx, hit.ny, hit.nz, hit.r, hit.g, hit.b, hit.matId, hit.emissive, tmpRgb);
          rgb[p3] = tmpRgb[0];
          rgb[p3 + 1] = tmpRgb[1];
          rgb[p3 + 2] = tmpRgb[2];
        } else {
          rawDepth[idx] = 0;
          objectIds[idx] = -1;
          rgb[p3] = 18; rgb[p3 + 1] = 22; rgb[p3 + 2] = 30;
        }
      }
    }

    // Apply realistic metric sensor noise + sharp-boundary flying-pixel bleed
    // (intentionally exercises the 3x3 8%-range flying-pixel filter in fusion_qa.js!)
    for (let v = 0; v < height; v++) {
      const rowOff = v * width;
      for (let u = 0; u < width; u++) {
        const idx = rowOff + u;
        const d = rawDepth[idx];
        if (d <= 0) {
          depth[idx] = 0;
          continue;
        }

        // Subtle deterministic Gaussian-like metric sensor jitter (~0.22% of depth)
        const n1 = hashFloat(index * 97 + u, v * 31 + 5, 101);
        const n2 = hashFloat(u * 19 + 3, index * 53 + v, 211);
        const jitter = (n1 + n2 - 1.0) * 0.0022 * d;
        let noisyD = d + jitter;

        // Detect silhouette depth discontinuities and inject realistic ToF/stereo flying-pixel bleed
        if (u > 0 && u < width - 1 && v > 0 && v < height - 1) {
          const dL = rawDepth[idx - 1];
          const dR = rawDepth[idx + 1];
          const dU = rawDepth[idx - width];
          const dD = rawDepth[idx + width];
          let farNb = d;
          if (dL > farNb) farNb = dL;
          if (dR > farNb) farNb = dR;
          if (dU > farNb) farNb = dU;
          if (dD > farNb) farNb = dD;

          const jump = (farNb - d) / d;
          if (jump > 0.14) {
            // Pull ~45% of sharp silhouette foreground pixels into mid-air flying bleed
            const sel = hashFloat(u * 41 + index, v * 67, 307);
            if (sel < 0.45) {
              const mix = 0.25 + 0.50 * hashFloat(u, v, index * 17 + 9);
              noisyD = d + (farNb - d) * mix;
            }
          }
        }

        depth[idx] = noisyD > 0.1 ? noisyD : d;
      }
    }

    return {
      index,
      frameIdx: index,
      timeSec: index * (1.0 / STREAM_CONFIG.fps),
      width,
      height,
      rgb,
      depth,
      objectIds,
      c2w,
      camPos,
      camFwd,
      camRight,
      camUp,
      intrinsics,
    };
  }

  function getFrame(index) {
    const idx = Math.max(0, Math.min(totalFrames - 1, Math.floor(index)));
    if (!frameCache[idx]) {
      frameCache[idx] = renderFrame(idx);
    }
    return frameCache[idx];
  }

  return {
    totalFrames,
    width,
    height,
    objects: ROOM_OBJECTS,
    getFrame,
  };
}
