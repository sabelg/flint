// Flint Polybrush — Zero-Dependency WebGPU 4x MSAA + Automatic WebGL2 Fallback Renderer
// Supports 4-Layer HeightLerp PBR Splatting, Vertex Color, Clay MatCap, Wireframe,
// Normal-Aligned 3D Scattered Prefabs, and Mirrored Surface Brush Cursor Rings.

const MESH_WGSL = `
struct Uniforms {
  mvp: mat4x4<f32>,
  camPos: vec4<f32>,
  params: vec4<f32>, // x = viewMode (0=PBR HeightLerp, 1=VertexColor, 2=SplatMap, 3=Clay), y = brushActive, z = brushRad
  brushPos: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec4<f32>,
  @location(3) splat: vec4<f32>,
};
struct VOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) wNrm: vec3<f32>,
  @location(2) col: vec4<f32>,
  @location(3) splat: vec4<f32>,
};

fn pnoise(p: vec2<f32>) -> f32 {
  let a = sin(p.x * 2.1 + cos(p.y * 1.9)) * 0.5 + 0.5;
  let b = cos(p.x * 5.3 - p.y * 4.7) * 0.5 + 0.5;
  let c = sin((p.x + p.y) * 9.1) * 0.5 + 0.5;
  return a * 0.52 + b * 0.31 + c * 0.17;
}

@vertex
fn vs_main(v: VIn) -> VOut {
  var o: VOut;
  o.clipPos = u.mvp * vec4<f32>(v.pos, 1.0);
  o.wPos = v.pos;
  o.wNrm = v.nrm;
  o.col = v.col;
  o.splat = v.splat;
  return o;
}

@fragment
fn fs_main(f: VOut) -> @location(0) vec4<f32> {
  let N = normalize(f.wNrm);
  let V = normalize(u.camPos.xyz - f.wPos);
  let viewMode = i32(u.params.x + 0.5);

  // Procedural 4-layer detail textures (Grass, Rock, Clay, Snow)
  let uv0 = f.wPos.xz * 1.35 + vec2<f32>(f.wPos.y * 0.45);
  let nGrass = pnoise(uv0 * 1.8);
  let nRock  = pnoise(uv0 * 2.7 + vec2<f32>(4.1, 1.7));
  let nClay  = pnoise(uv0 * 2.1 + vec2<f32>(9.2, 6.3));
  let nSnow  = pnoise(uv0 * 3.1 + vec2<f32>(2.4, 8.8));

  let cGrass = mix(vec3<f32>(0.18, 0.42, 0.16), vec3<f32>(0.36, 0.62, 0.24), nGrass);
  let cRock  = mix(vec3<f32>(0.26, 0.29, 0.34), vec3<f32>(0.48, 0.52, 0.58), nRock);
  let cClay  = mix(vec3<f32>(0.58, 0.24, 0.13), vec3<f32>(0.82, 0.42, 0.22), nClay);
  let cSnow  = mix(vec3<f32>(0.78, 0.86, 0.94), vec3<f32>(0.96, 0.98, 1.00), nSnow);

  // Physical HeightLerp 4-channel blend
  let h0 = f.splat.x + nGrass * 0.32;
  let h1 = f.splat.y + nRock  * 0.42;
  let h2 = f.splat.z + nClay  * 0.36;
  let h3 = f.splat.w + nSnow  * 0.28;
  let mx = max(max(h0, h1), max(h2, h3));
  let contrast = 0.14;
  var w0 = max(0.0, h0 - (mx - contrast)) * step(0.001, f.splat.x);
  var w1 = max(0.0, h1 - (mx - contrast)) * step(0.001, f.splat.y);
  var w2 = max(0.0, h2 - (mx - contrast)) * step(0.001, f.splat.z);
  var w3 = max(0.0, h3 - (mx - contrast)) * step(0.001, f.splat.w);
  let ws = max(w0 + w1 + w2 + w3, 1e-4);
  w0 /= ws; w1 /= ws; w2 /= ws; w3 /= ws;

  var vColLin = pow(max(f.col.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
  var albedo = (cGrass * w0 + cRock * w1 + cClay * w2 + cSnow * w3) * vColLin;
  var rough = 0.82 * w0 + 0.58 * w1 + 0.70 * w2 + 0.34 * w3;

  if (viewMode == 1) {
    albedo = vColLin;
    rough = 0.58;
  } else if (viewMode == 2) {
    albedo = vec3<f32>(0.05, 0.64, 0.10) * f.splat.x
           + vec3<f32>(0.15, 0.22, 0.37) * f.splat.y
           + vec3<f32>(0.86, 0.16, 0.03) * f.splat.z
           + vec3<f32>(0.54, 0.86, 1.00) * f.splat.w;
    rough = 0.60;
  } else if (viewMode == 3) {
    albedo = vec3<f32>(0.54, 0.24, 0.15);
    rough = 0.38;
  }

  let L1 = normalize(vec3<f32>(0.52, 0.72, 0.78));
  let L2 = normalize(vec3<f32>(-0.74, 0.36, -0.56));
  let H1 = normalize(L1 + V);
  let H2 = normalize(L2 + V);
  let shin = mix(64.0, 10.0, rough);
  let ndl1 = max(dot(N, L1), 0.0);
  let ndl2 = max(dot(N, L2), 0.0);
  let spec1 = pow(max(dot(N, H1), 0.0), shin) * mix(0.28, 0.04, rough);
  let spec2 = pow(max(dot(N, H2), 0.0), shin * 0.6) * 0.07;
  let hemi = mix(vec3<f32>(0.06, 0.08, 0.12), vec3<f32>(0.22, 0.25, 0.30), N.y * 0.5 + 0.5);
  var col = albedo * (hemi + vec3<f32>(1.04, 0.99, 0.94) * ndl1 * 1.12 + vec3<f32>(0.36, 0.54, 0.86) * ndl2 * 0.32)
          + vec3<f32>(1.0) * (spec1 + spec2);
  let rim = pow(1.0 - max(dot(N, V), 0.0), 3.8) * 0.11;
  col += vec3<f32>(0.32, 0.68, 0.98) * rim * (0.25 + 0.75 * max(albedo.r, max(albedo.g, albedo.b)));

  // Subtle soft highlight inside live brush radius
  if (u.params.y > 0.5) {
    let d = length(f.wPos - u.brushPos.xyz);
    let r = max(u.params.z, 0.05);
    if (d < r) {
      let edge = smoothstep(r * 0.88, r, d);
      col += vec3<f32>(0.08, 0.32, 0.48) * (0.10 + 0.45 * edge);
    }
  }

  col = col / (col + vec3<f32>(0.78));
  col = pow(max(col, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(col, 1.0);
}
`;

const PREFAB_WGSL = `
struct Uniforms {
  mvp: mat4x4<f32>,
  camPos: vec4<f32>,
  params: vec4<f32>,
  brushPos: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;
struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) col: vec4<f32>,
};
struct VOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) wPos: vec3<f32>,
  @location(1) wNrm: vec3<f32>,
  @location(2) col: vec4<f32>,
};
@vertex
fn vs_main(v: VIn) -> VOut {
  var o: VOut;
  o.clipPos = u.mvp * vec4<f32>(v.pos, 1.0);
  o.wPos = v.pos;
  o.wNrm = v.nrm;
  o.col = v.col;
  return o;
}
@fragment
fn fs_main(f: VOut) -> @location(0) vec4<f32> {
  let N = normalize(f.wNrm);
  let V = normalize(u.camPos.xyz - f.wPos);
  let L1 = normalize(vec3<f32>(0.62, 0.88, 0.54));
  let ndl = max(dot(N, L1), 0.0);
  let hemi = mix(vec3<f32>(0.14, 0.17, 0.24), vec3<f32>(0.32, 0.38, 0.46), N.y * 0.5 + 0.5);
  let spec = pow(max(dot(N, normalize(L1 + V)), 0.0), 36.0) * 0.25;
  var col = f.col.rgb * (hemi + vec3<f32>(1.0, 0.97, 0.92) * ndl * 0.90) + vec3<f32>(1.0) * spec + f.col.rgb * f.col.a * 0.35;
  col = col / (col + vec3<f32>(0.68));
  col = pow(max(col, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(col, 1.0);
}
`;

const LINE_WGSL = `
struct Uniforms {
  mvp: mat4x4<f32>,
  camPos: vec4<f32>,
  params: vec4<f32>,
  brushPos: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;
struct VIn { @location(0) pos: vec3<f32>, @location(1) col: vec4<f32> };
struct VOut { @builtin(position) clipPos: vec4<f32>, @location(0) col: vec4<f32> };
@vertex
fn vs_main(v: VIn) -> VOut {
  var o: VOut;
  o.clipPos = u.mvp * vec4<f32>(v.pos, 1.0);
  o.col = v.col;
  return o;
}
@fragment
fn fs_main(f: VOut) -> @location(0) vec4<f32> { return f.col; }
`;

// GLSL ES 3.00 equivalents for automatic WebGL2 fallback
const MESH_VS_GL = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec4 aCol;
layout(location=3) in vec4 aSplat;
uniform mat4 uMvp;
out vec3 vPos; out vec3 vNrm; out vec4 vCol; out vec4 vSplat;
void main() {
  gl_Position = uMvp * vec4(aPos, 1.0);
  vPos = aPos; vNrm = aNrm; vCol = aCol; vSplat = aSplat;
}`;

const MESH_FS_GL = `#version 300 es
precision highp float;
uniform vec4 uCamPos; uniform vec4 uParams; uniform vec4 uBrushPos;
in vec3 vPos; in vec3 vNrm; in vec4 vCol; in vec4 vSplat;
out vec4 oCol;
float pnoise(vec2 p) {
  float a = sin(p.x * 2.1 + cos(p.y * 1.9)) * 0.5 + 0.5;
  float b = cos(p.x * 5.3 - p.y * 4.7) * 0.5 + 0.5;
  float c = sin((p.x + p.y) * 9.1) * 0.5 + 0.5;
  return a * 0.52 + b * 0.31 + c * 0.17;
}
void main() {
  vec3 N = normalize(vNrm);
  vec3 V = normalize(uCamPos.xyz - vPos);
  int viewMode = int(uParams.x + 0.5);
  vec2 uv0 = vPos.xz * 1.35 + vec2(vPos.y * 0.45);
  float nGrass = pnoise(uv0 * 1.8);
  float nRock  = pnoise(uv0 * 2.7 + vec2(4.1, 1.7));
  float nClay  = pnoise(uv0 * 2.1 + vec2(9.2, 6.3));
  float nSnow  = pnoise(uv0 * 3.1 + vec2(2.4, 8.8));
  vec3 cGrass = mix(vec3(0.18, 0.42, 0.16), vec3(0.36, 0.62, 0.24), nGrass);
  vec3 cRock  = mix(vec3(0.26, 0.29, 0.34), vec3(0.48, 0.52, 0.58), nRock);
  vec3 cClay  = mix(vec3(0.58, 0.24, 0.13), vec3(0.82, 0.42, 0.22), nClay);
  vec3 cSnow  = mix(vec3(0.78, 0.86, 0.94), vec3(0.96, 0.98, 1.00), nSnow);
  float h0 = vSplat.x + nGrass * 0.32;
  float h1 = vSplat.y + nRock  * 0.42;
  float h2 = vSplat.z + nClay  * 0.36;
  float h3 = vSplat.w + nSnow  * 0.28;
  float mx = max(max(h0, h1), max(h2, h3));
  float contrast = 0.14;
  float w0 = max(0.0, h0 - (mx - contrast)) * step(0.001, vSplat.x);
  float w1 = max(0.0, h1 - (mx - contrast)) * step(0.001, vSplat.y);
  float w2 = max(0.0, h2 - (mx - contrast)) * step(0.001, vSplat.z);
  float w3 = max(0.0, h3 - (mx - contrast)) * step(0.001, vSplat.w);
  float ws = max(w0 + w1 + w2 + w3, 1e-4);
  w0 /= ws; w1 /= ws; w2 /= ws; w3 /= ws;
  vec3 vColLin = pow(max(vCol.rgb, vec3(0.0)), vec3(2.2));
  vec3 albedo = (cGrass * w0 + cRock * w1 + cClay * w2 + cSnow * w3) * vColLin;
  float rough = 0.82 * w0 + 0.58 * w1 + 0.70 * w2 + 0.34 * w3;
  if (viewMode == 1) { albedo = vColLin; rough = 0.58; }
  else if (viewMode == 2) {
    albedo = vec3(0.05, 0.64, 0.10) * vSplat.x + vec3(0.15, 0.22, 0.37) * vSplat.y
           + vec3(0.86, 0.16, 0.03) * vSplat.z + vec3(0.54, 0.86, 1.00) * vSplat.w;
    rough = 0.60;
  } else if (viewMode == 3) { albedo = vec3(0.54, 0.24, 0.15); rough = 0.38; }
  vec3 L1 = normalize(vec3(0.52, 0.72, 0.78));
  vec3 L2 = normalize(vec3(-0.74, 0.36, -0.56));
  float shin = mix(64.0, 10.0, rough);
  float ndl1 = max(dot(N, L1), 0.0);
  float ndl2 = max(dot(N, L2), 0.0);
  float spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), shin) * mix(0.28, 0.04, rough);
  float spec2 = pow(max(dot(N, normalize(L2 + V)), 0.0), shin * 0.6) * 0.07;
  vec3 hemi = mix(vec3(0.06, 0.08, 0.12), vec3(0.22, 0.25, 0.30), N.y * 0.5 + 0.5);
  vec3 col = albedo * (hemi + vec3(1.04, 0.99, 0.94) * ndl1 * 1.12 + vec3(0.36, 0.54, 0.86) * ndl2 * 0.32) + vec3(spec1 + spec2);
  col += vec3(0.32, 0.68, 0.98) * pow(1.0 - max(dot(N, V), 0.0), 3.8) * 0.11 * (0.25 + 0.75 * max(albedo.r, max(albedo.g, albedo.b)));
  if (uParams.y > 0.5) {
    float d = length(vPos - uBrushPos.xyz);
    float r = max(uParams.z, 0.05);
    if (d < r) {
      float edge = smoothstep(r * 0.88, r, d);
      col += vec3(0.08, 0.32, 0.48) * (0.10 + 0.45 * edge);
    }
  }
  col = col / (col + vec3(0.78));
  col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
  oCol = vec4(col, 1.0);
}`;

const PREFAB_VS_GL = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec4 aCol;
uniform mat4 uMvp;
out vec3 vPos; out vec3 vNrm; out vec4 vCol;
void main() { gl_Position = uMvp * vec4(aPos, 1.0); vPos = aPos; vNrm = aNrm; vCol = aCol; }`;

const PREFAB_FS_GL = `#version 300 es
precision highp float;
uniform vec4 uCamPos;
in vec3 vPos; in vec3 vNrm; in vec4 vCol;
out vec4 oCol;
void main() {
  vec3 N = normalize(vNrm);
  vec3 V = normalize(uCamPos.xyz - vPos);
  vec3 L1 = normalize(vec3(0.62, 0.88, 0.54));
  float ndl = max(dot(N, L1), 0.0);
  vec3 hemi = mix(vec3(0.14, 0.17, 0.24), vec3(0.32, 0.38, 0.46), N.y * 0.5 + 0.5);
  float spec = pow(max(dot(N, normalize(L1 + V)), 0.0), 36.0) * 0.25;
  vec3 col = vCol.rgb * (hemi + vec3(1.0, 0.97, 0.92) * ndl * 0.90) + vec3(spec) + vCol.rgb * vCol.a * 0.35;
  col = col / (col + vec3(0.68));
  col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
  oCol = vec4(col, 1.0);
}`;

const LINE_VS_GL = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec4 aCol;
uniform mat4 uMvp;
out vec4 vCol;
void main() { gl_Position = uMvp * vec4(aPos, 1.0); vCol = aCol; }`;

const LINE_FS_GL = `#version 300 es
precision highp float;
in vec4 vCol; out vec4 oCol;
void main() { oCol = vCol; }`;

// Matrix & Camera Math
export function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      o[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return o;
}

export function mat4Persp(fovRad, aspect, near, far, zeroToOne) {
  const f = 1 / Math.tan(fovRad * 0.5);
  const o = new Float32Array(16);
  o[0] = f / aspect;
  o[5] = f;
  if (zeroToOne) {
    o[10] = far / (near - far);
    o[11] = -1;
    o[14] = (far * near) / (near - far);
  } else {
    o[10] = (far + near) / (near - far);
    o[11] = -1;
    o[14] = (2 * far * near) / (near - far);
  }
  return o;
}

export function mat4LookAt(eye, tgt, up) {
  let zx = eye[0] - tgt[0], zy = eye[1] - tgt[1], zz = eye[2] - tgt[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const o = new Float32Array(16);
  o[0] = xx; o[4] = xy; o[8]  = xz; o[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  o[1] = yx; o[5] = yy; o[9]  = yz; o[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  o[2] = zx; o[6] = zy; o[10] = zz; o[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  o[15] = 1;
  return o;
}

export function cameraBasis(cam) {
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
  const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  const eye = [
    cam.target[0] + cam.dist * cp * sy,
    cam.target[1] + cam.dist * sp,
    cam.target[2] + cam.dist * cp * cy,
  ];
  let fx = cam.target[0] - eye[0], fy = cam.target[1] - eye[1], fz = cam.target[2] - eye[2];
  const fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  let rx = -fz, ry = 0, rz = fx;
  const rl = Math.hypot(rx, rz) || 1;
  rx /= rl; rz /= rl;
  const ux = ry * fz - rz * fy, uy = rz * fx - rx * fz, uz = rx * fy - ry * fx;
  return { eye, fwd: [fx, fy, fz], right: [rx, ry, rz], up: [ux, uy, uz] };
}

export function screenToRay(cam, ndcX, ndcY, aspect, fovRad = 0.78) {
  const { eye, fwd, right, up } = cameraBasis(cam);
  const th = Math.tan(fovRad * 0.5);
  const dx = fwd[0] + right[0] * (ndcX * aspect * th) + up[0] * (ndcY * th);
  const dy = fwd[1] + right[1] * (ndcX * aspect * th) + up[1] * (ndcY * th);
  const dz = fwd[2] + right[2] * (ndcX * aspect * th) + up[2] * (ndcY * th);
  const dl = Math.hypot(dx, dy, dz) || 1;
  return { ox: eye[0], oy: eye[1], oz: eye[2], dx: dx / dl, dy: dy / dl, dz: dz / dl };
}

// Build procedural 3D prefab mesh geometry in world space for all scattered instances
function pushTri(out, a, b, c, r, g, bl, em = 0.0) {
  const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
  const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
  let nx = e1y * e2z - e1z * e2y;
  let ny = e1z * e2x - e1x * e2z;
  let nz = e1x * e2y - e1y * e2x;
  const nl = Math.hypot(nx, ny, nz) || 1;
  nx /= nl; ny /= nl; nz /= nl;
  for (const p of [a, b, c]) {
    out.push(p[0], p[1], p[2], nx, ny, nz, r, g, bl, em);
  }
}

export function buildPrefabBuffer(instArr, instCount) {
  const out = [];
  for (let i = 0; i < instCount; i++) {
    const o = i * 12;
    const kind = Math.round(instArr[o + 0]);
    const px = instArr[o + 4], py = instArr[o + 5], pz = instArr[o + 6];
    let ux = instArr[o + 7], uy = instArr[o + 8], uz = instArr[o + 9];
    const ul = Math.hypot(ux, uy, uz) || 1;
    ux /= ul; uy /= ul; uz /= ul;
    const rotY = instArr[o + 10];
    const sc = instArr[o + 11] * 0.42;

    // Tangent frame aligned to surface normal + random yaw
    const ref = Math.abs(uy) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    let tx = ref[1] * uz - ref[2] * uy;
    let ty = ref[2] * ux - ref[0] * uz;
    let tz = ref[0] * uy - ref[1] * ux;
    const tl = Math.hypot(tx, ty, tz) || 1;
    tx /= tl; ty /= tl; tz /= tl;
    const bx = uy * tz - uz * ty, by = uz * tx - ux * tz, bz = ux * ty - uy * tx;
    const cr = Math.cos(rotY), sr = Math.sin(rotY);
    const rx = tx * cr + bx * sr, ry = ty * cr + by * sr, rz = tz * cr + bz * sr;
    const fx = -tx * sr + bx * cr, fy = -ty * sr + by * cr, fz = -tz * sr + bz * cr;

    const xform = (lx, ly, lz) => [
      px + (rx * lx + ux * ly + fx * lz) * sc,
      py + (ry * lx + uy * ly + fy * lz) * sc,
      pz + (rz * lx + uz * ly + fz * lz) * sc,
    ];

    if (kind === 0) {
      // Alpine Pine Tree: trunk + 3 stacked 6-sided conifer tiers
      const seg = 6;
      for (let s = 0; s < seg; s++) {
        const a0 = (s / seg) * Math.PI * 2, a1 = ((s + 1) / seg) * Math.PI * 2;
        const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1);
        const b0 = xform(c0 * 0.12, 0.0, s0 * 0.12);
        const b1 = xform(c1 * 0.12, 0.0, s1 * 0.12);
        const t0 = xform(c0 * 0.09, 0.45, s0 * 0.09);
        const t1 = xform(c1 * 0.09, 0.45, s1 * 0.09);
        pushTri(out, b0, b1, t1, 0.36, 0.22, 0.12);
        pushTri(out, b0, t1, t0, 0.36, 0.22, 0.12);
      }
      const tiers = [
        [0.36, 0.62, 1.12, 0.14, 0.38, 0.20],
        [0.78, 0.48, 1.48, 0.18, 0.46, 0.24],
        [1.14, 0.34, 1.82, 0.24, 0.54, 0.28],
      ];
      for (const [y0, r0, y1, cr0, cg0, cb0] of tiers) {
        const tip = xform(0, y1, 0);
        for (let s = 0; s < seg; s++) {
          const a0 = (s / seg) * Math.PI * 2, a1 = ((s + 1) / seg) * Math.PI * 2;
          const p0 = xform(Math.cos(a0) * r0, y0, Math.sin(a0) * r0);
          const p1 = xform(Math.cos(a1) * r0, y0, Math.sin(a1) * r0);
          pushTri(out, p0, p1, tip, cr0, cg0, cb0);
        }
      }
    } else if (kind === 1) {
      // Mossy Faceted Boulder
      const top = xform(0.05, 0.72, -0.04);
      const bot = xform(0.0, -0.08, 0.0);
      const ring = [];
      const seg = 7;
      for (let s = 0; s < seg; s++) {
        const a = (s / seg) * Math.PI * 2;
        const rr = 0.56 + 0.14 * Math.sin(s * 2.7 + i);
        const hh = 0.30 + 0.10 * Math.cos(s * 1.9);
        ring.push(xform(Math.cos(a) * rr, hh, Math.sin(a) * rr));
      }
      for (let s = 0; s < seg; s++) {
        const a = ring[s], b = ring[(s + 1) % seg];
        pushTri(out, a, b, top, 0.36, 0.46, 0.34);
        pushTri(out, b, a, bot, 0.34, 0.37, 0.42);
      }
    } else if (kind === 2) {
      // Glowing Cyan Crystal Spire Cluster
      const shards = [[0, 0, 0.24, 1.55, 0.0], [0.24, 0.12, 0.15, 0.98, 0.22], [-0.20, 0.18, 0.14, 0.85, -0.25]];
      for (const [ox, oz, rad, ht, tilt] of shards) {
        const tip = xform(ox + tilt, ht, oz - tilt * 0.5);
        const seg = 5;
        for (let s = 0; s < seg; s++) {
          const a0 = (s / seg) * Math.PI * 2, a1 = ((s + 1) / seg) * Math.PI * 2;
          const b0 = xform(ox + Math.cos(a0) * rad, 0.0, oz + Math.sin(a0) * rad);
          const b1 = xform(ox + Math.cos(a1) * rad, 0.0, oz + Math.sin(a1) * rad);
          const m0 = xform(ox + tilt * 0.65 + Math.cos(a0) * rad * 0.72, ht * 0.72, oz + Math.sin(a0) * rad * 0.72);
          const m1 = xform(ox + tilt * 0.65 + Math.cos(a1) * rad * 0.72, ht * 0.72, oz + Math.sin(a1) * rad * 0.72);
          pushTri(out, b0, b1, m1, 0.18, 0.84, 0.96, 0.55);
          pushTri(out, b0, m1, m0, 0.18, 0.84, 0.96, 0.55);
          pushTri(out, m0, m1, tip, 0.55, 0.95, 1.00, 0.85);
        }
      }
    } else {
      // Glowing Amber Lantern Mushroom
      const seg = 7;
      for (let s = 0; s < seg; s++) {
        const a0 = (s / seg) * Math.PI * 2, a1 = ((s + 1) / seg) * Math.PI * 2;
        const b0 = xform(Math.cos(a0) * 0.14, 0.0, Math.sin(a0) * 0.14);
        const b1 = xform(Math.cos(a1) * 0.14, 0.0, Math.sin(a1) * 0.14);
        const t0 = xform(Math.cos(a0) * 0.10, 0.56, Math.sin(a0) * 0.10);
        const t1 = xform(Math.cos(a1) * 0.10, 0.56, Math.sin(a1) * 0.10);
        pushTri(out, b0, b1, t1, 0.86, 0.82, 0.72);
        pushTri(out, b0, t1, t0, 0.86, 0.82, 0.72);
        const c0 = xform(Math.cos(a0) * 0.52, 0.54, Math.sin(a0) * 0.52);
        const c1 = xform(Math.cos(a1) * 0.52, 0.54, Math.sin(a1) * 0.52);
        const capTip = xform(0.0, 0.95, 0.0);
        pushTri(out, c0, c1, capTip, 0.96, 0.48, 0.18, 0.65);
        pushTri(out, c1, c0, t0, 0.98, 0.78, 0.34, 0.45);
      }
    }
  }
  return new Float32Array(out);
}

export class PolybrushRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = "none";
    this.meshVertexCount = 0;
    this.meshIndexCount = 0;
    this.prefabVertexCount = 0;
    this.lineVertexCount = 0;
    this.meshData = new Float32Array(0);
    this.indexData = new Uint32Array(0);
    this.prefabData = new Float32Array(0);
    this.lineData = new Float32Array(0);
  }

  async init() {
    if (navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          this.device = await adapter.requestDevice();
          this.ctx = this.canvas.getContext("webgpu");
          this.format = navigator.gpu.getPreferredCanvasFormat();
          this.ctx.configure({ device: this.device, format: this.format, alphaMode: "premultiplied" });
          this._initWebGPUPipelines();
          this.backend = "WebGPU 4× MSAA";
          return this.backend;
        }
      } catch (_e) {
        // Fallback to WebGL2 cleanly
      }
    }
    const gl = this.canvas.getContext("webgl2", { antialias: true, alpha: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error("Neither WebGPU nor WebGL2 is available");
    this.gl = gl;
    this._initWebGL2Pipelines();
    this.backend = "WebGL2 MSAA";
    return this.backend;
  }

  _initWebGPUPipelines() {
    const dev = this.device;
    this.uBuf = dev.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bgl = dev.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    this.bg = dev.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: this.uBuf } }] });
    const pl = dev.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const meshMod = dev.createShaderModule({ code: MESH_WGSL });
    this.meshPipe = dev.createRenderPipeline({
      layout: pl,
      vertex: {
        module: meshMod, entryPoint: "vs_main",
        buffers: [{
          arrayStride: 56,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32x4" },
            { shaderLocation: 3, offset: 40, format: "float32x4" },
          ],
        }],
      },
      fragment: { module: meshMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });

    const prefMod = dev.createShaderModule({ code: PREFAB_WGSL });
    this.prefPipe = dev.createRenderPipeline({
      layout: pl,
      vertex: {
        module: prefMod, entryPoint: "vs_main",
        buffers: [{
          arrayStride: 40,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32x4" },
          ],
        }],
      },
      fragment: { module: prefMod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: 4 },
    });

    const lineMod = dev.createShaderModule({ code: LINE_WGSL });
    this.linePipe = dev.createRenderPipeline({
      layout: pl,
      vertex: {
        module: lineMod, entryPoint: "vs_main",
        buffers: [{
          arrayStride: 28,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x4" },
          ],
        }],
      },
      fragment: {
        module: lineMod, entryPoint: "fs_main",
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: { count: 4 },
    });
    this._w = 0; this._h = 0;
  }

  _compileGL(vsSrc, fsSrc) {
    const gl = this.gl;
    const mk = (t, s) => {
      const sh = gl.createShader(t);
      gl.shaderSource(sh, s); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    };
    const p = gl.createProgram();
    gl.attachShader(p, mk(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  _initWebGL2Pipelines() {
    const gl = this.gl;
    this.glMeshProg = this._compileGL(MESH_VS_GL, MESH_FS_GL);
    this.glPrefProg = this._compileGL(PREFAB_VS_GL, PREFAB_FS_GL);
    this.glLineProg = this._compileGL(LINE_VS_GL, LINE_FS_GL);

    this.glMeshVao = gl.createVertexArray();
    this.glMeshVbo = gl.createBuffer();
    this.glMeshIbo = gl.createBuffer();
    gl.bindVertexArray(this.glMeshVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.glMeshVbo);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 56, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 56, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 56, 24);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 56, 40);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.glMeshIbo);

    this.glPrefVao = gl.createVertexArray();
    this.glPrefVbo = gl.createBuffer();
    gl.bindVertexArray(this.glPrefVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.glPrefVbo);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 40, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 40, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 40, 24);

    this.glLineVao = gl.createVertexArray();
    this.glLineVbo = gl.createBuffer();
    gl.bindVertexArray(this.glLineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.glLineVbo);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
  }

  uploadMesh(pos, nrm, col, splat, indices, nv, nt) {
    const packed = new Float32Array(nv * 14);
    for (let i = 0; i < nv; i++) {
      const o = i * 14, p = i * 3, c = i * 4;
      packed[o + 0] = pos[p + 0]; packed[o + 1] = pos[p + 1]; packed[o + 2] = pos[p + 2];
      packed[o + 3] = nrm[p + 0]; packed[o + 4] = nrm[p + 1]; packed[o + 5] = nrm[p + 2];
      packed[o + 6] = col[c + 0]; packed[o + 7] = col[c + 1]; packed[o + 8] = col[c + 2]; packed[o + 9] = col[c + 3];
      packed[o + 10] = splat[c + 0]; packed[o + 11] = splat[c + 1]; packed[o + 12] = splat[c + 2]; packed[o + 13] = splat[c + 3];
    }
    this.meshVertexCount = nv;
    this.meshIndexCount = nt * 3;
    const idxSlice = new Uint32Array(indices.buffer, indices.byteOffset, nt * 3);
    if (this.device) {
      if (!this.meshVBuf || this.meshVBuf.size < packed.byteLength) {
        if (this.meshVBuf) this.meshVBuf.destroy();
        this.meshVBuf = this.device.createBuffer({ size: Math.max(64, packed.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      }
      this.device.queue.writeBuffer(this.meshVBuf, 0, packed);
      if (!this.meshIBuf || this.meshIBuf.size < idxSlice.byteLength) {
        if (this.meshIBuf) this.meshIBuf.destroy();
        this.meshIBuf = this.device.createBuffer({ size: Math.max(64, idxSlice.byteLength), usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      }
      this.device.queue.writeBuffer(this.meshIBuf, 0, idxSlice);
    } else if (this.gl) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.glMeshVbo);
      gl.bufferData(gl.ARRAY_BUFFER, packed, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.glMeshIbo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxSlice, gl.STATIC_DRAW);
    }
  }

  uploadPrefabs(instArr, instCount) {
    const data = buildPrefabBuffer(instArr, instCount);
    this.prefabVertexCount = data.length / 10;
    if (this.device) {
      if (data.byteLength > 0) {
        if (!this.prefVBuf || this.prefVBuf.size < data.byteLength) {
          if (this.prefVBuf) this.prefVBuf.destroy();
          this.prefVBuf = this.device.createBuffer({ size: Math.max(64, data.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        }
        this.device.queue.writeBuffer(this.prefVBuf, 0, data);
      }
    } else if (this.gl) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.glPrefVbo);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
    }
  }

  uploadLines(lineFloatArray) {
    this.lineVertexCount = lineFloatArray.length / 7;
    if (this.device) {
      if (lineFloatArray.byteLength > 0) {
        if (!this.lineVBuf || this.lineVBuf.size < lineFloatArray.byteLength) {
          if (this.lineVBuf) this.lineVBuf.destroy();
          this.lineVBuf = this.device.createBuffer({ size: Math.max(64, lineFloatArray.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
        }
        this.device.queue.writeBuffer(this.lineVBuf, 0, lineFloatArray);
      }
    } else if (this.gl) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.glLineVbo);
      gl.bufferData(gl.ARRAY_BUFFER, lineFloatArray, gl.DYNAMIC_DRAW);
    }
  }

  render(cam, viewMode, brushHit, brushRadius) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    const aspect = w / h;
    const { eye } = cameraBasis(cam);
    const view = mat4LookAt(eye, cam.target, [0, 1, 0]);
    const proj = mat4Persp(0.78, aspect, 0.1, 140.0, !!this.device);
    const mvp = mat4Mul(proj, view);
    const bAct = brushHit && brushHit.hit ? 1.0 : 0.0;
    const bx = bAct ? brushHit.pos[0] : 0, by = bAct ? brushHit.pos[1] : 0, bz = bAct ? brushHit.pos[2] : 0;

    if (this.device) {
      if (this._w !== w || this._h !== h) {
        if (this.msaaTex) this.msaaTex.destroy();
        if (this.depthTex) this.depthTex.destroy();
        this.msaaTex = this.device.createTexture({ size: [w, h], sampleCount: 4, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this.depthTex = this.device.createTexture({ size: [w, h], sampleCount: 4, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
        this._w = w; this._h = h;
      }
      const u = new Float32Array(28);
      u.set(mvp, 0);
      u[16] = eye[0]; u[17] = eye[1]; u[18] = eye[2]; u[19] = 1.0;
      u[20] = viewMode; u[21] = bAct; u[22] = brushRadius; u[23] = 0.0;
      u[24] = bx; u[25] = by; u[26] = bz; u[27] = 1.0;
      this.device.queue.writeBuffer(this.uBuf, 0, u);

      const enc = this.device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: this.msaaTex.createView(),
          resolveTarget: this.ctx.getCurrentTexture().createView(),
          clearValue: { r: 0.035, g: 0.055, b: 0.092, a: 1.0 },
          loadOp: "clear", storeOp: "discard",
        }],
        depthStencilAttachment: {
          view: this.depthTex.createView(),
          depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "discard",
        },
      });
      pass.setBindGroup(0, this.bg);
      if (this.meshIndexCount > 0 && this.meshVBuf && this.meshIBuf) {
        pass.setPipeline(this.meshPipe);
        pass.setVertexBuffer(0, this.meshVBuf);
        pass.setIndexBuffer(this.meshIBuf, "uint32");
        pass.drawIndexed(this.meshIndexCount);
      }
      if (this.prefabVertexCount > 0 && this.prefVBuf) {
        pass.setPipeline(this.prefPipe);
        pass.setVertexBuffer(0, this.prefVBuf);
        pass.draw(this.prefabVertexCount);
      }
      if (this.lineVertexCount > 0 && this.lineVBuf) {
        pass.setPipeline(this.linePipe);
        pass.setVertexBuffer(0, this.lineVBuf);
        pass.draw(this.lineVertexCount);
      }
      pass.end();
      this.device.queue.submit([enc.finish()]);
    } else if (this.gl) {
      const gl = this.gl;
      gl.viewport(0, 0, w, h);
      gl.clearColor(0.035, 0.055, 0.092, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);

      if (this.meshIndexCount > 0) {
        gl.useProgram(this.glMeshProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.glMeshProg, "uMvp"), false, mvp);
        gl.uniform4f(gl.getUniformLocation(this.glMeshProg, "uCamPos"), eye[0], eye[1], eye[2], 1.0);
        gl.uniform4f(gl.getUniformLocation(this.glMeshProg, "uParams"), viewMode, bAct, brushRadius, 0.0);
        gl.uniform4f(gl.getUniformLocation(this.glMeshProg, "uBrushPos"), bx, by, bz, 1.0);
        gl.bindVertexArray(this.glMeshVao);
        gl.drawElements(gl.TRIANGLES, this.meshIndexCount, gl.UNSIGNED_INT, 0);
      }
      if (this.prefabVertexCount > 0) {
        gl.useProgram(this.glPrefProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.glPrefProg, "uMvp"), false, mvp);
        gl.uniform4f(gl.getUniformLocation(this.glPrefProg, "uCamPos"), eye[0], eye[1], eye[2], 1.0);
        gl.bindVertexArray(this.glPrefVao);
        gl.drawArrays(gl.TRIANGLES, 0, this.prefabVertexCount);
      }
      if (this.lineVertexCount > 0) {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        gl.useProgram(this.glLineProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.glLineProg, "uMvp"), false, mvp);
        gl.bindVertexArray(this.glLineVao);
        gl.drawArrays(gl.LINES, 0, this.lineVertexCount);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
      }
      gl.bindVertexArray(null);
    }
  }
}
