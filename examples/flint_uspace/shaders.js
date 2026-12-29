// Flint Uspace — Pure WebGPU WGSL Shaders (Tint-Compliant, Zero Reserved Words)
// Pipelines:
//   1. BG_WGSL    : Fullscreen studio radial backdrop
//   2. FLOOR_WGSL : Studio architectural reference grid (fwidth strictly in uniform control flow)
//   3. POINT_WGSL : Instanced soft-disc 3D voxel splats (storage array<vec4f>, 2 vec4f/point)
//   4. LINE_WGSL  : 3D line-list overlay (trajectory, camera frustums, object bboxes, QA measure ray)

export const BG_WGSL = /* wgsl */ `
struct BgUniforms {
  params: vec4f, // x = aspect, y = timeSec, z = stateGlow, w = pad
};

@group(0) @binding(0) var<uniform> uBg: BgUniforms;

struct BgVtxOut {
  @builtin(position) clipPos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vsMain(@builtin(vertex_index) vIdx: u32) -> BgVtxOut {
  var positions = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0)
  );
  let pos = positions[vIdx];
  var res: BgVtxOut;
  res.clipPos = vec4f(pos, 0.9999, 1.0);
  res.uv = pos * 0.5 + vec2f(0.5, 0.5);
  return res;
}

@fragment
fn fsMain(frag: BgVtxOut) -> @location(0) vec4f {
  let centered = (frag.uv - vec2f(0.5, 0.44)) * vec2f(max(uBg.params.x, 0.5), 1.0);
  let radial = length(centered);

  let coreCol = vec3f(0.055, 0.082, 0.132);
  let midCol = vec3f(0.028, 0.044, 0.074);
  let edgeCol = vec3f(0.012, 0.020, 0.036);

  let t1 = clamp(radial * 1.15, 0.0, 1.0);
  let t2 = clamp((radial - 0.35) * 1.1, 0.0, 1.0);
  var col = mix(coreCol, midCol, t1);
  col = mix(col, edgeCol, t2);

  // Subtle upper studio keylight wash
  let topWash = exp(-pow(length((frag.uv - vec2f(0.5, 0.92)) * vec2f(1.2, 2.2)), 2.0) * 1.8);
  col += vec3f(0.024, 0.056, 0.095) * topWash;

  // Subtle lower floor ambient lift
  let bottomLift = clamp(1.0 - frag.uv.y * 2.2, 0.0, 1.0);
  col += vec3f(0.008, 0.014, 0.024) * bottomLift;

  return vec4f(col, 1.0);
}
`;

export const FLOOR_WGSL = /* wgsl */ `
struct FloorUniforms {
  vp: mat4x4f,
  camPos: vec4f,     // xyz = camera world position, w = yOffset
  gridParams: vec4f, // x = halfExtent, y = timeSec, z = opacity, w = pad
};

@group(0) @binding(0) var<uniform> uFloor: FloorUniforms;

struct FloorVtxOut {
  @builtin(position) clipPos: vec4f,
  @location(0) worldPos: vec3f,
};

@vertex
fn vsMain(@builtin(vertex_index) vIdx: u32) -> FloorVtxOut {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0),
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0,  1.0)
  );
  let corner = corners[vIdx];
  let extent = uFloor.gridParams.x;
  let yPlane = uFloor.camPos.w;
  let wp = vec3f(corner.x * extent, yPlane, corner.y * extent);

  var res: FloorVtxOut;
  res.clipPos = uFloor.vp * vec4f(wp, 1.0);
  res.worldPos = wp;
  return res;
}

@fragment
fn fsMain(frag: FloorVtxOut) -> @location(0) vec4f {
  // Compute ALL screen-space derivatives strictly in uniform control flow BEFORE any discard
  let wxz = frag.worldPos.xz;
  let fwMinor = max(fwidth(wxz * 2.0), vec2f(0.0005));
  let fwMajor = max(fwidth(wxz), vec2f(0.0005));
  let fwAxis = max(fwidth(wxz), vec2f(0.0008));

  // 0.5 m minor architectural divisions
  let gridMinor = abs(fract(wxz * 2.0 - 0.5) - 0.5) / fwMinor;
  let minorLine = 1.0 - min(min(gridMinor.x, gridMinor.y), 1.0);

  // 1.0 m major meter divisions
  let gridMajor = abs(fract(wxz - 0.5) - 0.5) / fwMajor;
  let majorLine = 1.0 - min(min(gridMajor.x, gridMajor.y), 1.0);

  // World X (cyan) and Z (coral) reference axes
  let axisXDist = abs(wxz.y) / fwAxis.y;
  let axisZDist = abs(wxz.x) / fwAxis.x;
  let axisXLine = (1.0 - clamp(axisXDist * 0.72, 0.0, 1.0)) * step(-0.05, wxz.x);
  let axisZLine = (1.0 - clamp(axisZDist * 0.72, 0.0, 1.0)) * step(-0.05, wxz.y);
  let negAxisX = (1.0 - clamp(axisXDist * 0.85, 0.0, 1.0)) * step(wxz.x, 0.05) * 0.35;
  let negAxisZ = (1.0 - clamp(axisZDist * 0.85, 0.0, 1.0)) * step(wxz.y, 0.05) * 0.35;

  // Radial studio vignette
  let extent = max(uFloor.gridParams.x, 1.0);
  let distOrigin = length(wxz);
  let radialFade = 1.0 - smoothstep(extent * 0.34, extent * 0.96, distOrigin);

  // Grazing-angle antialias fade
  let camDist = length(frag.worldPos - uFloor.camPos.xyz);
  let distFade = 1.0 - smoothstep(10.0, 28.0, camDist);

  let basePlate = 0.28 * radialFade;
  let minorA = minorLine * 0.14 * radialFade * distFade;
  let majorA = majorLine * 0.36 * radialFade * distFade;
  let axisFade = 1.0 - smoothstep(1.5, extent * 0.78, distOrigin);
  let axXA = (axisXLine + negAxisX) * 0.72 * axisFade;
  let axZA = (axisZLine + negAxisZ) * 0.72 * axisFade;

  let totalAlpha = clamp(max(basePlate, max(max(minorA, majorA), max(axXA, axZA))) * uFloor.gridParams.z, 0.0, 0.92);
  if (totalAlpha < 0.004) {
    discard;
  }

  let obsidianCol = vec3f(0.024, 0.036, 0.056);
  let minorCol = vec3f(0.14, 0.22, 0.34);
  let majorCol = vec3f(0.24, 0.38, 0.56);
  let xAxisCol = vec3f(0.22, 0.78, 0.98);
  let zAxisCol = vec3f(0.98, 0.44, 0.44);

  var col = obsidianCol;
  col = mix(col, minorCol, clamp(minorA * 2.2, 0.0, 1.0));
  col = mix(col, majorCol, clamp(majorA * 2.1, 0.0, 1.0));
  col = mix(col, xAxisCol, clamp(axXA * 1.25, 0.0, 1.0));
  col = mix(col, zAxisCol, clamp(axZA * 1.25, 0.0, 1.0));

  // Origin beacon dot
  let originDot = 1.0 - smoothstep(0.04, 0.10, distOrigin);
  col = mix(col, vec3f(0.86, 0.96, 1.0), originDot * 0.65);

  return vec4f(col, totalAlpha);
}
`;

export const POINT_WGSL = /* wgsl */ `
struct PointUniforms {
  vp: mat4x4f,       // 64 bytes
  camRight: vec4f,   // xyz = camera right, w = splatRadius
  camUp: vec4f,      // xyz = camera up, w = colorMode (0=RGB, 1=Depth Turbo, 2=Frame Age, 3=Height)
  params: vec4f,     // x = aspect, y = timeSec, z = highlightFrameNorm, w = pad
  extra: vec4f,      // x = minY, y = maxY, z = splatBoost, w = highlightStrength
};

@group(0) @binding(0) var<uniform> uPoint: PointUniforms;
@group(0) @binding(1) var<storage, read> pts: array<vec4f>;

struct PointVtxOut {
  @builtin(position) clipPos: vec4f,
  @location(0) uv: vec2f,
  @location(1) baseCol: vec3f,
  @location(2) freshBoost: f32,
};

fn turboPalette(tRaw: f32) -> vec3f {
  let x = clamp(tRaw, 0.0, 1.0);
  let kRedVec4 = vec4f(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  let kGreenVec4 = vec4f(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  let kBlueVec4 = vec4f(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  let kRedVec2 = vec2f(-152.94239396, 59.28637943);
  let kGreenVec2 = vec2f(4.27729857, 2.82956604);
  let kBlueVec2 = vec2f(-89.90310912, 27.34824973);

  let v4 = vec4f(1.0, x, x * x, x * x * x);
  let v2 = v4.zw * v4.z;
  return clamp(vec3f(
    dot(v4, kRedVec4) + dot(v2, kRedVec2),
    dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
    dot(v4, kBlueVec4) + dot(v2, kBlueVec2)
  ), vec3f(0.0), vec3f(1.0));
}

fn agePalette(tRaw: f32) -> vec3f {
  let t = clamp(tRaw, 0.0, 1.0);
  let c0 = vec3f(0.22, 0.24, 0.62); // Early sink frames (deep indigo)
  let c1 = vec3f(0.10, 0.66, 0.78); // Mid stream (teal)
  let c2 = vec3f(0.22, 0.88, 0.68); // Recent window (mint-cyan)
  let c3 = vec3f(0.98, 0.78, 0.24); // Latest causal frame (warm gold)
  if (t < 0.38) {
    return mix(c0, c1, t / 0.38);
  }
  if (t < 0.78) {
    return mix(c1, c2, (t - 0.38) / 0.40);
  }
  return mix(c2, c3, (t - 0.78) / 0.22);
}

fn heightPalette(tRaw: f32) -> vec3f {
  let t = clamp(tRaw, 0.0, 1.0);
  let c0 = vec3f(0.14, 0.32, 0.68);
  let c1 = vec3f(0.12, 0.74, 0.66);
  let c2 = vec3f(0.92, 0.76, 0.26);
  let c3 = vec3f(0.96, 0.38, 0.32);
  if (t < 0.33) {
    return mix(c0, c1, t / 0.33);
  }
  if (t < 0.67) {
    return mix(c1, c2, (t - 0.33) / 0.34);
  }
  return mix(c2, c3, (t - 0.67) / 0.33);
}

fn acesFilmic(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

@vertex
fn vsMain(
  @builtin(vertex_index) vIdx: u32,
  @builtin(instance_index) iIdx: u32
) -> PointVtxOut {
  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0),
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0,  1.0)
  );
  let corner = corners[vIdx];

  // 2 vec4f per voxel: p0 = (x, y, z, frameNorm), p1 = (r, g, b, depthNorm)
  let baseIdx = iIdx * 2u;
  let p0 = pts[baseIdx];
  let p1 = pts[baseIdx + 1u];

  let radius = uPoint.camRight.w;
  let worldPos = p0.xyz
    + uPoint.camRight.xyz * (corner.x * radius)
    + uPoint.camUp.xyz * (corner.y * radius);

  let mode = i32(uPoint.camUp.w + 0.5);
  var chosenCol = p1.rgb;
  if (mode == 1) {
    chosenCol = turboPalette(p1.w);
  } else if (mode == 2) {
    chosenCol = agePalette(p0.w);
  } else if (mode == 3) {
    let spanY = max(uPoint.extra.y - uPoint.extra.x, 0.25);
    let normY = (p0.y - uPoint.extra.x) / spanY;
    chosenCol = heightPalette(normY);
  }

  // Highlight newly fused causal frame voxels softly
  var fresh = 0.0;
  let hiNorm = uPoint.params.z;
  if (hiNorm >= 0.0) {
    let deltaF = abs(p0.w - hiNorm);
    fresh = (1.0 - smoothstep(0.0, 0.055, deltaF)) * uPoint.extra.w;
  }

  var res: PointVtxOut;
  res.clipPos = uPoint.vp * vec4f(worldPos, 1.0);
  res.uv = corner;
  res.baseCol = chosenCol;
  res.freshBoost = fresh;
  return res;
}

@fragment
fn fsMain(frag: PointVtxOut) -> @location(0) vec4f {
  let r2 = dot(frag.uv, frag.uv);
  if (r2 > 1.0) {
    discard;
  }

  // Soft spherical normal lighting on each circular voxel splat
  let nz = sqrt(max(0.0, 1.0 - r2));
  let sphN = normalize(vec3f(frag.uv.x * 0.62, frag.uv.y * 0.62, nz));
  let keyDir = normalize(vec3f(0.38, 0.56, 0.74));
  let fillDir = normalize(vec3f(-0.55, -0.20, 0.81));

  let ndl = max(0.0, dot(sphN, keyDir));
  let fill = max(0.0, dot(sphN, fillDir));
  let spec = pow(max(0.0, dot(sphN, normalize(keyDir + vec3f(0.0, 0.0, 1.0)))), 18.0);
  let rim = 1.0 - nz;

  // Work in approximate linear space, shade, then apply ACES Filmic tone mapping
  let linBase = pow(clamp(frag.baseCol, vec3f(0.0), vec3f(1.0)), vec3f(2.05));
  let shade = 0.54 + ndl * 0.58 + fill * 0.14;
  var hdr = linBase * shade + vec3f(0.045, 0.052, 0.065) * spec;

  // Subtle edge separation so dense voxel clusters read crisply
  let edgeDarken = 1.0 - 0.14 * smoothstep(0.55, 1.0, r2);
  hdr *= edgeDarken;

  // Subtle cyan rim accent on freshly fused voxels
  if (frag.freshBoost > 0.01) {
    let pulse = 0.65 + 0.35 * sin(uPoint.params.y * 5.0);
    hdr += vec3f(0.09, 0.34, 0.48) * frag.freshBoost * (0.28 + 0.72 * rim) * pulse;
  }

  let mapped = acesFilmic(hdr * 1.18);
  let displayCol = pow(clamp(mapped, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.08));
  return vec4f(displayCol, 1.0);
}
`;

export const LINE_WGSL = /* wgsl */ `
struct LineUniforms {
  vp: mat4x4f,
  params: vec4f, // x = timeSec, y = opacity, z = pad, w = pad
};

@group(0) @binding(0) var<uniform> uLine: LineUniforms;

struct LineVtxIn {
  @location(0) pos: vec3f,
  @location(1) col: vec4f,
};

struct LineVtxOut {
  @builtin(position) clipPos: vec4f,
  @location(0) col: vec4f,
};

@vertex
fn vsMain(vtx: LineVtxIn) -> LineVtxOut {
  var res: LineVtxOut;
  res.clipPos = uLine.vp * vec4f(vtx.pos, 1.0);
  res.col = vtx.col;
  return res;
}

@fragment
fn fsMain(frag: LineVtxOut) -> @location(0) vec4f {
  return vec4f(frag.col.rgb, frag.col.a * uLine.params.y);
}
`;
