// Flint Character Studio — WebGPU GPU-LBS (28-Bone) Principled BSDF & Cyclorama Shaders

export const BG_WGSL = /* wgsl */ `
struct FrameU {
  viewProj: mat4x4<f32>,
  camPos: vec4<f32>,
  lightDir: vec4<f32>,
  // x: renderMode (0=Principled PBR, 1=MatID, 2=SkinWeights), y: backdrop (0=White Studio, 1=Dark Studio), z: detailStr, w: wrinkleAmt
  params0: vec4<f32>,
  // x: time, y: selectedPartId, z: activeRough, w: activeMetal
  params1: vec4<f32>,
  // x: partId, y: partRough, z: partMetal, w: selectedHighlight
  partInfo: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FrameU;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) vid: u32) -> VSOut {
  var pts = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  var out: VSOut;
  let p = pts[vid];
  out.pos = vec4<f32>(p, 0.9999, 1.0);
  out.uv = p * 0.5 + vec2<f32>(0.5, 0.5);
  return out;
}

@fragment
fn fs_bg(in: VSOut) -> @location(0) vec4<f32> {
  let dark = u.params0.y > 0.5;
  let d = length((in.uv - vec2<f32>(0.5, 0.52)) * vec2<f32>(1.1, 1.0));
  if (dark) {
    let topC = vec3<f32>(0.085, 0.095, 0.125);
    let botC = vec3<f32>(0.045, 0.050, 0.068);
    let col = mix(botC, topC, in.uv.y) + vec3<f32>(0.055) * exp(-d * d * 2.5);
    return vec4<f32>(col, 1.0);
  }
  // Bright architectural white cyclorama studio matching Vesper / Motion Study
  let topW = vec3<f32>(0.965, 0.970, 0.980);
  let botW = vec3<f32>(0.885, 0.895, 0.912);
  let vig = smoothstep(1.05, 0.18, d);
  let col = mix(botW, topW, clamp(in.uv.y * 0.65 + vig * 0.35, 0.0, 1.0));
  return vec4<f32>(col, 1.0);
}
`;

export const FLOOR_WGSL = /* wgsl */ `
struct FrameU {
  viewProj: mat4x4<f32>,
  camPos: vec4<f32>,
  lightDir: vec4<f32>,
  params0: vec4<f32>,
  params1: vec4<f32>,
  partInfo: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FrameU;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldXZ: vec2<f32>,
};

@vertex
fn vs_floor(@builtin(vertex_index) vid: u32) -> VSOut {
  var quad = array<vec2<f32>, 6>(
    vec2<f32>(-2.2, -2.2), vec2<f32>( 2.2, -2.2), vec2<f32>( 2.2,  2.2),
    vec2<f32>(-2.2, -2.2), vec2<f32>( 2.2,  2.2), vec2<f32>(-2.2,  2.2)
  );
  let xz = quad[vid];
  var out: VSOut;
  out.pos = u.viewProj * vec4<f32>(xz.x, 0.0, xz.y, 1.0);
  out.worldXZ = xz;
  return out;
}

@fragment
fn fs_floor(in: VSOut) -> @location(0) vec4<f32> {
  let dark = u.params0.y > 0.5;
  let r = length(in.worldXZ);
  let fade = smoothstep(1.9, 0.15, r);
  // Subtle contact shadow right beneath Vesper's boots + studio calibration ring
  let shadow = exp(-dot(in.worldXZ, in.worldXZ) * 14.5) * 0.34;
  let gx = abs(fract(in.worldXZ.x * 2.0 + 0.5) - 0.5);
  let gz = abs(fract(in.worldXZ.y * 2.0 + 0.5) - 0.5);
  let grid = (1.0 - smoothstep(0.012, 0.025, min(gx, gz))) * 0.12 * fade;
  if (dark) {
    let base = vec3<f32>(0.068, 0.074, 0.095) * (1.0 - shadow) + vec3<f32>(0.22, 0.30, 0.45) * grid;
    return vec4<f32>(base, fade * 0.85);
  }
  let base = vec3<f32>(0.915, 0.922, 0.935) * (1.0 - shadow) - vec3<f32>(0.10) * grid;
  return vec4<f32>(base, clamp(shadow * 2.4 + grid * 1.4, 0.0, 0.92));
}
`;

export const SKINNED_PBR_WGSL = /* wgsl */ `
struct FrameU {
  viewProj: mat4x4<f32>,
  camPos: vec4<f32>,
  lightDir: vec4<f32>,
  params0: vec4<f32>,
  params1: vec4<f32>,
  partInfo: vec4<f32>,
};

struct BonePalette {
  mats: array<mat4x4<f32>, 28>,
};

@group(0) @binding(0) var<uniform> u: FrameU;
@group(0) @binding(1) var<uniform> bones: BonePalette;

struct VSIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) col: vec4<f32>,
  @location(4) joints: vec4<f32>,
  @location(5) weights: vec4<f32>,
};

struct VSOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNrm: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) col: vec4<f32>,
  @location(4) weights: vec4<f32>,
  @location(5) joints: vec4<f32>,
};

@vertex
fn vs_skinned(in: VSIn) -> VSOut {
  let j0 = u32(clamp(in.joints.x + 0.5, 0.0, 27.0));
  let j1 = u32(clamp(in.joints.y + 0.5, 0.0, 27.0));
  let j2 = u32(clamp(in.joints.z + 0.5, 0.0, 27.0));
  let j3 = u32(clamp(in.joints.w + 0.5, 0.0, 27.0));

  let m0 = bones.mats[j0];
  let m1 = bones.mats[j1];
  let m2 = bones.mats[j2];
  let m3 = bones.mats[j3];

  let p4 = vec4<f32>(in.pos, 1.0);
  let n4 = vec4<f32>(in.nrm, 0.0);

  let wp = (m0 * p4) * in.weights.x + (m1 * p4) * in.weights.y + (m2 * p4) * in.weights.z + (m3 * p4) * in.weights.w;
  let wn = normalize(((m0 * n4) * in.weights.x + (m1 * n4) * in.weights.y + (m2 * n4) * in.weights.z + (m3 * n4) * in.weights.w).xyz);

  var out: VSOut;
  out.clipPos = u.viewProj * vec4<f32>(wp.xyz, 1.0);
  out.worldPos = wp.xyz;
  out.worldNrm = wn;
  out.uv = in.uv;
  out.col = in.col;
  out.weights = in.weights;
  out.joints = in.joints;
  return out;
}

fn hash21(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn micro_noise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let s = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), s.x),
    mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), s.x),
    s.y
  );
}

@fragment
fn fs_skinned(in: VSOut, @builtin(front_facing) isFront: bool) -> @location(0) vec4<f32> {
  let mode = i32(u.params0.x + 0.5);
  let partId = i32(u.partInfo.x + 0.5);
  let N0 = normalize(in.worldNrm) * select(-1.0, 1.0, isFront);
  let V = normalize(u.camPos.xyz - in.worldPos);
  let L = normalize(u.lightDir.xyz);

  if (mode == 1) {
    // 8-Part MatID Inspector
    var pal = array<vec3<f32>, 8>(
      vec3<f32>(0.95, 0.72, 0.58), // 0 Face
      vec3<f32>(0.42, 0.54, 0.96), // 1 Short Bob
      vec3<f32>(0.36, 0.80, 0.72), // 2 Cropped Top
      vec3<f32>(0.96, 0.68, 0.28), // 3 Shoulder Straps
      vec3<f32>(0.92, 0.62, 0.52), // 4 Body Skin
      vec3<f32>(0.88, 0.42, 0.64), // 5 Leather Gloves
      vec3<f32>(0.58, 0.52, 0.90), // 6 Trousers
      vec3<f32>(0.34, 0.76, 0.48)  // 7 Combat Boots
    );
    let shade = 0.35 + 0.65 * clamp(dot(N0, L) * 0.6 + 0.4, 0.0, 1.0);
    return vec4<f32>(pal[clamp(partId, 0, 7)] * shade, 1.0);
  }

  if (mode == 2) {
    // GPU-LBS Skinning Weight Heatmap (Blue=rigid single bone, Warm Gold=smooth dual-bone joint blend)
    let blend = clamp(min(in.weights.x, in.weights.y) * 2.0, 0.0, 1.0);
    let boneHue = fract(in.joints.x * 0.137);
    let baseC = mix(vec3<f32>(0.18, 0.45 + boneHue * 0.35, 0.88), vec3<f32>(1.0, 0.68, 0.18), blend);
    let shade = 0.35 + 0.65 * clamp(dot(N0, L) * 0.55 + 0.45, 0.0, 1.0);
    return vec4<f32>(baseC * shade, 1.0);
  }

  // Mode 0: Principled BSDF with Procedural Detail Pass (Noise -> Color Ramp -> Mix) + DECA Wrinkles + Hair Sheen
  let detailStr = u.params0.z;
  let wrinkleAmt = u.params0.w;
  var rough = u.partInfo.y;
  var metallic = u.partInfo.z;
  var albedo = pow(clamp(in.col.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));

  // Procedural leather / fabric micro-grain driven by Detail Strength slider
  let grainFreq = select(58.0, 115.0, partId == 5 || partId == 7 || partId == 3);
  let nVal = micro_noise(in.uv * grainFreq + in.worldPos.xy * 18.0);
  let microBump = (nVal - 0.5) * detailStr;
  if (partId == 2 || partId == 5 || partId == 6 || partId == 7 || partId == 3) {
    rough = clamp(rough + microBump * 0.22, 0.08, 0.96);
    albedo *= 1.0 + microBump * 0.14;
  }

  // DECA expression micro-wrinkle normal perturbation on face
  var N = N0;
  if (partId == 0 && wrinkleAmt > 0.01) {
    let wWave = sin(in.uv.y * 95.0) * sin(in.uv.x * 48.0) * wrinkleAmt * 0.055;
    N = normalize(N + vec3<f32>(wWave, wWave * 0.7, 0.0));
  }

  let ao = mix(0.48, 1.0, in.col.a);
  let L2 = normalize(vec3<f32>(-0.78, 0.35, 0.42));
  let L3 = normalize(vec3<f32>(0.15, 0.72, -0.82));

  let ndv = max(dot(N, V), 0.001);
  let ndl = max(dot(N, L), 0.0);
  let H = normalize(L + V);
  let ndh = max(dot(N, H), 0.0);
  let vdh = max(dot(V, H), 0.0);

  let a = max(rough * rough, 0.04);
  let a2 = a * a;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / max(3.14159265 * denom * denom, 0.0001);
  let k = (rough + 1.0) * (rough + 1.0) / 8.0;
  let G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  let F0 = mix(vec3<f32>(0.04), albedo, metallic);
  let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - vdh, 5.0);
  let spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);

  let isSkin = (partId == 0 || partId == 4);
  let wrap = select(ndl, clamp((dot(N, L) + 0.35) / 1.35, 0.0, 1.0), isSkin);
  let sssTint = select(vec3<f32>(1.0), mix(vec3<f32>(1.10, 0.85, 0.78), vec3<f32>(1.0), ndl), isSkin);

  let kd = (vec3<f32>(1.0) - F) * (1.0 - metallic);
  var col = (kd * albedo * sssTint * wrap + spec * ndl) * vec3<f32>(1.65, 1.60, 1.54);

  // Kajiya-Kay anisotropic sheen on Short Bob hair
  if (partId == 1) {
    let hairBand = pow(clamp(1.0 - abs(dot(N, normalize(vec3<f32>(0.15, 0.90, 0.40))) - 0.45), 0.0, 1.0), 14.0);
    col += vec3<f32>(0.12, 0.14, 0.20) * hairBand * (0.4 + 0.6 * ndl);
  }

  let fill = max(dot(N, L2), 0.0) * 0.45 * vec3<f32>(0.85, 0.92, 1.05);
  let rim = pow(1.0 - ndv, 3.0) * max(dot(N, L3) * 0.5 + 0.5, 0.0) * 0.55 * vec3<f32>(0.82, 0.90, 1.0);
  let hemi = mix(vec3<f32>(0.16, 0.16, 0.18), vec3<f32>(0.34, 0.36, 0.40), N.y * 0.5 + 0.5);
  col += albedo * (fill + hemi) * ao + rim;

  // Subtle blue-orange viewport selection rim when inspecting a specific Outliner part
  if (u.partInfo.w > 0.5) {
    let selRim = pow(1.0 - ndv, 2.6);
    col += vec3<f32>(0.28, 0.56, 1.0) * selRim * 0.42;
  }

  // ACES Filmic Tone Mapping
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  return vec4<f32>(pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}
`;
