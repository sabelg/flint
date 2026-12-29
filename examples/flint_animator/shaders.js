// Pure WebGPU WGSL Shaders for Flint Animator
// Strictly Tint-compliant, 16-byte aligned uniforms, zero unvalidated extensions.

export const CHAR_WGSL = /* wgsl */ `
struct CharUniforms {
  mvp: mat4x4f,
  model: mat4x4f,
  camPos: vec4f,
  matParams: vec4f, // x=roughness, y=metallic, z=emissive, w=alpha
  tint: vec4f,      // xyz=tintColor, w=ghostMode (0=solid, 1=ghost)
  extra: vec4f,     // x=celStrength, y=rimBoost, z=highlight, w=0
};

@group(0) @binding(0) var<uniform> u: CharUniforms;

struct VertexInput {
  @location(0) position: vec3f,
  @location(1) normal: vec3f,
  @location(2) color: vec3f,
};

struct VertexOutput {
  @builtin(position) clipPos: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNormal: vec3f,
  @location(2) color: vec3f,
};

const PI: f32 = 3.14159265359;

fn distributionGGX(NdotH: f32, roughness: f32) -> f32 {
  let a = roughness * roughness;
  let a2 = a * a;
  let denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 0.0001);
}

fn geometrySchlickGGX(NdotV: f32, roughness: f32) -> f32 {
  let r = roughness + 1.0;
  let k = (r * r) / 8.0;
  return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

fn geometrySmith(NdotV: f32, NdotL: f32, roughness: f32) -> f32 {
  return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
}

fn fresnelSchlick(cosTheta: f32, F0: vec3f) -> vec3f {
  return F0 + (vec3f(1.0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn acesFilm(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2));
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  let wp = u.model * vec4f(in.position, 1.0);
  out.clipPos = u.mvp * vec4f(in.position, 1.0);
  out.worldPos = wp.xyz;
  out.worldNormal = normalize((u.model * vec4f(in.normal, 0.0)).xyz);
  out.color = in.color;
  return out;
}

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) isFront: bool) -> @location(0) vec4f {
  let rawN = normalize(in.worldNormal);
  let N = select(-rawN, rawN, isFront);
  let V = normalize(u.camPos.xyz - in.worldPos);
  let NdotV = max(dot(N, V), 0.001);

  let roughness = clamp(u.matParams.x, 0.05, 1.0);
  let metallic = clamp(u.matParams.y, 0.0, 1.0);
  let emissive = max(u.matParams.z, 0.0);
  let alpha = clamp(u.matParams.w, 0.0, 1.0);

  // Onion-skin ghost rendering mode (translucent fresnel-edged silhouette)
  if (alpha < 0.99 || u.tint.w > 0.5) {
    let fresnel = pow(clamp(1.0 - NdotV, 0.0, 1.0), 2.2);
    let keyL = normalize(vec3f(0.5, 0.8, 0.4));
    let shade = 0.42 + 0.58 * max(dot(N, keyL), 0.0);
    let ghostCol = u.tint.rgb * (shade * 0.72 + fresnel * 1.35);
    let finalGhost = linearToSrgb(acesFilm(ghostCol));
    let ghostAlpha = clamp(alpha * (0.45 + 0.55 * fresnel), 0.05, 0.85);
    return vec4f(finalGhost, ghostAlpha);
  }

  let albedo = in.color * u.tint.rgb;
  let F0 = mix(vec3f(0.04), albedo, metallic);

  // Three-point studio rig
  let L_key = normalize(vec3f(2.4, 4.2, 3.0));
  let C_key = vec3f(2.35, 2.26, 2.12);

  let L_fill = normalize(vec3f(-3.2, 1.8, 1.6));
  let C_fill = vec3f(0.55, 0.72, 1.05);

  let L_rim = normalize(vec3f(-1.2, 2.6, -3.5));
  let C_rim = vec3f(0.55, 1.15, 1.65);

  // Key light: PBR GGX + stylized 2-tone cel band
  let H_key = normalize(V + L_key);
  let NdotL_key = max(dot(N, L_key), 0.0);
  let NdotH_key = max(dot(N, H_key), 0.0);
  let HdotV_key = max(dot(H_key, V), 0.0);

  let D = distributionGGX(NdotH_key, roughness);
  let G = geometrySmith(NdotV, NdotL_key, roughness);
  let F = fresnelSchlick(HdotV_key, F0);

  let kS = F;
  let kD = (vec3f(1.0) - kS) * (1.0 - metallic);

  // Crisp 2-tone cel modulation blended smoothly with Lambert
  let celBand = smoothstep(0.14, 0.24, NdotL_key) * 0.65 + smoothstep(0.52, 0.64, NdotL_key) * 0.35;
  let celMix = clamp(u.extra.x, 0.0, 1.0);
  let diffFactor = mix(NdotL_key, mix(NdotL_key, celBand, 0.48), celMix);

  let specular = (D * G * F) / max(4.0 * NdotV * NdotL_key, 0.001);
  var Lo = (kD * albedo / PI) * C_key * diffFactor + specular * C_key * NdotL_key;

  // Fill light (soft cool bounce)
  let NdotL_fill = max(dot(N, L_fill), 0.0);
  let H_fill = normalize(V + L_fill);
  let specFill = distributionGGX(max(dot(N, H_fill), 0.0), max(roughness, 0.22)) * 0.14;
  Lo += (kD * albedo / PI) * C_fill * (0.25 + 0.75 * NdotL_fill) + F0 * specFill * C_fill * NdotL_fill;

  // Back/Rim studio light
  let NdotL_rim = max(dot(N, L_rim), 0.0);
  let rimPower = pow(clamp(1.0 - NdotV, 0.0, 1.0), 3.0);
  let rimMask = rimPower * (0.35 + 0.65 * NdotL_rim) * (0.8 + 0.4 * u.extra.y);
  Lo += C_rim * rimMask * mix(vec3f(0.45), albedo, 0.35);

  // Hemisphere studio ambient + floor bounce
  let hemi = N.y * 0.5 + 0.5;
  let skyCol = vec3f(0.16, 0.22, 0.34);
  let groundCol = vec3f(0.08, 0.09, 0.12);
  let ambient = mix(groundCol, skyCol, hemi) * albedo * (1.0 - 0.55 * metallic);

  // Subtle metallic sky reflection for katana blade & armor
  let R = reflect(-V, N);
  let envReflect = mix(vec3f(0.09, 0.11, 0.16), vec3f(0.52, 0.66, 0.88), smoothstep(-0.2, 0.85, R.y));
  let envSpec = envReflect * F0 * (1.0 - roughness * 0.72) * (0.45 + 0.55 * metallic);

  var color = ambient + Lo + envSpec + in.color * emissive;
  // Subtle selection highlight if requested
  color += vec3f(0.12, 0.28, 0.42) * u.extra.z * (0.35 + 0.65 * rimPower);

  let mapped = linearToSrgb(acesFilm(color));
  return vec4f(mapped, 1.0);
}
`;

export const FLOOR_WGSL = /* wgsl */ `
struct FloorUniforms {
  vp: mat4x4f,
  camPos: vec4f,
  footL: vec4f,   // xyz=world pos, w=pinned (0 or 1)
  footR: vec4f,   // xyz=world pos, w=pinned (0 or 1)
  hips: vec4f,    // xyz=world pos, w=gridStrength
  extra: vec4f,   // x=time, y=dojoRadius, z=0, w=0
};

@group(0) @binding(0) var<uniform> u: FloorUniforms;

struct VertexOutput {
  @builtin(position) clipPos: vec4f,
  @location(0) worldPos: vec3f,
};

fn acesFilm(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2));
}

fn gridFactor(coord: vec2f, scale: f32, lineWidth: f32) -> f32 {
  let p = coord / scale;
  let grid = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec2f(0.0005));
  let line = min(grid.x, grid.y);
  return 1.0 - min(line / lineWidth, 1.0);
}

fn contactShadow(xz: vec2f, casterPos: vec3f, baseRadius: f32, maxDark: f32) -> f32 {
  let h = max(casterPos.y, 0.0);
  let r = baseRadius + h * 0.42;
  let d = length(xz - casterPos.xz) / max(r, 0.02);
  let falloff = exp(-d * d * 2.1);
  let heightAtten = 1.0 / (1.0 + h * 3.2);
  return falloff * heightAtten * maxDark;
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
  var positions = array<vec2f, 6>(
    vec2f(-12.0, -12.0),
    vec2f( 12.0, -12.0),
    vec2f( 12.0,  12.0),
    vec2f(-12.0, -12.0),
    vec2f( 12.0,  12.0),
    vec2f(-12.0,  12.0)
  );
  let xz = positions[vid];
  let wp = vec3f(xz.x, 0.0, xz.y);
  var out: VertexOutput;
  out.clipPos = u.vp * vec4f(wp, 1.0);
  out.worldPos = wp;
  return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
  let xz = in.worldPos.xz;
  let dist = length(xz);

  // Compute all screen-space derivatives in guaranteed uniform control flow before discard
  let gSubRaw = gridFactor(xz, 0.25, 1.05);
  let gMajRaw = gridFactor(xz, 1.0, 1.35);
  let fw = max(fwidth(xz), vec2f(0.001));

  // Radial vignette falloff for clean studio horizon
  let vignette = smoothstep(9.8, 1.2, dist);
  if (vignette <= 0.002) {
    discard;
  }

  // Base dark slate dojo mat with subtle radial sheen
  let centerGlow = exp(-dist * dist * 0.14);
  var col = mix(vec3f(0.015, 0.020, 0.032), vec3f(0.034, 0.044, 0.068), centerGlow);

  // Subtle dojo center mat rings (r=1.0m, r=2.0m)
  let ring1 = 1.0 - smoothstep(0.0, 0.014, abs(dist - 1.0));
  let ring2 = 1.0 - smoothstep(0.0, 0.018, abs(dist - 2.0));
  col += vec3f(0.05, 0.09, 0.15) * (ring1 * 0.45 + ring2 * 0.25);

  // Crisp decimeter (0.25m) and meter (1.0m) procedural grids
  let gSub = gSubRaw * smoothstep(5.8, 1.2, dist);
  let gMaj = gMajRaw * smoothstep(9.0, 1.5, dist);
  col = mix(col, vec3f(0.055, 0.075, 0.115), gSub * 0.42);
  col = mix(col, vec3f(0.095, 0.145, 0.225), gMaj * 0.72);

  // Subtle axis markers: +Z forward cyan, +X left coral
  let zAxis = (1.0 - smoothstep(0.0, fw.x * 1.8 + 0.008, abs(xz.x))) * smoothstep(-0.05, 0.15, xz.y) * smoothstep(4.5, 0.2, dist);
  let xAxis = (1.0 - smoothstep(0.0, fw.y * 1.8 + 0.008, abs(xz.y))) * smoothstep(-0.05, 0.15, xz.x) * smoothstep(4.5, 0.2, dist);
  col = mix(col, vec3f(0.14, 0.62, 0.92), zAxis * 0.72);
  col = mix(col, vec3f(0.88, 0.22, 0.36), xAxis * 0.68);

  // Analytical soft contact shadows under both feet + hips
  let shL = contactShadow(xz, u.footL.xyz, 0.17, 0.76);
  let shR = contactShadow(xz, u.footR.xyz, 0.17, 0.76);
  let shH = contactShadow(xz, u.hips.xyz, 0.38, 0.42);
  let totalShadow = clamp(max(max(shL, shR), shH) + 0.22 * min(shL + shR, 0.6), 0.0, 0.88);
  col *= (1.0 - totalShadow);

  // Glowing pin contact halo on the floor directly beneath pinned feet
  if (u.footL.w > 0.5) {
    let dL = length(xz - u.footL.xz);
    let haloL = (1.0 - smoothstep(0.0, 0.015, abs(dL - 0.12))) * 0.95 + exp(-dL * dL * 45.0) * 0.22;
    col += vec3f(0.12, 0.78, 0.98) * haloL;
  }
  if (u.footR.w > 0.5) {
    let dR = length(xz - u.footR.xz);
    let haloR = (1.0 - smoothstep(0.0, 0.015, abs(dR - 0.12))) * 0.95 + exp(-dR * dR * 45.0) * 0.22;
    col += vec3f(0.98, 0.26, 0.45) * haloR;
  }

  let mapped = linearToSrgb(acesFilm(col));
  return vec4f(mapped, vignette);
}
`;

export const LINE_WGSL = /* wgsl */ `
struct LineUniforms {
  vp: mat4x4f,
  params: vec4f, // x=opacityScale, y=depthBias, z=0, w=0
};

@group(0) @binding(0) var<uniform> u: LineUniforms;

struct VertexInput {
  @location(0) position: vec3f,
  @location(1) color: vec4f,
};

struct VertexOutput {
  @builtin(position) clipPos: vec4f,
  @location(0) color: vec4f,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
  var out: VertexOutput;
  var cp = u.vp * vec4f(in.position, 1.0);
  cp.z = cp.z - u.params.y * cp.w;
  out.clipPos = cp;
  out.color = in.color;
  return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
  let a = clamp(in.color.a * u.params.x, 0.0, 1.0);
  return vec4f(in.color.rgb, a);
}
`;

export const BG_WGSL = /* wgsl */ `
struct BgUniforms {
  params: vec4f, // x=aspect, y=gridMode, z=0, w=0
};

@group(0) @binding(0) var<uniform> u: BgUniforms;

struct VertexOutput {
  @builtin(position) clipPos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
  var pos = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0)
  );
  let p = pos[vid];
  var out: VertexOutput;
  out.clipPos = vec4f(p, 0.9999, 1.0);
  out.uv = p * 0.5 + 0.5;
  return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
  let centered = (in.uv - vec2f(0.5, 0.44)) * vec2f(max(u.params.x, 0.5), 1.0);
  let r = length(centered);
  let topCol = vec3f(0.051, 0.067, 0.098);
  let midCol = vec3f(0.075, 0.098, 0.145);
  let botCol = vec3f(0.039, 0.049, 0.072);
  var col = mix(botCol, topCol, smoothstep(0.0, 1.0, in.uv.y));
  col = mix(col, midCol, exp(-r * r * 2.2) * 0.72);
  return vec4f(col, 1.0);
}
`;
