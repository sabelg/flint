// Flint Engine v5 — Joe Higan Bust Custom WGSL Shaders
// 5 Modes: Graphite Pencil Cross-Hatch, Seinen Anime Cel, Split Sketch<->PBR, Studio PBR, Part MatID

export const BG_WGSL = /* wgsl */ `
struct Uniforms {
  viewProj: mat4x4<f32>,
  model: mat4x4<f32>,
  camPos: vec4<f32>,
  lightDir: vec4<f32>,
  // x: mode (0=pencil, 1=cel, 2=split, 3=pbr, 4=matid), y: hatchDensity, z: outlineWidth, w: paperGrain
  params0: vec4<f32>,
  // x: splitX (0..1), y: time, z: pbrFinish (0=color, 1=clay, 2=bronze), w: hairWind
  params1: vec4<f32>,
  // x: partId, y: roughness, z: canvasW, w: canvasH
  partInfo: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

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

fn hash21(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn paper_bg(uv: vec2<f32>, fragXY: vec2<f32>, grainAmt: f32) -> vec3<f32> {
  let d = length((uv - vec2<f32>(0.5, 0.52)) * vec2<f32>(1.15, 1.0));
  let vig = smoothstep(0.95, 0.15, d);
  let base = mix(vec3<f32>(0.835, 0.822, 0.798), vec3<f32>(0.938, 0.930, 0.912), vig);
  let g1 = hash21(floor(fragXY * 0.85));
  let g2 = hash21(floor(fragXY * 0.35) + vec2<f32>(17.3, 41.1));
  let tooth = ((g1 * 0.65 + g2 * 0.35) - 0.5) * 0.055 * grainAmt;
  return clamp(base + vec3<f32>(tooth, tooth * 0.96, tooth * 0.90), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn studio_bg(uv: vec2<f32>) -> vec3<f32> {
  let topC = vec3<f32>(0.068, 0.082, 0.118);
  let midC = vec3<f32>(0.115, 0.135, 0.185);
  let botC = vec3<f32>(0.045, 0.052, 0.075);
  let rad = length((uv - vec2<f32>(0.5, 0.54)) * vec2<f32>(1.2, 1.0));
  let glow = exp(-rad * rad * 2.8) * 0.085;
  var col = mix(botC, topC, uv.y);
  col = mix(col, midC, clamp(1.0 - rad * 1.15, 0.0, 1.0) * 0.65);
  return col + vec3<f32>(glow * 0.75, glow * 0.88, glow * 1.15);
}

@fragment
fn fs_bg(in: VSOut) -> @location(0) vec4<f32> {
  let mode = i32(u.params0.x + 0.5);
  let grain = u.params0.w;
  if (mode == 0) {
    return vec4<f32>(paper_bg(in.uv, in.pos.xy, grain), 1.0);
  }
  if (mode == 2) {
    let sx = u.params1.x;
    if (in.uv.x < sx) {
      return vec4<f32>(paper_bg(in.uv, in.pos.xy, grain), 1.0);
    }
    return vec4<f32>(studio_bg(in.uv), 1.0);
  }
  return vec4<f32>(studio_bg(in.uv), 1.0);
}
`;

export const OUTLINE_WGSL = /* wgsl */ `
struct Uniforms {
  viewProj: mat4x4<f32>,
  model: mat4x4<f32>,
  camPos: vec4<f32>,
  lightDir: vec4<f32>,
  params0: vec4<f32>,
  params1: vec4<f32>,
  partInfo: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VSIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) col: vec4<f32>,
};

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) screenX: f32,
};

fn animate_pos(p: vec3<f32>, partId: i32, time: f32, wind: f32) -> vec3<f32> {
  var outP = p;
  if (partId == 4 && wind > 0.001) {
    let tip = clamp((p.y - 0.30) / 0.16, 0.0, 1.0);
    let w = tip * tip * wind * 0.0065;
    outP.x += sin(time * 2.8 + p.z * 18.0 + p.y * 10.0) * w;
    outP.z += cos(time * 2.3 + p.x * 16.0) * w * 0.65;
  }
  return outP;
}

@vertex
fn vs_outline(in: VSIn) -> VSOut {
  let partId = i32(u.partInfo.x + 0.5);
  let animP = animate_pos(in.pos, partId, u.params1.y, u.params1.w);
  let wp = (u.model * vec4<f32>(animP, 1.0)).xyz;
  let wn = normalize((u.model * vec4<f32>(in.nrm, 0.0)).xyz);
  let dist = length(u.camPos.xyz - wp);
  var scale = u.params0.z * 0.0020 * clamp(dist / 0.68, 0.55, 1.85);
  if (partId == 1 || partId == 2) {
    scale *= 0.45; // Crisp fine contours on eyes and brows
  }
  let extruded = wp + wn * scale;
  let clip = u.viewProj * vec4<f32>(extruded, 1.0);
  var out: VSOut;
  out.pos = clip;
  out.screenX = (clip.x / max(clip.w, 0.0001)) * 0.5 + 0.5;
  return out;
}

@fragment
fn fs_outline(in: VSOut) -> @location(0) vec4<f32> {
  let mode = i32(u.params0.x + 0.5);
  if (mode == 2 && in.screenX > u.params1.x) {
    discard;
  }
  if (mode == 0 || mode == 2) {
    // Rich mechanical-pencil graphite line
    return vec4<f32>(0.11, 0.11, 0.125, 1.0);
  }
  // Deep manga ink contour for Cel mode
  return vec4<f32>(0.055, 0.06, 0.085, 1.0);
}
`;

export const SURFACE_WGSL = /* wgsl */ `
struct Uniforms {
  viewProj: mat4x4<f32>,
  model: mat4x4<f32>,
  camPos: vec4<f32>,
  lightDir: vec4<f32>,
  params0: vec4<f32>,
  params1: vec4<f32>,
  partInfo: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VSIn {
  @location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) col: vec4<f32>,
};

struct VSOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNrm: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) col: vec4<f32>,
  @location(4) localPos: vec3<f32>,
};

fn animate_pos(p: vec3<f32>, partId: i32, time: f32, wind: f32) -> vec3<f32> {
  var outP = p;
  if (partId == 4 && wind > 0.001) {
    let tip = clamp((p.y - 0.30) / 0.16, 0.0, 1.0);
    let w = tip * tip * wind * 0.0065;
    outP.x += sin(time * 2.8 + p.z * 18.0 + p.y * 10.0) * w;
    outP.z += cos(time * 2.3 + p.x * 16.0) * w * 0.65;
  }
  return outP;
}

@vertex
fn vs_main(in: VSIn) -> VSOut {
  let partId = i32(u.partInfo.x + 0.5);
  let animP = animate_pos(in.pos, partId, u.params1.y, u.params1.w);
  let wp = u.model * vec4<f32>(animP, 1.0);
  let wn = normalize((u.model * vec4<f32>(in.nrm, 0.0)).xyz);
  var out: VSOut;
  out.clipPos = u.viewProj * wp;
  out.worldPos = wp.xyz;
  out.worldNrm = wn;
  out.uv = in.uv;
  out.col = in.col;
  out.localPos = animP;
  return out;
}

fn hash21(p: vec2<f32>) -> f32 {
  var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn noise2(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let s = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn hatch_line(coord: f32, freq: f32, thickness: f32, jitter: f32) -> f32 {
  let phase = fract(coord * freq + jitter * 0.18);
  let d = abs(phase - 0.5) * 2.0;
  return 1.0 - smoothstep(thickness * 0.45, thickness, d);
}

// Mode 0: Graphite Mechanical-Pencil Sketch Shader (faithful to uploaded Joe Higan drawing)
fn shade_graphite_pencil(in: VSOut, N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, partId: i32) -> vec3<f32> {
  let hatchDensity = u.params0.y;
  let grainAmt = u.params0.w;
  let bakedAO = in.col.a;
  let baseLuma = dot(in.col.rgb, vec3<f32>(0.299, 0.587, 0.114));

  let ndl = clamp(dot(N, L) * 0.55 + 0.45, 0.0, 1.0);
  let ndv = clamp(abs(dot(N, V)), 0.0, 1.0);

  let frag = in.clipPos.xy;
  let paperNoise = (noise2(frag * 0.28) - 0.5) * 0.05 * grainAmt;
  let paper = vec3<f32>(0.935, 0.927, 0.908) + vec3<f32>(paperNoise);
  let graphite = vec3<f32>(0.135, 0.138, 0.152);
  let softLead = vec3<f32>(0.34, 0.345, 0.365);

  let jitter = noise2(frag * 0.06 + in.localPos.xy * 18.0);
  let freq = 0.20 * hatchDensity;

  // Sketch-faithful directional pencil strokes per anatomical part
  var inkMask = 0.0;
  var tone = clamp(ndl * 0.72 + 0.28, 0.0, 1.0) * bakedAO;

  if (partId == 4) {
    // Hair: crisp vertical parallel graphite strokes running up every spike!
    let sx = frag.x + N.x * 9.0 + sin(frag.y * 0.025) * 1.4;
    let vStroke1 = hatch_line(sx, freq * 1.18, 0.46, jitter);
    let vStroke2 = hatch_line(sx + 2.3, freq * 0.62, 0.36, jitter * 1.3);
    // Light grey graphite base wash + vertical pencil lines
    let hairWash = mix(0.28, 0.14, clamp(ndl * 0.7 + (in.localPos.y - 0.26) * 1.8, 0.0, 1.0));
    inkMask = hairWash + vStroke1 * 0.34 + vStroke2 * 0.18;
    // Darker roots near bangs & crown creases
    inkMask += (1.0 - bakedAO) * 0.26;
  } else if (partId == 1 || partId == 2) {
    // Eyes, lashes & furrowed brows: crisp dark graphite fills with bright sclera & catchlights!
    let darkFill = clamp(1.0 - baseLuma * 1.15, 0.0, 1.0);
    let browStroke = hatch_line(frag.x * 0.7 + frag.y * 0.7, freq * 1.4, 0.55, jitter);
    inkMask = darkFill * 0.92 + (1.0 - bakedAO) * browStroke * 0.25;
  } else if (partId == 6) {
    // Hoodie collar: bold diagonal drapery hatching + dense dark cross-hatch inside neck pockets!
    let d1 = hatch_line(frag.x * 0.85 - frag.y * 0.52, freq * 0.85, 0.40, jitter);
    let d2 = hatch_line(frag.x * 0.58 + frag.y * 0.82, freq * 0.95, 0.44, jitter);
    let pocketDark = clamp((0.52 - bakedAO) * 2.2, 0.0, 1.0);
    let wash = mix(0.08, 0.22, 1.0 - ndl);
    inkMask = wash + d1 * (0.28 + (1.0 - ndl) * 0.24) + d2 * (pocketDark * 0.62 + max(0.0, 0.48 - tone) * 0.45);
  } else {
    // Face, Ears & Neck: clean white paper on lit cheeks/forehead, crisp diagonal hatching in exact shadow pockets!
    let d1 = hatch_line(frag.x * 0.84 + frag.y * 0.54, freq * 1.05, 0.40, jitter);
    let d2 = hatch_line(frag.x * 0.48 - frag.y * 0.88, freq * 1.12, 0.42, jitter);
    let shadowAmt = clamp(1.0 - tone, 0.0, 1.0);
    // Preserve crisp dark features painted into face color (mouth line, lash rim, nostrils, stubble)
    let featDark = clamp((0.68 - baseLuma) * 2.1, 0.0, 1.0);
    let hatch1 = smoothstep(0.24, 0.55, shadowAmt) * d1 * 0.52;
    let hatch2 = smoothstep(0.50, 0.80, shadowAmt) * d2 * 0.48;
    inkMask = featDark * 0.86 + hatch1 + hatch2 + shadowAmt * 0.09;
  }

  // Crisp internal Fresnel pencil contour linework (nose ridge, jawline, cheekbones, collar roll)
  let edgeLine = (1.0 - smoothstep(0.14, 0.34, ndv)) * (0.45 + 0.35 * u.params0.z);
  inkMask = clamp(inkMask + edgeLine * 0.72, 0.0, 1.0);

  let leadCol = mix(softLead, graphite, smoothstep(0.32, 0.82, inkMask));
  return mix(paper, leadCol, inkMask);
}

// Mode 1: Seinen Anime Cel Shader (Ninja Kamui style)
fn shade_anime_cel(in: VSOut, N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, partId: i32) -> vec3<f32> {
  let ndl = dot(N, L);
  let ndv = clamp(dot(N, V), 0.0, 1.0);
  let H = normalize(L + V);
  let ndh = clamp(dot(N, H), 0.0, 1.0);
  let ao = mix(0.58, 1.0, in.col.a);

  let litBand = smoothstep(0.06, 0.12, ndl * ao);
  let midBand = smoothstep(-0.28, -0.20, ndl * ao);
  let shadowTint = select(vec3<f32>(0.54, 0.52, 0.68), vec3<f32>(0.68, 0.54, 0.58), partId == 0 || partId == 3 || partId == 5);
  let deepTint = vec3<f32>(0.34, 0.35, 0.48);

  var col = in.col.rgb * mix(deepTint, mix(shadowTint, vec3<f32>(1.04, 1.02, 1.0), litBand), midBand);

  // Kajiya-Kay styled anime hair specular halo band
  if (partId == 4) {
    let band = smoothstep(0.76, 0.84, 1.0 - abs(dot(N, normalize(vec3<f32>(0.15, 0.88, 0.45))) - 0.52));
    let specMask = smoothstep(0.15, 0.35, ndl);
    col += vec3<f32>(0.18, 0.22, 0.32) * band * specMask;
  } else if (partId == 1) {
    col += vec3<f32>(0.45) * pow(ndh, 48.0);
  }

  // Dramatic cool rim kicklight
  let rim = smoothstep(0.58, 0.72, 1.0 - ndv) * smoothstep(-0.2, 0.5, dot(N, normalize(vec3<f32>(-L.x, 0.35, -0.55))));
  col += vec3<f32>(0.30, 0.48, 0.78) * rim * 0.45;
  return col;
}

// Mode 3: Cook-Torrance Studio PBR (Anime Color / ZBrush Clay / Graphite Bronze)
fn shade_studio_pbr(in: VSOut, N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, partId: i32) -> vec3<f32> {
  let finish = i32(u.params1.z + 0.5);
  // Convert sRGB vertex colors to linear light before PBR shading so skin stays warm & hoodie stays deep charcoal!
  var albedo = pow(clamp(in.col.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
  var rough = u.partInfo.y;
  var metallic = 0.02;

  if (finish == 1) {
    // Sculptor warm ZBrush chavant clay
    albedo = pow(mix(vec3<f32>(0.42, 0.29, 0.22), vec3<f32>(0.68, 0.52, 0.42), in.col.a), vec3<f32>(2.2));
    rough = 0.52;
    metallic = 0.0;
  } else if (finish == 2) {
    // Museum graphite-bronze statue patina
    albedo = pow(mix(vec3<f32>(0.16, 0.13, 0.10), vec3<f32>(0.52, 0.42, 0.30), in.col.a), vec3<f32>(2.2));
    rough = 0.30;
    metallic = 0.85;
  }

  let ao = mix(0.42, 1.0, in.col.a);
  let L2 = normalize(vec3<f32>(-0.75, 0.28, 0.35)); // Cool fill
  let L3 = normalize(vec3<f32>(-0.25, 0.65, -0.82)); // Studio rim

  let ndv = max(dot(N, V), 0.001);
  let ndl = max(dot(N, L), 0.0);
  let H = normalize(L + V);
  let ndh = max(dot(N, H), 0.0);
  let vdh = max(dot(V, H), 0.0);

  let a = max(rough * rough, 0.04);
  let a2 = a * a;
  let denom = (ndh * ndh * (a2 - 1.0) + 1.0);
  let D = a2 / max(3.14159265 * denom * denom, 0.0001);
  let k = (rough + 1.0) * (rough + 1.0) / 8.0;
  let G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  let F0 = mix(vec3<f32>(0.04), albedo, metallic);
  let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - vdh, 5.0);
  let spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);

  // Subtle skin subsurface wrap for face/ears/neck in color finish
  let isSkin = (partId == 0 || partId == 3 || partId == 5) && finish == 0;
  let wrap = select(ndl, clamp((dot(N, L) + 0.35) / 1.35, 0.0, 1.0), isSkin);
  let sssTint = select(vec3<f32>(1.0), mix(vec3<f32>(1.10, 0.84, 0.78), vec3<f32>(1.0), ndl), isSkin);

  let kd = (vec3<f32>(1.0) - F) * (1.0 - metallic);
  var col = (kd * albedo * sssTint * wrap + spec * ndl) * vec3<f32>(1.55, 1.48, 1.38);

  // Cool sky fill + studio rim + hemisphere ambient
  let fill = max(dot(N, L2), 0.0) * 0.32 * vec3<f32>(0.65, 0.80, 1.05);
  let rim = pow(1.0 - ndv, 3.0) * max(dot(N, L3) * 0.5 + 0.5, 0.0) * 0.52 * vec3<f32>(0.58, 0.76, 1.0);
  let hemi = mix(vec3<f32>(0.06, 0.06, 0.09), vec3<f32>(0.18, 0.21, 0.28), N.y * 0.5 + 0.5);
  col += albedo * (fill + hemi) * ao + rim;

  // ACES Filmic Tone Mapping
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  return pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
}

// Mode 4: Deterministic 7-Part MatID + Normal Inspector
fn shade_matid(N: vec3<f32>, L: vec3<f32>, partId: i32) -> vec3<f32> {
  var palette = array<vec3<f32>, 7>(
    vec3<f32>(0.94, 0.72, 0.58), // 0 head_face
    vec3<f32>(0.36, 0.86, 0.96), // 1 eyes_and_lids
    vec3<f32>(0.98, 0.66, 0.28), // 2 brows
    vec3<f32>(0.92, 0.52, 0.66), // 3 ears
    vec3<f32>(0.48, 0.56, 0.98), // 4 hair_spikes
    vec3<f32>(0.42, 0.84, 0.64), // 5 neck_traps
    vec3<f32>(0.64, 0.48, 0.88)  // 6 hoodie_collar
  );
  let base = palette[clamp(partId, 0, 6)];
  let shade = 0.35 + 0.65 * clamp(dot(N, L) * 0.6 + 0.4, 0.0, 1.0);
  return base * shade;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
  let N = normalize(in.worldNrm);
  let V = normalize(u.camPos.xyz - in.worldPos);
  let L = normalize(u.lightDir.xyz);
  let mode = i32(u.params0.x + 0.5);
  let partId = i32(u.partInfo.x + 0.5);

  var col = vec3<f32>(0.0);
  if (mode == 0) {
    col = shade_graphite_pencil(in, N, V, L, partId);
  } else if (mode == 1) {
    col = shade_anime_cel(in, N, V, L, partId);
  } else if (mode == 2) {
    let sx = in.clipPos.x / max(u.partInfo.z, 1.0);
    let splitX = u.params1.x;
    if (abs(sx - splitX) < 0.0022) {
      return vec4<f32>(0.37, 0.66, 1.0, 1.0);
    }
    if (sx < splitX) {
      col = shade_graphite_pencil(in, N, V, L, partId);
    } else {
      col = shade_studio_pbr(in, N, V, L, partId);
    }
  } else if (mode == 3) {
    col = shade_studio_pbr(in, N, V, L, partId);
  } else {
    col = shade_matid(N, L, partId);
  }

  return vec4<f32>(col, 1.0);
}
`;
