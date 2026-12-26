// Flint Pascal — Photorealistic WebGPU PBR + 2K PCF Sun Shadows + 4x MSAA + Procedural Architectural Textures + Misty Forest Lake (Zero Three.js)

const WGSL_SHADER = /* wgsl */ `
struct Uniforms {
  vp: mat4x4<f32>,
  lightVP: mat4x4<f32>,
  invVp: mat4x4<f32>,
  camPos: vec4<f32>,     // xyz = cam, w = timeSec
  sunDir: vec4<f32>,     // xyz = normalized sun dir, w = sun intensity
  sunCol: vec4<f32>,     // rgb = warm/cool sun tint, w = isLightTheme (1=studio, 0=dark)
  envParams: vec4<f32>,  // x = hasLake (0/1), y = mistDensity, z = edgeOpacity, w = scanOpacity
};
@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var shadowMap: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;

// ---- Fast deterministic 2D procedural value noise + FBM (strict WGSL types) ----
fn hash21(p: vec2<f32>) -> f32 {
  var q = fract(p * vec2<f32>(123.34, 456.21));
  q += vec2<f32>(dot(q, q + vec2<f32>(45.32)));
  return fract(q.x * q.y);
}

fn vnoise2(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p: vec2<f32>) -> f32 {
  var v = 0.0;
  var a = 0.5;
  var q = p;
  for (var k = 0; k < 3; k++) {
    v += a * vnoise2(q);
    q = q * 2.03 + vec2<f32>(13.7, 7.3);
    a *= 0.5;
  }
  return v;
}

// ---- 9-tap soft PCF Directional Sun Shadow Map lookup (uniform control flow) ----
fn sampleShadowPCF(wpos: vec3<f32>, N: vec3<f32>) -> f32 {
  let L = normalize(U.sunDir.xyz);
  let ndl = max(dot(N, L), 0.0);
  let biasedPos = wpos + N * mix(0.045, 0.015, ndl) + L * 0.015;
  let lclip = U.lightVP * vec4<f32>(biasedPos, 1.0);
  let ndc = lclip.xyz / max(lclip.w, 1e-5);
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let depth = ndc.z - 0.0012;
  let texel = 1.65 / 2048.0;

  var acc = 0.0;
  acc += textureSampleCompare(shadowMap, shadowSampler, uv + vec2<f32>(-texel, -texel), depth);
  acc += textureSampleCompare(shadowMap, shadowSampler, uv + vec2<f32>(0.0,    -texel), depth);
  acc += textureSampleCompare(shadowMap, shadowSampler, uv + vec2<f32>( texel, -texel), depth);
  acc += textureSampleCompare(shadowMap, shadowSampler, uv + vec2<f32>(-texel,  0.0  ), depth);
  acc += textureSampleCompare(shadowMap, shadowSampler, uv,                             depth);
  acc += textureSampleCompare(shadowMap, shadowSampler, uv + vec2<f32>( texel,  0.0  ), depth);
  acc += textureSampleCompare(shadowMap, shadowSampler, uv + vec2<f32>(-texel,  texel), depth);
  acc += textureSampleCompare(shadowMap, shadowSampler, uv + vec2<f32>(0.0,     texel), depth);
  acc += textureSampleCompare(shadowMap, shadowSampler, uv + vec2<f32>( texel,  texel), depth);

  let inBounds = step(0.002, uv.x) * step(uv.x, 0.998) * step(0.002, uv.y) * step(uv.y, 0.998) * step(0.0, depth) * step(depth, 1.0);
  return mix(1.0, acc / 9.0, inBounds);
}

fn ggxSpec(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32, F0: vec3<f32>) -> vec3<f32> {
  let H = normalize(V + L);
  let ndh = max(dot(N, H), 0.0);
  let ndv = max(dot(N, V), 0.001);
  let ndl = max(dot(N, L), 0.001);
  let hdv = max(dot(H, V), 0.0);
  let a = roughness * roughness;
  let a2 = max(a * a, 0.002);
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159265 * denom * denom);
  let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
  let G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - hdv, 5.0);
  return (D * G * F) / (4.0 * ndv * ndl + 0.001);
}

fn acesFilmic(x: vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + vec3<f32>(0.03))) / (x * (2.43 * x + vec3<f32>(0.59)) + vec3<f32>(0.14)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn evalMorningSky(dir: vec3<f32>) -> vec3<f32> {
  let d = normalize(dir);
  let h = pow(clamp(d.y, 0.0, 1.0), 0.52);
  let hor = vec3<f32>(0.84, 0.87, 0.89);
  let zen = vec3<f32>(0.52, 0.64, 0.76);
  var sky = mix(hor, zen, h);
  let L = normalize(U.sunDir.xyz);
  let sunD = max(dot(d, L), 0.0);
  sky += U.sunCol.rgb * (pow(sunD, 90.0) * 1.45 + pow(sunD, 10.0) * 0.28);
  // Soft distant misty forest tree line silhouette along horizon!
  if (d.y > -0.02 && d.y < 0.14) {
    let ang = atan2(d.z, d.x);
    let treeH = 0.045 + 0.045 * fbm2(vec2<f32>(ang * 14.0, 3.2)) + 0.02 * vnoise2(vec2<f32>(ang * 42.0, 1.7));
    let sil = smoothstep(treeH + 0.012, treeH - 0.008, d.y);
    let forestCol = mix(vec3<f32>(0.36, 0.42, 0.44), hor, 0.52);
    sky = mix(sky, forestCol, sil * 0.72);
  }
  return sky;
}

// ---- Pass 0: Atmospheric Morning Sky Dome (active in Lakeside Villa / Cinema mode) ----
struct SkyOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
  var pts = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var o: SkyOut;
  o.pos = vec4<f32>(pts[vid], 0.9999, 1.0);
  o.ndc = pts[vid];
  return o;
}

@fragment fn fs_sky(i: SkyOut) -> @location(0) vec4<f32> {
  let farP = U.invVp * vec4<f32>(i.ndc, 1.0, 1.0);
  let dir = normalize(farP.xyz / farP.w - U.camPos.xyz);
  return vec4<f32>(acesFilmic(evalMorningSky(dir)), 1.0);
}

// ---- Pass 1: Shadow Depth-Only Pass ----
@vertex fn vs_shadow(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  return U.lightVP * vec4<f32>(pos, 1.0);
}

// ---- Pass 2: Main Architectural PBR Mesh Pass ----
struct VIn {
  @location(0) pos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) col: vec4<f32>,
  @location(3) matId: f32,
};
struct VOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) col: vec4<f32>,
  @location(3) matId: f32,
};

@vertex fn vs_mesh(v: VIn) -> VOut {
  var o: VOut;
  o.clip = U.vp * vec4<f32>(v.pos, 1.0);
  o.wpos = v.pos;
  o.norm = v.norm;
  o.col = v.col;
  o.matId = v.matId;
  return o;
}

@fragment fn fs_mesh(i: VOut) -> @location(0) vec4<f32> {
  var N = normalize(i.norm);
  let V = normalize(U.camPos.xyz - i.wpos);
  if (dot(N, V) < 0.0) { N = -N; }
  let L = normalize(U.sunDir.xyz);
  let isLight = U.sunCol.w > 0.5;
  let shadow = sampleShadowPCF(i.wpos, N);

  let mid = i32(round(i.matId));
  var baseCol = i.col.rgb;
  var roughness = 0.72;
  var metallic = 0.0;
  var alpha = i.col.a;
  var bumpN = N;
  var emissive = vec3<f32>(0.0);

  let an = abs(N);
  var uv = i.wpos.xz;
  if (an.x > an.y && an.x > an.z) {
    uv = i.wpos.zy;
  } else if (an.z > an.y && an.z > an.x) {
    uv = i.wpos.xy;
  }

  if (mid == 0) {
    // 0: Warm Architectural Plaster / Birch Bark
    let grain = fbm2(uv * 11.0);
    let fine = vnoise2(uv * 42.0);
    if (N.y > 0.85 && i.wpos.y > 2.2) {
      baseCol = mix(baseCol * 0.62, vec3<f32>(0.42, 0.44, 0.47), 0.45);
      roughness = 0.86;
    } else {
      baseCol *= 0.94 + 0.09 * grain + 0.03 * (fine - 0.5);
      roughness = 0.88 - 0.06 * grain;
      let bx = (vnoise2((uv + vec2<f32>(0.02, 0.0)) * 34.0) - fine) * 0.14;
      let bz = (vnoise2((uv + vec2<f32>(0.0, 0.02)) * 34.0) - fine) * 0.14;
      bumpN = normalize(N + vec3<f32>(bx, 0.0, bz));
    }
  } else if (mid == 1) {
    // 1: Oak Hardwood Parquet Planks
    let puv = i.wpos.xz;
    let row = floor(puv.y / 0.16);
    let rowOff = hash21(vec2<f32>(row, 17.3)) * 1.15;
    let colIdx = floor((puv.x + rowOff) / 1.15);
    let fx = fract((puv.x + rowOff) / 1.15);
    let fy = fract(puv.y / 0.16);
    let plankSeed = hash21(vec2<f32>(colIdx, row));
    let fiber = fbm2(vec2<f32>(puv.x * 2.4 + plankSeed * 10.0, puv.y * 36.0));
    let rings = 0.5 + 0.5 * sin(puv.y * 55.0 + fiber * 6.5 + plankSeed * 12.0);
    let seamX = smoothstep(0.0, 0.014, fx) * smoothstep(0.0, 0.014, 1.0 - fx);
    let seamY = smoothstep(0.0, 0.055, fy) * smoothstep(0.0, 0.055, 1.0 - fy);
    let seam = seamX * seamY;
    let warmTone = mix(vec3<f32>(0.90, 0.84, 0.76), vec3<f32>(1.08, 1.02, 0.94), plankSeed);
    baseCol = baseCol * warmTone * (0.88 + 0.16 * rings) * mix(0.68, 1.0, seam);
    roughness = mix(0.68, 0.36 + 0.12 * fiber, seam);
    bumpN = normalize(N + vec3<f32>((rings - 0.5) * 0.06, 0.0, (1.0 - seam) * 0.16));
  } else if (mid == 2) {
    // 2: Ceramic Tile + Grout
    let tuv = i.wpos.xz / 0.40;
    let cell = floor(tuv);
    let f = fract(tuv);
    let gx = smoothstep(0.0, 0.045, f.x) * smoothstep(0.0, 0.045, 1.0 - f.x);
    let gy = smoothstep(0.0, 0.045, f.y) * smoothstep(0.0, 0.045, 1.0 - f.y);
    let tileMask = gx * gy;
    let tint = 0.95 + 0.08 * hash21(cell);
    let marble = fbm2(i.wpos.xz * 4.5);
    let tileCol = baseCol * tint * (0.94 + 0.10 * marble);
    baseCol = mix(vec3<f32>(0.56, 0.59, 0.62), tileCol, tileMask);
    roughness = mix(0.88, 0.20, tileMask);
  } else if (mid == 3) {
    // 3: Architectural Concrete Plinth
    let agg = fbm2(uv * 8.5);
    let spk = vnoise2(uv * 48.0);
    let jointX = smoothstep(0.0, 0.015, fract(uv.x * 0.5)) * smoothstep(0.0, 0.015, 1.0 - fract(uv.x * 0.5));
    let jointY = smoothstep(0.0, 0.015, fract(uv.y * 0.5)) * smoothstep(0.0, 0.015, 1.0 - fract(uv.y * 0.5));
    baseCol *= (0.86 + 0.18 * agg + 0.06 * (spk - 0.5)) * mix(0.84, 1.0, jointX * jointY);
    roughness = 0.80 - 0.10 * agg;
  } else if (mid == 4) {
    // 4: Terracotta / Dark Architectural Roof
    let course = floor(i.wpos.z * 3.8);
    let colT = floor(i.wpos.x * 4.2 + fract(course * 0.5));
    let fy = fract(i.wpos.z * 3.8);
    let fx = fract(i.wpos.x * 4.2);
    let barrel = 0.86 + 0.18 * sin(fx * 3.14159);
    let overlap = smoothstep(0.0, 0.14, fy);
    let tone = 0.88 + 0.22 * hash21(vec2<f32>(colT, course));
    baseCol *= barrel * tone * mix(0.68, 1.0, overlap);
    roughness = 0.64;
    bumpN = normalize(N + vec3<f32>(cos(fx * 3.14159) * 0.18, 0.0, (1.0 - overlap) * 0.20));
  } else if (mid == 5) {
    // 5: Warm Solid Oak / Cedar Timber
    let g = fbm2(vec2<f32>(uv.x * 3.5, uv.y * 22.0));
    let ring = 0.5 + 0.5 * sin(uv.y * 38.0 + g * 5.0);
    baseCol *= 0.86 + 0.20 * ring;
    roughness = 0.44 + 0.08 * g;
  } else if (mid == 6) {
    // 6: glsl-studies Woven Linen / Bouclé Upholstery + Charlie Grazing Fabric Sheen
    let wx = 0.5 + 0.5 * sin(uv.x * 145.0);
    let wy = 0.5 + 0.5 * sin(uv.y * 145.0);
    let weave = 0.90 + 0.12 * (wx * wy) + 0.05 * (fbm2(uv * 18.0) - 0.5);
    let grazingSheen = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.14;
    baseCol = baseCol * weave + vec3<f32>(grazingSheen);
    roughness = 0.88;
  } else if (mid == 7) {
    // 7: glsl-studies Low-E Thin-Film Architectural Glazing (Airy spectral tint + Fresnel reflection)
    let ndvG = max(dot(N, V), 0.0);
    let fresnel = 0.05 + 0.95 * pow(1.0 - ndvG, 4.0);
    let phase = (2.1 + 1.4 * ndvG) * 3.2;
    let thinFilm = vec3<f32>(0.5 + 0.5 * cos(phase), 0.5 + 0.5 * cos(phase + 2.09), 0.5 + 0.5 * cos(phase + 4.18));
    let skyRefl = select(
      mix(vec3<f32>(0.55, 0.72, 0.86), vec3<f32>(0.92, 0.96, 1.0), clamp(reflect(-V, N).y * 0.5 + 0.5, 0.0, 1.0)),
      evalMorningSky(reflect(-V, N)),
      U.envParams.x > 0.5
    );
    baseCol = mix(baseCol, skyRefl + thinFilm * 0.07, fresnel * 0.82);
    roughness = 0.05;
    alpha = mix(0.38, 0.94, fresnel);
  } else if (mid == 8) {
    // 8: glsl-studies Honed Travertine & Song Celadon Porcelain (veining + micro-crackle glaze!)
    let vein = smoothstep(0.44, 0.56, fbm2(uv * 3.8 + vec2<f32>(fbm2(uv * 2.2))));
    let crack = abs(fract(fbm2(uv * 9.0) * 4.0) - 0.5);
    let craze = smoothstep(0.0, 0.035, crack);
    baseCol *= mix(0.92, 1.03, vein) * mix(0.90, 1.0, craze);
    roughness = mix(0.38, 0.12, craze);
  } else if (mid == 9) {
    // 9: glsl-studies Subsurface Leaf Venation & Dappled Forest Foliage
    let leaf = fbm2(i.wpos.xz * 4.5 + vec2<f32>(i.wpos.y * 3.2));
    let fine = vnoise2(i.wpos.xz * 22.0 + vec2<f32>(i.wpos.y * 18.0));
    let vein = smoothstep(0.42, 0.52, abs(sin(i.wpos.x * 16.0 + leaf * 5.0) * cos(i.wpos.z * 16.0)));
    baseCol *= (0.74 + 0.34 * leaf + 0.12 * (fine - 0.5)) * mix(1.08, 0.94, vein);
    roughness = 0.68;
    bumpN = normalize(N + vec3<f32>((fine - 0.5) * 0.28, (leaf - 0.5) * 0.22, (fine - 0.5) * 0.28));
  } else if (mid == 10) {
    // 10: Brushed Metal / Cast Iron / PV Grid
    let cellX = smoothstep(0.0, 0.05, fract(uv.x * 3.0)) * smoothstep(0.0, 0.05, 1.0 - fract(uv.x * 3.0));
    let cellY = smoothstep(0.0, 0.05, fract(uv.y * 3.0)) * smoothstep(0.0, 0.05, 1.0 - fract(uv.y * 3.0));
    let brushed = 0.92 + 0.12 * vnoise2(vec2<f32>(uv.x * 60.0, uv.y * 6.0));
    baseCol *= brushed * mix(0.75, 1.0, cellX * cellY);
    metallic = 0.68;
    roughness = 0.28;
  } else if (mid == 11) {
    // 11: Louvered Shutters & Standing-Seam Canopy
    let slat = 0.84 + 0.22 * smoothstep(0.15, 0.85, fract(i.wpos.y * 16.0 + i.wpos.x * 5.0));
    baseCol *= slat;
    roughness = 0.48;
  } else if (mid == 13) {
    // 13: Weathered Damp Cedar Lakeside Boardwalk Deck (glossy morning dew + plank gaps!)
    let duv = i.wpos.xz;
    let board = floor(duv.x / 0.18);
    let fx = fract(duv.x / 0.18);
    let seed = hash21(vec2<f32>(board, 9.1));
    let grain = fbm2(vec2<f32>(duv.x * 26.0, duv.y * 2.2 + seed * 8.0));
    let gap = smoothstep(0.0, 0.08, fx) * smoothstep(0.0, 0.08, 1.0 - fx);
    let damp = fbm2(duv * 0.55);
    let weathered = mix(vec3<f32>(0.76, 0.72, 0.68), vec3<f32>(1.04, 0.96, 0.86), seed);
    baseCol = baseCol * weathered * (0.82 + 0.28 * grain) * mix(0.32, 1.0, gap);
    roughness = mix(0.75, mix(0.24, 0.52, damp), gap);
    bumpN = normalize(N + vec3<f32>((1.0 - gap) * 0.22, 0.0, (grain - 0.5) * 0.08));
  } else if (mid == 14) {
    // 14: Mossy Wet Lakeside Shoreline Granite Boulders
    let rock = fbm2(i.wpos.xz * 2.8 + vec2<f32>(i.wpos.y * 3.1));
    let wet = smoothstep(0.30, -0.25, i.wpos.y);
    let moss = smoothstep(0.35, 0.78, N.y + rock * 0.2) * (1.0 - wet * 0.75);
    baseCol = mix(vec3<f32>(0.34, 0.36, 0.35), vec3<f32>(0.24, 0.36, 0.17), moss) * (0.72 + 0.42 * rock);
    baseCol *= mix(1.0, 0.48, wet);
    roughness = mix(0.84, 0.22, wet);
    bumpN = normalize(N + vec3<f32>((rock - 0.5) * 0.28, 0.0, (rock - 0.5) * 0.28));
  } else if (mid == 15) {
    // 15: Warm 2700K Emissive Interior Architectural Lamp / Hearth Glow
    emissive = vec3<f32>(1.65, 1.15, 0.55);
    roughness = 0.20;
  } else if (mid == 16) {
    // 16: glsl-studies Silver Birch Bark (papery white bark + dark horizontal lenticel bands!)
    let peel = fbm2(vec2<f32>(i.wpos.x * 4.0 + i.wpos.z * 4.0, i.wpos.y * 14.0));
    let lent = smoothstep(0.72, 0.84, vnoise2(vec2<f32>(i.wpos.x * 3.5 + i.wpos.z * 3.5, i.wpos.y * 28.0)));
    baseCol = mix(baseCol * (0.90 + 0.14 * peel), vec3<f32>(0.18, 0.16, 0.15), lent * 0.85);
    roughness = mix(0.72, 0.92, lent);
  } else {
    roughness = 0.52;
  }

  // Toksvig Specular AA: widen roughness smoothly based on micro-normal perturbation & grazing distance
  let microVar = length(bumpN - N);
  let camDistAA = length(i.wpos - U.camPos.xyz);
  roughness = clamp(sqrt(roughness * roughness + microVar * microVar * 0.35 + camDistAA * 0.0018), 0.05, 0.98);

  let ndl = max(dot(bumpN, L), 0.0);
  let fillDir = normalize(vec3<f32>(-L.x, 0.55, -L.z));
  let fillNdl = max(dot(bumpN, fillDir), 0.0);
  let hemi = 0.5 + 0.5 * bumpN.y;

  let sunRadiance = U.sunCol.rgb * U.sunDir.w * ndl * shadow;
  let skyCol = select(
    mix(vec3<f32>(0.18, 0.21, 0.28), vec3<f32>(0.52, 0.65, 0.84), hemi),
    mix(vec3<f32>(0.68, 0.64, 0.58), vec3<f32>(0.90, 0.95, 1.02), hemi),
    isLight
  );
  let bounce = select(0.16, 0.26, isLight) * fillNdl * vec3<f32>(0.96, 0.92, 0.86);
  let floorAo = clamp(0.82 + 0.18 * clamp((i.wpos.y + 0.05) * 1.1, 0.0, 1.0), 0.82, 1.0);

  let F0 = mix(vec3<f32>(0.04), baseCol, metallic);
  let kD = (vec3<f32>(1.0) - F0) * (1.0 - metallic);
  let diffuse = kD * baseCol * (sunRadiance * 0.92 + (skyCol * 0.52 + bounce) * floorAo);
  let spec = ggxSpec(bumpN, V, L, roughness, F0) * U.sunCol.rgb * U.sunDir.w * ndl * shadow;
  let fresnelEnv = F0 + (max(vec3<f32>(1.0 - roughness), F0) - F0) * pow(1.0 - max(dot(bumpN, V), 0.0), 4.0);
  let envSpec = fresnelEnv * skyCol * (1.0 - roughness) * 0.35;

  var sss = vec3<f32>(0.0);
  if (mid == 9) {
    let back = pow(max(dot(V, -L), 0.0), 3.0);
    sss = baseCol * U.sunCol.rgb * (0.14 + 0.35 * back) * (0.4 + 0.6 * shadow);
  }

  var hdr = diffuse + spec + envSpec + sss + emissive;
  // Atmospheric morning forest mist in Lakeside Villa mode
  if (U.envParams.y > 0.01) {
    let dCam = length(i.wpos - U.camPos.xyz);
    let mist = 1.0 - exp(-dCam * U.envParams.y);
    hdr = mix(hdr, vec3<f32>(0.80, 0.84, 0.86), mist * 0.82);
  }
  let ldr = acesFilmic(hdr * select(1.02, 1.10, isLight));
  return vec4<f32>(ldr, alpha);
}

// ---- Pass 3: Architectural Shadow-Receiving Ground / Forest Shore Plane ----
struct GOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
};

@vertex fn vs_ground(@location(0) pos: vec3<f32>) -> GOut {
  var o: GOut;
  o.clip = U.vp * vec4<f32>(pos, 1.0);
  o.wpos = pos;
  return o;
}

@fragment fn fs_ground(i: GOut) -> @location(0) vec4<f32> {
  let isLight = U.sunCol.w > 0.5;
  let hasLake = U.envParams.x > 0.5;
  let shadow = sampleShadowPCF(i.wpos, vec3<f32>(0.0, 1.0, 0.0));
  let dist = length(i.wpos.xz);
  let n = fbm2(i.wpos.xz * 0.45);
  let fine = vnoise2(i.wpos.xz * 3.2);

  var col = vec3<f32>(0.85);
  if (hasLake) {
    // Organic forest floor: mossy grass & dark pine needles sloping gently toward the lake!
    let moss = mix(vec3<f32>(0.24, 0.31, 0.19), vec3<f32>(0.36, 0.38, 0.24), n) * (0.82 + 0.30 * fine);
    let shoreWet = smoothstep(3.8, 2.0, i.wpos.z);
    col = mix(moss * 0.52, moss, shoreWet);
    let shadowTint = vec3<f32>(0.50, 0.54, 0.58);
    col *= mix(shadowTint, vec3<f32>(1.0), shadow);
    let dCam = length(i.wpos - U.camPos.xyz);
    let mist = 1.0 - exp(-dCam * U.envParams.y);
    col = mix(col, vec3<f32>(0.80, 0.84, 0.86), mist * 0.85);
    return vec4<f32>(acesFilmic(col), 1.0);
  }

  let gx = abs(fract(i.wpos.x + 0.5) - 0.5);
  let gz = abs(fract(i.wpos.z + 0.5) - 0.5);
  let grid = 1.0 - smoothstep(0.0, 0.022, min(gx, gz));
  col = select(
    vec3<f32>(0.075, 0.092, 0.125),
    mix(vec3<f32>(0.855, 0.865, 0.852), vec3<f32>(0.825, 0.842, 0.822), n),
    isLight
  );
  let gridFade = smoothstep(26.0, 6.0, dist);
  col = mix(col, select(vec3<f32>(0.18, 0.25, 0.38), vec3<f32>(0.73, 0.75, 0.78), isLight), grid * gridFade * select(0.45, 0.35, isLight));
  let shadowTint = select(vec3<f32>(0.42, 0.45, 0.52), vec3<f32>(0.64, 0.67, 0.73), isLight);
  col *= mix(shadowTint, vec3<f32>(1.0), shadow);
  let fogCol = select(vec3<f32>(0.062, 0.075, 0.102), vec3<f32>(0.905, 0.912, 0.922), isLight);
  let fog = smoothstep(18.0, 44.0, dist);
  col = mix(col, fogCol, fog);
  return vec4<f32>(col, 1.0);
}

// ---- Pass 4: WebGPU Misty Forest Lake (Capillary Ripples + Fresnel Sky/Forest Reflections + Beer-Lambert Teal) ----
@vertex fn vs_lake(@location(0) pos: vec3<f32>) -> GOut {
  var o: GOut;
  o.clip = U.vp * vec4<f32>(pos, 1.0);
  o.wpos = pos;
  return o;
}

@fragment fn fs_lake(i: GOut) -> @location(0) vec4<f32> {
  let t = U.camPos.w;
  let L = normalize(U.sunDir.xyz);
  let V = normalize(U.camPos.xyz - i.wpos);
  let shadow = sampleShadowPCF(i.wpos, vec3<f32>(0.0, 1.0, 0.0));

  // Fine organic lakeside wind capillary ripples (like a calm misty forest lake!)
  let r1 = fbm2(i.wpos.xz * 1.85 + vec2<f32>(t * 0.22, -t * 0.15));
  let r2 = fbm2(i.wpos.xz * 4.40 - vec2<f32>(t * 0.30, t * 0.24));
  let r3 = sin(i.wpos.z * 9.0 - t * 2.2 + r1 * 4.0) * 0.5 + 0.5;
  let N = normalize(vec3<f32>(
    (r1 - 0.5) * 0.16 + (r2 - 0.5) * 0.08,
    1.0,
    (r2 - 0.5) * 0.18 + (r3 - 0.5) * 0.09
  ));

  let ndv = clamp(dot(N, V), 0.0, 1.0);
  let fresnel = 0.020 + 0.980 * pow(1.0 - ndv, 4.5);

  // Curved organic shoreline depth (shallows near z ~ 2.4m & west cove -> deep emerald-teal open lake!)
  let shoreCurve = 2.6 + 1.35 * sin(i.wpos.x * 0.26 + 0.4) + 0.55 * cos(i.wpos.x * 0.65);
  let shoreDist = max(0.0, i.wpos.z - shoreCurve);
  let depthM = shoreDist * 0.48 + 0.15;

  // Beer-Lambert crystal-teal lake absorption
  let bedStone = mix(vec3<f32>(0.26, 0.28, 0.24), vec3<f32>(0.12, 0.22, 0.24), r1);
  let deepTeal = vec3<f32>(0.04, 0.20, 0.26);
  let trans = exp(-vec3<f32>(0.42, 0.16, 0.11) * depthM);
  var refr = mix(deepTeal, bedStone, trans) * mix(0.65, 1.0, shadow);

  // Sky + reflected distant forest + warm villa deck light glow
  let reflDir = reflect(-V, N);
  var refl = evalMorningSky(vec3<f32>(reflDir.x, max(0.01, reflDir.y), reflDir.z));
  // Subtle dark pine reflection tint near shoreline
  let treeRefl = smoothstep(7.5, 0.5, shoreDist);
  refl = mix(refl, vec3<f32>(0.14, 0.22, 0.24), treeRefl * 0.42);
  let H = normalize(L + V);
  let glint = U.sunCol.rgb * pow(max(dot(N, H), 0.0), 260.0) * 2.2 * shadow;

  var col = mix(refr, refl, fresnel) + glint;
  // Soft shore contact ripple lace
  let shoreFoam = smoothstep(0.55, 0.02, shoreDist) * (0.35 + 0.65 * r2) * 0.35;
  col = mix(col, vec3<f32>(0.88, 0.93, 0.95), shoreFoam);

  // Seamless atmospheric morning mist over the far lake horizon
  let dCam = length(i.wpos - U.camPos.xyz);
  let mist = 1.0 - exp(-dCam * U.envParams.y);
  col = mix(col, vec3<f32>(0.80, 0.84, 0.86), mist * 0.85);
  let alpha = smoothstep(-0.08, 0.38, i.wpos.z - shoreCurve);
  return vec4<f32>(acesFilmic(col), clamp(alpha, 0.0, 0.99));
}

// ---- Lines, CAD Edges & Measured Scan Point Cloud ----
struct LineIn {
  @location(0) pos: vec3<f32>,
  @location(1) col: vec4<f32>,
};
struct LineOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) col: vec4<f32>,
};

@vertex fn vs_line(v: LineIn) -> LineOut {
  var o: LineOut;
  var p = U.vp * vec4<f32>(v.pos, 1.0);
  p.z -= 0.0002 * p.w;
  o.clip = p;
  o.col = v.col;
  return o;
}

@fragment fn fs_line(i: LineOut) -> @location(0) vec4<f32> {
  return i.col;
}

@vertex fn vs_edge(@location(0) pos: vec3<f32>) -> LineOut {
  var o: LineOut;
  var p = U.vp * vec4<f32>(pos, 1.0);
  p.z -= 0.0003 * p.w;
  o.clip = p;
  let isLight = U.sunCol.w > 0.5;
  o.col = select(
    vec4<f32>(0.07, 0.09, 0.13, U.envParams.z),
    vec4<f32>(0.24, 0.26, 0.30, U.envParams.z * 0.42),
    isLight
  );
  return o;
}

struct PtOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) col: vec4<f32>,
};

@vertex fn vs_point(@location(0) pos: vec3<f32>, @location(1) col: vec4<f32>) -> PtOut {
  var o: PtOut;
  o.clip = U.vp * vec4<f32>(pos, 1.0);
  o.col = vec4<f32>(col.rgb, col.a * U.envParams.w);
  return o;
}

@fragment fn fs_point(i: PtOut) -> @location(0) vec4<f32> {
  return i.col;
}
`;

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, far * near * nf, 0,
  ]);
}

function mat4Ortho(halfW, halfH, near, far) {
  const nf = 1.0 / (near - far);
  return new Float32Array([
    1 / halfW, 0, 0, 0,
    0, 1 / halfH, 0, 0,
    0, 0, nf, 0,
    0, 0, near * nf, 1,
  ]);
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

function mat4Mul(a, b) {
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
  if (Math.abs(det) < 1e-10) return null;
  det = 1.0 / det;
  for (let i = 0; i < 16; i++) inv[i] *= det;
  return inv;
}

export class FlintPascalRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = "none";
    this.camera = {
      yaw: 0.14,
      pitch: 0.72,
      dist: 16.5,
      target: [0, 0.7, 0.2],
      mode: "persp", // "persp" | "iso" | "plan"
    };
    this.theme = "studio"; // "studio" | "dark"
    this.sunHour = 14.5;
    this.hasLake = false;
    this.mistDensity = 0.0;
    this.showScan = false;
    this.showEdges = true;
    this.scanOpacity = 0.85;
    this.edgeOpacity = 0.45;
    this.idxCount = 0;
    this.edgeVertCount = 0;
    this.scanPtCount = 0;
    this.previewLineVerts = 0;
    this.vp = new Float32Array(16);
    this.invVp = new Float32Array(16);
    this.frameMs = 0;
    this.sampleCount = 4;
  }

  async init() {
    if (navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          this.device = await adapter.requestDevice();
          this.device.addEventListener("uncapturederror", (e) => {
            console.error("[FlintPascal WebGPU Error]", e.error ? e.error.message : e);
          });
          this.context = this.canvas.getContext("webgpu");
          this.format = navigator.gpu.getPreferredCanvasFormat();
          this.context.configure({ device: this.device, format: this.format, alphaMode: "opaque" });
          await this._buildPipelines();
          this._buildGroundAndLake();
          this.backend = "WebGPU PBR · 4×MSAA · 2K Shadows";
          return true;
        }
      } catch (e) {
        console.warn("[FlintPascalRenderer] WebGPU init failed, using 2D fallback:", e);
      }
    }
    this.ctx2d = this.canvas.getContext("2d");
    this.backend = "Canvas2D";
    return false;
  }

  async _buildPipelines() {
    const dev = this.device;
    const mod = dev.createShaderModule({ code: WGSL_SHADER });
    if (mod.getCompilationInfo) {
      const info = await mod.getCompilationInfo();
      for (const m of info.messages) {
        if (m.type === "error") console.error(`[WGSL line ${m.lineNum}:${m.linePos}] ${m.message}`);
      }
    }
    // 3x mat4x4 (192B) + 4x vec4 (64B) = 256B uniform buffer
    this.uniformBuf = dev.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    this.shadowTex = dev.createTexture({
      size: [2048, 2048],
      format: "depth32float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowView = this.shadowTex.createView();
    this.shadowSampler = dev.createSampler({ compare: "less", magFilter: "linear", minFilter: "linear" });

    const shadowBgl = dev.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } }],
    });
    this.shadowBindGroup = dev.createBindGroup({
      layout: shadowBgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuf } }],
    });

    const mainBgl = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
      ],
    });
    this.mainBindGroup = dev.createBindGroup({
      layout: mainBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: this.shadowView },
        { binding: 2, resource: this.shadowSampler },
      ],
    });

    const shadowLayout = dev.createPipelineLayout({ bindGroupLayouts: [shadowBgl] });
    const mainLayout = dev.createPipelineLayout({ bindGroupLayouts: [mainBgl] });

    this.shadowPipe = dev.createRenderPipeline({
      layout: shadowLayout,
      vertex: { module: mod, entryPoint: "vs_shadow", buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2.0 },
    });

    const blend = {
      color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    };
    const msaa = { count: this.sampleCount };

    this.skyPipe = dev.createRenderPipeline({
      layout: mainLayout,
      vertex: { module: mod, entryPoint: "vs_sky" },
      fragment: { module: mod, entryPoint: "fs_sky", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: msaa,
    });

    this.groundPipe = dev.createRenderPipeline({
      layout: mainLayout,
      vertex: { module: mod, entryPoint: "vs_ground", buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }] },
      fragment: { module: mod, entryPoint: "fs_ground", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: msaa,
    });

    this.lakePipe = dev.createRenderPipeline({
      layout: mainLayout,
      vertex: { module: mod, entryPoint: "vs_lake", buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }] },
      fragment: { module: mod, entryPoint: "fs_lake", targets: [{ format: this.format, blend }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: msaa,
    });

    this.meshPipe = dev.createRenderPipeline({
      layout: mainLayout,
      vertex: {
        module: mod,
        entryPoint: "vs_mesh",
        buffers: [
          { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
          { arrayStride: 12, attributes: [{ shaderLocation: 1, offset: 0, format: "float32x3" }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: "float32x4" }] },
          { arrayStride: 4,  attributes: [{ shaderLocation: 3, offset: 0, format: "float32" }] },
        ],
      },
      fragment: { module: mod, entryPoint: "fs_mesh", targets: [{ format: this.format, blend }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: msaa,
    });

    this.linePipe = dev.createRenderPipeline({
      layout: mainLayout,
      vertex: {
        module: mod,
        entryPoint: "vs_line",
        buffers: [{ arrayStride: 28, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x4" }] }],
      },
      fragment: { module: mod, entryPoint: "fs_line", targets: [{ format: this.format, blend }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: msaa,
    });

    this.edgePipe = dev.createRenderPipeline({
      layout: mainLayout,
      vertex: { module: mod, entryPoint: "vs_edge", buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }] },
      fragment: { module: mod, entryPoint: "fs_line", targets: [{ format: this.format, blend }] },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: msaa,
    });

    this.pointPipe = dev.createRenderPipeline({
      layout: mainLayout,
      vertex: {
        module: mod,
        entryPoint: "vs_point",
        buffers: [
          { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: "float32x4" }] },
        ],
      },
      fragment: { module: mod, entryPoint: "fs_point", targets: [{ format: this.format, blend }] },
      primitive: { topology: "point-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: msaa,
    });

    this.posBuf = dev.createBuffer({ size: 65536 * 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.normBuf = dev.createBuffer({ size: 65536 * 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.rgbaBuf = dev.createBuffer({ size: 65536 * 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.matBuf = dev.createBuffer({ size: 65536 * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.idxBuf = dev.createBuffer({ size: 131072 * 4, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    this.edgeBuf = dev.createBuffer({ size: 65536 * 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.scanPosBuf = dev.createBuffer({ size: 16384 * 12, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.scanColBuf = dev.createBuffer({ size: 16384 * 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.previewBuf = dev.createBuffer({ size: 256 * 28, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  }

  _buildGroundAndLake() {
    const E = 58.0, y = -0.226;
    const groundVerts = new Float32Array([
      -E, y, -E,   E, y, -E,   E, y,  E,
      -E, y, -E,   E, y,  E,  -E, y,  E,
    ]);
    this.groundBuf = this.device.createBuffer({ size: groundVerts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.groundBuf, 0, groundVerts);

    const ly = -0.18;
    const lakeVerts = new Float32Array([
      -E, ly,  0.5,   E, ly,  0.5,   E, ly,  E,
      -E, ly,  0.5,   E, ly,  E,    -E, ly,  E,
    ]);
    this.lakeBuf = this.device.createBuffer({ size: lakeVerts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.lakeBuf, 0, lakeVerts);
  }

  uploadMesh(pos, norm, rgba, matIds, indices, edgePos, vertCount, idxCount, edgeVertCount) {
    this.idxCount = idxCount;
    this.edgeVertCount = edgeVertCount;
    this._cpuMesh = { pos, rgba, indices, idxCount };
    if (this.backend === "Canvas2D" || !this.device) return;
    if (vertCount > 0) {
      this.device.queue.writeBuffer(this.posBuf, 0, pos.subarray(0, vertCount * 3));
      this.device.queue.writeBuffer(this.normBuf, 0, norm.subarray(0, vertCount * 3));
      this.device.queue.writeBuffer(this.rgbaBuf, 0, rgba.subarray(0, vertCount * 4));
      this.device.queue.writeBuffer(this.matBuf, 0, matIds.subarray(0, vertCount));
    }
    if (idxCount > 0) this.device.queue.writeBuffer(this.idxBuf, 0, indices.subarray(0, idxCount));
    if (edgeVertCount > 0) this.device.queue.writeBuffer(this.edgeBuf, 0, edgePos.subarray(0, edgeVertCount * 3));
  }

  uploadScan(scanXyz, scanRgba, count) {
    this.scanPtCount = count;
    this._cpuScan = { scanXyz, scanRgba, count };
    if (!this.device || count <= 0) return;
    this.device.queue.writeBuffer(this.scanPosBuf, 0, scanXyz.subarray(0, count * 3));
    this.device.queue.writeBuffer(this.scanColBuf, 0, scanRgba.subarray(0, count * 4));
  }

  setPreviewWall(p0, p1) {
    if (!p0 || !p1) { this.previewLineVerts = 0; return; }
    const h = 2.75;
    const c = [0.06, 0.78, 0.52, 1.0];
    const segs = [
      p0[0], 0.04, p0[1], ...c, p1[0], 0.04, p1[1], ...c,
      p0[0], h, p0[1], ...c, p1[0], h, p1[1], ...c,
      p0[0], 0.04, p0[1], ...c, p0[0], h, p0[1], ...c,
      p1[0], 0.04, p1[1], ...c, p1[0], h, p1[1], ...c,
    ];
    this.previewLineVerts = segs.length / 7;
    if (this.device) this.device.queue.writeBuffer(this.previewBuf, 0, new Float32Array(segs));
  }

  getEyePosition() {
    const cam = this.camera;
    if (cam.mode === "plan") {
      return [cam.target[0], cam.dist * 1.15, cam.target[2] + 0.01];
    }
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    return [
      cam.target[0] + cam.dist * cp * Math.sin(cam.yaw),
      cam.target[1] + cam.dist * sp,
      cam.target[2] + cam.dist * cp * Math.cos(cam.yaw),
    ];
  }

  projectWorldToScreen(wx, wy, wz) {
    const m = this.vp;
    const cx = m[0]*wx + m[4]*wy + m[8]*wz + m[12];
    const cy = m[1]*wx + m[5]*wy + m[9]*wz + m[13];
    const cz = m[2]*wx + m[6]*wy + m[10]*wz + m[14];
    const cw = m[3]*wx + m[7]*wy + m[11]*wz + m[15];
    if (cw <= 0.05) return null;
    const nx = cx / cw, ny = cy / cw;
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: (nx * 0.5 + 0.5) * rect.width,
      y: (0.5 - ny * 0.5) * rect.height,
      visible: nx >= -1.05 && nx <= 1.05 && ny >= -1.05 && ny <= 1.05 && cz >= -cw,
    };
  }

  screenToGroundPlane(clientX, clientY, planeY = 0) {
    if (!this.invVp) return null;
    const rect = this.canvas.getBoundingClientRect();
    const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ny = 1 - ((clientY - rect.top) / rect.height) * 2;
    const unproj = (ndcZ) => {
      const m = this.invVp;
      const x = m[0]*nx + m[4]*ny + m[8]*ndcZ + m[12];
      const y = m[1]*nx + m[5]*ny + m[9]*ndcZ + m[13];
      const z = m[2]*nx + m[6]*ny + m[10]*ndcZ + m[14];
      const w = m[3]*nx + m[7]*ny + m[11]*ndcZ + m[15];
      return [x / w, y / w, z / w];
    };
    const pNear = unproj(0.0);
    const pFar = unproj(1.0);
    const dy = pFar[1] - pNear[1];
    if (Math.abs(dy) < 1e-6) return null;
    const t = (planeY - pNear[1]) / dy;
    if (t < 0) return null;
    return [pNear[0] + t * (pFar[0] - pNear[0]), pNear[2] + t * (pFar[2] - pNear[2])];
  }

  _computeSun() {
    const t = Math.max(0, Math.min(1, (this.sunHour - 7.5) / 10.0));
    const az = -1.15 + t * 2.30;
    const el = 0.28 + 0.64 * Math.sin(t * Math.PI);
    const sx = Math.cos(el) * Math.sin(az);
    const sy = Math.sin(el);
    const sz = Math.cos(el) * Math.cos(az);
    const golden = 1.0 - Math.sin(t * Math.PI);
    const sunRgb = [1.08, 1.02 - golden * 0.14, 0.94 - golden * 0.26];
    const intensity = 1.15 - golden * 0.12;
    return { dir: [sx, sy, sz], rgb: sunRgb, intensity };
  }

  render() {
    const t0 = performance.now();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      if (this.device) {
        if (this.msaaColorTex) this.msaaColorTex.destroy();
        if (this.depthTex) this.depthTex.destroy();
        this.msaaColorTex = this.device.createTexture({
          size: [w, h], sampleCount: this.sampleCount, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.depthTex = this.device.createTexture({
          size: [w, h], sampleCount: this.sampleCount, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
      }
    }

    const aspect = w / h;
    const eye = this.getEyePosition();
    const up = this.camera.mode === "plan" ? [0, 0, -1] : [0, 1, 0];
    const view = mat4LookAt(eye, this.camera.target, up);
    const proj =
      this.camera.mode === "persp"
        ? mat4Perspective((44 * Math.PI) / 180, aspect, 0.1, 220)
        : mat4Ortho(this.camera.dist * 0.55 * aspect, this.camera.dist * 0.55, 0.1, 220);
    this.vp = mat4Mul(proj, view);
    this.invVp = mat4Invert(this.vp) || new Float32Array(16);

    if (!this.device) {
      this._render2D(w, h);
      this.frameMs = performance.now() - t0;
      return;
    }

    if (!this.msaaColorTex || !this.depthTex) {
      this.msaaColorTex = this.device.createTexture({
        size: [w, h], sampleCount: this.sampleCount, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.depthTex = this.device.createTexture({
        size: [w, h], sampleCount: this.sampleCount, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }

    const sun = this._computeSun();
    const sunEye = [sun.dir[0] * 26, sun.dir[1] * 26, sun.dir[2] * 26];
    const lightView = mat4LookAt(sunEye, [0, 0.5, 0], [0, 1, 0]);
    const lightProj = mat4Ortho(15.5, 15.5, 1.0, 62.0);
    const lightVP = mat4Mul(lightProj, lightView);

    const isLight = this.theme === "studio";
    const u = new Float32Array(64);
    u.set(this.vp, 0);
    u.set(lightVP, 16);
    u.set(this.invVp, 32);
    u.set([eye[0], eye[1], eye[2], performance.now() * 0.001], 48);
    u.set([sun.dir[0], sun.dir[1], sun.dir[2], sun.intensity], 52);
    u.set([sun.rgb[0], sun.rgb[1], sun.rgb[2], isLight ? 1.0 : 0.0], 56);
    u.set([this.hasLake ? 1.0 : 0.0, this.mistDensity, this.edgeOpacity, this.scanOpacity], 60);
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);

    const enc = this.device.createCommandEncoder();

    // Pass 1: 2048x2048 Directional Sun Shadow Map
    const sPass = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: this.shadowView,
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });
    if (this.idxCount > 0) {
      sPass.setPipeline(this.shadowPipe);
      sPass.setBindGroup(0, this.shadowBindGroup);
      sPass.setVertexBuffer(0, this.posBuf);
      sPass.setIndexBuffer(this.idxBuf, "uint32");
      sPass.drawIndexed(this.idxCount);
    }
    sPass.end();

    // Pass 2: 4x MSAA Architectural PBR + Misty Lake + Shadows
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.msaaColorTex.createView(),
        resolveTarget: this.context.getCurrentTexture().createView(),
        clearValue: isLight
          ? { r: 0.905, g: 0.912, b: 0.922, a: 1.0 }
          : { r: 0.062, g: 0.075, b: 0.102, a: 1.0 },
        loadOp: "clear",
        storeOp: "discard",
      }],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });

    // 0. Morning Mist Sky Dome (when Lakeside Villa active)
    if (this.hasLake) {
      pass.setPipeline(this.skyPipe);
      pass.setBindGroup(0, this.mainBindGroup);
      pass.draw(3);
    }

    // 1. Shadow-Receiving Courtyard / Forest Shore Ground
    pass.setPipeline(this.groundPipe);
    pass.setBindGroup(0, this.mainBindGroup);
    pass.setVertexBuffer(0, this.groundBuf);
    pass.draw(6);

    // 2. Textured Architectural PBR Mesh
    if (this.idxCount > 0) {
      pass.setPipeline(this.meshPipe);
      pass.setBindGroup(0, this.mainBindGroup);
      pass.setVertexBuffer(0, this.posBuf);
      pass.setVertexBuffer(1, this.normBuf);
      pass.setVertexBuffer(2, this.rgbaBuf);
      pass.setVertexBuffer(3, this.matBuf);
      pass.setIndexBuffer(this.idxBuf, "uint32");
      pass.drawIndexed(this.idxCount);
    }

    // 3. Misty Rippling Forest Lake (when Lakeside Villa active)
    if (this.hasLake) {
      pass.setPipeline(this.lakePipe);
      pass.setBindGroup(0, this.mainBindGroup);
      pass.setVertexBuffer(0, this.lakeBuf);
      pass.draw(6);
    }

    // 4. Subtle Architectural CAD Edges
    if (this.showEdges && this.edgeVertCount > 0) {
      pass.setPipeline(this.edgePipe);
      pass.setBindGroup(0, this.mainBindGroup);
      pass.setVertexBuffer(0, this.edgeBuf);
      pass.draw(this.edgeVertCount);
    }

    // 5. Measured Scan Point Cloud
    if (this.showScan && this.scanPtCount > 0) {
      pass.setPipeline(this.pointPipe);
      pass.setBindGroup(0, this.mainBindGroup);
      pass.setVertexBuffer(0, this.scanPosBuf);
      pass.setVertexBuffer(1, this.scanColBuf);
      pass.draw(this.scanPtCount);
    }

    // 6. Interactive Wall Draw Preview
    if (this.previewLineVerts > 0) {
      pass.setPipeline(this.linePipe);
      pass.setBindGroup(0, this.mainBindGroup);
      pass.setVertexBuffer(0, this.previewBuf);
      pass.draw(this.previewLineVerts);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.frameMs = performance.now() - t0;
  }

  _render2D(w, h) {
    const ctx = this.ctx2d;
    ctx.fillStyle = this.theme === "studio" ? "#eceef1" : "#10141c";
    ctx.fillRect(0, 0, w, h);
    if (!this._cpuMesh) return;
    const { pos, rgba, indices, idxCount } = this._cpuMesh;
    const proj = (x, y, z) => {
      const m = this.vp;
      const cx = m[0]*x + m[4]*y + m[8]*z + m[12];
      const cy = m[1]*x + m[5]*y + m[9]*z + m[13];
      const cw = m[3]*x + m[7]*y + m[11]*z + m[15];
      if (cw <= 0.05) return null;
      return [(cx / cw * 0.5 + 0.5) * w, (0.5 - cy / cw * 0.5) * h, cw];
    };
    const tris = [];
    for (let t = 0; t < idxCount; t += 3) {
      const i0 = indices[t], i1 = indices[t+1], i2 = indices[t+2];
      const p0 = proj(pos[i0*3], pos[i0*3+1], pos[i0*3+2]);
      const p1 = proj(pos[i1*3], pos[i1*3+1], pos[i1*3+2]);
      const p2 = proj(pos[i2*3], pos[i2*3+1], pos[i2*3+2]);
      if (!p0 || !p1 || !p2) continue;
      tris.push({ p0, p1, p2, z: (p0[2]+p1[2]+p2[2])/3, r: rgba[i0*4]*255, g: rgba[i0*4+1]*255, b: rgba[i0*4+2]*255, a: rgba[i0*4+3] });
    }
    tris.sort((a, b) => b.z - a.z);
    for (const tr of tris) {
      ctx.beginPath();
      ctx.moveTo(tr.p0[0], tr.p0[1]); ctx.lineTo(tr.p1[0], tr.p1[1]); ctx.lineTo(tr.p2[0], tr.p2[1]);
      ctx.closePath();
      ctx.fillStyle = `rgba(${tr.r|0},${tr.g|0},${tr.b|0},${tr.a})`;
      ctx.fill();
    }
  }
}
