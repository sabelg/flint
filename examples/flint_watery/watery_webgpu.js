// Flint Watery — Pure WebGPU Real-Time Optical Water Engine (Zero Three.js)
// Features: 6 WateryJS-class scenes, 3-tier GPU quality scaling (Ultra / Balanced / Mobile),
// live Pure-Mojo WASM 96x96 SWE height+foam field, Beer-Lambert absorption, chromatic RGB
// Voronoi caustics, Snell's Window 48.6 deg underwater TIR, glacier SSS, and ballistic spray.

const WGSL_WATERY = /* wgsl */ `
struct Uniforms {
  vp: mat4x4<f32>,
  invVp: mat4x4<f32>,
  camPos: vec4<f32>,   // xyz=cam, w=time
  sunDir: vec4<f32>,   // xyz=sunDir, w=wind
  sceneP: vec4<f32>,   // x=sceneId, y=clarity, z=tier (0=Ultra,1=Balanced,2=Mobile), w=underwater
  skyTop: vec4<f32>,
  skyHor: vec4<f32>,
  deepCol: vec4<f32>,
  absorb: vec4<f32>,   // rgb = Beer-Lambert sigma, w = sunIntensity
};
@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var<storage, read> hfGrid: array<vec2<f32>>; // 96x96 (height, foam)
@group(0) @binding(2) var<storage, read> bedGrid: array<f32>;      // 96x96 seabed elevation

const GRID_N: f32 = 96.0;
const HALF_E: f32 = 16.0;

fn hash21(p: vec2<f32>) -> f32 {
  var q = fract(p * vec2<f32>(127.1, 311.7));
  q += vec2<f32>(dot(q, q + vec2<f32>(34.53)));
  return fract(q.x * q.y);
}

fn vnoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
    mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
    u.y
  );
}

fn fbm(p: vec2<f32>) -> f32 {
  var v = 0.0; var a = 0.5; var q = p;
  for (var k = 0; k < 3; k++) {
    v += a * vnoise(q);
    q = q * 2.04 + vec2<f32>(17.3, 9.1);
    a *= 0.5;
  }
  return v;
}

// Dual-layer animated cellular Voronoi caustics
fn voronoiCaustics(p: vec2<f32>, t: f32) -> f32 {
  var acc = 0.0;
  for (var layer = 0; layer < 2; layer++) {
    let sc = select(1.45, 2.15, layer == 1);
    let spd = select(0.45, -0.36, layer == 1);
    let q = p * sc + vec2<f32>(t * spd, t * spd * 0.71);
    let i0 = floor(q);
    let f0 = fract(q);
    var md = 8.0;
    for (var oz = -1; oz <= 1; oz++) {
      for (var ox = -1; ox <= 1; ox++) {
        let g = vec2<f32>(f32(ox), f32(oz));
        let h1 = hash21(i0 + g);
        let h2 = hash21(i0 + g + vec2<f32>(31.7, 17.3));
        let o = vec2<f32>(0.5) + 0.36 * vec2<f32>(sin(t * 1.6 + h1 * 6.283), cos(t * 1.4 + h2 * 6.283));
        let d = length(g + o - f0);
        md = min(md, d);
      }
    }
    acc += pow(clamp(md, 0.0, 1.0), 3.0) * 1.05;
  }
  return clamp(acc, 0.0, 1.6);
}

// Chromatic RGB caustics (dispersed R/G/B phase offsets for realistic prism shimmer!)
fn chromaticCaustics(p: vec2<f32>, t: f32, tier: f32) -> vec3<f32> {
  if (tier > 1.5) {
    let c = 0.5 + 0.5 * sin(p.x * 2.2 + t * 2.0) * cos(p.y * 2.4 - t * 1.7);
    return vec3<f32>(c * c * 0.6);
  }
  let g = voronoiCaustics(p, t);
  if (tier > 0.5) { return vec3<f32>(g * 0.96, g, g * 1.04); }
  let r = voronoiCaustics(p + vec2<f32>(0.045, 0.02), t);
  let b = voronoiCaustics(p - vec2<f32>(0.045, 0.02), t);
  return vec3<f32>(r, g, b);
}

fn sampleHF(wx: f32, wz: f32) -> vec2<f32> {
  let fx = clamp((wx + HALF_E) / (2.0 * HALF_E), 0.0, 1.0) * (GRID_N - 1.001);
  let fz = clamp((wz + HALF_E) / (2.0 * HALF_E), 0.0, 1.0) * (GRID_N - 1.001);
  let x0 = u32(floor(fx)); let z0 = u32(floor(fz));
  let x1 = min(x0 + 1u, 95u); let z1 = min(z0 + 1u, 95u);
  let tx = fract(fx); let tz = fract(fz);
  let a = hfGrid[z0 * 96u + x0];
  let b = hfGrid[z0 * 96u + x1];
  let c = hfGrid[z1 * 96u + x0];
  let d = hfGrid[z1 * 96u + x1];
  return mix(mix(a, b, tx), mix(c, d, tx), tz);
}

fn sampleBed(wx: f32, wz: f32) -> f32 {
  let fx = clamp((wx + HALF_E) / (2.0 * HALF_E), 0.0, 1.0) * (GRID_N - 1.001);
  let fz = clamp((wz + HALF_E) / (2.0 * HALF_E), 0.0, 1.0) * (GRID_N - 1.001);
  let x0 = u32(floor(fx)); let z0 = u32(floor(fz));
  let x1 = min(x0 + 1u, 95u); let z1 = min(z0 + 1u, 95u);
  let tx = fract(fx); let tz = fract(fz);
  let a = bedGrid[z0 * 96u + x0];
  let b = bedGrid[z0 * 96u + x1];
  let c = bedGrid[z1 * 96u + x0];
  let d = bedGrid[z1 * 96u + x1];
  return mix(mix(a, b, tx), mix(c, d, tx), tz);
}

fn gerstnerHeight(p: vec2<f32>, t: f32, wind: f32, sceneId: f32) -> f32 {
  let flow = select(vec2<f32>(0.0), vec2<f32>(-t * 2.8, 0.0), abs(sceneId - 3.0) < 0.5);
  let q = p + flow;
  var h = 0.0;
  h += 0.16 * wind * sin(q.x * 0.28 + q.y * 0.19 + t * 1.45);
  h += 0.10 * wind * cos(q.x * -0.42 + q.y * 0.36 + t * 1.92);
  h += 0.06 * wind * sin(q.x * 0.78 - q.y * 0.52 + t * 2.45);
  h += 0.035 * wind * cos(q.x * 1.35 + q.y * 1.15 - t * 3.10);
  return h;
}

fn evalSky(dir: vec3<f32>) -> vec3<f32> {
  let d = normalize(dir);
  let t = pow(clamp(d.y, 0.0, 1.0), 0.55);
  var sky = mix(U.skyHor.rgb, U.skyTop.rgb, t);
  let L = normalize(U.sunDir.xyz);
  let sunDot = max(dot(d, L), 0.0);
  sky += vec3<f32>(1.0, 0.93, 0.78) * (pow(sunDot, 220.0) * 2.4 + pow(sunDot, 14.0) * 0.38) * U.absorb.w;
  // Subtle procedural clouds
  if (d.y > 0.03) {
    let cuv = d.xz / (d.y + 0.14) * 0.8 + vec2<f32>(U.camPos.w * 0.012, 0.0);
    let cl = smoothstep(0.48, 0.82, fbm(cuv * 1.4));
    sky = mix(sky, vec3<f32>(0.96, 0.98, 1.0), cl * 0.36 * smoothstep(0.03, 0.25, d.y));
  }
  return sky;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + vec3<f32>(0.03))) / (x * (2.43 * x + vec3<f32>(0.59)) + vec3<f32>(0.14)), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ================= 1. SKY & UNDERWATER GOD-RAYS PASS =================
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
  if (U.sceneP.w > 0.5) {
    // Underwater deep turquoise gradient + animated sun god-rays!
    let up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    var col = mix(U.deepCol.rgb * 0.35, U.deepCol.rgb * 1.35 + vec3<f32>(0.04, 0.22, 0.28), up);
    let L = normalize(U.sunDir.xyz);
    let shafts = pow(max(dot(dir, L), 0.0), 6.0) * (0.55 + 0.45 * sin(dir.x * 22.0 + U.camPos.w * 1.8) * cos(dir.z * 18.0 - U.camPos.w * 1.3));
    col += vec3<f32>(0.25, 0.72, 0.80) * shafts * 0.65;
    return vec4<f32>(aces(col), 1.0);
  }
  return vec4<f32>(aces(evalSky(dir)), 1.0);
}

// ================= 2. SCULPTED SEABED / RIVERBED / CORAL FLOOR PASS =================
struct BedOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
};

@vertex fn vs_bed(@location(0) uv: vec2<f32>) -> BedOut {
  let wx = (uv.x * 2.0 - 1.0) * HALF_E;
  let wz = (uv.y * 2.0 - 1.0) * HALF_E;
  let wy = sampleBed(wx, wz);
  var o: BedOut;
  o.wpos = vec3<f32>(wx, wy, wz);
  o.clip = U.vp * vec4<f32>(o.wpos, 1.0);
  return o;
}

@fragment fn fs_bed(i: BedOut) -> @location(0) vec4<f32> {
  let e = 0.35;
  let hx = sampleBed(i.wpos.x + e, i.wpos.z) - sampleBed(i.wpos.x - e, i.wpos.z);
  let hz = sampleBed(i.wpos.x, i.wpos.z + e) - sampleBed(i.wpos.x, i.wpos.z - e);
  let N = normalize(vec3<f32>(-hx, 2.0 * e, -hz));
  let L = normalize(U.sunDir.xyz);
  let sc = U.sceneP.x;
  let t = U.camPos.w;
  let n1 = fbm(i.wpos.xz * 0.85);
  let n2 = vnoise(i.wpos.xz * 4.5);

  var albedo = vec3<f32>(0.22, 0.28, 0.32);
  if (abs(sc - 2.0) < 0.5) {
    // Bright tropical white-gold coral lagoon sand!
    albedo = mix(vec3<f32>(0.76, 0.72, 0.56), vec3<f32>(0.90, 0.86, 0.72), n1) * (0.92 + 0.14 * n2);
  } else if (abs(sc - 3.0) < 0.5) {
    // Forest stream: multi-tone river cobbles underwater -> lush mossy green banks above water!
    let wet = smoothstep(0.35, -0.15, i.wpos.y);
    let cobble = mix(vec3<f32>(0.36, 0.31, 0.25), vec3<f32>(0.54, 0.48, 0.39), n2) * (0.78 + 0.32 * n1);
    let moss = mix(vec3<f32>(0.18, 0.36, 0.15), vec3<f32>(0.29, 0.48, 0.20), n1);
    albedo = mix(moss, cobble * 0.82, wet);
  } else {
    albedo = mix(vec3<f32>(0.14, 0.20, 0.26), vec3<f32>(0.28, 0.34, 0.38), n1);
  }

  let ndl = max(dot(N, L), 0.0);
  var col = albedo * (0.34 + 0.78 * ndl);
  // Shimmering RGB caustics projected onto submerged terrain!
  if (i.wpos.y < 0.05) {
    let subDepth = max(0.0, -i.wpos.y);
    let caust = chromaticCaustics(i.wpos.xz * 0.45, t, U.sceneP.z);
    col += caust * albedo * exp(-subDepth * 0.22) * 0.85;
    if (U.sceneP.w > 0.5) {
      let camDist = length(U.camPos.xyz - i.wpos);
      let trans = exp(-U.absorb.rgb * camDist * 0.22);
      col = mix(U.deepCol.rgb * 0.85, col, trans);
    }
  }
  return vec4<f32>(aces(col), 1.0);
}

// ================= 3. INSTANCED 3D BODIES (GLACIERS, ICEBERGS, CORALS, ROCKS, BOAT, TREES) =================
struct BodyVIn {
  @location(0) lpos: vec3<f32>,
  @location(1) lnorm: vec3<f32>,
  @location(2) iPosKind: vec4<f32>,   // xyz=pos, w=kind
  @location(3) iRotTint: vec4<f32>,   // xyz=yaw,pitch,roll, w=tint
  @location(4) iScaleAlive: vec4<f32>,// xyz=scale, w=alive
};
struct BodyOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) norm: vec3<f32>,
  @location(2) binfo: vec4<f32>, // x=kind, y=tint, z=localY, w=localZ
};

fn rotYPR(v: vec3<f32>, yaw: f32, pitch: f32, roll: f32) -> vec3<f32> {
  // Roll (Z), Pitch (X), Yaw (Y)
  let cr = cos(roll); let sr = sin(roll);
  let p1 = vec3<f32>(v.x * cr - v.y * sr, v.x * sr + v.y * cr, v.z);
  let cp = cos(pitch); let sp = sin(pitch);
  let p2 = vec3<f32>(p1.x, p1.y * cp - p1.z * sp, p1.y * sp + p1.z * cp);
  let cy = cos(yaw); let sy = sin(yaw);
  return vec3<f32>(p2.x * cy + p2.z * sy, p2.y, -p2.x * sy + p2.z * cy);
}

@vertex fn vs_body(v: BodyVIn) -> BodyOut {
  var o: BodyOut;
  if (v.iScaleAlive.w < 0.5) {
    o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    return o;
  }
  let kind = v.iPosKind.w;
  var lp = v.lpos;
  // Sculpt distinct architectural silhouettes per body kind directly in VS!
  if (kind > 4.5 && kind < 5.5) {
    // Speedboat V-hull taper toward bow (+z) & sleek cabin step
    let bow = smoothstep(0.05, 0.5, lp.z);
    lp.x *= 1.0 - bow * 0.72;
    if (lp.y < 0.0) { lp.x *= 0.78; }
    if (lp.y > 0.15 && lp.z > 0.1) { lp.y *= 0.55; }
  } else if (kind > 5.5) {
    // Tapered evergreen pine tree cone silhouette!
    let h01 = clamp(lp.y + 0.5, 0.0, 1.0);
    let tierW = mix(1.0, 0.08, h01) * (0.85 + 0.22 * fract(h01 * 4.0));
    lp.x *= tierW; lp.z *= tierW;
  } else if (kind > 3.5 && kind < 4.5) {
    // Branching coral mound organic bulge
    let b = 0.85 + 0.28 * sin(lp.x * 9.0 + v.iRotTint.w * 12.0) * cos(lp.z * 9.0 + lp.y * 7.0);
    lp *= b;
  } else {
    // Faceted jagged glacier cliff / iceberg / boulder crags with organic ridge displacement
    let ridge = 0.80 + 0.32 * sin(lp.x * 7.8 + lp.y * 5.6 + v.iRotTint.x * 3.0) * cos(lp.z * 7.2 - lp.y * 4.5);
    let taper = mix(1.08, 0.72, clamp(lp.y + 0.5, 0.0, 1.0));
    lp.x *= ridge * taper;
    lp.z *= ridge * taper;
    lp.y *= 0.88 + 0.22 * cos(lp.x * 6.0 + lp.z * 6.0 + v.iRotTint.w * 8.0);
  }
  let scaled = lp * v.iScaleAlive.xyz;
  let wpos = v.iPosKind.xyz + rotYPR(scaled, v.iRotTint.x, v.iRotTint.y, v.iRotTint.z);
  let wnorm = normalize(rotYPR(v.lnorm / max(v.iScaleAlive.xyz, vec3<f32>(0.2)), v.iRotTint.x, v.iRotTint.y, v.iRotTint.z));
  o.wpos = wpos;
  o.norm = wnorm;
  o.clip = U.vp * vec4<f32>(wpos, 1.0);
  o.binfo = vec4<f32>(kind, v.iRotTint.w, v.lpos.y, v.lpos.z);
  return o;
}

@fragment fn fs_body(i: BodyOut) -> @location(0) vec4<f32> {
  let N = normalize(i.norm);
  let L = normalize(U.sunDir.xyz);
  let V = normalize(U.camPos.xyz - i.wpos);
  let kind = i.binfo.x;
  let tint = i.binfo.y;
  let ndl = max(dot(N, L), 0.0);
  let hemi = 0.5 + 0.5 * N.y;
  let grain = fbm(i.wpos.xz * 1.4 + vec2<f32>(i.wpos.y * 1.2));

  var col = vec3<f32>(0.8);
  var spec = 0.0;
  var sss = vec3<f32>(0.0);

  if (kind < 2.5) {
    // Glacier cliff & buoyant icebergs: crisp sunlit snow cap + deep crevasse cyan-blue SSS!
    let crev = fbm(i.wpos.xz * 2.1 + vec2<f32>(i.wpos.y * 2.8));
    let snow = smoothstep(0.24, 0.65, N.y + crev * 0.28);
    let deepIce = mix(vec3<f32>(0.08, 0.36, 0.58), vec3<f32>(0.26, 0.74, 0.94), crev);
    let snowCol = vec3<f32>(0.95, 0.98, 1.00);
    col = mix(deepIce, snowCol, snow);
    let back = pow(max(dot(V, -L), 0.0), 2.5);
    sss = vec3<f32>(0.08, 0.60, 0.86) * (0.22 + 0.65 * back) * (1.0 - snow * 0.75);
    spec = pow(max(dot(N, normalize(L + V)), 0.0), 64.0) * 0.55;
  } else if (kind < 3.5) {
    // Mossy wet river boulders
    let wet = smoothstep(0.45, -0.05, i.wpos.y);
    let moss = smoothstep(0.42, 0.75, N.y) * (1.0 - wet * 0.65);
    col = mix(vec3<f32>(0.34, 0.35, 0.36), vec3<f32>(0.22, 0.42, 0.18), moss) * (0.78 + 0.35 * grain);
    col *= mix(1.0, 0.55, wet);
    spec = pow(max(dot(N, normalize(L + V)), 0.0), 32.0) * (0.08 + 0.55 * wet);
  } else if (kind < 4.5) {
    // Colorful coral reef palette (magenta, coral-orange, golden amber, purple, seafoam)
    let cA = vec3<f32>(0.95, 0.32, 0.48);
    let cB = vec3<f32>(0.98, 0.66, 0.22);
    let cC = vec3<f32>(0.58, 0.34, 0.92);
    let cD = vec3<f32>(0.20, 0.82, 0.64);
    col = select(mix(cC, cD, (tint - 0.5) * 2.0), mix(cA, cB, tint * 2.0), tint < 0.5);
    col *= 0.82 + 0.32 * grain;
  } else if (kind < 5.5) {
    // Racing Speedboat: glossy white hull, crimson racing stripe, dark tinted windshield
    let isStripe = abs(i.binfo.z + 0.05) < 0.12;
    let isGlass = i.binfo.z > 0.14 && i.binfo.w > -0.15 && i.binfo.w < 0.28;
    col = select(vec3<f32>(0.95, 0.96, 0.98), vec3<f32>(0.88, 0.14, 0.18), isStripe);
    col = select(col, vec3<f32>(0.06, 0.12, 0.18), isGlass);
    spec = pow(max(dot(N, normalize(L + V)), 0.0), 80.0) * 0.85;
  } else {
    // Evergreen Forest Pine Tree
    col = mix(vec3<f32>(0.10, 0.24, 0.12), vec3<f32>(0.20, 0.42, 0.19), clamp(i.binfo.z + 0.5, 0.0, 1.0)) * (0.85 + 0.25 * grain);
  }

  let skyFill = mix(U.deepCol.rgb * 0.55, U.skyTop.rgb * 0.72, hemi);
  var rgb = col * (vec3<f32>(0.28 + 0.82 * ndl * U.absorb.w) + skyFill * 0.38) + sss + vec3<f32>(spec);

  // Submerged bodies receive animated RGB caustics + Beer-Lambert water tint!
  if (i.wpos.y < 0.05) {
    let subD = max(0.0, -i.wpos.y);
    let caust = chromaticCaustics(i.wpos.xz * 0.45, U.camPos.w, U.sceneP.z);
    rgb += caust * col * exp(-subD * 0.25) * 0.75;
    let optD = select(subD * 1.4, length(U.camPos.xyz - i.wpos) * 0.26, U.sceneP.w > 0.5);
    let trans = exp(-U.absorb.rgb * optD);
    rgb = mix(U.deepCol.rgb, rgb, trans);
  }
  return vec4<f32>(aces(rgb), 1.0);
}

// ================= 4. OPTICAL WATER SURFACE (GERSTNER + SWE + BEER-LAMBERT + CAUSTICS + SNELL'S WINDOW) =================
struct WaterOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) wpos: vec3<f32>,
  @location(1) foam: f32,
};

@vertex fn vs_water(@location(0) uv: vec2<f32>) -> WaterOut {
  let wx = (uv.x * 2.0 - 1.0) * HALF_E;
  let wz = (uv.y * 2.0 - 1.0) * HALF_E;
  let hf = sampleHF(wx, wz);
  let gh = gerstnerHeight(vec2<f32>(wx, wz), U.camPos.w, U.sunDir.w, U.sceneP.x);
  let wy = hf.x + gh;
  var o: WaterOut;
  o.wpos = vec3<f32>(wx, wy, wz);
  o.foam = hf.y;
  o.clip = U.vp * vec4<f32>(o.wpos, 1.0);
  return o;
}

@fragment fn fs_water(i: WaterOut) -> @location(0) vec4<f32> {
  let t = U.camPos.w;
  let wind = U.sunDir.w;
  let sc = U.sceneP.x;
  let clarity = U.sceneP.y;
  let tier = U.sceneP.z;
  let L = normalize(U.sunDir.xyz);
  let V = normalize(U.camPos.xyz - i.wpos);

  // Finite-difference normal combining live Pure-Mojo WASM SWE heightfield + Gerstner swell + scrolling capillary ripples
  let eps = 0.22;
  let hL = sampleHF(i.wpos.x - eps, i.wpos.z).x + gerstnerHeight(i.wpos.xz - vec2<f32>(eps, 0.0), t, wind, sc);
  let hR = sampleHF(i.wpos.x + eps, i.wpos.z).x + gerstnerHeight(i.wpos.xz + vec2<f32>(eps, 0.0), t, wind, sc);
  let hD = sampleHF(i.wpos.x, i.wpos.z - eps).x + gerstnerHeight(i.wpos.xz - vec2<f32>(0.0, eps), t, wind, sc);
  let hU = sampleHF(i.wpos.x, i.wpos.z + eps).x + gerstnerHeight(i.wpos.xz + vec2<f32>(0.0, eps), t, wind, sc);

  let flow = select(vec2<f32>(0.0), vec2<f32>(-t * 3.0, 0.0), abs(sc - 3.0) < 0.5);
  let cap1 = fbm((i.wpos.xz + flow) * 1.9 + vec2<f32>(t * 0.65, -t * 0.48));
  let cap2 = fbm((i.wpos.xz + flow) * 3.8 - vec2<f32>(t * 0.85, t * 0.72));
  let capScale = select(0.14, 0.08, tier > 1.5) * (0.4 + 0.6 * wind);
  var N = normalize(vec3<f32>(
    -(hR - hL) / (2.0 * eps) + (cap1 - 0.5) * capScale,
    1.0,
    -(hU - hD) / (2.0 * eps) + (cap2 - 0.5) * capScale
  ));

  // ---- UNDERWATER VIEW: TRUE SNELL'S WINDOW (48.6° Critical Angle Total Internal Reflection!) ----
  if (U.sceneP.w > 0.5) {
    let Ndown = -N;
    let cosTheta = clamp(dot(Ndown, V), 0.0, 1.0);
    // Critical angle arcsin(1/1.333) = 48.60 deg -> cos = 0.661
    let snellMask = smoothstep(0.62, 0.71, cosTheta);
    let refrSky = evalSky(normalize(vec3<f32>(-V.x * 1.333, max(0.08, -V.y), -V.z * 1.333)));
    let caustGlow = chromaticCaustics(i.wpos.xz * 0.45, t, tier) * vec3<f32>(0.25, 0.78, 0.85);
    let tirCol = U.deepCol.rgb * 1.15 + caustGlow * 0.65;
    // Shimmering bright edge rim at the Snell's Window boundary
    let rim = exp(-pow((cosTheta - 0.661) * 18.0, 2.0)) * vec3<f32>(0.55, 0.92, 1.0) * 0.75;
    let col = mix(tirCol, refrSky * 1.15, snellMask) + rim;
    return vec4<f32>(aces(col), 0.96);
  }

  // ---- ABOVE-WATER VIEW: DIELECTRIC FRESNEL + ANALYTICAL REFRACTED SEABED + BEER-LAMBERT + SSS + FOAM ----
  let ndv = clamp(dot(N, V), 0.0, 1.0);
  let fresnel = 0.020 + 0.980 * pow(1.0 - ndv, 5.0);

  // Refracted ray hits the sculpted seabed for crystal-clear shallow water & caustics!
  let bedY = sampleBed(i.wpos.x, i.wpos.z);
  let waterDepth = max(0.05, i.wpos.y - bedY);
  let refrOff = N.xz * min(waterDepth, 4.0) * 0.35;
  let bedP = i.wpos.xz + refrOff;
  let bedH2 = sampleBed(bedP.x, bedP.y);
  let optDepth = max(0.05, (i.wpos.y - bedH2) / max(ndv, 0.25));

  var bedCol = vec3<f32>(0.18, 0.25, 0.30);
  if (abs(sc - 2.0) < 0.5) {
    bedCol = mix(vec3<f32>(0.76, 0.72, 0.55), vec3<f32>(0.90, 0.86, 0.72), fbm(bedP * 0.85));
  } else if (abs(sc - 3.0) < 0.5) {
    bedCol = mix(vec3<f32>(0.32, 0.28, 0.22), vec3<f32>(0.52, 0.45, 0.35), vnoise(bedP * 3.8));
  }
  let caust = chromaticCaustics(bedP * 0.48, t, tier);
  let litBed = bedCol * (0.45 + 0.65 * max(L.y, 0.2)) + caust * bedCol * 0.95 * exp(-waterDepth * 0.24);

  // Exact Beer-Lambert spectral absorption exp(-sigma * depth)
  let extScale = max(0.25, 1.55 - clarity);
  let trans = exp(-U.absorb.rgb * optDepth * extScale);
  let refrCol = mix(U.deepCol.rgb, litBed, trans);

  // Wave-crest turquoise Subsurface Scattering (SSS)
  let crest = clamp(i.wpos.y * 1.4 + 0.25, 0.0, 1.0);
  let backSun = pow(max(dot(V, -L + N * 0.45), 0.0), 3.0);
  let sssCol = vec3<f32>(0.06, 0.52, 0.56) * crest * (0.25 + 0.95 * backSun) * U.absorb.w;

  // Sky reflection + crisp GGX sun glitter path
  let reflDir = reflect(-V, N);
  let skyRefl = evalSky(vec3<f32>(reflDir.x, max(0.02, reflDir.y), reflDir.z));
  let H = normalize(L + V);
  let ndh = max(dot(N, H), 0.0);
  let sunGlint = vec3<f32>(1.0, 0.95, 0.86) * (pow(ndh, 380.0) * 3.4 + pow(ndh, 48.0) * 0.25) * U.absorb.w;

  var col = mix(refrCol + sssCol, skyRefl, fresnel) + sunGlint;

  // Multi-octave cellular whitewater foam (crisp lacy crests & splash rings without washing out deep water!)
  let shoreFoam = smoothstep(0.45, 0.04, waterDepth) * (0.45 + 0.55 * cap2);
  let lace = smoothstep(0.36, 0.78, fbm((i.wpos.xz + flow) * 3.1 + vec2<f32>(cap1 * 1.4)));
  let foamMask = clamp(smoothstep(0.18, 0.88, i.foam) * (0.45 + 0.75 * lace) + shoreFoam * 0.65, 0.0, 1.0);
  let foamLit = vec3<f32>(0.95, 0.98, 1.0) * (0.72 + 0.34 * max(dot(N, L), 0.0));
  col = mix(col, foamLit, foamMask * 0.88);

  // Seamless distance horizon mist blend
  let dist = length(i.wpos.xz - U.camPos.xz);
  let fog = smoothstep(14.0, 32.0, dist);
  col = mix(col, U.skyHor.rgb, fog * 0.55);

  // Softly fade alpha on ultra-shallow stream edges so mossy riverbanks blend cleanly
  let alpha = smoothstep(-0.08, 0.16, waterDepth) * (0.86 + 0.14 * fresnel + 0.14 * foamMask);
  return vec4<f32>(aces(col), clamp(alpha, 0.0, 0.99));
}

// ================= 5. BALLISTIC GLACIER SPRAY & SPEEDBOAT MIST SPRITES =================
struct PartVIn {
  @location(0) corner: vec2<f32>,
  @location(1) pPosVelX: vec4<f32>, // xyz=pos, w=vx
  @location(2) pMeta: vec4<f32>,    // x=vy, y=vz, z=size, w=life
};
struct PartOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) life: f32,
};

@vertex fn vs_part(v: PartVIn) -> PartOut {
  var o: PartOut;
  if (v.pMeta.w <= 0.01) {
    o.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    return o;
  }
  let right = normalize(vec3<f32>(U.vp[0][0], U.vp[1][0], U.vp[2][0]));
  let up    = normalize(vec3<f32>(U.vp[0][1], U.vp[1][1], U.vp[2][1]));
  let sz = v.pMeta.z * (1.25 - 0.35 * clamp(v.pMeta.w, 0.0, 1.0));
  let wpos = v.pPosVelX.xyz + (right * v.corner.x + up * v.corner.y) * sz;
  o.clip = U.vp * vec4<f32>(wpos, 1.0);
  o.uv = v.corner;
  o.life = clamp(v.pMeta.w, 0.0, 1.0);
  return o;
}

@fragment fn fs_part(i: PartOut) -> @location(0) vec4<f32> {
  let d = length(i.uv);
  if (d > 1.0) { discard; }
  let soft = pow(1.0 - d, 1.7) * i.life * 0.85;
  return vec4<f32>(0.94, 0.98, 1.0, soft);
}
`;

const SCENE_THEMES = [
  // 0: Glacier Calving (crisp Arctic sunlight, turquoise glacial fjord)
  { sun: [0.55, 0.58, 0.60], skyTop: [0.16, 0.42, 0.74], skyHor: [0.76, 0.88, 0.96], deep: [0.02, 0.14, 0.24], absorb: [0.40, 0.13, 0.07, 1.15] },
  // 1: Deep-Sea Whirlpool (dramatic storm-teal abyss)
  { sun: [-0.45, 0.48, 0.75], skyTop: [0.09, 0.18, 0.30], skyHor: [0.36, 0.49, 0.58], deep: [0.01, 0.07, 0.14], absorb: [0.46, 0.18, 0.10, 1.00] },
  // 2: Underwater Coral Reef (bright tropical crystal turquoise lagoon)
  { sun: [0.32, 0.84, 0.44], skyTop: [0.14, 0.54, 0.90], skyHor: [0.72, 0.92, 0.98], deep: [0.02, 0.28, 0.42], absorb: [0.36, 0.09, 0.05, 1.25] },
  // 3: Forest Stream (warm alpine woodland sunlight, crystal emerald creek)
  { sun: [0.62, 0.64, -0.45], skyTop: [0.22, 0.50, 0.78], skyHor: [0.80, 0.88, 0.84], deep: [0.03, 0.22, 0.18], absorb: [0.38, 0.12, 0.14, 1.12] },
  // 4: Speedboat Wake (Mediterranean azure coastal bay)
  { sun: [0.48, 0.72, 0.50], skyTop: [0.12, 0.44, 0.84], skyHor: [0.74, 0.88, 0.96], deep: [0.02, 0.16, 0.34], absorb: [0.42, 0.14, 0.06, 1.20] },
  // 5: Polar Sea Ice (golden Arctic low sun, crisp sapphire water)
  { sun: [-0.72, 0.28, -0.63], skyTop: [0.14, 0.26, 0.52], skyHor: [0.92, 0.78, 0.68], deep: [0.02, 0.11, 0.22], absorb: [0.44, 0.15, 0.08, 1.22] },
];

function mat4Persp(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov * 0.5), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far * nf, -1, 0, 0, far * near * nf, 0]);
}
function mat4LookAt(eye, tgt, up) {
  let zx = eye[0] - tgt[0], zy = eye[1] - tgt[1], zz = eye[2] - tgt[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]), 1,
  ]);
}
function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  return o;
}
function mat4Inv(m) {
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
  det = 1 / det;
  for (let i = 0; i < 16; i++) inv[i] *= det;
  return inv;
}

function buildGridMesh(res) {
  const verts = new Float32Array((res + 1) * (res + 1) * 2);
  let k = 0;
  for (let z = 0; z <= res; z++) {
    for (let x = 0; x <= res; x++) {
      verts[k++] = x / res;
      verts[k++] = z / res;
    }
  }
  const idx = new Uint32Array(res * res * 6);
  let j = 0;
  for (let z = 0; z < res; z++) {
    for (let x = 0; x < res; x++) {
      const a = z * (res + 1) + x, b = a + 1, c = a + res + 1, d = c + 1;
      idx[j++] = a; idx[j++] = c; idx[j++] = b;
      idx[j++] = b; idx[j++] = c; idx[j++] = d;
    }
  }
  return { verts, idx };
}

function buildFacetedUnitMesh() {
  // Subdivided unit icosahedron-like faceted rock/ice/hull prism (36 tris, crisp flat normals!)
  const faces = [
    [[-0.5,-0.5,-0.5],[0.5,-0.5,-0.5],[0.5,0.5,-0.5],[-0.5,0.5,-0.5]],
    [[0.5,-0.5,0.5],[-0.5,-0.5,0.5],[-0.5,0.5,0.5],[0.5,0.5,0.5]],
    [[-0.5,-0.5,0.5],[-0.5,-0.5,-0.5],[-0.5,0.5,-0.5],[-0.5,0.5,0.5]],
    [[0.5,-0.5,-0.5],[0.5,-0.5,0.5],[0.5,0.5,0.5],[0.5,0.5,-0.5]],
    [[-0.5,0.5,-0.5],[0.5,0.5,-0.5],[0.5,0.5,0.5],[-0.5,0.5,0.5]],
    [[-0.5,-0.5,0.5],[0.5,-0.5,0.5],[0.5,-0.5,-0.5],[-0.5,-0.5,-0.5]],
  ];
  const out = [];
  const pushTri = (a, b, c) => {
    const ux = b[0]-a[0], uy = b[1]-a[1], uz = b[2]-a[2];
    const vx = c[0]-a[0], vy = c[1]-a[1], vz = c[2]-a[2];
    let nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
    const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
    out.push(...a, nx, ny, nz, ...b, nx, ny, nz, ...c, nx, ny, nz);
  };
  for (const q of faces) {
    const mid = [(q[0][0]+q[2][0])*0.5, (q[0][1]+q[2][1])*0.5, (q[0][2]+q[2][2])*0.5];
    const ml = Math.hypot(...mid) || 1;
    const bump = [mid[0]*1.08, mid[1]*1.08, mid[2]*1.08];
    pushTri(q[0], q[1], bump);
    pushTri(q[1], q[2], bump);
    pushTri(q[2], q[3], bump);
    pushTri(q[3], q[0], bump);
  }
  return new Float32Array(out);
}

export class FlintWateryRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = "none";
    this.tier = 0; // 0=Ultra (160x160 + 4xMSAA), 1=Balanced (112x112), 2=Mobile (64x64)
    this.sceneId = 0;
    this.clarity = 0.88;
    this.wind = 1.0;
    this.sunElevOffset = 0.0;
    this.underwater = false;
    this.camera = { yaw: 0.25, pitch: 0.36, dist: 21.0, target: [0, 0.2, 0] };
    this.vp = new Float32Array(16);
    this.invVp = new Float32Array(16);
    this.bodyCount = 0;
    this.maxParticles = 512;
  }

  async init() {
    if (!navigator.gpu) {
      this.backend = "No WebGPU";
      return false;
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return false;
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (e) => {
      console.error("[FlintWatery WebGPU Error]", e.error ? e.error.message : e);
    });
    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: "opaque" });
    this._buildResources();
    if (this.mod && this.mod.getCompilationInfo) {
      const info = await this.mod.getCompilationInfo();
      for (const m of info.messages) {
        if (m.type === "error") console.error(`[WGSL line ${m.lineNum}:${m.linePos}] ${m.message}`);
      }
    }
    this.setTier(0);
    return true;
  }

  _buildResources() {
    const dev = this.device;
    this.mod = dev.createShaderModule({ code: WGSL_WATERY });
    this.uniformBuf = dev.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.hfBuf = dev.createBuffer({ size: 96 * 96 * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bedBuf = dev.createBuffer({ size: 96 * 96 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bodyInstBuf = dev.createBuffer({ size: 40 * 48, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.partInstBuf = dev.createBuffer({ size: 512 * 32, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });

    const bgl = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      ],
    });
    this.bindGroup = dev.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.hfBuf } },
        { binding: 2, resource: { buffer: this.bedBuf } },
      ],
    });
    this.pipeLayout = dev.createPipelineLayout({ bindGroupLayouts: [bgl] });

    // Pre-build 3 resolution water meshes for instant 3-tier GPU scaling!
    this.waterMeshes = [160, 112, 64].map((res) => {
      const m = buildGridMesh(res);
      const vb = dev.createBuffer({ size: m.verts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      const ib = dev.createBuffer({ size: m.idx.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      dev.queue.writeBuffer(vb, 0, m.verts);
      dev.queue.writeBuffer(ib, 0, m.idx);
      return { res, vb, ib, count: m.idx.length };
    });

    // Seabed mesh (96x96)
    const bedM = buildGridMesh(95);
    this.bedVB = dev.createBuffer({ size: bedM.verts.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.bedIB = dev.createBuffer({ size: bedM.idx.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.bedVB, 0, bedM.verts);
    dev.queue.writeBuffer(this.bedIB, 0, bedM.idx);
    this.bedIdxCount = bedM.idx.length;

    // Unit faceted body mesh
    const bm = buildFacetedUnitMesh();
    this.bodyVB = dev.createBuffer({ size: bm.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.bodyVB, 0, bm);
    this.bodyVertCount = bm.length / 6;

    // Spray quad corners
    const quad = new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]);
    this.quadVB = dev.createBuffer({ size: quad.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.quadVB, 0, quad);
  }

  setTier(tier) {
    this.tier = tier;
    this.sampleCount = tier === 0 ? 4 : 1;
    this.backend = tier === 0 ? "WebGPU Ultra · 160² · 4×MSAA" : tier === 1 ? "WebGPU Balanced · 112²" : "WebGPU Mobile · 64²";
    if (this.msaaTex) { this.msaaTex.destroy(); this.msaaTex = null; }
    if (this.depthTex) { this.depthTex.destroy(); this.depthTex = null; }
    this._rebuildPipelines();
  }

  _rebuildPipelines() {
    const dev = this.device, mod = this.mod, layout = this.pipeLayout;
    const msaa = { count: this.sampleCount };
    const blend = {
      color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    };

    this.skyPipe = dev.createRenderPipeline({
      layout,
      vertex: { module: mod, entryPoint: "vs_sky" },
      fragment: { module: mod, entryPoint: "fs_sky", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
      multisample: msaa,
    });

    this.bedPipe = dev.createRenderPipeline({
      layout,
      vertex: { module: mod, entryPoint: "vs_bed", buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] }] },
      fragment: { module: mod, entryPoint: "fs_bed", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: msaa,
    });

    this.bodyPipe = dev.createRenderPipeline({
      layout,
      vertex: {
        module: mod,
        entryPoint: "vs_body",
        buffers: [
          { arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }] },
          {
            arrayStride: 48,
            stepMode: "instance",
            attributes: [
              { shaderLocation: 2, offset: 0, format: "float32x4" },
              { shaderLocation: 3, offset: 16, format: "float32x4" },
              { shaderLocation: 4, offset: 32, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: { module: mod, entryPoint: "fs_body", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: msaa,
    });

    this.waterPipe = dev.createRenderPipeline({
      layout,
      vertex: { module: mod, entryPoint: "vs_water", buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] }] },
      fragment: { module: mod, entryPoint: "fs_water", targets: [{ format: this.format, blend }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: msaa,
    });

    this.partPipe = dev.createRenderPipeline({
      layout,
      vertex: {
        module: mod,
        entryPoint: "vs_part",
        buffers: [
          { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] },
          {
            arrayStride: 32,
            stepMode: "instance",
            attributes: [
              { shaderLocation: 1, offset: 0, format: "float32x4" },
              { shaderLocation: 2, offset: 16, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: { module: mod, entryPoint: "fs_part", targets: [{ format: this.format, blend }] },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less" },
      multisample: msaa,
    });
  }

  uploadBed(bedF32) {
    if (this.device) this.device.queue.writeBuffer(this.bedBuf, 0, bedF32);
  }

  uploadDynamic(hfF32, bodiesF32, bodyCount, partsF32) {
    if (!this.device) return;
    this.device.queue.writeBuffer(this.hfBuf, 0, hfF32);
    this.bodyCount = bodyCount;
    if (bodyCount > 0) {
      // Repack 12-float WASM body stride -> 12-float GPU instance layout (pos+kind, rot+tint, scale+alive)
      const packed = new Float32Array(bodyCount * 12);
      for (let i = 0; i < bodyCount; i++) {
        const s = i * 12, d = i * 12;
        packed[d + 0] = bodiesF32[s + 0]; packed[d + 1] = bodiesF32[s + 1]; packed[d + 2] = bodiesF32[s + 2]; packed[d + 3] = bodiesF32[s + 9];
        packed[d + 4] = bodiesF32[s + 3]; packed[d + 5] = bodiesF32[s + 4]; packed[d + 6] = bodiesF32[s + 5]; packed[d + 7] = bodiesF32[s + 10];
        packed[d + 8] = bodiesF32[s + 6]; packed[d + 9] = bodiesF32[s + 7]; packed[d + 10] = bodiesF32[s + 8]; packed[d + 11] = bodiesF32[s + 11];
      }
      this.device.queue.writeBuffer(this.bodyInstBuf, 0, packed);
    }
    this.device.queue.writeBuffer(this.partInstBuf, 0, partsF32);
  }

  getEyePosition() {
    const c = this.camera;
    const cp = Math.cos(c.pitch), sp = Math.sin(c.pitch);
    const eye = [
      c.target[0] + c.dist * cp * Math.sin(c.yaw),
      c.target[1] + c.dist * sp,
      c.target[2] + c.dist * cp * Math.cos(c.yaw),
    ];
    return eye;
  }

  screenToWaterPlane(clientX, clientY) {
    if (!this.invVp) return null;
    const rect = this.canvas.getBoundingClientRect();
    const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ny = 1 - ((clientY - rect.top) / rect.height) * 2;
    const unp = (z) => {
      const m = this.invVp;
      const x = m[0]*nx + m[4]*ny + m[8]*z + m[12];
      const y = m[1]*nx + m[5]*ny + m[9]*z + m[13];
      const zz = m[2]*nx + m[6]*ny + m[10]*z + m[14];
      const w = m[3]*nx + m[7]*ny + m[11]*z + m[15];
      return [x/w, y/w, zz/w];
    };
    const p0 = unp(0), p1 = unp(1);
    const dy = p1[1] - p0[1];
    if (Math.abs(dy) < 1e-5) return null;
    const t = -p0[1] / dy;
    if (t < 0) return null;
    return [p0[0] + t * (p1[0] - p0[0]), p0[2] + t * (p1[2] - p0[2])];
  }

  render(timeSec) {
    if (!this.device) return;
    const dpr = Math.min(window.devicePixelRatio || 1, this.tier === 2 ? 1 : 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h || !this.depthTex) {
      this.canvas.width = w; this.canvas.height = h;
      if (this.msaaTex) this.msaaTex.destroy();
      if (this.depthTex) this.depthTex.destroy();
      if (this.sampleCount > 1) {
        this.msaaTex = this.device.createTexture({ size: [w, h], sampleCount: this.sampleCount, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
      }
      this.depthTex = this.device.createTexture({ size: [w, h], sampleCount: this.sampleCount, format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }

    const eye = this.getEyePosition();
    const isUW = eye[1] < -0.05;
    this.underwater = isUW;
    const view = mat4LookAt(eye, this.camera.target, [0, 1, 0]);
    const proj = mat4Persp((48 * Math.PI) / 180, w / h, 0.1, 180);
    this.vp = mat4Mul(proj, view);
    this.invVp = mat4Inv(this.vp) || new Float32Array(16);

    const th = SCENE_THEMES[this.sceneId] || SCENE_THEMES[0];
    const sunY = Math.max(0.12, Math.min(0.95, th.sun[1] + this.sunElevOffset));
    const u = new Float32Array(64);
    u.set(this.vp, 0);
    u.set(this.invVp, 16);
    u.set([eye[0], eye[1], eye[2], timeSec], 32);
    u.set([th.sun[0], sunY, th.sun[2], this.wind], 36);
    u.set([this.sceneId, this.clarity, this.tier, isUW ? 1.0 : 0.0], 40);
    u.set([...th.skyTop, 1], 44);
    u.set([...th.skyHor, 1], 48);
    u.set([...th.deep, 1], 52);
    u.set(th.absorb, 56);
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);

    const enc = this.device.createCommandEncoder();
    const colorAtt = this.sampleCount > 1
      ? { view: this.msaaTex.createView(), resolveTarget: this.context.getCurrentTexture().createView(), clearValue: { r: 0.02, g: 0.08, b: 0.14, a: 1 }, loadOp: "clear", storeOp: "discard" }
      : { view: this.context.getCurrentTexture().createView(), clearValue: { r: 0.02, g: 0.08, b: 0.14, a: 1 }, loadOp: "clear", storeOp: "store" };

    const pass = enc.beginRenderPass({
      colorAttachments: [colorAtt],
      depthStencilAttachment: { view: this.depthTex.createView(), depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "discard" },
    });

    // 1. Procedural Sky / Underwater God-Rays
    pass.setPipeline(this.skyPipe);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);

    // 2. Sculpted Seabed / Riverbed / Coral Floor
    pass.setPipeline(this.bedPipe);
    pass.setBindGroup(0, this.bindGroup);
    pass.setVertexBuffer(0, this.bedVB);
    pass.setIndexBuffer(this.bedIB, "uint32");
    pass.drawIndexed(this.bedIdxCount);

    // 3. Instanced 3D Glaciers, Icebergs, Corals, Boulders, Speedboat & Pines
    if (this.bodyCount > 0) {
      pass.setPipeline(this.bodyPipe);
      pass.setBindGroup(0, this.bindGroup);
      pass.setVertexBuffer(0, this.bodyVB);
      pass.setVertexBuffer(1, this.bodyInstBuf);
      pass.draw(this.bodyVertCount, this.bodyCount);
    }

    // 4. Optical Water Surface (Tiered Resolution Mesh)
    const wm = this.waterMeshes[this.tier];
    pass.setPipeline(this.waterPipe);
    pass.setBindGroup(0, this.bindGroup);
    pass.setVertexBuffer(0, wm.vb);
    pass.setIndexBuffer(wm.ib, "uint32");
    pass.drawIndexed(wm.count);

    // 5. Ballistic Glacier Spray & Speedboat Mist
    pass.setPipeline(this.partPipe);
    pass.setBindGroup(0, this.bindGroup);
    pass.setVertexBuffer(0, this.quadVB);
    pass.setVertexBuffer(1, this.partInstBuf);
    pass.draw(6, this.maxParticles);

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}
