// Flint Studies Live — Pure WebGPU Real-Time Raymarched SDF + 16 glsl-studies Microstructure PBR Gallery (Zero Three.js)
// Strict WGSL (zero vec +/- scalar, zero reserved keywords, live getCompilationInfo & uncapturederror reporting).

const WGSL_STUDIES = /* wgsl */ `
struct Uniforms {
  resTime: vec4<f32>,    // x=width, y=height, z=time, w=aspect
  camOrbit: vec4<f32>,   // x=yaw, y=pitch, z=dist, w=lightAz
  studyP: vec4<f32>,     // x=studyId (0..15), y=shapeId (0..4), z=scale, w=roughBias
  debugP: vec4<f32>,     // x=bumpAmt, y=anisoOrFilm, z=viewMode (0=PBR,1=Lipschitz,2=Normals), w=0
};
@group(0) @binding(0) var<uniform> U: Uniforms;

const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;

fn hash21(p: vec2<f32>) -> f32 {
  var q = fract(p * vec2<f32>(127.1, 311.7));
  q += vec2<f32>(dot(q, q + vec2<f32>(34.53)));
  return fract(q.x * q.y);
}

fn hash31(p: vec3<f32>) -> f32 {
  var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
  q += vec3<f32>(dot(q, q.yzx + vec3<f32>(33.33)));
  return fract((q.x + q.y) * q.z);
}

fn vnoise2(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
    mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
    u.y
  );
}

fn fbm2(p: vec2<f32>) -> f32 {
  var v = 0.0; var a = 0.5; var q = p;
  for (var k = 0; k < 4; k++) {
    v += a * vnoise2(q);
    q = q * 2.02 + vec2<f32>(13.7, 7.1);
    a *= 0.5;
  }
  return v;
}

fn voronoi2(p: vec2<f32>) -> vec3<f32> {
  let i = floor(p);
  let f = fract(p);
  var d1 = 8.0; var d2 = 8.0; var cid = 0.0;
  for (var oy = -1; oy <= 1; oy++) {
    for (var ox = -1; ox <= 1; ox++) {
      let g = vec2<f32>(f32(ox), f32(oy));
      let j = vec2<f32>(hash21(i + g), hash21(i + g + vec2<f32>(19.3, 47.1)));
      let o = vec2<f32>(0.15) + 0.70 * j;
      let d = length(g + o - f);
      if (d < d1) {
        d2 = d1; d1 = d; cid = hash21(i + g + vec2<f32>(7.1, 13.7));
      } else if (d < d2) {
        d2 = d;
      }
    }
  }
  return vec3<f32>(d1, d2 - d1, cid);
}

fn rot2(p: vec2<f32>, a: f32) -> vec2<f32> {
  let c = cos(a); let s = sin(a);
  return vec2<f32>(p.x * c - p.y * s, p.x * s + p.y * c);
}

// ---- Sculpted Hero SDF Shapes (5 Presets) ----
fn mapHero(p: vec3<f32>) -> f32 {
  let sh = i32(round(U.studyP.y));
  let bump = U.debugP.x;
  var d = length(p) - 1.05;
  if (sh == 1) {
    // Twisted Sculpted Torus
    let q = vec2<f32>(length(p.xz) - 0.80, p.y);
    let ang = atan2(p.z, p.x);
    let tw = rot2(q, ang * 2.0);
    let lobe = 0.34 + 0.06 * sin(atan2(tw.y, tw.x) * 3.0);
    d = (length(q) - lobe) * 0.88;
  } else if (sh == 2) {
    // Gyroid Minimal Surface Lattice inside sphere
    let g = sin(p.x * 4.4) * cos(p.y * 4.4) + sin(p.y * 4.4) * cos(p.z * 4.4) + sin(p.z * 4.4) * cos(p.x * 4.4);
    let shell = length(p) - 1.12;
    d = max(shell, (abs(g) - 0.28) * 0.19);
  } else if (sh == 3) {
    // Faceted Beveled Crystal Octahedron
    let oct = (abs(p.x) + abs(p.y) + abs(p.z) - 1.52) * 0.57735;
    let sph = length(p) - 1.12;
    d = max(oct, sph * 0.95) - 0.04;
  } else if (sh == 4) {
    // Fluted Classical Architectural Column Drum
    let r = length(p.xz);
    let ang = atan2(p.z, p.x);
    let flute = 0.036 * cos(ang * 14.0);
    let cyl = r - (0.76 + flute);
    let cap = abs(p.y) - 1.02;
    let ring = length(vec2<f32>(r - 0.84, abs(p.y) - 0.94)) - 0.09;
    d = min(max(cyl, cap), ring) * 0.9;
  }
  if (bump > 0.01) {
    let sc = 4.5 + U.studyP.z * 1.4;
    let disp = sin(p.x * sc) * cos(p.y * sc) * sin(p.z * sc) * 0.025 * bump;
    d += disp;
  }
  return d;
}

fn mapScene(p: vec3<f32>) -> vec2<f32> {
  let dh = mapHero(p);
  let dp = p.y + 1.18; // Studio cyclorama floor pedestal
  if (dh < dp) { return vec2<f32>(dh, 1.0); }
  return vec2<f32>(dp, 2.0);
}

fn calcNormal(p: vec3<f32>) -> vec3<f32> {
  let e = vec2<f32>(0.0018, -0.0018);
  return normalize(
    e.xyy * mapScene(p + e.xyy).x +
    e.yyx * mapScene(p + e.yyx).x +
    e.yxy * mapScene(p + e.yxy).x +
    e.xxx * mapScene(p + e.xxx).x
  );
}

fn calcLipschitz(p: vec3<f32>) -> f32 {
  let e = 0.004;
  let gx = (mapHero(p + vec3<f32>(e, 0.0, 0.0)) - mapHero(p - vec3<f32>(e, 0.0, 0.0))) / (2.0 * e);
  let gy = (mapHero(p + vec3<f32>(0.0, e, 0.0)) - mapHero(p - vec3<f32>(0.0, e, 0.0))) / (2.0 * e);
  let gz = (mapHero(p + vec3<f32>(0.0, 0.0, e)) - mapHero(p - vec3<f32>(0.0, 0.0, e))) / (2.0 * e);
  return length(vec3<f32>(gx, gy, gz));
}

fn softShadow(ro: vec3<f32>, rd: vec3<f32>) -> f32 {
  var res = 1.0;
  var t = 0.04;
  for (var k = 0; k < 28; k++) {
    let h = mapHero(ro + rd * t);
    res = min(res, 10.0 * h / t);
    t += clamp(h, 0.02, 0.25);
    if (res < 0.005 || t > 8.0) { break; }
  }
  return clamp(res, 0.0, 1.0);
}

fn calcAO(p: vec3<f32>, n: vec3<f32>) -> f32 {
  var occ = 0.0; var sca = 1.0;
  for (var k = 1; k <= 5; k++) {
    let h = 0.03 + 0.11 * f32(k);
    let d = mapScene(p + n * h).x;
    occ += (h - d) * sca;
    sca *= 0.72;
  }
  return clamp(1.0 - 1.65 * occ, 0.15, 1.0);
}

fn ggxSpec(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, rough: f32, F0: vec3<f32>) -> vec3<f32> {
  let H = normalize(V + L);
  let ndh = max(dot(N, H), 0.0);
  let ndv = max(dot(N, V), 0.001);
  let ndl = max(dot(N, L), 0.001);
  let hdv = max(dot(H, V), 0.0);
  let a = rough * rough;
  let a2 = max(a * a, 0.0018);
  let dn = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * dn * dn);
  let k = (rough + 1.0) * (rough + 1.0) / 8.0;
  let G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  let F = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - hdv, 5.0);
  return (D * G * F) / (4.0 * ndv * ndl + 0.001);
}

fn studioEnv(dir: vec3<f32>) -> vec3<f32> {
  let d = normalize(dir);
  let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
  var bg = mix(vec3<f32>(0.06, 0.08, 0.11), vec3<f32>(0.22, 0.28, 0.38), up);
  // Crisp overhead studio softbox + warm side rim strip
  let softbox = smoothstep(0.62, 0.88, d.y) * smoothstep(0.55, 0.15, abs(d.x));
  let rimStrip = smoothstep(0.70, 0.92, dot(d, normalize(vec3<f32>(-0.8, 0.35, -0.45))));
  bg += vec3<f32>(1.35, 1.38, 1.45) * softbox + vec3<f32>(0.55, 0.78, 1.05) * rimStrip;
  return bg;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + vec3<f32>(0.03))) / (x * (2.43 * x + vec3<f32>(0.59)) + vec3<f32>(0.14)), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ---- 16 Procedural glsl-studies Microstructure PBR Evaluators ----
struct MatEval {
  albedo: vec3<f32>,
  rough: f32,
  metallic: f32,
  emissive: vec3<f32>,
  bumpN: vec3<f32>,
};

fn evalStudyMaterial(p: vec3<f32>, N: vec3<f32>, V: vec3<f32>) -> MatEval {
  var m: MatEval;
  m.albedo = vec3<f32>(0.8); m.rough = 0.35; m.metallic = 0.0; m.emissive = vec3<f32>(0.0); m.bumpN = N;

  let sid = i32(round(U.studyP.x));
  let sc = U.studyP.z;
  let t = U.resTime.z;
  let film = U.debugP.y;

  // Seamless spherical + triplanar coordinates
  let an = abs(N);
  var uv = p.xz * sc;
  if (an.x > an.y && an.x > an.z) { uv = p.zy * sc; }
  else if (an.z > an.y && an.z > an.x) { uv = p.xy * sc; }
  let f1 = fbm2(uv * 2.2);
  let f2 = fbm2(uv * 5.2 + vec2<f32>(4.1, 1.9));
  let ndv = clamp(dot(N, V), 0.0, 1.0);

  if (sid == 0) {
    // 0: Thin-Film Iridescence (Airy spectral soap-bubble / morpho beetle interference)
    let opd = (1.6 + 2.4 * f1 + 1.8 * (1.0 - ndv)) * (2.2 + film * 2.2);
    let irid = vec3<f32>(0.5 + 0.5 * cos(opd), 0.5 + 0.5 * cos(opd + 2.094), 0.5 + 0.5 * cos(opd + 4.188));
    m.albedo = mix(vec3<f32>(0.10, 0.14, 0.22), irid, 0.88);
    m.rough = 0.09 + 0.08 * f2;
    m.metallic = 0.86;
  } else if (sid == 1) {
    // 1: Folded Damascus Steel (warped forge layers + brushed carbide sheen)
    let w = sin(uv.x * 5.0 + f1 * 6.5) * cos(uv.y * 3.0 - f2 * 4.5);
    let band = 0.5 + 0.5 * sin(w * 11.0 + uv.x * 9.0);
    let grain = vnoise2(vec2<f32>(uv.x * 48.0, uv.y * 6.0));
    let tone = 0.24 + 0.58 * band + 0.08 * grain;
    m.albedo = vec3<f32>(tone * 0.94, tone * 0.97, tone * 1.04);
    m.rough = 0.16 + 0.26 * (1.0 - band);
    m.metallic = 0.96;
    m.bumpN = normalize(N + vec3<f32>((band - 0.5) * 0.16, 0.0, (grain - 0.5) * 0.10));
  } else if (sid == 2) {
    // 2: Precious Fire Opal (view-dependent Voronoi diffraction flash domains!)
    let vor = voronoi2(uv * 3.6);
    let ph = vor.z * TAU + ndv * (5.5 + film * 3.5) + f1 * 2.2;
    let flash = smoothstep(0.62, 0.05, vor.x) * (0.45 + 0.55 * sin(vor.z * 24.0 + ndv * 8.0));
    let fire = vec3<f32>(0.5 + 0.5 * cos(ph), 0.5 + 0.5 * cos(ph + 2.1), 0.5 + 0.5 * cos(ph + 4.2));
    m.albedo = mix(vec3<f32>(0.09, 0.13, 0.19), fire, flash * 0.92);
    m.emissive = fire * flash * 0.45;
    m.rough = 0.07;
    m.metallic = 0.25;
  } else if (sid == 3) {
    // 3: Song Dynasty Celadon Crackle Ceramic (jade glaze + dark Voronoi crazing!)
    let vor = voronoi2(uv * 3.2);
    let crack = exp(-vor.y * 28.0);
    let jade = mix(vec3<f32>(0.48, 0.68, 0.61), vec3<f32>(0.64, 0.78, 0.72), f1);
    m.albedo = mix(jade, vec3<f32>(0.16, 0.14, 0.12), crack * 0.78);
    m.rough = mix(0.09, 0.62, crack);
    m.bumpN = normalize(N - vec3<f32>(crack * 0.18, 0.0, crack * 0.18));
  } else if (sid == 4) {
    // 4: Dendritic Ice Frost (crystalline Voronoi frost ridges + sunlit sparkle)
    let vor = voronoi2(uv * 4.4 + vec2<f32>(f1 * 0.9));
    let dend = exp(-vor.y * 9.5) * (0.55 + 0.45 * f2);
    let spark = pow(vnoise2(uv * 38.0), 10.0);
    m.albedo = mix(vec3<f32>(0.36, 0.66, 0.86), vec3<f32>(0.95, 0.98, 1.0), dend);
    m.emissive = vec3<f32>(0.6, 0.9, 1.0) * spark * 1.4;
    m.rough = mix(0.10, 0.48, dend);
    m.bumpN = normalize(N + vec3<f32>((dend - 0.5) * 0.25, 0.0, (f2 - 0.5) * 0.18));
  } else if (sid == 5) {
    // 5: Woven Gold Brocade (royal crimson silk + interlaced metallic gold damask!)
    let wx = sin(uv.x * 26.0);
    let wy = sin(uv.y * 26.0);
    let over = select(0.0, 1.0, wx * wy > 0.0);
    let motif = smoothstep(0.1, 0.65, sin(uv.x * 3.2) * cos(uv.y * 3.2) + 0.35 * sin((uv.x + uv.y) * 5.0));
    let gold = motif * (0.55 + 0.45 * over);
    let sheen = pow(1.0 - ndv, 3.0) * 0.18;
    m.albedo = mix(vec3<f32>(0.42, 0.07, 0.11) + vec3<f32>(sheen), vec3<f32>(0.94, 0.74, 0.28), gold);
    m.rough = mix(0.76, 0.26, gold);
    m.metallic = gold * 0.82;
    m.bumpN = normalize(N + vec3<f32>(wx * 0.14, 0.0, wy * 0.14));
  } else if (sid == 6) {
    // 6: Hammered Patina Copper (Voronoi planishing dimples + turquoise crevice patina)
    let vor = voronoi2(uv * 3.5);
    let dimp = vor.x * vor.x;
    let pat = smoothstep(0.24, 0.02, vor.y) * f1;
    m.albedo = mix(vec3<f32>(0.90, 0.48, 0.32) * (0.82 + 0.32 * dimp), vec3<f32>(0.22, 0.64, 0.56), pat);
    m.rough = mix(0.20, 0.72, pat);
    m.metallic = mix(0.95, 0.15, pat);
    m.bumpN = normalize(N + vec3<f32>((vor.x - 0.5) * 0.32, 0.0, (vor.y - 0.3) * 0.25));
  } else if (sid == 7) {
    // 7: End-Grain Oak Timber (concentric growth rings + medullary rays + satin varnish)
    let r = length(uv) * 5.2 + f1 * 2.1;
    let ring = 0.5 + 0.5 * sin(r * TAU);
    let ray = pow(0.5 + 0.5 * cos(atan2(uv.y, uv.x) * 38.0), 8.0) * 0.18;
    m.albedo = mix(vec3<f32>(0.36, 0.22, 0.11), vec3<f32>(0.76, 0.56, 0.34), ring) + vec3<f32>(ray * 0.4);
    m.rough = mix(0.58, 0.34, ring);
    m.bumpN = normalize(N + vec3<f32>((ring - 0.5) * 0.14, 0.0, ray * 0.2));
  } else if (sid == 8) {
    // 8: Terrazzo Marble Aggregate (angular colored stone chips in honed cement)
    let vor = voronoi2(uv * 4.5);
    let chip = smoothstep(0.38, 0.32, vor.x);
    let c1 = vec3<f32>(0.78, 0.38, 0.30);
    let c2 = vec3<f32>(0.24, 0.46, 0.48);
    let c3 = vec3<f32>(0.84, 0.70, 0.42);
    let chipCol = select(select(c3, c2, vor.z < 0.66), c1, vor.z < 0.33);
    m.albedo = mix(vec3<f32>(0.86, 0.85, 0.81) * (0.94 + 0.10 * f2), chipCol, chip);
    m.rough = mix(0.42, 0.14, chip);
  } else if (sid == 9) {
    // 9: Carbon Fiber 2x2 Diagonal Twill (anisotropic braided carbon weave!)
    let gx = floor(uv.x * 12.0);
    let gy = floor(uv.y * 12.0);
    let fx = fract(uv.x * 12.0);
    let fy = fract(uv.y * 12.0);
    let diag = fract((gx + gy) * 0.25);
    let warp = select(0.0, 1.0, diag < 0.5);
    let strand = select(sin(fy * PI), sin(fx * PI), warp > 0.5);
    let tone = 0.06 + 0.14 * strand * (0.7 + 0.3 * warp);
    m.albedo = vec3<f32>(tone, tone * 1.02, tone * 1.06);
    m.rough = mix(0.28, 0.16, strand);
    m.metallic = 0.45;
    m.bumpN = normalize(N + vec3<f32>((warp - 0.5) * 0.22, 0.0, (strand - 0.5) * 0.22));
  } else if (sid == 10) {
    // 10: Verdigris Aged Bronze (oxidized turquoise patina pooled in crevices)
    let ox = smoothstep(0.36, 0.72, f1 + (1.0 - calcAO(p, N)) * 0.65);
    m.albedo = mix(vec3<f32>(0.45, 0.32, 0.18), vec3<f32>(0.20, 0.64, 0.55), ox);
    m.rough = mix(0.28, 0.86, ox);
    m.metallic = mix(0.94, 0.08, ox);
  } else if (sid == 11) {
    // 11: Bioluminescent Marine Coral (pulsing cyan-magenta Voronoi polyps!)
    let vor = voronoi2(uv * 4.2);
    let pulse = 0.5 + 0.5 * sin(t * 2.2 - vor.x * 6.0 + vor.z * 6.28);
    let edge = exp(-vor.y * 10.0);
    m.albedo = mix(vec3<f32>(0.16, 0.08, 0.24), vec3<f32>(0.88, 0.22, 0.54), smoothstep(0.55, 0.1, vor.x));
    m.emissive = mix(vec3<f32>(0.05, 0.85, 0.95), vec3<f32>(1.0, 0.25, 0.65), vor.z) * edge * (0.55 + 0.75 * pulse);
    m.rough = 0.38;
  } else if (sid == 12) {
    // 12: Compressed Glacial Ice Strata (layered firn blue-white ice + deep cyan SSS!)
    let st = 0.5 + 0.5 * sin(p.y * 14.0 * sc + f1 * 5.0);
    m.albedo = mix(vec3<f32>(0.14, 0.54, 0.78), vec3<f32>(0.90, 0.96, 1.0), st);
    m.emissive = vec3<f32>(0.05, 0.32, 0.48) * pow(1.0 - ndv, 2.2) * 0.65;
    m.rough = mix(0.10, 0.30, st);
  } else if (sid == 13) {
    // 13: Volumetric Aurora Nebula (swirling emerald & violet plasma inside crystal shell!)
    let q = uv * 1.4 + vec2<f32>(sin(t * 0.45), cos(t * 0.38));
    let neb = fbm2(q + vec2<f32>(fbm2(q * 1.8 - vec2<f32>(t * 0.25))));
    let aur = mix(vec3<f32>(0.08, 0.92, 0.62), vec3<f32>(0.62, 0.22, 0.98), smoothstep(0.32, 0.76, neb));
    m.albedo = vec3<f32>(0.05, 0.08, 0.14);
    m.emissive = aur * (0.45 + 1.25 * pow(neb, 1.8)) * (0.5 + 0.8 * (1.0 - ndv));
    m.rough = 0.12;
  } else if (sid == 14) {
    // 14: Board-Formed Architectural Concrete (timber grain cast + formwork seams)
    let seam = smoothstep(0.0, 0.04, fract(uv.y * 2.2)) * smoothstep(0.0, 0.04, 1.0 - fract(uv.y * 2.2));
    let grain = vnoise2(vec2<f32>(uv.x * 16.0, uv.y * 3.0));
    let tone = (0.52 + 0.22 * f1 + 0.08 * grain) * mix(0.72, 1.0, seam);
    m.albedo = vec3<f32>(tone, tone * 1.01, tone * 1.02);
    m.rough = mix(0.88, 0.68, f2);
    m.bumpN = normalize(N + vec3<f32>(0.0, (1.0 - seam) * 0.24, (grain - 0.5) * 0.12));
  } else {
    // 15: Pebbled Saddle Leather (Voronoi hide cells + oiled satin creases)
    let vor = voronoi2(uv * 5.6);
    let crease = smoothstep(0.0, 0.22, vor.y);
    let dome = clamp(1.0 - vor.x * 1.15, 0.0, 1.0);
    m.albedo = vec3<f32>(0.42, 0.22, 0.12) * (0.55 + 0.50 * crease) * (0.90 + 0.16 * dome);
    m.rough = mix(0.78, 0.34, crease);
    m.bumpN = normalize(N + vec3<f32>((dome - 0.5) * 0.26, 0.0, (crease - 0.5) * 0.22));
  }

  // User roughness bias + Toksvig Specular AA broadening
  let microVar = length(m.bumpN - N);
  m.rough = clamp(sqrt(m.rough * m.rough + microVar * microVar * 0.28) + U.studyP.w, 0.05, 0.98);
  return m;
}

// ---- Fullscreen Triangle Raymarcher ----
struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  var pts = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var o: VSOut;
  o.pos = vec4<f32>(pts[vid], 0.0, 1.0);
  o.ndc = pts[vid];
  return o;
}

@fragment fn fs_main(i: VSOut) -> @location(0) vec4<f32> {
  let yaw = U.camOrbit.x;
  let pitch = U.camOrbit.y;
  let dist = U.camOrbit.z;
  let ro = vec3<f32>(dist * cos(pitch) * sin(yaw), dist * sin(pitch), dist * cos(pitch) * cos(yaw));
  let ta = vec3<f32>(0.0, -0.05, 0.0);
  let cw = normalize(ta - ro);
  let cu = normalize(cross(cw, vec3<f32>(0.0, 1.0, 0.0)));
  let cv = cross(cu, cw);
  let sp = vec2<f32>(i.ndc.x * U.resTime.w, i.ndc.y);
  let rd = normalize(sp.x * cu + sp.y * cv + 1.85 * cw);

  // Sphere trace scene (96 max steps)
  var t = 0.0;
  var hitMat = 0.0;
  for (var k = 0; k < 96; k++) {
    let p = ro + rd * t;
    let res = mapScene(p);
    if (res.x < 0.0012) {
      hitMat = res.y;
      break;
    }
    t += res.x;
    if (t > 24.0) { break; }
  }

  // Clean dark-slate museum cyclorama gradient backdrop
  let bg = mix(vec3<f32>(0.045, 0.058, 0.082), vec3<f32>(0.11, 0.145, 0.20), clamp(i.ndc.y * 0.5 + 0.5, 0.0, 1.0));
  if (hitMat < 0.5) {
    return vec4<f32>(aces(bg), 1.0);
  }

  let p = ro + rd * t;
  let N = calcNormal(p);
  let V = -rd;
  let laz = U.camOrbit.w;
  let L = normalize(vec3<f32>(cos(laz) * 0.78, 0.86, sin(laz) * 0.78));
  let sh = softShadow(p + N * 0.015, L);
  let ao = calcAO(p, N);

  if (hitMat > 1.5) {
    // Museum cyclorama floor pedestal with crisp soft hero contact shadow & subtle radial fade
    let r2 = dot(p.xz, p.xz);
    let fade = exp(-r2 * 0.045);
    let fl = mix(bg, vec3<f32>(0.16, 0.19, 0.24) * (0.35 + 0.65 * sh) * ao, fade);
    return vec4<f32>(aces(fl), 1.0);
  }

  let viewMode = i32(round(U.debugP.z));
  if (viewMode == 1) {
    // Live SDF Lipschitz QA Heatmap (green = ideal |grad f| ~ 1.0, amber > 1.15, crimson > 1.4)
    let lip = calcLipschitz(p);
    let dev = abs(lip - 1.0);
    let hcol = mix(vec3<f32>(0.10, 0.85, 0.45), vec3<f32>(0.98, 0.22, 0.22), clamp(dev * 2.5, 0.0, 1.0));
    return vec4<f32>(hcol * (0.45 + 0.55 * max(dot(N, L), 0.0)), 1.0);
  }
  if (viewMode == 2) {
    // World Normal Diagnostic Mode
    return vec4<f32>(N * 0.5 + vec3<f32>(0.5), 1.0);
  }

  let mat = evalStudyMaterial(p, N, V);
  let BN = mat.bumpN;
  let ndl = max(dot(BN, L), 0.0);
  let rimL = normalize(vec3<f32>(-L.x, 0.45, -L.z));
  let rimNdl = max(dot(BN, rimL), 0.0);
  let F0 = mix(vec3<f32>(0.04), mat.albedo, mat.metallic);
  let kD = (vec3<f32>(1.0) - F0) * (1.0 - mat.metallic);

  let envRefl = studioEnv(reflect(-V, BN));
  let envDiff = studioEnv(BN) * 0.34;
  let fres = F0 + (max(vec3<f32>(1.0 - mat.rough), F0) - F0) * pow(1.0 - max(dot(BN, V), 0.0), 4.0);

  let keyCol = vec3<f32>(1.35, 1.28, 1.18) * ndl * (0.20 + 0.80 * sh);
  let rimCol = vec3<f32>(0.36, 0.56, 0.86) * rimNdl * 0.55;
  let spec = ggxSpec(BN, V, L, mat.rough, F0) * vec3<f32>(1.45, 1.38, 1.28) * ndl * (0.25 + 0.75 * sh);

  let hdr = (kD * mat.albedo * (keyCol + rimCol + envDiff) + spec + fres * envRefl * (1.0 - mat.rough * 0.75)) * ao + mat.emissive;
  return vec4<f32>(aces(hdr), 1.0);
}
`;

export const STUDIES_CATALOG = [
  { id: 0,  slug: "thinfilm_iridescent",   title: "Thin-Film Iridescence",    cat: "optics",       desc: "Airy spectral thin-film phase interference shifting smoothly with view angle." },
  { id: 1,  slug: "damascus_steel",        title: "Damascus Folded Steel",    cat: "metals",       desc: "Warped forged carbide banding with brushed anisotropic steel reflectance." },
  { id: 2,  slug: "precious_opal",         title: "Precious Fire Opal",       cat: "minerals",     desc: "View-dependent Voronoi diffraction domains flashing vivid RGB play-of-color." },
  { id: 3,  slug: "celadon_crackle",       title: "Song Celadon Crackle",     cat: "ceramics",     desc: "Jade-green glossy ceramic glaze with dark Voronoi thermal crazing fissures." },
  { id: 4,  slug: "dendritic_frost",       title: "Dendritic Ice Frost",      cat: "ice",          desc: "Branching crystalline frost dendrites with sunlit specular micro-glints." },
  { id: 5,  slug: "woven_brocade",         title: "Woven Gold Brocade",       cat: "textiles",     desc: "Interlaced royal crimson silk & metallic gold warp/weft damask cloth." },
  { id: 6,  slug: "hammered_copper",       title: "Hammered Patina Copper",   cat: "metals",       desc: "Planished Voronoi hammer facets with oxidized turquoise patina in creases." },
  { id: 7,  slug: "end_grain_oak",         title: "End-Grain Oak Timber",     cat: "wood",         desc: "Concentric annual growth rings, medullary rays & satin hardwood sheen." },
  { id: 8,  slug: "terrazzo_marble",       title: "Terrazzo Marble Chips",    cat: "construction", desc: "Angular colored mineral chips set into honed architectural cement." },
  { id: 9,  slug: "carbon_twill",          title: "Carbon Fiber 2×2 Twill",   cat: "metals",       desc: "Diagonal braided carbon-fiber weave with directional sheen contrast." },
  { id: 10, slug: "verdigris_bronze",      title: "Verdigris Aged Bronze",    cat: "wear",         desc: "AO-driven emerald copper oxidation pooled inside sculpted SDF crevices." },
  { id: 11, slug: "bioluminescent_coral",  title: "Bioluminescent Coral",     cat: "fungi_marine", desc: "Pulsing cyan & magenta Voronoi reef polyps with glowing cell margins." },
  { id: 12, slug: "glacial_strata",        title: "Compressed Glacial Ice",   cat: "ice",          desc: "Layered firn snow & deep cyan subsurface glacial ice strata." },
  { id: 13, slug: "aurora_nebula",         title: "Volumetric Aurora Nebula", cat: "volumes",      desc: "Swirling domain-warped emerald & violet plasma radiance inside crystal." },
  { id: 14, slug: "board_formed_concrete", title: "Board-Formed Concrete",    cat: "construction", desc: "Architectural cast concrete with horizontal formwork seams & wood grain." },
  { id: 15, slug: "pebbled_leather",       title: "Pebbled Saddle Leather",   cat: "materials",    desc: "Voronoi cellular leather hide domes with warm oiled satin creases." },
];

export class FlintStudiesRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.backend = "none";
    this.studyId = 0;
    this.shapeId = 1; // Twisted Torus Knot default (shows off iridescence & AO!)
    this.scale = 1.6;
    this.roughBias = 0.0;
    this.bumpAmt = 0.25;
    this.filmAmt = 0.65;
    this.viewMode = 0; // 0=PBR, 1=Lipschitz QA, 2=Normals
    this.yaw = 0.55;
    this.pitch = 0.28;
    this.dist = 3.55;
    this.lightAz = 0.72;
    this.autoRotate = true;
  }

  async init() {
    if (!navigator.gpu) return false;
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return false;
    this.device = await adapter.requestDevice();
    this.device.addEventListener("uncapturederror", (e) => {
      console.error("[FlintStudies WebGPU Error]", e.error ? e.error.message : e);
    });
    this.context = this.canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device: this.device, format: this.format, alphaMode: "opaque" });

    const mod = this.device.createShaderModule({ code: WGSL_STUDIES });
    if (mod.getCompilationInfo) {
      const info = await mod.getCompilationInfo();
      for (const m of info.messages) {
        if (m.type === "error") console.error(`[WGSL line ${m.lineNum}:${m.linePos}] ${m.message}`);
      }
    }
    this.uniformBuf = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const bgl = this.device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    this.bindGroup = this.device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: this.uniformBuf } }] });
    this.pipe = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: { module: mod, entryPoint: "vs_main" },
      fragment: { module: mod, entryPoint: "fs_main", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
    });
    this.backend = "WebGPU Raymarched SDF · 16 Studies";
    return true;
  }

  render(timeSec) {
    if (!this.device) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w; this.canvas.height = h;
    }
    if (this.autoRotate) this.yaw += 0.0045;

    const u = new Float32Array([
      w, h, timeSec, w / h,
      this.yaw, this.pitch, this.dist, this.lightAz,
      this.studyId, this.shapeId, this.scale, this.roughBias,
      this.bumpAmt, this.filmAmt, this.viewMode, 0,
    ]);
    this.device.queue.writeBuffer(this.uniformBuf, 0, u);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0.04, g: 0.05, b: 0.08, a: 1 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(3);
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}

export function getWgslSource() { return WGSL_STUDIES; }
