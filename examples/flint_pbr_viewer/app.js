/* ==========================================================================
 * Flint PBR Viewer — 4-Pass HDR WebGPU Renderer & Studio UI Controller
 * ==========================================================================
 * Architecture:
 *   Compute 0A : 128x128 rgba16float Multi-Scatter GGX + Charlie DFG LUT
 *   Compute 0B : 256x128x5 rgba16float Studio HDR Environment + GGX Prefilter
 *   Pass 1     : 1024x1024 depth32float Directional Shadow Map (vs_shadow)
 *   Pass 2     : Full-Res rgba16float HDR + depth32float Main Scene
 *                (Studio Sky + Shadow-Catching Cyclorama Floor + Multi-Part Filament PBR)
 *   Pass 3     : Half-Res rgba16float Karis Prefilter + Separable 9-Tap Gaussian Bloom
 *   Pass 4     : Physical 12-Tap Golden-Angle DOF + Bloom Composite + ACES/AgX + sRGB
 *
 * Synced 100% to window.FlintShaders (shaders.js) and window.FlintGeo (geometry.js).
 * Zero external dependencies.
 * ========================================================================== */
(function () {
  'use strict';

  const Geo = window.FlintGeo;
  const Shaders = window.FlintShaders;

  // --------------------------------------------------------------------------
  // Constants & Uniform Byte Sizes (verified against FlintShaders.LAYOUTS)
  // --------------------------------------------------------------------------
  const DFG_SIZE = 128;
  const IBL_WIDTH = 256;
  const IBL_HEIGHT = 128;
  const IBL_LAYERS = 5;
  const SHADOW_SIZE = 1024;
  const FLOOR_Y = -0.85;
  const CAM_NEAR = 0.08;
  const CAM_FAR = 60.0;
  const CAM_FOV_Y = (38 * Math.PI) / 180;

  const IBL_BAKE_UNIFORMS_BYTES = 16;
  const FRAME_UNIFORMS_BYTES = 256;
  const STUDIO_UNIFORMS_BYTES = 256;
  const MAT_UNIFORMS_BYTES = 80;
  const BLOOM_UNIFORMS_BYTES = 16;
  const POST_UNIFORMS_BYTES = 32;

  // 4 Studio IBL Lighting Rigs (key directional light synced to procedural HDR IBL)
  const IBL_RIGS = [
    {
      id: 0,
      name: 'Jewelry Lightbox',
      lightDir: [-0.55, 0.78, 0.30],
      lightColor: [1.0, 0.96, 0.91],
      lightIntensity: 2.8,
      showEnvBg: 0.35,
    },
    {
      id: 1,
      name: 'Golden Sunset',
      lightDir: [0.72, 0.34, 0.60],
      lightColor: [1.0, 0.66, 0.36],
      lightIntensity: 3.4,
      showEnvBg: 0.85,
    },
    {
      id: 2,
      name: 'Showroom',
      lightDir: [0.35, 0.88, 0.32],
      lightColor: [0.97, 0.98, 1.0],
      lightIntensity: 2.5,
      showEnvBg: 0.65,
    },
    {
      id: 3,
      name: 'Neon Cyber',
      lightDir: [-0.62, 0.62, 0.48],
      lightColor: [0.42, 0.88, 1.0],
      lightIntensity: 2.9,
      showEnvBg: 0.55,
    },
  ];

  // 6 Instant Filament Material Swatches (linear RGB base colors)
  const MATERIAL_SWATCHES = {
    gold: {
      name: '24K Polished Gold',
      baseColor: [1.0, 0.78, 0.34],
      metallic: 1.0,
      roughness: 0.08,
      clearcoat: 0.25,
      clearcoatRoughness: 0.04,
      transmission: 0.0,
      ior: 1.5,
      dispersion: 0.0,
      anisotropy: 0.15,
      sheen: 0.0,
      sheenColor: [1.0, 0.9, 0.6],
      sheenRoughness: 0.35,
      subsurface: 0.0,
      subsurfaceColor: [1.0, 0.78, 0.34],
    },
    carpaint: {
      name: 'Crimson Metallic Car Paint',
      baseColor: [0.76, 0.045, 0.09],
      metallic: 0.84,
      roughness: 0.24,
      clearcoat: 1.0,
      clearcoatRoughness: 0.04,
      transmission: 0.0,
      ior: 1.52,
      dispersion: 0.0,
      anisotropy: 0.0,
      sheen: 0.0,
      sheenColor: [1.0, 0.3, 0.3],
      sheenRoughness: 0.4,
      subsurface: 0.0,
      subsurfaceColor: [0.8, 0.1, 0.12],
    },
    diamond: {
      name: 'Brilliant Cut Diamond',
      baseColor: [0.98, 0.99, 1.0],
      metallic: 0.0,
      roughness: 0.04,
      clearcoat: 0.35,
      clearcoatRoughness: 0.04,
      transmission: 0.97,
      ior: 2.42,
      dispersion: 0.92,
      anisotropy: 0.0,
      sheen: 0.0,
      sheenColor: [1.0, 1.0, 1.0],
      sheenRoughness: 0.3,
      subsurface: 0.0,
      subsurfaceColor: [0.9, 0.96, 1.0],
    },
    brushed_ti: {
      name: 'Brushed Titanium',
      baseColor: [0.74, 0.77, 0.81],
      metallic: 1.0,
      roughness: 0.28,
      clearcoat: 0.1,
      clearcoatRoughness: 0.08,
      transmission: 0.0,
      ior: 1.5,
      dispersion: 0.0,
      anisotropy: 0.9,
      sheen: 0.0,
      sheenColor: [0.9, 0.92, 0.95],
      sheenRoughness: 0.4,
      subsurface: 0.0,
      subsurfaceColor: [0.7, 0.74, 0.8],
    },
    velvet: {
      name: 'Royal Plum Velvet',
      baseColor: [0.24, 0.05, 0.26],
      metallic: 0.0,
      roughness: 0.84,
      clearcoat: 0.0,
      clearcoatRoughness: 0.1,
      transmission: 0.0,
      ior: 1.44,
      dispersion: 0.0,
      anisotropy: 0.0,
      sheen: 1.0,
      sheenColor: [0.86, 0.56, 0.95],
      sheenRoughness: 0.36,
      subsurface: 0.18,
      subsurfaceColor: [0.48, 0.12, 0.44],
    },
    jade_sss: {
      name: 'Imperial Jade SSS',
      baseColor: [0.09, 0.44, 0.31],
      metallic: 0.0,
      roughness: 0.18,
      clearcoat: 0.65,
      clearcoatRoughness: 0.06,
      transmission: 0.18,
      ior: 1.66,
      dispersion: 0.08,
      anisotropy: 0.0,
      sheen: 0.0,
      sheenColor: [0.5, 0.9, 0.7],
      sheenRoughness: 0.4,
      subsurface: 0.88,
      subsurfaceColor: [0.22, 0.92, 0.58],
    },
  };

  // --------------------------------------------------------------------------
  // Column-Major 4x4 Matrix Math (WebGPU clip-space Z in [0, 1])
  // --------------------------------------------------------------------------
  function mat4Identity(out) {
    const m = out || new Float32Array(16);
    m.fill(0);
    m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
    return m;
  }

  function mat4Multiply(a, b, out) {
    const m = out || new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      const b0 = b[col * 4];
      const b1 = b[col * 4 + 1];
      const b2 = b[col * 4 + 2];
      const b3 = b[col * 4 + 3];
      m[col * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
      m[col * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
      m[col * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
      m[col * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
    }
    return m;
  }

  function mat4RotationY(rad, out) {
    const m = mat4Identity(out);
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    m[0] = c;
    m[2] = -s;
    m[8] = s;
    m[10] = c;
    return m;
  }

  function mat4LookAt(eye, target, up, out) {
    const m = out || new Float32Array(16);
    let zx = eye[0] - target[0];
    let zy = eye[1] - target[1];
    let zz = eye[2] - target[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    zx /= len; zy /= len; zz /= len;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz);
    if (len < 1e-6) {
      xx = 1; xy = 0; xz = 0;
    } else {
      xx /= len; xy /= len; xz /= len;
    }

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    m[0] = xx; m[1] = yx; m[2] = zx; m[3] = 0;
    m[4] = xy; m[5] = yy; m[6] = zy; m[7] = 0;
    m[8] = xz; m[9] = yz; m[10] = zz; m[11] = 0;
    m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    m[15] = 1;
    return m;
  }

  function mat4PerspectiveWebGPU(fovY, aspect, near, far, out) {
    const m = out || new Float32Array(16);
    m.fill(0);
    const f = 1.0 / Math.tan(fovY * 0.5);
    const invNf = 1.0 / (near - far);
    m[0] = f / Math.max(aspect, 1e-4);
    m[5] = f;
    m[10] = far * invNf;
    m[11] = -1.0;
    m[14] = near * far * invNf;
    return m;
  }

  function mat4OrthoWebGPU(left, right, bottom, top, near, far, out) {
    const m = out || new Float32Array(16);
    m.fill(0);
    const rl = 1.0 / (right - left);
    const tb = 1.0 / (top - bottom);
    const nf = 1.0 / (near - far);
    m[0] = 2.0 * rl;
    m[5] = 2.0 * tb;
    m[10] = nf;
    m[12] = -(right + left) * rl;
    m[13] = -(top + bottom) * tb;
    m[14] = near * nf;
    m[15] = 1.0;
    return m;
  }

  function mat4Invert(a, out) {
    const m = out || new Float32Array(16);
    const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
    const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
    const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
    const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

    const b00 = a00 * a11 - a01 * a10;
    const b01 = a00 * a12 - a02 * a10;
    const b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11;
    const b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30;
    const b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31;
    const b10 = a21 * a33 - a23 * a31;
    const b11 = a22 * a33 - a23 * a32;

    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (Math.abs(det) < 1e-12) return mat4Identity(m);
    det = 1.0 / det;

    m[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
    m[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    m[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
    m[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    m[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
    m[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    m[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
    m[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    m[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
    m[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    m[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
    m[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    m[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
    m[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    m[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
    m[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return m;
  }

  function rotateVec3Y(v, rad) {
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    return [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c];
  }

  function normalize3(v) {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  }

  // --------------------------------------------------------------------------
  // Color Space Helpers (Linear <-> sRGB Hex for UI Color Picker)
  // --------------------------------------------------------------------------
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function linearToSrgbCh(c) {
    const v = clamp(c, 0, 1);
    return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1.0 / 2.4) - 0.055;
  }

  function srgbToLinearCh(c) {
    const v = clamp(c, 0, 1);
    return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
  }

  function linearRgbToHex(rgb) {
    const r = Math.round(linearToSrgbCh(rgb[0]) * 255);
    const g = Math.round(linearToSrgbCh(rgb[1]) * 255);
    const b = Math.round(linearToSrgbCh(rgb[2]) * 255);
    return '#' + [r, g, b].map((x) => x.toString(16).padStart(2, '0')).join('').toUpperCase();
  }

  function hexToLinearRgb(hex) {
    const clean = hex.replace('#', '');
    const r = parseInt(clean.slice(0, 2), 16) / 255;
    const g = parseInt(clean.slice(2, 4), 16) / 255;
    const b = parseInt(clean.slice(4, 6), 16) / 255;
    return [srgbToLinearCh(r), srgbToLinearCh(g), srgbToLinearCh(b)];
  }

  function cloneMaterial(preset) {
    const p = preset || {};
    const bc = p.baseColor || [0.85, 0.85, 0.88];
    const sc = p.sheenColor || [1.0, 1.0, 1.0];
    const sssCol = p.subsurfaceColor || [
      clamp(bc[0] * 1.15 + 0.08, 0, 1),
      clamp(bc[1] * 1.15 + 0.08, 0, 1),
      clamp(bc[2] * 1.15 + 0.08, 0, 1),
    ];
    return {
      name: p.name || 'Material',
      baseColor: [bc[0], bc[1], bc[2]],
      opacity: p.alpha !== undefined ? p.alpha : 1.0,
      metallic: p.metallic !== undefined ? p.metallic : 0.0,
      roughness: p.roughness !== undefined ? p.roughness : 0.25,
      clearcoat: p.clearcoat !== undefined ? p.clearcoat : 0.0,
      clearcoatRoughness: p.clearcoatRoughness !== undefined ? p.clearcoatRoughness : 0.06,
      transmission: p.transmission !== undefined ? p.transmission : 0.0,
      ior: p.ior !== undefined ? p.ior : 1.5,
      dispersion: p.dispersion !== undefined ? p.dispersion : 0.0,
      anisotropy: p.anisotropy !== undefined ? p.anisotropy : 0.0,
      sheen: p.sheen !== undefined ? p.sheen : 0.0,
      sheenColor: [sc[0], sc[1], sc[2]],
      sheenRoughness: p.sheenRoughness !== undefined ? p.sheenRoughness : 0.38,
      subsurface: p.subsurface !== undefined ? p.subsurface : 0.0,
      subsurfaceColor: [sssCol[0], sssCol[1], sssCol[2]],
    };
  }

  // --------------------------------------------------------------------------
  // DOM Element References (verified 100% against index.html)
  // --------------------------------------------------------------------------
  const dom = {
    canvas: document.getElementById('gpuCanvas'),
    tintStatusPill: document.getElementById('tintStatusPill'),
    tintStatusText: document.getElementById('tintStatusText'),
    modelSelect: document.getElementById('modelSelect'),
    glbFileInput: document.getElementById('glbFileInput'),
    btnLoadGlb: document.getElementById('btnLoadGlb'),
    btnExportGlb: document.getElementById('btnExportGlb'),
    btnSnapshot: document.getElementById('btnSnapshot'),
    btnTurntable: document.getElementById('btnTurntable'),
    btnResetView: document.getElementById('btnResetView'),
    btnToggleSidebar: document.getElementById('btnToggleSidebar'),
    sidebar: document.getElementById('sidebar'),
    hudModelTitle: document.getElementById('hudModelTitle'),
    hudModelSubtitle: document.getElementById('hudModelSubtitle'),
    telemetryBar: document.getElementById('telemetryBar'),
    statFps: document.getElementById('statFps'),
    statTris: document.getElementById('statTris'),
    statParts: document.getElementById('statParts'),
    statPipeline: document.getElementById('statPipeline'),
    statTimings: document.getElementById('statTimings'),
    gpuFallback: document.getElementById('gpuFallback'),
    fallbackTitle: document.getElementById('fallbackTitle'),
    fallbackMessage: document.getElementById('fallbackMessage'),
    iblPresets: document.getElementById('iblPresets'),
    sliderIblIntensity: document.getElementById('sliderIblIntensity'),
    valIblIntensity: document.getElementById('valIblIntensity'),
    sliderIblRotation: document.getElementById('sliderIblRotation'),
    valIblRotation: document.getElementById('valIblRotation'),
    btnResetMaterial: document.getElementById('btnResetMaterial'),
    partSelect: document.getElementById('partSelect'),
    materialSwatches: document.getElementById('materialSwatches'),
    inputBaseColor: document.getElementById('inputBaseColor'),
    valBaseColor: document.getElementById('valBaseColor'),
    sliderMetallic: document.getElementById('sliderMetallic'),
    valMetallic: document.getElementById('valMetallic'),
    sliderRoughness: document.getElementById('sliderRoughness'),
    valRoughness: document.getElementById('valRoughness'),
    sliderClearcoat: document.getElementById('sliderClearcoat'),
    valClearcoat: document.getElementById('valClearcoat'),
    sliderTransmission: document.getElementById('sliderTransmission'),
    valTransmission: document.getElementById('valTransmission'),
    sliderIor: document.getElementById('sliderIor'),
    valIor: document.getElementById('valIor'),
    sliderDispersion: document.getElementById('sliderDispersion'),
    valDispersion: document.getElementById('valDispersion'),
    sliderAnisotropy: document.getElementById('sliderAnisotropy'),
    valAnisotropy: document.getElementById('valAnisotropy'),
    sliderSheen: document.getElementById('sliderSheen'),
    valSheen: document.getElementById('valSheen'),
    sliderSubsurface: document.getElementById('sliderSubsurface'),
    valSubsurface: document.getElementById('valSubsurface'),
    sliderExposure: document.getElementById('sliderExposure'),
    valExposure: document.getElementById('valExposure'),
    sliderBloom: document.getElementById('sliderBloom'),
    valBloom: document.getElementById('valBloom'),
    sliderDofAperture: document.getElementById('sliderDofAperture'),
    valDofAperture: document.getElementById('valDofAperture'),
    sliderFocusDist: document.getElementById('sliderFocusDist'),
    valFocusDist: document.getElementById('valFocusDist'),
    tonemapPills: document.getElementById('tonemapPills'),
    debugViewSelect: document.getElementById('debugViewSelect'),
    dropOverlay: document.getElementById('dropOverlay'),
    toast: document.getElementById('toast'),
  };

  // --------------------------------------------------------------------------
  // Application State
  // --------------------------------------------------------------------------
  const state = {
    modelId: 'ring',
    activeModel: null,
    partMaterials: [],          // Live per-part material objects
    overrideAllMaterial: null,  // When partSelect === 'all'
    materialTarget: 'default',  // 'default' | 'all' | 'part:<idx>'
    activeSwatch: null,

    // IBL & Lighting
    iblRig: 0,
    iblIntensity: 1.15,
    iblRotationDeg: 25,
    needsIblBake: true,

    // Post-processing & Debug
    exposure: 1.05,
    bloomStrength: 0.28,
    dofAperture: 0.08,
    focusDist: 3.2,
    tonemapMode: 0, // 0 = ACES, 1 = AgX
    debugMode: 0,   // 0..4

    // Camera Orbit + Turntable
    turntable: true,
    turntableAngle: 0.35,
    camYaw: 0.42,
    camPitch: 0.26,
    camDist: 3.2,
    camTarget: [0.0, -0.08, 0.0],
    targetYaw: 0.42,
    targetPitch: 0.26,
    targetDist: 3.2,
    targetCenter: [0.0, -0.08, 0.0],
    defaultCenterY: -0.08,
    defaultDist: 3.2,

    // Runtime diagnostics
    tintErrors: 0,
    pendingSnapshot: false,
    fpsFrames: 0,
    fpsLastTime: performance.now(),
    lastFrameTime: performance.now(),
    elapsedTime: 0,
    cpuFrameMs: 0,
    gpuPassMs: { shadow: 0, pbr: 0, bloom: 0, post: 0, valid: false },
  };

  // --------------------------------------------------------------------------
  // WebGPU Context & Resource Container
  // --------------------------------------------------------------------------
  const gpu = {
    adapter: null,
    device: null,
    context: null,
    presentationFormat: 'bgra8unorm',
    supportsTimestamp: false,

    // Pipelines & Bind Group Layouts
    dfgPipeline: null,
    iblBakePipeline: null,
    shadowPipeline: null,
    skyPipeline: null,
    floorPipeline: null,
    pbrOpaquePipeline: null,
    pbrBlendPipeline: null,
    bloomPrefilterPipeline: null,
    bloomBlurPipeline: null,
    postPipeline: null,

    shadowBindGroupLayout: null,
    studioBindGroupLayout: null,
    pbrBindGroupLayout: null,
    bloomBindGroupLayout: null,
    postBindGroupLayout: null,

    // Static / Persistent GPU Resources
    dfgTex: null,
    dfgView: null,
    iblTex: null,
    iblStorageView: null,
    iblSampleView: null,
    iblBakeUniformBuf: null,
    iblBakeBindGroup: null,
    shadowTex: null,
    shadowView: null,
    whiteFallbackTex: null,
    whiteFallbackView: null,
    envSampler: null,
    linearClampSampler: null,
    shadowSampler: null,

    // Frame / Pass Uniform Buffers
    studioUniformBuf: null,
    studioBindGroup: null,
    bloomPreUniformBuf: null,
    bloomHUniformBuf: null,
    bloomVUniformBuf: null,
    postUniformBuf: null,

    // Viewport-Sized Render Targets & Bind Groups
    width: 0,
    height: 0,
    bloomWidth: 0,
    bloomHeight: 0,
    hdrTex: null,
    hdrView: null,
    depthTex: null,
    depthView: null,
    bloomTexA: null,
    bloomViewA: null,
    bloomTexB: null,
    bloomViewB: null,
    bloomPreBindGroup: null,
    bloomHBindGroup: null,
    bloomVBindGroup: null,
    postBindGroup: null,

    // Timestamp Query Resources
    timestampQuerySet: null,
    timestampResolveBuf: null,
    timestampReadBuf: null,
    timestampPending: false,

    // Active Model GPU Parts
    parts: [],
  };

  // Scratch typed arrays to avoid per-frame GC allocations
  const scratch = {
    matModel: new Float32Array(16),
    matView: new Float32Array(16),
    matProj: new Float32Array(16),
    matViewProj: new Float32Array(16),
    matInvViewProj: new Float32Array(16),
    matMvp: new Float32Array(16),
    matLightView: new Float32Array(16),
    matLightProj: new Float32Array(16),
    matLightVp: new Float32Array(16),
    studioData: new Float32Array(STUDIO_UNIFORMS_BYTES / 4),
    frameData: new Float32Array(FRAME_UNIFORMS_BYTES / 4),
    matData: new Float32Array(MAT_UNIFORMS_BYTES / 4),
    bloomData: new Float32Array(BLOOM_UNIFORMS_BYTES / 4),
    postData: new Float32Array(POST_UNIFORMS_BYTES / 4),
  };

  // --------------------------------------------------------------------------
  // UI Toast & Status Helpers
  // --------------------------------------------------------------------------
  let toastTimer = null;
  function showToast(msg) {
    dom.toast.textContent = msg;
    dom.toast.classList.add('visible');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      dom.toast.classList.remove('visible');
    }, 2400);
  }

  function showFallback(title, htmlMessage) {
    dom.fallbackTitle.textContent = title;
    dom.fallbackMessage.innerHTML = htmlMessage;
    dom.gpuFallback.classList.add('visible');
    setTintStatus('WebGPU Unavailable', 'err');
  }

  function setTintStatus(text, kind) {
    dom.tintStatusText.textContent = text;
    dom.tintStatusPill.classList.remove('warn', 'err');
    if (kind === 'warn') dom.tintStatusPill.classList.add('warn');
    if (kind === 'err') dom.tintStatusPill.classList.add('err');
  }

  // --------------------------------------------------------------------------
  // Shader Compilation with Strict Tint Error Verification
  // --------------------------------------------------------------------------
  async function compileShaderModule(label, code) {
    const mod = gpu.device.createShaderModule({ label, code });
    if (typeof mod.getCompilationInfo === 'function') {
      const info = await mod.getCompilationInfo();
      for (const msg of info.messages) {
        if (msg.type === 'error') {
          state.tintErrors++;
          console.error(`[Tint WGSL Error] ${label}:${msg.lineNum}:${msg.linePos} — ${msg.message}`);
        } else if (msg.type === 'warning') {
          console.warn(`[Tint WGSL Warning] ${label}:${msg.lineNum}:${msg.linePos} — ${msg.message}`);
        }
      }
    }
    return mod;
  }

  // --------------------------------------------------------------------------
  // WebGPU Initialization & Pipeline Creation
  // --------------------------------------------------------------------------
  async function initWebGPU() {
    if (!navigator.gpu) {
      showFallback(
        'WebGPU Not Supported',
        'This browser does not expose <code>navigator.gpu</code>. Please open Flint PBR Viewer in Chrome 113+, Edge 113+, Safari 18+, or Firefox Nightly with WebGPU enabled.'
      );
      return false;
    }

    if (!Geo || !Shaders) {
      showFallback('Missing Viewer Modules', 'Failed to load <code>geometry.js</code> or <code>shaders.js</code>.');
      return false;
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      showFallback('No WebGPU Adapter', 'Could not acquire a hardware WebGPU GPUAdapter on this system.');
      return false;
    }
    gpu.adapter = adapter;

    const requiredFeatures = [];
    if (adapter.features.has('timestamp-query')) {
      requiredFeatures.push('timestamp-query');
      gpu.supportsTimestamp = true;
    }

    const device = await adapter.requestDevice({ requiredFeatures });
    gpu.device = device;

    device.addEventListener('uncapturederror', (ev) => {
      state.tintErrors++;
      console.error('[WebGPU Uncaptured Error]', ev.error && ev.error.message ? ev.error.message : ev.error);
      setTintStatus(`WebGPU Tint: ${state.tintErrors} Error${state.tintErrors === 1 ? '' : 's'}`, 'err');
    });

    device.lost.then((info) => {
      if (info.reason !== 'destroyed') {
        showFallback('WebGPU Device Lost', `GPU device was lost (${info.reason}): ${info.message || 'unknown reason'}. Reload to recover.`);
      }
    });

    const context = dom.canvas.getContext('webgpu');
    if (!context) {
      showFallback('WebGPU Canvas Context Error', 'Failed to obtain a <code>webgpu</code> canvas context.');
      return false;
    }
    gpu.context = context;
    gpu.presentationFormat = navigator.gpu.getPreferredCanvasFormat();

    // Compile all 7 production Tint-strict WGSL shaders
    device.pushErrorScope('validation');

    const [
      dfgMod,
      iblMod,
      shadowMod,
      studioMod,
      pbrMod,
      bloomMod,
      postMod,
    ] = await Promise.all([
      compileShaderModule('DFG_LUT_COMPUTE', Shaders.DFG_LUT_COMPUTE_WGSL),
      compileShaderModule('IBL_BAKE_COMPUTE', Shaders.IBL_BAKE_COMPUTE_WGSL),
      compileShaderModule('SHADOW_DEPTH', Shaders.SHADOW_DEPTH_WGSL),
      compileShaderModule('STUDIO_FLOOR_AND_SKY', Shaders.STUDIO_FLOOR_AND_SKY_WGSL),
      compileShaderModule('FILAMENT_PBR', Shaders.FILAMENT_PBR_WGSL),
      compileShaderModule('BLOOM_PREFILTER_AND_BLUR', Shaders.BLOOM_PREFILTER_AND_BLUR_WGSL),
      compileShaderModule('POST_DOF_TONEMAP', Shaders.POST_DOF_TONEMAP_WGSL),
    ]);

    createStaticResources();
    createPipelines(dfgMod, iblMod, shadowMod, studioMod, pbrMod, bloomMod, postMod);
    createTimestampResources();

    // Bake 128x128 DFG LUT once on startup
    dispatchDfgLut();

    const validationErr = await device.popErrorScope();
    if (validationErr) {
      state.tintErrors++;
      console.error('[WebGPU Validation Error]', validationErr.message);
    }

    if (state.tintErrors === 0) {
      setTintStatus('WebGPU Tint: 0 Errors', 'ok');
    } else {
      setTintStatus(`WebGPU Tint: ${state.tintErrors} Errors`, 'err');
    }

    return true;
  }

  function createStaticResources() {
    const device = gpu.device;

    // Samplers
    gpu.envSampler = device.createSampler({
      label: 'EnvEquirectSampler',
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
    });

    gpu.linearClampSampler = device.createSampler({
      label: 'LinearClampSampler',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
    });

    gpu.shadowSampler = device.createSampler({
      label: 'ShadowComparisonSampler',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
      compare: 'less-equal',
    });

    // 128x128 rgba16float Multi-Scatter GGX + Charlie DFG LUT
    gpu.dfgTex = device.createTexture({
      label: 'DFG_LUT_128x128',
      size: [DFG_SIZE, DFG_SIZE, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    gpu.dfgView = gpu.dfgTex.createView({ dimension: '2d' });

    // 256x128x5 rgba16float Studio HDR IBL Texture Array
    gpu.iblTex = device.createTexture({
      label: 'Studio_IBL_256x128x5',
      size: [IBL_WIDTH, IBL_HEIGHT, IBL_LAYERS],
      format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    gpu.iblStorageView = gpu.iblTex.createView({
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: IBL_LAYERS,
    });
    gpu.iblSampleView = gpu.iblTex.createView({
      dimension: '2d-array',
      baseArrayLayer: 0,
      arrayLayerCount: IBL_LAYERS,
    });

    // 1024x1024 depth32float Directional Shadow Map
    gpu.shadowTex = device.createTexture({
      label: 'ShadowMap_1024',
      size: [SHADOW_SIZE, SHADOW_SIZE, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    gpu.shadowView = gpu.shadowTex.createView({ dimension: '2d' });

    // 1x1 White sRGB Fallback Albedo Texture (for parts without embedded GLB textures)
    gpu.whiteFallbackTex = device.createTexture({
      label: 'WhiteFallbackAlbedo',
      size: [1, 1, 1],
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: gpu.whiteFallbackTex },
      new Uint8Array([255, 255, 255, 255]),
      { bytesPerRow: 4 },
      [1, 1, 1]
    );
    gpu.whiteFallbackView = gpu.whiteFallbackTex.createView({ dimension: '2d' });

    // Persistent Uniform Buffers
    gpu.iblBakeUniformBuf = device.createBuffer({
      label: 'IblBakeUniforms',
      size: IBL_BAKE_UNIFORMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    gpu.studioUniformBuf = device.createBuffer({
      label: 'StudioUniforms',
      size: STUDIO_UNIFORMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    gpu.bloomPreUniformBuf = device.createBuffer({
      label: 'BloomPrefilterUniforms',
      size: BLOOM_UNIFORMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    gpu.bloomHUniformBuf = device.createBuffer({
      label: 'BloomBlurHUniforms',
      size: BLOOM_UNIFORMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    gpu.bloomVUniformBuf = device.createBuffer({
      label: 'BloomBlurVUniforms',
      size: BLOOM_UNIFORMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    gpu.postUniformBuf = device.createBuffer({
      label: 'PostUniforms',
      size: POST_UNIFORMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  function createPipelines(dfgMod, iblMod, shadowMod, studioMod, pbrMod, bloomMod, postMod) {
    const device = gpu.device;

    // --- 0A. DFG LUT Compute Pipeline ---
    const dfgBgl = device.createBindGroupLayout({
      label: 'DFG_BGL',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d' },
        },
      ],
    });
    gpu.dfgPipeline = device.createComputePipeline({
      label: 'DFG_ComputePipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [dfgBgl] }),
      compute: { module: dfgMod, entryPoint: 'cs_dfg_lut' },
    });

    // --- 0B. IBL Bake Compute Pipeline ---
    const iblBgl = device.createBindGroupLayout({
      label: 'IBL_Bake_BGL',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', minBindingSize: IBL_BAKE_UNIFORMS_BYTES },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '2d-array' },
        },
      ],
    });
    gpu.iblBakePipeline = device.createComputePipeline({
      label: 'IBL_Bake_ComputePipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [iblBgl] }),
      compute: { module: iblMod, entryPoint: 'cs_ibl_bake' },
    });
    gpu.iblBakeBindGroup = device.createBindGroup({
      label: 'IBL_Bake_BG',
      layout: iblBgl,
      entries: [
        { binding: 0, resource: { buffer: gpu.iblBakeUniformBuf } },
        { binding: 1, resource: gpu.iblStorageView },
      ],
    });

    // --- 1. Shadow Depth Pipeline (vertex-only) ---
    gpu.shadowBindGroupLayout = device.createBindGroupLayout({
      label: 'Shadow_BGL',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: 'uniform', minBindingSize: 192 },
        },
      ],
    });
    gpu.shadowPipeline = device.createRenderPipeline({
      label: 'ShadowDepthPipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [gpu.shadowBindGroupLayout] }),
      vertex: {
        module: shadowMod,
        entryPoint: 'vs_shadow',
        buffers: [
          {
            arrayStride: 48,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
          },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 2.0,
      },
    });

    // --- 2A & 2B. Studio Sky + Shadow-Catching Floor Pipelines ---
    gpu.studioBindGroupLayout = device.createBindGroupLayout({
      label: 'Studio_BGL',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: STUDIO_UNIFORMS_BYTES },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d-array' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'depth', viewDimension: '2d' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'comparison' },
        },
      ],
    });
    const studioLayout = device.createPipelineLayout({
      bindGroupLayouts: [gpu.studioBindGroupLayout],
    });

    gpu.skyPipeline = device.createRenderPipeline({
      label: 'StudioSkyPipeline',
      layout: studioLayout,
      vertex: { module: studioMod, entryPoint: 'vs_sky' },
      fragment: {
        module: studioMod,
        entryPoint: 'fs_sky',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: false,
        depthCompare: 'less-equal',
      },
    });

    gpu.floorPipeline = device.createRenderPipeline({
      label: 'StudioFloorPipeline',
      layout: studioLayout,
      vertex: { module: studioMod, entryPoint: 'vs_floor' },
      fragment: {
        module: studioMod,
        entryPoint: 'fs_floor',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });

    gpu.studioBindGroup = device.createBindGroup({
      label: 'Studio_BG',
      layout: gpu.studioBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: gpu.studioUniformBuf } },
        { binding: 1, resource: gpu.iblSampleView },
        { binding: 2, resource: gpu.envSampler },
        { binding: 3, resource: gpu.shadowView },
        { binding: 4, resource: gpu.shadowSampler },
      ],
    });

    // --- 2C. Multi-Lobe Filament PBR Pipelines (Opaque & Cover-Glass Blend) ---
    gpu.pbrBindGroupLayout = device.createBindGroupLayout({
      label: 'FilamentPBR_BGL',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: FRAME_UNIFORMS_BYTES },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: MAT_UNIFORMS_BYTES },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d-array' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'depth', viewDimension: '2d' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'comparison' },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
      ],
    });
    const pbrLayout = device.createPipelineLayout({ bindGroupLayouts: [gpu.pbrBindGroupLayout] });
    const pbrVertexBuffers = [
      {
        arrayStride: 48,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },  // pos
          { shaderLocation: 1, offset: 12, format: 'float32x3' }, // normal
          { shaderLocation: 2, offset: 24, format: 'float32x2' }, // uv
          { shaderLocation: 3, offset: 32, format: 'float32x4' }, // tangent
        ],
      },
    ];

    gpu.pbrOpaquePipeline = device.createRenderPipeline({
      label: 'FilamentPBR_OpaquePipeline',
      layout: pbrLayout,
      vertex: { module: pbrMod, entryPoint: 'vs_main', buffers: pbrVertexBuffers },
      fragment: {
        module: pbrMod,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });

    gpu.pbrBlendPipeline = device.createRenderPipeline({
      label: 'FilamentPBR_BlendPipeline',
      layout: pbrLayout,
      vertex: { module: pbrMod, entryPoint: 'vs_main', buffers: pbrVertexBuffers },
      fragment: {
        module: pbrMod,
        entryPoint: 'fs_main',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: false,
        depthCompare: 'less',
      },
    });

    // --- 3. Bloom Prefilter & Separable Blur Pipelines ---
    gpu.bloomBindGroupLayout = device.createBindGroupLayout({
      label: 'Bloom_BGL',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: BLOOM_UNIFORMS_BYTES },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
      ],
    });
    const bloomLayout = device.createPipelineLayout({ bindGroupLayouts: [gpu.bloomBindGroupLayout] });

    gpu.bloomPrefilterPipeline = device.createRenderPipeline({
      label: 'BloomPrefilterPipeline',
      layout: bloomLayout,
      vertex: { module: bloomMod, entryPoint: 'vs_quad' },
      fragment: {
        module: bloomMod,
        entryPoint: 'fs_bloom_prefilter',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    gpu.bloomBlurPipeline = device.createRenderPipeline({
      label: 'BloomBlurPipeline',
      layout: bloomLayout,
      vertex: { module: bloomMod, entryPoint: 'vs_quad' },
      fragment: {
        module: bloomMod,
        entryPoint: 'fs_bloom_blur',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
    });

    // --- 4. Post-Processing DOF + Bloom + ACES/AgX Tone Map Pipeline ---
    gpu.postBindGroupLayout = device.createBindGroupLayout({
      label: 'Post_BGL',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', minBindingSize: POST_UNIFORMS_BYTES },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'depth', viewDimension: '2d' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
      ],
    });
    gpu.postPipeline = device.createRenderPipeline({
      label: 'PostDofTonemapPipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [gpu.postBindGroupLayout] }),
      vertex: { module: postMod, entryPoint: 'vs_post' },
      fragment: {
        module: postMod,
        entryPoint: 'fs_post',
        targets: [{ format: gpu.presentationFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  function createTimestampResources() {
    if (!gpu.supportsTimestamp) return;
    const device = gpu.device;
    // 8 timestamps = 4 passes x (start, end)
    gpu.timestampQuerySet = device.createQuerySet({
      label: 'PassTimestamps',
      type: 'timestamp',
      count: 8,
    });
    gpu.timestampResolveBuf = device.createBuffer({
      label: 'TimestampResolveBuf',
      size: 8 * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    gpu.timestampReadBuf = device.createBuffer({
      label: 'TimestampReadBuf',
      size: 8 * 8,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  function dispatchDfgLut() {
    const device = gpu.device;
    const bg = device.createBindGroup({
      label: 'DFG_BG',
      layout: gpu.dfgPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: gpu.dfgView }],
    });
    const enc = device.createCommandEncoder({ label: 'BakeDFGLut' });
    const pass = enc.beginComputePass({ label: 'CS_DFG_LUT' });
    pass.setPipeline(gpu.dfgPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(DFG_SIZE / 8, DFG_SIZE / 8, 1);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  function encodeIblBake(encoder, rigId) {
    const bakeData = new Uint32Array([rigId >>> 0, IBL_WIDTH, IBL_HEIGHT, IBL_LAYERS]);
    gpu.device.queue.writeBuffer(gpu.iblBakeUniformBuf, 0, bakeData);
    const pass = encoder.beginComputePass({ label: 'CS_IBL_BAKE' });
    pass.setPipeline(gpu.iblBakePipeline);
    pass.setBindGroup(0, gpu.iblBakeBindGroup);
    pass.dispatchWorkgroups(IBL_WIDTH / 8, IBL_HEIGHT / 8, IBL_LAYERS);
    pass.end();
  }

  // --------------------------------------------------------------------------
  // Viewport Render Target Allocation & Resize Handling
  // --------------------------------------------------------------------------
  function ensureViewportTargets() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = dom.canvas.getBoundingClientRect();
    const w = Math.max(2, Math.floor(rect.width * dpr));
    const h = Math.max(2, Math.floor(rect.height * dpr));

    if (w === gpu.width && h === gpu.height && gpu.hdrTex) {
      return;
    }

    gpu.width = w;
    gpu.height = h;
    dom.canvas.width = w;
    dom.canvas.height = h;

    gpu.context.configure({
      device: gpu.device,
      format: gpu.presentationFormat,
      alphaMode: 'opaque',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    if (gpu.hdrTex) gpu.hdrTex.destroy();
    if (gpu.depthTex) gpu.depthTex.destroy();
    if (gpu.bloomTexA) gpu.bloomTexA.destroy();
    if (gpu.bloomTexB) gpu.bloomTexB.destroy();

    const device = gpu.device;
    gpu.hdrTex = device.createTexture({
      label: 'HDR_Color_Target',
      size: [w, h, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    gpu.hdrView = gpu.hdrTex.createView({ dimension: '2d' });

    gpu.depthTex = device.createTexture({
      label: 'Scene_Depth_Target',
      size: [w, h, 1],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    gpu.depthView = gpu.depthTex.createView({ dimension: '2d' });

    const bw = Math.max(2, Math.floor(w / 2));
    const bh = Math.max(2, Math.floor(h / 2));
    gpu.bloomWidth = bw;
    gpu.bloomHeight = bh;

    gpu.bloomTexA = device.createTexture({
      label: 'Bloom_HalfRes_A',
      size: [bw, bh, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    gpu.bloomViewA = gpu.bloomTexA.createView({ dimension: '2d' });

    gpu.bloomTexB = device.createTexture({
      label: 'Bloom_HalfRes_B',
      size: [bw, bh, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    gpu.bloomViewB = gpu.bloomTexB.createView({ dimension: '2d' });

    // Rebuild screen-dependent bind groups
    gpu.bloomPreBindGroup = device.createBindGroup({
      label: 'BloomPre_BG',
      layout: gpu.bloomBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: gpu.bloomPreUniformBuf } },
        { binding: 1, resource: gpu.hdrView },
        { binding: 2, resource: gpu.linearClampSampler },
      ],
    });

    gpu.bloomHBindGroup = device.createBindGroup({
      label: 'BloomH_BG',
      layout: gpu.bloomBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: gpu.bloomHUniformBuf } },
        { binding: 1, resource: gpu.bloomViewA },
        { binding: 2, resource: gpu.linearClampSampler },
      ],
    });

    gpu.bloomVBindGroup = device.createBindGroup({
      label: 'BloomV_BG',
      layout: gpu.bloomBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: gpu.bloomVUniformBuf } },
        { binding: 1, resource: gpu.bloomViewB },
        { binding: 2, resource: gpu.linearClampSampler },
      ],
    });

    gpu.postBindGroup = device.createBindGroup({
      label: 'Post_BG',
      layout: gpu.postBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: gpu.postUniformBuf } },
        { binding: 1, resource: gpu.hdrView },
        { binding: 2, resource: gpu.bloomViewA },
        { binding: 3, resource: gpu.depthView },
        { binding: 4, resource: gpu.linearClampSampler },
      ],
    });

    // Write static resolution-dependent bloom uniforms
    scratch.bloomData[0] = 1.0 / w;
    scratch.bloomData[1] = 1.0 / h;
    scratch.bloomData[2] = 1.15;
    scratch.bloomData[3] = 0.5;
    device.queue.writeBuffer(gpu.bloomPreUniformBuf, 0, scratch.bloomData);

    scratch.bloomData[0] = 1.35 / bw;
    scratch.bloomData[1] = 0.0;
    device.queue.writeBuffer(gpu.bloomHUniformBuf, 0, scratch.bloomData);

    scratch.bloomData[0] = 0.0;
    scratch.bloomData[1] = 1.35 / bh;
    device.queue.writeBuffer(gpu.bloomVUniformBuf, 0, scratch.bloomData);
  }

  // --------------------------------------------------------------------------
  // Model Upload (Multi-Part Vertex/Index Buffers + Optional GLB Albedo Texture)
  // --------------------------------------------------------------------------
  function destroyCurrentModelGpu() {
    for (const gp of gpu.parts) {
      if (gp.vertexBuf) gp.vertexBuf.destroy();
      if (gp.indexBuf) gp.indexBuf.destroy();
      if (gp.frameBuf) gp.frameBuf.destroy();
      if (gp.matBuf) gp.matBuf.destroy();
      if (gp.customAlbedoTex) gp.customAlbedoTex.destroy();
    }
    gpu.parts = [];
  }

  async function decodePartTexture(part) {
    const texObj = part.materialPreset && part.materialPreset.baseColorTexture;
    let blob = null;
    if (texObj && texObj.blob) {
      blob = texObj.blob;
    } else if (texObj && texObj.bytes) {
      blob = new Blob([texObj.bytes], { type: texObj.mimeType || 'image/png' });
    } else if (part.albedoImageBytes) {
      blob = new Blob([part.albedoImageBytes], { type: part.albedoMimeType || 'image/png' });
    }
    if (!blob || typeof createImageBitmap !== 'function') return null;

    try {
      const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none' });
      const tex = gpu.device.createTexture({
        label: `Albedo_${part.name}`,
        size: [bitmap.width, bitmap.height, 1],
        format: 'rgba8unorm-srgb',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      gpu.device.queue.copyExternalImageToTexture(
        { source: bitmap },
        { texture: tex },
        [bitmap.width, bitmap.height]
      );
      if (typeof bitmap.close === 'function') bitmap.close();
      return tex;
    } catch (err) {
      console.warn('[Flint PBR] Failed to decode embedded GLB albedo texture:', err);
      return null;
    }
  }

  async function uploadModelToGpu(model) {
    destroyCurrentModelGpu();
    const device = gpu.device;

    state.activeModel = model;
    state.partMaterials = model.parts.map((p) => cloneMaterial(p.materialPreset));
    state.overrideAllMaterial = cloneMaterial(model.parts[0] ? model.parts[0].materialPreset : null);
    state.materialTarget = 'default';
    state.activeSwatch = null;

    let totalTris = 0;
    const gpuParts = [];

    for (let i = 0; i < model.parts.length; i++) {
      const part = model.parts[i];
      totalTris += part.triCount || Math.floor(part.indices.length / 3);

      const vbSize = Math.ceil(part.vertices.byteLength / 4) * 4;
      const vertexBuf = device.createBuffer({
        label: `VB_${part.name}`,
        size: Math.max(vbSize, 48),
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(vertexBuf, 0, part.vertices);

      const ibSize = Math.ceil(part.indices.byteLength / 4) * 4;
      const indexBuf = device.createBuffer({
        label: `IB_${part.name}`,
        size: Math.max(ibSize, 12),
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(indexBuf, 0, part.indices);

      const frameBuf = device.createBuffer({
        label: `FrameUB_${part.name}`,
        size: FRAME_UNIFORMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const matBuf = device.createBuffer({
        label: `MatUB_${part.name}`,
        size: MAT_UNIFORMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const customAlbedoTex = await decodePartTexture(part);
      const albedoView = customAlbedoTex ? customAlbedoTex.createView({ dimension: '2d' }) : gpu.whiteFallbackView;

      const shadowBindGroup = device.createBindGroup({
        label: `ShadowBG_${part.name}`,
        layout: gpu.shadowBindGroupLayout,
        entries: [{ binding: 0, resource: { buffer: frameBuf, size: FRAME_UNIFORMS_BYTES } }],
      });

      const pbrBindGroup = device.createBindGroup({
        label: `PBRBG_${part.name}`,
        layout: gpu.pbrBindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: frameBuf } },
          { binding: 1, resource: { buffer: matBuf } },
          { binding: 2, resource: gpu.iblSampleView },
          { binding: 3, resource: gpu.envSampler },
          { binding: 4, resource: gpu.dfgView },
          { binding: 5, resource: gpu.shadowView },
          { binding: 6, resource: gpu.shadowSampler },
          { binding: 7, resource: albedoView },
        ],
      });

      // Thin cover glass (watch sapphire crystal) uses alpha blend so dial underneath stays visible
      const lowerName = (part.name || '').toLowerCase();
      const isCoverGlass =
        (model.id === 'watch' && lowerName.includes('crystal')) ||
        (part.materialPreset && part.materialPreset.alpha !== undefined && part.materialPreset.alpha < 0.99);

      gpuParts.push({
        index: i,
        name: part.name || `Part ${i}`,
        indexCount: part.indices.length,
        vertexBuf,
        indexBuf,
        frameBuf,
        matBuf,
        customAlbedoTex,
        hasAlbedoTex: customAlbedoTex ? 1.0 : 0.0,
        shadowBindGroup,
        pbrBindGroup,
        isCoverGlass,
      });
    }

    gpu.parts = gpuParts;

    // Frame camera smoothly to model bounds
    const bounds = Geo.computeModelBounds(model.parts);
    const centerY = (bounds.min[1] + bounds.max[1]) * 0.5;
    const extent = Math.max(
      bounds.max[0] - bounds.min[0],
      bounds.max[1] - bounds.min[1],
      bounds.max[2] - bounds.min[2],
      0.8
    );
    state.defaultCenterY = centerY;
    state.defaultDist = clamp(extent * 1.95, 2.2, 4.4);
    resetCameraView(true);

    // Update HUD, telemetry & part inspector selector
    dom.hudModelTitle.textContent = model.title || 'Flint Model';
    dom.hudModelSubtitle.textContent = model.subtitle || `${model.parts.length} PBR Mesh Parts`;
    dom.statTris.textContent = totalTris.toLocaleString();
    dom.statParts.textContent = String(model.parts.length);

    rebuildPartSelector(model);
    syncMaterialUiFromTarget();
  }

  function rebuildPartSelector(model) {
    dom.partSelect.innerHTML = '';

    const optDefault = document.createElement('option');
    optDefault.value = 'default';
    optDefault.textContent = 'Model Default (Multi-Material)';
    dom.partSelect.appendChild(optDefault);

    const optAll = document.createElement('option');
    optAll.value = 'all';
    optAll.textContent = 'Override All Parts';
    dom.partSelect.appendChild(optAll);

    for (let i = 0; i < model.parts.length; i++) {
      const p = model.parts[i];
      const opt = document.createElement('option');
      opt.value = `part:${i}`;
      const matLabel = (p.materialPreset && p.materialPreset.name) ? ` — ${p.materialPreset.name}` : '';
      opt.textContent = `Part ${i + 1}: ${p.name}${matLabel}`;
      dom.partSelect.appendChild(opt);
    }

    dom.partSelect.value = state.materialTarget;
  }

  function getActiveInspectMaterial() {
    if (state.materialTarget === 'all') {
      return state.overrideAllMaterial;
    }
    if (state.materialTarget.startsWith('part:')) {
      const idx = parseInt(state.materialTarget.slice(5), 10);
      if (state.partMaterials[idx]) return state.partMaterials[idx];
    }
    return state.partMaterials[0] || MATERIAL_SWATCHES.gold;
  }

  function getPartEffectiveMaterial(partIndex) {
    if (state.materialTarget === 'all' && state.overrideAllMaterial) {
      return state.overrideAllMaterial;
    }
    return state.partMaterials[partIndex] || MATERIAL_SWATCHES.gold;
  }

  function syncMaterialUiFromTarget() {
    const m = getActiveInspectMaterial();
    if (!m) return;

    const hex = linearRgbToHex(m.baseColor);
    dom.inputBaseColor.value = hex;
    dom.valBaseColor.textContent = hex;

    setSliderValue(dom.sliderMetallic, dom.valMetallic, m.metallic, 2);
    setSliderValue(dom.sliderRoughness, dom.valRoughness, clamp(m.roughness, 0.04, 1.0), 2);
    setSliderValue(dom.sliderClearcoat, dom.valClearcoat, m.clearcoat, 2);
    setSliderValue(dom.sliderTransmission, dom.valTransmission, m.transmission, 2);
    setSliderValue(dom.sliderIor, dom.valIor, clamp(m.ior, 1.0, 2.6), 2);
    setSliderValue(dom.sliderDispersion, dom.valDispersion, m.dispersion, 2);
    setSliderValue(dom.sliderAnisotropy, dom.valAnisotropy, m.anisotropy, 2);
    setSliderValue(dom.sliderSheen, dom.valSheen, m.sheen, 2);
    setSliderValue(dom.sliderSubsurface, dom.valSubsurface, m.subsurface, 2);

    updateSwatchHighlight();
  }

  function setSliderValue(inputEl, valEl, num, decimals, suffix) {
    inputEl.value = String(num);
    valEl.textContent = num.toFixed(decimals) + (suffix || '');
  }

  function updateSwatchHighlight() {
    const btns = dom.materialSwatches.querySelectorAll('.swatch-btn');
    for (const btn of btns) {
      btn.classList.toggle('active', btn.dataset.swatch === state.activeSwatch);
    }
  }

  function ensureEditableTargetForSlider() {
    if (state.materialTarget === 'default') {
      // Editing sliders while in Model Default smoothly focuses Part 0 (or All for single-part models)
      state.materialTarget = state.partMaterials.length === 1 ? 'all' : 'part:0';
      if (state.materialTarget === 'all' && state.partMaterials[0]) {
        state.overrideAllMaterial = cloneMaterial(state.partMaterials[0]);
      }
      dom.partSelect.value = state.materialTarget;
    }
    state.activeSwatch = null;
    updateSwatchHighlight();
    return getActiveInspectMaterial();
  }

  async function loadShowcaseModel(id) {
    state.modelId = id;
    dom.modelSelect.value = id;
    const model = Geo.buildShowcaseModel(id);
    await uploadModelToGpu(model);
  }

  async function loadGlbFile(file) {
    try {
      const buf = await file.arrayBuffer();
      const model = Geo.parseGlbArrayBuffer(buf, file.name);
      if (!model || !model.parts || model.parts.length === 0) {
        throw new Error('GLB contained no renderable mesh primitives.');
      }
      state.modelId = model.id || 'custom_glb';
      await uploadModelToGpu(model);
      showToast(`Loaded ${file.name} (${model.parts.length} parts)`);
    } catch (err) {
      console.error('[Flint PBR] GLB load error:', err);
      showToast(`GLB Error: ${err.message || err}`);
    }
  }

  function exportActiveModelGlb() {
    if (!state.activeModel) return;
    try {
      const exportModel = {
        id: state.activeModel.id,
        title: state.activeModel.title,
        subtitle: state.activeModel.subtitle,
        parts: state.activeModel.parts.map((p, idx) => {
          const mat = getPartEffectiveMaterial(idx);
          return {
            name: p.name,
            partId: p.partId,
            vertices: p.vertices,
            indices: p.indices,
            vertexCount: p.vertexCount,
            triCount: p.triCount,
            materialPreset: {
              name: mat.name,
              baseColor: [mat.baseColor[0], mat.baseColor[1], mat.baseColor[2]],
              metallic: mat.metallic,
              roughness: mat.roughness,
              clearcoat: mat.clearcoat,
              clearcoatRoughness: mat.clearcoatRoughness,
              transmission: mat.transmission,
              ior: mat.ior,
              dispersion: mat.dispersion,
              anisotropy: mat.anisotropy,
              sheen: mat.sheen,
              sheenColor: [mat.sheenColor[0], mat.sheenColor[1], mat.sheenColor[2]],
              sheenRoughness: mat.sheenRoughness,
              subsurface: mat.subsurface,
            },
          };
        }),
      };

      const glbBytes = Geo.exportModelToGlb(exportModel);
      const blob = new Blob([glbBytes], { type: 'model/gltf-binary' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `flint-${exportModel.id || 'model'}.glb`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast(`Exported ${a.download} (${(glbBytes.byteLength / 1024).toFixed(1)} KB)`);
    } catch (err) {
      console.error('[Flint PBR] GLB export error:', err);
      showToast(`Export failed: ${err.message || err}`);
    }
  }

  // --------------------------------------------------------------------------
  // Camera Reset & Pointer Orbit/Pan/Zoom Controls
  // --------------------------------------------------------------------------
  function resetCameraView(immediate) {
    state.targetYaw = 0.42;
    state.targetPitch = 0.24;
    state.targetDist = state.defaultDist;
    state.targetCenter = [0.0, state.defaultCenterY, 0.0];
    state.focusDist = Number(state.defaultDist.toFixed(2));
    setSliderValue(dom.sliderFocusDist, dom.valFocusDist, state.focusDist, 2);

    if (immediate) {
      state.camYaw = state.targetYaw;
      state.camPitch = state.targetPitch;
      state.camDist = state.targetDist;
      state.camTarget = [0.0, state.defaultCenterY, 0.0];
    }
  }

  function setupPointerControls() {
    let dragging = false;
    let panMode = false;
    let lastX = 0;
    let lastY = 0;

    dom.canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    dom.canvas.addEventListener('pointerdown', (e) => {
      dragging = true;
      panMode = e.button === 2 || e.shiftKey;
      lastX = e.clientX;
      lastY = e.clientY;
      dom.canvas.setPointerCapture(e.pointerId);
    });

    dom.canvas.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;

      if (panMode) {
        const panScale = state.targetDist * 0.0014;
        const cosY = Math.cos(state.targetYaw);
        const sinY = Math.sin(state.targetYaw);
        // Camera right vector = (cosY, 0, -sinY)
        state.targetCenter[0] -= dx * panScale * cosY;
        state.targetCenter[2] += dx * panScale * sinY;
        state.targetCenter[1] += dy * panScale;
        state.targetCenter[1] = clamp(state.targetCenter[1], -0.8, 1.5);
      } else {
        state.targetYaw -= dx * 0.0068;
        state.targetPitch = clamp(state.targetPitch + dy * 0.0062, -0.45, 1.38);
      }
    });

    const endDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      try { dom.canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    };
    dom.canvas.addEventListener('pointerup', endDrag);
    dom.canvas.addEventListener('pointercancel', endDrag);

    dom.canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const zoomFactor = Math.exp(e.deltaY * 0.0011);
        state.targetDist = clamp(state.targetDist * zoomFactor, 1.15, 12.0);
      },
      { passive: false }
    );

    dom.canvas.addEventListener('dblclick', () => {
      resetCameraView(false);
    });
  }

  // --------------------------------------------------------------------------
  // UI Wiring (Topbar, IBL, Materials, Post, Drag & Drop)
  // --------------------------------------------------------------------------
  function bindUiControls() {
    // Showcase Model Selector
    dom.modelSelect.addEventListener('change', (e) => {
      loadShowcaseModel(e.target.value);
    });

    // Header Action Buttons
    dom.btnLoadGlb.addEventListener('click', () => dom.glbFileInput.click());
    dom.glbFileInput.addEventListener('change', (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) loadGlbFile(file);
      dom.glbFileInput.value = '';
    });

    dom.btnExportGlb.addEventListener('click', exportActiveModelGlb);

    dom.btnSnapshot.addEventListener('click', () => {
      state.pendingSnapshot = true;
    });

    dom.btnTurntable.addEventListener('click', () => {
      state.turntable = !state.turntable;
      dom.btnTurntable.classList.toggle('active', state.turntable);
    });

    dom.btnResetView.addEventListener('click', () => {
      state.turntableAngle = 0.35;
      resetCameraView(false);
    });

    dom.btnToggleSidebar.addEventListener('click', () => {
      dom.sidebar.classList.toggle('collapsed');
      dom.btnToggleSidebar.classList.toggle('active', !dom.sidebar.classList.contains('collapsed'));
    });

    // Studio IBL Environment Pills
    dom.iblPresets.addEventListener('click', (e) => {
      const btn = e.target.closest('.pill-btn');
      if (!btn) return;
      const rigId = parseInt(btn.dataset.ibl, 10);
      if (Number.isNaN(rigId) || rigId === state.iblRig) return;
      state.iblRig = rigId;
      state.needsIblBake = true;
      for (const b of dom.iblPresets.querySelectorAll('.pill-btn')) {
        b.classList.toggle('active', b === btn);
      }
    });

    dom.sliderIblIntensity.addEventListener('input', (e) => {
      state.iblIntensity = parseFloat(e.target.value);
      dom.valIblIntensity.textContent = state.iblIntensity.toFixed(2);
    });

    dom.sliderIblRotation.addEventListener('input', (e) => {
      state.iblRotationDeg = parseFloat(e.target.value);
      dom.valIblRotation.textContent = `${Math.round(state.iblRotationDeg)}°`;
    });

    // Part / Override Selector & Reset
    dom.partSelect.addEventListener('change', (e) => {
      state.materialTarget = e.target.value;
      if (state.materialTarget === 'default') {
        state.activeSwatch = null;
      }
      syncMaterialUiFromTarget();
    });

    dom.btnResetMaterial.addEventListener('click', () => {
      if (!state.activeModel) return;
      state.partMaterials = state.activeModel.parts.map((p) => cloneMaterial(p.materialPreset));
      state.overrideAllMaterial = cloneMaterial(state.activeModel.parts[0] ? state.activeModel.parts[0].materialPreset : null);
      state.materialTarget = 'default';
      state.activeSwatch = null;
      dom.partSelect.value = 'default';
      syncMaterialUiFromTarget();
      showToast('Restored per-part model default materials');
    });

    // 6 Instant Filament Material Swatches
    dom.materialSwatches.addEventListener('click', (e) => {
      const btn = e.target.closest('.swatch-btn');
      if (!btn) return;
      const key = btn.dataset.swatch;
      const swatch = MATERIAL_SWATCHES[key];
      if (!swatch) return;

      if (state.materialTarget === 'default') {
        state.materialTarget = 'all';
        dom.partSelect.value = 'all';
      }

      if (state.materialTarget === 'all') {
        state.overrideAllMaterial = cloneMaterial(swatch);
      } else if (state.materialTarget.startsWith('part:')) {
        const idx = parseInt(state.materialTarget.slice(5), 10);
        if (state.partMaterials[idx]) {
          state.partMaterials[idx] = cloneMaterial(swatch);
        }
      }

      state.activeSwatch = key;
      syncMaterialUiFromTarget();
    });

    // Base Color Picker
    dom.inputBaseColor.addEventListener('input', (e) => {
      const mat = ensureEditableTargetForSlider();
      if (!mat) return;
      const hex = e.target.value.toUpperCase();
      dom.valBaseColor.textContent = hex;
      mat.baseColor = hexToLinearRgb(hex);
    });

    // Material Sliders
    const bindMatSlider = (sliderEl, valEl, prop, onExtra) => {
      sliderEl.addEventListener('input', (e) => {
        const mat = ensureEditableTargetForSlider();
        if (!mat) return;
        const v = parseFloat(e.target.value);
        mat[prop] = v;
        valEl.textContent = v.toFixed(2);
        if (onExtra) onExtra(mat, v);
      });
    };

    bindMatSlider(dom.sliderMetallic, dom.valMetallic, 'metallic');
    bindMatSlider(dom.sliderRoughness, dom.valRoughness, 'roughness');
    bindMatSlider(dom.sliderClearcoat, dom.valClearcoat, 'clearcoat');
    bindMatSlider(dom.sliderTransmission, dom.valTransmission, 'transmission');
    bindMatSlider(dom.sliderIor, dom.valIor, 'ior');
    bindMatSlider(dom.sliderDispersion, dom.valDispersion, 'dispersion');
    bindMatSlider(dom.sliderAnisotropy, dom.valAnisotropy, 'anisotropy');
    bindMatSlider(dom.sliderSheen, dom.valSheen, 'sheen', (mat, v) => {
      if (v > 0.01 && mat.sheenColor[0] + mat.sheenColor[1] + mat.sheenColor[2] < 0.05) {
        mat.sheenColor = [0.92, 0.92, 0.96];
      }
    });
    bindMatSlider(dom.sliderSubsurface, dom.valSubsurface, 'subsurface');

    // Post-Processing & Camera Sliders
    dom.sliderExposure.addEventListener('input', (e) => {
      state.exposure = parseFloat(e.target.value);
      dom.valExposure.textContent = state.exposure.toFixed(2);
    });

    dom.sliderBloom.addEventListener('input', (e) => {
      state.bloomStrength = parseFloat(e.target.value);
      dom.valBloom.textContent = state.bloomStrength.toFixed(2);
    });

    dom.sliderDofAperture.addEventListener('input', (e) => {
      state.dofAperture = parseFloat(e.target.value);
      dom.valDofAperture.textContent = state.dofAperture.toFixed(2);
    });

    dom.sliderFocusDist.addEventListener('input', (e) => {
      state.focusDist = parseFloat(e.target.value);
      dom.valFocusDist.textContent = state.focusDist.toFixed(2);
    });

    // Tone Map Toggle (0 = ACES, 1 = AgX)
    dom.tonemapPills.addEventListener('click', (e) => {
      const btn = e.target.closest('.pill-btn');
      if (!btn) return;
      state.tonemapMode = parseInt(btn.dataset.tonemap, 10) || 0;
      for (const b of dom.tonemapPills.querySelectorAll('.pill-btn')) {
        b.classList.toggle('active', b === btn);
      }
    });

    // Debug View Selector
    dom.debugViewSelect.addEventListener('change', (e) => {
      state.debugMode = parseInt(e.target.value, 10) || 0;
    });

    // Full-Window Drag & Drop .GLB Zone
    let dragDepth = 0;
    window.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragDepth++;
      dom.dropOverlay.classList.add('visible');
    });
    window.addEventListener('dragover', (e) => {
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    });
    window.addEventListener('dragleave', (e) => {
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) dom.dropOverlay.classList.remove('visible');
    });
    window.addEventListener('drop', (e) => {
      e.preventDefault();
      dragDepth = 0;
      dom.dropOverlay.classList.remove('visible');
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length > 0) {
        const glb = Array.from(files).find((f) => f.name.toLowerCase().endsWith('.glb')) || files[0];
        loadGlbFile(glb);
      }
    });
  }

  // --------------------------------------------------------------------------
  // Timestamp Readback (Non-Blocking Async)
  // --------------------------------------------------------------------------
  function scheduleTimestampReadback() {
    if (!gpu.supportsTimestamp || gpu.timestampPending) return;
    if (!gpu.timestampReadBuf || gpu.timestampReadBuf.mapState !== 'unmapped') return;

    gpu.timestampPending = true;
    gpu.timestampReadBuf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const times = new BigInt64Array(gpu.timestampReadBuf.getMappedRange());
        const toMs = (s, e) => {
          const diff = Number(e - s) * 1e-6;
          return diff >= 0 && diff < 250 ? diff : 0;
        };
        const shadowMs = toMs(times[0], times[1]);
        const pbrMs = toMs(times[2], times[3]);
        const bloomMs = toMs(times[4], times[5]);
        const postMs = toMs(times[6], times[7]);

        const alpha = state.gpuPassMs.valid ? 0.15 : 1.0;
        state.gpuPassMs.shadow += (shadowMs - state.gpuPassMs.shadow) * alpha;
        state.gpuPassMs.pbr += (pbrMs - state.gpuPassMs.pbr) * alpha;
        state.gpuPassMs.bloom += (bloomMs - state.gpuPassMs.bloom) * alpha;
        state.gpuPassMs.post += (postMs - state.gpuPassMs.post) * alpha;
        state.gpuPassMs.valid = true;

        gpu.timestampReadBuf.unmap();
        gpu.timestampPending = false;
      })
      .catch(() => {
        gpu.timestampPending = false;
      });
  }

  // --------------------------------------------------------------------------
  // Per-Frame Uniform Packing & 4-Pass HDR Render Loop
  // --------------------------------------------------------------------------
  function packMatUniforms(out, mat, isCoverGlass) {
    // base_color: vec4<f32> (offset 0)
    out[0] = mat.baseColor[0];
    out[1] = mat.baseColor[1];
    out[2] = mat.baseColor[2];
    out[3] = isCoverGlass ? Math.min(mat.opacity, 0.30) : mat.opacity;

    // pbr_a: vec4<f32> (offset 16): metallic, roughness, clearcoat, clearcoat_roughness
    out[4] = mat.metallic;
    out[5] = mat.roughness;
    out[6] = mat.clearcoat;
    out[7] = mat.clearcoatRoughness;

    // pbr_b: vec4<f32> (offset 32): transmission, ior, dispersion, anisotropy
    out[8] = mat.transmission;
    out[9] = mat.ior;
    out[10] = mat.dispersion;
    out[11] = mat.anisotropy;

    // sheen_col: vec4<f32> (offset 48): sheen_color * sheen, sheen_roughness
    const sheenAmt = clamp(mat.sheen, 0, 1);
    out[12] = mat.sheenColor[0] * sheenAmt;
    out[13] = mat.sheenColor[1] * sheenAmt;
    out[14] = mat.sheenColor[2] * sheenAmt;
    out[15] = mat.sheenRoughness;

    // sss_col: vec4<f32> (offset 64): subsurface_color, subsurface_amount
    out[16] = mat.subsurfaceColor[0];
    out[17] = mat.subsurfaceColor[1];
    out[18] = mat.subsurfaceColor[2];
    out[19] = mat.subsurface;
  }

  function renderFrame(now) {
    requestAnimationFrame(renderFrame);

    const dt = Math.min((now - state.lastFrameTime) * 0.001, 0.1);
    state.lastFrameTime = now;
    state.elapsedTime += dt;

    ensureViewportTargets();

    // Smoothly damp camera & advance turntable
    const damp = 1.0 - Math.exp(-dt * 12.0);
    state.camYaw += (state.targetYaw - state.camYaw) * damp;
    state.camPitch += (state.targetPitch - state.camPitch) * damp;
    state.camDist += (state.targetDist - state.camDist) * damp;
    state.camTarget[0] += (state.targetCenter[0] - state.camTarget[0]) * damp;
    state.camTarget[1] += (state.targetCenter[1] - state.camTarget[1]) * damp;
    state.camTarget[2] += (state.targetCenter[2] - state.camTarget[2]) * damp;

    if (state.turntable) {
      state.turntableAngle = (state.turntableAngle + dt * 0.36) % (Math.PI * 2);
    }

    // Camera matrices (WebGPU Z in [0, 1])
    const cosP = Math.cos(state.camPitch);
    const camPos = [
      state.camTarget[0] + state.camDist * cosP * Math.sin(state.camYaw),
      state.camTarget[1] + state.camDist * Math.sin(state.camPitch),
      state.camTarget[2] + state.camDist * cosP * Math.cos(state.camYaw),
    ];

    const aspect = gpu.width / Math.max(gpu.height, 1);
    mat4LookAt(camPos, state.camTarget, [0, 1, 0], scratch.matView);
    mat4PerspectiveWebGPU(CAM_FOV_Y, aspect, CAM_NEAR, CAM_FAR, scratch.matProj);
    mat4Multiply(scratch.matProj, scratch.matView, scratch.matViewProj);
    mat4Invert(scratch.matViewProj, scratch.matInvViewProj);

    // Model transform (turntable Y rotation)
    mat4RotationY(state.turntableAngle, scratch.matModel);
    mat4Multiply(scratch.matViewProj, scratch.matModel, scratch.matMvp);

    // Sync directional key light & shadow map frustum to active IBL rig + IBL rotation
    const rig = IBL_RIGS[state.iblRig] || IBL_RIGS[0];
    const iblRotTurns = (state.iblRotationDeg % 360) / 360.0;
    const rotatedLight = normalize3(rotateVec3Y(rig.lightDir, -iblRotTurns * Math.PI * 2.0));
    const lightEye = [rotatedLight[0] * 4.5, rotatedLight[1] * 4.5, rotatedLight[2] * 4.5];
    const lightUp = Math.abs(rotatedLight[1]) > 0.96 ? [0, 0, 1] : [0, 1, 0];
    mat4LookAt(lightEye, [0, -0.1, 0], lightUp, scratch.matLightView);
    mat4OrthoWebGPU(-2.1, 2.1, -2.1, 2.1, 0.5, 11.0, scratch.matLightProj);
    mat4Multiply(scratch.matLightProj, scratch.matLightView, scratch.matLightVp);

    const device = gpu.device;

    // Upload StudioUniforms (256 bytes)
    const sd = scratch.studioData;
    sd.set(scratch.matViewProj, 0);
    sd.set(scratch.matInvViewProj, 16);
    sd.set(scratch.matLightVp, 32);
    sd[48] = camPos[0]; sd[49] = camPos[1]; sd[50] = camPos[2]; sd[51] = state.elapsedTime;
    sd[52] = rotatedLight[0]; sd[53] = rotatedLight[1]; sd[54] = rotatedLight[2]; sd[55] = rig.lightIntensity;
    sd[56] = rig.lightColor[0]; sd[57] = rig.lightColor[1]; sd[58] = rig.lightColor[2]; sd[59] = iblRotTurns;
    sd[60] = state.iblIntensity; sd[61] = 0.0014; sd[62] = FLOOR_Y; sd[63] = rig.showEnvBg;
    device.queue.writeBuffer(gpu.studioUniformBuf, 0, sd);

    // Upload per-part FrameUniforms (256B) & MatUniforms (80B)
    const fd = scratch.frameData;
    fd.set(scratch.matMvp, 0);
    fd.set(scratch.matModel, 16);
    fd.set(scratch.matLightVp, 32);
    fd[48] = camPos[0]; fd[49] = camPos[1]; fd[50] = camPos[2]; fd[51] = state.elapsedTime;
    fd[52] = rotatedLight[0]; fd[53] = rotatedLight[1]; fd[54] = rotatedLight[2]; fd[55] = rig.lightIntensity;
    fd[56] = rig.lightColor[0]; fd[57] = rig.lightColor[1]; fd[58] = rig.lightColor[2]; fd[59] = iblRotTurns;
    fd[60] = state.iblIntensity; fd[61] = 0.0012; fd[62] = state.debugMode;

    for (let i = 0; i < gpu.parts.length; i++) {
      const gp = gpu.parts[i];
      fd[63] = gp.hasAlbedoTex;
      device.queue.writeBuffer(gp.frameBuf, 0, fd);

      const mat = getPartEffectiveMaterial(i);
      packMatUniforms(scratch.matData, mat, gp.isCoverGlass && state.materialTarget !== 'all');
      device.queue.writeBuffer(gp.matBuf, 0, scratch.matData);
    }

    // Upload PostUniforms (32 bytes)
    const pd = scratch.postData;
    pd[0] = state.focusDist;
    pd[1] = state.dofAperture;
    pd[2] = CAM_NEAR;
    pd[3] = CAM_FAR;
    pd[4] = state.exposure;
    pd[5] = state.bloomStrength;
    pd[6] = state.tonemapMode;
    pd[7] = 0.30; // Subtle studio vignette
    device.queue.writeBuffer(gpu.postUniformBuf, 0, pd);

    const frameStartCpu = performance.now();
    const canTimestamp = gpu.supportsTimestamp && gpu.timestampQuerySet && !gpu.timestampPending && gpu.timestampReadBuf.mapState === 'unmapped';
    const encoder = device.createCommandEncoder({ label: 'FlintPBRFrame' });

    // Compute 0B: Re-bake Studio HDR IBL Array when preset changes
    if (state.needsIblBake) {
      encodeIblBake(encoder, state.iblRig);
      state.needsIblBake = false;
    }

    // ========================================================================
    // PASS 1: 1024x1024 Directional Shadow Depth Pass
    // ========================================================================
    {
      const passDesc = {
        label: 'Pass1_ShadowDepth',
        colorAttachments: [],
        depthStencilAttachment: {
          view: gpu.shadowView,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      };
      if (canTimestamp) {
        passDesc.timestampWrites = {
          querySet: gpu.timestampQuerySet,
          beginningOfPassWriteIndex: 0,
          endOfPassWriteIndex: 1,
        };
      }
      const pass = encoder.beginRenderPass(passDesc);
      pass.setPipeline(gpu.shadowPipeline);
      for (const gp of gpu.parts) {
        if (gp.isCoverGlass) continue;
        pass.setBindGroup(0, gp.shadowBindGroup);
        pass.setVertexBuffer(0, gp.vertexBuf);
        pass.setIndexBuffer(gp.indexBuf, 'uint32');
        pass.drawIndexed(gp.indexCount);
      }
      pass.end();
    }

    // ========================================================================
    // PASS 2: Full-Res HDR Scene Pass (Sky + Shadow-Catching Floor + Filament PBR)
    // ========================================================================
    {
      const passDesc = {
        label: 'Pass2_MainHDR',
        colorAttachments: [
          {
            view: gpu.hdrView,
            clearValue: { r: 0.015, g: 0.018, b: 0.025, a: 1.0 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: gpu.depthView,
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      };
      if (canTimestamp) {
        passDesc.timestampWrites = {
          querySet: gpu.timestampQuerySet,
          beginningOfPassWriteIndex: 2,
          endOfPassWriteIndex: 3,
        };
      }
      const pass = encoder.beginRenderPass(passDesc);

      // 2A. HDR Studio Cyclorama Sky Backdrop
      pass.setPipeline(gpu.skyPipeline);
      pass.setBindGroup(0, gpu.studioBindGroup);
      pass.draw(3);

      // 2B. Shadow-Catching Infinite Studio Floor (y = -0.85)
      pass.setPipeline(gpu.floorPipeline);
      pass.setBindGroup(0, gpu.studioBindGroup);
      pass.draw(6);

      // 2C. Multi-Part Filament PBR Model (Opaque/Solid first, Cover Glass after)
      pass.setPipeline(gpu.pbrOpaquePipeline);
      for (const gp of gpu.parts) {
        if (gp.isCoverGlass && state.materialTarget !== 'all') continue;
        pass.setBindGroup(0, gp.pbrBindGroup);
        pass.setVertexBuffer(0, gp.vertexBuf);
        pass.setIndexBuffer(gp.indexBuf, 'uint32');
        pass.drawIndexed(gp.indexCount);
      }

      if (state.materialTarget !== 'all') {
        let boundBlend = false;
        for (const gp of gpu.parts) {
          if (!gp.isCoverGlass) continue;
          if (!boundBlend) {
            pass.setPipeline(gpu.pbrBlendPipeline);
            boundBlend = true;
          }
          pass.setBindGroup(0, gp.pbrBindGroup);
          pass.setVertexBuffer(0, gp.vertexBuf);
          pass.setIndexBuffer(gp.indexBuf, 'uint32');
          pass.drawIndexed(gp.indexCount);
        }
      }

      pass.end();
    }

    // ========================================================================
    // PASS 3: Half-Res HDR Bloom (Karis Prefilter -> Blur H -> Blur V)
    // ========================================================================
    {
      const preDesc = {
        label: 'Pass3A_BloomPrefilter',
        colorAttachments: [
          {
            view: gpu.bloomViewA,
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      };
      if (canTimestamp) {
        preDesc.timestampWrites = {
          querySet: gpu.timestampQuerySet,
          beginningOfPassWriteIndex: 4,
        };
      }
      const pPre = encoder.beginRenderPass(preDesc);
      pPre.setPipeline(gpu.bloomPrefilterPipeline);
      pPre.setBindGroup(0, gpu.bloomPreBindGroup);
      pPre.draw(3);
      pPre.end();

      const pBlurH = encoder.beginRenderPass({
        label: 'Pass3B_BloomBlurH',
        colorAttachments: [
          {
            view: gpu.bloomViewB,
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      });
      pBlurH.setPipeline(gpu.bloomBlurPipeline);
      pBlurH.setBindGroup(0, gpu.bloomHBindGroup);
      pBlurH.draw(3);
      pBlurH.end();

      const blurVDesc = {
        label: 'Pass3C_BloomBlurV',
        colorAttachments: [
          {
            view: gpu.bloomViewA,
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      };
      if (canTimestamp) {
        blurVDesc.timestampWrites = {
          querySet: gpu.timestampQuerySet,
          endOfPassWriteIndex: 5,
        };
      }
      const pBlurV = encoder.beginRenderPass(blurVDesc);
      pBlurV.setPipeline(gpu.bloomBlurPipeline);
      pBlurV.setBindGroup(0, gpu.bloomVBindGroup);
      pBlurV.draw(3);
      pBlurV.end();
    }

    // ========================================================================
    // PASS 4: Physical Depth-of-Field + Bloom Composite + ACES/AgX + sRGB
    // ========================================================================
    {
      const swapView = gpu.context.getCurrentTexture().createView();
      const postDesc = {
        label: 'Pass4_PostDofTonemap',
        colorAttachments: [
          {
            view: swapView,
            clearValue: { r: 0.02, g: 0.025, b: 0.04, a: 1.0 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      };
      if (canTimestamp) {
        postDesc.timestampWrites = {
          querySet: gpu.timestampQuerySet,
          beginningOfPassWriteIndex: 6,
          endOfPassWriteIndex: 7,
        };
      }
      const pass = encoder.beginRenderPass(postDesc);
      pass.setPipeline(gpu.postPipeline);
      pass.setBindGroup(0, gpu.postBindGroup);
      pass.draw(3);
      pass.end();
    }

    if (canTimestamp) {
      encoder.resolveQuerySet(gpu.timestampQuerySet, 0, 8, gpu.timestampResolveBuf, 0);
      encoder.copyBufferToBuffer(gpu.timestampResolveBuf, 0, gpu.timestampReadBuf, 0, 64);
    }

    device.queue.submit([encoder.finish()]);
    state.cpuFrameMs = state.cpuFrameMs * 0.85 + (performance.now() - frameStartCpu) * 0.15;

    if (canTimestamp) {
      scheduleTimestampReadback();
    }

    // Immediate swapchain snapshot right after submit before frame presentation
    if (state.pendingSnapshot) {
      state.pendingSnapshot = false;
      dom.canvas.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `flint-pbr-${state.modelId || 'studio'}.png`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        showToast(`Saved snapshot ${a.download}`);
      }, 'image/png');
    }

    // Telemetry refresh (~2.5 Hz)
    state.fpsFrames++;
    const fpsDelta = now - state.fpsLastTime;
    if (fpsDelta >= 400) {
      const fps = Math.round((state.fpsFrames * 1000) / fpsDelta);
      dom.statFps.textContent = String(fps);
      state.fpsFrames = 0;
      state.fpsLastTime = now;

      if (state.gpuPassMs.valid) {
        const t = state.gpuPassMs;
        dom.statTimings.textContent =
          `Shadow ${t.shadow.toFixed(2)} | PBR ${t.pbr.toFixed(2)} | Bloom ${t.bloom.toFixed(2)} | Post ${t.post.toFixed(2)} ms`;
      } else {
        dom.statTimings.textContent = `CPU Encode ${state.cpuFrameMs.toFixed(2)} ms`;
      }
    }
  }

  // --------------------------------------------------------------------------
  // Bootstrap
  // --------------------------------------------------------------------------
  async function boot() {
    bindUiControls();
    setupPointerControls();

    const ok = await initWebGPU();
    if (!ok) return;

    ensureViewportTargets();
    await loadShowcaseModel('ring');

    window.addEventListener('resize', () => ensureViewportTargets());
    requestAnimationFrame(renderFrame);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
