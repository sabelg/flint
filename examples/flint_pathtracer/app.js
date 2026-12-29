/**
 * Flint PathTracer — WebGPU Progressive Monte Carlo Path Tracing Engine & Studio UI
 *
 * Zero external dependencies. 100% synced to `window.FlintPTScenes` and
 * `window.FlintPTShaders` (`PTUniforms = 272 B`, `Prim = 80 B`,
 * `DenoiseUniforms = 32 B`, `DisplayUniforms = 32 B`).
 */
(function () {
  'use strict';

  var Scenes = window.FlintPTScenes;
  var Shaders = window.FlintPTShaders;

  // =========================================================================
  // DOM References
  // =========================================================================

  var dom = {
    statusPill: document.getElementById('status-pill'),
    statusText: document.getElementById('status-text'),
    sceneSelect: document.getElementById('scene-select'),
    btnDenoise: document.getElementById('btn-denoise'),
    btnResetSamples: document.getElementById('btn-reset-samples'),
    btnSnapshot: document.getElementById('btn-snapshot'),
    btnResetCam: document.getElementById('btn-reset-cam'),
    btnInspector: document.getElementById('btn-inspector'),
    viewportStage: document.getElementById('viewport-stage'),
    canvas: document.getElementById('pt-canvas'),
    splitGuide: document.getElementById('split-guide'),
    hudSamples: document.getElementById('hud-samples'),
    hudStateChip: document.getElementById('hud-state-chip'),
    hudMrays: document.getElementById('hud-mrays'),
    hudFps: document.getElementById('hud-fps'),
    hudGpuMs: document.getElementById('hud-gpu-ms'),
    hudSceneTitle: document.getElementById('hud-scene-title'),
    hudRes: document.getElementById('hud-res'),
    fallbackOverlay: document.getElementById('fallback-overlay'),
    fallbackTitle: document.getElementById('fallback-title'),
    fallbackDesc: document.getElementById('fallback-desc'),
    fallbackDetail: document.getElementById('fallback-detail'),
    toast: document.getElementById('toast'),
    inspector: document.getElementById('inspector'),

    ctrlMaxBounces: document.getElementById('ctrl-max-bounces'),
    valMaxBounces: document.getElementById('val-max-bounces'),
    ctrlSpp: document.getElementById('ctrl-spp'),
    valSpp: document.getElementById('val-spp'),
    segScale: document.getElementById('seg-scale'),
    valScale: document.getElementById('val-scale'),
    segMaxSamples: document.getElementById('seg-max-samples'),
    valMaxSamples: document.getElementById('val-max-samples'),

    ctrlFogDensity: document.getElementById('ctrl-fog-density'),
    valFogDensity: document.getElementById('val-fog-density'),
    ctrlFogG: document.getElementById('ctrl-fog-g'),
    valFogG: document.getElementById('val-fog-g'),
    ctrlCausticBoost: document.getElementById('ctrl-caustic-boost'),
    valCausticBoost: document.getElementById('val-caustic-boost'),
    ctrlIorScale: document.getElementById('ctrl-ior-scale'),
    valIorScale: document.getElementById('val-ior-scale'),
    ctrlDispersionScale: document.getElementById('ctrl-dispersion-scale'),
    valDispersionScale: document.getElementById('val-dispersion-scale'),

    ctrlFov: document.getElementById('ctrl-fov'),
    valFov: document.getElementById('val-fov'),
    ctrlAperture: document.getElementById('ctrl-aperture'),
    valAperture: document.getElementById('val-aperture'),
    ctrlFocusDist: document.getElementById('ctrl-focus-dist'),
    valFocusDist: document.getElementById('val-focus-dist'),
    segNav: document.getElementById('seg-nav'),
    valNavMode: document.getElementById('val-nav-mode'),

    ctrlDenoiseToggle: document.getElementById('ctrl-denoise-toggle'),
    ctrlDenoiseStrength: document.getElementById('ctrl-denoise-strength'),
    valDenoiseStrength: document.getElementById('val-denoise-strength'),
    ctrlSplitWipe: document.getElementById('ctrl-split-wipe'),
    valSplitWipe: document.getElementById('val-split-wipe'),
    ctrlExposure: document.getElementById('ctrl-exposure'),
    valExposure: document.getElementById('val-exposure'),
    segTonemap: document.getElementById('seg-tonemap'),
    valTonemap: document.getElementById('val-tonemap'),
  };

  // =========================================================================
  // Constants & Pre-Allocated Uniform / Scratch Buffers (Zero-Alloc rAF Loop)
  // =========================================================================

  var PT_UNIFORMS_BYTES = Shaders ? Shaders.LAYOUTS.PT_UNIFORMS_BYTES : 272;
  var DENOISE_UNIFORMS_BYTES = Shaders ? Shaders.LAYOUTS.DENOISE_UNIFORMS_BYTES : 32;
  var DISPLAY_UNIFORMS_BYTES = Shaders ? Shaders.LAYOUTS.DISPLAY_UNIFORMS_BYTES : 32;

  var ptRaw = new ArrayBuffer(PT_UNIFORMS_BYTES);
  var ptF32 = new Float32Array(ptRaw);
  var ptU32 = new Uint32Array(ptRaw);

  var denoiseRaw = new ArrayBuffer(DENOISE_UNIFORMS_BYTES);
  var denoiseF32 = new Float32Array(denoiseRaw);
  var denoiseU32 = new Uint32Array(denoiseRaw);

  var dispRaw = new ArrayBuffer(DISPLAY_UNIFORMS_BYTES);
  var dispF32 = new Float32Array(dispRaw);
  var dispU32 = new Uint32Array(dispRaw);

  var ATROUS_STEPS = [1, 2, 4];
  var TONE_NAMES = ['ACES', 'AgX', 'Reinhard'];

  // Pre-allocated camera basis vectors
  var camFwd = new Float32Array(3);
  var camRight = new Float32Array(3);
  var camUp = new Float32Array(3);

  // =========================================================================
  // Application & Camera State
  // =========================================================================

  var state = {
    sceneIdx: 0,
    scene: null,

    // Path tracing parameters
    maxBounces: 8,
    sppPerFrame: 1,
    renderScale: 0.75,
    maxSamples: 0, // 0 = unlimited

    // Volumetrics & Optics overrides
    fogDensity: 0.14,
    fogG: 0.74,
    causticBoost: 1.6,
    iorScale: 1.0,
    dispersionScale: 1.0,

    // Camera & Thin-lens DOF
    fovDeg: 42.0,
    aperture: 0.015,
    focusDist: 5.0,
    navMode: 'orbit', // 'orbit' | 'fps'

    // Denoiser & Display
    denoiseOn: true,
    denoiseStrength: 1.0,
    splitWipe: 0, // 0..100%
    exposure: 1.15,
    toneMode: 0, // 0=ACES, 1=AgX, 2=Reinhard
    vignette: 0.16,

    // Progressive Accumulation Counters
    frameIdx: 0,
    totalSamples: 0,
    denoiseDirty: true,
    snapshotPending: false,

    // Render target dimensions
    canvasW: 0,
    canvasH: 0,
    renderW: 0,
    renderH: 0,

    // Telemetry
    fpsEma: 0,
    mraysEma: 0,
    gpuMsEma: -1,
    lastFrameTime: 0,
    lastHudTime: 0,
    lastSampleDisplayed: -1,
  };

  var cam = {
    pos: new Float32Array([0.15, 1.55, 4.65]),
    target: new Float32Array([-0.12, 0.82, -0.15]),
    yaw: 0.0,
    pitch: 0.0,
    radius: 4.8,
  };

  var input = {
    dragging: false,
    panMode: false,
    lastX: 0,
    lastY: 0,
    keys: Object.create(null),
  };

  // =========================================================================
  // WebGPU Resources
  // =========================================================================

  var gpu = {
    device: null,
    context: null,
    format: 'bgra8unorm',
    hasTimestamp: false,

    // Pipelines & Bind Group Layouts
    ptBGL: null,
    ptPipeline: null,
    denoiseBGL: null,
    denoisePipeline: null,
    dispBGL: null,
    dispPipeline: null,

    // Uniform & Scene Buffers
    ptUniformBuf: null,
    denoiseUniformBufs: [null, null, null],
    dispUniformBuf: null,
    primBuf: null,
    primBufBytes: 0,

    // Screen-sized STORAGE array<vec4<f32>> Buffers
    accumBuf: null,
    gbufNormBuf: null,
    gbufAlbedoBuf: null,
    denoisePingBuf: null,
    denoisePongBuf: null,
    bufPixels: 0,

    // Bind Groups
    ptBG: null,
    denoiseBGs: [null, null, null],
    dispBG: null,

    // Optional GPU Timestamp Query Resources
    querySet: null,
    queryResolveBuf: null,
    queryReadbackBuf: null,
    queryReadbackPending: false,
  };

  // =========================================================================
  // Toast & Status Helpers
  // =========================================================================

  var toastTimer = 0;

  function showToast(msg) {
    if (!dom.toast) return;
    dom.toast.textContent = msg;
    dom.toast.classList.add('show');
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      dom.toast.classList.remove('show');
    }, 1800);
  }

  function setStatus(text, kind) {
    if (dom.statusText) dom.statusText.textContent = text;
    if (dom.statusPill) {
      dom.statusPill.classList.remove('warn', 'err');
      if (kind === 'warn') dom.statusPill.classList.add('warn');
      if (kind === 'err') dom.statusPill.classList.add('err');
    }
  }

  function showFallback(title, desc, detail) {
    if (dom.fallbackTitle) dom.fallbackTitle.textContent = title;
    if (dom.fallbackDesc) dom.fallbackDesc.textContent = desc;
    if (dom.fallbackDetail) dom.fallbackDetail.textContent = detail || '';
    if (dom.fallbackOverlay) dom.fallbackOverlay.classList.add('visible');
    setStatus('WebGPU: Unavailable', 'err');
  }

  // =========================================================================
  // Camera Math (Zero-Alloc Helpers)
  // =========================================================================

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function setCameraFromLookAt(posArr, targetArr) {
    cam.pos[0] = posArr[0];
    cam.pos[1] = posArr[1];
    cam.pos[2] = posArr[2];
    cam.target[0] = targetArr[0];
    cam.target[1] = targetArr[1];
    cam.target[2] = targetArr[2];

    var dx = cam.pos[0] - cam.target[0];
    var dy = cam.pos[1] - cam.target[1];
    var dz = cam.pos[2] - cam.target[2];
    var r = Math.hypot(dx, dy, dz);
    cam.radius = Math.max(0.35, r);
    // Spherical offset from target to camera:
    // dx = r * cos(pitch) * sin(yaw), dy = r * sin(pitch), dz = r * cos(pitch) * cos(yaw)
    cam.pitch = Math.asin(clamp(dy / cam.radius, -0.995, 0.995));
    cam.yaw = Math.atan2(dx, dz);
    updateCameraBasis();
  }

  function syncPosFromOrbit() {
    var cp = Math.cos(cam.pitch);
    var sp = Math.sin(cam.pitch);
    var cy = Math.cos(cam.yaw);
    var sy = Math.sin(cam.yaw);
    cam.pos[0] = cam.target[0] + cam.radius * cp * sy;
    cam.pos[1] = cam.target[1] + cam.radius * sp;
    cam.pos[2] = cam.target[2] + cam.radius * cp * cy;
    updateCameraBasis();
  }

  function syncTargetFromFps() {
    var cp = Math.cos(cam.pitch);
    var sp = Math.sin(cam.pitch);
    var cy = Math.cos(cam.yaw);
    var sy = Math.sin(cam.yaw);
    // Forward points from pos -> target = -spherical(yaw, pitch)
    cam.target[0] = cam.pos[0] - cam.radius * cp * sy;
    cam.target[1] = cam.pos[1] - cam.radius * sp;
    cam.target[2] = cam.pos[2] - cam.radius * cp * cy;
    updateCameraBasis();
  }

  function updateCameraBasis() {
    var fx = cam.target[0] - cam.pos[0];
    var fy = cam.target[1] - cam.pos[1];
    var fz = cam.target[2] - cam.pos[2];
    var flen = Math.hypot(fx, fy, fz);
    if (flen < 1e-6) {
      camFwd[0] = 0.0;
      camFwd[1] = 0.0;
      camFwd[2] = -1.0;
    } else {
      camFwd[0] = fx / flen;
      camFwd[1] = fy / flen;
      camFwd[2] = fz / flen;
    }

    // right = normalize(cross(fwd, worldUp))
    var ux = 0.0, uy = 1.0, uz = 0.0;
    if (Math.abs(camFwd[1]) > 0.998) {
      uy = 0.0;
      uz = 1.0;
    }
    var rx = camFwd[1] * uz - camFwd[2] * uy;
    var ry = camFwd[2] * ux - camFwd[0] * uz;
    var rz = camFwd[0] * uy - camFwd[1] * ux;
    var rlen = Math.hypot(rx, ry, rz);
    if (rlen < 1e-6) {
      camRight[0] = 1.0;
      camRight[1] = 0.0;
      camRight[2] = 0.0;
    } else {
      camRight[0] = rx / rlen;
      camRight[1] = ry / rlen;
      camRight[2] = rz / rlen;
    }

    // up = cross(right, fwd)
    camUp[0] = camRight[1] * camFwd[2] - camRight[2] * camFwd[1];
    camUp[1] = camRight[2] * camFwd[0] - camRight[0] * camFwd[2];
    camUp[2] = camRight[0] * camFwd[1] - camRight[1] * camFwd[0];
  }

  function resetAccumulation() {
    state.frameIdx = 0;
    state.totalSamples = 0;
    state.denoiseDirty = true;
    updateHudSamplesImmediate();
  }

  // =========================================================================
  // HUD & UI Synchronization
  // =========================================================================

  function updateHudSamplesImmediate() {
    if (dom.hudSamples) {
      dom.hudSamples.textContent = 'SAMPLES: ' + state.totalSamples;
    }
    state.lastSampleDisplayed = state.totalSamples;
    if (dom.hudStateChip) {
      var capped = state.maxSamples > 0 && state.totalSamples >= state.maxSamples;
      dom.hudStateChip.textContent = capped ? 'CONVERGED' : 'ACCUMULATING';
      dom.hudStateChip.classList.toggle('converged', capped);
    }
  }

  function updateSplitGuide() {
    if (!dom.splitGuide) return;
    var show = state.denoiseOn && state.splitWipe > 0 && state.splitWipe < 100;
    dom.splitGuide.style.display = show ? 'block' : 'none';
    if (show) {
      dom.splitGuide.style.left = state.splitWipe + '%';
    }
  }

  function syncDenoiseButtons() {
    if (dom.btnDenoise) {
      dom.btnDenoise.textContent = state.denoiseOn ? 'Denoise: ON' : 'Denoise: OFF';
      dom.btnDenoise.classList.toggle('accent-ok', state.denoiseOn);
    }
    if (dom.ctrlDenoiseToggle) {
      dom.ctrlDenoiseToggle.checked = state.denoiseOn;
    }
    updateSplitGuide();
  }

  function setActiveSegment(container, attrName, valueStr) {
    if (!container) return;
    var btns = container.querySelectorAll('.seg-btn');
    for (var i = 0; i < btns.length; i++) {
      var b = btns[i];
      b.classList.toggle('active', b.getAttribute(attrName) === valueStr);
    }
  }

  function syncAllControlsFromState() {
    if (dom.ctrlMaxBounces) dom.ctrlMaxBounces.value = String(state.maxBounces);
    if (dom.valMaxBounces) dom.valMaxBounces.textContent = String(state.maxBounces);

    if (dom.ctrlSpp) dom.ctrlSpp.value = String(state.sppPerFrame);
    if (dom.valSpp) dom.valSpp.textContent = String(state.sppPerFrame);

    if (dom.valScale) dom.valScale.textContent = state.renderScale + '×';
    setActiveSegment(dom.segScale, 'data-scale', String(state.renderScale));

    if (dom.valMaxSamples) {
      dom.valMaxSamples.textContent = state.maxSamples === 0 ? 'Off' : String(state.maxSamples);
    }
    setActiveSegment(dom.segMaxSamples, 'data-max-samples', String(state.maxSamples));

    if (dom.ctrlFogDensity) dom.ctrlFogDensity.value = String(state.fogDensity);
    if (dom.valFogDensity) dom.valFogDensity.textContent = state.fogDensity.toFixed(3);

    if (dom.ctrlFogG) dom.ctrlFogG.value = String(state.fogG);
    if (dom.valFogG) dom.valFogG.textContent = state.fogG.toFixed(2);

    if (dom.ctrlCausticBoost) dom.ctrlCausticBoost.value = String(state.causticBoost);
    if (dom.valCausticBoost) dom.valCausticBoost.textContent = state.causticBoost.toFixed(2) + '×';

    if (dom.ctrlIorScale) dom.ctrlIorScale.value = String(state.iorScale);
    if (dom.valIorScale) dom.valIorScale.textContent = state.iorScale.toFixed(2) + '×';

    if (dom.ctrlDispersionScale) dom.ctrlDispersionScale.value = String(state.dispersionScale);
    if (dom.valDispersionScale) dom.valDispersionScale.textContent = state.dispersionScale.toFixed(2) + '×';

    if (dom.ctrlFov) dom.ctrlFov.value = String(Math.round(state.fovDeg));
    if (dom.valFov) dom.valFov.textContent = Math.round(state.fovDeg) + '°';

    if (dom.ctrlAperture) dom.ctrlAperture.value = String(state.aperture);
    if (dom.valAperture) dom.valAperture.textContent = state.aperture.toFixed(3);

    if (dom.ctrlFocusDist) dom.ctrlFocusDist.value = String(state.focusDist.toFixed(2));
    if (dom.valFocusDist) dom.valFocusDist.textContent = state.focusDist.toFixed(2) + ' m';

    if (dom.valNavMode) dom.valNavMode.textContent = state.navMode === 'orbit' ? 'Orbit' : 'FPS WASD';
    setActiveSegment(dom.segNav, 'data-nav', state.navMode);

    syncDenoiseButtons();

    if (dom.ctrlDenoiseStrength) dom.ctrlDenoiseStrength.value = String(state.denoiseStrength);
    if (dom.valDenoiseStrength) dom.valDenoiseStrength.textContent = state.denoiseStrength.toFixed(2);

    if (dom.ctrlSplitWipe) dom.ctrlSplitWipe.value = String(state.splitWipe);
    if (dom.valSplitWipe) dom.valSplitWipe.textContent = state.splitWipe + '%';

    if (dom.ctrlExposure) dom.ctrlExposure.value = String(state.exposure);
    if (dom.valExposure) dom.valExposure.textContent = state.exposure.toFixed(2) + ' EV';

    if (dom.valTonemap) dom.valTonemap.textContent = TONE_NAMES[state.toneMode] || 'ACES';
    setActiveSegment(dom.segTonemap, 'data-tonemap', String(state.toneMode));
  }

  // =========================================================================
  // Scene Loading & GPU Storage Upload
  // =========================================================================

  function populateSceneSelector() {
    if (!dom.sceneSelect || !Scenes || !Array.isArray(Scenes.SCENES)) return;
    dom.sceneSelect.innerHTML = '';
    for (var i = 0; i < Scenes.SCENES.length; i++) {
      var opt = document.createElement('option');
      opt.value = String(i);
      opt.textContent = Scenes.SCENES[i].title;
      dom.sceneSelect.appendChild(opt);
    }
  }

  function uploadScenePrimitives(scene) {
    if (!gpu.device || !scene || !scene.primFloatArray) return;
    var byteLen = Math.max(80, scene.primFloatArray.byteLength);
    var needRebuildBG = false;

    if (!gpu.primBuf || gpu.primBufBytes < byteLen) {
      if (gpu.primBuf) gpu.primBuf.destroy();
      gpu.primBuf = gpu.device.createBuffer({
        label: 'pt_primitives_storage',
        size: byteLen,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      gpu.primBufBytes = byteLen;
      needRebuildBG = true;
    }

    gpu.device.queue.writeBuffer(gpu.primBuf, 0, scene.primFloatArray);
    if (needRebuildBG && gpu.accumBuf) {
      rebuildBindGroups();
    }
  }

  function applySceneCamera(scene) {
    setCameraFromLookAt(scene.camera.pos, scene.camera.target);
    state.fovDeg = scene.camera.fovDeg;
    state.aperture = scene.camera.aperture;
    state.focusDist = scene.camera.focusDist;
  }

  function loadScene(idx) {
    var scene = Scenes.buildScene(idx);
    state.sceneIdx = idx;
    state.scene = scene;

    applySceneCamera(scene);

    // Sync scene's calibrated volumetric & optic defaults
    state.fogDensity = scene.env.fogDensity;
    state.fogG = scene.env.fogG;
    state.causticBoost = scene.env.causticBoost;
    state.exposure = scene.env.exposure;
    state.iorScale = 1.0;
    state.dispersionScale = 1.0;

    if (dom.sceneSelect) dom.sceneSelect.value = String(idx);
    if (dom.hudSceneTitle) dom.hudSceneTitle.textContent = scene.title;

    syncAllControlsFromState();
    uploadScenePrimitives(scene);
    resetAccumulation();
  }

  // =========================================================================
  // Screen-Sized Universal STORAGE Buffers & Bind Groups
  // =========================================================================

  function destroyScreenBuffers() {
    if (gpu.accumBuf) { gpu.accumBuf.destroy(); gpu.accumBuf = null; }
    if (gpu.gbufNormBuf) { gpu.gbufNormBuf.destroy(); gpu.gbufNormBuf = null; }
    if (gpu.gbufAlbedoBuf) { gpu.gbufAlbedoBuf.destroy(); gpu.gbufAlbedoBuf = null; }
    if (gpu.denoisePingBuf) { gpu.denoisePingBuf.destroy(); gpu.denoisePingBuf = null; }
    if (gpu.denoisePongBuf) { gpu.denoisePongBuf.destroy(); gpu.denoisePongBuf = null; }
    gpu.bufPixels = 0;
  }

  function rebuildBindGroups() {
    if (!gpu.device || !gpu.primBuf || !gpu.accumBuf) return;

    var PTB = Shaders.LAYOUTS.PT_BINDINGS;
    var DNB = Shaders.LAYOUTS.DENOISE_BINDINGS;
    var DSB = Shaders.LAYOUTS.DISPLAY_BINDINGS;

    gpu.ptBG = gpu.device.createBindGroup({
      label: 'bg_pathtrace',
      layout: gpu.ptBGL,
      entries: [
        { binding: PTB.UNIFORMS, resource: { buffer: gpu.ptUniformBuf } },
        { binding: PTB.PRIMS, resource: { buffer: gpu.primBuf } },
        { binding: PTB.ACCUM, resource: { buffer: gpu.accumBuf } },
        { binding: PTB.GBUF_NORM, resource: { buffer: gpu.gbufNormBuf } },
        { binding: PTB.GBUF_ALBEDO, resource: { buffer: gpu.gbufAlbedoBuf } },
      ],
    });

    // 3-iteration A-Trous ping-pong:
    // Pass 0 (step=1): accumBuf       -> denoisePingBuf
    // Pass 1 (step=2): denoisePingBuf -> denoisePongBuf
    // Pass 2 (step=4): denoisePongBuf -> denoisePingBuf
    var passSrc = [gpu.accumBuf, gpu.denoisePingBuf, gpu.denoisePongBuf];
    var passDst = [gpu.denoisePingBuf, gpu.denoisePongBuf, gpu.denoisePingBuf];

    for (var p = 0; p < 3; p++) {
      gpu.denoiseBGs[p] = gpu.device.createBindGroup({
        label: 'bg_atrous_pass_' + p,
        layout: gpu.denoiseBGL,
        entries: [
          { binding: DNB.UNIFORMS, resource: { buffer: gpu.denoiseUniformBufs[p] } },
          { binding: DNB.SRC_BUF, resource: { buffer: passSrc[p] } },
          { binding: DNB.GBUF_NORM, resource: { buffer: gpu.gbufNormBuf } },
          { binding: DNB.GBUF_ALBEDO, resource: { buffer: gpu.gbufAlbedoBuf } },
          { binding: DNB.DST_BUF, resource: { buffer: passDst[p] } },
        ],
      });
    }

    gpu.dispBG = gpu.device.createBindGroup({
      label: 'bg_display',
      layout: gpu.dispBGL,
      entries: [
        { binding: DSB.UNIFORMS, resource: { buffer: gpu.dispUniformBuf } },
        { binding: DSB.RAW_ACCUM, resource: { buffer: gpu.accumBuf } },
        { binding: DSB.DENOISED_BUF, resource: { buffer: gpu.denoisePingBuf } },
      ],
    });
  }

  function ensureScreenBuffers(w, h) {
    var pixels = Math.max(1, w * h);
    if (gpu.bufPixels === pixels && gpu.accumBuf) return;

    destroyScreenBuffers();
    var bytes = pixels * 16; // vec4<f32> = 16 bytes
    var usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

    gpu.accumBuf = gpu.device.createBuffer({ label: 'pt_accum_vec4', size: bytes, usage: usage });
    gpu.gbufNormBuf = gpu.device.createBuffer({ label: 'pt_gbuf_norm_vec4', size: bytes, usage: usage });
    gpu.gbufAlbedoBuf = gpu.device.createBuffer({ label: 'pt_gbuf_albedo_vec4', size: bytes, usage: usage });
    gpu.denoisePingBuf = gpu.device.createBuffer({ label: 'pt_denoise_ping_vec4', size: bytes, usage: usage });
    gpu.denoisePongBuf = gpu.device.createBuffer({ label: 'pt_denoise_pong_vec4', size: bytes, usage: usage });
    gpu.bufPixels = pixels;

    rebuildBindGroups();
  }

  function resizeViewport() {
    if (!dom.viewportStage || !dom.canvas) return;
    var rect = dom.viewportStage.getBoundingClientRect();
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var cw = Math.max(64, Math.floor(rect.width * dpr));
    var ch = Math.max(64, Math.floor(rect.height * dpr));

    var rw = Math.max(64, Math.floor(cw * state.renderScale));
    var rh = Math.max(64, Math.floor(ch * state.renderScale));

    var canvasChanged = cw !== state.canvasW || ch !== state.canvasH;
    var renderChanged = rw !== state.renderW || rh !== state.renderH;

    if (canvasChanged) {
      dom.canvas.width = cw;
      dom.canvas.height = ch;
      state.canvasW = cw;
      state.canvasH = ch;
    }

    if (renderChanged) {
      state.renderW = rw;
      state.renderH = rh;
      if (dom.hudRes) {
        dom.hudRes.textContent = rw + '×' + rh;
      }
      if (gpu.device) {
        ensureScreenBuffers(rw, rh);
      }
      resetAccumulation();
    }
  }

  // =========================================================================
  // Uniform Packers (100% Matched to Shaders.LAYOUTS Byte Offsets)
  // =========================================================================

  function writePTUniforms() {
    var s = state.scene;
    var env = s.env;
    var lgt = s.light;
    var aspect = state.renderW / Math.max(1, state.renderH);
    var tanHalfFov = Math.tan((state.fovDeg * Math.PI) / 360.0);

    var fbMin = env.fogBoundsMin;
    var fbMax = env.fogBoundsMax;
    var fogMaxDist = Math.max(
      12.0,
      Math.hypot(fbMax[0] - fbMin[0], fbMax[1] - fbMin[1], fbMax[2] - fbMin[2])
    );

    // 0: cam_pos (xyz = pos, w = aperture)
    ptF32[0] = cam.pos[0];
    ptF32[1] = cam.pos[1];
    ptF32[2] = cam.pos[2];
    ptF32[3] = state.aperture;

    // 16: cam_fwd (xyz = forward, w = focus_dist)
    ptF32[4] = camFwd[0];
    ptF32[5] = camFwd[1];
    ptF32[6] = camFwd[2];
    ptF32[7] = state.focusDist;

    // 32: cam_right (xyz = right, w = tan_half_fov)
    ptF32[8] = camRight[0];
    ptF32[9] = camRight[1];
    ptF32[10] = camRight[2];
    ptF32[11] = tanHalfFov;

    // 48: cam_up (xyz = up, w = aspect)
    ptF32[12] = camUp[0];
    ptF32[13] = camUp[1];
    ptF32[14] = camUp[2];
    ptF32[15] = aspect;

    // 64: dims_frame (u32: width, height, frame_idx, sample_base)
    ptU32[16] = state.renderW >>> 0;
    ptU32[17] = state.renderH >>> 0;
    ptU32[18] = state.frameIdx >>> 0;
    ptU32[19] = state.totalSamples >>> 0;

    // 80: pt_cfg (u32: max_bounces, spp_per_frame, prim_count, sky_mode)
    ptU32[20] = state.maxBounces >>> 0;
    ptU32[21] = state.sppPerFrame >>> 0;
    ptU32[22] = s.primCount >>> 0;
    ptU32[23] = (env.skyMode || 0) >>> 0;

    // 96: sun_dir (xyz = normalized sun dir, w = sun_intensity)
    ptF32[24] = env.sunDir[0];
    ptF32[25] = env.sunDir[1];
    ptF32[26] = env.sunDir[2];
    ptF32[27] = env.sunIntensity;

    // 112: sun_color (rgb = sun color, w = ior_override_scale)
    ptF32[28] = env.sunColor[0];
    ptF32[29] = env.sunColor[1];
    ptF32[30] = env.sunColor[2];
    ptF32[31] = state.iorScale;

    // 128: sky_zenith (rgb = zenith, w = dispersion_scale)
    ptF32[32] = env.skyZenith[0];
    ptF32[33] = env.skyZenith[1];
    ptF32[34] = env.skyZenith[2];
    ptF32[35] = state.dispersionScale;

    // 144: sky_horizon (rgb = horizon, w = caustic_boost)
    ptF32[36] = env.skyHorizon[0];
    ptF32[37] = env.skyHorizon[1];
    ptF32[38] = env.skyHorizon[2];
    ptF32[39] = state.causticBoost;

    // 160: fog_params (x = fog_density, y = fog_g, z = fog_max_dist, w = pad)
    ptF32[40] = state.fogDensity;
    ptF32[41] = state.fogG;
    ptF32[42] = fogMaxDist;
    ptF32[43] = 0.0;

    // 176: fog_color (rgb = fog scattering tint, w = pad)
    ptF32[44] = env.fogColor[0];
    ptF32[45] = env.fogColor[1];
    ptF32[46] = env.fogColor[2];
    ptF32[47] = 0.0;

    // 192: fog_min (xyz = fog box min, w = pad)
    ptF32[48] = fbMin[0];
    ptF32[49] = fbMin[1];
    ptF32[50] = fbMin[2];
    ptF32[51] = 0.0;

    // 208: fog_max (xyz = fog box max, w = pad)
    ptF32[52] = fbMax[0];
    ptF32[53] = fbMax[1];
    ptF32[54] = fbMax[2];
    ptF32[55] = 0.0;

    // 224: light_pos (xyz = spot/area light pos, w = light_radius)
    ptF32[56] = lgt.pos[0];
    ptF32[57] = lgt.pos[1];
    ptF32[58] = lgt.pos[2];
    ptF32[59] = lgt.radius;

    // 240: light_dir (xyz = normalized spot dir, w = cos_outer)
    ptF32[60] = lgt.dir[0];
    ptF32[61] = lgt.dir[1];
    ptF32[62] = lgt.dir[2];
    ptF32[63] = lgt.cosOuter;

    // 256: light_col (rgb = light color * intensity, w = cos_inner)
    ptF32[64] = lgt.color[0] * lgt.intensity;
    ptF32[65] = lgt.color[1] * lgt.intensity;
    ptF32[66] = lgt.color[2] * lgt.intensity;
    ptF32[67] = lgt.cosInner;

    gpu.device.queue.writeBuffer(gpu.ptUniformBuf, 0, ptRaw);
  }

  function writeDenoiseUniforms(samplesAfterPass) {
    // Gently tighten color sigma as progressive Monte Carlo samples converge
    var sampleScale = clamp(2.15 / Math.pow(Math.max(1, samplesAfterPass), 0.26), 0.42, 1.35);
    var str = state.denoiseStrength;
    var blend = clamp(str, 0.0, 1.0);
    var geomScale = 0.65 + 0.35 * Math.min(str, 2.0);
    var passDecay = [1.0, 0.85, 0.72];

    for (var p = 0; p < 3; p++) {
      // 0..12 (u32): width, height, step_size, pass_idx
      denoiseU32[0] = state.renderW >>> 0;
      denoiseU32[1] = state.renderH >>> 0;
      denoiseU32[2] = ATROUS_STEPS[p] >>> 0;
      denoiseU32[3] = p >>> 0;

      // 16..28 (f32): sigma_color, sigma_norm, sigma_depth, strength
      denoiseF32[4] = 0.24 * str * sampleScale * passDecay[p];
      denoiseF32[5] = 0.22 * geomScale;
      denoiseF32[6] = 0.08 * geomScale;
      denoiseF32[7] = blend;

      gpu.device.queue.writeBuffer(gpu.denoiseUniformBufs[p], 0, denoiseRaw);
    }
  }

  function writeDisplayUniforms() {
    // 0..12 (u32): width, height, tone_mode, denoise_on
    dispU32[0] = state.renderW >>> 0;
    dispU32[1] = state.renderH >>> 0;
    dispU32[2] = state.toneMode >>> 0;
    dispU32[3] = state.denoiseOn ? 1 : 0;

    // 16..28 (f32): exposure, split_x, vignette, pad
    dispF32[4] = state.exposure;
    dispF32[5] = state.splitWipe * 0.01;
    dispF32[6] = state.vignette;
    dispF32[7] = 0.0;

    gpu.device.queue.writeBuffer(gpu.dispUniformBuf, 0, dispRaw);
  }

  // =========================================================================
  // Keyboard WASD / QE Fly Camera Update
  // =========================================================================

  function updateKeyboardNavigation(dtSec) {
    var k = input.keys;
    var fwdIn = (k.KeyW || k.ArrowUp ? 1 : 0) - (k.KeyS || k.ArrowDown ? 1 : 0);
    var rightIn = (k.KeyD || k.ArrowRight ? 1 : 0) - (k.KeyA || k.ArrowLeft ? 1 : 0);
    var upIn = (k.KeyE || k.Space ? 1 : 0) - (k.KeyQ || k.ControlLeft ? 1 : 0);

    if (fwdIn === 0 && rightIn === 0 && upIn === 0) return false;

    var speed = (k.ShiftLeft || k.ShiftRight ? 6.0 : 2.6) * Math.min(dtSec, 0.1);
    var mx = (camFwd[0] * fwdIn + camRight[0] * rightIn) * speed;
    var my = (camFwd[1] * fwdIn + camRight[1] * rightIn + upIn) * speed;
    var mz = (camFwd[2] * fwdIn + camRight[2] * rightIn) * speed;

    cam.pos[0] += mx;
    cam.pos[1] += my;
    cam.pos[2] += mz;
    cam.target[0] += mx;
    cam.target[1] += my;
    cam.target[2] += mz;
    updateCameraBasis();
    return true;
  }

  // =========================================================================
  // WebGPU Initialization & Shader Compilation Validation
  // =========================================================================

  async function initWebGPU() {
    if (!Scenes || !Shaders) {
      showFallback(
        'Missing Engine Modules',
        'Required scripts (scenes.js / shaders.js) failed to load.',
        'Scenes=' + Boolean(Scenes) + ', Shaders=' + Boolean(Shaders)
      );
      return false;
    }

    if (!navigator.gpu) {
      showFallback(
        'WebGPU Not Supported',
        'Your browser does not expose navigator.gpu. Try Chrome 113+, Edge 113+, Safari 18+, or Firefox Nightly with WebGPU enabled.',
        'navigator.gpu is undefined'
      );
      return false;
    }

    var adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      showFallback(
        'No WebGPU Adapter Found',
        'Unable to acquire a WebGPU graphics adapter on this device.',
        'requestAdapter() returned null'
      );
      return false;
    }

    gpu.hasTimestamp = adapter.features.has('timestamp-query');
    var requiredFeatures = gpu.hasTimestamp ? ['timestamp-query'] : [];

    try {
      gpu.device = await adapter.requestDevice({ requiredFeatures: requiredFeatures });
    } catch (err) {
      gpu.hasTimestamp = false;
      gpu.device = await adapter.requestDevice();
    }

    gpu.device.addEventListener('uncapturederror', function (ev) {
      var msg = ev && ev.error ? ev.error.message : 'Unknown GPU error';
      console.error('[FlintPT WebGPU Error]', msg);
      setStatus('WebGPU Error: see console', 'err');
    });

    gpu.device.lost.then(function (info) {
      console.error('[FlintPT WebGPU Lost]', info.message);
      setStatus('WebGPU Device Lost', 'err');
    });

    gpu.context = dom.canvas.getContext('webgpu');
    if (!gpu.context) {
      showFallback(
        'WebGPU Context Failed',
        'Could not create a WebGPU canvas context.',
        'canvas.getContext("webgpu") returned null'
      );
      return false;
    }

    gpu.format = navigator.gpu.getPreferredCanvasFormat();
    gpu.context.configure({
      device: gpu.device,
      format: gpu.format,
      alphaMode: 'opaque',
    });

    // Compile all 3 WGSL shader modules and inspect Tint compilation messages
    var ptMod = gpu.device.createShaderModule({
      label: 'wgsl_pathtrace_compute',
      code: Shaders.PATHTRACE_COMPUTE_WGSL,
    });
    var denMod = gpu.device.createShaderModule({
      label: 'wgsl_atrous_denoise',
      code: Shaders.ATROUS_DENOISE_COMPUTE_WGSL,
    });
    var dispMod = gpu.device.createShaderModule({
      label: 'wgsl_display_tonemap',
      code: Shaders.DISPLAY_TONEMAP_WGSL,
    });

    var infos = await Promise.all([
      ptMod.getCompilationInfo(),
      denMod.getCompilationInfo(),
      dispMod.getCompilationInfo(),
    ]);

    var modNames = ['PATHTRACE_COMPUTE_WGSL', 'ATROUS_DENOISE_COMPUTE_WGSL', 'DISPLAY_TONEMAP_WGSL'];
    var errorLines = [];
    var warnCount = 0;
    for (var m = 0; m < infos.length; m++) {
      var msgs = infos[m].messages || [];
      for (var j = 0; j < msgs.length; j++) {
        var msg = msgs[j];
        if (msg.type === 'error') {
          errorLines.push(modNames[m] + ':' + msg.lineNum + ':' + msg.linePos + ' ' + msg.message);
        } else if (msg.type === 'warning') {
          warnCount++;
          console.warn('[Tint Warning]', modNames[m], msg.lineNum, msg.message);
        }
      }
    }

    if (errorLines.length > 0) {
      console.error('[FlintPT Tint Errors]\n' + errorLines.join('\n'));
      setStatus('WebGPU Tint: ' + errorLines.length + ' Error(s)', 'err');
      showFallback(
        'WGSL Shader Compilation Failed',
        'Tint reported ' + errorLines.length + ' error(s) while compiling WebGPU shaders.',
        errorLines.join('\n')
      );
      return false;
    }

    setStatus(
      warnCount > 0 ? 'WebGPU Tint: 0 Errors (' + warnCount + ' warn)' : 'WebGPU Tint: 0 Errors',
      warnCount > 0 ? 'warn' : 'ok'
    );

    // Explicit Bind Group Layouts matching Shaders.LAYOUTS
    var PTB = Shaders.LAYOUTS.PT_BINDINGS;
    var DNB = Shaders.LAYOUTS.DENOISE_BINDINGS;
    var DSB = Shaders.LAYOUTS.DISPLAY_BINDINGS;
    var EP = Shaders.LAYOUTS.ENTRY_POINTS;

    gpu.ptBGL = gpu.device.createBindGroupLayout({
      label: 'bgl_pathtrace',
      entries: [
        { binding: PTB.UNIFORMS, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: PTB.PRIMS, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: PTB.ACCUM, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: PTB.GBUF_NORM, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: PTB.GBUF_ALBEDO, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    gpu.denoiseBGL = gpu.device.createBindGroupLayout({
      label: 'bgl_atrous',
      entries: [
        { binding: DNB.UNIFORMS, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: DNB.SRC_BUF, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: DNB.GBUF_NORM, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: DNB.GBUF_ALBEDO, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: DNB.DST_BUF, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    gpu.dispBGL = gpu.device.createBindGroupLayout({
      label: 'bgl_display',
      entries: [
        { binding: DSB.UNIFORMS, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: DSB.RAW_ACCUM, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: DSB.DENOISED_BUF, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });

    // Compute & Render Pipelines
    gpu.ptPipeline = gpu.device.createComputePipeline({
      label: 'pipe_pathtrace',
      layout: gpu.device.createPipelineLayout({ bindGroupLayouts: [gpu.ptBGL] }),
      compute: { module: ptMod, entryPoint: EP.pathtrace },
    });

    gpu.denoisePipeline = gpu.device.createComputePipeline({
      label: 'pipe_atrous',
      layout: gpu.device.createPipelineLayout({ bindGroupLayouts: [gpu.denoiseBGL] }),
      compute: { module: denMod, entryPoint: EP.denoise },
    });

    gpu.dispPipeline = gpu.device.createRenderPipeline({
      label: 'pipe_display',
      layout: gpu.device.createPipelineLayout({ bindGroupLayouts: [gpu.dispBGL] }),
      vertex: { module: dispMod, entryPoint: EP.display_vs },
      fragment: {
        module: dispMod,
        entryPoint: EP.display_fs,
        targets: [{ format: gpu.format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    // Uniform Buffers
    gpu.ptUniformBuf = gpu.device.createBuffer({
      label: 'u_pathtrace',
      size: PT_UNIFORMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    for (var p = 0; p < 3; p++) {
      gpu.denoiseUniformBufs[p] = gpu.device.createBuffer({
        label: 'u_denoise_pass_' + p,
        size: DENOISE_UNIFORMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }

    gpu.dispUniformBuf = gpu.device.createBuffer({
      label: 'u_display',
      size: DISPLAY_UNIFORMS_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Optional GPU Timestamp Query Pool
    if (gpu.hasTimestamp) {
      try {
        gpu.querySet = gpu.device.createQuerySet({ type: 'timestamp', count: 2 });
        gpu.queryResolveBuf = gpu.device.createBuffer({
          label: 'ts_resolve',
          size: 16,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        gpu.queryReadbackBuf = gpu.device.createBuffer({
          label: 'ts_readback',
          size: 16,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
      } catch (e) {
        gpu.hasTimestamp = false;
        gpu.querySet = null;
      }
    }

    return true;
  }

  // =========================================================================
  // PNG Snapshot Export (Captured Immediately After Queue Submit)
  // =========================================================================

  function captureSnapshotPNG() {
    try {
      var dataUrl = dom.canvas.toDataURL('image/png');
      var link = document.createElement('a');
      var sceneId = state.scene ? state.scene.id : 'scene';
      link.download = 'flint-pt-' + sceneId + '-' + state.totalSamples + 'spp.png';
      link.href = dataUrl;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      showToast('Saved PNG (' + state.totalSamples + ' spp)');
    } catch (err) {
      console.error('[FlintPT Snapshot Error]', err);
      showToast('Snapshot failed');
    }
  }

  // =========================================================================
  // Main Zero-Alloc Render Loop
  // =========================================================================

  function renderFrame(nowMs) {
    requestAnimationFrame(renderFrame);

    if (!gpu.device || !state.scene || !gpu.ptBG || !gpu.dispBG) return;

    var dtMs = state.lastFrameTime > 0 ? Math.max(0.5, nowMs - state.lastFrameTime) : 16.67;
    state.lastFrameTime = nowMs;
    var dtSec = dtMs * 0.001;

    if (updateKeyboardNavigation(dtSec)) {
      resetAccumulation();
    }

    var capped = state.maxSamples > 0 && state.totalSamples >= state.maxSamples;
    var runPT = !capped;
    var samplesNext = runPT ? state.totalSamples + state.sppPerFrame : state.totalSamples;
    var runDenoise = state.denoiseOn && (runPT || state.denoiseDirty);

    if (runPT) {
      writePTUniforms();
    }
    if (runDenoise) {
      writeDenoiseUniforms(Math.max(1, samplesNext));
    }
    writeDisplayUniforms();

    var wgX = (state.renderW + 7) >>> 3;
    var wgY = (state.renderH + 7) >>> 3;
    var recordTimestamps = gpu.hasTimestamp && gpu.querySet && !gpu.queryReadbackPending && (runPT || runDenoise);

    var encoder = gpu.device.createCommandEncoder({ label: 'flint_pt_frame' });

    // Pass 1: Progressive Monte Carlo Path Tracing Compute
    if (runPT) {
      var ptPassDesc = { label: 'pass_pathtrace' };
      if (recordTimestamps) {
        ptPassDesc.timestampWrites = runDenoise
          ? { querySet: gpu.querySet, beginningOfPassWriteIndex: 0 }
          : { querySet: gpu.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
      }
      var ptPass = encoder.beginComputePass(ptPassDesc);
      ptPass.setPipeline(gpu.ptPipeline);
      ptPass.setBindGroup(0, gpu.ptBG);
      ptPass.dispatchWorkgroups(wgX, wgY, 1);
      ptPass.end();
    }

    // Pass 2: 3-Iteration A-Trous Edge-Avoiding Wavelet Denoiser (step = 1, 2, 4)
    if (runDenoise) {
      for (var p = 0; p < 3; p++) {
        var dnPassDesc = { label: 'pass_atrous_' + p };
        if (recordTimestamps) {
          if (!runPT && p === 0) {
            dnPassDesc.timestampWrites = { querySet: gpu.querySet, beginningOfPassWriteIndex: 0 };
          } else if (p === 2) {
            dnPassDesc.timestampWrites = { querySet: gpu.querySet, endOfPassWriteIndex: 1 };
          }
        }
        var dnPass = encoder.beginComputePass(dnPassDesc);
        dnPass.setPipeline(gpu.denoisePipeline);
        dnPass.setBindGroup(0, gpu.denoiseBGs[p]);
        dnPass.dispatchWorkgroups(wgX, wgY, 1);
        dnPass.end();
      }
      state.denoiseDirty = false;
    }

    if (recordTimestamps) {
      encoder.resolveQuerySet(gpu.querySet, 0, 2, gpu.queryResolveBuf, 0);
      encoder.copyBufferToBuffer(gpu.queryResolveBuf, 0, gpu.queryReadbackBuf, 0, 16);
    }

    // Pass 3: Fullscreen Triangle Display + A/B Split Wipe + Filmic Tone Mapping
    var swapView = gpu.context.getCurrentTexture().createView();
    var dispPass = encoder.beginRenderPass({
      label: 'pass_display',
      colorAttachments: [
        {
          view: swapView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.03, g: 0.04, b: 0.07, a: 1.0 },
        },
      ],
    });
    dispPass.setPipeline(gpu.dispPipeline);
    dispPass.setBindGroup(0, gpu.dispBG);
    dispPass.draw(3, 1, 0, 0);
    dispPass.end();

    gpu.device.queue.submit([encoder.finish()]);

    if (state.snapshotPending) {
      state.snapshotPending = false;
      captureSnapshotPNG();
    }

    if (recordTimestamps) {
      gpu.queryReadbackPending = true;
      gpu.queryReadbackBuf.mapAsync(GPUMapMode.READ).then(function () {
        var range = gpu.queryReadbackBuf.getMappedRange();
        var ts = new BigUint64Array(range);
        var diffNs = Number(ts[1] - ts[0]);
        gpu.queryReadbackBuf.unmap();
        gpu.queryReadbackPending = false;
        if (diffNs > 0 && diffNs < 5e9) {
          var ms = diffNs * 1e-6;
          state.gpuMsEma = state.gpuMsEma < 0 ? ms : state.gpuMsEma * 0.85 + ms * 0.15;
        }
      }).catch(function () {
        gpu.queryReadbackPending = false;
      });
    }

    if (runPT) {
      state.frameIdx += 1;
      state.totalSamples = samplesNext;
    }

    // Telemetry Smoothing & HUD Updates
    var instFps = 1000.0 / dtMs;
    state.fpsEma = state.fpsEma === 0 ? instFps : state.fpsEma * 0.88 + instFps * 0.12;

    if (runPT) {
      // Primary + multi-bounce + NEE shadow rays per pixel
      var raysPerSample = 1.0 + 1.35 * Math.min(state.maxBounces, 8);
      var raysFrame = state.renderW * state.renderH * state.sppPerFrame * raysPerSample;
      var effSec = state.gpuMsEma > 0.05 ? state.gpuMsEma * 0.001 : dtSec;
      var instMrays = (raysFrame / Math.max(effSec, 1e-4)) * 1e-6;
      state.mraysEma = state.mraysEma === 0 ? instMrays : state.mraysEma * 0.85 + instMrays * 0.15;
    }

    // Update live SAMPLES counter every frame it increments
    if (state.totalSamples !== state.lastSampleDisplayed) {
      updateHudSamplesImmediate();
    }

    // Throttle secondary telemetry text updates to ~10 Hz
    if (nowMs - state.lastHudTime >= 100) {
      state.lastHudTime = nowMs;
      if (dom.hudFps) dom.hudFps.textContent = String(Math.round(state.fpsEma));
      if (dom.hudMrays) {
        dom.hudMrays.textContent = runPT ? state.mraysEma.toFixed(1) : '0.0';
      }
      if (dom.hudGpuMs) {
        dom.hudGpuMs.textContent = state.gpuMsEma >= 0 ? state.gpuMsEma.toFixed(2) : 'N/A';
      }
    }
  }

  // =========================================================================
  // UI & Pointer / Keyboard Event Wiring
  // =========================================================================

  function bindEvents() {
    // Scene selector
    if (dom.sceneSelect) {
      dom.sceneSelect.addEventListener('change', function () {
        var idx = parseInt(dom.sceneSelect.value, 10) || 0;
        loadScene(idx);
      });
    }

    // Topbar actions
    if (dom.btnDenoise) {
      dom.btnDenoise.addEventListener('click', function () {
        state.denoiseOn = !state.denoiseOn;
        state.denoiseDirty = true;
        syncDenoiseButtons();
      });
    }

    if (dom.btnResetSamples) {
      dom.btnResetSamples.addEventListener('click', function () {
        resetAccumulation();
        showToast('Samples reset');
      });
    }

    if (dom.btnSnapshot) {
      dom.btnSnapshot.addEventListener('click', function () {
        state.snapshotPending = true;
      });
    }

    if (dom.btnResetCam) {
      dom.btnResetCam.addEventListener('click', function () {
        if (!state.scene) return;
        applySceneCamera(state.scene);
        syncAllControlsFromState();
        resetAccumulation();
        showToast('Camera reset');
      });
    }

    if (dom.btnInspector) {
      dom.btnInspector.addEventListener('click', function () {
        var collapsed = dom.inspector.classList.toggle('collapsed');
        dom.btnInspector.classList.toggle('active', !collapsed);
        setTimeout(resizeViewport, 230);
      });
    }

    // Path Tracing controls
    if (dom.ctrlMaxBounces) {
      dom.ctrlMaxBounces.addEventListener('input', function () {
        state.maxBounces = parseInt(dom.ctrlMaxBounces.value, 10);
        dom.valMaxBounces.textContent = String(state.maxBounces);
        resetAccumulation();
      });
    }

    if (dom.ctrlSpp) {
      dom.ctrlSpp.addEventListener('input', function () {
        state.sppPerFrame = parseInt(dom.ctrlSpp.value, 10);
        dom.valSpp.textContent = String(state.sppPerFrame);
      });
    }

    if (dom.segScale) {
      dom.segScale.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.seg-btn');
        if (!btn) return;
        var val = parseFloat(btn.getAttribute('data-scale'));
        if (!isFinite(val) || val === state.renderScale) return;
        state.renderScale = val;
        dom.valScale.textContent = val + '×';
        setActiveSegment(dom.segScale, 'data-scale', String(val));
        resizeViewport();
      });
    }

    if (dom.segMaxSamples) {
      dom.segMaxSamples.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.seg-btn');
        if (!btn) return;
        var val = parseInt(btn.getAttribute('data-max-samples'), 10);
        state.maxSamples = val;
        dom.valMaxSamples.textContent = val === 0 ? 'Off' : String(val);
        setActiveSegment(dom.segMaxSamples, 'data-max-samples', String(val));
        updateHudSamplesImmediate();
      });
    }

    // Volumetrics & Optics controls
    if (dom.ctrlFogDensity) {
      dom.ctrlFogDensity.addEventListener('input', function () {
        state.fogDensity = parseFloat(dom.ctrlFogDensity.value);
        dom.valFogDensity.textContent = state.fogDensity.toFixed(3);
        resetAccumulation();
      });
    }

    if (dom.ctrlFogG) {
      dom.ctrlFogG.addEventListener('input', function () {
        state.fogG = parseFloat(dom.ctrlFogG.value);
        dom.valFogG.textContent = state.fogG.toFixed(2);
        resetAccumulation();
      });
    }

    if (dom.ctrlCausticBoost) {
      dom.ctrlCausticBoost.addEventListener('input', function () {
        state.causticBoost = parseFloat(dom.ctrlCausticBoost.value);
        dom.valCausticBoost.textContent = state.causticBoost.toFixed(2) + '×';
        resetAccumulation();
      });
    }

    if (dom.ctrlIorScale) {
      dom.ctrlIorScale.addEventListener('input', function () {
        state.iorScale = parseFloat(dom.ctrlIorScale.value);
        dom.valIorScale.textContent = state.iorScale.toFixed(2) + '×';
        resetAccumulation();
      });
    }

    if (dom.ctrlDispersionScale) {
      dom.ctrlDispersionScale.addEventListener('input', function () {
        state.dispersionScale = parseFloat(dom.ctrlDispersionScale.value);
        dom.valDispersionScale.textContent = state.dispersionScale.toFixed(2) + '×';
        resetAccumulation();
      });
    }

    // Camera & DOF controls
    if (dom.ctrlFov) {
      dom.ctrlFov.addEventListener('input', function () {
        state.fovDeg = parseFloat(dom.ctrlFov.value);
        dom.valFov.textContent = Math.round(state.fovDeg) + '°';
        resetAccumulation();
      });
    }

    if (dom.ctrlAperture) {
      dom.ctrlAperture.addEventListener('input', function () {
        state.aperture = parseFloat(dom.ctrlAperture.value);
        dom.valAperture.textContent = state.aperture.toFixed(3);
        resetAccumulation();
      });
    }

    if (dom.ctrlFocusDist) {
      dom.ctrlFocusDist.addEventListener('input', function () {
        state.focusDist = parseFloat(dom.ctrlFocusDist.value);
        dom.valFocusDist.textContent = state.focusDist.toFixed(2) + ' m';
        resetAccumulation();
      });
    }

    if (dom.segNav) {
      dom.segNav.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.seg-btn');
        if (!btn) return;
        var mode = btn.getAttribute('data-nav');
        if (mode !== 'orbit' && mode !== 'fps') return;
        state.navMode = mode;
        dom.valNavMode.textContent = mode === 'orbit' ? 'Orbit' : 'FPS WASD';
        setActiveSegment(dom.segNav, 'data-nav', mode);
      });
    }

    // Denoiser & Tone Map controls (interactive without clearing samples!)
    if (dom.ctrlDenoiseToggle) {
      dom.ctrlDenoiseToggle.addEventListener('change', function () {
        state.denoiseOn = dom.ctrlDenoiseToggle.checked;
        state.denoiseDirty = true;
        syncDenoiseButtons();
      });
    }

    if (dom.ctrlDenoiseStrength) {
      dom.ctrlDenoiseStrength.addEventListener('input', function () {
        state.denoiseStrength = parseFloat(dom.ctrlDenoiseStrength.value);
        dom.valDenoiseStrength.textContent = state.denoiseStrength.toFixed(2);
        state.denoiseDirty = true;
      });
    }

    if (dom.ctrlSplitWipe) {
      dom.ctrlSplitWipe.addEventListener('input', function () {
        state.splitWipe = parseInt(dom.ctrlSplitWipe.value, 10);
        dom.valSplitWipe.textContent = state.splitWipe + '%';
        updateSplitGuide();
      });
    }

    if (dom.ctrlExposure) {
      dom.ctrlExposure.addEventListener('input', function () {
        state.exposure = parseFloat(dom.ctrlExposure.value);
        dom.valExposure.textContent = state.exposure.toFixed(2) + ' EV';
      });
    }

    if (dom.segTonemap) {
      dom.segTonemap.addEventListener('click', function (ev) {
        var btn = ev.target.closest('.seg-btn');
        if (!btn) return;
        var mode = parseInt(btn.getAttribute('data-tonemap'), 10);
        state.toneMode = mode;
        dom.valTonemap.textContent = TONE_NAMES[mode] || 'ACES';
        setActiveSegment(dom.segTonemap, 'data-tonemap', String(mode));
      });
    }

    // Canvas Pointer Navigation (Orbit / Pan / FPS Look / Scroll Zoom)
    dom.canvas.addEventListener('contextmenu', function (ev) {
      ev.preventDefault();
    });

    dom.canvas.addEventListener('pointerdown', function (ev) {
      input.dragging = true;
      input.panMode = ev.button === 1 || ev.button === 2 || ev.shiftKey;
      input.lastX = ev.clientX;
      input.lastY = ev.clientY;
      dom.canvas.setPointerCapture(ev.pointerId);
    });

    dom.canvas.addEventListener('pointermove', function (ev) {
      if (!input.dragging) return;
      var dx = ev.clientX - input.lastX;
      var dy = ev.clientY - input.lastY;
      input.lastX = ev.clientX;
      input.lastY = ev.clientY;
      if (dx === 0 && dy === 0) return;

      if (input.panMode) {
        var panScale = cam.radius * 0.0018;
        var px = (-dx * camRight[0] + dy * camUp[0]) * panScale;
        var py = (-dx * camRight[1] + dy * camUp[1]) * panScale;
        var pz = (-dx * camRight[2] + dy * camUp[2]) * panScale;
        cam.pos[0] += px;
        cam.pos[1] += py;
        cam.pos[2] += pz;
        cam.target[0] += px;
        cam.target[1] += py;
        cam.target[2] += pz;
        updateCameraBasis();
      } else if (state.navMode === 'fps') {
        cam.yaw -= dx * 0.0045;
        cam.pitch = clamp(cam.pitch + dy * 0.0045, -1.52, 1.52);
        syncTargetFromFps();
      } else {
        cam.yaw -= dx * 0.0055;
        cam.pitch = clamp(cam.pitch + dy * 0.0055, -1.50, 1.50);
        syncPosFromOrbit();
      }
      resetAccumulation();
    });

    function endDrag(ev) {
      if (!input.dragging) return;
      input.dragging = false;
      try {
        dom.canvas.releasePointerCapture(ev.pointerId);
      } catch (e) {
        // ignore
      }
    }

    dom.canvas.addEventListener('pointerup', endDrag);
    dom.canvas.addEventListener('pointercancel', endDrag);

    dom.canvas.addEventListener('wheel', function (ev) {
      ev.preventDefault();
      var delta = clamp(ev.deltaY, -240, 240);
      if (state.navMode === 'fps') {
        var step = -delta * 0.0045;
        cam.pos[0] += camFwd[0] * step;
        cam.pos[1] += camFwd[1] * step;
        cam.pos[2] += camFwd[2] * step;
        cam.target[0] += camFwd[0] * step;
        cam.target[1] += camFwd[1] * step;
        cam.target[2] += camFwd[2] * step;
        updateCameraBasis();
      } else {
        var zoomFactor = Math.exp(delta * 0.0012);
        cam.radius = clamp(cam.radius * zoomFactor, 0.45, 36.0);
        syncPosFromOrbit();
      }
      resetAccumulation();
    }, { passive: false });

    // Keyboard Controls & Shortcuts
    window.addEventListener('keydown', function (ev) {
      var tag = ev.target && ev.target.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

      if (ev.code === 'Space' || ev.code.indexOf('Arrow') === 0) {
        ev.preventDefault();
      }
      input.keys[ev.code] = true;

      if (ev.code === 'KeyR') {
        if (state.scene) {
          applySceneCamera(state.scene);
          syncAllControlsFromState();
          resetAccumulation();
          showToast('Camera reset');
        }
      } else if (ev.code === 'KeyD' && ev.altKey) {
        state.denoiseOn = !state.denoiseOn;
        state.denoiseDirty = true;
        syncDenoiseButtons();
      } else if (ev.code === 'KeyI') {
        var collapsed = dom.inspector.classList.toggle('collapsed');
        dom.btnInspector.classList.toggle('active', !collapsed);
        setTimeout(resizeViewport, 230);
      } else if (ev.code >= 'Digit1' && ev.code <= 'Digit5') {
        var sIdx = parseInt(ev.code.charAt(5), 10) - 1;
        if (sIdx >= 0 && sIdx < Scenes.SCENES.length) {
          loadScene(sIdx);
        }
      }
    });

    window.addEventListener('keyup', function (ev) {
      input.keys[ev.code] = false;
    });

    window.addEventListener('blur', function () {
      var codes = Object.keys(input.keys);
      for (var i = 0; i < codes.length; i++) {
        input.keys[codes[i]] = false;
      }
    });

    // Resize Observer
    if (typeof ResizeObserver !== 'undefined') {
      var ro = new ResizeObserver(function () {
        resizeViewport();
      });
      ro.observe(dom.viewportStage);
    } else {
      window.addEventListener('resize', resizeViewport);
    }
  }

  // =========================================================================
  // Boot
  // =========================================================================

  async function boot() {
    populateSceneSelector();
    bindEvents();

    var ok = await initWebGPU();
    if (!ok) return;

    resizeViewport();
    loadScene(0);
    requestAnimationFrame(renderFrame);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
