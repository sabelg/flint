// Flint Uspace — WebGPU Streaming 3D Voxel Splat Renderer & Proactive Spatial QA Studio
// Zero external dependencies. Strict Tint-compliant WebGPU + Causal Spatial UI.

import {
  m4Identity,
  m4Mul,
  m4Perspective,
  m4LookAt,
  v3Add,
  v3Sub,
  v3Scale,
  v3Norm,
  v3Dist,
  ROOM_OBJECTS,
  STREAM_CONFIG,
  createStreamGenerator,
} from './scene_stream.js';

import {
  STATES,
  STATE_NAMES,
  PRESET_QUESTIONS,
  createUspaceSession,
} from './fusion_qa.js';

import {
  exportPLY,
  exportTUM,
  exportGLB,
} from './exporters.js';

import {
  BG_WGSL,
  FLOOR_WGSL,
  POINT_WGSL,
  LINE_WGSL,
} from './shaders.js';

// ==================== CONSTANTS & BUFFER HEADROOM ====================
const MAX_POINTS = 120000;
const MAX_LINE_VERTS = 32000;
const AUTO_STEP_MS = 400; // ~2.5 causal frames/sec for smooth first-time demo
const DEMO_AUTO_QUESTION = 'How far is the lamp from me?';
const MSAA_SAMPLES = 4;

// ==================== APPLICATION STATE ====================
const state = {
  gpuReady: false,
  gpuError: null,
  playing: true,
  lastAutoStepMs: 0,
  autoAskedDemo: false,
  colorMode: 0, // 0=RGB, 1=Depth Turbo, 2=Frame Age, 3=Height
  cameraMode: 'orbit', // 'orbit' | 'follow' | 'top'
  voxelSize: 0.03,
  filters: {
    flying: true,
    outliers: true,
    frustums: true,
    bboxes: true,
    ray: true,
  },
  // Camera orbit parameters (smooth damped)
  cam: {
    yaw: 0.68,
    pitch: 0.48,
    dist: 7.4,
    focus: [0.0, 0.90, 0.0],
    goalYaw: 0.68,
    goalPitch: 0.48,
    goalDist: 7.4,
    goalFocus: [0.0, 0.90, 0.0],
    eye: [4.6, 4.1, 5.1],
    right: [1, 0, 0],
    up: [0, 1, 0],
    fwd: [0, 0, -1],
  },
  // Scene stats & GPU upload tracking
  pointCount: 0,
  lineVertCount: 0,
  minY: 0.0,
  maxY: 2.6,
  lastUploadedPointRef: null,
  lastUploadedPointCount: -1,
  lastPipFrameIdx: -1,
  lastQaLogLen: 0,
  calloutDismissedIdx: -1,
  fps: 0,
  fpsFrames: 0,
  fpsLastMs: performance.now(),
  startTimeMs: performance.now(),
  snapshot: null,
};

// CPU staging buffers (zero per-frame GC allocations)
const pointStaging = new Float32Array(MAX_POINTS * 8);
const lineStaging = new Float32Array(MAX_LINE_VERTS * 7);
const uBgData = new Float32Array(4);
const uFloorData = new Float32Array(24);
const uPointData = new Float32Array(32);
const uLineData = new Float32Array(20);

// WebGPU handles
let gpu = null;

// Causal session instance
let session = null;

// ==================== DOM ELEMENTS ====================
const dom = {
  canvas: document.getElementById('canvas'),
  gpuErrorBanner: document.getElementById('gpuErrorBanner'),
  gpuErrorMsg: document.getElementById('gpuErrorMsg'),

  // Topbar
  btnPlay: document.getElementById('btnPlay'),
  playIcon: document.getElementById('playIcon'),
  playLabel: document.getElementById('playLabel'),
  btnStep: document.getElementById('btnStep'),
  btnFinish: document.getElementById('btnFinish'),
  btnReset: document.getElementById('btnReset'),
  colorModePills: document.getElementById('colorModePills'),
  btnExportPly: document.getElementById('btnExportPly'),
  btnExportGlb: document.getElementById('btnExportGlb'),
  btnExportTum: document.getElementById('btnExportTum'),
  teleGpuDot: document.getElementById('teleGpuDot'),
  teleGpuText: document.getElementById('teleGpuText'),
  teleFps: document.getElementById('teleFps'),
  teleVoxels: document.getElementById('teleVoxels'),
  teleFrame: document.getElementById('teleFrame'),

  // Viewport overlays
  pipRgb: document.getElementById('pipRgb'),
  pipDepth: document.getElementById('pipDepth'),
  pipFrameTag: document.getElementById('pipFrameTag'),
  pipPoseReadout: document.getElementById('pipPoseReadout'),
  pipRolePill: document.getElementById('pipRolePill'),
  qaCallout: document.getElementById('qaCallout'),
  qaCalloutBadge: document.getElementById('qaCalloutBadge'),
  qaCalloutMeta: document.getElementById('qaCalloutMeta'),
  qaCalloutText: document.getElementById('qaCalloutText'),
  qaCalloutClose: document.getElementById('qaCalloutClose'),
  camToolbar: document.querySelector('.cam-toolbar'),

  // Right Inspector: Proactive QA
  qaStatePill: document.getElementById('qaStatePill'),
  qaProbVal: document.getElementById('qaProbVal'),
  qaProbFill: document.getElementById('qaProbFill'),
  qaPendingLine: document.getElementById('qaPendingLine'),
  presetQuestions: document.getElementById('presetQuestions'),
  askForm: document.getElementById('askForm'),
  askInput: document.getElementById('askInput'),
  qaLogCount: document.getElementById('qaLogCount'),
  qaLogList: document.getElementById('qaLogList'),

  // Right Inspector: StreamLink Memory
  memSlotCount: document.getElementById('memSlotCount'),
  streamlinkStrip: document.getElementById('streamlinkStrip'),
  badgeInterCausal: document.getElementById('badgeInterCausal'),
  badgeCamExempt: document.getElementById('badgeCamExempt'),
  badgeLangKey: document.getElementById('badgeLangKey'),

  // Right Inspector: Fusion & Filters
  voxelSizeToggle: document.getElementById('voxelSizeToggle'),
  chkFlying: document.getElementById('chkFlying'),
  chkOutliers: document.getElementById('chkOutliers'),
  chkFrustums: document.getElementById('chkFrustums'),
  chkBboxes: document.getElementById('chkBboxes'),
  chkRay: document.getElementById('chkRay'),
  statRawPts: document.getElementById('statRawPts'),
  statFlying: document.getElementById('statFlying'),
  statOutliers: document.getElementById('statOutliers'),
  statVoxels: document.getElementById('statVoxels'),
};

const pipRgbCtx = dom.pipRgb.getContext('2d');
const pipDepthCtx = dom.pipDepth.getContext('2d');

// ==================== UTILITY HELPERS ====================
function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function formatInt(n) {
  const num = Number.isFinite(n) ? Math.round(n) : 0;
  return num.toLocaleString('en-US');
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function turboRgb(tRaw) {
  const x = clamp(tRaw, 0, 1);
  const x2 = x * x;
  const x3 = x2 * x;
  const x4 = x2 * x2;
  const x5 = x4 * x;
  const r = clamp(0.13572138 + 4.6153926 * x - 42.66032258 * x2 + 132.13108234 * x3 - 152.94239396 * x4 + 59.28637943 * x5, 0, 1);
  const g = clamp(0.09140261 + 2.19418839 * x + 4.84296658 * x2 - 14.18503333 * x3 + 4.27729857 * x4 + 2.82956604 * x5, 0, 1);
  const b = clamp(0.1066733 + 12.64194608 * x - 60.58204836 * x2 + 110.36276771 * x3 - 89.90310912 * x4 + 27.34824973 * x5, 0, 1);
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

function normalizeRole(role, roleName) {
  if (typeof roleName === 'string' && roleName) return roleName.toLowerCase();
  if (typeof role === 'string' && role) return role.toLowerCase();
  if (role === 0) return 'sink';
  if (role === 1) return 'window';
  return 'evicted';
}

function buildSessionOptions() {
  return {
    voxelSize: state.voxelSize,
    enableFlyingFilter: state.filters.flying,
    enableOutlierClean: state.filters.outliers,
  };
}

function downloadBlob(data, filename, mimeType) {
  const blob = data instanceof Blob ? data : new Blob([data], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ==================== WEBGPU INITIALIZATION ====================
async function initWebGPU() {
  if (!navigator.gpu) {
    throw new Error('navigator.gpu is unavailable. Please open in a WebGPU-capable browser (Chrome 113+, Edge 113+, or Safari 18+).');
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    throw new Error('No WebGPU adapter found on this system.');
  }

  const device = await adapter.requestDevice();
  device.lost.then((info) => {
    state.gpuReady = false;
    state.gpuError = `WebGPU device lost: ${info.message || info.reason}`;
    showGpuError(state.gpuError);
  });

  const context = dom.canvas.getContext('webgpu');
  if (!context) {
    throw new Error('Failed to acquire WebGPU canvas context.');
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({
    device,
    format,
    alphaMode: 'opaque',
  });

  // Compile all 4 WGSL modules
  const bgMod = device.createShaderModule({ label: 'uspace-bg', code: BG_WGSL });
  const floorMod = device.createShaderModule({ label: 'uspace-floor', code: FLOOR_WGSL });
  const pointMod = device.createShaderModule({ label: 'uspace-point', code: POINT_WGSL });
  const lineMod = device.createShaderModule({ label: 'uspace-line', code: LINE_WGSL });

  // Uniform buffers (16-byte aligned exact sizes)
  const uBgBuf = device.createBuffer({
    label: 'uBgBuf',
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const uFloorBuf = device.createBuffer({
    label: 'uFloorBuf',
    size: 96,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const uPointBuf = device.createBuffer({
    label: 'uPointBuf',
    size: 128,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const uLineBuf = device.createBuffer({
    label: 'uLineBuf',
    size: 80,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  // Storage & vertex buffers with generous headroom
  const pointStorageBuf = device.createBuffer({
    label: 'pointStorageBuf',
    size: MAX_POINTS * 8 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const lineVertexBuf = device.createBuffer({
    label: 'lineVertexBuf',
    size: MAX_LINE_VERTS * 7 * 4,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });

  const alphaBlend = {
    color: {
      srcFactor: 'src-alpha',
      dstFactor: 'one-minus-src-alpha',
      operation: 'add',
    },
    alpha: {
      srcFactor: 'one',
      dstFactor: 'one-minus-src-alpha',
      operation: 'add',
    },
  };

  // Pipeline 1: Fullscreen studio radial backdrop
  const bgPipeline = device.createRenderPipeline({
    label: 'bgPipeline',
    layout: 'auto',
    vertex: { module: bgMod, entryPoint: 'vsMain' },
    fragment: {
      module: bgMod,
      entryPoint: 'fsMain',
      targets: [{ format }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: {
      format: 'depth24plus',
      depthWriteEnabled: false,
      depthCompare: 'always',
    },
    multisample: { count: MSAA_SAMPLES },
  });

  // Pipeline 2: Architectural spatial reference grid
  const floorPipeline = device.createRenderPipeline({
    label: 'floorPipeline',
    layout: 'auto',
    vertex: { module: floorMod, entryPoint: 'vsMain' },
    fragment: {
      module: floorMod,
      entryPoint: 'fsMain',
      targets: [{ format, blend: alphaBlend }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: {
      format: 'depth24plus',
      depthWriteEnabled: false,
      depthCompare: 'less',
    },
    multisample: { count: MSAA_SAMPLES },
  });

  // Pipeline 3: Instanced soft-disc 3D voxel splats
  const pointPipeline = device.createRenderPipeline({
    label: 'pointPipeline',
    layout: 'auto',
    vertex: { module: pointMod, entryPoint: 'vsMain' },
    fragment: {
      module: pointMod,
      entryPoint: 'fsMain',
      targets: [{ format }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: {
      format: 'depth24plus',
      depthWriteEnabled: true,
      depthCompare: 'less',
    },
    multisample: { count: MSAA_SAMPLES },
  });

  // Pipeline 4: 3D line-list overlay (trajectory, frustums, object bboxes, QA ray)
  const linePipeline = device.createRenderPipeline({
    label: 'linePipeline',
    layout: 'auto',
    vertex: {
      module: lineMod,
      entryPoint: 'vsMain',
      buffers: [
        {
          arrayStride: 28,
          stepMode: 'vertex',
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x4' },
          ],
        },
      ],
    },
    fragment: {
      module: lineMod,
      entryPoint: 'fsMain',
      targets: [{ format, blend: alphaBlend }],
    },
    primitive: { topology: 'line-list' },
    depthStencil: {
      format: 'depth24plus',
      depthWriteEnabled: false,
      depthCompare: 'less-equal',
    },
    multisample: { count: MSAA_SAMPLES },
  });

  // Bind groups
  const bgBindGroup = device.createBindGroup({
    layout: bgPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: uBgBuf } }],
  });
  const floorBindGroup = device.createBindGroup({
    layout: floorPipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: uFloorBuf } }],
  });
  const pointBindGroup = device.createBindGroup({
    layout: pointPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uPointBuf } },
      { binding: 1, resource: { buffer: pointStorageBuf } },
    ],
  });
  const lineBindGroup = device.createBindGroup({
    layout: linePipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: uLineBuf } }],
  });

  gpu = {
    device,
    context,
    format,
    uBgBuf,
    uFloorBuf,
    uPointBuf,
    uLineBuf,
    pointStorageBuf,
    lineVertexBuf,
    bgPipeline,
    floorPipeline,
    pointPipeline,
    linePipeline,
    bgBindGroup,
    floorBindGroup,
    pointBindGroup,
    lineBindGroup,
    msaaTex: null,
    depthTex: null,
    width: 0,
    height: 0,
  };

  ensureAttachments();
  state.gpuReady = true;
  dom.teleGpuDot.classList.add('ready');
  dom.teleGpuText.textContent = 'WebGPU Ready';
}

function showGpuError(msg) {
  dom.teleGpuDot.classList.remove('ready');
  dom.teleGpuDot.classList.add('error');
  dom.teleGpuText.textContent = 'WebGPU Error';
  dom.gpuErrorMsg.textContent = msg;
  dom.gpuErrorBanner.classList.remove('hidden');
}

function ensureAttachments() {
  if (!gpu) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = dom.canvas.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width * dpr));
  const h = Math.max(1, Math.floor(rect.height * dpr));

  if (gpu.width === w && gpu.height === h && gpu.msaaTex && gpu.depthTex) {
    return;
  }

  dom.canvas.width = w;
  dom.canvas.height = h;
  gpu.width = w;
  gpu.height = h;

  if (gpu.msaaTex) gpu.msaaTex.destroy();
  if (gpu.depthTex) gpu.depthTex.destroy();

  gpu.msaaTex = gpu.device.createTexture({
    label: 'msaaColorTex',
    size: [w, h, 1],
    sampleCount: MSAA_SAMPLES,
    format: gpu.format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });

  gpu.depthTex = gpu.device.createTexture({
    label: 'depthTex',
    size: [w, h, 1],
    sampleCount: MSAA_SAMPLES,
    format: 'depth24plus',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
}

// ==================== POINT CLOUD UPLOAD ====================
function uploadPointsFromSnapshot(snap) {
  if (!gpu || !snap) return;
  const rawCount = Math.min(snap.pointCount || 0, MAX_POINTS);
  const src = snap.pointData;

  if (
    rawCount === state.lastUploadedPointCount &&
    src === state.lastUploadedPointRef &&
    rawCount > 0
  ) {
    return;
  }

  state.lastUploadedPointCount = rawCount;
  state.lastUploadedPointRef = src;
  state.pointCount = rawCount;

  if (!src || rawCount <= 0) {
    return;
  }

  // Repack stride-8 pointData [x, y, z, r, g, b, frameNorm, depthNorm]
  // into POINT_WGSL layout: p0 = (x, y, z, frameNorm), p1 = (r, g, b, depthNorm)
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < rawCount; i++) {
    const o = i * 8;
    const x = src[o];
    const y = src[o + 1];
    const z = src[o + 2];
    const r = src[o + 3];
    const g = src[o + 4];
    const b = src[o + 5];
    const frameNorm = src[o + 6];
    const depthNorm = src[o + 7];

    pointStaging[o] = x;
    pointStaging[o + 1] = y;
    pointStaging[o + 2] = z;
    pointStaging[o + 3] = frameNorm;
    pointStaging[o + 4] = r;
    pointStaging[o + 5] = g;
    pointStaging[o + 6] = b;
    pointStaging[o + 7] = depthNorm;

    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }

  if (Number.isFinite(minY) && Number.isFinite(maxY) && maxY > minY + 0.05) {
    state.minY = minY;
    state.maxY = maxY;
  }

  gpu.device.queue.writeBuffer(
    gpu.pointStorageBuf,
    0,
    pointStaging.buffer,
    0,
    rawCount * 8 * 4
  );
}

// ==================== 3D LINE OVERLAY GEOMETRY ====================
let lineCursor = 0;

function resetLines() {
  lineCursor = 0;
}

function pushLine(a, b, r, g, bl, al) {
  if (lineCursor + 2 > MAX_LINE_VERTS) return;
  const o0 = lineCursor * 7;
  lineStaging[o0] = a[0];
  lineStaging[o0 + 1] = a[1];
  lineStaging[o0 + 2] = a[2];
  lineStaging[o0 + 3] = r;
  lineStaging[o0 + 4] = g;
  lineStaging[o0 + 5] = bl;
  lineStaging[o0 + 6] = al;

  const o1 = o0 + 7;
  lineStaging[o1] = b[0];
  lineStaging[o1 + 1] = b[1];
  lineStaging[o1 + 2] = b[2];
  lineStaging[o1 + 3] = r;
  lineStaging[o1 + 4] = g;
  lineStaging[o1 + 5] = bl;
  lineStaging[o1 + 6] = al;
  lineCursor += 2;
}

function pushBox(minPt, maxPt, r, g, b, a) {
  const [x0, y0, z0] = minPt;
  const [x1, y1, z1] = maxPt;
  const c000 = [x0, y0, z0];
  const c100 = [x1, y0, z0];
  const c110 = [x1, y1, z0];
  const c010 = [x0, y1, z0];
  const c001 = [x0, y0, z1];
  const c101 = [x1, y0, z1];
  const c111 = [x1, y1, z1];
  const c011 = [x0, y1, z1];

  // Bottom face
  pushLine(c000, c100, r, g, b, a);
  pushLine(c100, c101, r, g, b, a);
  pushLine(c101, c001, r, g, b, a);
  pushLine(c001, c000, r, g, b, a);
  // Top face
  pushLine(c010, c110, r, g, b, a);
  pushLine(c110, c111, r, g, b, a);
  pushLine(c111, c011, r, g, b, a);
  pushLine(c011, c010, r, g, b, a);
  // Vertical pillars
  pushLine(c000, c010, r, g, b, a);
  pushLine(c100, c110, r, g, b, a);
  pushLine(c101, c111, r, g, b, a);
  pushLine(c001, c011, r, g, b, a);
}

function pushDiamond(center, rad, r, g, b, a) {
  const [cx, cy, cz] = center;
  const top = [cx, cy + rad, cz];
  const bot = [cx, cy - rad, cz];
  const px = [cx + rad, cy, cz];
  const nx = [cx - rad, cy, cz];
  const pz = [cx, cy, cz + rad];
  const nz = [cx, cy, cz - rad];
  const ring = [px, pz, nx, nz];
  for (let i = 0; i < 4; i++) {
    const cur = ring[i];
    const nxt = ring[(i + 1) % 4];
    pushLine(cur, nxt, r, g, b, a);
    pushLine(top, cur, r, g, b, a);
    pushLine(bot, cur, r, g, b, a);
  }
}

function pushFrustum(pose, color, depthScale, isActive) {
  const pos = pose.camPos;
  const fwd = v3Norm(pose.camFwd || [0, 0, -1]);
  const right = v3Norm(pose.camRight || [1, 0, 0]);
  const up = v3Norm(pose.camUp || [0, 1, 0]);

  const aspect =
    pose.intrinsics && pose.intrinsics.width && pose.intrinsics.height
      ? pose.intrinsics.width / pose.intrinsics.height
      : 4 / 3;
  const halfH = depthScale * 0.42;
  const halfW = halfH * aspect;

  const fc = v3Add(pos, v3Scale(fwd, depthScale));
  const rx = v3Scale(right, halfW);
  const uy = v3Scale(up, halfH);

  const tl = v3Add(v3Sub(fc, rx), uy);
  const tr = v3Add(v3Add(fc, rx), uy);
  const br = v3Sub(v3Add(fc, rx), uy);
  const bl = v3Sub(v3Sub(fc, rx), uy);

  const [r, g, b, a] = color;
  // Pyramid rays
  pushLine(pos, tl, r, g, b, a);
  pushLine(pos, tr, r, g, b, a);
  pushLine(pos, br, r, g, b, a);
  pushLine(pos, bl, r, g, b, a);
  // Image plane rectangle
  pushLine(tl, tr, r, g, b, a);
  pushLine(tr, br, r, g, b, a);
  pushLine(br, bl, r, g, b, a);
  pushLine(bl, tl, r, g, b, a);

  // Up-indicator triangle above top edge
  const topMid = v3Add(fc, v3Scale(up, halfH * 1.32));
  pushLine(tl, topMid, r, g, b, a * 0.85);
  pushLine(tr, topMid, r, g, b, a * 0.85);

  if (isActive) {
    // Crisp optical sightline stub on active frustum
    const sightEnd = v3Add(pos, v3Scale(fwd, depthScale * 1.9));
    pushLine(pos, sightEnd, 0.56, 0.90, 1.0, 0.65);
  }
}

function buildLineOverlay(snap, timeSec) {
  resetLines();
  if (!snap) return 0;

  const poses = snap.poses || [];
  const slots = snap.streamlinkSlots || [];
  const slotRoleMap = new Map();
  for (let i = 0; i < slots.length; i++) {
    slotRoleMap.set(slots[i].frameIdx, normalizeRole(slots[i].role, slots[i].roleName));
  }

  // 1. Camera Trajectory + Pyramid Frustums
  if (state.filters.frustums && poses.length > 0) {
    for (let i = 1; i < poses.length; i++) {
      const p0 = poses[i - 1].camPos;
      const p1 = poses[i].camPos;
      const t = i / Math.max(poses.length - 1, 1);
      pushLine(p0, p1, 0.18 + 0.14 * t, 0.56 + 0.24 * t, 0.92, 0.72);
    }

    for (let i = 0; i < poses.length; i++) {
      const pose = poses[i];
      const isActive = i === poses.length - 1;
      const pIdx = pose.frameIdx ?? pose.index ?? i;
      const role = slotRoleMap.get(pIdx) || normalizeRole(pose.streamlinkRole ?? pose.role);

      let col;
      let scale = 0.24;
      if (isActive) {
        // Bright Cyan #38bdf8
        col = [0.22, 0.74, 0.97, 0.98];
        scale = 0.34;
      } else if (role === 'sink') {
        // StreamLink Sink Gold #f59e0b
        col = [0.96, 0.62, 0.04, 0.92];
        scale = 0.26;
      } else if (role === 'window') {
        // Sliding Window Steel Blue #60a5fa
        col = [0.38, 0.65, 0.98, 0.76];
        scale = 0.22;
      } else {
        // Evicted Dim Slate
        col = [0.36, 0.45, 0.57, 0.34];
        scale = 0.18;
      }

      pushFrustum(pose, col, scale, isActive);
    }
  }

  // 2. Observed 3D Object Wire-Boxes
  if (state.filters.bboxes && snap.observedObjects && snap.observedObjects.length > 0) {
    const rayNames = new Set(
      (snap.activeRay && Array.isArray(snap.activeRay.objectNames)
        ? snap.activeRay.objectNames
        : []
      ).map((n) => String(n).toLowerCase())
    );

    for (let i = 0; i < snap.observedObjects.length; i++) {
      const obj = snap.observedObjects[i];
      if (!obj.min || !obj.max) continue;
      const isHighlighted =
        rayNames.has(String(obj.name || '').toLowerCase()) ||
        rayNames.has(String(obj.label || '').toLowerCase());

      let r = 0.42;
      let g = 0.76;
      let b = 0.96;
      let a = 0.48;
      if (isHighlighted) {
        const pulse = 0.78 + 0.22 * Math.sin(timeSec * 5.0);
        r = 0.20 * pulse + 0.12;
        g = 0.95;
        b = 0.68;
        a = 0.95;
      } else if (Array.isArray(obj.color) && obj.color.length >= 3) {
        r = clamp(obj.color[0] * 0.7 + 0.3, 0.25, 1.0);
        g = clamp(obj.color[1] * 0.7 + 0.3, 0.25, 1.0);
        b = clamp(obj.color[2] * 0.7 + 0.3, 0.25, 1.0);
      }

      pushBox(obj.min, obj.max, r, g, b, a);
      if (isHighlighted && obj.centroid) {
        pushDiamond(obj.centroid, 0.075, 0.98, 0.78, 0.22, 0.95);
      }
    }
  }

  // 3. Glowing Emerald/Amber Spatial QA Measurement Ray
  if (state.filters.ray && snap.activeRay && snap.activeRay.from && snap.activeRay.to) {
    const pFrom = snap.activeRay.from;
    const pTo = snap.activeRay.to;
    const dir = v3Sub(pTo, pFrom);
    const len = v3Dist(pFrom, pTo);

    if (len > 0.02) {
      const u = v3Scale(dir, 1.0 / len);
      const refUp = Math.abs(u[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      const side = v3Norm(v3Cross(u, refUp));
      const perp = v3Norm(v3Cross(side, u));

      // Core emerald ray + 4 subtle amber-emerald halo filaments for thickness
      pushLine(pFrom, pTo, 0.20, 0.96, 0.68, 1.0);
      const offsets = [
        v3Scale(side, 0.012),
        v3Scale(side, -0.012),
        v3Scale(perp, 0.012),
        v3Scale(perp, -0.012),
      ];
      const glow = 0.58 + 0.28 * Math.sin(timeSec * 4.5);
      for (let k = 0; k < offsets.length; k++) {
        pushLine(
          v3Add(pFrom, offsets[k]),
          v3Add(pTo, offsets[k]),
          0.98,
          0.76,
          0.18,
          glow
        );
      }

      // Metric 0.5m graduation ticks along ray
      const tickCount = Math.min(20, Math.floor(len / 0.5));
      for (let tIdx = 1; tIdx <= tickCount; tIdx++) {
        const d = tIdx * 0.5;
        if (d >= len - 0.12) break;
        const pt = v3Add(pFrom, v3Scale(u, d));
        const tickHalf = tIdx % 2 === 0 ? 0.055 : 0.032;
        const tickCol = tIdx % 2 === 0 ? [0.98, 0.80, 0.24, 0.9] : [0.24, 0.92, 0.68, 0.75];
        pushLine(
          v3Sub(pt, v3Scale(perp, tickHalf)),
          v3Add(pt, v3Scale(perp, tickHalf)),
          tickCol[0],
          tickCol[1],
          tickCol[2],
          tickCol[3]
        );
      }

      // Animated pulse beacon travelling along measurement ray
      const pulseT = (timeSec * 0.55) % 1.0;
      const pulseStart = v3Add(pFrom, v3Scale(dir, clamp(pulseT - 0.07, 0, 1)));
      const pulseEnd = v3Add(pFrom, v3Scale(dir, clamp(pulseT + 0.07, 0, 1)));
      pushLine(pulseStart, pulseEnd, 0.95, 1.0, 0.88, 1.0);

      // Endpoint diamonds (origin cyan-emerald, target amber-gold)
      pushDiamond(pFrom, 0.07, 0.22, 0.92, 0.85, 0.98);
      pushDiamond(pTo, 0.095, 0.98, 0.72, 0.16, 0.98);
    }
  }

  return lineCursor;
}

// ==================== CAMERA UPDATE & INTERACTION ====================
function updateCamera(dtSec) {
  const c = state.cam;
  const snap = state.snapshot;

  if (state.cameraMode === 'follow' && snap && snap.poses && snap.poses.length > 0) {
    const latest = snap.poses[snap.poses.length - 1];
    const fwd = v3Norm(latest.camFwd || [0, 0, -1]);
    const backPos = v3Sub(latest.camPos, v3Scale(fwd, 1.85));
    const desiredEye = [backPos[0], Math.max(latest.camPos[1] + 0.75, 1.3), backPos[2]];
    const desiredFocus = v3Add(latest.camPos, v3Scale(fwd, 1.65));

    const diff = v3Sub(desiredEye, desiredFocus);
    const dist = Math.max(1.5, Math.hypot(diff[0], diff[1], diff[2]));
    c.goalFocus = desiredFocus;
    c.goalDist = dist;
    c.goalYaw = Math.atan2(diff[0], diff[2]);
    c.goalPitch = clamp(Math.asin(clamp(diff[1] / dist, -0.96, 0.96)), -0.35, 1.42);
  }

  const smoothAlpha = 1.0 - Math.exp(-Math.min(dtSec, 0.08) * 10.0);
  // Shortest angular path for yaw
  let dYaw = c.goalYaw - c.yaw;
  while (dYaw > Math.PI) dYaw -= Math.PI * 2;
  while (dYaw < -Math.PI) dYaw += Math.PI * 2;
  c.yaw += dYaw * smoothAlpha;
  c.pitch += (c.goalPitch - c.pitch) * smoothAlpha;
  c.dist += (c.goalDist - c.dist) * smoothAlpha;
  c.focus[0] += (c.goalFocus[0] - c.focus[0]) * smoothAlpha;
  c.focus[1] += (c.goalFocus[1] - c.focus[1]) * smoothAlpha;
  c.focus[2] += (c.goalFocus[2] - c.focus[2]) * smoothAlpha;

  const cp = Math.cos(c.pitch);
  const sp = Math.sin(c.pitch);
  const sy = Math.sin(c.yaw);
  const cy = Math.cos(c.yaw);

  c.eye = [
    c.focus[0] + c.dist * cp * sy,
    c.focus[1] + c.dist * sp,
    c.focus[2] + c.dist * cp * cy,
  ];

  const fwd = v3Norm(v3Sub(c.focus, c.eye));
  const worldUp = Math.abs(fwd[1]) > 0.985 ? [0, 0, -1] : [0, 1, 0];
  const right = v3Norm(v3Cross(fwd, worldUp));
  const up = v3Norm(v3Cross(right, fwd));

  c.fwd = fwd;
  c.right = right;
  c.up = up;
}

function setCameraPreset(mode) {
  if (mode === 'reset') {
    state.cameraMode = 'orbit';
    state.cam.goalYaw = 0.68;
    state.cam.goalPitch = 0.48;
    state.cam.goalDist = 7.4;
    state.cam.goalFocus = [0.0, 0.90, 0.0];
  } else if (mode === 'top') {
    state.cameraMode = 'top';
    state.cam.goalYaw = 0.0;
    state.cam.goalPitch = 1.48;
    state.cam.goalDist = 8.8;
    state.cam.goalFocus = [0.0, 0.4, 0.0];
  } else if (mode === 'follow') {
    state.cameraMode = 'follow';
  } else {
    state.cameraMode = 'orbit';
  }

  dom.camToolbar.querySelectorAll('.cam-btn').forEach((btn) => {
    const m = btn.dataset.cam;
    btn.classList.toggle('active', m === state.cameraMode);
  });
}

function setupPointerControls() {
  let dragging = false;
  let panMode = false;
  let lastX = 0;
  let lastY = 0;

  dom.canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  dom.canvas.addEventListener('pointerdown', (e) => {
    dragging = true;
    panMode = e.button === 2 || e.button === 1 || e.shiftKey;
    lastX = e.clientX;
    lastY = e.clientY;
    dom.canvas.setPointerCapture(e.pointerId);
    if (state.cameraMode !== 'orbit') {
      setCameraPreset('orbit');
    }
  });

  dom.canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;

    if (panMode) {
      const panScale = state.cam.goalDist * 0.0016;
      const moveR = v3Scale(state.cam.right, -dx * panScale);
      const moveU = v3Scale(state.cam.up, dy * panScale);
      state.cam.goalFocus = v3Add(state.cam.goalFocus, v3Add(moveR, moveU));
    } else {
      state.cam.goalYaw -= dx * 0.0065;
      state.cam.goalPitch = clamp(state.cam.goalPitch + dy * 0.0065, -0.35, 1.50);
    }
  });

  const endDrag = (e) => {
    if (!dragging) return;
    dragging = false;
    try {
      dom.canvas.releasePointerCapture(e.pointerId);
    } catch (_) {
      // ignore
    }
  };
  dom.canvas.addEventListener('pointerup', endDrag);
  dom.canvas.addEventListener('pointercancel', endDrag);

  dom.canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault();
      if (state.cameraMode === 'follow') {
        setCameraPreset('orbit');
      }
      const zoomFactor = Math.exp(e.deltaY * 0.0011);
      state.cam.goalDist = clamp(state.cam.goalDist * zoomFactor, 1.2, 22.0);
    },
    { passive: false }
  );
}

// ==================== SENSOR PiP 2D RENDERING ====================
function updateSensorPip(snap) {
  if (!snap || !snap.lastFrame) return;
  const lf = snap.lastFrame;
  const w = lf.width || 160;
  const h = lf.height || 120;

  if (dom.pipRgb.width !== w || dom.pipRgb.height !== h) {
    dom.pipRgb.width = w;
    dom.pipRgb.height = h;
    dom.pipDepth.width = w;
    dom.pipDepth.height = h;
  }

  // Render RGB PiP (handles Uint8 RGB, Uint8 RGBA, or Float32 RGB/RGBA)
  const rgbImg = pipRgbCtx.createImageData(w, h);
  const dstRgb = rgbImg.data;
  const srcRgb = lf.rgb;
  const pixCount = w * h;

  if (srcRgb && srcRgb.length >= pixCount * 3) {
    const stride = srcRgb.length >= pixCount * 4 ? 4 : 3;
    const isFloat = srcRgb instanceof Float32Array;
    for (let i = 0; i < pixCount; i++) {
      const si = i * stride;
      const di = i * 4;
      if (isFloat) {
        dstRgb[di] = clamp(Math.round(srcRgb[si] * 255), 0, 255);
        dstRgb[di + 1] = clamp(Math.round(srcRgb[si + 1] * 255), 0, 255);
        dstRgb[di + 2] = clamp(Math.round(srcRgb[si + 2] * 255), 0, 255);
      } else {
        dstRgb[di] = srcRgb[si];
        dstRgb[di + 1] = srcRgb[si + 1];
        dstRgb[di + 2] = srcRgb[si + 2];
      }
      dstRgb[di + 3] = 255;
    }
  }
  pipRgbCtx.putImageData(rgbImg, 0, 0);

  // Render Metric Depth + Bright Magenta Flying-Pixel Mask
  const depthImg = pipDepthCtx.createImageData(w, h);
  const dstD = depthImg.data;
  const srcD = lf.depth;
  const mask = lf.flyingMask;
  const dMin = (STREAM_CONFIG && STREAM_CONFIG.minDepth) || 0.35;
  const dMax = (STREAM_CONFIG && STREAM_CONFIG.maxDepth) || 6.8;
  const invSpan = 1.0 / Math.max(dMax - dMin, 0.5);

  for (let i = 0; i < pixCount; i++) {
    const di = i * 4;
    if (mask && mask[i] > 0) {
      // Bright magenta highlight for stripped 3x3 flying pixels
      dstD[di] = 255;
      dstD[di + 1] = 36;
      dstD[di + 2] = 166;
      dstD[di + 3] = 255;
      continue;
    }
    const d = srcD ? srcD[i] : 0;
    if (!Number.isFinite(d) || d <= 0.01) {
      dstD[di] = 8;
      dstD[di + 1] = 13;
      dstD[di + 2] = 22;
      dstD[di + 3] = 255;
    } else {
      const t = clamp((d - dMin) * invSpan, 0, 1);
      const [r, g, b] = turboRgb(t);
      dstD[di] = r;
      dstD[di + 1] = g;
      dstD[di + 2] = b;
      dstD[di + 3] = 255;
    }
  }
  pipDepthCtx.putImageData(depthImg, 0, 0);

  // Update PiP header & pose readout
  const poses = snap.poses || [];
  const latestPose = poses.length > 0 ? poses[poses.length - 1] : null;
  const lfIdx = lf.frameIdx ?? lf.index ?? 0;
  const tSec = Number.isFinite(lf.timeSec)
    ? lf.timeSec
    : latestPose && Number.isFinite(latestPose.timeSec)
    ? latestPose.timeSec
    : lfIdx;
  dom.pipFrameTag.textContent = `t = ${lfIdx} · ${tSec.toFixed(1)}s`;

  const camPos = lf.camPos || (latestPose && latestPose.camPos);
  if (camPos) {
    const [cx, cy, cz] = camPos;
    const poseSpan = dom.pipPoseReadout.firstElementChild;
    if (poseSpan) {
      poseSpan.textContent = `cam (${cx.toFixed(2)}, ${cy.toFixed(2)}, ${cz.toFixed(2)}) m`;
    }
    const role = latestPose
      ? normalizeRole(latestPose.streamlinkRole ?? latestPose.role)
      : 'active';
    dom.pipRolePill.textContent = role.toUpperCase();
    dom.pipRolePill.className = 'pip-role-pill';
    if (role === 'window') dom.pipRolePill.classList.add('role-window');
    else if (role !== 'sink') dom.pipRolePill.classList.add('role-active');
  }
}

// ==================== INSPECTOR & CALLOUT UI SYNC ====================
function renderPresetQuestions() {
  const presets = Array.isArray(PRESET_QUESTIONS) ? PRESET_QUESTIONS : [];
  dom.presetQuestions.innerHTML = '';
  for (let i = 0; i < presets.length; i++) {
    const q = presets[i];
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'preset-pill';
    btn.textContent = q;
    btn.title = q;
    btn.addEventListener('click', () => askQuestion(q));
    dom.presetQuestions.appendChild(btn);
  }
}

function updateUI(snap) {
  if (!snap) return;
  const stats = snap.stats || {};
  const curF = stats.currentFrame ?? -1;
  const totF = stats.totalFrames ?? (STREAM_CONFIG && STREAM_CONFIG.totalFrames) ?? 24;
  const displayF = Math.max(0, curF + 1);
  const streamDone = curF >= totF - 1;

  // Topbar telemetry
  dom.teleVoxels.textContent = formatInt(stats.totalVoxels ?? snap.pointCount ?? 0);
  dom.teleFrame.textContent = `F ${displayF}/${totF}`;

  // Play button state
  if (state.playing) {
    dom.playIcon.textContent = '❚❚';
    dom.playLabel.textContent = 'Pause';
  } else {
    dom.playIcon.textContent = '▶';
    dom.playLabel.textContent = streamDone ? 'Replay' : 'Play';
  }

  // Proactive QA 3-state indicator
  const stateName = String(
    stats.stateName ||
      (STATE_NAMES && STATE_NAMES[stats.state]) ||
      'SILENCE'
  ).toUpperCase();
  dom.qaStatePill.textContent = stateName;
  dom.qaStatePill.className = 'state-pill';
  if (stateName === 'STANDBY') {
    dom.qaStatePill.classList.add('state-standby');
  } else if (stateName === 'RESPONSE') {
    dom.qaStatePill.classList.add('state-response');
  } else {
    dom.qaStatePill.classList.add('state-silence');
  }

  const pResp = clamp(Number(stats.pResponse || 0), 0, 1);
  dom.qaProbVal.textContent = pResp.toFixed(2);
  dom.qaProbFill.style.width = `${Math.round(pResp * 100)}%`;

  if (snap.pendingQuestion) {
    const pqText = typeof snap.pendingQuestion === 'string'
      ? snap.pendingQuestion
      : snap.pendingQuestion.text || snap.pendingQuestion.question || '';
    dom.qaPendingLine.textContent = `Standby: "${pqText}"`;
    dom.qaPendingLine.classList.add('active');
  } else {
    dom.qaPendingLine.textContent =
      streamDone
        ? 'Stream complete — ask any spatial question to query fused memory.'
        : 'Listening causally — click a prompt or ask below.';
    dom.qaPendingLine.classList.remove('active');
  }

  // Causal QA Log
  const qaLog = Array.isArray(snap.qaLog) ? snap.qaLog : [];
  dom.qaLogCount.textContent = `${qaLog.length} ${qaLog.length === 1 ? 'entry' : 'entries'}`;

  if (qaLog.length === 0) {
    dom.qaLogList.innerHTML =
      '<div class="qa-empty">Stream frames to observe objects and trigger proactive answers.</div>';
  } else {
    const parts = [];
    for (let i = qaLog.length - 1; i >= 0; i--) {
      const item = qaLog[i];
      const answered = item.answer !== null && item.answer !== undefined && item.answer !== '';
      const entryCls = !answered ? 'qa-entry standby' : item.forced ? 'qa-entry forced' : 'qa-entry';
      const askedF = item.askedAtFrame ?? item.askedFrame ?? 0;
      const ansF = item.answeredAtFrame ?? item.answerFrame ?? Math.max(0, curF);
      const waitFrames = Math.max(0, ansF - askedF);
      const ansTag = answered
        ? `<span class="qa-tag-ans">answered @ F${ansF}${item.forced ? ' (forced)' : ''}</span>`
        : `<span class="qa-tag-wait">STANDBY · wait ${waitFrames}f</span>`;
      const waitMeta = answered && waitFrames > 0 ? `<span>standby ${waitFrames}f</span>` : '';
      const answerBody = answered
        ? escapeHtml(item.answer)
        : `Waiting for sufficient 3D evidence (p=${(item.pResponse ?? pResp).toFixed(2)})…`;

      parts.push(`
        <div class="${entryCls}">
          <div class="qa-q">${escapeHtml(item.question)}</div>
          <div class="qa-meta-row">
            <span>asked @ F${askedF}</span>
            ${waitMeta}
            ${ansTag}
          </div>
          <div class="qa-a">${answerBody}</div>
        </div>
      `);
    }
    dom.qaLogList.innerHTML = parts.join('');
  }

  // Floating QA Callout Banner
  updateQaCallout(snap, stateName);

  // StreamLink Memory Slot Strip (4 Sinks + 8 Sliding Window = 12 bounded slots)
  const slots = Array.isArray(snap.streamlinkSlots) ? snap.streamlinkSlots : [];
  const sinkSlots = slots.filter((s) => normalizeRole(s.role, s.roleName) === 'sink');
  const winSlots = slots.filter((s) => normalizeRole(s.role, s.roleName) === 'window');
  const activeSlotCount = Math.min(sinkSlots.length + winSlots.length, 12);
  dom.memSlotCount.textContent = `${activeSlotCount} / 12 slots · Cam ${slots.length}`;

  const latestFrameIdx = snap.lastFrame ? (snap.lastFrame.frameIdx ?? snap.lastFrame.index ?? -1) : -1;
  const cells = [];
  for (let i = 0; i < 4; i++) {
    const s = sinkSlots[i];
    if (s) {
      const isLatest = s.frameIdx === latestFrameIdx ? ' latest' : '';
      cells.push(`<div class="kv-slot sink${isLatest}" title="StreamLink Sink · Frame ${s.frameIdx}">F${s.frameIdx}</div>`);
    } else {
      cells.push('<div class="kv-slot" title="Empty Sink slot">S</div>');
    }
  }
  for (let i = 0; i < 8; i++) {
    const w = winSlots[i];
    if (w) {
      const isLatest = w.frameIdx === latestFrameIdx ? ' latest' : '';
      cells.push(`<div class="kv-slot window${isLatest}" title="Sliding Window · Frame ${w.frameIdx}">F${w.frameIdx}</div>`);
    } else {
      cells.push('<div class="kv-slot" title="Empty Window slot">W</div>');
    }
  }
  dom.streamlinkStrip.innerHTML = cells.join('');

  // Dual-Stream Mask badges
  const ms = stats.maskStats || {};
  const kStride = ms.keyframeStride ?? ms.langKeyframeStride ?? stats.options?.keyframeStride ?? 4;
  dom.badgeInterCausal.textContent = 'Inter-Frame Causal ✓';
  dom.badgeCamExempt.textContent = '<camera> Exempt ✓';
  dom.badgeLangKey.textContent = `Lang Keyframe K=${kStride} ✓`;

  // Causal Fusion & Filter Counters
  dom.statRawPts.textContent = formatInt(stats.rawPoints ?? 0);
  dom.statFlying.textContent = formatInt(stats.flyingRemoved ?? 0);
  dom.statOutliers.textContent = formatInt(stats.outliersRemoved ?? 0);
  dom.statVoxels.textContent = formatInt(stats.totalVoxels ?? snap.pointCount ?? 0);

  // Sensor PiP update when frame advances
  if (snap.lastFrame) {
    const lfIdx = snap.lastFrame.frameIdx ?? snap.lastFrame.index ?? -1;
    if (lfIdx !== state.lastPipFrameIdx) {
      state.lastPipFrameIdx = lfIdx;
      updateSensorPip(snap);
    }
  }
}

function updateQaCallout(snap, stateName) {
  const qaLog = Array.isArray(snap.qaLog) ? snap.qaLog : [];
  let latestAnsweredIdx = -1;
  for (let i = qaLog.length - 1; i >= 0; i--) {
    if (qaLog[i].answer) {
      latestAnsweredIdx = i;
      break;
    }
  }

  if (latestAnsweredIdx >= 0 && latestAnsweredIdx !== state.calloutDismissedIdx) {
    const entry = qaLog[latestAnsweredIdx];
    const ansF = entry.answeredAtFrame ?? entry.answerFrame ?? (snap.stats ? Math.max(0, snap.stats.currentFrame) : 0);
    dom.qaCallout.classList.remove('hidden', 'standby');
    dom.qaCalloutBadge.textContent = entry.forced ? 'FORCED' : 'RESPONSE';
    dom.qaCalloutMeta.textContent = `RESPONSE @ F${ansF} · ${entry.question}`;
    dom.qaCalloutText.textContent = entry.answer;
    state.lastQaLogLen = qaLog.length;
    return;
  }

  if (stateName === 'STANDBY' && snap.pendingQuestion) {
    const pq = typeof snap.pendingQuestion === 'string'
      ? snap.pendingQuestion
      : snap.pendingQuestion.text || snap.pendingQuestion.question || '';
    const pResp = Number(snap.stats?.pResponse || 0).toFixed(2);
    dom.qaCallout.classList.remove('hidden');
    dom.qaCallout.classList.add('standby');
    dom.qaCalloutBadge.textContent = 'STANDBY';
    dom.qaCalloutMeta.textContent = `STANDBY · p(response) = ${pResp}`;
    dom.qaCalloutText.textContent = `Waiting for target visibility: "${pq}"`;
    return;
  }

  if (latestAnsweredIdx < 0) {
    dom.qaCallout.classList.add('hidden');
  }
}

// ==================== SESSION CONTROL ====================
function syncFromSession(forcePip = false) {
  const snap = session.getSnapshot();
  state.snapshot = snap;
  if (forcePip) {
    state.lastPipFrameIdx = -1;
    state.lastUploadedPointCount = -1;
  }
  uploadPointsFromSnapshot(snap);
  updateUI(snap);
  return snap;
}

function stepFrame() {
  if (!session) return null;
  const beforeF = state.snapshot?.stats?.currentFrame ?? -1;
  const totalF = state.snapshot?.stats?.totalFrames ?? (STREAM_CONFIG?.totalFrames ?? 24);
  if (beforeF >= totalF - 1) {
    state.playing = false;
    updateUI(state.snapshot);
    return state.snapshot;
  }

  session.step();
  let snap = syncFromSession();

  // Auto-queue demo question at Frame 1 so visitors immediately see SILENCE -> STANDBY -> RESPONSE
  const curF = snap?.stats?.currentFrame ?? -1;
  if (!state.autoAskedDemo && curF === 1) {
    state.autoAskedDemo = true;
    session.ask(DEMO_AUTO_QUESTION);
    snap = syncFromSession();
  }

  if (curF >= (snap?.stats?.totalFrames ?? totalF) - 1) {
    state.playing = false;
    updateUI(snap);
  }
  return snap;
}

function play() {
  const curF = state.snapshot?.stats?.currentFrame ?? -1;
  const totF = state.snapshot?.stats?.totalFrames ?? (STREAM_CONFIG?.totalFrames ?? 24);
  if (curF >= totF - 1) {
    reset();
  }
  state.playing = true;
  state.lastAutoStepMs = performance.now();
  updateUI(state.snapshot);
}

function pause() {
  state.playing = false;
  updateUI(state.snapshot);
}

function finish() {
  state.playing = false;
  let snap = session.getSnapshot();
  const totF = snap?.stats?.totalFrames ?? (STREAM_CONFIG?.totalFrames ?? 24);
  let curF = snap?.stats?.currentFrame ?? -1;
  while (curF < totF - 1) {
    session.step();
    curF++;
  }
  session.finish();
  return syncFromSession(true);
}

function reset(customOpts) {
  state.playing = false;
  state.autoAskedDemo = false;
  state.calloutDismissedIdx = -1;
  state.lastPipFrameIdx = -1;
  state.lastUploadedPointCount = -1;
  session.reset({ ...buildSessionOptions(), ...(customOpts || {}) });
  // Step initial frame 0 so scene starts alive immediately
  session.step();
  return syncFromSession(true);
}

function askQuestion(questionText) {
  const q = String(questionText || '').trim();
  if (!q || !session) return null;
  state.calloutDismissedIdx = -1;
  session.ask(q);
  return syncFromSession();
}

function setColorMode(mode) {
  let idx = 0;
  if (typeof mode === 'string') {
    const m = mode.toLowerCase();
    if (m === 'depth' || m === 'turbo') idx = 1;
    else if (m === 'age' || m === 'frame') idx = 2;
    else if (m === 'height' || m === 'elev' || m === 'y') idx = 3;
    else idx = Number.isFinite(Number(m)) ? clamp(Math.round(Number(m)), 0, 3) : 0;
  } else {
    idx = clamp(Math.round(Number(mode) || 0), 0, 3);
  }
  state.colorMode = idx;
  dom.colorModePills.querySelectorAll('.pill').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.dataset.mode) === idx);
  });
  return idx;
}

function setVoxelSize(vSize) {
  const val = Number(vSize) <= 0.04 ? 0.03 : 0.05;
  state.voxelSize = val;
  dom.voxelSizeToggle.querySelectorAll('.vbtn').forEach((btn) => {
    btn.classList.toggle('active', Math.abs(Number(btn.dataset.voxel) - val) < 0.005);
  });
  if (session) {
    session.setOptions(buildSessionOptions());
    syncFromSession(true);
  }
  return val;
}

function toggleFilter(name, explicitVal) {
  if (name === 'voxelSize') {
    const next = explicitVal !== undefined ? explicitVal : state.voxelSize === 0.05 ? 0.03 : 0.05;
    return setVoxelSize(next);
  }
  if (!(name in state.filters)) return false;
  const nextVal = explicitVal !== undefined ? Boolean(explicitVal) : !state.filters[name];
  state.filters[name] = nextVal;

  if (name === 'flying') dom.chkFlying.checked = nextVal;
  if (name === 'outliers') dom.chkOutliers.checked = nextVal;
  if (name === 'frustums') dom.chkFrustums.checked = nextVal;
  if (name === 'bboxes') dom.chkBboxes.checked = nextVal;
  if (name === 'ray') dom.chkRay.checked = nextVal;

  if ((name === 'flying' || name === 'outliers') && session) {
    session.setOptions(buildSessionOptions());
    syncFromSession(true);
  }
  return nextVal;
}

function exportSizes() {
  const snap = state.snapshot || session.getSnapshot();
  const ply = exportPLY(snap);
  const glb = exportGLB(snap);
  const tum = exportTUM(snap);
  const tumBytes = new TextEncoder().encode(tum).byteLength;
  const tumLines = tum.trim() ? tum.trim().split('\n').length : 0;
  return {
    plyBytes: ply.byteLength,
    glbBytes: glb.byteLength,
    tumBytes,
    tumLines,
  };
}

// ==================== WEBGPU RENDER FRAME LOOP ====================
let lastFrameMs = performance.now();

function renderFrame(nowMs) {
  requestAnimationFrame(renderFrame);

  const dtSec = Math.min(0.1, Math.max(0.001, (nowMs - lastFrameMs) / 1000));
  lastFrameMs = nowMs;
  const timeSec = (nowMs - state.startTimeMs) / 1000;

  // FPS telemetry
  state.fpsFrames++;
  if (nowMs - state.fpsLastMs >= 500) {
    state.fps = Math.round((state.fpsFrames * 1000) / (nowMs - state.fpsLastMs));
    state.fpsFrames = 0;
    state.fpsLastMs = nowMs;
    dom.teleFps.textContent = String(state.fps);
  }

  // Causal stream auto-step (~2.5 fps)
  if (state.playing && session && nowMs - state.lastAutoStepMs >= AUTO_STEP_MS) {
    state.lastAutoStepMs = nowMs;
    stepFrame();
  }

  updateCamera(dtSec);

  if (!gpu || !state.gpuReady) return;
  ensureAttachments();

  const aspect = gpu.width / Math.max(1, gpu.height);
  const proj = m4Perspective((48 * Math.PI) / 180, aspect, 0.08, 60.0);
  const view = m4LookAt(state.cam.eye, state.cam.focus, [0, 1, 0]);
  const vp = m4Mul(proj, view);

  // 1. Background uniform
  uBgData[0] = aspect;
  uBgData[1] = timeSec;
  uBgData[2] = 0.0;
  uBgData[3] = 0.0;
  gpu.device.queue.writeBuffer(gpu.uBgBuf, 0, uBgData);

  // 2. Floor grid uniform
  uFloorData.set(vp, 0);
  uFloorData[16] = state.cam.eye[0];
  uFloorData[17] = state.cam.eye[1];
  uFloorData[18] = state.cam.eye[2];
  uFloorData[19] = -0.005; // sit cleanly below room floor voxels
  uFloorData[20] = 11.0; // grid half-extent (meters)
  uFloorData[21] = timeSec;
  uFloorData[22] = 0.94;
  uFloorData[23] = 0.0;
  gpu.device.queue.writeBuffer(gpu.uFloorBuf, 0, uFloorData);

  // 3. Point splat uniform (128 bytes)
  const splatRadius = state.voxelSize * 0.88;
  const curF = state.snapshot?.stats?.currentFrame ?? -1;
  const totF = Math.max(1, (state.snapshot?.stats?.totalFrames ?? 24) - 1);
  const highlightFrameNorm = curF >= 0 ? curF / totF : -1.0;

  uPointData.set(vp, 0);
  uPointData[16] = state.cam.right[0];
  uPointData[17] = state.cam.right[1];
  uPointData[18] = state.cam.right[2];
  uPointData[19] = splatRadius;
  uPointData[20] = state.cam.up[0];
  uPointData[21] = state.cam.up[1];
  uPointData[22] = state.cam.up[2];
  uPointData[23] = state.colorMode;
  uPointData[24] = aspect;
  uPointData[25] = timeSec;
  uPointData[26] = state.playing ? highlightFrameNorm : -1.0;
  uPointData[27] = 0.0;
  uPointData[28] = state.minY;
  uPointData[29] = state.maxY;
  uPointData[30] = 1.0;
  uPointData[31] = state.playing ? 0.65 : 0.0;
  gpu.device.queue.writeBuffer(gpu.uPointBuf, 0, uPointData);

  // 4. Line overlay uniform & dynamic geometry
  uLineData.set(vp, 0);
  uLineData[16] = timeSec;
  uLineData[17] = 1.0;
  uLineData[18] = 0.0;
  uLineData[19] = 0.0;
  gpu.device.queue.writeBuffer(gpu.uLineBuf, 0, uLineData);

  const lineVertCount = buildLineOverlay(state.snapshot, timeSec);
  state.lineVertCount = lineVertCount;
  if (lineVertCount > 0) {
    gpu.device.queue.writeBuffer(
      gpu.lineVertexBuf,
      0,
      lineStaging.buffer,
      0,
      lineVertCount * 7 * 4
    );
  }

  // Record render pass
  const encoder = gpu.device.createCommandEncoder({ label: 'uspaceFrame' });
  const swapView = gpu.context.getCurrentTexture().createView();
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      {
        view: gpu.msaaTex.createView(),
        resolveTarget: swapView,
        clearValue: { r: 0.02, g: 0.03, b: 0.055, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'discard',
      },
    ],
    depthStencilAttachment: {
      view: gpu.depthTex.createView(),
      depthClearValue: 1.0,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
    },
  });

  // Pass 1: Studio radial backdrop
  pass.setPipeline(gpu.bgPipeline);
  pass.setBindGroup(0, gpu.bgBindGroup);
  pass.draw(3, 1, 0, 0);

  // Pass 2: Spatial reference grid
  pass.setPipeline(gpu.floorPipeline);
  pass.setBindGroup(0, gpu.floorBindGroup);
  pass.draw(6, 1, 0, 0);

  // Pass 3: Instanced soft-disc 3D voxel splats
  if (state.pointCount > 0) {
    pass.setPipeline(gpu.pointPipeline);
    pass.setBindGroup(0, gpu.pointBindGroup);
    pass.draw(6, state.pointCount, 0, 0);
  }

  // Pass 4: 3D line-list overlays (frustums, trajectory, object bboxes, QA measure ray)
  if (lineVertCount > 0) {
    pass.setPipeline(gpu.linePipeline);
    pass.setBindGroup(0, gpu.lineBindGroup);
    pass.setVertexBuffer(0, gpu.lineVertexBuf);
    pass.draw(lineVertCount, 1, 0, 0);
  }

  pass.end();
  gpu.device.queue.submit([encoder.finish()]);
}

// ==================== UI EVENT WIRING ====================
function wireControls() {
  dom.btnPlay.addEventListener('click', () => {
    if (state.playing) pause();
    else play();
  });

  dom.btnStep.addEventListener('click', () => {
    pause();
    stepFrame();
  });

  dom.btnFinish.addEventListener('click', () => {
    finish();
  });

  dom.btnReset.addEventListener('click', () => {
    reset();
  });

  dom.colorModePills.addEventListener('click', (e) => {
    const btn = e.target.closest('.pill');
    if (!btn) return;
    setColorMode(Number(btn.dataset.mode));
  });

  dom.camToolbar.addEventListener('click', (e) => {
    const btn = e.target.closest('.cam-btn');
    if (!btn) return;
    setCameraPreset(btn.dataset.cam);
  });

  dom.qaCalloutClose.addEventListener('click', () => {
    const qaLog = state.snapshot?.qaLog || [];
    for (let i = qaLog.length - 1; i >= 0; i--) {
      if (qaLog[i].answer) {
        state.calloutDismissedIdx = i;
        break;
      }
    }
    dom.qaCallout.classList.add('hidden');
  });

  dom.askForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = dom.askInput.value.trim();
    if (!text) return;
    askQuestion(text);
    dom.askInput.value = '';
  });

  dom.voxelSizeToggle.addEventListener('click', (e) => {
    const btn = e.target.closest('.vbtn');
    if (!btn) return;
    setVoxelSize(Number(btn.dataset.voxel));
  });

  dom.chkFlying.addEventListener('change', () => toggleFilter('flying', dom.chkFlying.checked));
  dom.chkOutliers.addEventListener('change', () => toggleFilter('outliers', dom.chkOutliers.checked));
  dom.chkFrustums.addEventListener('change', () => toggleFilter('frustums', dom.chkFrustums.checked));
  dom.chkBboxes.addEventListener('change', () => toggleFilter('bboxes', dom.chkBboxes.checked));
  dom.chkRay.addEventListener('change', () => toggleFilter('ray', dom.chkRay.checked));

  // Export handlers
  dom.btnExportPly.addEventListener('click', () => {
    const snap = state.snapshot || session.getSnapshot();
    const curF = snap.stats?.currentFrame ?? 0;
    const ply = exportPLY(snap);
    downloadBlob(ply, `flint_uspace_f${String(curF).padStart(2, '0')}.ply`, 'application/octet-stream');
  });

  dom.btnExportGlb.addEventListener('click', () => {
    const snap = state.snapshot || session.getSnapshot();
    const curF = snap.stats?.currentFrame ?? 0;
    const glb = exportGLB(snap);
    downloadBlob(glb, `flint_uspace_f${String(curF).padStart(2, '0')}.glb`, 'model/gltf-binary');
  });

  dom.btnExportTum.addEventListener('click', () => {
    const snap = state.snapshot || session.getSnapshot();
    const curF = snap.stats?.currentFrame ?? 0;
    const tum = exportTUM(snap);
    downloadBlob(tum, `flint_uspace_f${String(curF).padStart(2, '0')}_tum.txt`, 'text/plain;charset=utf-8');
  });

  // Keyboard shortcuts (when not typing in question input)
  window.addEventListener('keydown', (e) => {
    if (document.activeElement === dom.askInput) return;
    if (e.code === 'Space') {
      e.preventDefault();
      if (state.playing) pause();
      else play();
    } else if (e.code === 'ArrowRight') {
      e.preventDefault();
      pause();
      stepFrame();
    } else if (e.key === '1') {
      setColorMode(0);
    } else if (e.key === '2') {
      setColorMode(1);
    } else if (e.key === '3') {
      setColorMode(2);
    } else if (e.key === '4') {
      setColorMode(3);
    } else if (e.key === 'r' || e.key === 'R') {
      setCameraPreset('reset');
    }
  });

  window.addEventListener('resize', () => {
    ensureAttachments();
  });
}

// ==================== DEBUG & AUTOMATION HOOK ====================
function getState() {
  const snap = state.snapshot;
  return {
    gpuReady: state.gpuReady,
    gpuError: state.gpuError,
    playing: state.playing,
    colorMode: state.colorMode,
    cameraMode: state.cameraMode,
    voxelSize: state.voxelSize,
    filters: { ...state.filters },
    pointCount: state.pointCount,
    lineVertCount: state.lineVertCount,
    fps: state.fps,
    roomObjectCount: Array.isArray(ROOM_OBJECTS) ? ROOM_OBJECTS.length : 0,
    snapshot: snap
      ? {
          pointCount: snap.pointCount,
          posesCount: snap.poses ? snap.poses.length : 0,
          streamlinkSlots: snap.streamlinkSlots,
          qaLog: snap.qaLog,
          pendingQuestion: snap.pendingQuestion,
          activeRay: snap.activeRay,
          observedObjects: snap.observedObjects,
          stats: snap.stats,
        }
      : null,
  };
}

window.__flintUspace = {
  getState,
  stepFrame,
  play,
  pause,
  reset,
  finish,
  askQuestion,
  setColorMode,
  toggleFilter,
  exportSizes,
};

// ==================== BOOTSTRAP ====================
async function boot() {
  renderPresetQuestions();
  wireControls();
  setupPointerControls();

  // Initialize causal stream generator & Uspace session, and ingest Frame 0 immediately
  const generator = createStreamGenerator();
  session = createUspaceSession(generator, buildSessionOptions());
  session.step();

  try {
    await initWebGPU();
  } catch (err) {
    state.gpuReady = false;
    state.gpuError = err instanceof Error ? err.message : String(err);
    showGpuError(state.gpuError);
  }

  syncFromSession(true);
  state.lastAutoStepMs = performance.now();
  requestAnimationFrame(renderFrame);
}

boot();
