import {
  v3, v3Add, v3Sub, v3Scale, v3Dot, v3Cross, v3Len, v3Norm, v3Lerp, v3Dist,
  qId, qNorm, qConj, qMul, qRotVec, qSlerp, qFromAxisAngle, qFromEulerPYR, qToEulerPYR,
  m4Identity, m4Mul, m4Perspective, m4LookAt, m4FromTRS,
  createNinjaRig, buildNinjaPartsMeshData, detectEcosystemSlot,
} from './rig.js';

import {
  EASES, solveTwoBoneIK, computeFK, evaluateClip,
  tweenKeyAtFrame, applyOverFadeEdit, mirrorClipLR,
  measureClipFootSlide, computeMotionTrail,
} from './ik_timeline.js';

import { PRESET_NAMES, createPresetClip } from './moves.js';
import { exportClipToGLB } from './glb_export.js';
import { CHAR_WGSL, FLOOR_WGSL, LINE_WGSL, BG_WGSL } from './shaders.js';

// ---------------------------------------------------------------------------
// Constants & Limb Metadata
// ---------------------------------------------------------------------------
const CHAR_UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
const CHAR_UNIFORM_SIZE = 192;   // 12 x vec4f = 192 bytes
const MAX_CHAR_DRAWS = 256;      // Solid (43) + 2 Onion Ghosts (86) + headroom
const MAX_LINE_VERTS = 20000;    // 7 floats per vertex (x,y,z,r,g,b,a)
const LINE_FLOATS_PER_VERT = 7;

const LIMB_META = [
  { key: 'leftLeg',  label: 'L Foot', side: 'left',  colorHex: '#38bdf8', colorRGB: [0.22, 0.74, 0.97], isFoot: true },
  { key: 'rightLeg', label: 'R Foot', side: 'right', colorHex: '#f43f5e', colorRGB: [0.96, 0.25, 0.37], isFoot: true },
  { key: 'leftArm',  label: 'L Hand', side: 'left',  colorHex: '#34d399', colorRGB: [0.20, 0.83, 0.60], isFoot: false },
  { key: 'rightArm', label: 'R Hand', side: 'right', colorHex: '#fb923c', colorRGB: [0.98, 0.57, 0.24], isFoot: false },
];

const CAMERA_PRESETS = {
  threeQuarter: { label: '3/4',   yaw: 0.58,          pitch: 0.22, dist: 3.15, target: [0, 0.92, 0] },
  front:        { label: 'Front', yaw: 0.0,           pitch: 0.06, dist: 3.05, target: [0, 0.92, 0] },
  side:         { label: 'Side',  yaw: Math.PI * 0.5, pitch: 0.06, dist: 3.05, target: [0, 0.92, 0] },
  back:         { label: 'Back',  yaw: Math.PI,       pitch: 0.12, dist: 3.05, target: [0, 0.92, 0] },
  top:          { label: 'Top',   yaw: 0.0,           pitch: 1.42, dist: 3.80, target: [0, 0.50, 0] },
};

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------
const state = {
  rig: null,
  clip: null,
  presetName: 'Slash',
  frame: 0,
  playing: true,
  loop: true,
  speed: 1.0,
  cameraView: 'threeQuarter',
  camera: {
    yaw: CAMERA_PRESETS.threeQuarter.yaw,
    pitch: CAMERA_PRESETS.threeQuarter.pitch,
    dist: CAMERA_PRESETS.threeQuarter.dist,
    target: [...CAMERA_PRESETS.threeQuarter.target],
    eye: [1.6, 1.5, 2.5],
    vp: m4Identity(),
  },
  overlays: {
    bones: true,
    ghosts: false,
    trail: true,
    poseGrid: false,
    katana: true,
  },
  hipsOffset: [0, 0, 0],
  limbOverrides: {
    leftLeg:  { pinOverride: null, lockRot: true, easeFrames: 3, offset: [0, 0, 0], anchor: null },
    rightLeg: { pinOverride: null, lockRot: true, easeFrames: 3, offset: [0, 0, 0], anchor: null },
    leftArm:  { pinOverride: null, lockRot: true, easeFrames: 3, offset: [0, 0, 0], anchor: null },
    rightArm: { pinOverride: null, lockRot: true, easeFrames: 3, offset: [0, 0, 0], anchor: null },
  },
  tweenRatio: 0.5,
  lastPose: null,
  footSlideAudit: { maxSlideMM: 0, meanSlideMM: 0, pinnedFrames: 0, pinCount: 0 },
  trailsCache: {
    dirty: true,
    katana: [],
    leftHand: [],
    rightHand: [],
    leftFoot: [],
    rightFoot: [],
  },
  gpu: {
    ready: false,
    errors: [],
    device: null,
    context: null,
    format: 'bgra8unorm',
    depthTexture: null,
    depthWidth: 0,
    depthHeight: 0,
    pipelines: {},
    buffers: {},
    bindGroups: {},
    partMeshes: [],
    katanaMesh: null,
  },
  fps: 60,
  frameCounter: 0,
  fpsAccum: 0,
  lastTime: 0,
  timeSec: 0,
};

// Reusable staging typed arrays (zero per-frame GC churn)
const charUniformStaging = new Float32Array((MAX_CHAR_DRAWS * CHAR_UNIFORM_STRIDE) / 4);
const floorUniformStaging = new Float32Array(36); // 144 bytes
const lineUniformStaging = new Float32Array(20);  // 80 bytes
const bgUniformStaging = new Float32Array(4);     // 16 bytes
const lineVertexStaging = new Float32Array(MAX_LINE_VERTS * LINE_FLOATS_PER_VERT);

// DOM references
const dom = {};

// ---------------------------------------------------------------------------
// Helpers for Clip / Rig Introspection (defensive against minor shape variants)
// ---------------------------------------------------------------------------
function getClipFrameCount(clip) {
  if (!clip) return 40;
  return clip.length ?? clip.frameCount ?? clip.totalFrames ?? clip.durationFrames ?? 40;
}

function getClipFps(clip) {
  if (!clip) return 30;
  return clip.fps ?? 30;
}

function getClipKeyframes(clip) {
  if (!clip) return [];
  if (clip.tracks && typeof clip.tracks === 'object') {
    const seen = new Set();
    const out = [];
    for (const keys of Object.values(clip.tracks)) {
      if (!Array.isArray(keys)) continue;
      for (const k of keys) {
        const f = k.f ?? k.frame ?? 0;
        const rk = Math.round(f * 1000);
        if (!seen.has(rk)) {
          seen.add(rk);
          out.push({ f });
        }
      }
    }
    out.sort((a, b) => a.f - b.f);
    return out;
  }
  if (Array.isArray(clip.keyframes)) return clip.keyframes;
  if (Array.isArray(clip.keys)) return clip.keys;
  return [];
}

function getKeyframeFrame(kf) {
  return kf.f ?? kf.frame ?? kf.time ?? 0;
}

function getClipPinsList(clip) {
  if (!clip || !clip.pins) return [];
  if (Array.isArray(clip.pins)) return clip.pins;
  const out = [];
  for (const [limb, arr] of Object.entries(clip.pins)) {
    if (Array.isArray(arr)) {
      for (const item of arr) {
        out.push({ limb, ...item });
      }
    }
  }
  return out;
}

function getClipPropHolds(clip) {
  if (!clip) return [];
  if (Array.isArray(clip.holds)) return clip.holds;
  if (Array.isArray(clip.propEvents)) return clip.propEvents;
  if (Array.isArray(clip.propHolds)) return clip.propHolds;
  if (clip.prop && Array.isArray(clip.prop.holds)) return clip.prop.holds;
  return [];
}

function getBoneParent(bone) {
  if (!bone) return -1;
  if (typeof bone.parent === 'number') return bone.parent;
  if (typeof bone.parentIdx === 'number') return bone.parentIdx;
  if (typeof bone.parentIndex === 'number') return bone.parentIndex;
  return -1;
}

function getBoneName(bone, idx) {
  return bone?.name ?? `bone_${idx}`;
}

function getLimbBoneIndices(rig, limbKey) {
  const limb = rig?.limbs?.[limbKey];
  if (!limb) return { upper: -1, middle: -1, end: -1 };
  const upper  = limb.upper ?? limb.root ?? limb.hip ?? limb.shoulder ?? limb.bones?.[0] ?? -1;
  const middle = limb.middle ?? limb.lower ?? limb.mid ?? limb.knee ?? limb.elbow ?? limb.bones?.[1] ?? -1;
  const end    = limb.end ?? limb.tip ?? limb.effector ?? limb.foot ?? limb.hand ?? limb.bones?.[2] ?? -1;
  return { upper, middle, end };
}

function getLimbEndPos(rig, pose, limbKey) {
  const { end } = getLimbBoneIndices(rig, limbKey);
  if (end >= 0 && pose?.worldP?.[end]) return pose.worldP[end];
  return [0, 0, 0];
}

function findPrevNextKeyframes(clip, frameFloat) {
  const kfs = getClipKeyframes(clip)
    .map(getKeyframeFrame)
    .filter((f) => Number.isFinite(f))
    .sort((a, b) => a - b);
  if (kfs.length === 0) return { prev: null, next: null };
  let prev = null;
  let next = null;
  for (let i = 0; i < kfs.length; i++) {
    if (kfs[i] < frameFloat - 0.15) prev = kfs[i];
    if (kfs[i] > frameFloat + 0.15 && next === null) next = kfs[i];
  }
  return { prev, next };
}

function findActiveClipPin(clip, limbKey, frameFloat) {
  const pins = getClipPinsList(clip);
  const len = getClipFrameCount(clip);
  for (let i = 0; i < pins.length; i++) {
    const p = pins[i];
    if (p.limb !== limbKey) continue;
    const s = p.start ?? 0;
    const e = p.end ?? len;
    const atEnd = e >= len - 1e-6 && Math.abs(frameFloat - len) <= 1e-6;
    if (frameFloat >= s && (frameFloat < e || atEnd)) {
      return p;
    }
  }
  return null;
}

function isLimbPinnedInPose(pose, limbKey) {
  const active = pose?.activePins;
  if (!active) return false;
  if (Array.isArray(active)) {
    return active.some((p) => p === limbKey || p?.limb === limbKey || p?.name === limbKey);
  }
  const entry = active[limbKey];
  if (!entry) return false;
  if (typeof entry === 'boolean') return entry;
  if (typeof entry === 'number') return entry > 0.01;
  return Boolean(entry.active ?? entry.weight ?? entry.pinned ?? entry.pos ?? true);
}

function getActivePinPos(pose, rig, limbKey) {
  const lo = state.limbOverrides[limbKey];
  if (lo?.pinOverride === true && lo.anchor) {
    return v3Add(lo.anchor, lo.offset);
  }
  const clipPin = findActiveClipPin(state.clip, limbKey, state.frame);
  if (clipPin?.pos) {
    return lo ? v3Add(clipPin.pos, lo.offset) : clipPin.pos;
  }
  return getLimbEndPos(rig, pose, limbKey);
}

// ---------------------------------------------------------------------------
// IK Overrides Construction & Pose Evaluation
// ---------------------------------------------------------------------------
function hasNonZeroVec3(v) {
  return Math.abs(v[0]) > 1e-5 || Math.abs(v[1]) > 1e-5 || Math.abs(v[2]) > 1e-5;
}

function evaluatePoseWithOverrides(frameFloat) {
  if (!state.rig || !state.clip) return null;

  const rig = state.rig;
  const clip = state.clip;
  const hasHipsOffset = hasNonZeroVec3(state.hipsOffset);
  const hasAnyLimbOverride = LIMB_META.some((m) => {
    const lo = state.limbOverrides[m.key];
    return lo.pinOverride !== null || hasNonZeroVec3(lo.offset) || lo.easeFrames !== 3 || !lo.lockRot;
  });

  if (!hasHipsOffset && !hasAnyLimbOverride) {
    return evaluateClip(rig, clip, frameFloat, null);
  }

  // Build lightweight shallow clip wrapper for Hips Root Offset & pin ease/unpin overrides
  let evalClip = clip;
  if (hasHipsOffset) {
    const restP0 = rig.bones[0].restLocalP;
    const restQ0 = rig.bones[0].restLocalQ;
    const origTracks = clip.tracks || {};
    const hipsKeys = origTracks[0] || origTracks['0'] || null;
    let newHipsKeys;
    if (hipsKeys && hipsKeys.length > 0) {
      newHipsKeys = hipsKeys.map((k) => ({
        ...k,
        p: v3Add(k.p || restP0, state.hipsOffset),
      }));
    } else {
      const shifted = v3Add(restP0, state.hipsOffset);
      newHipsKeys = [
        { f: 0, p: shifted, q: restQ0, e: 'linear' },
        { f: getClipFrameCount(clip), p: shifted, q: restQ0, e: 'linear' },
      ];
    }
    evalClip = {
      ...clip,
      tracks: { ...origTracks, 0: newHipsKeys },
    };
  }

  // Filter explicitly unpinned limbs & apply live Pin Ease / Lock Rot settings to clip pins
  const origPins = clip.pins || [];
  if (origPins.length > 0) {
    const mappedPins = [];
    for (let i = 0; i < origPins.length; i++) {
      const p = origPins[i];
      const lo = state.limbOverrides[p.limb];
      if (lo && lo.pinOverride === false) continue; // User explicitly unpinned this limb
      mappedPins.push({
        ...p,
        lockRot: lo ? lo.lockRot : p.lockRot,
        ease: lo && lo.easeFrames !== 3 ? lo.easeFrames : (p.ease ?? 0),
      });
    }
    evalClip = evalClip === clip ? { ...clip, pins: mappedPins } : { ...evalClip, pins: mappedPins };
  }

  // Build exact `ikOverrides` expected by `evaluateClip(rig, clip, frameFloat, ikOverrides)`
  const ikOverrides = {};
  let hasIkOverrides = false;
  let basePose = null;

  for (const m of LIMB_META) {
    const lo = state.limbOverrides[m.key];
    const hasOff = hasNonZeroVec3(lo.offset);
    if (lo.pinOverride === false && !hasOff) continue;

    if (lo.pinOverride === true || hasOff) {
      let basePos = null;
      let baseRot = qId();

      const activePin = findActiveClipPin(clip, m.key, frameFloat);
      if (lo.pinOverride === true && lo.anchor) {
        basePos = lo.anchor;
        if (activePin?.rot) baseRot = activePin.rot;
      } else if (activePin?.pos) {
        basePos = activePin.pos;
        if (activePin.rot) baseRot = activePin.rot;
      } else {
        if (!basePose) basePose = evaluateClip(rig, evalClip, frameFloat, null);
        const { end } = getLimbBoneIndices(rig, m.key);
        basePos = end >= 0 ? basePose.worldP[end] : [0, 0, 0];
        baseRot = end >= 0 ? basePose.worldQ[end] : qId();
      }

      ikOverrides[m.key] = {
        pos: v3Add(basePos, lo.offset),
        rot: baseRot,
        lockRot: lo.lockRot,
        enabled: true,
      };
      hasIkOverrides = true;
    }
  }

  return evaluateClip(rig, evalClip, frameFloat, hasIkOverrides ? ikOverrides : null);
}

function rebuildTrailsCache() {
  if (!state.rig || !state.clip) return;
  const samples = Math.min(96, Math.max(32, getClipFrameCount(state.clip) * 2));
  const safeTrail = (target) => {
    try {
      const pts = computeMotionTrail(state.rig, state.clip, target, samples);
      return Array.isArray(pts) ? pts : [];
    } catch {
      return [];
    }
  };
  state.trailsCache.katana = safeTrail('katana');
  const rHand = getLimbBoneIndices(state.rig, 'rightArm').end;
  const lHand = getLimbBoneIndices(state.rig, 'leftArm').end;
  const rFoot = getLimbBoneIndices(state.rig, 'rightLeg').end;
  const lFoot = getLimbBoneIndices(state.rig, 'leftLeg').end;
  state.trailsCache.rightHand = rHand >= 0 ? safeTrail(rHand) : [];
  state.trailsCache.leftHand  = lHand >= 0 ? safeTrail(lHand) : [];
  state.trailsCache.rightFoot = rFoot >= 0 ? safeTrail(rFoot) : [];
  state.trailsCache.leftFoot  = lFoot >= 0 ? safeTrail(lFoot) : [];
  state.trailsCache.dirty = false;
}

function refreshFootSlideAudit() {
  if (!state.rig || !state.clip) return;
  try {
    const res = measureClipFootSlide(state.rig, state.clip);
    state.footSlideAudit = {
      maxSlideMM: Number(res?.maxSlideMM ?? 0),
      meanSlideMM: Number(res?.meanSlideMM ?? 0),
      pinnedFrames: Number(res?.pinnedFrames ?? 0),
      pinCount: Number(res?.pinCount ?? 0),
    };
  } catch (err) {
    console.warn('Foot slide audit warning:', err);
  }
  updateAuditUI();
}

// ---------------------------------------------------------------------------
// WebGPU Initialization & Resource Setup
// ---------------------------------------------------------------------------
function showGpuError(msg) {
  state.gpu.ready = false;
  state.gpu.errors.push(msg);
  if (dom.gpuErrorBanner) {
    dom.gpuErrorBanner.classList.remove('hidden');
    dom.gpuErrorMessage.textContent = msg;
  }
  if (dom.gpuStatusDot) {
    dom.gpuStatusDot.className = 'status-dot error';
  }
  if (dom.gpuStatusText) {
    dom.gpuStatusText.textContent = 'WebGPU Error';
  }
}

function interleaveMesh(meshData) {
  const pos = meshData.positions;
  const nrm = meshData.normals;
  const col = meshData.colors;
  const vCount = Math.floor(pos.length / 3);
  const verts = new Float32Array(vCount * 9);
  for (let i = 0; i < vCount; i++) {
    const o = i * 9;
    const s = i * 3;
    verts[o + 0] = pos[s + 0];
    verts[o + 1] = pos[s + 1];
    verts[o + 2] = pos[s + 2];
    verts[o + 3] = nrm[s + 0];
    verts[o + 4] = nrm[s + 1];
    verts[o + 5] = nrm[s + 2];
    verts[o + 6] = col ? col[s + 0] : 0.8;
    verts[o + 7] = col ? col[s + 1] : 0.8;
    verts[o + 8] = col ? col[s + 2] : 0.85;
  }
  const indices = meshData.indices instanceof Uint32Array
    ? meshData.indices
    : new Uint32Array(meshData.indices);
  return { verts, indices, indexCount: indices.length };
}

function uploadMeshGPU(device, meshData) {
  const { verts, indices, indexCount } = interleaveMesh(meshData);
  const vByteLen = Math.max(4, Math.ceil(verts.byteLength / 4) * 4);
  const iByteLen = Math.max(4, Math.ceil(indices.byteLength / 4) * 4);

  const vertexBuffer = device.createBuffer({
    size: vByteLen,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  if (verts.byteLength > 0) device.queue.writeBuffer(vertexBuffer, 0, verts);

  const indexBuffer = device.createBuffer({
    size: iByteLen,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  if (indices.byteLength > 0) device.queue.writeBuffer(indexBuffer, 0, indices);

  return {
    boneIdx: meshData.boneIdx ?? -1,
    vertexBuffer,
    indexBuffer,
    indexCount,
    roughness: meshData.roughness ?? 0.45,
    metallic: meshData.metallic ?? 0.08,
    emissive: meshData.emissive ?? 0.0,
  };
}

async function initWebGPU() {
  if (!navigator.gpu) {
    showGpuError('navigator.gpu is unavailable in this browser context. Please enable WebGPU.');
    return false;
  }
  let adapter;
  try {
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) adapter = await navigator.gpu.requestAdapter();
  } catch (e) {
    showGpuError(`Failed to request WebGPU adapter: ${e.message}`);
    return false;
  }
  if (!adapter) {
    showGpuError('No compatible WebGPU adapter was found on this machine.');
    return false;
  }

  let device;
  try {
    device = await adapter.requestDevice();
  } catch (e) {
    showGpuError(`Failed to create WebGPU device: ${e.message}`);
    return false;
  }

  device.addEventListener('uncapturederror', (event) => {
    const msg = event?.error?.message || String(event?.error || 'Unknown WebGPU error');
    state.gpu.errors.push(msg);
    console.error('[Flint Animator WebGPU Error]', msg);
  });

  const canvas = dom.canvas;
  const context = canvas.getContext('webgpu');
  if (!context) {
    showGpuError('Could not obtain a WebGPU canvas context.');
    return false;
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({
    device,
    format,
    alphaMode: 'opaque',
  });

  state.gpu.device = device;
  state.gpu.context = context;
  state.gpu.format = format;

  // Create shader modules
  const charModule = device.createShaderModule({ label: 'CHAR_WGSL', code: CHAR_WGSL });
  const floorModule = device.createShaderModule({ label: 'FLOOR_WGSL', code: FLOOR_WGSL });
  const lineModule = device.createShaderModule({ label: 'LINE_WGSL', code: LINE_WGSL });
  const bgModule = device.createShaderModule({ label: 'BG_WGSL', code: BG_WGSL });

  // Bind group layouts
  const charBGL = device.createBindGroupLayout({
    entries: [{
      binding: 0,
      visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
      buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: CHAR_UNIFORM_SIZE },
    }],
  });

  const simpleUniformBGL = device.createBindGroupLayout({
    entries: [{
      binding: 0,
      visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
      buffer: { type: 'uniform' },
    }],
  });

  const charVertexLayout = {
    arrayStride: 36,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x3' },
    ],
  };

  const lineVertexLayout = {
    arrayStride: 28,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x4' },
    ],
  };

  const alphaBlend = {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  };

  // 1. Background Studio Gradient Pipeline
  state.gpu.pipelines.bg = device.createRenderPipeline({
    label: 'bg-pipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [simpleUniformBGL] }),
    vertex: { module: bgModule, entryPoint: 'vs_main' },
    fragment: { module: bgModule, entryPoint: 'fs_main', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
  });

  // 2. Dojo Floor & Contact Shadow Pipeline
  state.gpu.pipelines.floor = device.createRenderPipeline({
    label: 'floor-pipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [simpleUniformBGL] }),
    vertex: { module: floorModule, entryPoint: 'vs_main' },
    fragment: { module: floorModule, entryPoint: 'fs_main', targets: [{ format, blend: alphaBlend }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  // 3a. Solid Character PBR + Cel-Rim Pipeline
  state.gpu.pipelines.charSolid = device.createRenderPipeline({
    label: 'char-solid-pipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [charBGL] }),
    vertex: { module: charModule, entryPoint: 'vs_main', buffers: [charVertexLayout] },
    fragment: { module: charModule, entryPoint: 'fs_main', targets: [{ format }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });

  // 3b. Onion-Skin Ghost Character Pipeline
  state.gpu.pipelines.charGhost = device.createRenderPipeline({
    label: 'char-ghost-pipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [charBGL] }),
    vertex: { module: charModule, entryPoint: 'vs_main', buffers: [charVertexLayout] },
    fragment: { module: charModule, entryPoint: 'fs_main', targets: [{ format, blend: alphaBlend }] },
    primitive: { topology: 'triangle-list', cullMode: 'back' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
  });

  // 4a. Depth-Tested 3D Line Pipeline (Motion Trails & Floor Pin Rings)
  state.gpu.pipelines.lineDepth = device.createRenderPipeline({
    label: 'line-depth-pipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [simpleUniformBGL] }),
    vertex: { module: lineModule, entryPoint: 'vs_main', buffers: [lineVertexLayout] },
    fragment: { module: lineModule, entryPoint: 'fs_main', targets: [{ format, blend: alphaBlend }] },
    primitive: { topology: 'line-list' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
  });

  // 4b. X-Ray 3D Line Pipeline (Skeleton Bones & Pin Crosshairs)
  state.gpu.pipelines.lineXray = device.createRenderPipeline({
    label: 'line-xray-pipeline',
    layout: device.createPipelineLayout({ bindGroupLayouts: [simpleUniformBGL] }),
    vertex: { module: lineModule, entryPoint: 'vs_main', buffers: [lineVertexLayout] },
    fragment: { module: lineModule, entryPoint: 'fs_main', targets: [{ format, blend: alphaBlend }] },
    primitive: { topology: 'line-list' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
  });

  // Allocate Uniform & Dynamic Vertex Buffers
  state.gpu.buffers.charUniform = device.createBuffer({
    label: 'char-uniform-pool',
    size: MAX_CHAR_DRAWS * CHAR_UNIFORM_STRIDE,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  state.gpu.buffers.floorUniform = device.createBuffer({
    label: 'floor-uniform',
    size: 144,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  state.gpu.buffers.lineUniform = device.createBuffer({
    label: 'line-uniform',
    size: 80,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  state.gpu.buffers.bgUniform = device.createBuffer({
    label: 'bg-uniform',
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  state.gpu.buffers.lineVerts = device.createBuffer({
    label: 'line-vertex-buffer',
    size: lineVertexStaging.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });

  // Bind Groups
  state.gpu.bindGroups.char = device.createBindGroup({
    layout: charBGL,
    entries: [{
      binding: 0,
      resource: { buffer: state.gpu.buffers.charUniform, offset: 0, size: CHAR_UNIFORM_SIZE },
    }],
  });

  state.gpu.bindGroups.floor = device.createBindGroup({
    layout: simpleUniformBGL,
    entries: [{ binding: 0, resource: { buffer: state.gpu.buffers.floorUniform } }],
  });

  state.gpu.bindGroups.line = device.createBindGroup({
    layout: simpleUniformBGL,
    entries: [{ binding: 0, resource: { buffer: state.gpu.buffers.lineUniform } }],
  });

  state.gpu.bindGroups.bg = device.createBindGroup({
    layout: simpleUniformBGL,
    entries: [{ binding: 0, resource: { buffer: state.gpu.buffers.bgUniform } }],
  });

  // Upload Ninja character parts + Katana meshes
  const meshBundle = buildNinjaPartsMeshData(state.rig);
  state.gpu.partMeshes = (meshBundle.parts || []).map((p) => uploadMeshGPU(device, p));
  state.gpu.katanaMesh = meshBundle.katana ? uploadMeshGPU(device, meshBundle.katana) : null;

  ensureCanvasSize();

  state.gpu.ready = true;
  dom.gpuStatusDot.className = 'status-dot ready';
  dom.gpuStatusText.textContent = 'WebGPU Ready';
  return true;
}

function ensureCanvasSize() {
  const wrap = dom.viewportWrap;
  if (!wrap) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(wrap.clientWidth * dpr));
  const h = Math.max(1, Math.floor(wrap.clientHeight * dpr));

  if (dom.canvas.width !== w || dom.canvas.height !== h) {
    dom.canvas.width = w;
    dom.canvas.height = h;
  }
  if (dom.poseGridCanvas.width !== w || dom.poseGridCanvas.height !== h) {
    dom.poseGridCanvas.width = w;
    dom.poseGridCanvas.height = h;
  }

  if (state.gpu.device && (state.gpu.depthWidth !== w || state.gpu.depthHeight !== h)) {
    if (state.gpu.depthTexture) state.gpu.depthTexture.destroy();
    state.gpu.depthTexture = state.gpu.device.createTexture({
      size: [w, h],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    state.gpu.depthWidth = w;
    state.gpu.depthHeight = h;
  }
}

// ---------------------------------------------------------------------------
// 3D Line Builder (Skeleton Bones, Pin Anchors, Motion Trails)
// ---------------------------------------------------------------------------
let lineVertCursor = 0;

function pushLine(ax, ay, az, bx, by, bz, r, g, b, a = 1.0) {
  if (lineVertCursor + 2 > MAX_LINE_VERTS) return;
  let o = lineVertCursor * LINE_FLOATS_PER_VERT;
  lineVertexStaging[o + 0] = ax;
  lineVertexStaging[o + 1] = ay;
  lineVertexStaging[o + 2] = az;
  lineVertexStaging[o + 3] = r;
  lineVertexStaging[o + 4] = g;
  lineVertexStaging[o + 5] = b;
  lineVertexStaging[o + 6] = a;
  o += LINE_FLOATS_PER_VERT;
  lineVertexStaging[o + 0] = bx;
  lineVertexStaging[o + 1] = by;
  lineVertexStaging[o + 2] = bz;
  lineVertexStaging[o + 3] = r;
  lineVertexStaging[o + 4] = g;
  lineVertexStaging[o + 5] = b;
  lineVertexStaging[o + 6] = a;
  lineVertCursor += 2;
}

function pushLineGradient(a, b, ca, cb) {
  if (lineVertCursor + 2 > MAX_LINE_VERTS) return;
  let o = lineVertCursor * LINE_FLOATS_PER_VERT;
  lineVertexStaging[o + 0] = a[0];
  lineVertexStaging[o + 1] = a[1];
  lineVertexStaging[o + 2] = a[2];
  lineVertexStaging[o + 3] = ca[0];
  lineVertexStaging[o + 4] = ca[1];
  lineVertexStaging[o + 5] = ca[2];
  lineVertexStaging[o + 6] = ca[3];
  o += LINE_FLOATS_PER_VERT;
  lineVertexStaging[o + 0] = b[0];
  lineVertexStaging[o + 1] = b[1];
  lineVertexStaging[o + 2] = b[2];
  lineVertexStaging[o + 3] = cb[0];
  lineVertexStaging[o + 4] = cb[1];
  lineVertexStaging[o + 5] = cb[2];
  lineVertexStaging[o + 6] = cb[3];
  lineVertCursor += 2;
}

function pushRingXZ(cx, cy, cz, radius, segs, r, g, b, a) {
  for (let i = 0; i < segs; i++) {
    const t0 = (i / segs) * Math.PI * 2;
    const t1 = ((i + 1) / segs) * Math.PI * 2;
    pushLine(
      cx + Math.cos(t0) * radius, cy, cz + Math.sin(t0) * radius,
      cx + Math.cos(t1) * radius, cy, cz + Math.sin(t1) * radius,
      r, g, b, a
    );
  }
}

function pushDiamondJoint(p, size, r, g, b, a) {
  const [x, y, z] = p;
  const s = size;
  const pts = [
    [x, y + s, z], [x, y - s, z],
    [x + s, y, z], [x - s, y, z],
    [x, y, z + s], [x, y, z - s],
  ];
  const edges = [
    [0, 2], [0, 3], [0, 4], [0, 5],
    [1, 2], [1, 3], [1, 4], [1, 5],
    [2, 4], [4, 3], [3, 5], [5, 2],
  ];
  for (const [i, j] of edges) {
    pushLine(pts[i][0], pts[i][1], pts[i][2], pts[j][0], pts[j][1], pts[j][2], r, g, b, a);
  }
}

function pushBoneOctahedron(pA, pB, r, g, b, a) {
  const dir = v3Sub(pB, pA);
  const len = v3Len(dir);
  if (len < 0.005) return;
  const d = v3Scale(dir, 1 / len);
  const ref = Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u = v3Norm(v3Cross(d, ref));
  const v = v3Cross(d, u);
  const w = Math.min(len * 0.14, 0.032);
  const mid = v3Add(pA, v3Scale(dir, 0.22));
  const c0 = v3Add(mid, v3Scale(u, w));
  const c1 = v3Add(mid, v3Scale(v, w));
  const c2 = v3Add(mid, v3Scale(u, -w));
  const c3 = v3Add(mid, v3Scale(v, -w));
  const ring = [c0, c1, c2, c3];
  for (let i = 0; i < 4; i++) {
    const nxt = ring[(i + 1) % 4];
    pushLine(pA[0], pA[1], pA[2], ring[i][0], ring[i][1], ring[i][2], r, g, b, a);
    pushLine(ring[i][0], ring[i][1], ring[i][2], pB[0], pB[1], pB[2], r, g, b, a);
    pushLine(ring[i][0], ring[i][1], ring[i][2], nxt[0], nxt[1], nxt[2], r, g, b, a * 0.85);
  }
}

function pushPinAnchorGizmo(pos, rgb, pulse) {
  const [x, y, z] = pos;
  const [r, g, b] = rgb;
  const rad = 0.095 + 0.012 * Math.sin(pulse * 4.5);
  // Horizontal floor/world ring + inner ring
  pushRingXZ(x, y + 0.006, z, rad, 24, r, g, b, 0.98);
  pushRingXZ(x, y + 0.006, z, rad * 0.55, 16, 1.0, 1.0, 1.0, 0.72);
  // Glowing 3D crosshair
  const s = 0.13;
  pushLine(x - s, y + 0.006, z, x + s, y + 0.006, z, r, g, b, 0.95);
  pushLine(x, y + 0.006, z - s, x, y + 0.006, z + s, r, g, b, 0.95);
  pushLine(x, y, z, x, y + 0.11, z, 1.0, 0.95, 0.65, 0.9);
  pushDiamondJoint([x, y + 0.015, z], 0.025, 1.0, 1.0, 1.0, 0.95);
}

function pushTrailArc(points, colStart, colEnd, alphaScale = 0.9) {
  if (!points || points.length < 2) return;
  const n = points.length;
  for (let i = 0; i < n - 1; i++) {
    const t0 = i / (n - 1);
    const t1 = (i + 1) / (n - 1);
    const a0 = Math.sin(t0 * Math.PI) * 0.65 + 0.35;
    const a1 = Math.sin(t1 * Math.PI) * 0.65 + 0.35;
    const c0 = [
      colStart[0] + (colEnd[0] - colStart[0]) * t0,
      colStart[1] + (colEnd[1] - colStart[1]) * t0,
      colStart[2] + (colEnd[2] - colStart[2]) * t0,
      a0 * alphaScale,
    ];
    const c1 = [
      colStart[0] + (colEnd[0] - colStart[0]) * t1,
      colStart[1] + (colEnd[1] - colStart[1]) * t1,
      colStart[2] + (colEnd[2] - colStart[2]) * t1,
      a1 * alphaScale,
    ];
    pushLineGradient(points[i], points[i + 1], c0, c1);
  }
}

function boneSideColor(boneName) {
  const lower = String(boneName || '').toLowerCase();
  if (lower.startsWith('left') || lower.includes('_l') || lower.endsWith('l')) {
    return [0.22, 0.78, 0.98]; // Cyan (Left)
  }
  if (lower.startsWith('right') || lower.includes('_r') || lower.endsWith('r')) {
    return [0.98, 0.28, 0.44]; // Rose (Right)
  }
  return [0.98, 0.78, 0.24]; // Gold (Center spine/head/hips)
}

function buildOverlayLines(pose) {
  lineVertCursor = 0;

  // --- Segment 1: Depth-tested lines (Motion Trails + Floor Pin Contact Rings) ---
  if (state.overlays.trail) {
    if (state.trailsCache.dirty) rebuildTrailsCache();
    if (state.overlays.katana && state.trailsCache.katana.length > 1) {
      // Bright katana blade slash ribbon (violet -> electric cyan -> white-gold)
      pushTrailArc(state.trailsCache.katana, [0.55, 0.32, 0.98], [0.22, 0.92, 1.0], 0.95);
    }
    pushTrailArc(state.trailsCache.rightHand, [0.98, 0.42, 0.24], [1.0, 0.80, 0.35], 0.55);
    pushTrailArc(state.trailsCache.leftHand,  [0.14, 0.75, 0.58], [0.35, 0.95, 0.82], 0.45);
    pushTrailArc(state.trailsCache.leftFoot,  [0.20, 0.65, 0.95], [0.45, 0.88, 1.0], 0.40);
    pushTrailArc(state.trailsCache.rightFoot, [0.92, 0.22, 0.40], [1.0, 0.52, 0.65], 0.40);
  }

  const depthLineCount = lineVertCursor;

  // --- Segment 2: X-Ray lines (Skeleton Bones + Active World Pin Anchors) ---
  if (state.overlays.bones && pose?.worldP && state.rig?.bones) {
    const bones = state.rig.bones;
    for (let i = 0; i < bones.length; i++) {
      const pIdx = getBoneParent(bones[i]);
      const p = pose.worldP[i];
      if (!p) continue;
      const [r, g, b] = boneSideColor(getBoneName(bones[i], i));
      pushDiamondJoint(p, 0.017, r, g, b, 0.95);
      if (pIdx >= 0 && pose.worldP[pIdx]) {
        pushBoneOctahedron(pose.worldP[pIdx], p, r, g, b, 0.88);
      }
    }
  }

  // Always show glowing 3D pin anchor gizmos whenever any limb is pinned!
  for (const m of LIMB_META) {
    const pinned = isLimbPinnedInPose(pose, m.key) || state.limbOverrides[m.key].pinOverride === true;
    if (pinned) {
      const pPos = getActivePinPos(pose, state.rig, m.key);
      pushPinAnchorGizmo(pPos, m.colorRGB, state.timeSec);
    }
  }

  const xrayLineCount = lineVertCursor - depthLineCount;
  return { depthLineCount, xrayLineCount };
}

// ---------------------------------------------------------------------------
// Camera Matrix Computation
// ---------------------------------------------------------------------------
function updateCameraMatrix(aspect) {
  const c = state.camera;
  const cp = Math.cos(c.pitch);
  const sp = Math.sin(c.pitch);
  const cy = Math.cos(c.yaw);
  const sy = Math.sin(c.yaw);
  c.eye = [
    c.target[0] + c.dist * cp * sy,
    c.target[1] + c.dist * sp,
    c.target[2] + c.dist * cp * cy,
  ];
  const view = m4LookAt(c.eye, c.target, [0, 1, 0]);
  const proj = m4Perspective((42 * Math.PI) / 180, Math.max(aspect, 0.1), 0.05, 60.0);
  c.vp = m4Mul(proj, view);
}

function projectWorldToScreen(vp, p, width, height) {
  const x = vp[0] * p[0] + vp[4] * p[1] + vp[8]  * p[2] + vp[12];
  const y = vp[1] * p[0] + vp[5] * p[1] + vp[9]  * p[2] + vp[13];
  const z = vp[2] * p[0] + vp[6] * p[1] + vp[10] * p[2] + vp[14];
  const w = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
  if (w <= 0.001) return null;
  const nx = x / w;
  const ny = y / w;
  return {
    x: (nx * 0.5 + 0.5) * width,
    y: (0.5 - ny * 0.5) * height,
    z: z / w,
  };
}

// ---------------------------------------------------------------------------
// Blue Pose-Comparison Calibration Grid (Canvas2D synchronized to 3D Camera)
// ---------------------------------------------------------------------------
function drawBluePoseGrid(pose) {
  const canvas = dom.poseGridCanvas;
  if (!state.overlays.poseGrid) {
    canvas.classList.add('hidden');
    return;
  }
  canvas.classList.remove('hidden');
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  ctx.clearRect(0, 0, w, h);

  // Subtle cyan-blue blueprint tint vignette border
  ctx.save();
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.25)';
  ctx.lineWidth = 2 * dpr;
  ctx.strokeRect(8 * dpr, 8 * dpr, w - 16 * dpr, h - 16 * dpr);

  // Choose calibration plane perpendicular to camera horizontal viewing axis
  const camYaw = state.camera.yaw;
  const useSidePlane = Math.abs(Math.sin(camYaw)) > 0.707;
  const vp = state.camera.vp;
  const toWorld = (u, y) => (useSidePlane ? [0, y, u] : [u, y, 0]);

  const uMin = -1.6;
  const uMax = 1.6;
  const yMin = 0.0;
  const yMax = 2.1;

  // Draw minor 0.1m grid lines
  ctx.lineWidth = 1 * dpr;
  for (let i = -16; i <= 16; i++) {
    const u = i * 0.1;
    const isMajor = i % 5 === 0;
    const p0 = projectWorldToScreen(vp, toWorld(u, yMin), w, h);
    const p1 = projectWorldToScreen(vp, toWorld(u, yMax), w, h);
    if (!p0 || !p1) continue;
    ctx.beginPath();
    ctx.strokeStyle = i === 0
      ? 'rgba(56, 189, 248, 0.65)'
      : isMajor
        ? 'rgba(56, 189, 248, 0.34)'
        : 'rgba(56, 189, 248, 0.12)';
    ctx.lineWidth = (i === 0 ? 1.8 : isMajor ? 1.2 : 0.8) * dpr;
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();

    if (isMajor) {
      ctx.font = `600 ${10 * dpr}px "JetBrains Mono", monospace`;
      ctx.fillStyle = 'rgba(125, 211, 252, 0.85)';
      ctx.textAlign = 'center';
      ctx.fillText(`${u.toFixed(1)}m`, p0.x, p0.y + 13 * dpr);
    }
  }

  for (let j = 0; j <= 21; j++) {
    const y = j * 0.1;
    const isMajor = j % 5 === 0;
    const p0 = projectWorldToScreen(vp, toWorld(uMin, y), w, h);
    const p1 = projectWorldToScreen(vp, toWorld(uMax, y), w, h);
    if (!p0 || !p1) continue;
    ctx.beginPath();
    ctx.strokeStyle = j === 0
      ? 'rgba(56, 189, 248, 0.72)'
      : isMajor
        ? 'rgba(56, 189, 248, 0.38)'
        : 'rgba(56, 189, 248, 0.12)';
    ctx.lineWidth = (j === 0 ? 1.8 : isMajor ? 1.2 : 0.8) * dpr;
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();

    if (isMajor) {
      ctx.font = `700 ${10 * dpr}px "JetBrains Mono", monospace`;
      ctx.fillStyle = 'rgba(186, 230, 253, 0.92)';
      ctx.textAlign = 'right';
      ctx.fillText(`${y.toFixed(2)}m`, p0.x - 6 * dpr, p0.y + 3 * dpr);
    }
  }

  // Live Pose Calibration Callouts (Hips Y, Head Y, L/R Foot Y)
  if (pose?.worldP) {
    const hipsIdx = state.rig?.boneIndex?.hips ?? 0;
    const headIdx = state.rig?.boneIndex?.head ?? -1;
    const lFootIdx = getLimbBoneIndices(state.rig, 'leftLeg').end;
    const rFootIdx = getLimbBoneIndices(state.rig, 'rightLeg').end;

    const markers = [
      { label: 'HEAD', pos: headIdx >= 0 ? pose.worldP[headIdx] : null, color: '#fbbf24' },
      { label: 'HIPS', pos: pose.worldP[hipsIdx], color: '#38bdf8' },
      { label: 'L.FT', pos: lFootIdx >= 0 ? pose.worldP[lFootIdx] : null, color: '#38bdf8' },
      { label: 'R.FT', pos: rFootIdx >= 0 ? pose.worldP[rFootIdx] : null, color: '#f43f5e' },
    ];

    ctx.font = `700 ${10 * dpr}px "JetBrains Mono", monospace`;
    for (const mk of markers) {
      if (!mk.pos) continue;
      const scr = projectWorldToScreen(vp, mk.pos, w, h);
      const edge = projectWorldToScreen(vp, toWorld(uMax, mk.pos[1]), w, h);
      if (!scr || !edge) continue;
      ctx.beginPath();
      ctx.setLineDash([4 * dpr, 4 * dpr]);
      ctx.strokeStyle = mk.color;
      ctx.lineWidth = 1.1 * dpr;
      ctx.moveTo(scr.x, scr.y);
      ctx.lineTo(edge.x, edge.y);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = mk.color;
      ctx.textAlign = 'left';
      ctx.fillText(`${mk.label} ${mk.pos[1].toFixed(3)}m`, edge.x + 6 * dpr, edge.y + 3 * dpr);
    }
  }

  // Blueprint header badge top-right of canvas
  ctx.font = `700 ${10.5 * dpr}px "JetBrains Mono", monospace`;
  ctx.fillStyle = 'rgba(125, 211, 252, 0.9)';
  ctx.textAlign = 'right';
  ctx.fillText(
    `POSE CALIBRATION GRID · 0.10m / 0.50m (${useSidePlane ? 'Z-Y PROFILE' : 'X-Y FRONTAL'})`,
    w - 18 * dpr,
    24 * dpr
  );
  ctx.restore();
}

// ---------------------------------------------------------------------------
// Character Uniform Packing Helper
// ---------------------------------------------------------------------------
function writeCharUniformSlot(slotIdx, mvp, model, camPos, matParams, tint, extra) {
  if (slotIdx >= MAX_CHAR_DRAWS) return;
  const base = (slotIdx * CHAR_UNIFORM_STRIDE) / 4;
  charUniformStaging.set(mvp, base + 0);
  charUniformStaging.set(model, base + 16);
  charUniformStaging[base + 32] = camPos[0];
  charUniformStaging[base + 33] = camPos[1];
  charUniformStaging[base + 34] = camPos[2];
  charUniformStaging[base + 35] = 1.0;

  charUniformStaging[base + 36] = matParams[0]; // roughness
  charUniformStaging[base + 37] = matParams[1]; // metallic
  charUniformStaging[base + 38] = matParams[2]; // emissive
  charUniformStaging[base + 39] = matParams[3]; // alpha

  charUniformStaging[base + 40] = tint[0];
  charUniformStaging[base + 41] = tint[1];
  charUniformStaging[base + 42] = tint[2];
  charUniformStaging[base + 43] = tint[3]; // ghostMode

  charUniformStaging[base + 44] = extra[0]; // celStrength
  charUniformStaging[base + 45] = extra[1]; // rimBoost
  charUniformStaging[base + 46] = extra[2]; // highlight
  charUniformStaging[base + 47] = extra[3];
}

// ---------------------------------------------------------------------------
// Main Frame Render (Pure WebGPU)
// ---------------------------------------------------------------------------
function renderFrame() {
  if (!state.gpu.ready || !state.rig || !state.clip) return;
  ensureCanvasSize();

  const device = state.gpu.device;
  const aspect = dom.canvas.width / Math.max(1, dom.canvas.height);
  updateCameraMatrix(aspect);

  const pose = evaluatePoseWithOverrides(state.frame);
  state.lastPose = pose;

  const vp = state.camera.vp;
  const eye = state.camera.eye;

  // Pack draw calls into uniform pool
  const solidDraws = [];
  const ghostDraws = [];
  let slotCursor = 0;

  // Helper to queue all body parts + katana for a given pose
  const queuePoseDraws = (targetPose, tint, alpha, ghostMode, listOut) => {
    if (!targetPose?.worldP || !targetPose?.worldQ) return;
    for (const pm of state.gpu.partMeshes) {
      if (pm.indexCount === 0 || pm.boneIdx < 0 || !targetPose.worldP[pm.boneIdx]) continue;
      const model = m4FromTRS(targetPose.worldP[pm.boneIdx], targetPose.worldQ[pm.boneIdx], [1, 1, 1]);
      const mvp = m4Mul(vp, model);
      const slot = slotCursor++;
      writeCharUniformSlot(
        slot,
        mvp,
        model,
        eye,
        [pm.roughness, pm.metallic, pm.emissive, alpha],
        [tint[0], tint[1], tint[2], ghostMode],
        [0.85, 0.65, 0.0, 0.0]
      );
      listOut.push({ mesh: pm, slot });
    }

    if (
      state.overlays.katana &&
      state.gpu.katanaMesh &&
      state.gpu.katanaMesh.indexCount > 0 &&
      targetPose.prop &&
      targetPose.prop.visible !== false &&
      targetPose.prop.worldP &&
      targetPose.prop.worldQ
    ) {
      const km = state.gpu.katanaMesh;
      const model = m4FromTRS(targetPose.prop.worldP, targetPose.prop.worldQ, [1, 1, 1]);
      const mvp = m4Mul(vp, model);
      const slot = slotCursor++;
      writeCharUniformSlot(
        slot,
        mvp,
        model,
        eye,
        [km.roughness, km.metallic, km.emissive, alpha],
        [tint[0], tint[1], tint[2], ghostMode],
        [0.35, 1.0, 0.0, 0.0]
      );
      listOut.push({ mesh: km, slot });
    }
  };

  // 1. Queue Solid Character + Katana
  queuePoseDraws(pose, [1.0, 1.0, 1.0], 1.0, 0.0, solidDraws);

  // 2. Queue Onion-Skin Ghosts (Prev Key = Cyan, Next Key = Magenta)
  if (state.overlays.ghosts) {
    const { prev, next } = findPrevNextKeyframes(state.clip, state.frame);
    if (prev !== null) {
      const prevPose = evaluateClip(state.rig, state.clip, prev, null);
      queuePoseDraws(prevPose, [0.16, 0.85, 1.0], 0.38, 1.0, ghostDraws);
    }
    if (next !== null) {
      const nextPose = evaluateClip(state.rig, state.clip, next, null);
      queuePoseDraws(nextPose, [1.0, 0.22, 0.65], 0.38, 1.0, ghostDraws);
    }
  }

  // Upload character uniforms in ONE transfer
  if (slotCursor > 0) {
    device.queue.writeBuffer(
      state.gpu.buffers.charUniform,
      0,
      charUniformStaging.buffer,
      0,
      slotCursor * CHAR_UNIFORM_STRIDE
    );
  }

  // Pack Background uniform
  bgUniformStaging[0] = aspect;
  bgUniformStaging[1] = state.overlays.poseGrid ? 1.0 : 0.0;
  bgUniformStaging[2] = state.timeSec;
  bgUniformStaging[3] = 0.0;
  device.queue.writeBuffer(state.gpu.buffers.bgUniform, 0, bgUniformStaging);

  // Pack Dojo Floor + Contact Shadow uniforms
  const footL = getLimbEndPos(state.rig, pose, 'leftLeg');
  const footR = getLimbEndPos(state.rig, pose, 'rightLeg');
  const hipsIdx = state.rig?.boneIndex?.hips ?? 0;
  const hipsP = pose?.worldP?.[hipsIdx] ?? [0, 0.9, 0];
  const pinL = isLimbPinnedInPose(pose, 'leftLeg') || state.limbOverrides.leftLeg.pinOverride === true ? 1.0 : 0.0;
  const pinR = isLimbPinnedInPose(pose, 'rightLeg') || state.limbOverrides.rightLeg.pinOverride === true ? 1.0 : 0.0;

  floorUniformStaging.set(vp, 0);
  floorUniformStaging[16] = eye[0];
  floorUniformStaging[17] = eye[1];
  floorUniformStaging[18] = eye[2];
  floorUniformStaging[19] = 1.0;

  floorUniformStaging[20] = footL[0];
  floorUniformStaging[21] = footL[1];
  floorUniformStaging[22] = footL[2];
  floorUniformStaging[23] = pinL;

  floorUniformStaging[24] = footR[0];
  floorUniformStaging[25] = footR[1];
  floorUniformStaging[26] = footR[2];
  floorUniformStaging[27] = pinR;

  floorUniformStaging[28] = hipsP[0];
  floorUniformStaging[29] = hipsP[1];
  floorUniformStaging[30] = hipsP[2];
  floorUniformStaging[31] = 1.0;

  floorUniformStaging[32] = state.timeSec;
  floorUniformStaging[33] = 2.0;
  floorUniformStaging[34] = 0.0;
  floorUniformStaging[35] = 0.0;
  device.queue.writeBuffer(state.gpu.buffers.floorUniform, 0, floorUniformStaging);

  // Pack 3D Line Overlay geometry (Trails + Skeleton + Pin Anchors)
  const { depthLineCount, xrayLineCount } = buildOverlayLines(pose);
  const totalLineVerts = depthLineCount + xrayLineCount;
  if (totalLineVerts > 0) {
    lineUniformStaging.set(vp, 0);
    lineUniformStaging[16] = 1.0;    // opacityScale
    lineUniformStaging[17] = 0.0005; // tiny depth bias so trails never z-fight floor
    lineUniformStaging[18] = 0.0;
    lineUniformStaging[19] = 0.0;
    device.queue.writeBuffer(state.gpu.buffers.lineUniform, 0, lineUniformStaging);
    device.queue.writeBuffer(
      state.gpu.buffers.lineVerts,
      0,
      lineVertexStaging.buffer,
      0,
      totalLineVerts * LINE_FLOATS_PER_VERT * 4
    );
  }

  // Encode WebGPU Render Pass
  const encoder = device.createCommandEncoder({ label: 'flint-animator-frame' });
  const colorView = state.gpu.context.getCurrentTexture().createView();
  const depthView = state.gpu.depthTexture.createView();

  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: colorView,
      clearValue: { r: 0.051, g: 0.063, b: 0.090, a: 1.0 },
      loadOp: 'clear',
      storeOp: 'store',
    }],
    depthStencilAttachment: {
      view: depthView,
      depthClearValue: 1.0,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
    },
  });

  // Pass 1: Studio Gradient Backdrop
  pass.setPipeline(state.gpu.pipelines.bg);
  pass.setBindGroup(0, state.gpu.bindGroups.bg);
  pass.draw(3, 1, 0, 0);

  // Pass 2: Dojo Floor & Contact Shadows
  pass.setPipeline(state.gpu.pipelines.floor);
  pass.setBindGroup(0, state.gpu.bindGroups.floor);
  pass.draw(6, 1, 0, 0);

  // Pass 3: Opaque Character Parts + Katana
  if (solidDraws.length > 0) {
    pass.setPipeline(state.gpu.pipelines.charSolid);
    for (const d of solidDraws) {
      pass.setBindGroup(0, state.gpu.bindGroups.char, [d.slot * CHAR_UNIFORM_STRIDE]);
      pass.setVertexBuffer(0, d.mesh.vertexBuffer);
      pass.setIndexBuffer(d.mesh.indexBuffer, 'uint32');
      pass.drawIndexed(d.mesh.indexCount, 1, 0, 0, 0);
    }
  }

  // Pass 4: Onion-Skin Ghosts (translucent prev/next keyframes)
  if (ghostDraws.length > 0) {
    pass.setPipeline(state.gpu.pipelines.charGhost);
    for (const d of ghostDraws) {
      pass.setBindGroup(0, state.gpu.bindGroups.char, [d.slot * CHAR_UNIFORM_STRIDE]);
      pass.setVertexBuffer(0, d.mesh.vertexBuffer);
      pass.setIndexBuffer(d.mesh.indexBuffer, 'uint32');
      pass.drawIndexed(d.mesh.indexCount, 1, 0, 0, 0);
    }
  }

  // Pass 5: Depth-Tested Motion Trails
  if (depthLineCount > 0) {
    pass.setPipeline(state.gpu.pipelines.lineDepth);
    pass.setBindGroup(0, state.gpu.bindGroups.line);
    pass.setVertexBuffer(0, state.gpu.buffers.lineVerts);
    pass.draw(depthLineCount, 1, 0, 0);
  }

  // Pass 6: X-Ray Skeleton Bones & World Pin Anchors
  if (xrayLineCount > 0) {
    pass.setPipeline(state.gpu.pipelines.lineXray);
    pass.setBindGroup(0, state.gpu.bindGroups.line);
    pass.setVertexBuffer(0, state.gpu.buffers.lineVerts);
    pass.draw(xrayLineCount, 1, depthLineCount, 0);
  }

  pass.end();
  device.queue.submit([encoder.finish()]);

  // Synchronize 2D Overlays & Live Telemetry
  drawBluePoseGrid(pose);
  drawTimeline();
  updateLiveFrameHUD(pose);
}

// ---------------------------------------------------------------------------
// Interactive Timeline Scrubber Canvas
// ---------------------------------------------------------------------------
const timelineLayout = {
  labelW: 72,
  padRight: 16,
  rulerH: 22,
  trackH: 15,
};

function drawTimeline() {
  const canvas = dom.timelineCanvas;
  const wrap = dom.timelineWrap;
  if (!canvas || !wrap || !state.clip) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(wrap.clientWidth * dpr));
  const h = Math.max(1, Math.floor(wrap.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, w, h);

  const totalFrames = Math.max(1, getClipFrameCount(state.clip));
  const labelW = timelineLayout.labelW * dpr;
  const padR = timelineLayout.padRight * dpr;
  const rulerH = timelineLayout.rulerH * dpr;
  const trackW = Math.max(10, w - labelW - padR);
  const frameToX = (f) => labelW + (Math.max(0, Math.min(totalFrames, f)) / totalFrames) * trackW;

  // Track rows: Keyframes, L Foot, R Foot, L Hand, R Hand, Katana
  const rows = [
    { id: 'keys',     label: 'Keys',    color: '#fbbf24' },
    { id: 'leftLeg',  label: 'L Foot',  color: '#38bdf8' },
    { id: 'rightLeg', label: 'R Foot',  color: '#f43f5e' },
    { id: 'leftArm',  label: 'L Hand',  color: '#34d399' },
    { id: 'rightArm', label: 'R Hand',  color: '#fb923c' },
    { id: 'katana',   label: 'Katana',  color: '#a78bfa' },
  ];
  const rowH = (h - rulerH) / rows.length;

  // Background lanes
  ctx.fillStyle = '#0e121b';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#131825';
  ctx.fillRect(0, 0, labelW, h);
  ctx.fillStyle = '#141a28';
  ctx.fillRect(0, 0, w, rulerH);

  // Subtle horizontal lane dividers & labels
  ctx.font = `600 ${9.5 * dpr}px "Inter", sans-serif`;
  ctx.textBaseline = 'middle';
  for (let i = 0; i < rows.length; i++) {
    const y0 = rulerH + i * rowH;
    if (i % 2 === 1) {
      ctx.fillStyle = 'rgba(255,255,255,0.018)';
      ctx.fillRect(labelW, y0, w - labelW, rowH);
    }
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, y0);
    ctx.lineTo(w, y0);
    ctx.stroke();

    ctx.fillStyle = rows[i].color;
    ctx.fillRect(6 * dpr, y0 + rowH * 0.28, 3 * dpr, rowH * 0.44);
    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'left';
    ctx.fillText(rows[i].label, 14 * dpr, y0 + rowH * 0.52);
  }

  // Frame ticks on ruler
  const majorStep = totalFrames <= 40 ? 5 : 10;
  ctx.font = `600 ${9 * dpr}px "JetBrains Mono", monospace`;
  ctx.textAlign = 'center';
  for (let f = 0; f <= totalFrames; f++) {
    const x = frameToX(f);
    const isMaj = f % majorStep === 0 || f === totalFrames;
    ctx.strokeStyle = isMaj ? 'rgba(148, 163, 184, 0.38)' : 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(x, isMaj ? rulerH * 0.45 : rulerH * 0.7);
    ctx.lineTo(x, rulerH);
    ctx.stroke();

    if (isMaj) {
      ctx.fillStyle = '#94a3b8';
      ctx.fillText(String(f), x, rulerH * 0.28);
      // Faint vertical grid line
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.05)';
      ctx.beginPath();
      ctx.moveTo(x, rulerH);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
  }

  // Row 0: Yellow Keyframe Diamonds
  const kfs = getClipKeyframes(state.clip);
  const keyY = rulerH + rowH * 0.5;
  const dSz = Math.min(4.8 * dpr, rowH * 0.34);
  for (const kf of kfs) {
    const f = getKeyframeFrame(kf);
    const x = frameToX(f);
    ctx.save();
    ctx.translate(x, keyY);
    ctx.rotate(Math.PI / 4);
    ctx.fillStyle = '#fbbf24';
    ctx.strokeStyle = '#0d1017';
    ctx.lineWidth = 1.2 * dpr;
    ctx.fillRect(-dSz, -dSz, dSz * 2, dSz * 2);
    ctx.strokeRect(-dSz, -dSz, dSz * 2, dSz * 2);
    ctx.restore();
  }

  // Rows 1-4: Colored Horizontal Pin Bars
  const pins = getClipPinsList(state.clip);
  const limbRowMap = { leftLeg: 1, rightLeg: 2, leftArm: 3, rightArm: 4 };
  for (const pin of pins) {
    const rIdx = limbRowMap[pin.limb];
    if (rIdx === undefined) continue;
    const sF = pin.startFrame ?? pin.start ?? pin.from ?? 0;
    const eF = pin.endFrame ?? pin.end ?? pin.to ?? totalFrames;
    const x0 = frameToX(sF);
    const x1 = Math.max(x0 + 4 * dpr, frameToX(eF));
    const yMid = rulerH + rIdx * rowH + rowH * 0.5;
    const barH = Math.max(5 * dpr, rowH * 0.48);

    ctx.fillStyle = rows[rIdx].color;
    ctx.globalAlpha = 0.85;
    ctx.beginPath();
    ctx.roundRect(x0, yMid - barH * 0.5, x1 - x0, barH, 3 * dpr);
    ctx.fill();
    ctx.globalAlpha = 1.0;

    // Ease-in/out ticks
    const easeF = pin.ease ?? pin.easeFrames ?? 0;
    if (easeF > 0) {
      ctx.fillStyle = 'rgba(255,255,255,0.45)';
      ctx.fillRect(x0 + 2 * dpr, yMid - barH * 0.25, 2 * dpr, barH * 0.5);
      ctx.fillRect(x1 - 4 * dpr, yMid - barH * 0.25, 2 * dpr, barH * 0.5);
    }
  }

  // Also show user-forced Pin override tint across full row
  for (const [limbKey, rIdx] of Object.entries(limbRowMap)) {
    const ov = state.limbOverrides[limbKey];
    if (ov.pinOverride === true) {
      const yMid = rulerH + rIdx * rowH + rowH * 0.5;
      ctx.strokeStyle = rows[rIdx].color;
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.lineWidth = 1.5 * dpr;
      ctx.beginPath();
      ctx.moveTo(labelW, yMid);
      ctx.lineTo(w - padR, yMid);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // Row 5: Purple Katana Hold Markers
  const holds = getClipPropHolds(state.clip);
  const katY = rulerH + 5 * rowH + rowH * 0.5;
  if (holds.length > 0) {
    for (let i = 0; i < holds.length; i++) {
      const ev = holds[i];
      const f0 = ev.frame ?? ev.startFrame ?? ev.start ?? 0;
      const f1 = ev.endFrame ?? ev.end ?? (holds[i + 1]?.frame ?? totalFrames);
      const x0 = frameToX(f0);
      const x1 = Math.max(x0 + 6 * dpr, frameToX(f1));
      const barH = Math.max(5 * dpr, rowH * 0.46);

      ctx.fillStyle = ev.visible === false ? 'rgba(167, 139, 250, 0.25)' : 'rgba(167, 139, 250, 0.78)';
      ctx.beginPath();
      ctx.roundRect(x0, katY - barH * 0.5, x1 - x0, barH, 3 * dpr);
      ctx.fill();

      // Marker diamond at transition
      ctx.fillStyle = '#ddd6fe';
      ctx.beginPath();
      ctx.arc(x0, katY, 3 * dpr, 0, Math.PI * 2);
      ctx.fill();

      const boneLabel = ev.bone ?? ev.holdBone ?? ev.parent ?? '';
      if (boneLabel && x1 - x0 > 38 * dpr) {
        ctx.fillStyle = '#110d1e';
        ctx.font = `700 ${8.5 * dpr}px "JetBrains Mono", monospace`;
        ctx.textAlign = 'left';
        ctx.fillText(String(boneLabel), x0 + 6 * dpr, katY + 0.5 * dpr);
      }
    }
  } else if (state.lastPose?.prop && state.lastPose.prop.visible !== false) {
    // Draw solid default Katana bar when visible without discrete hold events
    const x0 = frameToX(0);
    const x1 = frameToX(totalFrames);
    const barH = Math.max(5 * dpr, rowH * 0.42);
    ctx.fillStyle = 'rgba(167, 139, 250, 0.45)';
    ctx.beginPath();
    ctx.roundRect(x0, katY - barH * 0.5, x1 - x0, barH, 3 * dpr);
    ctx.fill();
  }

  // Cyan Playhead Needle
  const px = frameToX(state.frame);
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2 * dpr;
  ctx.beginPath();
  ctx.moveTo(px, 0);
  ctx.lineTo(px, h);
  ctx.stroke();

  // Playhead Cap Triangle
  ctx.fillStyle = '#38bdf8';
  ctx.beginPath();
  ctx.moveTo(px - 5.5 * dpr, 0);
  ctx.lineTo(px + 5.5 * dpr, 0);
  ctx.lineTo(px + 5.5 * dpr, 7 * dpr);
  ctx.lineTo(px, 13 * dpr);
  ctx.lineTo(px - 5.5 * dpr, 7 * dpr);
  ctx.closePath();
  ctx.fill();
}

function handleTimelinePointer(clientX, clientY, isClickOnly = false) {
  const rect = dom.timelineCanvas.getBoundingClientRect();
  const x = clientX - rect.left;
  const y = clientY - rect.top;
  const totalFrames = Math.max(1, getClipFrameCount(state.clip));
  const trackW = Math.max(10, rect.width - timelineLayout.labelW - timelineLayout.padRight);

  // Clicking on a limb track label toggles its pin override!
  if (isClickOnly && x < timelineLayout.labelW && y > timelineLayout.rulerH) {
    const rowH = (rect.height - timelineLayout.rulerH) / 6;
    const rowIdx = Math.floor((y - timelineLayout.rulerH) / rowH);
    const rowToLimb = { 1: 'leftLeg', 2: 'rightLeg', 3: 'leftArm', 4: 'rightArm' };
    const limbKey = rowToLimb[rowIdx];
    if (limbKey) {
      toggleLimbPin(limbKey);
      return;
    }
  }

  const t = Math.max(0, Math.min(1, (x - timelineLayout.labelW) / trackW));
  state.frame = t * totalFrames;
  state.playing = false;
  syncPlayPauseIcon();
  renderFrame();
}

// ---------------------------------------------------------------------------
// UI Construction & Synchronization
// ---------------------------------------------------------------------------
function cacheDom() {
  const ids = [
    'presetBar', 'cameraBar', 'exportGlbBtn', 'gpuStatusDot', 'gpuStatusText',
    'fpsReadout', 'slideReadout', 'viewportWrap', 'canvas', 'poseGridCanvas',
    'gpuErrorBanner', 'gpuErrorMessage', 'hudClipName', 'hudCameraName', 'hudPinsActive',
    'resetIkBtn', 'hipsOffsetReadout', 'hipsYSlider', 'hipsXSlider', 'hipsZSlider',
    'hipsYVal', 'hipsXVal', 'hipsZVal', 'limbCards', 'mirrorClipBtn', 'tweenSlider',
    'tweenReadout', 'applyTweenBtn', 'toggleBones', 'toggleGhosts', 'toggleTrail',
    'togglePoseGrid', 'toggleKatana', 'auditPassBadge', 'rigSlotSummary',
    'auditMaxSlide', 'auditMeanSlide', 'katanaHoldReadout', 'rigSlotPills',
    'prevFrameBtn', 'playPauseBtn', 'playIcon', 'pauseIcon', 'nextFrameBtn',
    'loopBtn', 'speedGroup', 'frameReadout', 'clipMetaReadout', 'timelineWrap', 'timelineCanvas',
  ];
  for (const id of ids) dom[id] = document.getElementById(id);
}

function buildPresetButtons() {
  dom.presetBar.innerHTML = '';
  for (const name of PRESET_NAMES) {
    const btn = document.createElement('button');
    btn.className = 'preset-pill' + (name === state.presetName ? ' active' : '');
    btn.textContent = name;
    btn.dataset.preset = name;
    btn.addEventListener('click', () => selectPreset(name));
    dom.presetBar.appendChild(btn);
  }
}

function buildLimbCards() {
  dom.limbCards.innerHTML = '';
  for (const m of LIMB_META) {
    const card = document.createElement('div');
    card.className = `limb-card side-${m.side}`;
    card.id = `limbCard_${m.key}`;

    card.innerHTML = `
      <div class="limb-head">
        <div class="limb-name-wrap">
          <span class="limb-dot ${m.side}"></span>
          <span>${m.label}</span>
        </div>
        <div class="limb-toggles">
          <button class="pin-btn" data-action="pin" data-limb="${m.key}" title="Pin limb in world space">Pin</button>
          <button class="pin-btn rot-btn active" data-action="rot" data-limb="${m.key}" title="Lock effector rotation when pinned">Lock Rot</button>
        </div>
      </div>
      <div class="ease-row">
        <span>Pin Ease</span>
        <input type="range" data-action="ease" data-limb="${m.key}" min="0" max="10" step="1" value="3" />
        <span class="num" id="easeVal_${m.key}">3f</span>
      </div>
      <div class="slider-row">
        <label>IK X</label>
        <input type="range" data-action="offset" data-axis="0" data-limb="${m.key}" min="-0.5" max="0.5" step="0.01" value="0" />
        <span class="num" id="offVal_${m.key}_0">0.00</span>
      </div>
      <div class="slider-row">
        <label>IK Y</label>
        <input type="range" data-action="offset" data-axis="1" data-limb="${m.key}" min="-0.5" max="0.5" step="0.01" value="0" />
        <span class="num" id="offVal_${m.key}_1">0.00</span>
      </div>
      <div class="slider-row">
        <label>IK Z</label>
        <input type="range" data-action="offset" data-axis="2" data-limb="${m.key}" min="-0.5" max="0.5" step="0.01" value="0" />
        <span class="num" id="offVal_${m.key}_2">0.00</span>
      </div>
    `;
    dom.limbCards.appendChild(card);
  }

  dom.limbCards.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-action]');
    if (!btn) return;
    const limb = btn.dataset.limb;
    if (btn.dataset.action === 'pin') {
      toggleLimbPin(limb);
    } else if (btn.dataset.action === 'rot') {
      state.limbOverrides[limb].lockRot = !state.limbOverrides[limb].lockRot;
      btn.classList.toggle('active', state.limbOverrides[limb].lockRot);
      renderFrame();
    }
  });

  dom.limbCards.addEventListener('input', (e) => {
    const input = e.target.closest('input[data-action]');
    if (!input) return;
    const limb = input.dataset.limb;
    const val = parseFloat(input.value);
    if (input.dataset.action === 'ease') {
      state.limbOverrides[limb].easeFrames = Math.round(val);
      const lbl = document.getElementById(`easeVal_${limb}`);
      if (lbl) lbl.textContent = `${Math.round(val)}f`;
    } else if (input.dataset.action === 'offset') {
      const axis = parseInt(input.dataset.axis, 10);
      state.limbOverrides[limb].offset[axis] = val;
      const lbl = document.getElementById(`offVal_${limb}_${axis}`);
      if (lbl) lbl.textContent = val.toFixed(2);
    }
    renderFrame();
  });
}

function toggleLimbPin(limbKey, explicitVal = null) {
  const ov = state.limbOverrides[limbKey];
  if (!ov) return;
  const currentlyPinned = ov.pinOverride !== null
    ? ov.pinOverride
    : isLimbPinnedInPose(state.lastPose, limbKey);
  const nextVal = explicitVal !== null ? Boolean(explicitVal) : !currentlyPinned;
  ov.pinOverride = nextVal;
  if (nextVal && state.lastPose) {
    ov.anchor = [...getLimbEndPos(state.rig, state.lastPose, limbKey)];
  } else if (!nextVal) {
    ov.anchor = null;
  }
  syncLimbCardsUI(state.lastPose);
  renderFrame();
}

function syncLimbCardsUI(pose) {
  for (const m of LIMB_META) {
    const card = document.getElementById(`limbCard_${m.key}`);
    if (!card) continue;
    const ov = state.limbOverrides[m.key];
    const active = ov.pinOverride !== null ? ov.pinOverride : isLimbPinnedInPose(pose, m.key);
    card.classList.toggle('pinned', active);
    const pinBtn = card.querySelector('button[data-action="pin"]');
    if (pinBtn) {
      pinBtn.classList.toggle('active', active);
      pinBtn.textContent = active ? 'Pinned' : 'Pin';
    }
  }
}

function populateRigAuditCard() {
  if (!state.rig?.bones) return;
  const boneCount = state.rig.bones.length;
  dom.rigSlotSummary.textContent = `${boneCount} bones · Mixamo/Rigify/UE/VRM`;
  dom.rigSlotPills.innerHTML = '';

  const samples = [
    ['mixamorig:Hips', 'Mixamo'],
    ['DEF-thigh.L', 'Rigify'],
    ['hand_r', 'UE'],
    ['J_Bip_L_Foot', 'VRoid'],
    ['rightHand', 'VRM'],
    ['leftFoot', 'VRM'],
  ];
  for (const [sampleName] of samples) {
    const res = detectEcosystemSlot(sampleName);
    const el = document.createElement('span');
    el.className = 'slot-pill';
    el.textContent = `${res.ecosystem}: ${res.slot || sampleName}`;
    dom.rigSlotPills.appendChild(el);
  }
}

function updateAuditUI() {
  const a = state.footSlideAudit;
  const pass = a.maxSlideMM <= 1.5;
  dom.auditMaxSlide.textContent = `${a.maxSlideMM.toFixed(2)} mm`;
  dom.auditMeanSlide.textContent = `${a.meanSlideMM.toFixed(2)} mm · ${a.pinnedFrames}f`;
  dom.auditPassBadge.textContent = pass ? 'PASS' : 'SLIDE';
  dom.auditPassBadge.className = `audit-pill ${pass ? 'pass' : 'warn'}`;
}

function updateLiveFrameHUD(pose) {
  const total = getClipFrameCount(state.clip);
  const fps = getClipFps(state.clip);
  const fInt = Math.round(state.frame);
  dom.frameReadout.textContent = `F ${String(fInt).padStart(2, '0')} / ${total}`;
  dom.clipMetaReadout.textContent = `${fps} fps · ${(total / fps).toFixed(2)}s`;

  const liveSlide = Number(pose?.footSlideMM ?? state.footSlideAudit.maxSlideMM ?? 0);
  const shownSlide = Math.max(liveSlide, 0);
  dom.slideReadout.textContent = `Slide: ${shownSlide.toFixed(2)} mm`;
  dom.slideReadout.className = shownSlide <= 1.5 ? 'slide-pass' : 'slide-warn';

  // Active pin badge in top-left HUD
  const pinnedNames = LIMB_META
    .filter((m) => isLimbPinnedInPose(pose, m.key) || state.limbOverrides[m.key].pinOverride === true)
    .map((m) => m.label);
  if (pinnedNames.length > 0) {
    dom.hudPinsActive.classList.remove('hidden');
    dom.hudPinsActive.textContent = `Pinned: ${pinnedNames.join(', ')}`;
  } else {
    dom.hudPinsActive.classList.add('hidden');
  }

  // Katana Hold bone readout
  if (pose?.prop) {
    if (pose.prop.visible === false) {
      dom.katanaHoldReadout.textContent = 'hidden';
    } else if (typeof pose.prop.boneIdx === 'number' && state.rig?.bones?.[pose.prop.boneIdx]) {
      dom.katanaHoldReadout.textContent = getBoneName(state.rig.bones[pose.prop.boneIdx], pose.prop.boneIdx);
    } else {
      dom.katanaHoldReadout.textContent = 'rightHand';
    }
  }

  syncLimbCardsUI(pose);
}

function syncPlayPauseIcon() {
  dom.playIcon.classList.toggle('hidden', state.playing);
  dom.pauseIcon.classList.toggle('hidden', !state.playing);
}

function resetLiveOffsets() {
  state.hipsOffset = [0, 0, 0];
  dom.hipsYSlider.value = '0';
  dom.hipsXSlider.value = '0';
  dom.hipsZSlider.value = '0';
  dom.hipsYVal.textContent = '0.00';
  dom.hipsXVal.textContent = '0.00';
  dom.hipsZVal.textContent = '0.00';
  dom.hipsOffsetReadout.textContent = 'Y: 0.00m';

  for (const m of LIMB_META) {
    const ov = state.limbOverrides[m.key];
    ov.pinOverride = null;
    ov.anchor = null;
    ov.offset = [0, 0, 0];
    const card = document.getElementById(`limbCard_${m.key}`);
    if (card) {
      card.querySelectorAll('input[data-action="offset"]').forEach((inp) => {
        inp.value = '0';
      });
      for (let a = 0; a < 3; a++) {
        const lbl = document.getElementById(`offVal_${m.key}_${a}`);
        if (lbl) lbl.textContent = '0.00';
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Actions (Preset Selection, Camera Views, Tween, Mirror, GLB Export)
// ---------------------------------------------------------------------------
function selectPreset(name) {
  if (!PRESET_NAMES.includes(name)) return null;
  state.presetName = name;
  state.clip = createPresetClip(state.rig, name);
  state.frame = 0;
  state.trailsCache.dirty = true;
  resetLiveOffsets();

  dom.presetBar.querySelectorAll('.preset-pill').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.preset === name);
  });
  dom.hudClipName.textContent = name;

  refreshFootSlideAudit();
  renderFrame();
  return {
    name,
    frameCount: getClipFrameCount(state.clip),
    fps: getClipFps(state.clip),
  };
}

function setCameraView(viewKey) {
  const preset = CAMERA_PRESETS[viewKey];
  if (!preset) return;
  state.cameraView = viewKey;
  state.camera.yaw = preset.yaw;
  state.camera.pitch = preset.pitch;
  state.camera.dist = preset.dist;
  state.camera.target = [...preset.target];

  dom.cameraBar.querySelectorAll('.cam-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.cam === viewKey);
  });
  dom.hudCameraName.textContent = `View: ${preset.label}`;
  renderFrame();
}

function toggleOverlay(key, explicitVal = undefined) {
  if (!(key in state.overlays)) return false;
  state.overlays[key] = explicitVal !== undefined ? Boolean(explicitVal) : !state.overlays[key];
  dom.toggleBones.checked = state.overlays.bones;
  dom.toggleGhosts.checked = state.overlays.ghosts;
  dom.toggleTrail.checked = state.overlays.trail;
  dom.togglePoseGrid.checked = state.overlays.poseGrid;
  dom.toggleKatana.checked = state.overlays.katana;
  renderFrame();
  return state.overlays[key];
}

function applyTweenAction() {
  if (!state.clip) return;
  const f = Math.round(state.frame);
  tweenKeyAtFrame(state.clip, f, state.tweenRatio);
  state.trailsCache.dirty = true;
  refreshFootSlideAudit();
  renderFrame();
}

function mirrorClipAction() {
  if (!state.rig || !state.clip) return;
  const res = mirrorClipLR(state.rig, state.clip);
  if (res && typeof res === 'object' && (res.tracks || res.keyframes || res.keys || res.length)) {
    state.clip = res;
  }
  state.trailsCache.dirty = true;
  refreshFootSlideAudit();
  renderFrame();
}

function exportGLBAction() {
  if (!state.rig || !state.clip) return 0;
  const bytes = exportClipToGLB(state.rig, state.clip);
  const blob = new Blob([bytes], { type: 'model/gltf-binary' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const safeName = state.presetName.toLowerCase().replace(/[^a-z0-9]+/g, '_');
  a.href = url;
  a.download = `flint_ninja_${safeName}.glb`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  return bytes.byteLength;
}

// ---------------------------------------------------------------------------
// Input Wiring (Orbit/Pan/Zoom, Sliders, Keyboard Shortcuts, Timeline Scrub)
// ---------------------------------------------------------------------------
function bindEvents() {
  // Camera View Buttons
  dom.cameraBar.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-cam]');
    if (btn) setCameraView(btn.dataset.cam);
  });

  // Export GLB
  dom.exportGlbBtn.addEventListener('click', () => exportGLBAction());

  // Hips Offset Sliders
  const onHipsChange = () => {
    const y = parseFloat(dom.hipsYSlider.value);
    const x = parseFloat(dom.hipsXSlider.value);
    const z = parseFloat(dom.hipsZSlider.value);
    state.hipsOffset = [x, y, z];
    dom.hipsYVal.textContent = y.toFixed(2);
    dom.hipsXVal.textContent = x.toFixed(2);
    dom.hipsZVal.textContent = z.toFixed(2);
    dom.hipsOffsetReadout.textContent = `Y: ${y >= 0 ? '+' : ''}${y.toFixed(2)}m`;
    renderFrame();
  };
  dom.hipsYSlider.addEventListener('input', onHipsChange);
  dom.hipsXSlider.addEventListener('input', onHipsChange);
  dom.hipsZSlider.addEventListener('input', onHipsChange);
  dom.resetIkBtn.addEventListener('click', () => {
    resetLiveOffsets();
    renderFrame();
  });

  // Tween Machine & Mirror
  const updateTweenLabel = (r) => {
    let tag = 'Breakdown';
    if (r < 0.0) tag = 'Anticipation';
    else if (r < 0.35) tag = 'Favor Prev';
    else if (r > 1.0) tag = 'Overshoot';
    else if (r > 0.65) tag = 'Favor Next';
    dom.tweenReadout.textContent = `${r.toFixed(2)} · ${tag}`;
  };
  dom.tweenSlider.addEventListener('input', () => {
    state.tweenRatio = parseFloat(dom.tweenSlider.value);
    updateTweenLabel(state.tweenRatio);
  });
  dom.applyTweenBtn.addEventListener('click', applyTweenAction);
  dom.mirrorClipBtn.addEventListener('click', mirrorClipAction);

  // Viewport Overlays
  dom.toggleBones.addEventListener('change', () => toggleOverlay('bones', dom.toggleBones.checked));
  dom.toggleGhosts.addEventListener('change', () => toggleOverlay('ghosts', dom.toggleGhosts.checked));
  dom.toggleTrail.addEventListener('change', () => toggleOverlay('trail', dom.toggleTrail.checked));
  dom.togglePoseGrid.addEventListener('change', () => toggleOverlay('poseGrid', dom.togglePoseGrid.checked));
  dom.toggleKatana.addEventListener('change', () => toggleOverlay('katana', dom.toggleKatana.checked));

  // Transport Controls
  dom.playPauseBtn.addEventListener('click', () => {
    state.playing = !state.playing;
    syncPlayPauseIcon();
  });
  dom.prevFrameBtn.addEventListener('click', () => {
    state.playing = false;
    syncPlayPauseIcon();
    const total = getClipFrameCount(state.clip);
    state.frame = (Math.floor(state.frame) - 1 + total) % total;
    renderFrame();
  });
  dom.nextFrameBtn.addEventListener('click', () => {
    state.playing = false;
    syncPlayPauseIcon();
    const total = getClipFrameCount(state.clip);
    state.frame = (Math.floor(state.frame) + 1) % total;
    renderFrame();
  });
  dom.loopBtn.addEventListener('click', () => {
    state.loop = !state.loop;
    dom.loopBtn.classList.toggle('active', state.loop);
  });
  dom.speedGroup.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-speed]');
    if (!btn) return;
    state.speed = parseFloat(btn.dataset.speed);
    dom.speedGroup.querySelectorAll('.speed-btn').forEach((b) => b.classList.toggle('active', b === btn));
  });

  // 3D Viewport Mouse Orbit / Shift+Drag Pan / Wheel Zoom
  let dragging = false;
  let panMode = false;
  let lastX = 0;
  let lastY = 0;

  dom.canvas.addEventListener('pointerdown', (e) => {
    dragging = true;
    panMode = e.shiftKey || e.button === 1 || e.button === 2;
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

    if (panMode || e.shiftKey) {
      const scale = state.camera.dist * 0.0016;
      const rightX = Math.cos(state.camera.yaw);
      const rightZ = -Math.sin(state.camera.yaw);
      state.camera.target[0] -= dx * scale * rightX;
      state.camera.target[2] -= dx * scale * rightZ;
      state.camera.target[1] += dy * scale;
    } else {
      state.camera.yaw -= dx * 0.0075;
      state.camera.pitch = Math.max(-0.35, Math.min(1.48, state.camera.pitch + dy * 0.0065));
    }
    dom.hudCameraName.textContent = 'View: Custom';
    renderFrame();
  });

  const endDrag = () => { dragging = false; };
  dom.canvas.addEventListener('pointerup', endDrag);
  dom.canvas.addEventListener('pointercancel', endDrag);
  dom.canvas.addEventListener('contextmenu', (e) => e.preventDefault());

  dom.canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 1.08 : 0.925;
    state.camera.dist = Math.max(1.1, Math.min(9.0, state.camera.dist * factor));
    renderFrame();
  }, { passive: false });

  // Timeline Scrubber Pointer Events
  let scrubbing = false;
  dom.timelineCanvas.addEventListener('pointerdown', (e) => {
    scrubbing = true;
    dom.timelineCanvas.setPointerCapture(e.pointerId);
    handleTimelinePointer(e.clientX, e.clientY, true);
  });
  dom.timelineCanvas.addEventListener('pointermove', (e) => {
    if (!scrubbing) return;
    handleTimelinePointer(e.clientX, e.clientY, false);
  });
  dom.timelineCanvas.addEventListener('pointerup', () => { scrubbing = false; });
  dom.timelineCanvas.addEventListener('pointercancel', () => { scrubbing = false; });

  // Keyboard Shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    const key = e.key.toLowerCase();
    if (e.code === 'Space') {
      e.preventDefault();
      state.playing = !state.playing;
      syncPlayPauseIcon();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      state.playing = false;
      syncPlayPauseIcon();
      const total = getClipFrameCount(state.clip);
      state.frame = (Math.floor(state.frame) - 1 + total) % total;
      renderFrame();
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      state.playing = false;
      syncPlayPauseIcon();
      const total = getClipFrameCount(state.clip);
      state.frame = (Math.floor(state.frame) + 1) % total;
      renderFrame();
    } else if (key === 'b') {
      toggleOverlay('bones');
    } else if (key === 'g') {
      toggleOverlay('ghosts');
    } else if (key === 't') {
      toggleOverlay('trail');
    } else if (key === 'r' || key === 'o') {
      toggleOverlay('poseGrid');
    }
  });

  // ResizeObserver for seamless viewport & timeline redraw
  const ro = new ResizeObserver(() => {
    ensureCanvasSize();
    renderFrame();
  });
  ro.observe(dom.viewportWrap);
  ro.observe(dom.timelineWrap);
}

// ---------------------------------------------------------------------------
// Animation Loop
// ---------------------------------------------------------------------------
function tick(nowMs) {
  if (!state.lastTime) state.lastTime = nowMs;
  const dt = Math.min(0.1, Math.max(0.0, (nowMs - state.lastTime) * 0.001));
  state.lastTime = nowMs;
  state.timeSec += dt;

  // FPS telemetry
  state.frameCounter++;
  state.fpsAccum += dt;
  if (state.fpsAccum >= 0.4) {
    state.fps = Math.round(state.frameCounter / state.fpsAccum);
    dom.fpsReadout.textContent = `${state.fps} FPS`;
    state.frameCounter = 0;
    state.fpsAccum = 0;
  }

  // Advance playhead
  if (state.playing && state.clip) {
    const fps = getClipFps(state.clip);
    const total = getClipFrameCount(state.clip);
    state.frame += dt * fps * state.speed;
    if (state.frame >= total) {
      if (state.loop) {
        state.frame = state.frame % total;
      } else {
        state.frame = total;
        state.playing = false;
        syncPlayPauseIcon();
      }
    }
  }

  renderFrame();
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------------------
// Automated Verification Hook: window.__flintAnimator
// ---------------------------------------------------------------------------
function exposeDebugHook() {
  window.__flintAnimator = {
    getState() {
      return {
        preset: state.presetName,
        frame: state.frame,
        frameCount: getClipFrameCount(state.clip),
        fps: getClipFps(state.clip),
        playing: state.playing,
        speed: state.speed,
        loop: state.loop,
        cameraView: state.cameraView,
        overlays: { ...state.overlays },
        hipsOffset: [...state.hipsOffset],
        footSlideMM: Number(state.lastPose?.footSlideMM ?? state.footSlideAudit.maxSlideMM ?? 0),
        activePins: state.lastPose?.activePins ?? null,
        gpuReady: state.gpu.ready,
        gpuErrors: [...state.gpu.errors],
        partCount: state.gpu.partMeshes.length,
        boneCount: state.rig?.bones?.length ?? 0,
      };
    },
    selectPreset(name) {
      return selectPreset(name);
    },
    setFrame(f) {
      state.playing = false;
      syncPlayPauseIcon();
      const total = getClipFrameCount(state.clip);
      state.frame = Math.max(0, Math.min(total, Number(f) || 0));
      renderFrame();
      return {
        frame: state.frame,
        footSlideMM: Number(state.lastPose?.footSlideMM ?? 0),
        activePins: state.lastPose?.activePins ?? null,
      };
    },
    toggleOverlay(key, val) {
      return toggleOverlay(key, val);
    },
    getFootSlideAudit() {
      refreshFootSlideAudit();
      return { ...state.footSlideAudit };
    },
    exportGLBSize() {
      if (!state.rig || !state.clip) return 0;
      const bytes = exportClipToGLB(state.rig, state.clip);
      return bytes.byteLength;
    },
    setCameraView(viewKey) {
      setCameraView(viewKey);
      return state.cameraView;
    },
    setHipsOffset(x, y, z) {
      state.hipsOffset = [x, y, z];
      dom.hipsXSlider.value = String(x);
      dom.hipsYSlider.value = String(y);
      dom.hipsZSlider.value = String(z);
      dom.hipsXVal.textContent = x.toFixed(2);
      dom.hipsYVal.textContent = y.toFixed(2);
      dom.hipsZVal.textContent = z.toFixed(2);
      dom.hipsOffsetReadout.textContent = `Y: ${y >= 0 ? '+' : ''}${y.toFixed(2)}m`;
      renderFrame();
      return [...state.hipsOffset];
    },
    setLimbPin(limbKey, pinned) {
      toggleLimbPin(limbKey, pinned);
      return state.limbOverrides[limbKey]?.pinOverride ?? null;
    },
    applyTween(ratio = 0.5) {
      state.tweenRatio = ratio;
      dom.tweenSlider.value = String(ratio);
      applyTweenAction();
      return state.tweenRatio;
    },
    mirrorClip() {
      mirrorClipAction();
      return true;
    },
  };
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
async function main() {
  cacheDom();
  state.rig = createNinjaRig();
  state.clip = createPresetClip(state.rig, state.presetName);

  buildPresetButtons();
  buildLimbCards();
  populateRigAuditCard();
  bindEvents();
  exposeDebugHook();

  syncPlayPauseIcon();
  refreshFootSlideAudit();

  const ok = await initWebGPU();
  if (ok) {
    renderFrame();
    requestAnimationFrame(tick);
  } else {
    // Still render timeline even if WebGPU is unavailable
    drawTimeline();
  }
}

main();
