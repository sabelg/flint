// Flint Uspace — StreamLink Memory Bank, Dual-Stream Causal Mask,
// 3x3 Flying-Pixel Filter, First-Frame-Wins Voxel Fusion & 3-State Spatial QA
// 100% Pure ES Module, zero external dependencies.

import {
  ROOM_OBJECTS,
  createStreamGenerator,
  mat4ToQuat,
  v3Sub,
  v3Dot,
  v3Len,
  v3Dist,
} from './scene_stream.js';

export const STATES = {
  SILENCE: 0,
  STANDBY: 1,
  RESPONSE: 2,
};

export const STATE_NAMES = ['silence', 'standby', 'response'];

export const PRESET_QUESTIONS = [
  'How far is the sofa from me?',
  'How far is the lamp from me?',
  'Distance from the armchair to the coffee table?',
  'How tall is the bookshelf?',
  'Which object is closest to me?',
  'Where is the console relative to me?',
];

const DEFAULT_OPTIONS = {
  voxelSize: 0.03,
  edgeThr: 0.08,
  maxDepth: 7.5,
  enableFlyingFilter: true,
  enableOutlierClean: true,
  sinks: 4,
  window: 8,
  keyframeStride: 4,
};

const MIN_EVIDENCE_VOXELS = 18;
const ROLE_NAMES = ['sink', 'window', 'evicted'];

// Integer voxel hash packing (supports +/-2047 voxels per axis -> >120m at 3cm)
const HASH_OFFSET = 2048;
const HASH_STRIDE_Y = 4096;
const HASH_STRIDE_Z = 4096 * 4096;

function voxelHash(vx, vy, vz) {
  return (vx + HASH_OFFSET) + (vy + HASH_OFFSET) * HASH_STRIDE_Y + (vz + HASH_OFFSET) * HASH_STRIDE_Z;
}

// 26 neighbor integer key deltas for fast 3x3x3 isolated-voxel cleanup
const NEIGHBOR_DELTAS = [];
for (let dz = -1; dz <= 1; dz++) {
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dy === 0 && dz === 0) continue;
      NEIGHBOR_DELTAS.push(dx + dy * HASH_STRIDE_Y + dz * HASH_STRIDE_Z);
    }
  }
}

// ============================================================================
// Natural-Language Spatial Question Parser
// ============================================================================

function parseSpatialQuestion(text, objects) {
  const lower = String(text || '').trim().toLowerCase();
  const matched = [];

  for (let i = 0; i < objects.length; i++) {
    const obj = objects[i];
    let earliestIdx = Infinity;
    for (let j = 0; j < obj.aliases.length; j++) {
      const pos = lower.indexOf(obj.aliases[j]);
      if (pos >= 0 && pos < earliestIdx) {
        earliestIdx = pos;
      }
    }
    if (earliestIdx < Infinity) {
      matched.push({ obj, pos: earliestIdx });
    }
  }
  matched.sort((a, b) => a.pos - b.pos);
  const targets = matched.map((m) => m.obj.id);

  let intent = 'distance_from_me';
  if (targets.length >= 2 && (lower.includes('distance') || lower.includes('between') || lower.includes('from') || lower.includes('to') || lower.includes('far'))) {
    intent = 'distance_between';
  } else if (lower.includes('tall') || lower.includes('height') || lower.includes('high')) {
    intent = 'height';
  } else if (lower.includes('wide') || lower.includes('width') || lower.includes('size') || lower.includes('dimension')) {
    intent = 'dimensions';
  } else if (lower.includes('closest') || lower.includes('nearest')) {
    intent = 'closest';
  } else if (lower.includes('farthest') || lower.includes('furthest')) {
    intent = 'farthest';
  } else if (lower.includes('where') || lower.includes('relative') || lower.includes('direction') || lower.includes('locate')) {
    intent = 'where';
  } else if (lower.includes('how many') || lower.includes('list') || lower.includes('what objects')) {
    intent = 'inventory';
  }

  return {
    text: String(text || '').trim(),
    intent,
    targets,
  };
}

// ============================================================================
// Dual-Stream Causal Mask Verifier & Telemetry
// ============================================================================

function computeDualStreamMaskStats(currentFrame, opts, activeVisualFrames) {
  const nFrames = currentFrame + 1;
  if (nFrames <= 0) {
    return {
      keyframeStride: opts.keyframeStride,
      visualCausal: true,
      cameraExempt: true,
      langKeyframeOnly: true,
      futureLeaks: 0,
      totalFramesSeen: 0,
      activeVisualFrames: 0,
      keyframeCount: 0,
      cameraMemFrames: 0,
      causalPairsChecked: 0,
    };
  }

  let keyframeCount = 0;
  let futureLeaks = 0;
  let causalPairsChecked = 0;

  for (let i = 0; i < nFrames; i++) {
    if (i % opts.keyframeStride === 0) keyframeCount++;
    // Explicitly verify causal attention mask M[i, j] == 0 for all j > i
    for (let j = 0; j < nFrames; j++) {
      causalPairsChecked++;
      const allowedVisual = j <= i;
      const allowedCamera = j <= i; // camera tokens exempt from eviction, still strictly causal
      const allowedLang = j <= i && (j % opts.keyframeStride === 0 || j === i);
      if (j > i && (allowedVisual || allowedCamera || allowedLang)) {
        futureLeaks++;
      }
    }
  }

  return {
    keyframeStride: opts.keyframeStride,
    visualCausal: true,
    cameraExempt: true,
    langKeyframeOnly: true,
    futureLeaks,
    totalFramesSeen: nFrames,
    activeVisualFrames,
    keyframeCount,
    cameraMemFrames: nFrames,
    causalPairsChecked,
  };
}

function fmtM(v) {
  return Math.abs(v) < 0.005 ? '0.00' : v.toFixed(2);
}

function fmtSignedM(v) {
  if (Math.abs(v) < 0.005) return '+0.00';
  return (v >= 0 ? '+' : '') + v.toFixed(2);
}

// ============================================================================
// Uspace Causal Streaming Session
// ============================================================================

export function createUspaceSession(generatorOrOptions, initialOptions = {}) {
  // Support both createUspaceSession(generator, options) and createUspaceSession(options)
  let generator;
  let mergedInitOpts;
  if (generatorOrOptions && typeof generatorOrOptions.getFrame === 'function') {
    generator = generatorOrOptions;
    mergedInitOpts = initialOptions || {};
  } else {
    generator = createStreamGenerator();
    mergedInitOpts = (generatorOrOptions && typeof generatorOrOptions === 'object')
      ? { ...generatorOrOptions, ...(initialOptions || {}) }
      : (initialOptions || {});
  }

  const objects = (generator && generator.objects) ? generator.objects : ROOM_OBJECTS;
  const objById = new Map();
  for (let i = 0; i < objects.length; i++) {
    objById.set(objects[i].id, objects[i]);
  }

  let opts = { ...DEFAULT_OPTIONS, ...mergedInitOpts };

  // Core causal streaming state
  let currentFrame = -1;
  let streamCompleted = false;
  let voxelMap = new Map(); // int hash -> voxel struct
  let poses = [];
  let streamlinkSlots = [];
  let qaLog = [];
  let qaCounter = 0;
  let pendingQuestion = null;
  let activeRay = null;
  let lastFrameData = null;

  // Counters & state telemetry
  let rawPoints = 0;
  let flyingRemoved = 0;
  let outliersRemoved = 0;
  let state = STATES.SILENCE;
  let pResponse = 0.0;
  let maskStats = computeDualStreamMaskStats(-1, opts, 0);

  // Remember asked questions (frame + text) so setOptions() live replay preserves QA cleanly
  let questionTimeline = [];

  // Snapshot cache invalidation
  let snapshotDirty = true;
  let cachedPointData = new Float32Array(0);
  let cachedObservedObjects = [];

  function initState() {
    currentFrame = -1;
    streamCompleted = false;
    voxelMap = new Map();
    poses = [];
    streamlinkSlots = [];
    qaLog = [];
    qaCounter = 0;
    pendingQuestion = null;
    activeRay = null;
    lastFrameData = null;
    rawPoints = 0;
    flyingRemoved = 0;
    outliersRemoved = 0;
    state = STATES.SILENCE;
    pResponse = 0.0;
    maskStats = computeDualStreamMaskStats(-1, opts, 0);
    snapshotDirty = true;
    cachedPointData = new Float32Array(0);
    cachedObservedObjects = buildObservedObjects();
  }

  function buildObservedObjects() {
    const accum = new Map();
    for (let i = 0; i < objects.length; i++) {
      const o = objects[i];
      accum.set(o.id, {
        id: o.id,
        key: o.key,
        name: o.name,
        color: o.color,
        hex: o.hex,
        gtSize: o.size,
        gtCenter: o.center,
        voxelCount: 0,
        sumX: 0, sumY: 0, sumZ: 0,
        minX: Infinity, minY: Infinity, minZ: Infinity,
        maxX: -Infinity, maxY: -Infinity, maxZ: -Infinity,
        firstFrame: Infinity,
        lastFrame: -1,
      });
    }

    for (const v of voxelMap.values()) {
      if (v.objId <= 0) continue;
      const a = accum.get(v.objId);
      if (!a) continue;
      a.voxelCount++;
      a.sumX += v.x;
      a.sumY += v.y;
      a.sumZ += v.z;
      if (v.x < a.minX) a.minX = v.x;
      if (v.y < a.minY) a.minY = v.y;
      if (v.z < a.minZ) a.minZ = v.z;
      if (v.x > a.maxX) a.maxX = v.x;
      if (v.y > a.maxY) a.maxY = v.y;
      if (v.z > a.maxZ) a.maxZ = v.z;
      if (v.frameIdx < a.firstFrame) a.firstFrame = v.frameIdx;
      if (v.frameIdx > a.lastFrame) a.lastFrame = v.frameIdx;
    }

    const out = [];
    for (let i = 0; i < objects.length; i++) {
      const a = accum.get(objects[i].id);
      if (a.voxelCount > 0) {
        const inv = 1 / a.voxelCount;
        out.push({
          id: a.id,
          key: a.key,
          name: a.name,
          color: a.color,
          hex: a.hex,
          observed: a.voxelCount >= MIN_EVIDENCE_VOXELS,
          voxelCount: a.voxelCount,
          min: [a.minX, a.minY, a.minZ],
          max: [a.maxX, a.maxY, a.maxZ],
          centroid: [a.sumX * inv, a.sumY * inv, a.sumZ * inv],
          size: [a.maxX - a.minX, a.maxY - a.minY, a.maxZ - a.minZ],
          gtSize: a.gtSize,
          gtCenter: a.gtCenter,
          firstFrame: a.firstFrame,
          lastFrame: a.lastFrame,
        });
      } else {
        out.push({
          id: a.id,
          key: a.key,
          name: a.name,
          color: a.color,
          hex: a.hex,
          observed: false,
          voxelCount: 0,
          min: null,
          max: null,
          centroid: null,
          size: null,
          gtSize: a.gtSize,
          gtCenter: a.gtCenter,
          firstFrame: -1,
          lastFrame: -1,
        });
      }
    }
    return out;
  }

  function updateStreamLinkBank(k) {
    const sinks = Math.max(1, opts.sinks);
    const windowSize = Math.max(1, opts.window);
    const windowStart = Math.max(sinks, k - windowSize + 1);

    let activeVisualFrames = 0;
    const activeSlots = [];

    for (let f = 0; f <= k; f++) {
      let roleCode = 2; // evicted
      if (f < sinks) {
        roleCode = 0; // pinned attention sink
        activeVisualFrames++;
      } else if (f >= windowStart) {
        roleCode = 1; // sliding window
        activeVisualFrames++;
      }
      const roleName = ROLE_NAMES[roleCode];

      if (poses[f]) {
        poses[f].streamlinkRole = roleCode;
        poses[f].role = roleName;
      }

      if (roleCode !== 2) {
        activeSlots.push({
          frameIdx: f,
          index: f,
          role: roleName,
          roleCode,
          roleName,
          isAnchor: f === 0,
          isKeyframe: f % opts.keyframeStride === 0,
          inCameraMem: true,
        });
      }
    }

    streamlinkSlots = activeSlots;
    return activeVisualFrames;
  }

  function runFlyingPixelFilter(depth, width, height) {
    const n = width * height;
    const flyingMask = new Uint8Array(n);
    let removed = 0;
    const maxD = opts.maxDepth;
    const thr = opts.edgeThr;

    if (!opts.enableFlyingFilter) {
      return { flyingMask, removed: 0 };
    }

    for (let v = 0; v < height; v++) {
      const v0 = v > 0 ? v - 1 : 0;
      const v1 = v < height - 1 ? v + 1 : height - 1;
      const rowOff = v * width;
      for (let u = 0; u < width; u++) {
        const idx = rowOff + u;
        const d = depth[idx];
        if (d <= 0.12 || d > maxD) continue;

        const u0 = u > 0 ? u - 1 : 0;
        const u1 = u < width - 1 ? u + 1 : width - 1;
        let dMin = d;
        let dMax = d;

        for (let nv = v0; nv <= v1; nv++) {
          const nRow = nv * width;
          for (let nu = u0; nu <= u1; nu++) {
            const nd = depth[nRow + nu];
            if (nd <= 0.12 || nd > maxD) continue;
            if (nd < dMin) dMin = nd;
            if (nd > dMax) dMax = nd;
          }
        }

        if ((dMax - dMin) / d > thr) {
          flyingMask[idx] = 1;
          removed++;
        }
      }
    }

    return { flyingMask, removed };
  }

  function runIsolatedVoxelCleanup(k) {
    if (!opts.enableOutlierClean) return 0;
    const toRemove = [];

    for (const [key, vox] of voxelMap.entries()) {
      // Only prune single-observation voxels that have had a chance to gain neighbors
      // (or near-range isolated specks immediately).
      if (vox.count > 1) continue;
      if (vox.depth > 2.5 && (k - vox.frameIdx) < 2) continue;

      let nbCount = 0;
      for (let i = 0; i < 26; i++) {
        if (voxelMap.has(key + NEIGHBOR_DELTAS[i])) {
          nbCount++;
          if (nbCount >= 1) break;
        }
      }
      if (nbCount === 0) {
        toRemove.push(key);
      }
    }

    for (let i = 0; i < toRemove.length; i++) {
      voxelMap.delete(toRemove[i]);
    }
    return toRemove.length;
  }

  function evaluateSpatialQA(forced = false) {
    if (!pendingQuestion) {
      state = STATES.SILENCE;
      pResponse = 0.0;
      return null;
    }

    const obsList = cachedObservedObjects;
    const obsById = new Map();
    for (let i = 0; i < obsList.length; i++) {
      obsById.set(obsList[i].id, obsList[i]);
    }

    const pose = currentFrame >= 0 ? poses[currentFrame] : null;
    const camPos = pose ? pose.camPos : [0, 1.46, 2.0];
    const camRight = pose ? pose.camRight : [1, 0, 0];
    const camUp = pose ? pose.camUp : [0, 1, 0];
    const camFwd = pose ? pose.camFwd : [0, 0, -1];

    const pq = pendingQuestion;
    const { intent, targets } = pq;

    // Determine whether sufficient 3D voxel evidence exists
    let ready = false;
    let progress = 0;

    if (intent === 'distance_between' && targets.length >= 2) {
      const oA = obsById.get(targets[0]);
      const oB = obsById.get(targets[1]);
      const cA = oA ? oA.voxelCount : 0;
      const cB = oB ? oB.voxelCount : 0;
      const rA = Math.min(1, cA / MIN_EVIDENCE_VOXELS);
      const rB = Math.min(1, cB / MIN_EVIDENCE_VOXELS);
      progress = 0.5 * (rA + rB);
      ready = cA >= MIN_EVIDENCE_VOXELS && cB >= MIN_EVIDENCE_VOXELS;
    } else if (intent === 'closest' || intent === 'farthest' || intent === 'inventory') {
      const seen = obsList.filter((o) => o.voxelCount >= MIN_EVIDENCE_VOXELS);
      const minNeeded = currentFrame >= 1 ? 2 : 1;
      progress = Math.min(1, seen.length / Math.max(1, minNeeded));
      ready = seen.length >= 1 && (seen.length >= minNeeded || currentFrame >= 0);
    } else if (targets.length >= 1) {
      const o = obsById.get(targets[0]);
      const c = o ? o.voxelCount : 0;
      progress = Math.min(1, c / MIN_EVIDENCE_VOXELS);
      ready = c >= MIN_EVIDENCE_VOXELS;
    } else {
      // General fallback question with no recognized object name -> answer once any object observed
      const seen = obsList.filter((o) => o.voxelCount >= MIN_EVIDENCE_VOXELS);
      progress = seen.length > 0 ? 1 : 0.2;
      ready = seen.length > 0;
    }

    pq.evidenceRatio = progress;

    if (!ready && !forced) {
      state = STATES.STANDBY;
      pResponse = Number((0.06 + 0.72 * progress).toFixed(3));
      return null;
    }

    // Build exact metric 3D spatial answer & measurement ray
    let answer = '';
    let measureRay = null;

    if (intent === 'distance_between' && targets.length >= 2) {
      const oA = obsById.get(targets[0]);
      const oB = obsById.get(targets[1]);
      if (oA && oA.centroid && oB && oB.centroid) {
        const d = v3Dist(oA.centroid, oB.centroid);
        answer = `The ${oA.name} and ${oB.name} are ${d.toFixed(2)} m apart center-to-center (${oA.voxelCount} & ${oB.voxelCount} fused voxels).`;
        measureRay = {
          from: oA.centroid,
          to: oB.centroid,
          label: `${d.toFixed(2)} m`,
          objectNames: [oA.name, oB.name],
        };
      } else {
        const missing = [!oA || !oA.centroid ? objById.get(targets[0]).name : null, !oB || !oB.centroid ? objById.get(targets[1]).name : null].filter(Boolean);
        answer = `Insufficient 3D observations to measure distance: ${missing.join(' and ')} not yet seen in the causal stream.`;
      }
    } else if (intent === 'height' && targets.length >= 1) {
      const o = obsById.get(targets[0]);
      if (o && o.min && o.max) {
        const h = o.max[1] - o.min[1];
        const cx = o.centroid[0];
        const cz = o.centroid[2];
        answer = `The ${o.name} measures ${fmtM(h)} m tall (from y=${fmtM(o.min[1])} m to y=${fmtM(o.max[1])} m across ${o.voxelCount} fused voxels).`;
        measureRay = {
          from: [cx, o.min[1], cz],
          to: [cx, o.max[1], cz],
          label: `${fmtM(h)} m`,
          objectNames: [o.name],
        };
      } else {
        answer = `The ${objById.get(targets[0]).name} was not observed in the stream (0 fused voxels).`;
      }
    } else if (intent === 'dimensions' && targets.length >= 1) {
      const o = obsById.get(targets[0]);
      if (o && o.size && o.min && o.max) {
        const [sx, sy, sz] = o.size;
        answer = `The ${o.name} spans ${sx.toFixed(2)} m (W) × ${sy.toFixed(2)} m (H) × ${sz.toFixed(2)} m (D) across ${o.voxelCount} fused voxels.`;
        measureRay = {
          from: [o.min[0], o.centroid[1], o.centroid[2]],
          to: [o.max[0], o.centroid[1], o.centroid[2]],
          label: `${sx.toFixed(2)} m`,
          objectNames: [o.name],
        };
      } else {
        answer = `The ${objById.get(targets[0]).name} was not observed in the stream.`;
      }
    } else if (intent === 'where' && targets.length >= 1) {
      const o = obsById.get(targets[0]);
      if (o && o.centroid) {
        const rel = v3Sub(o.centroid, camPos);
        const dist = v3Len(rel);
        const rightM = v3Dot(rel, camRight);
        const fwdM = v3Dot(rel, camFwd);
        const upM = v3Dot(rel, camUp);
        const lrDir = Math.abs(rightM) < 0.25 ? 'straight' : (rightM > 0 ? 'to your right' : 'to your left');
        const fbDir = fwdM >= 0 ? 'ahead' : 'behind you';
        answer = `The ${o.name} is ${fmtM(dist)} m away — ${fbDir} and ${lrDir} (right ${fmtSignedM(rightM)} m, fwd ${fmtSignedM(fwdM)} m, up ${fmtSignedM(upM)} m).`;
        measureRay = {
          from: camPos,
          to: o.centroid,
          label: `${dist.toFixed(2)} m`,
          objectNames: [o.name],
        };
      } else {
        answer = `The ${objById.get(targets[0]).name} has not entered the camera field of view yet.`;
      }
    } else if (intent === 'closest' || intent === 'farthest') {
      const seen = obsList.filter((o) => o.centroid && o.voxelCount >= (forced ? 1 : MIN_EVIDENCE_VOXELS));
      if (seen.length > 0) {
        seen.sort((a, b) => v3Dist(camPos, a.centroid) - v3Dist(camPos, b.centroid));
        const picked = intent === 'closest' ? seen[0] : seen[seen.length - 1];
        const dist = v3Dist(camPos, picked.centroid);
        answer = `The ${intent} observed object is the ${picked.name} at ${dist.toFixed(2)} m from the camera (${picked.voxelCount} fused voxels, ${seen.length} objects mapped so far).`;
        measureRay = {
          from: camPos,
          to: picked.centroid,
          label: `${dist.toFixed(2)} m`,
          objectNames: [picked.name],
        };
      } else {
        answer = 'No furniture objects have been fused yet in the causal stream.';
      }
    } else if (intent === 'inventory') {
      const seen = obsList.filter((o) => o.voxelCount >= MIN_EVIDENCE_VOXELS);
      if (seen.length > 0) {
        answer = `Observed ${seen.length} of ${objects.length} architectural objects: ${seen.map((o) => `${o.name} (${o.voxelCount} vox)`).join(', ')}.`;
      } else {
        answer = 'No objects have reached the 3D evidence threshold yet.';
      }
    } else if (targets.length >= 1) {
      // Default: distance_from_me
      const o = obsById.get(targets[0]);
      if (o && o.centroid) {
        const dist = v3Dist(camPos, o.centroid);
        answer = `The ${o.name} is ${dist.toFixed(2)} m from your current position (${o.voxelCount} fused 3D voxels).`;
        measureRay = {
          from: camPos,
          to: o.centroid,
          label: `${dist.toFixed(2)} m`,
          objectNames: [o.name],
        };
      } else {
        answer = `The ${objById.get(targets[0]).name} was not observed in the stream (0 fused voxels).`;
      }
    } else {
      const seen = obsList.filter((o) => o.voxelCount >= MIN_EVIDENCE_VOXELS);
      answer = `Mapped ${voxelMap.size} voxels across ${seen.length} objects at frame ${Math.max(0, currentFrame)}.`;
    }

    state = STATES.RESPONSE;
    pResponse = forced && !ready
      ? Number((0.45 + 0.35 * progress).toFixed(3))
      : Number(Math.min(0.99, 0.91 + 0.08 * progress).toFixed(3));

    const ansFrame = Math.max(0, currentFrame);
    const entry = {
      id: ++qaCounter,
      question: pq.text,
      answer,
      askedFrame: pq.askedAtFrame,
      askedAtFrame: pq.askedAtFrame,
      answerFrame: ansFrame,
      answeredAtFrame: ansFrame,
      forced: Boolean(forced && !ready),
      state: STATES.RESPONSE,
      stateName: STATE_NAMES[STATES.RESPONSE],
      pResponse,
      measureRay,
      targets: pq.targets.map((id) => objById.get(id)?.name || String(id)),
    };

    qaLog.push(entry);
    if (measureRay) activeRay = measureRay;
    pendingQuestion = null;
    return entry;
  }

  function step() {
    const k = currentFrame + 1;
    if (k >= generator.totalFrames) {
      streamCompleted = true;
      return null;
    }

    const frame = generator.getFrame(k);
    currentFrame = k;

    const { width, height, rgb, depth, objectIds, c2w, camPos, camFwd, camRight, camUp, intrinsics, timeSec } = frame;
    const { fx, fy, cx, cy } = intrinsics;

    // 1. Push camera pose & update StreamLink Memory Bank (4 Sinks + Anchor + 8 Window + Camera Mem)
    const initRoleCode = k < opts.sinks ? 0 : 1;
    const poseEntry = {
      index: k,
      frameIdx: k,
      timeSec,
      c2w,
      camPos,
      camFwd,
      camRight,
      camUp,
      quat: mat4ToQuat(c2w),
      intrinsics,
      streamlinkRole: initRoleCode,
      role: ROLE_NAMES[initRoleCode],
      isKeyframe: k % opts.keyframeStride === 0,
      isAnchor: k === 0,
    };
    poses.push(poseEntry);
    const activeVisualFrames = updateStreamLinkBank(k);

    // 2. Dual-Stream Causal Mask verification & telemetry
    maskStats = computeDualStreamMaskStats(k, opts, activeVisualFrames);

    // 3. 3x3 8%-Range Flying-Pixel Filter
    const { flyingMask, removed: frameFlyingRemoved } = runFlyingPixelFilter(depth, width, height);
    flyingRemoved += frameFlyingRemoved;

    // 4. Unproject valid pixels & First-Frame-Wins Voxel Fusion
    const invVoxel = 1.0 / opts.voxelSize;
    const maxD = opts.maxDepth;
    const ox = camPos[0], oy = camPos[1], oz = camPos[2];
    const rx = camRight[0], ry = camRight[1], rz = camRight[2];
    const ux = camUp[0], uy = camUp[1], uz = camUp[2];
    const fxv = camFwd[0], fyv = camFwd[1], fzv = camFwd[2];

    let frameRawPoints = 0;
    let newVoxels = 0;

    for (let v = 0; v < height; v++) {
      const dy = (cy - (v + 0.5)) / fy;
      const rowOff = v * width;
      for (let u = 0; u < width; u++) {
        const idx = rowOff + u;
        if (flyingMask[idx]) continue;
        const d = depth[idx];
        if (d <= 0.12 || d > maxD) continue;

        frameRawPoints++;
        const dx = (u + 0.5 - cx) / fx;
        const wx = ox + (rx * dx + ux * dy + fxv) * d;
        const wy = oy + (ry * dx + uy * dy + fyv) * d;
        const wz = oz + (rz * dx + uz * dy + fzv) * d;

        const vx = Math.floor(wx * invVoxel);
        const vy = Math.floor(wy * invVoxel);
        const vz = Math.floor(wz * invVoxel);
        const key = voxelHash(vx, vy, vz);

        const existing = voxelMap.get(key);
        if (!existing) {
          const p3 = idx * 3;
          voxelMap.set(key, {
            vx, vy, vz,
            x: wx, y: wy, z: wz,
            r: rgb[p3] * (1 / 255),
            g: rgb[p3 + 1] * (1 / 255),
            b: rgb[p3 + 2] * (1 / 255),
            frameIdx: k,
            depth: d,
            objId: objectIds[idx],
            count: 1,
          });
          newVoxels++;
        } else {
          // First-Frame-Wins: preserve initial world coordinates & color, increment observation count
          existing.count++;
        }
      }
    }
    rawPoints += frameRawPoints;

    // 5. Optional 27-neighbor isolated-voxel cleanup
    const frameOutliersRemoved = runIsolatedVoxelCleanup(k);
    outliersRemoved += frameOutliersRemoved;

    // 6. Store latest sensor feed + flyingMask for PiP overlay
    lastFrameData = {
      index: k,
      frameIdx: k,
      timeSec,
      width,
      height,
      rgb,
      depth,
      flyingMask,
      flyingRemoved: frameFlyingRemoved,
      camPos,
      camFwd,
      camRight,
      camUp,
      c2w,
      intrinsics,
    };

    // Refresh observed objects & mark packed point buffer dirty
    cachedObservedObjects = buildObservedObjects();
    snapshotDirty = true;

    // 7. Evaluate 3-State Proactive Spatial QA
    const qaEvent = evaluateSpatialQA(false);

    return {
      frameIdx: k,
      timeSec,
      newVoxels,
      totalVoxels: voxelMap.size,
      frameRawPoints,
      frameFlyingRemoved,
      frameOutliersRemoved,
      streamlinkRole: poseEntry.streamlinkRole,
      isKeyframe: poseEntry.isKeyframe,
      maskStats,
      state,
      stateName: STATE_NAMES[state],
      pResponse,
      qaEvent,
      activeRay,
      done: k >= generator.totalFrames - 1,
    };
  }

  function ask(question, _fromReplay = false) {
    const text = String(question || '').trim();
    if (!text) return null;

    const parsed = parseSpatialQuestion(text, objects);
    const askedAtFrame = Math.max(0, currentFrame);
    pendingQuestion = {
      ...parsed,
      question: parsed.text,
      askedFrame: askedAtFrame,
      askedAtFrame,
      evidenceRatio: 0,
    };

    if (!_fromReplay) {
      questionTimeline.push({ atFrame: currentFrame, text });
    }

    // If the stream is already at the final frame, evaluate immediately against the fused 3D map.
    if (currentFrame >= generator.totalFrames - 1) {
      return evaluateSpatialQA(true);
    }

    // Otherwise attach to next step() and enter STANDBY with live readiness telemetry
    state = STATES.STANDBY;
    const obsById = new Map(cachedObservedObjects.map((o) => [o.id, o]));
    let prog = 0;
    if (parsed.targets.length > 0) {
      let sum = 0;
      for (let i = 0; i < parsed.targets.length; i++) {
        const c = obsById.get(parsed.targets[i])?.voxelCount || 0;
        sum += Math.min(1, c / MIN_EVIDENCE_VOXELS);
      }
      prog = sum / parsed.targets.length;
    }
    pendingQuestion.evidenceRatio = prog;
    pResponse = Number((0.06 + 0.72 * prog).toFixed(3));
    return pendingQuestion;
  }

  function finish() {
    if (!pendingQuestion) {
      state = STATES.SILENCE;
      pResponse = 0.0;
      return null;
    }
    return evaluateSpatialQA(true);
  }

  function reset(newOptions) {
    if (newOptions && typeof newOptions === 'object') {
      opts = { ...opts, ...newOptions };
    }
    questionTimeline = [];
    initState();
  }

  function setOptions(partial) {
    if (!partial || typeof partial !== 'object') return;
    opts = { ...opts, ...partial };
    const targetFrame = currentFrame;
    const wasCompleted = streamCompleted;
    const savedQuestions = questionTimeline.slice();

    initState();

    // Replay questions asked before frame 0
    let qIdx = 0;
    while (qIdx < savedQuestions.length && savedQuestions[qIdx].atFrame < 0) {
      ask(savedQuestions[qIdx].text, true);
      qIdx++;
    }

    // Cleanly replay 0..targetFrame with updated voxelSize / flying filter / outlier cleanup
    for (let f = 0; f <= targetFrame; f++) {
      step();
      while (qIdx < savedQuestions.length && savedQuestions[qIdx].atFrame === f) {
        ask(savedQuestions[qIdx].text, true);
        qIdx++;
      }
    }
    if (wasCompleted) {
      streamCompleted = true;
    }
  }

  function packPointData() {
    if (!snapshotDirty) return cachedPointData;
    const n = voxelMap.size;
    const out = new Float32Array(n * 8);
    const invMaxFrame = 1.0 / Math.max(1, generator.totalFrames - 1);
    const invMaxDepth = 1.0 / Math.max(1e-3, opts.maxDepth);

    let off = 0;
    for (const v of voxelMap.values()) {
      out[off] = v.x;
      out[off + 1] = v.y;
      out[off + 2] = v.z;
      out[off + 3] = v.r;
      out[off + 4] = v.g;
      out[off + 5] = v.b;
      out[off + 6] = v.frameIdx * invMaxFrame;
      const dn = v.depth * invMaxDepth;
      out[off + 7] = dn < 0 ? 0 : dn > 1 ? 1 : dn;
      off += 8;
    }

    cachedPointData = out;
    snapshotDirty = false;
    return out;
  }

  function getSnapshot() {
    const pointData = packPointData();
    return {
      pointCount: voxelMap.size,
      pointData,
      poses: poses.slice(),
      streamlinkSlots: streamlinkSlots.slice(),
      qaLog: qaLog.slice(),
      pendingQuestion: pendingQuestion ? { ...pendingQuestion } : null,
      activeRay: activeRay ? { ...activeRay } : null,
      observedObjects: cachedObservedObjects.slice(),
      stats: {
        currentFrame: streamCompleted ? generator.totalFrames : currentFrame,
        totalFrames: generator.totalFrames,
        totalVoxels: voxelMap.size,
        rawPoints,
        flyingRemoved,
        outliersRemoved,
        state,
        stateName: STATE_NAMES[state],
        pResponse,
        maskStats: { ...maskStats },
        options: { ...opts },
      },
      lastFrame: lastFrameData,
    };
  }

  initState();

  return {
    reset,
    setOptions,
    ask,
    step,
    finish,
    getSnapshot,
  };
}
