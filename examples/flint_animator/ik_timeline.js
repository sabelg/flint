// Flint Animator — Analytic 2-Bone IK, Pinning, Easing, Tween, Over/Fade, Mirror & FK
// Pure ES module, zero external dependencies.

import {
  KATANA_TIP_LOCAL,
  v3Add, v3Sub, v3Scale, v3Dot, v3Cross, v3Len, v3Norm, v3Lerp, v3Dist,
  qId, qNorm, qConj, qMul, qRotVec, qSlerp, qFromAxisAngle,
} from './rig.js';

export const EASES = ['auto', 'smooth', 'in', 'out', 'linear', 'hold'];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(t) {
  const u = clamp(t, 0, 1);
  return u * u * (3 - 2 * u);
}

export function applyEase(t, ease = 'auto') {
  const u = clamp(t, 0, 1);
  switch (ease) {
    case 'hold':
      return u < 1 ? 0 : 1;
    case 'linear':
      return u;
    case 'in':
      return u * u * u;
    case 'out': {
      const r = 1 - u;
      return 1 - r * r * r;
    }
    case 'smooth':
      return u * u * (3 - 2 * u);
    case 'auto':
    default:
      // Smooth C2 quintic ease for fluid anime keyframe interpolation
      return u * u * u * (u * (u * 6 - 15) + 10);
  }
}

// Shortest-arc quaternion rotating unit vector `from` to unit vector `to`,
// with explicit fallback axis for 180-degree antiparallel vectors (anti-flip).
function qFromTwoVectors(from, to, fallbackAxis = [1, 0, 0]) {
  const u = v3Norm(from);
  const v = v3Norm(to);
  if (v3Len(u) < 1e-8 || v3Len(v) < 1e-8) return qId();
  const d = clamp(v3Dot(u, v), -1, 1);
  if (d > 0.999999) return qId();
  if (d < -0.999999) {
    let ax = v3Sub(fallbackAxis, v3Scale(u, v3Dot(fallbackAxis, u)));
    if (v3Len(ax) < 1e-5) {
      const ortho = Math.abs(u[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
      ax = v3Cross(u, ortho);
    }
    return qFromAxisAngle(ax, Math.PI);
  }
  const c = v3Cross(u, v);
  const w = 1 + d;
  return qNorm([c[0], c[1], c[2], w]);
}

// ============================================================================
// Analytic Anti-Flip 2-Bone IK Solver
// ============================================================================

/**
 * Exact analytic 2-bone IK solver with pole-vector anti-flip.
 * @param {number[]} a      Upper joint world pos (shoulder / hip)
 * @param {number[]} b      Middle joint world pos (elbow / knee) in current FK pose
 * @param {number[]} c      End joint world pos (hand / foot) in current FK pose
 * @param {number[]} target Desired end joint world pos
 * @param {number[]} hint   World-space pole direction toward which the middle joint bends
 * @returns {{ upperQ: number[], middleQ: number[], reached: boolean, elbowPos: number[], endPos: number[] }}
 */
export function solveTwoBoneIK(a, b, c, target, hint = [0, 0, 1]) {
  const u0 = v3Sub(b, a);
  const v0 = v3Sub(c, b);
  const L1 = v3Len(u0);
  const L2 = v3Len(v0);

  if (L1 < 1e-6 || L2 < 1e-6) {
    return { upperQ: qId(), middleQ: qId(), reached: false, elbowPos: [...b], endPos: [...c] };
  }

  const dVec = v3Sub(target, a);
  const D = v3Len(dVec);
  const maxReach = (L1 + L2) - 1e-5;
  const minReach = Math.abs(L1 - L2) + 1e-5;
  const reached = (D <= L1 + L2 + 1e-4) && (D >= Math.abs(L1 - L2) - 1e-4);

  const dir = D > 1e-7 ? v3Scale(dVec, 1 / D) : v3Norm(u0);
  const Dc = clamp(D, minReach, maxReach);

  // Law of cosines for upper bone angle alpha relative to target axis `dir`
  const cosAlpha = clamp((L1 * L1 + Dc * Dc - L2 * L2) / (2 * L1 * Dc), -1, 1);
  const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

  // Project pole hint orthogonal to `dir` for guaranteed anti-flip bend plane
  let pole = v3Sub(hint, v3Scale(dir, v3Dot(hint, dir)));
  if (v3Len(pole) < 1e-5) {
    // Fallback to current bend plane if hint is collinear with target axis
    pole = v3Sub(u0, v3Scale(dir, v3Dot(u0, dir)));
  }
  if (v3Len(pole) < 1e-5) {
    const ref = Math.abs(dir[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1];
    pole = v3Cross(dir, ref);
  }
  const poleDir = v3Norm(pole);
  const bendAxis = v3Norm(v3Cross(dir, poleDir));

  // Solved exact joint positions
  const elbowPos = v3Add(
    a,
    v3Add(v3Scale(dir, L1 * cosAlpha), v3Scale(poleDir, L1 * sinAlpha))
  );
  const endPos = v3Add(a, v3Scale(dir, Dc));

  // World-space delta rotations taking (a->b->c) cleanly to (a->elbowPos->endPos)
  const eU0 = v3Scale(u0, 1 / L1);
  const eU1 = v3Norm(v3Sub(elbowPos, a));
  const upperQ = qFromTwoVectors(eU0, eU1, bendAxis);

  // Lower limb vector after upperQ carries it along
  const vAfterUpper = qRotVec(upperQ, v0);
  const eV0 = v3Norm(vAfterUpper);
  const eV1 = v3Norm(v3Sub(endPos, elbowPos));
  const middleQ = qFromTwoVectors(eV0, eV1, bendAxis);

  return { upperQ, middleQ, reached, elbowPos, endPos };
}

// ============================================================================
// Forward Kinematics
// ============================================================================

export function computeFK(rig, localP, localQ) {
  const n = rig.bones.length;
  const worldP = new Array(n);
  const worldQ = new Array(n);
  for (let i = 0; i < n; i++) {
    const parent = rig.bones[i].parent;
    const lp = localP[i];
    const lq = qNorm(localQ[i]);
    if (parent < 0) {
      worldP[i] = [lp[0], lp[1], lp[2]];
      worldQ[i] = lq;
    } else {
      worldP[i] = v3Add(worldP[parent], qRotVec(worldQ[parent], lp));
      worldQ[i] = qNorm(qMul(worldQ[parent], lq));
    }
  }
  return { worldP, worldQ };
}

// ============================================================================
// Track & Pin Helpers
// ============================================================================

function normalizeFrame(clip, frameFloat) {
  const len = clip.length || 0;
  if (len <= 0) return 0;
  if (frameFloat >= 0 && frameFloat <= len) return frameFloat;
  if (clip.loop) {
    return ((frameFloat % len) + len) % len;
  }
  return clamp(frameFloat, 0, len);
}

function sampleTrack(keys, f, restP, restQ) {
  if (!keys || keys.length === 0) {
    return { p: [restP[0], restP[1], restP[2]], q: [restQ[0], restQ[1], restQ[2], restQ[3]] };
  }
  if (keys.length === 1 || f <= keys[0].f) {
    const k = keys[0];
    return {
      p: k.p ? [k.p[0], k.p[1], k.p[2]] : [restP[0], restP[1], restP[2]],
      q: k.q ? qNorm(k.q) : [restQ[0], restQ[1], restQ[2], restQ[3]],
    };
  }
  const last = keys[keys.length - 1];
  if (f >= last.f) {
    return {
      p: last.p ? [last.p[0], last.p[1], last.p[2]] : [restP[0], restP[1], restP[2]],
      q: last.q ? qNorm(last.q) : [restQ[0], restQ[1], restQ[2], restQ[3]],
    };
  }

  // Locate bracketing interval [k0, k1]
  let idx = 0;
  for (let i = 0; i < keys.length - 1; i++) {
    if (f >= keys[i].f && f <= keys[i + 1].f) {
      idx = i;
      break;
    }
  }
  const k0 = keys[idx];
  const k1 = keys[idx + 1];
  const span = k1.f - k0.f;
  const rawU = span > 1e-9 ? (f - k0.f) / span : 0;
  const t = applyEase(rawU, k0.e || 'auto');

  const q0 = k0.q || restQ;
  const q1 = k1.q || restQ;
  const q = qSlerp(q0, q1, t);

  let p;
  if (k0.p || k1.p) {
    const p0 = k0.p || restP;
    const p1 = k1.p || restP;
    p = v3Lerp(p0, p1, t);
  } else {
    p = [restP[0], restP[1], restP[2]];
  }
  return { p, q };
}

// Computes smooth pin blend weight in [0, 1] over [pin.start, pin.end)
// (with exact boundary inclusion when pin.end >= clip.length at f === clip.length).
function computePinWeight(pin, f, clipLen) {
  const start = pin.start ?? 0;
  const end = pin.end ?? clipLen;
  const atClipEnd = end >= clipLen - 1e-6 && Math.abs(f - clipLen) <= 1e-6;
  if (f < start || (f >= end && !atClipEnd)) {
    return 0;
  }
  const ease = pin.ease ?? 0;
  if (ease <= 0) return 1;

  // Ease-in only when pin begins after frame 0; ease-out only when pin releases before clip end.
  const wIn = start > 1e-6 ? smoothstep((f - start) / ease) : 1;
  const wOut = end < clipLen - 1e-6 ? smoothstep((end - f) / ease) : 1;
  return Math.min(wIn, wOut);
}

function applyLimbIK(rig, limb, localQ, worldP, worldQ, targetPos, targetRot, lockRot, weight, customHint) {
  if (weight <= 1e-5) return;
  const { upper, middle, end } = limb;
  const a = worldP[upper];
  const b = worldP[middle];
  const c = worldP[end];

  const effTarget = weight >= 0.9999 ? targetPos : v3Lerp(c, targetPos, weight);

  // Rotate character-space pole hint with the limb's parent (hips for legs, chest for arms)
  const parentIdx = rig.bones[upper].parent;
  const hint = customHint
    ? customHint
    : parentIdx >= 0
      ? qRotVec(worldQ[parentIdx], limb.hint)
      : limb.hint;

  const ik = solveTwoBoneIK(a, b, c, effTarget, hint);

  const newWorldQ_upper = qNorm(qMul(ik.upperQ, worldQ[upper]));
  if (parentIdx >= 0) {
    localQ[upper] = qNorm(qMul(qConj(worldQ[parentIdx]), newWorldQ_upper));
  } else {
    localQ[upper] = newWorldQ_upper;
  }

  const newWorldQ_middle = qNorm(qMul(ik.middleQ, qMul(ik.upperQ, worldQ[middle])));
  localQ[middle] = qNorm(qMul(qConj(newWorldQ_upper), newWorldQ_middle));

  if (lockRot && targetRot) {
    const effRot = weight >= 0.9999 ? qNorm(targetRot) : qSlerp(worldQ[end], qNorm(targetRot), weight);
    localQ[end] = qNorm(qMul(qConj(newWorldQ_middle), effRot));
  }
}

// ============================================================================
// Clip Evaluation
// ============================================================================

export function evaluateClip(rig, clip, frameFloat, ikOverrides = null) {
  const f = normalizeFrame(clip, frameFloat);
  const n = rig.bones.length;
  const localP = new Array(n);
  const localQ = new Array(n);

  const tracks = clip.tracks || {};
  for (let i = 0; i < n; i++) {
    const bone = rig.bones[i];
    const keys = tracks[i] || tracks[String(i)] || null;
    const sampled = sampleTrack(keys, f, bone.restLocalP, bone.restLocalQ);
    localP[i] = sampled.p;
    localQ[i] = sampled.q;
  }

  // Initial FK pass
  let { worldP, worldQ } = computeFK(rig, localP, localQ);

  const activePins = [];
  const fullFootPins = [];
  const overriddenLimbs = new Set();

  // Normalize interactive live IK overrides (drag gizmo / UI sliders)
  if (ikOverrides && typeof ikOverrides === 'object') {
    for (const limbId of Object.keys(ikOverrides)) {
      const ov = ikOverrides[limbId];
      if (!ov) continue;
      if (typeof ov === 'object' && !Array.isArray(ov) && ov.enabled === false) continue;
      const limb = rig.limbs[limbId];
      if (!limb) continue;
      overriddenLimbs.add(limbId);
      const pos = Array.isArray(ov) ? ov : ov.pos;
      if (!pos) continue;
      const rot = Array.isArray(ov) ? null : (ov.rot || null);
      const lockRot = Array.isArray(ov) ? false : Boolean(ov.lockRot && rot);
      const hint = Array.isArray(ov) ? null : (ov.hint || null);
      applyLimbIK(rig, limb, localQ, worldP, worldQ, pos, rot, lockRot, 1.0, hint);
      activePins.push(limbId);
    }
  }

  // Apply clip pins (skip any limb currently driven by live interactive override)
  const pins = clip.pins || [];
  for (let i = 0; i < pins.length; i++) {
    const pin = pins[i];
    const limb = rig.limbs[pin.limb];
    if (!limb || overriddenLimbs.has(pin.limb)) continue;
    const w = computePinWeight(pin, f, clip.length || 0);
    if (w <= 1e-4) continue;
    applyLimbIK(
      rig,
      limb,
      localQ,
      worldP,
      worldQ,
      pin.pos,
      pin.rot || qId(),
      Boolean(pin.lockRot),
      w,
      pin.hint || null
    );
    if (!activePins.includes(pin.limb)) {
      activePins.push(pin.limb);
    }
    if (w >= 0.999 && (pin.limb === 'leftLeg' || pin.limb === 'rightLeg')) {
      fullFootPins.push({ limb, target: pin.pos });
    }
  }

  // Final FK pass after IK adjustments
  if (activePins.length > 0) {
    ({ worldP, worldQ } = computeFK(rig, localP, localQ));
  }

  // Measure foot slide error in millimeters for active fully-pinned feet
  let footSlideMM = 0;
  for (let i = 0; i < fullFootPins.length; i++) {
    const fp = fullFootPins[i];
    const errMM = v3Dist(worldP[fp.limb.end], fp.target) * 1000;
    if (errMM > footSlideMM) footSlideMM = errMM;
  }

  // Evaluate Katana prop Holds
  let prop = {
    visible: false,
    boneIdx: 12,
    worldP: [...worldP[12]],
    worldQ: [...worldQ[12]],
    tipWorldP: v3Add(worldP[12], qRotVec(worldQ[12], KATANA_TIP_LOCAL)),
  };

  const holds = clip.holds || [];
  let activeHold = null;
  for (let i = 0; i < holds.length; i++) {
    const h = holds[i];
    const start = h.start ?? 0;
    const end = h.end ?? (clip.length || 0);
    const atEnd = end >= (clip.length || 0) - 1e-6 && Math.abs(f - (clip.length || 0)) <= 1e-6;
    if (f >= start && (f < end || atEnd)) {
      activeHold = h;
      break;
    }
  }

  if (activeHold) {
    const boneIdx = typeof activeHold.boneIdx === 'number'
      ? activeHold.boneIdx
      : (rig.boneIndex[activeHold.bone] ?? 12);
    const offP = activeHold.offsetP || [0, -0.055, 0.025];
    const offQ = activeHold.offsetQ || qId();
    const pWorldP = v3Add(worldP[boneIdx], qRotVec(worldQ[boneIdx], offP));
    const pWorldQ = qNorm(qMul(worldQ[boneIdx], offQ));
    const tipWorldP = v3Add(pWorldP, qRotVec(pWorldQ, KATANA_TIP_LOCAL));
    prop = {
      visible: activeHold.visible !== false,
      boneIdx,
      worldP: pWorldP,
      worldQ: pWorldQ,
      tipWorldP,
    };
  }

  return { localP, localQ, worldP, worldQ, prop, activePins, footSlideMM };
}

// ============================================================================
// Timeline Editing Tools: Tween, Over/Fade/Hold, L<->R Mirror
// ============================================================================

function upsertKey(keys, key) {
  const eps = 1e-4;
  for (let i = 0; i < keys.length; i++) {
    if (Math.abs(keys[i].f - key.f) < eps) {
      keys[i] = key;
      return;
    }
  }
  keys.push(key);
  keys.sort((a, b) => a.f - b.f);
}

/**
 * Inserts/updates a keyframe at `frame` blending previous & next keys by `ratio`.
 * Supports overshoot / anticipation ratios (e.g. -0.25 .. 1.25).
 */
export function tweenKeyAtFrame(clip, frame, ratio, targetBoneIdx = null) {
  const tracks = clip.tracks || {};
  const boneKeys = targetBoneIdx !== null && targetBoneIdx !== undefined
    ? [String(targetBoneIdx)]
    : Object.keys(tracks);

  for (let b = 0; b < boneKeys.length; b++) {
    const kId = boneKeys[b];
    const keys = tracks[kId];
    if (!keys || keys.length < 2) continue;

    let prev = null;
    let next = null;
    for (let i = 0; i < keys.length; i++) {
      if (keys[i].f < frame - 1e-4) prev = keys[i];
      if (keys[i].f > frame + 1e-4 && !next) next = keys[i];
    }
    if (!prev || !next) continue;

    const q = qSlerp(prev.q || qId(), next.q || qId(), ratio);
    const newKey = { f: frame, q, e: 'auto' };
    if (prev.p || next.p) {
      const p0 = prev.p || next.p;
      const p1 = next.p || prev.p;
      newKey.p = v3Lerp(p0, p1, ratio);
    }
    upsertKey(keys, newKey);
  }
  return clip;
}

/**
 * neko-animator `over/fade/hold` range modifier:
 * Applies rotational delta `deltaQ` to `boneIdx` across [startF, endF]
 * with smooth ramp over `fade` frames; when `holdMode` is true, holds the offset to clip end.
 */
export function applyOverFadeEdit(clip, boneIdx, deltaQ, startF, endF, fade = 4, holdMode = false) {
  if (!clip.tracks) clip.tracks = {};
  const id = String(boneIdx);
  if (!clip.tracks[id] || clip.tracks[id].length === 0) {
    clip.tracks[id] = [
      { f: 0, q: qId(), e: 'auto' },
      { f: clip.length || 30, q: qId(), e: 'auto' },
    ];
  }
  const keys = clip.tracks[id];
  const len = clip.length || 30;
  const sF = clamp(Math.min(startF, endF), 0, len);
  const eF = clamp(Math.max(startF, endF), 0, len);
  const fd = Math.max(0, fade || 0);
  const dq = qNorm(deltaQ || qId());

  // Ensure anchor keyframes exist at range boundaries before mutating keys
  const anchors = [sF];
  if (fd > 0 && sF - fd >= 0) anchors.push(sF - fd);
  if (!holdMode) {
    anchors.push(eF);
    if (fd > 0 && eF + fd <= len) anchors.push(eF + fd);
  } else {
    anchors.push(len);
  }

  // Sample existing track cleanly before inserting anchors
  const existingSnapshot = keys.map((k) => ({
    f: k.f,
    q: [...(k.q || qId())],
    ...(k.p ? { p: [...k.p] } : {}),
    e: k.e || 'auto',
  }));
  const defaultP = existingSnapshot.find((k) => k.p)?.p || [0, 0, 0];
  const hasP = existingSnapshot.some((k) => Boolean(k.p));

  for (let i = 0; i < anchors.length; i++) {
    const af = anchors[i];
    const exists = keys.some((k) => Math.abs(k.f - af) < 1e-4);
    if (!exists) {
      const samp = sampleTrack(existingSnapshot, af, defaultP, qId());
      const nk = { f: af, q: samp.q, e: 'auto' };
      if (hasP) nk.p = samp.p;
      upsertKey(keys, nk);
    }
  }

  // Compute smooth over/fade/hold weight at frame `f`
  const weightAt = (f) => {
    if (f < sF - fd) return 0;
    if (f < sF) return fd > 0 ? smoothstep((f - (sF - fd)) / fd) : 1;
    if (holdMode || f <= eF) return 1;
    if (f < eF + fd) return fd > 0 ? smoothstep((eF + fd - f) / fd) : 0;
    return 0;
  };

  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    const w = weightAt(k.f);
    if (w > 1e-5) {
      const stepQ = qSlerp(qId(), dq, w);
      k.q = qNorm(qMul(stepQ, k.q || qId()));
    }
  }

  return clip;
}

// Mirror quaternion across YZ plane (flip X): pitch unchanged, yaw & roll negated
function mirrorQ(q) {
  return [q[0], -q[1], -q[2], q[3]];
}

function mirrorP(p) {
  return [-p[0], p[1], p[2]];
}

const LR_BONE_SWAP = {
  7: 10, 10: 7,
  8: 11, 11: 8,
  9: 12, 12: 9,
  13: 16, 16: 13,
  14: 17, 17: 14,
  15: 18, 18: 15,
};

const LR_LIMB_SWAP = {
  leftArm: 'rightArm',
  rightArm: 'leftArm',
  leftLeg: 'rightLeg',
  rightLeg: 'leftLeg',
};

/**
 * Full L<->R mirror of all tracks, pins, and katana holds.
 * Mutates `clip` in-place and returns it so both `mirrorClipLR(rig, clip)`
 * and `clip = mirrorClipLR(rig, clip)` work seamlessly.
 */
export function mirrorClipLR(rig, clip) {
  const newTracks = {};
  const oldTracks = clip.tracks || {};

  for (const key of Object.keys(oldTracks)) {
    const idx = Number(key);
    const dstIdx = LR_BONE_SWAP[idx] !== undefined ? LR_BONE_SWAP[idx] : idx;
    const srcKeys = oldTracks[key];
    newTracks[dstIdx] = srcKeys.map((k) => {
      const mk = {
        f: k.f,
        q: mirrorQ(k.q || qId()),
        e: k.e || 'auto',
      };
      if (k.p) mk.p = mirrorP(k.p);
      return mk;
    });
  }
  clip.tracks = newTracks;

  if (Array.isArray(clip.pins)) {
    clip.pins = clip.pins.map((pin) => ({
      ...pin,
      limb: LR_LIMB_SWAP[pin.limb] || pin.limb,
      pos: mirrorP(pin.pos),
      ...(pin.rot ? { rot: mirrorQ(pin.rot) } : {}),
      ...(pin.hint ? { hint: mirrorP(pin.hint) } : {}),
    }));
  }

  if (Array.isArray(clip.holds)) {
    clip.holds = clip.holds.map((h) => {
      const srcIdx = typeof h.boneIdx === 'number'
        ? h.boneIdx
        : (rig.boneIndex[h.bone] ?? 12);
      const dstIdx = LR_BONE_SWAP[srcIdx] !== undefined ? LR_BONE_SWAP[srcIdx] : srcIdx;
      return {
        ...h,
        boneIdx: dstIdx,
        bone: rig.bones[dstIdx]?.name || h.bone,
        ...(h.offsetP ? { offsetP: mirrorP(h.offsetP) } : {}),
        ...(h.offsetQ ? { offsetQ: mirrorQ(h.offsetQ) } : {}),
      };
    });
  }

  return clip;
}

// ============================================================================
// Verification & Viewport Visualization Helpers
// ============================================================================

/**
 * Measures maximum & mean world drift (in millimeters) of pinned feet across
 * all fully-pinned frames of a clip.
 */
export function measureClipFootSlide(rig, clip) {
  const footPins = (clip.pins || []).filter(
    (p) => p.limb === 'leftLeg' || p.limb === 'rightLeg'
  );
  const pinCount = footPins.length;
  if (pinCount === 0) {
    return { maxSlideMM: 0, meanSlideMM: 0, pinnedFrames: 0, pinCount: 0 };
  }

  const len = Math.max(1, Math.round(clip.length || 0));
  let maxSlideMM = 0;
  let sumSlideMM = 0;
  let sampleCount = 0;
  let pinnedFrames = 0;

  for (let step = 0; step <= len * 2; step++) {
    const f = step * 0.5;
    let frameHasFullPin = false;
    const activeFull = [];
    for (let i = 0; i < footPins.length; i++) {
      const pin = footPins[i];
      const w = computePinWeight(pin, f, clip.length || len);
      if (w >= 0.999) {
        activeFull.push(pin);
        frameHasFullPin = true;
      }
    }
    if (!frameHasFullPin) continue;
    if (step % 2 === 0) pinnedFrames++;

    const pose = evaluateClip(rig, clip, f);
    for (let i = 0; i < activeFull.length; i++) {
      const pin = activeFull[i];
      const limb = rig.limbs[pin.limb];
      const driftMM = v3Dist(pose.worldP[limb.end], pin.pos) * 1000;
      if (driftMM > maxSlideMM) maxSlideMM = driftMM;
      sumSlideMM += driftMM;
      sampleCount++;
    }
  }

  return {
    maxSlideMM,
    meanSlideMM: sampleCount > 0 ? sumSlideMM / sampleCount : 0,
    pinnedFrames,
    pinCount,
  };
}

/**
 * Samples world trajectory of a bone (by index or name) or the katana blade tip
 * (`'katana'`, `'prop'`, or `-1`) across the clip for viewport motion trails.
 */
export function computeMotionTrail(rig, clip, boneIdxOrKatana, samples = 48) {
  const count = Math.max(2, samples | 0);
  const len = clip.length || 1;
  const isKatana = boneIdxOrKatana === 'katana' || boneIdxOrKatana === 'prop' || boneIdxOrKatana === -1;
  const boneIdx = isKatana
    ? -1
    : typeof boneIdxOrKatana === 'string'
      ? (rig.boneIndex[boneIdxOrKatana] ?? 0)
      : (boneIdxOrKatana | 0);

  const pts = new Array(count);
  for (let i = 0; i < count; i++) {
    const f = (i / (count - 1)) * len;
    const pose = evaluateClip(rig, clip, f);
    if (isKatana) {
      pts[i] = [...pose.prop.tipWorldP];
    } else {
      const p = pose.worldP[boneIdx] || pose.worldP[0];
      pts[i] = [p[0], p[1], p[2]];
    }
  }
  return pts;
}
