// Flint Animator — 8 Built-in Stylized Kunoichi Ninja Presets & Squat Pin Anti-Slide Test
// Pure ES module, zero external dependencies.

import { qId, qNorm, qMul, qFromEulerPYR, qFromAxisAngle } from './rig.js';

export const PRESET_NAMES = [
  'Slash',
  'Squat Pin Test',
  'Walk',
  'Run',
  'Backflip',
  'Idle',
  'Count to 5',
  'Greeting',
];

const B = {
  hips: 0, spine: 1, chest: 2, neck: 3, head: 4, scarf1: 5, scarf2: 6,
  lUA: 7, lLA: 8, lH: 9,
  rUA: 10, rLA: 11, rH: 12,
  lUL: 13, lLL: 14, lF: 15,
  rUL: 16, rLL: 17, rF: 18,
};

function eul(p, y, r) {
  return qFromEulerPYR(p, y, r);
}

function key(f, pyr, ease = 'auto', p = null) {
  const k = { f, q: pyr ? eul(pyr[0], pyr[1], pyr[2]) : qId(), e: ease };
  if (p) k.p = [p[0], p[1], p[2]];
  return k;
}

// Katana hold presets:
// Back sheath on spine (bone 1): hilt rises over right shoulder (-X, +Y), blade runs diagonally down-left behind back
const SHEATH_OFFSET_P = [-0.095, 0.285, -0.115];
const SHEATH_OFFSET_Q = qNorm(qMul(
  qFromAxisAngle([0, 0, 1], 28 * Math.PI / 180),
  qFromAxisAngle([1, 0, 0], 98 * Math.PI / 180)
));

// Standard forward grip in right hand (bone 12): blade extends naturally forward-up out of fist
const RHAND_GRIP_P = [-0.008, -0.068, 0.018];
const RHAND_GRIP_Q = eul(64, 0, -4);

// Stylish flourish grip in left hand (bone 9)
const LHAND_GRIP_P = [0.008, -0.068, 0.018];
const LHAND_GRIP_Q = eul(68, 0, 6);

function sheathHold(start, end) {
  return { start, end, boneIdx: B.spine, bone: 'spine', offsetP: SHEATH_OFFSET_P, offsetQ: SHEATH_OFFSET_Q, visible: true };
}

// ============================================================================
// 1. Slash — Dynamic Katana Draw, Diagonal Slash & Left-Hand Flourish
//    Both feet pinned [0, 40] -> 0.00 mm slide!
// ============================================================================
function buildSlash() {
  const len = 40;
  const tracks = {
    [B.hips]: [
      key(0,  [ 6, -12,  2], 'auto',   [-0.02, 0.80, -0.02]),
      key(7,  [10, -20,  3], 'in',     [-0.05, 0.76, -0.05]),
      key(14, [ 2, -24, -3], 'in',     [-0.04, 0.82, -0.03]),
      key(21, [14,  22, -5], 'out',    [ 0.06, 0.74,  0.09]),
      key(28, [ 8,  14,  2], 'smooth', [ 0.03, 0.79,  0.05]),
      key(34, [ 4,   6,  3], 'smooth', [ 0.01, 0.82,  0.01]),
      key(40, [ 6, -12,  2], 'auto',   [-0.02, 0.80, -0.02]),
    ],
    [B.spine]: [
      key(0,  [ 6,  -8,  0]),
      key(7,  [12, -14, -3], 'in'),
      key(14, [-6, -16, -6], 'in'),
      key(21, [16,  16,  5], 'out'),
      key(28, [10,  10,  3]),
      key(34, [ 6,   4,  0]),
      key(40, [ 6,  -8,  0]),
    ],
    [B.chest]: [
      key(0,  [ 6, -10,  0]),
      key(7,  [10, -16, -4], 'in'),
      key(14, [-8, -18, -6], 'in'),
      key(21, [14,  20,  6], 'out'),
      key(28, [ 8,  12,  3]),
      key(34, [ 4,   4,  0]),
      key(40, [ 6, -10,  0]),
    ],
    [B.neck]: [
      key(0,  [-4,  12,  0]),
      key(7,  [-6,  20,  0]),
      key(14, [ 4,  24,  0]),
      key(21, [-8, -22,  0]),
      key(28, [-4, -14,  0]),
      key(40, [-4,  12,  0]),
    ],
    [B.head]: [
      key(0,  [-4,  18,  0]),
      key(7,  [-6,  28,  3]),
      key(14, [ 2,  32,  4]),
      key(21, [-10, -34, -4]),
      key(28, [-6, -20, -2]),
      key(34, [-4,  -6,  0]),
      key(40, [-4,  18,  0]),
    ],
    [B.scarf1]: [
      key(0,  [ 8,  10,  4]),
      key(7,  [16,  28, 12]),
      key(14, [24,  42, 16]),
      key(21, [36, -46, -18], 'out'),
      key(28, [22, -26, -10]),
      key(34, [14,  -6,  -2]),
      key(40, [ 8,  10,  4]),
    ],
    [B.scarf2]: [
      key(0,  [ 6,  14,  6]),
      key(9,  [20,  34, 14]),
      key(16, [28,  48, 22]),
      key(23, [40, -56, -24], 'out'),
      key(31, [20, -28, -10]),
      key(40, [ 6,  14,  6]),
    ],
    // Right arm: reaches to back sheath -> draws high upper-right -> heroic diagonal slash across FRONT (+Z) -> handoff -> ready
    [B.rUA]: [
      key(0,  [-40, -10, -18]),
      key(7,  [-142, 16, -28], 'in'),   // grabs katana hilt over right shoulder
      key(14, [-142, -24, -48], 'in'),  // high coiled upper-right guard above shoulder!
      key(18, [-88,  18, -18], 'linear'), // mid-slash blazing right across center front!
      key(21, [-36,  48,  18], 'out'),  // explosive diagonal follow-through to lower-left!
      key(27, [-62,  34,  10], 'smooth'), // hands katana smoothly across to left hand
      key(34, [-32, -16, -28], 'smooth'),
      key(40, [-40, -10, -18]),
    ],
    [B.rLA]: [
      key(0,  [-64,  0,  0]),
      key(7,  [-116, 0,  0], 'in'),
      key(14, [-36,  0,  0], 'in'),
      key(18, [-14,  0,  0], 'linear'),
      key(21, [-16,  0,  0], 'out'),
      key(27, [-68,  0,  0]),
      key(34, [-54,  0,  0]),
      key(40, [-64,  0,  0]),
    ],
    [B.rH]: [
      key(0,  [ 0,  0,  0]),
      key(7,  [-18, 10, -12]),
      key(14, [-18, -12, -18]),
      key(18, [ 10,   0,  -4]),
      key(21, [ 26,  12,  14], 'out'),
      key(27, [  8,   0,   0]),
      key(40, [  0,   0,   0]),
    ],
    // Left arm: guard -> counterbalance -> catches katana at f=28 for forward flourish!
    [B.lUA]: [
      key(0,  [-58, -20,  24]),
      key(7,  [-74, -30,  32]),
      key(14, [-82, -22,  42]),
      key(21, [ 26,  22,  44], 'out'),  // whips back in counterbalance during right slash
      key(28, [-68, -28,   8], 'smooth'), // catches katana in front of torso
      key(34, [-96,  18,  42], 'out'),  // stylish wide forward-left flourish!
      key(40, [-58, -20,  24]),
    ],
    [B.lLA]: [
      key(0,  [-78,  0,  0]),
      key(7,  [-88,  0,  0]),
      key(14, [-58,  0,  0]),
      key(21, [-32,  0,  0]),
      key(28, [-72,  0,  0]),
      key(34, [-24,  0,  0]),
      key(40, [-78,  0,  0]),
    ],
    [B.lH]: [
      key(0,  [ 0,  0,  0]),
      key(28, [ 0, 10, 10]),
      key(34, [16, -12, 18]),
      key(40, [ 0,  0,  0]),
    ],
  };

  const pins = [
    { limb: 'leftLeg',  start: 0, end: len, ease: 0, pos: [ 0.20, 0.06,  0.20], rot: eul(0,  18, 0), lockRot: true },
    { limb: 'rightLeg', start: 0, end: len, ease: 0, pos: [-0.22, 0.06, -0.20], rot: eul(0, -28, 0), lockRot: true },
  ];

  // Katana Hold switches dynamically: spine sheath -> rightHand slash -> leftHand flourish!
  const holds = [
    sheathHold(0, 8),
    { start: 8,  end: 28, boneIdx: B.rH, bone: 'rightHand', offsetP: RHAND_GRIP_P, offsetQ: RHAND_GRIP_Q, visible: true },
    { start: 28, end: 37, boneIdx: B.lH, bone: 'leftHand',  offsetP: LHAND_GRIP_P, offsetQ: LHAND_GRIP_Q, visible: true },
    sheathHold(37, len),
  ];

  return { name: 'Slash', fps: 30, length: len, loop: true, tracks, pins, holds };
}

// ============================================================================
// 2. Squat Pin Test — Deep Athletic Crouch (-0.34 m) + Lateral Shift (±0.14 m)
//    Both feet locked flat [0, 36] proving 0.00 mm foot slide!
// ============================================================================
function buildSquatPinTest() {
  const len = 36;
  const tracks = {
    [B.hips]: [
      key(0,  [ 2,  0,  0], 'smooth', [ 0.00, 0.90,  0.00]),
      key(9,  [12,  6, -5], 'smooth', [ 0.14, 0.58, -0.04]),
      key(18, [16,  0,  0], 'smooth', [ 0.00, 0.56, -0.05]),
      key(27, [12, -6,  5], 'smooth', [-0.14, 0.58, -0.04]),
      key(36, [ 2,  0,  0], 'smooth', [ 0.00, 0.90,  0.00]),
    ],
    [B.spine]: [
      key(0,  [ 2,  0,  0]),
      key(9,  [14, -4,  4]),
      key(18, [18,  0,  0]),
      key(27, [14,  4, -4]),
      key(36, [ 2,  0,  0]),
    ],
    [B.chest]: [
      key(0,  [ 2,  0,  0]),
      key(9,  [10, -4,  4]),
      key(18, [12,  0,  0]),
      key(27, [10,  4, -4]),
      key(36, [ 2,  0,  0]),
    ],
    [B.neck]: [
      key(0,  [-2, 0, 0]),
      key(18, [-14, 0, 0]),
      key(36, [-2, 0, 0]),
    ],
    [B.head]: [
      key(0,  [-2,  0,  0]),
      key(9,  [-14, -6, -2]),
      key(18, [-18,  0,  0]),
      key(27, [-14,  6,  2]),
      key(36, [-2,  0,  0]),
    ],
    [B.scarf1]: [
      key(0,  [ 4,  0,  0]),
      key(9,  [16, -12, -8]),
      key(18, [22,  0,  0]),
      key(27, [16, 12,  8]),
      key(36, [ 4,  0,  0]),
    ],
    [B.scarf2]: [
      key(0,  [ 6,  0,  0]),
      key(11, [18, -16, -10]),
      key(20, [24,  0,  0]),
      key(29, [18, 16, 10]),
      key(36, [ 6,  0,  0]),
    ],
    [B.lUA]: [
      key(0,  [-16,  0,  10]),
      key(9,  [-66, -10,  22]),
      key(18, [-78, -14,  18]),
      key(27, [-62,  -8,  26]),
      key(36, [-16,  0,  10]),
    ],
    [B.lLA]: [
      key(0,  [-28, 0, 0]),
      key(18, [-52, 0, 0]),
      key(36, [-28, 0, 0]),
    ],
    [B.rUA]: [
      key(0,  [-16,  0, -10]),
      key(9,  [-62,  8, -26]),
      key(18, [-78, 14, -18]),
      key(27, [-66, 10, -22]),
      key(36, [-16,  0, -10]),
    ],
    [B.rLA]: [
      key(0,  [-28, 0, 0]),
      key(18, [-52, 0, 0]),
      key(36, [-28, 0, 0]),
    ],
  };

  const pins = [
    { limb: 'leftLeg',  start: 0, end: len, ease: 0, pos: [ 0.16, 0.06, 0.04], rot: eul(0,  8, 0), lockRot: true },
    { limb: 'rightLeg', start: 0, end: len, ease: 0, pos: [-0.16, 0.06, 0.04], rot: eul(0, -8, 0), lockRot: true },
  ];

  const holds = [sheathHold(0, len)];

  return { name: 'Squat Pin Test', fps: 30, length: len, loop: true, tracks, pins, holds };
}

// ============================================================================
// 3. Walk — 30f Athletic Shinobi Walk Cycle with Alternating Stance Foot Pins
// ============================================================================
function buildWalk() {
  const len = 30;
  const tracks = {
    [B.hips]: [
      key(0,  [4,  8, -3], 'smooth', [ 0.02, 0.87,  0.00]),
      key(7,  [5,  2,  3], 'smooth', [ 0.04, 0.90,  0.03]),
      key(15, [4, -8,  3], 'smooth', [-0.02, 0.87,  0.00]),
      key(22, [5, -2, -3], 'smooth', [-0.04, 0.90,  0.03]),
      key(30, [4,  8, -3], 'smooth', [ 0.02, 0.87,  0.00]),
    ],
    [B.spine]: [
      key(0,  [4, -6,  2]),
      key(15, [4,  6, -2]),
      key(30, [4, -6,  2]),
    ],
    [B.chest]: [
      key(0,  [4, -10,  2]),
      key(15, [4,  10, -2]),
      key(30, [4, -10,  2]),
    ],
    [B.head]: [
      key(0,  [-4,  4, 0]),
      key(15, [-4, -4, 0]),
      key(30, [-4,  4, 0]),
    ],
    [B.scarf1]: [
      key(0,  [10, -6, 0]),
      key(7,  [16,  0, 4]),
      key(15, [10,  6, 0]),
      key(22, [16,  0, -4]),
      key(30, [10, -6, 0]),
    ],
    [B.scarf2]: [
      key(0,  [ 8, -8, 0]),
      key(10, [18,  4, 5]),
      key(15, [ 8,  8, 0]),
      key(25, [18, -4, -5]),
      key(30, [ 8, -8, 0]),
    ],
    // Arms swing opposite legs
    [B.lUA]: [
      key(0,  [ 22, 0,  6]),
      key(15, [-26, 0,  6]),
      key(30, [ 22, 0,  6]),
    ],
    [B.lLA]: [
      key(0,  [-24, 0, 0]),
      key(15, [-46, 0, 0]),
      key(30, [-24, 0, 0]),
    ],
    [B.rUA]: [
      key(0,  [-26, 0, -6]),
      key(15, [ 22, 0, -6]),
      key(30, [-26, 0, -6]),
    ],
    [B.rLA]: [
      key(0,  [-46, 0, 0]),
      key(15, [-24, 0, 0]),
      key(30, [-46, 0, 0]),
    ],
    // Legs: FK swing phases (IK pins lock each foot cleanly during stance!)
    [B.lUL]: [
      key(0,  [-22, 0, 0]),
      key(7,  [  2, 0, 0]),
      key(15, [ 20, 0, 0]),
      key(22, [-34, 0, 0]),
      key(30, [-22, 0, 0]),
    ],
    [B.lLL]: [
      key(0,  [ 10, 0, 0]),
      key(7,  [ 14, 0, 0]),
      key(15, [ 28, 0, 0]),
      key(22, [ 56, 0, 0]),
      key(30, [ 10, 0, 0]),
    ],
    [B.lF]: [
      key(0,  [ 0, 0, 0]),
      key(15, [ 14, 0, 0]),
      key(22, [-8, 0, 0]),
      key(30, [ 0, 0, 0]),
    ],
    [B.rUL]: [
      key(0,  [ 20, 0, 0]),
      key(7,  [-34, 0, 0]),
      key(15, [-22, 0, 0]),
      key(22, [  2, 0, 0]),
      key(30, [ 20, 0, 0]),
    ],
    [B.rLL]: [
      key(0,  [ 28, 0, 0]),
      key(7,  [ 56, 0, 0]),
      key(15, [ 10, 0, 0]),
      key(22, [ 14, 0, 0]),
      key(30, [ 28, 0, 0]),
    ],
    [B.rF]: [
      key(0,  [ 14, 0, 0]),
      key(7,  [-8, 0, 0]),
      key(15, [ 0, 0, 0]),
      key(30, [ 14, 0, 0]),
    ],
  };

  // Alternating foot pins during mid-stance phases
  const pins = [
    { limb: 'leftLeg',  start: 2,  end: 13, ease: 2, pos: [ 0.11, 0.06, 0.02], rot: qId(), lockRot: true },
    { limb: 'rightLeg', start: 17, end: 28, ease: 2, pos: [-0.11, 0.06, 0.02], rot: qId(), lockRot: true },
  ];

  const holds = [sheathHold(0, len)];

  return { name: 'Walk', fps: 30, length: len, loop: true, tracks, pins, holds };
}

// ============================================================================
// 4. Run — 22f Iconic Shinobi Forward-Lean Sprint + Streaming Scarf Flow
// ============================================================================
function buildRun() {
  const len = 22;
  const tracks = {
    [B.hips]: [
      key(0,  [18,  10, -4], 'smooth', [ 0.00, 0.78,  0.04]),
      key(5,  [16,   0,  0], 'smooth', [ 0.00, 0.86,  0.06]),
      key(11, [18, -10,  4], 'smooth', [ 0.00, 0.78,  0.04]),
      key(16, [16,   0,  0], 'smooth', [ 0.00, 0.86,  0.06]),
      key(22, [18,  10, -4], 'smooth', [ 0.00, 0.78,  0.04]),
    ],
    [B.spine]: [
      key(0,  [18, -6, 0]),
      key(11, [18,  6, 0]),
      key(22, [18, -6, 0]),
    ],
    [B.chest]: [
      key(0,  [14, -8, 0]),
      key(11, [14,  8, 0]),
      key(22, [14, -8, 0]),
    ],
    [B.neck]: [
      key(0,  [-18, 0, 0]),
      key(22, [-18, 0, 0]),
    ],
    [B.head]: [
      key(0,  [-22,  4, 0]),
      key(11, [-22, -4, 0]),
      key(22, [-22,  4, 0]),
    ],
    // Twin scarf streaming horizontally behind in wind waves!
    [B.scarf1]: [
      key(0,  [34,  10,  6]),
      key(6,  [42,  -8, -4]),
      key(11, [34, -10, -6]),
      key(17, [42,   8,  4]),
      key(22, [34,  10,  6]),
    ],
    [B.scarf2]: [
      key(0,  [24, -14, -8]),
      key(6,  [38,  14,  8]),
      key(11, [24,  14,  8]),
      key(17, [38, -14, -8]),
      key(22, [24, -14, -8]),
    ],
    // Classic anime ninja swept-back arms
    [B.lUA]: [
      key(0,  [58,  10,  20]),
      key(11, [68,  14,  24]),
      key(22, [58,  10,  20]),
    ],
    [B.lLA]: [
      key(0,  [-14, 0, 0]),
      key(11, [-22, 0, 0]),
      key(22, [-14, 0, 0]),
    ],
    [B.rUA]: [
      key(0,  [68, -14, -24]),
      key(11, [58, -10, -20]),
      key(22, [68, -14, -24]),
    ],
    [B.rLA]: [
      key(0,  [-22, 0, 0]),
      key(11, [-14, 0, 0]),
      key(22, [-22, 0, 0]),
    ],
    // Powerful high-knee sprint stride
    [B.lUL]: [
      key(0,  [-64, 0, 0]),
      key(5,  [  6, 0, 0]),
      key(11, [ 42, 0, 0]),
      key(16, [-54, 0, 0]),
      key(22, [-64, 0, 0]),
    ],
    [B.lLL]: [
      key(0,  [ 48, 0, 0]),
      key(5,  [ 22, 0, 0]),
      key(11, [ 68, 0, 0]),
      key(16, [104, 0, 0]),
      key(22, [ 48, 0, 0]),
    ],
    [B.lF]: [
      key(0,  [-10, 0, 0]),
      key(11, [ 28, 0, 0]),
      key(22, [-10, 0, 0]),
    ],
    [B.rUL]: [
      key(0,  [ 42, 0, 0]),
      key(5,  [-54, 0, 0]),
      key(11, [-64, 0, 0]),
      key(16, [  6, 0, 0]),
      key(22, [ 42, 0, 0]),
    ],
    [B.rLL]: [
      key(0,  [ 68, 0, 0]),
      key(5,  [104, 0, 0]),
      key(11, [ 48, 0, 0]),
      key(16, [ 22, 0, 0]),
      key(22, [ 68, 0, 0]),
    ],
    [B.rF]: [
      key(0,  [ 28, 0, 0]),
      key(11, [-10, 0, 0]),
      key(22, [ 28, 0, 0]),
    ],
  };

  const pins = [];
  const holds = [sheathHold(0, len)];

  return { name: 'Run', fps: 30, length: len, loop: true, tracks, pins, holds };
}

// ============================================================================
// 5. Backflip — 40f Pinned Crouch -> Unpin 360° Airborne Tuck Flip -> Re-Pin Land!
// ============================================================================
function buildBackflip() {
  const len = 40;
  // Exact 360° backward pitch rotation via 90° milestones (negative X pitch = backward somersault)
  const tracks = {
    [B.hips]: [
      key(0,  [  4, 0, 0], 'smooth', [0, 0.88,  0.00]),
      key(8,  [ 20, 0, 0], 'in',     [0, 0.62, -0.06]), // coiled crouch
      key(11, [-16, 0, 0], 'out',   [0, 0.96, -0.04]), // explosive launch
      key(15, [-95, 0, 0], 'linear',[0, 1.48, -0.02]), // quarter backflip
      key(19, [-180, 0, 0],'linear',[0, 1.64,  0.00]), // apex inverted!
      key(23, [-265, 0, 0],'linear',[0, 1.44,  0.02]), // three-quarter flip
      key(27, [-345, 0, 0],'in',    [0, 1.00,  0.03]), // opening out for landing
      key(31, [ 18, 0, 0], 'out',   [0, 0.64,  0.02]), // absorbing ninja crouch landing!
      key(40, [  4, 0, 0], 'smooth',[0, 0.88,  0.00]),
    ],
    [B.spine]: [
      key(0,  [  4, 0, 0]),
      key(8,  [ 20, 0, 0]),
      key(12, [-18, 0, 0]),
      key(19, [ 28, 0, 0]), // tight mid-air tuck
      key(27, [-6,  0, 0]),
      key(31, [ 22, 0, 0]),
      key(40, [  4, 0, 0]),
    ],
    [B.chest]: [
      key(0,  [  4, 0, 0]),
      key(8,  [ 14, 0, 0]),
      key(12, [-16, 0, 0]),
      key(19, [ 24, 0, 0]),
      key(27, [-4,  0, 0]),
      key(31, [ 16, 0, 0]),
      key(40, [  4, 0, 0]),
    ],
    [B.head]: [
      key(0,  [ -4, 0, 0]),
      key(8,  [-16, 0, 0]),
      key(12, [-24, 0, 0]),
      key(19, [ 20, 0, 0]),
      key(27, [-14, 0, 0]),
      key(31, [-18, 0, 0]),
      key(40, [ -4, 0, 0]),
    ],
    [B.scarf1]: [
      key(0,  [ 6, 0, 0]),
      key(8,  [18, 0, 0]),
      key(14, [48, 0, 0]),
      key(20, [68, 0, 0]),
      key(27, [44, 0, 0]),
      key(33, [26, 0, 0]),
      key(40, [ 6, 0, 0]),
    ],
    [B.scarf2]: [
      key(0,  [ 6, 0, 0]),
      key(10, [22, 0, 0]),
      key(16, [54, 0, 0]),
      key(22, [74, 0, 0]),
      key(29, [48, 0, 0]),
      key(35, [20, 0, 0]),
      key(40, [ 6, 0, 0]),
    ],
    [B.lUA]: [
      key(0,  [-16, 0,  10]),
      key(8,  [ 48, 0,  18]),  // swing arms back for jump load
      key(12, [-155, 0, 14]),  // explosive upward throw!
      key(19, [-88, -16, 20]), // tuck knees
      key(27, [-45, 0,  34]),  // spot landing
      key(31, [-58, 0,  28]),  // superhero landing balance
      key(40, [-16, 0,  10]),
    ],
    [B.lLA]: [
      key(0,  [-28, 0, 0]),
      key(8,  [-22, 0, 0]),
      key(12, [-18, 0, 0]),
      key(19, [-95, 0, 0]),
      key(27, [-32, 0, 0]),
      key(31, [-48, 0, 0]),
      key(40, [-28, 0, 0]),
    ],
    [B.rUA]: [
      key(0,  [-16, 0, -10]),
      key(8,  [ 48, 0, -18]),
      key(12, [-155, 0,-14]),
      key(19, [-88, 16,-20]),
      key(27, [-45, 0, -34]),
      key(31, [-58, 0, -28]),
      key(40, [-16, 0, -10]),
    ],
    [B.rLA]: [
      key(0,  [-28, 0, 0]),
      key(8,  [-22, 0, 0]),
      key(12, [-18, 0, 0]),
      key(19, [-95, 0, 0]),
      key(27, [-32, 0, 0]),
      key(31, [-48, 0, 0]),
      key(40, [-28, 0, 0]),
    ],
    // Legs tuck tightly in mid-air then extend for landing
    [B.lUL]: [
      key(0,  [  0, 0, 0]),
      key(11, [ 14, 0, 0]),
      key(19, [-98, 0, 6]),
      key(27, [-26, 0, 4]),
      key(31, [-48, 0, 4]),
      key(40, [  0, 0, 0]),
    ],
    [B.lLL]: [
      key(0,  [  4, 0, 0]),
      key(11, [  8, 0, 0]),
      key(19, [122, 0, 0]),
      key(27, [ 28, 0, 0]),
      key(31, [ 72, 0, 0]),
      key(40, [  4, 0, 0]),
    ],
    [B.rUL]: [
      key(0,  [  0, 0, 0]),
      key(11, [ 14, 0, 0]),
      key(19, [-98, 0,-6]),
      key(27, [-26, 0,-4]),
      key(31, [-48, 0,-4]),
      key(40, [  0, 0, 0]),
    ],
    [B.rLL]: [
      key(0,  [  4, 0, 0]),
      key(11, [  8, 0, 0]),
      key(19, [122, 0, 0]),
      key(27, [ 28, 0, 0]),
      key(31, [ 72, 0, 0]),
      key(40, [  4, 0, 0]),
    ],
  };

  // Planted crouch takeoff [0, 10] -> airborne unpinned [10, 29] -> planted superhero landing [29, 40]!
  const pins = [
    { limb: 'leftLeg',  start: 0,  end: 10, ease: 2, pos: [ 0.13, 0.06, 0.02], rot: qId(), lockRot: true },
    { limb: 'rightLeg', start: 0,  end: 10, ease: 2, pos: [-0.13, 0.06, 0.02], rot: qId(), lockRot: true },
    { limb: 'leftLeg',  start: 29, end: len, ease: 2, pos: [ 0.14, 0.06, 0.04], rot: eul(0,  8, 0), lockRot: true },
    { limb: 'rightLeg', start: 29, end: len, ease: 2, pos: [-0.14, 0.06, 0.04], rot: eul(0, -8, 0), lockRot: true },
  ];

  const holds = [sheathHold(0, len)];

  return { name: 'Backflip', fps: 30, length: len, loop: true, tracks, pins, holds };
}

// ============================================================================
// 6. Idle — 48f Living Breathing Ready Stance, Weight Shift & Scarf Breeze
// ============================================================================
function buildIdle() {
  const len = 48;
  const tracks = {
    [B.hips]: [
      key(0,  [3, -12,  0], 'smooth', [-0.015, 0.87, 0.00]),
      key(12, [4, -10,  2], 'smooth', [ 0.012, 0.86, 0.005]),
      key(24, [3, -14,  1], 'smooth', [ 0.022, 0.875, 0.00]),
      key(36, [4, -11, -1], 'smooth', [-0.005, 0.86, -0.005]),
      key(48, [3, -12,  0], 'smooth', [-0.015, 0.87, 0.00]),
    ],
    [B.spine]: [
      key(0,  [ 2,  4, 0]),
      key(12, [ 5,  2, -1]),
      key(24, [ 1,  6, 0]),
      key(36, [ 5,  3, 1]),
      key(48, [ 2,  4, 0]),
    ],
    [B.chest]: [
      key(0,  [ 2,  6, 0]),
      key(12, [-1,  8, -1]),
      key(24, [ 3,  4, 0]),
      key(36, [-1,  7, 1]),
      key(48, [ 2,  6, 0]),
    ],
    [B.head]: [
      key(0,  [-2,  8,  0]),
      key(16, [-3,  18, 3]),
      key(32, [-1, -8, -3]),
      key(48, [-2,  8,  0]),
    ],
    // Gentle breeze ripple through twin crimson scarf tails
    [B.scarf1]: [
      key(0,  [ 6,  8,  4]),
      key(12, [12, 16,  8]),
      key(24, [ 8,  4,  2]),
      key(36, [14, -8, -4]),
      key(48, [ 6,  8,  4]),
    ],
    [B.scarf2]: [
      key(0,  [ 8,  10,  4]),
      key(16, [16,  20, 10]),
      key(30, [10,  -6, -4]),
      key(42, [14, -12, -6]),
      key(48, [ 8,  10,  4]),
    ],
    [B.lUA]: [
      key(0,  [-24, -8,  12]),
      key(24, [-28, -4,  15]),
      key(48, [-24, -8,  12]),
    ],
    [B.lLA]: [
      key(0,  [-48, 0, 0]),
      key(24, [-54, 0, 0]),
      key(48, [-48, 0, 0]),
    ],
    // Right hand holds katana calmly lowered at her side
    [B.rUA]: [
      key(0,  [-12,  6, -16]),
      key(24, [-16,  4, -20]),
      key(48, [-12,  6, -16]),
    ],
    [B.rLA]: [
      key(0,  [-28, 0, 0]),
      key(24, [-34, 0, 0]),
      key(48, [-28, 0, 0]),
    ],
    [B.rH]: [
      key(0,  [18, 0, -6]),
      key(24, [22, 0, -8]),
      key(48, [18, 0, -6]),
    ],
  };

  const pins = [
    { limb: 'leftLeg',  start: 0, end: len, ease: 0, pos: [ 0.14, 0.06,  0.06], rot: eul(0,  10, 0), lockRot: true },
    { limb: 'rightLeg', start: 0, end: len, ease: 0, pos: [-0.14, 0.06, -0.05], rot: eul(0, -16, 0), lockRot: true },
  ];

  const holds = [
    { start: 0, end: len, boneIdx: B.rH, bone: 'rightHand', offsetP: RHAND_GRIP_P, offsetQ: eul(58, -8, -6), visible: true },
  ];

  return { name: 'Idle', fps: 30, length: len, loop: true, tracks, pins, holds };
}

// ============================================================================
// 7. Count to 5 — 45f Expressive Rhythmic 1-2-3-4-5 Counting Gestures
// ============================================================================
function buildCountTo5() {
  const len = 45;
  const tracks = {
    [B.hips]: [
      key(0,  [2,  4,  0], 'smooth', [ 0.01, 0.89, 0]),
      key(14, [2,  8, -2], 'smooth', [ 0.03, 0.885, 0]),
      key(28, [2,  2,  2], 'smooth', [-0.02, 0.885, 0]),
      key(45, [2,  4,  0], 'smooth', [ 0.01, 0.89, 0]),
    ],
    [B.spine]: [
      key(0,  [2, 0, 0]),
      key(22, [4, -4, 2]),
      key(45, [2, 0, 0]),
    ],
    [B.head]: [
      key(0,  [ 0,  0,  0]),
      key(6,  [ 5, -6,  4]),   // 1
      key(13, [-2, -4, -3]),   // 2
      key(20, [ 5,  0,  4]),   // 3
      key(27, [-2,  5, -4]),   // 4
      key(34, [ 6,  2,  5]),   // 5!
      key(45, [ 0,  0,  0]),
    ],
    [B.scarf1]: [
      key(0,  [ 6,  4, 0]),
      key(20, [10, -8, 3]),
      key(34, [14, 10,-3]),
      key(45, [ 6,  4, 0]),
    ],
    [B.scarf2]: [
      key(0,  [ 6,  6, 0]),
      key(24, [12,-10, 4]),
      key(45, [ 6,  6, 0]),
    ],
    // Left hand rests confidently on obi/hip
    [B.lUA]: [
      key(0,  [-12, -14, 34]),
      key(22, [-14, -18, 38]),
      key(45, [-12, -14, 34]),
    ],
    [B.lLA]: [
      key(0,  [-82, 0, 0]),
      key(45, [-82, 0, 0]),
    ],
    // Right arm punctuates 5 crisp counting beats!
    [B.rUA]: [
      key(0,  [-18,  0, -10]),
      key(6,  [-68,  14, -14], 'out'), // 1
      key(10, [-60,  10, -16], 'in'),
      key(13, [-74,  8,  -18], 'out'), // 2
      key(17, [-64,  4,  -18], 'in'),
      key(20, [-80,  0,  -22], 'out'), // 3
      key(24, [-70, -6,  -22], 'in'),
      key(27, [-86, -12, -26], 'out'), // 4
      key(31, [-74, -16, -24], 'in'),
      key(34, [-96, -20, -32], 'out'), // 5!
      key(45, [-18,  0,  -10], 'smooth'),
    ],
    [B.rLA]: [
      key(0,  [-30, 0, 0]),
      key(6,  [-92, 0, 0], 'out'),
      key(13, [-84, 0, 0], 'out'),
      key(20, [-78, 0, 0], 'out'),
      key(27, [-72, 0, 0], 'out'),
      key(34, [-58, 0, 0], 'out'),
      key(45, [-30, 0, 0]),
    ],
    [B.rH]: [
      key(0,  [  0,  0,  0]),
      key(6,  [-18,  0,  10]),
      key(13, [ 12,  0, -10]),
      key(20, [-20,  0,  12]),
      key(27, [ 14,  0, -12]),
      key(34, [-24, 14,  18]),
      key(45, [  0,  0,  0]),
    ],
  };

  const pins = [
    { limb: 'leftLeg',  start: 0, end: len, ease: 0, pos: [ 0.12, 0.06,  0.02], rot: eul(0,  6, 0), lockRot: true },
    { limb: 'rightLeg', start: 0, end: len, ease: 0, pos: [-0.12, 0.06, -0.02], rot: eul(0, -8, 0), lockRot: true },
  ];

  const holds = [sheathHold(0, len)];

  return { name: 'Count to 5', fps: 30, length: len, loop: true, tracks, pins, holds };
}

// ============================================================================
// 8. Greeting — 40f Graceful Shinobi Bow + Cheerful Overhead Hand Wave
// ============================================================================
function buildGreeting() {
  const len = 40;
  const tracks = {
    [B.hips]: [
      key(0,  [ 2, 0,  0], 'smooth', [0, 0.90, 0.00]),
      key(10, [14, 0,  0], 'smooth', [0, 0.86, -0.03]), // bow
      key(18, [ 0, 4, -2], 'smooth', [0, 0.90, 0.00]),  // rise
      key(28, [-2, 6, -4], 'smooth', [0.02, 0.90, 0.01]), // cheerful wave lean
      key(40, [ 2, 0,  0], 'smooth', [0, 0.90, 0.00]),
    ],
    [B.spine]: [
      key(0,  [ 2, 0, 0]),
      key(10, [26, 0, 0]),
      key(18, [ 0, 0, 0]),
      key(28, [-4, -4, 4]),
      key(40, [ 2, 0, 0]),
    ],
    [B.chest]: [
      key(0,  [ 2, 0, 0]),
      key(10, [20, 0, 0]),
      key(18, [ 0, 0, 0]),
      key(28, [-4, -4, 4]),
      key(40, [ 2, 0, 0]),
    ],
    [B.neck]: [
      key(0,  [ 0, 0, 0]),
      key(10, [12, 0, 0]),
      key(20, [ 0, 0, -4]),
      key(28, [-4, -4, -8]),
      key(40, [ 0, 0, 0]),
    ],
    [B.head]: [
      key(0,  [ 0, 0,  0]),
      key(10, [16, 0,  0]),
      key(20, [-4, -6, -8]),
      key(28, [-6, -8, -10]),
      key(40, [ 0, 0,  0]),
    ],
    [B.scarf1]: [
      key(0,  [ 6,  0,  0]),
      key(10, [-20, 0,  0]), // scarf drapes softly during bow
      key(20, [14,  8,  6]),
      key(28, [12, -8, -6]),
      key(40, [ 6,  0,  0]),
    ],
    [B.scarf2]: [
      key(0,  [ 6,  0,  0]),
      key(12, [-14, 0,  0]),
      key(22, [18, 12,  8]),
      key(30, [14,-10, -6]),
      key(40, [ 6,  0,  0]),
    ],
    // Left arm polite shinobi salute during bow, then relaxed
    [B.lUA]: [
      key(0,  [-12,  0,  8]),
      key(10, [-46, -24, 14]),
      key(20, [-14,  0, 14]),
      key(40, [-12,  0,  8]),
    ],
    [B.lLA]: [
      key(0,  [-22, 0, 0]),
      key(10, [-94, 0, 0]),
      key(20, [-30, 0, 0]),
      key(40, [-22, 0, 0]),
    ],
    // Right arm: shinobi fist-palm chest bow -> lively overhead wave!
    [B.rUA]: [
      key(0,  [-12,  0,  -8]),
      key(10, [-46, 24, -14]),
      key(18, [-132, 0, -48], 'out'),
      key(23, [-138, 0, -28], 'smooth'), // wave in
      key(28, [-134, 0, -56], 'smooth'), // wave out
      key(33, [-136, 0, -30], 'smooth'), // wave in
      key(40, [-12,  0,  -8], 'smooth'),
    ],
    [B.rLA]: [
      key(0,  [-22, 0, 0]),
      key(10, [-94, 0, 0]),
      key(18, [-38, 0, 0]),
      key(23, [-64, 0, 0]),
      key(28, [-30, 0, 0]),
      key(33, [-60, 0, 0]),
      key(40, [-22, 0, 0]),
    ],
    [B.rH]: [
      key(0,  [0, 0,  0]),
      key(18, [0, 0, -18]),
      key(23, [0, 0,  18]),
      key(28, [0, 0, -20]),
      key(33, [0, 0,  16]),
      key(40, [0, 0,  0]),
    ],
  };

  const pins = [
    { limb: 'leftLeg',  start: 0, end: len, ease: 0, pos: [ 0.105, 0.06, 0.0], rot: eul(0,  4, 0), lockRot: true },
    { limb: 'rightLeg', start: 0, end: len, ease: 0, pos: [-0.105, 0.06, 0.0], rot: eul(0, -4, 0), lockRot: true },
  ];

  const holds = [sheathHold(0, len)];

  return { name: 'Greeting', fps: 30, length: len, loop: true, tracks, pins, holds };
}

// ============================================================================
// Preset Factory
// ============================================================================

export function createPresetClip(rig, name) {
  void rig;
  switch (name) {
    case 'Slash':          return buildSlash();
    case 'Squat Pin Test': return buildSquatPinTest();
    case 'Walk':           return buildWalk();
    case 'Run':            return buildRun();
    case 'Backflip':       return buildBackflip();
    case 'Idle':           return buildIdle();
    case 'Count to 5':     return buildCountTo5();
    case 'Greeting':       return buildGreeting();
    default:               return buildSlash();
  }
}
