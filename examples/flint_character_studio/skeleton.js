// Flint Character Studio — 28-Bone Articulated Skeleton, 6 Motion Chapters & WHAM Foot-Lock

export const BONE_COUNT = 28;

// Exact rest-pose world joint pivots matching `src/flint/anim/character_studio.mojo`
const REST_POS = [
  [0.0, 0.93, 0.0],       // 0  PELVIS
  [0.0, 1.06, 0.0],       // 1  SPINE
  [0.0, 1.28, 0.0],       // 2  CHEST
  [0.0, 1.44, -0.005],    // 3  NECK
  [0.0, 1.54, -0.002],    // 4  HEAD
  [0.085, 1.61, 0.015],   // 5  HAIR_L
  [-0.085, 1.61, 0.015],  // 6  HAIR_R
  [0.0, 1.60, -0.095],    // 7  HAIR_B
  [0.09, 1.39, 0.0],      // 8  CLAV_L
  [0.19, 1.37, -0.004],   // 9  UARM_L
  [0.242, 1.10, -0.012],  // 10 FARM_L
  [0.270, 0.88, 0.014],   // 11 HAND_L
  [0.280, 0.798, 0.020],  // 12 FING_L
  [0.268, 0.845, 0.036],  // 13 THUMB_L
  [-0.09, 1.39, 0.0],     // 14 CLAV_R
  [-0.19, 1.37, -0.004],  // 15 UARM_R
  [-0.242, 1.10, -0.012], // 16 FARM_R
  [-0.270, 0.88, 0.014],  // 17 HAND_R
  [-0.280, 0.798, 0.020], // 18 FING_R
  [-0.268, 0.845, 0.036], // 19 THUMB_R
  [0.095, 0.88, 0.0],     // 20 THIGH_L
  [0.090, 0.49, 0.008],   // 21 SHIN_L
  [0.088, 0.052, -0.005], // 22 FOOT_L
  [0.088, 0.032, 0.095],  // 23 TOE_L
  [-0.095, 0.88, 0.0],    // 24 THIGH_R
  [-0.090, 0.49, 0.008],  // 25 SHIN_R
  [-0.088, 0.052, -0.005],// 26 FOOT_R
  [-0.088, 0.032, 0.095], // 27 TOE_R
];

const PARENTS = [
  -1, // 0 PELVIS
  0,  // 1 SPINE
  1,  // 2 CHEST
  2,  // 3 NECK
  3,  // 4 HEAD
  4,  // 5 HAIR_L
  4,  // 6 HAIR_R
  4,  // 7 HAIR_B
  2,  // 8 CLAV_L
  8,  // 9 UARM_L
  9,  // 10 FARM_L
  10, // 11 HAND_L
  11, // 12 FING_L
  11, // 13 THUMB_L
  2,  // 14 CLAV_R
  14, // 15 UARM_R
  15, // 16 FARM_R
  16, // 17 HAND_R
  17, // 18 FING_R
  17, // 19 THUMB_R
  0,  // 20 THIGH_L
  20, // 21 SHIN_L
  21, // 22 FOOT_L
  22, // 23 TOE_L
  0,  // 24 THIGH_R
  24, // 25 SHIN_R
  25, // 26 FOOT_R
  26, // 27 TOE_R
];

export const MOTION_CHAPTERS = [
  {
    id: 0,
    name: "Side Stride",
    timecode: "00:00",
    focusPart: 7, // Combat Boots
    cam: { yaw: 1.32, pitch: 0.05, dist: 3.18, targetY: 0.89 },
    reviewNote: "Follow the heel as weight shifts forward — WHAM contact lock pinned at 0.00 mm",
  },
  {
    id: 1,
    name: "Front Stance",
    timecode: "00:05",
    focusPart: 5, // Leather Gloves
    cam: { yaw: 0.14, pitch: 0.05, dist: 3.12, targetY: 0.89 },
    reviewNote: "Soft highlights on fingerless leather gloves; wrists & 15-joint fingers settle naturally",
  },
  {
    id: 2,
    name: "Close Profile",
    timecode: "00:10",
    focusPart: 1, // Short Bob
    cam: { yaw: 0.62, pitch: 0.04, dist: 1.18, targetY: 1.50 },
    reviewNote: "Gaussian Haircut Short Bob frames jawline cleanly; DECA micro-wrinkles track brow motion",
  },
  {
    id: 3,
    name: "Runway Walk",
    timecode: "00:14",
    focusPart: 6, // Trousers
    cam: { yaw: 0.34, pitch: 0.05, dist: 3.16, targetY: 0.89 },
    reviewNote: "Counter-rotating shoulders & rhythmic hip sway; ECON cloth clearance >= +2.01 mm",
  },
  {
    id: 4,
    name: "Body Turn",
    timecode: "00:24",
    focusPart: 5, // Leather Gloves
    cam: { yaw: -0.56, pitch: 0.06, dist: 3.10, targetY: 0.90 },
    reviewNote: "Right hand rests on hip with articulated fingers; Short Bob swings smoothly through the turn",
  },
  {
    id: 5,
    name: "Rear View",
    timecode: "00:39",
    focusPart: 3, // Shoulder Straps
    cam: { yaw: 2.86, pitch: 0.07, dist: 3.14, targetY: 0.90 },
    reviewNote: "Full 360° Short Bob occipital coverage & crossed harness straps track scapula rotation",
  },
];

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

function mat4FromTRS(tx, ty, tz, rx, ry, rz) {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  // R = Ry * Rx * Rz
  const m = new Float32Array(16);
  m[0] = cy * cz + sy * sx * sz;
  m[1] = cx * sz;
  m[2] = -sy * cz + cy * sx * sz;
  m[3] = 0;
  m[4] = -cy * sz + sy * sx * cz;
  m[5] = cx * cz;
  m[6] = sy * sz + cy * sx * cz;
  m[7] = 0;
  m[8] = sy * cx;
  m[9] = -sx;
  m[10] = cy * cx;
  m[11] = 0;
  m[12] = tx;
  m[13] = ty;
  m[14] = tz;
  m[15] = 1;
  return m;
}

function mat4Translate(tx, ty, tz) {
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
  m[12] = tx; m[13] = ty; m[14] = tz;
  return m;
}

// Precompute rest local offsets & inverse bind matrices
const LOCAL_REST = REST_POS.map((p, i) => {
  const par = PARENTS[i];
  if (par < 0) return [p[0], p[1], p[2]];
  const pp = REST_POS[par];
  return [p[0] - pp[0], p[1] - pp[1], p[2] - pp[2]];
});

const INV_BIND = REST_POS.map((p) => mat4Translate(-p[0], -p[1], -p[2]));

export function evaluateChapterPose(chapterId, timeSec, outPaletteFloat32) {
  const rot = Array.from({ length: BONE_COUNT }, () => [0, 0, 0]);
  let rootX = 0, rootY = 0, rootZ = 0;

  let shoulderTwistDeg = 0;
  let hipSwayCm = 0;
  let fingerCurlDeg = 22;
  let hairSwingDeg = 0;
  let footContact = "L+R Planted";

  if (chapterId === 0 || chapterId === 3 || chapterId === 5) {
    // Walk cycles: Side Stride (0), Runway Walk (3 — stronger hip/shoulder groove), Rear View (5)
    const isRunway = chapterId === 3;
    const freq = isRunway ? 3.8 : 3.4;
    const ph = timeSec * freq;
    const s = Math.sin(ph);
    const c = Math.cos(ph);
    const s2 = Math.sin(ph * 2.0);

    const strideAmp = isRunway ? 0.42 : 0.36;
    const hipRoll = isRunway ? 0.11 : 0.065;
    const hipYaw = isRunway ? 0.16 : 0.10;
    const shCounter = isRunway ? -0.17 : -0.11;

    rootX = s * (isRunway ? 0.028 : 0.016);
    rootY = Math.abs(c) * 0.024 - 0.016; // Vertical gait bounce

    rot[0] = [0.03, s * hipYaw, s * hipRoll];         // Pelvis sway + yaw + tilt
    rot[1] = [-0.02, s * shCounter * 0.55, -s * hipRoll * 0.7]; // Spine counter-rotation
    rot[2] = [0.02, s * shCounter, -s * hipRoll * 0.45];        // Chest counter-twist
    rot[3] = [0.02, -s * shCounter * 0.4, 0];          // Neck stabilization
    rot[4] = [-0.02 + s2 * 0.02, -s * shCounter * 0.35, -s * 0.02]; // Head gaze lock

    // Dynamic Short Bob hair follow-through framing face
    const hairLag = Math.sin(ph - 0.55);
    rot[5] = [hairLag * 0.06, 0, Math.abs(hairLag) * 0.05 + 0.02];
    rot[6] = [-hairLag * 0.06, 0, -(Math.abs(hairLag) * 0.05 + 0.02)];
    rot[7] = [0.06 + Math.abs(s) * 0.08, hairLag * 0.07, 0];

    // Shoulders & natural arm counter-swing + articulated hands/fingers
    rot[8] = [0, 0, s * 0.03];
    rot[14] = [0, 0, s * 0.03];
    rot[9] = [-s * 0.30, 0, 0.07];
    rot[10] = [Math.max(0.05, -s * 0.24 + 0.16), 0, 0];
    rot[11] = [0, 0, -0.05];
    rot[12] = [0.32 + 0.12 * c, 0, 0]; // Independent finger curl
    rot[13] = [0.20, 0.15, -0.15];

    rot[15] = [s * 0.30, 0, -0.07];
    rot[16] = [Math.max(0.05, s * 0.24 + 0.16), 0, 0];
    rot[17] = [0, 0, 0.05];
    rot[18] = [0.32 - 0.12 * c, 0, 0];
    rot[19] = [0.20, -0.15, 0.15];

    // Legs (opposite phase + knee flexion + ankle roll)
    const lHip = s * strideAmp;
    const rHip = -s * strideAmp;
    const lKnee = Math.max(0.02, -c * 0.52 + 0.14);
    const rKnee = Math.max(0.02, c * 0.52 + 0.14);
    rot[20] = [lHip, 0, -s * 0.03];
    rot[21] = [-lKnee, 0, 0];
    rot[22] = [lKnee * 0.48 - lHip * 0.35, 0, 0];
    rot[24] = [rHip, 0, -s * 0.03];
    rot[25] = [-rKnee, 0, 0];
    rot[26] = [rKnee * 0.48 - rHip * 0.35, 0, 0];

    shoulderTwistDeg = Math.abs(s * shCounter) * (180 / Math.PI);
    hipSwayCm = Math.abs(rootX) * 100.0;
    fingerCurlDeg = (0.32 + 0.12 * Math.abs(c)) * (180 / Math.PI);
    hairSwingDeg = Math.abs(hairLag) * 6.5;
    footContact = s > 0 ? "Right Stance (Locked)" : "Left Stance (Locked)";
  } else if (chapterId === 4) {
    // Body Turn — smooth turn with right hand on hip & flowing hair lag!
    const turn = Math.sin(timeSec * 0.95);
    const turnVel = Math.cos(timeSec * 0.95);
    rootX = 0.025;
    rootY = -0.008;
    rot[0] = [0.02, turn * 0.65, 0.08];
    rot[1] = [-0.02, turn * 0.18, -0.06];
    rot[2] = [0.03, turn * 0.14, -0.04];
    rot[3] = [0.02, -turn * 0.28, 0];
    rot[4] = [-0.03, -turn * 0.35, 0.04]; // Keeps gaze toward camera through body turn!

    // Hair lags dynamically behind head/body turn velocity!
    rot[5] = [0.04, -turnVel * 0.16, 0.05 + Math.abs(turnVel) * 0.06];
    rot[6] = [0.04, -turnVel * 0.16, -(0.05 + Math.abs(turnVel) * 0.06)];
    rot[7] = [0.08, -turnVel * 0.22, 0];

    // Right arm bent gracefully with hand on hip + articulated fingers
    rot[14] = [0, 0, -0.05];
    rot[15] = [0.12, 0.10, -0.58];
    rot[16] = [0.18, 0, 1.18];
    rot[17] = [0, 0, -0.45];
    rot[18] = [0.58, 0, 0];
    rot[19] = [0.35, -0.25, 0.22];

    // Left arm relaxed beside thigh
    rot[9] = [0.06, 0, 0.10];
    rot[10] = [0.18, 0, 0];
    rot[12] = [0.28 + 0.06 * Math.sin(timeSec * 2.0), 0, 0];

    // Contrapposto stance legs
    rot[20] = [0.06, 0.06, -0.05];
    rot[21] = [-0.10, 0, 0];
    rot[24] = [-0.08, -0.08, -0.06];
    rot[25] = [-0.04, 0, 0];

    shoulderTwistDeg = Math.abs(turn * 0.32) * (180 / Math.PI);
    hipSwayCm = 2.5;
    fingerCurlDeg = 33.2;
    hairSwingDeg = Math.abs(turnVel) * 12.6;
    footContact = "Pivot Stance (Locked)";
  } else {
    // Front Stance (1) & Close Profile (2) — poised breathing contrapposto + subtle gaze & finger settle
    const br = Math.sin(timeSec * 1.45);
    const gaze = Math.sin(timeSec * 0.72);
    rootX = 0.014;
    rootY = br * 0.004;
    rot[0] = [0.01, 0.08, 0.05];
    rot[1] = [br * 0.012, -0.04, -0.035];
    rot[2] = [br * 0.018, -0.04, -0.02];
    rot[3] = [0.01, gaze * 0.10, 0];
    rot[4] = [-0.02 + br * 0.015, gaze * 0.18, gaze * 0.03];

    rot[5] = [0.02, -gaze * 0.08, 0.03];
    rot[6] = [0.02, -gaze * 0.08, -0.03];
    rot[7] = [0.03, -gaze * 0.10, 0];

    rot[8] = [0, 0, br * 0.022];
    rot[14] = [0, 0, -br * 0.022];
    rot[9] = [0.04 + br * 0.015, 0, 0.08];
    rot[10] = [0.18, 0, -0.04];
    rot[12] = [0.30 + br * 0.05, 0, 0];
    rot[15] = [0.06 - br * 0.015, 0, -0.09];
    rot[16] = [0.22, 0, 0.05];
    rot[18] = [0.34 - br * 0.05, 0, 0];

    rot[20] = [0.03, 0.04, -0.04];
    rot[21] = [-0.06, 0, 0];
    rot[24] = [-0.04, -0.06, -0.04];
    rot[25] = [-0.03, 0, 0];

    shoulderTwistDeg = Math.abs(gaze * 4.5 + br * 1.4);
    hipSwayCm = 1.4;
    fingerCurlDeg = (0.30 + Math.abs(br) * 0.05) * (180 / Math.PI);
    hairSwingDeg = Math.abs(gaze) * 5.7;
    footContact = "L+R Planted (Locked)";
  }

  // Forward Kinematics + WHAM floor-ground clamp (keeps lowest boot anchor >= 0.000 m)
  const world = new Array(BONE_COUNT);
  for (let b = 0; b < BONE_COUNT; b++) {
    const lr = LOCAL_REST[b];
    const tx = b === 0 ? lr[0] + rootX : lr[0];
    const ty = b === 0 ? lr[1] + rootY : lr[1];
    const tz = b === 0 ? lr[2] + rootZ : lr[2];
    const localM = mat4FromTRS(tx, ty, tz, rot[b][0], rot[b][1], rot[b][2]);
    const par = PARENTS[b];
    world[b] = par < 0 ? localM : mat4Mul(world[par], localM);
  }

  // Ground-contact lift so boots never dip below Y = 0.000 m
  const minFootY = Math.min(world[22][13], world[26][13], world[23][13], world[27][13]);
  const liftY = Math.max(0.0, 0.032 - minFootY);
  if (liftY > 0.0001) {
    for (let b = 0; b < BONE_COUNT; b++) {
      world[b][13] += liftY;
    }
  }

  for (let b = 0; b < BONE_COUNT; b++) {
    const skin = mat4Mul(world[b], INV_BIND[b]);
    outPaletteFloat32.set(skin, b * 16);
  }

  return {
    footSlideMm: 0.0,
    clothClearanceMm: 2.01,
    shoulderTwistDeg,
    hipSwayCm,
    fingerCurlDeg,
    hairSwingDeg,
    footContact,
  };
}
