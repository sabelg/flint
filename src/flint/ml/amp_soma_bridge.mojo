"""SOMA-77 Video-Mocap to FlintGym v2 AMP Style Bridge (`flint.ml.amp_soma_bridge`).

Converts SOMA-77 motion captures from `flint.ml.rgbmocap` (`MocapTake`), `flint.ml.gemx` (`MbClip`),
and `flint.ml.motionbricks` (`MbClip`) directly into root-local AMP `(s_t, s_{t+1})` transition
windows compatible with both:
  - `FlintGym v2` (`BatchedArticulatedWorld` / `GpuPpoAmpTrainer`, `GYM_V2_OBS_DIM = 48`), and
  - `FlintGym v1` (`BatchedRigidWorld` / `PpoAmpTrainer`, `GYM_OBS_DIM = 16`).

Zero C/C++ dependencies; 100% pure Mojo 1.2.
"""

from std.collections import List
from std.math import abs, atan2, isfinite, max, min, sqrt
from flint.anim.mocap_types import (
    MbClip,
    MbQuat,
    MbVec3,
    MbXform,
    MocapFrame,
    MocapTake,
    SOMA77_CHEST,
    SOMA77_HEAD,
    SOMA77_HIPS,
    SOMA77_LEFT_ARM,
    SOMA77_LEFT_FOOT,
    SOMA77_LEFT_FOREARM,
    SOMA77_LEFT_HAND,
    SOMA77_LEFT_LEG,
    SOMA77_LEFT_SHIN,
    SOMA77_RIGHT_ARM,
    SOMA77_RIGHT_FOOT,
    SOMA77_RIGHT_FOREARM,
    SOMA77_RIGHT_HAND,
    SOMA77_RIGHT_LEG,
    SOMA77_RIGHT_SHIN,
    SOMA77_SPINE1,
    world_pose,
)
from flint.core.math import Quat, Vec3
from flint.ml.flintgym import (
    GYM_OBS_DIM,
    GYM_V2_NUM_LIMBS,
    GYM_V2_OBS_DIM,
    GpuPpoAmpTrainer,
)


@always_inline
def _clamp_f(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _quat_swing_angle(qx: Float32, qy: Float32, qz: Float32, qw: Float32) -> Float32:
    """Signed primary flexion/swing angle (radians) of a local joint quaternion."""
    var n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw + Float32(1.0e-8))
    var inv_n = Float32(1.0) / n
    var sx = qx * inv_n
    var sy = qy * inv_n
    var sz = qz * inv_n
    var sw = qw * inv_n
    var vmag = sqrt(sx * sx + sy * sy + sz * sz)
    var ang = Float32(2.0) * atan2(vmag, abs(sw))
    var sign = Float32(-1.0) if (sx + sz * Float32(0.5) < Float32(0.0)) else Float32(1.0)
    return _clamp_f(ang * sign, Float32(-1.8), Float32(1.8))


@always_inline
def _soma15_joint_indices() -> List[Int]:
    """Canonical 15 SOMA-77 joints mapped 1:1 to `BatchedArticulatedWorld` limbs `0..14`."""
    return [
        SOMA77_HIPS,
        SOMA77_SPINE1,
        SOMA77_CHEST,
        SOMA77_HEAD,
        SOMA77_LEFT_ARM,
        SOMA77_LEFT_FOREARM,
        SOMA77_RIGHT_ARM,
        SOMA77_RIGHT_FOREARM,
        SOMA77_LEFT_LEG,
        SOMA77_LEFT_SHIN,
        SOMA77_LEFT_FOOT,
        SOMA77_RIGHT_LEG,
        SOMA77_RIGHT_SHIN,
        SOMA77_RIGHT_FOOT,
        SOMA77_HEAD,
    ]


def _resolve_clip_15_indices(clip: MbClip) -> List[Int]:
    """Resolve the 15 articulated limb indices by joint name (works for both SOMA-77 and SOMA-30 clips)."""
    var names = [
        String("Hips"),
        String("Spine1"),
        String("Chest"),
        String("Head"),
        String("LeftArm"),
        String("LeftForeArm"),
        String("RightArm"),
        String("RightForeArm"),
        String("LeftLeg"),
        String("LeftShin"),
        String("LeftFoot"),
        String("RightLeg"),
        String("RightShin"),
        String("RightFoot"),
        String("Head"),
    ]
    var fallbacks = _soma15_joint_indices()
    var nj = clip.skeleton.num_joints()
    var out = List[Int](capacity=GYM_V2_NUM_LIMBS)
    for k in range(GYM_V2_NUM_LIMBS):
        var idx = clip.skeleton.joint_index(names[k])
        if idx < 0:
            idx = fallbacks[k] if fallbacks[k] < nj else 0
        out.append(idx)
    return out^


def _encode_v2_obs_from_take_frames(
    f0: MocapFrame,
    f1: MocapFrame,
    dt: Float32,
    jmap: List[Int],
    mut out: List[Float32],
    offset: Int,
):
    """Pack one canonical 48-dim `FlintGym v2` state observation from consecutive `MocapFrame`s."""
    var inv_dt = Float32(1.0) / max(Float32(1.0e-3), dt)
    var root0 = f0.root_pos
    var root1 = f1.root_pos
    var vel = (root1 - root0) * inv_dt
    var rq = f0.joint_rotations[SOMA77_HIPS] if SOMA77_HIPS < len(f0.joint_rotations) else Quat(0.0, 0.0, 0.0, 1.0)
    var rq1 = f1.joint_rotations[SOMA77_HIPS] if SOMA77_HIPS < len(f1.joint_rotations) else rq
    var awx = (rq1.x - rq.x) * Float32(2.0) * inv_dt
    var awy = (rq1.y - rq.y) * Float32(2.0) * inv_dt
    var awz = (rq1.z - rq.z) * Float32(2.0) * inv_dt

    out[offset + 0] = _clamp_f(root0.y, Float32(0.2), Float32(2.2))
    out[offset + 1] = _clamp_f(vel.x * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 2] = _clamp_f(vel.y * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 3] = _clamp_f(vel.z * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 4] = rq.x
    out[offset + 5] = rq.y
    out[offset + 6] = rq.z
    out[offset + 7] = rq.w
    out[offset + 8] = _clamp_f(awx * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 9] = _clamp_f(awy * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 10] = _clamp_f(awz * Float32(0.2), Float32(-4.0), Float32(4.0))

    var n_r0 = len(f0.joint_rotations)
    var n_r1 = len(f1.joint_rotations)
    for j in range(GYM_V2_NUM_LIMBS):
        var sj = jmap[j]
        var a0 = Float32(0.0)
        var a1 = Float32(0.0)
        if sj < n_r0:
            var q0 = f0.joint_rotations[sj]
            a0 = _quat_swing_angle(q0.x, q0.y, q0.z, q0.w)
        if sj < n_r1:
            var q1 = f1.joint_rotations[sj]
            a1 = _quat_swing_angle(q1.x, q1.y, q1.z, q1.w)
        var jv = _clamp_f((a1 - a0) * inv_dt, Float32(-18.0), Float32(18.0))
        out[offset + 11 + j] = a0
        out[offset + 26 + j] = jv * Float32(0.1)

    out[offset + 41] = Float32(1.0) if f0.left_foot_contact else Float32(0.0)
    out[offset + 42] = Float32(1.0) if f0.right_foot_contact else Float32(0.0)
    out[offset + 43] = Float32(1.0) if f0.left_palm_contact else Float32(0.0)
    out[offset + 44] = Float32(1.0) if f0.right_palm_contact else Float32(0.0)
    var fwd_spd = sqrt(vel.x * vel.x + vel.z * vel.z)
    var upright = _clamp_f(Float32(1.0) - Float32(2.0) * (rq.x * rq.x + rq.z * rq.z), Float32(0.0), Float32(1.0))
    out[offset + 45] = _clamp_f(fwd_spd * Float32(0.25), Float32(0.0), Float32(4.0))
    out[offset + 46] = upright
    out[offset + 47] = Float32(1.0)


def extract_v2_amp_transitions_from_take(
    take: MocapTake,
    stride: Int = 1,
) -> List[Float32]:
    """Extract 48-dim `FlintGym v2` AMP `(s_t, s_{t+1})` transition windows from an `rgbmocap` `MocapTake`."""
    var nf = len(take.frames)
    var step = max(1, stride)
    if nf < 3:
        return List[Float32]()
    var dt = (Float32(1.0) / take.fps) if take.fps > Float32(0.0) else Float32(1.0 / 30.0)
    var jmap = _soma15_joint_indices()
    var n_trans = (nf - 2) // step
    if n_trans <= 0:
        return List[Float32]()
    var out = List[Float32](length=n_trans * 2 * GYM_V2_OBS_DIM, fill=Float32(0.0))
    for i in range(n_trans):
        var f_idx = i * step
        var base = i * 2 * GYM_V2_OBS_DIM
        _encode_v2_obs_from_take_frames(take.frames[f_idx], take.frames[f_idx + 1], dt, jmap, out, base)
        _encode_v2_obs_from_take_frames(
            take.frames[f_idx + 1], take.frames[min(nf - 1, f_idx + 2)], dt, jmap, out, base + GYM_V2_OBS_DIM
        )
    return out^


def extract_v1_amp_transitions_from_take(
    take: MocapTake,
    stride: Int = 1,
) -> List[Float32]:
    """Extract 16-dim `FlintGym v1` AMP `(s_t, s_{t+1})` transition windows from an `rgbmocap` `MocapTake`."""
    var v2 = extract_v2_amp_transitions_from_take(take, stride)
    var n_trans = len(v2) // (2 * GYM_V2_OBS_DIM)
    if n_trans <= 0:
        return List[Float32]()
    var out = List[Float32](length=n_trans * 2 * GYM_OBS_DIM, fill=Float32(0.0))
    for i in range(n_trans):
        for half in range(2):
            var s = i * 2 * GYM_V2_OBS_DIM + half * GYM_V2_OBS_DIM
            var d = i * 2 * GYM_OBS_DIM + half * GYM_OBS_DIM
            out[d + 0] = v2[s + 0]
            out[d + 1] = v2[s + 1]
            out[d + 2] = v2[s + 2]
            out[d + 3] = v2[s + 3]
            out[d + 4] = v2[s + 4]
            out[d + 5] = v2[s + 6]
            out[d + 6] = v2[s + 8]
            out[d + 7] = v2[s + 10]
            # 4 leg joints (L hip/knee, R hip/knee)
            out[d + 8] = v2[s + 11 + 8]
            out[d + 9] = v2[s + 11 + 9]
            out[d + 10] = v2[s + 11 + 11]
            out[d + 11] = v2[s + 11 + 12]
            out[d + 12] = v2[s + 26 + 8]
            out[d + 13] = v2[s + 26 + 9]
            out[d + 14] = v2[s + 26 + 11]
            out[d + 15] = v2[s + 26 + 12]
    return out^


def _encode_v2_obs_from_clip_poses(
    clip: MbClip,
    p0: List[MbXform],
    p1: List[MbXform],
    dt: Float32,
    jmap: List[Int],
    lf_idx: Int,
    rf_idx: Int,
    lh_idx: Int,
    rh_idx: Int,
    mut out: List[Float32],
    offset: Int,
):
    var inv_dt = Float32(1.0) / max(Float32(1.0e-3), dt)
    var wp0 = world_pose(clip.skeleton, p0, MbXform.identity())
    var wp1 = world_pose(clip.skeleton, p1, MbXform.identity())
    var r0 = wp0[0].p if len(wp0) > 0 else MbVec3(0.0, 0.94, 0.0)
    var r1 = wp1[0].p if len(wp1) > 0 else r0
    var vx = (r1.x - r0.x) * inv_dt
    var vy = (r1.y - r0.y) * inv_dt
    var vz = (r1.z - r0.z) * inv_dt
    var rq = wp0[0].q if len(wp0) > 0 else MbQuat.identity()
    var rq1 = wp1[0].q if len(wp1) > 0 else rq

    out[offset + 0] = _clamp_f(r0.y, Float32(0.2), Float32(2.2))
    out[offset + 1] = _clamp_f(vx * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 2] = _clamp_f(vy * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 3] = _clamp_f(vz * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 4] = rq.x
    out[offset + 5] = rq.y
    out[offset + 6] = rq.z
    out[offset + 7] = rq.w
    out[offset + 8] = _clamp_f((rq1.x - rq.x) * Float32(0.4) * inv_dt, Float32(-4.0), Float32(4.0))
    out[offset + 9] = _clamp_f((rq1.y - rq.y) * Float32(0.4) * inv_dt, Float32(-4.0), Float32(4.0))
    out[offset + 10] = _clamp_f((rq1.z - rq.z) * Float32(0.4) * inv_dt, Float32(-4.0), Float32(4.0))

    for j in range(GYM_V2_NUM_LIMBS):
        var sj = jmap[j]
        var a0 = _quat_swing_angle(p0[sj].q.x, p0[sj].q.y, p0[sj].q.z, p0[sj].q.w) if sj < len(p0) else Float32(0.0)
        var a1 = _quat_swing_angle(p1[sj].q.x, p1[sj].q.y, p1[sj].q.z, p1[sj].q.w) if sj < len(p1) else a0
        out[offset + 11 + j] = a0
        out[offset + 26 + j] = _clamp_f((a1 - a0) * inv_dt, Float32(-18.0), Float32(18.0)) * Float32(0.1)

    var lfy = wp0[lf_idx].p.y if (lf_idx >= 0 and lf_idx < len(wp0)) else Float32(1.0)
    var rfy = wp0[rf_idx].p.y if (rf_idx >= 0 and rf_idx < len(wp0)) else Float32(1.0)
    var lhy = wp0[lh_idx].p.y if (lh_idx >= 0 and lh_idx < len(wp0)) else Float32(1.0)
    var rhy = wp0[rh_idx].p.y if (rh_idx >= 0 and rh_idx < len(wp0)) else Float32(1.0)
    out[offset + 41] = Float32(1.0) if lfy <= Float32(0.12) else Float32(0.0)
    out[offset + 42] = Float32(1.0) if rfy <= Float32(0.12) else Float32(0.0)
    out[offset + 43] = Float32(1.0) if lhy <= Float32(0.15) else Float32(0.0)
    out[offset + 44] = Float32(1.0) if rhy <= Float32(0.15) else Float32(0.0)
    var fwd_spd = sqrt(vx * vx + vz * vz)
    var upright = _clamp_f(Float32(1.0) - Float32(2.0) * (rq.x * rq.x + rq.z * rq.z), Float32(0.0), Float32(1.0))
    out[offset + 45] = _clamp_f(fwd_spd * Float32(0.25), Float32(0.0), Float32(4.0))
    out[offset + 46] = upright
    out[offset + 47] = Float32(1.0)


def extract_v2_amp_transitions_from_clip(
    clip: MbClip,
    stride: Int = 1,
) -> List[Float32]:
    """Extract 48-dim `FlintGym v2` AMP `(s_t, s_{t+1})` transition windows from a `gemx`/`motionbricks` `MbClip`."""
    var nf = clip.num_frames()
    var step = max(1, stride)
    if nf < 3:
        return List[Float32]()
    var dt = (Float32(1.0) / clip.sample_rate) if clip.sample_rate > Float32(0.0) else Float32(1.0 / 30.0)
    var jmap = _resolve_clip_15_indices(clip)
    var lf = clip.skeleton.joint_index("LeftFoot")
    var rf = clip.skeleton.joint_index("RightFoot")
    var lh = clip.skeleton.joint_index("LeftHand")
    var rh = clip.skeleton.joint_index("RightHand")
    var n_trans = (nf - 2) // step
    if n_trans <= 0:
        return List[Float32]()
    var out = List[Float32](length=n_trans * 2 * GYM_V2_OBS_DIM, fill=Float32(0.0))
    for i in range(n_trans):
        var f_idx = i * step
        var base = i * 2 * GYM_V2_OBS_DIM
        _encode_v2_obs_from_clip_poses(
            clip, clip.frames[f_idx], clip.frames[f_idx + 1], dt, jmap, lf, rf, lh, rh, out, base
        )
        _encode_v2_obs_from_clip_poses(
            clip,
            clip.frames[f_idx + 1],
            clip.frames[min(nf - 1, f_idx + 2)],
            dt,
            jmap,
            lf,
            rf,
            lh,
            rh,
            out,
            base + GYM_V2_OBS_DIM,
        )
    return out^


struct AmpSomaBridge(Copyable, Movable):
    """High-level bridge ingesting `rgbmocap` / `gemx` / `motionbricks` SOMA clips into `FlintGym v2` AMP."""

    var source_name: String
    var fps: Float32
    var obs_dim: Int
    var num_transitions: Int
    var transitions: List[Float32]

    def __init__(out self, obs_dim: Int = GYM_V2_OBS_DIM):
        self.source_name = String()
        self.fps = Float32(30.0)
        self.obs_dim = obs_dim
        self.num_transitions = 0
        self.transitions = List[Float32]()

    @staticmethod
    def from_mocap_take(take: MocapTake, stride: Int = 1) -> AmpSomaBridge:
        var b = AmpSomaBridge(GYM_V2_OBS_DIM)
        b.source_name = take.name
        b.fps = take.fps
        b.transitions = extract_v2_amp_transitions_from_take(take, stride)
        b.num_transitions = len(b.transitions) // (2 * GYM_V2_OBS_DIM)
        return b^

    @staticmethod
    def from_mb_clip(clip: MbClip, name: String = "soma_clip", stride: Int = 1) -> AmpSomaBridge:
        var b = AmpSomaBridge(GYM_V2_OBS_DIM)
        b.source_name = name
        b.fps = clip.sample_rate
        b.transitions = extract_v2_amp_transitions_from_clip(clip, stride)
        b.num_transitions = len(b.transitions) // (2 * GYM_V2_OBS_DIM)
        return b^

    def upload_to_trainer(self, mut trainer: GpuPpoAmpTrainer) raises -> Int:
        """Upload extracted SOMA-77 reference transitions directly into `GpuPpoAmpTrainer` GPU VRAM."""
        return trainer.upload_amp_reference(self.transitions)
