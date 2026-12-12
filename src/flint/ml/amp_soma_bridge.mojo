"""SOMA-77 Video-Mocap to FlintGym v2 AMP Style Bridge (`flint.ml.amp_soma_bridge`).

Converts SOMA-77 motion captures from `flint.ml.rgbmocap` (`MocapTake`), `flint.ml.gemx` (`MbClip`),
and `flint.ml.motionbricks` (`MbClip`) directly into root-local AMP `(s_t, s_{t+1})` transition
windows compatible with both:
  - `FlintGym v2` (`BatchedArticulatedWorld` / `GpuPpoAmpTrainer`, `GYM_V2_OBS_DIM = 48`), and
  - `FlintGym v1` (`BatchedRigidWorld` / `PpoAmpTrainer`, `GYM_OBS_DIM = 16`).

Zero C/C++ dependencies; 100% pure Mojo 1.2.
"""

from std.collections import List
from std.math import abs, atan2, cos, isfinite, max, min, sin, sqrt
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
    SOMA77_SPINE2,
    world_pose,
)
from flint.core.math import Quat, Vec3
from flint.ml.flintgym import (
    GYM_OBS_DIM,
    GYM_V2_3DOF_OBS_DIM,
    GYM_V2_NUM_LIMBS,
    GYM_V2_OBS_DIM,
    GpuPpoAmpTrainer,
)

# Full 3-DOF heading-local AMP observation dimension (108 = 11 root + 45 rotvec + 45 angvel + 7 aux)
# imported directly from `flint.ml.flintgym` for 1:1 parity with `BatchedArticulatedWorld.extract_obs_3dof`.


@always_inline
def _clamp_f(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if not isfinite(v):
        return lo
    return max(lo, min(hi, v))


@always_inline
def _normalize_q(q: Quat) -> Quat:
    var n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    if not isfinite(n2) or n2 < Float32(1.0e-12):
        return Quat(0.0, 0.0, 0.0, 1.0)
    var inv = Float32(1.0) / sqrt(n2)
    return Quat(q.x * inv, q.y * inv, q.z * inv, q.w * inv)


@always_inline
def _canonical_hemisphere(q: Quat) -> Quat:
    var qn = _normalize_q(q)
    if qn.w < Float32(0.0):
        return Quat(-qn.x, -qn.y, -qn.z, -qn.w)
    return qn


@always_inline
def _quat_log_vec(q_in: Quat) -> Vec3:
    """Scaled axis-angle rotation vector `log(q) = theta * axis` (radians), hemisphere-safe."""
    var q = _canonical_hemisphere(q_in)
    var vmag = sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
    if vmag < Float32(1.0e-6):
        return Vec3(q.x * Float32(2.0), q.y * Float32(2.0), q.z * Float32(2.0))
    var ang = Float32(2.0) * atan2(vmag, max(Float32(0.0), q.w))
    var s = ang / vmag
    return Vec3(q.x * s, q.y * s, q.z * s)


@always_inline
def _quat_world_angvel(q0_in: Quat, q1_in: Quat, inv_dt: Float32) -> Vec3:
    """Exact hemisphere-aligned angular velocity `log(q1 * q0^-1) / dt` in world frame."""
    var q0 = _normalize_q(q0_in)
    var q1 = _normalize_q(q1_in)
    if q0.x * q1.x + q0.y * q1.y + q0.z * q1.z + q0.w * q1.w < Float32(0.0):
        q1 = Quat(-q1.x, -q1.y, -q1.z, -q1.w)
    var dq = q1.multiply(q0.conjugate())
    return _quat_log_vec(dq) * inv_dt


@always_inline
def _quat_local_angvel(q0_in: Quat, q1_in: Quat, inv_dt: Float32) -> Vec3:
    """Exact hemisphere-aligned local joint angular velocity `log(q0^-1 * q1) / dt`."""
    var q0 = _normalize_q(q0_in)
    var q1 = _normalize_q(q1_in)
    if q0.x * q1.x + q0.y * q1.y + q0.z * q1.z + q0.w * q1.w < Float32(0.0):
        q1 = Quat(-q1.x, -q1.y, -q1.z, -q1.w)
    var dq = q0.conjugate().multiply(q1)
    return _quat_log_vec(dq) * inv_dt


@always_inline
def _inv_heading_quat(rq_in: Quat) -> Quat:
    """Inverse Y-heading rotation removing global yaw so AMP observations are heading-invariant."""
    var rq = _normalize_q(rq_in)
    var fwd = rq.rotate(Vec3(0.0, 0.0, 1.0))
    var horiz2 = fwd.x * fwd.x + fwd.z * fwd.z
    if horiz2 < Float32(1.0e-6):
        var right = rq.rotate(Vec3(1.0, 0.0, 0.0))
        fwd = Vec3(-right.z, Float32(0.0), right.x)
    var yaw = atan2(fwd.x, fwd.z)
    var half = Float32(-0.5) * yaw
    return Quat(Float32(0.0), sin(half), Float32(0.0), cos(half))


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
    var sign = Float32(-1.0) if (sx + sz * Float32(0.5) + sy * Float32(0.25) < Float32(0.0)) else Float32(1.0)
    return _clamp_f(ang * sign, Float32(-1.8), Float32(1.8))


@always_inline
def _soma15_joint_indices() -> List[Int]:
    """Canonical 15 distinct SOMA-77 joints mapped 1:1 to `BatchedArticulatedWorld` limbs `0..14`."""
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
        SOMA77_SPINE2,
    ]


def _resolve_clip_15_indices(clip: MbClip) -> List[Int]:
    """Resolve 15 unique articulated limb indices by joint name (SOMA-77 and SOMA-30 clips)."""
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
        String("Spine2"),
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
    """Pack one heading-local, hemisphere-aligned 48-dim `FlintGym v2` observation."""
    var inv_dt = Float32(1.0) / max(Float32(1.0e-3), dt)
    var root0 = f0.root_pos
    var root1 = f1.root_pos
    var vel_w = (root1 - root0) * inv_dt
    var rq0 = _normalize_q(f0.joint_rotations[SOMA77_HIPS]) if SOMA77_HIPS < len(f0.joint_rotations) else Quat(0.0, 0.0, 0.0, 1.0)
    var rq1 = _normalize_q(f1.joint_rotations[SOMA77_HIPS]) if SOMA77_HIPS < len(f1.joint_rotations) else rq0

    # Heading-local canonicalization (yaw-invariant root state, linear vel, and angular vel)
    var q_inv_yaw = _inv_heading_quat(rq0)
    var vel_l = q_inv_yaw.rotate(vel_w)
    var rq_l = _canonical_hemisphere(q_inv_yaw.multiply(rq0))
    var aw_w = _quat_world_angvel(rq0, rq1, inv_dt)
    var aw_l = q_inv_yaw.rotate(aw_w)

    out[offset + 0] = _clamp_f(root0.y, Float32(0.2), Float32(2.2))
    out[offset + 1] = _clamp_f(vel_l.x * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 2] = _clamp_f(vel_l.y * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 3] = _clamp_f(vel_l.z * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 4] = rq_l.x
    out[offset + 5] = rq_l.y
    out[offset + 6] = rq_l.z
    out[offset + 7] = rq_l.w
    out[offset + 8] = _clamp_f(aw_l.x * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 9] = _clamp_f(aw_l.y * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 10] = _clamp_f(aw_l.z * Float32(0.2), Float32(-4.0), Float32(4.0))

    var n_r0 = len(f0.joint_rotations)
    var n_r1 = len(f1.joint_rotations)
    for j in range(GYM_V2_NUM_LIMBS):
        var sj = jmap[j]
        var a0 = Float32(0.0)
        var jv = Float32(0.0)
        if j == 0:
            a0 = _quat_swing_angle(rq_l.x, rq_l.y, rq_l.z, rq_l.w)
            var mag = aw_l.length()
            var sgn = Float32(-1.0) if (aw_l.x + aw_l.z * Float32(0.5) + aw_l.y * Float32(0.25) < Float32(0.0)) else Float32(1.0)
            jv = _clamp_f(mag * sgn, Float32(-18.0), Float32(18.0))
        elif sj < n_r0:
            var q0 = _canonical_hemisphere(f0.joint_rotations[sj])
            a0 = _quat_swing_angle(q0.x, q0.y, q0.z, q0.w)
            if sj < n_r1:
                var q1 = f1.joint_rotations[sj]
                var w_j = _quat_local_angvel(q0, q1, inv_dt)
                var mag = w_j.length()
                var sgn = Float32(-1.0) if (w_j.x + w_j.z * Float32(0.5) + w_j.y * Float32(0.25) < Float32(0.0)) else Float32(1.0)
                jv = _clamp_f(mag * sgn, Float32(-18.0), Float32(18.0))
        out[offset + 11 + j] = a0
        out[offset + 26 + j] = jv * Float32(0.1)

    out[offset + 41] = Float32(1.0) if f0.left_foot_contact else Float32(0.0)
    out[offset + 42] = Float32(1.0) if f0.right_foot_contact else Float32(0.0)
    out[offset + 43] = Float32(1.0) if f0.left_palm_contact else Float32(0.0)
    out[offset + 44] = Float32(1.0) if f0.right_palm_contact else Float32(0.0)
    var fwd_spd = sqrt(vel_l.x * vel_l.x + vel_l.z * vel_l.z)
    var upright = _clamp_f(Float32(1.0) - Float32(2.0) * (rq_l.x * rq_l.x + rq_l.z * rq_l.z), Float32(0.0), Float32(1.0))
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
    frame_idx: Int,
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
    var vel_w = Vec3((r1.x - r0.x) * inv_dt, (r1.y - r0.y) * inv_dt, (r1.z - r0.z) * inv_dt)
    var mq0 = wp0[0].q if len(wp0) > 0 else MbQuat.identity()
    var mq1 = wp1[0].q if len(wp1) > 0 else mq0
    var rq0 = _normalize_q(Quat(mq0.x, mq0.y, mq0.z, mq0.w))
    var rq1 = _normalize_q(Quat(mq1.x, mq1.y, mq1.z, mq1.w))

    # Heading-local canonicalization + exact hemisphere-aligned angular velocity
    var q_inv_yaw = _inv_heading_quat(rq0)
    var vel_l = q_inv_yaw.rotate(vel_w)
    var rq_l = _canonical_hemisphere(q_inv_yaw.multiply(rq0))
    var aw_l = q_inv_yaw.rotate(_quat_world_angvel(rq0, rq1, inv_dt))

    out[offset + 0] = _clamp_f(r0.y, Float32(0.2), Float32(2.2))
    out[offset + 1] = _clamp_f(vel_l.x * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 2] = _clamp_f(vel_l.y * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 3] = _clamp_f(vel_l.z * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 4] = rq_l.x
    out[offset + 5] = rq_l.y
    out[offset + 6] = rq_l.z
    out[offset + 7] = rq_l.w
    out[offset + 8] = _clamp_f(aw_l.x * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 9] = _clamp_f(aw_l.y * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 10] = _clamp_f(aw_l.z * Float32(0.2), Float32(-4.0), Float32(4.0))

    for j in range(GYM_V2_NUM_LIMBS):
        var sj = jmap[j]
        var a0 = Float32(0.0)
        var jv = Float32(0.0)
        if j == 0:
            a0 = _quat_swing_angle(rq_l.x, rq_l.y, rq_l.z, rq_l.w)
            var mag = aw_l.length()
            var sgn = Float32(-1.0) if (aw_l.x + aw_l.z * Float32(0.5) + aw_l.y * Float32(0.25) < Float32(0.0)) else Float32(1.0)
            jv = _clamp_f(mag * sgn, Float32(-18.0), Float32(18.0))
        elif sj < len(p0):
            var q0 = _canonical_hemisphere(Quat(p0[sj].q.x, p0[sj].q.y, p0[sj].q.z, p0[sj].q.w))
            a0 = _quat_swing_angle(q0.x, q0.y, q0.z, q0.w)
            if sj < len(p1):
                var q1 = Quat(p1[sj].q.x, p1[sj].q.y, p1[sj].q.z, p1[sj].q.w)
                var w_j = _quat_local_angvel(q0, q1, inv_dt)
                var mag = w_j.length()
                var sgn = Float32(-1.0) if (w_j.x + w_j.z * Float32(0.5) + w_j.y * Float32(0.25) < Float32(0.0)) else Float32(1.0)
                jv = _clamp_f(mag * sgn, Float32(-18.0), Float32(18.0))
        out[offset + 11 + j] = a0
        out[offset + 26 + j] = jv * Float32(0.1)

    # Prefer preserved clip contact flags when available; fall back to height threshold otherwise
    var lf_c: Bool
    if frame_idx >= 0 and frame_idx < len(clip.left_foot_contacts):
        lf_c = clip.left_foot_contacts[frame_idx]
    else:
        var lfy = wp0[lf_idx].p.y if (lf_idx >= 0 and lf_idx < len(wp0)) else Float32(1.0)
        lf_c = lfy <= Float32(0.12)
    var rf_c: Bool
    if frame_idx >= 0 and frame_idx < len(clip.right_foot_contacts):
        rf_c = clip.right_foot_contacts[frame_idx]
    else:
        var rfy = wp0[rf_idx].p.y if (rf_idx >= 0 and rf_idx < len(wp0)) else Float32(1.0)
        rf_c = rfy <= Float32(0.12)
    var lh_c: Bool
    if frame_idx >= 0 and frame_idx < len(clip.left_hand_contacts):
        lh_c = clip.left_hand_contacts[frame_idx]
    else:
        var lhy = wp0[lh_idx].p.y if (lh_idx >= 0 and lh_idx < len(wp0)) else Float32(1.0)
        lh_c = lhy <= Float32(0.15)
    var rh_c: Bool
    if frame_idx >= 0 and frame_idx < len(clip.right_hand_contacts):
        rh_c = clip.right_hand_contacts[frame_idx]
    else:
        var rhy = wp0[rh_idx].p.y if (rh_idx >= 0 and rh_idx < len(wp0)) else Float32(1.0)
        rh_c = rhy <= Float32(0.15)

    out[offset + 41] = Float32(1.0) if lf_c else Float32(0.0)
    out[offset + 42] = Float32(1.0) if rf_c else Float32(0.0)
    out[offset + 43] = Float32(1.0) if lh_c else Float32(0.0)
    out[offset + 44] = Float32(1.0) if rh_c else Float32(0.0)
    var fwd_spd = sqrt(vel_l.x * vel_l.x + vel_l.z * vel_l.z)
    var upright = _clamp_f(Float32(1.0) - Float32(2.0) * (rq_l.x * rq_l.x + rq_l.z * rq_l.z), Float32(0.0), Float32(1.0))
    out[offset + 45] = _clamp_f(fwd_spd * Float32(0.25), Float32(0.0), Float32(4.0))
    out[offset + 46] = upright
    out[offset + 47] = Float32(1.0)


def extract_v2_amp_transitions_from_clip(
    clip: MbClip,
    stride: Int = 1,
) -> List[Float32]:
    """Extract heading-local 48-dim `FlintGym v2` AMP `(s_t, s_{t+1})` transition windows."""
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
            clip, f_idx, clip.frames[f_idx], clip.frames[f_idx + 1], dt, jmap, lf, rf, lh, rh, out, base
        )
        _encode_v2_obs_from_clip_poses(
            clip,
            f_idx + 1,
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


def _encode_3dof_obs_from_take_frames(
    f0: MocapFrame,
    f1: MocapFrame,
    dt: Float32,
    jmap: List[Int],
    mut out: List[Float32],
    offset: Int,
):
    """Pack one heading-local 108-dim full 3-DOF AMP observation (11 root + 45 rotvec + 45 angvel + 7 aux)."""
    var inv_dt = Float32(1.0) / max(Float32(1.0e-3), dt)
    var vel_w = (f1.root_pos - f0.root_pos) * inv_dt
    var rq0 = _normalize_q(f0.joint_rotations[SOMA77_HIPS]) if SOMA77_HIPS < len(f0.joint_rotations) else Quat(0.0, 0.0, 0.0, 1.0)
    var rq1 = _normalize_q(f1.joint_rotations[SOMA77_HIPS]) if SOMA77_HIPS < len(f1.joint_rotations) else rq0
    var q_inv_yaw = _inv_heading_quat(rq0)
    var vel_l = q_inv_yaw.rotate(vel_w)
    var rq_l = _canonical_hemisphere(q_inv_yaw.multiply(rq0))
    var aw_l = q_inv_yaw.rotate(_quat_world_angvel(rq0, rq1, inv_dt))

    out[offset + 0] = _clamp_f(f0.root_pos.y, Float32(0.2), Float32(2.2))
    out[offset + 1] = _clamp_f(vel_l.x * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 2] = _clamp_f(vel_l.y * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 3] = _clamp_f(vel_l.z * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 4] = rq_l.x
    out[offset + 5] = rq_l.y
    out[offset + 6] = rq_l.z
    out[offset + 7] = rq_l.w
    out[offset + 8] = _clamp_f(aw_l.x * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 9] = _clamp_f(aw_l.y * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 10] = _clamp_f(aw_l.z * Float32(0.2), Float32(-4.0), Float32(4.0))

    var n_r0 = len(f0.joint_rotations)
    var n_r1 = len(f1.joint_rotations)
    var base_q = offset + 11
    var base_w = offset + 11 + GYM_V2_NUM_LIMBS * 3
    for j in range(GYM_V2_NUM_LIMBS):
        var sj = jmap[j]
        var rv = Vec3()
        var wv = Vec3()
        if sj < n_r0:
            var q0 = rq_l if j == 0 else _canonical_hemisphere(f0.joint_rotations[sj])
            rv = _quat_log_vec(q0)
            if sj < n_r1:
                var q1 = f1.joint_rotations[sj]
                wv = aw_l if j == 0 else _quat_local_angvel(f0.joint_rotations[sj], q1, inv_dt)
        out[base_q + j * 3 + 0] = _clamp_f(rv.x, Float32(-3.15), Float32(3.15))
        out[base_q + j * 3 + 1] = _clamp_f(rv.y, Float32(-3.15), Float32(3.15))
        out[base_q + j * 3 + 2] = _clamp_f(rv.z, Float32(-3.15), Float32(3.15))
        out[base_w + j * 3 + 0] = _clamp_f(wv.x * Float32(0.1), Float32(-4.0), Float32(4.0))
        out[base_w + j * 3 + 1] = _clamp_f(wv.y * Float32(0.1), Float32(-4.0), Float32(4.0))
        out[base_w + j * 3 + 2] = _clamp_f(wv.z * Float32(0.1), Float32(-4.0), Float32(4.0))

    var tail = offset + 11 + GYM_V2_NUM_LIMBS * 6
    out[tail + 0] = Float32(1.0) if f0.left_foot_contact else Float32(0.0)
    out[tail + 1] = Float32(1.0) if f0.right_foot_contact else Float32(0.0)
    out[tail + 2] = Float32(1.0) if f0.left_palm_contact else Float32(0.0)
    out[tail + 3] = Float32(1.0) if f0.right_palm_contact else Float32(0.0)
    var fwd_spd = sqrt(vel_l.x * vel_l.x + vel_l.z * vel_l.z)
    var upright = _clamp_f(Float32(1.0) - Float32(2.0) * (rq_l.x * rq_l.x + rq_l.z * rq_l.z), Float32(0.0), Float32(1.0))
    out[tail + 4] = _clamp_f(fwd_spd * Float32(0.25), Float32(0.0), Float32(4.0))
    out[tail + 5] = upright
    out[tail + 6] = Float32(1.0)


def extract_v2_amp_3dof_transitions_from_take(
    take: MocapTake,
    stride: Int = 1,
) -> List[Float32]:
    """Extract heading-local 108-dim full 3-DOF AMP `(s_t, s_{t+1})` transitions from `MocapTake`."""
    var nf = len(take.frames)
    var step = max(1, stride)
    if nf < 3:
        return List[Float32]()
    var dt = (Float32(1.0) / take.fps) if take.fps > Float32(0.0) else Float32(1.0 / 30.0)
    var jmap = _soma15_joint_indices()
    var n_trans = (nf - 2) // step
    if n_trans <= 0:
        return List[Float32]()
    var out = List[Float32](length=n_trans * 2 * GYM_V2_3DOF_OBS_DIM, fill=Float32(0.0))
    for i in range(n_trans):
        var f_idx = i * step
        var base = i * 2 * GYM_V2_3DOF_OBS_DIM
        _encode_3dof_obs_from_take_frames(take.frames[f_idx], take.frames[f_idx + 1], dt, jmap, out, base)
        _encode_3dof_obs_from_take_frames(
            take.frames[f_idx + 1],
            take.frames[min(nf - 1, f_idx + 2)],
            dt,
            jmap,
            out,
            base + GYM_V2_3DOF_OBS_DIM,
        )
    return out^


def _encode_3dof_obs_from_clip_poses(
    clip: MbClip,
    frame_idx: Int,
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
    """Pack one heading-local 108-dim full 3-DOF AMP observation from `MbClip` poses
    (`11 root + 45 rotvec + 45 angvel + 7 aux`), matching `_encode_3dof_obs_from_take_frames` 1:1."""
    var inv_dt = Float32(1.0) / max(Float32(1.0e-3), dt)
    var wp0 = world_pose(clip.skeleton, p0, MbXform.identity())
    var wp1 = world_pose(clip.skeleton, p1, MbXform.identity())
    var r0 = wp0[0].p if len(wp0) > 0 else MbVec3(0.0, 0.94, 0.0)
    var r1 = wp1[0].p if len(wp1) > 0 else r0
    var vel_w = Vec3((r1.x - r0.x) * inv_dt, (r1.y - r0.y) * inv_dt, (r1.z - r0.z) * inv_dt)
    var mq0 = wp0[0].q if len(wp0) > 0 else MbQuat.identity()
    var mq1 = wp1[0].q if len(wp1) > 0 else mq0
    var rq0 = _normalize_q(Quat(mq0.x, mq0.y, mq0.z, mq0.w))
    var rq1 = _normalize_q(Quat(mq1.x, mq1.y, mq1.z, mq1.w))

    var q_inv_yaw = _inv_heading_quat(rq0)
    var vel_l = q_inv_yaw.rotate(vel_w)
    var rq_l = _canonical_hemisphere(q_inv_yaw.multiply(rq0))
    var aw_l = q_inv_yaw.rotate(_quat_world_angvel(rq0, rq1, inv_dt))

    # 11 root channels
    out[offset + 0] = _clamp_f(r0.y, Float32(0.2), Float32(2.2))
    out[offset + 1] = _clamp_f(vel_l.x * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 2] = _clamp_f(vel_l.y * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 3] = _clamp_f(vel_l.z * Float32(0.25), Float32(-4.0), Float32(4.0))
    out[offset + 4] = rq_l.x
    out[offset + 5] = rq_l.y
    out[offset + 6] = rq_l.z
    out[offset + 7] = rq_l.w
    out[offset + 8] = _clamp_f(aw_l.x * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 9] = _clamp_f(aw_l.y * Float32(0.2), Float32(-4.0), Float32(4.0))
    out[offset + 10] = _clamp_f(aw_l.z * Float32(0.2), Float32(-4.0), Float32(4.0))

    # 45 rotvec + 45 angvel channels across 15 articulated limbs
    var base_q = offset + 11
    var base_w = offset + 11 + GYM_V2_NUM_LIMBS * 3
    for j in range(GYM_V2_NUM_LIMBS):
        var sj = jmap[j]
        var rv = Vec3()
        var wv = Vec3()
        if j == 0:
            rv = _quat_log_vec(rq_l)
            wv = aw_l
        elif sj < len(p0):
            var q0_raw = Quat(p0[sj].q.x, p0[sj].q.y, p0[sj].q.z, p0[sj].q.w)
            rv = _quat_log_vec(_canonical_hemisphere(q0_raw))
            if sj < len(p1):
                var q1_raw = Quat(p1[sj].q.x, p1[sj].q.y, p1[sj].q.z, p1[sj].q.w)
                wv = _quat_local_angvel(q0_raw, q1_raw, inv_dt)
        out[base_q + j * 3 + 0] = _clamp_f(rv.x, Float32(-3.15), Float32(3.15))
        out[base_q + j * 3 + 1] = _clamp_f(rv.y, Float32(-3.15), Float32(3.15))
        out[base_q + j * 3 + 2] = _clamp_f(rv.z, Float32(-3.15), Float32(3.15))
        out[base_w + j * 3 + 0] = _clamp_f(wv.x * Float32(0.1), Float32(-4.0), Float32(4.0))
        out[base_w + j * 3 + 1] = _clamp_f(wv.y * Float32(0.1), Float32(-4.0), Float32(4.0))
        out[base_w + j * 3 + 2] = _clamp_f(wv.z * Float32(0.1), Float32(-4.0), Float32(4.0))

    # 7 aux channels (4 contacts + forward speed + upright + bias 1.0)
    var lf_c: Bool
    if frame_idx >= 0 and frame_idx < len(clip.left_foot_contacts):
        lf_c = clip.left_foot_contacts[frame_idx]
    else:
        var lfy = wp0[lf_idx].p.y if (lf_idx >= 0 and lf_idx < len(wp0)) else Float32(1.0)
        lf_c = lfy <= Float32(0.12)
    var rf_c: Bool
    if frame_idx >= 0 and frame_idx < len(clip.right_foot_contacts):
        rf_c = clip.right_foot_contacts[frame_idx]
    else:
        var rfy = wp0[rf_idx].p.y if (rf_idx >= 0 and rf_idx < len(wp0)) else Float32(1.0)
        rf_c = rfy <= Float32(0.12)
    var lh_c: Bool
    if frame_idx >= 0 and frame_idx < len(clip.left_hand_contacts):
        lh_c = clip.left_hand_contacts[frame_idx]
    else:
        var lhy = wp0[lh_idx].p.y if (lh_idx >= 0 and lh_idx < len(wp0)) else Float32(1.0)
        lh_c = lhy <= Float32(0.15)
    var rh_c: Bool
    if frame_idx >= 0 and frame_idx < len(clip.right_hand_contacts):
        rh_c = clip.right_hand_contacts[frame_idx]
    else:
        var rhy = wp0[rh_idx].p.y if (rh_idx >= 0 and rh_idx < len(wp0)) else Float32(1.0)
        rh_c = rhy <= Float32(0.15)

    var tail = offset + 11 + GYM_V2_NUM_LIMBS * 6
    out[tail + 0] = Float32(1.0) if lf_c else Float32(0.0)
    out[tail + 1] = Float32(1.0) if rf_c else Float32(0.0)
    out[tail + 2] = Float32(1.0) if lh_c else Float32(0.0)
    out[tail + 3] = Float32(1.0) if rh_c else Float32(0.0)
    var fwd_spd = sqrt(vel_l.x * vel_l.x + vel_l.z * vel_l.z)
    var upright = _clamp_f(Float32(1.0) - Float32(2.0) * (rq_l.x * rq_l.x + rq_l.z * rq_l.z), Float32(0.0), Float32(1.0))
    out[tail + 4] = _clamp_f(fwd_spd * Float32(0.25), Float32(0.0), Float32(4.0))
    out[tail + 5] = upright
    out[tail + 6] = Float32(1.0)


def extract_v2_amp_3dof_transitions_from_clip(
    clip: MbClip,
    stride: Int = 1,
) -> List[Float32]:
    """Extract heading-local 108-dim full 3-DOF AMP `(s_t, s_{t+1})` transitions from `MbClip`."""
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
    var out = List[Float32](length=n_trans * 2 * GYM_V2_3DOF_OBS_DIM, fill=Float32(0.0))
    for i in range(n_trans):
        var f_idx = i * step
        var base = i * 2 * GYM_V2_3DOF_OBS_DIM
        _encode_3dof_obs_from_clip_poses(
            clip, f_idx, clip.frames[f_idx], clip.frames[f_idx + 1], dt, jmap, lf, rf, lh, rh, out, base
        )
        _encode_3dof_obs_from_clip_poses(
            clip,
            f_idx + 1,
            clip.frames[f_idx + 1],
            clip.frames[min(nf - 1, f_idx + 2)],
            dt,
            jmap,
            lf,
            rf,
            lh,
            rh,
            out,
            base + GYM_V2_3DOF_OBS_DIM,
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
    def from_mocap_take_3dof(take: MocapTake, stride: Int = 1) -> AmpSomaBridge:
        var b = AmpSomaBridge(GYM_V2_3DOF_OBS_DIM)
        b.source_name = take.name
        b.fps = take.fps
        b.transitions = extract_v2_amp_3dof_transitions_from_take(take, stride)
        b.num_transitions = len(b.transitions) // (2 * GYM_V2_3DOF_OBS_DIM)
        return b^

    @staticmethod
    def from_mb_clip(clip: MbClip, name: String = "soma_clip", stride: Int = 1) -> AmpSomaBridge:
        var b = AmpSomaBridge(GYM_V2_OBS_DIM)
        b.source_name = name
        b.fps = clip.sample_rate
        b.transitions = extract_v2_amp_transitions_from_clip(clip, stride)
        b.num_transitions = len(b.transitions) // (2 * GYM_V2_OBS_DIM)
        return b^

    @staticmethod
    def from_mb_clip_3dof(clip: MbClip, name: String = "soma_clip", stride: Int = 1) -> AmpSomaBridge:
        """Extract heading-local 108-dim 3-DOF AMP transitions (`11 root + 45 rotvec + 45 angvel + 7 aux`)
        from an `MbClip` (MotionBricks / Kimodo / GEM-X)."""
        var b = AmpSomaBridge(GYM_V2_3DOF_OBS_DIM)
        b.source_name = name
        b.fps = clip.sample_rate
        b.transitions = extract_v2_amp_3dof_transitions_from_clip(clip, stride)
        b.num_transitions = len(b.transitions) // (2 * GYM_V2_3DOF_OBS_DIM)
        return b^

    def upload_to_trainer(self, mut trainer: GpuPpoAmpTrainer) raises -> Int:
        """Upload extracted SOMA-77 reference transitions directly into `GpuPpoAmpTrainer` GPU VRAM."""
        return trainer.upload_amp_reference(self.transitions)
