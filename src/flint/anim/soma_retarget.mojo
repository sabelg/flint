"""Retarget SOMA-30/SOMA-77 clips onto arbitrary humanoid skins (FK + Two-Pass Contact-Preserving IK).

Supports:
  - `retarget_soma(...)`: Backwards-compatible proportion-aware FK retargeting (SOMA-30 & SOMA-77).
  - `ik_retarget(...)`: Two-pass contact-preserving IK retargeting preserving planted foot & hand
    contacts (zero foot-skate / floor clipping), supporting non-unit rig scales & matrix nodes,
    multi-standard humanoid aliases (Mixamo/SOMA/VRM/UE), and optional 30-bone finger chains.
"""
from std.collections import Dict, List
from std.math import abs, isfinite, max, min, sqrt
from flint.anim.mocap_filter import (
    ContactInterval,
    detect_contact_intervals,
    lock_contact_positions,
    measure_foot_slide_cm,
    solve_two_bone_leg_cleanup,
)
from flint.anim.mocap_types import (
    MbClip,
    MbQuat,
    MbSkeleton,
    MbVec3,
    MbXform,
    quat_from_basis,
    soma78_joint_names,
    soma78_parents,
    soma78_t_pose_orient,
    validate_take,
    world_pose,
)
from flint.anim.retarget import RetargetResult
from flint.anim.retarget_ik import match_finger_extra, retarget_mb_clip_ik
from flint.assets.model import NativeAnimation, NativeChannel, NativeModel
from flint.core.ik import shortest_arc_quat
from flint.core.math import Quat, Vec3


def _validate_soma77_take(clip: MbClip) raises:
    ref sk = clip.skeleton
    var nj = sk.num_joints()
    if clip.num_frames() < 2 or nj != 77 or sk.names[0] != "Hips":
        raise Error("Expected a SOMA30 or SOMA77 BVH with at least two frames")
    if not isfinite(clip.sample_rate) or clip.sample_rate <= 0:
        raise Error("Invalid take sample rate")
    if len(sk.parents) != nj or len(sk.reference) != nj or sk.parents[0] != -1:
        raise Error("Incomplete SOMA77 skeleton")
    for j in range(1, nj):
        if sk.parents[j] < 0 or sk.parents[j] >= j:
            raise Error("Invalid joint hierarchy")
    for frame in clip.frames:
        if len(frame) != nj:
            raise Error("Incomplete SOMA77 pose")
        for j in range(nj):
            var t = frame[j]
            if not isfinite(
                t.q.x + t.q.y + t.q.z + t.q.w + t.p.x + t.p.y + t.p.z
            ):
                raise Error("Take contains a non-finite transform")


def _soma_rest_local(skeleton: MbSkeleton) -> List[MbXform]:
    """Return local transforms for the source T-pose.

    SOMA-30 BVH skeletons store world-aligned T-pose offsets where identity
    local rotations form the T-pose. SOMA-77 skeletons (`soma77_skeleton()` or
    MotionBricks/GEM-X BVH files) store bone offsets in each parent's T-pose-
    oriented local frame (where Spine1 points along +X rather than +Y), so the
    true T-pose applies `orient[parent]^-1 * orient[joint]` per joint.
    """
    var nj = skeleton.num_joints()
    var spine1 = skeleton.joint_index("Spine1")
    if (
        nj == 77
        and spine1 >= 0
        and abs(skeleton.reference[spine1].p.x)
        > abs(skeleton.reference[spine1].p.y)
    ):
        var names = soma78_joint_names()
        var parents = soma78_parents()
        var oq = soma78_t_pose_orient()
        var orient = List[MbQuat](capacity=78)
        for j in range(78):
            orient.append(
                MbQuat(
                    oq[4 * j], oq[4 * j + 1], oq[4 * j + 2], oq[4 * j + 3]
                ).normalized()
            )
        var rest = List[MbXform](capacity=nj)
        for j in range(nj):
            var x = skeleton.reference[j]
            var s = -1
            for k in range(1, 78):
                if names[k] == skeleton.names[j]:
                    s = k
                    break
            if s == 1:
                x.q = orient[1]
            elif s >= 2:
                x.q = (orient[parents[s]].inverse() * orient[s]).normalized()
            rest.append(x)
        return rest^
    return skeleton.reference.copy()


def _vec(v: MbVec3) -> Vec3:
    return Vec3(v.x, v.y, v.z)


def _quat(q: MbQuat) -> Quat:
    return Quat(q.x, q.y, q.z, q.w)


def _basis(across: Vec3, up: Vec3) raises -> Quat:
    var x = across.normalized()
    var z = x.cross(up).normalized()
    if z.length_squared() < 0.9:
        raise Error(
            "Cannot determine rig axes from the hip and spine rest pose"
        )
    var y = z.cross(x)
    return _quat(
        quat_from_basis(
            MbVec3(x.x, x.y, x.z), MbVec3(y.x, y.y, y.z), MbVec3(z.x, z.y, z.z)
        )
    )


def _try_bone(model: NativeModel, name: String) -> Int:
    var matched = -1
    for skin in model.skins:
        for j in skin.joints:
            if j < 0 or j >= len(model.nodes):
                continue
            var parts = model.nodes[j].name.split(":")
            if parts[len(parts) - 1] == name:
                if matched >= 0 and matched != j:
                    return -2  # ambiguous
                matched = j
    return matched


def _bone(model: NativeModel, name: String) raises -> Int:
    var matched = -1
    for skin in model.skins:
        for j in skin.joints:
            if j < 0 or j >= len(model.nodes):
                raise Error("Invalid skin joint")
            var parts = model.nodes[j].name.split(":")
            if parts[len(parts) - 1] == name:
                if matched >= 0 and matched != j:
                    raise Error("Ambiguous Mixamo bone " + name)
                matched = j
    if matched < 0:
        raise Error("Missing Mixamo skin bone " + name)
    return matched


def _candidate_bone_names(
    soma_name: String, aliases: Dict[String, String]
) -> List[String]:
    """Return ordered candidate target bone names across Mixamo, SOMA, VRM, and UE naming."""
    var cands = List[String]()
    if soma_name in aliases:
        try:
            cands.append(aliases[soma_name])
        except:
            pass
    if soma_name == "Hips":
        cands.extend([String("Hips"), String("pelvis"), String("hips")])
    elif soma_name == "Spine1":
        cands.extend([String("Spine"), String("Spine1"), String("spine_01"), String("spine")])
    elif soma_name == "Spine2":
        cands.extend([String("Spine1"), String("Spine2"), String("spine_02"), String("chest")])
    elif soma_name == "Chest":
        cands.extend([String("Spine2"), String("Chest"), String("spine_03"), String("upperChest")])
    elif soma_name == "Neck1":
        cands.extend([String("Neck"), String("Neck1"), String("neck_01"), String("neck")])
    elif soma_name == "Head":
        cands.extend([String("Head"), String("head")])
    elif soma_name.endswith("Shin"):
        cands.append(soma_name.replace("Shin", "Leg"))
        cands.append(soma_name)
    elif soma_name.endswith("Leg"):
        cands.append(soma_name.replace("Leg", "UpLeg"))
        cands.append(soma_name)
    else:
        cands.append(soma_name)
    return cands^


def _try_mapped_bone(
    model: NativeModel, soma_name: String, aliases: Dict[String, String]
) -> Int:
    var cands = _candidate_bone_names(soma_name, aliases)
    for ci in range(len(cands)):
        var idx = _try_bone(model, cands[ci])
        if idx >= 0:
            return idx
    return -1


def mapped_bone(
    model: NativeModel, soma_name: String, aliases: Dict[String, String]
) raises -> Int:
    var target = soma_name.copy()
    if soma_name in aliases:
        target = aliases[soma_name]
    elif soma_name == "Spine1":
        target = "Spine"
    elif soma_name == "Spine2":
        target = "Spine1"
    elif soma_name == "Chest":
        target = "Spine2"
    elif soma_name == "Neck1":
        target = "Neck"
    elif soma_name.endswith("Shin"):
        target = soma_name.replace("Shin", "Leg")
    elif soma_name.endswith("Leg"):
        target = soma_name.replace("Leg", "UpLeg")
    var idx = _try_bone(model, target)
    if idx >= 0:
        return idx
    var alt = _try_mapped_bone(model, soma_name, aliases)
    if alt >= 0:
        return alt
    return _bone(model, target)


def _orthonormal_rot_from_mat(m_col0: Vec3, m_col1: Vec3, m_col2: Vec3) -> Quat:
    var x = m_col0.normalized()
    if x.length_squared() < Float32(1.0e-6):
        return Quat.identity()
    var y = (m_col1 - x * m_col1.dot(x)).normalized()
    if y.length_squared() < Float32(1.0e-6):
        return Quat.identity()
    var z = x.cross(y).normalized()
    if z.dot(m_col2) < Float32(0.0):
        z = Vec3(-z.x, -z.y, -z.z)
    return _quat(
        quat_from_basis(
            MbVec3(x.x, x.y, x.z),
            MbVec3(y.x, y.y, y.z),
            MbVec3(z.x, z.y, z.z),
        )
    )


def _compute_target_rest_pose(
    mut model: NativeModel,
) raises -> Tuple[List[Quat], List[Vec3], List[Vec3]]:
    """Compute world rest rotations, positions, and accumulated scales (supports matrix & non-unit scale rigs)."""
    model.ensure_parents()
    var n_nodes = len(model.nodes)
    var has_any_non_unit = False
    for n in range(n_nodes):
        if model.nodes[n].has_matrix or (model.nodes[n].base_scale - Vec3(1, 1, 1)).length() > Float32(1.0e-4):
            has_any_non_unit = True
            break

    var dr = List[Quat](length=n_nodes, fill=Quat())
    var dp = List[Vec3](length=n_nodes, fill=Vec3())
    var ds = List[Vec3](length=n_nodes, fill=Vec3(1.0, 1.0, 1.0))

    if not has_any_non_unit:
        for n in model.topo_order:
            var p = model.parents[n]
            var parent_rot = Quat() if p < 0 else dr[p]
            dr[n] = parent_rot.multiply(model.nodes[n].base_rotation).normalized()
            dp[n] = parent_rot.rotate(model.nodes[n].base_translation) + (
                Vec3() if p < 0 else dp[p]
            )
        return (dr^, dp^, ds^)

    # Reset working TRS to base pose so `global_transforms()` evaluates the rest pose
    var saved_t = List[Vec3](capacity=n_nodes)
    var saved_r = List[Quat](capacity=n_nodes)
    var saved_s = List[Vec3](capacity=n_nodes)
    for n in range(n_nodes):
        saved_t.append(model.nodes[n].translation)
        saved_r.append(model.nodes[n].rotation)
        saved_s.append(model.nodes[n].scale)
        model.nodes[n].translation = model.nodes[n].base_translation
        model.nodes[n].rotation = model.nodes[n].base_rotation
        model.nodes[n].scale = model.nodes[n].base_scale

    var globals = model.global_transforms()
    for n in range(n_nodes):
        ref m = globals[n]
        dp[n] = Vec3(m.at(0, 3), m.at(1, 3), m.at(2, 3))
        var c0 = Vec3(m.at(0, 0), m.at(1, 0), m.at(2, 0))
        var c1 = Vec3(m.at(0, 1), m.at(1, 1), m.at(2, 1))
        var c2 = Vec3(m.at(0, 2), m.at(1, 2), m.at(2, 2))
        var sx = max(Float32(1.0e-4), c0.length())
        var sy = max(Float32(1.0e-4), c1.length())
        var sz = max(Float32(1.0e-4), c2.length())
        ds[n] = Vec3(sx, sy, sz)
        dr[n] = _orthonormal_rot_from_mat(c0, c1, c2)
        model.nodes[n].translation = saved_t[n]
        model.nodes[n].rotation = saved_r[n]
        model.nodes[n].scale = saved_s[n]

    return (dr^, dp^, ds^)


def retarget_soma(
    clip: MbClip,
    mut model: NativeModel,
    aliases: Dict[String, String] = Dict[String, String](),
    stage_origin: Bool = False,
) raises -> NativeAnimation:
    """Author local rotation tracks and one hip translation track using both rest poses.
    """
    if clip.skeleton.num_joints() == 77:
        _validate_soma77_take(clip)
    else:
        validate_take(clip)
    model.ensure_parents()
    var src_names: List[String] = [
        "Hips",
        "Spine1",
        "Spine2",
        "Chest",
        "Neck1",
        "Head",
    ]
    # A guide supplies the direction to a child joint and preserves the source twist.
    var guides: List[Int] = [-1, 2, 3, 4, 5, -1]
    for s in [String("Left"), String("Right")]:
        var start = len(src_names)
        for name in [
            String("Shoulder"),
            String("Arm"),
            String("ForeArm"),
            String("Hand"),
            String("Leg"),
            String("Shin"),
            String("Foot"),
            String("ToeBase"),
        ]:
            src_names.append(s + name)
        for k in range(8):
            guides.append(-1 if k == 3 or k == 7 else start + k + 1)
    for name in aliases.keys():
        if name not in src_names:
            raise Error("Unknown SOMA source bone " + name)
    var src = List[Int]()
    var dst = List[Int]()
    var map_index = List[Int](length=len(model.nodes), fill=-1)
    for k in range(len(src_names)):
        var j = clip.skeleton.joint_index(src_names[k])
        if j < 0:
            raise Error("Missing SOMA joint " + src_names[k])
        src.append(j)
        var bone = mapped_bone(model, src_names[k], aliases)
        if bone in dst:
            raise Error("Duplicate destination bone for " + src_names[k])
        dst.append(bone)
        map_index[dst[k]] = k
    var rest_local = _soma_rest_local(clip.skeleton)
    var sr = world_pose(
        clip.skeleton, rest_local, MbXform.identity()
    )
    var dr = List[Quat](length=len(model.nodes), fill=Quat())
    var dp = List[Vec3](length=len(model.nodes), fill=Vec3())
    for n in model.topo_order:
        var p = model.parents[n]
        var parent_rot = Quat() if p < 0 else dr[p]
        dr[n] = parent_rot.multiply(model.nodes[n].base_rotation).normalized()
        dp[n] = parent_rot.rotate(model.nodes[n].base_translation) + (
            Vec3() if p < 0 else dp[p]
        )
    for n in dst:
        var j = n
        var ancestors = 0
        while j >= 0:
            ancestors += 1
            if ancestors > len(model.nodes):
                raise Error("Cyclic target bone hierarchy")
            if (
                model.nodes[j].has_matrix
                or (model.nodes[j].base_scale - Vec3(1, 1, 1)).length() > 0.0001
            ):
                raise Error(
                    "Apply rig scale and convert matrix nodes to TRS before"
                    " retargeting"
                )
            j = model.parents[j]
    var hips = dst[0]
    var left = src_names.index("LeftLeg")
    var right = src_names.index("RightLeg")
    var axes = _basis(
        dp[dst[left]] - dp[dst[right]], dp[dst[4]] - dp[hips]
    ).multiply(
        _basis(
            _vec(sr[src[left]].p - sr[src[right]].p),
            _vec(sr[src[4]].p - sr[src[0]].p),
        ).conjugate()
    )
    var target_leg: Float32 = 0
    var source_leg: Float32 = 0
    for k in [left, right]:
        for i in range(k, k + 2):
            target_leg += (dp[dst[i + 1]] - dp[dst[i]]).length()
            source_leg += (sr[src[i + 1]].p - sr[src[i]].p).length()
    if min(source_leg, target_leg) < 0.0001:
        raise Error("Degenerate leg lengths in retarget rig")
    var scale = target_leg / source_leg
    var floor = min(sr[src[left + 3]].p.y, sr[src[right + 3]].p.y)
    var rest_height = sr[src[0]].p.y - floor
    var anchor = clip.frames[0][src[0]].p
    if stage_origin:
        anchor = MbVec3(0, 0, 0)
    var anim = NativeAnimation()
    anim.name = "Retargeted take"
    anim.duration = clip.duration()
    for k in range(len(src) + 1):
        var channel = NativeChannel()
        channel.node = hips if k == len(src) else dst[k]
        channel.path = 0 if k == len(src) else 1
        anim.channels.append(channel^)
    var world = dr.copy()
    for f in range(clip.num_frames()):
        var pose = world_pose(clip.skeleton, clip.frames[f], MbXform.identity())
        var t = Float32(f) / clip.sample_rate
        for n in model.topo_order:
            var p = model.parents[n]
            var parent_rot = Quat() if p < 0 else world[p]
            var k = map_index[n]
            if k < 0:
                world[n] = parent_rot.multiply(model.nodes[n].base_rotation)
                continue
            var j = src[k]
            var delta = (
                axes.multiply(_quat(pose[j].q))
                .multiply(_quat(sr[j].q).conjugate())
                .multiply(axes.conjugate())
            )
            var g = guides[k]
            if g >= 0:
                var actual = delta.rotate(dp[dst[g]] - dp[n])
                var desired = axes.rotate(_vec(pose[src[g]].p - pose[j].p))
                delta = shortest_arc_quat(actual, desired).multiply(delta)
            world[n] = delta.multiply(dr[n]).normalized()
            var local = parent_rot.conjugate().multiply(world[n]).normalized()
            ref ch = anim.channels[k]
            var i = len(ch.values) - 4
            if (
                i >= 0
                and local.x * ch.values[i]
                + local.y * ch.values[i + 1]
                + local.z * ch.values[i + 2]
                + local.w * ch.values[i + 3]
                < 0
            ):
                local = Quat(-local.x, -local.y, -local.z, -local.w)
            ch.times.append(t)
            ch.values.extend([local.x, local.y, local.z, local.w])
        var h = pose[src[0]].p
        var travel = (
            axes.rotate(Vec3(h.x - anchor.x, h.y - rest_height, h.z - anchor.z))
            * scale
        )
        var parent = model.parents[hips]
        var pos = model.nodes[hips].base_translation + (
            dr[parent].conjugate().rotate(travel) if parent >= 0 else travel
        )
        anim.channels[len(src)].times.append(t)
        anim.channels[len(src)].values.extend([pos.x, pos.y, pos.z])
    return anim^


# ---------------------------------------------------------------------------
# Two-Pass Contact-Preserving IK Retargeting (Feet, Hands, Fingers, Any Scale)
# ---------------------------------------------------------------------------


struct IkRetargetConfig(Copyable, ImplicitlyCopyable, Movable):
    """Configuration for two-pass contact-preserving humanoid IK retargeting."""

    var stage_origin: Bool
    var preserve_contacts: Bool
    var lock_hands: Bool
    var include_fingers: Bool
    var ground_y: Float32
    var foot_lock_strength: Float32
    var hand_lock_strength: Float32
    var contact_fade_frames: Int
    var auto_detect_contacts_if_missing: Bool

    def __init__(
        out self,
        stage_origin: Bool = False,
        preserve_contacts: Bool = True,
        lock_hands: Bool = True,
        include_fingers: Bool = True,
        ground_y: Float32 = Float32(0.0),
        foot_lock_strength: Float32 = Float32(0.95),
        hand_lock_strength: Float32 = Float32(0.85),
        contact_fade_frames: Int = 3,
        auto_detect_contacts_if_missing: Bool = True,
    ):
        self.stage_origin = stage_origin
        self.preserve_contacts = preserve_contacts
        self.lock_hands = lock_hands
        self.include_fingers = include_fingers
        self.ground_y = ground_y
        self.foot_lock_strength = foot_lock_strength
        self.hand_lock_strength = hand_lock_strength
        self.contact_fade_frames = contact_fade_frames
        self.auto_detect_contacts_if_missing = auto_detect_contacts_if_missing


struct IkRetargetResult(Copyable, Movable):
    """Retargeted `NativeAnimation` plus contact-preservation & mapping telemetry."""

    var anim: NativeAnimation
    var core_bones_mapped: Int
    var fingers_mapped: Int
    var foot_contacts_locked: Int
    var hand_contacts_locked: Int
    var foot_slide_before_cm: Float32
    var foot_slide_after_cm: Float32

    def __init__(out self):
        self.anim = NativeAnimation()
        self.core_bones_mapped = 0
        self.fingers_mapped = 0
        self.foot_contacts_locked = 0
        self.hand_contacts_locked = 0
        self.foot_slide_before_cm = Float32(0.0)
        self.foot_slide_after_cm = Float32(0.0)


def _intervals_from_contact_flags(
    flags: List[Bool],
    positions: List[Vec3],
    is_left: Bool,
    is_palm: Bool,
) -> List[ContactInterval]:
    var out = List[ContactInterval]()
    var n = min(len(flags), len(positions))
    var start = -1
    for i in range(n + 1):
        var active = flags[i] if i < n else False
        if active and start < 0:
            start = i
        elif (not active) and start >= 0:
            var end = i - 1
            var sum_p = Vec3()
            var cnt = end - start + 1
            for f in range(start, end + 1):
                sum_p = sum_p + positions[f]
            var anchor = sum_p * (Float32(1.0) / Float32(max(1, cnt)))
            out.append(ContactInterval(start, end, anchor, is_left, is_palm))
            start = -1
    return out^


def _fk_target_positions(
    model: NativeModel,
    world_rot: List[Quat],
    hips_node: Int,
    hips_local_t: Vec3,
    rest_scale: List[Vec3],
) -> List[Vec3]:
    var n_nodes = len(model.nodes)
    var wp = List[Vec3](length=n_nodes, fill=Vec3())
    for n in model.topo_order:
        var p = model.parents[n]
        var lt = hips_local_t if n == hips_node else model.nodes[n].base_translation
        if p < 0:
            wp[n] = lt
        else:
            var ps = rest_scale[p]
            var scaled = Vec3(lt.x * ps.x, lt.y * ps.y, lt.z * ps.z)
            wp[n] = wp[p] + world_rot[p].rotate(scaled)
    return wp^


def _apply_target_two_bone_ik(
    upper_n: Int,
    mid_n: Int,
    tip_n: Int,
    target_tip: Vec3,
    wp: List[Vec3],
    mut world_rot: List[Quat],
):
    var p_u = wp[upper_n]
    var p_m = wp[mid_n]
    var p_t = wp[tip_n]
    if (target_tip - p_t).length_squared() <= Float32(1.0e-10):
        return
    var sol = solve_two_bone_leg_cleanup(p_u, p_m, p_t, target_tip)
    var new_m = sol[0]
    var new_t = sol[1]
    var old_upper = p_m - p_u
    var new_upper = new_m - p_u
    var old_lower = p_t - p_m
    var new_lower = new_t - new_m
    if (
        old_upper.length_squared() < Float32(1.0e-8)
        or new_upper.length_squared() < Float32(1.0e-8)
        or old_lower.length_squared() < Float32(1.0e-8)
        or new_lower.length_squared() < Float32(1.0e-8)
    ):
        return
    var dq_u = shortest_arc_quat(old_upper, new_upper)
    world_rot[upper_n] = dq_u.multiply(world_rot[upper_n]).normalized()
    var rot_lower = dq_u.rotate(old_lower)
    var dq_m = shortest_arc_quat(rot_lower, new_lower)
    var w_mid_after_u = dq_u.multiply(world_rot[mid_n]).normalized()
    world_rot[mid_n] = dq_m.multiply(w_mid_after_u).normalized()


def ik_retarget(
    clip: MbClip,
    mut model: NativeModel,
    aliases: Dict[String, String] = Dict[String, String](),
    cfg: IkRetargetConfig = IkRetargetConfig(),
) raises -> IkRetargetResult:
    """Two-pass contact-preserving IK retargeting from SOMA-30/77 onto arbitrary humanoid rigs.

    Pass 1 performs proportion-scaled FK with child guide vectors (including optional 30-bone
    finger chains and matrix/non-unit-scale target rigs). Pass 2 preserves planted foot and hand
    contacts via target-space anchor locking, minimum pelvis drop, and exact 2-bone limb IK so
    characters of differing leg/arm proportions stay grounded without foot skate or floor clipping.
    """
    if clip.skeleton.num_joints() == 77:
        _validate_soma77_take(clip)
    else:
        validate_take(clip)
    var rest_tuple = _compute_target_rest_pose(model)
    var dr = rest_tuple[0].copy()
    var dp = rest_tuple[1].copy()
    var ds = rest_tuple[2].copy()

    # Core 22 humanoid joints
    var src_names: List[String] = [
        "Hips",
        "Spine1",
        "Spine2",
        "Chest",
        "Neck1",
        "Head",
    ]
    var guides: List[Int] = [-1, 2, 3, 4, 5, -1]
    for s in [String("Left"), String("Right")]:
        var start = len(src_names)
        for name in [
            String("Shoulder"),
            String("Arm"),
            String("ForeArm"),
            String("Hand"),
            String("Leg"),
            String("Shin"),
            String("Foot"),
            String("ToeBase"),
        ]:
            src_names.append(s + name)
        for k in range(8):
            guides.append(-1 if k == 3 or k == 7 else start + k + 1)

    var src = List[Int]()
    var dst = List[Int]()
    var n_nodes = len(model.nodes)
    var map_index = List[Int](length=n_nodes, fill=-1)
    for k in range(len(src_names)):
        var j = clip.skeleton.joint_index(src_names[k])
        if j < 0:
            raise Error("Missing SOMA joint " + src_names[k])
        src.append(j)
        var bone = mapped_bone(model, src_names[k], aliases)
        if bone in dst:
            raise Error("Duplicate destination bone for " + src_names[k])
        dst.append(bone)
        map_index[bone] = k

    var out = IkRetargetResult()
    out.core_bones_mapped = len(src)

    # Optional 30 finger bones (Thumb/Index/Middle/Ring/Pinky 1..3 per hand) when present in both rigs
    if cfg.include_fingers:
        var finger_groups: List[String] = [
            "Thumb", "Index", "Middle", "Ring", "Pinky",
        ]
        for s in [String("Left"), String("Right")]:
            for fi in range(len(finger_groups)):
                var base_idx = len(src)
                var mapped_chain = List[Int]()
                for ph in range(1, 4):
                    var fname = s + "Hand" + finger_groups[fi] + String(ph)
                    var sj = clip.skeleton.joint_index(fname)
                    if sj < 0:
                        mapped_chain.append(-1)
                        continue
                    var dj = _try_mapped_bone(model, fname, aliases)
                    if dj < 0 or map_index[dj] >= 0:
                        mapped_chain.append(-1)
                        continue
                    var k_new = len(src)
                    src_names.append(fname)
                    src.append(sj)
                    dst.append(dj)
                    guides.append(-1)
                    map_index[dj] = k_new
                    mapped_chain.append(k_new)
                    out.fingers_mapped += 1
                # Link guide along consecutive mapped phalanges
                for ph in range(2):
                    if mapped_chain[ph] >= 0 and mapped_chain[ph + 1] >= 0:
                        guides[mapped_chain[ph]] = mapped_chain[ph + 1]
                _ = base_idx

    var rest_local = _soma_rest_local(clip.skeleton)
    var sr = world_pose(clip.skeleton, rest_local, MbXform.identity())
    var hips = dst[0]
    var l_leg_k = src_names.index("LeftLeg")
    var r_leg_k = src_names.index("RightLeg")
    var l_arm_k = src_names.index("LeftArm")
    var r_arm_k = src_names.index("RightArm")

    var axes = _basis(
        dp[dst[l_leg_k]] - dp[dst[r_leg_k]], dp[dst[4]] - dp[hips]
    ).multiply(
        _basis(
            _vec(sr[src[l_leg_k]].p - sr[src[r_leg_k]].p),
            _vec(sr[src[4]].p - sr[src[0]].p),
        ).conjugate()
    )

    var target_leg: Float32 = 0.0
    var source_leg: Float32 = 0.0
    for k in [l_leg_k, r_leg_k]:
        for i in range(k, k + 2):
            target_leg += (dp[dst[i + 1]] - dp[dst[i]]).length()
            source_leg += (sr[src[i + 1]].p - sr[src[i]].p).length()
    if min(source_leg, target_leg) < Float32(1.0e-4):
        raise Error("Degenerate leg lengths in retarget rig")
    var scale = target_leg / source_leg
    var src_floor = min(sr[src[l_leg_k + 3]].p.y, sr[src[r_leg_k + 3]].p.y)
    var src_rest_height = sr[src[0]].p.y - src_floor
    var anchor = clip.frames[0][src[0]].p
    if cfg.stage_origin:
        anchor = MbVec3(0, 0, 0)

    # Target rest ankle height above target rest toe/sole floor
    var dst_rest_floor = min(dp[dst[l_leg_k + 3]].y, dp[dst[r_leg_k + 3]].y)
    var l_ankle_sole_h = max(Float32(0.0), dp[dst[l_leg_k + 2]].y - dst_rest_floor)
    var r_ankle_sole_h = max(Float32(0.0), dp[dst[r_leg_k + 2]].y - dst_rest_floor)

    var nf = clip.num_frames()
    var fps = clip.sample_rate if (isfinite(clip.sample_rate) and clip.sample_rate > Float32(0.0)) else Float32(30.0)

    # -----------------------------------------------------------------------
    # Pass 1: Proportion-scaled FK across all frames (core + optional fingers)
    # -----------------------------------------------------------------------
    var frame_world_rots = List[List[Quat]](capacity=nf)
    var frame_hips_local = List[Vec3](capacity=nf)
    var lf_track = List[Vec3](capacity=nf)
    var rf_track = List[Vec3](capacity=nf)
    var lh_track = List[Vec3](capacity=nf)
    var rh_track = List[Vec3](capacity=nf)

    var l_leg_n = dst[l_leg_k]
    var l_shin_n = dst[l_leg_k + 1]
    var l_foot_n = dst[l_leg_k + 2]
    var r_leg_n = dst[r_leg_k]
    var r_shin_n = dst[r_leg_k + 1]
    var r_foot_n = dst[r_leg_k + 2]
    var l_arm_n = dst[l_arm_k]
    var l_fore_n = dst[l_arm_k + 1]
    var l_hand_n = dst[l_arm_k + 2]
    var r_arm_n = dst[r_arm_k]
    var r_fore_n = dst[r_arm_k + 1]
    var r_hand_n = dst[r_arm_k + 2]
    var hips_parent = model.parents[hips]

    for f in range(nf):
        var pose = world_pose(clip.skeleton, clip.frames[f], MbXform.identity())
        var world = dr.copy()
        for n in model.topo_order:
            var p = model.parents[n]
            var parent_rot = Quat() if p < 0 else world[p]
            var k = map_index[n]
            if k < 0:
                world[n] = parent_rot.multiply(model.nodes[n].base_rotation).normalized()
                continue
            var j = src[k]
            var delta = (
                axes.multiply(_quat(pose[j].q))
                .multiply(_quat(sr[j].q).conjugate())
                .multiply(axes.conjugate())
            )
            var g = guides[k]
            if g >= 0:
                var actual = delta.rotate(dp[dst[g]] - dp[n])
                var desired = axes.rotate(_vec(pose[src[g]].p - pose[j].p))
                if actual.length_squared() > Float32(1.0e-8) and desired.length_squared() > Float32(1.0e-8):
                    delta = shortest_arc_quat(actual, desired).multiply(delta)
            world[n] = delta.multiply(dr[n]).normalized()

        var h = pose[src[0]].p
        var travel = (
            axes.rotate(Vec3(h.x - anchor.x, h.y - src_rest_height, h.z - anchor.z))
            * scale
        )
        var hip_local_t: Vec3
        if hips_parent >= 0:
            var inv_ps = Vec3(
                Float32(1.0) / max(Float32(1.0e-4), ds[hips_parent].x),
                Float32(1.0) / max(Float32(1.0e-4), ds[hips_parent].y),
                Float32(1.0) / max(Float32(1.0e-4), ds[hips_parent].z),
            )
            var loc_tr = dr[hips_parent].conjugate().rotate(travel)
            hip_local_t = model.nodes[hips].base_translation + Vec3(
                loc_tr.x * inv_ps.x, loc_tr.y * inv_ps.y, loc_tr.z * inv_ps.z
            )
        else:
            hip_local_t = model.nodes[hips].base_translation + travel

        var wp = _fk_target_positions(model, world, hips, hip_local_t, ds)
        lf_track.append(wp[l_foot_n])
        rf_track.append(wp[r_foot_n])
        lh_track.append(wp[l_hand_n])
        rh_track.append(wp[r_hand_n])
        frame_world_rots.append(world^)
        frame_hips_local.append(hip_local_t)

    # -----------------------------------------------------------------------
    # Pass 2: Contact-Preserving Target-Space IK (Feet + Optional Hands)
    # -----------------------------------------------------------------------
    if cfg.preserve_contacts and nf >= 2:
        var l_ivs: List[ContactInterval]
        var r_ivs: List[ContactInterval]
        if len(clip.left_foot_contacts) == nf or len(clip.right_foot_contacts) == nf:
            l_ivs = _intervals_from_contact_flags(clip.left_foot_contacts, lf_track, True, False)
            r_ivs = _intervals_from_contact_flags(clip.right_foot_contacts, rf_track, False, False)
        elif cfg.auto_detect_contacts_if_missing:
            l_ivs = detect_contact_intervals(
                lf_track, fps, cfg.ground_y + l_ankle_sole_h, Float32(0.08), Float32(0.25), 2, True, False
            )
            r_ivs = detect_contact_intervals(
                rf_track, fps, cfg.ground_y + r_ankle_sole_h, Float32(0.08), Float32(0.25), 2, False, False
            )
        else:
            l_ivs = List[ContactInterval]()
            r_ivs = List[ContactInterval]()

        var lh_ivs = (
            _intervals_from_contact_flags(clip.left_hand_contacts, lh_track, True, True)
            if (cfg.lock_hands and len(clip.left_hand_contacts) == nf)
            else List[ContactInterval]()
        )
        var rh_ivs = (
            _intervals_from_contact_flags(clip.right_hand_contacts, rh_track, False, True)
            if (cfg.lock_hands and len(clip.right_hand_contacts) == nf)
            else List[ContactInterval]()
        )

        out.foot_contacts_locked = len(l_ivs) + len(r_ivs)
        out.hand_contacts_locked = len(lh_ivs) + len(rh_ivs)

        # Measure pre-IK target foot slide
        var nl = len(l_ivs)
        var nr = len(r_ivs)
        if nl + nr > 0:
            var sl = measure_foot_slide_cm(lf_track, l_ivs) if nl > 0 else Float32(0.0)
            var sr_cm = measure_foot_slide_cm(rf_track, r_ivs) if nr > 0 else Float32(0.0)
            out.foot_slide_before_cm = (sl * Float32(nl) + sr_cm * Float32(nr)) / Float32(nl + nr)

        var lf_locked = lock_contact_positions(
            lf_track, l_ivs, cfg.ground_y + l_ankle_sole_h, cfg.foot_lock_strength, cfg.contact_fade_frames, True
        )
        var rf_locked = lock_contact_positions(
            rf_track, r_ivs, cfg.ground_y + r_ankle_sole_h, cfg.foot_lock_strength, cfg.contact_fade_frames, True
        )
        var lh_locked = lock_contact_positions(
            lh_track, lh_ivs, Float32(0.0), cfg.hand_lock_strength, cfg.contact_fade_frames, False
        )
        var rh_locked = lock_contact_positions(
            rh_track, rh_ivs, Float32(0.0), cfg.hand_lock_strength, cfg.contact_fade_frames, False
        )

        var l_upper_len = (dp[l_shin_n] - dp[l_leg_n]).length()
        var l_lower_len = (dp[l_foot_n] - dp[l_shin_n]).length()
        var r_upper_len = (dp[r_shin_n] - dp[r_leg_n]).length()
        var r_lower_len = (dp[r_foot_n] - dp[r_shin_n]).length()
        var l_max_reach = l_upper_len + l_lower_len - Float32(0.002)
        var r_max_reach = r_upper_len + r_lower_len - Float32(0.002)

        var lf_after = List[Vec3](capacity=nf)
        var rf_after = List[Vec3](capacity=nf)

        for f in range(nf):
            var wp = _fk_target_positions(model, frame_world_rots[f], hips, frame_hips_local[f], ds)
            # Minimum downward pelvis drop when a locked stance foot exceeds full leg reach
            var drop = Float32(0.0)
            if len(l_ivs) > 0:
                var dl = (lf_locked[f] - wp[l_leg_n]).length()
                if dl > l_max_reach and l_max_reach > Float32(0.05):
                    drop = max(drop, min(Float32(0.18), dl - l_max_reach + Float32(0.005)))
            if len(r_ivs) > 0:
                var dr_len = (rf_locked[f] - wp[r_leg_n]).length()
                if dr_len > r_max_reach and r_max_reach > Float32(0.05):
                    drop = max(drop, min(Float32(0.18), dr_len - r_max_reach + Float32(0.005)))
            if drop > Float32(1.0e-5):
                var world_drop = Vec3(Float32(0.0), -drop, Float32(0.0))
                if hips_parent >= 0:
                    var inv_ps = Vec3(
                        Float32(1.0) / max(Float32(1.0e-4), ds[hips_parent].x),
                        Float32(1.0) / max(Float32(1.0e-4), ds[hips_parent].y),
                        Float32(1.0) / max(Float32(1.0e-4), ds[hips_parent].z),
                    )
                    var ld = dr[hips_parent].conjugate().rotate(world_drop)
                    frame_hips_local[f] = frame_hips_local[f] + Vec3(ld.x * inv_ps.x, ld.y * inv_ps.y, ld.z * inv_ps.z)
                else:
                    frame_hips_local[f] = frame_hips_local[f] + world_drop
                wp = _fk_target_positions(model, frame_world_rots[f], hips, frame_hips_local[f], ds)

            if len(l_ivs) > 0:
                _apply_target_two_bone_ik(l_leg_n, l_shin_n, l_foot_n, lf_locked[f], wp, frame_world_rots[f])
            if len(r_ivs) > 0:
                _apply_target_two_bone_ik(r_leg_n, r_shin_n, r_foot_n, rf_locked[f], wp, frame_world_rots[f])
            if len(lh_ivs) > 0:
                _apply_target_two_bone_ik(l_arm_n, l_fore_n, l_hand_n, lh_locked[f], wp, frame_world_rots[f])
            if len(rh_ivs) > 0:
                _apply_target_two_bone_ik(r_arm_n, r_fore_n, r_hand_n, rh_locked[f], wp, frame_world_rots[f])

            var wp_post = _fk_target_positions(model, frame_world_rots[f], hips, frame_hips_local[f], ds)
            lf_after.append(wp_post[l_foot_n])
            rf_after.append(wp_post[r_foot_n])

        if nl + nr > 0:
            var sl_a = measure_foot_slide_cm(lf_after, l_ivs) if nl > 0 else Float32(0.0)
            var sr_a = measure_foot_slide_cm(rf_after, r_ivs) if nr > 0 else Float32(0.0)
            out.foot_slide_after_cm = (sl_a * Float32(nl) + sr_a * Float32(nr)) / Float32(nl + nr)

    # -----------------------------------------------------------------------
    # Emit hemisphere-continuous NativeAnimation channels
    # -----------------------------------------------------------------------
    var anim = NativeAnimation()
    anim.name = "IK Retargeted take"
    anim.duration = clip.duration()
    for k in range(len(src) + 1):
        var channel = NativeChannel()
        channel.node = hips if k == len(src) else dst[k]
        channel.path = 0 if k == len(src) else 1
        anim.channels.append(channel^)

    for f in range(nf):
        var t = Float32(f) / fps
        ref world = frame_world_rots[f]
        for k in range(len(src)):
            var n = dst[k]
            var p = model.parents[n]
            var parent_rot = Quat() if p < 0 else world[p]
            var local = parent_rot.conjugate().multiply(world[n]).normalized()
            ref ch = anim.channels[k]
            var i = len(ch.values) - 4
            if (
                i >= 0
                and local.x * ch.values[i]
                + local.y * ch.values[i + 1]
                + local.z * ch.values[i + 2]
                + local.w * ch.values[i + 3]
                < Float32(0.0)
            ):
                local = Quat(-local.x, -local.y, -local.z, -local.w)
            ch.times.append(t)
            ch.values.extend([local.x, local.y, local.z, local.w])
        var pos = frame_hips_local[f]
        anim.channels[len(src)].times.append(t)
        anim.channels[len(src)].values.extend([pos.x, pos.y, pos.z])

    out.anim = anim^
    return out^


def retarget_soma_unified(
    clip: MbClip,
    model: NativeModel,
    map_fingers: Bool = True,
    preserve_contacts: Bool = True,
) -> RetargetResult:
    """Unified SOMA/MbClip retargeting entry point delegating to `flint.anim.retarget_ik.retarget_mb_clip_ik`."""
    return retarget_mb_clip_ik(clip, model, map_fingers, preserve_contacts)
