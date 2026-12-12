"""Retarget SOMA-30/SOMA-77 clips onto arbitrary humanoid skins (FK + Unified IK delegation).

Supports:
  - `retarget_soma(...)`: Backwards-compatible proportion-aware FK retargeting (SOMA-30 & SOMA-77).
  - `retarget_soma_unified(...)`: Single production contact-preserving IK retargeting entry point
    delegating to `flint.anim.retarget_ik.retarget_mb_clip_ik` (non-unit rig scales & matrix nodes,
    30-bone finger chains, SOMA rest-pose orientation, and pre-IK `MbClip` contact flags).
"""
from std.collections import Dict, List
from std.math import abs, isfinite, max, min, sqrt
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
from flint.anim.retarget_ik import retarget_mb_clip_ik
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



def retarget_soma_unified(
    clip: MbClip,
    model: NativeModel,
    map_fingers: Bool = True,
    preserve_contacts: Bool = True,
) -> RetargetResult:
    """Unified SOMA/MbClip retargeting entry point delegating to `flint.anim.retarget_ik.retarget_mb_clip_ik`."""
    return retarget_mb_clip_ik(clip, model, map_fingers, preserve_contacts)
