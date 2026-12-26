"""Flint v5 retargeting onto any humanoid rig (`test_flint_v5_retarget_styles.mojo`).

Synthetic skeletons in every supported naming style: Mixamo without the prefix, UE mannequin
(`root` with `ik_foot_root` / `ik_hand_root` branches, twist bones), Rigify deform bones (`DEF-`,
`.001` segments, pelvis / breast stubs), VRM / VRoid (`J_Bip_`, facing -Z, hair chains), VRM
humanoid bone names and UniRig `bone_N` (topology only). Each joint carries an arbitrary bone
frame (bone along local +Y with a pseudo-random roll), so nothing relies on world-aligned joint
frames. Checks:

  1. `detect_humanoid_roles` maps all 21 roles to the expected joints, with the right style and
     method (table / topology), and `role_map_json` exposes it.
  2. `retarget_ik` of a synthetic walk onto each style (T-pose and A-pose rests) keeps limb
     directions (A-pose needs the per-role rest alignment), and foot locks hold.
  3. `retarget_clip_with` (the Studio / MCP `anim.retarget_clip` path) on a NativeModel of each
     style, including an FBX-style `Armature` node (rotation + 0.01 scale) above the root joint:
     the written animation, sampled back through the model's nodes, reproduces the solved pose.
"""
from std.math import abs, sin, cos, sqrt
from std.testing import assert_true, assert_equal
from flint.core.math import Quat, Vec3
from flint.core.ik import shortest_arc_quat
from flint.assets.model import NativeModel, NativeNode, NativeSkin
from flint.anim.retarget import (
    RetargetSkeleton, RetargetClip, detect_humanoid_roles, role_map_json, role_name, style_name, humanoid_name_style,
    skeleton_from_model, ROLE_COUNT, MAP_TABLE, MAP_TOPOLOGY,
    STYLE_MIXAMO, STYLE_UE, STYLE_RIGIFY, STYLE_VRM, STYLE_VRM_HUMANOID, STYLE_UNIRIG, STYLE_SOMA, STYLE_GENERIC,
    R_L_UPPER_ARM, R_L_HAND, R_R_UPPER_ARM, R_R_HAND,
)
from flint.anim.retarget_ik import RetargetIkConfig, RetargetBody, retarget_ik, retarget_report
from flint.ml.make_it_animatable import RetargetClipOptions, retarget_clip_with
from flint.ml.motionbricks import MbClip, MbXform, MbVec3, MbQuat
from test_flint_v5_retarget_ik import humanoid, synthetic_walk


# ------------------------------------------------------------------------------- builder

struct Builder(Movable):
    """World-space joints (name, parent, position) turned into a skeleton with bone frames."""
    var names: List[String]
    var parents: List[Int]
    var pos: List[Vec3]

    def __init__(out self):
        self.names = List[String]()
        self.parents = List[Int]()
        self.pos = List[Vec3]()

    def add(mut self, name: String, parent: Int, p: Vec3) -> Int:
        self.names.append(name)
        self.parents.append(parent)
        self.pos.append(p)
        return len(self.names) - 1

    def skeleton(self, face_neg_z: Bool) -> RetargetSkeleton:
        """Local TRS with each joint's frame = +Y along its first child (pseudo-random roll);
        `face_neg_z` turns the whole rig 180 degrees about Y (VRM 0.x)."""
        var n = len(self.names)
        var flip = Quat.from_axis_angle(Vec3(0, 1, 0), 3.14159265) if face_neg_z else Quat()
        var wp = List[Vec3]()
        for j in range(n):
            wp.append(flip.rotate(self.pos[j]))
        var wr = List[Quat]()
        for j in range(n):
            var child = -1
            for c in range(n):
                if self.parents[c] == j:
                    child = c
                    break
            var d = (wp[child] - wp[j]) if child >= 0 else (wp[j] - wp[self.parents[j]] if self.parents[j] >= 0 else Vec3(0, 1, 0))
            var l = d.length()
            var q = shortest_arc_quat(Vec3(0, 1, 0), d * (1.0 / l)) if l > 1e-6 else Quat()
            var roll = Quat.from_axis_angle(Vec3(0, 1, 0), Float32(j * 37 % 360) * 0.017453292)
            wr.append(q.multiply(roll).normalized())
        var s = RetargetSkeleton()
        for j in range(n):
            var p = self.parents[j]
            if p < 0:
                _ = s.add(self.names[j], -1, wp[j], wr[j])
            else:
                var inv = wr[p].conjugate()
                _ = s.add(self.names[j], p, inv.rotate(wp[j] - wp[p]), inv.multiply(wr[j]).normalized())
        return s^


def _arm_dir(a_pose: Bool, side: Float32) -> Vec3:
    if a_pose:
        return Vec3(side * 0.7071068, -0.7071068, 0)
    return Vec3(side, 0, 0)


def styled(style: Int, a_pose: Bool) -> RetargetSkeleton:
    """A humanoid (hips 0.95 m, facing +Z, left = +X) named in `style`."""
    var b = Builder()
    var hips_p = Vec3(0, 0.95, 0)
    var hips: Int
    var spine: Int
    var chest: Int
    var head: Int
    if style == STYLE_UE:
        var root = b.add("root", -1, Vec3(0, 0, 0))
        var ikf = b.add("ik_foot_root", root, Vec3(0, 0, 0))
        _ = b.add("ik_foot_l", ikf, Vec3(0.1, 0.1, 0))
        _ = b.add("ik_foot_r", ikf, Vec3(-0.1, 0.1, 0))
        var ikh = b.add("ik_hand_root", root, Vec3(0, 0, 0))
        var gun = b.add("ik_hand_gun", ikh, Vec3(0.6, 1.0, 0))
        _ = b.add("ik_hand_l", gun, Vec3(0.7, 1.0, 0))
        _ = b.add("ik_hand_r", gun, Vec3(-0.7, 1.0, 0))
        hips = b.add("pelvis", root, hips_p)
        spine = b.add("spine_01", hips, Vec3(0, 1.05, 0))
        var s2 = b.add("spine_02", spine, Vec3(0, 1.17, 0))
        chest = b.add("spine_03", s2, Vec3(0, 1.3, 0))
        var neck = b.add("neck_01", chest, Vec3(0, 1.5, 0))
        head = b.add("head", neck, Vec3(0, 1.6, 0))
    elif style == STYLE_RIGIFY:
        hips = b.add("DEF-spine", -1, hips_p)
        _ = b.add("DEF-pelvis.L", hips, Vec3(0.02, 0.97, 0.05))
        _ = b.add("DEF-pelvis.R", hips, Vec3(-0.02, 0.97, 0.05))
        spine = b.add("DEF-spine.001", hips, Vec3(0, 1.05, 0))
        var s2 = b.add("DEF-spine.002", spine, Vec3(0, 1.17, 0))
        chest = b.add("DEF-spine.003", s2, Vec3(0, 1.3, 0))
        _ = b.add("DEF-breast.L", chest, Vec3(0.1, 1.35, 0.08))
        _ = b.add("DEF-breast.R", chest, Vec3(-0.1, 1.35, 0.08))
        var neck = b.add("DEF-spine.004", chest, Vec3(0, 1.5, 0))
        var n2 = b.add("DEF-spine.005", neck, Vec3(0, 1.55, 0))
        head = b.add("DEF-spine.006", n2, Vec3(0, 1.6, 0))
    elif style == STYLE_VRM:
        hips = b.add("J_Bip_C_Hips", -1, hips_p)
        spine = b.add("J_Bip_C_Spine", hips, Vec3(0, 1.05, 0))
        var c1 = b.add("J_Bip_C_Chest", spine, Vec3(0, 1.17, 0))
        chest = b.add("J_Bip_C_UpperChest", c1, Vec3(0, 1.3, 0))
        var neck = b.add("J_Bip_C_Neck", chest, Vec3(0, 1.5, 0))
        head = b.add("J_Bip_C_Head", neck, Vec3(0, 1.6, 0))
        _ = b.add("J_Adj_L_FaceEye", head, Vec3(0.03, 1.66, 0.08))
        var h1 = b.add("J_Sec_Hair1_01", head, Vec3(0, 1.75, -0.08))
        var h2 = b.add("J_Sec_Hair2_01", h1, Vec3(0, 1.6, -0.12))
        var h3 = b.add("J_Sec_Hair3_01", h2, Vec3(0, 1.45, -0.14))
        _ = b.add("J_Sec_Hair4_01", h3, Vec3(0, 1.3, -0.15))
    else:
        var nm = _plain_names(style)
        hips = b.add(nm[0], -1, hips_p)
        spine = b.add(nm[1], hips, Vec3(0, 1.05, 0))
        var s2 = b.add(nm[2], spine, Vec3(0, 1.17, 0))
        chest = b.add(nm[3], s2, Vec3(0, 1.3, 0))
        var neck = b.add(nm[4], chest, Vec3(0, 1.5, 0))
        head = b.add(nm[5], neck, Vec3(0, 1.6, 0))
        if nm[6].byte_length() > 0:
            _ = b.add(nm[6], head, Vec3(0, 1.8, 0))
    for side in range(2):
        var sx = Float32(1) if side == 0 else Float32(-1)
        var d = _arm_dir(a_pose, sx)
        var sh_p = Vec3(sx * 0.04, 1.45, 0)
        var ua_p = Vec3(sx * 0.17, 1.45, 0)
        var la_p = ua_p + d * 0.28
        var ha_p = la_p + d * 0.25
        var fi_p = ha_p + d * 0.08
        var an = _arm_names(style, side)
        var sh = b.add(an[0], chest, sh_p)
        var ua = b.add(an[1], sh, ua_p)
        var la_parent = ua
        if an[5].byte_length() > 0:  # twist / segment between upper and lower arm
            var tw = b.add(an[5], ua, ua_p + d * 0.14)
            if style == STYLE_RIGIFY:
                la_parent = tw
        var la = b.add(an[2], la_parent, la_p)
        var ha_parent = la
        if style == STYLE_RIGIFY:
            ha_parent = b.add(an[2] + ".001", la, la_p + d * 0.12)
        var ha = b.add(an[3], ha_parent, ha_p)
        _ = b.add(an[4], ha, fi_p)
        _ = b.add(an[4] + "_b", ha, fi_p + Vec3(0, 0, 0.02))
    for side in range(2):
        var sx = Float32(1) if side == 0 else Float32(-1)
        var ln = _leg_names(style, side)
        var ul = b.add(ln[0], hips, Vec3(sx * 0.1, 0.9, 0))
        var ll_parent = ul
        if ln[5].byte_length() > 0:
            var tw = b.add(ln[5], ul, Vec3(sx * 0.1, 0.7, 0.005))
            if style == STYLE_RIGIFY:
                ll_parent = tw
        var ll = b.add(ln[1], ll_parent, Vec3(sx * 0.1, 0.5, 0.01))
        var ft_parent = ll
        if style == STYLE_RIGIFY:
            ft_parent = b.add(ln[1] + ".001", ll, Vec3(sx * 0.1, 0.3, 0.005))
        var ft = b.add(ln[2], ft_parent, Vec3(sx * 0.1, 0.1, 0))
        var to = b.add(ln[3], ft, Vec3(sx * 0.1, 0.02, 0.12))
        if ln[4].byte_length() > 0:
            _ = b.add(ln[4], to, Vec3(sx * 0.1, 0.02, 0.2))
    if style == STYLE_UNIRIG:
        for j in range(len(b.names)):
            b.names[j] = "bone_" + String(j)
    _ = spine
    _ = head
    return b.skeleton(style == STYLE_VRM)


def _plain_names(style: Int) -> List[String]:
    """Hips, spine, spine 2, chest, neck, head, head end."""
    if style == STYLE_VRM_HUMANOID:
        return ["hips", "spine", "chest", "upperChest", "neck", "head", ""]
    return ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head", "HeadTop_End"]


def _arm_names(style: Int, side: Int) -> List[String]:
    """Shoulder, upper arm, lower arm, hand, finger, twist / segment ("" = none)."""
    var L = side == 0
    if style == STYLE_UE:
        var s = String("_l") if L else String("_r")
        return ["clavicle" + s, "upperarm" + s, "lowerarm" + s, "hand" + s, "index_01" + s, "upperarm_twist_01" + s]
    if style == STYLE_RIGIFY:
        var s = String(".L") if L else String(".R")
        return ["DEF-shoulder" + s, "DEF-upper_arm" + s, "DEF-forearm" + s, "DEF-hand" + s, "DEF-f_index.01" + s,
                "DEF-upper_arm" + s + ".001"]
    if style == STYLE_VRM:
        var s = String("L") if L else String("R")
        return ["J_Bip_" + s + "_Shoulder", "J_Bip_" + s + "_UpperArm", "J_Bip_" + s + "_LowerArm", "J_Bip_" + s + "_Hand",
                "J_Bip_" + s + "_Index1", ""]
    if style == STYLE_VRM_HUMANOID:
        var s = String("left") if L else String("right")
        return [s + "Shoulder", s + "UpperArm", s + "LowerArm", s + "Hand", s + "IndexProximal", ""]
    var s = String("Left") if L else String("Right")
    return [s + "Shoulder", s + "Arm", s + "ForeArm", s + "Hand", s + "HandIndex1", ""]


def _leg_names(style: Int, side: Int) -> List[String]:
    """Upper leg, lower leg, foot, toes, toe end, twist / segment."""
    var L = side == 0
    if style == STYLE_UE:
        var s = String("_l") if L else String("_r")
        return ["thigh" + s, "calf" + s, "foot" + s, "ball" + s, "", "thigh_twist_01" + s]
    if style == STYLE_RIGIFY:
        var s = String(".L") if L else String(".R")
        return ["DEF-thigh" + s, "DEF-shin" + s, "DEF-foot" + s, "DEF-toe" + s, "", "DEF-thigh" + s + ".001"]
    if style == STYLE_VRM:
        var s = String("L") if L else String("R")
        return ["J_Bip_" + s + "_UpperLeg", "J_Bip_" + s + "_LowerLeg", "J_Bip_" + s + "_Foot", "J_Bip_" + s + "_ToeBase", "", ""]
    if style == STYLE_VRM_HUMANOID:
        var s = String("left") if L else String("right")
        return [s + "UpperLeg", s + "LowerLeg", s + "Foot", s + "Toes", "", ""]
    var s = String("Left") if L else String("Right")
    return [s + "UpLeg", s + "Leg", s + "Foot", s + "ToeBase", s + "Toe_End", ""]


def expected(style: Int) -> List[String]:
    """The joint each role must map to (role order); UniRig is checked against Mixamo's layout."""
    if style == STYLE_UE:
        return ["pelvis", "spine_01", "spine_03", "neck_01", "head", "clavicle_l", "upperarm_l", "lowerarm_l", "hand_l",
                "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r", "thigh_l", "calf_l", "foot_l", "ball_l",
                "thigh_r", "calf_r", "foot_r", "ball_r"]
    if style == STYLE_RIGIFY:
        return ["DEF-spine", "DEF-spine.001", "DEF-spine.003", "DEF-spine.004", "DEF-spine.006", "DEF-shoulder.L",
                "DEF-upper_arm.L", "DEF-forearm.L", "DEF-hand.L", "DEF-shoulder.R", "DEF-upper_arm.R", "DEF-forearm.R",
                "DEF-hand.R", "DEF-thigh.L", "DEF-shin.L", "DEF-foot.L", "DEF-toe.L", "DEF-thigh.R", "DEF-shin.R",
                "DEF-foot.R", "DEF-toe.R"]
    if style == STYLE_VRM:
        return ["J_Bip_C_Hips", "J_Bip_C_Spine", "J_Bip_C_UpperChest", "J_Bip_C_Neck", "J_Bip_C_Head", "J_Bip_L_Shoulder",
                "J_Bip_L_UpperArm", "J_Bip_L_LowerArm", "J_Bip_L_Hand", "J_Bip_R_Shoulder", "J_Bip_R_UpperArm",
                "J_Bip_R_LowerArm", "J_Bip_R_Hand", "J_Bip_L_UpperLeg", "J_Bip_L_LowerLeg", "J_Bip_L_Foot", "J_Bip_L_ToeBase",
                "J_Bip_R_UpperLeg", "J_Bip_R_LowerLeg", "J_Bip_R_Foot", "J_Bip_R_ToeBase"]
    if style == STYLE_VRM_HUMANOID:
        return ["hips", "spine", "upperChest", "neck", "head", "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
                "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand", "leftUpperLeg", "leftLowerLeg", "leftFoot",
                "leftToes", "rightUpperLeg", "rightLowerLeg", "rightFoot", "rightToes"]
    return ["Hips", "Spine", "Spine2", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
            "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
            "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase"]


def _styles() -> List[Int]:
    return [STYLE_MIXAMO, STYLE_UE, STYLE_RIGIFY, STYLE_VRM, STYLE_VRM_HUMANOID, STYLE_UNIRIG]


# ------------------------------------------------------------------------------- 1. role maps

def test_role_maps() raises:
    for style in _styles():
        for a_pose in [False, True]:
            var s = styled(style, a_pose)
            var m = detect_humanoid_roles(s)
            var label = style_name(style) + (" A-pose" if a_pose else " T-pose")
            assert_equal(m.style, style, label + ": style detected as " + style_name(m.style))
            assert_equal(m.mapped(), ROLE_COUNT, label + ": " + role_map_json(m, s))
            var want = expected(style)
            if style == STYLE_UNIRIG:
                # same layout as the Mixamo build, names replaced by bone_N
                var ref_s = styled(STYLE_MIXAMO, a_pose)
                for r in range(ROLE_COUNT):
                    assert_equal(m.joint[r], ref_s.index_of(want[r]), label + " role " + role_name(r) + ": " + role_map_json(m, s))
                    assert_equal(m.method[r], MAP_TOPOLOGY, label + " topology only")
            else:
                for r in range(ROLE_COUNT):
                    assert_equal(s.names[m.joint[r]], want[r], label + " role " + role_name(r))
                    assert_equal(m.method[r], MAP_TABLE, label + " " + role_name(r) + " from the style table")
            var js = role_map_json(m, s)
            assert_true(js.find('"style":"' + style_name(style) + '"').or_else(-1) >= 0 and js.find('"mapped":21').or_else(-1) >= 0, js)
    # Mixamo with a namespace other than `mixamorig:`, SOMA, and a skeleton too small to name
    var mx = styled(STYLE_MIXAMO, False)
    for j in range(mx.count()):
        var prefixed = "mixamorig7:" + mx.names[j]
        mx.names[j] = prefixed^
    assert_equal(detect_humanoid_roles(mx).mapped(), ROLE_COUNT, "namespaced Mixamo")
    var soma: List[String] = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Head", "LeftLeg", "LeftShin", "RightLeg",
                              "RightShin", "LeftForeArm"]
    assert_equal(humanoid_name_style(soma), STYLE_SOMA, "SOMA (Leg = thigh, Shin) is not Mixamo")
    var odd: List[String] = ["a", "b", "c"]
    assert_equal(humanoid_name_style(odd), STYLE_GENERIC)
    print("  role maps: mixamo / ue / rigify / vrm / vrm_humanoid (tables), unirig (topology), T- and A-pose ok")


# ------------------------------------------------------------------------------- 2. retarget_ik

def _limb_dirs(skel: RetargetSkeleton, rot: List[Quat], root: Vec3, a: Int, b: Int) -> Vec3:
    var p = List[Vec3]()
    var r = List[Quat]()
    skel.world(rot, root, p, r)
    var d = p[b] - p[a]
    return d * (1.0 / max(d.length(), Float32(1e-6)))


def test_retarget_styles() raises:
    var src_skel = humanoid(0.42, 0.13, 0.1)
    var clip = synthetic_walk(src_skel, 240, 60, 0.06, 0.2)
    var sm = detect_humanoid_roles(clip.skeleton)
    for style in _styles():
        for a_pose in [False, True]:
            var t = styled(style, a_pose)
            var tm = detect_humanoid_roles(t)
            var cfg = RetargetIkConfig()
            cfg.align_bones = True
            var res = retarget_ik(clip, t, sm, tm, List[Int](), RetargetBody(), cfg)
            var rep = retarget_report(clip, res)
            var label = style_name(style) + (" A-pose" if a_pose else " T-pose")
            print("   ", label, "dir_err", rep.direction_error_mean, "/", rep.direction_error_max, "planted_slide",
                  rep.planted_slide, "(source", rep.planted_slide_source, ") lock phases", res.lock_phases)
            assert_true(rep.direction_error_mean < 6 and rep.direction_error_max < 25, label + ": " + String(rep))
            assert_true(res.lock_phases >= 6, label + " lock phases")
            assert_true(rep.planted_slide < 0.1 * rep.planted_slide_source, label + " planted slide")
            assert_equal(rep.roles_mapped, ROLE_COUNT)
            assert_equal(rep.map_style, style)
            # the upper arm -> hand direction follows the source in the T-pose frame and mid-walk
            for f in [0, 37, 120]:
                for side in range(2):
                    var ua = R_L_UPPER_ARM if side == 0 else R_R_UPPER_ARM
                    var ha = R_L_HAND if side == 0 else R_R_HAND
                    var ds = _limb_dirs(clip.skeleton, clip.rotations[f], clip.root[f], sm.joint[ua], sm.joint[ha])
                    var dt = _limb_dirs(res.clip.skeleton, res.clip.rotations[f], res.clip.root[f], tm.joint[ua], tm.joint[ha])
                    dt = res.face.conjugate().rotate(dt)
                    assert_true(ds.dot(dt) > 0.99, label + " arm direction frame " + String(f) + ": " + String(ds.dot(dt)))
            if a_pose:
                # without the rest alignment the A-pose arms stay 45 degrees off
                var c2 = cfg.copy()
                c2.align_bones = False
                var r2 = retarget_ik(clip, t, sm, tm, List[Int](), RetargetBody(), c2)
                var rep2 = retarget_report(clip, r2)
                assert_true(rep2.direction_error_mean > rep.direction_error_mean + 5, label + " alignment matters: "
                            + String(rep2.direction_error_mean))
    print("  retarget_ik onto every style (T- and A-pose): limb directions, foot locks ok")


# ------------------------------------------------------------------------------- 3. retarget_clip_with

def _mb_clip(clip: RetargetClip) -> MbClip:
    """A Mixamo-named BVH-like clip (reference pose = the source T-pose)."""
    var out = MbClip()
    out.sample_rate = clip.sample_rate
    ref s = clip.skeleton
    for j in range(s.count()):
        out.skeleton.names.append(s.names[j])
        out.skeleton.parents.append(s.parents[j])
        var t = s.rest_t[j]
        var r = s.rest_r[j]
        out.skeleton.reference.append(MbXform(MbVec3(t.x, t.y, t.z), MbQuat(r.x, r.y, r.z, r.w)))
    for f in range(clip.frame_count()):
        var pose = List[MbXform]()
        for j in range(s.count()):
            var t = clip.root[f] if j == 0 else s.rest_t[j]
            var q = clip.rotations[f][j]
            pose.append(MbXform(MbVec3(t.x, t.y, t.z), MbQuat(q.x, q.y, q.z, q.w)))
        out.frames.append(pose^)
    return out^


def _model(skel: RetargetSkeleton, armature: Bool) -> NativeModel:
    """Nodes (+ one skin) for the skeleton; with `armature` the joints hang under an `Armature`
    node turned -90 degrees about X with scale 0.01 (skeleton expressed in its local cm, Z up)."""
    var model = NativeModel()
    var base = 0
    var fold_r = Quat.from_axis_angle(Vec3(1, 0, 0), -1.5707963)
    if armature:
        var a = NativeNode()
        a.name = "Armature"
        a.base_rotation = fold_r
        a.rotation = fold_r
        a.base_scale = Vec3(0.01, 0.01, 0.01)
        a.scale = Vec3(0.01, 0.01, 0.01)
        model.nodes.append(a^)
        model.roots.append(0)
        base = 1
    var skin = NativeSkin()
    var inv = fold_r.conjugate()
    for j in range(skel.count()):
        var nd = NativeNode()
        nd.name = skel.names[j]
        var t = skel.rest_t[j]
        var r = skel.rest_r[j]
        if armature:
            if skel.parents[j] < 0:
                t = inv.rotate(t) * 100.0
                r = inv.multiply(r).normalized()
            else:
                t = t * 100.0
        nd.base_translation = t
        nd.translation = t
        nd.base_rotation = r
        nd.rotation = r
        model.nodes.append(nd^)
        skin.joints.append(base + j)
        if skel.parents[j] >= 0:
            model.nodes[base + skel.parents[j]].children.append(base + j)
        elif armature:
            model.nodes[0].children.append(base + j)
        else:
            model.roots.append(base + j)
    model.skins.append(skin^)
    return model^


def test_retarget_clip_with_styles() raises:
    var src_skel = humanoid(0.42, 0.13, 0.1)
    var walk = synthetic_walk(src_skel, 240, 60, 0.06, 0.2)
    var clip = _mb_clip(walk)
    for style in _styles():
        for variant in range(2):
            var a_pose = variant == 1
            var armature = variant == 1
            var t = styled(style, a_pose)
            var model = _model(t, armature)
            var o = RetargetClipOptions("walk")
            o.use_body = False
            var out = retarget_clip_with(clip, model, o)
            var label = style_name(style) + (" A-pose under a Z-up cm Armature" if armature else " T-pose")
            assert_true(out.role_map.find('"mapped":21').or_else(-1) >= 0 and out.role_map.find('"style":"' + style_name(style) + '"').or_else(-1) >= 0,
                        label + ": " + out.role_map)
            assert_true(out.report.direction_error_mean < 6, label + ": " + String(out.report))
            assert_true(out.result.lock_phases >= 6, label + " lock phases " + String(out.result.lock_phases))
            # play the animation back through the nodes: joint world positions = the solved pose
            model.animations.append(out.anim.copy())
            var tsk = out.result.clip.skeleton.copy()
            var fp = List[Vec3]()
            var fr = List[Quat]()
            var worst: Float32 = 0
            for f in [0, 31, 77, 119]:
                out.result.clip.world(f, fp, fr)
                model.sample_clip(0, Float32(f) / clip.sample_rate)
                var g = model.global_transforms()
                for j in range(tsk.count()):
                    ref m = g[tsk.node_of_joint[j]]
                    var p = Vec3(m.values[12], m.values[13], m.values[14])
                    worst = max(worst, (p - fp[j]).length())
            assert_true(worst < 2e-3, label + ": animation played back on the nodes is off by " + String(worst) + " m")
    print("  retarget_clip_with (Studio / MCP path) onto every style, A-pose + folded Armature node ok")


def main() raises:
    print("=== retargeting onto any humanoid rig ===")
    test_role_maps()
    test_retarget_styles()
    test_retarget_clip_with_styles()
    print("=== retarget styles: all passed ===")
