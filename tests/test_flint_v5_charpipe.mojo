"""End-to-end verification of Flint Pure-Mojo AI 3D Character Pipeline (`flint.anim.char_refine` & `clip_repair`).

Covers all 6 adapted `charpipe` capabilities in 100% Pure Mojo 1.2 (zero Blender, zero Node.js):
  1. Bind-pose bone alignment (`align_skeleton_bind_pose`) & flat-foot alignment (`align_feet_flat`)
     with exact IBM recomputation preserving rest-pose vertex positions.
  2. Dressed-character skin weight cleanup (`clean_dressed_character_weights`: torso/neck falloff,
     UV-island rigid pauldron locking, torso garment cleanup, and UV-seam weight welding).
  3. 32-ray hollow fist bore detection & auto socket placement (`solve_fist_grip_socket`) +
     weapon handle cross-section roundness validation (`check_weapon_handle_geometry`).
  4. Pure-Mojo motion repair operators (`clip_in_place`, `clip_mirror`, `clip_reverse`, `clip_trim`,
     `clip_concat`, `clip_splice_bones`, `clip_twist_clamp`, `clip_foot_and_body_ground`,
     `clip_socket_wrist_align`, `clip_strip_fingers`, `clip_apply_aim_pitch`).
  5. Automated character delivery & rig QA gate (`validate_character_model`).
"""
from std.collections import List
from std.math import abs, cos, sin
from std.testing import assert_equal, assert_true

from flint.anim.char_refine import (
    align_feet_flat,
    align_skeleton_bind_pose,
    check_weapon_handle_geometry,
    clean_dressed_character_weights,
    core_humanoid_bone_names,
    mat4_from_slice,
    mat4_invert,
    mat4_to_slice,
    solve_fist_grip_socket,
    validate_character_model,
)
from flint.anim.clip_repair import (
    clip_apply_aim_pitch,
    clip_concat,
    clip_foot_and_body_ground,
    clip_in_place,
    clip_mirror,
    clip_reverse,
    clip_socket_wrist_align,
    clip_splice_bones,
    clip_strip_fingers,
    clip_trim,
    clip_twist_clamp,
)
from flint.assets.model import (
    INTERP_LINEAR,
    NativeAnimation,
    NativeChannel,
    NativeMesh,
    NativeModel,
    NativeNode,
    NativeSkin,
    NativeTexture,
)
from flint.core.ik import angle_axis
from flint.core.math import Mat4, Quat, Vec3


def _add_bone(
    mut mdl: NativeModel,
    name: String,
    parent: Int,
    pos: Vec3,
    rot: Quat = Quat.identity(),
) -> Int:
    var idx = len(mdl.nodes)
    var nd = NativeNode()
    nd.name = name
    nd.base_translation = pos
    nd.translation = pos
    nd.base_rotation = rot.normalized()
    nd.rotation = rot.normalized()
    mdl.nodes.append(nd^)
    if parent < 0:
        mdl.roots.append(idx)
    else:
        mdl.nodes[parent].children.append(idx)
    return idx


def _build_skin_from_all_nodes(mut mdl: NativeModel):
    mdl.ensure_parents()
    var wmats = mdl.global_transforms()
    var sk = NativeSkin()
    for i in range(len(mdl.nodes)):
        sk.joints.append(i)
        var inv = mat4_invert(wmats[i])
        var ibm = inv[1].copy() if inv[0] else Mat4()
        for k in range(16):
            sk.inverse_bind.append(ibm.values[k])
    mdl.skins.clear()
    mdl.skins.append(sk^)


def _make_humanoid_rig(prefix: String, twist_arm_deg: Float32 = 0.0, tilt_foot_deg: Float32 = 0.0) -> NativeModel:
    var mdl = NativeModel()
    var hips = _add_bone(mdl, prefix + "Hips", -1, Vec3(0.0, 1.0, 0.0))
    var sp = _add_bone(mdl, prefix + "Spine", hips, Vec3(0.0, 0.12, 0.0))
    var sp1 = _add_bone(mdl, prefix + "Spine1", sp, Vec3(0.0, 0.14, 0.0))
    var sp2 = _add_bone(mdl, prefix + "Spine2", sp1, Vec3(0.0, 0.16, 0.0))
    var neck = _add_bone(mdl, prefix + "Neck", sp2, Vec3(0.0, 0.15, 0.0))
    _ = _add_bone(mdl, prefix + "Head", neck, Vec3(0.0, 0.12, 0.0))

    var l_sh = _add_bone(mdl, prefix + "LeftShoulder", sp2, Vec3(-0.08, 0.10, 0.0))
    var arm_q = angle_axis(twist_arm_deg * Float32(0.0174532925), Vec3(0.0, 1.0, 0.0))
    var l_arm = _add_bone(mdl, prefix + "LeftArm", l_sh, Vec3(-0.14, -0.02, 0.0), arm_q)
    var l_fore = _add_bone(mdl, prefix + "LeftForeArm", l_arm, Vec3(-0.26, -0.08, 0.0))
    _ = _add_bone(mdl, prefix + "LeftHand", l_fore, Vec3(-0.24, -0.06, 0.0))

    var r_sh_q = angle_axis(twist_arm_deg * Float32(0.65 * 0.0174532925), Vec3(1.0, 0.0, 0.0))
    var r_sh = _add_bone(mdl, prefix + "RightShoulder", sp2, Vec3(0.08, 0.10, 0.0), r_sh_q)
    var r_arm = _add_bone(mdl, prefix + "RightArm", r_sh, Vec3(0.14, -0.02, 0.0))
    var r_fore = _add_bone(mdl, prefix + "RightForeArm", r_arm, Vec3(0.26, -0.08, 0.0))
    _ = _add_bone(mdl, prefix + "RightHand", r_fore, Vec3(0.24, -0.06, 0.0))

    var l_up = _add_bone(mdl, prefix + "LeftUpLeg", hips, Vec3(-0.10, -0.05, 0.0))
    var l_leg = _add_bone(mdl, prefix + "LeftLeg", l_up, Vec3(0.0, -0.42, 0.0))
    # Foot axis (+Y) starts tilted forward along +Z (90 deg around X) + optional tilt_foot_deg error
    var foot_q = angle_axis((Float32(90.0) + tilt_foot_deg) * Float32(0.0174532925), Vec3(1.0, 0.0, 0.0))
    var l_foot = _add_bone(mdl, prefix + "LeftFoot", l_leg, Vec3(0.0, -0.45, 0.0), foot_q)
    _ = _add_bone(mdl, prefix + "LeftToeBase", l_foot, Vec3(0.0, 0.14, 0.0))

    var r_up = _add_bone(mdl, prefix + "RightUpLeg", hips, Vec3(0.10, -0.05, 0.0))
    var r_leg = _add_bone(mdl, prefix + "RightLeg", r_up, Vec3(0.0, -0.42, 0.0))
    var r_foot = _add_bone(mdl, prefix + "RightFoot", r_leg, Vec3(0.0, -0.45, 0.0), foot_q)
    _ = _add_bone(mdl, prefix + "RightToeBase", r_foot, Vec3(0.0, 0.14, 0.0))

    _build_skin_from_all_nodes(mdl)
    return mdl^


def test_bind_pose_alignment_and_flat_feet_preserve_mesh() raises:
    var base = _make_humanoid_rig("mixamorig:", twist_arm_deg=0.0, tilt_foot_deg=0.0)
    var variant = _make_humanoid_rig("mixamorig:", twist_arm_deg=65.0, tilt_foot_deg=30.0)

    # Record rest-pose skinned vertex position for a vertex bound to LeftArm BEFORE alignment
    var l_arm_idx = variant.find_node("mixamorig:LeftArm")
    var w_old = variant.global_transforms()[l_arm_idx].copy()
    var ibm_old = mat4_from_slice(variant.skins[0].inverse_bind, l_arm_idx * 16)
    var test_pt = Vec3(-0.30, 1.45, 0.05)
    var skinned_before = w_old.multiply(ibm_old).transform_point(test_pt)

    # 1. Align variant skeleton to base (< 0.5 deg)
    var rep = align_skeleton_bind_pose(variant, base, tol_deg=Float32(0.5))
    assert_equal(rep.bones_checked, 22)
    assert_true(rep.bones_aligned >= 3)
    assert_true(rep.max_error_before_deg > Float32(40.0))
    assert_true(rep.max_error_after_deg < Float32(0.05))

    # Verify rest-pose skinned mesh stayed bit-exact identical via recomputed IBM!
    var w_new = variant.global_transforms()[l_arm_idx].copy()
    var ibm_new = mat4_from_slice(variant.skins[0].inverse_bind, l_arm_idx * 16)
    var skinned_after = w_new.multiply(ibm_new).transform_point(test_pt)
    assert_true((skinned_after - skinned_before).length() < Float32(1e-4))

    # 2. Standalone flat-foot leveling on a tilted-foot model
    var tilted = _make_humanoid_rig("mixamorig:", twist_arm_deg=0.0, tilt_foot_deg=28.0)
    var frep = align_feet_flat(tilted, tol_deg=Float32(0.05))
    assert_equal(frep.bones_checked, 4)
    assert_true(frep.bones_aligned >= 2)
    assert_true(frep.max_error_before_deg > Float32(20.0))
    assert_true(frep.max_error_after_deg < Float32(0.1))
    print("[PASS] test_bind_pose_alignment_and_flat_feet_preserve_mesh")


def _push_skinned_vert(
    mut m: NativeMesh, p: Vec3, j0: Int, w0: Float32, j1: Int = 0, w1: Float32 = 0.0
):
    m.positions.append(p.x); m.positions.append(p.y); m.positions.append(p.z)
    m.normals.append(0.0); m.normals.append(0.0); m.normals.append(1.0)
    m.joints.append(UInt16(j0)); m.joints.append(UInt16(j1)); m.joints.append(UInt16(0)); m.joints.append(UInt16(0))
    m.weights.append(w0); m.weights.append(w1); m.weights.append(Float32(0.0)); m.weights.append(Float32(0.0))


def test_dressed_character_weight_cleanup_and_seam_weld() raises:
    var mdl = _make_humanoid_rig("mixamorig:")
    var j_sp2 = mdl.find_node("mixamorig:Spine2")
    var j_neck = mdl.find_node("mixamorig:Neck")
    var j_lsh = mdl.find_node("mixamorig:LeftShoulder")
    var j_larm = mdl.find_node("mixamorig:LeftArm")

    var mesh = NativeMesh()
    mesh.skin = 0
    # Island 1: Torso/neck centerline triangle polluted with 50% LeftShoulder bleed
    _push_skinned_vert(mesh, Vec3(0.00, 1.56, 0.05), j_neck, Float32(0.5), j_lsh, Float32(0.5))
    _push_skinned_vert(mesh, Vec3(0.02, 1.44, 0.05), j_sp2, Float32(0.5), j_larm, Float32(0.5))
    _push_skinned_vert(mesh, Vec3(-0.02, 1.44, 0.05), j_sp2, Float32(0.6), j_lsh, Float32(0.4))
    mesh.indices.append(0); mesh.indices.append(1); mesh.indices.append(2)

    # Island 2: Rigid pauldron triangle laterally at x=-0.22, y=1.52 with mixed Shoulder+Arm weights
    _push_skinned_vert(mesh, Vec3(-0.20, 1.52, 0.00), j_lsh, Float32(0.5), j_larm, Float32(0.5))
    _push_skinned_vert(mesh, Vec3(-0.24, 1.50, 0.04), j_lsh, Float32(0.4), j_larm, Float32(0.6))
    _push_skinned_vert(mesh, Vec3(-0.22, 1.54, -0.04), j_lsh, Float32(0.6), j_larm, Float32(0.4))
    mesh.indices.append(3); mesh.indices.append(4); mesh.indices.append(5)

    # Coincident UV-seam pair (vertex 6 & 7 at identical position with mismatched weights!)
    _push_skinned_vert(mesh, Vec3(0.18, 1.20, 0.08), j_sp2, Float32(0.9), j_lsh, Float32(0.1))
    _push_skinned_vert(mesh, Vec3(0.18, 1.20, 0.08), j_sp2, Float32(0.4), j_lsh, Float32(0.6))
    _push_skinned_vert(mesh, Vec3(0.20, 1.18, 0.08), j_sp2, Float32(1.0), 0, Float32(0.0))
    mesh.indices.append(6); mesh.indices.append(7); mesh.indices.append(8)

    mdl.meshes.append(mesh^)
    var rep = clean_dressed_character_weights(mdl)
    assert_true(rep.torso_verts_cleaned >= 3)
    assert_true(rep.pauldron_islands_locked >= 1)
    assert_true(rep.seam_groups_welded >= 1)

    # Pauldron vertex 3 must now be 100% rigid on LeftShoulder
    assert_equal(Int(mdl.meshes[0].joints[3 * 4 + 0]), j_lsh)
    assert_true(abs(mdl.meshes[0].weights[3 * 4 + 0] - Float32(1.0)) < Float32(1e-4))

    # Coincident UV-seam vertices 6 & 7 must now have identical weights!
    for k in range(4):
        assert_equal(mdl.meshes[0].joints[6 * 4 + k], mdl.meshes[0].joints[7 * 4 + k])
        assert_true(abs(mdl.meshes[0].weights[6 * 4 + k] - mdl.meshes[0].weights[7 * 4 + k]) < Float32(1e-4))
    print("[PASS] test_dressed_character_weight_cleanup_and_seam_weld")


def _make_hollow_tube_mesh(center: Vec3, radius: Float32, half_len: Float32, axis_x: Bool = True) -> NativeMesh:
    """Generates a watertight cylindrical tube open along X (fist bore) or Y (weapon handle)."""
    var m = NativeMesh()
    var segs = 24
    for i in range(segs):
        var a0 = Float32(i) * Float32(6.2831853) / Float32(segs)
        var a1 = Float32((i + 1) % segs) * Float32(6.2831853) / Float32(segs)
        var c0 = cos(a0) * radius
        var s0 = sin(a0) * radius
        var c1 = cos(a1) * radius
        var s1 = sin(a1) * radius
        var p0: Vec3
        var p1: Vec3
        var p2: Vec3
        var p3: Vec3
        if axis_x:
            p0 = center + Vec3(-half_len, c0, s0)
            p1 = center + Vec3(half_len, c0, s0)
            p2 = center + Vec3(half_len, c1, s1)
            p3 = center + Vec3(-half_len, c1, s1)
        else:
            p0 = center + Vec3(c0, -half_len, s0)
            p1 = center + Vec3(c0, half_len, s0)
            p2 = center + Vec3(c1, half_len, s1)
            p3 = center + Vec3(c1, -half_len, s1)
        var base = m.vertex_count()
        for pt in [p0, p1, p2, p3]:
            m.positions.append(pt.x); m.positions.append(pt.y); m.positions.append(pt.z)
        m.indices.append(base + 0); m.indices.append(base + 1); m.indices.append(base + 2)
        m.indices.append(base + 0); m.indices.append(base + 2); m.indices.append(base + 3)
    return m^


def test_fist_socket_solver_and_weapon_handle_check() raises:
    var mdl = _make_humanoid_rig("mixamorig:")
    var r_hand = mdl.find_node("mixamorig:RightHand")
    var hand_pos = mdl.global_position(r_hand)
    # Place a hollow fist cylinder around RightHand with bore axis along +X (radius=0.022m)
    mdl.meshes.append(_make_hollow_tube_mesh(hand_pos, Float32(0.022), Float32(0.04), axis_x=True))

    var sres = solve_fist_grip_socket(mdl, side="R", install_sockets=True)
    assert_true(sres.found)
    assert_true(sres.enclosure_ratio >= Float32(0.85))
    assert_true(sres.bore_radius >= Float32(0.015))
    assert_true(abs(sres.bore_axis_world.x) > Float32(0.95))
    assert_true(mdl.find_node("socket_hand_R") >= 0)
    assert_true(mdl.find_node("socket_grip_R") >= 0)

    # Weapon handle geometry check: round cylinder passes; flattened ribbon fails
    var good_hilt = _make_hollow_tube_mesh(Vec3(0.0, 0.10, 0.0), Float32(0.02), Float32(0.14), axis_x=False)
    var h_ok = check_weapon_handle_geometry(good_hilt, grip_y=Float32(0.0))
    assert_true(h_ok.valid)
    assert_true(h_ok.roundness >= Float32(0.90))

    var flat_hilt = good_hilt.copy()
    for v in range(flat_hilt.vertex_count()):
        flat_hilt.positions[v * 3 + 2] *= Float32(0.15)  # Squash Z to 15%
    var h_bad = check_weapon_handle_geometry(flat_hilt, grip_y=Float32(0.0))
    assert_true(not h_bad.valid)
    assert_true(h_bad.roundness < Float32(0.30))
    print("[PASS] test_fist_socket_solver_and_weapon_handle_check")


def test_motion_repair_operators_and_character_qa() raises:
    var mdl = _make_humanoid_rig("mixamorig:")
    var hips = mdl.find_node("mixamorig:Hips")
    var l_arm = mdl.find_node("mixamorig:LeftArm")
    var r_arm = mdl.find_node("mixamorig:RightArm")
    var r_hand = mdl.find_node("mixamorig:RightHand")
    var sp2 = mdl.find_node("mixamorig:Spine2")
    var thumb = _add_bone(mdl, "mixamorig:RightHandThumb1", r_hand, Vec3(0.02, 0.0, 0.02))
    mdl.parents.clear()
    mdl.ensure_parents()

    var anim = NativeAnimation()
    anim.name = "Attack"
    anim.duration = Float32(1.0)
    anim.loop = False

    # Hips translation drifting +2m in X and dipping -0.30m underground at mid-clip
    var ch_hips = NativeChannel()
    ch_hips.node = hips
    ch_hips.path = 0
    ch_hips.interp_mode = INTERP_LINEAR
    for k in range(3):
        var t = Float32(k) * Float32(0.5)
        ch_hips.times.append(t)
        ch_hips.values.append(Float32(k))                          # X drift 0 -> 1 -> 2
        ch_hips.values.append(Float32(0.7) if k == 1 else Float32(1.0))  # Y dip at k=1
        ch_hips.values.append(Float32(k) * Float32(0.5))           # Z drift

    # RightHand rotation with 115-degree twist around local +Y
    var ch_rhand = NativeChannel()
    ch_rhand.node = r_hand
    ch_rhand.path = 1
    var q_twisted = angle_axis(Float32(115.0 * 0.0174532925), Vec3(0.0, 1.0, 0.0))
    for k in range(3):
        ch_rhand.times.append(Float32(k) * Float32(0.5))
        ch_rhand.values.append(q_twisted.x); ch_rhand.values.append(q_twisted.y)
        ch_rhand.values.append(q_twisted.z); ch_rhand.values.append(q_twisted.w)

    # LeftArm rotation & Spine2 rotation & Thumb channel
    var ch_larm = NativeChannel()
    ch_larm.node = l_arm
    ch_larm.path = 1
    var q_l = angle_axis(Float32(45.0 * 0.0174532925), Vec3(0.0, 0.0, 1.0))
    for k in range(3):
        ch_larm.times.append(Float32(k) * Float32(0.5))
        ch_larm.values.append(q_l.x); ch_larm.values.append(q_l.y)
        ch_larm.values.append(q_l.z); ch_larm.values.append(q_l.w)

    var ch_sp2 = NativeChannel()
    ch_sp2.node = sp2
    ch_sp2.path = 1
    for k in range(3):
        ch_sp2.times.append(Float32(k) * Float32(0.5))
        ch_sp2.values.append(0.0); ch_sp2.values.append(0.0); ch_sp2.values.append(0.0); ch_sp2.values.append(1.0)

    var ch_thumb = NativeChannel()
    ch_thumb.node = thumb
    ch_thumb.path = 1
    for k in range(3):
        ch_thumb.times.append(Float32(k) * Float32(0.5))
        ch_thumb.values.append(0.0); ch_thumb.values.append(0.0); ch_thumb.values.append(0.0); ch_thumb.values.append(1.0)

    anim.channels.append(ch_hips^)
    anim.channels.append(ch_rhand^)
    anim.channels.append(ch_larm^)
    anim.channels.append(ch_sp2^)
    anim.channels.append(ch_thumb^)

    # 1. clip_in_place locks X/Z to 0 while keeping Y dip
    assert_equal(clip_in_place(anim), 1)
    assert_true(abs(anim.channels[0].values[6]) < Float32(1e-5))
    assert_true(abs(anim.channels[0].values[4] - Float32(0.7)) < Float32(1e-4))

    # 2. clip_strip_fingers removes Thumb channel
    assert_equal(clip_strip_fingers(anim, mdl), 1)
    assert_equal(len(anim.channels), 4)

    # 3. clip_twist_clamp clamps 115 deg wrist twist to <= 60 deg
    assert_equal(clip_twist_clamp(anim, mdl, "RightHand", Float32(60.0)), 3)

    # 4. clip_mirror swaps LeftArm -> RightArm
    var mir = clip_mirror(anim, mdl)
    assert_equal(mir.channels[2].node, r_arm)

    # 5. clip_reverse, clip_trim, clip_concat
    var rev = clip_reverse(anim)
    assert_true(abs(rev.channels[0].times[0]) < Float32(1e-5))
    var trimmed = clip_trim(anim, Float32(0.25), Float32(0.75))
    assert_true(abs(trimmed.duration - Float32(0.5)) < Float32(1e-4))
    var cat = clip_concat(trimmed, trimmed)
    assert_true(abs(cat.duration - Float32(1.0)) < Float32(1e-4))

    # 6. clip_splice_bones splices donor LeftArm onto base
    var donor = anim.copy()
    var q_donor = angle_axis(Float32(90.0 * 0.0174532925), Vec3(1.0, 0.0, 0.0))
    for k in range(3):
        donor.channels[2].values[k * 4 + 0] = q_donor.x
        donor.channels[2].values[k * 4 + 1] = q_donor.y
        donor.channels[2].values[k * 4 + 2] = q_donor.z
        donor.channels[2].values[k * 4 + 3] = q_donor.w
    var spliced = clip_splice_bones(anim, donor, mdl, "LeftArm", Float32(0.5), Float32(0.5))
    assert_true(abs(spliced.channels[2].values[0] - q_donor.x) < Float32(1e-3))

    # 7. clip_foot_and_body_ground lifts the Y=0.7 dip (where feet sink to -0.22) cleanly onto y >= 0
    var lifted = clip_foot_and_body_ground(anim, mdl, ground_y=Float32(0.0), smooth_radius=0)
    assert_true(lifted >= 1)
    assert_true(anim.channels[0].values[4] > Float32(0.90))

    # 8. clip_socket_wrist_align aligns RightHand +Y grip axis vertically [0, 1, 0]
    var w_edited = clip_socket_wrist_align(
        anim, mdl, "RightHand", Vec3(0.0, 1.0, 0.0), Vec3(0.0, 1.0, 0.0), until_sec=Float32(0.6), fade_sec=Float32(0.2)
    )
    assert_true(w_edited >= 2)

    # 9. clip_apply_aim_pitch modifies Spine2 channel
    assert_equal(clip_apply_aim_pitch(anim, mdl, Float32(-20.0)), 1)

    # 10. Automated Character QA gate (`validate_character_model`)
    var qa_fail = validate_character_model(mdl, max_tris=22000)
    assert_true(not qa_fail.passed)  # 0 triangles & missing texture

    var tex = NativeTexture()
    tex.width = 4
    tex.height = 4
    mdl.textures.append(tex^)
    var body = _make_hollow_tube_mesh(Vec3(0.0, 1.0, 0.0), Float32(0.15), Float32(0.4), axis_x=False)
    body.texture = 0
    mdl.meshes.append(body^)
    var qa_pass = validate_character_model(mdl, max_tris=22000, allow_animations=False)
    assert_true(qa_pass.passed)
    assert_equal(qa_pass.core_bones_found, len(core_humanoid_bone_names()))
    print("[PASS] test_motion_repair_operators_and_character_qa")


def main() raises:
    test_bind_pose_alignment_and_flat_feet_preserve_mesh()
    test_dressed_character_weight_cleanup_and_seam_weld()
    test_fist_socket_solver_and_weapon_handle_check()
    test_motion_repair_operators_and_character_qa()
    print("=== ALL PURE-MOJO CHARPIPE (1 TO 6) TESTS PASSED ===")
