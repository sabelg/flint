"""Flint v5 Test Suite — Pure-Mojo Neko-Animator Core & Verification (8 Tests)."""

from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true
from flint.anim.neko_animator import (
    GLB_CHUNK_BIN,
    GLB_CHUNK_JSON,
    GLB_MAGIC,
    GLB_VERSION,
    LimbPin,
    NekoAnimAgentSession,
    NekoClip,
    PropHold,
    Quatn,
    Vec3n,
    apply_limb_ik,
    apply_over_range_edit,
    audit_foot_slide,
    bake_clip_with_continuity,
    build_ninja_preset_clip,
    compute_fk,
    compute_inverse_bind_transforms,
    detect_human_slot,
    evaluate_clip_pose,
    export_baked_clip_glb,
    extract_bind_rest_from_inverses,
    fit_openpose_18_to_rig,
    get_rest_world_positions,
    make_ninja_rig,
    make_rest_local_pose,
    mirror_clip_lr,
    pin_weight_at,
    project_rig_to_openpose_18,
    run_neko_anim_agent_demo,
    run_neko_anim_demo,
    run_neko_anim_presets_suite,
    solve_two_bone_ik,
    tween_pose,
    validate_rest_stands,
)
from flint.core.json import parse_json
from flint.platform.os import file_size, remove_file


def _read_u32_le(data: List[UInt8], offset: Int) -> UInt32:
    return (
        UInt32(data[offset])
        | (UInt32(data[offset + 1]) << 8)
        | (UInt32(data[offset + 2]) << 16)
        | (UInt32(data[offset + 3]) << 24)
    )


def _contains(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return True
    if len(nb) > len(hb):
        return False
    for i in range(len(hb) - len(nb) + 1):
        var ok = True
        for j in range(len(nb)):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def test_1_six_ecosystem_autorig_and_rest_validator() raises:
    # 1. Mixamo
    assert_equal(detect_human_slot("mixamorig:Hips"), "hips")
    assert_equal(detect_human_slot("mixamorigHips"), "hips")
    assert_equal(detect_human_slot("mixamorig:LeftUpLeg"), "left:upperLeg")
    assert_equal(detect_human_slot("mixamorig:RightLeg"), "right:lowerLeg")
    assert_equal(detect_human_slot("mixamorig:LeftForeArm"), "left:lowerArm")
    assert_equal(detect_human_slot("mixamorig:Spine2"), "chest")

    # 2. Blender / Rigify
    assert_equal(detect_human_slot("thigh.L"), "left:upperLeg")
    assert_equal(detect_human_slot("shin.R"), "right:lowerLeg")
    assert_equal(detect_human_slot("DEF-forearm.R"), "right:lowerArm")
    assert_equal(detect_human_slot("DEF-upper_arm.L"), "left:upperArm")
    assert_equal(detect_human_slot("DEF-spine.003"), "chest")

    # 3. Unreal
    assert_equal(detect_human_slot("pelvis"), "hips")
    assert_equal(detect_human_slot("thigh_l"), "left:upperLeg")
    assert_equal(detect_human_slot("calf_r"), "right:lowerLeg")
    assert_equal(detect_human_slot("upperarm_r"), "right:upperArm")
    assert_equal(detect_human_slot("lowerarm_l"), "left:lowerArm")

    # 4. VRoid
    assert_equal(detect_human_slot("J_Bip_C_Hips"), "hips")
    assert_equal(detect_human_slot("J_Bip_L_UpperLeg"), "left:upperLeg")
    assert_equal(detect_human_slot("J_Bip_R_LowerLeg"), "right:lowerLeg")
    assert_equal(detect_human_slot("J_Bip_L_Hand"), "left:hand")
    assert_equal(detect_human_slot("J_Bip_C_UpperChest"), "chest")

    # 5. 3ds Max Biped
    assert_equal(detect_human_slot("Bip01 Pelvis"), "hips")
    assert_equal(detect_human_slot("Bip01 L Thigh"), "left:upperLeg")
    assert_equal(detect_human_slot("Bip01 R Calf"), "right:lowerLeg")
    assert_equal(detect_human_slot("Bip01 L Forearm"), "left:lowerArm")
    assert_equal(detect_human_slot("Bip01 Spine2"), "chest")

    # 6. VRM
    assert_equal(detect_human_slot("leftUpperLeg"), "left:upperLeg")
    assert_equal(detect_human_slot("rightHand"), "right:hand")
    assert_equal(detect_human_slot("leftLowerArm"), "left:lowerArm")
    assert_equal(detect_human_slot("rightFoot"), "right:foot")

    # Extra non-humanoid bones stay unclassified ("")
    assert_equal(detect_human_slot("ninja:ScarfTip"), "")

    # Verify character-POV Euler convention: pitch+ forward (+Z), yaw+ left (+X), roll+ tilt left (+X)
    var q_pitch = Quatn.from_euler_pyr(30.0, 0.0, 0.0)
    var up_pitched = q_pitch.rotate_vec(Vec3n(0.0, 1.0, 0.0))
    assert_true(up_pitched.z > 0.49 and up_pitched.y > 0.85)
    var q_yaw = Quatn.from_euler_pyr(0.0, 90.0, 0.0)
    var fwd_yawed = q_yaw.rotate_vec(Vec3n(0.0, 0.0, 1.0))
    assert_true(fwd_yawed.x > 0.99 and abs(fwd_yawed.z) < 1e-6)
    var q_roll = Quatn.from_euler_pyr(0.0, 0.0, 30.0)
    var up_rolled = q_roll.rotate_vec(Vec3n(0.0, 1.0, 0.0))
    assert_true(up_rolled.x > 0.49 and up_rolled.y > 0.85)

    # Verify from_basis round-trip
    var qb = Quatn.from_basis(Vec3n(0.0, 0.0, -1.0), Vec3n(0.0, 1.0, 0.0), Vec3n(1.0, 0.0, 0.0))
    var v_rot = qb.rotate_vec(Vec3n(0.0, 0.0, 1.0))
    assert_true(v_rot.dist(Vec3n(1.0, 0.0, 0.0)) < 1e-6)

    # Verify ninja rig geometry (19 bones, feet y=0, hips y=0.92, knee +0.02 z)
    var rig = make_ninja_rig()
    assert_equal(rig.bone_count(), 19)
    assert_true(abs(rig.height - 1.65) < 1e-6)
    assert_true(abs(rig.bones[0].world_rest_pos.y - 0.92) < 1e-6)
    assert_true(abs(rig.bones[rig.find_bone_by_slot("left:foot")].world_rest_pos.y) < 1e-6)
    assert_true(abs(rig.bones[rig.find_bone_by_slot("left:lowerLeg")].world_rest_pos.z - 0.02) < 1e-6)

    # Standing rest pose passes validate_rest_stands
    var stand_pos = get_rest_world_positions(rig)
    assert_true(validate_rest_stands(rig, stand_pos))

    # Mid-crouch pose fails validate_rest_stands, and extract_bind_rest_from_inverses recovers standing!
    var inv_binds = compute_inverse_bind_transforms(rig)
    var squat_clip = build_ninja_preset_clip(rig, "SquatPinTest")
    var crouch_pose = evaluate_clip_pose(rig, squat_clip, 15.0)
    assert_false(validate_rest_stands(rig, crouch_pose.world_p))

    var recovered = extract_bind_rest_from_inverses(rig, inv_binds)
    assert_true(validate_rest_stands(rig, recovered))
    for i in range(rig.bone_count()):
        assert_true(recovered[i].dist(stand_pos[i]) < 1e-9)

    print("[Test 1] 6-Ecosystem Auto-Rig + Rest Validator & Inverse-Bind Recovery PASS (19 bones)")


def test_2_analytic_two_bone_ik_and_antiflip() raises:
    var rig = make_ninja_rig()
    var rest = make_rest_local_pose(rig)
    var lq = rest[0].copy()
    var lp = rest[1].copy()

    # Reachable foot target with lock_rot=True
    var target_pos = Vec3n(0.12, 0.22, 0.25)
    var target_rot = Quatn.from_euler_pyr(5.0, 10.0, 0.0)
    var reached = apply_limb_ik(rig, lq, lp, 0, target_pos, True, target_rot, 1.0)
    assert_true(reached)

    var fk = compute_fk(rig, lq, lp)
    var foot_idx = rig.limbs[0].end
    var knee_idx = rig.limbs[0].middle
    var hip_idx = rig.limbs[0].upper
    var err = fk[1][foot_idx].dist(target_pos)
    assert_true(err < 1e-9)
    assert_true(fk[0][foot_idx].angle_to(target_rot) < 1e-6)
    # Knee bends forward (+Z), never flips backward!
    var knee_z = fk[1][knee_idx].z
    var mid_z = 0.5 * (fk[1][hip_idx].z + fk[1][foot_idx].z)
    assert_true(knee_z > mid_z)

    # Clamping safety: unreachable far target (10 m) and collapsed target (at hip) -> finite, no NaN
    var a = Vec3n(0.0, 0.90, 0.0)
    var b = Vec3n(0.0, 0.46, 0.001)  # nearly straight!
    var c = Vec3n(0.0, 0.0, 0.0)
    var far_sol = solve_two_bone_ik(a, b, c, Vec3n(0.0, -10.0, 0.0), Vec3n(0.0, 0.0, 1.0))
    assert_false(far_sol[2])
    assert_true(far_sol[0].is_finite() and far_sol[1].is_finite())

    var near_sol = solve_two_bone_ik(a, b, c, a, Vec3n(0.0, 0.0, 1.0))
    assert_false(near_sol[2])
    assert_true(near_sol[0].is_finite() and near_sol[1].is_finite())

    # Anti-flip rescue: even if knee starts slightly hyperextended (-0.005 z), hint (+Z) pulls knee forward!
    var b_hyper = Vec3n(0.0, 0.46, -0.005)
    var rescue = solve_two_bone_ik(a, b_hyper, c, Vec3n(0.0, 0.35, 0.0), Vec3n(0.0, 0.0, 1.0))
    assert_true(rescue[2])
    var b_solved = a + rescue[0].rotate_vec(b_hyper - a)
    assert_true(b_solved.z > 0.1)

    print("[Test 2] Analytic 2-Bone IK Reach, Clamping & Anti-Flip Pole Hints PASS (err=" + String(err) + " m)")


def test_3_timeline_pins_and_squat_foot_slide_audit() raises:
    var rig = make_ninja_rig()
    # Verify half-open pin interval [start, end) + ease-in/out ramp
    var test_pin = LimbPin("p1", "leftFoot", 10, 20, Vec3n(0.1, 0.0, 0.0), Quatn.identity(), True, 2)
    assert_true(abs(pin_weight_at(test_pin, 9.0, 30)) < 1e-9)
    assert_true(pin_weight_at(test_pin, 11.0, 30) > 0.4 and pin_weight_at(test_pin, 11.0, 30) < 0.6)
    assert_true(abs(pin_weight_at(test_pin, 12.0, 30) - 1.0) < 1e-9)
    assert_true(abs(pin_weight_at(test_pin, 18.0, 30) - 1.0) < 1e-9)
    assert_true(pin_weight_at(test_pin, 19.0, 30) > 0.4 and pin_weight_at(test_pin, 19.0, 30) < 0.6)
    assert_true(abs(pin_weight_at(test_pin, 20.0, 30)) < 1e-9)

    # SquatPinTest: deep 0.35 m crouch + sway, both feet pinned [0, 30], lock_rot=True
    var squat = build_ninja_preset_clip(rig, "SquatPinTest")
    var pose_deep = evaluate_clip_pose(rig, squat, 15.0)
    assert_true(abs(pose_deep.world_p[0].y - (0.92 - 0.35)) < 1e-5)

    var rep_squat = audit_foot_slide(rig, squat)
    assert_true(rep_squat.passed)
    assert_equal(rep_squat.pin_frames_checked, 60)  # 30 frames * 2 feet
    assert_true(rep_squat.max_slide_mm < 0.1)
    assert_equal(rep_squat.nan_count, 0)

    # Verify Slash foot-slide audit as well
    var slash = build_ninja_preset_clip(rig, "Slash")
    var rep_slash = audit_foot_slide(rig, slash)
    assert_true(rep_slash.passed)
    assert_true(rep_slash.max_slide_mm < 0.1)

    # Verify quaternion continuity across baked clip (adjacent dot >= 0 everywhere)
    var baked = bake_clip_with_continuity(rig, squat)
    for f in range(1, baked.frame_count):
        for b in range(baked.bone_count):
            var q0 = baked.local_q[(f - 1) * baked.bone_count + b]
            var q1 = baked.local_q[f * baked.bone_count + b]
            assert_true(q0.dot(q1) >= 0.0)

    print(
        "[Test 3] Timeline Pins & Foot-Slide Audit PASS (SquatPinTest max_slide_mm="
        + String(rep_squat.max_slide_mm)
        + ", Slash max_slide_mm="
        + String(rep_slash.max_slide_mm)
        + ", checked="
        + String(rep_squat.pin_frames_checked)
        + ")"
    )


def test_4_tween_overshoot_over_fade_and_mirror() raises:
    var rig = make_ninja_rig()
    var chest = rig.find_bone_by_slot("chest")
    var l_arm = rig.find_bone_by_slot("left:upperArm")
    var r_arm = rig.find_bone_by_slot("right:upperArm")

    # 1. Tween breakdown (0.5) & overshoot (1.25) & anticipation (-0.25)
    var clip = NekoClip("TweenTest", rig.bone_count(), 30, 20, False)
    var q0 = Quatn.from_euler_pyr(0.0, 0.0, 0.0)
    var q1 = Quatn.from_euler_pyr(0.0, 40.0, 0.0)
    clip.set_rot_key(chest, 0, q0, "linear")
    clip.set_rot_key(chest, 20, q1, "linear")

    tween_pose(clip, 10, 0.5)
    var p_mid = evaluate_clip_pose(rig, clip, 10.0)
    assert_true(p_mid.local_q[chest].angle_to(Quatn.from_euler_pyr(0.0, 20.0, 0.0)) < 1e-4)

    var clip_over = NekoClip("OvershootTest", rig.bone_count(), 30, 20, False)
    clip_over.set_rot_key(chest, 0, q0, "linear")
    clip_over.set_rot_key(chest, 20, q1, "linear")
    tween_pose(clip_over, 15, 1.25)  # 40 deg * 1.25 = 50 deg overshoot!
    var p_over = evaluate_clip_pose(rig, clip_over, 15.0)
    assert_true(p_over.local_q[chest].angle_to(Quatn.from_euler_pyr(0.0, 50.0, 0.0)) < 1e-4)

    var clip_anti = NekoClip("AnticipationTest", rig.bone_count(), 30, 20, False)
    clip_anti.set_rot_key(chest, 0, q0, "linear")
    clip_anti.set_rot_key(chest, 20, q1, "linear")
    tween_pose(clip_anti, 5, -0.25)  # 40 deg * -0.25 = -10 deg anticipation!
    var p_anti = evaluate_clip_pose(rig, clip_anti, 5.0)
    assert_true(p_anti.local_q[chest].angle_to(Quatn.from_euler_pyr(0.0, -10.0, 0.0)) < 1e-4)

    # 2. Dense mocap over/fade/hold range edit
    var dense = NekoClip("DenseMocap", rig.bone_count(), 30, 30, False)
    for f in range(31):
        dense.set_rot_key(chest, f, Quatn.from_euler_pyr(10.0, 0.0, 0.0), "linear")
    var delta = Quatn.from_euler_pyr(0.0, 30.0, 0.0)
    apply_over_range_edit(dense, chest, delta, 5, 25, 5, False)

    # Frame 3 (before range) untouched; frame 5 (fade start) weight 0; frame 15 (plateau) full additive delta
    var p_before = evaluate_clip_pose(rig, dense, 3.0)
    var p_start = evaluate_clip_pose(rig, dense, 5.0)
    var p_plateau = evaluate_clip_pose(rig, dense, 15.0)
    assert_true(p_before.local_q[chest].angle_to(Quatn.from_euler_pyr(10.0, 0.0, 0.0)) < 1e-4)
    assert_true(p_start.local_q[chest].angle_to(Quatn.from_euler_pyr(10.0, 0.0, 0.0)) < 1e-4)
    var expected_add = delta.mul(Quatn.from_euler_pyr(10.0, 0.0, 0.0)).normalized()
    assert_true(p_plateau.local_q[chest].angle_to(expected_add) < 1e-4)

    # Override / hold_mode=True
    var override_q = Quatn.from_euler_pyr(-20.0, 0.0, 0.0)
    apply_over_range_edit(dense, chest, override_q, 10, 20, 2, True)
    var p_hold = evaluate_clip_pose(rig, dense, 15.0)
    assert_true(p_hold.local_q[chest].angle_to(override_q) < 1e-4)

    # 3. L/R Mirroring: swaps left/right tracks & flips X/yaw/roll while preserving pitch
    var asym = NekoClip("Asym", rig.bone_count(), 30, 10, False)
    asym.set_rot_key(l_arm, 0, Quatn.from_euler_pyr(25.0, 30.0, 15.0))
    asym.set_rot_key(r_arm, 0, Quatn.from_euler_pyr(5.0, -10.0, -5.0))
    asym.set_key(0, 0, Quatn.from_euler_pyr(12.0, 20.0, 8.0), Vec3n(0.25, 0.90, 0.10), True)
    var mir = mirror_clip_lr(rig, asym)
    var pm = evaluate_clip_pose(rig, mir, 0.0)
    # Mirrored right arm gets mirrored original left arm (pitch +25, yaw -30, roll -15)
    assert_true(pm.local_q[r_arm].angle_to(Quatn.from_euler_pyr(25.0, -30.0, -15.0)) < 1e-4)
    # Mirrored hips X flipped to -0.25, Y/Z kept, yaw/roll flipped, pitch kept
    assert_true(abs(pm.local_p[0].x + 0.25) < 1e-6)
    assert_true(pm.local_q[0].angle_to(Quatn.from_euler_pyr(12.0, -20.0, -8.0)) < 1e-4)

    print("[Test 4] Tween (0.5/1.25/-0.25) + Over/Fade/Hold + L/R Mirroring PASS")


def test_5_prop_hold_handoffs() raises:
    var rig = make_ninja_rig()
    var slash = build_ninja_preset_clip(rig, "Slash")

    var p0 = evaluate_clip_pose(rig, slash, 0.0)
    var p3 = evaluate_clip_pose(rig, slash, 3.0)
    var p4 = evaluate_clip_pose(rig, slash, 4.0)
    var p19 = evaluate_clip_pose(rig, slash, 19.0)
    var p20 = evaluate_clip_pose(rig, slash, 20.0)

    assert_equal(len(p0.props), 1)
    assert_equal(p0.props[0].prop, "sword")
    assert_true(p0.props[0].visible)
    assert_equal(p0.props[0].bone, "spine")
    assert_equal(p3.props[0].bone, "spine")
    assert_equal(p4.props[0].bone, "rightHand")
    assert_equal(p19.props[0].bone, "rightHand")
    assert_equal(p20.props[0].bone, "leftHand")

    # Verify prop world position tracks parent bone + rotated offset
    var rh_idx = rig.resolve_bone("rightHand")
    var expected_pos = p4.world_p[rh_idx] + p4.world_q[rh_idx].rotate_vec(Vec3n(0.0, -0.02, 0.06))
    assert_true(p4.props[0].pos.dist(expected_pos) < 1e-9)

    # Verify empty bone hides/sheathes prop
    slash.add_hold(PropHold("sword", 28, "", Vec3n(), Vec3n()))
    var p28 = evaluate_clip_pose(rig, slash, 28.0)
    assert_false(p28.props[0].visible)
    assert_equal(p28.props[0].bone, "")

    print("[Test 5] Prop Hold Handoff Transitions (spine -> rightHand -> leftHand -> hidden) PASS")


def test_6_openpose_18_photo_to_pose_fitter() raises:
    var rig = make_ninja_rig()
    var slash = build_ninja_preset_clip(rig, "Slash")
    var walk = build_ninja_preset_clip(rig, "Walk")

    # Front view (0 deg) on dynamic Slash pose
    var p_slash = evaluate_clip_pose(rig, slash, 14.0)
    var kp_front = project_rig_to_openpose_18(rig, p_slash.world_p, 0.0)
    assert_equal(len(kp_front), 18)
    var fit_front = fit_openpose_18_to_rig(rig, kp_front, 0.0)
    assert_equal(fit_front.matched_joints, 14)
    assert_true(fit_front.reproj_error < 0.02)

    # Three-quarter view (25 deg) on Walk stride pose
    var p_walk = evaluate_clip_pose(rig, walk, 12.0)
    var kp_34 = project_rig_to_openpose_18(rig, p_walk.world_p, 25.0)
    var fit_34 = fit_openpose_18_to_rig(rig, kp_34, 25.0)
    assert_equal(fit_34.matched_joints, 14)
    assert_true(fit_34.reproj_error < 0.02)

    print(
        "[Test 6] OpenPose 18-pt Photo-to-Pose Fitter PASS (front_err="
        + String(fit_front.reproj_error)
        + ", view25_err="
        + String(fit_34.reproj_error)
        + ")"
    )


def test_7_binary_glb_export_and_all_presets() raises:
    var rig = make_ninja_rig()
    var squat = build_ninja_preset_clip(rig, "SquatPinTest")
    var glb = export_baked_clip_glb(rig, squat)

    # Verify GLB header & chunk layout
    assert_true(len(glb) >= 28)
    assert_equal(_read_u32_le(glb, 0), GLB_MAGIC)
    assert_equal(_read_u32_le(glb, 4), GLB_VERSION)
    assert_equal(Int(_read_u32_le(glb, 8)), len(glb))

    var json_len = Int(_read_u32_le(glb, 12))
    assert_equal(_read_u32_le(glb, 16), GLB_CHUNK_JSON)
    assert_equal(json_len % 4, 0)

    var bin_hdr = 20 + json_len
    var bin_len = Int(_read_u32_le(glb, bin_hdr))
    assert_equal(_read_u32_le(glb, bin_hdr + 4), GLB_CHUNK_BIN)
    assert_equal(bin_len % 4, 0)
    assert_equal(bin_hdr + 8 + bin_len, len(glb))

    # Parse embedded glTF 2.0 JSON chunk to verify skeleton & animation channels
    var json_slice = List[UInt8](capacity=json_len)
    for i in range(json_len):
        json_slice.append(glb[20 + i])
    var doc = parse_json(json_slice)
    assert_true(doc.valid)
    var nodes_node = doc.object_get(doc.root, "nodes")
    assert_equal(doc.array_size(nodes_node), 19)
    var anims_node = doc.object_get(doc.root, "animations")
    assert_equal(doc.array_size(anims_node), 1)
    var anim0 = doc.at(anims_node, 0)
    assert_equal(doc.text(doc.object_get(anim0, "name"), ""), "SquatPinTest")
    # 19 rotation channels + 1 root translation channel = 20 channels/samplers
    assert_equal(doc.array_size(doc.object_get(anim0, "samplers")), 20)
    assert_equal(doc.array_size(doc.object_get(anim0, "channels")), 20)

    # Expected BIN float32 size: 31 frames * (4 + 19*16 + 12) = 31 * 320 = 9920 bytes
    assert_equal(bin_len, 31 * (4 + 19 * 16 + 12))

    # Run all 7 Ninja presets + SquatPinTest suite and full demo runner
    var suite_json = run_neko_anim_presets_suite()
    assert_true(_contains(suite_json, '"all_ok":true'))
    assert_true(_contains(suite_json, '"preset_count":8'))
    assert_true(_contains(suite_json, '"total_nans":0'))

    var demo_json = run_neko_anim_demo()
    assert_true(_contains(demo_json, '"all_ok":true'))

    print(
        "[Test 7] Binary glTF 2.0 .glb Export & 8 Presets Suite PASS (SquatPinTest glb_bytes="
        + String(len(glb))
        + ", suite="
        + suite_json
        + ")"
    )


def test_8_character_pov_mcp_agent_session_and_guards() raises:
    var s = NekoAnimAgentSession()
    var r_status = s.call("status", "{}")
    assert_true(_contains(r_status, '"ok":true'))
    assert_true(_contains(r_status, '"dirty":false'))

    # Turn character chest -> sets dirty=true
    var r_turn = s.call("turn", '{"bone":"chest","frame":10,"pitch":12.0,"yaw":25.0,"roll":-5.0}')
    assert_true(_contains(r_turn, '"ok":true'))
    assert_true(_contains(r_turn, '"dirty":true'))

    # Safety refusal: loading a preset while dirty without discard=true MUST be refused!
    var r_refused = s.call("preset", '{"name":"Slash"}')
    assert_true(_contains(r_refused, '"ok":false'))
    assert_true(_contains(r_refused, '"error":"dirty_unsaved"'))

    # Allowed with discard=true
    var r_loaded = s.call("preset", '{"name":"SquatPinTest","discard":true}')
    assert_true(_contains(r_loaded, '"ok":true'))
    assert_true(_contains(r_loaded, '"dirty":false'))

    # Exercise pin, unpin, tween, over_edit, mirror, hold_prop, openpose_fit, foot_slide_audit
    assert_true(_contains(s.call("foot_slide_audit", "{}"), '"passed":true'))
    assert_true(_contains(s.call("pin", '{"id":"hand_pin","limb":"rightHand","start":0,"end":10}'), '"ok":true'))
    assert_true(_contains(s.call("unpin", '{"id":"hand_pin"}'), '"removed":1'))
    assert_true(_contains(s.call("tween", '{"frame":4,"ratio":0.5}'), '"ok":true'))
    assert_true(_contains(s.call("over_edit", '{"bone":"head","start":0,"end":10,"fade":2,"yaw":15.0}'), '"ok":true'))
    assert_true(_contains(s.call("hold_prop", '{"prop":"kunai","frame":0,"bone":"leftHand"}'), '"ok":true'))
    assert_true(_contains(s.call("openpose_fit", '{"view_deg":0.0}'), '"ok":true'))
    assert_true(_contains(s.call("mirror", "{}"), '"ok":true'))

    # File export overwrite safety guard
    var out_path = "/tmp/flint_test_neko_anim_guard.glb"
    _ = remove_file(out_path)
    var r_exp1 = s.call("export_glb", '{"path":"' + out_path + '"}')
    assert_true(_contains(r_exp1, '"written":true'))
    assert_true(file_size(out_path) > 1000)

    # Second export to same path without overwrite=true MUST be refused!
    var r_exp_refuse = s.call("export_glb", '{"path":"' + out_path + '"}')
    assert_true(_contains(r_exp_refuse, '"ok":false'))
    assert_true(_contains(r_exp_refuse, '"error":"file_exists"'))

    # With overwrite=true succeeds
    var r_exp_ok = s.call("export_glb", '{"path":"' + out_path + '","overwrite":true}')
    assert_true(_contains(r_exp_ok, '"written":true'))
    _ = remove_file(out_path)

    # Verify high-level agent demo runner
    var agent_json = run_neko_anim_agent_demo()
    assert_true(_contains(agent_json, '"all_ok":true'))

    print("[Test 8] Character-POV MCP Session & Discard/Overwrite Guards PASS (" + agent_json + ")")


def main() raises:
    test_1_six_ecosystem_autorig_and_rest_validator()
    test_2_analytic_two_bone_ik_and_antiflip()
    test_3_timeline_pins_and_squat_foot_slide_audit()
    test_4_tween_overshoot_over_fade_and_mirror()
    test_5_prop_hold_handoffs()
    test_6_openpose_18_photo_to_pose_fitter()
    test_7_binary_glb_export_and_all_presets()
    test_8_character_pov_mcp_agent_session_and_guards()
    print("=== ALL 8 NEKO-ANIMATOR TESTS PASSED ===")
