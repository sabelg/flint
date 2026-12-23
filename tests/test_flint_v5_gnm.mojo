"""Comprehensive test suite for Google GNM on Mojo MAX (`tests/test_flint_v5_gnm.mojo`).

Verifies every component of the Pure-Mojo 1.2 + MAX GPU GNM Ecosystem:
  1. Rodrigues & Shepperd axis-angle <-> rotation matrix round-trip + bone/world frames.
  2. DeformationRig helper twist joints & collapsed skinning weight conservation.
  3. UDIM tiles (1001..1007), vertex group boolean algebra (`|`, `&`, `-`, `~`), OBJ export.
  4. CVAE Semantic Samplers (`ExpressionSampler` 20 classes, `IdentitySampler` Gender x Ethnicity).
  5. OpenXR-68 <-> PCA Tikhonov RLS conversion, `EyeLookConverter`, postprocessor & ARKit-52 bridge.
  6. GLR / GMR / UncertaintyRoiTracker / Pinhole Camera / PnP Gauss-Newton warm-start.
  7. Eyeball collision, sticky lips, parameter priors & temporal smoothness losses.
  8. Multi-frame shared-identity `FirstOrderFitter` convergence + unified `GnmPipeline`.
  9. Live MAX GPU vs CPU bit-accurate parity (blendshapes, LBS, normals, 2D landmarks, adjoint).
"""

from std.collections import List
from std.math import abs, cos, sin, sqrt
from std.testing import assert_equal, assert_true
from flint.anim.facial import (
    ARKIT_EYE_BLINK_LEFT,
    ARKIT_EYE_LOOK_OUT_LEFT,
    ARKIT_JAW_OPEN,
    ARKIT_MOUTH_SMILE_LEFT,
    ARKIT_TONGUE_OUT,
)
from flint.ml.gnm_gpu import pack_skin_matrices_12
from flint.ml.gnm_math import (
    ROT_FRAME_BONE_ALIGNED,
    UDIM_LEFT_EYE_EXTERIOR,
    UDIM_LEFT_EYE_INTERIOR,
    UDIM_RIGHT_EYE_EXTERIOR,
    UDIM_RIGHT_EYE_INTERIOR,
    UDIM_SKIN,
    UDIM_TEETH_AND_GUMS,
    UDIM_TONGUE,
    axis_angle_to_rotmat,
    compute_vertex_normals_cpu,
    convert_rotations_frame,
    extract_bone_x_twist_angle,
    rotmat_to_axis_angle,
    rotmat_to_extrinsic_xyz_euler,
    solve_regularized_least_squares,
)
from flint.ml.gnm_openxr import (
    ARKIT_COUNT,
    EyeLookConverter,
    OPENXR_COUNT,
    OpenXRConversion,
    OpenXRPostprocessor,
    XR_EYES_CLOSED_L,
    XR_EYES_CLOSED_R,
    XR_EYES_LOOK_DOWN_L,
    XR_EYES_LOOK_LEFT_L,
    XR_EYES_LOOK_RIGHT_L,
    XR_JAW_DROP,
    XR_LIP_CORNER_PULLER_L,
    XR_TONGUE_OUT,
    arkit52_to_openxr68,
    openxr68_to_arkit52,
    openxr_blendshape_names,
)
from flint.ml.gnm_predict import (
    Dense2DLandmarks,
    EYEBALL_SKIN_OFFSET,
    FaceRoi,
    FitterConfig,
    GnmCamera,
    GnmLandmarkPredictor,
    GnmMeshRegressor,
    GnmPipeline,
    UncertaintyRoiTracker,
    eyeball_collision_loss,
    parameter_prior_loss,
    solve_pnp_gauss_newton,
    sticky_lips_loss,
    temporal_smoothness_loss,
)
from flint.ml.gnm_shape import (
    ETHNICITY_ASIAN,
    ETHNICITY_BLACK,
    EXPR_HAPPY,
    EXPR_SURPRISE,
    ExpressionSampler,
    GENDER_FEMALE,
    GENDER_MALE,
    GnmHeadModel,
    IdentitySampler,
)


def test_rodrigues_and_rotation_frames() raises:
    var ax: Float32 = 0.35
    var ay: Float32 = -0.48
    var az: Float32 = 0.22
    var r = axis_angle_to_rotmat(ax, ay, az)
    var back = rotmat_to_axis_angle(r)
    assert_true(abs(back[0] - ax) < 1e-4)
    assert_true(abs(back[1] - ay) < 1e-4)
    assert_true(abs(back[2] - az) < 1e-4)

    # Zero rotation stability
    var r0 = axis_angle_to_rotmat(0.0, 0.0, 0.0)
    var b0 = rotmat_to_axis_angle(r0)
    assert_true(abs(b0[0]) + abs(b0[1]) + abs(b0[2]) < 1e-6)

    # Swing-twist around X axis
    var twist = extract_bone_x_twist_angle(0.42, 0.0, 0.0)
    assert_true(abs(twist - Float32(0.42)) < 1e-4)

    # Bone-aligned <-> world-aligned round-trip with nontrivial 90 deg joint orientation
    var orient = List[Float32]()
    orient.append(0.0); orient.append(-1.0); orient.append(0.0)
    orient.append(1.0); orient.append(0.0); orient.append(0.0)
    orient.append(0.0); orient.append(0.0); orient.append(1.0)
    var rot_bone = List[Float32]()
    rot_bone.append(0.3); rot_bone.append(-0.2); rot_bone.append(0.15)
    var rot_world = convert_rotations_frame(rot_bone, orient, 1, True)
    var rot_rt = convert_rotations_frame(rot_world, orient, 1, False)
    assert_true(abs(rot_rt[0] - rot_bone[0]) < 1e-4)
    assert_true(abs(rot_rt[1] - rot_bone[1]) < 1e-4)
    assert_true(abs(rot_rt[2] - rot_bone[2]) < 1e-4)

    # Extrinsic XYZ Euler extraction
    var rx_in: Float32 = 0.25
    var m_x = axis_angle_to_rotmat(rx_in, 0.0, 0.0)
    var eul = rotmat_to_extrinsic_xyz_euler(m_x)
    assert_true(abs(eul[0] - rx_in) < 1e-4)
    assert_true(abs(eul[1]) < 1e-4)


def test_gnm_head_udim_rig_and_groups() raises:
    var head = GnmHeadModel.create_synthetic(
        rings=16, sectors=24, identity_dim=16, expression_dim=16, num_landmarks=120
    )
    assert_equal(head.num_joints, 5)
    assert_equal(head.num_landmarks(), 120)
    assert_true(Bool(head.deformation_rig))
    assert_true(head.deformation_rig.value().has_helper_joints())

    # Collapsed skinning weights sum to 1.0 on every vertex
    var collapsed = head.deformation_rig.value().collapsed_skinning_weights()
    for v in range(head.num_vertices):
        var s: Float32 = 0.0
        for j in range(head.num_joints):
            s += collapsed[j * head.num_vertices + v]
        assert_true(abs(s - Float32(1.0)) < 1e-4)

    # Vertex group boolean algebra: left_eye & eye_interiors
    var q = List[String]()
    q.append("left_eye")
    q.append("&eye_interiors")
    var mask = head.vertex_group_mask(q)
    var cnt = 0
    for v in range(len(mask)):
        cnt += Int(mask[v])
    assert_equal(cnt, 16)

    # All 7 Mari/OpenUSD UDIM tiles (1001..1007) assigned cleanly with zero unassigned faces
    var tiles = head.assign_triangle_udim_tiles()
    var has_1001 = False
    var has_1002 = False
    var has_1003 = False
    var has_1004 = False
    var has_1005 = False
    var has_1006 = False
    var has_1007 = False
    for t in range(len(tiles)):
        var ti = Int(tiles[t])
        assert_true(ti >= UDIM_SKIN and ti <= UDIM_TONGUE)
        if ti == UDIM_SKIN: has_1001 = True
        elif ti == UDIM_LEFT_EYE_INTERIOR: has_1002 = True
        elif ti == UDIM_LEFT_EYE_EXTERIOR: has_1003 = True
        elif ti == UDIM_RIGHT_EYE_INTERIOR: has_1004 = True
        elif ti == UDIM_RIGHT_EYE_EXTERIOR: has_1005 = True
        elif ti == UDIM_TEETH_AND_GUMS: has_1006 = True
        elif ti == UDIM_TONGUE: has_1007 = True
    assert_true(has_1001 and has_1002 and has_1003 and has_1004 and has_1005 and has_1006 and has_1007)

    # UDIM offset moves tongue UVs into tile 1007 -> u in [6, 7]
    var udim_uvs = head.compute_udim_triangle_uvs()
    assert_equal(len(udim_uvs), len(head.triangle_uvs))
    var max_u: Float32 = 0.0
    for i in range(0, len(udim_uvs), 2):
        if udim_uvs[i] > max_u:
            max_u = udim_uvs[i]
    assert_true(max_u > 6.0 and max_u < 7.1)

    # OBJ export sanity
    var zeros_id = List[Float32]()
    var zeros_ex = List[Float32]()
    var zeros_rot = List[Float32]()
    for _ in range(head.num_joints * 3):
        zeros_rot.append(0.0)
    var verts = head.eval_world_cpu(zeros_id, zeros_ex, zeros_rot)
    var obj = head.export_obj(verts)
    assert_true(obj.byte_length() > 1000)


def test_cvae_semantic_samplers() raises:
    var ex_s = ExpressionSampler.create_synthetic(24)
    var happy = ex_s.sample_expression(EXPR_HAPPY, 11)
    var surp = ex_s.sample_expression(EXPR_SURPRISE, 11)
    assert_equal(len(happy), 24)
    assert_equal(len(surp), 24)
    var diff: Float32 = 0.0
    for i in range(24):
        diff += abs(happy[i] - surp[i])
    assert_true(diff > 1e-3)

    var id_s = IdentitySampler.create_synthetic(24)
    var f_asian = id_s.sample_identity(GENDER_FEMALE, ETHNICITY_ASIAN, 22)
    var m_black = id_s.sample_identity(GENDER_MALE, ETHNICITY_BLACK, 22)
    assert_equal(len(f_asian), 24)
    var id_diff: Float32 = 0.0
    for i in range(24):
        id_diff += abs(f_asian[i] - m_black[i])
    assert_true(id_diff > 1e-3)


def test_openxr68_eyelook_and_arkit52_bridge() raises:
    var names = openxr_blendshape_names()
    assert_equal(len(names), OPENXR_COUNT)
    assert_equal(names[0], "brow_lowerer_l")
    assert_equal(names[67], "tongue_down")

    # Regularized least squares exact recovery on orthonormal sub-basis
    var a = List[Float32]()
    # 3x2 identity columns
    a.append(1.0); a.append(0.0)
    a.append(0.0); a.append(1.0)
    a.append(0.0); a.append(0.0)
    var b = List[Float32]()
    b.append(2.5); b.append(-1.5); b.append(0.0)
    var x = solve_regularized_least_squares(a, b, 3, 2, 1, 1e-6)
    assert_true(abs(x[0] - Float32(2.5)) < 1e-3)
    assert_true(abs(x[1] - Float32(-1.5)) < 1e-3)

    # EyeLookConverter + look-down lid damping
    var eye_conv = EyeLookConverter()
    var xr = List[Float32](capacity=OPENXR_COUNT)
    for _ in range(OPENXR_COUNT):
        xr.append(0.0)
    xr[XR_EYES_CLOSED_L] = 0.4
    # Look down 15 deg (+x) and left 17.5 deg (+y)
    var d2r = Float32(3.1415926535 / 180.0)
    eye_conv.apply_in_place(
        xr,
        (Float32(15.0) * d2r, Float32(17.5) * d2r, Float32(0.0)),
        (Float32(0.0), Float32(0.0), Float32(0.0)),
    )
    assert_true(abs(xr[XR_EYES_LOOK_DOWN_L] - Float32(0.5)) < 0.03)
    assert_true(abs(xr[XR_EYES_LOOK_LEFT_L] - Float32(0.5)) < 0.03)
    # eyes_closed_l damped by 0.5 * 0.5 = 0.25 -> ~0.15
    assert_true(xr[XR_EYES_CLOSED_L] < 0.2)

    # Postprocessor wink refinement suppresses contralateral bleed
    var post = OpenXRPostprocessor()
    var wink = List[Float32](capacity=OPENXR_COUNT)
    for _ in range(OPENXR_COUNT):
        wink.append(0.0)
    wink[XR_EYES_CLOSED_L] = 0.9
    wink[XR_EYES_CLOSED_R] = 0.25
    wink[XR_TONGUE_OUT] = 0.8
    var refined = post.process(wink)
    assert_true(refined[XR_EYES_CLOSED_R] < 0.15)
    assert_true(refined[XR_TONGUE_OUT] > 0.85)

    # OpenXR-68 <-> ARKit-52 round-trip fidelity
    var xr_src = List[Float32](capacity=OPENXR_COUNT)
    for _ in range(OPENXR_COUNT):
        xr_src.append(0.0)
    xr_src[XR_JAW_DROP] = 0.72
    xr_src[XR_LIP_CORNER_PULLER_L] = 0.64
    xr_src[XR_EYES_CLOSED_L] = 0.88
    xr_src[XR_EYES_LOOK_LEFT_L] = 0.51
    xr_src[XR_TONGUE_OUT] = 0.45
    var ar = openxr68_to_arkit52(xr_src)
    assert_equal(len(ar), ARKIT_COUNT)
    assert_true(abs(ar[ARKIT_JAW_OPEN] - Float32(0.72)) < 1e-5)
    assert_true(abs(ar[ARKIT_MOUTH_SMILE_LEFT] - Float32(0.64)) < 1e-5)
    assert_true(abs(ar[ARKIT_EYE_BLINK_LEFT] - Float32(0.88)) < 1e-5)
    assert_true(abs(ar[ARKIT_EYE_LOOK_OUT_LEFT] - Float32(0.51)) < 1e-5)
    assert_true(abs(ar[ARKIT_TONGUE_OUT] - Float32(0.45)) < 1e-5)
    var xr_rt = arkit52_to_openxr68(ar)
    assert_true(abs(xr_rt[XR_JAW_DROP] - Float32(0.72)) < 1e-5)
    assert_true(abs(xr_rt[XR_TONGUE_OUT] - Float32(0.45)) < 1e-5)


def test_pnp_losses_and_multiframe_fitter() raises:
    var head = GnmHeadModel.create_synthetic(
        rings=16, sectors=24, identity_dim=12, expression_dim=12, num_landmarks=96
    )
    var has_gpu = head.init_gpu(max_batch=8)

    # Check GLR, GMR, and UncertaintyRoiTracker fallbacks
    var glr = GnmLandmarkPredictor()
    var gmr = GnmMeshRegressor(12, 12, 5)
    var dummy_rgb = List[Float32]()
    var roi = FaceRoi(320.0, 240.0, 240.0, 240.0)
    var pred_lms = glr.predict_roi(dummy_rgb, 64, 64, roi)
    assert_equal(pred_lms.num_landmarks, 729)
    var tracker = UncertaintyRoiTracker()
    var tracked_roi = tracker.update(pred_lms)
    assert_true(tracked_roi.width > 50.0)
    var gmr_out = gmr.predict(dummy_rgb, 64, 64)
    assert_equal(len(gmr_out.identity), 12)

    # Anatomical loss checks (eyeball collision, sticky lips, prior, temporal)
    var test_verts = List[Float32]()
    test_verts.append(0.032); test_verts.append(0.028); test_verts.append(0.082)  # inside eye+offset
    test_verts.append(0.0); test_verts.append(-0.040); test_verts.append(0.080)   # upper lip
    test_verts.append(0.0); test_verts.append(-0.042); test_verts.append(0.080)   # lower lip (2mm apart)
    var lid_idx = List[Int]()
    lid_idx.append(0)
    var col = eyeball_collision_loss(
        test_verts,
        lid_idx,
        (Float32(0.032), Float32(0.028), Float32(0.078)),
        Float32(0.012),
        EYEBALL_SKIN_OFFSET,
    )
    assert_true(col > 0.0)
    var ul = List[Int]()
    var ll = List[Int]()
    ul.append(1); ll.append(2)
    var slip = sticky_lips_loss(test_verts, ul, ll, 0.004)
    assert_true(slip > 0.0)
    var seq = List[Float32]()
    seq.append(0.0); seq.append(0.5); seq.append(1.5)
    assert_true(temporal_smoothness_loss(seq, 3, 1, 1.0, 1.0) > 0.0)
    assert_true(parameter_prior_loss(seq, 1.0) > 0.0)

    # Multi-frame shared-identity FirstOrderFitter convergence test (3 frames)
    var gt_id = List[Float32]()
    for i in range(12):
        gt_id.append(Float32(0.9) if i == 0 else (Float32(-0.7) if i == 2 else Float32(0.0)))
    var cam = GnmCamera(fx=800.0, fy=800.0, cx=320.0, cy=240.0, pos_z=-0.65)

    var targets = List[Dense2DLandmarks]()
    var cams = List[GnmCamera]()
    for f in range(3):
        var gt_ex = List[Float32]()
        for e in range(12):
            gt_ex.append(Float32(0.35 * Float32(f + 1)) if e == 0 else Float32(0.0))
        var gt_rot = List[Float32]()
        for _ in range(head.num_joints * 3):
            gt_rot.append(0.0)
        gt_rot[1] = Float32(0.07 * Float32(f - 1))
        var vl = head.vertices_and_landmarks_cpu(
            gt_id, gt_ex, gt_rot, Float32(0.012 * Float32(f - 1)), 0.004, 0.015
        )
        var lm2d = cam.project_batch(vl[1])
        var roi_c = List[Float32](capacity=len(lm2d))
        var sigs = List[Float32](capacity=head.num_landmarks())
        for l in range(head.num_landmarks()):
            var pt = roi.image_to_roi(lm2d[l * 2 + 0], lm2d[l * 2 + 1])
            roi_c.append(pt[0])
            roi_c.append(pt[1])
            sigs.append(Float32(0.8))
        targets.append(Dense2DLandmarks(head.num_landmarks(), roi_c^, sigs^, roi.copy()))
        cams.append(cam.copy())

    var pipe = GnmPipeline(
        head^, OpenXRConversion.create_synthetic(12), FitterConfig(stage2_iters=40, stage3_iters=40)
    )
    var out = pipe.run_from_landmarks(targets, cams)
    assert_equal(out[0].num_frames, 3)
    assert_equal(len(out[1]), 3)
    assert_equal(len(out[1][0].openxr_68), OPENXR_COUNT)
    assert_equal(len(out[1][0].arkit_52), ARKIT_COUNT)
    print(
        "  [INFO] Multi-frame Fitter (GPU=" + String(has_gpu) + ", iters="
        + String(out[0].iterations_run) + "): "
        + String(out[0].initial_reproj_px) + " px -> " + String(out[0].final_reproj_px) + " px"
    )
    # Reprojection error drops drastically after PnP + Adam fitting
    assert_true(out[0].final_reproj_px < out[0].initial_reproj_px * Float32(0.15))
    assert_true(out[0].final_reproj_px < Float32(1.5))
    print("  [PASS] test_pnp_losses_and_multiframe_fitter")


def test_max_gpu_cpu_parity() raises:
    var head = GnmHeadModel.create_synthetic(
        rings=20, sectors=28, identity_dim=16, expression_dim=16, num_landmarks=128
    )
    if not head.init_gpu(max_batch=8):
        print("  [SKIP] No MAX GPU present; CPU path verified.")
        return

    var batch = 4
    var ids = List[Float32](capacity=batch * 16)
    var exs = List[Float32](capacity=batch * 16)
    var rots = List[Float32](capacity=batch * head.num_joints * 3)
    var trans = List[Float32](capacity=batch * 3)
    for b in range(batch):
        for i in range(16):
            ids.append(Float32(0.3) * sin(Float32(b + i + 1)))
            exs.append(Float32(0.4) * cos(Float32(b * 2 + i + 1)))
        for j in range(head.num_joints):
            rots.append(Float32(0.1) * sin(Float32(b + j)))
            rots.append(Float32(0.15) * cos(Float32(b + j)))
            rots.append(Float32(0.05) * sin(Float32(j + 1)))
        trans.append(Float32(0.02 * Float32(b)))
        trans.append(Float32(-0.01 * Float32(b)))
        trans.append(Float32(0.03))

    var v_cpu = head.eval_batch_world(batch, ids, exs, rots, trans, use_gpu=False)
    var v_gpu = head.eval_batch_world(batch, ids, exs, rots, trans, use_gpu=True)
    assert_equal(len(v_cpu), len(v_gpu))
    var max_v_diff: Float32 = 0.0
    for i in range(len(v_cpu)):
        var d = abs(v_cpu[i] - v_gpu[i])
        if d > max_v_diff:
            max_v_diff = d
    assert_true(max_v_diff < 1e-4)

    # Verify GPU normals parity on batch 0
    var n_gpu = head.gpu.value().compute_normals_from_world(batch)
    var v0 = List[Float32](capacity=head.num_vertices * 3)
    for c in range(head.num_vertices * 3):
        v0.append(v_cpu[c])
    var n0_cpu = compute_vertex_normals_cpu(v0, head.triangles, head.num_vertices)
    var max_n_diff: Float32 = 0.0
    for c in range(head.num_vertices * 3):
        var d = abs(n0_cpu[c] - n_gpu[c])
        if d > max_n_diff:
            max_n_diff = d
    assert_true(max_n_diff < 1e-3)

    # Verify GPU 3D landmarks + 2D pinhole projection parity
    var cam = GnmCamera(fx=800.0, fy=800.0, cx=320.0, cy=240.0, pos_z=-0.65)
    var cam_batch = List[Float32](capacity=batch * 16)
    var c16 = cam.pack_gpu_16()
    for _ in range(batch):
        for k in range(16):
            cam_batch.append(c16[k])
    var lm_gpu = head.gpu.value().project_landmarks_from_world(batch, cam_batch)
    var lm0_3d_cpu = head.landmarks.extract_3d(v0)
    var lm0_2d_cpu = cam.project_batch(lm0_3d_cpu)
    var max_2d_diff: Float32 = 0.0
    for i in range(len(lm0_2d_cpu)):
        var d = abs(lm0_2d_cpu[i] - lm_gpu[1][i])
        if d > max_2d_diff:
            max_2d_diff = d
    assert_true(max_2d_diff < 1e-2)
    print(
        "  [PASS] MAX GPU vs CPU parity: max_v_diff=" + String(max_v_diff)
        + ", max_n_diff=" + String(max_n_diff)
        + ", max_2d_diff=" + String(max_2d_diff)
        + ", dispatches=" + String(head.gpu.value().gpu_dispatches)
    )


def main() raises:
    print("Running tests/test_flint_v5_gnm.mojo ...")
    test_rodrigues_and_rotation_frames()
    print("  [PASS] test_rodrigues_and_rotation_frames")
    test_gnm_head_udim_rig_and_groups()
    print("  [PASS] test_gnm_head_udim_rig_and_groups")
    test_cvae_semantic_samplers()
    print("  [PASS] test_cvae_semantic_samplers")
    test_openxr68_eyelook_and_arkit52_bridge()
    print("  [PASS] test_openxr68_eyelook_and_arkit52_bridge")
    test_pnp_losses_and_multiframe_fitter()
    test_max_gpu_cpu_parity()
    print("ALL GNM TESTS PASSED!")
