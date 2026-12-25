"""Flint v5 FormFrame-Inspired Pure-Mojo Pipeline Verification Suite (`test_flint_v5_formframe_pipeline.mojo`).

Tests all 5 MIT-clean Pure-Mojo 1.2 modules end-to-end:
  1. Skin-aware QEM Retopo & High-to-Low-Poly Ray-Cage Baking (`flint.assets.retopo_bake`)
  2. Weight-Transfer Apparel Skinning & Rigid Bone Attachment (`flint.anim.apparel_transfer`)
  3. JSON-First Visual/Motion QA, Diff Heatmaps & `suggested_patches` (`flint.render.qa_score`)
  4. Skeleton-Free Silhouette Fitting, Visual Hull, Auto Foot-Lock & Audio Beat/Combat Sync
     (`flint.anim.silhouette_fit`, `flint.audio.beat_sync`)
  5. DAG Agentic Batch Pipeline, NIST SHA-256 Cache & Look/Material Presets (`flint.devtools.agent_batch`)
"""
from std.collections import List
from std.math import abs, cos, sin, sqrt
from std.testing import assert_equal, assert_false, assert_true

from flint.anim.apparel_transfer import (
    TransferConfig,
    attach_rigid_to_bone,
    transfer_skin_weights,
)
from flint.anim.silhouette_fit import (
    OrthoPanelCamera,
    build_visual_hull,
    calibrate_panel_camera,
    detect_and_lock_feet,
    extract_silhouette_mask,
    fit_chain_to_silhouette,
    mask_iou,
    rasterize_capsule_chain,
)
from flint.assets.model import NativeMesh
from flint.assets.retopo_bake import (
    BakeConfig,
    RetopoConfig,
    bake_maps,
    inspect_mesh_topology,
    retopo_mesh,
)
from flint.audio.beat_sync import (
    BeatDetectConfig,
    compute_game_timing_retime,
    detect_beats,
    snap_hit_to_nearest_beat,
)
from flint.core.math import Vec3
from flint.devtools.agent_batch import (
    BatchPipeline,
    BatchStep,
    resolve_look_preset,
    resolve_material_preset,
    sha256_hex,
)
from flint.render.qa_score import (
    QaRoi,
    QaThresholds,
    render_silhouette_diff_heatmap,
    score_motion_trajectories,
    score_silhouette_masks,
)


def _make_watertight_cube(half: Float32 = 0.5) -> NativeMesh:
    var m = NativeMesh()
    var pts = List[Vec3]()
    pts.append(Vec3(-half, -half, -half))
    pts.append(Vec3(half, -half, -half))
    pts.append(Vec3(half, half, -half))
    pts.append(Vec3(-half, half, -half))
    pts.append(Vec3(-half, -half, half))
    pts.append(Vec3(half, -half, half))
    pts.append(Vec3(half, half, half))
    pts.append(Vec3(-half, half, half))
    for i in range(8):
        m.positions.append(pts[i].x)
        m.positions.append(pts[i].y)
        m.positions.append(pts[i].z)
    var idx = List[Int]()
    # 12 triangles forming closed watertight cube
    idx.append(0); idx.append(2); idx.append(1); idx.append(0); idx.append(3); idx.append(2)
    idx.append(4); idx.append(5); idx.append(6); idx.append(4); idx.append(6); idx.append(7)
    idx.append(0); idx.append(1); idx.append(5); idx.append(0); idx.append(5); idx.append(4)
    idx.append(2); idx.append(3); idx.append(7); idx.append(2); idx.append(7); idx.append(6)
    idx.append(0); idx.append(4); idx.append(7); idx.append(0); idx.append(7); idx.append(3)
    idx.append(1); idx.append(2); idx.append(6); idx.append(1); idx.append(6); idx.append(5)
    m.indices = idx^
    return m^


def _make_skinned_grid(nx: Int, ny: Int, y_offset: Float32 = 0.0, z_offset: Float32 = 0.0, skinned: Bool = True) -> NativeMesh:
    var m = NativeMesh()
    for iy in range(ny + 1):
        var v = Float32(iy) / Float32(ny)
        var py = y_offset + v * Float32(2.0)
        for ix in range(nx + 1):
            var u = Float32(ix) / Float32(nx)
            var px = (u - Float32(0.5)) * Float32(1.2)
            var pz = z_offset + sin(u * Float32(3.14159)) * Float32(0.08)
            m.positions.append(px); m.positions.append(py); m.positions.append(pz)
            m.normals.append(Float32(0.0)); m.normals.append(Float32(0.0)); m.normals.append(Float32(1.0))
            m.texcoords.append(u); m.texcoords.append(v)
            m.colors.append(UInt8(220)); m.colors.append(UInt8(60)); m.colors.append(UInt8(40)); m.colors.append(UInt8(255))
            if skinned:
                # Bone 0 on lower half, Bone 1 on upper half, smooth joint transition near v=0.5
                var w1 = max(Float32(0.0), min(Float32(1.0), (v - Float32(0.35)) / Float32(0.30)))
                var w0 = Float32(1.0) - w1
                m.joints.append(UInt16(0)); m.joints.append(UInt16(1)); m.joints.append(UInt16(0)); m.joints.append(UInt16(0))
                m.weights.append(w0); m.weights.append(w1); m.weights.append(Float32(0.0)); m.weights.append(Float32(0.0))
    for iy in range(ny):
        for ix in range(nx):
            var i0 = iy * (nx + 1) + ix
            var i1 = i0 + 1
            var i2 = i0 + (nx + 1) + 1
            var i3 = i0 + (nx + 1)
            m.indices.append(i0); m.indices.append(i1); m.indices.append(i2)
            m.indices.append(i0); m.indices.append(i2); m.indices.append(i3)
    return m^


def test_retopo_and_bake() raises:
    # 1a. Watertight cube topology check
    var cube = _make_watertight_cube()
    var cst = inspect_mesh_topology(cube)
    assert_true(cst.watertight)
    assert_equal(cst.boundary_edges, 0)
    assert_equal(cst.non_manifold_edges, 0)

    # 1b. Skin-aware QEM decimation preserves skin weights & reduces triangle count
    var hi = _make_skinned_grid(6, 6, 0.0, 0.0, True)  # 72 tris
    var res = retopo_mesh(hi, RetopoConfig(target_faces=36, joint_protect=6.0, preserve_skin=True))
    assert_equal(res.input_faces, 72)
    assert_true(res.output_faces <= 40)
    assert_true(res.output_faces >= 24)
    assert_true(res.collapses_performed > 0)
    var vc = len(res.mesh.positions) // 3
    assert_equal(len(res.mesh.weights), vc * 4)
    # Every vertex's 4 skin weights must stay normalized to 1.0
    for v in range(vc):
        var s = (
            res.mesh.weights[v * 4]
            + res.mesh.weights[v * 4 + 1]
            + res.mesh.weights[v * 4 + 2]
            + res.mesh.weights[v * 4 + 3]
        )
        assert_true(abs(s - Float32(1.0)) < Float32(0.01))
    assert_true(res.to_json(compact=False).find("\"out_faces\"").or_else(-1) >= 0)

    # 1c. High-to-low ray-cage baking (Normal + Albedo + AO)
    var low_quad = _make_skinned_grid(1, 1, 0.0, 0.0, False)
    var high_bumped = _make_skinned_grid(4, 4, 0.0, 0.04, False)
    var baked = bake_maps(high_bumped, low_quad, BakeConfig(size=24, cage_distance=0.35, ao_samples=6, pad_px=2))
    assert_true(baked.covered_texels > 400)
    assert_true(baked.hit_rate() > Float32(0.85))
    # Center texel should capture high-poly red vertex color (220, 60, 40)
    var mid = (12 * 24 + 12) * 4
    assert_true(Int(baked.albedo_rgba[mid]) > 180)
    assert_true(Int(baked.albedo_rgba[mid + 1]) < 90)
    assert_true(Int(baked.normal_rgba[mid + 2]) > 160)
    assert_true(baked.to_json().find("\"hit_rate\"").or_else(-1) >= 0)


def test_apparel_weight_transfer_and_rigid_attach() raises:
    var body = _make_skinned_grid(5, 5, 0.0, 0.0, True)
    var armor = _make_skinned_grid(3, 3, 0.05, 0.06, False)
    var rep = transfer_skin_weights(armor, body, TransferConfig(smooth_iters=2, smooth_alpha=0.3))
    var avc = len(armor.positions) // 3
    assert_equal(rep.vertices_transferred, avc)
    assert_true(rep.mean_distance < Float32(0.15))
    assert_equal(rep.smooth_passes, 2)

    # Bottom row of armor should be dominated by Bone 0; top row by Bone 1
    var bot_w0 = Float32(0.0)
    for k in range(4):
        if armor.joints[k] == UInt16(0):
            bot_w0 += armor.weights[k]
    assert_true(bot_w0 > Float32(0.75))

    var top_v = avc - 1
    var top_w1 = Float32(0.0)
    for k in range(4):
        if armor.joints[top_v * 4 + k] == UInt16(1):
            top_w1 += armor.weights[top_v * 4 + k]
    assert_true(top_w1 > Float32(0.75))

    # Rigid weapon attachment to bone 7
    var sword = _make_watertight_cube(0.1)
    attach_rigid_to_bone(sword, bone_index=7, offset=Vec3(0.0, 0.5, 0.0), rot_deg=Vec3(0.0, 0.0, 0.0))
    assert_equal(Int(sword.joints[0]), 7)
    assert_true(abs(sword.weights[0] - Float32(1.0)) < Float32(1.0e-5))
    assert_true(sword.positions[1] > Float32(0.35))


def test_qa_score_and_suggested_patches() raises:
    var w = 32
    var h = 32
    var ref_mask = List[UInt8](length=w * h, fill=UInt8(0))
    var act_same = List[UInt8](length=w * h, fill=UInt8(0))
    var act_bad = List[UInt8](length=w * h, fill=UInt8(0))
    for y in range(8, 24):
        for x in range(8, 24):
            ref_mask[y * w + x] = UInt8(255)
            act_same[y * w + x] = UInt8(255)
    # Shifted by +5px in X and slightly smaller -> triggers shift & scale patches
    for y in range(10, 22):
        for x in range(13, 27):
            act_bad[y * w + x] = UInt8(255)

    var rois = List[QaRoi]()
    rois.append(QaRoi("upper", 0.0, 0.0, 1.0, 0.5))
    rois.append(QaRoi("lower", 0.0, 0.5, 1.0, 1.0))

    var ok_rep = score_silhouette_masks(act_same, ref_mask, w, h, rois)
    assert_true(ok_rep.passed)
    assert_true(ok_rep.global_silhouette.iou_pct > Float32(99.9))
    assert_true(ok_rep.to_json(compact=True).find("\"pass\":true").or_else(-1) >= 0)

    var bad_rep = score_silhouette_masks(act_bad, ref_mask, w, h, rois)
    assert_false(bad_rep.passed)
    assert_true(bad_rep.global_silhouette.shift_x_px > Float32(3.5))
    assert_true(len(bad_rep.suggested_patches) >= 2)
    assert_true(bad_rep.to_json(compact=True).find("suggested_patches").or_else(-1) >= 0)

    var heat = render_silhouette_diff_heatmap(act_bad, ref_mask, w, h)
    # Pixel (9, 9) is in ref only -> Red (231, 76, 60)
    var red_i = (9 * w + 9) * 4
    assert_equal(Int(heat[red_i]), 231)
    # Pixel (15, 15) is in both -> Green (46, 204, 113)
    var grn_i = (15 * w + 15) * 4
    assert_equal(Int(heat[grn_i + 1]), 204)
    # Pixel (25, 15) is in act_bad only -> Blue (52, 152, 219)
    var blu_i = (15 * w + 25) * 4
    assert_equal(Int(heat[blu_i + 2]), 219)

    # Motion QA: foot sliding + floor penetration + timing mismatch
    var feet = List[Vec3]()
    for i in range(10):
        feet.append(Vec3(Float32(i) * Float32(0.03), Float32(-0.04) if i == 4 else Float32(0.01), Float32(0.0)))
    var mrep = score_motion_trajectories(feet, fps=30.0, floor_y=0.0, target_peak_frame=5, actual_peak_frame=9)
    assert_false(mrep.passed)
    assert_true(mrep.motion.max_foot_skate_mps > Float32(0.5))
    assert_true(mrep.motion.max_floor_penetration_m > Float32(0.03))
    assert_true(abs(mrep.motion.timing_delta_ms) > Float32(100.0))
    assert_true(len(mrep.suggested_patches) >= 3)


def test_silhouette_fit_visual_hull_and_foot_lock() raises:
    # 4a. Bilinear background subtraction + shadow suppression
    var w = 32
    var h = 32
    var rgba = List[UInt8](length=w * h * 4, fill=UInt8(255))
    for y in range(h):
        for x in range(w):
            var p = (y * w + x) * 4
            rgba[p] = UInt8(180); rgba[p + 1] = UInt8(190); rgba[p + 2] = UInt8(200)
    # Bright orange foreground square at (12..20, 8..18)
    for y in range(8, 18):
        for x in range(12, 20):
            var p = (y * w + x) * 4
            rgba[p] = UInt8(220); rgba[p + 1] = UInt8(90); rgba[p + 2] = UInt8(30)
    # Cast floor shadow at (12..20, 22..26): 50% darker of exact background color
    for y in range(22, 26):
        for x in range(12, 20):
            var p = (y * w + x) * 4
            rgba[p] = UInt8(90); rgba[p + 1] = UInt8(95); rgba[p + 2] = UInt8(100)
    var mask = extract_silhouette_mask(rgba, w, h, bg_threshold=28.0, shadow_suppress=True, shadow_chroma=14.0)
    assert_equal(Int(mask[12 * w + 15]), 255)  # Foreground detected
    assert_equal(Int(mask[24 * w + 15]), 0)    # Cast shadow suppressed!

    # 4b. Auto panel camera calibration on f0
    var joints = List[Vec3]()
    joints.append(Vec3(0.0, -0.5, 0.0))
    joints.append(Vec3(0.0, 0.5, 0.0))
    var radii = List[Float32]()
    radii.append(Float32(0.18))
    var true_cam = OrthoPanelCamera(yaw_deg=0.0, pitch_deg=0.0, cx=32.0, cy=32.0, scale=26.0, width=64, height=64)
    var target_m = rasterize_capsule_chain(joints, radii, true_cam)
    var bad_cam = OrthoPanelCamera(yaw_deg=0.0, pitch_deg=0.0, cx=26.0, cy=36.0, scale=20.0, width=64, height=64)
    var cal = calibrate_panel_camera(joints, radii, target_m, bad_cam, iters=4)
    assert_true(cal[1] > Float32(0.88))

    # 4c. 2-view 3D Visual Hull carving
    var cam_front = OrthoPanelCamera(yaw_deg=0.0, pitch_deg=0.0, cx=32.0, cy=32.0, scale=24.0, width=64, height=64)
    var cam_side = OrthoPanelCamera(yaw_deg=90.0, pitch_deg=0.0, cx=32.0, cy=32.0, scale=24.0, width=64, height=64)
    var cams = List[OrthoPanelCamera]()
    cams.append(cam_front); cams.append(cam_side)
    var masks = List[List[UInt8]]()
    masks.append(rasterize_capsule_chain(joints, radii, cam_front))
    masks.append(rasterize_capsule_chain(joints, radii, cam_side))
    var hull = build_visual_hull(cams, masks, Vec3(-1.0, -1.0, -1.0), Vec3(1.0, 1.0, 1.0), res=16)
    assert_true(hull.occupied_voxels > 10)
    assert_true(len(hull.slice_centroids) > 3)

    # 4d. Skeleton-free limb angle fitting
    var lengths = List[Float32](); lengths.append(Float32(0.5)); lengths.append(Float32(0.5))
    var r2 = List[Float32](); r2.append(Float32(0.12)); r2.append(Float32(0.10))
    var gt_ang = List[Float32](); gt_ang.append(Float32(25.0)); gt_ang.append(Float32(30.0))
    var init_ang = List[Float32](); init_ang.append(Float32(-10.0)); init_ang.append(Float32(0.0))
    var gt_pts = List[Vec3]()
    gt_pts.append(Vec3(0.0, -0.4, 0.0))
    comptime DEG = Float32(0.0174532925)
    var p1 = Vec3(sin(Float32(25.0) * DEG) * Float32(0.5), Float32(-0.4) + cos(Float32(25.0) * DEG) * Float32(0.5), Float32(0.0))
    var p2 = Vec3(p1.x + sin(Float32(55.0) * DEG) * Float32(0.5), p1.y + cos(Float32(55.0) * DEG) * Float32(0.5), Float32(0.0))
    gt_pts.append(p1); gt_pts.append(p2)
    var limb_target = rasterize_capsule_chain(gt_pts, r2, cam_front)
    var fit = fit_chain_to_silhouette(Vec3(0.0, -0.4, 0.0), lengths, r2, init_ang, cam_front, limb_target, iters=5)
    assert_true(fit[1] > Float32(0.85))

    # 4e. Automatic foot-lock eliminates stance skate
    var sliding = List[Vec3]()
    for i in range(8):
        sliding.append(Vec3(Float32(i) * Float32(0.005), Float32(-0.01), Float32(0.0)))
    var locked = detect_and_lock_feet(sliding, fps=30.0, floor_y=0.0, height_thresh_m=0.05, speed_thresh_mps=0.25)
    assert_true(locked[1] >= 6)
    var post_qa = score_motion_trajectories(locked[0], fps=30.0, floor_y=0.0)
    assert_true(post_qa.passed)
    assert_true(post_qa.motion.max_foot_skate_mps < Float32(1.0e-4))


def test_beat_sync_and_game_timing() raises:
    # Synthesize crisp 120 BPM drum clicks (every 0.5s at 16 kHz for 4 seconds)
    var sr = 16000
    var n = sr * 4
    var pcm = List[Float32](length=n, fill=Float32(0.0))
    for beat in range(8):
        var center = Int(Float32(beat) * Float32(0.5) * Float32(sr)) + 1000
        for k in range(320):
            if center + k < n:
                var env = Float32(1.0) - Float32(k) / Float32(320.0)
                pcm[center + k] = env * sin(Float32(k) * Float32(0.25))
    var track = detect_beats(pcm, sr, BeatDetectConfig(fps=30.0, min_bpm=80.0, max_bpm=160.0))
    assert_true(track.bpm >= Float32(114.0) and track.bpm <= Float32(126.0))
    assert_true(len(track.beats) >= 6)
    assert_true(track.beats[0].is_downbeat)
    var snapped = snap_hit_to_nearest_beat(track, Float32(1.02))
    assert_true(abs(snapped - Float32(1.06)) < Float32(0.15))

    var curve = compute_game_timing_retime(0.0, 0.45, 0.80, 1.50, tell_s=0.18, hit_s=0.10, recovery_s=0.32, fps=60.0)
    assert_true(abs(curve.total_duration_s - Float32(0.60)) < Float32(1.0e-4))
    assert_true(abs(curve.eval_source_time(Float32(0.18)) - Float32(0.45)) < Float32(1.0e-4))
    assert_true(abs(curve.eval_source_time(Float32(0.28)) - Float32(0.80)) < Float32(1.0e-4))


def _mock_batch_exec(op: String, payload: String) -> Tuple[Bool, String]:
    if op == "fail_qa":
        return (False, "qa_failed:" + payload)
    return (True, op + "(" + payload + ")")


def test_agent_batch_sha256_and_presets() raises:
    # 5a. Official NIST FIPS 180-4 SHA-256 test vector for "abc"
    assert_equal(
        sha256_hex("abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )
    assert_equal(
        sha256_hex(""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    )

    # 5b. Look & Material preset shorthands
    var lp = resolve_look_preset("cinematic_agx")
    assert_equal(lp.tonemap_mode, "agx")
    assert_true(lp.ssgi_enabled)
    var mp = resolve_material_preset("concrete_wet")
    assert_true(mp.wetness > Float32(0.8))
    assert_true(mp.roughness < Float32(0.3))

    # 5c. DAG batch execution with @step_id substitution & SHA-256 cache hits
    var pipe = BatchPipeline()
    pipe.add(BatchStep("retopo", "retopo", "hero_hi.glb"))
    var s_bake = BatchStep("bake", "bake-maps", "low=@retopo")
    s_bake.require("@retopo")
    pipe.add(s_bake^)
    var s_qa = BatchStep("qa", "score", "in=@bake")
    s_qa.require("@bake")
    pipe.add(s_qa^)
    var s_exp = BatchStep("export", "export-glb", "src=@bake", only_if_pass="@qa")
    s_exp.require("@bake")
    pipe.add(s_exp^)

    var r1 = pipe.run(_mock_batch_exec)
    assert_true(r1.ok)
    assert_false(r1.cycle_detected)
    assert_equal(r1.levels, 4)
    assert_equal(r1.cache_hits, 0)
    assert_equal(r1.skipped_steps, 0)
    assert_true(r1.receipts[1].output.find("retopo(hero_hi.glb)").or_else(-1) >= 0)
    assert_true(r1.to_json(compact=True).find("\"ok\":true").or_else(-1) >= 0)

    # Second identical run hits SHA-256 cache for all 4 steps!
    var r2 = pipe.run(_mock_batch_exec)
    assert_true(r2.ok)
    assert_equal(r2.cache_hits, 4)

    # 5d. `only_if_pass` gate skips downstream step when QA fails
    var pipe_fail = BatchPipeline()
    pipe_fail.add(BatchStep("qa", "fail_qa", "bad_mesh"))
    pipe_fail.add(BatchStep("render", "shot", "src=@qa", only_if_pass="@qa"))
    var rf = pipe_fail.run(_mock_batch_exec)
    assert_false(rf.ok)
    assert_equal(rf.skipped_steps, 1)
    assert_equal(rf.receipts[1].status, "skipped")

    # 5e. Cycle detection rejects cyclic DAGs cleanly
    var cyc = BatchPipeline()
    var sa = BatchStep("a", "op", "")
    sa.require("b")
    var sb = BatchStep("b", "op", "")
    sb.require("a")
    cyc.add(sa^); cyc.add(sb^)
    var rc = cyc.run(_mock_batch_exec)
    assert_false(rc.ok)
    assert_true(rc.cycle_detected)


def main() raises:
    test_retopo_and_bake()
    test_apparel_weight_transfer_and_rigid_attach()
    test_qa_score_and_suggested_patches()
    test_silhouette_fit_visual_hull_and_foot_lock()
    test_beat_sync_and_game_timing()
    test_agent_batch_sha256_and_presets()
    print("[PASS] test_flint_v5_formframe_pipeline (all 5 FormFrame pure-Mojo modules verified!)")
