"""8-test suite for Pure-Mojo Uspace StreamLink, Dual-Stream Causal Mask,
Causal Metric Voxel Fusion, Proactive 3-State Spatial Q&A & PLY/TUM/GLB Exporters.
"""

from std.collections import List
from std.math import abs, cos, sin, sqrt
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from flint.ml.uspace_stream import (
    CausalVoxelCloud,
    Mat4u,
    OBJ_COFFEE_TABLE,
    OBJ_LAMP,
    OBJ_SOFA,
    PinholeK,
    ROLE_AGE0,
    ROLE_ANCHOR,
    ROLE_CAMERA_MEM,
    ROLE_SINK,
    STATE_RESPONSE,
    STATE_SILENCE,
    STATE_STANDBY,
    StreamLinkBank,
    StreamLinkConfig,
    StreamTokenMeta,
    TOK_CAMERA,
    TOK_LANG,
    TOK_VISUAL,
    UspaceStreamSession,
    Vec3u,
    compute_frame0_scale_ref,
    export_uspace_glb,
    export_uspace_ply,
    export_uspace_tum,
    make_living_room_stream,
    run_uspace_mask_streamlink_suite,
    run_uspace_qa_benchmark,
    run_uspace_stream_demo,
    stream_mask_allows,
    verify_dual_stream_mask,
)


def _read_u32_le(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


def _read_f32_le(buf: List[UInt8], off: Int) -> Float32:
    var bits = _read_u32_le(buf, off)
    return bitcast[DType.float32, 1](SIMD[DType.uint32, 1](bits))[0]


def _has_substr(haystack: String, needle: String) -> Bool:
    var h = haystack.as_bytes()
    var n = needle.as_bytes()
    if len(n) == 0:
        return True
    if len(n) > len(h):
        return False
    for i in range(len(h) - len(n) + 1):
        var ok = True
        for j in range(len(n)):
            if h[i + j] != n[j]:
                ok = False
                break
        if ok:
            return True
    return False


def test_1_streamlink_bounded_memory() raises:
    var cfg = StreamLinkConfig(4, 8, 4, True, 16)
    var bank = StreamLinkBank(cfg)

    for f in range(120):
        var vf = List[Float64](length=16, fill=0.0)
        var cf = List[Float64](length=16, fill=0.0)
        for k in range(16):
            vf[k] = sin(Float64(f + k) * 0.2)
            cf[k] = cos(Float64(f + k) * 0.3)
        bank.push_frame(f, Vec3u(Float64(f) * 0.05, 0.0, Float64(f) * 0.02), vf, cf)
        # Constant O(S+W) streaming bound NEVER exceeded even after 120 frames
        assert_true(bank.active_visual_count() <= cfg.sinks + cfg.window)

    assert_equal(bank.active_visual_count(), 12)
    assert_equal(len(bank.sink_tokens), 4)
    assert_equal(len(bank.window_tokens), 8)
    assert_equal(len(bank.anchor_tokens), 1)
    assert_equal(len(bank.camera_mem_tokens), 8)
    assert_equal(bank.anchor_tokens[0].role, ROLE_ANCHOR)
    assert_equal(bank.camera_mem_tokens[0].role, ROLE_CAMERA_MEM)

    # First 4 frames remain permanently pinned as ROLE_SINK
    for i in range(4):
        assert_equal(bank.sink_tokens[i].frame_idx, i)
        assert_equal(bank.sink_tokens[i].role, ROLE_SINK)

    # Window holds most recent 8 frames (112..119) with ages 7..0
    for i in range(8):
        var expected_frame = 112 + i
        var expected_age = 7 - i
        assert_equal(bank.window_tokens[i].frame_idx, expected_frame)
        assert_equal(bank.window_tokens[i].age, expected_age)
        assert_equal(bank.window_tokens[i].role, ROLE_AGE0 + expected_age)

    print("PASS [1/8] StreamLink O(S+W) bounded memory across 120 frames (slots=" + String(bank.active_total_slots()) + ")")


def test_2_streamlink_rope_and_ablations() raises:
    var cfg = StreamLinkConfig(4, 8, 4, True, 16)
    var bank = StreamLinkBank(cfg)

    for f in range(16):
        var vf = List[Float64](length=16, fill=0.0)
        var cf = List[Float64](length=16, fill=0.0)
        for k in range(16):
            vf[k] = sin(Float64(f * 2 + k) * 0.3)
            cf[k] = 1.2 + 0.5 * cos(Float64(f + k) * 0.4)
        bank.push_frame(f, Vec3u(Float64(f) * 0.15, 0.0, Float64(f) * 0.1), vf, cf)

    var q = List[Float64](length=16, fill=0.35)
    var out_full = bank.attend_with_rope(q, 15, "")
    var out_noinj = bank.attend_with_rope(q, 15, "noinject")
    var out_off = bank.attend_with_rope(q, 15, "off")
    var out_early = bank.attend_with_rope(q, 2, "")

    assert_equal(len(out_full), 16)
    # "off" must return raw query unchanged
    for i in range(16):
        assert_true(abs(out_off[i] - q[i]) < 1e-12)

    # "full", "noinject", and "early" must be measurably distinct
    var diff_noinj: Float64 = 0.0
    var diff_off: Float64 = 0.0
    var diff_time: Float64 = 0.0
    for i in range(16):
        diff_noinj += abs(out_full[i] - out_noinj[i])
        diff_off += abs(out_full[i] - out_off[i])
        diff_time += abs(out_full[i] - out_early[i])
    assert_true(diff_noinj > 1e-3)
    assert_true(diff_off > 1e-3)
    assert_true(diff_time > 1e-3)

    print("PASS [2/8] StreamLink RoPE & ablation modes (noinject_diff=" + String(diff_noinj) + ")")


def test_3_dual_stream_causal_mask() raises:
    var res_causal = verify_dual_stream_mask(16, 4, False)
    assert_true(res_causal[0])
    assert_equal(res_causal[1], 0)
    assert_equal(res_causal[2], 0)
    assert_equal(res_causal[3], 0)

    var res_bidir = verify_dual_stream_mask(16, 4, True)
    assert_true(res_bidir[0])
    assert_equal(res_bidir[1], 0)
    assert_equal(res_bidir[2], 0)
    assert_equal(res_bidir[3], 0)

    # Explicit unit checks on non-keyframe f=3 with stride K=4
    var vis_f3 = StreamTokenMeta(TOK_VISUAL, 3, False)
    var cam_f3 = StreamTokenMeta(TOK_CAMERA, 3, False)
    var lang_f3 = StreamTokenMeta(TOK_LANG, 3, False)
    var vis_f0 = StreamTokenMeta(TOK_VISUAL, 0, True)
    var vis_f4 = StreamTokenMeta(TOK_VISUAL, 4, True)

    # <camera> query on non-keyframe f=3 MUST see f=3 visual tokens
    assert_true(stream_mask_allows(cam_f3, vis_f3, 4, False, 10, 8))
    # Language on f=3 MUST NOT see non-keyframe f=3 visual tokens
    assert_false(stream_mask_allows(lang_f3, vis_f3, 4, False, 12, 8))
    # Language on f=3 MUST see past keyframe f=0 visual tokens
    assert_true(stream_mask_allows(lang_f3, vis_f0, 4, False, 12, 0))
    # Nothing may attend to future frame f=4
    assert_false(stream_mask_allows(cam_f3, vis_f4, 4, False, 10, 20))
    assert_false(stream_mask_allows(lang_f3, vis_f4, 4, False, 12, 20))

    print("PASS [3/8] Dual-Stream causal mask (K=4, 0 future/cam-blind/non-KF leaks)")


def test_4_gt_free_scale_and_flying_pixels() raises:
    var scene = make_living_room_stream(12, 32, 24)
    ref frames = scene[0]
    assert_equal(len(frames), 12)

    # Frame-0 pose must be OpenCV identity (world = frame-0 camera)
    var t0 = frames[0].c2w.translation()
    assert_true(t0.norm() < 1e-12)
    assert_true(abs(frames[0].c2w.m00 - 1.0) < 1e-12)
    assert_true(abs(frames[0].c2w.m11 - 1.0) < 1e-12)
    assert_true(abs(frames[0].c2w.m22 - 1.0) < 1e-12)

    # GT-free frame-0 median scale normalization
    var scale_ref = compute_frame0_scale_ref(frames[0].depth_raw)
    assert_true(scale_ref > 0.1)
    assert_true(abs(scale_ref - frames[0].true_scale) > 0.5)  # raw depth genuinely unscaled

    var cloud = CausalVoxelCloud()
    for i in range(len(frames)):
        _ = cloud.fuse_frame(frames[i], scale_ref, frames[0].true_scale)

    assert_true(cloud.raw_points_in > 5000)
    assert_true(cloud.flying_pixels_removed > 200)
    assert_true(cloud.fused_voxels > 500)
    assert_true(cloud.fused_voxels < cloud.raw_points_in)

    print(
        "PASS [4/8] GT-free frame-0 scale & 3x3 flying-pixel filter (raw="
        + String(cloud.raw_points_in)
        + ", flying_removed="
        + String(cloud.flying_pixels_removed)
        + ", fused="
        + String(cloud.fused_voxels)
        + ")"
    )


def test_5_first_frame_wins_and_27_neighbor_cleanup() raises:
    var cloud = CausalVoxelCloud(0.04, 0.08, 8.0, 0.06, 3)

    # Insert frame-0 voxel at (1.01, 0.51, 2.01) with red color
    assert_true(cloud.insert_point_first_wins(Vec3u(1.01, 0.51, 2.01), 200, 10, 20, 0))
    # Attempt overwrite inside same 0.04 m voxel from frame 5 with green color
    assert_false(cloud.insert_point_first_wins(Vec3u(1.02, 0.515, 2.02), 10, 220, 20, 5))
    assert_equal(cloud.fused_voxels, 1)
    assert_equal(Int(cloud.voxels[0].r), 200)
    assert_equal(cloud.voxels[0].first_frame, 0)

    # Build a dense 2x2x2 cluster of 8 voxels around (1.0, 0.5, 2.0) (each has >= 7 neighbors)
    for dx in range(2):
        for dy in range(2):
            for dz in range(2):
                var p = Vec3u(
                    1.01 + Float64(dx) * 0.04,
                    0.51 + Float64(dy) * 0.04,
                    2.01 + Float64(dz) * 0.04,
                )
                _ = cloud.insert_point_first_wins(p, 200, 10, 20, 1)
    assert_equal(cloud.fused_voxels, 8)

    # Inject 3 isolated floating outliers far away
    assert_true(cloud.insert_point_first_wins(Vec3u(3.5, 0.2, 4.1), 255, 255, 255, 2))
    assert_true(cloud.insert_point_first_wins(Vec3u(-2.1, -0.4, 3.8), 255, 255, 255, 3))
    assert_true(cloud.insert_point_first_wins(Vec3u(0.0, -0.9, 5.2), 255, 255, 255, 4))
    assert_equal(cloud.fused_voxels, 11)

    var removed = cloud.cleanup_isolated(0.06, 3)
    assert_equal(removed, 3)
    assert_equal(cloud.outliers_removed, 3)
    assert_equal(cloud.fused_voxels, 8)

    print("PASS [5/8] First-frame-wins voxel hash & 27-neighbor isolated cleanup")


def test_6_proactive_qa_3state_lifecycle() raises:
    var scene = make_living_room_stream(12, 32, 24)
    ref frames = scene[0]
    var session = UspaceStreamSession()

    # Frame 0: no question -> STATE_SILENCE (p=0.0)
    var fo0 = session.add_frame(frames[0])
    assert_equal(fo0.state, STATE_SILENCE)
    assert_equal(fo0.state_name, "silence")
    assert_true(abs(fo0.p_response) < 1e-12)

    # Ask about late-appearing lamp -> must stay in STATE_STANDBY until lamp enters view
    session.ask("How far is the lamp?")
    var saw_standby = False
    var lamp_answered_frame = -1
    for i in range(1, 10):
        var fo = session.add_frame(frames[i])
        if fo.state == STATE_STANDBY:
            saw_standby = True
            assert_true(fo.p_response > 0.1 and fo.p_response < 0.7)
        elif fo.state == STATE_RESPONSE and lamp_answered_frame < 0:
            lamp_answered_frame = i
            assert_true(fo.p_response >= 0.85)
            assert_true(fo.answer.byte_length() > 10)

    assert_true(saw_standby)
    assert_true(lamp_answered_frame >= 5)

    # Ask about already-observed sofa -> immediate STATE_RESPONSE on frame 10
    session.ask("How far is the sofa?")
    var fo10 = session.add_frame(frames[10])
    assert_equal(fo10.state, STATE_RESPONSE)
    assert_true(fo10.p_response >= 0.85)

    # Also verify relative_direction and closest_object queries on observed scene
    var s_extra = UspaceStreamSession()
    for i in range(6):
        if i == 4:
            s_extra.ask("Where is the sofa relative to the camera?")
        elif i == 5:
            s_extra.ask("Which object is closest?")
        var fe = s_extra.add_frame(frames[i])
        if i == 4 or i == 5:
            assert_equal(fe.state, STATE_RESPONSE)
            assert_true(fe.answer.byte_length() > 10)
    var r_extra = s_extra.finish()
    assert_equal(len(r_extra), 2)
    assert_true(_has_substr(r_extra[1].answer, "coffee_table"))

    # Ask about unseen object before final frame -> standby on frame 11 -> forced on finish()
    session.ask("How far is the piano?")
    var fo11 = session.add_frame(frames[11])
    assert_equal(fo11.state, STATE_STANDBY)
    var recs = session.finish()
    assert_equal(len(recs), 3)
    assert_false(recs[0].forced)
    assert_true(recs[0].standby_frames > 0)
    assert_false(recs[1].forced)
    assert_equal(recs[1].standby_frames, 0)
    assert_true(recs[2].forced)

    print(
        "PASS [6/8] Proactive 3-State Q&A (lamp standby="
        + String(recs[0].standby_frames)
        + " -> ans@f"
        + String(recs[0].answer_frame)
        + ", sofa immediate@f10, piano forced)"
    )


def test_7_binary_ply_tum_glb_exporters() raises:
    var scene = make_living_room_stream(12, 32, 24)
    ref frames = scene[0]
    var session = UspaceStreamSession()
    for i in range(len(frames)):
        _ = session.add_frame(frames[i])
    _ = session.finish()

    # 1. Binary little-endian PLY verification
    var ply = export_uspace_ply(session.cloud)
    var end_marker = "end_header\n".as_bytes()
    var hdr_end = -1
    for i in range(len(ply) - len(end_marker) + 1):
        var ok = True
        for j in range(len(end_marker)):
            if ply[i + j] != end_marker[j]:
                ok = False
                break
        if ok:
            hdr_end = i + len(end_marker)
            break
    assert_true(hdr_end > 40)
    var hdr_bytes = List[UInt8](capacity=hdr_end)
    for i in range(hdr_end):
        hdr_bytes.append(ply[i])
    var hdr_str = String(unsafe_from_utf8=hdr_bytes)
    assert_true(_has_substr(hdr_str, "format binary_little_endian 1.0"))
    assert_equal(len(ply), hdr_end + len(session.cloud.voxels) * 15)

    # Verify first vertex floats & RGB roundtrip exactly
    var vx0 = _read_f32_le(ply, hdr_end)
    var vy0 = _read_f32_le(ply, hdr_end + 4)
    var vz0 = _read_f32_le(ply, hdr_end + 8)
    assert_true(abs(Float64(vx0) - session.cloud.voxels[0].x) < 1e-4)
    assert_true(abs(Float64(vy0) - session.cloud.voxels[0].y) < 1e-4)
    assert_true(abs(Float64(vz0) - session.cloud.voxels[0].z) < 1e-4)
    assert_equal(ply[hdr_end + 12], session.cloud.voxels[0].r)
    assert_equal(ply[hdr_end + 13], session.cloud.voxels[0].g)
    assert_equal(ply[hdr_end + 14], session.cloud.voxels[0].b)

    # 2. TUM trajectory verification (12 lines, unit quaternions)
    var tum = export_uspace_tum(session.poses, session.times)
    var line_count = 0
    var tb = tum.as_bytes()
    for i in range(len(tb)):
        if tb[i] == 10:  # '\n'
            line_count += 1
    assert_equal(line_count, 12)
    for i in range(len(session.poses)):
        var qn = session.poses[i].to_quat().norm()
        assert_true(abs(qn - 1.0) < 1e-9)

    # 3. Binary glTF 2.0 (.glb) verification
    var glb = export_uspace_glb(session.cloud, session.poses, session.last_k)
    assert_equal(_read_u32_le(glb, 0), UInt32(0x46546C67))  # "glTF"
    assert_equal(_read_u32_le(glb, 4), UInt32(2))           # version 2
    assert_equal(Int(_read_u32_le(glb, 8)), len(glb))
    assert_equal(len(glb) % 4, 0)

    var json_len = Int(_read_u32_le(glb, 12))
    assert_equal(_read_u32_le(glb, 16), UInt32(0x4E4F534A))  # "JSON"
    assert_equal(json_len % 4, 0)

    var json_bytes = List[UInt8](capacity=json_len)
    for i in range(json_len):
        json_bytes.append(glb[20 + i])
    var json_str = String(unsafe_from_utf8=json_bytes)
    assert_true(_has_substr(json_str, '"mode":0'))
    assert_true(_has_substr(json_str, '"mode":1'))
    assert_true(_has_substr(json_str, '"PointCloud"'))
    assert_true(_has_substr(json_str, '"CameraFrustums"'))

    var bin_off = 20 + json_len
    var bin_len = Int(_read_u32_le(glb, bin_off))
    assert_equal(_read_u32_le(glb, bin_off + 4), UInt32(0x004E4942))  # "BIN\0"
    assert_equal(bin_len % 4, 0)
    assert_equal(bin_off + 8 + bin_len, len(glb))

    print(
        "PASS [7/8] Binary PLY ("
        + String(len(ply))
        + " B), TUM (12 poses) & GLB ("
        + String(len(glb))
        + " B)"
    )


def test_8_runners_and_metric_qa_accuracy() raises:
    var demo_json = run_uspace_stream_demo("")
    var mask_json = run_uspace_mask_streamlink_suite()
    var qa_json = run_uspace_qa_benchmark()

    print("DEMO_JSON=" + demo_json)
    print("MASK_JSON=" + mask_json)
    print("QA_JSON=" + qa_json)

    assert_true(_has_substr(demo_json, '"all_ok":true'))
    assert_true(_has_substr(mask_json, '"all_ok":true'))
    assert_true(_has_substr(qa_json, '"all_ok":true'))

    # Direct metric verification (< 0.15 m against ground-truth room)
    var scene = make_living_room_stream(12, 32, 24)
    ref frames = scene[0]
    ref gt = scene[1]
    var session = UspaceStreamSession()
    for i in range(len(frames)):
        _ = session.add_frame(frames[i])
    session.ask("What is the distance between the sofa and the coffee_table?")
    # Re-verify using evaluate on final pose via fresh session asking at frame 5
    var s_check = UspaceStreamSession()
    for i in range(6):
        if i == 5:
            s_check.ask("What is the distance between the sofa and the coffee_table?")
        _ = s_check.add_frame(frames[i])
    var recs = s_check.finish()
    var gt_d = Vec3u(gt[OBJ_SOFA].cx, gt[OBJ_SOFA].cy, gt[OBJ_SOFA].cz).dist(
        Vec3u(
            gt[OBJ_COFFEE_TABLE].cx,
            gt[OBJ_COFFEE_TABLE].cy,
            gt[OBJ_COFFEE_TABLE].cz,
        )
    )
    var err_m = abs(recs[0].metric_value_m - gt_d)
    assert_true(err_m < 0.15)

    # Also verify lamp height accuracy directly
    var s_lamp = UspaceStreamSession()
    s_lamp.ask("How tall is the lamp?")
    for i in range(len(frames)):
        _ = s_lamp.add_frame(frames[i])
    var r_lamp = s_lamp.finish()
    var err_h = abs(r_lamp[0].metric_value_m - gt[OBJ_LAMP].sy)
    assert_true(err_h < 0.15)

    print("PASS [8/8] All 3 CLI/MCP runners all_ok=true & < 0.15 m metric QA accuracy")


def main() raises:
    test_1_streamlink_bounded_memory()
    test_2_streamlink_rope_and_ablations()
    test_3_dual_stream_causal_mask()
    test_4_gt_free_scale_and_flying_pixels()
    test_5_first_frame_wins_and_27_neighbor_cleanup()
    test_6_proactive_qa_3state_lifecycle()
    test_7_binary_ply_tum_glb_exporters()
    test_8_runners_and_metric_qa_accuracy()
    print("ALL 8 USPACE STREAM TESTS PASSED")
