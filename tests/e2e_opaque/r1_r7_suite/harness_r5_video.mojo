"""Opaque-Box E2E Harness for R5: Pure-Mojo Compressed MP4 Video Encoder & VideoRender Integration."""
from std.collections import List
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true

from flint.studio.mp4_muxer import write_mp4_video
from flint.studio.video_canvas import FrameCanvas
from flint.studio.video_render import (
    VideoRenderConfig,
    build_video_frame,
    list_video_presets,
    render_programmatic_video,
)
from flint.studio.video_timeline import FrameClock


def _parse_args() -> Tuple[String, String, String]:
    var tier = String("all")
    var flt = String("")
    var tmp_dir = String("/tmp")
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--tier" and i + 1 < len(args):
            tier = String(args[i + 1])
            i += 2
            continue
        elif a == "--filter" and i + 1 < len(args):
            flt = String(args[i + 1])
            i += 2
            continue
        elif a == "--tmp" and i + 1 < len(args):
            tmp_dir = String(args[i + 1])
            i += 2
            continue
        i += 1
    return (tier^, flt^, tmp_dir^)


def _should_run(cid: String, flt: String) -> Bool:
    if flt.byte_length() == 0:
        return True
    return cid.find(flt).or_else(-1) >= 0


def _build_frames(preset: String, w: Int, h: Int, fps: Int, count: Int) -> List[FrameCanvas]:
    var frames = List[FrameCanvas](capacity=count)
    for i in range(count):
        var clk = FrameClock(i, fps, count)
        frames.append(build_video_frame(preset, clk, w, h, Float32(120.0)))
    return frames^


def r5_t1_write_mp4_video_pure_mojo_no_ffmpeg(tmp_dir: String) raises:
    var frames = _build_frames("flint_launch_reel", 320, 180, 24, 12)
    var out_path = tmp_dir + "/r5_t1_direct.mp4"
    var res = write_mp4_video(out_path, frames, 320, 180, 24, 80)
    assert_true(res[0], "write_mp4_video failed")
    assert_true(res[1] > 1000, "write_mp4_video produced too few bytes")


def r5_t1_render_programmatic_video_mp4_vs_y4m(tmp_dir: String) raises:
    var cfg = VideoRenderConfig("flint_launch_reel", 320, 180, 24, 24, Float32(120.0))
    var y4m_path = tmp_dir + "/r5_t1_cmp.y4m"
    var mp4_path = tmp_dir + "/r5_t1_cmp.mp4"
    var res = render_programmatic_video(
        cfg,
        gif_out="",
        y4m_out=y4m_path,
        wav_out="",
        svg_out="",
        svg_frame_idx=0,
        preview_html_out="",
        mp4_out=mp4_path,
    )
    assert_true(res.ok, "render_programmatic_video failed")
    assert_true(res.wrote_y4m, "wrote_y4m should be True")
    assert_true(res.wrote_mp4, "wrote_mp4 should be True")
    assert_true(res.mp4_bytes > 1000, "mp4_bytes should be > 1000")


def r5_t1_all_three_presets_mp4(tmp_dir: String) raises:
    var presets = list_video_presets()
    assert_equal(len(presets), 3)
    for pi in range(len(presets)):
        var p = presets[pi]
        var cfg = VideoRenderConfig(p, 320, 180, 24, 12, Float32(120.0))
        var out_mp4 = tmp_dir + "/preset_" + p + ".mp4"
        var res = render_programmatic_video(cfg, mp4_out=out_mp4)
        assert_true(res.ok and res.wrote_mp4 and res.mp4_bytes > 500, "preset failed: " + p)


def r5_t1_hd_compressed_bitrate(tmp_dir: String) raises:
    var w = 1280
    var h = 720
    var n_frames = 36
    var cfg = VideoRenderConfig("signal_lab_explainer", w, h, 24, n_frames, Float32(120.0))
    var out_mp4 = tmp_dir + "/r5_t1_720p.mp4"
    var res = render_programmatic_video(cfg, mp4_out=out_mp4)
    assert_true(res.ok and res.wrote_mp4, "720p render_programmatic_video failed")
    var raw_yuv420_bytes = (w * h * 3 // 2) * n_frames
    assert_true(res.mp4_bytes < raw_yuv420_bytes // 4, "720p MP4 should be <25% of raw YUV420")


def r5_t2_odd_dimensions_single_frame(tmp_dir: String) raises:
    var frames = _build_frames("beat_kinetic_card", 321, 181, 24, 1)
    var out_mp4 = tmp_dir + "/r5_t2_odd.mp4"
    var res = write_mp4_video(out_mp4, frames, 321, 181, 24, 80)
    assert_true(res[0] and res[1] > 200, "odd dimensions 1-frame MP4 write failed")


def r5_t2_quality_low_vs_high(tmp_dir: String) raises:
    var frames = _build_frames("flint_launch_reel", 320, 180, 24, 12)
    var q_low_path = tmp_dir + "/r5_t2_q1.mp4"
    var q_hi_path = tmp_dir + "/r5_t2_q100.mp4"
    var r_low = write_mp4_video(q_low_path, frames, 320, 180, 24, 1)
    var r_hi = write_mp4_video(q_hi_path, frames, 320, 180, 24, 100)
    assert_true(r_low[0] and r_low[1] > 100)
    assert_true(r_hi[0] and r_hi[1] > 100)
    assert_true(r_low[1] <= r_hi[1], "quality=1 MP4 should not exceed quality=100 MP4 size")


def r5_t2_zero_frames_and_zero_dims_reject(tmp_dir: String) raises:
    var empty_frames = List[FrameCanvas]()
    var r_empty = write_mp4_video(tmp_dir + "/bad_empty.mp4", empty_frames, 320, 180, 24, 80)
    assert_false(r_empty[0])
    assert_equal(r_empty[1], 0)

    var one = _build_frames("flint_launch_reel", 64, 64, 24, 1)
    var r_zero = write_mp4_video(tmp_dir + "/bad_zero.mp4", one, 0, 0, 24, 80)
    assert_false(r_zero[0])
    assert_equal(r_zero[1], 0)


def r5_t2_unwritable_output_path(tmp_dir: String) raises:
    var frames = _build_frames("flint_launch_reel", 64, 64, 24, 2)
    # Passing an existing directory path as the output file must fail cleanly
    var r_dir = write_mp4_video(tmp_dir, frames, 64, 64, 24, 80)
    assert_false(r_dir[0])
    assert_equal(r_dir[1], 0)


def main() raises:
    var args = _parse_args()
    var tier = args[0]
    var flt = args[1]
    var tmp_dir = args[2]

    var passed = 0
    var failed = 0

    if tier == "1" or tier == "all":
        if _should_run("r5_t1_write_mp4_video_pure_mojo_no_ffmpeg", flt):
            try:
                r5_t1_write_mp4_video_pure_mojo_no_ffmpeg(tmp_dir)
                print("[PASS] r5_t1_write_mp4_video_pure_mojo_no_ffmpeg")
                passed += 1
            except e:
                print("[FAIL] r5_t1_write_mp4_video_pure_mojo_no_ffmpeg: " + String(e))
                failed += 1
        if _should_run("r5_t1_render_programmatic_video_mp4_vs_y4m", flt):
            try:
                r5_t1_render_programmatic_video_mp4_vs_y4m(tmp_dir)
                print("[PASS] r5_t1_render_programmatic_video_mp4_vs_y4m")
                passed += 1
            except e:
                print("[FAIL] r5_t1_render_programmatic_video_mp4_vs_y4m: " + String(e))
                failed += 1
        if _should_run("r5_t1_all_three_presets_mp4", flt):
            try:
                r5_t1_all_three_presets_mp4(tmp_dir)
                print("[PASS] r5_t1_all_three_presets_mp4")
                passed += 1
            except e:
                print("[FAIL] r5_t1_all_three_presets_mp4: " + String(e))
                failed += 1
        if _should_run("r5_t1_hd_compressed_bitrate", flt):
            try:
                r5_t1_hd_compressed_bitrate(tmp_dir)
                print("[PASS] r5_t1_hd_compressed_bitrate")
                passed += 1
            except e:
                print("[FAIL] r5_t1_hd_compressed_bitrate: " + String(e))
                failed += 1

    if tier == "2" or tier == "all":
        if _should_run("r5_t2_odd_dimensions_single_frame", flt):
            try:
                r5_t2_odd_dimensions_single_frame(tmp_dir)
                print("[PASS] r5_t2_odd_dimensions_single_frame")
                passed += 1
            except e:
                print("[FAIL] r5_t2_odd_dimensions_single_frame: " + String(e))
                failed += 1
        if _should_run("r5_t2_quality_low_vs_high", flt):
            try:
                r5_t2_quality_low_vs_high(tmp_dir)
                print("[PASS] r5_t2_quality_low_vs_high")
                passed += 1
            except e:
                print("[FAIL] r5_t2_quality_low_vs_high: " + String(e))
                failed += 1
        if _should_run("r5_t2_zero_frames_and_zero_dims_reject", flt):
            try:
                r5_t2_zero_frames_and_zero_dims_reject(tmp_dir)
                print("[PASS] r5_t2_zero_frames_and_zero_dims_reject")
                passed += 1
            except e:
                print("[FAIL] r5_t2_zero_frames_and_zero_dims_reject: " + String(e))
                failed += 1
        if _should_run("r5_t2_unwritable_output_path", flt):
            try:
                r5_t2_unwritable_output_path(tmp_dir)
                print("[PASS] r5_t2_unwritable_output_path")
                passed += 1
            except e:
                print("[FAIL] r5_t2_unwritable_output_path: " + String(e))
                failed += 1

    print("[SUMMARY] " + String(passed) + "/" + String(passed + failed) + " passed")
    if failed > 0:
        raise Error("harness_r5_video failed")
