"""Flint v5 Regression Suite: 3D Render-Reel, Staged Exploded View & Edge-Unmixing Motion Prep."""
from std.collections import List
from std.math import abs, cos, sin
from std.testing import assert_equal, assert_true

from flint.platform.os import file_size, read_bytes, remove_file
from flint.procedural.shapes import torus
from flint.studio.exploded_view import (
    ExplodedRenderConfig,
    build_electric_motor_assembly,
    build_gearbox_assembly,
    compute_stage_factor,
    export_exploded_view_html,
    render_exploded_view,
)
from flint.studio.motion_prep import (
    KeyerConfig,
    apply_loop_crossfade,
    estimate_key_plate_color,
    find_best_loop_window,
    key_chroma_frame,
    pack_stacked_alpha_frame,
    unpack_stacked_alpha_frame,
)
from flint.studio.render_reel import (
    REEL_PASS_CORAL_HERO,
    REEL_PASS_FINISH_SCAN,
    REEL_PASS_MONO_MIRROR,
    REEL_PASS_WIRE_DUST,
    ReelConfig,
    analyze_reel_frames,
    reel_beats_to_json,
    render_product_reel,
    render_reel_frame,
    render_reel_timeline_png,
)


def test_render_reel_4_passes_and_beat_sheet() raises:
    var mesh = torus(Float32(1.0), Float32(0.35), 24, 12, True)
    var f0 = render_reel_frame(mesh, Float32(0.10), 128, 96, REEL_PASS_CORAL_HERO)
    var f1 = render_reel_frame(mesh, Float32(0.35), 128, 96, REEL_PASS_MONO_MIRROR)
    var f2 = render_reel_frame(mesh, Float32(0.60), 128, 96, REEL_PASS_FINISH_SCAN)
    var f3 = render_reel_frame(mesh, Float32(0.85), 128, 96, REEL_PASS_WIRE_DUST)
    assert_equal(len(f0), 128 * 96)
    assert_equal(len(f1), 128 * 96)
    assert_equal(len(f2), 128 * 96)
    assert_equal(len(f3), 128 * 96)
    # Coral hero corner should be warm/reddish, mono mirror corner should be dark neutral
    var r0 = Int((f0[0] >> 16) & 255)
    var b0 = Int(f0[0] & 255)
    assert_true(r0 > b0 + 50, "Coral light-box pass must have warm coral backdrop")
    var r1 = Int((f1[0] >> 16) & 255)
    assert_true(r1 < 90, "Mono mirror pass must have dark studio backdrop")

    # Render full 24-frame sequence across all 4 passes and confirm automatic cut detection
    var frames = List[List[UInt32]](capacity=24)
    for fi in range(24):
        frames.append(render_reel_frame(mesh, Float32(fi) / Float32(23.0), 128, 96))
    var sheet = analyze_reel_frames(frames, 128, 96, 24, Float32(0.15))
    assert_equal(sheet.frame_count, 24)
    assert_true(len(sheet.cut_frames) >= 2, "Expected >= 2 pass cuts detected across 4-pass reel")
    assert_true(len(sheet.shots) >= 3)
    var js = reel_beats_to_json(sheet)
    assert_true(js.find('"cuts":[').or_else(-1) >= 0)
    assert_true(js.find('"shots":[').or_else(-1) >= 0)

    var tl_png = render_reel_timeline_png(sheet, 256, 96)
    assert_true(len(tl_png) > 100)
    assert_equal(Int(tl_png[0]), 137)
    assert_equal(Int(tl_png[1]), 80)  # 'P'
    assert_equal(Int(tl_png[2]), 78)  # 'N'
    assert_equal(Int(tl_png[3]), 71)  # 'G'

    # Full pipeline smoke check (in-memory)
    var res = render_product_reel(mesh, ReelConfig("test_torus", 96, 72, 24, 16, Float32(0.15)))
    assert_true(res.ok)
    assert_equal(res.frames_rendered, 16)
    assert_true(res.detected_cuts >= 2)


def test_staged_exploded_view_and_non_overlapping_callouts() raises:
    # Verify 50%-overlapping stage ordering: at t=0.35, stage 0 > stage 1 > stage 2
    var s0 = compute_stage_factor(Float32(0.35), 0, 2)
    var s1 = compute_stage_factor(Float32(0.35), 1, 2)
    var s2 = compute_stage_factor(Float32(0.35), 2, 2)
    assert_true(s0 > s1 and s1 > s2, "Staged disassembly ordering violated")
    assert_true(compute_stage_factor(Float32(0.0), 0, 2) == Float32(0.0))
    assert_true(compute_stage_factor(Float32(1.0), 2, 2) == Float32(1.0))

    var motor = build_electric_motor_assembly()
    assert_equal(len(motor.parts), 6)
    var cfg = ExplodedRenderConfig(480, 320, Float32(0.90), Float32(0.35), Float32(0.15), Float32(32.0), Float32(18.0), True)
    var rr = render_exploded_view(motor, cfg)
    assert_equal(len(rr[0]), 480 * 320)
    ref callouts = rr[1]
    assert_equal(len(callouts), 6)

    # Verify ZERO box-box overlap across all placed callout badges!
    for i in range(len(callouts)):
        for j in range(i + 1, len(callouts)):
            ref a = callouts[i]
            ref b = callouts[j]
            var overlap_x = (a.label_x < b.label_x + b.label_w) and (b.label_x < a.label_x + a.label_w)
            var overlap_y = (a.label_y < b.label_y + b.label_h) and (b.label_y < a.label_y + a.label_h)
            assert_true(not (overlap_x and overlap_y), "Callout badges overlapped!")

    # Verify gearbox assembly + HTML export with URL query parameters
    var gb = build_gearbox_assembly()
    assert_equal(len(gb.parts), 4)
    var html = export_exploded_view_html(motor)
    assert_true(html.find("URLSearchParams").or_else(-1) >= 0)
    assert_true(html.find("explode").or_else(-1) >= 0 and html.find("xray").or_else(-1) >= 0 and html.find("cut").or_else(-1) >= 0)


def test_chroma_plate_edge_unmixing_and_stacked_alpha() raises:
    var w = 64
    var h = 64
    # Pure green key plate (10, 240, 20)
    var plate_col = (UInt32(255) << 24) | (UInt32(10) << 16) | (UInt32(240) << 8) | UInt32(20)
    var img = List[UInt32](length=w * h, fill=plate_col)

    # Solid crimson center + 50% blended edge ring
    for y in range(18, 46):
        for x in range(18, 46):
            var is_edge = (x == 18 or x == 45 or y == 18 or y == 45)
            if is_edge:
                # 50% fg(220, 40, 50) + 50% bg(10, 240, 20) = (115, 140, 35)
                img[y * w + x] = (UInt32(255) << 24) | (UInt32(115) << 16) | (UInt32(140) << 8) | UInt32(35)
            else:
                img[y * w + x] = (UInt32(255) << 24) | (UInt32(220) << 16) | (UInt32(40) << 8) | UInt32(50)

    var est = estimate_key_plate_color(img, w, h)
    assert_true(est.y > Float32(0.90) and est.x < Float32(0.10), "Border key plate estimation failed")

    var keyed = key_chroma_frame(img, w, h, KeyerConfig.auto_default())
    ref rgba = keyed[0]
    var st = keyed[1]
    assert_true(st.transparent_pixels > 2000)
    assert_true(st.opaque_pixels > 500)
    assert_true(st.edge_pixels > 0)

    # Corner must be fully transparent; center must be fully opaque crimson
    assert_equal(Int((rgba[0] >> 24) & 255), 0)
    var mid = rgba[32 * w + 32]
    assert_equal(Int((mid >> 24) & 255), 255)
    assert_true(Int((mid >> 16) & 255) > 200)

    # Edge pixel must have green halo strongly unmixed/suppressed (red > green!)
    var edge_p = rgba[18 * w + 32]
    var er = Int((edge_p >> 16) & 255)
    var eg = Int((edge_p >> 8) & 255)
    assert_true(er > eg, "Edge unmixing failed to suppress green fringe on edge pixel")

    # Stacked-alpha pack -> unpack must be 100% lossless!
    var stacked = pack_stacked_alpha_frame(rgba, w, h)
    assert_equal(len(stacked), w * h * 2)
    var unpacked = unpack_stacked_alpha_frame(stacked, w, h)
    assert_equal(len(unpacked), w * h)
    for i in range(w * h):
        assert_equal(unpacked[i], rgba[i])


def test_loop_window_finder_and_crossfade() raises:
    var w = 32
    var h = 32
    var nf = 24
    # Exact period-12 periodic sequence -> optimal loop length must be 12 with ~0 seam score!
    var frames = List[List[UInt32]](capacity=nf)
    for fi in range(nf):
        var ph = Float32(fi % 12) / Float32(12.0) * Float32(6.28318530)
        var r = Int(Float32(128.0) + Float32(100.0) * sin(ph))
        var g = Int(Float32(128.0) + Float32(100.0) * cos(ph))
        var col = (UInt32(255) << 24) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(90)
        frames.append(List[UInt32](length=w * h, fill=col))

    var best = find_best_loop_window(frames, w, h, 8)
    assert_equal(best.length, 12)
    assert_true(best.total_score < Float32(1e-4), "Expected exact 0 seam score on periodic loop")

    var blended = apply_loop_crossfade(frames, w, h, 4)
    assert_equal(len(blended), nf - 4)


def test_v19g_reel_mp4_scrubber_and_cli_flags() raises:
    var mesh = torus(Float32(1.0), Float32(0.35), 16, 10, True)
    var mp4_p = String("/tmp/flint_v19g_reel_test.mp4")
    var html_p = String("/tmp/flint_v19g_reel_test.html")
    _ = remove_file(mp4_p)
    _ = remove_file(html_p)
    var res = render_product_reel(
        mesh,
        ReelConfig("v19g_reel", 64, 48, 12, 8, Float32(0.15)),
        html_out=html_p,
        mp4_out=mp4_p,
        mp4_with_audio=False,
        mp4_qp=24,
        use_avc1=True,
    )
    assert_true(res.ok and res.wrote_mp4 and res.mp4_bytes > 100 and res.wrote_html)
    assert_true(file_size(mp4_p) > 100)
    var html_b = read_bytes(html_p)
    var html_s = String(unsafe_from_utf8=html_b)
    assert_true(
        html_s.find("<video id='reel-video'").or_else(-1) >= 0 and html_s.find("src='flint_v19g_reel_test.mp4'").or_else(-1) >= 0,
        "#105: render_product_reel must emit <video id='reel-video'> scrubber referencing MP4",
    )
    var cli_b = read_bytes("tools/reel_tool.mojo")
    var cli_s = String(unsafe_from_utf8=cli_b)
    assert_true(
        cli_s.find('"--mp4"').or_else(-1) >= 0 and cli_s.find('"--qp"').or_else(-1) >= 0 and cli_s.find('"--no-audio"').or_else(-1) >= 0,
        "#105: tools/reel_tool.mojo must expose --mp4, --qp, and --no-audio CLI flags",
    )
    _ = remove_file(mp4_p)
    _ = remove_file(html_p)


def main() raises:
    test_render_reel_4_passes_and_beat_sheet()
    test_staged_exploded_view_and_non_overlapping_callouts()
    test_chroma_plate_edge_unmixing_and_stacked_alpha()
    test_loop_window_finder_and_crossfade()
    test_v19g_reel_mp4_scrubber_and_cli_flags()
    print("[PASS] test_flint_v5_render_reel (5/5 tests)")
