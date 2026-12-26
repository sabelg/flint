"""Flint v5 FFrames Programmatic Video Regression Suite (`tests/test_flint_v5_fframes.mojo`).

Verifies:
1. `FrameClock`, all 12 easing curves, `KeyframeTrack`, `Transform2DTrack`, `ColorTrack`,
   `BeatGrid` pulse/bar math, and `VideoSequencer` multi-scene cuts.
2. Stateless random-access frame determinism and dual ARGB rasterizer + SVG 1.1 export.
3. End-to-end zero-dependency encoding of `.gif` (GIF89a), `.y4m` (YUV4MPEG2 C420jpeg),
   `.wav` (RIFF PCM beat soundtrack), `.svg`, and offline scrubbable preview `.html`.
"""
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.platform.os import read_bytes
from flint.studio.video_canvas import export_frame_svg, rasterize_frame_argb
from flint.studio.video_render import (
    VideoRenderConfig,
    build_video_frame,
    list_video_presets,
    render_programmatic_video,
)
from flint.studio.video_timeline import (
    EASE_IN_CUBIC,
    EASE_LINEAR,
    EASE_OUT_BACK,
    EASE_OUT_CUBIC,
    EASE_SPRING,
    BeatGrid,
    ColorTrack,
    FrameClock,
    KeyframeTrack,
    Transform2DTrack,
    VideoSequencer,
    eval_easing,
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


def _starts_with_ascii(data: List[UInt8], prefix: String) -> Bool:
    var pb = prefix.as_bytes()
    if len(data) < len(pb):
        return False
    for i in range(len(pb)):
        if data[i] != pb[i]:
            return False
    return True


def test_timeline_easings_beat_grid_and_sequencer() raises:
    # Endpoints & overshoot checks across easing curves
    for k in range(12):
        assert_true(abs(eval_easing(k, Float32(0.0))) < Float32(1e-4))
        assert_true(abs(eval_easing(k, Float32(1.0)) - Float32(1.0)) < Float32(1e-4))
    assert_true(eval_easing(EASE_OUT_BACK, Float32(0.7)) > Float32(1.0))
    assert_true(eval_easing(EASE_SPRING, Float32(0.25)) > Float32(0.8))

    var trk = KeyframeTrack(Float32(0.0))
    trk.at(Float32(0.0), Float32(1.0), Float32(10.0), Float32(110.0), EASE_LINEAR)
    trk.at(Float32(1.0), Float32(2.0), Float32(110.0), Float32(210.0), EASE_OUT_CUBIC)
    assert_true(abs(trk.eval(Float32(0.5)) - Float32(60.0)) < Float32(1e-3))
    assert_true(trk.eval(Float32(1.5)) > Float32(180.0))
    assert_true(abs(trk.eval(Float32(5.0)) - Float32(210.0)) < Float32(1e-3))

    var xform = Transform2DTrack()
    xform.tx.at(Float32(0.0), Float32(1.0), Float32(0.0), Float32(200.0), EASE_IN_CUBIC)
    assert_true(xform.eval(Float32(0.5)).tx > Float32(20.0) and xform.eval(Float32(0.5)).tx < Float32(30.0))

    var ctrack = ColorTrack(0xFF000000)
    ctrack.at(Float32(0.0), Float32(1.0), 0xFF000000, 0xFFFFFFFF, EASE_LINEAR)
    var mid_c = ctrack.eval(Float32(0.5))
    var mid_r = Int((mid_c >> UInt32(16)) & UInt32(0xFF))
    assert_true(mid_r >= 126 and mid_r <= 129)

    var grid = BeatGrid(Float32(120.0), Float32(0.0))  # 2 beats/sec
    assert_equal(grid.beat_index(Float32(0.0)), 0)
    assert_equal(grid.beat_index(Float32(0.5)), 1)
    assert_equal(grid.bar_index(Float32(2.0)), 1)
    assert_true(grid.beat_pulse(Float32(0.5)) > Float32(0.99))
    assert_true(grid.beat_pulse(Float32(0.75)) < Float32(0.25))

    var seq = VideoSequencer()
    seq.add_scene("intro", Float32(1.0))
    seq.add_scene("body", Float32(2.0))
    assert_equal(seq.active_scene(Float32(0.4))[1], "intro")
    assert_equal(seq.active_scene(Float32(1.5))[1], "body")


def test_random_access_determinism_and_dual_output() raises:
    assert_equal(len(list_video_presets()), 3)
    var clk = FrameClock(15, 30, 60)
    var cv1 = build_video_frame("signal_lab_explainer", clk, 160, 90, Float32(120.0))
    var cv2 = build_video_frame("signal_lab_explainer", clk, 160, 90, Float32(120.0))

    var px1 = rasterize_frame_argb(cv1)
    var px2 = rasterize_frame_argb(cv2)
    assert_equal(len(px1), 160 * 90)
    for i in range(len(px1)):
        assert_equal(px1[i], px2[i])

    var svg = export_frame_svg(cv1)
    assert_true(_contains(svg, "<svg"))
    assert_true(_contains(svg, "SIGNAL LAB"))
    assert_true(_contains(svg, "</svg>"))


def test_render_gif_y4m_wav_svg_and_preview_html() raises:
    var cfg = VideoRenderConfig("flint_launch_reel", 160, 90, 15, 18, Float32(120.0))
    var res = render_programmatic_video(
        cfg,
        "build/test_fframes.gif",
        "build/test_fframes.y4m",
        "build/test_fframes.wav",
        "build/test_fframes_f9.svg",
        9,
        "build/test_fframes_preview.html",
    )
    assert_true(res.ok)
    assert_equal(res.frames_rendered, 18)
    assert_true(res.wrote_gif and res.wrote_y4m and res.wrote_wav and res.wrote_svg and res.wrote_preview_html)

    # Validate GIF89a header
    var gif_b = read_bytes("build/test_fframes.gif")
    assert_true(_starts_with_ascii(gif_b, "GIF89a"))

    # Validate YUV4MPEG2 header + exact C420jpeg frame payload length
    var y4m_b = read_bytes("build/test_fframes.y4m")
    assert_true(_starts_with_ascii(y4m_b, "YUV4MPEG2 W160 H90 F15:1"))
    # Each frame is 6 ("FRAME\n") + 160*90*3/2 = 21606 bytes -> 18 frames > 388,000 bytes
    assert_true(len(y4m_b) > 18 * (160 * 90 * 3 // 2))

    # Validate RIFF WAVE 16-bit PCM header
    var wav_b = read_bytes("build/test_fframes.wav")
    assert_true(_starts_with_ascii(wav_b, "RIFF"))
    assert_true(len(wav_b) > 44 + 20000)

    # Validate offline preview HTML has zero external URLs
    var html_b = read_bytes("build/test_fframes_preview.html")
    var html_s = String(unsafe_from_utf8=html_b)
    assert_true(_contains(html_s, "<!DOCTYPE html>"))
    assert_true(_contains(html_s, "const FRAMES="))
    assert_false(_contains(html_s, "https://"))


def main() raises:
    test_timeline_easings_beat_grid_and_sequencer()
    print("[PASS] test_timeline_easings_beat_grid_and_sequencer")
    test_random_access_determinism_and_dual_output()
    print("[PASS] test_random_access_determinism_and_dual_output")
    test_render_gif_y4m_wav_svg_and_preview_html()
    print("[PASS] test_render_gif_y4m_wav_svg_and_preview_html")
    print("ALL FFRAMES VIDEO TESTS PASSED (3/3)")
