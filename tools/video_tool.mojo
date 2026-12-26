"""Flint v5 Pure-Mojo Programmatic Video Renderer CLI (`tools/video_tool.mojo`).

Subcommands:
  presets                                                            List built-in motion video presets
  render [<preset>] [--fps N] [--width W] [--height H] [--frames N]
                    [--bpm B] [--mp4 F] [--codec avc1|mp4v] [--qp N]
                    [--mp4-quality Q] [--gif F] [--y4m F] [--wav F]
                    [--svg-out F] [--svg-frame K] [--preview-html F]   Render video/audio/SVG/preview
"""
from std.collections import List
from std.ffi import external_call
from std.math import isfinite
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.studio.video_render import (
    VideoRenderConfig,
    is_valid_video_preset,
    list_video_presets,
    render_programmatic_video,
)


def _try_parse_int(s: String) -> Tuple[Bool, Int]:
    try:
        return (True, Int(s))
    except:
        return (False, 0)


def _try_parse_f32(s: String) -> Tuple[Bool, Float32]:
    try:
        return (True, Float32(Float64(s)))
    except:
        return (False, Float32(0.0))


def _fail(msg: String):
    print('{"ok":false,"error":' + json_quote(msg) + "}")
    external_call["exit", NoneType](Int32(1))


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-video <presets|render> [args]"}')
        external_call["exit", NoneType](Int32(1))
        return
    var cmd = String(args[1])

    if cmd == "presets":
        var ps = list_video_presets()
        var arr = String("[")
        for i in range(len(ps)):
            if i > 0:
                arr += ","
            arr += json_quote(ps[i])
        arr += "]"
        print('{"ok":true,"count":' + String(len(ps)) + ',"presets":' + arr + "}")
        return

    if cmd == "render":
        var has_preset = len(args) >= 3 and not String(args[2]).startswith("--")
        var preset = String(args[2]) if has_preset else String("flint_launch_reel")
        var width = 320
        var height = 180
        var fps = 24
        var total_frames = 48
        var bpm = Float32(120.0)
        var mp4_out = String("")
        var mp4_codec = String("avc1")
        var mp4_qp = 26
        var mp4_quality = 80
        var gif_out = String("")
        var y4m_out = String("")
        var wav_out = String("")
        var svg_out = String("")
        var svg_frame = 0
        var preview_html = String("")

        var i = 3 if has_preset else 2
        while i < len(args):
            var k = String(args[i])
            if i + 1 >= len(args):
                _fail("missing value for flag: " + k)
                return
            var v = String(args[i + 1])
            if k == "--width":
                var p = _try_parse_int(v)
                if not p[0]:
                    _fail("invalid integer for --width: " + v)
                    return
                width = p[1]
            elif k == "--height":
                var p = _try_parse_int(v)
                if not p[0]:
                    _fail("invalid integer for --height: " + v)
                    return
                height = p[1]
            elif k == "--fps":
                var p = _try_parse_int(v)
                if not p[0]:
                    _fail("invalid integer for --fps: " + v)
                    return
                fps = p[1]
            elif k == "--frames":
                var p = _try_parse_int(v)
                if not p[0]:
                    _fail("invalid integer for --frames: " + v)
                    return
                total_frames = p[1]
            elif k == "--bpm":
                var p = _try_parse_f32(v)
                if not p[0]:
                    _fail("invalid float for --bpm: " + v)
                    return
                bpm = p[1]
            elif k == "--mp4":
                mp4_out = v
            elif k == "--codec":
                if v != "avc1" and v != "mp4v":
                    _fail("invalid --codec (expected avc1 or mp4v): " + v)
                    return
                mp4_codec = v
            elif k == "--qp":
                var p = _try_parse_int(v)
                if not p[0]:
                    _fail("invalid integer for --qp: " + v)
                    return
                mp4_qp = p[1]
            elif k == "--mp4-quality":
                var p = _try_parse_int(v)
                if not p[0]:
                    _fail("invalid integer for --mp4-quality: " + v)
                    return
                mp4_quality = p[1]
            elif k == "--gif":
                gif_out = v
            elif k == "--y4m":
                y4m_out = v
            elif k == "--wav":
                wav_out = v
            elif k == "--svg-out":
                svg_out = v
            elif k == "--svg-frame":
                var p = _try_parse_int(v)
                if not p[0]:
                    _fail("invalid integer for --svg-frame: " + v)
                    return
                svg_frame = p[1]
            elif k == "--preview-html":
                preview_html = v
            else:
                _fail("unknown argument: " + k)
                return
            i += 2

        if not is_valid_video_preset(preset):
            _fail("unknown video preset: " + preset)
            return
        if width < 2:
            _fail("invalid --width (must be >= 2): " + String(width))
            return
        if height < 2:
            _fail("invalid --height (must be >= 2): " + String(height))
            return
        if fps <= 0:
            _fail("invalid --fps (must be > 0): " + String(fps))
            return
        if total_frames <= 0:
            _fail("invalid --frames (must be > 0): " + String(total_frames))
            return
        if not isfinite(bpm) or bpm <= Float32(0.0):
            _fail("invalid --bpm (must be finite > 0)")
            return
        if mp4_quality < 0 or mp4_quality > 100:
            _fail("invalid --mp4-quality (must be 0..100): " + String(mp4_quality))
            return
        if mp4_qp < 0 or mp4_qp > 51:
            _fail("invalid --qp (must be 0..51): " + String(mp4_qp))
            return

        var cfg = VideoRenderConfig(preset, width, height, fps, total_frames, bpm)
        var res = render_programmatic_video(
            cfg,
            gif_out,
            y4m_out,
            wav_out,
            svg_out,
            svg_frame,
            preview_html,
            mp4_out,
            mp4_quality,
            use_avc1=(mp4_codec == "avc1"),
            mp4_qp=mp4_qp,
        )
        print(
            '{"ok":' + ("true" if res.ok else "false")
            + ',"preset":' + json_quote(res.preset)
            + ',"frames_rendered":' + String(res.frames_rendered)
            + ',"wrote_mp4":' + ("true" if res.wrote_mp4 else "false")
            + ',"mp4_bytes":' + String(res.mp4_bytes)
            + ',"wrote_gif":' + ("true" if res.wrote_gif else "false")
            + ',"wrote_y4m":' + ("true" if res.wrote_y4m else "false")
            + ',"wrote_wav":' + ("true" if res.wrote_wav else "false")
            + ',"wrote_svg":' + ("true" if res.wrote_svg else "false")
            + ',"wrote_preview_html":' + ("true" if res.wrote_preview_html else "false")
            + ',"svg_bytes":' + String(res.svg_bytes)
            + ',"preview_html_bytes":' + String(res.preview_html_bytes) + "}"
        )
        if not res.ok:
            external_call["exit", NoneType](Int32(1))
        return

    print('{"ok":false,"error":"unknown subcommand","subcommand":' + json_quote(cmd) + "}")
    external_call["exit", NoneType](Int32(1))
