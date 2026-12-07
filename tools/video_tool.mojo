"""Flint v5 Pure-Mojo Programmatic Video Renderer CLI (`tools/video_tool.mojo`).

Subcommands:
  presets                                                            List built-in motion video presets
  render <preset> [--fps N] [--width W] [--height H] [--frames N]
                  [--bpm B] [--gif F] [--y4m F] [--wav F]
                  [--svg-out F] [--svg-frame K] [--preview-html F]   Render video/audio/SVG/preview
"""
from std.collections import List
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.studio.video_render import (
    VideoRenderConfig,
    list_video_presets,
    render_programmatic_video,
)


def _parse_int(s: String, fallback: Int) -> Int:
    try:
        return Int(s)
    except:
        return fallback


def _parse_f32(s: String, fallback: Float32) -> Float32:
    try:
        return Float32(Float64(s))
    except:
        return fallback


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-video <presets|render> [args]"}')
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
        var preset = String(args[2]) if len(args) >= 3 else String("flint_launch_reel")
        var width = 320
        var height = 180
        var fps = 24
        var total_frames = 48
        var bpm = Float32(120.0)
        var gif_out = String("")
        var y4m_out = String("")
        var wav_out = String("")
        var svg_out = String("")
        var svg_frame = 0
        var preview_html = String("")

        var i = 3
        while i + 1 < len(args):
            var k = String(args[i])
            var v = String(args[i + 1])
            if k == "--width":
                width = _parse_int(v, 320)
            elif k == "--height":
                height = _parse_int(v, 180)
            elif k == "--fps":
                fps = _parse_int(v, 24)
            elif k == "--frames":
                total_frames = _parse_int(v, 48)
            elif k == "--bpm":
                bpm = _parse_f32(v, Float32(120.0))
            elif k == "--gif":
                gif_out = v
            elif k == "--y4m":
                y4m_out = v
            elif k == "--wav":
                wav_out = v
            elif k == "--svg-out":
                svg_out = v
            elif k == "--svg-frame":
                svg_frame = _parse_int(v, 0)
            elif k == "--preview-html":
                preview_html = v
            i += 2

        var cfg = VideoRenderConfig(preset, width, height, fps, total_frames, bpm)
        var res = render_programmatic_video(
            cfg, gif_out, y4m_out, wav_out, svg_out, svg_frame, preview_html
        )
        print(
            '{"ok":' + ("true" if res.ok else "false")
            + ',"preset":' + json_quote(res.preset)
            + ',"frames_rendered":' + String(res.frames_rendered)
            + ',"wrote_gif":' + ("true" if res.wrote_gif else "false")
            + ',"wrote_y4m":' + ("true" if res.wrote_y4m else "false")
            + ',"wrote_wav":' + ("true" if res.wrote_wav else "false")
            + ',"wrote_svg":' + ("true" if res.wrote_svg else "false")
            + ',"wrote_preview_html":' + ("true" if res.wrote_preview_html else "false")
            + ',"svg_bytes":' + String(res.svg_bytes)
            + ',"preview_html_bytes":' + String(res.preview_html_bytes) + "}"
        )
        return

    print('{"ok":false,"error":"unknown subcommand","subcommand":' + json_quote(cmd) + "}")
