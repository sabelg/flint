"""Flint Pure-Mojo Unified Motion Engine CLI (`tools/motion_tool.mojo`).

Subcommands:
  eases [--ease NAME] [--samples N] [--out-svg FILE]            Evaluate any Anime v4 easing/bezier/spring curve
  spring [--duration S] [--bounce B] [--out-svg FILE]           Evaluate perceptual spring settling & overshoot
  stagger [--count N] [--cols C] [--rows R] [--from first|last|center] [--step S] [--ease NAME]
  timeline [--eval-t S]                                         Run multi-track relative-offset + additive timeline demo
  morph [--from square] [--to star] [--t 0.5] [--start 0.0] [--end 1.0]
"""
from std.collections import List
from std.math import cos, max, sin
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.core.anime import (
    AnimeTimeline,
    COMP_ADDITIVE,
    EaseSpec,
    MotionPath2D,
    STAGGER_AXIS_BOTH,
    STAGGER_FROM_CENTER,
    STAGGER_FROM_FIRST,
    STAGGER_FROM_LAST,
    SpringSpec,
    StaggerConfig,
    compute_stagger,
    ease_preset_names,
    eval_ease,
    morph_polyline,
    parse_ease,
    render_ease_svg,
    slice_drawable_path,
)
from flint.core.math import Vec2
from flint.platform.os import make_dirs, parent_directory, write_file_durable


comptime _TAU: Float32 = 6.28318530


def _write_text(path: String, text: String) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var buf = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        buf.append(b)
    return write_file_durable(path, buf)


def _f32_arg(s: String, fallback: Float32) -> Float32:
    try:
        return Float32(Float64(s))
    except:
        return fallback


def _int_arg(s: String, fallback: Int) -> Int:
    try:
        return Int(s)
    except:
        return fallback


def _poly(sides: Int, star: Bool = False) -> List[Vec2]:
    var pts = List[Vec2]()
    var verts = sides * 2 if star else sides
    for i in range(verts + 1):
        var ang = _TAU * Float32(i % verts) / Float32(verts)
        var r = Float32(100.0) * (Float32(0.45) if (star and (i % 2 == 1)) else Float32(1.0))
        pts.append(Vec2(cos(ang) * r, sin(ang) * r))
    return pts^


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-motion <eases|spring|stagger|timeline|morph> [args]"}')
        return
    var cmd = String(args[1])

    if cmd == "eases":
        var ease_s = String("")
        var samples = 9
        var out_svg = String("")
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--ease" and i + 1 < len(args):
                ease_s = String(args[i + 1]); i += 2
            elif a == "--samples" and i + 1 < len(args):
                samples = max(3, _int_arg(String(args[i + 1]), 9)); i += 2
            elif a == "--out-svg" and i + 1 < len(args):
                out_svg = String(args[i + 1]); i += 2
            else:
                i += 1
        if ease_s.byte_length() == 0:
            var names = ease_preset_names()
            var arr = String("[")
            for k in range(len(names)):
                if k > 0:
                    arr += ","
                arr += json_quote(names[k])
            arr += "]"
            print('{"ok":true,"command":"eases","count":' + String(len(names)) + ',"presets":' + arr + "}")
            return
        var spec = parse_ease(ease_s)
        var vals = String("[")
        for k in range(samples):
            if k > 0:
                vals += ","
            vals += String(Float64(eval_ease(spec, Float32(k) / Float32(samples - 1))))
        vals += "]"
        var w_svg = _write_text(out_svg, render_ease_svg(ease_s, spec)) if out_svg.byte_length() > 0 else False
        print('{"ok":true,"command":"eases","ease":' + json_quote(ease_s) + ',"values":' + vals + ',"wrote_svg":' + ("true" if w_svg else "false") + "}")
        return

    if cmd == "spring":
        var dur = Float32(0.6)
        var bounce = Float32(0.30)
        var out_svg = String("")
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--duration" and i + 1 < len(args):
                dur = _f32_arg(String(args[i + 1]), dur); i += 2
            elif a == "--bounce" and i + 1 < len(args):
                bounce = _f32_arg(String(args[i + 1]), bounce); i += 2
            elif a == "--out-svg" and i + 1 < len(args):
                out_svg = String(args[i + 1]); i += 2
            else:
                i += 1
        var sp = SpringSpec.perceptual(dur, bounce)
        var peak = Float32(0.0)
        for k in range(65):
            var v = sp.eval_normalized(Float32(k) / Float32(64.0))
            if v > peak:
                peak = v
        var w_svg = _write_text(out_svg, render_ease_svg("spring(" + String(Float64(dur)) + "," + String(Float64(bounce)) + ")", EaseSpec.from_spring(sp))) if out_svg.byte_length() > 0 else False
        print(
            '{"ok":true,"command":"spring","stiffness":' + String(Float64(sp.stiffness))
            + ',"damping":' + String(Float64(sp.damping))
            + ',"settling_duration_s":' + String(Float64(sp.settling_duration_s))
            + ',"peak_overshoot":' + String(Float64(peak))
            + ',"wrote_svg":' + ("true" if w_svg else "false") + "}"
        )
        return

    if cmd == "stagger":
        var count = 9
        var cols = 3
        var rows = 3
        var from_m = STAGGER_FROM_CENTER
        var step = Float32(0.1)
        var ease_s = String("linear")
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--count" and i + 1 < len(args):
                count = _int_arg(String(args[i + 1]), count); i += 2
            elif a == "--cols" and i + 1 < len(args):
                cols = _int_arg(String(args[i + 1]), cols); i += 2
            elif a == "--rows" and i + 1 < len(args):
                rows = _int_arg(String(args[i + 1]), rows); i += 2
            elif a == "--step" and i + 1 < len(args):
                step = _f32_arg(String(args[i + 1]), step); i += 2
            elif a == "--ease" and i + 1 < len(args):
                ease_s = String(args[i + 1]); i += 2
            elif a == "--from" and i + 1 < len(args):
                var fm = String(args[i + 1]).lower()
                from_m = STAGGER_FROM_LAST if fm == "last" else (STAGGER_FROM_FIRST if fm == "first" else STAGGER_FROM_CENTER)
                i += 2
            else:
                i += 1
        var scfg = StaggerConfig(step, Float32(0.0), from_m, 0, cols, rows, STAGGER_AXIS_BOTH, parse_ease(ease_s))
        var vals = compute_stagger(count, scfg)
        var arr = String("[")
        for k in range(len(vals)):
            if k > 0:
                arr += ","
            arr += String(Float64(vals[k]))
        arr += "]"
        print('{"ok":true,"command":"stagger","count":' + String(len(vals)) + ',"delays":' + arr + "}")
        return

    if cmd == "timeline":
        var eval_t = Float32(0.5)
        var i = 2
        while i < len(args):
            if String(args[i]) == "--eval-t" and i + 1 < len(args):
                eval_t = _f32_arg(String(args[i + 1]), eval_t); i += 2
            else:
                i += 1
        var tl = AnimeTimeline("demo_tl")
        tl.add_label("start", Float32(0.0))
        tl.add("hero", "x", Float32(0.0), Float32(10.0), Float32(0.6), parse_ease("outCubic"), "start")
        tl.add("hero", "x", Float32(0.0), Float32(2.0), Float32(0.4), parse_ease("outBounce"), "-=0.3", 1, False, COMP_ADDITIVE)
        print(
            '{"ok":true,"command":"timeline","tracks":' + String(len(tl.tracks))
            + ',"duration_s":' + String(Float64(tl.duration_s()))
            + ',"eval_t":' + String(Float64(eval_t))
            + ',"hero_x":' + String(Float64(tl.eval_property("hero", "x", eval_t))) + "}"
        )
        return

    if cmd == "morph":
        var t = Float32(0.5)
        var s0 = Float32(0.0)
        var s1 = Float32(1.0)
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--t" and i + 1 < len(args):
                t = _f32_arg(String(args[i + 1]), t); i += 2
            elif a == "--start" and i + 1 < len(args):
                s0 = _f32_arg(String(args[i + 1]), s0); i += 2
            elif a == "--end" and i + 1 < len(args):
                s1 = _f32_arg(String(args[i + 1]), s1); i += 2
            else:
                i += 1
        var m = morph_polyline(_poly(4, False), _poly(5, True), t, 32)
        var sl = slice_drawable_path(m, s0, s1, 32)
        var mp = MotionPath2D(m)
        print(
            '{"ok":true,"command":"morph","morphed_points":' + String(len(m))
            + ',"sliced_points":' + String(len(sl))
            + ',"total_length":' + String(Float64(mp.total_length)) + "}"
        )
        return

    print('{"ok":false,"error":"Unknown motion subcommand","cmd":' + json_quote(cmd) + "}")
