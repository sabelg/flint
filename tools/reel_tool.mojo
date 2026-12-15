"""Flint v5 Pure-Mojo 3D Render-Reel, Exploded-View & Motion-Prep CLI (`tools/reel_tool.mojo`).

Subcommands:
  presets                                                       List built-in 3D reel & exploded assembly presets
  render <preset_or_glb> [--width 256] [--height 192] [--fps 24] [--frames 32]
                         [--mp4 FILE] [--qp 26] [--no-audio] [--codec avc1|mp4v]
                         [--gif FILE] [--y4m FILE] [--html FILE] [--beats FILE] [--timeline FILE]
  explode <motor|gearbox> [--t 0.85] [--xray 1.0] [--cut 100.0] [--png FILE] [--html FILE]
  analyze-beats <preset_or_glb> [--frames 32] [--fps 24] [--timeline FILE]
  key-alpha [--png FILE] [--stacked-png FILE]                   Run synthetic chroma-plate edge-unmixing & stacked-alpha demo
  loop-check [--frames 24] [--min-len 8]                        Run periodic loop-window detection & crossfade seam check
"""
from std.collections import List
from std.ffi import external_call
from std.math import cos, max, min, sin
from std.sys import argv

from flint.assets.glb_native import load_native_glb
from flint.assets.image import encode_png
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.procedural.brep import BRepSolid, brep_to_mesh, cad_preset_by_name
from flint.procedural.shapes import icosahedron, merge, sphere, torus, torus_knot
from flint.studio.exploded_view import (
    ExplodedAssembly,
    ExplodedRenderConfig,
    brep_to_exploded_assembly,
    build_electric_motor_assembly,
    build_gearbox_assembly,
    export_exploded_view_html,
    flscn_scene_to_exploded_assembly,
    native_model_to_exploded_assembly,
    render_exploded_view,
)
from flint.studio.motion_prep import (
    KeyerConfig,
    apply_loop_crossfade,
    find_best_loop_window,
    key_chroma_frame,
    pack_stacked_alpha_frame,
)
from flint.studio.render_reel import (
    ReelConfig,
    analyze_reel_frames,
    reel_beats_to_json,
    render_product_reel,
    render_reel_frame,
    render_reel_timeline_png,
)


def _fail(msg: String):
    print('{"ok":false,"error":' + json_quote(msg) + "}")
    external_call["exit", NoneType](Int32(1))


def _parse_int_opt(args: List[String], flag: String, default_val: Int) -> Int:
    for i in range(len(args) - 1):
        if args[i] == flag:
            try:
                return Int(args[i + 1])
            except:
                return default_val
    return default_val


def _parse_f32_opt(args: List[String], flag: String, default_val: Float32) -> Float32:
    for i in range(len(args) - 1):
        if args[i] == flag:
            try:
                return Float32(Float64(args[i + 1]))
            except:
                return default_val
    return default_val


def _parse_str_opt(args: List[String], flag: String, default_val: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == flag:
            return args[i + 1]
    return default_val


def _has_flag(args: List[String], flag: String) -> Bool:
    for i in range(len(args)):
        if args[i] == flag:
            return True
    return False


def _write_text(path: String, text: String) -> Bool:
    var pdir = parent_directory(path)
    if pdir.byte_length() > 0:
        _ = make_dirs(pdir)
    var b = text.as_bytes()
    var buf = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        buf.append(b[i])
    return write_file_durable(path, buf)


def _load_mesh(src: String) -> Tuple[Bool, NativeMesh, String]:
    if src == "torus":
        return (True, torus(Float32(1.0), Float32(0.35), 28, 14, True), "preset:torus")
    if src == "torus_knot":
        return (True, torus_knot(2, 3, Float32(1.0), Float32(0.24), 56, 10, True), "preset:torus_knot")
    if src == "sphere":
        return (True, sphere(Float32(1.0), 24, True), "preset:sphere")
    if src == "icosahedron":
        return (True, icosahedron(Float32(1.0), 2, True), "preset:icosahedron")
    if src.endswith(".glb") or src.endswith(".GLB"):
        var mdl = load_native_glb(src)
        if len(mdl.meshes) == 0:
            return (False, NativeMesh(), "failed to load glb: " + src)
        return (True, mdl.meshes[0].copy() if len(mdl.meshes) == 1 else merge(mdl.meshes), "glb:" + src)
    var solid = cad_preset_by_name(src)
    var mesh = brep_to_mesh(solid)
    if len(mesh.indices) == 0:
        return (False, NativeMesh(), "unknown preset or empty mesh: " + src)
    return (True, mesh^, "cad:" + solid.name)


def _cmd_presets():
    print(
        '{"ok":true,'
        + '"reel_meshes":["torus","torus_knot","sphere","icosahedron","mounting_plate","stepped_shaft"],'
        + '"exploded_assemblies":["motor","gearbox"],'
        + '"reel_passes":["coral_hero","mono_mirror","finish_scan","wire_dust"]}'
    )


def _cmd_render(args: List[String]):
    var src = args[2] if len(args) >= 3 else String("torus")
    var w = max(64, min(720, _parse_int_opt(args, "--width", 224)))
    var h = max(64, min(720, _parse_int_opt(args, "--height", 168)))
    var fps = max(5, min(60, _parse_int_opt(args, "--fps", 24)))
    var frames = max(8, min(240, _parse_int_opt(args, "--frames", 32)))
    var gif_out = _parse_str_opt(args, "--gif", "")
    var y4m_out = _parse_str_opt(args, "--y4m", "")
    var mp4_out = _parse_str_opt(args, "--mp4", "")
    var qp = max(0, min(51, _parse_int_opt(args, "--qp", 26)))
    var no_audio = _has_flag(args, "--no-audio")
    var codec = _parse_str_opt(args, "--codec", "avc1")
    var use_avc1 = codec != "mp4v"
    var html_out = _parse_str_opt(args, "--html", "")
    var beats_out = _parse_str_opt(args, "--beats", "")
    var tl_out = _parse_str_opt(args, "--timeline", "")

    var loaded = _load_mesh(src)
    if not loaded[0]:
        _fail(loaded[2])

    var cfg = ReelConfig(src, w, h, fps, frames)
    var res = render_product_reel(
        loaded[1],
        cfg,
        gif_out,
        y4m_out,
        html_out,
        beats_out,
        tl_out,
        mp4_out=mp4_out,
        mp4_with_audio=not no_audio,
        mp4_qp=qp,
        use_avc1=use_avc1,
    )
    print(
        '{"ok":' + ("true" if res.ok else "false")
        + ',"source":' + json_quote(loaded[2])
        + ',"frames_rendered":' + String(res.frames_rendered)
        + ',"detected_cuts":' + String(res.detected_cuts)
        + ',"shot_count":' + String(res.shot_count)
        + ',"wrote_gif":' + ("true" if res.wrote_gif else "false")
        + ',"wrote_y4m":' + ("true" if res.wrote_y4m else "false")
        + ',"wrote_mp4":' + ("true" if res.wrote_mp4 else "false")
        + ',"mp4_bytes":' + String(res.mp4_bytes)
        + ',"qp":' + String(qp)
        + ',"audio":' + ("false" if no_audio else "true")
        + ',"wrote_html":' + ("true" if res.wrote_html else "false")
        + ',"wrote_beats":' + ("true" if res.wrote_beats else "false")
        + ',"wrote_timeline_png":' + ("true" if res.wrote_timeline_png else "false") + "}"
    )


def _cmd_explode(args: List[String]):
    var which = args[2] if (len(args) >= 3 and not args[2].startswith("--")) else String("motor")
    var glb_opt = _parse_str_opt(args, "--glb", "")
    var cad_opt = _parse_str_opt(args, "--cad", "")
    var scene_opt = _parse_str_opt(args, "--scene", "")
    var t = _parse_f32_opt(args, "--t", Float32(0.85))
    var xray = _parse_f32_opt(args, "--xray", Float32(1.0))
    var cut = _parse_f32_opt(args, "--cut", Float32(100.0))
    var png_out = _parse_str_opt(args, "--png", "")
    var html_out = _parse_str_opt(args, "--html", "")

    var asm: ExplodedAssembly
    if glb_opt.byte_length() > 0 or which.endswith(".glb") or which.endswith(".GLB"):
        var glb_p = glb_opt if glb_opt.byte_length() > 0 else which
        var mdl = load_native_glb(glb_p)
        if len(mdl.meshes) == 0:
            _fail("failed to load glb for explode: " + glb_p)
            return
        asm = native_model_to_exploded_assembly(glb_p, mdl)
    elif scene_opt.byte_length() > 0 or which.endswith(".flscn"):
        var sc_p = scene_opt if scene_opt.byte_length() > 0 else which
        asm = flscn_scene_to_exploded_assembly(sc_p)
        if len(asm.parts) == 0:
            _fail("failed to load scene for explode: " + sc_p)
            return
    elif cad_opt.byte_length() > 0:
        var solid = cad_preset_by_name(cad_opt)
        var solids = List[BRepSolid]()
        solids.append(solid^)
        asm = brep_to_exploded_assembly(cad_opt, solids)
    elif which == "motor":
        asm = build_electric_motor_assembly()
    elif which == "gearbox":
        asm = build_gearbox_assembly()
    else:
        # Fallback: treat positional arg as a B-Rep CAD preset name
        var solid = cad_preset_by_name(which)
        var solids = List[BRepSolid]()
        solids.append(solid^)
        asm = brep_to_exploded_assembly(which, solids)
        if len(asm.parts) == 0:
            _fail("unknown exploded assembly: " + which + " (expected motor|gearbox|<file.glb>|<file.flscn>|<cad_preset>)")
            return

    var cfg = ExplodedRenderConfig(480, 320, t, xray, cut, Float32(32.0), Float32(18.0), True)
    var rr = render_exploded_view(asm, cfg)
    var px = rr[0].copy()
    ref callouts = rr[1]

    var wrote_png = False
    if png_out.byte_length() > 0:
        var pdir = parent_directory(png_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var png = encode_png(px, cfg.width, cfg.height, "Flint ExplodedView", alpha=False)
        wrote_png = write_file_durable(png_out, png)

    var wrote_html = False
    if html_out.byte_length() > 0:
        wrote_html = _write_text(html_out, export_exploded_view_html(asm))

    print(
        '{"ok":true,"assembly":' + json_quote(asm.name)
        + ',"parts":' + String(len(asm.parts))
        + ',"callouts":' + String(len(callouts))
        + ',"silhouette_x":[' + String(rr[2]) + "," + String(rr[3]) + "]"
        + ',"wrote_png":' + ("true" if wrote_png else "false")
        + ',"wrote_html":' + ("true" if wrote_html else "false") + "}"
    )


def _cmd_analyze_beats(args: List[String]):
    var src = args[2] if len(args) >= 3 else String("torus")
    var frames_n = max(8, min(120, _parse_int_opt(args, "--frames", 32)))
    var fps = max(5, min(60, _parse_int_opt(args, "--fps", 24)))
    var tl_out = _parse_str_opt(args, "--timeline", "")
    var loaded = _load_mesh(src)
    if not loaded[0]:
        _fail(loaded[2])

    var frames = List[List[UInt32]](capacity=frames_n)
    for fi in range(frames_n):
        var t = Float32(fi) / Float32(max(1, frames_n - 1))
        frames.append(render_reel_frame(loaded[1], t, 160, 120))
    var sheet = analyze_reel_frames(frames, 160, 120, fps, Float32(0.18))
    if tl_out.byte_length() > 0:
        var pdir = parent_directory(tl_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var tl_bytes = render_reel_timeline_png(sheet)
        _ = write_file_durable(tl_out, tl_bytes)
    print('{"ok":true,"source":' + json_quote(loaded[2]) + ',"beats":' + reel_beats_to_json(sheet) + "}")


def _cmd_key_alpha(args: List[String]):
    var png_out = _parse_str_opt(args, "--png", "")
    var stacked_out = _parse_str_opt(args, "--stacked-png", "")
    var w = 128
    var h = 128
    var plate = (UInt32(255) << 24) | (UInt32(18) << 16) | (UInt32(236) << 8) | UInt32(36)
    var img = List[UInt32](length=w * h, fill=plate)
    # Draw soft-edged coral disc over green screen to exercise edge unmixing
    for y in range(h):
        for x in range(w):
            var dx = Float32(x - 64)
            var dy = Float32(y - 64)
            var d = (dx * dx + dy * dy)
            if d < Float32(36.0 * 36.0):
                var a = Float32(1.0) if d < Float32(32.0 * 32.0) else Float32(0.5)
                var r = Int(Float32(236.0) * a + Float32(18.0) * (Float32(1.0) - a))
                var g = Int(Float32(84.0) * a + Float32(236.0) * (Float32(1.0) - a))
                var b = Int(Float32(62.0) * a + Float32(36.0) * (Float32(1.0) - a))
                img[y * w + x] = (UInt32(255) << 24) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)

    var keyed = key_chroma_frame(img, w, h, KeyerConfig.auto_default())
    var rgba = keyed[0].copy()
    var st = keyed[1]
    var stacked = pack_stacked_alpha_frame(rgba, w, h)

    var wrote_png = False
    if png_out.byte_length() > 0:
        var pdir = parent_directory(png_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var png_bytes = encode_png(rgba, w, h, "Flint AlphaKeyer", alpha=True)
        wrote_png = write_file_durable(png_out, png_bytes)

    var wrote_stacked = False
    if stacked_out.byte_length() > 0:
        var pdir = parent_directory(stacked_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        var stacked_bytes = encode_png(stacked, w, h * 2, "Flint StackedAlpha", alpha=False)
        wrote_stacked = write_file_durable(stacked_out, stacked_bytes)

    print(
        '{"ok":true,"transparent_pixels":' + String(st.transparent_pixels)
        + ',"edge_pixels":' + String(st.edge_pixels)
        + ',"opaque_pixels":' + String(st.opaque_pixels)
        + ',"wrote_png":' + ("true" if wrote_png else "false")
        + ',"wrote_stacked_png":' + ("true" if wrote_stacked else "false") + "}"
    )


def _cmd_loop_check(args: List[String]):
    var nf = max(12, min(96, _parse_int_opt(args, "--frames", 24)))
    var min_len = max(4, _parse_int_opt(args, "--min-len", 8))
    var w = 48
    var h = 48
    var frames = List[List[UInt32]](capacity=nf)
    for fi in range(nf):
        var ph = Float32(fi % 12) / Float32(12.0) * Float32(6.28318530)
        var r = Int(Float32(128.0) + Float32(96.0) * sin(ph))
        var g = Int(Float32(128.0) + Float32(96.0) * cos(ph))
        var col = (UInt32(255) << 24) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(110)
        frames.append(List[UInt32](length=w * h, fill=col))

    var best = find_best_loop_window(frames, w, h, min_len)
    var blended = apply_loop_crossfade(frames, w, h, 3)
    print(
        '{"ok":true,"frames":' + String(nf)
        + ',"best_start":' + String(best.start_idx)
        + ',"best_end":' + String(best.end_idx)
        + ',"loop_length":' + String(best.length)
        + ',"seam_score":' + String(Float64(best.total_score))
        + ',"crossfaded_frames":' + String(len(blended)) + "}"
    )


def main():
    var raw = argv()
    var args = List[String](capacity=len(raw))
    for i in range(len(raw)):
        args.append(String(raw[i]))
    if len(args) < 2:
        _fail("usage: reel <presets|render|explode|analyze-beats|key-alpha|loop-check> ...")
    var cmd = args[1]
    if cmd == "presets":
        _cmd_presets()
    elif cmd == "render":
        _cmd_render(args)
    elif cmd == "explode":
        _cmd_explode(args)
    elif cmd == "analyze-beats":
        _cmd_analyze_beats(args)
    elif cmd == "key-alpha":
        _cmd_key_alpha(args)
    elif cmd == "loop-check":
        _cmd_loop_check(args)
    else:
        _fail("unknown subcommand: " + cmd)
