"""Flint v5 Pure-Mojo Parametric Floorplan, 3-Tier Spatial Audit, DXF Readback & 3D Greybox CLI (`tools/plan_tool.mojo`).

Subcommands:
  presets                                                       List built-in architectural & level-hub floorplan presets
  validate <preset>                                             Run area-balance, BFS connectivity & 3-tier spatial audit
  export <preset> [--dxf FILE] [--svg FILE] [--html FILE]       Export DXF (with readback check), SVG, HTML report & optional 3D GLB
                  [--glb FILE]
  extrude-3d <preset> [--glb FILE]                              Extrude walkable 3D greybox mesh and optionally write .glb
"""
from std.collections import List
from std.ffi import external_call
from std.sys import argv

from flint.assets.glb_writer import encode_native_glb
from flint.assets.json_write import json_quote
from flint.assets.model import NativeModel
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.procedural.floorplan import (
    export_floorplan_report_html,
    export_floorplan_svg,
    floorplan_preset_by_name,
    floorplan_preset_names,
    floorplan_to_3d_mesh,
    validate_floorplan,
    verify_floorplan_dxf_readback,
)


def _fail(msg: String):
    print('{"ok":false,"error":' + json_quote(msg) + "}")
    external_call["exit", NoneType](Int32(1))


def _parse_str_opt(args: List[String], flag: String, default_val: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == flag:
            return args[i + 1]
    return default_val


def _write_text(path: String, text: String) -> Bool:
    var pdir = parent_directory(path)
    if pdir.byte_length() > 0:
        _ = make_dirs(pdir)
    var b = text.as_bytes()
    var buf = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        buf.append(b[i])
    return write_file_durable(path, buf)


def _is_known_preset(name: String) -> Bool:
    var names = floorplan_preset_names()
    for i in range(len(names)):
        if names[i] == name:
            return True
    return False


def _cmd_presets():
    var names = floorplan_preset_names()
    var arr = String("[")
    for i in range(len(names)):
        if i > 0:
            arr += ","
        arr += json_quote(names[i])
    arr += "]"
    print('{"ok":true,"presets":' + arr + "}")


def _cmd_validate(args: List[String]):
    var name = args[2] if len(args) >= 3 else String("workshop_floor")
    if not _is_known_preset(name):
        _fail("unknown floorplan preset: " + name)
    var spec = floorplan_preset_by_name(name)
    var rep = validate_floorplan(spec)
    var rb = verify_floorplan_dxf_readback(spec)
    print(
        '{"ok":' + ("true" if (rep.ok and rb[1].ok) else "false")
        + ',"preset":' + json_quote(spec.name)
        + ',"gross_area_m2":' + String(Float64(rep.gross_area_m2))
        + ',"net_area_m2":' + String(Float64(rep.net_programmed_area_m2))
        + ',"circulation_ratio":' + String(Float64(rep.circulation_ratio))
        + ',"reachable_rooms":' + String(rep.reachable_rooms)
        + ',"total_rooms":' + String(rep.total_rooms)
        + ',"tier1_errors":' + String(rep.tier1_errors)
        + ',"tier2_revisions":' + String(rep.tier2_revisions)
        + ',"tier3_advisories":' + String(rep.tier3_advisories)
        + ',"dxf_readback_ok":' + ("true" if rb[1].ok else "false")
        + ',"dxf_entities":' + String(rb[1].readback_entities) + "}"
    )
    if not (rep.ok and rb[1].ok):
        external_call["exit", NoneType](Int32(1))


def _cmd_export(args: List[String]):
    var name = args[2] if len(args) >= 3 else String("workshop_floor")
    if not _is_known_preset(name):
        _fail("unknown floorplan preset: " + name)
    var dxf_out = _parse_str_opt(args, "--dxf", "")
    var svg_out = _parse_str_opt(args, "--svg", "")
    var html_out = _parse_str_opt(args, "--html", "")
    var glb_out = _parse_str_opt(args, "--glb", "")

    var spec = floorplan_preset_by_name(name)
    var rep = validate_floorplan(spec)
    var rb = verify_floorplan_dxf_readback(spec)

    var wrote_dxf = False
    if dxf_out.byte_length() > 0:
        wrote_dxf = _write_text(dxf_out, rb[0])
    var wrote_svg = False
    if svg_out.byte_length() > 0:
        wrote_svg = _write_text(svg_out, export_floorplan_svg(spec, rep))
    var wrote_html = False
    if html_out.byte_length() > 0:
        wrote_html = _write_text(html_out, export_floorplan_report_html(spec, rep, rb[1]))
    var wrote_glb = False
    if glb_out.byte_length() > 0:
        var m = floorplan_to_3d_mesh(spec)
        var mdl = NativeModel()
        mdl.meshes.append(m^)
        var glb = encode_native_glb(mdl)
        var pdir = parent_directory(glb_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        wrote_glb = write_file_durable(glb_out, glb)

    print(
        '{"ok":' + ("true" if (rep.ok and rb[1].ok) else "false")
        + ',"preset":' + json_quote(spec.name)
        + ',"dxf_readback_ok":' + ("true" if rb[1].ok else "false")
        + ',"dxf_entities":' + String(rb[1].readback_entities)
        + ',"wrote_dxf":' + ("true" if wrote_dxf else "false")
        + ',"wrote_svg":' + ("true" if wrote_svg else "false")
        + ',"wrote_html":' + ("true" if wrote_html else "false")
        + ',"wrote_glb":' + ("true" if wrote_glb else "false") + "}"
    )


def _cmd_extrude_3d(args: List[String]):
    var name = args[2] if len(args) >= 3 else String("workshop_floor")
    if not _is_known_preset(name):
        _fail("unknown floorplan preset: " + name)
    var glb_out = _parse_str_opt(args, "--glb", "")
    var spec = floorplan_preset_by_name(name)
    var m = floorplan_to_3d_mesh(spec)
    var nv = len(m.positions) // 3
    var nt = len(m.indices) // 3
    var wrote_glb = False
    if glb_out.byte_length() > 0:
        var mdl = NativeModel()
        mdl.meshes.append(m^)
        var glb = encode_native_glb(mdl)
        var pdir = parent_directory(glb_out)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        wrote_glb = write_file_durable(glb_out, glb)
    print(
        '{"ok":true,"preset":' + json_quote(spec.name)
        + ',"vertices":' + String(nv)
        + ',"triangles":' + String(nt)
        + ',"wrote_glb":' + ("true" if wrote_glb else "false") + "}"
    )


def main():
    var raw = argv()
    var args = List[String](capacity=len(raw))
    for i in range(len(raw)):
        args.append(String(raw[i]))
    if len(args) < 2:
        _fail("usage: plan <presets|validate|export|extrude-3d> ...")
    var cmd = args[1]
    if cmd == "presets":
        _cmd_presets()
    elif cmd == "validate":
        _cmd_validate(args)
    elif cmd == "export":
        _cmd_export(args)
    elif cmd == "extrude-3d":
        _cmd_extrude_3d(args)
    else:
        _fail("unknown subcommand: " + cmd)
