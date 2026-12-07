"""Flint v5 Pure-Mojo ASCII DXF Inspector, Revision Diff, B-Rep Extruder & Offline HTML Viewer CLI (`tools/dxf_tool.mojo`).

Subcommands:
  inspect <file_or_preset>                                   Inspect layers, entity counts & 2D bounds
  export <preset> --out FILE.dxf                             Export R2000/AC1015 ASCII DXF
  diff <old> <new> [--html OUT.html]                         Diff two DXF drawings + scalloped revision clouds
  extrude <file_or_preset> [--height H] [--layer L]          Extrude closed DXF contours + holes into 3D B-Rep solids
  viewer <file_or_preset> --out OUT.html                     Export single-file self-contained offline CAD HTML viewer
"""
from std.collections import List
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.dxf import (
    DxfDocument,
    dxf_preset_by_name,
    dxf_to_brep_solids,
    export_dxf,
    parse_dxf,
)
from flint.procedural.dxf_diff import diff_dxf_documents
from flint.studio.dxf_html import export_dxf_diff_html, export_dxf_viewer_html


def _parse_f32(s: String, fallback: Float32) -> Float32:
    try:
        return Float32(Float64(s))
    except:
        return fallback


def _ends_with_ci(s: String, suffix: String) -> Bool:
    var sb = s.as_bytes()
    var tb = suffix.as_bytes()
    if len(sb) < len(tb):
        return False
    var off = len(sb) - len(tb)
    for i in range(len(tb)):
        var c = sb[off + i]
        if c >= 65 and c <= 90:
            c += 32
        if c != tb[i]:
            return False
    return True


def _load_dxf(target: String) -> Tuple[Bool, String, DxfDocument]:
    if _ends_with_ci(target, ".dxf"):
        var raw = read_bytes(target)
        if len(raw) == 0:
            return (False, "failed to read DXF file: " + target, DxfDocument())
        var text = String(unsafe_from_utf8=raw)
        return (True, target, parse_dxf(text, target))
    var doc = dxf_preset_by_name(target)
    return (True, "preset:" + doc.name, doc^)


def _write_text(path: String, text: String) -> Bool:
    var par = parent_directory(path)
    if par.byte_length() > 0 and par != ".":
        _ = make_dirs(par)
    var b = text.as_bytes()
    var buf = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        buf.append(b[i])
    return write_file_durable(path, buf)


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-dxf <inspect|export|diff|extrude|viewer> [args]"}')
        return
    var cmd = String(args[1])

    if cmd == "inspect":
        var target = String(args[2]) if len(args) >= 3 else String("bracket_v1")
        var loaded = _load_dxf(target)
        if not loaded[0]:
            print('{"ok":false,"error":' + json_quote(loaded[1]) + "}")
            return
        ref doc = loaded[2]
        var b = doc.compute_bounds()
        print(
            '{"ok":true,"source":' + json_quote(loaded[1])
            + ',"name":' + json_quote(doc.name)
            + ',"units":' + json_quote(doc.units)
            + ',"layers":' + String(len(doc.layers))
            + ',"entities":' + String(len(doc.entities))
            + ',"bounds_min":[' + String(Float64(b[0].x)) + "," + String(Float64(b[0].y)) + "]"
            + ',"bounds_max":[' + String(Float64(b[1].x)) + "," + String(Float64(b[1].y)) + "]}"
        )
        return

    if cmd == "export":
        var preset = String(args[2]) if len(args) >= 3 else String("bracket_v1")
        var out_path = String("")
        var i = 3
        while i + 1 < len(args):
            if String(args[i]) == "--out":
                out_path = String(args[i + 1])
                i += 2
            else:
                i += 1
        var doc = dxf_preset_by_name(preset)
        var dxf_txt = export_dxf(doc)
        var wrote = False
        if out_path.byte_length() > 0:
            wrote = _write_text(out_path, dxf_txt)
        print(
            '{"ok":true,"preset":' + json_quote(doc.name)
            + ',"entities":' + String(len(doc.entities))
            + ',"bytes":' + String(dxf_txt.byte_length())
            + ',"wrote":' + ("true" if wrote else "false")
            + ',"out":' + json_quote(out_path) + "}"
        )
        return

    if cmd == "diff":
        var old_t = String(args[2]) if len(args) >= 3 else String("bracket_v1")
        var new_t = String(args[3]) if len(args) >= 4 else String("bracket_v2")
        var html_out = String("")
        var i = 4
        while i + 1 < len(args):
            if String(args[i]) == "--html" or String(args[i]) == "--out":
                html_out = String(args[i + 1])
                i += 2
            else:
                i += 1
        var lo = _load_dxf(old_t)
        if not lo[0]:
            print('{"ok":false,"error":' + json_quote(lo[1]) + "}")
            return
        var ln = _load_dxf(new_t)
        if not ln[0]:
            print('{"ok":false,"error":' + json_quote(ln[1]) + "}")
            return
        var diff = diff_dxf_documents(lo[2], ln[2])
        var html_bytes = 0
        var wrote_html = False
        if html_out.byte_length() > 0:
            var html = export_dxf_diff_html(diff, ln[2].layers)
            html_bytes = html.byte_length()
            wrote_html = _write_text(html_out, html)
        print(
            '{"ok":true,"old":' + json_quote(lo[1])
            + ',"new":' + json_quote(ln[1])
            + ',"unchanged":' + String(diff.unchanged_count)
            + ',"deleted":' + String(diff.deleted_count)
            + ',"added":' + String(diff.added_count)
            + ',"modified":' + String(diff.modified_count)
            + ',"revision_clouds":' + String(len(diff.clouds))
            + ',"html_bytes":' + String(html_bytes)
            + ',"wrote_html":' + ("true" if wrote_html else "false") + "}"
        )
        return

    if cmd == "extrude":
        var target = String(args[2]) if len(args) >= 3 else String("bracket_v1")
        var height = Float32(10.0)
        var layer = String("")
        var i = 3
        while i + 1 < len(args):
            var k = String(args[i])
            if k == "--height":
                height = _parse_f32(String(args[i + 1]), Float32(10.0))
                i += 2
            elif k == "--layer":
                layer = String(args[i + 1])
                i += 2
            else:
                i += 1
        var loaded = _load_dxf(target)
        if not loaded[0]:
            print('{"ok":false,"error":' + json_quote(loaded[1]) + "}")
            return
        var solids = dxf_to_brep_solids(loaded[2], height, layer)
        var total_vol = Float64(0.0)
        var all_valid = len(solids) > 0
        for si in range(len(solids)):
            var v = brep_validate(solids[si])
            if not v.is_manifold:
                all_valid = False
            var m = brep_measure(solids[si])
            total_vol += Float64(m.volume)
        print(
            '{"ok":' + ("true" if all_valid else "false")
            + ',"source":' + json_quote(loaded[1])
            + ',"solids":' + String(len(solids))
            + ',"total_volume_m3":' + String(total_vol)
            + ',"all_manifold":' + ("true" if all_valid else "false") + "}"
        )
        return

    if cmd == "viewer":
        var target = String(args[2]) if len(args) >= 3 else String("floorplan_v1")
        var out_path = String("")
        var i = 3
        while i + 1 < len(args):
            if String(args[i]) == "--out":
                out_path = String(args[i + 1])
                i += 2
            else:
                i += 1
        var loaded = _load_dxf(target)
        if not loaded[0]:
            print('{"ok":false,"error":' + json_quote(loaded[1]) + "}")
            return
        var html = export_dxf_viewer_html(loaded[2])
        var wrote = False
        if out_path.byte_length() > 0:
            wrote = _write_text(out_path, html)
        print(
            '{"ok":true,"source":' + json_quote(loaded[1])
            + ',"html_bytes":' + String(html.byte_length())
            + ',"wrote":' + ("true" if wrote else "false")
            + ',"out":' + json_quote(out_path) + "}"
        )
        return

    print('{"ok":false,"error":"unknown subcommand","subcommand":' + json_quote(cmd) + "}")
