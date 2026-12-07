"""Flint v5 Pure-Mojo B-Rep CAD & ISO 10303-21 STEP CLI (`tools/cad_tool.mojo`).

Subcommands:
  presets                                                       List built-in parametric B-Rep presets
  measure <preset>                                              Measure exact volume, area, centroid, AABB & Euler
  validate <preset>                                             Validate closed manifold half-edge topology
  boolean <union|subtract|intersect>                            Run exact planar BSP boolean demo + validate
  export-step <preset> [--units mm|m] [--up y|z] [--out FILE]   Export ISO 10303-21 STEP AP214 + report
"""
from std.collections import List
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.procedural.brep import (
    BREP_BOOL_INTERSECT,
    BREP_BOOL_SUBTRACT,
    BREP_BOOL_UNION,
    brep_boolean,
    brep_box,
    brep_cylinder,
    cad_preset_by_name,
    cad_preset_names,
)
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.step_export import (
    STEP_UNIT_M,
    STEP_UNIT_MM,
    STEP_UP_Y,
    STEP_UP_Z,
    StepExportConfig,
    export_brep_step,
)


def _str_list_json(xs: List[String]) -> String:
    var out = String("[")
    for i in range(len(xs)):
        if i > 0:
            out += ","
        out += json_quote(xs[i])
    return out + "]"


def _write_text_file(path: String, text: String) -> Bool:
    var parent = parent_directory(path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var buf = List[UInt8]()
    var b = text.as_bytes()
    for i in range(len(b)):
        buf.append(b[i])
    return write_file_durable(path, buf)


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-cad <presets|measure|validate|boolean|export-step> [args]"}')
        return

    var cmd = String(args[1])

    if cmd == "presets":
        var names = cad_preset_names()
        var arr = String("[")
        for i in range(len(names)):
            if i > 0:
                arr += ","
            var s = cad_preset_by_name(names[i])
            var m = brep_measure(s)
            arr += (
                '{"name":' + json_quote(s.name)
                + ',"vertices":' + String(m.vertex_count)
                + ',"edges":' + String(m.edge_count)
                + ',"faces":' + String(m.face_count)
                + ',"euler":' + String(m.euler_characteristic)
                + ',"volume_m3":' + String(m.volume) + "}"
            )
        arr += "]"
        print('{"ok":true,"command":"presets","count":' + String(len(names)) + ',"presets":' + arr + "}")
        return

    if cmd == "measure":
        var preset = String(args[2]) if len(args) >= 3 else String("mounting_plate")
        var s = cad_preset_by_name(preset)
        var m = brep_measure(s)
        print(
            '{"ok":true,"command":"measure","name":' + json_quote(s.name)
            + ',"volume_m3":' + String(m.volume)
            + ',"surface_area_m2":' + String(m.surface_area)
            + ',"centroid":[' + String(Float64(m.centroid.x)) + "," + String(Float64(m.centroid.y)) + "," + String(Float64(m.centroid.z)) + "]"
            + ',"vertices":' + String(m.vertex_count)
            + ',"edges":' + String(m.edge_count)
            + ',"faces":' + String(m.face_count)
            + ',"euler":' + String(m.euler_characteristic) + "}"
        )
        return

    if cmd == "validate":
        var preset = String(args[2]) if len(args) >= 3 else String("mounting_plate")
        var s = cad_preset_by_name(preset)
        var v = brep_validate(s)
        print(
            '{"ok":' + ("true" if v.valid else "false")
            + ',"command":"validate","name":' + json_quote(s.name)
            + ',"is_closed":' + ("true" if v.is_closed else "false")
            + ',"is_manifold":' + ("true" if v.is_manifold else "false")
            + ',"positive_volume":' + ("true" if v.positive_volume else "false")
            + ',"unpaired_edges":' + String(v.unpaired_edges)
            + ',"non_manifold_edges":' + String(v.non_manifold_edges)
            + ',"degenerate_faces":' + String(v.degenerate_faces)
            + ',"error_codes":' + _str_list_json(v.error_codes) + "}"
        )
        return

    if cmd == "boolean":
        var op_name = String(args[2]) if len(args) >= 3 else String("subtract")
        var op = BREP_BOOL_SUBTRACT
        if op_name == "union":
            op = BREP_BOOL_UNION
        elif op_name == "intersect":
            op = BREP_BOOL_INTERSECT
        var box = brep_box(Float32(0.10), Float32(0.04), Float32(0.08), Vec3(), "plate")
        var tool = brep_cylinder(Float32(0.018), Float32(0.08), 16, Vec3(0.01, 0.0, 0.0), "bore")
        var bres = brep_boolean(box, tool, op, "bool_" + op_name)
        ref sol = bres[0]
        ref brep = bres[1]
        var m = brep_measure(sol)
        var v = brep_validate(sol)
        print(
            '{"ok":' + ("true" if v.valid else "false")
            + ',"command":"boolean","op":' + json_quote(op_name)
            + ',"output_faces":' + String(brep.output_faces)
            + ',"welded_vertices":' + String(brep.welded_vertices)
            + ',"tjunctions_stitched":' + String(brep.tjunctions_stitched)
            + ',"volume_m3":' + String(m.volume)
            + ',"is_closed":' + ("true" if v.is_closed else "false")
            + ',"unpaired_edges":' + String(v.unpaired_edges) + "}"
        )
        return

    if cmd == "export-step":
        var preset = String(args[2]) if len(args) >= 3 else String("mounting_plate")
        var units = STEP_UNIT_MM
        var up = STEP_UP_Z
        var out_path = String("")
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--units" and i + 1 < len(args):
                units = STEP_UNIT_M if String(args[i + 1]) == "m" else STEP_UNIT_MM
                i += 2
            elif a == "--up" and i + 1 < len(args):
                up = STEP_UP_Y if String(args[i + 1]).lower() == "y" else STEP_UP_Z
                i += 2
            elif a == "--out" and i + 1 < len(args):
                out_path = String(args[i + 1])
                i += 2
            else:
                i += 1
        var s = cad_preset_by_name(preset)
        var cfg = StepExportConfig(units, up, s.name)
        var res = export_brep_step(s, cfg)
        ref text = res[0]
        ref rep = res[1]
        var wrote = False
        if out_path.byte_length() > 0:
            wrote = _write_text_file(out_path, text)
        print(
            '{"ok":' + ("true" if rep.ok else "false")
            + ',"command":"export-step","preset":' + json_quote(s.name)
            + ',"units":' + json_quote(rep.units_name)
            + ',"up_axis":' + json_quote(rep.up_axis_name)
            + ',"entities":' + String(rep.entity_count)
            + ',"vertices":' + String(rep.vertex_count)
            + ',"edges":' + String(rep.edge_count)
            + ',"faces":' + String(rep.face_count)
            + ',"hole_bounds":' + String(rep.hole_bound_count)
            + ',"watertight":' + ("true" if rep.watertight else "false")
            + ',"bytes":' + String(text.byte_length())
            + ',"wrote_out":' + ("true" if wrote else "false") + "}"
        )
        return

    print('{"ok":false,"error":"unknown subcommand: ' + cmd + '"}')
