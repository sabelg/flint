"""Flint Pure-Mojo Architectural Studio CLI (`tools/arch_tool.mojo`).

Subcommands:
  zoning [--district CODE] [--lot-w M] [--lot-d M] [--far F] [--max-h M] [--out-step FILE] [--out-glb FILE]
  program [--name NAME] [--headcount N] [--out-dxf FILE] [--out-svg FILE] [--out-glb FILE]
  axon [--preset NAME] [--az DEG] [--el DEG] [--cut-y M] [--out-svg FILE] [--out-dxf FILE]
  bom [--preset NAME] [--dxf FILE] [--out-csv FILE] [--out-json FILE]
  verify [--preset workshop_floor|research_lab|level_hub]
"""
from std.collections import List
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.procedural.arch_studio import (
    ARCH_DISCLAIMER,
    AxonSheetConfig,
    WorkplaceProgramSpec,
    ZoningEnvelopeSpec,
    bom_report_json,
    build_zoning_envelope,
    compile_workplace_program,
    compute_solids_bom,
    export_program_deliverables,
    export_zoning_step_and_glb,
    extract_dxf_quantities,
    project_axon_sheet,
    verification_report_json,
    verify_floorplan_requirements,
    zoning_result_json,
)
from flint.procedural.brep import BRepSolid, cad_preset_by_name
from flint.procedural.dxf import parse_dxf
from flint.procedural.floorplan import floorplan_preset_by_name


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


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-arch <zoning|program|axon|bom|verify> [args]"}')
        return
    var cmd = String(args[1])

    if cmd == "zoning":
        var spec = ZoningEnvelopeSpec()
        var out_step = String("")
        var out_glb = String("")
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--district" and i + 1 < len(args):
                spec.district_code = String(args[i + 1]); i += 2
            elif a == "--lot-w" and i + 1 < len(args):
                spec.lot_width_m = _f32_arg(String(args[i + 1]), spec.lot_width_m); i += 2
            elif a == "--lot-d" and i + 1 < len(args):
                spec.lot_depth_m = _f32_arg(String(args[i + 1]), spec.lot_depth_m); i += 2
            elif a == "--far" and i + 1 < len(args):
                spec.max_far = _f32_arg(String(args[i + 1]), spec.max_far); i += 2
            elif a == "--max-h" and i + 1 < len(args):
                spec.max_height_m = _f32_arg(String(args[i + 1]), spec.max_height_m); i += 2
            elif a == "--out-step" and i + 1 < len(args):
                out_step = String(args[i + 1]); i += 2
            elif a == "--out-glb" and i + 1 < len(args):
                out_glb = String(args[i + 1]); i += 2
            else:
                i += 1
        var zres = build_zoning_envelope(spec)
        var exp = export_zoning_step_and_glb(zres, out_step, out_glb)
        print(
            '{"ok":' + ("true" if zres.ok else "false")
            + ',"command":"zoning","wrote_step":' + ("true" if exp[0] else "false")
            + ',"wrote_glb":' + ("true" if exp[2] else "false")
            + ',"envelope":' + zoning_result_json(zres) + "}"
        )
        return

    if cmd == "program":
        var spec = WorkplaceProgramSpec()
        var out_dxf = String("")
        var out_svg = String("")
        var out_glb = String("")
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--name" and i + 1 < len(args):
                spec.project_name = String(args[i + 1]); i += 2
            elif a == "--headcount" and i + 1 < len(args):
                spec.headcount = _int_arg(String(args[i + 1]), spec.headcount); i += 2
            elif a == "--out-dxf" and i + 1 < len(args):
                out_dxf = String(args[i + 1]); i += 2
            elif a == "--out-svg" and i + 1 < len(args):
                out_svg = String(args[i + 1]); i += 2
            elif a == "--out-glb" and i + 1 < len(args):
                out_glb = String(args[i + 1]); i += 2
            else:
                i += 1
        var pres = compile_workplace_program(spec)
        var exp = export_program_deliverables(pres, out_dxf, out_svg, out_glb)
        print(
            '{"ok":' + ("true" if pres.ok else "false")
            + ',"command":"program","planned_seats":' + String(pres.planned_seats)
            + ',"target_gross_area_m2":' + String(Float64(pres.target_gross_area_m2))
            + ',"total_occupant_load":' + String(pres.total_occupant_load)
            + ',"required_exits":' + String(pres.required_exits)
            + ',"wrote_dxf":' + ("true" if exp[0] else "false")
            + ',"wrote_svg":' + ("true" if exp[1] else "false")
            + ',"wrote_glb":' + ("true" if exp[2] else "false")
            + ',"disclaimer":' + json_quote(ARCH_DISCLAIMER) + "}"
        )
        return

    if cmd == "axon":
        var preset = String("polysolid_room")
        var cfg = AxonSheetConfig()
        var out_svg = String("")
        var out_dxf = String("")
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--preset" and i + 1 < len(args):
                preset = String(args[i + 1]); i += 2
            elif a == "--az" and i + 1 < len(args):
                cfg.azimuth_deg = _f32_arg(String(args[i + 1]), cfg.azimuth_deg); i += 2
            elif a == "--el" and i + 1 < len(args):
                cfg.elevation_deg = _f32_arg(String(args[i + 1]), cfg.elevation_deg); i += 2
            elif a == "--cut-y" and i + 1 < len(args):
                cfg.has_cut_plane = True
                cfg.cut_y_m = _f32_arg(String(args[i + 1]), cfg.cut_y_m); i += 2
            elif a == "--out-svg" and i + 1 < len(args):
                out_svg = String(args[i + 1]); i += 2
            elif a == "--out-dxf" and i + 1 < len(args):
                out_dxf = String(args[i + 1]); i += 2
            else:
                i += 1
        var solids = List[BRepSolid]()
        solids.append(cad_preset_by_name(preset))
        var ax = project_axon_sheet(solids, cfg)
        var w_svg = _write_text(out_svg, ax.svg_text) if (ax.ok and out_svg.byte_length() > 0) else False
        var w_dxf = _write_text(out_dxf, ax.dxf_text) if (ax.ok and out_dxf.byte_length() > 0) else False
        print(
            '{"ok":' + ("true" if ax.ok else "false")
            + ',"command":"axon","preset":' + json_quote(preset)
            + ',"total_segments":' + String(ax.total_segments)
            + ',"cut_segments":' + String(ax.cut_segments)
            + ',"silhouette_segments":' + String(ax.silhouette_segments)
            + ',"crease_segments":' + String(ax.crease_segments)
            + ',"hidden_segments":' + String(ax.hidden_segments)
            + ',"wrote_svg":' + ("true" if w_svg else "false")
            + ',"wrote_dxf":' + ("true" if w_dxf else "false") + "}"
        )
        return

    if cmd == "bom":
        var preset = String("polysolid_room")
        var dxf_path = String("")
        var out_csv = String("")
        var out_json = String("")
        var i = 2
        while i < len(args):
            var a = String(args[i])
            if a == "--preset" and i + 1 < len(args):
                preset = String(args[i + 1]); i += 2
            elif a == "--dxf" and i + 1 < len(args):
                dxf_path = String(args[i + 1]); i += 2
            elif a == "--out-csv" and i + 1 < len(args):
                out_csv = String(args[i + 1]); i += 2
            elif a == "--out-json" and i + 1 < len(args):
                out_json = String(args[i + 1]); i += 2
            else:
                i += 1
        if dxf_path.byte_length() > 0:
            var d = parse_dxf(String(unsafe_from_utf8=read_bytes(dxf_path)), dxf_path)
            var rows = extract_dxf_quantities(d)
            print('{"ok":true,"command":"bom","mode":"dxf","row_count":' + String(len(rows)) + "}")
            return
        var solids = List[BRepSolid]()
        solids.append(cad_preset_by_name(preset))
        var rep = compute_solids_bom(solids, preset, "Flint CAD Preset")
        var rj = bom_report_json(rep)
        if out_csv.byte_length() > 0:
            _ = _write_text(out_csv, rep.to_csv())
        if out_json.byte_length() > 0:
            _ = _write_text(out_json, rj)
        print(rj)
        return

    if cmd == "verify":
        var preset = String("workshop_floor")
        var i = 2
        while i < len(args):
            if String(args[i]) == "--preset" and i + 1 < len(args):
                preset = String(args[i + 1]); i += 2
            else:
                i += 1
        var fp = floorplan_preset_by_name(preset)
        var rep = verify_floorplan_requirements(fp)
        print(verification_report_json(rep))
        return

    print('{"ok":false,"error":"Unknown arch subcommand","cmd":' + json_quote(cmd) + "}")
