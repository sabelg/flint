"""Flint v5 Pure-Mojo Procedural Graphics Studies CLI (`tools/studies_tool.mojo`).

Subcommands:
  list                                              List 8 microstructure PBR materials & 7 sculpted SDF studies
  bake <material_id> [--res N] [--out-dir DIR]      Bake exact-periodic PBR maps (albedo/normal/orm/aux) + seam QA
  qa [sculpt_preset] [--grid N]                     Run SDF Lipschitz/raymarch stability QA + 4-channel geometry check
  wind-check                                        Run 4-channel wind/engraving/coating geometry QA suite
  export-glsl [--target glsl|wgsl]                  Emit drop-in wind deformation GLSL ES 3.00 or WGSL block
"""
from std.collections import List
from std.sys import argv

from flint.assets.image import encode_png
from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.platform.os import make_dirs, write_file_durable
from flint.procedural.micro_materials import (
    get_extended_pbr_catalog,
    micro_material_ids,
    synthesize_micro_material,
)
from flint.procedural.sdf_qa import (
    build_sculpt_study_graph,
    run_geometry_check_suite,
    run_sdf_stability_qa,
    sculpt_study_names,
)
from flint.procedural.wind_deform import emit_wind_glsl_es300, emit_wind_wgsl


def _parse_int(s: String, fallback: Int) -> Int:
    try:
        return Int(s)
    except:
        return fallback


def _str_list_json(xs: List[String]) -> String:
    var out = String("[")
    for i in range(len(xs)):
        if i > 0:
            out += ","
        out += json_quote(xs[i])
    return out + "]"


def _write_png_canvas(path: String, mut pixels: List[UInt32], w: Int, h: Int) -> Bool:
    var png = encode_png(pixels, w, h, software="flint-studies")
    return write_file_durable(path, png)


def main() raises:
    var args = argv()
    if len(args) < 2:
        print('{"ok":false,"usage":"flint-studies <list|bake|qa|wind-check|export-glsl> [args]"}')
        return

    var cmd = String(args[1])

    if cmd == "list":
        var mats = micro_material_ids()
        var sculpts = sculpt_study_names()
        var full_cat = get_extended_pbr_catalog()
        print(
            '{"ok":true,"command":"list"'
            + ',"micro_materials":' + _str_list_json(mats)
            + ',"sculpt_studies":' + _str_list_json(sculpts)
            + ',"total_catalog_materials":' + String(len(full_cat)) + "}"
        )
        return

    if cmd == "bake":
        if len(args) < 3:
            print('{"ok":false,"error":"bake requires <material_id> [--res N] [--out-dir DIR]"}')
            return
        var mat_id = String(args[2])
        var res = 128
        var out_dir = String("")
        var i = 3
        while i < len(args):
            var a = String(args[i])
            if a == "--res" and i + 1 < len(args):
                res = _parse_int(String(args[i + 1]), 128)
                i += 2
            elif a == "--out-dir" and i + 1 < len(args):
                out_dir = String(args[i + 1])
                i += 2
            else:
                i += 1
        var pbr = synthesize_micro_material(mat_id, resolution=res)
        var wrote_files = 0
        if out_dir.byte_length() > 0:
            _ = make_dirs(out_dir)
            var prefix = out_dir + "/" + mat_id
            if _write_png_canvas(prefix + "_albedo.png", pbr.albedo.pixels, pbr.albedo.width, pbr.albedo.height):
                wrote_files += 1
            if _write_png_canvas(prefix + "_normal.png", pbr.normal.pixels, pbr.normal.width, pbr.normal.height):
                wrote_files += 1
            if _write_png_canvas(prefix + "_orm.png", pbr.orm.pixels, pbr.orm.width, pbr.orm.height):
                wrote_files += 1
            if _write_png_canvas(prefix + "_aux.png", pbr.aux.pixels, pbr.aux.width, pbr.aux.height):
                wrote_files += 1
        print(
            '{"ok":' + ("true" if pbr.seam.passed else "false")
            + ',"command":"bake","material_id":' + json_quote(pbr.material_id)
            + ',"resolution":' + String(pbr.albedo.width)
            + ',"seam_passed":' + ("true" if pbr.seam.passed else "false")
            + ',"height_seam_ratio":' + String(Float64(pbr.seam.height_seam_ratio))
            + ',"albedo_seam_ratio":' + String(Float64(pbr.seam.albedo_seam_ratio))
            + ',"mean_ao":' + String(Float64(pbr.mean_ao))
            + ',"mean_roughness_before_aa":' + String(Float64(pbr.mean_roughness_before_aa))
            + ',"mean_roughness_after_aa":' + String(Float64(pbr.mean_roughness_after_aa))
            + ',"wrote_pngs":' + String(wrote_files) + "}"
        )
        return

    if cmd == "qa":
        var study = String("hammered_sphere")
        var grid = 7
        var i = 2
        if i < len(args) and not String(args[i]).startswith("--"):
            study = String(args[i])
            i += 1
        while i < len(args):
            if String(args[i]) == "--grid" and i + 1 < len(args):
                grid = _parse_int(String(args[i + 1]), 7)
                i += 2
            else:
                i += 1
        var g = build_sculpt_study_graph(study)
        var rep = run_sdf_stability_qa(g, Vec3(-1.2, -1.2, -1.2), Vec3(1.2, 1.2, 1.2), grid_res=grid)
        print(
            '{"ok":' + ("true" if rep.passed else "false")
            + ',"command":"qa","study":' + json_quote(study)
            + ',"samples_tested":' + String(rep.samples_tested)
            + ',"rays_tested":' + String(rep.rays_tested)
            + ',"hits":' + String(rep.hits)
            + ',"non_finite_dist":' + String(rep.non_finite_dist)
            + ',"lipschitz_max_grad":' + String(Float64(rep.lipschitz_max_grad))
            + ',"lipschitz_overshoots":' + String(rep.lipschitz_overshoots)
            + ',"exhausted_near":' + String(rep.exhausted_near)
            + ',"exhausted_hole":' + String(rep.exhausted_hole)
            + ',"issues":' + _str_list_json(rep.issues) + "}"
        )
        return

    if cmd == "wind-check":
        var rep = run_geometry_check_suite()
        print(
            '{"ok":' + ("true" if rep.passed else "false")
            + ',"command":"wind-check"'
            + ',"samples_tested":' + String(rep.samples_tested)
            + ',"wind_anchor_fixed":' + ("true" if rep.wind_anchor_fixed else "false")
            + ',"wind_max_inv_error":' + String(Float64(rep.wind_max_inv_error))
            + ',"wind_normal_max_err":' + String(Float64(rep.wind_normal_max_err))
            + ',"engrave_pass":' + ("true" if rep.engrave_pass else "false")
            + ',"coating_chip_pass":' + ("true" if rep.coating_chip_pass else "false")
            + ',"issues":' + _str_list_json(rep.issues) + "}"
        )
        return

    if cmd == "export-glsl":
        var target = String("glsl")
        var i = 2
        while i < len(args):
            if String(args[i]) == "--target" and i + 1 < len(args):
                target = String(args[i + 1])
                i += 2
            else:
                i += 1
        if target == "wgsl":
            print(emit_wind_wgsl())
        else:
            print(emit_wind_glsl_es300())
        return

    print('{"ok":false,"error":"unknown subcommand: ' + cmd + '"}')
