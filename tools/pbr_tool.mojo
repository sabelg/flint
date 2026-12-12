"""Flint v5 Pure-Mojo Exact-Periodic PBR Atlas, Weathering, HeightLerp Blend & Verifier CLI (`tools/pbr_tool.mojo`).

Subcommands:
  list                                                              List all 50 calibrated PBR atlas materials
  search <query> [--limit N]                                        Search materials by keyword/category/use
  recommend <object> [--env E] [--limit N]                          Recommend calibrated materials for an object
  synth <id> [--size N] [--weather-preset P] [--wear..--dust F] [--out DIR]  Synthesize + weather + export PNG bundle
  blend <a> <b> [--mode height|cavity|linear] [--factor F] [--size N] [--out DIR]  HeightLerp/Cavity A×B blend
  verify <id> [--size N]                                            Run CI physical PBR & zero-seam verification
  export-llms [--out FILE]                                          Export agent-ready llms.txt PBR catalog
"""
from std.collections import List
from std.sys import argv

from flint.assets.json_write import json_quote
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.procedural.pbr_atlas import (
    PbrVerifyReport,
    export_pbr_atlas_llms_txt,
    export_pbr_bundle,
    get_pbr_atlas,
    recommend_pbr_for_object,
    search_pbr_atlas,
    synthesize_atlas_material,
    verify_pbr_set,
)
from flint.procedural.pbr_blend import (
    blend_mode_name,
    blend_pbr_materials,
    parse_blend_mode,
)
from flint.procedural.pbr_catalog import PbrMaterialSpec
from flint.procedural.pbr_weather import (
    PbrWeatherParams,
    apply_pbr_weathering,
    pbr_weather_preset,
)
from flint.procedural.textures import TexCanvas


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


def _spec_json(sp: PbrMaterialSpec) -> String:
    return (
        '{"id":' + json_quote(sp.id)
        + ',"category":' + json_quote(sp.category)
        + ',"real_world_size_m":' + String(Float64(sp.real_world_size_m))
        + ',"projection":' + json_quote(sp.projection)
        + ',"base_roughness":' + String(Float64(sp.base_roughness))
        + ',"base_metallic":' + String(Float64(sp.base_metallic))
        + ',"best_objects":' + json_quote(sp.best_objects)
        + ',"avoid_objects":' + json_quote(sp.avoid_objects)
        + ',"pairs_well_with":' + json_quote(sp.pairs_well_with) + "}"
    )


def _verify_json(rep: PbrVerifyReport) -> String:
    var issues = String("[")
    for i in range(len(rep.issues)):
        if i > 0:
            issues += ","
        issues += json_quote(rep.issues[i])
    issues += "]"
    return (
        '{"material_id":' + json_quote(rep.material_id)
        + ',"width":' + String(rep.width)
        + ',"height":' + String(rep.height)
        + ',"passed":' + ("true" if rep.passed else "false")
        + ',"seam_ok":' + ("true" if rep.seam_ok else "false")
        + ',"finite_ok":' + ("true" if rep.finite_ok else "false")
        + ',"normals_unit_ok":' + ("true" if rep.normals_unit_ok else "false")
        + ',"albedo_physical_ok":' + ("true" if rep.albedo_physical_ok else "false")
        + ',"orm_valid_ok":' + ("true" if rep.orm_valid_ok else "false")
        + ',"saa_monotonic_ok":' + ("true" if rep.saa_monotonic_ok else "false")
        + ',"max_normal_len_err":' + String(Float64(rep.max_normal_len_err))
        + ',"dielectric_oob_fraction":' + String(Float64(rep.dielectric_oob_fraction))
        + ',"height_seam_ratio":' + String(Float64(rep.height_seam_ratio))
        + ',"albedo_seam_ratio":' + String(Float64(rep.albedo_seam_ratio))
        + ',"issues":' + issues + "}"
    )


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
        print('{"ok":false,"usage":"flint-pbr <list|search|recommend|synth|blend|verify|export-llms> [args]"}')
        return
    var cmd = String(args[1])

    if cmd == "list":
        var specs = get_pbr_atlas()
        var arr = String("[")
        for i in range(len(specs)):
            if i > 0:
                arr += ","
            arr += '{"id":' + json_quote(specs[i].id) + ',"category":' + json_quote(specs[i].category) + ',"tile_m":' + String(Float64(specs[i].real_world_size_m)) + "}"
        arr += "]"
        print('{"ok":true,"count":' + String(len(specs)) + ',"materials":' + arr + "}")
        return

    if cmd == "search":
        var q = String(args[2]) if len(args) >= 3 else String("marble")
        var lim = 8
        var i = 3
        while i + 1 < len(args):
            if String(args[i]) == "--limit":
                lim = _parse_int(String(args[i + 1]), 8)
                i += 2
            else:
                i += 1
        var hits = search_pbr_atlas(q, lim)
        var arr = String("[")
        for k in range(len(hits)):
            if k > 0:
                arr += ","
            arr += _spec_json(hits[k])
        arr += "]"
        print('{"ok":true,"query":' + json_quote(q) + ',"count":' + String(len(hits)) + ',"results":' + arr + "}")
        return

    if cmd == "recommend":
        var obj = String(args[2]) if len(args) >= 3 else String("kitchen counter")
        var env = String("")
        var lim = 5
        var i = 3
        while i + 1 < len(args):
            var k = String(args[i])
            if k == "--env" or k == "--environment":
                env = String(args[i + 1])
                i += 2
            elif k == "--limit":
                lim = _parse_int(String(args[i + 1]), 5)
                i += 2
            else:
                i += 1
        var hits = recommend_pbr_for_object(obj, env, lim)
        var arr = String("[")
        for k in range(len(hits)):
            if k > 0:
                arr += ","
            arr += _spec_json(hits[k])
        arr += "]"
        print('{"ok":true,"object":' + json_quote(obj) + ',"count":' + String(len(hits)) + ',"recommendations":' + arr + "}")
        return

    if cmd == "verify":
        var mat_id = String(args[2]) if len(args) >= 3 else String("calacatta_gold_marble")
        var size = 128
        var i = 3
        while i + 1 < len(args):
            if String(args[i]) == "--size":
                size = _parse_int(String(args[i + 1]), 128)
                i += 2
            else:
                i += 1
        var pbr = synthesize_atlas_material(mat_id, size)
        var rep = verify_pbr_set(pbr)
        print('{"ok":' + ("true" if rep.passed else "false") + ',"verify":' + _verify_json(rep) + "}")
        return

    if cmd == "synth":
        var mat_id = String(args[2]) if len(args) >= 3 else String("patinated_verdigris_bronze")
        var size = 128
        var out_dir = String("")
        var weather_preset = String("")
        var custom_weather = False
        var wp = PbrWeatherParams.clean()
        var i = 3
        while i + 1 < len(args):
            var k = String(args[i])
            var v = String(args[i + 1])
            if k == "--size":
                size = _parse_int(v, 128)
            elif k == "--out":
                out_dir = v
            elif k == "--weather-preset":
                weather_preset = v
            elif k == "--wear":
                wp.wear = _parse_f32(v, 0.0); custom_weather = True
            elif k == "--dirt":
                wp.dirt = _parse_f32(v, 0.0); custom_weather = True
            elif k == "--wet":
                wp.wet = _parse_f32(v, 0.0); custom_weather = True
            elif k == "--moss":
                wp.moss = _parse_f32(v, 0.0); custom_weather = True
            elif k == "--rust":
                wp.rust = _parse_f32(v, 0.0); custom_weather = True
            elif k == "--dust":
                wp.dust = _parse_f32(v, 0.0); custom_weather = True
            i += 2

        var base = synthesize_atlas_material(mat_id, size)
        var has_wm = False
        var wm = TexCanvas(1, 1, 0)
        var final_pbr = base^
        if weather_preset.byte_length() > 0 or custom_weather:
            var eff = pbr_weather_preset(weather_preset) if weather_preset.byte_length() > 0 else PbrWeatherParams.clean()
            if wp.wear > 0.0:
                eff.wear = wp.wear
            if wp.dirt > 0.0:
                eff.dirt = wp.dirt
            if wp.wet > 0.0:
                eff.wet = wp.wet
            if wp.moss > 0.0:
                eff.moss = wp.moss
            if wp.rust > 0.0:
                eff.rust = wp.rust
            if wp.dust > 0.0:
                eff.dust = wp.dust
            var wres = apply_pbr_weathering(final_pbr, eff)
            final_pbr = wres.pbr.copy()
            wm = wres.weather_mask.copy()
            has_wm = True

        var vrep = verify_pbr_set(final_pbr)
        var files_written = 0
        if out_dir.byte_length() > 0:
            var ex = export_pbr_bundle(final_pbr, out_dir, has_wm, wm)
            files_written = ex[1]
        print(
            '{"ok":' + ("true" if vrep.passed else "false")
            + ',"material_id":' + json_quote(final_pbr.material_id)
            + ',"size":' + String(size)
            + ',"weathered":' + ("true" if has_wm else "false")
            + ',"files_written":' + String(files_written)
            + ',"out_dir":' + json_quote(out_dir)
            + ',"verify":' + _verify_json(vrep) + "}"
        )
        return

    if cmd == "blend":
        var mat_a = String(args[2]) if len(args) >= 3 else String("red_brick_aged")
        var mat_b = String(args[3]) if len(args) >= 4 else String("mossy_forest_litter")
        var mode_s = String("height")
        var factor = Float32(0.45)
        var contrast = Float32(0.14)
        var size = 128
        var out_dir = String("")
        var i = 4
        while i + 1 < len(args):
            var k = String(args[i])
            var v = String(args[i + 1])
            if k == "--mode":
                mode_s = v
            elif k == "--factor":
                factor = _parse_f32(v, 0.45)
            elif k == "--contrast":
                contrast = _parse_f32(v, 0.14)
            elif k == "--size":
                size = _parse_int(v, 128)
            elif k == "--out":
                out_dir = v
            i += 2

        var pa = synthesize_atlas_material(mat_a, size, 101)
        var pb = synthesize_atlas_material(mat_b, size, 211)
        var mode = parse_blend_mode(mode_s)
        var bres = blend_pbr_materials(pa, pb, mode, factor, contrast)
        var vrep = verify_pbr_set(bres.pbr)
        var files_written = 0
        if out_dir.byte_length() > 0:
            var ex = export_pbr_bundle(bres.pbr, out_dir)
            files_written = ex[1]
        print(
            '{"ok":' + ("true" if vrep.passed else "false")
            + ',"material_id":' + json_quote(bres.pbr.material_id)
            + ',"mode":' + json_quote(blend_mode_name(mode))
            + ',"mean_weight_b":' + String(Float64(bres.mean_weight_b))
            + ',"files_written":' + String(files_written)
            + ',"verify":' + _verify_json(vrep) + "}"
        )
        return

    if cmd == "export-llms":
        var out_path = String("")
        var i = 2
        while i + 1 < len(args):
            if String(args[i]) == "--out":
                out_path = String(args[i + 1])
                i += 2
            else:
                i += 1
        var txt = export_pbr_atlas_llms_txt()
        if out_path.byte_length() > 0:
            var wrote = _write_text(out_path, txt)
            print('{"ok":' + ("true" if wrote else "false") + ',"path":' + json_quote(out_path) + ',"bytes":' + String(txt.byte_length()) + "}")
        else:
            print(txt)
        return

    print('{"ok":false,"error":"unknown subcommand","subcommand":' + json_quote(cmd) + "}")
