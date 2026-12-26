"""Flint v5 Pure-Mojo Hemi-Octahedral Impostor, Fluvial Erosion & 8-Biome Forest CLI (`tools/impostor_tool.mojo`).

Subcommands:
  bake <preset_or_glb> [--grid 4] [--res 32] [--albedo-png FILE] [--normal-png FILE] [--depth-png FILE]
  eval <preset_or_glb> [--grid 4] [--res 32]                    Bake & run parallax ray-march + stochastic LOD check
  erode [--grid 64] [--iters 48] [--png FILE] [--glb FILE]      Run Braun-Willett tectonic uplift + stream-power erosion
  grow-forest <biome> [--grid 48] [--max-plants 800]            Grow forest via multi-generation seed dispersal & succession
  export-glsl [--out FILE]                                      Export Vulkan VK_KHR_ray_tracing_pipeline .rint GLSL snippet
"""
from std.collections import List
from std.ffi import external_call
from std.math import max, min
from std.sys import argv

from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import encode_native_glb
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Vec3
from flint.platform.os import make_dirs, parent_directory, write_file_durable
from flint.procedural.brep import brep_to_mesh, cad_preset_by_name
from flint.procedural.fluvial_erosion import (
    ErosionConfig,
    eroded_terrain_to_mesh,
    export_erosion_heightmap_png,
    simulate_fluvial_erosion,
)
from flint.procedural.forest_succession import (
    biome_preset_names,
    classify_forest_lods,
    simulate_forest_succession,
)
from flint.procedural.shapes import cone, icosahedron, merge, sphere, torus
from flint.render.octa_impostor import (
    bake_octa_impostor_atlas,
    export_impostor_atlas_pngs,
    raymarch_octa_impostor,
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


def _parse_str_opt(args: List[String], flag: String, default_val: String) -> String:
    for i in range(len(args) - 1):
        if args[i] == flag:
            return args[i + 1]
    return default_val


def _write_bytes_out(path: String, mut data: List[UInt8]) -> Bool:
    var pdir = parent_directory(path)
    if pdir.byte_length() > 0:
        _ = make_dirs(pdir)
    return write_file_durable(path, data)


def _load_mesh(src: String) -> Tuple[Bool, NativeMesh, String]:
    if src == "tree" or src == "pine":
        var parts = List[NativeMesh]()
        parts.append(cone(Float32(0.85), Float32(1.8), 16, True))
        return (True, merge(parts), "preset:pine")
    if src == "sphere":
        return (True, sphere(Float32(1.0), 20, True), "preset:sphere")
    if src == "icosahedron":
        return (True, icosahedron(Float32(1.0), 2, True), "preset:icosahedron")
    if src == "torus":
        return (True, torus(Float32(1.0), Float32(0.35), 24, 12, True), "preset:torus")
    if src.endswith(".glb") or src.endswith(".GLB"):
        var mdl = load_native_glb(src)
        if len(mdl.meshes) == 0:
            return (False, NativeMesh(), "failed to load glb: " + src)
        return (True, mdl.meshes[0].copy() if len(mdl.meshes) == 1 else merge(mdl.meshes), "glb:" + src)
    var solid = cad_preset_by_name(src)
    var m = brep_to_mesh(solid)
    if len(m.indices) == 0:
        return (False, NativeMesh(), "unknown preset or empty mesh: " + src)
    return (True, m^, "cad:" + solid.name)


def _cmd_bake(args: List[String]):
    var src = args[2] if len(args) >= 3 else String("tree")
    var grid = max(2, min(16, _parse_int_opt(args, "--grid", 4)))
    var res = max(8, min(128, _parse_int_opt(args, "--res", 32)))
    var alb_out = _parse_str_opt(args, "--albedo-png", "")
    var nrm_out = _parse_str_opt(args, "--normal-png", "")
    var dep_out = _parse_str_opt(args, "--depth-png", "")

    var loaded = _load_mesh(src)
    if not loaded[0]:
        _fail(loaded[2])

    var atlas = bake_octa_impostor_atlas(loaded[1], grid, res, src)
    var pngs = export_impostor_atlas_pngs(atlas)
    var p_alb = pngs[0].copy()
    var p_nrm = pngs[1].copy()
    var p_dep = pngs[2].copy()

    var w_alb = _write_bytes_out(alb_out, p_alb) if alb_out.byte_length() > 0 else False
    var w_nrm = _write_bytes_out(nrm_out, p_nrm) if nrm_out.byte_length() > 0 else False
    var w_dep = _write_bytes_out(dep_out, p_dep) if dep_out.byte_length() > 0 else False

    print(
        '{"ok":true,"source":' + json_quote(loaded[2])
        + ',"grid_n":' + String(atlas.grid_n)
        + ',"cell_res":' + String(atlas.cell_res)
        + ',"atlas_dim":' + String(atlas.atlas_dim)
        + ',"covered_texels":' + String(atlas.covered_texels)
        + ',"radius":' + String(Float64(atlas.radius))
        + ',"wrote_albedo":' + ("true" if w_alb else "false")
        + ',"wrote_normal":' + ("true" if w_nrm else "false")
        + ',"wrote_depth":' + ("true" if w_dep else "false") + "}"
    )


def _cmd_eval(args: List[String]):
    var src = args[2] if len(args) >= 3 else String("sphere")
    var grid = max(2, min(16, _parse_int_opt(args, "--grid", 4)))
    var res = max(8, min(128, _parse_int_opt(args, "--res", 32)))
    var loaded = _load_mesh(src)
    if not loaded[0]:
        _fail(loaded[2])
    var atlas = bake_octa_impostor_atlas(loaded[1], grid, res, src)

    # Probe 3 rays from upper hemisphere towards object center
    var origins = List[Vec3]()
    origins.append(atlas.center + Vec3(0.0, 2.5, 2.5))
    origins.append(atlas.center + Vec3(2.5, 2.0, -1.5))
    origins.append(atlas.center + Vec3(0.0, 3.5, 0.2))
    var hits = 0
    var mean_ao = Float32(0.0)
    for i in range(len(origins)):
        var rd = atlas.center - origins[i]
        var h = raymarch_octa_impostor(atlas, origins[i], rd)
        if h.hit:
            hits += 1
            mean_ao += h.ao
    if hits > 0:
        mean_ao /= Float32(hits)
    print(
        '{"ok":' + ("true" if hits == len(origins) else "false")
        + ',"source":' + json_quote(loaded[2])
        + ',"probe_rays":' + String(len(origins))
        + ',"parallax_hits":' + String(hits)
        + ',"mean_ao":' + String(Float64(mean_ao)) + "}"
    )


def _cmd_erode(args: List[String]):
    var gn = max(16, min(256, _parse_int_opt(args, "--grid", 48)))
    var iters = max(4, min(200, _parse_int_opt(args, "--iters", 32)))
    var png_out = _parse_str_opt(args, "--png", "")
    var glb_out = _parse_str_opt(args, "--glb", "")

    var cfg = ErosionConfig.default_cfg(gn)
    cfg.iters = iters
    var terr = simulate_fluvial_erosion(cfg)

    var w_png = False
    if png_out.byte_length() > 0:
        var png = export_erosion_heightmap_png(terr)
        w_png = _write_bytes_out(png_out, png)

    var w_glb = False
    if glb_out.byte_length() > 0:
        var mdl = NativeModel()
        mdl.meshes.append(eroded_terrain_to_mesh(terr))
        var glb = encode_native_glb(mdl)
        w_glb = _write_bytes_out(glb_out, glb)

    print(
        '{"ok":true,"grid_n":' + String(terr.grid_n)
        + ',"max_elevation_m":' + String(Float64(terr.max_elevation_m))
        + ',"river_cells":' + String(terr.river_cell_count)
        + ',"river_polylines":' + String(len(terr.rivers))
        + ',"wrote_png":' + ("true" if w_png else "false")
        + ',"wrote_glb":' + ("true" if w_glb else "false") + "}"
    )


def _cmd_grow_forest(args: List[String]):
    var biome = args[2] if len(args) >= 3 else String("temperate")
    var valid_b = False
    var bnames = biome_preset_names()
    for i in range(len(bnames)):
        if bnames[i] == biome:
            valid_b = True
            break
    if not valid_b:
        _fail("unknown biome: " + biome)

    var gn = max(16, min(128, _parse_int_opt(args, "--grid", 48)))
    var max_p = max(50, min(10000, _parse_int_opt(args, "--max-plants", 800)))
    var cfg = ErosionConfig.default_cfg(gn)
    cfg.iters = 24
    var terr = simulate_fluvial_erosion(cfg)
    var forest = simulate_forest_succession(terr, biome, 4, max_p, 42)
    var lods = classify_forest_lods(forest, Vec3(terr.world_size_m * Float32(0.5), Float32(150.0), terr.world_size_m * Float32(0.5)), Float32(300.0), Float32(500.0))

    print(
        '{"ok":true,"biome":' + json_quote(forest.biome_name)
        + ',"plants":' + String(len(forest.plants))
        + ',"climax":' + String(forest.role_climax_count)
        + ',"riparian":' + String(forest.role_riparian_count)
        + ',"pioneer":' + String(forest.role_pioneer_count)
        + ',"understory":' + String(forest.role_understory_count)
        + ',"canopy_cover_ratio":' + String(Float64(forest.canopy_cover_ratio))
        + ',"lod_mesh":' + String(lods[0])
        + ',"lod_dissolve":' + String(lods[1])
        + ',"lod_impostor":' + String(lods[2]) + "}"
    )


def _export_impostor_rint_glsl() -> String:
    """Exports a Vulkan `VK_KHR_ray_tracing_pipeline` parallax hemi-octahedral intersection shader."""
    return (
        "#version 460\n"
        "#extension GL_EXT_ray_tracing : require\n"
        "// Flint Engine v5 Hemi-Octahedral Parallax Impostor Intersection Shader (MIT)\n"
        "vec2 dirToHemiOct(vec3 d) {\n"
        "    d = normalize(vec3(d.x, max(0.0, d.y), d.z));\n"
        "    vec2 o = d.xz / max(1e-6, abs(d.x) + d.y + abs(d.z));\n"
        "    return clamp(vec2(0.5 * (o.x + o.y) + 0.5, 0.5 * (o.x - o.y) + 0.5), 0.0, 1.0);\n"
        "}\n"
        "vec3 hemiOctToDir(vec2 uv) {\n"
        "    float ox = (uv.x + uv.y) - 1.0;\n"
        "    float oz = uv.x - uv.y;\n"
        "    float oy = max(0.0, 1.0 - abs(ox) - abs(oz));\n"
        "    return normalize(vec3(ox, oy, oz));\n"
        "}\n"
        "// Coherent stochastic LOD dissolve (shared per-ray random u01 with mesh any-hit):\n"
        "bool acceptImpostorLod(float dist, float lodStart, float lodEnd, float u01) {\n"
        "    float t = clamp((dist - lodStart) / max(1e-4, lodEnd - lodStart), 0.0, 1.0);\n"
        "    return u01 < t;\n"
        "}\n"
    )


def _cmd_export_glsl(args: List[String]):
    var out_path = _parse_str_opt(args, "--out", "")
    var glsl = _export_impostor_rint_glsl()
    if out_path.byte_length() > 0:
        var b = glsl.as_bytes()
        var buf = List[UInt8](capacity=len(b))
        for i in range(len(b)):
            buf.append(b[i])
        var ok = _write_bytes_out(out_path, buf)
        print('{"ok":' + ("true" if ok else "false") + ',"bytes":' + String(glsl.byte_length()) + ',"out":' + json_quote(out_path) + "}")
    else:
        print(glsl)


def main():
    var raw = argv()
    var args = List[String](capacity=len(raw))
    for i in range(len(raw)):
        args.append(String(raw[i]))
    if len(args) < 2:
        _fail("usage: impostor <bake|eval|erode|grow-forest|export-glsl> ...")
    var cmd = args[1]
    if cmd == "bake":
        _cmd_bake(args)
    elif cmd == "eval":
        _cmd_eval(args)
    elif cmd == "erode":
        _cmd_erode(args)
    elif cmd == "grow-forest":
        _cmd_grow_forest(args)
    elif cmd == "export-glsl":
        _cmd_export_glsl(args)
    else:
        _fail("unknown subcommand: " + cmd)
