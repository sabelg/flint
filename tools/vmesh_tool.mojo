"""Flint v5 Pure-Mojo Virtual-Mesh DAG, 3D-Hilbert `.flvm` Packer & Streaming Cut CLI (`tools/vmesh_tool.mojo`).

Subcommands:
  build <glb_or_preset> [--out FILE.flvm] [--max-tris 64] [--group-size 8] [--max-lods 6]
  inspect <file.flvm>
  cut <file.flvm> [--dist 2.0] [--fov 60] [--viewport-h 1080] [--budget-kb 64] [--error-px 1.0]
"""
from std.collections import List
from std.ffi import external_call
from std.math import max, sqrt
from std.sys import argv

from flint.assets.glb_native import load_native_glb
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.assets.virtual_mesh_dag import (
    build_virtual_mesh_dag,
    validate_virtual_mesh_dag,
)
from flint.assets.virtual_mesh_pack import (
    decode_flvm_cluster_range,
    pack_flvm,
    parse_flvm_toc,
)
from flint.core.math import Vec3
from flint.platform.os import make_dirs, parent_directory, read_bytes, write_file_durable
from flint.procedural.brep import brep_to_mesh, cad_preset_by_name
from flint.procedural.shapes import icosahedron, merge, sphere, torus, torus_knot
from flint.render.virtual_mesh_stream import (
    VirtualCamera,
    VirtualMeshArena,
    evaluate_virtual_mesh_cut,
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


def _load_source_mesh(src: String) -> Tuple[Bool, NativeMesh, String]:
    if src == "sphere":
        return (True, sphere(Float32(1.0), 28, True), "preset:sphere")
    if src == "icosahedron":
        return (True, icosahedron(Float32(1.0), 3, True), "preset:icosahedron")
    if src == "torus":
        return (True, torus(Float32(1.0), Float32(0.35), 32, 16, True), "preset:torus")
    if src == "torus_knot":
        return (True, torus_knot(2, 3, Float32(1.0), Float32(0.25), 64, 12, True), "preset:torus_knot")
    if src.endswith(".glb") or src.endswith(".GLB"):
        var model = load_native_glb(src)
        if len(model.meshes) == 0:
            return (False, NativeMesh(), "failed to load glb: " + src)
        if len(model.meshes) == 1:
            return (True, model.meshes[0].copy(), "glb:" + src)
        return (True, merge(model.meshes), "glb:" + src)
    # Try CAD B-Rep preset fallback
    var solid = cad_preset_by_name(src)
    var mesh = brep_to_mesh(solid)
    if len(mesh.indices) == 0:
        return (False, NativeMesh(), "unknown preset or empty mesh: " + src)
    return (True, mesh^, "cad:" + solid.name)


def _cmd_build(args: List[String]):
    if len(args) < 3:
        _fail("usage: vmesh build <glb_or_preset> [--out FILE.flvm] [--max-tris 64] [--group-size 8] [--max-lods 6]")
    var src = args[2]
    var out_path = _parse_str_opt(args, "--out", "")
    var max_tris = max(8, _parse_int_opt(args, "--max-tris", 64))
    var group_size = max(2, _parse_int_opt(args, "--group-size", 8))
    var max_lods = max(1, _parse_int_opt(args, "--max-lods", 6))

    var loaded = _load_source_mesh(src)
    if not loaded[0]:
        _fail(loaded[2])

    var dag = build_virtual_mesh_dag(loaded[1], max_tris, group_size, max_lods)
    var val = validate_virtual_mesh_dag(dag)
    var flvm = pack_flvm(dag)

    var wrote = False
    if out_path.byte_length() > 0:
        var pdir = parent_directory(out_path)
        if pdir.byte_length() > 0:
            _ = make_dirs(pdir)
        wrote = write_file_durable(out_path, flvm)
        if not wrote:
            _fail("failed to write .flvm output: " + out_path)

    var raw_verts = 0
    var raw_tris = 0
    for i in range(len(dag.clusters)):
        raw_verts += dag.clusters[i].vertex_count()
        raw_tris += dag.clusters[i].triangle_count()
    var raw_est = max(1, raw_verts * 24 + raw_tris * 12)
    var comp_ratio = Float64(raw_est) / Float64(max(1, len(flvm)))

    print(
        '{"ok":' + ("true" if val[0] else "false")
        + ',"source":' + json_quote(loaded[2])
        + ',"clusters":' + String(len(dag.clusters))
        + ',"groups":' + String(len(dag.groups))
        + ',"max_lod":' + String(dag.max_lod)
        + ',"root_clusters":' + String(len(dag.root_cluster_ids))
        + ',"lod0_tris":' + String(dag.total_lod0_tris)
        + ',"flvm_bytes":' + String(len(flvm))
        + ',"raw_est_bytes":' + String(raw_est)
        + ',"compression_ratio":' + String(comp_ratio)
        + ',"valid":' + ("true" if val[0] else "false")
        + ',"validation_msg":' + json_quote(val[1])
        + ',"wrote_flvm":' + ("true" if wrote else "false")
        + ',"out_path":' + json_quote(out_path) + "}"
    )
    if not val[0]:
        external_call["exit", NoneType](Int32(1))


def _cmd_inspect(args: List[String]):
    if len(args) < 3:
        _fail("usage: vmesh inspect <file.flvm>")
    var path = args[2]
    var data = read_bytes(path)
    if len(data) == 0:
        _fail("failed to read .flvm file: " + path)
    var parsed = parse_flvm_toc(data)
    if not parsed[0]:
        _fail("invalid .flvm archive: " + path)
    ref toc = parsed[1]
    var roots = 0
    var total_pages = 0
    for i in range(len(toc.entries)):
        if toc.entries[i].parent_error >= Float32(1.0e20):
            roots += 1
        total_pages += toc.entries[i].page_count

    print(
        '{"ok":true,"file":' + json_quote(path)
        + ',"version":' + String(toc.version)
        + ',"page_size":' + String(toc.page_size)
        + ',"clusters":' + String(len(toc.entries))
        + ',"max_lod":' + String(toc.max_lod)
        + ',"total_lod0_tris":' + String(toc.total_lod0_tris)
        + ',"payload_offset":' + String(toc.payload_offset)
        + ',"total_bytes":' + String(toc.total_bytes)
        + ',"root_clusters":' + String(roots)
        + ',"total_4kb_pages":' + String(total_pages)
        + ',"bounds_min":[' + String(Float64(toc.bounds_min.x)) + "," + String(Float64(toc.bounds_min.y)) + "," + String(Float64(toc.bounds_min.z)) + "]"
        + ',"bounds_max":[' + String(Float64(toc.bounds_max.x)) + "," + String(Float64(toc.bounds_max.y)) + "," + String(Float64(toc.bounds_max.z)) + "]}"
    )


def _cmd_cut(args: List[String]):
    if len(args) < 3:
        _fail("usage: vmesh cut <file.flvm> [--dist 2.0] [--fov 60] [--viewport-h 1080] [--budget-kb 64] [--error-px 1.0]")
    var path = args[2]
    var dist = max(Float32(0.05), _parse_f32_opt(args, "--dist", Float32(2.0)))
    var fov = max(Float32(10.0), _parse_f32_opt(args, "--fov", Float32(60.0)))
    var vh = max(64, _parse_int_opt(args, "--viewport-h", 1080))
    var budget_kb = max(4, _parse_int_opt(args, "--budget-kb", 64))
    var err_px = max(Float32(0.1), _parse_f32_opt(args, "--error-px", Float32(1.0)))

    var data = read_bytes(path)
    if len(data) == 0:
        _fail("failed to read .flvm file: " + path)
    var parsed = parse_flvm_toc(data)
    if not parsed[0]:
        _fail("invalid .flvm archive: " + path)
    ref toc = parsed[1]

    var center = (toc.bounds_min + toc.bounds_max) * Float32(0.5)
    var half = (toc.bounds_max - toc.bounds_min) * Float32(0.5)
    var rad = sqrt(half.x * half.x + half.y * half.y + half.z * half.z)
    var cam = VirtualCamera.perspective(center + Vec3(0.0, 0.0, rad + dist), fov, vh, err_px)

    var arena = VirtualMeshArena(len(toc.entries), budget_kb)
    arena.pin_roots(toc)

    # Frame 1: Cold cache (only pinned roots resident -> ghost-bypass + coalesced range requests)
    var cut1 = evaluate_virtual_mesh_cut(toc, arena, cam, 1)

    # Simulate streaming requested byte ranges from static storage & decoding payloads
    var decoded_ok = 0
    var streamed_bytes = 0
    for ri in range(len(cut1.range_requests)):
        ref req = cut1.range_requests[ri]
        streamed_bytes += req.end_byte - req.start_byte
        for ti in range(len(req.toc_indices)):
            var idx = req.toc_indices[ti]
            ref ent = toc.entries[idx]
            var dec = decode_flvm_cluster_range(data, ent)
            if dec[0]:
                decoded_ok += 1
                _ = arena.insert(idx, ent.page_count, ent.byte_length, 2, pin_forever=False)

    # Frame 2: Warm cache after streaming ranges
    var cut2 = evaluate_virtual_mesh_cut(toc, arena, cam, 2)

    print(
        '{"ok":true,"file":' + json_quote(path)
        + ',"budget_kb":' + String(budget_kb)
        + ',"arena_max_pages":' + String(arena.max_pages)
        + ',"arena_used_pages":' + String(arena.used_pages)
        + ',"arena_evictions":' + String(arena.total_evictions)
        + ',"frame1_ideal_clusters":' + String(cut1.ideal_cluster_count)
        + ',"frame1_draws":' + String(len(cut1.draw_toc_indices))
        + ',"frame1_draw_tris":' + String(cut1.draw_triangle_count)
        + ',"frame1_ghosts":' + String(cut1.ghost_fallback_count)
        + ',"frame1_missing":' + String(len(cut1.missing_toc_indices))
        + ',"frame1_range_requests":' + String(len(cut1.range_requests))
        + ',"streamed_range_bytes":' + String(streamed_bytes)
        + ',"decoded_clusters":' + String(decoded_ok)
        + ',"frame2_draws":' + String(len(cut2.draw_toc_indices))
        + ',"frame2_draw_tris":' + String(cut2.draw_triangle_count)
        + ',"frame2_ghosts":' + String(cut2.ghost_fallback_count) + "}"
    )


def main():
    var raw = argv()
    var args = List[String](capacity=len(raw))
    for i in range(len(raw)):
        args.append(String(raw[i]))
    if len(args) < 2:
        _fail("usage: vmesh <build|inspect|cut> ...")
    var cmd = args[1]
    if cmd == "build":
        _cmd_build(args)
    elif cmd == "inspect":
        _cmd_inspect(args)
    elif cmd == "cut":
        _cmd_cut(args)
    else:
        _fail("unknown subcommand: " + cmd)
