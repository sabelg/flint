"""Opaque-Box E2E Harness for R3: OGC 3D Tiles SSE Streaming, vmesh GPU Culling & ScalableRenderer.remove_mesh."""
from std.collections import List
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.city_gis import (
    TilesetTree,
    parse_3dtiles_tileset,
    select_3dtiles_sse,
)
from flint.assets.virtual_mesh_dag import build_virtual_mesh_dag
from flint.assets.virtual_mesh_pack import pack_flvm, parse_flvm_toc
from flint.core.math import Vec3
from flint.platform.os import read_bytes, write_bytes
from flint.procedural.shapes import sphere
from flint.render.image_diff import compare_pixels
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RenderWorld,
    ScalableRenderer,
)
from flint.render.virtual_mesh_stream import (
    VirtualCamera,
    VirtualMeshArena,
    VirtualMeshStreamer,
    evaluate_virtual_mesh_cut,
)
from flint.sketch import Stage3D
from flint.ui.draw_list import UiDrawList


def _parse_args() -> Tuple[String, String, String, String, String, String]:
    var tier = String("all")
    var flt = String("")
    var tmp_dir = String("/tmp")
    var tileset_nested = String("")
    var tileset_real = String("")
    var tileset_cycle = String("")
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--tier" and i + 1 < len(args):
            tier = String(args[i + 1])
            i += 2
            continue
        elif a == "--filter" and i + 1 < len(args):
            flt = String(args[i + 1])
            i += 2
            continue
        elif a == "--tmp" and i + 1 < len(args):
            tmp_dir = String(args[i + 1])
            i += 2
            continue
        elif a == "--tileset-nested" and i + 1 < len(args):
            tileset_nested = String(args[i + 1])
            i += 2
            continue
        elif a == "--tileset-real" and i + 1 < len(args):
            tileset_real = String(args[i + 1])
            i += 2
            continue
        elif a == "--tileset-cycle" and i + 1 < len(args):
            tileset_cycle = String(args[i + 1])
            i += 2
            continue
        i += 1
    return (tier^, flt^, tmp_dir^, tileset_nested^, tileset_real^, tileset_cycle^)


def _should_run(cid: String, flt: String) -> Bool:
    if flt.byte_length() == 0:
        return True
    return cid.find(flt).or_else(-1) >= 0


def _parent_dir(p: String) -> String:
    var idx = p.rfind("/").or_else(-1)
    if idx <= 0:
        return "."
    return String(p[byte=0:idx])


def _nonblack_frac(pixels: List[UInt32], w: Int, h: Int) -> Float64:
    var n = w * h
    if n <= 0 or len(pixels) < n:
        return 0.0
    var nb = 0
    for i in range(n):
        var p = pixels[i]
        if ((p >> 16) & 255) > 3 or ((p >> 8) & 255) > 3 or (p & 255) > 3:
            nb += 1
    return Float64(nb) / Float64(n)


def r3_t1_parse_3dtiles_hierarchy(tileset_path: String) raises:
    assert_true(tileset_path.byte_length() > 0, "missing --tileset-nested")
    var raw = read_bytes(tileset_path)
    assert_true(len(raw) > 20, "failed to read tileset.json")
    var txt = String(unsafe_from_utf8=raw)
    var tree = parse_3dtiles_tileset(txt, _parent_dir(tileset_path))
    assert_true(len(tree.nodes) >= 4, "expected root + children + nested child in TilesetTree")


def r3_t1_select_3dtiles_sse_near_vs_far(tileset_path: String) raises:
    var raw = read_bytes(tileset_path)
    var txt = String(unsafe_from_utf8=raw)
    var tree = parse_3dtiles_tileset(txt, _parent_dir(tileset_path))
    var sel_near = select_3dtiles_sse(tree, Vec3(0.0, 0.0, 15.0), Float32(60.0), 1080, Float32(16.0))
    var sel_far = select_3dtiles_sse(tree, Vec3(0.0, 0.0, 50000.0), Float32(60.0), 1080, Float32(16.0))
    assert_true(len(sel_near) >= 2, "near camera must refine root and select >= 2 tiles")
    assert_equal(len(sel_far), 1)
    assert_true(len(sel_near) > len(sel_far), "near camera must select strictly more/finer tiles than far")


def r3_t1_stage3d_add_3dtiles_dynamic_stream(tileset_real: String) raises:
    assert_true(tileset_real.byte_length() > 0, "missing --tileset-real")
    var empty_stage = Stage3D("R3 Empty Baseline", width=128, height=96, headless=True)
    empty_stage.set_camera(Vec3(-10.0, 95.0, 260.0), Vec3(-10.0, 48.0, 105.0))
    assert_true(empty_stage.step(Float32(1.0 / 60.0)))
    var px_empty = empty_stage.capture_pixels()
    assert_true(px_empty[0], "empty baseline capture_pixels failed")

    var stage = Stage3D("R3 3D Tiles Stream", width=128, height=96, headless=True)
    var tid = stage.add_3dtiles_tileset(tileset_real, Float32(16.0), 32)
    assert_true(tid >= 0, "add_3dtiles_tileset returned invalid handle")

    stage.set_camera(Vec3(-10.0, 95.0, 260.0), Vec3(-10.0, 48.0, 105.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var px_near = stage.capture_pixels()
    assert_true(px_near[0], "capture_pixels failed at near camera")
    assert_equal(len(px_near[1]), 128 * 96)
    assert_true(_nonblack_frac(px_near[1], px_near[2], px_near[3]) > 0.05, "near 3D Tiles render is blank")

    var diff_empty = compare_pixels(px_near[1], px_empty[1], px_near[2], px_near[3], tolerance=2)
    assert_true(diff_empty.mean_abs > 0.25, "3D Tiles near render did not differ from empty stage at identical pose")

    stage.set_camera(Vec3(0.0, 2000.0, 8000.0), Vec3(-10.0, 48.0, 105.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var px_far = stage.capture_pixels()
    assert_true(px_far[0], "capture_pixels failed at far camera")
    assert_equal(len(px_far[1]), 128 * 96)
    assert_true(_nonblack_frac(px_far[1], px_far[2], px_far[3]) > 0.05, "far 3D Tiles render is blank")

    var diff_nf = compare_pixels(px_near[1], px_far[1], px_near[2], px_near[3], tolerance=2)
    assert_true(diff_nf.mean_abs > 0.25, "3D Tiles near vs far render did not differ")


def r3_t1_virtual_cluster_uv_mat_flvm_stage3d(tmp_dir: String) raises:
    var mesh = sphere(Float32(1.5), 24, True)
    assert_true(len(mesh.texcoords) > 0, "expected UVs on sphere")
    var dag = build_virtual_mesh_dag(mesh, 32, 4, 5)
    assert_true(len(dag.clusters) > 0)
    assert_true(len(dag.clusters[0].texcoords) > 0, "VirtualCluster must preserve texcoords")
    assert_true(dag.clusters[0].material_id >= 0, "VirtualCluster must preserve material_id")

    var flvm = pack_flvm(dag)
    var parsed = parse_flvm_toc(flvm)
    assert_true(parsed[0])
    var streamer = VirtualMeshStreamer(parsed[1], 16 * 1024 * 1024)
    assert_true(streamer.last_draw_count() >= 0, "VirtualMeshStreamer.last_draw_count must be >= 0")

    var arena = VirtualMeshArena(len(parsed[1].entries), budget_kb=1024)
    arena.pin_roots(parsed[1])
    var cut = evaluate_virtual_mesh_cut(
        parsed[1],
        arena,
        VirtualCamera.perspective(Vec3(0.0, 0.5, 4.0), Float32(60.0), 96, Float32(2.0)),
        UInt64(1),
    )
    assert_true(len(cut.draw_toc_indices) > 0, "evaluate_virtual_mesh_cut produced no draw indices")
    assert_true(cut.draw_triangle_count > 0, "evaluate_virtual_mesh_cut produced 0 triangles")

    var flvm_path = tmp_dir + "/test_vmesh.flvm"
    assert_true(write_bytes(flvm_path, flvm), "failed to write test_vmesh.flvm")

    var empty_stage = Stage3D("R3 VMesh Empty", width=128, height=96, headless=True)
    empty_stage.set_camera(Vec3(0.0, 0.5, 4.0), Vec3(0.0, 0.0, 0.0))
    assert_true(empty_stage.step(Float32(1.0 / 60.0)))
    var px_empty = empty_stage.capture_pixels()
    assert_true(px_empty[0], "empty baseline capture_pixels failed for virtual mesh")

    var stage = Stage3D("R3 VirtualMesh", width=128, height=96, headless=True)
    var vid = stage.add_virtual_mesh(flvm_path, 16 * 1024 * 1024, Float32(2.0))
    assert_true(vid >= 0, "add_virtual_mesh returned invalid handle")
    stage.set_camera(Vec3(0.0, 0.5, 4.0), Vec3(0.0, 0.0, 0.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var px = stage.capture_pixels()
    assert_true(px[0], "capture_pixels failed with virtual mesh")
    assert_equal(len(px[1]), 128 * 96)
    assert_true(_nonblack_frac(px[1], px[2], px[3]) > 0.10, "virtual mesh render is blank")

    var diff_empty = compare_pixels(px[1], px_empty[1], px[2], px[3], tolerance=2)
    assert_true(diff_empty.mean_abs > 0.5, "virtual mesh render did not differ from empty stage")

    stage.set_camera(Vec3(0.0, 5.0, 60.0), Vec3(0.0, 0.0, 0.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var px_far = stage.capture_pixels()
    assert_true(px_far[0], "capture_pixels failed at far camera for virtual mesh")
    var diff_far = compare_pixels(px[1], px_far[1], px[2], px[3], tolerance=2)
    assert_true(diff_far.mean_abs > 0.25, "virtual mesh near vs far render did not differ")


def r3_t1_scalable_renderer_remove_mesh() raises:
    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=128, height=96)
    var rw = RenderWorld()
    var ui = UiDrawList()
    var mesh = sphere(Float32(1.0), 12, True)
    var mid = ren.register_mesh(mesh, 0, False)
    assert_true(mid >= 0, "register_mesh failed")
    assert_true(ren.render_world(rw, ui, capture_readback=True))
    assert_true(ren.remove_mesh(mid), "remove_mesh should succeed on valid mesh_id")
    assert_false(ren.remove_mesh(mid), "second remove_mesh on same mesh_id should return False")
    assert_true(ren.render_world(rw, ui, capture_readback=True))
    ren.shutdown()


def r3_t2_budget_eviction_max_resident_1(tileset_real: String, tmp_dir: String) raises:
    var mesh = sphere(Float32(1.2), 28, True)
    var flvm = pack_flvm(build_virtual_mesh_dag(mesh, 32, 4, 5))
    var flvm_path = tmp_dir + "/tiny_budget.flvm"
    assert_true(write_bytes(flvm_path, flvm))

    var parsed = parse_flvm_toc(flvm)
    assert_true(parsed[0])
    ref toc = parsed[1]
    var arena = VirtualMeshArena(len(toc.entries), budget_kb=8)
    arena.pin_roots(toc)
    var cut1 = evaluate_virtual_mesh_cut(
        toc, arena, VirtualCamera.perspective(Vec3(0.0, 1.0, 3.0), Float32(60.0), 72, Float32(1.5)), UInt64(1)
    )
    assert_true(len(cut1.draw_toc_indices) > 0, "budget cut1 produced no draw indices")
    assert_true(arena.used_pages <= arena.max_pages, "arena exceeded page budget at frame 1")
    var cut2 = evaluate_virtual_mesh_cut(
        toc, arena, VirtualCamera.perspective(Vec3(0.0, 50.0, 120.0), Float32(60.0), 72, Float32(1.5)), UInt64(2)
    )
    assert_true(len(cut2.draw_toc_indices) > 0, "budget cut2 produced no draw indices")
    assert_true(arena.used_pages <= arena.max_pages, "arena exceeded page budget at frame 2")

    var empty_stage = Stage3D("R3 Budget Empty", width=96, height=72, headless=True)
    empty_stage.set_camera(Vec3(-330.0, 75.0, 65.0), Vec3(-423.0, 45.5, -35.0))
    assert_true(empty_stage.step(Float32(1.0 / 60.0)))
    var px_empty = empty_stage.capture_pixels()
    assert_true(px_empty[0], "empty baseline capture_pixels failed in budget test")

    var stage = Stage3D("R3 Budget", width=96, height=72, headless=True)
    var tid = stage.add_3dtiles_tileset(tileset_real, Float32(8.0), 1)
    assert_true(tid >= 0)
    var vid = stage.add_virtual_mesh(flvm_path, 16 * 1024, Float32(1.5))
    assert_true(vid >= 0)

    stage.set_camera(Vec3(-330.0, 75.0, 65.0), Vec3(-423.0, 45.5, -35.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var st1 = stage.streaming_stats()
    assert_true(st1.resident_tile_count <= 1, "max_resident_tiles=1 cap exceeded at camera 1")
    assert_true(st1.resident_cluster_count > 0, "expected resident virtual mesh clusters at camera 1")
    assert_true(st1.bytes_resident > 0, "expected positive resident bytes at camera 1")
    var px1 = stage.capture_pixels()
    assert_true(px1[0], "capture_pixels failed at camera 1")
    assert_equal(len(px1[1]), 96 * 72)
    assert_true(_nonblack_frac(px1[1], px1[2], px1[3]) > 0.05, "camera 1 budget render is blank")

    var diff_empty = compare_pixels(px1[1], px_empty[1], px1[2], px1[3], tolerance=2)
    assert_true(diff_empty.mean_abs > 0.25, "budget render did not differ from empty stage at identical pose")

    stage.set_camera(Vec3(400.0, 50.0, -300.0), Vec3(0.0, 0.0, 0.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var st2 = stage.streaming_stats()
    assert_true(st2.resident_tile_count <= 1, "max_resident_tiles=1 cap exceeded at camera 2")
    stage.set_camera(Vec3(0.0, 5000.0, 5000.0), Vec3(-423.0, 45.5, -35.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var st3 = stage.streaming_stats()
    assert_true(st3.resident_tile_count <= 1, "max_resident_tiles=1 cap exceeded at camera 3")
    assert_true(st3.resident_cluster_count > 0, "expected resident virtual mesh clusters at camera 3")
    assert_true(st3.bytes_resident > 0, "expected positive resident bytes at camera 3")
    var px3 = stage.capture_pixels()
    assert_true(px3[0], "capture_pixels failed at camera 3")
    assert_equal(len(px3[1]), 96 * 72)
    assert_true(_nonblack_frac(px3[1], px3[2], px3[3]) > 0.05, "camera 3 budget render is blank")

    var diff_13 = compare_pixels(px1[1], px3[1], px1[2], px1[3], tolerance=2)
    assert_true(diff_13.mean_abs > 0.25, "budget sweep camera 1 vs camera 3 renders did not differ")


def r3_t2_sse_threshold_extremes(tileset_path: String) raises:
    var raw = read_bytes(tileset_path)
    var txt = String(unsafe_from_utf8=raw)
    var tree = parse_3dtiles_tileset(txt, _parent_dir(tileset_path))
    var cam = Vec3(0.0, 20.0, 250.0)
    var fine = select_3dtiles_sse(tree, cam, Float32(60.0), 1080, Float32(0.01))
    var coarse = select_3dtiles_sse(tree, cam, Float32(60.0), 1080, Float32(10000.0))
    assert_true(len(fine) >= 3, "0.01px threshold should refine root and nested children")
    assert_equal(len(coarse), 1)
    assert_true(len(fine) > len(coarse), "tighter SSE threshold must select strictly more tiles than 10000px")


def r3_t2_cyclic_and_missing_nested_tileset(tileset_cycle: String, tmp_dir: String) raises:
    assert_true(tileset_cycle.byte_length() > 0, "missing --tileset-cycle")
    var raw = read_bytes(tileset_cycle)
    var tree = parse_3dtiles_tileset(String(unsafe_from_utf8=raw), _parent_dir(tileset_cycle))
    # Must terminate without infinite recursion
    assert_true(len(tree.nodes) < 64)

    var missing_json = '{"asset":{"version":"1.0"},"root":{"geometricError":50.0,"boundingVolume":{"box":[0,0,0,10,0,0,0,10,0,0,0,10]},"children":[{"geometricError":10.0,"boundingVolume":{"box":[0,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"does_not_exist/tileset.json"}}]}}'
    var missing_tree = parse_3dtiles_tileset(missing_json, tmp_dir)
    assert_true(len(missing_tree.nodes) >= 1)


def r3_t2_malformed_json_and_missing_flvm(tmp_dir: String) raises:
    var bad_tree = parse_3dtiles_tileset("{not_valid_json", tmp_dir)
    assert_equal(len(bad_tree.nodes), 0)

    var stage = Stage3D("R3 Invalid", width=64, height=64, headless=True)
    var bad_ts = stage.add_3dtiles_tileset(tmp_dir + "/nonexistent_tileset.json")
    assert_equal(bad_ts, -1)
    var bad_vm = stage.add_virtual_mesh(tmp_dir + "/nonexistent_mesh.flvm")
    assert_equal(bad_vm, -1)


def r3_t2_remove_mesh_invalid_and_double() raises:
    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    assert_false(ren.remove_mesh(-1))
    assert_false(ren.remove_mesh(999999))
    var mesh = sphere(Float32(1.0), 8, True)
    var mid = ren.register_mesh(mesh, 0, False)
    assert_true(mid >= 0)
    assert_true(ren.remove_mesh(mid))
    assert_false(ren.remove_mesh(mid))
    ren.shutdown()


def main() raises:
    var args = _parse_args()
    var tier = args[0]
    var flt = args[1]
    var tmp_dir = args[2]
    var ts_nested = args[3]
    var ts_real = args[4]
    var ts_cycle = args[5]

    var passed = 0
    var failed = 0

    if tier == "1" or tier == "all":
        if _should_run("r3_t1_parse_3dtiles_hierarchy", flt):
            try:
                r3_t1_parse_3dtiles_hierarchy(ts_nested)
                print("[PASS] r3_t1_parse_3dtiles_hierarchy")
                passed += 1
            except e:
                print("[FAIL] r3_t1_parse_3dtiles_hierarchy: " + String(e))
                failed += 1
        if _should_run("r3_t1_select_3dtiles_sse_near_vs_far", flt):
            try:
                r3_t1_select_3dtiles_sse_near_vs_far(ts_nested)
                print("[PASS] r3_t1_select_3dtiles_sse_near_vs_far")
                passed += 1
            except e:
                print("[FAIL] r3_t1_select_3dtiles_sse_near_vs_far: " + String(e))
                failed += 1
        if _should_run("r3_t1_stage3d_add_3dtiles_dynamic_stream", flt):
            try:
                r3_t1_stage3d_add_3dtiles_dynamic_stream(ts_real)
                print("[PASS] r3_t1_stage3d_add_3dtiles_dynamic_stream")
                passed += 1
            except e:
                print("[FAIL] r3_t1_stage3d_add_3dtiles_dynamic_stream: " + String(e))
                failed += 1
        if _should_run("r3_t1_virtual_cluster_uv_mat_flvm_stage3d", flt):
            try:
                r3_t1_virtual_cluster_uv_mat_flvm_stage3d(tmp_dir)
                print("[PASS] r3_t1_virtual_cluster_uv_mat_flvm_stage3d")
                passed += 1
            except e:
                print("[FAIL] r3_t1_virtual_cluster_uv_mat_flvm_stage3d: " + String(e))
                failed += 1
        if _should_run("r3_t1_scalable_renderer_remove_mesh", flt):
            try:
                r3_t1_scalable_renderer_remove_mesh()
                print("[PASS] r3_t1_scalable_renderer_remove_mesh")
                passed += 1
            except e:
                print("[FAIL] r3_t1_scalable_renderer_remove_mesh: " + String(e))
                failed += 1

    if tier == "2" or tier == "all":
        if _should_run("r3_t2_budget_eviction_max_resident_1", flt):
            try:
                r3_t2_budget_eviction_max_resident_1(ts_real, tmp_dir)
                print("[PASS] r3_t2_budget_eviction_max_resident_1")
                passed += 1
            except e:
                print("[FAIL] r3_t2_budget_eviction_max_resident_1: " + String(e))
                failed += 1
        if _should_run("r3_t2_sse_threshold_extremes", flt):
            try:
                r3_t2_sse_threshold_extremes(ts_nested)
                print("[PASS] r3_t2_sse_threshold_extremes")
                passed += 1
            except e:
                print("[FAIL] r3_t2_sse_threshold_extremes: " + String(e))
                failed += 1
        if _should_run("r3_t2_cyclic_and_missing_nested_tileset", flt):
            try:
                r3_t2_cyclic_and_missing_nested_tileset(ts_cycle, tmp_dir)
                print("[PASS] r3_t2_cyclic_and_missing_nested_tileset")
                passed += 1
            except e:
                print("[FAIL] r3_t2_cyclic_and_missing_nested_tileset: " + String(e))
                failed += 1
        if _should_run("r3_t2_malformed_json_and_missing_flvm", flt):
            try:
                r3_t2_malformed_json_and_missing_flvm(tmp_dir)
                print("[PASS] r3_t2_malformed_json_and_missing_flvm")
                passed += 1
            except e:
                print("[FAIL] r3_t2_malformed_json_and_missing_flvm: " + String(e))
                failed += 1
        if _should_run("r3_t2_remove_mesh_invalid_and_double", flt):
            try:
                r3_t2_remove_mesh_invalid_and_double()
                print("[PASS] r3_t2_remove_mesh_invalid_and_double")
                passed += 1
            except e:
                print("[FAIL] r3_t2_remove_mesh_invalid_and_double: " + String(e))
                failed += 1

    print("[SUMMARY] " + String(passed) + "/" + String(passed + failed) + " passed")
    if failed > 0:
        raise Error("harness_r3_streaming failed")
