"""Flint v5 Milestone M4 (R3) Verification Suite: Live OGC 3D Tiles & `vmesh` Streaming in `Stage3D`."""
from std.collections import List
from std.ffi import external_call
from std.math import abs, cos, isfinite, sin
from std.testing import assert_equal, assert_false, assert_true

from flint.anim.pose import decompose_trs
from flint.assets.city_gis import (
    TILESET_BV_BOX,
    TILESET_BV_REGION,
    TILESET_BV_SPHERE,
    TILESET_REFINE_ADD,
    TILESET_REFINE_REPLACE,
    TilesetTree,
    load_3dtiles_tileset,
    pack_b3dm,
    parse_3dtiles_tileset,
    parse_b3dm_glb_payload_with_origin,
    resolve_3dtiles_uri,
    select_3dtiles_sse,
    select_3dtiles_sse_report,
)
from flint.assets.glb_writer import encode_native_glb
from flint.assets.model import NativeModel
from flint.assets.virtual_mesh_dag import (
    VIRTUAL_DAG_ROOT_ERR,
    VirtualCluster,
    VirtualMeshDag,
    build_virtual_mesh_dag,
)
from flint.assets.virtual_mesh_pack import (
    FLVM_VERSION,
    FlvmArchiveToc,
    FlvmClusterTocEntry,
    decode_flvm_cluster_range,
    decode_flvm_cluster_range_ex,
    decode_flvm_cluster_slice,
    pack_flvm,
    parse_flvm_toc,
    parse_flvm_toc_from_file,
    read_flvm_range,
)
from flint.camera.spline_sequencer import build_waterfront_flyover_path
from flint.core.math import Mat4, Vec3
from flint.platform.os import env_flag, make_dirs, read_bytes, real_path, remove_file, write_bytes
from flint.procedural.shapes import box, sphere
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_glass import AaaGlassParams
from flint.render.aaa_npr_cel import AaaCelParams
from flint.render.aaa_npr_vfx import AaaStylizedVfxParams
from flint.render.aaa_visbuffer import meshlet_cull_shader
from flint.render.image_diff import compare_pixels
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import MeshRendererComponent
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    RenderWorld,
    ScalableRenderer,
)
from flint.render.sketch_effects import ImageEffectInputs
from flint.render.shader_dsl import GpuVec3, ShaderDsl
from flint.render.spirv_validate import validate_spirv_module
from flint.render.stage_material import StageMaterial
from flint.render.virtual_mesh_stream import (
    VirtualCamera,
    VirtualMeshArena,
    VirtualMeshStreamer,
    evaluate_virtual_mesh_cut,
)
from flint.scene.transform_hierarchy import GlobalTransform
from flint.sketch.stage import Stage3D, StageStateResource
from flint.ui.draw_list import UiDrawList


comptime _DEG2RAD_F64: Float64 = 0.017453292519943295


def _pid_str() -> String:
    return String(Int(external_call["getpid", Int32]()))


def _write_text(path: String, text: String) -> Bool:
    var b = List[UInt8](text.as_bytes())
    return write_bytes(path, b)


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


def _ensure_tile_or_synth(real_tile_path: String, fallback_path: String, size_m: Float32) raises -> String:
    var raw = read_bytes(real_tile_path)
    if len(raw) > 0:
        var rp = real_path(real_tile_path)
        return rp[1] if rp[0] else real_tile_path
    var mdl = NativeModel()
    mdl.meshes.append(box(size_m, size_m, size_m))
    var glb = encode_native_glb(mdl)
    var b3dm = pack_b3dm(glb)
    assert_true(write_bytes(fallback_path, b3dm))
    return fallback_path


def _vignette_fx(mut dsl: ShaderDsl, inp: ImageEffectInputs) -> GpuVec3:
    var d = inp.uv - dsl.vec2_const(0.5, 0.5)
    var r2 = d.dot(d)
    var vig = dsl.f32(1.0) - r2 * dsl.f32(0.45)
    return inp.color * vig


def test_uri_resolution_and_tileset_hierarchy() raises:
    # URI resolution contract
    assert_equal(resolve_3dtiles_uri("/data/city", "/abs/tiles/a.b3dm"), "/abs/tiles/a.b3dm")
    assert_equal(resolve_3dtiles_uri("/data/city", "sub/../tiles/./a.b3dm?v=2"), "/data/city/tiles/a.b3dm")
    assert_equal(resolve_3dtiles_uri("/data/city", "../up/b.glb"), "/data/up/b.glb")
    assert_equal(resolve_3dtiles_uri("/data/city", "https://example.com/t.json?k=1"), "https://example.com/t.json?k=1")
    assert_equal(resolve_3dtiles_uri("", "file:///tmp/x/tile.b3dm#frag"), "/tmp/x/tile.b3dm")

    var tmp = "/tmp/flint_r3_test_hier_" + _pid_str()
    assert_true(make_dirs(tmp + "/sub"))

    # Nested sub-tileset + ADD/REPLACE inheritance + box transform + sphere
    var sub_json = (
        '{"asset":{"version":"1.0"},"geometricError":8.0,'
        '"root":{"geometricError":4.0,"refine":"ADD",'
        '"boundingVolume":{"sphere":[0.0,0.0,0.0,15.0]},'
        '"content":{"uri":"../leaf_sub.b3dm"}}}'
    )
    assert_true(_write_text(tmp + "/sub/tileset.json", sub_json))

    var root_json = (
        '{"asset":{"version":"1.0"},"geometricError":120.0,'
        '"root":{"geometricError":100.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0.0,0.0,0.0,100.0,0.0,0.0,0.0,100.0,0.0,0.0,0.0,100.0]},'
        '"content":{"uri":"root.b3dm"},'
        '"children":['
        '{"geometricError":12.0,"boundingVolume":{"sphere":[0.0,0.0,0.0,30.0]},'
        '"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, 10,0,0,1],"content":{"uri":"child0.b3dm"}},'
        '{"geometricError":8.0,"refine":"ADD","boundingVolume":{"box":[40.0,0.0,0.0,20.0,0,0, 0,20.0,0, 0,0,20.0]},'
        '"content":{"uri":"child1.b3dm"}},'
        '{"geometricError":16.0,"refine":"ADD","boundingVolume":{"box":[-30.0,0.0,0.0,15.0,0,0, 0,15.0,0, 0,0,15.0]},'
        '"content":{"uri":"sub/tileset.json"}}'
        ']}}'
    )
    var root_path = tmp + "/tileset.json"
    assert_true(_write_text(root_path, root_json))

    var tree = load_3dtiles_tileset(root_path)
    assert_true(tree.valid)
    assert_equal(len(tree.nodes), 5)
    assert_equal(tree.nodes[0].bv_kind, TILESET_BV_BOX)
    assert_equal(tree.nodes[1].bv_kind, TILESET_BV_SPHERE)
    assert_true(abs(tree.nodes[1].enu_center.x - Float32(10.0)) < Float32(1e-3))
    assert_equal(tree.nodes[1].refine, TILESET_REFINE_REPLACE)
    assert_equal(tree.nodes[2].refine, TILESET_REFINE_ADD)
    assert_true(tree.nodes[3].is_external_tileset)
    assert_equal(tree.nodes[4].resolved_uri, tmp + "/leaf_sub.b3dm")

    # Near vs far + degree/radian equivalence
    var sel_near_deg = select_3dtiles_sse(tree, Vec3(0.0, 0.0, 15.0), Float32(60.0), 1080, Float32(16.0))
    var sel_near_rad = select_3dtiles_sse(tree, Vec3(0.0, 0.0, 15.0), Float32(1.04719755), 1080, Float32(16.0))
    var sel_far = select_3dtiles_sse(tree, Vec3(0.0, 0.0, 50000.0), Float32(60.0), 1080, Float32(16.0))
    assert_equal(len(sel_near_deg), len(sel_near_rad))
    assert_true(len(sel_near_deg) >= 3)
    assert_equal(len(sel_far), 1)
    assert_equal(sel_far[0].node_id, 0)

    # Region ENU bounds match real nishi_data7.b3dm ENU geometry
    var nishi_path = "tests/fixtures/yokohama/b3dm/nishi_data7.b3dm"
    var nishi_raw = read_bytes(nishi_path)
    if len(nishi_raw) > 0:
        var w = 139.6294 * _DEG2RAD_F64
        var s = 35.45639 * _DEG2RAD_F64
        var e = 139.63425 * _DEG2RAD_F64
        var n = 35.46104 * _DEG2RAD_F64
        var reg_json = (
            '{"asset":{"version":"1.0"},"geometricError":50.0,"root":{"geometricError":20.0,'
            '"boundingVolume":{"region":['
            + String(w) + "," + String(s) + "," + String(e) + "," + String(n) + ",39.3,292.8]},"
            '"content":{"uri":"' + nishi_path + '"}}}'
        )
        var rtree = parse_3dtiles_tileset(reg_json, ".")
        assert_true(rtree.valid and rtree.has_geo_origin)
        assert_equal(rtree.nodes[0].bv_kind, TILESET_BV_REGION)
        var parsed_b3dm = parse_b3dm_glb_payload_with_origin(
            nishi_raw, rtree.origin_lat, rtree.origin_lon, rtree.origin_alt, nishi_path
        )
        assert_true(parsed_b3dm[0])
        ref rn = rtree.nodes[0]
        var mdl_b = parsed_b3dm[1].copy()
        var mb = mdl_b.mesh_bounds(0)
        assert_true(len(mb) >= 6)
        assert_true(rn.enu_aabb_min.x <= mb[3] and rn.enu_aabb_max.x >= mb[0])
        assert_true(rn.enu_aabb_min.y <= mb[4] and rn.enu_aabb_max.y >= mb[1])

    # Cycle guard + missing external tileset + malformed JSON
    var cyc_a = (
        '{"asset":{"version":"1.0"},"root":{"geometricError":50.0,'
        '"boundingVolume":{"box":[0,0,0,10,0,0,0,10,0,0,0,10]},'
        '"content":{"uri":"cyc_b.json"}}}'
    )
    var cyc_b = (
        '{"asset":{"version":"1.0"},"root":{"geometricError":25.0,'
        '"boundingVolume":{"box":[0,0,0,5,0,0,0,5,0,0,0,5]},'
        '"content":{"uri":"cyc_a.json"}}}'
    )
    assert_true(_write_text(tmp + "/cyc_a.json", cyc_a))
    assert_true(_write_text(tmp + "/cyc_b.json", cyc_b))
    var cyc_tree = load_3dtiles_tileset(tmp + "/cyc_a.json")
    assert_true(cyc_tree.valid and len(cyc_tree.nodes) >= 2 and len(cyc_tree.nodes) < 16)

    var miss_json = (
        '{"asset":{"version":"1.0"},"root":{"geometricError":50.0,'
        '"boundingVolume":{"box":[0,0,0,10,0,0,0,10,0,0,0,10]},'
        '"children":[{"geometricError":10.0,"boundingVolume":{"box":[0,0,0,5,0,0,0,5,0,0,0,5]},'
        '"content":{"uri":"missing_dir/tileset.json"}}]}}'
    )
    var miss_tree = parse_3dtiles_tileset(miss_json, tmp)
    assert_true(miss_tree.valid and len(miss_tree.nodes) == 2)

    var bad_tree = parse_3dtiles_tileset("{not_valid_json", tmp)
    assert_false(bad_tree.valid)
    assert_equal(len(bad_tree.nodes), 0)

    # Residency-aware ghost-bypass report
    var rmask = List[Bool](length=len(tree.nodes), fill=False)
    rmask[0] = True
    var rep = select_3dtiles_sse_report(tree, Vec3(0.0, 0.0, 15.0), Float32(60.0), 1080, Float32(16.0), rmask)
    assert_true(len(rep.to_load) >= 1)
    assert_equal(len(rep.to_evict), 0)

    _ = remove_file(tmp + "/sub/tileset.json")
    _ = remove_file(tmp + "/cyc_a.json")
    _ = remove_file(tmp + "/cyc_b.json")
    _ = remove_file(root_path)
    print("[PASS] test_uri_resolution_and_tileset_hierarchy")


def _settle_tile_reads(mut stage: Stage3D) raises:
    # Decode workers join each frame, but only two decoded tiles can commit per frame.
    for _ in range(32):
        assert_true(stage.step(Float32(1.0 / 60.0)))
        var pending = False
        for ts in stage._state().tilesets:
            ref io = ts.async_streamer
            if ts.dirty or len(io.ready_queue) or len(io.pending_node_ids):
                pending = True
                break
        if not pending:
            return
    raise Error("tile reads did not settle within 32 frames")


def test_lazy_load_and_3dtiles_stage3d_streaming() raises:
    var tmp = "/tmp/flint_r3_test_3dtiles_" + _pid_str()
    assert_true(make_dirs(tmp + "/b3dm"))

    var tile_root = _ensure_tile_or_synth("tests/fixtures/yokohama/b3dm/naka_data660.b3dm", tmp + "/b3dm/root.b3dm", Float32(12.0))
    var tile_child1 = _ensure_tile_or_synth("tests/fixtures/yokohama/b3dm/naka_data713.b3dm", tmp + "/b3dm/child1.b3dm", Float32(8.0))
    var tile_child2 = _ensure_tile_or_synth("tests/fixtures/yokohama/b3dm/naka_data498.b3dm", tmp + "/b3dm/child2.b3dm", Float32(6.0))

    # Region centered on naka_data713.b3dm ([139.63129..139.63242, 35.44896..35.4499, 38.8..49.0])
    var w = 139.63129 * _DEG2RAD_F64
    var s = 35.44896 * _DEG2RAD_F64
    var e = 139.63242 * _DEG2RAD_F64
    var n = 35.44990 * _DEG2RAD_F64
    var ts_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":120.0,"refine":"REPLACE",'
        '"boundingVolume":{"region":[' + String(w) + "," + String(s) + "," + String(e) + "," + String(n) + ",38.0,52.0]},"
        '"content":{"uri":"' + tile_root + '"},'
        '"children":['
        '{"geometricError":8.0,"refine":"REPLACE",'
        '"boundingVolume":{"region":[' + String(w) + "," + String(s) + "," + String(e) + "," + String(n) + ",38.0,52.0]},"
        '"content":{"uri":"' + tile_child1 + '"}},'
        '{"geometricError":8.0,"refine":"ADD",'
        '"boundingVolume":{"region":[' + String(w) + "," + String(s) + "," + String(e) + "," + String(n) + ",38.0,52.0]},"
        '"content":{"uri":"' + tile_child2 + '"}},'
        '{"geometricError":10.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[50000.0,0.0,0.0,10.0,0,0, 0,10.0,0, 0,0,10.0]},'
        '"children":[{"geometricError":1.0,"boundingVolume":{"box":[50000.0,0.0,0.0,5.0,0,0, 0,5.0,0, 0,0,5.0]},"content":{"uri":"b3dm/must_never_be_opened.b3dm"}}]'
        '}'
        ']}}'
    )
    var ts_path = tmp + "/tileset.json"
    assert_true(_write_text(ts_path, ts_json))

    var empty_stage = Stage3D("R3 Empty Baseline", width=128, height=96, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    empty_stage.set_camera(Vec3(0.0, 55.0, 85.0), Vec3(0.0, 43.0, 0.0))
    assert_true(empty_stage.step(Float32(1.0 / 60.0)))
    var px_empty = empty_stage.capture_pixels()
    assert_true(px_empty[0])

    var stage = Stage3D("R3 3DTiles Test", width=128, height=96, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var tid = stage.add_3dtiles_tileset(ts_path, sse_threshold_px=Float32(16.0), max_resident_tiles=32)
    assert_true(tid >= 0)

    # Strict lazy load check BEFORE step(): zero tiles or clusters loaded!
    var st0 = stage.streaming_stats()
    assert_equal(st0.tileset_count, 1)
    assert_equal(st0.resident_tile_count, 0)
    assert_equal(st0.total_tile_loads, 0)
    assert_equal(st0.resident_cluster_count, 0)
    assert_equal(st0.total_cluster_loads, 0)

    # Verify frame_all() works cleanly even before any tile payload loads
    stage.frame_all()

    # Step 1: Far camera -> only coarse root tile loads
    stage.set_camera(Vec3(0.0, 2000.0, 8000.0), Vec3(0.0, 43.0, 0.0))
    _settle_tile_reads(stage)
    var st_far = stage.streaming_stats()
    assert_equal(st_far.resident_tile_count, 1)
    assert_equal(st_far.total_tile_loads, 1)
    var uris_far = stage.resident_tile_uris(tid)
    assert_equal(len(uris_far), 1)
    assert_equal(uris_far[0], tile_root)

    # Step 2: Approach close -> refines root (REPLACE) into children (child1 + child2) and evicts root
    stage.set_camera(Vec3(0.0, 55.0, 85.0), Vec3(0.0, 43.0, 0.0))
    _settle_tile_reads(stage)
    var st_near = stage.streaming_stats()
    assert_equal(st_near.resident_tile_count, 2)
    assert_true(st_near.total_tile_loads >= 3)
    assert_true(st_near.total_tile_evictions >= 1)
    assert_true(st_near.bytes_resident > 0)

    var px_near = stage.capture_pixels()
    assert_true(px_near[0])
    assert_equal(len(px_near[1]), 128 * 96)
    assert_true(_nonblack_frac(px_near[1], px_near[2], px_near[3]) > 0.05)
    var diff_empty = compare_pixels(px_near[1], px_empty[1], px_near[2], px_near[3], tolerance=2)
    assert_true(diff_empty.mean_abs > 0.25)

    # Step 3: Retreat far -> evicts child tiles, loads root back
    stage.set_camera(Vec3(0.0, 2500.0, 9000.0), Vec3(0.0, 43.0, 0.0))
    _settle_tile_reads(stage)
    var st_retreat = stage.streaming_stats()
    assert_equal(st_retreat.resident_tile_count, 1)
    assert_true(st_retreat.total_tile_evictions >= 3)

    var px_far = stage.capture_pixels()
    assert_true(px_far[0])
    var diff_nf = compare_pixels(px_near[1], px_far[1], px_near[2], px_near[3], tolerance=2)
    assert_true(diff_nf.mean_abs > 0.25)

    # Test max_resident_tiles = 1 cap
    stage.clear()
    assert_equal(stage.streaming_stats().tileset_count, 0)
    var tid_cap = stage.add_3dtiles_tileset(ts_path, sse_threshold_px=Float32(16.0), max_resident_tiles=1)
    assert_true(tid_cap >= 0)
    stage.set_camera(Vec3(0.0, 45.0, 90.0), Vec3(0.0, 40.0, 0.0))
    _settle_tile_reads(stage)
    assert_equal(stage.streaming_stats().resident_tile_count, 1)

    _ = remove_file(ts_path)
    _ = remove_file(tmp + "/b3dm/root.b3dm")
    _ = remove_file(tmp + "/b3dm/child1.b3dm")
    _ = remove_file(tmp + "/b3dm/child2.b3dm")
    print("[PASS] test_lazy_load_and_3dtiles_stage3d_streaming")


def test_vmesh_uv_mat_streamer_remove_and_cull_shader() raises:
    var tmp = "/tmp/flint_r3_test_vmesh_" + _pid_str()
    assert_true(make_dirs(tmp))

    var mesh = sphere(Float32(1.5), 24, True)
    assert_true(len(mesh.texcoords) > 0)
    var dag = build_virtual_mesh_dag(mesh, 32, 4, 5, material_id=3)
    assert_true(len(dag.clusters) > 4)
    assert_true(len(dag.clusters[0].texcoords) > 0)
    assert_equal(dag.clusters[0].material_id, 3)

    var flvm = pack_flvm(dag)
    var parsed = parse_flvm_toc(flvm)
    assert_true(parsed[0])
    assert_equal(parsed[1].version, FLVM_VERSION)
    assert_equal(parsed[1].entries[0].material_id, 3)

    # Both 4-tuple legacy decoder and 5-tuple UV decoder must succeed
    var e0 = parsed[1].entries[0]
    var dec4 = decode_flvm_cluster_range(flvm, e0)
    assert_true(dec4[0])
    assert_true(len(dec4[1]) > 0 and len(dec4[3]) > 0)
    var dec5 = decode_flvm_cluster_range_ex(flvm, e0)
    assert_true(dec5[0])
    assert_equal(len(dec5[1]), len(dec4[1]))
    assert_equal(len(dec5[3]), (len(dec5[1]) // 3) * 2)

    # Slice decoder & TOC-only file reader via read_at
    var flvm_path = tmp + "/test_v2.flvm"
    assert_true(write_bytes(flvm_path, flvm))
    var toc_only = parse_flvm_toc_from_file(flvm_path)
    assert_true(toc_only[0])
    assert_equal(len(toc_only[1].entries), len(parsed[1].entries))
    var slice_only = List[UInt8](capacity=e0.byte_length)
    for bi in range(e0.byte_length):
        slice_only.append(flvm[e0.byte_offset + bi])
    var dec_s = decode_flvm_cluster_slice(slice_only, 0, e0)
    assert_true(dec_s[0])
    assert_equal(len(dec_s[3]), len(dec5[3]))

    # VirtualMeshStreamer + ScalableRenderer.remove_mesh + monotonic IDs
    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=128, height=96)
    var m0 = ren.register_mesh(sphere(Float32(1.0), 8, True), 0, False)
    var m1 = ren.register_mesh(sphere(Float32(1.0), 8, True), 0, False)
    assert_true(m0 >= 0 and m1 > m0)
    assert_true(ren.remove_mesh(m0))
    assert_false(ren.remove_mesh(m0))
    assert_false(ren.remove_mesh(-1))
    assert_false(ren.remove_mesh(999999))
    var m2 = ren.register_mesh(sphere(Float32(1.0), 8, True), 0, False)
    assert_true(m2 > m1)

    # Tight budget VirtualMeshStreamer test
    var streamer = VirtualMeshStreamer(toc_only[1], budget_bytes=16 * 1024)
    assert_equal(streamer.last_draw_count(), 0)
    var cam_near = VirtualCamera.perspective(Vec3(0.0, 0.5, 4.0), Float32(60.0), 96, Float32(1.5))
    var cut_n = streamer.update_from_file(flvm_path, cam_near, ren, 0)
    assert_true(len(cut_n.draw_toc_indices) > 0)
    assert_true(streamer.last_draw_count() > 0)
    assert_true(streamer.arena.used_pages <= streamer.arena.max_pages)
    assert_true(streamer.resident_gpu_bytes <= streamer.budget_bytes)

    var rw = RenderWorld()
    var ui = UiDrawList()
    streamer.emit_to_render_world(rw, UInt64(0xABCD), Mat4(), Mat4())
    assert_true(len(rw.instances) > 0)
    assert_true(ren.render_world(rw, ui, capture_readback=True))
    streamer.shutdown(ren)
    assert_equal(streamer.last_draw_count(), 0)
    ren.shutdown()

    # Stage3D lazy .flvm streaming + approach/retreat + budget eviction
    var stage = Stage3D("R3 VMesh Stage", width=128, height=96, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var vid = stage.add_virtual_mesh(flvm_path, budget_bytes=16 * 1024, error_threshold_px=Float32(1.5))
    assert_true(vid >= 0)
    assert_equal(stage.streaming_stats().resident_cluster_count, 0)
    assert_equal(stage.streaming_stats().total_cluster_loads, 0)

    stage.set_camera(Vec3(0.0, 0.5, 4.0), Vec3(0.0, 0.0, 0.0))
    assert_true(stage.step(Float32(1.0 / 60.0)))
    var st_v_near = stage.streaming_stats()
    assert_true(st_v_near.resident_cluster_count > 0)
    assert_true(st_v_near.bytes_resident <= 16 * 1024)
    assert_true(len(stage.resident_cluster_ids(vid)) > 0)
    assert_true(len(stage.streaming_loaded_mesh_ids()) > 0)
    var px_v = stage.capture_pixels()
    assert_true(px_v[0] and _nonblack_frac(px_v[1], px_v[2], px_v[3]) > 0.10)

    # Verify SPIR-V validity of updated per-meshlet meshlet_cull_shader
    var val = validate_spirv_module(meshlet_cull_shader())
    assert_true(val.valid, val.errors[0] if len(val.errors) > 0 else "invalid spirv")

    _ = remove_file(flvm_path)
    print("[PASS] test_vmesh_uv_mat_streamer_remove_and_cull_shader")


def test_r2_r4_coexistence_and_vulkan_streaming() raises:
    var tmp = "/tmp/flint_r3_test_coex_" + _pid_str()
    assert_true(make_dirs(tmp))
    var mesh = sphere(Float32(1.5), 24, True)
    var flvm_path = tmp + "/coex.flvm"
    var flvm_bytes = pack_flvm(build_virtual_mesh_dag(mesh, 32, 4, 5))
    assert_true(write_bytes(flvm_path, flvm_bytes))

    var tile_path = _ensure_tile_or_synth("tests/fixtures/yokohama/b3dm/naka_data660.b3dm", tmp + "/tile.b3dm", Float32(5.0))
    var ts_json = (
        '{"asset":{"version":"1.0"},"geometricError":100.0,'
        '"root":{"geometricError":40.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,20,0,0, 0,20,0, 0,0,20]},'
        '"content":{"uri":"' + tile_path + '"}}}'
    )
    var ts_path = tmp + "/tileset.json"
    assert_true(_write_text(ts_path, ts_json))

    # Tier 0 coexistence with R2 clouds + R4 spline + R4 image effect
    var stage = Stage3D("R3 Coexist", width=96, height=72, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    assert_true(stage.set_clouds(Float32(0.45)))
    assert_true(stage.add_image_effect(_vignette_fx, "r3_vig"))
    var spline = build_waterfront_flyover_path()
    assert_true(stage.set_camera_spline(spline, duration_s=Float32(4.0), loop=True))
    assert_true(stage.add_3dtiles_tileset(ts_path, Float32(16.0), 8) >= 0)
    assert_true(stage.add_virtual_mesh(flvm_path, 4 * 1024 * 1024, Float32(2.0)) >= 0)
    assert_true(stage.step(Float32(0.5)))
    assert_true(stage.step(Float32(0.5)))
    var px = stage.capture_pixels()
    assert_true(px[0] and len(px[1]) == 96 * 72)

    # Headless Vulkan parity (when GPU / Vulkan ICD is available)
    var vk_stage = Stage3D("R3 Vulkan Stream", width=128, height=96, headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(vk_stage.uses_vulkan(), "FLINT_REQUIRE_GPU set but Vulkan inactive")
    if vk_stage.uses_vulkan():
        var v_tid = vk_stage.add_3dtiles_tileset(ts_path, Float32(16.0), 8)
        var v_vid = vk_stage.add_virtual_mesh(flvm_path, 4 * 1024 * 1024, Float32(2.0))
        assert_true(v_tid >= 0 and v_vid >= 0)
        assert_equal(vk_stage.streaming_stats().resident_tile_count, 0)
        vk_stage.set_camera(Vec3(0.0, 2.0, 6.0), Vec3(0.0, 0.0, 0.0))
        _settle_tile_reads(vk_stage)
        var px_vk1 = vk_stage.capture_pixels()
        assert_true(px_vk1[0] and _nonblack_frac(px_vk1[1], px_vk1[2], px_vk1[3]) > 0.05)

        vk_stage.set_camera(Vec3(0.0, 120.0, 400.0), Vec3(0.0, 0.0, 0.0))
        _settle_tile_reads(vk_stage)
        var px_vk2 = vk_stage.capture_pixels()
        assert_true(px_vk2[0])

        # Verify Vulkan remove_mesh + evict_bindless_texture_slot protection
        ref ren_vk = vk_stage.app.resources.get_ptr_mut[ScalableRenderer]().value()[]
        assert_false(ren_vk.evict_bindless_texture_slot(ren_vk.gpu_slot[0].fallback_white_slot))
        var rm_mid = ren_vk.register_mesh(sphere(Float32(0.5), 8, True), 0, False)
        assert_true(rm_mid >= 0)
        assert_true(ren_vk.remove_mesh(rm_mid))
        assert_false(ren_vk.remove_mesh(rm_mid))

    _ = remove_file(flvm_path)
    _ = remove_file(ts_path)
    _ = remove_file(tmp + "/tile.b3dm")
    print("[PASS] test_r2_r4_coexistence_and_vulkan_streaming")


def test_regression_fixes_m4_iter2() raises:
    var tmp = "/tmp/flint_r3_test_iter2_" + _pid_str()
    assert_true(make_dirs(tmp))

    # Minor URI scheme & file://localhost/ hardening
    assert_equal(resolve_3dtiles_uri("/data/city", "HTTP://example.com/a.b3dm"), "HTTP://example.com/a.b3dm")
    assert_equal(resolve_3dtiles_uri("/data/city", "HTTPS://example.com/t.json?v=1"), "HTTPS://example.com/t.json?v=1")
    assert_equal(resolve_3dtiles_uri("/data/city", "DATA:text/plain,abc"), "DATA:text/plain,abc")
    assert_equal(resolve_3dtiles_uri("/data/city", "file://localhost/tmp/x/tile.b3dm?q=1#f"), "/tmp/x/tile.b3dm")

    # Minor select_3dtiles_sse_report partial child residency under REPLACE parent
    var partial_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":100.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,50,0,0,0,50,0,0,0,50]},'
        '"content":{"uri":"p.b3dm"},'
        '"children":['
        '{"geometricError":5.0,"boundingVolume":{"box":[-10,0,0,10,0,0,0,10,0,0,0,10]},"content":{"uri":"c1.b3dm"}},'
        '{"geometricError":5.0,"boundingVolume":{"box":[10,0,0,10,0,0,0,10,0,0,0,10]},"content":{"uri":"c2.b3dm"}}'
        ']}}'
    )
    var ptree = parse_3dtiles_tileset(partial_json, tmp)
    assert_true(ptree.valid and len(ptree.nodes) == 3)
    var pmask = List[Bool](length=3, fill=False)
    pmask[0] = True
    pmask[1] = True  # c1 resident, c2 missing
    var prep = select_3dtiles_sse_report(ptree, Vec3(0.0, 0.0, 20.0), Float32(60.0), 1080, Float32(16.0), pmask)
    assert_equal(len(prep.to_evict), 0)
    assert_equal(len(prep.to_load), 1)
    assert_equal(prep.to_load[0], 2)

    # Bug 1a: .b3dm without RTC_CENTER / CESIUM_RTC must honor tileset.json node.transform_f64
    var mdl = NativeModel()
    mdl.meshes.append(box(Float32(4.0), Float32(4.0), Float32(4.0)))
    var glb_bytes = encode_native_glb(mdl)
    var b3dm_no_rtc = pack_b3dm(glb_bytes, '{"BATCH_LENGTH":0}')
    var glb_path = tmp + "/tile_box.glb"
    var b3dm_path = tmp + "/tile_box_nortc.b3dm"
    assert_true(write_bytes(glb_path, glb_bytes))
    assert_true(write_bytes(b3dm_path, b3dm_no_rtc))

    var ts_glb_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":40.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,2,0,0,0,2,0,0,0,2]},'
        '"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, 200,0,0,1],'
        '"content":{"uri":"tile_box.glb"}}}'
    )
    var ts_b3dm_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":40.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,2,0,0,0,2,0,0,0,2]},'
        '"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, 200,0,0,1],'
        '"content":{"uri":"tile_box_nortc.b3dm"}}}'
    )
    var ts_glb_path = tmp + "/ts_glb.json"
    var ts_b3dm_path = tmp + "/ts_b3dm.json"
    assert_true(_write_text(ts_glb_path, ts_glb_json))
    assert_true(_write_text(ts_b3dm_path, ts_b3dm_json))

    var st_glb = Stage3D("Bug1 GLB", width=96, height=72, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    st_glb.set_background(Vec3(0.0, 0.0, 0.0))
    _ = st_glb.add_3dtiles_tileset(ts_glb_path, Float32(16.0), 4)
    st_glb.set_camera(Vec3(200.0, 0.0, 10.0), Vec3(200.0, 0.0, 0.0))
    _settle_tile_reads(st_glb)
    var px_glb = st_glb.capture_pixels()
    assert_true(px_glb[0] and _nonblack_frac(px_glb[1], px_glb[2], px_glb[3]) > 0.10)

    var st_b3 = Stage3D("Bug1 B3DM noRTC", width=96, height=72, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    st_b3.set_background(Vec3(0.0, 0.0, 0.0))
    _ = st_b3.add_3dtiles_tileset(ts_b3dm_path, Float32(16.0), 4)
    st_b3.set_camera(Vec3(200.0, 0.0, 10.0), Vec3(200.0, 0.0, 0.0))
    _settle_tile_reads(st_b3)
    var px_b3 = st_b3.capture_pixels()
    assert_true(px_b3[0] and _nonblack_frac(px_b3[1], px_b3[2], px_b3[3]) > 0.10)
    var diff_b3_glb = compare_pixels(px_b3[1], px_glb[1], px_b3[2], px_b3[3], tolerance=2)
    assert_true(diff_b3_glb.mean_abs < 0.5)

    var found_b3_pos = False
    var b3_ents = st_b3.app.world.query_entities(
        st_b3.app.world.bit_for[MeshRendererComponent]() | st_b3.app.world.bit_for[GlobalTransform]()
    )
    for ei in range(len(b3_ents)):
        var gt_opt = st_b3.app.world.get_ptr[GlobalTransform](b3_ents[ei])
        if gt_opt:
            var pos = gt_opt.value()[].matrix.transform_point(Vec3(0.0, 0.0, 0.0))
            if abs(pos.x - Float32(200.0)) < Float32(0.1):
                found_b3_pos = True
    assert_true(found_b3_pos)

    # Bug 1b: ECEF .glb with mag > 1e6 and rotation preserves ECEF->ENU rotation (not Quat.identity())
    var lat = Float64(35.4549) * _DEG2RAD_F64
    var lon = Float64(139.6314) * _DEG2RAD_F64
    var sl = sin(lat); var cl = cos(lat)
    var so = sin(lon); var co = cos(lon)
    # East, North, Up in ECEF
    var ex = -so; var ey = co; var ez = 0.0
    var nx = -sl * co; var ny = -sl * so; var nz = cl
    var ux = cl * co; var uy = cl * so; var uz = sl
    # WGS84 ellipsoid surface at the same latitude/longitude as the test basis.
    # The camera is at ground level in the resulting local ENU frame.
    var px_ecef = Float64(-3962847.742582269)
    var py_ecef = Float64(3368904.711889082)
    var pz_ecef = Float64(3679093.151578624)
    # Rotate by +90 deg around ENU Up (Z in 3D Tiles Z-up): new_c0 = North, new_c1 = -East, new_c2 = Up
    var tf_rot = (
        String(nx) + "," + String(ny) + "," + String(nz) + ",0,"
        + String(-ex) + "," + String(-ey) + "," + String(-ez) + ",0,"
        + String(ux) + "," + String(uy) + "," + String(uz) + ",0,"
        + String(px_ecef) + "," + String(py_ecef) + "," + String(pz_ecef) + ",1"
    )
    var ts_ecef_rot_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":40.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,5,0,0,0,5,0,0,0,5]},'
        '"transform":[' + tf_rot + '],'
        '"content":{"uri":"tile_box.glb"}}}'
    )
    var ts_ecef_rot_path = tmp + "/ts_ecef_rot.json"
    assert_true(_write_text(ts_ecef_rot_path, ts_ecef_rot_json))
    var st_ecef = Stage3D("Bug1 ECEF Rot", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    _ = st_ecef.add_3dtiles_tileset(ts_ecef_rot_path, Float32(16.0), 4)
    st_ecef.set_camera(Vec3(0.0, 0.0, 20.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st_ecef)
    var found_rot = False
    var ecef_ents = st_ecef.app.world.query_entities(
        st_ecef.app.world.bit_for[MeshRendererComponent]() | st_ecef.app.world.bit_for[GlobalTransform]()
    )
    for ei in range(len(ecef_ents)):
        var gt_opt = st_ecef.app.world.get_ptr[GlobalTransform](ecef_ents[ei])
        if gt_opt:
            var trs = decompose_trs(gt_opt.value()[].matrix)
            var rotated_x = trs[1].rotate(Vec3(1.0, 0.0, 0.0))
            # +90 deg yaw around +Y Up maps +X (East) -> -Z (+North)
            if abs(rotated_x.z + Float32(1.0)) < Float32(0.05) and abs(rotated_x.x) < Float32(0.05):
                found_rot = True
    assert_true(found_rot)

    # Bug 2: Premature fallback-parent eviction at max_resident_tiles = 2 on missing child
    var ts_cap_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":100.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,20,0,0,0,20,0,0,0,20]},'
        '"content":{"uri":"tile_box.glb"},'
        '"children":['
        '{"geometricError":5.0,"boundingVolume":{"box":[-5,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"tile_box.glb"}},'
        '{"geometricError":5.0,"boundingVolume":{"box":[5,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"nonexistent_child.glb"}}'
        ']}}'
    )
    var ts_cap_path = tmp + "/ts_cap2.json"
    assert_true(_write_text(ts_cap_path, ts_cap_json))
    var st_cap = Stage3D("Bug2 Cap2", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    _ = st_cap.add_3dtiles_tileset(ts_cap_path, Float32(16.0), max_resident_tiles=2)
    st_cap.set_camera(Vec3(0.0, 0.0, 10000.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st_cap)
    assert_equal(st_cap.streaming_stats().resident_tile_count, 1)
    st_cap.set_camera(Vec3(0.0, 0.0, 10.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st_cap)
    assert_equal(st_cap.streaming_stats().resident_tile_count, 2)

    # Bug 3: VirtualMeshStreamer tight-budget (8192 bytes) stationary + spline stability & shutdown reuse
    var big_sphere = sphere(Float32(4.0), 40, True)
    var big_dag = build_virtual_mesh_dag(big_sphere, 32, 4, 6)
    var big_flvm = pack_flvm(big_dag)
    var big_flvm_path = tmp + "/big_sphere.flvm"
    assert_true(write_bytes(big_flvm_path, big_flvm))
    var big_toc = parse_flvm_toc(big_flvm)
    assert_true(big_toc[0])

    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=96, height=72)
    var streamer = VirtualMeshStreamer(big_toc[1], budget_bytes=8192)
    var vcam = VirtualCamera.perspective(Vec3(0.0, 0.0, 7.0), Float32(60.0), 96, Float32(1.0))
    _ = streamer.update_from_file(big_flvm_path, vcam, ren, 0)
    var base_loads = streamer.total_loads
    var base_evicts = streamer.total_evictions
    for _ in range(5):
        _ = streamer.update_from_file(big_flvm_path, vcam, ren, 0)
        assert_equal(streamer.total_loads, base_loads)
        assert_equal(streamer.total_evictions, base_evicts)
    # Also verify update_from_bytes fixed point & shutdown() reuse
    streamer.shutdown(ren)
    _ = streamer.update_from_bytes(big_flvm, vcam, ren, 0)
    assert_true(streamer.last_draw_count() > 0)
    var b_loads = streamer.total_loads
    var b_evicts = streamer.total_evictions
    for _ in range(3):
        _ = streamer.update_from_bytes(big_flvm, vcam, ren, 0)
        assert_equal(streamer.total_loads, b_loads)
        assert_equal(streamer.total_evictions, b_evicts)
    streamer.shutdown(ren)
    # Also check mid-tight budget (24KB) where some groups fit & others don't -> still reaches stationary fixed point
    var streamer_mid = VirtualMeshStreamer(big_toc[1], budget_bytes=24576)
    _ = streamer_mid.update_from_file(big_flvm_path, vcam, ren, 0)
    var mid_loads = streamer_mid.total_loads
    var mid_evicts = streamer_mid.total_evictions
    for _ in range(5):
        _ = streamer_mid.update_from_file(big_flvm_path, vcam, ren, 0)
        assert_equal(streamer_mid.total_loads, mid_loads)
        assert_equal(streamer_mid.total_evictions, mid_evicts)
    streamer_mid.shutdown(ren)
    ren.shutdown()

    # Stage3D spline + 8192B budget must not thrash every frame (Tier 0 + Vulkan)
    var st_sp = Stage3D("Bug3 Spline 8KB", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    assert_true(st_sp.set_camera_spline(build_waterfront_flyover_path(), Float32(60.0), True))
    assert_true(st_sp.add_virtual_mesh(big_flvm_path, budget_bytes=8192) >= 0)
    assert_true(st_sp.step(Float32(1.0 / 60.0)))
    assert_true(st_sp.step(Float32(1.0 / 60.0)))
    var sp_loads = st_sp.streaming_stats().total_cluster_loads
    var sp_evicts = st_sp.streaming_stats().total_cluster_evictions
    for _ in range(6):
        assert_true(st_sp.step(Float32(1.0 / 60.0)))
        assert_equal(st_sp.streaming_stats().total_cluster_loads, sp_loads)
        assert_equal(st_sp.streaming_stats().total_cluster_evictions, sp_evicts)

    var st_sp_vk = Stage3D("Bug3 Spline 8KB VK", width=96, height=72, headless=True)
    if st_sp_vk.uses_vulkan():
        assert_true(st_sp_vk.set_camera_spline(build_waterfront_flyover_path(), Float32(60.0), True))
        assert_true(st_sp_vk.add_virtual_mesh(big_flvm_path, budget_bytes=8192) >= 0)
        assert_true(st_sp_vk.step(Float32(1.0 / 60.0)))
        assert_true(st_sp_vk.step(Float32(1.0 / 60.0)))
        var vk_sp_loads = st_sp_vk.streaming_stats().total_cluster_loads
        var vk_sp_evicts = st_sp_vk.streaming_stats().total_cluster_evictions
        for _ in range(6):
            assert_true(st_sp_vk.step(Float32(1.0 / 60.0)))
            assert_equal(st_sp_vk.streaming_stats().total_cluster_loads, vk_sp_loads)
            assert_equal(st_sp_vk.streaming_stats().total_cluster_evictions, vk_sp_evicts)

    # Bug 4: Corrupted cluster_id = 0x7FFFFFFF in 168-byte .flvm must return False cleanly without OOM
    var bad_flvm = List[UInt8](length=168, fill=0)
    bad_flvm[0] = UInt8(70); bad_flvm[1] = UInt8(76); bad_flvm[2] = UInt8(86); bad_flvm[3] = UInt8(77)  # FLVM
    bad_flvm[4] = UInt8(2)   # version = 2
    bad_flvm[9] = UInt8(16)  # page_size = 4096
    bad_flvm[12] = UInt8(1)  # nc = 1
    bad_flvm[56] = UInt8(0xFF); bad_flvm[57] = UInt8(0xFF); bad_flvm[58] = UInt8(0xFF); bad_flvm[59] = UInt8(0x7F)
    var bad_parsed = parse_flvm_toc(bad_flvm)
    assert_false(bad_parsed[0])

    _ = remove_file(glb_path)
    _ = remove_file(b3dm_path)
    _ = remove_file(ts_glb_path)
    _ = remove_file(ts_b3dm_path)
    _ = remove_file(ts_ecef_rot_path)
    _ = remove_file(ts_cap_path)
    _ = remove_file(big_flvm_path)
    print("[PASS] test_regression_fixes_m4_iter2")


def _make_synth_cluster(
    id: Int,
    lod_level: Int,
    group_id: Int,
    parent_group_id: Int,
    self_error: Float32,
    parent_error: Float32,
    nv: Int,
    nt: Int,
) -> VirtualCluster:
    var c = VirtualCluster(id, lod_level, group_id, 0)
    c.parent_group_id = parent_group_id
    c.self_error = self_error
    c.parent_error = parent_error
    c.bounds_min = Vec3(-1.0, -1.0, -1.0)
    c.bounds_max = Vec3(1.0, 1.0, 1.0)
    c.bounds_center = Vec3(0.0, 0.0, 0.0)
    c.bounds_radius = Float32(1.0)
    c.parent_bounds_center = Vec3(0.0, 0.0, 0.0)
    c.parent_bounds_radius = Float32(1.0)
    c.positions = List[Float32](capacity=nv * 3)
    c.normals = List[Float32](capacity=nv * 3)
    for vi in range(nv):
        var t = Float32(vi) / Float32(max(1, nv - 1))
        c.positions.append(Float32(-1.0) + Float32(2.0) * t)
        c.positions.append(Float32(0.0))
        c.positions.append(Float32(0.0))
        c.normals.append(Float32(0.0))
        c.normals.append(Float32(1.0))
        c.normals.append(Float32(0.0))
    c.indices = List[Int](capacity=nt * 3)
    for ti in range(nt):
        c.indices.append(ti % nv)
        c.indices.append((ti + 1) % nv)
        c.indices.append((ti + 2) % nv)
    return c^


def test_regression_fixes_m4_iter3() raises:
    var tmp = "/tmp/flint_r3_test_iter3_" + _pid_str()
    assert_true(make_dirs(tmp))

    # 1. Ghost-bypass ancestor refinement deadlock regression:
    #    R(1p) -> P(2p) -> [C1(2p), C2(2p)], budget = 5 pages (20480 bytes).
    #    Medium camera loads R + P (used_pages = 3, free = 2 < G = 4 <= free + P.pages = 4).
    #    Close camera must evict P and refine to R + C1 + C2 (used_pages = 5, draws = 2, ghosts = 0, missing = 0).
    var dag = VirtualMeshDag("iter3_deadlock_dag")
    dag.max_lod = 2
    dag.bounds_min = Vec3(-1.0, -1.0, -1.0)
    dag.bounds_max = Vec3(1.0, 1.0, 1.0)
    dag.clusters.append(_make_synth_cluster(0, 2, 2, -1, Float32(10.0), VIRTUAL_DAG_ROOT_ERR, 3, 1))
    dag.clusters.append(_make_synth_cluster(1, 1, 1, 2, Float32(2.0), Float32(10.0), 400, 200))
    dag.clusters.append(_make_synth_cluster(2, 0, 0, 1, Float32(0.0), Float32(2.0), 400, 200))
    dag.clusters.append(_make_synth_cluster(3, 0, 0, 1, Float32(0.0), Float32(2.0), 400, 200))

    var synth_flvm = pack_flvm(dag)
    var synth_path = tmp + "/synth_deadlock.flvm"
    assert_true(write_bytes(synth_path, synth_flvm))
    var synth_toc = parse_flvm_toc(synth_flvm)
    assert_true(synth_toc[0])
    assert_equal(len(synth_toc[1].entries), 4)
    # Verify expected page counts (R=1p, P=2p, C1=2p, C2=2p)
    assert_equal(synth_toc[1].entries[synth_toc[1].id_to_toc_idx[0]].page_count, 1)
    assert_equal(synth_toc[1].entries[synth_toc[1].id_to_toc_idx[1]].page_count, 2)
    assert_equal(synth_toc[1].entries[synth_toc[1].id_to_toc_idx[2]].page_count, 2)
    assert_equal(synth_toc[1].entries[synth_toc[1].id_to_toc_idx[3]].page_count, 2)

    var ren = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    var cam_med = VirtualCamera.perspective(Vec3(0.0, 0.0, 4000.0), Float32(60.0), 1000, Float32(1.0))
    var cam_close = VirtualCamera.perspective(Vec3(0.0, 0.0, 100.0), Float32(60.0), 1000, Float32(1.0))

    # Test both update_from_bytes and update_from_file
    for mode in range(2):
        var streamer = VirtualMeshStreamer(synth_toc[1], budget_bytes=5 * 4096)
        assert_equal(streamer.arena.max_pages, 5)
        var cut_med = (
            streamer.update_from_bytes(synth_flvm, cam_med, ren, 0)
            if mode == 0
            else streamer.update_from_file(synth_path, cam_med, ren, 0)
        )
        assert_equal(streamer.arena.used_pages, 3)
        assert_equal(len(cut_med.draw_toc_indices), 1)
        assert_equal(cut_med.ghost_fallback_count, 0)
        assert_equal(len(cut_med.missing_toc_indices), 0)

        var cut_close = (
            streamer.update_from_bytes(synth_flvm, cam_close, ren, 0)
            if mode == 0
            else streamer.update_from_file(synth_path, cam_close, ren, 0)
        )
        assert_equal(streamer.arena.used_pages, 5)
        assert_equal(len(cut_close.draw_toc_indices), 2)
        assert_equal(cut_close.ghost_fallback_count, 0)
        assert_equal(len(cut_close.missing_toc_indices), 0)
        assert_equal(streamer.total_evictions, 1)

        var loads_stable = streamer.total_loads
        var evicts_stable = streamer.total_evictions
        for _ in range(4):
            var cut_s = (
                streamer.update_from_bytes(synth_flvm, cam_close, ren, 0)
                if mode == 0
                else streamer.update_from_file(synth_path, cam_close, ren, 0)
            )
            assert_equal(len(cut_s.draw_toc_indices), 2)
            assert_equal(cut_s.ghost_fallback_count, 0)
            assert_equal(streamer.total_loads, loads_stable)
            assert_equal(streamer.total_evictions, evicts_stable)
        streamer.shutdown(ren)

    # Also verify tight-budget (8192B) stationary stability alongside the deadlock fix
    var tight_dag = build_virtual_mesh_dag(sphere(Float32(4.0), 40, True), 32, 4, 6)
    var tight_flvm = pack_flvm(tight_dag)
    var tight_toc = parse_flvm_toc(tight_flvm)
    assert_true(tight_toc[0])
    var tight_streamer = VirtualMeshStreamer(tight_toc[1], budget_bytes=8192)
    var tight_cam = VirtualCamera.perspective(Vec3(0.0, 0.0, 7.0), Float32(60.0), 96, Float32(1.0))
    _ = tight_streamer.update_from_bytes(tight_flvm, tight_cam, ren, 0)
    var t_loads = tight_streamer.total_loads
    var t_evicts = tight_streamer.total_evictions
    for _ in range(5):
        _ = tight_streamer.update_from_bytes(tight_flvm, tight_cam, ren, 0)
        assert_equal(tight_streamer.total_loads, t_loads)
        assert_equal(tight_streamer.total_evictions, t_evicts)
    tight_streamer.shutdown(ren)
    ren.shutdown()

    # 2. parse_flvm_toc TOC offset validation (o+4 hilbert_key vs o+24 byte_offset / o+28 byte_length):
    var unit_dag = build_virtual_mesh_dag(box(Float32(1.0), Float32(1.0), Float32(1.0)), 64, 4, 2)
    var base_flvm = pack_flvm(unit_dag)
    assert_true(len(base_flvm) >= 168)

    # 2a. Full 64-bit hilbert_key (0x80000000_00000001) at o+4 (bytes 60..67) must be accepted (v2 & v1)
    var hk_v2 = base_flvm.copy()
    hk_v2[60] = UInt8(0x01); hk_v2[61] = UInt8(0x00); hk_v2[62] = UInt8(0x00); hk_v2[63] = UInt8(0x00)
    hk_v2[64] = UInt8(0x00); hk_v2[65] = UInt8(0x00); hk_v2[66] = UInt8(0x00); hk_v2[67] = UInt8(0x80)
    var p_hk_v2 = parse_flvm_toc(hk_v2)
    assert_true(p_hk_v2[0])
    assert_equal(p_hk_v2[1].entries[0].hilbert_key, UInt64(0x80000000_00000001))

    var hk_v1 = hk_v2.copy()
    hk_v1[4] = UInt8(1)  # version = 1
    var p_hk_v1 = parse_flvm_toc(hk_v1)
    assert_true(p_hk_v1[0])
    assert_equal(p_hk_v1[1].entries[0].hilbert_key, UInt64(0x80000000_00000001))

    # 2b. Actual byte_offset = -1 at o+24 (bytes 80..83) must be rejected
    var neg_off = base_flvm.copy()
    neg_off[80] = UInt8(0xFF); neg_off[81] = UInt8(0xFF); neg_off[82] = UInt8(0xFF); neg_off[83] = UInt8(0xFF)
    assert_false(parse_flvm_toc(neg_off)[0])

    # 2c. Signed wrap byte_offset = 0x80000000 at o+24 (bytes 80..83) must be rejected
    var wrap_off = base_flvm.copy()
    wrap_off[80] = UInt8(0x00); wrap_off[81] = UInt8(0x00); wrap_off[82] = UInt8(0x00); wrap_off[83] = UInt8(0x80)
    assert_false(parse_flvm_toc(wrap_off)[0])

    # 2d. Actual byte_length = -1 at o+28 (bytes 84..87) must be rejected
    var neg_len = base_flvm.copy()
    neg_len[84] = UInt8(0xFF); neg_len[85] = UInt8(0xFF); neg_len[86] = UInt8(0xFF); neg_len[87] = UInt8(0xFF)
    assert_false(parse_flvm_toc(neg_len)[0])

    _ = remove_file(synth_path)
    print("[PASS] test_regression_fixes_m4_iter3")


def test_regression_fixes_m4_iter4() raises:
    var tmp = "/tmp/flint_r3_test_iter4_" + _pid_str()
    assert_true(make_dirs(tmp))

    # 1. Past-EOF (byte_offset=0x7FFFFFFF, byte_length=0x7FFFFFFF) in crafted 8192-byte .flvm
    #    must return False / empty / -1 without 2 GiB allocation abort (both total_bytes=8192 and 0xFFFFFFFF).
    var unit_dag = build_virtual_mesh_dag(box(Float32(1.0), Float32(1.0), Float32(1.0)), 64, 4, 2)
    var base_flvm = pack_flvm(unit_dag)
    var base_toc = parse_flvm_toc(base_flvm)
    assert_true(base_toc[0])
    var crafted = List[UInt8](length=8192, fill=0)
    for bi in range(min(len(base_flvm), 8192)):
        crafted[bi] = base_flvm[bi]
    # Header total_bytes at offset 28..31 = 8192 (0x00002000)
    crafted[28] = UInt8(0x00); crafted[29] = UInt8(0x20); crafted[30] = UInt8(0x00); crafted[31] = UInt8(0x00)
    # Entry 0 byte_offset at 80..83 = 0x7FFFFFFF, byte_length at 84..87 = 0x7FFFFFFF
    crafted[80] = UInt8(0xFF); crafted[81] = UInt8(0xFF); crafted[82] = UInt8(0xFF); crafted[83] = UInt8(0x7F)
    crafted[84] = UInt8(0xFF); crafted[85] = UInt8(0xFF); crafted[86] = UInt8(0xFF); crafted[87] = UInt8(0x7F)

    assert_false(parse_flvm_toc(crafted)[0])
    var crafted_path = tmp + "/crafted_8192.flvm"
    assert_true(write_bytes(crafted_path, crafted))
    assert_false(parse_flvm_toc_from_file(crafted_path)[0])
    assert_equal(len(read_flvm_range(crafted_path, 0x7FFFFFFF, 0x7FFFFFFF)), 0)
    assert_equal(len(read_flvm_range(crafted_path, 4096, 8192)), 0)

    var st_crafted = Stage3D("Iter4 Crafted 8192", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    assert_equal(st_crafted.add_virtual_mesh(crafted_path), -1)
    assert_true(st_crafted.step(Float32(1.0 / 60.0)))

    # Spoofed header total_bytes = 0xFFFFFFFF on an 8192-byte file/buffer
    var crafted_spoof = crafted.copy()
    crafted_spoof[28] = UInt8(0xFF); crafted_spoof[29] = UInt8(0xFF); crafted_spoof[30] = UInt8(0xFF); crafted_spoof[31] = UInt8(0xFF)
    assert_false(parse_flvm_toc(crafted_spoof)[0])
    var spoof_path = tmp + "/crafted_spoof.flvm"
    assert_true(write_bytes(spoof_path, crafted_spoof))
    assert_false(parse_flvm_toc_from_file(spoof_path)[0])
    assert_equal(st_crafted.add_virtual_mesh(spoof_path), -1)
    assert_true(st_crafted.step(Float32(1.0 / 60.0)))

    # 2. Int64 addition overflow in decode_flvm_cluster_slice(buf, 0x7FFFFFFFFFFFFFF0, entry)
    var ov_entry = base_toc[1].entries[0]
    ov_entry.byte_length = 0x7FFFFFFF
    var dec_ov = decode_flvm_cluster_slice(crafted, 0x7FFFFFFFFFFFFFF0, ov_entry)
    assert_false(dec_ov[0])
    var dec_ov2 = decode_flvm_cluster_slice(crafted, 0, ov_entry)
    assert_false(dec_ov2[0])

    # 3. Stage3D._update_tileset_stream REPLACE fallback parent preservation under tight max_resident_tiles
    var mdl = NativeModel()
    mdl.meshes.append(box(Float32(4.0), Float32(4.0), Float32(4.0)))
    var glb_bytes = encode_native_glb(mdl)
    var p_root = tmp + "/root.glb"
    var p_c1 = tmp + "/c1.glb"
    var p_c2 = tmp + "/c2.glb"
    var p_c3 = tmp + "/c3.glb"
    assert_true(write_bytes(p_root, glb_bytes))
    assert_true(write_bytes(p_c1, glb_bytes))
    assert_true(write_bytes(p_c2, glb_bytes))
    assert_true(write_bytes(p_c3, glb_bytes))

    # 3a. 2 REPLACE children with cap=1 -> must retain [root] without holes across multiple frames
    var ts2_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":100.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,20,0,0,0,20,0,0,0,20]},'
        '"content":{"uri":"root.glb"},'
        '"children":['
        '{"geometricError":5.0,"boundingVolume":{"box":[-8,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"c1.glb"}},'
        '{"geometricError":5.0,"boundingVolume":{"box":[8,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"c2.glb"}}'
        ']}}'
    )
    var ts2_path = tmp + "/ts2.json"
    assert_true(_write_text(ts2_path, ts2_json))

    var st1 = Stage3D("Iter4 Cap1", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var tid1 = st1.add_3dtiles_tileset(ts2_path, Float32(16.0), max_resident_tiles=1)
    assert_true(tid1 >= 0)
    st1.set_camera(Vec3(0.0, 0.0, 5000.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st1)
    assert_equal(len(st1.resident_tile_uris(tid1)), 1)
    assert_equal(st1.resident_tile_uris(tid1)[0], p_root)

    st1.set_camera(Vec3(0.0, 0.0, 10.0), Vec3(0.0, 0.0, 0.0))
    for _ in range(3):
        _settle_tile_reads(st1)
        var uris1 = st1.resident_tile_uris(tid1)
        assert_equal(len(uris1), 1)
        assert_equal(uris1[0], p_root)
    assert_equal(st1.streaming_stats().total_tile_loads, 1)

    # 3b. Same 2 REPLACE children with cap=2 -> refines cleanly to [c1, c2]
    var st2 = Stage3D("Iter4 Cap2_2ch", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var tid2 = st2.add_3dtiles_tileset(ts2_path, Float32(16.0), max_resident_tiles=2)
    assert_true(tid2 >= 0)
    st2.set_camera(Vec3(0.0, 0.0, 5000.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st2)
    assert_equal(st2.resident_tile_uris(tid2)[0], p_root)
    st2.set_camera(Vec3(0.0, 0.0, 10.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st2)
    var uris2 = st2.resident_tile_uris(tid2)
    assert_equal(len(uris2), 2)
    assert_true((uris2[0] == p_c1 and uris2[1] == p_c2) or (uris2[0] == p_c2 and uris2[1] == p_c1))

    # 3c. 3 REPLACE children with cap=2 -> must retain [root] without splitting into [c1, c2]
    var ts3_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":100.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,20,0,0,0,20,0,0,0,20]},'
        '"content":{"uri":"root.glb"},'
        '"children":['
        '{"geometricError":5.0,"boundingVolume":{"box":[-8,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"c1.glb"}},'
        '{"geometricError":5.0,"boundingVolume":{"box":[0,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"c2.glb"}},'
        '{"geometricError":5.0,"boundingVolume":{"box":[8,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"c3.glb"}}'
        ']}}'
    )
    var ts3_path = tmp + "/ts3.json"
    assert_true(_write_text(ts3_path, ts3_json))
    var st3 = Stage3D("Iter4 Cap2_3ch", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var tid3 = st3.add_3dtiles_tileset(ts3_path, Float32(16.0), max_resident_tiles=2)
    assert_true(tid3 >= 0)
    st3.set_camera(Vec3(0.0, 0.0, 5000.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st3)
    assert_equal(st3.resident_tile_uris(tid3)[0], p_root)
    st3.set_camera(Vec3(0.0, 0.0, 10.0), Vec3(0.0, 0.0, 0.0))
    for _ in range(3):
        _settle_tile_reads(st3)
        var uris3 = st3.resident_tile_uris(tid3)
        assert_equal(len(uris3), 1)
        assert_equal(uris3[0], p_root)
    assert_equal(st3.streaming_stats().total_tile_loads, 1)

    # 3d. ADD refinement with 2 children under cap=2 still respects cap=2
    var ts_add_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":100.0,"refine":"ADD",'
        '"boundingVolume":{"box":[0,0,0,20,0,0,0,20,0,0,0,20]},'
        '"content":{"uri":"root.glb"},'
        '"children":['
        '{"geometricError":5.0,"boundingVolume":{"box":[-8,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"c1.glb"}},'
        '{"geometricError":5.0,"boundingVolume":{"box":[8,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"c2.glb"}}'
        ']}}'
    )
    var ts_add_path = tmp + "/ts_add.json"
    assert_true(_write_text(ts_add_path, ts_add_json))
    var st_add = Stage3D("Iter4 AddCap2", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var tid_add = st_add.add_3dtiles_tileset(ts_add_path, Float32(16.0), max_resident_tiles=2)
    assert_true(tid_add >= 0)
    st_add.set_camera(Vec3(0.0, 0.0, 10.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st_add)
    assert_true(len(st_add.resident_tile_uris(tid_add)) <= 2)
    assert_true(len(st_add.resident_tile_uris(tid_add)) >= 1)

    _ = remove_file(crafted_path)
    _ = remove_file(spoof_path)
    _ = remove_file(ts2_path)
    _ = remove_file(ts3_path)
    _ = remove_file(ts_add_path)
    _ = remove_file(p_root)
    _ = remove_file(p_c1)
    _ = remove_file(p_c2)
    _ = remove_file(p_c3)
    print("[PASS] test_regression_fixes_m4_iter4")


def test_regression_fixes_m4_iter5() raises:
    var tmp = "/tmp/flint_r3_test_iter5_" + _pid_str()
    assert_true(make_dirs(tmp))

    # 1. Crafted .flvm with out-of-range group_id / parent_group_id / max_lod / lod_level
    var dag = build_virtual_mesh_dag(sphere(Float32(4.0), 40, True), 32, 4, 6)
    var base_flvm = pack_flvm(dag)
    assert_true(len(base_flvm) >= 168)

    # 1a. Entry 0 group_id (offset 72) = 0x7FFFFFFF -> rejected cleanly
    var grp_huge = base_flvm.copy()
    grp_huge[72] = UInt8(0xFF); grp_huge[73] = UInt8(0xFF); grp_huge[74] = UInt8(0xFF); grp_huge[75] = UInt8(0x7F)
    assert_false(parse_flvm_toc(grp_huge)[0])
    var grp_huge_path = tmp + "/grp_huge.flvm"
    assert_true(write_bytes(grp_huge_path, grp_huge))
    assert_false(parse_flvm_toc_from_file(grp_huge_path)[0])

    # 1b. Entry 0 parent_group_id (offset 76) = 0x7FFFFFFF -> rejected cleanly
    var pgrp_huge = base_flvm.copy()
    pgrp_huge[76] = UInt8(0xFF); pgrp_huge[77] = UInt8(0xFF); pgrp_huge[78] = UInt8(0xFF); pgrp_huge[79] = UInt8(0x7F)
    assert_false(parse_flvm_toc(pgrp_huge)[0])
    var pgrp_huge_path = tmp + "/pgrp_huge.flvm"
    assert_true(write_bytes(pgrp_huge_path, pgrp_huge))
    assert_false(parse_flvm_toc_from_file(pgrp_huge_path)[0])

    # 1c. Negative (< -1) group_id / parent_group_id -> rejected cleanly
    var grp_neg2 = base_flvm.copy()
    grp_neg2[72] = UInt8(0xFE); grp_neg2[73] = UInt8(0xFF); grp_neg2[74] = UInt8(0xFF); grp_neg2[75] = UInt8(0xFF)
    assert_false(parse_flvm_toc(grp_neg2)[0])

    # 1d. Header max_lod (offset 16) = 0xFFFFFFFF and entry 0 lod_level (offset 68) = 65 -> rejected cleanly
    var lod_huge = base_flvm.copy()
    lod_huge[16] = UInt8(0xFF); lod_huge[17] = UInt8(0xFF); lod_huge[18] = UInt8(0xFF); lod_huge[19] = UInt8(0xFF)
    assert_false(parse_flvm_toc(lod_huge)[0])
    var lod_huge_path = tmp + "/lod_huge.flvm"
    assert_true(write_bytes(lod_huge_path, lod_huge))
    assert_false(parse_flvm_toc_from_file(lod_huge_path)[0])

    var lod_entry_bad = base_flvm.copy()
    lod_entry_bad[68] = UInt8(65); lod_entry_bad[69] = UInt8(0); lod_entry_bad[70] = UInt8(0); lod_entry_bad[71] = UInt8(0)
    assert_false(parse_flvm_toc(lod_entry_bad)[0])

    # Stage3D.add_virtual_mesh + step() must reject all crafted files without OOM or hang
    var st_v = Stage3D("Iter5 Bad FLVM", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    assert_equal(st_v.add_virtual_mesh(grp_huge_path), -1)
    assert_equal(st_v.add_virtual_mesh(pgrp_huge_path), -1)
    assert_equal(st_v.add_virtual_mesh(lod_huge_path), -1)
    assert_true(st_v.step(Float32(1.0 / 60.0)))

    # 1e. Direct evaluate_virtual_mesh_cut defense-in-depth on mutated FlvmArchiveToc
    var valid_parsed = parse_flvm_toc(base_flvm)
    assert_true(valid_parsed[0])
    var bad_toc = valid_parsed[1].copy()
    bad_toc.max_lod = 0x7FFFFFFF
    bad_toc.entries[0].group_id = 0x7FFFFFFF
    bad_toc.entries[0].parent_group_id = 0x7FFFFFFF
    bad_toc.entries[0].lod_level = 99
    var guard_arena = VirtualMeshArena(len(bad_toc.entries), 64)
    guard_arena.pin_roots(bad_toc)
    var guard_cam = VirtualCamera.perspective(Vec3(0.0, 0.0, 8.0), Float32(60.0), 96, Float32(1.0))
    var guard_cut = evaluate_virtual_mesh_cut(bad_toc, guard_arena, guard_cam, 1)
    assert_true(len(guard_cut.draw_toc_indices) > 0)

    # 2. Empty-content REPLACE root subtree starvation
    var mdl = NativeModel()
    mdl.meshes.append(box(Float32(3.0), Float32(3.0), Float32(3.0)))
    var glb_bytes = encode_native_glb(mdl)
    var p_l1a = tmp + "/l1a.glb"
    var p_l1b = tmp + "/l1b.glb"
    var p_c1 = tmp + "/c1.glb"
    var p_c2 = tmp + "/c2.glb"
    var p_c3 = tmp + "/c3.glb"
    var p_c4 = tmp + "/c4.glb"
    assert_true(write_bytes(p_l1a, glb_bytes))
    assert_true(write_bytes(p_l1b, glb_bytes))
    assert_true(write_bytes(p_c1, glb_bytes))
    assert_true(write_bytes(p_c2, glb_bytes))
    assert_true(write_bytes(p_c3, glb_bytes))
    assert_true(write_bytes(p_c4, glb_bytes))

    # 2a. cap=2 with empty-content root -> [L1a->[c1,c2], L1b->[c3,c4]] must collapse to [L1a, L1b]
    #     and render non-blank pixels on BOTH left and right halves.
    # Tile bounds are local. Each child transform is relative to its district.
    var ts_empty_cap2_json = (
        '{"asset":{"version":"1.0"},"geometricError":300.0,'
        '"root":{"geometricError":200.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,14,0,0,0,6,0,0,0,6]},'
        '"children":['
        '{"geometricError":80.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,4,0,0,0,4,0,0,0,4]},'
        '"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, -6,0,0,1],'
        '"content":{"uri":"l1a.glb"},'
        '"children":['
        '{"geometricError":5.0,"boundingVolume":{"box":[0,0,0,2,0,0,0,2,0,0,0,2]},"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, -1,0,0,1],"content":{"uri":"c1.glb"}},'
        '{"geometricError":5.0,"boundingVolume":{"box":[0,0,0,2,0,0,0,2,0,0,0,2]},"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, 1,0,0,1],"content":{"uri":"c2.glb"}}'
        ']},'
        '{"geometricError":80.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,4,0,0,0,4,0,0,0,4]},'
        '"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, 6,0,0,1],'
        '"content":{"uri":"l1b.glb"},'
        '"children":['
        '{"geometricError":5.0,"boundingVolume":{"box":[0,0,0,2,0,0,0,2,0,0,0,2]},"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, -1,0,0,1],"content":{"uri":"c3.glb"}},'
        '{"geometricError":5.0,"boundingVolume":{"box":[0,0,0,2,0,0,0,2,0,0,0,2]},"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, 1,0,0,1],"content":{"uri":"c4.glb"}}'
        ']}'
        ']}}'
    )
    var ts_empty_cap2_path = tmp + "/ts_empty_cap2.json"
    assert_true(_write_text(ts_empty_cap2_path, ts_empty_cap2_json))

    var st_ec2 = Stage3D("Iter5 EmptyRoot Cap2", width=128, height=96, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    st_ec2.set_background(Vec3(0.0, 0.0, 0.0))
    var tid_ec2 = st_ec2.add_3dtiles_tileset(ts_empty_cap2_path, Float32(16.0), max_resident_tiles=2)
    assert_true(tid_ec2 >= 0)
    st_ec2.set_camera(Vec3(-1.5, 0.0, 22.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st_ec2)
    var uris_ec2 = st_ec2.resident_tile_uris(tid_ec2)
    assert_equal(len(uris_ec2), 2)
    assert_true((uris_ec2[0] == p_l1a and uris_ec2[1] == p_l1b) or (uris_ec2[0] == p_l1b and uris_ec2[1] == p_l1a))
    var px_ec2 = st_ec2.capture_pixels()
    assert_true(px_ec2[0])
    var left_nb = 0
    var right_nb = 0
    for py in range(px_ec2[3]):
        for px_x in range(px_ec2[2]):
            var p = px_ec2[1][py * px_ec2[2] + px_x]
            if ((p >> 16) & 255) > 3 or ((p >> 8) & 255) > 3 or (p & 255) > 3:
                if px_x < px_ec2[2] // 2:
                    left_nb += 1
                else:
                    right_nb += 1
    assert_true(left_nb > 20 and right_nb > 20)

    # 2b. Default max_resident_tiles=32 on empty-root -> 8 districts -> 8 buildings each (64 leaves)
    #     must cover ALL 8 districts (0 dropped districts, len <= 32).
    var city_files = List[String]()
    var districts_json = String("")
    for d in range(8):
        var d_uri = "district_" + String(d) + ".glb"
        var d_path = tmp + "/" + d_uri
        assert_true(write_bytes(d_path, glb_bytes))
        city_files.append(d_path)
        var dx = Float32((d - 4) * 20)
        var ch_json = String("")
        for b in range(8):
            var b_uri = "bldg_" + String(d) + "_" + String(b) + ".glb"
            var b_path = tmp + "/" + b_uri
            assert_true(write_bytes(b_path, glb_bytes))
            city_files.append(b_path)
            var bz = Float32((b - 4) * 4)
            if b > 0:
                ch_json += ","
            ch_json += (
                '{"geometricError":20.0,"refine":"REPLACE",'
                '"boundingVolume":{"box":[' + String(dx) + ',0,' + String(bz) + ',2,0,0,0,2,0,0,0,2]},'
                '"content":{"uri":"' + b_uri + '"}}'
            )
        if d > 0:
            districts_json += ","
        districts_json += (
            '{"geometricError":100.0,"refine":"REPLACE",'
            '"boundingVolume":{"box":[' + String(dx) + ',0,0,10,0,0,0,4,0,0,0,20]},'
            '"content":{"uri":"' + d_uri + '"},'
            '"children":[' + ch_json + ']}'
        )
    var ts_city_json = (
        '{"asset":{"version":"1.0"},"geometricError":500.0,'
        '"root":{"geometricError":400.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[0,0,0,100,0,0,0,20,0,0,0,40]},'
        '"children":[' + districts_json + ']}}'
    )
    var ts_city_path = tmp + "/ts_city32.json"
    assert_true(_write_text(ts_city_path, ts_city_json))

    var st_city = Stage3D("Iter5 City32", width=128, height=96, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var tid_city = st_city.add_3dtiles_tileset(ts_city_path, Float32(16.0))
    assert_true(tid_city >= 0)
    # Keep all eight districts visible while their SSE still requests refinement.
    st_city.set_camera(Vec3(-10.0, 20.0, 160.0), Vec3(-10.0, 0.0, 0.0))
    _settle_tile_reads(st_city)
    var uris_city = st_city.resident_tile_uris(tid_city)
    assert_true(len(uris_city) <= 32 and len(uris_city) >= 8)
    for d in range(8):
        var d_pat = "district_" + String(d) + ".glb"
        var b_pat = "bldg_" + String(d) + "_"
        var covered_d = False
        for ui in range(len(uris_city)):
            if uris_city[ui].find(d_pat).or_else(-1) >= 0 or uris_city[ui].find(b_pat).or_else(-1) >= 0:
                covered_d = True
                break
        assert_true(covered_d, "District " + String(d) + " was starved/dropped under default cap=32!")

    # 3. Missing REPLACE child: fallback root visible=True while popped sibling c2 visible=False
    var ts_vis_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":100.0,"refine":"REPLACE",'
        '"boundingVolume":{"box":[10,0,0,21,0,0,0,20,0,0,0,20]},'
        '"content":{"uri":"l1a.glb"},'
        '"children":['
        '{"geometricError":5.0,"boundingVolume":{"box":[-5,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"does_not_exist.glb"}},'
        '{"geometricError":5.0,"boundingVolume":{"box":[0,0,0,5,0,0,0,5,0,0,0,5]},"transform":[1,0,0,0, 0,1,0,0, 0,0,1,0, 25,0,0,1],"content":{"uri":"c2.glb"}}'
        ']}}'
    )
    var ts_vis_path = tmp + "/ts_vis.json"
    assert_true(_write_text(ts_vis_path, ts_vis_json))
    var st_vis = Stage3D("Iter5 SibVis", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var tid_vis = st_vis.add_3dtiles_tileset(ts_vis_path, Float32(16.0), max_resident_tiles=2)
    assert_true(tid_vis >= 0)
    st_vis.set_camera(Vec3(0.0, 0.0, 5000.0), Vec3(0.0, 0.0, 0.0))
    _settle_tile_reads(st_vis)
    assert_equal(st_vis.streaming_stats().resident_tile_count, 1)

    st_vis.set_camera(Vec3(10.0, 0.0, 55.0), Vec3(10.0, 0.0, 0.0))
    _settle_tile_reads(st_vis)
    assert_equal(st_vis.streaming_stats().resident_tile_count, 2)

    var found_root_vis = False
    var found_c2_hidden = False
    var vis_ents = st_vis.app.world.query_entities(
        st_vis.app.world.bit_for[MeshRendererComponent]() | st_vis.app.world.bit_for[GlobalTransform]()
    )
    for ei in range(len(vis_ents)):
        var gt_opt = st_vis.app.world.get_ptr[GlobalTransform](vis_ents[ei])
        var mr_opt = st_vis.app.world.get_ptr[MeshRendererComponent](vis_ents[ei])
        if gt_opt and mr_opt:
            var pos = gt_opt.value()[].matrix.transform_point(Vec3(0.0, 0.0, 0.0))
            if abs(pos.x) < Float32(1.0):
                assert_true(mr_opt.value()[].visible)
                found_root_vis = True
            elif abs(pos.x - Float32(25.0)) < Float32(1.0):
                assert_false(mr_opt.value()[].visible)
                found_c2_hidden = True
    assert_true(found_root_vis and found_c2_hidden)

    _ = remove_file(grp_huge_path)
    _ = remove_file(pgrp_huge_path)
    _ = remove_file(lod_huge_path)
    _ = remove_file(ts_empty_cap2_path)
    _ = remove_file(ts_city_path)
    _ = remove_file(ts_vis_path)
    _ = remove_file(p_l1a)
    _ = remove_file(p_l1b)
    _ = remove_file(p_c1)
    _ = remove_file(p_c2)
    _ = remove_file(p_c3)
    _ = remove_file(p_c4)
    for fi in range(len(city_files)):
        _ = remove_file(city_files[fi])
    print("[PASS] test_regression_fixes_m4_iter5")


def test_r3_adversarial_streaming_cycles_and_eviction_leaks() raises:
    var tmp = "/tmp/flint_r3_adv_" + _pid_str()
    assert_true(make_dirs(tmp))

    # 1. Eviction material leak bound across 20 camera alternations with max_resident_tiles=1
    var m_a = box(Float32(2.0), Float32(2.0), Float32(2.0))
    var mdl_a = NativeModel()
    mdl_a.meshes.append(m_a.copy())
    var p_a = tmp + "/tile_a.glb"
    var p_b = tmp + "/tile_b.glb"
    var glb_a = encode_native_glb(mdl_a)
    var glb_b = encode_native_glb(mdl_a)
    assert_true(write_bytes(p_a, glb_a))
    assert_true(write_bytes(p_b, glb_b))

    var ts_leak_json = (
        '{"asset":{"version":"1.0"},"geometricError":200.0,'
        '"root":{"geometricError":100.0,"refine":"ADD","boundingVolume":{"box":[0,0,0,500,0,0,0,500,0,0,0,500]},'
        '"children":['
        '{"geometricError":20.0,"boundingVolume":{"box":[-100,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"tile_a.glb"}},'
        '{"geometricError":20.0,"boundingVolume":{"box":[100,0,0,5,0,0,0,5,0,0,0,5]},"content":{"uri":"tile_b.glb"}}'
        ']}}'
    )
    var ts_leak_path = tmp + "/ts_leak.json"
    assert_true(_write_text(ts_leak_path, ts_leak_json))

    var st = Stage3D("R3 Evict Leak", width=64, height=64, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    var tid = st.add_3dtiles_tileset(ts_leak_path, Float32(16.0), max_resident_tiles=1)
    assert_true(tid >= 0)
    for step_i in range(22):
        var cx = Float32(-100.0) if (step_i & 1) == 0 else Float32(100.0)
        st.set_camera(Vec3(cx, 0.0, 2.0), Vec3(cx, 0.0, 0.0))
        _settle_tile_reads(st)
    var ss = st.streaming_stats()
    assert_true(ss.total_tile_evictions >= 18, "expected >=18 evictions")
    ref ren = st.app.resources.get_ptr[ScalableRenderer]().value()[]
    assert_true(len(ren.materials) <= 4, "materials table leaked across tile evictions: len=" + String(len(ren.materials)))

    # 2. Cyclic external tileset.json (c1 -> c2 -> c1) & antimeridian region + fov=0 + sse=0
    var p_c1 = tmp + "/ts_c1.json"
    var p_c2 = tmp + "/ts_c2.json"
    assert_true(_write_text(p_c1, '{"asset":{"version":"1.0"},"geometricError":50,"root":{"geometricError":25,"boundingVolume":{"box":[0,0,0,10,0,0,0,10,0,0,0,10]},"content":{"uri":"ts_c2.json"}}}'))
    assert_true(_write_text(p_c2, '{"asset":{"version":"1.0"},"geometricError":50,"root":{"geometricError":25,"boundingVolume":{"box":[0,0,0,10,0,0,0,10,0,0,0,10]},"content":{"uri":"ts_c1.json"}}}'))
    var cyclic_tree = load_3dtiles_tileset(p_c1)
    assert_true(cyclic_tree.valid)
    assert_true(len(cyclic_tree.nodes) >= 1 and len(cyclic_tree.nodes) < 16)

    var ts_anti = parse_3dtiles_tileset(
        '{"asset":{"version":"1.0"},"geometricError":100,"root":{"geometricError":50,"boundingVolume":{"region":[3.0,-1.5707963,-3.0,1.5707963,0,100]},"content":{"uri":"tile_a.glb"}}}',
        tmp,
    )
    assert_true(ts_anti.valid)
    var sel_anti = select_3dtiles_sse(ts_anti, Vec3(0.0, 0.0, 10.0), Float32(0.0), 120, Float32(0.0))
    assert_true(len(sel_anti) >= 1)

    # 3. Double remove_mesh, OOB remove_mesh, empty/1-tri DAG, corrupt .flvm, budget=0/4096, cull SPIR-V
    var ren2 = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    var mid = ren2.register_mesh(sphere(Float32(1.0), 8, True), 0, False)
    assert_false(ren2.remove_mesh(-1))
    assert_false(ren2.remove_mesh(9999))
    assert_true(ren2.remove_mesh(mid))
    assert_false(ren2.remove_mesh(mid))

    var empty_mesh = sphere(Float32(1.0), 4, True)
    empty_mesh.positions.clear(); empty_mesh.normals.clear(); empty_mesh.indices.clear()
    assert_equal(len(build_virtual_mesh_dag(empty_mesh).clusters), 0)

    var one_tri = box(Float32(1.0), Float32(1.0), Float32(1.0))
    one_tri.indices.resize(3, 0)
    one_tri.indices[0] = 0; one_tri.indices[1] = 1; one_tri.indices[2] = 2
    assert_equal(len(build_virtual_mesh_dag(one_tri).clusters), 1)

    assert_false(parse_flvm_toc(List[UInt8]())[0])
    assert_false(parse_flvm_toc(List[UInt8]("BAD!".as_bytes()))[0])

    var flvm_p = tmp + "/adv.flvm"
    var flvm_b = pack_flvm(build_virtual_mesh_dag(sphere(Float32(1.0), 16, True), 32, 4, 3))
    assert_true(write_bytes(flvm_p, flvm_b))
    var toc_res = parse_flvm_toc_from_file(flvm_p)
    assert_true(toc_res[0])
    var cam = VirtualCamera.perspective(Vec3(0.0, 0.5, 4.0), Float32(60.0), 96, Float32(1.5))
    var s0 = VirtualMeshStreamer(toc_res[1], budget_bytes=0)
    _ = s0.update_from_file(flvm_p, cam, ren2, 0)
    s0.shutdown(ren2)
    s0.shutdown(ren2)

    var s1 = VirtualMeshStreamer(toc_res[1], budget_bytes=4096)
    _ = s1.update_from_file(flvm_p, cam, ren2, 0)
    s1.shutdown(ren2)
    s1.shutdown(ren2)
    ren2.shutdown()

    assert_true(validate_spirv_module(meshlet_cull_shader()).valid)

    # 4. Vulkan Tier-2 (`RENDER_TIER_2_AAA_VISBUFFER_RT`) tile load/evict boundedness + glass/cel remove_material & PBR reuse
    var vk_st = Stage3D(
        "R3 VK Evict & Mat",
        width=64,
        height=64,
        headless=True,
        tier=RENDER_TIER_2_AAA_VISBUFFER_RT,
    )
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(vk_st.uses_vulkan(), "FLINT_REQUIRE_GPU set but Vulkan Tier-2 inactive")
    if vk_st.uses_vulkan():
        var vk_tid = vk_st.add_3dtiles_tileset(ts_leak_path, Float32(16.0), max_resident_tiles=1)
        assert_true(vk_tid >= 0)
        for step_i in range(10):
            var cx = Float32(-100.0) if (step_i & 1) == 0 else Float32(100.0)
            vk_st.set_camera(Vec3(cx, 0.0, 2.0), Vec3(cx, 0.0, 0.0))
            _settle_tile_reads(vk_st)
            var cap = vk_st.capture_pixels()
            assert_true(cap[0] and len(cap[1]) == 64 * 64)
        var vk_ss = vk_st.streaming_stats()
        assert_true(vk_ss.total_tile_evictions >= 6, "expected >=6 Vulkan tile evictions")
        ref vk_ren_st = vk_st.app.resources.get_ptr[ScalableRenderer]().value()[]
        assert_true(len(vk_ren_st.materials) <= 6, "Tier-2 cpu materials leaked on eviction")
        assert_true(len(vk_ren_st.gpu_slot[0].materials) <= 6, "Tier-2 gpu materials leaked on eviction")
        assert_true(len(vk_ren_st.gpu_slot[0].bindless_images) <= 6, "Tier-2 bindless_images leaked on eviction")

        var vk_ren2 = ScalableRenderer(RENDER_TIER_2_AAA_VISBUFFER_RT, width=64, height=64)
        assert_true(vk_ren2.uses_vulkan())
        var g_id = vk_ren2.register_glass_material(MaterialAsset(), AaaGlassParams(0))
        assert_true(g_id >= 0)
        assert_true(vk_ren2.gpu_slot[0].is_glass_material(g_id))
        assert_true(vk_ren2.remove_material(g_id))
        assert_false(vk_ren2.gpu_slot[0].is_glass_material(g_id))
        assert_equal(len(vk_ren2.gpu_slot[0].glass_materials), 0)
        var pbr_reused = vk_ren2.register_material(MaterialAsset())
        assert_equal(pbr_reused, g_id)
        assert_false(vk_ren2.gpu_slot[0].is_glass_material(pbr_reused))

        var c_id = vk_ren2.register_cel_material(MaterialAsset(), AaaCelParams())
        assert_true(c_id >= 0)
        assert_true(vk_ren2.gpu_slot[0].is_cel_outlined_material(c_id))
        assert_true(vk_ren2.remove_material(c_id))
        assert_false(vk_ren2.gpu_slot[0].is_cel_outlined_material(c_id))
        assert_equal(len(vk_ren2.gpu_slot[0].cel_materials), 0)
        var pbr_reused_cel = vk_ren2.register_material(MaterialAsset())
        assert_equal(pbr_reused_cel, c_id)
        assert_false(vk_ren2.gpu_slot[0].is_cel_outlined_material(pbr_reused_cel))

        # Re-registering cel material reuses free_outline_mat_ids without unbounded growth
        var mats_before_cel2 = len(vk_ren2.gpu_slot[0].materials)
        var c_id2 = vk_ren2.register_cel_material(MaterialAsset(), AaaCelParams())
        assert_true(c_id2 >= 0 and vk_ren2.gpu_slot[0].is_cel_outlined_material(c_id2))
        assert_true(len(vk_ren2.gpu_slot[0].materials) <= mats_before_cel2 + 1)
        assert_true(vk_ren2.remove_material(c_id2))
        assert_false(vk_ren2.gpu_slot[0].is_cel_outlined_material(c_id2))

        # VFX material add/remove & PBR slot reuse
        var v_id = vk_ren2.gpu_slot[0].add_vfx_material(AaaMaterial(), AaaStylizedVfxParams())
        assert_true(v_id >= 0)
        assert_equal(len(vk_ren2.gpu_slot[0].vfx_materials), 1)
        assert_true(vk_ren2.gpu_slot[0].remove_material(v_id))
        assert_equal(len(vk_ren2.gpu_slot[0].vfx_materials), 0)
        var pbr_vfx_reused = vk_ren2.gpu_slot[0].add_material(AaaMaterial())
        assert_equal(pbr_vfx_reused, v_id)
        assert_equal(len(vk_ren2.gpu_slot[0].vfx_materials), 0)
        assert_true(vk_ren2.gpu_slot[0].remove_material(pbr_vfx_reused))

        # Dead cel outline slot must not be reused over a live PBR material
        var c3 = vk_ren2.gpu_slot[0].add_cel_material(AaaMaterial(), AaaCelParams())
        assert_true(c3 >= 0)
        var out3 = vk_ren2.gpu_slot[0].cel_materials[len(vk_ren2.gpu_slot[0].cel_materials) - 1].outline_material_id
        assert_true(out3 >= 0 and out3 != c3)
        assert_true(vk_ren2.gpu_slot[0].remove_material(out3))
        assert_true(vk_ren2.gpu_slot[0].remove_material(c3))
        var p0 = vk_ren2.gpu_slot[0].add_material(AaaMaterial(Vec3(0.25, 0.5, 0.75)))
        var p1 = vk_ren2.gpu_slot[0].add_material(AaaMaterial(Vec3(0.125, 0.25, 0.375)))
        assert_true(p0 >= 0 and p1 >= 0)
        assert_true(p0 == out3 or p1 == out3, "expected one of 2 PBR allocations to land on out3")
        var pbr_slot = out3
        var expected_r = Float32(0.25) if p0 == out3 else Float32(0.125)
        var c4 = vk_ren2.gpu_slot[0].add_cel_material(AaaMaterial(), AaaCelParams())
        assert_true(c4 >= 0)
        var out4 = vk_ren2.gpu_slot[0].cel_materials[len(vk_ren2.gpu_slot[0].cel_materials) - 1].outline_material_id
        assert_true(out4 != pbr_slot, "add_cel_material reused dead outline slot occupied by live PBR material")
        assert_true(abs(vk_ren2.gpu_slot[0].materials[pbr_slot].base_color.x - expected_r) < Float32(1e-4))
        assert_true(vk_ren2.gpu_slot[0].remove_material(c4))
        assert_true(vk_ren2.gpu_slot[0].remove_material(out4))
        assert_true(vk_ren2.gpu_slot[0].remove_material(p0))
        assert_true(vk_ren2.gpu_slot[0].remove_material(p1))

        # update_cel_material must not overwrite a live PBR material that took over a retired outline slot
        var c5 = vk_ren2.gpu_slot[0].add_cel_material(AaaMaterial(), AaaCelParams())
        assert_true(c5 >= 0)
        var out5 = vk_ren2.gpu_slot[0].cel_materials[len(vk_ren2.gpu_slot[0].cel_materials) - 1].outline_material_id
        assert_true(vk_ren2.gpu_slot[0].remove_material(out5))
        var p_take = vk_ren2.gpu_slot[0].add_material(AaaMaterial(Vec3(0.375, 0.5, 0.625)))
        assert_equal(p_take, out5)
        assert_true(vk_ren2.gpu_slot[0].update_cel_material(c5, AaaCelParams()))
        var out5_new = vk_ren2.gpu_slot[0].cel_materials[len(vk_ren2.gpu_slot[0].cel_materials) - 1].outline_material_id
        assert_true(out5_new != p_take, "update_cel_material reused retired outline slot occupied by PBR")
        assert_true(abs(vk_ren2.gpu_slot[0].materials[p_take].base_color.x - Float32(0.375)) < Float32(1e-4))
        vk_ren2.shutdown()
    vk_st.app.shutdown()

    # 5. Corrupt .flvm cluster slice with OOB vertex index (idx=250 >= nv=3) or nv==0 / nt==0 must be rejected
    var bad_entry = FlvmClusterTocEntry(
        0, UInt64(0), 0, 0, -1, 0, 33, 1, 3, 1,
        Vec3(0.0, 0.0, 0.0), Float32(1.0), Float32(0.0), Float32(1.0),
        Vec3(0.0, 0.0, 0.0), Float32(1.0),
        Vec3(-1.0, -1.0, -1.0), Vec3(1.0, 1.0, 1.0), 0,
    )
    var bad_slice = List[UInt8](length=33, fill=UInt8(0))
    bad_slice[0] = UInt8(3); bad_slice[1] = UInt8(0)
    bad_slice[2] = UInt8(1); bad_slice[3] = UInt8(0)
    bad_slice[4] = UInt8(0); bad_slice[5] = UInt8(0)
    bad_slice[30] = UInt8(0); bad_slice[31] = UInt8(1); bad_slice[32] = UInt8(250)
    assert_false(decode_flvm_cluster_slice(bad_slice, 0, bad_entry)[0])

    bad_slice[0] = UInt8(0)  # nv = 0, nt = 1
    assert_false(decode_flvm_cluster_slice(bad_slice, 0, bad_entry)[0])

    bad_slice[0] = UInt8(3); bad_slice[2] = UInt8(0)  # nv = 3, nt = 0
    assert_false(decode_flvm_cluster_slice(bad_slice, 0, bad_entry)[0])

    _ = remove_file(p_a); _ = remove_file(p_b); _ = remove_file(ts_leak_path)
    _ = remove_file(p_c1); _ = remove_file(p_c2); _ = remove_file(flvm_p)
    print("[PASS] test_r3_adversarial_streaming_cycles_and_eviction_leaks")


def main() raises:
    test_uri_resolution_and_tileset_hierarchy()
    test_lazy_load_and_3dtiles_stage3d_streaming()
    test_vmesh_uv_mat_streamer_remove_and_cull_shader()
    test_r2_r4_coexistence_and_vulkan_streaming()
    test_regression_fixes_m4_iter2()
    test_regression_fixes_m4_iter3()
    test_regression_fixes_m4_iter4()
    test_regression_fixes_m4_iter5()
    test_r3_adversarial_streaming_cycles_and_eviction_leaks()
    print("[PASS] test_flint_v5_r3_streaming (9/9 tests)")
