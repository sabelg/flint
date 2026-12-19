"""Flint Engine v6 Verification Suite: Build/DX/CI, Perf History, Fuzzer & Stage3D Bridge Parity.

Exercises:
  1. `flint.core.perf_history`: `build_s`, `memory_rss_mb` (`MEMORY_GROWTH_LIMIT`), and R1-R6
     metric registration + regression & budget judging + baseline restart on `accept`.
  2. Deterministic Pure-Mojo decoder fuzzing across `.flpk`, `.b3dm`/Draco, WebP, `.mp4`, DXF,
     and `NetChannel`/`BitReader` with bit-exact digest invariance and zero crashes.
  3. `Stage3D` <-> `guest.mojo` / `_bridge.mojo` / `host.mojo` v6 C-ABI parity (`SketchHostBridgeV6Ext`,
     `GuestStreamingStats`, `SKETCH_HOST_API_VERSION == 6`) + native `BehaviorScene.set_color` and
     `BehaviorScene.set_emission` material mutation (no longer silent no-ops).
"""
from std.benchmark import keep
from std.collections import List
from std.sys import size_of
from std.testing import assert_equal, assert_false, assert_true
from flint.assets.city_gis import parse_3dtiles_tileset, parse_b3dm_glb_payload
from flint.assets.draco import decode_draco_raw
from flint.assets.flpk_v3 import (
    decode_audio_pcm_slab,
    decode_bvh8_collider_slab,
    decode_cooked_mesh_slab,
    decode_cooked_rig_slab,
    decode_texture_tail_slab,
    parse_flmeta_bytes,
)
from flint.assets.webp import decode_webp
from flint.core.math import Vec3
from flint.core.perf_history import (
    MEMORY_GROWTH_LIMIT,
    REGRESSION_LIMIT,
    AcceptLine,
    PerfMetric,
    accept_lines,
    build_seconds_cell,
    judge_lab_row,
    parse_table,
    perf_metrics,
)
from flint.net.bitpack import BitReader
from flint.net.channel import NetChannel
from flint.net.socket_udp import DatagramView, NetEndpoint
from flint.procedural.dxf import parse_dxf
from flint.procedural.shapes import box
from flint.procedural.textures import mat_pbr
from flint.render.plugin import MeshRendererComponent
from flint.render.shader_dsl import ShaderParamBlock
from flint.sketch._bridge import (
    GuestStreamingStats,
    SKETCH_HOST_API_VERSION,
    SketchHostBridge,
    SketchHostBridgeV6Ext,
    compute_sketch_abi_layout_hash,
)
from flint.sketch.behavior import BehaviorScene
from flint.sketch.guest import Stage3D as GuestStage3D
from flint.sketch.host import SketchHostBridgeResource, SketchHostContext
from flint.sketch.stage import Stage3D
from flint.studio.mp4_muxer import extract_mp4_sample, inspect_mp4_bytes


def _find_metric(metrics: List[PerfMetric], name: String) -> Int:
    for i in range(len(metrics)):
        if metrics[i].name == name:
            return i
    return -1


def test_perf_history_v6_metrics_and_judging() raises:
    print("  [1/4] perf_history v6 metrics (build_s, memory_rss_mb, R1-R6) & judging...")
    var metrics = perf_metrics()

    # Verify build_s, memory_rss_mb, and R1-R6 metrics are all registered.
    var required: List[String] = [
        "build_s",
        "memory_rss_mb",
        "r1_vmesh_cluster_cull_p99_ms",
        "r1_large_scene_frame_p99_ms",
        "r2_clouds_hdri_frame_p99_ms",
        "r2_path_tracer_spp16_p99_ms",
        "r3_3dtiles_stream_tick_p99_ms",
        "r4_foliage_cloth_step_p99_ms",
        "r5_postfx_grading_frame_p99_ms",
        "r6_3dgs_sort_render_p99_ms",
    ]
    for i in range(len(required)):
        var idx = _find_metric(metrics, required[i])
        assert_true(idx >= 0, "Missing v6 metric in perf_metrics(): " + required[i])

    var build_idx = _find_metric(metrics, "build_s")
    var mem_idx = _find_metric(metrics, "memory_rss_mb")
    assert_equal(metrics[build_idx].limit, REGRESSION_LIMIT)
    assert_equal(metrics[mem_idx].limit, MEMORY_GROWTH_LIMIT)
    assert_equal(build_seconds_cell("142"), "142")
    assert_equal(build_seconds_cell("abc"), "")

    # Verify build_s regression (>10% + >5s floor), memory_rss_mb regression (>2% + >8MB floor),
    # and R1 budget failure (>16.6ms) are all caught by judge_lab_row().
    var hist_csv = (
        "date,commit,package,result,build_s,memory_rss_mb,r1_large_scene_frame_p99_ms\n"
        "2026-12-01,aaa,v6.0,pass,120,500.0,10.0\n"
        "2026-12-02,bbb,v6.0,pass,122,502.0,10.2\n"
        "2026-12-03,ccc,v6.0,pass,121,501.0,10.1\n"
    )
    var cand_csv = (
        "date,commit,package,result,build_s,memory_rss_mb,r1_large_scene_frame_p99_ms\n"
        "2026-12-04,ddd,v6.1,pass,150,530.0,18.5\n"
    )
    var history = parse_table(hist_csv)
    var cand = parse_table(cand_csv)
    var findings = judge_lab_row(metrics, cand, 0, history, List[AcceptLine]())
    assert_equal(len(findings), 3)

    var saw_build_worse = False
    var saw_mem_worse = False
    var saw_r1_budget = False
    for i in range(len(findings)):
        if findings[i].metric == "build_s":
            saw_build_worse = findings[i].worse
        elif findings[i].metric == "memory_rss_mb":
            saw_mem_worse = findings[i].worse
        elif findings[i].metric == "r1_large_scene_frame_p99_ms":
            saw_r1_budget = findings[i].over_budget
    assert_true(saw_build_worse, "build_s +24% jump must fail regression check")
    assert_true(saw_mem_worse, "memory_rss_mb +5.8% jump must fail 2% MEMORY_GROWTH_LIMIT")
    assert_true(saw_r1_budget, "r1_large_scene_frame_p99_ms=18.5ms must fail 16.6ms budget")

    # Verify accept line cleanly marks build_s accepted for v6.1.
    var accepts = accept_lines("- accept v6.1 build_s: new Vulkan shader stage\n")
    var findings_acc = judge_lab_row(metrics, cand, 0, history, accepts)
    var build_accepted = False
    for i in range(len(findings_acc)):
        if findings_acc[i].metric == "build_s":
            build_accepted = findings_acc[i].accepted
    assert_true(build_accepted, "accept line must mark build_s as accepted")


def _fuzz_step_digest(seed: UInt64, iters: Int) -> UInt64:
    var state = seed
    var digest = UInt64(0xCBF29CE484222325)
    var chan = NetChannel(NetEndpoint())
    for i in range(iters):
        state += UInt64(0x9E3779B97F4A7C15)
        var z = (state ^ (state >> 30)) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
        var r = z ^ (z >> 31)
        var sz = Int(r % UInt64(96))
        var buf = List[UInt8](capacity=sz)
        var txt_buf = List[UInt8](capacity=sz)
        for k in range(sz):
            var b = UInt8(((r >> UInt64((k % 8) * 8)) ^ UInt64(k * 31 + i * 17)) & 0xFF)
            buf.append(b)
            txt_buf.append(UInt8(32 + (Int(b) % 95)))

        var m = decode_cooked_mesh_slab(buf)
        var t = decode_texture_tail_slab(buf)
        var bvh = decode_bvh8_collider_slab(buf)
        var aud = decode_audio_pcm_slab(buf)
        var rig = decode_cooked_rig_slab(buf)
        var meta = parse_flmeta_bytes(buf)
        var b3 = parse_b3dm_glb_payload(buf, "test.b3dm")
        var dr = decode_draco_raw(buf)
        var wp = decode_webp(buf, maximum_size=128)
        var mp = inspect_mp4_bytes(buf)
        var smp = extract_mp4_sample(buf, mp, 0)
        var s_txt = String(unsafe_from_utf8=txt_buf)
        var ts = parse_3dtiles_tileset(s_txt)
        var dxf = parse_dxf(s_txt, "fuzz")

        var dv = DatagramView()
        dv.data_ptr = Int(buf.unsafe_ptr()) if len(buf) > 0 else 0
        dv.length = len(buf)
        var net_ok = chan.ingest_datagram(dv, Float64(i) * 16.0)
        keep(buf)
        var br = BitReader(buf)
        var q = br.read_quat32()

        var bits = UInt64(len(buf))
        if m[0] or t[0] or bvh[0] or aud[0] or rig[0] or meta[0]:
            bits ^= UInt64(1)
        if b3[0] or dr[0] or wp.width > 0 or mp.valid or net_ok:
            bits ^= UInt64(2)
        bits ^= UInt64(len(smp) + len(ts.nodes) + len(dxf.entities))
        if q.w >= 0.0:
            bits ^= UInt64(4)
        digest = (digest ^ bits) * UInt64(0x100000001B3)
    return digest


def test_fuzz_corpus_determinism_and_safety() raises:
    print("  [2/4] Deterministic Pure-Mojo decoder fuzz invariance (flpk/b3dm/draco/webp/mp4/dxf/net)...")
    var d1 = _fuzz_step_digest(UInt64(0xF11A7006), 32)
    var d2 = _fuzz_step_digest(UInt64(0xF11A7006), 32)
    var d3 = _fuzz_step_digest(UInt64(0x12345678), 32)
    assert_equal(d1, d2, "Same seed must yield identical fuzz digest")
    assert_true(d1 != d3, "Different seeds must produce distinct fuzz trajectories")


def test_stage3d_guest_host_v6_bridge_parity() raises:
    print("  [3/4] Stage3D <-> guest.mojo / _bridge.mojo / host.mojo v6 C-ABI parity...")
    assert_equal(Int(SKETCH_HOST_API_VERSION), 6)
    assert_true(size_of[SketchHostBridgeV6Ext]() > 0)
    assert_true(size_of[GuestStreamingStats]() == 11 * size_of[Int]())
    assert_true(compute_sketch_abi_layout_hash() != UInt64(0))

    # Exercise unbound guest proxy methods cleanly (must never crash and return safe defaults).
    var unbound = GuestStage3D("unbound_check", headless=True)
    assert_false(unbound.set_hdri("missing.hdr"))
    assert_false(unbound.set_clouds(0.5))
    assert_false(unbound.set_path_tracer(False))
    assert_equal(unbound.add_3dtiles_tileset("missing.json"), -1)
    assert_equal(unbound.add_virtual_mesh("missing.flvm"), -1)
    assert_equal(unbound.streaming_stats().tileset_count, 0)
    assert_equal(len(unbound.streaming_loaded_mesh_ids()), 0)
    assert_equal(len(unbound.resident_cluster_ids(0)), 0)
    assert_equal(unbound.set_lut3d_preset("neutral"), -1)
    assert_equal(unbound.export_web_tweaks_json(), "[]")
    assert_false(unbound.enable_audio())
    assert_equal(unbound.play_cycles("bd sd"), -1)
    assert_false(unbound.set_room_convolution())
    assert_false(unbound.set_surface_shader_params_by_id(0, ShaderParamBlock()))
    unbound.set_cdl_grade()
    unbound.clear_lut3d()
    unbound.clear_foliage_field()
    unbound.clear()

    # Exercise live SketchHostContext bridge v6_ext C-ABI vtable round-trips.
    var host = SketchHostContext("v6_bridge_host", width=320, height=240, headless=True)
    host._sync_bridge_addr()
    var br_opt = host.stage.app.resources.get_ptr[SketchHostBridgeResource]()
    assert_true(Bool(br_opt), "SketchHostBridgeResource must be registered on host")
    ref bridge = br_opt.value()[unsafe_offset=0].bridge
    assert_true(bridge.is_valid(), "SketchHostBridge with v6_ext must pass is_valid()")

    var ctx_addr = bridge.host_ctx_addr
    var st = GuestStreamingStats()
    bridge.v6_ext.streaming_stats(
        ctx_addr, Pointer[GuestStreamingStats, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=st)))
    )
    assert_equal(st.tileset_count, 0)
    assert_equal(st.virtual_mesh_count, 0)

    _ = bridge.v6_ext.set_clouds(ctx_addr, Float32(0.35), Vec3(4.0, 0.0, 2.0), Float32(2.0))
    _ = bridge.v6_ext.set_path_tracer(
        ctx_addr, Int32(0), 8, 2, Float32(2.8), Float32(10.0), Float32(0.02)
    )
    bridge.v6_ext.set_cdl_grade(
        ctx_addr, Vec3(1.0, 1.0, 1.0), Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), Int32(1)
    )
    bridge.v6_ext.clear_lut3d(ctx_addr)
    bridge.v6_ext.clear_foliage_field(ctx_addr)
    bridge.v6_ext.clear(ctx_addr)
    # The bridge callbacks borrow the raw host address until the final call.
    host.shutdown()


def test_behavior_scene_native_color_and_emission() raises:
    print("  [4/4] Native BehaviorScene.set_color / set_emission material mutation (non-noop)...")
    var stage = Stage3D("v6_behavior_check", width=320, height=240, headless=True)
    var base_mat = mat_pbr(Vec3(0.2, 0.2, 0.2), roughness=0.5)
    var h = stage.add(box(1.0, 1.0, 1.0), base_mat, name="hero")
    assert_true(h >= 0)
    var entity = stage.entity_of(h)
    var mr_before = stage.app.world.get_ptr[MeshRendererComponent](entity)
    assert_true(Bool(mr_before))
    var mat_id_0 = mr_before.value()[unsafe_offset=0].material_id

    var scene = BehaviorScene[False].native(stage)
    scene.set_color(h, Vec3(0.95, 0.15, 0.10))
    var mr_after_color = stage.app.world.get_ptr[MeshRendererComponent](entity)
    var mat_id_1 = mr_after_color.value()[unsafe_offset=0].material_id
    assert_true(mat_id_1 != mat_id_0, "BehaviorScene.set_color must update material_id on native Stage3D")

    scene.set_emission(h, Vec3(0.10, 0.85, 0.95))
    var mr_after_em = stage.app.world.get_ptr[MeshRendererComponent](entity)
    var mat_id_2 = mr_after_em.value()[unsafe_offset=0].material_id
    assert_true(mat_id_2 != mat_id_1, "BehaviorScene.set_emission must update material_id on native Stage3D")


def main() raises:
    print("============================================================")
    print(" Flint Engine v6 — Build / DX / CI / Fuzz / Bridge Parity")
    print("============================================================")
    test_perf_history_v6_metrics_and_judging()
    test_fuzz_corpus_determinism_and_safety()
    test_stage3d_guest_host_v6_bridge_parity()
    test_behavior_scene_native_color_and_emission()
    print("============================================================")
    print(" PASS: All v6 Build/DX/CI Mojo tests passed!")
    print("============================================================")
