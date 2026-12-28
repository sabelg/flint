"""Standalone Pure-Mojo 1.3 test suite for ThreeRT Scene-Packet Bridge,
CIELAB D65 ΔE76 perceptual scoring, 3-mode Hybrid RT rendering, and real Vulkan verification.
"""

from std.math import abs, sqrt
from std.testing import assert_equal, assert_true

from flint.render.mojo_to_wgsl import compile_mojo_shader_to_wgsl
from flint.render.mojo_shader_bundle import verify_wgsl_spirv_cross_target_parity
from flint.render.mojo_vulkan_exec import verify_spirv_module_on_vulkan
from flint.render.spirv_validate import validate_spirv_module
from flint.render.threert_hybrid_bridge import (
    MAT_CLEARCOAT,
    MAT_DIFFUSE,
    MAT_EMISSIVE,
    MAT_GLASS,
    MAT_METAL,
    PRIM_BOX,
    PRIM_GROUP,
    PRIM_SPHERE,
    PerceptualDiffReport,
    ScenePacketBuffer,
    ThreeMaterialSpec,
    ThreeRtBenchReport,
    ThreeSceneGraph,
    ThreeSceneNode,
    auto_exposure_ev100,
    build_threert_scene,
    compute_cielab_delta_e76,
    exposure_multiplier_from_ev100,
    format_threert_bench_json,
    linear_to_srgb_f64,
    pack_scene_graph_to_packet,
    parse_three_scene_json,
    render_threert_hybrid_hdr,
    render_threert_hybrid_with_temporal,
    render_threert_raster_hdr,
    render_threert_reference_hdr,
    rgb_linear_to_cielab_d65,
    run_threert_hybrid_benchmark,
    sample_threert_hybrid_compute_shader,
    srgb_to_linear_f64,
)


def _approx(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol


def _hdr_to_srgb(hdr: List[Float64], n_pix: Int, manual_exp: Float64) -> List[Float64]:
    var gain: Float64
    if manual_exp > 0.0:
        gain = manual_exp
    else:
        gain = exposure_multiplier_from_ev100(auto_exposure_ev100(hdr, n_pix))
    var out = List[Float64](capacity=n_pix * 3)
    for i in range(n_pix * 3):
        var v = max(0.0, hdr[i] * gain)
        var mapped = max(0.0, min(1.0, (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)))
        out.append(linear_to_srgb_f64(mapped))
    return out^


def test_1_cielab_d65_and_delta_e76() raises:
    # Exact white (100, 0, 0) & black (0, 0, 0)
    var lab_w = rgb_linear_to_cielab_d65(1.0, 1.0, 1.0)
    assert_true(_approx(lab_w[0], 100.0, 1e-4))
    assert_true(_approx(lab_w[1], 0.0, 1e-4))
    assert_true(_approx(lab_w[2], 0.0, 1e-4))

    var lab_k = rgb_linear_to_cielab_d65(0.0, 0.0, 0.0)
    assert_true(_approx(lab_k[0], 0.0, 1e-6))
    assert_true(_approx(lab_k[1], 0.0, 1e-6))
    assert_true(_approx(lab_k[2], 0.0, 1e-6))

    # Exact sRGB primary colors in CIELAB D65
    var lab_r = rgb_linear_to_cielab_d65(1.0, 0.0, 0.0)
    assert_true(_approx(lab_r[0], 53.2329, 0.05))
    assert_true(_approx(lab_r[1], 80.1093, 0.05))
    assert_true(_approx(lab_r[2], 67.2201, 0.05))

    var lab_g = rgb_linear_to_cielab_d65(0.0, 1.0, 0.0)
    assert_true(_approx(lab_g[0], 87.7370, 0.05))
    assert_true(_approx(lab_g[1], -86.1846, 0.05))
    assert_true(_approx(lab_g[2], 83.1812, 0.05))

    var lab_b = rgb_linear_to_cielab_d65(0.0, 0.0, 1.0)
    assert_true(_approx(lab_b[0], 32.3026, 0.05))
    assert_true(_approx(lab_b[1], 79.1967, 0.05))
    assert_true(_approx(lab_b[2], -107.8637, 0.05))

    # sRGB <-> Linear round-trip
    for i in range(11):
        var v = Float64(i) * 0.1
        assert_true(_approx(linear_to_srgb_f64(srgb_to_linear_f64(v)), v, 1e-6))

    # ΔE76(a, a) == 0.0 & brightness alignment test
    var img_a = List[Float64]()
    var img_dim = List[Float64]()
    for i in range(4):
        var r = 0.2 + 0.18 * Float64(i)
        var g = 0.35 + 0.10 * Float64(i)
        var b = 0.55 - 0.08 * Float64(i)
        img_a.append(r)
        img_a.append(g)
        img_a.append(b)
        # Half linear radiance -> dimmer sRGB
        img_dim.append(linear_to_srgb_f64(srgb_to_linear_f64(r) * 0.5))
        img_dim.append(linear_to_srgb_f64(srgb_to_linear_f64(g) * 0.5))
        img_dim.append(linear_to_srgb_f64(srgb_to_linear_f64(b) * 0.5))

    var self_diff = compute_cielab_delta_e76(img_a, img_a, 4)
    assert_true(_approx(self_diff.mean_delta_e76, 0.0, 1e-9))
    assert_true(_approx(self_diff.aligned_delta_e76, 0.0, 1e-9))
    assert_true(self_diff.psnr_db >= 99.0)

    var dim_diff = compute_cielab_delta_e76(img_dim, img_a, 4)
    assert_true(dim_diff.mean_delta_e76 > 8.0)
    assert_true(_approx(dim_diff.brightness_gain, 2.0, 1e-3))
    assert_true(dim_diff.aligned_delta_e76 < 1e-3)
    print(
        "[PASS] Test 1 CIELAB D65 & ΔE76 | White=(100,0,0) Red=(",
        lab_r[0], ",", lab_r[1], ",", lab_r[2],
        ") | raw_dE=", dim_diff.mean_delta_e76, " aligned_dE=", dim_diff.aligned_delta_e76,
    )


def test_2_json_parser_hierarchy_and_motion_vectors() raises:
    var js = String(
"""{
  "name": "mini_orrery_json",
  "cam_pos": [0.0, 2.0, 5.0],
  "cam_target": [0.0, 0.0, 0.0],
  "fov_deg": 45.0,
  "is_night_scene": false,
  "nodes": [
    {
      "name": "pivot",
      "type": "group",
      "pos": [1.0, 0.5, -1.0],
      "prev_pos": [0.8, 0.5, -1.0],
      "rot_y": 1.5707963267948966,
      "scale": [2.0, 1.0, 2.0]
    },
    {
      "name": "orb_child",
      "parent": 0,
      "type": "sphere",
      "pos": [1.0, 0.0, 0.0],
      "prev_pos": [0.9, 0.0, 0.0],
      "radius": 0.4,
      "color": [0.9, 0.6, 0.2],
      "metalness": 0.9,
      "roughness": 0.15
    },
    {
      "name": "neon_bar",
      "type": "box",
      "pos": [0.0, -0.5, 0.0],
      "size": [2.0, 0.4, 0.6],
      "emissive": [0.1, 0.9, 1.0],
      "emissive_intensity": 3.0
    }
  ]
}"""
    )
    var g = parse_three_scene_json(js)
    assert_equal(g.name, "mini_orrery_json")
    assert_equal(len(g.nodes), 3)
    assert_equal(g.nodes[0].prim_type, PRIM_GROUP)
    assert_equal(g.nodes[1].prim_type, PRIM_SPHERE)
    assert_equal(g.nodes[1].parent_idx, 0)
    assert_equal(g.nodes[1].material.mat_type, MAT_METAL)
    assert_equal(g.nodes[2].prim_type, PRIM_BOX)
    assert_equal(g.nodes[2].material.mat_type, MAT_EMISSIVE)

    var pkt = pack_scene_graph_to_packet(g, False)
    # Group is skipped; 2 renderable prims -> 160 B = 40 Float32
    assert_equal(pkt.prim_count, 2)
    assert_equal(pkt.packet_bytes, 160)
    assert_equal(len(pkt.prim_floats), 40)
    assert_equal(len(pkt.motion_vectors), 6)
    assert_equal(pkt.packet_hash.byte_length(), 16)

    # Child local (1,0,0) scaled by (2,1,2) -> (2,0,0), rotated +90 deg around Y -> (0, 0, -2),
    # plus parent pos (1, 0.5, -1) -> world (1.0, 0.5, -3.0)!
    assert_true(_approx(Float64(pkt.prim_floats[4]), 1.0, 1e-4))
    assert_true(_approx(Float64(pkt.prim_floats[5]), 0.5, 1e-4))
    assert_true(_approx(Float64(pkt.prim_floats[6]), -3.0, 1e-4))
    # Motion vector: parent moved +0.2 in X; child local moved +0.1 in X -> scaled +0.2 -> rotated to -0.2 in Z
    assert_true(_approx(Float64(pkt.motion_vectors[0]), 0.2, 1e-4))
    assert_true(_approx(Float64(pkt.motion_vectors[1]), 0.0, 1e-4))
    assert_true(_approx(Float64(pkt.motion_vectors[2]), -0.2, 1e-4))
    print(
        "[PASS] Test 2 JSON Parser + TRS Hierarchy + Motion Vectors | prims=",
        pkt.prim_count, " bytes=", pkt.packet_bytes, " hash=", pkt.packet_hash,
    )


def test_3_merged_material_bucketing_kaleido_orbs() raises:
    var g = build_threert_scene("kaleido_orbs")
    var pkt_unmerged = pack_scene_graph_to_packet(g, False)
    var pkt_merged = pack_scene_graph_to_packet(g, True)

    assert_equal(pkt_unmerged.prim_count, 19)
    assert_equal(pkt_merged.prim_count, 19)
    assert_equal(pkt_unmerged.draw_groups_before, 19)
    assert_equal(pkt_unmerged.draw_groups_after, 19)
    assert_equal(pkt_merged.draw_groups_before, 19)
    assert_equal(pkt_merged.draw_groups_after, 5)
    assert_true(pkt_merged.draw_groups_after < pkt_merged.draw_groups_before)
    assert_true(pkt_merged.merged)

    # Pixel-identical output: ΔE76 == 0.0 between unmerged and merged packets!
    var w = 32
    var h = 24
    var n_pix = w * h
    var hdr_u = render_threert_hybrid_hdr(g, pkt_unmerged, w, h, "full", "sobol", 4)
    var hdr_m = render_threert_hybrid_hdr(g, pkt_merged, w, h, "full", "sobol", 4)
    var srgb_u = _hdr_to_srgb(hdr_u, n_pix, g.manual_exposure)
    var srgb_m = _hdr_to_srgb(hdr_m, n_pix, g.manual_exposure)
    var diff = compute_cielab_delta_e76(srgb_u, srgb_m, n_pix)
    assert_true(_approx(diff.mean_delta_e76, 0.0, 1e-6))
    assert_true(diff.psnr_db >= 99.0)
    print(
        "[PASS] Test 3 --merged Material Bucketing (kaleido_orbs) | draw_groups ",
        pkt_merged.draw_groups_before, " -> ", pkt_merged.draw_groups_after,
        " | pixel ΔE76=", diff.mean_delta_e76,
    )


def test_4_all_four_canonical_scenes_hybrid_beats_raster() raises:
    var scenes = List[String]()
    scenes.append(String("porcelain_gallery"))
    scenes.append(String("solar_orrery"))
    scenes.append(String("neon_circuit"))
    scenes.append(String("kaleido_orbs"))

    print("  --- 4-Scene ThreeRT Hybrid RT vs Plain Raster Benchmark (32x24, 32-SPP Reference) ---")
    for i in range(len(scenes)):
        var sname = scenes[i]
        var use_merge = sname == "kaleido_orbs"
        var rep = run_threert_hybrid_benchmark(
            sname, 32, 24, use_merge, "full", "sobol", False
        )
        assert_true(rep.ok)
        assert_true(rep.wgsl_ok)
        assert_true(rep.spirv_valid)
        assert_true(rep.hybrid_delta_e76 < rep.raster_delta_e76)
        assert_true(rep.delta_e_improvement_ratio > 1.25)
        assert_true(rep.hybrid_psnr_db > rep.raster_psnr_db)
        var js = format_threert_bench_json(rep)
        assert_true(sname in js)
        assert_true('"hybrid_delta_e76":' in js)
        assert_true('"ok": true' in js)
        print(
            "  Scene=", rep.scene_name,
            " | prims=", rep.prim_count,
            " groups=", rep.draw_groups_before, "->", rep.draw_groups_after,
            " | Raster ΔE76=", rep.raster_delta_e76,
            " | Hybrid ΔE76=", rep.hybrid_delta_e76,
            " | Gain=", rep.delta_e_improvement_ratio, "x",
            " | PSNR ", rep.raster_psnr_db, " -> ", rep.hybrid_psnr_db, " dB",
        )
    print("[PASS] Test 4 All 4 Canonical Scenes: Hybrid RT beats Plain Raster on every scene")


def test_5_sobol_vs_random_and_half_vs_full_ray_scale() raises:
    var g = build_threert_scene("porcelain_gallery")
    var pkt = pack_scene_graph_to_packet(g, False)
    var w = 32
    var h = 24
    var n_pix = w * h

    var ref_hdr = render_threert_reference_hdr(g, pkt, w, h, 32)
    var ref_srgb = _hdr_to_srgb(ref_hdr, n_pix, g.manual_exposure)
    var raster_hdr = render_threert_raster_hdr(g, pkt, w, h)
    var raster_srgb = _hdr_to_srgb(raster_hdr, n_pix, g.manual_exposure)

    # Low-SPP (2 spp) Sobol vs PCG Random variance/error check
    var sobol_hdr = render_threert_hybrid_hdr(g, pkt, w, h, "full", "sobol", 2)
    var rand_hdr = render_threert_hybrid_hdr(g, pkt, w, h, "full", "random", 2)
    var sobol_srgb = _hdr_to_srgb(sobol_hdr, n_pix, g.manual_exposure)
    var rand_srgb = _hdr_to_srgb(rand_hdr, n_pix, g.manual_exposure)
    var d_sobol = compute_cielab_delta_e76(sobol_srgb, ref_srgb, n_pix)
    var d_rand = compute_cielab_delta_e76(rand_srgb, ref_srgb, n_pix)
    var d_raster = compute_cielab_delta_e76(raster_srgb, ref_srgb, n_pix)

    # Sobol low-discrepancy strictly beats PCG random at 2 SPP and crushes raster
    assert_true(d_sobol.mean_delta_e76 < d_rand.mean_delta_e76)
    assert_true(d_sobol.mean_delta_e76 < d_raster.mean_delta_e76)

    # Half vs Full ray-scale check: both modes must strongly beat plain raster
    # and stay within tight perceptual agreement (bilateral upsample also denoises smooth walls!)
    var full_hdr = render_threert_hybrid_hdr(g, pkt, w, h, "full", "sobol", 6)
    var half_hdr = render_threert_hybrid_hdr(g, pkt, w, h, "half", "sobol", 6)
    var full_srgb = _hdr_to_srgb(full_hdr, n_pix, g.manual_exposure)
    var half_srgb = _hdr_to_srgb(half_hdr, n_pix, g.manual_exposure)
    var d_full = compute_cielab_delta_e76(full_srgb, ref_srgb, n_pix)
    var d_half = compute_cielab_delta_e76(half_srgb, ref_srgb, n_pix)
    var d_half_vs_full = compute_cielab_delta_e76(half_srgb, full_srgb, n_pix)
    assert_true(d_full.mean_delta_e76 < d_raster.mean_delta_e76)
    assert_true(d_half.mean_delta_e76 < d_raster.mean_delta_e76)
    assert_true(abs(d_full.mean_delta_e76 - d_half.mean_delta_e76) < 4.0)
    assert_true(d_half_vs_full.mean_delta_e76 > 0.05)  # half & full are genuinely distinct ray grids
    print(
        "[PASS] Test 5 Sobol vs Random & Half vs Full | sobol_2spp ΔE=", d_sobol.mean_delta_e76,
        " rand_2spp ΔE=", d_rand.mean_delta_e76,
        " | full ΔE=", d_full.mean_delta_e76, " half ΔE=", d_half.mean_delta_e76,
        " half_vs_full ΔE=", d_half_vs_full.mean_delta_e76,
        " raster ΔE=", d_raster.mean_delta_e76,
    )


def test_6_night_scene_exposure_neon_circuit() raises:
    var g = build_threert_scene("neon_circuit")
    assert_true(g.is_night_scene)
    assert_true(_approx(g.manual_exposure, 0.0, 1e-9))

    var pkt = pack_scene_graph_to_packet(g, False)
    var w = 32
    var h = 24
    var n_pix = w * h
    var ref_hdr = render_threert_reference_hdr(g, pkt, w, h, 32)
    var hybrid_hdr = render_threert_hybrid_hdr(g, pkt, w, h, "full", "sobol", 6)
    var raster_hdr = render_threert_raster_hdr(g, pkt, w, h)

    var ev100_ref = auto_exposure_ev100(ref_hdr, n_pix)
    var auto_gain = exposure_multiplier_from_ev100(ev100_ref)
    # Night scene has dim average luminance -> auto exposure lifts brightness (gain > 1.0)
    assert_true(auto_gain > 1.0)

    # Compare auto-exposure (0.0) vs manual fixed exposure (1.0)
    var srgb_auto_h = _hdr_to_srgb(hybrid_hdr, n_pix, 0.0)
    var srgb_auto_ref = _hdr_to_srgb(ref_hdr, n_pix, 0.0)
    var srgb_auto_r = _hdr_to_srgb(raster_hdr, n_pix, 0.0)
    var d_auto_h = compute_cielab_delta_e76(srgb_auto_h, srgb_auto_ref, n_pix)
    var d_auto_r = compute_cielab_delta_e76(srgb_auto_r, srgb_auto_ref, n_pix)

    var srgb_man_h = _hdr_to_srgb(hybrid_hdr, n_pix, 1.0)
    var srgb_man_ref = _hdr_to_srgb(ref_hdr, n_pix, 1.0)
    var srgb_man_r = _hdr_to_srgb(raster_hdr, n_pix, 1.0)
    var d_man_h = compute_cielab_delta_e76(srgb_man_h, srgb_man_ref, n_pix)
    var d_man_r = compute_cielab_delta_e76(srgb_man_r, srgb_man_ref, n_pix)

    # Mean sRGB brightness is lifted by auto-exposure relative to manual=1.0
    var mean_auto: Float64 = 0.0
    var mean_man: Float64 = 0.0
    for i in range(n_pix * 3):
        mean_auto += srgb_auto_ref[i]
        mean_man += srgb_man_ref[i]
    mean_auto /= Float64(n_pix * 3)
    mean_man /= Float64(n_pix * 3)
    assert_true(mean_auto > mean_man)
    assert_true(d_man_h.mean_delta_e76 < d_auto_h.mean_delta_e76)
    assert_true(d_auto_h.mean_delta_e76 < d_auto_r.mean_delta_e76)
    assert_true(d_man_h.mean_delta_e76 < d_man_r.mean_delta_e76)
    print(
        "[PASS] Test 6 Night-Scene Exposure (neon_circuit) | EV100=", ev100_ref,
        " auto_gain=", auto_gain,
        " | mean_luma auto=", mean_auto, " manual=", mean_man,
        " | Hybrid ΔE auto=", d_auto_h.mean_delta_e76, " manual=", d_man_h.mean_delta_e76,
    )


def test_7_motion_vector_temporal_reprojection_solar_orrery() raises:
    var g = build_threert_scene("solar_orrery")
    var pkt = pack_scene_graph_to_packet(g, False)
    var w = 32
    var h = 24
    var n_pix = w * h

    # Verify non-zero hierarchical motion vectors on orbiting planets & moon
    var dyn_prims = 0
    for i in range(pkt.prim_count):
        var mag = (
            abs(Float64(pkt.motion_vectors[i * 3 + 0]))
            + abs(Float64(pkt.motion_vectors[i * 3 + 1]))
            + abs(Float64(pkt.motion_vectors[i * 3 + 2]))
        )
        if mag > 1e-4:
            dyn_prims += 1
    assert_true(dyn_prims >= 3)

    var tres = render_threert_hybrid_with_temporal(g, pkt, w, h, "full", "sobol", 4)
    assert_true(tres.reprojected_pixels > 0)
    assert_true(tres.dynamic_reprojected_pixels > 0)

    var ref_hdr = render_threert_reference_hdr(g, pkt, w, h, 32)
    var ref_srgb = _hdr_to_srgb(ref_hdr, n_pix, g.manual_exposure)
    var f0_srgb = _hdr_to_srgb(tres.hdr_frame0, n_pix, g.manual_exposure)
    var acc_srgb = _hdr_to_srgb(tres.hdr_accum, n_pix, g.manual_exposure)
    var d_f0 = compute_cielab_delta_e76(f0_srgb, ref_srgb, n_pix)
    var d_acc = compute_cielab_delta_e76(acc_srgb, ref_srgb, n_pix)

    # 2-frame motion-vector temporal accumulation strictly reduces single-frame ΔE76
    assert_true(d_acc.mean_delta_e76 < d_f0.mean_delta_e76)
    print(
        "[PASS] Test 7 Motion-Vector Temporal Reprojection (solar_orrery) | dyn_prims=",
        dyn_prims, " reproj_px=", tres.reprojected_pixels,
        " dyn_reproj_px=", tres.dynamic_reprojected_pixels,
        " disocc_px=", tres.disoccluded_pixels,
        " | 1-frame ΔE=", d_f0.mean_delta_e76, " 2-frame accum ΔE=", d_acc.mean_delta_e76,
    )


def test_8_mojo_compute_shader_wgsl_spirv_and_real_vulkan() raises:
    var src = sample_threert_hybrid_compute_shader()
    var wgsl_res = compile_mojo_shader_to_wgsl(src, 3)
    assert_true(wgsl_res.ok)
    assert_equal(len(wgsl_res.errors), 0)
    assert_true("@compute @workgroup_size(8, 8, 1)" in wgsl_res.wgsl)
    assert_true("var<storage, read> prims: array<vec4<f32>>;" in wgsl_res.wgsl)
    assert_true("var<storage, read_write> out_rgba: array<vec4<f32>>;" in wgsl_res.wgsl)

    var parity = verify_wgsl_spirv_cross_target_parity(
        wgsl_res.entry_points,
        wgsl_res.uniforms_emitted,
        wgsl_res.ok,
        wgsl_res.primary_uniform_bytes,
        wgsl_res.uses_texture_sampler,
        wgsl_res.uses_workgroup_mem,
        wgsl_res.wgsl,
    )
    assert_true(parity.spirv_ok)
    assert_true(parity.spirv_valid)
    assert_true(parity.parity_ok)
    assert_true(parity.spirv_words > 100)
    assert_true(parity.spirv_body_ops > 20)

    var spv_val = validate_spirv_module(parity.primary_spirv_words)
    assert_true(spv_val.valid)
    assert_equal(len(spv_val.errors), 0)

    # Real NVIDIA GB10 Vulkan hardware verification via vkCreateComputePipelines!
    var vk_rep = verify_spirv_module_on_vulkan(parity.primary_spirv_words, "compute", "cs_main")
    assert_true(vk_rep.vulkan_available)
    assert_true(vk_rep.module_created)
    assert_true(vk_rep.pipeline_created)
    assert_true(vk_rep.parity_ok)

    # Also verify full end-to-end benchmark call with verify_vulkan=True
    var bench = run_threert_hybrid_benchmark(
        "porcelain_gallery", 32, 24, False, "full", "sobol", True
    )
    assert_true(bench.ok)
    assert_true(bench.vk_verified)
    assert_true(bench.vk_parity_ok)
    assert_true(bench.vk_device.byte_length() > 0)
    print(
        "[PASS] Test 8 Pure-Mojo @compute(8,8,1) -> WGSL(-O3) -> SPIR-V 1.5 -> Real Vulkan | words=",
        parity.spirv_words, " body_ops=", parity.spirv_body_ops,
        " | vk_device=", vk_rep.device_name,
        " | pipeline_created=", vk_rep.pipeline_created,
    )


def main() raises:
    test_1_cielab_d65_and_delta_e76()
    test_2_json_parser_hierarchy_and_motion_vectors()
    test_3_merged_material_bucketing_kaleido_orbs()
    test_4_all_four_canonical_scenes_hybrid_beats_raster()
    test_5_sobol_vs_random_and_half_vs_full_ray_scale()
    test_6_night_scene_exposure_neon_circuit()
    test_7_motion_vector_temporal_reprojection_solar_orrery()
    test_8_mojo_compute_shader_wgsl_spirv_and_real_vulkan()
    print("ALL 8 THREERT HYBRID BRIDGE TESTS PASSED!")
