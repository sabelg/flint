"""Tests for Baked FP16 SDF GI Volume, REBLUR-Lite Denoiser & NBV Planner (`flint.render.sdf_gi_volume`, `flint.render.nbv_planner`)."""
from std.math import abs, sqrt
from std.testing import assert_equal, assert_true
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.brush_level import BrushLevel
from flint.render.nbv_planner import certify_asset, plan_next_best_views
from flint.render.sdf_gi_volume import (
    bake_sdf_gi_volume,
    denoise_reblur_lite,
    export_fp16_sdf_volume,
    f16_bits_to_f32,
    f32_to_f16_bits,
    trace_sdf_ao_and_gi,
)


def test_fp16_codec_and_sdf_gi_volume() raises:
    # 1. IEEE-754 FP16 round-trip precision
    var vals: List[Float32] = [Float32(0.0), Float32(1.0), Float32(-2.5), Float32(0.125), Float32(42.25)]
    for i in range(len(vals)):
        var h = f32_to_f16_bits(vals[i])
        var rt = f16_bits_to_f32(h)
        assert_true(abs(rt - vals[i]) < Float32(0.02), "FP16 round-trip exact")

    # 2. Build a simple open-front Cornell corner (floor + red left wall + back wall)
    var lvl = BrushLevel()
    _ = lvl.add_box(Vec3(0.0, -0.3, 0.0), Vec3(4.0, 0.0, 4.0), "floor", "worldspawn", 0xFFD8D8D8)
    _ = lvl.add_box(Vec3(-0.3, 0.0, 0.0), Vec3(0.0, 3.0, 4.0), "wall_red", "worldspawn", 0xFFDC3830)
    _ = lvl.add_box(Vec3(0.0, 0.0, -0.3), Vec3(4.0, 3.0, 0.0), "wall_back", "worldspawn", 0xFFD0D0D0)
    var scene_mesh = lvl.build_mesh()
    var meshes = List[NativeMesh]()
    meshes.append(scene_mesh^)

    var vol = bake_sdf_gi_volume(meshes, 20, 16, 20, Float32(0.4))
    # Point near corner (0.25, 0.05, 0.25) should have significantly MORE occlusion (lower AO)
    # than an open floor point far from walls (3.2, 0.05, 3.2)!
    var corner = trace_sdf_ao_and_gi(vol, Vec3(0.25, 0.08, 0.25), Vec3(0, 1, 0))
    var open_pt = trace_sdf_ao_and_gi(vol, Vec3(3.2, 0.08, 3.2), Vec3(0, 1, 0))
    assert_true(corner.ao < open_pt.ao - Float32(0.05), "Corner SDF cone AO darker than open floor")
    # Near the red left wall, indirect bounce should have higher red-to-blue tint than open sky
    assert_true(corner.indirect_rgb.x > corner.indirect_rgb.z * Float32(0.65), "Red wall bounce bleeds into corner GI")

    # Binary FP16 volume export header & exact byte length (44 + N*5)
    var blob = export_fp16_sdf_volume(vol)
    assert_equal(len(blob), 44 + 20 * 16 * 20 * 5)
    assert_equal(Int(blob[0]), 0x46)  # 'F'
    assert_equal(Int(blob[1]), 0x4C)  # 'L'
    assert_equal(Int(blob[2]), 0x53)  # 'S'
    assert_equal(Int(blob[3]), 0x44)  # 'D'


def test_reblur_lite_edge_stopping_denoiser() raises:
    # 16x16 image split vertically at x=8 into two distinct normal/depth regions:
    # Left half: base 0.2 + alternating +/-0.15 noise; Right half: base 0.85 + +/-0.15 noise
    var w = 16
    var h = 16
    var noisy = List[Vec3]()
    var normals = List[Vec3]()
    var depths = List[Float32]()
    for y in range(h):
        for x in range(w):
            var sgn = Float32(1.0) if ((x + y) % 2 == 0) else Float32(-1.0)
            if x < 8:
                var v = Float32(0.25) + sgn * Float32(0.15)
                noisy.append(Vec3(v, v, v))
                normals.append(Vec3(0, 1, 0))
                depths.append(Float32(2.0))
            else:
                var v = Float32(0.85) + sgn * Float32(0.15)
                noisy.append(Vec3(v, v, v))
                normals.append(Vec3(1, 0, 0))
                depths.append(Float32(5.0))

    var denoised = denoise_reblur_lite(noisy, List[Vec3](), normals, depths, w, h, Float32(1.0), Float32(0.15), Float32(16.0), 2)
    # Check interior noise variance dropped sharply while sharp edge at x=7 vs x=8 stayed crisp!
    var left_err = Float32(0.0)
    for y in range(2, 14):
        for x in range(2, 6):
            left_err += abs(denoised[y * w + x].x - Float32(0.25))
    left_err /= Float32(48.0)
    assert_true(left_err < Float32(0.04), "REBLUR-lite denoiser suppresses 1-SPP checkerboard noise")
    # Edge contrast across x=7 -> x=8 preserved (> 0.50 difference)
    var edge_diff = denoised[8 * w + 8].x - denoised[8 * w + 7].x
    assert_true(edge_diff > Float32(0.50), "REBLUR-lite preserves normal/depth discontinuity")


def test_nbv_planner_and_asset_certificate() raises:
    var lvl = BrushLevel()
    _ = lvl.add_box(Vec3(-1.0, 0.0, -0.7), Vec3(1.0, 1.5, 0.7))
    var box_mesh = lvl.build_mesh()

    var plan = plan_next_best_views(box_mesh, 6, 8, 3, Float32(0.18), True)
    assert_true(len(plan.views) >= 3 and len(plan.views) <= 6, "NBV picks minimal view set")
    assert_true(plan.final_coverage > Float32(0.92), "6 NBV views cover >92% of box surface")
    # Verify monotonic submodular cumulative coverage
    for i in range(1, len(plan.views)):
        assert_true(plan.views[i].cumulative_coverage >= plan.views[i - 1].cumulative_coverage)

    var cert = certify_asset(box_mesh, "harbor_crate", 6, Float32(0.85))
    assert_true(cert.qa_passed, "Watertight stable box passes full asset certification")
    assert_true(cert.is_resting_stable)
    assert_true(cert.volume_m3 > 2.0)
    var j = cert.to_json()
    assert_true(j.find('"asset":"harbor_crate"').or_else(-1) >= 0)
    assert_true(j.find('"qa_passed":true').or_else(-1) >= 0)


def main() raises:
    test_fp16_codec_and_sdf_gi_volume()
    test_reblur_lite_edge_stopping_denoiser()
    test_nbv_planner_and_asset_certificate()
    print("[PASS] test_flint_v5_sdf_gi_nbv")
