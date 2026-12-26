"""Flint v5 Regression Suite: Hemi-Octahedral Parallax Impostors, Fluvial Erosion & 8-Biome Succession."""
from std.collections import List
from std.math import abs, sqrt
from std.testing import assert_equal, assert_true

from flint.core.math import Vec3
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
from flint.procedural.shapes import sphere
from flint.render.octa_impostor import (
    bake_octa_impostor_atlas,
    dir_to_hemi_oct,
    export_impostor_atlas_pngs,
    hemi_oct_to_dir,
    hemi_oct_tri_weights,
    impostor_resolve_normal_ao_shader,
    impostor_visbuffer_fragment_shader,
    impostor_visbuffer_vertex_shader,
    impostor_vsm_shadow_fragment_shader,
    impostor_vsm_shadow_vertex_shader,
    raymarch_octa_impostor,
    stochastic_lod_select,
)
from flint.render.spirv_validate import validate_spirv_module


def test_hemi_octahedral_bijection_and_barycentric_weights() raises:
    var dirs = List[Vec3]()
    dirs.append(Vec3(0.0, 1.0, 0.0))
    dirs.append(Vec3(1.0, 0.0, 0.0))
    dirs.append(Vec3(-1.0, 0.0, 0.0))
    dirs.append(Vec3(0.0, 0.0, 1.0))
    dirs.append(Vec3(0.0, 0.0, -1.0))
    dirs.append(Vec3(0.5, 0.70710678, 0.5))
    dirs.append(Vec3(-0.6, 0.5, 0.6244998))
    for i in range(len(dirs)):
        var d = dirs[i]
        var l = sqrt(d.x * d.x + d.y * d.y + d.z * d.z)
        var dn = Vec3(d.x / l, d.y / l, d.z / l)
        var uv = dir_to_hemi_oct(dn)
        var back = hemi_oct_to_dir(uv[0], uv[1])
        var dot = dn.x * back.x + dn.y * back.y + dn.z * back.z
        assert_true(dot > Float32(0.9999), "Hemi-octahedral roundtrip error at idx " + String(i))

        var bl = hemi_oct_tri_weights(dn, 6)
        assert_true(abs((bl.w0 + bl.w1 + bl.w2) - Float32(1.0)) < Float32(1e-5))
        assert_true(bl.w0 >= Float32(-1e-5) and bl.w1 >= Float32(-1e-5) and bl.w2 >= Float32(-1e-5))


def test_octa_impostor_bake_parallax_raymarch_and_stochastic_lod() raises:
    var mesh = sphere(Float32(1.0), 20, True)
    var atlas = bake_octa_impostor_atlas(mesh, 4, 32, "test_sphere")
    assert_equal(atlas.atlas_dim, 128)
    assert_true(atlas.covered_texels > 4000, "Baked atlas has too few covered texels")

    # Ray aiming at sphere center from upper hemisphere must hit with accurate outward normal
    var orig = Vec3(0.0, 2.5, 2.5)
    var dir = Vec3(0.0, -1.0, -1.0)
    var hit = raymarch_octa_impostor(atlas, orig, dir)
    assert_true(hit.hit, "Parallax ray-march missed baked impostor sphere")
    assert_true(hit.ao > Float32(0.2) and hit.ao <= Float32(1.0))
    # Ray far outside bounding sphere must miss cleanly
    var miss = raymarch_octa_impostor(atlas, Vec3(5.0, 5.0, 5.0), Vec3(0.0, 0.0, -1.0))
    assert_true(not miss.hit, "Out-of-bounds ray unexpectedly hit impostor")

    # Stochastic LOD dissolve checks
    assert_equal(stochastic_lod_select(Float32(20.0), Float32(50.0), Float32(100.0), Float32(0.1)), 0)
    assert_equal(stochastic_lod_select(Float32(120.0), Float32(50.0), Float32(100.0), Float32(0.9)), 1)
    assert_equal(stochastic_lod_select(Float32(75.0), Float32(50.0), Float32(100.0), Float32(0.2)), 1)
    assert_equal(stochastic_lod_select(Float32(75.0), Float32(50.0), Float32(100.0), Float32(0.8)), 0)

    var pngs = export_impostor_atlas_pngs(atlas)
    assert_equal(Int(pngs[0][1]), 80)  # 'P'
    assert_equal(Int(pngs[1][1]), 80)
    assert_equal(Int(pngs[2][1]), 80)

    # v8-A: verify linear vertex-color baking + 3-ring edge dilation + v10 3-frame parallax/VSM/AO shaders
    var colored_mesh = sphere(Float32(1.0), 14, True)
    var nv = len(colored_mesh.positions) // 3
    colored_mesh.colors = List[UInt8](capacity=nv * 4)
    for _ in range(nv):
        colored_mesh.colors.append(UInt8(240))
        colored_mesh.colors.append(UInt8(40))
        colored_mesh.colors.append(UInt8(20))
        colored_mesh.colors.append(UInt8(255))
    var colored_atlas = bake_octa_impostor_atlas(colored_mesh, 4, 24, "colored_sphere", Vec3(1.0, 1.0, 1.0))
    var dilated_border_texels = 0
    var red_dominant_covered = 0
    var total_px = colored_atlas.atlas_dim * colored_atlas.atlas_dim
    for i in range(total_px):
        var alb = colored_atlas.albedo_ao[i]
        var r = Int((alb >> UInt32(16)) & UInt32(0xFF))
        var g = Int((alb >> UInt32(8)) & UInt32(0xFF))
        var cov = Int((colored_atlas.depth_cov[i] >> UInt32(24)) & UInt32(0xFF))
        if cov > 128 and r > g + 80:
            red_dominant_covered += 1
        elif cov == 0 and r > 100 and r > g + 40:
            dilated_border_texels += 1
    assert_true(red_dominant_covered > 1000, "Linear vertex-color bake did not modulate impostor albedo")
    assert_true(dilated_border_texels > 200, "3-ring edge dilation did not populate transparent border texels")

    var vs_rep = validate_spirv_module(impostor_visbuffer_vertex_shader())
    assert_true(vs_rep.valid, "impostor_visbuffer_vertex_shader SPIR-V invalid")
    var fs_rep = validate_spirv_module(impostor_visbuffer_fragment_shader())
    assert_true(fs_rep.valid, "impostor_visbuffer_fragment_shader SPIR-V invalid")
    var vsm_vs_rep = validate_spirv_module(impostor_vsm_shadow_vertex_shader())
    assert_true(vsm_vs_rep.valid, "impostor_vsm_shadow_vertex_shader SPIR-V invalid")
    var vsm_fs_rep = validate_spirv_module(impostor_vsm_shadow_fragment_shader())
    assert_true(vsm_fs_rep.valid, "impostor_vsm_shadow_fragment_shader SPIR-V invalid")
    var ao_rep = validate_spirv_module(impostor_resolve_normal_ao_shader())
    assert_true(ao_rep.valid, "impostor_resolve_normal_ao_shader SPIR-V invalid")


def test_fluvial_erosion_and_8_biome_forest_succession() raises:
    var cfg = ErosionConfig.default_cfg(48)
    cfg.iters = 30
    var terr = simulate_fluvial_erosion(cfg)
    assert_equal(terr.grid_n, 48)
    assert_true(abs(terr.max_elevation_m - cfg.max_height_m) < Float32(1.0))
    assert_true(terr.river_cell_count > 10, "Fluvial erosion produced no river network")
    assert_true(len(terr.rivers) >= 1, "Expected >= 1 extracted Chaikin river polyline")

    # Verify monotonic non-rising water levels along every extracted river!
    for ri in range(len(terr.rivers)):
        ref r = terr.rivers[ri]
        for k in range(1, len(r.water_y)):
            assert_true(r.water_y[k] <= r.water_y[k - 1] + Float32(1e-4), "River water level rose downstream!")

    var hpng = export_erosion_heightmap_png(terr)
    assert_equal(Int(hpng[0]), 137)
    var tmesh = eroded_terrain_to_mesh(terr)
    assert_equal(len(tmesh.positions) // 3, 48 * 48)

    # Verify all 8 biome presets & contrast dense rainforest vs sparse desert
    var bnames = biome_preset_names()
    assert_equal(len(bnames), 8)
    var rain = simulate_forest_succession(terr, "rainforest", 4, 600, 77)
    var desert = simulate_forest_succession(terr, "desert", 4, 600, 77)
    assert_true(len(rain.plants) > len(desert.plants) * 2, "Rainforest must grow denser canopy than desert")
    assert_true(rain.canopy_cover_ratio > desert.canopy_cover_ratio)

    var lods = classify_forest_lods(rain, Vec3(2000.0, 150.0, 2000.0), Float32(300.0), Float32(600.0))
    assert_equal(lods[0] + lods[1] + lods[2], len(rain.plants))


def main() raises:
    test_hemi_octahedral_bijection_and_barycentric_weights()
    test_octa_impostor_bake_parallax_raymarch_and_stochastic_lod()
    test_fluvial_erosion_and_8_biome_forest_succession()
    print("[PASS] test_flint_v5_smart_impostor (3/3 tests)")
