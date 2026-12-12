"""Flint v5 HyPBR Capabilities Regression Suite (`tests/test_flint_v5_hypbr.mojo`).

Verifies:
1. Expanded 50-material Agent PBR Atlas across all 6 new periodic generator families,
   CI PBR verification gate (`verify_pbr_set`), agent search, object recommendation, and `llms.txt`.
2. Texture-space 6-channel physical weathering (`mossy`, `rusty`, `rain`) + packed `weather_mask`.
3. Substance/Unreal-style HeightLerp, Cavity, and Linear A×B material blending.
4. Multi-map PNG bundle export (`albedo`, `normal_gl`, `normal_dx`, `orm`, `height`, `bent_normal`, `aux`, `weather_mask`, `material.json`).
"""
from std.collections import List
from std.testing import assert_equal, assert_true

from flint.platform.os import read_bytes
from flint.procedural.pbr_atlas import (
    export_pbr_atlas_llms_txt,
    export_pbr_bundle,
    get_pbr_atlas,
    recommend_pbr_for_object,
    search_pbr_atlas,
    synthesize_atlas_material,
    verify_pbr_set,
)
from flint.procedural.pbr_blend import (
    PBR_BLEND_CAVITY,
    PBR_BLEND_HEIGHT,
    PBR_BLEND_LINEAR,
    blend_pbr_materials,
)
from flint.procedural.pbr_weather import (
    apply_pbr_weathering,
    list_weather_presets,
    pbr_weather_preset,
)


def _mean_luma(pixels: List[UInt32]) -> Float32:
    var acc = Float32(0.0)
    for i in range(len(pixels)):
        var px = pixels[i]
        var r = Float32((px >> UInt32(16)) & UInt32(0xFF)) / Float32(255.0)
        var g = Float32((px >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
        var b = Float32(px & UInt32(0xFF)) / Float32(255.0)
        acc += Float32(0.2126) * r + Float32(0.7152) * g + Float32(0.0722) * b
    return acc / Float32(max(1, len(pixels)))


def _mean_metallic(orm_pixels: List[UInt32]) -> Float32:
    var acc = Float32(0.0)
    for i in range(len(orm_pixels)):
        acc += Float32(orm_pixels[i] & UInt32(0xFF)) / Float32(255.0)
    return acc / Float32(max(1, len(orm_pixels)))


def _assert_valid_png(path: String) raises:
    var raw = read_bytes(path)
    assert_true(len(raw) > 64)
    assert_equal(raw[0], UInt8(0x89))
    assert_equal(raw[1], UInt8(0x50))  # P
    assert_equal(raw[2], UInt8(0x4E))  # N
    assert_equal(raw[3], UInt8(0x47))  # G


def test_pbr_atlas_50_materials_and_verify() raises:
    var atlas = get_pbr_atlas()
    assert_equal(len(atlas), 50)

    # Synthesize & CI-verify one flagship material from every new periodic family
    var samples = List[String]()
    samples.append("diamond_tread_plate")
    samples.append("hardops_plate")
    samples.append("calacatta_gold_marble")
    samples.append("herringbone_parquet")
    samples.append("mossy_forest_litter")
    samples.append("asphalt_road_worn")

    for i in range(len(samples)):
        var pbr = synthesize_atlas_material(samples[i], 64, UInt32(101 + i * 13))
        var vrep = verify_pbr_set(pbr)
        assert_true(vrep.passed)
        assert_true(vrep.seam_ok)
        assert_true(vrep.normals_unit_ok)
        assert_true(vrep.albedo_physical_ok)
        assert_true(vrep.orm_valid_ok)

    var marble_hits = search_pbr_atlas("marble", 5)
    assert_true(len(marble_hits) >= 2)
    assert_true(marble_hits[0].id == "calacatta_gold_marble" or marble_hits[0].id == "nero_marquina_marble")

    var counter_recs = recommend_pbr_for_object("kitchen counter", "", 5)
    assert_true(len(counter_recs) >= 1)

    var llms = export_pbr_atlas_llms_txt()
    assert_true(llms.byte_length() > 4000)


def test_pbr_6channel_weathering_and_mask() raises:
    assert_equal(len(list_weather_presets()), 7)

    # 1. Rain on travertine: darkens porous albedo & lowers roughness
    var stone = synthesize_atlas_material("travertine_porous_stone", 64, 101)
    var stone_luma_0 = _mean_luma(stone.albedo.pixels)
    var stone_r_0 = stone.mean_roughness_after_aa
    var rained = apply_pbr_weathering(stone, pbr_weather_preset("rain"))
    var v_rain = verify_pbr_set(rained.pbr)
    assert_true(v_rain.passed)
    assert_true(_mean_luma(rained.pbr.albedo.pixels) < stone_luma_0)
    assert_true(rained.pbr.mean_roughness_after_aa < stone_r_0)
    assert_true(rained.mean_wet > Float32(0.25))

    # 2. Rust on diamond tread plate: reduces metallic & raises roughness
    var steel = synthesize_atlas_material("diamond_tread_plate", 64, 202)
    var m0 = _mean_metallic(steel.orm.pixels)
    var r0 = steel.mean_roughness_after_aa
    var rusted = apply_pbr_weathering(steel, pbr_weather_preset("rusty"))
    var v_rust = verify_pbr_set(rusted.pbr)
    assert_true(v_rust.passed)
    assert_true(_mean_metallic(rusted.pbr.orm.pixels) < m0)
    assert_true(rusted.pbr.mean_roughness_after_aa > r0)
    assert_true(rusted.mean_dirt_rust > Float32(0.20))

    # 3. Mossy on ashlar limestone: non-zero moss mask & zero wrap seam
    var wall = synthesize_atlas_material("ashlar_limestone", 64, 303)
    var mossy = apply_pbr_weathering(wall, pbr_weather_preset("mossy"))
    assert_true(verify_pbr_set(mossy.pbr).passed)
    assert_true(mossy.mean_moss > Float32(0.15))


def test_pbr_heightlerp_and_cavity_blend() raises:
    var brick = synthesize_atlas_material("red_brick_aged", 64, 101)
    var moss = synthesize_atlas_material("mossy_forest_litter", 64, 211)

    var h_blend = blend_pbr_materials(brick, moss, PBR_BLEND_HEIGHT, Float32(0.45), Float32(0.14))
    var c_blend = blend_pbr_materials(brick, moss, PBR_BLEND_CAVITY, Float32(0.45), Float32(0.14))
    var l_blend = blend_pbr_materials(brick, moss, PBR_BLEND_LINEAR, Float32(0.45), Float32(0.14))

    assert_true(verify_pbr_set(h_blend.pbr).passed)
    assert_true(verify_pbr_set(c_blend.pbr).passed)
    assert_true(verify_pbr_set(l_blend.pbr).passed)

    # Boundary behavior: factor=0 -> weight_b == 0; factor=1 -> weight_b == 1
    var pure_a = blend_pbr_materials(brick, moss, PBR_BLEND_HEIGHT, Float32(0.0), Float32(0.14))
    var pure_b = blend_pbr_materials(brick, moss, PBR_BLEND_HEIGHT, Float32(1.0), Float32(0.14))
    assert_true(pure_a.mean_weight_b < Float32(0.01))
    assert_true(pure_b.mean_weight_b > Float32(0.99))

    # HeightLerp should produce higher spatial variance in blend_mask than constant linear blend
    var h_min = 255
    var h_max = 0
    for i in range(len(h_blend.blend_mask.pixels)):
        var v = Int(h_blend.blend_mask.pixels[i] & UInt32(0xFF))
        if v < h_min:
            h_min = v
        if v > h_max:
            h_max = v
    assert_true(h_max - h_min > 120)


def test_pbr_png_bundle_export() raises:
    var bronze = synthesize_atlas_material("patinated_verdigris_bronze", 64, 55)
    var weathered = apply_pbr_weathering(bronze, pbr_weather_preset("coastal"))
    var out_dir = String("build/test_hypbr_export")
    var ex = export_pbr_bundle(weathered.pbr, out_dir, True, weathered.weather_mask)
    assert_true(ex[0])
    assert_equal(ex[1], 9)  # 8 PNG maps + material.json

    _assert_valid_png(out_dir + "/albedo.png")
    _assert_valid_png(out_dir + "/normal_gl.png")
    _assert_valid_png(out_dir + "/normal_dx.png")
    _assert_valid_png(out_dir + "/orm.png")
    _assert_valid_png(out_dir + "/height.png")
    _assert_valid_png(out_dir + "/bent_normal.png")
    _assert_valid_png(out_dir + "/aux.png")
    _assert_valid_png(out_dir + "/weather_mask.png")
    var meta = read_bytes(out_dir + "/material.json")
    assert_true(len(meta) > 100)


def main() raises:
    test_pbr_atlas_50_materials_and_verify()
    print("[PASS] test_pbr_atlas_50_materials_and_verify")
    test_pbr_6channel_weathering_and_mask()
    print("[PASS] test_pbr_6channel_weathering_and_mask")
    test_pbr_heightlerp_and_cavity_blend()
    print("[PASS] test_pbr_heightlerp_and_cavity_blend")
    test_pbr_png_bundle_export()
    print("[PASS] test_pbr_png_bundle_export")
    print("ALL HYPBR TESTS PASSED (4/4)")
