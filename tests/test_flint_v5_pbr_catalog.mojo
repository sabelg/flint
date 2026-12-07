"""Tests for Exact-Periodic Procedural PBR & Agent Catalog (`flint.procedural.pbr_catalog`)."""
from std.math import abs
from std.testing import assert_equal, assert_true
from flint.procedural.pbr_catalog import (
    get_pbr_catalog,
    periodic_fbm2d,
    periodic_worley2d,
    recommend_pbr_materials,
    synthesize_catalog_material,
)


def test_exact_periodic_torus_continuity() raises:
    # Periodic noise at u=0.0 must exactly equal u=1.0, and v=0.0 must equal v=1.0
    for k in range(16):
        var t = Float32(k) / Float32(16.0)
        var a0 = periodic_fbm2d(Float32(0.0), t, 4, 4, 4, Float32(0.5), 17)
        var a1 = periodic_fbm2d(Float32(1.0), t, 4, 4, 4, Float32(0.5), 17)
        assert_true(abs(a0 - a1) < Float32(1.0e-5), "fBm U wrap exact")
        var b0 = periodic_fbm2d(t, Float32(0.0), 4, 4, 4, Float32(0.5), 17)
        var b1 = periodic_fbm2d(t, Float32(1.0), 4, 4, 4, Float32(0.5), 17)
        assert_true(abs(b0 - b1) < Float32(1.0e-5), "fBm V wrap exact")

        var w0 = periodic_worley2d(Float32(0.0), t, 6, 6)
        var w1 = periodic_worley2d(Float32(1.0), t, 6, 6)
        assert_true(abs(w0[0] - w1[0]) < Float32(1.0e-5), "Worley F1 U wrap exact")


def test_catalog_recommendations_and_synthesis() raises:
    var cat = get_pbr_catalog()
    assert_true(len(cat) == 18, "18 calibrated PBR specs in catalog")

    var wall_recs = recommend_pbr_materials("castle stone walls and arches", 3)
    assert_equal(len(wall_recs), 3)
    assert_equal(wall_recs[0], "ashlar_limestone")

    var roof_recs = recommend_pbr_materials("chapel spire slate roof", 3)
    assert_equal(roof_recs[0], "slate_roof_tiles")

    var metal_recs = recommend_pbr_materials("portcullis lanterns forged iron", 3)
    assert_equal(metal_recs[0], "hammered_iron")

    # Synthesize representative materials across distinct families and verify zero-seam + HBAO + Toksvig AA
    var test_ids: List[String] = [
        "ashlar_limestone",
        "cobblestone_wet",
        "oak_planks_weathered",
        "slate_roof_tiles",
        "hammered_iron",
        "marble_veined",
        "woven_linen_sail",
    ]
    for i in range(len(test_ids)):
        var pbr = synthesize_catalog_material(test_ids[i], 64, UInt32(101 + i * 7))
        assert_true(pbr.seam.passed, "Material must pass periodic wrap seam audit: " + test_ids[i])
        assert_true(pbr.mean_ao > Float32(0.4) and pbr.mean_ao <= Float32(1.0), "HBAO produces physical AO range")
        if test_ids[i] == "ashlar_limestone" or test_ids[i] == "cobblestone_wet":
            assert_true(pbr.mean_ao < Float32(0.98), "Deep relief masonry shows measurable HBAO occlusion")
        # Toksvig specular AA must never reduce roughness below base (roughness variance is non-negative)
        assert_true(
            pbr.mean_roughness_after_aa + Float32(1.0e-4) >= pbr.mean_roughness_before_aa,
            "Toksvig Specular AA increases or preserves effective roughness",
        )
        assert_equal(pbr.albedo.width, 64)
        assert_equal(len(pbr.orm.pixels), 64 * 64)
        assert_equal(len(pbr.bent_normal.pixels), 64 * 64)


def main() raises:
    test_exact_periodic_torus_continuity()
    test_catalog_recommendations_and_synthesis()
    print("[PASS] test_flint_v5_pbr_catalog")
