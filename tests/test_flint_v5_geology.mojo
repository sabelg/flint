"""Tests for Geological Joint-Set Fractures & Habitat-Driven Moss (`flint.procedural.geology`)."""
from std.testing import assert_true
from flint.core.math import Vec3
from flint.procedural.geology import (
    MossConfig,
    ROCK_BEDDED_SANDSTONE,
    ROCK_COLUMNAR_BASALT,
    ROCK_FJORD_BOULDER,
    ROCK_SLATE_SLAB,
    build_geological_rock,
    grow_moss_colonies,
)


def test_geological_fractures_and_rock_families() raises:
    var boulder = build_geological_rock(ROCK_FJORD_BOULDER, Float32(1.2), 42, 16, 24, Float32(1.1), Float32(0.6))
    assert_true(boulder.mesh.vertex_count() > 200)
    assert_true(len(boulder.mesh.indices) > 600)
    assert_true(boulder.fracture_count >= 9, "3-generation fracture network generated")

    # Verify fractures carved into vertices (some vertices carry open fracture influence)
    var cracked_verts = 0
    for i in range(len(boulder.fracture_mask)):
        if boulder.fracture_mask[i] > Float32(0.15):
            cracked_verts += 1
    assert_true(cracked_verts > 5, "Elliptical fracture patches intersect boulder surface")

    # Verify all 4 geological families produce valid geometry
    var basalt = build_geological_rock(ROCK_COLUMNAR_BASALT, Float32(1.0), 77, 12, 18)
    var sandstone = build_geological_rock(ROCK_BEDDED_SANDSTONE, Float32(1.0), 88, 12, 18)
    var slate = build_geological_rock(ROCK_SLATE_SLAB, Float32(1.0), 99, 12, 18)
    assert_true(basalt.mesh.vertex_count() > 100 and sandstone.mesh.vertex_count() > 100 and slate.mesh.vertex_count() > 100)


def test_habitat_weighted_moss_colonization() raises:
    var boulder = build_geological_rock(ROCK_FJORD_BOULDER, Float32(1.0), 42, 16, 24)
    var cfg = MossConfig(6, Float32(22.0), Float32(0.04), Vec3(0.5, 0.7, 0.5), 1337, True)
    var mossy = grow_moss_colonies(boulder.mesh, cfg, boulder.fracture_mask)

    assert_true(mossy.covered_fraction > Float32(0.08), "Moss colonies colonize favorable habitats")
    assert_true(mossy.covered_fraction < Float32(0.92), "Moss does not uniformly coat unfavorable faces")
    assert_true(mossy.overhang_moss_fraction < Float32(0.02), "Overhangs stay bare of moss")
    assert_true(mossy.max_displacement > Float32(0.01), "Moss cushions extrude volumetric thickness")


def main() raises:
    test_geological_fractures_and_rock_families()
    test_habitat_weighted_moss_colonization()
    print("[PASS] test_flint_v5_geology")
