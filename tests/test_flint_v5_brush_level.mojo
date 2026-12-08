"""Tests for Pure-Mojo CSG Brush Level Builder & Invariant Auditor (`flint.procedural.brush_level`)."""
from std.math import abs
from std.testing import assert_equal, assert_true
from flint.core.math import Vec3
from flint.procedural.brush_level import (
    BrushLevel,
    audit_level_leaks,
    audit_navigation_and_flanks,
    audit_sightlines_and_cover,
)


def test_sealed_vs_leaking_room() raises:
    # 1. Completely sealed hollow room should pass leak audit
    var sealed = BrushLevel()
    sealed.add_hollow_room(Vec3(0, 0, 0), Vec3(8, 4, 8), Float32(0.5))
    sealed.add_entity("info_player_start", Vec3(4.0, 1.0, 4.0), "spawn_a")
    var mesh = sealed.build_mesh()
    assert_true(mesh.vertex_count() >= 144, "6 box brushes = 144 verts")
    assert_true(len(mesh.indices) == 6 * 36, "6 box brushes = 72 tris = 216 indices")

    var ok = audit_level_leaks(sealed, Float32(0.5))
    assert_true(ok.is_sealed, "Sealed room must report zero leaks")
    assert_equal(ok.leaking_seeds, 0)
    assert_equal(len(ok.witness_path), 0)

    # 2. Room with an exterior doorway opening must be caught with a 3D witness path
    var leaky = BrushLevel()
    # Floor, ceiling, 3 solid walls, and 1 wall with a doorway opening to void
    _ = leaky.add_box(Vec3(-0.5, -0.5, -0.5), Vec3(8.5, 0.0, 8.5))
    _ = leaky.add_box(Vec3(-0.5, 4.0, -0.5), Vec3(8.5, 4.5, 8.5))
    _ = leaky.add_box(Vec3(-0.5, 0.0, -0.5), Vec3(0.0, 4.0, 8.5))
    _ = leaky.add_box(Vec3(0.0, 0.0, -0.5), Vec3(8.0, 4.0, 0.0))
    _ = leaky.add_box(Vec3(0.0, 0.0, 8.0), Vec3(8.0, 4.0, 8.5))
    leaky.add_wall_with_opening(
        Vec3(8.0, 0.0, -0.5),
        Vec3(8.5, 4.0, 8.5),
        Vec3(8.0, 0.0, 3.0),
        Vec3(8.5, 2.5, 5.0),
    )
    leaky.add_entity("info_player_start", Vec3(4.0, 1.0, 4.0), "spawn_leaky")
    var leaked = audit_level_leaks(leaky, Float32(0.5))
    assert_true(not leaked.is_sealed, "Unsealed doorway to void must fail leak check")
    assert_equal(leaked.leaking_seeds, 1)
    assert_equal(leaked.leaking_seed_name, "spawn_leaky")
    assert_true(len(leaked.witness_path) >= 4, "Witness polyline must trace interior -> exterior")
    # Witness path should exit past X = 8.0
    assert_true(leaked.witness_path[len(leaked.witness_path) - 1].x > Float32(8.0))


def test_symmetric_arena_flanks_sightlines_and_map() raises:
    # Build half of a competitive arena (X in [-10, 0]) and mirror across X=0!
    var arena = BrushLevel()
    # Floor + ceiling for half-arena
    _ = arena.add_box(Vec3(-10.0, -0.5, -6.0), Vec3(0.0, 0.0, 6.0), "floor_tile")
    _ = arena.add_box(Vec3(-10.0, 4.5, -6.0), Vec3(0.0, 5.0, 6.0), "ceiling")
    # Outer -X, -Z, +Z walls
    _ = arena.add_box(Vec3(-10.5, -0.5, -6.5), Vec3(-10.0, 5.0, 6.5), "wall_stone")
    _ = arena.add_box(Vec3(-10.0, -0.5, -6.5), Vec3(0.0, 5.0, -6.0), "wall_stone")
    _ = arena.add_box(Vec3(-10.0, -0.5, 6.0), Vec3(0.0, 5.0, 6.5), "wall_stone")
    # Central sightline blocker pillar (X in [-2.0, 0.0], Z in [-2.0, 2.0]) -> forces 2 flanks!
    _ = arena.add_box(Vec3(-2.0, 0.0, -2.0), Vec3(0.0, 4.5, 2.0), "pillar")
    # Decorative ramp & arch & stair shaft on the side
    _ = arena.add_ramp(Vec3(-8.5, 0.0, 3.5), Vec3(-6.0, 1.0, 5.5), 0, "ramp_stone")
    arena.add_arch(Vec3(-5.0, 0.0, -5.2), Float32(1.2), Float32(0.4), Float32(0.8), 5, True, "arch")
    arena.add_stair_shaft(Vec3(-8.5, 0.0, -5.5), Float32(1.4), 4, Float32(0.2), Float32(0.4), True, "stairs")
    arena.add_entity("spawn_alpha", Vec3(-7.5, 0.5, 0.0), "alpha")

    # 1-line competitive symmetry across X = 0
    arena.mirror(0, Float32(0.0), "_bravo")
    assert_equal(len(arena.entities), 2)
    assert_true(abs(arena.entities[1].pos.x - Float32(7.5)) < Float32(1.0e-4))

    var mesh = arena.build_mesh()
    assert_true(mesh.vertex_count() > 200, "Mirrored arena compiles arches, ramps, stairs & walls")

    # Verify sealed arena
    var leak = audit_level_leaks(arena, Float32(0.5))
    assert_true(leak.is_sealed, "Mirrored arena must be 100% sealed with zero void leaks")

    # Verify capsule reachability and >= 2 disjoint flank lanes around the central pillar
    var nav = audit_navigation_and_flanks(
        arena,
        Vec3(-7.5, 0.5, 0.0),
        Vec3(7.5, 0.5, 0.0),
        Float32(0.5),
        Float32(0.35),
        Float32(1.75),
        Float32(0.5),
        Float32(1.5),
        4,
    )
    assert_true(nav.reachable, "Alpha must reach Bravo via walkable capsule path")
    assert_true(nav.shortest_path_length_m > Float32(14.0), "Path length around pillar > 14m")
    assert_true(nav.flank_route_count >= 2, "Central pillar creates at least 2 disjoint flank routes")

    # Verify direct spawn-to-spawn LOS is blocked by the central pillar, and hard cover exists
    var sight = audit_sightlines_and_cover(arena, Vec3(-7.5, 0.0, 0.0), Vec3(7.5, 0.0, 0.0))
    assert_true(not sight.direct_los, "Central pillar must block spawn-to-spawn camp LOS")
    assert_true(sight.los_blocked_distance_m > Float32(4.0) and sight.los_blocked_distance_m < Float32(7.0))
    assert_true(sight.cover_ratio > Float32(0.1), "Spawn has nearby brush cover")

    # Verify Valve 220 .map export contains worldspawn & entity entries
    var map_txt = arena.to_valve220_map()
    assert_true(map_txt.find("// Format: Valve") >= 0)
    assert_true(map_txt.find("worldspawn") >= 0)
    assert_true(map_txt.find("alpha_bravo") >= 0)


def main() raises:
    test_sealed_vs_leaking_room()
    test_symmetric_arena_flanks_sightlines_and_map()
    print("[PASS] test_flint_v5_brush_level")
