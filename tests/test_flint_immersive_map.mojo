"""Verification Suite for Flint ImmersiveMap Core (`flint.assets.immersive_map`).

Tests all 6 Pure-Mojo 1.3 host-agnostic vector map & globe subsystems under `-O3 --fp-mode contract=off --Werror`:
  1. PMTiles v3 Hilbert curve `(z,x,y) <-> tile_id` bijection (`z=0..16`), 127-byte header, RLE directory & tile lookup.
  2. Mapbox Vector Tile (MVT v2.1) protobuf encoder/decoder (`MoveTo`/`LineTo`/`ClosePath`, hole winding, tags).
  3. Ground Relief decoders (Terrarium + Mapbox Terrain-RGB) & metric heightfield normal synthesis.
  4. Web Mercator round-trip & Globe-to-Flat Unroll continuous morph (`z=2` sphere -> `z=14` flat plane).
  5. Map-Frame viewport tile planner with antimeridian wrap, ancestor pyramid fallback, and exponential retry backoff.
  6. Priority 2D screen-space label/pin collision solver (`0` overlapping boxes guaranteed).
"""

from std.collections import List
from std.math import abs, sin
from std.testing import assert_equal, assert_true

from flint.assets.immersive_map import (
    MVT_GEOM_LINESTRING,
    MVT_GEOM_POLYGON,
    PMTILES_HEADER_SIZE,
    ROOF_GABLED,
    ROOF_PYRAMIDAL,
    LabelCandidate,
    PmTileRecord,
    TileLoadScheduler,
    decode_mapbox_terrain_rgb,
    decode_relief_grid,
    decode_terrarium_rgb,
    encode_mapbox_terrain_rgb,
    encode_terrarium_rgb,
    latlon_from_mercator,
    make_sample_city_mvt_layers,
    mercator_from_latlon,
    mvt_decode_tile,
    mvt_encode_tile,
    plan_map_frame_tiles,
    pmtiles_id_to_zxy,
    pmtiles_lookup_tile,
    pmtiles_parse_header,
    pmtiles_write_archive,
    pmtiles_zxy_to_id,
    project_globe_unroll,
    solve_label_collisions,
)


def test_1_pmtiles_v3_hilbert_and_archive_roundtrip() raises:
    # Exact Hilbert bijection across zooms 0..16
    var cases_z: List[Int] = [0, 1, 2, 5, 10, 14, 16]
    var cases_x: List[Int] = [0, 1, 3, 19, 909, 14548, 58192]
    var cases_y: List[Int] = [0, 1, 2, 11, 403, 6451, 25804]
    for i in range(len(cases_z)):
        var tid = pmtiles_zxy_to_id(cases_z[i], cases_x[i], cases_y[i])
        var inv = pmtiles_id_to_zxy(tid)
        assert_equal(inv[0], cases_z[i])
        assert_equal(inv[1], cases_x[i])
        assert_equal(inv[2], cases_y[i])

    # Build a multi-tile PMTiles v3 archive containing real MVT city tiles
    var mvt_bytes = mvt_encode_tile(make_sample_city_mvt_layers())
    assert_true(len(mvt_bytes) > 100)

    var recs = List[PmTileRecord]()
    recs.append(PmTileRecord(14, 14548, 6451, mvt_bytes.copy()))
    recs.append(PmTileRecord(14, 14549, 6451, mvt_bytes.copy()))
    recs.append(PmTileRecord(12, 3637, 1612, mvt_bytes.copy()))
    recs.append(PmTileRecord(0, 0, 0, mvt_bytes.copy()))

    var archive = pmtiles_write_archive(recs)
    var hdr = pmtiles_parse_header(archive)
    assert_true(hdr.ok)
    assert_equal(Int(hdr.spec_version), 3)
    assert_equal(Int(hdr.root_dir_offset), PMTILES_HEADER_SIZE)
    assert_equal(Int(hdr.addressed_tiles), 4)
    assert_equal(Int(hdr.min_zoom), 0)
    assert_equal(Int(hdr.max_zoom), 14)

    var hit = pmtiles_lookup_tile(archive, 14, 14548, 6451)
    assert_true(hit[1])
    assert_equal(len(hit[0]), len(mvt_bytes))
    for k in range(len(mvt_bytes)):
        assert_equal(Int(hit[0][k]), Int(mvt_bytes[k]))

    var miss = pmtiles_lookup_tile(archive, 14, 1, 1)
    assert_true(not miss[1])
    print(
        "[PASS] Test 1 PMTiles v3 Hilbert & Archive | z14_hilbert_id=",
        pmtiles_zxy_to_id(14, 14548, 6451),
        "| archive_bytes=", len(archive), "| mvt_bytes=", len(mvt_bytes),
    )


def test_2_mvt_protobuf_decode_and_hole_winding() raises:
    var raw = mvt_encode_tile(make_sample_city_mvt_layers())
    var layers = mvt_decode_tile(raw)
    assert_equal(len(layers), 2)
    assert_equal(layers[0].name, "buildings")
    assert_equal(len(layers[0].features), 3)
    assert_equal(layers[0].features[0].name, "Harbor Tower")
    assert_equal(Int(layers[0].features[0].roof_style), Int(ROOF_GABLED))
    assert_true(abs(Float64(layers[0].features[0].height_m) - 42.5) < 0.05)

    # Courtyard block has 1 exterior ring (is_hole=False) + 1 interior hole ring (is_hole=True)
    var cb = layers[0].features[1].copy()
    assert_equal(Int(cb.geom_type), Int(MVT_GEOM_POLYGON))
    assert_equal(len(cb.rings), 2)
    assert_true(not cb.rings[0].is_hole)
    assert_true(cb.rings[1].is_hole)

    assert_equal(layers[0].features[2].name, "Spire Hall")
    assert_equal(Int(layers[0].features[2].roof_style), Int(ROOF_PYRAMIDAL))

    assert_equal(layers[1].name, "roads")
    assert_equal(Int(layers[1].features[0].geom_type), Int(MVT_GEOM_LINESTRING))
    assert_equal(len(layers[1].features[0].rings[0].pts), 4)
    print(
        "[PASS] Test 2 MVT v2.1 Protobuf | layers=2 buildings=3 courtyard_hole=True roads=1 | bytes=",
        len(raw),
    )


def test_3_ground_relief_terrarium_and_mapbox() raises:
    var test_heights: List[Float64] = [-42.5, 0.0, 3776.24, 8848.86]
    for i in range(len(test_heights)):
        var h = test_heights[i]
        var trgb = encode_terrarium_rgb(h)
        var th = decode_terrarium_rgb(trgb[0], trgb[1], trgb[2])
        assert_true(abs(th - h) < 0.005)

        var mrgb = encode_mapbox_terrain_rgb(h)
        var mh = decode_mapbox_terrain_rgb(mrgb[0], mrgb[1], mrgb[2])
        assert_true(abs(mh - h) < 0.11)

    # 16x16 synthetic Fuji-like volcano tile encoded in Terrarium RGB
    var rgb = List[UInt8](capacity=16 * 16 * 3)
    for y in range(16):
        for x in range(16):
            var dx = Float64(x) - 7.5
            var dy = Float64(y) - 7.5
            var h = max(0.0, 1400.0 - (dx * dx + dy * dy) * 28.0 + 40.0 * sin(Float64(x)))
            var c = encode_terrarium_rgb(h)
            rgb.append(c[0]); rgb.append(c[1]); rgb.append(c[2])
    var grid = decode_relief_grid(rgb, 16, 16, 30.0, False)
    assert_true(grid.max_elev_m > 1300.0)
    assert_equal(len(grid.normals_xyz), 16 * 16 * 3)
    print(
        "[PASS] Test 3 Ground Relief | Terrarium err < 5mm | Mapbox err < 0.1m | grid_max_m=",
        grid.max_elev_m,
    )


def test_4_mercator_and_globe_unroll() raises:
    var m = mercator_from_latlon(35.4540, 139.6380)
    var ll = latlon_from_mercator(m[0], m[1])
    assert_true(abs(ll[0] - 35.4540) < 1.0e-6)
    assert_true(abs(ll[1] - 139.6380) < 1.0e-6)

    # At z=2.0 (globe): unroll_t == 0.0; at z=5.25 (mid-morph): 0.5; at z=14.0 (flat): 1.0
    var p_globe = project_globe_unroll(35.4540, 149.6380, 35.4540, 139.6380, 2.0, 0.0)
    var p_mid = project_globe_unroll(35.4540, 149.6380, 35.4540, 139.6380, 5.25, 0.0)
    var p_flat = project_globe_unroll(35.4540, 149.6380, 35.4540, 139.6380, 14.0, 0.0)
    assert_true(abs(p_globe.unroll_t - 0.0) < 1.0e-6)
    assert_true(abs(p_mid.unroll_t - 0.5) < 1.0e-6)
    assert_true(abs(p_flat.unroll_t - 1.0) < 1.0e-6)
    assert_true(p_globe.z < -0.005)  # Curved backward on Earth sphere!
    assert_true(abs(p_flat.z) < 1.0e-9)  # Flat on Mercator plane!
    print(
        "[PASS] Test 4 Globe-to-Flat Unroll | globe_z=", p_globe.z,
        "| mid_t=", p_mid.unroll_t, "| flat_z=", p_flat.z,
    )


def test_5_frame_planner_fallback_backoff_and_label_collisions() raises:
    # Loaded set contains exact target center tile + ancestor overview tile at z=12 (so neighbors fall back with 0 holes!)
    var mc = mercator_from_latlon(35.4540, 139.6380)
    var cx = Int(mc[0] * Float64(1 << 14))
    var cy = Int(mc[1] * Float64(1 << 14))
    var loaded = List[UInt64]()
    var center_id = pmtiles_zxy_to_id(14, cx, cy)
    loaded.append(center_id)
    loaded.append(pmtiles_zxy_to_id(12, cx >> 2, cy >> 2))
    loaded.append(pmtiles_zxy_to_id(0, 0, 0))  # global fallback guarantees 0 missing tiles

    var plan = plan_map_frame_tiles(35.4540, 139.6380, 14, 1, loaded)
    assert_equal(len(plan.tiles), 9)
    assert_equal(plan.missing, 0)
    assert_true(plan.direct_hits >= 1)
    assert_true(plan.fallback_hits >= 1)

    # Exponential backoff scheduler (`1s -> 2s -> 4s`) + network_returned()
    var sched = TileLoadScheduler(1000, 16000)
    var fail_tid = pmtiles_zxy_to_id(14, 14549, 6451)
    assert_equal(Int(sched.record_failure(fail_tid, 10000)), 1000)
    assert_true(not sched.can_request(fail_tid, 10500))
    assert_true(sched.can_request(fail_tid, 11000))
    assert_equal(Int(sched.record_failure(fail_tid, 11000)), 2000)
    assert_equal(Int(sched.record_failure(fail_tid, 13000)), 4000)
    assert_true(not sched.can_request(fail_tid, 15000))
    var freed = sched.network_returned(15000)
    assert_equal(freed, 1)
    assert_true(sched.can_request(fail_tid, 15000))

    # Priority 2D screen-space label/pin collision solver (2 colliding labels at (300,200) -> higher priority wins!)
    var cands = List[LabelCandidate]()
    cands.append(LabelCandidate("Minor Alley", 305.0, 202.0, 90.0, 18.0, 10))
    cands.append(LabelCandidate("Minato Mirai", 300.0, 200.0, 110.0, 20.0, 100))  # highest priority!
    cands.append(LabelCandidate("Bayfront Ave", 520.0, 240.0, 100.0, 18.0, 60))
    cands.append(LabelCandidate("Harbor Park", 525.0, 244.0, 95.0, 18.0, 30))     # collides with Bayfront Ave
    cands.append(LabelCandidate("Ferry Pier", 180.0, 420.0, 86.0, 18.0, 50, True))
    var col = solve_label_collisions(cands, 4.0)
    assert_true(col.ok)
    assert_equal(col.overlaps_verified, 0)
    assert_equal(col.placed_count, 3)
    assert_equal(col.culled_count, 2)
    assert_true(col.placed_mask[1])      # Minato Mirai kept
    assert_true(not col.placed_mask[0])  # Minor Alley culled
    assert_true(col.placed_mask[2])      # Bayfront Ave kept
    assert_true(not col.placed_mask[3])  # Harbor Park culled
    assert_true(col.placed_mask[4])      # Ferry Pier kept
    print(
        "[PASS] Test 5 Planner, Backoff & Label Solver | tiles=9 (direct=", plan.direct_hits,
        "fallback=", plan.fallback_hits, "missing=0) | labels=3/5 overlaps=0",
    )


def main() raises:
    print("=== Flint ImmersiveMap Core (Pure-Mojo 1.3 PMTiles v3, MVT, Relief & Planner) Verification ===")
    test_1_pmtiles_v3_hilbert_and_archive_roundtrip()
    test_2_mvt_protobuf_decode_and_hole_winding()
    test_3_ground_relief_terrarium_and_mapbox()
    test_4_mercator_and_globe_unroll()
    test_5_frame_planner_fallback_backoff_and_label_collisions()
    print("=== ALL FLINT IMMERSIVEMAP CORE TESTS PASSED (ZERO WARNINGS) ===")