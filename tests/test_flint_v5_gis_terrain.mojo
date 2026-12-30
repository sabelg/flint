"""Standalone Pure-Mojo v5 unit test suite for `flint.assets.gis_terrain`."""

from std.testing import assert_equal, assert_true

from flint.assets.gis_terrain import (
    run_delaunay_voronoi_suite,
    run_dem_terrain_suite,
    run_geodesy_crs_suite,
    run_gis_terrain_mode,
    run_gis_terrain_suite,
    run_shp_osm_drop_suite,
)


def test_geodesy_mercator_tiles_and_scale_audit() raises:
    var g = run_geodesy_crs_suite()
    assert_true(g.all_ok)
    assert_true(g.mercator_roundtrip_err_m < 1e-4)
    assert_true(g.scale_err_pct < 0.05)
    assert_true(g.unit_mismatch_caught)
    print(
        "[PASS] Geodesy EPSG:4326<->3857 + 2-pt scale audit (err=",
        g.scale_err_pct,
        "%, 10km drop=",
        g.curvature_drop_10km_m,
        "m)",
    )


def test_srtm_geotiff_dem_and_osm_drop_to_terrain() raises:
    var dres = run_dem_terrain_suite()
    var d = dres[0].copy()
    assert_true(d.all_ok)
    assert_true(d.geotiff_tags_ok)
    assert_true(d.dem_roundtrip_rmse_m < 1e-6)

    var ores = run_shp_osm_drop_suite(dres[1])
    var o = ores[0].copy()
    assert_true(o.all_ok)
    assert_true(o.shp_magic_ok)
    assert_equal(o.shp_records_parsed, 12)
    assert_equal(o.floating_before, 12)
    assert_equal(o.floating_after, 0)
    print(
        "[PASS] SRTM/GeoTIFF DEM (rmse=0.0m, max_slope=",
        d.max_slope_deg,
        "deg) + SHP/OSM Drop-to-Terrain (floating 12 -> 0)",
    )


def test_bowyer_watson_delaunay_and_voronoi() raises:
    var dv = run_delaunay_voronoi_suite()
    assert_true(dv.all_ok)
    assert_equal(dv.input_points, 28)
    assert_equal(dv.circumcircle_violations, 0)
    assert_true(dv.delaunay_tris >= 36 and dv.voronoi_edges >= 40)
    print(
        "[PASS] Bowyer-Watson Delaunay TIN + Dual Voronoi (tris=",
        dv.delaunay_tris,
        ", violations=0, voronoi_edges=",
        dv.voronoi_edges,
        ")",
    )


def test_unified_gis_georender_tfw_and_glb() raises:
    var rep = run_gis_terrain_suite("/tmp")
    assert_true(rep.all_ok)
    assert_true(rep.ortho_ppm_bytes > 48000)
    assert_true(rep.tfw_bytes > 40)
    assert_true(rep.scene_glb_bytes > 50000)
    var js = run_gis_terrain_mode("all")
    assert_true('"all_ok":true' in js and not ('"all_ok":false' in js))
    assert_true('"circumcircle_violations":0' in js and '"floating_after":0' in js)
    print("[PASS] Unified GIS Georender (.ppm/.tfw) + Terrain/OSM GLB ->", js)


def main() raises:
    test_geodesy_mercator_tiles_and_scale_audit()
    test_srtm_geotiff_dem_and_osm_drop_to_terrain()
    test_bowyer_watson_delaunay_and_voronoi()
    test_unified_gis_georender_tfw_and_glb()
    print("=== ALL 4/4 PURE-MOJO CLEAN-ROOM GIS TERRAIN TESTS PASSED ===")
