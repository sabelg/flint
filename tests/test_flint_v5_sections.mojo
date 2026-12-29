"""Standalone Pure-Mojo v5 unit test suite for `flint.procedural.sections_sdf`."""

from std.math import abs
from std.testing import assert_equal, assert_true

from flint.procedural.sections_sdf import (
    SEC_OBJ_BASEBALL,
    SEC_OBJ_BEARING,
    SEC_OBJ_FILTER,
    export_slice_map_ppm_and_nrrd,
    run_sections_full_suite,
    verify_section_assembly,
)


def test_bearing_6205_metrology_and_9_balls() raises:
    var rep = verify_section_assembly(SEC_OBJ_BEARING, 37)
    assert_true(rep.all_ok)
    assert_equal(rep.overlaps, 0)
    assert_equal(rep.boundary_hits, 0)
    assert_equal(rep.polar_count, 9)
    assert_true(abs(rep.measured_od_mm - 52.0) < 0.2)
    assert_true(abs(rep.measured_bore_mm - 25.0) < 0.2)
    assert_true(rep.keep_uncut_ok)
    print("[PASS] test_bearing_6205_metrology_and_9_balls ->", rep.to_json())


def test_oil_filter_metrology_and_18_pleats() raises:
    var rep = verify_section_assembly(SEC_OBJ_FILTER, 37)
    assert_true(rep.all_ok)
    assert_equal(rep.overlaps, 0)
    assert_equal(rep.boundary_hits, 0)
    assert_equal(rep.polar_count, 18)
    assert_true(abs(rep.measured_od_mm - 76.0) < 0.2)
    assert_true(rep.keep_uncut_ok)
    print("[PASS] test_oil_filter_metrology_and_18_pleats ->", rep.to_json())


def test_regulation_baseball_layered_metrology() raises:
    var rep = verify_section_assembly(SEC_OBJ_BASEBALL, 37)
    assert_true(rep.all_ok)
    assert_equal(rep.overlaps, 0)
    assert_equal(rep.boundary_hits, 0)
    assert_true(abs(rep.measured_od_mm - 73.6) < 0.2)
    assert_true(rep.keep_uncut_ok)
    print("[PASS] test_regulation_baseball_layered_metrology ->", rep.to_json())


def test_nrrd0005_and_slice_export() raises:
    var res = export_slice_map_ppm_and_nrrd(SEC_OBJ_BEARING, "/tmp", 32, 16)
    assert_true(res[0] > 500)
    assert_true(res[1] > 4096)
    assert_equal(res[2], 4096)
    print("[PASS] test_nrrd0005_and_slice_export (ppm=", res[0], "nrrd=", res[1], ")")


def test_full_sections_suite_json() raises:
    var js = run_sections_full_suite()
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"bearing_6205":' in js and '"oil_filter":' in js and '"regulation_baseball":' in js)
    print("[PASS] test_full_sections_suite_json")


def main() raises:
    test_bearing_6205_metrology_and_9_balls()
    test_oil_filter_metrology_and_18_pleats()
    test_regulation_baseball_layered_metrology()
    test_nrrd0005_and_slice_export()
    test_full_sections_suite_json()
    print("=== ALL 5/5 SECTIONS DUAL-SDF & METROLOGY TESTS PASSED ===")
