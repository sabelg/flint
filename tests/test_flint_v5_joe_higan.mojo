"""Standalone Pure-Mojo v5 unit test suite for `flint.procedural.joe_higan_bust`."""

from std.math import abs
from std.testing import assert_equal, assert_true

from flint.procedural.joe_higan_bust import (
    JH_PART_COUNT,
    build_joe_higan_bust,
    encode_joe_higan_glb,
    encode_joe_higan_obj,
    render_joe_higan_pencil_ppm,
    run_joe_higan_suite,
    verify_and_export_joe_higan,
)


def test_bust_parts_and_metric_envelope() raises:
    var asset = build_joe_higan_bust()
    assert_equal(len(asset.parts), JH_PART_COUNT)
    assert_true(asset.total_verts() > 15000)
    assert_true(asset.total_tris() > 25000)
    assert_true(asset.hair_spike_count >= 72)
    assert_true(asset.groom_strand_count >= 200)
    print(
        "[PASS] test_bust_parts_and_metric_envelope | parts=",
        len(asset.parts),
        "verts=",
        asset.total_verts(),
        "tris=",
        asset.total_tris(),
        "spikes=",
        asset.hair_spike_count,
        "groom=",
        asset.groom_strand_count,
    )


def test_glb_obj_ppm_encoders() raises:
    var asset = build_joe_higan_bust()
    var glb = encode_joe_higan_glb(asset)
    assert_true(len(glb) > 200000)
    assert_equal(Int(glb[0]), 0x67)  # 'g'
    assert_equal(Int(glb[1]), 0x6C)  # 'l'
    assert_equal(Int(glb[2]), 0x54)  # 'T'
    assert_equal(Int(glb[3]), 0x46)  # 'F'

    var obj = encode_joe_higan_obj(asset)
    assert_true("g head_face" in obj)
    assert_true("g hair_spikes" in obj)
    assert_true("g hoodie_collar" in obj)

    var ppm = render_joe_higan_pencil_ppm(asset, 128, 160)
    assert_true(len(ppm) > 60000)
    assert_equal(Int(ppm[0]), 0x50)  # 'P'
    assert_equal(Int(ppm[1]), 0x36)  # '6'
    print("[PASS] test_glb_obj_ppm_encoders | glb=", len(glb), "B obj=", obj.byte_length(), "B ppm=", len(ppm), "B")


def test_full_qa_and_export() raises:
    var rep = verify_and_export_joe_higan("/tmp")
    assert_true(rep.all_ok)
    assert_equal(rep.non_finite_verts, 0)
    assert_equal(rep.degenerate_tris, 0)
    assert_true(abs(rep.y_min_m) < 0.001)
    assert_true(rep.rear_hair_coverage >= 0.99)
    print("[PASS] test_full_qa_and_export ->", rep.to_json())


def test_suite_json() raises:
    var js = run_joe_higan_suite()
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"Joe Higan (Ninja Kamui)"' in js)
    print("[PASS] test_suite_json")


def main() raises:
    test_bust_parts_and_metric_envelope()
    test_glb_obj_ppm_encoders()
    test_full_qa_and_export()
    test_suite_json()
    print("=== ALL 4/4 JOE HIGAN 3D BUST & GLB/OBJ/PPM TESTS PASSED ===")
