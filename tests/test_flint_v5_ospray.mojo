"""Standalone Pure-Mojo v5 unit test suite for `flint.render.ospray_scivis`."""

from std.math import abs
from std.testing import assert_true

from flint.core.math import Vec3
from flint.render.ospray_scivis import (
    SphericalQuad,
    StructuredVolume3D,
    clip_ray_interval_halfspace,
    eval_viridis_tf,
    run_distributed_sort_last_suite,
    run_ospray_full_suite,
    run_scivis_isosurface_clipping_suite,
    run_simd8_packet_parity_suite,
    run_spherical_quad_sampling_suite,
    trace_direct_isosurface,
)


def test_simd8_ray_packet_exact_parity() raises:
    var js = run_simd8_packet_parity_suite()
    assert_true('"all_ok":true' in js)
    assert_true('"scalar_parity_mismatches":0' in js)
    print("[PASS] test_simd8_ray_packet_exact_parity")


def test_structured_volume_and_viridis_tf() raises:
    var vol = StructuredVolume3D(24, 6)
    vol.build_scientific_orbital_field()
    var v_lobe = vol.sample_trilinear(Vec3(0.28, 0.0, 0.10))
    var v_corner = vol.sample_trilinear(Vec3(-0.95, -0.95, -0.95))
    assert_true(v_lobe > 0.85 and v_corner < 0.05)

    var tf_lo = eval_viridis_tf(0.05)
    var tf_hi = eval_viridis_tf(0.95)
    assert_true(tf_lo[1] == 0.0 and tf_hi[1] > 0.85)
    assert_true(tf_hi[0].x > 0.8 and tf_hi[0].y > 0.8)
    print("[PASS] test_structured_volume_and_viridis_tf")


def test_direct_isosurface_and_clipping_plane() raises:
    var cl = clip_ray_interval_halfspace(
        Vec3(-1.0, 0.0, 0.0), Vec3(1.0, 0.0, 0.0), 0.0, 5.0, Vec3(1.0, 0.0, 0.0), 0.0
    )
    assert_true(cl[0] and abs(cl[1] - 1.0) < 1e-6 and abs(cl[2] - 5.0) < 1e-6)

    var vol = StructuredVolume3D(24, 6)
    vol.build_scientific_orbital_field()
    var hit = trace_direct_isosurface(vol, Vec3(0.28, 0.0, -2.4), Vec3(0.0, 0.0, 1.0), 0.42, False, 0.0)
    assert_true(hit[0] and hit[2] < 1e-3)

    var js = run_scivis_isosurface_clipping_suite()
    assert_true('"all_ok":true' in js)
    print("[PASS] test_direct_isosurface_and_clipping_plane")


def test_urena_spherical_quad_sampling() raises:
    var sq = SphericalQuad(Vec3(-1.0, -1.0, 1.0), Vec3(2.0, 0.0, 0.0), Vec3(0.0, 2.0, 0.0), Vec3(0.0, 0.0, 0.0))
    # 1 of 6 faces of a unit cube subtends exactly 4*pi / 6 = 2*pi/3 = 2.0943951 sr!
    assert_true(abs(sq.solid_angle - 2.0943951023931953) < 1e-5)

    var js = run_spherical_quad_sampling_suite()
    assert_true('"all_ok":true' in js)
    print("[PASS] test_urena_spherical_quad_sampling (cube_face_sr =", sq.solid_angle, ")")


def test_distributed_sort_last_compositing() raises:
    var js = run_distributed_sort_last_suite()
    assert_true('"all_ok":true' in js)
    assert_true('"max_sort_last_err":0.00000' in js)
    print("[PASS] test_distributed_sort_last_compositing")


def test_full_ospray_suite_json() raises:
    var js = run_ospray_full_suite()
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"simd8":' in js and '"isosurface_clip":' in js and '"spherical_quad":' in js and '"sort_last_mpi":' in js)
    print("[PASS] test_full_ospray_suite_json")


def main() raises:
    test_simd8_ray_packet_exact_parity()
    test_structured_volume_and_viridis_tf()
    test_direct_isosurface_and_clipping_plane()
    test_urena_spherical_quad_sampling()
    test_distributed_sort_last_compositing()
    test_full_ospray_suite_json()
    print("=== ALL 6/6 OSPRAY SCIVIS & SIMD-8 TESTS PASSED ===")
