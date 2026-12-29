"""Standalone Pure-Mojo v5 unit test suite for `flint.render.luxcore_transport`."""

from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_true

from flint.core.math import Vec3
from flint.render.luxcore_transport import (
    LUX_VOL_CLEAR,
    LUX_VOL_HOMOGENEOUS,
    CausticPhoton,
    LuxFilm,
    PhotonKdTree,
    VolumeMedium,
    VolumePriorityStack,
    cauchy_ior,
    cie1931_xyz_from_wavelength,
    eval_thin_film_reflectance_lambda,
    eval_thin_film_rgb,
    henyey_greenstein_pdf,
    mis_power2,
    prism_deviation_deg,
    run_bidir_vcm_sds_caustic_sim,
    run_luxcore_full_suite,
    run_pssmlt_keyhole_benchmark,
    sobol_sample_dim,
    vcm_merge_radius,
    verify_white_furnace_conservation,
    woodcock_delta_tracking_transmittance,
    xyz_to_linear_srgb,
)


def test_spectral_cauchy_prism_and_cie1931() raises:
    # SF11 Flint glass: n(450nm) > n(550nm) > n(650nm)
    var n_blue = cauchy_ior(450.0, 1.7376, 0.01318)
    var n_green = cauchy_ior(550.0, 1.7376, 0.01318)
    var n_red = cauchy_ior(650.0, 1.7376, 0.01318)
    assert_true(n_blue > n_green and n_green > n_red)

    var d_blue = prism_deviation_deg(450.0, 60.0, 65.0, 1.7376, 0.01318)
    var d_green = prism_deviation_deg(550.0, 60.0, 65.0, 1.7376, 0.01318)
    var d_red = prism_deviation_deg(650.0, 60.0, 65.0, 1.7376, 0.01318)
    assert_true(d_blue > d_green and d_green > d_red)
    assert_true(d_blue - d_red > 1.5)

    # Pure spectral 630nm -> red-dominant; 460nm -> blue-dominant
    var rgb_red = xyz_to_linear_srgb(cie1931_xyz_from_wavelength(630.0))
    var rgb_blue = xyz_to_linear_srgb(cie1931_xyz_from_wavelength(460.0))
    assert_true(rgb_red.x > rgb_red.z * 5.0)
    assert_true(rgb_blue.z > rgb_blue.x * 3.0)
    print("[PASS] test_spectral_cauchy_prism_and_cie1931")


def test_thin_film_airy_and_furnace_conservation() raises:
    for lam in range(400, 760, 40):
        var r = eval_thin_film_reflectance_lambda(Float64(lam), 0.85, 1.0, 1.38, 1.52, 320.0)
        assert_true(r >= 0.0 and r <= 1.0)
    var c1 = eval_thin_film_rgb(0.95, 1.0, 1.52, 2.4, 220.0)
    var c2 = eval_thin_film_rgb(0.95, 1.0, 1.52, 2.4, 460.0)
    var diff = abs(Float64(c1.x - c2.x)) + abs(Float64(c1.y - c2.y)) + abs(Float64(c1.z - c2.z))
    assert_true(diff > 0.05)

    var furn = verify_white_furnace_conservation()
    assert_true(furn[3])
    assert_true(furn[0] > 0.99 and furn[0] <= 1.002)
    print("[PASS] test_thin_film_airy_and_furnace_conservation")


def test_sobol_qmc_and_kelemen_pssmlt() raises:
    # Sobol 1D mean over 256 samples is tightly stratified around 0.5
    var ssum = Float64(0.0)
    for i in range(256):
        var u = sobol_sample_dim(UInt32(i), 0, 12345)
        assert_true(u >= 0.0 and u < 1.0)
        ssum += u
    var smean = ssum / 256.0
    assert_true(abs(smean - 0.5) < 0.02)

    var mlt = run_pssmlt_keyhole_benchmark(6000)
    assert_true(mlt[4])
    assert_true(mlt[1] > 0.50)
    assert_true(mlt[1] > mlt[2] * 50.0)
    print("[PASS] test_sobol_qmc_and_kelemen_pssmlt")


def test_bidir_vcm_sds_caustics_and_mis() raises:
    assert_true(abs(mis_power2(0.5, 0.5) - 0.5) < 1e-12)
    assert_true(mis_power2(0.9, 0.1) > 0.98)
    var r0 = vcm_merge_radius(0.2, 0, 0.75)
    var r16 = vcm_merge_radius(0.2, 16, 0.75)
    assert_true(r16 < r0 and r16 > 0.05)

    var sds = run_bidir_vcm_sds_caustic_sim(4000)
    assert_true(sds[4])
    assert_true(sds[0] > 1.0)
    assert_true(sds[1] > 0.9)
    print("[PASS] test_bidir_vcm_sds_caustics_and_mis")


def test_photongi_kdtree_exact_parity() raises:
    var kd = PhotonKdTree()
    for i in range(200):
        var fi = Float32(i)
        var x = Float32(((i * 37) % 100)) * Float32(0.02) - Float32(1.0)
        var z = Float32(((i * 73) % 100)) * Float32(0.02) - Float32(1.0)
        var n = Vec3(0.0, 1.0, 0.0) if (i % 5 != 0) else Vec3(0.0, -1.0, 0.0)
        kd.add_photon(CausticPhoton(Vec3(x, 0.0, z), n, Vec3(0.1, 0.08, 0.05), 0))
        _ = fi
    kd.build()
    var q = Vec3(0.1, 0.0, -0.2)
    var r_kd = kd.query_radiance(q, Vec3(0.0, 1.0, 0.0), 0.45)
    var r_bf = kd.query_radiance_bruteforce(q, Vec3(0.0, 1.0, 0.0), 0.45)
    assert_equal(r_kd[1], r_bf[1])
    assert_true(abs(Float64(r_kd[0].x - r_bf[0].x)) < 1e-4)
    print("[PASS] test_photongi_kdtree_exact_parity")


def test_woodcock_volumes_and_priority_stack() raises:
    var wd = woodcock_delta_tracking_transmittance(2.0, 1.25, 8000)
    assert_true(wd[3])
    assert_true(wd[2] < 3.5)

    var fwd = henyey_greenstein_pdf(1.0, 0.7)
    var back = henyey_greenstein_pdf(-1.0, 0.7)
    assert_true(fwd > back * 20.0)

    var stack = VolumePriorityStack()
    assert_true(abs(stack.active_volume().ior - 1.0) < 1e-6)
    stack.push_volume(VolumeMedium(1, LUX_VOL_HOMOGENEOUS, 10, 1.333, 0.05, 0.02, 0.6))
    assert_true(abs(stack.active_volume().ior - 1.333) < 1e-6)
    stack.push_volume(VolumeMedium(2, LUX_VOL_CLEAR, 20, 1.52, 0.01, 0.0, 0.0))
    assert_true(abs(stack.active_volume().ior - 1.52) < 1e-6)
    assert_true(stack.pop_volume(1))
    assert_true(abs(stack.active_volume().ior - 1.52) < 1e-6)
    assert_true(stack.pop_volume(2))
    assert_true(abs(stack.active_volume().ior - 1.0) < 1e-6)
    print("[PASS] test_woodcock_volumes_and_priority_stack")


def test_light_groups_and_image_pipeline() raises:
    var film = LuxFilm(24, 16, 4)
    for y in range(16):
        for x in range(24):
            film.add_group_radiance(0, x, y, Vec3(1.2, 1.0, 0.8))
            film.add_group_radiance(1, x, y, Vec3(0.1, 0.3, 0.6))
    var g1 = List[Float64]()
    g1.append(1.0)
    g1.append(0.2)
    g1.append(0.0)
    g1.append(0.0)
    var g2 = List[Float64]()
    g2.append(0.0)
    g2.append(2.0)
    g2.append(0.0)
    g2.append(0.0)
    var tints = List[Vec3]()
    for _ in range(4):
        tints.append(Vec3(1.0, 1.0, 1.0))

    var p1 = film.run_image_pipeline(g1, tints, use_reinhard02=False)
    var p2 = film.run_image_pipeline(g2, tints, use_reinhard02=True)
    assert_true(p1[1] > 0.05 and p2[1] > 0.05)
    assert_true(abs(p1[0] - p2[0]) > 0.05)
    print("[PASS] test_light_groups_and_image_pipeline")


def test_full_luxcore_suite_json() raises:
    var js = run_luxcore_full_suite()
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"spectral":' in js)
    assert_true('"bidir_photongi":' in js)
    assert_true('"volumes":' in js)
    assert_true('"pipeline":' in js)
    print("[PASS] test_full_luxcore_suite_json")


def main() raises:
    test_spectral_cauchy_prism_and_cie1931()
    test_thin_film_airy_and_furnace_conservation()
    test_sobol_qmc_and_kelemen_pssmlt()
    test_bidir_vcm_sds_caustics_and_mis()
    test_photongi_kdtree_exact_parity()
    test_woodcock_volumes_and_priority_stack()
    test_light_groups_and_image_pipeline()
    test_full_luxcore_suite_json()
    print("=== ALL 8/8 LUXCORE TRANSPORT TESTS PASSED ===")
