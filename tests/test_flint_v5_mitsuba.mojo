"""Standalone Pure-Mojo v5 unit test suite for `flint.render.mitsuba_diff`."""

from std.math import abs, atan, cos
from std.testing import assert_true

from flint.core.math import Vec3
from flint.render.mitsuba_diff import (
    MI_PI,
    StokesVec,
    jakob_hanika_eval,
    mueller_conductor_reflection,
    mueller_dielectric_reflection,
    mueller_linear_polarizer,
    mueller_retarder,
    run_largesteps_regularization_demo,
    run_mitsuba_full_suite,
    run_prb_inverse_optimization,
    run_projective_silhouette_recovery,
    run_volprim_rf_diff_step,
    upsample_srgb_to_spectrum_coeffs,
    verify_prb_gradients_vs_fd,
)


def test_prb_replay_gradients_match_fd() raises:
    var res = verify_prb_gradients_vs_fd()
    assert_true(res[1])
    assert_true(res[0] < 1e-3)
    print("[PASS] test_prb_replay_gradients_match_fd (max_rel_err =", res[0], ")")


def test_prb_inverse_albedo_recovery() raises:
    var res = run_prb_inverse_optimization(80)
    assert_true(res[5])
    assert_true(res[1] < res[0] * 0.01)
    assert_true(res[2] < 0.02)
    print("[PASS] test_prb_inverse_albedo_recovery (mae =", res[2], ")")


def test_projective_silhouette_edge_recovery() raises:
    var res = run_projective_silhouette_recovery(70)
    assert_true(res[3])
    assert_true(res[1] < res[0] * 0.02)
    assert_true(res[2] < 0.015)
    print("[PASS] test_projective_silhouette_edge_recovery (param_err =", res[2], ")")


def test_largesteps_laplacian_regularization() raises:
    var res = run_largesteps_regularization_demo(32)
    assert_true(res[4])
    assert_true(res[3] * 3.5 < res[2])
    assert_true(res[1] < res[0])
    print("[PASS] test_largesteps_laplacian_regularization")


def test_mueller_brewster_and_malus() raises:
    var theta_b = atan(1.5)
    var s_brew = mueller_dielectric_reflection(cos(theta_b), 1.0, 1.5).apply(StokesVec(1.0, 0.0, 0.0, 0.0))
    assert_true(s_brew.is_physical())
    assert_true(abs(s_brew.degree_of_polarization() - 1.0) < 1e-6)
    var s_ext = mueller_linear_polarizer(0.5 * MI_PI).apply(s_brew)
    assert_true(s_ext.i < 1e-10)

    var s_malus = mueller_linear_polarizer(MI_PI / 3.0).apply(StokesVec(1.0, 1.0, 0.0, 0.0))
    assert_true(abs(s_malus.i - 0.25) < 1e-9)
    print("[PASS] test_mueller_brewster_and_malus")


def test_mueller_qwp_and_gold_conductor() raises:
    var s_circ = mueller_retarder(0.5 * MI_PI, 0.25 * MI_PI).apply(StokesVec(1.0, 1.0, 0.0, 0.0))
    assert_true(s_circ.is_physical())
    assert_true(abs(abs(s_circ.v) - 1.0) < 1e-9)

    var s_gold = mueller_conductor_reflection(cos(MI_PI / 3.0), 0.27, 2.95).apply(StokesVec(1.0, 0.0, 1.0, 0.0))
    assert_true(s_gold.is_physical())
    assert_true(abs(s_gold.v) > 0.20)
    print("[PASS] test_mueller_qwp_and_gold_conductor")


def test_jakob_hanika_upsampling_and_volprim_rf() raises:
    var fit = upsample_srgb_to_spectrum_coeffs(Vec3(0.75, 0.30, 0.20))
    assert_true(fit[3] < 0.01)
    for lam in range(380, 781, 25):
        var r = jakob_hanika_eval(Float64(lam), fit[0], fit[1], fit[2])
        assert_true(r > 0.0 and r < 1.0)

    var vp = run_volprim_rf_diff_step(60)
    assert_true(vp[2])
    print("[PASS] test_jakob_hanika_upsampling_and_volprim_rf")


def test_full_mitsuba_suite_json() raises:
    var js = run_mitsuba_full_suite()
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"prb":' in js and '"projective":' in js and '"largesteps":' in js and '"polarized":' in js)
    print("[PASS] test_full_mitsuba_suite_json")


def main() raises:
    test_prb_replay_gradients_match_fd()
    test_prb_inverse_albedo_recovery()
    test_projective_silhouette_edge_recovery()
    test_largesteps_laplacian_regularization()
    test_mueller_brewster_and_malus()
    test_mueller_qwp_and_gold_conductor()
    test_jakob_hanika_upsampling_and_volprim_rf()
    test_full_mitsuba_suite_json()
    print("=== ALL 8/8 MITSUBA 3 DIFF/POLARIZED TESTS PASSED ===")
