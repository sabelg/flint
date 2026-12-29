"""Standalone Pure-Mojo v5 unit test suite for `flint.render.appleseed_vfx`."""

from std.math import abs
from std.testing import assert_true

from flint.core.math import Vec3
from flint.render.appleseed_vfx import (
    AS_PI,
    build_double_gauss_50mm_lens,
    cryptomatte_hash_to_safe_u32,
    eval_chiang_hair_lobes,
    kulla_conty_multiscatter_furnace,
    murmurhash3_32,
    run_adaptive_tile_and_cryptomatte_demo,
    run_appleseed_full_suite,
    run_lighttree_many_light_bench,
    run_multilens_optics_suite,
    run_random_walk_bssrdf_slab,
    trace_multilens_ray,
    verify_burley_bssrdf_normalization,
)


def test_lighttree_512_lights_variance_reduction() raises:
    var r = run_lighttree_many_light_bench(512, 2048)
    assert_true(r[4])
    assert_true(r[3] > r[2] * 10.0)
    print("[PASS] test_lighttree_512_lights_variance_reduction (speedup_x =", r[3] / r[2], ")")


def test_kulla_conty_ggx_multiscatter_furnace() raises:
    var kc = kulla_conty_multiscatter_furnace(0.90)
    assert_true(kc[3])
    assert_true(kc[0] < 0.78)
    assert_true(abs(kc[2] - 1.0) < 1e-4)
    print("[PASS] test_kulla_conty_ggx_multiscatter_furnace (ss =", kc[0], "ms_total =", kc[2], ")")


def test_chiang_hair_bsdf_lobes() raises:
    var front = eval_chiang_hair_lobes(0.2, 0.2, 0.1)
    var back = eval_chiang_hair_lobes(0.2, -0.2, AS_PI)
    assert_true(front[0].x > 0.0 and front[2].x > 0.0)
    # Warm melanin absorbs blue faster than red in transmitted TT lobe
    assert_true(back[1].x > back[1].z * 2.0)
    print("[PASS] test_chiang_hair_bsdf_lobes")


def test_burley_normalized_diffusion_bssrdf() raises:
    var bn = verify_burley_bssrdf_normalization(0.82, 2.5)
    assert_true(bn[2])
    assert_true(bn[1] < 5e-4)
    print("[PASS] test_burley_normalized_diffusion_bssrdf (err =", bn[1], ")")


def test_random_walk_bssrdf_slab_conservation() raises:
    var thin = run_random_walk_bssrdf_slab(1.5, 1.2, 0.08, 0.4, 3000)
    var thick = run_random_walk_bssrdf_slab(6.0, 1.2, 0.08, 0.4, 3000)
    assert_true(abs((thin[0] + thin[1] + thin[2]) - 1.0) < 1e-9)
    assert_true(abs((thick[0] + thick[1] + thick[2]) - 1.0) < 1e-9)
    assert_true(thin[1] > thick[1] * 2.0)
    print("[PASS] test_random_walk_bssrdf_slab_conservation (thin_T =", thin[1], "thick_T =", thick[1], ")")


def test_cryptomatte_murmurhash3_and_adaptive_sampler() raises:
    var h1 = cryptomatte_hash_to_safe_u32(murmurhash3_32("hero_character"))
    var h2 = cryptomatte_hash_to_safe_u32(murmurhash3_32("glass_prism"))
    assert_true(h1 != h2)
    # Verify IEEE-754 exponent is strictly in [1..254] (never NaN/Inf/denormal)
    var exp1 = (h1 >> 23) & UInt32(0xFF)
    var exp2 = (h2 >> 23) & UInt32(0xFF)
    assert_true(exp1 >= 1 and exp1 <= 254 and exp2 >= 1 and exp2 <= 254)

    var adp = run_adaptive_tile_and_cryptomatte_demo()
    assert_true('"all_ok":true' in adp)
    print("[PASS] test_cryptomatte_murmurhash3_and_adaptive_sampler")


def test_multilens_double_gauss_optics() raises:
    var lens = build_double_gauss_50mm_lens()
    var parax = trace_multilens_ray(lens, Vec3(0.0, 1.0, -5.0), Vec3(0.0, 0.0, 1.0))
    assert_true(parax[0])
    var js = run_multilens_optics_suite()
    assert_true('"all_ok":true' in js)
    assert_true('"cats_eye_vignetting_ok":true' in js)
    print("[PASS] test_multilens_double_gauss_optics")


def test_full_appleseed_suite_json() raises:
    var js = run_appleseed_full_suite()
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"lighttree":' in js and '"ggx_hair":' in js and '"bssrdf":' in js and '"multilens":' in js)
    print("[PASS] test_full_appleseed_suite_json")


def main() raises:
    test_lighttree_512_lights_variance_reduction()
    test_kulla_conty_ggx_multiscatter_furnace()
    test_chiang_hair_bsdf_lobes()
    test_burley_normalized_diffusion_bssrdf()
    test_random_walk_bssrdf_slab_conservation()
    test_cryptomatte_murmurhash3_and_adaptive_sampler()
    test_multilens_double_gauss_optics()
    test_full_appleseed_suite_json()
    print("=== ALL 8/8 APPLESEED VFX TESTS PASSED ===")
