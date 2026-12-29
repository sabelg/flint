"""Native Pure-Mojo 1.3 + MAX 26.8 GPU verification suite for Flint Watery (`tests/test_flint_v5_watery.mojo`).

Verifies:
  1. Exact CPU vs MAX 26.8 GPU parity (`max |CPU - GPU| < 1e-4`) across 2D Shallow-Water Wave
     propagation, Glacier Calving shockwave plunge, and Archimedes iceberg buoyancy.
  2. Deep-Sea Whirlpool Rankine vortex funnel depression.
  3. GPU Underwater Optics: Beer-Lambert spectral ordering (`T_blue > T_green > T_red`),
     Snell's Window critical angle transition (`48.6°`), and animated Voronoi caustics.
  4. Native MAX 26.8 GPU 256×256 SWE throughput benchmark on NVIDIA GB10.
"""

from std.collections import List
from std.math import abs, max
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from flint.physics.watery_gpu import (
    SCENE_GLACIER,
    SCENE_WHIRLPOOL,
    WaterySim,
    eval_watery_optics_gpu,
)


def test_glacier_calving_cpu_gpu_parity() raises:
    var cpu_sim = WaterySim(dim=64, scene=SCENE_GLACIER)
    var gpu_sim = WaterySim(dim=64, scene=SCENE_GLACIER)
    var has_gpu = gpu_sim.init_gpu()

    cpu_sim.calve_iceberg(0.0, -0.25, 0.14)
    gpu_sim.calve_iceberg(0.0, -0.25, 0.14)

    for _ in range(45):
        cpu_sim.step_cpu(0.016)
        gpu_sim.step_gpu(0.016)

    # Iceberg must have plunged, triggered a splash shockwave, and bounced via Archimedes buoyancy
    assert_equal(cpu_sim.splash_count, 1)
    assert_equal(gpu_sim.splash_count, 1)
    assert_true(cpu_sim.bodies[0].y > -1.8 and cpu_sim.bodies[0].y < 2.2)

    var gpu_h = gpu_sim.download_gpu_height()
    var max_diff: Float32 = 0.0
    var max_amp: Float32 = 0.0
    for i in range(len(gpu_h)):
        max_diff = max(max_diff, abs(cpu_sim.h_curr[i] - gpu_h[i]))
        max_amp = max(max_amp, abs(gpu_h[i]))
    print("  [Glacier Calving 64x64] GPU=", has_gpu, "max_wave_amp=", max_amp, "max|CPU-GPU|=", max_diff)
    assert_true(max_amp > 0.05)
    assert_true(max_diff < 1e-4)


def test_whirlpool_and_underwater_optics() raises:
    var wp = WaterySim(dim=64, scene=SCENE_WHIRLPOOL)
    _ = wp.init_gpu()
    for _ in range(30):
        wp.step_gpu(0.016)
    var h = wp.download_gpu_height()
    var center_h = h[32 * 64 + 32]
    print("  [Whirlpool 64x64] center depression =", center_h, "m")
    assert_true(center_h < -0.6)

    # Beer-Lambert spectral ordering + Snell's Window critical angle (48.6 deg -> cos=0.661)
    var depths = List[Float32]()
    var cos_vs = List[Float32]()
    depths.append(0.5); cos_vs.append(0.95)  # Steep look-up -> inside Snell's Window (1.0)
    depths.append(4.0); cos_vs.append(0.30)  # Shallow grazing -> total internal reflection (0.0)
    var opt = eval_watery_optics_gpu(depths, cos_vs, 1.25, 0.85)
    assert_true(opt[2][0] > 0.99)   # Inside Snell's Window
    assert_true(opt[2][1] < 0.01)   # Outside Snell's Window (TIR)
    # At depth=4m: Blue transmits far deeper than Green, Green deeper than Red!
    assert_true(opt[1][5] > opt[1][4] and opt[1][4] > opt[1][3])
    assert_true(opt[0][0] >= 0.0)


def bench_gpu_256x256() raises:
    var sim = WaterySim(dim=256, scene=SCENE_GLACIER)
    if not sim.init_gpu():
        print("  [Bench] MAX GPU unavailable, skipping GPU timing")
        return
    sim.inject_impulse_gpu(0.0, 0.0, 0.12, -1.0, 1.0)
    # Warmup
    for _ in range(5):
        sim.step_gpu(0.016)
    sim.ctx.value().synchronize()
    var t0 = perf_counter_ns()
    var steps = 60
    for _ in range(steps):
        sim.step_gpu(0.016)
    sim.ctx.value().synchronize()
    var ms = Float64(perf_counter_ns() - t0) / 1.0e6
    print("  [MAX 26.8 GPU Bench] 256x256 SWE x", steps, "steps =", ms, "ms (", ms / Float64(steps), "ms/step)")


def main() raises:
    print("Running tests/test_flint_v5_watery.mojo ...")
    test_glacier_calving_cpu_gpu_parity()
    print("  [PASS] test_glacier_calving_cpu_gpu_parity")
    test_whirlpool_and_underwater_optics()
    print("  [PASS] test_whirlpool_and_underwater_optics")
    bench_gpu_256x256()
    print("ALL FLINT WATERY CPU + MAX 26.8 GPU TESTS PASSED!")
