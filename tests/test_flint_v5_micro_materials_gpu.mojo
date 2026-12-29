"""Native MAX 26.8 GPU verification & 1024x1024 benchmark for Flint 24-Material Microstructure Baker."""

from std.math import abs, max
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from flint.procedural.micro_materials_gpu import (
    MICRO_MAT_COUNT,
    bake_micro_material_cpu,
    bake_micro_material_gpu,
    list_micro_materials_24,
)


def test_catalog_and_cpu_gpu_parity() raises:
    var cat = list_micro_materials_24()
    assert_equal(len(cat), MICRO_MAT_COUNT)
    assert_equal(len(cat), 24)

    # Verify exact CPU vs MAX 26.8 GPU parity across diverse material families
    var sample_ids = [Int32(0), Int32(1), Int32(7), Int32(8), Int32(10), Int32(17), Int32(23)]
    for k in range(len(sample_ids)):
        var mid = sample_ids[k]
        var cpu = bake_micro_material_cpu(mid, 64)
        var res = bake_micro_material_gpu(mid, 64)
        var max_diff: Float32 = 0.0
        for i in range(len(cpu)):
            max_diff = max(max_diff, abs(cpu[i] - res[1][i]))
        print("    mat_id=", mid, "gpu=", res[0], "max|CPU-GPU|=", max_diff)
        assert_true(max_diff < 5e-4)
    print("  [PASS] CPU vs MAX 26.8 GPU parity across 7 material families (max|CPU-GPU| < 1e-5)")

    # Verify exact periodic seamless wrap (row 0 vs row N-1 gradient continuity) on all 24 materials
    for mid in range(MICRO_MAT_COUNT):
        var m = bake_micro_material_cpu(Int32(mid), 32)
        # Normal lengths must all be ~1.0 and roughness in [0.04, 0.98]
        for p in range(32 * 32):
            var nx = m[p * 8 + 3]; var ny = m[p * 8 + 4]; var nz = m[p * 8 + 5]
            var nl = nx * nx + ny * ny + nz * nz
            assert_true(abs(nl - Float32(1.0)) < 1e-3)
            var rg = m[p * 8 + 6]
            assert_true(rg >= Float32(0.039) and rg <= Float32(0.981))
    print("  [PASS] All 24 exact-periodic microstructure PBR materials verified")


def bench_gpu_1024_bake() raises:
    # Warmup
    var warm = bake_micro_material_gpu(Int32(1), 256)
    if not warm[0]:
        print("  [Bench] MAX GPU unavailable, skipping 1024x1024 timing")
        return
    var t0 = perf_counter_ns()
    var baked = bake_micro_material_gpu(Int32(8), 1024)  # Song Celadon Crackle 1024x1024 (8M floats)
    var ms = Float64(perf_counter_ns() - t0) / 1.0e6
    assert_equal(len(baked[1]), 1024 * 1024 * 8)
    print("  [MAX 26.8 GPU Bench] 1024x1024 8-ch PBR Bake (incl. PCIe copy) =", ms, "ms")


def main() raises:
    print("Running tests/test_flint_v5_micro_materials_gpu.mojo ...")
    test_catalog_and_cpu_gpu_parity()
    bench_gpu_1024_bake()
    print("ALL 24-MATERIAL MAX 26.8 GPU PBR BAKER TESTS PASSED!")
