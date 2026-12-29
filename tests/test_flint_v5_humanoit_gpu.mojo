"""Flint v5 — MAX 26.8 GPU Humanoit Character, Strand Hair & 2D Garment Sewing Verification Suite."""

from std.testing import assert_equal, assert_true
from flint.anim.humanoit_gpu import run_humanoit_gpu_suite


def main() raises:
    var res = run_humanoit_gpu_suite()
    print(
        "[MAX 26.8 GPU Humanoit] GPU=", res[0],
        " morph_err=", res[1], "m",
        " hair_nodes=", res[2],
        " hair_clips=", res[3],
        " garment_clips=", res[4],
    )
    assert_true(res[0], "Expected NVIDIA GB10 MAX 26.8 GPU execution")
    assert_true(res[1] < Float32(1e-5), "Parametric body/face morph must match CPU reference")
    assert_equal(res[2], 24576)
    assert_equal(res[3], 0)
    assert_equal(res[4], 0)
    print("[PASS] Flint Humanoit MAX 26.8 GPU Character/Hair/Garment Engine Verified!")
