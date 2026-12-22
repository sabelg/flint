"""Flint v5 — MAX 26.8 GPU Iris-360 360° Panorama Engine Verification Suite."""

from std.collections import List
from std.math import cos, sin
from std.testing import assert_true
from flint.ml.iris360_gpu import (
    compose_iris360_prompt,
    run_iris360_int8_linear_gpu,
    run_iris360_spherical_pipeline_gpu,
)


def test_6direction_prompt_composer() raises:
    var p = compose_iris360_prompt(
        "an alpine lake at dawn",
        ahead="a wooden pier reaching into mirror-calm water",
        overhead="rose-gold sunrise clouds",
        underfoot="weathered cedar planks",
        no_people=True,
    )
    assert_true(Bool(p.find("Ahead:")))
    assert_true(Bool(p.find("Overhead:")))
    assert_true(Bool(p.find("No people are present")))


def test_int8_quantized_linear_gpu() raises:
    var m = 64; var n = 256; var k = 256
    var x = List[Float32](capacity=m * k)
    var w = List[Float32](capacity=n * k)
    for i in range(m * k):
        x.append(sin(Float32(i) * Float32(0.013)))
    for i in range(n * k):
        w.append(cos(Float32(i) * Float32(0.017)) * Float32(0.5))

    var res = run_iris360_int8_linear_gpu(x, w, m, n, k)
    print("[MAX 26.8 GPU Iris-360 Int8 Linear] 64x256x256  GPU=", res[0], " rel_L2=", res[1], " ratio=", res[2], "x")
    assert_true(res[0], "Expected NVIDIA GB10 GPU execution")
    assert_true(res[1] < Float32(0.015), "Int8 quantized GEMM rel L2 must stay < 1.5%")


def test_spherical_projection_and_cubemap_gpu() raises:
    var pw = 128; var ph = 96
    var photo = List[Float32](capacity=pw * ph * 3)
    for y in range(ph):
        for x in range(pw):
            photo.append(Float32(x) / Float32(pw))
            photo.append(Float32(y) / Float32(ph))
            photo.append(Float32(0.65))

    var res = run_iris360_spherical_pipeline_gpu(photo, pw, ph, 512, 256, 64)
    print(
        "[MAX 26.8 GPU Iris-360 Spherical] 512x256 + 6x64^2 cubemap  GPU=",
        res[0],
        " seam_err=",
        res[1],
        " photo_cov=",
        res[2],
        "%  cube_texels=",
        res[3],
    )
    assert_true(res[0], "Expected NVIDIA GB10 GPU execution")
    assert_true(res[1] == Float32(0.0), "Circular ±180° wrap-around seam error must be strictly 0.0")
    assert_true(res[2] > Float32(18.0), "Two 80° FOV photos must cover >18% of 360° equirectangular canvas")


def main() raises:
    test_6direction_prompt_composer()
    test_int8_quantized_linear_gpu()
    test_spherical_projection_and_cubemap_gpu()
    print("[PASS] Flint Iris-360 MAX 26.8 GPU 360° Engine Verified!")
