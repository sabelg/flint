"""Flint v5 — MAX 26.8 GPU SAM-3D Body (MHR) & Objects (FlexiCubes) Verification Suite."""

from std.collections import List
from std.math import abs, cos, sin, sqrt
from std.testing import assert_equal, assert_true
from flint.ml.sam3d_gpu import (
    parse_gguf_header,
    run_sam3d_dinov3_gpu,
    run_sam3d_flexicubes_gpu,
    run_sam3d_mhr_lbs_gpu,
)


def test_gguf_v3_header_parser() raises:
    # Construct valid GGUF v3 header (magic="GGUF", version=3, tensors=342, kv=18)
    var buf = List[UInt8](capacity=24)
    buf.append(UInt8(0x47)); buf.append(UInt8(0x47)); buf.append(UInt8(0x55)); buf.append(UInt8(0x46))
    buf.append(UInt8(3)); buf.append(UInt8(0)); buf.append(UInt8(0)); buf.append(UInt8(0))
    # 342 = 0x0156
    buf.append(UInt8(0x56)); buf.append(UInt8(0x01))
    for _ in range(6):
        buf.append(UInt8(0))
    # 18 = 0x12
    buf.append(UInt8(18))
    for _ in range(7):
        buf.append(UInt8(0))
    var hdr = parse_gguf_header(buf)
    assert_true(hdr.valid)
    assert_equal(hdr.version, UInt32(3))
    assert_equal(hdr.tensor_count, UInt64(342))
    assert_equal(hdr.kv_count, UInt64(18))


def test_sam3d_dinov3_patch_rope_gpu() raises:
    var gw = 16; var gh = 16; var ps = 14; var edim = 64
    var iw = gw * ps; var ih = gh * ps
    var img = List[Float32](capacity=iw * ih * 3)
    for y in range(ih):
        for x in range(iw):
            img.append(Float32(x) / Float32(iw))
            img.append(Float32(y) / Float32(ih))
            img.append(Float32(0.5) + Float32(0.3) * sin(Float32(x + y) * Float32(0.05)))
    var w = List[Float32](capacity=edim * 3)
    for d in range(edim):
        w.append(cos(Float32(d) * Float32(0.21)))
        w.append(sin(Float32(d) * Float32(0.37)))
        w.append(cos(Float32(d) * Float32(0.13) + Float32(0.7)))

    var res = run_sam3d_dinov3_gpu(img, w, gw, gh, ps, edim)
    assert_true(res[0], "Expected NVIDIA GB10 GPU DINOv3 patch+RoPE execution")
    var toks = res[1].copy()
    assert_equal(len(toks), gw * gh * edim)
    # Check normalized energy of token 0
    var norm2: Float32 = 0.0
    for d in range(edim):
        norm2 += toks[d] * toks[d]
    print("[MAX 26.8 GPU SAM-3D DINOv3] 224x224 -> 256x64 RoPE tokens  GPU=True  tok0_rms=", sqrt(norm2 / Float32(edim)))
    assert_true(abs(sqrt(norm2 / Float32(edim)) - Float32(1.0)) < Float32(0.05))


def test_sam3d_mhr_lbs_gpu_parity() raises:
    # 4,096 MHR body vertices x 24 joints with rigid rotation + translation + blendshape beta
    var nv = 4096
    var nj = 24
    var rest = List[Float32](capacity=nv * 3)
    var basis = List[Float32](capacity=nv * 3)
    var jidx = List[Int32](capacity=nv * 4)
    var jw = List[Float32](capacity=nv * 4)
    var jmats = List[Float32](capacity=nj * 12)

    for j in range(nj):
        var ang = Float32(j) * Float32(0.08)
        var ca = cos(ang); var sa = sin(ang)
        jmats.append(ca); jmats.append(-sa); jmats.append(0.0); jmats.append(Float32(j) * Float32(0.01))
        jmats.append(sa); jmats.append(ca); jmats.append(0.0); jmats.append(Float32(0.05))
        jmats.append(0.0); jmats.append(0.0); jmats.append(1.0); jmats.append(Float32(-0.02))

    for v in range(nv):
        rest.append(sin(Float32(v) * Float32(0.11)) * Float32(0.4))
        rest.append(Float32(v) / Float32(nv) * Float32(1.75))
        rest.append(cos(Float32(v) * Float32(0.17)) * Float32(0.25))
        basis.append(Float32(0.02)); basis.append(Float32(0.01)); basis.append(Float32(-0.015))
        var j0 = v % nj
        var j1 = (v + 1) % nj
        jidx.append(Int32(j0)); jidx.append(Int32(j1)); jidx.append(Int32(0)); jidx.append(Int32(0))
        jw.append(Float32(0.75)); jw.append(Float32(0.25)); jw.append(Float32(0.0)); jw.append(Float32(0.0))

    var beta: Float32 = 0.65
    var res = run_sam3d_mhr_lbs_gpu(rest, basis, jidx, jw, jmats, beta)
    assert_true(res[0], "Expected GPU MHR LBS execution")
    var out = res[1].copy()

    # Verify exact CPU vs GPU parity across all 4,096 vertices
    var max_err: Float32 = 0.0
    for v in range(nv):
        var bx = rest[v * 3 + 0] + beta * basis[v * 3 + 0]
        var by = rest[v * 3 + 1] + beta * basis[v * 3 + 1]
        var bz = rest[v * 3 + 2] + beta * basis[v * 3 + 2]
        var sx: Float32 = 0.0; var sy: Float32 = 0.0; var sz: Float32 = 0.0
        for k in range(2):
            var w = jw[v * 4 + k]
            var mo = Int(jidx[v * 4 + k]) * 12
            sx += w * (jmats[mo + 0] * bx + jmats[mo + 1] * by + jmats[mo + 2] * bz + jmats[mo + 3])
            sy += w * (jmats[mo + 4] * bx + jmats[mo + 5] * by + jmats[mo + 6] * bz + jmats[mo + 7])
            sz += w * (jmats[mo + 8] * bx + jmats[mo + 9] * by + jmats[mo + 10] * bz + jmats[mo + 11])
        max_err = max(max_err, abs(out[v * 3 + 0] - sx))
        max_err = max(max_err, abs(out[v * 3 + 1] - sy))
        max_err = max(max_err, abs(out[v * 3 + 2] - sz))

    print("[MAX 26.8 GPU SAM-3D MHR LBS] 4096 verts x 24 joints  GPU=True  max_CPU_GPU_err=", max_err, " m")
    assert_true(max_err < Float32(1e-5))


def test_sam3d_objects_flexicubes_gpu() raises:
    # 32x32x32 FlexiCubes volume from painted circular-vase silhouette mask
    var n = 32
    var mask = List[Float32](capacity=n * n)
    for gy in range(n):
        var ny = (Float32(gy) + Float32(0.5)) / Float32(n) * Float32(2.0) - Float32(1.0)
        for gx in range(n):
            var nx = (Float32(gx) + Float32(0.5)) / Float32(n) * Float32(2.0) - Float32(1.0)
            var rad = Float32(0.42) + Float32(0.14) * sin(ny * Float32(3.14159))
            var inside = abs(ny) < Float32(0.72) and abs(nx) < rad
            mask.append(Float32(1.0) if inside else Float32(0.0))

    var res = run_sam3d_flexicubes_gpu(mask, n, 0.72)
    print(
        "[MAX 26.8 GPU SAM-3D FlexiCubes] 32^3 grid  GPU=",
        res[0],
        " surface_cells=",
        res[1],
        " silhouette_IoU=",
        res[2],
    )
    assert_true(res[0], "Expected GPU FlexiCubes execution")
    assert_true(res[1] > 400)
    assert_true(res[2] > Float32(0.99), "Expected >0.99 front silhouette IoU")


def main() raises:
    test_gguf_v3_header_parser()
    test_sam3d_dinov3_patch_rope_gpu()
    test_sam3d_mhr_lbs_gpu_parity()
    test_sam3d_objects_flexicubes_gpu()
    print("[PASS] Flint SAM-3D MAX 26.8 GPU Body + Objects Engine Verified!")
