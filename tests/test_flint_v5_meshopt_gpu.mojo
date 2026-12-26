"""Flint v5 Test — Native MAX 26.8 GPU MeshOptimizer (`flint.assets.meshopt_gpu`)."""

from std.testing import assert_equal, assert_true
from flint.assets.meshopt_gpu import run_meshopt_gpu_suite


def main() raises:
    var s = run_meshopt_gpu_suite(128, 64)
    print(
        "[MAX 26.8 GPU MeshOpt] GPU=" + String(s.used_gpu)
        + " tris=" + String(s.tri_count)
        + " ACMR=" + String(s.raw_acmr) + "->" + String(s.opt_acmr)
        + " overfetch=" + String(s.raw_overfetch) + "->" + String(s.opt_overfetch)
        + " meshlets=" + String(s.meshlet_count)
        + " culled=" + String(s.cone_culled_count)
        + " cull_mismatch=" + String(s.cull_mismatches)
        + " morton_mismatch=" + String(s.morton_mismatches)
        + " quant_pos_err=" + String(s.quant_max_pos_err)
        + " quant_nrm_err=" + String(s.quant_max_nrm_err)
        + " vtx_bytes=" + String(s.vtx_raw_bytes) + "->" + String(s.vtx_codec_bytes)
        + " idx_bytes=" + String(s.idx_raw_bytes) + "->" + String(s.idx_codec_bytes)
        + " exact_vtx=" + String(s.vtx_roundtrip_exact)
        + " exact_idx=" + String(s.idx_roundtrip_exact)
    )

    assert_equal(Int(s.cull_mismatches), 0)
    assert_equal(Int(s.morton_mismatches), 0)
    assert_true(s.vtx_roundtrip_exact)
    assert_true(s.idx_roundtrip_exact)
    # Vertex cache optimization must drastically improve ACMR (< 1.0 vs > 2.5 scrambled)
    assert_true(s.opt_acmr < Float32(1.0))
    assert_true(s.opt_acmr < s.raw_acmr * Float32(0.5))
    # Vertex fetch optimization must cut memory overfetch cleanly
    assert_true(s.opt_overfetch < s.raw_overfetch * Float32(0.5))
    # Quantization accuracy bounds
    assert_true(s.quant_max_pos_err < Float32(2e-4))
    assert_true(s.quant_max_nrm_err < Float32(0.03))
    # Combined vertex+index codecs must achieve > 4.0x total compression
    var raw_total = Float32(s.vtx_raw_bytes + s.idx_raw_bytes)
    var cmp_total = Float32(s.vtx_codec_bytes + s.idx_codec_bytes)
    var ratio = raw_total / cmp_total
    print("[MAX 26.8 GPU MeshOpt] Total Compression Ratio=" + String(ratio) + "x PASS")
    assert_true(ratio > Float32(4.0))
    # Normal-cone culling must cull back-facing meshlets
    assert_true(Int(s.cone_culled_count) > 10)
