"""Flint v5 Test — Native MAX 26.8 GPU Fflate DEFLATE/ZLIB/GZIP/ZIP (`flint.core.fflate_gpu`)."""

from std.testing import assert_equal, assert_true
from flint.core.fflate_gpu import run_fflate_gpu_suite


def main() raises:
    var s = run_fflate_gpu_suite()
    var ratio = Float32(s.raw_bytes) / Float32(max(Int32(1), s.deflate_bytes))
    print(
        "[MAX 26.8 GPU Fflate] GPU=" + String(s.used_gpu)
        + " raw=" + String(s.raw_bytes)
        + " deflate=" + String(s.deflate_bytes) + " (" + String(ratio) + "x)"
        + " zlib=" + String(s.zlib_bytes)
        + " gzip=" + String(s.gzip_bytes)
        + " zip=" + String(s.zip_bytes) + " (" + String(s.zip_entries) + " files)"
        + " exact(def/zlb/gz/zip)=" + String(s.deflate_exact) + "/" + String(s.zlib_exact) + "/" + String(s.gzip_exact) + "/" + String(s.zip_exact)
        + " gpu_chunks=" + String(s.gpu_chunks)
        + " crc_mis=" + String(s.crc32_mismatches)
        + " adler_mis=" + String(s.adler32_mismatches)
        + " ent_err=" + String(s.entropy_max_err)
    )

    assert_true(s.deflate_exact)
    assert_true(s.zlib_exact)
    assert_true(s.gzip_exact)
    assert_true(s.zip_exact)
    assert_equal(Int(s.zip_entries), 3)
    assert_equal(Int(s.crc32_mismatches), 0)
    assert_equal(Int(s.adler32_mismatches), 0)
    assert_true(s.entropy_max_err < Float32(1e-5))
    assert_true(ratio > Float32(8.0))
    print("[MAX 26.8 GPU Fflate] Bit-exact DEFLATE/ZLIB/GZIP/PKZIP + 64-chunk GPU checksum/entropy PASS")
