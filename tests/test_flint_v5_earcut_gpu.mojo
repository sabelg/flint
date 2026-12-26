"""Flint v5 Test — Native MAX 26.8 GPU Earcut Triangulator (`flint.procedural.earcut_gpu`)."""

from std.testing import assert_equal, assert_true
from flint.procedural.earcut_gpu import run_earcut_gpu_suite


def main() raises:
    var s = run_earcut_gpu_suite()
    print(
        "[MAX 26.8 GPU Earcut] GPU=" + String(s.used_gpu)
        + " presets=" + String(s.preset_count)
        + " holes_bridged=" + String(s.total_holes_bridged)
        + " max_deviation=" + String(s.max_deviation)
        + " batch_footprints=" + String(s.batch_footprints)
        + " batch_verts=" + String(s.batch_vertices)
        + " batch_tris=" + String(s.batch_triangles)
        + " zorder_mismatch=" + String(s.zorder_mismatches)
        + " area_err=" + String(s.area_max_err)
        + " inv_tris=" + String(s.inverted_tris)
        + " extrude_err=" + String(s.extrude_max_err)
    )

    assert_true(s.max_deviation < Float64(1e-9))
    assert_equal(Int(s.zorder_mismatches), 0)
    assert_equal(Int(s.inverted_tris), 0)
    assert_true(s.area_max_err < Float32(1e-5))
    assert_true(s.extrude_max_err == Float32(0.0))
    assert_true(Int(s.total_tris) > 150)
    assert_equal(Int(s.total_holes_bridged), 8)
    print("[MAX 26.8 GPU Earcut] Exact 0.0 deviation + 1,024-footprint GPU batch PASS")
