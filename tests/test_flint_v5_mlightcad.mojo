"""Flint v5 MLightCAD Capabilities Regression Suite (`tests/test_flint_v5_mlightcad.mojo`).

Verifies:
1. Pure-Mojo R2000/AC1015 ASCII DXF round-trip (`export_dxf` -> `parse_dxf`) preserving layers,
   LINE, LWPOLYLINE, CIRCLE, ARC, TEXT, and exact 2D bounds.
2. DXF closed contours + inner hole cutouts -> watertight 3D `BRepSolid` extrusion (`dxf_to_brep_solids`),
   validated for manifoldness and positive volume (`brep_validate`, `brep_measure`).
3. Geometric CAD revision diff (`diff_dxf_documents`) invariant to entity reordering & line reversal,
   accurately detecting unchanged/deleted/added/modified entities + generating scalloped revision clouds.
4. Single-file self-contained offline interactive CAD HTML viewer & diff viewer (`export_dxf_viewer_html`,
   `export_dxf_diff_html`) with zero external CDN URLs.
"""
from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.dxf import (
    DxfDocument,
    dxf_preset_bracket_v1,
    dxf_preset_bracket_v2,
    dxf_preset_floorplan_v1,
    dxf_to_brep_solids,
    export_dxf,
    parse_dxf,
)
from flint.procedural.dxf_diff import diff_dxf_documents
from flint.studio.dxf_html import export_dxf_diff_html, export_dxf_viewer_html


def _contains(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return True
    if len(nb) > len(hb):
        return False
    for i in range(len(hb) - len(nb) + 1):
        var ok = True
        for j in range(len(nb)):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def test_dxf_ascii_roundtrip() raises:
    var orig = dxf_preset_floorplan_v1()
    var dxf_text = export_dxf(orig)
    assert_true(_contains(dxf_text, "AC1015"))
    assert_true(_contains(dxf_text, "ENTITIES"))
    assert_true(_contains(dxf_text, "LWPOLYLINE"))
    assert_true(_contains(dxf_text, "ARC"))
    assert_true(_contains(dxf_text, "EOF"))

    var parsed = parse_dxf(dxf_text, "roundtrip")
    assert_equal(len(parsed.entities), len(orig.entities))
    assert_true(len(parsed.layers) >= len(orig.layers))
    var b0 = orig.compute_bounds()
    var b1 = parsed.compute_bounds()
    assert_true(abs(b0[0].x - b1[0].x) < Float32(1e-3))
    assert_true(abs(b0[1].x - b1[1].x) < Float32(1e-3))
    assert_true(abs(b0[1].y - b1[1].y) < Float32(1e-3))


def test_dxf_to_brep_extrusion_with_holes() raises:
    var bracket = dxf_preset_bracket_v1()
    var solids = dxf_to_brep_solids(bracket, Float32(10.0))
    # 1 outer 120x80mm plate with 5 interior circular holes subtracted cleanly!
    assert_equal(len(solids), 1)
    var val = brep_validate(solids[0])
    assert_true(val.is_manifold)
    assert_true(val.is_closed)
    var meas = brep_measure(solids[0])
    # Solid rect volume = 0.12 * 0.08 * 0.01 = 9.6e-5 m^3; minus 4x pi*0.0032^2*0.01 + pi*0.014^2*0.01 (~7.4e-6) -> ~8.86e-5
    assert_true(meas.volume > Float64(8.0e-5) and meas.volume < Float64(9.2e-5))


def test_dxf_revision_diff_and_scalloped_clouds() raises:
    # 1. Identical drawing with reversed line endpoints & reordered entities -> 0 changes!
    var a = DxfDocument("rev0", "mm")
    a.add_line(0.0, 0.0, 50.0, 0.0, "WALLS")
    a.add_circle(25.0, 25.0, 5.0, "HOLES")

    var b = DxfDocument("rev0_reordered", "mm")
    b.add_circle(25.0, 25.0, 5.0, "HOLES")
    b.add_line(50.0, 0.0, 0.0, 0.0, "WALLS")  # reversed direction!

    var d_same = diff_dxf_documents(a, b)
    assert_equal(d_same.unchanged_count, 2)
    assert_equal(d_same.added_count, 0)
    assert_equal(d_same.deleted_count, 0)
    assert_equal(d_same.modified_count, 0)
    assert_equal(len(d_same.clouds), 0)

    # 2. Bracket Rev A vs Rev B: detects modified center bore (R14->R18), modified title, 2 added dowel holes, 1 deleted legacy note
    var rev_a = dxf_preset_bracket_v1()
    var rev_b = dxf_preset_bracket_v2()
    var diff = diff_dxf_documents(rev_a, rev_b)
    assert_true(diff.unchanged_count >= 7)
    assert_true(diff.modified_count >= 1)
    assert_true(diff.added_count >= 2)
    assert_true(diff.deleted_count >= 1)
    assert_true(len(diff.clouds) >= 1)
    for ci in range(len(diff.clouds)):
        assert_true(len(diff.clouds[ci].scallop_points) >= 16)


def test_offline_self_contained_cad_html_export() raises:
    var rev_a = dxf_preset_bracket_v1()
    var rev_b = dxf_preset_bracket_v2()
    var viewer_html = export_dxf_viewer_html(rev_a)
    assert_true(_contains(viewer_html, "<!DOCTYPE html>"))
    assert_true(_contains(viewer_html, "<canvas"))
    assert_true(_contains(viewer_html, "OUTLINE"))
    assert_false(_contains(viewer_html, "https://"))
    assert_false(_contains(viewer_html, "http://"))

    var diff = diff_dxf_documents(rev_a, rev_b)
    var diff_html = export_dxf_diff_html(diff, rev_b.layers)
    assert_true(_contains(diff_html, '"is_diff":true'))
    assert_true(_contains(diff_html, '"clouds":['))
    assert_false(_contains(diff_html, "https://"))


def main() raises:
    test_dxf_ascii_roundtrip()
    print("[PASS] test_dxf_ascii_roundtrip")
    test_dxf_to_brep_extrusion_with_holes()
    print("[PASS] test_dxf_to_brep_extrusion_with_holes")
    test_dxf_revision_diff_and_scalloped_clouds()
    print("[PASS] test_dxf_revision_diff_and_scalloped_clouds")
    test_offline_self_contained_cad_html_export()
    print("[PASS] test_offline_self_contained_cad_html_export")
    print("ALL MLIGHTCAD TESTS PASSED (4/4)")
