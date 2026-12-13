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

from flint.core.math import Quat, Vec3
from flint.procedural.brep import (
    BREP_BOOL_SUBTRACT,
    BRepSolid,
    EDGE_ARC,
    EDGE_CIRCLE,
    SURFACE_CONE,
    SURFACE_CYLINDER,
    Vec3d,
    brep_boolean,
    brep_box,
    brep_cone_analytic,
    brep_cylinder_analytic,
    brep_to_mesh,
)
from flint.procedural.brep_assembly import BRepAssembly
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.cad_kit import CadPart, cad_kit_to_dxf_ortho, extract_hard_edges
from flint.procedural.dxf import (
    DXF_ELLIPSE,
    DXF_TEXT,
    DxfDocument,
    dxf_preset_bracket_v1,
    dxf_preset_bracket_v2,
    dxf_preset_floorplan_v1,
    dxf_to_brep_solids,
    expand_dxf_inserts,
    export_dxf,
    parse_dxf,
)
from flint.procedural.dxf_diff import diff_dxf_documents
from flint.procedural.shapes import box
from flint.procedural.step_export import (
    StepExportConfig,
    export_brep_assembly_step,
    export_brep_assembly_tree_step,
)
from flint.procedural.step_import import import_brep_assembly_step, import_brep_step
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


def test_dxf_hlr_ellipse_and_rotated_text() raises:
    # 1. `cad_kit_to_dxf_ortho` visible OUTLINE vs occluded HIDDEN split
    var front_mesh = box(Float32(2.0), Float32(2.0), Float32(0.4))
    var back_mesh = box(Float32(1.2), Float32(1.2), Float32(0.4))
    # Shift back_mesh behind front_mesh along -Z so front_mesh occludes back_mesh when viewed from +Z
    for i in range(back_mesh.vertex_count()):
        back_mesh.positions[i * 3 + 2] -= Float32(1.5)
    var parts = List[CadPart]()
    var p_front = CadPart("front_plate", "Front Plate")
    p_front.edges = extract_hard_edges(front_mesh)
    p_front.mesh = front_mesh^
    var p_rear = CadPart("rear_boss", "Rear Boss")
    p_rear.edges = extract_hard_edges(back_mesh)
    p_rear.mesh = back_mesh^
    parts.append(p_front^)
    parts.append(p_rear^)
    var ortho = cad_kit_to_dxf_ortho(parts, Vec3(0.0, 0.0, 1.0))
    var outline_cnt = 0
    var hidden_cnt = 0
    for i in range(len(ortho.entities)):
        if ortho.entities[i].layer == "OUTLINE":
            outline_cnt += 1
        elif ortho.entities[i].layer == "HIDDEN":
            hidden_cnt += 1
    assert_true(outline_cnt > 0, "Ortho HLR must emit visible OUTLINE edges")
    assert_true(hidden_cnt > 0, "Ortho HLR must split occluded rear edges onto HIDDEN layer")

    # 2. Non-uniformly scaled INSERT of DXF_CIRCLE + DXF_ARC -> promotes to DXF_ELLIPSE
    var non_uniform_dxf = String(
        "0\nSECTION\n2\nBLOCKS\n"
        + "0\nBLOCK\n2\nBORE_BLK\n10\n0.0\n20\n0.0\n"
        + "0\nCIRCLE\n8\nHOLES\n10\n0.0\n20\n0.0\n40\n10.0\n"
        + "0\nARC\n8\nHOLES\n10\n0.0\n20\n0.0\n40\n6.0\n50\n0.0\n51\n90.0\n"
        + "0\nENDBLK\n0\nENDSEC\n"
        + "0\nSECTION\n2\nENTITIES\n"
        + "0\nINSERT\n8\nHOLES\n2\nBORE_BLK\n10\n25.0\n20\n15.0\n41\n2.0\n42\n1.0\n50\n0.0\n"
        + "0\nENDSEC\n0\nEOF\n"
    )
    var parsed_nu = parse_dxf(non_uniform_dxf, "non_uniform")
    var expanded_nu = expand_dxf_inserts(parsed_nu)
    var ell_cnt = 0
    for i in range(len(expanded_nu)):
        if expanded_nu[i].kind == DXF_ELLIPSE:
            ell_cnt += 1
            assert_true(
                abs(expanded_nu[i].ratio - Float32(0.5)) < Float32(0.05),
                "2x1 non-uniform scale must produce ratio ~ 0.5",
            )
    assert_equal(ell_cnt, 2)

    # 3. Rotated DXF_TEXT (group code 50) round-trip & revision diffing
    var tdoc1 = DxfDocument("rot_text_a", "mm")
    tdoc1.add_text(10.0, 20.0, "REV-A", 4.0, "ANNOT")
    tdoc1.entities[0].rotation_deg = Float32(45.0)
    var dxf_txt = export_dxf(tdoc1)
    assert_true(_contains(dxf_txt, "\n50\n45"), "Exported rotated DXF_TEXT must emit group code 50")
    var tdoc1_rt = parse_dxf(dxf_txt, "rot_text_rt")
    assert_equal(len(tdoc1_rt.entities), 1)
    assert_equal(tdoc1_rt.entities[0].kind, DXF_TEXT)
    assert_true(abs(tdoc1_rt.entities[0].rotation_deg - Float32(45.0)) < Float32(1e-2))

    var d_eq = diff_dxf_documents(tdoc1, tdoc1_rt)
    assert_equal(d_eq.unchanged_count, 1)
    assert_equal(d_eq.modified_count, 0)

    var tdoc2 = tdoc1_rt.copy()
    tdoc2.entities[0].text = "REV-B"
    tdoc2.entities[0].rotation_deg = Float32(90.0)
    var d_rot = diff_dxf_documents(tdoc1_rt, tdoc2)
    assert_equal(d_rot.unchanged_count, 0)
    assert_true(d_rot.modified_count >= 1 or (d_rot.added_count == 1 and d_rot.deleted_count == 1))


def test_analytic_brep_cone_csg_and_instanced_step_roundtrip() raises:
    # 1. Exact SURFACE_CONE normal evaluation in `brep_to_mesh`
    var cone = brep_cone_analytic(0.10, 0.04, 0.12, 20, Vec3d(0.0, 0.06, 0.0), "NozzleCone")
    var cone_mesh = brep_to_mesh(cone)
    var tilted_normals = 0
    for i in range(cone_mesh.vertex_count()):
        var ny = cone_mesh.normals[i * 3 + 1]
        if ny > Float32(0.15) and ny < Float32(0.85):
            tilted_normals += 1
    assert_true(tilted_normals >= 20, "SURFACE_CONE vertices must receive exact tilted analytic normals")

    # 2. AnalyticSurface + EdgeCurve preservation across `brep_boolean`
    var cyl = brep_cylinder_analytic(0.08, 0.16, 20, Vec3d(0.0, 0.0, 0.0), "PinCyl")
    var cut = brep_box(Float32(0.12), Float32(0.20), Float32(0.20), Vec3(0.06, 0.0, 0.0), "NotchCut")
    var sub_r = brep_boolean(cyl, cut, BREP_BOOL_SUBTRACT, "NotchedCyl")
    ref res_solid = sub_r[0]
    var cyl_faces = 0
    for fi in range(len(res_solid.faces)):
        if res_solid.faces[fi].surface.kind == SURFACE_CYLINDER:
            cyl_faces += 1
    assert_true(cyl_faces > 0, "brep_boolean must preserve AnalyticSurface metadata across BSP splits")
    var analytic_edges = 0
    for ei in range(len(res_solid.edge_curves)):
        var ek = res_solid.edge_curves[ei].kind
        if ek == EDGE_CIRCLE or ek == EDGE_ARC:
            analytic_edges += 1
    assert_true(analytic_edges > 0, "brep_boolean must propagate and rebind analytic EdgeCurves")

    # 3. Instanced STEP assembly round-trip (1 shared prototype -> 3 placed instances via NAUO + IDT)
    var asm = BRepAssembly("InstancedRig")
    var p_idx = asm.add_solid(cone.copy())
    _ = asm.place_instance("nozzle_0", p_idx, Vec3(0.0, 0.0, 0.0), Quat.identity())
    _ = asm.place_instance("nozzle_1", p_idx, Vec3(0.25, 0.0, 0.0), Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(1.5707963)))
    _ = asm.place_instance("nozzle_2", p_idx, Vec3(0.0, 0.0, 0.30), Quat.identity())
    var step_txt = export_brep_assembly_tree_step(asm, "InstancedRig", StepExportConfig())
    # Shared prototype emits 1 MANIFOLD_SOLID_BREP, 3 NAUOs, and 3 ITEM_DEFINED_TRANSFORMATIONs
    var msb_pos1 = step_txt.find("MANIFOLD_SOLID_BREP")
    assert_true(msb_pos1 >= 0)
    assert_equal(step_txt.find("MANIFOLD_SOLID_BREP", msb_pos1 + 19), -1)

    var rt = import_brep_assembly_step(step_txt, True)
    assert_true(rt[0], "Instanced STEP assembly must import cleanly")
    assert_equal(len(rt[1].solids), 1)
    assert_equal(len(rt[1].instances), 3)
    assert_equal(rt[2].assembly_occurrences, 3)
    assert_true(abs(rt[1].instances[1].translation.x - Float32(0.25)) < Float32(1e-3))
    assert_true(abs(rt[1].instances[2].translation.z - Float32(0.30)) < Float32(1e-3))

    # Deprecated forwarding wrapper `export_brep_assembly_step` still works via canonical path
    var legacy_solids = List[BRepSolid]()
    legacy_solids.append(cone.copy())
    legacy_solids.append(cyl.copy())
    var legacy_step = export_brep_assembly_step(legacy_solids, "LegacyWrap")
    var legacy_imp = import_brep_step(legacy_step, True)
    assert_true(legacy_imp.ok and len(legacy_imp.solids) == 2 and legacy_imp.assembly_occurrences == 2)


def main() raises:
    test_dxf_ascii_roundtrip()
    print("[PASS] test_dxf_ascii_roundtrip")
    test_dxf_to_brep_extrusion_with_holes()
    print("[PASS] test_dxf_to_brep_extrusion_with_holes")
    test_dxf_revision_diff_and_scalloped_clouds()
    print("[PASS] test_dxf_revision_diff_and_scalloped_clouds")
    test_offline_self_contained_cad_html_export()
    print("[PASS] test_offline_self_contained_cad_html_export")
    test_dxf_hlr_ellipse_and_rotated_text()
    print("[PASS] test_dxf_hlr_ellipse_and_rotated_text")
    test_analytic_brep_cone_csg_and_instanced_step_roundtrip()
    print("[PASS] test_analytic_brep_cone_csg_and_instanced_step_roundtrip")
    print("ALL MLIGHTCAD TESTS PASSED (6/6)")
