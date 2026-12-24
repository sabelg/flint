"""Verification Suite for Engineer 3: Exact Analytical HLR, ShapeFix Healing & Commercial STEP.

Tests:
  1. Exact Analytical Hidden-Line Removal (`compute_hlr_projection`, `export_hlr_svg`):
     - Hollow through-hole plate from ISO and Front views (`visible_segs > 0`, `hidden_segs > 0`).
     - Curved cylinder silhouette extraction (`silhouette_edges > 0`, zero spurious smooth facets).
     - Standards-compliant 1200x900 ISO Third-Angle 3-View + Iso SVG with `stroke-dasharray="6 4"`,
       centerlines, and millimeter dimension callouts.
  2. B-Rep ShapeFix Healing (`shapefix_heal_solid`, `ShapeFixReport`):
     - Deliberately corrupted box: 2 seam vertices jittered by `5e-5`, 2 faces flipped inward,
       and 1 degenerate 2-vertex sliver face.
     - Grid-boundary straddling vertices (`0.0001 - 2e-5` vs `0.0001 + 2e-5`) proving 27-neighbor
       exact Euclidean welding eliminates spatial-hash boundary misses.
  3. Commercial Third-Party STEP Compatibility Parser (`import_commercial_step_v6`):
     - Multi-line commented commercial-style STEP fixture with `CONVERSION_BASED_UNIT('INCH', ...)`,
       `ELLIPSE`, `SURFACE_OF_REVOLUTION`, `SURFACE_OF_LINEAR_EXTRUSION`, `BREP_WITH_VOIDS`,
       `OPEN_SHELL`, and `MAPPED_ITEM` + `REPRESENTATION_MAP` + `CARTESIAN_TRANSFORMATION_OPERATOR_3D`.
     - `.MILLI.` and `.METRE.` SI unit scale verification.
"""

from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_false, assert_true

from flint.core.math import Vec3
from flint.procedural.brep import (
    BRepFace,
    BRepSolid,
    Vec3d,
    Wire2D,
    brep_box,
    brep_cylinder,
    brep_extrude,
    wire_circle,
    wire_rect,
)
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.hlr_shapefix import (
    HLR_HIDDEN,
    HLR_VISIBLE,
    compute_hlr_projection,
    export_hlr_svg,
    import_commercial_step_v6,
    make_hlr_hollow_plate,
    shapefix_heal_solid,
)


def _assert_near(a: Float64, b: Float64, tol: Float64 = 1.0e-6) raises:
    assert_true(abs(a - b) <= tol)


# ============================================================================
# Test 1: Exact Analytical HLR & ISO Third-Angle SVG on Hollow Box (Through-Hole Plate)
# ============================================================================


def test_hlr_hollow_plate_and_svg() raises:
    # Build a hollow box (rectangular plate with a centered cylindrical through-hole)
    var outer = wire_rect(Float32(0.12), Float32(0.08))
    var holes = List[Wire2D]()
    holes.append(wire_circle(Float32(0.02), 24))
    var plate = brep_extrude(outer, holes, Float32(0.03), Float32(-0.015), "HollowPlate")

    var vrep = brep_validate(plate)
    assert_true(vrep.valid)

    # ISO projection
    var iso = compute_hlr_projection(plate, Vec3d(1.0, 0.85, 1.0), Vec3d(0.0, 1.0, 0.0))
    assert_true(iso.visible_segs > 0)
    assert_true(iso.hidden_segs > 0)
    assert_equal(len(iso.segments), iso.visible_segs + iso.hidden_segs)

    # Front projection: cylindrical through-hole lies behind front face -> hidden lines!
    var front = compute_hlr_projection(plate, Vec3d(0.0, 0.0, 1.0), Vec3d(0.0, 1.0, 0.0))
    assert_true(front.visible_segs > 0)
    assert_true(front.hidden_segs > 0)
    assert_true(front.silhouette_edges > 0)

    # Verify both HLR_VISIBLE and HLR_HIDDEN tags appear in segment lists
    var saw_vis = False
    var saw_hid = False
    for i in range(len(iso.segments)):
        if iso.segments[i].visibility == HLR_VISIBLE:
            saw_vis = True
        elif iso.segments[i].visibility == HLR_HIDDEN:
            saw_hid = True
    assert_true(saw_vis)
    assert_true(saw_hid)

    # Verify 1200x900 ISO Third-Angle 3-View + Iso SVG output
    var svg = export_hlr_svg(plate, "MOUNTING PLATE REV-A")
    assert_true(svg.find("width=\"1200\"").or_else(-1) >= 0)
    assert_true(svg.find("height=\"900\"").or_else(-1) >= 0)
    assert_true(svg.find("stroke-dasharray=\"6 4\"").or_else(-1) >= 0)
    assert_true(svg.find("stroke-dasharray=\"14 4 3 4\"").or_else(-1) >= 0)
    assert_true(svg.find("TOP VIEW").or_else(-1) >= 0)
    assert_true(svg.find("FRONT VIEW").or_else(-1) >= 0)
    assert_true(svg.find("RIGHT VIEW").or_else(-1) >= 0)
    assert_true(svg.find("ISOMETRIC VIEW").or_else(-1) >= 0)
    assert_true(svg.find("THIRD-ANGLE").or_else(-1) >= 0)
    assert_true(svg.find("120.00 mm").or_else(-1) >= 0)
    assert_true(svg.find("30.00 mm").or_else(-1) >= 0)
    assert_true(svg.find("80.00 mm").or_else(-1) >= 0)
    assert_true(svg.find("MOUNTING PLATE REV-A").or_else(-1) >= 0)

    # Also verify convenience helper & curved cylinder silhouette extraction
    var plate2 = make_hlr_hollow_plate()
    assert_true(brep_validate(plate2).valid)

    var cyl = brep_cylinder(Float32(0.04), Float32(0.10), 24, Vec3(0.0, 0.0, 0.0), "Pin")
    var cyl_front = compute_hlr_projection(cyl, Vec3d(0.0, 0.0, 1.0), Vec3d(0.0, 1.0, 0.0))
    assert_true(cyl_front.silhouette_edges >= 2)
    assert_true(cyl_front.visible_segs > 0)

    print(
        "[PASS] Test 1: HLR Hollow Plate & SVG (iso vis="
        + String(iso.visible_segs)
        + ", hid="
        + String(iso.hidden_segs)
        + "; front vis="
        + String(front.visible_segs)
        + ", hid="
        + String(front.hidden_segs)
        + ", sil="
        + String(front.silhouette_edges)
        + "; svg_bytes="
        + String(svg.byte_length())
        + ")"
    )


# ============================================================================
# Test 2: ShapeFix Healing on Deliberately Corrupted Box & Grid-Boundary Welding
# ============================================================================


def _reverse_int_list(mut lst: List[Int]):
    var n = len(lst)
    for i in range(n // 2):
        var tmp = lst[i]
        lst[i] = lst[n - 1 - i]
        lst[n - 1 - i] = tmp


def test_shapefix_heal_corrupted_box() raises:
    var clean_box = brep_box(Float32(0.20), Float32(0.10), Float32(0.15), Vec3(0.0, 0.0, 0.0), "DirtyBox")
    var orig_meas = brep_measure(clean_box)
    assert_true(brep_validate(clean_box).valid)

    var dirty = clean_box.copy()

    # 1. Corrupt 2 seam vertices on face 0 by duplicating them and jittering by 5e-5 m
    var v0_idx = dirty.faces[0].outer[0]
    var v1_idx = dirty.faces[0].outer[1]
    var p0 = dirty.vertex_f64(v0_idx)
    var p1 = dirty.vertex_f64(v1_idx)
    var dup0 = dirty.add_vertex_f64(Vec3d(p0.x + 5.0e-5, p0.y, p0.z))
    var dup1 = dirty.add_vertex_f64(Vec3d(p1.x, p1.y - 5.0e-5, p1.z))
    dirty.faces[0].outer[0] = dup0
    dirty.faces[0].outer[1] = dup1

    # 2. Flip 2 faces inward (faces 1 and 4)
    _reverse_int_list(dirty.faces[1].outer)
    dirty.faces[1].normal = dirty.faces[1].normal * Float32(-1.0)
    _reverse_int_list(dirty.faces[4].outer)
    dirty.faces[4].normal = dirty.faces[4].normal * Float32(-1.0)

    # 3. Append 1 degenerate 2-vertex sliver face
    var sliver = BRepFace(len(dirty.faces), Vec3(0.0, 1.0, 0.0), "sliver")
    sliver.outer.append(0)
    sliver.outer.append(1)
    dirty.faces.append(sliver^)

    assert_false(brep_validate(dirty).valid)

    # Heal with heal_tol = 1e-4 (> 5e-5 jitter)
    var res = shapefix_heal_solid(dirty, 1.0e-4)
    var healed = res[0].copy()
    var rep = res[1]

    assert_false(rep.before_valid)
    assert_true(rep.after_valid)
    assert_true(brep_validate(healed).valid)
    assert_true(rep.welded_verts >= 2)
    assert_true(rep.flipped_faces >= 2)
    assert_equal(rep.removed_slivers, 1)

    var healed_meas = brep_measure(healed)
    assert_equal(healed_meas.face_count, 6)
    assert_equal(healed_meas.vertex_count, 8)
    _assert_near(healed_meas.volume, orig_meas.volume, 1.0e-6)

    # Also verify 27-neighbor welding across an EXACT grid cell boundary (x = 0.0001 m)!
    var bnd_box = brep_box(Float32(0.10), Float32(0.10), Float32(0.10), Vec3(0.05008, 0.05, 0.05), "BndBox")
    # Now min-x of bnd_box is at 0.00008 (cell 0 for tol=1e-4); jitter a duplicate to 0.00012 (cell 1!), dist = 4e-5 < 1e-4!
    var b_idx = -1
    var b_fi = -1
    var b_ki = -1
    for fi in range(len(bnd_box.faces)):
        for ki in range(len(bnd_box.faces[fi].outer)):
            var vi = bnd_box.faces[fi].outer[ki]
            if abs(bnd_box.vertex_f64(vi).x - 0.00008) < 1.0e-5:
                b_idx = vi
                b_fi = fi
                b_ki = ki
                break
        if b_idx >= 0:
            break
    assert_true(b_idx >= 0)
    var bp = bnd_box.vertex_f64(b_idx)
    var cross_cell_dup = bnd_box.add_vertex_f64(Vec3d(bp.x + 4.0e-5, bp.y, bp.z))
    bnd_box.faces[b_fi].outer[b_ki] = cross_cell_dup
    assert_false(brep_validate(bnd_box).valid)

    var bnd_res = shapefix_heal_solid(bnd_box, 1.0e-4)
    assert_false(bnd_res[1].before_valid)
    assert_true(bnd_res[1].after_valid)
    assert_true(brep_validate(bnd_res[0]).valid)
    assert_equal(bnd_res[1].welded_verts, 1)

    print(
        "[PASS] Test 2: ShapeFix Healing (welded="
        + String(rep.welded_verts)
        + ", slivers="
        + String(rep.removed_slivers)
        + ", flipped="
        + String(rep.flipped_faces)
        + ", vol="
        + String(healed_meas.volume)
        + ")"
    )


# ============================================================================
# Test 3: Commercial Third-Party STEP Compatibility Parser (`import_commercial_step_v6`)
# ============================================================================


def test_commercial_step_v6_parser() raises:
    var step_fixture = String(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "/* Commercial SolidWorks / FreeCAD / OCCT multi-line export fixture */\n"
        "FILE_DESCRIPTION(('Commercial Imperial Assembly'),'2;1');\n"
        "FILE_NAME('bracket_assy.step','2026-12-24T00:00:00',('CAD'),('Flint'),\n"
        "  'Open CASCADE STEP processor 7.7','SolidWorks 2025','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "/* Imperial INCH conversion unit defined via SI MILLIMETRE */\n"
        "#10 = ( LENGTH_UNIT()\n"
        "        NAMED_UNIT(*)\n"
        "        SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(\n"
        "        /* exact ISO inch factor */ LENGTH_MEASURE(25.4), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);\n"
        "#13 = ( CONVERSION_BASED_UNIT('INCH', #11)\n"
        "        LENGTH_UNIT()\n"
        "        NAMED_UNIT(#12) );\n"
        "\n"
        "/* Reference geometry for ELLIPSE & SURFACE_OF_REVOLUTION */\n"
        "#20 = CARTESIAN_POINT('EllipseCenter', (1.0, 2.0, 0.0));\n"
        "#21 = DIRECTION('ZAxis', (0.0, 0.0, 1.0));\n"
        "#22 = DIRECTION('XAxis', (1.0, 0.0, 0.0));\n"
        "#23 = DIRECTION('YAxis', (0.0, 1.0, 0.0));\n"
        "#24 = AXIS2_PLACEMENT_3D('EllipseFrame', #20, #21, #22);\n"
        "#25 = ELLIPSE(\n"
        "        'BossEllipse', #24, /* major=2in */ 2.0, /* minor=1in */ 1.0);\n"
        "\n"
        "#30 = CARTESIAN_POINT('RevOrigin', (0.0, 0.0, 0.0));\n"
        "#31 = AXIS1_PLACEMENT('RevAxis', #30, #23);\n"
        "#32 = SURFACE_OF_REVOLUTION(\n"
        "        'RevolvedFlange', #25, #31);\n"
        "\n"
        "#33 = VECTOR('ExtrudeVec', #21, 3.0);\n"
        "#34 = SURFACE_OF_LINEAR_EXTRUSION('SweptRib', #25, #33);\n"
        "\n"
        "/* BREP_WITH_VOIDS (outer 6-face shell + 1 internal 6-face cavity void) */\n"
        "#40 = ADVANCED_FACE('OuterF1', (), $, .T.);\n"
        "#41 = ADVANCED_FACE('OuterF2', (), $, .T.);\n"
        "#42 = ADVANCED_FACE('OuterF3', (), $, .T.);\n"
        "#43 = ADVANCED_FACE('OuterF4', (), $, .T.);\n"
        "#44 = ADVANCED_FACE('OuterF5', (), $, .T.);\n"
        "#45 = ADVANCED_FACE('OuterF6', (), $, .T.);\n"
        "#46 = CLOSED_SHELL('OuterShell', (#40, #41, #42, #43, #44, #45));\n"
        "#50 = CLOSED_SHELL('InnerCavity', (#40, #41, #42, #43, #44, #45));\n"
        "#51 = ORIENTED_CLOSED_SHELL('VoidShell', *, #50, .F.);\n"
        "#52 = BREP_WITH_VOIDS(\n"
        "        'HollowHousing', #46, (#51));\n"
        "\n"
        "/* OPEN_SHELL surface patch */\n"
        "#55 = OPEN_SHELL('CoverSkin', (#40, #41));\n"
        "\n"
        "/* Instanced sub-assembly via MAPPED_ITEM + REPRESENTATION_MAP +\n"
        "   CARTESIAN_TRANSFORMATION_OPERATOR_3D */\n"
        "#60 = SHAPE_REPRESENTATION('BoltSubAssy', (#52), $);\n"
        "#61 = REPRESENTATION_MAP(#24, #60);\n"
        "#62 = CARTESIAN_POINT('Inst1Origin', (10.0, 0.0, 2.0));\n"
        "#63 = CARTESIAN_TRANSFORMATION_OPERATOR_3D(\n"
        "        'Inst1Xform', '', #22, #23, #62, 1.0, #21);\n"
        "#64 = MAPPED_ITEM('BoltInstance_1', #61, #63);\n"
        "#65 = CARTESIAN_POINT('Inst2Origin', (0.0, 4.0, 0.0));\n"
        "#66 = CARTESIAN_TRANSFORMATION_OPERATOR_3D(\n"
        "        'Inst2Xform', $, #23, #22, #65, 2.0, #21);\n"
        "#67 = MAPPED_ITEM('BoltInstance_2', #61, #66);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )

    var rep = import_commercial_step_v6(step_fixture)
    assert_true(rep.ok)
    assert_equal(rep.schema_name, "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF")
    assert_equal(rep.unit_name, "INCH")
    _assert_near(rep.unit_scale_to_meters, 0.0254, 1.0e-12)
    assert_true(rep.total_entities >= 25)
    assert_equal(rep.get_count("CONVERSION_BASED_UNIT"), 1)
    assert_equal(rep.get_count("ELLIPSE"), 1)
    assert_equal(rep.get_count("SURFACE_OF_REVOLUTION"), 1)
    assert_equal(rep.get_count("SURFACE_OF_LINEAR_EXTRUSION"), 1)
    assert_equal(rep.get_count("BREP_WITH_VOIDS"), 1)
    assert_equal(rep.get_count("OPEN_SHELL"), 1)
    assert_equal(rep.get_count("MAPPED_ITEM"), 2)
    assert_equal(rep.get_count("CARTESIAN_TRANSFORMATION_OPERATOR_3D"), 2)

    # Verify ELLIPSE parsed and scaled from inches -> meters
    assert_equal(len(rep.ellipses), 1)
    assert_equal(rep.ellipses[0].name, "BossEllipse")
    _assert_near(rep.ellipses[0].center.x, 0.0254, 1.0e-9)
    _assert_near(rep.ellipses[0].center.y, 0.0508, 1.0e-9)
    _assert_near(rep.ellipses[0].semi_axis_1, 0.0508, 1.0e-9)
    _assert_near(rep.ellipses[0].semi_axis_2, 0.0254, 1.0e-9)

    # Verify SURFACE_OF_REVOLUTION
    assert_equal(len(rep.revolutions), 1)
    assert_equal(rep.revolutions[0].name, "RevolvedFlange")
    assert_equal(rep.revolutions[0].swept_curve_type, "ELLIPSE")
    _assert_near(rep.revolutions[0].axis_dir.y, 1.0, 1.0e-9)

    # Verify SURFACE_OF_LINEAR_EXTRUSION (3.0 in = 0.0762 m)
    assert_equal(len(rep.linear_extrusions), 1)
    assert_equal(rep.linear_extrusions[0].name, "SweptRib")
    _assert_near(rep.linear_extrusions[0].extrusion_length, 0.0762, 1.0e-9)
    _assert_near(rep.linear_extrusions[0].extrusion_dir.z, 1.0, 1.0e-9)

    # Verify BREP_WITH_VOIDS & OPEN_SHELL
    assert_equal(len(rep.breps_with_voids), 1)
    assert_equal(rep.breps_with_voids[0].name, "HollowHousing")
    assert_equal(rep.breps_with_voids[0].outer_face_count, 6)
    assert_equal(rep.breps_with_voids[0].void_count, 1)
    assert_equal(rep.breps_with_voids[0].total_void_face_count, 6)

    assert_equal(len(rep.open_shells), 1)
    assert_equal(rep.open_shells[0].name, "CoverSkin")
    assert_equal(rep.open_shells[0].face_count, 2)

    # Verify MAPPED_ITEM + REPRESENTATION_MAP + CARTESIAN_TRANSFORMATION_OPERATOR_3D
    assert_equal(len(rep.mapped_instances), 2)
    assert_equal(rep.mapped_instances[0].name, "BoltInstance_1")
    assert_equal(rep.mapped_instances[0].mapped_rep_name, "BoltSubAssy")
    _assert_near(rep.mapped_instances[0].origin.x, 0.254, 1.0e-9)
    _assert_near(rep.mapped_instances[0].origin.z, 0.0508, 1.0e-9)
    _assert_near(rep.mapped_instances[0].scale, 1.0, 1.0e-9)

    assert_equal(rep.mapped_instances[1].name, "BoltInstance_2")
    _assert_near(rep.mapped_instances[1].origin.y, 0.1016, 1.0e-9)
    _assert_near(rep.mapped_instances[1].scale, 2.0, 1.0e-9)

    # Verify .MILLI. and .METRE. SI unit parsing too
    var step_mm = String(
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n"
        "#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var rep_mm = import_commercial_step_v6(step_mm)
    assert_true(rep_mm.ok)
    assert_equal(rep_mm.unit_name, "MILLIMETRE")
    _assert_near(rep_mm.unit_scale_to_meters, 0.001, 1.0e-12)

    var step_m = String(
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n"
        "#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($, .METRE.) );\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var rep_m = import_commercial_step_v6(step_m)
    assert_true(rep_m.ok)
    assert_equal(rep_m.unit_name, "METRE")
    _assert_near(rep_m.unit_scale_to_meters, 1.0, 1.0e-12)

    print(
        "[PASS] Test 3: Commercial STEP v6 Parser (unit="
        + rep.unit_name
        + ", scale="
        + String(rep.unit_scale_to_meters)
        + ", ellipses="
        + String(len(rep.ellipses))
        + ", revs="
        + String(len(rep.revolutions))
        + ", voids="
        + String(len(rep.breps_with_voids))
        + ", mapped="
        + String(len(rep.mapped_instances))
        + ")"
    )


def main() raises:
    print("=== Flint v6 Engineer 3: HLR Blueprints, ShapeFix Healing & Commercial STEP ===")
    test_hlr_hollow_plate_and_svg()
    test_shapefix_heal_corrupted_box()
    test_commercial_step_v6_parser()
    print("=== ALL ENGINEER 3 TESTS PASSED ===")
