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
  4. NIST CAx-IF / OpenCASCADE 7.x Complex Multi-Line AP242 Torture Fixture:
     - Multi-line combined `BOUNDED_SURFACE` + `B_SPLINE_SURFACE` + `B_SPLINE_SURFACE_WITH_KNOTS` +
       `RATIONAL_B_SPLINE_SURFACE` + `REPRESENTATION_ITEM` + `SURFACE` entities.
     - `ADVANCED_BREP_SHAPE_REPRESENTATION`, `MANIFOLD_SURFACE_SHAPE_REPRESENTATION`,
       `PCURVE` + `DEFINITIONAL_REPRESENTATION`, `SURFACE_CURVE`, `SEAM_CURVE`, `STYLED_ITEM` + `COLOUR_RGB`,
       and `CONVERSION_BASED_UNIT('DEGREE', ...)` plane-angle non-interference with `.MILLI. .METRE.`.
  5. SolidWorks Inch Assembly + Complex Unit + `STYLED_ITEM` + `NAUO` + `PCURVE` Torture Fixture:
     - Complex `CONVERSION_BASED_UNIT('INCH', ...)` + `LENGTH_UNIT()` + `NAMED_UNIT(...)` +
       `GLOBAL_UNIT_ASSIGNED_CONTEXT`, `NEXT_ASSEMBLY_USAGE_OCCURRENCE` +
       `CONTEXT_DEPENDENT_SHAPE_REPRESENTATION` + complex `REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION`,
       multi-body `STYLED_ITEM` -> `COLOUR_RGB`, `PCURVE`, complex rational surface, plus `FOOT` (`0.3048 m`) check.
"""

from std.collections import List
from std.math import abs, sqrt
from std.testing import assert_equal, assert_false, assert_true

from flint.core.math import Vec3
from flint.procedural.brep import (
    BRepFace,
    BRepSolid,
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_TORUS,
    Vec3d,
    Wire2D,
    brep_box,
    brep_cylinder,
    brep_extrude,
    wire_circle,
    wire_rect,
)
from flint.procedural.brep_boolean_v6 import (
    BOOL_SUBTRACT,
    brep_boolean_curved,
    make_trimmed_box,
    make_trimmed_cone,
    make_trimmed_cylinder,
    make_trimmed_sphere,
    make_trimmed_torus,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.hlr_shapefix import (
    HLR_EDGE_SILHOUETTE,
    HLR_HIDDEN,
    HLR_VISIBLE,
    IgesImportResult,
    StepPmiReport,
    SvgBezierStats,
    compute_curved_hlr_v6,
    compute_hlr_projection,
    export_hlr_svg,
    hlr_curved_export_svg_bezier,
    hlr_project_trimmed_solid,
    iges_import_v6,
    import_commercial_step_assembly_v6,
    import_commercial_step_v6,
    make_hlr_hollow_plate,
    shapefix_heal_solid,
    step_import_pmi_v6,
)
from flint.procedural.step_ap242 import (
    AP242_PMI_DATUM,
    AP242_PMI_DIMENSIONAL_SIZE,
    AP242_PMI_FLATNESS,
    AP242_PMI_POSITION,
    Ap242Pmi,
    export_ap242_step,
    trimmed_brep_to_ap242,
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


# ============================================================================
# Test 4: NIST CAx-IF / OpenCASCADE 7.x Complex Multi-Line AP242 Torture Fixture
# ============================================================================


def test_nist_caxif_occt_ap242_torture() raises:
    var caxif_step = String(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "/* NIST CAx-IF / OpenCASCADE 7.7 / FreeCAD 1.0 AP242 Torture Corpus Fixture */\n"
        "FILE_DESCRIPTION(('Open CASCADE Model','CAx-IF AP242 Complex NURBS Benchmark'),'2;1');\n"
        "FILE_NAME('nist_caxif_nurbs_patch.stp','2026-12-24T06:00:00',('NIST CAx-IF'),('FreeCAD 1.0'),\n"
        "  'Open CASCADE STEP processor 7.7','Open CASCADE 7.7','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF { 1 0 10303 442 1 1 4 }'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "/* Units: SI millimetres + plane-angle DEGREE conversion (must NOT override length unit!) */\n"
        "#1 = ( LENGTH_UNIT()\n"
        "       NAMED_UNIT(*)\n"
        "       SI_UNIT(.MILLI., .METRE.) );\n"
        "#2 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#3 = PLANE_ANGLE_MEASURE_WITH_UNIT(PLANE_ANGLE_MEASURE(0.0174532925199433), #2);\n"
        "#4 = DIMENSIONAL_EXPONENTS(0., 0., 0., 0., 0., 0., 0.);\n"
        "#5 = ( CONVERSION_BASED_UNIT('DEGREE', #3)\n"
        "       NAMED_UNIT(#4)\n"
        "       PLANE_ANGLE_UNIT() );\n"
        "#6 = ( NAMED_UNIT(*) SI_UNIT($, .STERADIAN.) SOLID_ANGLE_UNIT() );\n"
        "#7 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07), #1, 'distance_accuracy_value',\n"
        "       'confusion accuracy');\n"
        "#8 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3)\n"
        "       GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#7))\n"
        "       GLOBAL_UNIT_ASSIGNED_CONTEXT((#1, #5, #6))\n"
        "       REPRESENTATION_CONTEXT('Context #1', '3D Context with UNIT and UNCERTAINTY') );\n"
        "\n"
        "/* 16 control points (4x4 bicubic grid, in mm) for Complex Rational B-Spline Surface #42 */\n"
        "#10 = CARTESIAN_POINT('', (0., 0., 0.));\n"
        "#11 = CARTESIAN_POINT('', (0., 33.3333333333333, 5.));\n"
        "#12 = CARTESIAN_POINT('', (0., 66.6666666666667, 5.));\n"
        "#13 = CARTESIAN_POINT('', (0., 100., 0.));\n"
        "#14 = CARTESIAN_POINT('', (33.3333333333333, 0., 5.));\n"
        "#15 = CARTESIAN_POINT('', (33.3333333333333, 33.3333333333333, 18.));\n"
        "#16 = CARTESIAN_POINT('', (33.3333333333333, 66.6666666666667, 18.));\n"
        "#17 = CARTESIAN_POINT('', (33.3333333333333, 100., 5.));\n"
        "#18 = CARTESIAN_POINT('', (66.6666666666667, 0., 5.));\n"
        "#19 = CARTESIAN_POINT('', (66.6666666666667, 33.3333333333333, 18.));\n"
        "#20 = CARTESIAN_POINT('', (66.6666666666667, 66.6666666666667, 18.));\n"
        "#21 = CARTESIAN_POINT('', (66.6666666666667, 100., 5.));\n"
        "#22 = CARTESIAN_POINT('', (100., 0., 0.));\n"
        "#23 = CARTESIAN_POINT('', (100., 33.3333333333333, 5.));\n"
        "#24 = CARTESIAN_POINT('', (100., 66.6666666666667, 5.));\n"
        "#25 = CARTESIAN_POINT('', (100., 100., 0.));\n"
        "\n"
        "/* Complex multi-line combined rational bicubic B-spline surface (OCCT 7.x idiom) */\n"
        "#42 = ( BOUNDED_SURFACE()\n"
        "        B_SPLINE_SURFACE(3, 3, (\n"
        "          (#10, #11, #12, #13),\n"
        "          (#14, #15, #16, #17),\n"
        "          (#18, #19, #20, #21),\n"
        "          (#22, #23, #24, #25)),\n"
        "          .UNSPECIFIED., .F., .F., .F.)\n"
        "        B_SPLINE_SURFACE_WITH_KNOTS(\n"
        "          (4, 4), (4, 4), (0., 1.), (0., 1.), .UNSPECIFIED.)\n"
        "        GEOMETRIC_REPRESENTATION_ITEM()\n"
        "        RATIONAL_B_SPLINE_SURFACE((\n"
        "          /* row 0 */ (1., 1., 1., 1.),\n"
        "          /* row 1 */ (1., 0.707106781186548, 0.707106781186548, 1.),\n"
        "          /* row 2 */ (1., 0.707106781186548, 0.707106781186548, 1.),\n"
        "          /* row 3 */ (1., 1., 1., 1.)))\n"
        "        REPRESENTATION_ITEM('CAxIF_Bicubic_Fillet')\n"
        "        SURFACE() );\n"
        "\n"
        "/* Second complex rational surface: biquadratic (2x2, 3x3 grid) dome patch */\n"
        "#30 = CARTESIAN_POINT('', (0., 0., 20.));\n"
        "#31 = CARTESIAN_POINT('', (0., 50., 35.));\n"
        "#32 = CARTESIAN_POINT('', (0., 100., 20.));\n"
        "#33 = CARTESIAN_POINT('', (50., 0., 35.));\n"
        "#34 = CARTESIAN_POINT('', (50., 50., 50.));\n"
        "#35 = CARTESIAN_POINT('', (50., 100., 35.));\n"
        "#36 = CARTESIAN_POINT('', (100., 0., 20.));\n"
        "#37 = CARTESIAN_POINT('', (100., 50., 35.));\n"
        "#38 = CARTESIAN_POINT('', (100., 100., 20.));\n"
        "#43 = ( BOUNDED_SURFACE()\n"
        "        B_SPLINE_SURFACE(2, 2, (\n"
        "          (#30, #31, #32),\n"
        "          (#33, #34, #35),\n"
        "          (#36, #37, #38)),\n"
        "          .UNSPECIFIED., .F., .F., .F.)\n"
        "        B_SPLINE_SURFACE_WITH_KNOTS((3, 3), (3, 3), (0., 1.), (0., 1.), .PIECEWISE_BEZIER_KNOTS.)\n"
        "        GEOMETRIC_REPRESENTATION_ITEM()\n"
        "        RATIONAL_B_SPLINE_SURFACE((\n"
        "          (1., 0.707106781186548, 1.),\n"
        "          (0.707106781186548, 0.5, 0.707106781186548),\n"
        "          (1., 0.707106781186548, 1.)))\n"
        "        REPRESENTATION_ITEM('')\n"
        "        SURFACE() );\n"
        "\n"
        "/* 2D parameter-space PCURVEs + DEFINITIONAL_REPRESENTATION + SURFACE_CURVE + SEAM_CURVE */\n"
        "#50 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2)\n"
        "        PARAMETRIC_REPRESENTATION_CONTEXT()\n"
        "        REPRESENTATION_CONTEXT('2D SPACE', '') );\n"
        "#51 = CARTESIAN_POINT('', (0., 0.));\n"
        "#52 = DIRECTION('', (1., 0.));\n"
        "#53 = VECTOR('', #52, 1.);\n"
        "#54 = LINE('TrimU0', #51, #53);\n"
        "#55 = DEFINITIONAL_REPRESENTATION('', (#54), #50);\n"
        "#56 = PCURVE('PCurve_Edge1_S1', #42, #55);\n"
        "\n"
        "#57 = CARTESIAN_POINT('', (0., 0.));\n"
        "#58 = CARTESIAN_POINT('', (0.5, 0.25));\n"
        "#59 = CARTESIAN_POINT('', (1., 0.));\n"
        "#60 = ( BOUNDED_CURVE()\n"
        "        B_SPLINE_CURVE(2, (#57, #58, #59), .UNSPECIFIED., .F., .F.)\n"
        "        B_SPLINE_CURVE_WITH_KNOTS((3, 3), (0., 1.), .PIECEWISE_BEZIER_KNOTS.)\n"
        "        CURVE()\n"
        "        GEOMETRIC_REPRESENTATION_ITEM()\n"
        "        RATIONAL_B_SPLINE_CURVE((1., 0.707106781186548, 1.))\n"
        "        REPRESENTATION_ITEM('Trim2D_NURBS') );\n"
        "#61 = DEFINITIONAL_REPRESENTATION('', (#60), #50);\n"
        "#62 = PCURVE('PCurve_Seam_A', #42, #61);\n"
        "#63 = PCURVE('PCurve_Seam_B', #43, #55);\n"
        "\n"
        "#64 = DIRECTION('', (1., 0., 0.));\n"
        "#65 = VECTOR('', #64, 100.);\n"
        "#66 = LINE('Edge3D_Base', #10, #65);\n"
        "#67 = SURFACE_CURVE('SurfCurve_1', #66, (#56), .PCURVE_S1.);\n"
        "#68 = SEAM_CURVE('SeamCurve_1', #66, (#62, #63), .CURVE_3D.);\n"
        "\n"
        "/* Topology: ADVANCED_FACE, OPEN_SHELL, CLOSED_SHELL, ADVANCED_BREP & MANIFOLD_SURFACE reps */\n"
        "#70 = ADVANCED_FACE('FilletFace', (), #42, .T.);\n"
        "#71 = ADVANCED_FACE('DomeFace', (), #43, .T.);\n"
        "#72 = OPEN_SHELL('NurbsSkin', (#70, #71));\n"
        "#73 = SHELL_BASED_SURFACE_MODEL('SurfacePatchModel', (#72));\n"
        "#74 = MANIFOLD_SURFACE_SHAPE_REPRESENTATION('NurbsSurfaceRep', (#73), #8);\n"
        "#75 = CLOSED_SHELL('SolidShell', (#70, #71));\n"
        "#76 = MANIFOLD_SOLID_BREP('NurbsSolid', #75);\n"
        "#77 = ADVANCED_BREP_SHAPE_REPRESENTATION('MainBRepRep', (#76), #8);\n"
        "\n"
        "/* Styling: STYLED_ITEM -> ... -> COLOUR_RGB */\n"
        "#80 = COLOUR_RGB('CAxIF_Cyan', 0.15, 0.55, 0.85);\n"
        "#81 = FILL_AREA_STYLE_COLOUR('', #80);\n"
        "#82 = FILL_AREA_STYLE('', (#81));\n"
        "#83 = SURFACE_STYLE_FILL_AREA(#82);\n"
        "#84 = SURFACE_SIDE_STYLE('', (#83));\n"
        "#85 = SURFACE_STYLE_USAGE(.BOTH., #84);\n"
        "#86 = PRESENTATION_STYLE_ASSIGNMENT((#85));\n"
        "#87 = STYLED_ITEM('FilletFaceColor', (#86), #70);\n"
        "#88 = MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('', (#87), #8);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )

    var rep = import_commercial_step_v6(caxif_step)
    assert_true(rep.ok)
    assert_true(rep.schema_name.find("AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF").or_else(-1) >= 0)
    # Plane-angle DEGREE conversion unit must NOT override SI MILLIMETRE length unit!
    assert_equal(rep.unit_name, "MILLIMETRE")
    _assert_near(rep.unit_scale_to_meters, 0.001, 1.0e-12)

    # Verify required summary counts on CommercialStepReport
    assert_equal(rep.complex_rational_surfaces, 2)
    assert_equal(rep.pcurves, 3)
    assert_equal(rep.styled_items, 1)
    assert_equal(rep.nauo_links, 0)
    assert_equal(rep.cartesian_points, 29)  # 16 + 9 (3D) + 4 (2D)

    # Verify complex rational B-spline surface #42 details
    assert_equal(len(rep.rational_surfaces), 2)
    assert_equal(rep.rational_surfaces[0].entity_id, 42)
    assert_equal(rep.rational_surfaces[0].name, "CAxIF_Bicubic_Fillet")
    assert_true(rep.rational_surfaces[0].is_complex)
    assert_true(rep.rational_surfaces[0].is_rational)
    assert_equal(rep.rational_surfaces[0].degree_u, 3)
    assert_equal(rep.rational_surfaces[0].degree_v, 3)
    assert_equal(rep.rational_surfaces[0].num_u, 4)
    assert_equal(rep.rational_surfaces[0].num_v, 4)
    assert_equal(len(rep.rational_surfaces[0].control_points), 16)
    assert_equal(len(rep.rational_surfaces[0].weights), 16)
    assert_equal(len(rep.rational_surfaces[0].u_multiplicities), 2)
    assert_equal(rep.rational_surfaces[0].u_multiplicities[0], 4)
    assert_equal(rep.rational_surfaces[0].u_multiplicities[1], 4)
    _assert_near(rep.rational_surfaces[0].u_knots[0], 0.0, 1.0e-12)
    _assert_near(rep.rational_surfaces[0].u_knots[1], 1.0, 1.0e-12)
    # Control point #25 = (100., 100., 0.) mm -> (0.1, 0.1, 0.0) m
    _assert_near(rep.rational_surfaces[0].control_points[15].x, 0.1, 1.0e-9)
    _assert_near(rep.rational_surfaces[0].control_points[15].y, 0.1, 1.0e-9)
    # Interior weight [1, 1] = idx 5 -> 0.707106781186548
    _assert_near(rep.rational_surfaces[0].weights[5], 0.707106781186548, 1.0e-12)

    # Verify second complex rational surface #43 (biquadratic 3x3)
    assert_equal(rep.rational_surfaces[1].entity_id, 43)
    assert_equal(rep.rational_surfaces[1].degree_u, 2)
    assert_equal(rep.rational_surfaces[1].degree_v, 2)
    assert_equal(rep.rational_surfaces[1].num_u, 3)
    assert_equal(rep.rational_surfaces[1].num_v, 3)
    assert_equal(len(rep.rational_surfaces[1].control_points), 9)
    assert_equal(len(rep.rational_surfaces[1].weights), 9)
    _assert_near(rep.rational_surfaces[1].weights[4], 0.5, 1.0e-12)
    assert_equal(rep.rational_surfaces[1].knot_spec, "PIECEWISE_BEZIER_KNOTS")

    # Verify ADVANCED_BREP_SHAPE_REPRESENTATION & MANIFOLD_SURFACE_SHAPE_REPRESENTATION
    assert_equal(rep.get_count("ADVANCED_BREP_SHAPE_REPRESENTATION"), 1)
    assert_equal(rep.get_count("MANIFOLD_SURFACE_SHAPE_REPRESENTATION"), 1)
    assert_equal(len(rep.shape_reps), 2)
    assert_equal(rep.shape_reps[0].rep_type, "MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    assert_equal(rep.shape_reps[0].name, "NurbsSurfaceRep")
    assert_equal(rep.shape_reps[1].rep_type, "ADVANCED_BREP_SHAPE_REPRESENTATION")
    assert_equal(rep.shape_reps[1].name, "MainBRepRep")

    # Verify PCURVE + DEFINITIONAL_REPRESENTATION + SURFACE_CURVE + SEAM_CURVE
    assert_equal(len(rep.pcurve_list), 3)
    assert_equal(rep.pcurve_list[0].basis_surface_type, "RATIONAL_B_SPLINE_SURFACE")
    assert_equal(rep.pcurve_list[0].curve_2d_type, "LINE")
    assert_equal(rep.pcurve_list[1].basis_surface_type, "RATIONAL_B_SPLINE_SURFACE")
    assert_equal(rep.pcurve_list[1].curve_2d_type, "RATIONAL_B_SPLINE_CURVE")
    assert_equal(len(rep.surface_curves), 2)
    assert_false(rep.surface_curves[0].is_seam)
    assert_equal(rep.surface_curves[0].curve_3d_type, "LINE")
    assert_equal(len(rep.surface_curves[0].associated_pcurve_refs), 1)
    assert_true(rep.surface_curves[1].is_seam)
    assert_equal(len(rep.surface_curves[1].associated_pcurve_refs), 2)
    assert_equal(rep.surface_curves[1].master_representation, "CURVE_3D")

    # Verify STYLED_ITEM -> COLOUR_RGB
    assert_equal(len(rep.styled_item_list), 1)
    assert_true(rep.styled_item_list[0].has_rgb)
    assert_equal(rep.styled_item_list[0].color_name, "CAxIF_Cyan")
    assert_equal(rep.styled_item_list[0].target_type, "ADVANCED_FACE")
    _assert_near(rep.styled_item_list[0].r, 0.15, 1.0e-9)
    _assert_near(rep.styled_item_list[0].g, 0.55, 1.0e-9)
    _assert_near(rep.styled_item_list[0].b, 0.85, 1.0e-9)

    print(
        "[PASS] Test 4: NIST CAx-IF / OCCT 7.x AP242 Torture (unit="
        + rep.unit_name
        + ", complex_nurbs="
        + String(rep.complex_rational_surfaces)
        + ", pcurves="
        + String(rep.pcurves)
        + ", styled="
        + String(rep.styled_items)
        + ", pts="
        + String(rep.cartesian_points)
        + ")"
    )


# ============================================================================
# Test 5: SolidWorks Inch Assembly + Complex Unit + STYLED_ITEM + NAUO + PCURVE
# ============================================================================


def test_solidworks_inch_assembly_torture() raises:
    var sw_step = String(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "/* SolidWorks Imperial Assembly AP214/AP242 Export Torture Fixture */\n"
        "FILE_DESCRIPTION(('SolidWorks Imperial Assembly'),'2;1');\n"
        "FILE_NAME('gearbox_assy.STEP','2026-12-24T06:00:00',('SW_Eng'),('SolidWorks Corp'),\n"
        "  'SolidWorks 2025 SP3','SOLIDWORKS 2025','');\n"
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "/* Complex combined CONVERSION_BASED_UNIT('INCH') + LENGTH_UNIT + NAMED_UNIT */\n"
        "#10 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1., 0., 0., 0., 0., 0., 0.);\n"
        "#13 = ( CONVERSION_BASED_UNIT('INCH', #11)\n"
        "        LENGTH_UNIT()\n"
        "        NAMED_UNIT(#12) );\n"
        "#14 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#15 = ( NAMED_UNIT(*) SI_UNIT($, .STERADIAN.) SOLID_ANGLE_UNIT() );\n"
        "#16 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05), #13, 'distance_accuracy_value', '');\n"
        "#17 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3)\n"
        "        GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#16))\n"
        "        GLOBAL_UNIT_ASSIGNED_CONTEXT((#13, #14, #15))\n"
        "        REPRESENTATION_CONTEXT('3D', 'SolidWorks Inch Context') );\n"
        "\n"
        "/* Product tree: Gearbox_Top_Assy -> Housing_Block + Drive_Shaft */\n"
        "#100 = APPLICATION_CONTEXT('automotive design');\n"
        "#101 = PRODUCT_CONTEXT('', #100, 'mechanical');\n"
        "#102 = PRODUCT('ASM-001', 'Gearbox_Top_Assy', '', (#101));\n"
        "#103 = PRODUCT_DEFINITION_FORMATION('1', '', #102);\n"
        "#104 = PRODUCT_DEFINITION_CONTEXT('part definition', #100, 'design');\n"
        "#105 = PRODUCT_DEFINITION('design', '', #103, #104);\n"
        "\n"
        "#110 = PRODUCT('PRT-101', 'Housing_Block', '', (#101));\n"
        "#111 = PRODUCT_DEFINITION_FORMATION('1', '', #110);\n"
        "#112 = PRODUCT_DEFINITION('design', '', #111, #104);\n"
        "\n"
        "#120 = PRODUCT('PRT-102', 'Drive_Shaft', '', (#101));\n"
        "#121 = PRODUCT_DEFINITION_FORMATION('1', '', #120);\n"
        "#122 = PRODUCT_DEFINITION('design', '', #121, #104);\n"
        "\n"
        "/* Geometry frames & commercial surfaces (in inches) */\n"
        "#200 = CARTESIAN_POINT('Origin', (0., 0., 0.));\n"
        "#201 = DIRECTION('Z', (0., 0., 1.));\n"
        "#202 = DIRECTION('X', (1., 0., 0.));\n"
        "#203 = DIRECTION('Y', (0., 1., 0.));\n"
        "#204 = AXIS2_PLACEMENT_3D('RootFrame', #200, #201, #202);\n"
        "#205 = CARTESIAN_POINT('HousingPos', (4., 0., 0.));\n"
        "#206 = AXIS2_PLACEMENT_3D('HousingPlace', #205, #201, #202);\n"
        "#207 = CARTESIAN_POINT('ShaftPos', (0., 2.5, 1.));\n"
        "#208 = AXIS2_PLACEMENT_3D('ShaftPlace', #207, #201, #203);\n"
        "\n"
        "#210 = ELLIPSE('PortProfile', #204, 1.5, 0.75);\n"
        "#211 = AXIS1_PLACEMENT('ShaftRevAxis', #200, #201);\n"
        "#212 = SURFACE_OF_REVOLUTION('ShaftFillet', #210, #211);\n"
        "#213 = VECTOR('BossExtrude', #201, 2.0);\n"
        "#214 = SURFACE_OF_LINEAR_EXTRUSION('HousingWall', #210, #213);\n"
        "\n"
        "/* Complex rational blend patch (bilinear 2x2) inside Housing_Block */\n"
        "#220 = CARTESIAN_POINT('', (0., 0., 0.));\n"
        "#221 = CARTESIAN_POINT('', (0., 2., 0.));\n"
        "#222 = CARTESIAN_POINT('', (2., 0., 0.5));\n"
        "#223 = CARTESIAN_POINT('', (2., 2., 0.5));\n"
        "#224 = ( BOUNDED_SURFACE()\n"
        "         B_SPLINE_SURFACE(1, 1, ((#220, #221), (#222, #223)), .UNSPECIFIED., .F., .F., .F.)\n"
        "         B_SPLINE_SURFACE_WITH_KNOTS((2, 2), (2, 2), (0., 1.), (0., 1.), .UNSPECIFIED.)\n"
        "         GEOMETRIC_REPRESENTATION_ITEM()\n"
        "         RATIONAL_B_SPLINE_SURFACE(((1., 1.), (1., 1.)))\n"
        "         REPRESENTATION_ITEM('SW_Blend_Patch')\n"
        "         SURFACE() );\n"
        "\n"
        "/* PCURVEs + DEFINITIONAL_REPRESENTATION + SURFACE_CURVE + SEAM_CURVE */\n"
        "#230 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2)\n"
        "         PARAMETRIC_REPRESENTATION_CONTEXT()\n"
        "         REPRESENTATION_CONTEXT('2D', '') );\n"
        "#231 = CARTESIAN_POINT('', (0., 0.));\n"
        "#232 = DIRECTION('', (0., 1.));\n"
        "#233 = VECTOR('', #232, 1.);\n"
        "#234 = LINE('SW_PCurveLine', #231, #233);\n"
        "#235 = DEFINITIONAL_REPRESENTATION('', (#234), #230);\n"
        "#236 = PCURVE('SW_PC1', #224, #235);\n"
        "#237 = PCURVE('SW_PC2', #212, #235);\n"
        "#238 = LINE('SW_3DEdge', #220, #213);\n"
        "#239 = SURFACE_CURVE('SW_SC', #238, (#236), .PCURVE_S1.);\n"
        "#240 = SEAM_CURVE('SW_Seam', #238, (#236, #237), .PCURVE_S2.);\n"
        "\n"
        "/* Shells, BREP_WITH_VOIDS, OPEN_SHELL, ADVANCED_BREP_SHAPE_REPRESENTATION */\n"
        "#250 = ADVANCED_FACE('HousingFace1', (), #224, .T.);\n"
        "#251 = ADVANCED_FACE('ShaftFace1', (), #212, .T.);\n"
        "#252 = CLOSED_SHELL('HousingOuter', (#250));\n"
        "#253 = CLOSED_SHELL('HousingVoid', (#250));\n"
        "#254 = ORIENTED_CLOSED_SHELL('', *, #253, .F.);\n"
        "#255 = BREP_WITH_VOIDS('HousingBody', #252, (#254));\n"
        "#256 = OPEN_SHELL('CoverPatch', (#251));\n"
        "#257 = ADVANCED_BREP_SHAPE_REPRESENTATION('Housing_Rep', (#255, #204), #17);\n"
        "#258 = ADVANCED_BREP_SHAPE_REPRESENTATION('Shaft_Rep', (#251, #204), #17);\n"
        "#259 = SHAPE_REPRESENTATION('TopAssy_Rep', (#204, #206, #208), #17);\n"
        "\n"
        "/* NAUO + CONTEXT_DEPENDENT_SHAPE_REPRESENTATION + complex RRWT (SolidWorks assembly links) */\n"
        "#270 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('1', 'Housing_Block-1', '', #105, #112, $);\n"
        "#271 = PRODUCT_DEFINITION_SHAPE('', '', #270);\n"
        "#272 = ITEM_DEFINED_TRANSFORMATION('', '', #204, #206);\n"
        "#273 = ( REPRESENTATION_RELATIONSHIP('', '', #257, #259)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#272)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#274 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#273, #271);\n"
        "\n"
        "#280 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('2', 'Drive_Shaft-1', '', #105, #122, $);\n"
        "#281 = PRODUCT_DEFINITION_SHAPE('', '', #280);\n"
        "#282 = ITEM_DEFINED_TRANSFORMATION('', '', #204, #208);\n"
        "#283 = ( REPRESENTATION_RELATIONSHIP('', '', #258, #259)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#282)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#284 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#283, #281);\n"
        "\n"
        "/* Multi-body SolidWorks STYLED_ITEM -> COLOUR_RGB chains */\n"
        "#300 = COLOUR_RGB('AnodizedRed', 0.85, 0.12, 0.10);\n"
        "#301 = FILL_AREA_STYLE_COLOUR('', #300);\n"
        "#302 = FILL_AREA_STYLE('', (#301));\n"
        "#303 = SURFACE_STYLE_FILL_AREA(#302);\n"
        "#304 = SURFACE_SIDE_STYLE('', (#303));\n"
        "#305 = SURFACE_STYLE_USAGE(.BOTH., #304);\n"
        "#306 = PRESENTATION_STYLE_ASSIGNMENT((#305));\n"
        "#307 = STYLED_ITEM('HousingStyle', (#306), #255);\n"
        "\n"
        "#310 = COLOUR_RGB('MachinedAlum', 0.76, 0.78, 0.80);\n"
        "#311 = FILL_AREA_STYLE_COLOUR('', #310);\n"
        "#312 = FILL_AREA_STYLE('', (#311));\n"
        "#313 = SURFACE_STYLE_FILL_AREA(#312);\n"
        "#314 = SURFACE_SIDE_STYLE('', (#313));\n"
        "#315 = SURFACE_STYLE_USAGE(.BOTH., #314);\n"
        "#316 = PRESENTATION_STYLE_ASSIGNMENT((#315));\n"
        "#317 = STYLED_ITEM('ShaftStyle', (#316), #251);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )

    var rep = import_commercial_step_v6(sw_step)
    assert_true(rep.ok)
    assert_true(rep.schema_name.find("AUTOMOTIVE_DESIGN").or_else(-1) >= 0)
    assert_equal(rep.unit_name, "INCH")
    _assert_near(rep.unit_scale_to_meters, 0.0254, 1.0e-12)

    # Verify required counts on CommercialStepReport
    assert_equal(rep.complex_rational_surfaces, 1)
    assert_equal(rep.pcurves, 2)
    assert_equal(rep.styled_items, 2)
    assert_equal(rep.nauo_links, 2)
    assert_equal(rep.cartesian_points, 8)  # #200, #205, #207, #220..#223, #231

    # Verify NAUO + CONTEXT_DEPENDENT_SHAPE_REPRESENTATION assembly tree & inch->meter placements
    assert_equal(len(rep.assembly_links), 2)
    assert_equal(rep.assembly_links[0].name, "Housing_Block-1")
    assert_equal(rep.assembly_links[0].relating_product_name, "Gearbox_Top_Assy")
    assert_equal(rep.assembly_links[0].related_product_name, "Housing_Block")
    assert_equal(rep.assembly_links[0].cdsr_entity_id, 274)
    assert_true(rep.assembly_links[0].has_transform)
    _assert_near(rep.assembly_links[0].origin.x, 4.0 * 0.0254, 1.0e-9)
    _assert_near(rep.assembly_links[0].origin.y, 0.0, 1.0e-9)

    assert_equal(rep.assembly_links[1].name, "Drive_Shaft-1")
    assert_equal(rep.assembly_links[1].relating_product_name, "Gearbox_Top_Assy")
    assert_equal(rep.assembly_links[1].related_product_name, "Drive_Shaft")
    assert_equal(rep.assembly_links[1].cdsr_entity_id, 284)
    assert_true(rep.assembly_links[1].has_transform)
    _assert_near(rep.assembly_links[1].origin.y, 2.5 * 0.0254, 1.0e-9)
    _assert_near(rep.assembly_links[1].origin.z, 1.0 * 0.0254, 1.0e-9)

    # Verify STYLED_ITEM -> COLOUR_RGB resolution
    assert_equal(len(rep.styled_item_list), 2)
    assert_true(rep.styled_item_list[0].has_rgb)
    assert_equal(rep.styled_item_list[0].color_name, "AnodizedRed")
    assert_equal(rep.styled_item_list[0].target_type, "BREP_WITH_VOIDS")
    _assert_near(rep.styled_item_list[0].r, 0.85, 1.0e-9)
    _assert_near(rep.styled_item_list[0].g, 0.12, 1.0e-9)
    _assert_near(rep.styled_item_list[0].b, 0.10, 1.0e-9)

    assert_true(rep.styled_item_list[1].has_rgb)
    assert_equal(rep.styled_item_list[1].color_name, "MachinedAlum")
    assert_equal(rep.styled_item_list[1].target_type, "ADVANCED_FACE")
    _assert_near(rep.styled_item_list[1].r, 0.76, 1.0e-9)
    _assert_near(rep.styled_item_list[1].g, 0.78, 1.0e-9)
    _assert_near(rep.styled_item_list[1].b, 0.80, 1.0e-9)

    # Verify PCURVE, SURFACE_CURVE, SEAM_CURVE & complex rational surface scaling
    assert_equal(len(rep.pcurve_list), 2)
    assert_equal(rep.pcurve_list[0].basis_surface_type, "RATIONAL_B_SPLINE_SURFACE")
    assert_equal(rep.pcurve_list[1].basis_surface_type, "SURFACE_OF_REVOLUTION")
    assert_equal(len(rep.surface_curves), 2)
    _assert_near(rep.rational_surfaces[0].control_points[3].x, 2.0 * 0.0254, 1.0e-9)
    _assert_near(rep.rational_surfaces[0].control_points[3].z, 0.5 * 0.0254, 1.0e-9)

    # Verify commercial entities & shape reps
    assert_equal(len(rep.shape_reps), 2)
    assert_equal(len(rep.ellipses), 1)
    assert_equal(len(rep.revolutions), 1)
    assert_equal(len(rep.linear_extrusions), 1)
    assert_equal(len(rep.breps_with_voids), 1)
    assert_equal(len(rep.open_shells), 1)

    # Also verify OCCT / SolidWorks complex combined FOOT unit (`0.3048 m`) — direct & chained!
    var sw_foot_direct = String(
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n"
        "#10 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(304.8), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1., 0., 0., 0., 0., 0., 0.);\n"
        "#13 = ( CONVERSION_BASED_UNIT('FOOT', #11) LENGTH_UNIT() NAMED_UNIT(#12) );\n"
        "#14 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#13))\n"
        "        REPRESENTATION_CONTEXT('3D', 'Foot Context') );\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var rep_ft = import_commercial_step_v6(sw_foot_direct)
    assert_true(rep_ft.ok)
    assert_equal(rep_ft.unit_name, "FOOT")
    _assert_near(rep_ft.unit_scale_to_meters, 0.3048, 1.0e-12)

    var sw_foot_chained = String(
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        "#10 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1., 0., 0., 0., 0., 0., 0.);\n"
        "#13 = ( CONVERSION_BASED_UNIT('INCH', #11) LENGTH_UNIT() NAMED_UNIT(#12) );\n"
        "#14 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(12.0), #13);\n"
        "#15 = ( CONVERSION_BASED_UNIT('FOOT', #14) LENGTH_UNIT() NAMED_UNIT(#12) );\n"
        "#16 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#15))\n"
        "        REPRESENTATION_CONTEXT('3D', 'Chained Foot Context') );\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var rep_ft2 = import_commercial_step_v6(sw_foot_chained)
    assert_true(rep_ft2.ok)
    assert_equal(rep_ft2.unit_name, "FOOT")
    _assert_near(rep_ft2.unit_scale_to_meters, 0.3048, 1.0e-12)

    print(
        "[PASS] Test 5: SolidWorks Inch Assembly + Complex Units (unit="
        + rep.unit_name
        + ", nauo="
        + String(rep.nauo_links)
        + ", styled="
        + String(rep.styled_items)
        + ", pcurves="
        + String(rep.pcurves)
        + ", complex_nurbs="
        + String(rep.complex_rational_surfaces)
        + ", foot_scale="
        + String(rep_ft.unit_scale_to_meters)
        + ")"
    )


# ============================================================================
# Test 6: Commercial Multi-Part STEP Assembly -> Live TrimmedBRepSolid + Boolean
# ============================================================================


def test_commercial_step_assembly_to_trimmed_brep() raises:
    var step_assy = String(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "/* SolidWorks Imperial Multi-Part Assembly: NAUO + SE(3) + PCURVE + Complex Rational NURBS */\n"
        "FILE_DESCRIPTION(('SolidWorks Imperial Multi-Part Assembly'),'2;1');\n"
        "FILE_NAME('flange_pin_assy.STEP','2026-12-24T06:55:00',('Flint'),('SolidWorks'),\n"
        "  'SolidWorks 2025 SP4','SOLIDWORKS 2025','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "/* Complex Imperial INCH Length Unit + SI Angle Units */\n"
        "#10 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1., 0., 0., 0., 0., 0., 0.);\n"
        "#13 = ( CONVERSION_BASED_UNIT('INCH', #11)\n"
        "        LENGTH_UNIT()\n"
        "        NAMED_UNIT(#12) );\n"
        "#14 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#15 = ( NAMED_UNIT(*) SI_UNIT($, .STERADIAN.) SOLID_ANGLE_UNIT() );\n"
        "#16 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05), #13, 'distance_accuracy_value', '');\n"
        "#17 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3)\n"
        "        GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#16))\n"
        "        GLOBAL_UNIT_ASSIGNED_CONTEXT((#13, #14, #15))\n"
        "        REPRESENTATION_CONTEXT('3D', 'Imperial Inch Context') );\n"
        "#18 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2)\n"
        "        PARAMETRIC_REPRESENTATION_CONTEXT()\n"
        "        REPRESENTATION_CONTEXT('2D', '') );\n"
        "\n"
        "/* Assembly Product Tree */\n"
        "#100 = APPLICATION_CONTEXT('automotive design');\n"
        "#101 = PRODUCT_CONTEXT('', #100, 'mechanical');\n"
        "#102 = PRODUCT('ASM-100', 'Flange_Pin_Assy', '', (#101));\n"
        "#103 = PRODUCT_DEFINITION_FORMATION('1', '', #102);\n"
        "#104 = PRODUCT_DEFINITION_CONTEXT('part definition', #100, 'design');\n"
        "#105 = PRODUCT_DEFINITION('design', '', #103, #104);\n"
        "\n"
        "#110 = PRODUCT('PRT-201', 'Machined_Flange_Block', '', (#101));\n"
        "#111 = PRODUCT_DEFINITION_FORMATION('1', '', #110);\n"
        "#112 = PRODUCT_DEFINITION('design', '', #111, #104);\n"
        "#113 = PRODUCT_DEFINITION_SHAPE('', '', #112);\n"
        "\n"
        "#120 = PRODUCT('PRT-202', 'Locating_Pin_Collar', '', (#101));\n"
        "#121 = PRODUCT_DEFINITION_FORMATION('1', '', #120);\n"
        "#122 = PRODUCT_DEFINITION('design', '', #121, #104);\n"
        "#123 = PRODUCT_DEFINITION_SHAPE('', '', #122);\n"
        "\n"
        "/* Shared Directions & Assembly SE(3) Placement Frames (in inches) */\n"
        "#200 = CARTESIAN_POINT('Origin', (0., 0., 0.));\n"
        "#201 = DIRECTION('PosZ', (0., 0., 1.));\n"
        "#202 = DIRECTION('PosX', (1., 0., 0.));\n"
        "#203 = DIRECTION('PosY', (0., 1., 0.));\n"
        "#204 = AXIS2_PLACEMENT_3D('RootFrame', #200, #201, #202);\n"
        "#205 = CARTESIAN_POINT('FlangeOrigin', (2., 1., 0.5));\n"
        "#206 = AXIS2_PLACEMENT_3D('FlangePlace', #205, #201, #203);\n"
        "#207 = CARTESIAN_POINT('PinOrigin', (8., 2., 0.));\n"
        "#208 = AXIS2_PLACEMENT_3D('PinPlace', #207, #201, #202);\n"
        "#209 = DIRECTION('NegZ', (0., 0., -1.));\n"
        "#210 = DIRECTION('NegX', (-1., 0., 0.));\n"
        "#211 = DIRECTION('NegY', (0., -1., 0.));\n"
        "\n"
        "/* ================================================================== */\n"
        "/* Body 0: Machined_Flange_Block [0,4] x [0,3] x [0,2] inches         */\n"
        "/*   Top face (z=2) is a complex rational bicubic/biquadratic NURBS   */\n"
        "/*   surface with explicit 2D PCURVEs on all 4 top edges!             */\n"
        "/* ================================================================== */\n"
        "#300 = CARTESIAN_POINT('B000', (0., 0., 0.));\n"
        "#301 = CARTESIAN_POINT('B100', (4., 0., 0.));\n"
        "#302 = CARTESIAN_POINT('B110', (4., 3., 0.));\n"
        "#303 = CARTESIAN_POINT('B010', (0., 3., 0.));\n"
        "#304 = CARTESIAN_POINT('T001', (0., 0., 2.));\n"
        "#305 = CARTESIAN_POINT('T101', (4., 0., 2.));\n"
        "#306 = CARTESIAN_POINT('T111', (4., 3., 2.));\n"
        "#307 = CARTESIAN_POINT('T011', (0., 3., 2.));\n"
        "\n"
        "#310 = VERTEX_POINT('V0', #300);\n"
        "#311 = VERTEX_POINT('V1', #301);\n"
        "#312 = VERTEX_POINT('V2', #302);\n"
        "#313 = VERTEX_POINT('V3', #303);\n"
        "#314 = VERTEX_POINT('V4', #304);\n"
        "#315 = VERTEX_POINT('V5', #305);\n"
        "#316 = VERTEX_POINT('V6', #306);\n"
        "#317 = VERTEX_POINT('V7', #307);\n"
        "\n"
        "/* Complex multi-line rational 3x3 NURBS top surface at z = 2.0 in */\n"
        "#320 = CARTESIAN_POINT('', (0., 1.5, 2.));\n"
        "#321 = CARTESIAN_POINT('', (2., 0., 2.));\n"
        "#322 = CARTESIAN_POINT('', (2., 1.5, 2.));\n"
        "#323 = CARTESIAN_POINT('', (2., 3., 2.));\n"
        "#324 = CARTESIAN_POINT('', (4., 1.5, 2.));\n"
        "#325 = ( BOUNDED_SURFACE()\n"
        "         B_SPLINE_SURFACE(2, 2, (\n"
        "           (#304, #320, #307),\n"
        "           (#321, #322, #323),\n"
        "           (#305, #324, #306)),\n"
        "           .PLANE_SURF., .F., .F., .F.)\n"
        "         B_SPLINE_SURFACE_WITH_KNOTS((3, 3), (3, 3), (0., 1.), (0., 1.), .PIECEWISE_BEZIER_KNOTS.)\n"
        "         GEOMETRIC_REPRESENTATION_ITEM()\n"
        "         RATIONAL_B_SPLINE_SURFACE((\n"
        "           (1., 0.707106781186548, 1.),\n"
        "           (0.707106781186548, 0.5, 0.707106781186548),\n"
        "           (1., 0.707106781186548, 1.)))\n"
        "         REPRESENTATION_ITEM('Top_Rational_NURBS_Deck')\n"
        "         SURFACE() );\n"
        "\n"
        "/* 5 Planar Face Surfaces */\n"
        "#330 = AXIS2_PLACEMENT_3D('PlBot', #300, #209, #203);\n"
        "#331 = PLANE('BotPlane', #330);\n"
        "#332 = AXIS2_PLACEMENT_3D('PlFront', #300, #211, #202);\n"
        "#333 = PLANE('FrontPlane', #332);\n"
        "#334 = AXIS2_PLACEMENT_3D('PlRight', #301, #202, #203);\n"
        "#335 = PLANE('RightPlane', #334);\n"
        "#336 = AXIS2_PLACEMENT_3D('PlBack', #303, #203, #201);\n"
        "#337 = PLANE('BackPlane', #336);\n"
        "#338 = AXIS2_PLACEMENT_3D('PlLeft', #300, #210, #201);\n"
        "#339 = PLANE('LeftPlane', #338);\n"
        "\n"
        "/* 3D Line Curves for the 12 Block Edges */\n"
        "#340 = VECTOR('', #202, 4.); #341 = VECTOR('', #203, 3.);\n"
        "#342 = VECTOR('', #210, 4.); #343 = VECTOR('', #211, 3.);\n"
        "#344 = VECTOR('', #201, 2.);\n"
        "#350 = LINE('LB0', #300, #340); #351 = LINE('LB1', #301, #341);\n"
        "#352 = LINE('LB2', #302, #342); #353 = LINE('LB3', #303, #343);\n"
        "#354 = LINE('LT0', #304, #340); #355 = LINE('LT1', #305, #341);\n"
        "#356 = LINE('LT2', #306, #342); #357 = LINE('LT3', #307, #343);\n"
        "#358 = LINE('LV0', #300, #344); #359 = LINE('LV1', #301, #344);\n"
        "#360 = LINE('LV2', #302, #344); #361 = LINE('LV3', #303, #344);\n"
        "\n"
        "/* 2D PCURVEs on the Complex Rational Top NURBS Surface (#325) */\n"
        "#370 = CARTESIAN_POINT('', (0., 0.));\n"
        "#371 = CARTESIAN_POINT('', (1., 0.));\n"
        "#372 = CARTESIAN_POINT('', (1., 1.));\n"
        "#373 = CARTESIAN_POINT('', (0., 1.));\n"
        "#374 = DIRECTION('', (1., 0.)); #375 = DIRECTION('', (0., 1.));\n"
        "#376 = DIRECTION('', (-1., 0.)); #377 = DIRECTION('', (0., -1.));\n"
        "#378 = VECTOR('', #374, 1.); #379 = VECTOR('', #375, 1.);\n"
        "#380 = VECTOR('', #376, 1.); #381 = VECTOR('', #377, 1.);\n"
        "#382 = LINE('PC2D_T0', #370, #378); #383 = DEFINITIONAL_REPRESENTATION('', (#382), #18);\n"
        "#384 = PCURVE('PC_T0', #325, #383); #385 = SURFACE_CURVE('SC_T0', #354, (#384), .PCURVE_S1.);\n"
        "#386 = LINE('PC2D_T1', #371, #379); #387 = DEFINITIONAL_REPRESENTATION('', (#386), #18);\n"
        "#388 = PCURVE('PC_T1', #325, #387); #389 = SURFACE_CURVE('SC_T1', #355, (#388), .PCURVE_S1.);\n"
        "#390 = LINE('PC2D_T2', #372, #380); #391 = DEFINITIONAL_REPRESENTATION('', (#390), #18);\n"
        "#392 = PCURVE('PC_T2', #325, #391); #393 = SURFACE_CURVE('SC_T2', #356, (#392), .PCURVE_S1.);\n"
        "#394 = LINE('PC2D_T3', #373, #381); #395 = DEFINITIONAL_REPRESENTATION('', (#394), #18);\n"
        "#396 = PCURVE('PC_T3', #325, #395); #397 = SURFACE_CURVE('SC_T3', #357, (#396), .PCURVE_S1.);\n"
        "\n"
        "/* 12 Canonical EDGE_CURVEs */\n"
        "#400 = EDGE_CURVE('EB0', #310, #311, #350, .T.);\n"
        "#401 = EDGE_CURVE('EB1', #311, #312, #351, .T.);\n"
        "#402 = EDGE_CURVE('EB2', #312, #313, #352, .T.);\n"
        "#403 = EDGE_CURVE('EB3', #313, #310, #353, .T.);\n"
        "#404 = EDGE_CURVE('ET0', #314, #315, #385, .T.);\n"
        "#405 = EDGE_CURVE('ET1', #315, #316, #389, .T.);\n"
        "#406 = EDGE_CURVE('ET2', #316, #317, #393, .T.);\n"
        "#407 = EDGE_CURVE('ET3', #317, #314, #397, .T.);\n"
        "#408 = EDGE_CURVE('EV0', #310, #314, #358, .T.);\n"
        "#409 = EDGE_CURVE('EV1', #311, #315, #359, .T.);\n"
        "#410 = EDGE_CURVE('EV2', #312, #316, #360, .T.);\n"
        "#411 = EDGE_CURVE('EV3', #313, #317, #361, .T.);\n"
        "\n"
        "/* 6 ADVANCED_FACEs for Machined_Flange_Block */\n"
        "/* Bottom (-Z): V0->V3->V2->V1 */\n"
        "#420 = ORIENTED_EDGE('', *, *, #403, .F.); #421 = ORIENTED_EDGE('', *, *, #402, .F.);\n"
        "#422 = ORIENTED_EDGE('', *, *, #401, .F.); #423 = ORIENTED_EDGE('', *, *, #400, .F.);\n"
        "#424 = EDGE_LOOP('', (#420, #421, #422, #423)); #425 = FACE_OUTER_BOUND('', #424, .T.);\n"
        "#426 = ADVANCED_FACE('FlangeBot', (#425), #331, .T.);\n"
        "/* Top (+Z NURBS): V4->V5->V6->V7 */\n"
        "#430 = ORIENTED_EDGE('', *, *, #404, .T.); #431 = ORIENTED_EDGE('', *, *, #405, .T.);\n"
        "#432 = ORIENTED_EDGE('', *, *, #406, .T.); #433 = ORIENTED_EDGE('', *, *, #407, .T.);\n"
        "#434 = EDGE_LOOP('', (#430, #431, #432, #433)); #435 = FACE_OUTER_BOUND('', #434, .T.);\n"
        "#436 = ADVANCED_FACE('FlangeTopNURBS', (#435), #325, .T.);\n"
        "/* Front (-Y): V0->V1->V5->V4 */\n"
        "#440 = ORIENTED_EDGE('', *, *, #400, .T.); #441 = ORIENTED_EDGE('', *, *, #409, .T.);\n"
        "#442 = ORIENTED_EDGE('', *, *, #404, .F.); #443 = ORIENTED_EDGE('', *, *, #408, .F.);\n"
        "#444 = EDGE_LOOP('', (#440, #441, #442, #443)); #445 = FACE_OUTER_BOUND('', #444, .T.);\n"
        "#446 = ADVANCED_FACE('FlangeFront', (#445), #333, .T.);\n"
        "/* Right (+X): V1->V2->V6->V5 */\n"
        "#450 = ORIENTED_EDGE('', *, *, #401, .T.); #451 = ORIENTED_EDGE('', *, *, #410, .T.);\n"
        "#452 = ORIENTED_EDGE('', *, *, #405, .F.); #453 = ORIENTED_EDGE('', *, *, #409, .F.);\n"
        "#454 = EDGE_LOOP('', (#450, #451, #452, #453)); #455 = FACE_OUTER_BOUND('', #454, .T.);\n"
        "#456 = ADVANCED_FACE('FlangeRight', (#455), #335, .T.);\n"
        "/* Back (+Y): V2->V3->V7->V6 */\n"
        "#460 = ORIENTED_EDGE('', *, *, #402, .T.); #461 = ORIENTED_EDGE('', *, *, #411, .T.);\n"
        "#462 = ORIENTED_EDGE('', *, *, #406, .F.); #463 = ORIENTED_EDGE('', *, *, #410, .F.);\n"
        "#464 = EDGE_LOOP('', (#460, #461, #462, #463)); #465 = FACE_OUTER_BOUND('', #464, .T.);\n"
        "#466 = ADVANCED_FACE('FlangeBack', (#465), #337, .T.);\n"
        "/* Left (-X): V3->V0->V4->V7 */\n"
        "#470 = ORIENTED_EDGE('', *, *, #403, .T.); #471 = ORIENTED_EDGE('', *, *, #408, .T.);\n"
        "#472 = ORIENTED_EDGE('', *, *, #407, .F.); #473 = ORIENTED_EDGE('', *, *, #411, .F.);\n"
        "#474 = EDGE_LOOP('', (#470, #471, #472, #473)); #475 = FACE_OUTER_BOUND('', #474, .T.);\n"
        "#476 = ADVANCED_FACE('FlangeLeft', (#475), #339, .T.);\n"
        "\n"
        "#489 = CLOSED_SHELL('FlangeShell', (#426, #436, #446, #456, #466, #476));\n"
        "#490 = MANIFOLD_SOLID_BREP('Machined_Flange_Solid', #489);\n"
        "#491 = ADVANCED_BREP_SHAPE_REPRESENTATION('Flange_Rep', (#490, #204), #17);\n"
        "#492 = SHAPE_DEFINITION_REPRESENTATION(#113, #491);\n"
        "\n"
        "/* ================================================================== */\n"
        "/* Body 1: Locating_Pin_Collar (R=0.75 in, H=3.0 in, SolidWorks Cyl)  */\n"
        "/* ================================================================== */\n"
        "#600 = CARTESIAN_POINT('PinBotC', (0., 0., 0.));\n"
        "#601 = CARTESIAN_POINT('PinTopC', (0., 0., 3.));\n"
        "#602 = CARTESIAN_POINT('PinBotSeam', (0.75, 0., 0.));\n"
        "#603 = CARTESIAN_POINT('PinTopSeam', (0.75, 0., 3.));\n"
        "#604 = VERTEX_POINT('PV0', #602);\n"
        "#605 = VERTEX_POINT('PV1', #603);\n"
        "#606 = AXIS2_PLACEMENT_3D('PinCylAx', #600, #201, #202);\n"
        "#607 = AXIS2_PLACEMENT_3D('PinTopAx', #601, #201, #202);\n"
        "#608 = AXIS2_PLACEMENT_3D('PinBotOutAx', #600, #209, #202);\n"
        "#609 = CYLINDRICAL_SURFACE('PinWallSurf', #606, 0.75);\n"
        "#610 = PLANE('PinTopPlane', #607);\n"
        "#611 = PLANE('PinBotPlane', #608);\n"
        "#612 = CIRCLE('PinBotCirc', #606, 0.75);\n"
        "#613 = CIRCLE('PinTopCirc', #607, 0.75);\n"
        "#614 = EDGE_CURVE('PinBotEdge', #604, #604, #612, .T.);\n"
        "#615 = EDGE_CURVE('PinTopEdge', #605, #605, #613, .T.);\n"
        "#616 = ORIENTED_EDGE('', *, *, #614, .T.);\n"
        "#617 = ORIENTED_EDGE('', *, *, #615, .T.);\n"
        "#618 = ORIENTED_EDGE('', *, *, #614, .F.);\n"
        "#619 = EDGE_LOOP('', (#616)); #620 = FACE_OUTER_BOUND('', #619, .T.);\n"
        "#621 = EDGE_LOOP('', (#617)); #622 = FACE_BOUND('', #621, .T.);\n"
        "#623 = ADVANCED_FACE('PinWall', (#620, #622), #609, .T.);\n"
        "#624 = EDGE_LOOP('', (#617)); #625 = FACE_OUTER_BOUND('', #624, .T.);\n"
        "#626 = ADVANCED_FACE('PinTopCap', (#625), #610, .T.);\n"
        "#627 = EDGE_LOOP('', (#618)); #628 = FACE_OUTER_BOUND('', #627, .T.);\n"
        "#629 = ADVANCED_FACE('PinBotCap', (#628), #611, .T.);\n"
        "#689 = CLOSED_SHELL('PinShell', (#623, #626, #629));\n"
        "#690 = MANIFOLD_SOLID_BREP('Locating_Pin_Solid', #689);\n"
        "#691 = ADVANCED_BREP_SHAPE_REPRESENTATION('Pin_Rep', (#690, #204), #17);\n"
        "#692 = SHAPE_DEFINITION_REPRESENTATION(#123, #691);\n"
        "\n"
        "/* Top-Level Assembly Rep & NAUO + CDSR + SE(3) Rigid Transforms */\n"
        "#699 = SHAPE_REPRESENTATION('TopAssy_Rep', (#204, #206, #208), #17);\n"
        "#700 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('1', 'Machined_Flange_Block-1', '', #105, #112, $);\n"
        "#701 = PRODUCT_DEFINITION_SHAPE('', '', #700);\n"
        "#702 = ITEM_DEFINED_TRANSFORMATION('', '', #204, #206);\n"
        "#703 = ( REPRESENTATION_RELATIONSHIP('', '', #491, #699)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#702)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#704 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#703, #701);\n"
        "\n"
        "#710 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('2', 'Locating_Pin_Collar-1', '', #105, #122, $);\n"
        "#711 = PRODUCT_DEFINITION_SHAPE('', '', #710);\n"
        "#712 = ITEM_DEFINED_TRANSFORMATION('', '', #204, #208);\n"
        "#713 = ( REPRESENTATION_RELATIONSHIP('', '', #691, #699)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#712)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#714 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#713, #711);\n"
        "\n"
        "/* STYLED_ITEM -> COLOUR_RGB for Both Assembly Bodies */\n"
        "#800 = COLOUR_RGB('MachinedSteelBlue', 0.20, 0.45, 0.78);\n"
        "#801 = FILL_AREA_STYLE_COLOUR('', #800);\n"
        "#802 = FILL_AREA_STYLE('', (#801));\n"
        "#803 = SURFACE_STYLE_FILL_AREA(#802);\n"
        "#804 = SURFACE_SIDE_STYLE('', (#803));\n"
        "#805 = SURFACE_STYLE_USAGE(.BOTH., #804);\n"
        "#806 = PRESENTATION_STYLE_ASSIGNMENT((#805));\n"
        "#807 = STYLED_ITEM('FlangeStyle', (#806), #490);\n"
        "\n"
        "#810 = COLOUR_RGB('BrassGold', 0.85, 0.68, 0.22);\n"
        "#811 = FILL_AREA_STYLE_COLOUR('', #810);\n"
        "#812 = FILL_AREA_STYLE('', (#811));\n"
        "#813 = SURFACE_STYLE_FILL_AREA(#812);\n"
        "#814 = SURFACE_SIDE_STYLE('', (#813));\n"
        "#815 = SURFACE_STYLE_USAGE(.BOTH., #814);\n"
        "#816 = PRESENTATION_STYLE_ASSIGNMENT((#815));\n"
        "#817 = STYLED_ITEM('PinStyle', (#816), #690);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )

    var assy = import_commercial_step_assembly_v6(step_assy)
    assert_equal(assy.unit_name, "INCH")
    _assert_near(assy.unit_scale_m, 0.0254, 1.0e-12)
    assert_equal(assy.nauo_links, 2)
    assert_equal(len(assy.bodies), 2)
    assert_true(assy.pcurves_used >= 4)
    assert_true(assy.complex_nurbs_used >= 1)
    assert_equal(assy.total_faces, 10)  # 6 (flange block) + 4 (split pin cylinder)

    var inch = 0.0254
    var pi = 3.14159265358979323846

    # Verify Body 0: Machined_Flange_Block (4 x 3 x 2 in, rotated 90 deg around Z + translated (2, 1, 0.5) in)
    var b0 = assy.bodies[0].copy()
    assert_equal(b0.name, "Machined_Flange_Block-1")
    assert_true(b0.is_watertight)
    assert_equal(b0.open_edges, 0)
    assert_equal(b0.non_manifold_edges, 0)
    assert_true(b0.has_style)
    _assert_near(b0.color_r, 0.20, 1.0e-9)
    _assert_near(b0.color_g, 0.45, 1.0e-9)
    _assert_near(b0.color_b, 0.78, 1.0e-9)
    var exp_vol0 = (4.0 * inch) * (3.0 * inch) * (2.0 * inch)
    _assert_near(b0.volume, exp_vol0, exp_vol0 * 1.0e-4)
    # Verify exact SE(3)-transformed AABB: [-1, 2] x [1, 5] x [0.5, 2.5] in
    _assert_near(b0.solid.aabb_min.x, -1.0 * inch, 1.0e-6)
    _assert_near(b0.solid.aabb_max.x, 2.0 * inch, 1.0e-6)
    _assert_near(b0.solid.aabb_min.y, 1.0 * inch, 1.0e-6)
    _assert_near(b0.solid.aabb_max.y, 5.0 * inch, 1.0e-6)
    _assert_near(b0.solid.aabb_min.z, 0.5 * inch, 1.0e-6)
    _assert_near(b0.solid.aabb_max.z, 2.5 * inch, 1.0e-6)

    # Verify Body 1: Locating_Pin_Collar (R=0.75 in, H=3.0 in, placed at (8, 2, 0) in)
    var b1 = assy.bodies[1].copy()
    assert_equal(b1.name, "Locating_Pin_Collar-1")
    assert_true(b1.is_watertight)
    assert_equal(b1.open_edges, 0)
    assert_equal(b1.non_manifold_edges, 0)
    assert_true(b1.has_style)
    _assert_near(b1.color_r, 0.85, 1.0e-9)
    _assert_near(b1.color_g, 0.68, 1.0e-9)
    _assert_near(b1.color_b, 0.22, 1.0e-9)
    var exp_vol1 = pi * (0.75 * inch) * (0.75 * inch) * (3.0 * inch)
    assert_true(abs(b1.volume - exp_vol1) / exp_vol1 < 0.015)
    _assert_near(b1.solid.aabb_min.x, (8.0 - 0.75) * inch, 1.0e-4)
    _assert_near(b1.solid.aabb_max.x, (8.0 + 0.75) * inch, 1.0e-4)
    _assert_near(b1.solid.aabb_min.y, (2.0 - 0.75) * inch, 1.0e-4)
    _assert_near(b1.solid.aabb_max.y, (2.0 + 0.75) * inch, 1.0e-4)

    # Run a LIVE curved B-Rep boolean (BOOL_SUBTRACT through-bore) right on imported body0!
    var bore_r = 0.6 * inch
    var cutter = make_trimmed_cylinder(
        Vec3d(0.5 * inch, 3.0 * inch, 0.0),
        Vec3d(0.0, 0.0, 1.0),
        bore_r,
        4.0 * inch,
    )
    var cut_res = brep_boolean_curved(b0.solid, cutter, BOOL_SUBTRACT)
    var cut_solid = cut_res[0].copy()
    var cut_mesh = tessellate_trimmed_brep_watertight(cut_solid, 0.002)
    assert_true(cut_mesh.is_watertight)
    assert_equal(cut_mesh.open_edges, 0)
    assert_equal(cut_mesh.non_manifold_edges, 0)
    var exp_cut_vol = exp_vol0 - pi * bore_r * bore_r * (2.0 * inch)
    assert_true(abs(cut_mesh.volume - exp_cut_vol) / exp_cut_vol < 0.015)

    # Also feed imported+edited STEP body straight into Curved Analytic HLR!
    var step_hlr = compute_curved_hlr_v6(cut_solid, Vec3(1.0, 0.85, 1.0), "IMPORTED STEP CUT FLANGE")
    assert_true(step_hlr.analytic_silhouette_curves >= 2)
    assert_true(step_hlr.hlr.visible_edges > 0)
    assert_true(step_hlr.hlr.hidden_edges > 0)
    assert_true(step_hlr.used_gpu_broadphase)

    print(
        "[PASS] Test 6: Commercial STEP Assembly -> Live TrimmedBRepSolid + Boolean"
        + " (unit=" + assy.unit_name
        + ", bodies=" + String(len(assy.bodies))
        + ", pcurves=" + String(assy.pcurves_used)
        + ", nurbs=" + String(assy.complex_nurbs_used)
        + ", vol0=" + String(b0.volume)
        + ", vol1=" + String(b1.volume)
        + ", cut_vol=" + String(cut_mesh.volume)
        + ", cut_open=" + String(cut_mesh.open_edges)
        + ")"
    )


# ============================================================================
# Test 7: Exact Analytic `N(u,v) · V = 0` Curved HLR Directly on TrimmedBRepSolid
# ============================================================================


def test_curved_analytic_hlr_on_trimmed_brep() raises:
    # (a) Curved Box - Cylinder TrimmedBRepSolid
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -0.5), Vec3d(1.0, 1.0, 0.5))
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.0), Vec3d(0.0, 0.0, 1.0), 0.45, 2.0)
    var bool_res = brep_boolean_curved(box, cyl, BOOL_SUBTRACT)
    var bored = bool_res[0].copy()

    var hlr_bc = compute_curved_hlr_v6(bored, Vec3(1.0, 0.85, 1.0), "CURVED BOX-CYLINDER HLR")
    assert_true(hlr_bc.analytic_silhouette_curves >= 2)
    assert_true(hlr_bc.boundary_curves > 0)
    assert_true(hlr_bc.hlr.visible_edges > 0)
    assert_true(hlr_bc.hlr.hidden_edges > 0)
    assert_equal(len(hlr_bc.hlr.segments), hlr_bc.hlr.visible_edges + hlr_bc.hlr.hidden_edges)
    assert_true(hlr_bc.used_gpu_broadphase)
    assert_true(hlr_bc.svg.find("<svg").or_else(-1) >= 0)
    assert_true(hlr_bc.svg.find("width=\"1200\"").or_else(-1) >= 0)
    assert_true(hlr_bc.svg.find("stroke-dasharray=\"6 4\"").or_else(-1) >= 0)
    assert_true(hlr_bc.svg.find("CURVED BOX-CYLINDER HLR").or_else(-1) >= 0)
    assert_true(hlr_bc.svg.find("</svg>").or_else(-1) >= 0)

    # (b) Exact Analytic Sphere Great-Circle Silhouette HLR
    var sph_r = 0.8
    var sph = make_trimmed_sphere(Vec3d(0.0, 0.0, 0.0), sph_r)
    var hlr_sp = compute_curved_hlr_v6(sph, Vec3(1.0, 0.7, 0.9), "EXACT SPHERE GREAT-CIRCLE HLR")
    assert_true(hlr_sp.analytic_silhouette_curves >= 2)
    assert_true(hlr_sp.hlr.visible_edges > 0)
    assert_true(hlr_sp.used_gpu_broadphase)
    assert_true(hlr_sp.svg.find("<svg").or_else(-1) >= 0)
    assert_true(hlr_sp.svg.find("EXACT SPHERE GREAT-CIRCLE HLR").or_else(-1) >= 0)
    assert_true(hlr_sp.svg.find("</svg>").or_else(-1) >= 0)

    # Verify every sphere silhouette segment lies on the EXACT great circle radius R = 0.8
    for i in range(len(hlr_sp.hlr.segments)):
        var seg = hlr_sp.hlr.segments[i]
        var r0 = sqrt(seg.u0 * seg.u0 + seg.v0 * seg.v0)
        var r1 = sqrt(seg.u1 * seg.u1 + seg.v1 * seg.v1)
        _assert_near(r0, sph_r, 1.0e-5)
        _assert_near(r1, sph_r, 1.0e-5)

    # (c) Cone exact analytic generators & Torus 2D Newton-refined N(u,v)·V = 0 silhouettes
    var cone = make_trimmed_cone(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.6, 1.2, 0.2)
    var hlr_cn = compute_curved_hlr_v6(cone, Vec3(1.0, 0.4, 0.2), "CONE ANALYTIC HLR")
    assert_true(hlr_cn.analytic_silhouette_curves >= 2)
    assert_true(hlr_cn.hlr.visible_edges > 0)
    assert_true(hlr_cn.hlr.hidden_edges > 0)
    assert_true(hlr_cn.used_gpu_broadphase)

    var tor = make_trimmed_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.8, 0.25)
    var hlr_tr = compute_curved_hlr_v6(tor, Vec3(1.0, 0.6, 0.8), "TORUS MARCHING-NEWTON HLR")
    assert_true(hlr_tr.analytic_silhouette_curves >= 2)
    assert_true(hlr_tr.hlr.visible_edges > 0)
    assert_true(hlr_tr.hlr.hidden_edges > 0)
    assert_true(hlr_tr.used_gpu_broadphase)

    print(
        "[PASS] Test 7: Curved Analytic HLR on TrimmedBRepSolid"
        + " (box-cyl sil=" + String(hlr_bc.analytic_silhouette_curves)
        + ", bnd=" + String(hlr_bc.boundary_curves)
        + ", vis=" + String(hlr_bc.hlr.visible_edges)
        + ", hid=" + String(hlr_bc.hlr.hidden_edges)
        + ", gpu=" + String(hlr_bc.used_gpu_broadphase)
        + "; sphere sil=" + String(hlr_sp.analytic_silhouette_curves)
        + ", vis=" + String(hlr_sp.hlr.visible_edges)
        + "; cone sil=" + String(hlr_cn.analytic_silhouette_curves)
        + "; torus sil=" + String(hlr_tr.analytic_silhouette_curves)
        + ", svg_bytes=" + String(hlr_bc.svg.byte_length())
        + ")"
    )


# ============================================================================
# Test 8: Round-5 STEP Hardening (FACE_BOUND before FACE_OUTER_BOUND,
#         Multi-Level NAUO SE(3) Composition & Reversed RR, BREP_WITH_VOIDS)
# ============================================================================


def _emit_step_box_shell(
    base_id: Int,
    name: String,
    x0: Float64,
    y0: Float64,
    z0: Float64,
    x1: Float64,
    y1: Float64,
    z1: Float64,
) -> Tuple[String, Int]:
    """Emit a watertight 6-face STEP `CLOSED_SHELL` box `[x0,x1]x[y0,y1]x[z0,z1]`.

    Uses entity IDs `[base_id .. base_id + 149]` and returns `(step_chunk, closed_shell_id)`.
    """
    var b = base_id
    var dx = x1 - x0
    var dy = y1 - y0
    var dz = z1 - z0
    var s = String("")
    # Shared directions: b+0..b+5 = +X, +Y, +Z, -X, -Y, -Z
    s += "#" + String(b + 0) + " = DIRECTION('', (1., 0., 0.));\n"
    s += "#" + String(b + 1) + " = DIRECTION('', (0., 1., 0.));\n"
    s += "#" + String(b + 2) + " = DIRECTION('', (0., 0., 1.));\n"
    s += "#" + String(b + 3) + " = DIRECTION('', (-1., 0., 0.));\n"
    s += "#" + String(b + 4) + " = DIRECTION('', (0., -1., 0.));\n"
    s += "#" + String(b + 5) + " = DIRECTION('', (0., 0., -1.));\n"
    # 8 corners: b+10..b+17
    s += "#" + String(b + 10) + " = CARTESIAN_POINT('', (" + String(x0) + ", " + String(y0) + ", " + String(z0) + "));\n"
    s += "#" + String(b + 11) + " = CARTESIAN_POINT('', (" + String(x1) + ", " + String(y0) + ", " + String(z0) + "));\n"
    s += "#" + String(b + 12) + " = CARTESIAN_POINT('', (" + String(x1) + ", " + String(y1) + ", " + String(z0) + "));\n"
    s += "#" + String(b + 13) + " = CARTESIAN_POINT('', (" + String(x0) + ", " + String(y1) + ", " + String(z0) + "));\n"
    s += "#" + String(b + 14) + " = CARTESIAN_POINT('', (" + String(x0) + ", " + String(y0) + ", " + String(z1) + "));\n"
    s += "#" + String(b + 15) + " = CARTESIAN_POINT('', (" + String(x1) + ", " + String(y0) + ", " + String(z1) + "));\n"
    s += "#" + String(b + 16) + " = CARTESIAN_POINT('', (" + String(x1) + ", " + String(y1) + ", " + String(z1) + "));\n"
    s += "#" + String(b + 17) + " = CARTESIAN_POINT('', (" + String(x0) + ", " + String(y1) + ", " + String(z1) + "));\n"
    # 8 vertices: b+20..b+27
    for k in range(8):
        s += "#" + String(b + 20 + k) + " = VERTEX_POINT('', #" + String(b + 10 + k) + ");\n"
    # 5 vectors: b+30..b+34 (+X*dx, +Y*dy, -X*dx, -Y*dy, +Z*dz)
    s += "#" + String(b + 30) + " = VECTOR('', #" + String(b + 0) + ", " + String(dx) + ");\n"
    s += "#" + String(b + 31) + " = VECTOR('', #" + String(b + 1) + ", " + String(dy) + ");\n"
    s += "#" + String(b + 32) + " = VECTOR('', #" + String(b + 3) + ", " + String(dx) + ");\n"
    s += "#" + String(b + 33) + " = VECTOR('', #" + String(b + 4) + ", " + String(dy) + ");\n"
    s += "#" + String(b + 34) + " = VECTOR('', #" + String(b + 2) + ", " + String(dz) + ");\n"
    # 12 lines: b+40..b+51
    s += "#" + String(b + 40) + " = LINE('', #" + String(b + 10) + ", #" + String(b + 30) + ");\n"
    s += "#" + String(b + 41) + " = LINE('', #" + String(b + 11) + ", #" + String(b + 31) + ");\n"
    s += "#" + String(b + 42) + " = LINE('', #" + String(b + 12) + ", #" + String(b + 32) + ");\n"
    s += "#" + String(b + 43) + " = LINE('', #" + String(b + 13) + ", #" + String(b + 33) + ");\n"
    s += "#" + String(b + 44) + " = LINE('', #" + String(b + 14) + ", #" + String(b + 30) + ");\n"
    s += "#" + String(b + 45) + " = LINE('', #" + String(b + 15) + ", #" + String(b + 31) + ");\n"
    s += "#" + String(b + 46) + " = LINE('', #" + String(b + 16) + ", #" + String(b + 32) + ");\n"
    s += "#" + String(b + 47) + " = LINE('', #" + String(b + 17) + ", #" + String(b + 33) + ");\n"
    s += "#" + String(b + 48) + " = LINE('', #" + String(b + 10) + ", #" + String(b + 34) + ");\n"
    s += "#" + String(b + 49) + " = LINE('', #" + String(b + 11) + ", #" + String(b + 34) + ");\n"
    s += "#" + String(b + 50) + " = LINE('', #" + String(b + 12) + ", #" + String(b + 34) + ");\n"
    s += "#" + String(b + 51) + " = LINE('', #" + String(b + 13) + ", #" + String(b + 34) + ");\n"
    # 12 EDGE_CURVEs: b+60..b+71
    s += "#" + String(b + 60) + " = EDGE_CURVE('', #" + String(b + 20) + ", #" + String(b + 21) + ", #" + String(b + 40) + ", .T.);\n"
    s += "#" + String(b + 61) + " = EDGE_CURVE('', #" + String(b + 21) + ", #" + String(b + 22) + ", #" + String(b + 41) + ", .T.);\n"
    s += "#" + String(b + 62) + " = EDGE_CURVE('', #" + String(b + 22) + ", #" + String(b + 23) + ", #" + String(b + 42) + ", .T.);\n"
    s += "#" + String(b + 63) + " = EDGE_CURVE('', #" + String(b + 23) + ", #" + String(b + 20) + ", #" + String(b + 43) + ", .T.);\n"
    s += "#" + String(b + 64) + " = EDGE_CURVE('', #" + String(b + 24) + ", #" + String(b + 25) + ", #" + String(b + 44) + ", .T.);\n"
    s += "#" + String(b + 65) + " = EDGE_CURVE('', #" + String(b + 25) + ", #" + String(b + 26) + ", #" + String(b + 45) + ", .T.);\n"
    s += "#" + String(b + 66) + " = EDGE_CURVE('', #" + String(b + 26) + ", #" + String(b + 27) + ", #" + String(b + 46) + ", .T.);\n"
    s += "#" + String(b + 67) + " = EDGE_CURVE('', #" + String(b + 27) + ", #" + String(b + 24) + ", #" + String(b + 47) + ", .T.);\n"
    s += "#" + String(b + 68) + " = EDGE_CURVE('', #" + String(b + 20) + ", #" + String(b + 24) + ", #" + String(b + 48) + ", .T.);\n"
    s += "#" + String(b + 69) + " = EDGE_CURVE('', #" + String(b + 21) + ", #" + String(b + 25) + ", #" + String(b + 49) + ", .T.);\n"
    s += "#" + String(b + 70) + " = EDGE_CURVE('', #" + String(b + 22) + ", #" + String(b + 26) + ", #" + String(b + 50) + ", .T.);\n"
    s += "#" + String(b + 71) + " = EDGE_CURVE('', #" + String(b + 23) + ", #" + String(b + 27) + ", #" + String(b + 51) + ", .T.);\n"
    # 6 Planes (outward normals): b+80..b+91
    s += "#" + String(b + 80) + " = AXIS2_PLACEMENT_3D('', #" + String(b + 10) + ", #" + String(b + 5) + ", #" + String(b + 1) + ");\n"
    s += "#" + String(b + 81) + " = PLANE('', #" + String(b + 80) + ");\n"
    s += "#" + String(b + 82) + " = AXIS2_PLACEMENT_3D('', #" + String(b + 14) + ", #" + String(b + 2) + ", #" + String(b + 0) + ");\n"
    s += "#" + String(b + 83) + " = PLANE('', #" + String(b + 82) + ");\n"
    s += "#" + String(b + 84) + " = AXIS2_PLACEMENT_3D('', #" + String(b + 10) + ", #" + String(b + 4) + ", #" + String(b + 0) + ");\n"
    s += "#" + String(b + 85) + " = PLANE('', #" + String(b + 84) + ");\n"
    s += "#" + String(b + 86) + " = AXIS2_PLACEMENT_3D('', #" + String(b + 11) + ", #" + String(b + 0) + ", #" + String(b + 1) + ");\n"
    s += "#" + String(b + 87) + " = PLANE('', #" + String(b + 86) + ");\n"
    s += "#" + String(b + 88) + " = AXIS2_PLACEMENT_3D('', #" + String(b + 13) + ", #" + String(b + 1) + ", #" + String(b + 2) + ");\n"
    s += "#" + String(b + 89) + " = PLANE('', #" + String(b + 88) + ");\n"
    s += "#" + String(b + 90) + " = AXIS2_PLACEMENT_3D('', #" + String(b + 10) + ", #" + String(b + 3) + ", #" + String(b + 2) + ");\n"
    s += "#" + String(b + 91) + " = PLANE('', #" + String(b + 90) + ");\n"
    # 6 Faces (7 entities each: 4 OE + LOOP + BOUND + FACE) at b+100 + f*7
    # Face 0: Bottom (-Z): 63F, 62F, 61F, 60F
    s += "#" + String(b + 100) + " = ORIENTED_EDGE('', *, *, #" + String(b + 63) + ", .F.);\n"
    s += "#" + String(b + 101) + " = ORIENTED_EDGE('', *, *, #" + String(b + 62) + ", .F.);\n"
    s += "#" + String(b + 102) + " = ORIENTED_EDGE('', *, *, #" + String(b + 61) + ", .F.);\n"
    s += "#" + String(b + 103) + " = ORIENTED_EDGE('', *, *, #" + String(b + 60) + ", .F.);\n"
    s += "#" + String(b + 104) + " = EDGE_LOOP('', (#" + String(b + 100) + ", #" + String(b + 101) + ", #" + String(b + 102) + ", #" + String(b + 103) + "));\n"
    s += "#" + String(b + 105) + " = FACE_OUTER_BOUND('', #" + String(b + 104) + ", .T.);\n"
    s += "#" + String(b + 106) + " = ADVANCED_FACE('" + name + "_Bot', (#" + String(b + 105) + "), #" + String(b + 81) + ", .T.);\n"
    # Face 1: Top (+Z): 64T, 65T, 66T, 67T
    s += "#" + String(b + 107) + " = ORIENTED_EDGE('', *, *, #" + String(b + 64) + ", .T.);\n"
    s += "#" + String(b + 108) + " = ORIENTED_EDGE('', *, *, #" + String(b + 65) + ", .T.);\n"
    s += "#" + String(b + 109) + " = ORIENTED_EDGE('', *, *, #" + String(b + 66) + ", .T.);\n"
    s += "#" + String(b + 110) + " = ORIENTED_EDGE('', *, *, #" + String(b + 67) + ", .T.);\n"
    s += "#" + String(b + 111) + " = EDGE_LOOP('', (#" + String(b + 107) + ", #" + String(b + 108) + ", #" + String(b + 109) + ", #" + String(b + 110) + "));\n"
    s += "#" + String(b + 112) + " = FACE_OUTER_BOUND('', #" + String(b + 111) + ", .T.);\n"
    s += "#" + String(b + 113) + " = ADVANCED_FACE('" + name + "_Top', (#" + String(b + 112) + "), #" + String(b + 83) + ", .T.);\n"
    # Face 2: Front (-Y): 60T, 69T, 64F, 68F
    s += "#" + String(b + 114) + " = ORIENTED_EDGE('', *, *, #" + String(b + 60) + ", .T.);\n"
    s += "#" + String(b + 115) + " = ORIENTED_EDGE('', *, *, #" + String(b + 69) + ", .T.);\n"
    s += "#" + String(b + 116) + " = ORIENTED_EDGE('', *, *, #" + String(b + 64) + ", .F.);\n"
    s += "#" + String(b + 117) + " = ORIENTED_EDGE('', *, *, #" + String(b + 68) + ", .F.);\n"
    s += "#" + String(b + 118) + " = EDGE_LOOP('', (#" + String(b + 114) + ", #" + String(b + 115) + ", #" + String(b + 116) + ", #" + String(b + 117) + "));\n"
    s += "#" + String(b + 119) + " = FACE_OUTER_BOUND('', #" + String(b + 118) + ", .T.);\n"
    s += "#" + String(b + 120) + " = ADVANCED_FACE('" + name + "_Front', (#" + String(b + 119) + "), #" + String(b + 85) + ", .T.);\n"
    # Face 3: Right (+X): 61T, 70T, 65F, 69F
    s += "#" + String(b + 121) + " = ORIENTED_EDGE('', *, *, #" + String(b + 61) + ", .T.);\n"
    s += "#" + String(b + 122) + " = ORIENTED_EDGE('', *, *, #" + String(b + 70) + ", .T.);\n"
    s += "#" + String(b + 123) + " = ORIENTED_EDGE('', *, *, #" + String(b + 65) + ", .F.);\n"
    s += "#" + String(b + 124) + " = ORIENTED_EDGE('', *, *, #" + String(b + 69) + ", .F.);\n"
    s += "#" + String(b + 125) + " = EDGE_LOOP('', (#" + String(b + 121) + ", #" + String(b + 122) + ", #" + String(b + 123) + ", #" + String(b + 124) + "));\n"
    s += "#" + String(b + 126) + " = FACE_OUTER_BOUND('', #" + String(b + 125) + ", .T.);\n"
    s += "#" + String(b + 127) + " = ADVANCED_FACE('" + name + "_Right', (#" + String(b + 126) + "), #" + String(b + 87) + ", .T.);\n"
    # Face 4: Back (+Y): 62T, 71T, 66F, 70F
    s += "#" + String(b + 128) + " = ORIENTED_EDGE('', *, *, #" + String(b + 62) + ", .T.);\n"
    s += "#" + String(b + 129) + " = ORIENTED_EDGE('', *, *, #" + String(b + 71) + ", .T.);\n"
    s += "#" + String(b + 130) + " = ORIENTED_EDGE('', *, *, #" + String(b + 66) + ", .F.);\n"
    s += "#" + String(b + 131) + " = ORIENTED_EDGE('', *, *, #" + String(b + 70) + ", .F.);\n"
    s += "#" + String(b + 132) + " = EDGE_LOOP('', (#" + String(b + 128) + ", #" + String(b + 129) + ", #" + String(b + 130) + ", #" + String(b + 131) + "));\n"
    s += "#" + String(b + 133) + " = FACE_OUTER_BOUND('', #" + String(b + 132) + ", .T.);\n"
    s += "#" + String(b + 134) + " = ADVANCED_FACE('" + name + "_Back', (#" + String(b + 133) + "), #" + String(b + 89) + ", .T.);\n"
    # Face 5: Left (-X): 63T, 68T, 67F, 71F
    s += "#" + String(b + 135) + " = ORIENTED_EDGE('', *, *, #" + String(b + 63) + ", .T.);\n"
    s += "#" + String(b + 136) + " = ORIENTED_EDGE('', *, *, #" + String(b + 68) + ", .T.);\n"
    s += "#" + String(b + 137) + " = ORIENTED_EDGE('', *, *, #" + String(b + 67) + ", .F.);\n"
    s += "#" + String(b + 138) + " = ORIENTED_EDGE('', *, *, #" + String(b + 71) + ", .F.);\n"
    s += "#" + String(b + 139) + " = EDGE_LOOP('', (#" + String(b + 135) + ", #" + String(b + 136) + ", #" + String(b + 137) + ", #" + String(b + 138) + "));\n"
    s += "#" + String(b + 140) + " = FACE_OUTER_BOUND('', #" + String(b + 139) + ", .T.);\n"
    s += "#" + String(b + 141) + " = ADVANCED_FACE('" + name + "_Left', (#" + String(b + 140) + "), #" + String(b + 91) + ", .T.);\n"
    # Closed shell: b+142
    var sh_id = b + 142
    s += (
        "#" + String(sh_id) + " = CLOSED_SHELL('" + name + "_Shell', ("
        + "#" + String(b + 106) + ", #" + String(b + 113) + ", #" + String(b + 120) + ", "
        + "#" + String(b + 127) + ", #" + String(b + 134) + ", #" + String(b + 141)
        + "));\n"
    )
    return (s^, sh_id)


def test_step_assembly_hole_order_multilevel_voids() raises:
    # ------------------------------------------------------------------
    # 8a. FACE_BOUND hole listed BEFORE FACE_OUTER_BOUND on top & bottom
    #     Outer plate: [0, 100] x [0, 100] x [0, 20] mm (V = 2.0e-4 m^3)
    #     Inner hole:  [30, 70] x [30, 70] x [0, 20] mm (V = 3.2e-5 m^3)
    #     Expected exact holed volume = 1.68e-4 m^3
    # ------------------------------------------------------------------
    var hole_step = String(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('Holed Plate FACE_BOUND-first Test'),'2;1');\n"
        "FILE_NAME('hole_order.step','2026-12-24T07:00:00',('Flint'),('Flint'),'','','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        "#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#2 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#3 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1, #2))\n"
        "       REPRESENTATION_CONTEXT('3D', '') );\n"
        "#10 = DIRECTION('', (1., 0., 0.));\n"
        "#11 = DIRECTION('', (0., 1., 0.));\n"
        "#12 = DIRECTION('', (0., 0., 1.));\n"
        "#13 = DIRECTION('', (-1., 0., 0.));\n"
        "#14 = DIRECTION('', (0., -1., 0.));\n"
        "#15 = DIRECTION('', (0., 0., -1.));\n"
        "/* Outer corners 0..7 ([0,100]^2 x [0,20] mm) */\n"
        "#20 = CARTESIAN_POINT('', (0., 0., 0.)); #21 = CARTESIAN_POINT('', (100., 0., 0.));\n"
        "#22 = CARTESIAN_POINT('', (100., 100., 0.)); #23 = CARTESIAN_POINT('', (0., 100., 0.));\n"
        "#24 = CARTESIAN_POINT('', (0., 0., 20.)); #25 = CARTESIAN_POINT('', (100., 0., 20.));\n"
        "#26 = CARTESIAN_POINT('', (100., 100., 20.)); #27 = CARTESIAN_POINT('', (0., 100., 20.));\n"
        "#30 = VERTEX_POINT('', #20); #31 = VERTEX_POINT('', #21);\n"
        "#32 = VERTEX_POINT('', #22); #33 = VERTEX_POINT('', #23);\n"
        "#34 = VERTEX_POINT('', #24); #35 = VERTEX_POINT('', #25);\n"
        "#36 = VERTEX_POINT('', #26); #37 = VERTEX_POINT('', #27);\n"
        "/* Inner hole corners 0..7 ([30,70]^2 x [0,20] mm) */\n"
        "#40 = CARTESIAN_POINT('', (30., 30., 0.)); #41 = CARTESIAN_POINT('', (70., 30., 0.));\n"
        "#42 = CARTESIAN_POINT('', (70., 70., 0.)); #43 = CARTESIAN_POINT('', (30., 70., 0.));\n"
        "#44 = CARTESIAN_POINT('', (30., 30., 20.)); #45 = CARTESIAN_POINT('', (70., 30., 20.));\n"
        "#46 = CARTESIAN_POINT('', (70., 70., 20.)); #47 = CARTESIAN_POINT('', (30., 70., 20.));\n"
        "#50 = VERTEX_POINT('', #40); #51 = VERTEX_POINT('', #41);\n"
        "#52 = VERTEX_POINT('', #42); #53 = VERTEX_POINT('', #43);\n"
        "#54 = VERTEX_POINT('', #44); #55 = VERTEX_POINT('', #45);\n"
        "#56 = VERTEX_POINT('', #46); #57 = VERTEX_POINT('', #47);\n"
        "#60 = VECTOR('', #10, 100.); #61 = VECTOR('', #11, 100.);\n"
        "#62 = VECTOR('', #13, 100.); #63 = VECTOR('', #14, 100.);\n"
        "#64 = VECTOR('', #12, 20.);\n"
        "#65 = VECTOR('', #10, 40.); #66 = VECTOR('', #11, 40.);\n"
        "#67 = VECTOR('', #13, 40.); #68 = VECTOR('', #14, 40.);\n"
        "/* Outer 12 edges #100..#111 */\n"
        "#70 = LINE('', #20, #60); #71 = LINE('', #21, #61); #72 = LINE('', #22, #62); #73 = LINE('', #23, #63);\n"
        "#74 = LINE('', #24, #60); #75 = LINE('', #25, #61); #76 = LINE('', #26, #62); #77 = LINE('', #27, #63);\n"
        "#78 = LINE('', #20, #64); #79 = LINE('', #21, #64); #80 = LINE('', #22, #64); #81 = LINE('', #23, #64);\n"
        "#100 = EDGE_CURVE('', #30, #31, #70, .T.); #101 = EDGE_CURVE('', #31, #32, #71, .T.);\n"
        "#102 = EDGE_CURVE('', #32, #33, #72, .T.); #103 = EDGE_CURVE('', #33, #30, #73, .T.);\n"
        "#104 = EDGE_CURVE('', #34, #35, #74, .T.); #105 = EDGE_CURVE('', #35, #36, #75, .T.);\n"
        "#106 = EDGE_CURVE('', #36, #37, #76, .T.); #107 = EDGE_CURVE('', #37, #34, #77, .T.);\n"
        "#108 = EDGE_CURVE('', #30, #34, #78, .T.); #109 = EDGE_CURVE('', #31, #35, #79, .T.);\n"
        "#110 = EDGE_CURVE('', #32, #36, #80, .T.); #111 = EDGE_CURVE('', #33, #37, #81, .T.);\n"
        "/* Inner hole 12 edges #120..#131 */\n"
        "#82 = LINE('', #40, #65); #83 = LINE('', #41, #66); #84 = LINE('', #42, #67); #85 = LINE('', #43, #68);\n"
        "#86 = LINE('', #44, #65); #87 = LINE('', #45, #66); #88 = LINE('', #46, #67); #89 = LINE('', #47, #68);\n"
        "#90 = LINE('', #40, #64); #91 = LINE('', #41, #64); #92 = LINE('', #42, #64); #93 = LINE('', #43, #64);\n"
        "#120 = EDGE_CURVE('', #50, #51, #82, .T.); #121 = EDGE_CURVE('', #51, #52, #83, .T.);\n"
        "#122 = EDGE_CURVE('', #52, #53, #84, .T.); #123 = EDGE_CURVE('', #53, #50, #85, .T.);\n"
        "#124 = EDGE_CURVE('', #54, #55, #86, .T.); #125 = EDGE_CURVE('', #55, #56, #87, .T.);\n"
        "#126 = EDGE_CURVE('', #56, #57, #88, .T.); #127 = EDGE_CURVE('', #57, #54, #89, .T.);\n"
        "#128 = EDGE_CURVE('', #50, #54, #90, .T.); #129 = EDGE_CURVE('', #51, #55, #91, .T.);\n"
        "#130 = EDGE_CURVE('', #52, #56, #92, .T.); #131 = EDGE_CURVE('', #53, #57, #93, .T.);\n"
        "/* Planes */\n"
        "#140 = AXIS2_PLACEMENT_3D('', #20, #15, #11); #141 = PLANE('', #140);\n"
        "#142 = AXIS2_PLACEMENT_3D('', #24, #12, #10); #143 = PLANE('', #142);\n"
        "#144 = AXIS2_PLACEMENT_3D('', #20, #14, #10); #145 = PLANE('', #144);\n"
        "#146 = AXIS2_PLACEMENT_3D('', #21, #10, #11); #147 = PLANE('', #146);\n"
        "#148 = AXIS2_PLACEMENT_3D('', #23, #11, #12); #149 = PLANE('', #148);\n"
        "#150 = AXIS2_PLACEMENT_3D('', #20, #13, #12); #151 = PLANE('', #150);\n"
        "#152 = AXIS2_PLACEMENT_3D('', #40, #11, #10); #153 = PLANE('', #152);\n"
        "#154 = AXIS2_PLACEMENT_3D('', #41, #13, #11); #155 = PLANE('', #154);\n"
        "#156 = AXIS2_PLACEMENT_3D('', #43, #14, #12); #157 = PLANE('', #156);\n"
        "#158 = AXIS2_PLACEMENT_3D('', #40, #10, #12); #159 = PLANE('', #158);\n"
        "/* Bottom face (-Z): FACE_BOUND hole (#205) listed BEFORE FACE_OUTER_BOUND (#210)! */\n"
        "#200 = ORIENTED_EDGE('', *, *, #120, .T.); #201 = ORIENTED_EDGE('', *, *, #121, .T.);\n"
        "#202 = ORIENTED_EDGE('', *, *, #122, .T.); #203 = ORIENTED_EDGE('', *, *, #123, .T.);\n"
        "#204 = EDGE_LOOP('', (#200, #201, #202, #203)); #205 = FACE_BOUND('BotHole', #204, .T.);\n"
        "#206 = ORIENTED_EDGE('', *, *, #103, .F.); #207 = ORIENTED_EDGE('', *, *, #102, .F.);\n"
        "#208 = ORIENTED_EDGE('', *, *, #101, .F.); #209 = ORIENTED_EDGE('', *, *, #100, .F.);\n"
        "#210 = EDGE_LOOP('', (#206, #207, #208, #209)); #211 = FACE_OUTER_BOUND('BotOuter', #210, .T.);\n"
        "#212 = ADVANCED_FACE('HoledBot', (#205, #211), #141, .T.);\n"
        "/* Top face (+Z): FACE_BOUND hole (#225) listed BEFORE FACE_OUTER_BOUND (#231)! */\n"
        "#220 = ORIENTED_EDGE('', *, *, #127, .F.); #221 = ORIENTED_EDGE('', *, *, #126, .F.);\n"
        "#222 = ORIENTED_EDGE('', *, *, #125, .F.); #223 = ORIENTED_EDGE('', *, *, #124, .F.);\n"
        "#224 = EDGE_LOOP('', (#220, #221, #222, #223)); #225 = FACE_BOUND('TopHole', #224, .T.);\n"
        "#226 = ORIENTED_EDGE('', *, *, #104, .T.); #227 = ORIENTED_EDGE('', *, *, #105, .T.);\n"
        "#228 = ORIENTED_EDGE('', *, *, #106, .T.); #229 = ORIENTED_EDGE('', *, *, #107, .T.);\n"
        "#230 = EDGE_LOOP('', (#226, #227, #228, #229)); #231 = FACE_OUTER_BOUND('TopOuter', #230, .T.);\n"
        "#232 = ADVANCED_FACE('HoledTop', (#225, #231), #143, .T.);\n"
        "/* 4 Outer Side Faces */\n"
        "#240 = ORIENTED_EDGE('', *, *, #100, .T.); #241 = ORIENTED_EDGE('', *, *, #109, .T.);\n"
        "#242 = ORIENTED_EDGE('', *, *, #104, .F.); #243 = ORIENTED_EDGE('', *, *, #108, .F.);\n"
        "#244 = EDGE_LOOP('', (#240, #241, #242, #243)); #245 = FACE_OUTER_BOUND('', #244, .T.);\n"
        "#246 = ADVANCED_FACE('OutFront', (#245), #145, .T.);\n"
        "#250 = ORIENTED_EDGE('', *, *, #101, .T.); #251 = ORIENTED_EDGE('', *, *, #110, .T.);\n"
        "#252 = ORIENTED_EDGE('', *, *, #105, .F.); #253 = ORIENTED_EDGE('', *, *, #109, .F.);\n"
        "#254 = EDGE_LOOP('', (#250, #251, #252, #253)); #255 = FACE_OUTER_BOUND('', #254, .T.);\n"
        "#256 = ADVANCED_FACE('OutRight', (#255), #147, .T.);\n"
        "#260 = ORIENTED_EDGE('', *, *, #102, .T.); #261 = ORIENTED_EDGE('', *, *, #111, .T.);\n"
        "#262 = ORIENTED_EDGE('', *, *, #106, .F.); #263 = ORIENTED_EDGE('', *, *, #110, .F.);\n"
        "#264 = EDGE_LOOP('', (#260, #261, #262, #263)); #265 = FACE_OUTER_BOUND('', #264, .T.);\n"
        "#266 = ADVANCED_FACE('OutBack', (#265), #149, .T.);\n"
        "#270 = ORIENTED_EDGE('', *, *, #103, .T.); #271 = ORIENTED_EDGE('', *, *, #108, .T.);\n"
        "#272 = ORIENTED_EDGE('', *, *, #107, .F.); #273 = ORIENTED_EDGE('', *, *, #111, .F.);\n"
        "#274 = EDGE_LOOP('', (#270, #271, #272, #273)); #275 = FACE_OUTER_BOUND('', #274, .T.);\n"
        "#276 = ADVANCED_FACE('OutLeft', (#275), #151, .T.);\n"
        "/* 4 Inner Hole Wall Faces (normals pointing inward into hole) */\n"
        "#280 = ORIENTED_EDGE('', *, *, #120, .F.); #281 = ORIENTED_EDGE('', *, *, #128, .T.);\n"
        "#282 = ORIENTED_EDGE('', *, *, #124, .T.); #283 = ORIENTED_EDGE('', *, *, #129, .F.);\n"
        "#284 = EDGE_LOOP('', (#280, #281, #282, #283)); #285 = FACE_OUTER_BOUND('', #284, .T.);\n"
        "#286 = ADVANCED_FACE('HoleFront', (#285), #153, .T.);\n"
        "#290 = ORIENTED_EDGE('', *, *, #121, .F.); #291 = ORIENTED_EDGE('', *, *, #129, .T.);\n"
        "#292 = ORIENTED_EDGE('', *, *, #125, .T.); #293 = ORIENTED_EDGE('', *, *, #130, .F.);\n"
        "#294 = EDGE_LOOP('', (#290, #291, #292, #293)); #295 = FACE_OUTER_BOUND('', #294, .T.);\n"
        "#296 = ADVANCED_FACE('HoleRight', (#295), #155, .T.);\n"
        "#300 = ORIENTED_EDGE('', *, *, #122, .F.); #301 = ORIENTED_EDGE('', *, *, #130, .T.);\n"
        "#302 = ORIENTED_EDGE('', *, *, #126, .T.); #303 = ORIENTED_EDGE('', *, *, #131, .F.);\n"
        "#304 = EDGE_LOOP('', (#300, #301, #302, #303)); #305 = FACE_OUTER_BOUND('', #304, .T.);\n"
        "#306 = ADVANCED_FACE('HoleBack', (#305), #157, .T.);\n"
        "#310 = ORIENTED_EDGE('', *, *, #123, .F.); #311 = ORIENTED_EDGE('', *, *, #131, .T.);\n"
        "#312 = ORIENTED_EDGE('', *, *, #127, .T.); #313 = ORIENTED_EDGE('', *, *, #128, .F.);\n"
        "#314 = EDGE_LOOP('', (#310, #311, #312, #313)); #315 = FACE_OUTER_BOUND('', #314, .T.);\n"
        "#316 = ADVANCED_FACE('HoleLeft', (#315), #159, .T.);\n"
        "#320 = CLOSED_SHELL('HoledPlateShell', (#212, #232, #246, #256, #266, #276, #286, #296, #306, #316));\n"
        "#321 = MANIFOLD_SOLID_BREP('HoledPlate', #320);\n"
        "#322 = ADVANCED_BREP_SHAPE_REPRESENTATION('HoledPlateRep', (#321), #3);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var hole_assy = import_commercial_step_assembly_v6(hole_step)
    assert_equal(len(hole_assy.bodies), 1)
    var hbody = hole_assy.bodies[0].copy()
    assert_true(hbody.is_watertight)
    assert_equal(hbody.open_edges, 0)
    assert_equal(hbody.non_manifold_edges, 0)
    var holed_faces = 0
    for fi in range(len(hbody.solid.faces)):
        if len(hbody.solid.faces[fi].inner_loops) >= 1:
            holed_faces += 1
    assert_true(holed_faces >= 2)
    var exp_holed_vol = 0.1 * 0.1 * 0.02 - 0.04 * 0.04 * 0.02  # 1.68e-4 m^3
    _assert_near(hbody.volume, exp_holed_vol, 1.0e-7)

    # ------------------------------------------------------------------
    # 8b. 2-Level Nested NAUO Sub-Assembly (Root -> SubAsm -> Pin)
    #     + Placement-only SHAPE_REPRESENTATION priority guard
    #     + Reversed (parent_rep, child_rep) RRWT direction verification
    # ------------------------------------------------------------------
    var pin_box = _emit_step_box_shell(500, "PinBox", 0.0, 0.0, 0.0, 1.0, 2.0, 0.5)
    var ml_step = String(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('2-Level Nested NAUO Sub-Assembly'),'2;1');\n"
        "FILE_NAME('multilevel_nauo.step','2026-12-24T07:00:00',('Flint'),('Flint'),'','','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        "#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($, .METRE.) );\n"
        "#2 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#3 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1, #2))\n"
        "       REPRESENTATION_CONTEXT('3D', '') );\n"
        "#10 = APPLICATION_CONTEXT('automotive design');\n"
        "#11 = PRODUCT_CONTEXT('', #10, 'mechanical');\n"
        "#12 = PRODUCT_DEFINITION_CONTEXT('part definition', #10, 'design');\n"
        "/* Root (#22), SubAsm (#32), Pin (#42) */\n"
        "#20 = PRODUCT('R', 'Root', '', (#11)); #21 = PRODUCT_DEFINITION_FORMATION('1', '', #20);\n"
        "#22 = PRODUCT_DEFINITION('d', '', #21, #12); #23 = PRODUCT_DEFINITION_SHAPE('', '', #22);\n"
        "#30 = PRODUCT('S', 'SubAsm', '', (#11)); #31 = PRODUCT_DEFINITION_FORMATION('1', '', #30);\n"
        "#32 = PRODUCT_DEFINITION('d', '', #31, #12); #33 = PRODUCT_DEFINITION_SHAPE('', '', #32);\n"
        "#40 = PRODUCT('P', 'Pin', '', (#11)); #41 = PRODUCT_DEFINITION_FORMATION('1', '', #40);\n"
        "#42 = PRODUCT_DEFINITION('d', '', #41, #12); #43 = PRODUCT_DEFINITION_SHAPE('', '', #42);\n"
        "/* Frames */\n"
        "#100 = CARTESIAN_POINT('O', (0., 0., 0.));\n"
        "#101 = DIRECTION('X', (1., 0., 0.)); #102 = DIRECTION('Y', (0., 1., 0.));\n"
        "#103 = DIRECTION('Z', (0., 0., 1.)); #104 = DIRECTION('NegY', (0., -1., 0.));\n"
        "#105 = AXIS2_PLACEMENT_3D('IdentityAx', #100, #103, #101);\n"
        "/* T_root_sub: rot +90 deg Z (x'=Y, z'=Z) + translate (10, 20, 3) */\n"
        "#106 = CARTESIAN_POINT('SubOrig', (10., 20., 3.));\n"
        "#107 = AXIS2_PLACEMENT_3D('SubInRoot', #106, #103, #102);\n"
        "/* T_sub_pin: rot +90 deg X (x'=X, z'=-Y, y'=Z) + translate (4, 5, 6) */\n"
        "#108 = CARTESIAN_POINT('PinOrig', (4., 5., 6.));\n"
        "#109 = AXIS2_PLACEMENT_3D('PinInSub', #108, #104, #101);\n"
    )
    ml_step += pin_box[0]
    ml_step += (
        "#700 = MANIFOLD_SOLID_BREP('PinSolid', #" + String(pin_box[1]) + ");\n"
        "#701 = ADVANCED_BREP_SHAPE_REPRESENTATION('Pin_BRep', (#700, #105), #3);\n"
        "#702 = SHAPE_DEFINITION_REPRESENTATION(#43, #701);\n"
        "/* Placement-only SHAPE_REPRESENTATION declared AFTER Pin_BRep: MUST NOT overwrite pd_to_rep! */\n"
        "#703 = SHAPE_REPRESENTATION('Pin_EmptyPlacement', (#105), #3);\n"
        "#704 = SHAPE_DEFINITION_REPRESENTATION(#43, #703);\n"
        "#710 = SHAPE_REPRESENTATION('SubAsm_Rep', (#105, #109), #3);\n"
        "#711 = SHAPE_DEFINITION_REPRESENTATION(#33, #710);\n"
        "#720 = SHAPE_REPRESENTATION('Root_Rep', (#105, #107), #3);\n"
        "#721 = SHAPE_DEFINITION_REPRESENTATION(#23, #720);\n"
        "/* Level 1: Root (#22) -> SubAsm (#32) with standard (child_rep, parent_rep) RR */\n"
        "#800 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('1', 'SubAsm-1', '', #22, #32, $);\n"
        "#801 = PRODUCT_DEFINITION_SHAPE('', '', #800);\n"
        "#802 = ITEM_DEFINED_TRANSFORMATION('', '', #105, #107);\n"
        "#803 = ( REPRESENTATION_RELATIONSHIP('', '', #710, #720)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#802)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#804 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#803, #801);\n"
        "/* Level 2: SubAsm (#32) -> Pin (#42) with REVERSED (parent_rep=#710, child_rep=#701) RR! */\n"
        "#810 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('2', 'Pin-1', '', #32, #42, $);\n"
        "#811 = PRODUCT_DEFINITION_SHAPE('', '', #810);\n"
        "#812 = ITEM_DEFINED_TRANSFORMATION('', '', #109, #105);\n"
        "#813 = ( REPRESENTATION_RELATIONSHIP('', '', #710, #701)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#812)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#814 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#813, #811);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var ml_assy = import_commercial_step_assembly_v6(ml_step)
    assert_equal(ml_assy.nauo_links, 2)
    assert_equal(len(ml_assy.bodies), 1)
    var pin_body = ml_assy.bodies[0].copy()
    assert_equal(pin_body.name, "Pin-1")
    assert_true(pin_body.is_watertight)
    _assert_near(pin_body.volume, 1.0, 1.0e-5)
    # Exact composed T_root_sub * T_sub_pin world AABB: [5.0, 5.5] x [24.0, 25.0] x [9.0, 11.0]
    _assert_near(pin_body.solid.aabb_min.x, 5.0, 1.0e-6)
    _assert_near(pin_body.solid.aabb_max.x, 5.5, 1.0e-6)
    _assert_near(pin_body.solid.aabb_min.y, 24.0, 1.0e-6)
    _assert_near(pin_body.solid.aabb_max.y, 25.0, 1.0e-6)
    _assert_near(pin_body.solid.aabb_min.z, 9.0, 1.0e-6)
    _assert_near(pin_body.solid.aabb_max.z, 11.0, 1.0e-6)

    # ------------------------------------------------------------------
    # 8c. BREP_WITH_VOIDS outer box [0,2]^3 (V=8) + inner void [0.5,1.5]^3 (V=1)
    #     Expected: 12 faces, watertight, exact net volume = 7.0 m^3
    # ------------------------------------------------------------------
    var outer_box = _emit_step_box_shell(100, "OuterCube", 0.0, 0.0, 0.0, 2.0, 2.0, 2.0)
    var void_box = _emit_step_box_shell(300, "VoidCube", 0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
    var void_step = String(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('BREP_WITH_VOIDS Hollow Cube'),'2;1');\n"
        "FILE_NAME('void_cube.step','2026-12-24T07:00:00',('Flint'),('Flint'),'','','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        "#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($, .METRE.) );\n"
        "#2 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#3 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1, #2))\n"
        "       REPRESENTATION_CONTEXT('3D', '') );\n"
    )
    void_step += outer_box[0]
    void_step += void_box[0]
    void_step += (
        "#600 = ORIENTED_CLOSED_SHELL('InnerVoid', *, #" + String(void_box[1]) + ", .F.);\n"
        "#601 = BREP_WITH_VOIDS('HollowCube', #" + String(outer_box[1]) + ", (#600));\n"
        "#602 = ADVANCED_BREP_SHAPE_REPRESENTATION('VoidCubeRep', (#601), #3);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var void_assy = import_commercial_step_assembly_v6(void_step)
    assert_equal(len(void_assy.bodies), 1)
    var vbody = void_assy.bodies[0].copy()
    assert_equal(len(vbody.solid.faces), 12)  # 6 outer + 6 internal void faces
    assert_true(vbody.is_watertight)
    assert_equal(vbody.open_edges, 0)
    assert_equal(vbody.non_manifold_edges, 0)
    _assert_near(vbody.volume, 8.0 - 1.0, 1.0e-5)

    print(
        "[PASS] Test 8: STEP Hole-Order + Multi-Level NAUO + BREP_WITH_VOIDS"
        + " (holed_faces=" + String(holed_faces)
        + ", hole_vol=" + String(hbody.volume)
        + "; ml_min=(" + String(pin_body.solid.aabb_min.x) + "," + String(pin_body.solid.aabb_min.y) + "," + String(pin_body.solid.aabb_min.z) + ")"
        + "; void_faces=" + String(len(vbody.solid.faces))
        + ", net_vol=" + String(vbody.volume)
        + ")"
    )


# ============================================================================
# Test 9: Curved HLR Thin-Wall Occlusion (0.005 wall / 1.0 span) &
#         Zero Grazing Silhouette Self-Occlusion
# ============================================================================


def test_curved_hlr_thin_wall_and_self_occlusion() raises:
    # (a) Blind cylindrical cavity behind an EXACT 0.005 front wall on a 1.0x1.0 block:
    #     Box [-0.5, 0.5]^2 x [0.0, 0.5] minus cylinder R=0.35 reaching z = 0.495 (wall = 0.005)
    var block = make_trimmed_box(Vec3d(-0.5, -0.5, 0.0), Vec3d(0.5, 0.5, 0.5))
    var cavity = make_trimmed_cylinder(Vec3d(0.0, 0.0, -0.05), Vec3d(0.0, 0.0, 1.0), 0.35, 0.545)
    var thin_block = brep_boolean_curved(block, cavity, BOOL_SUBTRACT)[0].copy()

    # View from +Z directly through the 0.005 front wall: EVERY circular cavity rim edge behind
    # the 0.005 wall must be 100% HLR_HIDDEN (zero thin-wall bleed!)
    var hlr_tw = compute_curved_hlr_v6(
        thin_block, Vec3(0.0, 0.0, 1.0), "THIN WALL 0.005 BLIND BORE", Vec3(0.0, 1.0, 0.0)
    )
    assert_true(hlr_tw.hlr.visible_edges > 0)
    assert_true(hlr_tw.hlr.hidden_edges > 0)
    var back_hidden = 0
    var back_bleed = 0
    for i in range(len(hlr_tw.hlr.segments)):
        var seg = hlr_tw.hlr.segments[i]
        var um = 0.5 * (seg.u0 + seg.u1)
        var vm = 0.5 * (seg.v0 + seg.v1)
        var zm = 0.5 * (seg.z0 + seg.z1)
        # Front face sits at z_fwd = -0.500; cavity rim sits at z_fwd = -0.495 (only 0.005 deeper!)
        if abs(um) < 0.48 and abs(vm) < 0.48 and zm > -0.499:
            if seg.visibility == HLR_HIDDEN:
                back_hidden += 1
            else:
                back_bleed += 1
    assert_true(back_hidden > 0)
    assert_equal(back_bleed, 0)

    # (b) Thin-walled curved hollow cylinder (R_out = 0.5, R_in = 0.495, wall = 0.005, H = 1.0)
    #     Viewed from +X with custom up_dir = +Z:
    #       - Outer curved silhouettes (|u| = 0.5) MUST be 100% HLR_VISIBLE (zero grazing self-occlusion!)
    #       - Inner curved silhouettes (|u| = 0.495) behind the 0.005 wall MUST be 100% HLR_HIDDEN!
    var cyl_out = make_trimmed_cylinder(Vec3d(0.0, 0.0, -0.5), Vec3d(0.0, 0.0, 1.0), 0.5, 1.0)
    var cyl_in = make_trimmed_cylinder(Vec3d(0.0, 0.0, -0.6), Vec3d(0.0, 0.0, 1.0), 0.495, 1.2)
    var pipe = brep_boolean_curved(cyl_out, cyl_in, BOOL_SUBTRACT)[0].copy()

    var hlr_pipe = compute_curved_hlr_v6(
        pipe, Vec3(1.0, 0.0, 0.0), "THIN CURVED PIPE 0.005 WALL", Vec3(0.0, 0.0, 1.0)
    )
    assert_true(hlr_pipe.analytic_silhouette_curves >= 4)
    assert_true(hlr_pipe.hlr.visible_edges > 0)
    assert_true(hlr_pipe.hlr.hidden_edges > 0)

    var outer_sil_vis = 0
    var outer_sil_hid = 0
    var inner_sil_vis = 0
    var inner_sil_hid = 0
    for i in range(len(hlr_pipe.hlr.segments)):
        var seg = hlr_pipe.hlr.segments[i]
        if seg.edge_kind == HLR_EDGE_SILHOUETTE:
            var um = abs(0.5 * (seg.u0 + seg.u1))
            if um > 0.4975:
                if seg.visibility == HLR_VISIBLE:
                    outer_sil_vis += 1
                else:
                    outer_sil_hid += 1
            else:
                if seg.visibility == HLR_VISIBLE:
                    inner_sil_vis += 1
                else:
                    inner_sil_hid += 1
    assert_true(outer_sil_vis >= 2)
    assert_equal(outer_sil_hid, 0)
    assert_true(inner_sil_hid >= 2)
    assert_equal(inner_sil_vis, 0)

    # Also verify angled ISO view with custom up_dir = +Z preserves visible outer silhouettes & hidden inner edges
    var hlr_iso = compute_curved_hlr_v6(
        pipe, Vec3(1.0, 0.7, 0.35), "THIN PIPE ISO", Vec3(0.0, 0.0, 1.0)
    )
    assert_true(hlr_iso.analytic_silhouette_curves >= 4)
    assert_true(hlr_iso.hlr.visible_edges > 0)
    assert_true(hlr_iso.hlr.hidden_edges > 0)

    print(
        "[PASS] Test 9: Curved HLR Thin-Wall & Self-Occlusion"
        + " (0.005-wall back_hid=" + String(back_hidden)
        + ", bleed=" + String(back_bleed)
        + "; pipe outer_sil_vis=" + String(outer_sil_vis)
        + ", outer_sil_hid=" + String(outer_sil_hid)
        + ", inner_sil_hid=" + String(inner_sil_hid)
        + ", inner_sil_vis=" + String(inner_sil_vis)
        + "; iso vis=" + String(hlr_iso.hlr.visible_edges)
        + ", hid=" + String(hlr_iso.hlr.hidden_edges)
        + ")"
    )


# ============================================================================
# Test 10: Exotic STEP Surfaces, MAPPED_ITEM Instancing & Mixed-Unit Sub-Assemblies
# ============================================================================


def test_step_exotic_surfaces_mapped_item_and_mixed_units() raises:
    var pi = 3.14159265358979323846

    # ------------------------------------------------------------------
    # 10a. Exotic Surfaces: SURFACE_OF_REVOLUTION (Cone/Cylinder/Plane/Torus/NURBS),
    #      SURFACE_OF_LINEAR_EXTRUSION (Line->Plane, Circle->Cylinder, B-Spline->NURBS),
    #      and OFFSET_SURFACE (Analytic Plane, Analytic Cylinder, NURBS Surface)
    # ------------------------------------------------------------------
    var exotic_step = String(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('Exotic STEP Surfaces Live TrimmedFace Fixture'),'2;1');\n"
        "FILE_NAME('exotic_surfaces.step','2026-12-24T08:00:00',('Flint'),('Flint'),'','','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        "#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($, .METRE.) );\n"
        "#2 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#3 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1, #2))\n"
        "       REPRESENTATION_CONTEXT('3D', '') );\n"
        "#10 = CARTESIAN_POINT('O', (0., 0., 0.));\n"
        "#11 = DIRECTION('X', (1., 0., 0.));\n"
        "#12 = DIRECTION('Y', (0., 1., 0.));\n"
        "#13 = DIRECTION('Z', (0., 0., 1.));\n"
        "#14 = DIRECTION('NegX', (-1., 0., 0.));\n"
        "#15 = DIRECTION('NegY', (0., -1., 0.));\n"
        "#16 = DIRECTION('NegZ', (0., 0., -1.));\n"
        "#17 = AXIS1_PLACEMENT('ZRevAxis', #10, #13);\n"
        "\n"
        "/* === Body 0: Revolved Conical Frustum (R_bot=0.4, R_top=0.2, H=0.6) === */\n"
        "/* Wall: SURFACE_OF_REVOLUTION(sloped LINE); Bot: SURFACE_OF_REVOLUTION(perp LINE); */\n"
        "/* Top: OFFSET_SURFACE(PLANE at z=0, +0.6) */\n"
        "#100 = CARTESIAN_POINT('FBotC', (0., 0., 0.));\n"
        "#101 = CARTESIAN_POINT('FTopC', (0., 0., 0.6));\n"
        "#102 = CARTESIAN_POINT('FBotSeam', (0.4, 0., 0.));\n"
        "#103 = CARTESIAN_POINT('FTopSeam', (0.2, 0., 0.6));\n"
        "#104 = VERTEX_POINT('FV0', #102);\n"
        "#105 = VERTEX_POINT('FV1', #103);\n"
        "#106 = DIRECTION('SlopedDir', (-0.2, 0., 0.6));\n"
        "#107 = VECTOR('SlopedVec', #106, 0.6324555320336759);\n"
        "#108 = LINE('ConeGenLine', #102, #107);\n"
        "#109 = SURFACE_OF_REVOLUTION('RevConeWall', #108, #17);\n"
        "#110 = VECTOR('RadVec', #11, 0.4);\n"
        "#111 = LINE('RadLine', #100, #110);\n"
        "#112 = SURFACE_OF_REVOLUTION('RevBotPlane', #111, #17);\n"
        "#113 = AXIS2_PLACEMENT_3D('Z0PosAx', #100, #13, #11);\n"
        "#114 = PLANE('BaseZ0Plane', #113);\n"
        "#115 = OFFSET_SURFACE('OffsetTopPlane', #114, 0.6, .F.);\n"
        "#116 = AXIS2_PLACEMENT_3D('FTopAx', #101, #13, #11);\n"
        "#117 = CIRCLE('FBotCirc', #113, 0.4);\n"
        "#118 = CIRCLE('FTopCirc', #116, 0.2);\n"
        "#119 = EDGE_CURVE('FBotEdge', #104, #104, #117, .T.);\n"
        "#120 = EDGE_CURVE('FTopEdge', #105, #105, #118, .T.);\n"
        "#121 = ORIENTED_EDGE('', *, *, #119, .T.);\n"
        "#122 = ORIENTED_EDGE('', *, *, #120, .T.);\n"
        "#123 = ORIENTED_EDGE('', *, *, #119, .F.);\n"
        "#124 = EDGE_LOOP('', (#121)); #125 = FACE_OUTER_BOUND('', #124, .T.);\n"
        "#126 = EDGE_LOOP('', (#122)); #127 = FACE_BOUND('', #126, .T.);\n"
        "#128 = ADVANCED_FACE('FrustumWall', (#125, #127), #109, .T.);\n"
        "#129 = EDGE_LOOP('', (#122)); #130 = FACE_OUTER_BOUND('', #129, .T.);\n"
        "#131 = ADVANCED_FACE('FrustumTop', (#130), #115, .T.);\n"
        "#132 = EDGE_LOOP('', (#123)); #133 = FACE_OUTER_BOUND('', #132, .T.);\n"
        "#134 = ADVANCED_FACE('FrustumBot', (#133), #112, .T.);\n"
        "#135 = CLOSED_SHELL('FrustumShell', (#128, #131, #134));\n"
        "#136 = MANIFOLD_SOLID_BREP('RevolvedFrustum', #135);\n"
        "\n"
        "/* === Body 1: Extruded & Offset Cylinder (R=0.30+0.05=0.35, H=0.5) === */\n"
        "/* Wall: OFFSET_SURFACE(SURFACE_OF_LINEAR_EXTRUSION(CIRCLE R=0.30), +0.05) */\n"
        "/* Top: SURFACE_OF_LINEAR_EXTRUSION(LINE X, VEC Y) -> PLANE at z=0.5 */\n"
        "#200 = CARTESIAN_POINT('CBotC', (2., 0., 0.));\n"
        "#201 = CARTESIAN_POINT('CTopC', (2., 0., 0.5));\n"
        "#202 = CARTESIAN_POINT('CBotSeam', (2.35, 0., 0.));\n"
        "#203 = CARTESIAN_POINT('CTopSeam', (2.35, 0., 0.5));\n"
        "#204 = VERTEX_POINT('CV0', #202);\n"
        "#205 = VERTEX_POINT('CV1', #203);\n"
        "#206 = AXIS2_PLACEMENT_3D('CBotAx', #200, #13, #11);\n"
        "#207 = AXIS2_PLACEMENT_3D('CTopAx', #201, #13, #11);\n"
        "#208 = AXIS2_PLACEMENT_3D('CBotOutAx', #200, #16, #11);\n"
        "#209 = CIRCLE('BaseCirc30', #206, 0.30);\n"
        "#210 = VECTOR('ExtrZ50', #13, 0.5);\n"
        "#211 = SURFACE_OF_LINEAR_EXTRUSION('ExtrCyl30', #209, #210);\n"
        "#212 = OFFSET_SURFACE('OffsetCyl35', #211, 0.05, .F.);\n"
        "#213 = VECTOR('LineX1', #11, 1.0);\n"
        "#214 = LINE('TopLineX', #201, #213);\n"
        "#215 = VECTOR('ExtrY1', #12, 1.0);\n"
        "#216 = SURFACE_OF_LINEAR_EXTRUSION('ExtrTopPlane', #214, #215);\n"
        "#217 = PLANE('CylBotPlane', #208);\n"
        "#218 = CIRCLE('CBotCirc35', #206, 0.35);\n"
        "#219 = CIRCLE('CTopCirc35', #207, 0.35);\n"
        "#220 = EDGE_CURVE('CBotEdge', #204, #204, #218, .T.);\n"
        "#221 = EDGE_CURVE('CTopEdge', #205, #205, #219, .T.);\n"
        "#222 = ORIENTED_EDGE('', *, *, #220, .T.);\n"
        "#223 = ORIENTED_EDGE('', *, *, #221, .T.);\n"
        "#224 = ORIENTED_EDGE('', *, *, #220, .F.);\n"
        "#225 = EDGE_LOOP('', (#222)); #226 = FACE_OUTER_BOUND('', #225, .T.);\n"
        "#227 = EDGE_LOOP('', (#223)); #228 = FACE_BOUND('', #227, .T.);\n"
        "#229 = ADVANCED_FACE('OffsetCylWall', (#226, #228), #212, .T.);\n"
        "#230 = EDGE_LOOP('', (#223)); #231 = FACE_OUTER_BOUND('', #230, .T.);\n"
        "#232 = ADVANCED_FACE('ExtrCylTop', (#231), #216, .T.);\n"
        "#233 = EDGE_LOOP('', (#224)); #234 = FACE_OUTER_BOUND('', #233, .T.);\n"
        "#235 = ADVANCED_FACE('CylBotCap', (#234), #217, .T.);\n"
        "#236 = CLOSED_SHELL('CylShell', (#229, #232, #235));\n"
        "#237 = MANIFOLD_SOLID_BREP('ExtrudedOffsetCylinder', #236);\n"
        "\n"
        "/* === Body 2: Curved B-Spline Linear Extrusion + Offset NURBS Back Face === */\n"
        "/* Base [0,1]x[0,1] with quadratic parabolic front bulge (y_mid=-0.1), H=0.5 */\n"
        "/* Exact volume = (1 + 1/15) * 0.5 = 8/15 = 0.5333333333 m^3 */\n"
        "#300 = CARTESIAN_POINT('', (0., 0., 0.));\n"
        "#301 = CARTESIAN_POINT('', (1., 0., 0.));\n"
        "#302 = CARTESIAN_POINT('', (1., 1., 0.));\n"
        "#303 = CARTESIAN_POINT('', (0., 1., 0.));\n"
        "#304 = CARTESIAN_POINT('', (0., 0., 0.5));\n"
        "#305 = CARTESIAN_POINT('', (1., 0., 0.5));\n"
        "#306 = CARTESIAN_POINT('', (1., 1., 0.5));\n"
        "#307 = CARTESIAN_POINT('', (0., 1., 0.5));\n"
        "#308 = CARTESIAN_POINT('', (0.5, -0.2, 0.));\n"
        "#309 = CARTESIAN_POINT('', (0.5, -0.2, 0.5));\n"
        "#310 = VERTEX_POINT('', #300); #311 = VERTEX_POINT('', #301);\n"
        "#312 = VERTEX_POINT('', #302); #313 = VERTEX_POINT('', #303);\n"
        "#314 = VERTEX_POINT('', #304); #315 = VERTEX_POINT('', #305);\n"
        "#316 = VERTEX_POINT('', #306); #317 = VERTEX_POINT('', #307);\n"
        "#320 = B_SPLINE_CURVE_WITH_KNOTS('FrontBotBSpl', 2, (#300, #308, #301),\n"
        "       .UNSPECIFIED., .F., .F., (3, 3), (0., 1.), .PIECEWISE_BEZIER_KNOTS.);\n"
        "#321 = B_SPLINE_CURVE_WITH_KNOTS('FrontTopBSpl', 2, (#304, #309, #305),\n"
        "       .UNSPECIFIED., .F., .F., (3, 3), (0., 1.), .PIECEWISE_BEZIER_KNOTS.);\n"
        "#322 = SURFACE_OF_LINEAR_EXTRUSION('CurvedFrontSurf', #320, #210);\n"
        "/* Back basis NURBS plane at y=0.8 (u along +Z, v along +X => normal=+Y), offset +0.2 -> y=1.0 */\n"
        "#323 = CARTESIAN_POINT('', (0., 0.8, 0.)); #324 = CARTESIAN_POINT('', (1., 0.8, 0.));\n"
        "#325 = CARTESIAN_POINT('', (0., 0.8, 0.5)); #326 = CARTESIAN_POINT('', (1., 0.8, 0.5));\n"
        "#327 = B_SPLINE_SURFACE_WITH_KNOTS('BackBasisNurbs', 1, 1,\n"
        "       ((#323, #324), (#325, #326)), .PLANE_SURF., .F., .F., .F.,\n"
        "       (2, 2), (2, 2), (0., 1.), (0., 1.), .UNSPECIFIED.);\n"
        "#328 = OFFSET_SURFACE('BackOffsetNurbs', #327, 0.2, .F.);\n"
        "#330 = VECTOR('', #11, 1.); #331 = VECTOR('', #12, 1.);\n"
        "#332 = VECTOR('', #14, 1.); #333 = VECTOR('', #15, 1.);\n"
        "#334 = LINE('', #301, #331); #335 = LINE('', #302, #332); #336 = LINE('', #303, #333);\n"
        "#337 = LINE('', #305, #331); #338 = LINE('', #306, #332); #339 = LINE('', #307, #333);\n"
        "#340 = LINE('', #300, #210); #341 = LINE('', #301, #210);\n"
        "#342 = LINE('', #302, #210); #343 = LINE('', #303, #210);\n"
        "#350 = EDGE_CURVE('', #310, #311, #320, .T.);\n"
        "#351 = EDGE_CURVE('', #311, #312, #334, .T.);\n"
        "#352 = EDGE_CURVE('', #312, #313, #335, .T.);\n"
        "#353 = EDGE_CURVE('', #313, #310, #336, .T.);\n"
        "#354 = EDGE_CURVE('', #314, #315, #321, .T.);\n"
        "#355 = EDGE_CURVE('', #315, #316, #337, .T.);\n"
        "#356 = EDGE_CURVE('', #316, #317, #338, .T.);\n"
        "#357 = EDGE_CURVE('', #317, #314, #339, .T.);\n"
        "#358 = EDGE_CURVE('', #310, #314, #340, .T.);\n"
        "#359 = EDGE_CURVE('', #311, #315, #341, .T.);\n"
        "#360 = EDGE_CURVE('', #312, #316, #342, .T.);\n"
        "#361 = EDGE_CURVE('', #313, #317, #343, .T.);\n"
        "#362 = AXIS2_PLACEMENT_3D('', #300, #16, #12); #363 = PLANE('', #362);\n"
        "#364 = AXIS2_PLACEMENT_3D('', #304, #13, #11); #365 = PLANE('', #364);\n"
        "#366 = AXIS2_PLACEMENT_3D('', #301, #11, #12); #367 = PLANE('', #366);\n"
        "#368 = AXIS2_PLACEMENT_3D('', #300, #14, #13); #369 = PLANE('', #368);\n"
        "/* 6 faces of Body 2 */\n"
        "#370 = ORIENTED_EDGE('', *, *, #353, .F.); #371 = ORIENTED_EDGE('', *, *, #352, .F.);\n"
        "#372 = ORIENTED_EDGE('', *, *, #351, .F.); #373 = ORIENTED_EDGE('', *, *, #350, .F.);\n"
        "#374 = EDGE_LOOP('', (#370, #371, #372, #373)); #375 = FACE_OUTER_BOUND('', #374, .T.);\n"
        "#376 = ADVANCED_FACE('CurvedBot', (#375), #363, .T.);\n"
        "#380 = ORIENTED_EDGE('', *, *, #354, .T.); #381 = ORIENTED_EDGE('', *, *, #355, .T.);\n"
        "#382 = ORIENTED_EDGE('', *, *, #356, .T.); #383 = ORIENTED_EDGE('', *, *, #357, .T.);\n"
        "#384 = EDGE_LOOP('', (#380, #381, #382, #383)); #385 = FACE_OUTER_BOUND('', #384, .T.);\n"
        "#386 = ADVANCED_FACE('CurvedTop', (#385), #365, .T.);\n"
        "#390 = ORIENTED_EDGE('', *, *, #350, .T.); #391 = ORIENTED_EDGE('', *, *, #359, .T.);\n"
        "#392 = ORIENTED_EDGE('', *, *, #354, .F.); #393 = ORIENTED_EDGE('', *, *, #358, .F.);\n"
        "#394 = EDGE_LOOP('', (#390, #391, #392, #393)); #395 = FACE_OUTER_BOUND('', #394, .T.);\n"
        "#396 = ADVANCED_FACE('CurvedFront', (#395), #322, .T.);\n"
        "#400 = ORIENTED_EDGE('', *, *, #351, .T.); #401 = ORIENTED_EDGE('', *, *, #360, .T.);\n"
        "#402 = ORIENTED_EDGE('', *, *, #355, .F.); #403 = ORIENTED_EDGE('', *, *, #359, .F.);\n"
        "#404 = EDGE_LOOP('', (#400, #401, #402, #403)); #405 = FACE_OUTER_BOUND('', #404, .T.);\n"
        "#406 = ADVANCED_FACE('CurvedRight', (#405), #367, .T.);\n"
        "#410 = ORIENTED_EDGE('', *, *, #352, .T.); #411 = ORIENTED_EDGE('', *, *, #361, .T.);\n"
        "#412 = ORIENTED_EDGE('', *, *, #356, .F.); #413 = ORIENTED_EDGE('', *, *, #360, .F.);\n"
        "#414 = EDGE_LOOP('', (#410, #411, #412, #413)); #415 = FACE_OUTER_BOUND('', #414, .T.);\n"
        "#416 = ADVANCED_FACE('CurvedBackOffset', (#415), #328, .T.);\n"
        "#420 = ORIENTED_EDGE('', *, *, #353, .T.); #421 = ORIENTED_EDGE('', *, *, #358, .T.);\n"
        "#422 = ORIENTED_EDGE('', *, *, #357, .F.); #423 = ORIENTED_EDGE('', *, *, #361, .F.);\n"
        "#424 = EDGE_LOOP('', (#420, #421, #422, #423)); #425 = FACE_OUTER_BOUND('', #424, .T.);\n"
        "#426 = ADVANCED_FACE('CurvedLeft', (#425), #369, .T.);\n"
        "#430 = CLOSED_SHELL('CurvedShell', (#376, #386, #396, #406, #416, #426));\n"
        "#431 = MANIFOLD_SOLID_BREP('ExtrudedCurvedNurbsBlock', #430);\n"
        "\n"
        "/* === Body 3: Revolved Cylinder (parallel LINE) + Revolved Torus & B-Spline Shell === */\n"
        "#500 = CARTESIAN_POINT('RCLoc', (0.25, 0., 0.));\n"
        "#501 = CARTESIAN_POINT('RCTop', (0.25, 0., 0.4));\n"
        "#502 = CARTESIAN_POINT('RCTopC', (0., 0., 0.4));\n"
        "#503 = VERTEX_POINT('', #500); #504 = VERTEX_POINT('', #501);\n"
        "#505 = VECTOR('', #13, 0.4);\n"
        "#506 = LINE('ParLine', #500, #505);\n"
        "#507 = SURFACE_OF_REVOLUTION('RevParCyl', #506, #17);\n"
        "#508 = AXIS2_PLACEMENT_3D('', #502, #13, #11);\n"
        "#509 = PLANE('', #508);\n"
        "#510 = CIRCLE('', #113, 0.25); #511 = CIRCLE('', #508, 0.25);\n"
        "#512 = EDGE_CURVE('', #503, #503, #510, .T.);\n"
        "#513 = EDGE_CURVE('', #504, #504, #511, .T.);\n"
        "#514 = ORIENTED_EDGE('', *, *, #512, .T.);\n"
        "#515 = ORIENTED_EDGE('', *, *, #513, .T.);\n"
        "#516 = ORIENTED_EDGE('', *, *, #512, .F.);\n"
        "#517 = EDGE_LOOP('', (#514)); #518 = FACE_OUTER_BOUND('', #517, .T.);\n"
        "#519 = EDGE_LOOP('', (#515)); #520 = FACE_BOUND('', #519, .T.);\n"
        "#521 = ADVANCED_FACE('RevCylWall', (#518, #520), #507, .T.);\n"
        "#522 = EDGE_LOOP('', (#515)); #523 = FACE_OUTER_BOUND('', #522, .T.);\n"
        "#524 = ADVANCED_FACE('RevCylTop', (#523), #509, .T.);\n"
        "#525 = EDGE_LOOP('', (#516)); #526 = FACE_OUTER_BOUND('', #525, .T.);\n"
        "#527 = ADVANCED_FACE('RevCylBot', (#526), #112, .T.);\n"
        "#528 = CLOSED_SHELL('RevCylShell', (#521, #524, #527));\n"
        "#529 = MANIFOLD_SOLID_BREP('RevolvedCylinder', #528);\n"
        "\n"
        "/* Revolved Coplanar CIRCLE -> Analytic Torus + Revolved B-Spline -> Rational NURBS Open Shell */\n"
        "#540 = CARTESIAN_POINT('TorC', (0.5, 0., 0.));\n"
        "#541 = AXIS2_PLACEMENT_3D('TorCircAx', #540, #12, #11);\n"
        "#542 = CIRCLE('TorProfCirc', #541, 0.15);\n"
        "#543 = SURFACE_OF_REVOLUTION('RevTorusSurf', #542, #17);\n"
        "#544 = CARTESIAN_POINT('', (0.65, 0., 0.)); #545 = CARTESIAN_POINT('', (0., 0.65, 0.));\n"
        "#546 = CARTESIAN_POINT('', (0., 0.5, 0.15)); #547 = CARTESIAN_POINT('', (0.5, 0., 0.15));\n"
        "#548 = VERTEX_POINT('', #544); #549 = VERTEX_POINT('', #545);\n"
        "#550 = VERTEX_POINT('', #546); #551 = VERTEX_POINT('', #547);\n"
        "#552 = CIRCLE('', #113, 0.65);\n"
        "#553 = AXIS2_PLACEMENT_3D('', #540, #12, #11);\n"
        "#554 = CARTESIAN_POINT('', (0., 0., 0.15));\n"
        "#555 = AXIS2_PLACEMENT_3D('', #554, #13, #11); #556 = CIRCLE('', #555, 0.5);\n"
        "#557 = CARTESIAN_POINT('', (0., 0.5, 0.));\n"
        "#558 = AXIS2_PLACEMENT_3D('', #557, #14, #12); #559 = CIRCLE('', #558, 0.15);\n"
        "#560 = EDGE_CURVE('', #548, #549, #552, .T.);\n"
        "#561 = EDGE_CURVE('', #549, #550, #559, .T.);\n"
        "#562 = EDGE_CURVE('', #550, #551, #556, .F.);\n"
        "#563 = EDGE_CURVE('', #551, #548, #542, .F.);\n"
        "#564 = ORIENTED_EDGE('', *, *, #560, .T.); #565 = ORIENTED_EDGE('', *, *, #561, .T.);\n"
        "#566 = ORIENTED_EDGE('', *, *, #562, .T.); #567 = ORIENTED_EDGE('', *, *, #563, .T.);\n"
        "#568 = EDGE_LOOP('', (#564, #565, #566, #567)); #569 = FACE_OUTER_BOUND('', #568, .T.);\n"
        "#570 = ADVANCED_FACE('RevTorusPatch', (#569), #543, .T.);\n"
        "#571 = CARTESIAN_POINT('', (0.3, 0., 0.)); #572 = CARTESIAN_POINT('', (0.4, 0., 0.25));\n"
        "#573 = CARTESIAN_POINT('', (0.3, 0., 0.5));\n"
        "#574 = B_SPLINE_CURVE_WITH_KNOTS('RevProfBSpl', 2, (#571, #572, #573),\n"
        "       .UNSPECIFIED., .F., .F., (3, 3), (0., 1.), .PIECEWISE_BEZIER_KNOTS.);\n"
        "#575 = SURFACE_OF_REVOLUTION('RevBSplSurf', #574, #17);\n"
        "#576 = CARTESIAN_POINT('', (0., 0.3, 0.)); #577 = CARTESIAN_POINT('', (0., 0.3, 0.5));\n"
        "#578 = CARTESIAN_POINT('', (0., 0.4, 0.25));\n"
        "#579 = B_SPLINE_CURVE_WITH_KNOTS('RevProfBSpl90', 2, (#576, #578, #577),\n"
        "       .UNSPECIFIED., .F., .F., (3, 3), (0., 1.), .PIECEWISE_BEZIER_KNOTS.);\n"
        "#580 = VERTEX_POINT('', #571); #581 = VERTEX_POINT('', #576);\n"
        "#582 = VERTEX_POINT('', #577); #583 = VERTEX_POINT('', #573);\n"
        "#584 = CIRCLE('', #113, 0.3);\n"
        "#585 = CARTESIAN_POINT('', (0., 0., 0.5));\n"
        "#586 = AXIS2_PLACEMENT_3D('', #585, #13, #11); #587 = CIRCLE('', #586, 0.3);\n"
        "#588 = EDGE_CURVE('', #580, #581, #584, .T.);\n"
        "#589 = EDGE_CURVE('', #581, #582, #579, .T.);\n"
        "#590 = EDGE_CURVE('', #582, #583, #587, .F.);\n"
        "#591 = EDGE_CURVE('', #583, #580, #574, .F.);\n"
        "#592 = ORIENTED_EDGE('', *, *, #588, .T.); #593 = ORIENTED_EDGE('', *, *, #589, .T.);\n"
        "#594 = ORIENTED_EDGE('', *, *, #590, .T.); #595 = ORIENTED_EDGE('', *, *, #591, .T.);\n"
        "#596 = EDGE_LOOP('', (#592, #593, #594, #595)); #597 = FACE_OUTER_BOUND('', #596, .T.);\n"
        "#598 = ADVANCED_FACE('RevBSplPatch', (#597), #575, .T.);\n"
        "#599 = OPEN_SHELL('RevPatches', (#570, #598));\n"
        "#600 = SHELL_BASED_SURFACE_MODEL('RevTorusAndBSplModel', (#599));\n"
        "#601 = ADVANCED_BREP_SHAPE_REPRESENTATION('ExoticSurfacesRep', (#136, #237, #431, #529, #600), #3);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )

    var ex_assy = import_commercial_step_assembly_v6(exotic_step)
    assert_equal(len(ex_assy.bodies), 5)

    # Body 0: Revolved Conical Frustum (R_bot=0.4, R_top=0.2, H=0.6)
    var b_frust = ex_assy.bodies[0].copy()
    assert_true(b_frust.is_watertight)
    assert_equal(b_frust.open_edges, 0)
    assert_equal(b_frust.non_manifold_edges, 0)
    assert_equal(b_frust.solid.faces[0].analytic_surf.kind, SURFACE_CONE)
    assert_equal(b_frust.solid.faces[2].analytic_surf.kind, SURFACE_PLANE)
    assert_equal(b_frust.solid.faces[3].analytic_surf.kind, SURFACE_PLANE)
    var exp_frust_vol = (pi * 0.6 / 3.0) * (0.4 * 0.4 + 0.4 * 0.2 + 0.2 * 0.2)
    assert_true(abs(b_frust.volume - exp_frust_vol) / exp_frust_vol < 0.015)
    _assert_near(b_frust.solid.aabb_min.z, 0.0, 1.0e-5)
    _assert_near(b_frust.solid.aabb_max.z, 0.6, 1.0e-5)

    # Body 1: Extruded Circle R=0.30 + OFFSET_SURFACE(+0.05) -> R=0.35, H=0.5, Top=Extruded Line Plane
    var b_ocyl = ex_assy.bodies[1].copy()
    assert_true(b_ocyl.is_watertight)
    assert_equal(b_ocyl.open_edges, 0)
    assert_equal(b_ocyl.non_manifold_edges, 0)
    assert_equal(b_ocyl.solid.faces[0].analytic_surf.kind, SURFACE_CYLINDER)
    _assert_near(b_ocyl.solid.faces[0].analytic_surf.radius, 0.35, 1.0e-9)
    assert_equal(b_ocyl.solid.faces[2].analytic_surf.kind, SURFACE_PLANE)
    var exp_ocyl_vol = pi * 0.35 * 0.35 * 0.5
    assert_true(abs(b_ocyl.volume - exp_ocyl_vol) / exp_ocyl_vol < 0.015)
    _assert_near(b_ocyl.solid.aabb_min.x, 2.0 - 0.35, 1.0e-4)
    _assert_near(b_ocyl.solid.aabb_max.x, 2.0 + 0.35, 1.0e-4)

    # Body 2: Curved B-Spline Linear Extrusion (deg 2x1 NURBS) + Offset NURBS Back Face (y=0.8+0.2=1.0)
    var b_curv = ex_assy.bodies[2].copy()
    assert_true(b_curv.is_watertight)
    assert_equal(b_curv.open_edges, 0)
    assert_equal(b_curv.non_manifold_edges, 0)
    assert_true(b_curv.solid.faces[2].use_nurbs)
    assert_equal(b_curv.solid.faces[2].nurbs_surf.deg_u, 2)
    assert_equal(b_curv.solid.faces[2].nurbs_surf.deg_v, 1)
    assert_true(b_curv.solid.faces[4].use_nurbs)
    _assert_near(b_curv.solid.faces[4].eval_point(0.5, 0.5).y, 1.0, 1.0e-6)
    var exp_curv_vol = 8.0 / 15.0
    assert_true(abs(b_curv.volume - exp_curv_vol) / exp_curv_vol < 0.01)
    _assert_near(b_curv.solid.aabb_min.y, -0.1, 1.0e-3)
    _assert_near(b_curv.solid.aabb_max.y, 1.0, 1.0e-5)

    # Body 3: Revolved Parallel Line -> Cylinder (R=0.25, H=0.4)
    var b_rcyl = ex_assy.bodies[3].copy()
    assert_true(b_rcyl.is_watertight)
    assert_equal(b_rcyl.open_edges, 0)
    assert_equal(b_rcyl.non_manifold_edges, 0)
    assert_equal(b_rcyl.solid.faces[0].analytic_surf.kind, SURFACE_CYLINDER)
    var exp_rcyl_vol = pi * 0.25 * 0.25 * 0.4
    assert_true(abs(b_rcyl.volume - exp_rcyl_vol) / exp_rcyl_vol < 0.015)

    # Body 4: Revolved Coplanar CIRCLE -> Analytic Torus + Revolved B-Spline -> Rational Degree-(2,2) NURBS
    var b_revp = ex_assy.bodies[4].copy()
    assert_equal(len(b_revp.solid.faces), 2)
    assert_false(b_revp.solid.faces[0].use_nurbs)
    assert_equal(b_revp.solid.faces[0].analytic_surf.kind, SURFACE_TORUS)
    _assert_near(b_revp.solid.faces[0].analytic_surf.radius, 0.5, 1.0e-9)
    _assert_near(b_revp.solid.faces[0].analytic_surf.minor_radius, 0.15, 1.0e-9)
    assert_true(b_revp.solid.faces[1].use_nurbs)
    assert_equal(b_revp.solid.faces[1].nurbs_surf.deg_u, 2)
    assert_equal(b_revp.solid.faces[1].nurbs_surf.deg_v, 2)
    # At u=pi/2, v=0.5 (midpoint of B-spline r=(0.3+2*0.4+0.3)/4=0.35, z=0.25): point=(0, 0.35, 0.25)
    var p_rev_mid = b_revp.solid.faces[1].nurbs_surf.eval_point(0.5 * pi, 0.5)
    _assert_near(p_rev_mid.x, 0.0, 1.0e-6)
    _assert_near(p_rev_mid.y, 0.35, 1.0e-6)
    _assert_near(p_rev_mid.z, 0.25, 1.0e-6)

    # ------------------------------------------------------------------
    # 10b. MAPPED_ITEM + REPRESENTATION_MAP Instancing
    #      1 template box [0,1]x[0,2]x[0,0.5] (V=1.0) instanced twice:
    #        - Inst 0: rot +90 deg Z + translate (1, 2, 0) -> AABB [-1,1]x[2,3]x[0,0.5]
    #        - Inst 1: translate (5, 0, 0)                 -> AABB [5,6]x[0,2]x[0,0.5]
    # ------------------------------------------------------------------
    var tmpl_box = _emit_step_box_shell(100, "TmplBox", 0.0, 0.0, 0.0, 1.0, 2.0, 0.5)
    var mapped_step = String(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('MAPPED_ITEM + REPRESENTATION_MAP Instancing Fixture'),'2;1');\n"
        "FILE_NAME('mapped_instancing.step','2026-12-24T08:00:00',('Flint'),('Flint'),'','','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        "#1 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT($, .METRE.) );\n"
        "#2 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#3 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#1, #2))\n"
        "       REPRESENTATION_CONTEXT('3D', '') );\n"
        "#10 = CARTESIAN_POINT('O', (0., 0., 0.));\n"
        "#11 = DIRECTION('X', (1., 0., 0.)); #12 = DIRECTION('Y', (0., 1., 0.));\n"
        "#13 = DIRECTION('Z', (0., 0., 1.));\n"
        "#14 = AXIS2_PLACEMENT_3D('MapOrig', #10, #13, #11);\n"
    )
    mapped_step += tmpl_box[0]
    mapped_step += (
        "#300 = MANIFOLD_SOLID_BREP('TemplateBoxSolid', #" + String(tmpl_box[1]) + ");\n"
        "#301 = ADVANCED_BREP_SHAPE_REPRESENTATION('TemplateBoxRep', (#300, #14), #3);\n"
        "#302 = REPRESENTATION_MAP(#14, #301);\n"
        "/* Instance 1: rot +90 deg Z (x'=+Y, z'=+Z) + translate (1, 2, 0) */\n"
        "#310 = CARTESIAN_POINT('P1', (1., 2., 0.));\n"
        "#311 = AXIS2_PLACEMENT_3D('Place1', #310, #13, #12);\n"
        "#312 = MAPPED_ITEM('BoxInst_Rot90', #302, #311);\n"
        "/* Instance 2: translate (5, 0, 0) */\n"
        "#320 = CARTESIAN_POINT('P2', (5., 0., 0.));\n"
        "#321 = AXIS2_PLACEMENT_3D('Place2', #320, #13, #11);\n"
        "#322 = MAPPED_ITEM('BoxInst_Trans5', #302, #321);\n"
        "#330 = SHAPE_REPRESENTATION('MappedAssyRep', (#312, #322), #3);\n"
        "/* Style template RGB (0.10, 0.35, 0.85) */\n"
        "#340 = COLOUR_RGB('CobaltBlue', 0.10, 0.35, 0.85);\n"
        "#341 = FILL_AREA_STYLE_COLOUR('', #340);\n"
        "#342 = FILL_AREA_STYLE('', (#341));\n"
        "#343 = SURFACE_STYLE_FILL_AREA(#342);\n"
        "#344 = SURFACE_SIDE_STYLE('', (#343));\n"
        "#345 = SURFACE_STYLE_USAGE(.BOTH., #344);\n"
        "#346 = PRESENTATION_STYLE_ASSIGNMENT((#345));\n"
        "#347 = STYLED_ITEM('TmplStyle', (#346), #300);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var map_assy = import_commercial_step_assembly_v6(mapped_step)
    assert_equal(len(map_assy.bodies), 2)
    var m0 = map_assy.bodies[0].copy()
    var m1 = map_assy.bodies[1].copy()
    assert_equal(m0.name, "BoxInst_Rot90")
    assert_equal(m1.name, "BoxInst_Trans5")
    assert_true(m0.is_watertight)
    assert_equal(m0.open_edges, 0)
    assert_equal(m0.non_manifold_edges, 0)
    assert_true(m1.is_watertight)
    assert_equal(m1.open_edges, 0)
    assert_equal(m1.non_manifold_edges, 0)
    assert_true(m0.has_style)
    assert_true(m1.has_style)
    _assert_near(m0.color_r, 0.10, 1.0e-9)
    _assert_near(m0.color_g, 0.35, 1.0e-9)
    _assert_near(m0.color_b, 0.85, 1.0e-9)
    _assert_near(m1.color_b, 0.85, 1.0e-9)
    _assert_near(m0.volume, 1.0, 1.0e-5)
    _assert_near(m1.volume, 1.0, 1.0e-5)
    # Inst 0 AABB: [-1, 1] x [2, 3] x [0, 0.5]
    _assert_near(m0.solid.aabb_min.x, -1.0, 1.0e-6)
    _assert_near(m0.solid.aabb_max.x, 1.0, 1.0e-6)
    _assert_near(m0.solid.aabb_min.y, 2.0, 1.0e-6)
    _assert_near(m0.solid.aabb_max.y, 3.0, 1.0e-6)
    _assert_near(m0.solid.aabb_min.z, 0.0, 1.0e-6)
    _assert_near(m0.solid.aabb_max.z, 0.5, 1.0e-6)
    # Inst 1 AABB: [5, 6] x [0, 2] x [0, 0.5]
    _assert_near(m1.solid.aabb_min.x, 5.0, 1.0e-6)
    _assert_near(m1.solid.aabb_max.x, 6.0, 1.0e-6)
    _assert_near(m1.solid.aabb_min.y, 0.0, 1.0e-6)
    _assert_near(m1.solid.aabb_max.y, 2.0, 1.0e-6)
    _assert_near(m1.solid.aabb_min.z, 0.0, 1.0e-6)
    _assert_near(m1.solid.aabb_max.z, 0.5, 1.0e-6)

    # ------------------------------------------------------------------
    # 10c. Mixed-Unit Assembly (INCH + MILLIMETRE in ONE STEP file)
    #      Body 0: Base block 2 x 2 x 1 in   (INCH context #15)
    #      Body 1: Metric pin 20 x 20 x 50 mm (MILLIMETRE context #16)
    # ------------------------------------------------------------------
    var inch_block = _emit_step_box_shell(200, "InchBase", 0.0, 0.0, 0.0, 2.0, 2.0, 1.0)
    var mm_pin = _emit_step_box_shell(400, "MetricPin", 0.0, 0.0, 0.0, 20.0, 20.0, 50.0)
    var mixed_step = String(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('Mixed-Unit INCH + MILLIMETRE Assembly'),'2;1');\n"
        "FILE_NAME('mixed_units.step','2026-12-24T08:00:00',('Flint'),('Flint'),'','','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        "/* Shared SI MILLIMETRE (#10) and Conversion INCH (#13) units */\n"
        "#10 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1., 0., 0., 0., 0., 0., 0.);\n"
        "#13 = ( CONVERSION_BASED_UNIT('INCH', #11) LENGTH_UNIT() NAMED_UNIT(#12) );\n"
        "#14 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#15 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#13, #14))\n"
        "        REPRESENTATION_CONTEXT('3D', 'Imperial Inch Context') );\n"
        "#16 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#10, #14))\n"
        "        REPRESENTATION_CONTEXT('3D', 'SI Millimetre Context') );\n"
        "#20 = APPLICATION_CONTEXT('automotive design');\n"
        "#21 = PRODUCT_CONTEXT('', #20, 'mechanical');\n"
        "#22 = PRODUCT_DEFINITION_CONTEXT('part definition', #20, 'design');\n"
        "#30 = PRODUCT('A', 'MixedAssy', '', (#21)); #31 = PRODUCT_DEFINITION_FORMATION('1', '', #30);\n"
        "#32 = PRODUCT_DEFINITION('d', '', #31, #22); #33 = PRODUCT_DEFINITION_SHAPE('', '', #32);\n"
        "#40 = PRODUCT('B', 'InchFlange', '', (#21)); #41 = PRODUCT_DEFINITION_FORMATION('1', '', #40);\n"
        "#42 = PRODUCT_DEFINITION('d', '', #41, #22); #43 = PRODUCT_DEFINITION_SHAPE('', '', #42);\n"
        "#50 = PRODUCT('P', 'MetricPin', '', (#21)); #51 = PRODUCT_DEFINITION_FORMATION('1', '', #50);\n"
        "#52 = PRODUCT_DEFINITION('d', '', #51, #22); #53 = PRODUCT_DEFINITION_SHAPE('', '', #52);\n"
        "#60 = CARTESIAN_POINT('', (0., 0., 0.));\n"
        "#61 = DIRECTION('', (1., 0., 0.)); #62 = DIRECTION('', (0., 0., 1.));\n"
        "#63 = AXIS2_PLACEMENT_3D('IdAx', #60, #62, #61);\n"
        "#64 = CARTESIAN_POINT('PinPlaceInInch', (1., 1., 1.));\n"
        "#65 = AXIS2_PLACEMENT_3D('PinPlaceAx', #64, #62, #61);\n"
    )
    mixed_step += inch_block[0]
    mixed_step += mm_pin[0]
    mixed_step += (
        "#700 = MANIFOLD_SOLID_BREP('InchFlangeSolid', #" + String(inch_block[1]) + ");\n"
        "#701 = ADVANCED_BREP_SHAPE_REPRESENTATION('InchFlangeRep', (#700, #63), #15);\n"
        "#702 = SHAPE_DEFINITION_REPRESENTATION(#43, #701);\n"
        "#710 = MANIFOLD_SOLID_BREP('MetricPinSolid', #" + String(mm_pin[1]) + ");\n"
        "#711 = ADVANCED_BREP_SHAPE_REPRESENTATION('MetricPinRep', (#710, #63), #16);\n"
        "#712 = SHAPE_DEFINITION_REPRESENTATION(#53, #711);\n"
        "#720 = SHAPE_REPRESENTATION('TopMixedAssyRep', (#63, #65), #15);\n"
        "#721 = SHAPE_DEFINITION_REPRESENTATION(#33, #720);\n"
        "#800 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('1', 'InchFlange-1', '', #32, #42, $);\n"
        "#801 = PRODUCT_DEFINITION_SHAPE('', '', #800);\n"
        "#802 = ITEM_DEFINED_TRANSFORMATION('', '', #63, #63);\n"
        "#803 = ( REPRESENTATION_RELATIONSHIP('', '', #701, #720)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#802)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#804 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#803, #801);\n"
        "#810 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('2', 'MetricPin-1', '', #32, #52, $);\n"
        "#811 = PRODUCT_DEFINITION_SHAPE('', '', #810);\n"
        "#812 = ITEM_DEFINED_TRANSFORMATION('', '', #63, #65);\n"
        "#813 = ( REPRESENTATION_RELATIONSHIP('', '', #711, #720)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#812)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#814 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#813, #811);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var mix_assy = import_commercial_step_assembly_v6(mixed_step)
    assert_equal(len(mix_assy.bodies), 2)
    var mb0 = mix_assy.bodies[0].copy()
    var mb1 = mix_assy.bodies[1].copy()
    assert_true(mb0.is_watertight)
    assert_equal(mb0.open_edges, 0)
    assert_equal(mb0.non_manifold_edges, 0)
    assert_true(mb1.is_watertight)
    assert_equal(mb1.open_edges, 0)
    assert_equal(mb1.non_manifold_edges, 0)

    var exp_vol_inch = (2.0 * 0.0254) * (2.0 * 0.0254) * (1.0 * 0.0254)
    var exp_vol_mm = 0.020 * 0.020 * 0.050
    _assert_near(mb0.volume, exp_vol_inch, 1.0e-7)
    _assert_near(mb1.volume, exp_vol_mm, 1.0e-7)
    # Verify exact physical meter AABBs (flange in INCH, pin in MM placed at (1,1,1) in = 0.0254 m)
    _assert_near(mb0.solid.aabb_max.x, 2.0 * 0.0254, 1.0e-6)
    _assert_near(mb0.solid.aabb_max.z, 1.0 * 0.0254, 1.0e-6)
    _assert_near(mb1.solid.aabb_min.x, 0.0254, 1.0e-6)
    _assert_near(mb1.solid.aabb_max.x, 0.0254 + 0.020, 1.0e-6)
    _assert_near(mb1.solid.aabb_min.z, 0.0254, 1.0e-6)
    _assert_near(mb1.solid.aabb_max.z, 0.0254 + 0.050, 1.0e-6)

    print(
        "[PASS] Test 10: Exotic STEP Surfaces + MAPPED_ITEM Instancing + Mixed-Unit Assembly"
        + " (frust_vol=" + String(b_frust.volume)
        + ", ocyl_vol=" + String(b_ocyl.volume)
        + ", curv_vol=" + String(b_curv.volume)
        + "; mapped=" + String(len(map_assy.bodies))
        + ", m0_vol=" + String(m0.volume)
        + ", m1_vol=" + String(m1.volume)
        + "; mixed_inch_vol=" + String(mb0.volume)
        + ", mixed_mm_vol=" + String(mb1.volume)
        + ")"
    )


# ============================================================================
# Test 11: R7-C Final Long-Tail — Cubic Bezier Curved HLR SVG, Semantic AP242
#          GD&T PMI Importer, and Strict 80-Column IGES 5.3 B-Rep/NURBS Importer
# ============================================================================


def _iges_pad_right(s: String, width: Int) -> String:
    var res = s
    if res.byte_length() > width:
        return String(res[byte=0:width])
    while res.byte_length() < width:
        res += " "
    return res^


def _iges_pad_left(s: String, width: Int) -> String:
    var n = s.byte_length()
    if n >= width:
        return String(s[byte=n - width:n])
    var pad = String("")
    for _ in range(width - n):
        pad += " "
    return pad + s


struct _Iges80Builder(Copyable, Movable):
    var s_lines: List[String]
    var g_lines: List[String]
    var d_lines: List[String]
    var p_lines: List[String]

    def __init__(out self):
        self.s_lines = List[String]()
        self.g_lines = List[String]()
        self.d_lines = List[String]()
        self.p_lines = List[String]()

    def __init__(out self, *, copy: Self):
        self.s_lines = copy.s_lines.copy()
        self.g_lines = copy.g_lines.copy()
        self.d_lines = copy.d_lines.copy()
        self.p_lines = copy.p_lines.copy()

    def add_start(mut self, text: String):
        var seq = len(self.s_lines) + 1
        self.s_lines.append(_iges_pad_right(text, 72) + "S" + _iges_pad_left(String(seq), 7))

    def add_global(mut self, raw_global: String):
        var n = raw_global.byte_length()
        var pos = 0
        while pos < n:
            var end = min(pos + 72, n)
            var chunk = String(raw_global[byte=pos:end])
            var seq = len(self.g_lines) + 1
            self.g_lines.append(_iges_pad_right(chunk, 72) + "G" + _iges_pad_left(String(seq), 7))
            pos = end

    def add_entity(
        mut self,
        etype: Int,
        params_str: String,
        xform_de: Int = 0,
        status: String = "00000000",
        label: String = "",
    ) -> Int:
        var de_seq = len(self.d_lines) + 1
        var p_start = len(self.p_lines) + 1
        var full_p = params_str + ";"
        var pn = full_p.byte_length()
        var pos = 0
        var p_cnt = 0
        while pos < pn:
            var end = min(pos + 64, pn)
            var chunk = String(full_p[byte=pos:end])
            var pseq = len(self.p_lines) + 1
            self.p_lines.append(
                _iges_pad_right(chunk, 64)
                + _iges_pad_left(String(de_seq), 8)
                + "P"
                + _iges_pad_left(String(pseq), 7)
            )
            p_cnt += 1
            pos = end

        var d1 = (
            _iges_pad_left(String(etype), 8)
            + _iges_pad_left(String(p_start), 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_left(String(xform_de), 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_left(status, 8)
            + "D"
            + _iges_pad_left(String(de_seq), 7)
        )
        var d2 = (
            _iges_pad_left(String(etype), 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_left(String(p_cnt), 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_left("0", 8)
            + _iges_pad_right(label, 8)
            + _iges_pad_left("0", 8)
            + "D"
            + _iges_pad_left(String(de_seq + 1), 7)
        )
        self.d_lines.append(d1^)
        self.d_lines.append(d2^)
        return de_seq

    def finish(self) -> String:
        var doc = String("")
        for i in range(len(self.s_lines)):
            doc += self.s_lines[i] + "\n"
        for i in range(len(self.g_lines)):
            doc += self.g_lines[i] + "\n"
        for i in range(len(self.d_lines)):
            doc += self.d_lines[i] + "\n"
        for i in range(len(self.p_lines)):
            doc += self.p_lines[i] + "\n"
        var term = (
            "S" + _iges_pad_left(String(len(self.s_lines)), 7)
            + "G" + _iges_pad_left(String(len(self.g_lines)), 7)
            + "D" + _iges_pad_left(String(len(self.d_lines)), 7)
            + "P" + _iges_pad_left(String(len(self.p_lines)), 7)
        )
        doc += _iges_pad_right(term, 72) + "T" + _iges_pad_left("1", 7) + "\n"
        return doc^


def _iges_emit_bilinear_patch(
    mut b: _Iges80Builder,
    p00: Vec3d,
    p10: Vec3d,
    p01: Vec3d,
    p11: Vec3d,
    label: String,
) -> Int:
    """Emit IGES 128 bilinear (deg 1x1) patch with U-fastest ordering: P(0,0), P(1,0), P(0,1), P(1,1)."""
    var pstr = (
        "128,1,1,1,1,0,0,1,0,0,"
        + "0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,"
        + "1.0,1.0,1.0,1.0,"
        + String(p00.x) + "," + String(p00.y) + "," + String(p00.z) + ","
        + String(p10.x) + "," + String(p10.y) + "," + String(p10.z) + ","
        + String(p01.x) + "," + String(p01.y) + "," + String(p01.z) + ","
        + String(p11.x) + "," + String(p11.y) + "," + String(p11.z) + ","
        + "0.0,1.0,0.0,1.0"
    )
    var s_de = b.add_entity(128, pstr, 0, "00000000", label)
    # 144 Trimmed Surface using natural domain boundary (N1=0, N2=0, PTO=0)
    var t_de = b.add_entity(144, "144," + String(s_de) + ",0,0,0", 0, "00000000", "T_" + label)
    return t_de


def test_r7c_bezier_svg_pmi_and_iges53() raises:
    # ------------------------------------------------------------------
    # 11a. Exact 2D SVG Cubic Bezier Curved HLR Export
    # ------------------------------------------------------------------
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -0.5), Vec3d(1.0, 1.0, 0.5))
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.0), Vec3d(0.0, 0.0, 1.0), 0.45, 2.0)
    var bored = brep_boolean_curved(box, cyl, BOOL_SUBTRACT)[0].copy()

    var hlr_bc = hlr_project_trimmed_solid(bored, Vec3(1.0, 0.85, 1.0), "BOX-CYL BEZIER")
    var bez_bc: SvgBezierStats = hlr_curved_export_svg_bezier(hlr_bc, "BOX-CYL BEZIER")
    assert_true(bez_bc.visible_cubics > 0)
    assert_true(bez_bc.hidden_cubics > 0)
    assert_true(bez_bc.max_fit_error < 1.0e-3)
    assert_true(bez_bc.svg.find("<path").or_else(-1) >= 0)
    assert_true(bez_bc.svg.find(" C ").or_else(-1) >= 0)
    assert_true(bez_bc.svg.find("stroke-dasharray").or_else(-1) >= 0)
    var bc_prims = bez_bc.visible_cubics + bez_bc.hidden_cubics + bez_bc.visible_lines + bez_bc.hidden_lines
    var bc_comp = Float64(bez_bc.raw_segments) / Float64(bc_prims)
    assert_true(bc_comp > 1.5)

    var sph = make_trimmed_sphere(Vec3d(0.0, 0.0, 0.0), 0.8)
    var hlr_sp = hlr_project_trimmed_solid(sph, Vec3(1.0, 0.7, 0.9), "SPHERE BEZIER")
    var bez_sp: SvgBezierStats = hlr_curved_export_svg_bezier(hlr_sp, "SPHERE BEZIER")
    assert_true(bez_sp.visible_cubics > 0)
    assert_true(bez_sp.max_fit_error < 1.0e-3)
    assert_true(bez_sp.svg.find("<path").or_else(-1) >= 0)
    assert_true(bez_sp.svg.find(" C ").or_else(-1) >= 0)
    var sp_prims = bez_sp.visible_cubics + bez_sp.hidden_cubics + bez_sp.visible_lines + bez_sp.hidden_lines
    var sp_comp = Float64(bez_sp.raw_segments) / Float64(sp_prims)
    assert_true(sp_comp > 1.5)

    # ------------------------------------------------------------------
    # 11b. Full Semantic STEP AP242 GD&T PMI Importer (`step_import_pmi_v6`)
    # ------------------------------------------------------------------
    var inch_pmi_step = String(
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('Commercial Inch AP242 PMI Fixture'),'2;1');\n"
        "FILE_NAME('inch_bracket_pmi.stp','2026-12-24T08:30:00',('QA'),('Flint'),'','','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        "#10 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1., 0., 0., 0., 0., 0., 0.);\n"
        "#13 = ( CONVERSION_BASED_UNIT('INCH', #11) LENGTH_UNIT() NAMED_UNIT(#12) );\n"
        "#14 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#15 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNIT_ASSIGNED_CONTEXT((#13, #14))\n"
        "        REPRESENTATION_CONTEXT('3D', 'Inch PMI Context') );\n"
        "#20 = APPLICATION_CONTEXT('managed model based 3d engineering');\n"
        "#21 = PRODUCT_CONTEXT('', #20, 'mechanical');\n"
        "#22 = PRODUCT('BRK-01', 'InchBracket', '', (#21));\n"
        "#23 = PRODUCT_DEFINITION_FORMATION('1', '', #22);\n"
        "#24 = PRODUCT_DEFINITION_CONTEXT('part definition', #20, 'design');\n"
        "#25 = PRODUCT_DEFINITION('design', '', #23, #24);\n"
        "#26 = PRODUCT_DEFINITION_SHAPE('', '', #25);\n"
        "/* Shape Aspects & Datums A, B */\n"
        "#30 = SHAPE_ASPECT('BaseFace', 'Bottom Mounting Plane', #26, .T.);\n"
        "#31 = SHAPE_ASPECT('SideWall', 'Vertical Datum Wall', #26, .T.);\n"
        "#32 = SHAPE_ASPECT('MainBore', 'Precision Center Bore', #26, .T.);\n"
        "#40 = DATUM_FEATURE('A', 'Primary Mounting Datum', #26, .T.);\n"
        "#41 = DATUM_FEATURE('B', 'Secondary Alignment Datum', #26, .T.);\n"
        "#42 = DATUM_REFERENCE(1, #40);\n"
        "#43 = DATUM_REFERENCE(2, #41);\n"
        "#44 = DATUM_REFERENCE_ELEMENT('A', '', #26, .F., #40);\n"
        "#45 = DATUM_REFERENCE_ELEMENT('B', '', #26, .F., #41);\n"
        "#46 = DATUM_REFERENCE_COMPARTMENT('A', '', #26, .F., (#44));\n"
        "#47 = DATUM_REFERENCE_COMPARTMENT('B', '', #26, .F., (#45));\n"
        "#48 = DATUM_SYSTEM('DS_AB', '', #26, .F., (#46, #47));\n"
        "/* DIMENSIONAL_SIZE: 2.5 in = 63.5 mm = 0.0635 m */\n"
        "#50 = DIMENSIONAL_SIZE(#32, 'BoreDiameter');\n"
        "#51 = ( LENGTH_MEASURE_WITH_UNIT() MEASURE_REPRESENTATION_ITEM()\n"
        "        MEASURE_WITH_UNIT(LENGTH_MEASURE(2.5), #13) REPRESENTATION_ITEM('nominal') );\n"
        "#52 = SHAPE_DIMENSION_REPRESENTATION('BoreDimRep', (#51), #15);\n"
        "#53 = DIMENSIONAL_CHARACTERISTIC_REPRESENTATION(#50, #52);\n"
        "/* DIMENSIONAL_LOCATION: 1.25 in = 31.75 mm */\n"
        "#55 = DIMENSIONAL_LOCATION('BoreHeight', '', #30, #32);\n"
        "#56 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.25), #13);\n"
        "#57 = DIMENSIONAL_CHARACTERISTIC_REPRESENTATION(#55, #56);\n"
        "/* FLATNESS_TOLERANCE: 0.002 in = 0.0508 mm */\n"
        "#60 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.002), #13);\n"
        "#61 = FLATNESS_TOLERANCE('BaseFlatness', '', #60, #30);\n"
        "/* PERPENDICULARITY_TOLERANCE: 0.005 in = 0.127 mm referencing Datum A */\n"
        "#62 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.005), #13);\n"
        "#63 = PERPENDICULARITY_TOLERANCE('WallPerp', '', #62, #31, (#42));\n"
        "/* POSITION_TOLERANCE: 0.010 in = 0.254 mm referencing Datum System A | B */\n"
        "#64 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.010), #13);\n"
        "#65 = ( GEOMETRIC_TOLERANCE('BoreTruePos', '', #64, #32)\n"
        "        GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE((#48))\n"
        "        POSITION_TOLERANCE() );\n"
        "/* Additional GD&T kinds: CYLINDRICITY, CIRCULARITY, CONCENTRICITY, SURFACE_PROFILE */\n"
        "#66 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.001), #13);\n"
        "#67 = CYLINDRICITY_TOLERANCE('BoreCyl', '', #66, #32);\n"
        "#68 = CIRCULARITY_TOLERANCE('BoreCirc', '', #66, #32);\n"
        "#69 = CONCENTRICITY_TOLERANCE('BoreConc', '', #62, #32, (#43));\n"
        "#70 = SURFACE_PROFILE_TOLERANCE('TopProf', '', #64, #30, (#42));\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    var pmi_in: StepPmiReport = step_import_pmi_v6(inch_pmi_step)
    assert_true(pmi_in.ok)
    assert_equal(pmi_in.unit_name, "INCH")
    _assert_near(pmi_in.unit_scale_m, 0.0254, 1.0e-12)
    assert_equal(len(pmi_in.datums), 2)
    assert_equal(pmi_in.datums[0].label, "A")
    assert_equal(pmi_in.datums[1].label, "B")
    assert_equal(len(pmi_in.dimensions), 2)
    assert_equal(pmi_in.dimensions[0].name, "BoreDiameter")
    assert_equal(pmi_in.dimensions[0].kind, "DIMENSIONAL_SIZE")
    _assert_near(pmi_in.dimensions[0].value_mm, 63.5, 1.0e-9)
    _assert_near(pmi_in.dimensions[0].value_m, 0.0635, 1.0e-12)
    assert_equal(pmi_in.dimensions[1].name, "BoreHeight")
    assert_equal(pmi_in.dimensions[1].kind, "DIMENSIONAL_LOCATION")
    _assert_near(pmi_in.dimensions[1].value_mm, 31.75, 1.0e-9)

    assert_equal(len(pmi_in.tolerances), 7)
    assert_equal(pmi_in.tolerances[0].kind, "FLATNESS_TOLERANCE")
    _assert_near(pmi_in.tolerances[0].value_mm, 0.0508, 1.0e-9)
    _assert_near(pmi_in.tolerances[0].value_m, 5.08e-5, 1.0e-12)

    assert_equal(pmi_in.tolerances[1].kind, "PERPENDICULARITY_TOLERANCE")
    _assert_near(pmi_in.tolerances[1].value_mm, 0.127, 1.0e-9)
    assert_equal(len(pmi_in.tolerances[1].datum_refs), 1)
    assert_equal(pmi_in.tolerances[1].datum_refs[0], "A")

    assert_equal(pmi_in.tolerances[2].kind, "POSITION_TOLERANCE")
    _assert_near(pmi_in.tolerances[2].value_mm, 0.254, 1.0e-9)
    assert_equal(len(pmi_in.tolerances[2].datum_refs), 2)
    assert_equal(pmi_in.tolerances[2].datum_refs[0], "A")
    assert_equal(pmi_in.tolerances[2].datum_refs[1], "B")

    assert_equal(pmi_in.tolerances[3].kind, "CYLINDRICITY_TOLERANCE")
    _assert_near(pmi_in.tolerances[3].value_mm, 0.0254, 1.0e-9)
    assert_equal(pmi_in.tolerances[4].kind, "CIRCULARITY_TOLERANCE")
    _assert_near(pmi_in.tolerances[4].value_mm, 0.0254, 1.0e-9)
    assert_equal(pmi_in.tolerances[5].kind, "CONCENTRICITY_TOLERANCE")
    assert_equal(pmi_in.tolerances[5].datum_refs[0], "B")
    assert_equal(pmi_in.tolerances[6].kind, "SURFACE_PROFILE_TOLERANCE")
    assert_equal(pmi_in.tolerances[6].datum_refs[0], "A")

    # Round-trip directly on STEP generated by `export_ap242_step` (`flint.procedural.step_ap242`)
    var rt_box = make_trimmed_box(Vec3d(0.0, 0.0, 0.0), Vec3d(0.08, 0.05, 0.03))
    var ap_model = trimmed_brep_to_ap242(rt_box, "FlintPmiBlock")
    ap_model.pmis.append(Ap242Pmi(AP242_PMI_DATUM, "A", "Face0", 0.0, "A"))
    ap_model.pmis.append(Ap242Pmi(AP242_PMI_DIMENSIONAL_SIZE, "BlockLen", "Face0", 80.0, ""))
    ap_model.pmis.append(Ap242Pmi(AP242_PMI_FLATNESS, "FaceFlat", "Face0", 0.05, ""))
    ap_model.pmis.append(Ap242Pmi(AP242_PMI_POSITION, "PinPos", "Face1", 0.12, "A"))
    var ap_step = export_ap242_step(ap_model)
    var pmi_rt: StepPmiReport = step_import_pmi_v6(ap_step)
    assert_true(pmi_rt.ok)
    assert_equal(pmi_rt.unit_name, "MILLIMETRE")
    _assert_near(pmi_rt.unit_scale_m, 0.001, 1.0e-12)
    assert_equal(len(pmi_rt.datums), 1)
    assert_equal(pmi_rt.datums[0].label, "A")
    assert_equal(len(pmi_rt.dimensions), 1)
    assert_equal(pmi_rt.dimensions[0].name, "BlockLen")
    _assert_near(pmi_rt.dimensions[0].value_mm, 80.0, 1.0e-9)
    _assert_near(pmi_rt.dimensions[0].value_m, 0.080, 1.0e-12)
    assert_equal(len(pmi_rt.tolerances), 2)
    assert_equal(pmi_rt.tolerances[0].kind, "FLATNESS_TOLERANCE")
    _assert_near(pmi_rt.tolerances[0].value_mm, 0.05, 1.0e-9)
    assert_equal(pmi_rt.tolerances[1].kind, "POSITION_TOLERANCE")
    _assert_near(pmi_rt.tolerances[1].value_mm, 0.12, 1.0e-9)
    assert_equal(len(pmi_rt.tolerances[1].datum_refs), 1)
    assert_equal(pmi_rt.tolerances[1].datum_refs[0], "A")

    # ------------------------------------------------------------------
    # 11c. Strict 80-Column IGES 5.3 Parser & B-Rep/NURBS Importer
    # ------------------------------------------------------------------
    # (i) Inch IGES (unit_flag=1): 124 (rot +90 deg Z + trans (10,20,5) in),
    #     110 Line, 100 Arc, 126 Rational NURBS Curve, 128 Parabolic Dome Surface, 144 Trimmed Surface
    var b1 = _Iges80Builder()
    b1.add_start("FLINT IGES 5.3 INCH NURBS + TRANSFORM + TRIMMED SURFACE TEST")
    b1.add_global(
        "1H,,1H;,8HFLINT_IN,12Hinch_test.igs,5HFLINT,5H1.3.0,"
        + "32,38,6,308,15,8HFLINT_IN,1.0,1,2HIN,1,0.01,15H20261224.083000,"
        + "1.0E-7,100.0,5HFLINT,5HFLINT,11,0,15H20261224.083000;"
    )
    # 124: R = rot +90 deg Z [[0,-1,0],[1,0,0],[0,0,1]], T = (10, 20, 5) inches
    var xf_de = b1.add_entity(
        124,
        "124,0.0,-1.0,0.0,10.0,1.0,0.0,0.0,20.0,0.0,0.0,1.0,5.0",
        0,
        "00000000",
        "XFORM90",
    )
    # 110: Line (0,0,0) -> (4,0,0) in, transformed by xf_de
    _ = b1.add_entity(110, "110,0.0,0.0,0.0,4.0,0.0,0.0", xf_de, "00000000", "LINE1")
    # 100: Quarter-circle arc R=2 in Z=0 plane from (2,0) to (0,2), transformed by xf_de
    _ = b1.add_entity(100, "100,0.0,0.0,0.0,2.0,0.0,0.0,2.0", xf_de, "00000000", "ARC1")
    # 126: Rational degree-2 curve: ctrl pts (0,0,0),(2,2,0),(4,0,0), weights (1,0.5,1)
    _ = b1.add_entity(
        126,
        "126,2,2,1,0,0,0,0.0,0.0,0.0,1.0,1.0,1.0,1.0,0.5,1.0,"
        + "0.0,0.0,0.0,2.0,2.0,0.0,4.0,0.0,0.0,0.0,1.0,0.0,0.0,1.0",
        xf_de,
        "00000000",
        "NCURV1",
    )
    # 128: Degree (2,2) parabolic dome P(i,j)=(i, 2*j, z_ij), z=[[0,2,0],[2,4,2],[0,2,0]]
    #      IGES U-fastest ordering: j=0 (i=0,1,2), j=1 (i=0,1,2), j=2 (i=0,1,2)
    var dome_de = b1.add_entity(
        128,
        "128,2,2,2,2,0,0,1,0,0,"
        + "0.0,0.0,0.0,1.0,1.0,1.0,0.0,0.0,0.0,1.0,1.0,1.0,"
        + "1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,"
        + "0.0,0.0,0.0,1.0,0.0,2.0,2.0,0.0,0.0,"
        + "0.0,2.0,2.0,1.0,2.0,4.0,2.0,2.0,2.0,"
        + "0.0,4.0,0.0,1.0,4.0,2.0,2.0,4.0,0.0,"
        + "0.0,1.0,0.0,1.0",
        xf_de,
        "00000000",
        "DOME128",
    )
    # 2D UV trim loop [0.1, 0.9] x [0.1, 0.9] on dome_de via 4x 110 + 102 + 142 + 144
    var uv0 = b1.add_entity(110, "110,0.1,0.1,0.0,0.9,0.1,0.0", 0, "00010500", "UV0")
    var uv1 = b1.add_entity(110, "110,0.9,0.1,0.0,0.9,0.9,0.0", 0, "00010500", "UV1")
    var uv2 = b1.add_entity(110, "110,0.9,0.9,0.0,0.1,0.9,0.0", 0, "00010500", "UV2")
    var uv3 = b1.add_entity(110, "110,0.1,0.9,0.0,0.1,0.1,0.0", 0, "00010500", "UV3")
    var comp_de = b1.add_entity(
        102,
        "102,4," + String(uv0) + "," + String(uv1) + "," + String(uv2) + "," + String(uv3),
        0,
        "00010500",
        "COMP102",
    )
    var c142_de = b1.add_entity(
        142, "142,0," + String(dome_de) + "," + String(comp_de) + ",0,1", 0, "00010000", "CRV142"
    )
    _ = b1.add_entity(
        144, "144," + String(dome_de) + ",1,0," + String(c142_de), 0, "00000000", "TRIM144"
    )
    # 120 Surface of Revolution (Z-axis line + parallel line at x=3, z in [0,4], SA=0, TA=pi)
    var rev_ax = b1.add_entity(110, "110,0.0,0.0,0.0,0.0,0.0,10.0", 0, "00010000", "REVAX")
    var rev_gen = b1.add_entity(110, "110,3.0,0.0,0.0,3.0,0.0,4.0", 0, "00010000", "REVGEN")
    _ = b1.add_entity(
        120,
        "120," + String(rev_ax) + "," + String(rev_gen) + ",0.0,3.14159265358979323846",
        0,
        "00000000",
        "REV120",
    )
    # 122 Tabulated Cylinder (line (0,0,0)->(2,0,0) extruded along +Z by 5 in)
    var tab_dir = b1.add_entity(110, "110,0.0,0.0,0.0,2.0,0.0,0.0", 0, "00010000", "TABDIR")
    _ = b1.add_entity(
        122, "122," + String(tab_dir) + ",0.0,0.0,5.0", 0, "00000000", "TAB122"
    )

    var iges_in: IgesImportResult = iges_import_v6(b1.finish())
    assert_true(iges_in.ok)
    assert_equal(iges_in.unit_flag, 1)
    assert_equal(iges_in.unit_name, "INCH")
    _assert_near(iges_in.unit_scale_m, 0.0254, 1.0e-12)
    assert_equal(iges_in.transforms, 1)
    assert_equal(iges_in.lines, 4)
    assert_equal(iges_in.arcs, 1)
    assert_equal(iges_in.nurbs_curves, 1)
    assert_equal(iges_in.nurbs_surfaces, 1)
    assert_equal(iges_in.revolved_surfaces, 1)
    assert_equal(iges_in.extruded_surfaces, 1)
    assert_equal(iges_in.trimmed_surfaces, 1)
    assert_equal(len(iges_in.curves), 6)
    assert_equal(len(iges_in.surfaces), 3)
    assert_equal(len(iges_in.solids), 1)

    var inch = 0.0254
    # Exact transformed evaluation on 110 Line end (t=1): local (4,0,0) -> (10,24,5)*inch
    var lp1 = iges_in.curves[0].eval_point(1.0)
    _assert_near(lp1.x, 10.0 * inch, 1.0e-9)
    _assert_near(lp1.y, 24.0 * inch, 1.0e-9)
    _assert_near(lp1.z, 5.0 * inch, 1.0e-9)

    # Exact transformed evaluation on 100 Arc midpoint (t=0.5): local (sqrt(2),sqrt(2),0)
    var sq2 = sqrt(2.0)
    var apm = iges_in.curves[1].eval_point(0.5)
    _assert_near(apm.x, (-sq2 + 10.0) * inch, 1.0e-9)
    _assert_near(apm.y, (sq2 + 20.0) * inch, 1.0e-9)
    _assert_near(apm.z, 5.0 * inch, 1.0e-9)

    # Exact transformed evaluation on 126 Rational NURBS Curve at t=0.5: local (2.0, 2/3, 0)
    var ncm = iges_in.curves[2].eval_point(0.5)
    _assert_near(ncm.x, (-(2.0 / 3.0) + 10.0) * inch, 1.0e-9)
    _assert_near(ncm.y, (2.0 + 20.0) * inch, 1.0e-9)
    _assert_near(ncm.z, 5.0 * inch, 1.0e-9)

    # Exact transformed evaluation on 128 Parabolic Dome at asymmetric (u=0.25, v=0.75):
    # local = (0.5, 3.0, 1.5) -> transformed ((-3+10)*in, (0.5+20)*in, (1.5+5)*in)
    var nsp = iges_in.surfaces[0].eval_point(0.25, 0.75)
    _assert_near(nsp.x, 7.0 * inch, 1.0e-9)
    _assert_near(nsp.y, 20.5 * inch, 1.0e-9)
    _assert_near(nsp.z, 6.5 * inch, 1.0e-9)

    # Exact evaluation on 120 Surface of Revolution at u=pi/2, v=0.5 -> (0, 3, 2) in
    var rev_p = iges_in.surfaces[1].eval_point(0.5 * 3.14159265358979323846, 0.5)
    _assert_near(rev_p.x, 0.0, 1.0e-9)
    _assert_near(rev_p.y, 3.0 * inch, 1.0e-9)
    _assert_near(rev_p.z, 2.0 * inch, 1.0e-9)

    # Exact evaluation on 122 Tabulated Cylinder at u=0.5, v=0.5 -> (1, 0, 2.5) in
    var tab_p = iges_in.surfaces[2].eval_point(0.5, 0.5)
    _assert_near(tab_p.x, 1.0 * inch, 1.0e-9)
    _assert_near(tab_p.y, 0.0, 1.0e-9)
    _assert_near(tab_p.z, 2.5 * inch, 1.0e-9)

    # (ii) Millimetre IGES (unit_flag=2): closed 6-face trimmed box [0,100]x[0,60]x[0,40] mm
    #      -> stitched into a live watertight TrimmedBRepSolid (open=0, nm=0, vol=0.00024 m^3)
    var b2 = _Iges80Builder()
    b2.add_start("FLINT IGES 5.3 MILLIMETRE 6-FACE CLOSED TRIMMED BOX SOLID")
    b2.add_global(
        "1H,,1H;,8HFLINT_MM,10Hmm_box.igs,5HFLINT,5H1.3.0,"
        + "32,38,6,308,15,8HFLINT_MM,1.0,2,2HMM,1,0.01,15H20261224.083000,"
        + "1.0E-6,200.0,5HFLINT,5HFLINT,11,0,15H20261224.083000;"
    )
    var c000 = Vec3d(0.0, 0.0, 0.0)
    var c100 = Vec3d(100.0, 0.0, 0.0)
    var c110 = Vec3d(100.0, 60.0, 0.0)
    var c010 = Vec3d(0.0, 60.0, 0.0)
    var c001 = Vec3d(0.0, 0.0, 40.0)
    var c101 = Vec3d(100.0, 0.0, 40.0)
    var c111 = Vec3d(100.0, 60.0, 40.0)
    var c011 = Vec3d(0.0, 60.0, 40.0)
    # Emit all 6 faces (deliberately mixed local patch orientations to exercise BFS stitching!)
    _ = _iges_emit_bilinear_patch(b2, c000, c100, c010, c110, "ZMIN")
    _ = _iges_emit_bilinear_patch(b2, c001, c101, c011, c111, "ZMAX")
    _ = _iges_emit_bilinear_patch(b2, c000, c100, c001, c101, "YMIN")
    _ = _iges_emit_bilinear_patch(b2, c010, c110, c011, c111, "YMAX")
    _ = _iges_emit_bilinear_patch(b2, c000, c010, c001, c011, "XMIN")
    _ = _iges_emit_bilinear_patch(b2, c100, c110, c101, c111, "XMAX")

    var iges_mm: IgesImportResult = iges_import_v6(b2.finish())
    assert_true(iges_mm.ok)
    assert_equal(iges_mm.unit_flag, 2)
    assert_equal(iges_mm.unit_name, "MM")
    _assert_near(iges_mm.unit_scale_m, 0.001, 1.0e-12)
    assert_equal(iges_mm.nurbs_surfaces, 6)
    assert_equal(iges_mm.trimmed_surfaces, 6)
    assert_equal(len(iges_mm.solids), 1)

    var mm_solid = iges_mm.solids[0].copy()
    assert_equal(len(mm_solid.faces), 6)
    var mm_mesh = tessellate_trimmed_brep_watertight(mm_solid, 0.002)
    assert_true(mm_mesh.is_watertight)
    assert_equal(mm_mesh.open_edges, 0)
    assert_equal(mm_mesh.non_manifold_edges, 0)
    var exp_mm_vol = 0.100 * 0.060 * 0.040
    _assert_near(mm_mesh.volume, exp_mm_vol, 1.0e-7)
    _assert_near(mm_solid.aabb_min.x, 0.0, 1.0e-6)
    _assert_near(mm_solid.aabb_max.x, 0.100, 1.0e-6)
    _assert_near(mm_solid.aabb_max.y, 0.060, 1.0e-6)
    _assert_near(mm_solid.aabb_max.z, 0.040, 1.0e-6)

    print(
        "[PASS] Test 11: R7-C Bezier SVG HLR + STEP AP242 PMI + IGES 5.3 Importer"
        + " (bc_cubics=" + String(bez_bc.visible_cubics) + "/" + String(bez_bc.hidden_cubics)
        + ", bc_err=" + String(bez_bc.max_fit_error)
        + ", bc_comp=" + String(bc_comp) + "x"
        + "; sp_cubics=" + String(bez_sp.visible_cubics)
        + ", sp_err=" + String(bez_sp.max_fit_error)
        + ", sp_comp=" + String(sp_comp) + "x"
        + "; pmi_in=" + String(len(pmi_in.datums)) + "D/" + String(len(pmi_in.dimensions)) + "Dim/" + String(len(pmi_in.tolerances)) + "Tol"
        + ", pmi_rt=" + String(len(pmi_rt.datums)) + "D/" + String(len(pmi_rt.dimensions)) + "Dim/" + String(len(pmi_rt.tolerances)) + "Tol"
        + "; iges_mm_vol=" + String(mm_mesh.volume)
        + ", open=" + String(mm_mesh.open_edges)
        + ", nm=" + String(mm_mesh.non_manifold_edges)
        + ")"
    )


def main() raises:
    print("=== Flint v6 Engineer 3: HLR Blueprints, ShapeFix Healing & Commercial STEP ===")
    test_hlr_hollow_plate_and_svg()
    test_shapefix_heal_corrupted_box()
    test_commercial_step_v6_parser()
    test_nist_caxif_occt_ap242_torture()
    test_solidworks_inch_assembly_torture()
    test_commercial_step_assembly_to_trimmed_brep()
    test_curved_analytic_hlr_on_trimmed_brep()
    test_step_assembly_hole_order_multilevel_voids()
    test_curved_hlr_thin_wall_and_self_occlusion()
    test_step_exotic_surfaces_mapped_item_and_mixed_units()
    test_r7c_bezier_svg_pmi_and_iges53()
    print("=== ALL ENGINEER 3 TESTS PASSED ===")
