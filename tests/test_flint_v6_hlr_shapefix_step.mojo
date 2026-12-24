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
    HLR_HIDDEN,
    HLR_VISIBLE,
    compute_curved_hlr_v6,
    compute_hlr_projection,
    export_hlr_svg,
    import_commercial_step_assembly_v6,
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


def main() raises:
    print("=== Flint v6 Engineer 3: HLR Blueprints, ShapeFix Healing & Commercial STEP ===")
    test_hlr_hollow_plate_and_svg()
    test_shapefix_heal_corrupted_box()
    test_commercial_step_v6_parser()
    test_nist_caxif_occt_ap242_torture()
    test_solidworks_inch_assembly_torture()
    test_commercial_step_assembly_to_trimmed_brep()
    test_curved_analytic_hlr_on_trimmed_brep()
    print("=== ALL ENGINEER 3 TESTS PASSED ===")
