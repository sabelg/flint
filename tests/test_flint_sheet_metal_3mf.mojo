"""Track M1 Verification Suite — Parametric Sheet Metal Engine & Multi-Part/Multi-Color `.3mf` Slicer Format."""

from std.collections import List
from std.math import abs, cos, max, sin, tan
from std.testing import assert_equal, assert_true
from flint.procedural.brep_boolean_v6 import make_trimmed_extrude, make_trimmed_revolve
from flint.procedural.dxf import DXF_CIRCLE, DXF_LINE, DXF_TEXT, parse_dxf
from flint.procedural.format_3mf import (
    ThreeMfBuildItem,
    ThreeMfModel,
    export_3mf_v6,
    import_3mf_v6,
    sheet_metal_to_3mf_mesh,
    trimmed_solid_to_3mf_mesh,
)
from flint.procedural.geom_kernel import Vec2d
from flint.procedural.sheet_metal import (
    EDGE_NEG_X,
    EDGE_NEG_Y,
    EDGE_POS_X,
    EDGE_POS_Y,
    SM_DEG2RAD,
    SheetMetalPart,
    SheetMetalSpec,
    bend_allowance_mm,
    bend_deduction_mm,
    build_sheet_metal_3d_v6,
    export_flat_pattern_dxf,
    outside_setback_mm,
    unfold_sheet_metal_flat_v6,
)


def _str_contains(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    var hl = len(hb)
    var nl = len(nb)
    if nl == 0:
        return True
    if nl > hl:
        return False
    for i in range(hl - nl + 1):
        var ok = True
        for j in range(nl):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def test_sheet_metal_k_factor_continuous_unfold_and_dxf() raises:
    print("=== Test 1: Sheet Metal K-Factor Math, Continuous Unfold & CNC DXF ===")

    # 1. Exact closed-form ANSI/DIN bend math verification (< 1e-12)
    var t = 2.0
    var r_in = 3.0
    var k = 0.42

    var ba_90 = bend_allowance_mm(90.0, r_in, t, k)
    var ossb_90 = outside_setback_mm(90.0, r_in, t)
    var bd_90 = bend_deduction_mm(90.0, r_in, t, k)
    var exp_ba_90 = (90.0 * SM_DEG2RAD) * (r_in + k * t)
    var exp_ossb_90 = (r_in + t) * tan(45.0 * SM_DEG2RAD)
    var exp_bd_90 = 2.0 * exp_ossb_90 - exp_ba_90

    assert_true(abs(ba_90 - exp_ba_90) < 1.0e-12)
    assert_true(abs(ossb_90 - exp_ossb_90) < 1.0e-12)
    assert_true(abs(bd_90 - exp_bd_90) < 1.0e-12)

    var ba_60 = bend_allowance_mm(60.0, r_in, t, k)
    var bd_60 = bend_deduction_mm(60.0, r_in, t, k)
    var exp_ba_60 = (60.0 * SM_DEG2RAD) * (r_in + k * t)
    var exp_bd_60 = 2.0 * (r_in + t) * tan(30.0 * SM_DEG2RAD) - exp_ba_60
    assert_true(abs(ba_60 - exp_ba_60) < 1.0e-12)
    assert_true(abs(bd_60 - exp_bd_60) < 1.0e-12)

    var ba_m45 = bend_allowance_mm(-45.0, r_in, t, k)
    var bd_m45 = bend_deduction_mm(-45.0, r_in, t, k)
    var exp_ba_45 = (45.0 * SM_DEG2RAD) * (r_in + k * t)
    var exp_bd_45 = 2.0 * (r_in + t) * tan(22.5 * SM_DEG2RAD) - exp_ba_45
    assert_true(abs(ba_m45 - exp_ba_45) < 1.0e-12)
    assert_true(abs(bd_m45 - exp_bd_45) < 1.0e-12)

    print(
        "  Bend math: BA_90=", ba_90, "mm, OSSB_90=", ossb_90,
        "mm, BD_90=", bd_90, "mm, BD_60=", bd_60, "mm, BD_-45=", bd_m45, "mm"
    )

    # 2. Build 4-wall electronics U-enclosure (120 x 80 mm base, 4 flanges of 35 mm at 90, 90, 60, -45 deg)
    var spec = SheetMetalSpec(thickness_mm=t, bend_radius_mm=r_in, k_factor=k)
    var part = SheetMetalPart(spec)
    var base_idx = part.add_base_flange(120.0, 80.0)
    var f_py = part.add_edge_flange(EDGE_POS_Y, 35.0, 90.0)
    var _f_ny = part.add_edge_flange(EDGE_NEG_Y, 35.0, 90.0)
    var _f_px = part.add_edge_flange(EDGE_POS_X, 35.0, 60.0)
    var _f_nx = part.add_edge_flange(EDGE_NEG_X, 35.0, -45.0)

    # 2 mounting holes on base + 1 hole on bent +Y flange
    part.add_hole(base_idx, -30.0, 0.0, 4.0)
    part.add_hole(base_idx, 30.0, 0.0, 4.0)
    part.add_hole(f_py, 0.0, 15.0, 5.0)

    # 3. Continuous fold at fold_t = 1.0, 0.5, 0.0
    var sm_100 = build_sheet_metal_3d_v6(part, fold_t=1.0, bend_segs=8)
    var sm_050 = build_sheet_metal_3d_v6(part, fold_t=0.5, bend_segs=8)
    var sm_000 = build_sheet_metal_3d_v6(part, fold_t=0.0, bend_segs=8)

    assert_equal(sm_100.open_edges, 0)
    assert_equal(sm_100.non_manifold, 0)
    assert_true(sm_100.is_watertight)
    assert_true(sm_100.volume_mm3 > 10000.0)

    assert_equal(sm_050.open_edges, 0)
    assert_equal(sm_050.non_manifold, 0)
    assert_true(sm_050.is_watertight)
    assert_true(sm_050.volume_mm3 > 10000.0)

    assert_equal(sm_000.open_edges, 0)
    assert_equal(sm_000.non_manifold, 0)
    assert_true(sm_000.is_watertight)
    assert_true(sm_000.volume_mm3 > 10000.0)

    # Exact outer height at fold_t=1.0 for 90 deg walls (35.0 mm) & flat thickness at fold_t=0.0 (2.0 mm)
    assert_true(abs(sm_100.aabb_max.z - 35.0) < 1.0e-6)
    assert_true(abs((sm_000.aabb_max.z - sm_000.aabb_min.z) - t) < 1.0e-9)

    # Neutral-axis area conservation across all 3 fold states (< 0.5%)
    var err_100_000 = abs(sm_100.neutral_area_mm2 - sm_000.neutral_area_mm2) / sm_000.neutral_area_mm2
    var err_050_000 = abs(sm_050.neutral_area_mm2 - sm_000.neutral_area_mm2) / sm_000.neutral_area_mm2
    assert_true(err_100_000 < 0.005)
    assert_true(err_050_000 < 0.005)

    print(
        "  fold_t=1.0: verts=", len(sm_100.verts), "tris=", len(sm_100.tris),
        "open=", sm_100.open_edges, "nm=", sm_100.non_manifold,
        "neutral_area=", sm_100.neutral_area_mm2, "mm2, vol=", sm_100.volume_mm3, "mm3"
    )
    print(
        "  fold_t=0.5: open=", sm_050.open_edges, "nm=", sm_050.non_manifold,
        "neutral_area=", sm_050.neutral_area_mm2, "mm2, area_drift=", err_050_000 * 100.0, "%"
    )
    print(
        "  fold_t=0.0: open=", sm_000.open_edges, "nm=", sm_000.non_manifold,
        "neutral_area=", sm_000.neutral_area_mm2, "mm2, area_drift_100=", err_100_000 * 100.0, "%"
    )

    # 4. Unfold flat pattern & verify exact dimensions, holes, bend lines, and CNC DXF
    var flat = unfold_sheet_metal_flat_v6(part)
    assert_equal(len(flat.bend_lines), 4)
    assert_equal(len(flat.holes), 3)

    var exp_flat_h = 80.0 + 2.0 * 35.0 - 2.0 * bd_90
    var exp_flat_w = 120.0 + 35.0 + 35.0 - bd_60 - bd_m45
    assert_true(abs(flat.flat_height_mm - exp_flat_h) < 1.0e-9)
    assert_true(abs(flat.flat_width_mm - exp_flat_w) < 1.0e-9)

    # Verify fold_t=0.0 3D AABB matches exact flat pattern extents!
    assert_true(abs((sm_000.aabb_max.x - sm_000.aabb_min.x) - flat.flat_width_mm) < 1.0e-6)
    assert_true(abs((sm_000.aabb_max.y - sm_000.aabb_min.y) - flat.flat_height_mm) < 1.0e-6)

    # Verify unfolded flange hole position uses exact BA: y = (40 - OSSB_90) + BA_90 + 15.0
    var found_flange_hole = False
    var ossb_60 = outside_setback_mm(60.0, r_in, t)
    var ossb_m45 = outside_setback_mm(-45.0, r_in, t)
    var exp_hole_x = 0.5 * (ossb_m45 - ossb_60)
    var exp_hole_y = (40.0 - ossb_90) + ba_90 + 15.0
    for i in range(len(flat.holes)):
        if flat.holes[i].source_flange_idx == f_py:
            found_flange_hole = True
            assert_true(abs(flat.holes[i].center.u - exp_hole_x) < 1.0e-9)
            assert_true(abs(flat.holes[i].center.v - exp_hole_y) < 1.0e-9)
            assert_true(abs(flat.holes[i].radius_mm - 5.0) < 1.0e-9)
    assert_true(found_flange_hole)

    # Verify 3 UP bends and 1 DOWN bend
    var n_up = 0
    var n_down = 0
    for i in range(len(flat.bend_lines)):
        if flat.bend_lines[i].direction == "UP":
            n_up += 1
        elif flat.bend_lines[i].direction == "DOWN":
            n_down += 1
    assert_equal(n_up, 3)
    assert_equal(n_down, 1)

    # Export & verify ASCII DXF via flint.procedural.dxf.parse_dxf
    var dxf_text = export_flat_pattern_dxf(flat, "u_enclosure_flat")
    assert_true(_str_contains(dxf_text, "CUT_OUTER"))
    assert_true(_str_contains(dxf_text, "CUT_HOLES"))
    assert_true(_str_contains(dxf_text, "BEND_LINES"))
    assert_true(_str_contains(dxf_text, "EOF"))

    var parsed = parse_dxf(dxf_text, "u_enclosure_flat")
    var dxf_lines = 0
    var dxf_circles = 0
    var dxf_texts = 0
    for i in range(len(parsed.entities)):
        var knd = parsed.entities[i].kind
        if knd == DXF_LINE:
            dxf_lines += 1
        elif knd == DXF_CIRCLE:
            dxf_circles += 1
        elif knd == DXF_TEXT:
            dxf_texts += 1
    assert_equal(dxf_circles, 3)
    assert_equal(dxf_texts, 4)
    assert_true(dxf_lines >= len(flat.outer_contour) + 4)

    print(
        "  Flat pattern: W=", flat.flat_width_mm, "mm (exp ", exp_flat_w,
        "), H=", flat.flat_height_mm, "mm (exp ", exp_flat_h,
        "), bends=", len(flat.bend_lines), ", holes=", len(flat.holes),
        ", DXF entities=", len(parsed.entities),
        " (lines=", dxf_lines, ", circles=", dxf_circles, ", texts=", dxf_texts, ")"
    )

    # 5. Edge case check: 2-flange inset bracket (120 deg UP + -35 deg DOWN, inset=6.0 mm)
    var b_part = SheetMetalPart(spec)
    _ = b_part.add_base_flange(90.0, 60.0)
    _ = b_part.add_edge_flange(EDGE_POS_Y, 28.0, 120.0, inset_mm=6.0)
    _ = b_part.add_edge_flange(EDGE_POS_X, 24.0, -35.0, inset_mm=4.0)
    var b_sm = build_sheet_metal_3d_v6(b_part, fold_t=1.0, bend_segs=8)
    assert_equal(b_sm.open_edges, 0)
    assert_equal(b_sm.non_manifold, 0)
    assert_true(b_sm.is_watertight)
    var b_flat = unfold_sheet_metal_flat_v6(b_part)
    assert_equal(len(b_flat.bend_lines), 2)

    print("  [PASS] Test 1")


def test_3mf_multipart_multicolor_instanced_roundtrip() raises:
    print("=== Test 2: .3mf Multi-Part / Multi-Color / Instanced Export & Lossless Round-Trip ===")

    # Solid 1: Folded 4-wall sheet-metal enclosure
    var spec = SheetMetalSpec(thickness_mm=2.0, bend_radius_mm=3.0, k_factor=0.42)
    var part = SheetMetalPart(spec)
    var base_idx = part.add_base_flange(120.0, 80.0)
    var f_py = part.add_edge_flange(EDGE_POS_Y, 35.0, 90.0)
    var _f_ny = part.add_edge_flange(EDGE_NEG_Y, 35.0, 90.0)
    var _f_px = part.add_edge_flange(EDGE_POS_X, 35.0, 60.0)
    var _f_nx = part.add_edge_flange(EDGE_NEG_X, 35.0, -45.0)
    part.add_hole(base_idx, -30.0, 0.0, 4.0)
    part.add_hole(base_idx, 30.0, 0.0, 4.0)
    part.add_hole(f_py, 0.0, 15.0, 5.0)
    var sm_folded = build_sheet_metal_3d_v6(part, fold_t=1.0, bend_segs=8)

    # Solid 2: Bored cylinder collar (hollow bushing) from TrimmedBRepSolid via make_trimmed_revolve
    var collar_prof = List[Vec2d]()
    collar_prof.append(Vec2d(6.0, 0.0))
    collar_prof.append(Vec2d(12.0, 0.0))
    collar_prof.append(Vec2d(12.0, 14.0))
    collar_prof.append(Vec2d(6.0, 14.0))
    var collar_solid = make_trimmed_revolve(collar_prof)

    # Solid 3: Hex bolt prism from TrimmedBRepSolid via make_trimmed_extrude
    var hex_prof = List[Vec2d]()
    var hex_r = 5.0
    for i in range(6):
        var a = Float64(i) * 60.0 * SM_DEG2RAD
        hex_prof.append(Vec2d(cos(a) * hex_r, sin(a) * hex_r))
    var bolt_solid = make_trimmed_extrude(hex_prof, 12.0)

    # Build multi-part / multi-color / instanced ThreeMfModel
    var model = ThreeMfModel("millimeter")
    var mat_blue = model.add_material("AnodizedBlue", "#2563EB")
    var mat_red = model.add_material("CollarCrimson", "#DC2626")
    var mat_amber = model.add_material("BrassAmber", "#F59E0B")

    var id_enc = model.add_mesh(sheet_metal_to_3mf_mesh(2, "SheetMetalEnclosure", sm_folded, mat_blue))
    var id_col = model.add_mesh(trimmed_solid_to_3mf_mesh(3, "BoredCollar", collar_solid, mat_red, 0.25))
    var id_bolt = model.add_mesh(trimmed_solid_to_3mf_mesh(4, "HexBoltM6", bolt_solid, mat_amber, 0.25))

    # 6 placed <build><item> instances: 1 enclosure + 1 collar + 4 instanced bolts sharing 1 mesh object!
    model.add_item(ThreeMfBuildItem.identity(id_enc))
    model.add_item(ThreeMfBuildItem.translated(id_col, 0.0, 0.0, 2.0))
    model.add_item(ThreeMfBuildItem.from_rot_z_trans(id_bolt, 0.0, -30.0, 0.0, 2.0))
    model.add_item(ThreeMfBuildItem.from_rot_z_trans(id_bolt, 30.0, 30.0, 0.0, 2.0))
    model.add_item(ThreeMfBuildItem.from_rot_z_trans(id_bolt, 60.0, -45.0, 22.5, 2.0))
    model.add_item(ThreeMfBuildItem.from_rot_z_trans(id_bolt, 90.0, 45.0, -22.5, 2.0))

    # Export to Pure-Mojo OPC PKZIP .3mf bytes
    var zip_bytes = export_3mf_v6(model)
    assert_true(len(zip_bytes) > 256)
    # Verify PKZIP local file header magic PK\x03\x04
    assert_equal(Int(zip_bytes[0]), 0x50)
    assert_equal(Int(zip_bytes[1]), 0x4B)
    assert_equal(Int(zip_bytes[2]), 0x03)
    assert_equal(Int(zip_bytes[3]), 0x04)

    # Re-import and verify lossless round-trip
    var imp = import_3mf_v6(zip_bytes)
    assert_equal(imp.unit, "millimeter")
    assert_equal(len(imp.materials), 3)
    assert_equal(imp.materials[0].name, "AnodizedBlue")
    assert_equal(imp.materials[0].hex_color, "#2563EB")
    assert_equal(imp.materials[1].name, "CollarCrimson")
    assert_equal(imp.materials[1].hex_color, "#DC2626")
    assert_equal(imp.materials[2].name, "BrassAmber")
    assert_equal(imp.materials[2].hex_color, "#F59E0B")

    assert_equal(len(imp.meshes), 3)
    var total_verts = 0
    var total_tris = 0
    var max_vertex_err: Float64 = 0.0
    for mi in range(3):
        assert_equal(imp.meshes[mi].id, model.meshes[mi].id)
        assert_equal(imp.meshes[mi].name, model.meshes[mi].name)
        assert_equal(imp.meshes[mi].mat_idx, model.meshes[mi].mat_idx)
        assert_equal(len(imp.meshes[mi].verts), len(model.meshes[mi].verts))
        assert_equal(len(imp.meshes[mi].tris), len(model.meshes[mi].tris))
        assert_true(len(imp.meshes[mi].verts) > 0)
        assert_true(len(imp.meshes[mi].tris) > 0)
        total_verts += len(imp.meshes[mi].verts)
        total_tris += len(imp.meshes[mi].tris)

        for vi in range(len(model.meshes[mi].verts)):
            var a = model.meshes[mi].verts[vi]
            var b = imp.meshes[mi].verts[vi]
            max_vertex_err = max(max_vertex_err, abs(a.x - b.x))
            max_vertex_err = max(max_vertex_err, abs(a.y - b.y))
            max_vertex_err = max(max_vertex_err, abs(a.z - b.z))

        for ti in range(len(model.meshes[mi].tris)):
            assert_equal(imp.meshes[mi].tris[ti][0], model.meshes[mi].tris[ti][0])
            assert_equal(imp.meshes[mi].tris[ti][1], model.meshes[mi].tris[ti][1])
            assert_equal(imp.meshes[mi].tris[ti][2], model.meshes[mi].tris[ti][2])

    assert_equal(len(imp.items), 6)
    var bolt_instances = 0
    var max_transform_err: Float64 = 0.0
    for ii in range(6):
        assert_equal(imp.items[ii].object_id, model.items[ii].object_id)
        if imp.items[ii].object_id == id_bolt:
            bolt_instances += 1
        assert_equal(len(imp.items[ii].transform_12), 12)
        for k in range(12):
            max_transform_err = max(
                max_transform_err,
                abs(imp.items[ii].transform_12[k] - model.items[ii].transform_12[k]),
            )

    assert_equal(bolt_instances, 4)
    assert_true(max_vertex_err < 1.0e-5)
    assert_true(max_transform_err < 1.0e-6)

    print(
        "  .3mf archive: ", len(zip_bytes), "bytes (PKZIP DEFLATE), materials=", len(imp.materials),
        ", unique_meshes=", len(imp.meshes), " (", total_verts, " verts, ", total_tris, " tris)",
        ", build_items=", len(imp.items), " (bolt_instances=", bolt_instances, ")",
        ", max_vertex_err=", max_vertex_err, ", max_transform_err=", max_transform_err
    )
    print("  [PASS] Test 2")


def main() raises:
    test_sheet_metal_k_factor_continuous_unfold_and_dxf()
    test_3mf_multipart_multicolor_instanced_roundtrip()
    print("=== ALL TRACK M1 SHEET METAL + .3MF TESTS PASSED ===")
