"""Verification Suite for Track M2: Kinematic Assembly Joints, SVG 2D Sketch Importer & Pure-Mojo Vector PDF 1.4 Drawing Pack."""

from std.math import abs, asin, sqrt
from std.testing import assert_equal, assert_true

from flint.platform.os import write_bytes
from flint.procedural.brep import Vec3d
from flint.procedural.brep_boolean_v6 import (
    BOOL_SUBTRACT,
    brep_boolean_curved,
    make_trimmed_box,
    make_trimmed_cylinder,
)
from flint.procedural.cad_joints import (
    build_double_wishbone_suspension_v6,
    build_gear_rack_train_v6,
    suspension_camber_deg,
    suspension_damper_compression_m,
    suspension_wheel_travel_m,
)
from flint.procedural.drawing_pdf import (
    export_drawing_pdf_v6,
    svg_extrude_solid_v6,
    svg_import_sketch_v6,
)
from flint.procedural.geom_kernel import GEOM_PI


def _bytes_contain_at(
    data: List[UInt8], offset: Int, needle: String
) -> Bool:
    var nb = needle.as_bytes()
    var nlen = len(nb)
    if offset < 0 or offset + nlen > len(data):
        return False
    for i in range(nlen):
        if data[offset + i] != nb[i]:
            return False
    return True


def _str_contains(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    var hlen = len(hb)
    var nlen = len(nb)
    if nlen == 0:
        return True
    if nlen > hlen:
        return False
    for i in range(hlen - nlen + 1):
        var ok = True
        for j in range(nlen):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _parse_int_slice(data: List[UInt8], start: Int, end: Int) -> Int:
    var val = 0
    for i in range(start, end):
        var c = Int(data[i])
        if c >= 48 and c <= 57:
            val = val * 10 + (c - 48)
    return val


def test_1_double_wishbone_and_gear_rack() raises:
    print("[Test 1] Double-Wishbone Suspension & Gear+Rack Kinematics...")
    var susp = build_double_wishbone_suspension_v6()
    var q_60 = asin(0.060 / 0.240)  # exact ±60 mm wheel travel (~±14.478 deg)

    # Sweep across 21 wheel-travel stations (-60 mm .. +60 mm)
    var sweep = susp.check_sweep_collisions(1, -q_60, q_60, 21, True)
    assert_true(sweep.all_converged, "All 21 suspension stations must converge")
    assert_true(
        sweep.max_loop_residual < 1.0e-9,
        "Max closed-loop residual must be < 1e-9 m",
    )
    assert_equal(sweep.collision_pairs, 0)
    assert_true(sweep.min_clearance > 0.0, "Minimum clearance must be positive")

    # Measure rebound (-60 mm), neutral (0 mm), bump (+60 mm)
    susp.set_joint(1, -q_60)
    var rep_reb = susp.solve_kinematics(48, 1.0e-12)
    assert_true(rep_reb.converged)
    var z_reb = suspension_wheel_travel_m(susp)
    var camb_reb = suspension_camber_deg(susp)
    var damp_reb = suspension_damper_compression_m(susp)

    susp.set_joint(1, 0.0)
    var rep_mid = susp.solve_kinematics(48, 1.0e-12)
    assert_true(rep_mid.converged)
    var z_mid = suspension_wheel_travel_m(susp)
    var camb_mid = suspension_camber_deg(susp)
    var damp_mid = suspension_damper_compression_m(susp)

    susp.set_joint(1, q_60)
    var rep_bmp = susp.solve_kinematics(48, 1.0e-12)
    assert_true(rep_bmp.converged)
    var z_bmp = suspension_wheel_travel_m(susp)
    var camb_bmp = suspension_camber_deg(susp)
    var damp_bmp = suspension_damper_compression_m(susp)

    # Wheel travel spans ~[-60 mm, +60 mm]
    assert_true(z_reb < -0.055 and z_reb > -0.066)
    assert_true(abs(z_mid) < 1.0e-4)
    assert_true(z_bmp > 0.055 and z_bmp < 0.066)

    # Realistic SLA negative camber gain in bump
    assert_true(
        camb_bmp < -1.0,
        "SLA suspension must exhibit negative camber in bump",
    )
    assert_true(
        camb_bmp < camb_mid - 1.0,
        "Camber must gain negative angle from neutral to bump",
    )
    assert_true(
        camb_reb > camb_bmp,
        "Rebound camber must be more positive than bump camber",
    )

    # Coilover damper compression matches arm motion
    assert_true(damp_reb < -0.020, "Damper must extend in rebound")
    assert_true(abs(damp_mid) < 1.0e-6, "Damper must be neutral at ride height")
    assert_true(damp_bmp > 0.020, "Damper must compress in bump")

    # Joint limit clamping test: drive LCA past +15 deg (+30 deg)
    var lim_15 = 15.0 * GEOM_PI / 180.0
    susp.set_joint(1, 30.0 * GEOM_PI / 180.0)
    var rep_clamp = susp.solve_kinematics(48, 1.0e-12)
    assert_true(rep_clamp.clamped_joints >= 1, "Over-driven LCA must clamp")
    assert_true(
        abs(susp.links[1].q_value - lim_15) < 1.0e-12,
        "LCA must clamp exactly to +15 deg",
    )
    assert_true(rep_clamp.max_loop_residual < 1.0e-9)

    # 2:1 Gear + Rack kinematic velocity ratio verification (< 1e-12)
    var ratio = 2.0
    var pitch_r = 0.025
    var gr = build_gear_rack_train_v6(ratio, pitch_r)
    var test_angles = List[Float64]()
    test_angles.append(0.75)
    test_angles.append(-1.25)
    test_angles.append(3.141592653589793)

    var max_ratio_err = 0.0
    for i in range(len(test_angles)):
        var qp = test_angles[i]
        gr.set_joint(1, qp)
        var gre = gr.solve_kinematics(16, 1.0e-12)
        assert_true(gre.converged)
        var qg = gr.links[2].q_value
        var qr = gr.links[3].q_value
        var err_g = abs(qg - ratio * qp)
        var err_r = abs(qr - pitch_r * qg)
        var err_x = abs(gr.links[3].world_pose.pos.x - (0.080 + qr))
        if err_g > max_ratio_err:
            max_ratio_err = err_g
        if err_r > max_ratio_err:
            max_ratio_err = err_r
        if err_x > max_ratio_err:
            max_ratio_err = err_x
        assert_true(err_g < 1.0e-12, "Gear ratio error must be < 1e-12")
        assert_true(err_r < 1.0e-12, "Rack linear pitch error must be < 1e-12")
        assert_true(err_x < 1.0e-12, "Rack world pose X must match pitch")

    print(
        "  PASS: 21-step sweep max_res="
        + String(sweep.max_loop_residual)
        + " m, collisions="
        + String(sweep.collision_pairs)
        + ", min_clearance="
        + String(sweep.min_clearance * 1000.0)
        + " mm, camber(reb/mid/bmp)="
        + String(camb_reb)
        + "/"
        + String(camb_mid)
        + "/"
        + String(camb_bmp)
        + " deg, damper(reb/bmp)="
        + String(damp_reb * 1000.0)
        + "/"
        + String(damp_bmp * 1000.0)
        + " mm, gear_rack_max_err="
        + String(max_ratio_err)
    )


def test_2_svg_import_extrude_brep() raises:
    print("[Test 2] SVG 2D Path/Circle/Rect Import -> Watertight 3D B-Rep...")
    # 100 x 60 mm rounded flange plate with r=10 mm cubic Bezier corners
    # + 2 circular mounting holes (r=10 mm, r=6 mm) + 1 rectangular slot (16 x 10 mm)
    # kappa = 0.5522847498 * 10 = 5.522847498
    var svg = String(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        + "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"100\" height=\"60\">\n"
        + "  <path d=\"M 10 0 L 90 0"
        + " C 95.522847 0 100 4.477153 100 10"
        + " L 100 50"
        + " C 100 55.522847 95.522847 60 90 60"
        + " L 10 60"
        + " C 4.477153 60 0 55.522847 0 50"
        + " L 0 10"
        + " C 0 4.477153 4.477153 0 10 0 Z\" />\n"
        + "  <circle cx=\"22\" cy=\"30\" r=\"10\" />\n"
        + "  <circle cx=\"78\" cy=\"30\" r=\"6\" />\n"
        + "  <rect x=\"42\" y=\"25\" width=\"16\" height=\"10\" />\n"
        + "</svg>\n"
    )

    var sk = svg_import_sketch_v6(svg, 16, 64)
    assert_true(sk.ok, "SVG sketch parse must succeed")
    assert_equal(sk.outer_count, 1)
    assert_equal(sk.hole_count, 3)

    var ext = svg_extrude_solid_v6(svg, 0.001, 0.012, 16, 64)
    assert_true(ext.ok, "SVG extrusion must produce watertight positive solid")
    assert_equal(ext.outer_loops, 1)
    assert_equal(ext.hole_loops, 3)
    assert_equal(ext.open_edges, 0)
    assert_equal(ext.non_manifold, 0)

    # Exact analytic volume = (A_outer - A_holes) * h
    var a_outer_mm2 = 100.0 * 60.0 - (4.0 - GEOM_PI) * 10.0 * 10.0
    var a_holes_mm2 = (
        GEOM_PI * 10.0 * 10.0 + GEOM_PI * 6.0 * 6.0 + 16.0 * 10.0
    )
    var v_exact = (a_outer_mm2 - a_holes_mm2) * 1.0e-6 * 0.012
    var rel_err = abs(ext.volume - v_exact) / v_exact
    assert_true(
        rel_err < 0.005,
        "Extruded volume must match exact (A_outer - A_holes)*h within 0.5%",
    )

    print(
        "  PASS: outer="
        + String(ext.outer_loops)
        + ", holes="
        + String(ext.hole_loops)
        + ", open_edges="
        + String(ext.open_edges)
        + ", non_manifold="
        + String(ext.non_manifold)
        + ", vol="
        + String(ext.volume * 1.0e6)
        + " cm^3 (exact="
        + String(v_exact * 1.0e6)
        + " cm^3, rel_err="
        + String(rel_err * 100.0)
        + "%)"
    )


def test_3_vector_pdf_drawing_pack() raises:
    print("[Test 3] Pure-Mojo Vector PDF 1.4 Engineering Drawing Pack...")
    # Build bored mechanical flange: Box (100 x 60 x 16 mm) - 2 Cylinders (Dia 24.0 mm, Dia 14.0 mm)
    var box = make_trimmed_box(
        Vec3d(0.0, 0.0, 0.0), Vec3d(0.100, 0.060, 0.016)
    )
    var cyl1 = make_trimmed_cylinder(
        Vec3d(0.030, 0.030, -0.004), Vec3d(0.0, 0.0, 1.0), 0.012, 0.024
    )
    var cyl2 = make_trimmed_cylinder(
        Vec3d(0.074, 0.030, -0.004), Vec3d(0.0, 0.0, 1.0), 0.007, 0.024
    )

    var sub1 = brep_boolean_curved(box, cyl1, BOOL_SUBTRACT)
    var sub2 = brep_boolean_curved(sub1[0], cyl2, BOOL_SUBTRACT)
    var flange = sub2[0].copy()

    var pdf_res = export_drawing_pdf_v6(
        flange, "MOUNTING FLANGE V6", "FLINT-FLG-2414"
    )
    assert_true(pdf_res.ok, "PDF generation must succeed")
    assert_equal(pdf_res.holes_detected, 2)

    # Write sample PDF to build/flint_drawing_sample.pdf
    var pdf_bytes = pdf_res.pdf_bytes.copy()
    var wrote = write_bytes("build/flint_drawing_sample.pdf", pdf_bytes)
    assert_true(wrote, "Must write build/flint_drawing_sample.pdf")

    # 1. Header & EOF checks
    assert_true(
        _bytes_contain_at(pdf_bytes, 0, "%PDF-1.4\n"),
        "PDF must start with %PDF-1.4",
    )
    var total_len = len(pdf_bytes)
    assert_true(
        _bytes_contain_at(pdf_bytes, total_len - 6, "%%EOF\n"),
        "PDF must end with %%EOF",
    )

    # 2. Exact xref byte-offset verification against actual object byte positions!
    var startxref_pos = -1
    var marker = String("startxref\n")
    for p in range(total_len - 20):
        if _bytes_contain_at(pdf_bytes, p, marker):
            startxref_pos = p
    assert_true(startxref_pos > 0, "startxref must be present")
    var num_start = startxref_pos + marker.byte_length()
    var num_end = num_start
    while num_end < total_len and Int(pdf_bytes[num_end]) != 10:
        num_end += 1
    var xref_off = _parse_int_slice(pdf_bytes, num_start, num_end)
    assert_true(
        _bytes_contain_at(pdf_bytes, xref_off, "xref\n0 7\n"),
        "startxref must point directly to xref table",
    )

    var entry_pos = xref_off + String("xref\n0 7\n").byte_length()
    # Entry 0 (free head): 20 bytes "0000000000 65535 f \n"
    assert_true(
        _bytes_contain_at(pdf_bytes, entry_pos, "0000000000 65535 f \n"),
        "xref entry 0 must match 20-byte free header",
    )
    entry_pos += 20

    # Entries 1..6: each 20 bytes "oooooooooo 00000 n \n" matching exact "k 0 obj\n" byte offset
    for obj_id in range(1, 7):
        var obj_off = _parse_int_slice(pdf_bytes, entry_pos, entry_pos + 10)
        assert_true(
            _bytes_contain_at(pdf_bytes, entry_pos + 10, " 00000 n \n"),
            "xref entry must be exact 20-byte PDF 1.4 format",
        )
        var obj_hdr = String(obj_id) + " 0 obj\n"
        assert_true(
            _bytes_contain_at(pdf_bytes, obj_off, obj_hdr),
            "xref byte offset must match exact object position in file",
        )
        entry_pos += 20

    # 3. Vector Bezier, dashed hidden lines, Hole Table & bore diameter callouts
    assert_true(
        _str_contains(pdf_res.pdf_text, " c\n"),
        "PDF must emit exact vector cubic Bezier `c` operators",
    )
    assert_true(
        _str_contains(pdf_res.pdf_text, "[4 3] 0 d"),
        "PDF must emit dashed hidden-line style `[4 3] 0 d`",
    )
    assert_true(
        _str_contains(pdf_res.pdf_text, "HOLE TABLE"),
        "PDF must contain bordered HOLE TABLE",
    )
    assert_true(
        _str_contains(pdf_res.pdf_text, "24.0"),
        "PDF Hole Table must report 24.0 mm bore",
    )
    assert_true(
        _str_contains(pdf_res.pdf_text, "14.0"),
        "PDF Hole Table must report 14.0 mm bore",
    )
    assert_true(
        pdf_res.visible_cubics + pdf_res.hidden_cubics > 0,
        "Curved HLR views must emit Bezier curves for cylindrical bores",
    )

    print(
        "  PASS: bytes="
        + String(total_len)
        + ", xref_off="
        + String(xref_off)
        + ", holes_detected="
        + String(pdf_res.holes_detected)
        + " ("
        + String(pdf_res.holes[0].dia_mm)
        + " mm, "
        + String(pdf_res.holes[1].dia_mm)
        + " mm), cubics(vis/hid)="
        + String(pdf_res.visible_cubics)
        + "/"
        + String(pdf_res.hidden_cubics)
        + ", lines(vis/hid)="
        + String(pdf_res.visible_lines)
        + "/"
        + String(pdf_res.hidden_lines)
    )


def main() raises:
    test_1_double_wishbone_and_gear_rack()
    test_2_svg_import_extrude_brep()
    test_3_vector_pdf_drawing_pack()
    print("ALL TRACK M2 TESTS PASSED!")
