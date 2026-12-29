"""Verification suite for Car-Scale Gaps #1 & #2:
  1. Multi-station Fritsch-Carlson variable-radius curved body-panel fillets
     (`Plane-Plane`, `Plane-NURBS` fender/saddle, `Plane-Cylinder` periodic rim).
  2. Arbitrary Pure-Mojo `.ttf`/`.otf` 3D B-Rep lettering & badges (flat with exact
     inner holes, curved NURBS fender raised emboss & recessed engrave, cylindrical
     brake caliper wrapping) across 2 distinct real system fonts.
"""

from std.collections import List
from std.math import abs, isfinite, max, min, sqrt
from std.testing import assert_equal, assert_true

from flint.platform.os import read_bytes
from flint.procedural.brep import SURFACE_CYLINDER, SURFACE_PLANE, Vec3d
from flint.procedural.brep_boolean_v6 import (
    make_trimmed_box,
    make_trimmed_cylinder,
    make_trimmed_nurbs_slab,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.cad_text_brep import (
    TextBRepResult,
    emboss_ttf_text_on_cylinder_v6,
    emboss_ttf_text_on_nurbs_v6,
    find_system_ttf_fonts,
    ttf_text_to_brep_flat_v6,
)
from flint.procedural.fillet_rolling_ball import (
    FilletSolidResult,
    RadiusStation,
    _eval_multistation_radius,
    fillet_trimmed_edge_multistation_v6,
)
from flint.procedural.geom_kernel import (
    AnalyticSurf3D,
    NurbsSurface3D,
    Vec2d as UVVec2d,
    Vec4d,
    make_clamped_uniform_knots,
)

comptime _PI: Float64 = 3.14159265358979323846


def _project_pt_to_nurbs_surf(
    surf: NurbsSurface3D, p: Vec3d
) -> Tuple[Float64, Float64, Float64, Float64]:
    """Finds closest surface point `(u, v)` on `surf` and returns `(u, v, signed_normal_dist, tangential_err)`."""
    var du = surf.domain_u()
    var dv = surf.domain_v()
    var best_u = 0.5 * (du.u + du.v)
    var best_v = 0.5 * (dv.u + dv.v)
    var best_d2 = 1.0e300
    for iu in range(9):
        var u = du.u + (du.v - du.u) * (Float64(iu) / 8.0)
        for iv in range(9):
            var v = dv.u + (dv.v - dv.u) * (Float64(iv) / 8.0)
            var d = surf.eval_point(u, v) - p
            var d2 = d.dot(d)
            if d2 < best_d2:
                best_d2 = d2
                best_u = u
                best_v = v

    var u = best_u
    var v = best_v
    for _ in range(25):
        var ev = surf.eval_d2(u, v)
        var diff = ev.p - p
        var g0 = diff.dot(ev.du)
        var g1 = diff.dot(ev.dv)
        if abs(g0) + abs(g1) < 1.0e-14:
            break
        var h00 = ev.du.dot(ev.du) + diff.dot(ev.duu)
        var h01 = ev.du.dot(ev.dv) + diff.dot(ev.duv)
        var h11 = ev.dv.dot(ev.dv) + diff.dot(ev.dvv)
        var det = h00 * h11 - h01 * h01
        if abs(det) < 1.0e-20:
            h00 = ev.du.dot(ev.du) + 1.0e-12
            h01 = ev.du.dot(ev.dv)
            h11 = ev.dv.dot(ev.dv) + 1.0e-12
            det = h00 * h11 - h01 * h01
        var inv_det = 1.0 / det
        var step_u = -(h11 * g0 - h01 * g1) * inv_det
        var step_v = -(-h01 * g0 + h00 * g1) * inv_det
        u = max(du.u, min(du.v, u + step_u))
        v = max(dv.u, min(dv.v, v + step_v))
        if abs(step_u) + abs(step_v) < 1.0e-14:
            break

    var ev_f = surf.eval_d2(u, v)
    var vec = p - ev_f.p
    var d_norm = vec.dot(ev_f.normal)
    var tang_err = (vec - ev_f.normal * d_norm).length()
    return (u, v, d_norm, tang_err)


def _make_curved_fender_nurbs() -> NurbsSurface3D:
    """Builds a smooth doubly-curved bicubic car fender NURBS patch (`0.8 m x 0.4 m` over `[0, 1]^2`)."""
    var ku = make_clamped_uniform_knots(4, 3)
    var kv = make_clamped_uniform_knots(4, 3)
    var cpts = List[Vec4d](capacity=16)
    for i in range(4):
        var u = Float64(i) / 3.0
        var x = -0.40 + 0.80 * u
        for j in range(4):
            var v = Float64(j) / 3.0
            var y = -0.20 + 0.40 * v
            # Crowned fender bulge in both X and Y with subtle twist
            var z = 0.08 * (1.0 - 2.5 * x * x) + 0.06 * (1.0 - 4.0 * y * y) + 0.03 * x * y
            cpts.append(Vec4d(x, y, z, 1.0))
    return NurbsSurface3D(3, 3, ku, kv, 4, 4, cpts)


def test_1_multistation_plane_plane_and_guards() raises:
    """Test 1: Multi-station Plane-Plane variable fillet [(0.0,0.08),(0.5,0.26),(1.0,0.10)] + integral & guards."""
    var stations = List[RadiusStation]()
    stations.append(RadiusStation(0.0, 0.08))
    stations.append(RadiusStation(0.5, 0.26))
    stations.append(RadiusStation(1.0, 0.10))

    # Verify exact station interpolation, C1 continuity, and zero negative/peak overshoot
    assert_true(abs(_eval_multistation_radius(stations, 0.0)[0] - 0.08) < 1.0e-12)
    assert_true(abs(_eval_multistation_radius(stations, 0.5)[0] - 0.26) < 1.0e-12)
    assert_true(abs(_eval_multistation_radius(stations, 1.0)[0] - 0.10) < 1.0e-12)
    # Check C1 derivative match across interior knot s = 0.5
    var dl = _eval_multistation_radius(stations, 0.5 - 1.0e-9)[1]
    var dr = _eval_multistation_radius(stations, 0.5 + 1.0e-9)[1]
    assert_true(abs(dl - dr) < 1.0e-5)
    # Check zero overshoot: r(s) strictly in [0.08, 0.26] everywhere
    for k in range(201):
        var s = Float64(k) / 200.0
        var rv = _eval_multistation_radius(stations, s)[0]
        assert_true(rv >= 0.08 - 1.0e-12 and rv <= 0.26 + 1.0e-12)

    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var top_fi = -1
    var px_fi = -1
    var bot_fi = -1
    for fi in range(len(box.faces)):
        var n = box.faces[fi].eval_d2(0.0, 0.0).normal
        if n.z > 0.9:
            top_fi = fi
        elif n.x > 0.9:
            px_fi = fi
        elif n.z < -0.9:
            bot_fi = fi
    assert_true(top_fi >= 0 and px_fi >= 0 and bot_fi >= 0)

    var rep = fillet_trimmed_edge_multistation_v6(box, top_fi, px_fi, stations, True)
    assert_true(rep.success)
    assert_true(rep.used_gpu)
    assert_true(rep.gpu_max_diff < 1.0e-4)
    assert_equal(rep.open_edges, 0)
    assert_equal(rep.non_manifold, 0)
    assert_true(rep.max_g0 < 1.0e-6)
    assert_true(rep.max_g1_deg < 0.05)

    # Numerical Simpson integral of removed volume: V = 8.0 - (1 - pi/4) * L * int_0^1 r(s)^2 ds
    var n_int = 1000
    var sum_r2 = 0.0
    for k in range(n_int + 1):
        var s = Float64(k) / Float64(n_int)
        var rk = _eval_multistation_radius(stations, s)[0]
        var w = 1.0 if (k == 0 or k == n_int) else (4.0 if (k & 1) == 1 else 2.0)
        sum_r2 += w * rk * rk
    var int_r2 = (sum_r2 / Float64(3 * n_int)) * 2.0  # L = 2.0
    var v_exact = 8.0 - (1.0 - _PI * 0.25) * int_r2
    var rel_err = abs(rep.volume - v_exact) / v_exact
    assert_true(rel_err < 0.001)

    # Failure guards:
    # 1. len(stations) < 2
    var st_short = List[RadiusStation]()
    st_short.append(RadiusStation(0.0, 0.1))
    assert_true(not fillet_trimmed_edge_multistation_v6(box, top_fi, px_fi, st_short, False).success)

    # 2. Non-monotonic s
    var st_nonmono = List[RadiusStation]()
    st_nonmono.append(RadiusStation(0.0, 0.1))
    st_nonmono.append(RadiusStation(0.6, 0.2))
    st_nonmono.append(RadiusStation(0.4, 0.15))
    st_nonmono.append(RadiusStation(1.0, 0.1))
    assert_true(not fillet_trimmed_edge_multistation_v6(box, top_fi, px_fi, st_nonmono, False).success)

    # 3. Non-positive radius <= 0
    var st_neg = List[RadiusStation]()
    st_neg.append(RadiusStation(0.0, 0.1))
    st_neg.append(RadiusStation(0.5, 0.0))
    st_neg.append(RadiusStation(1.0, 0.1))
    assert_true(not fillet_trimmed_edge_multistation_v6(box, top_fi, px_fi, st_neg, False).success)

    # 4. Oversized radius exceeding face span
    var st_big = List[RadiusStation]()
    st_big.append(RadiusStation(0.0, 0.1))
    st_big.append(RadiusStation(0.5, 2.2))
    st_big.append(RadiusStation(1.0, 0.1))
    assert_true(not fillet_trimmed_edge_multistation_v6(box, top_fi, px_fi, st_big, False).success)

    # 5. Disjoint opposite faces
    assert_true(not fillet_trimmed_edge_multistation_v6(box, top_fi, bot_fi, stations, False).success)

    print(
        "[PASS] Test 1 Multi-Station Plane-Plane | V=",
        rep.volume,
        " exact=",
        v_exact,
        " rel_err=",
        rel_err,
        " G0=",
        rep.max_g0,
        " G1_deg=",
        rep.max_g1_deg,
        " open=",
        rep.open_edges,
        " nm=",
        rep.non_manifold,
        " GPU=",
        rep.used_gpu,
        " gpu_diff=",
        rep.gpu_max_diff,
        " | 5/5 guards rejected",
    )


def test_2_multistation_curved_plane_nurbs_and_plane_cylinder() raises:
    """Test 2: Multi-station curved Plane-NURBS fender/saddle AND Plane-Cylinder periodic rim fillets."""
    # --- (a) Plane-NURBS curved fender/saddle slab ---
    var slab = make_trimmed_nurbs_slab(UVVec2d(-1.0, -1.0), UVVec2d(1.0, 1.0), -1.0, 1.0, 0.25)
    var m_slab_orig = tessellate_trimmed_brep_watertight(slab, 0.01)

    var st_pn = List[RadiusStation]()
    st_pn.append(RadiusStation(0.0, 0.08))
    st_pn.append(RadiusStation(0.5, 0.22))
    st_pn.append(RadiusStation(1.0, 0.10))

    # face 2 = planar -Y wall, face 1 = curved NURBS top saddle
    var rep_pn = fillet_trimmed_edge_multistation_v6(slab, 2, 1, st_pn, True)
    assert_true(rep_pn.success)
    assert_true(rep_pn.used_gpu)
    assert_true(rep_pn.gpu_max_diff < 1.0e-4)
    assert_equal(rep_pn.open_edges, 0)
    assert_equal(rep_pn.non_manifold, 0)
    assert_true(rep_pn.max_g0 < 1.0e-4)
    assert_true(rep_pn.max_g1_deg < 0.2)
    assert_true(rep_pn.volume > 0.0 and rep_pn.volume < m_slab_orig.volume)

    # --- (b) Plane-Cylinder periodic rim ---
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 2.0)
    var m_cyl_orig = tessellate_trimmed_brep_watertight(cyl, 0.01)
    var top_plane_idx = -1
    var cyl_wall_idx = -1
    for fi in range(len(cyl.faces)):
        ref f = cyl.faces[fi]
        if f.use_nurbs:
            continue
        if f.analytic_surf.kind == SURFACE_PLANE and f.eval_d2(0.0, 0.0).normal.z > 0.9:
            top_plane_idx = fi
        elif f.analytic_surf.kind == SURFACE_CYLINDER and cyl_wall_idx < 0:
            cyl_wall_idx = fi
    assert_true(top_plane_idx >= 0 and cyl_wall_idx >= 0)

    var st_pc = List[RadiusStation]()
    st_pc.append(RadiusStation(0.0, 0.10))
    st_pc.append(RadiusStation(0.5, 0.20))
    st_pc.append(RadiusStation(1.0, 0.10))

    var rep_pc = fillet_trimmed_edge_multistation_v6(cyl, top_plane_idx, cyl_wall_idx, st_pc, True)
    assert_true(rep_pc.success)
    assert_true(rep_pc.used_gpu)
    assert_true(rep_pc.gpu_max_diff < 1.0e-4)
    assert_equal(rep_pc.open_edges, 0)
    assert_equal(rep_pc.non_manifold, 0)
    assert_true(rep_pc.max_g0 < 1.0e-4)
    assert_true(rep_pc.max_g1_deg < 0.2)
    assert_true(rep_pc.volume > 0.0 and rep_pc.volume < m_cyl_orig.volume)

    # Non-periodic guard on Plane-Cylinder (r(0) != r(1)) must reject cleanly
    var st_nonper = List[RadiusStation]()
    st_nonper.append(RadiusStation(0.0, 0.10))
    st_nonper.append(RadiusStation(0.5, 0.20))
    st_nonper.append(RadiusStation(1.0, 0.15))
    assert_true(
        not fillet_trimmed_edge_multistation_v6(cyl, top_plane_idx, cyl_wall_idx, st_nonper, False).success
    )

    print(
        "[PASS] Test 2 Multi-Station Curved | Plane-NURBS: GPU=",
        rep_pn.used_gpu,
        " G0=",
        rep_pn.max_g0,
        " G1_deg=",
        rep_pn.max_g1_deg,
        " open=",
        rep_pn.open_edges,
        " nm=",
        rep_pn.non_manifold,
        " V=",
        rep_pn.volume,
        " | Plane-Cyl: GPU=",
        rep_pc.used_gpu,
        " G0=",
        rep_pc.max_g0,
        " G1_deg=",
        rep_pc.max_g1_deg,
        " open=",
        rep_pc.open_edges,
        " nm=",
        rep_pc.non_manifold,
        " V=",
        rep_pc.volume,
    )


def test_3_ttf_otf_flat_brep_two_distinct_fonts() raises:
    """Test 3: Load 2 distinct real .ttf/.otf system fonts -> flat extruded B-Rep for FERRARI & BREMBO."""
    var fonts = find_system_ttf_fonts()
    assert_true(len(fonts) >= 2)

    var font0_path = fonts[0]
    var font1_path = fonts[1]
    var bytes0 = read_bytes(font0_path)
    var bytes1 = read_bytes(font1_path)
    assert_true(len(bytes0) > 4096 and len(bytes1) > 4096)

    # Font 0: "FERRARI" (holes in R, A, R -> >= 3 holes) and "BREMBO" (holes in B, R, B, O -> >= 6 holes)
    var r0_fer = ttf_text_to_brep_flat_v6(bytes0, "FERRARI", 0.06, 0.008)
    assert_true(r0_fer.ok)
    assert_equal(r0_fer.glyph_count, 7)
    assert_true(r0_fer.hole_count >= 3)
    assert_equal(r0_fer.open_edges, 0)
    assert_equal(r0_fer.non_manifold, 0)
    assert_true(r0_fer.volume > 0.0)
    assert_true(r0_fer.width_m > 0.05)

    var r0_bre = ttf_text_to_brep_flat_v6(bytes0, "BREMBO", 0.05, 0.006)
    assert_true(r0_bre.ok)
    assert_equal(r0_bre.glyph_count, 6)
    assert_true(r0_bre.hole_count >= 5)
    assert_equal(r0_bre.open_edges, 0)
    assert_equal(r0_bre.non_manifold, 0)
    assert_true(r0_bre.volume > 0.0)

    # Font 1 (distinct style): "FERRARI" and "BREMBO"
    var r1_fer = ttf_text_to_brep_flat_v6(bytes1, "FERRARI", 0.06, 0.008)
    assert_true(r1_fer.ok)
    assert_equal(r1_fer.glyph_count, 7)
    assert_true(r1_fer.hole_count >= 3)
    assert_equal(r1_fer.open_edges, 0)
    assert_equal(r1_fer.non_manifold, 0)
    assert_true(r1_fer.volume > 0.0)

    var r1_bre = ttf_text_to_brep_flat_v6(bytes1, "BREMBO", 0.05, 0.006)
    assert_true(r1_bre.ok)
    assert_equal(r1_bre.glyph_count, 6)
    assert_true(r1_bre.hole_count >= 5)
    assert_equal(r1_bre.open_edges, 0)
    assert_equal(r1_bre.non_manifold, 0)
    assert_true(r1_bre.volume > 0.0)

    # Confirm the 2 discovered fonts are genuinely distinct styles (different widths or volumes)
    var style_diff = (
        abs(r0_fer.width_m - r1_fer.width_m) > 1.0e-4
        or abs(r0_fer.volume - r1_fer.volume) > 1.0e-7
    )
    assert_true(style_diff)

    print(
        "[PASS] Test 3 Flat TTF/OTF B-Rep (2 distinct real fonts) | font0=",
        r0_fer.font_name,
        " (FERRARI: holes=",
        r0_fer.hole_count,
        " w=",
        r0_fer.width_m,
        " V=",
        r0_fer.volume,
        " open=",
        r0_fer.open_edges,
        " | BREMBO: holes=",
        r0_bre.hole_count,
        " V=",
        r0_bre.volume,
        ") | font1=",
        r1_fer.font_name,
        " (FERRARI: holes=",
        r1_fer.hole_count,
        " w=",
        r1_fer.width_m,
        " V=",
        r1_fer.volume,
        " open=",
        r1_fer.open_edges,
        " | BREMBO: holes=",
        r1_bre.hole_count,
        " V=",
        r1_bre.volume,
        ")",
    )


def test_4_curved_nurbs_emboss_engrave_and_cylinder_caliper() raises:
    """Test 4: Raised (+0.004m) & engraved (-0.003m) NURBS fender text + cylindrical caliper BREMBO."""
    var fonts = find_system_ttf_fonts()
    assert_true(len(fonts) >= 2)
    var bytes0 = read_bytes(fonts[0])
    var bytes1 = read_bytes(fonts[1])

    var fender = _make_curved_fender_nurbs()

    # --- (a) Raised embossing (+0.004 m) on curved bicubic NURBS fender ---
    var h_raise = 0.004
    var res_raise = emboss_ttf_text_on_nurbs_v6(
        bytes0, "FERRARI", fender, 0.15, 0.35, 0.70, 0.055, h_raise
    )
    assert_true(res_raise.ok)
    assert_equal(res_raise.open_edges, 0)
    assert_equal(res_raise.non_manifold, 0)
    assert_true(res_raise.volume > 0.0)
    assert_true(res_raise.hole_count >= 3)

    # Verify every vertex lies on S(u,v) (base) or S(u,v) + h_raise * N(u,v) (raised) within < 1e-6!
    var max_base_err = 0.0
    var max_top_err = 0.0
    var n_base = 0
    var n_top = 0
    for vi in range(len(res_raise.solid.vertices)):
        var pr = _project_pt_to_nurbs_surf(fender, res_raise.solid.vertices[vi])
        var dn = pr[2]
        var te = pr[3]
        if abs(dn) < abs(dn - h_raise):
            max_base_err = max(max_base_err, sqrt(dn * dn + te * te))
            n_base += 1
        else:
            var dh = dn - h_raise
            max_top_err = max(max_top_err, sqrt(dh * dh + te * te))
            n_top += 1
    assert_equal(n_base, n_top)
    assert_true(n_base > 0)
    assert_true(max_base_err < 1.0e-6)
    assert_true(max_top_err < 1.0e-6)

    # --- (b) Recessed engraving (-0.003 m) on curved bicubic NURBS fender (using 2nd distinct font!) ---
    var h_engrave = -0.003
    var res_eng = emboss_ttf_text_on_nurbs_v6(
        bytes1, "FERRARI", fender, 0.15, 0.35, 0.70, 0.055, h_engrave
    )
    assert_true(res_eng.ok)
    assert_equal(res_eng.open_edges, 0)
    assert_equal(res_eng.non_manifold, 0)
    assert_true(res_eng.volume > 0.0)
    assert_true(res_eng.hole_count >= 3)

    var max_eng_base_err = 0.0
    var max_eng_bot_err = 0.0
    var n_eb = 0
    var n_er = 0
    for vi in range(len(res_eng.solid.vertices)):
        var pr = _project_pt_to_nurbs_surf(fender, res_eng.solid.vertices[vi])
        var dn = pr[2]
        var te = pr[3]
        if abs(dn) < abs(dn - h_engrave):
            max_eng_base_err = max(max_eng_base_err, sqrt(dn * dn + te * te))
            n_eb += 1
        else:
            var dh = dn - h_engrave
            max_eng_bot_err = max(max_eng_bot_err, sqrt(dh * dh + te * te))
            n_er += 1
    assert_equal(n_eb, n_er)
    assert_true(n_eb > 0)
    assert_true(max_eng_base_err < 1.0e-6)
    assert_true(max_eng_bot_err < 1.0e-6)

    # --- (c) Cylindrical brake caliper wrapping ("BREMBO" on R=0.16 m caliper cylinder) ---
    var r_cal = 0.16
    var h_cal = 0.0035
    var cal_cyl = AnalyticSurf3D.make_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), r_cal)
    var res_cyl = emboss_ttf_text_on_cylinder_v6(
        bytes0, "BREMBO", cal_cyl, -0.5, -0.02, 0.032, h_cal
    )
    assert_true(res_cyl.ok)
    assert_equal(res_cyl.open_edges, 0)
    assert_equal(res_cyl.non_manifold, 0)
    assert_true(res_cyl.volume > 0.0)
    assert_true(res_cyl.hole_count >= 5)

    var max_cyl_base_err = 0.0
    var max_cyl_top_err = 0.0
    var n_cb = 0
    var n_ct = 0
    for vi in range(len(res_cyl.solid.vertices)):
        var p = res_cyl.solid.vertices[vi]
        var rho = sqrt(p.x * p.x + p.y * p.y)
        if abs(rho - r_cal) < abs(rho - (r_cal + h_cal)):
            max_cyl_base_err = max(max_cyl_base_err, abs(rho - r_cal))
            n_cb += 1
        else:
            max_cyl_top_err = max(max_cyl_top_err, abs(rho - (r_cal + h_cal)))
            n_ct += 1
    assert_equal(n_cb, n_ct)
    assert_true(n_cb > 0)
    assert_true(max_cyl_base_err < 1.0e-6)
    assert_true(max_cyl_top_err < 1.0e-6)

    print(
        "[PASS] Test 4 Curved NURBS & Cylinder Text | NURBS+4mm: open=",
        res_raise.open_edges,
        " nm=",
        res_raise.non_manifold,
        " V=",
        res_raise.volume,
        " base_err=",
        max_base_err,
        " top_err=",
        max_top_err,
        " | NURBS-3mm: open=",
        res_eng.open_edges,
        " V=",
        res_eng.volume,
        " base_err=",
        max_eng_base_err,
        " bot_err=",
        max_eng_bot_err,
        " | Cyl BREMBO: open=",
        res_cyl.open_edges,
        " nm=",
        res_cyl.non_manifold,
        " V=",
        res_cyl.volume,
        " base_err=",
        max_cyl_base_err,
        " top_err=",
        max_cyl_top_err,
    )


def main() raises:
    test_1_multistation_plane_plane_and_guards()
    test_2_multistation_curved_plane_nurbs_and_plane_cylinder()
    test_3_ttf_otf_flat_brep_two_distinct_fonts()
    test_4_curved_nurbs_emboss_engrave_and_cylinder_caliper()
    print("=== ALL CAR-SCALE MULTI-STATION FILLET & TTF/OTF CURVED B-REP TEXT TESTS PASSED ===")
