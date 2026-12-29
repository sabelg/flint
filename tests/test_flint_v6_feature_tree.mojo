"""Comprehensive Verification Suite for Flint v6 Feature Tree, Solid-Level G2 Fillet & Manufacturing Ops."""

from std.math import abs, asin, cos, max, min, sin, sqrt, tan
from std.testing import assert_equal, assert_true

from flint.core.math import Vec2, Vec3
from flint.procedural.brep import Vec3d, Wire2D, brep_box, brep_extrude
from flint.procedural.brep_boolean_v6 import BOOL_SUBTRACT
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.feature_tree import (
    FeatureTree,
    apply_draft_taper,
    build_helical_thread_solid,
    chamfer_solid_edges_v6,
    din6935_k_factor,
    fillet_bore_rim_v6,
    fillet_solid_edges_v6,
    unfold_sheet_metal_bend,
)
from flint.procedural.fillet_rolling_ball import RadiusLaw
from flint.procedural.gregory_blend import brep_shell_thick

comptime _PI64: Float64 = 3.14159265358979323846
comptime _RAD_TO_DEG: Float64 = 180.0 / _PI64


def test_parametric_5_feature_chain_tnaming_and_rollback() raises:
    """Tests full 5-feature parametric chain: GCS Sketch -> Extrude -> Cut Bore -> G2 Fillet -> Open Thick Shell."""
    var tree = FeatureTree()
    var n_sketch = tree.add_gcs_sketch("sketch", 4.0, 2.5)
    var n_extrude = tree.add_extrude("extrude", 2.0, 0.0)
    var n_bore = tree.add_cut_bore("cut_bore", 0.4, 0.0, 0.0, 0.0, 20)
    var n_fillet = tree.add_fillet_g2("fillet", "vertical", 0.30, -1.0, True, 6)
    var n_shell = tree.add_shell_thick("shell", 0.12, "extrude:top_face", False)

    assert_equal(n_sketch, 0)
    assert_equal(n_extrude, 1)
    assert_equal(n_bore, 2)
    assert_equal(n_fillet, 3)
    assert_equal(n_shell, 4)

    # 1. Initial rebuild (4.0 x 2.5 x 2.0)
    var ok_init = tree.rebuild()
    assert_true(ok_init, "Initial 5-feature build must be watertight")
    var val_init = brep_validate(tree.solid)
    assert_true(val_init.valid, "Initial shelled solid brep_validate().valid == True")
    assert_true(val_init.is_closed and val_init.is_manifold and val_init.positive_volume)

    # Verify GCS Sketch converged cleanly (DOF = 0, residual < 1e-10)
    assert_true(tree.last_gcs_report.converged, "GCS Sketch must converge")
    assert_equal(tree.last_gcs_report.dof, 0)
    assert_true(tree.last_gcs_report.max_residual < 1.0e-10)

    # Verify G2 Rolling-Ball Fillet continuity (< 1e-6%)
    assert_true(tree.last_fillet_report.valid, "Intermediate G2 filleted solid must be valid")
    assert_equal(tree.last_fillet_report.chain_count, 4)
    assert_true(
        tree.last_fillet_report.max_g0_gap < 1.0e-10,
        "G0 gap must be < 1e-10",
    )
    assert_true(
        tree.last_fillet_report.max_g1_deg < 1.0e-5,
        "G1 normal angle error must be < 1e-5 deg",
    )
    assert_true(
        tree.last_fillet_report.max_g2_pct < 1.0e-6,
        "Class-A G2 curvature continuity error must be < 1e-6%",
    )

    var meas_init = brep_measure(tree.solid)
    var vol_shell_init = meas_init.volume
    # Solid un-shelled box is ~20 - 1 = 19; open thick shell (t=0.12) must be much smaller (~4..7)
    assert_true(vol_shell_init > 3.0 and vol_shell_init < 8.5, "Initial shelled volume in physical range")

    # 2. Upstream Sketch Parameter Edit: width 4.0 -> 6.0, height 2.5 -> 3.5
    tree.set_param(n_sketch, "width", 6.0)
    tree.set_param(n_sketch, "height", 3.5)
    var ok_edit = tree.rebuild()
    assert_true(ok_edit, "Edited 5-feature rebuild must succeed and be watertight")
    assert_true(tree.last_gcs_report.converged and tree.last_gcs_report.max_residual < 1.0e-10)
    assert_true(tree.last_fillet_report.max_g2_pct < 1.0e-6)

    var val_edit = brep_validate(tree.solid)
    assert_true(val_edit.valid, "Rebuilt edited solid passes brep_validate().valid == True")
    var meas_edit = brep_measure(tree.solid)
    var vol_shell_edit = meas_edit.volume

    # Check outer AABB matches edited 6.0 x 2.0 x 3.5 dimensions!
    assert_true(abs(Float64(meas_edit.bounds_max.x - meas_edit.bounds_min.x) - 6.0) < 1.0e-3)
    assert_true(abs(Float64(meas_edit.bounds_max.z - meas_edit.bounds_min.z) - 3.5) < 1.0e-3)
    assert_true(abs(Float64(meas_edit.bounds_max.y - meas_edit.bounds_min.y) - 2.0) < 1.0e-3)

    # Analytical volume increase of open thick shell:
    # Base floor increases by (6*3.5 - 4*2.5) * t = 11.0 * 0.12 = 1.32
    # Perimeter increases by 2*((6-4) + (3.5-2.5)) = 6.0 => wall delta = 6.0 * t * (H - t) = 6 * 0.12 * 1.88 = 1.3536
    # Total analytical delta = 2.6736!
    var expected_shell_delta = (6.0 * 3.5 - 4.0 * 2.5) * 0.12 + 6.0 * 0.12 * (2.0 - 0.12)
    var actual_shell_delta = vol_shell_edit - vol_shell_init
    assert_true(vol_shell_edit > vol_shell_init, "Edited shelled volume must increase")
    assert_true(
        abs(actual_shell_delta - expected_shell_delta) < 0.05,
        "Shelled volume increase matches exact analytical formula",
    )

    # 3. Verify Persistent T-Name "extrude:top_face" STILL resolves to exact top face after edit!
    var ok_rb3 = tree.rollback_to(3)
    assert_true(ok_rb3, "Rollback to step 3 (G2 Fillet, before shell) must be valid")
    var top_fi = tree.resolve_topo_tag("extrude:top_face")
    assert_true(top_fi >= 0, "Persistent T-Name 'extrude:top_face' must resolve after sketch edit")
    assert_true(tree.solid.faces[top_fi].normal.y > Float32(0.99), "Resolved top face has +Y normal")
    assert_true(
        abs(tree.solid.vertices_f64[tree.solid.faces[top_fi].outer[0]].y - 2.0) < 1.0e-5,
        "Resolved top face lies at y = 2.0",
    )
    var bot_fi = tree.resolve_topo_tag("extrude:bottom_face")
    assert_true(bot_fi >= 0 and tree.solid.faces[bot_fi].normal.y < Float32(-0.99))
    var side_fis = tree.resolve_topo_tags(tree.solid, "extrude:side_faces")
    assert_equal(len(side_fis), 4)

    # 4. Test Rollback Bar: rollback_to(2) (Sketch -> Extrude -> Cut Bore, before fillet & shell)
    var ok_rb2 = tree.rollback_to(2)
    assert_true(ok_rb2, "rollback_to(2) must produce watertight solid before shell")
    var val_rb2 = brep_validate(tree.solid)
    assert_true(val_rb2.valid)
    var meas_rb2 = brep_measure(tree.solid)

    # Exact analytical volume at step 2: W * H_sketch * depth - area(20-gon, r=0.4) * depth
    var bore_poly_area = 0.5 * 20.0 * (0.4 * 0.4) * sin(2.0 * _PI64 / 20.0)
    var expected_rb2_vol = (6.0 * 3.5 - bore_poly_area) * 2.0
    assert_true(
        abs(meas_rb2.volume - expected_rb2_vol) < 1.0e-4,
        "Rolled-back step 2 volume matches exact analytical box-minus-bore volume",
    )
    assert_true(meas_rb2.volume > vol_shell_edit * 3.0, "Unshelled solid volume >> shelled volume")

    # Persistent T-Name also resolves at step 2
    assert_true(tree.resolve_topo_tag("extrude:top_face") >= 0)

    # 5. Roll forward -> restores full shelled solid identically!
    var ok_fwd = tree.roll_forward()
    assert_true(ok_fwd, "roll_forward() must restore watertight shelled solid")
    var val_fwd = brep_validate(tree.solid)
    assert_true(val_fwd.valid)
    var meas_fwd = brep_measure(tree.solid)
    assert_true(
        abs(meas_fwd.volume - vol_shell_edit) < 1.0e-6,
        "roll_forward() restores exact shelled solid volume",
    )

    print(
        "[PASS] 5-feature parametric chain + persistent T-Naming + rollback bar: "
        + "vol_init="
        + String(vol_shell_init)
        + ", vol_edit="
        + String(vol_shell_edit)
        + ", vol_rb2="
        + String(meas_rb2.volume)
        + ", max_g2_pct="
        + String(tree.last_fillet_report.max_g2_pct)
    )


def test_solid_level_g2_fillet_modes() raises:
    """Tests `fillet_solid_edges_v6` on `top_rim`, S-curve `vertical`, and `all_convex` (8 3-way corners)."""
    var box = brep_box(Float32(4.0), Float32(2.5), Float32(3.0), Vec3(0.0, 1.25, 0.0), "Box")

    # 1. top_rim constant G2 fillet
    var rep_top = fillet_solid_edges_v6(box, "top_rim", RadiusLaw.constant(0.25), True, 6)
    assert_true(rep_top.valid, "top_rim G2 fillet must be watertight")
    assert_true(brep_validate(rep_top.solid).valid)
    assert_equal(rep_top.chain_count, 4)
    assert_equal(rep_top.corner_count, 4)
    assert_true(rep_top.max_g0_gap < 1.0e-10)
    assert_true(rep_top.max_g1_deg < 1.0e-5)
    assert_true(rep_top.max_g2_pct < 1.0e-6)

    # Also verify shelling the top_rim-filleted solid removing cap_top works cleanly!
    var top_rem = List[Int]()
    for fi in range(len(rep_top.solid.faces)):
        if rep_top.solid.faces[fi].tag == "cap_top":
            top_rem.append(fi)
    var shelled_top = brep_shell_thick(rep_top.solid, 0.12, top_rem, False, "TopFilletShell")
    assert_true(brep_validate(shelled_top).valid, "Shelled top_rim filleted box must be watertight")

    # 2. vertical S-curve variable-radius G2 fillet
    var rep_scurve = fillet_solid_edges_v6(
        box, "vertical", RadiusLaw.scurve_hermite(0.15, 0.40), True, 6
    )
    assert_true(rep_scurve.valid, "S-curve variable-radius vertical G2 fillet must be watertight")
    assert_true(brep_validate(rep_scurve.solid).valid)
    assert_equal(rep_scurve.chain_count, 4)
    assert_true(rep_scurve.max_g0_gap < 1.0e-8)
    assert_true(rep_scurve.max_g1_deg < 1.0e-4)
    assert_true(rep_scurve.max_g2_pct < 1.0e-3)

    # 3. all_convex constant radius (12 edges + 8 spherical 3-way corners)
    var rep_all = fillet_solid_edges_v6(box, "all_convex", RadiusLaw.constant(0.30), True, 6)
    assert_true(rep_all.valid, "all_convex G2 fillet with 8 spherical corners must be watertight")
    assert_true(brep_validate(rep_all.solid).valid)
    assert_equal(rep_all.chain_count, 12)
    assert_equal(rep_all.corner_count, 8)
    assert_equal(rep_all.spherical_corner_count, 8)
    assert_true(rep_all.max_g0_gap < 1.0e-10)
    assert_true(rep_all.max_g1_deg < 1.0e-5)
    assert_true(rep_all.max_g2_pct < 1.0e-6)
    var vol_box = brep_measure(box).volume
    var vol_all = brep_measure(rep_all.solid).volume
    assert_true(vol_all > 0.0 and vol_all < vol_box, "All-filleted box has strictly smaller positive volume")

    # 4. all_convex variable radius (8 Gregory 3-way corners)
    var rep_greg = fillet_solid_edges_v6(
        box, "all_convex", RadiusLaw.scurve_hermite(0.20, 0.35), True, 5
    )
    assert_true(rep_greg.valid, "all_convex variable-radius Gregory corners must be watertight")
    assert_equal(rep_greg.gregory_corner_count, 8)
    assert_true(brep_validate(rep_greg.solid).valid)

    print(
        "[PASS] Solid-level G2 fillet modes (top_rim, S-curve vertical, all_convex 8-corner): "
        + "top_g2="
        + String(rep_top.max_g2_pct)
        + "%, all_g2="
        + String(rep_all.max_g2_pct)
        + "%, vol_all="
        + String(vol_all)
    )


def test_apply_draft_taper() raises:
    """Tests `apply_draft_taper`: watertightness, planar base preservation, exact draft angle & frustum volume."""
    var w = 4.0
    var h = 2.0
    var d = 3.0
    var angle_deg = 5.0
    var box = brep_box(Float32(w), Float32(h), Float32(d), Vec3(0.0, Float32(0.5 * h), 0.0), "MoldPart")
    var pull = Vec3d(0.0, 1.0, 0.0)

    var drafted = apply_draft_taper(box, pull, angle_deg, "DraftedMold")
    var val = brep_validate(drafted)
    assert_true(val.valid, "Drafted solid must pass brep_validate().valid == True")
    assert_true(val.is_closed and val.is_manifold and val.positive_volume)

    # Verify base stays strictly planar at y = 0.0 with exact original 4.0 x 3.0 footprint
    var base_found = False
    var side_checked = 0
    for fi in range(len(drafted.faces)):
        ref f = drafted.faces[fi]
        if f.tag == "cap_bottom":
            base_found = True
            var xmin = 1.0e30
            var xmax = -1.0e30
            var zmin = 1.0e30
            var zmax = -1.0e30
            for k in range(len(f.outer)):
                var p = drafted.vertices_f64[f.outer[k]]
                assert_true(abs(p.y) < 1.0e-7, "Base vertex must stay on y = 0 plane")
                xmin = min(xmin, p.x)
                xmax = max(xmax, p.x)
                zmin = min(zmin, p.z)
                zmax = max(zmax, p.z)
            assert_true(abs((xmax - xmin) - w) < 1.0e-5)
            assert_true(abs((zmax - zmin) - d) < 1.0e-5)
        elif f.tag != "cap_top":
            # Every side face normal satisfies `asin(n . pull_dir) == angle_deg`!
            var n64 = Vec3d.from_vec3(f.normal)
            var nl = n64.length()
            n64 = n64 * (1.0 / nl)
            var measured_deg = asin(n64.dot(pull)) * _RAD_TO_DEG
            assert_true(
                abs(measured_deg - angle_deg) < 1.0e-4,
                "Side face must match exact injection-molding draft angle",
            )
            side_checked += 1

    assert_true(base_found, "Base face must be preserved")
    assert_equal(side_checked, 4)

    # Verify exact analytical rectangular frustum volume
    var t_a = tan(angle_deg * _PI64 / 180.0)
    var wt = w - 2.0 * h * t_a
    var dt = d - 2.0 * h * t_a
    var expected_vol = (h / 6.0) * (w * d + wt * dt + (w + wt) * (d + dt))
    var meas = brep_measure(drafted)
    assert_true(
        abs(meas.volume - expected_vol) < 1.0e-4,
        "Drafted frustum volume must match exact analytical formula",
    )

    # Also test FEAT_DRAFT inside FeatureTree
    var tree = FeatureTree()
    _ = tree.add_gcs_sketch("sk", 4.0, 3.0)
    _ = tree.add_extrude("ext", 2.0)
    _ = tree.add_draft("draft", 5.0, Vec3d(0.0, 1.0, 0.0))
    assert_true(tree.rebuild(), "FeatureTree with FEAT_DRAFT must rebuild cleanly")
    assert_true(abs(tree.last_measure.volume - expected_vol) < 1.0e-4)

    print(
        "[PASS] apply_draft_taper (5.0 deg): valid=True, vol="
        + String(meas.volume)
        + ", expected="
        + String(expected_vol)
    )


def test_build_helical_thread_solid() raises:
    """Tests `build_helical_thread_solid`: ISO 60-deg metric thread swept into watertight `BRepSolid`."""
    # Standard ISO M10 x 1.5 external thread profile: H_fund = (sqrt(3)/2)*1.5 = 1.2990, 5/8 H = 0.8119
    var pitch = 1.5
    var major_r = 5.0
    var minor_r = 4.188
    var turns = 3.0
    var segs_per_turn = 24

    var thread = build_helical_thread_solid(pitch, major_r, minor_r, turns, segs_per_turn)
    var val = brep_validate(thread)
    assert_true(val.valid, "Helical ISO 60-deg thread solid must pass brep_validate().valid == True")
    assert_true(val.is_closed and val.is_manifold and val.positive_volume)

    var meas = brep_measure(thread)
    # Check radial bounds match [minor_r, major_r]
    var r_min_obs = 1.0e30
    var r_max_obs = 0.0
    for vi in range(len(thread.vertices_f64)):
        var p = thread.vertices_f64[vi]
        var r = sqrt(p.x * p.x + p.z * p.z)
        r_min_obs = min(r_min_obs, r)
        r_max_obs = max(r_max_obs, r)
    assert_true(abs(r_min_obs - minor_r) < 1.0e-6, "Thread minor radius exact")
    assert_true(abs(r_max_obs - major_r) < 1.0e-6, "Thread major radius exact")

    # Verify exact ISO 60-deg tooth included angle on station 0 triangle `(v0, v1, v2)`
    var p0 = thread.vertices_f64[0]  # lower root
    var p1 = thread.vertices_f64[1]  # crest
    var p2 = thread.vertices_f64[2]  # upper root
    var e1 = p0 - p1
    var e2 = p2 - p1
    var cos_th = e1.dot(e2) / (e1.length() * e2.length())
    var included_deg = (asin(sqrt(max(0.0, 1.0 - cos_th * cos_th)))) * _RAD_TO_DEG
    assert_true(
        abs(included_deg - 60.0) < 1.0e-6,
        "ISO metric thread included angle must be exact 60.0 deg",
    )

    # Check Pappus volume approximation: V ~= 2*pi*r_centroid * turns * A_tri
    var h_th = major_r - minor_r
    var half_w = h_th / sqrt(3.0)
    var a_tri = half_w * h_th
    var r_cent = (2.0 * minor_r + major_r) / 3.0
    var expected_pappus = 2.0 * _PI64 * r_cent * turns * a_tri
    assert_true(
        abs(meas.volume - expected_pappus) / expected_pappus < 0.03,
        "Helical thread volume agrees with Pappus centroid theorem",
    )

    print(
        "[PASS] build_helical_thread_solid (M10x1.5, 3 turns): valid=True, faces="
        + String(meas.face_count)
        + ", angle="
        + String(included_deg)
        + " deg, vol="
        + String(meas.volume)
    )


def test_unfold_sheet_metal_bend() raises:
    """Tests `unfold_sheet_metal_bend`: exact DIN 6935 / K-factor bend allowance (< 1e-9), deduction & flat pattern."""
    # Case 1: 90-degree L-bracket
    var flange_a = 50.0
    var flange_b = 30.0
    var thickness = 2.0
    var bend_r = 3.0
    var angle_deg = 90.0
    var k = 0.44
    var width = 20.0

    var res = unfold_sheet_metal_bend(flange_a, flange_b, thickness, bend_r, angle_deg, k, width)
    var expected_ba = (angle_deg * _PI64 / 180.0) * (bend_r + k * thickness)
    var expected_ossb = (bend_r + thickness) * tan(0.5 * angle_deg * _PI64 / 180.0)
    var expected_bd = 2.0 * expected_ossb - expected_ba
    var expected_flat = flange_a + flange_b - expected_bd

    assert_true(
        abs(res.bend_allowance - expected_ba) < 1.0e-12,
        "Bend allowance BA = angle * (R + K * t) must match to < 1e-12",
    )
    assert_true(abs(res.outside_setback - expected_ossb) < 1.0e-12)
    assert_true(abs(res.bend_deduction - expected_bd) < 1.0e-12)
    assert_true(abs(res.flat_length - expected_flat) < 1.0e-12)
    assert_true(
        abs((res.flat_leg_a + res.bend_allowance + res.flat_leg_b) - res.flat_length) < 1.0e-12,
        "Flat-pattern leg + BA + leg identity exact",
    )
    assert_true(abs(res.bend_line_start.x - (res.flat_leg_a + 0.5 * res.bend_allowance)) < 1.0e-12)
    assert_true(abs(res.bend_line_end.y - width) < 1.0e-12)
    assert_equal(len(res.flat_contour.points), 4)
    assert_true(
        abs(Float64(res.flat_contour.signed_area()) - res.flat_length * width) < 1.0e-2,
        "2D flat-pattern contour area matches flat_length * width",
    )

    # Case 2: Non-90 degree bend (120 deg) with DIN 6935 K-factor
    var k_din = din6935_k_factor(4.0, 2.0)
    assert_true(k_din >= 0.30 and k_din <= 0.50)
    var res120 = unfold_sheet_metal_bend(60.0, 40.0, 2.0, 4.0, 120.0, k_din, 15.0)
    var exp_ba120 = (120.0 * _PI64 / 180.0) * (4.0 + k_din * 2.0)
    var exp_ossb120 = (4.0 + 2.0) * tan(60.0 * _PI64 / 180.0)
    var exp_flat120 = (60.0 - exp_ossb120) + exp_ba120 + (40.0 - exp_ossb120)
    assert_true(abs(res120.bend_allowance - exp_ba120) < 1.0e-12)
    assert_true(abs(res120.flat_length - exp_flat120) < 1.0e-12)

    print(
        "[PASS] unfold_sheet_metal_bend (90 deg & 120 deg DIN 6935): "
        + "BA_90="
        + String(res.bend_allowance)
        + ", BD_90="
        + String(res.bend_deduction)
        + ", L_flat_90="
        + String(res.flat_length)
    )


def test_curved_boolean_feature_tree_rollback_and_tnaming() raises:
    """Tests `FEAT_BOOLEAN_CURVED` (Box - Cylinder) inside `FeatureTree` with GPU, rollback & T-Naming."""
    var tree = FeatureTree()
    var n_box = tree.add_box("base_box", 4.0, 2.0, 3.0)
    var n_bool = tree.add_boolean_curved(
        "bool_bore",
        BOOL_SUBTRACT,
        "cylinder",
        0.6,
        3.0,
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
    )
    assert_equal(n_box, 0)
    assert_equal(n_bool, 1)

    var ok = tree.rebuild()
    assert_true(ok, "FEAT_BOOLEAN_CURVED Box-Cylinder must produce watertight BRepSolid")
    assert_true(brep_validate(tree.solid).valid)
    assert_true(tree.used_gpu, "Curved boolean inside FeatureTree must propagate used_gpu == True")
    assert_true(tree.last_boolean_report.used_gpu)

    var expected_vol = 4.0 * 2.0 * 3.0 - _PI64 * 0.6 * 0.6 * 2.0
    var vol1 = tree.last_measure.volume
    assert_true(
        abs(vol1 - expected_vol) < 0.05,
        "Curved Box-Cylinder boolean volume must match analytical W*H*D - pi*r^2*H",
    )

    # Persistent T-Naming verification
    assert_true(tree.resolve_topo_tag("bool_bore:top_face") >= 0)
    assert_true(tree.resolve_topo_tag("bool_bore:bottom_face") >= 0)
    var curved_hits = tree.resolve_topo_tags(tree.solid, "bool_bore:curved_wall")
    assert_true(len(curved_hits) > 0, "Curved cylinder bore wall faces must resolve via T-Name")
    assert_true(len(tree.topo_tags) >= 3)
    assert_true(len(tree.history.generated) >= 3)

    # Parametric edit: enlarge bore radius 0.6 -> 0.85
    tree.set_param(n_bool, "radius", 0.85)
    assert_true(tree.rebuild(), "Edited curved boolean must rebuild watertight")
    var expected_vol2 = 4.0 * 2.0 * 3.0 - _PI64 * 0.85 * 0.85 * 2.0
    var vol2 = tree.last_measure.volume
    assert_true(vol2 < vol1, "Larger bore must reduce solid volume")
    assert_true(abs(vol2 - expected_vol2) < 0.05)

    # Rollback bar: rollback_to(0) restores intact 4x2x3 box; roll_forward restores curved bore!
    assert_true(tree.rollback_to(0))
    assert_true(abs(tree.last_measure.volume - 24.0) < 1.0e-4)
    assert_true(tree.roll_forward())
    assert_true(abs(tree.last_measure.volume - vol2) < 1.0e-5)

    # Also test FEAT_CUT_BORE with use_curved=True
    var tree2 = FeatureTree()
    _ = tree2.add_gcs_sketch("sk", 4.0, 3.0)
    _ = tree2.add_extrude("ext", 2.0)
    _ = tree2.add_cut_bore("cb", 0.5, 0.0, 0.0, 0.0, 24, True)
    assert_true(tree2.rebuild(), "FEAT_CUT_BORE(use_curved=True) must rebuild watertight")
    assert_true(tree2.used_gpu)
    var exp_cb = 4.0 * 3.0 * 2.0 - _PI64 * 0.5 * 0.5 * 2.0
    assert_true(abs(tree2.last_measure.volume - exp_cb) < 0.05)

    print(
        "[PASS] FEAT_BOOLEAN_CURVED + rollback + T-Naming: GPU="
        + String(tree.used_gpu)
        + ", vol_r06="
        + String(vol1)
        + ", vol_r085="
        + String(vol2)
        + ", curved_faces="
        + String(len(curved_hits))
    )


def test_fillet_bore_rim_gpu_and_concave_fillet() raises:
    """Tests `fillet_bore_rim_v6` Plane-Cylinder G2 fillet on GPU Kernel #3 + concave L-bracket G2 fillet."""
    var plate_w = 6.0
    var plate_d = 6.0
    var plate_h = 2.0
    var bore_r = 1.0
    var fillet_r = 0.30

    var rep = fillet_bore_rim_v6(plate_w, plate_d, plate_h, bore_r, fillet_r)
    assert_true(rep.valid, "fillet_bore_rim_v6 must produce watertight solid")
    var val = brep_validate(rep.solid)
    assert_true(val.valid and val.is_closed and val.is_manifold and val.positive_volume)
    assert_true(rep.used_gpu, "fillet_bore_rim_v6 must execute GPU Kernel #3 (march_rolling_ball_gpu)")
    assert_true(rep.gpu_max_station_diff < 1.0e-4, "GPU Plane-Cylinder rolling-ball contacts exact to < 1e-4")

    # Verify exact Class-A G0/G1/G2 continuity on the curved Plane-Cylinder bore-rim fillet
    assert_true(rep.max_g0_gap < 1.0e-10, "Bore-rim G0 gap must be < 1e-10")
    assert_true(rep.max_g1_deg < 1.0e-5, "Bore-rim G1 angle error must be < 1e-5 deg")
    assert_true(rep.max_g2_pct < 1.0e-6, "Bore-rim G2 curvature jump must be < 1e-6%")

    var v_base = plate_w * plate_d * plate_h - _PI64 * bore_r * bore_r * plate_h
    var meas = brep_measure(rep.solid)
    assert_true(meas.volume > 0.0 and meas.volume < v_base, "Filleted bore-rim plate volume < unfilleted")

    # Test `fillet_solid_edges_v6(..., "bore_rim", ...)` via FeatureTree
    var tree = FeatureTree()
    _ = tree.add_gcs_sketch("sk", 6.0, 6.0)
    _ = tree.add_extrude("ext", 2.0)
    _ = tree.add_cut_bore("bore", 1.0, 0.0, 0.0, 0.0, 24)
    _ = tree.add_fillet_g2("rim_fillet", "bore_rim", 0.30, -1.0, True, 8)
    assert_true(tree.rebuild(), "FeatureTree with bore_rim G2 fillet must be watertight")
    assert_true(tree.used_gpu, "FeatureTree bore_rim fillet propagates used_gpu == True")
    assert_true(tree.last_fillet_report.max_g2_pct < 1.0e-6)

    # Test concave G2 rolling-ball fillet (`selector="concave"`) on an L-bracket extruded prism!
    var l_wire = Wire2D()
    l_wire.points.append(Vec2(Float32(0.0), Float32(0.0)))
    l_wire.points.append(Vec2(Float32(4.0), Float32(0.0)))
    l_wire.points.append(Vec2(Float32(4.0), Float32(1.5)))
    l_wire.points.append(Vec2(Float32(1.5), Float32(1.5)))
    l_wire.points.append(Vec2(Float32(1.5), Float32(4.0)))
    l_wire.points.append(Vec2(Float32(0.0), Float32(4.0)))
    l_wire.ensure_ccw()
    var l_solid = brep_extrude(l_wire, List[Wire2D](), Float32(2.0), Float32(0.0), "LBracket")
    var v_l_sharp = brep_measure(l_solid).volume

    var rep_conc = fillet_solid_edges_v6(l_solid, "concave", RadiusLaw.constant(0.35), True, 6)
    assert_true(rep_conc.valid, "Concave L-bracket G2 fillet must be watertight")
    assert_true(brep_validate(rep_conc.solid).valid)
    assert_equal(rep_conc.filleted_edge_count, 1)
    assert_true(rep_conc.max_g0_gap < 1.0e-10)
    assert_true(rep_conc.max_g1_deg < 1.0e-5)
    assert_true(rep_conc.max_g2_pct < 1.0e-6)
    var v_l_fillet = brep_measure(rep_conc.solid).volume
    assert_true(v_l_fillet > v_l_sharp, "Concave inner fillet must ADD material to L-bracket")

    print(
        "[PASS] fillet_bore_rim_v6 (GPU="
        + String(rep.used_gpu)
        + ", gpu_diff="
        + String(rep.gpu_max_station_diff)
        + ", G2="
        + String(rep.max_g2_pct)
        + "%, vol="
        + String(meas.volume)
        + ") + concave L-bracket G2="
        + String(rep_conc.max_g2_pct)
        + "%"
    )


def test_chamfer_v6_exact_volume_and_feature_tree() raises:
    """Tests `chamfer_solid_edges_v6` & `FEAT_CHAMFER` exact analytical volumes on symmetric & asymmetric modes."""
    var w = 4.0
    var h = 2.0
    var d = 3.0
    var box = brep_box(Float32(w), Float32(h), Float32(d), Vec3(0.0, Float32(0.5 * h), 0.0), "Box")

    # 1. Symmetric top_rim chamfer (d1 = d2 = 0.30)
    var r_sym = chamfer_solid_edges_v6(box, 0.30, -1.0, "top_rim")
    assert_true(r_sym.valid and brep_validate(r_sym.solid).valid)
    var exp_sym = w * h * d - 0.30 * 0.30 * (w + d) + (4.0 / 3.0) * 0.30 * 0.30 * 0.30
    var vol_sym = brep_measure(r_sym.solid).volume
    assert_true(abs(vol_sym - exp_sym) < 1.0e-5, "Symmetric top_rim chamfer volume exact")

    # 2. Asymmetric top_rim chamfer (d1 = 0.40 horizontal, d2 = 0.25 vertical)
    var r_asym = chamfer_solid_edges_v6(box, 0.40, 0.25, "top_rim")
    assert_true(r_asym.valid and brep_validate(r_asym.solid).valid)
    var exp_asym = w * h * d - 0.40 * 0.25 * (w + d) + (4.0 / 3.0) * 0.40 * 0.40 * 0.25
    var vol_asym = brep_measure(r_asym.solid).volume
    assert_true(abs(vol_asym - exp_asym) < 1.0e-5, "Asymmetric top_rim chamfer volume exact")

    # 3. Asymmetric vertical chamfer (d1 = 0.35, d2 = 0.20)
    var r_vert = chamfer_solid_edges_v6(box, 0.35, 0.20, "vertical")
    assert_true(r_vert.valid and brep_validate(r_vert.solid).valid)
    var exp_vert = w * h * d - 2.0 * 0.35 * 0.20 * h
    var vol_vert = brep_measure(r_vert.solid).volume
    assert_true(abs(vol_vert - exp_vert) < 1.0e-5, "Asymmetric vertical chamfer volume exact")

    # 4. All-convex chamfer (12 edges + 8 triangular corners, d = 0.25)
    var r_all = chamfer_solid_edges_v6(box, 0.25, 0.25, "all_convex")
    assert_true(r_all.valid and brep_validate(r_all.solid).valid)
    var exp_all = w * h * d - 2.0 * 0.25 * 0.25 * (w + h + d) + (16.0 / 3.0) * 0.25 * 0.25 * 0.25
    var vol_all = brep_measure(r_all.solid).volume
    assert_true(abs(vol_all - exp_all) < 1.0e-5, "all_convex 12-edge chamfer volume exact")

    # 5. FEAT_CHAMFER inside FeatureTree with parametric edit & T-Naming
    var tree = FeatureTree()
    _ = tree.add_gcs_sketch("sk", 4.0, 3.0)
    _ = tree.add_extrude("ext", 2.0)
    var n_ch = tree.add_chamfer("ch", 0.40, 0.25, "top_rim")
    assert_true(tree.rebuild(), "FeatureTree with FEAT_CHAMFER must rebuild watertight")
    assert_true(abs(tree.last_measure.volume - exp_asym) < 1.0e-5)
    assert_true(tree.resolve_topo_tag("ext:top_face") >= 0)
    assert_true(tree.resolve_topo_tag("ch:chamfer") >= 0)

    tree.set_param(n_ch, "d1", 0.30)
    tree.set_param(n_ch, "d2", 0.30)
    assert_true(tree.rebuild())
    assert_true(abs(tree.last_measure.volume - exp_sym) < 1.0e-5)

    print(
        "[PASS] chamfer_solid_edges_v6 & FEAT_CHAMFER exact volumes: "
        + "top_asym="
        + String(vol_asym)
        + ", vert="
        + String(vol_vert)
        + ", all_12="
        + String(vol_all)
    )


def test_loft_and_revolve_with_tnaming() raises:
    """Tests `FEAT_LOFT` (frustum & rect-to-circle) and upgraded `FEAT_REVOLVE` with full T-Naming & history."""
    # 1. FEAT_LOFT rectangular frustum: 4.0x3.0 -> 2.0x1.5, H = 2.5
    var tree_l = FeatureTree()
    var n_l = tree_l.add_loft("loft_frustum", 4.0, 3.0, 2.0, 1.5, 2.5)
    assert_equal(n_l, 0)
    assert_true(tree_l.rebuild(), "FEAT_LOFT frustum must be watertight")
    assert_true(brep_validate(tree_l.solid).valid)
    var exp_frust = (2.5 / 6.0) * (4.0 * 3.0 + 2.0 * 1.5 + (4.0 + 2.0) * (3.0 + 1.5))
    assert_true(
        abs(tree_l.last_measure.volume - exp_frust) < 1.0e-4,
        "FEAT_LOFT frustum volume must match exact analytical frustum formula",
    )
    assert_true(tree_l.resolve_topo_tag("loft_frustum:top_face") >= 0)
    assert_true(tree_l.resolve_topo_tag("loft_frustum:bottom_face") >= 0)
    assert_true(len(tree_l.resolve_topo_tags(tree_l.solid, "loft_frustum:loft_wall")) > 0)
    assert_true(len(tree_l.topo_tags) >= 3)
    assert_true(len(tree_l.history.generated) >= 3)

    # 2. FEAT_LOFT square-to-circle transition (`round_top = True`)
    var tree_rc = FeatureTree()
    _ = tree_rc.add_loft("loft_trans", 4.0, 4.0, 2.0, 2.0, 3.0, 24, True)
    assert_true(tree_rc.rebuild(), "Square-to-circle FEAT_LOFT must be watertight")
    assert_true(brep_validate(tree_rc.solid).valid)
    assert_true(tree_rc.last_measure.volume > 15.0 and tree_rc.last_measure.volume < 45.0)
    assert_true(tree_rc.resolve_topo_tag("loft_trans:top_face") >= 0)

    # 3. Upgraded FEAT_REVOLVE annular bushing with full T-Naming & history
    var tree_r = FeatureTree()
    _ = tree_r.add_revolve("rev_bush", 0.5, 1.5, 2.0, 32)
    assert_true(tree_r.rebuild(), "FEAT_REVOLVE must be watertight")
    assert_true(brep_validate(tree_r.solid).valid)
    var exp_rev = _PI64 * (1.5 * 1.5 - 0.5 * 0.5) * 2.0
    assert_true(
        abs(tree_r.last_measure.volume - exp_rev) / exp_rev < 0.02,
        "FEAT_REVOLVE annular volume agrees with pi*(R^2 - r^2)*H",
    )
    assert_true(tree_r.resolve_topo_tag("rev_bush:top_face") >= 0)
    assert_true(tree_r.resolve_topo_tag("rev_bush:bottom_face") >= 0)
    assert_true(len(tree_r.resolve_topo_tags(tree_r.solid, "rev_bush:outer_wall")) > 0)
    assert_true(len(tree_r.resolve_topo_tags(tree_r.solid, "rev_bush:inner_wall")) > 0)
    assert_true(len(tree_r.topo_tags) >= 4)
    assert_true(len(tree_r.history.generated) >= 4)

    print(
        "[PASS] FEAT_LOFT & FEAT_REVOLVE + T-Naming: "
        + "loft_frustum_vol="
        + String(tree_l.last_measure.volume)
        + ", loft_rect2circ_vol="
        + String(tree_rc.last_measure.volume)
        + ", rev_vol="
        + String(tree_r.last_measure.volume)
    )


def main() raises:
    print("=== Flint v6 Feature Tree, Chained G2 Fillet & Manufacturing Ops Tests ===")
    test_parametric_5_feature_chain_tnaming_and_rollback()
    test_solid_level_g2_fillet_modes()
    test_apply_draft_taper()
    test_build_helical_thread_solid()
    test_unfold_sheet_metal_bend()
    test_curved_boolean_feature_tree_rollback_and_tnaming()
    test_fillet_bore_rim_gpu_and_concave_fillet()
    test_chamfer_v6_exact_volume_and_feature_tree()
    test_loft_and_revolve_with_tnaming()
    print("=== ALL 9 FLINT V6 FEATURE TREE & MANUFACTURING TESTS PASSED ===")
