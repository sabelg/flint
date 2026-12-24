"""Flint v6 Native CAD CLI Dispatcher & Unified Verification Library (`flint.procedural.cad_v6_cli`).

Pure-Mojo 1.3 & MAX 26.8 GPU unified CLI library tying together the full 14-module v6 B-Rep CAD stack:
  - `brep_predicates`: Exact Shewchuk adaptive floating-point expansions & SoS (`orient3d_exact`)
  - `brep_topo`: Radial-Edge half-edge topology & Euler-Poincaré verification (`TopoBRep`)
  - `geom_kernel`: Analytic surfaces, rational NURBS curves/surfaces & trimmed faces (`AnalyticSurf3D`)
  - `ssi_solver`: Closed-form analytic & 4D-Newton NURBS Surface-Surface Intersection (`intersect_analytic_surfaces`)
  - `fillet_rolling_ball`: Class-A G1/G2 variable-radius rolling-ball fillets (`march_rolling_ball_fillet`)
  - `gregory_blend`: 20-pt Bicubic Gregory vertex blends & 3-corner spherical blends (`solve_spherical_three_corner`)
  - `gcs_solver`: 2D sketch & 3D FrameSE3 Geometric Constraint Solver with QR-DOF (`GcsSystem`)
  - `step_ap242`: ISO 10303-21 AP242 Trimmed NURBS + STYLED_ITEM + Semantic PMI (`export_ap242_step`, `import_ap242_step`)
  - `cad_nurbs_gpu`: 4 MAX 26.8 GPU CAD kernels (NURBS eval, 30-bit Morton LBVH, rolling-ball, Shewchuk orient3d)
  - `cad_dsl_gpu`: Forma-Pipe + build123d algebraic CAD DSL & craftsmanship lint (`preset_steel_flange`, `lint_part`)
  - `brep_boolean_v6`: Unified curved B-Rep booleans & watertight CDT mesher (`brep_boolean_curved`)
  - `feature_tree`: Parametric FeatureTree, persistent T-Naming, rollback bar & draft taper (`FeatureTree`, `apply_draft_taper`)
  - `hlr_shapefix`: Exact analytical HLR SVG blueprints, ShapeFix healing & commercial STEP v6 (`compute_hlr_projection`, `shapefix_heal_solid`, `import_commercial_step_v6`)
  - `step_import`: ISO 10303-21 Part-21 B-Rep tokenizer & solid importer (`import_brep_step`)
"""

from std.collections import List
from std.math import abs, cos, isfinite, max, sin, sqrt

from flint.assets.json_write import json_quote
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.procedural.brep import BRepFace, NurbsSurface, Vec3d, brep_box
from flint.procedural.brep_boolean_v6 import (
    BOOL_SUBTRACT,
    brep_boolean_curved,
    make_trimmed_box,
    make_trimmed_cylinder,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.brep_predicates import orient3d_exact
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.brep_topo import TopoBRep
from flint.procedural.cad_dsl_gpu import lint_part, preset_steel_flange
from flint.procedural.cad_nurbs_gpu import (
    ROLLING_BALL_OUT_STRIDE,
    ROLLING_BALL_STATIONS,
    broadphase_aabb_pairs_gpu,
    eval_nurbs_grid_gpu,
    march_rolling_ball_gpu,
    orient3d_exact_batch_gpu,
    pack_rolling_ball_plane_cylinder,
    pack_rolling_ball_plane_plane,
)
from flint.procedural.feature_tree import FeatureTree, apply_draft_taper
from flint.procedural.fillet_rolling_ball import (
    FilletSurface,
    RadiusLaw,
    SpineCurve,
    build_fillet_g2_nurbs,
    march_rolling_ball_fillet,
    measure_continuity_g0_g1_g2,
)
from flint.procedural.gcs_solver import (
    GCS_STATUS_FULLY_CONSTRAINED,
    GcsSystem,
    Vec3f64,
)
from flint.procedural.geom_kernel import AnalyticSurf3D
from flint.procedural.gregory_blend import solve_spherical_three_corner
from flint.procedural.hlr_shapefix import (
    compute_hlr_projection,
    export_hlr_svg,
    import_commercial_step_v6,
    make_hlr_hollow_plate,
    shapefix_heal_solid,
)
from flint.procedural.ssi_solver import intersect_analytic_surfaces
from flint.procedural.step_ap242 import (
    AP242_PMI_DATUM,
    AP242_PMI_DIMENSIONAL_SIZE,
    AP242_PMI_FLATNESS,
    AP242_SURF_NURBS,
    AP242_SURF_PLANE,
    Ap242Color,
    Ap242Edge,
    Ap242Face,
    Ap242Loop,
    Ap242Model,
    Ap242PCurve,
    Ap242Pmi,
    export_ap242_step,
    import_ap242_step,
)

comptime _CLI_PI: Float64 = 3.14159265358979323846


def _json_bool(v: Bool) -> String:
    return "true" if v else "false"


def _json_f64(v: Float64) -> String:
    if not isfinite(v):
        return "0.0"
    return String(v)


def _cmd_info() -> String:
    """Emit compact JSON capability summary with live self-probes across core v6 CAD modules."""
    # 1. Live probe: Shewchuk exact orient3d on a non-degenerate unit tetrahedron
    var o3 = orient3d_exact(
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        0.0, 0.0, 0.0,
    )
    var pred_ok = o3 < 0.0 or o3 > 0.0

    # 2. Live probe: Radial-Edge TopoBRep MVFS + Euler-Poincaré check (V=1, E=0, F=1, S=1, G=0)
    var topo = TopoBRep()
    _ = topo.mvfs(Vec3d(0.0, 0.0, 0.0))
    var ep = topo.verify_euler_poincare()
    var topo_ok = ep[0]

    # 3. Live probe: Analytic plane-sphere SSI intersection -> exact circle curve
    var plane = AnalyticSurf3D.make_plane(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    var sphere = AnalyticSurf3D.make_sphere(Vec3d(0.0, 0.0, 0.0), 2.0)
    var ssi = intersect_analytic_surfaces(plane, sphere)
    var ssi_curves = len(ssi.curves)
    var ssi_ok = ssi_curves >= 1

    # 4. Live probe: Forma-Pipe + build123d algebraic DSL & deterministic craftsmanship lint
    var flange = preset_steel_flange()
    var lint = lint_part(flange)
    var dsl_ok = lint.watertight and lint.clean

    var errors = 0
    if not pred_ok:
        errors += 1
    if not topo_ok:
        errors += 1
    if not ssi_ok:
        errors += 1
    if not dsl_ok:
        errors += 1
    var ok = errors == 0

    return (
        '{"command": "info", "version": "flint-v6-cad-max268", '
        + '"modules": ["brep_predicates", "brep_topo", "geom_kernel", "ssi_solver", '
        + '"fillet_rolling_ball", "gregory_blend", "gcs_solver", "step_ap242", '
        + '"cad_nurbs_gpu", "cad_dsl_gpu", "brep_boolean_v6", "feature_tree", '
        + '"hlr_shapefix", "step_import"], '
        + '"module_count": 14, '
        + '"probes": {"predicates_exact": '
        + _json_bool(pred_ok)
        + ', "topo_euler_ok": '
        + _json_bool(topo_ok)
        + ', "ssi_curves": '
        + String(ssi_curves)
        + ', "dsl_watertight": '
        + _json_bool(dsl_ok)
        + ', "dsl_tris": '
        + String(lint.tri_count)
        + '}, "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_gcs_demo() raises -> String:
    """Run a real 2D sketch + 3D FrameSE3 assembly mate GCS solve and return compact JSON."""
    # 2D fully-constrained 3-4-5 right triangle from perturbed initial guess
    var sys2d = GcsSystem()
    var p0 = sys2d.add_point2d(0.0, 0.0, is_fixed=True)
    var p1 = sys2d.add_point2d(2.6, 0.6)
    var p2 = sys2d.add_point2d(0.3, 3.3)
    _ = sys2d.add_horizontal(p0, p1)
    _ = sys2d.add_perpendicular(p0, p1, p0, p2)
    _ = sys2d.add_distance_pp(p0, p1, 3.0)
    _ = sys2d.add_distance_pp(p0, p2, 4.0)
    var rep2d = sys2d.solve()

    # 3D FrameSE3 CoaxialAxis3D + CoincidentPlane3D assembly mate (1 spin DOF around Z)
    var sys3d = GcsSystem()
    var housing = sys3d.add_frame_se3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, is_fixed=True)
    var shaft = sys3d.add_frame_se3(2.8, -1.7, 14.5, 0.96, 0.16, -0.14, 0.12, is_fixed=False)
    _ = sys3d.add_coaxial_axis_3d(
        housing,
        Vec3f64(0.0, 0.0, 0.0),
        Vec3f64(0.0, 0.0, 1.0),
        shaft,
        Vec3f64(0.0, 0.0, 0.0),
        Vec3f64(0.0, 0.0, 1.0),
    )
    _ = sys3d.add_coincident_plane_3d(
        housing,
        Vec3f64(0.0, 0.0, 10.0),
        Vec3f64(0.0, 0.0, 1.0),
        shaft,
        Vec3f64(0.0, 0.0, 2.0),
        Vec3f64(0.0, 0.0, 1.0),
        offset=0.0,
    )
    var rep3d = sys3d.solve()

    var max_res = max(rep2d.max_residual, rep3d.max_residual)
    var total_iters = rep2d.iterations + rep3d.iterations
    var hyp = sqrt(
        (sys2d.params[p1.x] - sys2d.params[p2.x]) ** 2
        + (sys2d.params[p1.y] - sys2d.params[p2.y]) ** 2
    )
    var ok_2d = (
        rep2d.converged
        and rep2d.max_residual < 1.0e-10
        and rep2d.dof == 0
        and rep2d.status == GCS_STATUS_FULLY_CONSTRAINED
        and abs(hyp - 5.0) < 1.0e-10
    )
    var ok_3d = (
        rep3d.converged
        and rep3d.max_residual < 1.0e-10
        and rep3d.dof == 1
        and abs(sys3d.params[shaft.tz] - 8.0) < 1.0e-10
    )
    var ok = ok_2d and ok_3d
    var errors = 0 if ok else 1

    return (
        '{"command": "gcs-demo", "dof": '
        + String(rep2d.dof)
        + ', "dof_2d": '
        + String(rep2d.dof)
        + ', "dof_3d": '
        + String(rep3d.dof)
        + ', "residual": '
        + _json_f64(max_res)
        + ', "iters": '
        + String(total_iters)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_fillet_demo() -> String:
    """Run Class-A G2 rolling-ball fillet + continuity check + 3-corner spherical blend."""
    var plane_z0 = FilletSurface.plane(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    var cyl = FilletSurface.cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 2.0, True)
    var spine_arc = SpineCurve.circle_arc(
        Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 2.0, 0.0, _CLI_PI * 0.5
    )

    var law = RadiusLaw.scurve_hermite(0.2, 0.45)
    var rb = march_rolling_ball_fillet(plane_z0, cyl, spine_arc, law, 1.0, 1.0, 41)
    var g2_surf = build_fillet_g2_nurbs(rb)
    var cont = measure_continuity_g0_g1_g2(g2_surf, plane_z0, cyl, rb, 41)

    # Also verify exact 3-way equal-radius spherical corner blend from gregory_blend
    var corner = solve_spherical_three_corner(
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(0.0, 0.0, 1.0),
        Vec3d(0.0, 0.0, 1.0),
        0.3,
    )

    var ok = (
        rb.converged
        and not rb.has_self_intersection
        and not rb.has_retrograde_rail
        and g2_surf.is_valid()
        and cont.max_g0_gap < 1.0e-9
        and cont.max_g1_angle_deg < 0.01
        and cont.max_g2_rel_pct < 0.1
        and corner.valid
        and corner.max_plane_residual < 1.0e-12
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "fillet-demo", "g0": '
        + _json_f64(cont.max_g0_gap)
        + ', "g1_deg": '
        + _json_f64(cont.max_g1_angle_deg)
        + ', "g2_pct": '
        + _json_f64(cont.max_g2_rel_pct)
        + ', "corner_residual": '
        + _json_f64(corner.max_plane_residual)
        + ', "stations": '
        + String(len(rb.stations))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_ap242_demo() -> String:
    """Run ISO 10303-21 AP242 Trimmed NURBS + STYLED_ITEM + PMI export/import round-trip."""
    var model = Ap242Model("FlintV6_AP242_Demo")

    var nurbs_face = Ap242Face("freeform_skin", AP242_SURF_NURBS)
    var cps = List[Vec3d]()
    var wts = List[Float64]()
    for i in range(4):
        for j in range(4):
            var x = Float64(i) * 10.0
            var y = Float64(j) * 8.5
            var z = 2.0 * sin(Float64(i) * 0.6) * cos(Float64(j) * 0.5)
            cps.append(Vec3d(x, y, z))
            wts.append(1.0 + 0.1 * Float64((i + j) % 3))
    nurbs_face.nurbs = NurbsSurface.uniform_clamped(3, 3, 4, 4, cps, wts)
    nurbs_face.color = Ap242Color(0.20, 0.55, 0.88, True)

    var outer_lp = Ap242Loop(is_outer=True, orientation=True)
    var p00 = cps[0]
    var p10 = cps[12]
    var p11 = cps[15]
    var p01 = cps[3]
    var e0 = Ap242Edge.line(p00, p10)
    e0.pcurves.append(Ap242PCurve.line(0.0, 0.0, 1.0, 0.0))
    var e1 = Ap242Edge.line(p10, p11)
    e1.pcurves.append(Ap242PCurve.line(1.0, 0.0, 1.0, 1.0))
    var e2 = Ap242Edge.line(p11, p01)
    e2.pcurves.append(Ap242PCurve.line(1.0, 1.0, 0.0, 1.0))
    var e3 = Ap242Edge.line(p01, p00)
    e3.pcurves.append(Ap242PCurve.line(0.0, 1.0, 0.0, 0.0))
    outer_lp.edges.append(e0^)
    outer_lp.edges.append(e1^)
    outer_lp.edges.append(e2^)
    outer_lp.edges.append(e3^)
    nurbs_face.loops.append(outer_lp^)
    model.faces.append(nurbs_face^)

    var cap_face = Ap242Face("datum_cap", AP242_SURF_PLANE)
    cap_face.origin = Vec3d(0.0, 0.0, 20.0)
    cap_face.axis = Vec3d(0.0, 0.0, 1.0)
    cap_face.ref_dir = Vec3d(1.0, 0.0, 0.0)
    cap_face.color = Ap242Color(0.90, 0.40, 0.15, True)
    var cap_lp = Ap242Loop(is_outer=True, orientation=True)
    var circ_e = Ap242Edge.closed_circle(
        Vec3d(0.0, 0.0, 20.0), Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0), 10.0
    )
    cap_lp.edges.append(circ_e^)
    cap_face.loops.append(cap_lp^)
    model.faces.append(cap_face^)

    model.pmis.append(Ap242Pmi(AP242_PMI_DATUM, "A", "datum_cap", 0.0, "A"))
    model.pmis.append(Ap242Pmi(AP242_PMI_DIMENSIONAL_SIZE, "cap_dia", "datum_cap", 20.0, ""))
    model.pmis.append(Ap242Pmi(AP242_PMI_FLATNESS, "cap_flatness", "datum_cap", 0.02, ""))

    var step_text = export_ap242_step(model, include_comments=True)
    var rt = import_ap242_step(step_text)

    var max_err: Float64 = 0.0
    var ok = (
        rt.product_name == "FlintV6_AP242_Demo"
        and len(rt.faces) == 2
        and len(rt.pmis) == 3
        and len(rt.faces[0].nurbs.control_points) == 16
        and len(rt.faces[0].nurbs.weights) == 16
    )
    if ok:
        for i in range(16):
            var cp_d = (
                rt.faces[0].nurbs.control_points[i]
                - model.faces[0].nurbs.control_points[i]
            ).length()
            var wt_d = abs(
                rt.faces[0].nurbs.weights[i] - model.faces[0].nurbs.weights[i]
            )
            max_err = max(max_err, max(cp_d, wt_d))
        ok = ok and max_err < 1.0e-9 and rt.faces[0].color.valid

    var errors = 0 if ok else 1
    return (
        '{"command": "ap242-demo", "bytes": '
        + String(step_text.byte_length())
        + ', "max_err": '
        + _json_f64(max_err)
        + ', "faces": '
        + String(len(rt.faces))
        + ', "pmis": '
        + String(len(rt.pmis))
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_gpu_bench() raises -> String:
    """Run all 4 MAX 26.8 GPU CAD kernels in `cad_nurbs_gpu` with CPU<->GPU parity verification."""
    var total_mismatches = 0

    # Kernel 1: Rational cubic B-spline D0 + normal + curvature (4 patches x 16x16)
    var n_patches = 4
    var grid_k = 16
    var patches = List[Float32]()
    for p in range(n_patches):
        for i in range(4):
            var u = Float32(i) / Float32(3.0)
            var x = Float32(2.0) * u - Float32(1.0)
            for j in range(4):
                var v = Float32(j) / Float32(3.0)
                var y = Float32(2.0) * v - Float32(1.0)
                var z = Float32(0.35) * sin(Float32(p) + x) * cos(y)
                var w = Float32(1.0) + Float32(0.15) * Float32((i + j + p) % 3)
                patches.append(x + Float32(p) * Float32(3.0))
                patches.append(y)
                patches.append(z)
                patches.append(w)

    var k1_gpu = eval_nurbs_grid_gpu(patches, n_patches, grid_k, force_cpu=False)
    var k1_cpu = eval_nurbs_grid_gpu(patches, n_patches, grid_k, force_cpu=True)
    if len(k1_gpu[1]) != len(k1_cpu[1]):
        total_mismatches += 1
    else:
        for i in range(len(k1_gpu[1])):
            if abs(k1_gpu[1][i] - k1_cpu[1][i]) > Float32(1.0e-5):
                total_mismatches += 1

    # Kernel 2: 30-bit Morton LBVH AABB broadphase (128 sub-patches)
    var n_boxes = 128
    var aabbs = List[Float32]()
    for i in range(n_boxes):
        var gx = Float32(i % 8)
        var gy = Float32((i // 8) % 4)
        var gz = Float32(i // 32)
        var h = Float32(0.62)
        aabbs.append(gx - h)
        aabbs.append(gy - h)
        aabbs.append(gz - h)
        aabbs.append(gx + h)
        aabbs.append(gy + h)
        aabbs.append(gz + h)

    var k2_gpu = broadphase_aabb_pairs_gpu(aabbs, n_boxes, 64, force_cpu=False)
    var k2_cpu = broadphase_aabb_pairs_gpu(aabbs, n_boxes, 64, force_cpu=True)
    var pairs = len(k2_gpu[2]) // 2
    if len(k2_gpu[1]) != len(k2_cpu[1]) or len(k2_gpu[2]) != len(k2_cpu[2]):
        total_mismatches += 1
    else:
        for i in range(len(k2_gpu[1])):
            if k2_gpu[1][i] != k2_cpu[1][i]:
                total_mismatches += 1
        for i in range(len(k2_gpu[2])):
            if k2_gpu[2][i] != k2_cpu[2][i]:
                total_mismatches += 1

    # Kernel 3: Batched Rolling-Ball Fillet solver (8 chains x 64 stations)
    var chains = List[Float32]()
    var n_chains = 8
    for i in range(4):
        var ang = Float32(0.35) + Float32(i) * Float32(0.18)
        pack_rolling_ball_plane_plane(
            chains,
            Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(0.0), Float32(0.0), Float32(1.0),
            Float32(0.0), Float32(0.0), Float32(0.0),
            sin(ang), Float32(0.0), cos(ang),
            Float32(1.5), Float32(3.0), Float32(0.4),
            Float32(0.0), Float32(20.0),
        )
    for i in range(4):
        var sgn = Float32(1.0) if (i % 2 == 0) else Float32(-1.0)
        pack_rolling_ball_plane_cylinder(
            chains,
            Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(0.0), Float32(0.0), Float32(1.0),
            Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(0.0), Float32(0.0), Float32(1.0),
            Float32(1.0), Float32(2.2), Float32(0.25),
            Float32(0.0), Float32(6.2831853),
            Float32(10.0), sgn,
        )

    var k3_gpu = march_rolling_ball_gpu(chains, n_chains, force_cpu=False)
    var k3_cpu = march_rolling_ball_gpu(chains, n_chains, force_cpu=True)
    var expected_k3_len = n_chains * ROLLING_BALL_STATIONS * ROLLING_BALL_OUT_STRIDE
    if len(k3_gpu[1]) != expected_k3_len or len(k3_gpu[1]) != len(k3_cpu[1]):
        total_mismatches += 1
    else:
        for i in range(len(k3_gpu[1])):
            if abs(k3_gpu[1][i] - k3_cpu[1][i]) > Float32(1.0e-5):
                total_mismatches += 1

    # Kernel 4: Float64 Shewchuk exact orient3d across 256 near-coplanar / large-offset tets
    var n_tets = 256
    var tets = List[Float64]()
    var expected_signs = List[Int32]()
    for i in range(n_tets):
        var mode = i % 4
        var off_x = 1.0e5 + Float64(i) * 13.0
        var off_y = -2.0e5 + Float64(i) * 7.0
        var off_z = 3.0e5 - Float64(i) * 11.0
        var ax = off_x + 1.0
        var ay = off_y
        var az = off_z
        var bx = off_x
        var by = off_y + 1.0
        var bz = off_z
        var cx = off_x + 1.0
        var cy = off_y + 1.0
        var cz = off_z
        var dx = off_x
        var dy = off_y
        var dz = off_z

        if mode == 0:
            expected_signs.append(Int32(0))
        elif mode == 1:
            cz += 9.313225746154785e-10
            expected_signs.append(Int32(1))
        elif mode == 2:
            cz -= 9.313225746154785e-10
            expected_signs.append(Int32(-1))
        else:
            var s20 = 9.5367431640625e-07
            var s28 = 3.725290298461914e-09
            ax = off_x + 1.0
            ay = off_y + s20
            az = off_z
            bx = off_x + 2.0
            by = off_y + 2.0 * s20
            bz = off_z + s20
            cx = off_x + 3.0
            cy = off_y + 3.0 * s20 + s28
            cz = off_z + 2.0 * s20
            expected_signs.append(Int32(-1))

        tets.append(ax)
        tets.append(ay)
        tets.append(az)
        tets.append(bx)
        tets.append(by)
        tets.append(bz)
        tets.append(cx)
        tets.append(cy)
        tets.append(cz)
        tets.append(dx)
        tets.append(dy)
        tets.append(dz)

    var k4_gpu = orient3d_exact_batch_gpu(tets, n_tets, force_cpu=False)
    var k4_cpu = orient3d_exact_batch_gpu(tets, n_tets, force_cpu=True)
    var exact_signs = 0
    if len(k4_gpu[1]) != n_tets or len(k4_cpu[1]) != n_tets:
        total_mismatches += 1
    else:
        for i in range(n_tets):
            if k4_gpu[1][i] != k4_cpu[1][i]:
                total_mismatches += 1
            if k4_gpu[1][i] == expected_signs[i]:
                exact_signs += 1
            else:
                total_mismatches += 1

    var used_gpu = k1_gpu[0] and k2_gpu[0] and k3_gpu[0] and k4_gpu[0]
    var ok = total_mismatches == 0 and pairs > 0 and exact_signs == n_tets
    var errors = 0 if ok else 1

    return (
        '{"command": "gpu-bench", "used_gpu": '
        + _json_bool(used_gpu)
        + ', "mismatches": '
        + String(total_mismatches)
        + ', "pairs": '
        + String(pairs)
        + ', "exact_signs": '
        + String(exact_signs)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _reverse_int_list(mut lst: List[Int]):
    var n = len(lst)
    for i in range(n // 2):
        var tmp = lst[i]
        lst[i] = lst[n - 1 - i]
        lst[n - 1 - i] = tmp


def _cmd_boolean_demo() raises -> String:
    """Run unified curved B-Rep boolean (`brep_boolean_curved` Box - Cylinder) + watertight CDT."""
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), 0.4, 3.0)
    var res = brep_boolean_curved(box, cyl, BOOL_SUBTRACT)
    var solid = res[0].copy()
    var rep = res[1]
    var mesh = tessellate_trimmed_brep_watertight(solid, 0.01)

    var v_exact = 8.0 - _CLI_PI * 0.4 * 0.4 * 2.0
    var rel_err = abs(mesh.volume - v_exact) / v_exact
    var ok = (
        rep.output_faces > 0
        and rep.ssi_curves_found >= 4
        and mesh.open_edges == 0
        and mesh.non_manifold_edges == 0
        and mesh.is_watertight
        and rel_err < 0.02
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "boolean-demo", "used_gpu": '
        + _json_bool(rep.used_gpu)
        + ', "faces": '
        + String(rep.output_faces)
        + ', "open_edges": '
        + String(mesh.open_edges)
        + ', "non_manifold": '
        + String(mesh.non_manifold_edges)
        + ', "volume": '
        + _json_f64(mesh.volume)
        + ', "ssi_curves": '
        + String(rep.ssi_curves_found)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_feature_tree_demo() raises -> String:
    """Run 5-feature parametric FeatureTree build + rollback + edit + draft taper."""
    var tree = FeatureTree()
    var n_sketch = tree.add_gcs_sketch("sketch", 4.0, 2.5)
    _ = tree.add_extrude("extrude", 2.0, 0.0)
    _ = tree.add_cut_bore("cut_bore", 0.4, 0.0, 0.0, 0.0, 20)
    _ = tree.add_fillet_g2("fillet", "vertical", 0.30, -1.0, True, 6)
    _ = tree.add_shell_thick("shell", 0.12, "extrude:top_face", False)

    var ok_init = tree.rebuild()
    var val_init = brep_validate(tree.solid).valid
    var vol_init = brep_measure(tree.solid).volume

    # Rollback to step 2 (before fillet & shell)
    var ok_rb = tree.rollback_to(2)
    var val_rb = brep_validate(tree.solid).valid
    var vol_rb = brep_measure(tree.solid).volume

    # Edit upstream sketch dimensions & roll forward to full 5-feature chain
    tree.set_param(n_sketch, "width", 6.0)
    tree.set_param(n_sketch, "height", 3.5)
    var ok_fwd = tree.roll_forward()
    var val_edit = brep_validate(tree.solid).valid
    var vol_edit = brep_measure(tree.solid).volume

    # Injection-molding draft taper demo
    var draft_base = brep_box(Float32(4.0), Float32(2.0), Float32(3.0), Vec3(0.0, 1.0, 0.0), "MoldPart")
    var drafted = apply_draft_taper(draft_base, Vec3d(0.0, 1.0, 0.0), 5.0, "DraftedMold")
    var draft_valid = brep_validate(drafted).valid
    var vol_draft = brep_measure(drafted).volume

    var ok = (
        ok_init
        and val_init
        and ok_rb
        and val_rb
        and ok_fwd
        and val_edit
        and draft_valid
        and vol_edit > vol_init
        and vol_rb > vol_init
        and vol_draft > 0.0
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "feature-tree-demo", "features": 5, "vol_init": '
        + _json_f64(vol_init)
        + ', "vol_rollback": '
        + _json_f64(vol_rb)
        + ', "vol_edited": '
        + _json_f64(vol_edit)
        + ', "vol_draft": '
        + _json_f64(vol_draft)
        + ', "g2_pct": '
        + _json_f64(tree.last_fillet_report.max_g2_pct)
        + ', "draft_valid": '
        + _json_bool(draft_valid)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_hlr_demo() -> String:
    """Run exact analytical HLR projection + ISO Third-Angle SVG export on a hollow plate."""
    var plate = make_hlr_hollow_plate()
    var iso = compute_hlr_projection(plate, Vec3d(1.0, 0.85, 1.0), Vec3d(0.0, 1.0, 0.0))
    var svg = export_hlr_svg(plate, "FLINT V6 HLR DEMO")
    var svg_bytes = svg.byte_length()
    var ok = (
        iso.visible_segs > 0
        and iso.hidden_segs > 0
        and svg_bytes > 1000
        and svg.find("stroke-dasharray=\"6 4\"").or_else(-1) >= 0
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "hlr-demo", "visible": '
        + String(iso.visible_segs)
        + ', "hidden": '
        + String(iso.hidden_segs)
        + ', "svg_bytes": '
        + String(svg_bytes)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _cmd_shapefix_demo() -> String:
    """Run ShapeFix solid healing on a deliberately corrupted B-Rep box."""
    var clean_box = brep_box(Float32(0.20), Float32(0.10), Float32(0.15), Vec3(0.0, 0.0, 0.0), "DirtyBox")
    var orig_vol = brep_measure(clean_box).volume
    var dirty = clean_box.copy()

    # Corrupt 2 seam vertices by jittering 5e-5 m
    var v0_idx = dirty.faces[0].outer[0]
    var v1_idx = dirty.faces[0].outer[1]
    var p0 = dirty.vertex_f64(v0_idx)
    var p1 = dirty.vertex_f64(v1_idx)
    var dup0 = dirty.add_vertex_f64(Vec3d(p0.x + 5.0e-5, p0.y, p0.z))
    var dup1 = dirty.add_vertex_f64(Vec3d(p1.x, p1.y - 5.0e-5, p1.z))
    dirty.faces[0].outer[0] = dup0
    dirty.faces[0].outer[1] = dup1

    # Flip 2 faces inward
    _reverse_int_list(dirty.faces[1].outer)
    dirty.faces[1].normal = dirty.faces[1].normal * Float32(-1.0)
    _reverse_int_list(dirty.faces[4].outer)
    dirty.faces[4].normal = dirty.faces[4].normal * Float32(-1.0)

    # Append 1 degenerate 2-vertex sliver face
    var sliver = BRepFace(len(dirty.faces), Vec3(0.0, 1.0, 0.0), "sliver")
    sliver.outer.append(0)
    sliver.outer.append(1)
    dirty.faces.append(sliver^)

    var res = shapefix_heal_solid(dirty, 1.0e-4)
    var healed = res[0].copy()
    var rep = res[1]
    var healed_meas = brep_measure(healed)

    var ok = (
        not rep.before_valid
        and rep.after_valid
        and brep_validate(healed).valid
        and rep.welded_verts >= 2
        and rep.removed_slivers == 1
        and rep.flipped_faces >= 2
        and abs(healed_meas.volume - orig_vol) < 1.0e-6
    )
    var errors = 0 if ok else 1

    return (
        '{"command": "shapefix-demo", "welded": '
        + String(rep.welded_verts)
        + ', "slivers": '
        + String(rep.removed_slivers)
        + ', "flipped": '
        + String(rep.flipped_faces)
        + ', "volume": '
        + _json_f64(healed_meas.volume)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def _builtin_commercial_step_sample() -> String:
    """Built-in NIST CAx-IF / SolidWorks imperial AP242 sample with NURBS, PCURVE, STYLED_ITEM & NAUO."""
    return String(
        "ISO-10303-21;\n"
        "HEADER;\n"
        "FILE_DESCRIPTION(('NIST CAx-IF / SolidWorks Imperial Assembly Sample'),'2;1');\n"
        "FILE_NAME('flint_v6_sample.step','2026-12-24T00:00:00',('Flint'),('Flint CAD v6'),\n"
        "  'Open CASCADE STEP processor 7.7','SOLIDWORKS 2025','');\n"
        "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\n"
        "ENDSEC;\n"
        "DATA;\n"
        "#10 = ( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) );\n"
        "#11 = LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #10);\n"
        "#12 = DIMENSIONAL_EXPONENTS(1., 0., 0., 0., 0., 0., 0.);\n"
        "#13 = ( CONVERSION_BASED_UNIT('INCH', #11) LENGTH_UNIT() NAMED_UNIT(#12) );\n"
        "#14 = ( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) );\n"
        "#15 = ( NAMED_UNIT(*) SI_UNIT($, .STERADIAN.) SOLID_ANGLE_UNIT() );\n"
        "#16 = UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05), #13, 'distance_accuracy_value', '');\n"
        "#17 = ( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#16))\n"
        "        GLOBAL_UNIT_ASSIGNED_CONTEXT((#13, #14, #15)) REPRESENTATION_CONTEXT('3D', 'Inch') );\n"
        "#100 = APPLICATION_CONTEXT('managed model based 3d engineering');\n"
        "#101 = PRODUCT_CONTEXT('', #100, 'mechanical');\n"
        "#102 = PRODUCT('ASM-001', 'Gearbox_Top_Assy', '', (#101));\n"
        "#103 = PRODUCT_DEFINITION_FORMATION('1', '', #102);\n"
        "#104 = PRODUCT_DEFINITION_CONTEXT('part definition', #100, 'design');\n"
        "#105 = PRODUCT_DEFINITION('design', '', #103, #104);\n"
        "#110 = PRODUCT('PRT-101', 'Housing_Block', '', (#101));\n"
        "#111 = PRODUCT_DEFINITION_FORMATION('1', '', #110);\n"
        "#112 = PRODUCT_DEFINITION('design', '', #111, #104);\n"
        "#200 = CARTESIAN_POINT('Origin', (0., 0., 0.));\n"
        "#201 = DIRECTION('Z', (0., 0., 1.));\n"
        "#202 = DIRECTION('X', (1., 0., 0.));\n"
        "#204 = AXIS2_PLACEMENT_3D('RootFrame', #200, #201, #202);\n"
        "#205 = CARTESIAN_POINT('HousingPos', (4., 0., 0.));\n"
        "#206 = AXIS2_PLACEMENT_3D('HousingPlace', #205, #201, #202);\n"
        "#220 = CARTESIAN_POINT('', (0., 0., 0.));\n"
        "#221 = CARTESIAN_POINT('', (0., 2., 0.));\n"
        "#222 = CARTESIAN_POINT('', (2., 0., 0.5));\n"
        "#223 = CARTESIAN_POINT('', (2., 2., 0.5));\n"
        "#224 = ( BOUNDED_SURFACE()\n"
        "         B_SPLINE_SURFACE(1, 1, ((#220, #221), (#222, #223)), .UNSPECIFIED., .F., .F., .F.)\n"
        "         B_SPLINE_SURFACE_WITH_KNOTS((2, 2), (2, 2), (0., 1.), (0., 1.), .UNSPECIFIED.)\n"
        "         GEOMETRIC_REPRESENTATION_ITEM()\n"
        "         RATIONAL_B_SPLINE_SURFACE(((1., 1.), (1., 1.)))\n"
        "         REPRESENTATION_ITEM('CAxIF_Rational_Patch')\n"
        "         SURFACE() );\n"
        "#230 = ( GEOMETRIC_REPRESENTATION_CONTEXT(2) PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D', '') );\n"
        "#231 = CARTESIAN_POINT('', (0., 0.));\n"
        "#232 = DIRECTION('', (0., 1.));\n"
        "#233 = VECTOR('', #232, 1.);\n"
        "#234 = LINE('PCurveLine', #231, #233);\n"
        "#235 = DEFINITIONAL_REPRESENTATION('', (#234), #230);\n"
        "#236 = PCURVE('PC1', #224, #235);\n"
        "#250 = ADVANCED_FACE('HousingFace1', (), #224, .T.);\n"
        "#252 = CLOSED_SHELL('HousingOuter', (#250));\n"
        "#255 = MANIFOLD_SOLID_BREP('HousingBody', #252);\n"
        "#257 = ADVANCED_BREP_SHAPE_REPRESENTATION('Housing_Rep', (#255, #204), #17);\n"
        "#259 = SHAPE_REPRESENTATION('TopAssy_Rep', (#204, #206), #17);\n"
        "#270 = NEXT_ASSEMBLY_USAGE_OCCURRENCE('1', 'Housing_Block-1', '', #105, #112, $);\n"
        "#271 = PRODUCT_DEFINITION_SHAPE('', '', #270);\n"
        "#272 = ITEM_DEFINED_TRANSFORMATION('', '', #204, #206);\n"
        "#273 = ( REPRESENTATION_RELATIONSHIP('', '', #257, #259)\n"
        "         REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#272)\n"
        "         SHAPE_REPRESENTATION_RELATIONSHIP() );\n"
        "#274 = CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#273, #271);\n"
        "#300 = COLOUR_RGB('AnodizedBlue', 0.20, 0.55, 0.88);\n"
        "#301 = FILL_AREA_STYLE_COLOUR('', #300);\n"
        "#302 = FILL_AREA_STYLE('', (#301));\n"
        "#303 = SURFACE_STYLE_FILL_AREA(#302);\n"
        "#304 = SURFACE_SIDE_STYLE('', (#303));\n"
        "#305 = SURFACE_STYLE_USAGE(.BOTH., #304);\n"
        "#306 = PRESENTATION_STYLE_ASSIGNMENT((#305));\n"
        "#307 = STYLED_ITEM('HousingStyle', (#306), #255);\n"
        "ENDSEC;\n"
        "END-ISO-10303-21;\n"
    )


def _cmd_step_import(file_path: String = "") -> String:
    """Run `import_commercial_step_v6` on a STEP file path or the built-in NIST CAx-IF/SolidWorks sample."""
    var step_text: String
    var source_label = String("builtin")
    if file_path.byte_length() > 0:
        source_label = file_path
        var raw = read_bytes(file_path)
        if len(raw) == 0:
            return (
                '{"command": "step-import", "source": '
                + json_quote(file_path)
                + ', "error": "file_read_failed", "errors": 1, "ok": false}'
            )
        step_text = String(unsafe_from_utf8=raw)
    else:
        step_text = _builtin_commercial_step_sample()

    var rep = import_commercial_step_v6(step_text)
    var ok = rep.ok and rep.total_entities > 0
    var errors = 0 if ok else 1

    return (
        '{"command": "step-import", "source": '
        + json_quote(source_label)
        + ', "unit": '
        + json_quote(rep.unit_name)
        + ', "scale_m": '
        + _json_f64(rep.unit_scale_to_meters)
        + ', "total_entities": '
        + String(rep.total_entities)
        + ', "complex_rational_surfaces": '
        + String(rep.complex_rational_surfaces)
        + ', "pcurves": '
        + String(rep.pcurves)
        + ', "styled_items": '
        + String(rep.styled_items)
        + ', "nauo_links": '
        + String(rep.nauo_links)
        + ', "errors": '
        + String(errors)
        + ', "ok": '
        + _json_bool(ok)
        + "}"
    )


def cad_v6_supported_commands() -> List[String]:
    """Return the canonical list of 10 supported Flint v6 CAD CLI subcommands."""
    var cmds = List[String]()
    cmds.append("info")
    cmds.append("gcs-demo")
    cmds.append("fillet-demo")
    cmds.append("ap242-demo")
    cmds.append("gpu-bench")
    cmds.append("boolean-demo")
    cmds.append("feature-tree-demo")
    cmds.append("hlr-demo")
    cmds.append("shapefix-demo")
    cmds.append("step-import")
    return cmds^


def run_cad_v6_command(cmd: String, extra_arg: String = "") raises -> String:
    """Dispatch a Flint v6 CAD CLI subcommand and return compact JSON output."""
    if cmd == "info":
        return _cmd_info()
    if cmd == "gcs-demo":
        return _cmd_gcs_demo()
    if cmd == "fillet-demo":
        return _cmd_fillet_demo()
    if cmd == "ap242-demo":
        return _cmd_ap242_demo()
    if cmd == "gpu-bench":
        return _cmd_gpu_bench()
    if cmd == "boolean-demo":
        return _cmd_boolean_demo()
    if cmd == "feature-tree-demo":
        return _cmd_feature_tree_demo()
    if cmd == "hlr-demo":
        return _cmd_hlr_demo()
    if cmd == "shapefix-demo":
        return _cmd_shapefix_demo()
    if cmd == "step-import":
        return _cmd_step_import(extra_arg)
    return (
        '{"command": '
        + json_quote(cmd)
        + ', "error": "unknown_command", "errors": 1, "ok": false}'
    )


def run_cad_v6_cli(args: List[String]) raises -> Int:
    """Executable-ready CLI helper: runs command from args (default: info), forwards optional arg, prints JSON."""
    var cmd = String("info")
    var extra_arg = String("")
    if len(args) > 1:
        cmd = args[1]
    if len(args) > 2:
        extra_arg = args[2]
    var json_res = run_cad_v6_command(cmd, extra_arg)
    print(json_res)
    if '"ok": true' in json_res:
        return 0
    return 1
