"""SDF, Raymarch & Geometry Stability QA Harness (`flint.procedural.sdf_qa`).

100% Pure Mojo 1.2 adaptation of `common/checks/geometry.glsl` and `prompt.md`'s measured
raymarch diagnostic invariants from *gokayfem/glsl-studies* (MIT License):
  - `run_sdf_stability_qa`: checks `non_finite_dist`, central-difference Lipschitz gradient
    magnitude `|grad d|`, and multi-angle sphere-trace convergence (`hits`, `exhausted_near`,
    `exhausted_hole` overshoot/tunneling).
  - `run_geometry_check_suite`: verifies all 4 channels from `common/checks/geometry.glsl`:
      * Red   : wind attachment remains strictly fixed under bend + twist
      * Green : `wind_rest_point(wind_deform(p))` recovers `p` within `2e-6`, plus analytical
                `wind_deform_normal` vs finite-difference Jacobian verification
      * Blue  : 45-deg V-cut cylinder engraving continuity across the `+-pi` seam, floor,
                opening, interior clearance, and solid stock below floor
      * Alpha : `sculpt_chipped_coating` exposes substrate (`id=1`) at exact coating depth while
                intact enamel retains `id=0`
  - `sculpt_study_names` & `build_sculpt_study_graph`: 7 craft-sculpted `SdfGraph` study presets.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt

from flint.core.math import Vec2, Vec3
from flint.procedural.sdf import SdfGraph
from flint.procedural.sdf_sculpt import (
    ENGRAVE_V,
    sculpt_chipped_coating,
    sculpt_engrave_cylinder,
)
from flint.procedural.wind_deform import (
    wind_deform,
    wind_deform_normal,
    wind_frame,
    wind_march_scale,
    wind_rest_point,
)


struct SdfQaReport(Copyable, Movable):
    """Structured SDF stability, raymarch convergence & geometry check report."""
    var passed: Bool
    var samples_tested: Int
    var rays_tested: Int
    var non_finite_dist: Int
    var lipschitz_max_grad: Float32
    var lipschitz_overshoots: Int
    var hits: Int
    var exhausted_near: Int
    var exhausted_hole: Int
    var wind_anchor_fixed: Bool
    var wind_max_inv_error: Float32
    var wind_normal_max_err: Float32
    var engrave_pass: Bool
    var coating_chip_pass: Bool
    var issues: List[String]

    def __init__(out self):
        self.passed = True
        self.samples_tested = 0
        self.rays_tested = 0
        self.non_finite_dist = 0
        self.lipschitz_max_grad = Float32(0.0)
        self.lipschitz_overshoots = 0
        self.hits = 0
        self.exhausted_near = 0
        self.exhausted_hole = 0
        self.wind_anchor_fixed = True
        self.wind_max_inv_error = Float32(0.0)
        self.wind_normal_max_err = Float32(0.0)
        self.engrave_pass = True
        self.coating_chip_pass = True
        self.issues = List[String]()

    def __init__(out self, *, copy: Self):
        self.passed = copy.passed
        self.samples_tested = copy.samples_tested
        self.rays_tested = copy.rays_tested
        self.non_finite_dist = copy.non_finite_dist
        self.lipschitz_max_grad = copy.lipschitz_max_grad
        self.lipschitz_overshoots = copy.lipschitz_overshoots
        self.hits = copy.hits
        self.exhausted_near = copy.exhausted_near
        self.exhausted_hole = copy.exhausted_hole
        self.wind_anchor_fixed = copy.wind_anchor_fixed
        self.wind_max_inv_error = copy.wind_max_inv_error
        self.wind_normal_max_err = copy.wind_normal_max_err
        self.engrave_pass = copy.engrave_pass
        self.coating_chip_pass = copy.coating_chip_pass
        self.issues = copy.issues.copy()


def _grad_mag(graph: SdfGraph, p: Vec3, eps: Float32 = 2e-3) -> Float32:
    var inv2e = Float32(0.5) / eps
    var gx = (graph.eval(Vec3(p.x + eps, p.y, p.z)) - graph.eval(Vec3(p.x - eps, p.y, p.z))) * inv2e
    var gy = (graph.eval(Vec3(p.x, p.y + eps, p.z)) - graph.eval(Vec3(p.x, p.y - eps, p.z))) * inv2e
    var gz = (graph.eval(Vec3(p.x, p.y, p.z + eps)) - graph.eval(Vec3(p.x, p.y, p.z - eps))) * inv2e
    return sqrt(gx * gx + gy * gy + gz * gz)


def run_sdf_stability_qa(
    graph: SdfGraph,
    bounds_min: Vec3 = Vec3(-1.2, -1.2, -1.2),
    bounds_max: Vec3 = Vec3(1.2, 1.2, 1.2),
    grid_res: Int = 7,
    lipschitz_limit: Float32 = 1.25,
    max_steps: Int = 96,
) -> SdfQaReport:
    """Evaluates finite-ness, Lipschitz gradient bound `|grad d|`, and multi-angle sphere tracing."""
    var rep = SdfQaReport()
    var gres = max(3, grid_res)
    var ext = bounds_max - bounds_min
    var inv_n = Float32(1.0) / Float32(gres - 1)

    # 1. Volumetric lattice check for NaN/Inf and Lipschitz gradient overshoot
    for iz in range(gres):
        var fz = Float32(iz) * inv_n
        for iy in range(gres):
            var fy = Float32(iy) * inv_n
            for ix in range(gres):
                var fx = Float32(ix) * inv_n
                var p = Vec3(
                    bounds_min.x + ext.x * fx,
                    bounds_min.y + ext.y * fy,
                    bounds_min.z + ext.z * fz,
                )
                rep.samples_tested += 1
                var d = graph.eval(p)
                if not isfinite(d):
                    rep.non_finite_dist += 1
                    continue
                var gm = _grad_mag(graph, p, Float32(2e-3))
                if not isfinite(gm):
                    rep.non_finite_dist += 1
                    continue
                if gm > rep.lipschitz_max_grad:
                    rep.lipschitz_max_grad = gm
                if gm > lipschitz_limit:
                    rep.lipschitz_overshoots += 1

    # 2. Multi-angle sphere-trace convergence check (hero, grazing, close-up, diagonal)
    var center = (bounds_min + bounds_max) * Float32(0.5)
    var radius = ext.length() * Float32(0.5)
    var cam_dist = max(Float32(2.5), radius * Float32(1.8))

    var origins = List[Vec3]()
    origins.append(center + Vec3(0.0, 0.0, cam_dist))
    origins.append(center + Vec3(cam_dist, cam_dist * Float32(0.35), cam_dist * Float32(0.5)))
    origins.append(center + Vec3(0.0, cam_dist, Float32(0.15)))
    origins.append(center + Vec3(-cam_dist * Float32(0.8), Float32(0.1), cam_dist * Float32(0.6)))

    for oi in range(len(origins)):
        var ro = origins[oi]
        var fwd = (center - ro).normalized()
        var world_up = Vec3(0.0, 1.0, 0.0) if abs(fwd.y) < Float32(0.95) else Vec3(1.0, 0.0, 0.0)
        var right = fwd.cross(world_up).normalized()
        var up = right.cross(fwd).normalized()
        for sy in range(-2, 3):
            for sx in range(-2, 3):
                var u = Float32(sx) * Float32(0.18)
                var v = Float32(sy) * Float32(0.18)
                var rd = (fwd + right * u + up * v).normalized()
                rep.rays_tested += 1
                var t = Float32(0.0)
                var t_max = cam_dist * Float32(2.5)
                var hit = False
                var min_d = Float32(1e9)
                for _ in range(max_steps):
                    var p = ro + rd * t
                    var d = graph.eval(p)
                    if not isfinite(d):
                        rep.non_finite_dist += 1
                        break
                    if d < min_d:
                        min_d = d
                    if d < Float32(-0.04):
                        # Tunneling / overshoot past the surface
                        rep.exhausted_hole += 1
                        hit = True
                        break
                    if abs(d) < Float32(1.5e-3):
                        rep.hits += 1
                        hit = True
                        break
                    t += max(d * Float32(0.9), Float32(5e-4))
                    if t > t_max:
                        break
                if not hit and min_d < Float32(0.025):
                    rep.exhausted_near += 1

    if rep.non_finite_dist > 0:
        rep.passed = False
        rep.issues.append("non_finite_dist=" + String(rep.non_finite_dist))
    if rep.lipschitz_overshoots > 0:
        rep.passed = False
        rep.issues.append("lipschitz_overshoots=" + String(rep.lipschitz_overshoots))
    if rep.exhausted_hole > 0:
        rep.passed = False
        rep.issues.append("exhausted_hole=" + String(rep.exhausted_hole))
    if rep.hits == 0:
        rep.passed = False
        rep.issues.append("no_ray_hits")
    return rep^


def run_geometry_check_suite() -> SdfQaReport:
    """Ports all 4 verification channels of `common/checks/geometry.glsl` into Pure Mojo."""
    var rep = SdfQaReport()
    var anchor = Vec3(0.15, -0.40, 0.25)
    var axis = Vec3(0.2, 0.95, 0.24).normalized()
    var wind_dir = Vec3(0.9, 0.1, -0.4).normalized()
    var frame = wind_frame(axis, wind_dir)
    var span = Float32(1.35)
    var pose = Vec2(Float32(0.28), Float32(0.65))

    # Channel R: Attachment lock for points at or behind anchor (p.z <= 0)
    var base_pts = List[Vec3]()
    base_pts.append(anchor)
    base_pts.append(anchor - frame.c2 * Float32(0.10) + frame.c0 * Float32(0.25))
    base_pts.append(anchor + frame.c1 * Float32(0.18))
    for i in range(len(base_pts)):
        var d_pt = wind_deform(base_pts[i], anchor, frame, span, pose)
        var err = (d_pt - base_pts[i]).length()
        if err > Float32(1e-6):
            rep.wind_anchor_fixed = False

    # Channel G: Inverse deformation recovery (< 2e-6) + analytical vs numerical Jacobian normal
    for iz in range(1, 6):
        var station = span * (Float32(iz) / Float32(5.5))
        for ir in range(-1, 2):
            var pt = anchor + frame.c2 * station + frame.c0 * (Float32(ir) * Float32(0.18)) + frame.c1 * Float32(0.12)
            var moved = wind_deform(pt, anchor, frame, span, pose)
            var rec = wind_rest_point(moved, anchor, frame, span, pose)
            var inv_err = (rec - pt).length()
            rep.samples_tested += 1
            if inv_err > rep.wind_max_inv_error:
                rep.wind_max_inv_error = inv_err

            # Numerical Jacobian check for wind_deform_normal
            var n_rest = Vec3(0.35, 0.25, 0.90).normalized()
            var n_ana = wind_deform_normal(pt, n_rest, anchor, frame, span, pose)
            var eps = Float32(5e-4)
            # Build tangent basis perpendicular to n_rest
            var t1 = n_rest.cross(Vec3(0.0, 1.0, 0.0) if abs(n_rest.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)).normalized()
            var t2 = n_rest.cross(t1).normalized()
            var inv2e = Float32(0.5) / eps
            var dt1 = (wind_deform(pt + t1 * eps, anchor, frame, span, pose) - wind_deform(pt - t1 * eps, anchor, frame, span, pose)) * inv2e
            var dt2 = (wind_deform(pt + t2 * eps, anchor, frame, span, pose) - wind_deform(pt - t2 * eps, anchor, frame, span, pose)) * inv2e
            var n_num = dt1.cross(dt2).normalized()
            if n_num.dot(n_ana) < Float32(0.0):
                n_num = n_num * Float32(-1.0)
            var n_err = (n_ana - n_num).length()
            if n_err > rep.wind_normal_max_err:
                rep.wind_normal_max_err = n_err

    # Also validate conservative wind_march_scale stays in (0, 1]
    var ms = wind_march_scale(Float32(0.6), span, pose)
    if ms <= Float32(0.0) or ms > Float32(1.0):
        rep.wind_anchor_fixed = False

    # Channel B: 45-degree V-cut cylinder engraving across the +-pi seam
    var cyl_r = Float32(0.50)
    var depth = Float32(0.08)
    var half_ang = Float32(0.78539816)  # 45 deg
    var wrap = Float32(6.28318530718) * cyl_r
    var a_seg = Vec2(wrap * Float32(0.45), Float32(0.0))
    var b_seg = Vec2(wrap * Float32(0.55), Float32(0.0))  # crosses the +-pi seam at arc = +-0.5*wrap

    # Sample just on both sides of the seam (x = +-1e-4, z = -r) at floor (r - depth) and clearance (r - 0.5*depth)
    var p_seam_l = Vec3(Float32(-1e-4), Float32(0.0), -(cyl_r - depth))
    var p_seam_r = Vec3(Float32(1e-4), Float32(0.0), -(cyl_r - depth))
    var stock_l = sqrt(p_seam_l.x * p_seam_l.x + p_seam_l.z * p_seam_l.z) - cyl_r
    var stock_r = sqrt(p_seam_r.x * p_seam_r.x + p_seam_r.z * p_seam_r.z) - cyl_r
    var d_floor_l = sculpt_engrave_cylinder(p_seam_l, stock_l, cyl_r, a_seg, b_seg, depth, ENGRAVE_V, Float32(0.02), half_ang)
    var d_floor_r = sculpt_engrave_cylinder(p_seam_r, stock_r, cyl_r, a_seg, b_seg, depth, ENGRAVE_V, Float32(0.02), half_ang)
    var p_clear = Vec3(Float32(0.0), Float32(0.0), -(cyl_r - depth * Float32(0.5)))
    var stock_c = sqrt(p_clear.x * p_clear.x + p_clear.z * p_clear.z) - cyl_r
    var d_clear = sculpt_engrave_cylinder(p_clear, stock_c, cyl_r, a_seg, b_seg, depth, ENGRAVE_V, Float32(0.02), half_ang)
    var p_solid = Vec3(Float32(0.0), Float32(0.0), -(cyl_r - depth * Float32(1.5)))
    var stock_s = sqrt(p_solid.x * p_solid.x + p_solid.z * p_solid.z) - cyl_r
    var d_solid = sculpt_engrave_cylinder(p_solid, stock_s, cyl_r, a_seg, b_seg, depth, ENGRAVE_V, Float32(0.02), half_ang)
    rep.engrave_pass = (
        abs(d_floor_l) < Float32(2e-3)
        and abs(d_floor_l - d_floor_r) < Float32(1e-3)
        and d_clear > Float32(1e-3)
        and d_solid < Float32(-1e-3)
    )

    # Channel A: Multi-layer chipped coating exposes substrate (id=1) at exact depth, intact outer is enamel (id=0)
    var coat_thick = Float32(0.04)
    var coat_bevel = Float32(0.02)
    var intact = sculpt_chipped_coating(Float32(0.0), Float32(0.15), coat_thick, coat_bevel)
    var chipped = sculpt_chipped_coating(-coat_thick, Float32(-0.15), coat_thick, coat_bevel)
    rep.coating_chip_pass = (
        abs(intact[0]) < Float32(1e-5)
        and intact[1] == 0
        and abs(chipped[0]) < Float32(1e-5)
        and chipped[1] == 1
    )

    if not rep.wind_anchor_fixed:
        rep.passed = False
        rep.issues.append("wind_anchor_not_fixed")
    if rep.wind_max_inv_error >= Float32(2e-6):
        rep.passed = False
        rep.issues.append("wind_inv_error_exceeded")
    if rep.wind_normal_max_err >= Float32(5e-3):
        rep.passed = False
        rep.issues.append("wind_normal_jacobian_error")
    if not rep.engrave_pass:
        rep.passed = False
        rep.issues.append("cylinder_vcut_engrave_failed")
    if not rep.coating_chip_pass:
        rep.passed = False
        rep.issues.append("chipped_coating_id_failed")
    return rep^


# ---------------------------------------------------------------------------
# 7 Built-in Craft-Sculpted SDF Study Presets
# ---------------------------------------------------------------------------

def sculpt_study_names() -> List[String]:
    var out = List[String]()
    out.append("hammered_sphere")
    out.append("knurled_cylinder")
    out.append("gyroid_cube")
    out.append("panel_hull")
    out.append("terraced_mesa")
    out.append("coated_vessel")
    out.append("wind_blade")
    return out^


def build_sculpt_study_graph(name: String) -> SdfGraph:
    """Builds one of the 7 craft-sculpted `SdfGraph` study presets (defaults to `hammered_sphere`)."""
    var g = SdfGraph()
    if name == "knurled_cylinder":
        var c = g.cylinder(Float32(0.45), Float32(0.75), Vec3(), 0, Vec3(0.65, 0.67, 0.70))
        g.set_root(g.knurl(c, pitch=Float32(0.14), depth=Float32(0.014)))
    elif name == "gyroid_cube":
        var b = g.round_box(Vec3(0.62, 0.62, 0.62), Float32(0.08), Vec3(), 0, Vec3(0.78, 0.72, 0.60))
        g.set_root(g.gyroid_infill(b, scale=Float32(7.0), thickness=Float32(0.05)))
    elif name == "panel_hull":
        var b = g.round_box(Vec3(0.72, 0.48, 0.60), Float32(0.06), Vec3(), 0, Vec3(0.45, 0.50, 0.56))
        g.set_root(g.panels(b, panel_size=Float32(0.40), seam_width=Float32(0.025), seam_depth=Float32(0.018)))
    elif name == "terraced_mesa":
        var c = g.cone(Float32(0.85), Float32(1.10), Vec3(0.0, -0.35, 0.0), 0, Vec3(0.70, 0.52, 0.36))
        var t = g.terrace(c, step_h=Float32(0.18), depth=Float32(0.03), bevel=Float32(0.28))
        g.set_root(g.strata(t, layer_h=Float32(0.12), depth=Float32(0.015)))
    elif name == "coated_vessel":
        var outer = g.sphere(Float32(0.70), Vec3(), 0, Vec3(0.16, 0.42, 0.72))
        var chip = g.sphere(Float32(0.28), Vec3(0.55, 0.25, 0.35), 1, Vec3(0.42, 0.36, 0.30))
        g.set_root(g.coat_chip(outer, chip, thickness=Float32(0.04), bevel=Float32(0.02), substrate_material_id=1))
    elif name == "wind_blade":
        var stem = g.capsule(Vec3(0.0, -0.6, 0.0), Vec3(0.0, 0.75, 0.0), Float32(0.14), 0, Vec3(0.22, 0.58, 0.24))
        g.set_root(g.wind_deform(stem, anchor=Vec3(0.0, -0.6, 0.0), axis=Vec3(0.0, 1.0, 0.0), span=Float32(1.35), tip_bend=Float32(0.24), tip_twist_rad=Float32(0.45)))
    else:
        # hammered_sphere
        var s = g.sphere(Float32(0.72), Vec3(), 0, Vec3(0.76, 0.58, 0.34))
        g.set_root(g.hammered(s, cell_size=Float32(0.22), depth=Float32(0.022), seed=17))
    return g^
