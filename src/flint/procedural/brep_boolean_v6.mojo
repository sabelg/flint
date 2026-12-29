"""Unified Curved B-Rep Boolean & Watertight Trimmed-NURBS CDT Mesher (`flint.procedural.brep_boolean_v6`).

100% Pure Mojo 1.3 + MAX 26.8 GPU industrial curved B-Rep boolean & watertight tessellation engine
unifying the v6 computational geometry stack:
  - Exact predicates & SoS parity (`flint.procedural.brep_predicates`:
    `orient2d_exact`, `orient3d_exact`, `orient3d_sos`, `ray_tri_intersect_sos`, `incircle2d_exact`)
  - Radial-edge topology & PaveFiller unification (`flint.procedural.brep_topo`:
    `TopoBRep`, `CommonBlock`, `PaveBlock`)
  - Differential geometry & trimmed NURBS kernel (`flint.procedural.geom_kernel`:
    `AnalyticSurf3D`, `NurbsSurface3D`, `NurbsCurve3D`, `NurbsCurve2D`, `PCurve2D`,
    `TrimmedFace`, `UVLoop`, `CoEdge`, `Vec2d`, `Frame3d`)
  - Exact Analytic & General NURBS SSI solver (`flint.procedural.ssi_solver`:
    `intersect_analytic_surfaces`, `intersect_nurbs_surfaces`)
  - MAX 26.8 GPU LBVH broad-phase culling (`flint.procedural.cad_nurbs_gpu`:
    `broadphase_aabb_pairs_gpu`)

Pipeline:
  Stage 1: GPU Morton LBVH broad-phase AABB pair culling (`broadphase_aabb_pairs_gpu`).
  Stage 2: Exact SSI (`intersect_analytic_surfaces` for analytic pairs, exact rational NURBS
           lifting + `intersect_nurbs_surfaces` for NURBS pairs) with dual 2D UV `PCurve2D` loops.
  Stage 3: Edge paving, `TopoBRep` / `PaveBlock` / `CommonBlock` canonical vertex & edge welding,
           and 2D UV planar half-edge arrangement face splitting (handling both inner hole loops
           and open boundary-to-boundary cuts with zero T-junctions).
  Stage 4: Exact signed surface coincidence + `orient3d_sos` / `ray_tri_intersect_sos` parity
           classification (`IN`, `OUT`, `ON_SAME`, `ON_OPP`), boolean truth-table selection,
           outward re-orientation, and Same-Domain face merging.
  Mesher:  `tessellate_trimmed_brep_watertight` — discretizes each unique canonical 3D edge ONCE,
           triangulates each trimmed UV face (hole-bridging + `orient2d_exact` ear-clipping +
           interior Steiner refinement + constrained Lawson `incircle2d_exact` flips), lifts via
           `eval_d2` for exact analytic/NURBS normals, and audits `open_edges == 0` watertightness
           and exact Float64 volume.
"""

from std.collections import List
from std.math import abs, atan2, ceil, cos, log, max, min, sin, sqrt

from flint.procedural.brep import (
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    SURFACE_TORUS,
    Vec3d,
)
from flint.procedural.brep_predicates import (
    incircle2d_exact,
    orient2d_exact,
    orient3d_exact,
    ray_tri_intersect_sos,
)
from flint.procedural.brep_topo import CommonBlock, PaveBlock, TopoBRep
from flint.procedural.cad_nurbs_gpu import (
    broadphase_aabb_pairs_gpu,
    orient3d_exact_batch_gpu,
)
from flint.procedural.geom_kernel import (
    GEOM_HALF_PI,
    GEOM_PI,
    GEOM_TAU,
    AnalyticSurf3D,
    CoEdge,
    Frame3d,
    NurbsCurve2D,
    NurbsCurve3D,
    NurbsSurface3D,
    PCurve2D,
    SurfEval,
    TrimmedFace,
    UVLoop,
    Vec2d,
    Vec4d,
    basis_funs,
    clamp_f64,
    find_span,
    make_averaged_knots,
    make_clamped_uniform_knots,
    solve_linear_multi_rhs,
    vec3d_dist,
    vec3d_dist_sq,
    vec3d_neg,
    vec3d_normalize,
    wrap_angle_tau,
)
from flint.procedural.ssi_solver import (
    SSI_CURVE_HYPERBOLA,
    SSI_CURVE_LINE,
    SSI_CURVE_PARABOLA,
    SSICurve3D,
    SSIResult,
    intersect_analytic_surfaces,
    intersect_nurbs_surfaces,
)

comptime BOOL_UNION: Int = 0
comptime BOOL_SUBTRACT: Int = 1
comptime BOOL_INTERSECT: Int = 2

comptime CLASS_OUT: Int = 0
comptime CLASS_IN: Int = 1
comptime CLASS_ON_SAME: Int = 2
comptime CLASS_ON_OPP: Int = 3


# ============================================================================
# 1. Core Data Structures: `TrimmedBRepSolid` & Reports
# ============================================================================


@fieldwise_init
struct FaceAABB(Copyable, ImplicitlyCopyable, Movable):
    """Axis-aligned bounding box of a single trimmed face."""
    var min_pt: Vec3d
    var max_pt: Vec3d

    def overlaps(self, other: FaceAABB, pad: Float64 = 1.0e-5) -> Bool:
        if self.max_pt.x + pad < other.min_pt.x or other.max_pt.x + pad < self.min_pt.x:
            return False
        if self.max_pt.y + pad < other.min_pt.y or other.max_pt.y + pad < self.min_pt.y:
            return False
        if self.max_pt.z + pad < other.min_pt.z or other.max_pt.z + pad < self.min_pt.z:
            return False
        return True


struct TopoCurveEdge(Copyable, Movable):
    """Canonical shared 3D topological edge referenced by adjacent face `CoEdge`s."""
    var edge_id: Int
    var v0: Int
    var v1: Int
    var curve_3d: NurbsCurve3D
    var t0: Float64
    var t1: Float64
    var is_degenerate: Bool

    def __init__(
        out self,
        edge_id: Int,
        v0: Int,
        v1: Int,
        curve_3d: NurbsCurve3D,
        is_degenerate: Bool = False,
    ):
        var dom = curve_3d.domain() if len(curve_3d.ctrl_pts) > 0 else Vec2d(0.0, 1.0)
        self.edge_id = edge_id
        self.v0 = v0
        self.v1 = v1
        self.curve_3d = curve_3d.copy()
        self.t0 = dom.u
        self.t1 = dom.v
        self.is_degenerate = is_degenerate

    def __init__(out self, *, copy: Self):
        self.edge_id = copy.edge_id
        self.v0 = copy.v0
        self.v1 = copy.v1
        self.curve_3d = copy.curve_3d.copy()
        self.t0 = copy.t0
        self.t1 = copy.t1
        self.is_degenerate = copy.is_degenerate


@fieldwise_init
struct BoolBooleanReport(Copyable, ImplicitlyCopyable, Movable):
    """Diagnostic & verification report returned by `brep_boolean_curved`."""
    var used_gpu: Bool
    var broadphase_pairs: Int
    var ssi_curves_found: Int
    var max_ssi_residual: Float64
    var split_faces_count: Int
    var common_blocks_count: Int
    var merged_same_domain: Int
    var output_faces: Int
    var output_edges: Int


struct WatertightMeshReport(Copyable, Movable):
    """Watertight tessellation output & topological/geometric verification metrics."""
    var positions: List[Vec3d]
    var normals: List[Vec3d]
    var indices: List[Int]
    var vertex_count: Int
    var triangle_count: Int
    var unique_edges: Int
    var open_edges: Int
    var non_manifold_edges: Int
    var is_watertight: Bool
    var volume: Float64
    var surface_area: Float64

    def __init__(out self):
        self.positions = List[Vec3d]()
        self.normals = List[Vec3d]()
        self.indices = List[Int]()
        self.vertex_count = 0
        self.triangle_count = 0
        self.unique_edges = 0
        self.open_edges = 0
        self.non_manifold_edges = 0
        self.is_watertight = False
        self.volume = 0.0
        self.surface_area = 0.0

    def __init__(out self, *, copy: Self):
        self.positions = copy.positions.copy()
        self.normals = copy.normals.copy()
        self.indices = copy.indices.copy()
        self.vertex_count = copy.vertex_count
        self.triangle_count = copy.triangle_count
        self.unique_edges = copy.unique_edges
        self.open_edges = copy.open_edges
        self.non_manifold_edges = copy.non_manifold_edges
        self.is_watertight = copy.is_watertight
        self.volume = copy.volume
        self.surface_area = copy.surface_area


struct TrimmedBRepSolid(Copyable, Movable):
    """Unified curved B-Rep solid holding analytic & NURBS trimmed faces, shared 3D curves & AABBs."""
    var faces: List[TrimmedFace]
    var vertices: List[Vec3d]
    var edges: List[TopoCurveEdge]
    var face_aabbs: List[FaceAABB]
    var aabb_min: Vec3d
    var aabb_max: Vec3d
    var topo: TopoBRep
    var face_tags: List[Int32]
    var face_origins: List[String]

    def __init__(out self):
        self.faces = List[TrimmedFace]()
        self.vertices = List[Vec3d]()
        self.edges = List[TopoCurveEdge]()
        self.face_aabbs = List[FaceAABB]()
        self.aabb_min = Vec3d(0.0, 0.0, 0.0)
        self.aabb_max = Vec3d(0.0, 0.0, 0.0)
        self.topo = TopoBRep()
        self.face_tags = List[Int32]()
        self.face_origins = List[String]()

    def __init__(out self, *, copy: Self):
        self.faces = copy.faces.copy()
        self.vertices = copy.vertices.copy()
        self.edges = copy.edges.copy()
        self.face_aabbs = copy.face_aabbs.copy()
        self.aabb_min = copy.aabb_min
        self.aabb_max = copy.aabb_max
        self.topo = copy.topo.copy()
        self.face_tags = copy.face_tags.copy()
        self.face_origins = copy.face_origins.copy()

    def ensure_face_metadata(mut self, prefix: String = "face"):
        """Ensure `face_tags` and `face_origins` match `len(self.faces)`."""
        while len(self.face_tags) < len(self.faces):
            var idx = len(self.face_tags)
            self.face_tags.append(Int32(idx))
        while len(self.face_origins) < len(self.faces):
            var idx = len(self.face_origins)
            self.face_origins.append(prefix + ":" + String(idx))

    def add_vertex(mut self, p: Vec3d, tol: Float64 = 1.0e-7) -> Int:
        var tol2 = tol * tol
        for i in range(len(self.vertices)):
            if vec3d_dist_sq(self.vertices[i], p) <= tol2:
                return i
        var idx = len(self.vertices)
        self.vertices.append(p)
        return idx

    def add_edge(
        mut self,
        v0: Int,
        v1: Int,
        curve_3d: NurbsCurve3D,
        is_degenerate: Bool = False,
    ) -> Int:
        var eid = len(self.edges)
        self.edges.append(TopoCurveEdge(eid, v0, v1, curve_3d, is_degenerate))
        return eid

    def recompute_aabbs(mut self):
        self.face_aabbs = List[FaceAABB]()
        var smin = Vec3d(1.0e300, 1.0e300, 1.0e300)
        var smax = Vec3d(-1.0e300, -1.0e300, -1.0e300)
        for fi in range(len(self.faces)):
            var bb = _compute_face_aabb(self.faces[fi])
            self.face_aabbs.append(bb)
            smin = Vec3d(
                min(smin.x, bb.min_pt.x),
                min(smin.y, bb.min_pt.y),
                min(smin.z, bb.min_pt.z),
            )
            smax = Vec3d(
                max(smax.x, bb.max_pt.x),
                max(smax.y, bb.max_pt.y),
                max(smax.z, bb.max_pt.z),
            )
        if len(self.faces) > 0:
            self.aabb_min = smin
            self.aabb_max = smax
        else:
            self.aabb_min = Vec3d(0.0, 0.0, 0.0)
            self.aabb_max = Vec3d(0.0, 0.0, 0.0)


struct SolidShellInfo(Copyable, Movable):
    """Connected B-Rep shell metadata distinguishing outer solid shells from inner void cavities."""
    var shell_id: Int
    var is_void: Bool
    var face_indices: List[Int]
    var signed_volume: Float64

    def __init__(
        out self,
        shell_id: Int = 0,
        is_void: Bool = False,
        face_indices: List[Int] = List[Int](),
        signed_volume: Float64 = 0.0,
    ):
        self.shell_id = shell_id
        self.is_void = is_void
        self.face_indices = face_indices.copy()
        self.signed_volume = signed_volume

    def __init__(out self, *, copy: Self):
        self.shell_id = copy.shell_id
        self.is_void = copy.is_void
        self.face_indices = copy.face_indices.copy()
        self.signed_volume = copy.signed_volume


# ============================================================================
# 2. Curve Fitting, UV Projection, AABB & Analytic-to-NURBS Helpers
# ============================================================================


def _face_uv_bounds(face: TrimmedFace) -> Tuple[Vec2d, Vec2d]:
    var poly = face.outer_loop.sample_polygon(16)
    if len(poly) == 0:
        if face.use_nurbs:
            var du = face.nurbs_surf.domain_u()
            var dv = face.nurbs_surf.domain_v()
            return (Vec2d(du.u, dv.u), Vec2d(du.v, dv.v))
        return (Vec2d(0.0, 0.0), Vec2d(1.0, 1.0))
    var u0 = poly[0].u
    var v0 = poly[0].v
    var u1 = poly[0].u
    var v1 = poly[0].v
    for i in range(1, len(poly)):
        u0 = min(u0, poly[i].u)
        v0 = min(v0, poly[i].v)
        u1 = max(u1, poly[i].u)
        v1 = max(v1, poly[i].v)
    return (Vec2d(u0, v0), Vec2d(u1, v1))


def _compute_face_aabb(face: TrimmedFace) -> FaceAABB:
    var bmin = Vec3d(1.0e300, 1.0e300, 1.0e300)
    var bmax = Vec3d(-1.0e300, -1.0e300, -1.0e300)
    var poly = face.outer_loop.sample_polygon(16)
    for i in range(len(poly)):
        var p = face.eval_point(poly[i].u, poly[i].v)
        bmin = Vec3d(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
        bmax = Vec3d(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))

    var uvb = _face_uv_bounds(face)
    var u0 = uvb[0].u
    var v0 = uvb[0].v
    var u1 = uvb[1].u
    var v1 = uvb[1].v
    var n_grid_u = 7
    var n_grid_v = 7
    if face.use_nurbs:
        n_grid_u = max(7, min(17, face.nurbs_surf.num_u * 2 + 1))
        n_grid_v = max(7, min(33, face.nurbs_surf.num_v * 2 + 1))
    for iu in range(n_grid_u):
        var u = u0 + (u1 - u0) * (Float64(iu) / Float64(n_grid_u - 1))
        for iv in range(n_grid_v):
            var v = v0 + (v1 - v0) * (Float64(iv) / Float64(n_grid_v - 1))
            if face.contains_uv(Vec2d(u, v), 12):
                var p = face.eval_point(u, v)
                bmin = Vec3d(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
                bmax = Vec3d(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
    return FaceAABB(bmin, bmax)


def _unwrap_u_to_range(u_in: Float64, u_lo: Float64, u_hi: Float64) -> Float64:
    """Unwrap periodic angle `u_in` into `[u_lo, u_hi]` (or closest equivalent modulo 2*pi)."""
    var u = u_in
    var mid = 0.5 * (u_lo + u_hi)
    while u < mid - GEOM_PI:
        u += GEOM_TAU
    while u > mid + GEOM_PI:
        u -= GEOM_TAU
    if u < u_lo - 1.0e-6 and u + GEOM_TAU <= u_hi + 1.0e-6:
        u += GEOM_TAU
    elif u > u_hi + 1.0e-6 and u - GEOM_TAU >= u_lo - 1.0e-6:
        u -= GEOM_TAU
    return u


def _project_point_nurbs(surf: NurbsSurface3D, p: Vec3d) -> Vec2d:
    """Newton-Raphson orthogonal projection onto a `NurbsSurface3D`."""
    var du = surf.domain_u()
    var dv = surf.domain_v()
    var best_u = 0.5 * (du.u + du.v)
    var best_v = 0.5 * (dv.u + dv.v)
    var best_d2 = 1.0e300
    var n_gu = max(9, min(19, surf.num_u * 2 + 1))
    var n_gv = max(9, min(49, surf.num_v * 2 + 1))
    for iu in range(n_gu):
        var u = du.u + (du.v - du.u) * (Float64(iu) / Float64(n_gu - 1))
        for iv in range(n_gv):
            var v = dv.u + (dv.v - dv.u) * (Float64(iv) / Float64(n_gv - 1))
            var d2 = vec3d_dist_sq(surf.eval_point(u, v), p)
            if d2 < best_d2:
                best_d2 = d2
                best_u = u
                best_v = v

    var u = best_u
    var v = best_v
    for _ in range(25):
        var ev = surf.eval_d2(u, v)
        var r = ev.p - p
        var g1 = r.dot(ev.du)
        var g2 = r.dot(ev.dv)
        if abs(g1) + abs(g2) <= 1.0e-14:
            break
        var a11 = ev.E + r.dot(ev.duu)
        var a12 = ev.F + r.dot(ev.duv)
        var a22 = ev.G + r.dot(ev.dvv)
        var det = a11 * a22 - a12 * a12
        if abs(det) <= 1.0e-18:
            a11 = ev.E + 1.0e-12
            a12 = ev.F
            a22 = ev.G + 1.0e-12
            det = a11 * a22 - a12 * a12
        if abs(det) <= 1.0e-18:
            break
        var step_u = -(a22 * g1 - a12 * g2) / det
        var step_v = -(-a12 * g1 + a11 * g2) / det
        var u_next = clamp_f64(u + step_u, du.u, du.v)
        var v_next = clamp_f64(v + step_v, dv.u, dv.v)
        if abs(u_next - u) + abs(v_next - v) < 1.0e-13:
            u = u_next
            v = v_next
            break
        u = u_next
        v = v_next
    return Vec2d(u, v)


def _project_point_on_face(
    face: TrimmedFace,
    p: Vec3d,
    u_lo: Float64,
    u_hi: Float64,
    v_lo: Float64 = -1.0e30,
    v_hi: Float64 = 1.0e30,
) -> Vec2d:
    if face.use_nurbs:
        return _project_point_nurbs(face.nurbs_surf, p)
    var uv = face.analytic_surf.project(p)
    var k = face.analytic_surf.kind
    if k == SURFACE_CYLINDER or k == SURFACE_SPHERE or k == SURFACE_CONE or k == SURFACE_TORUS:
        var u_u = _unwrap_u_to_range(uv.u, u_lo, u_hi)
        var v_u = uv.v
        if k == SURFACE_TORUS and v_lo > -1.0e20:
            v_u = _unwrap_u_to_range(uv.v, v_lo, v_hi)
        uv = Vec2d(u_u, v_u)
    return uv


def _fit_nurbs_curve_2d(pts: List[Vec2d], params: List[Float64]) -> NurbsCurve2D:
    """Interpolate 2D UV points at given strictly increasing `params` as a cubic/lower B-spline."""
    var m = len(pts)
    if m <= 1:
        return NurbsCurve2D()
    if m == 2:
        var k2 = List[Float64]()
        k2.append(params[0])
        k2.append(params[0])
        k2.append(params[1])
        k2.append(params[1])
        return NurbsCurve2D.from_points(1, k2, pts)

    var p = min(3, m - 1)
    var knots = make_averaged_knots(params, p)
    var mat = List[Float64](length=m * m, fill=0.0)
    var rhs = List[Float64](length=m * 2, fill=0.0)
    for row in range(m):
        var t = params[row]
        var sp = find_span(m - 1, p, t, knots)
        var N = basis_funs(sp, t, p, knots)
        for j in range(p + 1):
            mat[row * m + (sp - p + j)] = N[j]
        rhs[row * 2 + 0] = pts[row].u
        rhs[row * 2 + 1] = pts[row].v
    var sol = solve_linear_multi_rhs(mat, rhs, m, 2)
    var cpts = List[Vec3d]()
    for i in range(m):
        cpts.append(Vec3d(sol[i * 2 + 0], sol[i * 2 + 1], 1.0))
    return NurbsCurve2D(p, knots, cpts)


def _fit_nurbs_curve_3d(pts: List[Vec3d], params: List[Float64]) -> NurbsCurve3D:
    """Interpolate 3D points at given strictly increasing `params` as a cubic/lower B-spline."""
    var m = len(pts)
    if m <= 1:
        return NurbsCurve3D()
    if m == 2:
        var k2 = List[Float64]()
        k2.append(params[0])
        k2.append(params[0])
        k2.append(params[1])
        k2.append(params[1])
        return NurbsCurve3D.from_points(1, k2, pts)

    var p = min(3, m - 1)
    var knots = make_averaged_knots(params, p)
    var mat = List[Float64](length=m * m, fill=0.0)
    var rhs = List[Float64](length=m * 3, fill=0.0)
    for row in range(m):
        var t = params[row]
        var sp = find_span(m - 1, p, t, knots)
        var N = basis_funs(sp, t, p, knots)
        for j in range(p + 1):
            mat[row * m + (sp - p + j)] = N[j]
        rhs[row * 3 + 0] = pts[row].x
        rhs[row * 3 + 1] = pts[row].y
        rhs[row * 3 + 2] = pts[row].z
    var sol = solve_linear_multi_rhs(mat, rhs, m, 3)
    var cpts = List[Vec4d]()
    for i in range(m):
        cpts.append(Vec4d(sol[i * 3 + 0], sol[i * 3 + 1], sol[i * 3 + 2], 1.0))
    return NurbsCurve3D(p, knots, cpts)


def _fit_pcurve_for_curve_3d(
    face: TrimmedFace,
    curve_3d: NurbsCurve3D,
    u_lo: Float64,
    u_hi: Float64,
    n_samples: Int = 25,
    v_lo: Float64 = -1.0e30,
    v_hi: Float64 = 1.0e30,
) -> PCurve2D:
    """Fit a same-parameter `PCurve2D` on `face` matching `curve_3d` over its exact domain."""
    var dom = curve_3d.domain()
    if curve_3d.degree == 1 and len(curve_3d.ctrl_pts) == 2 and not face.use_nurbs and face.analytic_surf.kind == SURFACE_PLANE:
        var uv0 = _project_point_on_face(face, curve_3d.eval_point(dom.u), u_lo, u_hi)
        var uv1 = _project_point_on_face(face, curve_3d.eval_point(dom.v), u_lo, u_hi)
        var pts2 = List[Vec2d]()
        pts2.append(uv0)
        pts2.append(uv1)
        var pr2 = List[Float64]()
        pr2.append(dom.u)
        pr2.append(dom.v)
        return PCurve2D(_fit_nurbs_curve_2d(pts2, pr2), dom.u, dom.v)

    var m = max(5, n_samples)
    var pts = List[Vec2d]()
    var params = List[Float64]()
    var is_periodic_u = (not face.use_nurbs) and (
        face.analytic_surf.kind == SURFACE_CYLINDER
        or face.analytic_surf.kind == SURFACE_SPHERE
        or face.analytic_surf.kind == SURFACE_CONE
        or face.analytic_surf.kind == SURFACE_TORUS
    )
    var is_periodic_v = (not face.use_nurbs) and (
        face.analytic_surf.kind == SURFACE_TORUS
    )
    var has_pole_u = (not face.use_nurbs) and (
        face.analytic_surf.kind == SURFACE_CONE
        or face.analytic_surf.kind == SURFACE_SPHERE
    )
    var first_singular = False
    var last_singular = False
    for i in range(m):
        var frac = Float64(i) / Float64(m - 1)
        var t = dom.u + (dom.v - dom.u) * frac
        var p3 = curve_3d.eval_point(t)
        var uv = _project_point_on_face(face, p3, u_lo, u_hi, v_lo, v_hi)
        if has_pole_u and (i == 0 or i == m - 1):
            var dl = face.analytic_surf.frame.to_local_point(p3)
            if dl.x * dl.x + dl.y * dl.y <= 1.0e-18:
                if i == 0:
                    first_singular = True
                else:
                    last_singular = True
        if i > 0 and is_periodic_u and not (i == 1 and first_singular):
            # Maintain continuous unwrapped u along the curve
            var prev_u = pts[i - 1].u
            while uv.u - prev_u > GEOM_PI:
                uv.u -= GEOM_TAU
            while uv.u - prev_u < -GEOM_PI:
                uv.u += GEOM_TAU
        if i > 0 and is_periodic_v:
            var prev_v = pts[i - 1].v
            while uv.v - prev_v > GEOM_PI:
                uv.v -= GEOM_TAU
            while uv.v - prev_v < -GEOM_PI:
                uv.v += GEOM_TAU
        pts.append(uv)
        params.append(t)

    if first_singular and m >= 2:
        pts[0] = Vec2d(pts[1].u, pts[0].v)
    if last_singular and m >= 2:
        pts[m - 1] = Vec2d(pts[m - 2].u, pts[m - 1].v)

    # Ensure unwrapped periodic curve midpoint lands inside [u_lo, u_hi] (and [v_lo, v_hi] for Torus)
    if is_periodic_u and m > 0:
        var mid_u = pts[m // 2].u
        var shift = 0.0
        if mid_u < u_lo - 1.0e-4 and mid_u + GEOM_TAU <= u_hi + 1.0e-4:
            shift = GEOM_TAU
        elif mid_u > u_hi + 1.0e-4 and mid_u - GEOM_TAU >= u_lo - 1.0e-4:
            shift = -GEOM_TAU
        if shift != 0.0:
            for i in range(m):
                pts[i] = Vec2d(pts[i].u + shift, pts[i].v)

    if is_periodic_v and m > 0 and v_lo > -1.0e20:
        var mid_v = pts[m // 2].v
        var shift_v = 0.0
        if mid_v < v_lo - 1.0e-4 and mid_v + GEOM_TAU <= v_hi + 1.0e-4:
            shift_v = GEOM_TAU
        elif mid_v > v_hi + 1.0e-4 and mid_v - GEOM_TAU >= v_lo - 1.0e-4:
            shift_v = -GEOM_TAU
        if shift_v != 0.0:
            for i in range(m):
                pts[i] = Vec2d(pts[i].u, pts[i].v + shift_v)

    return PCurve2D(_fit_nurbs_curve_2d(pts, params), dom.u, dom.v)


def _subcurve_3d(curve: NurbsCurve3D, ta: Float64, tb: Float64) -> NurbsCurve3D:
    """Extract sub-curve on `[ta, tb]` reparameterized to `[0, 1]`."""
    if curve.degree == 1 and len(curve.ctrl_pts) == 2:
        return NurbsCurve3D.make_line(curve.eval_point(ta), curve.eval_point(tb))
    var m = 25
    var pts = List[Vec3d]()
    var params = List[Float64]()
    for i in range(m):
        var s = Float64(i) / Float64(m - 1)
        var t = ta + (tb - ta) * s
        pts.append(curve.eval_point(t))
        params.append(s)
    return _fit_nurbs_curve_3d(pts, params)


def _subpcurve_2d(pcurve: PCurve2D, ta: Float64, tb: Float64) -> PCurve2D:
    """Extract sub-pcurve on `[ta, tb]` reparameterized to `[0, 1]`."""
    if pcurve.curve.degree == 1 and len(pcurve.curve.ctrl_pts) == 2:
        return PCurve2D(NurbsCurve2D.make_line(pcurve.eval(ta), pcurve.eval(tb)), 0.0, 1.0)
    var m = 25
    var pts = List[Vec2d]()
    var params = List[Float64]()
    for i in range(m):
        var s = Float64(i) / Float64(m - 1)
        var t = ta + (tb - ta) * s
        pts.append(pcurve.eval(t))
        params.append(s)
    return PCurve2D(_fit_nurbs_curve_2d(pts, params), 0.0, 1.0)


def _analytic_face_to_nurbs(face: TrimmedFace) -> NurbsSurface3D:
    """Convert an `AnalyticSurf3D` trimmed face over its UV box into an exact rational `NurbsSurface3D`."""
    var uvb = _face_uv_bounds(face)
    var u0 = uvb[0].u
    var v0 = uvb[0].v
    var u1 = uvb[1].u
    var v1 = uvb[1].v
    var s = face.analytic_surf

    if s.kind == SURFACE_PLANE:
        return NurbsSurface3D.make_bilinear(
            s.eval_point(u0, v0),
            s.eval_point(u1, v0),
            s.eval_point(u0, v1),
            s.eval_point(u1, v1),
        )

    if s.kind == SURFACE_CYLINDER:
        var fr0 = Frame3d(
            s.frame.origin + s.frame.z_dir * v0,
            s.frame.x_dir,
            s.frame.y_dir,
            s.frame.z_dir,
        )
        var arc = NurbsCurve3D.make_circle_arc(fr0, s.radius, u0, u1)
        var nu = len(arc.ctrl_pts)
        var kv = make_clamped_uniform_knots(2, 1)
        var cpts = List[Vec4d]()
        var dz = s.frame.z_dir * (v1 - v0)
        for i in range(nu):
            var cp = arc.ctrl_pts[i]
            var p0 = cp.to_vec3d()
            cpts.append(Vec4d.from_point_weight(p0, cp.w))
            cpts.append(Vec4d.from_point_weight(p0 + dz, cp.w))
        return NurbsSurface3D(arc.degree, 1, arc.knots, kv, nu, 2, cpts)

    if s.kind == SURFACE_SPHERE:
        var arc_u = NurbsCurve3D.make_circle_arc(Frame3d.identity(), 1.0, u0, u1)
        var arc_v = NurbsCurve3D.make_circle_arc(Frame3d.identity(), 1.0, v0, v1)
        var nu = len(arc_u.ctrl_pts)
        var nv = len(arc_v.ctrl_pts)
        var cpts = List[Vec4d]()
        var O = s.frame.origin
        var X = s.frame.x_dir
        var Y = s.frame.y_dir
        var Z = s.frame.z_dir
        var R = s.radius
        for i in range(nu):
            var cu_pt = arc_u.ctrl_pts[i].to_vec3d()
            var wu = arc_u.ctrl_pts[i].w
            for j in range(nv):
                var cv_pt = arc_v.ctrl_pts[j].to_vec3d()
                var wv = arc_v.ctrl_pts[j].w
                var p = O + (X * (cu_pt.x * cv_pt.x) + Y * (cu_pt.y * cv_pt.x) + Z * cv_pt.y) * R
                cpts.append(Vec4d.from_point_weight(p, wu * wv))
        return NurbsSurface3D(
            arc_u.degree, arc_v.degree, arc_u.knots, arc_v.knots, nu, nv, cpts
        )

    if s.kind == SURFACE_CONE:
        var arc_u = NurbsCurve3D.make_circle_arc(Frame3d.identity(), 1.0, u0, u1)
        var nu = len(arc_u.ctrl_pts)
        var kv = make_clamped_uniform_knots(2, 1)
        var ca = cos(s.half_angle)
        var sa = sin(s.half_angle)
        var r0 = s.radius + v0 * sa
        var r1 = s.radius + v1 * sa
        var z0 = v0 * ca
        var z1 = v1 * ca
        var O = s.frame.origin
        var X = s.frame.x_dir
        var Y = s.frame.y_dir
        var Z = s.frame.z_dir
        var cpts = List[Vec4d]()
        for i in range(nu):
            var cu_pt = arc_u.ctrl_pts[i].to_vec3d()
            var wu = arc_u.ctrl_pts[i].w
            var er = X * cu_pt.x + Y * cu_pt.y
            var p0 = O + er * r0 + Z * z0
            var p1 = O + er * r1 + Z * z1
            cpts.append(Vec4d.from_point_weight(p0, wu))
            cpts.append(Vec4d.from_point_weight(p1, wu))
        return NurbsSurface3D(arc_u.degree, 1, arc_u.knots, kv, nu, 2, cpts)

    if s.kind == SURFACE_TORUS:
        var arc_u = NurbsCurve3D.make_circle_arc(Frame3d.identity(), 1.0, u0, u1)
        var arc_v = NurbsCurve3D.make_circle_arc(Frame3d.identity(), 1.0, v0, v1)
        var nu = len(arc_u.ctrl_pts)
        var nv = len(arc_v.ctrl_pts)
        var cpts = List[Vec4d]()
        var O = s.frame.origin
        var X = s.frame.x_dir
        var Y = s.frame.y_dir
        var Z = s.frame.z_dir
        var R = s.radius
        var r = s.minor_radius
        for i in range(nu):
            var cu_pt = arc_u.ctrl_pts[i].to_vec3d()
            var wu = arc_u.ctrl_pts[i].w
            var er = X * cu_pt.x + Y * cu_pt.y
            for j in range(nv):
                var cv_pt = arc_v.ctrl_pts[j].to_vec3d()
                var wv = arc_v.ctrl_pts[j].w
                var rho = R + r * cv_pt.x
                var p = O + er * rho + Z * (r * cv_pt.y)
                cpts.append(Vec4d.from_point_weight(p, wu * wv))
        return NurbsSurface3D(
            arc_u.degree, arc_v.degree, arc_u.knots, arc_v.knots, nu, nv, cpts
        )

    # Fallback: sample bilinear/bicubic grid
    var ku = make_clamped_uniform_knots(4, 3)
    var kv = make_clamped_uniform_knots(4, 3)
    var pts = List[Vec3d]()
    for iu in range(4):
        var u = u0 + (u1 - u0) * (Float64(iu) / 3.0)
        for iv in range(4):
            var v = v0 + (v1 - v0) * (Float64(iv) / 3.0)
            pts.append(s.eval_point(u, v))
    return NurbsSurface3D.from_grid(3, 3, ku, kv, 4, 4, pts)


# ============================================================================
# 3. Solid Constructors (`Box`, `Cylinder`, `Sphere`, `NURBS Saddle Slab`)
# ============================================================================


def _make_planar_rect_face(
    mut solid: TrimmedBRepSolid,
    frame: Frame3d,
    e0: Int,
    s0: Bool,
    e1: Int,
    s1: Bool,
    e2: Int,
    s2: Bool,
    e3: Int,
    s3: Bool,
) -> TrimmedFace:
    var surf = AnalyticSurf3D.make_plane_frame(frame)
    var face = TrimmedFace(surf, True)
    var loop = UVLoop(True)

    var eids = Array[Int, 4](fill=0)
    eids[0] = e0
    eids[1] = e1
    eids[2] = e2
    eids[3] = e3
    var senses = Array[Bool, 4](fill=True)
    senses[0] = s0
    senses[1] = s1
    senses[2] = s2
    senses[3] = s3

    for k in range(4):
        var eid = eids[k]
        var ss = senses[k]
        var edge = solid.edges[eid].copy()
        var p_start = solid.vertices[edge.v0]
        var p_end = solid.vertices[edge.v1]
        var uv_a = surf.project(p_start)
        var uv_b = surf.project(p_end)
        var pc = PCurve2D(NurbsCurve2D.make_line(uv_a, uv_b), 0.0, 1.0)
        loop.add_coedge(CoEdge(eid, edge.curve_3d, pc, ss))

    face.set_outer_loop(loop)
    return face^


def make_trimmed_box(min_pt: Vec3d, max_pt: Vec3d) -> TrimmedBRepSolid:
    """Construct a watertight 6-face exact planar `TrimmedBRepSolid` box."""
    var solid = TrimmedBRepSolid()
    var x0 = min_pt.x
    var y0 = min_pt.y
    var z0 = min_pt.z
    var x1 = max_pt.x
    var y1 = max_pt.y
    var z1 = max_pt.z

    var v000 = solid.add_vertex(Vec3d(x0, y0, z0))
    var v100 = solid.add_vertex(Vec3d(x1, y0, z0))
    var v110 = solid.add_vertex(Vec3d(x1, y1, z0))
    var v010 = solid.add_vertex(Vec3d(x0, y1, z0))
    var v001 = solid.add_vertex(Vec3d(x0, y0, z1))
    var v101 = solid.add_vertex(Vec3d(x1, y0, z1))
    var v111 = solid.add_vertex(Vec3d(x1, y1, z1))
    var v011 = solid.add_vertex(Vec3d(x0, y1, z1))

    # 12 canonical edges
    var e_b0 = solid.add_edge(v000, v100, NurbsCurve3D.make_line(solid.vertices[v000], solid.vertices[v100]))
    var e_b1 = solid.add_edge(v100, v110, NurbsCurve3D.make_line(solid.vertices[v100], solid.vertices[v110]))
    var e_b2 = solid.add_edge(v110, v010, NurbsCurve3D.make_line(solid.vertices[v110], solid.vertices[v010]))
    var e_b3 = solid.add_edge(v010, v000, NurbsCurve3D.make_line(solid.vertices[v010], solid.vertices[v000]))

    var e_t0 = solid.add_edge(v001, v101, NurbsCurve3D.make_line(solid.vertices[v001], solid.vertices[v101]))
    var e_t1 = solid.add_edge(v101, v111, NurbsCurve3D.make_line(solid.vertices[v101], solid.vertices[v111]))
    var e_t2 = solid.add_edge(v111, v011, NurbsCurve3D.make_line(solid.vertices[v111], solid.vertices[v011]))
    var e_t3 = solid.add_edge(v011, v001, NurbsCurve3D.make_line(solid.vertices[v011], solid.vertices[v001]))

    var e_v0 = solid.add_edge(v000, v001, NurbsCurve3D.make_line(solid.vertices[v000], solid.vertices[v001]))
    var e_v1 = solid.add_edge(v100, v101, NurbsCurve3D.make_line(solid.vertices[v100], solid.vertices[v101]))
    var e_v2 = solid.add_edge(v110, v111, NurbsCurve3D.make_line(solid.vertices[v110], solid.vertices[v111]))
    var e_v3 = solid.add_edge(v010, v011, NurbsCurve3D.make_line(solid.vertices[v010], solid.vertices[v011]))

    # -Z face: v000 -> v010 -> v110 -> v100
    var f_nz = _make_planar_rect_face(
        solid,
        Frame3d(Vec3d(x0, y0, z0), Vec3d(0.0, 1.0, 0.0), Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 0.0, -1.0)),
        e_b3, False, e_b2, False, e_b1, False, e_b0, False,
    )
    # +Z face: v001 -> v101 -> v111 -> v011
    var f_pz = _make_planar_rect_face(
        solid,
        Frame3d(Vec3d(x0, y0, z1), Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 1.0, 0.0), Vec3d(0.0, 0.0, 1.0)),
        e_t0, True, e_t1, True, e_t2, True, e_t3, True,
    )
    # -Y face: v000 -> v100 -> v101 -> v001
    var f_ny = _make_planar_rect_face(
        solid,
        Frame3d(Vec3d(x0, y0, z0), Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), Vec3d(0.0, -1.0, 0.0)),
        e_b0, True, e_v1, True, e_t0, False, e_v0, False,
    )
    # +Y face: v010 -> v011 -> v111 -> v110
    var f_py = _make_planar_rect_face(
        solid,
        Frame3d(Vec3d(x0, y1, z0), Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 1.0, 0.0)),
        e_v3, True, e_t2, False, e_v2, False, e_b2, True,
    )
    # -X face: v000 -> v001 -> v011 -> v010
    var f_nx = _make_planar_rect_face(
        solid,
        Frame3d(Vec3d(x0, y0, z0), Vec3d(0.0, 0.0, 1.0), Vec3d(0.0, 1.0, 0.0), Vec3d(-1.0, 0.0, 0.0)),
        e_v0, True, e_t3, False, e_v3, False, e_b3, True,
    )
    # +X face: v100 -> v110 -> v111 -> v101
    var f_px = _make_planar_rect_face(
        solid,
        Frame3d(Vec3d(x1, y0, z0), Vec3d(0.0, 1.0, 0.0), Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0)),
        e_b1, True, e_v2, True, e_t1, False, e_v1, False,
    )

    solid.faces.append(f_nz^)
    solid.faces.append(f_pz^)
    solid.faces.append(f_ny^)
    solid.faces.append(f_py^)
    solid.faces.append(f_nx^)
    solid.faces.append(f_px^)
    solid.face_tags.append(Int32(0)); solid.face_origins.append("box:-z")
    solid.face_tags.append(Int32(1)); solid.face_origins.append("box:+z")
    solid.face_tags.append(Int32(2)); solid.face_origins.append("box:-y")
    solid.face_tags.append(Int32(3)); solid.face_origins.append("box:+y")
    solid.face_tags.append(Int32(4)); solid.face_origins.append("box:-x")
    solid.face_tags.append(Int32(5)); solid.face_origins.append("box:+x")
    solid.recompute_aabbs()
    return solid^


def make_trimmed_cylinder(
    origin: Vec3d, axis: Vec3d, radius: Float64, height: Float64
) -> TrimmedBRepSolid:
    """Construct a watertight 4-face exact analytic cylinder (2 half-cylinders + top/bottom caps)."""
    var solid = TrimmedBRepSolid()
    var cyl = AnalyticSurf3D.make_cylinder(origin, axis, radius)
    var fr = cyl.frame
    var R = radius
    var H = height

    var vb0 = solid.add_vertex(fr.to_world_point(Vec3d(R, 0.0, 0.0)))
    var vb1 = solid.add_vertex(fr.to_world_point(Vec3d(-R, 0.0, 0.0)))
    var vt0 = solid.add_vertex(fr.to_world_point(Vec3d(R, 0.0, H)))
    var vt1 = solid.add_vertex(fr.to_world_point(Vec3d(-R, 0.0, H)))

    var fr_bot = fr
    var fr_top = Frame3d(fr.origin + fr.z_dir * H, fr.x_dir, fr.y_dir, fr.z_dir)
    var eb0_c = NurbsCurve3D.make_circle_arc(fr_bot, R, 0.0, GEOM_PI)
    var eb1_c = NurbsCurve3D.make_circle_arc(fr_bot, R, GEOM_PI, GEOM_TAU)
    var et0_c = NurbsCurve3D.make_circle_arc(fr_top, R, 0.0, GEOM_PI)
    var et1_c = NurbsCurve3D.make_circle_arc(fr_top, R, GEOM_PI, GEOM_TAU)
    var es0_c = NurbsCurve3D.make_line(solid.vertices[vb0], solid.vertices[vt0])
    var es1_c = NurbsCurve3D.make_line(solid.vertices[vb1], solid.vertices[vt1])

    var eb0 = solid.add_edge(vb0, vb1, eb0_c)
    var eb1 = solid.add_edge(vb1, vb0, eb1_c)
    var et0 = solid.add_edge(vt0, vt1, et0_c)
    var et1 = solid.add_edge(vt1, vt0, et1_c)
    var es0 = solid.add_edge(vb0, vt0, es0_c)
    var es1 = solid.add_edge(vb1, vt1, es1_c)

    # Half-cylinder 0: u in [0, pi], v in [0, H]
    var f_c0 = TrimmedFace(cyl, True)
    var l_c0 = UVLoop(True)
    l_c0.add_coedge(CoEdge(eb0, eb0_c, _fit_pcurve_for_curve_3d(f_c0, eb0_c, 0.0, GEOM_PI), True))
    l_c0.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, H)), 0.0, 1.0), True))
    l_c0.add_coedge(CoEdge(et0, et0_c, _fit_pcurve_for_curve_3d(f_c0, et0_c, 0.0, GEOM_PI), False))
    l_c0.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, H)), 0.0, 1.0), False))
    f_c0.set_outer_loop(l_c0)

    # Half-cylinder 1: u in [pi, 2*pi], v in [0, H]
    var f_c1 = TrimmedFace(cyl, True)
    var l_c1 = UVLoop(True)
    l_c1.add_coedge(CoEdge(eb1, eb1_c, _fit_pcurve_for_curve_3d(f_c1, eb1_c, GEOM_PI, GEOM_TAU), True))
    l_c1.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_TAU, 0.0), Vec2d(GEOM_TAU, H)), 0.0, 1.0), True))
    l_c1.add_coedge(CoEdge(et1, et1_c, _fit_pcurve_for_curve_3d(f_c1, et1_c, GEOM_PI, GEOM_TAU), False))
    l_c1.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, H)), 0.0, 1.0), False))
    f_c1.set_outer_loop(l_c1)

    # Top cap (+Z)
    var s_top = AnalyticSurf3D.make_plane_frame(fr_top)
    var f_top = TrimmedFace(s_top, True)
    var l_top = UVLoop(True)
    l_top.add_coedge(CoEdge(et0, et0_c, PCurve2D(NurbsCurve2D.make_circle_arc(Vec2d(0.0, 0.0), R, 0.0, GEOM_PI), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et1, et1_c, PCurve2D(NurbsCurve2D.make_circle_arc(Vec2d(0.0, 0.0), R, GEOM_PI, GEOM_TAU), 0.0, 1.0), True))
    f_top.set_outer_loop(l_top)

    # Bottom cap (-Z): frame has y_dir = -fr.y_dir, z_dir = -fr.z_dir
    var fr_bot_out = Frame3d(fr.origin, fr.x_dir, vec3d_neg(fr.y_dir), vec3d_neg(fr.z_dir))
    var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot_out)
    var f_bot = TrimmedFace(s_bot, True)
    var l_bot = UVLoop(True)
    # In fr_bot_out, eb1 goes from (-R, 0) through (0, +R) to (+R, 0) in reverse -> CCW is eb1(-) then eb0(-)
    l_bot.add_coedge(CoEdge(eb1, eb1_c, _fit_pcurve_for_curve_3d(f_bot, eb1_c, -R, R), False))
    l_bot.add_coedge(CoEdge(eb0, eb0_c, _fit_pcurve_for_curve_3d(f_bot, eb0_c, -R, R), False))
    f_bot.set_outer_loop(l_bot)

    solid.faces.append(f_c0^)
    solid.faces.append(f_c1^)
    solid.faces.append(f_top^)
    solid.faces.append(f_bot^)
    solid.face_tags.append(Int32(0)); solid.face_origins.append("cyl:wall0")
    solid.face_tags.append(Int32(1)); solid.face_origins.append("cyl:wall1")
    solid.face_tags.append(Int32(2)); solid.face_origins.append("cyl:top")
    solid.face_tags.append(Int32(3)); solid.face_origins.append("cyl:bot")
    solid.recompute_aabbs()
    return solid^


def make_trimmed_sphere(center: Vec3d, radius: Float64) -> TrimmedBRepSolid:
    """Construct a watertight 4-lune exact analytic sphere (`u in [k*pi/2, (k+1)*pi/2]`)."""
    var solid = TrimmedBRepSolid()
    var sph = AnalyticSurf3D.make_sphere(center, radius)
    var R = radius

    var v_south = solid.add_vertex(center + Vec3d(0.0, 0.0, -R))
    var v_north = solid.add_vertex(center + Vec3d(0.0, 0.0, R))

    var meridians = List[Int]()
    var mer_curves = List[NurbsCurve3D]()
    for k in range(4):
        var uk = Float64(k) * GEOM_HALF_PI
        var er = Vec3d(cos(uk), sin(uk), 0.0)
        var z_dir = Vec3d(0.0, 0.0, 1.0)
        var plane_n = er.cross(z_dir)
        var m_fr = Frame3d(center, er, z_dir, plane_n)
        var mc = NurbsCurve3D.make_circle_arc(m_fr, R, -GEOM_HALF_PI, GEOM_HALF_PI)
        var eid = solid.add_edge(v_south, v_north, mc, False)
        meridians.append(eid)
        mer_curves.append(mc^)

    for k in range(4):
        var u0 = Float64(k) * GEOM_HALF_PI
        var u1 = Float64(k + 1) * GEOM_HALF_PI
        var e_right = meridians[(k + 1) % 4]
        var c_right = mer_curves[(k + 1) % 4].copy()
        var e_left = meridians[k]
        var c_left = mer_curves[k].copy()

        var c_sp = NurbsCurve3D.make_line(solid.vertices[v_south], solid.vertices[v_south])
        var c_np = NurbsCurve3D.make_line(solid.vertices[v_north], solid.vertices[v_north])
        var e_sp = solid.add_edge(v_south, v_south, c_sp, True)
        var e_np = solid.add_edge(v_north, v_north, c_np, True)

        var face = TrimmedFace(sph, True)
        var loop = UVLoop(True)
        loop.add_coedge(CoEdge(e_sp, c_sp, PCurve2D(NurbsCurve2D.make_line(Vec2d(u0, -GEOM_HALF_PI), Vec2d(u1, -GEOM_HALF_PI)), 0.0, 1.0), True))
        loop.add_coedge(CoEdge(e_right, c_right, _fit_pcurve_for_curve_3d(face, c_right, u0, u1), True))
        loop.add_coedge(CoEdge(e_np, c_np, PCurve2D(NurbsCurve2D.make_line(Vec2d(u1, GEOM_HALF_PI), Vec2d(u0, GEOM_HALF_PI)), 0.0, 1.0), True))
        loop.add_coedge(CoEdge(e_left, c_left, _fit_pcurve_for_curve_3d(face, c_left, u0, u1), False))
        face.set_outer_loop(loop)
        solid.faces.append(face^)
        solid.face_tags.append(Int32(k))
        solid.face_origins.append("sphere:lune" + String(k))

    solid.recompute_aabbs()
    return solid^


def _make_ruled_nurbs_wall(
    bot_p0: Vec3d, bot_p1: Vec3d, top_cpts: List[Vec4d], top_knots: List[Float64]
) -> NurbsSurface3D:
    """Build an exact degree-(3, 1) NURBS side wall connecting straight bottom edge to cubic top edge."""
    var kv = make_clamped_uniform_knots(2, 1)
    var cpts = List[Vec4d]()
    for i in range(4):
        var frac = Float64(i) / 3.0
        var pb = bot_p0 * (1.0 - frac) + bot_p1 * frac
        cpts.append(Vec4d.from_point_weight(pb, 1.0))
        cpts.append(top_cpts[i])
    return NurbsSurface3D(3, 1, top_knots, kv, 4, 2, cpts)


def make_trimmed_nurbs_slab(
    min_xy: Vec2d,
    max_xy: Vec2d,
    z_bottom: Float64,
    z_top_base: Float64,
    saddle_amp: Float64,
) -> TrimmedBRepSolid:
    """Construct a watertight 6-face solid with an exact bicubic NURBS hyperbolic-paraboloid saddle top."""
    var solid = TrimmedBRepSolid()
    var x0 = min_xy.u
    var x1 = max_xy.u
    var y0 = min_xy.v
    var y1 = max_xy.v

    # Cubic Bernstein coefficients for (2*s - 1)^2 on [0, 1]: [1, -1/3, -1/3, 1]
    var d = Array[Float64, 4](fill=0.0)
    d[0] = 1.0
    d[1] = -1.0 / 3.0
    d[2] = -1.0 / 3.0
    d[3] = 1.0

    var ku = make_clamped_uniform_knots(4, 3)
    var kv = make_clamped_uniform_knots(4, 3)
    var top_grid = List[Vec4d]()
    for i in range(4):
        var xi = x0 + (x1 - x0) * (Float64(i) / 3.0)
        for j in range(4):
            var yj = y0 + (y1 - y0) * (Float64(j) / 3.0)
            var zij = z_top_base + saddle_amp * (d[i] - d[j])
            top_grid.append(Vec4d(xi, yj, zij, 1.0))

    var s_top = NurbsSurface3D(3, 3, ku, kv, 4, 4, top_grid)

    # 8 corner vertices
    var vb00 = solid.add_vertex(Vec3d(x0, y0, z_bottom))
    var vb10 = solid.add_vertex(Vec3d(x1, y0, z_bottom))
    var vb11 = solid.add_vertex(Vec3d(x1, y1, z_bottom))
    var vb01 = solid.add_vertex(Vec3d(x0, y1, z_bottom))

    var vt00 = solid.add_vertex(s_top.eval_point(0.0, 0.0))
    var vt10 = solid.add_vertex(s_top.eval_point(1.0, 0.0))
    var vt11 = solid.add_vertex(s_top.eval_point(1.0, 1.0))
    var vt01 = solid.add_vertex(s_top.eval_point(0.0, 1.0))

    # 4 bottom straight edges (elevated degree-1 linear on [0, 1])
    var eb0_c = NurbsCurve3D.make_line(solid.vertices[vb00], solid.vertices[vb10])
    var eb1_c = NurbsCurve3D.make_line(solid.vertices[vb10], solid.vertices[vb11])
    var eb2_c = NurbsCurve3D.make_line(solid.vertices[vb11], solid.vertices[vb01])
    var eb3_c = NurbsCurve3D.make_line(solid.vertices[vb01], solid.vertices[vb00])
    var eb0 = solid.add_edge(vb00, vb10, eb0_c)
    var eb1 = solid.add_edge(vb10, vb11, eb1_c)
    var eb2 = solid.add_edge(vb11, vb01, eb2_c)
    var eb3 = solid.add_edge(vb01, vb00, eb3_c)

    # 4 vertical corner edges
    var ev0_c = NurbsCurve3D.make_line(solid.vertices[vb00], solid.vertices[vt00])
    var ev1_c = NurbsCurve3D.make_line(solid.vertices[vb10], solid.vertices[vt10])
    var ev2_c = NurbsCurve3D.make_line(solid.vertices[vb11], solid.vertices[vt11])
    var ev3_c = NurbsCurve3D.make_line(solid.vertices[vb01], solid.vertices[vt01])
    var ev0 = solid.add_edge(vb00, vt00, ev0_c)
    var ev1 = solid.add_edge(vb10, vt10, ev1_c)
    var ev2 = solid.add_edge(vb11, vt11, ev2_c)
    var ev3 = solid.add_edge(vb01, vt01, ev3_c)

    # 4 exact cubic NURBS top boundary curves (matching s_top rows/cols)
    var ct0_pts = List[Vec4d]()  # v=0, u: 0->1
    var ct1_pts = List[Vec4d]()  # u=1, v: 0->1
    var ct2_pts = List[Vec4d]()  # v=1, u: 1->0
    var ct3_pts = List[Vec4d]()  # u=0, v: 1->0
    for k in range(4):
        ct0_pts.append(top_grid[k * 4 + 0])
        ct1_pts.append(top_grid[3 * 4 + k])
        ct2_pts.append(top_grid[(3 - k) * 4 + 3])
        ct3_pts.append(top_grid[0 * 4 + (3 - k)])

    var et0_c = NurbsCurve3D(3, ku, ct0_pts)
    var et1_c = NurbsCurve3D(3, kv, ct1_pts)
    var et2_c = NurbsCurve3D(3, ku, ct2_pts)
    var et3_c = NurbsCurve3D(3, kv, ct3_pts)
    var et0 = solid.add_edge(vt00, vt10, et0_c)
    var et1 = solid.add_edge(vt10, vt11, et1_c)
    var et2 = solid.add_edge(vt11, vt01, et2_c)
    var et3 = solid.add_edge(vt01, vt00, et3_c)

    # Top NURBS saddle face (+Z outward)
    var f_top = TrimmedFace(s_top, True)
    var l_top = UVLoop(True)
    l_top.add_coedge(CoEdge(et0, et0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et1, et1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et2, et2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 1.0), Vec2d(0.0, 1.0)), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et3, et3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(0.0, 0.0)), 0.0, 1.0), True))
    f_top.set_outer_loop(l_top)

    # Bottom planar face (-Z outward)
    var f_bot = _make_planar_rect_face(
        solid,
        Frame3d(Vec3d(x0, y0, z_bottom), Vec3d(0.0, 1.0, 0.0), Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 0.0, -1.0)),
        eb3, False, eb2, False, eb1, False, eb0, False,
    )

    # 4 exact ruled NURBS side walls (outward normal = ds x dt)
    var w0_surf = _make_ruled_nurbs_wall(solid.vertices[vb00], solid.vertices[vb10], ct0_pts, ku)
    var f_w0 = TrimmedFace(w0_surf, True)
    var l_w0 = UVLoop(True)
    l_w0.add_coedge(CoEdge(eb0, eb0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_w0.add_coedge(CoEdge(ev1, ev1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_w0.add_coedge(CoEdge(et0, et0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_w0.add_coedge(CoEdge(ev0, ev0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_w0.set_outer_loop(l_w0)

    var w1_surf = _make_ruled_nurbs_wall(solid.vertices[vb10], solid.vertices[vb11], ct1_pts, kv)
    var f_w1 = TrimmedFace(w1_surf, True)
    var l_w1 = UVLoop(True)
    l_w1.add_coedge(CoEdge(eb1, eb1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_w1.add_coedge(CoEdge(ev2, ev2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_w1.add_coedge(CoEdge(et1, et1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_w1.add_coedge(CoEdge(ev1, ev1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_w1.set_outer_loop(l_w1)

    var w2_surf = _make_ruled_nurbs_wall(solid.vertices[vb11], solid.vertices[vb01], ct2_pts, ku)
    var f_w2 = TrimmedFace(w2_surf, True)
    var l_w2 = UVLoop(True)
    l_w2.add_coedge(CoEdge(eb2, eb2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_w2.add_coedge(CoEdge(ev3, ev3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_w2.add_coedge(CoEdge(et2, et2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_w2.add_coedge(CoEdge(ev2, ev2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_w2.set_outer_loop(l_w2)

    var w3_surf = _make_ruled_nurbs_wall(solid.vertices[vb01], solid.vertices[vb00], ct3_pts, kv)
    var f_w3 = TrimmedFace(w3_surf, True)
    var l_w3 = UVLoop(True)
    l_w3.add_coedge(CoEdge(eb3, eb3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_w3.add_coedge(CoEdge(ev0, ev0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_w3.add_coedge(CoEdge(et3, et3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_w3.add_coedge(CoEdge(ev3, ev3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_w3.set_outer_loop(l_w3)

    solid.faces.append(f_bot^)
    solid.faces.append(f_top^)
    solid.faces.append(f_w0^)
    solid.faces.append(f_w1^)
    solid.faces.append(f_w2^)
    solid.faces.append(f_w3^)
    solid.face_tags.append(Int32(0)); solid.face_origins.append("slab:bot")
    solid.face_tags.append(Int32(1)); solid.face_origins.append("slab:top_nurbs")
    solid.face_tags.append(Int32(2)); solid.face_origins.append("slab:wall0")
    solid.face_tags.append(Int32(3)); solid.face_origins.append("slab:wall1")
    solid.face_tags.append(Int32(4)); solid.face_origins.append("slab:wall2")
    solid.face_tags.append(Int32(5)); solid.face_origins.append("slab:wall3")
    solid.recompute_aabbs()
    return solid^


# ============================================================================
# 3b. Rigid SE(3) Transforms, Cone/Torus Primitives & Constructive Builders
# ============================================================================


@always_inline
def _mat3_mul_vec(r: Array[Float64, 9], v: Vec3d) -> Vec3d:
    return Vec3d(
        r[0] * v.x + r[1] * v.y + r[2] * v.z,
        r[3] * v.x + r[4] * v.y + r[5] * v.z,
        r[6] * v.x + r[7] * v.y + r[8] * v.z,
    )


def make_rotation_matrix_euler(
    rx: Float64, ry: Float64, rz: Float64
) -> Array[Float64, 9]:
    """Build 3x3 row-major rotation matrix `R = Rz(rz) * Ry(ry) * Rx(rx)`."""
    var cx = cos(rx); var sx = sin(rx)
    var cy = cos(ry); var sy = sin(ry)
    var cz = cos(rz); var sz = sin(rz)
    var m = Array[Float64, 9](fill=0.0)
    m[0] = cz * cy
    m[1] = cz * sy * sx - sz * cx
    m[2] = cz * sy * cx + sz * sx
    m[3] = sz * cy
    m[4] = sz * sy * sx + cz * cx
    m[5] = sz * sy * cx - cz * sx
    m[6] = -sy
    m[7] = cy * sx
    m[8] = cy * cx
    return m^


def make_rotation_matrix_axis_angle(
    axis: Vec3d, angle_rad: Float64
) -> Array[Float64, 9]:
    """Rodrigues 3x3 row-major rotation matrix about unit `axis` by `angle_rad`."""
    var u = vec3d_normalize(axis)
    var c = cos(angle_rad)
    var s = sin(angle_rad)
    var t = 1.0 - c
    var m = Array[Float64, 9](fill=0.0)
    m[0] = t * u.x * u.x + c
    m[1] = t * u.x * u.y - s * u.z
    m[2] = t * u.x * u.z + s * u.y
    m[3] = t * u.x * u.y + s * u.z
    m[4] = t * u.y * u.y + c
    m[5] = t * u.y * u.z - s * u.x
    m[6] = t * u.x * u.z - s * u.y
    m[7] = t * u.y * u.z + s * u.x
    m[8] = t * u.z * u.z + c
    return m^


def _transform_nurbs_curve_3d(
    curve: NurbsCurve3D, rot_mat3: Array[Float64, 9], t_vec: Vec3d
) -> NurbsCurve3D:
    var cpts = List[Vec4d]()
    for i in range(len(curve.ctrl_pts)):
        var cp = curve.ctrl_pts[i]
        var p = _mat3_mul_vec(rot_mat3, cp.to_vec3d()) + t_vec
        cpts.append(Vec4d.from_point_weight(p, cp.w))
    return NurbsCurve3D(curve.degree, curve.knots, cpts)


def _transform_nurbs_surface_3d(
    surf: NurbsSurface3D, rot_mat3: Array[Float64, 9], t_vec: Vec3d
) -> NurbsSurface3D:
    var cpts = List[Vec4d]()
    for i in range(len(surf.ctrl_pts)):
        var cp = surf.ctrl_pts[i]
        var p = _mat3_mul_vec(rot_mat3, cp.to_vec3d()) + t_vec
        cpts.append(Vec4d.from_point_weight(p, cp.w))
    return NurbsSurface3D(
        surf.deg_u,
        surf.deg_v,
        surf.knots_u,
        surf.knots_v,
        surf.num_u,
        surf.num_v,
        cpts,
    )


def _transform_frame_3d(
    fr: Frame3d, rot_mat3: Array[Float64, 9], t_vec: Vec3d
) -> Frame3d:
    return Frame3d(
        _mat3_mul_vec(rot_mat3, fr.origin) + t_vec,
        _mat3_mul_vec(rot_mat3, fr.x_dir),
        _mat3_mul_vec(rot_mat3, fr.y_dir),
        _mat3_mul_vec(rot_mat3, fr.z_dir),
    )


def transform_trimmed_solid(
    solid: TrimmedBRepSolid,
    rot_mat3: Array[Float64, 9],
    tx: Float64 = 0.0,
    ty: Float64 = 0.0,
    tz: Float64 = 0.0,
) -> TrimmedBRepSolid:
    """Apply an exact rigid SE(3) transform `p' = rot_mat3 * p + (tx, ty, tz)` to `solid`.

    Transforms all vertices, 3D edge curves, analytic frames (planes, cylinders, spheres,
    cones, tori), NURBS control points, and coedge 3D curves while keeping UV parameterizations
    and persistent T-Naming metadata invariant.
    """
    var res = TrimmedBRepSolid()
    var t_vec = Vec3d(tx, ty, tz)

    for vi in range(len(solid.vertices)):
        res.vertices.append(_mat3_mul_vec(rot_mat3, solid.vertices[vi]) + t_vec)

    for ei in range(len(solid.edges)):
        var e = solid.edges[ei].copy()
        var c3_t = _transform_nurbs_curve_3d(e.curve_3d, rot_mat3, t_vec)
        res.edges.append(TopoCurveEdge(e.edge_id, e.v0, e.v1, c3_t, e.is_degenerate))

    for fi in range(len(solid.faces)):
        var f = solid.faces[fi].copy()
        if f.use_nurbs:
            f.nurbs_surf = _transform_nurbs_surface_3d(f.nurbs_surf, rot_mat3, t_vec)
        else:
            f.analytic_surf.frame = _transform_frame_3d(f.analytic_surf.frame, rot_mat3, t_vec)
        for ci in range(len(f.outer_loop.coedges)):
            f.outer_loop.coedges[ci].curve_3d = _transform_nurbs_curve_3d(
                f.outer_loop.coedges[ci].curve_3d, rot_mat3, t_vec
            )
        for hi in range(len(f.inner_loops)):
            for ci in range(len(f.inner_loops[hi].coedges)):
                f.inner_loops[hi].coedges[ci].curve_3d = _transform_nurbs_curve_3d(
                    f.inner_loops[hi].coedges[ci].curve_3d, rot_mat3, t_vec
                )
        res.faces.append(f^)

    res.face_tags = solid.face_tags.copy()
    res.face_origins = solid.face_origins.copy()
    res.ensure_face_metadata("xform")
    res.recompute_aabbs()
    return res^


def translate_trimmed_solid(
    solid: TrimmedBRepSolid, delta: Vec3d
) -> TrimmedBRepSolid:
    """Translate `solid` by `delta`."""
    var eye = Array[Float64, 9](fill=0.0)
    eye[0] = 1.0
    eye[4] = 1.0
    eye[8] = 1.0
    return transform_trimmed_solid(solid, eye, delta.x, delta.y, delta.z)


def rotate_trimmed_solid(
    solid: TrimmedBRepSolid,
    axis: Vec3d,
    angle_rad: Float64,
    pivot: Vec3d = Vec3d(0.0, 0.0, 0.0),
) -> TrimmedBRepSolid:
    """Rotate `solid` about `(pivot, axis)` by `angle_rad`."""
    var R = make_rotation_matrix_axis_angle(axis, angle_rad)
    var t = pivot - _mat3_mul_vec(R, pivot)
    return transform_trimmed_solid(solid, R, t.x, t.y, t.z)


def make_trimmed_cone(
    origin: Vec3d,
    axis: Vec3d,
    bottom_radius: Float64,
    height: Float64,
    top_radius: Float64 = 0.0,
) -> TrimmedBRepSolid:
    """Construct a watertight exact analytic cone or truncated frustum `TrimmedBRepSolid`."""
    if abs(bottom_radius - top_radius) <= 1.0e-12:
        return make_trimmed_cylinder(origin, axis, bottom_radius, height)

    var ax = vec3d_normalize(axis)
    if top_radius > bottom_radius:
        return make_trimmed_cone(
            origin + ax * height, vec3d_neg(ax), top_radius, height, bottom_radius
        )

    var solid = TrimmedBRepSolid()
    var dr = bottom_radius - top_radius
    var slant = sqrt(dr * dr + height * height)
    var half_angle = atan2(dr, height)
    # Orient cone axis downward (-ax) from top center so radius grows from top_radius -> bottom_radius
    var top_center = origin + ax * height
    var cone = AnalyticSurf3D.make_cone(top_center, vec3d_neg(ax), top_radius, half_angle)
    var fr = cone.frame  # fr.z_dir == -ax, v = 0 at top, v = slant at bottom

    var fr_bot = Frame3d(origin, fr.x_dir, fr.y_dir, fr.z_dir)  # outward normal = -ax = fr.z_dir
    var vb0 = solid.add_vertex(cone.eval_point(0.0, slant))
    var vb1 = solid.add_vertex(cone.eval_point(GEOM_PI, slant))
    var eb0_c = NurbsCurve3D.make_circle_arc(fr_bot, bottom_radius, 0.0, GEOM_PI)
    var eb1_c = NurbsCurve3D.make_circle_arc(fr_bot, bottom_radius, GEOM_PI, GEOM_TAU)
    var eb0 = solid.add_edge(vb0, vb1, eb0_c)
    var eb1 = solid.add_edge(vb1, vb0, eb1_c)

    if top_radius <= 1.0e-12:
        # Pointed cone with exact degenerate apex edges (3 faces: 2 half-cones + bottom disk)
        var v_apex = solid.add_vertex(top_center)
        var es0_c = NurbsCurve3D.make_line(solid.vertices[v_apex], solid.vertices[vb0])
        var es1_c = NurbsCurve3D.make_line(solid.vertices[v_apex], solid.vertices[vb1])
        var es0 = solid.add_edge(v_apex, vb0, es0_c)
        var es1 = solid.add_edge(v_apex, vb1, es1_c)
        var ap_c = NurbsCurve3D.make_line(solid.vertices[v_apex], solid.vertices[v_apex])
        var e_ap0 = solid.add_edge(v_apex, v_apex, ap_c, True)
        var e_ap1 = solid.add_edge(v_apex, v_apex, ap_c, True)

        # Half-cone 0: u in [0, pi], v in [0, slant]
        var f_c0 = TrimmedFace(cone, True)
        var l_c0 = UVLoop(True)
        l_c0.add_coedge(CoEdge(e_ap0, ap_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(GEOM_PI, 0.0)), 0.0, 1.0), True))
        l_c0.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, slant)), 0.0, 1.0), True))
        l_c0.add_coedge(CoEdge(eb0, eb0_c, _fit_pcurve_for_curve_3d(f_c0, eb0_c, 0.0, GEOM_PI), False))
        l_c0.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, slant)), 0.0, 1.0), False))
        f_c0.set_outer_loop(l_c0)

        # Half-cone 1: u in [pi, 2*pi], v in [0, slant]
        var f_c1 = TrimmedFace(cone, True)
        var l_c1 = UVLoop(True)
        l_c1.add_coedge(CoEdge(e_ap1, ap_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_TAU, 0.0)), 0.0, 1.0), True))
        l_c1.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_TAU, 0.0), Vec2d(GEOM_TAU, slant)), 0.0, 1.0), True))
        l_c1.add_coedge(CoEdge(eb1, eb1_c, _fit_pcurve_for_curve_3d(f_c1, eb1_c, GEOM_PI, GEOM_TAU), False))
        l_c1.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, slant)), 0.0, 1.0), False))
        f_c1.set_outer_loop(l_c1)

        # Bottom circular planar cap (outward = -ax = fr.z_dir)
        var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot)
        var f_bot = TrimmedFace(s_bot, True)
        var l_bot = UVLoop(True)
        l_bot.add_coedge(CoEdge(eb0, eb0_c, PCurve2D(NurbsCurve2D.make_circle_arc(Vec2d(0.0, 0.0), bottom_radius, 0.0, GEOM_PI), 0.0, 1.0), True))
        l_bot.add_coedge(CoEdge(eb1, eb1_c, PCurve2D(NurbsCurve2D.make_circle_arc(Vec2d(0.0, 0.0), bottom_radius, GEOM_PI, GEOM_TAU), 0.0, 1.0), True))
        f_bot.set_outer_loop(l_bot)

        solid.faces.append(f_c0^)
        solid.faces.append(f_c1^)
        solid.faces.append(f_bot^)
        solid.face_tags.append(Int32(0)); solid.face_origins.append("cone:wall0")
        solid.face_tags.append(Int32(1)); solid.face_origins.append("cone:wall1")
        solid.face_tags.append(Int32(2)); solid.face_origins.append("cone:bot")
    else:
        # Frustum (4 faces: 2 half-cones + bottom cap + top cap)
        var vt0 = solid.add_vertex(cone.eval_point(0.0, 0.0))
        var vt1 = solid.add_vertex(cone.eval_point(GEOM_PI, 0.0))
        var et0_c = NurbsCurve3D.make_circle_arc(fr, top_radius, 0.0, GEOM_PI)
        var et1_c = NurbsCurve3D.make_circle_arc(fr, top_radius, GEOM_PI, GEOM_TAU)
        var et0 = solid.add_edge(vt0, vt1, et0_c)
        var et1 = solid.add_edge(vt1, vt0, et1_c)
        var es0_c = NurbsCurve3D.make_line(solid.vertices[vt0], solid.vertices[vb0])
        var es1_c = NurbsCurve3D.make_line(solid.vertices[vt1], solid.vertices[vb1])
        var es0 = solid.add_edge(vt0, vb0, es0_c)
        var es1 = solid.add_edge(vt1, vb1, es1_c)

        var f_c0 = TrimmedFace(cone, True)
        var l_c0 = UVLoop(True)
        l_c0.add_coedge(CoEdge(et0, et0_c, _fit_pcurve_for_curve_3d(f_c0, et0_c, 0.0, GEOM_PI), True))
        l_c0.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, slant)), 0.0, 1.0), True))
        l_c0.add_coedge(CoEdge(eb0, eb0_c, _fit_pcurve_for_curve_3d(f_c0, eb0_c, 0.0, GEOM_PI), False))
        l_c0.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, slant)), 0.0, 1.0), False))
        f_c0.set_outer_loop(l_c0)

        var f_c1 = TrimmedFace(cone, True)
        var l_c1 = UVLoop(True)
        l_c1.add_coedge(CoEdge(et1, et1_c, _fit_pcurve_for_curve_3d(f_c1, et1_c, GEOM_PI, GEOM_TAU), True))
        l_c1.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_TAU, 0.0), Vec2d(GEOM_TAU, slant)), 0.0, 1.0), True))
        l_c1.add_coedge(CoEdge(eb1, eb1_c, _fit_pcurve_for_curve_3d(f_c1, eb1_c, GEOM_PI, GEOM_TAU), False))
        l_c1.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, slant)), 0.0, 1.0), False))
        f_c1.set_outer_loop(l_c1)

        # Bottom cap (-ax == fr.z_dir)
        var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot)
        var f_bot = TrimmedFace(s_bot, True)
        var l_bot = UVLoop(True)
        l_bot.add_coedge(CoEdge(eb0, eb0_c, PCurve2D(NurbsCurve2D.make_circle_arc(Vec2d(0.0, 0.0), bottom_radius, 0.0, GEOM_PI), 0.0, 1.0), True))
        l_bot.add_coedge(CoEdge(eb1, eb1_c, PCurve2D(NurbsCurve2D.make_circle_arc(Vec2d(0.0, 0.0), bottom_radius, GEOM_PI, GEOM_TAU), 0.0, 1.0), True))
        f_bot.set_outer_loop(l_bot)

        # Top cap (+ax == -fr.z_dir)
        var fr_top_out = Frame3d(top_center, fr.x_dir, vec3d_neg(fr.y_dir), ax)
        var s_top = AnalyticSurf3D.make_plane_frame(fr_top_out)
        var f_top = TrimmedFace(s_top, True)
        var l_top = UVLoop(True)
        l_top.add_coedge(CoEdge(et1, et1_c, _fit_pcurve_for_curve_3d(f_top, et1_c, -top_radius, top_radius), False))
        l_top.add_coedge(CoEdge(et0, et0_c, _fit_pcurve_for_curve_3d(f_top, et0_c, -top_radius, top_radius), False))
        f_top.set_outer_loop(l_top)

        solid.faces.append(f_c0^)
        solid.faces.append(f_c1^)
        solid.faces.append(f_bot^)
        solid.faces.append(f_top^)
        solid.face_tags.append(Int32(0)); solid.face_origins.append("cone:wall0")
        solid.face_tags.append(Int32(1)); solid.face_origins.append("cone:wall1")
        solid.face_tags.append(Int32(2)); solid.face_origins.append("cone:bot")
        solid.face_tags.append(Int32(3)); solid.face_origins.append("cone:top")

    solid.recompute_aabbs()
    return solid^


def make_trimmed_torus(
    center: Vec3d, axis: Vec3d, major_radius: Float64, minor_radius: Float64
) -> TrimmedBRepSolid:
    """Construct a watertight 4-patch (2x2 periodic) exact analytic torus `TrimmedBRepSolid`."""
    var solid = TrimmedBRepSolid()
    var tor = AnalyticSurf3D.make_torus(center, axis, major_radius, minor_radius)
    var fr = tor.frame
    var R = major_radius
    var r = minor_radius

    # 4 corner vertices at (u, v) in {0, pi} x {0, pi}
    var verts = Array[Int, 4](fill=0)
    for iu in range(2):
        var u = Float64(iu) * GEOM_PI
        for iv in range(2):
            var v = Float64(iv) * GEOM_PI
            verts[iu * 2 + iv] = solid.add_vertex(tor.eval_point(u, v))

    # 4 u-circle half-edges: eu[iu * 2 + iv] runs u in [iu*pi, (iu+1)*pi] at v = iv*pi
    var eu_ids = Array[Int, 4](fill=0)
    var eu_crvs = List[NurbsCurve3D]()
    for iu in range(2):
        var u0 = Float64(iu) * GEOM_PI
        var u1 = Float64(iu + 1) * GEOM_PI
        for iv in range(2):
            var rho = R + r if iv == 0 else R - r
            var c = NurbsCurve3D.make_circle_arc(fr, rho, u0, u1)
            var v0_id = verts[iu * 2 + iv]
            var v1_id = verts[((iu + 1) % 2) * 2 + iv]
            eu_ids[iu * 2 + iv] = solid.add_edge(v0_id, v1_id, c)
            eu_crvs.append(c^)

    # 4 v-circle half-edges: ev[iu * 2 + iv] runs v in [iv*pi, (iv+1)*pi] at u = iu*pi
    var ev_ids = Array[Int, 4](fill=0)
    var ev_crvs = List[NurbsCurve3D]()
    for iu in range(2):
        var er = fr.x_dir if iu == 0 else vec3d_neg(fr.x_dir)
        var tube_c = fr.origin + er * R
        var tube_fr = Frame3d(tube_c, er, fr.z_dir, er.cross(fr.z_dir))
        for iv in range(2):
            var v0 = Float64(iv) * GEOM_PI
            var v1 = Float64(iv + 1) * GEOM_PI
            var c = NurbsCurve3D.make_circle_arc(tube_fr, r, v0, v1)
            var v0_id = verts[iu * 2 + iv]
            var v1_id = verts[iu * 2 + ((iv + 1) % 2)]
            ev_ids[iu * 2 + iv] = solid.add_edge(v0_id, v1_id, c)
            ev_crvs.append(c^)

    var tag_idx: Int32 = 0
    for iu in range(2):
        var u0 = Float64(iu) * GEOM_PI
        var u1 = Float64(iu + 1) * GEOM_PI
        var iu_next = (iu + 1) % 2
        for iv in range(2):
            var v0 = Float64(iv) * GEOM_PI
            var v1 = Float64(iv + 1) * GEOM_PI
            var iv_next = (iv + 1) % 2

            var f = TrimmedFace(tor, True)
            var loop = UVLoop(True)
            var e_bot = eu_ids[iu * 2 + iv]
            var c_bot = eu_crvs[iu * 2 + iv].copy()
            var e_right = ev_ids[iu_next * 2 + iv]
            var c_right = ev_crvs[iu_next * 2 + iv].copy()
            var e_top = eu_ids[iu * 2 + iv_next]
            var c_top = eu_crvs[iu * 2 + iv_next].copy()
            var e_left = ev_ids[iu * 2 + iv]
            var c_left = ev_crvs[iu * 2 + iv].copy()

            loop.add_coedge(CoEdge(e_bot, c_bot, _fit_pcurve_for_curve_3d(f, c_bot, u0, u1, 25, v0, v1), True))
            loop.add_coedge(CoEdge(e_right, c_right, _fit_pcurve_for_curve_3d(f, c_right, u0, u1, 25, v0, v1), True))
            loop.add_coedge(CoEdge(e_top, c_top, _fit_pcurve_for_curve_3d(f, c_top, u0, u1, 25, v0, v1), False))
            loop.add_coedge(CoEdge(e_left, c_left, _fit_pcurve_for_curve_3d(f, c_left, u0, u1, 25, v0, v1), False))
            f.set_outer_loop(loop)
            solid.faces.append(f^)
            solid.face_tags.append(tag_idx)
            solid.face_origins.append("torus:patch" + String(iu) + String(iv))
            tag_idx += 1

    solid.recompute_aabbs()
    return solid^


@fieldwise_init
struct ProfileSeg2D(Copyable, ImplicitlyCopyable, Movable):
    """2D profile segment (line or circular arc) for exact analytic `make_trimmed_extrude_profile`."""
    var is_arc: Bool
    var p0: Vec2d
    var p1: Vec2d
    var center: Vec2d
    var radius: Float64
    var start_angle: Float64
    var end_angle: Float64

    @staticmethod
    def line(p0: Vec2d, p1: Vec2d) -> ProfileSeg2D:
        return ProfileSeg2D(False, p0, p1, Vec2d(0.0, 0.0), 0.0, 0.0, 0.0)

    @staticmethod
    def arc(
        center: Vec2d, radius: Float64, start_angle: Float64, end_angle: Float64
    ) -> ProfileSeg2D:
        var a0 = Vec2d(center.u + radius * cos(start_angle), center.v + radius * sin(start_angle))
        var a1 = Vec2d(center.u + radius * cos(end_angle), center.v + radius * sin(end_angle))
        return ProfileSeg2D(True, a0, a1, center, radius, start_angle, end_angle)


def _signed_area_2d(pts: List[Vec2d]) -> Float64:
    var n = len(pts)
    if n < 3:
        return 0.0
    var acc = 0.0
    for i in range(n):
        var p0 = pts[i]
        var p1 = pts[(i + 1) % n]
        acc += p0.u * p1.v - p1.u * p0.v
    return 0.5 * acc


def make_trimmed_extrude(
    profile_2d: List[Vec2d],
    height: Float64,
    frame: Frame3d = Frame3d.identity(),
) -> TrimmedBRepSolid:
    """Extrude a closed 2D polygon `profile_2d` by `height` along `frame.z_dir` into a watertight B-Rep."""
    var solid = TrimmedBRepSolid()
    var pts = List[Vec2d]()
    for i in range(len(profile_2d)):
        if len(pts) == 0 or (profile_2d[i] - pts[len(pts) - 1]).length_sq() > 1.0e-18:
            pts.append(profile_2d[i])
    if len(pts) >= 2 and (pts[0] - pts[len(pts) - 1]).length_sq() <= 1.0e-18:
        _ = pts.pop()
    var n = len(pts)
    if n < 3 or height <= 1.0e-12:
        return solid^

    # Ensure CCW orientation in 2D so side normals point outward
    if _signed_area_2d(pts) < 0.0:
        var rev = List[Vec2d]()
        var k = n - 1
        while k >= 0:
            rev.append(pts[k])
            k -= 1
        pts = rev^

    var vb = List[Int]()
    var vt = List[Int]()
    for i in range(n):
        vb.append(solid.add_vertex(frame.to_world_point(Vec3d(pts[i].u, pts[i].v, 0.0))))
        vt.append(solid.add_vertex(frame.to_world_point(Vec3d(pts[i].u, pts[i].v, height))))

    var eb = List[Int]()
    var et = List[Int]()
    var ev = List[Int]()
    for i in range(n):
        var j = (i + 1) % n
        eb.append(solid.add_edge(vb[i], vb[j], NurbsCurve3D.make_line(solid.vertices[vb[i]], solid.vertices[vb[j]])))
        et.append(solid.add_edge(vt[i], vt[j], NurbsCurve3D.make_line(solid.vertices[vt[i]], solid.vertices[vt[j]])))
        ev.append(solid.add_edge(vb[i], vt[i], NurbsCurve3D.make_line(solid.vertices[vb[i]], solid.vertices[vt[i]])))

    # Bottom planar cap (-z_dir outward)
    var fr_bot = Frame3d(frame.origin, frame.x_dir, vec3d_neg(frame.y_dir), vec3d_neg(frame.z_dir))
    var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot)
    var f_bot = TrimmedFace(s_bot, True)
    var l_bot = UVLoop(True)
    var k_b = n - 1
    while k_b >= 0:
        var eid = eb[k_b]
        var e = solid.edges[eid].copy()
        var uv0 = s_bot.project(solid.vertices[e.v0])
        var uv1 = s_bot.project(solid.vertices[e.v1])
        l_bot.add_coedge(CoEdge(eid, e.curve_3d, PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0), False))
        k_b -= 1
    f_bot.set_outer_loop(l_bot)
    solid.faces.append(f_bot^)
    solid.face_tags.append(Int32(0))
    solid.face_origins.append("extrude:bot")

    # Top planar cap (+z_dir outward)
    var fr_top = Frame3d(frame.origin + frame.z_dir * height, frame.x_dir, frame.y_dir, frame.z_dir)
    var s_top = AnalyticSurf3D.make_plane_frame(fr_top)
    var f_top = TrimmedFace(s_top, True)
    var l_top = UVLoop(True)
    for i in range(n):
        var eid = et[i]
        var e = solid.edges[eid].copy()
        var uv0 = s_top.project(solid.vertices[e.v0])
        var uv1 = s_top.project(solid.vertices[e.v1])
        l_top.add_coedge(CoEdge(eid, e.curve_3d, PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0), True))
    f_top.set_outer_loop(l_top)
    solid.faces.append(f_top^)
    solid.face_tags.append(Int32(1))
    solid.face_origins.append("extrude:top")

    # N planar side walls
    for i in range(n):
        var j = (i + 1) % n
        var d2 = (pts[j] - pts[i]).normalized()
        var x_w = frame.to_world_vec(Vec3d(d2.u, d2.v, 0.0))
        var y_w = frame.z_dir
        var z_w = vec3d_normalize(x_w.cross(y_w))
        var w_fr = Frame3d(solid.vertices[vb[i]], x_w, y_w, z_w)
        var f_w = _make_planar_rect_face(
            solid, w_fr, eb[i], True, ev[j], True, et[i], False, ev[i], False
        )
        solid.faces.append(f_w^)
        solid.face_tags.append(Int32(2 + i))
        solid.face_origins.append("extrude:wall" + String(i))

    solid.recompute_aabbs()
    return solid^


def make_trimmed_extrude_profile(
    segs_in: List[ProfileSeg2D],
    height: Float64,
    frame: Frame3d = Frame3d.identity(),
) -> TrimmedBRepSolid:
    """Extrude a closed 2D line/arc profile (`ProfileSeg2D`) into exact planar & cylindrical faces."""
    var solid = TrimmedBRepSolid()
    if len(segs_in) < 2 or height <= 1.0e-12:
        return solid^

    # Subdivide any arc > pi into 2 sub-arcs so cylindrical walls stay seam-free
    var segs = List[ProfileSeg2D]()
    for i in range(len(segs_in)):
        var s = segs_in[i]
        if s.is_arc and abs(s.end_angle - s.start_angle) > GEOM_PI + 1.0e-9:
            var mid = 0.5 * (s.start_angle + s.end_angle)
            segs.append(ProfileSeg2D.arc(s.center, s.radius, s.start_angle, mid))
            segs.append(ProfileSeg2D.arc(s.center, s.radius, mid, s.end_angle))
        else:
            segs.append(s)

    var n = len(segs)
    var vb = List[Int]()
    var vt = List[Int]()
    for i in range(n):
        var p = segs[i].p0
        vb.append(solid.add_vertex(frame.to_world_point(Vec3d(p.u, p.v, 0.0))))
        vt.append(solid.add_vertex(frame.to_world_point(Vec3d(p.u, p.v, height))))

    var fr_top = Frame3d(frame.origin + frame.z_dir * height, frame.x_dir, frame.y_dir, frame.z_dir)
    var eb = List[Int]()
    var et = List[Int]()
    var ev = List[Int]()
    for i in range(n):
        var j = (i + 1) % n
        var s = segs[i]
        ev.append(solid.add_edge(vb[i], vt[i], NurbsCurve3D.make_line(solid.vertices[vb[i]], solid.vertices[vt[i]])))
        if not s.is_arc:
            eb.append(solid.add_edge(vb[i], vb[j], NurbsCurve3D.make_line(solid.vertices[vb[i]], solid.vertices[vb[j]])))
            et.append(solid.add_edge(vt[i], vt[j], NurbsCurve3D.make_line(solid.vertices[vt[i]], solid.vertices[vt[j]])))
        else:
            var c_bot = frame.to_world_point(Vec3d(s.center.u, s.center.v, 0.0))
            var c_top = frame.to_world_point(Vec3d(s.center.u, s.center.v, height))
            var arc_fr_b = Frame3d(c_bot, frame.x_dir, frame.y_dir, frame.z_dir)
            var arc_fr_t = Frame3d(c_top, frame.x_dir, frame.y_dir, frame.z_dir)
            if s.end_angle >= s.start_angle:
                eb.append(solid.add_edge(vb[i], vb[j], NurbsCurve3D.make_circle_arc(arc_fr_b, s.radius, s.start_angle, s.end_angle)))
                et.append(solid.add_edge(vt[i], vt[j], NurbsCurve3D.make_circle_arc(arc_fr_t, s.radius, s.start_angle, s.end_angle)))
            else:
                var rev_b = NurbsCurve3D.make_circle_arc(arc_fr_b, s.radius, s.end_angle, s.start_angle)
                var rev_t = NurbsCurve3D.make_circle_arc(arc_fr_t, s.radius, s.end_angle, s.start_angle)
                eb.append(solid.add_edge(vb[j], vb[i], rev_b))
                et.append(solid.add_edge(vt[j], vt[i], rev_t))

    # Bottom cap (-z_dir)
    var fr_bot = Frame3d(frame.origin, frame.x_dir, vec3d_neg(frame.y_dir), vec3d_neg(frame.z_dir))
    var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot)
    var f_bot = TrimmedFace(s_bot, True)
    var l_bot = UVLoop(True)
    var kb = n - 1
    while kb >= 0:
        var eid = eb[kb]
        var e = solid.edges[eid].copy()
        var seg_fwd = (not segs[kb].is_arc) or (segs[kb].end_angle >= segs[kb].start_angle)
        var pc = _fit_pcurve_for_curve_3d(f_bot, e.curve_3d, -1.0e6, 1.0e6, 25)
        l_bot.add_coedge(CoEdge(eid, e.curve_3d, pc, not seg_fwd))
        kb -= 1
    f_bot.set_outer_loop(l_bot)
    solid.faces.append(f_bot^)
    solid.face_tags.append(Int32(0)); solid.face_origins.append("extrude_prof:bot")

    # Top cap (+z_dir)
    var s_top = AnalyticSurf3D.make_plane_frame(fr_top)
    var f_top = TrimmedFace(s_top, True)
    var l_top = UVLoop(True)
    for i in range(n):
        var eid = et[i]
        var e = solid.edges[eid].copy()
        var seg_fwd = (not segs[i].is_arc) or (segs[i].end_angle >= segs[i].start_angle)
        var pc = _fit_pcurve_for_curve_3d(f_top, e.curve_3d, -1.0e6, 1.0e6, 25)
        l_top.add_coedge(CoEdge(eid, e.curve_3d, pc, seg_fwd))
    f_top.set_outer_loop(l_top)
    solid.faces.append(f_top^)
    solid.face_tags.append(Int32(1)); solid.face_origins.append("extrude_prof:top")

    # Side walls (exact planes for lines, exact cylinders for arcs)
    for i in range(n):
        var j = (i + 1) % n
        var s = segs[i]
        if not s.is_arc:
            var d2 = (s.p1 - s.p0).normalized()
            var x_w = frame.to_world_vec(Vec3d(d2.u, d2.v, 0.0))
            var y_w = frame.z_dir
            var z_w = vec3d_normalize(x_w.cross(y_w))
            var w_fr = Frame3d(solid.vertices[vb[i]], x_w, y_w, z_w)
            var f_w = _make_planar_rect_face(
                solid, w_fr, eb[i], True, ev[j], True, et[i], False, ev[i], False
            )
            solid.faces.append(f_w^)
            solid.face_tags.append(Int32(2 + i))
            solid.face_origins.append("extrude_prof:plane" + String(i))
        else:
            var c_world = frame.to_world_point(Vec3d(s.center.u, s.center.v, 0.0))
            var cyl_fr = Frame3d(c_world, frame.x_dir, frame.y_dir, frame.z_dir)
            var cyl = AnalyticSurf3D(SURFACE_CYLINDER, cyl_fr, s.radius, 0.0, 0.0)
            var is_ccw_arc = s.end_angle >= s.start_angle
            var u0 = s.start_angle if is_ccw_arc else s.end_angle
            var u1 = s.end_angle if is_ccw_arc else s.start_angle
            var f_c = TrimmedFace(cyl, is_ccw_arc)
            var l_c = UVLoop(True)
            var eb_e = solid.edges[eb[i]].copy()
            var et_e = solid.edges[et[i]].copy()
            var ev_l_id = ev[i] if is_ccw_arc else ev[j]
            var ev_r_id = ev[j] if is_ccw_arc else ev[i]
            var ev_l = solid.edges[ev_l_id].copy()
            var ev_r = solid.edges[ev_r_id].copy()
            l_c.add_coedge(CoEdge(eb[i], eb_e.curve_3d, _fit_pcurve_for_curve_3d(f_c, eb_e.curve_3d, u0, u1), True))
            l_c.add_coedge(CoEdge(ev_r_id, ev_r.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(u1, 0.0), Vec2d(u1, height)), 0.0, 1.0), True))
            l_c.add_coedge(CoEdge(et[i], et_e.curve_3d, _fit_pcurve_for_curve_3d(f_c, et_e.curve_3d, u0, u1), False))
            l_c.add_coedge(CoEdge(ev_l_id, ev_l.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(u0, 0.0), Vec2d(u0, height)), 0.0, 1.0), False))
            f_c.set_outer_loop(l_c)
            solid.faces.append(f_c^)
            solid.face_tags.append(Int32(2 + i))
            solid.face_origins.append("extrude_prof:cyl" + String(i))

    solid.recompute_aabbs()
    return solid^


def make_trimmed_revolve(
    profile_rz: List[Vec2d],
    axis_origin: Vec3d = Vec3d(0.0, 0.0, 0.0),
    axis_dir: Vec3d = Vec3d(0.0, 0.0, 1.0),
) -> TrimmedBRepSolid:
    """Revolve a 2D `(r, z)` profile 360 deg around `(axis_origin, axis_dir)` into exact analytic faces.

    Supports both open axis-to-axis profiles (`r[0] == 0` and `r[-1] == 0`, e.g., stepped shafts)
    and closed ring profiles (`all r > 0`, e.g., hollow bushings / flanges), producing exact
    cylindrical, conical, and planar/annular watertight faces.
    """
    var solid = TrimmedBRepSolid()
    var pts = List[Vec2d]()
    for i in range(len(profile_rz)):
        if len(pts) == 0 or (profile_rz[i] - pts[len(pts) - 1]).length_sq() > 1.0e-18:
            pts.append(profile_rz[i])
    var n_raw = len(pts)
    if n_raw < 3:
        return solid^

    var is_open_axis = (pts[0].u <= 1.0e-9 and pts[n_raw - 1].u <= 1.0e-9)
    if not is_open_axis and (pts[0] - pts[n_raw - 1]).length_sq() <= 1.0e-18:
        _ = pts.pop()
    var n = len(pts)
    if n < 3:
        return solid^

    # Ensure CCW in (r, z) so solid interior is on the LEFT and outward normal is (dz, -dr)
    if _signed_area_2d(pts) < 0.0:
        var rev = List[Vec2d]()
        var k = n - 1
        while k >= 0:
            rev.append(pts[k])
            k -= 1
        pts = rev^

    var fr = Frame3d.from_origin_z(axis_origin, axis_dir)
    var v_u0 = List[Int]()
    var v_u1 = List[Int]()
    var e_arc0 = List[Int]()
    var e_arc1 = List[Int]()
    for i in range(n):
        var r = pts[i].u
        var z = pts[i].v
        if r <= 1.0e-9:
            var va = solid.add_vertex(fr.to_world_point(Vec3d(0.0, 0.0, z)))
            v_u0.append(va)
            v_u1.append(va)
            e_arc0.append(-1)
            e_arc1.append(-1)
        else:
            var p0 = fr.to_world_point(Vec3d(r, 0.0, z))
            var p1 = fr.to_world_point(Vec3d(-r, 0.0, z))
            var id0 = solid.add_vertex(p0)
            var id1 = solid.add_vertex(p1)
            var fr_z = Frame3d(fr.origin + fr.z_dir * z, fr.x_dir, fr.y_dir, fr.z_dir)
            var c0 = NurbsCurve3D.make_circle_arc(fr_z, r, 0.0, GEOM_PI)
            var c1 = NurbsCurve3D.make_circle_arc(fr_z, r, GEOM_PI, GEOM_TAU)
            v_u0.append(id0)
            v_u1.append(id1)
            e_arc0.append(solid.add_edge(id0, id1, c0))
            e_arc1.append(solid.add_edge(id1, id0, c1))

    var n_segs = (n - 1) if is_open_axis else n
    var tag_idx: Int32 = 0

    for seg in range(n_segs):
        var i = seg
        var j = (seg + 1) % n
        var r0 = pts[i].u; var z0 = pts[i].v
        var r1 = pts[j].u; var z1 = pts[j].v
        var dr = r1 - r0
        var dz = z1 - z0
        if dr * dr + dz * dz <= 1.0e-18:
            continue

        # Case 1: Horizontal planar disk or annulus (dz == 0)
        if abs(dz) <= 1.0e-9:
            if dr > 0.0:
                # Outward normal = -z_dir
                var fr_p = Frame3d(fr.origin + fr.z_dir * z0, fr.x_dir, vec3d_neg(fr.y_dir), vec3d_neg(fr.z_dir))
                var sp = AnalyticSurf3D.make_plane_frame(fr_p)
                var fp = TrimmedFace(sp, True)
                var lo = UVLoop(True)
                var e1_out = solid.edges[e_arc1[j]].copy()
                var e0_out = solid.edges[e_arc0[j]].copy()
                lo.add_coedge(CoEdge(e_arc1[j], e1_out.curve_3d, _fit_pcurve_for_curve_3d(fp, e1_out.curve_3d, -r1, r1), False))
                lo.add_coedge(CoEdge(e_arc0[j], e0_out.curve_3d, _fit_pcurve_for_curve_3d(fp, e0_out.curve_3d, -r1, r1), False))
                fp.set_outer_loop(lo)
                if r0 > 1.0e-9:
                    var lh = UVLoop(False)
                    var e0_in = solid.edges[e_arc0[i]].copy()
                    var e1_in = solid.edges[e_arc1[i]].copy()
                    lh.add_coedge(CoEdge(e_arc0[i], e0_in.curve_3d, _fit_pcurve_for_curve_3d(fp, e0_in.curve_3d, -r0, r0), True))
                    lh.add_coedge(CoEdge(e_arc1[i], e1_in.curve_3d, _fit_pcurve_for_curve_3d(fp, e1_in.curve_3d, -r0, r0), True))
                    fp.add_inner_loop(lh)
                solid.faces.append(fp^)
                solid.face_tags.append(tag_idx); solid.face_origins.append("revolve:plane_bot" + String(seg))
                tag_idx += 1
            else:
                # dr < 0 -> Outward normal = +z_dir
                var fr_p = Frame3d(fr.origin + fr.z_dir * z0, fr.x_dir, fr.y_dir, fr.z_dir)
                var sp = AnalyticSurf3D.make_plane_frame(fr_p)
                var fp = TrimmedFace(sp, True)
                var lo = UVLoop(True)
                var e0_out = solid.edges[e_arc0[i]].copy()
                var e1_out = solid.edges[e_arc1[i]].copy()
                lo.add_coedge(CoEdge(e_arc0[i], e0_out.curve_3d, _fit_pcurve_for_curve_3d(fp, e0_out.curve_3d, -r0, r0), True))
                lo.add_coedge(CoEdge(e_arc1[i], e1_out.curve_3d, _fit_pcurve_for_curve_3d(fp, e1_out.curve_3d, -r0, r0), True))
                fp.set_outer_loop(lo)
                if r1 > 1.0e-9:
                    var lh = UVLoop(False)
                    var e1_in = solid.edges[e_arc1[j]].copy()
                    var e0_in = solid.edges[e_arc0[j]].copy()
                    lh.add_coedge(CoEdge(e_arc1[j], e1_in.curve_3d, _fit_pcurve_for_curve_3d(fp, e1_in.curve_3d, -r1, r1), False))
                    lh.add_coedge(CoEdge(e_arc0[j], e0_in.curve_3d, _fit_pcurve_for_curve_3d(fp, e0_in.curve_3d, -r1, r1), False))
                    fp.add_inner_loop(lh)
                solid.faces.append(fp^)
                solid.face_tags.append(tag_idx); solid.face_origins.append("revolve:plane_top" + String(seg))
                tag_idx += 1
            continue

        # Case 2: Vertical cylinder (dr == 0, r0 > 0)
        if abs(dr) <= 1.0e-9:
            var R = 0.5 * (r0 + r1)
            var is_outer = dz > 0.0
            var lo_idx = i if is_outer else j
            var hi_idx = j if is_outer else i
            var z_lo = z0 if is_outer else z1
            var z_hi = z1 if is_outer else z0
            var cyl = AnalyticSurf3D(SURFACE_CYLINDER, fr, R, 0.0, 0.0)
            var es0_c = NurbsCurve3D.make_line(solid.vertices[v_u0[lo_idx]], solid.vertices[v_u0[hi_idx]])
            var es1_c = NurbsCurve3D.make_line(solid.vertices[v_u1[lo_idx]], solid.vertices[v_u1[hi_idx]])
            var es0 = solid.add_edge(v_u0[lo_idx], v_u0[hi_idx], es0_c)
            var es1 = solid.add_edge(v_u1[lo_idx], v_u1[hi_idx], es1_c)

            var e_b0 = solid.edges[e_arc0[lo_idx]].copy()
            var e_b1 = solid.edges[e_arc1[lo_idx]].copy()
            var e_t0 = solid.edges[e_arc0[hi_idx]].copy()
            var e_t1 = solid.edges[e_arc1[hi_idx]].copy()

            var fc0 = TrimmedFace(cyl, is_outer)
            var lc0 = UVLoop(True)
            lc0.add_coedge(CoEdge(e_arc0[lo_idx], e_b0.curve_3d, _fit_pcurve_for_curve_3d(fc0, e_b0.curve_3d, 0.0, GEOM_PI), True))
            lc0.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, z_lo), Vec2d(GEOM_PI, z_hi)), 0.0, 1.0), True))
            lc0.add_coedge(CoEdge(e_arc0[hi_idx], e_t0.curve_3d, _fit_pcurve_for_curve_3d(fc0, e_t0.curve_3d, 0.0, GEOM_PI), False))
            lc0.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, z_lo), Vec2d(0.0, z_hi)), 0.0, 1.0), False))
            fc0.set_outer_loop(lc0)

            var fc1 = TrimmedFace(cyl, is_outer)
            var lc1 = UVLoop(True)
            lc1.add_coedge(CoEdge(e_arc1[lo_idx], e_b1.curve_3d, _fit_pcurve_for_curve_3d(fc1, e_b1.curve_3d, GEOM_PI, GEOM_TAU), True))
            lc1.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_TAU, z_lo), Vec2d(GEOM_TAU, z_hi)), 0.0, 1.0), True))
            lc1.add_coedge(CoEdge(e_arc1[hi_idx], e_t1.curve_3d, _fit_pcurve_for_curve_3d(fc1, e_t1.curve_3d, GEOM_PI, GEOM_TAU), False))
            lc1.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, z_lo), Vec2d(GEOM_PI, z_hi)), 0.0, 1.0), False))
            fc1.set_outer_loop(lc1)

            solid.faces.append(fc0^); solid.face_tags.append(tag_idx); solid.face_origins.append("revolve:cyl" + String(seg) + "_0"); tag_idx += 1
            solid.faces.append(fc1^); solid.face_tags.append(tag_idx); solid.face_origins.append("revolve:cyl" + String(seg) + "_1"); tag_idx += 1
            continue

        # Case 3: Conical frustum or pointed cone (dr != 0, dz != 0)
        var slant = sqrt(dr * dr + dz * dz)
        var half_ang = atan2(abs(dr), abs(dz))
        var is_outer = dz > 0.0
        var r_sm_idx = i if r0 < r1 else j
        var r_bg_idx = j if r0 < r1 else i
        var r_sm = pts[r_sm_idx].u
        var z_sm = pts[r_sm_idx].v
        var z_bg = pts[r_bg_idx].v
        var opens_up = (z_bg > z_sm)  # True => cone_axis = +fr.z_dir, False => -fr.z_dir

        var es0_c = NurbsCurve3D.make_line(solid.vertices[v_u0[r_sm_idx]], solid.vertices[v_u0[r_bg_idx]])
        var es1_c = NurbsCurve3D.make_line(solid.vertices[v_u1[r_sm_idx]], solid.vertices[v_u1[r_bg_idx]])
        var es0 = solid.add_edge(v_u0[r_sm_idx], v_u0[r_bg_idx], es0_c)
        var es1 = solid.add_edge(v_u1[r_sm_idx], v_u1[r_bg_idx], es1_c)

        if opens_up:
            # cone_frame = (O + Z*z_sm, X, Y, Z): u_cone matches fr u directly
            var c_fr = Frame3d(fr.origin + fr.z_dir * z_sm, fr.x_dir, fr.y_dir, fr.z_dir)
            var cone = AnalyticSurf3D(SURFACE_CONE, c_fr, r_sm, 0.0, half_ang)
            var e_bg0 = solid.edges[e_arc0[r_bg_idx]].copy()
            var e_bg1 = solid.edges[e_arc1[r_bg_idx]].copy()

            var fk0 = TrimmedFace(cone, is_outer)
            var lk0 = UVLoop(True)
            if r_sm <= 1.0e-9:
                var ap_c = NurbsCurve3D.make_line(solid.vertices[v_u0[r_sm_idx]], solid.vertices[v_u0[r_sm_idx]])
                var e_ap0 = solid.add_edge(v_u0[r_sm_idx], v_u0[r_sm_idx], ap_c, True)
                lk0.add_coedge(CoEdge(e_ap0, ap_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(GEOM_PI, 0.0)), 0.0, 1.0), True))
            else:
                var e_sm0 = solid.edges[e_arc0[r_sm_idx]].copy()
                lk0.add_coedge(CoEdge(e_arc0[r_sm_idx], e_sm0.curve_3d, _fit_pcurve_for_curve_3d(fk0, e_sm0.curve_3d, 0.0, GEOM_PI), True))
            lk0.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, slant)), 0.0, 1.0), True))
            lk0.add_coedge(CoEdge(e_arc0[r_bg_idx], e_bg0.curve_3d, _fit_pcurve_for_curve_3d(fk0, e_bg0.curve_3d, 0.0, GEOM_PI), False))
            lk0.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, slant)), 0.0, 1.0), False))
            fk0.set_outer_loop(lk0)

            var fk1 = TrimmedFace(cone, is_outer)
            var lk1 = UVLoop(True)
            if r_sm <= 1.0e-9:
                var ap_c = NurbsCurve3D.make_line(solid.vertices[v_u0[r_sm_idx]], solid.vertices[v_u0[r_sm_idx]])
                var e_ap1 = solid.add_edge(v_u0[r_sm_idx], v_u0[r_sm_idx], ap_c, True)
                lk1.add_coedge(CoEdge(e_ap1, ap_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_TAU, 0.0)), 0.0, 1.0), True))
            else:
                var e_sm1 = solid.edges[e_arc1[r_sm_idx]].copy()
                lk1.add_coedge(CoEdge(e_arc1[r_sm_idx], e_sm1.curve_3d, _fit_pcurve_for_curve_3d(fk1, e_sm1.curve_3d, GEOM_PI, GEOM_TAU), True))
            lk1.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_TAU, 0.0), Vec2d(GEOM_TAU, slant)), 0.0, 1.0), True))
            lk1.add_coedge(CoEdge(e_arc1[r_bg_idx], e_bg1.curve_3d, _fit_pcurve_for_curve_3d(fk1, e_bg1.curve_3d, GEOM_PI, GEOM_TAU), False))
            lk1.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, slant)), 0.0, 1.0), False))
            fk1.set_outer_loop(lk1)

            solid.faces.append(fk0^); solid.face_tags.append(tag_idx); solid.face_origins.append("revolve:cone" + String(seg) + "_0"); tag_idx += 1
            solid.faces.append(fk1^); solid.face_tags.append(tag_idx); solid.face_origins.append("revolve:cone" + String(seg) + "_1"); tag_idx += 1
        else:
            # opens_down: cone_frame = (O + Z*z_sm, X, -Y, -Z); u_cone in [0,pi] maps to e_arc1 (reversed), [pi,2pi] to e_arc0 (reversed)
            var c_fr = Frame3d(fr.origin + fr.z_dir * z_sm, fr.x_dir, vec3d_neg(fr.y_dir), vec3d_neg(fr.z_dir))
            var cone = AnalyticSurf3D(SURFACE_CONE, c_fr, r_sm, 0.0, half_ang)
            var e_bg0 = solid.edges[e_arc0[r_bg_idx]].copy()
            var e_bg1 = solid.edges[e_arc1[r_bg_idx]].copy()

            var fk0 = TrimmedFace(cone, is_outer)
            var lk0 = UVLoop(True)
            if r_sm <= 1.0e-9:
                var ap_c = NurbsCurve3D.make_line(solid.vertices[v_u0[r_sm_idx]], solid.vertices[v_u0[r_sm_idx]])
                var e_ap0 = solid.add_edge(v_u0[r_sm_idx], v_u0[r_sm_idx], ap_c, True)
                lk0.add_coedge(CoEdge(e_ap0, ap_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(GEOM_PI, 0.0)), 0.0, 1.0), True))
            else:
                var e_sm1 = solid.edges[e_arc1[r_sm_idx]].copy()
                lk0.add_coedge(CoEdge(e_arc1[r_sm_idx], e_sm1.curve_3d, _fit_pcurve_for_curve_3d(fk0, e_sm1.curve_3d, 0.0, GEOM_PI), False))
            lk0.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, slant)), 0.0, 1.0), True))
            lk0.add_coedge(CoEdge(e_arc1[r_bg_idx], e_bg1.curve_3d, _fit_pcurve_for_curve_3d(fk0, e_bg1.curve_3d, 0.0, GEOM_PI), True))
            lk0.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, slant)), 0.0, 1.0), False))
            fk0.set_outer_loop(lk0)

            var fk1 = TrimmedFace(cone, is_outer)
            var lk1 = UVLoop(True)
            if r_sm <= 1.0e-9:
                var ap_c = NurbsCurve3D.make_line(solid.vertices[v_u0[r_sm_idx]], solid.vertices[v_u0[r_sm_idx]])
                var e_ap1 = solid.add_edge(v_u0[r_sm_idx], v_u0[r_sm_idx], ap_c, True)
                lk1.add_coedge(CoEdge(e_ap1, ap_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_TAU, 0.0)), 0.0, 1.0), True))
            else:
                var e_sm0 = solid.edges[e_arc0[r_sm_idx]].copy()
                lk1.add_coedge(CoEdge(e_arc0[r_sm_idx], e_sm0.curve_3d, _fit_pcurve_for_curve_3d(fk1, e_sm0.curve_3d, GEOM_PI, GEOM_TAU), False))
            lk1.add_coedge(CoEdge(es0, es0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_TAU, 0.0), Vec2d(GEOM_TAU, slant)), 0.0, 1.0), True))
            lk1.add_coedge(CoEdge(e_arc0[r_bg_idx], e_bg0.curve_3d, _fit_pcurve_for_curve_3d(fk1, e_bg0.curve_3d, GEOM_PI, GEOM_TAU), True))
            lk1.add_coedge(CoEdge(es1, es1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, 0.0), Vec2d(GEOM_PI, slant)), 0.0, 1.0), False))
            fk1.set_outer_loop(lk1)

            solid.faces.append(fk0^); solid.face_tags.append(tag_idx); solid.face_origins.append("revolve:cone" + String(seg) + "_0"); tag_idx += 1
            solid.faces.append(fk1^); solid.face_tags.append(tag_idx); solid.face_origins.append("revolve:cone" + String(seg) + "_1"); tag_idx += 1

    solid.recompute_aabbs()
    return solid^


def _loft_grid_shared_v(
    grid: List[List[Vec3d]],
    u_params: List[Float64],
    v_params: List[Float64],
    deg_u_in: Int,
    deg_v_in: Int,
) -> NurbsSurface3D:
    """Interpolate a `num_u x num_v` point grid `grid[iu][iv]` on exact shared `(u_params, v_params)`."""
    var nu = len(u_params)
    var nv = len(v_params)
    var p = min(deg_u_in, nu - 1)
    var q = min(deg_v_in, nv - 1)
    var ku = make_averaged_knots(u_params, p)
    var kv = make_averaged_knots(v_params, q)

    var mat_u = List[Float64](length=nu * nu, fill=0.0)
    for i in range(nu):
        var sp = find_span(nu - 1, p, u_params[i], ku)
        var Nu = basis_funs(sp, u_params[i], p, ku)
        for r in range(p + 1):
            mat_u[i * nu + (sp - p + r)] = Nu[r]

    var mat_v = List[Float64](length=nv * nv, fill=0.0)
    for j in range(nv):
        var sp = find_span(nv - 1, q, v_params[j], kv)
        var Nv = basis_funs(sp, v_params[j], q, kv)
        for r in range(q + 1):
            mat_v[j * nv + (sp - q + r)] = Nv[r]

    # Step 1: solve along u for each section j
    var rhs_u = List[Float64](length=nu * nv * 3, fill=0.0)
    for i in range(nu):
        for j in range(nv):
            var pt = grid[i][j]
            var off = i * (nv * 3) + j * 3
            rhs_u[off + 0] = pt.x
            rhs_u[off + 1] = pt.y
            rhs_u[off + 2] = pt.z
    var mid = solve_linear_multi_rhs(mat_u, rhs_u, nu, nv * 3)

    # Step 2: solve along v for each control row i
    var rhs_v = List[Float64](length=nv * nu * 3, fill=0.0)
    for j in range(nv):
        for i in range(nu):
            var src = i * (nv * 3) + j * 3
            var dst = j * (nu * 3) + i * 3
            rhs_v[dst + 0] = mid[src + 0]
            rhs_v[dst + 1] = mid[src + 1]
            rhs_v[dst + 2] = mid[src + 2]
    var sol = solve_linear_multi_rhs(mat_v, rhs_v, nv, nu * 3)

    var cpts = List[Vec4d]()
    for i in range(nu):
        for j in range(nv):
            var idx = j * (nu * 3) + i * 3
            cpts.append(Vec4d(sol[idx + 0], sol[idx + 1], sol[idx + 2], 1.0))
    return NurbsSurface3D(p, q, ku, kv, nu, nv, cpts)


def _newell_normal_3d(loop: List[Vec3d]) -> Vec3d:
    var n = len(loop)
    var nx = 0.0; var ny = 0.0; var nz = 0.0
    for i in range(n):
        var a = loop[i]
        var b = loop[(i + 1) % n]
        nx += (a.y - b.y) * (a.z + b.z)
        ny += (a.z - b.z) * (a.x + b.x)
        nz += (a.x - b.x) * (a.y + b.y)
    return vec3d_normalize(Vec3d(nx, ny, nz))


def _centroid_3d(pts: List[Vec3d]) -> Vec3d:
    if len(pts) == 0:
        return Vec3d(0.0, 0.0, 0.0)
    var acc = Vec3d(0.0, 0.0, 0.0)
    for i in range(len(pts)):
        acc = acc + pts[i]
    return acc * (1.0 / Float64(len(pts)))


def make_trimmed_loft(
    sections_in: List[List[Vec3d]], deg_v: Int = 3
) -> TrimmedBRepSolid:
    """Construct a capped watertight `TrimmedBRepSolid` by lofting closed planar multi-sections.

    Builds exact bit-matched NURBS lateral faces sharing identical `v_params` seam curves,
    plus exact planar bottom and top caps. Supports both polygonal (`M <= 6`: `M` lofted walls)
    and smooth multi-point closed profiles (`M > 6`: 2 smooth cubic NURBS half-shells).
    """
    var solid = TrimmedBRepSolid()
    var k_cnt = len(sections_in)
    if k_cnt < 2:
        return solid^
    var m = len(sections_in[0])
    if m < 3:
        return solid^
    for k in range(1, k_cnt):
        if len(sections_in[k]) != m:
            return solid^

    # Ensure every section is oriented CCW when viewed from the loft direction (c_top - c_bot)
    var secs = List[List[Vec3d]]()
    for k in range(k_cnt):
        secs.append(sections_in[k].copy())

    var c_bot = _centroid_3d(secs[0])
    var c_top = _centroid_3d(secs[k_cnt - 1])
    var loft_dir = vec3d_normalize(c_top - c_bot)
    var n_bot_ccw = _newell_normal_3d(secs[0])
    if n_bot_ccw.dot(loft_dir) < 0.0:
        for k in range(k_cnt):
            var rev = List[Vec3d]()
            var idx = m - 1
            while idx >= 0:
                rev.append(secs[k][idx])
                idx -= 1
            secs[k] = rev^
        n_bot_ccw = vec3d_neg(n_bot_ccw)
    var n_top_ccw = _newell_normal_3d(secs[k_cnt - 1])
    if n_top_ccw.dot(loft_dir) < 0.0:
        n_top_ccw = vec3d_neg(n_top_ccw)

    # Global chord-length v_params shared across ALL lateral walls so seam curves match bit-for-bit!
    var v_params = List[Float64](length=k_cnt, fill=0.0)
    var v_tot = 0.0
    for k in range(1, k_cnt):
        var avg_d = 0.0
        for i in range(m):
            avg_d += vec3d_dist(secs[k - 1][i], secs[k][i])
        v_tot += avg_d / Float64(m)
        v_params[k] = v_tot
    if v_tot > 1.0e-12:
        for k in range(k_cnt):
            v_params[k] /= v_tot
    else:
        for k in range(k_cnt):
            v_params[k] = Float64(k) / Float64(k_cnt - 1)
    v_params[k_cnt - 1] = 1.0

    # Partition each closed section into W patches: M linear-u walls for polygons (M<=6), or 2 smooth halves (M>6)
    var patch_starts = List[Int]()
    var patch_counts = List[Int]()
    var patch_deg_u: Int
    if m <= 6:
        patch_deg_u = 1
        for i in range(m):
            patch_starts.append(i)
            patch_counts.append(2)
    else:
        patch_deg_u = 3
        var half = m // 2
        patch_starts.append(0)
        patch_counts.append(half + 1)
        patch_starts.append(half)
        patch_counts.append(m - half + 1)

    var n_walls = len(patch_starts)
    var wall_surfs = List[NurbsSurface3D]()
    for w in range(n_walls):
        var st = patch_starts[w]
        var cnt = patch_counts[w]
        var grid = List[List[Vec3d]]()
        for iu in range(cnt):
            var col = List[Vec3d]()
            var p_idx = (st + iu) % m
            for k in range(k_cnt):
                col.append(secs[k][p_idx])
            grid.append(col^)
        var u_params = List[Float64]()
        for iu in range(cnt):
            u_params.append(Float64(iu) / Float64(cnt - 1))
        wall_surfs.append(_loft_grid_shared_v(grid, u_params, v_params, patch_deg_u, deg_v))

    # Build canonical corner vertices, seam edges, bottom edges, and top edges directly from NURBS iso-curves
    var v_bot = List[Int]()
    var v_top = List[Int]()
    var e_seam = List[Int]()
    for w in range(n_walls):
        var s = wall_surfs[w].copy()
        var vb_id = solid.add_vertex(s.eval_point(0.0, 0.0))
        var vt_id = solid.add_vertex(s.eval_point(0.0, 1.0))
        v_bot.append(vb_id)
        v_top.append(vt_id)
        var seam_cpts = List[Vec4d]()
        for j in range(s.num_v):
            seam_cpts.append(s.ctrl_pts[0 * s.num_v + j])
        var seam_c3 = NurbsCurve3D(s.deg_v, s.knots_v, seam_cpts)
        e_seam.append(solid.add_edge(vb_id, vt_id, seam_c3))

    var e_bot = List[Int]()
    var e_top = List[Int]()
    for w in range(n_walls):
        var s = wall_surfs[w].copy()
        var w_next = (w + 1) % n_walls
        var bot_cpts = List[Vec4d]()
        var top_cpts = List[Vec4d]()
        for i in range(s.num_u):
            bot_cpts.append(s.ctrl_pts[i * s.num_v + 0])
            top_cpts.append(s.ctrl_pts[i * s.num_v + (s.num_v - 1)])
        var bot_c3 = NurbsCurve3D(s.deg_u, s.knots_u, bot_cpts)
        var top_c3 = NurbsCurve3D(s.deg_u, s.knots_u, top_cpts)
        e_bot.append(solid.add_edge(v_bot[w], v_bot[w_next], bot_c3))
        e_top.append(solid.add_edge(v_top[w], v_top[w_next], top_c3))

    # Planar bottom cap (outward normal = -n_bot_ccw)
    var fr_bot = Frame3d.from_origin_z(c_bot, vec3d_neg(n_bot_ccw))
    var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot)
    var f_bot = TrimmedFace(s_bot, True)
    var l_bot = UVLoop(True)
    var kb = n_walls - 1
    while kb >= 0:
        var eid = e_bot[kb]
        var e = solid.edges[eid].copy()
        var pc = _fit_pcurve_for_curve_3d(f_bot, e.curve_3d, -1.0e6, 1.0e6, 25)
        l_bot.add_coedge(CoEdge(eid, e.curve_3d, pc, False))
        kb -= 1
    f_bot.set_outer_loop(l_bot)
    solid.faces.append(f_bot^)
    solid.face_tags.append(Int32(0)); solid.face_origins.append("loft:bot")

    # Planar top cap (outward normal = +n_top_ccw)
    var fr_top = Frame3d.from_origin_z(c_top, n_top_ccw)
    var s_top = AnalyticSurf3D.make_plane_frame(fr_top)
    var f_top = TrimmedFace(s_top, True)
    var l_top = UVLoop(True)
    for w in range(n_walls):
        var eid = e_top[w]
        var e = solid.edges[eid].copy()
        var pc = _fit_pcurve_for_curve_3d(f_top, e.curve_3d, -1.0e6, 1.0e6, 25)
        l_top.add_coedge(CoEdge(eid, e.curve_3d, pc, True))
    f_top.set_outer_loop(l_top)
    solid.faces.append(f_top^)
    solid.face_tags.append(Int32(1)); solid.face_origins.append("loft:top")

    # NURBS lateral faces
    for w in range(n_walls):
        var w_next = (w + 1) % n_walls
        var f_w = TrimmedFace(wall_surfs[w], True)
        var l_w = UVLoop(True)
        var eb_e = solid.edges[e_bot[w]].copy()
        var es_r = solid.edges[e_seam[w_next]].copy()
        var et_e = solid.edges[e_top[w]].copy()
        var es_l = solid.edges[e_seam[w]].copy()
        l_w.add_coedge(CoEdge(e_bot[w], eb_e.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
        l_w.add_coedge(CoEdge(e_seam[w_next], es_r.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
        l_w.add_coedge(CoEdge(e_top[w], et_e.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
        l_w.add_coedge(CoEdge(e_seam[w], es_l.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
        f_w.set_outer_loop(l_w)
        solid.faces.append(f_w^)
        solid.face_tags.append(Int32(2 + w)); solid.face_origins.append("loft:wall" + String(w))

    solid.recompute_aabbs()
    return solid^


def _project_planar_curve_to_pcurve(
    plane_surf: AnalyticSurf3D, curve_3d: NurbsCurve3D
) -> PCurve2D:
    """Project a planar rational `NurbsCurve3D` onto `plane_surf` with exact same parameterization."""
    var dom = curve_3d.domain()
    var cpts2 = List[Vec3d]()
    for i in range(len(curve_3d.ctrl_pts)):
        var cp = curve_3d.ctrl_pts[i]
        var uv = plane_surf.project(cp.to_vec3d())
        cpts2.append(Vec3d(uv.u * cp.w, uv.v * cp.w, cp.w))
    return PCurve2D(NurbsCurve2D(curve_3d.degree, curve_3d.knots, cpts2), dom.u, dom.v)


def compute_bishop_rmf_frames(
    spine: NurbsCurve3D, n_stations: Int = 24
) -> List[Frame3d]:
    """Compute twist-free Bishop Rotation-Minimizing Frames (Wang et al. Double Reflection) along `spine`.

    Zero Frenet flip singularities across inflection points, straight segments, and 3D helices.
    """
    var frames = List[Frame3d]()
    if len(spine.ctrl_pts) < 2:
        return frames^
    var k_cnt = max(4, n_stations)
    var dom = spine.domain()

    var pts = List[Vec3d]()
    var tangs = List[Vec3d]()
    for k in range(k_cnt):
        var s = Float64(k) / Float64(k_cnt - 1)
        var u = dom.u + (dom.v - dom.u) * s
        var ev = spine.eval_d2(u)
        pts.append(ev.p)
        tangs.append(ev.d1)

    for k in range(k_cnt):
        var t_vec = tangs[k]
        if t_vec.dot(t_vec) <= 1.0e-20:
            if k + 1 < k_cnt:
                t_vec = pts[k + 1] - pts[k]
            elif k > 0:
                t_vec = pts[k] - pts[k - 1]
            else:
                t_vec = Vec3d(0.0, 0.0, 1.0)
        tangs[k] = vec3d_normalize(t_vec)

    var f0 = Frame3d.from_origin_z(pts[0], tangs[0])
    var r = f0.x_dir
    var t = f0.z_dir
    frames.append(f0)

    for k in range(k_cnt - 1):
        var v1 = pts[k + 1] - pts[k]
        var c1 = v1.dot(v1)
        var t_next = tangs[k + 1]
        var r_next: Vec3d
        if c1 > 1.0e-24:
            var r_l = r - v1 * ((2.0 / c1) * v1.dot(r))
            var t_l = t - v1 * ((2.0 / c1) * v1.dot(t))
            var v2 = t_next - t_l
            var c2 = v2.dot(v2)
            if c2 > 1.0e-24:
                r_next = r_l - v2 * ((2.0 / c2) * v2.dot(r_l))
            else:
                r_next = r_l
        else:
            r_next = r

        r_next = r_next - t_next * r_next.dot(t_next)
        if r_next.dot(r_next) <= 1.0e-20:
            var fb = Frame3d.from_origin_z(pts[k + 1], t_next)
            r_next = fb.x_dir
        else:
            r_next = vec3d_normalize(r_next)
        var s_next = vec3d_normalize(t_next.cross(r_next))
        frames.append(Frame3d(pts[k + 1], r_next, s_next, t_next))
        r = r_next
        t = t_next

    return frames^


def _build_monotonic_chord_params(
    frames: List[Frame3d],
) -> Tuple[List[Float64], Float64]:
    """Build strictly monotonic normalized chord-length parameters in `[0, 1]` and total arc length."""
    var k_cnt = len(frames)
    var v_params = List[Float64](length=k_cnt, fill=0.0)
    if k_cnt < 2:
        return (v_params^, 0.0)

    var segs = List[Float64](capacity=k_cnt - 1)
    var v_tot = 0.0
    for k in range(1, k_cnt):
        var d = vec3d_dist(frames[k - 1].origin, frames[k].origin)
        segs.append(d)
        v_tot += d

    if v_tot <= 1.0e-12:
        for k in range(k_cnt):
            v_params[k] = Float64(k) / Float64(k_cnt - 1)
        return (v_params^, 0.0)

    # Guard against duplicate/stationary consecutive stations so B-spline collocation stays nonsingular
    var min_step = 1.0e-4 * (v_tot / Float64(k_cnt - 1))
    var acc_tot = 0.0
    for k in range(1, k_cnt):
        var d_safe = max(segs[k - 1], min_step)
        acc_tot += d_safe
        v_params[k] = acc_tot
    for k in range(k_cnt):
        v_params[k] /= acc_tot
    v_params[0] = 0.0
    v_params[k_cnt - 1] = 1.0
    return (v_params^, v_tot)


def _compensate_closed_rmf_holonomy(
    mut frames: List[Frame3d], v_params: List[Float64]
):
    """Distribute closed-loop Bishop RMF holonomy twist smoothly along `v_params` so end frame matches start."""
    var k_cnt = len(frames)
    if k_cnt < 3:
        return
    var f_start = frames[0]
    var f_end = frames[k_cnt - 1]
    var x0_proj = f_start.x_dir - f_end.z_dir * f_start.x_dir.dot(f_end.z_dir)
    var twist_total = 0.0
    if x0_proj.dot(x0_proj) > 1.0e-20:
        x0_proj = vec3d_normalize(x0_proj)
        var cos_tw = f_end.x_dir.dot(x0_proj)
        var sin_tw = f_end.y_dir.dot(x0_proj)
        twist_total = atan2(sin_tw, cos_tw)

    for k in range(1, k_cnt - 1):
        var ang = twist_total * v_params[k]
        var ca = cos(ang)
        var sa = sin(ang)
        var fk = frames[k]
        var nx = vec3d_normalize(fk.x_dir * ca + fk.y_dir * sa)
        var ny = vec3d_normalize(fk.z_dir.cross(nx))
        frames[k] = Frame3d(fk.origin, nx, ny, fk.z_dir)

    # Bit-exact frame closure at v = 1 matching v = 0
    frames[k_cnt - 1] = f_start


def make_trimmed_sweep(
    spine: NurbsCurve3D,
    profile_2d: List[Vec2d],
    n_stations: Int = 24,
    smooth_profile: Bool = False,
) -> TrimmedBRepSolid:
    """Sweep a closed 2D polygon `profile_2d` along a 3D `NurbsCurve3D` spine using Bishop RMF.

    By default (`smooth_profile=False`), builds exact degree-1 ruled faces for polygonal profiles
    of ANY vertex count `m >= 3` (crisp flat corners for octagons, L-brackets, I-beams, etc.).
    For closed spines (`dist(spine(0), spine(1)) <= 1e-6`), applies closed-loop Bishop holonomy
    twist compensation, welds start/end edges cleanly, and omits caps (zero interior bulkheads).
    """
    var solid = TrimmedBRepSolid()
    var pts = List[Vec2d]()
    for i in range(len(profile_2d)):
        if len(pts) == 0 or (profile_2d[i] - pts[len(pts) - 1]).length_sq() > 1.0e-18:
            pts.append(profile_2d[i])
    if len(pts) >= 2 and (pts[0] - pts[len(pts) - 1]).length_sq() <= 1.0e-18:
        _ = pts.pop()
    var m = len(pts)
    if m < 3 or len(spine.ctrl_pts) < 2:
        return solid^

    # Ensure CCW in 2D so swept wall normals point outward
    if _signed_area_2d(pts) < 0.0:
        var rev = List[Vec2d]()
        var k = m - 1
        while k >= 0:
            rev.append(pts[k])
            k -= 1
        pts = rev^

    var frames = compute_bishop_rmf_frames(spine, max(6, n_stations))
    var k_cnt = len(frames)
    if k_cnt < 2:
        return solid^

    # Strictly monotonic chord-length v_params along spine
    var vp_res = _build_monotonic_chord_params(frames)
    var v_params = vp_res[0].copy()
    var v_tot = vp_res[1]
    if v_tot <= 1.0e-9:
        return solid^

    var is_closed_spine = vec3d_dist(frames[0].origin, frames[k_cnt - 1].origin) <= 1.0e-6
    if is_closed_spine:
        _compensate_closed_rmf_holonomy(frames, v_params)

    var secs = List[List[Vec3d]]()
    for k in range(k_cnt):
        var sec = List[Vec3d]()
        for i in range(m):
            sec.append(frames[k].to_world_point(Vec3d(pts[i].u, pts[i].v, 0.0)))
        secs.append(sec^)

    var patch_starts = List[Int]()
    var patch_counts = List[Int]()
    var patch_deg_u: Int
    if smooth_profile and m > 6:
        patch_deg_u = 3
        var half = m // 2
        patch_starts.append(0)
        patch_counts.append(half + 1)
        patch_starts.append(half)
        patch_counts.append(m - half + 1)
    else:
        patch_deg_u = 1
        for i in range(m):
            patch_starts.append(i)
            patch_counts.append(2)

    var n_walls = len(patch_starts)
    var wall_surfs = List[NurbsSurface3D]()
    for w in range(n_walls):
        var st = patch_starts[w]
        var cnt = patch_counts[w]
        var grid = List[List[Vec3d]]()
        for iu in range(cnt):
            var col = List[Vec3d]()
            var p_idx = (st + iu) % m
            for k in range(k_cnt):
                col.append(secs[k][p_idx])
            grid.append(col^)
        var u_params = List[Float64]()
        for iu in range(cnt):
            u_params.append(Float64(iu) / Float64(cnt - 1))
        wall_surfs.append(_loft_grid_shared_v(grid, u_params, v_params, patch_deg_u, 3))

    var v_bot = List[Int]()
    var v_top = List[Int]()
    var e_seam = List[Int]()
    for w in range(n_walls):
        var s = wall_surfs[w].copy()
        var vb_id = solid.add_vertex(s.eval_point(0.0, 0.0))
        var vt_id = vb_id if is_closed_spine else solid.add_vertex(s.eval_point(0.0, 1.0))
        v_bot.append(vb_id)
        v_top.append(vt_id)
        var seam_cpts = List[Vec4d]()
        for j in range(s.num_v):
            seam_cpts.append(s.ctrl_pts[0 * s.num_v + j])
        var seam_c3 = NurbsCurve3D(s.deg_v, s.knots_v, seam_cpts)
        e_seam.append(solid.add_edge(vb_id, vt_id, seam_c3))

    var e_bot = List[Int]()
    var e_top = List[Int]()
    for w in range(n_walls):
        var s = wall_surfs[w].copy()
        var w_next = (w + 1) % n_walls
        var bot_cpts = List[Vec4d]()
        for i in range(s.num_u):
            bot_cpts.append(s.ctrl_pts[i * s.num_v + 0])
        var bot_c3 = NurbsCurve3D(s.deg_u, s.knots_u, bot_cpts)
        var eb_id = solid.add_edge(v_bot[w], v_bot[w_next], bot_c3)
        e_bot.append(eb_id)
        if is_closed_spine:
            e_top.append(eb_id)
        else:
            var top_cpts = List[Vec4d]()
            for i in range(s.num_u):
                top_cpts.append(s.ctrl_pts[i * s.num_v + (s.num_v - 1)])
            var top_c3 = NurbsCurve3D(s.deg_u, s.knots_u, top_cpts)
            e_top.append(solid.add_edge(v_top[w], v_top[w_next], top_c3))

    var tag_offset: Int32 = 0
    if not is_closed_spine:
        # Planar start cap (outward normal = -frames[0].z_dir)
        var f0 = frames[0]
        var fr_start = Frame3d(f0.origin, f0.x_dir, vec3d_neg(f0.y_dir), vec3d_neg(f0.z_dir))
        var s_start = AnalyticSurf3D.make_plane_frame(fr_start)
        var f_start = TrimmedFace(s_start, True)
        var l_start = UVLoop(True)
        var kb = n_walls - 1
        while kb >= 0:
            var eid = e_bot[kb]
            var e = solid.edges[eid].copy()
            var pc = _project_planar_curve_to_pcurve(s_start, e.curve_3d)
            l_start.add_coedge(CoEdge(eid, e.curve_3d, pc, False))
            kb -= 1
        f_start.set_outer_loop(l_start)
        solid.faces.append(f_start^)
        solid.face_tags.append(Int32(0)); solid.face_origins.append("sweep:cap_start")

        # Planar end cap (outward normal = +frames[k_cnt - 1].z_dir)
        var f1 = frames[k_cnt - 1]
        var s_end = AnalyticSurf3D.make_plane_frame(f1)
        var f_end = TrimmedFace(s_end, True)
        var l_end = UVLoop(True)
        for w in range(n_walls):
            var eid = e_top[w]
            var e = solid.edges[eid].copy()
            var pc = _project_planar_curve_to_pcurve(s_end, e.curve_3d)
            l_end.add_coedge(CoEdge(eid, e.curve_3d, pc, True))
        f_end.set_outer_loop(l_end)
        solid.faces.append(f_end^)
        solid.face_tags.append(Int32(1)); solid.face_origins.append("sweep:cap_end")
        tag_offset = 2

    # Swept NURBS lateral faces
    for w in range(n_walls):
        var w_next = (w + 1) % n_walls
        var f_w = TrimmedFace(wall_surfs[w], True)
        var l_w = UVLoop(True)
        var eb_e = solid.edges[e_bot[w]].copy()
        var es_r = solid.edges[e_seam[w_next]].copy()
        var et_e = solid.edges[e_top[w]].copy()
        var es_l = solid.edges[e_seam[w]].copy()
        l_w.add_coedge(CoEdge(e_bot[w], eb_e.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
        l_w.add_coedge(CoEdge(e_seam[w_next], es_r.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
        l_w.add_coedge(CoEdge(e_top[w], et_e.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
        l_w.add_coedge(CoEdge(e_seam[w], es_l.curve_3d, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
        f_w.set_outer_loop(l_w)
        solid.faces.append(f_w^)
        solid.face_tags.append(tag_offset + Int32(w)); solid.face_origins.append("sweep:wall" + String(w))

    solid.recompute_aabbs()
    return solid^


def _make_rational_sweep_half_tube(
    frames: List[Frame3d],
    radius: Float64,
    sign_half: Float64,
    knots_v: List[Float64],
    deg_v: Int,
    mat_v: List[Float64],
) -> NurbsSurface3D:
    """Build exact rational degree-(2, deg_v) half-circle NURBS tube along Bishop RMF `frames`."""
    var k_cnt = len(frames)
    var w_mid = sqrt(0.5)
    var w_u = Array[Float64, 5](fill=1.0)
    w_u[1] = w_mid
    w_u[3] = w_mid

    # Half 0 (sign=+1): theta in [0, pi]; Half 1 (sign=-1): theta in [pi, 2*pi]
    var tx = Array[Float64, 5](fill=0.0)
    var ty = Array[Float64, 5](fill=0.0)
    tx[0] = sign_half * radius;  ty[0] = 0.0
    tx[1] = sign_half * radius;  ty[1] = sign_half * radius
    tx[2] = 0.0;                 ty[2] = sign_half * radius
    tx[3] = -sign_half * radius; ty[3] = sign_half * radius
    tx[4] = -sign_half * radius; ty[4] = 0.0

    var rhs_v = List[Float64](length=k_cnt * 15, fill=0.0)
    for j in range(k_cnt):
        var fr = frames[j]
        for i in range(5):
            var p = fr.to_world_point(Vec3d(tx[i], ty[i], 0.0))
            var off = j * 15 + i * 3
            rhs_v[off + 0] = p.x
            rhs_v[off + 1] = p.y
            rhs_v[off + 2] = p.z

    var sol = solve_linear_multi_rhs(mat_v, rhs_v, k_cnt, 15)

    var ku = List[Float64]()
    ku.append(0.0); ku.append(0.0); ku.append(0.0)
    ku.append(0.5); ku.append(0.5)
    ku.append(1.0); ku.append(1.0); ku.append(1.0)

    var cpts = List[Vec4d]()
    for i in range(5):
        var wi = w_u[i]
        for j in range(k_cnt):
            var off = j * 15 + i * 3
            var q = Vec3d(sol[off + 0], sol[off + 1], sol[off + 2])
            cpts.append(Vec4d.from_point_weight(q, wi))

    return NurbsSurface3D(2, deg_v, ku, knots_v, 5, k_cnt, cpts)


def make_trimmed_sweep_pipe(
    spine: NurbsCurve3D,
    radius: Float64,
    n_stations: Int = 24,
) -> TrimmedBRepSolid:
    """Sweep an exact rational circular pipe of `radius` along 3D `spine` using Bishop RMF frames.

    For open spines, constructs 2 bit-matched rational degree-(2, 3) NURBS half-tube faces + 2 exact
    planar circular start/end caps. For closed spines (`dist(spine(0), spine(1)) <= 1e-6`), applies
    closed-loop Bishop holonomy twist compensation, welds start/end edges cleanly, and omits caps
    (exactly 2 lateral half-tube faces, zero interior bulkheads).
    """
    var solid = TrimmedBRepSolid()
    if len(spine.ctrl_pts) < 2 or radius <= 1.0e-12:
        return solid^

    var frames = compute_bishop_rmf_frames(spine, max(6, n_stations))
    var k_cnt = len(frames)
    if k_cnt < 2:
        return solid^

    var vp_res = _build_monotonic_chord_params(frames)
    var v_params = vp_res[0].copy()
    var v_tot = vp_res[1]
    if v_tot <= 1.0e-9:
        return solid^

    var is_closed_spine = vec3d_dist(frames[0].origin, frames[k_cnt - 1].origin) <= 1.0e-6
    if is_closed_spine:
        _compensate_closed_rmf_holonomy(frames, v_params)

    var deg_v = min(3, k_cnt - 1)
    var knots_v = make_averaged_knots(v_params, deg_v)
    var mat_v = List[Float64](length=k_cnt * k_cnt, fill=0.0)
    for j in range(k_cnt):
        var sp = find_span(k_cnt - 1, deg_v, v_params[j], knots_v)
        var Nv = basis_funs(sp, v_params[j], deg_v, knots_v)
        for r in range(deg_v + 1):
            mat_v[j * k_cnt + (sp - deg_v + r)] = Nv[r]

    var surf0 = _make_rational_sweep_half_tube(frames, radius, 1.0, knots_v, deg_v, mat_v)
    var surf1 = _make_rational_sweep_half_tube(frames, radius, -1.0, knots_v, deg_v, mat_v)

    var vb0 = solid.add_vertex(surf0.eval_point(0.0, 0.0))
    var vb1 = solid.add_vertex(surf0.eval_point(1.0, 0.0))
    var vt0 = vb0 if is_closed_spine else solid.add_vertex(surf0.eval_point(0.0, 1.0))
    var vt1 = vb1 if is_closed_spine else solid.add_vertex(surf0.eval_point(1.0, 1.0))

    # Extract exact bit-matched seam and circular cap boundary curves from NURBS control nets
    var seam0_cpts = List[Vec4d]()
    var seam1_cpts = List[Vec4d]()
    for j in range(k_cnt):
        seam0_cpts.append(surf0.ctrl_pts[0 * k_cnt + j])
        seam1_cpts.append(surf0.ctrl_pts[4 * k_cnt + j])
    var seam0_c = NurbsCurve3D(deg_v, knots_v, seam0_cpts)
    var seam1_c = NurbsCurve3D(deg_v, knots_v, seam1_cpts)

    var eb0_cpts = List[Vec4d]()
    var eb1_cpts = List[Vec4d]()
    for i in range(5):
        eb0_cpts.append(surf0.ctrl_pts[i * k_cnt + 0])
        eb1_cpts.append(surf1.ctrl_pts[i * k_cnt + 0])
    var eb0_c = NurbsCurve3D(2, surf0.knots_u, eb0_cpts)
    var eb1_c = NurbsCurve3D(2, surf1.knots_u, eb1_cpts)

    var e_bot0 = solid.add_edge(vb0, vb1, eb0_c)
    var e_bot1 = solid.add_edge(vb1, vb0, eb1_c)
    var e_seam0 = solid.add_edge(vb0, vt0, seam0_c)
    var e_seam1 = solid.add_edge(vb1, vt1, seam1_c)

    var e_top0: Int
    var e_top1: Int
    var et0_c: NurbsCurve3D
    var et1_c: NurbsCurve3D
    if is_closed_spine:
        e_top0 = e_bot0
        e_top1 = e_bot1
        et0_c = eb0_c.copy()
        et1_c = eb1_c.copy()
    else:
        var et0_cpts = List[Vec4d]()
        var et1_cpts = List[Vec4d]()
        for i in range(5):
            et0_cpts.append(surf0.ctrl_pts[i * k_cnt + (k_cnt - 1)])
            et1_cpts.append(surf1.ctrl_pts[i * k_cnt + (k_cnt - 1)])
        et0_c = NurbsCurve3D(2, surf0.knots_u, et0_cpts)
        et1_c = NurbsCurve3D(2, surf1.knots_u, et1_cpts)
        e_top0 = solid.add_edge(vt0, vt1, et0_c)
        e_top1 = solid.add_edge(vt1, vt0, et1_c)

    # Lateral rational NURBS half-tube 0 (outward normal = du x dv)
    var f_t0 = TrimmedFace(surf0, True)
    var l_t0 = UVLoop(True)
    l_t0.add_coedge(CoEdge(e_bot0, eb0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_t0.add_coedge(CoEdge(e_seam1, seam1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_t0.add_coedge(CoEdge(e_top0, et0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_t0.add_coedge(CoEdge(e_seam0, seam0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_t0.set_outer_loop(l_t0)

    # Lateral rational NURBS half-tube 1 (outward normal = du x dv)
    var f_t1 = TrimmedFace(surf1, True)
    var l_t1 = UVLoop(True)
    l_t1.add_coedge(CoEdge(e_bot1, eb1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_t1.add_coedge(CoEdge(e_seam0, seam0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_t1.add_coedge(CoEdge(e_top1, et1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_t1.add_coedge(CoEdge(e_seam1, seam1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_t1.set_outer_loop(l_t1)

    if not is_closed_spine:
        # Start planar circular cap (outward normal = -frames[0].z_dir)
        var f0 = frames[0]
        var fr_start = Frame3d(f0.origin, f0.x_dir, vec3d_neg(f0.y_dir), vec3d_neg(f0.z_dir))
        var s_start = AnalyticSurf3D.make_plane_frame(fr_start)
        var f_start = TrimmedFace(s_start, True)
        var l_start = UVLoop(True)
        l_start.add_coedge(CoEdge(e_bot1, eb1_c, _project_planar_curve_to_pcurve(s_start, eb1_c), False))
        l_start.add_coedge(CoEdge(e_bot0, eb0_c, _project_planar_curve_to_pcurve(s_start, eb0_c), False))
        f_start.set_outer_loop(l_start)

        # End planar circular cap (outward normal = +frames[k_cnt - 1].z_dir)
        var f1 = frames[k_cnt - 1]
        var s_end = AnalyticSurf3D.make_plane_frame(f1)
        var f_end = TrimmedFace(s_end, True)
        var l_end = UVLoop(True)
        l_end.add_coedge(CoEdge(e_top0, et0_c, _project_planar_curve_to_pcurve(s_end, et0_c), True))
        l_end.add_coedge(CoEdge(e_top1, et1_c, _project_planar_curve_to_pcurve(s_end, et1_c), True))
        f_end.set_outer_loop(l_end)

        solid.faces.append(f_start^)
        solid.faces.append(f_end^)
        solid.faces.append(f_t0^)
        solid.faces.append(f_t1^)
        solid.face_tags.append(Int32(0)); solid.face_origins.append("sweep_pipe:cap_start")
        solid.face_tags.append(Int32(1)); solid.face_origins.append("sweep_pipe:cap_end")
        solid.face_tags.append(Int32(2)); solid.face_origins.append("sweep_pipe:tube0")
        solid.face_tags.append(Int32(3)); solid.face_origins.append("sweep_pipe:tube1")
    else:
        solid.faces.append(f_t0^)
        solid.faces.append(f_t1^)
        solid.face_tags.append(Int32(0)); solid.face_origins.append("sweep_pipe:tube0")
        solid.face_tags.append(Int32(1)); solid.face_origins.append("sweep_pipe:tube1")

    solid.recompute_aabbs()
    return solid^


def make_trimmed_pipe_helix(
    r_helix: Float64,
    pitch: Float64,
    turns: Float64,
    r_tube: Float64,
) -> TrimmedBRepSolid:
    """Construct a watertight 3D helical pipe `TrimmedBRepSolid` via Bishop RMF sweeping."""
    if (
        r_helix <= 1.0e-9
        or abs(turns) <= 1.0e-9
        or r_tube <= 1.0e-9
        or abs(pitch) <= 1.0e-9
    ):
        return TrimmedBRepSolid()
    # Guard against coil-to-coil collision on multi-turn helices and local curvature self-intersection
    if abs(turns) > 1.0 + 1.0e-9 and abs(pitch) <= 2.0 * r_tube + 1.0e-6:
        return TrimmedBRepSolid()
    var b_pitch = pitch / GEOM_TAU
    var kappa_helix = r_helix / (r_helix * r_helix + b_pitch * b_pitch)
    if r_tube * kappa_helix >= 1.0 - 1.0e-6:
        return TrimmedBRepSolid()
    var n_spine = max(25, Int(ceil(abs(turns) * 24.0)) + 1)
    var pts = List[Vec3d]()
    var prms = List[Float64]()
    for i in range(n_spine):
        var s = Float64(i) / Float64(n_spine - 1)
        var th = GEOM_TAU * turns * s
        pts.append(Vec3d(r_helix * cos(th), r_helix * sin(th), pitch * turns * s))
        prms.append(s)
    var spine = _fit_nurbs_curve_3d(pts, prms)
    var n_stations = max(24, Int(ceil(abs(turns) * 20.0)) + 1)
    var solid = make_trimmed_sweep_pipe(spine, r_tube, n_stations)
    if len(solid.face_origins) == 4:
        solid.face_origins[0] = "helix_pipe:cap_start"
        solid.face_origins[1] = "helix_pipe:cap_end"
        solid.face_origins[2] = "helix_pipe:tube0"
        solid.face_origins[3] = "helix_pipe:tube1"
    return solid^


# ============================================================================
# 4. Watertight Trimmed-NURBS CDT Mesher (Hole-Bridging + Ear-Clip + Lawson)
# ============================================================================


@fieldwise_init
struct _UVVert(Copyable, ImplicitlyCopyable, Movable):
    var uv: Vec2d
    var global_vid: Int


@fieldwise_init
struct _UVTri(Copyable, ImplicitlyCopyable, Movable):
    var a: Int
    var b: Int
    var c: Int
    var alive: Bool


struct _EdgeDisc(Copyable, Movable):
    """Single canonical discretization of a unique 3D topological edge."""
    var params: List[Float64]
    var vids: List[Int]

    def __init__(out self):
        self.params = List[Float64]()
        self.vids = List[Int]()

    def __init__(out self, *, copy: Self):
        self.params = copy.params.copy()
        self.vids = copy.vids.copy()


def _discretize_curve_adaptive(
    curve: NurbsCurve3D,
    t0: Float64,
    t1: Float64,
    chord_tol: Float64,
    min_segs: Int,
) -> List[Float64]:
    """Adaptive chord-deviation subdivision of a 3D NURBS curve returning sorted `t` samples."""
    var ts = List[Float64]()
    if curve.degree == 1 and len(curve.ctrl_pts) == 2:
        ts.append(t0)
        ts.append(t1)
        return ts^

    var segs = max(2, min_segs)
    var raw = List[Float64]()
    for i in range(segs + 1):
        raw.append(t0 + (t1 - t0) * (Float64(i) / Float64(segs)))

    # Adaptive midpoint chord-deviation refinement (up to 4 passes)
    var tol = max(1.0e-5, chord_tol)
    for _ in range(4):
        var next_ts = List[Float64]()
        var changed = False
        for i in range(len(raw) - 1):
            var ta = raw[i]
            var tb = raw[i + 1]
            next_ts.append(ta)
            var tm = 0.5 * (ta + tb)
            var pa = curve.eval_point(ta)
            var pb = curve.eval_point(tb)
            var pm = curve.eval_point(tm)
            var chord_mid = (pa + pb) * 0.5
            var dev = vec3d_dist(pm, chord_mid)
            if dev > tol and len(raw) < 128:
                next_ts.append(tm)
                changed = True
        next_ts.append(raw[len(raw) - 1])
        raw = next_ts^
        if not changed:
            break
    return raw^


def _point_in_tri_uv(p: Vec2d, a: Vec2d, b: Vec2d, c: Vec2d) -> Bool:
    var o0 = orient2d_exact(a.u, a.v, b.u, b.v, p.u, p.v)
    var o1 = orient2d_exact(b.u, b.v, c.u, c.v, p.u, p.v)
    var o2 = orient2d_exact(c.u, c.v, a.u, a.v, p.u, p.v)
    return o0 >= -1.0e-14 and o1 >= -1.0e-14 and o2 >= -1.0e-14


def _uv_eq(a: Vec2d, b: Vec2d, eps: Float64 = 1.0e-10) -> Bool:
    return abs(a.u - b.u) <= eps and abs(a.v - b.v) <= eps


def _seg_dist_sq_2d(p: Vec2d, a: Vec2d, b: Vec2d) -> Float64:
    var ab = b - a
    var l2 = ab.length_sq()
    if l2 <= 1.0e-24:
        return (p - a).length_sq()
    var t = clamp_f64((p - a).dot(ab) / l2, 0.0, 1.0)
    var proj = a + ab * t
    return (p - proj).length_sq()


def _bridge_holes_eberly(
    outer_in: List[Int],
    holes_in: List[List[Int]],
    verts: List[_UVVert],
) -> List[Int]:
    """Splice CW inner holes into CCW outer loop via Eberly's visible rightmost-vertex bridge."""
    var poly = outer_in.copy()
    var n_holes = len(holes_in)
    if n_holes == 0:
        return poly^

    # Order holes by descending max-u vertex
    var hole_order = List[Int]()
    var hole_rm_idx = List[Int]()
    var hole_max_u = List[Float64]()
    for hi in range(n_holes):
        var h = holes_in[hi].copy()
        var best_k = 0
        var best_u = verts[h[0]].uv.u
        for k in range(1, len(h)):
            var u = verts[h[k]].uv.u
            if u > best_u or (u == best_u and verts[h[k]].uv.v > verts[h[best_k]].uv.v):
                best_u = u
                best_k = k
        hole_order.append(hi)
        hole_rm_idx.append(best_k)
        hole_max_u.append(best_u)

    # Sort descending by hole_max_u
    for i in range(1, n_holes):
        var ko = hole_order[i]
        var kr = hole_rm_idx[i]
        var ku = hole_max_u[i]
        var j = i - 1
        while j >= 0 and hole_max_u[j] < ku:
            hole_order[j + 1] = hole_order[j]
            hole_rm_idx[j + 1] = hole_rm_idx[j]
            hole_max_u[j + 1] = hole_max_u[j]
            j -= 1
        hole_order[j + 1] = ko
        hole_rm_idx[j + 1] = kr
        hole_max_u[j + 1] = ku

    for ord_i in range(n_holes):
        var hi = hole_order[ord_i]
        var h = holes_in[hi].copy()
        var m_idx = hole_rm_idx[ord_i]
        var m_pt = verts[h[m_idx]].uv

        # Cast +u horizontal ray from m_pt to closest edge of current poly
        var best_x = 1.0e300
        var best_edge_a = -1
        var best_edge_b = -1
        var hit_exact_v = -1
        var np = len(poly)
        for i in range(np):
            var a_idx = i
            var b_idx = (i + 1) % np
            var pa = verts[poly[a_idx]].uv
            var pb = verts[poly[b_idx]].uv
            if abs(pa.v - m_pt.v) <= 1.0e-12 and pa.u >= m_pt.u - 1.0e-12:
                if pa.u < best_x:
                    best_x = pa.u
                    hit_exact_v = a_idx
                    best_edge_a = a_idx
                    best_edge_b = b_idx
            elif (pa.v <= m_pt.v and pb.v > m_pt.v) or (pb.v <= m_pt.v and pa.v > m_pt.v):
                var frac = (m_pt.v - pa.v) / (pb.v - pa.v)
                var xi = pa.u + frac * (pb.u - pa.u)
                if xi >= m_pt.u - 1.0e-12 and xi < best_x:
                    best_x = xi
                    hit_exact_v = -1
                    best_edge_a = a_idx
                    best_edge_b = b_idx

        var bridge_idx = 0
        if hit_exact_v >= 0:
            bridge_idx = hit_exact_v
        elif best_edge_a >= 0:
            var pa = verts[poly[best_edge_a]].uv
            var pb = verts[poly[best_edge_b]].uv
            var p_idx = best_edge_a if pa.u >= pb.u else best_edge_b
            var p_pt = verts[poly[p_idx]].uv
            var i_pt = Vec2d(best_x, m_pt.v)

            # Check if any reflex vertex of poly lies inside triangle (m_pt, i_pt, p_pt)
            var chosen = p_idx
            var best_ang = 1.0e300
            var best_d2 = (p_pt - m_pt).length_sq()
            var tri_ccw = orient2d_exact(m_pt.u, m_pt.v, i_pt.u, i_pt.v, p_pt.u, p_pt.v)
            if abs(tri_ccw) > 1.0e-15:
                var ta = m_pt
                var tb = i_pt if tri_ccw > 0.0 else p_pt
                var tc = p_pt if tri_ccw > 0.0 else i_pt
                for k in range(np):
                    if k == p_idx:
                        continue
                    var r_pt = verts[poly[k]].uv
                    if _uv_eq(r_pt, m_pt) or _uv_eq(r_pt, p_pt):
                        continue
                    var prev_pt = verts[poly[(k + np - 1) % np]].uv
                    var next_pt = verts[poly[(k + 1) % np]].uv
                    if orient2d_exact(prev_pt.u, prev_pt.v, r_pt.u, r_pt.v, next_pt.u, next_pt.v) < 0.0:
                        if _point_in_tri_uv(r_pt, ta, tb, tc):
                            var ang = abs(atan2(r_pt.v - m_pt.v, r_pt.u - m_pt.u))
                            var d2 = (r_pt - m_pt).length_sq()
                            if ang < best_ang - 1.0e-12 or (abs(ang - best_ang) <= 1.0e-12 and d2 < best_d2):
                                best_ang = ang
                                best_d2 = d2
                                chosen = k
            bridge_idx = chosen
        else:
            # Fallback: closest visible vertex of poly
            var best_d2 = 1.0e300
            for i in range(np):
                var d2 = (verts[poly[i]].uv - m_pt).length_sq()
                if d2 < best_d2:
                    best_d2 = d2
                    bridge_idx = i

        # Splice hole h starting at m_idx into poly at bridge_idx
        var next_poly = List[Int]()
        for i in range(bridge_idx + 1):
            next_poly.append(poly[i])
        var nh = len(h)
        for k in range(nh):
            next_poly.append(h[(m_idx + k) % nh])
        next_poly.append(h[m_idx])
        next_poly.append(poly[bridge_idx])
        for i in range(bridge_idx + 1, np):
            next_poly.append(poly[i])
        poly = next_poly^

    return poly^


def _ear_clip_polygon_uv(
    poly_in: List[Int], verts: List[_UVVert]
) -> List[_UVTri]:
    """Exact `orient2d_exact` ear-clipping triangulation of a simple (or hole-bridged) UV polygon."""
    var tris = List[_UVTri]()
    var ring = poly_in.copy()

    # Remove consecutive duplicate indices if any
    var clean = List[Int]()
    for i in range(len(ring)):
        if len(clean) == 0 or clean[len(clean) - 1] != ring[i]:
            clean.append(ring[i])
    if len(clean) >= 2 and clean[0] == clean[len(clean) - 1]:
        _ = clean.pop()
    ring = clean^

    var max_iters = len(ring) * len(ring) + 16
    var iters = 0
    while len(ring) > 3 and iters < max_iters:
        iters += 1
        var n = len(ring)
        var best_ear = -1
        var best_score = -1.0e300

        for i in range(n):
            var ia = ring[(i + n - 1) % n]
            var ib = ring[i]
            var ic = ring[(i + 1) % n]
            var pa = verts[ia].uv
            var pb = verts[ib].uv
            var pc = verts[ic].uv
            var area2 = orient2d_exact(pa.u, pa.v, pb.u, pb.v, pc.u, pc.v)
            if area2 <= 1.0e-15:
                continue

            var valid = True
            for j in range(n):
                var iv = ring[j]
                if iv == ia or iv == ib or iv == ic:
                    continue
                var pv = verts[iv].uv
                if _uv_eq(pv, pa) or _uv_eq(pv, pb) or _uv_eq(pv, pc):
                    continue
                if _point_in_tri_uv(pv, pa, pb, pc):
                    valid = False
                    break
            if not valid:
                continue

            var l0 = (pb - pa).length()
            var l1 = (pc - pb).length()
            var l2 = (pa - pc).length()
            var perim = l0 + l1 + l2
            var score = area2 / max(perim * perim, 1.0e-18)
            if score > best_score:
                best_score = score
                best_ear = i

        if best_ear < 0:
            # Fallback for exact collinear / zero-area bridge vertices
            for i in range(n):
                var ia = ring[(i + n - 1) % n]
                var ib = ring[i]
                var ic = ring[(i + 1) % n]
                var pa = verts[ia].uv
                var pb = verts[ib].uv
                var pc = verts[ic].uv
                var area2 = orient2d_exact(pa.u, pa.v, pb.u, pb.v, pc.u, pc.v)
                if area2 >= -1.0e-12:
                    best_ear = i
                    break
            if best_ear < 0:
                best_ear = 0

        var ia = ring[(best_ear + n - 1) % n]
        var ib = ring[best_ear]
        var ic = ring[(best_ear + 1) % n]
        if ia != ib and ib != ic and ic != ia:
            tris.append(_UVTri(ia, ib, ic, True))
        var next_ring = List[Int]()
        for i in range(n):
            if i != best_ear:
                next_ring.append(ring[i])
        ring = next_ring^

    if len(ring) == 3:
        if ring[0] != ring[1] and ring[1] != ring[2] and ring[2] != ring[0]:
            tris.append(_UVTri(ring[0], ring[1], ring[2], True))
    return tris^


def _is_constrained_edge(
    a: Int, b: Int, constrained_a: List[Int], constrained_b: List[Int]
) -> Bool:
    var lo = min(a, b)
    var hi = max(a, b)
    for i in range(len(constrained_a)):
        if constrained_a[i] == lo and constrained_b[i] == hi:
            return True
    return False


def _insert_steiner_points_and_flip(
    mut tris: List[_UVTri],
    mut verts: List[_UVVert],
    steiner_pts: List[_UVVert],
    constrained_a: List[Int],
    constrained_b: List[Int],
):
    """Insert interior Steiner points into UV triangulation and perform constrained Lawson flips."""
    for si in range(len(steiner_pts)):
        var sv = steiner_pts[si]
        var q = sv.uv
        var found_ti = -1
        var on_edge_idx = -1  # 0=(a,b), 1=(b,c), 2=(c,a)
        for ti in range(len(tris)):
            if not tris[ti].alive:
                continue
            var pa = verts[tris[ti].a].uv
            var pb = verts[tris[ti].b].uv
            var pc = verts[tris[ti].c].uv
            var o0 = orient2d_exact(pa.u, pa.v, pb.u, pb.v, q.u, q.v)
            var o1 = orient2d_exact(pb.u, pb.v, pc.u, pc.v, q.u, q.v)
            var o2 = orient2d_exact(pc.u, pc.v, pa.u, pa.v, q.u, q.v)
            if o0 >= -1.0e-13 and o1 >= -1.0e-13 and o2 >= -1.0e-13:
                found_ti = ti
                if o0 <= 1.0e-13:
                    on_edge_idx = 0
                elif o1 <= 1.0e-13:
                    on_edge_idx = 1
                elif o2 <= 1.0e-13:
                    on_edge_idx = 2
                break
        if found_ti < 0:
            continue

        var t = tris[found_ti]
        if on_edge_idx >= 0:
            var ea = t.a
            var eb = t.b
            var ec = t.c
            if on_edge_idx == 1:
                ea = t.b
                eb = t.c
                ec = t.a
            elif on_edge_idx == 2:
                ea = t.c
                eb = t.a
                ec = t.b
            if _is_constrained_edge(ea, eb, constrained_a, constrained_b):
                continue
            # Find adjacent triangle sharing (eb, ea)
            var adj_ti = -1
            var ed = -1
            for tj in range(len(tris)):
                if tj == found_ti or not tris[tj].alive:
                    continue
                var ot = tris[tj]
                if ot.a == eb and ot.b == ea:
                    adj_ti = tj
                    ed = ot.c
                    break
                if ot.b == eb and ot.c == ea:
                    adj_ti = tj
                    ed = ot.a
                    break
                if ot.c == eb and ot.a == ea:
                    adj_ti = tj
                    ed = ot.b
                    break
            if adj_ti < 0:
                continue
            var q_idx = len(verts)
            verts.append(sv)
            tris[found_ti].alive = False
            tris[adj_ti].alive = False
            tris.append(_UVTri(ea, q_idx, ec, True))
            tris.append(_UVTri(q_idx, eb, ec, True))
            tris.append(_UVTri(eb, q_idx, ed, True))
            tris.append(_UVTri(q_idx, ea, ed, True))
        else:
            var q_idx = len(verts)
            verts.append(sv)
            tris[found_ti].alive = False
            tris.append(_UVTri(t.a, t.b, q_idx, True))
            tris.append(_UVTri(t.b, t.c, q_idx, True))
            tris.append(_UVTri(t.c, t.a, q_idx, True))

    # Constrained Lawson Delaunay flips using exact Shewchuk `incircle2d_exact`
    var max_passes = max(24, min(128, len(tris)))
    for _ in range(max_passes):
        var flipped = False
        var nt = len(tris)
        for ti in range(nt):
            if not tris[ti].alive:
                continue
            var t1 = tris[ti]
            var edges_a = Array[Int, 3](fill=0)
            var edges_b = Array[Int, 3](fill=0)
            var opp_c = Array[Int, 3](fill=0)
            edges_a[0] = t1.a
            edges_b[0] = t1.b
            opp_c[0] = t1.c
            edges_a[1] = t1.b
            edges_b[1] = t1.c
            opp_c[1] = t1.a
            edges_a[2] = t1.c
            edges_b[2] = t1.a
            opp_c[2] = t1.b

            for ek in range(3):
                var u = edges_a[ek]
                var v = edges_b[ek]
                var c = opp_c[ek]
                if _is_constrained_edge(u, v, constrained_a, constrained_b):
                    continue
                # Find adjacent triangle with directed edge (v, u)
                var adj = -1
                var d = -1
                for tj in range(ti + 1, nt):
                    if not tris[tj].alive:
                        continue
                    var t2 = tris[tj]
                    if t2.a == v and t2.b == u:
                        adj = tj
                        d = t2.c
                        break
                    if t2.b == v and t2.c == u:
                        adj = tj
                        d = t2.a
                        break
                    if t2.c == v and t2.a == u:
                        adj = tj
                        d = t2.b
                        break
                if adj < 0 or d == c:
                    continue

                var pu = verts[u].uv
                var pv = verts[v].uv
                var pc = verts[c].uv
                var pd = verts[d].uv
                # Quad (u, d, v, c) must be strictly convex
                if (
                    orient2d_exact(pc.u, pc.v, pu.u, pu.v, pd.u, pd.v) <= 1.0e-14
                    or orient2d_exact(pd.u, pd.v, pv.u, pv.v, pc.u, pc.v) <= 1.0e-14
                ):
                    continue
                if incircle2d_exact(pu.u, pu.v, pv.u, pv.v, pc.u, pc.v, pd.u, pd.v) > 1.0e-14:
                    tris[ti] = _UVTri(c, u, d, True)
                    tris[adj] = _UVTri(d, v, c, True)
                    flipped = True
                    break
        if not flipped:
            break


def _sample_loop_from_edge_discs(
    loop: UVLoop,
    edge_discs: List[_EdgeDisc],
    edges: List[TopoCurveEdge],
    mut verts: List[_UVVert],
    mut constrained_a: List[Int],
    mut constrained_b: List[Int],
) -> List[Int]:
    """Assemble UV loop vertices using the canonical per-edge discretization (ZERO T-junctions)."""
    var loop_v = List[Int]()
    for ci in range(len(loop.coedges)):
        var ce = loop.coedges[ci].copy()
        var eid = ce.edge_id
        var disc = edge_discs[eid].copy()
        var is_deg = edges[eid].is_degenerate
        var n_pts = len(disc.params)
        if is_deg or n_pts < 2:
            # Degenerate pole edge: 1 straight UV segment with start & end mapping to same 3D pole vertex
            var t_start = ce.t0 if ce.same_sense else ce.t1
            var uv_s = ce.pcurve.eval(t_start)
            var vid_pole = edges[eid].v0
            var idx = len(verts)
            verts.append(_UVVert(uv_s, vid_pole))
            loop_v.append(idx)
            continue

        # Append all points along coedge except the very last endpoint (which is start of next coedge)
        var t_dom_span = edges[eid].t1 - edges[eid].t0
        var pc_span = ce.t1 - ce.t0
        for s in range(n_pts - 1):
            var k = s if ce.same_sense else (n_pts - 1 - s)
            var t_edge = disc.params[k]
            var frac = (t_edge - edges[eid].t0) / t_dom_span if abs(t_dom_span) > 1.0e-15 else 0.0
            var t_pc = ce.t0 + pc_span * frac
            var uv = ce.pcurve.eval(t_pc)
            var vid = disc.vids[k]
            var idx = len(verts)
            verts.append(_UVVert(uv, vid))
            loop_v.append(idx)

    # Record constrained boundary edges of this loop
    var nl = len(loop_v)
    for i in range(nl):
        var a = loop_v[i]
        var b = loop_v[(i + 1) % nl]
        constrained_a.append(min(a, b))
        constrained_b.append(max(a, b))
    return loop_v^


def _audit_watertight_edges(
    indices: List[Int], positions: List[Vec3d]
) -> Tuple[Int, Int, Int, Float64, Float64]:
    """Compute `(unique_edges, open_edges, non_manifold_edges, volume, surface_area)`."""
    var n_tri = len(indices) // 3
    var vol6: Float64 = 0.0
    var area2: Float64 = 0.0

    # Collect directed half-edges encoded as (lo, hi, dir=+1/-1)
    var e_lo = List[Int]()
    var e_hi = List[Int]()
    var e_dir = List[Int]()

    for t in range(n_tri):
        var i0 = indices[t * 3 + 0]
        var i1 = indices[t * 3 + 1]
        var i2 = indices[t * 3 + 2]
        var p0 = positions[i0]
        var p1 = positions[i1]
        var p2 = positions[i2]
        vol6 += p0.dot(p1.cross(p2))
        area2 += (p1 - p0).cross(p2 - p0).length()

        var a0 = Array[Int, 3](fill=0)
        var b0 = Array[Int, 3](fill=0)
        a0[0] = i0; b0[0] = i1
        a0[1] = i1; b0[1] = i2
        a0[2] = i2; b0[2] = i0
        for k in range(3):
            var u = a0[k]
            var v = b0[k]
            if u < v:
                e_lo.append(u); e_hi.append(v); e_dir.append(1)
            else:
                e_lo.append(v); e_hi.append(u); e_dir.append(-1)

    var m = len(e_lo)
    if m == 0:
        return (0, 0, 0, 0.0, 0.0)

    # Deterministic bottom-up mergesort on (e_lo, e_hi) for O(E log E) exact edge counting
    var ord = List[Int]()
    for i in range(m):
        ord.append(i)
    var tmp = List[Int](length=m, fill=0)
    var width = 1
    while width < m:
        var start = 0
        while start < m:
            var mid = min(start + width, m)
            var end = min(start + 2 * width, m)
            var i = start
            var j = mid
            var k = start
            while i < mid and j < end:
                var ia = ord[i]
                var ib = ord[j]
                if e_lo[ia] < e_lo[ib] or (e_lo[ia] == e_lo[ib] and e_hi[ia] <= e_hi[ib]):
                    tmp[k] = ia; i += 1
                else:
                    tmp[k] = ib; j += 1
                k += 1
            while i < mid:
                tmp[k] = ord[i]; i += 1; k += 1
            while j < end:
                tmp[k] = ord[j]; j += 1; k += 1
            for s in range(start, end):
                ord[s] = tmp[s]
            start += 2 * width
        width *= 2

    var unique_edges = 0
    var open_edges = 0
    var non_manifold = 0
    var idx = 0
    while idx < m:
        var lo = e_lo[ord[idx]]
        var hi = e_hi[ord[idx]]
        var fwd = 0
        var bwd = 0
        while idx < m and e_lo[ord[idx]] == lo and e_hi[ord[idx]] == hi:
            if e_dir[ord[idx]] > 0:
                fwd += 1
            else:
                bwd += 1
            idx += 1
        unique_edges += 1
        var tot = fwd + bwd
        if tot == 1:
            open_edges += 1
        elif tot != 2 or fwd != 1 or bwd != 1:
            non_manifold += 1

    return (unique_edges, open_edges, non_manifold, vol6 / 6.0, 0.5 * area2)


def tessellate_trimmed_brep_watertight(
    solid: TrimmedBRepSolid, chord_tol: Float64 = 0.02
) -> WatertightMeshReport:
    """Watertight trimmed-B-Rep CDT mesher: discretizes every canonical 3D edge ONCE (zero cracks)."""
    var rep = WatertightMeshReport()
    var positions = solid.vertices.copy()
    var normal_accum = List[Vec3d]()
    for _ in range(len(positions)):
        normal_accum.append(Vec3d(0.0, 0.0, 0.0))

    # Step 1: Discretize every unique canonical topological edge ONCE
    var edge_discs = List[_EdgeDisc]()
    for eid in range(len(solid.edges)):
        var e = solid.edges[eid].copy()
        var disc = _EdgeDisc()
        if e.is_degenerate:
            disc.params.append(e.t0)
            disc.vids.append(e.v0)
            edge_discs.append(disc^)
            continue

        var min_segs = 1 if (e.curve_3d.degree == 1 and len(e.curve_3d.ctrl_pts) == 2) else 24
        var ts = _discretize_curve_adaptive(e.curve_3d, e.t0, e.t1, chord_tol, min_segs)
        var n_pts = len(ts)
        for k in range(n_pts):
            disc.params.append(ts[k])
            if k == 0:
                disc.vids.append(e.v0)
            elif k == n_pts - 1:
                disc.vids.append(e.v1)
            else:
                var vid = len(positions)
                positions.append(e.curve_3d.eval_point(ts[k]))
                normal_accum.append(Vec3d(0.0, 0.0, 0.0))
                disc.vids.append(vid)
        edge_discs.append(disc^)

    # Step 2: Triangulate each face's 2D UV domain with exact hole-bridging + interior CDT
    var indices = List[Int]()
    for fi in range(len(solid.faces)):
        var face = solid.faces[fi].copy()
        var uv_verts = List[_UVVert]()
        var constrained_a = List[Int]()
        var constrained_b = List[Int]()

        var outer_idx = _sample_loop_from_edge_discs(
            face.outer_loop, edge_discs, solid.edges, uv_verts, constrained_a, constrained_b
        )
        if len(outer_idx) < 3:
            continue

        var hole_loops = List[List[Int]]()
        for hi in range(len(face.inner_loops)):
            var h_idx = _sample_loop_from_edge_discs(
                face.inner_loops[hi], edge_discs, solid.edges, uv_verts, constrained_a, constrained_b
            )
            if len(h_idx) >= 3:
                hole_loops.append(h_idx^)

        var bridged = _bridge_holes_eberly(outer_idx, hole_loops, uv_verts)
        var tris = _ear_clip_polygon_uv(bridged, uv_verts)

        # Interior Steiner points for curved faces (cylinders, spheres, cones, NURBS)
        var is_curved = face.use_nurbs or (face.analytic_surf.kind != SURFACE_PLANE)
        if is_curved:
            var uvb = _face_uv_bounds(face)
            var u0 = uvb[0].u
            var v0 = uvb[0].v
            var u1 = uvb[1].u
            var v1 = uvb[1].v
            var du = u1 - u0
            var dv = v1 - v0
            var nu_grid: Int
            var nv_grid: Int
            if not face.use_nurbs and face.analytic_surf.kind == SURFACE_SPHERE:
                var step_ang = max(0.08, sqrt(2.0 * max(chord_tol, 1.0e-3) / max(face.analytic_surf.radius, 0.1)))
                nu_grid = max(8, min(18, Int(ceil(du / step_ang))))
                nv_grid = max(10, min(22, Int(ceil(dv / step_ang))))
            elif not face.use_nurbs and face.analytic_surf.kind == SURFACE_CYLINDER:
                # Match horizontal resolution of curved boundary so vertical rulings stay tight
                nu_grid = max(8, min(24, Int(ceil(du / 0.18))))
                nv_grid = max(2, min(6, Int(ceil(dv / 0.75))))
            elif not face.use_nurbs and face.analytic_surf.kind == SURFACE_CONE:
                nu_grid = max(10, min(24, Int(ceil(du / 0.16))))
                nv_grid = max(3, min(8, Int(ceil(dv / 0.5))))
            elif not face.use_nurbs and face.analytic_surf.kind == SURFACE_TORUS:
                var step_u = max(0.12, sqrt(2.0 * max(chord_tol, 1.0e-3) / max(face.analytic_surf.radius, 0.1)))
                var step_v = max(0.14, sqrt(2.0 * max(chord_tol, 1.0e-3) / max(face.analytic_surf.minor_radius, 0.05)))
                nu_grid = max(10, min(20, Int(ceil(du / step_u))))
                nv_grid = max(10, min(20, Int(ceil(dv / step_v))))
            elif face.use_nurbs:
                # Adapt NURBS Steiner density to iso-curve turning & control-net span
                var ns_u = max(12, face.nurbs_surf.num_u * 2)
                var ns_v = max(12, face.nurbs_surf.num_v * 2)
                var vm_iso = 0.5 * (v0 + v1)
                var um_iso = 0.5 * (u0 + u1)
                var ang_u = 0.0
                var len_u = 0.0
                var prev_tu = Vec3d(0.0, 0.0, 0.0)
                var has_prev_tu = False
                for k in range(ns_u):
                    var ua = u0 + du * (Float64(k) / Float64(ns_u))
                    var ub = u0 + du * (Float64(k + 1) / Float64(ns_u))
                    var seg = face.nurbs_surf.eval_point(ub, vm_iso) - face.nurbs_surf.eval_point(ua, vm_iso)
                    var sl = seg.length()
                    if sl > 1.0e-12:
                        len_u += sl
                        var cur_t = seg * (1.0 / sl)
                        if has_prev_tu:
                            var cdot = clamp_f64(prev_tu.dot(cur_t), -1.0, 1.0)
                            ang_u += sqrt(max(0.0, 2.0 * (1.0 - cdot)))
                        prev_tu = cur_t
                        has_prev_tu = True
                var ang_v = 0.0
                var len_v = 0.0
                var prev_tv = Vec3d(0.0, 0.0, 0.0)
                var has_prev_tv = False
                for k in range(ns_v):
                    var va = v0 + dv * (Float64(k) / Float64(ns_v))
                    var vb = v0 + dv * (Float64(k + 1) / Float64(ns_v))
                    var seg = face.nurbs_surf.eval_point(um_iso, vb) - face.nurbs_surf.eval_point(um_iso, va)
                    var sl = seg.length()
                    if sl > 1.0e-12:
                        len_v += sl
                        var cur_t = seg * (1.0 / sl)
                        if has_prev_tv:
                            var cdot = clamp_f64(prev_tv.dot(cur_t), -1.0, 1.0)
                            ang_v += sqrt(max(0.0, 2.0 * (1.0 - cdot)))
                        prev_tv = cur_t
                        has_prev_tv = True
                var tol_n = max(1.0e-3, chord_tol)
                var est_u = 12
                if ang_u > 1.5:
                    var r_u = max(0.05, len_u / ang_u)
                    var dth_u = max(0.11, min(0.17, sqrt(2.0 * tol_n / r_u)))
                    est_u = Int(ceil(ang_u / dth_u))
                var est_v = 8
                if ang_v > 0.5 or face.nurbs_surf.num_v > 6:
                    var r_v = max(0.05, len_v / max(ang_v, 0.25))
                    var dth_v = max(0.12, sqrt(4.0 * tol_n / r_v))
                    est_v = max(Int(ceil(ang_v / dth_v)), face.nurbs_surf.num_v)
                nu_grid = max(12, min(26, est_u))
                nv_grid = max(8, min(44, est_v))
            else:
                nu_grid = 7
                nv_grid = 7

            var min_clear_sq = (0.18 * min(du / Float64(nu_grid + 1), dv / Float64(nv_grid + 1))) ** 2
            var steiner = List[_UVVert]()
            for iu in range(1, nu_grid):
                var u = u0 + du * (Float64(iu) / Float64(nu_grid))
                for iv in range(1, nv_grid):
                    var v = v0 + dv * (Float64(iv) / Float64(nv_grid))
                    var q = Vec2d(u, v)
                    # Verify strictly inside trimmed UV face (all loops)
                    if not face.contains_uv(q, 24):
                        continue
                    # Ensure safe clearance from every constrained boundary/hole segment
                    var too_close = False
                    for ci in range(len(constrained_a)):
                        var pa = uv_verts[constrained_a[ci]].uv
                        var pb = uv_verts[constrained_b[ci]].uv
                        if _seg_dist_sq_2d(q, pa, pb) < min_clear_sq:
                            too_close = True
                            break
                    if too_close:
                        continue
                    var ev = face.eval_d2(u, v)
                    var gvid = len(positions)
                    positions.append(ev.p)
                    normal_accum.append(ev.normal)
                    steiner.append(_UVVert(q, gvid))

            _insert_steiner_points_and_flip(
                tris, uv_verts, steiner, constrained_a, constrained_b
            )
        else:
            var empty_st = List[_UVVert]()
            _insert_steiner_points_and_flip(
                tris, uv_verts, empty_st, constrained_a, constrained_b
            )

        # Lift UV triangles to 3D with exact `eval_d2` normals & outward orientation
        for ti in range(len(tris)):
            if not tris[ti].alive:
                continue
            var va = uv_verts[tris[ti].a]
            var vb = uv_verts[tris[ti].b]
            var vc = uv_verts[tris[ti].c]
            var g0 = va.global_vid
            var g1 = vb.global_vid
            var g2 = vc.global_vid
            if g0 == g1 or g1 == g2 or g2 == g0:
                # Skip zero-area degenerate pole triangle (pairs neighbors seamlessly!)
                continue

            var ev0 = face.eval_d2(va.uv.u, va.uv.v)
            var ev1 = face.eval_d2(vb.uv.u, vb.uv.v)
            var ev2 = face.eval_d2(vc.uv.u, vc.uv.v)
            normal_accum[g0] = normal_accum[g0] + ev0.normal
            normal_accum[g1] = normal_accum[g1] + ev1.normal
            normal_accum[g2] = normal_accum[g2] + ev2.normal

            if face.same_sense:
                indices.append(g0)
                indices.append(g1)
                indices.append(g2)
            else:
                indices.append(g0)
                indices.append(g2)
                indices.append(g1)

    var normals = List[Vec3d]()
    for i in range(len(positions)):
        normals.append(vec3d_normalize(normal_accum[i]))

    var audit = _audit_watertight_edges(indices, positions)
    rep.positions = positions^
    rep.normals = normals^
    rep.indices = indices^
    rep.vertex_count = len(rep.positions)
    rep.triangle_count = len(rep.indices) // 3
    rep.unique_edges = audit[0]
    rep.open_edges = audit[1]
    rep.non_manifold_edges = audit[2]
    rep.is_watertight = (rep.open_edges == 0 and rep.non_manifold_edges == 0 and rep.triangle_count > 0)
    rep.volume = audit[3]
    rep.surface_area = audit[4]
    return rep^


def _dsu_find(mut parent: List[Int], x_in: Int) -> Int:
    var x = x_in
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _dsu_union(mut parent: List[Int], a: Int, b: Int):
    var ra = _dsu_find(parent, a)
    var rb = _dsu_find(parent, b)
    if ra != rb:
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb


def analyze_trimmed_solid_shells(
    solid: TrimmedBRepSolid, chord_tol: Float64 = 0.015
) -> List[SolidShellInfo]:
    """Partition `solid.faces` into edge-sharing connected shells and classify outer vs void cavities.

    Computes exact signed volume per connected component: positive-volume shells are outer lump
    boundaries (`is_void == False`), negative-volume shells are inner void cavities (`is_void == True`).
    """
    var shells = List[SolidShellInfo]()
    var nf = len(solid.faces)
    if nf == 0:
        return shells^

    var parent = List[Int]()
    for fi in range(nf):
        parent.append(fi)

    var ne = len(solid.edges)
    var edge_owner = List[Int](length=ne, fill=-1)
    for fi in range(nf):
        var f = solid.faces[fi].copy()
        for ci in range(len(f.outer_loop.coedges)):
            var eid = f.outer_loop.coedges[ci].edge_id
            if eid >= 0 and eid < ne and not solid.edges[eid].is_degenerate:
                if edge_owner[eid] < 0:
                    edge_owner[eid] = fi
                else:
                    _dsu_union(parent, edge_owner[eid], fi)
        for hi in range(len(f.inner_loops)):
            for ci in range(len(f.inner_loops[hi].coedges)):
                var eid = f.inner_loops[hi].coedges[ci].edge_id
                if eid >= 0 and eid < ne and not solid.edges[eid].is_degenerate:
                    if edge_owner[eid] < 0:
                        edge_owner[eid] = fi
                    else:
                        _dsu_union(parent, edge_owner[eid], fi)

    # Group faces deterministically by canonical root order
    var root_to_comp = List[Int](length=nf, fill=-1)
    var comp_faces = List[List[Int]]()
    for fi in range(nf):
        var r = _dsu_find(parent, fi)
        if root_to_comp[r] < 0:
            root_to_comp[r] = len(comp_faces)
            comp_faces.append(List[Int]())
        comp_faces[root_to_comp[r]].append(fi)

    for ci in range(len(comp_faces)):
        var f_list = comp_faces[ci].copy()
        var sub = TrimmedBRepSolid()
        sub.vertices = solid.vertices.copy()
        sub.edges = solid.edges.copy()
        for k in range(len(f_list)):
            sub.faces.append(solid.faces[f_list[k]].copy())
        var m_sub = tessellate_trimmed_brep_watertight(sub, chord_tol)
        var svol = m_sub.volume
        var is_void = svol < 0.0
        shells.append(SolidShellInfo(ci, is_void, f_list, svol))

    return shells^


# ============================================================================
# 5. Stage 2 & 3 Helpers: SSI Trimming, Paving, `CommonBlock` Welding & UV Arrangement
# ============================================================================


@fieldwise_init
struct _EdgePave(Copyable, ImplicitlyCopyable, Movable):
    var edge_id: Int
    var t: Float64
    var vid: Int


struct _FaceSSIEdge(Copyable, Movable):
    """Trimmed SSI curve segment attached to a specific face's UV domain."""
    var edge_id: Int
    var v0: Int
    var v1: Int
    var curve_3d: NurbsCurve3D
    var pcurve: PCurve2D

    def __init__(
        out self,
        edge_id: Int,
        v0: Int,
        v1: Int,
        curve_3d: NurbsCurve3D,
        pcurve: PCurve2D,
    ):
        self.edge_id = edge_id
        self.v0 = v0
        self.v1 = v1
        self.curve_3d = curve_3d.copy()
        self.pcurve = pcurve.copy()

    def __init__(out self, *, copy: Self):
        self.edge_id = copy.edge_id
        self.v0 = copy.v0
        self.v1 = copy.v1
        self.curve_3d = copy.curve_3d.copy()
        self.pcurve = copy.pcurve.copy()


def _seg_intersect_2d(
    a0: Vec2d, a1: Vec2d, b0: Vec2d, b1: Vec2d
) -> Tuple[Bool, Float64, Float64]:
    """2D segment intersection returning `(hit, t_a, t_b)` with `t_a, t_b in [0, 1]`."""
    var d1 = a1 - a0
    var d2 = b1 - b0
    var denom = d1.cross(d2)
    var scale = sqrt(d1.length_sq() * d2.length_sq())
    if abs(denom) <= max(1.0e-15, 1.0e-9 * scale):
        return (False, 0.0, 0.0)
    var diff = b0 - a0
    var ta = diff.cross(d2) / denom
    var tb = diff.cross(d1) / denom
    if ta >= -1.0e-9 and ta <= 1.0 + 1.0e-9 and tb >= -1.0e-9 and tb <= 1.0 + 1.0e-9:
        return (True, clamp_f64(ta, 0.0, 1.0), clamp_f64(tb, 0.0, 1.0))
    return (False, 0.0, 0.0)


def _sort_unique_f64(mut vals: List[Float64], tol: Float64 = 1.0e-6):
    var n = len(vals)
    for i in range(1, n):
        var key = vals[i]
        var j = i - 1
        while j >= 0 and vals[j] > key:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = key
    var out_list = List[Float64]()
    for i in range(n):
        if len(out_list) == 0 or abs(vals[i] - out_list[len(out_list) - 1]) > tol:
            out_list.append(vals[i])
    vals = out_list^


def _face_uv_contains_tol(face: TrimmedFace, uv: Vec2d, u_lo: Float64, u_hi: Float64, v_lo: Float64, v_hi: Float64) -> Bool:
    var pad = 1.0e-4
    if uv.u < u_lo - pad or uv.u > u_hi + pad or uv.v < v_lo - pad or uv.v > v_hi + pad:
        return False
    if face.contains_uv(uv, 24):
        return True
    # Check small neighborhood in case point sits right on a boundary
    var eps = 1.0e-5
    if face.contains_uv(Vec2d(uv.u + eps, uv.v), 16):
        return True
    if face.contains_uv(Vec2d(uv.u - eps, uv.v), 16):
        return True
    if face.contains_uv(Vec2d(uv.u, uv.v + eps), 16):
        return True
    if face.contains_uv(Vec2d(uv.u, uv.v - eps), 16):
        return True
    return False


def _ssi_eval_point(ssi: SSICurve3D, t_in: Float64) -> Vec3d:
    var t = t_in
    if ssi.is_closed:
        var period = ssi.t_max - ssi.t_min
        if period > 1.0e-12:
            while t < ssi.t_min:
                t += period
            while t > ssi.t_max:
                t -= period
    if len(ssi.curve_3d.ctrl_pts) > 0 and ssi.kind == 5:
        var dom = ssi.curve_3d.domain()
        return ssi.curve_3d.eval_point(clamp_f64(t, dom.u, dom.v))
    return ssi.eval_point(t)


def _refine_ssi_coedge_crossing(
    ssi: SSICurve3D,
    t_init: Float64,
    t_lo: Float64,
    t_hi: Float64,
    s_init: Float64,
    ce: CoEdge,
    face: TrimmedFace,
    u_lo: Float64,
    u_hi: Float64,
    is_periodic_u: Bool,
    v_lo: Float64 = -1.0e30,
    v_hi: Float64 = 1.0e30,
    is_periodic_v: Bool = False,
) -> Float64:
    """2x2 Newton-Raphson refinement of `project_face(ssi(t)) == ce.pcurve(s)` to `1e-12`."""
    var t = clamp_f64(t_init, t_lo, t_hi)
    var s = clamp_f64(s_init, ce.t0, ce.t1)
    var h_t = 1.0e-7 * max(1.0, t_hi - t_lo)
    var best_t = t
    var best_err = 1.0e300

    for _ in range(14):
        var q_ev = ce.pcurve.eval_d2(s)
        var q = q_ev.p
        var p = _project_point_on_face(face, _ssi_eval_point(ssi, t), u_lo, u_hi, v_lo, v_hi)
        if is_periodic_u:
            while p.u - q.u > GEOM_PI:
                p.u -= GEOM_TAU
            while p.u - q.u < -GEOM_PI:
                p.u += GEOM_TAU
        if is_periodic_v:
            while p.v - q.v > GEOM_PI:
                p.v -= GEOM_TAU
            while p.v - q.v < -GEOM_PI:
                p.v += GEOM_TAU
        var r = p - q
        var err = r.length()
        if err < best_err:
            best_err = err
            best_t = t
        if err <= 1.0e-12:
            return t

        var tp = min(t_hi, t + h_t)
        var tm = max(t_lo, t - h_t)
        var dt_span = tp - tm
        if dt_span <= 1.0e-15:
            break
        var pp = _project_point_on_face(face, _ssi_eval_point(ssi, tp), u_lo, u_hi, v_lo, v_hi)
        var pm = _project_point_on_face(face, _ssi_eval_point(ssi, tm), u_lo, u_hi, v_lo, v_hi)
        if is_periodic_u:
            while pp.u - p.u > GEOM_PI:
                pp.u -= GEOM_TAU
            while pp.u - p.u < -GEOM_PI:
                pp.u += GEOM_TAU
            while pm.u - p.u > GEOM_PI:
                pm.u -= GEOM_TAU
            while pm.u - p.u < -GEOM_PI:
                pm.u += GEOM_TAU
        if is_periodic_v:
            while pp.v - p.v > GEOM_PI:
                pp.v -= GEOM_TAU
            while pp.v - p.v < -GEOM_PI:
                pp.v += GEOM_TAU
            while pm.v - p.v > GEOM_PI:
                pm.v -= GEOM_TAU
            while pm.v - p.v < -GEOM_PI:
                pm.v += GEOM_TAU
        var dp = (pp - pm) * (1.0 / dt_span)
        var dq = q_ev.d1

        var a11 = dp.u
        var a12 = -dq.u
        var a21 = dp.v
        var a22 = -dq.v
        var det = a11 * a22 - a12 * a21
        if abs(det) <= 1.0e-18:
            break
        var dt = (-r.u * a22 + r.v * a12) / det
        var ds = (a11 * (-r.v) - a21 * (-r.u)) / det
        var t_next = clamp_f64(t + dt, t_lo, t_hi)
        var s_next = clamp_f64(s + ds, ce.t0, ce.t1)
        if abs(t_next - t) + abs(s_next - s) <= 1.0e-13:
            t = t_next
            s = s_next
            break
        t = t_next
        s = s_next

    var q_fin = ce.pcurve.eval(s)
    var p_fin = _project_point_on_face(face, _ssi_eval_point(ssi, t), u_lo, u_hi, v_lo, v_hi)
    if is_periodic_u:
        while p_fin.u - q_fin.u > GEOM_PI:
            p_fin.u -= GEOM_TAU
        while p_fin.u - q_fin.u < -GEOM_PI:
            p_fin.u += GEOM_TAU
    if is_periodic_v:
        while p_fin.v - q_fin.v > GEOM_PI:
            p_fin.v -= GEOM_TAU
        while p_fin.v - q_fin.v < -GEOM_PI:
            p_fin.v += GEOM_TAU
    if (p_fin - q_fin).length() < best_err:
        best_t = t
    return best_t


def _find_boundary_crossings_on_face(
    ssi: SSICurve3D,
    t_lo: Float64,
    t_hi: Float64,
    face: TrimmedFace,
    u_lo: Float64,
    u_hi: Float64,
    v_lo: Float64,
    v_hi: Float64,
    mut breaks: List[Float64],
):
    """Find all parameter values `t in [t_lo, t_hi]` where `ssi(t)` crosses `face`'s UV outer or inner boundaries."""
    var all_coedges = List[CoEdge]()
    var ce_is_outer = List[Bool]()
    for ci in range(len(face.outer_loop.coedges)):
        all_coedges.append(face.outer_loop.coedges[ci].copy())
        ce_is_outer.append(True)
    for hi in range(len(face.inner_loops)):
        for ci in range(len(face.inner_loops[hi].coedges)):
            all_coedges.append(face.inner_loops[hi].coedges[ci].copy())
            ce_is_outer.append(False)
    if len(all_coedges) == 0:
        return

    # Pre-sample each coedge with exact parameter values for segment broad-phase + Newton refinement
    var segs_per_ce = 24
    var ce_pts = List[List[Vec2d]]()
    var ce_svals = List[List[Float64]]()
    for ci in range(len(all_coedges)):
        var ce = all_coedges[ci].copy()
        var pts = List[Vec2d]()
        var svals = List[Float64]()
        for k in range(segs_per_ce + 1):
            var s = ce.t0 + (ce.t1 - ce.t0) * (Float64(k) / Float64(segs_per_ce))
            pts.append(ce.pcurve.eval(s))
            svals.append(s)
        ce_pts.append(pts^)
        ce_svals.append(svals^)

    var n_s = 128
    var is_periodic_u = (not face.use_nurbs) and (
        face.analytic_surf.kind == SURFACE_CYLINDER
        or face.analytic_surf.kind == SURFACE_SPHERE
        or face.analytic_surf.kind == SURFACE_CONE
        or face.analytic_surf.kind == SURFACE_TORUS
    )
    var is_periodic_v = (not face.use_nurbs) and (
        face.analytic_surf.kind == SURFACE_TORUS
    )

    var prev_t = t_lo
    var prev_uv = _project_point_on_face(face, _ssi_eval_point(ssi, prev_t), u_lo, u_hi, v_lo, v_hi)
    if is_periodic_u:
        var u_init = Array[Float64, 6](fill=0.0)
        u_init[0] = u_lo; u_init[1] = u_hi
        u_init[2] = u_lo - GEOM_TAU; u_init[3] = u_hi - GEOM_TAU
        u_init[4] = u_lo + GEOM_TAU; u_init[5] = u_hi + GEOM_TAU
        for uk in range(6):
            if abs(prev_uv.u - u_init[uk]) <= 1.0e-7:
                breaks.append(t_lo)
                break
    if is_periodic_v:
        var v_init = Array[Float64, 6](fill=0.0)
        v_init[0] = v_lo; v_init[1] = v_hi
        v_init[2] = v_lo - GEOM_TAU; v_init[3] = v_hi - GEOM_TAU
        v_init[4] = v_lo + GEOM_TAU; v_init[5] = v_hi + GEOM_TAU
        for vk in range(6):
            if abs(prev_uv.v - v_init[vk]) <= 1.0e-7:
                breaks.append(t_lo)
                break

    for s in range(1, n_s + 1):
        var cur_t = t_lo + (t_hi - t_lo) * (Float64(s) / Float64(n_s))
        var cur_uv = _project_point_on_face(face, _ssi_eval_point(ssi, cur_t), u_lo, u_hi, v_lo, v_hi)

        # Unwrap cur_uv relative to prev_uv so crossing u_lo/u_hi (or v_lo/v_hi for Torus) is continuous
        var cur_uv_cont = cur_uv
        if is_periodic_u:
            while cur_uv_cont.u - prev_uv.u > GEOM_PI:
                cur_uv_cont.u -= GEOM_TAU
            while cur_uv_cont.u - prev_uv.u < -GEOM_PI:
                cur_uv_cont.u += GEOM_TAU
        if is_periodic_v:
            while cur_uv_cont.v - prev_uv.v > GEOM_PI:
                cur_uv_cont.v -= GEOM_TAU
            while cur_uv_cont.v - prev_uv.v < -GEOM_PI:
                cur_uv_cont.v += GEOM_TAU

        # 1. Exact iso-u boundary crossings on periodic faces (cylinder/sphere/cone/torus seams!)
        if is_periodic_u:
            var u_targets = Array[Float64, 6](fill=0.0)
            u_targets[0] = u_lo; u_targets[1] = u_hi
            u_targets[2] = u_lo - GEOM_TAU; u_targets[3] = u_hi - GEOM_TAU
            u_targets[4] = u_lo + GEOM_TAU; u_targets[5] = u_hi + GEOM_TAU
            for uk in range(6):
                var ut = u_targets[uk]
                var d0 = prev_uv.u - ut
                var d1 = cur_uv_cont.u - ut
                if (d0 <= 0.0 and d1 >= 0.0) or (d0 >= 0.0 and d1 <= 0.0):
                    if abs(d1 - d0) > 1.0e-12:
                        # Refine by bisection to 1e-12
                        var la = prev_t
                        var lb = cur_t
                        var fa = d0
                        for _ in range(36):
                            var lm = 0.5 * (la + lb)
                            var uvm = _project_point_on_face(face, _ssi_eval_point(ssi, lm), u_lo, u_hi, v_lo, v_hi)
                            while uvm.u - prev_uv.u > GEOM_PI:
                                uvm.u -= GEOM_TAU
                            while uvm.u - prev_uv.u < -GEOM_PI:
                                uvm.u += GEOM_TAU
                            var fm = uvm.u - ut
                            if (fa <= 0.0 and fm <= 0.0) or (fa >= 0.0 and fm >= 0.0):
                                la = lm; fa = fm
                            else:
                                lb = lm
                        breaks.append(0.5 * (la + lb))

        # 1b. Exact iso-v boundary crossings on periodic torus faces
        if is_periodic_v:
            var v_targets = Array[Float64, 6](fill=0.0)
            v_targets[0] = v_lo; v_targets[1] = v_hi
            v_targets[2] = v_lo - GEOM_TAU; v_targets[3] = v_hi - GEOM_TAU
            v_targets[4] = v_lo + GEOM_TAU; v_targets[5] = v_hi + GEOM_TAU
            for vk in range(6):
                var vt = v_targets[vk]
                var d0 = prev_uv.v - vt
                var d1 = cur_uv_cont.v - vt
                if (d0 <= 0.0 and d1 >= 0.0) or (d0 >= 0.0 and d1 <= 0.0):
                    if abs(d1 - d0) > 1.0e-12:
                        var la = prev_t
                        var lb = cur_t
                        var fa = d0
                        for _ in range(36):
                            var lm = 0.5 * (la + lb)
                            var uvm = _project_point_on_face(face, _ssi_eval_point(ssi, lm), u_lo, u_hi, v_lo, v_hi)
                            while uvm.v - prev_uv.v > GEOM_PI:
                                uvm.v -= GEOM_TAU
                            while uvm.v - prev_uv.v < -GEOM_PI:
                                uvm.v += GEOM_TAU
                            var fm = uvm.v - vt
                            if (fa <= 0.0 and fm <= 0.0) or (fa >= 0.0 and fm >= 0.0):
                                la = lm; fa = fm
                            else:
                                lb = lm
                        breaks.append(0.5 * (la + lb))

        # 2. Exact coedge-vs-SSI UV crossings (outer loop + all existing inner hole loops)
        for ci in range(len(all_coedges)):
            for k in range(segs_per_ce):
                var pa = ce_pts[ci][k]
                var pb = ce_pts[ci][k + 1]
                if is_periodic_u and ce_is_outer[ci] and abs(pa.u - pb.u) <= 1.0e-9 and (
                    abs(pa.u - u_lo) <= 1.0e-6 or abs(pa.u - u_hi) <= 1.0e-6
                ):
                    # Exact iso-u seam crossing already refined to 1e-12 in step 1
                    continue
                if is_periodic_v and ce_is_outer[ci] and abs(pa.v - pb.v) <= 1.0e-9 and (
                    abs(pa.v - v_lo) <= 1.0e-6 or abs(pa.v - v_hi) <= 1.0e-6
                ):
                    continue
                var hit = _seg_intersect_2d(prev_uv, cur_uv_cont, pa, pb)
                if hit[0]:
                    var t_est = prev_t + (cur_t - prev_t) * hit[1]
                    var s_est = ce_svals[ci][k] + (ce_svals[ci][k + 1] - ce_svals[ci][k]) * hit[2]
                    var t_cross = _refine_ssi_coedge_crossing(
                        ssi, t_est, t_lo, t_hi, s_est, all_coedges[ci], face, u_lo, u_hi, is_periodic_u, v_lo, v_hi, is_periodic_v
                    )
                    breaks.append(t_cross)

        prev_t = cur_t
        prev_uv = cur_uv


def _trim_ssi_curve_to_face_pair(
    ssi: SSICurve3D,
    fa: TrimmedFace,
    fb: TrimmedFace,
    bba: FaceAABB,
    bbb: FaceAABB,
) -> List[Tuple[NurbsCurve3D, PCurve2D, PCurve2D]]:
    """Trim an `SSICurve3D` to active segments inside BOTH `fa` and `fb`, with dual `PCurve2D`s."""
    var out_segs = List[Tuple[NurbsCurve3D, PCurve2D, PCurve2D]]()
    var uvba = _face_uv_bounds(fa)
    var uvbb = _face_uv_bounds(fb)
    var ua0 = uvba[0].u; var va0 = uvba[0].v; var ua1 = uvba[1].u; var va1 = uvba[1].v
    var ub0 = uvbb[0].u; var vb0 = uvbb[0].v; var ub1 = uvbb[1].u; var vb1 = uvbb[1].v

    var t_lo = ssi.t_min
    var t_hi = ssi.t_max
    if ssi.kind == SSI_CURVE_LINE or ssi.kind == SSI_CURVE_PARABOLA or ssi.kind == SSI_CURVE_HYPERBOLA:
        # Clamp unbounded curve to overlap AABB of fa and fb
        var omin = Vec3d(
            max(bba.min_pt.x, bbb.min_pt.x) - 0.1,
            max(bba.min_pt.y, bbb.min_pt.y) - 0.1,
            max(bba.min_pt.z, bbb.min_pt.z) - 0.1,
        )
        var omax = Vec3d(
            min(bba.max_pt.x, bbb.max_pt.x) + 0.1,
            min(bba.max_pt.y, bbb.max_pt.y) + 0.1,
            min(bba.max_pt.z, bbb.max_pt.z) + 0.1,
        )
        var o = ssi.frame.origin
        var axis_proj = ssi.frame.x_dir if ssi.kind == SSI_CURVE_LINE else ssi.frame.y_dir
        var p_lo = 1.0e300
        var p_hi = -1.0e300
        for cx in range(2):
            for cy in range(2):
                for cz in range(2):
                    var corner = Vec3d(
                        omin.x if cx == 0 else omax.x,
                        omin.y if cy == 0 else omax.y,
                        omin.z if cz == 0 else omax.z,
                    )
                    var tp = (corner - o).dot(axis_proj)
                    p_lo = min(p_lo, tp)
                    p_hi = max(p_hi, tp)
        if ssi.kind == SSI_CURVE_LINE:
            t_lo = p_lo
            t_hi = p_hi
            if t_hi <= t_lo + 1.0e-9:
                return out_segs^
        elif ssi.kind == SSI_CURVE_PARABOLA:
            t_lo = p_lo - 0.1
            t_hi = p_hi + 0.1
        else:
            var sb = max(abs(ssi.param_b), 1.0e-6)
            var y0 = p_lo / sb
            var y1 = p_hi / sb
            t_lo = log(y0 + sqrt(y0 * y0 + 1.0)) - 0.25
            t_hi = log(y1 + sqrt(y1 * y1 + 1.0)) + 0.25

    var breaks = List[Float64]()
    if not ssi.is_closed:
        breaks.append(t_lo)
        breaks.append(t_hi)
    _find_boundary_crossings_on_face(ssi, t_lo, t_hi, fa, ua0, ua1, va0, va1, breaks)
    _find_boundary_crossings_on_face(ssi, t_lo, t_hi, fb, ub0, ub1, vb0, vb1, breaks)
    _sort_unique_f64(breaks, 1.0e-5)

    var period = t_hi - t_lo
    if ssi.is_closed and len(breaks) >= 2 and (breaks[0] + period - breaks[len(breaks) - 1]) <= 1.0e-5:
        _ = breaks.pop()

    var intervals_a = List[Float64]()
    var intervals_b = List[Float64]()

    if ssi.is_closed:
        if len(breaks) == 0:
            # Closed loop completely inside both faces: split into 2 halves for clean planar graph!
            var tm = 0.5 * (t_lo + t_hi)
            intervals_a.append(t_lo); intervals_b.append(tm)
            intervals_a.append(tm); intervals_b.append(t_hi)
        elif len(breaks) == 1:
            var b0 = breaks[0]
            intervals_a.append(b0); intervals_b.append(b0 + 0.5 * period)
            intervals_a.append(b0 + 0.5 * period); intervals_b.append(b0 + period)
        else:
            for i in range(len(breaks) - 1):
                intervals_a.append(breaks[i])
                intervals_b.append(breaks[i + 1])
            intervals_a.append(breaks[len(breaks) - 1])
            intervals_b.append(breaks[0] + period)
    else:
        for i in range(len(breaks) - 1):
            intervals_a.append(breaks[i])
            intervals_b.append(breaks[i + 1])

    for k in range(len(intervals_a)):
        var ta = intervals_a[k]
        var tb = intervals_b[k]
        if tb - ta <= 1.0e-6:
            continue
        var tm = 0.5 * (ta + tb)
        var pm = _ssi_eval_point(ssi, tm)
        var uva = _project_point_on_face(fa, pm, ua0, ua1, va0, va1)
        var uvb = _project_point_on_face(fb, pm, ub0, ub1, vb0, vb1)
        if not (_face_uv_contains_tol(fa, uva, ua0, ua1, va0, va1) and _face_uv_contains_tol(fb, uvb, ub0, ub1, vb0, vb1)):
            continue
        # Ensure non-degenerate 3D length
        var p0 = _ssi_eval_point(ssi, ta)
        var p1 = _ssi_eval_point(ssi, tb)
        if vec3d_dist(p0, p1) <= 1.0e-7 and vec3d_dist(p0, pm) <= 1.0e-7:
            continue

        # Fit exact same-parameter [0, 1] curve_3d + pcurve_a + pcurve_b
        var c3: NurbsCurve3D
        var fit_samples = 33 if ssi.kind == 5 else 25
        if ssi.kind == SSI_CURVE_LINE:
            c3 = NurbsCurve3D.make_line(p0, p1)
        else:
            var pts3 = List[Vec3d]()
            var prms = List[Float64]()
            for i in range(fit_samples):
                var s = Float64(i) / Float64(fit_samples - 1)
                var t_eval = ta + (tb - ta) * s
                pts3.append(_ssi_eval_point(ssi, t_eval))
                prms.append(s)
            c3 = _fit_nurbs_curve_3d(pts3, prms)

        var pca = _fit_pcurve_for_curve_3d(fa, c3, ua0, ua1, fit_samples, va0, va1)
        var pcb = _fit_pcurve_for_curve_3d(fb, c3, ub0, ub1, fit_samples, vb0, vb1)
        out_segs.append((c3^, pca^, pcb^))

    return out_segs^


def _collect_edge_pave(
    edge: TopoCurveEdge,
    p: Vec3d,
    vid: Int,
    mut paves: List[_EdgePave],
):
    if edge.is_degenerate:
        return
    var proj = edge.curve_3d.project_point(p)
    if proj.dist <= 2.0e-4:
        var span = edge.t1 - edge.t0
        if proj.u > edge.t0 + 1.0e-5 * span and proj.u < edge.t1 - 1.0e-5 * span:
            paves.append(_EdgePave(edge.edge_id, proj.u, vid))


def _apply_edge_paves_to_solid(
    mut solid: TrimmedBRepSolid, paves: List[_EdgePave]
):
    """Split every paved edge in `solid` and update ALL incident faces (zero T-junctions)."""
    var n_orig_edges = len(solid.edges)
    # Map orig_edge -> list of new split edge_ids and parameter intervals
    var split_ids = List[List[Int]]()
    var split_ta = List[List[Float64]]()
    var split_tb = List[List[Float64]]()

    for eid in range(n_orig_edges):
        var ts = List[Float64]()
        var vids = List[Int]()
        var e = solid.edges[eid].copy()
        for pi in range(len(paves)):
            if paves[pi].edge_id == eid:
                ts.append(paves[pi].t)
                vids.append(paves[pi].vid)

        if len(ts) == 0:
            split_ids.append(List[Int]())
            split_ta.append(List[Float64]())
            split_tb.append(List[Float64]())
            continue

        # Sort paves along edge by parameter t
        for i in range(1, len(ts)):
            var kt = ts[i]
            var kv = vids[i]
            var j = i - 1
            while j >= 0 and ts[j] > kt:
                ts[j + 1] = ts[j]
                vids[j + 1] = vids[j]
                j -= 1
            ts[j + 1] = kt
            vids[j + 1] = kv

        # Deduplicate close paves
        var uts = List[Float64]()
        var uvids = List[Int]()
        uts.append(e.t0); uvids.append(e.v0)
        for i in range(len(ts)):
            if ts[i] > uts[len(uts) - 1] + 1.0e-5 and ts[i] < e.t1 - 1.0e-5:
                uts.append(ts[i]); uvids.append(vids[i])
        uts.append(e.t1); uvids.append(e.v1)

        var s_ids = List[Int]()
        var s_ta = List[Float64]()
        var s_tb = List[Float64]()
        for k in range(len(uts) - 1):
            var ta = uts[k]
            var tb = uts[k + 1]
            var sub_c3 = _subcurve_3d(e.curve_3d, ta, tb)
            var new_eid = solid.add_edge(uvids[k], uvids[k + 1], sub_c3, e.is_degenerate)
            s_ids.append(new_eid)
            s_ta.append(ta)
            s_tb.append(tb)
        split_ids.append(s_ids^)
        split_ta.append(s_ta^)
        split_tb.append(s_tb^)

    # Rewrite every face's outer & inner loops with split sub-edges
    for fi in range(len(solid.faces)):
        solid.faces[fi].outer_loop = _rewrite_loop_with_splits(
            solid.faces[fi].outer_loop, solid.edges, split_ids, split_ta, split_tb
        )
        for hi in range(len(solid.faces[fi].inner_loops)):
            solid.faces[fi].inner_loops[hi] = _rewrite_loop_with_splits(
                solid.faces[fi].inner_loops[hi], solid.edges, split_ids, split_ta, split_tb
            )


def _rewrite_loop_with_splits(
    loop: UVLoop,
    edges: List[TopoCurveEdge],
    split_ids: List[List[Int]],
    split_ta: List[List[Float64]],
    split_tb: List[List[Float64]],
) -> UVLoop:
    var out_loop = UVLoop(loop.is_outer)
    for ci in range(len(loop.coedges)):
        var ce = loop.coedges[ci].copy()
        var eid = ce.edge_id
        if eid >= len(split_ids) or len(split_ids[eid]) == 0:
            out_loop.add_coedge(ce)
            continue
        var orig_e = edges[eid].copy()
        var orig_span = orig_e.t1 - orig_e.t0
        var pc_span = ce.t1 - ce.t0
        var ns = len(split_ids[eid])
        for k in range(ns):
            var idx = k if ce.same_sense else (ns - 1 - k)
            var new_eid = split_ids[eid][idx]
            var f0 = (split_ta[eid][idx] - orig_e.t0) / orig_span if abs(orig_span) > 1.0e-15 else 0.0
            var f1 = (split_tb[eid][idx] - orig_e.t0) / orig_span if abs(orig_span) > 1.0e-15 else 1.0
            var pc_sub = _subpcurve_2d(ce.pcurve, ce.t0 + pc_span * f0, ce.t0 + pc_span * f1)
            out_loop.add_coedge(CoEdge(new_eid, edges[new_eid].curve_3d, pc_sub, ce.same_sense))
    return out_loop^


# ============================================================================
# 6. Planar Half-Edge UV Face-Splitting Engine
# ============================================================================


struct _UVHalfEdge(Copyable, Movable):
    var src: Int
    var dst: Int
    var coedge: CoEdge
    var dep_angle: Float64
    var rev_angle: Float64
    var twin: Int
    var visited: Bool

    def __init__(
        out self,
        src: Int,
        dst: Int,
        coedge: CoEdge,
        dep_angle: Float64,
        rev_angle: Float64,
        twin: Int = -1,
    ):
        self.src = src
        self.dst = dst
        self.coedge = coedge.copy()
        self.dep_angle = dep_angle
        self.rev_angle = rev_angle
        self.twin = twin
        self.visited = False

    def __init__(out self, *, copy: Self):
        self.src = copy.src
        self.dst = copy.dst
        self.coedge = copy.coedge.copy()
        self.dep_angle = copy.dep_angle
        self.rev_angle = copy.rev_angle
        self.twin = copy.twin
        self.visited = copy.visited


def _find_or_add_uv_node(
    mut nodes: List[Vec2d], pt: Vec2d, tol: Float64 = 1.0e-4
) -> Int:
    var best = -1
    var best_d2 = tol * tol
    for i in range(len(nodes)):
        var d2 = (nodes[i] - pt).length_sq()
        if d2 <= best_d2:
            best_d2 = d2
            best = i
    if best >= 0:
        return best
    var idx = len(nodes)
    nodes.append(pt)
    return idx


def _coedge_angles(ce: CoEdge) -> Tuple[Float64, Float64]:
    """Return `(departure_angle_at_start, reverse_arrival_angle_at_end)` in UV space.

    Uses a uniform UV arc-length step `ds` so two tangent curves of different curvature
    (e.g. internally tangent circular caps) separate cleanly in CCW half-edge ordering.
    """
    var a = ce.t0 if ce.same_sense else ce.t1
    var b = ce.t1 if ce.same_sense else ce.t0
    var dir_t = 1.0 if b >= a else -1.0
    var span = abs(b - a)
    var p0 = ce.pcurve.eval(a)
    var p1 = ce.pcurve.eval(b)
    var pm = ce.pcurve.eval(0.5 * (a + b))
    var approx_len = (pm - p0).length() + (p1 - pm).length()
    var ds = min(0.01, 0.05 * max(approx_len, 1.0e-6))

    var probe_dt = 1.0e-4 * span
    var sp0 = (ce.pcurve.eval(a + dir_t * probe_dt) - p0).length() / max(probe_dt, 1.0e-15)
    var sp1 = (ce.pcurve.eval(b - dir_t * probe_dt) - p1).length() / max(probe_dt, 1.0e-15)

    var dt0 = clamp_f64(ds / max(sp0, 1.0e-9), 1.0e-5 * span, 0.05 * span)
    var dt1 = clamp_f64(ds / max(sp1, 1.0e-9), 1.0e-5 * span, 0.05 * span)

    var p0_n = ce.pcurve.eval(a + dir_t * dt0)
    var p1_p = ce.pcurve.eval(b - dir_t * dt1)
    var d_dep = p0_n - p0
    var d_rev = p1_p - p1
    if d_dep.length_sq() <= 1.0e-20:
        d_dep = p1 - p0
    if d_rev.length_sq() <= 1.0e-20:
        d_rev = p0 - p1
    return (atan2(d_dep.v, d_dep.u), atan2(d_rev.v, d_rev.u))


def _find_or_add_vertex_3d(
    mut vertices: List[Vec3d], p: Vec3d, tol: Float64 = 5.0e-5
) -> Int:
    var tol2 = tol * tol
    for i in range(len(vertices)):
        if vec3d_dist_sq(vertices[i], p) <= tol2:
            return i
    var idx = len(vertices)
    vertices.append(p)
    return idx


def _refine_pcurve_pcurve_crossing(
    pc_a: PCurve2D,
    pc_b: PCurve2D,
    ta_init: Float64,
    tb_init: Float64,
) -> Tuple[Float64, Float64]:
    """2x2 Newton-Raphson refinement of `pc_a(ta) == pc_b(tb)` to `1e-12`."""
    var ta = clamp_f64(ta_init, pc_a.t0, pc_a.t1)
    var tb = clamp_f64(tb_init, pc_b.t0, pc_b.t1)
    var best_ta = ta
    var best_tb = tb
    var best_err = (pc_a.eval(ta) - pc_b.eval(tb)).length()

    for _ in range(12):
        var ea = pc_a.eval_d2(ta)
        var eb = pc_b.eval_d2(tb)
        var r = ea.p - eb.p
        var err = r.length()
        if err < best_err:
            best_err = err
            best_ta = ta
            best_tb = tb
        if err <= 1.0e-12:
            return (ta, tb)
        var a11 = ea.d1.u
        var a12 = -eb.d1.u
        var a21 = ea.d1.v
        var a22 = -eb.d1.v
        var det = a11 * a22 - a12 * a21
        if abs(det) <= 1.0e-18:
            break
        var dta = (-r.u * a22 + r.v * a12) / det
        var dtb = (a11 * (-r.v) - a21 * (-r.u)) / det
        var ta_n = clamp_f64(ta + dta, pc_a.t0, pc_a.t1)
        var tb_n = clamp_f64(tb + dtb, pc_b.t0, pc_b.t1)
        if abs(ta_n - ta) + abs(tb_n - tb) <= 1.0e-13:
            ta = ta_n
            tb = tb_n
            break
        ta = ta_n
        tb = tb_n

    var fin_err = (pc_a.eval(ta) - pc_b.eval(tb)).length()
    if fin_err < best_err:
        best_ta = ta
        best_tb = tb
    return (best_ta, best_tb)


def _find_or_add_split_edge(
    mut edges_table: List[TopoCurveEdge],
    va: Int,
    vb: Int,
    sub_c3: NurbsCurve3D,
) -> Int:
    """Reuse an already-created split edge with identical endpoints and midpoint, or allocate new."""
    var dom = sub_c3.domain()
    var pm = sub_c3.eval_point(0.5 * (dom.u + dom.v))
    for eid in range(len(edges_table)):
        var e = edges_table[eid].copy()
        if e.is_degenerate:
            continue
        if e.v0 == va and e.v1 == vb:
            var em = e.curve_3d.eval_point(0.5 * (e.t0 + e.t1))
            if vec3d_dist(pm, em) <= 5.0e-4:
                return eid
    var new_eid = len(edges_table)
    edges_table.append(TopoCurveEdge(new_eid, va, vb, sub_c3, False))
    return new_eid


def _collect_ssi_crossing_paves_for_list(
    ssi_lists: List[List[_FaceSSIEdge]],
    mut vertices: List[Vec3d],
    mut edges_table: List[TopoCurveEdge],
    mut ssi_paves: List[_EdgePave],
):
    """Detect all interior SSI-SSI crossings across faces and record canonical edge paves."""
    for fi in range(len(ssi_lists)):
        var active = ssi_lists[fi].copy()
        var m = len(active)
        if m < 2:
            continue
        for i in range(m):
            for j in range(i + 1, m):
                var n_s = 24
                var pc_i = active[i].pcurve.copy()
                var pc_j = active[j].pcurve.copy()
                for si in range(n_s):
                    var ti0 = pc_i.t0 + (pc_i.t1 - pc_i.t0) * (Float64(si) / Float64(n_s))
                    var ti1 = pc_i.t0 + (pc_i.t1 - pc_i.t0) * (Float64(si + 1) / Float64(n_s))
                    var a0 = pc_i.eval(ti0); var a1 = pc_i.eval(ti1)
                    for sj in range(n_s):
                        var tj0 = pc_j.t0 + (pc_j.t1 - pc_j.t0) * (Float64(sj) / Float64(n_s))
                        var tj1 = pc_j.t0 + (pc_j.t1 - pc_j.t0) * (Float64(sj + 1) / Float64(n_s))
                        var b0 = pc_j.eval(tj0); var b1 = pc_j.eval(tj1)
                        var hit = _seg_intersect_2d(a0, a1, b0, b1)
                        if hit[0]:
                            var ti_est = ti0 + (ti1 - ti0) * hit[1]
                            var tj_est = tj0 + (tj1 - tj0) * hit[2]
                            var refined = _refine_pcurve_pcurve_crossing(pc_i, pc_j, ti_est, tj_est)
                            var ti = refined[0]
                            var tj = refined[1]
                            var span_i = pc_i.t1 - pc_i.t0
                            var span_j = pc_j.t1 - pc_j.t0
                            var in_i = ti > pc_i.t0 + 1.0e-4 * span_i and ti < pc_i.t1 - 1.0e-4 * span_i
                            var in_j = tj > pc_j.t0 + 1.0e-4 * span_j and tj < pc_j.t1 - 1.0e-4 * span_j
                            if not in_i and not in_j:
                                continue
                            var ei = edges_table[active[i].edge_id].copy()
                            var ej = edges_table[active[j].edge_id].copy()
                            var frac_i = (ti - pc_i.t0) / span_i if abs(span_i) > 1.0e-15 else 0.0
                            var frac_j = (tj - pc_j.t0) / span_j if abs(span_j) > 1.0e-15 else 0.0
                            var t3_i = ei.t0 + (ei.t1 - ei.t0) * frac_i
                            var t3_j = ej.t0 + (ej.t1 - ej.t0) * frac_j
                            var p_cross = (ei.curve_3d.eval_point(t3_i) + ej.curve_3d.eval_point(t3_j)) * 0.5
                            var v_cross = _find_or_add_vertex_3d(vertices, p_cross, 5.0e-5)
                            if in_i:
                                ssi_paves.append(_EdgePave(active[i].edge_id, t3_i, v_cross))
                            if in_j:
                                ssi_paves.append(_EdgePave(active[j].edge_id, t3_j, v_cross))


def _apply_ssi_paves_to_face_lists(
    mut ssi_lists: List[List[_FaceSSIEdge]],
    edges_table: List[TopoCurveEdge],
    split_ids: List[List[Int]],
    split_ta: List[List[Float64]],
    split_tb: List[List[Float64]],
):
    for fi in range(len(ssi_lists)):
        var old_list = ssi_lists[fi].copy()
        var new_list = List[_FaceSSIEdge]()
        for si in range(len(old_list)):
            var se = old_list[si].copy()
            var eid = se.edge_id
            if eid >= len(split_ids) or len(split_ids[eid]) == 0:
                new_list.append(se^)
                continue
            var orig_e = edges_table[eid].copy()
            var orig_span = orig_e.t1 - orig_e.t0
            var pc_span = se.pcurve.t1 - se.pcurve.t0
            for k in range(len(split_ids[eid])):
                var sub_eid = split_ids[eid][k]
                var sub_e = edges_table[sub_eid].copy()
                var f0 = (split_ta[eid][k] - orig_e.t0) / orig_span if abs(orig_span) > 1.0e-15 else 0.0
                var f1 = (split_tb[eid][k] - orig_e.t0) / orig_span if abs(orig_span) > 1.0e-15 else 1.0
                var sub_pc = _subpcurve_2d(se.pcurve, se.pcurve.t0 + pc_span * f0, se.pcurve.t0 + pc_span * f1)
                new_list.append(_FaceSSIEdge(sub_eid, sub_e.v0, sub_e.v1, sub_e.curve_3d, sub_pc))
        ssi_lists[fi] = new_list^


def _propagate_ssi_crossings(
    mut ssi_on_a: List[List[_FaceSSIEdge]],
    mut ssi_on_b: List[List[_FaceSSIEdge]],
    mut vertices: List[Vec3d],
    mut edges_table: List[TopoCurveEdge],
):
    """Split any SSI edges that cross strictly inside a face and propagate canonical splits to BOTH solids."""
    var ssi_paves = List[_EdgePave]()
    _collect_ssi_crossing_paves_for_list(ssi_on_a, vertices, edges_table, ssi_paves)
    _collect_ssi_crossing_paves_for_list(ssi_on_b, vertices, edges_table, ssi_paves)
    if len(ssi_paves) == 0:
        return

    var n_orig_edges = len(edges_table)
    var split_ids = List[List[Int]]()
    var split_ta = List[List[Float64]]()
    var split_tb = List[List[Float64]]()
    for eid in range(n_orig_edges):
        var ts = List[Float64]()
        var vids = List[Int]()
        var e = edges_table[eid].copy()
        for pi in range(len(ssi_paves)):
            if ssi_paves[pi].edge_id == eid:
                ts.append(ssi_paves[pi].t)
                vids.append(ssi_paves[pi].vid)
        if len(ts) == 0:
            split_ids.append(List[Int]())
            split_ta.append(List[Float64]())
            split_tb.append(List[Float64]())
            continue
        for i in range(1, len(ts)):
            var kt = ts[i]; var kv = vids[i]
            var j = i - 1
            while j >= 0 and ts[j] > kt:
                ts[j + 1] = ts[j]; vids[j + 1] = vids[j]; j -= 1
            ts[j + 1] = kt; vids[j + 1] = kv
        var uts = List[Float64]()
        var uvids = List[Int]()
        uts.append(e.t0); uvids.append(e.v0)
        for i in range(len(ts)):
            if ts[i] > uts[len(uts) - 1] + 1.0e-5 and ts[i] < e.t1 - 1.0e-5:
                uts.append(ts[i]); uvids.append(vids[i])
        uts.append(e.t1); uvids.append(e.v1)
        var s_ids = List[Int]()
        var s_ta = List[Float64]()
        var s_tb = List[Float64]()
        for k in range(len(uts) - 1):
            var ta = uts[k]; var tb = uts[k + 1]
            if uvids[k] == uvids[k + 1]:
                continue
            var sub_c3 = _subcurve_3d(e.curve_3d, ta, tb)
            var new_eid = _find_or_add_split_edge(edges_table, uvids[k], uvids[k + 1], sub_c3)
            s_ids.append(new_eid)
            s_ta.append(ta)
            s_tb.append(tb)
        split_ids.append(s_ids^)
        split_ta.append(s_ta^)
        split_tb.append(s_tb^)

    _apply_ssi_paves_to_face_lists(ssi_on_a, edges_table, split_ids, split_ta, split_tb)
    _apply_ssi_paves_to_face_lists(ssi_on_b, edges_table, split_ids, split_ta, split_tb)


def _split_face_by_ssi_edges(
    face: TrimmedFace,
    ssi_edges: List[_FaceSSIEdge],
    mut vertices_table: List[Vec3d],
    mut edges_table: List[TopoCurveEdge],
) -> List[TrimmedFace]:
    """Split `face`'s UV domain along interior `ssi_edges` via planar half-edge arrangement."""
    var result = List[TrimmedFace]()
    if len(ssi_edges) == 0:
        result.append(face.copy())
        return result^

    # First check if any pair of SSI edges cross each other strictly inside the face; if so,
    # refine crossings to 1e-12, create exact new crossing vertices, and split cleanly!
    var active_ssi = ssi_edges.copy()
    var n_orig_ssi = len(active_ssi)
    var ssi_breaks = List[List[Float64]]()
    for _ in range(n_orig_ssi):
        ssi_breaks.append(List[Float64]())
    for i in range(n_orig_ssi):
        for j in range(i + 1, n_orig_ssi):
            var n_s = 24
            var pc_i = active_ssi[i].pcurve.copy()
            var pc_j = active_ssi[j].pcurve.copy()
            for si in range(n_s):
                var ti0 = pc_i.t0 + (pc_i.t1 - pc_i.t0) * (Float64(si) / Float64(n_s))
                var ti1 = pc_i.t0 + (pc_i.t1 - pc_i.t0) * (Float64(si + 1) / Float64(n_s))
                var a0 = pc_i.eval(ti0); var a1 = pc_i.eval(ti1)
                for sj in range(n_s):
                    var tj0 = pc_j.t0 + (pc_j.t1 - pc_j.t0) * (Float64(sj) / Float64(n_s))
                    var tj1 = pc_j.t0 + (pc_j.t1 - pc_j.t0) * (Float64(sj + 1) / Float64(n_s))
                    var b0 = pc_j.eval(tj0); var b1 = pc_j.eval(tj1)
                    var hit = _seg_intersect_2d(a0, a1, b0, b1)
                    if hit[0]:
                        var ti_est = ti0 + (ti1 - ti0) * hit[1]
                        var tj_est = tj0 + (tj1 - tj0) * hit[2]
                        var refined = _refine_pcurve_pcurve_crossing(pc_i, pc_j, ti_est, tj_est)
                        var ti = refined[0]
                        var tj = refined[1]
                        if ti > pc_i.t0 + 1.0e-4 and ti < pc_i.t1 - 1.0e-4:
                            ssi_breaks[i].append(ti)
                        if tj > pc_j.t0 + 1.0e-4 and tj < pc_j.t1 - 1.0e-4:
                            ssi_breaks[j].append(tj)

    var final_ssi = List[_FaceSSIEdge]()
    for i in range(n_orig_ssi):
        if len(ssi_breaks[i]) == 0:
            final_ssi.append(active_ssi[i].copy())
        else:
            var br = ssi_breaks[i].copy()
            var pc_t0 = active_ssi[i].pcurve.t0
            var pc_t1 = active_ssi[i].pcurve.t1
            br.append(pc_t0)
            br.append(pc_t1)
            _sort_unique_f64(br, 1.0e-4)
            var e0 = active_ssi[i].copy()
            var c3_dom = e0.curve_3d.domain()
            var pc_span = pc_t1 - pc_t0
            var c3_span = c3_dom.v - c3_dom.u

            # Allocate exact crossing vertices at every interior break parameter
            var br_vids = List[Int]()
            var br_t3 = List[Float64]()
            var nb = len(br)
            for k in range(nb):
                var frac = (br[k] - pc_t0) / pc_span if abs(pc_span) > 1.0e-15 else 0.0
                var t3 = c3_dom.u + c3_span * frac
                br_t3.append(t3)
                if k == 0:
                    br_vids.append(e0.v0)
                elif k == nb - 1:
                    br_vids.append(e0.v1)
                else:
                    var p_cross = e0.curve_3d.eval_point(t3)
                    br_vids.append(_find_or_add_vertex_3d(vertices_table, p_cross, 5.0e-5))

            for k in range(nb - 1):
                var va = br_vids[k]
                var vb = br_vids[k + 1]
                if va == vb:
                    continue
                var sub_c3 = _subcurve_3d(e0.curve_3d, br_t3[k], br_t3[k + 1])
                var sub_pc = _subpcurve_2d(e0.pcurve, br[k], br[k + 1])
                var new_eid = _find_or_add_split_edge(edges_table, va, vb, sub_c3)
                final_ssi.append(_FaceSSIEdge(new_eid, va, vb, sub_c3, sub_pc))

    # Build 2D UV planar half-edge graph
    var nodes = List[Vec2d]()
    var hes = List[_UVHalfEdge]()

    # 1. Outer loop boundary coedges (1 directed half-edge each, interior on LEFT)
    for ci in range(len(face.outer_loop.coedges)):
        var ce = face.outer_loop.coedges[ci].copy()
        var ta = ce.t0 if ce.same_sense else ce.t1
        var tb = ce.t1 if ce.same_sense else ce.t0
        var src = _find_or_add_uv_node(nodes, ce.pcurve.eval(ta))
        var dst = _find_or_add_uv_node(nodes, ce.pcurve.eval(tb))
        if src == dst:
            continue
        var angs = _coedge_angles(ce)
        hes.append(_UVHalfEdge(src, dst, ce, angs[0], angs[1], -1))

    # 2. Existing inner hole loops (1 directed half-edge each, interior on LEFT)
    for hi in range(len(face.inner_loops)):
        for ci in range(len(face.inner_loops[hi].coedges)):
            var ce = face.inner_loops[hi].coedges[ci].copy()
            var ta = ce.t0 if ce.same_sense else ce.t1
            var tb = ce.t1 if ce.same_sense else ce.t0
            var src = _find_or_add_uv_node(nodes, ce.pcurve.eval(ta))
            var dst = _find_or_add_uv_node(nodes, ce.pcurve.eval(tb))
            if src == dst:
                continue
            var angs = _coedge_angles(ce)
            hes.append(_UVHalfEdge(src, dst, ce, angs[0], angs[1], -1))

    # 3. Interior SSI edges (2 twin directed half-edges each, skipping duplicates coinciding with boundary)
    for si in range(len(final_ssi)):
        var se = final_ssi[si].copy()
        var uv_s = se.pcurve.eval(se.pcurve.t0)
        var uv_e = se.pcurve.eval(se.pcurve.t1)
        var src = _find_or_add_uv_node(nodes, uv_s)
        var dst = _find_or_add_uv_node(nodes, uv_e)
        if src == dst:
            continue
        # Check if this SSI curve duplicates an already-added edge (same endpoints & midpoint)
        var uv_m = se.pcurve.eval(0.5 * (se.pcurve.t0 + se.pcurve.t1))
        var dup = False
        for hi in range(len(hes)):
            var h = hes[hi].copy()
            if (h.src == src and h.dst == dst) or (h.src == dst and h.dst == src):
                var hm = h.coedge.pcurve.eval(0.5 * (h.coedge.t0 + h.coedge.t1))
                if (hm - uv_m).length_sq() < 1.0e-5:
                    dup = True
                    break
        if dup:
            continue

        var ce_fwd = CoEdge(se.edge_id, se.curve_3d, se.pcurve, True)
        var ce_bwd = CoEdge(se.edge_id, se.curve_3d, se.pcurve, False)
        var ang_f = _coedge_angles(ce_fwd)
        var ang_b = _coedge_angles(ce_bwd)
        var idx_f = len(hes)
        var idx_b = idx_f + 1
        hes.append(_UVHalfEdge(src, dst, ce_fwd, ang_f[0], ang_f[1], idx_b))
        hes.append(_UVHalfEdge(dst, src, ce_bwd, ang_b[0], ang_b[1], idx_f))

    # Build CCW-sorted outgoing half-edge adjacency list at each node
    var n_nodes = len(nodes)
    var out_adj = List[List[Int]]()
    for _ in range(n_nodes):
        out_adj.append(List[Int]())
    for hi in range(len(hes)):
        out_adj[hes[hi].src].append(hi)

    for ni in range(n_nodes):
        var adj = out_adj[ni].copy()
        for i in range(1, len(adj)):
            var key = adj[i]
            var ka = hes[key].dep_angle
            var j = i - 1
            while j >= 0 and hes[adj[j]].dep_angle > ka:
                adj[j + 1] = adj[j]
                j -= 1
            adj[j + 1] = key
        out_adj[ni] = adj^

    # Compute next(h) = immediately clockwise from twin(h) / rev_angle in CCW order at h.dst
    var next_he = List[Int](length=len(hes), fill=-1)
    for hi in range(len(hes)):
        var v = hes[hi].dst
        var adj = out_adj[v].copy()
        var deg = len(adj)
        if deg == 0:
            continue
        if hes[hi].twin >= 0:
            var pos = -1
            for k in range(deg):
                if adj[k] == hes[hi].twin:
                    pos = k
                    break
            if pos >= 0:
                next_he[hi] = adj[(pos + deg - 1) % deg]
        else:
            # Find outgoing half-edge immediately clockwise (largest angle < rev_angle)
            var rev_a = hes[hi].rev_angle
            var best_k = -1
            for k in range(deg):
                if hes[adj[k]].dep_angle < rev_a - 1.0e-9:
                    best_k = k
            if best_k < 0:
                best_k = deg - 1
            next_he[hi] = adj[best_k]

    # Trace all elementary minimal cycles
    var pos_loops = List[UVLoop]()
    var pos_areas = List[Float64]()
    var neg_loops = List[UVLoop]()
    var neg_areas = List[Float64]()

    for start in range(len(hes)):
        if hes[start].visited or next_he[start] < 0:
            continue
        var cycle = UVLoop(True)
        var cur = start
        var steps = 0
        var closed = False
        while steps <= len(hes):
            if hes[cur].visited:
                break
            hes[cur].visited = True
            cycle.add_coedge(hes[cur].coedge)
            cur = next_he[cur]
            steps += 1
            if cur == start:
                closed = True
                break
            if cur < 0:
                break
        if not closed or len(cycle.coedges) < 2:
            continue
        var area = cycle.signed_area(16)
        if area > 1.0e-8:
            cycle.is_outer = True
            pos_loops.append(cycle^)
            pos_areas.append(area)
        elif area < -1.0e-8:
            cycle.is_outer = False
            neg_loops.append(cycle^)
            neg_areas.append(abs(area))

    if len(pos_loops) == 0:
        result.append(face.copy())
        return result^

    # Create candidate sub-faces from positive-area outer cycles
    for i in range(len(pos_loops)):
        var sub = TrimmedFace(face.analytic_surf, face.same_sense)
        if face.use_nurbs:
            sub = TrimmedFace(face.nurbs_surf, face.same_sense)
        sub.set_outer_loop(pos_loops[i])
        result.append(sub^)

    # Attach each negative-area hole cycle to its smallest strictly-containing positive sub-face
    for hi in range(len(neg_loops)):
        var h_poly = neg_loops[hi].sample_polygon(16)
        if len(h_poly) == 0:
            continue
        var probe = h_poly[1] if len(h_poly) > 1 else h_poly[0]
        var h_area = neg_areas[hi]
        var best_parent = -1
        var best_p_area = 1.0e300
        for pi in range(len(pos_loops)):
            if pos_areas[pi] <= h_area + 1.0e-6:
                continue
            if pos_loops[pi].winding_number(probe, 24) != 0:
                if pos_areas[pi] < best_p_area:
                    best_p_area = pos_areas[pi]
                    best_parent = pi
        if best_parent >= 0:
            result[best_parent].add_inner_loop(neg_loops[hi])

    return result^


# ============================================================================
# 7. Stage 4 Helpers: Interior Sampling, Exact SoS Classification & Same-Domain Merge
# ============================================================================


def _pick_face_interior_sample(face: TrimmedFace) -> Tuple[Vec3d, Vec3d]:
    """Pick a strictly interior UV point on `face` (centroid of largest UV ear) & return `(p, normal)`."""
    var poly = face.outer_loop.sample_polygon(16)
    var uvb = _face_uv_bounds(face)
    var u0 = uvb[0].u; var v0 = uvb[0].v
    var u1 = uvb[1].u; var v1 = uvb[1].v

    # Probe dense interior UV grid and pick the interior point maximally far from ALL boundaries
    var best_uv = Vec2d(0.5 * (u0 + u1), 0.5 * (v0 + v1))
    var best_clear = -1.0
    var hole_polys = List[List[Vec2d]]()
    for hi in range(len(face.inner_loops)):
        hole_polys.append(face.inner_loops[hi].sample_polygon(16))

    var ng = 11
    for pass_idx in range(2):
        var grid_n = ng if pass_idx == 0 else 29
        for iu in range(1, grid_n):
            var u = u0 + (u1 - u0) * (Float64(iu) / Float64(grid_n))
            for iv in range(1, grid_n):
                var v = v0 + (v1 - v0) * (Float64(iv) / Float64(grid_n))
                var q = Vec2d(u, v)
                if not face.contains_uv(q, 24):
                    continue
                var min_d2 = 1.0e300
                for k in range(len(poly)):
                    var d2 = _seg_dist_sq_2d(q, poly[k], poly[(k + 1) % len(poly)])
                    if d2 < min_d2:
                        min_d2 = d2
                for hi in range(len(hole_polys)):
                    var hp = hole_polys[hi].copy()
                    for k in range(len(hp)):
                        var d2 = _seg_dist_sq_2d(q, hp[k], hp[(k + 1) % len(hp)])
                        if d2 < min_d2:
                            min_d2 = d2
                if min_d2 > best_clear:
                    best_clear = min_d2
                    best_uv = q
        if best_clear >= 0.0:
            break

    var ev = face.eval_d2(best_uv.u, best_uv.v)
    return (ev.p, ev.normal)


def _point_in_mesh_sos(p: Vec3d, mesh: WatertightMeshReport) -> Bool:
    """Exact Simulation-of-Simplicity `+X` ray-parity point-in-solid test (`ray_tri_intersect_sos`)."""
    var hits = 0
    var n_tri = mesh.triangle_count
    for t in range(n_tri):
        var i0 = mesh.indices[t * 3 + 0]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        if ray_tri_intersect_sos(
            p,
            mesh.positions[i0], UInt64(i0 + 1),
            mesh.positions[i1], UInt64(i1 + 1),
            mesh.positions[i2], UInt64(i2 + 1),
        ):
            hits += 1
    return (hits & 1) == 1


def _point_in_mesh_sos_gpu(
    p: Vec3d, mesh: WatertightMeshReport, mut used_orient3d_gpu: Bool
) raises -> Bool:
    """Exact `+X` ray-parity point-in-solid test batching candidate `orient3d` on MAX 26.8 GPU."""
    var n_tri = mesh.triangle_count
    var cand_tris = List[Int]()
    var tets = List[Float64]()

    for t in range(n_tri):
        var i0 = mesh.indices[t * 3 + 0]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        if i0 == i1 or i1 == i2 or i2 == i0:
            continue
        var a = mesh.positions[i0]
        var b = mesh.positions[i1]
        var c = mesh.positions[i2]
        # Fast AABB rejection for +X ray (exact equality is preserved for SoS!)
        if p.x > a.x and p.x > b.x and p.x > c.x:
            continue
        if p.y < a.y and p.y < b.y and p.y < c.y:
            continue
        if p.y > a.y and p.y > b.y and p.y > c.y:
            continue
        if p.z < a.z and p.z < b.z and p.z < c.z:
            continue
        if p.z > a.z and p.z > b.z and p.z > c.z:
            continue
        cand_tris.append(t)
        tets.append(a.x); tets.append(a.y); tets.append(a.z)
        tets.append(b.x); tets.append(b.y); tets.append(b.z)
        tets.append(c.x); tets.append(c.y); tets.append(c.z)
        tets.append(p.x); tets.append(p.y); tets.append(p.z)

    var n_cand = len(cand_tris)
    if n_cand == 0:
        return False

    var gpu_res = orient3d_exact_batch_gpu(tets, n_cand, False)
    if gpu_res[0]:
        used_orient3d_gpu = True
    var gpu_signs = gpu_res[1].copy()

    var hits = 0
    for k in range(n_cand):
        var t = cand_tris[k]
        var i0 = mesh.indices[t * 3 + 0]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        var a = mesh.positions[i0]
        var b = mesh.positions[i1]
        var c = mesh.positions[i2]

        var o0 = orient2d_exact(a.y, a.z, b.y, b.z, p.y, p.z)
        var o1 = orient2d_exact(b.y, b.z, c.y, c.z, p.y, p.z)
        var o2 = orient2d_exact(c.y, c.z, a.y, a.z, p.y, p.z)
        var s3 = Int(gpu_signs[k])

        if o0 != 0.0 and o1 != 0.0 and o2 != 0.0 and s3 != 0:
            var s0 = 1 if o0 > 0.0 else -1
            var s1 = 1 if o1 > 0.0 else -1
            var s2 = 1 if o2 > 0.0 else -1
            if s0 == s1 and s1 == s2 and s3 == s0:
                hits += 1
        else:
            # Exact boundary/coplanar tie -> symbolic SoS tie-breaker
            if ray_tri_intersect_sos(
                p,
                a, UInt64(i0 + 1),
                b, UInt64(i1 + 1),
                c, UInt64(i2 + 1),
            ):
                hits += 1
    return (hits & 1) == 1


def _classify_face_vs_solid(
    face: TrimmedFace,
    other: TrimmedBRepSolid,
    other_mesh: WatertightMeshReport,
    mut used_orient3d_gpu: Bool,
) raises -> Int:
    """Classify `face` against `other` solid into `CLASS_OUT`, `CLASS_IN`, `CLASS_ON_SAME`, `CLASS_ON_OPP`."""
    var sample = _pick_face_interior_sample(face)
    var p = sample[0]
    var n = sample[1]

    # Fast AABB rejection
    var pad = 1.0e-4
    if (
        p.x < other.aabb_min.x - pad or p.x > other.aabb_max.x + pad
        or p.y < other.aabb_min.y - pad or p.y > other.aabb_max.y + pad
        or p.z < other.aabb_min.z - pad or p.z > other.aabb_max.z + pad
    ):
        return CLASS_OUT

    # Exact surface-coincidence check (ON_SAME / ON_OPP)
    for fi in range(len(other.faces)):
        var bb = other.face_aabbs[fi]
        if (
            p.x < bb.min_pt.x - pad or p.x > bb.max_pt.x + pad
            or p.y < bb.min_pt.y - pad or p.y > bb.max_pt.y + pad
            or p.z < bb.min_pt.z - pad or p.z > bb.max_pt.z + pad
        ):
            continue
        var oface = other.faces[fi].copy()
        var uvb = _face_uv_bounds(oface)
        var uv = _project_point_on_face(oface, p, uvb[0].u, uvb[1].u, uvb[0].v, uvb[1].v)
        var ev_o = oface.eval_d2(uv.u, uv.v)
        if vec3d_dist(p, ev_o.p) <= 1.0e-4:
            if _face_uv_contains_tol(oface, uv, uvb[0].u, uvb[1].u, uvb[0].v, uvb[1].v):
                var d = n.dot(ev_o.normal)
                if d > 0.99:
                    return CLASS_ON_SAME
                if d < -0.99:
                    return CLASS_ON_OPP

    # Batched GPU Shewchuk `orient3d_exact_batch_gpu` ray-triangle parity test + exact SoS tie-breaker
    # (Concave-safe: never override multi-ray SoS parity from a single nearest triangle centroid!)
    var is_in = _point_in_mesh_sos_gpu(p, other_mesh, used_orient3d_gpu)
    return CLASS_IN if is_in else CLASS_OUT


def classify_face_vs_solid_gpu(
    face: TrimmedFace,
    other: TrimmedBRepSolid,
    other_mesh: WatertightMeshReport,
) raises -> Tuple[Int, Bool]:
    """Public wrapper returning `(classification, used_orient3d_gpu)` via `orient3d_exact_batch_gpu`."""
    var used_o3d_gpu = False
    var cls = _classify_face_vs_solid(face, other, other_mesh, used_o3d_gpu)
    return (cls, used_o3d_gpu)


def _surfaces_same_domain(f1: TrimmedFace, f2: TrimmedFace) -> Bool:
    if f1.use_nurbs or f2.use_nurbs:
        return False
    if f1.analytic_surf.kind != f2.analytic_surf.kind:
        return False
    if f1.same_sense != f2.same_sense:
        return False
    if f1.analytic_surf.kind == SURFACE_PLANE:
        var n1 = f1.analytic_surf.frame.z_dir
        var n2 = f2.analytic_surf.frame.z_dir
        if n1.dot(n2) < 1.0 - 1.0e-6:
            return False
        var dist = abs((f2.analytic_surf.frame.origin - f1.analytic_surf.frame.origin).dot(n1))
        return dist <= 1.0e-5
    return False


def _merge_same_domain_planar_faces(mut solid: TrimmedBRepSolid) -> Int:
    """Merge adjacent coplanar Same-Domain faces sharing a canonical edge (dissolving interior edge)."""
    var merged = 0
    var changed = True
    while changed:
        changed = False
        var nf = len(solid.faces)
        for i in range(nf):
            for j in range(i + 1, nf):
                if not _surfaces_same_domain(solid.faces[i], solid.faces[j]):
                    continue
                if len(solid.faces[i].inner_loops) > 0 or len(solid.faces[j].inner_loops) > 0:
                    continue
                # Find shared edge between outer loops of i and j with opposite sense
                var li = solid.faces[i].outer_loop.coedges.copy()
                var lj = solid.faces[j].outer_loop.coedges.copy()
                var hit_i = -1
                var hit_j = -1
                for ci in range(len(li)):
                    for cj in range(len(lj)):
                        if li[ci].edge_id == lj[cj].edge_id and li[ci].same_sense != lj[cj].same_sense:
                            hit_i = ci
                            hit_j = cj
                            break
                    if hit_i >= 0:
                        break
                if hit_i < 0:
                    continue

                # Splice outer loop j into outer loop i, omitting the cancelled shared edge(s)
                var merged_ces = List[CoEdge]()
                var ni = len(li)
                var nj = len(lj)
                for k in range(1, ni):
                    merged_ces.append(li[(hit_i + k) % ni].copy())
                for k in range(1, nj):
                    var ce_j = lj[(hit_j + k) % nj].copy()
                    var e = solid.edges[ce_j.edge_id].copy()
                    var pc_reproj = _fit_pcurve_for_curve_3d(
                        solid.faces[i], e.curve_3d, -1.0e6, 1.0e6, 25
                    )
                    merged_ces.append(CoEdge(ce_j.edge_id, e.curve_3d, pc_reproj, ce_j.same_sense))
                # Cancel any remaining adjacent opposite-sense shared coedges (cyclic)
                var pruned = True
                while pruned and len(merged_ces) >= 2:
                    pruned = False
                    var mc = len(merged_ces)
                    for k in range(mc):
                        var kn = (k + 1) % mc
                        if (
                            merged_ces[k].edge_id == merged_ces[kn].edge_id
                            and merged_ces[k].same_sense != merged_ces[kn].same_sense
                        ):
                            var next_ces = List[CoEdge]()
                            for m in range(mc):
                                if m != k and m != kn:
                                    next_ces.append(merged_ces[m].copy())
                            merged_ces = next_ces^
                            pruned = True
                            break
                var new_loop = UVLoop(True)
                for k in range(len(merged_ces)):
                    new_loop.add_coedge(merged_ces[k])
                solid.faces[i].set_outer_loop(new_loop)
                # Remove face j (keeping T-Naming metadata synchronized)
                var next_faces = List[TrimmedFace]()
                var next_tags = List[Int32]()
                var next_origins = List[String]()
                var has_tags = len(solid.face_tags) == nf
                var has_origins = len(solid.face_origins) == nf
                for k in range(nf):
                    if k != j:
                        next_faces.append(solid.faces[k].copy())
                        if has_tags:
                            next_tags.append(solid.face_tags[k])
                        if has_origins:
                            next_origins.append(solid.face_origins[k])
                solid.faces = next_faces^
                if has_tags:
                    solid.face_tags = next_tags^
                if has_origins:
                    solid.face_origins = next_origins^
                merged += 1
                changed = True
                break
            if changed:
                break
    return merged


# ============================================================================
# 8. Unified Curved B-Rep Boolean Engine (`brep_boolean_curved`)
# ============================================================================


def _copy_solid_into_unified(
    src: TrimmedBRepSolid,
    mut u_verts: List[Vec3d],
    mut u_edges: List[TopoCurveEdge],
) -> List[TrimmedFace]:
    """Copy faces of `src` remapping vertex & edge IDs into the unified working tables."""
    var v_map = List[Int]()
    var tol2 = 1.0e-12
    for vi in range(len(src.vertices)):
        var p = src.vertices[vi]
        var found = -1
        for k in range(len(u_verts)):
            if vec3d_dist_sq(u_verts[k], p) <= tol2:
                found = k
                break
        if found < 0:
            found = len(u_verts)
            u_verts.append(p)
        v_map.append(found)

    var e_map = List[Int]()
    for ei in range(len(src.edges)):
        var e = src.edges[ei].copy()
        var new_eid = len(u_edges)
        u_edges.append(TopoCurveEdge(new_eid, v_map[e.v0], v_map[e.v1], e.curve_3d, e.is_degenerate))
        e_map.append(new_eid)

    var out_faces = List[TrimmedFace]()
    for fi in range(len(src.faces)):
        var f = src.faces[fi].copy()
        for ci in range(len(f.outer_loop.coedges)):
            f.outer_loop.coedges[ci].edge_id = e_map[f.outer_loop.coedges[ci].edge_id]
        for hi in range(len(f.inner_loops)):
            for ci in range(len(f.inner_loops[hi].coedges)):
                f.inner_loops[hi].coedges[ci].edge_id = e_map[f.inner_loops[hi].coedges[ci].edge_id]
        out_faces.append(f^)
    return out_faces^


def _decouple_tangent_shell_vertices(mut solid: TrimmedBRepSolid):
    """Ensure distinct edge-connected shells touching tangentially at a vertex/line do not share vertex IDs."""
    var nf = len(solid.faces)
    if nf <= 1:
        return
    var ne = len(solid.edges)
    var parent = List[Int]()
    for fi in range(nf):
        parent.append(fi)

    var edge_owner = List[Int](length=ne, fill=-1)
    for fi in range(nf):
        for ci in range(len(solid.faces[fi].outer_loop.coedges)):
            var eid = solid.faces[fi].outer_loop.coedges[ci].edge_id
            if eid >= 0 and eid < ne and not solid.edges[eid].is_degenerate:
                if edge_owner[eid] < 0:
                    edge_owner[eid] = fi
                else:
                    _dsu_union(parent, edge_owner[eid], fi)
        for hi in range(len(solid.faces[fi].inner_loops)):
            for ci in range(len(solid.faces[fi].inner_loops[hi].coedges)):
                var eid = solid.faces[fi].inner_loops[hi].coedges[ci].edge_id
                if eid >= 0 and eid < ne and not solid.edges[eid].is_degenerate:
                    if edge_owner[eid] < 0:
                        edge_owner[eid] = fi
                    else:
                        _dsu_union(parent, edge_owner[eid], fi)

    var root_to_comp = List[Int](length=nf, fill=-1)
    var n_comps = 0
    for fi in range(nf):
        var r = _dsu_find(parent, fi)
        if root_to_comp[r] < 0:
            root_to_comp[r] = n_comps
            n_comps += 1
    if n_comps <= 1:
        return

    var edge_comp = List[Int](length=ne, fill=-1)
    for fi in range(nf):
        var comp = root_to_comp[_dsu_find(parent, fi)]
        for ci in range(len(solid.faces[fi].outer_loop.coedges)):
            var eid = solid.faces[fi].outer_loop.coedges[ci].edge_id
            if eid >= 0 and eid < ne:
                edge_comp[eid] = comp
        for hi in range(len(solid.faces[fi].inner_loops)):
            for ci in range(len(solid.faces[fi].inner_loops[hi].coedges)):
                var eid = solid.faces[fi].inner_loops[hi].coedges[ci].edge_id
                if eid >= 0 and eid < ne:
                    edge_comp[eid] = comp

    var nv_orig = len(solid.vertices)
    var v_owner = List[Int](length=nv_orig, fill=-1)
    for comp in range(n_comps):
        var local_remap = List[Int](length=nv_orig, fill=-1)
        for eid in range(ne):
            if edge_comp[eid] != comp:
                continue
            var v0 = solid.edges[eid].v0
            if v0 >= 0 and v0 < nv_orig:
                if v_owner[v0] < 0:
                    v_owner[v0] = comp
                elif v_owner[v0] != comp:
                    if local_remap[v0] < 0:
                        local_remap[v0] = len(solid.vertices)
                        solid.vertices.append(solid.vertices[v0])
                    solid.edges[eid].v0 = local_remap[v0]
            var v1 = solid.edges[eid].v1
            if v1 >= 0 and v1 < nv_orig:
                if v_owner[v1] < 0:
                    v_owner[v1] = comp
                elif v_owner[v1] != comp:
                    if local_remap[v1] < 0:
                        local_remap[v1] = len(solid.vertices)
                        solid.vertices.append(solid.vertices[v1])
                    solid.edges[eid].v1 = local_remap[v1]


def _unify_edges_with_topo_common_blocks(
    mut solid: TrimmedBRepSolid,
) -> Int:
    """Use `TopoBRep`, `PaveBlock`, and `CommonBlock` to weld coincident vertices & edges."""
    var n_edges = len(solid.edges)
    var edge_face_count = List[Int](length=n_edges, fill=0)
    for fi in range(len(solid.faces)):
        for ci in range(len(solid.faces[fi].outer_loop.coedges)):
            var eid = solid.faces[fi].outer_loop.coedges[ci].edge_id
            if eid >= 0 and eid < n_edges:
                edge_face_count[eid] += 1
        for hi in range(len(solid.faces[fi].inner_loops)):
            for ci in range(len(solid.faces[fi].inner_loops[hi].coedges)):
                var eid = solid.faces[fi].inner_loops[hi].coedges[ci].edge_id
                if eid >= 0 and eid < n_edges:
                    edge_face_count[eid] += 1

    # First weld coincident vertices (matching TopoBRep 1e-5 tolerance) so unified edges share vertex IDs
    var nv = len(solid.vertices)
    var v_canon = List[Int]()
    var v_tol2 = 1.0e-10  # (1e-5)^2
    for vi in range(nv):
        var p = solid.vertices[vi]
        var found = vi
        for vj in range(vi):
            if v_canon[vj] == vj and vec3d_dist_sq(solid.vertices[vj], p) <= v_tol2:
                found = vj
                break
        v_canon.append(found)
    for eid in range(n_edges):
        var cv0 = v_canon[solid.edges[eid].v0]
        var cv1 = v_canon[solid.edges[eid].v1]
        if solid.edges[eid].is_degenerate or cv0 != cv1:
            solid.edges[eid].v0 = cv0
            solid.edges[eid].v1 = cv1

    var topo = TopoBRep()
    var v_to_topo = List[Int]()
    for vi in range(len(solid.vertices)):
        v_to_topo.append(topo._alloc_vertex(solid.vertices[vi]))

    var pave_blocks = List[PaveBlock]()
    var pb_solid_eid = List[Int]()
    for eid in range(n_edges):
        var e = solid.edges[eid].copy()
        if e.is_degenerate or edge_face_count[eid] == 0:
            continue
        var tv0 = v_to_topo[e.v0]
        var tv1 = v_to_topo[e.v1]
        var te = topo._alloc_edge(tv0, tv1)
        pave_blocks.append(PaveBlock(te, te, tv0, tv1, 0.0, 1.0))
        pb_solid_eid.append(eid)

    var commons = topo.unify_common_blocks(pave_blocks, 1.0e-5)
    solid.topo = topo^

    # Map welded vertices & coincident non-degenerate edges cleanly when midpoints also coincide
    # without over-merging already-2-manifold tangent seam edges into 4-face non-manifold pinches!
    var canon_edge_map = List[Int]()
    var flip_edge_map = List[Bool]()
    for eid in range(n_edges):
        canon_edge_map.append(eid)
        flip_edge_map.append(False)

    for ci in range(len(commons)):
        var cb = commons[ci].copy()
        if len(cb.pave_block_indices) <= 1:
            continue
        # Group pave_blocks that also match at midpoint (so distinct semicircles sharing endpoints stay distinct!)
        var grp_used = List[Bool](length=len(cb.pave_block_indices), fill=False)
        for i in range(len(cb.pave_block_indices)):
            if grp_used[i]:
                continue
            grp_used[i] = True
            var e_keep = pb_solid_eid[cb.pave_block_indices[i]]
            var ek = solid.edges[e_keep].copy()
            var pk0 = solid.vertices[ek.v0]
            var pkm = ek.curve_3d.eval_point(0.5 * (ek.t0 + ek.t1))
            for j in range(i + 1, len(cb.pave_block_indices)):
                if grp_used[j]:
                    continue
                var e_drop = pb_solid_eid[cb.pave_block_indices[j]]
                if edge_face_count[e_keep] + edge_face_count[e_drop] > 2:
                    continue
                var ed = solid.edges[e_drop].copy()
                var pdm = ed.curve_3d.eval_point(0.5 * (ed.t0 + ed.t1))
                var same_curve = vec3d_dist(pkm, pdm) <= 5.0e-4
                if not same_curve:
                    if (
                        ek.curve_3d.project_point(pdm).dist <= 5.0e-4
                        and ed.curve_3d.project_point(pkm).dist <= 5.0e-4
                    ):
                        same_curve = True
                if same_curve:
                    grp_used[j] = True
                    canon_edge_map[e_drop] = e_keep
                    var pd0 = solid.vertices[ed.v0]
                    flip_edge_map[e_drop] = vec3d_dist(pk0, pd0) > 1.0e-4
                    edge_face_count[e_keep] += edge_face_count[e_drop]
                    edge_face_count[e_drop] = 0

    # Rewrite coedges to canonical CommonBlock edges
    for fi in range(len(solid.faces)):
        for ci in range(len(solid.faces[fi].outer_loop.coedges)):
            var old_e = solid.faces[fi].outer_loop.coedges[ci].edge_id
            var new_e = canon_edge_map[old_e]
            if new_e != old_e:
                var flp = flip_edge_map[old_e]
                solid.faces[fi].outer_loop.coedges[ci].edge_id = new_e
                solid.faces[fi].outer_loop.coedges[ci].curve_3d = solid.edges[new_e].curve_3d.copy()
                if flp:
                    solid.faces[fi].outer_loop.coedges[ci].same_sense = not solid.faces[fi].outer_loop.coedges[ci].same_sense
                var uvb = _face_uv_bounds(solid.faces[fi])
                var pc_new = _fit_pcurve_for_curve_3d(
                    solid.faces[fi], solid.edges[new_e].curve_3d, uvb[0].u, uvb[1].u, 25, uvb[0].v, uvb[1].v
                )
                solid.faces[fi].outer_loop.coedges[ci].t0 = pc_new.t0
                solid.faces[fi].outer_loop.coedges[ci].t1 = pc_new.t1
                solid.faces[fi].outer_loop.coedges[ci].pcurve = pc_new^
        for hi in range(len(solid.faces[fi].inner_loops)):
            for ci in range(len(solid.faces[fi].inner_loops[hi].coedges)):
                var old_e = solid.faces[fi].inner_loops[hi].coedges[ci].edge_id
                var new_e = canon_edge_map[old_e]
                if new_e != old_e:
                    var flp = flip_edge_map[old_e]
                    solid.faces[fi].inner_loops[hi].coedges[ci].edge_id = new_e
                    solid.faces[fi].inner_loops[hi].coedges[ci].curve_3d = solid.edges[new_e].curve_3d.copy()
                    if flp:
                        solid.faces[fi].inner_loops[hi].coedges[ci].same_sense = not solid.faces[fi].inner_loops[hi].coedges[ci].same_sense
                    var uvb = _face_uv_bounds(solid.faces[fi])
                    var pc_new = _fit_pcurve_for_curve_3d(
                        solid.faces[fi], solid.edges[new_e].curve_3d, uvb[0].u, uvb[1].u, 25, uvb[0].v, uvb[1].v
                    )
                    solid.faces[fi].inner_loops[hi].coedges[ci].t0 = pc_new.t0
                    solid.faces[fi].inner_loops[hi].coedges[ci].t1 = pc_new.t1
                    solid.faces[fi].inner_loops[hi].coedges[ci].pcurve = pc_new^

    _decouple_tangent_shell_vertices(solid)
    return len(commons)


def _has_closed_form_analytic_ssi(k1: Int, k2: Int) -> Bool:
    """Return True iff `intersect_analytic_surfaces` has an exact closed-form solver for `(k1, k2)`."""
    if k1 == SURFACE_TORUS or k2 == SURFACE_TORUS:
        return False
    if k1 == SURFACE_CONE and k2 != SURFACE_PLANE:
        return False
    if k2 == SURFACE_CONE and k1 != SURFACE_PLANE:
        return False
    return True


def _has_duplicate_face_ssi(
    face_ssi: List[_FaceSSIEdge],
    p0: Vec3d,
    p1: Vec3d,
    pm: Vec3d,
    tol: Float64 = 5.0e-4,
) -> Bool:
    """Return True iff `face_ssi` already contains an equivalent curve (same endpoints & midpoint)."""
    var tol2 = tol * tol
    for i in range(len(face_ssi)):
        var c = face_ssi[i].curve_3d.copy()
        var dom = c.domain()
        var q0 = c.eval_point(dom.u)
        var q1 = c.eval_point(dom.v)
        var same_ends = (
            (vec3d_dist_sq(p0, q0) <= tol2 and vec3d_dist_sq(p1, q1) <= tol2)
            or (vec3d_dist_sq(p0, q1) <= tol2 and vec3d_dist_sq(p1, q0) <= tol2)
        )
        if same_ends:
            var qm = c.eval_point(0.5 * (dom.u + dom.v))
            if vec3d_dist_sq(pm, qm) <= tol2 or c.project_point(pm).dist <= tol:
                return True
    return False


def _curve_covered_by_face_ssi(
    face_ssi: List[_FaceSSIEdge],
    c3: NurbsCurve3D,
    tol: Float64 = 5.0e-4,
) -> Bool:
    """Return True iff `c3` is already geometrically covered by existing curves in `face_ssi`."""
    if len(face_ssi) == 0:
        return False
    var dom = c3.domain()
    var p0 = c3.eval_point(dom.u)
    var pm = c3.eval_point(0.5 * (dom.u + dom.v))
    var p1 = c3.eval_point(dom.v)
    var approx_len = vec3d_dist(p0, pm) + vec3d_dist(pm, p1)
    # Never allow `tol` to exceed 5% of `c3`'s own length (prevents short arcs on small-scale
    # parts from falsely matching neighboring curve endpoints!).
    var eff_tol = min(tol, approx_len * 0.05)
    if eff_tol < 1.0e-9:
        eff_tol = 1.0e-9
    # Check 4 strictly interior samples of c3; all must lie within `eff_tol` of existing SSI curves.
    for k in range(1, 5):
        var frac = Float64(k) * 0.2
        var pt = c3.eval_point(dom.u + (dom.v - dom.u) * frac)
        var covered = False
        for i in range(len(face_ssi)):
            if face_ssi[i].curve_3d.project_point(pt).dist <= eff_tol:
                covered = True
                break
        if not covered:
            return False
    return True


def _point_on_face_boundary_3d(
    face: TrimmedFace,
    edges_table: List[TopoCurveEdge],
    p: Vec3d,
    tol: Float64 = 2.0e-4,
) -> Bool:
    """Return True iff 3D point `p` lies within `tol` of any non-degenerate boundary edge of `face`."""
    for ci in range(len(face.outer_loop.coedges)):
        var eid = face.outer_loop.coedges[ci].edge_id
        var e = edges_table[eid].copy()
        if not e.is_degenerate and e.curve_3d.project_point(p).dist <= tol:
            return True
    for hi in range(len(face.inner_loops)):
        for ci in range(len(face.inner_loops[hi].coedges)):
            var eid = face.inner_loops[hi].coedges[ci].edge_id
            var e = edges_table[eid].copy()
            if not e.is_degenerate and e.curve_3d.project_point(p).dist <= tol:
                return True
    return False


def _collect_face_boundary_paves(
    face: TrimmedFace,
    edges_table: List[TopoCurveEdge],
    p0: Vec3d,
    v0: Int,
    p1: Vec3d,
    v1: Int,
    mut paves: List[_EdgePave],
):
    for ci in range(len(face.outer_loop.coedges)):
        var oe_id = face.outer_loop.coedges[ci].edge_id
        _collect_edge_pave(edges_table[oe_id], p0, v0, paves)
        _collect_edge_pave(edges_table[oe_id], p1, v1, paves)
    for hi in range(len(face.inner_loops)):
        for ci in range(len(face.inner_loops[hi].coedges)):
            var oe_id = face.inner_loops[hi].coedges[ci].edge_id
            _collect_edge_pave(edges_table[oe_id], p0, v0, paves)
            _collect_edge_pave(edges_table[oe_id], p1, v1, paves)


def _check_face_overlap_coincident_one_way(
    src: TrimmedFace,
    dst: TrimmedFace,
    ov_min: Vec3d,
    ov_max: Vec3d,
    tol: Float64,
) -> Bool:
    var uvbs = _face_uv_bounds(src)
    var su0 = uvbs[0].u; var sv0 = uvbs[0].v
    var su1 = uvbs[1].u; var sv1 = uvbs[1].v
    var uvbd = _face_uv_bounds(dst)
    var du0 = uvbd[0].u; var dv0 = uvbd[0].v
    var du1 = uvbd[1].u; var dv1 = uvbd[1].v
    var pad = max(tol, 1.0e-4)

    # Locate the UV sub-box of `src` lying inside the 3D overlap AABB
    var ou0 = 1.0e300; var ou1 = -1.0e300
    var ov0 = 1.0e300; var ov1 = -1.0e300
    var n_scan = 13
    for iu in range(n_scan):
        var u = su0 + (su1 - su0) * (Float64(iu) / Float64(n_scan - 1))
        for iv in range(n_scan):
            var v = sv0 + (sv1 - sv0) * (Float64(iv) / Float64(n_scan - 1))
            if not _face_uv_contains_tol(src, Vec2d(u, v), su0, su1, sv0, sv1):
                continue
            var p = src.eval_point(u, v)
            if (
                p.x >= ov_min.x - pad and p.x <= ov_max.x + pad
                and p.y >= ov_min.y - pad and p.y <= ov_max.y + pad
                and p.z >= ov_min.z - pad and p.z <= ov_max.z + pad
            ):
                if u < ou0: ou0 = u
                if u > ou1: ou1 = u
                if v < ov0: ov0 = v
                if v > ov1: ov1 = v

    # Also project `dst` outer-loop vertices onto `src` to capture narrow overlaps accurately
    for ci in range(len(dst.outer_loop.coedges)):
        var ce = dst.outer_loop.coedges[ci].copy()
        var p_end = ce.curve_3d.eval_point(ce.t0)
        if (
            p_end.x >= ov_min.x - pad and p_end.x <= ov_max.x + pad
            and p_end.y >= ov_min.y - pad and p_end.y <= ov_max.y + pad
            and p_end.z >= ov_min.z - pad and p_end.z <= ov_max.z + pad
        ):
            var uv_s = _project_point_on_face(src, p_end, su0, su1, sv0, sv1)
            if (
                vec3d_dist(p_end, src.eval_point(uv_s.u, uv_s.v)) <= tol
                and _face_uv_contains_tol(src, uv_s, su0, su1, sv0, sv1)
            ):
                if uv_s.u < ou0: ou0 = uv_s.u
                if uv_s.u > ou1: ou1 = uv_s.u
                if uv_s.v < ov0: ov0 = uv_s.v
                if uv_s.v > ov1: ov1 = uv_s.v

    if ou1 - ou0 <= 1.0e-5 or ov1 - ov0 <= 1.0e-5:
        return False

    # Check 3x3 interior UV points of `src` in the overlapping region against `dst`
    var fracs = Array[Float64, 3](fill=0.0)
    fracs[0] = 0.25
    fracs[1] = 0.50
    fracs[2] = 0.75
    var tested = 0
    for iu in range(3):
        var u = ou0 + (ou1 - ou0) * fracs[iu]
        for iv in range(3):
            var v = ov0 + (ov1 - ov0) * fracs[iv]
            if not _face_uv_contains_tol(src, Vec2d(u, v), su0, su1, sv0, sv1):
                continue
            var ev_s = src.eval_d2(u, v)
            var p = ev_s.p
            if (
                p.x < ov_min.x - pad or p.x > ov_max.x + pad
                or p.y < ov_min.y - pad or p.y > ov_max.y + pad
                or p.z < ov_min.z - pad or p.z > ov_max.z + pad
            ):
                continue
            var uv_d = _project_point_on_face(dst, p, du0, du1, dv0, dv1)
            var ev_d = dst.eval_d2(uv_d.u, uv_d.v)
            if vec3d_dist(p, ev_d.p) > tol:
                return False
            if abs(ev_s.normal.dot(ev_d.normal)) <= 0.999:
                return False
            tested += 1

    return tested >= 1


def _nurbs_faces_are_coincident(
    fa: TrimmedFace, fb: TrimmedFace, tol: Float64 = 1.0e-4
) -> Bool:
    """Detect coincident NURBS (or NURBS-vs-analytic) trimmed faces via symmetric 3x3 overlap projection."""
    var bba = _compute_face_aabb(fa)
    var bbb = _compute_face_aabb(fb)
    if not bba.overlaps(bbb, tol):
        return False
    var ov_min = Vec3d(
        max(bba.min_pt.x, bbb.min_pt.x),
        max(bba.min_pt.y, bbb.min_pt.y),
        max(bba.min_pt.z, bbb.min_pt.z),
    )
    var ov_max = Vec3d(
        min(bba.max_pt.x, bbb.max_pt.x),
        min(bba.max_pt.y, bbb.max_pt.y),
        min(bba.max_pt.z, bbb.max_pt.z),
    )
    if not _check_face_overlap_coincident_one_way(fa, fb, ov_min, ov_max, tol):
        return False
    if not _check_face_overlap_coincident_one_way(fb, fa, ov_min, ov_max, tol):
        return False
    return True


def _find_nurbs_clamped_domain_crossings(
    c3: NurbsCurve3D,
    t_lo: Float64,
    t_hi: Float64,
    dst_face: TrimmedFace,
    du0: Float64,
    du1: Float64,
    dv0: Float64,
    dv1: Float64,
    edges_table: List[TopoCurveEdge],
    mut breaks: List[Float64],
):
    """Detect exact entry/exit breaks where curve `c3` crosses a NURBS face's clamped UV boundary."""
    if not dst_face.use_nurbs:
        return
    var bnd_eids = List[Int]()
    for ci in range(len(dst_face.outer_loop.coedges)):
        var eid = dst_face.outer_loop.coedges[ci].edge_id
        if not edges_table[eid].is_degenerate:
            bnd_eids.append(eid)
    for hi in range(len(dst_face.inner_loops)):
        for ci in range(len(dst_face.inner_loops[hi].coedges)):
            var eid = dst_face.inner_loops[hi].coedges[ci].edge_id
            if not edges_table[eid].is_degenerate:
                bnd_eids.append(eid)
    if len(bnd_eids) == 0:
        return

    var n_s = 64
    var surf_tol = 2.0e-4
    var prev_t = t_lo
    var prev_p = c3.eval_point(prev_t)
    var prev_uv = _project_point_on_face(dst_face, prev_p, du0, du1, dv0, dv1)
    var prev_in = vec3d_dist(prev_p, dst_face.eval_point(prev_uv.u, prev_uv.v)) <= surf_tol

    for s in range(1, n_s + 1):
        var cur_t = t_lo + (t_hi - t_lo) * (Float64(s) / Float64(n_s))
        var cur_p = c3.eval_point(cur_t)
        var cur_uv = _project_point_on_face(dst_face, cur_p, du0, du1, dv0, dv1)
        var cur_in = vec3d_dist(cur_p, dst_face.eval_point(cur_uv.u, cur_uv.v)) <= surf_tol
        if cur_in != prev_in:
            var mid_p = c3.eval_point(0.5 * (prev_t + cur_t))
            var best_eid = -1
            var best_ed = 1.0e300
            for bi in range(len(bnd_eids)):
                var eid = bnd_eids[bi]
                var d = edges_table[eid].curve_3d.project_point(mid_p).dist
                if d < best_ed:
                    best_ed = d
                    best_eid = eid
            if best_eid >= 0:
                var bnd_crv = edges_table[best_eid].curve_3d.copy()
                var la = prev_t
                var lb = cur_t
                var phi = 0.6180339887498949
                var x1 = lb - phi * (lb - la)
                var x2 = la + phi * (lb - la)
                var f1 = bnd_crv.project_point(c3.eval_point(x1)).dist
                var f2 = bnd_crv.project_point(c3.eval_point(x2)).dist
                for _ in range(40):
                    if f1 < f2:
                        lb = x2
                        x2 = x1
                        f2 = f1
                        x1 = lb - phi * (lb - la)
                        f1 = bnd_crv.project_point(c3.eval_point(x1)).dist
                    else:
                        la = x1
                        x1 = x2
                        f1 = f2
                        x2 = la + phi * (lb - la)
                        f2 = bnd_crv.project_point(c3.eval_point(x2)).dist
                var t_star = 0.5 * (la + lb)
                if bnd_crv.project_point(c3.eval_point(t_star)).dist <= 2.0e-4:
                    breaks.append(t_star)
        prev_t = cur_t
        prev_in = cur_in


def _imprint_coedges_onto_coincident_face(
    src_face: TrimmedFace,
    dst_face: TrimmedFace,
    dst_fi: Int,
    mut work: TrimmedBRepSolid,
    mut ssi_on_dst: List[List[_FaceSSIEdge]],
    mut paves: List[_EdgePave],
    mut ssi_curves_found: Int,
):
    """Imprint overlapping boundary curves of `src_face` onto coincident `dst_face` & pave boundaries."""
    var uvbd = _face_uv_bounds(dst_face)
    var du0 = uvbd[0].u; var dv0 = uvbd[0].v
    var du1 = uvbd[1].u; var dv1 = uvbd[1].v

    var src_eids = List[Int]()
    for ci in range(len(src_face.outer_loop.coedges)):
        src_eids.append(src_face.outer_loop.coedges[ci].edge_id)
    for hi in range(len(src_face.inner_loops)):
        for ci in range(len(src_face.inner_loops[hi].coedges)):
            src_eids.append(src_face.inner_loops[hi].coedges[ci].edge_id)

    var dst_verts = List[Vec3d]()
    for ci in range(len(dst_face.outer_loop.coedges)):
        var de = work.edges[dst_face.outer_loop.coedges[ci].edge_id].copy()
        dst_verts.append(work.vertices[de.v0])
        dst_verts.append(work.vertices[de.v1])
    for hi in range(len(dst_face.inner_loops)):
        for ci in range(len(dst_face.inner_loops[hi].coedges)):
            var de = work.edges[dst_face.inner_loops[hi].coedges[ci].edge_id].copy()
            dst_verts.append(work.vertices[de.v0])
            dst_verts.append(work.vertices[de.v1])

    for si in range(len(src_eids)):
        var src_eid = src_eids[si]
        var se = work.edges[src_eid].copy()
        if se.is_degenerate:
            continue
        var c3 = se.curve_3d.copy()
        var t_lo = se.t0
        var t_hi = se.t1
        if t_hi - t_lo <= 1.0e-9:
            continue

        var crv_wrap = SSICurve3D()
        crv_wrap.kind = 5
        crv_wrap.t_min = t_lo
        crv_wrap.t_max = t_hi
        crv_wrap.is_closed = False
        crv_wrap.curve_3d = c3.copy()

        var breaks = List[Float64]()
        breaks.append(t_lo)
        breaks.append(t_hi)
        _find_boundary_crossings_on_face(
            crv_wrap, t_lo, t_hi, dst_face, du0, du1, dv0, dv1, breaks
        )
        if dst_face.use_nurbs:
            _find_nurbs_clamped_domain_crossings(
                c3, t_lo, t_hi, dst_face, du0, du1, dv0, dv1, work.edges, breaks
            )
        for dv_i in range(len(dst_verts)):
            var proj = c3.project_point(dst_verts[dv_i])
            if proj.dist <= 2.0e-4 and proj.u > t_lo + 1.0e-5 and proj.u < t_hi - 1.0e-5:
                breaks.append(proj.u)

        _sort_unique_f64(breaks, 1.0e-5)

        # Handle closed 1-edge loops (e.g., full circle/ellipse where p(t_lo) == p(t_hi))
        # lying strictly inside `dst_face`: split at midpoint parameter into two valid open arcs
        # so both halves imprint cleanly without triggering `v0 == v1`.
        var p_start_e = c3.eval_point(t_lo)
        var p_end_e = c3.eval_point(t_hi)
        var is_closed_edge = vec3d_dist(p_start_e, p_end_e) <= 1.0e-5
        if is_closed_edge and len(breaks) <= 2:
            var t_mid_e = 0.5 * (t_lo + t_hi)
            if vec3d_dist(p_start_e, c3.eval_point(t_mid_e)) <= 1.0e-5:
                t_mid_e = t_lo + 0.37 * (t_hi - t_lo)
            if vec3d_dist(p_start_e, c3.eval_point(t_mid_e)) > 1.0e-5:
                breaks.append(t_mid_e)
                _sort_unique_f64(breaks, 1.0e-5)

        for k in range(len(breaks) - 1):
            var ta = breaks[k]
            var tb = breaks[k + 1]
            if tb - ta <= 1.0e-6:
                continue
            var p0 = c3.eval_point(ta)
            var p1 = c3.eval_point(tb)
            var pm = c3.eval_point(0.5 * (ta + tb))
            if vec3d_dist(p0, p1) <= 1.0e-7 and vec3d_dist(p0, pm) <= 1.0e-7:
                continue

            var uvm = _project_point_on_face(dst_face, pm, du0, du1, dv0, dv1)
            if vec3d_dist(pm, dst_face.eval_point(uvm.u, uvm.v)) > 2.0e-4:
                continue
            if not _face_uv_contains_tol(dst_face, uvm, du0, du1, dv0, dv1):
                continue

            var v0 = work.add_vertex(p0, 5.0e-5)
            var v1 = work.add_vertex(p1, 5.0e-5)
            if v0 == v1:
                # Non-degenerate closed sub-loop: split into two half-arcs around midpoint
                if vec3d_dist(p0, pm) <= 1.0e-5:
                    continue
                var tm = 0.5 * (ta + tb)
                var vm = work.add_vertex(pm, 5.0e-5)
                if vm == v0:
                    continue
                var span_e = t_hi - t_lo
                if tm > t_lo + 1.0e-5 * span_e and tm < t_hi - 1.0e-5 * span_e:
                    paves.append(_EdgePave(src_eid, tm, vm))
                var pm0 = c3.eval_point(0.5 * (ta + tm))
                var pm1 = c3.eval_point(0.5 * (tm + tb))
                _collect_face_boundary_paves(dst_face, work.edges, p0, v0, pm, vm, paves)
                if not _point_on_face_boundary_3d(dst_face, work.edges, pm0, 2.0e-4):
                    var sub_a = _subcurve_3d(c3, ta, tm)
                    if (
                        not _has_duplicate_face_ssi(ssi_on_dst[dst_fi], p0, pm, pm0, 5.0e-4)
                        and not _curve_covered_by_face_ssi(ssi_on_dst[dst_fi], sub_a, 5.0e-4)
                    ):
                        var pc_a = _fit_pcurve_for_curve_3d(dst_face, sub_a, du0, du1, 25, dv0, dv1)
                        var eid_a = work.add_edge(v0, vm, sub_a, False)
                        ssi_on_dst[dst_fi].append(_FaceSSIEdge(eid_a, v0, vm, sub_a, pc_a))
                        ssi_curves_found += 1
                if not _point_on_face_boundary_3d(dst_face, work.edges, pm1, 2.0e-4):
                    var sub_b = _subcurve_3d(c3, tm, tb)
                    if (
                        not _has_duplicate_face_ssi(ssi_on_dst[dst_fi], pm, p0, pm1, 5.0e-4)
                        and not _curve_covered_by_face_ssi(ssi_on_dst[dst_fi], sub_b, 5.0e-4)
                    ):
                        var pc_b = _fit_pcurve_for_curve_3d(dst_face, sub_b, du0, du1, 25, dv0, dv1)
                        var eid_b = work.add_edge(vm, v0, sub_b, False)
                        ssi_on_dst[dst_fi].append(_FaceSSIEdge(eid_b, vm, v0, sub_b, pc_b))
                        ssi_curves_found += 1
                continue

            _collect_face_boundary_paves(dst_face, work.edges, p0, v0, p1, v1, paves)
            _collect_edge_pave(work.edges[src_eid], p0, v0, paves)
            _collect_edge_pave(work.edges[src_eid], p1, v1, paves)
            if is_closed_edge:
                var span_e = t_hi - t_lo
                if ta > t_lo + 1.0e-5 * span_e and ta < t_hi - 1.0e-5 * span_e:
                    paves.append(_EdgePave(src_eid, ta, v0))
                if tb > t_lo + 1.0e-5 * span_e and tb < t_hi - 1.0e-5 * span_e:
                    paves.append(_EdgePave(src_eid, tb, v1))

            if _point_on_face_boundary_3d(dst_face, work.edges, pm, 2.0e-4):
                continue

            var sub_c3: NurbsCurve3D
            if abs(ta - t_lo) <= 1.0e-9 and abs(tb - t_hi) <= 1.0e-9:
                sub_c3 = c3.copy()
            else:
                sub_c3 = _subcurve_3d(c3, ta, tb)

            if (
                _has_duplicate_face_ssi(ssi_on_dst[dst_fi], p0, p1, pm, 5.0e-4)
                or _curve_covered_by_face_ssi(ssi_on_dst[dst_fi], sub_c3, 5.0e-4)
            ):
                continue

            var pc_dst = _fit_pcurve_for_curve_3d(dst_face, sub_c3, du0, du1, 25, dv0, dv1)
            var new_eid = work.add_edge(v0, v1, sub_c3, False)
            ssi_on_dst[dst_fi].append(_FaceSSIEdge(new_eid, v0, v1, sub_c3, pc_dst))
            ssi_curves_found += 1


def _imprint_coincident_face_pair(
    fa: TrimmedFace,
    fi: Int,
    fb: TrimmedFace,
    fj: Int,
    mut work: TrimmedBRepSolid,
    mut ssi_on_a: List[List[_FaceSSIEdge]],
    mut ssi_on_b: List[List[_FaceSSIEdge]],
    mut paves: List[_EdgePave],
    mut ssi_curves_found: Int,
):
    """Mutually imprint overlapping boundary curves between coincident faces `(fa, fb)`."""
    _imprint_coedges_onto_coincident_face(fb, fa, fi, work, ssi_on_a, paves, ssi_curves_found)
    _imprint_coedges_onto_coincident_face(fa, fb, fj, work, ssi_on_b, paves, ssi_curves_found)


def brep_boolean_curved(
    a: TrimmedBRepSolid, b: TrimmedBRepSolid, op: Int
) raises -> Tuple[TrimmedBRepSolid, BoolBooleanReport]:
    """Unified 4-stage Curved B-Rep Boolean (`BOOL_UNION`, `BOOL_SUBTRACT`, `BOOL_INTERSECT`)."""
    var nA = len(a.faces)
    var nB = len(b.faces)
    if nA == 0 or nB == 0:
        var empty_rep = BoolBooleanReport(False, 0, 0, 0.0, 0, 0, 0, 0, 0)
        if nA == 0 and nB == 0:
            return (TrimmedBRepSolid(), empty_rep)
        if nA == 0:
            if op == BOOL_UNION:
                var res_b = b.copy()
                empty_rep.output_faces = len(res_b.faces)
                empty_rep.output_edges = len(res_b.edges)
                return (res_b^, empty_rep)
            return (TrimmedBRepSolid(), empty_rep)
        if op == BOOL_UNION or op == BOOL_SUBTRACT:
            var res_a = a.copy()
            empty_rep.output_faces = len(res_a.faces)
            empty_rep.output_edges = len(res_a.edges)
            return (res_a^, empty_rep)
        return (TrimmedBRepSolid(), empty_rep)
    var n_tot = nA + nB

    # -----------------------------------------------------------------------
    # Stage 1: MAX 26.8 GPU Morton LBVH Broad-Phase Candidate Face-Pair Culling
    # -----------------------------------------------------------------------
    var aabb_f32 = List[Float32]()
    var pad_f32 = Float32(1.0e-3)
    for i in range(nA):
        var bb = a.face_aabbs[i]
        aabb_f32.append(Float32(bb.min_pt.x) - pad_f32)
        aabb_f32.append(Float32(bb.min_pt.y) - pad_f32)
        aabb_f32.append(Float32(bb.min_pt.z) - pad_f32)
        aabb_f32.append(Float32(bb.max_pt.x) + pad_f32)
        aabb_f32.append(Float32(bb.max_pt.y) + pad_f32)
        aabb_f32.append(Float32(bb.max_pt.z) + pad_f32)
    for j in range(nB):
        var bb = b.face_aabbs[j]
        aabb_f32.append(Float32(bb.min_pt.x) - pad_f32)
        aabb_f32.append(Float32(bb.min_pt.y) - pad_f32)
        aabb_f32.append(Float32(bb.min_pt.z) - pad_f32)
        aabb_f32.append(Float32(bb.max_pt.x) + pad_f32)
        aabb_f32.append(Float32(bb.max_pt.y) + pad_f32)
        aabb_f32.append(Float32(bb.max_pt.z) + pad_f32)

    var bp = broadphase_aabb_pairs_gpu(aabb_f32, n_tot, 64, False)
    var used_gpu = bp[0]
    var flat_pairs = bp[2].copy()

    var cand_a = List[Int]()
    var cand_b = List[Int]()
    var idx = 0
    while idx + 1 < len(flat_pairs):
        var ia = Int(flat_pairs[idx])
        var ib = Int(flat_pairs[idx + 1])
        if ia < nA and ib >= nA:
            cand_a.append(ia)
            cand_b.append(ib - nA)
        elif ib < nA and ia >= nA:
            cand_a.append(ib)
            cand_b.append(ia - nA)
        idx += 2

    # -----------------------------------------------------------------------
    # Stage 2: Exact Analytic & NURBS Surface-Surface Intersection (SSI)
    # -----------------------------------------------------------------------
    var work = TrimmedBRepSolid()
    var faces_a = _copy_solid_into_unified(a, work.vertices, work.edges)
    var faces_b = _copy_solid_into_unified(b, work.vertices, work.edges)

    var ssi_on_a = List[List[_FaceSSIEdge]]()
    for _ in range(nA):
        ssi_on_a.append(List[_FaceSSIEdge]())
    var ssi_on_b = List[List[_FaceSSIEdge]]()
    for _ in range(nB):
        ssi_on_b.append(List[_FaceSSIEdge]())

    var paves = List[_EdgePave]()
    var ssi_curves_found = 0
    var max_ssi_residual: Float64 = 0.0

    # Pass 2a: Detect & imprint all coincident analytic (Plane/Sphere/Cyl/Cone/Torus) and NURBS face pairs first
    # so exact B-Rep boundary edges are recorded before non-coincident SSI runs on adjacent boundary contacts.
    var pair_done = List[Bool](length=len(cand_a), fill=False)
    for pi in range(len(cand_a)):
        var fi = cand_a[pi]
        var fj = cand_b[pi]
        var fa = faces_a[fi].copy()
        var fb = faces_b[fj].copy()
        var is_coinc = False
        if not fa.use_nurbs and not fb.use_nurbs:
            if fa.analytic_surf.kind == fb.analytic_surf.kind:
                var coinc_res = intersect_analytic_surfaces(
                    fa.analytic_surf, fb.analytic_surf, 1.0e-9
                )
                if coinc_res.coincident:
                    is_coinc = True
        else:
            if _nurbs_faces_are_coincident(fa, fb, 1.0e-4):
                is_coinc = True
        if is_coinc:
            _imprint_coincident_face_pair(
                fa, fi, fb, fj, work, ssi_on_a, ssi_on_b, paves, ssi_curves_found
            )
            pair_done[pi] = True

    # Pass 2b: Exact Analytic & NURBS SSI for all remaining non-coincident face pairs
    for pi in range(len(cand_a)):
        if pair_done[pi]:
            continue
        var fi = cand_a[pi]
        var fj = cand_b[pi]
        var fa = faces_a[fi].copy()
        var fb = faces_b[fj].copy()
        var bba = a.face_aabbs[fi]
        var bbb = b.face_aabbs[fj]

        var ssi_res: SSIResult
        if not fa.use_nurbs and not fb.use_nurbs and _has_closed_form_analytic_ssi(
            fa.analytic_surf.kind, fb.analytic_surf.kind
        ):
            ssi_res = intersect_analytic_surfaces(fa.analytic_surf, fb.analytic_surf, 1.0e-9)
        else:
            var sa_n = fa.nurbs_surf.copy() if fa.use_nurbs else _analytic_face_to_nurbs(fa)
            var sb_n = fb.nurbs_surf.copy() if fb.use_nurbs else _analytic_face_to_nurbs(fb)
            ssi_res = intersect_nurbs_surfaces(sa_n, sb_n, 1.0e-9)

        if ssi_res.coincident:
            _imprint_coincident_face_pair(
                fa, fi, fb, fj, work, ssi_on_a, ssi_on_b, paves, ssi_curves_found
            )
            continue

        if ssi_res.tangent:
            # Pure grazing tangency (tangent generator line or isolated contact point):
            # skip imprinting degenerate sliver cuts so tangent solids remain clean 2-manifold shells.
            continue

        for ci in range(len(ssi_res.curves)):
            var crv = ssi_res.curves[ci].copy()
            if crv.max_surface_residual > max_ssi_residual:
                max_ssi_residual = crv.max_surface_residual
            var segs = _trim_ssi_curve_to_face_pair(crv, fa, fb, bba, bbb)
            for si in range(len(segs)):
                var c3 = segs[si][0].copy()
                var pca = segs[si][1].copy()
                var pcb = segs[si][2].copy()
                var dom = c3.domain()
                var p0 = c3.eval_point(dom.u)
                var p1 = c3.eval_point(dom.v)
                var pm = c3.eval_point(0.5 * (dom.u + dom.v))
                var v0 = work.add_vertex(p0, 5.0e-5)
                var v1 = work.add_vertex(p1, 5.0e-5)
                if v0 == v1:
                    continue
                var seg_approx_len = vec3d_dist(p0, pm) + vec3d_dist(pm, p1)
                var bnd_tol = min(2.0e-5, seg_approx_len * 0.05)
                if bnd_tol < 1.0e-9:
                    bnd_tol = 1.0e-9
                var on_bnd_a = (
                    _point_on_face_boundary_3d(fa, work.edges, p0, bnd_tol)
                    and _point_on_face_boundary_3d(fa, work.edges, pm, bnd_tol)
                    and _point_on_face_boundary_3d(fa, work.edges, p1, bnd_tol)
                )
                var on_bnd_b = (
                    _point_on_face_boundary_3d(fb, work.edges, p0, bnd_tol)
                    and _point_on_face_boundary_3d(fb, work.edges, pm, bnd_tol)
                    and _point_on_face_boundary_3d(fb, work.edges, p1, bnd_tol)
                )
                var add_a = (
                    (not on_bnd_a)
                    and (not _has_duplicate_face_ssi(ssi_on_a[fi], p0, p1, pm, min(5.0e-4, seg_approx_len * 0.05)))
                    and (not _curve_covered_by_face_ssi(ssi_on_a[fi], c3, 5.0e-4))
                )
                var add_b = (
                    (not on_bnd_b)
                    and (not _has_duplicate_face_ssi(ssi_on_b[fj], p0, p1, pm, min(5.0e-4, seg_approx_len * 0.05)))
                    and (not _curve_covered_by_face_ssi(ssi_on_b[fj], c3, 5.0e-4))
                )
                if add_a or add_b:
                    var eid = work.add_edge(v0, v1, c3, False)
                    ssi_curves_found += 1
                    if add_a:
                        ssi_on_a[fi].append(_FaceSSIEdge(eid, v0, v1, c3, pca))
                    if add_b:
                        ssi_on_b[fj].append(_FaceSSIEdge(eid, v0, v1, c3, pcb))

                    # Register boundary paves only for kept SSI curves (prevents spurious paves on already-imprinted coincident loops)
                    _collect_face_boundary_paves(fa, work.edges, p0, v0, p1, v1, paves)
                    _collect_face_boundary_paves(fb, work.edges, p0, v0, p1, v1, paves)

    # -----------------------------------------------------------------------
    # Stage 3: Split Paved Boundary Edges + Split Face UV Domains + Unify `CommonBlock`s
    # -----------------------------------------------------------------------
    # Apply paves to all faces of A and B simultaneously so adjacent faces never get T-junctions
    var work_a = TrimmedBRepSolid()
    work_a.vertices = work.vertices.copy()
    work_a.edges = work.edges.copy()
    for i in range(nA):
        work_a.faces.append(faces_a[i].copy())
    for j in range(nB):
        work_a.faces.append(faces_b[j].copy())
    _apply_edge_paves_to_solid(work_a, paves)

    work.vertices = work_a.vertices.copy()
    work.edges = work_a.edges.copy()

    # Propagate any interior SSI-SSI crossings consistently across BOTH partner solids
    _propagate_ssi_crossings(ssi_on_a, ssi_on_b, work.vertices, work.edges)

    var split_a = List[TrimmedFace]()
    var split_a_tags = List[Int32]()
    var split_a_origins = List[String]()
    var split_b = List[TrimmedFace]()
    var split_b_tags = List[Int32]()
    var split_b_origins = List[String]()
    for i in range(nA):
        var subs = _split_face_by_ssi_edges(work_a.faces[i], ssi_on_a[i], work.vertices, work.edges)
        var base_tag = a.face_tags[i] if i < len(a.face_tags) else Int32(i)
        var base_orig = a.face_origins[i] if i < len(a.face_origins) else ("A:" + String(i))
        for s in range(len(subs)):
            split_a.append(subs[s].copy())
            split_a_tags.append(base_tag)
            if len(subs) > 1:
                split_a_origins.append(base_orig + "/s" + String(s))
            else:
                split_a_origins.append(base_orig)
    for j in range(nB):
        var subs = _split_face_by_ssi_edges(work_a.faces[nA + j], ssi_on_b[j], work.vertices, work.edges)
        var base_tag = b.face_tags[j] if j < len(b.face_tags) else Int32(10000 + j)
        var base_orig = b.face_origins[j] if j < len(b.face_origins) else ("B:" + String(j))
        for s in range(len(subs)):
            split_b.append(subs[s].copy())
            split_b_tags.append(base_tag)
            if len(subs) > 1:
                split_b_origins.append(base_orig + "/s" + String(s))
            else:
                split_b_origins.append(base_orig)

    var total_split_faces = len(split_a) + len(split_b)

    # -----------------------------------------------------------------------
    # Stage 4: Exact GPU-Batched Classification, Boolean Truth Table & Merge
    # -----------------------------------------------------------------------
    var mesh_a = tessellate_trimmed_brep_watertight(a, 0.015)
    var mesh_b = tessellate_trimmed_brep_watertight(b, 0.015)

    var out_solid = TrimmedBRepSolid()
    out_solid.vertices = work.vertices.copy()
    out_solid.edges = work.edges.copy()

    var used_orient3d_gpu = False
    for i in range(len(split_a)):
        var cls = _classify_face_vs_solid(split_a[i], b, mesh_b, used_orient3d_gpu)
        var keep = False
        if op == BOOL_UNION:
            keep = (cls == CLASS_OUT or cls == CLASS_ON_SAME)
        elif op == BOOL_SUBTRACT:
            keep = (cls == CLASS_OUT or cls == CLASS_ON_OPP)
        elif op == BOOL_INTERSECT:
            keep = (cls == CLASS_IN or cls == CLASS_ON_SAME)
        if keep:
            out_solid.faces.append(split_a[i].copy())
            out_solid.face_tags.append(split_a_tags[i])
            out_solid.face_origins.append(split_a_origins[i])

    for j in range(len(split_b)):
        var cls = _classify_face_vs_solid(split_b[j], a, mesh_a, used_orient3d_gpu)
        var keep = False
        var flip = False
        if op == BOOL_UNION:
            keep = (cls == CLASS_OUT)
        elif op == BOOL_SUBTRACT:
            keep = (cls == CLASS_IN)
            flip = True
        elif op == BOOL_INTERSECT:
            keep = (cls == CLASS_IN)
        if keep:
            var f_keep = split_b[j].copy()
            if flip:
                f_keep.same_sense = not f_keep.same_sense
            out_solid.faces.append(f_keep^)
            out_solid.face_tags.append(split_b_tags[j])
            out_solid.face_origins.append(split_b_origins[j])

    used_gpu = used_gpu or used_orient3d_gpu

    # Unify coincident vertices & edges via `TopoBRep.unify_common_blocks` (`CommonBlock` invariant)
    var common_blocks_count = _unify_edges_with_topo_common_blocks(out_solid)

    # Merge adjacent coplanar Same-Domain faces
    var merged_sd = _merge_same_domain_planar_faces(out_solid)
    out_solid.ensure_face_metadata("bool")
    out_solid.recompute_aabbs()

    # Count unique active edges referenced by surviving faces
    var used_edge = List[Bool](length=len(out_solid.edges), fill=False)
    for fi in range(len(out_solid.faces)):
        for ci in range(len(out_solid.faces[fi].outer_loop.coedges)):
            used_edge[out_solid.faces[fi].outer_loop.coedges[ci].edge_id] = True
        for hi in range(len(out_solid.faces[fi].inner_loops)):
            for ci in range(len(out_solid.faces[fi].inner_loops[hi].coedges)):
                used_edge[out_solid.faces[fi].inner_loops[hi].coedges[ci].edge_id] = True
    var active_edges = 0
    for ei in range(len(used_edge)):
        if used_edge[ei]:
            active_edges += 1

    var report = BoolBooleanReport(
        used_gpu,
        len(cand_a),
        ssi_curves_found,
        max_ssi_residual,
        total_split_faces,
        common_blocks_count,
        merged_sd,
        len(out_solid.faces),
        active_edges,
    )
    return (out_solid^, report)


# ============================================================================
# 9. N-Solid General Fuse & Cell Decomposition (`brep_cells_builder_v6`)
#    (OpenCASCADE `BOPAlgo_CellsBuilder` Parity)
# ============================================================================


struct CellSolidV6(Copyable, Movable):
    """Single pairwise-disjoint watertight elementary cell from `brep_cells_builder_v6`."""
    var solid: TrimmedBRepSolid
    var membership_mask: UInt64
    var volume: Float64
    var open_edges: Int
    var non_manifold_edges: Int

    def __init__(
        out self,
        solid: TrimmedBRepSolid,
        membership_mask: UInt64,
        volume: Float64,
        open_edges: Int,
        non_manifold_edges: Int,
    ):
        self.solid = solid.copy()
        self.membership_mask = membership_mask
        self.volume = volume
        self.open_edges = open_edges
        self.non_manifold_edges = non_manifold_edges

    def __init__(out self, *, copy: Self):
        self.solid = copy.solid.copy()
        self.membership_mask = copy.membership_mask
        self.volume = copy.volume
        self.open_edges = copy.open_edges
        self.non_manifold_edges = copy.non_manifold_edges


struct CellsBuilderResult(Copyable, Movable):
    """Complete N-solid partition output of `brep_cells_builder_v6` (OCCT `BOPAlgo_CellsBuilder`)."""
    var cells: List[CellSolidV6]
    var n_inputs: Int
    var used_gpu: Bool
    var total_volume: Float64
    var ok: Bool

    def __init__(out self):
        self.cells = List[CellSolidV6]()
        self.n_inputs = 0
        self.used_gpu = False
        self.total_volume = 0.0
        self.ok = True

    def __init__(out self, *, copy: Self):
        self.cells = copy.cells.copy()
        self.n_inputs = copy.n_inputs
        self.used_gpu = copy.used_gpu
        self.total_volume = copy.total_volume
        self.ok = copy.ok


@always_inline
def _popcount_u64(mask_in: UInt64) -> Int:
    var m = mask_in
    var cnt = 0
    while m != UInt64(0):
        m = m & (m - UInt64(1))
        cnt += 1
    return cnt


def _solid_aabb_overlaps(
    a: TrimmedBRepSolid, b: TrimmedBRepSolid, pad: Float64 = 1.0e-4
) -> Bool:
    if len(a.faces) == 0 or len(b.faces) == 0:
        return False
    if a.aabb_max.x + pad < b.aabb_min.x or b.aabb_max.x + pad < a.aabb_min.x:
        return False
    if a.aabb_max.y + pad < b.aabb_min.y or b.aabb_max.y + pad < a.aabb_min.y:
        return False
    if a.aabb_max.z + pad < b.aabb_min.z or b.aabb_max.z + pad < a.aabb_min.z:
        return False
    return True


def brep_cells_builder_v6(
    solids: List[TrimmedBRepSolid], use_gpu: Bool = True
) raises -> CellsBuilderResult:
    """Decompose `N` solids (`2 <= N <= 64`) into pairwise-disjoint watertight elementary cells.

    Each output cell carries its exact `membership_mask: UInt64` (bit `k == 1` iff the cell lies
    inside input solid `k`), exact `volume`, and watertight audit (`open_edges == 0`,
    `non_manifold_edges == 0`). Uses MAX 26.8 GPU LBVH broad-phase culling (`broadphase_aabb_pairs_gpu`)
    to skip non-overlapping solid/cell pairs and exact `brep_boolean_curved` partition splitting.
    """
    var result = CellsBuilderResult()
    var n = len(solids)
    result.n_inputs = n
    if n == 0 or n > 64:
        result.ok = (n == 0)
        return result^

    # Ensure every input solid has up-to-date face & solid AABBs
    var inputs = List[TrimmedBRepSolid]()
    for i in range(n):
        var s = solids[i].copy()
        if len(s.face_aabbs) != len(s.faces):
            s.recompute_aabbs()
        inputs.append(s^)

    var cell_chord_tol = 0.008
    var min_cell_vol = 1.0e-9

    if n == 1:
        var m0 = tessellate_trimmed_brep_watertight(inputs[0], cell_chord_tol)
        if m0.volume > min_cell_vol:
            result.cells.append(
                CellSolidV6(inputs[0], UInt64(1), m0.volume, m0.open_edges, m0.non_manifold_edges)
            )
            result.total_volume = m0.volume
            result.ok = (m0.open_edges == 0 and m0.non_manifold_edges == 0)
        else:
            result.ok = False
        return result^

    # Global solid-solid AABB broad-phase (MAX 26.8 GPU LBVH when `use_gpu == True`)
    var used_gpu = False
    var solid_overlaps = List[Bool](length=n * n, fill=False)
    var pad_f32 = Float32(1.0e-3)
    if use_gpu:
        var s_aabb = List[Float32]()
        for i in range(n):
            var s = inputs[i].copy()
            s_aabb.append(Float32(s.aabb_min.x) - pad_f32)
            s_aabb.append(Float32(s.aabb_min.y) - pad_f32)
            s_aabb.append(Float32(s.aabb_min.z) - pad_f32)
            s_aabb.append(Float32(s.aabb_max.x) + pad_f32)
            s_aabb.append(Float32(s.aabb_max.y) + pad_f32)
            s_aabb.append(Float32(s.aabb_max.z) + pad_f32)
        var bp_s = broadphase_aabb_pairs_gpu(s_aabb, n, 64, False)
        if bp_s[0]:
            used_gpu = True
        var pairs_s = bp_s[2].copy()
        var p_idx = 0
        while p_idx + 1 < len(pairs_s):
            var ia = Int(pairs_s[p_idx])
            var ib = Int(pairs_s[p_idx + 1])
            if ia >= 0 and ia < n and ib >= 0 and ib < n and ia != ib:
                solid_overlaps[ia * n + ib] = True
                solid_overlaps[ib * n + ia] = True
            p_idx += 2
    else:
        for i in range(n):
            for j in range(i + 1, n):
                if _solid_aabb_overlaps(inputs[i], inputs[j], 1.0e-3):
                    solid_overlaps[i * n + j] = True
                    solid_overlaps[j * n + i] = True

    # Initialize cell partition with S_0 (mask = 1 << 0)
    var cells = List[CellSolidV6]()
    var m0 = tessellate_trimmed_brep_watertight(inputs[0], cell_chord_tol)
    if m0.volume > min_cell_vol:
        cells.append(
            CellSolidV6(inputs[0], UInt64(1), m0.volume, m0.open_edges, m0.non_manifold_edges)
        )

    # Iteratively partition existing cells against each incoming solid S_k and add residual S_k - U_{j<k} S_j
    for k in range(1, n):
        var bit_k = UInt64(1) << UInt64(k)
        var sk = inputs[k].copy()
        var m_cells = len(cells)

        # Broad-phase culling of existing cells against S_k
        var cell_hits = List[Bool](length=m_cells, fill=False)
        if m_cells > 0:
            if use_gpu:
                var c_aabb = List[Float32]()
                for ci in range(m_cells):
                    var cs = cells[ci].solid.copy()
                    c_aabb.append(Float32(cs.aabb_min.x) - pad_f32)
                    c_aabb.append(Float32(cs.aabb_min.y) - pad_f32)
                    c_aabb.append(Float32(cs.aabb_min.z) - pad_f32)
                    c_aabb.append(Float32(cs.aabb_max.x) + pad_f32)
                    c_aabb.append(Float32(cs.aabb_max.y) + pad_f32)
                    c_aabb.append(Float32(cs.aabb_max.z) + pad_f32)
                c_aabb.append(Float32(sk.aabb_min.x) - pad_f32)
                c_aabb.append(Float32(sk.aabb_min.y) - pad_f32)
                c_aabb.append(Float32(sk.aabb_min.z) - pad_f32)
                c_aabb.append(Float32(sk.aabb_max.x) + pad_f32)
                c_aabb.append(Float32(sk.aabb_max.y) + pad_f32)
                c_aabb.append(Float32(sk.aabb_max.z) + pad_f32)
                var bp_c = broadphase_aabb_pairs_gpu(c_aabb, m_cells + 1, 64, False)
                if bp_c[0]:
                    used_gpu = True
                var pairs_c = bp_c[2].copy()
                var p_idx = 0
                while p_idx + 1 < len(pairs_c):
                    var ia = Int(pairs_c[p_idx])
                    var ib = Int(pairs_c[p_idx + 1])
                    if ia == m_cells and ib >= 0 and ib < m_cells:
                        cell_hits[ib] = True
                    elif ib == m_cells and ia >= 0 and ia < m_cells:
                        cell_hits[ia] = True
                    p_idx += 2
            else:
                for ci in range(m_cells):
                    if _solid_aabb_overlaps(cells[ci].solid, sk, 1.0e-3):
                        cell_hits[ci] = True

        var next_cells = List[CellSolidV6]()
        for ci in range(m_cells):
            if not cell_hits[ci]:
                next_cells.append(cells[ci].copy())
                continue

            var c_solid = cells[ci].solid.copy()
            var c_mask = cells[ci].membership_mask

            # Inside piece: C n S_k (mask | bit_k)
            var res_in = brep_boolean_curved(c_solid, sk, BOOL_INTERSECT)
            if use_gpu and res_in[1].used_gpu:
                used_gpu = True
            if len(res_in[0].faces) > 0:
                var m_in = tessellate_trimmed_brep_watertight(res_in[0], cell_chord_tol)
                if m_in.volume > min_cell_vol:
                    next_cells.append(
                        CellSolidV6(
                            res_in[0],
                            c_mask | bit_k,
                            m_in.volume,
                            m_in.open_edges,
                            m_in.non_manifold_edges,
                        )
                    )

            # Outside piece: C - S_k (same mask)
            var res_out = brep_boolean_curved(c_solid, sk, BOOL_SUBTRACT)
            if use_gpu and res_out[1].used_gpu:
                used_gpu = True
            if len(res_out[0].faces) > 0:
                var m_out = tessellate_trimmed_brep_watertight(res_out[0], cell_chord_tol)
                if m_out.volume > min_cell_vol:
                    next_cells.append(
                        CellSolidV6(
                            res_out[0],
                            c_mask,
                            m_out.volume,
                            m_out.open_edges,
                            m_out.non_manifold_edges,
                        )
                    )

        # Residual piece belonging solely to S_k: S_k - U_{j < k} S_j (mask = bit_k)
        var rem = sk.copy()
        var rem_alive = len(rem.faces) > 0
        for j in range(k):
            if not rem_alive:
                break
            if not solid_overlaps[j * n + k]:
                continue
            if not _solid_aabb_overlaps(rem, inputs[j], 1.0e-3):
                continue
            var res_sub = brep_boolean_curved(rem, inputs[j], BOOL_SUBTRACT)
            if use_gpu and res_sub[1].used_gpu:
                used_gpu = True
            rem = res_sub[0].copy()
            if len(rem.faces) == 0:
                rem_alive = False
        if rem_alive and len(rem.faces) > 0:
            var m_rem = tessellate_trimmed_brep_watertight(rem, cell_chord_tol)
            if m_rem.volume > min_cell_vol:
                next_cells.append(
                    CellSolidV6(rem, bit_k, m_rem.volume, m_rem.open_edges, m_rem.non_manifold_edges)
                )

        cells = next_cells^

    var tot_vol: Float64 = 0.0
    var all_ok = len(cells) > 0
    for i in range(len(cells)):
        tot_vol += cells[i].volume
        if (
            cells[i].open_edges != 0
            or cells[i].non_manifold_edges != 0
            or cells[i].volume <= min_cell_vol
        ):
            all_ok = False

    result.cells = cells^
    result.used_gpu = used_gpu
    result.total_volume = tot_vol
    result.ok = all_ok
    return result^


def cells_select_by_mask(
    res: CellsBuilderResult, exact_mask: UInt64
) -> List[TrimmedBRepSolid]:
    """O(1)-per-cell selection of elementary cells matching `exact_mask`."""
    var selected = List[TrimmedBRepSolid]()
    for i in range(len(res.cells)):
        if res.cells[i].membership_mask == exact_mask:
            selected.append(res.cells[i].solid.copy())
    return selected^


def cells_select_union(res: CellsBuilderResult) -> List[TrimmedBRepSolid]:
    """Select all non-empty elementary cells (exact union `S_0 U S_1 U ... U S_{N-1}`)."""
    var selected = List[TrimmedBRepSolid]()
    for i in range(len(res.cells)):
        if res.cells[i].volume > 1.0e-9:
            selected.append(res.cells[i].solid.copy())
    return selected^


def cells_select_intersection(res: CellsBuilderResult) -> List[TrimmedBRepSolid]:
    """Select the common intersection cell (`mask == (1 << n_inputs) - 1`)."""
    var selected = List[TrimmedBRepSolid]()
    if res.n_inputs <= 0 or res.n_inputs > 64:
        return selected^
    var full_mask: UInt64
    if res.n_inputs == 64:
        full_mask = ~UInt64(0)
    else:
        full_mask = (UInt64(1) << UInt64(res.n_inputs)) - UInt64(1)
    for i in range(len(res.cells)):
        if res.cells[i].membership_mask == full_mask:
            selected.append(res.cells[i].solid.copy())
    return selected^


def cells_select_xor(res: CellsBuilderResult) -> List[TrimmedBRepSolid]:
    """Odd-parity symmetric difference XOR: selects cells belonging to an odd number of input solids."""
    var selected = List[TrimmedBRepSolid]()
    for i in range(len(res.cells)):
        if (_popcount_u64(res.cells[i].membership_mask) & 1) == 1:
            selected.append(res.cells[i].solid.copy())
    return selected^


def cells_total_volume(
    cells: List[TrimmedBRepSolid], chord_tol: Float64 = 0.008
) -> Float64:
    """Compute total exact watertight volume across a selected list of disjoint cell solids."""
    var total: Float64 = 0.0
    for i in range(len(cells)):
        var mesh = tessellate_trimmed_brep_watertight(cells[i], chord_tol)
        total += mesh.volume
    return total
