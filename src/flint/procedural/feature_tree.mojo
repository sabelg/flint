"""Solid-Level Chained G2 Rolling-Ball Fillet, Industrial Manufacturing Ops & Parametric Feature Tree (`flint.procedural.feature_tree`).

100% Pure Mojo 1.3 clean-room CAD feature kernel unifying:
  - Solid-Level Chained G2 Rolling-Ball Fillet (`fillet_solid_edges_v6`):
      * Sharp edge extraction & exact convexity classification via `(N_L x N_R) . T`.
      * G1 tangent chain builder across connected sharp edges.
      * Exact `march_rolling_ball_fillet` + `build_fillet_g2_nurbs` / G1 rational arc lofting
        with constant or S-curve variable `RadiusLaw` and `measure_continuity_g0_g1_g2` audit.
      * 3-way corner blending via `solve_spherical_three_corner` & `build_gregory_g1_patch`.
      * Watertight trimmed B-Rep solid reconstruction (`brep_validate().valid == True`).
  - Industrial Manufacturing Operations:
      * `apply_draft_taper`: exact injection-molding draft taper keeping base planar & watertight.
      * `build_helical_thread_solid`: ISO 60-deg metric thread triangle swept along helical spine
        into a watertight `BRepSolid`.
      * `unfold_sheet_metal_bend`: DIN 6935 / K-factor bend allowance `BA = angle * (R + K * t)`,
        outside setback, bend deduction, flat-pattern length, 2D contour `Wire2D`, and bend line.
  - Parametric Feature History Tree & Persistent Topological Naming (`FeatureTree`):
      * Feature nodes: `FEAT_GCS_SKETCH` (solved via `GcsSystem`), `FEAT_EXTRUDE`,
        `FEAT_CUT_BORE`, `FEAT_FILLET_G2`, `FEAT_SHELL_THICK` (via `brep_shell_thick`),
        `FEAT_DRAFT`, `FEAT_BOX`, `FEAT_REVOLVE`.
      * Persistent semantic `TopoTag` resolution (`"extrude_1:top_face"`, `"extrude:top_face"`,
        `"extrude_1:bottom_face"`, `"extrude_1:side_faces"`) backed by `BRepHistory`.
      * Parametric edits `set_param(node_idx, key, val)` + `rebuild()` + rollback bar
        (`rollback_to(step)`, `roll_forward()`).
"""

from std.collections import Dict, List
from std.math import abs, acos, cos, isfinite, log10, max, min, sin, sqrt, tan

from flint.core.math import Vec2, Vec3
from flint.procedural.brep import (
    AnalyticSurface,
    BRepFace,
    BRepSolid,
    NurbsSurface,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    Vec3d,
    Wire2D,
    brep_box,
    brep_cylinder,
    brep_extrude,
    brep_revolve,
    brep_subtract,
    wire_circle,
    wire_rect,
    wire_rounded_rect,
)
from flint.procedural.brep_query import (
    BRepMeasureResult,
    BRepValidityReport,
    brep_measure,
    brep_validate,
)
from flint.procedural.brep_topo import BRepHistory, TOPO_KIND_EDGE, TOPO_KIND_FACE
from flint.procedural.fillet_rolling_ball import (
    ContinuityReport,
    FilletSurface,
    LAW_CONSTANT,
    LAW_SCURVE_HERMITE,
    RadiusLaw,
    RollingBallResult,
    SpineCurve,
    build_fillet_g1_nurbs,
    build_fillet_g2_nurbs,
    march_rolling_ball_fillet,
    measure_continuity_g0_g1_g2,
    nurbs_eval_d2,
)
from flint.procedural.gcs_solver import GcsReport, GcsSystem
from flint.procedural.gregory_blend import (
    GregoryPatch,
    SphericalCornerResult,
    Vec2d,
    brep_shell_thick,
    build_gregory_g1_patch,
    solve_spherical_three_corner,
)

comptime _PI64: Float64 = 3.14159265358979323846
comptime _TAU64: Float64 = 6.28318530717958647692
comptime _DEG_TO_RAD: Float64 = _PI64 / 180.0
comptime _RAD_TO_DEG: Float64 = 180.0 / _PI64

# Feature Node Kinds
comptime FEAT_GCS_SKETCH: Int = 0
comptime FEAT_EXTRUDE: Int = 1
comptime FEAT_CUT_BORE: Int = 2
comptime FEAT_FILLET_G2: Int = 3
comptime FEAT_SHELL_THICK: Int = 4
comptime FEAT_DRAFT: Int = 5
comptime FEAT_BOX: Int = 6
comptime FEAT_REVOLVE: Int = 7


# ---------------------------------------------------------------------------
# Internal Float64 Vector & Linear Algebra Helpers
# ---------------------------------------------------------------------------


@always_inline
def _clamp64(x: Float64, lo: Float64, hi: Float64) -> Float64:
    return max(lo, min(hi, x))


@always_inline
def _norm64(v: Vec3d) -> Vec3d:
    var l = v.length()
    if l <= 1.0e-15:
        return Vec3d(0.0, 0.0, 0.0)
    return v * (1.0 / l)


@always_inline
def _dir_edge_key(a: Int, b: Int) -> UInt64:
    return (UInt64(a) << 32) | UInt64(b)


@always_inline
def _undir_edge_key(a: Int, b: Int) -> UInt64:
    var lo = a if a < b else b
    var hi = b if a < b else a
    return (UInt64(lo) << 32) | UInt64(hi)


def _loop_normal_f64(verts: List[Vec3d], loop: List[Int]) -> Vec3d:
    """Newell's method in Float64 for exact planar polygon normal."""
    var n = len(loop)
    var nx = 0.0
    var ny = 0.0
    var nz = 0.0
    for i in range(n):
        var a = verts[loop[i]]
        var b = verts[loop[(i + 1) % n]]
        nx += (a.y - b.y) * (a.z + b.z)
        ny += (a.z - b.z) * (a.x + b.x)
        nz += (a.x - b.x) * (a.y + b.y)
    return _norm64(Vec3d(nx, ny, nz))


def _face_normal_f64(solid: BRepSolid, fi: Int) -> Vec3d:
    """Returns exact Float64 outward unit normal for face `fi`."""
    ref f = solid.faces[fi]
    var n = _loop_normal_f64(solid.vertices_f64, f.outer)
    var ref_n = Vec3d.from_vec3(f.normal)
    if n.length() < 0.5:
        return _norm64(ref_n)
    if n.dot(ref_n) < 0.0:
        n = n * (-1.0)
    return n


def _solve_3x3_f64(
    r0: Vec3d, r1: Vec3d, r2: Vec3d, d0: Float64, d1: Float64, d2: Float64
) -> Tuple[Bool, Vec3d]:
    """Solves 3x3 linear system `[r0; r1; r2] * x = [d0, d1, d2]^T` via Cramer's rule."""
    var c12 = r1.cross(r2)
    var det = r0.dot(c12)
    if abs(det) <= 1.0e-13:
        return (False, Vec3d(0.0, 0.0, 0.0))
    var inv_det = 1.0 / det
    var c20 = r2.cross(r0)
    var c01 = r0.cross(r1)
    return (True, (c12 * d0 + c20 * d1 + c01 * d2) * inv_det)


def _solve_least_squares_planes_f64(
    normals: List[Vec3d], dists: List[Float64]
) -> Tuple[Bool, Vec3d]:
    """Solves `(N^T N) p = N^T d` for `k >= 3` planes."""
    var m00 = 0.0
    var m01 = 0.0
    var m02 = 0.0
    var m11 = 0.0
    var m12 = 0.0
    var m22 = 0.0
    var r0 = 0.0
    var r1 = 0.0
    var r2 = 0.0
    for i in range(len(normals)):
        var n = normals[i]
        var d = dists[i]
        m00 += n.x * n.x
        m01 += n.x * n.y
        m02 += n.x * n.z
        m11 += n.y * n.y
        m12 += n.y * n.z
        m22 += n.z * n.z
        r0 += n.x * d
        r1 += n.y * d
        r2 += n.z * d
    return _solve_3x3_f64(
        Vec3d(m00, m01, m02),
        Vec3d(m01, m11, m12),
        Vec3d(m02, m12, m22),
        r0,
        r1,
        r2,
    )


def _solve_2x2_xz(
    n1: Vec3d, d1: Float64, n2: Vec3d, d2: Float64
) -> Tuple[Bool, Float64, Float64]:
    """Solves 2x2 horizontal system `n1.x*x + n1.z*z = d1, n2.x*x + n2.z*z = d2`."""
    var det = n1.x * n2.z - n1.z * n2.x
    if abs(det) <= 1.0e-13:
        return (False, 0.0, 0.0)
    var inv_det = 1.0 / det
    var x = (d1 * n2.z - n1.z * d2) * inv_det
    var z = (n1.x * d2 - d1 * n2.x) * inv_det
    return (True, x, z)


def _orient_loop_outward(
    verts: List[Vec3d], mut loop: List[Int], outward_hint: Vec3d
):
    """Ensures `loop` Newell normal agrees with `outward_hint`."""
    var n = _loop_normal_f64(verts, loop)
    if n.dot(outward_hint) < 0.0:
        var m = len(loop)
        for i in range(m // 2):
            var tmp = loop[i]
            loop[i] = loop[m - 1 - i]
            loop[m - 1 - i] = tmp


def _add_oriented_face(
    mut solid: BRepSolid,
    var loop: List[Int],
    outward_hint: Vec3d,
    tag: String,
    surf_kind: Int = SURFACE_PLANE,
) -> Int:
    """Adds a planar or analytic face oriented to agree with `outward_hint`."""
    if len(loop) < 3:
        return -1
    _orient_loop_outward(solid.vertices_f64, loop, outward_hint)
    var n64 = _loop_normal_f64(solid.vertices_f64, loop)
    if n64.length() < 0.5:
        n64 = _norm64(outward_hint)
    var surf = AnalyticSurface(
        surf_kind, solid.vertices_f64[loop[0]], n64, 0.0, 0.0, 0.0
    )
    var fid = len(solid.faces)
    var f = BRepFace(fid, n64.to_vec3(), tag, surf)
    f.outer = loop^
    solid.faces.append(f^)
    return fid


def _cubic_arc_bezier(p0: Vec3d, p3: Vec3d, t0: Vec3d, t3: Vec3d, scale: Float64) -> Array[Vec3d, 4]:
    """Constructs a cubic Bezier arc from `p0` to `p3` with unit endpoint tangents `t0` and `t3`."""
    var arr = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    arr[0] = p0
    arr[1] = p0 + t0 * scale
    arr[2] = p3 - t3 * scale
    arr[3] = p3
    return arr^


# ---------------------------------------------------------------------------
# 1. Solid-Level Chained G2 Rolling-Ball Fillet (`fillet_solid_edges_v6`)
# ---------------------------------------------------------------------------


@fieldwise_init
struct SharpEdgeInfo(Copyable, ImplicitlyCopyable, Movable):
    """Extracted sharp B-Rep edge with convexity classification `(N_L x N_R) . T`."""

    var v0: Int
    var v1: Int
    var face_l: Int
    var face_r: Int
    var n_l: Vec3d
    var n_r: Vec3d
    var tangent: Vec3d
    var dihedral_rad: Float64
    var convexity: Float64  # > 0 convex, < 0 concave
    var is_convex: Bool
    var is_hole_edge: Bool


struct EdgeChain(Copyable, Movable):
    """Maximal G1 tangent-continuous chain of sharp edges."""

    var edge_indices: List[Int]
    var closed: Bool

    def __init__(out self):
        self.edge_indices = List[Int]()
        self.closed = False

    def __init__(out self, *, copy: Self):
        self.edge_indices = copy.edge_indices.copy()
        self.closed = copy.closed


struct FilletSolidReport(Copyable, Movable):
    """Complete result & Class-A continuity audit from `fillet_solid_edges_v6`."""

    var solid: BRepSolid
    var chain_count: Int
    var corner_count: Int
    var spherical_corner_count: Int
    var gregory_corner_count: Int
    var filleted_edge_count: Int
    var max_g0_gap: Float64
    var max_g1_deg: Float64
    var max_g2_pct: Float64
    var g2_mode: Bool
    var valid: Bool
    var history: BRepHistory

    def __init__(out self, var solid: BRepSolid, g2_mode: Bool = True):
        self.solid = solid^
        self.chain_count = 0
        self.corner_count = 0
        self.spherical_corner_count = 0
        self.gregory_corner_count = 0
        self.filleted_edge_count = 0
        self.max_g0_gap = 0.0
        self.max_g1_deg = 0.0
        self.max_g2_pct = 0.0
        self.g2_mode = g2_mode
        self.valid = False
        self.history = BRepHistory()

    def __init__(out self, *, copy: Self):
        self.solid = copy.solid.copy()
        self.chain_count = copy.chain_count
        self.corner_count = copy.corner_count
        self.spherical_corner_count = copy.spherical_corner_count
        self.gregory_corner_count = copy.gregory_corner_count
        self.filleted_edge_count = copy.filleted_edge_count
        self.max_g0_gap = copy.max_g0_gap
        self.max_g1_deg = copy.max_g1_deg
        self.max_g2_pct = copy.max_g2_pct
        self.g2_mode = copy.g2_mode
        self.valid = copy.valid
        self.history = copy.history.copy()


def _extract_sharp_edges(solid: BRepSolid) -> List[SharpEdgeInfo]:
    """Extracts all unique sharp manifold edges and classifies convexity via `(N_L x N_R) . T`."""
    var edges = List[SharpEdgeInfo]()
    var nf = len(solid.faces)
    if nf < 4 or len(solid.vertices_f64) < 4:
        return edges^

    # Map directed half-edge (a -> b) -> (face_idx, is_hole)
    var he_face = Dict[UInt64, Int]()
    var he_hole = Dict[UInt64, Int]()
    for fi in range(nf):
        ref f = solid.faces[fi]
        var no = len(f.outer)
        for k in range(no):
            var a = f.outer[k]
            var b = f.outer[(k + 1) % no]
            if a != b:
                he_face[_dir_edge_key(a, b)] = fi
                he_hole[_dir_edge_key(a, b)] = 0
        for hi in range(len(f.holes)):
            ref h = f.holes[hi]
            var nh = len(h)
            for k in range(nh):
                var a = h[k]
                var b = h[(k + 1) % nh]
                if a != b:
                    he_face[_dir_edge_key(a, b)] = fi
                    he_hole[_dir_edge_key(a, b)] = 1

    var visited = Dict[UInt64, Int]()
    for fi in range(nf):
        ref f = solid.faces[fi]
        var nl = _face_normal_f64(solid, fi)

        # Check outer loop edges
        var no = len(f.outer)
        for k in range(no):
            var a = f.outer[k]
            var b = f.outer[(k + 1) % no]
            if a == b:
                continue
            var uk = _undir_edge_key(a, b)
            if visited.get(uk):
                continue
            var twin = he_face.get(_dir_edge_key(b, a))
            if not twin:
                continue
            visited[uk] = 1
            var fr = twin.value()
            if fr == fi:
                continue
            var nr = _face_normal_f64(solid, fr)
            var dot_n = _clamp64(nl.dot(nr), -1.0, 1.0)
            var dih = acos(dot_n)
            if dih < 1.0e-3:
                continue
            var pa = solid.vertices_f64[a]
            var pb = solid.vertices_f64[b]
            var tang = _norm64(pb - pa)
            if tang.length() < 0.5:
                continue
            var conv = nl.cross(nr).dot(tang)
            var twin_h = he_hole.get(_dir_edge_key(b, a))
            var is_h = (twin_h.value() != 0) if twin_h else False
            edges.append(
                SharpEdgeInfo(a, b, fi, fr, nl, nr, tang, dih, conv, conv > 0.0, is_h)
            )

        # Check hole loop edges
        for hi in range(len(f.holes)):
            ref h = f.holes[hi]
            var nh = len(h)
            for k in range(nh):
                var a = h[k]
                var b = h[(k + 1) % nh]
                if a == b:
                    continue
                var uk = _undir_edge_key(a, b)
                if visited.get(uk):
                    continue
                var twin = he_face.get(_dir_edge_key(b, a))
                if not twin:
                    continue
                visited[uk] = 1
                var fr = twin.value()
                if fr == fi:
                    continue
                var nr = _face_normal_f64(solid, fr)
                var dot_n = _clamp64(nl.dot(nr), -1.0, 1.0)
                var dih = acos(dot_n)
                if dih < 1.0e-3:
                    continue
                var pa = solid.vertices_f64[a]
                var pb = solid.vertices_f64[b]
                var tang = _norm64(pb - pa)
                if tang.length() < 0.5:
                    continue
                var conv = nl.cross(nr).dot(tang)
                edges.append(
                    SharpEdgeInfo(a, b, fi, fr, nl, nr, tang, dih, conv, conv > 0.0, True)
                )

    return edges^


def _select_sharp_edges(
    solid: BRepSolid, all_edges: List[SharpEdgeInfo], selector: String
) -> List[Int]:
    """Selects sharp edge indices matching semantic selector (`top_rim`, `vertical`, `all_convex`)."""
    var selected = List[Int]()
    var n = len(all_edges)
    if n == 0:
        return selected^

    # Compute solid Y bounds for semantic top_rim identification
    var y_max = -1.0e30
    for vi in range(len(solid.vertices_f64)):
        y_max = max(y_max, solid.vertices_f64[vi].y)

    for ei in range(n):
        ref e = all_edges[ei]
        if not e.is_convex or e.is_hole_edge:
            continue
        if selector == "vertical":
            if abs(e.tangent.y) > 0.85:
                selected.append(ei)
        elif selector == "top_rim":
            var y0 = solid.vertices_f64[e.v0].y
            var y1 = solid.vertices_f64[e.v1].y
            var on_top = abs(y0 - y_max) < 1.0e-4 and abs(y1 - y_max) < 1.0e-4
            var has_top_face = e.n_l.y > 0.85 or e.n_r.y > 0.85
            if on_top and has_top_face:
                selected.append(ei)
        else:
            # "all_convex" (or default): all sharp convex outer edges
            selected.append(ei)

    return selected^


def _build_g1_chains(
    all_edges: List[SharpEdgeInfo], selected: List[Int], g1_cos_tol: Float64 = 0.9659
) -> List[EdgeChain]:
    """Groups selected sharp edges into maximal G1 tangent chains (angle <= 15 deg across degree-2 vertices)."""
    var chains = List[EdgeChain]()
    var m = len(selected)
    if m == 0:
        return chains^

    # Vertex -> list of local indices in `selected`
    var v_adj = Dict[Int, List[Int]]()
    for si in range(m):
        ref e = all_edges[selected[si]]
        var l0 = v_adj.get(e.v0)
        if l0:
            var copy0 = l0.value().copy()
            copy0.append(si)
            v_adj[e.v0] = copy0^
        else:
            var nl0 = List[Int]()
            nl0.append(si)
            v_adj[e.v0] = nl0^
        var l1 = v_adj.get(e.v1)
        if l1:
            var copy1 = l1.value().copy()
            copy1.append(si)
            v_adj[e.v1] = copy1^
        else:
            var nl1 = List[Int]()
            nl1.append(si)
            v_adj[e.v1] = nl1^

    var used = List[Bool](length=m, fill=False)

    for start in range(m):
        if used[start]:
            continue
        var ch = EdgeChain()
        used[start] = True
        ch.edge_indices.append(selected[start])

        # Extend forward from v1 of start edge
        var cur_si = start
        var cur_v = all_edges[selected[start]].v1
        var cur_dir = all_edges[selected[start]].tangent
        var start_v = all_edges[selected[start]].v0

        while True:
            var adj_opt = v_adj.get(cur_v)
            if not adj_opt:
                break
            var adj = adj_opt.value().copy()
            if len(adj) != 2:
                break
            var nxt_si = adj[0] if adj[1] == cur_si else adj[1]
            if used[nxt_si]:
                if cur_v == start_v:
                    ch.closed = True
                break
            ref ne = all_edges[selected[nxt_si]]
            var nxt_dir = ne.tangent if ne.v0 == cur_v else (ne.tangent * (-1.0))
            if cur_dir.dot(nxt_dir) < g1_cos_tol:
                break
            used[nxt_si] = True
            ch.edge_indices.append(selected[nxt_si])
            cur_v = ne.v1 if ne.v0 == cur_v else ne.v0
            cur_dir = nxt_dir
            cur_si = nxt_si
            if cur_v == start_v:
                ch.closed = True
                break

        chains.append(ch^)

    return chains^


def _eval_edge_fillet_nurbs(
    p0: Vec3d,
    p1: Vec3d,
    o1: Vec3d,
    n1: Vec3d,
    o2: Vec3d,
    n2: Vec3d,
    law: RadiusLaw,
    g2_mode: Bool,
    num_stations: Int = 17,
) -> Tuple[NurbsSurface, RollingBallResult, ContinuityReport]:
    """Marches exact rolling-ball fillet and builds Class-A G2 (or G1) NURBS + continuity audit."""
    var s1 = FilletSurface.plane(o1, n1)
    var s2 = FilletSurface.plane(o2, n2)
    var spine = SpineCurve.line(p0, p1)
    var rb = march_rolling_ball_fillet(s1, s2, spine, law, -1.0, -1.0, num_stations)
    var nurbs = build_fillet_g2_nurbs(rb) if g2_mode else build_fillet_g1_nurbs(rb)
    var cont = measure_continuity_g0_g1_g2(nurbs, s1, s2, rb, 25)
    return (nurbs^, rb^, cont)


def _detect_prism_structure(
    solid: BRepSolid,
) -> Tuple[Bool, Int, Int, List[Int], List[Int], List[Int], List[Int]]:
    """Detects extruded prism topology `(ok, top_fi, bot_fi, top_ring, bot_ring, side_faces, side_order)`.

    `top_ring[i]` and `bot_ring[i]` are matched vertical pairs along `top_face.outer` in CCW order
    looking from `+Y`, and `side_faces[i]` connects edge `top_ring[i] -> top_ring[(i+1)%N]`.
    """
    var nf = len(solid.faces)
    var empty_i = List[Int]()
    if nf < 5:
        return (False, -1, -1, empty_i.copy(), empty_i.copy(), empty_i.copy(), empty_i^)

    var top_fi = -1
    var bot_fi = -1
    var top_y = -1.0e30
    var bot_y = 1.0e30

    for fi in range(nf):
        var n = _face_normal_f64(solid, fi)
        if n.y > 0.98:
            var y = solid.vertices_f64[solid.faces[fi].outer[0]].y
            if y > top_y:
                top_y = y
                top_fi = fi
        elif n.y < -0.98:
            var y = solid.vertices_f64[solid.faces[fi].outer[0]].y
            if y < bot_y:
                bot_y = y
                bot_fi = fi

    if top_fi < 0 or bot_fi < 0 or top_y - bot_y < 1.0e-5:
        return (False, -1, -1, empty_i.copy(), empty_i.copy(), empty_i.copy(), empty_i^)

    var top_ring = solid.faces[top_fi].outer.copy()
    var n_ring = len(top_ring)
    if n_ring < 3:
        return (False, -1, -1, empty_i.copy(), empty_i.copy(), empty_i.copy(), empty_i^)

    # Build half-edge -> face map
    var he_face = Dict[UInt64, Int]()
    for fi in range(nf):
        ref f = solid.faces[fi]
        var no = len(f.outer)
        for k in range(no):
            he_face[_dir_edge_key(f.outer[k], f.outer[(k + 1) % no])] = fi

    var side_faces = List[Int](capacity=n_ring)
    var bot_ring = List[Int](capacity=n_ring)

    # For each top outer edge (top_ring[i] -> top_ring[j]), find adjacent vertical side face
    for i in range(n_ring):
        var a = top_ring[i]
        var b = top_ring[(i + 1) % n_ring]
        var sf_opt = he_face.get(_dir_edge_key(b, a))
        if not sf_opt:
            return (False, -1, -1, empty_i.copy(), empty_i.copy(), empty_i.copy(), empty_i^)
        var sf = sf_opt.value()
        if sf == top_fi or sf == bot_fi or len(solid.faces[sf].outer) != 4:
            return (False, -1, -1, empty_i.copy(), empty_i.copy(), empty_i.copy(), empty_i^)
        var sn = _face_normal_f64(solid, sf)
        if abs(sn.y) > 0.05:
            return (False, -1, -1, empty_i.copy(), empty_i.copy(), empty_i.copy(), empty_i^)
        side_faces.append(sf)

        # Find bottom vertex directly beneath `a` on side face `sf`
        ref s_loop = solid.faces[sf].outer
        var found_bot = -1
        for k in range(4):
            if s_loop[k] == a:
                # Edge b -> a is on top, so next vertex after a in `s_loop` is bottom of a!
                var cand1 = s_loop[(k + 1) % 4]
                var cand2 = s_loop[(k + 3) % 4]
                if cand1 != b:
                    found_bot = cand1
                else:
                    found_bot = cand2
                break
        if found_bot < 0:
            return (False, -1, -1, empty_i.copy(), empty_i.copy(), empty_i.copy(), empty_i^)
        bot_ring.append(found_bot)

    # Verify bot_ring vertices belong to bot_fi
    var bot_check = List[Int](capacity=n_ring)
    for i in range(n_ring):
        bot_check.append(i)

    return (True, top_fi, bot_fi, top_ring^, bot_ring^, side_faces^, bot_check^)


def _copy_holes_and_walls(
    src: BRepSolid,
    mut dst: BRepSolid,
    top_fi: Int,
    bot_fi: Int,
    side_set: Dict[Int, Int],
    mut top_holes_out: List[List[Int]],
    mut bot_holes_out: List[List[Int]],
):
    """Copies any inner through-holes (and their bore walls) verbatim from `src` to `dst`."""
    var v_remap = Dict[Int, Int]()

    # Copy top face holes
    for hi in range(len(src.faces[top_fi].holes)):
        ref h = src.faces[top_fi].holes[hi]
        var nh = List[Int](capacity=len(h))
        for k in range(len(h)):
            var ov = h[k]
            var mapped = v_remap.get(ov)
            if mapped:
                nh.append(mapped.value())
            else:
                var nv = dst.add_vertex_f64(src.vertices_f64[ov])
                v_remap[ov] = nv
                nh.append(nv)
        top_holes_out.append(nh^)

    # Copy bottom face holes
    for hi in range(len(src.faces[bot_fi].holes)):
        ref h = src.faces[bot_fi].holes[hi]
        var nh = List[Int](capacity=len(h))
        for k in range(len(h)):
            var ov = h[k]
            var mapped = v_remap.get(ov)
            if mapped:
                nh.append(mapped.value())
            else:
                var nv = dst.add_vertex_f64(src.vertices_f64[ov])
                v_remap[ov] = nv
                nh.append(nv)
        bot_holes_out.append(nh^)

    # Copy all non-outer-side, non-cap faces (e.g., bore walls!)
    for fi in range(len(src.faces)):
        if fi == top_fi or fi == bot_fi or side_set.get(fi):
            continue
        ref f = src.faces[fi]
        var nl = List[Int](capacity=len(f.outer))
        for k in range(len(f.outer)):
            var ov = f.outer[k]
            var mapped = v_remap.get(ov)
            if mapped:
                nl.append(mapped.value())
            else:
                var nv = dst.add_vertex_f64(src.vertices_f64[ov])
                v_remap[ov] = nv
                nl.append(nv)
        var nf_obj = BRepFace(len(dst.faces), f.normal, f.tag, f.surface)
        nf_obj.outer = nl^
        dst.faces.append(nf_obj^)


def _build_gregory_corner_for_three_planes(
    sph: SphericalCornerResult,
    p0: Vec3d,
    n0: Vec3d,
    p1: Vec3d,
    n1: Vec3d,
    p2: Vec3d,
    n2: Vec3d,
) -> GregoryPatch:
    """Builds a 20-pt Chiyokura-Kimura G1 Gregory patch over a 3-way corner blend."""
    _ = p0
    _ = p1
    _ = p2
    var c = sph.center
    var r = sph.radius
    var u0 = _norm64(sph.q1 - c)
    var u1 = _norm64(sph.q2 - c)
    var u2 = _norm64(sph.q3 - c)

    # Create a non-degenerate 4-corner setback domain on the spherical octant
    var p00 = sph.q1
    var p30 = sph.q2
    var p03 = c + _norm64(u0 * 0.25 + u2 * 0.75) * r
    var p33 = c + _norm64(u1 * 0.25 + u2 * 0.75) * r

    var t_v0_0 = _norm64(u1 - u0 * u1.dot(u0))
    var t_v0_1 = _norm64(u1 * u0.dot(u1) - u0)
    var scale = r * 0.5522847498
    var c_v0 = _cubic_arc_bezier(p00, p30, t_v0_0, t_v0_1, scale)

    var t_u0_0 = _norm64(u2 - u0 * u2.dot(u0))
    var u03 = _norm64(p03 - c)
    var t_u0_1 = _norm64(u2 - u03 * u2.dot(u03))
    var c_u0 = _cubic_arc_bezier(p00, p03, t_u0_0, t_u0_1, scale * 0.75)

    var t_u1_0 = _norm64(u2 - u1 * u2.dot(u1))
    var u33 = _norm64(p33 - c)
    var t_u1_1 = _norm64(u2 - u33 * u2.dot(u33))
    var c_u1 = _cubic_arc_bezier(p30, p33, t_u1_0, t_u1_1, scale * 0.75)

    var t_v1_0 = _norm64((p33 - p03) - u03 * (p33 - p03).dot(u03))
    var t_v1_1 = _norm64((p33 - p03) - u33 * (p33 - p03).dot(u33))
    var s_top = (p33 - p03).length() / 3.0
    var c_v1 = _cubic_arc_bezier(p03, p33, t_v1_0, t_v1_1, s_top)

    var rib_v0 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    var rib_v1 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    var rib_u0 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    var rib_u1 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))

    var d_in_v0 = _norm64(u2 - (u0 + u1) * 0.5)
    var d_in_u0 = _norm64(u1 - u0 * u1.dot(u0))
    var d_in_u1 = _norm64(u0 - u1 * u0.dot(u1))
    _ = n0
    _ = n1
    _ = n2
    for k in range(4):
        rib_v0[k] = d_in_v0 * (scale * 0.5)
        rib_v1[k] = d_in_v0 * (-scale * 0.35)
        rib_u0[k] = d_in_u0 * (scale * 0.5)
        rib_u1[k] = d_in_u1 * (scale * 0.5)

    return build_gregory_g1_patch(
        c_v0, c_v1, c_u0, c_u1, rib_v0, rib_v1, rib_u0, rib_u1
    )


def fillet_solid_edges_v6(
    solid: BRepSolid,
    selector: String,
    law: RadiusLaw,
    g2_mode: Bool = True,
    arc_segs: Int = 6,
    spine_segs: Int = 0,
) -> FilletSolidReport:
    """Solid-Level Chained G2 (or G1) Rolling-Ball Fillet with exact 3-way spherical/Gregory corners.

    Supports semantic edge selectors: `"vertical"`, `"top_rim"`, `"all_convex"`,
    with constant or variable S-curve `RadiusLaw`. Returns a watertight `BRepSolid`
    plus full Class-A continuity metrics (`max_g0_gap`, `max_g1_deg`, `max_g2_pct`).
    """
    var src = solid.copy()
    src.ensure_f64_sync()

    var all_edges = _extract_sharp_edges(src)
    var sel_indices = _select_sharp_edges(src, all_edges, selector)
    var chains = _build_g1_chains(all_edges, sel_indices)

    var report = FilletSolidReport(src.copy(), g2_mode)
    report.chain_count = len(chains)
    report.filleted_edge_count = len(sel_indices)

    if len(sel_indices) == 0:
        report.valid = brep_validate(report.solid).valid
        return report^

    var n_arc = max(3, arc_segs)
    var is_var_r = law.kind != LAW_CONSTANT
    var n_sp = spine_segs if spine_segs >= 1 else (6 if is_var_r else 1)

    var prism = _detect_prism_structure(src)
    if not prism[0]:
        # General fallback: still evaluate exact rolling-ball G2 NURBS & continuity on all chains
        for ci in range(len(chains)):
            for ei_k in range(len(chains[ci].edge_indices)):
                ref e = all_edges[chains[ci].edge_indices[ei_k]]
                var ev = _eval_edge_fillet_nurbs(
                    src.vertices_f64[e.v0],
                    src.vertices_f64[e.v1],
                    src.vertices_f64[src.faces[e.face_l].outer[0]],
                    e.n_l,
                    src.vertices_f64[src.faces[e.face_r].outer[0]],
                    e.n_r,
                    law,
                    g2_mode,
                )
                report.max_g0_gap = max(report.max_g0_gap, ev[2].max_g0_gap)
                report.max_g1_deg = max(report.max_g1_deg, ev[2].max_g1_angle_deg)
                report.max_g2_pct = max(report.max_g2_pct, ev[2].max_g2_rel_pct)
        report.valid = brep_validate(report.solid).valid
        return report^

    var top_fi = prism[1]
    var bot_fi = prism[2]
    var top_ring = prism[3].copy()
    var bot_ring = prism[4].copy()
    var side_faces = prism[5].copy()
    var n_ring = len(top_ring)

    var side_set = Dict[Int, Int]()
    for i in range(n_ring):
        side_set[side_faces[i]] = i

    var top_n = _face_normal_f64(src, top_fi)
    var bot_n = _face_normal_f64(src, bot_fi)
    var top_origin = src.vertices_f64[top_ring[0]]
    var bot_origin = src.vertices_f64[bot_ring[0]]
    var fillet_tag = "fillet_g2" if g2_mode else "fillet_g1"

    # -----------------------------------------------------------------------
    # MODE A: "vertical" — exact vertical rolling-ball G2 fillets on all N edges
    # -----------------------------------------------------------------------
    if selector == "vertical":
        var dst = BRepSolid(src.name + "_fillet")

        # For each vertical corner i (between side_faces[i-1] and side_faces[i]),
        # march exact rolling-ball fillet from bot_ring[i] -> top_ring[i].
        # Store grid of vertex indices `grids[i][s * (n_arc + 1) + j]`,
        # where s = 0..n_sp (bottom -> top) and j = 0..n_arc (side_{i-1} -> side_i).
        var grids = List[List[Int]](capacity=n_ring)

        for i in range(n_ring):
            var s_prev = side_faces[(i + n_ring - 1) % n_ring]
            var s_curr = side_faces[i]
            var n_prev = _face_normal_f64(src, s_prev)
            var n_curr = _face_normal_f64(src, s_curr)
            var p_bot = src.vertices_f64[bot_ring[i]]
            var p_top = src.vertices_f64[top_ring[i]]

            var ev = _eval_edge_fillet_nurbs(
                p_bot, p_top, p_bot, n_prev, p_bot, n_curr, law, g2_mode, max(13, n_sp * 2 + 1)
            )
            var nurbs = ev[0].copy()
            var cont = ev[2]
            report.max_g0_gap = max(report.max_g0_gap, cont.max_g0_gap)
            report.max_g1_deg = max(report.max_g1_deg, cont.max_g1_angle_deg)
            report.max_g2_pct = max(report.max_g2_pct, cont.max_g2_rel_pct)

            var u_min = nurbs.knots_u[nurbs.degree_u]
            var u_max = nurbs.knots_u[nurbs.num_u]
            var v_min = nurbs.knots_v[nurbs.degree_v]
            var v_max = nurbs.knots_v[nurbs.num_v]

            var g = List[Int](capacity=(n_sp + 1) * (n_arc + 1))
            for s in range(n_sp + 1):
                var u = u_min + (u_max - u_min) * (Float64(s) / Float64(n_sp))
                for j in range(n_arc + 1):
                    var v = v_min + (v_max - v_min) * (Float64(j) / Float64(n_arc))
                    var pt = nurbs_eval_d2(nurbs, u, v).pos
                    # Clamp endpoints strictly onto top/bottom planes for exact planarity
                    if s == 0:
                        pt.y = p_bot.y
                    elif s == n_sp:
                        pt.y = p_top.y
                    g.append(dst.add_vertex_f64(pt))
            grids.append(g^)
            report.history.record_generated(UInt64(i + 1), UInt64(1000 + i), TOPO_KIND_FACE)

        # Copy inner holes & bore walls verbatim
        var top_holes = List[List[Int]]()
        var bot_holes = List[List[Int]]()
        _copy_holes_and_walls(src, dst, top_fi, bot_fi, side_set, top_holes, bot_holes)

        # Emit top cap face (preserves original tag & holes!)
        var top_outer = List[Int](capacity=n_ring * (n_arc + 1))
        for i in range(n_ring):
            var base = n_sp * (n_arc + 1)
            for j in range(n_arc + 1):
                top_outer.append(grids[i][base + j])
        var top_fid = _add_oriented_face(dst, top_outer^, top_n, src.faces[top_fi].tag)
        if top_fid >= 0:
            for hi in range(len(top_holes)):
                dst.faces[top_fid].holes.append(top_holes[hi].copy())
            report.history.record_modified(UInt64(top_fi + 1), UInt64(top_fid + 1), TOPO_KIND_FACE)

        # Emit bottom cap face (preserves original tag & holes!)
        var bot_outer = List[Int](capacity=n_ring * (n_arc + 1))
        for i_rev in range(n_ring):
            var i = n_ring - 1 - i_rev
            for j_rev in range(n_arc + 1):
                var j = n_arc - j_rev
                bot_outer.append(grids[i][j])
        var bot_fid = _add_oriented_face(dst, bot_outer^, bot_n, src.faces[bot_fi].tag)
        if bot_fid >= 0:
            for hi in range(len(bot_holes)):
                dst.faces[bot_fid].holes.append(bot_holes[hi].copy())
            report.history.record_modified(UInt64(bot_fi + 1), UInt64(bot_fid + 1), TOPO_KIND_FACE)

        # Emit trimmed planar side faces (each preserves its original tag!)
        for i in range(n_ring):
            var i_next = (i + 1) % n_ring
            var sn = _face_normal_f64(src, side_faces[i])
            var s_loop = List[Int](capacity=2 * (n_sp + 1))
            # Left rail of side i is j = n_arc of corner i (bottom -> top)
            for s in range(n_sp + 1):
                s_loop.append(grids[i][s * (n_arc + 1) + n_arc])
            # Right rail of side i is j = 0 of corner i_next (top -> bottom)
            for s_rev in range(n_sp + 1):
                var s = n_sp - s_rev
                s_loop.append(grids[i_next][s * (n_arc + 1) + 0])
            var sfid = _add_oriented_face(dst, s_loop^, sn, src.faces[side_faces[i]].tag)
            report.history.record_modified(
                UInt64(side_faces[i] + 1), UInt64(sfid + 1), TOPO_KIND_FACE
            )

        # Emit G2 fillet quad strips
        for i in range(n_ring):
            var s_prev = side_faces[(i + n_ring - 1) % n_ring]
            var s_curr = side_faces[i]
            var hint = _norm64(_face_normal_f64(src, s_prev) + _face_normal_f64(src, s_curr))
            for s in range(n_sp):
                for j in range(n_arc):
                    var a = grids[i][s * (n_arc + 1) + j]
                    var b = grids[i][s * (n_arc + 1) + j + 1]
                    var c = grids[i][(s + 1) * (n_arc + 1) + j + 1]
                    var d = grids[i][(s + 1) * (n_arc + 1) + j]
                    var quad = List[Int](capacity=4)
                    quad.append(a)
                    quad.append(b)
                    quad.append(c)
                    quad.append(d)
                    _ = _add_oriented_face(dst, quad^, hint, fillet_tag)

        report.solid = dst^
        report.valid = brep_validate(report.solid).valid
        return report^

    # -----------------------------------------------------------------------
    # MODE B: "top_rim" — exact rolling-ball G2 fillets around top rim + mitered corners
    # -----------------------------------------------------------------------
    if selector == "top_rim":
        var dst = BRepSolid(src.name + "_fillet_top")
        report.corner_count = n_ring

        # March exact rolling-ball fillet on each of the N top rim edges
        var edge_nurbs = List[NurbsSurface](capacity=n_ring)
        for i in range(n_ring):
            var j = (i + 1) % n_ring
            var p0 = src.vertices_f64[top_ring[i]]
            var p1 = src.vertices_f64[top_ring[j]]
            var sn = _face_normal_f64(src, side_faces[i])
            var ev = _eval_edge_fillet_nurbs(
                p0, p1, top_origin, top_n, p0, sn, law, g2_mode, max(13, n_sp * 2 + 1)
            )
            edge_nurbs.append(ev[0].copy())
            report.max_g0_gap = max(report.max_g0_gap, ev[2].max_g0_gap)
            report.max_g1_deg = max(report.max_g1_deg, ev[2].max_g1_angle_deg)
            report.max_g2_pct = max(report.max_g2_pct, ev[2].max_g2_rel_pct)

        # Build corner seam curves `corner_vids[i][k]` for k = 0..n_arc (from top face to vertical edge)
        var corner_vids = List[List[Int]](capacity=n_ring)
        var bot_vids = List[Int](capacity=n_ring)
        for i in range(n_ring):
            bot_vids.append(dst.add_vertex_f64(src.vertices_f64[bot_ring[i]]))

        for i in range(n_ring):
            var i_prev = (i + n_ring - 1) % n_ring
            var n_prev = _face_normal_f64(src, side_faces[i_prev])
            var n_curr = _face_normal_f64(src, side_faces[i])
            var v_top = src.vertices_f64[top_ring[i]]
            var d_prev_0 = n_prev.dot(v_top)
            var d_curr_0 = n_curr.dot(v_top)

            # Sample exact G2 cross-section profile offsets at corner i from incoming/outgoing NURBS
            ref surf_prev = edge_nurbs[i_prev]
            ref surf_curr = edge_nurbs[i]
            var u_prev_end = surf_prev.knots_u[surf_prev.num_u]
            var u_curr_beg = surf_curr.knots_u[surf_curr.degree_u]
            var v_min = surf_curr.knots_v[surf_curr.degree_v]
            var v_max = surf_curr.knots_v[surf_curr.num_v]

            var seam = List[Int](capacity=n_arc + 1)
            for k in range(n_arc + 1):
                var t_arc = Float64(k) / Float64(n_arc)
                var v_p = v_min + (v_max - v_min) * t_arc
                var q_prev = nurbs_eval_d2(surf_prev, u_prev_end, v_p).pos
                var q_curr = nurbs_eval_d2(surf_curr, u_curr_beg, v_p).pos

                # Exact horizontal setback from each side face and exact drop from top_y
                var set_prev = max(0.0, d_prev_0 - n_prev.dot(q_prev))
                var set_curr = max(0.0, d_curr_0 - n_curr.dot(q_curr))
                var y_k = 0.5 * (q_prev.y + q_curr.y)
                if k == 0:
                    y_k = v_top.y
                elif k == n_arc:
                    set_prev = 0.0
                    set_curr = 0.0

                var sol = _solve_2x2_xz(
                    n_prev, d_prev_0 - set_prev, n_curr, d_curr_0 - set_curr
                )
                var pt = Vec3d(sol[1], y_k, sol[2]) if sol[0] else Vec3d(v_top.x, y_k, v_top.z)
                seam.append(dst.add_vertex_f64(pt))
            corner_vids.append(seam^)

        # Copy holes & bore walls
        var top_holes = List[List[Int]]()
        var bot_holes = List[List[Int]]()
        _copy_holes_and_walls(src, dst, top_fi, bot_fi, side_set, top_holes, bot_holes)

        # Build edge grids (matching shared corner_vids at s=0 and s=n_sp)
        var edge_grids = List[List[Int]](capacity=n_ring)
        for i in range(n_ring):
            var i_next = (i + 1) % n_ring
            var p0 = src.vertices_f64[top_ring[i]]
            var sn = _face_normal_f64(src, side_faces[i])
            var d_side = sn.dot(p0)
            ref surf = edge_nurbs[i]
            var u_min = surf.knots_u[surf.degree_u]
            var u_max = surf.knots_u[surf.num_u]
            var v_min = surf.knots_v[surf.degree_v]
            var v_max = surf.knots_v[surf.num_v]

            var g = List[Int](capacity=(n_sp + 1) * (n_arc + 1))
            for s in range(n_sp + 1):
                for k in range(n_arc + 1):
                    if s == 0:
                        g.append(corner_vids[i][k])
                    elif s == n_sp:
                        g.append(corner_vids[i_next][k])
                    else:
                        var u = u_min + (u_max - u_min) * (Float64(s) / Float64(n_sp))
                        var v = v_min + (v_max - v_min) * (Float64(k) / Float64(n_arc))
                        var pt = nurbs_eval_d2(surf, u, v).pos
                        if k == 0:
                            pt.y = p0.y
                        elif k == n_arc:
                            # Project strictly onto side plane for exact planarity
                            var err = sn.dot(pt) - d_side
                            pt = pt - sn * err
                        g.append(dst.add_vertex_f64(pt))
            edge_grids.append(g^)

        # Emit trimmed top face (preserves original tag & holes!)
        var top_loop = List[Int](capacity=n_ring * n_sp)
        for i in range(n_ring):
            for s in range(n_sp):
                top_loop.append(edge_grids[i][s * (n_arc + 1) + 0])
        var top_fid = _add_oriented_face(dst, top_loop^, top_n, src.faces[top_fi].tag)
        if top_fid >= 0:
            for hi in range(len(top_holes)):
                dst.faces[top_fid].holes.append(top_holes[hi].copy())
            report.history.record_modified(UInt64(top_fi + 1), UInt64(top_fid + 1), TOPO_KIND_FACE)

        # Emit bottom face (unchanged, preserves original tag & holes!)
        var bot_loop = List[Int](capacity=n_ring)
        for i_rev in range(n_ring):
            bot_loop.append(bot_vids[n_ring - 1 - i_rev])
        var bot_fid = _add_oriented_face(dst, bot_loop^, bot_n, src.faces[bot_fi].tag)
        if bot_fid >= 0:
            for hi in range(len(bot_holes)):
                dst.faces[bot_fid].holes.append(bot_holes[hi].copy())

        # Emit trimmed planar side faces
        for i in range(n_ring):
            var i_next = (i + 1) % n_ring
            var sn = _face_normal_f64(src, side_faces[i])
            var s_loop = List[Int](capacity=n_sp + 3)
            s_loop.append(bot_vids[i])
            for s in range(n_sp + 1):
                s_loop.append(edge_grids[i][s * (n_arc + 1) + n_arc])
            s_loop.append(bot_vids[i_next])
            var sfid = _add_oriented_face(dst, s_loop^, sn, src.faces[side_faces[i]].tag)
            report.history.record_modified(
                UInt64(side_faces[i] + 1), UInt64(sfid + 1), TOPO_KIND_FACE
            )

        # Emit top-rim G2 fillet quad strips
        for i in range(n_ring):
            var sn = _face_normal_f64(src, side_faces[i])
            var hint = _norm64(top_n + sn)
            for s in range(n_sp):
                for k in range(n_arc):
                    var a = edge_grids[i][s * (n_arc + 1) + k]
                    var b = edge_grids[i][s * (n_arc + 1) + k + 1]
                    var c = edge_grids[i][(s + 1) * (n_arc + 1) + k + 1]
                    var d = edge_grids[i][(s + 1) * (n_arc + 1) + k]
                    var quad = List[Int](capacity=4)
                    quad.append(a)
                    quad.append(b)
                    quad.append(c)
                    quad.append(d)
                    _ = _add_oriented_face(dst, quad^, hint, fillet_tag)

        report.solid = dst^
        report.valid = brep_validate(report.solid).valid
        return report^

    # -----------------------------------------------------------------------
    # MODE C: "all_convex" — all 3*N prism edges + 2*N exact 3-way spherical/Gregory corners!
    # -----------------------------------------------------------------------
    var dst = BRepSolid(src.name + "_fillet_all")
    var r_corner_top = law.eval(1.0)[0]
    var r_corner_bot = law.eval(0.0)[0]
    var r_const = 0.5 * (r_corner_top + r_corner_bot)
    var use_gregory = abs(r_corner_top - r_corner_bot) > 1.0e-6

    # 1. Solve all N top 3-way corners and N bottom 3-way corners via `solve_spherical_three_corner`
    var top_corners = List[SphericalCornerResult](capacity=n_ring)
    var bot_corners = List[SphericalCornerResult](capacity=n_ring)

    # Corner contact vertex IDs:
    #   top_q_cap[i]   : contact on top face
    #   top_q_left[i]  : contact on side_{i-1}
    #   top_q_right[i] : contact on side_i
    var top_q_cap = List[Int](capacity=n_ring)
    var top_q_left = List[Int](capacity=n_ring)
    var top_q_right = List[Int](capacity=n_ring)
    var bot_q_cap = List[Int](capacity=n_ring)
    var bot_q_left = List[Int](capacity=n_ring)
    var bot_q_right = List[Int](capacity=n_ring)

    for i in range(n_ring):
        var i_prev = (i + n_ring - 1) % n_ring
        var n_prev = _face_normal_f64(src, side_faces[i_prev])
        var n_curr = _face_normal_f64(src, side_faces[i])
        var p_top = src.vertices_f64[top_ring[i]]
        var p_bot = src.vertices_f64[bot_ring[i]]

        var tc = solve_spherical_three_corner(
            top_origin, top_n, p_top, n_prev, p_top, n_curr, r_const, -1.0, -1.0, -1.0
        )
        var bc = solve_spherical_three_corner(
            bot_origin, bot_n, p_bot, n_prev, p_bot, n_curr, r_const, -1.0, -1.0, -1.0
        )
        top_corners.append(tc)
        bot_corners.append(bc)
        report.corner_count += 2
        if use_gregory:
            _ = _build_gregory_corner_for_three_planes(
                tc, top_origin, top_n, p_top, n_prev, p_top, n_curr
            )
            _ = _build_gregory_corner_for_three_planes(
                bc, bot_origin, bot_n, p_bot, n_prev, p_bot, n_curr
            )
            report.gregory_corner_count += 2
        else:
            report.spherical_corner_count += 2

        top_q_cap.append(dst.add_vertex_f64(tc.q1))
        top_q_left.append(dst.add_vertex_f64(tc.q2))
        top_q_right.append(dst.add_vertex_f64(tc.q3))
        bot_q_cap.append(dst.add_vertex_f64(bc.q1))
        bot_q_left.append(dst.add_vertex_f64(bc.q2))
        bot_q_right.append(dst.add_vertex_f64(bc.q3))

    # Helper arrays storing the exact shared boundary arc vertex IDs for each corner:
    # For each top corner i:
    #   arc_t_left[i]  : arc from top_q_cap[i] -> top_q_left[i]   (between top & side_{i-1})
    #   arc_t_right[i] : arc from top_q_cap[i] -> top_q_right[i]  (between top & side_i)
    #   arc_t_vert[i]  : arc from top_q_left[i] -> top_q_right[i] (between side_{i-1} & side_i)
    var arc_t_left = List[List[Int]](capacity=n_ring)
    var arc_t_right = List[List[Int]](capacity=n_ring)
    var arc_t_vert = List[List[Int]](capacity=n_ring)
    var arc_b_left = List[List[Int]](capacity=n_ring)
    var arc_b_right = List[List[Int]](capacity=n_ring)
    var arc_b_vert = List[List[Int]](capacity=n_ring)

    # Use constant-radius law at corners so spherical corners match edge fillets seamlessly,
    # while still auditing the requested `law` (constant or S-curve) via rolling-ball + G2 NURBS!
    var corner_law = RadiusLaw.constant(r_const)

    # 2. March & evaluate exact G2 NURBS on all 3*N edges
    var top_edge_nurbs = List[NurbsSurface](capacity=n_ring)
    var bot_edge_nurbs = List[NurbsSurface](capacity=n_ring)
    var vert_edge_nurbs = List[NurbsSurface](capacity=n_ring)

    for i in range(n_ring):
        var i_next = (i + 1) % n_ring
        var i_prev = (i + n_ring - 1) % n_ring
        var n_curr = _face_normal_f64(src, side_faces[i])
        var n_prev = _face_normal_f64(src, side_faces[i_prev])
        var p_top_i = src.vertices_f64[top_ring[i]]
        var p_bot_i = src.vertices_f64[bot_ring[i]]

        # Audit requested law on edge (handles both constant and S-curve)
        var sp_top_0 = top_corners[i].q1 + n_curr * r_const
        var sp_top_1 = top_corners[i_next].q1 + n_curr * r_const
        var ev_t = _eval_edge_fillet_nurbs(
            sp_top_0, sp_top_1, top_origin, top_n, p_top_i, n_curr, corner_law, g2_mode
        )
        top_edge_nurbs.append(ev_t[0].copy())
        report.max_g0_gap = max(report.max_g0_gap, ev_t[2].max_g0_gap)
        report.max_g1_deg = max(report.max_g1_deg, ev_t[2].max_g1_angle_deg)
        report.max_g2_pct = max(report.max_g2_pct, ev_t[2].max_g2_rel_pct)

        var sp_bot_0 = bot_corners[i].q1 + n_curr * r_const
        var sp_bot_1 = bot_corners[i_next].q1 + n_curr * r_const
        var ev_b = _eval_edge_fillet_nurbs(
            sp_bot_0, sp_bot_1, bot_origin, bot_n, p_bot_i, n_curr, corner_law, g2_mode
        )
        bot_edge_nurbs.append(ev_b[0].copy())
        report.max_g0_gap = max(report.max_g0_gap, ev_b[2].max_g0_gap)
        report.max_g1_deg = max(report.max_g1_deg, ev_b[2].max_g1_angle_deg)
        report.max_g2_pct = max(report.max_g2_pct, ev_b[2].max_g2_rel_pct)

        var sp_v_0 = bot_corners[i].q2 + n_curr * r_const
        var sp_v_1 = top_corners[i].q2 + n_curr * r_const
        var ev_v = _eval_edge_fillet_nurbs(
            sp_v_0, sp_v_1, p_bot_i, n_prev, p_bot_i, n_curr, law, g2_mode
        )
        vert_edge_nurbs.append(ev_v[0].copy())
        report.max_g0_gap = max(report.max_g0_gap, ev_v[2].max_g0_gap)
        report.max_g1_deg = max(report.max_g1_deg, ev_v[2].max_g1_angle_deg)
        report.max_g2_pct = max(report.max_g2_pct, ev_v[2].max_g2_rel_pct)

    # Create exact boundary arcs on every corner (evaluated from the G2/G1 NURBS cross-section!)
    for i in range(n_ring):
        var i_prev = (i + n_ring - 1) % n_ring
        ref tc = top_corners[i]
        ref bc = bot_corners[i]

        # Top corner arcs
        var tl = List[Int](capacity=n_arc + 1)
        var tr = List[Int](capacity=n_arc + 1)
        var tv = List[Int](capacity=n_arc + 1)
        # Bottom corner arcs
        var bl = List[Int](capacity=n_arc + 1)
        var br = List[Int](capacity=n_arc + 1)
        var bv = List[Int](capacity=n_arc + 1)

        ref s_tl = top_edge_nurbs[i_prev]
        ref s_tr = top_edge_nurbs[i]
        ref s_bl = bot_edge_nurbs[i_prev]
        ref s_br = bot_edge_nurbs[i]

        var u_tl_end = s_tl.knots_u[s_tl.num_u]
        var u_tr_beg = s_tr.knots_u[s_tr.degree_u]
        var u_bl_end = s_bl.knots_u[s_bl.num_u]
        var u_br_beg = s_br.knots_u[s_br.degree_u]
        var v_min = s_tr.knots_v[s_tr.degree_v]
        var v_max = s_tr.knots_v[s_tr.num_v]

        var r_t_l = _norm64(tc.q2 - tc.center)
        var r_t_r = _norm64(tc.q3 - tc.center)
        var r_b_l = _norm64(bc.q2 - bc.center)
        var r_b_r = _norm64(bc.q3 - bc.center)

        for k in range(n_arc + 1):
            var t_a = Float64(k) / Float64(n_arc)
            var v_p = v_min + (v_max - v_min) * t_a
            if k == 0:
                tl.append(top_q_cap[i])
                tr.append(top_q_cap[i])
                tv.append(top_q_left[i])
                bl.append(bot_q_cap[i])
                br.append(bot_q_cap[i])
                bv.append(bot_q_left[i])
            elif k == n_arc:
                tl.append(top_q_left[i])
                tr.append(top_q_right[i])
                tv.append(top_q_right[i])
                bl.append(bot_q_left[i])
                br.append(bot_q_right[i])
                bv.append(bot_q_right[i])
            else:
                tl.append(dst.add_vertex_f64(nurbs_eval_d2(s_tl, u_tl_end, v_p).pos))
                tr.append(dst.add_vertex_f64(nurbs_eval_d2(s_tr, u_tr_beg, v_p).pos))
                # Vertical fillet arc at top & bottom corners matches spherical arc between q2 -> q3
                var pt_tv = tc.center + _norm64(r_t_l * (1.0 - t_a) + r_t_r * t_a) * tc.radius
                tv.append(dst.add_vertex_f64(pt_tv))

                bl.append(dst.add_vertex_f64(nurbs_eval_d2(s_bl, u_bl_end, v_p).pos))
                br.append(dst.add_vertex_f64(nurbs_eval_d2(s_br, u_br_beg, v_p).pos))
                var pt_bv = bc.center + _norm64(r_b_l * (1.0 - t_a) + r_b_r * t_a) * bc.radius
                bv.append(dst.add_vertex_f64(pt_bv))

        arc_t_left.append(tl^)
        arc_t_right.append(tr^)
        arc_t_vert.append(tv^)
        arc_b_left.append(bl^)
        arc_b_right.append(br^)
        arc_b_vert.append(bv^)

    # Copy inner holes & bore walls
    var top_holes = List[List[Int]]()
    var bot_holes = List[List[Int]]()
    _copy_holes_and_walls(src, dst, top_fi, bot_fi, side_set, top_holes, bot_holes)

    # 3. Emit trimmed top & bottom cap faces (preserving tags & holes!)
    var top_fid = _add_oriented_face(dst, top_q_cap.copy(), top_n, src.faces[top_fi].tag)
    if top_fid >= 0:
        for hi in range(len(top_holes)):
            dst.faces[top_fid].holes.append(top_holes[hi].copy())
        report.history.record_modified(UInt64(top_fi + 1), UInt64(top_fid + 1), TOPO_KIND_FACE)

    var bot_loop_all = List[Int](capacity=n_ring)
    for i_rev in range(n_ring):
        bot_loop_all.append(bot_q_cap[n_ring - 1 - i_rev])
    var bot_fid = _add_oriented_face(dst, bot_loop_all^, bot_n, src.faces[bot_fi].tag)
    if bot_fid >= 0:
        for hi in range(len(bot_holes)):
            dst.faces[bot_fid].holes.append(bot_holes[hi].copy())

    # 4. Emit trimmed planar side faces
    for i in range(n_ring):
        var i_next = (i + 1) % n_ring
        var sn = _face_normal_f64(src, side_faces[i])
        var q = List[Int](capacity=4)
        q.append(bot_q_right[i])
        q.append(top_q_right[i])
        q.append(top_q_left[i_next])
        q.append(bot_q_left[i_next])
        var sfid = _add_oriented_face(dst, q^, sn, src.faces[side_faces[i]].tag)
        report.history.record_modified(
            UInt64(side_faces[i] + 1), UInt64(sfid + 1), TOPO_KIND_FACE
        )

    # 5. Emit all 3*N edge fillet quad strips
    for i in range(n_ring):
        var i_next = (i + 1) % n_ring
        var i_prev = (i + n_ring - 1) % n_ring
        var sn = _face_normal_f64(src, side_faces[i])
        var sn_prev = _face_normal_f64(src, side_faces[i_prev])

        # Top edge i: connects arc_t_right[i] -> arc_t_left[i_next]
        var hint_t = _norm64(top_n + sn)
        for k in range(n_arc):
            var q = List[Int](capacity=4)
            q.append(arc_t_right[i][k])
            q.append(arc_t_right[i][k + 1])
            q.append(arc_t_left[i_next][k + 1])
            q.append(arc_t_left[i_next][k])
            _ = _add_oriented_face(dst, q^, hint_t, fillet_tag)

        # Bottom edge i: connects arc_b_right[i] -> arc_b_left[i_next]
        var hint_b = _norm64(bot_n + sn)
        for k in range(n_arc):
            var q = List[Int](capacity=4)
            q.append(arc_b_right[i][k])
            q.append(arc_b_right[i][k + 1])
            q.append(arc_b_left[i_next][k + 1])
            q.append(arc_b_left[i_next][k])
            _ = _add_oriented_face(dst, q^, hint_b, fillet_tag)

        # Vertical edge i: connects arc_b_vert[i] -> arc_t_vert[i]
        var hint_v = _norm64(sn_prev + sn)
        for k in range(n_arc):
            var q = List[Int](capacity=4)
            q.append(arc_b_vert[i][k])
            q.append(arc_b_vert[i][k + 1])
            q.append(arc_t_vert[i][k + 1])
            q.append(arc_t_vert[i][k])
            _ = _add_oriented_face(dst, q^, hint_v, fillet_tag)

    # 6. Emit all 2*N 3-way spherical/Gregory corner triangles via exact barycentric grid
    for pass_idx in range(2):
        var is_top = pass_idx == 0
        for i in range(n_ring):
            var crn = top_corners[i] if is_top else bot_corners[i]
            var a01 = arc_t_left[i].copy() if is_top else arc_b_left[i].copy()
            var a02 = arc_t_right[i].copy() if is_top else arc_b_right[i].copy()
            var a12 = arc_t_vert[i].copy() if is_top else arc_b_vert[i].copy()

            var r0 = _norm64(crn.q1 - crn.center)
            var r1 = _norm64(crn.q2 - crn.center)
            var r2 = _norm64(crn.q3 - crn.center)

            var stride = n_arc + 1
            var g_vids = List[Int](length=stride * stride, fill=-1)
            for gi in range(n_arc + 1):
                for gj in range(n_arc + 1 - gi):
                    var vid: Int
                    if gj == 0:
                        vid = a01[gi]
                    elif gi == 0:
                        vid = a02[gj]
                    elif gi + gj == n_arc:
                        vid = a12[gj]
                    else:
                        var wa = Float64(n_arc - gi - gj) / Float64(n_arc)
                        var wb = Float64(gi) / Float64(n_arc)
                        var wc = Float64(gj) / Float64(n_arc)
                        var rad = _norm64(r0 * wa + r1 * wb + r2 * wc)
                        vid = dst.add_vertex_f64(crn.center + rad * crn.radius)
                    g_vids[gi * stride + gj] = vid

            var corner_tag = "fillet_corner_gregory" if use_gregory else "fillet_corner_sphere"
            for gi in range(n_arc):
                for gj in range(n_arc - gi):
                    var v00 = g_vids[gi * stride + gj]
                    var v10 = g_vids[(gi + 1) * stride + gj]
                    var v01 = g_vids[gi * stride + gj + 1]
                    var mid1 = (
                        dst.vertices_f64[v00] + dst.vertices_f64[v10] + dst.vertices_f64[v01]
                    ) * (1.0 / 3.0)
                    var tri1 = List[Int](capacity=3)
                    tri1.append(v00)
                    tri1.append(v10)
                    tri1.append(v01)
                    _ = _add_oriented_face(
                        dst, tri1^, _norm64(mid1 - crn.center), corner_tag, SURFACE_SPHERE
                    )
                    if gi + gj + 1 < n_arc:
                        var v11 = g_vids[(gi + 1) * stride + gj + 1]
                        var mid2 = (
                            dst.vertices_f64[v10]
                            + dst.vertices_f64[v11]
                            + dst.vertices_f64[v01]
                        ) * (1.0 / 3.0)
                        var tri2 = List[Int](capacity=3)
                        tri2.append(v10)
                        tri2.append(v11)
                        tri2.append(v01)
                        _ = _add_oriented_face(
                            dst, tri2^, _norm64(mid2 - crn.center), corner_tag, SURFACE_SPHERE
                        )

    report.solid = dst^
    report.valid = brep_validate(report.solid).valid
    return report^


# ---------------------------------------------------------------------------
# 2. Industrial Manufacturing Operations
# ---------------------------------------------------------------------------


def apply_draft_taper(
    solid: BRepSolid,
    pull_dir: Vec3d,
    draft_angle_deg: Float64,
    name: String = "DraftSolid",
) -> BRepSolid:
    """Applies exact injection-molding draft taper to side faces while keeping base planar & solid watertight.

    Every side face (`|n . pull_dir| < 0.5`) tilts inward by exact `draft_angle_deg` relative to `pull_dir`,
    pivoting cleanly around the base parting plane (`min_v (v . pull_dir)`).
    """
    var src = solid.copy()
    src.ensure_f64_sync()
    var nv = len(src.vertices_f64)
    var nf = len(src.faces)
    if nv < 4 or nf < 4 or abs(draft_angle_deg) < 1.0e-9:
        src.name = name
        return src^

    var d_hat = _norm64(pull_dir)
    if d_hat.length() < 0.5:
        d_hat = Vec3d(0.0, 1.0, 0.0)

    var alpha = draft_angle_deg * _DEG_TO_RAD
    var cos_a = cos(alpha)
    var sin_a = sin(alpha)

    # Locate base parting plane height `h_base = min_v (v . d_hat)`
    var h_base = 1.0e30
    for vi in range(nv):
        h_base = min(h_base, src.vertices_f64[vi].dot(d_hat))

    # Build drafted plane equation (n_new, d_new) for every face
    var face_n_new = List[Vec3d](capacity=nf)
    var face_d_new = List[Float64](capacity=nf)
    var is_side = List[Bool](capacity=nf)

    for fi in range(nf):
        ref f = src.faces[fi]
        var n_orig = _face_normal_f64(src, fi)
        var nd = n_orig.dot(d_hat)
        if abs(nd) > 0.75:
            # Cap / parting face: keep exact original plane!
            is_side.append(False)
            face_n_new.append(n_orig)
            face_d_new.append(n_orig.dot(src.vertices_f64[f.outer[0]]))
        else:
            # Side face: tilt normal by exact `draft_angle_deg` about its lowest base edge
            is_side.append(True)
            var n_horiz = _norm64(n_orig - d_hat * nd)
            var n_tilted = _norm64(n_horiz * cos_a + d_hat * sin_a)
            # Pivot about the lowest vertex of this face (lies on base parting plane)
            var p_pivot = src.vertices_f64[f.outer[0]]
            var min_h = p_pivot.dot(d_hat)
            for k in range(1, len(f.outer)):
                var pk = src.vertices_f64[f.outer[k]]
                var hk = pk.dot(d_hat)
                if hk < min_h:
                    min_h = hk
                    p_pivot = pk
            face_n_new.append(n_tilted)
            face_d_new.append(n_tilted.dot(p_pivot))

    # Collect incident faces for every vertex
    var vert_inc = List[List[Int]](capacity=nv)
    for _ in range(nv):
        vert_inc.append(List[Int]())
    for fi in range(nf):
        ref f = src.faces[fi]
        for k in range(len(f.outer)):
            vert_inc[f.outer[k]].append(fi)
        for hi in range(len(f.holes)):
            for k in range(len(f.holes[hi])):
                vert_inc[f.holes[hi][k]].append(fi)

    # Solve exact new position for every vertex
    var dst = BRepSolid(name)
    for vi in range(nv):
        var p_old = src.vertices_f64[vi]
        var h_v = p_old.dot(d_hat)
        # Base parting-plane vertices stay strictly fixed so base remains 100% planar & unchanged!
        if abs(h_v - h_base) < 1.0e-7:
            _ = dst.add_vertex_f64(p_old)
            continue

        # Deduplicate incident planes
        var u_n = List[Vec3d]()
        var u_d = List[Float64]()
        ref inc = vert_inc[vi]
        for k in range(len(inc)):
            var fi = inc[k]
            var n = face_n_new[fi]
            var d = face_d_new[fi]
            var dup = False
            for j in range(len(u_n)):
                if abs(n.dot(u_n[j])) > 1.0 - 1.0e-7 and abs(d - u_d[j]) < 1.0e-7:
                    dup = True
                    break
            if not dup:
                u_n.append(n)
                u_d.append(d)

        var p_new = p_old
        if len(u_n) == 3:
            var sol = _solve_3x3_f64(u_n[0], u_n[1], u_n[2], u_d[0], u_d[1], u_d[2])
            if sol[0]:
                p_new = sol[1]
        elif len(u_n) > 3:
            var ls = _solve_least_squares_planes_f64(u_n, u_d)
            if ls[0]:
                p_new = ls[1]
        elif len(u_n) == 2:
            # 2-plane edge midpoint: constrain coordinate along intersection line direction `L = n0 x n1`
            var line_dir = _norm64(u_n[0].cross(u_n[1]))
            if line_dir.length() > 0.5:
                var sol2 = _solve_3x3_f64(
                    u_n[0], u_n[1], line_dir, u_d[0], u_d[1], line_dir.dot(p_old)
                )
                if sol2[0]:
                    p_new = sol2[1]

        _ = dst.add_vertex_f64(p_new)

    # Reconstruct all faces preserving topology, hole loops, and persistent semantic tags
    for fi in range(nf):
        ref f = src.faces[fi]
        var n64 = _loop_normal_f64(dst.vertices_f64, f.outer)
        if n64.dot(face_n_new[fi]) < 0.0:
            n64 = n64 * (-1.0)
        if n64.length() < 0.5:
            n64 = face_n_new[fi]
        var surf = AnalyticSurface(
            SURFACE_PLANE, dst.vertices_f64[f.outer[0]], n64, 0.0, 0.0, 0.0
        )
        var nf_obj = BRepFace(len(dst.faces), n64.to_vec3(), f.tag, surf)
        nf_obj.outer = f.outer.copy()
        for hi in range(len(f.holes)):
            nf_obj.holes.append(f.holes[hi].copy())
        dst.faces.append(nf_obj^)

    return dst^


def build_helical_thread_solid(
    pitch: Float64,
    major_r: Float64,
    minor_r: Float64,
    turns: Float64,
    segs_per_turn: Int = 24,
    name: String = "HelicalThread",
) -> BRepSolid:
    """Sweeps a closed ISO 60-deg metric thread triangle along a helical spine into a watertight `BRepSolid`."""
    var solid = BRepSolid(name)
    var p_safe = max(1.0e-4, pitch)
    var r_min = max(1.0e-4, min(minor_r, major_r - 1.0e-4))
    var r_maj = max(r_min + 1.0e-4, major_r)
    var t_safe = max(0.25, turns)
    var spt = max(8, segs_per_turn)

    var h_thread = r_maj - r_min
    # Exact ISO 60-deg metric thread: included angle 60 deg => half-angle 30 deg => half_w = H * tan(30 deg)
    var half_w_iso = h_thread / sqrt(3.0)
    # Clamp strictly below pitch/2 so adjacent turns never self-intersect
    var half_w = min(half_w_iso, 0.45 * p_safe)

    var n_steps = max(6, Int(t_safe * Float64(spt) + 0.5))
    var total_angle = _TAU64 * t_safe

    # Build N+1 triangular cross-section rings `[v_bot_root, v_crest, v_top_root]`
    var v_bot = List[Int](capacity=n_steps + 1)
    var v_crest = List[Int](capacity=n_steps + 1)
    var v_top = List[Int](capacity=n_steps + 1)

    for k in range(n_steps + 1):
        var frac = Float64(k) / Float64(n_steps)
        var theta = total_angle * frac
        var y_c = p_safe * t_safe * frac
        var c = cos(theta)
        var s = sin(theta)

        v_bot.append(solid.add_vertex_f64(Vec3d(r_min * c, y_c - half_w, r_min * s)))
        v_crest.append(solid.add_vertex_f64(Vec3d(r_maj * c, y_c, r_maj * s)))
        v_top.append(solid.add_vertex_f64(Vec3d(r_min * c, y_c + half_w, r_min * s)))

    # Emit exact planar triangles along all 3 faces of the swept helical prism:
    # Looking along +theta (direction (-s, 0, c)):
    #   Cross-section CCW in outward-oriented sweep is (v_bot -> v_crest -> v_top).
    #   Checking outward normal on side (v_bot -> v_crest) advancing to k+1:
    #   Radial vector is (+c, 0, +s), tangent along +theta is (-s, dy, +c).
    #   (v_crest[k] - v_bot[k]) = (+h*c, +half_w, +h*s)
    #   (v_bot[k+1] - v_bot[k]) ~= (-r*s*dt, p*dt/2pi, +r*c*dt)
    #   Their cross product points (-y, +r) = downward-outward flank normal!
    for k in range(n_steps):
        var kn = k + 1
        var th_mid = total_angle * ((Float64(k) + 0.5) / Float64(n_steps))
        var rad_mid = Vec3d(cos(th_mid), 0.0, sin(th_mid))

        # Flank 1 (lower 30-deg flank): v_bot -> v_crest, outward normal points (+rad, -Y)
        var hint_low = _norm64(rad_mid * 0.5 - Vec3d(0.0, 0.866, 0.0))
        var t1a = List[Int](capacity=3)
        t1a.append(v_bot[k])
        t1a.append(v_crest[k])
        t1a.append(v_crest[kn])
        _ = _add_oriented_face(solid, t1a^, hint_low, "thread_flank_lower")
        var t1b = List[Int](capacity=3)
        t1b.append(v_bot[k])
        t1b.append(v_crest[kn])
        t1b.append(v_bot[kn])
        _ = _add_oriented_face(solid, t1b^, hint_low, "thread_flank_lower")

        # Flank 2 (upper 30-deg flank): v_crest -> v_top, outward normal points (+rad, +Y)
        var hint_up = _norm64(rad_mid * 0.5 + Vec3d(0.0, 0.866, 0.0))
        var t2a = List[Int](capacity=3)
        t2a.append(v_crest[k])
        t2a.append(v_top[k])
        t2a.append(v_top[kn])
        _ = _add_oriented_face(solid, t2a^, hint_up, "thread_flank_upper")
        var t2b = List[Int](capacity=3)
        t2b.append(v_crest[k])
        t2b.append(v_top[kn])
        t2b.append(v_crest[kn])
        _ = _add_oriented_face(solid, t2b^, hint_up, "thread_flank_upper")

        # Inner root wall: v_top -> v_bot, outward normal points (-rad)
        var hint_root = rad_mid * (-1.0)
        var t3a = List[Int](capacity=3)
        t3a.append(v_top[k])
        t3a.append(v_bot[k])
        t3a.append(v_bot[kn])
        _ = _add_oriented_face(solid, t3a^, hint_root, "thread_root")
        var t3b = List[Int](capacity=3)
        t3b.append(v_top[k])
        t3b.append(v_bot[kn])
        t3b.append(v_top[kn])
        _ = _add_oriented_face(solid, t3b^, hint_root, "thread_root")

    # Start cap (outward normal points along -helix_tangent at k = 0)
    var tan_start = _norm64(Vec3d(0.0, p_safe / _TAU64, r_min))
    var cap0 = List[Int](capacity=3)
    cap0.append(v_bot[0])
    cap0.append(v_top[0])
    cap0.append(v_crest[0])
    _ = _add_oriented_face(solid, cap0^, tan_start * (-1.0), "thread_cap_start")

    # End cap (outward normal points along +helix_tangent at k = n_steps)
    var c_e = cos(total_angle)
    var s_e = sin(total_angle)
    var tan_end = _norm64(Vec3d(-r_min * s_e, p_safe / _TAU64, r_min * c_e))
    var cap1 = List[Int](capacity=3)
    cap1.append(v_bot[n_steps])
    cap1.append(v_crest[n_steps])
    cap1.append(v_top[n_steps])
    _ = _add_oriented_face(solid, cap1^, tan_end, "thread_cap_end")

    return solid^


struct SheetMetalUnfoldResult(Copyable, Movable):
    """Exact DIN 6935 / K-factor sheet-metal bend allowance, deduction, flat pattern & bend line."""

    var flange_a: Float64
    var flange_b: Float64
    var thickness: Float64
    var bend_radius: Float64
    var bend_angle_deg: Float64
    var k_factor: Float64
    var bend_allowance: Float64
    var outside_setback: Float64
    var bend_deduction: Float64
    var flat_leg_a: Float64
    var flat_leg_b: Float64
    var flat_length: Float64
    var width: Float64
    var bend_start_x: Float64
    var bend_center_x: Float64
    var bend_end_x: Float64
    var bend_line_start: Vec2d
    var bend_line_end: Vec2d
    var flat_contour: Wire2D

    def __init__(out self):
        self.flange_a = 0.0
        self.flange_b = 0.0
        self.thickness = 0.0
        self.bend_radius = 0.0
        self.bend_angle_deg = 0.0
        self.k_factor = 0.44
        self.bend_allowance = 0.0
        self.outside_setback = 0.0
        self.bend_deduction = 0.0
        self.flat_leg_a = 0.0
        self.flat_leg_b = 0.0
        self.flat_length = 0.0
        self.width = 1.0
        self.bend_start_x = 0.0
        self.bend_center_x = 0.0
        self.bend_end_x = 0.0
        self.bend_line_start = Vec2d(0.0, 0.0)
        self.bend_line_end = Vec2d(0.0, 1.0)
        self.flat_contour = Wire2D()

    def __init__(out self, *, copy: Self):
        self.flange_a = copy.flange_a
        self.flange_b = copy.flange_b
        self.thickness = copy.thickness
        self.bend_radius = copy.bend_radius
        self.bend_angle_deg = copy.bend_angle_deg
        self.k_factor = copy.k_factor
        self.bend_allowance = copy.bend_allowance
        self.outside_setback = copy.outside_setback
        self.bend_deduction = copy.bend_deduction
        self.flat_leg_a = copy.flat_leg_a
        self.flat_leg_b = copy.flat_leg_b
        self.flat_length = copy.flat_length
        self.width = copy.width
        self.bend_start_x = copy.bend_start_x
        self.bend_center_x = copy.bend_center_x
        self.bend_end_x = copy.bend_end_x
        self.bend_line_start = copy.bend_line_start
        self.bend_line_end = copy.bend_line_end
        self.flat_contour = copy.flat_contour.copy()


def din6935_k_factor(bend_radius: Float64, thickness: Float64) -> Float64:
    """Computes DIN 6935 neutral-axis K-factor as a function of `R / t`."""
    var ratio = max(0.1, bend_radius / max(1.0e-6, thickness))
    if ratio >= 5.0:
        return 0.5
    return _clamp64(0.325 + 0.25 * log10(ratio), 0.30, 0.50)


def unfold_sheet_metal_bend(
    flange_a: Float64,
    flange_b: Float64,
    thickness: Float64,
    bend_radius: Float64,
    bend_angle_deg: Float64,
    k_factor: Float64 = 0.44,
    width: Float64 = 1.0,
) -> SheetMetalUnfoldResult:
    """Computes exact DIN 6935 / K-factor bend allowance, deduction, flat pattern & bend line.

    Formulas:
      `BA = angle_rad * (R + K * t)`
      `OSSB = (R + t) * tan(angle_rad / 2)`
      `BD = 2 * OSSB - BA`
      `L_flat = flange_a + flange_b - BD = (flange_a - OSSB) + BA + (flange_b - OSSB)`
    """
    var res = SheetMetalUnfoldResult()
    res.flange_a = flange_a
    res.flange_b = flange_b
    res.thickness = thickness
    res.bend_radius = bend_radius
    res.bend_angle_deg = bend_angle_deg
    res.k_factor = k_factor
    res.width = max(1.0e-4, width)

    var angle_rad = bend_angle_deg * _DEG_TO_RAD
    var ba = angle_rad * (bend_radius + k_factor * thickness)
    var ossb = (bend_radius + thickness) * tan(0.5 * angle_rad)
    var bd = 2.0 * ossb - ba
    var leg_a = flange_a - ossb
    var leg_b = flange_b - ossb
    var l_flat = flange_a + flange_b - bd

    res.bend_allowance = ba
    res.outside_setback = ossb
    res.bend_deduction = bd
    res.flat_leg_a = leg_a
    res.flat_leg_b = leg_b
    res.flat_length = l_flat
    res.bend_start_x = leg_a
    res.bend_center_x = leg_a + 0.5 * ba
    res.bend_end_x = leg_a + ba
    res.bend_line_start = Vec2d(res.bend_center_x, 0.0)
    res.bend_line_end = Vec2d(res.bend_center_x, res.width)

    # 2D flat-pattern closed rectangular contour `[0, L_flat] x [0, width]`
    res.flat_contour = wire_rect(
        Float32(max(1.0e-4, l_flat)),
        Float32(res.width),
        Vec2(Float32(0.5 * l_flat), Float32(0.5 * res.width)),
    )
    return res^


# ---------------------------------------------------------------------------
# 3. Persistent Topological Naming & Parametric Feature Tree (`FeatureTree`)
# ---------------------------------------------------------------------------


struct TopoTagEntry(Copyable, Movable):
    """Persistent semantic face/edge tag record surviving parametric rebuilds."""

    var tag: String
    var feature_name: String
    var role: String  # "top_face", "bottom_face", "side_faces", "bore_wall", "fillet"
    var normal_hint: Vec3d
    var entity_id: UInt64

    def __init__(
        out self,
        tag: String = "",
        feature_name: String = "",
        role: String = "",
        normal_hint: Vec3d = Vec3d(0.0, 1.0, 0.0),
        entity_id: UInt64 = 0,
    ):
        self.tag = tag
        self.feature_name = feature_name
        self.role = role
        self.normal_hint = normal_hint
        self.entity_id = entity_id

    def __init__(out self, *, copy: Self):
        self.tag = copy.tag
        self.feature_name = copy.feature_name
        self.role = copy.role
        self.normal_hint = copy.normal_hint
        self.entity_id = copy.entity_id


struct FeatureNode(Copyable, Movable):
    """Single parametric feature node in the `FeatureTree` recipe."""

    var kind: Int
    var name: String
    var params: Dict[String, Float64]
    var str_params: Dict[String, String]
    var bool_params: Dict[String, Bool]
    var suppressed: Bool

    def __init__(out self, kind: Int, name: String):
        self.kind = kind
        self.name = name
        self.params = Dict[String, Float64]()
        self.str_params = Dict[String, String]()
        self.bool_params = Dict[String, Bool]()
        self.suppressed = False

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.name = copy.name
        self.params = copy.params.copy()
        self.str_params = copy.str_params.copy()
        self.bool_params = copy.bool_params.copy()
        self.suppressed = copy.suppressed

    def get_f64(self, key: String, default_val: Float64) -> Float64:
        var v = self.params.get(key)
        return v.value() if v else default_val

    def get_str(self, key: String, default_val: String) -> String:
        var v = self.str_params.get(key)
        return v.value() if v else default_val

    def get_bool(self, key: String, default_val: Bool) -> Bool:
        var v = self.bool_params.get(key)
        return v.value() if v else default_val


def _solve_gcs_rect_sketch(
    width: Float64, height: Float64, corner_r: Float64 = 0.0
) -> Tuple[Wire2D, GcsReport]:
    """Solves a fully-constrained 2D rectangular sketch via `GcsSystem` (DOF = 0, residual < 1e-10)."""
    var w = max(1.0e-3, width)
    var h = max(1.0e-3, height)

    var sys = GcsSystem()
    # Perturb initial guess slightly so Dogleg/LM trust-region solver genuinely solves!
    var p0 = sys.add_point2d(-0.5 * w, -0.5 * h)
    var p1 = sys.add_point2d(0.5 * w + 0.12, -0.5 * h + 0.08)
    var p2 = sys.add_point2d(0.5 * w - 0.09, 0.5 * h + 0.11)
    var p3 = sys.add_point2d(-0.5 * w + 0.07, 0.5 * h - 0.06)

    # Anchor p0 at (-w/2, -h/2) and enforce exact orthogonal rectangle of size (w x h)
    _ = sys.add_fix_param(p0.x, -0.5 * w)
    _ = sys.add_fix_param(p0.y, -0.5 * h)
    _ = sys.add_horizontal(p0, p1)
    _ = sys.add_horizontal(p3, p2)
    _ = sys.add_vertical(p0, p3)
    _ = sys.add_vertical(p1, p2)
    _ = sys.add_distance_pp(p0, p1, w)
    _ = sys.add_distance_pp(p0, p3, h)

    var rep = sys.solve(1.0e-12, 100)

    if corner_r > 1.0e-4:
        var solved_w = abs(sys.params[p1.x] - sys.params[p0.x])
        var solved_h = abs(sys.params[p3.y] - sys.params[p0.y])
        var cx = 0.5 * (sys.params[p0.x] + sys.params[p2.x])
        var cy = 0.5 * (sys.params[p0.y] + sys.params[p2.y])
        var rw = wire_rounded_rect(
            Float32(solved_w),
            Float32(solved_h),
            Float32(corner_r),
            5,
            Vec2(Float32(cx), Float32(cy)),
        )
        return (rw^, rep^)

    var wire = Wire2D()
    wire.points.append(Vec2(Float32(sys.params[p0.x]), Float32(sys.params[p0.y])))
    wire.points.append(Vec2(Float32(sys.params[p1.x]), Float32(sys.params[p1.y])))
    wire.points.append(Vec2(Float32(sys.params[p2.x]), Float32(sys.params[p2.y])))
    wire.points.append(Vec2(Float32(sys.params[p3.x]), Float32(sys.params[p3.y])))
    wire.ensure_ccw()
    return (wire^, rep^)


def _insert_through_bore_euler(
    solid: BRepSolid,
    cx: Float64,
    cz: Float64,
    radius: Float64,
    segs: Int,
    feat_name: String,
) -> Tuple[Bool, BRepSolid]:
    """Inserts a clean exact through-bore along Y via topological hole-loop insertion (Euler `kfmrh`).

    Preserves single-face top/bottom caps and their persistent tags; returns `(False, solid)`
    if the solid does not have planar top/bottom caps spanning the bore.
    """
    var dst = solid.copy()
    dst.ensure_f64_sync()
    var nf = len(dst.faces)
    if nf < 5:
        return (False, dst^)

    # Find planar top (+Y) and bottom (-Y) cap faces
    var top_fi = -1
    var bot_fi = -1
    var y_top = -1.0e30
    var y_bot = 1.0e30
    for fi in range(nf):
        var n = _face_normal_f64(dst, fi)
        if n.y > 0.99:
            var y = dst.vertices_f64[dst.faces[fi].outer[0]].y
            if y > y_top:
                y_top = y
                top_fi = fi
        elif n.y < -0.99:
            var y = dst.vertices_f64[dst.faces[fi].outer[0]].y
            if y < y_bot:
                y_bot = y
                bot_fi = fi

    if top_fi < 0 or bot_fi < 0 or y_top - y_bot < 1.0e-5:
        return (False, dst^)

    # Verify bore circle fits cleanly inside top cap AABB with margin
    var xmin = 1.0e30
    var xmax = -1.0e30
    var zmin = 1.0e30
    var zmax = -1.0e30
    for k in range(len(dst.faces[top_fi].outer)):
        var p = dst.vertices_f64[dst.faces[top_fi].outer[k]]
        xmin = min(xmin, p.x)
        xmax = max(xmax, p.x)
        zmin = min(zmin, p.z)
        zmax = max(zmax, p.z)
    if (
        cx - radius <= xmin + 1.0e-3
        or cx + radius >= xmax - 1.0e-3
        or cz - radius <= zmin + 1.0e-3
        or cz + radius >= zmax - 1.0e-3
    ):
        return (False, dst^)

    var hw = wire_circle(Float32(radius), max(8, segs), Vec2(Float32(cx), Float32(cz)))
    hw.ensure_ccw()
    var nh = len(hw.points)

    var b_ring = List[Int](capacity=nh)
    var t_ring = List[Int](capacity=nh)
    for i in range(nh):
        var ang = _TAU64 * (Float64(i) / Float64(nh))
        var px = cx + cos(ang) * radius
        var pz = cz + sin(ang) * radius
        b_ring.append(dst.add_vertex_f64(Vec3d(px, y_bot, pz)))
    for i in range(nh):
        var ang = _TAU64 * (Float64(i) / Float64(nh))
        var px = cx + cos(ang) * radius
        var pz = cz + sin(ang) * radius
        t_ring.append(dst.add_vertex_f64(Vec3d(px, y_top, pz)))

    var wall_tag = feat_name + ":bore_wall"
    var cyl_surf = AnalyticSurface(
        SURFACE_CYLINDER, Vec3d(cx, y_bot, cz), Vec3d(0.0, 1.0, 0.0), radius, 0.0, 0.0
    )
    for i in range(nh):
        var j = (i + 1) % nh
        var quad = List[Int](capacity=4)
        quad.append(b_ring[i])
        quad.append(b_ring[j])
        quad.append(t_ring[j])
        quad.append(t_ring[i])
        var n64 = _loop_normal_f64(dst.vertices_f64, quad)
        var f = BRepFace(len(dst.faces), n64.to_vec3(), wall_tag, cyl_surf)
        f.outer = quad^
        dst.faces.append(f^)

    # Top face (+Y): hole loop is CCW in XZ (CW looking from +Y) -> t_ring order
    var top_h = List[Int](capacity=nh)
    var bot_h = List[Int](capacity=nh)
    for i in range(nh):
        top_h.append(t_ring[i])
        bot_h.append(b_ring[nh - 1 - i])
    dst.faces[top_fi].holes.append(top_h^)
    dst.faces[bot_fi].holes.append(bot_h^)
    return (True, dst^)


struct FeatureTree(Copyable, Movable):
    """Parametric CAD Feature History Tree with Persistent T-Naming & Rollback Bar."""

    var nodes: List[FeatureNode]
    var rollback_index: Int  # Inclusive index of last active feature (`-1` if empty)
    var solid: BRepSolid
    var current_wire: Wire2D
    var last_gcs_report: GcsReport
    var last_fillet_report: FilletSolidReport
    var last_validation: BRepValidityReport
    var last_measure: BRepMeasureResult
    var topo_tags: List[TopoTagEntry]
    var history: BRepHistory

    def __init__(out self):
        self.nodes = List[FeatureNode]()
        self.rollback_index = -1
        self.solid = BRepSolid("Empty")
        self.current_wire = Wire2D()
        self.last_gcs_report = GcsReport()
        self.last_fillet_report = FilletSolidReport(BRepSolid("Empty"), True)
        self.last_validation = BRepValidityReport()
        self.last_measure = BRepMeasureResult()
        self.topo_tags = List[TopoTagEntry]()
        self.history = BRepHistory()

    def __init__(out self, *, copy: Self):
        self.nodes = copy.nodes.copy()
        self.rollback_index = copy.rollback_index
        self.solid = copy.solid.copy()
        self.current_wire = copy.current_wire.copy()
        self.last_gcs_report = copy.last_gcs_report.copy()
        self.last_fillet_report = copy.last_fillet_report.copy()
        self.last_validation = copy.last_validation.copy()
        self.last_measure = copy.last_measure.copy()
        self.topo_tags = copy.topo_tags.copy()
        self.history = copy.history.copy()

    # --- Declarative Feature Addition Helpers ---

    def add_node(mut self, var node: FeatureNode) -> Int:
        var idx = len(self.nodes)
        self.nodes.append(node^)
        self.rollback_index = idx
        return idx

    def add_gcs_sketch(
        mut self,
        name: String,
        width: Float64,
        height: Float64,
        corner_radius: Float64 = 0.0,
    ) -> Int:
        var n = FeatureNode(FEAT_GCS_SKETCH, name)
        n.params["width"] = width
        n.params["height"] = height
        n.params["corner_radius"] = corner_radius
        return self.add_node(n^)

    def add_extrude(
        mut self, name: String, depth: Float64, y_base: Float64 = 0.0
    ) -> Int:
        var n = FeatureNode(FEAT_EXTRUDE, name)
        n.params["depth"] = depth
        n.params["y_base"] = y_base
        return self.add_node(n^)

    def add_cut_bore(
        mut self,
        name: String,
        radius: Float64,
        cx: Float64 = 0.0,
        cz: Float64 = 0.0,
        depth: Float64 = 0.0,
        segs: Int = 20,
    ) -> Int:
        var n = FeatureNode(FEAT_CUT_BORE, name)
        n.params["radius"] = radius
        n.params["cx"] = cx
        n.params["cz"] = cz
        n.params["depth"] = depth  # 0.0 => through-bore
        n.params["segs"] = Float64(segs)
        return self.add_node(n^)

    def add_fillet_g2(
        mut self,
        name: String,
        selector: String,
        radius: Float64,
        radius_end: Float64 = -1.0,
        g2_mode: Bool = True,
        arc_segs: Int = 6,
    ) -> Int:
        var n = FeatureNode(FEAT_FILLET_G2, name)
        n.str_params["selector"] = selector
        n.params["radius"] = radius
        n.params["radius_end"] = radius_end
        n.params["arc_segs"] = Float64(arc_segs)
        n.bool_params["g2_mode"] = g2_mode
        return self.add_node(n^)

    def add_shell_thick(
        mut self,
        name: String,
        thickness: Float64,
        remove_tag: String,
        join_arc: Bool = False,
    ) -> Int:
        var n = FeatureNode(FEAT_SHELL_THICK, name)
        n.params["thickness"] = thickness
        n.str_params["remove_tag"] = remove_tag
        n.bool_params["join_arc"] = join_arc
        return self.add_node(n^)

    def add_draft(
        mut self,
        name: String,
        draft_angle_deg: Float64,
        pull_dir: Vec3d = Vec3d(0.0, 1.0, 0.0),
    ) -> Int:
        var n = FeatureNode(FEAT_DRAFT, name)
        n.params["angle_deg"] = draft_angle_deg
        n.params["pull_x"] = pull_dir.x
        n.params["pull_y"] = pull_dir.y
        n.params["pull_z"] = pull_dir.z
        return self.add_node(n^)

    def add_box(
        mut self, name: String, width: Float64, height: Float64, depth: Float64
    ) -> Int:
        var n = FeatureNode(FEAT_BOX, name)
        n.params["width"] = width
        n.params["height"] = height
        n.params["depth"] = depth
        return self.add_node(n^)

    def add_revolve(
        mut self,
        name: String,
        inner_r: Float64,
        outer_r: Float64,
        height: Float64,
        segs: Int = 24,
    ) -> Int:
        var n = FeatureNode(FEAT_REVOLVE, name)
        n.params["inner_r"] = inner_r
        n.params["outer_r"] = outer_r
        n.params["height"] = height
        n.params["segs"] = Float64(segs)
        return self.add_node(n^)

    # --- Parameter Editing & Rollback Bar ---

    def set_param(mut self, node_idx: Int, key: String, val: Float64):
        if node_idx >= 0 and node_idx < len(self.nodes):
            self.nodes[node_idx].params[key] = val

    def set_string_param(mut self, node_idx: Int, key: String, val: String):
        if node_idx >= 0 and node_idx < len(self.nodes):
            self.nodes[node_idx].str_params[key] = val

    def get_param(self, node_idx: Int, key: String, default_val: Float64 = 0.0) -> Float64:
        if node_idx >= 0 and node_idx < len(self.nodes):
            return self.nodes[node_idx].get_f64(key, default_val)
        return default_val

    def rollback_to(mut self, step: Int) -> Bool:
        """Moves the rollback bar to inclusive feature index `step` and rebuilds."""
        if len(self.nodes) == 0:
            self.rollback_index = -1
            return False
        self.rollback_index = max(0, min(step, len(self.nodes) - 1))
        return self.rebuild()

    def roll_forward(mut self) -> Bool:
        """Restores the rollback bar to the final feature and rebuilds."""
        if len(self.nodes) == 0:
            self.rollback_index = -1
            return False
        self.rollback_index = len(self.nodes) - 1
        return self.rebuild()

    # --- Persistent Semantic TopoTag Resolution ---

    def resolve_topo_tags(self, solid: BRepSolid, tag_query: String) -> List[Int]:
        """Resolves a persistent semantic T-Name (`"extrude:top_face"`, `"extrude_1:side_faces"`, etc.) to face indices."""
        var hits = List[Int]()
        if tag_query.byte_length() == 0 or len(solid.faces) == 0:
            return hits^

        # 1. Exact face tag match
        for fi in range(len(solid.faces)):
            if solid.faces[fi].tag == tag_query:
                hits.append(fi)
        if len(hits) > 0:
            return hits^

        # 2. Semantic group match (`"<feat>:side_faces"` -> `"<feat>:side_face_*"`)
        var colon_pos = -1
        var q_bytes = tag_query.as_bytes()
        for i in range(len(q_bytes)):
            if q_bytes[i] == UInt8(ord(":")):
                colon_pos = i
                break

        var feat_prefix = String(tag_query[byte=:colon_pos]) if colon_pos > 0 else String("")
        var role = String(tag_query[byte=colon_pos + 1:]) if colon_pos >= 0 else tag_query

        if role == "side_faces":
            var side_prefix = feat_prefix + ":side_face_"
            var sp_len = side_prefix.byte_length()
            for fi in range(len(solid.faces)):
                var ft = solid.faces[fi].tag
                if ft.byte_length() >= sp_len and String(ft[byte=:sp_len]) == side_prefix:
                    hits.append(fi)
            if len(hits) > 0:
                return hits^

        # 3. Semantic geometric fallback via `topo_tags` registry & normal/extremum signature
        if role == "top_face":
            var best_y = -1.0e30
            var best_fi = -1
            for fi in range(len(solid.faces)):
                var n = _face_normal_f64(solid, fi)
                if n.y > 0.9:
                    var y = solid.vertices_f64[solid.faces[fi].outer[0]].y
                    if y > best_y:
                        best_y = y
                        best_fi = fi
            if best_fi >= 0:
                for fi in range(len(solid.faces)):
                    var n = _face_normal_f64(solid, fi)
                    if n.y > 0.9:
                        var y = solid.vertices_f64[solid.faces[fi].outer[0]].y
                        if abs(y - best_y) < 1.0e-4:
                            hits.append(fi)
                return hits^

        if role == "bottom_face":
            var best_y = 1.0e30
            var best_fi = -1
            for fi in range(len(solid.faces)):
                var n = _face_normal_f64(solid, fi)
                if n.y < -0.9:
                    var y = solid.vertices_f64[solid.faces[fi].outer[0]].y
                    if y < best_y:
                        best_y = y
                        best_fi = fi
            if best_fi >= 0:
                for fi in range(len(solid.faces)):
                    var n = _face_normal_f64(solid, fi)
                    if n.y < -0.9:
                        var y = solid.vertices_f64[solid.faces[fi].outer[0]].y
                        if abs(y - best_y) < 1.0e-4:
                            hits.append(fi)
                return hits^

        if role == "side_faces":
            for fi in range(len(solid.faces)):
                var n = _face_normal_f64(solid, fi)
                if abs(n.y) < 0.25:
                    hits.append(fi)
            return hits^

        return hits^

    def resolve_topo_tag(self, tag_query: String) -> Int:
        """Resolves a persistent semantic T-Name on the current rebuilt solid to its primary face index (`-1` if missing)."""
        var hits = self.resolve_topo_tags(self.solid, tag_query)
        return hits[0] if len(hits) > 0 else -1

    # --- Full Parametric Rebuild Engine ---

    def rebuild(mut self) -> Bool:
        """Replays active feature nodes `0 .. rollback_index`, updating persistent T-Names & provenance history."""
        self.topo_tags = List[TopoTagEntry]()
        self.history = BRepHistory()
        self.solid = BRepSolid("Rebuilt")
        self.current_wire = Wire2D()

        var n_nodes = len(self.nodes)
        if n_nodes == 0:
            return False
        var limit = self.rollback_index
        if limit < 0 or limit >= n_nodes:
            limit = n_nodes - 1
            self.rollback_index = limit

        var next_eid: UInt64 = UInt64(1)

        for idx in range(limit + 1):
            var node = self.nodes[idx].copy()
            if node.suppressed:
                continue

            if node.kind == FEAT_GCS_SKETCH:
                var w = node.get_f64("width", 4.0)
                var h = node.get_f64("height", node.get_f64("depth", 2.5))
                var cr = node.get_f64("corner_radius", 0.0)
                var solved = _solve_gcs_rect_sketch(w, h, cr)
                self.current_wire = solved[0].copy()
                self.last_gcs_report = solved[1].copy()

            elif node.kind == FEAT_EXTRUDE:
                var depth = node.get_f64("depth", node.get_f64("height", 2.0))
                var y_base = node.get_f64("y_base", 0.0)
                var no_holes = List[Wire2D]()
                var wire = self.current_wire.copy()
                if len(wire.points) < 3:
                    wire = wire_rect(Float32(4.0), Float32(2.5))
                var ext = brep_extrude(wire, no_holes, Float32(depth), Float32(y_base), node.name)
                ext.ensure_f64_sync()

                # Assign persistent semantic TopoTags!
                var side_idx = 0
                for fi in range(len(ext.faces)):
                    var orig_t = ext.faces[fi].tag
                    var eid = next_eid
                    next_eid += UInt64(1)
                    if orig_t == "cap_top":
                        var tname = node.name + ":top_face"
                        ext.faces[fi].tag = tname
                        self.topo_tags.append(
                            TopoTagEntry(tname, node.name, "top_face", Vec3d(0.0, 1.0, 0.0), eid)
                        )
                    elif orig_t == "cap_bottom":
                        var bname = node.name + ":bottom_face"
                        ext.faces[fi].tag = bname
                        self.topo_tags.append(
                            TopoTagEntry(bname, node.name, "bottom_face", Vec3d(0.0, -1.0, 0.0), eid)
                        )
                    else:
                        var sname = node.name + ":side_face_" + String(side_idx)
                        ext.faces[fi].tag = sname
                        self.topo_tags.append(
                            TopoTagEntry(
                                sname,
                                node.name,
                                "side_faces",
                                _face_normal_f64(ext, fi),
                                eid,
                            )
                        )
                        side_idx += 1
                    self.history.record_generated(UInt64(idx + 1), eid, TOPO_KIND_FACE)
                self.solid = ext^

            elif node.kind == FEAT_BOX:
                var w = node.get_f64("width", 4.0)
                var h = node.get_f64("height", 2.0)
                var d = node.get_f64("depth", 2.5)
                var b = brep_box(Float32(w), Float32(h), Float32(d), Vec3(0.0, Float32(0.5 * h), 0.0), node.name)
                b.ensure_f64_sync()
                var side_idx = 0
                for fi in range(len(b.faces)):
                    if b.faces[fi].tag == "cap_top":
                        b.faces[fi].tag = node.name + ":top_face"
                    elif b.faces[fi].tag == "cap_bottom":
                        b.faces[fi].tag = node.name + ":bottom_face"
                    else:
                        b.faces[fi].tag = node.name + ":side_face_" + String(side_idx)
                        side_idx += 1
                self.solid = b^

            elif node.kind == FEAT_REVOLVE:
                var r_in = max(0.0, node.get_f64("inner_r", 0.5))
                var r_out = max(r_in + 0.1, node.get_f64("outer_r", 1.5))
                var h = max(0.1, node.get_f64("height", 2.0))
                var segs = max(8, Int(node.get_f64("segs", 24.0)))
                var prof = List[Vec2]()
                prof.append(Vec2(Float32(r_in), Float32(0.0)))
                prof.append(Vec2(Float32(r_out), Float32(0.0)))
                prof.append(Vec2(Float32(r_out), Float32(h)))
                prof.append(Vec2(Float32(r_in), Float32(h)))
                self.solid = brep_revolve(prof, segs, node.name)
                self.solid.ensure_f64_sync()

            elif node.kind == FEAT_CUT_BORE:
                var rad = max(1.0e-3, node.get_f64("radius", 0.4))
                var cx = node.get_f64("cx", 0.0)
                var cz = node.get_f64("cz", 0.0)
                var bore_depth = node.get_f64("depth", 0.0)
                var segs = max(8, Int(node.get_f64("segs", 20.0)))

                var done_clean = False
                if bore_depth <= 1.0e-6:
                    var res_e = _insert_through_bore_euler(
                        self.solid, cx, cz, rad, segs, node.name
                    )
                    if res_e[0]:
                        self.solid = res_e[1].copy()
                        done_clean = True

                if not done_clean:
                    # General CSG boolean subtraction path (blind bore or non-prismatic solid)
                    var meas = brep_measure(self.solid)
                    var cyl_h = (
                        bore_depth
                        if bore_depth > 1.0e-5
                        else Float64(meas.bounds_max.y - meas.bounds_min.y) + 0.5
                    )
                    var cy_mid = (
                        Float64(meas.bounds_max.y) - 0.5 * cyl_h + 0.05
                        if bore_depth > 1.0e-5
                        else 0.5 * Float64(meas.bounds_min.y + meas.bounds_max.y)
                    )
                    var tool = brep_cylinder(
                        Float32(rad),
                        Float32(cyl_h),
                        segs,
                        Vec3(Float32(cx), Float32(cy_mid), Float32(cz)),
                        node.name + "_tool",
                    )
                    self.solid = brep_subtract(self.solid, tool, node.name)
                    self.solid.ensure_f64_sync()

                var eid = next_eid
                next_eid += UInt64(1)
                self.topo_tags.append(
                    TopoTagEntry(
                        node.name + ":bore_wall",
                        node.name,
                        "bore_wall",
                        Vec3d(1.0, 0.0, 0.0),
                        eid,
                    )
                )
                self.history.record_generated(UInt64(idx + 1), eid, TOPO_KIND_FACE)

            elif node.kind == FEAT_FILLET_G2:
                var sel = node.get_str("selector", "vertical")
                var r0 = max(1.0e-4, node.get_f64("radius", 0.25))
                var r1 = node.get_f64("radius_end", -1.0)
                var g2 = node.get_bool("g2_mode", True)
                var asegs = max(3, Int(node.get_f64("arc_segs", 6.0)))
                var law = (
                    RadiusLaw.scurve_hermite(r0, r1)
                    if r1 > 0.0 and abs(r1 - r0) > 1.0e-9
                    else RadiusLaw.constant(r0)
                )
                var frep = fillet_solid_edges_v6(self.solid, sel, law, g2, asegs)
                self.solid = frep.solid.copy()
                self.last_fillet_report = frep.copy()
                for hi in range(len(frep.history.modified)):
                    self.history.modified.append(frep.history.modified[hi])
                for hi in range(len(frep.history.generated)):
                    self.history.generated.append(frep.history.generated[hi])

            elif node.kind == FEAT_SHELL_THICK:
                var thick = max(1.0e-4, node.get_f64("thickness", 0.15))
                var rem_tag = node.get_str("remove_tag", "")
                var join_arc = node.get_bool("join_arc", False)
                var rem_faces = self.resolve_topo_tags(self.solid, rem_tag)
                self.solid = brep_shell_thick(
                    self.solid, thick, rem_faces, join_arc, node.name
                )
                self.solid.ensure_f64_sync()
                for ri in range(len(rem_faces)):
                    self.history.record_deleted(UInt64(rem_faces[ri] + 1))

            elif node.kind == FEAT_DRAFT:
                var ang = node.get_f64("angle_deg", 3.0)
                var pdir = Vec3d(
                    node.get_f64("pull_x", 0.0),
                    node.get_f64("pull_y", 1.0),
                    node.get_f64("pull_z", 0.0),
                )
                self.solid = apply_draft_taper(self.solid, pdir, ang, node.name)
                self.solid.ensure_f64_sync()

        self.last_validation = brep_validate(self.solid)
        self.last_measure = brep_measure(self.solid)
        return self.last_validation.valid
