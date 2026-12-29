"""Exact Analytical HLR Blueprints, B-Rep ShapeFix Healing & Commercial STEP Compatibility (`flint.procedural.hlr_shapefix`).

100% Pure Mojo 1.3 clean-room CAD production pipeline:
  1. Exact Analytical Hidden-Line Removal (`compute_hlr_projection`, `export_hlr_svg`):
     - Extracts sharp topological crease edges and curved-surface silhouette edges
       where adjacent face dot products `(N1 · V)` and `(N2 · V)` change sign.
     - Projects candidate edges to Float64 2D orthographic/isometric view coordinates `(u, v, z)`.
     - Splits every 2D projected edge at all 2D edge-edge crossings plus midpoint subdivisions
       so visibility transitions at occlusion boundaries are crisp.
     - Classifies each sub-segment midpoint against all solid faces using Float64 ray-triangle
       depth testing (`z_face < z_seg - 1e-5` -> `HLR_HIDDEN`, else `HLR_VISIBLE`).
     - Renders standards-compliant 1200x900 ISO Third-Angle 3-View + Isometric SVG blueprints
       with solid visible lines, `stroke-dasharray="6 4"` hidden lines, centerlines, and mm dimensions.
  2. B-Rep ShapeFix Healing (`shapefix_heal_solid`, `ShapeFixReport`):
     - Spatial vertex welding within `heal_tol` using 27-neighbor exact Euclidean distance lookup
       (eliminating spatial hash grid-boundary misses).
     - Degenerate zero-area / duplicate-vertex sliver face removal and orphaned vertex compaction.
     - Inconsistent face winding repair via BFS half-edge adjacency propagation and exact Float64
       signed-volume outward orientation verification.
  3. Commercial Third-Party STEP Compatibility Parser (`import_commercial_step_v6`, `CommercialStepReport`):
     - Built on `StepLexer` & `parse_step_f64` (`flint.procedural.step_ap242`).
     - Parses real-world OpenCASCADE 7.x / FreeCAD 1.0 / SolidWorks / NIST CAx-IF AP214 & AP242 idioms:
       * Complex multi-line combined `BOUNDED_SURFACE` + `B_SPLINE_SURFACE` +
         `B_SPLINE_SURFACE_WITH_KNOTS` + `RATIONAL_B_SPLINE_SURFACE` + `REPRESENTATION_ITEM` + `SURFACE`.
       * Complex combined `CONVERSION_BASED_UNIT` + `LENGTH_UNIT` + `NAMED_UNIT` (`INCH` = `0.0254 m`,
         `FOOT` = `0.3048 m`), `SI_UNIT` (`.MILLI.`, `.METRE.`, etc.) & `GLOBAL_UNIT_ASSIGNED_CONTEXT`.
       * `ADVANCED_BREP_SHAPE_REPRESENTATION`, `MANIFOLD_SURFACE_SHAPE_REPRESENTATION`,
         `PCURVE` + `DEFINITIONAL_REPRESENTATION`, `SURFACE_CURVE`, `SEAM_CURVE`,
         `NEXT_ASSEMBLY_USAGE_OCCURRENCE` + `CONTEXT_DEPENDENT_SHAPE_REPRESENTATION`,
         `STYLED_ITEM` + `COLOUR_RGB`, `ELLIPSE`, `SURFACE_OF_REVOLUTION`,
         `SURFACE_OF_LINEAR_EXTRUSION`, `BREP_WITH_VOIDS`, `OPEN_SHELL`, and
         `MAPPED_ITEM` + `REPRESENTATION_MAP` + `CARTESIAN_TRANSFORMATION_OPERATOR_3D`.
"""

from std.collections import Dict, List
from std.math import abs, acos, atan2, cos, floor, isfinite, max, min, round, sin, sqrt
from std.memory import bitcast

from flint.core.math import Vec2, Vec3
from flint.procedural.brep import (
    AnalyticSurface,
    BRepFace,
    BRepSolid,
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    SURFACE_SPHERE,
    SURFACE_TORUS,
    Vec3d,
    Wire2D,
    brep_box,
    brep_cylinder,
    brep_extrude,
    triangulate_brep_face,
    wire_circle,
    wire_rect,
)
from flint.procedural.brep_boolean_v6 import (
    TrimmedBRepSolid,
    tessellate_trimmed_brep_watertight,
    transform_trimmed_solid,
)
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.cad_nurbs_gpu import broadphase_aabb_pairs_gpu
from flint.procedural.geom_kernel import (
    GEOM_PI,
    GEOM_TAU,
    AnalyticSurf3D,
    CoEdge,
    Frame3d,
    NurbsCurve2D,
    NurbsCurve3D,
    NurbsSurface3D,
    PCurve2D,
    TrimmedFace,
    UVLoop,
    Vec2d,
    Vec4d,
    basis_funs,
    clamp_f64,
    find_span,
    make_averaged_knots,
    solve_linear_multi_rhs,
    vec3d_dist,
    vec3d_dist_sq,
    vec3d_neg,
    vec3d_normalize,
    wrap_angle_tau,
)
from flint.procedural.gregory_blend import (
    offset_analytic_surface_3d,
    offset_nurbs_surface,
)
from flint.procedural.step_ap242 import (
    STEP_ARG_ENUM,
    STEP_ARG_FLOAT,
    STEP_ARG_INT,
    STEP_ARG_LIST,
    STEP_ARG_REF,
    STEP_ARG_STRING,
    STEP_ARG_TYPED,
    StepEntity,
    StepLexer,
    parse_step_f64,
)

# HLR visibility flags
comptime HLR_VISIBLE: Int = 0
comptime HLR_HIDDEN: Int = 1

# HLR edge classification flags
comptime HLR_EDGE_CREASE: Int = 0
comptime HLR_EDGE_SILHOUETTE: Int = 1
comptime HLR_EDGE_BOUNDARY: Int = 2

comptime _HLR_PI: Float64 = 3.14159265358979323846


# ============================================================================
# Shared Float64 Geometry & Hashing Utilities
# ============================================================================


@always_inline
def _norm_f64(v: Vec3d) -> Vec3d:
    var l = v.length()
    if l > 1.0e-15:
        return Vec3d(v.x / l, v.y / l, v.z / l)
    return Vec3d(0.0, 1.0, 0.0)


@always_inline
def _undir_edge_key(a: Int, b: Int) -> UInt64:
    var lo = a if a < b else b
    var hi = b if a < b else a
    return (UInt64(lo) << UInt64(32)) | UInt64(hi)


@always_inline
def _splitmix64(x: UInt64) -> UInt64:
    var z = x + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> UInt64(30))) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> UInt64(27))) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> UInt64(31))


@always_inline
def _cell_hash(ix: Int64, iy: Int64, iz: Int64) -> UInt64:
    var hx = _splitmix64(bitcast[DType.uint64](ix))
    var hy = _splitmix64(hx ^ bitcast[DType.uint64](iy) ^ UInt64(0x9E3779B97F4A7C15))
    return _splitmix64(hy ^ bitcast[DType.uint64](iz) ^ UInt64(0xBF58476D1CE4E5B9))


def _solid_verts_f64(solid: BRepSolid) -> List[Vec3d]:
    """Extract synchronized Float64 vertex array respecting direct `vertices` edits."""
    var nv = len(solid.vertices)
    var res = List[Vec3d](capacity=nv)
    var has_f64 = len(solid.vertices_f64) == nv
    for i in range(nv):
        var vf32 = Vec3d.from_vec3(solid.vertices[i])
        if has_f64:
            var vf64 = solid.vertices_f64[i]
            var diff = (vf32 - vf64).length()
            if diff <= 1.0e-6:
                res.append(vf64)
            else:
                res.append(vf32)
        else:
            res.append(vf32)
    return res^


def _loop_newell_vec(verts: List[Vec3d], loop: List[Int]) -> Vec3d:
    """Compute Newell vector (magnitude = 2 * polygon area) in Float64."""
    var n = len(loop)
    var nx = 0.0
    var ny = 0.0
    var nz = 0.0
    for i in range(n):
        var ia = loop[i]
        var ib = loop[(i + 1) % n]
        if ia < 0 or ia >= len(verts) or ib < 0 or ib >= len(verts):
            continue
        var a = verts[ia]
        var b = verts[ib]
        nx += (a.y - b.y) * (a.z + b.z)
        ny += (a.z - b.z) * (a.x + b.x)
        nz += (a.x - b.x) * (a.y + b.y)
    return Vec3d(nx, ny, nz)


def _loop_normal_f64(verts: List[Vec3d], loop: List[Int], fallback: Vec3d) -> Vec3d:
    var nv = _loop_newell_vec(verts, loop)
    var l = nv.length()
    if l > 1.0e-14:
        return Vec3d(nv.x / l, nv.y / l, nv.z / l)
    return _norm_f64(fallback)


def _to_upper_ascii(s: String) -> String:
    var bytes = s.as_bytes()
    var res = String("")
    for i in range(len(bytes)):
        var b = bytes[i]
        if b >= UInt8(ord("a")) and b <= UInt8(ord("z")):
            res += chr(Int(b) - 32)
        else:
            res += String(s[byte=i : i + 1])
    return res^


def _fmt_f64_2(v: Float64) -> String:
    """Format a Float64 to 2 decimal places cleanly for SVG coordinates and dimensions."""
    if not isfinite(v):
        return "0.00"
    var neg = v < 0.0
    var a = -v if neg else v
    var scaled = Int64(round(a * 100.0))
    if scaled == 0:
        return "0.00"
    var whole = scaled // Int64(100)
    var frac = scaled % Int64(100)
    var frac_str = ("0" + String(frac)) if frac < 10 else String(frac)
    var prefix = "-" if neg else ""
    return prefix + String(whole) + "." + frac_str


def _xml_escape(s: String) -> String:
    var bytes = s.as_bytes()
    var res = String("")
    for i in range(len(bytes)):
        var b = bytes[i]
        if b == UInt8(ord("&")):
            res += "&amp;"
        elif b == UInt8(ord("<")):
            res += "&lt;"
        elif b == UInt8(ord(">")):
            res += "&gt;"
        elif b == UInt8(ord("\"")):
            res += "&quot;"
        else:
            res += String(s[byte=i : i + 1])
    return res^


def _sort_f64_inplace(mut vals: List[Float64]):
    """Simple deterministic insertion sort for small parameter split lists."""
    var n = len(vals)
    for i in range(1, n):
        var key = vals[i]
        var j = i - 1
        while j >= 0 and vals[j] > key:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = key


# ============================================================================
# Convenience Parametric Solid Builders (also validates brep imports)
# ============================================================================


def make_hlr_hollow_plate(
    width: Float32 = 0.12,
    depth: Float32 = 0.08,
    thickness: Float32 = 0.025,
    hole_radius: Float32 = 0.02,
    hole_segs: Int = 24,
) -> BRepSolid:
    """Builds a rectangular plate with a centered cylindrical through-hole for HLR blueprints."""
    var outer = wire_rect(width, depth)
    var holes = List[Wire2D]()
    holes.append(wire_circle(hole_radius, hole_segs))
    return brep_extrude(outer, holes, thickness, -thickness * Float32(0.5), "HollowPlate")


def make_hlr_sample_box(
    width: Float32 = 0.10,
    height: Float32 = 0.06,
    depth: Float32 = 0.08,
) -> BRepSolid:
    return brep_box(width, height, depth, Vec3(0.0, 0.0, 0.0), "SampleBox")


def make_hlr_sample_cylinder(
    radius: Float32 = 0.04,
    height: Float32 = 0.10,
    segs: Int = 24,
) -> BRepSolid:
    return brep_cylinder(radius, height, segs, Vec3(0.0, 0.0, 0.0), "SampleCylinder")


# ============================================================================
# 1. Exact Analytical Hidden-Line Removal (HLR) & ISO Third-Angle SVG Export
# ============================================================================


@fieldwise_init
struct HlrSegment2D(Copyable, ImplicitlyCopyable, Movable):
    """Projected 2D HLR sub-segment with Float64 depth endpoints and visibility tag."""

    var u0: Float64
    var v0: Float64
    var z0: Float64
    var u1: Float64
    var v1: Float64
    var z1: Float64
    var visibility: Int
    var edge_kind: Int
    var face_a: Int
    var face_b: Int


struct HlrProjection(Copyable, Movable):
    """Complete exact orthographic/isometric HLR projection result."""

    var segments: List[HlrSegment2D]
    var visible_segs: Int
    var hidden_segs: Int
    var visible_edges: Int
    var hidden_edges: Int
    var crease_edges: Int
    var silhouette_edges: Int
    var u_min: Float64
    var u_max: Float64
    var v_min: Float64
    var v_max: Float64
    var view_dir: Vec3d
    var up_dir: Vec3d
    var right_axis: Vec3d
    var up_axis: Vec3d
    var forward_axis: Vec3d

    def __init__(out self):
        self.segments = List[HlrSegment2D]()
        self.visible_segs = 0
        self.hidden_segs = 0
        self.visible_edges = 0
        self.hidden_edges = 0
        self.crease_edges = 0
        self.silhouette_edges = 0
        self.u_min = 0.0
        self.u_max = 0.0
        self.v_min = 0.0
        self.v_max = 0.0
        self.view_dir = Vec3d(0.0, 0.0, 1.0)
        self.up_dir = Vec3d(0.0, 1.0, 0.0)
        self.right_axis = Vec3d(1.0, 0.0, 0.0)
        self.up_axis = Vec3d(0.0, 1.0, 0.0)
        self.forward_axis = Vec3d(0.0, 0.0, -1.0)

    def __init__(out self, *, copy: Self):
        self.segments = copy.segments.copy()
        self.visible_segs = copy.visible_segs
        self.hidden_segs = copy.hidden_segs
        self.visible_edges = copy.visible_edges
        self.hidden_edges = copy.hidden_edges
        self.crease_edges = copy.crease_edges
        self.silhouette_edges = copy.silhouette_edges
        self.u_min = copy.u_min
        self.u_max = copy.u_max
        self.v_min = copy.v_min
        self.v_max = copy.v_max
        self.view_dir = copy.view_dir
        self.up_dir = copy.up_dir
        self.right_axis = copy.right_axis
        self.up_axis = copy.up_axis
        self.forward_axis = copy.forward_axis


comptime HlrResult = HlrProjection


@fieldwise_init
struct _ProjEdge(Copyable, ImplicitlyCopyable, Movable):
    var u0: Float64
    var v0: Float64
    var z0: Float64
    var u1: Float64
    var v1: Float64
    var z1: Float64
    var min_u: Float64
    var max_u: Float64
    var min_v: Float64
    var max_v: Float64
    var edge_kind: Int
    var face_a: Int
    var face_b: Int


@fieldwise_init
struct _ProjTri(Copyable, ImplicitlyCopyable, Movable):
    var au: Float64
    var av: Float64
    var az: Float64
    var bu: Float64
    var bv: Float64
    var bz: Float64
    var cu: Float64
    var cv: Float64
    var cz: Float64
    var inv_denom: Float64
    var min_u: Float64
    var max_u: Float64
    var min_v: Float64
    var max_v: Float64
    var face_idx: Int


struct _EdgeIncidence(Copyable, Movable):
    var v0: Int
    var v1: Int
    var faces: List[Int]

    def __init__(out self, v0: Int = 0, v1: Int = 0):
        self.v0 = v0
        self.v1 = v1
        self.faces = List[Int]()

    def __init__(out self, *, copy: Self):
        self.v0 = copy.v0
        self.v1 = copy.v1
        self.faces = copy.faces.copy()


def _build_view_basis(view_dir: Vec3d, up_dir: Vec3d) -> Tuple[Vec3d, Vec3d, Vec3d, Vec3d]:
    """Build orthonormal `(eye_dir, right_axis, up_axis, forward_axis)` view basis.

    `eye_dir` points from origin toward camera.
    `forward_axis = -eye_dir` points into the scene so smaller `z = p · forward_axis` is closer to viewer.
    """
    var eye = _norm_f64(view_dir)
    if view_dir.length() <= 1.0e-15:
        eye = Vec3d(0.0, 0.0, 1.0)
    var up_ref = _norm_f64(up_dir) if up_dir.length() > 1.0e-15 else Vec3d(0.0, 1.0, 0.0)
    if abs(eye.dot(up_ref)) > 0.999:
        if abs(eye.y) > 0.99:
            up_ref = Vec3d(0.0, 0.0, -1.0)
        else:
            up_ref = Vec3d(0.0, 1.0, 0.0)
    var rx = _norm_f64(up_ref.cross(eye))
    var ux = _norm_f64(eye.cross(rx))
    var fwd = Vec3d(-eye.x, -eye.y, -eye.z)
    return (eye, rx, ux, fwd)


def _is_occluded_by_tris(
    tris: List[_ProjTri],
    u_mid: Float64,
    v_mid: Float64,
    z_mid: Float64,
) -> Bool:
    """Float64 ray-triangle depth test: `z_face < z_mid - 1e-5` -> occluded (`HLR_HIDDEN`)."""
    var nt = len(tris)
    for ti in range(nt):
        ref tri = tris[ti]
        if (
            u_mid < tri.min_u - 1.0e-7
            or u_mid > tri.max_u + 1.0e-7
            or v_mid < tri.min_v - 1.0e-7
            or v_mid > tri.max_v + 1.0e-7
        ):
            continue
        var dbu = tri.bu - tri.au
        var dbv = tri.bv - tri.av
        var dcu = tri.cu - tri.au
        var dcv = tri.cv - tri.av
        var pu = u_mid - tri.au
        var pv = v_mid - tri.av
        var w1 = (pu * dcv - pv * dcu) * tri.inv_denom
        if w1 < -1.0e-6 or w1 > 1.0 + 1.0e-6:
            continue
        var w2 = (dbu * pv - dbv * pu) * tri.inv_denom
        if w2 < -1.0e-6 or w1 + w2 > 1.0 + 1.0e-6:
            continue
        var w0 = 1.0 - w1 - w2
        if w0 >= -1.0e-6:
            var z_face = w0 * tri.az + w1 * tri.bz + w2 * tri.cz
            if z_face < z_mid - 1.0e-5:
                return True
    return False


def compute_hlr_projection(
    solid: BRepSolid,
    view_dir: Vec3d,
    up_dir: Vec3d = Vec3d(0.0, 1.0, 0.0),
    crease_angle_deg: Float64 = 28.0,
) -> HlrProjection:
    """Compute exact analytical Hidden-Line Removal projection for a `BRepSolid`."""
    var proj = HlrProjection()
    var basis = _build_view_basis(view_dir, up_dir)
    var eye_dir = basis[0]
    var rx = basis[1]
    var ux = basis[2]
    var fwd = basis[3]

    proj.view_dir = eye_dir
    proj.up_dir = up_dir
    proj.right_axis = rx
    proj.up_axis = ux
    proj.forward_axis = fwd

    var nf = len(solid.faces)
    var nv = len(solid.vertices)
    if nf == 0 or nv == 0:
        return proj^

    var verts64 = _solid_verts_f64(solid)

    # 1. Exact Float64 face normals & unique undirected edge incidence map
    var face_normals = List[Vec3d](capacity=nf)
    var edge_map = Dict[UInt64, Int]()
    var edges = List[_EdgeIncidence]()

    for fi in range(nf):
        ref f = solid.faces[fi]
        var f_norm = _loop_normal_f64(verts64, f.outer, Vec3d.from_vec3(f.normal))
        face_normals.append(f_norm)

        var no = len(f.outer)
        for k in range(no):
            var a = f.outer[k]
            var b = f.outer[(k + 1) % no]
            if a == b or a < 0 or a >= nv or b < 0 or b >= nv:
                continue
            var key = _undir_edge_key(a, b)
            var found = edge_map.get(key)
            if found:
                var eidx = found.value()
                var dup = False
                for m in range(len(edges[eidx].faces)):
                    if edges[eidx].faces[m] == fi:
                        dup = True
                        break
                if not dup:
                    edges[eidx].faces.append(fi)
            else:
                var lo = a if a < b else b
                var hi = b if a < b else a
                var inc = _EdgeIncidence(lo, hi)
                inc.faces.append(fi)
                edge_map[key] = len(edges)
                edges.append(inc^)

        for hi_idx in range(len(f.holes)):
            var nh = len(f.holes[hi_idx])
            for k in range(nh):
                var a = f.holes[hi_idx][k]
                var b = f.holes[hi_idx][(k + 1) % nh]
                if a == b or a < 0 or a >= nv or b < 0 or b >= nv:
                    continue
                var key = _undir_edge_key(a, b)
                var found = edge_map.get(key)
                if found:
                    var eidx = found.value()
                    var dup = False
                    for m in range(len(edges[eidx].faces)):
                        if edges[eidx].faces[m] == fi:
                            dup = True
                            break
                    if not dup:
                        edges[eidx].faces.append(fi)
                else:
                    var lo = a if a < b else b
                    var hi = b if a < b else a
                    var inc = _EdgeIncidence(lo, hi)
                    inc.faces.append(fi)
                    edge_map[key] = len(edges)
                    edges.append(inc^)

    # 2. Extract sharp topological crease edges AND curved-surface silhouette edges
    var cos_crease = cos(crease_angle_deg * _HLR_PI / 180.0)
    var cand_edges = List[_ProjEdge]()

    for ei in range(len(edges)):
        ref inc = edges[ei]
        var p0 = verts64[inc.v0]
        var p1 = verts64[inc.v1]
        if (p1 - p0).length() < 1.0e-10:
            continue

        var keep = False
        var ekind = HLR_EDGE_CREASE
        var fa = inc.faces[0] if len(inc.faces) > 0 else -1
        var fb = inc.faces[1] if len(inc.faces) > 1 else -1

        if len(inc.faces) == 1:
            keep = True
            ekind = HLR_EDGE_BOUNDARY
        elif len(inc.faces) == 2:
            var n1 = face_normals[fa]
            var n2 = face_normals[fb]
            var cos_dih = n1.dot(n2)
            var d1 = n1.dot(eye_dir)
            var d2 = n2.dot(eye_dir)

            # Curved-surface silhouette test: (N1 · V) and (N2 · V) change sign across the edge
            var is_silhouette = (
                (d1 > 1.0e-7 and d2 < -1.0e-7)
                or (d1 < -1.0e-7 and d2 > 1.0e-7)
                or (
                    cos_dih < 0.999999
                    and ((d1 > 1.0e-7 and d2 <= 1.0e-7) or (d2 > 1.0e-7 and d1 <= 1.0e-7))
                )
            )
            var surf_diff = solid.faces[fa].surface.kind != solid.faces[fb].surface.kind
            var is_crease = (cos_dih < cos_crease) or (surf_diff and cos_dih < 0.99999)

            if is_crease:
                keep = True
                ekind = HLR_EDGE_CREASE
                proj.crease_edges += 1
            elif is_silhouette:
                keep = True
                ekind = HLR_EDGE_SILHOUETTE
                proj.silhouette_edges += 1
        else:
            keep = True
            ekind = HLR_EDGE_CREASE
            proj.crease_edges += 1

        if not keep:
            continue

        var u0 = p0.dot(rx)
        var v0 = p0.dot(ux)
        var z0 = p0.dot(fwd)
        var u1 = p1.dot(rx)
        var v1 = p1.dot(ux)
        var z1 = p1.dot(fwd)

        # Skip edges parallel to view direction that collapse to a 2D point
        var du = u1 - u0
        var dv = v1 - v0
        if sqrt(du * du + dv * dv) < 1.0e-9:
            continue

        cand_edges.append(
            _ProjEdge(
                u0,
                v0,
                z0,
                u1,
                v1,
                z1,
                min(u0, u1),
                max(u0, u1),
                min(v0, v1),
                max(v0, v1),
                ekind,
                fa,
                fb,
            )
        )

    # 3. Pre-triangulate all solid faces and project triangles to Float64 (u, v, z)
    var proj_tris = List[_ProjTri]()
    for fi in range(nf):
        var tris = triangulate_brep_face(solid.vertices, solid.faces[fi])
        var nt = len(tris) // 3
        for ti in range(nt):
            var ia = tris[ti * 3]
            var ib = tris[ti * 3 + 1]
            var ic = tris[ti * 3 + 2]
            if ia < 0 or ia >= nv or ib < 0 or ib >= nv or ic < 0 or ic >= nv:
                continue
            var pa = verts64[ia]
            var pb = verts64[ib]
            var pc = verts64[ic]
            var au = pa.dot(rx); var av = pa.dot(ux); var az = pa.dot(fwd)
            var bu = pb.dot(rx); var bv = pb.dot(ux); var bz = pb.dot(fwd)
            var cu = pc.dot(rx); var cv = pc.dot(ux); var cz = pc.dot(fwd)
            var denom = (bu - au) * (cv - av) - (bv - av) * (cu - au)
            if abs(denom) < 1.0e-11:
                continue
            proj_tris.append(
                _ProjTri(
                    au,
                    av,
                    az,
                    bu,
                    bv,
                    bz,
                    cu,
                    cv,
                    cz,
                    1.0 / denom,
                    min(au, min(bu, cu)),
                    max(au, max(bu, cu)),
                    min(av, min(bv, cv)),
                    max(av, max(bv, cv)),
                    fi,
                )
            )

    # 4. Split each 2D projected edge at all 2D edge-edge crossings + midpoint subdivisions
    var n_cand = len(cand_edges)
    var has_bounds = False

    for i in range(n_cand):
        ref ei = cand_edges[i]
        var ts = List[Float64]()
        ts.append(0.0)
        ts.append(1.0)

        var dx1 = ei.u1 - ei.u0
        var dy1 = ei.v1 - ei.v0
        var len1_sq = dx1 * dx1 + dy1 * dy1

        for j in range(n_cand):
            if i == j:
                continue
            ref ej = cand_edges[j]
            if (
                ei.max_u < ej.min_u - 1.0e-7
                or ei.min_u > ej.max_u + 1.0e-7
                or ei.max_v < ej.min_v - 1.0e-7
                or ei.min_v > ej.max_v + 1.0e-7
            ):
                continue

            var dx2 = ej.u1 - ej.u0
            var dy2 = ej.v1 - ej.v0
            var denom = dx1 * dy2 - dy1 * dx2
            var ru = ej.u0 - ei.u0
            var rv = ej.v0 - ei.v0

            if abs(denom) > 1.0e-12:
                var t = (ru * dy2 - rv * dx2) / denom
                var s = (ru * dy1 - rv * dx1) / denom
                if t > 1.0e-6 and t < 1.0 - 1.0e-6 and s >= -1.0e-6 and s <= 1.0 + 1.0e-6:
                    ts.append(t)
            else:
                # Nearly parallel / collinear overlap: project other edge endpoints onto ei
                var cross_dist = abs(ru * dy1 - rv * dx1) / sqrt(len1_sq)
                if cross_dist < 1.0e-7:
                    var t_c = (ru * dx1 + rv * dy1) / len1_sq
                    var t_d = ((ej.u1 - ei.u0) * dx1 + (ej.v1 - ei.v0) * dy1) / len1_sq
                    if t_c > 1.0e-6 and t_c < 1.0 - 1.0e-6:
                        ts.append(t_c)
                    if t_d > 1.0e-6 and t_d < 1.0 - 1.0e-6:
                        ts.append(t_d)

        _sort_f64_inplace(ts)

        # Deduplicate split parameters and insert midpoint subdivisions
        var unique_ts = List[Float64]()
        unique_ts.append(ts[0])
        for k in range(1, len(ts)):
            if ts[k] - unique_ts[len(unique_ts) - 1] > 1.0e-6:
                unique_ts.append(ts[k])

        var split_ts = List[Float64]()
        split_ts.append(unique_ts[0])
        for k in range(len(unique_ts) - 1):
            var ta = unique_ts[k]
            var tb = unique_ts[k + 1]
            split_ts.append(0.5 * (ta + tb))
            split_ts.append(tb)

        # 5. Classify each sub-segment midpoint and coalesce consecutive same-visibility runs
        var run_active = False
        var run_t0 = 0.0
        var run_t1 = 0.0
        var run_vis = HLR_VISIBLE

        for k in range(len(split_ts) - 1):
            var ta = split_ts[k]
            var tb = split_ts[k + 1]
            if tb - ta < 1.0e-7:
                continue
            var tm = 0.5 * (ta + tb)
            var um = ei.u0 + tm * dx1
            var vm = ei.v0 + tm * dy1
            var zm = ei.z0 + tm * (ei.z1 - ei.z0)

            var vis = HLR_HIDDEN if _is_occluded_by_tris(proj_tris, um, vm, zm) else HLR_VISIBLE

            if not run_active:
                run_active = True
                run_t0 = ta
                run_t1 = tb
                run_vis = vis
            elif vis == run_vis:
                run_t1 = tb
            else:
                var su0 = ei.u0 + run_t0 * dx1
                var sv0 = ei.v0 + run_t0 * dy1
                var sz0 = ei.z0 + run_t0 * (ei.z1 - ei.z0)
                var su1 = ei.u0 + run_t1 * dx1
                var sv1 = ei.v0 + run_t1 * dy1
                var sz1 = ei.z0 + run_t1 * (ei.z1 - ei.z0)
                proj.segments.append(
                    HlrSegment2D(su0, sv0, sz0, su1, sv1, sz1, run_vis, ei.edge_kind, ei.face_a, ei.face_b)
                )
                if run_vis == HLR_VISIBLE:
                    proj.visible_segs += 1
                else:
                    proj.hidden_segs += 1
                if not has_bounds:
                    proj.u_min = min(su0, su1); proj.u_max = max(su0, su1)
                    proj.v_min = min(sv0, sv1); proj.v_max = max(sv0, sv1)
                    has_bounds = True
                else:
                    proj.u_min = min(proj.u_min, min(su0, su1))
                    proj.u_max = max(proj.u_max, max(su0, su1))
                    proj.v_min = min(proj.v_min, min(sv0, sv1))
                    proj.v_max = max(proj.v_max, max(sv0, sv1))

                run_t0 = ta
                run_t1 = tb
                run_vis = vis

        if run_active and (run_t1 - run_t0) >= 1.0e-7:
            var su0 = ei.u0 + run_t0 * dx1
            var sv0 = ei.v0 + run_t0 * dy1
            var sz0 = ei.z0 + run_t0 * (ei.z1 - ei.z0)
            var su1 = ei.u0 + run_t1 * dx1
            var sv1 = ei.v0 + run_t1 * dy1
            var sz1 = ei.z0 + run_t1 * (ei.z1 - ei.z0)
            proj.segments.append(
                HlrSegment2D(su0, sv0, sz0, su1, sv1, sz1, run_vis, ei.edge_kind, ei.face_a, ei.face_b)
            )
            if run_vis == HLR_VISIBLE:
                proj.visible_segs += 1
            else:
                proj.hidden_segs += 1
            if not has_bounds:
                proj.u_min = min(su0, su1); proj.u_max = max(su0, su1)
                proj.v_min = min(sv0, sv1); proj.v_max = max(sv0, sv1)
                has_bounds = True
            else:
                proj.u_min = min(proj.u_min, min(su0, su1))
                proj.u_max = max(proj.u_max, max(su0, su1))
                proj.v_min = min(proj.v_min, min(sv0, sv1))
                proj.v_max = max(proj.v_max, max(sv0, sv1))

    proj.visible_edges = proj.visible_segs
    proj.hidden_edges = proj.hidden_segs
    return proj^


def _render_svg_view(
    proj: HlrProjection,
    cx: Float64,
    cy: Float64,
    scale: Float64,
    label: String,
    draw_centerlines: Bool = True,
) -> String:
    """Render one HLR view centered at `(cx, cy)` with centerlines, hidden lines, and visible lines."""
    var mid_u = 0.5 * (proj.u_min + proj.u_max)
    var mid_v = 0.5 * (proj.v_min + proj.v_max)
    var span_u = max(proj.u_max - proj.u_min, 1.0e-6) * scale
    var span_v = max(proj.v_max - proj.v_min, 1.0e-6) * scale

    var svg = String("  <g id=\"view_") + _xml_escape(label) + "\">\n"

    # Centerlines (ISO chain-thin red lines)
    if draw_centerlines and len(proj.segments) > 0:
        var ext = 16.0
        svg += (
            "    <line x1=\""
            + _fmt_f64_2(cx - 0.5 * span_u - ext)
            + "\" y1=\""
            + _fmt_f64_2(cy)
            + "\" x2=\""
            + _fmt_f64_2(cx + 0.5 * span_u + ext)
            + "\" y2=\""
            + _fmt_f64_2(cy)
            + "\" stroke=\"#cc2222\" stroke-width=\"0.9\" stroke-dasharray=\"14 4 3 4\" />\n"
        )
        svg += (
            "    <line x1=\""
            + _fmt_f64_2(cx)
            + "\" y1=\""
            + _fmt_f64_2(cy - 0.5 * span_v - ext)
            + "\" x2=\""
            + _fmt_f64_2(cx)
            + "\" y2=\""
            + _fmt_f64_2(cy + 0.5 * span_v + ext)
            + "\" stroke=\"#cc2222\" stroke-width=\"0.9\" stroke-dasharray=\"14 4 3 4\" />\n"
        )

    # Pass 1: Hidden lines (`stroke-dasharray="6 4"`)
    for i in range(len(proj.segments)):
        var s = proj.segments[i]
        if s.visibility != HLR_HIDDEN:
            continue
        var x0 = cx + (s.u0 - mid_u) * scale
        var y0 = cy - (s.v0 - mid_v) * scale
        var x1 = cx + (s.u1 - mid_u) * scale
        var y1 = cy - (s.v1 - mid_v) * scale
        svg += (
            "    <line x1=\""
            + _fmt_f64_2(x0)
            + "\" y1=\""
            + _fmt_f64_2(y0)
            + "\" x2=\""
            + _fmt_f64_2(x1)
            + "\" y2=\""
            + _fmt_f64_2(y1)
            + "\" stroke=\"#4b5563\" stroke-width=\"1.0\" stroke-dasharray=\"6 4\" />\n"
        )

    # Pass 2: Visible lines (crisp solid ink)
    for i in range(len(proj.segments)):
        var s = proj.segments[i]
        if s.visibility != HLR_VISIBLE:
            continue
        var x0 = cx + (s.u0 - mid_u) * scale
        var y0 = cy - (s.v0 - mid_v) * scale
        var x1 = cx + (s.u1 - mid_u) * scale
        var y1 = cy - (s.v1 - mid_v) * scale
        svg += (
            "    <line x1=\""
            + _fmt_f64_2(x0)
            + "\" y1=\""
            + _fmt_f64_2(y0)
            + "\" x2=\""
            + _fmt_f64_2(x1)
            + "\" y2=\""
            + _fmt_f64_2(y1)
            + "\" stroke=\"#111827\" stroke-width=\"1.8\" stroke-linecap=\"round\" />\n"
        )

    # View label below projection
    var ly = cy + 0.5 * span_v + 48.0
    svg += (
        "    <text x=\""
        + _fmt_f64_2(cx)
        + "\" y=\""
        + _fmt_f64_2(ly)
        + "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"13\" font-weight=\"bold\" fill=\"#1f2937\">"
        + _xml_escape(label)
        + "</text>\n"
    )
    svg += "  </g>\n"
    return svg^


def _svg_dim_horizontal(x0: Float64, x1: Float64, y_obj: Float64, y_dim: Float64, text: String) -> String:
    var xm = 0.5 * (x0 + x1)
    var s = String("  <g stroke=\"#0f4c81\" stroke-width=\"1.0\" fill=\"#0f4c81\">\n")
    s += (
        "    <line x1=\"" + _fmt_f64_2(x0) + "\" y1=\"" + _fmt_f64_2(y_obj)
        + "\" x2=\"" + _fmt_f64_2(x0) + "\" y2=\"" + _fmt_f64_2(y_dim + 5.0) + "\" />\n"
    )
    s += (
        "    <line x1=\"" + _fmt_f64_2(x1) + "\" y1=\"" + _fmt_f64_2(y_obj)
        + "\" x2=\"" + _fmt_f64_2(x1) + "\" y2=\"" + _fmt_f64_2(y_dim + 5.0) + "\" />\n"
    )
    s += (
        "    <line x1=\"" + _fmt_f64_2(x0) + "\" y1=\"" + _fmt_f64_2(y_dim)
        + "\" x2=\"" + _fmt_f64_2(x1) + "\" y2=\"" + _fmt_f64_2(y_dim) + "\" />\n"
    )
    s += (
        "    <polygon points=\"" + _fmt_f64_2(x0) + "," + _fmt_f64_2(y_dim) + " "
        + _fmt_f64_2(x0 + 7.0) + "," + _fmt_f64_2(y_dim - 3.0) + " "
        + _fmt_f64_2(x0 + 7.0) + "," + _fmt_f64_2(y_dim + 3.0) + "\" />\n"
    )
    s += (
        "    <polygon points=\"" + _fmt_f64_2(x1) + "," + _fmt_f64_2(y_dim) + " "
        + _fmt_f64_2(x1 - 7.0) + "," + _fmt_f64_2(y_dim - 3.0) + " "
        + _fmt_f64_2(x1 - 7.0) + "," + _fmt_f64_2(y_dim + 3.0) + "\" />\n"
    )
    s += (
        "    <text x=\"" + _fmt_f64_2(xm) + "\" y=\"" + _fmt_f64_2(y_dim - 5.0)
        + "\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"12\" stroke=\"none\">"
        + _xml_escape(text) + "</text>\n"
    )
    s += "  </g>\n"
    return s^


def _svg_dim_vertical(y0: Float64, y1: Float64, x_obj: Float64, x_dim: Float64, text: String) -> String:
    var ym = 0.5 * (y0 + y1)
    var s = String("  <g stroke=\"#0f4c81\" stroke-width=\"1.0\" fill=\"#0f4c81\">\n")
    s += (
        "    <line x1=\"" + _fmt_f64_2(x_obj) + "\" y1=\"" + _fmt_f64_2(y0)
        + "\" x2=\"" + _fmt_f64_2(x_dim - 5.0) + "\" y2=\"" + _fmt_f64_2(y0) + "\" />\n"
    )
    s += (
        "    <line x1=\"" + _fmt_f64_2(x_obj) + "\" y1=\"" + _fmt_f64_2(y1)
        + "\" x2=\"" + _fmt_f64_2(x_dim - 5.0) + "\" y2=\"" + _fmt_f64_2(y1) + "\" />\n"
    )
    s += (
        "    <line x1=\"" + _fmt_f64_2(x_dim) + "\" y1=\"" + _fmt_f64_2(y0)
        + "\" x2=\"" + _fmt_f64_2(x_dim) + "\" y2=\"" + _fmt_f64_2(y1) + "\" />\n"
    )
    s += (
        "    <polygon points=\"" + _fmt_f64_2(x_dim) + "," + _fmt_f64_2(y0) + " "
        + _fmt_f64_2(x_dim - 3.0) + "," + _fmt_f64_2(y0 + 7.0) + " "
        + _fmt_f64_2(x_dim + 3.0) + "," + _fmt_f64_2(y0 + 7.0) + "\" />\n"
    )
    s += (
        "    <polygon points=\"" + _fmt_f64_2(x_dim) + "," + _fmt_f64_2(y1) + " "
        + _fmt_f64_2(x_dim - 3.0) + "," + _fmt_f64_2(y1 - 7.0) + " "
        + _fmt_f64_2(x_dim + 3.0) + "," + _fmt_f64_2(y1 - 7.0) + "\" />\n"
    )
    s += (
        "    <text x=\"" + _fmt_f64_2(x_dim - 8.0) + "\" y=\"" + _fmt_f64_2(ym + 4.0)
        + "\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"12\" stroke=\"none\">"
        + _xml_escape(text) + "</text>\n"
    )
    s += "  </g>\n"
    return s^


def export_hlr_svg(solid: BRepSolid, title: String = "Flint CAD Blueprint") -> String:
    """Render a standards-compliant 1200x900 ISO Third-Angle 3-View + Isometric SVG drawing."""
    var meas = brep_measure(solid)
    var dx_mm = Float64(meas.bounds_max.x - meas.bounds_min.x) * 1000.0
    var dy_mm = Float64(meas.bounds_max.y - meas.bounds_min.y) * 1000.0
    var dz_mm = Float64(meas.bounds_max.z - meas.bounds_min.z) * 1000.0

    # Third-Angle views: Top above Front, Right to the right of Front, Isometric top-right
    var top_proj = compute_hlr_projection(solid, Vec3d(0.0, 1.0, 0.0), Vec3d(0.0, 0.0, -1.0))
    var front_proj = compute_hlr_projection(solid, Vec3d(0.0, 0.0, 1.0), Vec3d(0.0, 1.0, 0.0))
    var right_proj = compute_hlr_projection(solid, Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 1.0, 0.0))
    var iso_proj = compute_hlr_projection(solid, Vec3d(1.0, 0.85, 1.0), Vec3d(0.0, 1.0, 0.0))

    # Shared orthographic scale so Top, Front, and Right views align at identical scale
    var max_ortho_u = max(
        max(top_proj.u_max - top_proj.u_min, front_proj.u_max - front_proj.u_min),
        max(right_proj.u_max - right_proj.u_min, 1.0e-5),
    )
    var max_ortho_v = max(
        max(top_proj.v_max - top_proj.v_min, front_proj.v_max - front_proj.v_min),
        max(right_proj.v_max - right_proj.v_min, 1.0e-5),
    )
    var ortho_scale = min(310.0 / max_ortho_u, 220.0 / max_ortho_v)

    var iso_u = max(iso_proj.u_max - iso_proj.u_min, 1.0e-5)
    var iso_v = max(iso_proj.v_max - iso_proj.v_min, 1.0e-5)
    var iso_scale = min(320.0 / iso_u, 240.0 / iso_v)

    var top_cx = 310.0; var top_cy = 215.0
    var front_cx = 310.0; var front_cy = 575.0
    var right_cx = 790.0; var right_cy = 575.0
    var iso_cx = 850.0; var iso_cy = 225.0

    var svg = String("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
    svg += "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1200\" height=\"900\" viewBox=\"0 0 1200 900\">\n"
    svg += "  <rect x=\"0\" y=\"0\" width=\"1200\" height=\"900\" fill=\"#ffffff\" />\n"

    # ISO sheet outer & inner border frames
    svg += "  <rect x=\"18\" y=\"18\" width=\"1164\" height=\"864\" fill=\"none\" stroke=\"#111827\" stroke-width=\"2.2\" />\n"
    svg += "  <rect x=\"26\" y=\"26\" width=\"1148\" height=\"848\" fill=\"none\" stroke=\"#374151\" stroke-width=\"0.9\" />\n"

    # Render the 4 HLR views
    svg += _render_svg_view(top_proj, top_cx, top_cy, ortho_scale, "TOP VIEW", True)
    svg += _render_svg_view(front_proj, front_cx, front_cy, ortho_scale, "FRONT VIEW", True)
    svg += _render_svg_view(right_proj, right_cx, right_cy, ortho_scale, "RIGHT VIEW", True)
    svg += _render_svg_view(iso_proj, iso_cx, iso_cy, iso_scale, "ISOMETRIC VIEW", False)

    # Millimeter dimension callouts on orthographic views
    var fw = (front_proj.u_max - front_proj.u_min) * ortho_scale
    var fh = (front_proj.v_max - front_proj.v_min) * ortho_scale
    var rw = (right_proj.u_max - right_proj.u_min) * ortho_scale
    var rh = (right_proj.v_max - right_proj.v_min) * ortho_scale

    svg += _svg_dim_horizontal(
        front_cx - 0.5 * fw,
        front_cx + 0.5 * fw,
        front_cy + 0.5 * fh + 4.0,
        front_cy + 0.5 * fh + 26.0,
        _fmt_f64_2(dx_mm) + " mm",
    )
    svg += _svg_dim_vertical(
        front_cy - 0.5 * fh,
        front_cy + 0.5 * fh,
        front_cx - 0.5 * fw - 4.0,
        front_cx - 0.5 * fw - 30.0,
        _fmt_f64_2(dy_mm) + " mm",
    )
    svg += _svg_dim_horizontal(
        right_cx - 0.5 * rw,
        right_cx + 0.5 * rw,
        right_cy + 0.5 * rh + 4.0,
        right_cy + 0.5 * rh + 26.0,
        _fmt_f64_2(dz_mm) + " mm",
    )

    # ISO Third-Angle Title Block (bottom-right)
    svg += "  <g id=\"title_block\">\n"
    svg += "    <rect x=\"770\" y=\"760\" width=\"404\" height=\"114\" fill=\"#f9fafb\" stroke=\"#111827\" stroke-width=\"1.6\" />\n"
    svg += "    <line x1=\"770\" y1=\"802\" x2=\"1174\" y2=\"802\" stroke=\"#111827\" stroke-width=\"1.0\" />\n"
    svg += "    <line x1=\"770\" y1=\"838\" x2=\"1174\" y2=\"838\" stroke=\"#111827\" stroke-width=\"1.0\" />\n"
    svg += "    <line x1=\"995\" y1=\"802\" x2=\"995\" y2=\"874\" stroke=\"#111827\" stroke-width=\"1.0\" />\n"
    svg += (
        "    <text x=\"784\" y=\"787\" font-family=\"monospace\" font-size=\"16\" font-weight=\"bold\" fill=\"#111827\">"
        + _xml_escape(title)
        + "</text>\n"
    )
    svg += (
        "    <text x=\"784\" y=\"824\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "ENVELOPE: "
        + _fmt_f64_2(dx_mm)
        + " x "
        + _fmt_f64_2(dy_mm)
        + " x "
        + _fmt_f64_2(dz_mm)
        + " mm</text>\n"
    )
    svg += (
        "    <text x=\"1008\" y=\"824\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "UNITS: mm (ISO)</text>\n"
    )
    svg += (
        "    <text x=\"784\" y=\"860\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "PROJECTION: THIRD-ANGLE</text>\n"
    )
    svg += (
        "    <text x=\"1008\" y=\"860\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "FACES: "
        + String(meas.face_count)
        + "  EDGES: "
        + String(meas.edge_count)
        + "</text>\n"
    )
    svg += "  </g>\n"
    svg += "</svg>\n"
    return svg^


# ============================================================================
# 2. B-Rep ShapeFix Healing (`shapefix_heal_solid`)
# ============================================================================


@fieldwise_init
struct ShapeFixReport(Copyable, ImplicitlyCopyable, Movable):
    """Diagnostic report produced by `shapefix_heal_solid`."""

    var before_valid: Bool
    var after_valid: Bool
    var welded_verts: Int
    var removed_slivers: Int
    var flipped_faces: Int


@fieldwise_init
struct _EdgeFaceDir(Copyable, ImplicitlyCopyable, Movable):
    var face_idx: Int
    var dir_sign: Int  # +1 if lo -> hi, -1 if hi -> lo


def _clean_loop_indices(loop: List[Int], remap: List[Int]) -> List[Int]:
    """Remap loop vertex indices and remove consecutive/wrap-around duplicates."""
    var res = List[Int]()
    var n = len(loop)
    var nv_remap = len(remap)
    for k in range(n):
        var orig = loop[k]
        if orig < 0 or orig >= nv_remap:
            continue
        var mapped = remap[orig]
        if len(res) == 0 or res[len(res) - 1] != mapped:
            res.append(mapped)
    while len(res) > 1 and res[len(res) - 1] == res[0]:
        _ = res.pop()
    return res^


def _count_unique_verts(loop: List[Int]) -> Int:
    var seen = Dict[Int, Int]()
    for i in range(len(loop)):
        seen[loop[i]] = 1
    return len(seen)


def _reverse_loop_inplace(mut loop: List[Int]):
    var n = len(loop)
    for i in range(n // 2):
        var tmp = loop[i]
        loop[i] = loop[n - 1 - i]
        loop[n - 1 - i] = tmp


def shapefix_heal_solid(
    solid: BRepSolid,
    heal_tol: Float64 = 1.0e-4,
) -> Tuple[BRepSolid, ShapeFixReport]:
    """Heal a dirty `BRepSolid` via 27-neighbor welding, sliver culling, and BFS+volume orientation."""
    var before_rep = brep_validate(solid)
    var before_valid = before_rep.valid

    var tol = max(heal_tol, 1.0e-12)
    var tol2 = tol * tol
    var inv_cell = 1.0 / tol

    var src_verts = _solid_verts_f64(solid)
    var nv = len(src_verts)

    # 1. Spatial vertex welding with 27-neighbor exact Euclidean distance check
    var grid = Dict[UInt64, List[Int]]()
    var canon_verts = List[Vec3d]()
    var remap = List[Int](length=nv, fill=-1)
    var welded_verts = 0

    for i in range(nv):
        var p = src_verts[i]
        var px = p.x if isfinite(p.x) else 0.0
        var py = p.y if isfinite(p.y) else 0.0
        var pz = p.z if isfinite(p.z) else 0.0
        var pf = Vec3d(px, py, pz)

        var ix = Int64(floor(px * inv_cell))
        var iy = Int64(floor(py * inv_cell))
        var iz = Int64(floor(pz * inv_cell))

        var best_id = -1
        var best_d2 = tol2 + 1.0

        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    var ck = _cell_hash(ix + Int64(dx), iy + Int64(dy), iz + Int64(dz))
                    var bucket_opt = grid.get(ck)
                    if bucket_opt:
                        var bucket = bucket_opt.value().copy()
                        for bi in range(len(bucket)):
                            var cid = bucket[bi]
                            var cp = canon_verts[cid]
                            var ddx = px - cp.x
                            var ddy = py - cp.y
                            var ddz = pz - cp.z
                            var d2 = ddx * ddx + ddy * ddy + ddz * ddz
                            if d2 <= tol2 and d2 < best_d2:
                                best_d2 = d2
                                best_id = cid

        if best_id >= 0:
            remap[i] = best_id
            welded_verts += 1
        else:
            var new_id = len(canon_verts)
            canon_verts.append(pf)
            remap[i] = new_id
            var home_k = _cell_hash(ix, iy, iz)
            var home_opt = grid.get(home_k)
            if home_opt:
                var b = home_opt.value().copy()
                b.append(new_id)
                grid[home_k] = b^
            else:
                var b = List[Int]()
                b.append(new_id)
                grid[home_k] = b^

    # 2. Remap face loops & remove degenerate zero-area / duplicate-vertex sliver faces
    var clean_faces = List[BRepFace]()
    var removed_slivers = 0

    for fi in range(len(solid.faces)):
        ref src_f = solid.faces[fi]
        var c_outer = _clean_loop_indices(src_f.outer, remap)
        if len(c_outer) < 3 or _count_unique_verts(c_outer) < 3:
            removed_slivers += 1
            continue

        var newell = _loop_newell_vec(canon_verts, c_outer)
        var area = 0.5 * newell.length()
        if not isfinite(area) or area <= 1.0e-12:
            removed_slivers += 1
            continue

        var n64 = _norm_f64(newell)
        var surf = src_f.surface
        if surf.kind == SURFACE_PLANE:
            surf = AnalyticSurface(SURFACE_PLANE, canon_verts[c_outer[0]], n64, 0.0, 0.0, 0.0)
        var nf_face = BRepFace(len(clean_faces), n64.to_vec3(), src_f.tag, surf)
        nf_face.outer = c_outer^

        for hi in range(len(src_f.holes)):
            var c_hole = _clean_loop_indices(src_f.holes[hi], remap)
            if len(c_hole) >= 3 and _count_unique_verts(c_hole) >= 3:
                var h_area = 0.5 * _loop_newell_vec(canon_verts, c_hole).length()
                if isfinite(h_area) and h_area > 1.0e-12:
                    nf_face.holes.append(c_hole^)

        clean_faces.append(nf_face^)

    # 3. Fix inconsistent face winding via BFS half-edge adjacency + exact Float64 signed volume
    var n_cf = len(clean_faces)
    var adj = Dict[UInt64, List[_EdgeFaceDir]]()

    for fi in range(n_cf):
        ref f = clean_faces[fi]
        var no = len(f.outer)
        for k in range(no):
            var a = f.outer[k]
            var b = f.outer[(k + 1) % no]
            if a == b:
                continue
            var uk = _undir_edge_key(a, b)
            var sgn = 1 if a < b else -1
            var prev = adj.get(uk)
            if prev:
                var lst = prev.value().copy()
                lst.append(_EdgeFaceDir(fi, sgn))
                adj[uk] = lst^
            else:
                var lst = List[_EdgeFaceDir]()
                lst.append(_EdgeFaceDir(fi, sgn))
                adj[uk] = lst^

        for hi in range(len(f.holes)):
            var nh = len(f.holes[hi])
            for k in range(nh):
                var a = f.holes[hi][k]
                var b = f.holes[hi][(k + 1) % nh]
                if a == b:
                    continue
                var uk = _undir_edge_key(a, b)
                var sgn = 1 if a < b else -1
                var prev = adj.get(uk)
                if prev:
                    var lst = prev.value().copy()
                    lst.append(_EdgeFaceDir(fi, sgn))
                    adj[uk] = lst^
                else:
                    var lst = List[_EdgeFaceDir]()
                    lst.append(_EdgeFaceDir(fi, sgn))
                    adj[uk] = lst^

    # Precompute Float32 vertices for triangulation & exact Float64 face signed volumes
    var canon_verts_f32 = List[Vec3](capacity=len(canon_verts))
    for i in range(len(canon_verts)):
        canon_verts_f32.append(canon_verts[i].to_vec3())

    var face_vol6 = List[Float64](length=n_cf, fill=0.0)
    for fi in range(n_cf):
        var tris = triangulate_brep_face(canon_verts_f32, clean_faces[fi])
        var nt = len(tris) // 3
        var v6 = 0.0
        for ti in range(nt):
            var a = canon_verts[tris[ti * 3]]
            var b = canon_verts[tris[ti * 3 + 1]]
            var c = canon_verts[tris[ti * 3 + 2]]
            var bcx = b.y * c.z - b.z * c.y
            var bcy = b.z * c.x - b.x * c.z
            var bcz = b.x * c.y - b.y * c.x
            v6 += a.x * bcx + a.y * bcy + a.z * bcz
        face_vol6[fi] = v6

    var visited = List[Bool](length=n_cf, fill=False)
    var need_flip = List[Bool](length=n_cf, fill=False)

    for seed in range(n_cf):
        if visited[seed]:
            continue
        var comp = List[Int]()
        var queue = List[Int]()
        visited[seed] = True
        need_flip[seed] = False
        queue.append(seed)
        comp.append(seed)

        var qhead = 0
        while qhead < len(queue):
            var u = queue[qhead]
            qhead += 1

            # Traverse all edges of face u (outer + holes)
            var u_edges = List[Tuple[Int, Int]]()
            var no_u = len(clean_faces[u].outer)
            for k in range(no_u):
                u_edges.append((clean_faces[u].outer[k], clean_faces[u].outer[(k + 1) % no_u]))
            for hi in range(len(clean_faces[u].holes)):
                var nh_u = len(clean_faces[u].holes[hi])
                for k in range(nh_u):
                    u_edges.append((clean_faces[u].holes[hi][k], clean_faces[u].holes[hi][(k + 1) % nh_u]))

            for ek in range(len(u_edges)):
                var ea = u_edges[ek][0]
                var eb = u_edges[ek][1]
                if ea == eb:
                    continue
                var uk = _undir_edge_key(ea, eb)
                var inc_opt = adj.get(uk)
                if not inc_opt:
                    continue
                var inc = inc_opt.value().copy()
                if len(inc) != 2:
                    continue

                var su: Int
                var v: Int
                var sv: Int
                if inc[0].face_idx == u:
                    su = inc[0].dir_sign
                    v = inc[1].face_idx
                    sv = inc[1].dir_sign
                elif inc[1].face_idx == u:
                    su = inc[1].dir_sign
                    v = inc[0].face_idx
                    sv = inc[0].dir_sign
                else:
                    continue

                if v >= 0 and not visited[v]:
                    visited[v] = True
                    # Adjacent manifold faces must traverse their shared edge in opposite directions
                    var same_dir = su == sv
                    need_flip[v] = (not need_flip[u]) if same_dir else need_flip[u]
                    queue.append(v)
                    comp.append(v)

        # Exact Float64 signed-volume outward orientation check for this connected component
        var comp_vol6 = 0.0
        for ci in range(len(comp)):
            var fidx = comp[ci]
            var contrib = face_vol6[fidx]
            comp_vol6 += -contrib if need_flip[fidx] else contrib

        if comp_vol6 < 0.0:
            for ci in range(len(comp)):
                var fidx = comp[ci]
                need_flip[fidx] = not need_flip[fidx]

    var flipped_faces = 0
    for fi in range(n_cf):
        if need_flip[fi]:
            _reverse_loop_inplace(clean_faces[fi].outer)
            for hi in range(len(clean_faces[fi].holes)):
                _reverse_loop_inplace(clean_faces[fi].holes[hi])
            var new_n64 = _loop_normal_f64(
                canon_verts,
                clean_faces[fi].outer,
                Vec3d(-Float64(clean_faces[fi].normal.x), -Float64(clean_faces[fi].normal.y), -Float64(clean_faces[fi].normal.z)),
            )
            clean_faces[fi].normal = new_n64.to_vec3()
            if clean_faces[fi].surface.kind == SURFACE_PLANE:
                clean_faces[fi].surface.axis = new_n64
            flipped_faces += 1

    # 4. Compact orphaned vertices and assemble healed solid
    var used_map = List[Int](length=len(canon_verts), fill=-1)
    var healed = BRepSolid(solid.name)

    for fi in range(n_cf):
        ref f = clean_faces[fi]
        for k in range(len(f.outer)):
            var v = f.outer[k]
            if used_map[v] < 0:
                used_map[v] = healed.add_vertex_f64(canon_verts[v])
        for hi in range(len(f.holes)):
            for k in range(len(f.holes[hi])):
                var v = f.holes[hi][k]
                if used_map[v] < 0:
                    used_map[v] = healed.add_vertex_f64(canon_verts[v])

    for fi in range(n_cf):
        var f = clean_faces[fi].copy()
        f.face_id = fi
        for k in range(len(f.outer)):
            f.outer[k] = used_map[f.outer[k]]
        for hi in range(len(f.holes)):
            for k in range(len(f.holes[hi])):
                f.holes[hi][k] = used_map[f.holes[hi][k]]
        healed.faces.append(f^)

    var after_rep = brep_validate(healed)
    var report = ShapeFixReport(
        before_valid,
        after_rep.valid,
        welded_verts,
        removed_slivers,
        flipped_faces,
    )
    return (healed^, report)


# ============================================================================
# 3. Commercial Third-Party STEP Compatibility Parser (`import_commercial_step_v6`)
# ============================================================================


struct CommercialStepEllipse(Copyable, Movable):
    var entity_id: Int
    var name: String
    var center: Vec3d
    var axis: Vec3d
    var ref_dir: Vec3d
    var semi_axis_1: Float64
    var semi_axis_2: Float64

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.center = Vec3d(0.0, 0.0, 0.0)
        self.axis = Vec3d(0.0, 0.0, 1.0)
        self.ref_dir = Vec3d(1.0, 0.0, 0.0)
        self.semi_axis_1 = 0.0
        self.semi_axis_2 = 0.0

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.center = copy.center
        self.axis = copy.axis
        self.ref_dir = copy.ref_dir
        self.semi_axis_1 = copy.semi_axis_1
        self.semi_axis_2 = copy.semi_axis_2


struct CommercialStepRevolution(Copyable, Movable):
    var entity_id: Int
    var name: String
    var swept_curve_ref: Int
    var swept_curve_type: String
    var axis_origin: Vec3d
    var axis_dir: Vec3d

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.swept_curve_ref = -1
        self.swept_curve_type = ""
        self.axis_origin = Vec3d(0.0, 0.0, 0.0)
        self.axis_dir = Vec3d(0.0, 0.0, 1.0)

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.swept_curve_ref = copy.swept_curve_ref
        self.swept_curve_type = copy.swept_curve_type
        self.axis_origin = copy.axis_origin
        self.axis_dir = copy.axis_dir


struct CommercialStepLinearExtrusion(Copyable, Movable):
    var entity_id: Int
    var name: String
    var swept_curve_ref: Int
    var swept_curve_type: String
    var extrusion_dir: Vec3d
    var extrusion_length: Float64

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.swept_curve_ref = -1
        self.swept_curve_type = ""
        self.extrusion_dir = Vec3d(0.0, 0.0, 1.0)
        self.extrusion_length = 0.0

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.swept_curve_ref = copy.swept_curve_ref
        self.swept_curve_type = copy.swept_curve_type
        self.extrusion_dir = copy.extrusion_dir
        self.extrusion_length = copy.extrusion_length


struct CommercialStepBRepWithVoids(Copyable, Movable):
    var entity_id: Int
    var name: String
    var outer_shell_ref: Int
    var outer_face_count: Int
    var void_shell_refs: List[Int]
    var void_count: Int
    var total_void_face_count: Int

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.outer_shell_ref = -1
        self.outer_face_count = 0
        self.void_shell_refs = List[Int]()
        self.void_count = 0
        self.total_void_face_count = 0

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.outer_shell_ref = copy.outer_shell_ref
        self.outer_face_count = copy.outer_face_count
        self.void_shell_refs = copy.void_shell_refs.copy()
        self.void_count = copy.void_count
        self.total_void_face_count = copy.total_void_face_count


struct CommercialStepOpenShell(Copyable, Movable):
    var entity_id: Int
    var name: String
    var face_refs: List[Int]
    var face_count: Int

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.face_refs = List[Int]()
        self.face_count = 0

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.face_refs = copy.face_refs.copy()
        self.face_count = copy.face_count


struct CommercialStepMappedInstance(Copyable, Movable):
    var entity_id: Int
    var name: String
    var rep_map_ref: Int
    var mapped_rep_ref: Int
    var mapped_rep_name: String
    var target_ref: Int
    var origin: Vec3d
    var axis_x: Vec3d
    var axis_y: Vec3d
    var axis_z: Vec3d
    var scale: Float64

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.rep_map_ref = -1
        self.mapped_rep_ref = -1
        self.mapped_rep_name = ""
        self.target_ref = -1
        self.origin = Vec3d(0.0, 0.0, 0.0)
        self.axis_x = Vec3d(1.0, 0.0, 0.0)
        self.axis_y = Vec3d(0.0, 1.0, 0.0)
        self.axis_z = Vec3d(0.0, 0.0, 1.0)
        self.scale = 1.0

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.rep_map_ref = copy.rep_map_ref
        self.mapped_rep_ref = copy.mapped_rep_ref
        self.mapped_rep_name = copy.mapped_rep_name
        self.target_ref = copy.target_ref
        self.origin = copy.origin
        self.axis_x = copy.axis_x
        self.axis_y = copy.axis_y
        self.axis_z = copy.axis_z
        self.scale = copy.scale


struct CommercialStepRationalSurface(Copyable, Movable):
    """Parsed complex/combined NURBS (`RATIONAL_B_SPLINE_SURFACE` + `B_SPLINE_SURFACE_WITH_KNOTS`)."""

    var entity_id: Int
    var name: String
    var degree_u: Int
    var degree_v: Int
    var num_u: Int
    var num_v: Int
    var surface_form: String
    var u_closed: Bool
    var v_closed: Bool
    var self_intersect: Bool
    var u_multiplicities: List[Int]
    var v_multiplicities: List[Int]
    var u_knots: List[Float64]
    var v_knots: List[Float64]
    var knot_spec: String
    var control_points: List[Vec3d]
    var weights: List[Float64]
    var is_rational: Bool
    var is_complex: Bool

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.degree_u = 0
        self.degree_v = 0
        self.num_u = 0
        self.num_v = 0
        self.surface_form = "UNSPECIFIED"
        self.u_closed = False
        self.v_closed = False
        self.self_intersect = False
        self.u_multiplicities = List[Int]()
        self.v_multiplicities = List[Int]()
        self.u_knots = List[Float64]()
        self.v_knots = List[Float64]()
        self.knot_spec = "UNSPECIFIED"
        self.control_points = List[Vec3d]()
        self.weights = List[Float64]()
        self.is_rational = False
        self.is_complex = False

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.degree_u = copy.degree_u
        self.degree_v = copy.degree_v
        self.num_u = copy.num_u
        self.num_v = copy.num_v
        self.surface_form = copy.surface_form
        self.u_closed = copy.u_closed
        self.v_closed = copy.v_closed
        self.self_intersect = copy.self_intersect
        self.u_multiplicities = copy.u_multiplicities.copy()
        self.v_multiplicities = copy.v_multiplicities.copy()
        self.u_knots = copy.u_knots.copy()
        self.v_knots = copy.v_knots.copy()
        self.knot_spec = copy.knot_spec
        self.control_points = copy.control_points.copy()
        self.weights = copy.weights.copy()
        self.is_rational = copy.is_rational
        self.is_complex = copy.is_complex


struct CommercialStepShapeRep(Copyable, Movable):
    """Parsed `ADVANCED_BREP_SHAPE_REPRESENTATION` or `MANIFOLD_SURFACE_SHAPE_REPRESENTATION`."""

    var entity_id: Int
    var rep_type: String
    var name: String
    var item_refs: List[Int]
    var context_ref: Int
    var item_count: Int

    def __init__(out self):
        self.entity_id = 0
        self.rep_type = ""
        self.name = ""
        self.item_refs = List[Int]()
        self.context_ref = -1
        self.item_count = 0

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.rep_type = copy.rep_type
        self.name = copy.name
        self.item_refs = copy.item_refs.copy()
        self.context_ref = copy.context_ref
        self.item_count = copy.item_count


struct CommercialStepPCurve(Copyable, Movable):
    """Parsed `PCURVE` + `DEFINITIONAL_REPRESENTATION` 2D parameter-space trim curve."""

    var entity_id: Int
    var name: String
    var basis_surface_ref: Int
    var basis_surface_type: String
    var def_rep_ref: Int
    var curve_2d_ref: Int
    var curve_2d_type: String

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.basis_surface_ref = -1
        self.basis_surface_type = ""
        self.def_rep_ref = -1
        self.curve_2d_ref = -1
        self.curve_2d_type = ""

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.basis_surface_ref = copy.basis_surface_ref
        self.basis_surface_type = copy.basis_surface_type
        self.def_rep_ref = copy.def_rep_ref
        self.curve_2d_ref = copy.curve_2d_ref
        self.curve_2d_type = copy.curve_2d_type


struct CommercialStepSurfaceCurve(Copyable, Movable):
    """Parsed `SURFACE_CURVE` or `SEAM_CURVE` binding a 3D curve with associated `PCURVE`s."""

    var entity_id: Int
    var name: String
    var is_seam: Bool
    var curve_3d_ref: Int
    var curve_3d_type: String
    var associated_pcurve_refs: List[Int]
    var master_representation: String

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.is_seam = False
        self.curve_3d_ref = -1
        self.curve_3d_type = ""
        self.associated_pcurve_refs = List[Int]()
        self.master_representation = ""

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.is_seam = copy.is_seam
        self.curve_3d_ref = copy.curve_3d_ref
        self.curve_3d_type = copy.curve_3d_type
        self.associated_pcurve_refs = copy.associated_pcurve_refs.copy()
        self.master_representation = copy.master_representation


struct CommercialStepAssemblyLink(Copyable, Movable):
    """Parsed `NEXT_ASSEMBLY_USAGE_OCCURRENCE` + `CONTEXT_DEPENDENT_SHAPE_REPRESENTATION` link."""

    var nauo_entity_id: Int
    var id_str: String
    var name: String
    var relating_pd_ref: Int
    var related_pd_ref: Int
    var relating_product_name: String
    var related_product_name: String
    var cdsr_entity_id: Int
    var has_transform: Bool
    var origin: Vec3d
    var axis_z: Vec3d
    var ref_x: Vec3d

    def __init__(out self):
        self.nauo_entity_id = 0
        self.id_str = ""
        self.name = ""
        self.relating_pd_ref = -1
        self.related_pd_ref = -1
        self.relating_product_name = ""
        self.related_product_name = ""
        self.cdsr_entity_id = -1
        self.has_transform = False
        self.origin = Vec3d(0.0, 0.0, 0.0)
        self.axis_z = Vec3d(0.0, 0.0, 1.0)
        self.ref_x = Vec3d(1.0, 0.0, 0.0)

    def __init__(out self, *, copy: Self):
        self.nauo_entity_id = copy.nauo_entity_id
        self.id_str = copy.id_str
        self.name = copy.name
        self.relating_pd_ref = copy.relating_pd_ref
        self.related_pd_ref = copy.related_pd_ref
        self.relating_product_name = copy.relating_product_name
        self.related_product_name = copy.related_product_name
        self.cdsr_entity_id = copy.cdsr_entity_id
        self.has_transform = copy.has_transform
        self.origin = copy.origin
        self.axis_z = copy.axis_z
        self.ref_x = copy.ref_x


struct CommercialStepStyledItem(Copyable, Movable):
    """Parsed `STYLED_ITEM` resolved through presentation style chain to `COLOUR_RGB`."""

    var entity_id: Int
    var name: String
    var target_ref: Int
    var target_type: String
    var has_rgb: Bool
    var color_name: String
    var r: Float64
    var g: Float64
    var b: Float64

    def __init__(out self):
        self.entity_id = 0
        self.name = ""
        self.target_ref = -1
        self.target_type = ""
        self.has_rgb = False
        self.color_name = ""
        self.r = 0.0
        self.g = 0.0
        self.b = 0.0

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.name = copy.name
        self.target_ref = copy.target_ref
        self.target_type = copy.target_type
        self.has_rgb = copy.has_rgb
        self.color_name = copy.color_name
        self.r = copy.r
        self.g = copy.g
        self.b = copy.b


struct CommercialStepReport(Copyable, Movable):
    """Structured parse report from `import_commercial_step_v6`."""

    var ok: Bool
    var schema_name: String
    var unit_name: String
    var unit_scale_to_meters: Float64
    var total_entities: Int
    var complex_rational_surfaces: Int
    var pcurves: Int
    var styled_items: Int
    var nauo_links: Int
    var cartesian_points: Int
    var entity_counts: Dict[String, Int]
    var ellipses: List[CommercialStepEllipse]
    var revolutions: List[CommercialStepRevolution]
    var linear_extrusions: List[CommercialStepLinearExtrusion]
    var breps_with_voids: List[CommercialStepBRepWithVoids]
    var open_shells: List[CommercialStepOpenShell]
    var mapped_instances: List[CommercialStepMappedInstance]
    var rational_surfaces: List[CommercialStepRationalSurface]
    var shape_reps: List[CommercialStepShapeRep]
    var pcurve_list: List[CommercialStepPCurve]
    var surface_curves: List[CommercialStepSurfaceCurve]
    var assembly_links: List[CommercialStepAssemblyLink]
    var styled_item_list: List[CommercialStepStyledItem]
    var warnings: List[String]

    def __init__(out self):
        self.ok = False
        self.schema_name = ""
        self.unit_name = "METRE"
        self.unit_scale_to_meters = 1.0
        self.total_entities = 0
        self.complex_rational_surfaces = 0
        self.pcurves = 0
        self.styled_items = 0
        self.nauo_links = 0
        self.cartesian_points = 0
        self.entity_counts = Dict[String, Int]()
        self.ellipses = List[CommercialStepEllipse]()
        self.revolutions = List[CommercialStepRevolution]()
        self.linear_extrusions = List[CommercialStepLinearExtrusion]()
        self.breps_with_voids = List[CommercialStepBRepWithVoids]()
        self.open_shells = List[CommercialStepOpenShell]()
        self.mapped_instances = List[CommercialStepMappedInstance]()
        self.rational_surfaces = List[CommercialStepRationalSurface]()
        self.shape_reps = List[CommercialStepShapeRep]()
        self.pcurve_list = List[CommercialStepPCurve]()
        self.surface_curves = List[CommercialStepSurfaceCurve]()
        self.assembly_links = List[CommercialStepAssemblyLink]()
        self.styled_item_list = List[CommercialStepStyledItem]()
        self.warnings = List[String]()

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.schema_name = copy.schema_name
        self.unit_name = copy.unit_name
        self.unit_scale_to_meters = copy.unit_scale_to_meters
        self.total_entities = copy.total_entities
        self.complex_rational_surfaces = copy.complex_rational_surfaces
        self.pcurves = copy.pcurves
        self.styled_items = copy.styled_items
        self.nauo_links = copy.nauo_links
        self.cartesian_points = copy.cartesian_points
        self.entity_counts = copy.entity_counts.copy()
        self.ellipses = copy.ellipses.copy()
        self.revolutions = copy.revolutions.copy()
        self.linear_extrusions = copy.linear_extrusions.copy()
        self.breps_with_voids = copy.breps_with_voids.copy()
        self.open_shells = copy.open_shells.copy()
        self.mapped_instances = copy.mapped_instances.copy()
        self.rational_surfaces = copy.rational_surfaces.copy()
        self.shape_reps = copy.shape_reps.copy()
        self.pcurve_list = copy.pcurve_list.copy()
        self.surface_curves = copy.surface_curves.copy()
        self.assembly_links = copy.assembly_links.copy()
        self.styled_item_list = copy.styled_item_list.copy()
        self.warnings = copy.warnings.copy()

    def get_count(self, entity_type: String) -> Int:
        var found = self.entity_counts.get(_to_upper_ascii(entity_type))
        return found.value() if found else 0


def _step_inc_count(mut counts: Dict[String, Int], name: String):
    if name.byte_length() == 0:
        return
    var prev = counts.get(name)
    counts[name] = (prev.value() + 1) if prev else 1


def _step_arg_f64(ent: StepEntity, node_id: Int) -> Float64:
    if node_id < 0 or node_id >= len(ent.nodes):
        return 0.0
    ref nd = ent.nodes[node_id]
    if nd.kind == STEP_ARG_FLOAT:
        return nd.float_val
    if nd.kind == STEP_ARG_INT:
        return Float64(nd.int_val)
    if nd.kind == STEP_ARG_TYPED and len(nd.children) > 0:
        return _step_arg_f64(ent, nd.children[0])
    if nd.kind == STEP_ARG_STRING:
        return parse_step_f64(nd.text)
    return 0.0


def _step_read_vec3d(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ref_id: Int,
    scale: Float64,
    default_v: Vec3d,
) -> Vec3d:
    var idx_opt = id_to_idx.get(ref_id)
    if not idx_opt:
        return default_v
    ref ent = entities[idx_opt.value()]
    if len(ent.arg_ids) < 2:
        return default_v
    var list_id = ent.arg_ids[1]
    if list_id < 0 or list_id >= len(ent.nodes):
        return default_v
    if ent.nodes[list_id].kind != STEP_ARG_LIST:
        return default_v
    var kids = ent.nodes[list_id].children.copy()
    if len(kids) < 3:
        return default_v
    return Vec3d(
        _step_arg_f64(ent, kids[0]) * scale,
        _step_arg_f64(ent, kids[1]) * scale,
        _step_arg_f64(ent, kids[2]) * scale,
    )


def _step_read_axis2(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ref_id: Int,
    unit_scale: Float64,
) -> Tuple[Vec3d, Vec3d, Vec3d]:
    """Read `AXIS2_PLACEMENT_3D` -> `(origin, axis_z, ref_x)`."""
    var origin = Vec3d(0.0, 0.0, 0.0)
    var axis_z = Vec3d(0.0, 0.0, 1.0)
    var ref_x = Vec3d(1.0, 0.0, 0.0)
    var idx_opt = id_to_idx.get(ref_id)
    if not idx_opt:
        return (origin, axis_z, ref_x)
    ref ent = entities[idx_opt.value()]
    if len(ent.arg_ids) >= 2:
        origin = _step_read_vec3d(entities, id_to_idx, ent.get_ref(ent.arg_ids[1]), unit_scale, origin)
    if len(ent.arg_ids) >= 3:
        var z_ref = ent.get_ref(ent.arg_ids[2])
        if z_ref >= 0:
            axis_z = _norm_f64(_step_read_vec3d(entities, id_to_idx, z_ref, 1.0, axis_z))
    if len(ent.arg_ids) >= 4:
        var x_ref = ent.get_ref(ent.arg_ids[3])
        if x_ref >= 0:
            ref_x = _norm_f64(_step_read_vec3d(entities, id_to_idx, x_ref, 1.0, ref_x))
    return (origin, axis_z, ref_x)


def _step_read_axis1(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ref_id: Int,
    unit_scale: Float64,
) -> Tuple[Vec3d, Vec3d]:
    """Read `AXIS1_PLACEMENT` -> `(origin, axis_dir)`."""
    var origin = Vec3d(0.0, 0.0, 0.0)
    var axis_dir = Vec3d(0.0, 0.0, 1.0)
    var idx_opt = id_to_idx.get(ref_id)
    if not idx_opt:
        return (origin, axis_dir)
    ref ent = entities[idx_opt.value()]
    if len(ent.arg_ids) >= 2:
        origin = _step_read_vec3d(entities, id_to_idx, ent.get_ref(ent.arg_ids[1]), unit_scale, origin)
    if len(ent.arg_ids) >= 3:
        var d_ref = ent.get_ref(ent.arg_ids[2])
        if d_ref >= 0:
            axis_dir = _norm_f64(_step_read_vec3d(entities, id_to_idx, d_ref, 1.0, axis_dir))
    return (origin, axis_dir)


def _step_semantic_type(ent: StepEntity) -> String:
    """Return the most informative semantic entity type for simple or complex STEP entities."""
    if not ent.is_complex:
        return ent.type_name
    if ent.has_sub_type("RATIONAL_B_SPLINE_SURFACE"):
        return "RATIONAL_B_SPLINE_SURFACE"
    if ent.has_sub_type("B_SPLINE_SURFACE_WITH_KNOTS"):
        return "B_SPLINE_SURFACE_WITH_KNOTS"
    if ent.has_sub_type("B_SPLINE_SURFACE"):
        return "B_SPLINE_SURFACE"
    if ent.has_sub_type("RATIONAL_B_SPLINE_CURVE"):
        return "RATIONAL_B_SPLINE_CURVE"
    if ent.has_sub_type("B_SPLINE_CURVE_WITH_KNOTS"):
        return "B_SPLINE_CURVE_WITH_KNOTS"
    if ent.has_sub_type("B_SPLINE_CURVE"):
        return "B_SPLINE_CURVE"
    if ent.has_sub_type("SEAM_CURVE"):
        return "SEAM_CURVE"
    if ent.has_sub_type("SURFACE_CURVE"):
        return "SURFACE_CURVE"
    if ent.has_sub_type("CONVERSION_BASED_UNIT"):
        return "CONVERSION_BASED_UNIT"
    if ent.has_sub_type("SI_UNIT"):
        return "SI_UNIT"
    if ent.has_sub_type("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"):
        return "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"
    return ent.type_name


def _step_si_length_scale(ent: StepEntity, args: List[Int]) -> Tuple[Bool, String, Float64]:
    """Evaluate `SI_UNIT(prefix, name)` for length units (`.METRE.`)."""
    if len(args) < 2:
        return (False, "", 1.0)
    var uname = _to_upper_ascii(ent.get_str(args[1]))
    if uname != "METRE":
        return (False, "", 1.0)
    var pref = ""
    if ent.nodes[args[0]].kind == STEP_ARG_ENUM:
        pref = _to_upper_ascii(ent.get_str(args[0]))
    if pref == "MILLI":
        return (True, "MILLIMETRE", 0.001)
    if pref == "CENTI":
        return (True, "CENTIMETRE", 0.01)
    if pref == "DECI":
        return (True, "DECIMETRE", 0.1)
    if pref == "MICRO":
        return (True, "MICROMETRE", 1.0e-6)
    if pref == "NANO":
        return (True, "NANOMETRE", 1.0e-9)
    if pref == "KILO":
        return (True, "KILOMETRE", 1000.0)
    return (True, "METRE", 1.0)


def _step_product_name_from_pd(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    pd_ref: Int,
) -> String:
    """Resolve `PRODUCT_DEFINITION` -> `PRODUCT_DEFINITION_FORMATION` -> `PRODUCT` name."""
    var pd_opt = id_to_idx.get(pd_ref)
    if not pd_opt:
        return ""
    ref pd = entities[pd_opt.value()]
    var pd_args = pd.find_sub_args("PRODUCT_DEFINITION")
    if len(pd_args) >= 3:
        var pdf_ref = pd.get_ref(pd_args[2])
        var pdf_opt = id_to_idx.get(pdf_ref)
        if pdf_opt:
            ref pdf = entities[pdf_opt.value()]
            var pdf_args = pdf.find_sub_args("PRODUCT_DEFINITION_FORMATION")
            if len(pdf_args) == 0:
                pdf_args = pdf.find_sub_args("PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE")
            if len(pdf_args) >= 3:
                var prod_ref = pdf.get_ref(pdf_args[2])
                var prod_opt = id_to_idx.get(prod_ref)
                if prod_opt:
                    ref prod = entities[prod_opt.value()]
                    var pargs = prod.find_sub_args("PRODUCT")
                    if len(pargs) >= 2:
                        var pname = prod.get_str(pargs[1])
                        if pname.byte_length() > 0:
                            return pname
                    if len(pargs) >= 1:
                        return prod.get_str(pargs[0])
    if len(pd_args) >= 1:
        return pd.get_str(pd_args[0])
    return ""


def _step_resolve_styled_color(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ent: StepEntity,
    styles_node_id: Int,
) -> Tuple[Bool, String, Float64, Float64, Float64]:
    """BFS walk from `STYLED_ITEM` styles list through presentation entities to `COLOUR_RGB`."""
    if styles_node_id < 0 or styles_node_id >= len(ent.nodes):
        return (False, "", 0.0, 0.0, 0.0)
    var frontier = List[Int]()
    if ent.nodes[styles_node_id].kind == STEP_ARG_LIST:
        var kids = ent.nodes[styles_node_id].children.copy()
        for ki in range(len(kids)):
            var r = ent.get_ref(kids[ki])
            if r >= 0:
                frontier.append(r)
    elif ent.nodes[styles_node_id].kind == STEP_ARG_REF:
        frontier.append(ent.get_ref(styles_node_id))

    var visited = Dict[Int, Bool]()
    for _depth in range(10):
        var next_frontier = List[Int]()
        for fi in range(len(frontier)):
            var eid = frontier[fi]
            if visited.get(eid):
                continue
            visited[eid] = True
            var idx_opt = id_to_idx.get(eid)
            if not idx_opt:
                continue
            ref cur = entities[idx_opt.value()]
            if cur.has_sub_type("COLOUR_RGB"):
                var cargs = cur.find_sub_args("COLOUR_RGB")
                if len(cargs) >= 4:
                    return (
                        True,
                        cur.get_str(cargs[0]),
                        _step_arg_f64(cur, cargs[1]),
                        _step_arg_f64(cur, cargs[2]),
                        _step_arg_f64(cur, cargs[3]),
                    )
            for ni in range(len(cur.nodes)):
                if cur.nodes[ni].kind == STEP_ARG_REF:
                    var nr = cur.nodes[ni].int_val
                    if nr >= 0 and not visited.get(nr):
                        next_frontier.append(nr)
        frontier = next_frontier^
        if len(frontier) == 0:
            break
    return (False, "", 0.0, 0.0, 0.0)


def _step_shell_face_count(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    shell_ref: Int,
) -> Int:
    """Resolve face count of `CLOSED_SHELL`, `OPEN_SHELL`, or `ORIENTED_CLOSED_SHELL`."""
    var idx_opt = id_to_idx.get(shell_ref)
    if not idx_opt:
        return 0
    ref ent = entities[idx_opt.value()]
    if ent.type_name == "ORIENTED_CLOSED_SHELL":
        # ORIENTED_CLOSED_SHELL(name, *, closed_shell_element, orientation)
        for ai in range(len(ent.arg_ids)):
            var r = ent.get_ref(ent.arg_ids[ai])
            if r >= 0:
                return _step_shell_face_count(entities, id_to_idx, r)
        return 0
    if ent.type_name == "CLOSED_SHELL" or ent.type_name == "OPEN_SHELL":
        if len(ent.arg_ids) >= 2:
            var lid = ent.arg_ids[1]
            if lid >= 0 and lid < len(ent.nodes) and ent.nodes[lid].kind == STEP_ARG_LIST:
                return len(ent.nodes[lid].children)
    return 0


def import_commercial_step_v6(step_text: String) -> CommercialStepReport:
    """Parse commercial OpenCASCADE 7.x / FreeCAD 1.0 / SolidWorks / NIST CAx-IF STEP files."""
    var report = CommercialStepReport()
    if step_text.find("ISO-10303-21").or_else(-1) < 0:
        report.warnings.append("Missing ISO-10303-21 header token")
        return report^

    var lexer = StepLexer(step_text)
    var entities = lexer.parse_all()
    report.schema_name = lexer.schema_name
    report.total_entities = len(entities)

    if len(entities) == 0:
        report.warnings.append("No DATA entities parsed")
        return report^

    # Build entity ID -> array index map and populate entity type histogram
    var id_to_idx = Dict[Int, Int]()
    for i in range(len(entities)):
        ref ent = entities[i]
        id_to_idx[ent.id] = i
        if ent.is_complex:
            for si in range(len(ent.sub_entities)):
                _step_inc_count(report.entity_counts, ent.sub_entities[si].type_name)
        else:
            _step_inc_count(report.entity_counts, ent.type_name)

    report.cartesian_points = report.get_count("CARTESIAN_POINT")

    # Pass 1: Resolve SI length units, complex CONVERSION_BASED_UNITs (`INCH`, `FOOT`, etc.),
    # and `GLOBAL_UNIT_ASSIGNED_CONTEXT` preferences.
    var length_unit_scales = Dict[Int, Float64]()
    var length_unit_names = Dict[Int, String]()
    var length_unit_is_conv = Dict[Int, Bool]()
    var found_si_length = False
    var si_unit_name = String("METRE")
    var si_unit_scale = 1.0

    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("SI_UNIT"):
            var sargs = ent.find_sub_args("SI_UNIT")
            var si_res = _step_si_length_scale(ent, sargs)
            if si_res[0]:
                length_unit_scales[ent.id] = si_res[2]
                length_unit_names[ent.id] = si_res[1]
                length_unit_is_conv[ent.id] = False
                if not found_si_length:
                    found_si_length = True
                    si_unit_name = si_res[1]
                    si_unit_scale = si_res[2]

    var found_conv_length = False
    var conv_unit_name = String("")
    var conv_unit_scale = 1.0

    # Up to 3 passes to resolve chained CONVERSION_BASED_UNIT definitions (e.g. FOOT -> 12 * INCH)
    for _pass in range(3):
        for i in range(len(entities)):
            ref ent = entities[i]
            if not ent.has_sub_type("CONVERSION_BASED_UNIT"):
                continue
            if ent.has_sub_type("PLANE_ANGLE_UNIT") or ent.has_sub_type("SOLID_ANGLE_UNIT"):
                continue
            var cargs = ent.find_sub_args("CONVERSION_BASED_UNIT")
            var cname = _to_upper_ascii(ent.get_str(cargs[0])) if len(cargs) >= 1 else String("")
            var is_length_conv = (
                ent.has_sub_type("LENGTH_UNIT")
                or cname == "INCH"
                or cname == "INCHES"
                or cname == "IN"
                or cname == "FOOT"
                or cname == "FEET"
                or cname == "FT"
                or cname == "YARD"
                or cname == "YD"
                or cname == "MILLIMETRE"
                or cname == "MILLIMETER"
                or cname == "MM"
            )
            var measure_ref = ent.get_ref(cargs[1]) if len(cargs) >= 2 else -1
            var factor = 0.0
            var base_scale = 1.0
            var resolved_base = False
            if measure_ref >= 0:
                var midx_opt = id_to_idx.get(measure_ref)
                if midx_opt:
                    ref ment = entities[midx_opt.value()]
                    var is_lmwu = ment.has_sub_type("LENGTH_MEASURE_WITH_UNIT")
                    var is_mwu = ment.has_sub_type("MEASURE_WITH_UNIT")
                    if is_lmwu or is_mwu:
                        var margs = ment.find_sub_args(
                            "LENGTH_MEASURE_WITH_UNIT" if is_lmwu else "MEASURE_WITH_UNIT"
                        )
                        if is_lmwu:
                            is_length_conv = True
                        elif len(margs) >= 1:
                            var mn = margs[0]
                            if mn >= 0 and mn < len(ment.nodes) and ment.nodes[mn].kind == STEP_ARG_TYPED:
                                var tname = _to_upper_ascii(ment.nodes[mn].text)
                                if tname == "LENGTH_MEASURE" or tname == "POSITIVE_LENGTH_MEASURE":
                                    is_length_conv = True
                        if len(margs) >= 1:
                            factor = _step_arg_f64(ment, margs[0])
                        if len(margs) >= 2:
                            var uref = ment.get_ref(margs[1])
                            var b_opt = length_unit_scales.get(uref)
                            if b_opt:
                                base_scale = b_opt.value()
                                resolved_base = True
                            elif found_si_length:
                                base_scale = si_unit_scale

            if is_length_conv:
                var uname = cname if cname.byte_length() > 0 else String("CONVERSION_UNIT")
                var us: Float64
                if factor > 0.0 and (resolved_base or found_si_length):
                    us = factor * base_scale
                elif factor > 0.0:
                    us = factor
                elif cname == "INCH" or cname == "INCHES" or cname == "IN":
                    us = 0.0254
                elif cname == "FOOT" or cname == "FEET" or cname == "FT":
                    us = 0.3048
                elif cname == "YARD" or cname == "YD":
                    us = 0.9144
                elif cname == "MILLIMETRE" or cname == "MILLIMETER" or cname == "MM":
                    us = 0.001
                else:
                    us = 1.0
                length_unit_scales[ent.id] = us
                length_unit_names[ent.id] = uname
                length_unit_is_conv[ent.id] = True
                found_conv_length = True
                conv_unit_name = uname
                conv_unit_scale = us

    var found_ctx_conv = False
    var ctx_conv_name = String("")
    var ctx_conv_scale = 1.0
    var found_ctx_si = False
    var ctx_si_name = String("")
    var ctx_si_scale = 1.0

    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("GLOBAL_UNIT_ASSIGNED_CONTEXT"):
            var uargs = ent.find_sub_args("GLOBAL_UNIT_ASSIGNED_CONTEXT")
            if len(uargs) >= 1:
                var lid = uargs[0]
                if lid >= 0 and lid < len(ent.nodes) and ent.nodes[lid].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[lid].children.copy()
                    for ki in range(len(kids)):
                        var uref = ent.get_ref(kids[ki])
                        var sc_opt = length_unit_scales.get(uref)
                        if sc_opt:
                            var un = length_unit_names.get(uref).or_else("METRE")
                            var is_c = length_unit_is_conv.get(uref).or_else(False)
                            if is_c and not found_ctx_conv:
                                found_ctx_conv = True
                                ctx_conv_name = un
                                ctx_conv_scale = sc_opt.value()
                            elif (not is_c) and not found_ctx_si:
                                found_ctx_si = True
                                ctx_si_name = un
                                ctx_si_scale = sc_opt.value()

    if found_ctx_conv:
        report.unit_name = ctx_conv_name
        report.unit_scale_to_meters = ctx_conv_scale
    elif found_ctx_si:
        report.unit_name = ctx_si_name
        report.unit_scale_to_meters = ctx_si_scale
    elif found_conv_length:
        report.unit_name = conv_unit_name
        report.unit_scale_to_meters = conv_unit_scale
    elif found_si_length:
        report.unit_name = si_unit_name
        report.unit_scale_to_meters = si_unit_scale
    else:
        report.unit_name = "METRE"
        report.unit_scale_to_meters = 1.0

    var uscale = report.unit_scale_to_meters

    # Index `CONTEXT_DEPENDENT_SHAPE_REPRESENTATION` -> `NEXT_ASSEMBLY_USAGE_OCCURRENCE`
    var nauo_to_cdsr = Dict[Int, Int]()
    var cdsr_to_reprel = Dict[Int, Int]()
    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION"):
            var cargs = ent.find_sub_args("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION")
            if len(cargs) >= 2:
                var rep_rel_ref = ent.get_ref(cargs[0])
                var pds_ref = ent.get_ref(cargs[1])
                cdsr_to_reprel[ent.id] = rep_rel_ref
                var pds_opt = id_to_idx.get(pds_ref)
                if pds_opt:
                    ref pds = entities[pds_opt.value()]
                    if pds.has_sub_type("PRODUCT_DEFINITION_SHAPE"):
                        var pargs = pds.find_sub_args("PRODUCT_DEFINITION_SHAPE")
                        if len(pargs) >= 3:
                            var nauo_ref = pds.get_ref(pargs[2])
                            if nauo_ref >= 0:
                                nauo_to_cdsr[nauo_ref] = ent.id
                    elif pds.has_sub_type("NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
                        nauo_to_cdsr[pds.id] = ent.id

    # Pass 2: Extract commercial geometric, topological, NURBS, styling, and assembly entities
    for i in range(len(entities)):
        ref ent = entities[i]

        # Complex/combined rational B-spline surface:
        # `#id = ( BOUNDED_SURFACE() B_SPLINE_SURFACE(...) B_SPLINE_SURFACE_WITH_KNOTS(...)
        #          GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_SURFACE(...)
        #          REPRESENTATION_ITEM('') SURFACE() );`
        if ent.has_sub_type("RATIONAL_B_SPLINE_SURFACE") and (
            ent.has_sub_type("B_SPLINE_SURFACE") or ent.has_sub_type("B_SPLINE_SURFACE_WITH_KNOTS")
        ):
            var rsurf = CommercialStepRationalSurface()
            rsurf.entity_id = ent.id
            rsurf.is_rational = True
            rsurf.is_complex = ent.is_complex
            var ri_args = ent.find_sub_args("REPRESENTATION_ITEM")
            if len(ri_args) >= 1:
                rsurf.name = ent.get_str(ri_args[0])

            var bs_args = ent.find_sub_args("B_SPLINE_SURFACE")
            if len(bs_args) >= 3:
                rsurf.degree_u = ent.get_int(bs_args[0])
                rsurf.degree_v = ent.get_int(bs_args[1])
                var cp_lid = bs_args[2]
                if cp_lid >= 0 and cp_lid < len(ent.nodes) and ent.nodes[cp_lid].kind == STEP_ARG_LIST:
                    var row_nodes = ent.nodes[cp_lid].children.copy()
                    rsurf.num_u = len(row_nodes)
                    for ui in range(rsurf.num_u):
                        var rid = row_nodes[ui]
                        if rid >= 0 and rid < len(ent.nodes) and ent.nodes[rid].kind == STEP_ARG_LIST:
                            var col_nodes = ent.nodes[rid].children.copy()
                            if ui == 0:
                                rsurf.num_v = len(col_nodes)
                            for vi in range(len(col_nodes)):
                                var pt_ref = ent.get_ref(col_nodes[vi])
                                rsurf.control_points.append(
                                    _step_read_vec3d(
                                        entities, id_to_idx, pt_ref, uscale, Vec3d(0.0, 0.0, 0.0)
                                    )
                                )
                if len(bs_args) >= 4:
                    rsurf.surface_form = ent.get_str(bs_args[3])
                if len(bs_args) >= 5:
                    rsurf.u_closed = ent.get_bool(bs_args[4])
                if len(bs_args) >= 6:
                    rsurf.v_closed = ent.get_bool(bs_args[5])
                if len(bs_args) >= 7:
                    rsurf.self_intersect = ent.get_bool(bs_args[6])

            var bsk_args = ent.find_sub_args("B_SPLINE_SURFACE_WITH_KNOTS")
            if len(bsk_args) >= 4:
                var um_lid = bsk_args[0]
                var vm_lid = bsk_args[1]
                var uk_lid = bsk_args[2]
                var vk_lid = bsk_args[3]
                if um_lid >= 0 and um_lid < len(ent.nodes) and ent.nodes[um_lid].kind == STEP_ARG_LIST:
                    var um_nodes = ent.nodes[um_lid].children.copy()
                    for k in range(len(um_nodes)):
                        rsurf.u_multiplicities.append(ent.get_int(um_nodes[k]))
                if vm_lid >= 0 and vm_lid < len(ent.nodes) and ent.nodes[vm_lid].kind == STEP_ARG_LIST:
                    var vm_nodes = ent.nodes[vm_lid].children.copy()
                    for k in range(len(vm_nodes)):
                        rsurf.v_multiplicities.append(ent.get_int(vm_nodes[k]))
                if uk_lid >= 0 and uk_lid < len(ent.nodes) and ent.nodes[uk_lid].kind == STEP_ARG_LIST:
                    var uk_nodes = ent.nodes[uk_lid].children.copy()
                    for k in range(len(uk_nodes)):
                        rsurf.u_knots.append(_step_arg_f64(ent, uk_nodes[k]))
                if vk_lid >= 0 and vk_lid < len(ent.nodes) and ent.nodes[vk_lid].kind == STEP_ARG_LIST:
                    var vk_nodes = ent.nodes[vk_lid].children.copy()
                    for k in range(len(vk_nodes)):
                        rsurf.v_knots.append(_step_arg_f64(ent, vk_nodes[k]))
                if len(bsk_args) >= 5:
                    rsurf.knot_spec = ent.get_str(bsk_args[4])

            var rat_args = ent.find_sub_args("RATIONAL_B_SPLINE_SURFACE")
            if len(rat_args) >= 1:
                var w_lid = rat_args[0]
                if w_lid >= 0 and w_lid < len(ent.nodes) and ent.nodes[w_lid].kind == STEP_ARG_LIST:
                    var w_rows = ent.nodes[w_lid].children.copy()
                    for ui in range(len(w_rows)):
                        var wrid = w_rows[ui]
                        if wrid >= 0 and wrid < len(ent.nodes) and ent.nodes[wrid].kind == STEP_ARG_LIST:
                            var w_cols = ent.nodes[wrid].children.copy()
                            for vi in range(len(w_cols)):
                                rsurf.weights.append(_step_arg_f64(ent, w_cols[vi]))

            report.rational_surfaces.append(rsurf^)
            report.complex_rational_surfaces += 1

        # ADVANCED_BREP_SHAPE_REPRESENTATION / MANIFOLD_SURFACE_SHAPE_REPRESENTATION
        elif ent.has_sub_type("ADVANCED_BREP_SHAPE_REPRESENTATION") or ent.has_sub_type(
            "MANIFOLD_SURFACE_SHAPE_REPRESENTATION"
        ):
            var is_adv = ent.has_sub_type("ADVANCED_BREP_SHAPE_REPRESENTATION")
            var rtype = (
                String("ADVANCED_BREP_SHAPE_REPRESENTATION")
                if is_adv
                else String("MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
            )
            var sargs = ent.find_sub_args(rtype)
            var srep = CommercialStepShapeRep()
            srep.entity_id = ent.id
            srep.rep_type = rtype
            if len(sargs) >= 1:
                srep.name = ent.get_str(sargs[0])
            if len(sargs) >= 2:
                var ilid = sargs[1]
                if ilid >= 0 and ilid < len(ent.nodes) and ent.nodes[ilid].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[ilid].children.copy()
                    for ki in range(len(kids)):
                        var iref = ent.get_ref(kids[ki])
                        if iref >= 0:
                            srep.item_refs.append(iref)
                    srep.item_count = len(srep.item_refs)
            if len(sargs) >= 3:
                srep.context_ref = ent.get_ref(sargs[2])
            report.shape_reps.append(srep^)

        # PCURVE('name', #basis_surface, #definitional_representation)
        elif ent.has_sub_type("PCURVE"):
            var pargs = ent.find_sub_args("PCURVE")
            var pc = CommercialStepPCurve()
            pc.entity_id = ent.id
            if len(pargs) >= 3:
                pc.name = ent.get_str(pargs[0])
                pc.basis_surface_ref = ent.get_ref(pargs[1])
                pc.def_rep_ref = ent.get_ref(pargs[2])
            elif len(pargs) >= 2:
                var ri_args = ent.find_sub_args("REPRESENTATION_ITEM")
                if len(ri_args) >= 1:
                    pc.name = ent.get_str(ri_args[0])
                pc.basis_surface_ref = ent.get_ref(pargs[0])
                pc.def_rep_ref = ent.get_ref(pargs[1])
            var bs_opt = id_to_idx.get(pc.basis_surface_ref)
            if bs_opt:
                pc.basis_surface_type = _step_semantic_type(entities[bs_opt.value()])
            var dr_opt = id_to_idx.get(pc.def_rep_ref)
            if dr_opt:
                ref drent = entities[dr_opt.value()]
                var dr_args = drent.find_sub_args("DEFINITIONAL_REPRESENTATION")
                if len(dr_args) >= 2:
                    var ilid = dr_args[1]
                    if ilid >= 0 and ilid < len(drent.nodes) and drent.nodes[ilid].kind == STEP_ARG_LIST:
                        var kids = drent.nodes[ilid].children.copy()
                        if len(kids) > 0:
                            pc.curve_2d_ref = drent.get_ref(kids[0])
                            var c2_opt = id_to_idx.get(pc.curve_2d_ref)
                            if c2_opt:
                                pc.curve_2d_type = _step_semantic_type(entities[c2_opt.value()])
            report.pcurve_list.append(pc^)
            report.pcurves += 1

        # SURFACE_CURVE / SEAM_CURVE
        elif ent.has_sub_type("SEAM_CURVE") or ent.has_sub_type("SURFACE_CURVE"):
            var sc = CommercialStepSurfaceCurve()
            sc.entity_id = ent.id
            sc.is_seam = ent.has_sub_type("SEAM_CURVE")
            var sc_args = ent.find_sub_args("SEAM_CURVE" if sc.is_seam else "SURFACE_CURVE")
            if len(sc_args) == 0 and sc.is_seam:
                sc_args = ent.find_sub_args("SURFACE_CURVE")
            if len(sc_args) >= 4:
                sc.name = ent.get_str(sc_args[0])
                sc.curve_3d_ref = ent.get_ref(sc_args[1])
                var alid = sc_args[2]
                if alid >= 0 and alid < len(ent.nodes) and ent.nodes[alid].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[alid].children.copy()
                    for ki in range(len(kids)):
                        var pref = ent.get_ref(kids[ki])
                        if pref >= 0:
                            sc.associated_pcurve_refs.append(pref)
                sc.master_representation = ent.get_str(sc_args[3])
            elif len(sc_args) >= 3:
                var ri_args = ent.find_sub_args("REPRESENTATION_ITEM")
                if len(ri_args) >= 1:
                    sc.name = ent.get_str(ri_args[0])
                sc.curve_3d_ref = ent.get_ref(sc_args[0])
                var alid = sc_args[1]
                if alid >= 0 and alid < len(ent.nodes) and ent.nodes[alid].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[alid].children.copy()
                    for ki in range(len(kids)):
                        var pref = ent.get_ref(kids[ki])
                        if pref >= 0:
                            sc.associated_pcurve_refs.append(pref)
                sc.master_representation = ent.get_str(sc_args[2])
            var c3_opt = id_to_idx.get(sc.curve_3d_ref)
            if c3_opt:
                sc.curve_3d_type = _step_semantic_type(entities[c3_opt.value()])
            report.surface_curves.append(sc^)

        # NEXT_ASSEMBLY_USAGE_OCCURRENCE + linked CONTEXT_DEPENDENT_SHAPE_REPRESENTATION
        elif ent.has_sub_type("NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
            var nargs = ent.find_sub_args("NEXT_ASSEMBLY_USAGE_OCCURRENCE")
            var alink = CommercialStepAssemblyLink()
            alink.nauo_entity_id = ent.id
            if len(nargs) >= 1:
                alink.id_str = ent.get_str(nargs[0])
            if len(nargs) >= 2:
                alink.name = ent.get_str(nargs[1])
            if len(nargs) >= 5:
                alink.relating_pd_ref = ent.get_ref(nargs[3])
                alink.related_pd_ref = ent.get_ref(nargs[4])
                alink.relating_product_name = _step_product_name_from_pd(
                    entities, id_to_idx, alink.relating_pd_ref
                )
                alink.related_product_name = _step_product_name_from_pd(
                    entities, id_to_idx, alink.related_pd_ref
                )
            var cdsr_opt = nauo_to_cdsr.get(ent.id)
            if cdsr_opt:
                alink.cdsr_entity_id = cdsr_opt.value()
                var rr_ref_opt = cdsr_to_reprel.get(alink.cdsr_entity_id)
                if rr_ref_opt:
                    var rr_idx_opt = id_to_idx.get(rr_ref_opt.value())
                    if rr_idx_opt:
                        ref rrent = entities[rr_idx_opt.value()]
                        var rrwt_args = rrent.find_sub_args("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
                        var idt_ref = -1
                        if len(rrwt_args) >= 5:
                            idt_ref = rrent.get_ref(rrwt_args[4])
                        elif len(rrwt_args) >= 1:
                            idt_ref = rrent.get_ref(rrwt_args[0])
                        if idt_ref >= 0:
                            var idt_idx_opt = id_to_idx.get(idt_ref)
                            if idt_idx_opt:
                                ref idtent = entities[idt_idx_opt.value()]
                                var idt_args = idtent.find_sub_args("ITEM_DEFINED_TRANSFORMATION")
                                if len(idt_args) >= 4:
                                    var tgt_ax_ref = idtent.get_ref(idt_args[3])
                                    if tgt_ax_ref < 0:
                                        tgt_ax_ref = idtent.get_ref(idt_args[2])
                                    if tgt_ax_ref >= 0:
                                        var ax = _step_read_axis2(entities, id_to_idx, tgt_ax_ref, uscale)
                                        alink.origin = ax[0]
                                        alink.axis_z = ax[1]
                                        alink.ref_x = ax[2]
                                        alink.has_transform = True
            report.assembly_links.append(alink^)
            report.nauo_links += 1

        # STYLED_ITEM / OVER_RIDING_STYLED_ITEM -> COLOUR_RGB
        elif ent.has_sub_type("STYLED_ITEM") or ent.has_sub_type("OVER_RIDING_STYLED_ITEM"):
            var is_over = ent.has_sub_type("OVER_RIDING_STYLED_ITEM")
            var st_args = ent.find_sub_args("OVER_RIDING_STYLED_ITEM" if is_over else "STYLED_ITEM")
            var si = CommercialStepStyledItem()
            si.entity_id = ent.id
            var styles_nd = -1
            if len(st_args) >= 3:
                si.name = ent.get_str(st_args[0])
                styles_nd = st_args[1]
                si.target_ref = ent.get_ref(st_args[2])
            elif len(st_args) >= 2:
                var ri_args = ent.find_sub_args("REPRESENTATION_ITEM")
                if len(ri_args) >= 1:
                    si.name = ent.get_str(ri_args[0])
                styles_nd = st_args[0]
                si.target_ref = ent.get_ref(st_args[1])
            var tgt_opt = id_to_idx.get(si.target_ref)
            if tgt_opt:
                si.target_type = _step_semantic_type(entities[tgt_opt.value()])
            var col = _step_resolve_styled_color(entities, id_to_idx, ent, styles_nd)
            si.has_rgb = col[0]
            si.color_name = col[1]
            si.r = col[2]
            si.g = col[3]
            si.b = col[4]
            report.styled_item_list.append(si^)
            report.styled_items += 1

        # ELLIPSE('name', #axis2_placement_3d, semi_axis_1, semi_axis_2)
        elif ent.has_sub_type("ELLIPSE"):
            var eargs = ent.find_sub_args("ELLIPSE")
            if len(eargs) >= 4:
                var ell = CommercialStepEllipse()
                ell.entity_id = ent.id
                ell.name = ent.get_str(eargs[0])
                var ax = _step_read_axis2(entities, id_to_idx, ent.get_ref(eargs[1]), uscale)
                ell.center = ax[0]
                ell.axis = ax[1]
                ell.ref_dir = ax[2]
                ell.semi_axis_1 = _step_arg_f64(ent, eargs[2]) * uscale
                ell.semi_axis_2 = _step_arg_f64(ent, eargs[3]) * uscale
                report.ellipses.append(ell^)

        # SURFACE_OF_REVOLUTION('name', #swept_curve, #axis1_placement)
        elif ent.has_sub_type("SURFACE_OF_REVOLUTION"):
            var rargs = ent.find_sub_args("SURFACE_OF_REVOLUTION")
            if len(rargs) >= 3:
                var rev = CommercialStepRevolution()
                rev.entity_id = ent.id
                rev.name = ent.get_str(rargs[0])
                rev.swept_curve_ref = ent.get_ref(rargs[1])
                var cidx_opt = id_to_idx.get(rev.swept_curve_ref)
                if cidx_opt:
                    rev.swept_curve_type = _step_semantic_type(entities[cidx_opt.value()])
                var ax1 = _step_read_axis1(entities, id_to_idx, ent.get_ref(rargs[2]), uscale)
                rev.axis_origin = ax1[0]
                rev.axis_dir = ax1[1]
                report.revolutions.append(rev^)

        # SURFACE_OF_LINEAR_EXTRUSION('name', #swept_curve, #vector)
        elif ent.has_sub_type("SURFACE_OF_LINEAR_EXTRUSION"):
            var xargs = ent.find_sub_args("SURFACE_OF_LINEAR_EXTRUSION")
            if len(xargs) >= 3:
                var ext = CommercialStepLinearExtrusion()
                ext.entity_id = ent.id
                ext.name = ent.get_str(xargs[0])
                ext.swept_curve_ref = ent.get_ref(xargs[1])
                var cidx_opt = id_to_idx.get(ext.swept_curve_ref)
                if cidx_opt:
                    ext.swept_curve_type = _step_semantic_type(entities[cidx_opt.value()])
                var vec_ref = ent.get_ref(xargs[2])
                var vidx_opt = id_to_idx.get(vec_ref)
                if vidx_opt:
                    ref vent = entities[vidx_opt.value()]
                    var vargs = vent.find_sub_args("VECTOR")
                    if len(vargs) >= 3:
                        var dref = vent.get_ref(vargs[1])
                        ext.extrusion_dir = _norm_f64(
                            _step_read_vec3d(entities, id_to_idx, dref, 1.0, Vec3d(0.0, 0.0, 1.0))
                        )
                        ext.extrusion_length = _step_arg_f64(vent, vargs[2]) * uscale
                report.linear_extrusions.append(ext^)

        # BREP_WITH_VOIDS('name', #outer_closed_shell, (#void_1, #void_2, ...))
        elif ent.has_sub_type("BREP_WITH_VOIDS"):
            var bargs = ent.find_sub_args("BREP_WITH_VOIDS")
            if len(bargs) >= 3:
                var bwv = CommercialStepBRepWithVoids()
                bwv.entity_id = ent.id
                bwv.name = ent.get_str(bargs[0])
                bwv.outer_shell_ref = ent.get_ref(bargs[1])
                bwv.outer_face_count = _step_shell_face_count(entities, id_to_idx, bwv.outer_shell_ref)
                var vlist_id = bargs[2]
                if vlist_id >= 0 and vlist_id < len(ent.nodes) and ent.nodes[vlist_id].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[vlist_id].children.copy()
                    for ki in range(len(kids)):
                        var vref = ent.get_ref(kids[ki])
                        if vref >= 0:
                            bwv.void_shell_refs.append(vref)
                            bwv.total_void_face_count += _step_shell_face_count(entities, id_to_idx, vref)
                    bwv.void_count = len(bwv.void_shell_refs)
                report.breps_with_voids.append(bwv^)

        # OPEN_SHELL('name', (#face1, #face2, ...))
        elif ent.has_sub_type("OPEN_SHELL"):
            var oargs = ent.find_sub_args("OPEN_SHELL")
            if len(oargs) >= 2:
                var osh = CommercialStepOpenShell()
                osh.entity_id = ent.id
                osh.name = ent.get_str(oargs[0])
                var flist_id = oargs[1]
                if flist_id >= 0 and flist_id < len(ent.nodes) and ent.nodes[flist_id].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[flist_id].children.copy()
                    for ki in range(len(kids)):
                        var fref = ent.get_ref(kids[ki])
                        if fref >= 0:
                            osh.face_refs.append(fref)
                    osh.face_count = len(osh.face_refs)
                report.open_shells.append(osh^)

        # MAPPED_ITEM('name', #representation_map, #target_xform_or_axis2)
        elif ent.has_sub_type("MAPPED_ITEM"):
            var margs = ent.find_sub_args("MAPPED_ITEM")
            if len(margs) >= 3:
                var inst = CommercialStepMappedInstance()
                inst.entity_id = ent.id
                inst.name = ent.get_str(margs[0])
                inst.rep_map_ref = ent.get_ref(margs[1])
                inst.target_ref = ent.get_ref(margs[2])

                # Resolve REPRESENTATION_MAP(#mapping_origin, #mapped_representation)
                var rmidx_opt = id_to_idx.get(inst.rep_map_ref)
                if rmidx_opt:
                    ref rment = entities[rmidx_opt.value()]
                    var rmargs = rment.find_sub_args("REPRESENTATION_MAP")
                    if len(rmargs) >= 2:
                        inst.mapped_rep_ref = rment.get_ref(rmargs[1])
                        var mrep_opt = id_to_idx.get(inst.mapped_rep_ref)
                        if mrep_opt:
                            ref mrep = entities[mrep_opt.value()]
                            if len(mrep.arg_ids) >= 1:
                                inst.mapped_rep_name = mrep.get_str(mrep.arg_ids[0])

                # Resolve CARTESIAN_TRANSFORMATION_OPERATOR_3D or AXIS2_PLACEMENT_3D target
                var tidx_opt = id_to_idx.get(inst.target_ref)
                if tidx_opt:
                    ref tent = entities[tidx_opt.value()]
                    if (
                        tent.has_sub_type("CARTESIAN_TRANSFORMATION_OPERATOR_3D")
                        or tent.has_sub_type("CARTESIAN_TRANSFORMATION_OPERATOR")
                    ):
                        var targs = tent.find_sub_args(
                            "CARTESIAN_TRANSFORMATION_OPERATOR_3D"
                            if tent.has_sub_type("CARTESIAN_TRANSFORMATION_OPERATOR_3D")
                            else "CARTESIAN_TRANSFORMATION_OPERATOR"
                        )
                        # (name, description, axis1, axis2, local_origin, scale, [axis3])
                        if len(targs) >= 3:
                            var ax1_ref = tent.get_ref(targs[2])
                            if ax1_ref >= 0:
                                inst.axis_x = _norm_f64(
                                    _step_read_vec3d(entities, id_to_idx, ax1_ref, 1.0, inst.axis_x)
                                )
                        if len(targs) >= 4:
                            var ax2_ref = tent.get_ref(targs[3])
                            if ax2_ref >= 0:
                                inst.axis_y = _norm_f64(
                                    _step_read_vec3d(entities, id_to_idx, ax2_ref, 1.0, inst.axis_y)
                                )
                        if len(targs) >= 5:
                            var org_ref = tent.get_ref(targs[4])
                            if org_ref >= 0:
                                inst.origin = _step_read_vec3d(entities, id_to_idx, org_ref, uscale, inst.origin)
                        if len(targs) >= 6:
                            var sc_nd = targs[5]
                            if tent.nodes[sc_nd].kind == STEP_ARG_FLOAT or tent.nodes[sc_nd].kind == STEP_ARG_INT:
                                var sc = _step_arg_f64(tent, sc_nd)
                                if sc > 0.0:
                                    inst.scale = sc
                        if len(targs) >= 7:
                            var ax3_ref = tent.get_ref(targs[6])
                            if ax3_ref >= 0:
                                inst.axis_z = _norm_f64(
                                    _step_read_vec3d(entities, id_to_idx, ax3_ref, 1.0, inst.axis_z)
                                )
                            else:
                                inst.axis_z = _norm_f64(inst.axis_x.cross(inst.axis_y))
                        else:
                            inst.axis_z = _norm_f64(inst.axis_x.cross(inst.axis_y))
                    elif tent.has_sub_type("AXIS2_PLACEMENT_3D"):
                        var ax = _step_read_axis2(entities, id_to_idx, inst.target_ref, uscale)
                        inst.origin = ax[0]
                        inst.axis_z = ax[1]
                        inst.axis_x = ax[2]
                        inst.axis_y = _norm_f64(inst.axis_z.cross(inst.axis_x))

                report.mapped_instances.append(inst^)

    report.ok = True
    return report^


# ============================================================================
# 4. Commercial Multi-Part STEP Assembly -> Live `TrimmedBRepSolid` Assembly
# ============================================================================


struct CommercialStepAssemblyBody(Copyable, Movable):
    """A placed, unit-scaled, SE(3)-transformed editable `TrimmedBRepSolid` from a STEP assembly."""

    var name: String
    var solid: TrimmedBRepSolid
    var color_r: Float64
    var color_g: Float64
    var color_b: Float64
    var has_style: Bool
    var is_watertight: Bool
    var open_edges: Int
    var non_manifold_edges: Int
    var volume: Float64

    def __init__(out self):
        self.name = ""
        self.solid = TrimmedBRepSolid()
        self.color_r = 0.75
        self.color_g = 0.75
        self.color_b = 0.75
        self.has_style = False
        self.is_watertight = False
        self.open_edges = 0
        self.non_manifold_edges = 0
        self.volume = 0.0

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.solid = copy.solid.copy()
        self.color_r = copy.color_r
        self.color_g = copy.color_g
        self.color_b = copy.color_b
        self.has_style = copy.has_style
        self.is_watertight = copy.is_watertight
        self.open_edges = copy.open_edges
        self.non_manifold_edges = copy.non_manifold_edges
        self.volume = copy.volume


struct CommercialStepAssembly(Copyable, Movable):
    """Multi-part commercial STEP assembly converted to live watertight `TrimmedBRepSolid` bodies."""

    var unit_name: String
    var unit_scale_m: Float64
    var bodies: List[CommercialStepAssemblyBody]
    var nauo_links: Int
    var total_faces: Int
    var pcurves_used: Int
    var complex_nurbs_used: Int

    def __init__(out self):
        self.unit_name = "METRE"
        self.unit_scale_m = 1.0
        self.bodies = List[CommercialStepAssemblyBody]()
        self.nauo_links = 0
        self.total_faces = 0
        self.pcurves_used = 0
        self.complex_nurbs_used = 0

    def __init__(out self, *, copy: Self):
        self.unit_name = copy.unit_name
        self.unit_scale_m = copy.unit_scale_m
        self.bodies = copy.bodies.copy()
        self.nauo_links = copy.nauo_links
        self.total_faces = copy.total_faces
        self.pcurves_used = copy.pcurves_used
        self.complex_nurbs_used = copy.complex_nurbs_used


@fieldwise_init
struct _StepClosedCircleSplit(Copyable, ImplicitlyCopyable, Movable):
    var eid0: Int
    var eid1: Int
    var v0: Int
    var v1: Int
    var frame: Frame3d
    var radius: Float64
    var same_sense: Bool


@fieldwise_init
struct _StepStyleRGB(Copyable, ImplicitlyCopyable, Movable):
    var r: Float64
    var g: Float64
    var b: Float64


def _step_resolve_units_and_angle(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
) -> Tuple[String, Float64, Float64]:
    """Resolve length unit `(unit_name, scale_to_meters)` and plane angle scale to radians."""
    var length_unit_scales = Dict[Int, Float64]()
    var length_unit_names = Dict[Int, String]()
    var length_unit_is_conv = Dict[Int, Bool]()
    var found_si_length = False
    var si_unit_name = String("METRE")
    var si_unit_scale = 1.0
    var angle_scale = 1.0

    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("SI_UNIT"):
            var sargs = ent.find_sub_args("SI_UNIT")
            var si_res = _step_si_length_scale(ent, sargs)
            if si_res[0]:
                length_unit_scales[ent.id] = si_res[2]
                length_unit_names[ent.id] = si_res[1]
                length_unit_is_conv[ent.id] = False
                if not found_si_length:
                    found_si_length = True
                    si_unit_name = si_res[1]
                    si_unit_scale = si_res[2]

    var found_conv_length = False
    var conv_unit_name = String("")
    var conv_unit_scale = 1.0

    for _pass in range(3):
        for i in range(len(entities)):
            ref ent = entities[i]
            if not ent.has_sub_type("CONVERSION_BASED_UNIT"):
                continue
            var cargs = ent.find_sub_args("CONVERSION_BASED_UNIT")
            var cname = _to_upper_ascii(ent.get_str(cargs[0])) if len(cargs) >= 1 else String("")
            if ent.has_sub_type("PLANE_ANGLE_UNIT"):
                if cname == "DEGREE" or cname == "DEGREES" or cname == "DEG":
                    angle_scale = GEOM_PI / 180.0
                continue
            if ent.has_sub_type("SOLID_ANGLE_UNIT"):
                continue
            var is_length_conv = (
                ent.has_sub_type("LENGTH_UNIT")
                or cname == "INCH"
                or cname == "INCHES"
                or cname == "IN"
                or cname == "FOOT"
                or cname == "FEET"
                or cname == "FT"
                or cname == "YARD"
                or cname == "YD"
                or cname == "MILLIMETRE"
                or cname == "MILLIMETER"
                or cname == "MM"
            )
            var measure_ref = ent.get_ref(cargs[1]) if len(cargs) >= 2 else -1
            var factor = 0.0
            var base_scale = 1.0
            var resolved_base = False
            if measure_ref >= 0:
                var midx_opt = id_to_idx.get(measure_ref)
                if midx_opt:
                    ref ment = entities[midx_opt.value()]
                    var is_lmwu = ment.has_sub_type("LENGTH_MEASURE_WITH_UNIT")
                    var is_mwu = ment.has_sub_type("MEASURE_WITH_UNIT")
                    if is_lmwu or is_mwu:
                        var margs = ment.find_sub_args(
                            "LENGTH_MEASURE_WITH_UNIT" if is_lmwu else "MEASURE_WITH_UNIT"
                        )
                        if is_lmwu:
                            is_length_conv = True
                        elif len(margs) >= 1:
                            var mn = margs[0]
                            if mn >= 0 and mn < len(ment.nodes) and ment.nodes[mn].kind == STEP_ARG_TYPED:
                                var tname = _to_upper_ascii(ment.nodes[mn].text)
                                if tname == "LENGTH_MEASURE" or tname == "POSITIVE_LENGTH_MEASURE":
                                    is_length_conv = True
                        if len(margs) >= 1:
                            factor = _step_arg_f64(ment, margs[0])
                        if len(margs) >= 2:
                            var uref = ment.get_ref(margs[1])
                            var b_opt = length_unit_scales.get(uref)
                            if b_opt:
                                base_scale = b_opt.value()
                                resolved_base = True
                            elif found_si_length:
                                base_scale = si_unit_scale

            if is_length_conv:
                var uname = cname if cname.byte_length() > 0 else String("CONVERSION_UNIT")
                var us: Float64
                if factor > 0.0 and (resolved_base or found_si_length):
                    us = factor * base_scale
                elif factor > 0.0:
                    us = factor
                elif cname == "INCH" or cname == "INCHES" or cname == "IN":
                    us = 0.0254
                elif cname == "FOOT" or cname == "FEET" or cname == "FT":
                    us = 0.3048
                elif cname == "YARD" or cname == "YD":
                    us = 0.9144
                elif cname == "MILLIMETRE" or cname == "MILLIMETER" or cname == "MM":
                    us = 0.001
                else:
                    us = 1.0
                length_unit_scales[ent.id] = us
                length_unit_names[ent.id] = uname
                length_unit_is_conv[ent.id] = True
                found_conv_length = True
                conv_unit_name = uname
                conv_unit_scale = us

    var found_ctx_conv = False
    var ctx_conv_name = String("")
    var ctx_conv_scale = 1.0
    var found_ctx_si = False
    var ctx_si_name = String("")
    var ctx_si_scale = 1.0

    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("GLOBAL_UNIT_ASSIGNED_CONTEXT"):
            var uargs = ent.find_sub_args("GLOBAL_UNIT_ASSIGNED_CONTEXT")
            if len(uargs) >= 1:
                var lid = uargs[0]
                if lid >= 0 and lid < len(ent.nodes) and ent.nodes[lid].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[lid].children.copy()
                    for ki in range(len(kids)):
                        var uref = ent.get_ref(kids[ki])
                        var sc_opt = length_unit_scales.get(uref)
                        if sc_opt:
                            var un = length_unit_names.get(uref).or_else("METRE")
                            var is_c = length_unit_is_conv.get(uref).or_else(False)
                            if is_c and not found_ctx_conv:
                                found_ctx_conv = True
                                ctx_conv_name = un
                                ctx_conv_scale = sc_opt.value()
                            elif (not is_c) and not found_ctx_si:
                                found_ctx_si = True
                                ctx_si_name = un
                                ctx_si_scale = sc_opt.value()

    if found_ctx_conv:
        return (ctx_conv_name, ctx_conv_scale, angle_scale)
    if found_ctx_si:
        return (ctx_si_name, ctx_si_scale, angle_scale)
    if found_conv_length:
        return (conv_unit_name, conv_unit_scale, angle_scale)
    if found_si_length:
        return (si_unit_name, si_unit_scale, angle_scale)
    return (String("METRE"), 1.0, angle_scale)


struct _StepUnitTable(Copyable, Movable):
    """Per-representation & global STEP length/angle unit resolution table."""

    var global_unit_name: String
    var global_length_scale: Float64
    var global_angle_scale: Float64
    var ctx_length_scale: Dict[Int, Float64]
    var ctx_angle_scale: Dict[Int, Float64]
    var rep_length_scale: Dict[Int, Float64]
    var rep_angle_scale: Dict[Int, Float64]

    def __init__(out self):
        self.global_unit_name = "METRE"
        self.global_length_scale = 1.0
        self.global_angle_scale = 1.0
        self.ctx_length_scale = Dict[Int, Float64]()
        self.ctx_angle_scale = Dict[Int, Float64]()
        self.rep_length_scale = Dict[Int, Float64]()
        self.rep_angle_scale = Dict[Int, Float64]()

    def __init__(out self, *, copy: Self):
        self.global_unit_name = copy.global_unit_name
        self.global_length_scale = copy.global_length_scale
        self.global_angle_scale = copy.global_angle_scale
        self.ctx_length_scale = copy.ctx_length_scale.copy()
        self.ctx_angle_scale = copy.ctx_angle_scale.copy()
        self.rep_length_scale = copy.rep_length_scale.copy()
        self.rep_angle_scale = copy.rep_angle_scale.copy()

    def length_scale_for_rep(self, rep_ref: Int) -> Float64:
        var opt = self.rep_length_scale.get(rep_ref)
        if opt:
            return opt.value()
        return self.global_length_scale

    def angle_scale_for_rep(self, rep_ref: Int) -> Float64:
        var opt = self.rep_angle_scale.get(rep_ref)
        if opt:
            return opt.value()
        return self.global_angle_scale


def _step_rep_context_ref(ent: StepEntity) -> Int:
    """Extract `context_of_items` entity ref from a shape representation entity."""
    var rargs = ent.find_sub_args("ADVANCED_BREP_SHAPE_REPRESENTATION")
    if len(rargs) < 3:
        rargs = ent.find_sub_args("MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    if len(rargs) < 3:
        rargs = ent.find_sub_args("SHAPE_REPRESENTATION")
    if len(rargs) < 3:
        rargs = ent.find_sub_args("REPRESENTATION")
    if len(rargs) >= 3:
        return ent.get_ref(rargs[2])
    return -1


def _step_build_unit_table(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
) -> _StepUnitTable:
    """Resolve per-representation `GEOMETRIC_REPRESENTATION_CONTEXT` units plus global fallback."""
    var tbl = _StepUnitTable()
    var gres = _step_resolve_units_and_angle(entities, id_to_idx)
    tbl.global_unit_name = gres[0]
    tbl.global_length_scale = gres[1]
    tbl.global_angle_scale = gres[2]

    var length_unit_scales = Dict[Int, Float64]()
    var length_unit_is_conv = Dict[Int, Bool]()
    var angle_unit_scales = Dict[Int, Float64]()
    var found_si_length = False
    var si_unit_scale = 1.0

    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("SI_UNIT"):
            var sargs = ent.find_sub_args("SI_UNIT")
            var si_res = _step_si_length_scale(ent, sargs)
            if si_res[0]:
                length_unit_scales[ent.id] = si_res[2]
                length_unit_is_conv[ent.id] = False
                if not found_si_length:
                    found_si_length = True
                    si_unit_scale = si_res[2]
            elif len(sargs) >= 2 and _to_upper_ascii(ent.get_str(sargs[1])) == "RADIAN":
                angle_unit_scales[ent.id] = 1.0

    for _pass in range(3):
        for i in range(len(entities)):
            ref ent = entities[i]
            if not ent.has_sub_type("CONVERSION_BASED_UNIT"):
                continue
            var cargs = ent.find_sub_args("CONVERSION_BASED_UNIT")
            var cname = _to_upper_ascii(ent.get_str(cargs[0])) if len(cargs) >= 1 else String("")
            if ent.has_sub_type("PLANE_ANGLE_UNIT"):
                if cname == "DEGREE" or cname == "DEGREES" or cname == "DEG":
                    angle_unit_scales[ent.id] = GEOM_PI / 180.0
                else:
                    var mref = ent.get_ref(cargs[1]) if len(cargs) >= 2 else -1
                    var midx = id_to_idx.get(mref)
                    if midx:
                        ref ment = entities[midx.value()]
                        var margs = ment.find_sub_args("PLANE_ANGLE_MEASURE_WITH_UNIT")
                        if len(margs) == 0:
                            margs = ment.find_sub_args("MEASURE_WITH_UNIT")
                        if len(margs) >= 1:
                            var fac = _step_arg_f64(ment, margs[0])
                            if fac > 0.0:
                                angle_unit_scales[ent.id] = fac
                continue
            if ent.has_sub_type("SOLID_ANGLE_UNIT"):
                continue
            var is_length_conv = (
                ent.has_sub_type("LENGTH_UNIT")
                or cname == "INCH"
                or cname == "INCHES"
                or cname == "IN"
                or cname == "FOOT"
                or cname == "FEET"
                or cname == "FT"
                or cname == "YARD"
                or cname == "YD"
                or cname == "MILLIMETRE"
                or cname == "MILLIMETER"
                or cname == "MM"
            )
            var measure_ref = ent.get_ref(cargs[1]) if len(cargs) >= 2 else -1
            var factor = 0.0
            var base_scale = 1.0
            var resolved_base = False
            if measure_ref >= 0:
                var midx_opt = id_to_idx.get(measure_ref)
                if midx_opt:
                    ref ment = entities[midx_opt.value()]
                    var is_lmwu = ment.has_sub_type("LENGTH_MEASURE_WITH_UNIT")
                    var is_mwu = ment.has_sub_type("MEASURE_WITH_UNIT")
                    if is_lmwu or is_mwu:
                        var margs = ment.find_sub_args(
                            "LENGTH_MEASURE_WITH_UNIT" if is_lmwu else "MEASURE_WITH_UNIT"
                        )
                        if is_lmwu:
                            is_length_conv = True
                        elif len(margs) >= 1:
                            var mn = margs[0]
                            if mn >= 0 and mn < len(ment.nodes) and ment.nodes[mn].kind == STEP_ARG_TYPED:
                                var tname = _to_upper_ascii(ment.nodes[mn].text)
                                if tname == "LENGTH_MEASURE" or tname == "POSITIVE_LENGTH_MEASURE":
                                    is_length_conv = True
                        if len(margs) >= 1:
                            factor = _step_arg_f64(ment, margs[0])
                        if len(margs) >= 2:
                            var uref = ment.get_ref(margs[1])
                            var b_opt = length_unit_scales.get(uref)
                            if b_opt:
                                base_scale = b_opt.value()
                                resolved_base = True
                            elif found_si_length:
                                base_scale = si_unit_scale
            if is_length_conv:
                var us: Float64
                if factor > 0.0 and (resolved_base or found_si_length):
                    us = factor * base_scale
                elif factor > 0.0:
                    us = factor
                elif cname == "INCH" or cname == "INCHES" or cname == "IN":
                    us = 0.0254
                elif cname == "FOOT" or cname == "FEET" or cname == "FT":
                    us = 0.3048
                elif cname == "YARD" or cname == "YD":
                    us = 0.9144
                elif cname == "MILLIMETRE" or cname == "MILLIMETER" or cname == "MM":
                    us = 0.001
                else:
                    us = 1.0
                length_unit_scales[ent.id] = us
                length_unit_is_conv[ent.id] = True

    # Map each GLOBAL_UNIT_ASSIGNED_CONTEXT entity ID -> its exact length & angle scale
    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("GLOBAL_UNIT_ASSIGNED_CONTEXT"):
            var uargs = ent.find_sub_args("GLOBAL_UNIT_ASSIGNED_CONTEXT")
            if len(uargs) >= 1:
                var lid = uargs[0]
                if lid >= 0 and lid < len(ent.nodes) and ent.nodes[lid].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[lid].children.copy()
                    var has_conv = False
                    var conv_sc = 1.0
                    var has_si = False
                    var si_sc = 1.0
                    var has_ang = False
                    var ang_sc = 1.0
                    for ki in range(len(kids)):
                        var uref = ent.get_ref(kids[ki])
                        var lsc_opt = length_unit_scales.get(uref)
                        if lsc_opt:
                            var is_c = length_unit_is_conv.get(uref).or_else(False)
                            if is_c and not has_conv:
                                has_conv = True
                                conv_sc = lsc_opt.value()
                            elif (not is_c) and not has_si:
                                has_si = True
                                si_sc = lsc_opt.value()
                        var asc_opt = angle_unit_scales.get(uref)
                        if asc_opt and not has_ang:
                            has_ang = True
                            ang_sc = asc_opt.value()
                    if has_conv:
                        tbl.ctx_length_scale[ent.id] = conv_sc
                    elif has_si:
                        tbl.ctx_length_scale[ent.id] = si_sc
                    if has_ang:
                        tbl.ctx_angle_scale[ent.id] = ang_sc

    # Map every shape representation entity ID -> its own context's length & angle scale
    for i in range(len(entities)):
        ref ent = entities[i]
        if (
            ent.has_sub_type("ADVANCED_BREP_SHAPE_REPRESENTATION")
            or ent.has_sub_type("MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
            or ent.has_sub_type("SHAPE_REPRESENTATION")
            or ent.has_sub_type("REPRESENTATION")
        ):
            var ctx_ref = _step_rep_context_ref(ent)
            if ctx_ref >= 0:
                var cl_opt = tbl.ctx_length_scale.get(ctx_ref)
                if cl_opt:
                    tbl.rep_length_scale[ent.id] = cl_opt.value()
                var ca_opt = tbl.ctx_angle_scale.get(ctx_ref)
                if ca_opt:
                    tbl.rep_angle_scale[ent.id] = ca_opt.value()

    return tbl^


def _step_read_vec2d(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ref_id: Int,
    scale_u: Float64,
    scale_v: Float64,
    default_v: Vec2d,
) -> Vec2d:
    var idx_opt = id_to_idx.get(ref_id)
    if not idx_opt:
        return default_v
    ref ent = entities[idx_opt.value()]
    if len(ent.arg_ids) < 2:
        return default_v
    var list_id = ent.arg_ids[1]
    if list_id < 0 or list_id >= len(ent.nodes) or ent.nodes[list_id].kind != STEP_ARG_LIST:
        return default_v
    var kids = ent.nodes[list_id].children.copy()
    if len(kids) < 2:
        return default_v
    return Vec2d(
        _step_arg_f64(ent, kids[0]) * scale_u,
        _step_arg_f64(ent, kids[1]) * scale_v,
    )


def _step_frame_from_axis2(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ax_ref: Int,
    uscale: Float64,
) -> Frame3d:
    var ax = _step_read_axis2(entities, id_to_idx, ax_ref, uscale)
    return Frame3d.from_origin_xz(ax[0], ax[2], ax[1])


def _step_frame_from_placement(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ref_id: Int,
    uscale: Float64,
) -> Frame3d:
    """Resolve `AXIS2_PLACEMENT_3D` or `CARTESIAN_TRANSFORMATION_OPERATOR_3D` to a right-handed `Frame3d`."""
    var idx_opt = id_to_idx.get(ref_id)
    if not idx_opt:
        return Frame3d.identity()
    ref ent = entities[idx_opt.value()]
    if (
        ent.has_sub_type("CARTESIAN_TRANSFORMATION_OPERATOR_3D")
        or ent.has_sub_type("CARTESIAN_TRANSFORMATION_OPERATOR")
    ):
        var targs = ent.find_sub_args(
            "CARTESIAN_TRANSFORMATION_OPERATOR_3D"
            if ent.has_sub_type("CARTESIAN_TRANSFORMATION_OPERATOR_3D")
            else "CARTESIAN_TRANSFORMATION_OPERATOR"
        )
        var ax_x = Vec3d(1.0, 0.0, 0.0)
        var ax_y = Vec3d(0.0, 1.0, 0.0)
        var ax_z = Vec3d(0.0, 0.0, 1.0)
        var orig = Vec3d(0.0, 0.0, 0.0)
        if len(targs) >= 3:
            var r1 = ent.get_ref(targs[2])
            if r1 >= 0:
                ax_x = _norm_f64(_step_read_vec3d(entities, id_to_idx, r1, 1.0, ax_x))
        if len(targs) >= 4:
            var r2 = ent.get_ref(targs[3])
            if r2 >= 0:
                ax_y = _norm_f64(_step_read_vec3d(entities, id_to_idx, r2, 1.0, ax_y))
        if len(targs) >= 5:
            var ro = ent.get_ref(targs[4])
            if ro >= 0:
                orig = _step_read_vec3d(entities, id_to_idx, ro, uscale, orig)
        if len(targs) >= 7:
            var r3 = ent.get_ref(targs[6])
            if r3 >= 0:
                ax_z = _norm_f64(_step_read_vec3d(entities, id_to_idx, r3, 1.0, ax_z))
            else:
                ax_z = _norm_f64(ax_x.cross(ax_y))
        else:
            ax_z = _norm_f64(ax_x.cross(ax_y))
        return Frame3d.from_origin_xz(orig, ax_x, ax_z)
    return _step_frame_from_axis2(entities, id_to_idx, ref_id, uscale)


def _se3_between_frames(
    f_from: Frame3d, f_to: Frame3d
) -> Tuple[Array[Float64, 9], Vec3d]:
    """Compute exact rigid SE(3) `(R, t)` mapping `p` from `f_from` to `f_to` (`p' = R*p + t`)."""
    var R = Array[Float64, 9](fill=0.0)
    var x1 = f_from.x_dir
    var y1 = f_from.y_dir
    var z1 = f_from.z_dir
    var x2 = f_to.x_dir
    var y2 = f_to.y_dir
    var z2 = f_to.z_dir

    R[0] = x2.x * x1.x + y2.x * y1.x + z2.x * z1.x
    R[1] = x2.x * x1.y + y2.x * y1.y + z2.x * z1.y
    R[2] = x2.x * x1.z + y2.x * y1.z + z2.x * z1.z
    R[3] = x2.y * x1.x + y2.y * y1.x + z2.y * z1.x
    R[4] = x2.y * x1.y + y2.y * y1.y + z2.y * z1.y
    R[5] = x2.y * x1.z + y2.y * y1.z + z2.y * z1.z
    R[6] = x2.z * x1.x + y2.z * y1.x + z2.z * z1.x
    R[7] = x2.z * x1.y + y2.z * y1.y + z2.z * z1.y
    R[8] = x2.z * x1.z + y2.z * y1.z + z2.z * z1.z

    var o1 = f_from.origin
    var ro1 = Vec3d(
        R[0] * o1.x + R[1] * o1.y + R[2] * o1.z,
        R[3] * o1.x + R[4] * o1.y + R[5] * o1.z,
        R[6] * o1.x + R[7] * o1.y + R[8] * o1.z,
    )
    return (R^, f_to.origin - ro1)


@fieldwise_init
struct _StepSE3(Copyable, Movable):
    var R: Array[Float64, 9]
    var t: Vec3d


def _se3_identity() -> _StepSE3:
    var R = Array[Float64, 9](fill=0.0)
    R[0] = 1.0
    R[4] = 1.0
    R[8] = 1.0
    return _StepSE3(R^, Vec3d(0.0, 0.0, 0.0))


def _se3_compose(parent: _StepSE3, local: _StepSE3) -> _StepSE3:
    """Compose rigid SE(3) transforms: `T_world = T_parent * T_local` (`p' = R_p*(R_l*p + t_l) + t_p`)."""
    var R = Array[Float64, 9](fill=0.0)
    for r in range(3):
        for c in range(3):
            R[r * 3 + c] = (
                parent.R[r * 3 + 0] * local.R[0 * 3 + c]
                + parent.R[r * 3 + 1] * local.R[1 * 3 + c]
                + parent.R[r * 3 + 2] * local.R[2 * 3 + c]
            )
    var lt = local.t
    var rt = Vec3d(
        parent.R[0] * lt.x + parent.R[1] * lt.y + parent.R[2] * lt.z,
        parent.R[3] * lt.x + parent.R[4] * lt.y + parent.R[5] * lt.z,
        parent.R[6] * lt.x + parent.R[7] * lt.y + parent.R[8] * lt.z,
    )
    return _StepSE3(R^, parent.t + rt)


struct _StepNauoEdge(Copyable, Movable):
    var occ_name: String
    var prod_name: String
    var parent_pd: Int
    var child_pd: Int
    var child_rep_ref: Int
    var local_xform: _StepSE3
    var has_xform: Bool

    def __init__(out self):
        self.occ_name = ""
        self.prod_name = ""
        self.parent_pd = -1
        self.child_pd = -1
        self.child_rep_ref = -1
        self.local_xform = _se3_identity()
        self.has_xform = False

    def __init__(out self, *, copy: Self):
        self.occ_name = copy.occ_name
        self.prod_name = copy.prod_name
        self.parent_pd = copy.parent_pd
        self.child_pd = copy.child_pd
        self.child_rep_ref = copy.child_rep_ref
        self.local_xform = copy.local_xform.copy()
        self.has_xform = copy.has_xform


def _step_expand_knots(mults: List[Int], knots: List[Float64]) -> List[Float64]:
    var expanded = List[Float64]()
    var n = min(len(mults), len(knots))
    for i in range(n):
        var m = mults[i]
        var kv = knots[i]
        for _ in range(m):
            expanded.append(kv)
    return expanded^


def _step_reverse_nurbs_curve_3d(c: NurbsCurve3D) -> NurbsCurve3D:
    var n_pts = len(c.ctrl_pts)
    var n_k = len(c.knots)
    if n_pts == 0 or n_k == 0:
        return c.copy()
    var dom = c.domain()
    var u_sum = dom.u + dom.v
    var rk = List[Float64](capacity=n_k)
    for i in range(n_k):
        rk.append(u_sum - c.knots[n_k - 1 - i])
    var rpts = List[Vec4d](capacity=n_pts)
    for i in range(n_pts):
        rpts.append(c.ctrl_pts[n_pts - 1 - i])
    return NurbsCurve3D(c.degree, rk, rpts)


def _step_reverse_nurbs_curve_2d(c: NurbsCurve2D) -> NurbsCurve2D:
    var n_pts = len(c.ctrl_pts)
    var n_k = len(c.knots)
    if n_pts == 0 or n_k == 0:
        return c.copy()
    var dom = c.domain()
    var u_sum = dom.u + dom.v
    var rk = List[Float64](capacity=n_k)
    for i in range(n_k):
        rk.append(u_sum - c.knots[n_k - 1 - i])
    var rpts = List[Vec3d](capacity=n_pts)
    for i in range(n_pts):
        rpts.append(c.ctrl_pts[n_pts - 1 - i])
    return NurbsCurve2D(c.degree, rk, rpts)


def _step_normalize_nurbs_curve_2d(c: NurbsCurve2D) -> NurbsCurve2D:
    var dom = c.domain()
    var span = dom.v - dom.u
    if abs(span) <= 1.0e-15:
        return c.copy()
    var inv_s = 1.0 / span
    var nk = List[Float64](capacity=len(c.knots))
    for i in range(len(c.knots)):
        nk.append((c.knots[i] - dom.u) * inv_s)
    return NurbsCurve2D(c.degree, nk, c.ctrl_pts)


def _step_parse_nurbs_surface(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ent: StepEntity,
    uscale: Float64,
) -> Tuple[Bool, NurbsSurface3D]:
    """Parse simple or complex multi-line rational/polynomial `B_SPLINE_SURFACE_WITH_KNOTS`."""
    var deg_u: Int
    var deg_v: Int
    var num_u = 0
    var num_v = 0
    var pts = List[Vec3d]()
    var weights = List[Float64]()
    var u_mults = List[Int]()
    var v_mults = List[Int]()
    var u_knots = List[Float64]()
    var v_knots = List[Float64]()

    if ent.is_complex:
        var bs_args = ent.find_sub_args("B_SPLINE_SURFACE")
        if len(bs_args) < 3:
            return (False, NurbsSurface3D())
        deg_u = ent.get_int(bs_args[0])
        deg_v = ent.get_int(bs_args[1])
        var cp_lid = bs_args[2]
        if cp_lid >= 0 and cp_lid < len(ent.nodes) and ent.nodes[cp_lid].kind == STEP_ARG_LIST:
            var rows = ent.nodes[cp_lid].children.copy()
            num_u = len(rows)
            for ui in range(num_u):
                var rid = rows[ui]
                if rid >= 0 and rid < len(ent.nodes) and ent.nodes[rid].kind == STEP_ARG_LIST:
                    var cols = ent.nodes[rid].children.copy()
                    if ui == 0:
                        num_v = len(cols)
                    for vi in range(len(cols)):
                        pts.append(
                            _step_read_vec3d(
                                entities, id_to_idx, ent.get_ref(cols[vi]), uscale, Vec3d(0.0, 0.0, 0.0)
                            )
                        )
        var bsk_args = ent.find_sub_args("B_SPLINE_SURFACE_WITH_KNOTS")
        if len(bsk_args) >= 4:
            var uml = bsk_args[0]
            var vml = bsk_args[1]
            var ukl = bsk_args[2]
            var vkl = bsk_args[3]
            if uml >= 0 and uml < len(ent.nodes) and ent.nodes[uml].kind == STEP_ARG_LIST:
                var ns = ent.nodes[uml].children.copy()
                for k in range(len(ns)):
                    u_mults.append(ent.get_int(ns[k]))
            if vml >= 0 and vml < len(ent.nodes) and ent.nodes[vml].kind == STEP_ARG_LIST:
                var ns = ent.nodes[vml].children.copy()
                for k in range(len(ns)):
                    v_mults.append(ent.get_int(ns[k]))
            if ukl >= 0 and ukl < len(ent.nodes) and ent.nodes[ukl].kind == STEP_ARG_LIST:
                var ns = ent.nodes[ukl].children.copy()
                for k in range(len(ns)):
                    u_knots.append(_step_arg_f64(ent, ns[k]))
            if vkl >= 0 and vkl < len(ent.nodes) and ent.nodes[vkl].kind == STEP_ARG_LIST:
                var ns = ent.nodes[vkl].children.copy()
                for k in range(len(ns)):
                    v_knots.append(_step_arg_f64(ent, ns[k]))
        var rat_args = ent.find_sub_args("RATIONAL_B_SPLINE_SURFACE")
        if len(rat_args) >= 1:
            var w_lid = rat_args[0]
            if w_lid >= 0 and w_lid < len(ent.nodes) and ent.nodes[w_lid].kind == STEP_ARG_LIST:
                var w_rows = ent.nodes[w_lid].children.copy()
                for ui in range(len(w_rows)):
                    var wrid = w_rows[ui]
                    if wrid >= 0 and wrid < len(ent.nodes) and ent.nodes[wrid].kind == STEP_ARG_LIST:
                        var w_cols = ent.nodes[wrid].children.copy()
                        for vi in range(len(w_cols)):
                            weights.append(_step_arg_f64(ent, w_cols[vi]))
    else:
        # Simple B_SPLINE_SURFACE_WITH_KNOTS(name, u_deg, v_deg, cp_list, form, uc, vc, si, um, vm, uk, vk, kspec)
        var args = ent.find_sub_args("B_SPLINE_SURFACE_WITH_KNOTS")
        if len(args) < 12:
            return (False, NurbsSurface3D())
        deg_u = ent.get_int(args[1])
        deg_v = ent.get_int(args[2])
        var cp_lid = args[3]
        if cp_lid >= 0 and cp_lid < len(ent.nodes) and ent.nodes[cp_lid].kind == STEP_ARG_LIST:
            var rows = ent.nodes[cp_lid].children.copy()
            num_u = len(rows)
            for ui in range(num_u):
                var rid = rows[ui]
                if rid >= 0 and rid < len(ent.nodes) and ent.nodes[rid].kind == STEP_ARG_LIST:
                    var cols = ent.nodes[rid].children.copy()
                    if ui == 0:
                        num_v = len(cols)
                    for vi in range(len(cols)):
                        pts.append(
                            _step_read_vec3d(
                                entities, id_to_idx, ent.get_ref(cols[vi]), uscale, Vec3d(0.0, 0.0, 0.0)
                            )
                        )
        var uml = args[8]
        var vml = args[9]
        var ukl = args[10]
        var vkl = args[11]
        if uml >= 0 and uml < len(ent.nodes) and ent.nodes[uml].kind == STEP_ARG_LIST:
            var ns = ent.nodes[uml].children.copy()
            for k in range(len(ns)):
                u_mults.append(ent.get_int(ns[k]))
        if vml >= 0 and vml < len(ent.nodes) and ent.nodes[vml].kind == STEP_ARG_LIST:
            var ns = ent.nodes[vml].children.copy()
            for k in range(len(ns)):
                v_mults.append(ent.get_int(ns[k]))
        if ukl >= 0 and ukl < len(ent.nodes) and ent.nodes[ukl].kind == STEP_ARG_LIST:
            var ns = ent.nodes[ukl].children.copy()
            for k in range(len(ns)):
                u_knots.append(_step_arg_f64(ent, ns[k]))
        if vkl >= 0 and vkl < len(ent.nodes) and ent.nodes[vkl].kind == STEP_ARG_LIST:
            var ns = ent.nodes[vkl].children.copy()
            for k in range(len(ns)):
                v_knots.append(_step_arg_f64(ent, ns[k]))

    if num_u < 2 or num_v < 2 or len(pts) != num_u * num_v:
        return (False, NurbsSurface3D())
    var ku = _step_expand_knots(u_mults, u_knots)
    var kv = _step_expand_knots(v_mults, v_knots)
    if len(ku) != num_u + deg_u + 1 or len(kv) != num_v + deg_v + 1:
        return (False, NurbsSurface3D())
    if len(weights) != len(pts):
        weights = List[Float64](length=len(pts), fill=1.0)
    return (True, NurbsSurface3D.from_grid_weights(deg_u, deg_v, ku, kv, num_u, num_v, pts, weights))


def _step_parse_nurbs_curve_3d(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ent: StepEntity,
    uscale: Float64,
) -> Tuple[Bool, NurbsCurve3D]:
    var deg: Int
    var pts = List[Vec3d]()
    var weights = List[Float64]()
    var mults = List[Int]()
    var knots = List[Float64]()

    if ent.is_complex:
        var bc_args = ent.find_sub_args("B_SPLINE_CURVE")
        if len(bc_args) < 2:
            return (False, NurbsCurve3D())
        deg = ent.get_int(bc_args[0])
        var cp_lid = bc_args[1]
        if cp_lid >= 0 and cp_lid < len(ent.nodes) and ent.nodes[cp_lid].kind == STEP_ARG_LIST:
            var kids = ent.nodes[cp_lid].children.copy()
            for k in range(len(kids)):
                pts.append(
                    _step_read_vec3d(
                        entities, id_to_idx, ent.get_ref(kids[k]), uscale, Vec3d(0.0, 0.0, 0.0)
                    )
                )
        var bck_args = ent.find_sub_args("B_SPLINE_CURVE_WITH_KNOTS")
        if len(bck_args) >= 2:
            var ml = bck_args[0]
            var kl = bck_args[1]
            if ml >= 0 and ml < len(ent.nodes) and ent.nodes[ml].kind == STEP_ARG_LIST:
                var ns = ent.nodes[ml].children.copy()
                for k in range(len(ns)):
                    mults.append(ent.get_int(ns[k]))
            if kl >= 0 and kl < len(ent.nodes) and ent.nodes[kl].kind == STEP_ARG_LIST:
                var ns = ent.nodes[kl].children.copy()
                for k in range(len(ns)):
                    knots.append(_step_arg_f64(ent, ns[k]))
        var rat_args = ent.find_sub_args("RATIONAL_B_SPLINE_CURVE")
        if len(rat_args) >= 1:
            var wl = rat_args[0]
            if wl >= 0 and wl < len(ent.nodes) and ent.nodes[wl].kind == STEP_ARG_LIST:
                var ns = ent.nodes[wl].children.copy()
                for k in range(len(ns)):
                    weights.append(_step_arg_f64(ent, ns[k]))
    else:
        var args = ent.find_sub_args("B_SPLINE_CURVE_WITH_KNOTS")
        if len(args) < 8:
            return (False, NurbsCurve3D())
        deg = ent.get_int(args[1])
        var cp_lid = args[2]
        if cp_lid >= 0 and cp_lid < len(ent.nodes) and ent.nodes[cp_lid].kind == STEP_ARG_LIST:
            var kids = ent.nodes[cp_lid].children.copy()
            for k in range(len(kids)):
                pts.append(
                    _step_read_vec3d(
                        entities, id_to_idx, ent.get_ref(kids[k]), uscale, Vec3d(0.0, 0.0, 0.0)
                    )
                )
        var ml = args[6]
        var kl = args[7]
        if ml >= 0 and ml < len(ent.nodes) and ent.nodes[ml].kind == STEP_ARG_LIST:
            var ns = ent.nodes[ml].children.copy()
            for k in range(len(ns)):
                mults.append(ent.get_int(ns[k]))
        if kl >= 0 and kl < len(ent.nodes) and ent.nodes[kl].kind == STEP_ARG_LIST:
            var ns = ent.nodes[kl].children.copy()
            for k in range(len(ns)):
                knots.append(_step_arg_f64(ent, ns[k]))

    var full_k = _step_expand_knots(mults, knots)
    if len(pts) < 2 or len(full_k) != len(pts) + deg + 1:
        return (False, NurbsCurve3D())
    if len(weights) != len(pts):
        weights = List[Float64](length=len(pts), fill=1.0)
    var c3 = NurbsCurve3D.from_points_weights(deg, full_k, pts, weights)
    return (True, c3.normalized_knots())


def _step_parse_nurbs_curve_2d(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ent: StepEntity,
    scale_u: Float64,
    scale_v: Float64,
) -> Tuple[Bool, NurbsCurve2D]:
    var deg: Int
    var pts = List[Vec2d]()
    var weights = List[Float64]()
    var mults = List[Int]()
    var knots = List[Float64]()

    if ent.is_complex:
        var bc_args = ent.find_sub_args("B_SPLINE_CURVE")
        if len(bc_args) < 2:
            return (False, NurbsCurve2D())
        deg = ent.get_int(bc_args[0])
        var cp_lid = bc_args[1]
        if cp_lid >= 0 and cp_lid < len(ent.nodes) and ent.nodes[cp_lid].kind == STEP_ARG_LIST:
            var kids = ent.nodes[cp_lid].children.copy()
            for k in range(len(kids)):
                pts.append(
                    _step_read_vec2d(
                        entities, id_to_idx, ent.get_ref(kids[k]), scale_u, scale_v, Vec2d(0.0, 0.0)
                    )
                )
        var bck_args = ent.find_sub_args("B_SPLINE_CURVE_WITH_KNOTS")
        if len(bck_args) >= 2:
            var ml = bck_args[0]
            var kl = bck_args[1]
            if ml >= 0 and ml < len(ent.nodes) and ent.nodes[ml].kind == STEP_ARG_LIST:
                var ns = ent.nodes[ml].children.copy()
                for k in range(len(ns)):
                    mults.append(ent.get_int(ns[k]))
            if kl >= 0 and kl < len(ent.nodes) and ent.nodes[kl].kind == STEP_ARG_LIST:
                var ns = ent.nodes[kl].children.copy()
                for k in range(len(ns)):
                    knots.append(_step_arg_f64(ent, ns[k]))
        var rat_args = ent.find_sub_args("RATIONAL_B_SPLINE_CURVE")
        if len(rat_args) >= 1:
            var wl = rat_args[0]
            if wl >= 0 and wl < len(ent.nodes) and ent.nodes[wl].kind == STEP_ARG_LIST:
                var ns = ent.nodes[wl].children.copy()
                for k in range(len(ns)):
                    weights.append(_step_arg_f64(ent, ns[k]))
    else:
        var args = ent.find_sub_args("B_SPLINE_CURVE_WITH_KNOTS")
        if len(args) < 8:
            return (False, NurbsCurve2D())
        deg = ent.get_int(args[1])
        var cp_lid = args[2]
        if cp_lid >= 0 and cp_lid < len(ent.nodes) and ent.nodes[cp_lid].kind == STEP_ARG_LIST:
            var kids = ent.nodes[cp_lid].children.copy()
            for k in range(len(kids)):
                pts.append(
                    _step_read_vec2d(
                        entities, id_to_idx, ent.get_ref(kids[k]), scale_u, scale_v, Vec2d(0.0, 0.0)
                    )
                )
        var ml = args[6]
        var kl = args[7]
        if ml >= 0 and ml < len(ent.nodes) and ent.nodes[ml].kind == STEP_ARG_LIST:
            var ns = ent.nodes[ml].children.copy()
            for k in range(len(ns)):
                mults.append(ent.get_int(ns[k]))
        if kl >= 0 and kl < len(ent.nodes) and ent.nodes[kl].kind == STEP_ARG_LIST:
            var ns = ent.nodes[kl].children.copy()
            for k in range(len(ns)):
                knots.append(_step_arg_f64(ent, ns[k]))

    var full_k = _step_expand_knots(mults, knots)
    if len(pts) < 2 or len(full_k) != len(pts) + deg + 1:
        return (False, NurbsCurve2D())
    if len(weights) != len(pts):
        weights = List[Float64](length=len(pts), fill=1.0)
    var c2 = NurbsCurve2D.from_points_weights(deg, full_k, pts, weights)
    return (True, _step_normalize_nurbs_curve_2d(c2))


def _step_project_point_nurbs(surf: NurbsSurface3D, p: Vec3d) -> Vec2d:
    var du = surf.domain_u()
    var dv = surf.domain_v()
    var best_u = 0.5 * (du.u + du.v)
    var best_v = 0.5 * (dv.u + dv.v)
    var best_d2 = 1.0e300
    var n_g = 9
    for iu in range(n_g):
        var u = du.u + (du.v - du.u) * (Float64(iu) / Float64(n_g - 1))
        for iv in range(n_g):
            var v = dv.u + (dv.v - dv.u) * (Float64(iv) / Float64(n_g - 1))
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
        var step_u: Float64
        var step_v: Float64
        if abs(det) > 1.0e-14 and a11 > 0.0 and det > 0.0:
            step_u = -(a22 * g1 - a12 * g2) / det
            step_v = -(-a12 * g1 + a11 * g2) / det
        else:
            var gn = max(ev.E * ev.G - ev.F * ev.F, 1.0e-12)
            step_u = -(ev.G * g1 - ev.F * g2) / gn
            step_v = -(-ev.F * g1 + ev.E * g2) / gn
        var u_next = clamp_f64(u + step_u, du.u, du.v)
        var v_next = clamp_f64(v + step_v, dv.u, dv.v)
        if abs(u_next - u) + abs(v_next - v) <= 1.0e-13:
            u = u_next
            v = v_next
            break
        u = u_next
        v = v_next
    return Vec2d(u, v)


def _step_project_on_face(face: TrimmedFace, p: Vec3d) -> Vec2d:
    if face.use_nurbs:
        return _step_project_point_nurbs(face.nurbs_surf, p)
    return face.analytic_surf.project(p)


def _step_fit_nurbs_2d(pts: List[Vec2d], params: List[Float64]) -> NurbsCurve2D:
    var m = len(pts)
    if m <= 2:
        return NurbsCurve2D.make_line(pts[0], pts[m - 1])
    var p = min(3, m - 1)
    var knots = make_averaged_knots(params, p)
    var mat = List[Float64](length=m * m, fill=0.0)
    var rhs = List[Float64](length=m * 2, fill=0.0)
    for row in range(m):
        var sp = find_span(m - 1, p, params[row], knots)
        var N = basis_funs(sp, params[row], p, knots)
        for r in range(p + 1):
            mat[row * m + (sp - p + r)] = N[r]
        rhs[row * 2 + 0] = pts[row].u
        rhs[row * 2 + 1] = pts[row].v
    var sol = solve_linear_multi_rhs(mat, rhs, m, 2)
    var cpts = List[Vec3d]()
    for i in range(m):
        cpts.append(Vec3d(sol[i * 2 + 0], sol[i * 2 + 1], 1.0))
    return NurbsCurve2D(p, knots, cpts)


def _step_fit_pcurve_on_face(
    face: TrimmedFace,
    curve_3d: NurbsCurve3D,
    u_center: Float64,
    has_u_center: Bool,
    v_center: Float64,
    has_v_center: Bool,
) -> PCurve2D:
    var dom = curve_3d.domain()
    if (
        curve_3d.degree == 1
        and len(curve_3d.ctrl_pts) == 2
        and not face.use_nurbs
        and face.analytic_surf.kind == SURFACE_PLANE
    ):
        var uv0 = face.analytic_surf.project(curve_3d.eval_point(dom.u))
        var uv1 = face.analytic_surf.project(curve_3d.eval_point(dom.v))
        return PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0)

    var is_per_u = (not face.use_nurbs) and (
        face.analytic_surf.kind == SURFACE_CYLINDER
        or face.analytic_surf.kind == SURFACE_SPHERE
        or face.analytic_surf.kind == SURFACE_CONE
        or face.analytic_surf.kind == SURFACE_TORUS
    )
    var is_per_v = (not face.use_nurbs) and (face.analytic_surf.kind == SURFACE_TORUS)

    var is_straight = curve_3d.degree == 1 and len(curve_3d.ctrl_pts) == 2
    var m = 2 if (is_straight and not face.use_nurbs and face.analytic_surf.kind == SURFACE_PLANE) else 25
    if is_straight and (not face.use_nurbs) and (
        face.analytic_surf.kind == SURFACE_CYLINDER or face.analytic_surf.kind == SURFACE_CONE
    ):
        var p0 = curve_3d.eval_point(dom.u)
        var p1 = curve_3d.eval_point(dom.v)
        var uv0 = face.analytic_surf.project(p0)
        var uv1 = face.analytic_surf.project(p1)
        if has_u_center:
            while uv0.u - u_center > GEOM_PI:
                uv0.u -= GEOM_TAU
            while uv0.u - u_center < -GEOM_PI:
                uv0.u += GEOM_TAU
            while uv1.u - uv0.u > GEOM_PI:
                uv1.u -= GEOM_TAU
            while uv1.u - uv0.u < -GEOM_PI:
                uv1.u += GEOM_TAU
        if abs(uv1.u - uv0.u) < 1.0e-5:
            return PCurve2D(NurbsCurve2D.make_line(uv0, uv1), 0.0, 1.0)

    var pts = List[Vec2d](capacity=m)
    var params = List[Float64](capacity=m)
    for i in range(m):
        var frac = Float64(i) / Float64(m - 1)
        var t = dom.u + (dom.v - dom.u) * frac
        var uv = _step_project_on_face(face, curve_3d.eval_point(t))
        if i == 0:
            if is_per_u and has_u_center:
                while uv.u - u_center > GEOM_PI:
                    uv.u -= GEOM_TAU
                while uv.u - u_center < -GEOM_PI:
                    uv.u += GEOM_TAU
            if is_per_v and has_v_center:
                while uv.v - v_center > GEOM_PI:
                    uv.v -= GEOM_TAU
                while uv.v - v_center < -GEOM_PI:
                    uv.v += GEOM_TAU
        else:
            if is_per_u:
                while uv.u - pts[i - 1].u > GEOM_PI:
                    uv.u -= GEOM_TAU
                while uv.u - pts[i - 1].u < -GEOM_PI:
                    uv.u += GEOM_TAU
            if is_per_v:
                while uv.v - pts[i - 1].v > GEOM_PI:
                    uv.v -= GEOM_TAU
                while uv.v - pts[i - 1].v < -GEOM_PI:
                    uv.v += GEOM_TAU
        pts.append(uv)
        params.append(frac)

    if is_per_u and has_u_center:
        var mid_u = pts[m // 2].u
        var shift = 0.0
        if mid_u - u_center > GEOM_PI:
            shift = -GEOM_TAU
        elif mid_u - u_center < -GEOM_PI:
            shift = GEOM_TAU
        if shift != 0.0:
            for i in range(m):
                pts[i] = Vec2d(pts[i].u + shift, pts[i].v)
    if is_per_v and has_v_center:
        var mid_v = pts[m // 2].v
        var shift_v = 0.0
        if mid_v - v_center > GEOM_PI:
            shift_v = -GEOM_TAU
        elif mid_v - v_center < -GEOM_PI:
            shift_v = GEOM_TAU
        if shift_v != 0.0:
            for i in range(m):
                pts[i] = Vec2d(pts[i].u, pts[i].v + shift_v)

    # Seam-safe unwrapping for u-closed NURBS surfaces (e.g. revolved / extruded closed curves)
    if face.use_nurbs and m >= 3:
        var du_n = face.nurbs_surf.domain_u()
        var dv_n = face.nurbs_surf.domain_v()
        var u_span_n = du_n.v - du_n.u
        var v_mid_n = 0.5 * (dv_n.u + dv_n.v)
        if u_span_n > 1.0e-9 and vec3d_dist(
            face.nurbs_surf.eval_point(du_n.u, v_mid_n),
            face.nurbs_surf.eval_point(du_n.v, v_mid_n),
        ) <= 1.0e-5:
            var mid_idx = m // 2
            if has_u_center and (
                abs(pts[mid_idx].u - du_n.u) <= 1.0e-4 * u_span_n
                or abs(pts[mid_idx].u - du_n.v) <= 1.0e-4 * u_span_n
            ):
                var snap_u = du_n.u if abs(u_center - du_n.u) <= abs(u_center - du_n.v) else du_n.v
                pts[mid_idx] = Vec2d(snap_u, pts[mid_idx].v)
            var idx_dn = mid_idx - 1
            while idx_dn >= 0:
                var du_step = pts[idx_dn].u - pts[idx_dn + 1].u
                if du_step > 0.5 * u_span_n:
                    pts[idx_dn] = Vec2d(clamp_f64(pts[idx_dn].u - u_span_n, du_n.u, du_n.v), pts[idx_dn].v)
                elif du_step < -0.5 * u_span_n:
                    pts[idx_dn] = Vec2d(clamp_f64(pts[idx_dn].u + u_span_n, du_n.u, du_n.v), pts[idx_dn].v)
                idx_dn -= 1
            for idx_up in range(mid_idx + 1, m):
                var du_step = pts[idx_up].u - pts[idx_up - 1].u
                if du_step > 0.5 * u_span_n:
                    pts[idx_up] = Vec2d(clamp_f64(pts[idx_up].u - u_span_n, du_n.u, du_n.v), pts[idx_up].v)
                elif du_step < -0.5 * u_span_n:
                    pts[idx_up] = Vec2d(clamp_f64(pts[idx_up].u + u_span_n, du_n.u, du_n.v), pts[idx_up].v)

    return PCurve2D(_step_fit_nurbs_2d(pts, params), 0.0, 1.0)


def _step_try_parse_pcurve(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    pcurve_ref: Int,
    face: TrimmedFace,
    curve_3d: NurbsCurve3D,
    uscale: Float64,
    angle_scale: Float64,
    u_center: Float64,
    has_u_center: Bool,
    allow_periodic_shift: Bool = True,
) -> Tuple[Bool, PCurve2D]:
    """Parse explicit STEP `PCURVE` -> `DEFINITIONAL_REPRESENTATION` into a verified `PCurve2D`."""
    var pc_opt = id_to_idx.get(pcurve_ref)
    if not pc_opt:
        return (False, PCurve2D())
    ref pcent = entities[pc_opt.value()]
    var pargs = pcent.find_sub_args("PCURVE")
    var dr_ref = -1
    if len(pargs) >= 3:
        dr_ref = pcent.get_ref(pargs[2])
    elif len(pargs) >= 2:
        dr_ref = pcent.get_ref(pargs[1])
    var dr_opt = id_to_idx.get(dr_ref)
    if not dr_opt:
        return (False, PCurve2D())
    ref drent = entities[dr_opt.value()]
    var dr_args = drent.find_sub_args("DEFINITIONAL_REPRESENTATION")
    if len(dr_args) < 2:
        return (False, PCurve2D())
    var ilid = dr_args[1]
    if ilid < 0 or ilid >= len(drent.nodes) or drent.nodes[ilid].kind != STEP_ARG_LIST:
        return (False, PCurve2D())
    var kids = drent.nodes[ilid].children.copy()
    if len(kids) == 0:
        return (False, PCurve2D())
    var c2_ref = drent.get_ref(kids[0])
    var c2_opt = id_to_idx.get(c2_ref)
    if not c2_opt:
        return (False, PCurve2D())
    ref c2ent = entities[c2_opt.value()]

    var scale_u = 1.0
    var scale_v = 1.0
    if not face.use_nurbs:
        var sk = face.analytic_surf.kind
        if sk == SURFACE_PLANE:
            scale_u = uscale
            scale_v = uscale
        elif sk == SURFACE_CYLINDER or sk == SURFACE_CONE:
            scale_u = angle_scale
            scale_v = uscale
        else:
            scale_u = angle_scale
            scale_v = angle_scale

    var dom = curve_3d.domain()
    var p3_start = curve_3d.eval_point(dom.u)
    var p3_end = curve_3d.eval_point(dom.v)
    var p3_mid = curve_3d.eval_point(0.5 * (dom.u + dom.v))
    var cand_c2 = NurbsCurve2D()
    var parsed = False

    if c2ent.has_sub_type("LINE"):
        var largs = c2ent.find_sub_args("LINE")
        if len(largs) >= 3:
            var q0 = _step_read_vec2d(
                entities, id_to_idx, c2ent.get_ref(largs[1]), scale_u, scale_v, Vec2d(0.0, 0.0)
            )
            var v_opt = id_to_idx.get(c2ent.get_ref(largs[2]))
            if v_opt:
                ref vent = entities[v_opt.value()]
                var vargs = vent.find_sub_args("VECTOR")
                if len(vargs) >= 3:
                    var d2 = _step_read_vec2d(
                        entities, id_to_idx, vent.get_ref(vargs[1]), 1.0, 1.0, Vec2d(1.0, 0.0)
                    ).normalized()
                    var mag = _step_arg_f64(vent, vargs[2])
                    var dv = Vec2d(d2.u * mag * scale_u, d2.v * mag * scale_v)
                    var q1 = q0 + dv
                    var e_dir = vec3d_dist(face.eval_point(q0.u, q0.v), p3_start) + vec3d_dist(
                        face.eval_point(q1.u, q1.v), p3_end
                    )
                    var e_rev = vec3d_dist(face.eval_point(q1.u, q1.v), p3_start) + vec3d_dist(
                        face.eval_point(q0.u, q0.v), p3_end
                    )
                    if e_dir <= 1.0e-3:
                        cand_c2 = NurbsCurve2D.make_line(q0, q1)
                        parsed = True
                    elif e_rev <= 1.0e-3:
                        cand_c2 = NurbsCurve2D.make_line(q1, q0)
                        parsed = True
                    else:
                        # Trim infinite 2D STEP LINE to the 3D edge endpoints projected along d2
                        var uv_s = _step_project_on_face(face, p3_start)
                        var uv_e = _step_project_on_face(face, p3_end)
                        var s0 = (uv_s - q0).dot(d2)
                        var s1 = (uv_e - q0).dot(d2)
                        var qa = q0 + d2 * s0
                        var qb = q0 + d2 * s1
                        if (
                            vec3d_dist(face.eval_point(qa.u, qa.v), p3_start) <= 1.0e-3
                            and vec3d_dist(face.eval_point(qb.u, qb.v), p3_end) <= 1.0e-3
                        ):
                            cand_c2 = NurbsCurve2D.make_line(qa, qb)
                            parsed = True
    elif c2ent.has_sub_type("B_SPLINE_CURVE") or c2ent.has_sub_type("B_SPLINE_CURVE_WITH_KNOTS"):
        var nr = _step_parse_nurbs_curve_2d(entities, id_to_idx, c2ent, scale_u, scale_v)
        if nr[0]:
            cand_c2 = nr[1].copy()
            parsed = True

    if not parsed:
        return (False, PCurve2D())

    # Periodic shift for analytic periodic surfaces if needed
    var is_per_u = (not face.use_nurbs) and (
        face.analytic_surf.kind == SURFACE_CYLINDER
        or face.analytic_surf.kind == SURFACE_SPHERE
        or face.analytic_surf.kind == SURFACE_CONE
        or face.analytic_surf.kind == SURFACE_TORUS
    )
    if allow_periodic_shift and is_per_u and has_u_center:
        var uv_m = cand_c2.eval_point(0.5)
        var shift = 0.0
        if uv_m.u - u_center > GEOM_PI:
            shift = -GEOM_TAU
        elif uv_m.u - u_center < -GEOM_PI:
            shift = GEOM_TAU
        if shift != 0.0:
            for ci in range(len(cand_c2.ctrl_pts)):
                var cp = cand_c2.ctrl_pts[ci]
                cand_c2.ctrl_pts[ci] = Vec3d(cp.x + shift * cp.z, cp.y, cp.z)

    var uv0 = cand_c2.eval_point(0.0)
    var uv1 = cand_c2.eval_point(1.0)
    var uvm = cand_c2.eval_point(0.5)
    var d_fwd = vec3d_dist(face.eval_point(uv0.u, uv0.v), p3_start) + vec3d_dist(
        face.eval_point(uv1.u, uv1.v), p3_end
    )
    var d_rev = vec3d_dist(face.eval_point(uv1.u, uv1.v), p3_start) + vec3d_dist(
        face.eval_point(uv0.u, uv0.v), p3_end
    )
    if d_rev < d_fwd and d_rev <= 1.0e-3:
        cand_c2 = _step_reverse_nurbs_curve_2d(cand_c2)
        uvm = cand_c2.eval_point(0.5)
        d_fwd = d_rev
    var d_mid = vec3d_dist(face.eval_point(uvm.u, uvm.v), p3_mid)
    if d_fwd <= 1.0e-3 and d_mid <= 2.0e-3:
        return (True, PCurve2D(cand_c2, 0.0, 1.0))
    return (False, PCurve2D())


def _step_reverse_uv_loop(loop: UVLoop) -> UVLoop:
    var rev = UVLoop(loop.is_outer)
    var n = len(loop.coedges)
    for k in range(n):
        var ce = loop.coedges[n - 1 - k].copy()
        ce.same_sense = not ce.same_sense
        rev.add_coedge(ce)
    return rev^


def _step_read_vertex_point(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    vp_ref: Int,
    uscale: Float64,
) -> Vec3d:
    var vp_opt = id_to_idx.get(vp_ref)
    if not vp_opt:
        return Vec3d(0.0, 0.0, 0.0)
    ref vpent = entities[vp_opt.value()]
    var vargs = vpent.find_sub_args("VERTEX_POINT")
    if len(vargs) >= 2:
        return _step_read_vec3d(entities, id_to_idx, vpent.get_ref(vargs[1]), uscale, Vec3d(0.0, 0.0, 0.0))
    return Vec3d(0.0, 0.0, 0.0)


def _step_unwrap_geom_curve_ref(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    geom_ref: Int,
) -> Tuple[Int, List[Int]]:
    """If `geom_ref` is `SURFACE_CURVE` or `SEAM_CURVE`, return `(curve_3d_ref, pcurve_refs)`."""
    var pcurve_refs = List[Int]()
    var g_opt = id_to_idx.get(geom_ref)
    if not g_opt:
        return (geom_ref, pcurve_refs^)
    ref gent = entities[g_opt.value()]
    if gent.has_sub_type("SEAM_CURVE") or gent.has_sub_type("SURFACE_CURVE"):
        var sc_args = gent.find_sub_args("SEAM_CURVE" if gent.has_sub_type("SEAM_CURVE") else "SURFACE_CURVE")
        if len(sc_args) == 0:
            sc_args = gent.find_sub_args("SURFACE_CURVE")
        var c3_ref = geom_ref
        var alid = -1
        if len(sc_args) >= 4:
            c3_ref = gent.get_ref(sc_args[1])
            alid = sc_args[2]
        elif len(sc_args) >= 3:
            c3_ref = gent.get_ref(sc_args[0])
            alid = sc_args[1]
        if alid >= 0 and alid < len(gent.nodes) and gent.nodes[alid].kind == STEP_ARG_LIST:
            var kids = gent.nodes[alid].children.copy()
            for ki in range(len(kids)):
                var pref = gent.get_ref(kids[ki])
                if pref >= 0:
                    pcurve_refs.append(pref)
        return (c3_ref, pcurve_refs^)
    return (geom_ref, pcurve_refs^)


def _step_build_edge_curve_3d(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    c3_ref: Int,
    p_start: Vec3d,
    p_end: Vec3d,
    edge_same_sense: Bool,
    uscale: Float64,
) -> NurbsCurve3D:
    var c_opt = id_to_idx.get(c3_ref)
    if not c_opt:
        return NurbsCurve3D.make_line(p_start, p_end)
    ref cent = entities[c_opt.value()]

    if cent.has_sub_type("CIRCLE"):
        var cargs = cent.find_sub_args("CIRCLE")
        if len(cargs) >= 3:
            var fr = _step_frame_from_axis2(entities, id_to_idx, cent.get_ref(cargs[1]), uscale)
            var rad = _step_arg_f64(cent, cargs[2]) * uscale
            var d0 = fr.to_local_point(p_start)
            var d1 = fr.to_local_point(p_end)
            var a0 = wrap_angle_tau(atan2(d0.y, d0.x))
            var a1 = wrap_angle_tau(atan2(d1.y, d1.x))
            if vec3d_dist(p_start, p_end) <= 1.0e-7:
                if edge_same_sense:
                    return NurbsCurve3D.make_circle_arc(fr, rad, a0, a0 + GEOM_TAU)
                var fr_cw = Frame3d(fr.origin, fr.x_dir, vec3d_neg(fr.y_dir), vec3d_neg(fr.z_dir))
                return NurbsCurve3D.make_circle_arc(fr_cw, rad, -a0, -a0 + GEOM_TAU)
            if edge_same_sense:
                var sw = wrap_angle_tau(a1 - a0)
                if sw <= 1.0e-9:
                    sw = GEOM_TAU
                return NurbsCurve3D.make_circle_arc(fr, rad, a0, a0 + sw)
            var sw_cw = wrap_angle_tau(a0 - a1)
            if sw_cw <= 1.0e-9:
                sw_cw = GEOM_TAU
            var fr_cw = Frame3d(fr.origin, fr.x_dir, vec3d_neg(fr.y_dir), vec3d_neg(fr.z_dir))
            var a0_cw = wrap_angle_tau(-a0)
            return NurbsCurve3D.make_circle_arc(fr_cw, rad, a0_cw, a0_cw + sw_cw)

    if cent.has_sub_type("ELLIPSE"):
        var eargs = cent.find_sub_args("ELLIPSE")
        if len(eargs) >= 4:
            var fr = _step_frame_from_axis2(entities, id_to_idx, cent.get_ref(eargs[1]), uscale)
            var a_rad = _step_arg_f64(cent, eargs[2]) * uscale
            var b_rad = _step_arg_f64(cent, eargs[3]) * uscale
            var d0 = fr.to_local_point(p_start)
            var d1 = fr.to_local_point(p_end)
            var a0 = wrap_angle_tau(atan2(d0.y / max(b_rad, 1.0e-12), d0.x / max(a_rad, 1.0e-12)))
            var a1 = wrap_angle_tau(atan2(d1.y / max(b_rad, 1.0e-12), d1.x / max(a_rad, 1.0e-12)))
            if edge_same_sense:
                var sw = wrap_angle_tau(a1 - a0)
                if sw <= 1.0e-9:
                    sw = GEOM_TAU
                return NurbsCurve3D.make_ellipse_arc(fr, a_rad, b_rad, a0, a0 + sw)
            var sw_cw = wrap_angle_tau(a0 - a1)
            if sw_cw <= 1.0e-9:
                sw_cw = GEOM_TAU
            var fr_cw = Frame3d(fr.origin, fr.x_dir, vec3d_neg(fr.y_dir), vec3d_neg(fr.z_dir))
            var a0_cw = wrap_angle_tau(-a0)
            return NurbsCurve3D.make_ellipse_arc(fr_cw, a_rad, b_rad, a0_cw, a0_cw + sw_cw)

    if cent.has_sub_type("B_SPLINE_CURVE") or cent.has_sub_type("B_SPLINE_CURVE_WITH_KNOTS"):
        var nr = _step_parse_nurbs_curve_3d(entities, id_to_idx, cent, uscale)
        if nr[0]:
            var c3 = nr[1].copy()
            var d_fwd = vec3d_dist(c3.eval_point(0.0), p_start) + vec3d_dist(c3.eval_point(1.0), p_end)
            var d_rev = vec3d_dist(c3.eval_point(1.0), p_start) + vec3d_dist(c3.eval_point(0.0), p_end)
            if (not edge_same_sense and d_rev <= d_fwd + 1.0e-5) or d_rev < d_fwd:
                return _step_reverse_nurbs_curve_3d(c3)
            return c3^

    return NurbsCurve3D.make_line(p_start, p_end)


def _step_read_vector(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    vec_ref: Int,
    uscale: Float64,
) -> Tuple[Bool, Vec3d, Float64]:
    """Resolve STEP `VECTOR(name, dir_ref, magnitude)` -> `(ok, unit_dir, scaled_mag)`."""
    var v_opt = id_to_idx.get(vec_ref)
    if not v_opt:
        return (False, Vec3d(0.0, 0.0, 1.0), 1.0 * uscale)
    ref vent = entities[v_opt.value()]
    var vargs = vent.find_sub_args("VECTOR")
    var dref: Int
    var mag_nd: Int
    if len(vargs) >= 3:
        dref = vent.get_ref(vargs[1])
        mag_nd = vargs[2]
    elif len(vargs) >= 2:
        dref = vent.get_ref(vargs[0])
        mag_nd = vargs[1]
    else:
        return (False, Vec3d(0.0, 0.0, 1.0), 1.0 * uscale)
    var vdir = _norm_f64(_step_read_vec3d(entities, id_to_idx, dref, 1.0, Vec3d(0.0, 0.0, 1.0)))
    var mag = _step_arg_f64(vent, mag_nd) * uscale
    if mag < 0.0:
        vdir = vec3d_neg(vdir)
        mag = -mag
    return (True, vdir, mag)


def _step_read_line(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    lent: StepEntity,
    uscale: Float64,
) -> Tuple[Bool, Vec3d, Vec3d, Float64]:
    """Resolve STEP `LINE(name, pnt_ref, vec_ref)` -> `(ok, origin, unit_dir, scaled_mag)`."""
    var largs = lent.find_sub_args("LINE")
    var p_ref: Int
    var v_ref: Int
    if len(largs) >= 3:
        p_ref = lent.get_ref(largs[1])
        v_ref = lent.get_ref(largs[2])
    elif len(largs) >= 2:
        p_ref = lent.get_ref(largs[0])
        v_ref = lent.get_ref(largs[1])
    else:
        return (False, Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0)
    var p0 = _step_read_vec3d(entities, id_to_idx, p_ref, uscale, Vec3d(0.0, 0.0, 0.0))
    var vr = _step_read_vector(entities, id_to_idx, v_ref, uscale)
    if not vr[0]:
        return (False, p0, Vec3d(0.0, 0.0, 1.0), 1.0)
    return (True, p0, vr[1], vr[2])


def _step_build_nurbs_revolve(
    profile: NurbsCurve3D,
    ax_orig: Vec3d,
    ax_dir: Vec3d,
) -> NurbsSurface3D:
    """Piegl & Tiller Algorithm A8.1: exact rational degree-(2, deg) NURBS surface of revolution."""
    var ax = _norm_f64(ax_dir)
    var num_v = len(profile.ctrl_pts)
    var deg_v = profile.degree
    if num_v < 2:
        return NurbsSurface3D()

    var knots_u = List[Float64](capacity=12)
    knots_u.append(0.0)
    knots_u.append(0.0)
    knots_u.append(0.0)
    knots_u.append(0.5 * GEOM_PI)
    knots_u.append(0.5 * GEOM_PI)
    knots_u.append(GEOM_PI)
    knots_u.append(GEOM_PI)
    knots_u.append(1.5 * GEOM_PI)
    knots_u.append(1.5 * GEOM_PI)
    knots_u.append(GEOM_TAU)
    knots_u.append(GEOM_TAU)
    knots_u.append(GEOM_TAU)

    var w1 = sqrt(0.5)
    var wu = Array[Float64, 9](fill=1.0)
    wu[1] = w1
    wu[3] = w1
    wu[5] = w1
    wu[7] = w1

    var cx = Array[Float64, 9](fill=0.0)
    var cy = Array[Float64, 9](fill=0.0)
    cx[0] = 1.0;  cy[0] = 0.0
    cx[1] = 1.0;  cy[1] = 1.0
    cx[2] = 0.0;  cy[2] = 1.0
    cx[3] = -1.0; cy[3] = 1.0
    cx[4] = -1.0; cy[4] = 0.0
    cx[5] = -1.0; cy[5] = -1.0
    cx[6] = 0.0;  cy[6] = -1.0
    cx[7] = 1.0;  cy[7] = -1.0
    cx[8] = 1.0;  cy[8] = 0.0

    var o_pts = List[Vec3d](capacity=num_v)
    var ex_dirs = List[Vec3d](capacity=num_v)
    var ey_dirs = List[Vec3d](capacity=num_v)
    var radii = List[Float64](capacity=num_v)
    var p_weights = List[Float64](capacity=num_v)

    for j in range(num_v):
        var pj = profile.ctrl_pts[j].to_vec3d()
        var wj = profile.ctrl_pts[j].w
        var zj = (pj - ax_orig).dot(ax)
        var oj = ax_orig + ax * zj
        var rv = pj - oj
        var rj = rv.length()
        o_pts.append(oj)
        radii.append(rj)
        p_weights.append(wj)
        if rj > 1.0e-12:
            var ex = rv * (1.0 / rj)
            ex_dirs.append(ex)
            ey_dirs.append(ax.cross(ex))
        else:
            ex_dirs.append(Vec3d(0.0, 0.0, 0.0))
            ey_dirs.append(Vec3d(0.0, 0.0, 0.0))

    var cpts = List[Vec4d](capacity=9 * num_v)
    for i in range(9):
        var wui = wu[i]
        var cxi = cx[i]
        var cyi = cy[i]
        for j in range(num_v):
            var q = o_pts[j] + (ex_dirs[j] * cxi + ey_dirs[j] * cyi) * radii[j]
            cpts.append(Vec4d.from_point_weight(q, wui * p_weights[j]))

    return NurbsSurface3D(2, deg_v, knots_u, profile.knots, 9, num_v, cpts)


def _step_build_nurbs_extrude(
    profile: NurbsCurve3D,
    vdir: Vec3d,
    vmag: Float64,
    face_pts: List[Vec3d],
) -> NurbsSurface3D:
    """Build exact rational degree-(deg, 1) NURBS linear extrusion surface covering `face_pts`."""
    var num_u = len(profile.ctrl_pts)
    if num_u < 2:
        return NurbsSurface3D()
    var dom = profile.domain()
    var c_min_z = 1.0e300
    var c_max_z = -1.0e300
    for k in range(17):
        var t = dom.u + (dom.v - dom.u) * (Float64(k) / 16.0)
        var pz = profile.eval_point(t).dot(vdir)
        c_min_z = min(c_min_z, pz)
        c_max_z = max(c_max_z, pz)

    var s_lo = 0.0
    var s_hi = vmag if vmag > 1.0e-12 else 1.0
    if len(face_pts) > 0:
        var p_min_z = face_pts[0].dot(vdir)
        var p_max_z = p_min_z
        for k in range(1, len(face_pts)):
            var pz = face_pts[k].dot(vdir)
            p_min_z = min(p_min_z, pz)
            p_max_z = max(p_max_z, pz)
        var need_lo = p_min_z - c_max_z
        var need_hi = p_max_z - c_min_z
        if need_lo < s_lo - 1.0e-6:
            s_lo = need_lo
        if need_hi > s_hi + 1.0e-6:
            s_hi = need_hi
    if s_hi <= s_lo + 1.0e-9:
        s_hi = s_lo + max(vmag, 1.0)

    var knots_v = List[Float64](capacity=4)
    knots_v.append(0.0)
    knots_v.append(0.0)
    knots_v.append(1.0)
    knots_v.append(1.0)

    var cpts = List[Vec4d](capacity=num_u * 2)
    for i in range(num_u):
        var pi = profile.ctrl_pts[i].to_vec3d()
        var wi = profile.ctrl_pts[i].w
        cpts.append(Vec4d.from_point_weight(pi + vdir * s_lo, wi))
        cpts.append(Vec4d.from_point_weight(pi + vdir * s_hi, wi))

    return NurbsSurface3D(profile.degree, 1, profile.knots, knots_v, num_u, 2, cpts)


def _step_parse_surface_3d(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    surf_ref: Int,
    uscale: Float64,
    angle_scale: Float64,
    face_pts: List[Vec3d],
    depth: Int = 0,
) -> Tuple[Bool, Bool, AnalyticSurf3D, NurbsSurface3D, Bool, Bool]:
    """Recursively parse STEP analytic, NURBS, revolved, linearly extruded, and offset surfaces.

    Returns `(ok, use_nurbs, analytic_surf, nurbs_surf, is_complex_nurbs, flip_sense)`.
    """
    var def_plane = AnalyticSurf3D.make_plane(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    if depth > 8:
        return (False, False, def_plane, NurbsSurface3D(), False, False)
    var s_opt = id_to_idx.get(surf_ref)
    if not s_opt:
        return (False, False, def_plane, NurbsSurface3D(), False, False)
    ref sent = entities[s_opt.value()]

    if sent.has_sub_type("PLANE"):
        var pargs = sent.find_sub_args("PLANE")
        if len(pargs) >= 2:
            var ax_ref = sent.get_ref(pargs[1])
            return (
                True,
                False,
                AnalyticSurf3D.make_plane_frame(_step_frame_from_axis2(entities, id_to_idx, ax_ref, uscale)),
                NurbsSurface3D(),
                False,
                False,
            )
    elif sent.has_sub_type("CYLINDRICAL_SURFACE"):
        var cargs = sent.find_sub_args("CYLINDRICAL_SURFACE")
        if len(cargs) >= 3:
            var fr = _step_frame_from_axis2(entities, id_to_idx, sent.get_ref(cargs[1]), uscale)
            var rad = _step_arg_f64(sent, cargs[2]) * uscale
            return (True, False, AnalyticSurf3D(SURFACE_CYLINDER, fr, rad, 0.0, 0.0), NurbsSurface3D(), False, False)
    elif sent.has_sub_type("CONICAL_SURFACE"):
        var cargs = sent.find_sub_args("CONICAL_SURFACE")
        if len(cargs) >= 4:
            var fr = _step_frame_from_axis2(entities, id_to_idx, sent.get_ref(cargs[1]), uscale)
            var rad = _step_arg_f64(sent, cargs[2]) * uscale
            var semi = _step_arg_f64(sent, cargs[3]) * angle_scale
            return (True, False, AnalyticSurf3D(SURFACE_CONE, fr, rad, 0.0, semi), NurbsSurface3D(), False, False)
    elif sent.has_sub_type("SPHERICAL_SURFACE"):
        var sargs = sent.find_sub_args("SPHERICAL_SURFACE")
        if len(sargs) >= 3:
            var fr = _step_frame_from_axis2(entities, id_to_idx, sent.get_ref(sargs[1]), uscale)
            var rad = _step_arg_f64(sent, sargs[2]) * uscale
            return (True, False, AnalyticSurf3D(SURFACE_SPHERE, fr, rad, 0.0, 0.0), NurbsSurface3D(), False, False)
    elif sent.has_sub_type("TOROIDAL_SURFACE"):
        var targs = sent.find_sub_args("TOROIDAL_SURFACE")
        if len(targs) >= 4:
            var fr = _step_frame_from_axis2(entities, id_to_idx, sent.get_ref(targs[1]), uscale)
            var rmaj = _step_arg_f64(sent, targs[2]) * uscale
            var rmin = _step_arg_f64(sent, targs[3]) * uscale
            return (True, False, AnalyticSurf3D(SURFACE_TORUS, fr, rmaj, rmin, 0.0), NurbsSurface3D(), False, False)
    elif sent.has_sub_type("B_SPLINE_SURFACE") or sent.has_sub_type("B_SPLINE_SURFACE_WITH_KNOTS"):
        var nr = _step_parse_nurbs_surface(entities, id_to_idx, sent, uscale)
        if nr[0]:
            var is_cx = sent.is_complex or sent.has_sub_type("RATIONAL_B_SPLINE_SURFACE")
            return (True, True, def_plane, nr[1].copy(), is_cx, False)

    elif sent.has_sub_type("SURFACE_OF_REVOLUTION"):
        var rargs = sent.find_sub_args("SURFACE_OF_REVOLUTION")
        var curve_ref = -1
        var ax1_ref = -1
        if len(rargs) >= 3:
            curve_ref = sent.get_ref(rargs[1])
            ax1_ref = sent.get_ref(rargs[2])
        elif len(rargs) >= 2:
            curve_ref = sent.get_ref(rargs[0])
            ax1_ref = sent.get_ref(rargs[1])
        var ax1 = _step_read_axis1(entities, id_to_idx, ax1_ref, uscale)
        var ax_orig = ax1[0]
        var ax_dir = ax1[1]
        var c_opt = id_to_idx.get(curve_ref)
        if not c_opt:
            return (False, False, def_plane, NurbsSurface3D(), False, False)
        ref cent = entities[c_opt.value()]

        if cent.has_sub_type("LINE"):
            var lr = _step_read_line(entities, id_to_idx, cent, uscale)
            if not lr[0]:
                return (False, False, def_plane, NurbsSurface3D(), False, False)
            var p0 = lr[1]
            var ldir = lr[2]
            var lmag = lr[3]
            var dot_a = ldir.dot(ax_dir)
            var ldir_perp = ldir - ax_dir * dot_a
            var sin_a_abs = ldir_perp.length()
            var z0 = (p0 - ax_orig).dot(ax_dir)
            var p0_ax = ax_orig + ax_dir * z0
            var r0_vec = p0 - p0_ax
            var r0 = r0_vec.length()

            if sin_a_abs <= 1.0e-7:
                # Swept line parallel to revolution axis -> exact CYLINDER
                if r0 > 1.0e-9:
                    var fr = Frame3d.from_origin_xz(p0_ax, vec3d_normalize(r0_vec), ax_dir)
                    var cyl = AnalyticSurf3D(SURFACE_CYLINDER, fr, r0, 0.0, 0.0)
                    var flip = dot_a < 0.0
                    return (True, False, cyl, NurbsSurface3D(), False, flip)
            elif abs(dot_a) <= 1.0e-7:
                # Swept line perpendicular to revolution axis -> exact PLANE
                var p_rep = p0 if r0 > 1.0e-9 else (p0 + ldir)
                var r_rep = p_rep - (ax_orig + ax_dir * (p_rep - ax_orig).dot(ax_dir))
                var n_rev = (ax_dir.cross(r_rep)).cross(ldir)
                var n_pl = vec3d_normalize(n_rev) if n_rev.length() > 1.0e-12 else ax_dir
                return (True, False, AnalyticSurf3D.make_plane(p0_ax, n_pl), NurbsSurface3D(), False, False)
            else:
                # Sloped line: check coplanarity with axis -> exact CONE, else rational NURBS hyperboloid
                var skew_n = vec3d_normalize(ax_dir.cross(ldir))
                var dist_skew = abs((p0 - ax_orig).dot(skew_n))
                if dist_skew <= 1.0e-5:
                    var e_rad = vec3d_normalize(ldir_perp)
                    var r0_signed = r0_vec.dot(e_rad)
                    var t_apex = -r0_signed / sin_a_abs
                    var p_apex = p0 + ldir * t_apex
                    var p_ref = p0 if r0 > 1.0e-9 else (p0 + ldir)
                    var z_from_apex = (p_ref - p_apex).dot(ax_dir)
                    var cone_z = ax_dir if z_from_apex >= 0.0 else vec3d_neg(ax_dir)
                    var p_ref_ax = p_apex + cone_z * (p_ref - p_apex).dot(cone_z)
                    var r_ref_vec = p_ref - p_ref_ax
                    var rho_ref = r_ref_vec.length()
                    var z_local = abs((p_ref - p_apex).dot(cone_z))
                    var half_ang = atan2(rho_ref, max(z_local, 1.0e-12))
                    var er = vec3d_normalize(r_ref_vec)
                    var cone_fr = Frame3d.from_origin_xz(p_apex, er, cone_z)
                    var cone = AnalyticSurf3D(SURFACE_CONE, cone_fr, 0.0, 0.0, half_ang)
                    var n_an = er * cos(half_ang) - cone_z * sin(half_ang)
                    var n_rev = (ax_dir.cross(er)).cross(ldir)
                    var flip = n_rev.dot(n_an) < 0.0
                    return (True, False, cone, NurbsSurface3D(), False, flip)
                # Skew line revolved -> rational NURBS surface of revolution
                var line_c = NurbsCurve3D.make_line(p0, p0 + ldir * max(lmag, 1.0e-3))
                var rev_n = _step_build_nurbs_revolve(line_c, ax_orig, ax_dir)
                return (True, True, def_plane, rev_n^, False, False)

        elif cent.has_sub_type("CIRCLE"):
            var cargs = cent.find_sub_args("CIRCLE")
            var c_ax_ref = -1
            var crad = 0.0
            if len(cargs) >= 3:
                c_ax_ref = cent.get_ref(cargs[1])
                crad = _step_arg_f64(cent, cargs[2]) * uscale
            elif len(cargs) >= 2:
                c_ax_ref = cent.get_ref(cargs[0])
                crad = _step_arg_f64(cent, cargs[1]) * uscale
            if crad > 1.0e-12:
                var cfr = _step_frame_from_axis2(entities, id_to_idx, c_ax_ref, uscale)
                var coplanar = (
                    abs(cfr.z_dir.dot(ax_dir)) <= 1.0e-6
                    and abs((cfr.origin - ax_orig).dot(cfr.z_dir)) <= 1.0e-5
                )
                var z_c = (cfr.origin - ax_orig).dot(ax_dir)
                var t_center = ax_orig + ax_dir * z_c
                var r_vec = cfr.origin - t_center
                var r_maj = r_vec.length()
                if coplanar and r_maj > crad + 1.0e-6:
                    var x_dir = vec3d_normalize(r_vec)
                    var tfr = Frame3d.from_origin_xz(t_center, x_dir, ax_dir)
                    var tor = AnalyticSurf3D(SURFACE_TORUS, tfr, r_maj, crad, 0.0)
                    var t_c = cfr.z_dir.cross(x_dir)
                    var t_u = ax_dir.cross(x_dir)
                    var flip = t_u.cross(t_c).dot(x_dir) < 0.0
                    return (True, False, tor, NurbsSurface3D(), False, flip)
                if coplanar and r_maj <= 1.0e-6:
                    var sph = AnalyticSurf3D(
                        SURFACE_SPHERE, Frame3d.from_origin_z(t_center, ax_dir), crad, 0.0, 0.0
                    )
                    return (True, False, sph, NurbsSurface3D(), False, False)
                var circ_c = NurbsCurve3D.make_circle_arc(cfr, crad, 0.0, GEOM_TAU)
                var rev_n = _step_build_nurbs_revolve(circ_c, ax_orig, ax_dir)
                return (True, True, def_plane, rev_n^, False, False)

        elif cent.has_sub_type("ELLIPSE"):
            var eargs = cent.find_sub_args("ELLIPSE")
            if len(eargs) >= 4:
                var efr = _step_frame_from_axis2(entities, id_to_idx, cent.get_ref(eargs[1]), uscale)
                var a_rad = _step_arg_f64(cent, eargs[2]) * uscale
                var b_rad = _step_arg_f64(cent, eargs[3]) * uscale
                var ell_c = NurbsCurve3D.make_ellipse_arc(efr, a_rad, b_rad, 0.0, GEOM_TAU)
                var rev_n = _step_build_nurbs_revolve(ell_c, ax_orig, ax_dir)
                return (True, True, def_plane, rev_n^, False, False)

        elif cent.has_sub_type("B_SPLINE_CURVE") or cent.has_sub_type("B_SPLINE_CURVE_WITH_KNOTS"):
            var nr = _step_parse_nurbs_curve_3d(entities, id_to_idx, cent, uscale)
            if nr[0]:
                var rev_n = _step_build_nurbs_revolve(nr[1], ax_orig, ax_dir)
                return (True, True, def_plane, rev_n^, False, False)

    elif sent.has_sub_type("SURFACE_OF_LINEAR_EXTRUSION"):
        var xargs = sent.find_sub_args("SURFACE_OF_LINEAR_EXTRUSION")
        var curve_ref = -1
        var vec_ref = -1
        if len(xargs) >= 3:
            curve_ref = sent.get_ref(xargs[1])
            vec_ref = sent.get_ref(xargs[2])
        elif len(xargs) >= 2:
            curve_ref = sent.get_ref(xargs[0])
            vec_ref = sent.get_ref(xargs[1])
        var vr = _step_read_vector(entities, id_to_idx, vec_ref, uscale)
        if not vr[0]:
            return (False, False, def_plane, NurbsSurface3D(), False, False)
        var vdir = vr[1]
        var vmag = vr[2]
        var c_opt = id_to_idx.get(curve_ref)
        if not c_opt:
            return (False, False, def_plane, NurbsSurface3D(), False, False)
        ref cent = entities[c_opt.value()]

        if cent.has_sub_type("LINE"):
            var lr = _step_read_line(entities, id_to_idx, cent, uscale)
            if lr[0]:
                var n_pl = lr[2].cross(vdir)
                if n_pl.length() > 1.0e-12:
                    var fr = Frame3d.from_origin_xz(lr[1], lr[2], vec3d_normalize(n_pl))
                    return (True, False, AnalyticSurf3D.make_plane_frame(fr), NurbsSurface3D(), False, False)

        elif cent.has_sub_type("CIRCLE"):
            var cargs = cent.find_sub_args("CIRCLE")
            var c_ax_ref = -1
            var crad = 0.0
            if len(cargs) >= 3:
                c_ax_ref = cent.get_ref(cargs[1])
                crad = _step_arg_f64(cent, cargs[2]) * uscale
            elif len(cargs) >= 2:
                c_ax_ref = cent.get_ref(cargs[0])
                crad = _step_arg_f64(cent, cargs[1]) * uscale
            if crad > 1.0e-12:
                var cfr = _step_frame_from_axis2(entities, id_to_idx, c_ax_ref, uscale)
                var dot_cv = cfr.z_dir.dot(vdir)
                if abs(dot_cv) >= 1.0 - 1.0e-6:
                    var cyl_fr = Frame3d.from_origin_xz(cfr.origin, cfr.x_dir, vdir)
                    var cyl = AnalyticSurf3D(SURFACE_CYLINDER, cyl_fr, crad, 0.0, 0.0)
                    var flip = dot_cv < 0.0
                    return (True, False, cyl, NurbsSurface3D(), False, flip)
                var circ_c = NurbsCurve3D.make_circle_arc(cfr, crad, 0.0, GEOM_TAU)
                var ext_n = _step_build_nurbs_extrude(circ_c, vdir, vmag, face_pts)
                return (True, True, def_plane, ext_n^, False, False)

        elif cent.has_sub_type("ELLIPSE"):
            var eargs = cent.find_sub_args("ELLIPSE")
            if len(eargs) >= 4:
                var efr = _step_frame_from_axis2(entities, id_to_idx, cent.get_ref(eargs[1]), uscale)
                var a_rad = _step_arg_f64(cent, eargs[2]) * uscale
                var b_rad = _step_arg_f64(cent, eargs[3]) * uscale
                var ell_c = NurbsCurve3D.make_ellipse_arc(efr, a_rad, b_rad, 0.0, GEOM_TAU)
                var ext_n = _step_build_nurbs_extrude(ell_c, vdir, vmag, face_pts)
                return (True, True, def_plane, ext_n^, False, False)

        elif cent.has_sub_type("B_SPLINE_CURVE") or cent.has_sub_type("B_SPLINE_CURVE_WITH_KNOTS"):
            var nr = _step_parse_nurbs_curve_3d(entities, id_to_idx, cent, uscale)
            if nr[0]:
                var ext_n = _step_build_nurbs_extrude(nr[1], vdir, vmag, face_pts)
                return (True, True, def_plane, ext_n^, False, False)

    elif sent.has_sub_type("OFFSET_SURFACE"):
        var oargs = sent.find_sub_args("OFFSET_SURFACE")
        var basis_ref = -1
        var off_dist = 0.0
        if len(oargs) >= 3:
            if sent.nodes[oargs[0]].kind == STEP_ARG_REF:
                basis_ref = sent.get_ref(oargs[0])
                off_dist = _step_arg_f64(sent, oargs[1]) * uscale
            else:
                basis_ref = sent.get_ref(oargs[1])
                off_dist = _step_arg_f64(sent, oargs[2]) * uscale
        elif len(oargs) >= 2:
            basis_ref = sent.get_ref(oargs[0])
            off_dist = _step_arg_f64(sent, oargs[1]) * uscale
        if basis_ref >= 0:
            var base = _step_parse_surface_3d(
                entities, id_to_idx, basis_ref, uscale, angle_scale, face_pts, depth + 1
            )
            if base[0]:
                var basis_flip = base[5]
                var eff_dist = -off_dist if basis_flip else off_dist
                if not base[1]:
                    var off_an = offset_analytic_surface_3d(base[2], eff_dist)
                    return (True, False, off_an[0], NurbsSurface3D(), base[4], basis_flip)
                var off_nb = offset_nurbs_surface(base[3], eff_dist)
                return (True, True, def_plane, off_nb^, base[4], basis_flip)

    return (False, False, def_plane, NurbsSurface3D(), False, False)


def _step_build_solid_from_shell(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    shell_ref: Int,
    uscale: Float64,
    angle_scale: Float64,
    mut pcurves_used: Int,
    mut complex_nurbs_used: Int,
    auto_orient_outward: Bool = True,
) -> TrimmedBRepSolid:
    """Construct a live watertight `TrimmedBRepSolid` from a STEP `CLOSED_SHELL` or `OPEN_SHELL`."""
    var solid = TrimmedBRepSolid()
    var sh_opt = id_to_idx.get(shell_ref)
    if not sh_opt:
        return solid^
    ref shent = entities[sh_opt.value()]
    var is_closed_shell = True
    var sh_args = shent.find_sub_args("CLOSED_SHELL")
    if len(sh_args) < 2:
        sh_args = shent.find_sub_args("OPEN_SHELL")
        is_closed_shell = False
    if len(sh_args) < 2:
        return solid^
    var flid = sh_args[1]
    if flid < 0 or flid >= len(shent.nodes) or shent.nodes[flid].kind != STEP_ARG_LIST:
        return solid^
    var face_ref_nodes = shent.nodes[flid].children.copy()
    var face_refs = List[Int]()
    for fi in range(len(face_ref_nodes)):
        var fr = shent.get_ref(face_ref_nodes[fi])
        if fr >= 0:
            face_refs.append(fr)

    # Index standalone PCURVEs by basis_surface_ref for matching when EDGE_CURVE doesn't wrap SURFACE_CURVE
    var surf_to_pcurves = Dict[Int, List[Int]]()
    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("PCURVE"):
            var pa = ent.find_sub_args("PCURVE")
            var bs_ref = -1
            if len(pa) >= 3:
                bs_ref = ent.get_ref(pa[1])
            elif len(pa) >= 2:
                bs_ref = ent.get_ref(pa[0])
            if bs_ref >= 0:
                var prev = surf_to_pcurves.get(bs_ref)
                if prev:
                    var lst = prev.value().copy()
                    lst.append(ent.id)
                    surf_to_pcurves[bs_ref] = lst^
                else:
                    var lst = List[Int]()
                    lst.append(ent.id)
                    surf_to_pcurves[bs_ref] = lst^

    # Pre-scan all EDGE_CURVEs referenced by this shell; split closed full-circle edges into 2 canonical half-circles
    var ec_to_eid = Dict[Int, Int]()
    var ec_pcurve_refs = Dict[Int, List[Int]]()
    var closed_circle_splits = Dict[Int, _StepClosedCircleSplit]()

    for fi in range(len(face_refs)):
        var f_opt = id_to_idx.get(face_refs[fi])
        if not f_opt:
            continue
        ref fent = entities[f_opt.value()]
        var fargs = fent.find_sub_args("ADVANCED_FACE")
        if len(fargs) < 4:
            continue
        var blid = fargs[1]
        if blid < 0 or blid >= len(fent.nodes) or fent.nodes[blid].kind != STEP_ARG_LIST:
            continue
        var b_nodes = fent.nodes[blid].children.copy()
        for bi in range(len(b_nodes)):
            var bref = fent.get_ref(b_nodes[bi])
            var b_opt = id_to_idx.get(bref)
            if not b_opt:
                continue
            ref bent = entities[b_opt.value()]
            var bargs = bent.find_sub_args("FACE_OUTER_BOUND")
            if len(bargs) == 0:
                bargs = bent.find_sub_args("FACE_BOUND")
            if len(bargs) < 2:
                continue
            var lref = bent.get_ref(bargs[1])
            var l_opt = id_to_idx.get(lref)
            if not l_opt:
                continue
            ref lent = entities[l_opt.value()]
            var largs = lent.find_sub_args("EDGE_LOOP")
            if len(largs) < 2:
                continue
            var olid = largs[1]
            if olid < 0 or olid >= len(lent.nodes) or lent.nodes[olid].kind != STEP_ARG_LIST:
                continue
            var oe_nodes = lent.nodes[olid].children.copy()
            for oi in range(len(oe_nodes)):
                var oeref = lent.get_ref(oe_nodes[oi])
                var oe_opt = id_to_idx.get(oeref)
                if not oe_opt:
                    continue
                ref oeent = entities[oe_opt.value()]
                var oeargs = oeent.find_sub_args("ORIENTED_EDGE")
                if len(oeargs) < 5:
                    continue
                var ecref = oeent.get_ref(oeargs[3])
                if ec_to_eid.get(ecref) or closed_circle_splits.get(ecref):
                    continue
                var ec_opt = id_to_idx.get(ecref)
                if not ec_opt:
                    continue
                ref ecent = entities[ec_opt.value()]
                var ecargs = ecent.find_sub_args("EDGE_CURVE")
                if len(ecargs) < 5:
                    continue
                var p0 = _step_read_vertex_point(entities, id_to_idx, ecent.get_ref(ecargs[1]), uscale)
                var p1 = _step_read_vertex_point(entities, id_to_idx, ecent.get_ref(ecargs[2]), uscale)
                var geom_ref = ecent.get_ref(ecargs[3])
                var ec_sense = ecent.get_bool(ecargs[4])
                var unwr = _step_unwrap_geom_curve_ref(entities, id_to_idx, geom_ref)
                var c3_ref = unwr[0]
                ec_pcurve_refs[ecref] = unwr[1].copy()

                # Check if closed full circle (`v_start == v_end` & CIRCLE)
                var is_closed_circ = False
                var c_opt = id_to_idx.get(c3_ref)
                if c_opt and vec3d_dist(p0, p1) <= 1.0e-7:
                    ref cent = entities[c_opt.value()]
                    if cent.has_sub_type("CIRCLE"):
                        var cargs = cent.find_sub_args("CIRCLE")
                        if len(cargs) >= 3:
                            var fr = _step_frame_from_axis2(entities, id_to_idx, cent.get_ref(cargs[1]), uscale)
                            var rad = _step_arg_f64(cent, cargs[2]) * uscale
                            var cv0 = solid.add_vertex(fr.to_world_point(Vec3d(rad, 0.0, 0.0)))
                            var cv1 = solid.add_vertex(fr.to_world_point(Vec3d(-rad, 0.0, 0.0)))
                            var arc0 = NurbsCurve3D.make_circle_arc(fr, rad, 0.0, GEOM_PI)
                            var arc1 = NurbsCurve3D.make_circle_arc(fr, rad, GEOM_PI, GEOM_TAU)
                            var eid0 = solid.add_edge(cv0, cv1, arc0, False)
                            var eid1 = solid.add_edge(cv1, cv0, arc1, False)
                            closed_circle_splits[ecref] = _StepClosedCircleSplit(
                                eid0, eid1, cv0, cv1, fr, rad, ec_sense
                            )
                            is_closed_circ = True

                if not is_closed_circ:
                    var v0 = solid.add_vertex(p0)
                    var v1 = solid.add_vertex(p1)
                    var is_deg = v0 == v1 and vec3d_dist(p0, p1) <= 1.0e-9
                    var c3 = _step_build_edge_curve_3d(
                        entities, id_to_idx, c3_ref, solid.vertices[v0], solid.vertices[v1], ec_sense, uscale
                    )
                    var eid = solid.add_edge(v0, v1, c3, is_deg)
                    ec_to_eid[ecref] = eid

    # Build each ADVANCED_FACE -> TrimmedFace (or 2 half-faces for full-revolution closed-circle cylinder/cone)
    for fi in range(len(face_refs)):
        var f_opt = id_to_idx.get(face_refs[fi])
        if not f_opt:
            continue
        ref fent = entities[f_opt.value()]
        var fargs = fent.find_sub_args("ADVANCED_FACE")
        if len(fargs) < 4:
            continue
        var fname = fent.get_str(fargs[0])
        var blid = fargs[1]
        var surf_ref = fent.get_ref(fargs[2])
        var face_sense = fent.get_bool(fargs[3])

        # Parse face bounds first so exotic surfaces (e.g. SURFACE_OF_LINEAR_EXTRUSION) know exact trim span
        if blid < 0 or blid >= len(fent.nodes) or fent.nodes[blid].kind != STEP_ARG_LIST:
            continue
        var b_nodes = fent.nodes[blid].children.copy()

        var face_pts = List[Vec3d]()
        for bi in range(len(b_nodes)):
            var b_opt = id_to_idx.get(fent.get_ref(b_nodes[bi]))
            if not b_opt:
                continue
            ref bent = entities[b_opt.value()]
            var bargs = bent.find_sub_args("FACE_OUTER_BOUND")
            if len(bargs) == 0:
                bargs = bent.find_sub_args("FACE_BOUND")
            if len(bargs) < 2:
                continue
            var l_opt = id_to_idx.get(bent.get_ref(bargs[1]))
            if not l_opt:
                continue
            ref lent = entities[l_opt.value()]
            var largs = lent.find_sub_args("EDGE_LOOP")
            if len(largs) < 2:
                continue
            var olid = largs[1]
            if olid < 0 or olid >= len(lent.nodes) or lent.nodes[olid].kind != STEP_ARG_LIST:
                continue
            var oe_nodes = lent.nodes[olid].children.copy()
            for oi in range(len(oe_nodes)):
                var oe_opt = id_to_idx.get(lent.get_ref(oe_nodes[oi]))
                if not oe_opt:
                    continue
                ref oeent = entities[oe_opt.value()]
                var oeargs = oeent.find_sub_args("ORIENTED_EDGE")
                if len(oeargs) < 5:
                    continue
                var ecref = oeent.get_ref(oeargs[3])
                var sp_opt = closed_circle_splits.get(ecref)
                if sp_opt:
                    var sp = sp_opt.value()
                    face_pts.append(solid.vertices[sp.v0])
                    face_pts.append(solid.vertices[sp.v1])
                else:
                    var eid_opt = ec_to_eid.get(ecref)
                    if eid_opt:
                        var ce3 = solid.edges[eid_opt.value()].curve_3d.copy()
                        var dm = ce3.domain()
                        face_pts.append(ce3.eval_point(dm.u))
                        face_pts.append(ce3.eval_point(0.5 * (dm.u + dm.v)))
                        face_pts.append(ce3.eval_point(dm.v))

        var sres = _step_parse_surface_3d(
            entities, id_to_idx, surf_ref, uscale, angle_scale, face_pts, 0
        )
        if not sres[0]:
            continue
        var use_nurbs = sres[1]
        var analytic_surf = sres[2]
        var nurbs_surf = sres[3].copy()
        if sres[4]:
            complex_nurbs_used += 1
        if sres[5]:
            face_sense = not face_sense

        # Check Case B: single full-revolution CYLINDRICAL_SURFACE or CONICAL_SURFACE with 2 closed-circle bounds
        if (
            not use_nurbs
            and (analytic_surf.kind == SURFACE_CYLINDER or analytic_surf.kind == SURFACE_CONE)
            and len(b_nodes) == 2
        ):
            var c_ec0 = -1
            var c_ec1 = -1
            var valid_case_b = True
            for bi in range(2):
                var bref = fent.get_ref(b_nodes[bi])
                var b_opt = id_to_idx.get(bref)
                if not b_opt:
                    valid_case_b = False
                    break
                ref bent = entities[b_opt.value()]
                var bargs = bent.find_sub_args("FACE_OUTER_BOUND")
                if len(bargs) == 0:
                    bargs = bent.find_sub_args("FACE_BOUND")
                if len(bargs) < 2:
                    valid_case_b = False
                    break
                var l_opt = id_to_idx.get(bent.get_ref(bargs[1]))
                if not l_opt:
                    valid_case_b = False
                    break
                ref lent = entities[l_opt.value()]
                var largs = lent.find_sub_args("EDGE_LOOP")
                if len(largs) < 2:
                    valid_case_b = False
                    break
                var olid = largs[1]
                if olid < 0 or olid >= len(lent.nodes) or lent.nodes[olid].kind != STEP_ARG_LIST:
                    valid_case_b = False
                    break
                var oe_nodes = lent.nodes[olid].children.copy()
                if len(oe_nodes) != 1:
                    valid_case_b = False
                    break
                var oe_opt = id_to_idx.get(lent.get_ref(oe_nodes[0]))
                if not oe_opt:
                    valid_case_b = False
                    break
                ref oeent = entities[oe_opt.value()]
                var oeargs = oeent.find_sub_args("ORIENTED_EDGE")
                if len(oeargs) < 5:
                    valid_case_b = False
                    break
                var ecref = oeent.get_ref(oeargs[3])
                if not closed_circle_splits.get(ecref):
                    valid_case_b = False
                    break
                if bi == 0:
                    c_ec0 = ecref
                else:
                    c_ec1 = ecref

            if valid_case_b and c_ec0 >= 0 and c_ec1 >= 0:
                var sp0 = closed_circle_splits.get(c_ec0).value()
                var sp1 = closed_circle_splits.get(c_ec1).value()
                var v_z0 = analytic_surf.project(solid.vertices[sp0.v0]).v
                var v_z1 = analytic_surf.project(solid.vertices[sp1.v0]).v
                var bot = sp0 if v_z0 <= v_z1 else sp1
                var top = sp1 if v_z0 <= v_z1 else sp0
                var v_lo = min(v_z0, v_z1)
                var v_hi = max(v_z0, v_z1)

                # Match vertices aligned at u=0 and u=pi on analytic_surf
                var b_v0 = bot.v0
                var b_v1 = bot.v1
                var t_v0 = top.v0
                var t_v1 = top.v1
                if vec3d_dist(
                    solid.vertices[b_v0],
                    solid.vertices[t_v1] - analytic_surf.frame.z_dir * (v_hi - v_lo),
                ) < vec3d_dist(
                    solid.vertices[b_v0],
                    solid.vertices[t_v0] - analytic_surf.frame.z_dir * (v_hi - v_lo),
                ):
                    t_v0 = top.v1
                    t_v1 = top.v0

                var es0_c = NurbsCurve3D.make_line(solid.vertices[b_v0], solid.vertices[t_v0])
                var es1_c = NurbsCurve3D.make_line(solid.vertices[b_v1], solid.vertices[t_v1])
                var es0 = solid.add_edge(b_v0, t_v0, es0_c, False)
                var es1 = solid.add_edge(b_v1, t_v1, es1_c, False)

                var eb0_c = solid.edges[bot.eid0].curve_3d.copy()
                var eb1_c = solid.edges[bot.eid1].curve_3d.copy()
                var et0_c = solid.edges[top.eid0].curve_3d.copy()
                var et1_c = solid.edges[top.eid1].curve_3d.copy()

                # Align cylinder/cone frame X with b_v0 so u in [0, pi] and [pi, 2*pi] match exact seam vertices
                var d_b0 = analytic_surf.frame.to_local_point(solid.vertices[b_v0])
                var x_aligned = vec3d_normalize(
                    analytic_surf.frame.x_dir * d_b0.x + analytic_surf.frame.y_dir * d_b0.y
                )
                var aligned_fr = Frame3d.from_origin_xz(
                    analytic_surf.frame.origin, x_aligned, analytic_surf.frame.z_dir
                )
                var aligned_surf = AnalyticSurf3D(
                    analytic_surf.kind, aligned_fr, analytic_surf.radius, 0.0, analytic_surf.half_angle
                )

                # Pick which bottom & top half-circle edges lie on u in [0, pi] (y_local > 0) vs [pi, 2*pi]
                var eb0_mid = eb0_c.eval_point(0.5 * (eb0_c.domain().u + eb0_c.domain().v))
                var bot_e0_is_h0 = (eb0_mid - aligned_fr.origin).dot(aligned_fr.y_dir) >= 0.0
                var b_h0_eid = bot.eid0 if bot_e0_is_h0 else bot.eid1
                var b_h1_eid = bot.eid1 if bot_e0_is_h0 else bot.eid0
                var b_h0_c = eb0_c.copy() if bot_e0_is_h0 else eb1_c.copy()
                var b_h1_c = eb1_c.copy() if bot_e0_is_h0 else eb0_c.copy()
                var b_h0_fwd = solid.edges[b_h0_eid].v0 == b_v0
                var b_h1_fwd = solid.edges[b_h1_eid].v0 == b_v1

                var et0_mid = et0_c.eval_point(0.5 * (et0_c.domain().u + et0_c.domain().v))
                var top_e0_is_h0 = (et0_mid - aligned_fr.origin).dot(aligned_fr.y_dir) >= 0.0
                var t_h0_eid = top.eid0 if top_e0_is_h0 else top.eid1
                var t_h1_eid = top.eid1 if top_e0_is_h0 else top.eid0
                var t_h0_c = et0_c.copy() if top_e0_is_h0 else et1_c.copy()
                var t_h1_c = et1_c.copy() if top_e0_is_h0 else et0_c.copy()
                var t_h0_rev = solid.edges[t_h0_eid].v0 == t_v1
                var t_h1_rev = solid.edges[t_h1_eid].v0 == t_v0

                var f_h0 = TrimmedFace(aligned_surf, face_sense)
                var l_h0 = UVLoop(True)
                l_h0.add_coedge(
                    CoEdge(
                        b_h0_eid,
                        b_h0_c,
                        _step_fit_pcurve_on_face(f_h0, b_h0_c, 0.5 * GEOM_PI, True, 0.0, False),
                        b_h0_fwd,
                    )
                )
                l_h0.add_coedge(
                    CoEdge(
                        es1,
                        es1_c,
                        PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, v_lo), Vec2d(GEOM_PI, v_hi)), 0.0, 1.0),
                        True,
                    )
                )
                l_h0.add_coedge(
                    CoEdge(
                        t_h0_eid,
                        t_h0_c,
                        _step_fit_pcurve_on_face(f_h0, t_h0_c, 0.5 * GEOM_PI, True, 0.0, False),
                        t_h0_rev,
                    )
                )
                l_h0.add_coedge(
                    CoEdge(
                        es0,
                        es0_c,
                        PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, v_lo), Vec2d(0.0, v_hi)), 0.0, 1.0),
                        False,
                    )
                )
                if l_h0.signed_area(16) < 0.0:
                    l_h0 = _step_reverse_uv_loop(l_h0)
                f_h0.set_outer_loop(l_h0)

                var f_h1 = TrimmedFace(aligned_surf, face_sense)
                var l_h1 = UVLoop(True)
                l_h1.add_coedge(
                    CoEdge(
                        b_h1_eid,
                        b_h1_c,
                        _step_fit_pcurve_on_face(f_h1, b_h1_c, 1.5 * GEOM_PI, True, 0.0, False),
                        b_h1_fwd,
                    )
                )
                l_h1.add_coedge(
                    CoEdge(
                        es0,
                        es0_c,
                        PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_TAU, v_lo), Vec2d(GEOM_TAU, v_hi)), 0.0, 1.0),
                        True,
                    )
                )
                l_h1.add_coedge(
                    CoEdge(
                        t_h1_eid,
                        t_h1_c,
                        _step_fit_pcurve_on_face(f_h1, t_h1_c, 1.5 * GEOM_PI, True, 0.0, False),
                        t_h1_rev,
                    )
                )
                l_h1.add_coedge(
                    CoEdge(
                        es1,
                        es1_c,
                        PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_PI, v_lo), Vec2d(GEOM_PI, v_hi)), 0.0, 1.0),
                        False,
                    )
                )
                if l_h1.signed_area(16) < 0.0:
                    l_h1 = _step_reverse_uv_loop(l_h1)
                f_h1.set_outer_loop(l_h1)

                solid.faces.append(f_h0^)
                solid.face_tags.append(Int32(len(solid.faces) - 1))
                solid.face_origins.append((fname if fname.byte_length() > 0 else "step_cyl") + ":0")
                solid.faces.append(f_h1^)
                solid.face_tags.append(Int32(len(solid.faces) - 1))
                solid.face_origins.append((fname if fname.byte_length() > 0 else "step_cyl") + ":1")
                continue

        # Standard face construction (Case A: planar, half-cyl/cone/sphere/torus, NURBS, circular caps)
        var face = TrimmedFace(nurbs_surf, face_sense) if use_nurbs else TrimmedFace(analytic_surf, face_sense)

        # Estimate periodic u/v center from edge midpoints on this face
        var is_per_u = (not use_nurbs) and (
            analytic_surf.kind == SURFACE_CYLINDER
            or analytic_surf.kind == SURFACE_SPHERE
            or analytic_surf.kind == SURFACE_CONE
            or analytic_surf.kind == SURFACE_TORUS
        )
        var is_per_v = (not use_nurbs) and (analytic_surf.kind == SURFACE_TORUS)
        var is_nurbs_closed_u = False
        var nurbs_u0 = 0.0
        var nurbs_u_span = 1.0
        if use_nurbs:
            var du_c = nurbs_surf.domain_u()
            var dv_c = nurbs_surf.domain_v()
            nurbs_u0 = du_c.u
            nurbs_u_span = du_c.v - du_c.u
            var v_mc = 0.5 * (dv_c.u + dv_c.v)
            if nurbs_u_span > 1.0e-9 and vec3d_dist(
                nurbs_surf.eval_point(du_c.u, v_mc),
                nurbs_surf.eval_point(du_c.v, v_mc),
            ) <= 1.0e-5:
                is_nurbs_closed_u = True
        var sum_cu = 0.0
        var sum_su = 0.0
        var sum_cv = 0.0
        var sum_sv = 0.0
        var n_per_samp = 0
        if is_per_u or is_nurbs_closed_u:
            for bi in range(len(b_nodes)):
                var b_opt = id_to_idx.get(fent.get_ref(b_nodes[bi]))
                if not b_opt:
                    continue
                ref bent = entities[b_opt.value()]
                var bargs = bent.find_sub_args("FACE_OUTER_BOUND")
                if len(bargs) == 0:
                    bargs = bent.find_sub_args("FACE_BOUND")
                if len(bargs) < 2:
                    continue
                var l_opt = id_to_idx.get(bent.get_ref(bargs[1]))
                if not l_opt:
                    continue
                ref lent = entities[l_opt.value()]
                var largs = lent.find_sub_args("EDGE_LOOP")
                if len(largs) < 2:
                    continue
                var olid = largs[1]
                if olid < 0 or olid >= len(lent.nodes) or lent.nodes[olid].kind != STEP_ARG_LIST:
                    continue
                var oe_nodes = lent.nodes[olid].children.copy()
                for oi in range(len(oe_nodes)):
                    var oe_opt = id_to_idx.get(lent.get_ref(oe_nodes[oi]))
                    if not oe_opt:
                        continue
                    ref oeent = entities[oe_opt.value()]
                    var oeargs = oeent.find_sub_args("ORIENTED_EDGE")
                    if len(oeargs) < 5:
                        continue
                    var ecref = oeent.get_ref(oeargs[3])
                    var eid_opt = ec_to_eid.get(ecref)
                    if not eid_opt:
                        continue
                    var ce3 = solid.edges[eid_opt.value()].curve_3d.copy()
                    var dm = ce3.domain()
                    var uv_m = _step_project_on_face(face, ce3.eval_point(0.5 * (dm.u + dm.v)))
                    if is_nurbs_closed_u:
                        var u_rel = (uv_m.u - nurbs_u0) / nurbs_u_span
                        if u_rel > 1.0e-4 and u_rel < 1.0 - 1.0e-4:
                            var th = u_rel * GEOM_TAU
                            sum_cu += cos(th)
                            sum_su += sin(th)
                            n_per_samp += 1
                    else:
                        sum_cu += cos(uv_m.u)
                        sum_su += sin(uv_m.u)
                        if is_per_v:
                            sum_cv += cos(uv_m.v)
                            sum_sv += sin(uv_m.v)
                        n_per_samp += 1
        var u_center = 0.0
        if n_per_samp > 0:
            if is_nurbs_closed_u:
                u_center = nurbs_u0 + wrap_angle_tau(atan2(sum_su, sum_cu)) * (nurbs_u_span / GEOM_TAU)
            else:
                u_center = wrap_angle_tau(atan2(sum_su, sum_cu))
        var v_center = wrap_angle_tau(atan2(sum_sv, sum_cv)) if (n_per_samp > 0 and is_per_v) else 0.0
        var has_u_center_fit = (is_per_u or is_nurbs_closed_u) and (n_per_samp > 0)

        var standalone_pcs = surf_to_pcurves.get(surf_ref)
        var cand_loops = List[UVLoop]()
        var cand_is_outer = List[Bool]()
        var cand_bbox_area = List[Float64]()

        for bi in range(len(b_nodes)):
            var bref = fent.get_ref(b_nodes[bi])
            var b_opt = id_to_idx.get(bref)
            if not b_opt:
                continue
            ref bent = entities[b_opt.value()]
            var is_outer = bent.has_sub_type("FACE_OUTER_BOUND")
            var bargs = bent.find_sub_args("FACE_OUTER_BOUND" if is_outer else "FACE_BOUND")
            if len(bargs) < 3:
                continue
            var lref = bent.get_ref(bargs[1])
            var bound_orient = bent.get_bool(bargs[2])
            var l_opt = id_to_idx.get(lref)
            if not l_opt:
                continue
            ref lent = entities[l_opt.value()]
            var largs = lent.find_sub_args("EDGE_LOOP")
            if len(largs) < 2:
                continue
            var olid = largs[1]
            if olid < 0 or olid >= len(lent.nodes) or lent.nodes[olid].kind != STEP_ARG_LIST:
                continue
            var oe_nodes = lent.nodes[olid].children.copy()

            var uv_loop = UVLoop(is_outer)
            var used_seam_refs = List[Int]()
            var n_oe = len(oe_nodes)
            for oi in range(n_oe):
                var idx_oe = oi if bound_orient else (n_oe - 1 - oi)
                var oe_opt = id_to_idx.get(lent.get_ref(oe_nodes[idx_oe]))
                if not oe_opt:
                    continue
                ref oeent = entities[oe_opt.value()]
                var oeargs = oeent.find_sub_args("ORIENTED_EDGE")
                if len(oeargs) < 5:
                    continue
                var ecref = oeent.get_ref(oeargs[3])
                var oe_sense = oeent.get_bool(oeargs[4])
                var eff_sense = oe_sense if bound_orient else (not oe_sense)

                # Handle split closed circle on planar cap / face
                var sp_opt = closed_circle_splits.get(ecref)
                if sp_opt:
                    var sp = sp_opt.value()
                    var dir_pos = eff_sense if sp.same_sense else (not eff_sense)
                    var c0 = solid.edges[sp.eid0].curve_3d.copy()
                    var c1 = solid.edges[sp.eid1].curve_3d.copy()
                    var pc0 = _step_fit_pcurve_on_face(face, c0, u_center, is_per_u, v_center, is_per_v)
                    var pc1 = _step_fit_pcurve_on_face(face, c1, u_center, is_per_u, v_center, is_per_v)
                    if dir_pos:
                        uv_loop.add_coedge(CoEdge(sp.eid0, c0, pc0, True))
                        uv_loop.add_coedge(CoEdge(sp.eid1, c1, pc1, True))
                    else:
                        uv_loop.add_coedge(CoEdge(sp.eid1, c1, pc1, False))
                        uv_loop.add_coedge(CoEdge(sp.eid0, c0, pc0, False))
                    continue

                var eid_opt = ec_to_eid.get(ecref)
                if not eid_opt:
                    continue
                var eid = eid_opt.value()
                var c3 = solid.edges[eid].curve_3d.copy()

                # Try explicit STEP PCURVE first (handling SEAM_CURVE double-PCURVE selection on periodic surfaces)
                var got_pc = False
                var pc = PCurve2D()
                var ec_pcs_opt = ec_pcurve_refs.get(ecref)
                if ec_pcs_opt:
                    var ec_pcs = ec_pcs_opt.value().copy()
                    var surf_match_refs = List[Int]()
                    for pi in range(len(ec_pcs)):
                        var pref = ec_pcs[pi]
                        var p_idx_opt = id_to_idx.get(pref)
                        if not p_idx_opt:
                            continue
                        ref pcent = entities[p_idx_opt.value()]
                        var pa = pcent.find_sub_args("PCURVE")
                        var bs_ref = -1
                        if len(pa) >= 3:
                            bs_ref = pcent.get_ref(pa[1])
                        elif len(pa) >= 2:
                            bs_ref = pcent.get_ref(pa[0])
                        if bs_ref == surf_ref:
                            surf_match_refs.append(pref)

                    if len(surf_match_refs) == 1:
                        var parsed_pc = _step_try_parse_pcurve(
                            entities,
                            id_to_idx,
                            surf_match_refs[0],
                            face,
                            c3,
                            uscale,
                            angle_scale,
                            u_center,
                            is_per_u,
                            True,
                        )
                        if parsed_pc[0]:
                            pc = parsed_pc[1].copy()
                            got_pc = True
                            pcurves_used += 1
                    elif len(surf_match_refs) >= 2:
                        # Periodic SEAM_CURVE with two PCURVEs on the same basis surface (e.g. u=0 & u=2*pi):
                        # Parse all candidates without collapsing their periodic domain, then pick the one
                        # matching this oriented edge's loop continuity / seam orientation.
                        var cand_pcs = List[PCurve2D]()
                        var cand_refs = List[Int]()
                        for pi in range(len(surf_match_refs)):
                            var pref = surf_match_refs[pi]
                            var parsed_pc = _step_try_parse_pcurve(
                                entities,
                                id_to_idx,
                                pref,
                                face,
                                c3,
                                uscale,
                                angle_scale,
                                u_center,
                                is_per_u,
                                False,
                            )
                            if parsed_pc[0]:
                                cand_pcs.append(parsed_pc[1].copy())
                                cand_refs.append(pref)

                        if len(cand_pcs) > 0:
                            var best_k = -1
                            var best_score = 1.0e300
                            var has_prev = len(uv_loop.coedges) > 0
                            var prev_end = Vec2d(0.0, 0.0)
                            if has_prev:
                                ref pce = uv_loop.coedges[len(uv_loop.coedges) - 1]
                                prev_end = pce.pcurve.eval(pce.t1 if pce.same_sense else pce.t0)

                            # Count how many times this seam edge appears in this loop
                            var seam_occ_in_loop = 0
                            for o2 in range(n_oe):
                                var oe2_opt = id_to_idx.get(lent.get_ref(oe_nodes[o2]))
                                if oe2_opt:
                                    var o2args = entities[oe2_opt.value()].find_sub_args("ORIENTED_EDGE")
                                    if len(o2args) >= 5 and entities[oe2_opt.value()].get_ref(o2args[3]) == ecref:
                                        seam_occ_in_loop += 1

                            for ck in range(len(cand_pcs)):
                                var cref = cand_refs[ck]
                                var already_used = False
                                for uk in range(len(used_seam_refs)):
                                    if used_seam_refs[uk] == cref:
                                        already_used = True
                                        break
                                var used_pen = 1.0e6 if already_used else 0.0
                                var c_start = cand_pcs[ck].eval(
                                    cand_pcs[ck].t0 if eff_sense else cand_pcs[ck].t1
                                )
                                var c_end = cand_pcs[ck].eval(
                                    cand_pcs[ck].t1 if eff_sense else cand_pcs[ck].t0
                                )
                                var c_mid = cand_pcs[ck].eval(0.5 * (cand_pcs[ck].t0 + cand_pcs[ck].t1))
                                var score = used_pen
                                if has_prev:
                                    var d_u = c_start.u - prev_end.u
                                    var d_v = c_start.v - prev_end.v
                                    score += sqrt(d_u * d_u + d_v * d_v)
                                elif seam_occ_in_loop >= 2:
                                    # Full periodic face starting on a seam: CCW outer loop has +v at u_hi, -v at u_lo
                                    var du_t = c_end.u - c_start.u
                                    var dv_t = c_end.v - c_start.v
                                    if abs(dv_t) >= abs(du_t):
                                        score += -c_mid.u if dv_t >= 0.0 else c_mid.u
                                    else:
                                        score += c_mid.v if du_t >= 0.0 else -c_mid.v
                                else:
                                    var d_u = c_mid.u - u_center
                                    var d_v = (c_mid.v - v_center) if is_per_v else 0.0
                                    score += sqrt(d_u * d_u + d_v * d_v)
                                if score < best_score:
                                    best_score = score
                                    best_k = ck

                            if best_k >= 0:
                                pc = cand_pcs[best_k].copy()
                                used_seam_refs.append(cand_refs[best_k])
                                got_pc = True
                                pcurves_used += 1

                if not got_pc and standalone_pcs:
                    var spcs = standalone_pcs.value().copy()
                    for pi in range(len(spcs)):
                        var parsed_pc = _step_try_parse_pcurve(
                            entities, id_to_idx, spcs[pi], face, c3, uscale, angle_scale, u_center, is_per_u, True
                        )
                        if parsed_pc[0]:
                            pc = parsed_pc[1].copy()
                            got_pc = True
                            pcurves_used += 1
                            break

                if not got_pc:
                    pc = _step_fit_pcurve_on_face(face, c3, u_center, has_u_center_fit, v_center, is_per_v)
                uv_loop.add_coedge(CoEdge(eid, c3, pc, eff_sense))

            if len(uv_loop.coedges) == 0:
                continue
            var lpoly = uv_loop.sample_polygon(16)
            var bbox_area = abs(uv_loop.signed_area(16))
            if len(lpoly) > 0:
                var lu0 = lpoly[0].u
                var lv0 = lpoly[0].v
                var lu1 = lpoly[0].u
                var lv1 = lpoly[0].v
                for pk in range(1, len(lpoly)):
                    lu0 = min(lu0, lpoly[pk].u)
                    lv0 = min(lv0, lpoly[pk].v)
                    lu1 = max(lu1, lpoly[pk].u)
                    lv1 = max(lv1, lpoly[pk].v)
                var ba = (lu1 - lu0) * (lv1 - lv0)
                if ba > 1.0e-18:
                    bbox_area = ba
            cand_loops.append(uv_loop^)
            cand_is_outer.append(is_outer)
            cand_bbox_area.append(bbox_area)

        # Clean 2-pass bound resolution:
        # Pass 1: locate explicit FACE_OUTER_BOUND (fallback: bound with largest 2D UV bounding area)
        var outer_idx = -1
        var best_outer_area = -1.0
        for bk in range(len(cand_loops)):
            if cand_is_outer[bk] and cand_bbox_area[bk] > best_outer_area:
                best_outer_area = cand_bbox_area[bk]
                outer_idx = bk
        if outer_idx < 0:
            for bk in range(len(cand_loops)):
                if cand_bbox_area[bk] > best_outer_area:
                    best_outer_area = cand_bbox_area[bk]
                    outer_idx = bk

        # Pass 2: assign outer loop & preserve EVERY other bound in face.inner_loops regardless of STEP SET order
        if outer_idx >= 0:
            var oloop = cand_loops[outer_idx].copy()
            oloop.is_outer = True
            if oloop.signed_area(16) < 0.0:
                oloop = _step_reverse_uv_loop(oloop)
            face.set_outer_loop(oloop)
            for bk in range(len(cand_loops)):
                if bk == outer_idx:
                    continue
                var iloop = cand_loops[bk].copy()
                iloop.is_outer = False
                if iloop.signed_area(16) > 0.0:
                    iloop = _step_reverse_uv_loop(iloop)
                face.add_inner_loop(iloop)
            solid.faces.append(face^)
            solid.face_tags.append(Int32(len(solid.faces) - 1))
            solid.face_origins.append(fname if fname.byte_length() > 0 else ("step:f" + String(fi)))

    solid.ensure_face_metadata("step")
    solid.recompute_aabbs()

    # Verify outward orientation using exact signed volume ONLY on closed manifold shells (never OPEN_SHELL)
    if is_closed_shell and auto_orient_outward and len(solid.faces) > 0:
        var diag = (solid.aabb_max - solid.aabb_min).length()
        var ctol = max(1.0e-4, min(0.02, diag * 0.02))
        var m_chk = tessellate_trimmed_brep_watertight(solid, ctol)
        if m_chk.open_edges == 0 and m_chk.volume < -1.0e-12:
            for fi in range(len(solid.faces)):
                solid.faces[fi].same_sense = not solid.faces[fi].same_sense

    return solid^


def _step_append_solid(mut dst: TrimmedBRepSolid, src: TrimmedBRepSolid):
    """Merge all vertices, edges, and trimmed faces of `src` (e.g., an internal void shell) into `dst`."""
    var v_off = len(dst.vertices)
    for vi in range(len(src.vertices)):
        dst.vertices.append(src.vertices[vi])
    var e_off = len(dst.edges)
    for ei in range(len(src.edges)):
        ref e = src.edges[ei]
        var new_eid = dst.add_edge(e.v0 + v_off, e.v1 + v_off, e.curve_3d, e.is_degenerate)
        dst.edges[new_eid].t0 = e.t0
        dst.edges[new_eid].t1 = e.t1
    for fi in range(len(src.faces)):
        var nf = src.faces[fi].copy()
        for ci in range(len(nf.outer_loop.coedges)):
            nf.outer_loop.coedges[ci].edge_id += e_off
        for hi in range(len(nf.inner_loops)):
            for ci in range(len(nf.inner_loops[hi].coedges)):
                nf.inner_loops[hi].coedges[ci].edge_id += e_off
        dst.faces.append(nf^)
        dst.face_tags.append(Int32(len(dst.faces) - 1))
        if fi < len(src.face_origins):
            dst.face_origins.append(src.face_origins[fi])
        else:
            dst.face_origins.append("step:void:" + String(fi))
    dst.ensure_face_metadata("step")
    dst.recompute_aabbs()


def _step_collect_rep_solids(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    rep_ref: Int,
) -> List[Int]:
    """Collect all `MANIFOLD_SOLID_BREP` / `BREP_WITH_VOIDS` / `SHELL_BASED_SURFACE_MODEL` item refs."""
    var res = List[Int]()
    var r_opt = id_to_idx.get(rep_ref)
    if not r_opt:
        return res^
    ref rent = entities[r_opt.value()]
    var rargs = rent.find_sub_args("ADVANCED_BREP_SHAPE_REPRESENTATION")
    if len(rargs) == 0:
        rargs = rent.find_sub_args("MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    if len(rargs) == 0:
        rargs = rent.find_sub_args("SHAPE_REPRESENTATION")
    if len(rargs) < 2:
        return res^
    var ilid = rargs[1]
    if ilid < 0 or ilid >= len(rent.nodes) or rent.nodes[ilid].kind != STEP_ARG_LIST:
        return res^
    var kids = rent.nodes[ilid].children.copy()
    for ki in range(len(kids)):
        var iref = rent.get_ref(kids[ki])
        var i_opt = id_to_idx.get(iref)
        if not i_opt:
            continue
        ref ient = entities[i_opt.value()]
        if (
            ient.has_sub_type("MANIFOLD_SOLID_BREP")
            or ient.has_sub_type("BREP_WITH_VOIDS")
            or ient.has_sub_type("SHELL_BASED_SURFACE_MODEL")
        ):
            res.append(iref)
    return res^


def _step_collect_rep_mapped_items(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    rep_ref: Int,
) -> List[Int]:
    """Collect all `MAPPED_ITEM` entity refs inside a shape representation's item list."""
    var res = List[Int]()
    var r_opt = id_to_idx.get(rep_ref)
    if not r_opt:
        return res^
    ref rent = entities[r_opt.value()]
    var rargs = rent.find_sub_args("ADVANCED_BREP_SHAPE_REPRESENTATION")
    if len(rargs) == 0:
        rargs = rent.find_sub_args("MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    if len(rargs) == 0:
        rargs = rent.find_sub_args("SHAPE_REPRESENTATION")
    if len(rargs) == 0:
        rargs = rent.find_sub_args("REPRESENTATION")
    if len(rargs) < 2:
        return res^
    var ilid = rargs[1]
    if ilid < 0 or ilid >= len(rent.nodes) or rent.nodes[ilid].kind != STEP_ARG_LIST:
        return res^
    var kids = rent.nodes[ilid].children.copy()
    for ki in range(len(kids)):
        var iref = rent.get_ref(kids[ki])
        var i_opt = id_to_idx.get(iref)
        if not i_opt:
            continue
        ref ient = entities[i_opt.value()]
        if ient.has_sub_type("MAPPED_ITEM"):
            res.append(iref)
    return res^


def _step_rep_priority(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    rep_ref: Int,
) -> Int:
    """Rank shape representations so empty placement-only reps NEVER overwrite geometry reps."""
    var r_opt = id_to_idx.get(rep_ref)
    if not r_opt:
        return 0
    ref rent = entities[r_opt.value()]
    var has_geom = (
        len(_step_collect_rep_solids(entities, id_to_idx, rep_ref)) > 0
        or len(_step_collect_rep_mapped_items(entities, id_to_idx, rep_ref)) > 0
    )
    if rent.has_sub_type("ADVANCED_BREP_SHAPE_REPRESENTATION"):
        return 4 if has_geom else 3
    if rent.has_sub_type("MANIFOLD_SURFACE_SHAPE_REPRESENTATION"):
        return 4 if has_geom else 3
    if has_geom:
        return 2
    if rent.has_sub_type("SHAPE_REPRESENTATION"):
        return 1
    return 0


def _step_solid_outer_shell(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    solid_ref: Int,
) -> Tuple[String, Int]:
    var s_opt = id_to_idx.get(solid_ref)
    if not s_opt:
        return (String(""), -1)
    ref sent = entities[s_opt.value()]
    var args = sent.find_sub_args("MANIFOLD_SOLID_BREP")
    if len(args) == 0:
        args = sent.find_sub_args("BREP_WITH_VOIDS")
    if len(args) >= 2:
        return (sent.get_str(args[0]), sent.get_ref(args[1]))
    var sb_args = sent.find_sub_args("SHELL_BASED_SURFACE_MODEL")
    if len(sb_args) >= 2:
        var slid = sb_args[1]
        if slid >= 0 and slid < len(sent.nodes) and sent.nodes[slid].kind == STEP_ARG_LIST:
            var kids = sent.nodes[slid].children.copy()
            if len(kids) > 0:
                return (sent.get_str(sb_args[0]), sent.get_ref(kids[0]))
    return (String(""), -1)


def _step_build_solid_from_brep_entity(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    solid_ref: Int,
    uscale: Float64,
    angle_scale: Float64,
    mut pcurves_used: Int,
    mut complex_nurbs_used: Int,
) -> Tuple[String, Int, TrimmedBRepSolid]:
    """Build a multi-shell `TrimmedBRepSolid` from `MANIFOLD_SOLID_BREP`, `BREP_WITH_VOIDS`, or `SHELL_BASED_SURFACE_MODEL`."""
    var s_opt = id_to_idx.get(solid_ref)
    if not s_opt:
        return (String(""), -1, TrimmedBRepSolid())
    ref sent = entities[s_opt.value()]

    if sent.has_sub_type("BREP_WITH_VOIDS"):
        var bargs = sent.find_sub_args("BREP_WITH_VOIDS")
        if len(bargs) < 2:
            return (String(""), -1, TrimmedBRepSolid())
        var sname = sent.get_str(bargs[0])
        var outer_sh_ref = sent.get_ref(bargs[1])
        if outer_sh_ref < 0:
            return (sname, -1, TrimmedBRepSolid())
        var solid = _step_build_solid_from_shell(
            entities,
            id_to_idx,
            outer_sh_ref,
            uscale,
            angle_scale,
            pcurves_used,
            complex_nurbs_used,
            True,
        )
        # Parse args[2] list of ORIENTED_CLOSED_SHELL internal void shells
        if len(bargs) >= 3:
            var vlid = bargs[2]
            if vlid >= 0 and vlid < len(sent.nodes) and sent.nodes[vlid].kind == STEP_ARG_LIST:
                var vkids = sent.nodes[vlid].children.copy()
                for vi in range(len(vkids)):
                    var vref = sent.get_ref(vkids[vi])
                    var v_opt = id_to_idx.get(vref)
                    if not v_opt:
                        continue
                    ref vent = entities[v_opt.value()]
                    var inner_sh_ref = -1
                    var orient = True
                    if vent.has_sub_type("ORIENTED_CLOSED_SHELL"):
                        var oargs = vent.find_sub_args("ORIENTED_CLOSED_SHELL")
                        if len(oargs) >= 4:
                            inner_sh_ref = vent.get_ref(oargs[2])
                            orient = vent.get_bool(oargs[3])
                        elif len(oargs) >= 3:
                            inner_sh_ref = vent.get_ref(oargs[2])
                    elif vent.has_sub_type("CLOSED_SHELL"):
                        inner_sh_ref = vref
                        orient = True
                    if inner_sh_ref < 0:
                        continue
                    var void_solid = _step_build_solid_from_shell(
                        entities,
                        id_to_idx,
                        inner_sh_ref,
                        uscale,
                        angle_scale,
                        pcurves_used,
                        complex_nurbs_used,
                        False,
                    )
                    if len(void_solid.faces) == 0:
                        continue
                    if not orient:
                        for fi in range(len(void_solid.faces)):
                            void_solid.faces[fi].same_sense = not void_solid.faces[fi].same_sense
                    _step_append_solid(solid, void_solid)
        return (sname, outer_sh_ref, solid^)

    if sent.has_sub_type("MANIFOLD_SOLID_BREP"):
        var margs = sent.find_sub_args("MANIFOLD_SOLID_BREP")
        if len(margs) < 2:
            return (String(""), -1, TrimmedBRepSolid())
        var sname = sent.get_str(margs[0])
        var sh_ref = sent.get_ref(margs[1])
        if sh_ref < 0:
            return (sname, -1, TrimmedBRepSolid())
        var solid = _step_build_solid_from_shell(
            entities,
            id_to_idx,
            sh_ref,
            uscale,
            angle_scale,
            pcurves_used,
            complex_nurbs_used,
            True,
        )
        return (sname, sh_ref, solid^)

    if sent.has_sub_type("SHELL_BASED_SURFACE_MODEL"):
        var sb_args = sent.find_sub_args("SHELL_BASED_SURFACE_MODEL")
        if len(sb_args) < 2:
            return (String(""), -1, TrimmedBRepSolid())
        var sname = sent.get_str(sb_args[0])
        var slid = sb_args[1]
        var combined = TrimmedBRepSolid()
        var first_sh_ref = -1
        if slid >= 0 and slid < len(sent.nodes) and sent.nodes[slid].kind == STEP_ARG_LIST:
            var kids = sent.nodes[slid].children.copy()
            for ki in range(len(kids)):
                var sh_ref = sent.get_ref(kids[ki])
                if sh_ref < 0:
                    continue
                if first_sh_ref < 0:
                    first_sh_ref = sh_ref
                var sh_solid = _step_build_solid_from_shell(
                    entities,
                    id_to_idx,
                    sh_ref,
                    uscale,
                    angle_scale,
                    pcurves_used,
                    complex_nurbs_used,
                    False,
                )
                if len(sh_solid.faces) > 0:
                    if len(combined.faces) == 0:
                        combined = sh_solid^
                    else:
                        _step_append_solid(combined, sh_solid)
        return (sname, first_sh_ref, combined^)

    return (String(""), -1, TrimmedBRepSolid())


def _step_resolve_body_style(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    style_map: Dict[Int, _StepStyleRGB],
    rep_ref: Int,
    solid_ref: Int,
    shell_ref: Int,
) -> Tuple[Bool, Float64, Float64, Float64]:
    var s1 = style_map.get(solid_ref)
    if s1:
        return (True, s1.value().r, s1.value().g, s1.value().b)
    var s2 = style_map.get(shell_ref)
    if s2:
        return (True, s2.value().r, s2.value().g, s2.value().b)
    var s3 = style_map.get(rep_ref)
    if s3:
        return (True, s3.value().r, s3.value().g, s3.value().b)
    var sh_opt = id_to_idx.get(shell_ref)
    if sh_opt:
        ref shent = entities[sh_opt.value()]
        var sh_args = shent.find_sub_args("CLOSED_SHELL")
        if len(sh_args) < 2:
            sh_args = shent.find_sub_args("OPEN_SHELL")
        if len(sh_args) >= 2:
            var flid = sh_args[1]
            if flid >= 0 and flid < len(shent.nodes) and shent.nodes[flid].kind == STEP_ARG_LIST:
                var kids = shent.nodes[flid].children.copy()
                for ki in range(len(kids)):
                    var fs = style_map.get(shent.get_ref(kids[ki]))
                    if fs:
                        return (True, fs.value().r, fs.value().g, fs.value().b)
    return (False, 0.75, 0.75, 0.75)


struct _StepSolidCache(Copyable, Movable):
    """Template B-Rep solid cache for fast `MAPPED_ITEM` + `REPRESENTATION_MAP` instancing."""

    var solids: Dict[Int, TrimmedBRepSolid]
    var names: Dict[Int, String]
    var shells: Dict[Int, Int]
    var scales: Dict[Int, Float64]

    def __init__(out self):
        self.solids = Dict[Int, TrimmedBRepSolid]()
        self.names = Dict[Int, String]()
        self.shells = Dict[Int, Int]()
        self.scales = Dict[Int, Float64]()

    def __init__(out self, *, copy: Self):
        self.solids = copy.solids.copy()
        self.names = copy.names.copy()
        self.shells = copy.shells.copy()
        self.scales = copy.scales.copy()


def _step_emit_rep_bodies(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    style_map: Dict[Int, _StepStyleRGB],
    unit_table: _StepUnitTable,
    rep_ref: Int,
    cur_xform: _StepSE3,
    has_cur_xform: Bool,
    name_hint: String,
    has_style_override: Bool,
    style_override: _StepStyleRGB,
    depth: Int,
    mut solid_cache: _StepSolidCache,
    mut assy: CommercialStepAssembly,
):
    """Emit all direct B-Rep solids and recursively expanded `MAPPED_ITEM` instances in `rep_ref`."""
    if depth > 16 or rep_ref < 0:
        return
    var rep_uscale = unit_table.length_scale_for_rep(rep_ref)
    var rep_angle_scale = unit_table.angle_scale_for_rep(rep_ref)

    # 1. Direct B-Rep solids in this representation
    var solid_refs = _step_collect_rep_solids(entities, id_to_idx, rep_ref)
    for si in range(len(solid_refs)):
        var sref = solid_refs[si]
        var sname: String
        var sh_ref: Int
        var local_solid: TrimmedBRepSolid

        var cached_opt = solid_cache.solids.get(sref)
        var cached_sc_opt = solid_cache.scales.get(sref)
        if cached_opt and cached_sc_opt and abs(cached_sc_opt.value() - rep_uscale) <= 1.0e-12:
            local_solid = cached_opt.value().copy()
            sname = solid_cache.names.get(sref).or_else("")
            sh_ref = solid_cache.shells.get(sref).or_else(-1)
        else:
            var built = _step_build_solid_from_brep_entity(
                entities,
                id_to_idx,
                sref,
                rep_uscale,
                rep_angle_scale,
                assy.pcurves_used,
                assy.complex_nurbs_used,
            )
            sname = built[0]
            sh_ref = built[1]
            local_solid = built[2].copy()
            if len(local_solid.faces) > 0:
                solid_cache.solids[sref] = local_solid.copy()
                solid_cache.names[sref] = sname
                solid_cache.shells[sref] = sh_ref
                solid_cache.scales[sref] = rep_uscale

        if len(local_solid.faces) == 0:
            continue
        var placed_solid = local_solid^
        if has_cur_xform:
            var tv = cur_xform.t
            placed_solid = transform_trimmed_solid(placed_solid, cur_xform.R, tv.x, tv.y, tv.z)

        var diag = (placed_solid.aabb_max - placed_solid.aabb_min).length()
        var ctol = max(1.0e-4, min(0.02, diag * 0.015))
        var mesh = tessellate_trimmed_brep_watertight(placed_solid, ctol)

        var has_sty = has_style_override
        var cr = style_override.r
        var cg = style_override.g
        var cb = style_override.b
        if not has_sty:
            var sty = _step_resolve_body_style(entities, id_to_idx, style_map, rep_ref, sref, sh_ref)
            has_sty = sty[0]
            cr = sty[1]
            cg = sty[2]
            cb = sty[3]

        var body = CommercialStepAssemblyBody()
        if name_hint.byte_length() > 0:
            body.name = name_hint
        elif sname.byte_length() > 0:
            body.name = sname
        else:
            body.name = "Body_" + String(len(assy.bodies))
        body.solid = placed_solid^
        body.has_style = has_sty
        body.color_r = cr
        body.color_g = cg
        body.color_b = cb
        body.is_watertight = mesh.is_watertight
        body.open_edges = mesh.open_edges
        body.non_manifold_edges = mesh.non_manifold_edges
        body.volume = mesh.volume
        assy.total_faces += len(body.solid.faces)
        assy.bodies.append(body^)

    # 2. Instanced MAPPED_ITEM + REPRESENTATION_MAP items in this representation
    var mapped_refs = _step_collect_rep_mapped_items(entities, id_to_idx, rep_ref)
    for mi in range(len(mapped_refs)):
        var mi_ref = mapped_refs[mi]
        var mi_opt = id_to_idx.get(mi_ref)
        if not mi_opt:
            continue
        ref mient = entities[mi_opt.value()]
        var margs = mient.find_sub_args("MAPPED_ITEM")
        var mi_name = String("")
        var rm_ref = -1
        var tgt_ref = -1
        if len(margs) >= 3:
            mi_name = mient.get_str(margs[0])
            rm_ref = mient.get_ref(margs[1])
            tgt_ref = mient.get_ref(margs[2])
        elif len(margs) >= 2:
            var ri_args = mient.find_sub_args("REPRESENTATION_ITEM")
            if len(ri_args) >= 1:
                mi_name = mient.get_str(ri_args[0])
            rm_ref = mient.get_ref(margs[0])
            tgt_ref = mient.get_ref(margs[1])
        if rm_ref < 0:
            continue
        var rm_opt = id_to_idx.get(rm_ref)
        if not rm_opt:
            continue
        ref rment = entities[rm_opt.value()]
        var rmargs = rment.find_sub_args("REPRESENTATION_MAP")
        if len(rmargs) < 2:
            continue
        var orig_ax_ref = rment.get_ref(rmargs[0])
        var mapped_rep_ref = rment.get_ref(rmargs[1])
        if mapped_rep_ref < 0:
            continue

        var mapped_uscale = unit_table.length_scale_for_rep(mapped_rep_ref)
        var f_origin = (
            _step_frame_from_placement(entities, id_to_idx, orig_ax_ref, mapped_uscale)
            if orig_ax_ref >= 0
            else Frame3d.identity()
        )
        var f_target = (
            _step_frame_from_placement(entities, id_to_idx, tgt_ref, rep_uscale)
            if tgt_ref >= 0
            else Frame3d.identity()
        )
        var map_se3_t = _se3_between_frames(f_origin, f_target)
        var map_se3 = _StepSE3(map_se3_t[0].copy(), map_se3_t[1])
        var inst_xform = _se3_compose(cur_xform, map_se3)

        var inst_has_sty = has_style_override
        var inst_sty = style_override
        var mi_sty_opt = style_map.get(mi_ref)
        if mi_sty_opt:
            inst_has_sty = True
            inst_sty = mi_sty_opt.value()

        var inst_name = mi_name if mi_name.byte_length() > 0 else name_hint
        _step_emit_rep_bodies(
            entities,
            id_to_idx,
            style_map,
            unit_table,
            mapped_rep_ref,
            inst_xform,
            True,
            inst_name,
            inst_has_sty,
            inst_sty,
            depth + 1,
            solid_cache,
            assy,
        )


def _step_traverse_assembly(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    style_map: Dict[Int, _StepStyleRGB],
    unit_table: _StepUnitTable,
    nauo_edges: List[_StepNauoEdge],
    parent_to_edges: Dict[Int, List[Int]],
    cur_pd: Int,
    cur_xform: _StepSE3,
    has_cur_xform: Bool,
    depth: Int,
    mut solid_cache: _StepSolidCache,
    mut assy: CommercialStepAssembly,
):
    """Recursively traverse multi-level `NAUO` sub-assemblies composing `T_world = T_parent * T_local`."""
    if depth > 32:
        return
    var out_opt = parent_to_edges.get(cur_pd)
    if not out_opt:
        return
    var edge_idxs = out_opt.value().copy()
    for ei in range(len(edge_idxs)):
        ref edge = nauo_edges[edge_idxs[ei]]
        var next_xform = _se3_compose(cur_xform, edge.local_xform)
        var next_has_xform = has_cur_xform or edge.has_xform

        # Emit any direct B-Rep solids AND MAPPED_ITEM instances attached to this occurrence's rep
        if edge.child_rep_ref >= 0:
            var ename = edge.occ_name if edge.occ_name.byte_length() > 0 else edge.prod_name
            _step_emit_rep_bodies(
                entities,
                id_to_idx,
                style_map,
                unit_table,
                edge.child_rep_ref,
                next_xform,
                next_has_xform,
                ename,
                False,
                _StepStyleRGB(0.75, 0.75, 0.75),
                0,
                solid_cache,
                assy,
            )

        # Recurse into child sub-assembly occurrences if this child PD is itself a parent assembly
        if edge.child_pd >= 0 and parent_to_edges.get(edge.child_pd):
            _step_traverse_assembly(
                entities,
                id_to_idx,
                style_map,
                unit_table,
                nauo_edges,
                parent_to_edges,
                edge.child_pd,
                next_xform,
                next_has_xform,
                depth + 1,
                solid_cache,
                assy,
            )


def import_commercial_step_assembly_v6(step_text: String) -> CommercialStepAssembly:
    """Import a commercial multi-part STEP assembly into live editable `TrimmedBRepSolid` bodies.

    Supports SI/Imperial (`INCH`/`FOOT`) and mixed-unit per-representation contexts, multi-level
    `NAUO` + `CONTEXT_DEPENDENT_SHAPE_REPRESENTATION` + `ITEM_DEFINED_TRANSFORMATION` rigid SE(3)
    composition, `MAPPED_ITEM` + `REPRESENTATION_MAP` instancing, `BREP_WITH_VOIDS` internal void
    cavities, `STYLED_ITEM -> COLOUR_RGB`, analytic (`PLANE`, `CYLINDRICAL_SURFACE`,
    `CONICAL_SURFACE`, `SPHERICAL_SURFACE`, `TOROIDAL_SURFACE`), exotic (`SURFACE_OF_REVOLUTION`,
    `SURFACE_OF_LINEAR_EXTRUSION`, `OFFSET_SURFACE`), complex multi-line rational
    `B_SPLINE_SURFACE_WITH_KNOTS` faces, and `PCURVE` / `SEAM_CURVE` trim curves.
    """
    var assy = CommercialStepAssembly()
    if step_text.find("ISO-10303-21").or_else(-1) < 0:
        return assy^

    var lexer = StepLexer(step_text)
    var entities = lexer.parse_all()
    if len(entities) == 0:
        return assy^

    var id_to_idx = Dict[Int, Int]()
    for i in range(len(entities)):
        id_to_idx[entities[i].id] = i

    var unit_table = _step_build_unit_table(entities, id_to_idx)
    assy.unit_name = unit_table.global_unit_name
    assy.unit_scale_m = unit_table.global_length_scale
    var uscale = unit_table.global_length_scale
    var angle_scale = unit_table.global_angle_scale

    # Build style lookup target_entity_id -> RGB
    var style_map = Dict[Int, _StepStyleRGB]()
    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("STYLED_ITEM") or ent.has_sub_type("OVER_RIDING_STYLED_ITEM"):
            var is_over = ent.has_sub_type("OVER_RIDING_STYLED_ITEM")
            var st_args = ent.find_sub_args("OVER_RIDING_STYLED_ITEM" if is_over else "STYLED_ITEM")
            var styles_nd = -1
            var target_ref = -1
            if len(st_args) >= 3:
                styles_nd = st_args[1]
                target_ref = ent.get_ref(st_args[2])
            elif len(st_args) >= 2:
                styles_nd = st_args[0]
                target_ref = ent.get_ref(st_args[1])
            if target_ref >= 0:
                var col = _step_resolve_styled_color(entities, id_to_idx, ent, styles_nd)
                if col[0]:
                    style_map[target_ref] = _StepStyleRGB(col[2], col[3], col[4])

    # Index PRODUCT_DEFINITION <-> SHAPE_REPRESENTATION with priority so placement-only
    # SHAPE_REPRESENTATION NEVER overwrites ADVANCED_BREP / MANIFOLD_SURFACE shape reps!
    var pd_to_rep = Dict[Int, Int]()
    var rep_to_pd = Dict[Int, Int]()
    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("SHAPE_DEFINITION_REPRESENTATION"):
            var sargs = ent.find_sub_args("SHAPE_DEFINITION_REPRESENTATION")
            if len(sargs) >= 2:
                var pds_ref = ent.get_ref(sargs[0])
                var rep_ref = ent.get_ref(sargs[1])
                var pds_opt = id_to_idx.get(pds_ref)
                if pds_opt and rep_ref >= 0:
                    ref pds = entities[pds_opt.value()]
                    var pargs = pds.find_sub_args("PRODUCT_DEFINITION_SHAPE")
                    if len(pargs) >= 3:
                        var pd_ref = pds.get_ref(pargs[2])
                        if pd_ref >= 0:
                            rep_to_pd[rep_ref] = pd_ref
                            var prev_opt = pd_to_rep.get(pd_ref)
                            if not prev_opt:
                                pd_to_rep[pd_ref] = rep_ref
                            else:
                                var new_prio = _step_rep_priority(entities, id_to_idx, rep_ref)
                                var old_prio = _step_rep_priority(entities, id_to_idx, prev_opt.value())
                                if new_prio > old_prio:
                                    pd_to_rep[pd_ref] = rep_ref

    # Also upgrade pd_to_rep via non-transforming SHAPE_REPRESENTATION_RELATIONSHIP links
    for i in range(len(entities)):
        ref ent = entities[i]
        if (
            ent.has_sub_type("SHAPE_REPRESENTATION_RELATIONSHIP")
            and not ent.has_sub_type("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
        ):
            var rr_args = ent.find_sub_args("REPRESENTATION_RELATIONSHIP")
            if len(rr_args) < 4:
                rr_args = ent.find_sub_args("SHAPE_REPRESENTATION_RELATIONSHIP")
            if len(rr_args) >= 4:
                var r1 = ent.get_ref(rr_args[2])
                var r2 = ent.get_ref(rr_args[3])
                var pd1 = rep_to_pd.get(r1).or_else(-1)
                var pd2 = rep_to_pd.get(r2).or_else(-1)
                if pd1 >= 0 and r2 >= 0 and pd2 < 0:
                    rep_to_pd[r2] = pd1
                    var prev_opt = pd_to_rep.get(pd1)
                    if (not prev_opt) or (
                        _step_rep_priority(entities, id_to_idx, r2)
                        > _step_rep_priority(entities, id_to_idx, prev_opt.value())
                    ):
                        pd_to_rep[pd1] = r2
                elif pd2 >= 0 and r1 >= 0 and pd1 < 0:
                    rep_to_pd[r1] = pd2
                    var prev_opt = pd_to_rep.get(pd2)
                    if (not prev_opt) or (
                        _step_rep_priority(entities, id_to_idx, r1)
                        > _step_rep_priority(entities, id_to_idx, prev_opt.value())
                    ):
                        pd_to_rep[pd2] = r1

    # Index NAUO -> CDSR -> REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION
    var nauo_to_cdsr = Dict[Int, Int]()
    var cdsr_to_reprel = Dict[Int, Int]()
    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION"):
            var cargs = ent.find_sub_args("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION")
            if len(cargs) >= 2:
                var rr_ref = ent.get_ref(cargs[0])
                var pds_ref = ent.get_ref(cargs[1])
                cdsr_to_reprel[ent.id] = rr_ref
                var pds_opt = id_to_idx.get(pds_ref)
                if pds_opt:
                    ref pds = entities[pds_opt.value()]
                    if pds.has_sub_type("PRODUCT_DEFINITION_SHAPE"):
                        var pargs = pds.find_sub_args("PRODUCT_DEFINITION_SHAPE")
                        if len(pargs) >= 3:
                            var nref = pds.get_ref(pargs[2])
                            if nref >= 0:
                                nauo_to_cdsr[nref] = ent.id
                    elif pds.has_sub_type("NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
                        nauo_to_cdsr[pds.id] = ent.id

    # Build parent -> child NAUO assembly graph with exact (r1 vs r2) transform direction & per-rep unit scaling
    var nauo_edges = List[_StepNauoEdge]()
    var parent_to_edges = Dict[Int, List[Int]]()
    var is_child_pd = Dict[Int, Bool]()
    var parent_pd_order = List[Int]()
    var seen_parent_pd = Dict[Int, Bool]()

    for i in range(len(entities)):
        ref ent = entities[i]
        if not ent.has_sub_type("NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
            continue
        assy.nauo_links += 1
        var nargs = ent.find_sub_args("NEXT_ASSEMBLY_USAGE_OCCURRENCE")
        var occ_name = ent.get_str(nargs[1]) if len(nargs) >= 2 else String("")
        var relating_pd = ent.get_ref(nargs[3]) if len(nargs) >= 4 else -1
        var related_pd = ent.get_ref(nargs[4]) if len(nargs) >= 5 else -1
        var prod_name = _step_product_name_from_pd(entities, id_to_idx, related_pd)

        var parent_rep_ref = pd_to_rep.get(relating_pd).or_else(-1)
        var child_rep_ref = pd_to_rep.get(related_pd).or_else(-1)
        var f_ax1 = Frame3d.identity()
        var f_ax2 = Frame3d.identity()
        var has_xform = False
        var reverse_dir = False

        var cdsr_opt = nauo_to_cdsr.get(ent.id)
        if cdsr_opt:
            var rr_opt = cdsr_to_reprel.get(cdsr_opt.value())
            if rr_opt:
                var rri_opt = id_to_idx.get(rr_opt.value())
                if rri_opt:
                    ref rrent = entities[rri_opt.value()]
                    var rr_args = rrent.find_sub_args("REPRESENTATION_RELATIONSHIP")
                    var rr_r1 = -1
                    var rr_r2 = -1
                    if len(rr_args) >= 4:
                        rr_r1 = rrent.get_ref(rr_args[2])
                        rr_r2 = rrent.get_ref(rr_args[3])
                        var r1_pd = rep_to_pd.get(rr_r1).or_else(-1)
                        var r2_pd = rep_to_pd.get(rr_r2).or_else(-1)
                        var r1_is_child = (related_pd >= 0 and r1_pd == related_pd) or (
                            child_rep_ref >= 0 and rr_r1 == child_rep_ref
                        )
                        var r2_is_child = (related_pd >= 0 and r2_pd == related_pd) or (
                            child_rep_ref >= 0 and rr_r2 == child_rep_ref
                        )
                        var r1_is_parent = (relating_pd >= 0 and r1_pd == relating_pd) or (
                            parent_rep_ref >= 0 and rr_r1 == parent_rep_ref
                        )
                        var r2_is_parent = (relating_pd >= 0 and r2_pd == relating_pd) or (
                            parent_rep_ref >= 0 and rr_r2 == parent_rep_ref
                        )

                        if (r1_is_parent and not r1_is_child) or (r2_is_child and not r2_is_parent):
                            reverse_dir = True
                            if child_rep_ref < 0:
                                child_rep_ref = rr_r2
                        elif (r1_is_child and not r1_is_parent) or (r2_is_parent and not r2_is_child):
                            reverse_dir = False
                            if child_rep_ref < 0:
                                child_rep_ref = rr_r1
                        else:
                            var g1 = len(_step_collect_rep_solids(entities, id_to_idx, rr_r1)) + len(
                                _step_collect_rep_mapped_items(entities, id_to_idx, rr_r1)
                            )
                            var g2 = len(_step_collect_rep_solids(entities, id_to_idx, rr_r2)) + len(
                                _step_collect_rep_mapped_items(entities, id_to_idx, rr_r2)
                            )
                            if g2 > 0 and g1 == 0:
                                reverse_dir = True
                                if child_rep_ref < 0:
                                    child_rep_ref = rr_r2
                            else:
                                reverse_dir = False
                                if child_rep_ref < 0:
                                    child_rep_ref = rr_r1

                    var rrwt_args = rrent.find_sub_args("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
                    var idt_ref = -1
                    if len(rrwt_args) >= 5:
                        idt_ref = rrent.get_ref(rrwt_args[4])
                    elif len(rrwt_args) >= 1:
                        idt_ref = rrent.get_ref(rrwt_args[0])
                    if idt_ref >= 0:
                        var idti_opt = id_to_idx.get(idt_ref)
                        if idti_opt:
                            ref idtent = entities[idti_opt.value()]
                            var idt_args = idtent.find_sub_args("ITEM_DEFINED_TRANSFORMATION")
                            if len(idt_args) >= 4:
                                var ax1_ref = idtent.get_ref(idt_args[2])
                                var ax2_ref = idtent.get_ref(idt_args[3])
                                var scale_ax1 = unit_table.length_scale_for_rep(rr_r1)
                                var scale_ax2 = unit_table.length_scale_for_rep(rr_r2)
                                if ax1_ref >= 0:
                                    f_ax1 = _step_frame_from_placement(entities, id_to_idx, ax1_ref, scale_ax1)
                                if ax2_ref >= 0:
                                    f_ax2 = _step_frame_from_placement(entities, id_to_idx, ax2_ref, scale_ax2)
                                if ax1_ref >= 0 or ax2_ref >= 0:
                                    has_xform = True

        var edge = _StepNauoEdge()
        edge.occ_name = occ_name
        edge.prod_name = prod_name
        edge.parent_pd = relating_pd
        edge.child_pd = related_pd
        edge.child_rep_ref = child_rep_ref
        edge.has_xform = has_xform
        if has_xform:
            var se3 = _se3_between_frames(f_ax2, f_ax1) if reverse_dir else _se3_between_frames(f_ax1, f_ax2)
            edge.local_xform = _StepSE3(se3[0].copy(), se3[1])
        else:
            edge.local_xform = _se3_identity()

        var e_idx = len(nauo_edges)
        nauo_edges.append(edge^)
        if related_pd >= 0:
            is_child_pd[related_pd] = True
        if not seen_parent_pd.get(relating_pd):
            seen_parent_pd[relating_pd] = True
            parent_pd_order.append(relating_pd)
        var pe_opt = parent_to_edges.get(relating_pd)
        if pe_opt:
            var lst = pe_opt.value().copy()
            lst.append(e_idx)
            parent_to_edges[relating_pd] = lst^
        else:
            var lst = List[Int]()
            lst.append(e_idx)
            parent_to_edges[relating_pd] = lst^

    var solid_cache = _StepSolidCache()

    # Traverse multi-level assembly starting from top-level root PDs (not children of any NAUO)
    var roots = List[Int]()
    for ri in range(len(parent_pd_order)):
        var ppd = parent_pd_order[ri]
        if not is_child_pd.get(ppd):
            roots.append(ppd)
    if len(roots) == 0 and len(parent_pd_order) > 0:
        roots.append(parent_pd_order[0])

    for ri in range(len(roots)):
        var root_rep_opt = pd_to_rep.get(roots[ri])
        if root_rep_opt:
            var rrep = root_rep_opt.value()
            if (
                len(_step_collect_rep_solids(entities, id_to_idx, rrep)) > 0
                or len(_step_collect_rep_mapped_items(entities, id_to_idx, rrep)) > 0
            ):
                _step_emit_rep_bodies(
                    entities,
                    id_to_idx,
                    style_map,
                    unit_table,
                    rrep,
                    _se3_identity(),
                    False,
                    "",
                    False,
                    _StepStyleRGB(0.75, 0.75, 0.75),
                    0,
                    solid_cache,
                    assy,
                )
        _step_traverse_assembly(
            entities,
            id_to_idx,
            style_map,
            unit_table,
            nauo_edges,
            parent_to_edges,
            roots[ri],
            _se3_identity(),
            False,
            0,
            solid_cache,
            assy,
        )

    # Non-NAUO shape-representation pass (supports MAPPED_ITEM + REPRESENTATION_MAP & mixed-unit reps!)
    if len(assy.bodies) == 0:
        var used_mapped_target_reps = Dict[Int, Bool]()
        for i in range(len(entities)):
            ref ent = entities[i]
            if ent.has_sub_type("MAPPED_ITEM"):
                var margs = ent.find_sub_args("MAPPED_ITEM")
                var rm_ref = -1
                if len(margs) >= 3:
                    rm_ref = ent.get_ref(margs[1])
                elif len(margs) >= 2:
                    rm_ref = ent.get_ref(margs[0])
                var rm_opt = id_to_idx.get(rm_ref)
                if rm_opt:
                    ref rment = entities[rm_opt.value()]
                    var rmargs = rment.find_sub_args("REPRESENTATION_MAP")
                    if len(rmargs) >= 2:
                        var mrep_ref = rment.get_ref(rmargs[1])
                        if mrep_ref >= 0:
                            used_mapped_target_reps[mrep_ref] = True

        for i in range(len(entities)):
            ref ent = entities[i]
            if (
                ent.has_sub_type("ADVANCED_BREP_SHAPE_REPRESENTATION")
                or ent.has_sub_type("MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
                or ent.has_sub_type("SHAPE_REPRESENTATION")
            ):
                if used_mapped_target_reps.get(ent.id):
                    continue
                _step_emit_rep_bodies(
                    entities,
                    id_to_idx,
                    style_map,
                    unit_table,
                    ent.id,
                    _se3_identity(),
                    False,
                    "",
                    False,
                    _StepStyleRGB(0.75, 0.75, 0.75),
                    0,
                    solid_cache,
                    assy,
                )

    # Final fallback for bare (unwrapped) MANIFOLD_SOLID_BREP / BREP_WITH_VOIDS / SHELL_BASED_SURFACE_MODEL
    if len(assy.bodies) == 0:
        for i in range(len(entities)):
            ref ent = entities[i]
            if (
                ent.has_sub_type("MANIFOLD_SOLID_BREP")
                or ent.has_sub_type("BREP_WITH_VOIDS")
                or ent.has_sub_type("SHELL_BASED_SURFACE_MODEL")
            ):
                var built = _step_build_solid_from_brep_entity(
                    entities,
                    id_to_idx,
                    ent.id,
                    uscale,
                    angle_scale,
                    assy.pcurves_used,
                    assy.complex_nurbs_used,
                )
                var sname = built[0]
                var sh_ref = built[1]
                var solid = built[2].copy()
                if len(solid.faces) == 0:
                    continue
                var diag = (solid.aabb_max - solid.aabb_min).length()
                var ctol = max(1.0e-4, min(0.02, diag * 0.015))
                var mesh = tessellate_trimmed_brep_watertight(solid, ctol)
                var sty = _step_resolve_body_style(entities, id_to_idx, style_map, -1, ent.id, sh_ref)
                var body = CommercialStepAssemblyBody()
                body.name = sname if sname.byte_length() > 0 else ("Body_" + String(len(assy.bodies)))
                body.solid = solid^
                body.has_style = sty[0]
                body.color_r = sty[1]
                body.color_g = sty[2]
                body.color_b = sty[3]
                body.is_watertight = mesh.is_watertight
                body.open_edges = mesh.open_edges
                body.non_manifold_edges = mesh.non_manifold_edges
                body.volume = mesh.volume
                assy.total_faces += len(body.solid.faces)
                assy.bodies.append(body^)

    return assy^


# ============================================================================
# 5. Exact Analytic `N(u,v) · V = 0` Curved HLR Directly on `TrimmedBRepSolid`
# ============================================================================


struct CurvedHlrResult(Copyable, Movable):
    """Exact curved analytic silhouette + boundary HLR result directly on a `TrimmedBRepSolid`."""

    var hlr: HlrResult
    var analytic_silhouette_curves: Int
    var boundary_curves: Int
    var used_gpu_broadphase: Bool
    var svg: String

    def __init__(out self):
        self.hlr = HlrResult()
        self.analytic_silhouette_curves = 0
        self.boundary_curves = 0
        self.used_gpu_broadphase = False
        self.svg = ""

    def __init__(out self, *, copy: Self):
        self.hlr = copy.hlr.copy()
        self.analytic_silhouette_curves = copy.analytic_silhouette_curves
        self.boundary_curves = copy.boundary_curves
        self.used_gpu_broadphase = copy.used_gpu_broadphase
        self.svg = copy.svg


def _trimmed_face_uv_bounds(face: TrimmedFace) -> Tuple[Vec2d, Vec2d]:
    var poly = face.outer_loop.sample_polygon(24)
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


def _project_3d_segment_to_edge(
    p0: Vec3d,
    p1: Vec3d,
    rx: Vec3d,
    ux: Vec3d,
    fwd: Vec3d,
    ekind: Int,
    fa: Int,
    fb: Int,
    mut cand_edges: List[_ProjEdge],
) -> Bool:
    var u0 = p0.dot(rx)
    var v0 = p0.dot(ux)
    var z0 = p0.dot(fwd)
    var u1 = p1.dot(rx)
    var v1 = p1.dot(ux)
    var z1 = p1.dot(fwd)
    var du = u1 - u0
    var dv = v1 - v0
    if sqrt(du * du + dv * dv) < 1.0e-8:
        return False
    cand_edges.append(
        _ProjEdge(
            u0,
            v0,
            z0,
            u1,
            v1,
            z1,
            min(u0, u1),
            max(u0, u1),
            min(v0, v1),
            max(v0, v1),
            ekind,
            fa,
            fb,
        )
    )
    return True


def _clip_const_u_line_to_face(
    face: TrimmedFace,
    u_sol: Float64,
    u0: Float64,
    u1: Float64,
    v0: Float64,
    v1: Float64,
) -> List[Tuple[Float64, Float64]]:
    """Clip constant-u meridian `u = u_sol`, `v in [v0, v1]` to `face`'s exact UV trim domain."""
    var vs = List[Float64]()
    vs.append(v0)
    vs.append(v1)

    # Nudge test u slightly inward if u_sol sits right on seam boundary u0 or u1
    var u_test = u_sol
    var u_span = u1 - u0
    if u_span > 1.0e-6:
        if abs(u_sol - u0) < 1.0e-4:
            u_test = u0 + min(1.0e-4, 0.01 * u_span)
        elif abs(u_sol - u1) < 1.0e-4:
            u_test = u1 - min(1.0e-4, 0.01 * u_span)

    # Collect all crossings of line u = u_test with outer loop and inner holes
    var loops_polys = List[List[Vec2d]]()
    loops_polys.append(face.outer_loop.sample_polygon(32))
    for hi in range(len(face.inner_loops)):
        loops_polys.append(face.inner_loops[hi].sample_polygon(32))

    for li in range(len(loops_polys)):
        ref poly = loops_polys[li]
        var np = len(poly)
        for k in range(np):
            var pa = poly[k]
            var pb = poly[(k + 1) % np]
            var da = pa.u - u_test
            var db = pb.u - u_test
            if (da <= 0.0 and db > 0.0) or (db <= 0.0 and da > 0.0):
                var t = -da / (db - da)
                var vc = pa.v + t * (pb.v - pa.v)
                if vc > v0 + 1.0e-7 and vc < v1 - 1.0e-7:
                    vs.append(vc)

    _sort_f64_inplace(vs)
    var unique_vs = List[Float64]()
    unique_vs.append(vs[0])
    for k in range(1, len(vs)):
        if vs[k] - unique_vs[len(unique_vs) - 1] > 1.0e-6:
            unique_vs.append(vs[k])

    var intervals = List[Tuple[Float64, Float64]]()
    var run_on = False
    var run_a = 0.0
    var run_b = 0.0
    for k in range(len(unique_vs) - 1):
        var va = unique_vs[k]
        var vb = unique_vs[k + 1]
        if vb - va < 1.0e-7:
            continue
        var vm = 0.5 * (va + vb)
        if face.contains_uv(Vec2d(u_test, vm), 24):
            if not run_on:
                run_on = True
                run_a = va
                run_b = vb
            else:
                run_b = vb
        else:
            if run_on:
                intervals.append((run_a, run_b))
                run_on = False
    if run_on:
        intervals.append((run_a, run_b))
    return intervals^


def _refine_sil_root_1d(
    face: TrimmedFace,
    eye_dir: Vec3d,
    uva: Vec2d,
    uvb: Vec2d,
    fa: Float64,
    fb: Float64,
) -> Vec2d:
    """Refine `N(u, v) · V = 0` root along segment `uva -> uvb` via safeguarded secant/bisection."""
    var lo = 0.0
    var hi = 1.0
    var flo = fa
    var fhi = fb
    var t = clamp_f64(fa / (fa - fb), 0.0, 1.0) if abs(fa - fb) > 1.0e-15 else 0.5
    for _ in range(10):
        var uv = Vec2d(uva.u + t * (uvb.u - uva.u), uva.v + t * (uvb.v - uva.v))
        var fm = face.eval_d2(uv.u, uv.v).normal.dot(eye_dir)
        if abs(fm) <= 1.0e-12:
            return uv
        if (flo <= 0.0 and fm <= 0.0) or (flo >= 0.0 and fm >= 0.0):
            lo = t
            flo = fm
        else:
            hi = t
            fhi = fm
        if abs(fhi - flo) > 1.0e-15:
            var ts = lo + (hi - lo) * (-flo / (fhi - flo))
            t = clamp_f64(ts, lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo))
        else:
            t = 0.5 * (lo + hi)
    return Vec2d(uva.u + t * (uvb.u - uva.u), uva.v + t * (uvb.v - uva.v))


def _refine_sil_newton_2d(
    face: TrimmedFace,
    eye_dir: Vec3d,
    uv_in: Vec2d,
    u0: Float64,
    u1: Float64,
    v0: Float64,
    v1: Float64,
) -> Vec2d:
    """3-step 2D Newton projection onto exact `f(u, v) = N(u, v) · V = 0` contour."""
    var u = clamp_f64(uv_in.u, u0, u1)
    var v = clamp_f64(uv_in.v, v0, v1)
    var du_eps = max(1.0e-6, (u1 - u0) * 1.0e-5)
    var dv_eps = max(1.0e-6, (v1 - v0) * 1.0e-5)
    for _ in range(4):
        var f = face.eval_d2(u, v).normal.dot(eye_dir)
        if abs(f) <= 1.0e-11:
            break
        var up = clamp_f64(u + du_eps, u0, u1)
        var um = clamp_f64(u - du_eps, u0, u1)
        var vp = clamp_f64(v + dv_eps, v0, v1)
        var vm = clamp_f64(v - dv_eps, v0, v1)
        var dfdu = (
            face.eval_d2(up, v).normal.dot(eye_dir) - face.eval_d2(um, v).normal.dot(eye_dir)
        ) / max(up - um, 1.0e-12)
        var dfdv = (
            face.eval_d2(u, vp).normal.dot(eye_dir) - face.eval_d2(u, vm).normal.dot(eye_dir)
        ) / max(vp - vm, 1.0e-12)
        var g2 = dfdu * dfdu + dfdv * dfdv
        if g2 <= 1.0e-18:
            break
        var step_u = -f * dfdu / g2
        var step_v = -f * dfdv / g2
        u = clamp_f64(u + step_u, u0, u1)
        v = clamp_f64(v + step_v, v0, v1)
    return Vec2d(u, v)


def _uv_point_in_poly(pt: Vec2d, poly: List[Vec2d]) -> Bool:
    var n = len(poly)
    if n < 3:
        return False
    var inside = False
    for i in range(n):
        var a = poly[i]
        var b = poly[(i + 1) % n]
        if (a.v > pt.v) != (b.v > pt.v):
            var u_cross = a.u + (pt.v - a.v) * (b.u - a.u) / (b.v - a.v)
            if pt.u < u_cross:
                inside = not inside
    return inside


def _uv_point_in_loops(pt: Vec2d, loops_polys: List[List[Vec2d]]) -> Bool:
    if len(loops_polys) == 0:
        return True
    if not _uv_point_in_poly(pt, loops_polys[0]):
        return False
    for hi in range(1, len(loops_polys)):
        if _uv_point_in_poly(pt, loops_polys[hi]):
            return False
    return True


def _clip_uv_segment_to_face_loops(
    loops_polys: List[List[Vec2d]],
    ca: Vec2d,
    cb: Vec2d,
) -> List[Tuple[Vec2d, Vec2d]]:
    """Trim a 2D UV silhouette segment `ca -> cb` cleanly against outer and inner face UV boundaries."""
    var du = cb.u - ca.u
    var dv = cb.v - ca.v
    var seg_len = sqrt(du * du + dv * dv)
    var out_segs = List[Tuple[Vec2d, Vec2d]]()
    if seg_len < 1.0e-12:
        return out_segs^

    var smin_u = min(ca.u, cb.u) - 1.0e-7
    var smax_u = max(ca.u, cb.u) + 1.0e-7
    var smin_v = min(ca.v, cb.v) - 1.0e-7
    var smax_v = max(ca.v, cb.v) + 1.0e-7

    var ts = List[Float64]()
    ts.append(0.0)
    ts.append(1.0)
    for li in range(len(loops_polys)):
        ref poly = loops_polys[li]
        var np = len(poly)
        for k in range(np):
            var pa = poly[k]
            var pb = poly[(k + 1) % np]
            if (
                max(pa.u, pb.u) < smin_u
                or min(pa.u, pb.u) > smax_u
                or max(pa.v, pb.v) < smin_v
                or min(pa.v, pb.v) > smax_v
            ):
                continue
            var eu = pb.u - pa.u
            var ev = pb.v - pa.v
            var denom = du * ev - dv * eu
            if abs(denom) > 1.0e-14:
                var ru = pa.u - ca.u
                var rv = pa.v - ca.v
                var t = (ru * ev - rv * eu) / denom
                var s = (ru * dv - rv * du) / denom
                if t > 1.0e-6 and t < 1.0 - 1.0e-6 and s >= -1.0e-6 and s <= 1.0 + 1.0e-6:
                    ts.append(t)

    _sort_f64_inplace(ts)
    var unique_ts = List[Float64]()
    unique_ts.append(ts[0])
    for k in range(1, len(ts)):
        if ts[k] - unique_ts[len(unique_ts) - 1] > 1.0e-6:
            unique_ts.append(ts[k])

    var run_on = False
    var run_a = 0.0
    var run_b = 0.0
    for k in range(len(unique_ts) - 1):
        var ta = unique_ts[k]
        var tb = unique_ts[k + 1]
        if tb - ta < 1.0e-7:
            continue
        var tm = 0.5 * (ta + tb)
        var pm = Vec2d(ca.u + tm * du, ca.v + tm * dv)
        if _uv_point_in_loops(pm, loops_polys):
            if not run_on:
                run_on = True
                run_a = ta
                run_b = tb
            else:
                run_b = tb
        else:
            if run_on:
                out_segs.append(
                    (
                        Vec2d(ca.u + run_a * du, ca.v + run_a * dv),
                        Vec2d(ca.u + run_b * du, ca.v + run_b * dv),
                    )
                )
                run_on = False
    if run_on:
        out_segs.append(
            (
                Vec2d(ca.u + run_a * du, ca.v + run_a * dv),
                Vec2d(ca.u + run_b * du, ca.v + run_b * dv),
            )
        )
    return out_segs^


def _extract_analytic_silhouettes(
    solid: TrimmedBRepSolid,
    eye_dir: Vec3d,
    rx: Vec3d,
    ux: Vec3d,
    fwd: Vec3d,
    mut cand_edges: List[_ProjEdge],
) -> Int:
    """Compute exact analytic `N(u, v) · V = 0` silhouette curves across all curved faces."""
    var sil_curves = 0
    # Track emitted straight-line silhouette endpoints & edge indices to deduplicate seam silhouettes
    # while recording BOTH incident faces `(face_a, face_b)` for exact self-occlusion skipping
    var seen_a = List[Vec3d]()
    var seen_b = List[Vec3d]()
    var seen_edge_idx = List[Int]()

    for fi in range(len(solid.faces)):
        var face = solid.faces[fi].copy()
        if not face.use_nurbs and face.analytic_surf.kind == SURFACE_PLANE:
            continue

        var uvb = _trimmed_face_uv_bounds(face)
        var u0 = uvb[0].u
        var v0 = uvb[0].v
        var u1 = uvb[1].u
        var v1 = uvb[1].v

        # 1. SURFACE_CYLINDER: exact analytical generator meridians N(u)·V = 0
        if not face.use_nurbs and face.analytic_surf.kind == SURFACE_CYLINDER:
            var fr = face.analytic_surf.frame
            var vx = eye_dir.dot(fr.x_dir)
            var vy = eye_dir.dot(fr.y_dir)
            if sqrt(vx * vx + vy * vy) <= 1.0e-9:
                continue
            var u_base = atan2(-vx, vy)
            var roots = Array[Float64, 2](fill=0.0)
            roots[0] = u_base
            roots[1] = u_base + GEOM_PI
            for ri in range(2):
                for k_shift in range(-2, 3):
                    var u_sol = roots[ri] + Float64(k_shift) * GEOM_TAU
                    if u_sol < u0 - 1.0e-5 or u_sol > u1 + 1.0e-5:
                        continue
                    var u_clamped = clamp_f64(u_sol, u0, u1)
                    var segs = _clip_const_u_line_to_face(face, u_clamped, u0, u1, v0, v1)
                    for si in range(len(segs)):
                        var p0 = face.eval_point(u_clamped, segs[si][0])
                        var p1 = face.eval_point(u_clamped, segs[si][1])
                        var dup = False
                        for dk in range(len(seen_a)):
                            if (
                                (vec3d_dist(p0, seen_a[dk]) < 1.0e-4 and vec3d_dist(p1, seen_b[dk]) < 1.0e-4)
                                or (vec3d_dist(p0, seen_b[dk]) < 1.0e-4 and vec3d_dist(p1, seen_a[dk]) < 1.0e-4)
                            ):
                                var eidx = seen_edge_idx[dk]
                                if cand_edges[eidx].face_b < 0 and cand_edges[eidx].face_a != fi:
                                    cand_edges[eidx].face_b = fi
                                dup = True
                                break
                        if dup:
                            continue
                        if _project_3d_segment_to_edge(p0, p1, rx, ux, fwd, HLR_EDGE_SILHOUETTE, fi, -1, cand_edges):
                            seen_a.append(p0)
                            seen_b.append(p1)
                            seen_edge_idx.append(len(cand_edges) - 1)
                            sil_curves += 1
            continue

        # 2. SURFACE_CONE: exact analytical cone generators cos(a)*(Vx cos u + Vy sin u) = sin(a)*Vz
        if not face.use_nurbs and face.analytic_surf.kind == SURFACE_CONE:
            var fr = face.analytic_surf.frame
            var vx = eye_dir.dot(fr.x_dir)
            var vy = eye_dir.dot(fr.y_dir)
            var vz = eye_dir.dot(fr.z_dir)
            var vr = sqrt(vx * vx + vy * vy)
            var ca = cos(face.analytic_surf.half_angle)
            var sa = sin(face.analytic_surf.half_angle)
            if vr <= 1.0e-9 or abs(ca) <= 1.0e-9:
                continue
            var rhs = (sa * vz) / (ca * vr)
            if abs(rhs) >= 1.0 - 1.0e-9:
                continue
            var phi = atan2(vy, vx)
            var delta = acos(clamp_f64(rhs, -1.0, 1.0))
            var roots = Array[Float64, 2](fill=0.0)
            roots[0] = phi + delta
            roots[1] = phi - delta
            for ri in range(2):
                for k_shift in range(-2, 3):
                    var u_sol = roots[ri] + Float64(k_shift) * GEOM_TAU
                    if u_sol < u0 - 1.0e-5 or u_sol > u1 + 1.0e-5:
                        continue
                    var u_clamped = clamp_f64(u_sol, u0, u1)
                    var segs = _clip_const_u_line_to_face(face, u_clamped, u0, u1, v0, v1)
                    for si in range(len(segs)):
                        var p0 = face.eval_point(u_clamped, segs[si][0])
                        var p1 = face.eval_point(u_clamped, segs[si][1])
                        var dup = False
                        for dk in range(len(seen_a)):
                            if (
                                (vec3d_dist(p0, seen_a[dk]) < 1.0e-4 and vec3d_dist(p1, seen_b[dk]) < 1.0e-4)
                                or (vec3d_dist(p0, seen_b[dk]) < 1.0e-4 and vec3d_dist(p1, seen_a[dk]) < 1.0e-4)
                            ):
                                var eidx = seen_edge_idx[dk]
                                if cand_edges[eidx].face_b < 0 and cand_edges[eidx].face_a != fi:
                                    cand_edges[eidx].face_b = fi
                                dup = True
                                break
                        if dup:
                            continue
                        if _project_3d_segment_to_edge(p0, p1, rx, ux, fwd, HLR_EDGE_SILHOUETTE, fi, -1, cand_edges):
                            seen_a.append(p0)
                            seen_b.append(p1)
                            seen_edge_idx.append(len(cand_edges) - 1)
                            sil_curves += 1
            continue

        # 3. SURFACE_SPHERE: exact analytical great circle perpendicular to V (`dot(P - C, V) == 0`)
        if not face.use_nurbs and face.analytic_surf.kind == SURFACE_SPHERE:
            var center = face.analytic_surf.frame.origin
            var rad = face.analytic_surf.radius
            var sil_frame = Frame3d.from_origin_z(center, eye_dir)
            var e1 = sil_frame.x_dir
            var e2 = sil_frame.y_dir
            var n_steps = 96
            var u_mid_dom = 0.5 * (u0 + u1)
            var in_arc = False
            var arc_emitted = 0
            var face_arcs = 0
            var first_inside = False
            var last_inside = False

            for k in range(n_steps):
                var th0 = GEOM_TAU * (Float64(k) / Float64(n_steps))
                var th1 = GEOM_TAU * (Float64(k + 1) / Float64(n_steps))
                var thm = 0.5 * (th0 + th1)
                var p0 = center + (e1 * cos(th0) + e2 * sin(th0)) * rad
                var p1 = center + (e1 * cos(th1) + e2 * sin(th1)) * rad
                var pm = center + (e1 * cos(thm) + e2 * sin(thm)) * rad

                var uvm = face.analytic_surf.project(pm)
                while uvm.u - u_mid_dom > GEOM_PI:
                    uvm.u -= GEOM_TAU
                while uvm.u - u_mid_dom < -GEOM_PI:
                    uvm.u += GEOM_TAU

                var inside = (
                    uvm.u >= u0 - 1.0e-5
                    and uvm.u <= u1 + 1.0e-5
                    and uvm.v >= v0 - 1.0e-5
                    and uvm.v <= v1 + 1.0e-5
                )
                if inside:
                    var u_chk = clamp_f64(uvm.u, u0 + 1.0e-4 * (u1 - u0), u1 - 1.0e-4 * (u1 - u0))
                    var v_chk = clamp_f64(uvm.v, v0 + 1.0e-4 * (v1 - v0), v1 - 1.0e-4 * (v1 - v0))
                    inside = face.contains_uv(Vec2d(u_chk, v_chk), 16)

                if k == 0:
                    first_inside = inside
                if k == n_steps - 1:
                    last_inside = inside

                if inside:
                    if not in_arc:
                        in_arc = True
                        arc_emitted = 0
                    if _project_3d_segment_to_edge(p0, p1, rx, ux, fwd, HLR_EDGE_SILHOUETTE, fi, -1, cand_edges):
                        arc_emitted += 1
                else:
                    if in_arc and arc_emitted > 0:
                        face_arcs += 1
                    in_arc = False
                    arc_emitted = 0

            if in_arc and arc_emitted > 0:
                face_arcs += 1
            if first_inside and last_inside and face_arcs > 1:
                face_arcs -= 1
            sil_curves += face_arcs
            continue

        # 4. SURFACE_TORUS & SURFACE_NURBS: adaptive >=36x36 grid marching + Newton refinement + exact UV clipping
        var nu: Int
        var nv: Int
        if face.use_nurbs:
            var spans_u = 1
            for ki in range(1, len(face.nurbs_surf.knots_u)):
                if face.nurbs_surf.knots_u[ki] - face.nurbs_surf.knots_u[ki - 1] > 1.0e-9:
                    spans_u += 1
            var spans_v = 1
            for ki in range(1, len(face.nurbs_surf.knots_v)):
                if face.nurbs_surf.knots_v[ki] - face.nurbs_surf.knots_v[ki - 1] > 1.0e-9:
                    spans_v += 1
            nu = max(36, min(128, max(spans_u * 8, face.nurbs_surf.num_u * 4)))
            nv = max(36, min(128, max(spans_v * 8, face.nurbs_surf.num_v * 4)))
        else:
            nu = max(36, min(72, Int((u1 - u0) * 12.0) + 1))
            nv = max(36, min(72, Int((v1 - v0) * 12.0) + 1))

        var loops_polys = List[List[Vec2d]]()
        loops_polys.append(face.outer_loop.sample_polygon(32))
        for hi in range(len(face.inner_loops)):
            loops_polys.append(face.inner_loops[hi].sample_polygon(32))

        var fvals = List[Float64](length=(nu + 1) * (nv + 1), fill=0.0)
        for iu in range(nu + 1):
            var u = u0 + (u1 - u0) * (Float64(iu) / Float64(nu))
            for iv in range(nv + 1):
                var v = v0 + (v1 - v0) * (Float64(iv) / Float64(nv))
                fvals[iu * (nv + 1) + iv] = face.eval_d2(u, v).normal.dot(eye_dir)

        var cell_segs = 0
        for iu in range(nu):
            var ua = u0 + (u1 - u0) * (Float64(iu) / Float64(nu))
            var ub = u0 + (u1 - u0) * (Float64(iu + 1) / Float64(nu))
            for iv in range(nv):
                var va = v0 + (v1 - v0) * (Float64(iv) / Float64(nv))
                var vb = v0 + (v1 - v0) * (Float64(iv + 1) / Float64(nv))

                var f00 = fvals[iu * (nv + 1) + iv]
                var f10 = fvals[(iu + 1) * (nv + 1) + iv]
                var f11 = fvals[(iu + 1) * (nv + 1) + (iv + 1)]
                var f01 = fvals[iu * (nv + 1) + (iv + 1)]

                var cross_uv = List[Vec2d]()
                if (f00 <= 0.0 and f10 > 0.0) or (f00 > 0.0 and f10 <= 0.0):
                    cross_uv.append(_refine_sil_root_1d(face, eye_dir, Vec2d(ua, va), Vec2d(ub, va), f00, f10))
                if (f10 <= 0.0 and f11 > 0.0) or (f10 > 0.0 and f11 <= 0.0):
                    cross_uv.append(_refine_sil_root_1d(face, eye_dir, Vec2d(ub, va), Vec2d(ub, vb), f10, f11))
                if (f11 <= 0.0 and f01 > 0.0) or (f11 > 0.0 and f01 <= 0.0):
                    cross_uv.append(_refine_sil_root_1d(face, eye_dir, Vec2d(ub, vb), Vec2d(ua, vb), f11, f01))
                if (f01 <= 0.0 and f00 > 0.0) or (f01 > 0.0 and f00 <= 0.0):
                    cross_uv.append(_refine_sil_root_1d(face, eye_dir, Vec2d(ua, vb), Vec2d(ua, va), f01, f00))

                if len(cross_uv) == 2:
                    var ca = _refine_sil_newton_2d(face, eye_dir, cross_uv[0], u0, u1, v0, v1)
                    var cb = _refine_sil_newton_2d(face, eye_dir, cross_uv[1], u0, u1, v0, v1)
                    var clipped = _clip_uv_segment_to_face_loops(loops_polys, ca, cb)
                    for ck in range(len(clipped)):
                        var p0 = face.eval_point(clipped[ck][0].u, clipped[ck][0].v)
                        var p1 = face.eval_point(clipped[ck][1].u, clipped[ck][1].v)
                        if _project_3d_segment_to_edge(p0, p1, rx, ux, fwd, HLR_EDGE_SILHOUETTE, fi, -1, cand_edges):
                            cell_segs += 1
                elif len(cross_uv) == 4:
                    var c0 = _refine_sil_newton_2d(face, eye_dir, cross_uv[0], u0, u1, v0, v1)
                    var c1 = _refine_sil_newton_2d(face, eye_dir, cross_uv[1], u0, u1, v0, v1)
                    var c2 = _refine_sil_newton_2d(face, eye_dir, cross_uv[2], u0, u1, v0, v1)
                    var c3 = _refine_sil_newton_2d(face, eye_dir, cross_uv[3], u0, u1, v0, v1)
                    var f_ctr = face.eval_d2(0.5 * (ua + ub), 0.5 * (va + vb)).normal.dot(eye_dir)
                    var same_diag = (f00 > 0.0 and f_ctr > 0.0) or (f00 <= 0.0 and f_ctr <= 0.0)
                    var pa0 = c0
                    var pb0 = c1 if same_diag else c3
                    var pa1 = c2
                    var pb1 = c3 if same_diag else c1
                    var clip0 = _clip_uv_segment_to_face_loops(loops_polys, pa0, pb0)
                    for ck in range(len(clip0)):
                        var p0 = face.eval_point(clip0[ck][0].u, clip0[ck][0].v)
                        var p1 = face.eval_point(clip0[ck][1].u, clip0[ck][1].v)
                        if _project_3d_segment_to_edge(p0, p1, rx, ux, fwd, HLR_EDGE_SILHOUETTE, fi, -1, cand_edges):
                            cell_segs += 1
                    var clip1 = _clip_uv_segment_to_face_loops(loops_polys, pa1, pb1)
                    for ck in range(len(clip1)):
                        var p2 = face.eval_point(clip1[ck][0].u, clip1[ck][0].v)
                        var p3 = face.eval_point(clip1[ck][1].u, clip1[ck][1].v)
                        if _project_3d_segment_to_edge(p2, p3, rx, ux, fwd, HLR_EDGE_SILHOUETTE, fi, -1, cand_edges):
                            cell_segs += 1
        if cell_segs > 0:
            sil_curves += 1

    return sil_curves


def _extract_brep_boundary_edges(
    solid: TrimmedBRepSolid,
    rx: Vec3d,
    ux: Vec3d,
    fwd: Vec3d,
    crease_angle_deg: Float64,
    mut cand_edges: List[_ProjEdge],
) -> Int:
    """Sample sharp B-Rep topological crease & boundary coedges smoothly into projected segments."""
    var n_edges = len(solid.edges)
    var edge_faces = List[List[Int]]()
    var edge_mid_uv = List[List[Vec2d]]()
    for _ in range(n_edges):
        edge_faces.append(List[Int]())
        edge_mid_uv.append(List[Vec2d]())

    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        for ci in range(len(f.outer_loop.coedges)):
            ref ce = f.outer_loop.coedges[ci]
            var eid = ce.edge_id
            if eid >= 0 and eid < n_edges:
                var dup = False
                for k in range(len(edge_faces[eid])):
                    if edge_faces[eid][k] == fi:
                        dup = True
                        break
                if not dup:
                    edge_faces[eid].append(fi)
                    edge_mid_uv[eid].append(ce.pcurve.eval(0.5 * (ce.t0 + ce.t1)))
        for hi in range(len(f.inner_loops)):
            for ci in range(len(f.inner_loops[hi].coedges)):
                ref ce = f.inner_loops[hi].coedges[ci]
                var eid = ce.edge_id
                if eid >= 0 and eid < n_edges:
                    var dup = False
                    for k in range(len(edge_faces[eid])):
                        if edge_faces[eid][k] == fi:
                            dup = True
                            break
                    if not dup:
                        edge_faces[eid].append(fi)
                        edge_mid_uv[eid].append(ce.pcurve.eval(0.5 * (ce.t0 + ce.t1)))

    var cos_crease = cos(crease_angle_deg * _HLR_PI / 180.0)
    var boundary_curves = 0

    for eid in range(n_edges):
        ref e = solid.edges[eid]
        if e.is_degenerate:
            continue
        var nf_inc = len(edge_faces[eid])
        if nf_inc == 0:
            continue

        var fa = edge_faces[eid][0]
        var fb = edge_faces[eid][1] if nf_inc > 1 else -1
        var keep = False
        var ekind = HLR_EDGE_CREASE

        if nf_inc == 1:
            keep = True
            ekind = HLR_EDGE_BOUNDARY
        elif nf_inc == 2:
            var uv_a = edge_mid_uv[eid][0]
            var uv_b = edge_mid_uv[eid][1]
            var n1 = solid.faces[fa].eval_d2(uv_a.u, uv_a.v).normal
            var n2 = solid.faces[fb].eval_d2(uv_b.u, uv_b.v).normal
            var cos_dih = n1.dot(n2)
            # Keep sharp creases; skip smooth C1/G1 internal partition seams (e.g. half-cyl / sphere lunes)
            if cos_dih < cos_crease:
                keep = True
                ekind = HLR_EDGE_CREASE
        else:
            keep = True
            ekind = HLR_EDGE_CREASE

        if not keep:
            continue

        var is_line = e.curve_3d.degree == 1 and len(e.curve_3d.ctrl_pts) == 2
        var n_segs = 1 if is_line else 24
        var emitted = 0
        for s in range(n_segs):
            var t0 = e.t0 + (e.t1 - e.t0) * (Float64(s) / Float64(n_segs))
            var t1 = e.t0 + (e.t1 - e.t0) * (Float64(s + 1) / Float64(n_segs))
            var p0 = e.curve_3d.eval_point(t0)
            var p1 = e.curve_3d.eval_point(t1)
            if _project_3d_segment_to_edge(p0, p1, rx, ux, fwd, ekind, fa, fb, cand_edges):
                emitted += 1
        if emitted > 0:
            boundary_curves += 1

    return boundary_curves


def _tessellate_solid_with_face_ids(
    solid: TrimmedBRepSolid,
    chord_tol: Float64,
    rx: Vec3d,
    ux: Vec3d,
    fwd: Vec3d,
) -> List[_ProjTri]:
    """Tessellate each `TrimmedFace` cleanly so every `_ProjTri` carries its exact owning B-Rep `face_id`."""
    var proj_tris = List[_ProjTri]()
    var n_edges = len(solid.edges)
    var n_verts = len(solid.vertices)

    for fi in range(len(solid.faces)):
        var fsolid = TrimmedBRepSolid()
        var vmap = Dict[Int, Int]()
        var emap = Dict[Int, Int]()
        var fcopy = solid.faces[fi].copy()

        # Map outer loop edges & vertices
        for ci in range(len(fcopy.outer_loop.coedges)):
            var old_eid = fcopy.outer_loop.coedges[ci].edge_id
            if old_eid < 0 or old_eid >= n_edges:
                continue
            var mapped = emap.get(old_eid)
            if mapped:
                fcopy.outer_loop.coedges[ci].edge_id = mapped.value()
            else:
                ref e = solid.edges[old_eid]
                var nv0: Int
                var vm0 = vmap.get(e.v0)
                if vm0:
                    nv0 = vm0.value()
                else:
                    nv0 = len(fsolid.vertices)
                    fsolid.vertices.append(solid.vertices[e.v0] if (e.v0 >= 0 and e.v0 < n_verts) else Vec3d(0.0, 0.0, 0.0))
                    vmap[e.v0] = nv0
                var nv1: Int
                var vm1 = vmap.get(e.v1)
                if vm1:
                    nv1 = vm1.value()
                else:
                    nv1 = len(fsolid.vertices)
                    fsolid.vertices.append(solid.vertices[e.v1] if (e.v1 >= 0 and e.v1 < n_verts) else Vec3d(0.0, 0.0, 0.0))
                    vmap[e.v1] = nv1
                var new_eid = fsolid.add_edge(nv0, nv1, e.curve_3d, e.is_degenerate)
                fsolid.edges[new_eid].t0 = e.t0
                fsolid.edges[new_eid].t1 = e.t1
                emap[old_eid] = new_eid
                fcopy.outer_loop.coedges[ci].edge_id = new_eid

        # Map inner hole loop edges & vertices
        for hi in range(len(fcopy.inner_loops)):
            for ci in range(len(fcopy.inner_loops[hi].coedges)):
                var old_eid = fcopy.inner_loops[hi].coedges[ci].edge_id
                if old_eid < 0 or old_eid >= n_edges:
                    continue
                var mapped = emap.get(old_eid)
                if mapped:
                    fcopy.inner_loops[hi].coedges[ci].edge_id = mapped.value()
                else:
                    ref e = solid.edges[old_eid]
                    var nv0: Int
                    var vm0 = vmap.get(e.v0)
                    if vm0:
                        nv0 = vm0.value()
                    else:
                        nv0 = len(fsolid.vertices)
                        fsolid.vertices.append(solid.vertices[e.v0] if (e.v0 >= 0 and e.v0 < n_verts) else Vec3d(0.0, 0.0, 0.0))
                        vmap[e.v0] = nv0
                    var nv1: Int
                    var vm1 = vmap.get(e.v1)
                    if vm1:
                        nv1 = vm1.value()
                    else:
                        nv1 = len(fsolid.vertices)
                        fsolid.vertices.append(solid.vertices[e.v1] if (e.v1 >= 0 and e.v1 < n_verts) else Vec3d(0.0, 0.0, 0.0))
                        vmap[e.v1] = nv1
                    var new_eid = fsolid.add_edge(nv0, nv1, e.curve_3d, e.is_degenerate)
                    fsolid.edges[new_eid].t0 = e.t0
                    fsolid.edges[new_eid].t1 = e.t1
                    emap[old_eid] = new_eid
                    fcopy.inner_loops[hi].coedges[ci].edge_id = new_eid

        fsolid.faces.append(fcopy^)
        var fmesh = tessellate_trimmed_brep_watertight(fsolid, chord_tol)
        for t in range(fmesh.triangle_count):
            var i0 = fmesh.indices[t * 3 + 0]
            var i1 = fmesh.indices[t * 3 + 1]
            var i2 = fmesh.indices[t * 3 + 2]
            var pa = fmesh.positions[i0]
            var pb = fmesh.positions[i1]
            var pc = fmesh.positions[i2]
            var au = pa.dot(rx); var av = pa.dot(ux); var az = pa.dot(fwd)
            var bu = pb.dot(rx); var bv = pb.dot(ux); var bz = pb.dot(fwd)
            var cu = pc.dot(rx); var cv = pc.dot(ux); var cz = pc.dot(fwd)
            var denom = (bu - au) * (cv - av) - (bv - av) * (cu - au)
            if abs(denom) < 1.0e-12:
                continue
            proj_tris.append(
                _ProjTri(
                    au,
                    av,
                    az,
                    bu,
                    bv,
                    bz,
                    cu,
                    cv,
                    cz,
                    1.0 / denom,
                    min(au, min(bu, cu)),
                    max(au, max(bu, cu)),
                    min(av, min(bv, cv)),
                    max(av, max(bv, cv)),
                    fi,
                )
            )
    return proj_tris^


def _is_occluded_by_indexed_tris(
    tris: List[_ProjTri],
    tri_indices: List[Int],
    use_all: Bool,
    u_mid: Float64,
    v_mid: Float64,
    z_mid: Float64,
    z_tol: Float64,
    skip_face_a: Int = -1,
    skip_face_b: Int = -1,
) -> Bool:
    """Float64 ray-triangle depth test restricted to GPU-broadphase-culled overlapping triangles.

    Skips triangles belonging to incident faces `(skip_face_a, skip_face_b)` so grazing
    silhouettes and curved fillets never self-occlude, while keeping `z_tol` razor-tight.
    """
    var n_check = len(tris) if use_all else len(tri_indices)
    for k in range(n_check):
        var ti = k if use_all else tri_indices[k]
        ref tri = tris[ti]
        if (skip_face_a >= 0 and tri.face_idx == skip_face_a) or (
            skip_face_b >= 0 and tri.face_idx == skip_face_b
        ):
            continue
        if (
            u_mid < tri.min_u - 1.0e-7
            or u_mid > tri.max_u + 1.0e-7
            or v_mid < tri.min_v - 1.0e-7
            or v_mid > tri.max_v + 1.0e-7
        ):
            continue
        var dbu = tri.bu - tri.au
        var dbv = tri.bv - tri.av
        var dcu = tri.cu - tri.au
        var dcv = tri.cv - tri.av
        var pu = u_mid - tri.au
        var pv = v_mid - tri.av
        var w1 = (pu * dcv - pv * dcu) * tri.inv_denom
        if w1 < -1.0e-6 or w1 > 1.0 + 1.0e-6:
            continue
        var w2 = (dbu * pv - dbv * pu) * tri.inv_denom
        if w2 < -1.0e-6 or w1 + w2 > 1.0 + 1.0e-6:
            continue
        var w0 = 1.0 - w1 - w2
        if w0 >= -1.0e-6:
            var z_face = w0 * tri.az + w1 * tri.bz + w2 * tri.cz
            if z_face < z_mid - z_tol:
                return True
    return False


def _render_curved_hlr_iso_svg(
    proj: HlrResult,
    solid: TrimmedBRepSolid,
    analytic_silhouettes: Int,
    boundary_curves: Int,
    title: String,
) -> String:
    """Render a crisp 1200x900 ISO SVG blueprint for a curved `TrimmedBRepSolid` HLR view."""
    var dx_mm = (solid.aabb_max.x - solid.aabb_min.x) * 1000.0
    var dy_mm = (solid.aabb_max.y - solid.aabb_min.y) * 1000.0
    var dz_mm = (solid.aabb_max.z - solid.aabb_min.z) * 1000.0

    var span_u = max(proj.u_max - proj.u_min, 1.0e-5)
    var span_v = max(proj.v_max - proj.v_min, 1.0e-5)
    var scale = min(860.0 / span_u, 580.0 / span_v)

    var svg = String("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
    svg += "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1200\" height=\"900\" viewBox=\"0 0 1200 900\">\n"
    svg += "  <rect x=\"0\" y=\"0\" width=\"1200\" height=\"900\" fill=\"#ffffff\" />\n"
    svg += "  <rect x=\"18\" y=\"18\" width=\"1164\" height=\"864\" fill=\"none\" stroke=\"#111827\" stroke-width=\"2.2\" />\n"
    svg += "  <rect x=\"26\" y=\"26\" width=\"1148\" height=\"848\" fill=\"none\" stroke=\"#374151\" stroke-width=\"0.9\" />\n"

    svg += _render_svg_view(proj, 570.0, 410.0, scale, "EXACT ANALYTIC CURVED HLR", True)

    svg += "  <g id=\"title_block\">\n"
    svg += "    <rect x=\"740\" y=\"754\" width=\"434\" height=\"120\" fill=\"#f9fafb\" stroke=\"#111827\" stroke-width=\"1.6\" />\n"
    svg += "    <line x1=\"740\" y1=\"796\" x2=\"1174\" y2=\"796\" stroke=\"#111827\" stroke-width=\"1.0\" />\n"
    svg += "    <line x1=\"740\" y1=\"834\" x2=\"1174\" y2=\"834\" stroke=\"#111827\" stroke-width=\"1.0\" />\n"
    svg += "    <line x1=\"980\" y1=\"796\" x2=\"980\" y2=\"874\" stroke=\"#111827\" stroke-width=\"1.0\" />\n"
    svg += (
        "    <text x=\"754\" y=\"781\" font-family=\"monospace\" font-size=\"15\" font-weight=\"bold\" fill=\"#111827\">"
        + _xml_escape(title)
        + "</text>\n"
    )
    svg += (
        "    <text x=\"754\" y=\"820\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "ENVELOPE: "
        + _fmt_f64_2(dx_mm)
        + " x "
        + _fmt_f64_2(dy_mm)
        + " x "
        + _fmt_f64_2(dz_mm)
        + " mm</text>\n"
    )
    svg += (
        "    <text x=\"992\" y=\"820\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "SIL: "
        + String(analytic_silhouettes)
        + "  BND: "
        + String(boundary_curves)
        + "</text>\n"
    )
    svg += (
        "    <text x=\"754\" y=\"858\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "PROJECTION: ISO ANALYTIC HLR</text>\n"
    )
    svg += (
        "    <text x=\"992\" y=\"858\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "VIS: "
        + String(proj.visible_edges)
        + "  HID: "
        + String(proj.hidden_edges)
        + "</text>\n"
    )
    svg += "  </g>\n"
    svg += "</svg>\n"
    return svg^


def compute_curved_hlr_v6(
    solid: TrimmedBRepSolid,
    view_dir: Vec3,
    title: String = "Flint Curved HLR",
    up_dir: Vec3 = Vec3(0.0, 1.0, 0.0),
) -> CurvedHlrResult:
    """Compute exact analytic `N(u,v) · V = 0` Curved HLR directly on a `TrimmedBRepSolid`.

    Extracts exact analytic silhouette curves (`Cylinder`, `Sphere`, `Cone`, `Torus`, `NURBS`)
    clipped to face UV trim domains plus smooth 3D B-Rep boundary coedges, uses MAX 26.8 GPU
    `broadphase_aabb_pairs_gpu` for 2D edge-vs-edge & edge-vs-triangle overlap culling, splits
    edges at occlusion crossings into visible/hidden segments, and emits ISO SVG.
    """
    var res = CurvedHlrResult()
    var up_d = Vec3d.from_vec3(up_dir)
    var basis = _build_view_basis(Vec3d.from_vec3(view_dir), up_d)
    var eye_dir = basis[0]
    var rx = basis[1]
    var ux = basis[2]
    var fwd = basis[3]

    res.hlr.view_dir = eye_dir
    res.hlr.up_dir = up_d
    res.hlr.right_axis = rx
    res.hlr.up_axis = ux
    res.hlr.forward_axis = fwd

    if len(solid.faces) == 0:
        res.svg = _render_curved_hlr_iso_svg(res.hlr, solid, 0, 0, title)
        return res^

    # 1. Extract exact analytic silhouette curves N(u,v)·V = 0 & sharp B-Rep boundary curves
    var cand_edges = List[_ProjEdge]()
    var sil_curves = _extract_analytic_silhouettes(solid, eye_dir, rx, ux, fwd, cand_edges)
    var bnd_curves = _extract_brep_boundary_edges(solid, rx, ux, fwd, 25.0, cand_edges)
    res.analytic_silhouette_curves = sil_curves
    res.boundary_curves = bnd_curves
    res.hlr.silhouette_edges = sil_curves
    res.hlr.crease_edges = bnd_curves

    # 2. Per-face tessellation preserving exact B-Rep `face_id` on every `_ProjTri`
    var diag = (solid.aabb_max - solid.aabb_min).length()
    var chord_tol = max(1.0e-4, min(0.004, diag * 0.0015))
    var proj_tris = _tessellate_solid_with_face_ids(solid, chord_tol, rx, ux, fwd)

    var n_cand = len(cand_edges)
    var n_tris = len(proj_tris)
    if n_cand == 0:
        res.svg = _render_curved_hlr_iso_svg(res.hlr, solid, sil_curves, bnd_curves, title)
        return res^

    # 3. MAX 26.8 GPU Morton LBVH broadphase AABB overlap culling (edges vs edges & edges vs triangles)
    var n_total = n_cand + n_tris
    var aabbs = List[Float32](capacity=n_total * 6)
    var pad_f32 = Float32(max(1.0e-4, diag * 1.0e-4))
    for i in range(n_cand):
        ref e = cand_edges[i]
        aabbs.append(Float32(e.min_u) - pad_f32)
        aabbs.append(Float32(e.min_v) - pad_f32)
        aabbs.append(Float32(0.0))
        aabbs.append(Float32(e.max_u) + pad_f32)
        aabbs.append(Float32(e.max_v) + pad_f32)
        aabbs.append(Float32(1.0))
    for t in range(n_tris):
        ref tr = proj_tris[t]
        aabbs.append(Float32(tr.min_u) - pad_f32)
        aabbs.append(Float32(tr.min_v) - pad_f32)
        aabbs.append(Float32(0.0))
        aabbs.append(Float32(tr.max_u) + pad_f32)
        aabbs.append(Float32(tr.max_v) + pad_f32)
        aabbs.append(Float32(1.0))

    var max_per_box = max(256, min(1024, n_total))
    var edge_edge_adj = List[List[Int]]()
    var edge_tri_adj = List[List[Int]]()
    var edge_overflow = List[Bool](length=n_cand, fill=False)
    for _ in range(n_cand):
        edge_edge_adj.append(List[Int]())
        edge_tri_adj.append(List[Int]())

    var bp_ok: Bool
    var used_gpu: Bool
    try:
        var bp = broadphase_aabb_pairs_gpu(aabbs, n_total, max_per_box, False)
        used_gpu = bp[0]
        var flat_pairs = bp[2].copy()
        var pair_counts = List[Int](length=n_total, fill=0)
        var pidx = 0
        while pidx + 1 < len(flat_pairs):
            var a = Int(flat_pairs[pidx])
            var b = Int(flat_pairs[pidx + 1])
            if a >= 0 and a < n_total:
                pair_counts[a] += 1
            if a < n_cand and b < n_cand:
                edge_edge_adj[a].append(b)
                edge_edge_adj[b].append(a)
            elif a < n_cand and b >= n_cand:
                edge_tri_adj[a].append(b - n_cand)
            elif b < n_cand and a >= n_cand:
                edge_tri_adj[b].append(a - n_cand)
            pidx += 2
        var pad_f64 = Float64(pad_f32)
        for a in range(n_cand):
            if pair_counts[a] >= max_per_box:
                edge_overflow[a] = True
                # Symmetric overflow propagation: any overlapping edge b > a or recorded partner b
                # may have missed (a, b) when box a capped at max_per_box.
                ref ea = cand_edges[a]
                for b in range(a + 1, n_cand):
                    ref eb = cand_edges[b]
                    if not (
                        ea.max_u + pad_f64 < eb.min_u - pad_f64
                        or ea.min_u - pad_f64 > eb.max_u + pad_f64
                        or ea.max_v + pad_f64 < eb.min_v - pad_f64
                        or ea.min_v - pad_f64 > eb.max_v + pad_f64
                    ):
                        edge_overflow[b] = True
                for k in range(len(edge_edge_adj[a])):
                    var b = edge_edge_adj[a][k]
                    if b >= 0 and b < n_cand:
                        edge_overflow[b] = True
        bp_ok = True
    except:
        bp_ok = False
        used_gpu = False

    res.used_gpu_broadphase = used_gpu

    # 4. Split each projected edge at 2D crossings & test depth visibility with face-ID skipping & tight z_tol
    var z_tol = max(1.0e-7, 1.0e-5 * max(diag, 1.0e-3))
    var has_bounds = False

    for i in range(n_cand):
        ref ei = cand_edges[i]
        var ts = List[Float64]()
        ts.append(0.0)
        ts.append(1.0)

        var dx1 = ei.u1 - ei.u0
        var dy1 = ei.v1 - ei.v0
        var len1_sq = dx1 * dx1 + dy1 * dy1
        var len1 = sqrt(len1_sq)

        var use_full_scan = (not bp_ok) or edge_overflow[i]
        var n_nbrs = n_cand if use_full_scan else len(edge_edge_adj[i])
        for ni in range(n_nbrs):
            var j = ni if use_full_scan else edge_edge_adj[i][ni]
            if i == j:
                continue
            ref ej = cand_edges[j]
            if (
                ei.max_u < ej.min_u - 1.0e-7
                or ei.min_u > ej.max_u + 1.0e-7
                or ei.max_v < ej.min_v - 1.0e-7
                or ei.min_v > ej.max_v + 1.0e-7
            ):
                continue
            var dx2 = ej.u1 - ej.u0
            var dy2 = ej.v1 - ej.v0
            var denom = dx1 * dy2 - dy1 * dx2
            var ru = ej.u0 - ei.u0
            var rv = ej.v0 - ei.v0
            if abs(denom) > 1.0e-12:
                var t = (ru * dy2 - rv * dx2) / denom
                var s = (ru * dy1 - rv * dx1) / denom
                if t > 1.0e-6 and t < 1.0 - 1.0e-6 and s >= -1.0e-6 and s <= 1.0 + 1.0e-6:
                    ts.append(t)
            elif len1 > 1.0e-12:
                var cross_dist = abs(ru * dy1 - rv * dx1) / len1
                if cross_dist < 1.0e-7:
                    var t_c = (ru * dx1 + rv * dy1) / len1_sq
                    var t_d = ((ej.u1 - ei.u0) * dx1 + (ej.v1 - ei.v0) * dy1) / len1_sq
                    if t_c > 1.0e-6 and t_c < 1.0 - 1.0e-6:
                        ts.append(t_c)
                    if t_d > 1.0e-6 and t_d < 1.0 - 1.0e-6:
                        ts.append(t_d)

        # Add gentle uniform subdivision on long segments so tangent silhouette transitions are crisp
        var min_sub = max(2, min(12, Int(len1 / max(diag * 0.08, 1.0e-4)) + 1))
        for si in range(1, min_sub):
            ts.append(Float64(si) / Float64(min_sub))

        _sort_f64_inplace(ts)
        var unique_ts = List[Float64]()
        unique_ts.append(ts[0])
        for k in range(1, len(ts)):
            if ts[k] - unique_ts[len(unique_ts) - 1] > 1.0e-6:
                unique_ts.append(ts[k])

        var run_active = False
        var run_t0 = 0.0
        var run_t1 = 0.0
        var run_vis = HLR_VISIBLE

        for k in range(len(unique_ts) - 1):
            var ta = unique_ts[k]
            var tb = unique_ts[k + 1]
            if tb - ta < 1.0e-7:
                continue
            var tm = 0.5 * (ta + tb)
            var um = ei.u0 + tm * dx1
            var vm = ei.v0 + tm * dy1
            var zm = ei.z0 + tm * (ei.z1 - ei.z0)

            var occ = _is_occluded_by_indexed_tris(
                proj_tris, edge_tri_adj[i], use_full_scan, um, vm, zm, z_tol, ei.face_a, ei.face_b
            )
            var vis = HLR_HIDDEN if occ else HLR_VISIBLE

            if not run_active:
                run_active = True
                run_t0 = ta
                run_t1 = tb
                run_vis = vis
            elif vis == run_vis:
                run_t1 = tb
            else:
                var su0 = ei.u0 + run_t0 * dx1
                var sv0 = ei.v0 + run_t0 * dy1
                var sz0 = ei.z0 + run_t0 * (ei.z1 - ei.z0)
                var su1 = ei.u0 + run_t1 * dx1
                var sv1 = ei.v0 + run_t1 * dy1
                var sz1 = ei.z0 + run_t1 * (ei.z1 - ei.z0)
                res.hlr.segments.append(
                    HlrSegment2D(su0, sv0, sz0, su1, sv1, sz1, run_vis, ei.edge_kind, ei.face_a, ei.face_b)
                )
                if run_vis == HLR_VISIBLE:
                    res.hlr.visible_segs += 1
                else:
                    res.hlr.hidden_segs += 1
                if not has_bounds:
                    res.hlr.u_min = min(su0, su1); res.hlr.u_max = max(su0, su1)
                    res.hlr.v_min = min(sv0, sv1); res.hlr.v_max = max(sv0, sv1)
                    has_bounds = True
                else:
                    res.hlr.u_min = min(res.hlr.u_min, min(su0, su1))
                    res.hlr.u_max = max(res.hlr.u_max, max(su0, su1))
                    res.hlr.v_min = min(res.hlr.v_min, min(sv0, sv1))
                    res.hlr.v_max = max(res.hlr.v_max, max(sv0, sv1))
                run_t0 = ta
                run_t1 = tb
                run_vis = vis

        if run_active and (run_t1 - run_t0) >= 1.0e-7:
            var su0 = ei.u0 + run_t0 * dx1
            var sv0 = ei.v0 + run_t0 * dy1
            var sz0 = ei.z0 + run_t0 * (ei.z1 - ei.z0)
            var su1 = ei.u0 + run_t1 * dx1
            var sv1 = ei.v0 + run_t1 * dy1
            var sz1 = ei.z0 + run_t1 * (ei.z1 - ei.z0)
            res.hlr.segments.append(
                HlrSegment2D(su0, sv0, sz0, su1, sv1, sz1, run_vis, ei.edge_kind, ei.face_a, ei.face_b)
            )
            if run_vis == HLR_VISIBLE:
                res.hlr.visible_segs += 1
            else:
                res.hlr.hidden_segs += 1
            if not has_bounds:
                res.hlr.u_min = min(su0, su1); res.hlr.u_max = max(su0, su1)
                res.hlr.v_min = min(sv0, sv1); res.hlr.v_max = max(sv0, sv1)
                has_bounds = True
            else:
                res.hlr.u_min = min(res.hlr.u_min, min(su0, su1))
                res.hlr.u_max = max(res.hlr.u_max, max(su0, su1))
                res.hlr.v_min = min(res.hlr.v_min, min(sv0, sv1))
                res.hlr.v_max = max(res.hlr.v_max, max(sv0, sv1))

    res.hlr.visible_edges = res.hlr.visible_segs
    res.hlr.hidden_edges = res.hlr.hidden_segs
    res.svg = _render_curved_hlr_iso_svg(res.hlr, solid, sil_curves, bnd_curves, title)
    return res^


def hlr_project_trimmed_solid(
    solid: TrimmedBRepSolid,
    view_dir: Vec3,
    title: String = "Flint Curved HLR",
    up_dir: Vec3 = Vec3(0.0, 1.0, 0.0),
) -> CurvedHlrResult:
    """Convenience alias for `compute_curved_hlr_v6` on a `TrimmedBRepSolid`."""
    return compute_curved_hlr_v6(solid, view_dir, title, up_dir)


# ============================================================================
# 6. Exact 2D SVG Cubic Bezier Curved HLR Export (`hlr_curved_export_svg_bezier`)
#    Philip Schneider (Graphics Gems I, 1990) Chord-Length Least-Squares Cubic Fitter
# ============================================================================


struct SvgBezierStats(Copyable, Movable):
    """Exact 2D C1 cubic-Bezier SVG export & compression statistics for Curved HLR."""

    var svg: String
    var visible_cubics: Int
    var hidden_cubics: Int
    var visible_lines: Int
    var hidden_lines: Int
    var raw_segments: Int
    var max_fit_error: Float64

    def __init__(out self):
        self.svg = ""
        self.visible_cubics = 0
        self.hidden_cubics = 0
        self.visible_lines = 0
        self.hidden_lines = 0
        self.raw_segments = 0
        self.max_fit_error = 0.0

    def __init__(out self, *, copy: Self):
        self.svg = copy.svg
        self.visible_cubics = copy.visible_cubics
        self.hidden_cubics = copy.hidden_cubics
        self.visible_lines = copy.visible_lines
        self.hidden_lines = copy.hidden_lines
        self.raw_segments = copy.raw_segments
        self.max_fit_error = copy.max_fit_error


@fieldwise_init
struct _CubicBezier2D(Copyable, ImplicitlyCopyable, Movable):
    var p0: Vec2d
    var p1: Vec2d
    var p2: Vec2d
    var p3: Vec2d


@always_inline
def _v2_add(a: Vec2d, b: Vec2d) -> Vec2d:
    return Vec2d(a.u + b.u, a.v + b.v)


@always_inline
def _v2_sub(a: Vec2d, b: Vec2d) -> Vec2d:
    return Vec2d(a.u - b.u, a.v - b.v)


@always_inline
def _v2_scale(a: Vec2d, s: Float64) -> Vec2d:
    return Vec2d(a.u * s, a.v * s)


@always_inline
def _v2_neg(a: Vec2d) -> Vec2d:
    return Vec2d(-a.u, -a.v)


@always_inline
def _v2_dot(a: Vec2d, b: Vec2d) -> Float64:
    return a.u * b.u + a.v * b.v


@always_inline
def _v2_len(a: Vec2d) -> Float64:
    return sqrt(a.u * a.u + a.v * a.v)


@always_inline
def _v2_dist(a: Vec2d, b: Vec2d) -> Float64:
    var du = a.u - b.u
    var dv = a.v - b.v
    return sqrt(du * du + dv * dv)


@always_inline
def _v2_norm(a: Vec2d) -> Vec2d:
    var l = _v2_len(a)
    if l > 1.0e-15:
        return Vec2d(a.u / l, a.v / l)
    return Vec2d(1.0, 0.0)


@always_inline
def _eval_cubic_2d(c: _CubicBezier2D, t: Float64) -> Vec2d:
    var mt = 1.0 - t
    var mt2 = mt * mt
    var t2 = t * t
    var b0 = mt2 * mt
    var b1 = 3.0 * mt2 * t
    var b2 = 3.0 * mt * t2
    var b3 = t2 * t
    return Vec2d(
        b0 * c.p0.u + b1 * c.p1.u + b2 * c.p2.u + b3 * c.p3.u,
        b0 * c.p0.v + b1 * c.p1.v + b2 * c.p2.v + b3 * c.p3.v,
    )


@always_inline
def _eval_cubic_d1(c: _CubicBezier2D, t: Float64) -> Vec2d:
    var mt = 1.0 - t
    var a0 = 3.0 * mt * mt
    var a1 = 6.0 * mt * t
    var a2 = 3.0 * t * t
    var d0 = _v2_sub(c.p1, c.p0)
    var d1 = _v2_sub(c.p2, c.p1)
    var d2 = _v2_sub(c.p3, c.p2)
    return Vec2d(
        a0 * d0.u + a1 * d1.u + a2 * d2.u,
        a0 * d0.v + a1 * d1.v + a2 * d2.v,
    )


@always_inline
def _eval_cubic_d2(c: _CubicBezier2D, t: Float64) -> Vec2d:
    var mt = 1.0 - t
    var e0 = Vec2d(c.p2.u - 2.0 * c.p1.u + c.p0.u, c.p2.v - 2.0 * c.p1.v + c.p0.v)
    var e1 = Vec2d(c.p3.u - 2.0 * c.p2.u + c.p1.u, c.p3.v - 2.0 * c.p2.v + c.p1.v)
    return Vec2d(6.0 * (mt * e0.u + t * e1.u), 6.0 * (mt * e0.v + t * e1.v))


def _fmt_f64_3(v: Float64) -> String:
    """Format a Float64 to 3 decimal places cleanly for SVG Bezier coordinates."""
    if not isfinite(v):
        return "0.000"
    var neg = v < 0.0
    var a = -v if neg else v
    var scaled = Int64(round(a * 1000.0))
    if scaled == 0:
        return "0.000"
    var whole = scaled // Int64(1000)
    var frac = scaled % Int64(1000)
    var frac_str: String
    if frac < 10:
        frac_str = "00" + String(frac)
    elif frac < 100:
        frac_str = "0" + String(frac)
    else:
        frac_str = String(frac)
    var prefix = "-" if neg else ""
    return prefix + String(whole) + "." + frac_str


def _schneider_chord_params(pts: List[Vec2d], first: Int, last: Int) -> List[Float64]:
    var n = last - first + 1
    var u = List[Float64](capacity=n)
    u.append(0.0)
    for i in range(1, n):
        u.append(u[i - 1] + _v2_dist(pts[first + i], pts[first + i - 1]))
    var total = u[n - 1]
    if total > 1.0e-15:
        for i in range(1, n):
            u[i] /= total
    else:
        var denom = Float64(max(1, n - 1))
        for i in range(1, n):
            u[i] = Float64(i) / denom
    u[n - 1] = 1.0
    return u^


def _schneider_left_tangent(pts: List[Vec2d], first: Int, last: Int) -> Vec2d:
    var k = first + 1
    while k <= last:
        var d = _v2_sub(pts[k], pts[first])
        if _v2_len(d) > 1.0e-12:
            return _v2_norm(d)
        k += 1
    return Vec2d(1.0, 0.0)


def _schneider_right_tangent(pts: List[Vec2d], first: Int, last: Int) -> Vec2d:
    var k = last - 1
    while k >= first:
        var d = _v2_sub(pts[k], pts[last])
        if _v2_len(d) > 1.0e-12:
            return _v2_norm(d)
        k -= 1
    return Vec2d(-1.0, 0.0)


def _schneider_center_tangent(pts: List[Vec2d], center: Int) -> Vec2d:
    """Inward unit tangent at `center` pointing from `center+1` toward `center-1`."""
    var v1 = _v2_sub(pts[center - 1], pts[center])
    var v2 = _v2_sub(pts[center], pts[center + 1])
    var sum = Vec2d(0.5 * (v1.u + v2.u), 0.5 * (v1.v + v2.v))
    if _v2_len(sum) > 1.0e-12:
        return _v2_norm(sum)
    if _v2_len(v1) > 1.0e-12:
        return _v2_norm(v1)
    if _v2_len(v2) > 1.0e-12:
        return _v2_norm(v2)
    return Vec2d(1.0, 0.0)


def _schneider_generate_bezier(
    pts: List[Vec2d],
    first: Int,
    last: Int,
    u_prime: List[Float64],
    t_hat1: Vec2d,
    t_hat2: Vec2d,
) -> _CubicBezier2D:
    """Philip Schneider Graphics Gems I least-squares cubic Bezier generator with Wu/Barsky fallback."""
    var p0 = pts[first]
    var p3 = pts[last]
    var n_pts = last - first + 1

    var c00 = 0.0
    var c01 = 0.0
    var c11 = 0.0
    var x0 = 0.0
    var x1 = 0.0

    for i in range(n_pts):
        var t = u_prime[i]
        var mt = 1.0 - t
        var mt2 = mt * mt
        var t2 = t * t
        var b0 = mt2 * mt
        var b1 = 3.0 * mt2 * t
        var b2 = 3.0 * mt * t2
        var b3 = t2 * t

        var a1 = _v2_scale(t_hat1, b1)
        var a2 = _v2_scale(t_hat2, b2)

        c00 += _v2_dot(a1, a1)
        c01 += _v2_dot(a1, a2)
        c11 += _v2_dot(a2, a2)

        var base_u = p0.u * (b0 + b1) + p3.u * (b2 + b3)
        var base_v = p0.v * (b0 + b1) + p3.v * (b2 + b3)
        var tmp = Vec2d(pts[first + i].u - base_u, pts[first + i].v - base_v)
        x0 += _v2_dot(a1, tmp)
        x1 += _v2_dot(a2, tmp)

    var det_c0_c1 = c00 * c11 - c01 * c01
    var det_c0_x = c00 * x1 - c01 * x0
    var det_x_c1 = x0 * c11 - x1 * c01

    var alpha_l = (det_x_c1 / det_c0_c1) if abs(det_c0_c1) > 1.0e-12 else 0.0
    var alpha_r = (det_c0_x / det_c0_c1) if abs(det_c0_c1) > 1.0e-12 else 0.0

    var seg_len = _v2_dist(p0, p3)
    var eps = 1.0e-6 * max(seg_len, 1.0e-6)
    if alpha_l < eps or alpha_r < eps:
        var chord = 0.0
        for i in range(1, n_pts):
            chord += _v2_dist(pts[first + i], pts[first + i - 1])
        var dist_est = (seg_len / 3.0) if seg_len > 1.0e-9 else (chord / 3.0)
        var p1 = _v2_add(p0, _v2_scale(t_hat1, dist_est))
        var p2 = _v2_add(p3, _v2_scale(t_hat2, dist_est))
        return _CubicBezier2D(p0, p1, p2, p3)

    var p1 = _v2_add(p0, _v2_scale(t_hat1, alpha_l))
    var p2 = _v2_add(p3, _v2_scale(t_hat2, alpha_r))
    return _CubicBezier2D(p0, p1, p2, p3)


def _schneider_max_error(
    pts: List[Vec2d],
    first: Int,
    last: Int,
    bez: _CubicBezier2D,
    u: List[Float64],
) -> Tuple[Float64, Int]:
    var max_dist = 0.0
    var split_pt = (first + last) // 2
    for i in range(first + 1, last):
        var p = _eval_cubic_2d(bez, u[i - first])
        var d = _v2_dist(p, pts[i])
        if d > max_dist:
            max_dist = d
            split_pt = i
    return (max_dist, split_pt)


def _schneider_reparameterize(
    pts: List[Vec2d],
    first: Int,
    last: Int,
    u: List[Float64],
    bez: _CubicBezier2D,
) -> List[Float64]:
    var n = last - first + 1
    var u_new = u.copy()
    for i in range(1, n - 1):
        var t = u[i]
        var q0 = _v2_sub(_eval_cubic_2d(bez, t), pts[first + i])
        var q1 = _eval_cubic_d1(bez, t)
        var q2 = _eval_cubic_d2(bez, t)
        var num = _v2_dot(q0, q1)
        var den = _v2_dot(q1, q1) + _v2_dot(q0, q2)
        if abs(den) > 1.0e-12:
            var tn = clamp_f64(t - num / den, 0.0, 1.0)
            u_new[i] = tn
    return u_new^


def _schneider_fit_cubic_rec(
    pts: List[Vec2d],
    first: Int,
    last: Int,
    t_hat1: Vec2d,
    t_hat2: Vec2d,
    tol: Float64,
    depth: Int,
    mut cubics: List[_CubicBezier2D],
    mut global_max_err: Float64,
):
    var n_pts = last - first + 1
    if n_pts <= 1:
        return
    if n_pts == 2:
        var p0 = pts[first]
        var p3 = pts[last]
        var d3 = _v2_dist(p0, p3) / 3.0
        var p1 = _v2_add(p0, _v2_scale(t_hat1, d3))
        var p2 = _v2_add(p3, _v2_scale(t_hat2, d3))
        cubics.append(_CubicBezier2D(p0, p1, p2, p3))
        return

    var u = _schneider_chord_params(pts, first, last)
    var bez = _schneider_generate_bezier(pts, first, last, u, t_hat1, t_hat2)
    var err_res = _schneider_max_error(pts, first, last, bez, u)
    var max_err = err_res[0]
    var split_pt = err_res[1]

    if max_err <= tol:
        cubics.append(bez)
        if max_err > global_max_err:
            global_max_err = max_err
        return

    var iter_err = max(tol * 16.0, 2.0e-2)
    if max_err < iter_err:
        for _ in range(4):
            var u_next = _schneider_reparameterize(pts, first, last, u, bez)
            var bez_next = _schneider_generate_bezier(pts, first, last, u_next, t_hat1, t_hat2)
            var next_res = _schneider_max_error(pts, first, last, bez_next, u_next)
            if next_res[0] < max_err:
                u = u_next^
                bez = bez_next
                max_err = next_res[0]
                split_pt = next_res[1]
            if max_err <= tol:
                cubics.append(bez)
                if max_err > global_max_err:
                    global_max_err = max_err
                return

    if depth >= 20 or last - first <= 1:
        cubics.append(bez)
        if max_err > global_max_err:
            global_max_err = max_err
        return

    if split_pt <= first or split_pt >= last:
        split_pt = (first + last) // 2

    var t_center = _schneider_center_tangent(pts, split_pt)
    _schneider_fit_cubic_rec(
        pts, first, split_pt, t_hat1, t_center, tol, depth + 1, cubics, global_max_err
    )
    _schneider_fit_cubic_rec(
        pts, split_pt, last, _v2_neg(t_center), t_hat2, tol, depth + 1, cubics, global_max_err
    )


def _chain_hlr_segments_smooth(
    segs: List[HlrSegment2D],
    vis_filter: Int,
    join_tol: Float64,
    cos_corner: Float64,
) -> List[List[Vec2d]]:
    """Chain contiguous HLR segments of a single visibility into smooth polylines."""
    var filtered = List[HlrSegment2D]()
    for i in range(len(segs)):
        ref s = segs[i]
        if s.visibility != vis_filter:
            continue
        var d = _v2_dist(Vec2d(s.u0, s.v0), Vec2d(s.u1, s.v1))
        if d > 1.0e-10:
            filtered.append(s)

    var n = len(filtered)
    var used = List[Bool](length=n, fill=False)
    var chains = List[List[Vec2d]]()

    for i in range(n):
        if used[i]:
            continue
        used[i] = True
        var pts = List[Vec2d]()
        pts.append(Vec2d(filtered[i].u0, filtered[i].v0))
        pts.append(Vec2d(filtered[i].u1, filtered[i].v1))

        # Extend forward from tail
        while True:
            var tail = pts[len(pts) - 1]
            var prev = pts[len(pts) - 2]
            var t_tail = _v2_norm(_v2_sub(tail, prev))
            var best_j = -1
            var best_rev = False
            var best_dot = cos_corner - 1.0
            var best_dist = join_tol + 1.0

            for j in range(n):
                if used[j]:
                    continue
                var a = Vec2d(filtered[j].u0, filtered[j].v0)
                var b = Vec2d(filtered[j].u1, filtered[j].v1)
                var da = _v2_dist(tail, a)
                if da <= join_tol:
                    var dir = _v2_norm(_v2_sub(b, a))
                    var dot_v = _v2_dot(t_tail, dir)
                    if dot_v >= cos_corner and (
                        dot_v > best_dot + 1.0e-6 or (abs(dot_v - best_dot) <= 1.0e-6 and da < best_dist)
                    ):
                        best_j = j
                        best_rev = False
                        best_dot = dot_v
                        best_dist = da
                var db = _v2_dist(tail, b)
                if db <= join_tol:
                    var dir = _v2_norm(_v2_sub(a, b))
                    var dot_v = _v2_dot(t_tail, dir)
                    if dot_v >= cos_corner and (
                        dot_v > best_dot + 1.0e-6 or (abs(dot_v - best_dot) <= 1.0e-6 and db < best_dist)
                    ):
                        best_j = j
                        best_rev = True
                        best_dot = dot_v
                        best_dist = db

            if best_j < 0:
                break
            used[best_j] = True
            var next_p = (
                Vec2d(filtered[best_j].u0, filtered[best_j].v0)
                if best_rev
                else Vec2d(filtered[best_j].u1, filtered[best_j].v1)
            )
            pts.append(next_p)
            if len(pts) >= 4 and _v2_dist(next_p, pts[0]) <= join_tol:
                break

        # Extend backward from head if not already closed
        if not (len(pts) >= 4 and _v2_dist(pts[len(pts) - 1], pts[0]) <= join_tol):
            var front = List[Vec2d]()
            while True:
                var head = front[len(front) - 1] if len(front) > 0 else pts[0]
                var nxt = (
                    front[len(front) - 2]
                    if len(front) >= 2
                    else (pts[0] if len(front) == 1 else pts[1])
                )
                var t_head = _v2_norm(_v2_sub(nxt, head))
                var best_j = -1
                var best_rev = False
                var best_dot = cos_corner - 1.0
                var best_dist = join_tol + 1.0

                for j in range(n):
                    if used[j]:
                        continue
                    var a = Vec2d(filtered[j].u0, filtered[j].v0)
                    var b = Vec2d(filtered[j].u1, filtered[j].v1)
                    # Incoming segment ending at head: a -> b (b == head)
                    var db = _v2_dist(head, b)
                    if db <= join_tol:
                        var dir = _v2_norm(_v2_sub(b, a))
                        var dot_v = _v2_dot(dir, t_head)
                        if dot_v >= cos_corner and (
                            dot_v > best_dot + 1.0e-6
                            or (abs(dot_v - best_dot) <= 1.0e-6 and db < best_dist)
                        ):
                            best_j = j
                            best_rev = False
                            best_dot = dot_v
                            best_dist = db
                    # Incoming segment reversed ending at head: b -> a (a == head)
                    var da = _v2_dist(head, a)
                    if da <= join_tol:
                        var dir = _v2_norm(_v2_sub(a, b))
                        var dot_v = _v2_dot(dir, t_head)
                        if dot_v >= cos_corner and (
                            dot_v > best_dot + 1.0e-6
                            or (abs(dot_v - best_dot) <= 1.0e-6 and da < best_dist)
                        ):
                            best_j = j
                            best_rev = True
                            best_dot = dot_v
                            best_dist = da

                if best_j < 0:
                    break
                used[best_j] = True
                var prev_p = (
                    Vec2d(filtered[best_j].u1, filtered[best_j].v1)
                    if best_rev
                    else Vec2d(filtered[best_j].u0, filtered[best_j].v0)
                )
                front.append(prev_p)
                if _v2_dist(prev_p, pts[len(pts) - 1]) <= join_tol:
                    break

            if len(front) > 0:
                var merged = List[Vec2d](capacity=len(front) + len(pts))
                var k = len(front) - 1
                while k >= 0:
                    merged.append(front[k])
                    k -= 1
                for m in range(len(pts)):
                    merged.append(pts[m])
                pts = merged^

        chains.append(pts^)

    return chains^


def _chain_is_linear(pts: List[Vec2d], lin_tol: Float64, join_tol: Float64) -> Bool:
    var n = len(pts)
    if n <= 2:
        return True
    var p0 = pts[0]
    var p1 = pts[n - 1]
    var chord = _v2_sub(p1, p0)
    var clen = _v2_len(chord)
    if clen <= max(join_tol * 2.0, 1.0e-8):
        return False
    var dir = Vec2d(chord.u / clen, chord.v / clen)
    var prev_s = 0.0
    for i in range(1, n - 1):
        var rel = _v2_sub(pts[i], p0)
        var s = _v2_dot(rel, dir)
        if s < prev_s - 1.0e-5 * clen or s > clen * (1.0 + 1.0e-5):
            return False
        var perp = abs(rel.u * dir.v - rel.v * dir.u)
        if perp > lin_tol:
            return False
        prev_s = s
    return True


def hlr_curved_export_svg_bezier(
    curved: CurvedHlrResult,
    title: String = "Flint Curved HLR Bezier",
    tol: Float64 = 5.0e-4,
    corner_angle_deg: Float64 = 25.0,
) -> SvgBezierStats:
    """Export a `CurvedHlrResult` to crisp 2D SVG using Philip Schneider C1 cubic Bezier fitting.

    Chains contiguous visible and hidden segments into smooth polylines (breaking at corners
    with turn angle > `corner_angle_deg` or visibility transitions), fits exact C1-continuous
    cubic Beziers within `tol`, and emits `<path d="M ... C ...">` elements plus `<line>` edges.
    """
    var stats = SvgBezierStats()
    ref proj = curved.hlr
    stats.raw_segments = len(proj.segments)

    var span_u = max(proj.u_max - proj.u_min, 1.0e-5)
    var span_v = max(proj.v_max - proj.v_min, 1.0e-5)
    var span = max(span_u, span_v)
    var scale = min(860.0 / span_u, 580.0 / span_v)
    var cx = 570.0
    var cy = 410.0
    var u_mid = 0.5 * (proj.u_min + proj.u_max)
    var v_mid = 0.5 * (proj.v_min + proj.v_max)

    var join_tol = max(1.0e-5, min(1.0e-3, span * 5.0e-4))
    var cos_corner = cos(corner_angle_deg * _HLR_PI / 180.0)
    var lin_tol = max(1.0e-6, tol * 0.25)

    var svg = String("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
    svg += "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1200\" height=\"900\" viewBox=\"0 0 1200 900\">\n"
    svg += "  <rect x=\"0\" y=\"0\" width=\"1200\" height=\"900\" fill=\"#ffffff\" />\n"
    svg += "  <rect x=\"18\" y=\"18\" width=\"1164\" height=\"864\" fill=\"none\" stroke=\"#111827\" stroke-width=\"2.2\" />\n"
    svg += "  <rect x=\"26\" y=\"26\" width=\"1148\" height=\"848\" fill=\"none\" stroke=\"#374151\" stroke-width=\"0.9\" />\n"

    # Emit hidden layer first, then visible layer on top
    for pass_idx in range(2):
        var is_hid = pass_idx == 0
        var vis_flag = HLR_HIDDEN if is_hid else HLR_VISIBLE
        var chains = _chain_hlr_segments_smooth(proj.segments, vis_flag, join_tol, cos_corner)

        if is_hid:
            svg += "  <g id=\"hlr_hidden_bezier\" fill=\"none\" stroke=\"#6b7280\" stroke-width=\"1.1\" stroke-dasharray=\"4,3\" stroke-linecap=\"round\">\n"
        else:
            svg += "  <g id=\"hlr_visible_bezier\" fill=\"none\" stroke=\"#111827\" stroke-width=\"1.8\" stroke-linecap=\"round\" stroke-linejoin=\"round\">\n"

        for ci in range(len(chains)):
            var pts = chains[ci].copy()
            var np = len(pts)
            if np < 2:
                continue

            if _chain_is_linear(pts, lin_tol, join_tol):
                var x0 = cx + (pts[0].u - u_mid) * scale
                var y0 = cy - (pts[0].v - v_mid) * scale
                var x1 = cx + (pts[np - 1].u - u_mid) * scale
                var y1 = cy - (pts[np - 1].v - v_mid) * scale
                if is_hid:
                    svg += (
                        "    <line x1=\"" + _fmt_f64_3(x0) + "\" y1=\"" + _fmt_f64_3(y0)
                        + "\" x2=\"" + _fmt_f64_3(x1) + "\" y2=\"" + _fmt_f64_3(y1)
                        + "\" stroke-dasharray=\"4,3\" />\n"
                    )
                    stats.hidden_lines += 1
                else:
                    svg += (
                        "    <line x1=\"" + _fmt_f64_3(x0) + "\" y1=\"" + _fmt_f64_3(y0)
                        + "\" x2=\"" + _fmt_f64_3(x1) + "\" y2=\"" + _fmt_f64_3(y1)
                        + "\" />\n"
                    )
                    stats.visible_lines += 1
            else:
                var cubics = List[_CubicBezier2D]()
                var is_closed = np >= 4 and _v2_dist(pts[0], pts[np - 1]) <= join_tol
                if is_closed:
                    pts[np - 1] = pts[0]
                    var mid = np // 2
                    var t_seam = _v2_norm(_v2_sub(pts[1], pts[np - 2]))
                    var t_mid = _schneider_center_tangent(pts, mid)
                    _schneider_fit_cubic_rec(
                        pts, 0, mid, t_seam, t_mid, tol, 0, cubics, stats.max_fit_error
                    )
                    _schneider_fit_cubic_rec(
                        pts, mid, np - 1, _v2_neg(t_mid), _v2_neg(t_seam), tol, 0, cubics, stats.max_fit_error
                    )
                else:
                    var t1 = _schneider_left_tangent(pts, 0, np - 1)
                    var t2 = _schneider_right_tangent(pts, 0, np - 1)
                    _schneider_fit_cubic_rec(
                        pts, 0, np - 1, t1, t2, tol, 0, cubics, stats.max_fit_error
                    )

                if len(cubics) > 0:
                    var x0 = cx + (cubics[0].p0.u - u_mid) * scale
                    var y0 = cy - (cubics[0].p0.v - v_mid) * scale
                    var d_str = "M " + _fmt_f64_3(x0) + " " + _fmt_f64_3(y0)
                    for k in range(len(cubics)):
                        ref cb = cubics[k]
                        var c1x = cx + (cb.p1.u - u_mid) * scale
                        var c1y = cy - (cb.p1.v - v_mid) * scale
                        var c2x = cx + (cb.p2.u - u_mid) * scale
                        var c2y = cy - (cb.p2.v - v_mid) * scale
                        var ex = cx + (cb.p3.u - u_mid) * scale
                        var ey = cy - (cb.p3.v - v_mid) * scale
                        d_str += (
                            " C " + _fmt_f64_3(c1x) + " " + _fmt_f64_3(c1y)
                            + " " + _fmt_f64_3(c2x) + " " + _fmt_f64_3(c2y)
                            + " " + _fmt_f64_3(ex) + " " + _fmt_f64_3(ey)
                        )
                    if is_closed:
                        d_str += " Z"
                    if is_hid:
                        svg += "    <path d=\"" + d_str + "\" stroke-dasharray=\"4,3\" />\n"
                        stats.hidden_cubics += len(cubics)
                    else:
                        svg += "    <path d=\"" + d_str + "\" />\n"
                        stats.visible_cubics += len(cubics)

        svg += "  </g>\n"

    svg += "  <g id=\"title_block\">\n"
    svg += "    <rect x=\"740\" y=\"768\" width=\"434\" height=\"106\" fill=\"#f9fafb\" stroke=\"#111827\" stroke-width=\"1.6\" />\n"
    svg += (
        "    <text x=\"754\" y=\"796\" font-family=\"monospace\" font-size=\"15\" font-weight=\"bold\" fill=\"#111827\">"
        + _xml_escape(title)
        + "</text>\n"
    )
    svg += (
        "    <text x=\"754\" y=\"828\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "CUBICS VIS:" + String(stats.visible_cubics)
        + " HID:" + String(stats.hidden_cubics)
        + "  RAW:" + String(stats.raw_segments)
        + "</text>\n"
    )
    svg += (
        "    <text x=\"754\" y=\"856\" font-family=\"monospace\" font-size=\"11\" fill=\"#374151\">"
        + "C1 CUBIC BEZIER FIT  LINES:"
        + String(stats.visible_lines + stats.hidden_lines)
        + "</text>\n"
    )
    svg += "  </g>\n"
    svg += "</svg>\n"
    stats.svg = svg^
    return stats^


# ============================================================================
# 7. Full Semantic STEP AP242 GD&T PMI Importer (`step_import_pmi_v6`)
# ============================================================================


struct StepPmiDatum(Copyable, Movable):
    """Semantic STEP AP242 Datum / Datum Feature."""

    var label: String
    var description: String
    var aspect_name: String

    def __init__(
        out self,
        label: String = "",
        description: String = "",
        aspect_name: String = "",
    ):
        self.label = label
        self.description = description
        self.aspect_name = aspect_name

    def __init__(out self, *, copy: Self):
        self.label = copy.label
        self.description = copy.description
        self.aspect_name = copy.aspect_name


struct StepPmiDimension(Copyable, Movable):
    """Semantic STEP AP242 Dimensional Size / Location with exact physical units."""

    var name: String
    var value_m: Float64
    var value_mm: Float64
    var aspect_name: String
    var kind: String

    def __init__(
        out self,
        name: String = "",
        value_m: Float64 = 0.0,
        value_mm: Float64 = 0.0,
        aspect_name: String = "",
        kind: String = "DIMENSIONAL_SIZE",
    ):
        self.name = name
        self.value_m = value_m
        self.value_mm = value_mm
        self.aspect_name = aspect_name
        self.kind = kind

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.value_m = copy.value_m
        self.value_mm = copy.value_mm
        self.aspect_name = copy.aspect_name
        self.kind = copy.kind


struct StepPmiTolerance(Copyable, Movable):
    """Semantic STEP AP242 Geometric Tolerance (GD&T) with resolved datum references."""

    var kind: String
    var name: String
    var value_m: Float64
    var value_mm: Float64
    var aspect_name: String
    var datum_refs: List[String]

    def __init__(
        out self,
        kind: String = "",
        name: String = "",
        value_m: Float64 = 0.0,
        value_mm: Float64 = 0.0,
        aspect_name: String = "",
    ):
        self.kind = kind
        self.name = name
        self.value_m = value_m
        self.value_mm = value_mm
        self.aspect_name = aspect_name
        self.datum_refs = List[String]()

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.name = copy.name
        self.value_m = copy.value_m
        self.value_mm = copy.value_mm
        self.aspect_name = copy.aspect_name
        self.datum_refs = copy.datum_refs.copy()


struct StepPmiReport(Copyable, Movable):
    """Complete semantic GD&T PMI import report for commercial & Flint STEP AP242 files."""

    var unit_name: String
    var unit_scale_m: Float64
    var datums: List[StepPmiDatum]
    var dimensions: List[StepPmiDimension]
    var tolerances: List[StepPmiTolerance]
    var ok: Bool

    def __init__(out self):
        self.unit_name = "METRE"
        self.unit_scale_m = 1.0
        self.datums = List[StepPmiDatum]()
        self.dimensions = List[StepPmiDimension]()
        self.tolerances = List[StepPmiTolerance]()
        self.ok = False

    def __init__(out self, *, copy: Self):
        self.unit_name = copy.unit_name
        self.unit_scale_m = copy.unit_scale_m
        self.datums = copy.datums.copy()
        self.dimensions = copy.dimensions.copy()
        self.tolerances = copy.tolerances.copy()
        self.ok = copy.ok


def _step_pmi_build_unit_scales(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
) -> Dict[Int, Float64]:
    """Map every length `SI_UNIT` & `CONVERSION_BASED_UNIT` entity ID to exact meters-per-unit."""
    var scales = Dict[Int, Float64]()
    var found_si = False
    var si_fallback = 1.0

    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("SI_UNIT"):
            var sargs = ent.find_sub_args("SI_UNIT")
            var si_res = _step_si_length_scale(ent, sargs)
            if si_res[0]:
                scales[ent.id] = si_res[2]
                if not found_si:
                    found_si = True
                    si_fallback = si_res[2]

    for _pass in range(3):
        for i in range(len(entities)):
            ref ent = entities[i]
            if not ent.has_sub_type("CONVERSION_BASED_UNIT"):
                continue
            if ent.has_sub_type("PLANE_ANGLE_UNIT") or ent.has_sub_type("SOLID_ANGLE_UNIT"):
                continue
            var cargs = ent.find_sub_args("CONVERSION_BASED_UNIT")
            var cname = _to_upper_ascii(ent.get_str(cargs[0])) if len(cargs) >= 1 else String("")
            var is_len = (
                ent.has_sub_type("LENGTH_UNIT")
                or cname == "INCH"
                or cname == "INCHES"
                or cname == "IN"
                or cname == "FOOT"
                or cname == "FEET"
                or cname == "FT"
                or cname == "YARD"
                or cname == "YD"
                or cname == "MILLIMETRE"
                or cname == "MILLIMETER"
                or cname == "MM"
            )
            var mref = ent.get_ref(cargs[1]) if len(cargs) >= 2 else -1
            var factor = 0.0
            var base_scale = 1.0
            var resolved_base = False
            if mref >= 0:
                var midx_opt = id_to_idx.get(mref)
                if midx_opt:
                    ref ment = entities[midx_opt.value()]
                    var is_lmwu = ment.has_sub_type("LENGTH_MEASURE_WITH_UNIT")
                    var is_mwu = ment.has_sub_type("MEASURE_WITH_UNIT")
                    if is_lmwu or is_mwu:
                        var margs = ment.find_sub_args(
                            "LENGTH_MEASURE_WITH_UNIT" if is_lmwu else "MEASURE_WITH_UNIT"
                        )
                        if is_lmwu:
                            is_len = True
                        elif len(margs) >= 1:
                            var mn = margs[0]
                            if mn >= 0 and mn < len(ment.nodes) and ment.nodes[mn].kind == STEP_ARG_TYPED:
                                var tn = _to_upper_ascii(ment.nodes[mn].text)
                                if tn == "LENGTH_MEASURE" or tn == "POSITIVE_LENGTH_MEASURE":
                                    is_len = True
                        if len(margs) >= 1:
                            factor = _step_arg_f64(ment, margs[0])
                        if len(margs) >= 2:
                            var uref = ment.get_ref(margs[1])
                            var b_opt = scales.get(uref)
                            if b_opt:
                                base_scale = b_opt.value()
                                resolved_base = True
                            elif found_si:
                                base_scale = si_fallback
            if is_len:
                var us: Float64
                if factor > 0.0 and (resolved_base or found_si):
                    us = factor * base_scale
                elif factor > 0.0:
                    us = factor
                elif cname == "INCH" or cname == "INCHES" or cname == "IN":
                    us = 0.0254
                elif cname == "FOOT" or cname == "FEET" or cname == "FT":
                    us = 0.3048
                elif cname == "YARD" or cname == "YD":
                    us = 0.9144
                elif cname == "MILLIMETRE" or cname == "MILLIMETER" or cname == "MM":
                    us = 0.001
                else:
                    us = 1.0
                scales[ent.id] = us

    return scales^


def _step_pmi_resolve_aspect_name(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    ref_id: Int,
) -> String:
    var idx_opt = id_to_idx.get(ref_id)
    if not idx_opt:
        return ""
    ref ent = entities[idx_opt.value()]
    var sargs = ent.find_sub_args("SHAPE_ASPECT")
    if len(sargs) >= 1:
        var nm = ent.get_str(sargs[0])
        if nm.byte_length() > 0:
            return nm
        if len(sargs) >= 2:
            return ent.get_str(sargs[1])
    var dargs = ent.find_sub_args("DATUM_FEATURE")
    if len(dargs) >= 1:
        var nm = ent.get_str(dargs[0])
        if nm.byte_length() > 0:
            return nm
    var gargs = ent.find_sub_args("GEOMETRIC_TOLERANCE_TARGET")
    if len(gargs) >= 1:
        var nm = ent.get_str(gargs[0])
        if nm.byte_length() > 0:
            return nm
    if len(ent.arg_ids) >= 1:
        return ent.get_str(ent.arg_ids[0])
    return ""


def _step_pmi_resolve_measure_m(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    unit_scales: Dict[Int, Float64],
    unit_tbl: _StepUnitTable,
    fallback_scale: Float64,
    ref_id: Int,
    depth: Int = 0,
) -> Tuple[Bool, Float64, String]:
    """Resolve physical length in meters from `LENGTH_MEASURE_WITH_UNIT`, `MEASURE_REPRESENTATION_ITEM`,
    `VALUE_REPRESENTATION_ITEM`, or `SHAPE_DIMENSION_REPRESENTATION`."""
    if depth > 6 or ref_id < 0:
        return (False, 0.0, String(""))
    var idx_opt = id_to_idx.get(ref_id)
    if not idx_opt:
        return (False, 0.0, String(""))
    ref ent = entities[idx_opt.value()]

    # Direct LENGTH_MEASURE_WITH_UNIT / MEASURE_WITH_UNIT (including complex MEASURE_REPRESENTATION_ITEM)
    if ent.has_sub_type("LENGTH_MEASURE_WITH_UNIT") or ent.has_sub_type("MEASURE_WITH_UNIT"):
        var margs = ent.find_sub_args("LENGTH_MEASURE_WITH_UNIT")
        if len(margs) == 0:
            margs = ent.find_sub_args("MEASURE_WITH_UNIT")
        if len(margs) >= 1:
            var raw_v = _step_arg_f64(ent, margs[0])
            var sc = fallback_scale
            if len(margs) >= 2:
                var uref = ent.get_ref(margs[1])
                var uopt = unit_scales.get(uref)
                if uopt:
                    sc = uopt.value()
            var item_name = String("")
            var rargs = ent.find_sub_args("REPRESENTATION_ITEM")
            if len(rargs) >= 1:
                item_name = ent.get_str(rargs[0])
            return (True, raw_v * sc, item_name)

    # Simple MEASURE_REPRESENTATION_ITEM(name, value, unit)
    if ent.has_sub_type("MEASURE_REPRESENTATION_ITEM"):
        var margs = ent.find_sub_args("MEASURE_REPRESENTATION_ITEM")
        if len(margs) >= 2:
            var nm = ent.get_str(margs[0])
            var raw_v = _step_arg_f64(ent, margs[1])
            var sc = fallback_scale
            if len(margs) >= 3:
                var uref = ent.get_ref(margs[2])
                var uopt = unit_scales.get(uref)
                if uopt:
                    sc = uopt.value()
            return (True, raw_v * sc, nm)

    # VALUE_REPRESENTATION_ITEM(name, value)
    if ent.has_sub_type("VALUE_REPRESENTATION_ITEM"):
        var vargs = ent.find_sub_args("VALUE_REPRESENTATION_ITEM")
        if len(vargs) >= 2:
            var nm = ent.get_str(vargs[0])
            var raw_v = _step_arg_f64(ent, vargs[1])
            return (True, raw_v * fallback_scale, nm)

    # SHAPE_DIMENSION_REPRESENTATION / REPRESENTATION wrapping one or more measure items
    if (
        ent.has_sub_type("SHAPE_DIMENSION_REPRESENTATION")
        or ent.has_sub_type("REPRESENTATION")
    ):
        var rargs = ent.find_sub_args("SHAPE_DIMENSION_REPRESENTATION")
        if len(rargs) < 2:
            rargs = ent.find_sub_args("REPRESENTATION")
        if len(rargs) >= 2:
            var rep_scale = fallback_scale
            if len(rargs) >= 3:
                var ctx_ref = ent.get_ref(rargs[2])
                var cl_opt = unit_tbl.ctx_length_scale.get(ctx_ref)
                if cl_opt:
                    rep_scale = cl_opt.value()
            var list_nid = rargs[1]
            if list_nid >= 0 and list_nid < len(ent.nodes) and ent.nodes[list_nid].kind == STEP_ARG_LIST:
                var kids = ent.nodes[list_nid].children.copy()
                var best_ok = False
                var best_val = 0.0
                var best_nm = String("")
                for ki in range(len(kids)):
                    var cref = ent.get_ref(kids[ki])
                    var cres = _step_pmi_resolve_measure_m(
                        entities, id_to_idx, unit_scales, unit_tbl, rep_scale, cref, depth + 1
                    )
                    if cres[0]:
                        var low_nm = _to_upper_ascii(cres[2])
                        if (not best_ok) or low_nm == "NOMINAL" or low_nm == "VALUE":
                            best_ok = True
                            best_val = cres[1]
                            best_nm = cres[2]
                            if low_nm == "NOMINAL" or low_nm == "VALUE":
                                break
                if best_ok:
                    return (True, best_val, best_nm)

    return (False, 0.0, String(""))


def _step_pmi_collect_datum_refs(
    entities: List[StepEntity],
    id_to_idx: Dict[Int, Int],
    datum_id_to_label: Dict[Int, String],
    ref_id: Int,
    mut out_refs: List[String],
    depth: Int = 0,
):
    """Recursively resolve `DATUM_SYSTEM` / `DATUM_REFERENCE_COMPARTMENT` / `DATUM_REFERENCE_ELEMENT`
    / `DATUM_REFERENCE` / `DATUM` / `DATUM_FEATURE` into ordered datum label strings."""
    if depth > 8 or ref_id < 0:
        return
    var direct = datum_id_to_label.get(ref_id)
    if direct:
        var lbl = direct.value()
        if lbl.byte_length() > 0:
            var dup = False
            for k in range(len(out_refs)):
                if out_refs[k] == lbl:
                    dup = True
                    break
            if not dup:
                out_refs.append(lbl)
        return

    var idx_opt = id_to_idx.get(ref_id)
    if not idx_opt:
        return
    ref ent = entities[idx_opt.value()]

    # DATUM_SYSTEM(name, desc, of_shape, product_definitional, constituents)
    if ent.has_sub_type("DATUM_SYSTEM"):
        var dsargs = ent.find_sub_args("DATUM_SYSTEM")
        for ai in range(len(dsargs)):
            var nid = dsargs[ai]
            if nid >= 0 and nid < len(ent.nodes) and ent.nodes[nid].kind == STEP_ARG_LIST:
                var kids = ent.nodes[nid].children.copy()
                for ki in range(len(kids)):
                    _step_pmi_collect_datum_refs(
                        entities, id_to_idx, datum_id_to_label, ent.get_ref(kids[ki]), out_refs, depth + 1
                    )
        return

    # DATUM_REFERENCE_COMPARTMENT(..., constituents) or GENERAL_DATUM_REFERENCE
    if (
        ent.has_sub_type("DATUM_REFERENCE_COMPARTMENT")
        or ent.has_sub_type("DATUM_REFERENCE_ELEMENT")
        or ent.has_sub_type("GENERAL_DATUM_REFERENCE")
    ):
        var dargs = ent.find_sub_args("DATUM_REFERENCE_COMPARTMENT")
        if len(dargs) == 0:
            dargs = ent.find_sub_args("DATUM_REFERENCE_ELEMENT")
        if len(dargs) == 0:
            dargs = ent.find_sub_args("GENERAL_DATUM_REFERENCE")
        var before_n = len(out_refs)
        for ai in range(len(dargs)):
            var nid = dargs[ai]
            if nid < 0 or nid >= len(ent.nodes):
                continue
            if ent.nodes[nid].kind == STEP_ARG_REF:
                _step_pmi_collect_datum_refs(
                    entities, id_to_idx, datum_id_to_label, ent.get_ref(nid), out_refs, depth + 1
                )
            elif ent.nodes[nid].kind == STEP_ARG_LIST:
                var kids = ent.nodes[nid].children.copy()
                for ki in range(len(kids)):
                    _step_pmi_collect_datum_refs(
                        entities, id_to_idx, datum_id_to_label, ent.get_ref(kids[ki]), out_refs, depth + 1
                    )
        # Also scan all sub-entity args if complex
        if len(out_refs) == before_n and ent.is_complex:
            for si in range(len(ent.sub_entities)):
                ref sub = ent.sub_entities[si]
                for ai in range(len(sub.arg_ids)):
                    var nid = sub.arg_ids[ai]
                    if nid < 0 or nid >= len(ent.nodes):
                        continue
                    if ent.nodes[nid].kind == STEP_ARG_REF:
                        _step_pmi_collect_datum_refs(
                            entities, id_to_idx, datum_id_to_label, ent.get_ref(nid), out_refs, depth + 1
                        )
                    elif ent.nodes[nid].kind == STEP_ARG_LIST:
                        var kids = ent.nodes[nid].children.copy()
                        for ki in range(len(kids)):
                            _step_pmi_collect_datum_refs(
                                entities, id_to_idx, datum_id_to_label, ent.get_ref(kids[ki]), out_refs, depth + 1
                            )
        return

    # DATUM_REFERENCE(precedence, referenced_datum) / REFERENCED_MODIFIED_DATUM(prec, ref_datum, mod)
    if ent.has_sub_type("DATUM_REFERENCE") or ent.has_sub_type("REFERENCED_MODIFIED_DATUM"):
        var rargs = ent.find_sub_args("DATUM_REFERENCE")
        if len(rargs) == 0:
            rargs = ent.find_sub_args("REFERENCED_MODIFIED_DATUM")
        for ai in range(len(rargs)):
            var cref = ent.get_ref(rargs[ai])
            if cref >= 0:
                _step_pmi_collect_datum_refs(
                    entities, id_to_idx, datum_id_to_label, cref, out_refs, depth + 1
                )
        return


def _step_pmi_tolerance_kind(ent: StepEntity) -> String:
    if ent.has_sub_type("FLATNESS_TOLERANCE"):
        return "FLATNESS_TOLERANCE"
    if ent.has_sub_type("PERPENDICULARITY_TOLERANCE"):
        return "PERPENDICULARITY_TOLERANCE"
    if ent.has_sub_type("POSITION_TOLERANCE"):
        return "POSITION_TOLERANCE"
    if ent.has_sub_type("CONCENTRICITY_TOLERANCE"):
        return "CONCENTRICITY_TOLERANCE"
    if ent.has_sub_type("CYLINDRICITY_TOLERANCE"):
        return "CYLINDRICITY_TOLERANCE"
    if ent.has_sub_type("CIRCULARITY_TOLERANCE") or ent.has_sub_type("ROUNDNESS_TOLERANCE"):
        return "CIRCULARITY_TOLERANCE"
    if ent.has_sub_type("SURFACE_PROFILE_TOLERANCE"):
        return "SURFACE_PROFILE_TOLERANCE"
    return ""


def step_import_pmi_v6(step_text: String) raises -> StepPmiReport:
    """Import full semantic STEP AP242 GD&T PMI (Datums, Dimensions, Geometric Tolerances).

    Reuses `StepLexer` & `_step_build_unit_table` to compute exact physical values in meters
    and millimeters (respecting per-measure `LENGTH_MEASURE_WITH_UNIT` units such as `INCH`
    or `MILLIMETRE`) on both commercial AP242 files and Flint `export_ap242_step` output.
    """
    var rep = StepPmiReport()
    var lex = StepLexer(step_text)
    var entities = lex.parse_all()
    if len(entities) == 0:
        return rep^

    var id_to_idx = Dict[Int, Int]()
    for i in range(len(entities)):
        id_to_idx[entities[i].id] = i

    var unit_tbl = _step_build_unit_table(entities, id_to_idx)
    var unit_scales = _step_pmi_build_unit_scales(entities, id_to_idx)
    rep.unit_name = unit_tbl.global_unit_name
    rep.unit_scale_m = unit_tbl.global_length_scale
    rep.ok = True

    # 1. Resolve DATUM & DATUM_FEATURE links (including SHAPE_ASPECT_RELATIONSHIP linking feature -> datum)
    var datum_id_to_label = Dict[Int, String]()
    var datum_feature_to_datum = Dict[Int, Int]()
    var datum_to_feature = Dict[Int, Int]()

    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("SHAPE_ASPECT_RELATIONSHIP"):
            var rargs = ent.find_sub_args("SHAPE_ASPECT_RELATIONSHIP")
            if len(rargs) >= 4:
                var ra = ent.get_ref(rargs[2])
                var rb = ent.get_ref(rargs[3])
                var ia_opt = id_to_idx.get(ra)
                var ib_opt = id_to_idx.get(rb)
                if ia_opt and ib_opt:
                    ref ea = entities[ia_opt.value()]
                    ref eb = entities[ib_opt.value()]
                    if ea.has_sub_type("DATUM_FEATURE") and eb.has_sub_type("DATUM"):
                        datum_feature_to_datum[ra] = rb
                        datum_to_feature[rb] = ra
                    elif eb.has_sub_type("DATUM_FEATURE") and ea.has_sub_type("DATUM"):
                        datum_feature_to_datum[rb] = ra
                        datum_to_feature[ra] = rb

    # Collect explicit DATUM entities first
    var emitted_df = Dict[Int, Bool]()
    for i in range(len(entities)):
        ref ent = entities[i]
        if not ent.has_sub_type("DATUM"):
            continue
        var dargs = ent.find_sub_args("DATUM")
        var sargs = ent.find_sub_args("SHAPE_ASPECT")
        var label = String("")
        var desc = String("")
        var aspect = String("")
        if len(dargs) >= 5:
            label = ent.get_str(dargs[4])
            desc = ent.get_str(dargs[1])
            aspect = ent.get_str(dargs[0])
        elif len(dargs) >= 1:
            label = ent.get_str(dargs[0])
            if len(dargs) >= 2:
                desc = ent.get_str(dargs[1])
        if len(sargs) >= 1:
            if aspect.byte_length() == 0:
                aspect = ent.get_str(sargs[0])
            if len(sargs) >= 2 and desc.byte_length() == 0:
                desc = ent.get_str(sargs[1])
        if label.byte_length() == 0:
            label = aspect
        if aspect.byte_length() == 0:
            aspect = label

        # Merge linked DATUM_FEATURE metadata if present
        var df_opt = datum_to_feature.get(ent.id)
        if df_opt:
            var df_id = df_opt.value()
            emitted_df[df_id] = True
            datum_id_to_label[df_id] = label
            var df_idx = id_to_idx.get(df_id)
            if df_idx:
                ref dfe = entities[df_idx.value()]
                var dfa = dfe.find_sub_args("DATUM_FEATURE")
                if len(dfa) == 0:
                    dfa = dfe.find_sub_args("SHAPE_ASPECT")
                if len(dfa) >= 1 and dfe.get_str(dfa[0]).byte_length() > 0:
                    aspect = dfe.get_str(dfa[0])
                if len(dfa) >= 2 and desc.byte_length() == 0:
                    desc = dfe.get_str(dfa[1])

        datum_id_to_label[ent.id] = label
        rep.datums.append(StepPmiDatum(label, desc, aspect))

    # Collect standalone DATUM_FEATURE entities (e.g., Flint export_ap242_step & commercial DATUM_FEATUREs)
    for i in range(len(entities)):
        ref ent = entities[i]
        if not ent.has_sub_type("DATUM_FEATURE"):
            continue
        if emitted_df.get(ent.id).or_else(False):
            continue
        var dargs = ent.find_sub_args("DATUM_FEATURE")
        if len(dargs) == 0:
            dargs = ent.find_sub_args("SHAPE_ASPECT")
        var label = ent.get_str(dargs[0]) if len(dargs) >= 1 else String("")
        var desc = ent.get_str(dargs[1]) if len(dargs) >= 2 else String("")
        var aspect = desc if desc.byte_length() > 0 else label
        datum_id_to_label[ent.id] = label
        rep.datums.append(StepPmiDatum(label, desc, aspect))

    # 2. Map DIMENSIONAL_CHARACTERISTIC_REPRESENTATION(dim_ref, rep_or_measure_ref)
    var dim_to_val_m = Dict[Int, Float64]()
    var dim_to_item_name = Dict[Int, String]()
    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("DIMENSIONAL_CHARACTERISTIC_REPRESENTATION"):
            var args = ent.find_sub_args("DIMENSIONAL_CHARACTERISTIC_REPRESENTATION")
            if len(args) >= 2:
                var dim_ref = ent.get_ref(args[0])
                var meas_ref = ent.get_ref(args[1])
                var mres = _step_pmi_resolve_measure_m(
                    entities, id_to_idx, unit_scales, unit_tbl, unit_tbl.global_length_scale, meas_ref
                )
                if mres[0]:
                    dim_to_val_m[dim_ref] = mres[1]
                    if mres[2].byte_length() > 0:
                        dim_to_item_name[dim_ref] = mres[2]

    # 3. Resolve DIMENSIONAL_SIZE & DIMENSIONAL_LOCATION
    for i in range(len(entities)):
        ref ent = entities[i]
        if ent.has_sub_type("DIMENSIONAL_SIZE"):
            var args = ent.find_sub_args("DIMENSIONAL_SIZE")
            var aspect = _step_pmi_resolve_aspect_name(entities, id_to_idx, ent.get_ref(args[0])) if len(args) >= 1 else String("")
            var nm = ent.get_str(args[1]) if len(args) >= 2 else String("")
            if nm.byte_length() == 0:
                nm = dim_to_item_name.get(ent.id).or_else("")
            var vm = dim_to_val_m.get(ent.id).or_else(0.0)
            rep.dimensions.append(StepPmiDimension(nm, vm, vm * 1000.0, aspect, "DIMENSIONAL_SIZE"))
        elif ent.has_sub_type("DIMENSIONAL_LOCATION"):
            var args = ent.find_sub_args("DIMENSIONAL_LOCATION")
            if len(args) == 0:
                args = ent.find_sub_args("SHAPE_ASPECT_RELATIONSHIP")
            var nm = ent.get_str(args[0]) if len(args) >= 1 else String("")
            if nm.byte_length() == 0:
                nm = dim_to_item_name.get(ent.id).or_else("")
            var a1 = _step_pmi_resolve_aspect_name(entities, id_to_idx, ent.get_ref(args[2])) if len(args) >= 3 else String("")
            var a2 = _step_pmi_resolve_aspect_name(entities, id_to_idx, ent.get_ref(args[3])) if len(args) >= 4 else String("")
            var aspect = a1
            if a2.byte_length() > 0:
                aspect = (a1 + " -> " + a2) if a1.byte_length() > 0 else a2
            var vm = dim_to_val_m.get(ent.id).or_else(0.0)
            rep.dimensions.append(StepPmiDimension(nm, vm, vm * 1000.0, aspect, "DIMENSIONAL_LOCATION"))

    # 4. Resolve Geometric Tolerances & Datum References
    for i in range(len(entities)):
        ref ent = entities[i]
        var tkind = _step_pmi_tolerance_kind(ent)
        if tkind.byte_length() == 0:
            continue

        var gt_args = ent.find_sub_args("GEOMETRIC_TOLERANCE")
        if len(gt_args) < 4:
            gt_args = ent.find_sub_args(tkind)
        if len(gt_args) < 4 and tkind == "CIRCULARITY_TOLERANCE":
            gt_args = ent.find_sub_args("ROUNDNESS_TOLERANCE")
        if len(gt_args) < 4:
            continue

        var tname = ent.get_str(gt_args[0])
        var tdesc = ent.get_str(gt_args[1])
        var mag_ref = ent.get_ref(gt_args[2])
        var asp_ref = ent.get_ref(gt_args[3])

        var mres = _step_pmi_resolve_measure_m(
            entities, id_to_idx, unit_scales, unit_tbl, unit_tbl.global_length_scale, mag_ref
        )
        var vm = mres[1] if mres[0] else 0.0
        var aspect = _step_pmi_resolve_aspect_name(entities, id_to_idx, asp_ref)

        var tol_item = StepPmiTolerance(tkind, tname, vm, vm * 1000.0, aspect)

        # Datum references: complex GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE((#...)) OR 5th arg of simple subtype
        var dr_args = ent.find_sub_args("GEOMETRIC_TOLERANCE_WITH_DATUM_REFERENCE")
        if len(dr_args) >= 1:
            var lnid = dr_args[0]
            if lnid >= 0 and lnid < len(ent.nodes):
                if ent.nodes[lnid].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[lnid].children.copy()
                    for ki in range(len(kids)):
                        _step_pmi_collect_datum_refs(
                            entities, id_to_idx, datum_id_to_label, ent.get_ref(kids[ki]), tol_item.datum_refs
                        )
                elif ent.nodes[lnid].kind == STEP_ARG_REF:
                    _step_pmi_collect_datum_refs(
                        entities, id_to_idx, datum_id_to_label, ent.get_ref(lnid), tol_item.datum_refs
                    )
        elif len(gt_args) >= 5:
            var lnid = gt_args[4]
            if lnid >= 0 and lnid < len(ent.nodes):
                if ent.nodes[lnid].kind == STEP_ARG_LIST:
                    var kids = ent.nodes[lnid].children.copy()
                    for ki in range(len(kids)):
                        _step_pmi_collect_datum_refs(
                            entities, id_to_idx, datum_id_to_label, ent.get_ref(kids[ki]), tol_item.datum_refs
                        )
                elif ent.nodes[lnid].kind == STEP_ARG_REF:
                    _step_pmi_collect_datum_refs(
                        entities, id_to_idx, datum_id_to_label, ent.get_ref(lnid), tol_item.datum_refs
                    )

        # Fallback: if no explicit datum entity ref resolved, check if description matches a known datum label
        if len(tol_item.datum_refs) == 0 and tdesc.byte_length() > 0:
            for di in range(len(rep.datums)):
                if rep.datums[di].label == tdesc:
                    tol_item.datum_refs.append(tdesc)
                    break

        rep.tolerances.append(tol_item^)

    return rep^


# ============================================================================
# 8. Legacy IGES 5.3 Parser & B-Rep/NURBS Importer (`iges_import_v6`)
# ============================================================================


struct IgesImportResult(Copyable, Movable):
    """Complete IGES 5.3 geometry, NURBS, and stitched `TrimmedBRepSolid` import result."""

    var unit_flag: Int
    var unit_name: String
    var unit_scale_m: Float64
    var entity_count: Int
    var lines: Int
    var arcs: Int
    var transforms: Int
    var nurbs_curves: Int
    var nurbs_surfaces: Int
    var trimmed_surfaces: Int
    var revolved_surfaces: Int
    var extruded_surfaces: Int
    var planes: Int
    var msbo_solids: Int
    var curves: List[NurbsCurve3D]
    var surfaces: List[NurbsSurface3D]
    var solids: List[TrimmedBRepSolid]
    var bbox_min: Vec3
    var bbox_max: Vec3
    var ok: Bool
    var error_msg: String

    def __init__(out self):
        self.unit_flag = 1
        self.unit_name = "INCH"
        self.unit_scale_m = 0.0254
        self.entity_count = 0
        self.lines = 0
        self.arcs = 0
        self.transforms = 0
        self.nurbs_curves = 0
        self.nurbs_surfaces = 0
        self.trimmed_surfaces = 0
        self.revolved_surfaces = 0
        self.extruded_surfaces = 0
        self.planes = 0
        self.msbo_solids = 0
        self.curves = List[NurbsCurve3D]()
        self.surfaces = List[NurbsSurface3D]()
        self.solids = List[TrimmedBRepSolid]()
        self.bbox_min = Vec3(0.0, 0.0, 0.0)
        self.bbox_max = Vec3(0.0, 0.0, 0.0)
        self.ok = False
        self.error_msg = ""

    def __init__(out self, *, copy: Self):
        self.unit_flag = copy.unit_flag
        self.unit_name = copy.unit_name
        self.unit_scale_m = copy.unit_scale_m
        self.entity_count = copy.entity_count
        self.lines = copy.lines
        self.arcs = copy.arcs
        self.transforms = copy.transforms
        self.nurbs_curves = copy.nurbs_curves
        self.nurbs_surfaces = copy.nurbs_surfaces
        self.trimmed_surfaces = copy.trimmed_surfaces
        self.revolved_surfaces = copy.revolved_surfaces
        self.extruded_surfaces = copy.extruded_surfaces
        self.planes = copy.planes
        self.msbo_solids = copy.msbo_solids
        self.curves = copy.curves.copy()
        self.surfaces = copy.surfaces.copy()
        self.solids = copy.solids.copy()
        self.bbox_min = copy.bbox_min
        self.bbox_max = copy.bbox_max
        self.ok = copy.ok
        self.error_msg = copy.error_msg


@fieldwise_init
struct _IgesMat34(Copyable, ImplicitlyCopyable, Movable):
    var r00: Float64; var r01: Float64; var r02: Float64; var tx: Float64
    var r10: Float64; var r11: Float64; var r12: Float64; var ty: Float64
    var r20: Float64; var r21: Float64; var r22: Float64; var tz: Float64

    @staticmethod
    def identity() -> _IgesMat34:
        return _IgesMat34(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
        )

    def compose(self, child: _IgesMat34) -> _IgesMat34:
        return _IgesMat34(
            self.r00 * child.r00 + self.r01 * child.r10 + self.r02 * child.r20,
            self.r00 * child.r01 + self.r01 * child.r11 + self.r02 * child.r21,
            self.r00 * child.r02 + self.r01 * child.r12 + self.r02 * child.r22,
            self.r00 * child.tx + self.r01 * child.ty + self.r02 * child.tz + self.tx,
            self.r10 * child.r00 + self.r11 * child.r10 + self.r12 * child.r20,
            self.r10 * child.r01 + self.r11 * child.r11 + self.r12 * child.r21,
            self.r10 * child.r02 + self.r11 * child.r12 + self.r12 * child.r22,
            self.r10 * child.tx + self.r11 * child.ty + self.r12 * child.tz + self.ty,
            self.r20 * child.r00 + self.r21 * child.r10 + self.r22 * child.r20,
            self.r20 * child.r01 + self.r21 * child.r11 + self.r22 * child.r21,
            self.r20 * child.r02 + self.r21 * child.r12 + self.r22 * child.r22,
            self.r20 * child.tx + self.r21 * child.ty + self.r22 * child.tz + self.tz,
        )

    def apply_point(self, p: Vec3d, scale: Float64 = 1.0) -> Vec3d:
        return Vec3d(
            (self.r00 * p.x + self.r01 * p.y + self.r02 * p.z + self.tx) * scale,
            (self.r10 * p.x + self.r11 * p.y + self.r12 * p.z + self.ty) * scale,
            (self.r20 * p.x + self.r21 * p.y + self.r22 * p.z + self.tz) * scale,
        )

    def apply_dir(self, d: Vec3d) -> Vec3d:
        return _norm_f64(
            Vec3d(
                self.r00 * d.x + self.r01 * d.y + self.r02 * d.z,
                self.r10 * d.x + self.r11 * d.y + self.r12 * d.z,
                self.r20 * d.x + self.r21 * d.y + self.r22 * d.z,
            )
        )


struct _IgesDE(Copyable, Movable):
    var de_seq: Int
    var entity_type: Int
    var param_ptr: Int
    var xform_ptr: Int
    var status: String
    var param_lines: Int
    var form_num: Int
    var label: String
    var params: List[String]

    def __init__(out self):
        self.de_seq = 0
        self.entity_type = 0
        self.param_ptr = 0
        self.xform_ptr = 0
        self.status = ""
        self.param_lines = 0
        self.form_num = 0
        self.label = ""
        self.params = List[String]()

    def __init__(out self, *, copy: Self):
        self.de_seq = copy.de_seq
        self.entity_type = copy.entity_type
        self.param_ptr = copy.param_ptr
        self.xform_ptr = copy.xform_ptr
        self.status = copy.status
        self.param_lines = copy.param_lines
        self.form_num = copy.form_num
        self.label = copy.label
        self.params = copy.params.copy()


def _iges_trim_ascii(s: String) -> String:
    var bytes = s.as_bytes()
    var n = len(bytes)
    var lo = 0
    while lo < n and (
        bytes[lo] == UInt8(ord(" "))
        or bytes[lo] == UInt8(ord("\t"))
        or bytes[lo] == UInt8(ord("\r"))
        or bytes[lo] == UInt8(ord("\n"))
    ):
        lo += 1
    var hi = n
    while hi > lo and (
        bytes[hi - 1] == UInt8(ord(" "))
        or bytes[hi - 1] == UInt8(ord("\t"))
        or bytes[hi - 1] == UInt8(ord("\r"))
        or bytes[hi - 1] == UInt8(ord("\n"))
    ):
        hi -= 1
    if lo >= hi:
        return ""
    return String(s[byte=lo:hi])


def _iges_parse_int(s: String, default_v: Int = 0) -> Int:
    var t = _iges_trim_ascii(s)
    var n = t.byte_length()
    if n == 0:
        return default_v
    var bytes = t.as_bytes()
    var i = 0
    var neg = False
    if bytes[i] == UInt8(ord("-")):
        neg = True
        i += 1
    elif bytes[i] == UInt8(ord("+")):
        i += 1
    var acc = 0
    var got_digit = False
    while i < n:
        var b = bytes[i]
        if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
            acc = acc * 10 + Int(b - UInt8(ord("0")))
            got_digit = True
            i += 1
        else:
            break
    if not got_digit:
        return default_v
    return -acc if neg else acc


def _iges_parse_f64(s: String, default_v: Float64 = 0.0) -> Float64:
    """Parse IGES float literal including Fortran `D`/`d` exponents (e.g. `1.5D-3`)."""
    var t = _iges_trim_ascii(s)
    if t.byte_length() == 0:
        return default_v
    var bytes = t.as_bytes()
    var has_d = False
    for i in range(len(bytes)):
        if bytes[i] == UInt8(ord("D")) or bytes[i] == UInt8(ord("d")):
            has_d = True
            break
    if not has_d:
        return parse_step_f64(t)
    var norm = String("")
    for i in range(len(bytes)):
        if bytes[i] == UInt8(ord("D")) or bytes[i] == UInt8(ord("d")):
            norm += "E"
        else:
            norm += String(t[byte=i : i + 1])
    return parse_step_f64(norm)


def _iges_slice_cols(line: String, start_col0: Int, end_col0: Int) -> String:
    var n = line.byte_length()
    if start_col0 >= n:
        return ""
    var hi = min(end_col0, n)
    return String(line[byte=start_col0:hi])


def _iges_parse_params(
    raw: String,
    param_delim: UInt8,
    rec_delim: UInt8,
) -> List[String]:
    """Tokenize an IGES Global or Parameter Data record handling Hollerith `nH...` strings."""
    var tokens = List[String]()
    var bytes = raw.as_bytes()
    var n = len(bytes)
    var i = 0

    while i < n:
        while i < n and (bytes[i] == UInt8(ord(" ")) or bytes[i] == UInt8(ord("\t"))):
            i += 1
        if i >= n:
            break
        if bytes[i] == rec_delim:
            break
        if bytes[i] == param_delim:
            tokens.append("")
            i += 1
            continue

        # Check for Hollerith string: <digits>H<exact len chars>
        var j = i
        var h_len = 0
        var has_digits = False
        while j < n and bytes[j] >= UInt8(ord("0")) and bytes[j] <= UInt8(ord("9")):
            h_len = h_len * 10 + Int(bytes[j] - UInt8(ord("0")))
            has_digits = True
            j += 1
        if has_digits and j < n and (bytes[j] == UInt8(ord("H")) or bytes[j] == UInt8(ord("h"))):
            var s_start = j + 1
            var s_end = min(s_start + h_len, n)
            tokens.append(String(raw[byte=s_start:s_end]))
            i = s_end
            while i < n and (bytes[i] == UInt8(ord(" ")) or bytes[i] == UInt8(ord("\t"))):
                i += 1
            if i < n and bytes[i] == param_delim:
                i += 1
            elif i < n and bytes[i] == rec_delim:
                break
            continue

        # Regular numeric / string token up to param_delim or rec_delim
        var tok_start = i
        while i < n and bytes[i] != param_delim and bytes[i] != rec_delim:
            i += 1
        tokens.append(_iges_trim_ascii(String(raw[byte=tok_start:i])))
        if i < n and bytes[i] == param_delim:
            i += 1
        elif i < n and bytes[i] == rec_delim:
            break

    return tokens^


def _iges_parse_global(
    global_raw: String,
) -> Tuple[UInt8, UInt8, Int, String, Float64, Float64]:
    """Parse IGES Global section delimiters, unit flag/name/scale, and model space scale."""
    var p_delim = UInt8(ord(","))
    var r_delim = UInt8(ord(";"))
    var bytes = global_raw.as_bytes()
    var n = len(bytes)
    var pos = 0

    while pos < n and bytes[pos] == UInt8(ord(" ")):
        pos += 1
    # Field 1: parameter delimiter (empty `,` -> default `,`, or `1H<c>`)
    if pos < n and bytes[pos] == UInt8(ord(",")):
        pos += 1
    elif pos + 2 < n and bytes[pos] == UInt8(ord("1")) and (
        bytes[pos + 1] == UInt8(ord("H")) or bytes[pos + 1] == UInt8(ord("h"))
    ):
        p_delim = bytes[pos + 2]
        pos += 3
        while pos < n and bytes[pos] == UInt8(ord(" ")):
            pos += 1
        if pos < n and bytes[pos] == p_delim:
            pos += 1

    # Field 2: record delimiter (empty -> default `;`, or `1H<r>`)
    while pos < n and bytes[pos] == UInt8(ord(" ")):
        pos += 1
    if pos < n and bytes[pos] == p_delim:
        pos += 1
    elif pos + 2 < n and bytes[pos] == UInt8(ord("1")) and (
        bytes[pos + 1] == UInt8(ord("H")) or bytes[pos + 1] == UInt8(ord("h"))
    ):
        r_delim = bytes[pos + 2]
        pos += 3
        while pos < n and bytes[pos] == UInt8(ord(" ")):
            pos += 1
        if pos < n and bytes[pos] == p_delim:
            pos += 1

    var rest = String(global_raw[byte=pos:n]) if pos < n else String("")
    var fields = _iges_parse_params(rest, p_delim, r_delim)
    # `fields[0]` corresponds to Global Parameter 3!
    # So Global Parameter 13 (Model Space Scale) is `fields[10]`,
    # Global Parameter 14 (Units Flag) is `fields[11]`,
    # Global Parameter 15 (Units Name) is `fields[12]`.
    var model_scale = 1.0
    if len(fields) > 10 and fields[10].byte_length() > 0:
        var ms = _iges_parse_f64(fields[10], 1.0)
        if ms > 1.0e-12:
            model_scale = ms

    var uflag = 1
    if len(fields) > 11 and fields[11].byte_length() > 0:
        uflag = _iges_parse_int(fields[11], 1)

    var uname = String("INCH")
    var uscale = 0.0254
    if uflag == 1:
        uname = "INCH"; uscale = 0.0254
    elif uflag == 2:
        uname = "MM"; uscale = 0.001
    elif uflag == 4:
        uname = "FT"; uscale = 0.3048
    elif uflag == 5:
        uname = "MI"; uscale = 1609.344
    elif uflag == 6:
        uname = "M"; uscale = 1.0
    elif uflag == 7:
        uname = "KM"; uscale = 1000.0
    elif uflag == 8:
        uname = "MIL"; uscale = 2.54e-5
    elif uflag == 9:
        uname = "UM"; uscale = 1.0e-6
    elif uflag == 10:
        uname = "CM"; uscale = 0.01
    elif uflag == 11:
        uname = "UIN"; uscale = 2.54e-8
    else:
        if len(fields) > 12:
            var un_up = _to_upper_ascii(_iges_trim_ascii(fields[12]))
            if un_up == "MM":
                uname = "MM"; uscale = 0.001
            elif un_up == "M":
                uname = "M"; uscale = 1.0
            elif un_up == "FT":
                uname = "FT"; uscale = 0.3048
            elif un_up == "CM":
                uname = "CM"; uscale = 0.01
            else:
                uname = "INCH"; uscale = 0.0254

    return (p_delim, r_delim, uflag, uname, uscale, model_scale)


def _iges_resolve_xform(
    entries: List[_IgesDE],
    de_to_idx: Dict[Int, Int],
    xform_ptr: Int,
    depth: Int = 0,
) -> _IgesMat34:
    if xform_ptr <= 0 or depth > 12:
        return _IgesMat34.identity()
    var idx_opt = de_to_idx.get(xform_ptr)
    if not idx_opt:
        return _IgesMat34.identity()
    ref ent = entries[idx_opt.value()]
    if ent.entity_type != 124 or len(ent.params) < 13:
        return _IgesMat34.identity()
    var local = _IgesMat34(
        _iges_parse_f64(ent.params[1]),
        _iges_parse_f64(ent.params[2]),
        _iges_parse_f64(ent.params[3]),
        _iges_parse_f64(ent.params[4]),
        _iges_parse_f64(ent.params[5]),
        _iges_parse_f64(ent.params[6]),
        _iges_parse_f64(ent.params[7]),
        _iges_parse_f64(ent.params[8]),
        _iges_parse_f64(ent.params[9]),
        _iges_parse_f64(ent.params[10]),
        _iges_parse_f64(ent.params[11]),
        _iges_parse_f64(ent.params[12]),
    )
    if ent.xform_ptr > 0:
        var parent = _iges_resolve_xform(entries, de_to_idx, ent.xform_ptr, depth + 1)
        return parent.compose(local)
    return local


def _iges_transform_curve_3d(
    crv: NurbsCurve3D,
    xf: _IgesMat34,
    scale: Float64,
) -> NurbsCurve3D:
    var cpts = List[Vec4d](capacity=len(crv.ctrl_pts))
    for i in range(len(crv.ctrl_pts)):
        var cp = crv.ctrl_pts[i]
        var p = xf.apply_point(cp.to_vec3d(), scale)
        cpts.append(Vec4d.from_point_weight(p, cp.w))
    return NurbsCurve3D(crv.degree, crv.knots, cpts)


def _iges_transform_surface_3d(
    surf: NurbsSurface3D,
    xf: _IgesMat34,
    scale: Float64,
) -> NurbsSurface3D:
    var cpts = List[Vec4d](capacity=len(surf.ctrl_pts))
    for i in range(len(surf.ctrl_pts)):
        var cp = surf.ctrl_pts[i]
        var p = xf.apply_point(cp.to_vec3d(), scale)
        cpts.append(Vec4d.from_point_weight(p, cp.w))
    return NurbsSurface3D(
        surf.deg_u, surf.deg_v, surf.knots_u, surf.knots_v, surf.num_u, surf.num_v, cpts
    )


def _iges_parse_curve_3d(
    entries: List[_IgesDE],
    de_to_idx: Dict[Int, Int],
    de_ptr: Int,
    parent_xf: _IgesMat34,
    scale: Float64,
) -> Tuple[Bool, NurbsCurve3D]:
    """Parse IGES 110 (Line), 100 (Circular Arc), or 126 (Rational B-Spline Curve) into `NurbsCurve3D`."""
    var idx_opt = de_to_idx.get(de_ptr)
    if not idx_opt:
        return (False, NurbsCurve3D())
    ref ent = entries[idx_opt.value()]
    var xf = parent_xf.compose(_iges_resolve_xform(entries, de_to_idx, ent.xform_ptr))

    if ent.entity_type == 110 and len(ent.params) >= 7:
        var p0 = Vec3d(
            _iges_parse_f64(ent.params[1]),
            _iges_parse_f64(ent.params[2]),
            _iges_parse_f64(ent.params[3]),
        )
        var p1 = Vec3d(
            _iges_parse_f64(ent.params[4]),
            _iges_parse_f64(ent.params[5]),
            _iges_parse_f64(ent.params[6]),
        )
        return (True, NurbsCurve3D.make_line(xf.apply_point(p0, scale), xf.apply_point(p1, scale)))

    if ent.entity_type == 100 and len(ent.params) >= 8:
        var zt = _iges_parse_f64(ent.params[1])
        var cx = _iges_parse_f64(ent.params[2])
        var cy = _iges_parse_f64(ent.params[3])
        var x2 = _iges_parse_f64(ent.params[4])
        var y2 = _iges_parse_f64(ent.params[5])
        var x3 = _iges_parse_f64(ent.params[6])
        var y3 = _iges_parse_f64(ent.params[7])
        var dx0 = x2 - cx
        var dy0 = y2 - cy
        var rad = sqrt(dx0 * dx0 + dy0 * dy0)
        if rad <= 1.0e-12:
            return (False, NurbsCurve3D())
        var a0 = atan2(dy0, dx0)
        var dx1 = x3 - cx
        var dy1 = y3 - cy
        var a1 = atan2(dy1, dx1)
        var d_end = sqrt((x3 - x2) * (x3 - x2) + (y3 - y2) * (y3 - y2))
        if d_end <= 1.0e-9 * max(rad, 1.0):
            a1 = a0 + GEOM_TAU
        else:
            while a1 <= a0 + 1.0e-12:
                a1 += GEOM_TAU
        var local_frame = Frame3d(
            Vec3d(cx, cy, zt),
            Vec3d(1.0, 0.0, 0.0),
            Vec3d(0.0, 1.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
        )
        var local_arc = NurbsCurve3D.make_circle_arc(local_frame, rad, a0, a1)
        return (True, _iges_transform_curve_3d(local_arc, xf, scale))

    if ent.entity_type == 126 and len(ent.params) >= 7:
        var K = _iges_parse_int(ent.params[1], -1)
        var M = _iges_parse_int(ent.params[2], -1)
        if K < 1 or M < 1:
            return (False, NurbsCurve3D())
        var n_pts = K + 1
        var n_knots = K + M + 2
        var need = 7 + n_knots + n_pts + 3 * n_pts
        if len(ent.params) < need:
            return (False, NurbsCurve3D())
        var pos = 7
        var knots = List[Float64](capacity=n_knots)
        for _ in range(n_knots):
            knots.append(_iges_parse_f64(ent.params[pos]))
            pos += 1
        var weights = List[Float64](capacity=n_pts)
        for _ in range(n_pts):
            var w = _iges_parse_f64(ent.params[pos], 1.0)
            weights.append(w if abs(w) > 1.0e-15 else 1.0)
            pos += 1
        var pts = List[Vec3d](capacity=n_pts)
        for _ in range(n_pts):
            var px = _iges_parse_f64(ent.params[pos])
            var py = _iges_parse_f64(ent.params[pos + 1])
            var pz = _iges_parse_f64(ent.params[pos + 2])
            pos += 3
            pts.append(xf.apply_point(Vec3d(px, py, pz), scale))
        return (True, NurbsCurve3D.from_points_weights(M, knots, pts, weights))

    return (False, NurbsCurve3D())


def _iges_parse_curve_2d_list(
    entries: List[_IgesDE],
    de_to_idx: Dict[Int, Int],
    de_ptr: Int,
    mut out_curves: List[NurbsCurve2D],
    depth: Int = 0,
):
    """Parse IGES 2D parametric trim curve (`102`, `110`, `100`, `126`) in unscaled UV space."""
    if depth > 8 or de_ptr <= 0:
        return
    var idx_opt = de_to_idx.get(de_ptr)
    if not idx_opt:
        return
    ref ent = entries[idx_opt.value()]

    if ent.entity_type == 102 and len(ent.params) >= 2:
        var cnt = _iges_parse_int(ent.params[1], 0)
        for k in range(cnt):
            if 2 + k < len(ent.params):
                var cptr = _iges_parse_int(ent.params[2 + k], 0)
                _iges_parse_curve_2d_list(entries, de_to_idx, cptr, out_curves, depth + 1)
        return

    if ent.entity_type == 110 and len(ent.params) >= 7:
        var u0 = _iges_parse_f64(ent.params[1])
        var v0 = _iges_parse_f64(ent.params[2])
        var u1 = _iges_parse_f64(ent.params[4])
        var v1 = _iges_parse_f64(ent.params[5])
        out_curves.append(NurbsCurve2D.make_line(Vec2d(u0, v0), Vec2d(u1, v1)))
        return

    if ent.entity_type == 100 and len(ent.params) >= 8:
        var cx = _iges_parse_f64(ent.params[2])
        var cy = _iges_parse_f64(ent.params[3])
        var x2 = _iges_parse_f64(ent.params[4])
        var y2 = _iges_parse_f64(ent.params[5])
        var x3 = _iges_parse_f64(ent.params[6])
        var y3 = _iges_parse_f64(ent.params[7])
        var rad = sqrt((x2 - cx) * (x2 - cx) + (y2 - cy) * (y2 - cy))
        if rad <= 1.0e-12:
            return
        var a0 = atan2(y2 - cy, x2 - cx)
        var a1 = atan2(y3 - cy, x3 - cx)
        if sqrt((x3 - x2) * (x3 - x2) + (y3 - y2) * (y3 - y2)) <= 1.0e-9 * max(rad, 1.0):
            a1 = a0 + GEOM_TAU
        else:
            while a1 <= a0 + 1.0e-12:
                a1 += GEOM_TAU
        out_curves.append(NurbsCurve2D.make_circle_arc(Vec2d(cx, cy), rad, a0, a1))
        return

    if ent.entity_type == 126 and len(ent.params) >= 7:
        var K = _iges_parse_int(ent.params[1], -1)
        var M = _iges_parse_int(ent.params[2], -1)
        if K < 1 or M < 1:
            return
        var n_pts = K + 1
        var n_knots = K + M + 2
        if len(ent.params) < 7 + n_knots + n_pts + 3 * n_pts:
            return
        var pos = 7
        var knots = List[Float64](capacity=n_knots)
        for _ in range(n_knots):
            knots.append(_iges_parse_f64(ent.params[pos]))
            pos += 1
        var weights = List[Float64](capacity=n_pts)
        for _ in range(n_pts):
            var w = _iges_parse_f64(ent.params[pos], 1.0)
            weights.append(w if abs(w) > 1.0e-15 else 1.0)
            pos += 1
        var pts2 = List[Vec2d](capacity=n_pts)
        for _ in range(n_pts):
            var pu = _iges_parse_f64(ent.params[pos])
            var pv = _iges_parse_f64(ent.params[pos + 1])
            pos += 3
            pts2.append(Vec2d(pu, pv))
        out_curves.append(NurbsCurve2D.from_points_weights(M, knots, pts2, weights))


def _iges_collect_uv_curve_des(
    entries: List[_IgesDE],
    de_to_idx: Dict[Int, Int],
    de_ptr: Int,
    mut uv_des: Dict[Int, Bool],
    depth: Int = 0,
):
    if depth > 8 or de_ptr <= 0:
        return
    uv_des[de_ptr] = True
    var idx_opt = de_to_idx.get(de_ptr)
    if not idx_opt:
        return
    ref ent = entries[idx_opt.value()]
    if ent.entity_type == 102 and len(ent.params) >= 2:
        var cnt = _iges_parse_int(ent.params[1], 0)
        for k in range(cnt):
            if 2 + k < len(ent.params):
                _iges_collect_uv_curve_des(
                    entries, de_to_idx, _iges_parse_int(ent.params[2 + k], 0), uv_des, depth + 1
                )


def _iges_build_revolve_nurbs(
    profile: NurbsCurve3D,
    ax_orig: Vec3d,
    ax_dir: Vec3d,
    sa: Float64,
    ta: Float64,
) -> NurbsSurface3D:
    """Exact Piegl & Tiller Algorithm A8.1 rational NURBS surface of revolution over `[sa, ta]`."""
    var ax = _norm_f64(ax_dir)
    var num_v = len(profile.ctrl_pts)
    if num_v < 2:
        return NurbsSurface3D()

    var sweep = ta - sa
    if abs(sweep) < 1.0e-12:
        sweep = GEOM_TAU
    var abs_sw = abs(sweep)
    var n_arcs: Int
    if abs_sw <= 0.5 * GEOM_PI + 1.0e-12:
        n_arcs = 1
    elif abs_sw <= GEOM_PI + 1.0e-12:
        n_arcs = 2
    elif abs_sw <= 1.5 * GEOM_PI + 1.0e-12:
        n_arcs = 3
    else:
        n_arcs = 4

    var dtheta = sweep / Float64(n_arcs)
    var w1 = cos(0.5 * dtheta)
    var tan_half = sin(0.5 * dtheta) / w1
    var num_u = 2 * n_arcs + 1

    var cx = List[Float64](capacity=num_u)
    var cy = List[Float64](capacity=num_u)
    var wu = List[Float64](capacity=num_u)

    var theta = sa
    cx.append(cos(theta))
    cy.append(sin(theta))
    wu.append(1.0)
    for _ in range(n_arcs):
        var t_next = theta + dtheta
        var x0 = cos(theta)
        var y0 = sin(theta)
        var tx0 = -sin(theta)
        var ty0 = cos(theta)
        cx.append(x0 + tx0 * tan_half)
        cy.append(y0 + ty0 * tan_half)
        wu.append(w1)
        cx.append(cos(t_next))
        cy.append(sin(t_next))
        wu.append(1.0)
        theta = t_next

    var knots_u = List[Float64](capacity=num_u + 3)
    for _ in range(3):
        knots_u.append(sa)
    for seg in range(1, n_arcs):
        var kv = sa + sweep * (Float64(seg) / Float64(n_arcs))
        knots_u.append(kv)
        knots_u.append(kv)
    for _ in range(3):
        knots_u.append(sa + sweep)

    var o_pts = List[Vec3d](capacity=num_v)
    var ex_dirs = List[Vec3d](capacity=num_v)
    var ey_dirs = List[Vec3d](capacity=num_v)
    var radii = List[Float64](capacity=num_v)
    var p_weights = List[Float64](capacity=num_v)

    for j in range(num_v):
        var pj = profile.ctrl_pts[j].to_vec3d()
        var wj = profile.ctrl_pts[j].w
        var zj = (pj - ax_orig).dot(ax)
        var oj = ax_orig + ax * zj
        var rv = pj - oj
        var rj = rv.length()
        o_pts.append(oj)
        radii.append(rj)
        p_weights.append(wj)
        if rj > 1.0e-12:
            var ex = rv * (1.0 / rj)
            ex_dirs.append(ex)
            ey_dirs.append(ax.cross(ex))
        else:
            ex_dirs.append(Vec3d(0.0, 0.0, 0.0))
            ey_dirs.append(Vec3d(0.0, 0.0, 0.0))

    var cpts = List[Vec4d](capacity=num_u * num_v)
    for i in range(num_u):
        var wui = wu[i]
        var cxi = cx[i]
        var cyi = cy[i]
        for j in range(num_v):
            var q = o_pts[j] + (ex_dirs[j] * cxi + ey_dirs[j] * cyi) * radii[j]
            cpts.append(Vec4d.from_point_weight(q, wui * p_weights[j]))

    return NurbsSurface3D(2, profile.degree, knots_u, profile.knots, num_u, num_v, cpts)


def _iges_parse_surface_3d(
    entries: List[_IgesDE],
    de_to_idx: Dict[Int, Int],
    de_ptr: Int,
    parent_xf: _IgesMat34,
    scale: Float64,
) -> Tuple[Bool, Bool, NurbsSurface3D, AnalyticSurf3D]:
    """Parse IGES 128 (NURBS Surface), 120 (Revolved), 122 (Tabulated Cylinder), or 108 (Plane).

    Returns `(ok, is_nurbs, nurbs_surf, analytic_surf)`.
    """
    var dummy_plane = AnalyticSurf3D.make_plane(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    var idx_opt = de_to_idx.get(de_ptr)
    if not idx_opt:
        return (False, True, NurbsSurface3D(), dummy_plane)
    ref ent = entries[idx_opt.value()]
    var xf = parent_xf.compose(_iges_resolve_xform(entries, de_to_idx, ent.xform_ptr))

    # 128: Rational B-Spline Surface (IGES 5.3 §4.24: U index i varies fastest, V index j varies slowest!)
    if ent.entity_type == 128 and len(ent.params) >= 10:
        var K1 = _iges_parse_int(ent.params[1], -1)
        var K2 = _iges_parse_int(ent.params[2], -1)
        var M1 = _iges_parse_int(ent.params[3], -1)
        var M2 = _iges_parse_int(ent.params[4], -1)
        if K1 < 1 or K2 < 1 or M1 < 1 or M2 < 1:
            return (False, True, NurbsSurface3D(), dummy_plane)
        var num_u = K1 + 1
        var num_v = K2 + 1
        var n_ku = K1 + M1 + 2
        var n_kv = K2 + M2 + 2
        var n_cp = num_u * num_v
        var need = 10 + n_ku + n_kv + n_cp + 3 * n_cp
        if len(ent.params) < need:
            return (False, True, NurbsSurface3D(), dummy_plane)

        var pos = 10
        var knots_u = List[Float64](capacity=n_ku)
        for _ in range(n_ku):
            knots_u.append(_iges_parse_f64(ent.params[pos]))
            pos += 1
        var knots_v = List[Float64](capacity=n_kv)
        for _ in range(n_kv):
            knots_v.append(_iges_parse_f64(ent.params[pos]))
            pos += 1

        var w_iges = List[Float64](capacity=n_cp)
        for _ in range(n_cp):
            var w = _iges_parse_f64(ent.params[pos], 1.0)
            w_iges.append(w if abs(w) > 1.0e-15 else 1.0)
            pos += 1

        var p_iges = List[Vec3d](capacity=n_cp)
        for _ in range(n_cp):
            var px = _iges_parse_f64(ent.params[pos])
            var py = _iges_parse_f64(ent.params[pos + 1])
            var pz = _iges_parse_f64(ent.params[pos + 2])
            pos += 3
            p_iges.append(xf.apply_point(Vec3d(px, py, pz), scale))

        # Transpose IGES (j * num_u + i) -> Flint NurbsSurface3D (i * num_v + j)
        var cpts = List[Vec4d](capacity=n_cp)
        for i in range(num_u):
            for j in range(num_v):
                var src_idx = j * num_u + i
                cpts.append(Vec4d.from_point_weight(p_iges[src_idx], w_iges[src_idx]))

        return (True, True, NurbsSurface3D(M1, M2, knots_u, knots_v, num_u, num_v, cpts), dummy_plane)

    # 120: Surface of Revolution (L_ptr, C_ptr, SA, TA)
    if ent.entity_type == 120 and len(ent.params) >= 5:
        var l_ptr = _iges_parse_int(ent.params[1], 0)
        var c_ptr = _iges_parse_int(ent.params[2], 0)
        var sa = _iges_parse_f64(ent.params[3], 0.0)
        var ta = _iges_parse_f64(ent.params[4], GEOM_TAU)
        var axis_res = _iges_parse_curve_3d(entries, de_to_idx, l_ptr, _IgesMat34.identity(), 1.0)
        var prof_res = _iges_parse_curve_3d(entries, de_to_idx, c_ptr, _IgesMat34.identity(), 1.0)
        if not axis_res[0] or not prof_res[0]:
            return (False, True, NurbsSurface3D(), dummy_plane)
        var adom = axis_res[1].domain()
        var a0 = axis_res[1].eval_point(adom.u)
        var a1 = axis_res[1].eval_point(adom.v)
        var adir = _norm_f64(a1 - a0)
        var local_rev = _iges_build_revolve_nurbs(prof_res[1], a0, adir, sa, ta)
        if len(local_rev.ctrl_pts) == 0:
            return (False, True, NurbsSurface3D(), dummy_plane)
        return (True, True, _iges_transform_surface_3d(local_rev, xf, scale), dummy_plane)

    # 122: Tabulated Cylinder (DE_ptr, LX, LY, LZ)
    if ent.entity_type == 122 and len(ent.params) >= 5:
        var c_ptr = _iges_parse_int(ent.params[1], 0)
        var lx = _iges_parse_f64(ent.params[2])
        var ly = _iges_parse_f64(ent.params[3])
        var lz = _iges_parse_f64(ent.params[4])
        var dir_res = _iges_parse_curve_3d(entries, de_to_idx, c_ptr, _IgesMat34.identity(), 1.0)
        if not dir_res[0]:
            return (False, True, NurbsSurface3D(), dummy_plane)
        var prof = dir_res[1].copy()
        var p_start = prof.eval_point(prof.domain().u)
        var ext_vec = Vec3d(lx, ly, lz) - p_start
        var num_u = len(prof.ctrl_pts)
        var kv = List[Float64](capacity=4)
        kv.append(0.0); kv.append(0.0); kv.append(1.0); kv.append(1.0)
        var cpts = List[Vec4d](capacity=num_u * 2)
        for i in range(num_u):
            var pi = prof.ctrl_pts[i].to_vec3d()
            var wi = prof.ctrl_pts[i].w
            cpts.append(Vec4d.from_point_weight(xf.apply_point(pi, scale), wi))
            cpts.append(Vec4d.from_point_weight(xf.apply_point(pi + ext_vec, scale), wi))
        return (
            True,
            True,
            NurbsSurface3D(prof.degree, 1, prof.knots, kv, num_u, 2, cpts),
            dummy_plane,
        )

    # 108: Plane (A, B, C, D, PTR, X, Y, Z, SIZE)
    if ent.entity_type == 108 and len(ent.params) >= 5:
        var A = _iges_parse_f64(ent.params[1])
        var B = _iges_parse_f64(ent.params[2])
        var C = _iges_parse_f64(ent.params[3])
        var D = _iges_parse_f64(ent.params[4])
        var n_raw = Vec3d(A, B, C)
        var n_len = n_raw.length()
        if n_len <= 1.0e-15:
            return (False, False, NurbsSurface3D(), dummy_plane)
        var n_loc = n_raw * (1.0 / n_len)
        var orig_loc = n_loc * (D / n_len)
        if len(ent.params) >= 9:
            var px = _iges_parse_f64(ent.params[6])
            var py = _iges_parse_f64(ent.params[7])
            var pz = _iges_parse_f64(ent.params[8])
            var cand = Vec3d(px, py, pz)
            if abs(n_raw.dot(cand) - D) <= 1.0e-5 * max(1.0, abs(D)):
                orig_loc = cand
        var p_m = xf.apply_point(orig_loc, scale)
        var n_m = xf.apply_dir(n_loc)
        return (True, False, NurbsSurface3D(), AnalyticSurf3D.make_plane(p_m, n_m))

    return (False, True, NurbsSurface3D(), dummy_plane)


def _iges_lift_2d_curve_on_face(
    face: TrimmedFace,
    c2: NurbsCurve2D,
) -> NurbsCurve3D:
    """Lift a 2D UV `NurbsCurve2D` to an exact/fitted 3D `NurbsCurve3D` on `face`."""
    var dom = c2.domain()
    var uv0 = c2.eval_point(dom.u)
    var uv1 = c2.eval_point(dom.v)
    var p0 = face.eval_point(uv0.u, uv0.v)
    var p1 = face.eval_point(uv1.u, uv1.v)

    # Check if linear in 3D (exact for bilinear NURBS & planes!)
    var is_lin = True
    var d_chord = p1 - p0
    var clen = d_chord.length()
    for k in range(1, 8):
        var frac = Float64(k) / 8.0
        var t = dom.u + (dom.v - dom.u) * frac
        var uv = c2.eval_point(t)
        var pk = face.eval_point(uv.u, uv.v)
        var pl = p0 + d_chord * frac
        if vec3d_dist(pk, pl) > max(1.0e-6, clen * 1.0e-5):
            is_lin = False
            break
    if is_lin:
        return NurbsCurve3D.make_line(p0, p1)

    # Fit cubic B-spline through 13 sampled 3D points on S(c2(t))
    comptime N_FIT: Int = 13
    var pts = List[Vec3d](capacity=N_FIT)
    var params = List[Float64](capacity=N_FIT)
    for k in range(N_FIT):
        var frac = Float64(k) / Float64(N_FIT - 1)
        var t = dom.u + (dom.v - dom.u) * frac
        var uv = c2.eval_point(t)
        pts.append(face.eval_point(uv.u, uv.v))
        params.append(frac)

    var p = 3
    var knots = make_averaged_knots(params, p)
    var A = List[Float64](length=N_FIT * N_FIT, fill=0.0)
    var B = List[Float64](length=N_FIT * 3, fill=0.0)
    for r in range(N_FIT):
        var span = find_span(N_FIT - 1, p, params[r], knots)
        var N = basis_funs(span, params[r], p, knots)
        for j in range(p + 1):
            A[r * N_FIT + (span - p + j)] = N[j]
        B[r * 3 + 0] = pts[r].x
        B[r * 3 + 1] = pts[r].y
        B[r * 3 + 2] = pts[r].z
    var X = solve_linear_multi_rhs(A, B, N_FIT, 3)
    var cpts = List[Vec4d](capacity=N_FIT)
    for r in range(N_FIT):
        cpts.append(Vec4d(X[r * 3 + 0], X[r * 3 + 1], X[r * 3 + 2], 1.0))
    return NurbsCurve3D(p, knots, cpts)


def _iges_build_natural_uv_loop(face: TrimmedFace) -> UVLoop:
    var loop = UVLoop(True)
    var u0 = 0.0; var u1 = 1.0
    var v0 = 0.0; var v1 = 1.0
    if face.use_nurbs:
        var du = face.nurbs_surf.domain_u()
        var dv = face.nurbs_surf.domain_v()
        u0 = du.u; u1 = du.v
        v0 = dv.u; v1 = dv.v
    var c0 = NurbsCurve2D.make_line(Vec2d(u0, v0), Vec2d(u1, v0))
    var c1 = NurbsCurve2D.make_line(Vec2d(u1, v0), Vec2d(u1, v1))
    var c2 = NurbsCurve2D.make_line(Vec2d(u1, v1), Vec2d(u0, v1))
    var c3 = NurbsCurve2D.make_line(Vec2d(u0, v1), Vec2d(u0, v0))
    var segs = List[NurbsCurve2D]()
    segs.append(c0^); segs.append(c1^); segs.append(c2^); segs.append(c3^)
    for k in range(4):
        var pc = PCurve2D(segs[k], 0.0, 1.0)
        var crv3 = _iges_lift_2d_curve_on_face(face, segs[k])
        loop.add_coedge(CoEdge(-1, crv3, pc, True))
    return loop^


def _iges_parse_142_loop(
    entries: List[_IgesDE],
    de_to_idx: Dict[Int, Int],
    de_142: Int,
    face: TrimmedFace,
    is_outer: Bool,
) -> UVLoop:
    var loop = UVLoop(is_outer)
    var idx_opt = de_to_idx.get(de_142)
    if not idx_opt:
        return loop^
    ref ent = entries[idx_opt.value()]
    if ent.entity_type != 142 or len(ent.params) < 5:
        return loop^

    var bptr = _iges_parse_int(ent.params[3], 0)
    var c2_list = List[NurbsCurve2D]()
    if bptr > 0:
        _iges_parse_curve_2d_list(entries, de_to_idx, bptr, c2_list)

    for k in range(len(c2_list)):
        var c2_norm = _step_normalize_nurbs_curve_2d(c2_list[k])
        var pc = PCurve2D(c2_norm, 0.0, 1.0)
        var c3 = _iges_lift_2d_curve_on_face(face, c2_norm)
        loop.add_coedge(CoEdge(-1, c3, pc, True))

    if len(loop.coedges) > 0:
        var sa = loop.signed_area(16)
        if is_outer and sa < 0.0:
            loop = _step_reverse_uv_loop(loop)
        elif (not is_outer) and sa > 0.0:
            loop = _step_reverse_uv_loop(loop)
    return loop^


def _iges_stitch_faces_to_solid(faces_in: List[TrimmedFace]) -> TrimmedBRepSolid:
    """Stitch `TrimmedFace`s into a canonical-edge watertight `TrimmedBRepSolid` with BFS orientation."""
    var solid = TrimmedBRepSolid()
    var nf = len(faces_in)
    if nf == 0:
        return solid^

    # Estimate model diagonal for weld tolerance
    var bmin = Vec3d(1.0e300, 1.0e300, 1.0e300)
    var bmax = Vec3d(-1.0e300, -1.0e300, -1.0e300)
    for fi in range(nf):
        var poly = faces_in[fi].outer_loop.sample_polygon(8)
        for k in range(len(poly)):
            var p = faces_in[fi].eval_point(poly[k].u, poly[k].v)
            bmin = Vec3d(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
            bmax = Vec3d(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
    var diag = (bmax - bmin).length()
    var weld_tol = max(1.0e-6, min(5.0e-4, diag * 1.0e-4))

    # Helper inline via canonical edge matching
    for fi in range(nf):
        var f = faces_in[fi].copy()

        # Process outer loop coedges
        for ci in range(len(f.outer_loop.coedges)):
            var ce = f.outer_loop.coedges[ci].copy()
            var c3 = ce.curve_3d.copy()
            var dom = c3.domain()
            var p0 = c3.eval_point(dom.u)
            var p1 = c3.eval_point(dom.v)
            var pm = c3.eval_point(0.5 * (dom.u + dom.v))
            var v0 = solid.add_vertex(p0, weld_tol)
            var v1 = solid.add_vertex(p1, weld_tol)

            var found_eid = -1
            var matched_rev = False
            for eid in range(len(solid.edges)):
                ref ex = solid.edges[eid]
                var ex_pm = ex.curve_3d.eval_point(0.5 * (ex.t0 + ex.t1))
                if ex.v0 == v0 and ex.v1 == v1 and vec3d_dist(ex_pm, pm) <= weld_tol * 4.0:
                    found_eid = eid
                    matched_rev = False
                    break
                if ex.v0 == v1 and ex.v1 == v0 and vec3d_dist(ex_pm, pm) <= weld_tol * 4.0:
                    found_eid = eid
                    matched_rev = True
                    break

            if found_eid >= 0:
                ce.edge_id = found_eid
                ce.curve_3d = solid.edges[found_eid].curve_3d.copy()
                if matched_rev:
                    var rev_c2 = _step_reverse_nurbs_curve_2d(ce.pcurve.curve)
                    ce.pcurve = PCurve2D(rev_c2, solid.edges[found_eid].t0, solid.edges[found_eid].t1)
                    ce.t0 = solid.edges[found_eid].t0
                    ce.t1 = solid.edges[found_eid].t1
                    ce.same_sense = not ce.same_sense
                else:
                    ce.t0 = solid.edges[found_eid].t0
                    ce.t1 = solid.edges[found_eid].t1
            else:
                var new_eid = solid.add_edge(v0, v1, c3, False)
                ce.edge_id = new_eid
                ce.t0 = solid.edges[new_eid].t0
                ce.t1 = solid.edges[new_eid].t1
            f.outer_loop.coedges[ci] = ce^

        # Process inner hole loop coedges
        for hi in range(len(f.inner_loops)):
            for ci in range(len(f.inner_loops[hi].coedges)):
                var ce = f.inner_loops[hi].coedges[ci].copy()
                var c3 = ce.curve_3d.copy()
                var dom = c3.domain()
                var p0 = c3.eval_point(dom.u)
                var p1 = c3.eval_point(dom.v)
                var pm = c3.eval_point(0.5 * (dom.u + dom.v))
                var v0 = solid.add_vertex(p0, weld_tol)
                var v1 = solid.add_vertex(p1, weld_tol)

                var found_eid = -1
                var matched_rev = False
                for eid in range(len(solid.edges)):
                    ref ex = solid.edges[eid]
                    var ex_pm = ex.curve_3d.eval_point(0.5 * (ex.t0 + ex.t1))
                    if ex.v0 == v0 and ex.v1 == v1 and vec3d_dist(ex_pm, pm) <= weld_tol * 4.0:
                        found_eid = eid
                        matched_rev = False
                        break
                    if ex.v0 == v1 and ex.v1 == v0 and vec3d_dist(ex_pm, pm) <= weld_tol * 4.0:
                        found_eid = eid
                        matched_rev = True
                        break

                if found_eid >= 0:
                    ce.edge_id = found_eid
                    ce.curve_3d = solid.edges[found_eid].curve_3d.copy()
                    if matched_rev:
                        var rev_c2 = _step_reverse_nurbs_curve_2d(ce.pcurve.curve)
                        ce.pcurve = PCurve2D(rev_c2, solid.edges[found_eid].t0, solid.edges[found_eid].t1)
                        ce.t0 = solid.edges[found_eid].t0
                        ce.t1 = solid.edges[found_eid].t1
                        ce.same_sense = not ce.same_sense
                    else:
                        ce.t0 = solid.edges[found_eid].t0
                        ce.t1 = solid.edges[found_eid].t1
                else:
                    var new_eid = solid.add_edge(v0, v1, c3, False)
                    ce.edge_id = new_eid
                    ce.t0 = solid.edges[new_eid].t0
                    ce.t1 = solid.edges[new_eid].t1
                f.inner_loops[hi].coedges[ci] = ce^

        solid.faces.append(f^)

    # BFS consistent face winding across shared canonical edges
    var n_edges = len(solid.edges)
    var e_faces = List[List[Int]](capacity=n_edges)
    var e_senses = List[List[Bool]](capacity=n_edges)
    for _ in range(n_edges):
        e_faces.append(List[Int]())
        e_senses.append(List[Bool]())

    for fi in range(len(solid.faces)):
        ref fl = solid.faces[fi].outer_loop
        for ci in range(len(fl.coedges)):
            var eid = fl.coedges[ci].edge_id
            if eid >= 0 and eid < n_edges:
                e_faces[eid].append(fi)
                e_senses[eid].append(fl.coedges[ci].same_sense)

    var visited = List[Bool](length=len(solid.faces), fill=False)
    for start_f in range(len(solid.faces)):
        if visited[start_f]:
            continue
        var queue = List[Int]()
        queue.append(start_f)
        visited[start_f] = True
        var qhead = 0
        while qhead < len(queue):
            var cur = queue[qhead]
            qhead += 1
            var cur_ss = solid.faces[cur].same_sense
            ref cur_loop = solid.faces[cur].outer_loop
            for ci in range(len(cur_loop.coedges)):
                var eid = cur_loop.coedges[ci].edge_id
                if eid < 0 or eid >= n_edges:
                    continue
                if len(e_faces[eid]) != 2:
                    continue
                var ce_cur_sense = cur_loop.coedges[ci].same_sense
                var dir_cur = (cur_ss == ce_cur_sense)
                for k in range(2):
                    var nbr = e_faces[eid][k]
                    if nbr == cur or visited[nbr]:
                        continue
                    var ce_nbr_sense = e_senses[eid][k]
                    # Adjacent face must traverse shared edge in OPPOSITE 3D direction: dir_nbr != dir_cur
                    var want_dir_nbr = not dir_cur
                    solid.faces[nbr].same_sense = (want_dir_nbr == ce_nbr_sense)
                    visited[nbr] = True
                    queue.append(nbr)

    solid.ensure_face_metadata("iges")
    solid.recompute_aabbs()

    # If watertight closed shell has negative signed volume, flip all faces outward
    var ctol = max(1.0e-4, min(0.02, max(diag, 1.0e-3) * 0.02))
    var m_chk = tessellate_trimmed_brep_watertight(solid, ctol)
    if m_chk.open_edges == 0 and m_chk.non_manifold_edges == 0 and m_chk.volume < -1.0e-12:
        for fi in range(len(solid.faces)):
            solid.faces[fi].same_sense = not solid.faces[fi].same_sense

    return solid^


def _iges_update_bbox(
    mut has_bb: Bool,
    mut bmin: Vec3d,
    mut bmax: Vec3d,
    p: Vec3d,
):
    if not has_bb:
        bmin = p
        bmax = p
        has_bb = True
    else:
        bmin = Vec3d(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
        bmax = Vec3d(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))


def iges_import_v6(iges_text: String) raises -> IgesImportResult:
    """Strict 80-column IGES 5.3 parser & B-Rep/NURBS importer.

    Parses `S`/`G`/`D`/`P`/`T` sections with terminate count validation, Global delimiters & units,
    chained `124` SE(3) transforms, `110` Line, `100` Circular Arc, `126` Rational B-Spline Curve,
    `128` Rational B-Spline Surface, `120` Surface of Revolution, `122` Tabulated Cylinder,
    `108` Plane, `142`/`144` Trimmed Parametric Surfaces, and `186` MSBO solids, stitching closed
    trimmed shells into watertight `TrimmedBRepSolid`s.
    """
    var res = IgesImportResult()
    var bytes = iges_text.as_bytes()
    var n_bytes = len(bytes)
    if n_bytes == 0:
        res.error_msg = "Empty IGES input"
        return res^

    # 1. Split into lines and classify by Column 73 (0-indexed 72) section letter
    var s_count = 0
    var g_count = 0
    var d_lines = List[String]()
    var p_lines = List[String]()
    var global_raw = String("")
    var has_term = False
    var term_line = String("")

    var pos = 0
    while pos < n_bytes:
        var line_start = pos
        while pos < n_bytes and bytes[pos] != UInt8(ord("\n")):
            pos += 1
        var line_end = pos
        if line_end > line_start and bytes[line_end - 1] == UInt8(ord("\r")):
            line_end -= 1
        if pos < n_bytes and bytes[pos] == UInt8(ord("\n")):
            pos += 1

        if line_end == line_start:
            continue
        var line = String(iges_text[byte=line_start:line_end])
        if line.byte_length() < 73:
            res.error_msg = "IGES line shorter than 73 columns"
            return res^
        var sec = line.as_bytes()[72]
        if sec == UInt8(ord("S")):
            s_count += 1
        elif sec == UInt8(ord("G")):
            g_count += 1
            global_raw += _iges_slice_cols(line, 0, 72)
        elif sec == UInt8(ord("D")):
            d_lines.append(line^)
        elif sec == UInt8(ord("P")):
            p_lines.append(line^)
        elif sec == UInt8(ord("T")):
            has_term = True
            term_line = line^

    var d_count = len(d_lines)
    var p_count = len(p_lines)
    if d_count % 2 != 0:
        res.error_msg = "IGES Directory Entry section has odd line count"
        return res^

    # Validate Terminate (`T`) section counts if present
    if has_term:
        var t_s = _iges_parse_int(_iges_slice_cols(term_line, 1, 8), -1)
        var t_g = _iges_parse_int(_iges_slice_cols(term_line, 9, 16), -1)
        var t_d = _iges_parse_int(_iges_slice_cols(term_line, 17, 24), -1)
        var t_p = _iges_parse_int(_iges_slice_cols(term_line, 25, 32), -1)
        if (t_s >= 0 and t_s != s_count) or (t_g >= 0 and t_g != g_count) or (
            t_d >= 0 and t_d != d_count
        ) or (t_p >= 0 and t_p != p_count):
            res.error_msg = "IGES Terminate section line counts mismatch"
            return res^

    # 2. Parse Global section delimiters & unit scale
    var ginfo = _iges_parse_global(global_raw)
    var p_delim = ginfo[0]
    var r_delim = ginfo[1]
    res.unit_flag = ginfo[2]
    res.unit_name = ginfo[3]
    res.unit_scale_m = ginfo[4]
    var model_scale = ginfo[5]
    var coord_scale = res.unit_scale_m / model_scale if model_scale > 1.0e-12 else res.unit_scale_m

    # 3. Parse Directory Entries (2 lines per entity, 8-char fields)
    var n_ents = d_count // 2
    var entries = List[_IgesDE](capacity=n_ents)
    var de_to_idx = Dict[Int, Int]()

    for ei in range(n_ents):
        ref l1 = d_lines[ei * 2]
        ref l2 = d_lines[ei * 2 + 1]
        var de = _IgesDE()
        var seq1 = _iges_parse_int(_iges_slice_cols(l1, 73, 80), ei * 2 + 1)
        de.de_seq = seq1
        de.entity_type = _iges_parse_int(_iges_slice_cols(l1, 0, 8), 0)
        de.param_ptr = _iges_parse_int(_iges_slice_cols(l1, 8, 16), 0)
        de.xform_ptr = _iges_parse_int(_iges_slice_cols(l1, 48, 56), 0)
        de.status = _iges_trim_ascii(_iges_slice_cols(l1, 64, 72))
        de.param_lines = _iges_parse_int(_iges_slice_cols(l2, 24, 32), 0)
        de.form_num = _iges_parse_int(_iges_slice_cols(l2, 32, 40), 0)
        de.label = _iges_trim_ascii(_iges_slice_cols(l2, 56, 64))
        de_to_idx[de.de_seq] = ei
        entries.append(de^)

    res.entity_count = n_ents

    # 4. Group Parameter Data (`P`) lines by DE pointer in cols 65–72
    var p_raw_by_idx = List[String](length=n_ents, fill=String(""))
    for pi in range(p_count):
        ref pl = p_lines[pi]
        var de_ptr = _iges_parse_int(_iges_slice_cols(pl, 64, 72), -1)
        var idx_opt = de_to_idx.get(de_ptr)
        if idx_opt:
            var eidx = idx_opt.value()
            p_raw_by_idx[eidx] += _iges_slice_cols(pl, 0, 64)

    for ei in range(n_ents):
        if p_raw_by_idx[ei].byte_length() > 0:
            entries[ei].params = _iges_parse_params(p_raw_by_idx[ei], p_delim, r_delim)

    # 5. Identify pure 2D UV trim curve DEs referenced as BPTR of 142 entities
    var uv_only_des = Dict[Int, Bool]()
    for ei in range(n_ents):
        if entries[ei].entity_type == 142 and len(entries[ei].params) >= 4:
            var bptr = _iges_parse_int(entries[ei].params[3], 0)
            if bptr > 0:
                _iges_collect_uv_curve_des(entries, de_to_idx, bptr, uv_only_des)

    # 6. Convert all geometric entities & collect trimmed faces
    var has_bb = False
    var bmin = Vec3d(0.0, 0.0, 0.0)
    var bmax = Vec3d(0.0, 0.0, 0.0)
    var trimmed_faces = List[TrimmedFace]()
    var id_xf = _IgesMat34.identity()

    for ei in range(n_ents):
        var etype = entries[ei].entity_type
        var de_seq = entries[ei].de_seq

        if etype == 124:
            res.transforms += 1
        elif etype == 110 or etype == 100 or etype == 126:
            if uv_only_des.get(de_seq).or_else(False):
                continue
            var cres = _iges_parse_curve_3d(entries, de_to_idx, de_seq, id_xf, coord_scale)
            if cres[0]:
                var crv = cres[1].copy()
                var dom = crv.domain()
                for s in range(17):
                    var t = dom.u + (dom.v - dom.u) * (Float64(s) / 16.0)
                    _iges_update_bbox(has_bb, bmin, bmax, crv.eval_point(t))
                res.curves.append(crv^)
                if etype == 110:
                    res.lines += 1
                elif etype == 100:
                    res.arcs += 1
                else:
                    res.nurbs_curves += 1
        elif etype == 128 or etype == 120 or etype == 122:
            var sres = _iges_parse_surface_3d(entries, de_to_idx, de_seq, id_xf, coord_scale)
            if sres[0] and sres[1]:
                var surf = sres[2].copy()
                var du = surf.domain_u()
                var dv = surf.domain_v()
                for iu in range(9):
                    var u = du.u + (du.v - du.u) * (Float64(iu) / 8.0)
                    for iv in range(9):
                        var v = dv.u + (dv.v - dv.u) * (Float64(iv) / 8.0)
                        _iges_update_bbox(has_bb, bmin, bmax, surf.eval_point(u, v))
                res.surfaces.append(surf^)
                if etype == 128:
                    res.nurbs_surfaces += 1
                elif etype == 120:
                    res.revolved_surfaces += 1
                else:
                    res.extruded_surfaces += 1
        elif etype == 108:
            res.planes += 1
        elif etype == 144 and len(entries[ei].params) >= 5:
            var pts_ptr = _iges_parse_int(entries[ei].params[1], 0)
            var n1 = _iges_parse_int(entries[ei].params[2], 0)
            var n2 = _iges_parse_int(entries[ei].params[3], 0)
            var pto = _iges_parse_int(entries[ei].params[4], 0)
            var parent_xf = _iges_resolve_xform(entries, de_to_idx, entries[ei].xform_ptr)
            var sres = _iges_parse_surface_3d(entries, de_to_idx, pts_ptr, parent_xf, coord_scale)
            if sres[0]:
                var face = (
                    TrimmedFace(sres[2], True) if sres[1] else TrimmedFace(sres[3], True)
                )
                var oloop: UVLoop
                if n1 == 1 and pto > 0:
                    oloop = _iges_parse_142_loop(entries, de_to_idx, pto, face, True)
                    if len(oloop.coedges) == 0:
                        oloop = _iges_build_natural_uv_loop(face)
                else:
                    oloop = _iges_build_natural_uv_loop(face)
                face.set_outer_loop(oloop)

                for hi in range(n2):
                    if 5 + hi < len(entries[ei].params):
                        var pti = _iges_parse_int(entries[ei].params[5 + hi], 0)
                        if pti > 0:
                            var hloop = _iges_parse_142_loop(entries, de_to_idx, pti, face, False)
                            if len(hloop.coedges) > 0:
                                face.add_inner_loop(hloop)

                trimmed_faces.append(face^)
                res.trimmed_surfaces += 1
        elif etype == 186 and len(entries[ei].params) >= 2:
            res.msbo_solids += 1
            var shell_ptr = _iges_parse_int(entries[ei].params[1], 0)
            var sh_idx = de_to_idx.get(shell_ptr)
            if sh_idx and entries[sh_idx.value()].entity_type == 514:
                ref sh_ent = entries[sh_idx.value()]
                var n_f = _iges_parse_int(sh_ent.params[1], 0) if len(sh_ent.params) >= 2 else 0
                var msbo_faces = List[TrimmedFace]()
                var msbo_xf = _iges_resolve_xform(entries, de_to_idx, entries[ei].xform_ptr)
                for fk in range(n_f):
                    if 2 + 2 * fk >= len(sh_ent.params):
                        break
                    var f_ptr = _iges_parse_int(sh_ent.params[2 + 2 * fk], 0)
                    var f_of = _iges_parse_int(sh_ent.params[3 + 2 * fk], 1) if (3 + 2 * fk < len(sh_ent.params)) else 1
                    var f_idx = de_to_idx.get(f_ptr)
                    if not f_idx or entries[f_idx.value()].entity_type != 510:
                        continue
                    ref f_ent = entries[f_idx.value()]
                    if len(f_ent.params) < 2:
                        continue
                    var s_ptr = _iges_parse_int(f_ent.params[1], 0)
                    var sres = _iges_parse_surface_3d(entries, de_to_idx, s_ptr, msbo_xf, coord_scale)
                    if sres[0]:
                        var tf = (
                            TrimmedFace(sres[2], f_of != 0)
                            if sres[1]
                            else TrimmedFace(sres[3], f_of != 0)
                        )
                        tf.set_outer_loop(_iges_build_natural_uv_loop(tf))
                        msbo_faces.append(tf^)
                if len(msbo_faces) > 0:
                    var m_solid = _iges_stitch_faces_to_solid(msbo_faces)
                    _iges_update_bbox(has_bb, bmin, bmax, m_solid.aabb_min)
                    _iges_update_bbox(has_bb, bmin, bmax, m_solid.aabb_max)
                    res.solids.append(m_solid^)

    # 7. Stitch collected 144 Trimmed Surfaces into watertight TrimmedBRepSolid
    if len(trimmed_faces) > 0:
        var stitched = _iges_stitch_faces_to_solid(trimmed_faces)
        _iges_update_bbox(has_bb, bmin, bmax, stitched.aabb_min)
        _iges_update_bbox(has_bb, bmin, bmax, stitched.aabb_max)
        res.solids.append(stitched^)

    if has_bb:
        res.bbox_min = Vec3(Float32(bmin.x), Float32(bmin.y), Float32(bmin.z))
        res.bbox_max = Vec3(Float32(bmax.x), Float32(bmax.y), Float32(bmax.z))

    res.ok = True
    return res^
