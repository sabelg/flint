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
from std.math import abs, cos, floor, isfinite, max, min, round, sqrt
from std.memory import bitcast

from flint.core.math import Vec2, Vec3
from flint.procedural.brep import (
    AnalyticSurface,
    BRepFace,
    BRepSolid,
    SURFACE_PLANE,
    Vec3d,
    Wire2D,
    brep_box,
    brep_cylinder,
    brep_extrude,
    triangulate_brep_face,
    wire_circle,
    wire_rect,
)
from flint.procedural.brep_query import brep_measure, brep_validate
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
