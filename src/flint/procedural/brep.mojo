"""Clean-Room Pure-Mojo 1.2 Exact B-Rep Solid Kernel & Planar BSP CSG (`flint.procedural.brep`).

100% Pure Mojo 1.2 (zero C/C++/Rust/Wasm dependencies):
  - 2D Closed Wire Profiles (`Wire2D`): rectangle, rounded rectangle, circle, slot, regular polygon.
  - Explicit B-Rep Topology (`BRepSolid`, `BRepFace` with outer + inner hole loops & `face_id` tags).
  - Solid Constructors: `brep_box`, `brep_cylinder`, `brep_extrude` (with inner through-holes),
    `brep_revolve`, `brep_sweep`, `brep_shell`, `brep_polysolid_wall`.
  - Exact 64-bit Planar BSP Boolean CSG (`brep_union`, `brep_subtract`, `brep_intersect`) with
    spatial vertex welding and collinear T-junction stitching so boolean solids remain watertight.
  - Hole-bridging ear-clipping tessellator (`brep_to_mesh`) outputting `NativeMesh`.
  - 5 built-in parametric CAD presets: `mounting_plate`, `flanged_pipe`, `hollow_enclosure`,
    `l_bracket`, `polysolid_room`.
"""
from std.collections import Dict, List
from std.math import abs, acos, atan2, cos, isfinite, max, min, sin, sqrt
from std.memory import bitcast

from flint.assets.model import NativeMesh
from flint.core.math import Quat, Vec2, Vec3

comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530

comptime BREP_BOOL_UNION: Int = 0
comptime BREP_BOOL_SUBTRACT: Int = 1
comptime BREP_BOOL_INTERSECT: Int = 2

comptime SURFACE_PLANE: Int = 0
comptime SURFACE_CYLINDER: Int = 1
comptime SURFACE_SPHERE: Int = 2
comptime SURFACE_CONE: Int = 3
comptime SURFACE_TORUS: Int = 4

comptime EDGE_LINE: Int = 0
comptime EDGE_CIRCLE: Int = 1
comptime EDGE_ARC: Int = 2


@fieldwise_init
struct Vec3d(Copyable, ImplicitlyCopyable, Movable):
    """Precision Float64 3D CAD coordinate vector."""
    var x: Float64
    var y: Float64
    var z: Float64

    def to_vec3(self) -> Vec3:
        return Vec3(Float32(self.x), Float32(self.y), Float32(self.z))

    @staticmethod
    def from_vec3(v: Vec3) -> Vec3d:
        return Vec3d(Float64(v.x), Float64(v.y), Float64(v.z))

    def __add__(self, o: Vec3d) -> Vec3d:
        return Vec3d(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: Vec3d) -> Vec3d:
        return Vec3d(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s: Float64) -> Vec3d:
        return Vec3d(self.x * s, self.y * s, self.z * s)

    def dot(self, o: Vec3d) -> Float64:
        return self.x * o.x + self.y * o.y + self.z * o.z

    def cross(self, o: Vec3d) -> Vec3d:
        return Vec3d(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    def length(self) -> Float64:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)


struct EdgeCurve(Copyable, ImplicitlyCopyable, Movable):
    """Precision Float64 analytic curve carrier (`LINE` / `CIRCLE` / `ARC`)."""
    var kind: Int
    var v0: Int
    var v1: Int
    var center: Vec3d
    var axis: Vec3d
    var radius: Float64
    var start_angle: Float64
    var end_angle: Float64

    def __init__(
        out self,
        kind: Int = EDGE_LINE,
        v0: Int = 0,
        v1: Int = 0,
        center: Vec3d = Vec3d(0.0, 0.0, 0.0),
        axis: Vec3d = Vec3d(0.0, 1.0, 0.0),
        radius: Float64 = 0.0,
        start_angle: Float64 = 0.0,
        end_angle: Float64 = 6.283185307179586,
    ):
        self.kind = kind
        self.v0 = v0
        self.v1 = v1
        self.center = center
        self.axis = axis
        self.radius = radius
        self.start_angle = start_angle
        self.end_angle = end_angle


struct AnalyticSurface(Copyable, ImplicitlyCopyable, Movable):
    """Precision Float64 analytic surface carrier (`PLANE` / `CYLINDER` / `SPHERE` / `CONE` / `TORUS`)."""
    var kind: Int
    var origin: Vec3d
    var axis: Vec3d
    var radius: Float64
    var half_angle_rad: Float64
    var minor_radius: Float64

    def __init__(
        out self,
        kind: Int = SURFACE_PLANE,
        origin: Vec3d = Vec3d(0.0, 0.0, 0.0),
        axis: Vec3d = Vec3d(0.0, 1.0, 0.0),
        radius: Float64 = 0.0,
        half_angle_rad: Float64 = 0.0,
        minor_radius: Float64 = 0.0,
    ):
        self.kind = kind
        self.origin = origin
        self.axis = axis
        self.radius = radius
        self.half_angle_rad = half_angle_rad
        self.minor_radius = minor_radius


# ---------------------------------------------------------------------------
# 2D Closed Wire Profiles
# ---------------------------------------------------------------------------

struct Wire2D(Copyable, Movable):
    """2D polyline/closed wire in the XZ plane `(x, z)`."""
    var points: List[Vec2]

    def __init__(out self):
        self.points = List[Vec2]()

    def __init__(out self, *, copy: Self):
        self.points = copy.points.copy()

    def signed_area(self) -> Float32:
        var n = len(self.points)
        if n < 3:
            return Float32(0.0)
        var s = Float32(0.0)
        for i in range(n):
            var a = self.points[i]
            var b = self.points[(i + 1) % n]
            s += a.x * b.y - b.x * a.y
        return s * Float32(0.5)

    def ensure_ccw(mut self):
        if self.signed_area() < Float32(0.0):
            var n = len(self.points)
            for i in range(n // 2):
                var tmp = self.points[i]
                self.points[i] = self.points[n - 1 - i]
                self.points[n - 1 - i] = tmp

    def ensure_cw(mut self):
        if self.signed_area() > Float32(0.0):
            var n = len(self.points)
            for i in range(n // 2):
                var tmp = self.points[i]
                self.points[i] = self.points[n - 1 - i]
                self.points[n - 1 - i] = tmp


def wire_rect(width: Float32, depth: Float32, center: Vec2 = Vec2()) -> Wire2D:
    var w = Wire2D()
    var hw = width * Float32(0.5)
    var hd = depth * Float32(0.5)
    w.points.append(Vec2(center.x - hw, center.y - hd))
    w.points.append(Vec2(center.x + hw, center.y - hd))
    w.points.append(Vec2(center.x + hw, center.y + hd))
    w.points.append(Vec2(center.x - hw, center.y + hd))
    w.ensure_ccw()
    return w^


def wire_rounded_rect(
    width: Float32, depth: Float32, radius: Float32, corner_segs: Int = 5, center: Vec2 = Vec2()
) -> Wire2D:
    var w = Wire2D()
    var hw = width * Float32(0.5)
    var hd = depth * Float32(0.5)
    var r = max(Float32(1e-4), min(radius, min(hw, hd) * Float32(0.95)))
    var cs = max(2, corner_segs)
    var cx = [hw - r, -hw + r, -hw + r, hw - r]
    var cy = [hd - r, hd - r, -hd + r, -hd + r]
    var a0 = [Float32(0.0), _PI * Float32(0.5), _PI, _PI * Float32(1.5)]
    for corner in range(4):
        for s in range(cs + 1):
            var ang = a0[corner] + (_PI * Float32(0.5)) * (Float32(s) / Float32(cs))
            w.points.append(Vec2(center.x + cx[corner] + cos(ang) * r, center.y + cy[corner] + sin(ang) * r))
    w.ensure_ccw()
    return w^


def wire_circle(radius: Float32, segs: Int = 20, center: Vec2 = Vec2()) -> Wire2D:
    var w = Wire2D()
    var n = max(6, segs)
    var r = max(Float32(1e-4), radius)
    for i in range(n):
        var ang = _TAU * (Float32(i) / Float32(n))
        w.points.append(Vec2(center.x + cos(ang) * r, center.y + sin(ang) * r))
    w.ensure_ccw()
    return w^


def wire_slot(length: Float32, width: Float32, arc_segs: Int = 8, center: Vec2 = Vec2()) -> Wire2D:
    var w = Wire2D()
    var r = max(Float32(1e-4), width * Float32(0.5))
    var half_span = max(Float32(0.0), (length - width) * Float32(0.5))
    var n = max(4, arc_segs)
    for i in range(n + 1):
        var ang = -_PI * Float32(0.5) + _PI * (Float32(i) / Float32(n))
        w.points.append(Vec2(center.x + half_span + cos(ang) * r, center.y + sin(ang) * r))
    for i in range(n + 1):
        var ang = _PI * Float32(0.5) + _PI * (Float32(i) / Float32(n))
        w.points.append(Vec2(center.x - half_span + cos(ang) * r, center.y + sin(ang) * r))
    w.ensure_ccw()
    return w^


def wire_regular_polygon(sides: Int, radius: Float32, center: Vec2 = Vec2()) -> Wire2D:
    return wire_circle(radius, max(3, sides), center)


# ---------------------------------------------------------------------------
# Explicit B-Rep Topology Structures
# ---------------------------------------------------------------------------

struct BRepFace(Copyable, Movable):
    """B-Rep face with outward normal, outer CCW loop, optional CW hole loops, `EdgeCurve` index bindings, and Float64 analytic surface."""
    var face_id: Int
    var outer: List[Int]
    var holes: List[List[Int]]
    var outer_edges: List[Int]
    var hole_edges: List[List[Int]]
    var normal: Vec3
    var tag: String
    var surface: AnalyticSurface

    def __init__(
        out self,
        face_id: Int = 0,
        normal: Vec3 = Vec3(0.0, 1.0, 0.0),
        tag: String = "",
        surface: AnalyticSurface = AnalyticSurface(),
    ):
        self.face_id = face_id
        self.outer = List[Int]()
        self.holes = List[List[Int]]()
        self.outer_edges = List[Int]()
        self.hole_edges = List[List[Int]]()
        self.normal = normal
        self.tag = tag
        self.surface = surface

    def __init__(out self, *, copy: Self):
        self.face_id = copy.face_id
        self.outer = copy.outer.copy()
        self.holes = List[List[Int]]()
        for i in range(len(copy.holes)):
            self.holes.append(copy.holes[i].copy())
        self.outer_edges = copy.outer_edges.copy()
        self.hole_edges = List[List[Int]]()
        for i in range(len(copy.hole_edges)):
            self.hole_edges.append(copy.hole_edges[i].copy())
        self.normal = copy.normal
        self.tag = copy.tag
        self.surface = copy.surface


struct BRepSolid(Copyable, Movable):
    """Exact closed B-Rep solid with Float32 + Float64 vertices, analytic faces, and edge curves."""
    var name: String
    var vertices: List[Vec3]
    var vertices_f64: List[Vec3d]
    var faces: List[BRepFace]
    var edge_curves: List[EdgeCurve]

    def __init__(out self, name: String = "Solid"):
        self.name = name
        self.vertices = List[Vec3]()
        self.vertices_f64 = List[Vec3d]()
        self.faces = List[BRepFace]()
        self.edge_curves = List[EdgeCurve]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.vertices = copy.vertices.copy()
        self.vertices_f64 = copy.vertices_f64.copy()
        self.faces = copy.faces.copy()
        self.edge_curves = copy.edge_curves.copy()

    def add_vertex(mut self, p: Vec3) -> Int:
        var idx = len(self.vertices)
        self.vertices.append(p)
        self.vertices_f64.append(Vec3d.from_vec3(p))
        return idx

    def add_vertex_f64(mut self, p: Vec3d) -> Int:
        var idx = len(self.vertices)
        self.vertices.append(p.to_vec3())
        self.vertices_f64.append(p)
        return idx

    def vertex_f64(self, idx: Int) -> Vec3d:
        if idx >= 0 and idx < len(self.vertices_f64):
            return self.vertices_f64[idx]
        return Vec3d.from_vec3(self.vertices[idx])

    def ensure_f64_sync(mut self):
        """Ensures `vertices_f64` has exact 1:1 length parity with `vertices`."""
        while len(self.vertices_f64) < len(self.vertices):
            var idx = len(self.vertices_f64)
            self.vertices_f64.append(Vec3d.from_vec3(self.vertices[idx]))

    def add_edge_curve(mut self, ec: EdgeCurve):
        self.edge_curves.append(ec)

    def add_edge_curve_indexed(mut self, ec: EdgeCurve) -> Int:
        var idx = len(self.edge_curves)
        self.edge_curves.append(ec)
        return idx

    def bind_face_edge_curves(mut self, create_lines: Bool = False):
        """Populates `outer_edges` and `hole_edges` on every face with shared `EdgeCurve` indices.

        Binds every loop segment matching an existing analytic curve (`EDGE_CIRCLE`/`EDGE_ARC`/`EDGE_LINE`).
        When `create_lines=True`, also materializes shared `EDGE_LINE` entries for straight segments.
        """
        self.ensure_f64_sync()
        var line_map = Dict[UInt64, Int]()
        for eci in range(len(self.edge_curves)):
            ref ec = self.edge_curves[eci]
            if ec.kind == EDGE_LINE and ec.v0 != ec.v1:
                var lo = ec.v0 if ec.v0 < ec.v1 else ec.v1
                var hi = ec.v1 if ec.v0 < ec.v1 else ec.v0
                line_map[(UInt64(lo) << 32) | UInt64(hi)] = eci

        for fi in range(len(self.faces)):
            var n_o = len(self.faces[fi].outer)
            var o_edges = List[Int](capacity=n_o)
            for k in range(n_o):
                var a = self.faces[fi].outer[k]
                var b = self.faces[fi].outer[(k + 1) % n_o]
                o_edges.append(self._resolve_edge_curve(a, b, line_map, create_lines))
            self.faces[fi].outer_edges = o_edges^

            var h_edges = List[List[Int]]()
            for hi in range(len(self.faces[fi].holes)):
                var nh = len(self.faces[fi].holes[hi])
                var he = List[Int](capacity=nh)
                for k in range(nh):
                    var a = self.faces[fi].holes[hi][k]
                    var b = self.faces[fi].holes[hi][(k + 1) % nh]
                    he.append(self._resolve_edge_curve(a, b, line_map, create_lines))
                h_edges.append(he^)
            self.faces[fi].hole_edges = h_edges^

    def _resolve_edge_curve(mut self, a: Int, b: Int, mut line_map: Dict[UInt64, Int], create_lines: Bool) -> Int:
        var lo = a if a < b else b
        var hi = b if a < b else a
        var plo = self.vertex_f64(lo)
        var phi = self.vertex_f64(hi)
        for eci in range(len(self.edge_curves)):
            ref ec = self.edge_curves[eci]
            if (ec.kind == EDGE_CIRCLE or ec.kind == EDGE_ARC) and ec.radius > 1.0e-7:
                var dlo = Vec3d(plo.x - ec.center.x, plo.y - ec.center.y, plo.z - ec.center.z)
                var dhi = Vec3d(phi.x - ec.center.x, phi.y - ec.center.y, phi.z - ec.center.z)
                var alo = dlo.x * ec.axis.x + dlo.y * ec.axis.y + dlo.z * ec.axis.z
                var ahi = dhi.x * ec.axis.x + dhi.y * ec.axis.y + dhi.z * ec.axis.z
                if abs(alo) <= 1.0e-3 and abs(ahi) <= 1.0e-3:
                    var rlo = sqrt(max(0.0, dlo.x * dlo.x + dlo.y * dlo.y + dlo.z * dlo.z - alo * alo))
                    var rhi = sqrt(max(0.0, dhi.x * dhi.x + dhi.y * dhi.y + dhi.z * dhi.z - ahi * ahi))
                    var tol = max(1.0e-3, ec.radius * 0.02)
                    if abs(rlo - ec.radius) <= tol and abs(rhi - ec.radius) <= tol:
                        return eci
        var ek = (UInt64(lo) << 32) | UInt64(hi)
        var existing = line_map.get(ek)
        if existing:
            return existing.value()
        if not create_lines:
            return -1
        var idx = len(self.edge_curves)
        self.edge_curves.append(EdgeCurve(EDGE_LINE, lo, hi, plo, _norm_f64(Vec3d(phi.x - plo.x, phi.y - plo.y, phi.z - plo.z)), 0.0))
        line_map[ek] = idx
        return idx

    def add_face_indices(mut self, indices: List[Int], tag: String = "") -> Int:
        if len(indices) < 3:
            return -1
        self.ensure_f64_sync()
        var n64 = _compute_loop_normal_f64(self.vertices_f64, indices)
        var n = n64.to_vec3()
        var fid = len(self.faces)
        var orig = self.vertex_f64(indices[0])
        var surf = AnalyticSurface(SURFACE_PLANE, orig, n64, 0.0, 0.0)
        var f = BRepFace(fid, n, tag, surf)
        f.outer = indices.copy()
        self.faces.append(f^)
        return fid


struct BRepBooleanReport(Copyable, Movable):
    var op: Int
    var input_a_faces: Int
    var input_b_faces: Int
    var output_faces: Int
    var welded_vertices: Int
    var tjunctions_stitched: Int

    def __init__(out self, op: Int = BREP_BOOL_UNION):
        self.op = op
        self.input_a_faces = 0
        self.input_b_faces = 0
        self.output_faces = 0
        self.welded_vertices = 0
        self.tjunctions_stitched = 0

    def __init__(out self, *, copy: Self):
        self.op = copy.op
        self.input_a_faces = copy.input_a_faces
        self.input_b_faces = copy.input_b_faces
        self.output_faces = copy.output_faces
        self.welded_vertices = copy.welded_vertices
        self.tjunctions_stitched = copy.tjunctions_stitched


def _compute_loop_normal_f64(verts: List[Vec3d], loop: List[Int]) -> Vec3d:
    """Newell's method in Float64 for robust planar polygon normal."""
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
    var l = sqrt(nx * nx + ny * ny + nz * nz)
    return Vec3d(nx / l, ny / l, nz / l) if l > 1.0e-12 else Vec3d(0.0, 1.0, 0.0)


def _compute_loop_normal(verts: List[Vec3], loop: List[Int]) -> Vec3:
    """Newell's method for robust planar polygon normal."""
    var n = len(loop)
    var nx = Float32(0.0)
    var ny = Float32(0.0)
    var nz = Float32(0.0)
    for i in range(n):
        var a = verts[loop[i]]
        var b = verts[loop[(i + 1) % n]]
        nx += (a.y - b.y) * (a.z + b.z)
        ny += (a.z - b.z) * (a.x + b.x)
        nz += (a.x - b.x) * (a.y + b.y)
    var v = Vec3(nx, ny, nz)
    var l = v.length()
    return v * (Float32(1.0) / l) if l > Float32(1e-9) else Vec3(0.0, 1.0, 0.0)


@always_inline
def _splitmix64(x: UInt64) -> UInt64:
    var z = x + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> UInt64(30))) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> UInt64(27))) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> UInt64(31))


def _weld_key_f64(p: Vec3d) -> UInt64:
    """Quantizes Float64 position to 0.01mm grid (`1e-5` m) and hashes full `Int64` coords via SplitMix64."""
    var s = 100000.0
    var px = p.x if isfinite(p.x) else 0.0
    var py = p.y if isfinite(p.y) else 0.0
    var pz = p.z if isfinite(p.z) else 0.0
    var ix = Int64(px * s + (0.5 if px >= 0.0 else -0.5))
    var iy = Int64(py * s + (0.5 if py >= 0.0 else -0.5))
    var iz = Int64(pz * s + (0.5 if pz >= 0.0 else -0.5))
    var hx = _splitmix64(bitcast[DType.uint64](ix))
    var hy = _splitmix64(hx ^ bitcast[DType.uint64](iy) ^ UInt64(0x9E3779B97F4A7C15))
    return _splitmix64(hy ^ bitcast[DType.uint64](iz) ^ UInt64(0xBF58476D1CE4E5B9))


def _weld_key(p: Vec3) -> UInt64:
    return _weld_key_f64(Vec3d.from_vec3(p))


# ---------------------------------------------------------------------------
# Solid Constructors: Box, Cylinder, Extrude (with Holes), Revolve, Sweep, Shell, Polysolid
# ---------------------------------------------------------------------------

def brep_extrude(
    outer_in: Wire2D,
    holes_in: List[Wire2D],
    height: Float32,
    y_base: Float32 = 0.0,
    name: String = "Extrude",
) -> BRepSolid:
    """Extrudes a 2D closed wire in XZ along +Y with optional inner through-hole wires."""
    var solid = BRepSolid(name)
    var h = max(Float32(1e-4), height)
    var outer = outer_in.copy()
    outer.ensure_ccw()
    var n_out = len(outer.points)
    if n_out < 3:
        return solid^

    # Create bottom & top vertex rings for outer wire
    var bot_out = List[Int]()
    var top_out = List[Int]()
    for i in range(n_out):
        var p = outer.points[i]
        bot_out.append(solid.add_vertex(Vec3(p.x, y_base, p.y)))
    for i in range(n_out):
        var p = outer.points[i]
        top_out.append(solid.add_vertex(Vec3(p.x, y_base + h, p.y)))

    # Outer side walls: outward normal points away from interior.
    # For CCW in (x, z) -> (x, 0, z), going a->b along bottom has tangent (dx, 0, dz).
    # In right-handed (X, Y, Z), (b - a) x (0, 1, 0) = (-dz, 0, dx) which points INWARD for CCW(x,z)!
    # So outward winding on side quad is (bot_i, top_i, top_next, bot_next)!
    for i in range(n_out):
        var j = (i + 1) % n_out
        var quad = List[Int]()
        quad.append(bot_out[i])
        quad.append(top_out[i])
        quad.append(top_out[j])
        quad.append(bot_out[j])
        _ = solid.add_face_indices(quad, "side_outer")

    # Inner through-holes: create CW-in-XZ rings so hole side walls face INTO the hole (outward from solid)
    var top_holes = List[List[Int]]()
    var bot_holes = List[List[Int]]()
    for hi in range(len(holes_in)):
        var hw = holes_in[hi].copy()
        hw.ensure_ccw()
        var nh = len(hw.points)
        if nh < 3:
            continue
        var b_ring = List[Int]()
        var t_ring = List[Int]()
        for i in range(nh):
            var p = hw.points[i]
            b_ring.append(solid.add_vertex(Vec3(p.x, y_base, p.y)))
        for i in range(nh):
            var p = hw.points[i]
            t_ring.append(solid.add_vertex(Vec3(p.x, y_base + h, p.y)))
        # Hole side wall outward from solid points toward hole center: reverse of outer side!
        for i in range(nh):
            var j = (i + 1) % nh
            var quad = List[Int]()
            quad.append(b_ring[i])
            quad.append(b_ring[j])
            quad.append(t_ring[j])
            quad.append(t_ring[i])
            _ = solid.add_face_indices(quad, "side_hole")
        # For top face (+Y normal): outer loop is reversed (CW in XZ -> CCW looking from +Y),
        # so inner hole loop on top face must be opposite (CCW in XZ -> CW looking from +Y).
        var th = List[Int]()
        var bh = List[Int]()
        for i in range(nh):
            th.append(t_ring[i])
            bh.append(b_ring[nh - 1 - i])
        top_holes.append(th^)
        bot_holes.append(bh^)

    # Top cap (+Y normal): looking from +Y down onto XZ, +X right, +Z down => CCW from +Y is reverse of CCW(x,z)
    var top_face = BRepFace(len(solid.faces), Vec3(0.0, 1.0, 0.0), "cap_top")
    for i in range(n_out):
        top_face.outer.append(top_out[n_out - 1 - i])
    for hi in range(len(top_holes)):
        top_face.holes.append(top_holes[hi].copy())
    solid.faces.append(top_face^)

    # Bottom cap (-Y normal): looking from -Y up onto XZ => CCW from -Y is same order as CCW(x,z)
    var bot_face = BRepFace(len(solid.faces), Vec3(0.0, -1.0, 0.0), "cap_bottom")
    for i in range(n_out):
        bot_face.outer.append(bot_out[i])
    for hi in range(len(bot_holes)):
        bot_face.holes.append(bot_holes[hi].copy())
    solid.faces.append(bot_face^)
    return solid^


def brep_box(
    width: Float32,
    height: Float32,
    depth: Float32,
    center: Vec3 = Vec3(),
    name: String = "Box",
) -> BRepSolid:
    var w = wire_rect(width, depth, Vec2(center.x, center.z))
    var no_holes = List[Wire2D]()
    return brep_extrude(w, no_holes, height, center.y - height * Float32(0.5), name)


def brep_cylinder(
    radius: Float32,
    height: Float32,
    segs: Int = 20,
    center: Vec3 = Vec3(),
    name: String = "Cylinder",
) -> BRepSolid:
    var w = wire_circle(radius, segs, Vec2(center.x, center.z))
    var no_holes = List[Wire2D]()
    return brep_extrude(w, no_holes, height, center.y - height * Float32(0.5), name)


def brep_revolve(
    profile_rz: List[Vec2],
    segs: Int = 24,
    name: String = "Revolve",
) -> BRepSolid:
    """Revolves a closed 2D `(radius >= 0, y)` profile a full 360 deg around the +Y axis."""
    var solid = BRepSolid(name)
    var np = len(profile_rz)
    var ns = max(6, segs)
    if np < 3:
        return solid^

    # Ensure profile is CCW in (r, y) so revolved surface normals point outward
    var area = Float32(0.0)
    for i in range(np):
        var a = profile_rz[i]
        var b = profile_rz[(i + 1) % np]
        area += a.x * b.y - b.x * a.y
    var prof = List[Vec2]()
    if area >= Float32(0.0):
        for i in range(np):
            prof.append(profile_rz[i])
    else:
        for i in range(np):
            prof.append(profile_rz[np - 1 - i])

    # Build rings of welded vertices (r ~ 0 collapses to a single pole vertex)
    var ring_ids = List[List[Int]]()
    for pi in range(np):
        var ring = List[Int]()
        var r = max(Float32(0.0), prof[pi].x)
        var y = prof[pi].y
        if r < Float32(1e-5):
            var pole = solid.add_vertex(Vec3(0.0, y, 0.0))
            for _ in range(ns):
                ring.append(pole)
        else:
            for si in range(ns):
                var ang = _TAU * (Float32(si) / Float32(ns))
                ring.append(solid.add_vertex(Vec3(cos(ang) * r, y, sin(ang) * r)))
        ring_ids.append(ring^)

    for pi in range(np):
        var pj = (pi + 1) % np
        for si in range(ns):
            var sj = (si + 1) % ns
            var a = ring_ids[pi][si]
            var b = ring_ids[pi][sj]
            var c = ring_ids[pj][sj]
            var d = ring_ids[pj][si]
            if a == b and c == d:
                continue
            var loop = List[Int]()
            if a == b:
                loop.append(a); loop.append(c); loop.append(d)
            elif c == d:
                loop.append(a); loop.append(b); loop.append(c)
            else:
                loop.append(a); loop.append(b); loop.append(c); loop.append(d)
            _ = solid.add_face_indices(loop, "revolve_wall")

    # Verify outward winding via signed volume; flip all faces if inverted
    if _fast_signed_volume(solid) < Float32(0.0):
        _flip_solid_winding(solid)
    return solid^


def brep_sweep(
    profile_in: Wire2D,
    path: List[Vec3],
    closed: Bool = False,
    name: String = "Sweep",
) -> BRepSolid:
    """Sweeps a closed 2D profile along a 3D path using parallel-transport Bishop frames."""
    var solid = BRepSolid(name)
    var prof = profile_in.copy()
    prof.ensure_ccw()
    var np = len(prof.points)
    var npath = len(path)
    if np < 3 or npath < 2:
        return solid^

    var frames_u = List[Vec3]()
    var frames_v = List[Vec3]()
    var prev_t = Vec3(0.0, 0.0, 1.0)
    var cur_u = Vec3(1.0, 0.0, 0.0)
    var cur_v: Vec3

    for i in range(npath):
        var tan: Vec3
        if closed:
            tan = (path[(i + 1) % npath] - path[(i + npath - 1) % npath]).normalized()
        elif i == 0:
            tan = (path[1] - path[0]).normalized()
        elif i == npath - 1:
            tan = (path[npath - 1] - path[npath - 2]).normalized()
        else:
            tan = (path[i + 1] - path[i - 1]).normalized()
        if tan.length_squared() < Float32(1e-8):
            tan = prev_t
        if i == 0:
            var ref_v = Vec3(0.0, 1.0, 0.0) if abs(tan.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
            cur_u = ref_v.cross(tan).normalized()
            cur_v = tan.cross(cur_u).normalized()
        else:
            # Parallel transport previous u orthogonal to new tangent
            var proj = cur_u - tan * cur_u.dot(tan)
            if proj.length_squared() > Float32(1e-8):
                cur_u = proj.normalized()
            cur_v = tan.cross(cur_u).normalized()
        prev_t = tan
        frames_u.append(cur_u)
        frames_v.append(cur_v)

    var rings = List[List[Int]]()
    for i in range(npath):
        var ring = List[Int]()
        for pi in range(np):
            var q = prof.points[pi]
            var wp = path[i] + frames_u[i] * q.x + frames_v[i] * q.y
            ring.append(solid.add_vertex(wp))
        rings.append(ring^)

    var segs = npath if closed else (npath - 1)
    for i in range(segs):
        var j = (i + 1) % npath
        for pi in range(np):
            var pj = (pi + 1) % np
            var quad = List[Int]()
            quad.append(rings[i][pi])
            quad.append(rings[i][pj])
            quad.append(rings[j][pj])
            quad.append(rings[j][pi])
            _ = solid.add_face_indices(quad, "sweep_wall")

    if not closed:
        var cap0 = List[Int]()
        var cap1 = List[Int]()
        for pi in range(np):
            cap0.append(rings[0][np - 1 - pi])
            cap1.append(rings[npath - 1][pi])
        _ = solid.add_face_indices(cap0, "sweep_cap_start")
        _ = solid.add_face_indices(cap1, "sweep_cap_end")

    if _fast_signed_volume(solid) < Float32(0.0):
        _flip_solid_winding(solid)
    return solid^


def brep_polysolid_wall(
    path_xz: List[Vec2],
    thickness: Float32,
    height: Float32,
    y_base: Float32 = 0.0,
    name: String = "PolysolidWall",
) -> BRepSolid:
    """Builds a mitered architectural polysolid wall along an open 2D polyline in XZ."""
    var n = len(path_xz)
    if n < 2:
        return BRepSolid(name)
    var ht = max(Float32(1e-3), thickness) * Float32(0.5)
    var left_pts = List[Vec2]()
    var right_pts = List[Vec2]()

    for i in range(n):
        var n_prev = Vec2()
        var n_next = Vec2()
        var has_prev = i > 0
        var has_next = i < n - 1
        if has_prev:
            var d = path_xz[i] - path_xz[i - 1]
            var l = max(Float32(1e-6), sqrt(d.x * d.x + d.y * d.y))
            n_prev = Vec2(-d.y / l, d.x / l)
        if has_next:
            var d = path_xz[i + 1] - path_xz[i]
            var l = max(Float32(1e-6), sqrt(d.x * d.x + d.y * d.y))
            n_next = Vec2(-d.y / l, d.x / l)
        var miter: Vec2
        var scale = Float32(1.0)
        if has_prev and has_next:
            var avg = n_prev + n_next
            var al = sqrt(avg.x * avg.x + avg.y * avg.y)
            if al > Float32(1e-4):
                miter = Vec2(avg.x / al, avg.y / al)
                var denom = max(Float32(0.35), miter.x * n_next.x + miter.y * n_next.y)
                scale = min(Float32(2.5), Float32(1.0) / denom)
            else:
                miter = n_next
        elif has_next:
            miter = n_next
        else:
            miter = n_prev
        left_pts.append(path_xz[i] + miter * (ht * scale))
        right_pts.append(path_xz[i] - miter * (ht * scale))

    var wire = Wire2D()
    for i in range(n):
        wire.points.append(left_pts[i])
    for i in range(n):
        wire.points.append(right_pts[n - 1 - i])
    wire.ensure_ccw()
    var no_holes = List[Wire2D]()
    return brep_extrude(wire, no_holes, height, y_base, name)


def brep_shell(
    solid: BRepSolid,
    wall_thickness: Float32,
    name: String = "Shell",
) -> BRepSolid:
    """Hollows a closed solid into a constant-wall-thickness hollow body (outer shell + inward cavity)."""
    var out = solid.copy()
    out.name = name
    var nv = len(solid.vertices)
    if nv == 0 or wall_thickness <= Float32(1e-5):
        return out^

    # Compute vertex normals as average of incident face normals (normalized)
    var v_norms = List[Vec3](length=nv, fill=Vec3())
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        for k in range(len(f.outer)):
            var vi = f.outer[k]
            v_norms[vi] = v_norms[vi] + f.normal
    # Offset each vertex inward along its averaged miter normal
    var base_v = len(out.vertices)
    for vi in range(nv):
        var vn = v_norms[vi]
        var l = vn.length()
        var dir = vn * (Float32(1.0) / l) if l > Float32(1e-6) else Vec3(0.0, 1.0, 0.0)
        # Estimate miter factor so planar face offsets equal exact wall_thickness
        var avg_dot = Float32(0.0)
        var cnt = 0
        for fi in range(len(solid.faces)):
            ref f = solid.faces[fi]
            for k in range(len(f.outer)):
                if f.outer[k] == vi:
                    avg_dot += max(Float32(0.35), dir.dot(f.normal))
                    cnt += 1
                    break
        var miter_d = wall_thickness / (avg_dot / Float32(max(1, cnt))) if cnt > 0 else wall_thickness
        _ = out.add_vertex(solid.vertices[vi] - dir * miter_d)

    # Append inward-wound inner cavity faces
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        var nf = BRepFace(len(out.faces), f.normal * Float32(-1.0), "shell_inner")
        var n_o = len(f.outer)
        for k in range(n_o):
            nf.outer.append(base_v + f.outer[n_o - 1 - k])
        for hi in range(len(f.holes)):
            var nh_loop = List[Int]()
            var nh = len(f.holes[hi])
            for k in range(nh):
                nh_loop.append(base_v + f.holes[hi][nh - 1 - k])
            nf.holes.append(nh_loop^)
        out.faces.append(nf^)
    return out^


# ---------------------------------------------------------------------------
# Transforms & Mirror
# ---------------------------------------------------------------------------

@always_inline
def _quat_rotate_f64(q: Quat, v: Vec3d) -> Vec3d:
    """Rotates a precision Float64 `Vec3d` by unit quaternion `q` without Float32 truncation."""
    var qx = Float64(q.x)
    var qy = Float64(q.y)
    var qz = Float64(q.z)
    var qw = Float64(q.w)
    var tx = 2.0 * (qy * v.z - qz * v.y)
    var ty = 2.0 * (qz * v.x - qx * v.z)
    var tz = 2.0 * (qx * v.y - qy * v.x)
    return Vec3d(
        v.x + qw * tx + (qy * tz - qz * ty),
        v.y + qw * ty + (qz * tx - qx * tz),
        v.z + qw * tz + (qx * ty - qy * tx),
    )


@always_inline
def _norm_f64(v: Vec3d) -> Vec3d:
    var l2 = v.x * v.x + v.y * v.y + v.z * v.z
    if l2 < 1.0e-24:
        return Vec3d(0.0, 1.0, 0.0)
    var inv = 1.0 / sqrt(l2)
    return Vec3d(v.x * inv, v.y * inv, v.z * inv)


@always_inline
def _reflect_pt_f64(p: Vec3d, origin: Vec3d, n: Vec3d) -> Vec3d:
    var dx = p.x - origin.x
    var dy = p.y - origin.y
    var dz = p.z - origin.z
    var d = dx * n.x + dy * n.y + dz * n.z
    return Vec3d(p.x - 2.0 * d * n.x, p.y - 2.0 * d * n.y, p.z - 2.0 * d * n.z)


@always_inline
def _reflect_dir_f64(v: Vec3d, n: Vec3d) -> Vec3d:
    var d = v.x * n.x + v.y * n.y + v.z * n.z
    return _norm_f64(Vec3d(v.x - 2.0 * d * n.x, v.y - 2.0 * d * n.y, v.z - 2.0 * d * n.z))


def brep_transformed(
    solid: BRepSolid,
    translation: Vec3 = Vec3(),
    rotation: Quat = Quat.identity(),
    scale: Vec3 = Vec3(1.0, 1.0, 1.0),
) -> BRepSolid:
    """Transforms `solid` while updating `vertices_f64`, `vertices`, `AnalyticSurface`, and `EdgeCurve` in lockstep."""
    var out = solid.copy()
    out.ensure_f64_sync()
    var q = rotation.normalized()
    var tx = Float64(translation.x)
    var ty = Float64(translation.y)
    var tz = Float64(translation.z)
    var sx = Float64(scale.x)
    var sy = Float64(scale.y)
    var sz = Float64(scale.z)
    var neg_scale = (sx * sy * sz) < 0.0
    var mean_abs_scale = (abs(sx) + abs(sy) + abs(sz)) / 3.0

    for i in range(len(out.vertices_f64)):
        var p64 = out.vertices_f64[i]
        var ps = Vec3d(p64.x * sx, p64.y * sy, p64.z * sz)
        var pr = _quat_rotate_f64(q, ps)
        var pt = Vec3d(tx + pr.x, ty + pr.y, tz + pr.z)
        out.vertices_f64[i] = pt
        if i < len(out.vertices):
            out.vertices[i] = pt.to_vec3()

    for fi in range(len(out.faces)):
        ref surf = out.faces[fi].surface
        var os = Vec3d(surf.origin.x * sx, surf.origin.y * sy, surf.origin.z * sz)
        var orot = _quat_rotate_f64(q, os)
        surf.origin = Vec3d(tx + orot.x, ty + orot.y, tz + orot.z)
        if surf.kind == SURFACE_PLANE:
            # Plane normal transforms by inverse-transpose of scale (1/s) then rotation
            var isx = (1.0 / sx) if abs(sx) > 1.0e-12 else 1.0
            var isy = (1.0 / sy) if abs(sy) > 1.0e-12 else 1.0
            var isz = (1.0 / sz) if abs(sz) > 1.0e-12 else 1.0
            var an = _norm_f64(_quat_rotate_f64(q, Vec3d(surf.axis.x * isx, surf.axis.y * isy, surf.axis.z * isz)))
            surf.axis = Vec3d(-an.x, -an.y, -an.z) if neg_scale else an
        else:
            surf.axis = _norm_f64(_quat_rotate_f64(q, Vec3d(surf.axis.x * sx, surf.axis.y * sy, surf.axis.z * sz)))
            surf.radius = surf.radius * mean_abs_scale
            if surf.kind == SURFACE_TORUS:
                surf.minor_radius = surf.minor_radius * mean_abs_scale

    for ei in range(len(out.edge_curves)):
        ref ec = out.edge_curves[ei]
        var cs = Vec3d(ec.center.x * sx, ec.center.y * sy, ec.center.z * sz)
        var crot = _quat_rotate_f64(q, cs)
        ec.center = Vec3d(tx + crot.x, ty + crot.y, tz + crot.z)
        var ax = _norm_f64(_quat_rotate_f64(q, Vec3d(ec.axis.x * sx, ec.axis.y * sy, ec.axis.z * sz)))
        ec.axis = Vec3d(-ax.x, -ax.y, -ax.z) if neg_scale else ax
        ec.radius = ec.radius * mean_abs_scale

    if neg_scale:
        _flip_solid_winding(out)
    else:
        for fi in range(len(out.faces)):
            out.faces[fi].normal = _compute_loop_normal(out.vertices, out.faces[fi].outer)
    return out^


def brep_mirrored(
    solid: BRepSolid,
    plane_point: Vec3 = Vec3(),
    plane_normal: Vec3 = Vec3(1.0, 0.0, 0.0),
) -> BRepSolid:
    """Reflects `solid` across `(plane_point, plane_normal)` in Float64, updating `vertices_f64`,
    `AnalyticSurface`, and `EdgeCurve`, and flips winding to keep positive volume."""
    var out = solid.copy()
    out.ensure_f64_sync()
    var n32 = plane_normal.normalized()
    if n32.length_squared() < Float32(1e-8):
        n32 = Vec3(1.0, 0.0, 0.0)
    var orig64 = Vec3d.from_vec3(plane_point)
    var n64 = _norm_f64(Vec3d.from_vec3(n32))

    for i in range(len(out.vertices_f64)):
        var pt = _reflect_pt_f64(out.vertices_f64[i], orig64, n64)
        out.vertices_f64[i] = pt
        if i < len(out.vertices):
            out.vertices[i] = pt.to_vec3()

    for fi in range(len(out.faces)):
        ref surf = out.faces[fi].surface
        surf.origin = _reflect_pt_f64(surf.origin, orig64, n64)
        surf.axis = _reflect_dir_f64(surf.axis, n64)

    for ei in range(len(out.edge_curves)):
        ref ec = out.edge_curves[ei]
        ec.center = _reflect_pt_f64(ec.center, orig64, n64)
        var rax = _reflect_dir_f64(ec.axis, n64)
        # Reflection flips orientation of circular/arc curves
        ec.axis = Vec3d(-rax.x, -rax.y, -rax.z)

    _flip_solid_winding(out)
    return out^


def _flip_solid_winding(mut solid: BRepSolid):
    solid.ensure_f64_sync()
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        var no = len(f.outer)
        for k in range(no // 2):
            var tmp = f.outer[k]
            f.outer[k] = f.outer[no - 1 - k]
            f.outer[no - 1 - k] = tmp
        var noe = len(f.outer_edges)
        for k in range(noe // 2):
            var tmp = f.outer_edges[k]
            f.outer_edges[k] = f.outer_edges[noe - 1 - k]
            f.outer_edges[noe - 1 - k] = tmp
        for hi in range(len(f.holes)):
            var nh = len(f.holes[hi])
            for k in range(nh // 2):
                var tmp = f.holes[hi][k]
                f.holes[hi][k] = f.holes[hi][nh - 1 - k]
                f.holes[hi][nh - 1 - k] = tmp
        for hi in range(len(f.hole_edges)):
            var nhe = len(f.hole_edges[hi])
            for k in range(nhe // 2):
                var tmp = f.hole_edges[hi][k]
                f.hole_edges[hi][k] = f.hole_edges[hi][nhe - 1 - k]
                f.hole_edges[hi][nhe - 1 - k] = tmp
        f.normal = _compute_loop_normal_f64(solid.vertices_f64, f.outer).to_vec3()


# ---------------------------------------------------------------------------
# Hole Bridging & Ear-Clipping Triangulation
# ---------------------------------------------------------------------------

def _project_2d_basis(normal: Vec3) -> Tuple[Vec3, Vec3]:
    var n = normal.normalized()
    var ref_v = Vec3(0.0, 1.0, 0.0) if abs(n.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
    var u = ref_v.cross(n).normalized()
    var v = n.cross(u).normalized()
    return (u, v)


def _pt_in_tri_2d(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> Bool:
    var c1 = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
    var c2 = (c.x - b.x) * (p.y - b.y) - (c.y - b.y) * (p.x - b.x)
    var c3 = (a.x - c.x) * (p.y - c.y) - (a.y - c.y) * (p.x - c.x)
    var eps = Float32(-1e-6)
    return c1 >= eps and c2 >= eps and c3 >= eps


def triangulate_brep_face(verts: List[Vec3], face: BRepFace) -> List[Int]:
    """Bridges inner hole loops into `face.outer` and ear-clips into outward-wound triangle index triples."""
    var basis = _project_2d_basis(face.normal)
    var bu = basis[0]
    var bv = basis[1]

    # Build combined polygon loop (bridging each hole at its rightmost 2D vertex to closest visible outer vertex)
    var poly = face.outer.copy()
    if len(poly) < 3:
        return List[Int]()

    # Project helper
    def _proj(p: Vec3, u: Vec3, v: Vec3) -> Vec2:
        return Vec2(p.dot(u), p.dot(v))

    # Process holes sorted by descending max-X in 2D so bridges never cross earlier holes
    var n_holes = len(face.holes)
    var hole_used = List[Bool](length=n_holes, fill=False)
    for _ in range(n_holes):
        var best_hi = -1
        var best_hx = Float32(-1e30)
        var best_hvi = 0
        for hi in range(n_holes):
            if hole_used[hi] or len(face.holes[hi]) < 3:
                continue
            for k in range(len(face.holes[hi])):
                var p2 = _proj(verts[face.holes[hi][k]], bu, bv)
                if p2.x > best_hx:
                    best_hx = p2.x
                    best_hi = hi
                    best_hvi = k
        if best_hi < 0:
            break
        hole_used[best_hi] = True
        ref hloop = face.holes[best_hi]
        var h_vidx = hloop[best_hvi]
        var hp2 = _proj(verts[h_vidx], bu, bv)

        # Find nearest visible outer polygon vertex with x >= hp2.x (or globally closest fallback)
        var best_oi = 0
        var best_dist = Float32(1e30)
        for oi in range(len(poly)):
            var op2 = _proj(verts[poly[oi]], bu, bv)
            var dx = op2.x - hp2.x
            var dy = op2.y - hp2.y
            var d = sqrt(dx * dx + dy * dy)
            var penalty = Float32(0.0) if dx >= Float32(-1e-4) else Float32(100.0)
            if d + penalty < best_dist:
                best_dist = d + penalty
                best_oi = oi

        # Splice hole into `poly` at `best_oi`: ... poly[best_oi], hole[best_hvi..], hole[best_hvi], poly[best_oi], ...
        var merged = List[Int]()
        for oi in range(best_oi + 1):
            merged.append(poly[oi])
        var nh = len(hloop)
        for step in range(nh):
            merged.append(hloop[(best_hvi + step) % nh])
        merged.append(hloop[best_hvi])
        for oi in range(best_oi, len(poly)):
            merged.append(poly[oi])
        poly = merged^

    # Ear clipping in 2D
    var out = List[Int]()
    var rem = poly.copy()
    # Ensure rem is CCW in (bu, bv)
    var a2 = Float32(0.0)
    for i in range(len(rem)):
        var pa = _proj(verts[rem[i]], bu, bv)
        var pb = _proj(verts[rem[(i + 1) % len(rem)]], bu, bv)
        a2 += pa.x * pb.y - pb.x * pa.y
    var flipped = a2 < Float32(0.0)
    if flipped:
        var m = len(rem)
        for i in range(m // 2):
            var tmp = rem[i]
            rem[i] = rem[m - 1 - i]
            rem[m - 1 - i] = tmp

    var iteration_guard = len(rem) * len(rem) + 16
    var iter_count = 0
    while len(rem) > 3 and iter_count < iteration_guard:
        iter_count += 1
        var clipped = False
        var m = len(rem)
        for i in range(m):
            var i_prev = (i + m - 1) % m
            var i_next = (i + 1) % m
            var va = _proj(verts[rem[i_prev]], bu, bv)
            var vb = _proj(verts[rem[i]], bu, bv)
            var vc = _proj(verts[rem[i_next]], bu, bv)
            var cross = (vb.x - va.x) * (vc.y - va.y) - (vb.y - va.y) * (vc.x - va.x)
            if cross <= Float32(1e-8):
                continue
            var contains = False
            for j in range(m):
                if j == i_prev or j == i or j == i_next:
                    continue
                if rem[j] == rem[i_prev] or rem[j] == rem[i] or rem[j] == rem[i_next]:
                    continue
                if _pt_in_tri_2d(_proj(verts[rem[j]], bu, bv), va, vb, vc):
                    contains = True
                    break
            if not contains:
                if flipped:
                    out.append(rem[i_prev]); out.append(rem[i_next]); out.append(rem[i])
                else:
                    out.append(rem[i_prev]); out.append(rem[i]); out.append(rem[i_next])
                var nxt = List[Int]()
                for k in range(m):
                    if k != i:
                        nxt.append(rem[k])
                rem = nxt^
                clipped = True
                break
        if not clipped:
            break

    if len(rem) >= 3:
        for i in range(1, len(rem) - 1):
            if flipped:
                out.append(rem[0]); out.append(rem[i + 1]); out.append(rem[i])
            else:
                out.append(rem[0]); out.append(rem[i]); out.append(rem[i + 1])
    return out^


def _fast_signed_volume(solid: BRepSolid) -> Float32:
    var vol6 = Float64(0.0)
    for fi in range(len(solid.faces)):
        var tris = triangulate_brep_face(solid.vertices, solid.faces[fi])
        var nt = len(tris) // 3
        for ti in range(nt):
            var a = solid.vertices[tris[ti * 3]]
            var b = solid.vertices[tris[ti * 3 + 1]]
            var c = solid.vertices[tris[ti * 3 + 2]]
            var cx = Float64(b.y) * Float64(c.z) - Float64(b.z) * Float64(c.y)
            var cy = Float64(b.z) * Float64(c.x) - Float64(b.x) * Float64(c.z)
            var cz = Float64(b.x) * Float64(c.y) - Float64(b.y) * Float64(c.x)
            vol6 += Float64(a.x) * cx + Float64(a.y) * cy + Float64(a.z) * cz
    return Float32(vol6 / 6.0)


def _project_2d_basis_f64(normal: Vec3d) -> Tuple[Vec3d, Vec3d]:
    var n = _norm_f64(normal)
    var ref_v = Vec3d(0.0, 1.0, 0.0) if abs(n.y) < 0.9 else Vec3d(1.0, 0.0, 0.0)
    var u = _norm_f64(
        Vec3d(
            ref_v.y * n.z - ref_v.z * n.y,
            ref_v.z * n.x - ref_v.x * n.z,
            ref_v.x * n.y - ref_v.y * n.x,
        )
    )
    var v = _norm_f64(
        Vec3d(
            n.y * u.z - n.z * u.y,
            n.z * u.x - n.x * u.z,
            n.x * u.y - n.y * u.x,
        )
    )
    return (u, v)


def _pt_in_tri_2d_f64(px: Float64, py: Float64, ax: Float64, ay: Float64, bx: Float64, by: Float64, cx: Float64, cy: Float64) -> Bool:
    var c1 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    var c2 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
    var c3 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
    var eps = -1.0e-11
    return c1 >= eps and c2 >= eps and c3 >= eps


def triangulate_brep_face_f64(verts: List[Vec3d], face: BRepFace) -> List[Int]:
    """Float64 hole-bridging & ear-clipping triangulator outputting outward-wound triangle index triples."""
    var n64 = _compute_loop_normal_f64(verts, face.outer) if len(face.outer) >= 3 else Vec3d.from_vec3(face.normal)
    var basis = _project_2d_basis_f64(n64)
    var bu = basis[0]
    var bv = basis[1]

    var poly = face.outer.copy()
    if len(poly) < 3:
        return List[Int]()

    @always_inline
    def _px(p: Vec3d, u: Vec3d) -> Float64:
        return p.x * u.x + p.y * u.y + p.z * u.z

    var n_holes = len(face.holes)
    var hole_used = List[Bool](length=n_holes, fill=False)
    for _ in range(n_holes):
        var best_hi = -1
        var best_hx = -1.0e30
        var best_hvi = 0
        for hi in range(n_holes):
            if hole_used[hi] or len(face.holes[hi]) < 3:
                continue
            for k in range(len(face.holes[hi])):
                var x2 = _px(verts[face.holes[hi][k]], bu)
                if x2 > best_hx:
                    best_hx = x2
                    best_hi = hi
                    best_hvi = k
        if best_hi < 0:
            break
        hole_used[best_hi] = True
        ref hloop = face.holes[best_hi]
        var hp = verts[hloop[best_hvi]]
        var hpx = _px(hp, bu)
        var hpy = _px(hp, bv)

        var best_oi = 0
        var best_dist = 1.0e30
        for oi in range(len(poly)):
            var op = verts[poly[oi]]
            var dx = _px(op, bu) - hpx
            var dy = _px(op, bv) - hpy
            var d = sqrt(dx * dx + dy * dy)
            var penalty = 0.0 if dx >= -1.0e-7 else 100.0
            if d + penalty < best_dist:
                best_dist = d + penalty
                best_oi = oi

        var merged = List[Int]()
        for oi in range(best_oi + 1):
            merged.append(poly[oi])
        var nh = len(hloop)
        for step in range(nh):
            merged.append(hloop[(best_hvi + step) % nh])
        merged.append(hloop[best_hvi])
        for oi in range(best_oi, len(poly)):
            merged.append(poly[oi])
        poly = merged^

    var out = List[Int]()
    var rem = poly.copy()
    var a2 = 0.0
    for i in range(len(rem)):
        var pa = verts[rem[i]]
        var pb = verts[rem[(i + 1) % len(rem)]]
        a2 += _px(pa, bu) * _px(pb, bv) - _px(pb, bu) * _px(pa, bv)
    var flipped = a2 < 0.0
    if flipped:
        var m = len(rem)
        for i in range(m // 2):
            var tmp = rem[i]
            rem[i] = rem[m - 1 - i]
            rem[m - 1 - i] = tmp

    var iteration_guard = len(rem) * len(rem) + 16
    var iter_count = 0
    while len(rem) > 3 and iter_count < iteration_guard:
        iter_count += 1
        var clipped = False
        var m = len(rem)
        for i in range(m):
            var i_prev = (i + m - 1) % m
            var i_next = (i + 1) % m
            var pa = verts[rem[i_prev]]
            var pb = verts[rem[i]]
            var pc = verts[rem[i_next]]
            var ax = _px(pa, bu); var ay = _px(pa, bv)
            var bx = _px(pb, bu); var by = _px(pb, bv)
            var cx = _px(pc, bu); var cy = _px(pc, bv)
            var cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if cross <= 1.0e-12:
                continue
            var contains = False
            for j in range(m):
                if j == i_prev or j == i or j == i_next:
                    continue
                if rem[j] == rem[i_prev] or rem[j] == rem[i] or rem[j] == rem[i_next]:
                    continue
                var pj = verts[rem[j]]
                if _pt_in_tri_2d_f64(_px(pj, bu), _px(pj, bv), ax, ay, bx, by, cx, cy):
                    contains = True
                    break
            if not contains:
                if flipped:
                    out.append(rem[i_prev]); out.append(rem[i_next]); out.append(rem[i])
                else:
                    out.append(rem[i_prev]); out.append(rem[i]); out.append(rem[i_next])
                var nxt = List[Int]()
                for k in range(m):
                    if k != i:
                        nxt.append(rem[k])
                rem = nxt^
                clipped = True
                break
        if not clipped:
            break

    if len(rem) >= 3:
        for i in range(1, len(rem) - 1):
            if flipped:
                out.append(rem[0]); out.append(rem[i + 1]); out.append(rem[i])
            else:
                out.append(rem[0]); out.append(rem[i]); out.append(rem[i + 1])
    return out^


def _analytic_surface_normal(surf: AnalyticSurface, p: Vec3d, fallback: Vec3) -> Vec3:
    """Computes exact Float64 outward analytic surface normal at `p` (aligned with `fallback`)."""
    var n64 = Vec3d.from_vec3(fallback)
    if surf.kind == SURFACE_CYLINDER and surf.radius > 1.0e-9:
        var ax = _norm_f64(surf.axis)
        var d = Vec3d(p.x - surf.origin.x, p.y - surf.origin.y, p.z - surf.origin.z)
        var proj = d.x * ax.x + d.y * ax.y + d.z * ax.z
        var rad = Vec3d(d.x - ax.x * proj, d.y - ax.y * proj, d.z - ax.z * proj)
        if rad.x * rad.x + rad.y * rad.y + rad.z * rad.z > 1.0e-18:
            n64 = _norm_f64(rad)
    elif surf.kind == SURFACE_SPHERE and surf.radius > 1.0e-9:
        var d = Vec3d(p.x - surf.origin.x, p.y - surf.origin.y, p.z - surf.origin.z)
        if d.x * d.x + d.y * d.y + d.z * d.z > 1.0e-18:
            n64 = _norm_f64(d)
    elif surf.kind == SURFACE_CONE:
        var ax = _norm_f64(surf.axis)
        var d = Vec3d(p.x - surf.origin.x, p.y - surf.origin.y, p.z - surf.origin.z)
        var proj = d.x * ax.x + d.y * ax.y + d.z * ax.z
        var rad = Vec3d(d.x - ax.x * proj, d.y - ax.y * proj, d.z - ax.z * proj)
        var rl = sqrt(rad.x * rad.x + rad.y * rad.y + rad.z * rad.z)
        if rl > 1.0e-9:
            var ur = Vec3d(rad.x / rl, rad.y / rl, rad.z / rl)
            var ca = cos(surf.half_angle_rad)
            var sa = sin(surf.half_angle_rad)
            var n_pos = Vec3d(ur.x * ca + ax.x * sa, ur.y * ca + ax.y * sa, ur.z * ca + ax.z * sa)
            var n_neg = Vec3d(ur.x * ca - ax.x * sa, ur.y * ca - ax.y * sa, ur.z * ca - ax.z * sa)
            var d_pos = abs(n_pos.x * Float64(fallback.x) + n_pos.y * Float64(fallback.y) + n_pos.z * Float64(fallback.z))
            var d_neg = abs(n_neg.x * Float64(fallback.x) + n_neg.y * Float64(fallback.y) + n_neg.z * Float64(fallback.z))
            n64 = _norm_f64(n_pos if d_pos >= d_neg else n_neg)
    elif surf.kind == SURFACE_TORUS and surf.radius > 1.0e-9 and surf.minor_radius > 1.0e-9:
        var ax = _norm_f64(surf.axis)
        var d = Vec3d(p.x - surf.origin.x, p.y - surf.origin.y, p.z - surf.origin.z)
        var proj = d.x * ax.x + d.y * ax.y + d.z * ax.z
        var radial = Vec3d(d.x - ax.x * proj, d.y - ax.y * proj, d.z - ax.z * proj)
        var rl = sqrt(radial.x * radial.x + radial.y * radial.y + radial.z * radial.z)
        if rl > 1.0e-9:
            var ring_c = Vec3d(
                surf.origin.x + radial.x * (surf.radius / rl),
                surf.origin.y + radial.y * (surf.radius / rl),
                surf.origin.z + radial.z * (surf.radius / rl),
            )
            n64 = _norm_f64(Vec3d(p.x - ring_c.x, p.y - ring_c.y, p.z - ring_c.z))
    else:
        return fallback
    var dot_f = n64.x * Float64(fallback.x) + n64.y * Float64(fallback.y) + n64.z * Float64(fallback.z)
    if dot_f < 0.0:
        n64 = Vec3d(-n64.x, -n64.y, -n64.z)
    return n64.to_vec3()


def brep_to_mesh(solid: BRepSolid) -> NativeMesh:
    """Tessellates a `BRepSolid` in Float64 (with analytic surface normals & inner holes) into a `NativeMesh`."""
    var mesh = NativeMesh()
    mesh.name = solid.name
    var v64 = List[Vec3d](capacity=len(solid.vertices))
    for i in range(len(solid.vertices)):
        v64.append(solid.vertex_f64(i))
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        var tris = triangulate_brep_face_f64(v64, f)
        var f_n64 = _compute_loop_normal_f64(v64, f.outer) if len(f.outer) >= 3 else Vec3d.from_vec3(f.normal)
        var basis = _project_2d_basis_f64(f_n64)
        var bu = basis[0]
        var bv = basis[1]
        var nt = len(tris) // 3
        for ti in range(nt):
            var idxs = [tris[ti * 3], tris[ti * 3 + 1], tris[ti * 3 + 2]]
            var base_idx = len(mesh.positions) // 3
            for k in range(3):
                var p64 = v64[idxs[k]]
                var p = p64.to_vec3()
                var n = _analytic_surface_normal(f.surface, p64, f.normal)
                mesh.positions.append(p.x); mesh.positions.append(p.y); mesh.positions.append(p.z)
                mesh.normals.append(n.x); mesh.normals.append(n.y); mesh.normals.append(n.z)
                var u = Float32(p64.x * bu.x + p64.y * bu.y + p64.z * bu.z)
                var v = Float32(p64.x * bv.x + p64.y * bv.y + p64.z * bv.z)
                mesh.texcoords.append(u); mesh.texcoords.append(v)
            mesh.indices.append(base_idx)
            mesh.indices.append(base_idx + 1)
            mesh.indices.append(base_idx + 2)
    return mesh^


# ---------------------------------------------------------------------------
# Exact 64-bit Planar BSP Boolean CSG (Union / Subtract / Intersect) + T-Junction Stitching
# ---------------------------------------------------------------------------

@fieldwise_init
struct _Vec3d(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64

    @always_inline
    def __add__(self, o: Self) -> Self:
        return Self(self.x + o.x, self.y + o.y, self.z + o.z)

    @always_inline
    def __sub__(self, o: Self) -> Self:
        return Self(self.x - o.x, self.y - o.y, self.z - o.z)

    @always_inline
    def __mul__(self, s: Float64) -> Self:
        return Self(self.x * s, self.y * s, self.z * s)

    @always_inline
    def dot(self, o: Self) -> Float64:
        return self.x * o.x + self.y * o.y + self.z * o.z

    @always_inline
    def cross(self, o: Self) -> Self:
        return Self(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )

    @always_inline
    def length(self) -> Float64:
        return sqrt(self.dot(self))


@fieldwise_init
struct _Plane(Copyable, ImplicitlyCopyable, Movable):
    var n: _Vec3d
    var w: Float64

    def flip(self) -> Self:
        return Self(_Vec3d(-self.n.x, -self.n.y, -self.n.z), -self.w)


struct _BspPoly(Copyable, Movable):
    var pts: List[_Vec3d]
    var plane: _Plane
    var tag: String
    var surface: AnalyticSurface
    var edge_curves: List[EdgeCurve]

    def __init__(
        out self,
        var pts: List[_Vec3d],
        plane: _Plane,
        tag: String = "",
        surface: AnalyticSurface = AnalyticSurface(),
        var edge_curves: List[EdgeCurve] = List[EdgeCurve](),
    ):
        self.pts = pts^
        self.plane = plane
        self.tag = tag
        self.surface = surface
        self.edge_curves = edge_curves^

    def __init__(out self, *, copy: Self):
        self.pts = copy.pts.copy()
        self.plane = copy.plane
        self.tag = copy.tag
        self.surface = copy.surface
        self.edge_curves = copy.edge_curves.copy()

    def flip(mut self):
        var n = len(self.pts)
        for i in range(n // 2):
            var tmp = self.pts[i]
            self.pts[i] = self.pts[n - 1 - i]
            self.pts[n - 1 - i] = tmp
        self.plane = self.plane.flip()


def _clip_edge_curves_for_pts(curves: List[EdgeCurve], pts: List[_Vec3d]) -> List[EdgeCurve]:
    """Clips and filters analytic `EdgeCurve` metadata to those curves remaining incident on `pts`."""
    var out = List[EdgeCurve]()
    if len(curves) == 0 or len(pts) < 2:
        return out^
    for ci in range(len(curves)):
        ref ec = curves[ci]
        if (ec.kind != EDGE_CIRCLE and ec.kind != EDGE_ARC) or ec.radius <= 1.0e-7:
            continue
        var ax = _norm_f64(ec.axis)
        var basis = _project_2d_basis_f64(ax)
        var bu = basis[0]
        var bv = basis[1]
        var tol_plane = max(2.0e-3, ec.radius * 0.02)
        var tol_rad = max(2.0e-3, ec.radius * 0.05)
        var hits = 0
        var min_ang = Float64(1.0e9)
        var max_ang = Float64(-1.0e9)
        for pi in range(len(pts)):
            var p = pts[pi]
            var dx = p.x - ec.center.x
            var dy = p.y - ec.center.y
            var dz = p.z - ec.center.z
            var axial = dx * ax.x + dy * ax.y + dz * ax.z
            if abs(axial) > tol_plane:
                continue
            var rx = dx - ax.x * axial
            var ry = dy - ax.y * axial
            var rz = dz - ax.z * axial
            var rr = sqrt(max(0.0, rx * rx + ry * ry + rz * rz))
            if abs(rr - ec.radius) <= tol_rad:
                hits += 1
                var ang = atan2(rx * bv.x + ry * bv.y + rz * bv.z, rx * bu.x + ry * bu.y + rz * bu.z)
                if ang < min_ang:
                    min_ang = ang
                if ang > max_ang:
                    max_ang = ang
        if hits >= 2:
            var clipped = ec
            var span = max_ang - min_ang
            if ec.kind == EDGE_CIRCLE and span < 5.2 and span > 1.0e-4:
                clipped.kind = EDGE_ARC
                clipped.start_angle = min_ang
                clipped.end_angle = max_ang
            elif ec.kind == EDGE_ARC and span > 1.0e-4:
                clipped.start_angle = min_ang
                clipped.end_angle = max_ang
            out.append(clipped)
    return out^


comptime _BSP_EPS: Float64 = 1e-6
comptime _COPLANAR: Int = 0
comptime _FRONT: Int = 1
comptime _BACK: Int = 2
comptime _SPANNING: Int = 3


def _split_poly_by_plane(
    plane: _Plane,
    poly: _BspPoly,
    mut coplanar_front: List[_BspPoly],
    mut coplanar_back: List[_BspPoly],
    mut front: List[_BspPoly],
    mut back: List[_BspPoly],
):
    var poly_type = 0
    var n = len(poly.pts)
    var types = List[Int](length=n, fill=0)
    for i in range(n):
        var t = plane.n.dot(poly.pts[i]) - plane.w
        var pt_type = _BACK if t < -_BSP_EPS else (_FRONT if t > _BSP_EPS else _COPLANAR)
        poly_type |= pt_type
        types[i] = pt_type

    if poly_type == _COPLANAR:
        if plane.n.dot(poly.plane.n) > 0.0:
            coplanar_front.append(poly.copy())
        else:
            coplanar_back.append(poly.copy())
    elif poly_type == _FRONT:
        front.append(poly.copy())
    elif poly_type == _BACK:
        back.append(poly.copy())
    else:
        var f_pts = List[_Vec3d]()
        var b_pts = List[_Vec3d]()
        for i in range(n):
            var j = (i + 1) % n
            var ti = types[i]
            var tj = types[j]
            var vi = poly.pts[i]
            var vj = poly.pts[j]
            if ti != _BACK:
                f_pts.append(vi)
            if ti != _FRONT:
                b_pts.append(vi)
            if (ti | tj) == _SPANNING:
                var denom = plane.n.dot(vj - vi)
                if abs(denom) > 1e-12:
                    var t = (plane.w - plane.n.dot(vi)) / denom
                    var v = vi + (vj - vi) * t
                    f_pts.append(v)
                    b_pts.append(v)
        if len(f_pts) >= 3:
            var f_curves = _clip_edge_curves_for_pts(poly.edge_curves, f_pts)
            front.append(_BspPoly(f_pts^, poly.plane, poly.tag, poly.surface, f_curves^))
        if len(b_pts) >= 3:
            var b_curves = _clip_edge_curves_for_pts(poly.edge_curves, b_pts)
            back.append(_BspPoly(b_pts^, poly.plane, poly.tag, poly.surface, b_curves^))


def _choose_split_plane(polys: List[_BspPoly]) -> _Plane:
    """Samples up to 8 candidate planes and picks the one minimizing `abs(front - back) + 2 * splits`."""
    var n = len(polys)
    if n <= 1:
        return polys[0].plane
    var sample_count = min(n, 8)
    var best_plane = polys[0].plane
    var best_score = -1
    for ci in range(sample_count):
        var cand_idx = (ci * n) // sample_count
        var cand = polys[cand_idx].plane
        var front_cnt = 0
        var back_cnt = 0
        var splits = 0
        for pi in range(n):
            ref poly = polys[pi]
            var poly_type = 0
            for vi in range(len(poly.pts)):
                var t = cand.n.dot(poly.pts[vi]) - cand.w
                var pt_type = _BACK if t < -_BSP_EPS else (_FRONT if t > _BSP_EPS else _COPLANAR)
                poly_type |= pt_type
                if poly_type == _SPANNING:
                    break
            if poly_type == _FRONT:
                front_cnt += 1
            elif poly_type == _BACK:
                back_cnt += 1
            elif poly_type == _SPANNING:
                splits += 1
        var score = abs(front_cnt - back_cnt) + 2 * splits
        if best_score < 0 or score < best_score:
            best_score = score
            best_plane = cand
            if best_score == 0:
                break
    return best_plane


struct _BspNode(Copyable, Movable):
    var has_plane: Bool
    var plane: _Plane
    var front_idx: Int
    var back_idx: Int
    var polys: List[_BspPoly]

    def __init__(out self):
        self.has_plane = False
        self.plane = _Plane(_Vec3d(0.0, 1.0, 0.0), 0.0)
        self.front_idx = -1
        self.back_idx = -1
        self.polys = List[_BspPoly]()

    def __init__(out self, *, copy: Self):
        self.has_plane = copy.has_plane
        self.plane = copy.plane
        self.front_idx = copy.front_idx
        self.back_idx = copy.back_idx
        self.polys = copy.polys.copy()


struct _BspTree(Copyable, Movable):
    var nodes: List[_BspNode]

    def __init__(out self):
        self.nodes = List[_BspNode]()
        self.nodes.append(_BspNode())

    def __init__(out self, *, copy: Self):
        self.nodes = copy.nodes.copy()

    def build(mut self, node_idx: Int, polys: List[_BspPoly], depth: Int = 0):
        if len(polys) == 0:
            return
        if depth > 64:
            # Preserve deep-branch polygons as leaf coplanars instead of silently dropping faces
            for i in range(len(polys)):
                self.nodes[node_idx].coplanar.append(polys[i].copy())
            return
        if not self.nodes[node_idx].has_plane:
            self.nodes[node_idx].plane = _choose_split_plane(polys)
            self.nodes[node_idx].has_plane = True
        var plane = self.nodes[node_idx].plane
        var coplanar = List[_BspPoly]()
        var front = List[_BspPoly]()
        var back = List[_BspPoly]()
        for i in range(len(polys)):
            var cp_b = List[_BspPoly]()
            _split_poly_by_plane(plane, polys[i], coplanar, cp_b, front, back)
            for k in range(len(cp_b)):
                coplanar.append(cp_b[k].copy())
        for k in range(len(coplanar)):
            self.nodes[node_idx].polys.append(coplanar[k].copy())
        if len(front) > 0:
            if self.nodes[node_idx].front_idx < 0:
                var fi = len(self.nodes)
                self.nodes.append(_BspNode())
                self.nodes[node_idx].front_idx = fi
            var fi = self.nodes[node_idx].front_idx
            self.build(fi, front, depth + 1)
        if len(back) > 0:
            if self.nodes[node_idx].back_idx < 0:
                var bi = len(self.nodes)
                self.nodes.append(_BspNode())
                self.nodes[node_idx].back_idx = bi
            var bi = self.nodes[node_idx].back_idx
            self.build(bi, back, depth + 1)

    def invert(mut self):
        for i in range(len(self.nodes)):
            ref nd = self.nodes[i]
            for pi in range(len(nd.polys)):
                nd.polys[pi].flip()
            if nd.has_plane:
                nd.plane = nd.plane.flip()
            var tmp = nd.front_idx
            nd.front_idx = nd.back_idx
            nd.back_idx = tmp

    def clip_polygons(self, node_idx: Int, polys: List[_BspPoly]) -> List[_BspPoly]:
        if node_idx < 0 or not self.nodes[node_idx].has_plane:
            return polys.copy()
        var plane = self.nodes[node_idx].plane
        var front = List[_BspPoly]()
        var back = List[_BspPoly]()
        var cf = List[_BspPoly]()
        var cb = List[_BspPoly]()
        for i in range(len(polys)):
            _split_poly_by_plane(plane, polys[i], cf, cb, front, back)
        for i in range(len(cf)):
            front.append(cf[i].copy())
        for i in range(len(cb)):
            back.append(cb[i].copy())
        var fi = self.nodes[node_idx].front_idx
        var bi = self.nodes[node_idx].back_idx
        if fi >= 0:
            front = self.clip_polygons(fi, front)
        if bi >= 0:
            back = self.clip_polygons(bi, back)
        else:
            back = List[_BspPoly]()
        for i in range(len(back)):
            front.append(back[i].copy())
        return front^

    def clip_to(mut self, other: Self):
        for i in range(len(self.nodes)):
            var clipped = other.clip_polygons(0, self.nodes[i].polys)
            self.nodes[i].polys = clipped^

    def all_polygons(self) -> List[_BspPoly]:
        var out = List[_BspPoly]()
        for i in range(len(self.nodes)):
            for pi in range(len(self.nodes[i].polys)):
                out.append(self.nodes[i].polys[pi].copy())
        return out^


def _collect_face_edge_curves(solid: BRepSolid, f: BRepFace) -> List[EdgeCurve]:
    """Extracts analytic non-line `EdgeCurve`s bound to or incident on `f`."""
    var out = List[EdgeCurve]()
    if len(solid.edge_curves) == 0:
        return out^
    var seen = List[Bool](length=len(solid.edge_curves), fill=False)
    for ei in range(len(f.outer_edges)):
        var idx = f.outer_edges[ei]
        if idx >= 0 and idx < len(solid.edge_curves) and not seen[idx]:
            var ck = solid.edge_curves[idx].kind
            if (ck == EDGE_CIRCLE or ck == EDGE_ARC) and solid.edge_curves[idx].radius > 1.0e-7:
                seen[idx] = True
                out.append(solid.edge_curves[idx])
    for hi in range(len(f.hole_edges)):
        ref he = f.hole_edges[hi]
        for ei in range(len(he)):
            var idx = he[ei]
            if idx >= 0 and idx < len(solid.edge_curves) and not seen[idx]:
                var ck = solid.edge_curves[idx].kind
                if (ck == EDGE_CIRCLE or ck == EDGE_ARC) and solid.edge_curves[idx].radius > 1.0e-7:
                    seen[idx] = True
                    out.append(solid.edge_curves[idx])
    if len(out) == 0:
        var f_pts = List[_Vec3d](capacity=len(f.outer))
        for k in range(len(f.outer)):
            var v = solid.vertex_f64(f.outer[k])
            f_pts.append(_Vec3d(v.x, v.y, v.z))
        out = _clip_edge_curves_for_pts(solid.edge_curves, f_pts)
    return out^


def _solid_to_bsp_polys(solid: BRepSolid) -> List[_BspPoly]:
    var out = List[_BspPoly]()
    var v64 = List[Vec3d](capacity=len(solid.vertices))
    for i in range(len(solid.vertices)):
        v64.append(solid.vertex_f64(i))
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        var face_curves = _collect_face_edge_curves(solid, f)
        if len(f.holes) == 0 and len(f.outer) >= 3:
            var pts = List[_Vec3d]()
            for k in range(len(f.outer)):
                var v = v64[f.outer[k]]
                pts.append(_Vec3d(v.x, v.y, v.z))
            var n64 = _compute_loop_normal_f64(v64, f.outer)
            var n = _Vec3d(n64.x, n64.y, n64.z)
            var nl = n.length()
            if nl > 1e-12:
                n = n * (1.0 / nl)
                var w = n.dot(pts[0])
                out.append(_BspPoly(pts^, _Plane(n, w), f.tag, f.surface, face_curves^))
        else:
            var tris = triangulate_brep_face_f64(v64, f)
            var nt = len(tris) // 3
            for ti in range(nt):
                var a = v64[tris[ti * 3]]
                var b = v64[tris[ti * 3 + 1]]
                var c = v64[tris[ti * 3 + 2]]
                var pa = _Vec3d(a.x, a.y, a.z)
                var pb = _Vec3d(b.x, b.y, b.z)
                var pc = _Vec3d(c.x, c.y, c.z)
                var cr = (pb - pa).cross(pc - pa)
                var cl = cr.length()
                if cl < 1e-12:
                    continue
                var n = cr * (1.0 / cl)
                var pts = List[_Vec3d]()
                pts.append(pa); pts.append(pb); pts.append(pc)
                var tri_curves = _clip_edge_curves_for_pts(face_curves, pts)
                out.append(_BspPoly(pts^, _Plane(n, n.dot(pa)), f.tag, f.surface, tri_curves^))
    return out^


def _weld_and_stitch_brep(
    polys: List[_BspPoly], name: String
) -> Tuple[BRepSolid, Int]:
    """Welds shared vertices in Float64, stitches collinear T-junctions, and preserves `AnalyticSurface` & `EdgeCurve` metadata."""
    var solid = BRepSolid(name)
    var vmap = Dict[UInt64, Int]()
    var raw_loops = List[List[Int]]()
    var raw_tags = List[String]()
    var raw_surfaces = List[AnalyticSurface]()
    var raw_curves = List[EdgeCurve]()

    for pi in range(len(polys)):
        ref poly = polys[pi]
        var loop = List[Int]()
        for k in range(len(poly.pts)):
            var p64 = Vec3d(poly.pts[k].x, poly.pts[k].y, poly.pts[k].z)
            var key = _weld_key_f64(p64)
            var found = vmap.get(key)
            var vi: Int
            if found:
                vi = found.value()
            else:
                vi = solid.add_vertex_f64(p64)
                vmap[key] = vi
            if len(loop) == 0 or loop[len(loop) - 1] != vi:
                loop.append(vi)
        if len(loop) >= 2 and loop[0] == loop[len(loop) - 1]:
            _ = loop.pop()
        if len(loop) >= 3:
            raw_loops.append(loop^)
            raw_tags.append(poly.tag)
            raw_surfaces.append(poly.surface)
            for ci in range(len(poly.edge_curves)):
                ref ec = poly.edge_curves[ci]
                if (ec.kind == EDGE_CIRCLE or ec.kind == EDGE_ARC) and ec.radius > 1.0e-7:
                    var dup = False
                    for ei in range(len(raw_curves)):
                        ref ex = raw_curves[ei]
                        var dc = (
                            abs(ex.center.x - ec.center.x)
                            + abs(ex.center.y - ec.center.y)
                            + abs(ex.center.z - ec.center.z)
                        )
                        var da = (
                            abs(ex.axis.x - ec.axis.x)
                            + abs(ex.axis.y - ec.axis.y)
                            + abs(ex.axis.z - ec.axis.z)
                        )
                        if (
                            dc < 1.0e-4
                            and da < 1.0e-3
                            and abs(ex.radius - ec.radius) < 1.0e-4
                        ):
                            # Merge overlapping arcs on the same circle carrier
                            if ec.kind == EDGE_CIRCLE:
                                raw_curves[ei].kind = EDGE_CIRCLE
                                raw_curves[ei].start_angle = 0.0
                                raw_curves[ei].end_angle = 6.283185307179586
                            elif raw_curves[ei].kind == EDGE_ARC:
                                if ec.start_angle < raw_curves[ei].start_angle:
                                    raw_curves[ei].start_angle = ec.start_angle
                                if ec.end_angle > raw_curves[ei].end_angle:
                                    raw_curves[ei].end_angle = ec.end_angle
                            dup = True
                            break
                    if not dup:
                        raw_curves.append(ec)

    # Collinear T-junction stitching in Float64: insert any welded vertex lying strictly inside edge (a, b)
    var stitched = 0
    var nv = len(solid.vertices_f64)
    for li in range(len(raw_loops)):
        ref loop = raw_loops[li]
        var m = len(loop)
        var new_loop = List[Int]()
        for ei in range(m):
            var ia = loop[ei]
            var ib = loop[(ei + 1) % m]
            new_loop.append(ia)
            var pa = solid.vertices_f64[ia]
            var pb = solid.vertices_f64[ib]
            var abx = pb.x - pa.x
            var aby = pb.y - pa.y
            var abz = pb.z - pa.z
            var ab2 = abx * abx + aby * aby + abz * abz
            if ab2 < 1.0e-14:
                continue
            var splits_v = List[Int]()
            var splits_t = List[Float64]()
            for vi in range(nv):
                if vi == ia or vi == ib:
                    continue
                var pv = solid.vertices_f64[vi]
                var dx = pv.x - pa.x
                var dy = pv.y - pa.y
                var dz = pv.z - pa.z
                var t = (dx * abx + dy * aby + dz * abz) / ab2
                if t <= 1.0e-5 or t >= 1.0 - 1.0e-5:
                    continue
                var ex = dx - abx * t
                var ey = dy - aby * t
                var ez = dz - abz * t
                if ex * ex + ey * ey + ez * ez < 1.0e-10:
                    splits_v.append(vi)
                    splits_t.append(t)
            # Insertion-sort splits by parameter t along edge
            for s1 in range(1, len(splits_v)):
                var kv = splits_v[s1]
                var kt = splits_t[s1]
                var s2 = s1 - 1
                while s2 >= 0 and splits_t[s2] > kt:
                    splits_v[s2 + 1] = splits_v[s2]
                    splits_t[s2 + 1] = splits_t[s2]
                    s2 -= 1
                splits_v[s2 + 1] = kv
                splits_t[s2 + 1] = kt
            for si in range(len(splits_v)):
                new_loop.append(splits_v[si])
                stitched += 1
        var fid = solid.add_face_indices(new_loop, raw_tags[li])
        if fid >= 0:
            solid.faces[fid].surface = raw_surfaces[li]

    # Rebind propagated analytic EdgeCurves to welded vertices on the output solid
    for ci in range(len(raw_curves)):
        var ec = raw_curves[ci]
        var ax = _norm_f64(ec.axis)
        var tol_plane = max(2.0e-3, ec.radius * 0.02)
        var tol_rad = max(2.0e-3, ec.radius * 0.05)
        var first_v = -1
        var last_v = -1
        var hits = 0
        for vi in range(nv):
            var p = solid.vertices_f64[vi]
            var dx = p.x - ec.center.x
            var dy = p.y - ec.center.y
            var dz = p.z - ec.center.z
            var axial = dx * ax.x + dy * ax.y + dz * ax.z
            if abs(axial) > tol_plane:
                continue
            var rx = dx - ax.x * axial
            var ry = dy - ax.y * axial
            var rz = dz - ax.z * axial
            var rr = sqrt(max(0.0, rx * rx + ry * ry + rz * rz))
            if abs(rr - ec.radius) <= tol_rad:
                if first_v < 0:
                    first_v = vi
                last_v = vi
                hits += 1
        if hits >= 2:
            ec.v0 = first_v
            ec.v1 = first_v if ec.kind == EDGE_CIRCLE else last_v
            solid.add_edge_curve(ec)

    solid.bind_face_edge_curves()
    return (solid^, stitched)


def brep_boolean(
    a: BRepSolid, b: BRepSolid, op: Int, name: String = "Boolean"
) -> Tuple[BRepSolid, BRepBooleanReport]:
    """Exact 64-bit planar BSP boolean CSG (`UNION`, `SUBTRACT`, `INTERSECT`) + T-junction stitching."""
    var rep = BRepBooleanReport(op)
    rep.input_a_faces = len(a.faces)
    rep.input_b_faces = len(b.faces)

    var tree_a = _BspTree()
    var tree_b = _BspTree()
    tree_a.build(0, _solid_to_bsp_polys(a))
    tree_b.build(0, _solid_to_bsp_polys(b))

    if op == BREP_BOOL_UNION:
        tree_a.clip_to(tree_b)
        tree_b.clip_to(tree_a)
        tree_b.invert()
        tree_b.clip_to(tree_a)
        tree_b.invert()
        tree_a.build(0, tree_b.all_polygons())
    elif op == BREP_BOOL_SUBTRACT:
        tree_a.invert()
        tree_a.clip_to(tree_b)
        tree_b.clip_to(tree_a)
        tree_b.invert()
        tree_b.clip_to(tree_a)
        tree_b.invert()
        tree_a.build(0, tree_b.all_polygons())
        tree_a.invert()
    else:
        # INTERSECT
        tree_a.invert()
        tree_b.clip_to(tree_a)
        tree_b.invert()
        tree_a.clip_to(tree_b)
        tree_b.clip_to(tree_a)
        tree_a.build(0, tree_b.all_polygons())
        tree_a.invert()

    var out_polys = tree_a.all_polygons()
    var built = _weld_and_stitch_brep(out_polys, name)
    rep.output_faces = len(built[0].faces)
    rep.welded_vertices = len(built[0].vertices)
    rep.tjunctions_stitched = built[1]
    return (built[0].copy(), rep^)


def brep_union(a: BRepSolid, b: BRepSolid, name: String = "Union") -> BRepSolid:
    return brep_boolean(a, b, BREP_BOOL_UNION, name)[0].copy()


def brep_subtract(a: BRepSolid, b: BRepSolid, name: String = "Subtract") -> BRepSolid:
    return brep_boolean(a, b, BREP_BOOL_SUBTRACT, name)[0].copy()


def brep_intersect(a: BRepSolid, b: BRepSolid, name: String = "Intersect") -> BRepSolid:
    return brep_boolean(a, b, BREP_BOOL_INTERSECT, name)[0].copy()


# ---------------------------------------------------------------------------
# 5 Built-In Parametric Mechanical & Architectural B-Rep Presets
# ---------------------------------------------------------------------------

def cad_preset_names() -> List[String]:
    var out = List[String]()
    out.append("mounting_plate")
    out.append("flanged_pipe")
    out.append("hollow_enclosure")
    out.append("l_bracket")
    out.append("polysolid_room")
    return out^


def cad_preset_by_name(name: String) -> BRepSolid:
    if name == "flanged_pipe":
        var prof = List[Vec2]()
        prof.append(Vec2(Float32(0.030), Float32(0.000)))
        prof.append(Vec2(Float32(0.060), Float32(0.000)))
        prof.append(Vec2(Float32(0.060), Float32(0.012)))
        prof.append(Vec2(Float32(0.038), Float32(0.012)))
        prof.append(Vec2(Float32(0.038), Float32(0.100)))
        prof.append(Vec2(Float32(0.030), Float32(0.100)))
        return brep_revolve(prof, 24, "flanged_pipe")
    if name == "hollow_enclosure":
        var outer = brep_box(Float32(0.16), Float32(0.08), Float32(0.12), Vec3(0.0, 0.04, 0.0), "enclosure_outer")
        return brep_shell(outer, Float32(0.006), "hollow_enclosure")
    if name == "l_bracket":
        var base = brep_box(Float32(0.10), Float32(0.014), Float32(0.06), Vec3(0.0, 0.007, 0.0))
        var riser = brep_box(Float32(0.014), Float32(0.08), Float32(0.06), Vec3(-0.043, 0.047, 0.0))
        var body = brep_union(base, riser, "l_bracket_body")
        var hole = brep_cylinder(Float32(0.010), Float32(0.04), 12, Vec3(0.025, 0.007, 0.0))
        return brep_subtract(body, hole, "l_bracket")
    if name == "polysolid_room":
        var path = List[Vec2]()
        path.append(Vec2(Float32(0.0), Float32(0.0)))
        path.append(Vec2(Float32(4.0), Float32(0.0)))
        path.append(Vec2(Float32(4.0), Float32(3.0)))
        path.append(Vec2(Float32(1.2), Float32(3.0)))
        return brep_polysolid_wall(path, Float32(0.24), Float32(2.8), Float32(0.0), "polysolid_room")
    # mounting_plate: 120mm x 80mm x 10mm rounded plate with 4 x 8mm corner through-holes
    var outer = wire_rounded_rect(Float32(0.12), Float32(0.08), Float32(0.01), 4)
    var holes = List[Wire2D]()
    holes.append(wire_circle(Float32(0.004), 12, Vec2(Float32(-0.045), Float32(-0.025))))
    holes.append(wire_circle(Float32(0.004), 12, Vec2(Float32(0.045), Float32(-0.025))))
    holes.append(wire_circle(Float32(0.004), 12, Vec2(Float32(0.045), Float32(0.025))))
    holes.append(wire_circle(Float32(0.004), 12, Vec2(Float32(-0.045), Float32(0.025))))
    return brep_extrude(outer, holes, Float32(0.010), Float32(0.0), "mounting_plate")


# ---------------------------------------------------------------------------
# Precision Float64 Analytic B-Rep Primitives & Edge Fillet / Chamfer Ops
# ---------------------------------------------------------------------------


def brep_cylinder_analytic(
    radius: Float64,
    height: Float64,
    segs: Int = 24,
    center: Vec3d = Vec3d(0.0, 0.0, 0.0),
    name: String = "AnalyticCylinder",
) -> BRepSolid:
    """Precision Float64 cylinder carrying exact `SURFACE_CYLINDER` and `EDGE_CIRCLE` carriers."""
    var s = brep_cylinder(Float32(radius), Float32(height), max(8, segs), center.to_vec3(), name)
    var n = max(8, segs)
    var hh = height * 0.5
    s.vertices_f64 = List[Vec3d](capacity=len(s.vertices))
    for i in range(len(s.vertices)):
        s.vertices_f64.append(Vec3d.from_vec3(s.vertices[i]))
    # Upgrade exact Float64 ring coordinates & attach analytic surface/circle metadata
    var tau64 = 6.283185307179586
    if len(s.vertices_f64) >= 2 * n:
        for i in range(n):
            var ang = tau64 * Float64(i) / Float64(n)
            var px = center.x + cos(ang) * radius
            var pz = center.z + sin(ang) * radius
            s.vertices_f64[i] = Vec3d(px, center.y - hh, pz)
            s.vertices[i] = s.vertices_f64[i].to_vec3()
            s.vertices_f64[n + i] = Vec3d(px, center.y + hh, pz)
            s.vertices[n + i] = s.vertices_f64[n + i].to_vec3()
    var cyl_surf = AnalyticSurface(SURFACE_CYLINDER, center, Vec3d(0.0, 1.0, 0.0), radius, 0.0)
    for fi in range(len(s.faces)):
        if abs(s.faces[fi].normal.y) < Float32(0.5):
            s.faces[fi].surface = cyl_surf
    s.add_edge_curve(EdgeCurve(EDGE_CIRCLE, 0, 0, Vec3d(center.x, center.y - hh, center.z), Vec3d(0.0, 1.0, 0.0), radius))
    s.add_edge_curve(EdgeCurve(EDGE_CIRCLE, n, n, Vec3d(center.x, center.y + hh, center.z), Vec3d(0.0, 1.0, 0.0), radius))
    s.bind_face_edge_curves()
    return s^


def brep_sphere_analytic(
    radius: Float64,
    u_segs: Int = 16,
    v_segs: Int = 8,
    center: Vec3d = Vec3d(0.0, 0.0, 0.0),
    name: String = "AnalyticSphere",
) -> BRepSolid:
    """Precision Float64 UV-sphere B-Rep solid carrying exact `SURFACE_SPHERE` metadata."""
    var s = BRepSolid(name)
    var nu = max(8, u_segs)
    var nv = max(4, v_segs)
    var pi64 = 3.141592653589793
    var tau64 = 6.283185307179586
    var sph_surf = AnalyticSurface(SURFACE_SPHERE, center, Vec3d(0.0, 1.0, 0.0), radius, 0.0)

    var south = s.add_vertex_f64(Vec3d(center.x, center.y - radius, center.z))
    var rings = List[List[Int]]()
    for iv in range(1, nv):
        var phi = -pi64 * 0.5 + pi64 * Float64(iv) / Float64(nv)
        var cp = cos(phi); var sp = sin(phi)
        var ring = List[Int](capacity=nu)
        for iu in range(nu):
            var th = tau64 * Float64(iu) / Float64(nu)
            ring.append(s.add_vertex_f64(Vec3d(center.x + radius * cp * cos(th), center.y + radius * sp, center.z + radius * cp * sin(th))))
        rings.append(ring^)
    var north = s.add_vertex_f64(Vec3d(center.x, center.y + radius, center.z))

    # South cap triangles
    for iu in range(nu):
        var nxt = (iu + 1) % nu
        var fid = s.add_face_indices([south, rings[0][iu], rings[0][nxt]], "sphere")
        if fid >= 0:
            s.faces[fid].surface = sph_surf
    # Middle quad bands
    for iv in range(len(rings) - 1):
        for iu in range(nu):
            var nxt = (iu + 1) % nu
            var fid = s.add_face_indices([rings[iv][iu], rings[iv + 1][iu], rings[iv + 1][nxt], rings[iv][nxt]], "sphere")
            if fid >= 0:
                s.faces[fid].surface = sph_surf
    # North cap triangles
    var top_r = len(rings) - 1
    for iu in range(nu):
        var nxt = (iu + 1) % nu
        var fid = s.add_face_indices([rings[top_r][iu], north, rings[top_r][nxt]], "sphere")
        if fid >= 0:
            s.faces[fid].surface = sph_surf
    s.add_edge_curve(EdgeCurve(EDGE_CIRCLE, rings[len(rings) // 2][0], rings[len(rings) // 2][0], center, Vec3d(0.0, 1.0, 0.0), radius))
    s.bind_face_edge_curves()
    return s^


def brep_cone_analytic(
    base_radius: Float64,
    top_radius: Float64,
    height: Float64,
    segs: Int = 20,
    center: Vec3d = Vec3d(0.0, 0.0, 0.0),
    name: String = "AnalyticCone",
) -> BRepSolid:
    """Precision Float64 frustum/cone B-Rep carrying exact `SURFACE_CONE` and `EDGE_CIRCLE` carriers."""
    var s = BRepSolid(name)
    var n = max(8, segs)
    var hh = height * 0.5
    var r0 = max(1.0e-4, base_radius)
    var r1 = max(1.0e-4, top_radius)
    var tau64 = 6.283185307179586
    var half_ang = atan2(abs(r0 - r1), max(1.0e-6, height))
    var cone_surf = AnalyticSurface(SURFACE_CONE, Vec3d(center.x, center.y - hh, center.z), Vec3d(0.0, 1.0, 0.0), r0, half_ang)

    var bot = List[Int](capacity=n)
    var top = List[Int](capacity=n)
    for i in range(n):
        var th = tau64 * Float64(i) / Float64(n)
        var ct = cos(th); var st = sin(th)
        bot.append(s.add_vertex_f64(Vec3d(center.x + r0 * ct, center.y - hh, center.z + r0 * st)))
        top.append(s.add_vertex_f64(Vec3d(center.x + r1 * ct, center.y + hh, center.z + r1 * st)))
    var bot_rev = List[Int](capacity=n)
    for i in range(n):
        bot_rev.append(bot[n - 1 - i])
    _ = s.add_face_indices(bot_rev, "bottom")
    _ = s.add_face_indices(top, "top")
    for i in range(n):
        var nxt = (i + 1) % n
        var fid = s.add_face_indices([bot[i], bot[nxt], top[nxt], top[i]], "cone_side")
        if fid >= 0:
            s.faces[fid].surface = cone_surf
    if _fast_signed_volume(s) < Float32(0.0):
        _flip_solid_winding(s)
    s.add_edge_curve(EdgeCurve(EDGE_CIRCLE, bot[0], bot[0], Vec3d(center.x, center.y - hh, center.z), Vec3d(0.0, 1.0, 0.0), r0))
    s.add_edge_curve(EdgeCurve(EDGE_CIRCLE, top[0], top[0], Vec3d(center.x, center.y + hh, center.z), Vec3d(0.0, 1.0, 0.0), r1))
    s.bind_face_edge_curves()
    return s^


def brep_torus_analytic(
    major_radius: Float64,
    minor_radius: Float64,
    major_segs: Int = 24,
    minor_segs: Int = 12,
    center: Vec3d = Vec3d(0.0, 0.0, 0.0),
    name: String = "AnalyticTorus",
) -> BRepSolid:
    """Precision Float64 torus B-Rep solid carrying exact `SURFACE_TORUS` and `EDGE_CIRCLE` carriers."""
    var s = BRepSolid(name)
    var R = max(1.0e-3, major_radius)
    var r = max(1.0e-4, min(minor_radius, R * 0.95))
    var nu = max(8, major_segs)
    var nv = max(6, minor_segs)
    var tau64 = 6.283185307179586
    var tor_surf = AnalyticSurface(SURFACE_TORUS, center, Vec3d(0.0, 1.0, 0.0), R, 0.0, r)

    var rings = List[List[Int]]()
    for iu in range(nu):
        var th = tau64 * Float64(iu) / Float64(nu)
        var ct = cos(th); var st = sin(th)
        var ring = List[Int](capacity=nv)
        for iv in range(nv):
            var ph = tau64 * Float64(iv) / Float64(nv)
            var cp = cos(ph); var sp = sin(ph)
            var rad = R + r * cp
            ring.append(s.add_vertex_f64(Vec3d(center.x + rad * ct, center.y + r * sp, center.z + rad * st)))
        rings.append(ring^)

    for iu in range(nu):
        var iu1 = (iu + 1) % nu
        for iv in range(nv):
            var iv1 = (iv + 1) % nv
            var fid = s.add_face_indices(
                [rings[iu][iv], rings[iu1][iv], rings[iu1][iv1], rings[iu][iv1]], "torus"
            )
            if fid >= 0:
                s.faces[fid].surface = tor_surf
    if _fast_signed_volume(s) < Float32(0.0):
        _flip_solid_winding(s)
    s.add_edge_curve(EdgeCurve(EDGE_CIRCLE, rings[0][0], rings[0][0], center, Vec3d(0.0, 1.0, 0.0), R + r))
    s.add_edge_curve(EdgeCurve(EDGE_CIRCLE, rings[0][nv // 2], rings[0][nv // 2], center, Vec3d(0.0, 1.0, 0.0), R - r))
    s.bind_face_edge_curves()
    return s^


def brep_fillet_box(
    width: Float64,
    height: Float64,
    depth: Float64,
    fillet_radius: Float64,
    arc_segs: Int = 6,
    center: Vec3d = Vec3d(0.0, 0.0, 0.0),
    name: String = "FilletedBox",
) -> BRepSolid:
    """Analytical vertical-edge fillet on a Float64 box attaching exact `SURFACE_CYLINDER` & `EDGE_ARC` carriers."""
    var r = max(1.0e-4, min(fillet_radius, min(width, depth) * 0.45))
    var cs = max(2, arc_segs)
    var prof = wire_rounded_rect(Float32(width), Float32(depth), Float32(r), cs, Vec2(Float32(center.x), Float32(center.z)))
    var solid = brep_extrude(prof, List[Wire2D](), Float32(height), Float32(center.y - height * 0.5), name)
    var hw = width * 0.5
    var hd = depth * 0.5
    var cxs = [hw - r, -hw + r, -hw + r, hw - r]
    var czs = [hd - r, hd - r, -hd + r, -hd + r]
    # Tag corner faces with exact `SURFACE_CYLINDER` and attach `EDGE_ARC` curves
    var pi64 = 3.141592653589793
    var a0s = [0.0, pi64 * 0.5, pi64, pi64 * 1.5]
    for ci in range(4):
        var cc = Vec3d(center.x + cxs[ci], center.y, center.z + czs[ci])
        solid.add_edge_curve(EdgeCurve(EDGE_ARC, 0, 0, Vec3d(cc.x, center.y + height * 0.5, cc.z), Vec3d(0.0, 1.0, 0.0), r, a0s[ci], a0s[ci] + pi64 * 0.5))
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        if abs(f.normal.y) < Float32(0.5) and abs(f.normal.x) > Float32(0.05) and abs(f.normal.z) > Float32(0.05):
            # Corner fillet cylindrical face: match nearest fillet center
            var p0 = solid.vertex_f64(f.outer[0])
            var best_ci = 0
            var best_d2 = 1.0e30
            for ci in range(4):
                var dx = p0.x - (center.x + cxs[ci])
                var dz = p0.z - (center.z + czs[ci])
                var d2 = dx * dx + dz * dz
                if d2 < best_d2:
                    best_d2 = d2
                    best_ci = ci
            solid.faces[fi].surface = AnalyticSurface(
                SURFACE_CYLINDER,
                Vec3d(center.x + cxs[best_ci], center.y, center.z + czs[best_ci]),
                Vec3d(0.0, 1.0, 0.0),
                r,
                0.0,
            )
            solid.faces[fi].tag = "fillet_cylinder"
    solid.bind_face_edge_curves()
    return solid^


def brep_chamfer_box(
    width: Float64,
    height: Float64,
    depth: Float64,
    chamfer_dist: Float64,
    center: Vec3d = Vec3d(0.0, 0.0, 0.0),
    name: String = "ChamferedBox",
) -> BRepSolid:
    """Analytical 45-degree vertical-edge chamfer on a Float64 box (watertight octagonal extrusion)."""
    var d = max(1.0e-4, min(chamfer_dist, min(width, depth) * 0.45))
    var hw = Float32(width * 0.5)
    var hd = Float32(depth * 0.5)
    var df = Float32(d)
    var cx = Float32(center.x)
    var cz = Float32(center.z)
    var w = Wire2D()
    w.points.append(Vec2(cx + hw - df, cz - hd))
    w.points.append(Vec2(cx + hw, cz - hd + df))
    w.points.append(Vec2(cx + hw, cz + hd - df))
    w.points.append(Vec2(cx + hw - df, cz + hd))
    w.points.append(Vec2(cx - hw + df, cz + hd))
    w.points.append(Vec2(cx - hw, cz + hd - df))
    w.points.append(Vec2(cx - hw, cz - hd + df))
    w.points.append(Vec2(cx - hw + df, cz - hd))
    w.ensure_ccw()
    var solid = brep_extrude(w, List[Wire2D](), Float32(height), Float32(center.y - height * 0.5), name)
    for fi in range(len(solid.faces)):
        if abs(solid.faces[fi].normal.y) < Float32(0.5) and abs(solid.faces[fi].normal.x) > Float32(0.2) and abs(solid.faces[fi].normal.z) > Float32(0.2):
            solid.faces[fi].tag = "chamfer"
    return solid^


# ============================================================================
# NURBS Curves & Surfaces (Cox-de Boor B-Spline Basis) + General Edge Operators
# ============================================================================


def _make_clamped_uniform_knots(num_ctrl: Int, degree: Int) -> List[Float64]:
    """Generates a clamped uniform knot vector of length `num_ctrl + degree + 1` in `[0, 1]`."""
    var m = num_ctrl + degree + 1
    var knots = List[Float64](capacity=m)
    var interior = num_ctrl - degree - 1
    for i in range(m):
        if i <= degree:
            knots.append(0.0)
        elif i >= num_ctrl:
            knots.append(1.0)
        else:
            knots.append(Float64(i - degree) / Float64(interior + 1))
    return knots^


def bspline_basis_all(degree: Int, u: Float64, knots: List[Float64], num_ctrl: Int) -> List[Float64]:
    """Evaluates all `num_ctrl` Cox-de Boor B-spline basis functions $N_{i,p}(u)$ iteratively."""
    var n = num_ctrl
    var N = List[Float64](length=n, fill=0.0)
    if n <= 0 or degree < 0 or len(knots) != n + degree + 1:
        return N^
    var u_min = knots[degree]
    var u_max = knots[n]
    var uc = max(u_min, min(u_max, u))

    # Degree 0 indicator functions (with closed upper boundary at u == u_max)
    for i in range(n):
        var k0 = knots[i]
        var k1 = knots[i + 1]
        if (uc >= k0 and uc < k1) or (uc == u_max and k1 == u_max and k0 < k1):
            N[i] = 1.0
    # Handle degenerate case where u_max == u_min
    var sum0 = 0.0
    for i in range(n):
        sum0 += N[i]
    if sum0 == 0.0:
        N[n - 1] = 1.0

    # Iterative Cox-de Boor recursion from degree 1..p
    var prev = List[Float64](length=n, fill=0.0)
    for p in range(1, degree + 1):
        for i in range(n):
            prev[i] = N[i]
            N[i] = 0.0
        for i in range(n):
            var denom1 = knots[i + p] - knots[i]
            var term1 = ((uc - knots[i]) / denom1) * prev[i] if denom1 > 1.0e-15 else 0.0
            var term2 = 0.0
            if i + 1 < n:
                var denom2 = knots[i + p + 1] - knots[i + 1]
                if denom2 > 1.0e-15:
                    term2 = ((knots[i + p + 1] - uc) / denom2) * prev[i + 1]
            N[i] = term1 + term2
    return N^


def bspline_basis(i: Int, degree: Int, u: Float64, knots: List[Float64]) -> Float64:
    """Evaluates single Cox-de Boor B-spline basis function $N_{i,p}(u)$."""
    var num_ctrl = len(knots) - degree - 1
    if i < 0 or i >= num_ctrl:
        return 0.0
    var vals = bspline_basis_all(degree, u, knots, num_ctrl)
    return vals[i]


struct NurbsCurve(Copyable, Movable):
    """Float64 rational B-spline (NURBS) 3D curve evaluated via Cox-de Boor basis."""
    var degree: Int
    var control_points: List[Vec3d]
    var weights: List[Float64]
    var knots: List[Float64]

    def __init__(out self, degree: Int = 3):
        self.degree = degree
        self.control_points = List[Vec3d]()
        self.weights = List[Float64]()
        self.knots = List[Float64]()

    def __init__(out self, *, copy: Self):
        self.degree = copy.degree
        self.control_points = copy.control_points.copy()
        self.weights = copy.weights.copy()
        self.knots = copy.knots.copy()

    @staticmethod
    def uniform_clamped(
        degree: Int,
        pts: List[Vec3d],
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        var c = Self(max(1, min(degree, max(1, len(pts) - 1))))
        c.control_points = pts.copy()
        if len(weights) == len(pts):
            c.weights = weights.copy()
        else:
            c.weights = List[Float64](length=len(pts), fill=1.0)
        c.knots = _make_clamped_uniform_knots(len(pts), c.degree)
        return c^

    def is_valid(self) -> Bool:
        var n = len(self.control_points)
        if n < 2 or self.degree < 1 or self.degree >= n:
            return False
        if len(self.weights) != n or len(self.knots) != n + self.degree + 1:
            return False
        for i in range(n):
            if self.weights[i] <= 0.0:
                return False
        for i in range(1, len(self.knots)):
            if self.knots[i] < self.knots[i - 1]:
                return False
        return True

    def evaluate(self, u: Float64) -> Vec3d:
        """Evaluates rational NURBS point $C(u)$ using Cox-de Boor basis."""
        if not self.is_valid():
            return Vec3d(0.0, 0.0, 0.0)
        var n = len(self.control_points)
        var basis = bspline_basis_all(self.degree, u, self.knots, n)
        var num = Vec3d(0.0, 0.0, 0.0)
        var den = 0.0
        for i in range(n):
            var bw = basis[i] * self.weights[i]
            if bw != 0.0:
                num = num + self.control_points[i] * bw
                den += bw
        if den <= 1.0e-15:
            return self.control_points[0]
        return num * (1.0 / den)

    def tangent(self, u: Float64) -> Vec3d:
        """Normalized tangent vector $C'(u) / \\|C'(u)\\|$ via central finite difference."""
        if not self.is_valid():
            return Vec3d(1.0, 0.0, 0.0)
        var u0 = self.knots[self.degree]
        var u1 = self.knots[len(self.control_points)]
        var eps = max(1.0e-6, (u1 - u0) * 1.0e-4)
        var a = max(u0, u - eps)
        var b = min(u1, u + eps)
        return _norm_f64(self.evaluate(b) - self.evaluate(a))

    def sample_polyline(self, samples: Int = 32) -> List[Vec3d]:
        var out = List[Vec3d]()
        if not self.is_valid():
            return out^
        var cnt = max(2, samples)
        var u0 = self.knots[self.degree]
        var u1 = self.knots[len(self.control_points)]
        for i in range(cnt):
            var t = Float64(i) / Float64(cnt - 1)
            out.append(self.evaluate(u0 + (u1 - u0) * t))
        return out^


struct NurbsSurface(Copyable, Movable):
    """Float64 tensor-product rational B-spline (NURBS) surface."""
    var degree_u: Int
    var degree_v: Int
    var num_u: Int
    var num_v: Int
    var control_points: List[Vec3d]  # row-major: i * num_v + j
    var weights: List[Float64]
    var knots_u: List[Float64]
    var knots_v: List[Float64]

    def __init__(out self, degree_u: Int = 3, degree_v: Int = 3):
        self.degree_u = degree_u
        self.degree_v = degree_v
        self.num_u = 0
        self.num_v = 0
        self.control_points = List[Vec3d]()
        self.weights = List[Float64]()
        self.knots_u = List[Float64]()
        self.knots_v = List[Float64]()

    def __init__(out self, *, copy: Self):
        self.degree_u = copy.degree_u
        self.degree_v = copy.degree_v
        self.num_u = copy.num_u
        self.num_v = copy.num_v
        self.control_points = copy.control_points.copy()
        self.weights = copy.weights.copy()
        self.knots_u = copy.knots_u.copy()
        self.knots_v = copy.knots_v.copy()

    @staticmethod
    def uniform_clamped(
        degree_u: Int,
        degree_v: Int,
        num_u: Int,
        num_v: Int,
        pts: List[Vec3d],
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        var s = Self(
            max(1, min(degree_u, max(1, num_u - 1))),
            max(1, min(degree_v, max(1, num_v - 1))),
        )
        s.num_u = num_u
        s.num_v = num_v
        s.control_points = pts.copy()
        if len(weights) == len(pts):
            s.weights = weights.copy()
        else:
            s.weights = List[Float64](length=len(pts), fill=1.0)
        s.knots_u = _make_clamped_uniform_knots(num_u, s.degree_u)
        s.knots_v = _make_clamped_uniform_knots(num_v, s.degree_v)
        return s^

    def is_valid(self) -> Bool:
        if self.num_u < 2 or self.num_v < 2:
            return False
        if self.degree_u < 1 or self.degree_u >= self.num_u or self.degree_v < 1 or self.degree_v >= self.num_v:
            return False
        var total = self.num_u * self.num_v
        if len(self.control_points) != total or len(self.weights) != total:
            return False
        if len(self.knots_u) != self.num_u + self.degree_u + 1 or len(self.knots_v) != self.num_v + self.degree_v + 1:
            return False
        for i in range(total):
            var w = self.weights[i]
            if not isfinite(w) or w <= 0.0:
                return False
        for i in range(len(self.knots_u)):
            if not isfinite(self.knots_u[i]):
                return False
            if i > 0 and self.knots_u[i] < self.knots_u[i - 1]:
                return False
        if self.knots_u[self.num_u] <= self.knots_u[self.degree_u]:
            return False
        for i in range(len(self.knots_v)):
            if not isfinite(self.knots_v[i]):
                return False
            if i > 0 and self.knots_v[i] < self.knots_v[i - 1]:
                return False
        if self.knots_v[self.num_v] <= self.knots_v[self.degree_v]:
            return False
        return True

    def evaluate(self, u: Float64, v: Float64) -> Vec3d:
        """Evaluates tensor-product rational NURBS surface $S(u, v)$ via Cox-de Boor basis."""
        if not self.is_valid():
            return Vec3d(0.0, 0.0, 0.0)
        var bu = bspline_basis_all(self.degree_u, u, self.knots_u, self.num_u)
        var bv = bspline_basis_all(self.degree_v, v, self.knots_v, self.num_v)
        var num = Vec3d(0.0, 0.0, 0.0)
        var den = 0.0
        for i in range(self.num_u):
            var nui = bu[i]
            if nui == 0.0:
                continue
            for j in range(self.num_v):
                var nvj = bv[j]
                if nvj == 0.0:
                    continue
                var idx = i * self.num_v + j
                var bw = nui * nvj * self.weights[idx]
                num = num + self.control_points[idx] * bw
                den += bw
        if den <= 1.0e-15:
            return self.control_points[0]
        return num * (1.0 / den)

    def normal(self, u: Float64, v: Float64) -> Vec3d:
        """Unit surface normal $\\partial S/\\partial u \\times \\partial S/\\partial v$."""
        if not self.is_valid():
            return Vec3d(0.0, 1.0, 0.0)
        var u0 = self.knots_u[self.degree_u]; var u1 = self.knots_u[self.num_u]
        var v0 = self.knots_v[self.degree_v]; var v1 = self.knots_v[self.num_v]
        var eu = max(1.0e-6, (u1 - u0) * 1.0e-4)
        var ev = max(1.0e-6, (v1 - v0) * 1.0e-4)
        var du = self.evaluate(min(u1, u + eu), v) - self.evaluate(max(u0, u - eu), v)
        var dv = self.evaluate(u, min(v1, v + ev)) - self.evaluate(u, max(v0, v - ev))
        return _norm_f64(du.cross(dv))

    def tessellate_to_mesh(self, segs_u: Int = 12, segs_v: Int = 12) -> NativeMesh:
        """Tessellates the NURBS surface into a smooth `NativeMesh` with analytic normals and UVs."""
        var mesh = NativeMesh()
        if not self.is_valid():
            return mesh^
        var su = max(2, segs_u)
        var sv = max(2, segs_v)
        var u0 = self.knots_u[self.degree_u]; var u1 = self.knots_u[self.num_u]
        var v0 = self.knots_v[self.degree_v]; var v1 = self.knots_v[self.num_v]
        for iu in range(su + 1):
            var tu = Float64(iu) / Float64(su)
            var u = u0 + (u1 - u0) * tu
            for iv in range(sv + 1):
                var tv = Float64(iv) / Float64(sv)
                var v = v0 + (v1 - v0) * tv
                var p = self.evaluate(u, v)
                var n = self.normal(u, v)
                mesh.positions.append(Float32(p.x)); mesh.positions.append(Float32(p.y)); mesh.positions.append(Float32(p.z))
                mesh.normals.append(Float32(n.x)); mesh.normals.append(Float32(n.y)); mesh.normals.append(Float32(n.z))
                mesh.texcoords.append(Float32(tu)); mesh.texcoords.append(Float32(tv))
        var stride = sv + 1
        for iu in range(su):
            for iv in range(sv):
                var a = iu * stride + iv
                var b = (iu + 1) * stride + iv
                var c = (iu + 1) * stride + (iv + 1)
                var d = iu * stride + (iv + 1)
                mesh.indices.append(a); mesh.indices.append(b); mesh.indices.append(c)
                mesh.indices.append(a); mesh.indices.append(c); mesh.indices.append(d)
        return mesh^


def _find_edge_adjacent_faces(solid: BRepSolid, v0: Int, v1: Int) -> Tuple[Bool, Int, Int]:
    """Finds the two face indices in `solid` sharing topological edge `(v0, v1)`."""
    var f_a = -1
    var f_b = -1
    for fi in range(len(solid.faces)):
        ref outer = solid.faces[fi].outer
        var m = len(outer)
        for ei in range(m):
            var a = outer[ei]
            var b = outer[(ei + 1) % m]
            if (a == v0 and b == v1) or (a == v1 and b == v0):
                if f_a < 0:
                    f_a = fi
                elif f_b < 0 and fi != f_a:
                    f_b = fi
                    return (True, f_a, f_b)
                break
    return (False, -1, -1)


def _build_oriented_prism_solid(
    origin: Vec3d,
    axis_e: Vec3d,
    basis_u: Vec3d,
    basis_v: Vec3d,
    prof_2d: List[Tuple[Float64, Float64]],
    e_min: Float64,
    e_max: Float64,
    name: String,
) -> BRepSolid:
    """Builds a watertight Float64 convex prism extruded along `axis_e` in `[e_min, e_max]`
    from a 2D CCW polygon in `(basis_u, basis_v)`."""
    var s = BRepSolid(name)
    var m = len(prof_2d)
    if m < 3:
        return s^
    # Ensure CCW orientation in (basis_u, basis_v)
    var area2 = 0.0
    for i in range(m):
        var p0 = prof_2d[i]
        var p1 = prof_2d[(i + 1) % m]
        area2 += p0[0] * p1[1] - p1[0] * p0[1]
    var pts = List[Tuple[Float64, Float64]](capacity=m)
    if area2 < 0.0:
        for i in range(m - 1, -1, -1):
            pts.append(prof_2d[i])
    else:
        for i in range(m):
            pts.append(prof_2d[i])

    var bot_ids = List[Int](capacity=m)
    var top_ids = List[Int](capacity=m)
    for i in range(m):
        var pb = origin + basis_u * pts[i][0] + basis_v * pts[i][1] + axis_e * e_min
        var pt = origin + basis_u * pts[i][0] + basis_v * pts[i][1] + axis_e * e_max
        bot_ids.append(s.add_vertex_f64(pb))
        top_ids.append(s.add_vertex_f64(pt))

    # Bottom cap (normal = -axis_e)
    var bot_face = BRepFace(len(s.faces), Vec3(Float32(-axis_e.x), Float32(-axis_e.y), Float32(-axis_e.z)), "cap_bot")
    for i in range(m - 1, -1, -1):
        bot_face.outer.append(bot_ids[i])
    s.faces.append(bot_face^)

    # Top cap (normal = +axis_e)
    var top_face = BRepFace(len(s.faces), Vec3(Float32(axis_e.x), Float32(axis_e.y), Float32(axis_e.z)), "cap_top")
    for i in range(m):
        top_face.outer.append(top_ids[i])
    s.faces.append(top_face^)

    # Side quads
    for i in range(m):
        var j = (i + 1) % m
        var p0 = s.vertex_f64(bot_ids[i])
        var p1 = s.vertex_f64(bot_ids[j])
        var p2 = s.vertex_f64(top_ids[j])
        var fn64 = _norm_f64((p1 - p0).cross(p2 - p0))
        var sf = BRepFace(len(s.faces), Vec3(Float32(fn64.x), Float32(fn64.y), Float32(fn64.z)), "side")
        sf.outer.append(bot_ids[i])
        sf.outer.append(bot_ids[j])
        sf.outer.append(top_ids[j])
        sf.outer.append(top_ids[i])
        s.faces.append(sf^)
    return s^


def brep_chamfer_edge(
    solid: BRepSolid,
    v0: Int,
    v1: Int,
    chamfer_dist: Float64,
    name: String = "",
) -> BRepSolid:
    """General topological edge chamfer operator working on ANY oriented convex edge `(v0, v1)`
    of a `BRepSolid` via exact Float64 BSP CSG bevel subtraction."""
    if v0 < 0 or v1 < 0 or v0 >= len(solid.vertices) or v1 >= len(solid.vertices) or v0 == v1:
        return solid.copy()
    var adj = _find_edge_adjacent_faces(solid, v0, v1)
    if not adj[0]:
        return solid.copy()
    var p0 = solid.vertex_f64(v0)
    var p1 = solid.vertex_f64(v1)
    var edge_vec = p1 - p0
    var edge_len = edge_vec.length()
    if edge_len <= 1.0e-7:
        return solid.copy()
    var axis_e = edge_vec * (1.0 / edge_len)
    var na = _norm_f64(Vec3d(Float64(solid.faces[adj[1]].normal.x), Float64(solid.faces[adj[1]].normal.y), Float64(solid.faces[adj[1]].normal.z)))
    var nb = _norm_f64(Vec3d(Float64(solid.faces[adj[2]].normal.x), Float64(solid.faces[adj[2]].normal.y), Float64(solid.faces[adj[2]].normal.z)))
    var bisector = _norm_f64(na + nb)
    if bisector.length() <= 1.0e-6:
        return solid.copy()
    # Orthogonal frame perpendicular to edge: basis_u = bisector (outward), basis_v = axis_e x bisector
    var basis_u = _norm_f64(bisector - axis_e * bisector.dot(axis_e))
    var basis_v = _norm_f64(axis_e.cross(basis_u))
    # Tangent inward directions on face A and face B (perpendicular to edge)
    var ta_in = _norm_f64(na.cross(axis_e))
    if ta_in.dot(basis_u) > 0.0:
        ta_in = ta_in * (-1.0)
    var tb_in = _norm_f64(nb.cross(axis_e))
    if tb_in.dot(basis_u) > 0.0:
        tb_in = tb_in * (-1.0)

    var d = max(1.0e-4, chamfer_dist)
    var qa = ta_in * d
    var qb = tb_in * d
    var far_out = basis_u * (d * 4.0)
    var prof = List[Tuple[Float64, Float64]](capacity=3)
    prof.append((qa.dot(basis_u), qa.dot(basis_v)))
    prof.append((qb.dot(basis_u), qb.dot(basis_v)))
    prof.append((far_out.dot(basis_u), far_out.dot(basis_v)))

    var pad = max(d * 2.0, edge_len * 0.25)
    var cutter = _build_oriented_prism_solid(p0, axis_e, basis_u, basis_v, prof, -pad, edge_len + pad, "ChamferCutter")
    var out_name = name if name.byte_length() > 0 else (solid.name + "_chamfer")
    var res = brep_subtract(solid, cutter, out_name)
    for fi in range(len(res.faces)):
        var fn64 = _norm_f64(Vec3d(Float64(res.faces[fi].normal.x), Float64(res.faces[fi].normal.y), Float64(res.faces[fi].normal.z)))
        if fn64.dot(basis_u) > 0.96:
            res.faces[fi].tag = "chamfer"
    return res^


def brep_fillet_edge(
    solid: BRepSolid,
    v0: Int,
    v1: Int,
    fillet_radius: Float64,
    arc_segs: Int = 5,
    name: String = "",
) -> BRepSolid:
    """General topological edge rolling-ball fillet operator on ANY oriented convex edge `(v0, v1)`
    of a `BRepSolid`, attaching exact `SURFACE_CYLINDER` analytic carriers to the resulting fillet strip."""
    if v0 < 0 or v1 < 0 or v0 >= len(solid.vertices) or v1 >= len(solid.vertices) or v0 == v1:
        return solid.copy()
    var adj = _find_edge_adjacent_faces(solid, v0, v1)
    if not adj[0]:
        return solid.copy()
    var p0 = solid.vertex_f64(v0)
    var p1 = solid.vertex_f64(v1)
    var edge_vec = p1 - p0
    var edge_len = edge_vec.length()
    if edge_len <= 1.0e-7:
        return solid.copy()
    var axis_e = edge_vec * (1.0 / edge_len)
    var na = _norm_f64(Vec3d(Float64(solid.faces[adj[1]].normal.x), Float64(solid.faces[adj[1]].normal.y), Float64(solid.faces[adj[1]].normal.z)))
    var nb = _norm_f64(Vec3d(Float64(solid.faces[adj[2]].normal.x), Float64(solid.faces[adj[2]].normal.y), Float64(solid.faces[adj[2]].normal.z)))
    var cos_ab = max(-0.999, min(0.999, na.dot(nb)))
    var half_angle = acos(cos_ab) * 0.5
    if half_angle <= 1.0e-3:
        return solid.copy()
    var bisector = _norm_f64(na + nb)
    var basis_u = _norm_f64(bisector - axis_e * bisector.dot(axis_e))
    var basis_v = _norm_f64(axis_e.cross(basis_u))

    var r = max(1.0e-4, fillet_radius)
    # Distance from edge to rolling-ball cylinder center along -basis_u: r / cos(half_angle)
    var cos_h = max(0.05, cos(half_angle))
    var center_dist = r / cos_h
    var cyl_origin = p0 - basis_u * center_dist

    # Build arc from na direction to nb direction around cyl_origin, subtracting convex wedge outside the arc
    var segs = max(2, arc_segs)
    var cur = solid.copy()
    var pad = max(r * 2.0, edge_len * 0.25)
    var ang_a = atan2(na.dot(basis_v), na.dot(basis_u))
    var ang_b = atan2(nb.dot(basis_v), nb.dot(basis_u))
    # Ensure shortest angular sweep between ang_a and ang_b
    var pi64 = 3.141592653589793
    var delta = ang_b - ang_a
    if delta > pi64:
        delta -= 2.0 * pi64
    elif delta < -pi64:
        delta += 2.0 * pi64

    # Subtract one tangent half-space slab per arc facet (convex intersection of rolling-ball envelope)
    var far_d = r * 4.0
    var side_w = r * 4.0
    var cutter_normals = List[Vec3d](capacity=segs)
    for si in range(segs):
        var t = (Float64(si) + 0.5) / Float64(segs)
        var ang = ang_a + delta * t
        var n_dir = _norm_f64(basis_u * cos(ang) + basis_v * sin(ang))
        var t_dir = basis_u * (-sin(ang)) + basis_v * cos(ang)
        cutter_normals.append(n_dir)
        # Tangent plane at cyl_origin + n_dir * r, cutting everything outside (n_dir side)
        var pt_on = cyl_origin + n_dir * r - p0
        var c0 = pt_on - t_dir * side_w
        var c1 = pt_on + t_dir * side_w
        var c2 = c1 + n_dir * far_d
        var c3 = c0 + n_dir * far_d
        var prof = List[Tuple[Float64, Float64]](capacity=4)
        prof.append((c0.dot(basis_u), c0.dot(basis_v)))
        prof.append((c1.dot(basis_u), c1.dot(basis_v)))
        prof.append((c2.dot(basis_u), c2.dot(basis_v)))
        prof.append((c3.dot(basis_u), c3.dot(basis_v)))
        var cutter = _build_oriented_prism_solid(p0, axis_e, basis_u, basis_v, prof, -pad, edge_len + pad, "FilletCut")
        cur = brep_subtract(cur, cutter, name if name.byte_length() > 0 else (solid.name + "_fillet"))

    # Tag ONLY newly cutter-created fillet facets with exact rolling-ball `SURFACE_CYLINDER`:
    #   1) face normal is orthogonal to `axis_e`
    #   2) face normal matches one of the cutter tangent normals (never surviving planar side walls `na`/`nb`!)
    #   3) ALL outer vertices lie within cylinder radius tolerance around `cyl_origin + t * axis_e`
    for fi in range(len(cur.faces)):
        var n_outer = len(cur.faces[fi].outer)
        if n_outer < 3:
            continue
        var fn64 = _norm_f64(Vec3d(Float64(cur.faces[fi].normal.x), Float64(cur.faces[fi].normal.y), Float64(cur.faces[fi].normal.z)))
        if abs(fn64.dot(axis_e)) >= 0.05 or fn64.dot(basis_u) <= 0.05:
            continue
        if fn64.dot(na) >= 0.999 or fn64.dot(nb) >= 0.999:
            continue
        var matches_cutter = False
        for ci in range(len(cutter_normals)):
            if fn64.dot(cutter_normals[ci]) >= 0.995:
                matches_cutter = True
                break
        if not matches_cutter:
            continue
        var all_on_cyl = True
        for oi in range(n_outer):
            var fp = cur.vertex_f64(cur.faces[fi].outer[oi])
            var rel = fp - cyl_origin
            var rad_dist = (rel - axis_e * rel.dot(axis_e)).length()
            if abs(rad_dist - r) > r * 0.25:
                all_on_cyl = False
                break
        if all_on_cyl:
            cur.faces[fi].surface = AnalyticSurface(SURFACE_CYLINDER, cyl_origin, axis_e, r, 0.0)
            cur.faces[fi].tag = "fillet_cylinder"
    cur.bind_face_edge_curves()
    return cur^
