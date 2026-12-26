"""Pure-Mojo 1.2 SDF CSG Sculpting & Sharp-Feature QEF Manifold Dual Contouring Forge (`flint.procedural.sdf`).

Implements:
  1. Composable, deterministic flat-array `SdfGraph` / `SdfNode` CSG expression tree with:
     - Analytic primitives: sphere, box, rounded box, capsule, cylinder, torus, cone, plane
     - CSG ops: union, subtract, intersect, polynomial smooth_union / smooth_subtract / smooth_intersect
     - Domain modifiers: translate, rotate, scale, mirror, repeat, twist, bend, shell/onion, fbm_displace
     - 6-tap central-difference analytic normals
  2. Sharp-feature-preserving QEF Manifold Dual Contouring mesher (`contour_sdf`) with:
     - Coarse-brick Lipschitz empty-space pruning
     - Self-contained FlexiCubes/Manifold Dual Contouring cube edge-group & ambiguity tables
       (zero `flint.ml` runtime coupling!)
     - Bisection-refined zero crossings + 3x3 symmetric Jacobi SVD-regularized QEF vertex placement
     - Shorter-diagonal quad triangulation emitting watertight indexed manifold `NativeMesh`
  3. Deterministic QEM LOD decimation (`decimate_sdf_mesh`) and bounding-hull helpers
     (`compute_sdf_bounding_hull`, `decompose_sdf_convex_hulls`).

Cube edge-group & ambiguity lookup tables adapted from NVIDIA FlexiCubes (Apache-2.0,
see `licenses/hi3d/FlexiCubes-LICENSE.txt`).
"""
from std.collections import Dict, List
from std.math import abs, floor, isfinite, max, min, round, sqrt
from flint.assets.meshlet import simplify_mesh_qem
from flint.assets.model import NativeMesh
from flint.core.detmath import det_cos, det_sin
from flint.core.detsort import stable_order
from flint.core.math import Quat, Vec2, Vec3
from flint.physics.shapes_v5 import CompoundShape, decompose_vhacd_lite
from flint.procedural.noise import fbm3d
from flint.procedural.sdf_sculpt import (
    sculpt_chipped_coating,
    sculpt_gyroid_infill,
    sculpt_hammered,
    sculpt_knurl,
    sculpt_mudcrack,
    sculpt_panels,
    sculpt_scallop_gouge,
    sculpt_strata,
    sculpt_terrace,
    sculpt_weave,
)
from flint.procedural.wind_deform import (
    wind_frame,
    wind_march_scale,
    wind_rest_point,
)


# ============================================================================
# 1. Node Kinds & SDF Graph IR
# ============================================================================

# Analytic primitives
comptime SDF_SPHERE: Int = 0
comptime SDF_BOX: Int = 1
comptime SDF_ROUND_BOX: Int = 2
comptime SDF_CAPSULE: Int = 3
comptime SDF_CYLINDER: Int = 4
comptime SDF_TORUS: Int = 5
comptime SDF_CONE: Int = 6
comptime SDF_PLANE: Int = 7

# CSG boolean & smooth blend operations
comptime SDF_UNION: Int = 10
comptime SDF_SUBTRACT: Int = 11
comptime SDF_INTERSECT: Int = 12
comptime SDF_SMOOTH_UNION: Int = 13
comptime SDF_SMOOTH_SUBTRACT: Int = 14
comptime SDF_SMOOTH_INTERSECT: Int = 15

# Domain & distance modifiers
comptime SDF_TRANSLATE: Int = 20
comptime SDF_ROTATE: Int = 21
comptime SDF_SCALE: Int = 22
comptime SDF_MIRROR: Int = 23
comptime SDF_REPEAT: Int = 24
comptime SDF_TWIST: Int = 25
comptime SDF_BEND: Int = 26
comptime SDF_SHELL: Int = 27
comptime SDF_FBM_DISPLACE: Int = 28

# Analytic sculpt, coating & exact-inverse wind modifiers (adapted from gokayfem/glsl-studies MIT)
comptime SDF_SCULPT_TERRACE: Int = 30
comptime SDF_SCULPT_HAMMERED: Int = 31
comptime SDF_SCULPT_KNURL: Int = 32
comptime SDF_SCULPT_PANELS: Int = 33
comptime SDF_SCULPT_GYROID: Int = 34
comptime SDF_SCULPT_WEAVE: Int = 35
comptime SDF_SCULPT_STRATA: Int = 36
comptime SDF_SCULPT_MUDCRACK: Int = 37
comptime SDF_SCULPT_SCALLOP: Int = 38
comptime SDF_SCULPT_COAT_CHIP: Int = 39
comptime SDF_WIND_DEFORM: Int = 40

comptime _SDF_MAX_DEPTH: Int = 64
comptime _DC_STRIDE: Int = 513


@fieldwise_init
struct SdfSample(Copyable, ImplicitlyCopyable, Movable):
    """Evaluated signed distance plus blended material ID and linear RGB color."""
    var dist: Float32
    var material_id: Int
    var color: Vec3


@fieldwise_init
struct SdfNode(Copyable, Movable):
    """Flat, cache-friendly SDF expression node stored inside `SdfGraph.nodes`."""
    var kind: Int
    var child_a: Int
    var child_b: Int
    var p0: Vec3
    var p1: Vec3
    var rot_inv: Quat
    var s0: Float32
    var s1: Float32
    var s2: Float32
    var i0: Int
    var i1: Int
    var material_id: Int
    var color: Vec3

    @staticmethod
    def make(kind: Int) -> Self:
        return Self(
            kind=kind,
            child_a=-1,
            child_b=-1,
            p0=Vec3(0.0, 0.0, 0.0),
            p1=Vec3(0.0, 0.0, 0.0),
            rot_inv=Quat.identity(),
            s0=Float32(0.0),
            s1=Float32(0.0),
            s2=Float32(0.0),
            i0=0,
            i1=0,
            material_id=0,
            color=Vec3(0.8, 0.8, 0.8),
        )


@always_inline
def _clamp_f32(v: Float32, lo: Float32, hi: Float32) -> Float32:
    return max(lo, min(hi, v))


@always_inline
def _safe_f32(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _safe_v3(v: Vec3, fallback: Vec3 = Vec3(0.0, 0.0, 0.0)) -> Vec3:
    return Vec3(
        v.x if isfinite(v.x) else fallback.x,
        v.y if isfinite(v.y) else fallback.y,
        v.z if isfinite(v.z) else fallback.z,
    )


@always_inline
def _safe_unit_v3(v: Vec3, fallback: Vec3 = Vec3(0.0, 1.0, 0.0)) -> Vec3:
    if not (isfinite(v.x) and isfinite(v.y) and isfinite(v.z)):
        return fallback
    var l2 = v.length_squared()
    if not isfinite(l2) or l2 < Float32(1e-16):
        return fallback
    var inv = Float32(1.0) / sqrt(l2)
    var out = v * inv
    if isfinite(out.x) and isfinite(out.y) and isfinite(out.z):
        return out
    return fallback


@always_inline
def _smin_poly(a: Float32, b: Float32, k: Float32) -> Tuple[Float32, Float32]:
    """Polynomial smooth minimum returning `(dist, blend_t)` where `blend_t=0` favors `a`, `1` favors `b`."""
    if k <= Float32(1e-6):
        return (a, Float32(0.0)) if a <= b else (b, Float32(1.0))
    var h = _clamp_f32(Float32(0.5) + Float32(0.5) * (b - a) / k, Float32(0.0), Float32(1.0))
    var d = b * (Float32(1.0) - h) + a * h - k * h * (Float32(1.0) - h)
    # h = 1 means a < b (favor a -> t=0); h = 0 means b < a (favor b -> t=1)
    return (d, Float32(1.0) - h)


@always_inline
def _sd_sphere(p: Vec3, radius: Float32) -> Float32:
    return p.length() - radius


@always_inline
def _sd_box(p: Vec3, half: Vec3) -> Float32:
    var qx = abs(p.x) - half.x
    var qy = abs(p.y) - half.y
    var qz = abs(p.z) - half.z
    var ox = max(qx, Float32(0.0))
    var oy = max(qy, Float32(0.0))
    var oz = max(qz, Float32(0.0))
    var outside = sqrt(ox * ox + oy * oy + oz * oz)
    var inside = min(max(qx, max(qy, qz)), Float32(0.0))
    return outside + inside


@always_inline
def _sd_round_box(p: Vec3, half: Vec3, radius: Float32) -> Float32:
    var r = max(Float32(0.0), min(radius, min(half.x, min(half.y, half.z))))
    var inner = Vec3(half.x - r, half.y - r, half.z - r)
    return _sd_box(p, inner) - r


@always_inline
def _sd_capsule(p: Vec3, a: Vec3, b: Vec3, radius: Float32) -> Float32:
    var pa = p - a
    var ba = b - a
    var denom = ba.dot(ba)
    var h = Float32(0.0)
    if denom > Float32(1e-12):
        h = _clamp_f32(pa.dot(ba) / denom, Float32(0.0), Float32(1.0))
    return (pa - ba * h).length() - radius


@always_inline
def _sd_cylinder(p: Vec3, radius: Float32, half_height: Float32) -> Float32:
    var dx = sqrt(p.x * p.x + p.z * p.z) - radius
    var dy = abs(p.y) - half_height
    var ox = max(dx, Float32(0.0))
    var oy = max(dy, Float32(0.0))
    return min(max(dx, dy), Float32(0.0)) + sqrt(ox * ox + oy * oy)


@always_inline
def _sd_torus(p: Vec3, major_r: Float32, minor_r: Float32) -> Float32:
    var qx = sqrt(p.x * p.x + p.z * p.z) - major_r
    var qy = p.y
    return sqrt(qx * qx + qy * qy) - minor_r


@always_inline
def _sd_cone(p: Vec3, radius: Float32, height: Float32) -> Float32:
    """Exact capped cone centered at origin: base at `y = -height/2`, apex at `y = +height/2`."""
    var r = max(Float32(1e-5), radius)
    var h = max(Float32(1e-5), height)
    var qx = r
    var qy = -h
    var wx = sqrt(p.x * p.x + p.z * p.z)
    var wy = p.y - h * Float32(0.5)
    var q_len2 = qx * qx + qy * qy
    var proj = _clamp_f32((wx * qx + wy * qy) / q_len2, Float32(0.0), Float32(1.0))
    var ax = wx - qx * proj
    var ay = wy - qy * proj
    var bx = wx - qx * _clamp_f32(wx / qx, Float32(0.0), Float32(1.0))
    var by = wy - qy
    var d2 = min(ax * ax + ay * ay, bx * bx + by * by)
    # qy < 0 => sign factor k = -1
    var s = max(-(wx * qy - wy * qx), -(wy - qy))
    var dist = sqrt(max(Float32(0.0), d2))
    return dist if s >= Float32(0.0) else -dist


@always_inline
def _sd_plane(p: Vec3, normal: Vec3, offset: Float32) -> Float32:
    return p.dot(normal) + offset


struct SdfGraph(Copyable, Movable):
    """Composable deterministic SDF CSG expression graph."""
    var nodes: List[SdfNode]
    var root: Int

    def __init__(out self):
        self.nodes = List[SdfNode]()
        self.root = -1

    def node_count(self) -> Int:
        return len(self.nodes)

    def set_root(mut self, node_id: Int):
        if node_id >= 0 and node_id < len(self.nodes):
            self.root = node_id

    def set_node_material(mut self, node_id: Int, material_id: Int, color: Vec3):
        if node_id >= 0 and node_id < len(self.nodes):
            self.nodes[node_id].material_id = material_id
            self.nodes[node_id].color = _safe_v3(color, Vec3(0.8, 0.8, 0.8))

    def _push(mut self, var node: SdfNode) -> Int:
        var idx = len(self.nodes)
        self.nodes.append(node^)
        self.root = idx
        return idx

    # ---- Primitives ----

    def sphere(
        mut self,
        radius: Float32 = 1.0,
        center: Vec3 = Vec3(0.0, 0.0, 0.0),
        material_id: Int = 0,
        color: Vec3 = Vec3(0.8, 0.8, 0.8),
    ) -> Int:
        var n = SdfNode.make(SDF_SPHERE)
        n.p0 = _safe_v3(center)
        n.s0 = max(Float32(1e-5), _safe_f32(radius, Float32(1.0)))
        n.material_id = material_id
        n.color = _safe_v3(color, Vec3(0.8, 0.8, 0.8))
        return self._push(n^)

    def box(
        mut self,
        half_extents: Vec3 = Vec3(0.5, 0.5, 0.5),
        center: Vec3 = Vec3(0.0, 0.0, 0.0),
        material_id: Int = 0,
        color: Vec3 = Vec3(0.8, 0.8, 0.8),
    ) -> Int:
        var n = SdfNode.make(SDF_BOX)
        n.p0 = _safe_v3(center)
        var he = _safe_v3(half_extents, Vec3(0.5, 0.5, 0.5))
        n.p1 = Vec3(max(Float32(1e-5), abs(he.x)), max(Float32(1e-5), abs(he.y)), max(Float32(1e-5), abs(he.z)))
        n.material_id = material_id
        n.color = _safe_v3(color, Vec3(0.8, 0.8, 0.8))
        return self._push(n^)

    def round_box(
        mut self,
        half_extents: Vec3 = Vec3(0.5, 0.5, 0.5),
        radius: Float32 = 0.08,
        center: Vec3 = Vec3(0.0, 0.0, 0.0),
        material_id: Int = 0,
        color: Vec3 = Vec3(0.8, 0.8, 0.8),
    ) -> Int:
        var n = SdfNode.make(SDF_ROUND_BOX)
        n.p0 = _safe_v3(center)
        var he = _safe_v3(half_extents, Vec3(0.5, 0.5, 0.5))
        n.p1 = Vec3(max(Float32(1e-5), abs(he.x)), max(Float32(1e-5), abs(he.y)), max(Float32(1e-5), abs(he.z)))
        n.s0 = max(Float32(0.0), _safe_f32(radius, Float32(0.0)))
        n.material_id = material_id
        n.color = _safe_v3(color, Vec3(0.8, 0.8, 0.8))
        return self._push(n^)

    def capsule(
        mut self,
        a: Vec3,
        b: Vec3,
        radius: Float32 = 0.25,
        material_id: Int = 0,
        color: Vec3 = Vec3(0.8, 0.8, 0.8),
    ) -> Int:
        var n = SdfNode.make(SDF_CAPSULE)
        n.p0 = _safe_v3(a)
        n.p1 = _safe_v3(b)
        n.s0 = max(Float32(1e-5), _safe_f32(radius, Float32(0.25)))
        n.material_id = material_id
        n.color = _safe_v3(color, Vec3(0.8, 0.8, 0.8))
        return self._push(n^)

    def cylinder(
        mut self,
        radius: Float32 = 0.5,
        half_height: Float32 = 0.5,
        center: Vec3 = Vec3(0.0, 0.0, 0.0),
        material_id: Int = 0,
        color: Vec3 = Vec3(0.8, 0.8, 0.8),
    ) -> Int:
        var n = SdfNode.make(SDF_CYLINDER)
        n.p0 = _safe_v3(center)
        n.s0 = max(Float32(1e-5), _safe_f32(radius, Float32(0.5)))
        n.s1 = max(Float32(1e-5), _safe_f32(half_height, Float32(0.5)))
        n.material_id = material_id
        n.color = _safe_v3(color, Vec3(0.8, 0.8, 0.8))
        return self._push(n^)

    def torus(
        mut self,
        major_radius: Float32 = 0.65,
        minor_radius: Float32 = 0.2,
        center: Vec3 = Vec3(0.0, 0.0, 0.0),
        material_id: Int = 0,
        color: Vec3 = Vec3(0.8, 0.8, 0.8),
    ) -> Int:
        var n = SdfNode.make(SDF_TORUS)
        n.p0 = _safe_v3(center)
        n.s0 = max(Float32(1e-5), _safe_f32(major_radius, Float32(0.65)))
        n.s1 = max(Float32(1e-5), _safe_f32(minor_radius, Float32(0.2)))
        n.material_id = material_id
        n.color = _safe_v3(color, Vec3(0.8, 0.8, 0.8))
        return self._push(n^)

    def cone(
        mut self,
        radius: Float32 = 0.5,
        height: Float32 = 1.0,
        center: Vec3 = Vec3(0.0, 0.0, 0.0),
        material_id: Int = 0,
        color: Vec3 = Vec3(0.8, 0.8, 0.8),
    ) -> Int:
        var n = SdfNode.make(SDF_CONE)
        n.p0 = _safe_v3(center)
        n.s0 = max(Float32(1e-5), _safe_f32(radius, Float32(0.5)))
        n.s1 = max(Float32(1e-5), _safe_f32(height, Float32(1.0)))
        n.material_id = material_id
        n.color = _safe_v3(color, Vec3(0.8, 0.8, 0.8))
        return self._push(n^)

    def plane(
        mut self,
        normal: Vec3 = Vec3(0.0, 1.0, 0.0),
        offset: Float32 = 0.0,
        material_id: Int = 0,
        color: Vec3 = Vec3(0.8, 0.8, 0.8),
    ) -> Int:
        var n = SdfNode.make(SDF_PLANE)
        n.p0 = _safe_unit_v3(normal, Vec3(0.0, 1.0, 0.0))
        n.s0 = _safe_f32(offset, Float32(0.0))
        n.material_id = material_id
        n.color = _safe_v3(color, Vec3(0.8, 0.8, 0.8))
        return self._push(n^)

    # ---- CSG Operations ----

    def `union`(mut self, a: Int, b: Int) -> Int:
        var n = SdfNode.make(SDF_UNION)
        n.child_a = a
        n.child_b = b
        return self._push(n^)

    def subtract(mut self, a: Int, b: Int) -> Int:
        """Boolean subtraction `A - B` (`max(a, -b)`)."""
        var n = SdfNode.make(SDF_SUBTRACT)
        n.child_a = a
        n.child_b = b
        return self._push(n^)

    def intersect(mut self, a: Int, b: Int) -> Int:
        var n = SdfNode.make(SDF_INTERSECT)
        n.child_a = a
        n.child_b = b
        return self._push(n^)

    def smooth_union(mut self, a: Int, b: Int, smoothness: Float32 = 0.15) -> Int:
        var n = SdfNode.make(SDF_SMOOTH_UNION)
        n.child_a = a
        n.child_b = b
        n.s0 = max(Float32(0.0), _safe_f32(smoothness, Float32(0.15)))
        return self._push(n^)

    def smooth_subtract(mut self, a: Int, b: Int, smoothness: Float32 = 0.15) -> Int:
        """Smooth boolean subtraction `A - B`."""
        var n = SdfNode.make(SDF_SMOOTH_SUBTRACT)
        n.child_a = a
        n.child_b = b
        n.s0 = max(Float32(0.0), _safe_f32(smoothness, Float32(0.15)))
        return self._push(n^)

    def smooth_intersect(mut self, a: Int, b: Int, smoothness: Float32 = 0.15) -> Int:
        var n = SdfNode.make(SDF_SMOOTH_INTERSECT)
        n.child_a = a
        n.child_b = b
        n.s0 = max(Float32(0.0), _safe_f32(smoothness, Float32(0.15)))
        return self._push(n^)

    # ---- Domain & Distance Modifiers ----

    def translate(mut self, child: Int, offset: Vec3) -> Int:
        var n = SdfNode.make(SDF_TRANSLATE)
        n.child_a = child
        n.p0 = _safe_v3(offset)
        return self._push(n^)

    def rotate(mut self, child: Int, rotation: Quat) -> Int:
        var n = SdfNode.make(SDF_ROTATE)
        n.child_a = child
        n.rot_inv = rotation.normalized().inverse()
        return self._push(n^)

    def scale(mut self, child: Int, factor: Float32) -> Int:
        var n = SdfNode.make(SDF_SCALE)
        n.child_a = child
        n.s0 = max(Float32(1e-4), _safe_f32(factor, Float32(1.0)))
        return self._push(n^)

    def mirror(
        mut self,
        child: Int,
        mirror_x: Bool = True,
        mirror_y: Bool = False,
        mirror_z: Bool = False,
        offset: Vec3 = Vec3(0.0, 0.0, 0.0),
    ) -> Int:
        var n = SdfNode.make(SDF_MIRROR)
        n.child_a = child
        var mask = 0
        if mirror_x:
            mask |= 1
        if mirror_y:
            mask |= 2
        if mirror_z:
            mask |= 4
        n.i0 = mask
        n.p0 = _safe_v3(offset)
        return self._push(n^)

    def repeat(
        mut self,
        child: Int,
        period: Vec3,
        limit: Vec3 = Vec3(-1.0, -1.0, -1.0),
    ) -> Int:
        """Domain repetition with cell spacing `period`. Non-positive `period` axis disables repeat on that axis;
        non-negative `limit` clamps cell index to `[-limit, +limit]` for finite repetition."""
        var n = SdfNode.make(SDF_REPEAT)
        n.child_a = child
        n.p0 = _safe_v3(period)
        n.p1 = _safe_v3(limit, Vec3(-1.0, -1.0, -1.0))
        return self._push(n^)

    def twist(mut self, child: Int, rate_rad_per_m: Float32) -> Int:
        """Twists space around Y axis by `rate_rad_per_m * p.y`."""
        var n = SdfNode.make(SDF_TWIST)
        n.child_a = child
        n.s0 = _safe_f32(rate_rad_per_m, Float32(0.0))
        return self._push(n^)

    def bend(mut self, child: Int, rate_rad_per_m: Float32) -> Int:
        """Bends space in the XY plane by `rate_rad_per_m * p.x`."""
        var n = SdfNode.make(SDF_BEND)
        n.child_a = child
        n.s0 = _safe_f32(rate_rad_per_m, Float32(0.0))
        return self._push(n^)

    def shell(mut self, child: Int, thickness: Float32 = 0.05) -> Int:
        """Onion/shell modifier turning solid into hollow wall (`abs(d) - thickness`)."""
        var n = SdfNode.make(SDF_SHELL)
        n.child_a = child
        n.s0 = max(Float32(1e-5), _safe_f32(thickness, Float32(0.05)))
        return self._push(n^)

    def onion(mut self, child: Int, thickness: Float32 = 0.05) -> Int:
        """Alias for `shell`."""
        return self.shell(child, thickness)

    def fbm_displace(
        mut self,
        child: Int,
        amplitude: Float32 = 0.1,
        frequency: Float32 = 2.0,
        octaves: Int = 4,
        seed: Int = 1337,
    ) -> Int:
        """Displaces surface using deterministic 3D FBM noise (`flint.procedural.noise.fbm3d`)."""
        var n = SdfNode.make(SDF_FBM_DISPLACE)
        n.child_a = child
        n.s0 = _safe_f32(amplitude, Float32(0.1))
        n.s1 = max(Float32(1e-4), _safe_f32(frequency, Float32(2.0)))
        n.i0 = max(1, min(8, octaves))
        n.i1 = seed
        return self._push(n^)

    def terrace(
        mut self, child: Int, step_h: Float32 = 0.20, depth: Float32 = 0.04, bevel: Float32 = 0.25
    ) -> Int:
        """Applies stepped horizontal terracing relief."""
        var n = SdfNode.make(SDF_SCULPT_TERRACE)
        n.child_a = child
        n.s0 = max(Float32(1e-4), _safe_f32(step_h, Float32(0.20)))
        n.s1 = _safe_f32(depth, Float32(0.04))
        n.s2 = _safe_f32(bevel, Float32(0.25))
        return self._push(n^)

    def hammered(
        mut self, child: Int, cell_size: Float32 = 0.18, depth: Float32 = 0.025, seed: Int = 17
    ) -> Int:
        """Applies hammered-metal concave 3D Voronoi dimples."""
        var n = SdfNode.make(SDF_SCULPT_HAMMERED)
        n.child_a = child
        n.s0 = max(Float32(1e-3), _safe_f32(cell_size, Float32(0.18)))
        n.s1 = _safe_f32(depth, Float32(0.025))
        n.i0 = seed
        return self._push(n^)

    def knurl(mut self, child: Int, pitch: Float32 = 0.12, depth: Float32 = 0.015) -> Int:
        """Applies diamond grip knurling relief."""
        var n = SdfNode.make(SDF_SCULPT_KNURL)
        n.child_a = child
        n.s0 = max(Float32(1e-3), _safe_f32(pitch, Float32(0.12)))
        n.s1 = _safe_f32(depth, Float32(0.015))
        return self._push(n^)

    def panels(
        mut self,
        child: Int,
        panel_size: Float32 = 0.45,
        seam_width: Float32 = 0.025,
        seam_depth: Float32 = 0.02,
    ) -> Int:
        """Applies beveled hull/armor panel grid grooves."""
        var n = SdfNode.make(SDF_SCULPT_PANELS)
        n.child_a = child
        n.s0 = max(Float32(1e-3), _safe_f32(panel_size, Float32(0.45)))
        n.s1 = max(Float32(1e-3), _safe_f32(seam_width, Float32(0.025)))
        n.s2 = _safe_f32(seam_depth, Float32(0.02))
        return self._push(n^)

    def gyroid_infill(mut self, child: Int, scale: Float32 = 8.0, thickness: Float32 = 0.04) -> Int:
        """Intersects `child` with a Schwarz/Schoen minimal-surface gyroid lattice."""
        var n = SdfNode.make(SDF_SCULPT_GYROID)
        n.child_a = child
        n.s0 = max(Float32(0.1), _safe_f32(scale, Float32(8.0)))
        n.s1 = max(Float32(1e-4), _safe_f32(thickness, Float32(0.04)))
        return self._push(n^)

    def weave(mut self, child: Int, pitch: Float32 = 0.10, depth: Float32 = 0.014) -> Int:
        """Applies interlaced warp/weft basket-weave relief."""
        var n = SdfNode.make(SDF_SCULPT_WEAVE)
        n.child_a = child
        n.s0 = max(Float32(1e-3), _safe_f32(pitch, Float32(0.10)))
        n.s1 = _safe_f32(depth, Float32(0.014))
        return self._push(n^)

    def strata(mut self, child: Int, layer_h: Float32 = 0.14, depth: Float32 = 0.03) -> Int:
        """Applies sedimentary rock strata ledges."""
        var n = SdfNode.make(SDF_SCULPT_STRATA)
        n.child_a = child
        n.s0 = max(Float32(1e-3), _safe_f32(layer_h, Float32(0.14)))
        n.s1 = _safe_f32(depth, Float32(0.03))
        return self._push(n^)

    def mudcrack(
        mut self,
        child: Int,
        cell_size: Float32 = 0.25,
        depth: Float32 = 0.03,
        crack_width: Float32 = 0.12,
        seed: Int = 31,
    ) -> Int:
        """Carves Voronoi cell-boundary mudcracks into `child`."""
        var n = SdfNode.make(SDF_SCULPT_MUDCRACK)
        n.child_a = child
        n.s0 = max(Float32(1e-3), _safe_f32(cell_size, Float32(0.25)))
        n.s1 = _safe_f32(depth, Float32(0.03))
        n.s2 = max(Float32(0.02), _safe_f32(crack_width, Float32(0.12)))
        n.i0 = seed
        return self._push(n^)

    def scallop_gouge(mut self, child: Int, spacing: Float32 = 0.22, depth: Float32 = 0.025) -> Int:
        """Carves offset rows of wooden flute / chisel scallop gouges."""
        var n = SdfNode.make(SDF_SCULPT_SCALLOP)
        n.child_a = child
        n.s0 = max(Float32(1e-3), _safe_f32(spacing, Float32(0.22)))
        n.s1 = _safe_f32(depth, Float32(0.025))
        return self._push(n^)

    def coat_chip(
        mut self,
        outer_child: Int,
        chip_child: Int,
        thickness: Float32 = 0.03,
        bevel: Float32 = 0.015,
        substrate_material_id: Int = 1,
        substrate_color: Vec3 = Vec3(0.42, 0.38, 0.34),
    ) -> Int:
        """Multi-layer enamel coating where `chip_child < 0` exposes substrate at exact `thickness`."""
        var n = SdfNode.make(SDF_SCULPT_COAT_CHIP)
        n.child_a = outer_child
        n.child_b = chip_child
        n.s0 = max(Float32(0.0), _safe_f32(thickness, Float32(0.03)))
        n.s1 = max(Float32(0.0), _safe_f32(bevel, Float32(0.015)))
        n.material_id = substrate_material_id
        n.color = _safe_v3(substrate_color, Vec3(0.42, 0.38, 0.34))
        return self._push(n^)

    def wind_deform(
        mut self,
        child: Int,
        anchor: Vec3 = Vec3(0.0, 0.0, 0.0),
        axis: Vec3 = Vec3(0.0, 1.0, 0.0),
        span: Float32 = 1.0,
        tip_bend: Float32 = 0.25,
        tip_twist_rad: Float32 = 0.35,
    ) -> Int:
        """Exact-inverse Lipschitz-scaled wind bend+twist deformation around `anchor` along `axis`."""
        var n = SdfNode.make(SDF_WIND_DEFORM)
        n.child_a = child
        n.p0 = _safe_v3(anchor)
        n.p1 = _safe_unit_v3(axis, Vec3(0.0, 1.0, 0.0))
        n.s0 = max(Float32(1e-4), _safe_f32(span, Float32(1.0)))
        n.s1 = _safe_f32(tip_bend, Float32(0.25))
        n.s2 = _safe_f32(tip_twist_rad, Float32(0.35))
        return self._push(n^)

    # ---- Evaluation & Analytic Normals ----

    def _eval_node_dist(self, node_id: Int, p: Vec3, depth: Int) -> Float32:
        if node_id < 0 or node_id >= len(self.nodes) or depth >= _SDF_MAX_DEPTH:
            return Float32(1e6)
        ref n = self.nodes[node_id]
        var k = n.kind

        if k == SDF_SPHERE:
            return _sd_sphere(p - n.p0, n.s0)
        elif k == SDF_BOX:
            return _sd_box(p - n.p0, n.p1)
        elif k == SDF_ROUND_BOX:
            return _sd_round_box(p - n.p0, n.p1, n.s0)
        elif k == SDF_CAPSULE:
            return _sd_capsule(p, n.p0, n.p1, n.s0)
        elif k == SDF_CYLINDER:
            return _sd_cylinder(p - n.p0, n.s0, n.s1)
        elif k == SDF_TORUS:
            return _sd_torus(p - n.p0, n.s0, n.s1)
        elif k == SDF_CONE:
            return _sd_cone(p - n.p0, n.s0, n.s1)
        elif k == SDF_PLANE:
            return _sd_plane(p, n.p0, n.s0)
        elif k == SDF_UNION:
            var da = self._eval_node_dist(n.child_a, p, depth + 1)
            var db = self._eval_node_dist(n.child_b, p, depth + 1)
            return min(da, db)
        elif k == SDF_SUBTRACT:
            var da = self._eval_node_dist(n.child_a, p, depth + 1)
            var db = self._eval_node_dist(n.child_b, p, depth + 1)
            return max(da, -db)
        elif k == SDF_INTERSECT:
            var da = self._eval_node_dist(n.child_a, p, depth + 1)
            var db = self._eval_node_dist(n.child_b, p, depth + 1)
            return max(da, db)
        elif k == SDF_SMOOTH_UNION:
            var da = self._eval_node_dist(n.child_a, p, depth + 1)
            var db = self._eval_node_dist(n.child_b, p, depth + 1)
            return _smin_poly(da, db, n.s0)[0]
        elif k == SDF_SMOOTH_SUBTRACT:
            var da = self._eval_node_dist(n.child_a, p, depth + 1)
            var db = self._eval_node_dist(n.child_b, p, depth + 1)
            return -_smin_poly(-da, db, n.s0)[0]
        elif k == SDF_SMOOTH_INTERSECT:
            var da = self._eval_node_dist(n.child_a, p, depth + 1)
            var db = self._eval_node_dist(n.child_b, p, depth + 1)
            return -_smin_poly(-da, -db, n.s0)[0]
        elif k == SDF_TRANSLATE:
            return self._eval_node_dist(n.child_a, p - n.p0, depth + 1)
        elif k == SDF_ROTATE:
            return self._eval_node_dist(n.child_a, n.rot_inv.rotate(p), depth + 1)
        elif k == SDF_SCALE:
            var inv_s = Float32(1.0) / n.s0
            return self._eval_node_dist(n.child_a, p * inv_s, depth + 1) * n.s0
        elif k == SDF_MIRROR:
            var qx = abs(p.x) - n.p0.x if (n.i0 & 1) != 0 else p.x
            var qy = abs(p.y) - n.p0.y if (n.i0 & 2) != 0 else p.y
            var qz = abs(p.z) - n.p0.z if (n.i0 & 4) != 0 else p.z
            return self._eval_node_dist(n.child_a, Vec3(qx, qy, qz), depth + 1)
        elif k == SDF_REPEAT:
            var qx = p.x
            var qy = p.y
            var qz = p.z
            if n.p0.x > Float32(1e-5):
                var cx = round(qx / n.p0.x)
                if n.p1.x >= Float32(0.0):
                    cx = _clamp_f32(cx, -n.p1.x, n.p1.x)
                qx = qx - n.p0.x * cx
            if n.p0.y > Float32(1e-5):
                var cy = round(qy / n.p0.y)
                if n.p1.y >= Float32(0.0):
                    cy = _clamp_f32(cy, -n.p1.y, n.p1.y)
                qy = qy - n.p0.y * cy
            if n.p0.z > Float32(1e-5):
                var cz = round(qz / n.p0.z)
                if n.p1.z >= Float32(0.0):
                    cz = _clamp_f32(cz, -n.p1.z, n.p1.z)
                qz = qz - n.p0.z * cz
            return self._eval_node_dist(n.child_a, Vec3(qx, qy, qz), depth + 1)
        elif k == SDF_TWIST:
            var ang = n.s0 * p.y
            var c = det_cos(ang)
            var s = det_sin(ang)
            var q = Vec3(c * p.x - s * p.z, p.y, s * p.x + c * p.z)
            return self._eval_node_dist(n.child_a, q, depth + 1)
        elif k == SDF_BEND:
            var ang = n.s0 * p.x
            var c = det_cos(ang)
            var s = det_sin(ang)
            var q = Vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z)
            return self._eval_node_dist(n.child_a, q, depth + 1)
        elif k == SDF_SHELL:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return abs(d) - n.s0
        elif k == SDF_FBM_DISPLACE:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            var nv = fbm3d(p.x * n.s1, p.y * n.s1, p.z * n.s1, octaves=n.i0, seed=n.i1)
            return d + n.s0 * nv
        elif k == SDF_SCULPT_TERRACE:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return sculpt_terrace(d, p.y, n.s0, n.s1, n.s2)
        elif k == SDF_SCULPT_HAMMERED:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return sculpt_hammered(d, p, n.s0, n.s1, n.i0)
        elif k == SDF_SCULPT_KNURL:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return sculpt_knurl(d, p, n.s0, n.s1)
        elif k == SDF_SCULPT_PANELS:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return sculpt_panels(d, p, n.s0, n.s1, n.s2)
        elif k == SDF_SCULPT_GYROID:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return sculpt_gyroid_infill(d, p, n.s0, n.s1)
        elif k == SDF_SCULPT_WEAVE:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return sculpt_weave(d, p, n.s0, n.s1)
        elif k == SDF_SCULPT_STRATA:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return sculpt_strata(d, p, n.s0, n.s1)
        elif k == SDF_SCULPT_MUDCRACK:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return sculpt_mudcrack(d, p, n.s0, n.s1, n.s2, n.i0)
        elif k == SDF_SCULPT_SCALLOP:
            var d = self._eval_node_dist(n.child_a, p, depth + 1)
            return sculpt_scallop_gouge(d, p, n.s0, n.s1)
        elif k == SDF_SCULPT_COAT_CHIP:
            var outer = self._eval_node_dist(n.child_a, p, depth + 1)
            var chip = self._eval_node_dist(n.child_b, p, depth + 1)
            return sculpt_chipped_coating(outer, chip, n.s0, n.s1)[0]
        elif k == SDF_WIND_DEFORM:
            var basis = wind_frame(n.p1, Vec3(1.0, 0.0, 0.0))
            var pose = Vec2(n.s1, n.s2)
            var rp = wind_rest_point(p, n.p0, basis, n.s0, pose)
            var d = self._eval_node_dist(n.child_a, rp, depth + 1)
            var q_rad = (p - n.p0).length()
            return d * wind_march_scale(q_rad, n.s0, pose)
        return Float32(1e6)

    def _eval_node_sample(self, node_id: Int, p: Vec3, depth: Int) -> SdfSample:
        if node_id < 0 or node_id >= len(self.nodes) or depth >= _SDF_MAX_DEPTH:
            return SdfSample(Float32(1e6), 0, Vec3(0.8, 0.8, 0.8))
        ref n = self.nodes[node_id]
        var k = n.kind

        if k <= SDF_PLANE:
            return SdfSample(self._eval_node_dist(node_id, p, depth), n.material_id, n.color)
        elif k == SDF_UNION:
            var sa = self._eval_node_sample(n.child_a, p, depth + 1)
            var sb = self._eval_node_sample(n.child_b, p, depth + 1)
            return sa if sa.dist <= sb.dist else sb
        elif k == SDF_SUBTRACT:
            var sa = self._eval_node_sample(n.child_a, p, depth + 1)
            var sb = self._eval_node_sample(n.child_b, p, depth + 1)
            if sa.dist >= -sb.dist:
                return sa
            return SdfSample(-sb.dist, sb.material_id, sb.color)
        elif k == SDF_INTERSECT:
            var sa = self._eval_node_sample(n.child_a, p, depth + 1)
            var sb = self._eval_node_sample(n.child_b, p, depth + 1)
            return sa if sa.dist >= sb.dist else sb
        elif k == SDF_SMOOTH_UNION:
            var sa = self._eval_node_sample(n.child_a, p, depth + 1)
            var sb = self._eval_node_sample(n.child_b, p, depth + 1)
            var res = _smin_poly(sa.dist, sb.dist, n.s0)
            var t = res[1]
            var col = sa.color * (Float32(1.0) - t) + sb.color * t
            var mat = sa.material_id if t < Float32(0.5) else sb.material_id
            return SdfSample(res[0], mat, col)
        elif k == SDF_SMOOTH_SUBTRACT:
            var sa = self._eval_node_sample(n.child_a, p, depth + 1)
            var sb = self._eval_node_sample(n.child_b, p, depth + 1)
            var res = _smin_poly(-sa.dist, sb.dist, n.s0)
            var t = res[1]
            var col = sa.color * (Float32(1.0) - t) + sb.color * t
            var mat = sa.material_id if t < Float32(0.5) else sb.material_id
            return SdfSample(-res[0], mat, col)
        elif k == SDF_SMOOTH_INTERSECT:
            var sa = self._eval_node_sample(n.child_a, p, depth + 1)
            var sb = self._eval_node_sample(n.child_b, p, depth + 1)
            var res = _smin_poly(-sa.dist, -sb.dist, n.s0)
            var t = res[1]
            var col = sa.color * (Float32(1.0) - t) + sb.color * t
            var mat = sa.material_id if t < Float32(0.5) else sb.material_id
            return SdfSample(-res[0], mat, col)
        elif k == SDF_TRANSLATE:
            return self._eval_node_sample(n.child_a, p - n.p0, depth + 1)
        elif k == SDF_ROTATE:
            return self._eval_node_sample(n.child_a, n.rot_inv.rotate(p), depth + 1)
        elif k == SDF_SCALE:
            var inv_s = Float32(1.0) / n.s0
            var sc = self._eval_node_sample(n.child_a, p * inv_s, depth + 1)
            return SdfSample(sc.dist * n.s0, sc.material_id, sc.color)
        elif k == SDF_MIRROR:
            var qx = abs(p.x) - n.p0.x if (n.i0 & 1) != 0 else p.x
            var qy = abs(p.y) - n.p0.y if (n.i0 & 2) != 0 else p.y
            var qz = abs(p.z) - n.p0.z if (n.i0 & 4) != 0 else p.z
            return self._eval_node_sample(n.child_a, Vec3(qx, qy, qz), depth + 1)
        elif k == SDF_REPEAT:
            var qx = p.x
            var qy = p.y
            var qz = p.z
            if n.p0.x > Float32(1e-5):
                var cx = round(qx / n.p0.x)
                if n.p1.x >= Float32(0.0):
                    cx = _clamp_f32(cx, -n.p1.x, n.p1.x)
                qx = qx - n.p0.x * cx
            if n.p0.y > Float32(1e-5):
                var cy = round(qy / n.p0.y)
                if n.p1.y >= Float32(0.0):
                    cy = _clamp_f32(cy, -n.p1.y, n.p1.y)
                qy = qy - n.p0.y * cy
            if n.p0.z > Float32(1e-5):
                var cz = round(qz / n.p0.z)
                if n.p1.z >= Float32(0.0):
                    cz = _clamp_f32(cz, -n.p1.z, n.p1.z)
                qz = qz - n.p0.z * cz
            return self._eval_node_sample(n.child_a, Vec3(qx, qy, qz), depth + 1)
        elif k == SDF_TWIST:
            var ang = n.s0 * p.y
            var c = det_cos(ang)
            var s = det_sin(ang)
            return self._eval_node_sample(n.child_a, Vec3(c * p.x - s * p.z, p.y, s * p.x + c * p.z), depth + 1)
        elif k == SDF_BEND:
            var ang = n.s0 * p.x
            var c = det_cos(ang)
            var s = det_sin(ang)
            return self._eval_node_sample(n.child_a, Vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z), depth + 1)
        elif k == SDF_SHELL:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(abs(sc.dist) - n.s0, sc.material_id, sc.color)
        elif k == SDF_FBM_DISPLACE:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            var nv = fbm3d(p.x * n.s1, p.y * n.s1, p.z * n.s1, octaves=n.i0, seed=n.i1)
            return SdfSample(sc.dist + n.s0 * nv, sc.material_id, sc.color)
        elif k == SDF_SCULPT_TERRACE:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(sculpt_terrace(sc.dist, p.y, n.s0, n.s1, n.s2), sc.material_id, sc.color)
        elif k == SDF_SCULPT_HAMMERED:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(sculpt_hammered(sc.dist, p, n.s0, n.s1, n.i0), sc.material_id, sc.color)
        elif k == SDF_SCULPT_KNURL:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(sculpt_knurl(sc.dist, p, n.s0, n.s1), sc.material_id, sc.color)
        elif k == SDF_SCULPT_PANELS:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(sculpt_panels(sc.dist, p, n.s0, n.s1, n.s2), sc.material_id, sc.color)
        elif k == SDF_SCULPT_GYROID:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(sculpt_gyroid_infill(sc.dist, p, n.s0, n.s1), sc.material_id, sc.color)
        elif k == SDF_SCULPT_WEAVE:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(sculpt_weave(sc.dist, p, n.s0, n.s1), sc.material_id, sc.color)
        elif k == SDF_SCULPT_STRATA:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(sculpt_strata(sc.dist, p, n.s0, n.s1), sc.material_id, sc.color)
        elif k == SDF_SCULPT_MUDCRACK:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(sculpt_mudcrack(sc.dist, p, n.s0, n.s1, n.s2, n.i0), sc.material_id, sc.color)
        elif k == SDF_SCULPT_SCALLOP:
            var sc = self._eval_node_sample(n.child_a, p, depth + 1)
            return SdfSample(sculpt_scallop_gouge(sc.dist, p, n.s0, n.s1), sc.material_id, sc.color)
        elif k == SDF_SCULPT_COAT_CHIP:
            var sa = self._eval_node_sample(n.child_a, p, depth + 1)
            var chip = self._eval_node_dist(n.child_b, p, depth + 1)
            var cc = sculpt_chipped_coating(sa.dist, chip, n.s0, n.s1)
            if cc[1] == 1:
                return SdfSample(cc[0], n.material_id, n.color)
            return SdfSample(cc[0], sa.material_id, sa.color)
        elif k == SDF_WIND_DEFORM:
            var basis = wind_frame(n.p1, Vec3(1.0, 0.0, 0.0))
            var pose = Vec2(n.s1, n.s2)
            var rp = wind_rest_point(p, n.p0, basis, n.s0, pose)
            var sc = self._eval_node_sample(n.child_a, rp, depth + 1)
            var q_rad = (p - n.p0).length()
            return SdfSample(sc.dist * wind_march_scale(q_rad, n.s0, pose), sc.material_id, sc.color)
        return SdfSample(Float32(1e6), 0, Vec3(0.8, 0.8, 0.8))

    def eval(self, p: Vec3) -> Float32:
        """Evaluates signed distance at `p` (`< 0` inside, `> 0` outside)."""
        if self.root < 0 or self.root >= len(self.nodes):
            return Float32(1e6)
        return self._eval_node_dist(self.root, _safe_v3(p), 0)

    def eval_node(self, node_id: Int, p: Vec3) -> Float32:
        return self._eval_node_dist(node_id, _safe_v3(p), 0)

    def eval_sample(self, p: Vec3) -> SdfSample:
        """Evaluates signed distance plus blended material ID and color at `p`."""
        if self.root < 0 or self.root >= len(self.nodes):
            return SdfSample(Float32(1e6), 0, Vec3(0.8, 0.8, 0.8))
        return self._eval_node_sample(self.root, _safe_v3(p), 0)

    def normal(self, p: Vec3, eps: Float32 = 1e-3) -> Vec3:
        """6-tap central-difference unit surface normal at `p`, guaranteed finite."""
        var sp = _safe_v3(p)
        var e = max(Float32(1e-5), _safe_f32(eps, Float32(1e-3)))
        var dx = self.eval(Vec3(sp.x + e, sp.y, sp.z)) - self.eval(Vec3(sp.x - e, sp.y, sp.z))
        var dy = self.eval(Vec3(sp.x, sp.y + e, sp.z)) - self.eval(Vec3(sp.x, sp.y - e, sp.z))
        var dz = self.eval(Vec3(sp.x, sp.y, sp.z + e)) - self.eval(Vec3(sp.x, sp.y, sp.z - e))
        return _safe_unit_v3(Vec3(dx, dy, dz), Vec3(0.0, 1.0, 0.0))


# ============================================================================
# 2. Self-Contained Manifold Dual Contouring Lookup Tables (Zero `flint.ml` Coupling)
# ============================================================================

def _dc_edge_groups() -> List[Int]:
    """256 x 4 packed edge-group table for Manifold Dual Contouring (Apache-2.0 FlexiCubes)."""
    return [
        0, 0, 0, 0, 2369, 0, 0, 0, 2593, 0, 0, 0,
        43330, 0, 0, 0, 2437, 0, 0, 0, 34113, 0, 0, 0,
        2593, 2437, 0, 0, 689474, 0, 0, 0, 2661, 0, 0, 0,
        2369, 2661, 0, 0, 25889, 0, 0, 0, 615746, 0, 0, 0,
        43398, 0, 0, 0, 689729, 0, 0, 0, 624161, 0, 0, 0,
        34370, 0, 0, 0, 3139, 0, 0, 0, 51505, 0, 0, 0,
        2593, 3139, 0, 0, 829746, 0, 0, 0, 2437, 3139, 0, 0,
        820529, 0, 0, 0, 2593, 2437, 3139, 0, 13272370, 0, 0, 0,
        2661, 3139, 0, 0, 51505, 2661, 0, 0, 25889, 3139, 0, 0,
        13198642, 0, 0, 0, 43398, 3139, 0, 0, 13272625, 0, 0, 0,
        624161, 3139, 0, 0, 820786, 0, 0, 0, 2866, 0, 0, 0,
        2369, 2866, 0, 0, 47665, 0, 0, 0, 764227, 0, 0, 0,
        2437, 2866, 0, 0, 34113, 2866, 0, 0, 47665, 2437, 0, 0,
        12223811, 0, 0, 0, 2661, 2866, 0, 0, 2369, 2661, 2866, 0,
        746801, 0, 0, 0, 12150083, 0, 0, 0, 43398, 2866, 0, 0,
        689729, 2866, 0, 0, 12158513, 0, 0, 0, 755267, 0, 0, 0,
        52034, 0, 0, 0, 833825, 0, 0, 0, 834113, 0, 0, 0,
        52137, 0, 0, 0, 2437, 52034, 0, 0, 13337889, 0, 0, 0,
        834113, 2437, 0, 0, 834181, 0, 0, 0, 2661, 52034, 0, 0,
        833825, 2661, 0, 0, 13329729, 0, 0, 0, 833893, 0, 0, 0,
        43398, 52034, 0, 0, 213550625, 0, 0, 0, 213485121, 0, 0, 0,
        52102, 0, 0, 0, 3207, 0, 0, 0, 2369, 3207, 0, 0,
        2593, 3207, 0, 0, 43330, 3207, 0, 0, 51573, 0, 0, 0,
        816449, 0, 0, 0, 2593, 51573, 0, 0, 13268290, 0, 0, 0,
        2661, 3207, 0, 0, 2369, 2661, 3207, 0, 25889, 3207, 0, 0,
        615746, 3207, 0, 0, 829814, 0, 0, 0, 13268545, 0, 0, 0,
        13202977, 0, 0, 0, 816706, 0, 0, 0, 34627, 0, 0, 0,
        624433, 0, 0, 0, 2593, 34627, 0, 0, 11110194, 0, 0, 0,
        619843, 0, 0, 0, 30001, 0, 0, 0, 2593, 619843, 0, 0,
        685362, 0, 0, 0, 2661, 34627, 0, 0, 624433, 2661, 0, 0,
        25889, 34627, 0, 0, 159868210, 0, 0, 0, 11105859, 0, 0, 0,
        685617, 0, 0, 0, 158745377, 0, 0, 0, 30258, 0, 0, 0,
        2866, 3207, 0, 0, 2369, 2866, 3207, 0, 47665, 3207, 0, 0,
        764227, 3207, 0, 0, 51573, 2866, 0, 0, 816449, 2866, 0, 0,
        47665, 51573, 0, 0, 213546307, 0, 0, 0, 2661, 2866, 3207, 0,
        2369, 2661, 2866, 3207, 746801, 3207, 0, 0, 12150083, 3207, 0, 0,
        829814, 2866, 0, 0, 13268545, 2866, 0, 0, 213481009, 0, 0, 0,
        13334083, 0, 0, 0, 755522, 0, 0, 0, 12158753, 0, 0, 0,
        12224321, 0, 0, 0, 764295, 0, 0, 0, 12154178, 0, 0, 0,
        750881, 0, 0, 0, 195654977, 0, 0, 0, 47733, 0, 0, 0,
        2661, 755522, 0, 0, 12158753, 2661, 0, 0, 193422657, 0, 0, 0,
        12158821, 0, 0, 0, 195655234, 0, 0, 0, 12219937, 0, 0, 0,
        2369, 2934, 0, 0, 2934, 0, 0, 0, 2934, 0, 0, 0,
        2369, 2934, 0, 0, 2593, 2934, 0, 0, 43330, 2934, 0, 0,
        2437, 2934, 0, 0, 34113, 2934, 0, 0, 2593, 2437, 2934, 0,
        689474, 2934, 0, 0, 47733, 0, 0, 0, 2369, 47733, 0, 0,
        750881, 0, 0, 0, 12154178, 0, 0, 0, 764295, 0, 0, 0,
        12224321, 0, 0, 0, 12158753, 0, 0, 0, 755522, 0, 0, 0,
        3139, 2934, 0, 0, 51505, 2934, 0, 0, 2593, 3139, 2934, 0,
        829746, 2934, 0, 0, 2437, 3139, 2934, 0, 820529, 2934, 0, 0,
        2593, 2437, 3139, 2934, 13272370, 2934, 0, 0, 47733, 3139, 0, 0,
        51505, 47733, 0, 0, 750881, 3139, 0, 0, 213480754, 0, 0, 0,
        764295, 3139, 0, 0, 213550897, 0, 0, 0, 12158753, 3139, 0, 0,
        13338418, 0, 0, 0, 30258, 0, 0, 0, 2369, 30258, 0, 0,
        685617, 0, 0, 0, 11105859, 0, 0, 0, 2437, 30258, 0, 0,
        34113, 30258, 0, 0, 685617, 2437, 0, 0, 176645443, 0, 0, 0,
        685362, 0, 0, 0, 2369, 685362, 0, 0, 30001, 0, 0, 0,
        619843, 0, 0, 0, 11110194, 0, 0, 0, 176636705, 0, 0, 0,
        624433, 0, 0, 0, 34627, 0, 0, 0, 816706, 0, 0, 0,
        13202977, 0, 0, 0, 13268545, 0, 0, 0, 829814, 0, 0, 0,
        2437, 816706, 0, 0, 210199841, 0, 0, 0, 13268545, 2437, 0, 0,
        13272933, 0, 0, 0, 13268290, 0, 0, 0, 212432161, 0, 0, 0,
        816449, 0, 0, 0, 51573, 0, 0, 0, 212436802, 0, 0, 0,
        2593, 3207, 0, 0, 13207361, 0, 0, 0, 3207, 0, 0, 0,
        52102, 0, 0, 0, 2369, 52102, 0, 0, 2593, 52102, 0, 0,
        43330, 52102, 0, 0, 833893, 0, 0, 0, 13329729, 0, 0, 0,
        2593, 833893, 0, 0, 213542210, 0, 0, 0, 834181, 0, 0, 0,
        2369, 834181, 0, 0, 13337889, 0, 0, 0, 213484866, 0, 0, 0,
        52137, 0, 0, 0, 834113, 0, 0, 0, 833825, 0, 0, 0,
        52034, 0, 0, 0, 755267, 0, 0, 0, 12158513, 0, 0, 0,
        2593, 755267, 0, 0, 195659314, 0, 0, 0, 12150083, 0, 0, 0,
        746801, 0, 0, 0, 2593, 12150083, 0, 0, 12215602, 0, 0, 0,
        12223811, 0, 0, 0, 195659057, 0, 0, 0, 193282849, 0, 0, 0,
        2437, 2866, 0, 0, 764227, 0, 0, 0, 47665, 0, 0, 0,
        12141345, 0, 0, 0, 2866, 0, 0, 0, 820786, 0, 0, 0,
        2369, 820786, 0, 0, 13272625, 0, 0, 0, 212436547, 0, 0, 0,
        13198642, 0, 0, 0, 207962913, 0, 0, 0, 212428081, 0, 0, 0,
        2661, 3139, 0, 0, 13272370, 0, 0, 0, 2369, 13272370, 0, 0,
        820529, 0, 0, 0, 13206851, 0, 0, 0, 829746, 0, 0, 0,
        13255457, 0, 0, 0, 51505, 0, 0, 0, 3139, 0, 0, 0,
        34370, 0, 0, 0, 624161, 0, 0, 0, 689729, 0, 0, 0,
        43398, 0, 0, 0, 615746, 0, 0, 0, 25889, 0, 0, 0,
        11101505, 0, 0, 0, 2661, 0, 0, 0, 689474, 0, 0, 0,
        11109665, 0, 0, 0, 34113, 0, 0, 0, 2437, 0, 0, 0,
        43330, 0, 0, 0, 2593, 0, 0, 0, 2369, 0, 0, 0,
        0, 0, 0, 0,
    ]


def _dc_ambiguous_cases() -> List[Int]:
    """256 x 5 face-ambiguity disambiguation table (Apache-2.0 FlexiCubes)."""
    return [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 1, 1, 0, 0, 194, 1, -1,
        0, 0, 193, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        0, 1, 0, 164, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, -1, 0, 161, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        0, 0, 1, 152, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
        0, 1, 145, 1, 0, 0, 1, 144, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, 0, 0, -1, 137, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
        1, 0, 133, 1, 0, 1, 0, 132, 1, 1, 0, 0,
        131, 1, 1, 0, 0, 130, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 100,
        0, 0, 0, 0, 0, 1, 0, 0, 1, 98, 0, 0,
        0, 0, 0, 1, 0, 0, 1, 96, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 88,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1, 0, -1, 0, 82, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 1, 0, 1, 0, 74, 0, 0,
        0, 0, 0, 1, 0, 1, 0, 72, 0, 0, 0, 0,
        0, 1, 0, 0, -1, 70, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 1, -1, 0, 0, 67, 0, 0, 0,
        0, 0, 1, -1, 0, 0, 65, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        1, 0, 0, 56, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 1, -1, 0, 0, 52,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        1, 0, 0, 44, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 40,
        0, 0, 0, 0, 0, 1, 0, 0, -1, 38, 1, 0,
        -1, 0, 37, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 1, 0, -1, 0, 33, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 1, -1, 0, 0, 28,
        0, 0, 0, 0, 0, 1, 0, -1, 0, 26, 1, 0,
        0, -1, 25, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        -1, 0, 0, 20, 0, 0, 0, 0, 0, 1, 0, -1,
        0, 18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 1, 0, 0, -1, 9, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
        -1, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
    ]


# ============================================================================
# 3. 3x3 Symmetric Jacobi SVD-Regularized QEF Solver
# ============================================================================

struct _QefAccumulator(Copyable, Movable):
    """Symmetric 3x3 QEF accumulator around local cell mass point."""
    var pts: List[Vec3]
    var nrms: List[Vec3]

    def __init__(out self):
        self.pts = List[Vec3](capacity=12)
        self.nrms = List[Vec3](capacity=12)

    def add(mut self, p: Vec3, n: Vec3):
        self.pts.append(p)
        self.nrms.append(n)

    def solve(
        self,
        cell_min: Vec3,
        cell_max: Vec3,
        svd_tol: Float32 = 0.08,
        reg: Float32 = 1e-4,
    ) -> Vec3:
        var cnt = len(self.pts)
        if cnt == 0:
            return (cell_min + cell_max) * Float32(0.5)
        var mp = Vec3(0.0, 0.0, 0.0)
        for i in range(cnt):
            mp = mp + self.pts[i]
        mp = mp * (Float32(1.0) / Float32(cnt))

        # Assemble symmetric A = sum(n_i n_i^T) and b = sum(n_i * dot(n_i, p_i - mp)) in Float64
        var a00 = 0.0
        var a01 = 0.0
        var a02 = 0.0
        var a11 = 0.0
        var a12 = 0.0
        var a22 = 0.0
        var b0 = 0.0
        var b1 = 0.0
        var b2 = 0.0
        for i in range(cnt):
            var n = self.nrms[i]
            var dp = self.pts[i] - mp
            var nx = Float64(n.x)
            var ny = Float64(n.y)
            var nz = Float64(n.z)
            var d = nx * Float64(dp.x) + ny * Float64(dp.y) + nz * Float64(dp.z)
            a00 += nx * nx
            a01 += nx * ny
            a02 += nx * nz
            a11 += ny * ny
            a12 += ny * nz
            a22 += nz * nz
            b0 += nx * d
            b1 += ny * d
            b2 += nz * d

        # 3x3 symmetric Jacobi eigendecomposition: A = V * diag(d0, d1, d2) * V^T
        # Store V columns as (v00,v10,v20), (v01,v11,v21), (v02,v12,v22)
        var m = List[Float64](length=9, fill=0.0)
        m[0] = a00; m[1] = a01; m[2] = a02
        m[3] = a01; m[4] = a11; m[5] = a12
        m[6] = a02; m[7] = a12; m[8] = a22

        var v = List[Float64](length=9, fill=0.0)
        v[0] = 1.0; v[4] = 1.0; v[8] = 1.0

        for _ in range(12):
            # Sweep upper-triangular pairs (0,1), (0,2), (1,2)
            for pair in range(3):
                var p = 0 if pair < 2 else 1
                var q = 1 if pair == 0 else 2
                var mpq = m[p * 3 + q]
                if abs(mpq) < 1e-12:
                    continue
                var mpp = m[p * 3 + p]
                var mqq = m[q * 3 + q]
                var tau = (mqq - mpp) / (2.0 * mpq)
                var t: Float64
                if tau >= 0.0:
                    t = 1.0 / (tau + sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + sqrt(1.0 + tau * tau))
                var c = 1.0 / sqrt(1.0 + t * t)
                var s = t * c

                m[p * 3 + p] = mpp - t * mpq
                m[q * 3 + q] = mqq + t * mpq
                m[p * 3 + q] = 0.0
                m[q * 3 + p] = 0.0

                var r = 3 - p - q
                var mrp = m[r * 3 + p]
                var mrq = m[r * 3 + q]
                var nrp = c * mrp - s * mrq
                var nrq = s * mrp + c * mrq
                m[r * 3 + p] = nrp
                m[p * 3 + r] = nrp
                m[r * 3 + q] = nrq
                m[q * 3 + r] = nrq

                for row in range(3):
                    var vp = v[row * 3 + p]
                    var vq = v[row * 3 + q]
                    v[row * 3 + p] = c * vp - s * vq
                    v[row * 3 + q] = s * vp + c * vq

        var e0 = m[0]
        var e1 = m[4]
        var e2 = m[8]
        var max_e = max(e0, max(e1, e2))
        var thresh = max(1e-6, max_e * Float64(max(Float32(0.0), svd_tol)))
        var reg64 = max(1e-8, Float64(reg))

        var dx = 0.0
        var dy = 0.0
        var dz = 0.0
        for col in range(3):
            var ev = m[col * 3 + col]
            if ev > thresh:
                var vx = v[0 * 3 + col]
                var vy = v[1 * 3 + col]
                var vz = v[2 * 3 + col]
                var coeff = (vx * b0 + vy * b1 + vz * b2) / (ev + reg64)
                dx += vx * coeff
                dy += vy * coeff
                dz += vz * coeff

        var px = Float32(Float64(mp.x) + dx)
        var py = Float32(Float64(mp.y) + dy)
        var pz = Float32(Float64(mp.z) + dz)
        if not (isfinite(px) and isfinite(py) and isfinite(pz)):
            return mp
        # Clamp strictly to cell bounds so adjacent dual vertices never invert quads.
        return Vec3(
            _clamp_f32(px, cell_min.x, cell_max.x),
            _clamp_f32(py, cell_min.y, cell_max.y),
            _clamp_f32(pz, cell_min.z, cell_max.z),
        )


# ============================================================================
# 4. QEF Manifold Dual Contouring Mesher
# ============================================================================

@fieldwise_init
struct SdfDcConfig(Copyable, Movable):
    """Configuration for deterministic QEF Manifold Dual Contouring."""
    var bounds_min: Vec3
    var bounds_max: Vec3
    var resolution: Int
    var qef_svd_tol: Float32
    var qef_reg: Float32
    var bisect_iters: Int
    var normal_eps: Float32
    var lipschitz_margin: Float32
    var pad_boundary_cells: Bool
    var use_analytic_normals: Bool
    var compute_triplanar_uvs: Bool
    var bake_node_colors: Bool

    @staticmethod
    def default(
        bounds_min: Vec3 = Vec3(-1.5, -1.5, -1.5),
        bounds_max: Vec3 = Vec3(1.5, 1.5, 1.5),
        resolution: Int = 24,
    ) -> Self:
        return Self(
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            resolution=max(4, min(256, resolution)),
            qef_svd_tol=Float32(0.08),
            qef_reg=Float32(1e-4),
            bisect_iters=4,
            normal_eps=Float32(1e-3),
            lipschitz_margin=Float32(1.25),
            pad_boundary_cells=True,
            use_analytic_normals=False,
            compute_triplanar_uvs=True,
            bake_node_colors=False,
        )


@always_inline
def _corner_key(ix: Int, iy: Int, iz: Int) -> Int:
    return (ix * _DC_STRIDE + iy) * _DC_STRIDE + iz


@always_inline
def _grid_world_pos(
    ix: Int,
    iy: Int,
    iz: Int,
    origin: Vec3,
    step: Vec3,
) -> Vec3:
    return Vec3(
        origin.x + Float32(ix) * step.x,
        origin.y + Float32(iy) * step.y,
        origin.z + Float32(iz) * step.z,
    )


def _refine_zero_crossing(
    graph: SdfGraph,
    p0: Vec3,
    p1: Vec3,
    d0: Float32,
    d1: Float32,
    bisect_iters: Int,
) -> Vec3:
    var denom = d0 - d1
    var t = Float32(0.5)
    if abs(denom) > Float32(1e-12):
        t = _clamp_f32(d0 / denom, Float32(0.0), Float32(1.0))
    if bisect_iters <= 0:
        return p0 * (Float32(1.0) - t) + p1 * t

    var lo_p = p0
    var hi_p = p1
    var lo_d = d0
    # Ensure lo_d and hi_d bracket 0; refine with bisection starting from secant midpoint.
    var mid_p = p0 * (Float32(1.0) - t) + p1 * t
    for _ in range(bisect_iters):
        var mid_d = graph.eval(mid_p)
        if abs(mid_d) < Float32(1e-6):
            return mid_p
        if (lo_d < Float32(0.0) and mid_d < Float32(0.0)) or (lo_d >= Float32(0.0) and mid_d >= Float32(0.0)):
            lo_p = mid_p
            lo_d = mid_d
        else:
            hi_p = mid_p
        mid_p = (lo_p + hi_p) * Float32(0.5)
    return mid_p


def _compute_triplanar_uv(p: Vec3, n: Vec3) -> Vec2:
    var ax = abs(n.x)
    var ay = abs(n.y)
    var az = abs(n.z)
    if ay >= ax and ay >= az:
        return Vec2(p.x, p.z)
    elif ax >= az:
        return Vec2(p.z, p.y)
    else:
        return Vec2(p.x, p.y)


def contour_sdf(graph: SdfGraph, config: SdfDcConfig) -> NativeMesh:
    """Extracts a sharp-feature-preserving watertight indexed manifold `NativeMesh` via QEF Dual Contouring."""
    var mesh = NativeMesh()
    if graph.root < 0 or graph.root >= len(graph.nodes):
        return mesh^

    var res = max(4, min(256, config.resolution))
    var bmin = _safe_v3(config.bounds_min, Vec3(-1.5, -1.5, -1.5))
    var bmax = _safe_v3(config.bounds_max, Vec3(1.5, 1.5, 1.5))
    var lo = Vec3(min(bmin.x, bmax.x), min(bmin.y, bmax.y), min(bmin.z, bmax.z))
    var hi = Vec3(max(bmin.x, bmax.x), max(bmin.y, bmax.y), max(bmin.z, bmax.z))
    var span = Vec3(
        max(Float32(1e-4), hi.x - lo.x),
        max(Float32(1e-4), hi.y - lo.y),
        max(Float32(1e-4), hi.z - lo.z),
    )

    var cells_n = res + (2 if config.pad_boundary_cells else 0)
    var step = Vec3(span.x / Float32(res), span.y / Float32(res), span.z / Float32(res))
    var origin = lo - step if config.pad_boundary_cells else lo
    var normal_eps = max(Float32(1e-5), min(config.normal_eps, min(step.x, min(step.y, step.z)) * Float32(0.25)))

    # Coarse 4x4x4 brick pruning to skip empty space deterministically.
    comptime BRICK: Int = 4
    var active_cells_x = List[Int]()
    var active_cells_y = List[Int]()
    var active_cells_z = List[Int]()
    var cell_cases = List[Int]()
    var cell_lookup = Dict[Int, Int]()
    var corner_sdfs = Dict[Int, Float32]()

    var brick_half_diag = (
        Vec3(step.x * Float32(BRICK) * Float32(0.5), step.y * Float32(BRICK) * Float32(0.5), step.z * Float32(BRICK) * Float32(0.5))
    ).length()
    var use_pruning = config.lipschitz_margin > Float32(0.0)
    var prune_thresh = brick_half_diag * config.lipschitz_margin + step.length()

    for bx in range(0, cells_n, BRICK):
        var bx_end = min(cells_n, bx + BRICK)
        for by in range(0, cells_n, BRICK):
            var by_end = min(cells_n, by + BRICK)
            for bz in range(0, cells_n, BRICK):
                var bz_end = min(cells_n, bz + BRICK)
                if use_pruning:
                    var cx = Float32(bx + bx_end) * Float32(0.5)
                    var cy = Float32(by + by_end) * Float32(0.5)
                    var cz = Float32(bz + bz_end) * Float32(0.5)
                    var center_p = Vec3(origin.x + cx * step.x, origin.y + cy * step.y, origin.z + cz * step.z)
                    if abs(graph.eval(center_p)) > prune_thresh:
                        continue

                for ix in range(bx, bx_end):
                    for iy in range(by, by_end):
                        for iz in range(bz, bz_end):
                            var case_id = 0
                            for k in range(8):
                                var cx_i = ix + (k & 1)
                                var cy_i = iy + ((k >> 1) & 1)
                                var cz_i = iz + ((k >> 2) & 1)
                                var ckey = _corner_key(cx_i, cy_i, cz_i)
                                var d_opt = corner_sdfs.get(ckey)
                                var d_val: Float32
                                if d_opt:
                                    d_val = d_opt.value()
                                else:
                                    d_val = graph.eval(_grid_world_pos(cx_i, cy_i, cz_i, origin, step))
                                    corner_sdfs[ckey] = d_val
                                if d_val < Float32(0.0):
                                    case_id |= 1 << k
                            if case_id != 0 and case_id != 255:
                                var cell_idx = len(active_cells_x)
                                active_cells_x.append(ix)
                                active_cells_y.append(iy)
                                active_cells_z.append(iz)
                                cell_cases.append(case_id)
                                cell_lookup[_corner_key(ix, iy, iz)] = cell_idx

    var n_active = len(active_cells_x)
    if n_active == 0:
        return mesh^

    # Sort active cells in strict lexicographic (ix, iy, iz) order for deterministic quad winding.
    var cell_keys = List[Int](capacity=n_active)
    for i in range(n_active):
        cell_keys.append(_corner_key(active_cells_x[i], active_cells_y[i], active_cells_z[i]))
    var order = stable_order(cell_keys)

    var check = _dc_ambiguous_cases()
    var groups = _dc_edge_groups()
    var ends: List[Int] = [0, 1, 1, 5, 4, 5, 0, 4, 2, 3, 3, 7, 6, 7, 2, 6, 2, 0, 3, 1, 7, 5, 6, 4]

    var verts = List[Vec3]()
    var quads = Dict[Int, List[Int]]()
    var positive = Dict[Int, Bool]()
    # Cache refined edge crossings + normals per grid edge so shared edges compute once.
    var edge_cross_pos = Dict[Int, Vec3]()
    var edge_cross_nrm = Dict[Int, Vec3]()

    for oi in range(n_active):
        var i = order[oi]
        var ix = active_cells_x[i]
        var iy = active_cells_y[i]
        var iz = active_cells_z[i]
        var case_id = cell_cases[i]

        var ci = 5 * case_id
        if check[ci] != 0:
            var adj_key = _corner_key(ix + check[ci + 1], iy + check[ci + 2], iz + check[ci + 3])
            var adj_opt = cell_lookup.get(adj_key)
            if adj_opt:
                if check[5 * cell_cases[adj_opt.value()]] == 1:
                    case_id = check[ci + 4]

        var cell_min = _grid_world_pos(ix, iy, iz, origin, step)
        var cell_max = _grid_world_pos(ix + 1, iy + 1, iz + 1, origin, step)

        for group in range(4):
            var packed = groups[4 * case_id + group]
            if packed == 0:
                break
            var qef = _QefAccumulator()
            var vid = len(verts)
            var p_bits = packed
            while p_bits > 0:
                var edge = (p_bits & 15) - 1
                p_bits >>= 4
                var c0_idx = ends[edge * 2]
                var c1_idx = ends[edge * 2 + 1]
                var ax = ix + (c0_idx & 1)
                var ay = iy + ((c0_idx >> 1) & 1)
                var az = iz + ((c0_idx >> 2) & 1)
                var bx = ix + (c1_idx & 1)
                var by = iy + ((c1_idx >> 1) & 1)
                var bz = iz + ((c1_idx >> 2) & 1)
                var ka = _corner_key(ax, ay, az)
                var kb = _corner_key(bx, by, bz)
                var diff = abs(ka - kb)
                var axis = 0 if diff == 1 else (1 if diff == _DC_STRIDE else 2)
                var eid = min(ka, kb) * 3 + axis

                var cp_opt = edge_cross_pos.get(eid)
                var cp: Vec3
                var cn: Vec3
                if cp_opt:
                    cp = cp_opt.value()
                    cn = edge_cross_nrm.get(eid, Vec3(0.0, 1.0, 0.0))
                else:
                    var d0 = corner_sdfs.get(ka, Float32(0.0))
                    var d1 = corner_sdfs.get(kb, Float32(0.0))
                    var pa = _grid_world_pos(ax, ay, az, origin, step)
                    var pb = _grid_world_pos(bx, by, bz, origin, step)
                    cp = _refine_zero_crossing(graph, pa, pb, d0, d1, config.bisect_iters)
                    cn = graph.normal(cp, normal_eps)
                    edge_cross_pos[eid] = cp
                    edge_cross_nrm[eid] = cn

                qef.add(cp, cn)
                if eid not in quads:
                    quads[eid] = List[Int](capacity=4)
                    positive[eid] = corner_sdfs.get(ka, Float32(0.0)) > Float32(0.0)
                if eid in quads:
                    try:
                        quads[eid].append(vid)
                    except:
                        pass

            verts.append(qef.solve(cell_min, cell_max, config.qef_svd_tol, config.qef_reg))

    # Emit quads in deterministic sorted edge-key order with shorter-diagonal triangulation.
    var edge_keys = List[Int](capacity=len(quads))
    for ek in quads.keys():
        edge_keys.append(ek)
    var edge_order = stable_order(edge_keys)

    var faces = List[Int](capacity=len(edge_keys) * 6)
    for ei in range(len(edge_order)):
        var eid = edge_keys[edge_order[ei]]
        var q0 = 0
        var q1 = 0
        var q2 = 0
        var q3 = 0
        var is_pos = True
        var has_quad = False
        try:
            ref q = quads[eid]
            if len(q) == 4:
                q0 = q[0]; q1 = q[1]; q2 = q[2]; q3 = q[3]
                is_pos = positive[eid]
                has_quad = True
        except:
            continue
        if not has_quad:
            continue
        var a = q0 if is_pos else q2
        var b = q1 if is_pos else q3
        var c = q3 if is_pos else q1
        var d = q2 if is_pos else q0

        # Choose shorter diagonal to avoid sliver triangles while preserving CCW winding (a->b->c->d).
        var diag_bd = (verts[b] - verts[d]).length_squared()
        var diag_ac = (verts[a] - verts[c]).length_squared()
        if diag_bd <= diag_ac:
            if a != b and b != d and d != a:
                faces.append(a); faces.append(b); faces.append(d)
            if d != b and b != c and c != d:
                faces.append(d); faces.append(b); faces.append(c)
        else:
            if a != b and b != c and c != a:
                faces.append(a); faces.append(b); faces.append(c)
            if a != c and c != d and d != a:
                faces.append(a); faces.append(c); faces.append(d)

    if len(faces) == 0:
        return mesh^

    # Compact referenced vertices into `NativeMesh`
    var mapping = List[Int](length=len(verts), fill=-1)
    for fi in range(len(faces)):
        var old_v = faces[fi]
        if mapping[old_v] < 0:
            mapping[old_v] = len(mesh.positions) // 3
            var vp = verts[old_v]
            mesh.positions.append(vp.x)
            mesh.positions.append(vp.y)
            mesh.positions.append(vp.z)
        mesh.indices.append(mapping[old_v])

    var vc = len(mesh.positions) // 3
    var nrms = List[Vec3](length=vc, fill=Vec3(0.0, 0.0, 0.0))
    if config.use_analytic_normals:
        for vi in range(vc):
            var p = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
            nrms[vi] = graph.normal(p, normal_eps)
    else:
        for fi in range(0, len(mesh.indices), 3):
            var ia = mesh.indices[fi]
            var ib = mesh.indices[fi + 1]
            var ic = mesh.indices[fi + 2]
            var pa = Vec3(mesh.positions[ia * 3], mesh.positions[ia * 3 + 1], mesh.positions[ia * 3 + 2])
            var pb = Vec3(mesh.positions[ib * 3], mesh.positions[ib * 3 + 1], mesh.positions[ib * 3 + 2])
            var pc = Vec3(mesh.positions[ic * 3], mesh.positions[ic * 3 + 1], mesh.positions[ic * 3 + 2])
            var face_n = (pb - pa).cross(pc - pa)
            nrms[ia] = nrms[ia] + face_n
            nrms[ib] = nrms[ib] + face_n
            nrms[ic] = nrms[ic] + face_n
        for vi in range(vc):
            var p = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
            if nrms[vi].length_squared() > Float32(1e-16):
                nrms[vi] = _safe_unit_v3(nrms[vi])
            else:
                nrms[vi] = graph.normal(p, normal_eps)

    mesh.normals = List[Float32](capacity=vc * 3)
    for vi in range(vc):
        mesh.normals.append(nrms[vi].x)
        mesh.normals.append(nrms[vi].y)
        mesh.normals.append(nrms[vi].z)

    if config.compute_triplanar_uvs:
        mesh.texcoords = List[Float32](capacity=vc * 2)
        for vi in range(vc):
            var p = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
            var uv = _compute_triplanar_uv(p, nrms[vi])
            mesh.texcoords.append(uv.x)
            mesh.texcoords.append(uv.y)

    if config.bake_node_colors:
        mesh.colors = List[UInt8](capacity=vc * 4)
        for vi in range(vc):
            var p = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
            var s = graph.eval_sample(p)
            mesh.colors.append(UInt8(Int(_clamp_f32(s.color.x, Float32(0.0), Float32(1.0)) * Float32(255.0) + Float32(0.5))))
            mesh.colors.append(UInt8(Int(_clamp_f32(s.color.y, Float32(0.0), Float32(1.0)) * Float32(255.0) + Float32(0.5))))
            mesh.colors.append(UInt8(Int(_clamp_f32(s.color.z, Float32(0.0), Float32(1.0)) * Float32(255.0) + Float32(0.5))))
            mesh.colors.append(UInt8(255))

    mesh.ensure_bounds()
    return mesh^


def mesh_sdf(
    graph: SdfGraph,
    bounds_min: Vec3 = Vec3(-1.5, -1.5, -1.5),
    bounds_max: Vec3 = Vec3(1.5, 1.5, 1.5),
    resolution: Int = 24,
) -> NativeMesh:
    """Convenience wrapper calling `contour_sdf` with default QEF Dual Contouring settings."""
    return contour_sdf(graph, SdfDcConfig.default(bounds_min, bounds_max, resolution))


# ============================================================================
# 5. Deterministic LOD Decimation & Bounding-Hull Helpers
# ============================================================================

def decimate_sdf_mesh(
    mesh: NativeMesh,
    target_tris: Int,
    lock_boundaries: Bool = True,
) -> NativeMesh:
    """Deterministically decimates an SDF mesh to `target_tris` via Garland-Heckbert QEM."""
    if mesh.triangle_count() <= max(4, target_tris):
        return mesh.copy()
    var res = simplify_mesh_qem(mesh, max(4, target_tris), lock_boundaries)
    var out = res[0].copy()
    out.ensure_bounds()
    return out^


def build_sdf_lod_chain(
    mesh: NativeMesh,
    lod_ratios: List[Float32] = [Float32(0.5), Float32(0.25), Float32(0.1)],
) -> List[NativeMesh]:
    """Generates a deterministic LOD chain (`LOD 0` = original, followed by QEM-decimated levels)."""
    var chain = List[NativeMesh](capacity=1 + len(lod_ratios))
    chain.append(mesh.copy())
    var base_tris = mesh.triangle_count()
    for i in range(len(lod_ratios)):
        var ratio = _clamp_f32(lod_ratios[i], Float32(0.02), Float32(0.95))
        var target = max(8, Int(Float32(base_tris) * ratio))
        chain.append(decimate_sdf_mesh(mesh, target, True))
    return chain^


@fieldwise_init
struct SdfBoundingHull(Copyable, Movable):
    """Tight bounding volume & deterministic convex-support hull of an SDF mesh."""
    var aabb_min: Vec3
    var aabb_max: Vec3
    var center: Vec3
    var radius: Float32
    var signed_volume: Float32
    var support_points: List[Vec3]

    def extents(self) -> Vec3:
        return self.aabb_max - self.aabb_min


def compute_sdf_bounding_hull(mesh: NativeMesh) -> SdfBoundingHull:
    """Computes tight AABB, centroid bounding sphere, signed mesh volume, and 26-direction convex support hull."""
    var vc = mesh.vertex_count()
    if vc <= 0:
        return SdfBoundingHull(
            Vec3(), Vec3(), Vec3(), Float32(0.0), Float32(0.0), List[Vec3]()
        )

    var p0 = Vec3(mesh.positions[0], mesh.positions[1], mesh.positions[2])
    var lo = p0
    var hi = p0
    var sx = Float64(p0.x)
    var sy = Float64(p0.y)
    var sz = Float64(p0.z)
    for i in range(1, vc):
        var p = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
        sx += Float64(p.x)
        sy += Float64(p.y)
        sz += Float64(p.z)

    var center = Vec3(Float32(sx / Float64(vc)), Float32(sy / Float64(vc)), Float32(sz / Float64(vc)))
    var r2_max = Float32(0.0)
    for i in range(vc):
        var p = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        r2_max = max(r2_max, (p - center).length_squared())
    var radius = sqrt(r2_max)

    # Exact signed volume via divergence theorem: sum_t dot(a, cross(b, c)) / 6
    var vol6 = Float64(0.0)
    var tc = mesh.triangle_count()
    for t in range(tc):
        var ia = mesh.indices[t * 3]
        var ib = mesh.indices[t * 3 + 1]
        var ic = mesh.indices[t * 3 + 2]
        var a = Vec3(mesh.positions[ia * 3], mesh.positions[ia * 3 + 1], mesh.positions[ia * 3 + 2])
        var b = Vec3(mesh.positions[ib * 3], mesh.positions[ib * 3 + 1], mesh.positions[ib * 3 + 2])
        var c = Vec3(mesh.positions[ic * 3], mesh.positions[ic * 3 + 1], mesh.positions[ic * 3 + 2])
        var cr = b.cross(c)
        vol6 += Float64(a.x) * Float64(cr.x) + Float64(a.y) * Float64(cr.y) + Float64(a.z) * Float64(cr.z)

    # Collect unique extreme support vertices along all 26 unit cube directions (6 faces + 12 edges + 8 corners).
    var seen = Dict[Int, Bool]()
    var hull_pts = List[Vec3](capacity=26)
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            for dz in range(-1, 2):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                var dir = Vec3(Float32(dx), Float32(dy), Float32(dz)).normalized()
                var best_i = 0
                var best_d = Float32(-1e30)
                for vi in range(vc):
                    var p = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
                    var d = p.dot(dir)
                    if d > best_d:
                        best_d = d
                        best_i = vi
                if best_i not in seen:
                    seen[best_i] = True
                    hull_pts.append(
                        Vec3(mesh.positions[best_i * 3], mesh.positions[best_i * 3 + 1], mesh.positions[best_i * 3 + 2])
                    )

    return SdfBoundingHull(
        aabb_min=lo,
        aabb_max=hi,
        center=center,
        radius=radius,
        signed_volume=Float32(vol6 / 6.0),
        support_points=hull_pts^,
    )


def decompose_sdf_convex_hulls(
    mesh: NativeMesh,
    max_hulls: Int = 8,
    voxel_res: Int = 16,
    concavity_tol: Float32 = 0.02,
) -> CompoundShape:
    """Decomposes an SDF `NativeMesh` into physics-ready convex hulls via `decompose_vhacd_lite`."""
    var vc = mesh.vertex_count()
    var verts = List[Vec3](capacity=vc)
    for i in range(vc):
        verts.append(Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2]))
    var idxs = List[Int32](capacity=len(mesh.indices))
    for i in range(len(mesh.indices)):
        idxs.append(Int32(mesh.indices[i]))
    return decompose_vhacd_lite(verts, idxs, max_hulls=max_hulls, voxel_res=voxel_res, concavity_tol=concavity_tol)
