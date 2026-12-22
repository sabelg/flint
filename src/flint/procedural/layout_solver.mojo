"""Flint v5 Deterministic Spatial Constraint & Layout Solver (`flint.procedural.layout_solver`).

Pure-Mojo 1.2 seeded deterministic layout engine unifying:
  - Surface & Contact Anchors (`on_top_of`, `flush_against`, `drop_to_surface`)
  - Relational & Gameplay Constraints (`face_target`, `distance_range`, `line_of_sight`,
    `no_overlap`, and `keep_walkable_corridor` verified against `NavMesh`)
  - Parametric Arrangements (`ring_around`, `grid_on`, `along_path`, and `scatter_on`
    backed by `flint.sketch._scatter_sampler.sample_surface_scatter`)
  - Optional Cloned-`PhysicsWorld` Micro-Settle Pass (`settle_ticks: 0..120`) using
    `serialize`/`deserialize` isolation so non-target bodies and the caller's world
    are never mutated.

Zero imports from `flint.studio.*` or downstream game code; deterministic IEEE-754 math.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt
from flint.assets.model import NativeMesh
from flint.core.detmath import PI, det_atan2, det_cos, det_sin
from flint.core.math import Quat, Vec3
from flint.core.rng import DetRng
from flint.core.serial import BlobReader, BlobWriter
from flint.nav.navmesh import NavMesh
from flint.physics.world import BODY_MOTION_DYNAMIC, BODY_MOTION_STATIC, PhysicsWorld
from flint.procedural._scatter_sampler import sample_surface_scatter

# Constraint Kinds
comptime CONSTRAINT_ON_TOP_OF: Int = 1
comptime CONSTRAINT_FLUSH_AGAINST: Int = 2
comptime CONSTRAINT_DROP_TO_SURFACE: Int = 3
comptime CONSTRAINT_FACE_TARGET: Int = 4
comptime CONSTRAINT_DISTANCE_RANGE: Int = 5
comptime CONSTRAINT_LINE_OF_SIGHT: Int = 6
comptime CONSTRAINT_NO_OVERLAP: Int = 7
comptime CONSTRAINT_KEEP_WALKABLE_CORRIDOR: Int = 8

# Flush Faces
comptime FACE_POS_X: Int = 0
comptime FACE_NEG_X: Int = 1
comptime FACE_POS_Y: Int = 2
comptime FACE_NEG_Y: Int = 3
comptime FACE_POS_Z: Int = 4
comptime FACE_NEG_Z: Int = 5

# Arrangement Kinds
comptime ARRANGE_NONE: Int = 0
comptime ARRANGE_RING_AROUND: Int = 1
comptime ARRANGE_GRID_ON: Int = 2
comptime ARRANGE_ALONG_PATH: Int = 3
comptime ARRANGE_SCATTER_ON: Int = 4

comptime _DEG_TO_RAD: Float32 = Float32(0.017453292519943295)


def face_from_string(s: String) -> Int:
    """Parses a flush face label (`+x`, `-x`, `+y`, `-y`, `+z`, `-z`, `east`, `west`, `top`, `bottom`, `north`, `south`)."""
    var low = String(s.strip()).lower()
    if low == "+x" or low == "pos_x" or low == "east" or low == "right":
        return FACE_POS_X
    if low == "-x" or low == "neg_x" or low == "west" or low == "left":
        return FACE_NEG_X
    if low == "+y" or low == "pos_y" or low == "top" or low == "up":
        return FACE_POS_Y
    if low == "-y" or low == "neg_y" or low == "bottom" or low == "down":
        return FACE_NEG_Y
    if low == "+z" or low == "pos_z" or low == "south" or low == "front":
        return FACE_POS_Z
    if low == "-z" or low == "neg_z" or low == "north" or low == "back":
        return FACE_NEG_Z
    return FACE_POS_X


def constraint_kind_name(kind: Int) -> String:
    if kind == CONSTRAINT_ON_TOP_OF:
        return "on_top_of"
    if kind == CONSTRAINT_FLUSH_AGAINST:
        return "flush_against"
    if kind == CONSTRAINT_DROP_TO_SURFACE:
        return "drop_to_surface"
    if kind == CONSTRAINT_FACE_TARGET:
        return "face_target"
    if kind == CONSTRAINT_DISTANCE_RANGE:
        return "distance_range"
    if kind == CONSTRAINT_LINE_OF_SIGHT:
        return "line_of_sight"
    if kind == CONSTRAINT_NO_OVERLAP:
        return "no_overlap"
    if kind == CONSTRAINT_KEEP_WALKABLE_CORRIDOR:
        return "keep_walkable_corridor"
    return "unknown"


@always_inline
def _fin_f32(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _fin_v3(v: Vec3, fallback: Vec3 = Vec3()) -> Vec3:
    return Vec3(_fin_f32(v.x, fallback.x), _fin_f32(v.y, fallback.y), _fin_f32(v.z, fallback.z))


@always_inline
def _fin_quat(q: Quat) -> Quat:
    if not (isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)):
        return Quat.identity()
    var l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    if not isfinite(l2) or l2 <= Float32(1.0e-10):
        return Quat.identity()
    return q.normalized()


@always_inline
def _yaw_quat(yaw_rad: Float32) -> Quat:
    var half = yaw_rad * Float32(0.5)
    return Quat(Float32(0.0), det_sin(half), Float32(0.0), det_cos(half)).normalized()


@always_inline
def _shortest_arc_up(n: Vec3) -> Quat:
    var u = n.normalized() if n.length_squared() > Float32(1.0e-8) else Vec3(0.0, 1.0, 0.0)
    if u.y > Float32(0.9999):
        return Quat.identity()
    if u.y < Float32(-0.9999):
        return Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), PI)
    return Quat(u.z, Float32(0.0), -u.x, Float32(1.0) + u.y).normalized()


struct LayoutEntityProxy(Copyable, Movable):
    """Lightweight entity proxy consumed by the pure-Mojo spatial layout solver."""
    var entity_id: Int
    var editor_id: UInt64
    var name: String
    var position: Vec3
    var rotation: Quat
    var scale: Vec3
    var local_half_extents: Vec3
    var mass: Float32
    var movable: Bool
    var physics_body_id: Int

    def __init__(
        out self,
        entity_id: Int = -1,
        editor_id: UInt64 = 0,
        name: String = "",
        position: Vec3 = Vec3(),
        rotation: Quat = Quat.identity(),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
        local_half_extents: Vec3 = Vec3(0.5, 0.5, 0.5),
        mass: Float32 = 0.0,
        movable: Bool = False,
        physics_body_id: Int = -1,
    ):
        self.entity_id = entity_id
        self.editor_id = editor_id
        self.name = name
        self.position = _fin_v3(position)
        self.rotation = _fin_quat(rotation)
        self.scale = Vec3(
            max(Float32(0.01), abs(_fin_f32(scale.x, Float32(1.0)))),
            max(Float32(0.01), abs(_fin_f32(scale.y, Float32(1.0)))),
            max(Float32(0.01), abs(_fin_f32(scale.z, Float32(1.0)))),
        )
        self.local_half_extents = Vec3(
            max(Float32(0.01), abs(_fin_f32(local_half_extents.x, Float32(0.5)))),
            max(Float32(0.01), abs(_fin_f32(local_half_extents.y, Float32(0.5)))),
            max(Float32(0.01), abs(_fin_f32(local_half_extents.z, Float32(0.5)))),
        )
        self.mass = max(Float32(0.0), _fin_f32(mass, Float32(0.0)))
        self.movable = movable
        self.physics_body_id = physics_body_id

    def world_half_extents(self) -> Vec3:
        """Exact world-space AABB half-extents accounting for scale and rotation."""
        var hx = self.local_half_extents.x * self.scale.x
        var hy = self.local_half_extents.y * self.scale.y
        var hz = self.local_half_extents.z * self.scale.z
        var ax = self.rotation.rotate(Vec3(hx, Float32(0.0), Float32(0.0)))
        var ay = self.rotation.rotate(Vec3(Float32(0.0), hy, Float32(0.0)))
        var az = self.rotation.rotate(Vec3(Float32(0.0), Float32(0.0), hz))
        return Vec3(
            abs(ax.x) + abs(ay.x) + abs(az.x),
            abs(ax.y) + abs(ay.y) + abs(az.y),
            abs(ax.z) + abs(ay.z) + abs(az.z),
        )

    def world_aabb(self) -> Tuple[Vec3, Vec3]:
        var he = self.world_half_extents()
        return (self.position - he, self.position + he)


struct LayoutConstraint(Copyable, Movable):
    """Single declarative spatial, relational, or gameplay constraint."""
    var kind: Int
    var subject_entity_id: Int  # -1 means apply to all movable entities
    var target_entity_id: Int   # -1 when using explicit target_pos / start_pos
    var target_pos: Vec3
    var has_target_pos: Bool
    var start_pos: Vec3
    var goal_pos: Vec3
    var face: Int
    var margin_m: Float32
    var min_m: Float32
    var max_m: Float32
    var width_m: Float32
    var align_normal: Bool
    var want_visible: Bool
    var yaw_only: Bool

    def __init__(out self, kind: Int = 0):
        self.kind = kind
        self.subject_entity_id = -1
        self.target_entity_id = -1
        self.target_pos = Vec3()
        self.has_target_pos = False
        self.start_pos = Vec3()
        self.goal_pos = Vec3()
        self.face = FACE_POS_X
        self.margin_m = Float32(0.0)
        self.min_m = Float32(0.0)
        self.max_m = Float32(100.0)
        self.width_m = Float32(1.5)
        self.align_normal = False
        self.want_visible = True
        self.yaw_only = True

    @staticmethod
    def on_top_of(
        target_entity_id: Int,
        subject_entity_id: Int = -1,
        margin_m: Float32 = 0.0,
        align_normal: Bool = False,
    ) -> Self:
        var c = Self(CONSTRAINT_ON_TOP_OF)
        c.subject_entity_id = subject_entity_id
        c.target_entity_id = target_entity_id
        c.margin_m = _fin_f32(margin_m, Float32(0.0))
        c.align_normal = align_normal
        return c^

    @staticmethod
    def flush_against(
        target_entity_id: Int,
        face: Int = FACE_POS_X,
        offset_m: Float32 = 0.0,
        subject_entity_id: Int = -1,
    ) -> Self:
        var c = Self(CONSTRAINT_FLUSH_AGAINST)
        c.subject_entity_id = subject_entity_id
        c.target_entity_id = target_entity_id
        c.face = face
        c.margin_m = _fin_f32(offset_m, Float32(0.0))
        return c^

    @staticmethod
    def drop_to_surface(
        max_drop_m: Float32 = 25.0,
        margin_m: Float32 = 0.0,
        subject_entity_id: Int = -1,
    ) -> Self:
        var c = Self(CONSTRAINT_DROP_TO_SURFACE)
        c.subject_entity_id = subject_entity_id
        c.max_m = max(Float32(0.05), _fin_f32(max_drop_m, Float32(25.0)))
        c.margin_m = _fin_f32(margin_m, Float32(0.0))
        return c^

    @staticmethod
    def face_target(
        target_entity_id: Int = -1,
        target_pos: Vec3 = Vec3(),
        has_target_pos: Bool = False,
        subject_entity_id: Int = -1,
        yaw_only: Bool = True,
    ) -> Self:
        var c = Self(CONSTRAINT_FACE_TARGET)
        c.subject_entity_id = subject_entity_id
        c.target_entity_id = target_entity_id
        c.target_pos = _fin_v3(target_pos)
        c.has_target_pos = has_target_pos
        c.yaw_only = yaw_only
        return c^

    @staticmethod
    def distance_range(
        min_m: Float32,
        max_m: Float32,
        target_entity_id: Int = -1,
        target_pos: Vec3 = Vec3(),
        has_target_pos: Bool = False,
        subject_entity_id: Int = -1,
    ) -> Self:
        var c = Self(CONSTRAINT_DISTANCE_RANGE)
        c.subject_entity_id = subject_entity_id
        c.target_entity_id = target_entity_id
        c.target_pos = _fin_v3(target_pos)
        c.has_target_pos = has_target_pos
        c.min_m = max(Float32(0.0), _fin_f32(min_m, Float32(0.0)))
        c.max_m = max(c.min_m, _fin_f32(max_m, c.min_m + Float32(10.0)))
        return c^

    @staticmethod
    def line_of_sight(
        target_entity_id: Int = -1,
        from_pos: Vec3 = Vec3(),
        has_from_pos: Bool = False,
        want_visible: Bool = True,
        subject_entity_id: Int = -1,
    ) -> Self:
        var c = Self(CONSTRAINT_LINE_OF_SIGHT)
        c.subject_entity_id = subject_entity_id
        c.target_entity_id = target_entity_id
        c.target_pos = _fin_v3(from_pos)
        c.has_target_pos = has_from_pos
        c.want_visible = want_visible
        return c^

    @staticmethod
    def no_overlap(clearance_m: Float32 = 0.02, subject_entity_id: Int = -1) -> Self:
        var c = Self(CONSTRAINT_NO_OVERLAP)
        c.subject_entity_id = subject_entity_id
        c.margin_m = max(Float32(0.0), _fin_f32(clearance_m, Float32(0.02)))
        return c^

    @staticmethod
    def keep_walkable_corridor(start_pos: Vec3, goal_pos: Vec3, width_m: Float32 = 1.5) -> Self:
        var c = Self(CONSTRAINT_KEEP_WALKABLE_CORRIDOR)
        c.start_pos = _fin_v3(start_pos)
        c.goal_pos = _fin_v3(goal_pos)
        c.width_m = max(Float32(0.2), _fin_f32(width_m, Float32(1.5)))
        return c^


struct LayoutArrangement(Copyable, Movable):
    """Parametric initial arrangement for movable target entities."""
    var kind: Int
    var target_entity_id: Int
    var center: Vec3
    var has_center: Bool
    var radius_m: Float32
    var start_angle_deg: Float32
    var face_inward: Bool
    var cols: Int
    var rows: Int
    var spacing_x: Float32
    var spacing_z: Float32
    var margin_m: Float32
    var waypoints: List[Vec3]
    var align_tangent: Bool
    var min_dist: Float32
    var align_normal: Bool
    var scale_min: Float32
    var scale_max: Float32
    var yaw_jitter: Float32

    def __init__(out self, kind: Int = ARRANGE_NONE):
        self.kind = kind
        self.target_entity_id = -1
        self.center = Vec3()
        self.has_center = False
        self.radius_m = Float32(3.0)
        self.start_angle_deg = Float32(0.0)
        self.face_inward = True
        self.cols = 0
        self.rows = 0
        self.spacing_x = Float32(1.5)
        self.spacing_z = Float32(1.5)
        self.margin_m = Float32(0.0)
        self.waypoints = List[Vec3]()
        self.align_tangent = True
        self.min_dist = Float32(0.75)
        self.align_normal = False
        self.scale_min = Float32(1.0)
        self.scale_max = Float32(1.0)
        self.yaw_jitter = Float32(180.0)


@fieldwise_init
struct ConstraintScore(Copyable, Movable):
    var constraint_index: Int
    var kind: String
    var subject_entity_id: Int
    var score: Float32
    var satisfied: Bool
    var explanation: String


@fieldwise_init
struct SolvedTransform(Copyable, Movable):
    var entity_id: Int
    var editor_id: UInt64
    var name: String
    var prev_position: Vec3
    var position: Vec3
    var prev_rotation: Quat
    var rotation: Quat
    var scale: Vec3
    var half_extents: Vec3


struct LayoutSolveResult(Copyable, Movable):
    var ok: Bool
    var seed: Int
    var overall_score: Float32
    var iterations: Int
    var settled_ticks: Int
    var corridor_clear: Bool
    var transforms: List[SolvedTransform]
    var scores: List[ConstraintScore]
    var conflicts: List[String]

    def __init__(out self, seed: Int = 1):
        self.ok = True
        self.seed = seed
        self.overall_score = Float32(1.0)
        self.iterations = 0
        self.settled_ticks = 0
        self.corridor_clear = True
        self.transforms = List[SolvedTransform]()
        self.scores = List[ConstraintScore]()
        self.conflicts = List[String]()


# ============================================================================
# Internal Geometry, Raycast & Corridor Helpers
# ============================================================================

def _find_proxy_idx(proxies: List[LayoutEntityProxy], entity_id: Int) -> Int:
    if entity_id < 0:
        return -1
    for i in range(len(proxies)):
        if proxies[i].entity_id == entity_id:
            return i
    return -1


def _ray_aabb_t(origin: Vec3, dir: Vec3, lo: Vec3, hi: Vec3, max_t: Float32) -> Float32:
    """Slab ray-AABB intersection returning hit distance in `[0, max_t]`, or `-1.0` on miss."""
    var tmin = Float32(0.0)
    var tmax = max_t
    # X
    if abs(dir.x) < Float32(1.0e-7):
        if origin.x < lo.x or origin.x > hi.x:
            return Float32(-1.0)
    else:
        var inv = Float32(1.0) / dir.x
        var t1 = (lo.x - origin.x) * inv
        var t2 = (hi.x - origin.x) * inv
        if t1 > t2:
            var tmp = t1; t1 = t2; t2 = tmp
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return Float32(-1.0)
    # Y
    if abs(dir.y) < Float32(1.0e-7):
        if origin.y < lo.y or origin.y > hi.y:
            return Float32(-1.0)
    else:
        var inv = Float32(1.0) / dir.y
        var t1 = (lo.y - origin.y) * inv
        var t2 = (hi.y - origin.y) * inv
        if t1 > t2:
            var tmp = t1; t1 = t2; t2 = tmp
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return Float32(-1.0)
    # Z
    if abs(dir.z) < Float32(1.0e-7):
        if origin.z < lo.z or origin.z > hi.z:
            return Float32(-1.0)
    else:
        var inv = Float32(1.0) / dir.z
        var t1 = (lo.z - origin.z) * inv
        var t2 = (hi.z - origin.z) * inv
        if t1 > t2:
            var tmp = t1; t1 = t2; t2 = tmp
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return Float32(-1.0)
    return tmin if (tmin >= Float32(0.0) and tmin <= max_t) else Float32(-1.0)


def _sample_surface_mesh_down(
    surf_mesh: NativeMesh,
    wx: Float32,
    wz: Float32,
    max_y: Float32,
    min_y: Float32,
) -> Tuple[Bool, Float32, Vec3]:
    """Finds the highest triangle surface hit at `(wx, wz)` with `hit_y in [min_y, max_y]`."""
    var n_tris = len(surf_mesh.indices) // 3
    var nv = len(surf_mesh.positions) // 3
    if n_tris <= 0 or nv <= 0:
        return (False, min_y, Vec3(0.0, 1.0, 0.0))
    var hit = False
    var best_y = min_y
    var best_n = Vec3(0.0, 1.0, 0.0)
    for ti in range(n_tris):
        var i0 = surf_mesh.indices[ti * 3]
        var i1 = surf_mesh.indices[ti * 3 + 1]
        var i2 = surf_mesh.indices[ti * 3 + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= nv or i1 >= nv or i2 >= nv:
            continue
        var x0 = surf_mesh.positions[i0 * 3]; var y0 = surf_mesh.positions[i0 * 3 + 1]; var z0 = surf_mesh.positions[i0 * 3 + 2]
        var x1 = surf_mesh.positions[i1 * 3]; var y1 = surf_mesh.positions[i1 * 3 + 1]; var z1 = surf_mesh.positions[i1 * 3 + 2]
        var x2 = surf_mesh.positions[i2 * 3]; var y2 = surf_mesh.positions[i2 * 3 + 1]; var z2 = surf_mesh.positions[i2 * 3 + 2]
        if wx < min(x0, min(x1, x2)) - Float32(1e-4) or wx > max(x0, max(x1, x2)) + Float32(1e-4):
            continue
        if wz < min(z0, min(z1, z2)) - Float32(1e-4) or wz > max(z0, max(z1, z2)) + Float32(1e-4):
            continue
        var denom = (x1 - x0) * (z2 - z0) - (z1 - z0) * (x2 - x0)
        if abs(denom) <= Float32(1e-8):
            continue
        var inv_d = Float32(1.0) / denom
        var l1 = ((wx - x0) * (z2 - z0) - (wz - z0) * (x2 - x0)) * inv_d
        var l2 = ((x1 - x0) * (wz - z0) - (z1 - z0) * (wx - x0)) * inv_d
        var l0 = Float32(1.0) - l1 - l2
        if l0 >= Float32(-1e-4) and l1 >= Float32(-1e-4) and l2 >= Float32(-1e-4):
            var hy = l0 * y0 + l1 * y1 + l2 * y2
            if hy <= max_y + Float32(1e-3) and hy >= min_y - Float32(1e-3):
                if (not hit) or hy > best_y:
                    var e1 = Vec3(x1 - x0, y1 - y0, z1 - z0)
                    var e2 = Vec3(x2 - x0, y2 - y0, z2 - z0)
                    var n = e1.cross(e2)
                    if n.y < Float32(0.0):
                        n = Vec3(-n.x, -n.y, -n.z)
                    var nl = n.length()
                    best_n = (n * (Float32(1.0) / nl)) if nl > Float32(1e-6) else Vec3(0.0, 1.0, 0.0)
                    best_y = hy
                    hit = True
    return (hit, best_y, best_n)


def _segment_hits_surface_mesh(surf_mesh: NativeMesh, p0: Vec3, dir: Vec3, dist: Float32) -> Bool:
    """Moller-Trumbore ray-segment vs triangle mesh occlusion test (`0.02 < t < dist - 0.02`)."""
    var n_tris = len(surf_mesh.indices) // 3
    var nv = len(surf_mesh.positions) // 3
    if n_tris <= 0 or nv <= 0 or dist <= Float32(0.04):
        return False
    var p1 = p0 + dir * dist
    var seg_min = Vec3(min(p0.x, p1.x), min(p0.y, p1.y), min(p0.z, p1.z))
    var seg_max = Vec3(max(p0.x, p1.x), max(p0.y, p1.y), max(p0.z, p1.z))
    var t_hi = dist - Float32(0.02)
    for ti in range(n_tris):
        var i0 = surf_mesh.indices[ti * 3]
        var i1 = surf_mesh.indices[ti * 3 + 1]
        var i2 = surf_mesh.indices[ti * 3 + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= nv or i1 >= nv or i2 >= nv:
            continue
        var v0 = Vec3(surf_mesh.positions[i0 * 3], surf_mesh.positions[i0 * 3 + 1], surf_mesh.positions[i0 * 3 + 2])
        var v1 = Vec3(surf_mesh.positions[i1 * 3], surf_mesh.positions[i1 * 3 + 1], surf_mesh.positions[i1 * 3 + 2])
        var v2 = Vec3(surf_mesh.positions[i2 * 3], surf_mesh.positions[i2 * 3 + 1], surf_mesh.positions[i2 * 3 + 2])
        if max(v0.x, max(v1.x, v2.x)) < seg_min.x or min(v0.x, min(v1.x, v2.x)) > seg_max.x:
            continue
        if max(v0.y, max(v1.y, v2.y)) < seg_min.y or min(v0.y, min(v1.y, v2.y)) > seg_max.y:
            continue
        if max(v0.z, max(v1.z, v2.z)) < seg_min.z or min(v0.z, min(v1.z, v2.z)) > seg_max.z:
            continue
        var e1 = v1 - v0
        var e2 = v2 - v0
        var pvec = dir.cross(e2)
        var det = e1.dot(pvec)
        if abs(det) <= Float32(1e-7):
            continue
        var inv_det = Float32(1.0) / det
        var tvec = p0 - v0
        var u = tvec.dot(pvec) * inv_det
        if u < Float32(-1e-5) or u > Float32(1.0 + 1e-5):
            continue
        var qvec = tvec.cross(e1)
        var v = dir.dot(qvec) * inv_det
        if v < Float32(-1e-5) or u + v > Float32(1.0 + 1e-5):
            continue
        var t = e2.dot(qvec) * inv_det
        if t > Float32(0.02) and t < t_hi:
            return True
    return False


def _segment_has_los(
    p0: Vec3,
    p1: Vec3,
    proxies: List[LayoutEntityProxy],
    ignore_idx_a: Int,
    ignore_idx_b: Int,
    surface_mesh_ptr: Int = 0,
    physics_ptr: Int = 0,
) -> Bool:
    """True when the straight line segment `p0 -> p1` does not intersect any other proxy AABB,
    `PhysicsWorld` BVH8/heightfield collider (preferred O(log T) path when provided), or fallback 3D surface mesh."""
    var d = p1 - p0
    var dist = d.length()
    if dist <= Float32(1.0e-4):
        return True
    var dir = d * (Float32(1.0) / dist)
    var eps_t = max(Float32(0.0), dist - Float32(0.02))
    for i in range(len(proxies)):
        if i == ignore_idx_a or i == ignore_idx_b:
            continue
        var ab = proxies[i].world_aabb()
        var t = _ray_aabb_t(p0, dir, ab[0], ab[1], eps_t)
        if t > Float32(0.02) and t < eps_t:
            return False
    var used_phys_bvh = False
    if physics_ptr != 0:
        ref phys = Pointer[PhysicsWorld, ImmutAnyOrigin](unsafe_from_address=physics_ptr)[unsafe_offset=0]
        var ignore_body_a = (
            proxies[ignore_idx_a].physics_body_id
            if (ignore_idx_a >= 0 and ignore_idx_a < len(proxies))
            else -1
        )
        var ignore_body_b = (
            proxies[ignore_idx_b].physics_body_id
            if (ignore_idx_b >= 0 and ignore_idx_b < len(proxies))
            else -1
        )
        var hit = phys.raycast(p0, dir, eps_t, ignore_body_id=ignore_body_a)
        if (
            hit.hit
            and hit.distance > Float32(0.02)
            and hit.distance < eps_t
            and (ignore_body_b < 0 or hit.body_id != ignore_body_b)
        ):
            return False
        used_phys_bvh = len(phys.meshes) > 0 or len(phys.heightfields) > 0
    if (not used_phys_bvh) and surface_mesh_ptr != 0:
        ref surf_mesh = Pointer[NativeMesh, ImmutAnyOrigin](unsafe_from_address=surface_mesh_ptr)[unsafe_offset=0]
        if _segment_hits_surface_mesh(surf_mesh, p0, dir, dist):
            return False
    return True


def _closest_point_on_seg_xz(p: Vec3, a: Vec3, b: Vec3) -> Tuple[Float32, Float32, Float32]:
    """Returns `(closest_x, closest_z, dist_xz)` from `p` to XZ segment `a -> b`."""
    var abx = b.x - a.x
    var abz = b.z - a.z
    var ab2 = abx * abx + abz * abz
    var t = Float32(0.0)
    if ab2 > Float32(1.0e-8):
        t = max(Float32(0.0), min(Float32(1.0), ((p.x - a.x) * abx + (p.z - a.z) * abz) / ab2))
    var cx = a.x + abx * t
    var cz = a.z + abz * t
    var dx = p.x - cx
    var dz = p.z - cz
    return (cx, cz, sqrt(dx * dx + dz * dz))


def _drop_surface_y(
    proxies: List[LayoutEntityProxy],
    self_idx: Int,
    max_drop_m: Float32,
    ground_plane_y: Float32,
    has_ground_plane: Bool,
    physics_ptr: Int,
    surface_mesh_ptr: Int = 0,
) -> Tuple[Bool, Float32, Vec3]:
    """Finds the highest supporting surface Y below `proxies[self_idx]` within `max_drop_m`
    (checking `PhysicsWorld`, true 3D upstream `surface_mesh_ptr` terrain/brush geometry,
    static/dynamic proxy AABBs, and optional fallback ground plane)."""
    var ab = proxies[self_idx].world_aabb()
    var bottom_y = ab[0].y
    var origin = Vec3(proxies[self_idx].position.x, bottom_y + Float32(0.05), proxies[self_idx].position.z)
    var best_hit = False
    var best_y = bottom_y - max_drop_m
    var best_n = Vec3(0.0, 1.0, 0.0)
    var max_dist = max_drop_m + Float32(0.05)

    # Check PhysicsWorld BVH8/heightfield raycast first (O(log T)) when available
    var used_phys_bvh = False
    if physics_ptr != 0:
        ref phys = Pointer[PhysicsWorld, ImmutAnyOrigin](unsafe_from_address=physics_ptr)[unsafe_offset=0]
        var hit = phys.raycast(
            origin, Vec3(0.0, -1.0, 0.0), max_dist, ignore_body_id=proxies[self_idx].physics_body_id
        )
        if not hit.hit:
            # Also handle initial proxy buried slightly below sloped BVH8 terrain/brush surface
            var hi_origin = Vec3(origin.x, origin.y + max_drop_m, origin.z)
            hit = phys.raycast(
                hi_origin,
                Vec3(0.0, -1.0, 0.0),
                max_drop_m * Float32(2.0) + Float32(0.05),
                ignore_body_id=proxies[self_idx].physics_body_id,
            )
        if hit.hit and hit.point.y >= bottom_y - max_drop_m - Float32(1.0e-3):
            best_hit = True
            best_y = hit.point.y
            best_n = hit.normal
        used_phys_bvh = len(phys.meshes) > 0 or len(phys.heightfields) > 0

    # Fallback: check raw 3D upstream surface mesh only when PhysicsWorld BVH8/heightfield is absent
    if (not used_phys_bvh) and surface_mesh_ptr != 0:
        ref surf_mesh = Pointer[NativeMesh, ImmutAnyOrigin](unsafe_from_address=surface_mesh_ptr)[unsafe_offset=0]
        var mhit = _sample_surface_mesh_down(surf_mesh, origin.x, origin.z, origin.y, bottom_y - max_drop_m)
        if not mhit[0]:
            # Also handle initial proxy buried slightly below sloped terrain/brush surface
            mhit = _sample_surface_mesh_down(
                surf_mesh, origin.x, origin.z, origin.y + max_drop_m, bottom_y - max_drop_m
            )
        if mhit[0]:
            if (not best_hit) or mhit[1] > best_y:
                best_hit = True
                best_y = mhit[1]
                best_n = mhit[2]

    # Check all other proxy AABBs (handles scenes whose colliders aren't yet synced or static proxies)
    for i in range(len(proxies)):
        if i == self_idx:
            continue
        var ob = proxies[i].world_aabb()
        if origin.x >= ob[0].x and origin.x <= ob[1].x and origin.z >= ob[0].z and origin.z <= ob[1].z:
            var top_y = ob[1].y
            if top_y <= origin.y + Float32(1.0e-3) and top_y >= bottom_y - max_drop_m:
                if (not best_hit) or top_y > best_y:
                    best_hit = True
                    best_y = top_y
                    best_n = Vec3(0.0, 1.0, 0.0)

    if has_ground_plane and ground_plane_y <= origin.y + Float32(1.0e-3) and ground_plane_y >= bottom_y - max_drop_m:
        if (not best_hit) or ground_plane_y > best_y:
            best_hit = True
            best_y = ground_plane_y
            best_n = Vec3(0.0, 1.0, 0.0)

    return (best_hit, best_y, best_n)


def _aabb_overlap_depth(a_lo: Vec3, a_hi: Vec3, b_lo: Vec3, b_hi: Vec3, clearance: Float32 = 0.0) -> Tuple[Float32, Vec3]:
    """Returns `(penetration_depth, mtv_axis)` to push A out of B (0 if separated by >= clearance)."""
    var ox = min(a_hi.x, b_hi.x) - max(a_lo.x, b_lo.x) + clearance
    var oy = min(a_hi.y, b_hi.y) - max(a_lo.y, b_lo.y) + clearance
    var oz = min(a_hi.z, b_hi.z) - max(a_lo.z, b_lo.z) + clearance
    if ox <= Float32(0.0) or oy <= Float32(0.0) or oz <= Float32(0.0):
        return (Float32(0.0), Vec3())
    var ac = (a_lo + a_hi) * Float32(0.5)
    var bc = (b_lo + b_hi) * Float32(0.5)
    # Prefer horizontal XZ separation unless Y is much smaller (resting objects shouldn't pop horizontally)
    if ox <= oz and (ox <= oy * Float32(1.25) or oy > Float32(0.5)):
        var s = Float32(1.0) if ac.x >= bc.x else Float32(-1.0)
        return (ox, Vec3(s * ox, Float32(0.0), Float32(0.0)))
    if oz <= ox and (oz <= oy * Float32(1.25) or oy > Float32(0.5)):
        var s = Float32(1.0) if ac.z >= bc.z else Float32(-1.0)
        return (oz, Vec3(Float32(0.0), Float32(0.0), s * oz))
    var sy = Float32(1.0) if ac.y >= bc.y else Float32(-1.0)
    return (oy, Vec3(Float32(0.0), sy * oy, Float32(0.0)))


# ============================================================================
# Stage 1: Parametric Arrangements
# ============================================================================

def _apply_arrangement(
    mut proxies: List[LayoutEntityProxy],
    movable_indices: List[Int],
    arrangement: LayoutArrangement,
    seed: Int,
    mut rng: DetRng,
    surface_mesh_ptr: Int,
):
    var n = len(movable_indices)
    if n == 0 or arrangement.kind == ARRANGE_NONE:
        return

    var center = arrangement.center
    var surface_top_y = center.y
    var target_idx = _find_proxy_idx(proxies, arrangement.target_entity_id)
    if target_idx >= 0:
        var tb = proxies[target_idx].world_aabb()
        if not arrangement.has_center:
            center = proxies[target_idx].position
        surface_top_y = tb[1].y

    if arrangement.kind == ARRANGE_RING_AROUND:
        var r = max(Float32(0.05), arrangement.radius_m)
        var step = (Float32(2.0) * PI) / Float32(n)
        var start_rad = arrangement.start_angle_deg * _DEG_TO_RAD
        for k in range(n):
            var pi = movable_indices[k]
            var ang = start_rad + Float32(k) * step
            var px = center.x + det_cos(ang) * r
            var pz = center.z + det_sin(ang) * r
            var he = proxies[pi].world_half_extents()
            var py = (surface_top_y + he.y + arrangement.margin_m) if target_idx >= 0 else proxies[pi].position.y
            proxies[pi].position = Vec3(px, py, pz)
            if arrangement.face_inward:
                var to_c = Vec3(center.x - px, Float32(0.0), center.z - pz)
                if to_c.length_squared() > Float32(1.0e-8):
                    proxies[pi].rotation = _yaw_quat(det_atan2(to_c.x, to_c.z))
        return

    if arrangement.kind == ARRANGE_GRID_ON:
        var cols = arrangement.cols
        if cols <= 0:
            cols = max(1, Int(sqrt(Float32(n)) + Float32(0.999)))
        var rows = arrangement.rows if arrangement.rows > 0 else ((n + cols - 1) // cols)
        var sx = max(Float32(0.05), arrangement.spacing_x)
        var sz = max(Float32(0.05), arrangement.spacing_z)
        var ox = center.x - Float32(cols - 1) * sx * Float32(0.5)
        var oz = center.z - Float32(rows - 1) * sz * Float32(0.5)
        for k in range(n):
            var pi = movable_indices[k]
            var c = k % cols
            var r = k // cols
            var he = proxies[pi].world_half_extents()
            var py = (surface_top_y + he.y + arrangement.margin_m) if target_idx >= 0 else proxies[pi].position.y
            proxies[pi].position = Vec3(ox + Float32(c) * sx, py, oz + Float32(r) * sz)
        return

    if arrangement.kind == ARRANGE_ALONG_PATH:
        var nwp = len(arrangement.waypoints)
        if nwp == 0:
            return
        if nwp == 1:
            for k in range(n):
                proxies[movable_indices[k]].position = arrangement.waypoints[0]
            return
        var cum = List[Float32](capacity=nwp)
        cum.append(Float32(0.0))
        var total_len = Float32(0.0)
        for i in range(1, nwp):
            total_len += (arrangement.waypoints[i] - arrangement.waypoints[i - 1]).length()
            cum.append(total_len)
        for k in range(n):
            var pi = movable_indices[k]
            var frac = Float32(0.5) if n == 1 else (Float32(k) / Float32(n - 1))
            var target_d = frac * total_len
            var seg = 0
            while seg + 1 < nwp - 1 and cum[seg + 1] < target_d:
                seg += 1
            var seg_len = max(Float32(1.0e-5), cum[seg + 1] - cum[seg])
            var u = max(Float32(0.0), min(Float32(1.0), (target_d - cum[seg]) / seg_len))
            var p0 = arrangement.waypoints[seg]
            var p1 = arrangement.waypoints[seg + 1]
            var pt = p0 + (p1 - p0) * u
            var he = proxies[pi].world_half_extents()
            proxies[pi].position = Vec3(pt.x, pt.y + he.y + arrangement.margin_m, pt.z)
            if arrangement.align_tangent:
                var tang = p1 - p0
                if tang.x * tang.x + tang.z * tang.z > Float32(1.0e-8):
                    proxies[pi].rotation = _yaw_quat(det_atan2(tang.x, tang.z))
        return

    if arrangement.kind == ARRANGE_SCATTER_ON:
        # Use `sample_surface_scatter` on the target surface `NativeMesh` when provided!
        if surface_mesh_ptr != 0:
            ref surf_mesh = Pointer[NativeMesh, ImmutAnyOrigin](unsafe_from_address=surface_mesh_ptr)[unsafe_offset=0]
            var samples = sample_surface_scatter(
                surf_mesh,
                count=n,
                min_dist=arrangement.min_dist,
                seed=seed,
                yaw_jitter=arrangement.yaw_jitter,
                scale_min=arrangement.scale_min,
                scale_max=arrangement.scale_max,
                align_normal=arrangement.align_normal,
            )
            var t_pos = proxies[target_idx].position if target_idx >= 0 else center
            var t_rot = proxies[target_idx].rotation if target_idx >= 0 else Quat.identity()
            var t_scl = proxies[target_idx].scale if target_idx >= 0 else Vec3(1.0, 1.0, 1.0)
            for k in range(min(n, len(samples))):
                var pi = movable_indices[k]
                ref sp = samples[k]
                var scaled_lp = Vec3(sp.pos.x * t_scl.x, sp.pos.y * t_scl.y, sp.pos.z * t_scl.z)
                var wpos = t_pos + t_rot.rotate(scaled_lp)
                var wnrm = t_rot.rotate(sp.normal).normalized()
                var he = proxies[pi].world_half_extents()
                proxies[pi].position = wpos + wnrm * (he.y + arrangement.margin_m)
                proxies[pi].rotation = (t_rot * sp.rot).normalized()
            if len(samples) >= n:
                return
        # Fallback: deterministic Poisson-disk scatter on target entity's top AABB face (or radius_m box)
        var lo_x = center.x - arrangement.radius_m
        var hi_x = center.x + arrangement.radius_m
        var lo_z = center.z - arrangement.radius_m
        var hi_z = center.z + arrangement.radius_m
        if target_idx >= 0:
            var tb = proxies[target_idx].world_aabb()
            lo_x = tb[0].x + Float32(0.05)
            hi_x = tb[1].x - Float32(0.05)
            lo_z = tb[0].z + Float32(0.05)
            hi_z = tb[1].z - Float32(0.05)
            if lo_x > hi_x:
                lo_x = center.x; hi_x = center.x
            if lo_z > hi_z:
                lo_z = center.z; hi_z = center.z
        var placed = List[Vec3](capacity=n)
        var md2 = arrangement.min_dist * arrangement.min_dist
        for k in range(n):
            var pi = movable_indices[k]
            var he = proxies[pi].world_half_extents()
            var best_p = Vec3(center.x, surface_top_y + he.y + arrangement.margin_m, center.z)
            var found_ok = False
            for _ in range(48):
                var rx = lo_x + (hi_x - lo_x) * rng.next_f32()
                var rz = lo_z + (hi_z - lo_z) * rng.next_f32()
                var cand = Vec3(rx, surface_top_y + he.y + arrangement.margin_m, rz)
                var ok = True
                for j in range(len(placed)):
                    var dx = cand.x - placed[j].x
                    var dz = cand.z - placed[j].z
                    if dx * dx + dz * dz < md2:
                        ok = False
                        break
                if ok:
                    best_p = cand
                    found_ok = True
                    break
            if not found_ok and len(placed) > 0:
                # Pick farthest of 12 candidates deterministically
                var best_min_d2 = Float32(-1.0)
                for _ in range(12):
                    var rx = lo_x + (hi_x - lo_x) * rng.next_f32()
                    var rz = lo_z + (hi_z - lo_z) * rng.next_f32()
                    var cand = Vec3(rx, surface_top_y + he.y + arrangement.margin_m, rz)
                    var d2m = Float32(1.0e20)
                    for j in range(len(placed)):
                        var dx = cand.x - placed[j].x
                        var dz = cand.z - placed[j].z
                        d2m = min(d2m, dx * dx + dz * dz)
                    if d2m > best_min_d2:
                        best_min_d2 = d2m
                        best_p = cand
            proxies[pi].position = best_p
            if arrangement.yaw_jitter > Float32(0.0):
                var yaw = (rng.next_f32() * Float32(2.0) - Float32(1.0)) * arrangement.yaw_jitter * _DEG_TO_RAD
                proxies[pi].rotation = _yaw_quat(yaw)
            placed.append(best_p)


# ============================================================================
# Stage 3: Cloned-`PhysicsWorld` Micro-Settle Pass (`settle_ticks: 0..120`)
# ============================================================================

def _run_cloned_physics_settle(
    mut proxies: List[LayoutEntityProxy],
    movable_indices: List[Int],
    settle_ticks: Int,
    physics_ptr: Int,
    gravity_y: Float32,
    ground_plane_y: Float32,
    has_ground_plane: Bool,
) -> Int:
    var ticks = max(0, min(120, settle_ticks))
    if ticks <= 0 or len(movable_indices) == 0:
        return 0

    var sim = PhysicsWorld(gravity=max(Float32(0.0), abs(gravity_y)))
    var cloned_existing = False
    if physics_ptr != 0:
        ref src_phys = Pointer[PhysicsWorld, ImmutAnyOrigin](unsafe_from_address=physics_ptr)[unsafe_offset=0]
        try:
            var wb = BlobWriter()
            src_phys.serialize(wb)
            sim.meshes = src_phys.meshes.copy()
            sim.heightfields = src_phys.heightfields.copy()
            var bytes = List[UInt8]()
            swap(bytes, wb.data)
            if len(bytes) > 0:
                var rb = BlobReader(bytes^)
                sim.deserialize(rb)
            sim.gravity = src_phys.gravity
            cloned_existing = True
        except:
            sim = PhysicsWorld(gravity=max(Float32(0.0), abs(gravity_y)))
            cloned_existing = False

    if not cloned_existing:
        if has_ground_plane:
            _ = sim.add_box(Vec3(0.0, ground_plane_y - Float32(0.5), 0.0), Vec3(500.0, 0.5, 500.0), Float32(0.0))
        for i in range(len(proxies)):
            if not proxies[i].movable:
                _ = sim.add_box(proxies[i].position, proxies[i].world_half_extents(), Float32(0.0), proxies[i].rotation)
    else:
        # Freeze all non-target bodies so settling never disturbs non-target entities
        for bi in range(len(sim.bodies)):
            var is_target = False
            for mi in range(len(movable_indices)):
                if proxies[movable_indices[mi]].physics_body_id == sim.bodies[bi].id:
                    is_target = True
                    break
            if not is_target and not sim.bodies[bi].is_static:
                sim.set_body_motion_mode(bi, BODY_MOTION_STATIC)

    # Map each movable proxy to its dynamic body slot in `sim`
    var target_slots = List[Int](length=len(movable_indices), fill=-1)
    for mi in range(len(movable_indices)):
        ref px = proxies[movable_indices[mi]]
        var found_slot = -1
        if cloned_existing and px.physics_body_id >= 0:
            for bi in range(len(sim.bodies)):
                if sim.bodies[bi].id == px.physics_body_id:
                    found_slot = bi
                    break
        var dyn_mass = px.mass if px.mass > Float32(0.01) else Float32(1.0)
        if found_slot >= 0:
            sim.bodies[found_slot].pos = px.position
            sim.bodies[found_slot].rot = px.rotation
            sim.bodies[found_slot].linear_vel = Vec3()
            sim.bodies[found_slot].angular_vel = Vec3()
            sim.set_body_motion_mode(found_slot, BODY_MOTION_DYNAMIC, dyn_mass)
            sim.bodies[found_slot].awake = True
            target_slots[mi] = found_slot
        else:
            var bid = sim.add_box(px.position, px.world_half_extents(), dyn_mass, px.rotation, friction=0.75, restitution=0.05)
            for bi in range(len(sim.bodies)):
                if sim.bodies[bi].id == bid:
                    target_slots[mi] = bi
                    break

    var dt = Float32(1.0 / 60.0)
    for _ in range(ticks):
        sim.step(dt)

    for mi in range(len(movable_indices)):
        var sl = target_slots[mi]
        if sl >= 0 and sl < len(sim.bodies):
            var p = sim.bodies[sl].pos
            var q = sim.bodies[sl].rot
            if isfinite(p.x) and isfinite(p.y) and isfinite(p.z):
                proxies[movable_indices[mi]].position = p
            if isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w):
                proxies[movable_indices[mi]].rotation = q.normalized()

    return ticks


# ============================================================================
# Public Deterministic Solver Entry Point
# ============================================================================

def solve_layout(
    proxies_in: List[LayoutEntityProxy],
    constraints: List[LayoutConstraint],
    arrangement: LayoutArrangement = LayoutArrangement(),
    seed: Int = 1,
    settle_ticks: Int = 0,
    max_iterations: Int = 24,
    ground_plane_y: Float32 = 0.0,
    has_ground_plane: Bool = True,
    gravity_y: Float32 = -9.81,
    physics_ptr: Int = 0,
    navmesh_ptr: Int = 0,
    surface_mesh_ptr: Int = 0,
) -> LayoutSolveResult:
    """Deterministically solves transforms for all `movable` entities in `proxies_in`."""
    var result = LayoutSolveResult(seed=seed)
    var proxies = proxies_in.copy()
    var prev_pos = List[Vec3](capacity=len(proxies))
    var prev_rot = List[Quat](capacity=len(proxies))
    var movable_indices = List[Int]()
    for i in range(len(proxies)):
        prev_pos.append(proxies[i].position)
        prev_rot.append(proxies[i].rotation)
        if proxies[i].movable:
            movable_indices.append(i)

    var rng = DetRng(UInt64(max(1, seed)) ^ UInt64(0x9E3779B97F4A7C15), UInt64(0xBF58476D1CE4E5B9))

    # Stage 1: Parametric arrangement
    _apply_arrangement(proxies, movable_indices, arrangement, seed, rng, surface_mesh_ptr)

    # Stage 2: Iterative projection over constraints
    var iters = max(1, min(64, max_iterations))
    var ran_iters = 0
    for it in range(iters):
        ran_iters = it + 1
        var max_delta = Float32(0.0)

        for ci in range(len(constraints)):
            ref c = constraints[ci]
            # Collect indices of subjects affected by this constraint
            var subs = List[Int]()
            if c.subject_entity_id >= 0:
                var si = _find_proxy_idx(proxies, c.subject_entity_id)
                if si >= 0 and proxies[si].movable:
                    subs.append(si)
            else:
                for mi in range(len(movable_indices)):
                    subs.append(movable_indices[mi])

            if c.kind == CONSTRAINT_ON_TOP_OF:
                var ti = _find_proxy_idx(proxies, c.target_entity_id)
                if ti >= 0:
                    var tb = proxies[ti].world_aabb()
                    for k in range(len(subs)):
                        var si = subs[k]
                        if si == ti:
                            continue
                        var he = proxies[si].world_half_extents()
                        var old_p = proxies[si].position
                        var lo_x = min(tb[0].x + he.x, (tb[0].x + tb[1].x) * Float32(0.5))
                        var hi_x = max(tb[1].x - he.x, (tb[0].x + tb[1].x) * Float32(0.5))
                        var lo_z = min(tb[0].z + he.z, (tb[0].z + tb[1].z) * Float32(0.5))
                        var hi_z = max(tb[1].z - he.z, (tb[0].z + tb[1].z) * Float32(0.5))
                        var nx = max(lo_x, min(hi_x, old_p.x))
                        var nz = max(lo_z, min(hi_z, old_p.z))
                        var ny = tb[1].y + he.y + c.margin_m
                        proxies[si].position = Vec3(nx, ny, nz)
                        if c.align_normal:
                            var up_n = proxies[ti].rotation.rotate(Vec3(0.0, 1.0, 0.0))
                            proxies[si].rotation = _shortest_arc_up(up_n)
                        max_delta = max(max_delta, (proxies[si].position - old_p).length())
                elif surface_mesh_ptr != 0:
                    ref surf_mesh = Pointer[NativeMesh, ImmutAnyOrigin](unsafe_from_address=surface_mesh_ptr)[unsafe_offset=0]
                    for k in range(len(subs)):
                        var si = subs[k]
                        var old_p = proxies[si].position
                        var mhit = _sample_surface_mesh_down(
                            surf_mesh, old_p.x, old_p.z, Float32(1.0e5), Float32(-1.0e5)
                        )
                        if mhit[0]:
                            var he = proxies[si].world_half_extents()
                            proxies[si].position = Vec3(old_p.x, mhit[1] + he.y + c.margin_m, old_p.z)
                            if c.align_normal:
                                proxies[si].rotation = _shortest_arc_up(mhit[2])
                            max_delta = max(max_delta, (proxies[si].position - old_p).length())

            elif c.kind == CONSTRAINT_FLUSH_AGAINST:
                var ti = _find_proxy_idx(proxies, c.target_entity_id)
                if ti >= 0:
                    var tb = proxies[ti].world_aabb()
                    for k in range(len(subs)):
                        var si = subs[k]
                        if si == ti:
                            continue
                        var he = proxies[si].world_half_extents()
                        var old_p = proxies[si].position
                        var np = old_p
                        if c.face == FACE_POS_X:
                            np.x = tb[1].x + he.x + c.margin_m
                        elif c.face == FACE_NEG_X:
                            np.x = tb[0].x - he.x - c.margin_m
                        elif c.face == FACE_POS_Y:
                            np.y = tb[1].y + he.y + c.margin_m
                        elif c.face == FACE_NEG_Y:
                            np.y = tb[0].y - he.y - c.margin_m
                        elif c.face == FACE_POS_Z:
                            np.z = tb[1].z + he.z + c.margin_m
                        else:
                            np.z = tb[0].z - he.z - c.margin_m
                        proxies[si].position = np
                        max_delta = max(max_delta, (np - old_p).length())

            elif c.kind == CONSTRAINT_DROP_TO_SURFACE:
                for k in range(len(subs)):
                    var si = subs[k]
                    var old_p = proxies[si].position
                    var drop = _drop_surface_y(
                        proxies, si, c.max_m, ground_plane_y, has_ground_plane, physics_ptr, surface_mesh_ptr
                    )
                    if drop[0]:
                        var he = proxies[si].world_half_extents()
                        proxies[si].position.y = drop[1] + he.y + c.margin_m
                        if c.align_normal:
                            proxies[si].rotation = _shortest_arc_up(drop[2])
                        max_delta = max(max_delta, abs(proxies[si].position.y - old_p.y))

            elif c.kind == CONSTRAINT_DISTANCE_RANGE:
                var tpos = c.target_pos
                var ti = _find_proxy_idx(proxies, c.target_entity_id)
                if ti >= 0:
                    tpos = proxies[ti].position
                elif not c.has_target_pos:
                    continue
                for k in range(len(subs)):
                    var si = subs[k]
                    if si == ti:
                        continue
                    var old_p = proxies[si].position
                    var dx = old_p.x - tpos.x
                    var dz = old_p.z - tpos.z
                    var d = sqrt(dx * dx + dz * dz)
                    var ux: Float32
                    var uz: Float32
                    if d < Float32(1.0e-5):
                        var a = rng.next_f32() * Float32(2.0) * PI
                        ux = det_cos(a)
                        uz = det_sin(a)
                    else:
                        ux = dx / d
                        uz = dz / d
                    if d < c.min_m:
                        proxies[si].position.x = tpos.x + ux * c.min_m
                        proxies[si].position.z = tpos.z + uz * c.min_m
                        max_delta = max(max_delta, c.min_m - d)
                    elif d > c.max_m:
                        proxies[si].position.x = tpos.x + ux * c.max_m
                        proxies[si].position.z = tpos.z + uz * c.max_m
                        max_delta = max(max_delta, d - c.max_m)

            elif c.kind == CONSTRAINT_LINE_OF_SIGHT:
                var from_p = c.target_pos
                var ti = _find_proxy_idx(proxies, c.target_entity_id)
                if ti >= 0:
                    from_p = proxies[ti].position
                elif not c.has_target_pos:
                    continue
                for k in range(len(subs)):
                    var si = subs[k]
                    if si == ti:
                        continue
                    var cur_vis = _segment_has_los(from_p, proxies[si].position, proxies, ti, si, surface_mesh_ptr, physics_ptr)
                    if cur_vis == c.want_visible:
                        continue
                    # Deterministic EQS ring search for nearest XZ offset satisfying LOS
                    var base_p = proxies[si].position
                    var found_p = base_p
                    var found = False
                    for ring in range(1, 5):
                        var rad = Float32(ring) * Float32(0.75)
                        for step_i in range(12):
                            var ang = (Float32(step_i) / Float32(12.0)) * Float32(2.0) * PI
                            var cand = Vec3(base_p.x + det_cos(ang) * rad, base_p.y, base_p.z + det_sin(ang) * rad)
                            if _segment_has_los(from_p, cand, proxies, ti, si, surface_mesh_ptr, physics_ptr) == c.want_visible:
                                found_p = cand
                                found = True
                                break
                        if found:
                            break
                    if found:
                        max_delta = max(max_delta, (found_p - base_p).length())
                        proxies[si].position = found_p

            elif c.kind == CONSTRAINT_KEEP_WALKABLE_CORRIDOR:
                var seg_pts = List[Vec3]()
                if navmesh_ptr != 0:
                    ref nav = Pointer[NavMesh, ImmutAnyOrigin](unsafe_from_address=navmesh_ptr)[unsafe_offset=0]
                    if nav.poly_count() > 0:
                        var npath = nav.find_path(c.start_pos, c.goal_pos, Float32(10.0))
                        if npath.found and len(npath.waypoints) >= 2:
                            for wi in range(len(npath.waypoints)):
                                seg_pts.append(npath.waypoints[wi])
                if len(seg_pts) < 2:
                    seg_pts.append(c.start_pos)
                    seg_pts.append(c.goal_pos)

                var half_w = c.width_m * Float32(0.5)
                for k in range(len(subs)):
                    var si = subs[k]
                    var he = proxies[si].world_half_extents()
                    var rad_xz = sqrt(he.x * he.x + he.z * he.z)
                    var min_clear = half_w + rad_xz
                    for w_i in range(len(seg_pts) - 1):
                        var cp = _closest_point_on_seg_xz(proxies[si].position, seg_pts[w_i], seg_pts[w_i + 1])
                        if cp[2] < min_clear:
                            var old_p = proxies[si].position
                            var dx = old_p.x - cp[0]
                            var dz = old_p.z - cp[1]
                            var nx: Float32
                            var nz: Float32
                            if cp[2] > Float32(1.0e-5):
                                nx = dx / cp[2]
                                nz = dz / cp[2]
                            else:
                                var sdx = seg_pts[w_i + 1].x - seg_pts[w_i].x
                                var sdz = seg_pts[w_i + 1].z - seg_pts[w_i].z
                                var sl = max(Float32(1.0e-5), sqrt(sdx * sdx + sdz * sdz))
                                var side = Float32(1.0) if (si % 2 == 0) else Float32(-1.0)
                                nx = (-sdz / sl) * side
                                nz = (sdx / sl) * side
                            var push = min_clear - cp[2] + Float32(0.02)
                            proxies[si].position.x += nx * push
                            proxies[si].position.z += nz * push
                            max_delta = max(max_delta, push)

            elif c.kind == CONSTRAINT_NO_OVERLAP:
                for k in range(len(subs)):
                    var si = subs[k]
                    for j in range(len(proxies)):
                        if j == si:
                            continue
                        var ab_a = proxies[si].world_aabb()
                        var ab_b = proxies[j].world_aabb()
                        # Ignore vertical-only flush contact if A is resting cleanly on top of B
                        if abs(ab_a[0].y - ab_b[1].y) <= Float32(0.025) and ab_a[0].y >= ab_b[1].y - Float32(0.01):
                            continue
                        if abs(ab_b[0].y - ab_a[1].y) <= Float32(0.025) and ab_b[0].y >= ab_a[1].y - Float32(0.01):
                            continue
                        # Respect explicit `flush_against` / `on_top_of` anchor contact with `proxies[j]`
                        var eff_clr = c.margin_m
                        var j_eid = proxies[j].entity_id
                        var si_eid = proxies[si].entity_id
                        for aci in range(len(constraints)):
                            ref ac = constraints[aci]
                            if (ac.kind == CONSTRAINT_FLUSH_AGAINST or ac.kind == CONSTRAINT_ON_TOP_OF) and ac.target_entity_id == j_eid and (ac.subject_entity_id < 0 or ac.subject_entity_id == si_eid):
                                eff_clr = Float32(0.0)
                                break
                        var ov = _aabb_overlap_depth(ab_a[0], ab_a[1], ab_b[0], ab_b[1], eff_clr)
                        if ov[0] > Float32(1.0e-4):
                            if proxies[j].movable:
                                proxies[si].position = proxies[si].position + ov[1] * Float32(0.51)
                                proxies[j].position = proxies[j].position - ov[1] * Float32(0.51)
                            else:
                                proxies[si].position = proxies[si].position + ov[1] * Float32(1.02)
                            max_delta = max(max_delta, ov[0])

            elif c.kind == CONSTRAINT_FACE_TARGET:
                var tpos = c.target_pos
                var ti = _find_proxy_idx(proxies, c.target_entity_id)
                if ti >= 0:
                    tpos = proxies[ti].position
                elif not c.has_target_pos:
                    continue
                for k in range(len(subs)):
                    var si = subs[k]
                    if si == ti:
                        continue
                    var d = tpos - proxies[si].position
                    if d.x * d.x + d.z * d.z > Float32(1.0e-8):
                        proxies[si].rotation = _yaw_quat(det_atan2(d.x, d.z))

        if max_delta < Float32(1.0e-4):
            break

    result.iterations = ran_iters

    # Stage 3: Optional Cloned-PhysicsWorld Micro-Settle Pass
    if settle_ticks > 0:
        result.settled_ticks = _run_cloned_physics_settle(
            proxies, movable_indices, settle_ticks, physics_ptr, gravity_y, ground_plane_y, has_ground_plane
        )

    # Stage 4: Evaluate exact per-constraint scores [0..1] and conflict explanations
    var score_sum = Float32(0.0)
    var score_cnt = 0
    for ci in range(len(constraints)):
        ref c = constraints[ci]
        var kname = constraint_kind_name(c.kind)
        var subs = List[Int]()
        if c.subject_entity_id >= 0:
            var si = _find_proxy_idx(proxies, c.subject_entity_id)
            if si >= 0:
                subs.append(si)
        else:
            for mi in range(len(movable_indices)):
                subs.append(movable_indices[mi])

        if c.kind == CONSTRAINT_ON_TOP_OF:
            var ti = _find_proxy_idx(proxies, c.target_entity_id)
            if ti < 0 and surface_mesh_ptr != 0:
                ref surf_mesh = Pointer[NativeMesh, ImmutAnyOrigin](unsafe_from_address=surface_mesh_ptr)[unsafe_offset=0]
                for k in range(len(subs)):
                    var si = subs[k]
                    var sb = proxies[si].world_aabb()
                    var mhit = _sample_surface_mesh_down(
                        surf_mesh, proxies[si].position.x, proxies[si].position.z, Float32(1.0e5), Float32(-1.0e5)
                    )
                    var gap = abs((sb[0].y - mhit[1]) - c.margin_m) if mhit[0] else Float32(1.0)
                    var sc = max(Float32(0.0), Float32(1.0) - gap * Float32(2.0)) if mhit[0] else Float32(0.0)
                    var sat = sc >= Float32(0.95)
                    var msg = String("ok") if sat else ("surface_gap=" + String(gap) + "m")
                    result.scores.append(ConstraintScore(ci, kname, proxies[si].entity_id, sc, sat, msg))
                    if not sat:
                        result.conflicts.append(proxies[si].name + " failed on_top_of (" + msg + ")")
                    score_sum += sc
                    score_cnt += 1
            elif ti < 0:
                result.scores.append(ConstraintScore(ci, kname, c.subject_entity_id, Float32(0.0), False, "target entity not found"))
                result.conflicts.append("on_top_of: target entity " + String(c.target_entity_id) + " not found")
                score_cnt += 1
            else:
                var tb = proxies[ti].world_aabb()
                for k in range(len(subs)):
                    var si = subs[k]
                    var sb = proxies[si].world_aabb()
                    var gap = abs((sb[0].y - tb[1].y) - c.margin_m)
                    var in_xz = sb[1].x >= tb[0].x and sb[0].x <= tb[1].x and sb[1].z >= tb[0].z and sb[0].z <= tb[1].z
                    var sc = max(Float32(0.0), Float32(1.0) - gap * Float32(2.0)) if in_xz else Float32(0.0)
                    var sat = sc >= Float32(0.95)
                    var msg = String("ok") if sat else ("gap=" + String(gap) + "m")
                    result.scores.append(ConstraintScore(ci, kname, proxies[si].entity_id, sc, sat, msg))
                    if not sat:
                        result.conflicts.append(proxies[si].name + " failed on_top_of (" + msg + ")")
                    score_sum += sc
                    score_cnt += 1

        elif c.kind == CONSTRAINT_FLUSH_AGAINST:
            var ti = _find_proxy_idx(proxies, c.target_entity_id)
            if ti < 0:
                result.scores.append(ConstraintScore(ci, kname, c.subject_entity_id, Float32(0.0), False, "target entity not found"))
                result.conflicts.append("flush_against: target entity not found")
                score_cnt += 1
            else:
                var tb = proxies[ti].world_aabb()
                for k in range(len(subs)):
                    var si = subs[k]
                    var sb = proxies[si].world_aabb()
                    var err: Float32
                    if c.face == FACE_POS_X:
                        err = abs((sb[0].x - tb[1].x) - c.margin_m)
                    elif c.face == FACE_NEG_X:
                        err = abs((tb[0].x - sb[1].x) - c.margin_m)
                    elif c.face == FACE_POS_Y:
                        err = abs((sb[0].y - tb[1].y) - c.margin_m)
                    elif c.face == FACE_NEG_Y:
                        err = abs((tb[0].y - sb[1].y) - c.margin_m)
                    elif c.face == FACE_POS_Z:
                        err = abs((sb[0].z - tb[1].z) - c.margin_m)
                    else:
                        err = abs((tb[0].z - sb[1].z) - c.margin_m)
                    var sc = max(Float32(0.0), Float32(1.0) - err * Float32(2.0))
                    var sat = sc >= Float32(0.95)
                    var msg = String("ok") if sat else ("offset_err=" + String(err) + "m")
                    result.scores.append(ConstraintScore(ci, kname, proxies[si].entity_id, sc, sat, msg))
                    if not sat:
                        result.conflicts.append(proxies[si].name + " failed flush_against (" + msg + ")")
                    score_sum += sc
                    score_cnt += 1

        elif c.kind == CONSTRAINT_DROP_TO_SURFACE:
            for k in range(len(subs)):
                var si = subs[k]
                var sb = proxies[si].world_aabb()
                var drop = _drop_surface_y(
                    proxies, si, c.max_m, ground_plane_y, has_ground_plane, physics_ptr, surface_mesh_ptr
                )
                var err = abs((sb[0].y - drop[1]) - c.margin_m) if drop[0] else Float32(1.0)
                var sc = max(Float32(0.0), Float32(1.0) - err * Float32(2.0)) if drop[0] else Float32(0.0)
                var sat = sc >= Float32(0.95)
                var msg = String("ok") if sat else ("surface_gap=" + String(err) + "m")
                result.scores.append(ConstraintScore(ci, kname, proxies[si].entity_id, sc, sat, msg))
                if not sat:
                    result.conflicts.append(proxies[si].name + " failed drop_to_surface (" + msg + ")")
                score_sum += sc
                score_cnt += 1

        elif c.kind == CONSTRAINT_DISTANCE_RANGE:
            var tpos = c.target_pos
            var ti = _find_proxy_idx(proxies, c.target_entity_id)
            if ti >= 0:
                tpos = proxies[ti].position
            for k in range(len(subs)):
                var si = subs[k]
                var dx = proxies[si].position.x - tpos.x
                var dz = proxies[si].position.z - tpos.z
                var d = sqrt(dx * dx + dz * dz)
                var err = Float32(0.0)
                if d < c.min_m:
                    err = c.min_m - d
                elif d > c.max_m:
                    err = d - c.max_m
                var sc = max(Float32(0.0), Float32(1.0) - err)
                var sat = err <= Float32(0.03)
                var msg = String("ok") if sat else ("dist=" + String(d) + "m outside [" + String(c.min_m) + "," + String(c.max_m) + "]")
                result.scores.append(ConstraintScore(ci, kname, proxies[si].entity_id, sc, sat, msg))
                if not sat:
                    result.conflicts.append(proxies[si].name + " failed distance_range (" + msg + ")")
                score_sum += sc
                score_cnt += 1

        elif c.kind == CONSTRAINT_LINE_OF_SIGHT:
            var from_p = c.target_pos
            var ti = _find_proxy_idx(proxies, c.target_entity_id)
            if ti >= 0:
                from_p = proxies[ti].position
            for k in range(len(subs)):
                var si = subs[k]
                var vis = _segment_has_los(from_p, proxies[si].position, proxies, ti, si, surface_mesh_ptr, physics_ptr)
                var sat = vis == c.want_visible
                var sc = Float32(1.0) if sat else Float32(0.0)
                var msg = String("ok") if sat else ("los_visible=" + ("true" if vis else "false"))
                result.scores.append(ConstraintScore(ci, kname, proxies[si].entity_id, sc, sat, msg))
                if not sat:
                    result.conflicts.append(proxies[si].name + " failed line_of_sight (" + msg + ")")
                score_sum += sc
                score_cnt += 1

        elif c.kind == CONSTRAINT_NO_OVERLAP:
            for k in range(len(subs)):
                var si = subs[k]
                var worst = Float32(0.0)
                var blocker = String("")
                var ab_a = proxies[si].world_aabb()
                for j in range(len(proxies)):
                    if j == si:
                        continue
                    var ab_b = proxies[j].world_aabb()
                    if abs(ab_a[0].y - ab_b[1].y) <= Float32(0.025) and ab_a[0].y >= ab_b[1].y - Float32(0.01):
                        continue
                    if abs(ab_b[0].y - ab_a[1].y) <= Float32(0.025) and ab_b[0].y >= ab_a[1].y - Float32(0.01):
                        continue
                    var ov = _aabb_overlap_depth(ab_a[0], ab_a[1], ab_b[0], ab_b[1], Float32(0.0))
                    if ov[0] > worst:
                        worst = ov[0]
                        blocker = proxies[j].name
                var sc = max(Float32(0.0), Float32(1.0) - worst * Float32(4.0))
                var sat = worst <= Float32(0.01)
                var msg = String("ok") if sat else ("overlaps " + blocker + " by " + String(worst) + "m")
                result.scores.append(ConstraintScore(ci, kname, proxies[si].entity_id, sc, sat, msg))
                if not sat:
                    result.conflicts.append(proxies[si].name + " " + msg)
                score_sum += sc
                score_cnt += 1

        elif c.kind == CONSTRAINT_KEEP_WALKABLE_CORRIDOR:
            var nav_ok = True
            var seg_pts = List[Vec3]()
            if navmesh_ptr != 0:
                ref nav = Pointer[NavMesh, ImmutAnyOrigin](unsafe_from_address=navmesh_ptr)[unsafe_offset=0]
                if nav.poly_count() > 0:
                    var npath = nav.find_path(c.start_pos, c.goal_pos, Float32(10.0))
                    nav_ok = npath.found
                    if npath.found and len(npath.waypoints) >= 2:
                        for wi in range(len(npath.waypoints)):
                            seg_pts.append(npath.waypoints[wi])
            if len(seg_pts) < 2:
                seg_pts.append(c.start_pos)
                seg_pts.append(c.goal_pos)
            var worst_intrusion = Float32(0.0)
            var half_w = c.width_m * Float32(0.5)
            for k in range(len(subs)):
                var si = subs[k]
                var he = proxies[si].world_half_extents()
                var rad_xz = sqrt(he.x * he.x + he.z * he.z)
                var min_clear = half_w + rad_xz
                for w_i in range(len(seg_pts) - 1):
                    var cp = _closest_point_on_seg_xz(proxies[si].position, seg_pts[w_i], seg_pts[w_i + 1])
                    if cp[2] < min_clear - Float32(0.02):
                        worst_intrusion = max(worst_intrusion, min_clear - cp[2])
            var sat = nav_ok and worst_intrusion <= Float32(0.02)
            if not sat:
                result.corridor_clear = False
            var sc = (max(Float32(0.0), Float32(1.0) - worst_intrusion) if nav_ok else Float32(0.0))
            var msg = String("ok") if sat else ("nav_ok=" + ("true" if nav_ok else "false") + ",intrusion=" + String(worst_intrusion) + "m")
            result.scores.append(ConstraintScore(ci, kname, -1, sc, sat, msg))
            if not sat:
                result.conflicts.append("walkable corridor blocked (" + msg + ")")
            score_sum += sc
            score_cnt += 1

        elif c.kind == CONSTRAINT_FACE_TARGET:
            for k in range(len(subs)):
                var si = subs[k]
                result.scores.append(ConstraintScore(ci, kname, proxies[si].entity_id, Float32(1.0), True, "ok"))
                score_sum += Float32(1.0)
                score_cnt += 1

    result.overall_score = (score_sum / Float32(score_cnt)) if score_cnt > 0 else Float32(1.0)

    for mi in range(len(movable_indices)):
        var idx = movable_indices[mi]
        ref p = proxies[idx]
        result.transforms.append(
            SolvedTransform(
                entity_id=p.entity_id,
                editor_id=p.editor_id,
                name=p.name,
                prev_position=prev_pos[idx],
                position=p.position,
                prev_rotation=prev_rot[idx],
                rotation=p.rotation,
                scale=p.scale,
                half_extents=p.world_half_extents(),
            )
        )

    return result^
